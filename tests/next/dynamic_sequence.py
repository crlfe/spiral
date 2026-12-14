"""Exercise DynamicReceive from a runtime config sequence.

The input stream is a 16-word config block followed by a fixed number of data
words::

    [count, size, 0, ...]
    [chunk0, chunk1, ...]

All cases move the same total data, so one compiled program handles different
``(count, size)`` pairs. The worker reads the pair from the stream and runs a
runtime pair loop with explicit ping-pong slots: even chunks use slot 0, odd
chunks use slot 1, and an odd tail takes slot 0 once more.

Run it with the NPU attached:

    python tests/next/dynamic_sequence.py

Check the generated IR without the NPU, or emit it:

    python tests/next/dynamic_sequence.py --check
    python tests/next/dynamic_sequence.py --mlir
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from aie import iron
from aie.dialects._aie_enum_gen import AIETileType, WireBundle
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import (
    Acquire,
    Bd,
    Buffer,
    Flow,
    In,
    Lock,
    Out,
    Program,
    Release,
    Runtime,
    TileDma,
    Worker,
)
from aie.iron.controlflow import if_, range_
from aie.iron.device import Tile
from aie.utils.benchmark import run_iters

SRC_NEXT = Path(__file__).resolve().parents[2] / "src" / "next" / "npu"
if str(SRC_NEXT) not in sys.path:
    sys.path.insert(0, str(SRC_NEXT))

from dynamic_dma import DynamicReceive

# Every case moves the same words, so the compiled tensor shape is fixed.
CASES = [(4, 144), (2, 288), (3, 192)]
CFG_WORDS = 16
DATA_WORDS = 576
TOTAL_WORDS = CFG_WORDS + DATA_WORDS
MAX_COUNT = max(count for count, _ in CASES)
MAX_TILE_WORDS = max(words for _, words in CASES)
OUT_WORDS = 64 // 4
OUT_TOTAL = MAX_COUNT * OUT_WORDS

WARMUP = 5
ITERS = 20


def _checksum_kernel():
    return iron.ExternalFunction(
        "dynamic_sequence_checksum",
        arg_types=[
            np.ndarray[(MAX_TILE_WORDS,), np.dtype[np.int32]],
            np.ndarray[(OUT_TOTAL,), np.dtype[np.int32]],
            np.int32,
            np.int32,
        ],
        compile_flags=[f"-DOUT_OBJ_WORDS={OUT_WORDS}"],
        source_string="""
#include <aie_api/aie.hpp>
#include <stdint.h>

#define LANES 16

extern "C" void dynamic_sequence_checksum(
    const int32_t *buf, int32_t *out, int32_t chunk, int32_t nwords
) {
    int32_t sum = 0;
    int i = 0;
    for (; i + LANES <= nwords; i += LANES) {
        sum += aie::reduce_add(aie::load_v<LANES>(buf + i));
    }
    for (; i < nwords; ++i) {
        sum += buf[i];
    }
    int32_t *dst = out + chunk * OUT_OBJ_WORDS;
    for (int j = 0; j < OUT_OBJ_WORDS; ++j) {
        dst[j] = 0;
    }
    dst[0] = sum;
}
""",
    )


def _zero_kernel():
    return iron.ExternalFunction(
        "dynamic_sequence_zero",
        arg_types=[np.ndarray[(OUT_TOTAL,), np.dtype[np.int32]]],
        source_string=f"""
#include <aie_api/aie.hpp>
#include <stdint.h>
extern "C" void dynamic_sequence_zero(int32_t *out) {{
    for (int i = 0; i < {OUT_TOTAL}; i += 16) {{
        aie::store_v(out + i, aie::zeros<int32_t, 16>());
    }}
}}
""",
    )


def build():
    """Return the resolved module for the runtime-sequencing test."""
    in_ty = np.ndarray[(TOTAL_WORDS,), np.dtype[np.int32]]
    out_ty = np.ndarray[(OUT_TOTAL,), np.dtype[np.int32]]

    shim = Tile(col=0, row=0, tile_type=AIETileType.ShimNOCTile)
    mem = Tile(col=0, row=1, tile_type=AIETileType.MemTile)
    compute = Tile(col=0, row=2, tile_type=AIETileType.CoreTile)

    into = Flow(
        shim,
        compute,
        src_channel=0,
        dst_channel=0,
        name="into",
        vias=[
            (shim, (WireBundle.DMA, 0), (WireBundle.North, 0)),
            (mem, (WireBundle.South, 0), (WireBundle.North, 0)),
            (compute, (WireBundle.South, 0), (WireBundle.DMA, 0)),
        ],
    )
    out = Flow(
        compute,
        shim,
        src_channel=0,
        dst_channel=0,
        name="out",
        vias=[
            (compute, (WireBundle.DMA, 0), (WireBundle.South, 0)),
            (mem, (WireBundle.North, 0), (WireBundle.South, 0)),
            (shim, (WireBundle.North, 0), (WireBundle.DMA, 0)),
        ],
    )

    receive = DynamicReceive("weights", compute, MAX_TILE_WORDS)
    out_buf = Buffer(type=out_ty, tile=compute, name="out_buf")
    out_ready = Lock(tile=compute, init=0, name="out_ready")
    out_done = Lock(tile=compute, init=1, name="out_done")
    checksum = _checksum_kernel()
    zero = _zero_kernel()

    def compute_body(
        buf0,
        buf1,
        prod0,
        prod1,
        cons0,
        cons1,
        patch,
        out_buf,
        out_ready,
        out_done,
        checksum,
        zero,
    ):
        # The Worker's implicit while(true) runs this once per dispatch.
        receive.start(0, CFG_WORDS)
        out_done.acquire(1)
        # One shape serves every case, so clear the slots this case will not write.
        zero(out_buf)
        cfg = receive.take(0)
        count = cfg[0]
        size = cfg[1]
        receive.release(0)

        receive.start(0, size)
        for pair in range_(count // 2):
            receive.start(1, size)
            buf = receive.take(0)
            checksum(buf, out_buf, pair * 2, size)
            receive.release(0)

            with if_(pair * 2 + 2 < count):
                receive.start(0, size)
            buf = receive.take(1)
            checksum(buf, out_buf, pair * 2 + 1, size)
            receive.release(1)

        with if_(count % 2 == 1):
            buf = receive.take(0)
            checksum(buf, out_buf, count - 1, size)
            receive.release(0)

        out_ready.release(1)

    # The receive's buffers, locks and patch kernel ride in fn_args so the
    # Program resolves and links them; the body uses the receive object.
    worker = Worker(
        compute_body,
        [*receive.device_args(), out_buf, out_ready, out_done, checksum, zero],
        tile=compute,
    )

    def sequence(a, c):
        into.fill(
            a,
            tap=TensorAccessPattern([TOTAL_WORDS], 0, [TOTAL_WORDS], [1]),
        )
        out_task = out.endpoint(compute).task(
            Bd(
                buffer=out_buf,
                acquires=[Acquire(out_ready)],
                releases=[Release(out_done)],
            ),
            wait=True,
        )
        out_task.start()
        out.drain(c, wait=True)
        out_task.await_()
        out_task.free()

    runtime = Runtime(sequence, [in_ty, out_ty])
    runtime.add_flow(into)
    runtime.add_flow(out)
    runtime.add_tile_dma(TileDma(tile=compute, channels=[receive.channel]))
    return Program(iron.get_current_device(), runtime, [worker]).resolve_program()


@iron.jit
def dynamic_sequence(a: In, c: Out):
    return build()


def _case_input(count: int, size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """One config block, then the case's chunks, then zero fill."""
    a = np.zeros(TOTAL_WORDS, dtype=np.int32)
    a[0] = count
    a[1] = size
    expected = np.zeros(OUT_TOTAL, dtype=np.int32)
    offset = CFG_WORDS
    for chunk in range(count):
        data = np.arange(1, size + 1, dtype=np.int32)
        data += seed + chunk * 1000
        a[offset : offset + size] = data
        expected[chunk * OUT_WORDS] = data.sum()
        offset += size
    assert offset == CFG_WORDS + DATA_WORDS
    return a, expected


def run(warmup: int, iters: int) -> int:
    for case, (count, size) in enumerate(CASES):
        a, expected = _case_input(count, size, case * 100000)
        # Twice: one compiled shape serves every case, and the second run
        # consumes the config the worker requested at the next loop top.
        for attempt in range(2):
            c = iron.zeros((OUT_TOTAL,), dtype=np.int32)
            dynamic_sequence(iron.tensor(a), c)
            got = c.numpy()
            if not np.array_equal(got, expected):
                bad = np.argwhere(got != expected)
                i = tuple(int(x) for x in bad[0])
                print(
                    f"FAIL case {case} ({count} x {size}) run {attempt}: "
                    f"{len(bad)} mismatching words; "
                    f"first {i}: got {got[i]}, want {expected[i]}",
                    file=sys.stderr,
                )
                return 1

    print("PASS: " + ", ".join(f"{count} x {size * 4} B" for count, size in CASES))

    count, size = CASES[0]
    a, _ = _case_input(count, size, 0)
    c = iron.zeros((OUT_TOTAL,), dtype=np.int32)
    bench = run_iters(
        dynamic_sequence,
        iron.tensor(a),
        c,
        warmup=warmup,
        iters=iters,
    )
    stats = bench.npu or bench.dispatch or bench.e2e
    print(
        f"timing: avg {stats.avg_us:.1f} us "
        f"(min {stats.min_us:.1f}, max {stats.max_us:.1f}), "
        f"{warmup} warmup + {iters} iters"
    )
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--mlir",
        nargs="?",
        const="-",
        metavar="PATH",
        default=None,
        help="emit MLIR instead of running; optional PATH (default: stdout)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="check the generated IR without running on the NPU",
    )
    parser.add_argument("--warmup", type=int, default=WARMUP)
    parser.add_argument("--iters", type=int, default=ITERS)
    args = parser.parse_args(argv)
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if args.iters < 1:
        parser.error("--iters must be positive")

    if args.check:
        text = str(build())
        required = [
            "aie.dma_start(S2MM, 0",
            "core_pushes",
            "aie.dma_push_queue",
            "weights_patch",
            "dynamic_sequence_checksum",
        ]
        missing = [item for item in required if item not in text]
        if missing:
            print(
                "FAIL: generated IR is missing " + ", ".join(missing),
                file=sys.stderr,
            )
            return 1
        print("PASS: IR has core_pushes, compute-pushed ops and the patch kernel")
        return 0

    if args.mlir is not None:
        text = str(build())
        if args.mlir == "-":
            print(text)
        else:
            Path(args.mlir).write_text(text)
        return 0

    return run(args.warmup, args.iters)


if __name__ == "__main__":
    sys.exit(main())
