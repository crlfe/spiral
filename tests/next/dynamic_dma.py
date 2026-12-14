"""Exercise the compute-pushed DynamicReceive from src/next/npu.

Two tiles of different sizes flow shim -> MemTile -> compute. The compute tile
patches each receive length, ping-pongs two L1 buffers, and checksums each
tile. The test verifies the per-tile sums and that consecutive dispatches work.

The default Worker ``while(true)`` loop runs one pass per dispatch. Each pass
primes the first tile at the top and uses the out_done/out_ready handshake to
wait for the previous output to drain. The worker must stay in its loop:
returning while a compute-pushed task is in flight stalls the dispatch.

Run it with the NPU attached:

    python tests/next/dynamic_dma.py

Check the generated IR without the NPU, or emit it:

    python tests/next/dynamic_dma.py --check
    python tests/next/dynamic_dma.py --mlir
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
from aie.iron.device import Tile
from aie.utils.benchmark import run_iters

SRC_NEXT = Path(__file__).resolve().parents[2] / "src" / "next" / "npu"
if str(SRC_NEXT) not in sys.path:
    sys.path.insert(0, str(SRC_NEXT))

from dynamic_dma import DynamicReceive

# Mixed tile sizes in 32-bit words: 576 B q4_0 and 3392 B q6_k. They differ so
# the patched lengths are visibly not the buffer capacity.
TILE_SIZES = [144, 848]
MAX_WORDS = max(TILE_SIZES)
TOTAL_WORDS = sum(TILE_SIZES)
OUT_WORDS = 64 // 4
OUT_TOTAL = len(TILE_SIZES) * OUT_WORDS

WARMUP = 5
ITERS = 20


def _checksum_kernel():
    return iron.ExternalFunction(
        "dynamic_receive_checksum",
        arg_types=[
            np.ndarray[(MAX_WORDS,), np.dtype[np.int32]],
            np.ndarray[(OUT_TOTAL,), np.dtype[np.int32]],
            np.int32,
            np.int32,
        ],
        compile_flags=[f"-DOUT_OBJ_WORDS={OUT_WORDS}"],
        source_string="""
#include <aie_api/aie.hpp>
#include <stdint.h>

#define LANES 16

extern "C" void dynamic_receive_checksum(
    const int32_t *buf, int32_t *out, int32_t tile, int32_t nwords
) {
    int32_t sum = 0;
    int i = 0;
    for (; i + LANES <= nwords; i += LANES) {
        sum += aie::reduce_add(aie::load_v<LANES>(buf + i));
    }
    for (; i < nwords; ++i) {
        sum += buf[i];
    }
    int32_t *dst = out + tile * OUT_OBJ_WORDS;
    for (int j = 0; j < OUT_OBJ_WORDS; ++j) {
        dst[j] = 0;
    }
    dst[0] = sum;
}
""",
    )


def _check_guards() -> None:
    """Exercise the receive's argument and pairing guards without the NPU."""
    compute_tile = Tile(col=0, row=2, tile_type=AIETileType.CoreTile)
    receive = DynamicReceive("guards", compute_tile, 16)
    for bad_words in (0, 17):
        try:
            receive.start(0, bad_words)
        except ValueError:
            pass
        else:
            raise AssertionError(f"start(0, {bad_words}) should be rejected")
    for bad_slot in (-1, 2):
        try:
            receive.start(bad_slot, 4)
        except ValueError:
            pass
        else:
            raise AssertionError(f"start({bad_slot}, 4) should be rejected")
    for call in (lambda: receive.take(0), lambda: receive.release(0)):
        try:
            call()
        except RuntimeError:
            pass
        else:
            raise AssertionError("take/release with no transfer should fail")


def build():
    """Return the resolved module for the mixed-size receive test."""
    in_ty = np.ndarray[(TOTAL_WORDS,), np.dtype[np.int32]]
    out_ty = np.ndarray[(OUT_TOTAL,), np.dtype[np.int32]]

    shim = Tile(col=0, row=0, tile_type=AIETileType.ShimNOCTile)
    mem = Tile(col=0, row=1, tile_type=AIETileType.MemTile)
    compute_tile = Tile(col=0, row=2, tile_type=AIETileType.CoreTile)

    into = Flow(
        shim,
        compute_tile,
        src_channel=0,
        dst_channel=0,
        name="into",
        vias=[
            (shim, (WireBundle.DMA, 0), (WireBundle.North, 0)),
            (mem, (WireBundle.South, 0), (WireBundle.North, 0)),
            (compute_tile, (WireBundle.South, 0), (WireBundle.DMA, 0)),
        ],
    )
    out = Flow(
        compute_tile,
        shim,
        src_channel=0,
        dst_channel=0,
        name="out",
        vias=[
            (compute_tile, (WireBundle.DMA, 0), (WireBundle.South, 0)),
            (mem, (WireBundle.North, 0), (WireBundle.South, 0)),
            (shim, (WireBundle.North, 0), (WireBundle.DMA, 0)),
        ],
    )

    receive = DynamicReceive("weights", compute_tile, MAX_WORDS)
    out_buf = Buffer(type=out_ty, tile=compute_tile, name="out_buf")
    out_ready = Lock(tile=compute_tile, init=0, name="out_ready")
    out_done = Lock(tile=compute_tile, init=1, name="out_done")
    checksum = _checksum_kernel()

    def compute(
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
    ):
        # The Worker's implicit while(true) runs this once per dispatch.
        receive.start(0, TILE_SIZES[0])
        out_done.acquire(1)
        for tile, words in enumerate(TILE_SIZES):
            slot = tile % 2
            if tile + 1 < len(TILE_SIZES):
                receive.start(1 - slot, TILE_SIZES[tile + 1])
            buf = receive.take(slot)
            checksum(buf, out_buf, tile, words)
            receive.release(slot)
        out_ready.release(1)

    # The receive's buffers, locks and patch kernel ride in fn_args so the
    # Program resolves and links them; the body uses the receive object.
    worker = Worker(
        compute,
        [*receive.device_args(), out_buf, out_ready, out_done, checksum],
        tile=compute_tile,
    )

    def sequence(a, c):
        into.fill(
            a,
            tap=TensorAccessPattern([TOTAL_WORDS], 0, [TOTAL_WORDS], [1]),
        )
        out_task = out.endpoint(compute_tile).task(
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
    runtime.add_tile_dma(TileDma(tile=compute_tile, channels=[receive.channel]))
    return Program(iron.get_current_device(), runtime, [worker]).resolve_program()


@iron.jit
def dynamic_receive_test(a: In, c: Out):
    return build()


def _inputs() -> tuple[np.ndarray, np.ndarray]:
    a = np.zeros(TOTAL_WORDS, dtype=np.int32)
    expected = np.zeros(OUT_TOTAL, dtype=np.int32)
    offset = 0
    for tile, words in enumerate(TILE_SIZES):
        data = np.arange(1, words + 1, dtype=np.int32)
        data += tile * 1000
        a[offset : offset + words] = data
        expected[tile * OUT_WORDS] = data.sum()
        offset += words
    assert offset == TOTAL_WORDS
    return a, expected


def run(warmup: int, iters: int) -> int:
    a, expected = _inputs()
    # Twice: the worker runs one pass per dispatch, so this also checks that a
    # second dispatch reprograms the same channel cleanly.
    for attempt in range(2):
        c = iron.zeros((OUT_TOTAL,), dtype=np.int32)
        dynamic_receive_test(iron.tensor(a), c)
        got = c.numpy()
        if not np.array_equal(got, expected):
            bad = np.argwhere(got != expected)
            i = tuple(int(x) for x in bad[0])
            print(
                f"FAIL run {attempt}: {len(bad)} mismatching words; "
                f"first {i}: got {got[i]}, want {expected[i]}",
                file=sys.stderr,
            )
            return 1

    print(
        f"PASS: {len(TILE_SIZES)} tiles, sizes "
        + ", ".join(f"{words * 4} B" for words in TILE_SIZES)
    )

    c = iron.zeros((OUT_TOTAL,), dtype=np.int32)
    bench = run_iters(
        dynamic_receive_test,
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
        _check_guards()
        text = str(build())
        required = [
            "aie.dma_start(S2MM, 0",
            "core_pushes",
            "aie.dma_push_queue",
            "weights_patch",
            "dynamic_receive_checksum",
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
