"""Core-pushed ping-pong DMA into two compute-tile buffers.

The path is shim -> MemTile -> compute for input and compute -> MemTile -> shim
for output. The MemTile -> compute channel is not a looping DMA program: the
compute core patches buffer descriptors and pushes them as it goes.

Each dispatch carries one config at the head of the input stream::

    [count, size, 0, ...]                 config block, CFG_WORDS words
    [chunk0, chunk1, ..., chunkN-1]       count chunks of ``size`` words

``count`` and ``size`` must not exceed the compile-time ``MAX_CHUNKS`` and
``MAX_CHUNK_WORDS``; the buffers and output are sized to those maxima.

The worker reads ``(count, size)`` from the first buffer, then ping-pongs the
chunks through two buffers: it pushes the transfer for one buffer and reduces
the other while that transfer runs. Each chunk writes a 64-byte output object:
the reduce result in word 0 and zeros in the other 15 words, at output slot
``chunk``.

The config always lands in the first buffer (``buf0``). The worker reads it,
frees ``buf0``, and starts the data ping-pong in ``buf1``. Data alternates
``buf1, buf0, buf1, ...``, so ``buf0`` is free again when the next dispatch's
config is prefetched.

The worker runs with ``while_true=False`` and owns its loop. It primes one
config transfer, then loops forever: wait for the previous output to drain,
process this config, release the output, and prefetch the next dispatch's
config while that output drains.

    python tests/poc/dynamic_dma.py
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
from aie import iron
from aie.dialects._aie_enum_gen import AIETileType, DMAChannelDir, WireBundle
from aie.dialects._aie_ops_gen import dma_push_queue
from aie.helpers.taplib import TensorAccessPattern
from aie.ir import InsertionPoint, UnitAttr
from aie.iron import (
    Acquire,
    Bd,
    Buffer,
    DmaChannel,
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
from aie.iron.controlflow import forever_, if_, range_
from aie.iron.device import Tile
from aie.utils.benchmark import run_iters

# Test configs, one dispatch each: (chunk count, chunk words).
CONFIGS = [(2, 128), (3, 64), (1, 100), (4, 96), (0, 0)]
MAX_CHUNKS = max(count for count, _ in CONFIGS)
MAX_CHUNK_WORDS = max(words for _, words in CONFIGS)

CFG_WORDS = 16  # one 64-byte config block at the head of the stream
OUT_WORDS = 64 // 4  # keep in sync with OUT_OBJ_WORDS in dynamic_dma_reduce
OUT_TOTAL = MAX_CHUNKS * OUT_WORDS

S2MM_CHANNEL = 0
PING_BD = 0  # first buffer: always carries the config
PONG_BD = 1  # second buffer: first data chunk


class CorePushChannel(DmaChannel):
    """A DmaChannel configured by the device but not started by it.

    Device configuration initializes the BDs and enables the channel; the core
    submits every transfer with ``dma_push_queue``. This only adds the
    ``core_pushes`` attribute to the ``dma_start`` the base class emits; drop it
    once IRON exposes ``core_pushes`` on ``DmaChannel``.
    """

    def _emit_start(self, dest, chain):
        super()._emit_start(dest, chain)
        op = InsertionPoint.current.block.operations[-1]
        op.attributes["core_pushes"] = UnitAttr.get()


def _reduce_kernel():
    return iron.ExternalFunction(
        "dynamic_dma_reduce",
        arg_types=[
            np.ndarray[(MAX_CHUNK_WORDS,), np.dtype[np.int32]],
            np.ndarray[(OUT_TOTAL,), np.dtype[np.int32]],
            np.int32,
            np.int32,
        ],
        compile_flags=[f"-DOUT_OBJ_WORDS={OUT_WORDS}"],
        source_string="""
#include <aie_api/aie.hpp>
#include <stdint.h>

#define LANES 16

extern "C" void dynamic_dma_reduce(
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
    for (int i = 0; i < OUT_OBJ_WORDS; ++i) {
        dst[i] = 0;
    }
    dst[0] = sum;
}
""",
    )


def _patch_kernel():
    return iron.ExternalFunction(
        "dynamic_dma_patch",
        arg_types=[np.int32, np.int32],
        source_string="""
#include <aie2pintrin.h>
#include <stdint.h>

extern "C" void dynamic_dma_patch(int32_t bd_id, int32_t words) {
    // AIE2 core-tile BD registers start at local offset 0x1D000, 0x20 per BD.
    // Word 0 holds the buffer length in bits [0:13] and the buffer offset in
    // bits [14:27]. The length is in 32-bit address-generation words, not bytes.
    uint32_t addr = 0x1D000u + static_cast<uint32_t>(bd_id) * 0x20u;
    uint32_t value = read_tm(addr);
    value = (value & ~0x3FFFu)
          | (static_cast<uint32_t>(words) & 0x3FFFu);
    write_tm(value, addr);
}
""",
    )


@iron.jit
def dynamic_dma(a: In, c: Out, *, total_words: iron.CompileTime[np.int32]):
    in_ty = np.ndarray[(total_words,), np.dtype[np.int32]]
    buf_ty = np.ndarray[(MAX_CHUNK_WORDS,), np.dtype[np.int32]]
    out_ty = np.ndarray[(OUT_TOTAL,), np.dtype[np.int32]]

    shim = Tile(col=0, row=0, tile_type=AIETileType.ShimNOCTile)
    mem = Tile(col=0, row=1, tile_type=AIETileType.MemTile)
    core = Tile(col=0, row=2, tile_type=AIETileType.CoreTile)

    into = Flow(
        shim,
        core,
        src_channel=0,
        dst_channel=0,
        name="into",
        vias=[
            (shim, (WireBundle.DMA, 0), (WireBundle.North, 0)),
            (mem, (WireBundle.South, 0), (WireBundle.North, 0)),
            (core, (WireBundle.South, 0), (WireBundle.DMA, 0)),
        ],
    )
    out = Flow(
        core,
        shim,
        src_channel=0,
        dst_channel=0,
        name="out",
        vias=[
            (core, (WireBundle.DMA, 0), (WireBundle.South, 0)),
            (mem, (WireBundle.North, 0), (WireBundle.South, 0)),
            (shim, (WireBundle.North, 0), (WireBundle.DMA, 0)),
        ],
    )

    buf0 = Buffer(type=buf_ty, tile=core, name="buf0")
    buf1 = Buffer(type=buf_ty, tile=core, name="buf1")
    out_buf = Buffer(type=out_ty, tile=core, name="out_buf")

    prod0 = Lock(tile=core, lock_id=0, init=1, name="prod0")
    cons0 = Lock(tile=core, lock_id=1, init=0, name="cons0")
    prod1 = Lock(tile=core, lock_id=2, init=1, name="prod1")
    cons1 = Lock(tile=core, lock_id=3, init=0, name="cons1")
    out_ready = Lock(tile=core, lock_id=4, init=0, name="out_ready")
    out_done = Lock(tile=core, lock_id=5, init=1, name="out_done")

    reduce = _reduce_kernel()
    patch = _patch_kernel()

    def compute(
        buf0,
        buf1,
        out_buf,
        prod0,
        prod1,
        cons0,
        cons1,
        out_ready,
        out_done,
        reduce,
        patch,
    ):
        def push(bd_id, words):
            """Patch the BD length, then submit it to the core DMA queue."""
            patch(bd_id, words)
            dma_push_queue(DMAChannelDir.S2MM, S2MM_CHANNEL, bd_id=bd_id)

        # The next config always lands in buf0; prime it once. The BD's
        # configured length is the whole buffer, so trim it to the config block.
        push(PING_BD, CFG_WORDS)
        for _ in forever_():
            out_done.acquire(1)
            cons0.acquire(1)
            count = buf0[0]
            chunk_words = buf0[1]
            # buf0 held the config; hand it back for the first data ping.
            prod0.release(1)

            # Chunk 0 goes to buf1 so the config can be read from buf0.
            with if_(count > 0):
                push(PONG_BD, chunk_words)

            # Each pair fills buf0 with the next chunk while buf1 is reduced,
            # then fills buf1 with the chunk after that while buf0 is reduced.
            for pair in range_(count // 2):
                cons1.acquire(1)
                push(PING_BD, chunk_words)
                reduce(buf1, out_buf, pair * 2, chunk_words)
                prod1.release(1)

                cons0.acquire(1)
                with if_(pair * 2 + 2 < count):
                    push(PONG_BD, chunk_words)
                reduce(buf0, out_buf, pair * 2 + 1, chunk_words)
                prod0.release(1)

            # Odd chunk counts leave the final chunk in buf1.
            with if_(count % 2 == 1):
                cons1.acquire(1)
                reduce(buf1, out_buf, count - 1, chunk_words)
                prod1.release(1)

            out_ready.release(1)
            # buf0 is free again, so prefetch the next dispatch's config.
            push(PING_BD, CFG_WORDS)

    worker = Worker(
        compute,
        [
            buf0,
            buf1,
            out_buf,
            prod0,
            prod1,
            cons0,
            cons1,
            out_ready,
            out_done,
            reduce,
            patch,
        ],
        tile=core,
        while_true=False,
    )

    def sequence(a, c):
        into.fill(
            a,
            tap=TensorAccessPattern([total_words], 0, [total_words], [1]),
        )

        out_task = out.endpoint(core).task(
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

    core_dma = TileDma(
        tile=core,
        channels=[
            CorePushChannel(
                direction=DMAChannelDir.S2MM,
                channel=S2MM_CHANNEL,
                bds=[
                    Bd(
                        buffer=buf0,
                        bd_id=PING_BD,
                        acquires=[Acquire(prod0)],
                        releases=[Release(cons0)],
                    ),
                    Bd(
                        buffer=buf1,
                        bd_id=PONG_BD,
                        acquires=[Acquire(prod1)],
                        releases=[Release(cons1)],
                    ),
                ],
                loop=False,
            )
        ],
    )

    runtime = Runtime(sequence, [in_ty, out_ty])
    runtime.add_flow(into)
    runtime.add_flow(out)
    runtime.add_tile_dma(core_dma)
    return Program(iron.get_current_device(), runtime, [worker]).resolve_program()


def _dispatch_input(
    count: int, chunk_words: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """One dispatch: config block followed by exactly the live chunks."""
    a = np.zeros(CFG_WORDS + count * chunk_words, dtype=np.int32)
    a[0] = count
    a[1] = chunk_words
    expected = np.zeros(OUT_TOTAL, dtype=np.int32)
    offset = CFG_WORDS
    for chunk in range(count):
        data = np.arange(1, chunk_words + 1, dtype=np.int32)
        data += seed + chunk * 1000
        a[offset : offset + chunk_words] = data
        expected[chunk * OUT_WORDS] = data.sum()
        offset += chunk_words
    return a, expected


def run(warmup: int, iters: int) -> int:
    for config, (count, chunk_words) in enumerate(CONFIGS):
        a, expected = _dispatch_input(count, chunk_words, config * 100000)
        # Twice: the second run consumes the config the first one prefetched.
        for attempt in range(2):
            c = iron.zeros((OUT_TOTAL,), dtype=np.int32)
            dynamic_dma(iron.tensor(a), c, total_words=len(a))
            got = c.numpy()
            if not np.array_equal(got, expected):
                bad = np.argwhere(got != expected)
                i = tuple(int(x) for x in bad[0])
                print(
                    f"FAIL config {config} run {attempt}: "
                    f"{len(bad)} mismatching words; "
                    f"first {i}: got {got[i]}, want {expected[i]}",
                    file=sys.stderr,
                )
                return 1

    print(
        f"PASS: {len(CONFIGS)} configs x 2 runs, sizes "
        + ", ".join(f"{words * 4} B x {count}" for count, words in CONFIGS)
    )

    count, chunk_words = CONFIGS[0]
    a, _ = _dispatch_input(count, chunk_words, 0)
    c = iron.zeros((OUT_TOTAL,), dtype=np.int32)
    bench = run_iters(
        dynamic_dma,
        iron.tensor(a),
        c,
        warmup=warmup,
        iters=iters,
        total_words=len(a),
    )
    stats = bench.npu or bench.dispatch or bench.e2e
    print(
        f"timing: avg {stats.avg_us:.1f} us "
        f"(min {stats.min_us:.1f}, max {stats.max_us:.1f}), "
        f"{len(a) * 4} B, {count} x {chunk_words * 4} B, "
        f"{OUT_TOTAL * 4} B out, "
        f"{warmup} warmup + {iters} iters"
    )
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args(argv)
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if args.iters < 1:
        parser.error("--iters must be positive")
    return run(args.warmup, args.iters)


if __name__ == "__main__":
    sys.exit(main())
