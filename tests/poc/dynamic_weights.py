"""Core-pushed receives of mixed-size quantized weight tiles.

The host packs q4_0 (576 B) and q6_k (3392 B) weight tiles back-to-back into
one continuous fill. The only padding is one 64-byte block at the very end of
the fill, so a tile never pays for a fixed object size.

Each dispatch carries one config at the head of the input stream::

    [groups, count0, size0, count1, size1, ..., tail_words, ...]   CFG_WORDS
    [tile0, tile1, ..., tileN-1]                     packed weight words
    [tail]                                           TAIL_PAD_WORDS

``size`` is the tile size in 32-bit words (144 for q4_0, 848 for q6_k). All
tiles in a group share a size. The worker reads the group table from the config
and receives each tile with an exact-length core-pushed BD, ping-ponging two L1
buffers so one fills while the other is reduced. Each tile writes a 64-byte
output object (the reduce result in word 0) at slot ``group * MAX_TILES + t``.

The final tail padding is consumed by one extra receive so the next dispatch's
config lands at the head of its own fill rather than behind this one's tail.

    python tests/poc/dynamic_weights.py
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

# Test groups, in stream order: (tiles, words per tile).
# q4_0 tile 64x16 at 4.5 bits = 576 B = 144 words.
# q6_k tile 256x16 at 6.625 bits = 3392 B = 848 words.
GROUPS = [(3, 144), (2, 848)]
N_GROUPS = len(GROUPS)
MAX_TILES = max(count for count, _ in GROUPS)
MAX_TILE_WORDS = max(words for _, words in GROUPS)

CFG_WORDS = 16  # one 64-byte config block at the head of the stream
TAIL_PAD_WORDS = 16  # the only padding: one 64-byte block at the end
WEIGHT_WORDS = sum(count * words for count, words in GROUPS)
TOTAL_WORDS = CFG_WORDS + WEIGHT_WORDS + TAIL_PAD_WORDS

OUT_WORDS = 64 // 4  # keep in sync with OUT_OBJ_WORDS in weight_reduce
OUT_TOTAL = N_GROUPS * MAX_TILES * OUT_WORDS

S2MM_CHANNEL = 0
PING_BD = 0  # first buffer: always carries the config and tail
PONG_BD = 1  # second buffer: data tiles


class CorePushChannel(DmaChannel):
    """A DmaChannel configured by the device but not started by it."""

    def _emit_start(self, dest, chain):
        super()._emit_start(dest, chain)
        op = InsertionPoint.current.block.operations[-1]
        op.attributes["core_pushes"] = UnitAttr.get()


def _reduce_kernel():
    return iron.ExternalFunction(
        "weight_reduce",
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

extern "C" void weight_reduce(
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


def _patch_kernel():
    return iron.ExternalFunction(
        "weight_patch",
        arg_types=[np.int32, np.int32],
        source_string="""
#include <aie2pintrin.h>
#include <stdint.h>

extern "C" void weight_patch(int32_t bd_id, int32_t words) {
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
def dynamic_weights(a: In, c: Out):
    in_ty = np.ndarray[(TOTAL_WORDS,), np.dtype[np.int32]]
    buf_ty = np.ndarray[(MAX_TILE_WORDS,), np.dtype[np.int32]]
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
            patch(bd_id, words)
            dma_push_queue(DMAChannelDir.S2MM, S2MM_CHANNEL, bd_id=bd_id)

        # The config always lands in buf0; prime it once.
        push(PING_BD, CFG_WORDS)
        for _ in forever_():
            out_done.acquire(1)
            cons0.acquire(1)
            # Load the whole group table before buf0 is reused for data.
            counts = [buf0[1 + 2 * group] for group in range(N_GROUPS)]
            sizes = [buf0[2 + 2 * group] for group in range(N_GROUPS)]
            tail_words = buf0[12]
            # buf0 held the config; hand it back for the first data ping.
            prod0.release(1)

            for group in range(N_GROUPS):
                count = counts[group]
                tile_words = sizes[group]
                base = group * MAX_TILES

                # First tile of the group goes to buf1.
                with if_(count > 0):
                    push(PONG_BD, tile_words)

                for pair in range_(count // 2):
                    cons1.acquire(1)
                    push(PING_BD, tile_words)
                    reduce(buf1, out_buf, base + pair * 2, tile_words)
                    prod1.release(1)

                    cons0.acquire(1)
                    with if_(pair * 2 + 2 < count):
                        push(PONG_BD, tile_words)
                    reduce(buf0, out_buf, base + pair * 2 + 1, tile_words)
                    prod0.release(1)

                with if_(count % 2 == 1):
                    cons1.acquire(1)
                    reduce(buf1, out_buf, base + count - 1, tile_words)
                    prod1.release(1)

            # Consume the fill's tail so the next dispatch starts clean.
            with if_(tail_words > 0):
                push(PONG_BD, tail_words)
                cons1.acquire(1)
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
            tap=TensorAccessPattern([TOTAL_WORDS], 0, [TOTAL_WORDS], [1]),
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


def _fixed_object_bytes() -> int:
    """What the same tiles cost framed as fixed 4 KiB split objects."""
    total = 0
    for count, tile_words in GROUPS:
        per_object = 4096 // (tile_words * 4)
        objects = -(-count // per_object)
        objects += objects % 2  # the design pairs objects in the ring
        total += objects * 4096
    return total


def _pack() -> tuple[np.ndarray, np.ndarray]:
    """Pack both tile sizes contiguously; pad only the final block."""
    a = np.zeros(TOTAL_WORDS, dtype=np.int32)
    a[0] = N_GROUPS
    for group, (count, tile_words) in enumerate(GROUPS):
        a[1 + 2 * group] = count
        a[2 + 2 * group] = tile_words
    a[12] = TAIL_PAD_WORDS

    expected = np.zeros(OUT_TOTAL, dtype=np.int32)
    offset = CFG_WORDS
    for group, (count, tile_words) in enumerate(GROUPS):
        for tile in range(count):
            data = np.arange(1, tile_words + 1, dtype=np.int32)
            data += (group * MAX_TILES + tile) * 1000
            a[offset : offset + tile_words] = data
            expected[(group * MAX_TILES + tile) * OUT_WORDS] = data.sum()
            offset += tile_words
    assert offset == CFG_WORDS + WEIGHT_WORDS
    return a, expected


def run(warmup: int, iters: int) -> int:
    a, expected = _pack()
    # Twice: the second run consumes the config the first one prefetched.
    for attempt in range(2):
        c = iron.zeros((OUT_TOTAL,), dtype=np.int32)
        dynamic_weights(iron.tensor(a), c)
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

    weight_bytes = WEIGHT_WORDS * 4
    fill_bytes = TOTAL_WORDS * 4
    pad_bytes = TAIL_PAD_WORDS * 4
    print(
        f"PASS: {sum(c for c, _ in GROUPS)} tiles in {N_GROUPS} groups, "
        f"sizes " + ", ".join(f"{w * 4} B x {c}" for c, w in GROUPS)
    )
    fixed_bytes = _fixed_object_bytes()
    print(
        f"packed weights {weight_bytes} B, fill {fill_bytes} B, "
        f"padding {pad_bytes} B at the tail only "
        f"({100 * pad_bytes / fill_bytes:.2f}% of the fill)"
    )
    print(
        f"fixed 4 KiB framing would move {fixed_bytes} B, "
        f"{fixed_bytes - weight_bytes} B of it padding; "
        f"packed saves {100 * (fixed_bytes - weight_bytes) / fixed_bytes:.1f}%"
    )

    c = iron.zeros((OUT_TOTAL,), dtype=np.int32)
    bench = run_iters(
        dynamic_weights,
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
