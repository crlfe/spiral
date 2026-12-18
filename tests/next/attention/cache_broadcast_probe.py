#!/usr/bin/env python3
"""32-tile broadcast cache stream probe for the eight-chain attention topology."""

from __future__ import annotations

import argparse

import numpy as np
from aie import iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import InOut, Out
from aie.iron.controlflow import range_ as iron_range_
from aie.iron.device import NPU2, AIETileType, Tile

COLUMNS = 8
ROWS = 4
PARTITIONS = 4
CHUNK_WORDS = 4096          # 16 KiB
CHUNKS_PER_PARTITION = 8    # 128 KiB
CACHE_PARTS = PARTITIONS * CHUNKS_PER_PARTITION
CACHE_WORDS = CACHE_PARTS * CHUNK_WORDS
OUT_WORDS = COLUMNS * ROWS


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--fifo-depth", type=int, default=2)
    return p.parse_args()


def build(fifo_depth: int):
    chunk_ty = np.ndarray[(CHUNK_WORDS,), np.dtype[np.int32]]
    cache_ty = np.ndarray[(CACHE_WORDS,), np.dtype[np.int32]]
    state_ty = np.ndarray[(1,), np.dtype[np.int32]]
    group_out_ty = np.ndarray[(ROWS,), np.dtype[np.int32]]
    out_ty = np.ndarray[(OUT_WORDS,), np.dtype[np.int32]]

    def build_kernel(cache: InOut, out: Out):
        accum = iron.ExternalFunction(
            "host_cache_accum",
            arg_types=[chunk_ty, state_ty],
            source_string=f"""
#include <stdint.h>
extern "C" void host_cache_accum(
    const int32_t *in, int32_t *state
) {{
  int32_t sum = 0;
  for (int i = 0; i < {CHUNK_WORDS}; ++i) sum += in[i];
  state[0] += sum;
}}
""",
        )
        finish = iron.ExternalFunction(
            "host_cache_finish",
            arg_types=[state_ty, state_ty],
            source_string='''
#include <stdint.h>
extern "C" void host_cache_finish(
    const int32_t *state, int32_t *out
) { out[0] = state[0]; }
''',
        )
        mems = [
            Tile(col=col, row=1, tile_type=AIETileType.MemTile)
            for col in range(COLUMNS)
        ]
        in_l2 = [
            iron.ObjectFifo(chunk_ty, name=f"cache_in{col}", depth=fifo_depth)
            for col in range(COLUMNS)
        ]
        in_l1 = [
            in_l2[col].cons(depth=fifo_depth).forward(
                tile=mems[col], obj_type=chunk_ty, depth=fifo_depth,
                name=f"cache_bcast{col}",
            )
            for col in range(COLUMNS)
        ]
        out_fifos = [
            iron.ObjectFifo(group_out_ty, name=f"cache_out{col}", depth=1)
            for col in range(COLUMNS)
        ]
        out_joins = [
            out_fifos[col].prod().join(
                offsets=[row for row in range(ROWS)],
                tile=mems[col],
                obj_types=[state_ty] * ROWS,
                depths=[1] * ROWS,
                names=[f"cache_out{col}_{row}" for row in range(ROWS)],
            )
            for col in range(COLUMNS)
        ]
        states = [
            iron.Buffer(state_ty, name=f"state{row}_{col}")
            for row in range(ROWS) for col in range(COLUMNS)
        ]

        def core(in_cons, out_prod, state, accum, finish):
            state[0] = 0
            for _ in iron_range_(CHUNKS_PER_PARTITION):
                ib = in_cons.acquire(1)
                accum(ib, state)
                in_cons.release(1)
            ob = out_prod.acquire(1)
            finish(state, ob)
            out_prod.release(1)

        workers = []
        for row in range(ROWS):
            for col in range(COLUMNS):
                idx = row * COLUMNS + col
                workers.append(
                    iron.Worker(
                        core,
                        [in_l1[col].cons(depth=fifo_depth),
                         out_joins[col][row].prod(),
                         states[idx], accum, finish],
                        tile=Tile(col=col, row=2 + row,
                                  tile_type=AIETileType.CoreTile),
                        stack_size=2048,
                    )
                )

        def sequence(cache_buf, out_buf, *handles):
            in_prods = handles[:COLUMNS]
            out_conss = handles[COLUMNS:]
            for col in range(COLUMNS):
                part = col % PARTITIONS
                tap = TensorAccessPattern(
                    (CACHE_WORDS,),
                    part * CHUNKS_PER_PARTITION * CHUNK_WORDS,
                    [CHUNKS_PER_PARTITION, CHUNK_WORDS],
                    [CHUNK_WORDS, 1],
                )
                in_prods[col].fill(cache_buf, tap=tap, wait=False)
            for col, cons in enumerate(out_conss):
                tap = TensorAccessPattern(
                    (OUT_WORDS,), col * ROWS, [ROWS], [1]
                )
                cons.drain(out_buf, tap=tap, wait=True)

        runtime_args = [cache_ty, out_ty]
        runtime_args += [fifo.prod() for fifo in in_l2]
        runtime_args += [fifo.cons() for fifo in out_fifos]
        runtime = iron.Runtime(sequence, runtime_args)
        return iron.Program(NPU2(), runtime, workers).resolve_program()

    return iron.jit(aiecc_flags=["--reclaim-runtime-bds"])(build_kernel)


def main() -> int:
    args = parse_args()
    cache_np = np.ones(CACHE_WORDS, dtype=np.int32)
    cache = iron.tensor(cache_np, dtype=np.int32, device="npu")
    out = iron.zeros((OUT_WORDS,), dtype=np.int32, device="npu")
    program = build(args.fifo_depth)
    from aie.utils.benchmark import run_iters

    bench = run_iters(program, cache, out, warmup=args.warmup, iters=args.iters)
    out.to("cpu")
    got = out.numpy()
    expected = CHUNKS_PER_PARTITION * CHUNK_WORDS
    if not np.all(got == expected):
        print(f"FAIL: checksum mismatch, got min {got.min()} max {got.max()}")
        print("got:", got.reshape(COLUMNS, ROWS))
        return 1
    stats = bench.npu or bench.dispatch or bench.e2e
    source = "npu" if bench.npu else "dispatch" if bench.dispatch else "e2e"
    median = stats.median_us
    traffic = COLUMNS * CHUNKS_PER_PARTITION * CHUNK_WORDS * 4
    gib_s = (traffic / (1024 ** 3)) / (median / 1e6)
    print(
        f"PASS: {COLUMNS}x{ROWS} tiles broadcast {traffic // 1024} KiB, "
        f"depth={args.fifo_depth}, {source} median {median:.1f} us, "
        f"{gib_s:.2f} GiB/s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
