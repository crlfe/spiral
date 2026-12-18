#!/usr/bin/env python3
"""Pipelined single-tile read probe for a persistent host-memory cache BO."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from aie import iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import InOut, Out
from aie.iron.controlflow import range_ as iron_range_
from aie.iron.device import NPU2, AIETileType, Tile

CHUNK_WORDS = 4096          # 16 KiB
CHUNKS = 32                 # 512 KiB
CACHE_WORDS = CHUNK_WORDS * CHUNKS


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--fifo-depth", type=int, default=2)
    return p.parse_args()


def build(fifo_depth: int):
    chunk_ty = np.ndarray[(CHUNK_WORDS,), np.dtype[np.int32]]
    out_chunk_ty = np.ndarray[(1,), np.dtype[np.int32]]
    cache_ty = np.ndarray[(CACHE_WORDS,), np.dtype[np.int32]]
    out_ty = np.ndarray[(CHUNKS,), np.dtype[np.int32]]

    def build_kernel(cache: InOut, out: Out):
        checksum = iron.ExternalFunction(
            "host_cache_checksum",
            arg_types=[chunk_ty, out_chunk_ty],
            source_string=f"""
#include <stdint.h>
extern "C" void host_cache_checksum(
    const int32_t *in, int32_t *out
) {{
  int32_t sum = 0;
  for (int i = 0; i < {CHUNK_WORDS}; ++i) sum += in[i];
  out[0] = sum;
}}
""",
        )
        in_fifo = iron.ObjectFifo(chunk_ty, name="cache_in", depth=fifo_depth)
        out_fifo = iron.ObjectFifo(out_chunk_ty, name="cache_out", depth=fifo_depth)

        def core(in_cons, out_prod, checksum):
            for _ in iron_range_(CHUNKS):
                ib = in_cons.acquire(1)
                ob = out_prod.acquire(1)
                checksum(ib, ob)
                in_cons.release(1)
                out_prod.release(1)

        worker = iron.Worker(
            core,
            [in_fifo.cons(), out_fifo.prod(), checksum],
            tile=Tile(col=0, row=2, tile_type=AIETileType.CoreTile),
            stack_size=2048,
        )

        def sequence(cache_buf, out_buf, inp_prod, out_cons):
            for chunk in range(CHUNKS):
                in_tap = TensorAccessPattern(
                    (CACHE_WORDS,), chunk * CHUNK_WORDS, [CHUNK_WORDS], [1]
                )
                out_tap = TensorAccessPattern(
                    (CHUNKS,), chunk, [1], [1]
                )
                inp_prod.fill(cache_buf, tap=in_tap, wait=False)
                out_cons.drain(out_buf, tap=out_tap, wait=False)

        runtime = iron.Runtime(
            sequence,
            [cache_ty, out_ty, in_fifo.prod(), out_fifo.cons()],
        )
        return iron.Program(NPU2(), runtime, [worker]).resolve_program()

    return iron.jit(aiecc_flags=["--reclaim-runtime-bds"])(build_kernel)


def main() -> int:
    args = parse_args()
    cache_np = np.ones(CACHE_WORDS, dtype=np.int32)
    cache = iron.tensor(cache_np, dtype=np.int32, device="npu")
    out = iron.zeros((CHUNKS,), dtype=np.int32, device="npu")
    program = build(args.fifo_depth)
    from aie.utils.benchmark import run_iters

    bench = run_iters(program, cache, out, warmup=args.warmup, iters=args.iters)
    out.to("cpu")
    got = out.numpy()
    if not np.all(got == CHUNK_WORDS):
        print(f"FAIL: checksum mismatch, got min {got.min()} max {got.max()}")
        return 1
    stats = bench.npu or bench.dispatch or bench.e2e
    source = "npu" if bench.npu else "dispatch" if bench.dispatch else "e2e"
    median = stats.median_us
    gib_s = (CACHE_WORDS * 4 / (1024 ** 3)) / (median / 1e6)
    print(
        f"PASS: {CACHE_WORDS * 4 // 1024} KiB persistent cache reads, "
        f"depth={args.fifo_depth}, {source} median {median:.1f} us, "
        f"{gib_s:.2f} GiB/s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
