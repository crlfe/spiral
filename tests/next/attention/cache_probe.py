#!/usr/bin/env python3
"""Probe repeated device reads/writes of a persistent host-memory cache BO.

A 512 KiB InOut host buffer is split into 8 KiB chunks. One compute tile reads
each chunk through an ObjectFifo, increments every int32 word with an external
kernel, and drains it back into the same host buffer. The program is invoked
repeatedly with the same NpuTensor; the CPU does not touch the tensor between
calls. A final single CPU read verifies that every word was incremented once
per dispatch.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from aie import iron
from aie.iron import InOut
from aie.iron.device import NPU2
from aie.iron.device import Tile, AIETileType
from aie.helpers.taplib import TensorAccessPattern

CHUNK_WORDS = 4096          # 16 KiB
CHUNKS = 32                 # 512 KiB
CACHE_WORDS = CHUNK_WORDS * CHUNKS


def build():
    chunk_ty = np.ndarray[(CHUNK_WORDS,), np.dtype[np.int32]]
    cache_ty = np.ndarray[(CACHE_WORDS,), np.dtype[np.int32]]

    def build_kernel(cache: InOut):
        add_one = iron.ExternalFunction(
            "host_cache_add_one",
            arg_types=[chunk_ty, chunk_ty],
            source_string=f"""
#include <stdint.h>
extern "C" void host_cache_add_one(
    const int32_t *in, int32_t *out
) {{
  for (int i = 0; i < {CHUNK_WORDS}; ++i) out[i] = in[i] + 1;
}}
""",
        )
        in_fifo = iron.ObjectFifo(chunk_ty, name="cache_in", depth=1)
        out_fifo = iron.ObjectFifo(chunk_ty, name="cache_out", depth=1)

        def core(in_cons, out_prod, add_one):
            ib = in_cons.acquire(1)
            ob = out_prod.acquire(1)
            add_one(ib, ob)
            in_cons.release(1)
            out_prod.release(1)

        worker = iron.Worker(
            core,
            [in_fifo.cons(), out_fifo.prod(), add_one],
            tile=Tile(col=0, row=2, tile_type=AIETileType.CoreTile),
            stack_size=2048,
        )

        def sequence(cache_buf, inp_prod, out_cons):
            for chunk in range(CHUNKS):
                tap = TensorAccessPattern(
                    (CACHE_WORDS,),
                    chunk * CHUNK_WORDS,
                    [CHUNK_WORDS],
                    [1],
                )
                inp_prod.fill(cache_buf, tap=tap, wait=False)
                out_cons.drain(cache_buf, tap=tap, wait=True)

        runtime = iron.Runtime(
            sequence,
            [cache_ty, in_fifo.prod(), out_fifo.cons()],
        )
        return iron.Program(NPU2(), runtime, [worker]).resolve_program()

    return iron.jit(aiecc_flags=["--reclaim-runtime-bds"])(build_kernel)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--iters", type=int, default=8)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cache = iron.tensor(np.zeros(CACHE_WORDS, dtype=np.int32), dtype=np.int32)
    # Force one initial upload, then leave the BO device-resident.
    cache.to("npu")
    program = build()
    from aie.utils.benchmark import run_iters

    bench = run_iters(program, cache, warmup=0, iters=args.iters)
    stats = bench.npu or bench.dispatch or bench.e2e
    if cache.device != "npu":
        print(f"WARNING: cache residency after calls is {cache.device}")
    cache.to("cpu")
    got = cache.numpy()
    expected = np.full(CACHE_WORDS, args.iters, dtype=np.int32)
    if not np.array_equal(got, expected):
        print(f"FAIL: cache not incremented exactly {args.iters} times; "
              f"min={got.min()} max={got.max()}")
        return 1
    source = "npu" if bench.npu else "dispatch" if bench.dispatch else "e2e"
    print(
        f"PASS: persistent {CACHE_WORDS * 4 // 1024} KiB host cache, "
        f"{args.iters} dispatches, {source} median {stats.median_us:.1f} us"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
