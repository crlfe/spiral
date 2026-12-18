#!/usr/bin/env python3
"""Single-tile-per-head decode-attention probe against a generated fixture."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from aie import iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron.controlflow import range_ as iron_range_
from aie.iron.device import NPU2, AIETileType, Tile
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "attention_ops.aie.cc"
HEADS = 8
TILE_KEYS = 16


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--iters", type=int, default=3)
    return p.parse_args()


def pack_kv_tiles(k, v, head_dim):
    keys = k.shape[0]
    tiles = keys // TILE_KEYS
    out = np.empty((tiles, 2, TILE_KEYS, head_dim), dtype=bfloat16)
    for t in range(tiles):
        lo = t * TILE_KEYS
        out[t, 0] = k[lo:lo + TILE_KEYS]
        out[t, 1] = v[lo:lo + TILE_KEYS]
    return out.reshape(-1)


def build(head_dim, scale, num_tiles):
    q_ty = np.ndarray[(head_dim,), np.dtype[bfloat16]]
    kv_ty = np.ndarray[(2 * TILE_KEYS * head_dim,), np.dtype[bfloat16]]
    out_ty = np.ndarray[(head_dim,), np.dtype[bfloat16]]
    q_all_ty = np.ndarray[(HEADS * head_dim,), np.dtype[bfloat16]]
    kv_all_ty = np.ndarray[(num_tiles * 2 * TILE_KEYS * head_dim,), np.dtype[bfloat16]]
    out_all_ty = np.ndarray[(HEADS * head_dim,), np.dtype[bfloat16]]
    state_ty = np.ndarray[(16 + head_dim,), np.dtype[np.float32]]

    def build_kernel(q_all: iron.In, kv_all: iron.In, out_all: iron.Out):
        tile = iron.ExternalFunction(
            "decode_attention_state_op",
            arg_types=[q_ty, kv_ty, state_ty, np.int32, np.int32],
            source_file=str(SOURCE),
            compile_flags=[f"-DATTN_HEAD_DIM={head_dim}",
                           f"-DATTN_SCALE={float(scale)!r}f"],
        )
        write = iron.ExternalFunction(
            "decode_attention_write", arg_types=[state_ty, out_ty],
            source_file=str(HERE / "decode_attention_probe.aie.cc"),
            compile_flags=[f"-DATTN_HEAD_DIM={head_dim}",
                           f"-DATTN_SCALE={float(scale)!r}f",
                           "-DDECODE_ATTN_WRITE"],
        )
        q_fifo = iron.ObjectFifo(q_ty, name="q", depth=1)
        kv_fifo = iron.ObjectFifo(kv_ty, name="kv", depth=1)
        out_fifo = iron.ObjectFifo(out_ty, name="out", depth=1)
        state = iron.Buffer(state_ty, name="state")

        def core(q_cons, kv_cons, out_prod, state, tile, write):
            for _ in iron_range_(HEADS):
                q = q_cons.acquire(1)
                kv = kv_cons.acquire(1)
                tile(q, kv, state, 0, 1)
                kv_cons.release(1)
                for _ in iron_range_(num_tiles - 1):
                    kv = kv_cons.acquire(1)
                    tile(q, kv, state, 0, 0)
                    kv_cons.release(1)
                out = out_prod.acquire(1)
                write(state, out)
                out_prod.release(1)
                q_cons.release(1)

        worker = iron.Worker(
            core,
            [q_fifo.cons(), kv_fifo.cons(), out_fifo.prod(), state,
             tile, write],
            tile=Tile(col=0, row=2, tile_type=AIETileType.CoreTile),
            stack_size=4096,
        )

        def sequence(q_buf, kv_buf, out_buf, q_prod, kv_prod, out_cons):
            for h in range(HEADS):
                q_tap = TensorAccessPattern(
                    (HEADS * head_dim,), h * head_dim, [head_dim], [1]
                )
                q_prod.fill(q_buf, tap=q_tap, wait=True)
                for t in range(num_tiles):
                    kv_tap = TensorAccessPattern(
                        (num_tiles * 2 * TILE_KEYS * head_dim,),
                        t * 2 * TILE_KEYS * head_dim,
                        [2 * TILE_KEYS * head_dim], [1],
                    )
                    kv_prod.fill(kv_buf, tap=kv_tap, wait=False)
                out_tap = TensorAccessPattern(
                    (HEADS * head_dim,), h * head_dim, [head_dim], [1]
                )
                out_cons.drain(out_buf, tap=out_tap, wait=True)

        runtime = iron.Runtime(
            sequence,
            [q_all_ty, kv_all_ty, out_all_ty,
             q_fifo.prod(), kv_fifo.prod(), out_fifo.cons()],
        )
        return iron.Program(NPU2(), runtime, [worker]).resolve_program()

    return iron.jit(aiecc_flags=["--reclaim-runtime-bds"])(build_kernel)


def main() -> int:
    args = parse_args()
    meta = json.loads((args.fixture / "meta.json").read_text())
    d = meta["head_dim"]
    q = np.fromfile(args.fixture / "q.bin", dtype=bfloat16).reshape(HEADS, d)
    k = np.fromfile(args.fixture / "k_cache.bin", dtype=bfloat16).reshape(
        meta["keys"], d
    )
    v = np.fromfile(args.fixture / "v_cache.bin", dtype=bfloat16).reshape(
        meta["keys"], d
    )
    expected = np.fromfile(args.fixture / "expected_f32.bin",
                           dtype=np.float32).reshape(HEADS, d)
    num_tiles = meta["keys"] // TILE_KEYS
    kv = pack_kv_tiles(k, v, d)
    program = build(d, meta["scale"], num_tiles)
    q_t = iron.tensor(q.reshape(-1), dtype=bfloat16, device="npu")
    kv_t = iron.tensor(kv, dtype=bfloat16, device="npu")
    out = iron.zeros((HEADS * d,), dtype=bfloat16, device="npu")
    from aie.utils.benchmark import run_iters

    bench = run_iters(program, q_t, kv_t, out, warmup=1, iters=args.iters)
    out.to("cpu")
    actual = out.numpy().astype(np.float32).reshape(HEADS, d)
    diff = np.abs(actual - expected)
    max_ref = float(np.max(np.abs(expected)))
    rel = float(diff.max()) / max_ref if max_ref else float(diff.max())
    stats = bench.npu or bench.dispatch or bench.e2e
    print(
        f"fixture dim={d} keys={meta['keys']} window={meta['window']} "
        f"max_abs={diff.max():.6f} rel={rel:.6f} "
        f"npu_median={stats.median_us:.1f} us"
    )
    if not np.isfinite(diff).all() or rel > 0.02:
        print("FAIL: decode attention probe outside tolerance")
        return 1
    print("PASS: single-tile-per-head decode attention fixture")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
