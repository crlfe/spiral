#!/usr/bin/env python3
"""Partial-tail valid-key masking probe for the cache attention kernel."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from aie import iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron.controlflow import range_ as iron_range_
from aie.iron.device import NPU2, AIETileType, Tile
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cache_recurrence_probe as rec  # noqa: E402

OPS_SOURCE = HERE / "cache_attention_ops.aie.cc"
WRITE_SOURCE = HERE / "decode_attention_probe.aie.cc"
HEADS = rec.HEADS


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    return p.parse_args()


def build(head_dim, scale, total_keys):
    num_tiles = (total_keys + rec.TILE_KEYS - 1) // rec.TILE_KEYS
    capacity_keys = num_tiles * rec.TILE_KEYS
    valid_tail = total_keys - (num_tiles - 1) * rec.TILE_KEYS
    q_ty = np.ndarray[(head_dim,), np.dtype[bfloat16]]
    kv_ty = np.ndarray[(rec.TILE_KEYS * 2 * head_dim,), np.dtype[bfloat16]]
    out_ty = np.ndarray[(head_dim,), np.dtype[bfloat16]]
    cache_ty = np.ndarray[(2 * capacity_keys * head_dim,), np.dtype[bfloat16]]
    q_all_ty = np.ndarray[(HEADS * head_dim,), np.dtype[bfloat16]]
    out_all_ty = np.ndarray[(HEADS * head_dim,), np.dtype[bfloat16]]
    state_ty = np.ndarray[(16 + head_dim,), np.dtype[np.float32]]
    cfg_ty = np.ndarray[(1,), np.dtype[np.int32]]

    def build_program(cache: iron.InOut, q_all: iron.In, out_all: iron.Out):
        op = iron.ExternalFunction(
            "decode_cache_attention_state_op",
            arg_types=[q_ty, kv_ty, state_ty, np.int32, np.int32, cfg_ty],
            source_file=str(OPS_SOURCE),
            compile_flags=[
                f"-DATTN_HEAD_DIM={head_dim}",
                f"-DATTN_SCALE={float(scale)!r}f",
            ],
        )
        write = iron.ExternalFunction(
            "decode_attention_write",
            arg_types=[state_ty, q_ty],
            source_file=str(WRITE_SOURCE),
            compile_flags=[
                f"-DATTN_HEAD_DIM={head_dim}",
                f"-DATTN_SCALE={float(scale)!r}f",
                "-DDECODE_ATTN_WRITE",
            ],
        )
        kv_bytes = rec.TILE_KEYS * 2 * head_dim * 2
        kv_depth = 1 if kv_bytes >= 32768 else 2
        q_fifo = iron.ObjectFifo(q_ty, name="q", depth=1)
        kv_fifo = iron.ObjectFifo(kv_ty, name="kv", depth=kv_depth)
        out_fifo = iron.ObjectFifo(out_ty, name="out", depth=1)
        state = iron.Buffer(state_ty, name="state")
        cfg_full = iron.Buffer(
            cfg_ty, initial_value=np.array([rec.TILE_KEYS], dtype=np.int32),
            name="cfg_full",
        )
        cfg_tail = iron.Buffer(
            cfg_ty, initial_value=np.array([valid_tail], dtype=np.int32),
            name="cfg_tail",
        )

        def core(q_cons, kv_cons, out_prod, state, op, write,
                 cfg_full, cfg_tail):
            for _ in iron_range_(HEADS):
                q = q_cons.acquire(1)
                kv = kv_cons.acquire(1)
                op(q, kv, state, 0, 1, cfg_full)
                kv_cons.release(1)
                for _ in iron_range_(num_tiles - 2):
                    kv = kv_cons.acquire(1)
                    op(q, kv, state, 0, 0, cfg_full)
                    kv_cons.release(1)
                kv = kv_cons.acquire(1)
                op(q, kv, state, 0, 0, cfg_tail)
                kv_cons.release(1)
                out = out_prod.acquire(1)
                write(state, out)
                out_prod.release(1)
                q_cons.release(1)

        worker = iron.Worker(
            core,
            [q_fifo.cons(), kv_fifo.cons(), out_fifo.prod(), state,
             op, write, cfg_full, cfg_tail],
            tile=Tile(col=0, row=2, tile_type=AIETileType.CoreTile),
            stack_size=4096,
        )

        def sequence(cache_buf, q_buf, out_buf, q_prod, kv_prod, out_cons):
            kv_obj = rec.TILE_KEYS * 2 * head_dim
            for h in range(HEADS):
                q_prod.fill(
                    q_buf,
                    tap=TensorAccessPattern((HEADS * head_dim,),
                                            h * head_dim,
                                            [head_dim], [1]),
                    wait=True,
                )
                kv_prod.fill(
                    cache_buf,
                    tap=TensorAccessPattern((2 * capacity_keys * head_dim,),
                                            0, [num_tiles, kv_obj],
                                            [kv_obj, 1]),
                    wait=False,
                )
                out_cons.drain(
                    out_buf,
                    tap=TensorAccessPattern((HEADS * head_dim,),
                                            h * head_dim,
                                            [head_dim], [1]),
                    wait=True,
                )

        runtime = iron.Runtime(
            sequence,
            [cache_ty, q_all_ty, out_all_ty,
             q_fifo.prod(), kv_fifo.prod(), out_fifo.cons()],
        )
        return iron.Program(NPU2(), runtime, [worker]).resolve_program()

    return iron.jit(
        source_files=[str(OPS_SOURCE), str(WRITE_SOURCE)],
    )(build_program)


def run_case(name, d, total_keys):
    rng = np.random.default_rng(100 + d + total_keys)
    q = rng.normal(0.0, 1.0, (HEADS, d)).astype(np.float32)
    k = rng.normal(0.0, 1.0, (total_keys, d)).astype(np.float32)
    v = rng.normal(0.0, 1.0, (total_keys, d)).astype(np.float32)
    q = q.astype(bfloat16).astype(np.float32)
    k = k.astype(bfloat16).astype(np.float32)
    v = v.astype(bfloat16).astype(np.float32)
    capacity = ((total_keys + rec.TILE_KEYS - 1) // rec.TILE_KEYS) * rec.TILE_KEYS
    # Fill invalid tail slots with large non-zero values; masking must ignore.
    cache_k = np.zeros((capacity, d), dtype=np.float32)
    cache_v = np.zeros((capacity, d), dtype=np.float32)
    cache_k[:total_keys] = k
    cache_v[:total_keys] = v
    if capacity > total_keys:
        cache_k[total_keys:] = rng.normal(0.0, 5.0, (capacity - total_keys, d))
        cache_v[total_keys:] = rng.normal(0.0, 5.0, (capacity - total_keys, d))
    cache_np = np.concatenate([cache_k, cache_v], axis=1).astype(bfloat16)
    cache = iron.tensor(cache_np.reshape(-1), dtype=bfloat16, device="npu")
    cache.to("npu")
    expected = rec.expected_attention(q, k, v).astype(np.float32)
    program = build(d, 1.0, total_keys)
    q_t = iron.tensor(q.reshape(-1).astype(bfloat16), dtype=bfloat16,
                      device="npu")
    out_t = iron.zeros((HEADS * d,), dtype=bfloat16, device="npu")
    program(cache, q_t, out_t)
    out_t.to("cpu")
    actual = out_t.numpy().astype(np.float32).reshape(HEADS, d)
    diff = np.abs(actual - expected)
    rel = float(diff.max()) / float(np.max(np.abs(expected)))
    print(
        f"{name}: dim={d} keys={total_keys} tail={total_keys % rec.TILE_KEYS} "
        f"max_abs={diff.max():.6f} rel={rel:.6f}"
    )
    if not np.isfinite(diff).all() or rel > 0.02:
        print(f"FAIL: {name} partial tail outside tolerance")
        return False
    return True


def main() -> int:
    parse_args()
    ok = run_case("tail_swa", 256, 257)
    ok &= run_case("tail_dense", 512, 2057)
    if not ok:
        return 1
    print("PASS: partial-tail valid-key masking")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
