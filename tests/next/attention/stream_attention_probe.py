#!/usr/bin/env python3
"""Per-key streaming cache attention probe over one compute tile."""

from __future__ import annotations

import argparse
import json
import struct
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

OPS_SOURCE = HERE.parents[2] / "src" / "next" / "npu" / "attention_stream.aie.cc"
WRITE_SOURCE = HERE / "decode_attention_probe.aie.cc"
HEADS = rec.HEADS
TILE_KEYS = rec.TILE_KEYS


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--iters", type=int, default=2)
    p.add_argument("--rows", type=int, default=1)
    return p.parse_args()


def bits(v):
    return struct.unpack("<i", struct.pack("<f", float(v)))[0]


def build(head_dim, scale, rows_per_object, num_keys):
    cfg_ty = np.ndarray[(4,), np.dtype[np.int32]]
    q_ty = np.ndarray[(head_dim,), np.dtype[bfloat16]]
    row_ty = np.ndarray[(rows_per_object * 2 * head_dim,),
                        np.dtype[bfloat16]]
    out_ty = np.ndarray[(head_dim,), np.dtype[bfloat16]]

    def build_program(kv_all: iron.In, q_all: iron.In, out_all: iron.Out):
        op = iron.ExternalFunction(
            "decode_stream_attention_state_op",
            arg_types=[q_ty, row_ty, np.ndarray[(16 + 512,), np.dtype[np.float32]],
                       np.int32, np.int32, cfg_ty],
            source_file=str(OPS_SOURCE),
        )
        write = iron.ExternalFunction(
            "decode_attention_write",
            arg_types=[np.ndarray[(16 + 512,), np.dtype[np.float32]], q_ty],
            source_file=str(WRITE_SOURCE),
            compile_flags=[f"-DATTN_HEAD_DIM={head_dim}",
                           f"-DATTN_SCALE={float(scale)!r}f",
                           "-DDECODE_ATTN_WRITE"],
        )
        kv_buf_ty = np.ndarray[(num_keys * rows_per_object * 2 * head_dim,),
                               np.dtype[bfloat16]]
        q_all_ty = np.ndarray[(HEADS * head_dim,), np.dtype[bfloat16]]
        out_all_ty = np.ndarray[(HEADS * head_dim,), np.dtype[bfloat16]]
        state_ty = np.ndarray[(16 + 512,), np.dtype[np.float32]]
        q_fifo = iron.ObjectFifo(q_ty, name="q", depth=1)
        kv_fifo = iron.ObjectFifo(row_ty, name="kv", depth=2)
        out_fifo = iron.ObjectFifo(out_ty, name="out", depth=1)
        state = iron.Buffer(state_ty, name="state")
        cfg = iron.Buffer(cfg_ty, initial_value=np.array(
            [head_dim, bits(scale), rows_per_object, 0], np.int32),
            name="cfg")

        def core(q_cons, kv_cons, out_prod, state, op, write, cfg):
            for _ in iron_range_(HEADS):
                q = q_cons.acquire(1)
                kv = kv_cons.acquire(1)
                op(q, kv, state, 0, 1, cfg)
                kv_cons.release(1)
                for _ in iron_range_(num_keys - 1):
                    kv = kv_cons.acquire(1)
                    op(q, kv, state, 0, 0, cfg)
                    kv_cons.release(1)
                out = out_prod.acquire(1)
                write(state, out)
                out_prod.release(1)
                q_cons.release(1)

        worker = iron.Worker(
            core,
            [q_fifo.cons(), kv_fifo.cons(), out_fifo.prod(), state,
             op, write, cfg],
            tile=Tile(col=0, row=2, tile_type=AIETileType.CoreTile),
            stack_size=4096,
        )

        def sequence(kv_buf, q_buf, out_buf, kv_prod, q_prod, out_cons):
            row_obj = rows_per_object * 2 * head_dim
            for h in range(HEADS):
                kv_prod.fill(
                    kv_buf,
                    tap=TensorAccessPattern(
                        (num_keys * row_obj,), 0,
                        [num_keys, row_obj], [row_obj, 1]),
                    wait=False,
                )
                q_prod.fill(
                    q_buf,
                    tap=TensorAccessPattern(
                        (HEADS * head_dim,), h * head_dim,
                        [head_dim], [1]),
                    wait=True,
                )
                out_cons.drain(
                    out_buf,
                    tap=TensorAccessPattern(
                        (HEADS * head_dim,), h * head_dim,
                        [head_dim], [1]),
                    wait=True,
                )

        runtime = iron.Runtime(
            sequence,
            [kv_buf_ty, q_all_ty, out_all_ty,
             kv_fifo.prod(), q_fifo.prod(), out_fifo.cons()],
        )
        return iron.Program(NPU2(), runtime, [worker]).resolve_program()

    return iron.jit(
        source_files=[str(OPS_SOURCE), str(WRITE_SOURCE)]
    )(build_program)


def run_case(fixture: Path, iters: int, rows_per_object: int):
    meta = json.loads((fixture / "meta.json").read_text())
    d = meta["head_dim"]
    num_keys = meta["keys"]
    if num_keys % rows_per_object:
        raise SystemExit("key count must be divisible by rows per object")
    q = np.fromfile(fixture / "q.bin",
                    dtype=bfloat16).reshape(HEADS, d)
    k = np.fromfile(fixture / "k_cache.bin",
                    dtype=bfloat16).reshape(num_keys, d)
    v = np.fromfile(fixture / "v_cache.bin",
                    dtype=bfloat16).reshape(num_keys, d)
    expected = np.fromfile(fixture / "expected_f32.bin",
                           dtype=np.float32).reshape(HEADS, d)
    # One row object per key (row-interleaved [K | V]).
    kv = np.concatenate([k, v], axis=1).astype(bfloat16).reshape(-1)
    objects = num_keys // rows_per_object
    program = build(d, meta["scale"], rows_per_object, objects)
    kv_t = iron.tensor(kv, dtype=bfloat16, device="npu")
    q_t = iron.tensor(q.reshape(-1), dtype=bfloat16, device="npu")
    out = iron.zeros((HEADS * d,), dtype=bfloat16, device="npu")
    from aie.utils.benchmark import run_iters

    bench = run_iters(program, kv_t, q_t, out, warmup=1, iters=iters)
    out.to("cpu")
    actual = out.numpy().astype(np.float32).reshape(HEADS, d)
    diff = np.abs(actual - expected)
    max_ref = float(np.max(np.abs(expected)))
    rel = float(diff.max()) / max_ref if max_ref else float(diff.max())
    stats = bench.npu or bench.dispatch or bench.e2e
    print(f"stream dim={d} keys={num_keys} rows/obj={rows_per_object} "
          f"rel={rel:.6f} npu_median={stats.median_us:.1f} us")
    return rel


def main() -> int:
    args = parse_args()
    rel = run_case(args.fixture, args.iters, args.rows)
    if not np.isfinite(rel) or rel > 0.02:
        print("FAIL: streaming attention outside tolerance")
        return 1
    print("PASS: per-key streaming attention matches fixture")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
