#!/usr/bin/env python3
"""Head-local Q/K/V RMSNorm + RoPE preprocess kernel probe."""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
from aie import iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron.device import NPU2, AIETileType, Tile
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[2] / "src" / "next" / "npu" / "head_preprocess.aie.cc"
HEADS = 8
MAX_DIM = 512


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--iters", type=int, default=2)
    return p.parse_args()


def rope_table(head_dim, position, base, factors=None):
    pairs = head_dim // 2
    theta_scale = np.float32(base) ** np.float32(-2.0 / head_dim)
    angles = np.empty(pairs, dtype=np.float32)
    theta = np.float32(position)
    for j in range(pairs):
        ff = np.float32(1.0 if factors is None else factors[j])
        angles[j] = theta / ff
        theta = np.float32(theta * theta_scale)
    cos = np.cos(angles, dtype=np.float32)
    sin = np.sin(angles, dtype=np.float32)
    return np.concatenate([cos, sin]).astype(np.float32)


def f32_bits(value):
    return struct.unpack("<i", struct.pack("<f", float(value)))[0]


def reference(raw_qkv, cs, head_dim, q_gain, k_gain, eps=1e-6):
    raw = raw_qkv.astype(np.float32)
    half = head_dim // 2
    cos = cs[:half]
    sin = cs[half:]

    def norm_rope(x, gain):
        scale = gain / np.sqrt(np.mean(x * x) + eps)
        y = x * scale
        ev = y[:half]
        od = y[half:]
        out = np.empty_like(y)
        out[:half] = ev * cos - od * sin
        out[half:] = ev * sin + od * cos
        return out

    q = np.stack([
        norm_rope(raw[h * head_dim:(h + 1) * head_dim], q_gain)
        for h in range(HEADS)
    ])
    k = norm_rope(raw[HEADS * head_dim:(HEADS + 1) * head_dim], k_gain)
    v_in = raw[(HEADS + 1) * head_dim:(HEADS + 2) * head_dim]
    v = v_in / np.sqrt(np.mean(v_in * v_in) + eps)
    kv = np.concatenate([k, v])
    return q.reshape(-1), kv


def build(cfg_words):
    cfg_ty = np.ndarray[(4,), np.dtype[np.int32]]
    row_ty = np.ndarray[(2 * MAX_DIM,), np.dtype[bfloat16]]
    raw_ty = np.ndarray[((HEADS + 2) * MAX_DIM,), np.dtype[bfloat16]]
    cs_ty = np.ndarray[(MAX_DIM,), np.dtype[bfloat16]]
    q_ty = np.ndarray[(HEADS * MAX_DIM,), np.dtype[bfloat16]]

    def build_program(raw_qkv: iron.In, rope_cs: iron.In,
                      q_out: iron.Out, kv_out: iron.Out):
        op = iron.ExternalFunction(
            "decode_head_preprocess",
            arg_types=[raw_ty, cs_ty, q_ty, row_ty, cfg_ty],
            source_file=str(SOURCE),
            compile_flags=[f"-DATTN_EPS={1e-6!r}f"],
        )
        cfg = iron.Buffer(cfg_ty, initial_value=np.array(cfg_words, np.int32),
                          name="cfg")
        raw_fifo = iron.ObjectFifo(raw_ty, name="raw_qkv", depth=1)
        cs_fifo = iron.ObjectFifo(cs_ty, name="rope_cs", depth=1)
        q_fifo = iron.ObjectFifo(q_ty, name="q_out", depth=1)
        kv_fifo = iron.ObjectFifo(row_ty, name="kv_out", depth=1)

        def core(raw_cons, cs_cons, q_prod, kv_prod, op, cfg):
            raw = raw_cons.acquire(1)
            cs = cs_cons.acquire(1)
            q = q_prod.acquire(1)
            kv = kv_prod.acquire(1)
            op(raw, cs, q, kv, cfg)
            kv_prod.release(1)
            q_prod.release(1)
            cs_cons.release(1)
            raw_cons.release(1)

        worker = iron.Worker(
            core,
            [raw_fifo.cons(), cs_fifo.cons(), q_fifo.prod(),
             kv_fifo.prod(), op, cfg],
            tile=Tile(col=0, row=2, tile_type=AIETileType.CoreTile),
            stack_size=4096,
        )

        def sequence(raw_buf, cs_buf, q_buf, kv_buf,
                     raw_prod, cs_prod, q_cons, kv_cons):
            raw_prod.fill(
                raw_buf,
                tap=TensorAccessPattern(((HEADS + 2) * MAX_DIM,), 0,
                                        [(HEADS + 2) * MAX_DIM], [1]),
                wait=False,
            )
            cs_prod.fill(
                cs_buf,
                tap=TensorAccessPattern((MAX_DIM,), 0, [MAX_DIM], [1]),
                wait=False,
            )
            q_cons.drain(
                q_buf,
                tap=TensorAccessPattern((HEADS * MAX_DIM,), 0,
                                        [HEADS * MAX_DIM], [1]),
                wait=True,
            )
            kv_cons.drain(
                kv_buf,
                tap=TensorAccessPattern((2 * MAX_DIM,), 0,
                                        [2 * MAX_DIM], [1]),
                wait=True,
            )

        runtime = iron.Runtime(
            sequence,
            [raw_ty, cs_ty, q_ty, row_ty,
             raw_fifo.prod(), cs_fifo.prod(), q_fifo.cons(), kv_fifo.cons()],
        )
        return iron.Program(NPU2(), runtime, [worker]).resolve_program()

    return iron.jit(source_files=[str(SOURCE)])(build_program)


def run_case(name, head_dim, position, base, factors, q_gain, k_gain):
    rng = np.random.default_rng(7 if head_dim == 256 else 11)
    raw = rng.normal(0.0, 1.0, (HEADS + 2, head_dim)).astype(np.float32)
    raw = raw.astype(bfloat16).astype(np.float32).reshape(-1)
    cs = rope_table(head_dim, position, base, factors).astype(bfloat16)
    expected_q, expected_kv = reference(
        raw, cs.astype(np.float32), head_dim, q_gain, k_gain)
    cfg = [head_dim, f32_bits(1.0 / head_dim),
           f32_bits(q_gain), f32_bits(k_gain)]
    program = build(cfg)
    raw_buf = np.zeros((HEADS + 2) * MAX_DIM, dtype=bfloat16)
    raw_buf[: (HEADS + 2) * head_dim] = raw.astype(bfloat16)
    cs_buf = np.zeros(MAX_DIM, dtype=bfloat16)
    cs_buf[:head_dim] = cs
    raw_t = iron.tensor(raw_buf, dtype=bfloat16, device="npu")
    cs_t = iron.tensor(cs_buf, dtype=bfloat16, device="npu")
    q_t = iron.zeros((HEADS * MAX_DIM,), dtype=bfloat16, device="npu")
    kv_t = iron.zeros((2 * MAX_DIM,), dtype=bfloat16, device="npu")
    program(raw_t, cs_t, q_t, kv_t)
    q_t.to("cpu")
    kv_t.to("cpu")
    actual_q = q_t.numpy().astype(np.float32)[: HEADS * head_dim]
    actual_kv = kv_t.numpy().astype(np.float32)[: 2 * head_dim]
    for label, actual, expected in (("q", actual_q, expected_q),
                                    ("kv", actual_kv, expected_kv)):
        diff = np.abs(actual - expected)
        max_ref = float(np.max(np.abs(expected)))
        rel = float(diff.max()) / max_ref if max_ref else float(diff.max())
        print(f"{name} {label}: max_abs={diff.max():.6f} rel={rel:.6f}")
        if not np.isfinite(diff).all() or rel > 0.02:
            print(f"FAIL: {name} {label} preprocess outside tolerance")
            return False
    return True


def main() -> int:
    args = parse_args()
    dense_factors = np.ones(256, dtype=np.float32)
    dense_factors[64:] = 1e30
    ok = run_case("swa", 256, 511, 10000.0, None,
                  0.984375, 0.12695312)
    ok &= run_case("dense", 512, 123, 1000000.0, dense_factors,
                   0.96484375, 0.064941406)
    if not ok:
        return 1
    print("PASS: head preprocess SWA + dense")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
