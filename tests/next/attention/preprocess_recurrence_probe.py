#!/usr/bin/env python3
"""End-to-end head preprocess + cache append + decode attention recurrence."""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
from aie import iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron.device import NPU2, AIETileType, Tile
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cache_recurrence_probe as rec  # noqa: E402

PRE_SOURCE = HERE.parents[2] / "src" / "next" / "npu" / "head_preprocess.aie.cc"
HEADS = rec.HEADS
MAX_DIM = 512


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--tokens", type=int, default=2)
    return p.parse_args()


def f32_bits(value):
    return struct.unpack("<i", struct.pack("<f", float(value)))[0]


def rope_table(head_dim, position, base):
    pairs = head_dim // 2
    theta_scale = np.float32(base) ** np.float32(-2.0 / head_dim)
    angles = np.empty(pairs, dtype=np.float32)
    theta = np.float32(position)
    for j in range(pairs):
        angles[j] = theta
        theta = np.float32(theta * theta_scale)
    return np.concatenate([
        np.cos(angles, dtype=np.float32),
        np.sin(angles, dtype=np.float32),
    ]).astype(np.float32)


def ref_norm_rope(x, gain, cs, eps=1e-6):
    x = x.astype(np.float32)
    half = x.shape[0] // 2
    scale = gain / np.sqrt(np.mean(x * x) + eps)
    ev = x[:half] * scale
    od = x[half:] * scale
    c = cs[:half]
    s = cs[half:]
    out = np.empty_like(x)
    out[:half] = ev * c - od * s
    out[half:] = ev * s + od * c
    return out


def ref_norm_copy(x, eps=1e-6):
    x = x.astype(np.float32)
    return x / np.sqrt(np.mean(x * x) + eps)


def ref_qkv(raw_q, raw_k, raw_v, position, head_dim, q_gain, k_gain, base):
    cs = rope_table(head_dim, position, base)
    q = np.stack([
        ref_norm_rope(raw_q[h], q_gain, cs) for h in range(HEADS)
    ])
    k = ref_norm_rope(raw_k, k_gain, cs)
    v = ref_norm_copy(raw_v)
    return q, k, v


def build_preprocess(head_dim, max_keys, cfg_words):
    cfg_ty = np.ndarray[(4,), np.dtype[np.int32]]
    row_ty = np.ndarray[(2 * head_dim,), np.dtype[bfloat16]]
    raw_ty = np.ndarray[((HEADS + 2) * MAX_DIM,), np.dtype[bfloat16]]
    cs_ty = np.ndarray[(MAX_DIM,), np.dtype[bfloat16]]
    q_ty = np.ndarray[(HEADS * head_dim,), np.dtype[bfloat16]]
    cache_ty = np.ndarray[(2 * max_keys * head_dim,), np.dtype[bfloat16]]

    def build_program(cache: iron.InOut, raw_qkv: iron.In, rope_cs: iron.In,
                      q_out: iron.Out, *, token: iron.DispatchTime[np.int32]):
        op = iron.ExternalFunction(
            "decode_head_preprocess",
            arg_types=[raw_ty, cs_ty, q_ty, row_ty, cfg_ty],
            source_file=str(PRE_SOURCE),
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

        def sequence(cache_buf, raw_buf, cs_buf, q_buf, token,
                     raw_prod, cs_prod, q_cons, kv_cons):
            row_off = (token % max_keys) * (2 * head_dim)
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
                tap=TensorAccessPattern((HEADS * head_dim,), 0,
                                        [HEADS * head_dim], [1]),
                wait=True,
            )
            kv_cons.drain(
                cache_buf,
                tap=TensorAccessPattern((2 * max_keys * head_dim,), row_off,
                                        [2 * head_dim], [1]),
                wait=True,
            )

        runtime = iron.Runtime(
            sequence,
            [cache_ty, raw_ty, cs_ty, q_ty, token,
             raw_fifo.prod(), cs_fifo.prod(), q_fifo.cons(), kv_fifo.cons()],
        )
        return iron.Program(NPU2(), runtime, [worker]).resolve_program()

    return iron.jit(source_files=[str(PRE_SOURCE)])(build_program)


def main() -> int:
    args = parse_args()
    meta = json.loads((args.fixture / "meta.json").read_text())
    d = meta["head_dim"]
    max_keys = meta["keys"]
    if meta["window"] != max_keys or max_keys % rec.TILE_KEYS != 0:
        raise SystemExit("recurrence probe expects a tile-aligned full ring")
    if d != 256:
        raise SystemExit("preprocess recurrence probe currently expects SWA 256")
    # Model constants: blk.0 attn_q_norm gain 0.984375, attn_k_norm 0.12695312.
    q_gain = 0.984375
    k_gain = 0.12695312
    base = 10000.0

    rng = np.random.default_rng(2026)
    # Historical slots 0..511, generated in the raw projection layout where Q/K
    # columns are pair-split [even | odd]; V columns stay in normal order.
    hist_q = rng.normal(0.0, 1.0, (max_keys, HEADS, d)).astype(np.float32)
    hist_k = rng.normal(0.0, 1.0, (max_keys, d)).astype(np.float32)
    hist_v = rng.normal(0.0, 1.0, (max_keys, d)).astype(np.float32)
    hist_q = hist_q.astype(bfloat16).astype(np.float32)
    hist_k = hist_k.astype(bfloat16).astype(np.float32)
    hist_v = hist_v.astype(bfloat16).astype(np.float32)

    cache_ref_k = np.zeros((max_keys, d), dtype=np.float32)
    cache_ref_v = np.zeros((max_keys, d), dtype=np.float32)
    cache_np = np.zeros((max_keys, 2 * d), dtype=np.float32)
    for pos in range(max_keys):
        _, k_ref, v_ref = ref_qkv(
            hist_q[pos], hist_k[pos], hist_v[pos], pos, d,
            q_gain, k_gain, base
        )
        cache_ref_k[pos] = k_ref
        cache_ref_v[pos] = v_ref
        cache_np[pos, :d] = k_ref
        cache_np[pos, d:] = v_ref

    cache = iron.tensor(
        cache_np.astype(bfloat16).reshape(-1), dtype=bfloat16
    )
    cache.to("npu")
    cfg = [d, f32_bits(1.0 / d), f32_bits(q_gain), f32_bits(k_gain)]
    pre_program = build_preprocess(d, max_keys, cfg)
    attention_program = rec.build_attention(d, meta["scale"], max_keys)

    def run_token(position, raw_q, raw_k, raw_v, expected_ref_k=None,
                  expected_ref_v=None):
        slot = position % max_keys
        cs = rope_table(d, position, base).astype(bfloat16)
        raw_qkv = np.concatenate([
            raw_q.reshape(-1), raw_k, raw_v
        ]).astype(bfloat16)
        raw_buf = np.zeros((HEADS + 2) * MAX_DIM, dtype=bfloat16)
        raw_buf[: (HEADS + 2) * d] = raw_qkv
        cs_buf = np.zeros(MAX_DIM, dtype=bfloat16)
        cs_buf[:d] = cs
        raw_t = iron.tensor(raw_buf, dtype=bfloat16, device="npu")
        cs_t = iron.tensor(cs_buf, dtype=bfloat16, device="npu")
        q_t = iron.zeros((HEADS * d,), dtype=bfloat16, device="npu")
        pre_program(cache, raw_t, cs_t, q_t, token=position)

        q_ref, k_ref, v_ref = ref_qkv(
            raw_q, raw_k, raw_v, position, d, q_gain, k_gain, base
        )
        if expected_ref_k is not None:
            cache_ref_k[slot] = expected_ref_k
            cache_ref_v[slot] = expected_ref_v
        else:
            cache_ref_k[slot] = k_ref
            cache_ref_v[slot] = v_ref
        expected = rec.expected_attention(
            q_ref, cache_ref_k, cache_ref_v
        ).astype(np.float32)

        out_t = iron.zeros((HEADS * d,), dtype=bfloat16, device="npu")
        # Attention consumes the device-resident q scratch BO from preprocess.
        attention_program(cache, q_t, out_t)
        if cache.device != "npu":
            raise RuntimeError(f"cache left device at token {position}")
        out_t.to("cpu")
        actual = out_t.numpy().astype(np.float32).reshape(HEADS, d)
        diff = np.abs(actual - expected)
        max_ref = float(np.max(np.abs(expected)))
        rel = float(diff.max()) / max_ref if max_ref else float(diff.max())
        print(f"token {position}: max_abs={diff.max():.6f} rel={rel:.6f}")
        return rel, q_ref

    worst = 0.0
    # First token rewrites slot 511 (same historical keys in the cache) and
    # exercises preprocess -> q scratch -> attention on the preloaded cache.
    rel, _ = run_token(max_keys - 1, hist_q[-1], hist_k[-1], hist_v[-1])
    worst = max(worst, rel)
    if not np.isfinite(rel) or rel > 0.02:
        print("FAIL: token 511 recurrence outside tolerance")
        return 1

    for step in range(args.tokens):
        pos = max_keys + step
        raw_q = rng.normal(0.0, 1.0, (HEADS, d)).astype(np.float32)
        raw_k = rng.normal(0.0, 1.0, (d,)).astype(np.float32)
        raw_v = rng.normal(0.0, 1.0, (d,)).astype(np.float32)
        raw_q = raw_q.astype(bfloat16).astype(np.float32)
        raw_k = raw_k.astype(bfloat16).astype(np.float32)
        raw_v = raw_v.astype(bfloat16).astype(np.float32)
        rel, _ = run_token(pos, raw_q, raw_k, raw_v)
        worst = max(worst, rel)
        if not np.isfinite(rel) or rel > 0.02:
            print(f"FAIL: token {pos} recurrence outside tolerance")
            return 1

    # Cache is only read back at the very end to verify persisted rows.
    cache.to("cpu")
    got = cache.numpy().reshape(max_keys, 2 * d)
    expected_cache = np.concatenate(
        [cache_ref_k, cache_ref_v], axis=1
    ).astype(bfloat16)
    mismatches = np.count_nonzero(got != expected_cache)
    if mismatches:
        # Device preprocess rounds differently from the f32 reference; check
        # relative cache error rather than exact equality.
        diff = np.abs(got.astype(np.float32) - expected_cache.astype(np.float32))
        cache_rel = float(diff.max()) / float(np.max(np.abs(expected_cache)))
        print(f"cache readback mismatches={mismatches} max_rel={cache_rel:.6f}")
        if cache_rel > 0.02:
            print("FAIL: persistent cache contents diverge")
            return 1
    print(
        f"PASS: preprocess cache recurrence {args.tokens + 1} tokens, "
        f"worst rel={worst:.6f}, cache device-resident"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
