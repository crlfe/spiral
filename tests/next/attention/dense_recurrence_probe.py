#!/usr/bin/env python3
"""Dense (D=512) linear-cache append + full-attention recurrence probe."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from aie import iron
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cache_recurrence_probe as rec  # noqa: E402
import preprocess_recurrence_probe as pre  # noqa: E402

HEADS = rec.HEADS
NEW_TOKENS = rec.TILE_KEYS


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--fixture", type=Path, required=True)
    return p.parse_args()


def rope_table(head_dim, position, base, factors):
    pairs = head_dim // 2
    theta_scale = np.float32(base) ** np.float32(-2.0 / head_dim)
    angles = np.empty(pairs, dtype=np.float32)
    theta = np.float32(position)
    for j in range(pairs):
        ff = np.float32(factors[j])
        angles[j] = theta / ff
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


def main() -> int:
    args = parse_args()
    meta = json.loads((args.fixture / "meta.json").read_text())
    d = meta["head_dim"]
    max_keys = meta["keys"]
    if d != 512 or meta["window"] != 0:
        raise SystemExit("dense recurrence probe expects dense D=512 fixture")
    capacity = max_keys + NEW_TOKENS
    if capacity % rec.TILE_KEYS != 0:
        raise SystemExit("capacity must be tile aligned")
    # Model constants: blk.4 dense attn_q_norm 0.96484375, attn_k_norm
    # 0.064941406; rope_freqs is 1 for 64 pairs then 1e30 for the rest.
    q_gain = 0.96484375
    k_gain = 0.064941406
    base = 1000000.0
    factors = np.ones(d // 2, dtype=np.float32)
    factors[64:] = 1e30

    rng = np.random.default_rng(4096)
    hist_k = rng.normal(0.0, 1.0, (max_keys, d)).astype(np.float32)
    hist_v = rng.normal(0.0, 1.0, (max_keys, d)).astype(np.float32)
    hist_k = hist_k.astype(bfloat16).astype(np.float32)
    hist_v = hist_v.astype(bfloat16).astype(np.float32)

    cache_ref_k = np.zeros((capacity, d), dtype=np.float32)
    cache_ref_v = np.zeros((capacity, d), dtype=np.float32)
    cache_np = np.zeros((capacity, 2 * d), dtype=np.float32)
    for pos in range(max_keys):
        cs = rope_table(d, pos, base, factors)
        k_ref = ref_norm_rope(hist_k[pos], k_gain, cs)
        v_ref = ref_norm_copy(hist_v[pos])
        cache_ref_k[pos] = k_ref
        cache_ref_v[pos] = v_ref
        cache_np[pos, :d] = k_ref
        cache_np[pos, d:] = v_ref

    cache = iron.tensor(
        cache_np.astype(bfloat16).reshape(-1), dtype=bfloat16
    )
    cache.to("npu")
    cfg = [
        d, pre.f32_bits(1.0 / d), pre.f32_bits(q_gain),
        pre.f32_bits(k_gain),
    ]
    pre_program = pre.build_preprocess(d, capacity, cfg)
    attention_program = rec.build_attention(d, meta["scale"], capacity)

    final_pos = capacity - 1
    worst_rel = 0.0
    for pos in range(max_keys, capacity):
        raw_q = rng.normal(0.0, 1.0, (HEADS, d)).astype(np.float32)
        raw_k = rng.normal(0.0, 1.0, (d,)).astype(np.float32)
        raw_v = rng.normal(0.0, 1.0, (d,)).astype(np.float32)
        raw_q = raw_q.astype(bfloat16).astype(np.float32)
        raw_k = raw_k.astype(bfloat16).astype(np.float32)
        raw_v = raw_v.astype(bfloat16).astype(np.float32)
        cs = rope_table(d, pos, base, factors)
        cs_bf16 = cs.astype(bfloat16)
        raw_qkv = np.concatenate([
            raw_q.reshape(-1), raw_k, raw_v
        ]).astype(bfloat16)
        raw_t = iron.tensor(raw_qkv, dtype=bfloat16, device="npu")
        cs_t = iron.tensor(cs_bf16, dtype=bfloat16, device="npu")
        q_t = iron.zeros((HEADS * d,), dtype=bfloat16, device="npu")
        pre_program(cache, raw_t, cs_t, q_t, token=pos)
        if cache.device != "npu":
            print(f"FAIL: cache left device at token {pos}")
            return 1
        cache_ref_k[pos] = ref_norm_rope(raw_k, k_gain, cs)
        cache_ref_v[pos] = ref_norm_copy(raw_v)

        if pos == final_pos:
            q_ref = np.stack([
                ref_norm_rope(raw_q[h], q_gain, cs) for h in range(HEADS)
            ])
            expected = rec.expected_attention(
                q_ref, cache_ref_k, cache_ref_v
            ).astype(np.float32)
            out_t = iron.zeros((HEADS * d,), dtype=bfloat16, device="npu")
            attention_program(cache, q_t, out_t)
            out_t.to("cpu")
            actual = out_t.numpy().astype(np.float32).reshape(HEADS, d)
            diff = np.abs(actual - expected)
            max_ref = float(np.max(np.abs(expected)))
            rel = float(diff.max()) / max_ref if max_ref else float(diff.max())
            print(
                f"dense token {pos} keys={capacity}: "
                f"max_abs={diff.max():.6f} rel={rel:.6f}"
            )
            worst_rel = rel
            if not np.isfinite(diff).all() or rel > 0.02:
                print("FAIL: dense recurrence attention outside tolerance")
                return 1

    cache.to("cpu")
    got = cache.numpy().reshape(capacity, 2 * d)
    expected_cache = np.concatenate(
        [cache_ref_k, cache_ref_v], axis=1
    ).astype(bfloat16)
    diff = np.abs(got.astype(np.float32) - expected_cache.astype(np.float32))
    cache_rel = float(diff.max()) / float(np.max(np.abs(expected_cache)))
    if cache_rel > 0.02:
        print(f"FAIL: dense cache contents diverge rel={cache_rel:.6f}")
        return 1
    print(
        f"PASS: dense linear cache +{NEW_TOKENS} tokens, worst rel={worst_rel:.6f}, "
        f"cache_rel={cache_rel:.6f}, cache device-resident"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
