#!/usr/bin/env python3
"""Generate a synthetic Gemma 4 E2B decode-attention reference fixture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import ml_dtypes
import numpy as np

BF16 = np.dtype(ml_dtypes.bfloat16)
HEADS = 8
KV_HEADS = 1

# Gemma 4 E2B sets f_attention_scale = 1.0 (no 1/sqrt(D) pre-scale).
ATTENTION_SCALE = 1.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--head-dim", type=int, choices=(256, 512), default=256)
    p.add_argument("--keys", type=int, default=512,
                   help="number of keys currently in cache")
    p.add_argument("--window", type=int, default=512,
                   help="sliding window; 0 = dense/full attention")
    p.add_argument("--position", type=int, default=None,
                   help="query position; defaults to keys-1")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--q-rms", type=float, default=1.0,
                   help="post-norm Q RMS (gain is ~1 in E2B)")
    p.add_argument("--k-rms", type=float, default=None,
                   help="post-norm K RMS; defaults to 1/8 SWA, 1/16 dense")
    return p.parse_args()


def attention_reference(q, k, v, position, window):
    """q [HEADS, D], k/v [keys, D] bf16; returns f32 [HEADS, D]."""
    qf = q.astype(np.float32)
    kf = k.astype(np.float32)
    vf = v.astype(np.float32)
    keys = k.shape[0]
    count = min(position + 1, keys)
    start = 0
    if window > 0:
        start = max(0, count - window)
    scores = qf @ kf[start:count].T * np.float32(ATTENTION_SCALE)
    scores -= scores.max(axis=1, keepdims=True)
    weights = np.exp(scores)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights @ vf[start:count]


def main() -> int:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.position is None:
        args.position = args.keys - 1
    if not (0 <= args.position < args.keys):
        raise SystemExit("position must be in [0, keys)")

    rng = np.random.default_rng(args.seed)
    if args.k_rms is None:
        # E2B attn_k_norm gains are ~0.125 for SWA and ~0.063 for dense.
        args.k_rms = 1.0 / 8.0 if args.head_dim == 256 else 1.0 / 16.0
    # Normalize Q/K/V to unit RMS, then apply the post-RMSNorm gains: Q gain
    # ~= 1, K gain ~= 1/8 or 1/16, V has no gain (RMS 1).
    q = rng.normal(0.0, 1.0, (HEADS, args.head_dim)).astype(np.float32)
    q /= np.sqrt(np.mean(q.astype(np.float64) ** 2, axis=1, keepdims=True))
    q = (q * args.q_rms).astype(BF16)
    k = rng.normal(0.0, 1.0, (args.keys, args.head_dim)).astype(np.float32)
    k /= np.sqrt(np.mean(k.astype(np.float64) ** 2, axis=1, keepdims=True))
    k = (k * args.k_rms).astype(BF16)
    v = rng.normal(0.0, 1.0, (args.keys, args.head_dim)).astype(np.float32)
    v /= np.sqrt(np.mean(v.astype(np.float64) ** 2, axis=1, keepdims=True))
    v = v.astype(BF16)

    expected = attention_reference(q, k, v, args.position, args.window)
    (args.out / "q.bin").write_bytes(q.tobytes())
    (args.out / "k_cache.bin").write_bytes(k.tobytes())
    (args.out / "v_cache.bin").write_bytes(v.tobytes())
    (args.out / "expected_f32.bin").write_bytes(
        expected.astype(np.float32).tobytes()
    )
    meta = {
        "heads": HEADS,
        "kv_heads": KV_HEADS,
        "head_dim": args.head_dim,
        "keys": args.keys,
        "position": args.position,
        "window": args.window,
        "scale": ATTENTION_SCALE,
        "q_type": "bf16",
        "kv_type": "bf16",
        "expected_type": "f32",
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {args.out}: {meta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
