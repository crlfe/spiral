#!/usr/bin/env python3
"""Generate the single-token Q4_0 RMSNorm-gain prelude smoke fixture."""

from __future__ import annotations

import argparse
from pathlib import Path

import ml_dtypes
import numpy as np

BF16 = np.dtype(ml_dtypes.bfloat16)


def make_q4(rows: int, cols: int, seed: int):
    rng = np.random.default_rng(seed)
    blocks = rows // 32
    raw = np.zeros((cols, blocks, 18), dtype=np.uint8)
    raw[:, :, 0] = 0x00
    raw[:, :, 1] = 0x3C
    raw[:, :, 2:18] = rng.integers(0, 256, size=(cols, blocks, 16), dtype=np.uint8)
    qs = raw[:, :, 2:18]
    weights = np.zeros((rows, cols), dtype=np.float32)
    for col in range(cols):
        for block in range(blocks):
            for j in range(16):
                q = int(qs[col, block, j])
                weights[block * 32 + j, col] = (q & 15) - 8
                weights[block * 32 + j + 16, col] = (q >> 4) - 8
    return raw.reshape(-1), weights


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--k", type=int, default=1536)
    parser.add_argument("--cols", type=int, default=512)
    parser.add_argument("--eps", type=float, default=1e-6)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    k, cols = args.k, args.cols
    rng = np.random.default_rng(17)
    x = rng.normal(0.0, 1.0, size=(k,)).astype(np.float32)
    gain = (1.0 + rng.normal(0.0, 0.1, size=(k,))).astype(np.float32)
    raw, weights = make_q4(k, cols, 3)
    # Current host path: normalize in f32, narrow input to bf16, then matmul.
    mean = float(np.mean(x.astype(np.float64) ** 2)) + args.eps
    r = np.float32(1.0 / np.sqrt(mean))
    normal = (x * r * gain).astype(np.float32)
    normal_bf16 = normal.astype(BF16).astype(np.float32)
    expected_f32 = normal_bf16 @ weights
    expected = expected_f32.astype(BF16)
    (args.out / "weights.bin").write_bytes(raw.tobytes())
    (args.out / "input.bin").write_bytes(x.tobytes())
    (args.out / "gain.bin").write_bytes(gain.tobytes())
    (args.out / "expected.bin").write_bytes(expected.tobytes())
    (args.out / "expected_f32.bin").write_bytes(
        expected_f32.astype(np.float32).tobytes()
    )
    (args.out / "meta.txt").write_text(f"{k} {cols} {args.eps}\n")
    print(f"wrote {args.out} (prenorm {k}x{cols} q4_0 smoke fixture)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
