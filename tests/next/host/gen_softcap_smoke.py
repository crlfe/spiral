#!/usr/bin/env python3
"""Generate the fused Q4_0 head softcap smoke fixture."""

from __future__ import annotations

import argparse
from pathlib import Path

import ml_dtypes
import numpy as np

BF16 = np.dtype(ml_dtypes.bfloat16)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--k", type=int, default=256)
    parser.add_argument("--cols", type=int, default=512)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    k, cols = args.k, args.cols
    rng = np.random.default_rng(11)
    blocks = k // 32
    raw = np.zeros((cols, blocks, 18), dtype=np.uint8)
    raw[:, :, 0] = 0x00
    raw[:, :, 1] = 0x3C
    raw[:, :, 2:18] = rng.integers(
        0, 256, size=(cols, blocks, 16), dtype=np.uint8
    )
    qs = raw[:, :, 2:18]
    weights = np.zeros((k, cols), dtype=np.float32)
    for col in range(cols):
        for block in range(blocks):
            for j in range(16):
                q = int(qs[col, block, j])
                weights[block * 32 + j, col] = (q & 15) - 8
                weights[block * 32 + j + 16, col] = (q >> 4) - 8
    x = rng.integers(-2, 3, k).astype(np.float32)
    logits = x @ weights
    cap = np.float32(30.0)
    expected = cap * np.tanh(logits / cap)
    (args.out / "weights.raw").write_bytes(raw.reshape(-1).tobytes())
    (args.out / "input.bin").write_bytes(
        x.astype(BF16).tobytes()
    )
    (args.out / "expected.bin").write_bytes(
        expected.astype(BF16).tobytes()
    )
    (args.out / "meta.txt").write_text(
        f"{k} {cols} 30.0\n"
    )
    print(f"wrote {args.out} (softcap {k}x{cols} q4_0 smoke fixture)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
