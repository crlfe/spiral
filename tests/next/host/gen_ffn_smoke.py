#!/usr/bin/env python3
"""Generate the fused Q4_0 GEGLU FFN-chain smoke fixture."""

from __future__ import annotations

import argparse
from pathlib import Path

import ml_dtypes
import numpy as np

BF16 = np.dtype(ml_dtypes.bfloat16)


def bf32(value):
    return np.asarray(value, dtype=BF16).astype(np.float32)


def bmul(a, b):
    return bf32(bf32(a) * bf32(b))


def badd(a, b):
    return bf32(bf32(a) + bf32(b))


def geglu(gate_f, up_f):
    """Match src/next/npu/store_geglu_tile.aie.cc (and program GluStore)."""
    gate = bf32(gate_f)
    up = bf32(up_f)
    one = np.float32(1.0)
    half = np.float32(0.5)
    a = bf32(0.044715).item()
    c = bf32(0.7978845608028654).item()
    x2 = bmul(gate, gate)
    poly = badd(one, bmul(np.float32(a), x2))
    inner = bmul(np.float32(c), bmul(gate, poly))
    t = bf32(np.tanh(bf32(inner)))
    gelu = bmul(bmul(gate, badd(one, t)), half)
    return bmul(gelu, up)


def make_q4(rows: int, cols: int, seed: int):
    rng = np.random.default_rng(seed)
    blocks = rows // 32
    raw = np.zeros((cols, blocks, 18), dtype=np.uint8)
    raw[:, :, 0] = 0x00
    raw[:, :, 1] = 0x3C  # fp16 scale 1.0
    raw[:, :, 2:18] = rng.integers(
        0, 256, size=(cols, blocks, 16), dtype=np.uint8
    )
    qs = raw[:, :, 2:18]
    weights = np.zeros((rows, cols), dtype=np.float32)
    for col in range(cols):
        for block in range(blocks):
            for j in range(16):
                q = int(qs[col, block, j])
                weights[block * 32 + j, col] = (q & 15) - 8
                weights[block * 32 + j + 16, col] = (q >> 4) - 8
    return raw.reshape(-1), weights


def make_sparse_down(rows: int, cols: int, picks: np.ndarray) -> np.ndarray:
    blocks = rows // 32
    raw = np.zeros((cols, blocks, 18), dtype=np.uint8)
    raw[:, :, 0] = 0x08
    raw[:, :, 1] = 0x3C
    raw[:, :, 2:18] = 0x88  # both nibbles q=8 -> weight 0
    for col, row in enumerate(picks):
        block = int(row // 32)
        in_block = int(row % 32)
        if in_block < 16:
            raw[col, block, 2 + in_block] = 0x89  # q=9 -> weight 1
        else:
            raw[col, block, 2 + in_block - 16] = 0x98
    return raw.reshape(-1)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--k", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=6144)
    parser.add_argument("--cols", type=int, default=1536)
    parser.add_argument("--vecs", type=int, default=1)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    k = args.k
    hidden = args.hidden
    cols = args.cols
    vecs = args.vecs
    gate_raw, gate_w = make_q4(k, hidden, 1)
    up_raw, up_w = make_q4(k, hidden, 2)
    # Sparse identity-style down projection samples hidden rows across every
    # group without introducing a second accumulation-order variable.
    picks = (np.arange(cols, dtype=np.int64) * 257) % hidden
    down_raw = make_sparse_down(hidden, cols, picks)
    rng = np.random.default_rng(4)
    x = bf32(rng.integers(-2, 3, size=(vecs, k)).astype(np.float32))
    gate = bf32(x @ gate_w)
    up = bf32(x @ up_w)
    hidden_out = geglu(gate, up).astype(BF16)
    expected = hidden_out[:, picks]
    (args.out / "gate.raw").write_bytes(gate_raw.tobytes())
    (args.out / "up.raw").write_bytes(up_raw.tobytes())
    (args.out / "down.raw").write_bytes(down_raw.tobytes())
    (args.out / "input.bin").write_bytes(x.astype(BF16).tobytes())
    (args.out / "expected.bin").write_bytes(expected.tobytes())
    (args.out / "meta.txt").write_text(
        f"{k} {hidden} {cols} 1536 {vecs}\n"
    )
    print(
        f"wrote {args.out} (FFN {k}->{hidden}->{cols} q4_0 smoke fixture)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
