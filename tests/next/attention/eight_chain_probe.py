#!/usr/bin/env python3
"""Run the existing eight-chain attention prototype against a decode fixture."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
POC = ROOT / "tests" / "poc" / "attention" / "chain4"
if str(POC) not in sys.path:
    sys.path.insert(0, str(POC))
if str(POC.parent / "common") not in sys.path:
    sys.path.insert(0, str(POC.parent / "common"))

import attention_eight_chains as chain  # noqa: E402
from aie import iron  # noqa: E402
from aie.utils.benchmark import run_iters  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--iters", type=int, default=5)
    return p.parse_args()


def load_fixture(path: Path):
    meta = json.loads((path / "meta.json").read_text())
    q = np.fromfile(path / "q.bin", dtype=bfloat16).reshape(
        meta["heads"], meta["head_dim"]
    )
    k = np.fromfile(path / "k_cache.bin", dtype=bfloat16).reshape(
        meta["keys"], meta["head_dim"]
    )
    v = np.fromfile(path / "v_cache.bin", dtype=bfloat16).reshape(
        meta["keys"], meta["head_dim"]
    )
    expected = np.fromfile(path / "expected_f32.bin", dtype=np.float32).reshape(
        meta["heads"], meta["head_dim"]
    )
    return meta, q, k, v, expected


def main() -> int:
    args = parse_args()
    meta, q, k, v, expected = load_fixture(args.fixture)
    rows = chain.ROWS
    q4 = np.repeat(q[:, None, :], rows, axis=1)
    k4 = np.repeat(k[None, :, :], rows, axis=0)
    v4 = np.repeat(v[None, :, :], rows, axis=0)
    data = chain.pack(
        q4, k4, v4, meta["head_dim"], chain.TILE_KEYS, meta["window"],
        valid_keys=[min(meta["position"] + 1, meta["window"] or meta["keys"])]
        * rows,
    )
    program = chain.build_program(
        data["part_tiles"],
        rounds=1,
        reclaim_bds=True,
        head_dim=meta["head_dim"],
        tile_keys=chain.TILE_KEYS,
        precise=False,
        vector_exp=True,
        scale=meta["scale"],
    )
    out = iron.zeros(
        (chain.HEADS * rows * meta["head_dim"],), dtype=bfloat16
    )
    bench = run_iters(
        program,
        iron.tensor(data["q_cols"], dtype=bfloat16),
        iron.tensor(data["kv_cols"], dtype=bfloat16),
        out,
        warmup=1,
        iters=args.iters,
    )
    actual = np.asarray(out, dtype=np.float32).reshape(
        chain.HEADS, rows, meta["head_dim"]
    )[:, 0, :]
    diff = np.abs(actual - expected)
    max_ref = float(np.max(np.abs(expected)))
    rel = float(diff.max()) / max_ref if max_ref else float(diff.max())
    stats = bench.npu or bench.dispatch or bench.e2e
    print(
        f"fixture: dim={meta['head_dim']} keys={meta['keys']} "
        f"window={meta['window']} heads={meta['heads']} "
        f"max_abs={diff.max():.6f} rel={rel:.6f} "
        f"npu_median={stats.median_us:.1f} us"
    )
    if not np.isfinite(diff).all() or rel > 0.02:
        print("FAIL: eight-chain prototype outside tolerance")
        return 1
    print("PASS: eight-chain prototype matches decode fixture")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
