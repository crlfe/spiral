"""Sustained soak for the eight-chain attention layer.

Runs the probe in-process, back to back, while sampling Tctl, iGPU, fans and
NPU clocks. The per-batch NPU time comes from `run_iters`' host-clock dispatch
result, not a clock conversion.

usage: soak.py --keys 512 --seconds 180
"""

import argparse
import json
import statistics
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC_ROOT = next(
    path for path in (HERE, *HERE.parents)
    if (path / "src" / "funcs" / "tests").is_dir()
)
sys.path.insert(0, str(SRC_ROOT / "src" / "funcs" / "tests"))
sys.path.insert(0, str(SRC_ROOT / "tests" / "bench" / "soak"))
sys.path.insert(0, str(HERE))

import hostconfig  # noqa: E402
import sensors  # noqa: E402
import attention_eight_chains as probe  # noqa: E402
from xdna import Xdna  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="eight-chain attention soak")
    parser.add_argument("--keys", type=int, default=512)
    parser.add_argument("--window", type=int, default=0)
    parser.add_argument("--head-dim", type=int, default=probe.DEFAULT_HEAD_DIM)
    parser.add_argument("--tile-keys", type=int, default=probe.TILE_KEYS)
    parser.add_argument("--kv-l1-depth", type=int, default=0)
    parser.add_argument("--kv-l2-depth", type=int, default=2)
    parser.add_argument("--fast-accum", action="store_true")
    parser.add_argument("--scalar-exp", action="store_true")
    parser.add_argument("--seconds", type=float, default=180.0)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--allow-drift", action="store_true")
    parser.add_argument(
        "--log",
        type=Path,
        default=Path("/tmp/opencode/chain8_soak.json"),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    hostconfig.require(args.allow_drift)
    paths = hostconfig.sensor_paths()
    xdna = Xdna()

    from aie import iron
    from aie.utils.benchmark import run_iters
    from ml_dtypes import bfloat16

    vector_exp = not args.scalar_exp and args.tile_keys == 16
    data = probe.prepare(
        args.keys, args.seed, args.window, args.head_dim, args.tile_keys
    )
    program = probe.build_program(
        data["part_tiles"],
        rounds=args.rounds,
        reclaim_bds=True,
        head_dim=args.head_dim,
        tile_keys=args.tile_keys,
        precise=not (args.fast_accum or vector_exp),
        vector_exp=vector_exp,
        kv_l1_depth=args.kv_l1_depth,
        kv_l2_depth=args.kv_l2_depth,
    )
    out = iron.zeros(
        (probe.HEADS * probe.ROWS * args.head_dim,), dtype=bfloat16
    )
    args_in = [
        iron.tensor(data["q_cols"], dtype=bfloat16),
        iron.tensor(data["kv_cols"], dtype=bfloat16),
        out,
    ]

    for _ in range(5):
        program(*args_in)

    samples = []
    batch_rows = []
    lock = threading.Lock()
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            mp, h = xdna.clocks()
            row = (
                time.monotonic(),
                sensors.rd(paths["cpu_c"]),
                sensors.rd(paths["igpu_c"]),
                sensors.fans(paths["fans"]),
                mp,
                h,
            )
            with lock:
                samples.append(row)
            stop.wait(0.5)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < args.seconds:
            bench = run_iters(
                program, *args_in, warmup=0, iters=args.iters
            )
            stats = bench.npu or bench.dispatch or bench.e2e
            batch_rows.append(
                (
                    time.monotonic() - t0,
                    stats.median_us,
                    stats.min_us,
                    bench.e2e.median_us,
                )
            )
    finally:
        stop.set()
        sampler.join()
        xdna.close()

    actual = np.asarray(out, dtype=np.float32).reshape(
        probe.HEADS, probe.ROWS, args.head_dim
    )
    error = np.abs(actual - data["expected"])
    ratio = float(error.max()) / data["tolerance"]

    times = [row[0] - samples[0][0] for row in samples]
    temps = [row[1] for row in samples]
    fans = [max(row[3]) for row in samples]
    plateau = sensors.plateau(times, temps, fans)
    late = [
        row[1] for row in batch_rows[len(batch_rows) // 2:]
    ]
    npu = [row[1] for row in batch_rows]
    per_round = [value / args.rounds for value in npu]
    late_round = [value / args.rounds for value in late]

    summary = {
        "keys": args.keys,
        "window": args.window,
        "head_dim": args.head_dim,
        "tile_keys": args.tile_keys,
        "effective": data["effective"],
        "rounds": args.rounds,
        "seconds": round(times[-1], 1),
        "batches": len(batch_rows),
        "tctl_max_c": round(max(temps) / 1000.0, 1),
        "tctl_plateau_c": (
            round(temps[plateau] / 1000.0, 1) if plateau is not None else None
        ),
        "igpu_max_c": round(max(row[2] for row in samples) / 1000.0, 1),
        "fan_peak": max(fans),
        "npu_clock_mhz": [
            min(row[4] for row in samples),
            max(row[4] for row in samples),
            min(row[5] for row in samples),
            max(row[5] for row in samples),
        ],
        "npu_us_median": round(statistics.median(npu), 1),
        "npu_us_min": round(min(npu), 1),
        "npu_us_late_median": round(statistics.median(late), 1),
        "per_round_us_late": round(statistics.median(late_round), 1),
        "e2e_us_median": round(
            statistics.median(row[3] for row in batch_rows), 1
        ),
        "max_abs_error": float(error.max()),
        "tolerance_ratio": ratio,
    }
    print(json.dumps(summary, indent=2))
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.write_text(
        json.dumps(
            {
                "summary": summary,
                "samples": [
                    {
                        "t": round(row[0] - samples[0][0], 3),
                        "tctl_c": row[1] / 1000.0,
                        "igpu_c": row[2] / 1000.0,
                        "fans": row[3],
                        "mp_mhz": row[4],
                        "h_mhz": row[5],
                    }
                    for row in samples
                ],
                "batches": [
                    {
                        "t": round(row[0], 3),
                        "npu_us": round(row[1], 1),
                        "npu_min_us": round(row[2], 1),
                        "e2e_us": round(row[3], 1),
                    }
                    for row in batch_rows
                ],
            },
            indent=1,
        )
    )
    print(f"log: {args.log}")
    return 0 if ratio <= 1.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
