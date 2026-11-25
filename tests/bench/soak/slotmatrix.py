#!/usr/bin/env python3
"""Matrix runner for the parallel-task soak in `slots.py`.

Runs engines in a rotated order per repetition so thermal and clock drift hit
every engine equally, cools back to idle between engines, and prints one
markdown row per cell.  The machine configuration is verified once up front.

Correctness is enforced per cell: a run that returns a wrong access code, a
slot whose text differs from its single-slot baseline, or a multi-slot run
whose requests did not overlap fails the matrix.

usage:
  slotmatrix.py --engines spiral,rocm,flm --slots 1,4 --workloads short,long
  slotmatrix.py --engines spiral,rocm --slots 1,3,4,5,8 --tokens 128 --reps 2

FLM is measured at one slot by default (see slots.py).  `--flm-queued` adds its
multi-slot rows as a queueing study.
"""

import argparse
import json
import statistics
import sys
import time

import hostconfig
import sensors
import slots


def cool_back(paths, base_t, limit_s=420):
    t0 = time.monotonic()
    while time.monotonic() - t0 < limit_s:
        tctl = (sensors.rd(paths["cpu_c"]) or 0) / 1000
        if tctl <= base_t + 2 and sensors.fan(paths["fans"]) == 0:
            return time.monotonic() - t0
        time.sleep(1.0)
    return time.monotonic() - t0


def slot_list(engine_name, requested, flm_queued):
    cap = slots.ENGINES[engine_name].max_slots
    if cap and not (engine_name == "flm" and flm_queued):
        allowed = [n for n in requested if n <= cap]
        if not allowed:
            print(f"# {engine_name}: no requested slot count within its cap "
                  f"of {cap}; skipped (--flm-queued for FLM)", flush=True)
        return allowed
    return requested


def summarise(cells):
    """Median across reps for one (engine, workload, slots) group."""
    keys = ("aggregate_tps", "slot_tps_median", "ttft_p50", "tpot_p50",
            "e2e_p50", "produced", "prompt_tokens", "wall", "overlap")
    out = {}
    for key in keys:
        values = [c[key] for c in cells]
        out[key] = statistics.median(values)
    out["tctl_peak"] = max(c["thermal"]["tctl_peak"] for c in cells)
    out["igpu_peak"] = max(c["thermal"]["igpu_peak"] for c in cells)
    fans = [c["thermal"]["fan_peak"] for c in cells]
    out["fan_peak"] = [max(f) for f in zip(*fans)] if fans else []
    out["ok"] = all(c["ok"] for c in cells)
    out["flags"] = sorted({f for c in cells for f in c["flags"]})
    return out


def print_row(engine, workload, n, tokens, summary, reps):
    fans = "/".join(map(str, summary["fan_peak"]))
    print(f"| {engine} | {workload} | {n} | {tokens} | {reps} | "
          f"{summary['prompt_tokens']:5.0f} | "
          f"{summary['produced'] / max(1, n):5.0f} | "
          f"{summary['aggregate_tps']:7.1f} | "
          f"{summary['slot_tps_median']:6.1f} | "
          f"{summary['ttft_p50']:5.2f} | {summary['e2e_p50']:5.2f} | "
          f"{summary['tpot_p50'] * 1000:6.1f} | "
          f"{summary['tctl_peak']:5.1f} | {fans} | "
          f"{'ok' if summary['ok'] else 'FAIL'} |", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--engines", default="spiral,rocm,flm")
    parser.add_argument("--slots", default="1,4")
    parser.add_argument("--workloads", default="short,long")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--log-dir", default="/tmp/spiral-slots")
    parser.add_argument("--json", default=None)
    parser.add_argument("--allow-drift", action="store_true")
    parser.add_argument("--flm-queued", action="store_true")
    parser.add_argument("--port-base", type=int, default=18080)
    parser.add_argument("--max-cool-back", type=int, default=420)
    parser.add_argument("--pull", action="store_true")
    args = parser.parse_args(argv)

    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    for name in engines:
        if name not in slots.ENGINES:
            raise SystemExit(f"unknown engine {name}")
    requested = [int(n) for n in args.slots.split(",") if n.strip()]
    workloads = [w.strip() for w in args.workloads.split(",") if w.strip()]
    for workload in workloads:
        if workload not in slots.WORKLOADS:
            raise SystemExit(f"unknown workload {workload}")

    hostconfig.require(args.allow_drift)
    paths = hostconfig.sensor_paths()
    base_t = (sensors.rd(paths["cpu_c"]) or 0) / 1000
    print(f"idle Tctl {base_t:.1f}C fan {sensors.fan(paths['fans'])} "
          f"reps {args.reps} tokens {args.tokens}", flush=True)

    cells = []
    baselines = {}
    for rep in range(args.reps):
        order = engines[rep % len(engines):] + engines[:rep % len(engines)]
        for index, name in enumerate(order):
            print(f"\n# rep {rep} {name}", flush=True)
            cool = cool_back(paths, base_t, args.max_cool_back)
            print(f"cooldown {cool:.1f}s", flush=True)
            for n in slot_list(name, requested, args.flm_queued):
                per_slot_ctx = max(slots.WORKLOADS[w] for w in workloads) \
                    + args.tokens + 256
                ctx = per_slot_ctx * n
                kwargs = {"queued": args.flm_queued} if name == "flm" else {}
                engine = slots.ENGINES[name](
                    n, ctx, args.port_base + index, args.log_dir,
                    pull=args.pull, **kwargs)
                engine.check()
                engine.start()
                try:
                    engine.ready()
                    for workload in workloads:
                        print(f"  {engine.identity()} {workload} n={n}",
                              flush=True)
                        cell = slots.execute_cell(
                            engine, workload, n, args.tokens, 1, paths,
                            args.timeout, baselines=baselines, quiet=True)
                        cells.extend(cell)
                        print(f"| {name} | {workload} | {n} | "
                              f"{args.tokens} | 1 | "
                              f"{cell[0]['prompt_tokens']:5.0f} | "
                              f"{cell[0]['produced'] / max(1, n):5.0f} | "
                              f"{cell[0]['aggregate_tps']:7.1f} | "
                              f"{cell[0]['slot_tps_median']:6.1f} | "
                              f"{cell[0]['ttft_p50']:5.2f} | "
                              f"{cell[0]['e2e_p50']:5.2f} | "
                              f"{cell[0]['tpot_p50'] * 1000:6.1f} | "
                              f"{cell[0]['thermal']['tctl_peak']:5.1f} | "
                              f"{'/'.join(map(str, cell[0]['thermal']['fan_peak']))} | "
                              f"{'ok' if cell[0]['ok'] else 'FAIL'} |",
                              flush=True)
                finally:
                    engine.stop()

    # Group reps and print the medians the notes should quote.
    groups = {}
    for cell in cells:
        key = (cell["engine"], cell["workload"], cell["slots"])
        groups.setdefault(key, []).append(cell)
    print("\n| engine | workload | slots | tokens | reps | ctx tok | "
          "out tok | agg t/s | slot t/s | TTFT s | e2e s | TPOT ms | Tctl C | "
          "fans | result |")
    print("| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: | "
          "--: | --: | --: | :-- | :-- |")
    status = 0
    for (engine, workload, n), group in sorted(groups.items()):
        summary = summarise(group)
        print_row(engine, workload, n, args.tokens, summary, len(group))
        if not summary["ok"]:
            status = 1

    if args.json:
        with open(args.json, "w") as out:
            json.dump({"argv": sys.argv[1:], "cells": cells}, out, indent=1)
        print(f"\nwrote {args.json}", flush=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
