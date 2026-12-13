"""Run a planner Plan through the mmul harness.

A planner unit is one column band over all reduction rows, so it maps directly
to one ``Mmul`` op with the same L x C grid. A planner batch becomes one mmul
wave. We generate an mmul spec from the plan and reuse the existing build,
source-fill, validation and timing path.

This is a timing and composition probe: the synthetic weights make each band a
standalone matmul, so it validates the band and the wave, not a shared resident
model buffer.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mmul
import planner


def col_blocks(item: planner.PackedItem) -> int:
    """Column bands in the matrix's copy."""
    return -(-item.matmul.cols // item.grid.cols)


def op_text(item: planner.PackedItem) -> str:
    """One mmul spec member for a column-band unit."""
    blocks = col_blocks(item)
    cols = item.matmul.cols if blocks == 1 else item.grid.cols
    return (
        f"{item.matmul.name}_c{item.copy_index}_b{item.unit_index}"
        f":{item.matmul.rows}x{cols}:{item.matmul.quant}"
        f":{item.grid.row_groups}x{item.grid.col_groups}"
    )


def plan_spec(plan: planner.Plan, batches) -> str:
    """Semicolon-separated waves of comma-separated column-band ops."""
    return ";".join(
        ",".join(op_text(item) for item in batch.items) for batch in batches
    )


def batch_us(batch: planner.Batch) -> float:
    """Planner's expected wall time for one batch."""
    transfer = batch.transfer_us
    return max(transfer, batch.compute_us) + batch.fixed_us


def print_plan(plan: planner.Plan, batches) -> None:
    m = plan.metrics
    print(f"plan: {plan.model.name} scope={plan.scope} algorithm={plan.algorithm}")
    print(
        f"  total batches={m.serial_batches} units={m.grid_units} "
        f"transfer={m.transfer_us / 1e3:.2f} ms "
        f"compute={m.compute_us / 1e3:.2f} ms "
        f"fixed={m.fixed_us / 1e3:.2f} ms "
        f"estimate={m.estimated_us / 1e3:.2f} ms"
    )
    if len(batches) != m.serial_batches:
        print(
            f"  selected batches={len(batches)} "
            f"units={sum(len(b.items) for b in batches)} "
            f"expected={sum(batch_us(b) for b in batches) / 1e3:.2f} ms"
        )


def build_plan(args) -> planner.Plan:
    model = planner.MODEL_BY_NAME[args.model]
    fixed = args.fixed_cost == "on"
    if args.algorithm == "optimal":
        return planner.plan_optimal(
            model,
            scope=args.scope,
            fixed_cost=fixed,
        )
    return planner.plan_online(
        model,
        scope=args.scope,
        fixed_cost=fixed,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model",
        choices=tuple(planner.MODEL_BY_NAME),
        required=True,
        help="model plan to run",
    )
    parser.add_argument(
        "--algorithm",
        choices=("online", "optimal"),
        default="online",
        help="planner mode that selects the grids (default: online)",
    )
    parser.add_argument(
        "--scope",
        choices=("active", "resident"),
        default="active",
        help="active copies or every resident copy (default: active)",
    )
    parser.add_argument(
        "--fixed-cost",
        choices=("on", "off"),
        default="on",
        help="planner fixed-cost model used for the optimal search",
    )
    parser.add_argument(
        "--batch",
        type=int,
        help="run one zero-based planner batch",
    )
    parser.add_argument(
        "--limit-batches",
        type=int,
        help="run only the first N planner batches",
    )
    parser.add_argument(
        "--print-spec",
        action="store_true",
        help="print the generated mmul spec before running",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="build and print the plan without running the NPU",
    )
    parser.add_argument("--warmup", type=int, default=mmul.WARMUP)
    parser.add_argument("--iters", type=int, default=mmul.ITERS)
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument(
        "--schedule",
        choices=("serial", "split-ahead"),
        default="serial",
        help="mmul wave schedule (see tests/next/README.md)",
    )
    args = parser.parse_args(argv)

    if args.warmup < 0 or args.iters < 1 or args.reps < 1:
        parser.error("warmup must be >= 0 and iters/reps must be positive")
    if args.batch is not None and args.limit_batches is not None:
        parser.error("use either --batch or --limit-batches, not both")

    plan = build_plan(args)
    if not plan.batches:
        print("plan has no batches")
        return 1
    if args.batch is not None:
        if not 0 <= args.batch < len(plan.batches):
            parser.error(f"--batch must be in 0..{len(plan.batches) - 1}")
        batches = plan.batches[args.batch : args.batch + 1]
    elif args.limit_batches is not None:
        if not 1 <= args.limit_batches <= len(plan.batches):
            parser.error(f"--limit-batches must be in 1..{len(plan.batches)}")
        batches = plan.batches[: args.limit_batches]
    else:
        batches = plan.batches

    print_plan(plan, batches)
    spec = plan_spec(plan, batches)
    if args.print_spec or args.dry_run:
        print(spec)
    if args.dry_run:
        return 0

    return mmul.run(
        spec,
        bcast_mode="auto",
        reps=args.reps,
        warmup=args.warmup,
        iters=args.iters,
        schedule=args.schedule,
    )


if __name__ == "__main__":
    raise SystemExit(main())
