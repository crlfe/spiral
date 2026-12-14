"""Train-level command probe for the next design.

One split fill per group covers its active waves. Each wave is a block of
broadcast fills and output drains, followed by a wait for the drains. The
broadcast input and the output share one host buffer: a wave's drain writes the
region the next active wave reads, and the per-wave wait orders the two.

The default layout is a static two-wave train with different active group sets.
``--bench`` runs all-group trains of 4, 8 and 16 waves and reports the NPU and
end-to-end cost per wave.

Run with the NPU attached:

    python tests/next/txn_train/txn_train.py

Inspect the fixed module without the NPU, or print the plan table:

    python tests/next/txn_train/txn_train.py --check
    python tests/next/txn_train/txn_train.py --print-table
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from aie import iron
from aie.helpers.taplib import TensorAccessPattern
from aie.utils.benchmark import run_iters

SRC_NEXT = Path(__file__).resolve().parents[3] / "src" / "next" / "npu"
if str(SRC_NEXT) not in sys.path:
    sys.path.insert(0, str(SRC_NEXT))

from design import (
    RING_SLOTS,
    ComputeContext,
    ControlContext,
    Design,
    DesignConfig,
)

CONFIG = DesignConfig(
    computes_per_group=1,
    input_bcast_bytes=64,
    input_split_bytes=64,
    output_bytes=64,
)
GROUPS = CONFIG.groups
MAX_WAVES = 16
BC_W = CONFIG.input_bcast_words
SP_W = CONFIG.input_split_words
OUT_W = CONFIG.output_words
BUF_WORDS = GROUPS * (MAX_WAVES + 1) * BC_W
SPLIT_WORDS = GROUPS * MAX_WAVES * SP_W
WARMUP = 5
ITERS = 20


@dataclass(frozen=True)
class TrainPlan:
    """The wave list and the host-buffer layout a command is built from."""

    waves: int
    active: tuple[tuple[int, ...], ...]

    def group_waves(self, g: int) -> tuple[int, ...]:
        return tuple(w for w in range(self.waves) if g in self.active[w])

    def next_active(self, g: int, wave: int) -> int:
        later = [w for w in self.group_waves(g) if w > wave]
        return later[0] if later else MAX_WAVES

    def buf_offset(self, g: int, wave: int) -> int:
        return (g * (MAX_WAVES + 1) + wave) * BC_W

    def split_offset(self, g: int) -> int:
        return g * MAX_WAVES * SP_W

    def split_values(self, g: int) -> tuple[int, ...]:
        return tuple(
            1_000 * (g + 1) + 10 * index
            for index in range(len(self.group_waves(g)))
        )

    def bcast_value(self, g: int) -> int:
        return 100 * (g + 1)

    def transfers(self) -> list[tuple[str, int, int, int, int]]:
        """The split, broadcast and drain descriptors the host would patch."""
        rows = []
        for g in range(GROUPS):
            waves = self.group_waves(g)
            if waves:
                rows.append(
                    ("split", g, -1, self.split_offset(g), len(waves) * SP_W)
                )
        for wave in range(self.waves):
            for g in self.active[wave]:
                rows.append(("bcast", g, wave, self.buf_offset(g, wave), BC_W))
                rows.append(
                    (
                        "out",
                        g,
                        wave,
                        self.buf_offset(g, self.next_active(g, wave)),
                        OUT_W,
                    )
                )
        return rows


def static_plan() -> TrainPlan:
    return TrainPlan(2, ((0, 1, 2, 3), (2, 3, 4, 5)))


def all_active_plan(waves: int) -> TrainPlan:
    return TrainPlan(waves, tuple(tuple(range(GROUPS)) for _ in range(waves)))


def plan_for(waves: int, layout: str) -> TrainPlan:
    if layout == "static":
        return static_plan()
    if layout == "all":
        return all_active_plan(waves)
    raise ValueError(f"unknown layout: {layout!r}")


def build(plan: TrainPlan, mode: str = "group"):
    design = Design(CONFIG)

    kernel = iron.ExternalFunction(
        "train_add",
        arg_types=[
            np.ndarray[(BC_W,), np.dtype[np.int32]],
            np.ndarray[(SP_W,), np.dtype[np.int32]],
            np.ndarray[(OUT_W,), np.dtype[np.int32]],
        ],
        source_string=f"""
extern "C" void train_add(
    const int32_t *a, const int32_t *b, int32_t *o
) {{
  for (int i = 0; i < {OUT_W}; ++i) o[i] = a[i] + b[i];
}}
""",
    )

    def compute(ctx: ComputeContext, split_receive, kernel):
        split_receive.start(0, SP_W)
        split_receive.start(1, SP_W)
        for s in range(RING_SLOTS):
            bcast = ctx.input_bcast[s]
            out = ctx.output[s]
            bcast.cons.acquire(1)
            split = split_receive.take(s)
            out.prod.acquire(1)
            kernel(bcast.buf, split, out.buf)
            out.cons.release(1)
            split_receive.release(s)
            bcast.prod.release(1)

    def control(ctx: ControlContext, buf, split):
        table = plan.transfers()
        split_tasks = iron.TaskGroup()
        for kind, g, _wave, offset, length in table:
            if kind != "split":
                continue
            ctx.groups[g].input_split.fill(
                split,
                tap=TensorAccessPattern([SPLIT_WORDS], offset, [length], [1]),
                group=split_tasks,
                wait=True,
            )

        for wave in range(plan.waves):
            task = iron.TaskGroup()
            if mode == "all":
                ctx.broadcast_all.fill(
                    buf,
                    tap=TensorAccessPattern([BUF_WORDS], 0, [BC_W], [1]),
                    group=task,
                    wait=True,
                )
                for g in plan.active[wave]:
                    ctx.groups[g].output.drain(
                        buf,
                        tap=TensorAccessPattern(
                            [BUF_WORDS],
                            plan.buf_offset(g, plan.next_active(g, wave)),
                            [OUT_W],
                            [1],
                        ),
                        group=task,
                        wait=True,
                    )
            else:
                for kind, g, w, offset, length in table:
                    if w != wave or kind == "split":
                        continue
                    tap = TensorAccessPattern([BUF_WORDS], offset, [length], [1])
                    if kind == "bcast":
                        ctx.groups[g].input_bcast.fill(
                            buf, tap=tap, group=task, wait=True
                        )
                    else:
                        ctx.groups[g].output.drain(
                            buf, tap=tap, group=task, wait=True
                        )
            task.finish()

        split_tasks.finish()

    return design.build(
        control,
        [
            np.ndarray[(BUF_WORDS,), np.dtype[np.int32]],
            np.ndarray[(SPLIT_WORDS,), np.dtype[np.int32]],
        ],
        compute,
        [kernel],
    )


@iron.jit
def train(
    buf: iron.InOut,
    split: iron.In,
    *,
    waves: iron.CompileTime[int] = 2,
    layout: iron.CompileTime[str] = "static",
    mode: iron.CompileTime[str] = "group",
):
    return build(plan_for(waves, layout), mode)


def host_data(plan: TrainPlan):
    buf = np.zeros((BUF_WORDS,), dtype=np.int32)
    split = np.zeros((SPLIT_WORDS,), dtype=np.int32)
    expected = {}
    for g in range(GROUPS):
        waves = plan.group_waves(g)
        if not waves:
            continue
        first = waves[0]
        buf[
            plan.buf_offset(g, first) : plan.buf_offset(g, first) + BC_W
        ] = plan.bcast_value(g)
        total = plan.bcast_value(g)
        for index, wave in enumerate(waves):
            at = plan.split_offset(g) + index * SP_W
            value = plan.split_values(g)[index]
            split[at : at + SP_W] = value
            total += value
            expected[(g, wave)] = total
    return buf, split, expected


def check(plan: TrainPlan, expected, buf) -> int:
    got = buf.reshape(GROUPS, MAX_WAVES + 1, BC_W)
    for g in range(GROUPS):
        waves = plan.group_waves(g)
        if not waves:
            continue
        want = expected[(g, waves[-1])]
        if not np.all(got[g, MAX_WAVES] == want):
            print(
                f"FAIL group {g}: final {got[g, MAX_WAVES][0]} want {want}",
                file=sys.stderr,
            )
            return 1
        for wave in waves[:-1]:
            want = expected[(g, wave)]
            if not np.all(got[g, wave + 1] == want):
                print(
                    f"FAIL group {g} wave {wave}: "
                    f"{got[g, wave + 1][0]} want {want}",
                    file=sys.stderr,
                )
                return 1
    print(f"PASS: {plan.waves} waves")
    return 0


def run() -> int:
    plan = static_plan()
    buf_np, split_np, expected = host_data(plan)
    buf = iron.tensor(buf_np)
    split = iron.tensor(split_np)
    train(buf, split)
    return check(plan, expected, buf.numpy())


def bench() -> int:
    for waves in (4, 8, 16):
        plan = all_active_plan(waves)
        buf_np, split_np, expected = host_data(plan)
        buf = iron.tensor(buf_np)
        split = iron.tensor(split_np)
        train(buf, split, waves=waves, layout="all")
        status = check(plan, expected, buf.numpy())
        if status:
            return status
        result = run_iters(
            train,
            buf,
            split,
            waves=waves,
            layout="all",
            warmup=WARMUP,
            iters=ITERS,
        )
        stats = result.npu or result.dispatch or result.e2e
        if stats is not None:
            print(
                f"  {waves} waves: npu {stats.avg_us:.1f} us, "
                f"{stats.avg_us / waves:.2f} us/wave"
            )
        if result.e2e is not None and result.npu is not None:
            print(
                f"    e2e {result.e2e.avg_us:.1f} us, "
                f"{result.e2e.avg_us / waves:.2f} us/wave"
            )
    return 0


def print_table() -> int:
    plan = static_plan()
    print(f"plan: {plan.waves} waves, max {MAX_WAVES}")
    for kind, g, wave, offset, length in plan.transfers():
        print(f"  {kind:5s} g{g} w{wave:2d} offset={offset:6d} len={length}")
    return 0


def run_check() -> int:
    text = str(build(static_plan()))
    required = ["aie.dma_start", "train_add"]
    missing = [item for item in required if item not in text]
    if missing:
        print(
            "FAIL: train IR is missing " + ", ".join(missing),
            file=sys.stderr,
        )
        return 1
    print("PASS: train IR builds")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="check the generated train IR without the NPU",
    )
    parser.add_argument(
        "--bench",
        action="store_true",
        help="run all-active 4, 8 and 16 wave trains",
    )
    parser.add_argument(
        "--print-table",
        action="store_true",
        help="print the static plan's transfer table",
    )
    args = parser.parse_args(argv)
    if args.check:
        return run_check()
    if args.print_table:
        return print_table()
    if args.bench:
        return bench()
    return run()


if __name__ == "__main__":
    sys.exit(main())
