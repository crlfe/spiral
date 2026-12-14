"""Measure transfer bandwidth for an mmul-shaped Design workload.

Almost all bytes take the split path: each group streams a large weight-like
object to each of its four compute tiles. The broadcast path carries a small
activation-like object to the whole group, and the output is small. Each output
loops over eight broadcast inputs, and inside each broadcast loop over eight
split inputs, so it consumes eight broadcast and sixty-four split objects. The
compute kernel only touches the first word of each, so the measurement is the
transport, not the arithmetic.

Run it with the NPU attached:

    python tests/next/memory.py

Inspect the generated MLIR instead:

    python tests/next/memory.py --mlir
    python tests/next/memory.py --mlir out.mlir
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from aie import iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron.controlflow import range_
from aie.utils.benchmark import run_iters

SRC_NEXT = Path(__file__).resolve().parents[2] / "src" / "next" / "npu"
if str(SRC_NEXT) not in sys.path:
    sys.path.insert(0, str(SRC_NEXT))

from design import (
    RING_SLOTS,
    ComputeContext,
    ControlContext,
    Design,
    DesignConfig,
)

# Weight-like split data dominates: per compute, one output moves 1 KiB out,
# 8 KiB of broadcast input and 256 KiB of split input (1:8:256). The host split
# buffer carries all four computes, and the broadcast buffer is shared.
CONFIG = DesignConfig()

REPS = 1024
BCAST_INPUTS = 8
SPLITS_PER_BCAST = 8


def _stream_taps(groups: int, words_per_group: int) -> list[TensorAccessPattern]:
    """One contiguous stream per group over the flat host buffer."""
    total = groups * words_per_group
    return [
        TensorAccessPattern(
            [total],
            g * words_per_group,
            [words_per_group],
            [1],
        )
        for g in range(groups)
    ]


def build(config: DesignConfig, reps: int):
    """Return the resolved MLIR module for one bandwidth run."""
    design = Design(config)
    groups = config.groups
    n = config.computes_per_group
    slots = RING_SLOTS
    bc_w = config.input_bcast_words
    sp_w = config.input_split_words
    out_w = config.output_words

    bcast_ty = np.ndarray[(bc_w,), np.dtype[np.int32]]
    split_ty = np.ndarray[(sp_w,), np.dtype[np.int32]]
    out_ty = np.ndarray[(out_w,), np.dtype[np.int32]]
    # One turn's buffers; the control loop reuses them for every rep.
    bcast_host_ty = np.ndarray[(groups * BCAST_INPUTS * bc_w,), np.dtype[np.int32]]
    split_host_ty = np.ndarray[
        (groups * BCAST_INPUTS * SPLITS_PER_BCAST * n * sp_w,),
        np.dtype[np.int32],
    ]
    out_host_ty = np.ndarray[(groups * n * out_w,), np.dtype[np.int32]]

    bcast_kernel = iron.ExternalFunction(
        "memory_bcast",
        arg_types=[bcast_ty, out_ty],
        source_string=f"""
#include <stdint.h>
extern "C" void memory_bcast(
    const int32_t *broadcast, int32_t *out
) {{
    int32_t value = broadcast[0];
    for (int i = 0; i < {out_w}; ++i) out[i] = value;
}}
""",
    )
    split_kernel = iron.ExternalFunction(
        "memory_split",
        arg_types=[split_ty, out_ty],
        source_string=f"""
#include <stdint.h>
extern "C" void memory_split(
    const int32_t *split, int32_t *out
) {{
    int32_t value = split[0];
    for (int i = 0; i < {out_w}; ++i) out[i] += value;
}}
""",
    )

    def compute(ctx: ComputeContext, split_receive, bcast_kernel, split_kernel):
        # The Worker wraps this in while(true): one pass is one ring turn. The
        # broadcast kernel overwrites the output; the split kernel adds, so
        # the last broadcast and its eight split inputs remain in the result.
        for s in range(slots):
            out = ctx.output[s]
            out.prod.acquire(1)
            for b in range(BCAST_INPUTS):
                bcast = ctx.input_bcast[b % slots]
                bcast.cons.acquire(1)
                bcast_kernel(bcast.buf, out.buf)
                bcast.prod.release(1)
                for w in range(SPLITS_PER_BCAST):
                    slot = w % slots
                    split_receive.start(slot, sp_w)
                    split = split_receive.take(slot)
                    split_kernel(split, out.buf)
                    split_receive.release(slot)
            out.cons.release(1)

    bcast_taps = _stream_taps(groups, BCAST_INPUTS * bc_w)
    split_taps = _stream_taps(groups, BCAST_INPUTS * SPLITS_PER_BCAST * n * sp_w)
    out_taps = _stream_taps(groups, n * out_w)

    def control(ctx: ControlContext, bcast_src, split_src, out_dst):
        for _ in range_(reps):
            task_group = iron.TaskGroup()
            for flows, bt, st, ot in zip(ctx.groups, bcast_taps, split_taps, out_taps):
                flows.input_bcast.fill(
                    bcast_src,
                    tap=bt,
                    group=task_group,
                    wait=True,
                )
                flows.input_split.fill(
                    split_src,
                    tap=st,
                    group=task_group,
                    wait=True,
                )
                flows.output.drain(
                    out_dst,
                    tap=ot,
                    group=task_group,
                    wait=True,
                )
            task_group.finish()

    return design.build(
        control,
        [bcast_host_ty, split_host_ty, out_host_ty],
        compute,
        [bcast_kernel, split_kernel],
    )


@iron.jit
def workload(
    bcast: iron.In,
    split: iron.In,
    out: iron.Out,
    *,
    reps: iron.CompileTime[int] = REPS,
):
    return build(CONFIG, reps)


def _byte_counts(config: DesignConfig, reps: int) -> tuple[int, int, int]:
    groups = config.groups
    n = config.computes_per_group
    bcast = reps * groups * BCAST_INPUTS * config.input_bcast_words * 4
    split = (
        reps
        * groups
        * BCAST_INPUTS
        * SPLITS_PER_BCAST
        * n
        * config.input_split_words
        * 4
    )
    out = reps * groups * n * config.output_words * 4
    return bcast, split, out


def _measure(reps: int, args):
    """Run one size and return its timing stats."""
    config = CONFIG
    groups = config.groups
    n = config.computes_per_group
    bc_w = config.input_bcast_words
    sp_w = config.input_split_words
    out_w = config.output_words

    # One turn's buffers, reused by each control-loop iteration.
    g = np.arange(groups)[:, None]
    b = np.arange(BCAST_INPUTS)[None, :]
    bcast_head = 1000 + 100 * g + 10 * b
    split_head = (
        100000 * g[..., None, None]
        + 1000 * b[..., None, None]
        + 10 * np.arange(SPLITS_PER_BCAST)[None, None, :, None]
        + np.arange(n)[None, None, None, :]
    )

    bcast_np = np.zeros((groups, BCAST_INPUTS, bc_w), dtype=np.int32)
    split_np = np.zeros(
        (groups, BCAST_INPUTS, SPLITS_PER_BCAST, n, sp_w), dtype=np.int32
    )
    bcast_np[..., 0] = bcast_head
    split_np[..., 0] = split_head

    expected = bcast_head[:, -1, None] + split_head[:, -1].sum(axis=1)

    bcast = iron.tensor(bcast_np.reshape(-1))
    split = iron.tensor(split_np.reshape(-1))
    out = iron.zeros((groups * n * out_w,), dtype=np.int32)

    bench = run_iters(
        workload,
        bcast,
        split,
        out,
        reps=reps,
        warmup=args.warmup,
        iters=args.iters,
    )

    got = out.numpy().reshape(groups, n, out_w)
    if not np.all(got == expected[..., None]):
        bad = np.argwhere(got != expected[..., None])
        i = tuple(int(x) for x in bad[0])
        print(
            f"FAIL at reps={reps}: {len(bad)} mismatching elements; "
            f"first {i}: got {got[i]}, want {expected[..., None][i]}",
            file=sys.stderr,
        )
        return None
    return bench.npu or bench.dispatch or bench.e2e


def run(args) -> int:
    stats = _measure(args.reps, args)
    if stats is None:
        return 1

    bcast_bytes, split_bytes, out_bytes = _byte_counts(CONFIG, args.reps)
    total_bytes = bcast_bytes + split_bytes + out_bytes

    def bandwidth(nbytes: int, us: float) -> float:
        return nbytes / (us * 1e3)

    print(
        f"shape: {CONFIG.groups} groups x {CONFIG.computes_per_group} computes, "
        f"{CONFIG.input_bcast_bytes} B broadcast, "
        f"{CONFIG.input_split_bytes} B split, "
        f"{CONFIG.output_bytes} B output"
    )
    print(
        f"reps {args.reps}: avg {stats.avg_us:.1f} us "
        f"(min {stats.min_us:.1f}, max {stats.max_us:.1f})"
    )
    print(
        f"bytes/call: split {split_bytes / 1e6:.2f} MB "
        f"({100 * split_bytes / total_bytes:.1f}%), "
        f"broadcast {bcast_bytes / 1e6:.2f} MB, "
        f"output {out_bytes / 1e6:.2f} MB, "
        f"total {total_bytes / 1e6:.2f} MB"
    )
    print(
        f"split bandwidth: avg {bandwidth(split_bytes, stats.avg_us):.1f} GB/s "
        f"(min {bandwidth(split_bytes, stats.max_us):.1f}, "
        f"max {bandwidth(split_bytes, stats.min_us):.1f})"
    )
    print(
        f"total bandwidth: avg {bandwidth(total_bytes, stats.avg_us):.1f} GB/s "
        f"(min {bandwidth(total_bytes, stats.max_us):.1f}, "
        f"max {bandwidth(total_bytes, stats.min_us):.1f})"
    )
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--mlir",
        nargs="?",
        const="-",
        metavar="PATH",
        default=None,
        help="emit MLIR instead of running; optional PATH (default: stdout)",
    )
    parser.add_argument("--reps", type=int, default=REPS)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args(argv)
    if args.reps < 1:
        parser.error("--reps must be positive")
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if args.iters < 1:
        parser.error("--iters must be positive")

    if args.mlir is not None:
        text = str(build(CONFIG, args.reps))
        if args.mlir == "-":
            print(text)
        else:
            Path(args.mlir).write_text(text)
        return 0

    return run(args)


if __name__ == "__main__":
    sys.exit(main())
