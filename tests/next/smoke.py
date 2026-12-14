"""Smoke test for the fixed Design data flow.

All eight groups, four compute tiles per group, and the fixed ring depth. The
control program streams one fill into each group's broadcast and split flows,
then drains that group's joined output. Each compute tile reads one broadcast
and one split slot, adds them, and writes one output slot, so the test covers
both input paths, the four-way output join, and a ping-pong turn of every ring
in every group.

Run it with the NPU attached:

    python tests/next/smoke.py

Inspect the generated MLIR instead:

    python tests/next/smoke.py --mlir
    python tests/next/smoke.py --mlir out.mlir
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from aie import iron
from aie.helpers.taplib import TensorAccessPattern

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

# Each group's flows are streamed in one transfer, so the turn count only
# controls how much data the run moves.
REPS = 2

SMOKE_CONFIG = DesignConfig(groups=8, computes_per_group=4)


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


def build(config: DesignConfig, reps: int, broadcast_all: bool = False):
    """Return the resolved MLIR module for one smoke run."""
    design = Design(config)
    groups = config.groups
    n = config.computes_per_group
    slots = RING_SLOTS
    bc_w = config.input_bcast_words
    sp_w = config.input_split_words
    out_w = config.output_words

    if out_w > bc_w:
        raise ValueError(f"output_words={out_w} exceeds input_bcast_words={bc_w}")
    if out_w > sp_w:
        raise ValueError(f"output_words={out_w} exceeds input_split_words={sp_w}")

    bcast_ty = np.ndarray[(bc_w,), np.dtype[np.int32]]
    split_ty = np.ndarray[(sp_w,), np.dtype[np.int32]]
    out_ty = np.ndarray[(out_w,), np.dtype[np.int32]]
    bcast_host_ty = np.ndarray[(groups * reps * slots * bc_w,), np.dtype[np.int32]]
    split_host_ty = np.ndarray[(groups * reps * slots * n * sp_w,), np.dtype[np.int32]]
    out_host_ty = np.ndarray[(groups * reps * slots * n * out_w,), np.dtype[np.int32]]

    kernel = iron.ExternalFunction(
        "smoke_add",
        arg_types=[bcast_ty, split_ty, out_ty],
        source_string=f"""
#include <stdint.h>
extern "C" void smoke_add(
    const int32_t *a, const int32_t *b, int32_t *o
) {{
    for (int i = 0; i < {out_w}; ++i) o[i] = a[i] + b[i];
}}
""",
    )

    def compute(ctx: ComputeContext, split_receive, kernel):
        # The Worker wraps this body in while(true), so one pass consumes one
        # full turn. Every slot: the MemTile DMA walks its ring one full
        # compute iteration ahead, so a partial consumer would stall the next
        # ping-pong turn.
        split_receive.start(0, sp_w)
        split_receive.start(1, sp_w)
        for s in range(slots):
            bcast = ctx.input_bcast[s]
            out = ctx.output[s]
            bcast.cons.acquire(1)
            split = split_receive.take(s)
            out.prod.acquire(1)
            kernel(bcast.buf, split, out.buf)
            out.cons.release(1)
            split_receive.release(s)
            bcast.prod.release(1)

    # Each flow is one stream. The receiving ring slots segment that stream;
    # the control program does not address slots or computes itself.
    bcast_taps = _stream_taps(groups, reps * slots * bc_w)
    split_taps = _stream_taps(groups, reps * slots * n * sp_w)
    out_taps = _stream_taps(groups, reps * slots * n * out_w)

    if broadcast_all:
        # One group-0 stream reaches every compute tile; use its slice of the
        # host buffer for all groups.
        bcast_all_tap = TensorAccessPattern(
            [groups * reps * slots * bc_w],
            0,
            [reps * slots * bc_w],
            [1],
        )

        def control(ctx: ControlContext, bcast_src, split_src, out_dst):
            task_group = iron.TaskGroup()
            ctx.broadcast_all.fill(
                bcast_src,
                tap=bcast_all_tap,
                group=task_group,
            )
            for flows, st, ot in zip(ctx.groups, split_taps, out_taps):
                flows.input_split.fill(
                    split_src,
                    tap=st,
                    group=task_group,
                )
                flows.output.drain(
                    out_dst,
                    tap=ot,
                    group=task_group,
                    wait=True,
                )
            task_group.finish()

    else:

        def control(ctx: ControlContext, bcast_src, split_src, out_dst):
            task_group = iron.TaskGroup()
            for flows, bt, st, ot in zip(ctx.groups, bcast_taps, split_taps, out_taps):
                flows.input_bcast.fill(
                    bcast_src,
                    tap=bt,
                    group=task_group,
                )
                flows.input_split.fill(
                    split_src,
                    tap=st,
                    group=task_group,
                )
                flows.output.drain(
                    out_dst,
                    tap=ot,
                    group=task_group,
                    wait=True,
                )
            task_group.finish()

    control_args = [bcast_host_ty, split_host_ty, out_host_ty]
    compute_args = [kernel]
    return design.build(control, control_args, compute, compute_args)


@iron.jit(use_cache=False)
def smoke(
    bcast: iron.In,
    split: iron.In,
    out: iron.Out,
    *,
    reps: iron.CompileTime[int] = REPS,
    broadcast_all: iron.CompileTime[int] = 0,
):
    return build(SMOKE_CONFIG, reps, bool(broadcast_all))


def run(reps: int, broadcast_all: bool = False) -> int:
    config = SMOKE_CONFIG
    groups = config.groups
    n = config.computes_per_group
    slots = RING_SLOTS
    bc_w = config.input_bcast_words
    sp_w = config.input_split_words
    out_w = config.output_words

    bcast_np = np.zeros((groups, reps, slots, bc_w), dtype=np.int32)
    split_np = np.zeros((groups, reps, slots, n, sp_w), dtype=np.int32)
    for g in range(groups):
        for r in range(reps):
            for s in range(slots):
                bcast_np[g, r, s, :] = 1000 + 100 * g + 10 * r + s
                for c in range(n):
                    split_np[g, r, s, c, :] = 100000 * g + 100 * c + 10 * s + r
    out = iron.zeros((groups * reps * slots * n * out_w,), dtype=np.int32)
    smoke(
        iron.tensor(bcast_np.reshape(-1)),
        iron.tensor(split_np.reshape(-1)),
        out,
        reps=reps,
        broadcast_all=int(broadcast_all),
    )

    if broadcast_all:
        expected = bcast_np[:1, :, :, None, :out_w] + split_np[..., :out_w]
    else:
        expected = bcast_np[:, :, :, None, :out_w] + split_np[..., :out_w]
    got = out.numpy().reshape(expected.shape)
    bad = np.argwhere(got != expected)
    if bad.size:
        i = tuple(int(x) for x in bad[0])
        print(
            f"FAIL: {len(bad)} mismatching elements; "
            f"first {i}: got {got[i]}, want {expected[i]}",
            file=sys.stderr,
        )
        return 1
    print(f"PASS: {groups} groups x {reps} reps x {slots} slots x {n} computes")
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
    parser.add_argument(
        "--reps",
        type=int,
        default=REPS,
        help=f"ping-pong turns to run (default: {REPS})",
    )
    parser.add_argument(
        "--bcast",
        choices=("group", "all"),
        default="group",
        help="broadcast per group, or one group-0 stream to all tiles",
    )
    args = parser.parse_args(argv)
    if args.reps < 1:
        parser.error("--reps must be positive")

    broadcast_all = args.bcast == "all"
    if args.mlir is not None:
        text = str(build(SMOKE_CONFIG, args.reps, broadcast_all))
        if args.mlir == "-":
            print(text)
        else:
            Path(args.mlir).write_text(text)
        return 0

    return run(args.reps, broadcast_all)


if __name__ == "__main__":
    sys.exit(main())
