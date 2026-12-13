"""Dynamic-wave probe: runtime group starts for a small wave.

P0 checks that one wave of three independent ops can select its group at
runtime. The fixed and dynamic modules use the same host data; only the group
selection differs. P1 measures the per-call host dispatch cost of the dynamic
module so the wave-loop design can be judged against it.

Run with the NPU attached:

    python tests/next/wave_probe.py

Inspect the fixed module:

    python tests/next/wave_probe.py --check
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from aie import iron
from aie.dialects import arith
from aie.dialects._arith_enum_gen import CmpIPredicate
from aie.helpers.taplib import TensorAccessPattern
from aie.ir import IntegerType
from aie.iron import DispatchTime
from aie.iron.controlflow import if_
from aie.utils.benchmark import run_iters

SRC_NEXT = Path(__file__).resolve().parents[2] / "src" / "next"
if str(SRC_NEXT) not in sys.path:
    sys.path.insert(0, str(SRC_NEXT))

from design import (  # noqa: E402
    RING_SLOTS,
    ComputeContext,
    ControlContext,
    Design,
    DesignConfig,
)

CONFIG = DesignConfig(
    input_bcast_bytes=64,
    input_split_bytes=64,
    output_bytes=64,
)
OPS = 3
FIXED_STARTS = (0, 2, 5)
WAVES = 177
WARMUP = 5
ITERS = 20


def _host_data():
    groups = CONFIG.groups
    n = CONFIG.computes_per_group
    slots = RING_SLOTS
    bc_w = CONFIG.input_bcast_words
    sp_w = CONFIG.input_split_words
    out_w = CONFIG.output_words

    bcast = np.zeros((OPS, slots, bc_w), dtype=np.int32)
    split = np.zeros((OPS, slots, n, sp_w), dtype=np.int32)
    for op in range(OPS):
        for s in range(slots):
            bcast[op, s, :] = 1000 + 100 * op + 10 * s
            for c in range(n):
                split[op, s, c, :] = 100000 * op + 1000 * c + 10 * s
    expected = (
        bcast[:, :, None, :] + split[:, :, :, :]
    ).astype(np.int32)
    out = iron.zeros((OPS * slots * n * out_w,), dtype=np.int32)
    return bcast, split, expected, out


def build(dynamic: bool, starts=()):
    design = Design(CONFIG)
    groups = CONFIG.groups
    n = CONFIG.computes_per_group
    slots = RING_SLOTS
    bc_w = CONFIG.input_bcast_words
    sp_w = CONFIG.input_split_words
    out_w = CONFIG.output_words

    bcast_ty = np.ndarray[(bc_w,), np.dtype[np.int32]]
    split_ty = np.ndarray[(sp_w,), np.dtype[np.int32]]
    out_ty = np.ndarray[(out_w,), np.dtype[np.int32]]
    bcast_host_ty = np.ndarray[(OPS * slots * bc_w,), np.dtype[np.int32]]
    split_host_ty = np.ndarray[(OPS * slots * n * sp_w,), np.dtype[np.int32]]
    out_host_ty = np.ndarray[(OPS * slots * n * out_w,), np.dtype[np.int32]]

    kernel = iron.ExternalFunction(
        "wave_add",
        arg_types=[bcast_ty, split_ty, out_ty],
        source_string=f"""
#include <stdint.h>
extern "C" void wave_add(
    const int32_t *a, const int32_t *b, int32_t *o
) {{
    for (int i = 0; i < {out_w}; ++i) o[i] = a[i] + b[i];
}}
""",
    )

    def compute(ctx: ComputeContext, split_receive, kernel):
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

    bcast_taps = [
        TensorAccessPattern(
            [OPS * slots * bc_w],
            op * slots * bc_w,
            [slots * bc_w],
            [1],
        )
        for op in range(OPS)
    ]
    split_taps = [
        TensorAccessPattern(
            [OPS * slots * n * sp_w],
            op * slots * n * sp_w,
            [slots * n, sp_w],
            [sp_w, 1],
        )
        for op in range(OPS)
    ]
    out_taps = [
        TensorAccessPattern(
            [OPS * slots * n * out_w],
            op * slots * n * out_w,
            [slots * n, out_w],
            [out_w, 1],
        )
        for op in range(OPS)
    ]

    if not dynamic:

        def control(ctx: ControlContext, bcast_src, split_src, out_dst):
            task = iron.TaskGroup()
            for op, g in enumerate(FIXED_STARTS):
                group = ctx.groups[g]
                group.input_bcast.fill(
                    bcast_src, tap=bcast_taps[op], group=task, wait=True
                )
                group.input_split.fill(
                    split_src, tap=split_taps[op], group=task, wait=True
                )
                group.output.drain(
                    out_dst, tap=out_taps[op], group=task, wait=True
                )
            task.finish()

        control_args = [bcast_host_ty, split_host_ty, out_host_ty]
    else:

        def control(
            ctx: ControlContext, bcast_src, split_src, out_dst, s0, s1, s2
        ):
            i32 = IntegerType.get_signless(32)
            for op, start in enumerate((s0, s1, s2)):
                for g, group in enumerate(ctx.groups):
                    with if_(
                        arith.cmpi(
                            CmpIPredicate.eq,
                            start,
                            arith.constant(i32, g),
                        )
                    ):
                        task = iron.TaskGroup()
                        group.input_bcast.fill(
                            bcast_src, tap=bcast_taps[op], group=task,
                            wait=True
                        )
                        group.input_split.fill(
                            split_src, tap=split_taps[op], group=task,
                            wait=True
                        )
                        group.output.drain(
                            out_dst,
                            tap=out_taps[op],
                            group=task,
                            wait=True,
                        )
                        task.finish()

        control_args = [bcast_host_ty, split_host_ty, out_host_ty, *starts]

    return design.build(control, control_args, compute, [kernel])


@iron.jit
def wave_fixed(bcast: iron.In, split: iron.In, out: iron.Out):
    return build(False)


@iron.jit
def wave_dynamic(
    bcast: iron.In,
    split: iron.In,
    out: iron.Out,
    *,
    s0: DispatchTime[np.int32],
    s1: DispatchTime[np.int32],
    s2: DispatchTime[np.int32],
):
    return build(True, (s0, s1, s2))


def run_check() -> int:
    text = str(build(False))
    required = ["aie.dma_start", "wave_add"]
    missing = [item for item in required if item not in text]
    if missing:
        print("FAIL: fixed IR is missing " + ", ".join(missing), file=sys.stderr)
        return 1
    print("PASS: fixed wave IR builds")
    return 0


def run_probe() -> int:
    bcast, split, expected, out_fixed = _host_data()
    bcast_t = iron.tensor(bcast.reshape(-1))
    split_t = iron.tensor(split.reshape(-1))

    wave_fixed(bcast_t, split_t, out_fixed)
    got_fixed = out_fixed.numpy().reshape(OPS, RING_SLOTS, CONFIG.computes_per_group, -1)

    out_dyn = iron.zeros(
        (OPS * RING_SLOTS * CONFIG.computes_per_group * CONFIG.output_words,),
        dtype=np.int32,
    )
    wave_dynamic(
        bcast_t,
        split_t,
        out_dyn,
        s0=FIXED_STARTS[0],
        s1=FIXED_STARTS[1],
        s2=FIXED_STARTS[2],
    )
    got_dyn = out_dyn.numpy().reshape(OPS, RING_SLOTS, CONFIG.computes_per_group, -1)

    for label, got in (("fixed", got_fixed), ("dynamic", got_dyn)):
        bad = np.argwhere(got != expected)
        if bad.size:
            i = tuple(int(x) for x in bad[0])
            print(
                f"FAIL {label}: {len(bad)} mismatches; first {i}: "
                f"got {got[i]}, want {expected[i]}",
                file=sys.stderr,
            )
            return 1
    print(
        "PASS: fixed and dynamic waves match for starts "
        + ", ".join(str(s) for s in FIXED_STARTS)
    )

    bench = run_iters(
        wave_dynamic,
        bcast_t,
        split_t,
        out_dyn,
        s0=FIXED_STARTS[0],
        s1=FIXED_STARTS[1],
        s2=FIXED_STARTS[2],
        warmup=WARMUP,
        iters=ITERS,
    )
    for label, stats in (
        ("npu", bench.npu),
        ("dispatch", bench.dispatch),
        ("e2e", bench.e2e),
    ):
        if stats is None:
            continue
        print(
            f"{label}: avg {stats.avg_us:.1f} us "
            f"(min {stats.min_us:.1f}, max {stats.max_us:.1f})"
        )
        print(
            f"  {WAVES} waves at this {label} cost: "
            f"{stats.avg_us * WAVES / 1000.0:.2f} ms"
        )
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="check the generated fixed IR without running the NPU",
    )
    args = parser.parse_args(argv)
    if args.check:
        return run_check()
    return run_probe()


if __name__ == "__main__":
    sys.exit(main())
