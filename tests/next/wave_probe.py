"""Dynamic-wave probe: runtime group starts for a small wave.

P0 checks that one wave of three independent ops can select its group at
runtime. The fixed and dynamic modules use the same host data; only the group
selection differs. P1 measures the per-call host dispatch cost of the dynamic
module so the wave-loop design can be judged against it. P2 gives every wave
its own runtime group starts. P3 adds a second per-op field and a second output
region.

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

CONFIG = DesignConfig(
    input_bcast_bytes=64,
    input_split_bytes=64,
    output_bytes=64,
)
OPS = 3
FIXED_STARTS = (0, 2, 5)
BATCH = 4
BATCH_STARTS = (
    (0, 2, 5),
    (1, 3, 6),
    (2, 4, 7),
    (3, 5, 0),
)
BATCH8_STARTS = BATCH_STARTS + (
    (4, 6, 1),
    (5, 7, 2),
    (6, 0, 3),
    (7, 1, 4),
)
MODES = tuple((w + op) % 2 for w in range(BATCH) for op in range(OPS))
BATCH16_STARTS = tuple((w % 8, (w + 2) % 8, (w + 5) % 8) for w in range(16))
WAVES = 177
WARMUP = 5
ITERS = 20


def _host_data():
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
    expected = (bcast[:, :, None, :] + split[:, :, :, :]).astype(np.int32)
    out = iron.zeros((OPS * slots * n * out_w,), dtype=np.int32)
    return bcast, split, expected, out


def build(dynamic: bool, starts=()):
    design = Design(CONFIG)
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
                group.output.drain(out_dst, tap=out_taps[op], group=task, wait=True)
            task.finish()

        control_args = [bcast_host_ty, split_host_ty, out_host_ty]
    else:

        def emit_dynamic(ctx, bcast_src, split_src, out_dst, starts):
            i32 = IntegerType.get_signless(32)
            for op, start in enumerate(starts):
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
                            bcast_src, tap=bcast_taps[op], group=task, wait=True
                        )
                        group.input_split.fill(
                            split_src, tap=split_taps[op], group=task, wait=True
                        )
                        group.output.drain(
                            out_dst,
                            tap=out_taps[op],
                            group=task,
                            wait=True,
                        )
                        task.finish()

        def control(ctx: ControlContext, bcast_src, split_src, out_dst, s0, s1, s2):
            emit_dynamic(ctx, bcast_src, split_src, out_dst, (s0, s1, s2))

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


def _batch_host_data(waves=BATCH):
    n = CONFIG.computes_per_group
    slots = RING_SLOTS
    bc_w = CONFIG.input_bcast_words
    sp_w = CONFIG.input_split_words
    out_w = CONFIG.output_words

    bcast = np.zeros((waves, OPS, slots, bc_w), dtype=np.int32)
    split = np.zeros((waves, OPS, slots, n, sp_w), dtype=np.int32)
    for w in range(waves):
        for op in range(OPS):
            for s in range(slots):
                bcast[w, op, s, :] = 1000 + 1000 * w + 100 * op + 10 * s
                for c in range(n):
                    split[w, op, s, c, :] = 100000 * w + 10000 * op + 1000 * c + 10 * s
    expected = (bcast[:, :, :, None, :] + split[:, :, :, :, :]).astype(np.int32)
    out = iron.zeros((waves * OPS * slots * n * out_w,), dtype=np.int32)
    return bcast, split, expected, out


def build_batch(starts, waves=BATCH):
    design = Design(CONFIG)
    n = CONFIG.computes_per_group
    slots = RING_SLOTS
    bc_w = CONFIG.input_bcast_words
    sp_w = CONFIG.input_split_words
    out_w = CONFIG.output_words

    bcast_ty = np.ndarray[(bc_w,), np.dtype[np.int32]]
    split_ty = np.ndarray[(sp_w,), np.dtype[np.int32]]
    out_ty = np.ndarray[(out_w,), np.dtype[np.int32]]
    bcast_host_ty = np.ndarray[(waves * OPS * slots * bc_w,), np.dtype[np.int32]]
    split_host_ty = np.ndarray[(waves * OPS * slots * n * sp_w,), np.dtype[np.int32]]
    out_host_ty = np.ndarray[(waves * OPS * slots * n * out_w,), np.dtype[np.int32]]

    kernel = iron.ExternalFunction(
        "wave_add_batch",
        arg_types=[bcast_ty, split_ty, out_ty],
        source_string=f"""
#include <stdint.h>
extern "C" void wave_add_batch(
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
        [
            TensorAccessPattern(
                [waves * OPS * slots * bc_w],
                ((w * OPS) + op) * slots * bc_w,
                [slots * bc_w],
                [1],
            )
            for op in range(OPS)
        ]
        for w in range(waves)
    ]
    split_taps = [
        [
            TensorAccessPattern(
                [waves * OPS * slots * n * sp_w],
                ((w * OPS) + op) * slots * n * sp_w,
                [slots * n, sp_w],
                [sp_w, 1],
            )
            for op in range(OPS)
        ]
        for w in range(waves)
    ]
    out_taps = [
        [
            TensorAccessPattern(
                [waves * OPS * slots * n * out_w],
                ((w * OPS) + op) * slots * n * out_w,
                [slots * n, out_w],
                [out_w, 1],
            )
            for op in range(OPS)
        ]
        for w in range(waves)
    ]

    def control(ctx: ControlContext, bcast_src, split_src, out_dst, *starts):
        i32 = IntegerType.get_signless(32)
        for w in range(waves):
            for op in range(OPS):
                start = starts[w * OPS + op]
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
                            bcast_src,
                            tap=bcast_taps[w][op],
                            group=task,
                            wait=True,
                        )
                        group.input_split.fill(
                            split_src,
                            tap=split_taps[w][op],
                            group=task,
                            wait=True,
                        )
                        group.output.drain(
                            out_dst,
                            tap=out_taps[w][op],
                            group=task,
                            wait=True,
                        )
                        task.finish()

    control_args = [
        bcast_host_ty,
        split_host_ty,
        out_host_ty,
        *starts,
    ]
    return design.build(control, control_args, compute, [kernel])


@iron.jit
def wave_batch(
    bcast: iron.In,
    split: iron.In,
    out: iron.Out,
    *,
    s00: DispatchTime[np.int32],
    s01: DispatchTime[np.int32],
    s02: DispatchTime[np.int32],
    s10: DispatchTime[np.int32],
    s11: DispatchTime[np.int32],
    s12: DispatchTime[np.int32],
    s20: DispatchTime[np.int32],
    s21: DispatchTime[np.int32],
    s22: DispatchTime[np.int32],
    s30: DispatchTime[np.int32],
    s31: DispatchTime[np.int32],
    s32: DispatchTime[np.int32],
):
    return build_batch((s00, s01, s02, s10, s11, s12, s20, s21, s22, s30, s31, s32))


@iron.jit
def wave8(
    bcast: iron.In,
    split: iron.In,
    out: iron.Out,
    *,
    s00: DispatchTime[np.int32],
    s01: DispatchTime[np.int32],
    s02: DispatchTime[np.int32],
    s10: DispatchTime[np.int32],
    s11: DispatchTime[np.int32],
    s12: DispatchTime[np.int32],
    s20: DispatchTime[np.int32],
    s21: DispatchTime[np.int32],
    s22: DispatchTime[np.int32],
    s30: DispatchTime[np.int32],
    s31: DispatchTime[np.int32],
    s32: DispatchTime[np.int32],
    s40: DispatchTime[np.int32],
    s41: DispatchTime[np.int32],
    s42: DispatchTime[np.int32],
    s50: DispatchTime[np.int32],
    s51: DispatchTime[np.int32],
    s52: DispatchTime[np.int32],
    s60: DispatchTime[np.int32],
    s61: DispatchTime[np.int32],
    s62: DispatchTime[np.int32],
    s70: DispatchTime[np.int32],
    s71: DispatchTime[np.int32],
    s72: DispatchTime[np.int32],
):
    return build_batch(
        (
            s00,
            s01,
            s02,
            s10,
            s11,
            s12,
            s20,
            s21,
            s22,
            s30,
            s31,
            s32,
            s40,
            s41,
            s42,
            s50,
            s51,
            s52,
            s60,
            s61,
            s62,
            s70,
            s71,
            s72,
        ),
        waves=8,
    )


def _mode_host_data():
    n = CONFIG.computes_per_group
    slots = RING_SLOTS
    bc_w = CONFIG.input_bcast_words
    sp_w = CONFIG.input_split_words
    out_w = CONFIG.output_words

    bcast = np.zeros((BATCH, OPS, slots, bc_w), dtype=np.int32)
    split = np.zeros((BATCH, OPS, slots, n, sp_w), dtype=np.int32)
    for w in range(BATCH):
        for op in range(OPS):
            for s in range(slots):
                bcast[w, op, s, :] = 1000 + 1000 * w + 100 * op + 10 * s
                for c in range(n):
                    split[w, op, s, c, :] = 100000 * w + 10000 * op + 1000 * c + 10 * s
    base = (bcast[:, :, :, None, :] + split[:, :, :, :, :]).astype(np.int32)
    expected = np.zeros((BATCH, OPS, 2, slots, n, out_w), dtype=np.int32)
    for w in range(BATCH):
        for op in range(OPS):
            expected[w, op, MODES[w * OPS + op], :, :, :] = base[w, op]
    out = iron.zeros((BATCH * OPS * 2 * slots * n * out_w,), dtype=np.int32)
    return bcast, split, expected, out


def build_mode(starts_modes):
    design = Design(CONFIG)
    n = CONFIG.computes_per_group
    slots = RING_SLOTS
    bc_w = CONFIG.input_bcast_words
    sp_w = CONFIG.input_split_words
    out_w = CONFIG.output_words

    bcast_ty = np.ndarray[(bc_w,), np.dtype[np.int32]]
    split_ty = np.ndarray[(sp_w,), np.dtype[np.int32]]
    out_ty = np.ndarray[(out_w,), np.dtype[np.int32]]
    bcast_host_ty = np.ndarray[(BATCH * OPS * slots * bc_w,), np.dtype[np.int32]]
    split_host_ty = np.ndarray[(BATCH * OPS * slots * n * sp_w,), np.dtype[np.int32]]
    out_host_ty = np.ndarray[(BATCH * OPS * 2 * slots * n * out_w,), np.dtype[np.int32]]

    kernel = iron.ExternalFunction(
        "wave_add_mode",
        arg_types=[bcast_ty, split_ty, out_ty],
        source_string=f"""
#include <stdint.h>
extern "C" void wave_add_mode(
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
        [
            TensorAccessPattern(
                [BATCH * OPS * slots * bc_w],
                ((w * OPS) + op) * slots * bc_w,
                [slots * bc_w],
                [1],
            )
            for op in range(OPS)
        ]
        for w in range(BATCH)
    ]
    split_taps = [
        [
            TensorAccessPattern(
                [BATCH * OPS * slots * n * sp_w],
                ((w * OPS) + op) * slots * n * sp_w,
                [slots * n, sp_w],
                [sp_w, 1],
            )
            for op in range(OPS)
        ]
        for w in range(BATCH)
    ]
    out_taps = [
        [
            [
                TensorAccessPattern(
                    [BATCH * OPS * 2 * slots * n * out_w],
                    (((w * OPS) + op) * 2 + region) * slots * n * out_w,
                    [slots * n, out_w],
                    [out_w, 1],
                )
                for region in range(2)
            ]
            for op in range(OPS)
        ]
        for w in range(BATCH)
    ]

    def control(ctx: ControlContext, bcast_src, split_src, out_dst, *fields):
        i32 = IntegerType.get_signless(32)
        for w in range(BATCH):
            for op in range(OPS):
                base = (w * OPS + op) * 2
                start = fields[base]
                mode = fields[base + 1]
                for g, group in enumerate(ctx.groups):
                    with if_(
                        arith.cmpi(
                            CmpIPredicate.eq,
                            start,
                            arith.constant(i32, g),
                        )
                    ):
                        fill_task = iron.TaskGroup()
                        group.input_bcast.fill(
                            bcast_src,
                            tap=bcast_taps[w][op],
                            group=fill_task,
                            wait=True,
                        )
                        group.input_split.fill(
                            split_src,
                            tap=split_taps[w][op],
                            group=fill_task,
                            wait=True,
                        )
                        fill_task.finish()
                        for region in range(2):
                            with if_(
                                arith.cmpi(
                                    CmpIPredicate.eq,
                                    mode,
                                    arith.constant(i32, region),
                                )
                            ):
                                drain_task = iron.TaskGroup()
                                group.output.drain(
                                    out_dst,
                                    tap=out_taps[w][op][region],
                                    group=drain_task,
                                    wait=True,
                                )
                                drain_task.finish()

    control_args = [
        bcast_host_ty,
        split_host_ty,
        out_host_ty,
        *starts_modes,
    ]
    return design.build(control, control_args, compute, [kernel])


@iron.jit
def wave_mode(
    bcast: iron.In,
    split: iron.In,
    out: iron.Out,
    *,
    s00: DispatchTime[np.int32],
    m00: DispatchTime[np.int32],
    s01: DispatchTime[np.int32],
    m01: DispatchTime[np.int32],
    s02: DispatchTime[np.int32],
    m02: DispatchTime[np.int32],
    s10: DispatchTime[np.int32],
    m10: DispatchTime[np.int32],
    s11: DispatchTime[np.int32],
    m11: DispatchTime[np.int32],
    s12: DispatchTime[np.int32],
    m12: DispatchTime[np.int32],
    s20: DispatchTime[np.int32],
    m20: DispatchTime[np.int32],
    s21: DispatchTime[np.int32],
    m21: DispatchTime[np.int32],
    s22: DispatchTime[np.int32],
    m22: DispatchTime[np.int32],
    s30: DispatchTime[np.int32],
    m30: DispatchTime[np.int32],
    s31: DispatchTime[np.int32],
    m31: DispatchTime[np.int32],
    s32: DispatchTime[np.int32],
    m32: DispatchTime[np.int32],
):
    return build_mode(
        (
            s00,
            m00,
            s01,
            m01,
            s02,
            m02,
            s10,
            m10,
            s11,
            m11,
            s12,
            m12,
            s20,
            m20,
            s21,
            m21,
            s22,
            m22,
            s30,
            m30,
            s31,
            m31,
            s32,
            m32,
        )
    )


def run_mode() -> int:
    bcast, split, expected, out = _mode_host_data()
    bcast_t = iron.tensor(bcast.reshape(-1))
    split_t = iron.tensor(split.reshape(-1))
    flat = tuple(
        value
        for w in range(BATCH)
        for op in range(OPS)
        for value in (BATCH_STARTS[w][op], MODES[w * OPS + op])
    )
    kwargs = {}
    for w in range(BATCH):
        for op in range(OPS):
            index = (w * OPS + op) * 2
            kwargs[f"s{w}{op}"] = flat[index]
            kwargs[f"m{w}{op}"] = flat[index + 1]
    wave_mode(bcast_t, split_t, out, **kwargs)
    got = out.numpy().reshape(BATCH, OPS, 2, RING_SLOTS, CONFIG.computes_per_group, -1)
    bad = np.argwhere(got != expected)
    if bad.size:
        i = tuple(int(x) for x in bad[0])
        print(
            f"FAIL mode: {len(bad)} mismatches; first {i}: "
            f"got {got[i]}, want {expected[i]}",
            file=sys.stderr,
        )
        return 1
    print("PASS: per-op start and mode")

    bench = run_iters(
        wave_mode,
        bcast_t,
        split_t,
        out,
        **kwargs,
        warmup=WARMUP,
        iters=ITERS,
    )
    stats = bench.e2e or bench.dispatch or bench.npu
    if stats is not None:
        calls = (WAVES + BATCH - 1) // BATCH
        print(
            f"  {BATCH} waves/call, 2 fields/op: e2e avg "
            f"{stats.avg_us:.1f} us, per wave {stats.avg_us / BATCH:.1f} us"
        )
        print(
            f"    {WAVES} waves as {calls} calls: "
            f"{stats.avg_us * calls / 1000.0:.2f} ms"
        )
    if bench.npu is not None:
        print(f"  npu avg {bench.npu.avg_us:.1f} us")
    return 0


@iron.jit
def wave16(
    bcast: iron.In,
    split: iron.In,
    out: iron.Out,
    *,
    s00: DispatchTime[np.int32],
    s01: DispatchTime[np.int32],
    s02: DispatchTime[np.int32],
    s10: DispatchTime[np.int32],
    s11: DispatchTime[np.int32],
    s12: DispatchTime[np.int32],
    s20: DispatchTime[np.int32],
    s21: DispatchTime[np.int32],
    s22: DispatchTime[np.int32],
    s30: DispatchTime[np.int32],
    s31: DispatchTime[np.int32],
    s32: DispatchTime[np.int32],
    s40: DispatchTime[np.int32],
    s41: DispatchTime[np.int32],
    s42: DispatchTime[np.int32],
    s50: DispatchTime[np.int32],
    s51: DispatchTime[np.int32],
    s52: DispatchTime[np.int32],
    s60: DispatchTime[np.int32],
    s61: DispatchTime[np.int32],
    s62: DispatchTime[np.int32],
    s70: DispatchTime[np.int32],
    s71: DispatchTime[np.int32],
    s72: DispatchTime[np.int32],
    s80: DispatchTime[np.int32],
    s81: DispatchTime[np.int32],
    s82: DispatchTime[np.int32],
    s90: DispatchTime[np.int32],
    s91: DispatchTime[np.int32],
    s92: DispatchTime[np.int32],
    s100: DispatchTime[np.int32],
    s101: DispatchTime[np.int32],
    s102: DispatchTime[np.int32],
    s110: DispatchTime[np.int32],
    s111: DispatchTime[np.int32],
    s112: DispatchTime[np.int32],
    s120: DispatchTime[np.int32],
    s121: DispatchTime[np.int32],
    s122: DispatchTime[np.int32],
    s130: DispatchTime[np.int32],
    s131: DispatchTime[np.int32],
    s132: DispatchTime[np.int32],
    s140: DispatchTime[np.int32],
    s141: DispatchTime[np.int32],
    s142: DispatchTime[np.int32],
    s150: DispatchTime[np.int32],
    s151: DispatchTime[np.int32],
    s152: DispatchTime[np.int32],
):
    return build_batch(
        (
            s00,
            s01,
            s02,
            s10,
            s11,
            s12,
            s20,
            s21,
            s22,
            s30,
            s31,
            s32,
            s40,
            s41,
            s42,
            s50,
            s51,
            s52,
            s60,
            s61,
            s62,
            s70,
            s71,
            s72,
            s80,
            s81,
            s82,
            s90,
            s91,
            s92,
            s100,
            s101,
            s102,
            s110,
            s111,
            s112,
            s120,
            s121,
            s122,
            s130,
            s131,
            s132,
            s140,
            s141,
            s142,
            s150,
            s151,
            s152,
        ),
        waves=16,
    )


def run_batch(waves=BATCH, jit=wave_batch, starts_flat=None) -> int:
    bcast, split, expected, out = _batch_host_data(waves)
    bcast_t = iron.tensor(bcast.reshape(-1))
    split_t = iron.tensor(split.reshape(-1))
    flat = (
        tuple(start for wave in BATCH_STARTS for start in wave)
        if starts_flat is None
        else starts_flat
    )
    jit(
        bcast_t,
        split_t,
        out,
        **{f"s{index // OPS}{index % OPS}": start for index, start in enumerate(flat)},
    )
    got = out.numpy().reshape(waves, OPS, RING_SLOTS, CONFIG.computes_per_group, -1)
    bad = np.argwhere(got != expected)
    if bad.size:
        i = tuple(int(x) for x in bad[0])
        print(
            f"FAIL batch: {len(bad)} mismatches; first {i}: "
            f"got {got[i]}, want {expected[i]}",
            file=sys.stderr,
        )
        return 1
    print(f"PASS: {waves} waves/call with per-wave starts")

    bench = run_iters(
        jit,
        bcast_t,
        split_t,
        out,
        **{f"s{index // OPS}{index % OPS}": start for index, start in enumerate(flat)},
        warmup=WARMUP,
        iters=ITERS,
    )
    stats = bench.e2e or bench.dispatch or bench.npu
    if stats is not None:
        calls = (WAVES + waves - 1) // waves
        print(
            f"  {waves} waves/call: e2e avg {stats.avg_us:.1f} us, "
            f"per wave {stats.avg_us / waves:.1f} us"
        )
        print(
            f"    {WAVES} waves as {calls} calls: "
            f"{stats.avg_us * calls / 1000.0:.2f} ms"
        )
    if bench.npu is not None:
        print(f"  npu avg {bench.npu.avg_us:.1f} us")
    return 0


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
    got_fixed = out_fixed.numpy().reshape(
        OPS, RING_SLOTS, CONFIG.computes_per_group, -1
    )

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

    run_batch()
    flat8 = tuple(start for wave in BATCH8_STARTS for start in wave)
    run_batch(8, wave8, flat8)
    flat16 = tuple(start for wave in BATCH16_STARTS for start in wave)
    run_batch(16, wave16, flat16)
    return run_mode()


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
