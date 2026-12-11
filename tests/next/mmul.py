"""Simulate a list of mmul operations through the fixed Design data flow.

Each operation contributes the transport it would need for one token: bf16
activation objects on the broadcast path, quantized weight objects on the split
path, and bf16 output objects on the output path. The compute kernel does no
dequantization or mmul. It only cycles the ring slots and stamps a tag into each
output object, so the test measures the data flow rather than arithmetic.

An operation is split into 512-column bands, one band per pass over all 32
compute tiles. Every compute tile owns 16 output columns, so a band re-reads
its activation objects but gives each compute its own weight and output
objects. Object counts come from the fixed Design buffer sizes:

    activations = ceil(rows * 2 / input_bcast_bytes)
    weights     = ceil(rows * 16 * bits_per_weight / 8 / input_split_bytes)
    outputs     = ceil(16 * 2 / output_bytes)

Run it with the NPU attached:

    python tests/next/mmul.py

Inspect the generated MLIR instead:

    python tests/next/mmul.py --mlir
    python tests/next/mmul.py --mlir out.mlir

Simulate a different list (repeat ``--op``):

    python tests/next/mmul.py \
        --op gate:1536x12288:q4_0 --op down:12288x1536:q4_0

Timing comes from ``run_iters`` with 5 warmup and 20 measured iterations.
``--reps`` repeats the whole control program inside one call, so the
work-versus-dispatch difference is visible by comparing two rep counts. The
report includes the total transported bytes and the logical weight bytes, so
the weight bandwidth excludes band and buffer padding.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from aie import iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron.controlflow import range_
from aie.utils.benchmark import run_iters

SRC_NEXT = Path(__file__).resolve().parents[2] / "src" / "next"
if str(SRC_NEXT) not in sys.path:
    sys.path.insert(0, str(SRC_NEXT))

from design import (
    RING_SLOTS,
    ComputeContext,
    ControlContext,
    Design,
    DesignConfig,
)

CONFIG = DesignConfig()

# A compute tile owns 16 output columns. A band is one pass over all groups and
# computes, and one token is two bytes in bf16.
COMPUTE_COLUMNS = 16
TOKEN_BYTES = 2

QUANT_BITS_PER_WEIGHT = {
    "q2_0": 2.25,
    "q4_0": 4.5,
    "q4_k": 4.5,
    "q5_k": 5.5,
    "q6_k": 6.5625,
    "q8_0": 8.5,
    "f16": 16.0,
}

# Tags must stay unique across the whole simulated list.
TAG_STEP = 100000

WARMUP = 5
ITERS = 20

DEFAULT_SPEC = (
    "attn_kv:1536x512:q4_0,"
    "inp_gate:1536x256:q4_0,"
    "ffn_gate_up:1536x12288:q4_0,"
    "ffn_down:12288x1536:q4_0,"
    "head_probe:2048x2048:q6_k"
)


@dataclass(frozen=True)
class Mmul:
    """One matmul: rows is the reduction dimension, cols the output width."""

    name: str
    rows: int
    cols: int
    quant: str


@dataclass(frozen=True)
class _Entry:
    mmul: Mmul
    bands: int
    acts: int
    weights: int
    outs: int
    bcast_offset: int
    split_offset: int
    out_offset: int
    bcast_words: int
    split_words: int
    out_words: int


@dataclass(frozen=True)
class _Plan:
    entries: tuple[_Entry, ...]
    tail: _Entry | None
    bcast_words: int
    split_words: int
    out_words: int


def _ceil_div(value: int, divisor: int) -> int:
    return -(-value // divisor)


def _tag(op_index: int, out_index: int) -> int:
    return (op_index + 1) * TAG_STEP + out_index


def parse_ops(spec: str) -> tuple[Mmul, ...]:
    """Parse ``[name:]rowsxcols:quant`` items separated by commas."""
    ops = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) == 3:
            name, shape, quant = parts
        elif len(parts) == 2:
            name, (shape, quant) = f"op{len(ops)}", parts
        else:
            raise ValueError(f"bad operation {item!r}; use [NAME:]ROWSxCOLS:QUANT")
        try:
            rows, cols = (int(part) for part in shape.lower().split("x"))
        except ValueError as err:
            raise ValueError(f"bad shape in {item!r}; use ROWSxCOLS") from err
        if name in {op.name for op in ops}:
            raise ValueError(f"duplicate operation name {name!r}")
        if rows < 1 or cols < 1:
            raise ValueError(f"{item!r}: rows and cols must be positive")
        if quant not in QUANT_BITS_PER_WEIGHT:
            known = ", ".join(sorted(QUANT_BITS_PER_WEIGHT))
            raise ValueError(f"{item!r}: unknown quant {quant!r}; known: {known}")
        ops.append(Mmul(name, rows, cols, quant))
    if not ops:
        raise ValueError("the operation list is empty")
    return tuple(ops)


def _weight_bytes(mmul: Mmul) -> int:
    """Packed weight bytes for one compute tile in one 512-column band."""
    weight_bits = mmul.rows * COMPUTE_COLUMNS * QUANT_BITS_PER_WEIGHT[mmul.quant]
    return math.ceil(weight_bits / 8)


def _actual_weight_bytes(ops: tuple[Mmul, ...]) -> int:
    """Logical packed weight bytes for the whole list, without band padding."""
    return sum(
        math.ceil(op.rows * op.cols * QUANT_BITS_PER_WEIGHT[op.quant] / 8) for op in ops
    )


def _counts(mmul: Mmul, config: DesignConfig) -> tuple[int, int, int, int]:
    """Return bands, activation objects, weight objects and output objects."""
    band_columns = config.groups * config.computes_per_group * COMPUTE_COLUMNS
    bands = _ceil_div(mmul.cols, band_columns)
    acts = _ceil_div(mmul.rows * TOKEN_BYTES, config.input_bcast_bytes)
    weights = _ceil_div(_weight_bytes(mmul), config.input_split_bytes)
    outs = _ceil_div(COMPUTE_COLUMNS * TOKEN_BYTES, config.output_bytes)
    return bands, acts, weights, outs


def _make_plan(
    config: DesignConfig,
    ops: tuple[Mmul, ...],
    broadcast_all: bool,
) -> _Plan:
    groups = config.groups
    computes = config.computes_per_group
    bcast_streams = 1 if broadcast_all else groups
    bcast_cursor = 0
    split_cursor = 0
    out_cursor = 0
    entries = []
    for mmul in ops:
        bands, acts, weights, outs = _counts(mmul, config)
        bcast_words = bcast_streams * bands * acts * config.input_bcast_bytes // 4
        split_words = (
            groups * bands * weights * computes * config.input_split_bytes // 4
        )
        out_words = groups * bands * outs * computes * config.output_bytes // 4
        entries.append(
            _Entry(
                mmul=mmul,
                bands=bands,
                acts=acts,
                weights=weights,
                outs=outs,
                bcast_offset=bcast_cursor,
                split_offset=split_cursor,
                out_offset=out_cursor,
                bcast_words=bcast_words,
                split_words=split_words,
                out_words=out_words,
            )
        )
        bcast_cursor += bcast_words
        split_cursor += split_words
        out_cursor += out_words

    # Every ring must return to its first BD at the end of a rep. Add one
    # small turn when the rep's user operations leave a ring mid-cycle; the
    # next rep then starts on slot 0 and can use the same static slot order.
    acts = (-sum(e.bands * e.acts for e in entries)) % RING_SLOTS
    weights = (-sum(e.bands * e.weights for e in entries)) % RING_SLOTS
    outs = (-sum(e.bands * e.outs for e in entries)) % RING_SLOTS
    tail = None
    if acts or weights or outs:
        bcast_words = bcast_streams * acts * config.input_bcast_bytes // 4
        split_words = groups * weights * computes * config.input_split_bytes // 4
        out_words = groups * outs * computes * config.output_bytes // 4
        tail = _Entry(
            mmul=Mmul("_pad", 1, 1, "q4_0"),
            bands=1,
            acts=acts,
            weights=weights,
            outs=outs,
            bcast_offset=bcast_cursor,
            split_offset=split_cursor,
            out_offset=out_cursor,
            bcast_words=bcast_words,
            split_words=split_words,
            out_words=out_words,
        )
        bcast_cursor += bcast_words
        split_cursor += split_words
        out_cursor += out_words

    return _Plan(tuple(entries), tail, bcast_cursor, split_cursor, out_cursor)


def _tap(total_words: int, offset: int, length: int) -> TensorAccessPattern:
    return TensorAccessPattern([total_words], offset, [length], [1])


def _scenario(plan: _Plan) -> tuple[tuple[int, _Entry], ...]:
    """One rep: the user operations, then the ring-reset tail."""
    scenario = list(enumerate(plan.entries))
    if plan.tail is not None:
        scenario.append((len(plan.entries), plan.tail))
    return tuple(scenario)


def build(
    config: DesignConfig = CONFIG,
    ops: tuple[Mmul, ...] | None = None,
    broadcast_all: bool = False,
    reps: int = 1,
):
    """Return the resolved MLIR module for one simulated mmul list."""
    ops = parse_ops(DEFAULT_SPEC) if ops is None else ops
    design = Design(config)
    plan = _make_plan(config, ops, broadcast_all)
    scenario = _scenario(plan)
    groups = config.groups
    out_w = config.output_words

    out_ty = np.ndarray[(out_w,), np.dtype[np.int32]]
    bcast_host_ty = np.ndarray[(plan.bcast_words,), np.dtype[np.int32]]
    split_host_ty = np.ndarray[(plan.split_words,), np.dtype[np.int32]]
    out_host_ty = np.ndarray[(plan.out_words,), np.dtype[np.int32]]

    kernel = iron.ExternalFunction(
        "mmul_stub",
        arg_types=[out_ty, np.int32],
        source_string=f"""
#include <stdint.h>
extern "C" void mmul_stub(int32_t *out, int32_t tag) {{
    for (int i = 0; i < {out_w}; ++i) out[i] = tag;
}}
""",
    )

    def compute(ctx: ComputeContext, kernel):
        # The ring views are one continuous stream within a rep: each DMA
        # channel keeps cycling its BDs, so the slot counters must not reset at
        # an operation boundary. The tail in the scenario returns every ring
        # to slot 0, so the next rep can start the same static slot order.
        for _ in range_(reps):
            bcast_index = 0
            split_index = 0
            out_index = 0
            for op_index, entry in scenario:
                for band in range(entry.bands):
                    for _ in range(entry.acts):
                        bcast = ctx.input_bcast[bcast_index % RING_SLOTS]
                        bcast_index += 1
                        bcast.cons.acquire(1)
                        bcast.prod.release(1)
                    for _ in range(entry.weights):
                        split = ctx.input_split[split_index % RING_SLOTS]
                        split_index += 1
                        split.cons.acquire(1)
                        split.prod.release(1)
                    for o in range(entry.outs):
                        out = ctx.output[out_index % RING_SLOTS]
                        out_index += 1
                        out.prod.acquire(1)
                        kernel(out.buf, _tag(op_index, band * entry.outs + o))
                        out.cons.release(1)

    def control(ctx: ControlContext, bcast_src, split_src, out_dst):
        def transfer(entry):
            task_group = iron.TaskGroup()
            if broadcast_all:
                if entry.bcast_words:
                    ctx.broadcast_all.fill(
                        bcast_src,
                        tap=_tap(
                            plan.bcast_words,
                            entry.bcast_offset,
                            entry.bcast_words,
                        ),
                        group=task_group,
                        wait=True,
                    )
            else:
                per_group = entry.bcast_words // groups
                if per_group:
                    for g, flows in enumerate(ctx.groups):
                        flows.input_bcast.fill(
                            bcast_src,
                            tap=_tap(
                                plan.bcast_words,
                                entry.bcast_offset + g * per_group,
                                per_group,
                            ),
                            group=task_group,
                            wait=True,
                        )
            per_group_split = entry.split_words // groups
            if per_group_split:
                for g, flows in enumerate(ctx.groups):
                    flows.input_split.fill(
                        split_src,
                        tap=_tap(
                            plan.split_words,
                            entry.split_offset + g * per_group_split,
                            per_group_split,
                        ),
                        group=task_group,
                        wait=True,
                    )
            per_group_out = entry.out_words // groups
            if per_group_out:
                for g, flows in enumerate(ctx.groups):
                    flows.output.drain(
                        out_dst,
                        tap=_tap(
                            plan.out_words,
                            entry.out_offset + g * per_group_out,
                            per_group_out,
                        ),
                        group=task_group,
                        wait=True,
                    )
            task_group.finish()

        for _ in range_(reps):
            for _, entry in scenario:
                transfer(entry)

    return design.build(
        control,
        [bcast_host_ty, split_host_ty, out_host_ty],
        compute,
        [kernel],
    )


@iron.jit
def simulate(
    bcast: iron.In,
    split: iron.In,
    out: iron.Out,
    *,
    spec: iron.CompileTime[str] = DEFAULT_SPEC,
    broadcast_all: iron.CompileTime[int] = 0,
    reps: iron.CompileTime[int] = 1,
):
    return build(CONFIG, parse_ops(spec), bool(broadcast_all), reps)


def run(
    spec: str,
    broadcast_all: bool = False,
    reps: int = 1,
    warmup: int = WARMUP,
    iters: int = ITERS,
) -> int:
    ops = parse_ops(spec)
    plan = _make_plan(CONFIG, ops, broadcast_all)
    groups = CONFIG.groups
    out_w = CONFIG.output_words

    bcast_np = np.zeros((plan.bcast_words,), dtype=np.int32)
    split_np = np.zeros((plan.split_words,), dtype=np.int32)
    out = iron.zeros((plan.out_words,), dtype=np.int32)
    bench = run_iters(
        simulate,
        iron.tensor(bcast_np),
        iron.tensor(split_np),
        out,
        spec=spec,
        broadcast_all=int(broadcast_all),
        reps=reps,
        warmup=warmup,
        iters=iters,
    )

    expected = np.zeros((plan.out_words,), dtype=np.int32)
    computes = CONFIG.computes_per_group

    def fill_expected(op_index: int, entry: _Entry) -> None:
        per_group = entry.out_words // groups
        for g in range(groups):
            start = entry.out_offset + g * per_group
            region = expected[start : start + per_group].reshape(-1, out_w)
            for k in range(entry.bands * entry.outs):
                region[k * computes : (k + 1) * computes, :] = _tag(op_index, k)

    for op_index, entry in enumerate(plan.entries):
        fill_expected(op_index, entry)
    if plan.tail is not None:
        fill_expected(len(plan.entries), plan.tail)

    got = out.numpy()
    bad = np.argwhere(got != expected)
    if bad.size:
        i = tuple(int(x) for x in bad[0])
        print(
            f"FAIL: {len(bad)} mismatching words; "
            f"first {i}: got {got[i]}, want {expected[i]}",
            file=sys.stderr,
        )
        return 1

    def words(field: str) -> int:
        tail = getattr(plan.tail, field) if plan.tail is not None else 0
        return reps * (sum(getattr(entry, field) for entry in plan.entries) + tail)

    bcast_bytes = words("bcast_words") * 4
    split_bytes = words("split_words") * 4
    out_bytes = words("out_words") * 4
    total_bytes = bcast_bytes + split_bytes + out_bytes
    weight_bytes = reps * _actual_weight_bytes(ops)
    bcast_objects = bcast_bytes // CONFIG.input_bcast_bytes
    split_objects = split_bytes // CONFIG.input_split_bytes
    out_objects = out_bytes // CONFIG.output_bytes
    total_bands = sum(entry.bands for entry in plan.entries)
    mode = "all" if broadcast_all else "group"
    print(
        f"PASS: {len(ops)} mmuls x {reps} reps, {total_bands} bands/rep, "
        f"{mode} broadcast; {bcast_objects} bcast + {split_objects} split + "
        f"{out_objects} output objects"
    )

    stats = bench.npu or bench.dispatch or bench.e2e
    timing = (
        "npu"
        if bench.npu is not None
        else "dispatch"
        if bench.dispatch is not None
        else "e2e"
    )

    def bandwidth(nbytes: int, us: float) -> float:
        return nbytes / (us * 1e3)

    print(
        f"timing ({timing}): avg {stats.avg_us:.1f} us "
        f"(min {stats.min_us:.1f}, max {stats.max_us:.1f}), "
        f"{warmup} warmup + {iters} iters"
    )
    print(
        f"traffic: bcast {bcast_bytes / 1e6:.2f} MB, "
        f"split {split_bytes / 1e6:.2f} MB, "
        f"output {out_bytes / 1e6:.2f} MB, "
        f"total {total_bytes / 1e6:.2f} MB"
    )
    print(
        f"total bandwidth: avg {bandwidth(total_bytes, stats.avg_us):.1f} GB/s "
        f"(min {bandwidth(total_bytes, stats.max_us):.1f}, "
        f"max {bandwidth(total_bytes, stats.min_us):.1f})"
    )
    print(
        f"weight bandwidth (logical, no padding): "
        f"avg {bandwidth(weight_bytes, stats.avg_us):.1f} GB/s "
        f"({weight_bytes / 1e6:.2f} MB weights vs "
        f"{split_bytes / 1e6:.2f} MB split traffic)"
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
    parser.add_argument(
        "--op",
        action="append",
        metavar="[NAME:]ROWSxCOLS:QUANT",
        help="operation to simulate; repeat for a list (default: built-in list)",
    )
    parser.add_argument(
        "--bcast",
        choices=("group", "all"),
        default="group",
        help="broadcast activations per group, or once from group 0",
    )
    parser.add_argument(
        "--reps",
        type=int,
        default=1,
        help="repeat the whole control program this many times per call",
    )
    parser.add_argument("--warmup", type=int, default=WARMUP)
    parser.add_argument("--iters", type=int, default=ITERS)
    args = parser.parse_args(argv)

    if args.reps < 1:
        parser.error("--reps must be positive")
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if args.iters < 1:
        parser.error("--iters must be positive")

    spec = ",".join(args.op) if args.op else DEFAULT_SPEC
    try:
        ops = parse_ops(spec)
    except ValueError as err:
        parser.error(str(err))
    broadcast_all = args.bcast == "all"

    if args.mlir is not None:
        text = str(build(CONFIG, ops, broadcast_all, args.reps))
        if args.mlir == "-":
            print(text)
        else:
            Path(args.mlir).write_text(text)
        return 0

    return run(spec, broadcast_all, args.reps, args.warmup, args.iters)


if __name__ == "__main__":
    sys.exit(main())
