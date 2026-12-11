"""Simulate a list of mmul operations through the fixed Design data flow.

Each operation contributes the transport it would need for one token: bf16
activation objects on the broadcast path, quantized weight objects on the split
path, and bf16 output objects on the output path. The compute kernel does no
dequantization or mmul. It only cycles the ring slots and stamps a tag into each
output object, so the test measures the data flow rather than arithmetic.

An operation uses an L x C grid of groups: L groups form an east cascade
chain and divide the reduction rows, and C chains cover independent column
bands. The default is L=1, C=the design's group count. Only the last group of
each chain writes an output; the others forward their partial sum. A grid may
pin its first group with ``@START``.

Each ``--op`` argument is one wave. Commas inside it list operations that must
be issued together; they must have disjoint group grids or the command fails.
Repeat ``--op`` for later waves. Wave members without ``@START`` are first-fit
inside that wave only.

A grid unit covers L*tile_rows rows and C*64 columns. Rows are padded to the
tile height and columns to a whole column grid. Every compute tile owns 16
output columns, so a band re-reads its activation objects but gives each
compute its own weight and output objects. Object counts come from the fixed
Design buffer sizes:

    activations = ceil(rows_per_group * 2 / input_bcast_bytes)
    weights     = ceil(rows_per_group * 16 * bits / 8 / input_split_bytes)
    outputs     = ceil(16 * 2 / output_bytes)

Run it with the NPU attached:

    python tests/next/mmul.py

Inspect the generated MLIR instead:

    python tests/next/mmul.py --mlir
    python tests/next/mmul.py --mlir out.mlir

Simulate a different list, optionally choosing L x C:

    python tests/next/mmul.py \
        --op gate:1536x12288:q4_0 --op down:12288x1536:q4_0
    python tests/next/mmul.py --op ffn_gate:2816x2112:q4_0:4x2
    python tests/next/mmul.py \
        --op down:704x2816:q4_0:1x4,gate:2048x512:q4_k:1x4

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
from dataclasses import dataclass, replace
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

# Weight-tile row height used by the planner and the production kernels.
TILE_ROWS = {
    "q2_0": 64,
    "q4_0": 64,
    "q4_k": 256,
    "q5_k": 256,
    "q6_k": 256,
    "q8_0": 64,
    "f16": 64,
}

# Tags must stay unique across the whole simulated list.
TAG_STEP = 100000

WARMUP = 5
ITERS = 20

DEFAULT_SPEC = (
    "attn_kv:1536x512:q4_0;"
    "inp_gate:1536x256:q4_0;"
    "ffn_gate_up:1536x12288:q4_0;"
    "ffn_down:12288x1536:q4_0;"
    "head_probe:2048x2048:q6_k"
)


@dataclass(frozen=True)
class Mmul:
    """One matmul with an L x C group grid.

    L groups form an east cascade chain and split the reduction rows. C chains
    cover independent column bands. Only the last group of each chain writes
    an output; the other L-1 groups forward their partial sum.
    """

    name: str
    rows: int
    cols: int
    quant: str
    row_groups: int = 1
    col_groups: int = CONFIG.groups
    group_start: int | None = None


@dataclass(frozen=True)
class _Entry:
    mmul: Mmul
    bands: int
    acts: int
    weights: int
    outs: int
    bcast_pad: int
    split_pad: int
    out_pad: int
    active_groups: tuple[int, ...]
    write_groups: tuple[int, ...]
    bcast_offset: int
    split_offset: int
    out_offset: int
    bcast_words: int
    split_words: int
    out_words: int

    @property
    def bcast_objects(self) -> int:
        return self.bands * self.acts + self.bcast_pad

    @property
    def split_objects(self) -> int:
        return self.bands * self.weights + self.split_pad

    @property
    def out_objects(self) -> int:
        return self.bands * self.outs + self.out_pad


@dataclass(frozen=True)
class _Plan:
    entries: tuple[_Entry, ...]
    waves: tuple[tuple[int, ...], ...]
    bcast_words: int
    split_words: int
    out_words: int


def _ceil_div(value: int, divisor: int) -> int:
    return -(-value // divisor)


def _tag(op_index: int, out_index: int) -> int:
    return (op_index + 1) * TAG_STEP + out_index


def _shape(text: str) -> tuple[int, int] | None:
    try:
        rows, cols = (int(part) for part in text.lower().split("x"))
    except ValueError:
        return None
    return rows, cols


def _parse_op(item: str, index: int) -> Mmul:
    parts = item.split(":")
    grid = None
    if len(parts) == 4:
        name, shape, quant, grid = parts
    elif len(parts) == 3 and _shape(parts[0]) is None:
        name, shape, quant = parts
    elif len(parts) in (2, 3):
        name = f"op{index}"
        shape, quant = parts[0], parts[1]
        if len(parts) == 3:
            grid = parts[2]
    else:
        raise ValueError(
            f"bad operation {item!r}; use [NAME:]ROWSxCOLS:QUANT[:LxC[@START]]"
        )
    shape_parts = _shape(shape)
    if shape_parts is None:
        raise ValueError(f"bad shape in {item!r}; use ROWSxCOLS")
    rows, cols = shape_parts
    if rows < 1 or cols < 1:
        raise ValueError(f"{item!r}: rows and cols must be positive")
    if quant not in QUANT_BITS_PER_WEIGHT:
        known = ", ".join(sorted(QUANT_BITS_PER_WEIGHT))
        raise ValueError(f"{item!r}: unknown quant {quant!r}; known: {known}")
    group_start = None
    if grid is None:
        row_groups, col_groups = 1, CONFIG.groups
    else:
        grid_text, marker, start_text = grid.partition("@")
        grid_parts = _shape(grid_text)
        if grid_parts is None:
            raise ValueError(f"bad grid in {item!r}; use LxC[@START]")
        row_groups, col_groups = grid_parts
        if marker:
            try:
                group_start = int(start_text)
            except ValueError as err:
                raise ValueError(f"bad group start in {item!r}; use @N") from err
            if group_start < 0:
                raise ValueError(f"{item!r}: group start must be non-negative")
    if row_groups < 1 or col_groups < 1:
        raise ValueError(f"{item!r}: L and C must be positive")
    groups = row_groups * col_groups
    if groups > CONFIG.groups:
        raise ValueError(f"{item!r}: L*C={groups} exceeds {CONFIG.groups} groups")
    if group_start is not None and group_start + groups > CONFIG.groups:
        raise ValueError(
            f"{item!r}: groups {group_start}.."
            f"{group_start + groups - 1} exceed {CONFIG.groups} groups"
        )
    return Mmul(
        name,
        rows,
        cols,
        quant,
        row_groups,
        col_groups,
        group_start,
    )


def parse_waves(spec: str) -> tuple[tuple[Mmul, ...], ...]:
    """Parse comma-separated wave members separated by semicolons."""
    waves = []
    names = set()
    index = 0
    for wave_text in spec.split(";"):
        if not wave_text.strip():
            continue
        wave = []
        for item in wave_text.split(","):
            item = item.strip()
            if not item:
                continue
            op = _parse_op(item, index)
            if op.name in names:
                raise ValueError(f"duplicate operation name {op.name!r}")
            names.add(op.name)
            index += 1
            wave.append(op)
        if wave:
            waves.append(tuple(wave))
    if not waves:
        raise ValueError("the operation list is empty")
    return tuple(waves)


def _actual_weight_bytes(ops: tuple[Mmul, ...]) -> int:
    """Logical packed weight bytes for the whole list, without any padding."""
    return sum(
        math.ceil(op.rows * op.cols * QUANT_BITS_PER_WEIGHT[op.quant] / 8) for op in ops
    )


def _make_entry(mmul: Mmul, config: DesignConfig) -> _Entry:
    """Return one entry for ``mmul`` with per-band object counts."""
    tile_rows = TILE_ROWS[mmul.quant]
    column_unit = mmul.col_groups * config.computes_per_group * COMPUTE_COLUMNS
    row_unit = mmul.row_groups * tile_rows
    row_blocks = _ceil_div(mmul.rows, row_unit)
    padded_rows = row_blocks * row_unit
    bands = _ceil_div(mmul.cols, column_unit)

    rows_per_group = padded_rows // mmul.row_groups
    weight_bits = rows_per_group * COMPUTE_COLUMNS * QUANT_BITS_PER_WEIGHT[mmul.quant]
    acts = _ceil_div(rows_per_group * TOKEN_BYTES, config.input_bcast_bytes)
    weights = _ceil_div(math.ceil(weight_bits / 8), config.input_split_bytes)
    outs = _ceil_div(COMPUTE_COLUMNS * TOKEN_BYTES, config.output_bytes)

    groups = mmul.row_groups * mmul.col_groups
    start = mmul.group_start if mmul.group_start is not None else 0
    active_groups = tuple(range(start, start + groups))
    write_groups = active_groups[mmul.row_groups - 1 :: mmul.row_groups]
    return _Entry(
        mmul=mmul,
        bands=bands,
        acts=acts,
        weights=weights,
        outs=outs,
        bcast_pad=(-bands * acts) % RING_SLOTS,
        split_pad=(-bands * weights) % RING_SLOTS,
        out_pad=(-bands * outs) % RING_SLOTS,
        active_groups=active_groups,
        write_groups=write_groups,
        bcast_offset=0,
        split_offset=0,
        out_offset=0,
        bcast_words=0,
        split_words=0,
        out_words=0,
    )


def _first_fit(used_mask: int, groups: int, total_groups: int) -> int | None:
    """Smallest contiguous group run that fits ``groups``."""
    for start in range(total_groups - groups + 1):
        block = ((1 << groups) - 1) << start
        if used_mask & block == 0:
            return start
    return None


def _place_waves(
    waves: tuple[tuple[Mmul, ...], ...],
    total_groups: int = CONFIG.groups,
) -> tuple[tuple[Mmul, ...], tuple[tuple[int, ...], ...]]:
    """Resolve group starts inside each explicit wave."""
    placed = []
    indices = []
    for wave_index, wave in enumerate(waves):
        used = 0
        members = []
        for op in wave:
            groups = op.row_groups * op.col_groups
            if groups > total_groups:
                raise ValueError(f"{op.name}: L*C exceeds {total_groups} groups")
            start = op.group_start
            if start is None:
                start = _first_fit(used, groups, total_groups)
                if start is None:
                    raise ValueError(
                        f"wave {wave_index} does not fit {op.name!r}: "
                        f"{groups} groups, "
                        f"{total_groups - used.bit_count()} free"
                    )
            else:
                if start + groups > total_groups:
                    raise ValueError(
                        f"{op.name}: groups {start}..{start + groups - 1} "
                        f"exceed {total_groups} groups"
                    )
                block = ((1 << groups) - 1) << start
                if used & block:
                    raise ValueError(
                        f"wave {wave_index}: {op.name!r} conflicts at @{start}"
                    )
            used |= ((1 << groups) - 1) << start
            members.append(len(placed))
            placed.append(replace(op, group_start=start))
        indices.append(tuple(members))
    return tuple(placed), tuple(indices)


def _make_plan(
    config: DesignConfig,
    ops: tuple[Mmul, ...],
    broadcast_all: bool,
    waves: tuple[tuple[int, ...], ...],
) -> _Plan:
    computes = config.computes_per_group
    bcast_cursor = 0
    split_cursor = 0
    out_cursor = 0
    entries = []
    for mmul in ops:
        entry = _make_entry(mmul, config)
        bcast_streams = 1 if broadcast_all else len(entry.active_groups)
        bcast_words = bcast_streams * entry.bcast_objects * config.input_bcast_words
        split_words = (
            len(entry.active_groups)
            * entry.split_objects
            * computes
            * config.input_split_words
        )
        out_words = (
            len(entry.write_groups) * entry.out_objects * computes * config.output_words
        )
        entries.append(
            replace(
                entry,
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

    return _Plan(
        tuple(entries),
        waves,
        bcast_cursor,
        split_cursor,
        out_cursor,
    )


def _validate_broadcast_all(
    placed: tuple[Mmul, ...],
    wave_indices: tuple[tuple[int, ...], ...],
    total_groups: int,
) -> None:
    if any(
        op.row_groups != 1
        or op.col_groups != total_groups
        or (op.group_start or 0) != 0
        for op in placed
    ):
        raise ValueError("--bcast all requires L=1, C=all groups and group start 0")
    if any(len(wave) != 1 for wave in wave_indices):
        raise ValueError("--bcast all cannot run multi-op waves")


def _prepare(
    config: DesignConfig,
    waves: tuple[tuple[Mmul, ...], ...],
    broadcast_all: bool,
) -> _Plan:
    placed, wave_indices = _place_waves(waves, config.groups)
    if broadcast_all:
        _validate_broadcast_all(placed, wave_indices, config.groups)
    return _make_plan(config, placed, broadcast_all, wave_indices)


def _tap(total_words: int, offset: int, length: int) -> TensorAccessPattern:
    return TensorAccessPattern([total_words], offset, [length], [1])


def _consume(ring, index: int) -> int:
    slot = ring[index % RING_SLOTS]
    slot.cons.acquire(1)
    slot.prod.release(1)
    return index + 1


def _write(ring, kernel, op_index: int, index: int, tag_index: int) -> int:
    slot = ring[index % RING_SLOTS]
    slot.prod.acquire(1)
    kernel(slot.buf, _tag(op_index, tag_index))
    slot.cons.release(1)
    return index + 1


def build(
    config: DesignConfig = CONFIG,
    waves: tuple[tuple[Mmul, ...], ...] | None = None,
    broadcast_all: bool = False,
    reps: int = 1,
):
    """Return the resolved MLIR module for one simulated mmul list."""
    waves = parse_waves(DEFAULT_SPEC) if waves is None else waves
    design = Design(config)
    plan = _prepare(config, waves, broadcast_all)
    groups = config.groups
    computes = config.computes_per_group
    out_w = config.output_words
    bc_w = config.input_bcast_words
    sp_w = config.input_split_words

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

    def make_compute(group_index):
        def compute(ctx: ComputeContext, kernel):
            # Every operation pads its own ring counts to a whole ping-pong
            # pair, so slot 0 is the start of every operation and every rep.
            for _ in range_(reps):
                bcast_index = 0
                split_index = 0
                out_index = 0
                for op_index, entry in enumerate(plan.entries):
                    if group_index not in entry.active_groups:
                        continue
                    for band in range(entry.bands):
                        for _ in range(entry.acts):
                            bcast_index = _consume(ctx.input_bcast, bcast_index)
                        for _ in range(entry.weights):
                            split_index = _consume(ctx.input_split, split_index)
                        if group_index in entry.write_groups:
                            for o in range(entry.outs):
                                out_index = _write(
                                    ctx.output,
                                    kernel,
                                    op_index,
                                    out_index,
                                    band * entry.outs + o,
                                )
                    for _ in range(entry.bcast_pad):
                        bcast_index = _consume(ctx.input_bcast, bcast_index)
                    for _ in range(entry.split_pad):
                        split_index = _consume(ctx.input_split, split_index)
                    if group_index in entry.write_groups:
                        for p in range(entry.out_pad):
                            out_index = _write(
                                ctx.output,
                                kernel,
                                op_index,
                                out_index,
                                entry.bands * entry.outs + p,
                            )

        return compute

    def control(ctx: ControlContext, bcast_src, split_src, out_dst):
        def transfer(entry, task_group):
            per_group_bcast = entry.bcast_objects * bc_w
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
            elif per_group_bcast:
                for i, g in enumerate(entry.active_groups):
                    ctx.groups[g].input_bcast.fill(
                        bcast_src,
                        tap=_tap(
                            plan.bcast_words,
                            entry.bcast_offset + i * per_group_bcast,
                            per_group_bcast,
                        ),
                        group=task_group,
                        wait=True,
                    )
            per_group_split = entry.split_objects * computes * sp_w
            if per_group_split:
                for i, g in enumerate(entry.active_groups):
                    ctx.groups[g].input_split.fill(
                        split_src,
                        tap=_tap(
                            plan.split_words,
                            entry.split_offset + i * per_group_split,
                            per_group_split,
                        ),
                        group=task_group,
                        wait=True,
                    )
            per_group_out = entry.out_objects * computes * out_w
            if per_group_out:
                for i, g in enumerate(entry.write_groups):
                    ctx.groups[g].output.drain(
                        out_dst,
                        tap=_tap(
                            plan.out_words,
                            entry.out_offset + i * per_group_out,
                            per_group_out,
                        ),
                        group=task_group,
                        wait=True,
                    )

        for _ in range_(reps):
            for wave in plan.waves:
                task_group = iron.TaskGroup()
                for op_index in wave:
                    transfer(plan.entries[op_index], task_group)
                task_group.finish()

    return design.build(
        control,
        [bcast_host_ty, split_host_ty, out_host_ty],
        tuple(make_compute(g) for g in range(groups)),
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
    return build(
        CONFIG,
        parse_waves(spec),
        bool(broadcast_all),
        reps,
    )


def run(
    spec: str,
    broadcast_all: bool = False,
    reps: int = 1,
    warmup: int = WARMUP,
    iters: int = ITERS,
) -> int:
    waves = parse_waves(spec)
    plan = _prepare(CONFIG, waves, broadcast_all)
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
        per_group = entry.out_objects * computes * out_w
        for i in range(len(entry.write_groups)):
            start = entry.out_offset + i * per_group
            region = expected[start : start + per_group].reshape(-1, out_w)
            for k in range(entry.out_objects):
                region[k * computes : (k + 1) * computes, :] = _tag(op_index, k)

    for op_index, entry in enumerate(plan.entries):
        fill_expected(op_index, entry)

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
        return reps * sum(getattr(entry, field) for entry in plan.entries)

    bcast_bytes = words("bcast_words") * 4
    split_bytes = words("split_words") * 4
    out_bytes = words("out_words") * 4
    total_bytes = bcast_bytes + split_bytes + out_bytes
    mmuls = tuple(entry.mmul for entry in plan.entries)
    weight_bytes = reps * _actual_weight_bytes(mmuls)
    bcast_objects = bcast_bytes // CONFIG.input_bcast_bytes
    split_objects = split_bytes // CONFIG.input_split_bytes
    out_objects = out_bytes // CONFIG.output_bytes
    total_bands = sum(entry.bands for entry in plan.entries)
    mode = "all" if broadcast_all else "group"
    print(
        f"PASS: {len(mmuls)} mmuls x {reps} reps, {len(plan.waves)} waves, "
        f"{total_bands} bands/rep, {mode} broadcast; "
        f"{bcast_objects} bcast + {split_objects} split + "
        f"{out_objects} output objects"
    )
    if any(len(wave) > 1 for wave in plan.waves):
        for wave_index, wave in enumerate(plan.waves):
            members = ", ".join(
                f"{plan.entries[i].mmul.name}"
                f"[L{plan.entries[i].mmul.row_groups}"
                f"C{plan.entries[i].mmul.col_groups}"
                f"@{plan.entries[i].mmul.group_start}]"
                for i in wave
            )
            print(f"  wave {wave_index}: {members}")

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
        metavar="[NAME:]ROWSxCOLS:QUANT[:LxC[@START]]",
        help=(
            "one wave of operations; comma-separate members. Repeat --op for "
            "later waves. An omitted grid is "
            f"1x{CONFIG.groups}."
        ),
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

    spec = ";".join(args.op) if args.op else DEFAULT_SPEC
    broadcast_all = args.bcast == "all"
    try:
        if args.mlir is not None:
            text = str(
                build(
                    CONFIG,
                    parse_waves(spec),
                    broadcast_all,
                    args.reps,
                )
            )
        else:
            return run(
                spec,
                broadcast_all,
                args.reps,
                args.warmup,
                args.iters,
            )
    except ValueError as err:
        parser.error(str(err))

    if args.mlir == "-":
        print(text)
    else:
        Path(args.mlir).write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
