"""Simulate a list of mmul operations through the fixed Design data flow.

Each operation contributes the transport it would need for one token: bf16
activation objects on the broadcast path, quantized weight objects on the split
path, and bf16 output objects on the output path. The compute kernel performs a
real bf16 multiply without dequantization: each atomic weight tile is read as a
wrapping array of bf16 values, and a float32 accumulator is rounded to bf16 once
per column band.

An operation uses an L x C grid of groups: L groups form an east cascade
chain and divide the reduction rows, and C chains cover independent column
bands. An omitted grid uses L=1 and the fewest column groups that cover the
output. Only the last group of each chain writes an output; the others forward
their partial sum. A grid may pin its first group with ``@START``.

Each ``--op`` argument is one wave. Commas inside it list operations that must
be issued together; they must have disjoint group grids or the command fails.
Repeat ``--op`` for later waves. Wave members without ``@START`` are first-fit
inside that wave only.

One compute tile accumulates a full output buffer in its float32 accumulator,
whose byte size is twice the bf16 output buffer. The compute loops are column
bands (one output buffer), row bands (one activation buffer), row tiles
(activation rows divided by weight-tile rows), and column tiles (output columns
divided by 16). Weight tiles are packed into the split objects; an atomic tile
is the canonical 64x16 or 256x16 byte size for the quantization. The wrapping
length is rounded down to a multiple of 32, and each row is a 16-lane bf16
vector multiply with ``aie::mul`` against the scalar activation.

Each worker iteration reads one config object from the first broadcast slot,
copies it to a per-tile config buffer, processes that operation, and returns.
The worker's automatic ``while(true)`` then reads the next config. The config
carries the band counts, tile geometry, per-row tile counts, object counts,
write mode, and padding.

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
work-versus-dispatch difference is visible by comparing two rep counts.
``--early-return tile|zero|store`` makes a kernel return immediately for
timing probes. ``--tile-repeat N`` runs the tile kernel N times per receive;
its output is not validated, so use it only as a timing probe. The tile
kernel groups four 16-column tiles per activation row. Within a band the
four computes take distinct column slices, so a narrow op moves only its
own columns. Without an explicit LxC, an op takes the grid with the least
padded tile work per active group and shares its wave's groups. The report
includes the total transported bytes and the logical weight bytes, so the
weight bandwidth excludes band and buffer padding.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from aie import iron
from aie.dialects import arith
from aie.dialects._arith_enum_gen import CmpIPredicate
from aie.helpers.taplib import TensorAccessPattern
from aie.ir import IndexType, IntegerType
from aie.iron.controlflow import else_, if_, range_
from aie.utils.benchmark import run_iters
from ml_dtypes import bfloat16

SRC_NEXT = Path(__file__).resolve().parents[2] / "src" / "next" / "npu"
TILE_SOURCE = Path(__file__).with_name("mmul_tile.aie.cc")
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
    input_split_bytes=2 * 1024,
    compute_split_bytes=8 * 1024,
    accum_bytes=2 * 1024,
    config_bytes=1 * 1024,
)
BF16 = np.dtype(bfloat16)
CONFIG_WORDS = CONFIG.config_bytes // 4
MAX_ROW_BANDS = 64
OBJECTS_BASE = 16
ROW_SCHEDULE_BASE = OBJECTS_BASE + MAX_ROW_BANDS

# One token is two bytes in bf16. A compute tile fills its output buffer with
# one token's columns and keeps a float32 accumulator of the same element count.
TOKEN_BYTES = np.dtype(bfloat16).itemsize
COLUMN_TILE = 16
OUTPUT_ELEMS = CONFIG.output_bytes // TOKEN_BYTES
ACCUM_ELEMS = CONFIG.accum_bytes // 4
COMPUTE_COLUMNS = OUTPUT_ELEMS
ACTIVATION_ELEMS = CONFIG.input_bcast_bytes // TOKEN_BYTES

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

WARMUP = 5
ITERS = 20

# Gemma 4 E2B, blocks 15-34: packed narrow projections, the 12k FFN
# gate and down, the F16 per-layer projection, and one Q6_K head chunk.
DEFAULT_SPEC = (
    "attn_k:1536x512:q4_0,attn_v:1536x512:q4_0,"
    "inp_gate:1536x256:q4_0,inp_proj:1536x256:q4_0;"
    "ffn_gate:1536x12288:q4_0;"
    "ffn_down:12288x1536:q4_0;"
    "layer_proj:1536x8960:f16;"
    "head_chunk:1536x2048:q6_k"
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
    auto_grid: bool = False


@dataclass(frozen=True)
class _Entry:
    mmul: Mmul
    col_bands: int
    row_bands: int
    row_tiles: tuple[int, ...]
    col_tiles: int
    objects_per_row_band: tuple[int, ...]
    weight_objects: int
    tiles_per_object: int
    tile_rows: int
    tile_bytes: int
    tile_elems: int
    tile_stride: int
    tile_words: int
    total_words: int
    slots: int
    tail_words: int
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
    bcast_all: bool

    @property
    def row_bands_config(self) -> int:
        return self.row_bands + self.row_bands % 2

    @property
    def bcast_objects(self) -> int:
        # One config object, the even number of activation objects, then pad.
        return 1 + self.col_bands * self.row_bands_config + self.bcast_pad

    @property
    def out_objects(self) -> int:
        return self.col_bands * self.outs + self.out_pad


@dataclass(frozen=True)
class _Plan:
    entries: tuple[_Entry, ...]
    waves: tuple[tuple[int, ...], ...]
    bcast_words: int
    split_words: int
    out_words: int


def _ceil_div(value: int, divisor: int) -> int:
    return -(-value // divisor)


def _shape(text: str) -> tuple[int, int] | None:
    try:
        rows, cols = (int(part) for part in text.lower().split("x"))
    except ValueError:
        return None
    return rows, cols


def _auto_grid(rows: int, cols: int, quant: str, max_groups: int) -> tuple[int, int]:
    """Return the L x C grid with the least padded work per active group."""
    tile_rows = TILE_ROWS[quant]
    computes = CONFIG.computes_per_group
    per_group = computes * COMPUTE_COLUMNS
    best = None
    for row_groups in range(1, max_groups + 1):
        for col_groups in range(1, max_groups // row_groups + 1):
            row_unit = row_groups * tile_rows
            padded_rows = _ceil_div(rows, row_unit) * row_unit
            col_unit = col_groups * per_group
            bands = _ceil_div(cols, col_unit)
            if bands == 1:
                slice_cols = _ceil_div(cols, col_groups * computes)
                slice_tiles = _ceil_div(slice_cols, COLUMN_TILE)
                slice_tiles += (-slice_tiles) % 4
                slice_tiles = min(slice_tiles, COMPUTE_COLUMNS // COLUMN_TILE)
                padded_cols = col_groups * computes * slice_tiles * COLUMN_TILE
            else:
                padded_cols = bands * col_unit
            tiles = (padded_rows // tile_rows) * (padded_cols // COLUMN_TILE)
            groups = row_groups * col_groups
            key = (tiles / groups, tiles, bands, groups, row_groups)
            if best is None or key < best[0]:
                best = (key, row_groups, col_groups)
    assert best is not None
    return best[1], best[2]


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
        return Mmul(name, rows, cols, quant, 0, 0, auto_grid=True)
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


def parse_waves(spec: str, bcast_mode: str = "auto") -> tuple[tuple[Mmul, ...], ...]:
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
            if bcast_mode == "all" and len(wave) > 1:
                raise ValueError("--bcast all cannot run multi-op waves")
            explicit_groups = sum(
                op.row_groups * op.col_groups for op in wave if not op.auto_grid
            )
            auto_ops = [op for op in wave if op.auto_grid]
            if auto_ops and bcast_mode == "all":
                for position, op in enumerate(wave):
                    if op.auto_grid:
                        wave[position] = replace(
                            op,
                            row_groups=1,
                            col_groups=CONFIG.groups,
                            auto_grid=False,
                        )
            elif auto_ops:
                budget = (CONFIG.groups - explicit_groups) // len(auto_ops)
                if budget < 1:
                    raise ValueError(
                        f"wave {len(waves)}: explicit grids use "
                        f"{explicit_groups} groups, leaving none for "
                        f"{len(auto_ops)} automatic grids"
                    )
                for position, op in enumerate(wave):
                    if not op.auto_grid:
                        continue
                    row_groups, col_groups = _auto_grid(
                        op.rows, op.cols, op.quant, budget
                    )
                    wave[position] = replace(
                        op,
                        row_groups=row_groups,
                        col_groups=col_groups,
                        auto_grid=False,
                    )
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
    assert not mmul.auto_grid, f"{mmul.name}: unresolved automatic grid"
    bits = QUANT_BITS_PER_WEIGHT[mmul.quant]
    tile_rows = TILE_ROWS[mmul.quant]
    # The grouped kernel unrolls the row loop by four without a tail.
    assert tile_rows % 4 == 0, f"{mmul.quant} tile rows {tile_rows} not 4-aligned"
    tile_bytes = math.ceil(tile_rows * COLUMN_TILE * bits / 8)
    tile_stride = tile_bytes // TOKEN_BYTES
    tile_elems = tile_stride - tile_stride % 32
    column_unit = mmul.col_groups * config.computes_per_group * COMPUTE_COLUMNS
    col_bands = _ceil_div(mmul.cols, column_unit)

    row_unit = mmul.row_groups * tile_rows
    row_blocks = _ceil_div(mmul.rows, row_unit)
    padded_rows = row_blocks * row_unit
    rows_per_group = padded_rows // mmul.row_groups
    row_bands = _ceil_div(rows_per_group, ACTIVATION_ELEMS)
    row_tiles = tuple(
        _ceil_div(
            min(ACTIVATION_ELEMS, rows_per_group - index * ACTIVATION_ELEMS),
            tile_rows,
        )
        for index in range(row_bands)
    )
    col_tiles = COMPUTE_COLUMNS // COLUMN_TILE
    computes = config.computes_per_group
    if col_bands == 1:
        # The group's computes each take a distinct slice of the output width.
        slice_cols = _ceil_div(mmul.cols, mmul.col_groups * computes)
        col_tiles = _ceil_div(slice_cols, COLUMN_TILE)
        col_tiles = min(col_tiles, COMPUTE_COLUMNS // COLUMN_TILE)
    tile_words = tile_stride // TOKEN_BYTES
    capacity = config.compute_split_words // tile_words
    if capacity < 1:
        raise ValueError(
            f"{mmul.name}: {tile_bytes}-byte tile exceeds "
            f"{config.compute_split_bytes or config.input_split_bytes}-byte "
            "compute split buffer"
        )
    # Largest of 1, 2, 4, 8 tiles that fits. The q4_0 and q2 A/Bs found the
    # cap at 8 neutral-to-better than the odd sizes 12 and 28; the unused
    # buffer mattered less than the smaller receives.
    # TODO: let the planner pick the chunk from measured cost, including a
    # tail-aware size. A short tail is a shorter receive, not padding, so
    # avoiding it is not a goal by itself.
    tiles_per_object = max(size for size in (8, 4, 2, 1) if size <= capacity)
    objects_per_row_band = [
        # Full objects plus one tail finish each row without crossing into the
        # next row tile.
        row_tile_count
        * (
            col_tiles // tiles_per_object
            + (1 if col_tiles % tiles_per_object else 0)
        )
        for row_tile_count in row_tiles
    ]
    weight_objects = sum(objects_per_row_band)
    total_tiles = col_bands * sum(
        row_tile_count * col_tiles for row_tile_count in row_tiles
    )
    total_words = total_tiles * tile_words
    slots = _ceil_div(total_words, config.input_split_words)
    tail_words = slots * config.input_split_words - total_words
    outs = _ceil_div(COMPUTE_COLUMNS * TOKEN_BYTES, config.output_bytes)

    row_bands_config = row_bands + row_bands % 2
    if row_bands_config > MAX_ROW_BANDS:
        raise ValueError(
            f"{mmul.name}: row_bands={row_bands_config} exceeds "
            f"config capacity {MAX_ROW_BANDS}"
        )

    groups = mmul.row_groups * mmul.col_groups
    start = mmul.group_start if mmul.group_start is not None else 0
    active_groups = tuple(range(start, start + groups))
    write_groups = active_groups[mmul.row_groups - 1 :: mmul.row_groups]
    return _Entry(
        mmul=mmul,
        col_bands=col_bands,
        row_bands=row_bands,
        row_tiles=row_tiles,
        col_tiles=col_tiles,
        objects_per_row_band=tuple(objects_per_row_band),
        weight_objects=weight_objects,
        tiles_per_object=tiles_per_object,
        tile_rows=tile_rows,
        tile_bytes=tile_bytes,
        tile_elems=tile_elems,
        tile_stride=tile_stride,
        tile_words=tile_words,
        total_words=total_words,
        slots=slots,
        tail_words=tail_words,
        outs=outs,
        bcast_pad=1,
        split_pad=0,
        out_pad=(-col_bands * outs) % RING_SLOTS,
        active_groups=active_groups,
        write_groups=write_groups,
        bcast_offset=0,
        split_offset=0,
        out_offset=0,
        bcast_words=0,
        split_words=0,
        out_words=0,
        bcast_all=False,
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
    bcast_mode: str,
    waves: tuple[tuple[int, ...], ...],
) -> _Plan:
    computes = config.computes_per_group
    bcast_cursor = 0
    split_cursor = 0
    out_cursor = 0
    entries = []
    wave_lengths = {index: len(wave) for wave in waves for index in wave}
    for index, mmul in enumerate(ops):
        entry = _make_entry(mmul, config)
        if bcast_mode == "all":
            bcast_all = True
        elif bcast_mode == "group":
            bcast_all = False
        else:
            bcast_all = (
                wave_lengths.get(index, 0) == 1
                and mmul.row_groups == 1
                and mmul.col_groups == config.groups
                and (mmul.group_start or 0) == 0
            )
        bcast_streams = 1 if bcast_all else len(entry.active_groups)
        bcast_words = bcast_streams * entry.bcast_objects * config.input_bcast_words
        split_words = (
            len(entry.active_groups) * entry.slots * computes * config.input_split_words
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
                bcast_all=bcast_all,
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
    bcast_mode: str,
) -> _Plan:
    if bcast_mode not in ("auto", "group", "all"):
        raise ValueError(f"unknown broadcast mode {bcast_mode!r}")
    placed, wave_indices = _place_waves(waves, config.groups)
    if bcast_mode == "all":
        _validate_broadcast_all(placed, wave_indices, config.groups)
    return _make_plan(config, placed, bcast_mode, wave_indices)


def _tap(total_words: int, offset: int, length: int) -> TensorAccessPattern:
    return TensorAccessPattern([total_words], offset, [length], [1])


def _pattern(indices: np.ndarray, tile_id: int) -> np.ndarray:
    values = ((indices + 37 * tile_id) % 17 - 8).astype(np.float32) * 0.25
    return values.astype(BF16)


def _tile_contribution(tile_id: int, tile_rows: int, tile_elems: int) -> np.ndarray:
    rows = np.arange(tile_rows, dtype=np.int64)[:, None]
    cols = np.arange(COLUMN_TILE, dtype=np.int64)[None, :]
    indices = (rows * COLUMN_TILE + cols) % tile_elems
    return _pattern(indices, tile_id).astype(np.float32).sum(axis=0)


def _expected_bands(entry: _Entry, computes: int) -> list[list[np.ndarray]]:
    total_rows = sum(entry.row_tiles)
    bands = []
    for band in range(entry.col_bands):
        per_compute = []
        for compute in range(computes):
            accum = np.zeros(COMPUTE_COLUMNS, dtype=np.float32)
            for row in range(total_rows):
                for col_tile in range(entry.col_tiles):
                    tile_id = (
                        (band * total_rows + row) * computes + compute
                    ) * entry.col_tiles + col_tile
                    start = col_tile * COLUMN_TILE
                    accum[start : start + COLUMN_TILE] += _tile_contribution(
                        tile_id,
                        entry.tile_rows,
                        entry.tile_elems,
                    )
            per_compute.append(accum.astype(BF16))
        bands.append(per_compute)
    return bands


def _config_words(entry: _Entry, write: bool) -> list[int]:
    words = [0] * CONFIG_WORDS
    words[0] = 1 if write else 0
    words[1] = entry.col_bands
    words[2] = entry.row_bands_config
    words[3] = entry.col_tiles
    words[4] = entry.tile_rows
    words[5] = entry.tile_elems
    words[7] = entry.outs
    words[8] = entry.bcast_pad
    words[9] = entry.split_pad
    words[10] = entry.out_pad if write else 0
    words[11] = entry.tile_stride
    words[12] = entry.tail_words
    full = entry.col_tiles // entry.tiles_per_object
    tail = entry.col_tiles % entry.tiles_per_object
    words[ROW_SCHEDULE_BASE] = full
    words[ROW_SCHEDULE_BASE + 1] = entry.tiles_per_object
    words[ROW_SCHEDULE_BASE + 2] = entry.tiles_per_object * entry.tile_words
    words[ROW_SCHEDULE_BASE + 3] = tail
    words[ROW_SCHEDULE_BASE + 4] = tail * entry.tile_words
    words[ROW_SCHEDULE_BASE + 5] = full + (1 if tail else 0)
    for index, objects in enumerate(entry.objects_per_row_band):
        words[OBJECTS_BASE + index] = objects
    return words


def _fill_sources(
    plan: _Plan,
    bcast: np.ndarray,
    split: np.ndarray,
    computes: int,
    split_words: int,
) -> None:
    bcast.view(BF16)[:] = np.asarray(1.0, dtype=BF16)
    for entry in plan.entries:
        per_group = entry.bcast_objects * (CONFIG.input_bcast_bytes // 4)
        if entry.bcast_all:
            regions = [(entry.bcast_offset, True)]
        else:
            regions = [
                (entry.bcast_offset + index * per_group, g in entry.write_groups)
                for index, g in enumerate(entry.active_groups)
            ]
        for base, write in regions:
            bcast[base : base + CONFIG_WORDS] = np.asarray(
                _config_words(entry, write),
                dtype=np.int32,
            )

    for entry in plan.entries:
        total_rows = sum(entry.row_tiles)
        streams = []
        for compute in range(computes):
            stream = np.zeros(entry.slots * split_words, dtype=np.int32)
            stream_bf = stream.view(BF16)
            position = 0
            for band in range(entry.col_bands):
                for row in range(total_rows):
                    for col_tile in range(entry.col_tiles):
                        tile_id = (
                            (band * total_rows + row) * computes + compute
                        ) * entry.col_tiles + col_tile
                        stream_bf[position : position + entry.tile_elems] = _pattern(
                            np.arange(entry.tile_elems),
                            tile_id,
                        )
                        position += entry.tile_stride
            streams.append(stream)

        per_group = entry.slots * computes * split_words
        for group_index in range(len(entry.active_groups)):
            group_base = entry.split_offset + group_index * per_group
            for slot in range(entry.slots):
                for compute in range(computes):
                    chunk = streams[compute][
                        slot * split_words : (slot + 1) * split_words
                    ]
                    base = group_base + (slot * computes + compute) * split_words
                    split[base : base + len(chunk)] = chunk


def _fill_expected(
    plan: _Plan, expected: np.ndarray, computes: int, out_w: int
) -> None:
    for entry in plan.entries:
        bands = _expected_bands(entry, computes)
        per_group = entry.out_objects * computes * out_w
        region = None
        for group_index in range(len(entry.write_groups)):
            start = entry.out_offset + group_index * per_group
            region = expected[start : start + per_group].view(BF16)
            region = region.reshape(-1, COMPUTE_COLUMNS)
            for object_index in range(entry.out_objects):
                band = min(object_index // entry.outs, entry.col_bands - 1)
                for compute in range(computes):
                    region[object_index * computes + compute, :] = bands[band][compute]


def resolve_schedule(schedule: str, waves) -> str:
    """Resolve ``auto`` to split-ahead for a multi-wave train."""
    if schedule not in ("auto", "serial", "split-ahead"):
        raise ValueError(f"unknown schedule: {schedule!r}")
    if schedule == "auto":
        return "split-ahead" if len(waves) > 1 else "serial"
    return schedule


def build(
    config: DesignConfig = CONFIG,
    waves: tuple[tuple[Mmul, ...], ...] | None = None,
    bcast_mode: str = "auto",
    reps: int = 1,
    skip: str = "",
    tile_repeat: int = 1,
    schedule: str = "auto",
):
    """Return the resolved MLIR module for one simulated mmul list."""
    waves = parse_waves(DEFAULT_SPEC, bcast_mode) if waves is None else waves
    skipped = {item for item in skip.split(",") if item}
    design = Design(config)
    plan = _prepare(config, waves, bcast_mode)
    schedule = resolve_schedule(schedule, plan.waves)
    computes = config.computes_per_group
    out_w = config.output_words
    bc_w = config.input_bcast_words
    sp_w = config.input_split_words

    bcast_ty = np.ndarray[(config.input_bcast_words,), np.dtype[np.int32]]
    split_ty = np.ndarray[(config.compute_split_words,), np.dtype[np.int32]]
    accum_ty = np.ndarray[(ACCUM_ELEMS,), np.dtype[np.float32]]
    config_ty = np.ndarray[(CONFIG_WORDS,), np.dtype[np.int32]]
    out_ty = np.ndarray[(out_w,), np.dtype[np.int32]]
    bcast_host_ty = np.ndarray[(plan.bcast_words,), np.dtype[np.int32]]
    split_host_ty = np.ndarray[(plan.split_words,), np.dtype[np.int32]]
    out_host_ty = np.ndarray[(plan.out_words,), np.dtype[np.int32]]

    config_kernel = iron.ExternalFunction(
        "mmul_config",
        arg_types=[bcast_ty, config_ty],
        source_string=f"""
#include <aie_api/aie.hpp>
#include <stdint.h>
extern "C" void mmul_config(const int32_t *bcast, int32_t *config) {{
    for (int i = 0; i < {CONFIG_WORDS}; i += 16) {{
        aie::store_v(config + i, aie::load_v<16>(bcast + i));
    }}
}}
""",
    )
    zero_body = (
        "    return;"
        if "zero" in skipped
        else f"""
    for (int i = 0; i < {ACCUM_ELEMS}; i += 16) {{
        aie::store_v(accum + i, aie::zeros<float, 16>());
    }}"""
    )
    zero_kernel = iron.ExternalFunction(
        "mmul_zero",
        arg_types=[accum_ty],
        source_string=f"""
#include <aie_api/aie.hpp>
#include <stdint.h>
extern "C" void mmul_zero(float *accum) {{
{zero_body}
}}
""",
    )
    store_body = (
        "    return;"
        if "store" in skipped
        else f"""
    bfloat16 *dst = reinterpret_cast<bfloat16 *>(out);
    for (int i = 0; i < {COMPUTE_COLUMNS}; i += 16) {{
        aie::accum<accfloat, 16> value;
        value.from_vector(aie::load_v<16>(accum + i));
        aie::store_v(dst + i, value.to_vector<bfloat16>());
    }}"""
    )
    store_kernel = iron.ExternalFunction(
        "mmul_store",
        arg_types=[accum_ty, out_ty],
        source_string=f"""
#include <aie_api/aie.hpp>
#include <stdint.h>
extern "C" void mmul_store(const float *accum, int32_t *out) {{
{store_body}
}}
""",
    )
    tile_flags = [
        f"-DMMUL_TILE_COLUMNS={COLUMN_TILE}",
        f"-DMMUL_TILE_EARLY_RETURN={int('tile' in skipped)}",
        f"-I{Path(__file__).resolve().parents[2] / 'src'}",
    ]
    tile_kernel = iron.ExternalFunction(
        "mmul_tile_grouped",
        arg_types=[
            bcast_ty,
            split_ty,
            accum_ty,
            np.int32,
            np.int32,
            np.int32,
            np.int32,
            np.int32,
            np.int32,
        ],
        source_file=str(TILE_SOURCE),
        compile_flags=tile_flags,
    )

    def compute(ctx: ComputeContext, split_receive, zero, store, tile, config):
        cfg = ctx.config
        config_slot = ctx.input_bcast[0]
        config_slot.cons.acquire(1)
        config(config_slot.buf, cfg)
        config_slot.prod.release(1)

        index_ty = IndexType.get()
        i32 = IntegerType.get_signless(32)
        zero_index = arith.constant(index_ty, 0)
        one = arith.constant(index_ty, 1)
        two = arith.constant(index_ty, 2)
        zero_i32 = arith.constant(i32, 0)
        one_i32 = arith.constant(i32, 1)
        two_i32 = arith.constant(i32, 2)
        objects_base = arith.constant(index_ty, OBJECTS_BASE)

        write = cfg[0]
        col_bands = cfg[1]
        row_bands = cfg[2]
        col_tiles = cfg[3]
        tile_rows = cfg[4]
        tile_elems = cfg[5]
        out_pad = cfg[10]
        tile_stride = cfg[11]
        tail_words = cfg[12]
        full_count = cfg[ROW_SCHEDULE_BASE]
        full_live = cfg[ROW_SCHEDULE_BASE + 1]
        full_entry_words = cfg[ROW_SCHEDULE_BASE + 2]
        tail_live = cfg[ROW_SCHEDULE_BASE + 3]
        tail_entry_words = cfg[ROW_SCHEDULE_BASE + 4]
        row_entries = cfg[ROW_SCHEDULE_BASE + 5]

        def process_row_band(row_band, slot_index):
            objects = cfg[arith.addi(objects_base, row_band)]
            bcast = ctx.input_bcast[slot_index]
            bcast.cons.acquire(1)

            # Each object lies in one row: full_count full entries, then a
            # tail entry whose live/words are zero when the row divides
            # exactly. Derive the object's schedule once and reuse it.
            def parts(obj):
                row = arith.divui(obj, row_entries)
                pat = arith.subi(obj, arith.muli(row, row_entries))
                first = arith.addi(
                    arith.muli(row, col_tiles),
                    arith.muli(pat, full_live),
                )
                tail = arith.cmpi(CmpIPredicate.eq, pat, full_count)
                live = arith.select(tail, tail_live, full_live)
                words = arith.select(tail, tail_entry_words, full_entry_words)
                return first, live, words

            def run_tile(buffer, offset, count):
                for _ in range(tile_repeat):
                    tile(
                        bcast.buf,
                        buffer,
                        ctx.accum,
                        offset,
                        count,
                        tile_rows,
                        tile_elems,
                        tile_stride,
                        col_tiles,
                    )

            with if_(arith.cmpi(CmpIPredicate.sgt, objects, zero_i32)):
                _, _, words0 = parts(zero_i32)
                split_receive.start(0, words0)
                for pair in range_(objects // 2):
                    p2 = arith.muli(arith.index_cast(i32, pair), two_i32)
                    odd = arith.addi(p2, one_i32)
                    first2, live2, _ = parts(p2)
                    first1, live1, words1 = parts(odd)
                    split_receive.start(1, words1)
                    weight = split_receive.take(0)
                    run_tile(weight, first2, live2)
                    split_receive.release(0)

                    nxt = arith.addi(p2, two_i32)
                    with if_(arith.cmpi(CmpIPredicate.slt, nxt, objects)):
                        _, _, words_next = parts(nxt)
                        split_receive.start(0, words_next)
                    weight = split_receive.take(1)
                    run_tile(weight, first1, live1)
                    split_receive.release(1)

                with if_(
                    arith.cmpi(CmpIPredicate.eq, arith.remui(objects, two_i32), one_i32)
                ):
                    last = arith.subi(objects, one_i32)
                    first_last, live_last, _ = parts(last)
                    weight = split_receive.take(0)
                    run_tile(weight, first_last, live_last)
                    split_receive.release(0)
            bcast.prod.release(1)

        write_cond = arith.cmpi(CmpIPredicate.ne, write, zero_i32)
        for band in range_(col_bands):
            zero(ctx.accum)
            for row_band in range_(0, row_bands, 2):
                process_row_band(row_band, 1)
                process_row_band(arith.addi(row_band, one), 0)
            parity = arith.remui(band, two)
            even = arith.cmpi(CmpIPredicate.eq, parity, zero_index)
            with if_(write_cond):
                with if_(even) as branch:
                    output = ctx.output[0]
                    output.prod.acquire(1)
                    store(ctx.accum, output.buf)
                    output.cons.release(1)
                with else_(branch):
                    output = ctx.output[1]
                    output.prod.acquire(1)
                    store(ctx.accum, output.buf)
                    output.cons.release(1)

        with if_(arith.cmpi(CmpIPredicate.ne, tail_words, zero_i32)):
            split_receive.start(0, tail_words)
            split_receive.take(0)
            split_receive.release(0)

        # The config consumed slot 0 and each band used an even number of
        # activation slots. The stream closes with one pad object in slot 1.
        pad = ctx.input_bcast[1]
        pad.cons.acquire(1)
        pad.prod.release(1)

        out_pad_cond = arith.cmpi(CmpIPredicate.ne, out_pad, zero_i32)
        with if_(out_pad_cond):
            output = ctx.output[1]
            output.prod.acquire(1)
            store(ctx.accum, output.buf)
            output.cons.release(1)

    def control(ctx: ControlContext, bcast_src, split_src, out_dst):
        def transfer_bcast(entry, task_group):
            per_group_bcast = entry.bcast_objects * bc_w
            if entry.bcast_all:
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

        def transfer_split(entry, task_group):
            per_group_split = entry.slots * computes * sp_w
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

        def transfer_out(entry, task_group):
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

        def transfer(entry, task_group):
            transfer_bcast(entry, task_group)
            transfer_split(entry, task_group)
            transfer_out(entry, task_group)

        if schedule == "split-ahead":
            # The split stream carries weights and does not depend on the
            # previous wave's output, so keep a small ring of split groups in
            # flight and finish the oldest only after the next wave's splits
            # are queued. The broadcast carries activations, which the
            # previous drain must have written before they are read.
            splits: list[iron.TaskGroup] = []
            drains: iron.TaskGroup | None = None
            for _ in range_(reps):
                for wave in plan.waves:
                    group = iron.TaskGroup()
                    for op_index in wave:
                        transfer_split(plan.entries[op_index], group)
                    splits.append(group)
                    if len(splits) > 2:
                        splits.pop(0).finish()
                    if drains is not None:
                        drains.finish()
                    drains = iron.TaskGroup()
                    for op_index in wave:
                        entry = plan.entries[op_index]
                        transfer_bcast(entry, drains)
                        transfer_out(entry, drains)
                for group in splits:
                    group.finish()
                splits.clear()
                if drains is not None:
                    drains.finish()
                    drains = None
        else:
            for _ in range_(reps):
                for wave in plan.waves:
                    task_group = iron.TaskGroup()
                    for op_index in wave:
                        transfer(plan.entries[op_index], task_group)
                    task_group.finish()

    return design.build(
        control,
        [bcast_host_ty, split_host_ty, out_host_ty],
        compute,
        [zero_kernel, store_kernel, tile_kernel, config_kernel],
    )


@iron.jit(source_files=[str(TILE_SOURCE)])
def simulate(
    bcast: iron.In,
    split: iron.In,
    out: iron.Out,
    *,
    spec: iron.CompileTime[str] = DEFAULT_SPEC,
    bcast_mode: iron.CompileTime[str] = "auto",
    reps: iron.CompileTime[int] = 1,
    skip: iron.CompileTime[str] = "",
    tile_repeat: iron.CompileTime[int] = 1,
    schedule: iron.CompileTime[str] = "auto",
):
    waves = parse_waves(spec, bcast_mode)
    return build(
        CONFIG,
        waves,
        bcast_mode,
        reps,
        skip,
        tile_repeat,
        resolve_schedule(schedule, waves),
    )


def run(
    spec: str,
    bcast_mode: str = "auto",
    reps: int = 1,
    warmup: int = WARMUP,
    iters: int = ITERS,
    skip: str = "",
    tile_repeat: int = 1,
    schedule: str = "auto",
) -> int:
    waves = parse_waves(spec, bcast_mode)
    plan = _prepare(CONFIG, waves, bcast_mode)
    computes = CONFIG.computes_per_group

    bcast_np = np.zeros((plan.bcast_words,), dtype=np.int32)
    split_np = np.zeros((plan.split_words,), dtype=np.int32)
    _fill_sources(
        plan,
        bcast_np,
        split_np,
        computes,
        CONFIG.input_split_words,
    )
    out = iron.zeros((plan.out_words,), dtype=np.int32)
    bench = run_iters(
        simulate,
        iron.tensor(bcast_np),
        iron.tensor(split_np),
        out,
        spec=spec,
        bcast_mode=bcast_mode,
        reps=reps,
        skip=skip,
        tile_repeat=tile_repeat,
        schedule=schedule,
        warmup=warmup,
        iters=iters,
    )

    if not skip and tile_repeat == 1:
        expected = np.zeros((plan.out_words,), dtype=np.int32)
        _fill_expected(plan, expected, computes, CONFIG.output_words)
        got = out.numpy().view(BF16)
        expected_bf = expected.view(BF16)
        bad = np.argwhere(got != expected_bf)
        if bad.size:
            i = tuple(int(x) for x in bad[0])
            print(
                f"FAIL: {len(bad)} mismatching values; "
                f"first {i}: got {got[i]}, want {expected_bf[i]}",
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
    total_bands = sum(entry.col_bands for entry in plan.entries)
    all_entries = sum(1 for entry in plan.entries if entry.bcast_all)
    mode = (
        f"auto ({all_entries}/{len(plan.entries)} all)"
        if bcast_mode == "auto"
        else bcast_mode
    )
    skipped = f", early-return={skip}" if skip else ""
    repeat = f", tile-repeat={tile_repeat}" if tile_repeat != 1 else ""
    resolved = resolve_schedule(schedule, plan.waves)
    sched = f", schedule={resolved}" if resolved != "serial" else ""
    print(
        f"PASS: {len(mmuls)} mmuls x {reps} reps, {len(plan.waves)} waves, "
        f"{total_bands} col bands/rep, {mode} broadcast; "
        f"{bcast_objects} bcast + {split_objects} split + "
        f"{out_objects} output objects{skipped}{repeat}{sched}"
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
            "later waves. An omitted grid uses the L x C with the least "
            "padded work per active group."
        ),
    )
    parser.add_argument(
        "--bcast",
        choices=("auto", "group", "all"),
        default="auto",
        help=(
            "auto uses one broadcast for single-wave L=1, C=all ops; "
            "group or all force the mode"
        ),
    )
    parser.add_argument(
        "--reps",
        type=int,
        default=1,
        help="repeat the whole control program this many times per call",
    )
    parser.add_argument(
        "--early-return",
        action="append",
        choices=("tile", "zero", "store"),
        default=[],
        help="make the named kernel return immediately (timing probe)",
    )
    parser.add_argument(
        "--tile-repeat",
        type=int,
        default=1,
        metavar="N",
        help="run the tile kernel N times per receive (compute-cost probe)",
    )
    parser.add_argument("--warmup", type=int, default=WARMUP)
    parser.add_argument("--iters", type=int, default=ITERS)
    parser.add_argument(
        "--schedule",
        choices=("auto", "serial", "split-ahead"),
        default="auto",
        help=(
            "auto uses split-ahead for a multi-wave train and serial for one "
            "wave; split-ahead queues the next wave's split (weight) fills "
            "before the previous wave's output drain is awaited"
        ),
    )
    args = parser.parse_args(argv)

    if args.reps < 1:
        parser.error("--reps must be positive")
    if args.tile_repeat < 1:
        parser.error("--tile-repeat must be positive")
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if args.iters < 1:
        parser.error("--iters must be positive")

    spec = ";".join(args.op) if args.op else DEFAULT_SPEC
    bcast_mode = args.bcast
    skip = ",".join(args.early_return)
    try:
        if args.mlir is not None:
            text = str(
                build(
                    CONFIG,
                    parse_waves(spec, bcast_mode),
                    bcast_mode,
                    args.reps,
                    skip,
                    args.tile_repeat,
                    args.schedule,
                )
            )
        else:
            return run(
                spec,
                bcast_mode,
                args.reps,
                args.warmup,
                args.iters,
                skip,
                args.tile_repeat,
                args.schedule,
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
