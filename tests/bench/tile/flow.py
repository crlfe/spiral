#!/usr/bin/env python3
"""Dataflow for the 256x16 tile: weights, inputs and outputs.

This builds and runs the dataflow with a toy accumulate/reduce kernel. Each
compute tile adds one unit per atomic tile to a float32 accumulator, so a
reduction chain of `L` groups writes `L` times `row_bands`; the run checks the
chain-end outputs and that non-writers are never drained. It also checks the
resource picture: which tiles own which streams, how many DMA channels each
compute tile needs, and how much of its 64 KiB L1 the buffers consume.

The host sequence is built statically per shape so the kernel and dataflow can
be measured without host ctrlcode generation or a reconfiguration. Production
is expected to generate equivalent runtime ctrlcode; see `README.md`
§ Reconfiguration boundary and benchmark scope for the exact split.

With `--weight-stream` the weight path runs the real Q4_0 dequant and mmul on
each assembled 256x16 tile, against the band's four tokens. The host repacks
canonical Q4_0 tiles, lays them in the block-major stream and checks the band
against a NumPy reference. Those runs are kernel times, not transport ceilings.

The intended flow is:

- weights: 8192 B of L1 per compute tile. `--weight-l1-depth` sets the depth at
  the compute tiles, `--weight-l2-depth` the MemTile staging depth. One read
  shim channel per group; the group's MemTile splits the stream across its four
  indexes (compute tiles). `--weight-stream` replaces the per-tile bf16 object
  with a 2048 B block stream: a 2304 B Q4_0 tile is taken in place when it fits
  and assembled in a carry when it straddles a block, and a group with no
  columns is idled.
- inputs: 4096 B of L1 per compute tile. `--input-l1-depth` sets the depth at
  the compute tiles, `--input-l2-depth` the MemTile staging depth. One read
  shim channel per group, fanned out to the group's four compute tiles.
- config: one input-sized object per group, sent at the start of each rep. Its
  8-word header carries `row_bands`, `col_bands`, `col_tiles`, the mode, and
  for streamed weights `tile_bytes`, `blocks_per_row_band`, `full_groups` and
  `row_tail`. `flow_begin` copies the header into a per-tile config buffer,
  and the worker reads the counts and the mode at runtime.
- outputs: one float32 accumulator per compute tile (16 KiB by default, 4096
  elements), then a single bf16 transport object per band (8 KiB). The compute
  tile accumulates every row band into the accumulator, then rounds once and
  writes the whole band; the MemTile joins the group's four bands and the host
  drains them with one transfer. `--output-l1-depth` sets the transport depth,
  `--output-l2-depth` the joined MemTile depth. Only chain ends drain; see
  `--reduce-mask`.

`--row-bands` is the number of input acquires per output, and therefore the
accumulation depth. `--col-bands` is the number of output acquires per output;
the inputs are re-read for each one. `--col-tiles` is the number of atomic
16-column tiles inside one output band.

The float32 accumulator exists so the chain rounds to bf16 once per col band
instead of after every row band. It is a plain L1 buffer, not a FIFO: the
compute tile zeroes it at the start of a band, accumulates every row band into
it, then cascades or writes the whole band once. The band is the accumulator's
element count; the bf16 transport carries the same band.

The cascade payload is float32 (16 lanes per transfer), so a chain sums exactly
and only the final store to the bf16 output transport rounds.

The input fan-out cannot live on a shim tile: `aie.objectfifo.link` is rejected
there. The closest legal static form keeps one shim read channel per group and
forwards it to the group's MemTile, whose four consumers each receive the same
object.

Each compute tile also declares an east cascade edge to the tile with the same
index in the next group; the rightmost group has no right neighbor.

`--reduce-mask` is the 7-bit mask shared by the four indexes. Bit `g` means
group `g` passes its partial sum east into group `g+1`; a group whose bit is
clear is a chain end and writes. `chains = 8 - popcount(mask)`. The mask is a
compile-time input here because it decides which groups the host drains; the
kernel still reads the per-group mode from the config at runtime.

`--weight-stream` changes only the weight transport: the host re-tiles the
weights into 64-byte-padded tiles and packs `[group][band][row_band][block]
[compute][block]`, so the group fill is a linear walk. Each compute drains
2 KiB L1 blocks, carrying a tile that straddles a block into a per-compute
carry buffer. Four tokens match the mmul's M width, and `--row-tiles` (default
2) lets one input acquire cover two 256-row bands at the same 4 KiB object. A
tail acquire handles the last partial group, so the weight rows stay exact.
The stream defaults to a 2048-element band (8 KiB accumulator, 4 KiB output).
A uniform chain of `L` groups splits the rows: group `g` has chain position
`g % L` and column group `g // L`; the host streams each group's row chunk and
the cascade sums the chain. Shapes wider than one column band pack only the
live 64-column tiles in the last band, so there is no column padding. The
planner picks `L` by estimated pass time, and `--reduce-mask` overrides it.

With the tiled defaults (16 KiB accumulator, 8 KiB output, 2/2/2 L1 depths for
weights/inputs/output) each compute tile carries 16 KiB accumulator + 16 KiB
weights + 8 KiB inputs + 16 KiB transport = 56 KiB of 64 KiB, leaving 8 KiB for
the stack. It needs two input DMA channels (weights + inputs) and one output
channel.

`--rows` and `--cols` take a full matmul shape and derive `row_bands`,
`col_bands` and `col_tiles` from the band geometry and the chain length, so the
weights land at the same byte count as the real matrix. The band and the output
object stay fixed across shapes, so only the chain length is free: when
`--reduce-mask` is omitted the planner tries the four uniform chains and picks
the one with the smallest padded weight matrix, breaking ties toward the
shorter chain. The run prints the padded shape it actually covers.

The default run repeats the sequence `--reps` times per call and reports timing
over `--warmup` untimed and `--iters` timed calls. It reports the total moved
bytes per second, padding included, and separately the unpadded weight matrix
bytes per second, since the weight stream is what a real matmul spends its time
on.

usage:
  python flow.py                   # run with test data
  python flow.py --mlir            # print the design MLIR
  python flow.py --mlir out.mlir   # write it to a file
  python flow.py --compile         # compile with aiecc, without running
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from aie import iron
import aie.dialects.arith as arith
from aie.dialects._aie_enum_gen import AIETileType
from aie.helpers.taplib import TensorAccessPattern
from aie.ir import IndexType
from aie.iron.controlflow import range_, if_
from aie.iron.device import NPU2, Tile
from aie.utils.benchmark import run_iters
from ml_dtypes import bfloat16

BF16 = np.dtype[bfloat16]  # ndarray type argument; use np.dtype(bfloat16) for values

HERE = Path(__file__).resolve().parent
SRC_ROOT = HERE.parents[2] / "src"
KERNEL_BEGIN = HERE / "flow_begin.cc"
KERNEL_ZERO = HERE / "flow_zero.cc"
KERNEL_ACCUM = HERE / "flow_accum.cc"
KERNEL_REDUCE = HERE / "flow_reduce.cc"
KERNEL_WRITE = HERE / "flow_write.cc"
KERNEL_STREAM = HERE / "flow_stream.cc"

GROUPS = 8
COMPUTES_PER_GROUP = 4
# A single stream submission tops out at nine column bands on this host
# runtime: nine bands (216 awaited transfers) runs, ten (240) TDRs the NPU.
MAX_STREAM_COL_BANDS = 9

SHIM_ROW = 0
MEM_ROW = 1
CORE_ROW0 = 2
MEMTILE_BYTES = 512 * 1024  # regdb.py: data memory per MemTile

# Per-group config header, copied out of the first input object. Only the
# counts and the mode are read; the rest of the object is padding. The stream
# path carries per-band column-tile and block counts after the fixed header.
CFG_ROW_BANDS = 0
CFG_COL_BANDS = 1
CFG_COL_TILES = 2
CFG_MODE = 3
CFG_TILE_BYTES = 4
CFG_BLOCKS = 5
CFG_FULL_GROUPS = 6
CFG_ROW_TAIL = 7
CFG_TILES_BASE = 8
CFG_BLOCKS_BASE = CFG_TILES_BASE + MAX_STREAM_COL_BANDS
CONFIG_LEN = CFG_BLOCKS_BASE + MAX_STREAM_COL_BANDS
MODE_REDUCE_FROM_LEFT = 1 << 0
MODE_REDUCE_TO_RIGHT = 1 << 1
MODE_WRITE = 1 << 2

CONFIG_TY = np.ndarray[(CONFIG_LEN,), np.dtype[np.int32]]


def chain_plan(reduce_mask):
    """Split the eight groups into chains for a shared reduce-right mask.

    Bit `g` set means group `g` passes its partial sum east into group `g+1`.
    A group whose bit is clear is a chain end and writes. Returns the writer
    groups and each group's mode word.
    """
    writers = [g for g in range(GROUPS) if not (reduce_mask >> g) & 1]
    modes = []
    for g in range(GROUPS):
        mode = 0
        if g > 0 and (reduce_mask >> (g - 1)) & 1:
            mode |= MODE_REDUCE_FROM_LEFT
        if (reduce_mask >> g) & 1:
            mode |= MODE_REDUCE_TO_RIGHT
        if g in writers:
            mode |= MODE_WRITE
        modes.append(mode)
    return writers, modes


def chain_lengths(reduce_mask):
    """Return the length of each reduction chain, left to right."""
    lengths = []
    g = 0
    while g < GROUPS:
        start = g
        while g < GROUPS - 1 and (reduce_mask >> g) & 1:
            g += 1
        lengths.append(g - start + 1)
        g += 1
    return lengths


UNIFORM_CHAINS = (1, 2, 4, 8)
UNIFORM_MASKS = {1: 0x00, 2: 0x55, 4: 0x77, 8: 0x7F}


def live_row_bands(rows, tile_rows, chain, row_bands):
    """Return the row bands that hold real K rows in each chain position.

    A chain position owns `row_bands` consecutive row tiles, so the padded tail
    lands on the last positions. `rows <= 0` means "no live row information";
    every band is live, which is the old full-padding behaviour.
    """
    if rows <= 0:
        return [row_bands] * GROUPS
    live_tiles = min(-(-rows // tile_rows), chain * row_bands)
    return [
        max(0, min(row_bands, live_tiles - (g % chain) * row_bands))
        for g in range(GROUPS)
    ]


def band_cols(band_elems, tokens, chain):
    """Cols the whole array covers in one band for a uniform chain."""
    return (
        (GROUPS // chain) * COMPUTES_PER_GROUP * (band_elems // tokens)
    )


def plan_shape(rows, cols, band_elems, tokens, tile_rows=256):
    """Pick the uniform chain with the smallest padded weight matrix.

    The band and the output object stay fixed across shapes, so only the chain
    length is free. Padded rows are a multiple of `tile_rows * chain` and
    padded cols a multiple of `band_cols`; minimize their product, breaking
    ties toward the shorter chain.
    """
    best = None
    for chain in UNIFORM_CHAINS:
        rows_per_group = tile_rows * chain
        row_bands = -(-rows // rows_per_group)
        cols_per_band = band_cols(band_elems, tokens, chain)
        col_bands = -(-cols // cols_per_band)
        padded_rows = row_bands * rows_per_group
        padded_cols = col_bands * cols_per_band
        padded = padded_rows * padded_cols
        if best is None or padded < best[0]:
            best = (
                padded, chain, row_bands, col_bands,
                padded_rows, padded_cols,
            )
    _, chain, row_bands, col_bands, padded_rows, padded_cols = best
    return (
        UNIFORM_MASKS[chain], chain, row_bands, col_bands,
        padded_rows, padded_cols,
    )


def plan_stream(rows, cols, band_elems, tokens, tile_rows=256):
    """Pick the stream chain length.

    The host packs only the active columns, so the chain length changes the
    row quantum (`tile_rows * chain`) and the column-band width, not the packed
    weight bytes for a fixed row count. A wide shape packs only the live
    tiles in its last band, so there is no column padding. Estimate the pass
    as the larger of the per-compute tile work and the weight stream, then
    minimise it. Ties go to less padding and then to the longer chain.
    """
    # Rough calibration from the four shape runs: one 256x16 tile is ~2300
    # cycles and the stream runs at ~48 GB/s. Only the ordering across chain
    # lengths matters here.
    tile_cycles = 2300.0
    clock_hz = 1.8e9
    stream_bytes_per_s = 48e9
    bytes_per_weight = 0.5625
    full_col_tiles = band_elems // (tokens * 16)
    best = None
    for chain in UNIFORM_CHAINS:
        cols_per_band = band_cols(band_elems, tokens, chain)
        col_bands = -(-cols // cols_per_band)
        rows_per_group = tile_rows * chain
        row_bands = -(-rows // rows_per_group)
        padded_rows = row_bands * rows_per_group
        band_tiles = sum(
            min(
                full_col_tiles,
                -(-(cols - c * cols_per_band) // 64),
            )
            for c in range(col_bands)
            if cols - c * cols_per_band > 0
        )
        compute_cycles = row_bands * band_tiles * tile_cycles
        weight_cycles = (
            padded_rows * cols * bytes_per_weight
            / stream_bytes_per_s * clock_hz
        )
        estimate = max(compute_cycles, weight_cycles)
        key = (estimate, padded_rows * cols, -chain)
        if best is None or key < best[0]:
            best = (
                key, chain, row_bands, col_bands, padded_rows, cols_per_band,
            )
    _, chain, row_bands, col_bands, padded_rows, cols_per_band = best
    return (
        UNIFORM_MASKS[chain], chain, row_bands, col_bands,
        padded_rows, cols_per_band,
    )


def stream_band_layout(col_bands, stream_cols, band_cols_stream, group_cols,
                       full_col_tiles, chain, row_bands, live_bands,
                       tile_bytes, block_bytes, l2_words):
    """Per-band group column tiles, blocks, and stream offsets.

    The last column band may be partial, so its groups carry fewer tiles than
    earlier bands. `band_words` keeps one maximum-sized slot per group per
    band so the stream offset is a simple `c * band_words[g]`. Row bands past
    `live_bands[g]` are not packed, so a group with no live rows has no slot.
    """
    group_col_tiles = []
    group_blocks = []
    for c in range(col_bands):
        tiles = []
        blocks = []
        for g in range(GROUPS):
            start = c * band_cols_stream + (g // chain) * group_cols
            remaining = stream_cols - start
            ct = 0 if remaining <= 0 else min(
                full_col_tiles, -(-remaining // 64)
            )
            tiles.append(ct)
            blocks.append(
                (ct * tile_bytes + block_bytes - 1) // block_bytes
            )
        group_col_tiles.append(tiles)
        group_blocks.append(blocks)
    band_words = [
        live_bands[g]
        * max(group_blocks[c][g] for c in range(col_bands))
        * l2_words
        for g in range(GROUPS)
    ]
    weight_prefix = [0] * GROUPS
    for g in range(1, GROUPS):
        weight_prefix[g] = weight_prefix[g - 1] + band_words[g - 1]
    total_stream_words = sum(band_words) * col_bands
    return group_col_tiles, group_blocks, band_words, weight_prefix, (
        total_stream_words
    )


@iron.jit(
    source_files=[
        str(KERNEL_BEGIN),
        str(KERNEL_ZERO),
        str(KERNEL_ACCUM),
        str(KERNEL_REDUCE),
        str(KERNEL_WRITE),
        str(KERNEL_STREAM),
    ],
    aiecc_flags=["--reclaim-runtime-bds"],
)
def program(
    weights: iron.In,
    inputs: iron.In,
    configs: iron.In,
    outputs: iron.Out,
    *,
    weight_l1_depth: iron.CompileTime[np.int32],
    weight_l2_depth: iron.CompileTime[np.int32],
    input_l1_depth: iron.CompileTime[np.int32],
    input_l2_depth: iron.CompileTime[np.int32],
    output_l1_depth: iron.CompileTime[np.int32],
    output_l2_depth: iron.CompileTime[np.int32],
    weight_bytes: iron.CompileTime[np.int32],
    input_bytes: iron.CompileTime[np.int32],
    accum_bytes: iron.CompileTime[np.int32],
    reps: iron.CompileTime[np.int32],
    row_bands: iron.CompileTime[np.int32],
    row_tiles: iron.CompileTime[np.int32],
    tile_rows: iron.CompileTime[np.int32],
    rows: iron.CompileTime[np.int32],
    col_bands: iron.CompileTime[np.int32],
    col_tiles: iron.CompileTime[np.int32],
    reduce_mask: iron.CompileTime[np.int32],
    weight_stream: iron.CompileTime[np.int32],
    stream_tile_bytes: iron.CompileTime[np.int32],
    stream_block_bytes: iron.CompileTime[np.int32],
    stream_cols: iron.CompileTime[np.int32],
):
    """Build the dataflow."""
    weight_l1_depth = int(weight_l1_depth)
    weight_l2_depth = int(weight_l2_depth)
    input_l1_depth = int(input_l1_depth)
    input_l2_depth = int(input_l2_depth)
    output_l1_depth = int(output_l1_depth)
    output_l2_depth = int(output_l2_depth)
    weight_bytes = int(weight_bytes)
    input_bytes = int(input_bytes)
    accum_bytes = int(accum_bytes)
    reps = int(reps)
    row_bands = int(row_bands)
    row_tiles = int(row_tiles)
    tile_rows = int(tile_rows)
    rows = int(rows)
    col_bands = int(col_bands)
    col_tiles = int(col_tiles)
    reduce_mask = int(reduce_mask)
    weight_stream = bool(weight_stream)
    stream_tile_bytes = int(stream_tile_bytes)
    stream_block_bytes = int(stream_block_bytes)
    if reps < 1:
        raise ValueError(f"reps must be >= 1, got {reps}")
    if row_bands < 1:
        raise ValueError(f"row_bands must be >= 1, got {row_bands}")
    if row_tiles < 1:
        raise ValueError(f"row_tiles must be >= 1, got {row_tiles}")
    if tile_rows not in (64, 256):
        raise ValueError(f"tile_rows must be 64 or 256, got {tile_rows}")
    if not weight_stream and tile_rows != 256:
        raise ValueError("the tiled path uses 256-row weight tiles")
    if not weight_stream and row_tiles != 1:
        raise ValueError("the tiled path uses one row tile per acquire")
    if col_bands < 1:
        raise ValueError(f"col_bands must be >= 1, got {col_bands}")
    if col_tiles < 1:
        raise ValueError(f"col_tiles must be >= 1, got {col_tiles}")
    if not 0 <= reduce_mask < 1 << (GROUPS - 1):
        raise ValueError(
            f"reduce_mask must fit {GROUPS - 1} bits, got {reduce_mask}"
        )
    # Bit g clear means group g is a chain end and writes its output.
    writers, modes = chain_plan(reduce_mask)
    for name, value in (
        ("weight_l1_depth", weight_l1_depth),
        ("weight_l2_depth", weight_l2_depth),
        ("input_l1_depth", input_l1_depth),
        ("input_l2_depth", input_l2_depth),
        ("output_l1_depth", output_l1_depth),
        ("output_l2_depth", output_l2_depth),
    ):
        if value < 1:
            raise ValueError(f"{name} must be >= 1, got {value}")

    element_bytes = np.dtype(bfloat16).itemsize
    for name, size in (
        ("weight_bytes", weight_bytes),
        ("input_bytes", input_bytes),
        ("accum_bytes", accum_bytes),
    ):
        if size % element_bytes:
            raise ValueError(
                f"{name} must be a multiple of {element_bytes}, got {size}"
            )
    if weight_bytes % COMPUTES_PER_GROUP:
        raise ValueError(
            f"weight_bytes {weight_bytes} does not split across {COMPUTES_PER_GROUP}"
        )

    # The accumulator is float32 and the band is its element count; the output
    # transport carries the same band as bf16.
    if accum_bytes % 4:
        raise ValueError(f"accum_bytes {accum_bytes} is not a whole float32")
    band_elems = accum_bytes // 4
    output_elems = band_elems

    weight_elems = weight_bytes // element_bytes
    input_elems = input_bytes // element_bytes
    if band_elems % col_tiles:
        raise ValueError(
            f"band {band_elems} does not split across {col_tiles} col tiles"
        )
    slice_elems = band_elems // col_tiles
    group_output_elems = COMPUTES_PER_GROUP * output_elems

    if weight_stream:
        expected_tile_bytes = 576 if tile_rows == 64 else 2304
        if stream_tile_bytes != expected_tile_bytes:
            raise ValueError(
                f"stream_tile_bytes {stream_tile_bytes} does not match "
                f"{tile_rows}-row tiles ({expected_tile_bytes})"
            )
        if stream_tile_bytes % 64:
            raise ValueError(
                f"stream_tile_bytes {stream_tile_bytes} is not a 64-byte multiple"
            )
        if stream_block_bytes < 1024 or stream_block_bytes % 1024:
            raise ValueError(
                f"stream_block_bytes {stream_block_bytes} must be a "
                "multiple of 1024"
            )
        if stream_block_bytes > 4092:
            raise ValueError(
                "stream_block_bytes must keep block_words <= 1023"
            )
        tokens = input_elems // (row_tiles * tile_rows)
        if input_elems != row_tiles * tokens * tile_rows:
            raise ValueError(
                f"input_bytes {input_bytes} is not "
                f"{row_tiles} row tiles x {tokens} tokens x {tile_rows}"
            )
        lengths = chain_lengths(reduce_mask)
        if len(set(lengths)) != 1:
            raise ValueError(
                f"stream needs equal chains, mask {reduce_mask:#09b} "
                f"gives {lengths}"
            )
        chain = lengths[0]
        live_bands = live_row_bands(rows, tile_rows, chain, row_bands)
        band_cols_stream = band_cols(band_elems, tokens, chain)
        full_col_tiles = band_elems // (tokens * 16)
        if col_tiles != full_col_tiles:
            raise ValueError(
                f"stream col_tiles {col_tiles} must be {full_col_tiles} "
                f"for {tokens} tokens"
            )
        group_cols = full_col_tiles * COMPUTES_PER_GROUP * 16
        if stream_cols:
            col_bands_stream = -(-stream_cols // band_cols_stream)
            if col_bands_stream != col_bands:
                raise ValueError(
                    f"stream_cols {stream_cols} needs {col_bands_stream} "
                    f"col bands, got {col_bands}"
                )
        l2_words = COMPUTES_PER_GROUP * stream_block_bytes // 4
        layout_cols = stream_cols if stream_cols else col_bands * band_cols_stream
        (
            group_col_tiles, group_blocks, band_words, weight_prefix,
            total_stream_words,
        ) = stream_band_layout(
            col_bands, layout_cols, band_cols_stream, group_cols,
            full_col_tiles, chain, row_bands, live_bands,
            stream_tile_bytes, stream_block_bytes, l2_words,
        )
        weight_ty = np.ndarray[(stream_block_bytes,), np.dtype[np.uint8]]
        group_weight_ty = np.ndarray[
            (COMPUTES_PER_GROUP * stream_block_bytes,), np.dtype[np.uint8]
        ]
        carry_ty = np.ndarray[(stream_tile_bytes,), np.dtype[np.uint8]]
        state_ty = np.ndarray[(2,), np.dtype[np.int32]]
        group_weight_elems = COMPUTES_PER_GROUP * stream_block_bytes
        slice_elems = band_elems // full_col_tiles
    else:
        group_col_tiles = [col_tiles] * GROUPS
        group_blocks = [0] * GROUPS
        band_words = [0] * GROUPS
        weight_prefix = [0] * GROUPS
        full_col_tiles = col_tiles
        total_stream_words = 0
        group_weight_elems = COMPUTES_PER_GROUP * weight_elems
        weight_ty = np.ndarray[(weight_elems,), BF16]
        group_weight_ty = np.ndarray[(group_weight_elems,), BF16]
        carry_ty = None
        state_ty = None
        live_bands = [row_bands] * GROUPS

    input_ty = np.ndarray[(input_elems,), BF16]
    accum_ty = np.ndarray[(band_elems,), np.dtype[np.float32]]
    output_ty = np.ndarray[(output_elems,), BF16]
    group_output_ty = np.ndarray[(group_output_elems,), BF16]

    shims = [
        Tile(col=g, row=SHIM_ROW, tile_type=AIETileType.ShimNOCTile)
        for g in range(GROUPS)
    ]
    mems = [
        Tile(col=g, row=MEM_ROW, tile_type=AIETileType.MemTile) for g in range(GROUPS)
    ]
    comps = [
        [
            Tile(col=g, row=CORE_ROW0 + i, tile_type=AIETileType.CoreTile)
            for i in range(COMPUTES_PER_GROUP)
        ]
        for g in range(GROUPS)
    ]

    # Weights
    weight_item_bytes = (
        stream_block_bytes if weight_stream else weight_elems
    )
    weight_l2 = [
        iron.ObjectFifo(group_weight_ty, name=f"w{g}", depth=weight_l2_depth)
        for g in range(GROUPS)
    ]
    weight_l1 = [
        weight_l2[g]
        .cons(depth=weight_l2_depth)
        .split(
            offsets=[
                i * weight_item_bytes for i in range(COMPUTES_PER_GROUP)
            ],
            tile=mems[g],
            obj_types=[weight_ty] * COMPUTES_PER_GROUP,
            depths=[weight_l1_depth] * COMPUTES_PER_GROUP,
            names=[f"w{g}_{i}" for i in range(COMPUTES_PER_GROUP)],
        )
        for g in range(GROUPS)
    ]

    # Inputs
    input_l2 = [
        iron.ObjectFifo(input_ty, name=f"x{g}", depth=input_l2_depth)
        for g in range(GROUPS)
    ]
    input_l1 = [
        input_l2[g]
        .cons(depth=input_l2_depth)
        .forward(
            tile=mems[g],
            obj_type=input_ty,
            depth=input_l1_depth,
            name=f"x{g}_l2",
        )
        for g in range(GROUPS)
    ]

    # Outputs. Each compute tile produces a whole band object; the group's
    # MemTile joins them index-major, and the host drains one object per band.
    output_l2 = [
        iron.ObjectFifo(
            group_output_ty, name=f"y{g}", depth=output_l2_depth
        )
        for g in range(GROUPS)
    ]
    output_l1 = [
        output_l2[g].prod().join(
            offsets=[
                i * output_elems for i in range(COMPUTES_PER_GROUP)
            ],
            tile=mems[g],
            obj_types=[output_ty] * COMPUTES_PER_GROUP,
            depths=[output_l1_depth] * COMPUTES_PER_GROUP,
            names=[f"y{g}_{i}" for i in range(COMPUTES_PER_GROUP)],
        )
        for g in range(GROUPS)
    ]

    begin = iron.ExternalFunction(
        "flow_begin",
        arg_types=[input_ty, CONFIG_TY],
        source_file=str(KERNEL_BEGIN),
        compile_flags=[f"-DFLOW_CONFIG_LEN={CONFIG_LEN}"],
    )
    zero = iron.ExternalFunction(
        "flow_zero",
        arg_types=[accum_ty],
        source_file=str(KERNEL_ZERO),
        compile_flags=[f"-DFLOW_BAND_ELEMS={band_elems}"],
    )
    if weight_stream:
        accum_kernel = None
        stream_kernel = iron.ExternalFunction(
            "flow_stream",
            arg_types=[
                weight_ty, carry_ty, state_ty, input_ty, accum_ty,
                np.int32, np.int32, np.int32,
            ],
            source_file=str(KERNEL_STREAM),
            compile_flags=[
                f"-I{SRC_ROOT}",
                f"-DFLOW_TILE_BYTES={stream_tile_bytes}",
                f"-DFLOW_BLOCK_BYTES={stream_block_bytes}",
                f"-DFLOW_SLICE_ELEMS={slice_elems}",
                f"-DFLOW_TOKENS={tokens}",
                f"-DFLOW_TILE_ROWS={tile_rows}",
                f"-DFLOW_ROW_ELEMS={tokens * tile_rows}",
            ],
        )
    else:
        stream_kernel = None
        accum_kernel = iron.ExternalFunction(
            "flow_accum",
            arg_types=[weight_ty, input_ty, accum_ty, np.int32, CONFIG_TY],
            source_file=str(KERNEL_ACCUM),
            compile_flags=[
                f"-DFLOW_SLICE_ELEMS={slice_elems}",
            ],
        )
    reduce = iron.ExternalFunction(
        "flow_reduce",
        arg_types=[accum_ty, CONFIG_TY],
        source_file=str(KERNEL_REDUCE),
        compile_flags=[
            f"-DFLOW_BAND_ELEMS={band_elems}",
            f"-DFLOW_CFG_MODE={CFG_MODE}",
        ],
    )
    write = iron.ExternalFunction(
        "flow_write",
        arg_types=[accum_ty, output_ty, CONFIG_TY],
        source_file=str(KERNEL_WRITE),
        compile_flags=[
            f"-DFLOW_BAND_ELEMS={band_elems}",
        ],
    )

    config_buffers = [
        [
            iron.Buffer(CONFIG_TY, name=f"cfg_{g}_{i}")
            for i in range(COMPUTES_PER_GROUP)
        ]
        for g in range(GROUPS)
    ]
    accum_buffers = [
        [
            iron.Buffer(accum_ty, name=f"acc_{g}_{i}")
            for i in range(COMPUTES_PER_GROUP)
        ]
        for g in range(GROUPS)
    ]
    if weight_stream:
        carry_buffers = [
            [
                iron.Buffer(carry_ty, name=f"carry_{g}_{i}")
                for i in range(COMPUTES_PER_GROUP)
            ]
            for g in range(GROUPS)
        ]
        state_buffers = [
            [
                iron.Buffer(state_ty, name=f"state_{g}_{i}")
                for i in range(COMPUTES_PER_GROUP)
            ]
            for g in range(GROUPS)
        ]
    else:
        carry_buffers = None
        state_buffers = None

    def compute_tiled(
        weight_cons, input_cons, output_prod, config_buf, accum_buf,
        begin, zero, accum, reduce, write,
    ):
        for _ in range_(reps):
            config_in = input_cons.acquire(1)
            begin(config_in, config_buf)
            input_cons.release(1)
            n_col_bands = config_buf[CFG_COL_BANDS]
            n_row_bands = config_buf[CFG_ROW_BANDS]
            n_col_tiles = config_buf[CFG_COL_TILES]
            mode = config_buf[CFG_MODE]
            for _ in range_(n_col_bands):
                zero(accum_buf)
                for _ in range_(n_row_bands):
                    input = input_cons.acquire(1)
                    for col_tile in range_(n_col_tiles):
                        weight = weight_cons.acquire(1)
                        accum(
                            weight, input, accum_buf, col_tile,
                            config_buf,
                        )
                        weight_cons.release(1)
                    input_cons.release(1)
                # One f32 cascade pass for the whole band: read the west
                # partial sum, then forward the total east or write it.
                reduce(accum_buf, config_buf)
                with if_((mode & MODE_WRITE) != 0):
                    output = output_prod.acquire(1)
                    write(accum_buf, output, config_buf)
                    output_prod.release(1)

    def make_compute_stream(group_index):
        def compute_stream(
            weight_cons, input_cons, output_prod, config_buf, accum_buf,
            carry_buf, state_buf, begin, zero, stream, reduce, write,
        ):
            index_ty = IndexType.get()
            tiles_base = arith.constant(index_ty, CFG_TILES_BASE)
            blocks_base = arith.constant(index_ty, CFG_BLOCKS_BASE)
            for _ in range_(reps):
                config_in = input_cons.acquire(1)
                begin(config_in, config_buf)
                input_cons.release(1)
                n_col_bands = config_buf[CFG_COL_BANDS]
                n_full = config_buf[CFG_FULL_GROUPS]
                row_tail = config_buf[CFG_ROW_TAIL]
                mode = config_buf[CFG_MODE]
                for band in range_(n_col_bands):
                    n_col_tiles = config_buf[
                        arith.addi(tiles_base, band)
                    ]
                    n_blocks = config_buf[
                        arith.addi(blocks_base, band)
                    ]
                    zero(accum_buf)
                    for _ in range_(n_full):
                        input = input_cons.acquire(1)
                        for row_tile in range_(row_tiles):
                            for block_index in range_(n_blocks):
                                weight = weight_cons.acquire(1)
                                stream(
                                    weight, carry_buf, state_buf, input,
                                    accum_buf, block_index, row_tile,
                                    n_col_tiles,
                                )
                                weight_cons.release(1)
                        input_cons.release(1)
                    with if_(row_tail != 0):
                        input = input_cons.acquire(1)
                        for row_tile in range_(row_tail):
                            for block_index in range_(n_blocks):
                                weight = weight_cons.acquire(1)
                                stream(
                                    weight, carry_buf, state_buf, input,
                                    accum_buf, block_index, row_tile,
                                    n_col_tiles,
                                )
                                weight_cons.release(1)
                        input_cons.release(1)
                    reduce(accum_buf, config_buf)
                    with if_((mode & MODE_WRITE) != 0):
                        output = output_prod.acquire(1)
                        write(accum_buf, output, config_buf)
                        output_prod.release(1)

        return compute_stream

    workers = []
    for g in range(GROUPS):
        for i in range(COMPUTES_PER_GROUP):
            if weight_stream:
                fn_args = [
                    weight_l1[g][i].cons(depth=weight_l1_depth),
                    input_l1[g].cons(depth=input_l1_depth),
                    output_l1[g][i].prod(),
                    config_buffers[g][i],
                    accum_buffers[g][i],
                    carry_buffers[g][i],
                    state_buffers[g][i],
                    begin,
                    zero,
                    stream_kernel,
                    reduce,
                    write,
                ]
                compute = make_compute_stream(g)
            else:
                fn_args = [
                    weight_l1[g][i].cons(depth=weight_l1_depth),
                    input_l1[g].cons(depth=input_l1_depth),
                    output_l1[g][i].prod(),
                    config_buffers[g][i],
                    accum_buffers[g][i],
                    begin,
                    zero,
                    accum_kernel,
                    reduce,
                    write,
                ]
                compute = compute_tiled
            workers.append(
                iron.Worker(compute, fn_args, tile=comps[g][i])
            )

    # East cascade to the same index in the next group.
    for g in range(GROUPS - 1):
        for i in range(COMPUTES_PER_GROUP):
            iron.CascadeFlow(
                workers[g * COMPUTES_PER_GROUP + i],
                workers[(g + 1) * COMPUTES_PER_GROUP + i],
            )

    if weight_stream:
        block_words = stream_block_bytes // 4
        l2_words = COMPUTES_PER_GROUP * block_words
        stream_weight_taps = [
            [
                (
                    TensorAccessPattern(
                        [total_stream_words],
                        weight_prefix[g] * col_bands + c * band_words[g],
                        [
                            live_bands[g] * group_blocks[c][g],
                            COMPUTES_PER_GROUP,
                            block_words,
                        ],
                        [l2_words, block_words, 1],
                    )
                    if group_blocks[c][g] and live_bands[g]
                    else None
                )
                for g in range(GROUPS)
            ]
            for c in range(col_bands)
        ]
        weight_taps = stream_weight_taps
    else:
        weight_taps = [
            [
                TensorAccessPattern(
                    [GROUPS * col_bands * row_bands * col_tiles
                     * group_weight_elems],
                    (c * GROUPS + g) * row_bands * col_tiles
                    * group_weight_elems,
                    [row_bands * col_tiles, group_weight_elems],
                    [group_weight_elems, 1],
                )
                for g in range(GROUPS)
            ]
            for c in range(col_bands)
        ]
    n_input_objects = [
        -(-live_bands[g] // row_tiles) for g in range(GROUPS)
    ]
    input_prefix = [0] * GROUPS
    for g in range(1, GROUPS):
        input_prefix[g] = input_prefix[g - 1] + n_input_objects[g - 1]
    total_input_objects = sum(n_input_objects)
    input_taps = [
        TensorAccessPattern(
            [total_input_objects * input_elems],
            input_prefix[g] * input_elems,
            [n_input_objects[g], input_elems],
            [input_elems, 1],
        )
        if n_input_objects[g]
        else None
        for g in range(GROUPS)
    ]
    config_taps = [
        TensorAccessPattern(
            [GROUPS * input_elems],
            g * input_elems,
            [input_elems],
            [1],
        )
        for g in range(GROUPS)
    ]
    output_taps = [
        [
            TensorAccessPattern(
                [GROUPS * col_bands * group_output_elems],
                (c * GROUPS + g) * group_output_elems,
                [COMPUTES_PER_GROUP, output_elems],
                [output_elems, 1],
            )
            for g in range(GROUPS)
        ]
        for c in range(col_bands)
    ]

    def sequence(
        weight_src,
        input_src,
        config_src,
        output_dst,
        weight_prods,
        input_prods,
        output_cons,
    ):
        for _ in range_(reps):
            tg = iron.TaskGroup()
            for g in range(GROUPS):
                input_prods[g].fill(
                    config_src, tap=config_taps[g], group=tg
                )
            for c in range(col_bands):
                for g in range(GROUPS):
                    if not n_input_objects[g]:
                        continue
                    input_prods[g].fill(
                        input_src, tap=input_taps[g], group=tg,
                        wait=True,
                    )
                for g in range(GROUPS):
                    if (
                        weight_stream
                        and (
                            group_blocks[c][g] == 0
                            or live_bands[g] == 0
                        )
                    ):
                        continue
                    weight_prods[g].fill(
                        weight_src, tap=weight_taps[c][g], group=tg,
                        wait=True,
                    )
                for g in writers:
                    output_cons[g].drain(
                        output_dst, tap=output_taps[c][g], group=tg,
                        wait=True,
                    )
            tg.finish()

    if weight_stream:
        weight_words_ty = np.ndarray[
            (total_stream_words,), np.dtype[np.uint32]
        ]
    else:
        weight_words_ty = np.ndarray[
            (
                GROUPS * col_bands * row_bands * col_tiles
                * group_weight_elems,
            ),
            BF16,
        ]

    runtime = iron.Runtime(
        sequence,
        [
            weight_words_ty,
            np.ndarray[(total_input_objects * input_elems,), BF16],
            np.ndarray[(GROUPS * input_elems,), BF16],
            np.ndarray[(GROUPS * col_bands * group_output_elems,), BF16],
            [weight_l2[g].prod(tile=shims[g]) for g in range(GROUPS)],
            [input_l2[g].prod(tile=shims[g]) for g in range(GROUPS)],
            [output_l2[g].cons(tile=shims[g]) for g in range(GROUPS)],
        ],
    )
    return iron.Program(NPU2(), runtime, workers).resolve_program()


def build_stream_case(row_bands, row_tiles, col_bands, band_elems, tokens,
                      tile_rows, rows, chain, live_bands, group_cols,
                      group_col_tiles, group_blocks, weight_prefix, l2_words,
                      block_words, tile_bytes, block_bytes,
                      total_stream_words, cols=None, col_start=0, seed=1):
    """Pack real Q4_0 weights, the mmul input order and the reference.

    Returns the stream words, the per-group input objects and the f32 band
    reference. A group's chain position owns a row chunk; its column group is
    `group // chain`. The host repacks the canonical 256x16 transport tiles,
    then takes 256-row tiles whole or extracts one 64-row record pair. One
    input object holds `row_tiles` row bands of one group's chunk. Multi-band
    shapes pack only the live tiles in each band and take `cols` as the actual
    width; `live_bands` also drops the padded row tail.
    """
    if tokens % 4:
        raise ValueError("the mmul consumes four tokens at a time")
    token_groups = tokens // 4
    row_elems = tokens * tile_rows
    input_elems = row_tiles * row_elems
    n_input_objects = [
        -(-live_bands[g] // row_tiles) for g in range(GROUPS)
    ]
    input_prefix = [0] * GROUPS
    for g in range(1, GROUPS):
        input_prefix[g] = input_prefix[g - 1] + n_input_objects[g - 1]
    total_input_objects = sum(n_input_objects)
    quants_tests = SRC_ROOT / "quants" / "tests"
    if str(quants_tests) not in sys.path:
        sys.path.insert(0, str(quants_tests))
    import common as qcommon

    fmt = qcommon.load_format("q4_0")
    eff_rows = chain * row_bands * tile_rows
    live_rows = eff_rows if rows <= 0 else min(rows, eff_rows)
    live_row_tiles = -(-live_rows // tile_rows)
    packed_rows = live_row_tiles * tile_rows
    if cols is None:
        repack_cols = max(
            (
                (g // chain) * group_cols + t * 64
                for g, t in enumerate(group_col_tiles)
                if t
            ),
            default=0,
        )
    else:
        repack_cols = cols
    if repack_cols == 0:
        raise ValueError("no active groups for the real stream probe")
    if repack_cols % 64:
        raise ValueError("the stream column count must be a 64 multiple")
    host_rows = eff_rows
    if tile_rows == 64:
        host_rows = -(-eff_rows // 256) * 256
    rng = np.random.default_rng(seed)
    if col_start:
        full_raw = fmt.make_raw(host_rows, col_start + repack_cols, rng)
        per_col = (host_rows // fmt.BLOCK_ROWS) * fmt.BLOCK_BYTES
        raw = full_raw[
            col_start * per_col : (col_start + repack_cols) * per_col
        ].copy()
    else:
        raw = fmt.make_raw(host_rows, repack_cols, rng)
    stride = (host_rows // fmt.BLOCK_ROWS) * fmt.BLOCK_BYTES
    packed = qcommon.repack_host(
        "q4_0", raw, host_rows, repack_cols, stride
    )
    ordered = fmt.reference_weights(raw, host_rows, repack_cols)
    values = (
        np.asarray(ordered, dtype=np.float32)
        .reshape(repack_cols // fmt.TILE_COLS, host_rows, fmt.TILE_COLS)
        .transpose(1, 0, 2)
        .reshape(host_rows, repack_cols)
    )[:packed_rows]

    cols_pairs = repack_cols // 16
    if tile_rows == 256:
        tiles = packed.reshape(-1, tile_bytes)[:live_row_tiles * cols_pairs]
    else:
        transport = packed.reshape(-1, 2304)
        record_bytes = tile_bytes // 2
        tiles = np.empty(
            (live_row_tiles * cols_pairs, tile_bytes), dtype=np.uint8
        )
        for rt in range(live_row_tiles):
            transport_row = rt // 4
            local_row = rt % 4
            for cp in range(cols_pairs):
                tile = transport[transport_row * cols_pairs + cp]
                off0 = local_row * 288
                off1 = (4 + local_row) * 288
                tiles[rt * cols_pairs + cp, :288] = tile[off0 : off0 + 288]
                tiles[rt * cols_pairs + cp, 288:] = tile[off1 : off1 + 288]
    stream = np.zeros(total_stream_words * 4, dtype=np.uint8)
    band_cols_stream = (GROUPS // chain) * group_cols
    band_words = [
        live_bands[g]
        * max(group_blocks[c][g] for c in range(col_bands))
        * l2_words
        for g in range(GROUPS)
    ]
    for c in range(col_bands):
        for g in range(GROUPS):
            ct_count = group_col_tiles[c][g]
            if not ct_count:
                continue
            chain_pos = g % chain
            col_group = g // chain
            for r in range(live_bands[g]):
                for comp in range(COMPUTES_PER_GROUP):
                    buf = np.zeros(
                        group_blocks[c][g] * block_bytes, dtype=np.uint8
                    )
                    for ct in range(ct_count):
                        gcol = (
                            c * band_cols_stream
                            + col_group * group_cols
                            + ct * 64 + comp * 16
                        )
                        rows_tile = chain_pos * row_bands + r
                        index = rows_tile * cols_pairs + gcol // 16
                        buf[ct * tile_bytes : (ct + 1) * tile_bytes] = (
                            tiles[index]
                        )
                    for b in range(group_blocks[c][g]):
                        obj = r * group_blocks[c][g] + b
                        word = (
                            weight_prefix[g] * col_bands
                            + c * band_words[g]
                            + obj * l2_words
                            + comp * block_words
                        )
                        stream[
                            word * 4 : (word + block_words) * 4
                        ] = buf[b * block_bytes : (b + 1) * block_bytes]
    weight_np = stream.view(np.uint32)

    inputs_rows = np.zeros((tokens, packed_rows), dtype=np.float32)
    inputs_rows[:, :live_rows] = np.random.default_rng(seed + 1000).integers(
        -4, 5, (tokens, live_rows), dtype=np.int32
    ).astype(np.float32)
    inputs_np = np.zeros(
        total_input_objects * input_elems, dtype=bfloat16
    )
    for g in range(GROUPS):
        row_start = (g % chain) * row_bands
        for io in range(n_input_objects[g]):
            obj = np.zeros(input_elems, dtype=np.float32)
            for rt in range(row_tiles):
                local_band = io * row_tiles + rt
                if local_band >= live_bands[g]:
                    continue
                band = row_start + local_band
                band_rows = inputs_rows[
                    :, band * tile_rows : (band + 1) * tile_rows
                ]
                for tg in range(token_groups):
                    for row_tile in range(tile_rows // 8):
                        base = (
                            rt * row_elems
                            + tg * (tile_rows * 4)
                            + row_tile * 32
                        )
                        obj[base : base + 32] = band_rows[
                            tg * 4 : (tg + 1) * 4,
                            row_tile * 8 : (row_tile + 1) * 8,
                        ].reshape(-1)
            base = (input_prefix[g] + io) * input_elems
            inputs_np[base : base + input_elems] = obj.astype(bfloat16)

    slice_elems = tokens * 16
    output_elems = band_elems
    group_output_elems = COMPUTES_PER_GROUP * output_elems
    expected = np.zeros(
        GROUPS * col_bands * group_output_elems, dtype=np.float32
    )
    for c in range(col_bands):
        for g in range(GROUPS):
            ct_count = group_col_tiles[c][g]
            if not ct_count:
                continue
            col_group = g // chain
            for comp in range(COMPUTES_PER_GROUP):
                base = (
                    (c * GROUPS + g) * group_output_elems
                    + comp * output_elems
                )
                for ct in range(ct_count):
                    for tg in range(token_groups):
                        for ch in range(2):
                            for t in range(4):
                                token = tg * 4 + t
                                for j in range(8):
                                    gcol = (
                                        c * band_cols_stream
                                        + col_group * group_cols
                                        + ct * 64 + comp * 16
                                        + ch * 8 + j
                                    )
                                    sub = tg * 64 + ch * 32 + t * 8 + j
                                    expected[
                                        base + ct * slice_elems + sub
                                    ] = np.dot(
                                        inputs_rows[token],
                                        values[:, gcol],
                                    )
    return weight_np, inputs_np, expected


def report(
    weight_l1_depth,
    weight_l2_depth,
    input_l1_depth,
    input_l2_depth,
    output_l1_depth,
    output_l2_depth,
    weight_bytes,
    input_bytes,
    accum_bytes,
    reps,
    row_bands,
    row_tiles,
    tile_rows,
    rows,
    col_bands,
    col_tiles,
    reduce_mask,
    weight_stream,
    stream_tile_bytes,
    stream_block_bytes,
    stream_cols,
):
    """Print the static budget this design assumes."""
    device = NPU2()
    writers, _ = chain_plan(reduce_mask)
    chains = len(chain_lengths(reduce_mask))
    band_elems = accum_bytes // 4
    output_bytes = band_elems * 2
    if weight_stream:
        blocks_per_row_band = (
            col_tiles * stream_tile_bytes + stream_block_bytes - 1
        ) // stream_block_bytes
        weight_l1_bytes = weight_l1_depth * stream_block_bytes
        carry_bytes = stream_tile_bytes
        state_bytes = 2 * 4
        group_weight_bytes = (
            COMPUTES_PER_GROUP * stream_block_bytes
        )
    else:
        blocks_per_row_band = 1
        weight_l1_bytes = weight_l1_depth * weight_bytes
        carry_bytes = 0
        state_bytes = 0
        group_weight_bytes = COMPUTES_PER_GROUP * weight_bytes
    group_output_bytes = COMPUTES_PER_GROUP * output_bytes
    l1 = (
        weight_l1_bytes
        + input_l1_depth * input_bytes
        + output_l1_depth * output_bytes
        + accum_bytes
        + carry_bytes
        + state_bytes
        + CONFIG_LEN * 4
    )
    # MemTile memory estimate; DMA buffer descriptors are a separate budget.
    l2 = (
        weight_l2_depth * group_weight_bytes
        + input_l2_depth * input_bytes
        + output_l2_depth * group_output_bytes
    )
    dma_in = 2  # one weight stream and one input stream per compute tile
    dma_out = 1  # the joined group output stream
    print(
        f"reps per call      : {reps}",
        file=sys.stderr,
    )
    print(
        f"row/col bands      : {row_bands}/{col_bands}; col tiles {col_tiles}",
        file=sys.stderr,
    )
    if weight_stream:
        tokens = (input_bytes // 2) // (row_tiles * tile_rows)
        group_cols = band_elems * COMPUTES_PER_GROUP // tokens
        chain = chain_lengths(reduce_mask)[0]
        live = live_row_bands(rows, tile_rows, chain, row_bands)
        n_objects = sum(-(-b // row_tiles) for b in live)
        print(
            f"weight stream      : {stream_tile_bytes} B tiles, "
            f"{stream_block_bytes} B blocks, "
            f"{blocks_per_row_band} blocks/row band",
            file=sys.stderr,
        )
        print(
            f"tokens/row tiles   : {tokens}/{row_tiles}; "
            f"{n_objects} input objects; "
            f"live row bands {sum(live)} of {GROUPS * row_bands}; "
            f"{group_cols} cols per group",
            file=sys.stderr,
        )
        if stream_cols:
            chain = chain_lengths(reduce_mask)[0]
            active_cols_groups = -(-stream_cols // group_cols)
            print(
                f"stream cols        : {stream_cols}; chain {chain}; "
                f"{active_cols_groups} active column groups "
                f"({min(GROUPS, active_cols_groups * chain)} groups)",
                file=sys.stderr,
            )
    print(
        f"band               : {band_elems} elems f32 ({accum_bytes} B); "
        f"output {output_bytes} B",
        file=sys.stderr,
    )
    print(
        f"reduce mask        : {reduce_mask:#09b}; chains {chains}; "
        f"writers {writers}",
        file=sys.stderr,
    )
    print(
        f"L1 per compute tile: {l1} B of {device.core_memory_bytes} B",
        file=sys.stderr,
    )
    print(
        f"L2 per MemTile (est): {l2} B of {MEMTILE_BYTES} B",
        file=sys.stderr,
    )
    print(
        f"core DMA in        : {dma_in} of {device.core_dma_channels_in} "
        "(weights + inputs)",
        file=sys.stderr,
    )
    print(
        f"core DMA out       : {dma_out} of {device.core_dma_channels_out} "
        "(outputs)",
        file=sys.stderr,
    )
    if l1 > device.core_memory_bytes:
        raise SystemExit(f"L1 overflow: {l1} B > {device.core_memory_bytes} B")
    if l2 > MEMTILE_BYTES:
        raise SystemExit(f"L2 overflow: {l2} B > {MEMTILE_BYTES} B")
    if dma_in > device.core_dma_channels_in:
        raise SystemExit(f"DMA overflow: {dma_in} > {device.core_dma_channels_in} in")
    if dma_out > device.core_dma_channels_out:
        raise SystemExit(
            f"DMA overflow: {dma_out} > {device.core_dma_channels_out} out"
        )


def main(argv=None):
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
        "--compile",
        action="store_true",
        help="compile with aiecc instead of running",
    )
    parser.add_argument(
        "--weight-l1-depth", type=int, default=2,
        help="compute-tile weight depth (default: 2)",
    )
    parser.add_argument(
        "--weight-l2-depth", type=int, default=2,
        help="MemTile weight staging depth (default: 2)",
    )
    parser.add_argument(
        "--input-l1-depth", type=int, default=2,
        help="compute-tile input depth (default: 2)",
    )
    parser.add_argument(
        "--input-l2-depth", type=int, default=2,
        help="MemTile input staging depth (default: 2)",
    )
    parser.add_argument(
        "--output-l1-depth", type=int, default=2,
        help="compute-tile output depth (default: 2)",
    )
    parser.add_argument(
        "--output-l2-depth", type=int, default=1,
        help="joined MemTile output depth; raised to one band if smaller "
        "(default: 1)",
    )
    parser.add_argument("--weight-bytes", type=int, default=8192)
    parser.add_argument("--input-bytes", type=int, default=4096)
    parser.add_argument(
        "--accum-bytes", type=int, default=None,
        help="float32 accumulator bytes per compute tile "
        "(default: 8192 with --weight-stream, else 16384)",
    )
    parser.add_argument(
        "--weight-stream", action="store_true",
        help="stream packed weight tiles through 2 KiB blocks instead of "
        "filling whole bf16 tiles",
    )
    parser.add_argument(
        "--tile-rows", type=int, default=256,
        help="weight tile rows: 256 (four records) or 64 (one record)",
    )
    parser.add_argument(
        "--stream-tile-bytes", type=int, default=None,
        help="packed weight tile bytes (default: 2304 for 256 rows, "
        "576 for 64 rows)",
    )
    parser.add_argument(
        "--stream-block-bytes", type=int, default=2048,
        help="L1 stream block bytes (default: 2048)",
    )
    parser.add_argument(
        "--no-row-tail", action="store_true",
        help="pack the padded row tail instead of only live row bands",
    )
    parser.add_argument(
        "--reps", type=int, default=64,
        help="sequence repeats per call (default: 64)",
    )
    parser.add_argument(
        "--row-bands", type=int, default=1,
        help="input bands accumulated per output (default: 1)",
    )
    parser.add_argument(
        "--row-tiles", type=int, default=None,
        help="row bands per input acquire (default: 2 for 256-row stream "
        "tiles, 8 for 64-row stream tiles, else 1)",
    )
    parser.add_argument(
        "--col-bands", type=int, default=1,
        help="output bands per output (default: 1)",
    )
    parser.add_argument(
        "--col-tiles", type=int, default=1,
        help="col tiles per output band (default: 1)",
    )
    parser.add_argument(
        "--rows", type=int, default=None,
        help="full matmul rows; with --cols, derive row/col bands and "
        "col tiles from the band and the chain length",
    )
    parser.add_argument(
        "--cols", type=int, default=None,
        help="full matmul cols; see --rows",
    )
    parser.add_argument(
        "--col-start", type=int, default=0,
        help="global column offset for a chunked stream run (default: 0)",
    )
    parser.add_argument(
        "--reduce-mask", type=lambda s: int(s, 0), default=None,
        help="7-bit shared reduce-right mask, bit g passes group g east; with "
        "--rows/--cols the planner picks the uniform mask that minimizes "
        "weight padding; otherwise default 0",
    )
    parser.add_argument(
        "--warmup", type=int, default=5,
        help="untimed calls before measuring (default: 5)",
    )
    parser.add_argument(
        "--iters", type=int, default=20,
        help="timed calls (default: 20)",
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="bypass the aiecc build cache"
    )
    args = parser.parse_args(argv)
    if args.col_start < 0 or args.col_start % 64:
        parser.error("--col-start must be a non-negative 64 multiple")

    element_bytes = np.dtype(bfloat16).itemsize
    accum_bytes = args.accum_bytes
    if accum_bytes is None:
        accum_bytes = 8192 if args.weight_stream else 16384
    band_elems = accum_bytes // 4
    tile_rows = args.tile_rows
    if tile_rows not in (64, 256):
        parser.error("--tile-rows must be 64 or 256")
    if not args.weight_stream and tile_rows != 256:
        parser.error("--tile-rows 64 is only available with --weight-stream")
    live_rows_arg = 0 if args.no_row_tail else (args.rows or 0)
    if args.stream_tile_bytes is None:
        args.stream_tile_bytes = 576 if tile_rows == 64 else 2304
    row_tiles = args.row_tiles
    if row_tiles is None:
        if args.weight_stream:
            row_tiles = 8 if tile_rows == 64 else 2
        else:
            row_tiles = 1
    if row_tiles < 1:
        parser.error("--row-tiles must be >= 1")
    tokens = args.input_bytes // (row_tiles * tile_rows * element_bytes)
    if args.input_bytes != row_tiles * tokens * tile_rows * element_bytes:
        parser.error(
            "--input-bytes must be row_tiles * tokens * "
            f"{tile_rows} * 2 bytes"
        )
    if args.weight_stream and tokens != 4:
        parser.error(
            "--weight-stream uses four tokens; set "
            f"--input-bytes = {tile_rows * 4 * 2} * row_tiles"
        )
    if band_elems % (tokens * 16):
        parser.error(
            "--accum-bytes must hold whole 16-col tiles of the token rows"
        )
    band_col_tiles = band_elems // (tokens * 16)

    row_bands, col_bands = args.row_bands, args.col_bands
    col_tiles = args.col_tiles
    reduce_mask = args.reduce_mask
    effective = None
    stream_cols = 0
    if args.rows is not None or args.cols is not None:
        if args.rows is None or args.cols is None:
            parser.error("--rows and --cols must be given together")
        if args.weight_stream:
            if reduce_mask is None:
                (
                    reduce_mask, chain, row_bands, col_bands,
                    padded_rows, cols_per_band,
                ) = plan_stream(
                    args.rows, args.cols, band_elems, tokens, tile_rows
                )
            else:
                lengths = chain_lengths(reduce_mask)
                if len(set(lengths)) != 1:
                    parser.error(
                        "stream needs equal chains; mask "
                        f"{reduce_mask:#09b} gives {lengths}"
                    )
                chain = lengths[0]
                rows_per_group = tile_rows * chain
                row_bands = -(-args.rows // rows_per_group)
                cols_per_band = band_cols(band_elems, tokens, chain)
                col_bands = -(-args.cols // cols_per_band)
                padded_rows = row_bands * rows_per_group
            col_tiles = band_col_tiles
            stream_cols = args.cols
            effective = (
                args.rows,
                args.cols,
                padded_rows,
                args.cols,
                chain,
            )
        else:
            if reduce_mask is None:
                (
                    reduce_mask, chain, row_bands, col_bands,
                    padded_rows, padded_cols,
                ) = plan_shape(
                    args.rows, args.cols, band_elems, tokens, tile_rows
                )
            else:
                lengths = chain_lengths(reduce_mask)
                if len(set(lengths)) != 1:
                    parser.error(
                        "--rows/--cols need equal chain lengths; mask "
                        f"{reduce_mask:#09b} gives {lengths}"
                    )
                chain = lengths[0]
                rows_per_group = 256 * chain
                row_bands = -(-args.rows // rows_per_group)
                cols_per_band = band_cols(band_elems, tokens, chain)
                col_bands = -(-args.cols // cols_per_band)
                padded_rows = row_bands * rows_per_group
                padded_cols = col_bands * cols_per_band
            col_tiles = band_col_tiles
            effective = (
                args.rows,
                args.cols,
                padded_rows,
                padded_cols,
                chain,
            )
    elif reduce_mask is None:
        reduce_mask = 0

    if args.weight_stream and col_bands > MAX_STREAM_COL_BANDS:
        parser.error(
            f"stream needs {col_bands} column bands; the tested host limit "
            f"is {MAX_STREAM_COL_BANDS}. Run the matrix as separate "
            "--cols/--col-start chunks."
        )

    config = {
        "weight_l1_depth": args.weight_l1_depth,
        "weight_l2_depth": args.weight_l2_depth,
        "input_l1_depth": args.input_l1_depth,
        "input_l2_depth": args.input_l2_depth,
        "output_l1_depth": args.output_l1_depth,
        "output_l2_depth": args.output_l2_depth,
        "weight_bytes": args.weight_bytes,
        "input_bytes": args.input_bytes,
        "accum_bytes": accum_bytes,
        "reps": args.reps,
        "row_bands": row_bands,
        "row_tiles": row_tiles,
        "tile_rows": tile_rows,
        "rows": live_rows_arg,
        "col_bands": col_bands,
        "col_tiles": col_tiles,
        "reduce_mask": reduce_mask,
        "weight_stream": 1 if args.weight_stream else 0,
        "stream_tile_bytes": args.stream_tile_bytes,
        "stream_block_bytes": args.stream_block_bytes,
        "stream_cols": stream_cols,
    }

    report(**config)
    if args.mlir is not None:
        text = program.as_mlir(None, None, None, None, **config)
        if args.mlir == "-":
            sys.stdout.write(text)
        else:
            with open(args.mlir, "w") as out:
                out.write(text)
            print(f"wrote {args.mlir}")
        return 0

    if args.compile:
        design = program.specialize(**config, use_cache=not args.no_cache)
        xclbin, insts = design.compile()
        print(f"xclbin: {xclbin}")
        print(f"insts : {insts}")
        return 0

    weight_elems = args.weight_bytes // element_bytes
    input_elems = args.input_bytes // element_bytes
    output_elems = band_elems
    group_weight_elems = COMPUTES_PER_GROUP * weight_elems
    group_output_elems = COMPUTES_PER_GROUP * output_elems
    writers, modes = chain_plan(reduce_mask)

    group_col_tiles_main = [col_tiles] * GROUPS
    group_blocks = [0] * GROUPS
    group_cols = band_elems * COMPUTES_PER_GROUP // tokens
    if args.weight_stream:
        lengths = chain_lengths(reduce_mask)
        if len(set(lengths)) != 1:
            raise SystemExit(
                f"stream needs equal chains; mask {reduce_mask:#09b} "
                f"gives {lengths}"
            )
        chain = lengths[0]
        live_bands = live_row_bands(
            live_rows_arg, tile_rows, chain, row_bands
        )
        tile_bytes = args.stream_tile_bytes
        block_bytes = args.stream_block_bytes
        block_words = block_bytes // 4
        l2_words = COMPUTES_PER_GROUP * block_words
        band_cols_stream = band_cols(band_elems, tokens, chain)
        layout_cols = (
            stream_cols if stream_cols else col_bands * band_cols_stream
        )
        case_cols = layout_cols
        (
            group_col_tiles_main, group_blocks, band_words, weight_prefix,
            total_stream_words,
        ) = stream_band_layout(
            col_bands, layout_cols, band_cols_stream, group_cols,
            col_tiles, chain, row_bands, live_bands, tile_bytes, block_bytes,
            l2_words,
        )
        actual_stream_words = sum(
            live_bands[g] * group_blocks[c][g] * l2_words
            for c in range(col_bands)
            for g in range(GROUPS)
        )
        total_stream_bytes = actual_stream_words * 4
        weight_np, inputs_np, stream_expected = build_stream_case(
            row_bands,
            row_tiles,
            col_bands,
            band_elems,
            tokens,
            tile_rows,
            live_rows_arg,
            chain,
            live_bands,
            group_cols,
            group_col_tiles_main,
            group_blocks,
            weight_prefix,
            l2_words,
            block_words,
            tile_bytes,
            block_bytes,
            total_stream_words,
            cols=case_cols,
            col_start=args.col_start,
            seed=1,
        )
        weights = iron.tensor(weight_np, dtype=np.uint32)
    else:
        stream_expected = None
        weights = iron.rand(
            (
                GROUPS * col_bands * row_bands * col_tiles
                * group_weight_elems,
            ),
            dtype=bfloat16,
        )
    if args.weight_stream:
        inputs = iron.tensor(inputs_np, dtype=bfloat16)
    else:
        inputs = iron.rand(
            (GROUPS * row_bands * input_elems,), dtype=bfloat16
        )
    config_np = np.zeros(GROUPS * input_elems, dtype=bfloat16)
    config_words = config_np.view(np.int32)
    words_per_group = input_elems // 2
    for g in range(GROUPS):
        base = g * words_per_group
        config_words[base + CFG_ROW_BANDS] = row_bands
        config_words[base + CFG_COL_BANDS] = col_bands
        config_words[base + CFG_MODE] = modes[g]
        if args.weight_stream:
            tiles_max = max(
                group_col_tiles_main[c][g] for c in range(col_bands)
            )
            blocks_max = max(group_blocks[c][g] for c in range(col_bands))
            config_words[base + CFG_COL_TILES] = tiles_max
            config_words[base + CFG_BLOCKS] = blocks_max
            config_words[base + CFG_TILE_BYTES] = args.stream_tile_bytes
            config_words[base + CFG_FULL_GROUPS] = (
                live_bands[g] // row_tiles
            )
            config_words[base + CFG_ROW_TAIL] = live_bands[g] % row_tiles
            for c in range(col_bands):
                config_words[base + CFG_TILES_BASE + c] = (
                    group_col_tiles_main[c][g]
                )
                config_words[base + CFG_BLOCKS_BASE + c] = group_blocks[c][g]
        else:
            config_words[base + CFG_COL_TILES] = group_col_tiles_main[g]
    configs = iron.tensor(config_np, dtype=bfloat16)
    outputs = iron.zeros(
        (GROUPS * col_bands * group_output_elems,), dtype=bfloat16
    )
    if args.weight_stream:
        weight_bytes = args.reps * total_stream_bytes
        if effective is not None:
            useful_weight_bytes = args.reps * (
                args.rows * args.cols
            ) * args.stream_tile_bytes // (tile_rows * 16)
        else:
            useful_weight_bytes = weight_bytes
    else:
        weight_bytes = args.reps * element_bytes * (
            GROUPS * col_bands * row_bands * col_tiles * group_weight_elems
        )
        useful_weight_bytes = weight_bytes
        if effective is not None:
            useful_weight_bytes = args.reps * element_bytes * (
                effective[0] * effective[1]
            )
    if args.weight_stream:
        total_input_objects = sum(
            -(-b // row_tiles) for b in live_bands
        )
    else:
        total_input_objects = GROUPS * (-(-row_bands // row_tiles))
    input_bytes_total = args.reps * element_bytes * (
        col_bands * total_input_objects * input_elems
        + GROUPS * input_elems
    )
    output_bytes_total = args.reps * element_bytes * (
        col_bands * len(writers) * group_output_elems
    )
    total_bytes = weight_bytes + input_bytes_total + output_bytes_total

    bench = run_iters(
        program,
        weights,
        inputs,
        configs,
        outputs,
        warmup=args.warmup,
        iters=args.iters,
        **config,
    )
    stats = bench.npu or bench.dispatch or bench.e2e
    source = "npu" if bench.npu else "dispatch" if bench.dispatch else "e2e"
    if effective is not None:
        rows, cols, eff_rows, eff_cols, chain = effective
        print(
            f"shape: rows {rows} cols {cols}; chain {chain}; "
            f"effective rows {eff_rows} cols {eff_cols}"
        )
    print(
        f"ran: weights {weights.shape}, inputs {inputs.shape}, "
        f"outputs {outputs.shape}; reps {args.reps}; "
        f"row/col bands {row_bands}/{col_bands}; "
        f"col tiles {col_tiles}; reduce mask {reduce_mask:#09b}; "
        f"band {band_elems} elems"
    )
    print(
        f"{source}: avg {stats.avg_us:.1f} us "
        f"(min {stats.min_us:.1f}, max {stats.max_us:.1f})"
    )
    print(
        f"bytes/call: weights {weight_bytes / 1e6:.2f} MB moved "
        f"({useful_weight_bytes / 1e6:.2f} MB useful), "
        f"inputs {input_bytes_total / 1e6:.2f} MB, "
        f"outputs {output_bytes_total / 1e6:.2f} MB, "
        f"total {total_bytes / 1e6:.2f} MB"
    )
    print(
        f"total bandwidth : avg {total_bytes / (stats.avg_us * 1e3):.1f} GB/s "
        f"(min {total_bytes / (stats.max_us * 1e3):.1f}, "
        f"max {total_bytes / (stats.min_us * 1e3):.1f}); all moved bytes"
    )
    print(
        f"weight bandwidth: avg "
        f"{useful_weight_bytes / (stats.avg_us * 1e3):.1f} GB/s "
        f"(min {useful_weight_bytes / (stats.max_us * 1e3):.1f}, "
        f"max {useful_weight_bytes / (stats.min_us * 1e3):.1f}); "
        f"unpadded matrix"
    )

    # Each tile adds one unit per row band; a chain of L writes L * row_bands.
    lengths = chain_lengths(reduce_mask)
    expected = {}
    start = 0
    for length in lengths:
        expected[start + length - 1] = length * row_bands
        start += length

    out = np.asarray(outputs.numpy())
    mismatches = []
    if args.weight_stream:
        scale = float(np.abs(stream_expected).max())
        atol = 1e-6 * scale
        worst = 0.0
        for c in range(col_bands):
            for g in range(GROUPS):
                base = (c * GROUPS + g) * group_output_elems
                block = out[base : base + group_output_elems]
                if g not in writers:
                    if block.any():
                        mismatches.append(
                            f"band {c} group {g}: drained while not a writer"
                        )
                    continue
                if group_col_tiles_main[c][g] == 0:
                    if block.any():
                        mismatches.append(
                            f"band {c} group {g}: idle group not zero"
                        )
                    continue
                want = stream_expected[
                    base : base + group_output_elems
                ]
                got = block.astype(np.float32)
                diff = np.abs(got - want)
                worst = max(worst, float(diff.max()))
                bad = ~np.isclose(got, want, rtol=0.01, atol=atol)
                if bad.any():
                    idx = int(np.argmax(bad))
                    mismatches.append(
                        f"band {c} group {g} index {idx // output_elems} "
                        f"elem {idx % output_elems}: {got[idx]:.6g} != "
                        f"{want[idx]:.6g}"
                    )
        if mismatches:
            print(f"verify: {len(mismatches)} mismatch(es)")
            for line in mismatches[:8]:
                print(f"  {line}")
            return 1
        print(
            f"verify: ok; max abs error {worst:.4g} "
            f"({100.0 * worst / max(scale, 1e-30):.3f}% of peak)"
        )
        return 0

    # Toy kernel: each tiled call adds one per row band.
    slice_elems = band_elems // col_tiles
    for c in range(col_bands):
        for g in range(GROUPS):
            base = (c * GROUPS + g) * group_output_elems
            block = out[base : base + group_output_elems]
            if g in writers:
                for i in range(COMPUTES_PER_GROUP):
                    off = i * output_elems
                    want = expected[g]
                    if block[off] != want:
                        mismatches.append(
                            f"band {c} group {g} index {i}: "
                            f"{block[off]} != {want}"
                        )
                    elif block[off + output_elems - 1] != want:
                        mismatches.append(
                            f"band {c} group {g} index {i} tail: "
                            f"{block[off + output_elems - 1]} != {want}"
                        )
            elif block.any():
                mismatches.append(f"band {c} group {g}: drained while not a writer")
    if mismatches:
        print(f"verify: {len(mismatches)} mismatch(es)")
        for line in mismatches[:8]:
            print(f"  {line}")
        return 1
    print(
        f"verify: ok; writers {writers} wrote "
        f"{ {g: expected[g] for g in writers} }"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
