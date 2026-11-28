#!/usr/bin/env python3
"""Dataflow for the 256x16 tile: weights, inputs and outputs.

This builds and runs the dataflow with a toy accumulate/reduce kernel. Each
compute tile adds one unit per atomic tile to a float32 accumulator, so a
reduction chain of `L` groups writes `L` times `row_bands`; the run checks the
chain-end outputs and that non-writers are never drained. It also checks the
resource picture: which tiles own which streams, how many DMA channels each
compute tile needs, and how much of its 64 KiB L1 the buffers consume.

The intended flow is:

- weights: 8192 B of L1 per compute tile. `--weight-l1-depth` sets the depth at
  the compute tiles, `--weight-l2-depth` the MemTile staging depth. One read
  shim channel per group; the group's MemTile splits the stream across its four
  indexes (compute tiles).
- inputs: 4096 B of L1 per compute tile. `--input-l1-depth` sets the depth at
  the compute tiles, `--input-l2-depth` the MemTile staging depth. One read
  shim channel per group, fanned out to the group's four compute tiles.
- config: one input-sized object per group, sent at the start of each rep. Its
  4-word header carries `row_bands`, `col_bands`, `col_tiles` and the mode.
  `flow_begin` copies the header into a per-tile config buffer, and the worker
  reads the counts and the mode at runtime.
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

With the defaults (16 KiB accumulator, 8 KiB output, 2/2/2 L1 depths for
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
from aie.dialects._aie_enum_gen import AIETileType
from aie.helpers.taplib import TensorAccessPattern
from aie.iron.controlflow import range_, if_
from aie.iron.device import NPU2, Tile
from aie.utils.benchmark import run_iters
from ml_dtypes import bfloat16

BF16 = np.dtype[bfloat16]  # ndarray type argument; use np.dtype(bfloat16) for values

HERE = Path(__file__).resolve().parent
KERNEL_BEGIN = HERE / "flow_begin.cc"
KERNEL_ZERO = HERE / "flow_zero.cc"
KERNEL_ACCUM = HERE / "flow_accum.cc"
KERNEL_REDUCE = HERE / "flow_reduce.cc"
KERNEL_WRITE = HERE / "flow_write.cc"

GROUPS = 8
COMPUTES_PER_GROUP = 4

SHIM_ROW = 0
MEM_ROW = 1
CORE_ROW0 = 2
MEMTILE_BYTES = 512 * 1024  # regdb.py: data memory per MemTile

# Per-group config header, copied out of the first input object. Only the
# counts and the mode are read; the rest of the object is padding.
CONFIG_LEN = 4
CFG_ROW_BANDS = 0
CFG_COL_BANDS = 1
CFG_COL_TILES = 2
CFG_MODE = 3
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


def band_cols(band_elems, tokens, chain):
    """Cols the whole array covers in one band for a uniform chain."""
    return (
        (GROUPS // chain) * COMPUTES_PER_GROUP * (band_elems // tokens)
    )


def plan_shape(rows, cols, band_elems, tokens):
    """Pick the uniform chain with the smallest padded weight matrix.

    The band and the output object stay fixed across shapes, so only the chain
    length is free. Padded rows are a multiple of `256 * chain` and padded cols
    a multiple of `band_cols`; minimize their product, breaking ties toward the
    shorter chain.
    """
    best = None
    for chain in UNIFORM_CHAINS:
        rows_per_group = 256 * chain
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


@iron.jit(
    source_files=[
        str(KERNEL_BEGIN),
        str(KERNEL_ZERO),
        str(KERNEL_ACCUM),
        str(KERNEL_REDUCE),
        str(KERNEL_WRITE),
    ]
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
    col_bands: iron.CompileTime[np.int32],
    col_tiles: iron.CompileTime[np.int32],
    reduce_mask: iron.CompileTime[np.int32],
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
    col_bands = int(col_bands)
    col_tiles = int(col_tiles)
    reduce_mask = int(reduce_mask)
    if reps < 1:
        raise ValueError(f"reps must be >= 1, got {reps}")
    if row_bands < 1:
        raise ValueError(f"row_bands must be >= 1, got {row_bands}")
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
    group_weight_elems = COMPUTES_PER_GROUP * weight_elems
    group_output_elems = COMPUTES_PER_GROUP * output_elems

    weight_ty = np.ndarray[(weight_elems,), BF16]
    group_weight_ty = np.ndarray[(group_weight_elems,), BF16]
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
    weight_l2 = [
        iron.ObjectFifo(group_weight_ty, name=f"w{g}", depth=weight_l2_depth)
        for g in range(GROUPS)
    ]
    weight_l1 = [
        weight_l2[g]
        .cons(depth=weight_l2_depth)
        .split(
            offsets=[i * weight_elems for i in range(COMPUTES_PER_GROUP)],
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

    def compute(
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

    workers = []
    for g in range(GROUPS):
        for i in range(COMPUTES_PER_GROUP):
            workers.append(
                iron.Worker(
                    compute,
                    [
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
                    ],
                    tile=comps[g][i],
                )
            )

    # East cascade to the same index in the next group.
    for g in range(GROUPS - 1):
        for i in range(COMPUTES_PER_GROUP):
            iron.CascadeFlow(
                workers[g * COMPUTES_PER_GROUP + i],
                workers[(g + 1) * COMPUTES_PER_GROUP + i],
            )

    weight_taps = [
        [
            TensorAccessPattern(
                [GROUPS * col_bands * row_bands * col_tiles * group_weight_elems],
                (c * GROUPS + g) * row_bands * col_tiles * group_weight_elems,
                [row_bands * col_tiles, group_weight_elems],
                [group_weight_elems, 1],
            )
            for g in range(GROUPS)
        ]
        for c in range(col_bands)
    ]
    input_taps = [
        TensorAccessPattern(
            [GROUPS * row_bands * input_elems],
            g * row_bands * input_elems,
            [row_bands, input_elems],
            [input_elems, 1],
        )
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
                    input_prods[g].fill(
                        input_src, tap=input_taps[g], group=tg,
                        wait=True,
                    )
                for g in range(GROUPS):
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

    runtime = iron.Runtime(
        sequence,
        [
            np.ndarray[
                (
                    GROUPS * col_bands * row_bands * col_tiles
                    * group_weight_elems,
                ),
                BF16,
            ],
            np.ndarray[(GROUPS * row_bands * input_elems,), BF16],
            np.ndarray[(GROUPS * input_elems,), BF16],
            np.ndarray[(GROUPS * col_bands * group_output_elems,), BF16],
            [weight_l2[g].prod(tile=shims[g]) for g in range(GROUPS)],
            [input_l2[g].prod(tile=shims[g]) for g in range(GROUPS)],
            [output_l2[g].cons(tile=shims[g]) for g in range(GROUPS)],
        ],
    )
    return iron.Program(NPU2(), runtime, workers).resolve_program()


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
    col_bands,
    col_tiles,
    reduce_mask,
):
    """Print the static budget this design assumes."""
    device = NPU2()
    writers, _ = chain_plan(reduce_mask)
    chains = len(chain_lengths(reduce_mask))
    band_elems = accum_bytes // 4
    output_bytes = band_elems * 2
    group_weight_bytes = COMPUTES_PER_GROUP * weight_bytes
    group_output_bytes = COMPUTES_PER_GROUP * output_bytes
    l1 = (
        weight_l1_depth * weight_bytes
        + input_l1_depth * input_bytes
        + output_l1_depth * output_bytes
        + accum_bytes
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
        "--accum-bytes", type=int, default=16384,
        help="float32 accumulator bytes per compute tile (default: 16384)",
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

    element_bytes = np.dtype(bfloat16).itemsize
    band_elems = args.accum_bytes // 4
    tokens = args.input_bytes // (256 * element_bytes)
    if args.input_bytes != tokens * 256 * element_bytes:
        parser.error("--input-bytes must be tokens * 256 * row elements")
    if band_elems % (tokens * 16):
        parser.error(
            "--accum-bytes must hold whole 16-col tiles of the token rows"
        )
    band_col_tiles = band_elems // (tokens * 16)

    row_bands, col_bands = args.row_bands, args.col_bands
    col_tiles = args.col_tiles
    reduce_mask = args.reduce_mask
    effective = None
    if args.rows is not None or args.cols is not None:
        if args.rows is None or args.cols is None:
            parser.error("--rows and --cols must be given together")
        if reduce_mask is None:
            (
                reduce_mask, chain, row_bands, col_bands,
                padded_rows, padded_cols,
            ) = plan_shape(args.rows, args.cols, band_elems, tokens)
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

    config = {
        "weight_l1_depth": args.weight_l1_depth,
        "weight_l2_depth": args.weight_l2_depth,
        "input_l1_depth": args.input_l1_depth,
        "input_l2_depth": args.input_l2_depth,
        "output_l1_depth": args.output_l1_depth,
        "output_l2_depth": args.output_l2_depth,
        "weight_bytes": args.weight_bytes,
        "input_bytes": args.input_bytes,
        "accum_bytes": args.accum_bytes,
        "reps": args.reps,
        "row_bands": row_bands,
        "col_bands": col_bands,
        "col_tiles": col_tiles,
        "reduce_mask": reduce_mask,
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

    weights = iron.rand(
        (
            GROUPS * col_bands * row_bands * col_tiles
            * group_weight_elems,
        ),
        dtype=bfloat16,
    )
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
        config_words[base + CFG_COL_TILES] = col_tiles
        config_words[base + CFG_MODE] = modes[g]
    configs = iron.tensor(config_np, dtype=bfloat16)
    outputs = iron.zeros(
        (GROUPS * col_bands * group_output_elems,), dtype=bfloat16
    )
    weight_bytes = args.reps * element_bytes * (
        GROUPS * col_bands * row_bands * col_tiles * group_weight_elems
    )
    input_bytes_total = args.reps * element_bytes * (
        col_bands * GROUPS * row_bands * input_elems
        + GROUPS * input_elems
    )
    output_bytes_total = args.reps * element_bytes * (
        col_bands * len(writers) * group_output_elems
    )
    total_bytes = weight_bytes + input_bytes_total + output_bytes_total
    # The weight bandwidth counts the matrix, not its padding to the tile grid.
    useful_weight_bytes = weight_bytes
    if effective is not None:
        useful_weight_bytes = args.reps * element_bytes * (
            effective[0] * effective[1]
        )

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
    for c in range(col_bands):
        for g in range(GROUPS):
            base = (c * GROUPS + g) * group_output_elems
            block = out[base : base + group_output_elems]
            if g in writers:
                want = expected[g]
                for i in range(COMPUTES_PER_GROUP):
                    off = i * output_elems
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
