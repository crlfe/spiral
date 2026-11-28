#!/usr/bin/env python3
"""Dataflow for the 256x16 tile: weights, inputs and outputs.

This builds and runs the dataflow with a no-op kernel. It checks the resource
picture: which tiles own which streams, how many DMA channels each compute tile
needs, and how much of its 64 KiB L1 the buffers consume.

The intended flow is:

- weights: 8192 B of L1 per compute tile. `--weight-l1-depth` sets the depth at
  the compute tiles, `--weight-l2-depth` the MemTile staging depth. One read
  shim channel per group; the group's MemTile splits the stream across its four
  indexes (compute tiles).
- inputs: 4096 B of L1 per compute tile. `--input-l1-depth` sets the depth at
  the compute tiles, `--input-l2-depth` the MemTile staging depth. One read
  shim channel per group, fanned out to the group's four compute tiles.
- config: one input-sized object per group, sent at the start of each rep. Its
  16-word header carries `row_bands`, `col_bands`, `col_tiles` and the mode.
  `flow_begin` copies the header into a per-tile config buffer, and the worker
  reads the counts at runtime. The host sequence stays static.
- outputs: 32768 B of L1 per compute tile. `--output-l1-depth` sets the depth
  at the compute tiles, `--output-l2-depth` the joined MemTile object. Each
  group's four output streams join at its MemTile and drain to main memory.

`--row-bands` is the number of input acquires per output, and therefore the
accumulation depth. `--col-bands` is the number of output acquires per output;
the inputs are re-read for each one. `--col-tiles` is the number of atomic
16-column tiles inside one output band.

The input fan-out cannot live on a shim tile: `aie.objectfifo.link` is rejected
there. The closest legal static form keeps one shim read channel per group and
forwards it to the group's MemTile, whose four consumers each receive the same
object.

Each compute tile also declares an east cascade edge to the tile with the same
index in the next group; the rightmost group has no right neighbor.

With the default sizes and depths (2/2 for weights, 2/2 for inputs, 1/1 for
outputs), each compute tile carries 56 KiB of L1 (16 KiB weights + 8 KiB inputs
+ 32 KiB output) out of 64 KiB. It needs two input DMA channels (weights +
inputs) and one output channel. The MemTile holds 200 KiB per group at the
default output depth; each extra L2 output object adds 128 KiB.

The default run repeats the sequence `--reps` times per call and reports timing
over `--warmup` untimed and `--iters` timed calls, with the effective bandwidth
of the weights, inputs and outputs moved per call.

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
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile
from aie.utils.benchmark import run_iters
from ml_dtypes import bfloat16

BF16 = np.dtype[bfloat16]  # ndarray type argument; use np.dtype(bfloat16) for values

HERE = Path(__file__).resolve().parent
KERNEL_BEGIN = HERE / "flow_begin.cc"
KERNEL = HERE / "flow_kernel.cc"

GROUPS = 8
COMPUTES_PER_GROUP = 4

SHIM_ROW = 0
MEM_ROW = 1
CORE_ROW0 = 2
MEMTILE_BYTES = 512 * 1024  # regdb.py: data memory per MemTile

# Per-group config header, copied out of the first input object.
CONFIG_LEN = 16
CFG_MAGIC = 0
CFG_ROW_BANDS = 1
CFG_COL_BANDS = 2
CFG_COL_TILES = 3
CFG_MODE = 4
CFG_CHAIN_ID = 5
CFG_CHAIN_POS = 6
CFG_ROWS_OFF = 7
CFG_ROWS_LEN = 8
CFG_COLS_OFF = 9
CFG_COLS_LEN = 10
CFG_OUTPUT_OFF = 11
CONFIG_MAGIC = 0x464C4F57  # "FLOW"
MODE_REDUCE_FROM_LEFT = 1 << 0
MODE_REDUCE_TO_RIGHT = 1 << 1
MODE_WRITE = 1 << 2

CONFIG_TY = np.ndarray[(CONFIG_LEN,), np.dtype[np.int32]]

@iron.jit(source_files=[str(KERNEL_BEGIN), str(KERNEL)])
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
    output_bytes: iron.CompileTime[np.int32],
    reps: iron.CompileTime[np.int32],
    row_bands: iron.CompileTime[np.int32],
    col_bands: iron.CompileTime[np.int32],
    col_tiles: iron.CompileTime[np.int32],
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
    output_bytes = int(output_bytes)
    reps = int(reps)
    row_bands = int(row_bands)
    col_bands = int(col_bands)
    col_tiles = int(col_tiles)
    if reps < 1:
        raise ValueError(f"reps must be >= 1, got {reps}")
    if row_bands < 1:
        raise ValueError(f"row_bands must be >= 1, got {row_bands}")
    if col_bands < 1:
        raise ValueError(f"col_bands must be >= 1, got {col_bands}")
    if col_tiles < 1:
        raise ValueError(f"col_tiles must be >= 1, got {col_tiles}")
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
        ("output_bytes", output_bytes),
    ):
        if size % element_bytes:
            raise ValueError(
                f"{name} must be a multiple of {element_bytes}, got {size}"
            )
    if weight_bytes % COMPUTES_PER_GROUP:
        raise ValueError(
            f"weight_bytes {weight_bytes} does not split across {COMPUTES_PER_GROUP}"
        )

    weight_elems = weight_bytes // element_bytes
    input_elems = input_bytes // element_bytes
    output_elems = output_bytes // element_bytes
    if output_elems % col_tiles:
        raise ValueError(
            f"output_elems {output_elems} does not split across {col_tiles}"
        )
    output_slice_elems = output_elems // col_tiles
    group_weight_elems = COMPUTES_PER_GROUP * weight_elems
    group_output_elems = COMPUTES_PER_GROUP * output_elems

    weight_ty = np.ndarray[(weight_elems,), BF16]
    group_weight_ty = np.ndarray[(group_weight_elems,), BF16]
    input_ty = np.ndarray[(input_elems,), BF16]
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

    # Outputs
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
    kernel = iron.ExternalFunction(
        "flow_kernel",
        arg_types=[weight_ty, input_ty, output_ty, np.int32, CONFIG_TY],
        source_file=str(KERNEL),
        compile_flags=[
            f"-DFLOW_OUTPUT_SLICE_ELEMS={output_slice_elems}",
            f"-DFLOW_CONFIG_LEN={CONFIG_LEN}",
        ],
    )

    config_buffers = [
        [
            iron.Buffer(CONFIG_TY, name=f"cfg_{g}_{i}")
            for i in range(COMPUTES_PER_GROUP)
        ]
        for g in range(GROUPS)
    ]

    def compute(weight_cons, input_cons, output_prod, config_buf, begin, kern):
        for _ in range_(reps):
            config_in = input_cons.acquire(1)
            begin(config_in, config_buf)
            input_cons.release(1)
            n_col_bands = config_buf[CFG_COL_BANDS]
            n_row_bands = config_buf[CFG_ROW_BANDS]
            n_col_tiles = config_buf[CFG_COL_TILES]
            for _ in range_(n_col_bands):
                output = output_prod.acquire(1)
                for _ in range_(n_row_bands):
                    activation = input_cons.acquire(1)
                    for col_tile in range_(n_col_tiles):
                        weight = weight_cons.acquire(1)
                        kern(
                            weight, activation, output, col_tile,
                            config_buf,
                        )
                        weight_cons.release(1)
                    input_cons.release(1)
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
                        begin,
                        kernel,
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
                for g in range(GROUPS):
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
    output_bytes,
    reps,
    row_bands,
    col_bands,
    col_tiles,
):
    """Print the static budget this design assumes."""
    device = NPU2()
    group_weight_bytes = COMPUTES_PER_GROUP * weight_bytes
    group_output_bytes = COMPUTES_PER_GROUP * output_bytes
    l1 = (
        weight_l1_depth * weight_bytes
        + input_l1_depth * input_bytes
        + output_l1_depth * output_bytes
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
        "--output-l1-depth", type=int, default=1,
        help="compute-tile output depth (default: 1)",
    )
    parser.add_argument(
        "--output-l2-depth", type=int, default=1,
        help="joined MemTile output depth (default: 1)",
    )
    parser.add_argument("--weight-bytes", type=int, default=8192)
    parser.add_argument("--input-bytes", type=int, default=4096)
    parser.add_argument("--output-bytes", type=int, default=32768)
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

    config = {
        "weight_l1_depth": args.weight_l1_depth,
        "weight_l2_depth": args.weight_l2_depth,
        "input_l1_depth": args.input_l1_depth,
        "input_l2_depth": args.input_l2_depth,
        "output_l1_depth": args.output_l1_depth,
        "output_l2_depth": args.output_l2_depth,
        "weight_bytes": args.weight_bytes,
        "input_bytes": args.input_bytes,
        "output_bytes": args.output_bytes,
        "reps": args.reps,
        "row_bands": args.row_bands,
        "col_bands": args.col_bands,
        "col_tiles": args.col_tiles,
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

    element_bytes = np.dtype(bfloat16).itemsize
    weight_elems = args.weight_bytes // element_bytes
    input_elems = args.input_bytes // element_bytes
    output_elems = args.output_bytes // element_bytes
    group_weight_elems = COMPUTES_PER_GROUP * weight_elems
    group_output_elems = COMPUTES_PER_GROUP * output_elems

    weights = iron.rand(
        (
            GROUPS * args.col_bands * args.row_bands * args.col_tiles
            * group_weight_elems,
        ),
        dtype=bfloat16,
    )
    inputs = iron.rand(
        (GROUPS * args.row_bands * input_elems,), dtype=bfloat16
    )
    config_np = np.zeros(GROUPS * input_elems, dtype=bfloat16)
    config_words = config_np.view(np.int32)
    words_per_group = input_elems // 2
    for g in range(GROUPS):
        base = g * words_per_group
        config_words[base + CFG_MAGIC] = CONFIG_MAGIC
        config_words[base + CFG_ROW_BANDS] = args.row_bands
        config_words[base + CFG_COL_BANDS] = args.col_bands
        config_words[base + CFG_COL_TILES] = args.col_tiles
        config_words[base + CFG_MODE] = MODE_WRITE
        config_words[base + CFG_CHAIN_ID] = g
        config_words[base + CFG_CHAIN_POS] = 0
        config_words[base + CFG_ROWS_OFF] = 0
        config_words[base + CFG_ROWS_LEN] = args.row_bands
        config_words[base + CFG_COLS_OFF] = 0
        config_words[base + CFG_COLS_LEN] = args.col_bands
        config_words[base + CFG_OUTPUT_OFF] = g
    configs = iron.tensor(config_np, dtype=bfloat16)
    outputs = iron.zeros(
        (GROUPS * args.col_bands * group_output_elems,), dtype=bfloat16
    )
    total_bytes = args.reps * element_bytes * (
        GROUPS * args.col_bands * args.row_bands * args.col_tiles
        * group_weight_elems
        + args.col_bands * GROUPS * args.row_bands * input_elems
        + GROUPS * input_elems
        + args.col_bands * GROUPS * group_output_elems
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
    print(
        f"ran: weights {weights.shape}, inputs {inputs.shape}, "
        f"outputs {outputs.shape}; reps {args.reps}; "
        f"row/col bands {args.row_bands}/{args.col_bands}; "
        f"col tiles {args.col_tiles}"
    )
    print(
        f"{source}: avg {stats.avg_us:.1f} us "
        f"(min {stats.min_us:.1f}, max {stats.max_us:.1f})"
    )
    print(
        f"bandwidth (est): avg {total_bytes / (stats.avg_us * 1e3):.1f} GB/s "
        f"(min {total_bytes / (stats.max_us * 1e3):.1f}, "
        f"max {total_bytes / (stats.min_us * 1e3):.1f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
