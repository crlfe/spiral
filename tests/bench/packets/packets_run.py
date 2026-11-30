#!/usr/bin/env python3
"""Run the packetized column dataflow on device and scale it across columns.

Each column is independent: one shim tile, one MemTile and four compute tiles.
Weights use the circuit shim channel; inputs/config use the packet-switched
channel and fan out through the MemTile.  A copy kernel puts each compute's
input object into its output object, so the host can check delivery.

Usage::

    python tests/bench/packets/packets_run.py --columns 8 --reps 16
    python tests/bench/packets/packets_run.py --columns 1 --reps 128
    python tests/bench/packets/packets_run.py --compare --columns 8 --reps 16
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from aie import iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile
from aie.dialects._aie_enum_gen import AIETileType
from aie.utils.benchmark import run_iters
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
COPY_SRC = HERE / "packets_copy.cc"

BF16 = np.dtype[bfloat16]
BF16_ITEMSIZE = np.dtype(bfloat16).itemsize
COMPUTES = 4
SHIM_ROW = 0
MEM_ROW = 1
CORE_ROW0 = 2

WEIGHT_BYTES = 8192
INPUT_BYTES = 4096
DEPTH = 2


@iron.jit(source_files=[str(COPY_SRC)])
def program(
    weights: iron.In,
    inputs: iron.In,
    outputs: iron.Out,
    *,
    reps: iron.CompileTime[np.int32],
    packet: iron.CompileTime[np.int32],
    columns: iron.CompileTime[np.int32],
):
    reps = int(reps)
    columns = int(columns)
    weight_elems = WEIGHT_BYTES // BF16_ITEMSIZE
    input_elems = INPUT_BYTES // BF16_ITEMSIZE
    group_weight_elems = COMPUTES * weight_elems
    group_output_elems = COMPUTES * input_elems

    weight_ty = np.ndarray[(weight_elems,), BF16]
    group_weight_ty = np.ndarray[(group_weight_elems,), BF16]
    input_ty = np.ndarray[(input_elems,), BF16]
    group_output_ty = np.ndarray[(group_output_elems,), BF16]

    shims = [
        Tile(col=c, row=SHIM_ROW, tile_type=AIETileType.ShimNOCTile)
        for c in range(columns)
    ]
    mems = [
        Tile(col=c, row=MEM_ROW, tile_type=AIETileType.MemTile)
        for c in range(columns)
    ]
    comps = [
        [
            Tile(col=c, row=CORE_ROW0 + i, tile_type=AIETileType.CoreTile)
            for i in range(COMPUTES)
        ]
        for c in range(columns)
    ]

    weight_l2, weight_l1 = [], []
    input_l2, input_l1 = [], []
    output_l2, output_l1 = [], []
    for c in range(columns):
        wl2 = iron.ObjectFifo(group_weight_ty, name=f"w{c}", depth=DEPTH)
        weight_l2.append(wl2)
        weight_l1.append(
            wl2.cons(depth=DEPTH).split(
                offsets=[i * weight_elems for i in range(COMPUTES)],
                tile=mems[c],
                obj_types=[weight_ty] * COMPUTES,
                depths=[DEPTH] * COMPUTES,
                names=[f"w{c}_{i}" for i in range(COMPUTES)],
            )
        )
        xl2 = iron.ObjectFifo(
            input_ty,
            name=f"x{c}",
            depth=DEPTH,
            transport=(
                iron.Transport.dma(packet=iron.Packet())
                if int(packet)
                else None
            ),
        )
        input_l2.append(xl2)
        input_l1.append(
            xl2.cons(depth=DEPTH).forward(
                tile=mems[c],
                obj_type=input_ty,
                depth=DEPTH,
                name=f"x{c}_l2",
            )
        )
        yl2 = iron.ObjectFifo(group_output_ty, name=f"y{c}", depth=1)
        output_l2.append(yl2)
        output_l1.append(
            yl2.prod().join(
                offsets=[i * input_elems for i in range(COMPUTES)],
                tile=mems[c],
                obj_types=[input_ty] * COMPUTES,
                depths=[DEPTH] * COMPUTES,
                names=[f"y{c}_{i}" for i in range(COMPUTES)],
            )
        )

    copy = iron.ExternalFunction(
        "packets_copy",
        arg_types=[input_ty, input_ty],
        source_file=str(COPY_SRC),
        compile_flags=[f"-DPACKETS_COPY_ELEMS={input_elems}"],
    )

    def compute(weight_cons, input_cons, output_prod, copy):
        for _ in range_(reps):
            weight_cons.acquire(1)
            input_obj = input_cons.acquire(1)
            output_obj = output_prod.acquire(1)
            copy(input_obj, output_obj)
            weight_cons.release(1)
            input_cons.release(1)
            output_prod.release(1)

    workers = [
        iron.Worker(
            compute,
            [
                weight_l1[c][i].cons(depth=DEPTH),
                input_l1[c].cons(depth=DEPTH),
                output_l1[c][i].prod(),
                copy,
            ],
            tile=comps[c][i],
        )
        for c in range(columns)
        for i in range(COMPUTES)
    ]

    weight_taps = [
        TensorAccessPattern(
            [columns * group_weight_elems],
            c * group_weight_elems,
            [1, group_weight_elems],
            [group_weight_elems, 1],
        )
        for c in range(columns)
    ]
    input_taps = [
        TensorAccessPattern(
            [columns * input_elems],
            c * input_elems,
            [1, input_elems],
            [input_elems, 1],
        )
        for c in range(columns)
    ]
    output_taps = [
        TensorAccessPattern(
            [columns * group_output_elems],
            c * group_output_elems,
            [COMPUTES, input_elems],
            [input_elems, 1],
        )
        for c in range(columns)
    ]

    weight_prods = [
        weight_l2[c].prod(tile=shims[c], port=iron.Port.dma(0))
        for c in range(columns)
    ]
    input_prods = [
        input_l2[c].prod(tile=shims[c], port=iron.Port.dma(1))
        for c in range(columns)
    ]
    output_cons = [output_l2[c].cons(tile=shims[c]) for c in range(columns)]

    def sequence(weight_src, input_src, output_dst, weight_prods, input_prods,
                 output_cons):
        for _ in range_(reps):
            tg = iron.TaskGroup()
            for c in range(columns):
                input_prods[c].fill(
                    input_src, tap=input_taps[c], group=tg, wait=True
                )
                weight_prods[c].fill(
                    weight_src, tap=weight_taps[c], group=tg, wait=True
                )
                output_cons[c].drain(
                    output_dst, tap=output_taps[c], group=tg, wait=True
                )
            tg.finish()

    runtime = iron.Runtime(
        sequence,
        [
            np.ndarray[(columns * group_weight_elems,), BF16],
            np.ndarray[(columns * input_elems,), BF16],
            np.ndarray[(columns * group_output_elems,), BF16],
            weight_prods,
            input_prods,
            output_cons,
        ],
    )
    return iron.Program(NPU2(), runtime, workers).resolve_program()


def run_mode(
    packet: bool,
    weights,
    inputs,
    columns: int,
    reps: int,
    warmup: int,
    iters: int,
    weight_elems: int,
    input_elems: int,
    group_weight_elems: int,
    group_output_elems: int,
) -> tuple:
    outputs = iron.zeros(
        (columns * group_output_elems,), dtype=bfloat16
    )
    bench = run_iters(
        program,
        weights,
        inputs,
        outputs,
        warmup=warmup,
        iters=iters,
        reps=reps,
        packet=1 if packet else 0,
        columns=columns,
    )
    stats = bench.npu or bench.dispatch or bench.e2e
    name = "packet" if packet else "circuit"
    host_bytes = reps * columns * (
        input_elems + group_weight_elems + group_output_elems
    ) * 2
    l1_input_bytes = reps * columns * COMPUTES * input_elems * 2
    print(
        f"{name:>7}: avg {stats.avg_us:8.1f} us "
        f"(min {stats.min_us:8.1f}, max {stats.max_us:8.1f}); "
        f"host {host_bytes / 1e6:.2f} MB, L1 input "
        f"{l1_input_bytes / 1e6:.2f} MB, "
        f"{host_bytes / (stats.avg_us * 1e3):.1f} GB/s host"
    )
    got = np.asarray(outputs.numpy())
    want = np.asarray(inputs.numpy())
    errors = 0
    for c in range(columns):
        for i in range(COMPUTES):
            base = c * group_output_elems + i * input_elems
            block = got[base : base + input_elems]
            ref = want[c * input_elems : (c + 1) * input_elems]
            if not np.array_equal(block, ref):
                errors += 1
    if errors:
        print(f"{name}: verify FAILED, {errors} compute tiles differ")
    else:
        print(f"{name}: verify ok ({columns} columns)")
    return stats, errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--reps", type=int, default=16)
    parser.add_argument("--columns", type=int, default=8)
    parser.add_argument(
        "--compare",
        action="store_true",
        help="run the circuit-input baseline as well",
    )
    args = parser.parse_args()
    if not 1 <= args.columns <= 8:
        parser.error("--columns must be in [1, 8]")

    weight_elems = WEIGHT_BYTES // BF16_ITEMSIZE
    input_elems = INPUT_BYTES // BF16_ITEMSIZE
    group_weight_elems = COMPUTES * weight_elems
    group_output_elems = COMPUTES * input_elems

    weights = iron.rand(
        (args.columns * group_weight_elems,), dtype=bfloat16
    )
    inputs = iron.rand((args.columns * input_elems,), dtype=bfloat16)

    errors = 0
    packet_stats, e = run_mode(
        True, weights, inputs, args.columns, args.reps, args.warmup,
        args.iters, weight_elems, input_elems, group_weight_elems,
        group_output_elems,
    )
    errors += e
    if args.compare:
        circuit_stats, e = run_mode(
            False, weights, inputs, args.columns, args.reps, args.warmup,
            args.iters, weight_elems, input_elems, group_weight_elems,
            group_output_elems,
        )
        errors += e
        print(
            f"packet/circuit: {packet_stats.avg_us / circuit_stats.avg_us:.2f}x"
            f" at columns={args.columns} reps={args.reps}"
        )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
