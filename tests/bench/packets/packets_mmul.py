#!/usr/bin/env python3
"""One-column Q4_0 mmul through the packetized input path.

This replaces the copy kernel with the real standalone Q4_0 dequant+mmul from
tests/bench/mmul_q4_0.aie.cc.  Four compute tiles share one packetized input
object and each consumes its own packed Q4_0 weight tile; the host checks every
output against the mmul reference.
"""

from __future__ import annotations

import argparse
import sys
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
TILE_BENCH = HERE.parent / "tile"
MMUL_BENCH = HERE.parent
KERNEL = MMUL_BENCH / "mmul_q4_0.aie.cc"
sys.path.insert(0, str(MMUL_BENCH))
import mmul_q4_0 as mq  # noqa: E402

BF16 = np.dtype[bfloat16]
BF16_ITEMSIZE = np.dtype(bfloat16).itemsize
COLUMN = 0
COMPUTES = 4
REPS = 1
SHIM_ROW = 0
MEM_ROW = 1
CORE_ROW0 = 2
DEPTH = 2

SHAPE = mq.SHAPES[0]
CASE = mq.build_case(SHAPE, 7)
PACKED_BYTES = CASE["packed"].size
INPUT_ELEMS = CASE["inputs"].size
OUT_ELEMS = CASE["expected_mmul"].size


def build_cases() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    input_rows, inputs = mq.make_inputs(SHAPE, 7)
    packed = []
    expected = []
    for i in range(COMPUTES):
        raw = mq.make_raw(SHAPE, 7 + i)
        packed.append(mq.repack(raw, SHAPE))
        weights = mq.dequant_weights(raw, SHAPE).astype(bfloat16)
        matrix = input_rows.astype(np.float32) @ weights.astype(np.float32)
        expected.append(mq.mmul_order(matrix, SHAPE))
    return (
        np.concatenate(packed),
        inputs,
        np.concatenate(expected),
    )


@iron.jit(source_files=[str(KERNEL)])
def program(
    weights: iron.In,
    inputs: iron.In,
    outputs: iron.Out,
    *,
    reps: iron.CompileTime[np.int32],
    packet: iron.CompileTime[np.int32],
):
    reps = int(reps)
    group_weight_elems = COMPUTES * PACKED_BYTES
    group_output_elems = COMPUTES * OUT_ELEMS

    weight_ty = np.ndarray[(PACKED_BYTES,), np.dtype[np.uint8]]
    group_weight_ty = np.ndarray[(group_weight_elems,), np.dtype[np.uint8]]
    input_ty = np.ndarray[(INPUT_ELEMS,), BF16]
    out_ty = np.ndarray[(OUT_ELEMS,), np.dtype[np.float32]]
    group_output_ty = np.ndarray[(group_output_elems,), np.dtype[np.float32]]
    scratch_ty = np.ndarray[(32 * 32,), BF16]

    shim = Tile(col=COLUMN, row=SHIM_ROW, tile_type=AIETileType.ShimNOCTile)
    mem = Tile(col=COLUMN, row=MEM_ROW, tile_type=AIETileType.MemTile)
    comps = [
        Tile(col=COLUMN, row=CORE_ROW0 + i, tile_type=AIETileType.CoreTile)
        for i in range(COMPUTES)
    ]

    weight_l2 = iron.ObjectFifo(group_weight_ty, name="w0", depth=DEPTH)
    weight_l1 = weight_l2.cons(depth=DEPTH).split(
        offsets=[i * PACKED_BYTES for i in range(COMPUTES)],
        tile=mem,
        obj_types=[weight_ty] * COMPUTES,
        depths=[DEPTH] * COMPUTES,
        names=[f"w0_{i}" for i in range(COMPUTES)],
    )
    input_l2 = iron.ObjectFifo(
        input_ty,
        name="x0",
        depth=DEPTH,
        transport=(
            iron.Transport.dma(packet=iron.Packet())
            if int(packet)
            else None
        ),
    )
    input_l1 = input_l2.cons(depth=DEPTH).forward(
        tile=mem, obj_type=input_ty, depth=DEPTH, name="x0_l2"
    )
    output_l2 = iron.ObjectFifo(group_output_ty, name="y0", depth=1)
    output_l1 = output_l2.prod().join(
        offsets=[i * OUT_ELEMS for i in range(COMPUTES)],
        tile=mem,
        obj_types=[out_ty] * COMPUTES,
        depths=[DEPTH] * COMPUTES,
        names=[f"y0_{i}" for i in range(COMPUTES)],
    )

    kernel = iron.ExternalFunction(
        "mmul_q4_0",
        arg_types=[weight_ty, input_ty, out_ty, scratch_ty],
        source_file=str(KERNEL),
        compile_flags=[
            "-DMMUL_Q4_0_VARIANT=2",
            f"-DBENCH_ROWS={SHAPE.rows}",
            f"-DBENCH_COLS={SHAPE.cols}",
            f"-DBENCH_RECORD_ROWS={SHAPE.record_rows}",
        ],
    )

    def compute(weight_cons, input_cons, output_prod, scratch, kernel):
        for _ in range_(reps):
            weight = weight_cons.acquire(1)
            inp = input_cons.acquire(1)
            out = output_prod.acquire(1)
            kernel(weight, inp, out, scratch)
            weight_cons.release(1)
            input_cons.release(1)
            output_prod.release(1)

    workers = [
        iron.Worker(
            compute,
            [
                weight_l1[i].cons(depth=DEPTH),
                input_l1.cons(depth=DEPTH),
                output_l1[i].prod(),
                iron.Buffer(scratch_ty, name=f"scratch_{i}"),
                kernel,
            ],
            tile=comps[i],
            stack_size=8192,
        )
        for i in range(COMPUTES)
    ]

    weight_tap = TensorAccessPattern(
        [group_weight_elems], 0, [1, group_weight_elems],
        [group_weight_elems, 1],
    )
    input_tap = TensorAccessPattern(
        [INPUT_ELEMS], 0, [1, INPUT_ELEMS], [INPUT_ELEMS, 1]
    )
    output_tap = TensorAccessPattern(
        [group_output_elems], 0, [COMPUTES, OUT_ELEMS], [OUT_ELEMS, 1]
    )

    weight_prod = weight_l2.prod(tile=shim, port=iron.Port.dma(0))
    input_prod = input_l2.prod(tile=shim, port=iron.Port.dma(1))
    output_cons = output_l2.cons(tile=shim)

    def sequence(weight_src, input_src, output_dst, weight_prod, input_prod,
                 output_cons):
        for _ in range_(reps):
            tg = iron.TaskGroup()
            input_prod.fill(input_src, tap=input_tap, group=tg, wait=True)
            weight_prod.fill(weight_src, tap=weight_tap, group=tg, wait=True)
            output_cons.drain(output_dst, tap=output_tap, group=tg, wait=True)
            tg.finish()

    runtime = iron.Runtime(
        sequence,
        [
            np.ndarray[(group_weight_elems,), np.dtype[np.uint8]],
            np.ndarray[(INPUT_ELEMS,), BF16],
            np.ndarray[(group_output_elems,), np.dtype[np.float32]],
            weight_prod,
            input_prod,
            output_cons,
        ],
    )
    return iron.Program(NPU2(), runtime, workers).resolve_program()


def run_mode(packet: bool, weights, inputs, expected, warmup, iters):
    outputs = iron.zeros(
        (COMPUTES * OUT_ELEMS,), dtype=np.float32
    )
    bench = run_iters(
        program,
        weights,
        inputs,
        outputs,
        warmup=warmup,
        iters=iters,
        reps=REPS,
        packet=1 if packet else 0,
    )
    stats = bench.npu or bench.dispatch or bench.e2e
    name = "packet" if packet else "circuit"
    print(
        f"{name:>7}: avg {stats.avg_us:8.1f} us "
        f"(min {stats.min_us:8.1f}, max {stats.max_us:8.1f})"
    )
    got = np.asarray(outputs.numpy())
    errors = 0
    for i in range(COMPUTES):
        block = got[i * OUT_ELEMS : (i + 1) * OUT_ELEMS]
        want = expected[i * OUT_ELEMS : (i + 1) * OUT_ELEMS]
        if not np.allclose(block, want, rtol=1e-2, atol=0.5):
            errors += 1
            if errors <= 2:
                print(f"compute {i}: max diff "
                      f"{np.max(np.abs(block - want)):.3f}")
    print(f"{name}: verify {'ok' if not errors else 'FAILED'}")
    return stats, errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()

    weights_np, inputs_np, expected_np = build_cases()
    weights = iron.tensor(weights_np, dtype=np.uint8)
    inputs = iron.tensor(inputs_np, dtype=bfloat16)
    expected = expected_np

    errors = 0
    packet_stats, e = run_mode(
        True, weights, inputs, expected, args.warmup, args.iters
    )
    errors += e
    if args.compare:
        circuit_stats, e = run_mode(
            False, weights, inputs, expected, args.warmup, args.iters
        )
        errors += e
        print(
            f"packet/circuit: "
            f"{packet_stats.avg_us / circuit_stats.avg_us:.2f}x"
        )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
