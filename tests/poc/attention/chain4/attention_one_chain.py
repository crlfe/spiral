"""Four-tile east-cascade attention chain for one head.

The four tiles are in four different groups (columns 0-3, same compute row).
Each tile owns one key partition. Q is broadcast to the chain, K/V partitions
are per group, and the local (m,l,y) state merges east over the cascade links.
Only the chain end writes the head output.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
ATTN = HERE.parent
COMMON = ATTN / "common"
SRC_ROOT = next(
    path for path in (HERE, *HERE.parents)
    if (path / "src" / "funcs" / "tests").is_dir()
)
FUNCS_TESTS = SRC_ROOT / "src" / "funcs" / "tests"
if str(FUNCS_TESTS) not in sys.path:
    sys.path.insert(0, str(FUNCS_TESTS))

import common  # noqa: E402

ROWS = 4
HEAD_DIM = 512
CHAINS = 4
TILE_KEYS = int(
    re.search(
        r"#define ATTN_TILE_KEYS (\d+)", (COMMON / "attention_common.aie.h").read_text()
    ).group(1)
)
KERNEL_ZERO = COMMON / "attention_zero.aie.cc"
KERNEL_TILE = COMMON / "attention_tile.aie.cc"
KERNEL_FINISH = HERE / "chain4_finish.aie.cc"
KERNEL_START = HERE / "chain4_start.aie.cc"
KERNEL_MID = HERE / "chain4_mid.aie.cc"
KERNEL_END = HERE / "chain4_end.aie.cc"
KERNEL_EXCHANGE = HERE / "chain4_exchange.aie.h"
KERNEL_COMMON = COMMON / "attention_common.aie.h"
COMPILE_FLAGS = ["-Rpass-missed=loop-unroll"]


def parse_args():
    parser = argparse.ArgumentParser(description="four-tile attention chain")
    parser.add_argument("--keys", type=int, default=512)
    parser.add_argument("--window", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--no-trace", action="store_true")
    parser.add_argument("--scalar-exp", action="store_true")
    return parser.parse_args()


def reference(q, k, v):
    scale = 1.0 / np.sqrt(HEAD_DIM)
    scores = q.astype(np.float32) @ k.astype(np.float32).T * scale
    scores -= scores.max(axis=1, keepdims=True)
    weights = np.exp(scores)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights @ v.astype(np.float32)


def build_program(part_tiles, vector_exp=True):
    from aie import iron
    from aie.dialects._aie_enum_gen import AIETileType
    from aie.helpers.taplib import TensorAccessPattern
    from aie.iron import (
        Buffer,
        ExternalFunction,
        In,
        ObjectFifo,
        Out,
        Program,
        Runtime,
        Worker,
    )
    from aie.iron.controlflow import range_
    from aie.iron.device import NPU2, Tile

    q_ty = np.ndarray[(ROWS, HEAD_DIM), np.dtype[bfloat16]]
    kv_ty = np.ndarray[(2, TILE_KEYS, HEAD_DIM), np.dtype[bfloat16]]
    kv_buf_ty = np.ndarray[
        (part_tiles * 2 * TILE_KEYS * HEAD_DIM,), np.dtype[bfloat16]
    ]
    state_ty = np.ndarray[(16 + ROWS * HEAD_DIM,), np.dtype[np.float32]]

    def build(
        q: In,
        k0: In,
        k1: In,
        k2: In,
        k3: In,
        out: Out,
        *,
        trace_size: iron.CompileTime[np.int32] = 0,
        trace_config: iron.CompileTime[object] = None,
    ):
        zero = ExternalFunction(
            "attention_zero",
            arg_types=[state_ty],
            source_file=str(KERNEL_ZERO),
            include_dirs=[str(COMMON), str(SRC_ROOT)],
            compile_flags=COMPILE_FLAGS + ["-DATTN_CHAIN_TRACE_BEGIN=1"],
        )
        tile = ExternalFunction(
            "attention_tile",
            arg_types=[q_ty, kv_ty, state_ty],
            source_file=str(KERNEL_TILE),
            include_dirs=[str(COMMON), str(SRC_ROOT)],
            compile_flags=COMPILE_FLAGS
            + ["-DATTN_DISABLE_EVENTS=1"]
            + (
                ["-DATTN_VECTOR_EXP=1"]
                if vector_exp
                else ["-DATTN_PRECISE_ACCUM=1"]
            ),
        )
        finish = ExternalFunction(
            "chain4_finish",
            arg_types=[],
            source_file=str(KERNEL_FINISH),
            include_dirs=[str(HERE), str(COMMON), str(SRC_ROOT)],
            compile_flags=COMPILE_FLAGS,
        )
        start = ExternalFunction(
            "chain4_start",
            arg_types=[state_ty],
            source_file=str(KERNEL_START),
            include_dirs=[str(HERE), str(COMMON), str(SRC_ROOT)],
            compile_flags=COMPILE_FLAGS,
        )
        mid = ExternalFunction(
            "chain4_mid",
            arg_types=[state_ty],
            source_file=str(KERNEL_MID),
            include_dirs=[str(HERE), str(COMMON), str(SRC_ROOT)],
            compile_flags=COMPILE_FLAGS,
        )
        end = ExternalFunction(
            "chain4_end",
            arg_types=[state_ty, q_ty],
            source_file=str(KERNEL_END),
            include_dirs=[str(HERE), str(COMMON), str(SRC_ROOT)],
            compile_flags=COMPILE_FLAGS,
        )

        q_fifo = ObjectFifo(q_ty, name="q", depth=1)
        kv_fifos = [
            ObjectFifo(kv_ty, name=f"kv{g}", depth=1) for g in range(CHAINS)
        ]
        out_fifo = ObjectFifo(q_ty, name="out", depth=1)
        states = [Buffer(state_ty, name=f"state{g}") for g in range(CHAINS)]

        def local_body(q_cons, kv_cons, state, zero, tile):
            q_buf = q_cons.acquire(1)
            zero(state)
            for _ in range_(part_tiles):
                kv = kv_cons.acquire(1)
                tile(q_buf, kv, state)
                kv_cons.release(1)
            return q_buf

        def body_start(q_cons, kv_cons, state, zero, tile, start, finish):
            q_buf = local_body(q_cons, kv_cons, state, zero, tile)
            start(state)
            finish()
            q_cons.release(1)

        def body_mid(q_cons, kv_cons, state, zero, tile, mid, finish):
            q_buf = local_body(q_cons, kv_cons, state, zero, tile)
            mid(state)
            finish()
            q_cons.release(1)

        def body_end(q_cons, kv_cons, out_prod, state, zero, tile, end, finish):
            q_buf = local_body(q_cons, kv_cons, state, zero, tile)
            out_buf = out_prod.acquire(1)
            end(state, out_buf)
            out_prod.release(1)
            finish()
            q_cons.release(1)

        defs = [
            (body_start, start),
            (body_mid, mid),
            (body_mid, mid),
            (body_end, end),
        ]
        workers = []
        for g, (body, chain_fn) in enumerate(defs):
            args = [
                q_fifo.cons(),
                kv_fifos[g].cons(),
                states[g],
                zero,
                tile,
                chain_fn,
                finish,
            ]
            if g == CHAINS - 1:
                args.insert(2, out_fifo.prod())
            workers.append(
                Worker(
                    body,
                    args,
                    tile=Tile(col=g, row=2, tile_type=AIETileType.CoreTile),
                    while_true=trace_size == 0,
                    trace=1,
                    stack_size=8192,
                )
            )

        for g in range(CHAINS - 1):
            iron.CascadeFlow(workers[g], workers[g + 1])

        def sequence(q_buf, k0, k1, k2, k3, out_buf, qp, kp0, kp1, kp2, kp3, oc):
            qp.fill(q_buf)
            for prod, buf in ((kp0, k0), (kp1, k1), (kp2, k2), (kp3, k3)):
                prod.fill(
                    buf,
                    tap=TensorAccessPattern(
                        (part_tiles * 2 * TILE_KEYS * HEAD_DIM,),
                        0,
                        [part_tiles, 1, 1, 2 * TILE_KEYS * HEAD_DIM],
                        [2 * TILE_KEYS * HEAD_DIM, 0, 0, 1],
                    ),
                    wait=False,
                )
            oc.drain(out_buf, wait=True)

        runtime = Runtime(
            sequence,
            [
                q_ty,
                kv_buf_ty,
                kv_buf_ty,
                kv_buf_ty,
                kv_buf_ty,
                q_ty,
                q_fifo.prod(),
                kv_fifos[0].prod(),
                kv_fifos[1].prod(),
                kv_fifos[2].prod(),
                kv_fifos[3].prod(),
                out_fifo.cons(),
            ],
        )
        program = Program(NPU2(), runtime, workers)
        if trace_size > 0:
            from aie.utils.trace.events import CoreEvent

            program.enable_trace(
                trace_size,
                workers=workers,
                coretile_events=[
                    CoreEvent.INSTR_EVENT_0,
                    CoreEvent.INSTR_EVENT_1,
                ],
            )
        return program.resolve_program()

    return iron.jit(
        source_files=[
            str(KERNEL_ZERO),
            str(KERNEL_TILE),
            str(KERNEL_FINISH),
            str(KERNEL_START),
            str(KERNEL_MID),
            str(KERNEL_END),
            str(KERNEL_COMMON),
            str(KERNEL_EXCHANGE),
        ],
        compile_flags=COMPILE_FLAGS,
    )(build)


def main():
    args = parse_args()
    effective = min(args.keys, args.window) if args.window > 0 else args.keys
    if effective <= 0 or effective % (CHAINS * TILE_KEYS):
        raise SystemExit(
            f"effective keys must be a multiple of {CHAINS * TILE_KEYS}"
        )
    part = effective // CHAINS
    if part % TILE_KEYS:
        raise SystemExit(f"partition must be a multiple of {TILE_KEYS}")
    part_tiles = part // TILE_KEYS

    rng = np.random.default_rng(args.seed)
    q = rng.normal(0.0, 1.0, (ROWS, HEAD_DIM)).astype(np.float32).astype(bfloat16)
    k = rng.normal(0.0, 1.0, (args.keys, HEAD_DIM)).astype(np.float32).astype(bfloat16)
    v = rng.normal(0.0, 1.0, (args.keys, HEAD_DIM)).astype(np.float32).astype(bfloat16)
    if effective < args.keys:
        k = k[-effective:]
        v = v[-effective:]
    expected = reference(q, k, v)
    scale = float(np.max(np.abs(expected)))
    tolerance = max(1e-3, 1e-2 * scale)

    kparts = []
    vparts = []
    for g in range(CHAINS):
        start = g * part
        kparts.append(k[start : start + part])
        vparts.append(v[start : start + part])
    kv_parts = [
        np.stack(
            [
                kparts[g].reshape(part_tiles, TILE_KEYS, HEAD_DIM),
                vparts[g].reshape(part_tiles, TILE_KEYS, HEAD_DIM),
            ],
            axis=1,
        ).reshape(-1)
        for g in range(CHAINS)
    ]

    print(
        f"keys: {args.keys}, window: {args.window}, effective: {effective}, "
        f"partitions: {CHAINS} x {part}, tiles/partition: {part_tiles}"
    )
    if not common.npu_available():
        print("ERROR: no NPU device available")
        return 1

    program = build_program(
        part_tiles, vector_exp=not args.scalar_exp
    )
    from aie import iron

    out = iron.zeros((ROWS, HEAD_DIM), dtype=bfloat16)
    args_in = [iron.tensor(q, dtype=bfloat16)]
    args_in += [iron.tensor(p, dtype=bfloat16) for p in kv_parts]
    args_in.append(out)
    intervals = {}
    kernel_dir = None
    try:
        if args.no_trace:
            from aie.utils.benchmark import run_iters

            bench = run_iters(
                program, *args_in, warmup=args.warmup, iters=args.iters
            )
            stats = bench.npu or bench.dispatch or bench.e2e
            source = (
                "npu" if bench.npu else "dispatch" if bench.dispatch else "e2e"
            )
        else:
            intervals, kernel_dir = common.run_traced(
                program, args_in, f"attention_one_chain_{args.keys}"
            )
            elapsed = 0.0
    except common.NpuUnavailable as exc:
        print(f"ERROR: {exc}")
        return 1
    except Exception as exc:
        if common.is_device_error(exc):
            print(f"ERROR: {exc}")
            return 1
        raise

    actual = np.asarray(out, dtype=np.float32)
    error = np.abs(actual - expected)
    ratio = float(error.max()) / tolerance
    if args.no_trace:
        print(
            f"{source}: median {stats.median_us:.1f} us, "
            f"min {stats.min_us:.1f} us, p95 {stats.p95_us:.1f} us, "
            f"n {stats.n}"
        )
        if bench.e2e is not stats:
            print(f"e2e: median {bench.e2e.median_us:.1f} us")
        if bench.dispatch_overhead is not None:
            print(
                f"dispatch overhead: median "
                f"{bench.dispatch_overhead.median_us:.1f} us"
            )
    else:
        top = common.top_level_intervals(intervals)
        cycles = common.total_cycles(top)
        print(f"chain cycles: {cycles}")
        print(f"cycles/key: {cycles / args.keys:.3f}")
        base = min(interval["start"] for interval in top)
        for pid in sorted(intervals):
            for interval in sorted(intervals[pid], key=lambda x: x["start"]):
                if interval["depth"] > 1:
                    continue
                kind = "body" if interval["depth"] == 0 else "merge"
                print(
                    f"  tile {pid} {kind}: cycles {interval['cycles']}, "
                    f"start +{interval['start'] - base}"
                )
        common.print_program_size(kernel_dir)
    print(f"max abs error: {error.max():.6f}")
    print(f"worst tolerance ratio: {ratio:.3f}")
    if ratio <= 1.0:
        print("verified attention chain")
        return 0
    print("actual[0,:8]:", actual[0, :8])
    print("expect[0,:8]:", expected[0, :8])
    print("FAILED attention chain")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
