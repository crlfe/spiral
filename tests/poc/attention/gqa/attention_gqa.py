"""Decode attention GQA probe: eight query heads, one shared KV head.

Each query head gets its own compute tile, state and output. K/V is one FIFO
stream shared by all eight workers, which is the dataflow the production layer
needs for E2B (8 Q heads, 1 KV head). The tile/final kernels are the ones from
the single-head probe.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
COMMON = HERE.parent / "common"
SRC_ROOT = next(
    path for path in (HERE, *HERE.parents)
    if (path / "src" / "funcs" / "tests").is_dir()
)
FUNCS_TESTS = SRC_ROOT / "src" / "funcs" / "tests"
if str(FUNCS_TESTS) not in sys.path:
    sys.path.insert(0, str(FUNCS_TESTS))

import common  # noqa: E402

ROWS = 4
HEADS = 8
HEAD_DIM = 512
KERNEL_ZERO = COMMON / "attention_zero.aie.cc"
KERNEL_TILE = COMMON / "attention_tile.aie.cc"
KERNEL_FINAL = COMMON / "attention_final.aie.cc"
KERNEL_HEADER = COMMON / "attention_common.aie.h"
TILE_KEYS = int(
    re.search(
        r"constexpr int kTileKeys = (\d+);", KERNEL_HEADER.read_text()
    ).group(1)
)
COMPILE_FLAGS = ["-Rpass-missed=loop-unroll"]


def parse_args():
    parser = argparse.ArgumentParser(description="decode attention GQA probe")
    parser.add_argument("--keys", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--no-trace", action="store_true")
    parser.add_argument(
        "--window",
        type=int,
        default=0,
        help="use only the last N keys (decode sliding window)",
    )
    return parser.parse_args()


def reference(q, k, v):
    scale = 1.0 / np.sqrt(HEAD_DIM)
    scores = q.astype(np.float32) @ k.astype(np.float32).T * scale
    scores -= scores.max(axis=1, keepdims=True)
    weights = np.exp(scores)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights @ v.astype(np.float32)


def build_program(tiles):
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
    q_buf_ty = np.ndarray[(HEADS * ROWS * HEAD_DIM,), np.dtype[bfloat16]]
    kv_ty = np.ndarray[(2, TILE_KEYS, HEAD_DIM), np.dtype[bfloat16]]
    kv_buf_ty = np.ndarray[
        (tiles * 2 * TILE_KEYS * HEAD_DIM,), np.dtype[bfloat16]
    ]
    state_ty = np.ndarray[(16 + ROWS * HEAD_DIM,), np.dtype[np.float32]]

    def build(
        q: In,
        kv: In,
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
            compile_flags=COMPILE_FLAGS,
        )
        tile = ExternalFunction(
            "attention_tile",
            arg_types=[q_ty, kv_ty, state_ty],
            source_file=str(KERNEL_TILE),
            include_dirs=[str(COMMON), str(SRC_ROOT)],
            compile_flags=COMPILE_FLAGS,
        )
        final = ExternalFunction(
            "attention_final",
            arg_types=[state_ty, q_ty],
            source_file=str(KERNEL_FINAL),
            include_dirs=[str(COMMON), str(SRC_ROOT)],
            compile_flags=COMPILE_FLAGS,
        )

        q_fifos = [ObjectFifo(q_ty, name=f"q{h}", depth=1) for h in range(HEADS)]
        out_fifos = [
            ObjectFifo(q_ty, name=f"out{h}", depth=1) for h in range(HEADS)
        ]
        kv_fifo = ObjectFifo(kv_ty, name="kv", depth=1)
        states = [Buffer(state_ty, name=f"state{h}") for h in range(HEADS)]

        def body(q_cons, kv_cons, out_prod, state, zero, tile, final):
            q_buf = q_cons.acquire(1)
            zero(state)
            for _ in range_(tiles):
                kv_buf = kv_cons.acquire(1)
                tile(q_buf, kv_buf, state)
                kv_cons.release(1)
            out_buf = out_prod.acquire(1)
            final(state, out_buf)
            out_prod.release(1)
            q_cons.release(1)

        workers = []
        for h in range(HEADS):
            workers.append(
                Worker(
                    body,
                    [
                        q_fifos[h].cons(),
                        kv_fifo.cons(),
                        out_fifos[h].prod(),
                        states[h],
                        zero,
                        tile,
                        final,
                    ],
                    tile=Tile(col=h, row=2, tile_type=AIETileType.CoreTile),
                    trace=1,
                    stack_size=8192,
                )
            )

        def sequence(
            q_buf,
            kv_buf,
            out_buf,
            qp0, qp1, qp2, qp3, qp4, qp5, qp6, qp7,
            kvp,
            oc0, oc1, oc2, oc3, oc4, oc5, oc6, oc7,
        ):
            q_prods = [qp0, qp1, qp2, qp3, qp4, qp5, qp6, qp7]
            out_conss = [oc0, oc1, oc2, oc3, oc4, oc5, oc6, oc7]
            for h, prod in enumerate(q_prods):
                prod.fill(
                    q_buf,
                    tap=TensorAccessPattern(
                        (HEADS * ROWS * HEAD_DIM,),
                        h * ROWS * HEAD_DIM,
                        [1, 1, 1, ROWS * HEAD_DIM],
                        [ROWS * HEAD_DIM, 0, 0, 1],
                    ),
                    wait=False,
                )
            kvp.fill(
                kv_buf,
                tap=TensorAccessPattern(
                    (tiles * 2 * TILE_KEYS * HEAD_DIM,),
                    0,
                    [tiles, 1, 1, 2 * TILE_KEYS * HEAD_DIM],
                    [2 * TILE_KEYS * HEAD_DIM, 0, 0, 1],
                ),
                wait=False,
            )
            for h, cons in enumerate(out_conss):
                cons.drain(
                    out_buf,
                    tap=TensorAccessPattern(
                        (HEADS * ROWS * HEAD_DIM,),
                        h * ROWS * HEAD_DIM,
                        [1, 1, 1, ROWS * HEAD_DIM],
                        [ROWS * HEAD_DIM, 0, 0, 1],
                    ),
                    wait=True,
                )

        runtime_args = [q_buf_ty, kv_buf_ty, q_buf_ty]
        runtime_args += [q_fifos[h].prod() for h in range(HEADS)]
        runtime_args += [kv_fifo.prod()]
        runtime_args += [out_fifos[h].cons() for h in range(HEADS)]
        runtime = Runtime(sequence, runtime_args)
        program = Program(NPU2(), runtime, workers)
        if trace_size > 0:
            program.enable_trace(trace_size, workers=workers)
        return program.resolve_program()

    return iron.jit(
        source_files=[
            str(KERNEL_ZERO),
            str(KERNEL_TILE),
            str(KERNEL_FINAL),
            str(KERNEL_HEADER),
        ],
        compile_flags=COMPILE_FLAGS,
    )(build)


def main():
    args = parse_args()
    if args.keys <= 0 or args.keys % TILE_KEYS:
        raise SystemExit(f"--keys must be a positive multiple of {TILE_KEYS}")
    keys = args.keys
    if args.window > 0 and keys > args.window:
        keys = args.window
    if keys % TILE_KEYS:
        raise SystemExit(f"effective keys must be a multiple of {TILE_KEYS}")
    tiles = keys // TILE_KEYS

    rng = np.random.default_rng(args.seed)
    q = (
        rng.normal(0.0, 1.0, (HEADS, ROWS, HEAD_DIM))
        .astype(np.float32)
        .astype(bfloat16)
    )
    k = (
        rng.normal(0.0, 1.0, (args.keys, HEAD_DIM))
        .astype(np.float32)
        .astype(bfloat16)
    )
    v = (
        rng.normal(0.0, 1.0, (args.keys, HEAD_DIM))
        .astype(np.float32)
        .astype(bfloat16)
    )
    if keys < args.keys:
        k = k[-keys:]
        v = v[-keys:]
    expected = np.stack([reference(q[h], k, v) for h in range(HEADS)])
    scale = float(np.max(np.abs(expected)))
    tolerance = max(1e-3, 1e-2 * scale)

    print(
        f"keys: {args.keys}, window: {args.window}, effective: {keys}, "
        f"tiles: {tiles}, heads: {HEADS}, rows: {ROWS}, head_dim: {HEAD_DIM}"
    )
    if not common.npu_available():
        print("ERROR: no NPU device available")
        return 1

    program = build_program(tiles)
    from aie import iron

    kv_t = np.stack(
        [
            k.reshape(tiles, TILE_KEYS, HEAD_DIM),
            v.reshape(tiles, TILE_KEYS, HEAD_DIM),
        ],
        axis=1,
    ).reshape(-1)
    out = iron.zeros((HEADS, ROWS, HEAD_DIM), dtype=bfloat16)
    try:
        if args.no_trace:
            import time

            call_args = [
                iron.tensor(q.reshape(-1), dtype=bfloat16),
                iron.tensor(kv_t, dtype=bfloat16),
                out,
            ]
            start = time.perf_counter()
            program(*call_args)
            elapsed = time.perf_counter() - start
            intervals, kernel_dir = [], None
            print(f"wall: {elapsed * 1e6:.1f} us")
        else:
            intervals, kernel_dir = common.run_traced(
                program,
                [
                    iron.tensor(q.reshape(-1), dtype=bfloat16),
                    iron.tensor(kv_t, dtype=bfloat16),
                    out,
                ],
                f"attention_gqa_{keys}",
            )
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
    worst_ratio = float(error.max()) / tolerance
    print(f"max abs error: {error.max():.6f}")
    print(f"worst tolerance ratio: {worst_ratio:.3f}")
    if intervals:
        flat = common.top_level_intervals(intervals)
        cycles = common.total_cycles(flat)
        print(f"layer cycles: {cycles}")
        print(f"cycles/key: {cycles / keys:.3f}")
    if kernel_dir is not None:
        common.print_program_size(kernel_dir)
    if worst_ratio <= 1.0:
        print("verified attention")
        return 0
    print("FAILED attention")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
