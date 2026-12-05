"""Decode-attention proof of concept: one head, four rows, streamed K/V.

The probe answers a narrow question before any backend integration: with the
query and online-softmax state resident in L1 and K/V streamed from DDR, does
NPU attention beat the CPU attention island at a given context length?

Only QK^T, masked-free softmax and scores*V are included.  RoPE, KV append,
GQA and the sliding window are deliberately left to the production link.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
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
COMMON = HERE.parent / "common"
KERNEL_ZERO = COMMON / "attention_zero.aie.cc"
KERNEL_TILE = COMMON / "attention_tile.aie.cc"
KERNEL_FINAL = COMMON / "attention_final.aie.cc"
KERNEL_HEADER = COMMON / "attention_common.aie.h"
# Single-source the tile size; a host/kernel mismatch streams the wrong object
# size and shows up as NaNs in the output.
TILE_KEYS = int(
    re.search(
        r"constexpr int kTileKeys = (\d+);", KERNEL_HEADER.read_text()
    ).group(1)
)
COMPILE_FLAGS = ["-Rpass-missed=loop-unroll"]


def parse_args():
    parser = argparse.ArgumentParser(description="decode attention PoC")
    parser.add_argument("--keys", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--no-trace", action="store_true")
    parser.add_argument("--simple", action="store_true")
    return parser.parse_args()


def reference(q, k, v):
    """f32 reference over the same bf16 inputs the device sees."""
    scale = 1.0 / np.sqrt(HEAD_DIM)
    scores = q.astype(np.float32) @ k.astype(np.float32).T * scale
    scores -= scores.max(axis=1, keepdims=True)
    weights = np.exp(scores)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights @ v.astype(np.float32)


def build_program(tiles):
    from aie import iron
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
    from aie.iron.device import NPU2

    q_ty = np.ndarray[(ROWS, HEAD_DIM), np.dtype[bfloat16]]
    kv_ty = np.ndarray[(2, TILE_KEYS, HEAD_DIM), np.dtype[bfloat16]]
    kv_buf_ty = np.ndarray[(tiles * 2 * TILE_KEYS * HEAD_DIM,), np.dtype[bfloat16]]
    state_ty = np.ndarray[(16 + ROWS * HEAD_DIM,), np.dtype[np.float32]]

    def build(
        q: In,
        k: In,
        v: In,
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

        q_fifo = ObjectFifo(q_ty, name="q", depth=1)
        kv_fifo = ObjectFifo(kv_ty, name="kv", depth=1)
        out_fifo = ObjectFifo(q_ty, name="out", depth=1)
        state = Buffer(state_ty, name="state")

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

        worker = Worker(
            body,
            [
                q_fifo.cons(),
                kv_fifo.cons(),
                out_fifo.prod(),
                state,
                zero,
                tile,
                final,
            ],
            trace=1,
            stack_size=8192,
        )

        def sequence(
            q_buf,
            kv_buf,
            out_buf,
            q_prod,
            kv_prod,
            out_cons,
        ):
            q_prod.fill(q_buf)
            if tiles == 1:
                kv_prod.fill(kv_buf)
            else:
                kv_prod.fill(
                    kv_buf,
                    tap=TensorAccessPattern(
                        (tiles * 2 * TILE_KEYS * HEAD_DIM,),
                        0,
                        [tiles, 1, 1, 2 * TILE_KEYS * HEAD_DIM],
                        [2 * TILE_KEYS * HEAD_DIM, 0, 0, 1],
                    ),
                    wait=False,
                )
            out_cons.drain(out_buf, wait=True)

        runtime = Runtime(
            sequence,
            [
                q_ty,
                kv_buf_ty,
                q_ty,
                q_fifo.prod(),
                kv_fifo.prod(),
                out_fifo.cons(),
            ],
        )
        program = Program(NPU2(), runtime, [worker])
        if trace_size > 0:
            program.enable_trace(trace_size, workers=[worker])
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
    tiles = args.keys // TILE_KEYS

    rng = np.random.default_rng(args.seed)
    q = rng.normal(0.0, 1.0, (ROWS, HEAD_DIM)).astype(np.float32).astype(bfloat16)
    k = rng.normal(0.0, 1.0, (args.keys, HEAD_DIM)).astype(np.float32).astype(bfloat16)
    v = rng.normal(0.0, 1.0, (args.keys, HEAD_DIM)).astype(np.float32).astype(bfloat16)
    if args.simple:
        q = np.zeros_like(q)
        k = np.zeros_like(k)
        v = np.ones_like(v)
    expected = reference(q, k, v)
    scale = float(np.max(np.abs(expected)))
    tolerance = max(1e-3, 1e-2 * scale)

    print(f"keys: {args.keys}, tiles: {tiles}, rows: {ROWS}, head_dim: {HEAD_DIM}")
    if not common.npu_available():
        print("ERROR: no NPU device available")
        return 1

    program = build_program(tiles)
    from aie import iron

    q_t = q
    kv_t = np.stack(
        [k.reshape(tiles, TILE_KEYS, HEAD_DIM),
         v.reshape(tiles, TILE_KEYS, HEAD_DIM)],
        axis=1,
    ).reshape(-1)
    out = iron.zeros((ROWS, HEAD_DIM), dtype=bfloat16)
    try:
        if args.no_trace:
            import time
            call_args = [
                iron.tensor(q_t, dtype=bfloat16),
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
                    iron.tensor(q_t, dtype=bfloat16),
                    iron.tensor(kv_t, dtype=bfloat16),
                    out,
                ],
                f"attention_decode_{args.keys}",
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
    if intervals:
        flat = common.top_level_intervals(intervals)
        cycles = common.total_cycles(flat)
        print(f"cycles: {cycles}")
        print(f"cycles/key: {cycles / args.keys:.3f}")
    print(f"max abs error: {error.max():.6f}")
    print(f"worst tolerance ratio: {worst_ratio:.3f}")
    if kernel_dir is not None:
        common.print_program_size(kernel_dir)
    if worst_ratio <= 1.0:
        print("verified attention")
        return 0
    print("actual[0,:8]:", actual[0, :8])
    print("expect[0,:8]:", expected[0, :8])
    print("FAILED attention")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
