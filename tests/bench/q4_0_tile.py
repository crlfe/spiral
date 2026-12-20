#!/usr/bin/env python3
"""Cycle-count the next-design `q4_0_tile` kernel over pre-loaded L1 buffers.

The packed weight tile stream, broadcast input layout, config words, and f32
accumulator all start in compute-tile L1 Buffers. The device shim in
`q4_0_tile.aie.cc` includes the real `src/next/npu/q4_0_tile.aie.cc` and wraps
each invocation with event0()/event1(), so the reported figure is the isolated
kernel cost without host transfers or launch overhead.

Runtime parameters are carried in the config buffer (read by the shim):

    config[0] = format code (2 for Q4_0, read by q4_0_tile)
    config[1] = tile_count
    config[2] = k_tile_index
    config[3] = clear_accum
    config[4] = accum_tile_base
    config[5] = iterations

Each packed tile is one N-major 64-row x 16-column Q4_0 tile (576 bytes):
32 canonical fp16 scales followed by 64 x 8 bytes of row-major nibbles. The
kernel processes `--rows` activation vectors and writes 16 f32 outputs per tile
per row; the default single row uses the fused dequant/MAC path and four rows
use the unpacked-tile reuse path.

usage:
  python tests/bench/q4_0_tile.py
  python tests/bench/q4_0_tile.py --tile-count 1 --clear 1
  python tests/bench/q4_0_tile.py --tile-count 6 --wave-rows 256
  python tests/bench/q4_0_tile.py --rows 4 --max-col-tiles 16
  python tests/bench/q4_0_tile.py --define NEXT_Q4_GROUP=4
  python tests/bench/q4_0_tile.py --define NEXT_EARLY_RETURN=1
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import bench_common  # noqa: E402

SRC_ROOT = ROOT / "src"
WRAPPER = HERE / "q4_0_tile.aie.cc"
Q4_TILE_SOURCE = SRC_ROOT / "next" / "npu" / "q4_0_tile.aie.cc"
Q4_HEADERS = (
    SRC_ROOT / "next" / "npu" / "q4_0_mv.aie.h",
    SRC_ROOT / "next" / "npu" / "grouped_loop.h",
    SRC_ROOT / "next" / "npu" / "tile_common.aie.h",
    SRC_ROOT / "quants" / "common" / "lane_broadcast.aie.h",
    SRC_ROOT / "quants" / "common" / "scale.aie.h",
)
JIT_FILES = tuple(dict.fromkeys((WRAPPER, Q4_TILE_SOURCE, *Q4_HEADERS)))

TRACE_SIZE = 1 << 20
CONFIG_LEN = 32
TILE_ROWS = 64
TILE_COLS = 16
TILE_BYTES = 576
JOINT_BYTES = 2 * TILE_BYTES
RING_SLOTS = 2


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tile-count", type=int, default=2)
    parser.add_argument("--clear", type=int, choices=(0, 1), default=0)
    parser.add_argument("--k-tile-index", type=int, default=0)
    parser.add_argument("--accum-tile-base", type=int, default=0)
    parser.add_argument("--wave-rows", type=int, default=256)
    parser.add_argument("--rows", type=int, default=1,
                        help="activation rows per tile (4 uses the unpack/reuse path)")
    parser.add_argument("--max-col-tiles", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=16)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--define",
        action="append",
        default=[],
        metavar="NAME[=VALUE]",
        help="extra compiler definition (repeatable)",
    )
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument(
        "--compile-only",
        action="store_true",
        help="compile the shim and skip device execution",
    )
    args = parser.parse_args(argv)
    if args.tile_count < 1:
        parser.error("--tile-count must be positive")
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    if args.wave_rows % TILE_ROWS != 0 or args.wave_rows < TILE_ROWS:
        parser.error("--wave-rows must be a positive multiple of 64")
    max_k = args.wave_rows // TILE_ROWS - 1
    if not 0 <= args.k_tile_index <= max_k:
        parser.error(f"--k-tile-index must be in [0, {max_k}]")
    if args.accum_tile_base < 0:
        parser.error("--accum-tile-base must be non-negative")
    if args.rows < 1:
        parser.error("--rows must be positive")
    return args


def make_scales(rng, count):
    values = rng.uniform(0.02, 1.0, count).astype(np.float16)
    signs = rng.integers(0, 2, count, dtype=np.uint16) << 15
    bits = (values.view(np.uint16) | signs).astype(np.uint16)
    return bits.view(np.uint8).tobytes()


def make_packed(tile_count, seed):
    rng = np.random.default_rng(seed)
    chunks = []
    for _ in range(tile_count):
        tile = bytearray(TILE_BYTES)
        tile[0:64] = make_scales(rng, 32)
        tile[64:TILE_BYTES] = rng.integers(
            0, 256, TILE_BYTES - 64, dtype=np.uint8
        ).tobytes()
        chunks.append(bytes(tile))
    return np.frombuffer(b"".join(chunks), dtype=np.uint8).copy()


def make_inputs(wave_rows, seed):
    rng = np.random.default_rng(seed + 1000)
    return rng.integers(-4, 5, wave_rows).astype(np.float32).astype(bfloat16)


def trim_defines(defines):
    flags = []
    for item in defines:
        flags.append(item if item.startswith("-") else f"-D{item}")
    return flags


def parse_intervals(path):
    with open(path) as trace_file:
        data = json.load(trace_file)
    by_tile = defaultdict(list)
    for entry in data:
        if entry.get("ph") != "B":
            continue
        name = entry.get("name")
        if name not in ("INSTR_EVENT_0", "INSTR_EVENT_1"):
            continue
        by_tile[entry.get("pid", 0)].append((entry["ts"], name))
    intervals = []
    for events in by_tile.values():
        events.sort()
        stack = []
        for timestamp, name in events:
            if name == "INSTR_EVENT_0":
                stack.append(timestamp)
            elif stack:
                start = stack.pop()
                if timestamp > start:
                    intervals.append(timestamp - start)
    return intervals


def build_program(args, packed, inputs, config, accum, extra_flags):
    from aie import iron
    from aie.iron import (
        Buffer,
        ExternalFunction,
        ObjectFifo,
        Out,
        Program,
        Runtime,
        Worker,
    )
    from aie.iron.device import NPU2

    packed_ty = np.ndarray[(packed.size,), np.dtype[np.uint8]]
    inputs_ty = np.ndarray[(inputs.size,), np.dtype[bfloat16]]
    config_ty = np.ndarray[(CONFIG_LEN,), np.dtype[np.int32]]
    accum_ty = np.ndarray[(accum.size,), np.dtype[np.float32]]
    done_ty = np.ndarray[(1,), np.dtype[np.int32]]

    flags = [f"-I{SRC_ROOT}", *extra_flags]

    def build(
        done: Out,
        *,
        trace_size: iron.CompileTime[np.int32] = 0,
        trace_config: iron.CompileTime[object] = None,
    ):
        packed_buf = Buffer(
            packed_ty, initial_value=packed, name="packed"
        )
        inputs_buf = Buffer(
            inputs_ty, initial_value=inputs, name="inputs"
        )
        config_buf = Buffer(
            config_ty, initial_value=config, name="config"
        )
        accum_buf = Buffer(
            accum_ty, initial_value=accum, name="accum"
        )
        kernel = ExternalFunction(
            "q4_0_tile_bench",
            source_file=str(WRAPPER),
            arg_types=[packed_ty, inputs_ty, config_ty, accum_ty],
            compile_flags=flags,
            include_dirs=[str(SRC_ROOT)],
        )
        done_fifo = ObjectFifo(done_ty, name="done", depth=1)

        def core_body(packed_b, inputs_b, config_b, accum_b, done_prod,
                      kernel_fn):
            done_buf = done_prod.acquire(1)
            kernel_fn(packed_b, inputs_b, config_b, accum_b)
            done_prod.release(1)

        worker = Worker(
            core_body,
            [
                packed_buf,
                inputs_buf,
                config_buf,
                accum_buf,
                done_fifo.prod(),
                kernel,
            ],
            trace=1,
            stack_size=8192,
        )

        def sequence(done_buf, done_cons):
            done_cons.drain(done_buf, wait=True)

        runtime = Runtime(sequence, [done_ty, done_fifo.cons()])
        program = Program(NPU2(), runtime, [worker])
        if trace_size > 0:
            program.enable_trace(trace_size, workers=[worker])
        return program.resolve_program()

    return iron.jit(
        source_files=[str(path) for path in JIT_FILES],
        compile_flags=flags,
    )(build)


def measure(args, packed, inputs, config, accum, extra_flags):
    from aie import iron
    from aie.utils.trace import TraceConfig

    program = build_program(args, packed, inputs, config, accum, extra_flags)
    out = iron.zeros((1,), dtype=np.int32)
    trace_file = bench_common.TMP_ROOT / "q4_0_tile_trace.txt"
    trace_json = bench_common.TMP_ROOT / "q4_0_tile_trace.json"
    trace_config = TraceConfig(
        trace_size=TRACE_SIZE, trace_file=str(trace_file)
    )
    attempts = max(3, args.repeat)
    last_error = None
    best = None
    best_count = 0
    for _ in range(attempts):
        program(out, trace_size=TRACE_SIZE, trace_config=trace_config)
        try:
            trace_config.trace_to_json(
                trace_config.physical_mlir_path, str(trace_json)
            )
            intervals = parse_intervals(trace_json)
            if not intervals:
                raise RuntimeError("no complete trace intervals")
            # The trace ring can drop the closing event; average over the
            # complete event0/event1 intervals that did arrive.
            average = sum(intervals) / len(intervals)
        except (RuntimeError, ValueError) as exc:
            last_error = exc
            continue
        if best is None or average < best:
            best = average
            best_count = len(intervals)
        if args.repeat <= 1:
            break
    if best is None:
        raise last_error or RuntimeError("trace capture failed")
    return best, best_count


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.wave_rows * 8 % 64 != 0:
        raise ValueError("wave_rows must keep the input object aligned")
    rows = 64
    cols = 16
    packed = make_packed(args.tile_count, args.seed)
    inputs = make_inputs(args.wave_rows, args.seed)
    config = np.zeros(CONFIG_LEN, dtype=np.int32)
    config[0] = 2
    config[1] = args.tile_count
    config[2] = args.k_tile_index
    config[3] = args.clear
    config[4] = args.accum_tile_base
    config[5] = args.iterations
    config[25] = args.rows
    config[29] = args.wave_rows
    outputs_elems = cols
    accum_len = max(
        RING_SLOTS * args.max_col_tiles,
        (args.accum_tile_base + args.tile_count) * args.rows,
    ) * outputs_elems
    rng = np.random.default_rng(args.seed + 2000)
    accum = rng.uniform(-0.5, 0.5, accum_len).astype(np.float32)
    extra_flags = trim_defines(args.define)

    if args.compile_only:
        program = build_program(args, packed, inputs, config, accum, extra_flags)
        program.compile()
        print("compiled q4_0_tile bench")
        return 0

    cycles, intervals = measure(
        args, packed, inputs, config, accum, extra_flags
    )
    weights = args.tile_count * rows * cols * args.rows
    weights_per_cycle = weights / cycles if cycles else 0.0
    cycles_per_tile = cycles / args.tile_count
    cycles_per_16col = cycles_per_tile * (16 / cols)
    print(
        f"q4_0_tile tile_count={args.tile_count} clear={args.clear} "
        f"k_tile_index={args.k_tile_index} rows={args.rows} "
        f"wave_rows={args.wave_rows} max_col_tiles={args.max_col_tiles} "
        f"iterations={args.iterations} intervals={intervals}"
    )
    print(
        f"{'cycles/call':>12} {'cyc/16col':>12} {'weights/cyc':>12}"
    )
    print("-" * 40)
    print(
        f"{cycles:12.1f} {cycles_per_16col:12.1f} "
        f"{weights_per_cycle:12.3f}"
    )
    if args.json is not None:
        args.json.write_text(
            json.dumps(
                {
                    "cycles": cycles,
                    "cycles_per_tile": cycles_per_tile,
                    "cycles_per_16col": cycles_per_16col,
                    "weights": weights,
                    "weights_per_cycle": weights_per_cycle,
                    "intervals": intervals,
                    "tile_count": args.tile_count,
                    "clear": args.clear,
                    "k_tile_index": args.k_tile_index,
                    "rows": args.rows,
                    "wave_rows": args.wave_rows,
                    "max_col_tiles": args.max_col_tiles,
                    "iterations": args.iterations,
                    "defines": args.define,
                    "seed": args.seed,
                },
                indent=2,
            )
            + "\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
