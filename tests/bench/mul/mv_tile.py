#!/usr/bin/env python3
"""Question: does row pairing plus K splitting feed the vmac?

The tile is MV_K rows (the reduction) x MV_COLS columns (the outputs). One
vmac consumes two consecutive rows and one 16-column tile, so a 32-lane load is
[row r x 16, row r+1 x 16] and the coefficient is [x[r] x 16, x[r+1] x 16].
One coefficient serves every column tile of the same row pair. MV_CHAINS
independent accumulators each own a different row pair per step; their
partials are added at the end, then the two 16-lane halves of each merged
accumulator are added to give that column tile's 16 outputs. Compare with
`mv.py` (one vector per K row) and
`mmul_support.py` (four tokens). Numbers are in `../MEASUREMENTS.md`.

`inputs` is the number of input vectors streamed one per K sweep: with more
than one the coefficient builds cannot be hoisted out of the timed loop. If
`inputs >= iters` the kernel indexes the input linearly and needs no mask;
otherwise the ring size must be a power of two. `loop` selects the K-sweep
structure: 0 rolls 64-row chunks with the chunk's steps unrolled, 1 uses
`aie::peeled_loop`, 2 uses `aie::pipelined_loop`.

usage:
  python tests/bench/mul/mv_tile.py --list
  python tests/bench/mul/mv_tile.py
  python tests/bench/mul/mv_tile.py --probe tile64x16_c4 --iters 512
"""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import bench_common  # noqa: E402

KERNEL = HERE / "mv_tile.aie.cc"
DEFAULT_ITERS = 256


@dataclass(frozen=True)
class Probe:
    k: int
    chains: int = 4
    chunk: int = 0
    inputs: int = 1
    loop: int = 0
    cols: int = 16
    load_vec: int = 0
    scalar: int = 0

    @property
    def name(self):
        tag = f"tile{self.k}x{self.cols}_c{self.chains}"
        if self.chunk:
            tag += f"_k{self.chunk}"
        if self.loop == 1:
            tag += "_peel"
        elif self.loop == 2:
            tag += "_pipe"
        if self.inputs > 1:
            tag += f"_in{self.inputs}"
        if self.load_vec:
            tag += "_vec"
        if self.scalar == 16:
            tag += "_s16"
        elif self.scalar == 32:
            tag += "_s32"
        return tag

    @property
    def macs(self):
        return self.k * self.cols

    @property
    def chunk_k(self):
        return self.chunk or self.k


PROBES = [
    Probe(64, 4),
    Probe(64, 1, inputs=8),
    Probe(64, 2, inputs=8),
    Probe(64, 4, inputs=8),
    Probe(64, 4, inputs=8, load_vec=1),
    Probe(64, 1, inputs=8, cols=32, scalar=32),
    Probe(64, 2, inputs=8, cols=32, scalar=32),
    Probe(64, 4, inputs=8, cols=32, scalar=32),
    Probe(64, 1, inputs=8, cols=64, scalar=32),
    Probe(64, 2, inputs=8, cols=64, scalar=32),
    Probe(64, 1, inputs=8, cols=96, scalar=32),
    Probe(64, 1, inputs=8, cols=128, scalar=32),
    Probe(64, 1, inputs=8, cols=160, scalar=32),
    Probe(64, 1, inputs=8, cols=32),
    Probe(64, 2, inputs=8, cols=32),
    Probe(64, 4, inputs=8, cols=32),
    Probe(64, 1, inputs=8, cols=48),
    Probe(64, 1, inputs=8, cols=64),
    Probe(64, 1, inputs=8, cols=80, loop=1),
    Probe(64, 4, loop=1, inputs=8),
    Probe(256, 4, chunk=64),
    Probe(256, 4, chunk=64, inputs=8),
    Probe(256, 4, loop=1, inputs=8),
    Probe(256, 4, loop=2, inputs=8),
]


def build(probe, iters):
    from aie import iron
    from aie.iron import (
        ExternalFunction,
        In,
        ObjectFifo,
        Out,
        Program,
        Runtime,
        Worker,
    )
    from aie.iron.device import NPU2

    flags = [
        f"-DMV_K={probe.k}",
        f"-DMV_CHAINS={probe.chains}",
        f"-DMV_COLS={probe.cols}",
        f"-DMV_CHUNK_K={probe.chunk_k}",
        f"-DMV_INPUTS={probe.inputs}",
        f"-DMV_LOOP={probe.loop}",
        f"-DMV_LOAD_VEC={probe.load_vec}",
        f"-DMV_SCALAR={probe.scalar}",
        "-DMV_PEEL_FRONT=2",
        "-DMV_PEEL_BACK=1",
        f"-DMV_ITERS={iters}",
    ]
    a_ty = np.ndarray[(probe.k * probe.cols,), np.dtype[bfloat16]]
    b_ty = np.ndarray[(probe.inputs * probe.k,), np.dtype[bfloat16]]
    c_ty = np.ndarray[(probe.cols,), np.dtype[np.float32]]

    def build_program(a: In, b: In, c: Out, *,
                      trace_size: iron.CompileTime[np.int32] = 0,
                      trace_config: iron.CompileTime[object] = None):
        kernel = ExternalFunction(
            "mv_tile_kernel",
            object_file_name=f"mv_{probe.name}_{iters}.o",
            source_file=str(KERNEL),
            arg_types=[a_ty, b_ty, c_ty],
            compile_flags=flags,
        )
        a_fifo = ObjectFifo(a_ty, name="a", depth=1)
        b_fifo = ObjectFifo(b_ty, name="b", depth=1)
        c_fifo = ObjectFifo(c_ty, name="c", depth=1)

        def core_body(a_cons, b_cons, c_prod, kernel):
            a_buf = a_cons.acquire(1)
            b_buf = b_cons.acquire(1)
            c_buf = c_prod.acquire(1)
            kernel(a_buf, b_buf, c_buf)
            a_cons.release(1)
            b_cons.release(1)
            c_prod.release(1)

        worker = Worker(
            core_body,
            [a_fifo.cons(), b_fifo.cons(), c_fifo.prod(), kernel],
            trace=1,
            stack_size=8192,
        )

        def sequence(a_buf, b_buf, c_buf, a_prod, b_prod, c_cons):
            a_prod.fill(a_buf)
            b_prod.fill(b_buf)
            c_cons.drain(c_buf, wait=True)

        runtime = Runtime(
            sequence,
            [a_ty, b_ty, c_ty, a_fifo.prod(), b_fifo.prod(), c_fifo.cons()],
        )
        program = Program(NPU2(), runtime, [worker])
        if trace_size > 0:
            program.enable_trace(trace_size, workers=[worker])
        return program.resolve_program()

    return iron.jit(source_files=[str(KERNEL)], compile_flags=flags)(
        build_program)


def run(probe, iters):
    from aie import iron
    from aie.utils.trace import TraceConfig

    program = build(probe, iters)
    a = np.ones(probe.k * probe.cols, dtype=np.float32).astype(bfloat16)
    b = np.ones(probe.inputs * probe.k, dtype=np.float32).astype(bfloat16)
    c = iron.zeros((probe.cols,), dtype=np.float32)
    trace_file = bench_common.TMP_ROOT / f"{probe.name}_{iters}_trace.txt"
    trace_json = bench_common.TMP_ROOT / f"{probe.name}_{iters}_trace.json"
    trace_config = TraceConfig(trace_size=bench_common.TRACE_SIZE,
                               trace_file=str(trace_file))
    last_error = None
    for _ in range(3):
        program(iron.tensor(a, dtype=bfloat16),
                iron.tensor(b, dtype=bfloat16), c,
                trace_size=bench_common.TRACE_SIZE,
                trace_config=trace_config)
        trace_config.trace_to_json(trace_config.physical_mlir_path,
                                   str(trace_json))
        try:
            cycles = bench_common.total_cycles(
                bench_common.parse_trace_intervals(trace_json))
        except RuntimeError as exc:
            last_error = exc
            continue
        out = np.asarray(c, dtype=np.float32)[:probe.cols]
        return cycles, out
    raise last_error or RuntimeError("trace capture failed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--iters", type=int, default=DEFAULT_ITERS)
    parser.add_argument("--probe", action="append", default=[],
                        help="run only the named probe (repeatable)")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--json", default=None)
    parser.add_argument(
        "--require-linear-input",
        action="store_true",
        help="error unless every probe streams inputs >= iters (no mask)",
    )
    args = parser.parse_args(argv)

    if args.list:
        for probe in PROBES:
            print(f"{probe.name:<26} K={probe.k} cols={probe.cols} "
                  f"chains={probe.chains} chunk={probe.chunk_k} "
                  f"inputs={probe.inputs} loop={probe.loop}")
        return 0
    if not bench_common.npu_available():
        print("ERROR: no NPU device available")
        return 1

    selected = [p for p in PROBES
                if not args.probe or p.name in args.probe]
    if not selected:
        raise SystemExit("no probe matched --probe")
    if args.require_linear_input:
        short = [p.name for p in selected if p.inputs < args.iters]
        if short:
            raise SystemExit(
                "inputs < iters for " + ", ".join(short)
                + "; use --iters <= inputs or drop --require-linear-input")

    print(f"iters={args.iters}  (one input vector; pair layout is 2 rows x "
          f"16 cols, scalar layout is 1 row x 32 cols)")
    print(f"{'probe':<26} {'cycles':>8} {'cyc/call':>9} {'MAC/cyc':>8} "
          f"{'check':>9}")
    rows = []
    for probe in selected:
        cycles, out = run(probe, args.iters)
        per_call = cycles / args.iters
        macs_per_cycle = probe.macs / per_call
        expected = float(args.iters * probe.k)
        check = float(np.max(np.abs(out - expected)))
        rows.append({
            "probe": probe.name,
            "cycles": cycles,
            "cycles_per_call": per_call,
            "macs_per_cycle": macs_per_cycle,
            "linearity_error": check,
        })
        print(f"{probe.name:<26} {cycles:8d} {per_call:9.2f} "
              f"{macs_per_cycle:8.2f} {check:9.3g}")

    if args.json:
        with open(args.json, "w") as out:
            json.dump({"iters": args.iters, "rows": rows}, out, indent=1)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
