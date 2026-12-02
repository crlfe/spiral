#!/usr/bin/env python3
"""Question: how fast is a dedicated single-vector bf16 matvec?

One input vector against an MV_ROWS x MV_K weight tile, outside `aie::mmul`:
the tile is held column-major in registers and `aie::accumulate` folds the K
reduction into a 32-lane accumulator. Rows past MV_ROWS and columns past MV_K
are zero; only the first MV_ROWS lanes are useful. The four-vector `aie::mmul`
baseline is in `mmul_support.py`, and the numbers are in
`../MEASUREMENTS.md`.

usage:
  python tests/bench/mul/mv.py --list
  python tests/bench/mul/mv.py
  python tests/bench/mul/mv.py --probe mv8x8 --probe mv8x4 --iters 512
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

KERNEL = HERE / "mv.aie.cc"
DEFAULT_ITERS = 256
OUT_LANES = 32


@dataclass(frozen=True)
class Probe:
    rows: int
    k: int

    @property
    def name(self):
        return f"mv{self.rows}x{self.k}"

    @property
    def macs(self):
        return self.rows * self.k


PROBES = [
    Probe(8, 8),
    Probe(4, 8),
    Probe(8, 4),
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
        f"-DMV_ROWS={probe.rows}",
        f"-DMV_K={probe.k}",
        f"-DMV_ITERS={iters}",
    ]
    a_ty = np.ndarray[(probe.rows * probe.k,), np.dtype[bfloat16]]
    b_ty = np.ndarray[(probe.k,), np.dtype[bfloat16]]
    c_ty = np.ndarray[(OUT_LANES,), np.dtype[np.float32]]

    def build_program(a: In, b: In, c: Out, *,
                      trace_size: iron.CompileTime[np.int32] = 0,
                      trace_config: iron.CompileTime[object] = None):
        kernel = ExternalFunction(
            "mv_kernel",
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
    a = np.ones(probe.rows * probe.k, dtype=np.float32).astype(bfloat16)
    b = np.ones(probe.k, dtype=np.float32).astype(bfloat16)
    c = iron.zeros((OUT_LANES,), dtype=np.float32)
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
        out = np.asarray(c, dtype=np.float32)[:probe.rows]
        return cycles, out
    raise last_error or RuntimeError("trace capture failed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--iters", type=int, default=DEFAULT_ITERS)
    parser.add_argument("--probe", action="append", default=[],
                        help="run only the named probe (repeatable)")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--json", default=None)
    args = parser.parse_args(argv)

    if args.list:
        for probe in PROBES:
            print(f"{probe.name:<10} rows={probe.rows} K={probe.k}")
        return 0
    if not bench_common.npu_available():
        print("ERROR: no NPU device available")
        return 1

    selected = [p for p in PROBES
                if not args.probe or p.name in args.probe]
    if not selected:
        raise SystemExit("no probe matched --probe")

    print(f"iters={args.iters}  (single input vector; 32-lane accumulator)")
    print(f"{'probe':<10} {'cycles':>8} {'cyc/call':>9} {'MAC/cyc':>8} "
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
        print(f"{probe.name:<10} {cycles:8d} {per_call:9.2f} "
              f"{macs_per_cycle:8.2f} {check:9.3g}")

    if args.json:
        with open(args.json, "w") as out:
            json.dump({"iters": args.iters, "rows": rows}, out, indent=1)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
