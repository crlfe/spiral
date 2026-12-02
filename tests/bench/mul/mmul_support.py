#!/usr/bin/env python3
"""Question: which bf16 mmul shapes does AIE2P actually accelerate?

Every bf16 `aie::mmul` shape on AIE2P is emulated from vector multiply-adds,
so the interesting numbers are the recurrence cost per MAC and how many
independent accumulator chains it takes to hide the latency.  This probe runs
one shape in registers, with one or two accumulator chains, and reports
cycles per `mac`, MACs per cycle and a linearity check.

The shape named by the API is `<M, K, N>` (the code calls it `4x8x8`, not
`4x8x8` in the matrix sense).  A second chain mirrors the fused Q4_0 kernel,
which keeps two adjacent column tiles in flight.  The `_s8` probes stream eight
tiles through the loop so the emulated mmul's operand preparation cannot be
hoisted; they show the preparation is hidden by the vmac chain.

`bfp16` probes define `AIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16`, the relaxed
hardware path; they report their error against the exact shape rather than
against the linearity check.

usage:
  python tests/bench/mul/mmul_support.py --list
  python tests/bench/mul/mmul_support.py
  python tests/bench/mul/mmul_support.py \
      --probe 8x8x8_p1 --probe 4x8x8_p1 --iters 512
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

KERNEL = HERE / "mmul_support.aie.cc"
DEFAULT_ITERS = 256


@dataclass(frozen=True)
class Probe:
    m: int
    k: int
    n: int
    chains: int = 1
    bfp16: bool = False
    manual: bool = False
    stream: int = 0

    @property
    def name(self):
        tag = f"{self.m}x{self.k}x{self.n}_p{self.chains}"
        if self.manual:
            tag += "_manual"
        if self.stream:
            tag += f"_s{self.stream}"
        return tag + ("_bfp16" if self.bfp16 else "")

    @property
    def macs(self):
        return self.m * self.k * self.n * self.chains


PROBES = [
    Probe(4, 8, 8, 1),
    Probe(4, 8, 8, 2),
    Probe(4, 8, 8, 1, manual=True),
    Probe(4, 8, 8, 2, manual=True),
    Probe(8, 8, 4, 1),
    Probe(8, 8, 4, 2),
    Probe(4, 8, 4, 1),
    Probe(8, 8, 8, 1),
    Probe(8, 8, 8, 2),
    Probe(4, 8, 8, 1, stream=8),
    Probe(4, 8, 8, 2, stream=8),
    Probe(8, 8, 8, 1, stream=8),
    Probe(8, 1, 8, 1),
    Probe(8, 8, 8, 1, bfp16=True),
    Probe(4, 8, 8, 1, bfp16=True),
    Probe(8, 8, 8, 2, bfp16=True),
]


def exact_probe(probe):
    if not probe.bfp16:
        return probe
    return Probe(
        probe.m,
        probe.k,
        probe.n,
        probe.chains,
        bfp16=False,
        manual=probe.manual,
        stream=probe.stream,
    )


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
        f"-DMMUL_M={probe.m}",
        f"-DMMUL_K={probe.k}",
        f"-DMMUL_N={probe.n}",
        f"-DMMUL_CHAINS={probe.chains}",
        f"-DMMUL_STREAM={probe.stream}",
        f"-DMMUL_ITERS={iters}",
    ]
    if probe.manual:
        flags.append("-DMMUL_MANUAL=1")
    if probe.bfp16:
        flags.append("-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16=1")

    tiles = probe.stream or 1
    a_ty = np.ndarray[(tiles * probe.m * probe.k,), np.dtype[bfloat16]]
    b_ty = np.ndarray[(tiles * probe.chains * probe.k * probe.n,),
                      np.dtype[bfloat16]]
    c_ty = np.ndarray[(probe.chains * probe.m * probe.n,),
                      np.dtype[np.float32]]

    def build_program(a: In, b: In, c: Out, *,
                      trace_size: iron.CompileTime[np.int32] = 0,
                      trace_config: iron.CompileTime[object] = None):
        kernel = ExternalFunction(
            "mmul_support",
            object_file_name=f"mmul_support_{probe.name}_{iters}.o",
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


def make_inputs(probe, seed, random_inputs):
    tiles = probe.stream or 1
    if random_inputs:
        rng = np.random.default_rng(seed)
        # Full-mantissa values so the relaxed path's block-float rounding is
        # visible; small integers convert to bfp16 losslessly.
        a = rng.uniform(-1.0, 1.0,
                        tiles * probe.m * probe.k).astype(np.float32)
        b = rng.uniform(-1.0, 1.0,
                        tiles * probe.chains * probe.k
                        * probe.n).astype(np.float32)
    else:
        a = np.ones(tiles * probe.m * probe.k, dtype=np.float32)
        b = np.ones(tiles * probe.chains * probe.k * probe.n,
                    dtype=np.float32)
    return a.astype(bfloat16), b.astype(bfloat16)


def run(probe, iters, seed, random_inputs=False):
    from aie import iron
    from aie.utils.trace import TraceConfig

    program = build(probe, iters)
    a, b = make_inputs(probe, seed, random_inputs)
    c = iron.zeros((probe.chains * probe.m * probe.n,), dtype=np.float32)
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
        out = np.asarray(c, dtype=np.float32).reshape(
            probe.chains, probe.m, probe.n)
        return cycles, out
    raise last_error or RuntimeError("trace capture failed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--iters", type=int, default=DEFAULT_ITERS)
    parser.add_argument("--probe", action="append", default=[],
                        help="run only the named probe (repeatable)")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--json", default=None)
    args = parser.parse_args(argv)

    if args.list:
        for probe in PROBES:
            print(f"{probe.name:<18} M={probe.m} K={probe.k} N={probe.n} "
                  f"chains={probe.chains} stream={probe.stream}")
        return 0
    if not bench_common.npu_available():
        print("ERROR: no NPU device available")
        return 1

    selected = [p for p in PROBES
                if not args.probe or p.name in args.probe]
    if not selected:
        raise SystemExit("no probe matched --probe")

    print(f"iters={args.iters}  (shape is aie::mmul<M, K, N>; "
          f"chains = independent accumulators)")
    print(f"{'probe':<18} {'cycles':>8} {'cyc/call':>9} {'MAC/cyc':>8} "
          f"{'check':>9}")
    rows = []
    for probe in selected:
        cycles, out = run(probe, args.iters, args.seed)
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
            "bfp16": probe.bfp16,
        })
        print(f"{probe.name:<18} {cycles:8d} {per_call:9.2f} "
              f"{macs_per_cycle:8.2f} {check:9.3g}")

    relaxed = [p for p in selected if p.bfp16]
    if relaxed:
        print("\nrelaxed error against the exact shape (random operands):")
        for probe in relaxed:
            _, exact = run(exact_probe(probe), args.iters, args.seed, True)
            _, got = run(probe, args.iters, args.seed, True)
            scale = max(float(np.max(np.abs(exact))), 1e-9)
            error = float(np.max(np.abs(got - exact))) / scale
            rows.append({"probe": probe.name, "relative_error": error})
            print(f"  {probe.name:<14} relative error {error:.3e}")

    if args.json:
        with open(args.json, "w") as out:
            json.dump({"iters": args.iters, "seed": args.seed,
                       "rows": rows}, out, indent=1)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
