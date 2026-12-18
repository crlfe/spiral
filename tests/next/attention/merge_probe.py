#!/usr/bin/env python3
"""Single-row four-tile cascade merge probe (init -> merge -> merge -> write)."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from aie import iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron.device import NPU2, AIETileType, Tile
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "merge_probe.aie.cc"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--head-dim", type=int, choices=(256, 512), default=256)
    p.add_argument("--iters", type=int, default=3)
    return p.parse_args()


def build(head_dim):
    state_ty = np.ndarray[(16 + head_dim,), np.dtype[np.float32]]
    out_ty = np.ndarray[(head_dim,), np.dtype[bfloat16]]
    trig_ty = np.ndarray[(1,), np.dtype[np.int32]]
    trig_all_ty = np.ndarray[(4,), np.dtype[np.int32]]
    flags = [f"-DATTN_HEAD_DIM={head_dim}"]

    def kernel(name, arg_types, macro):
        return iron.ExternalFunction(
            name, arg_types=arg_types, source_file=str(SOURCE),
            compile_flags=flags + [f"-D{macro}"],
        )

    def build_program(out: iron.Out, trig: iron.In):
        init = kernel("decode_merge_init", [state_ty, np.int32], "MERGE_INIT")
        send = kernel("decode_merge_send", [state_ty], "MERGE_SEND")
        recv = kernel("decode_merge_recv", [state_ty], "MERGE_RECV")
        write = kernel("decode_merge_write", [state_ty, out_ty], "MERGE_WRITE")
        states = [iron.Buffer(state_ty, name=f"state{i}") for i in range(4)]
        triggers = [iron.ObjectFifo(trig_ty, name=f"trig{i}", depth=1)
                    for i in range(4)]
        out_fifo = iron.ObjectFifo(out_ty, name="out", depth=1)

        def w0(trig_cons, state, init, send):
            trig = trig_cons.acquire(1)
            init(state, 0)
            send(state)
            trig_cons.release(1)

        def w1(trig_cons, state, init, recv, send):
            trig = trig_cons.acquire(1)
            init(state, 1)
            recv(state)
            send(state)
            trig_cons.release(1)

        def w2(trig_cons, state, init, recv, send):
            trig = trig_cons.acquire(1)
            init(state, 2)
            recv(state)
            send(state)
            trig_cons.release(1)

        def w3(trig_cons, state, init, recv, write, out_prod):
            trig = trig_cons.acquire(1)
            init(state, 3)
            recv(state)
            ob = out_prod.acquire(1)
            write(state, ob)
            out_prod.release(1)
            trig_cons.release(1)

        workers = [
            iron.Worker(w0, [triggers[0].cons(), states[0], init, send],
                        tile=Tile(col=0, row=2, tile_type=AIETileType.CoreTile),
                        stack_size=2048),
            iron.Worker(w1, [triggers[1].cons(), states[1], init, recv, send],
                        tile=Tile(col=1, row=2, tile_type=AIETileType.CoreTile),
                        stack_size=2048),
            iron.Worker(w2, [triggers[2].cons(), states[2], init, recv, send],
                        tile=Tile(col=2, row=2, tile_type=AIETileType.CoreTile),
                        stack_size=2048),
            iron.Worker(w3, [triggers[3].cons(), states[3], init, recv, write,
                             out_fifo.prod()],
                        tile=Tile(col=3, row=2, tile_type=AIETileType.CoreTile),
                        stack_size=2048),
        ]
        for i in range(3):
            iron.CascadeFlow(workers[i], workers[i + 1])

        def sequence(out_buf, trig_buf, out_cons, *trig_prods):
            for i, prod in enumerate(trig_prods):
                tap = TensorAccessPattern((4,), i, [1], [1])
                prod.fill(trig_buf, tap=tap, wait=False)
            tap = TensorAccessPattern((head_dim,), 0, [head_dim], [1])
            out_cons.drain(out_buf, tap=tap, wait=True)

        runtime_args = [out_ty, trig_all_ty, out_fifo.cons()]
        runtime_args += [fifo.prod() for fifo in triggers]
        runtime = iron.Runtime(sequence, runtime_args)
        return iron.Program(NPU2(), runtime, workers).resolve_program()

    return iron.jit(aiecc_flags=["--reclaim-runtime-bds"])(build_program)


def expected_merge(head_dim, count=4):
    ms = np.arange(count, dtype=np.float64)
    m = float(ms.max())
    weights = np.exp(ms - m)
    l = float(weights.sum())
    acc = [(i + 1) * weights[i] for i in range(count)]
    value = float(sum(acc) / l)
    return np.full(head_dim, value, dtype=np.float32)


def main() -> int:
    args = parse_args()
    program = build(args.head_dim)
    out = iron.zeros((args.head_dim,), dtype=bfloat16, device="npu")
    trig = iron.tensor(np.zeros(4, dtype=np.int32), dtype=np.int32, device="npu")
    from aie.utils.benchmark import run_iters

    bench = run_iters(program, out, trig, warmup=1, iters=args.iters)
    out.to("cpu")
    actual = out.numpy().astype(np.float32)
    expected = expected_merge(args.head_dim)
    diff = np.abs(actual - expected)
    rel = float(diff.max()) / float(np.max(np.abs(expected)))
    stats = bench.npu or bench.dispatch or bench.e2e
    print(
        f"merge dim={args.head_dim} max_abs={diff.max():.6f} "
        f"rel={rel:.6f} npu_median={stats.median_us:.1f} us"
    )
    if not np.isfinite(diff).all() or rel > 0.01:
        print("FAIL: single-row cascade merge probe")
        return 1
    print("PASS: single-row cascade merge probe")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
