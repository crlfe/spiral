#!/usr/bin/env python3
"""Four-tile east-cascade decode attention using the compact unified kernel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from aie import iron
from ml_dtypes import bfloat16
from aie.helpers.taplib import TensorAccessPattern
from aie.iron.controlflow import range_ as iron_range_
from aie.iron.device import NPU2, AIETileType, Tile

HERE = Path(__file__).resolve().parent
OPS_SOURCE = HERE / "attention_ops.aie.cc"
WRITE_SOURCE = HERE / "decode_attention_probe.aie.cc"

HEADS = 8
ROWS = 4
COLUMNS = 8
CHAIN_LEN = 4
TILE_KEYS = 16
CORE_ROW0 = 2
PARTITIONS = CHAIN_LEN


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--iters", type=int, default=3)
    return p.parse_args()


def pack_inputs(meta, q_path, k_path, v_path):
    d = meta["head_dim"]
    q = np.fromfile(q_path, dtype=bfloat16).reshape(HEADS, d)
    k = np.fromfile(k_path, dtype=bfloat16).reshape(meta["keys"], d)
    v = np.fromfile(v_path, dtype=bfloat16).reshape(meta["keys"], d)
    position = meta["position"]
    window = meta["window"]
    count = min(position + 1, meta["keys"])
    start = max(0, count - window) if window > 0 else 0
    k = k[start:count]
    v = v[start:count]
    effective = count - start
    if effective % (PARTITIONS * TILE_KEYS) != 0:
        raise SystemExit("effective keys must divide into 4 x tile keys")
    part = effective // PARTITIONS
    part_tiles = part // TILE_KEYS
    if part_tiles < 2:
        raise SystemExit("need at least two tiles per partition")

    # Q: each column gets the four heads of its side (row-major by compute row).
    q_cols = np.concatenate([
        q[(col // CHAIN_LEN) * CHAIN_LEN + row].reshape(-1)
        for col in range(COLUMNS)
        for row in range(ROWS)
    ])

    # K/V: each column receives one key partition, shared by its four rows.
    kv_parts = []
    for pos in range(PARTITIONS):
        kp = k[pos * part:(pos + 1) * part]
        vp = v[pos * part:(pos + 1) * part]
        tiles = np.stack([
            np.stack([
                kp[t * TILE_KEYS:(t + 1) * TILE_KEYS],
                vp[t * TILE_KEYS:(t + 1) * TILE_KEYS],
            ], axis=0)
            for t in range(part_tiles)
        ], axis=0)
        kv_parts.append(tiles.reshape(-1))
    kv_cols = np.concatenate([kv_parts[col % PARTITIONS] for col in range(COLUMNS)])
    return q_cols, kv_cols, part_tiles, effective


def build(head_dim, scale, part_tiles):
    q_ty = np.ndarray[(head_dim,), np.dtype[bfloat16]]
    group_q_ty = np.ndarray[(ROWS * head_dim,), np.dtype[bfloat16]]
    q_pack_ty = np.ndarray[(COLUMNS * ROWS * head_dim,), np.dtype[bfloat16]]
    kv_ty = np.ndarray[(2 * TILE_KEYS * head_dim,), np.dtype[bfloat16]]
    kv_buf_ty = np.ndarray[
        (COLUMNS * part_tiles * 2 * TILE_KEYS * head_dim,),
        np.dtype[bfloat16],
    ]
    group_out_ty = np.ndarray[(ROWS * head_dim,), np.dtype[bfloat16]]
    out_pack_ty = np.ndarray[(HEADS * head_dim,), np.dtype[bfloat16]]
    state_ty = np.ndarray[(16 + head_dim,), np.dtype[np.float32]]

    def build_program(q_all: iron.In, kv_all: iron.In, out_all: iron.Out):
        op = iron.ExternalFunction(
            "decode_attention_state_op",
            arg_types=[q_ty, kv_ty, state_ty, np.int32, np.int32],
            source_file=str(OPS_SOURCE),
            compile_flags=[
                f"-DATTN_HEAD_DIM={head_dim}",
                f"-DATTN_SCALE={float(scale)!r}f",
            ],
        )
        write = iron.ExternalFunction(
            "decode_attention_write",
            arg_types=[state_ty, q_ty],
            source_file=str(WRITE_SOURCE),
            compile_flags=[
                f"-DATTN_HEAD_DIM={head_dim}",
                f"-DATTN_SCALE={float(scale)!r}f",
                "-DDECODE_ATTN_WRITE",
            ],
        )
        mems = [
            Tile(col=col, row=1, tile_type=AIETileType.MemTile)
            for col in range(COLUMNS)
        ]
        q_l2 = [
            iron.ObjectFifo(group_q_ty, name=f"q{col}", depth=1)
            for col in range(COLUMNS)
        ]
        q_l1 = [
            q_l2[col].cons(depth=1).split(
                offsets=[row * head_dim for row in range(ROWS)],
                tile=mems[col],
                obj_types=[q_ty] * ROWS,
                depths=[1] * ROWS,
                names=[f"q{col}_{row}" for row in range(ROWS)],
            )
            for col in range(COLUMNS)
        ]
        kv_bytes = 2 * TILE_KEYS * head_dim * 2
        kv_depth = 1 if kv_bytes >= 32768 else 2
        kv_l2 = [
            iron.ObjectFifo(kv_ty, name=f"kv{col}", depth=kv_depth)
            for col in range(COLUMNS)
        ]
        kv_l1 = [
            kv_l2[col].cons(depth=kv_depth).forward(
                tile=mems[col], obj_type=kv_ty, depth=kv_depth,
                name=f"kv{col}_l1",
            )
            for col in range(COLUMNS)
        ]
        out_l2 = [
            iron.ObjectFifo(group_out_ty, name=f"out{side}", depth=1)
            for side in range(2)
        ]
        out_l1 = [
            out_l2[side].prod().join(
                offsets=[row * head_dim for row in range(ROWS)],
                tile=mems[CHAIN_LEN - 1 + side * CHAIN_LEN],
                obj_types=[q_ty] * ROWS,
                depths=[1] * ROWS,
                names=[f"out{side}_{row}" for row in range(ROWS)],
            )
            for side in range(2)
        ]
        states = [
            iron.Buffer(state_ty, name=f"state{row}_{col}")
            for row in range(ROWS) for col in range(COLUMNS)
        ]

        def make_body(pos, writer):
            if writer:
                def body(q_cons, kv_cons, out_prod, state, op, write):
                    q = q_cons.acquire(1)
                    kv = kv_cons.acquire(1)
                    op(q, kv, state, 0, 1)
                    kv_cons.release(1)
                    for _ in iron_range_(part_tiles - 2):
                        kv = kv_cons.acquire(1)
                        op(q, kv, state, 0, 0)
                        kv_cons.release(1)
                    kv = kv_cons.acquire(1)
                    op(q, kv, state, 0, 0)
                    op(q, kv, state, 2, 0)  # cascade recv/merge
                    out = out_prod.acquire(1)
                    write(state, out)
                    kv_cons.release(1)
                    out_prod.release(1)
                    q_cons.release(1)
            else:
                def body(q_cons, kv_cons, state, op, pos):
                    q = q_cons.acquire(1)
                    kv = kv_cons.acquire(1)
                    op(q, kv, state, 0, 1)
                    kv_cons.release(1)
                    for _ in iron_range_(part_tiles - 2):
                        kv = kv_cons.acquire(1)
                        op(q, kv, state, 0, 0)
                        kv_cons.release(1)
                    kv = kv_cons.acquire(1)
                    op(q, kv, state, 0, 0)
                    if pos == 0:
                        op(q, kv, state, 1, 0)  # cascade send
                    else:
                        op(q, kv, state, 2, 0)  # cascade recv/merge
                        op(q, kv, state, 1, 0)  # cascade send
                    kv_cons.release(1)
                    q_cons.release(1)
            return body

        workers = [[None] * CHAIN_LEN for _ in range(HEADS)]
        for head in range(HEADS):
            side = head // ROWS
            row = CORE_ROW0 + head % ROWS
            row_idx = row - CORE_ROW0
            base_col = side * CHAIN_LEN
            for pos in range(CHAIN_LEN):
                col = base_col + pos
                writer = pos == CHAIN_LEN - 1
                if writer:
                    args = [
                        q_l1[col][row_idx].cons(depth=1),
                        kv_l1[col].cons(depth=kv_depth),
                        out_l1[side][row_idx].prod(),
                        states[row_idx * COLUMNS + col],
                        op,
                        write,
                    ]
                    body = make_body(pos, True)
                else:
                    args = [
                        q_l1[col][row_idx].cons(depth=1),
                        kv_l1[col].cons(depth=kv_depth),
                        states[row_idx * COLUMNS + col],
                        op,
                        pos,
                    ]
                    body = make_body(pos, False)
                workers[head][pos] = iron.Worker(
                    body,
                    args,
                    tile=Tile(col=col, row=row, tile_type=AIETileType.CoreTile),
                    stack_size=4096,
                )
            for pos in range(CHAIN_LEN - 1):
                iron.CascadeFlow(workers[head][pos], workers[head][pos + 1])

        def sequence(q_buf, kv_buf, out_buf, *handles):
            q_prods = handles[:COLUMNS]
            kv_prods = handles[COLUMNS:2 * COLUMNS]
            out_conss = handles[2 * COLUMNS:]
            q_group = ROWS * head_dim
            kv_obj = 2 * TILE_KEYS * head_dim
            for col, prod in enumerate(q_prods):
                tap = TensorAccessPattern(
                    (COLUMNS * q_group,), col * q_group, [q_group], [1]
                )
                prod.fill(q_buf, tap=tap, wait=False)
            for col, prod in enumerate(kv_prods):
                tap = TensorAccessPattern(
                    (COLUMNS * part_tiles * kv_obj,),
                    col * part_tiles * kv_obj,
                    [part_tiles, kv_obj],
                    [kv_obj, 1],
                )
                prod.fill(kv_buf, tap=tap, wait=False)
            for side, cons in enumerate(out_conss):
                block = ROWS * head_dim
                tap = TensorAccessPattern(
                    (HEADS * head_dim,), side * block, [block], [1]
                )
                cons.drain(out_buf, tap=tap, wait=True)

        runtime_args = [q_pack_ty, kv_buf_ty, out_pack_ty]
        runtime_args += [fifo.prod() for fifo in q_l2]
        runtime_args += [fifo.prod() for fifo in kv_l2]
        runtime_args += [fifo.cons() for fifo in out_l2]
        runtime = iron.Runtime(sequence, runtime_args)
        flat_workers = [w for chain in workers for w in chain]
        return iron.Program(NPU2(), runtime, flat_workers).resolve_program()

    return iron.jit(source_files=[str(OPS_SOURCE), str(WRITE_SOURCE)])(
        build_program
    )


def main() -> int:
    args = parse_args()
    meta = json.loads((args.fixture / "meta.json").read_text())
    d = meta["head_dim"]
    q_cols, kv_cols, part_tiles, effective = pack_inputs(
        meta,
        args.fixture / "q.bin",
        args.fixture / "k_cache.bin",
        args.fixture / "v_cache.bin",
    )
    expected = np.fromfile(
        args.fixture / "expected_f32.bin", dtype=np.float32
    ).reshape(HEADS, d)
    program = build(d, meta["scale"], part_tiles)
    q_t = iron.tensor(q_cols.astype(bfloat16), dtype=bfloat16, device="npu")
    kv_t = iron.tensor(kv_cols.astype(bfloat16), dtype=bfloat16, device="npu")
    out = iron.zeros((HEADS * d,), dtype=bfloat16, device="npu")
    from aie.utils.benchmark import run_iters

    bench = run_iters(program, q_t, kv_t, out, warmup=1, iters=args.iters)
    out.to("cpu")
    actual = out.numpy().astype(np.float32).reshape(HEADS, d)
    diff = np.abs(actual - expected)
    max_ref = float(np.max(np.abs(expected)))
    rel = float(diff.max()) / max_ref if max_ref else float(diff.max())
    stats = bench.npu or bench.dispatch or bench.e2e
    print(
        f"cascade dim={d} keys={effective} heads={HEADS} "
        f"part_tiles={part_tiles} max_abs={diff.max():.6f} "
        f"rel={rel:.6f} npu_median={stats.median_us:.1f} us"
    )
    if not np.isfinite(diff).all() or rel > 0.02:
        print("FAIL: compact cascade attention outside tolerance")
        return 1
    print("PASS: compact four-tile cascade attention matches fixture")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
