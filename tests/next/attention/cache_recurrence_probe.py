#!/usr/bin/env python3
"""Persistent host-cache append + decode attention recurrence probe.

Two device programs share one device-resident host-cache BO: a small append
program writes the new token's [K, V] row into the ring slot, and the compact
single-tile attention program reads all cache tiles.  The CPU never touches
the cache BO between token dispatches; it is only read back at the end to
check persistence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from aie import iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron.controlflow import range_ as iron_range_
from aie.iron.device import NPU2, AIETileType, Tile
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
OPS_SOURCE = HERE / "cache_attention_ops.aie.cc"
APPEND_SOURCE = HERE / "cache_append_token.aie.cc"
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
    p.add_argument("--tokens", type=int, default=4)
    return p.parse_args()


def expected_attention(q, k, v):
    qf = q.astype(np.float32)
    kf = k.astype(np.float32)
    vf = v.astype(np.float32)
    scores = qf @ kf.T
    scores -= scores.max(axis=1, keepdims=True)
    weights = np.exp(scores)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights @ vf


def build_append(head_dim, max_keys):
    row_ty = np.ndarray[(2 * head_dim,), np.dtype[bfloat16]]
    cache_ty = np.ndarray[(2 * max_keys * head_dim,), np.dtype[bfloat16]]

    def build_program(cache: iron.InOut, new_kv: iron.In, *,
                      token: iron.DispatchTime[np.int32]):
        append = iron.ExternalFunction(
            "decode_cache_append_one",
            arg_types=[row_ty, row_ty],
            source_file=str(APPEND_SOURCE),
            compile_flags=[f"-DATTN_HEAD_DIM={head_dim}"],
        )
        in_fifo = iron.ObjectFifo(row_ty, name="append_in", depth=1)
        out_fifo = iron.ObjectFifo(row_ty, name="append_out", depth=1)

        def core(in_cons, out_prod, append):
            ib = in_cons.acquire(1)
            ob = out_prod.acquire(1)
            append(ib, ob)
            out_prod.release(1)
            in_cons.release(1)

        worker = iron.Worker(
            core, [in_fifo.cons(), out_fifo.prod(), append],
            tile=Tile(col=0, row=2, tile_type=AIETileType.CoreTile),
            stack_size=2048,
        )

        def sequence(cache_buf, new_buf, token, inp_prod, out_cons):
            slot = token % max_keys
            row_off = slot * (2 * head_dim)
            inp_prod.fill(
                new_buf,
                tap=TensorAccessPattern((2 * head_dim,), 0,
                                        [2 * head_dim], [1]),
                wait=False,
            )
            out_cons.drain(
                cache_buf,
                tap=TensorAccessPattern((2 * max_keys * head_dim,), row_off,
                                        [2 * head_dim], [1]),
                wait=True,
            )

        runtime = iron.Runtime(sequence,
                               [cache_ty, row_ty, token,
                                in_fifo.prod(), out_fifo.cons()])
        return iron.Program(NPU2(), runtime, [worker]).resolve_program()

    return iron.jit(
        source_files=[str(APPEND_SOURCE)],
    )(build_program)


def build_attention(head_dim, scale, max_keys):
    q_ty = np.ndarray[(head_dim,), np.dtype[bfloat16]]
    kv_ty = np.ndarray[(TILE_KEYS * 2 * head_dim,), np.dtype[bfloat16]]
    out_ty = np.ndarray[(head_dim,), np.dtype[bfloat16]]
    cache_ty = np.ndarray[(2 * max_keys * head_dim,), np.dtype[bfloat16]]
    q_all_ty = np.ndarray[(HEADS * head_dim,), np.dtype[bfloat16]]
    out_all_ty = np.ndarray[(HEADS * head_dim,), np.dtype[bfloat16]]
    state_ty = np.ndarray[(16 + head_dim,), np.dtype[np.float32]]
    cfg_ty = np.ndarray[(1,), np.dtype[np.int32]]
    num_tiles = max_keys // TILE_KEYS

    def build_program(cache: iron.InOut, q_all: iron.In, out_all: iron.Out):
        op = iron.ExternalFunction(
            "decode_cache_attention_state_op",
            arg_types=[q_ty, kv_ty, state_ty, np.int32, np.int32, cfg_ty],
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
        kv_bytes = TILE_KEYS * 2 * head_dim * 2
        kv_depth = 1 if kv_bytes >= 32768 else 2
        q_fifo = iron.ObjectFifo(q_ty, name="q", depth=1)
        kv_fifo = iron.ObjectFifo(kv_ty, name="kv", depth=kv_depth)
        out_fifo = iron.ObjectFifo(out_ty, name="out", depth=1)
        state = iron.Buffer(state_ty, name="state")
        cfg = iron.Buffer(
            cfg_ty, initial_value=np.array([TILE_KEYS], dtype=np.int32),
            name="cfg",
        )

        def core(q_cons, kv_cons, out_prod, state, op, write, cfg):
            for _ in iron_range_(HEADS):
                q = q_cons.acquire(1)
                kv = kv_cons.acquire(1)
                op(q, kv, state, 0, 1, cfg)
                kv_cons.release(1)
                for _ in iron_range_(num_tiles - 1):
                    kv = kv_cons.acquire(1)
                    op(q, kv, state, 0, 0, cfg)
                    kv_cons.release(1)
                out = out_prod.acquire(1)
                write(state, out)
                out_prod.release(1)
                q_cons.release(1)

        worker = iron.Worker(
            core,
            [q_fifo.cons(), kv_fifo.cons(), out_fifo.prod(), state,
             op, write, cfg],
            tile=Tile(col=0, row=2, tile_type=AIETileType.CoreTile),
            stack_size=4096,
        )

        def sequence(cache_buf, q_buf, out_buf, q_prod, kv_prod, out_cons):
            kv_obj = TILE_KEYS * 2 * head_dim
            for h in range(HEADS):
                q_prod.fill(
                    q_buf,
                    tap=TensorAccessPattern((HEADS * head_dim,),
                                            h * head_dim,
                                            [head_dim], [1]),
                    wait=True,
                )
                kv_prod.fill(
                    cache_buf,
                    tap=TensorAccessPattern((2 * max_keys * head_dim,), 0,
                                            [num_tiles, kv_obj],
                                            [kv_obj, 1]),
                    wait=False,
                )
                out_cons.drain(
                    out_buf,
                    tap=TensorAccessPattern((HEADS * head_dim,),
                                            h * head_dim,
                                            [head_dim], [1]),
                    wait=True,
                )

        runtime = iron.Runtime(
            sequence,
            [cache_ty, q_all_ty, out_all_ty,
             q_fifo.prod(), kv_fifo.prod(), out_fifo.cons()],
        )
        return iron.Program(NPU2(), runtime, [worker]).resolve_program()

    return iron.jit(
        source_files=[str(OPS_SOURCE), str(WRITE_SOURCE)],
    )(build_program)


def main() -> int:
    args = parse_args()
    meta = json.loads((args.fixture / "meta.json").read_text())
    d = meta["head_dim"]
    max_keys = meta["keys"]
    if meta["window"] != max_keys or max_keys % TILE_KEYS != 0:
        raise SystemExit("recurrence probe expects a tile-aligned full ring")
    q_fix = np.fromfile(args.fixture / "q.bin",
                        dtype=bfloat16).reshape(HEADS, d)
    k_fix = np.fromfile(args.fixture / "k_cache.bin",
                        dtype=bfloat16).reshape(max_keys, d)
    v_fix = np.fromfile(args.fixture / "v_cache.bin",
                        dtype=bfloat16).reshape(max_keys, d)
    expected_fix = np.fromfile(
        args.fixture / "expected_f32.bin", dtype=np.float32
    ).reshape(HEADS, d)

    # Persistent host-cache BO: [slot][K row, V row] BF16.
    cache_np = np.concatenate([k_fix, v_fix], axis=1).reshape(-1)
    cache = iron.tensor(cache_np.astype(bfloat16), dtype=bfloat16)
    cache.to("npu")

    append_program = build_append(d, max_keys)
    attention_program = build_attention(d, meta["scale"], max_keys)

    # First call rewrites slot 511 with the fixture's own final key, so its
    # output must match the fixture oracle.
    q_t = iron.tensor(q_fix.reshape(-1).astype(bfloat16),
                      dtype=bfloat16, device="npu")
    new_t = iron.tensor(
        np.concatenate([k_fix[511], v_fix[511]]).astype(bfloat16),
        dtype=bfloat16, device="npu",
    )
    out_t = iron.zeros((HEADS * d,), dtype=bfloat16, device="npu")
    append_program(cache, new_t, token=max_keys - 1)
    attention_program(cache, q_t, out_t)
    if cache.device != "npu":
        print(f"FAIL: cache left device after append ({cache.device})")
        return 1
    out_t.to("cpu")
    actual = out_t.numpy().astype(np.float32).reshape(HEADS, d)
    diff = np.abs(actual - expected_fix)
    max_ref = float(np.max(np.abs(expected_fix)))
    rel = float(diff.max()) / max_ref if max_ref else float(diff.max())
    print(f"token {max_keys - 1}: max_abs={diff.max():.6f} rel={rel:.6f}")
    worst_rel = rel
    if not np.isfinite(diff).all() or rel > 0.02:
        print("FAIL: recurrence attention outside tolerance")
        return 1

    rng = np.random.default_rng(1234)
    k_rms = 1.0 / 8.0 if d == 256 else 1.0 / 16.0
    window_k = k_fix.copy()
    window_v = v_fix.copy()
    expected_cache_k = k_fix.copy()
    expected_cache_v = v_fix.copy()
    for step in range(args.tokens):
        pos = max_keys + step
        q_new = rng.normal(0.0, 1.0, (HEADS, d)).astype(np.float32)
        q_new /= np.sqrt(np.mean(q_new.astype(np.float64) ** 2,
                                 axis=1, keepdims=True))
        k_new = rng.normal(0.0, 1.0, (d,)).astype(np.float32)
        k_new /= np.sqrt(np.mean(k_new.astype(np.float64) ** 2))
        k_new = (k_new * k_rms).astype(bfloat16)
        v_new = rng.normal(0.0, 1.0, (d,)).astype(np.float32)
        v_new /= np.sqrt(np.mean(v_new.astype(np.float64) ** 2))
        v_new = v_new.astype(bfloat16)
        q_new = q_new.astype(bfloat16)

        slot = pos % max_keys
        window_k[slot] = k_new
        window_v[slot] = v_new
        expected_cache_k[slot] = k_new
        expected_cache_v[slot] = v_new
        expected = expected_attention(q_new, window_k, window_v)

        q_t = iron.tensor(q_new.reshape(-1), dtype=bfloat16, device="npu")
        new_t = iron.tensor(
            np.concatenate([k_new, v_new]), dtype=bfloat16, device="npu"
        )
        out_t = iron.zeros((HEADS * d,), dtype=bfloat16, device="npu")
        append_program(cache, new_t, token=pos)
        attention_program(cache, q_t, out_t)
        if cache.device != "npu":
            print(f"FAIL: cache left device at token {pos}")
            return 1
        out_t.to("cpu")
        actual = out_t.numpy().astype(np.float32).reshape(HEADS, d)
        diff = np.abs(actual - expected)
        max_ref = float(np.max(np.abs(expected)))
        rel = float(diff.max()) / max_ref if max_ref else float(diff.max())
        print(f"token {pos}: max_abs={diff.max():.6f} rel={rel:.6f}")
        worst_rel = max(worst_rel, rel)
        if not np.isfinite(diff).all() or rel > 0.02:
            print("FAIL: recurrence attention outside tolerance")
            return 1

    cache.to("cpu")
    got = cache.numpy().reshape(max_keys, 2, d)
    if not np.array_equal(got[:, 0, :], expected_cache_k) or not np.array_equal(
        got[:, 1, :], expected_cache_v
    ):
        print("FAIL: persistent cache contents do not match device appends")
        return 1
    print(
        f"PASS: persistent cache recurrence, {args.tokens + 1} tokens, "
        f"worst rel={worst_rel:.6f}, cache device-resident"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
