"""Parity between ggml's CPU FLASH_ATTN_EXT and the chain4 NPU kernel.

The backend dumps a real decode node with `SPIRAL_DUMP_ATTN=<dir>` (see
`integrations/llama.cpp/ggml-spiral.cpp`).  The dump holds Q, K, V, the F16
mask, the op parameters and the CPU output in logical order.  This script

  1. selects the mask-valid keys for each slot (the dump's cache is padded and
     ring-addressed, so the valid range is not `[0, n_kv)`);
  2. packs the real tensors into the chain4 column streams;
  3. runs the NPU kernel with the op's scale (E2B passes `scale = 1.0`);
  4. compares the NPU result to the CPU op and to a bf16-input reference.

usage:
  fa_parity.py --dump /tmp/opencode/attn_dump/attn_00.bin
  fa_parity.py --dump ... --tile-keys 16 --scalar-exp
"""

import argparse
import struct
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import attention_eight_chains as probe  # noqa: E402
import common  # noqa: E402

TYPES = {0: np.float32, 1: np.float16, 26: np.int32, 30: bfloat16}


def parse_args():
    parser = argparse.ArgumentParser(description="FLASH_ATTN_EXT parity")
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--tile-keys", type=int, default=probe.TILE_KEYS)
    parser.add_argument("--scalar-exp", action="store_true")
    parser.add_argument(
        "--input-bf16",
        action="store_true",
        help="gate on the bf16-input reference (the bf16 KV cache case)",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=None,
        help="override the scale from the dump",
    )
    parser.add_argument(
        "--slice",
        type=int,
        default=0,
        help="unified-cache slice to compact (one sequence)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="truncate the valid rows to exercise the tail mask",
    )
    return parser.parse_args()


def read_dump(path):
    """Return (name, params, [q, k, v, mask, out]) in logical order."""
    with open(path, "rb") as f:
        if f.read(4) != b"SPAT":
            raise SystemExit(f"{path}: not a Spiral attention dump")
        version = struct.unpack("<i", f.read(4))[0]
        if version not in (1, 2):
            raise SystemExit(f"{path}: dump version {version}")
        name_len = struct.unpack("<i", f.read(4))[0]
        name = f.read(name_len).decode()
        types, shapes = [], []
        for _ in range(6 if version >= 2 else 5):
            types.append(struct.unpack("<i", f.read(4))[0])
            shapes.append(struct.unpack("<4q", f.read(32)))
        params = struct.unpack("<3f", f.read(12))
        n_kv_max, prec, has_kv_rows = struct.unpack("<3i", f.read(12))
        tensors = []
        for typ, shape in zip(types, shapes):
            if typ not in TYPES:
                raise SystemExit(f"{path}: unsupported type {typ}")
            n = int(np.prod(shape))
            raw = f.read(n * np.dtype(TYPES[typ]).itemsize)
            # The dump writes element 0 fastest, i.e. Fortran order.
            tensors.append(
                np.frombuffer(raw, dtype=TYPES[typ]).reshape(shape, order="F")
            )
    meta = {
        "name": name,
        "params": params,
        "n_kv_max": n_kv_max,
        "prec": prec,
        "has_kv_rows": has_kv_rows,
    }
    return meta, tensors


def softmax_reference(q, k, v, scale):
    """Attention over every supplied key; q/k/v are already quantized."""
    qf = q.astype(np.float32)
    kf = k.astype(np.float32)
    vf = v.astype(np.float32)
    scores = qf @ kf.T * scale
    scores -= scores.max()
    weights = np.exp(scores)
    weights /= weights.sum()
    return weights @ vf


def main():
    args = parse_args()
    meta, tensors = read_dump(args.dump)
    q_t, k_t, v_t, mask, out_t = tensors[:5]
    rows = tensors[5] if len(tensors) > 5 else None
    head_dim = q_t.shape[0]
    if (q_t.shape[0] != head_dim or q_t.shape[1] != 1 or
            q_t.shape[2] != probe.HEADS):
        raise SystemExit(f"unexpected Q shape {q_t.shape}")
    if (out_t.shape[0] != head_dim or out_t.shape[1] != probe.HEADS or
            out_t.shape[2] != 1 or out_t.shape[3] != q_t.shape[3]):
        raise SystemExit(f"unexpected output shape {out_t.shape}")

    scale = args.scale if args.scale is not None else float(meta["params"][0])
    if rows is not None:
        if args.slice < 0 or args.slice >= q_t.shape[3]:
            raise SystemExit(f"slice {args.slice} out of range")
        sl = args.slice
        valid = (rows[:, sl, 0, 0] >= 0) & np.isfinite(mask[:, 0, 0, sl])
        key_rows = rows[valid, sl, 0, 0].astype(np.int64)
        if args.limit > 0:
            key_rows = key_rows[: args.limit]
        count = int(key_rows.size)
        if count <= 0:
            raise SystemExit("no valid rows")
        padded = ((count + 63) // 64) * 64
        q_s = q_t[:, 0, :, sl].T.copy()
        k_s = k_t[:, key_rows, 0, 0].T.copy()
        v_s = v_t[:, key_rows, 0, 0].T.copy()
        out_s = out_t[:, :, 0, sl].T.copy()
        if padded > count:
            k_s = np.concatenate(
                [k_s, np.repeat(k_s[-1:], padded - count, axis=0)]
            )
            v_s = np.concatenate(
                [v_s, np.repeat(v_s[-1:], padded - count, axis=0)]
            )
        q = np.repeat(q_s[:, None, :], probe.ROWS, axis=1)
        k = np.repeat(k_s[None], probe.ROWS, axis=0)
        v = np.repeat(v_s[None], probe.ROWS, axis=0)
        expected = np.repeat(out_s[:, None, :], probe.ROWS, axis=1)
        valid_keys = [count] * probe.ROWS
        ref_keys = count
        keys = padded
        print(f"unified slice {sl}: {count} valid rows, padded to {padded}")
    else:
        ranges = []
        for slot in range(probe.ROWS):
            valid = np.nonzero(np.isfinite(mask[:, 0, 0, slot]))[0]
            if valid.size == 0 or valid[-1] - valid[0] + 1 != valid.size:
                raise SystemExit(
                    f"slot {slot}: valid keys are not one contiguous range"
                )
            ranges.append((int(valid[0]), int(valid[-1]) + 1))
        counts = {end - start for start, end in ranges}
        if len(counts) != 1:
            raise SystemExit(
                f"slots have different valid key counts {sorted(counts)}; "
                "use a synchronized dump"
            )
        keys = counts.pop()
        if keys % (probe.CHAIN_LEN * args.tile_keys):
            raise SystemExit(
                f"{keys} valid keys is not a multiple of "
                f"{probe.CHAIN_LEN * args.tile_keys}"
            )
        q = q_t[:, 0, :, :].transpose(1, 2, 0).copy()
        k = np.stack(
            [
                k_t[:, start:end, 0, slot].T
                for slot, (start, end) in enumerate(ranges)
            ]
        )
        v = np.stack(
            [
                v_t[:, start:end, 0, slot].T
                for slot, (start, end) in enumerate(ranges)
            ]
        )
        expected = out_t[:, :, 0, :].transpose(1, 2, 0).copy()
        valid_keys = None
        ref_keys = keys

    qb = q.astype(bfloat16)
    kb = k.astype(bfloat16)
    vb = v.astype(bfloat16)
    data = probe.pack(
        qb, kb, vb, head_dim, args.tile_keys, valid_keys=valid_keys
    )
    vector_exp = not args.scalar_exp and args.tile_keys == 16
    precise = not vector_exp

    expected_bf = np.stack(
        [
            np.stack(
                [
                    softmax_reference(
                        qb[head, slot], kb[slot, :ref_keys],
                        vb[slot, :ref_keys], scale
                    )
                    for slot in range(probe.ROWS)
                ]
            )
            for head in range(probe.HEADS)
        ]
    ).astype(np.float32)

    if not common.npu_available():
        raise SystemExit("no NPU device available")
    program = probe.build_program(
        data["part_tiles"],
        rounds=1,
        reclaim_bds=True,
        head_dim=head_dim,
        tile_keys=args.tile_keys,
        precise=precise,
        vector_exp=vector_exp,
        scale=scale,
    )
    from aie import iron
    from aie.utils.benchmark import run_iters

    out = iron.zeros((probe.HEADS * probe.ROWS * head_dim,), dtype=bfloat16)
    args_in = [
        iron.tensor(data["q_cols"], dtype=bfloat16),
        iron.tensor(data["kv_cols"], dtype=bfloat16),
        out,
    ]
    bench = run_iters(program, *args_in, warmup=1, iters=1)
    actual = np.asarray(out, dtype=np.float32).reshape(
        probe.HEADS, probe.ROWS, head_dim
    )

    tolerance = max(1e-3, 1e-2 * float(np.max(np.abs(expected))))
    expected_round = expected.astype(bfloat16).astype(np.float32)
    err_op = np.abs(actual - expected)
    err_round = np.abs(actual - expected_round)
    err_bf = np.abs(actual - expected_bf)
    err_input = np.abs(expected_bf - expected)
    print(
        f"dump {meta['name']}: head_dim {head_dim}, keys {keys}, "
        f"scale {scale:g}, "
        f"op {meta['params'][1]:g}/{meta['params'][2]:g} bias/softcap"
    )
    print(
        f"input bf16 vs op: max {err_input.max():.6f} "
        f"(F16->bf16 quantization)"
    )
    print(
        f"npu vs bf16 ref: max {err_bf.max():.6f}, "
        f"ratio {err_bf.max() / tolerance:.3f}"
    )
    print(
        f"npu vs CPU op:   max {err_op.max():.6f}, "
        f"ratio {err_op.max() / tolerance:.3f}, tolerance {tolerance:.6f}"
    )
    print(
        f"npu vs bf16(op): max {err_round.max():.6f}, "
        f"ratio {err_round.max() / tolerance:.3f} "
        f"(the production matmul input is bf16)"
    )
    per_head = err_op.reshape(probe.HEADS, -1).max(axis=1)
    per_slot = err_op.transpose(1, 0, 2).reshape(probe.ROWS, -1).max(axis=1)
    print("per-head max:", np.round(per_head, 5).tolist())
    print("per-slot max:", np.round(per_slot, 5).tolist())
    if not bench.npu:
        print(f"dispatch: {bench.dispatch.median_us:.1f} us")
    else:
        print(f"npu: {bench.npu.median_us:.1f} us")
    if args.input_bf16:
        ok = err_bf.max() / tolerance <= 1.0
        label = "verified FLASH_ATTN_EXT node (bf16 inputs)"
    else:
        ok = err_op.max() / tolerance <= 1.0
        label = "verified FLASH_ATTN_EXT node"
    print(label if ok else "FAILED parity")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
