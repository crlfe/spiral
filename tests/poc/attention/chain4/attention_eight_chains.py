"""Eight-chain east-cascade attention for one layer.

Eight heads, one per chain. Each chain spans four columns in one compute row
(columns 0-3 or 4-7) and cascades its `(m,l,y)` state east. K/V key partitions
arrive through the eight column input streams, each broadcast down the four
compute rows, so the same partition feeds every head at that chain position.
Q is one broadcast stream per head.

The device kernels are the sibling one-chain kernels; this entry point changes
only the host topology and the number of live chains.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
ATTN = HERE.parent
COMMON = ATTN / "common"
SRC_ROOT = next(
    path for path in (HERE, *HERE.parents)
    if (path / "src" / "funcs" / "tests").is_dir()
)
FUNCS_TESTS = SRC_ROOT / "src" / "funcs" / "tests"
if str(FUNCS_TESTS) not in sys.path:
    sys.path.insert(0, str(FUNCS_TESTS))

import common  # noqa: E402

HEADS = 8
ROWS = 4
DEFAULT_HEAD_DIM = 512
COLUMNS = 8
CHAIN_LEN = 4
CORE_ROW0 = 2
TILE_KEYS = int(
    re.search(
        r"#define ATTN_TILE_KEYS (\d+)",
        (COMMON / "attention_common.aie.h").read_text(),
    ).group(1)
)
KERNEL_ZERO = COMMON / "attention_zero.aie.cc"
KERNEL_TILE_ROW = COMMON / "attention_tile_row.aie.cc"
KERNEL_FINISH = HERE / "chain4_finish.aie.cc"
KERNEL_READ_MODE = HERE / "chain4_read_mode.aie.cc"
KERNEL_STEP = HERE / "chain4_step.aie.cc"
KERNEL_WRITE = HERE / "chain4_write.aie.cc"
KERNEL_EXCHANGE = HERE / "chain4_exchange.aie.h"
KERNEL_COMMON = COMMON / "attention_common.aie.h"
COMPILE_FLAGS = ["-Rpass-missed=loop-unroll"]
MODE_FROM_LEFT = 1
MODE_TO_RIGHT = 2
MODE_WRITE = 4
CONFIG_MODES = [MODE_TO_RIGHT, MODE_FROM_LEFT | MODE_TO_RIGHT,
                MODE_FROM_LEFT | MODE_TO_RIGHT,
                MODE_FROM_LEFT | MODE_WRITE] * 2


def parse_args():
    parser = argparse.ArgumentParser(description="eight-chain attention layer")
    parser.add_argument("--keys", type=int, default=512)
    parser.add_argument("--window", type=int, default=0)
    parser.add_argument("--head-dim", type=int, default=DEFAULT_HEAD_DIM)
    parser.add_argument("--tile-keys", type=int, default=TILE_KEYS)
    parser.add_argument("--kv-l1-depth", type=int, default=0)
    parser.add_argument("--kv-l2-depth", type=int, default=2)
    parser.add_argument("--fast-accum", action="store_true")
    parser.add_argument("--scalar-exp", action="store_true")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--no-trace", action="store_true")
    parser.add_argument(
        "--no-compute",
        action="store_true",
        help="skip the attention tile calls for a wall-clock baseline",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=1,
        help="sequence rounds inside one dispatch",
    )
    parser.add_argument(
        "--sync-fills",
        action="store_true",
        help="wait for each fill; needed for many rounds",
    )
    parser.add_argument(
        "--reclaim-bds",
        action="store_true",
        help="let aiecc reuse runtime-sequence BD ids across rounds",
    )
    return parser.parse_args()


def reference(q, k, v, head_dim=DEFAULT_HEAD_DIM):
    scale = 1.0 / np.sqrt(head_dim)
    scores = q.astype(np.float32) @ k.astype(np.float32).T * scale
    scores -= scores.max(axis=1, keepdims=True)
    weights = np.exp(scores)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights @ v.astype(np.float32)


def chain_cell(head):
    """Return (tile row, base column) for a head's chain."""
    return CORE_ROW0 + head % ROWS, (head // ROWS) * CHAIN_LEN


def head_tap(head, head_dim=DEFAULT_HEAD_DIM):
    from aie.helpers.taplib import TensorAccessPattern

    return TensorAccessPattern(
        (HEADS * ROWS * head_dim,),
        head * ROWS * head_dim,
        [1, 1, 1, ROWS * head_dim],
        [ROWS * head_dim, 0, 0, 1],
    )


def out_side_tap(side, head_dim=DEFAULT_HEAD_DIM):
    from aie.helpers.taplib import TensorAccessPattern

    block = CHAIN_LEN * ROWS * head_dim
    return TensorAccessPattern(
        (HEADS * ROWS * head_dim,),
        side * block,
        [1, 1, 1, block],
        [block, 0, 0, 1],
    )


def config_tap(column):
    from aie.helpers.taplib import TensorAccessPattern

    return TensorAccessPattern(
        (COLUMNS,),
        column,
        [1, 1, 1, 1],
        [1, 0, 0, 1],
    )


def q_column_tap(column, head_dim=DEFAULT_HEAD_DIM):
    from aie.helpers.taplib import TensorAccessPattern

    block = CHAIN_LEN * ROWS * head_dim
    return TensorAccessPattern(
        (COLUMNS * block,),
        column * block,
        [1, 1, 1, block],
        [block, 0, 0, 1],
    )


def column_tap(
    column, part_tiles, tile_keys=TILE_KEYS, head_dim=DEFAULT_HEAD_DIM
):
    from aie.helpers.taplib import TensorAccessPattern

    obj = 2 * tile_keys * head_dim
    objects = 1 + ROWS * part_tiles
    elems = objects * obj
    return TensorAccessPattern(
        (COLUMNS * elems,),
        column * elems,
        [objects, 1, 1, obj],
        [obj, 0, 0, 1],
    )


def build_program(
    part_tiles,
    compute=True,
    rounds=1,
    sync_fills=False,
    reclaim_bds=False,
    head_dim=DEFAULT_HEAD_DIM,
    tile_keys=TILE_KEYS,
    precise=True,
    vector_exp=False,
    kv_l1_depth=0,
    kv_l2_depth=2,
    scale=None,
):
    import aie as aie_pkg
    from aie import iron
    from aie.dialects._aie_enum_gen import AIETileType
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

    q_ty = np.ndarray[(ROWS, head_dim), np.dtype[bfloat16]]
    group_q_ty = np.ndarray[
        (CHAIN_LEN * ROWS * head_dim,), np.dtype[bfloat16]
    ]
    q_pack_ty = np.ndarray[
        (COLUMNS * CHAIN_LEN * ROWS * head_dim,), np.dtype[bfloat16]
    ]
    out_buf_ty = np.ndarray[
        (HEADS * ROWS * head_dim,), np.dtype[bfloat16]
    ]
    group_out_ty = np.ndarray[
        (CHAIN_LEN * ROWS * head_dim,), np.dtype[bfloat16]
    ]
    kv_ty = np.ndarray[(2, tile_keys, head_dim), np.dtype[bfloat16]]
    kv_buf_ty = np.ndarray[
        (COLUMNS * (1 + ROWS * part_tiles) * 2 * tile_keys * head_dim,),
        np.dtype[bfloat16],
    ]
    config_ty = np.ndarray[(8,), np.dtype[np.int32]]
    state_ty = np.ndarray[(16 + ROWS * head_dim,), np.dtype[np.float32]]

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
            compile_flags=COMPILE_FLAGS
            + [
                "-DATTN_CHAIN_TRACE_BEGIN=1",
                f"-DATTN_HEAD_DIM={head_dim}",
                f"-DATTN_TILE_KEYS={tile_keys}",
            ],
        )
        tile_row = ExternalFunction(
            "attention_tile_row",
            arg_types=[q_ty, kv_ty, state_ty, np.int32, config_ty,
                       np.int32, np.int32],
            source_file=str(KERNEL_TILE_ROW),
            include_dirs=[str(COMMON), str(SRC_ROOT)],
            compile_flags=COMPILE_FLAGS
            + [
                "-DATTN_DISABLE_EVENTS=1",
                f"-DATTN_HEAD_DIM={head_dim}",
                f"-DATTN_TILE_KEYS={tile_keys}",
                f"-DATTN_PART_TILES={part_tiles}",
            ]
            + (["-DATTN_PRECISE_ACCUM=1"] if precise else [])
            + (["-DATTN_VECTOR_EXP=1"] if vector_exp else [])
            + ([f"-DATTN_SCALE={float(scale)!r}f"] if scale is not None else []),
        )
        finish = ExternalFunction(
            "chain4_finish",
            arg_types=[],
            source_file=str(KERNEL_FINISH),
            include_dirs=[str(HERE), str(COMMON), str(SRC_ROOT)],
            compile_flags=COMPILE_FLAGS + [f"-DATTN_HEAD_DIM={head_dim}"],
        )
        read_mode = ExternalFunction(
            "chain4_read_mode",
            arg_types=[kv_ty, config_ty],
            source_file=str(KERNEL_READ_MODE),
            include_dirs=[str(COMMON), str(SRC_ROOT)],
            compile_flags=COMPILE_FLAGS,
        )
        step = ExternalFunction(
            "chain4_step",
            arg_types=[state_ty, config_ty],
            source_file=str(KERNEL_STEP),
            include_dirs=[str(HERE), str(COMMON), str(SRC_ROOT)],
            compile_flags=COMPILE_FLAGS + [f"-DATTN_HEAD_DIM={head_dim}"],
        )
        write = ExternalFunction(
            "chain4_write",
            arg_types=[state_ty, q_ty],
            source_file=str(KERNEL_WRITE),
            include_dirs=[str(HERE), str(COMMON), str(SRC_ROOT)],
            compile_flags=COMPILE_FLAGS + [f"-DATTN_HEAD_DIM={head_dim}"],
        )

        mems = [
            Tile(col=col, row=1, tile_type=AIETileType.MemTile)
            for col in range(COLUMNS)
        ]
        # Q follows the mmul weight path: one group object per column, split
        # across the four compute rows.
        q_l2 = [
            ObjectFifo(group_q_ty, name=f"q{col}", depth=1)
            for col in range(COLUMNS)
        ]
        q_l1 = [
            q_l2[col]
            .cons(depth=1)
            .split(
                offsets=[row * ROWS * head_dim for row in range(ROWS)],
                tile=mems[col],
                obj_types=[q_ty] * ROWS,
                depths=[1] * ROWS,
                names=[f"q{col}_{row}" for row in range(ROWS)],
            )
            for col in range(COLUMNS)
        ]
        kv_bytes = 2 * tile_keys * head_dim * 2
        state_bytes = (16 + ROWS * head_dim) * 4
        q_bytes = ROWS * head_dim * 2
        auto_kv_l1_depth = (
            2 if 2 * kv_bytes + state_bytes + q_bytes + 8192 <= 65536 else 1
        )
        l1_depth = kv_l1_depth if kv_l1_depth else auto_kv_l1_depth
        kv_l2 = [
            ObjectFifo(kv_ty, name=f"kv{col}", depth=kv_l2_depth)
            for col in range(COLUMNS)
        ]
        kv_l1 = [
            kv_l2[col]
            .cons(depth=kv_l2_depth)
            .forward(
                tile=mems[col],
                obj_type=kv_ty,
                depth=l1_depth,
                name=f"kv{col}_l1",
            )
            for col in range(COLUMNS)
        ]
        out_l2 = [
            ObjectFifo(group_out_ty, name=f"out{side}", depth=1)
            for side in range(2)
        ]
        out_l1 = [
            out_l2[side]
            .prod()
            .join(
                offsets=[row * ROWS * head_dim for row in range(ROWS)],
                tile=mems[CHAIN_LEN - 1 + side * CHAIN_LEN],
                obj_types=[q_ty] * ROWS,
                depths=[1] * ROWS,
                names=[f"out{side}_{row}" for row in range(ROWS)],
            )
            for side in range(2)
        ]
        states = [
            Buffer(state_ty, name=f"state{head}_{pos}")
            for head in range(HEADS)
            for pos in range(CHAIN_LEN)
        ]
        mode_buffers = [
            Buffer(config_ty, name=f"mode{head}_{pos}")
            for head in range(HEADS)
            for pos in range(CHAIN_LEN)
        ]

        def local_body(q_cons, kv_cons, state, zero, tile_row, pos, mode_buf):
            q_buf = q_cons.acquire(1)
            zero(state)
            for slot in range_(ROWS):
                for tile in range_(part_tiles):
                    kv = kv_cons.acquire(1)
                    if compute:
                        tile_row(q_buf, kv, state, slot, mode_buf, pos, tile)
                    kv_cons.release(1)
            return q_buf

        def make_body(pos, writer):
            if writer:
                def body(q_cons, kv_cons, out_prod, mode_buf, state, zero,
                         tile_row, read_mode, step, write, finish):
                    cfg = kv_cons.acquire(1)
                    read_mode(cfg, mode_buf)
                    kv_cons.release(1)
                    q_buf = local_body(q_cons, kv_cons, state, zero,
                                       tile_row, pos, mode_buf)
                    step(state, mode_buf)
                    out_buf = out_prod.acquire(1)
                    write(state, out_buf)
                    out_prod.release(1)
                    finish()
                    q_cons.release(1)
            else:
                def body(q_cons, kv_cons, mode_buf, state, zero, tile_row,
                         read_mode, step, finish):
                    cfg = kv_cons.acquire(1)
                    read_mode(cfg, mode_buf)
                    kv_cons.release(1)
                    q_buf = local_body(q_cons, kv_cons, state, zero,
                                       tile_row, pos, mode_buf)
                    step(state, mode_buf)
                    finish()
                    q_cons.release(1)
            return body

        workers = [[None] * CHAIN_LEN for _ in range(HEADS)]
        for head in range(HEADS):
            row, base_col = chain_cell(head)
            for pos in range(CHAIN_LEN):
                col = base_col + pos
                q_row = row - CORE_ROW0
                writer = pos == CHAIN_LEN - 1
                if writer:
                    args = [
                        q_l1[col][q_row].cons(depth=1),
                        kv_l1[col].cons(depth=l1_depth),
                        out_l1[col // CHAIN_LEN][row - CORE_ROW0].prod(),
                        mode_buffers[head * CHAIN_LEN + pos],
                        states[head * CHAIN_LEN + pos],
                        zero,
                        tile_row,
                        read_mode,
                        step,
                        write,
                        finish,
                    ]
                    body = make_body(pos, True)
                else:
                    args = [
                        q_l1[col][q_row].cons(depth=1),
                        kv_l1[col].cons(depth=l1_depth),
                        mode_buffers[head * CHAIN_LEN + pos],
                        states[head * CHAIN_LEN + pos],
                        zero,
                        tile_row,
                        read_mode,
                        step,
                        finish,
                    ]
                    body = make_body(pos, False)
                # The trace overlay has only 32 packet IDs for the whole
                # device, so measure the chain start and end of each chain.
                traced = pos in (0, CHAIN_LEN - 1)
                workers[head][pos] = Worker(
                    body,
                    args,
                    tile=Tile(
                        col=col, row=row, tile_type=AIETileType.CoreTile
                    ),
                    while_true=trace_size == 0,
                    trace=1 if traced else None,
                    stack_size=8192,
                )
            for pos in range(CHAIN_LEN - 1):
                iron.CascadeFlow(
                    workers[head][pos], workers[head][pos + 1]
                )

        def sequence(
            q_buf,
            kv_buf,
            out_buf,
            qp0, qp1, qp2, qp3, qp4, qp5, qp6, qp7,
            kp0, kp1, kp2, kp3, kp4, kp5, kp6, kp7,
            oc0, oc1,
        ):
            q_prods = [qp0, qp1, qp2, qp3, qp4, qp5, qp6, qp7]
            kv_prods = [kp0, kp1, kp2, kp3, kp4, kp5, kp6, kp7]
            out_conss = [oc0, oc1]
            for _ in range(rounds):
                for col, prod in enumerate(q_prods):
                    prod.fill(
                        q_buf, tap=q_column_tap(col, head_dim), wait=sync_fills
                    )
                for col, prod in enumerate(kv_prods):
                    prod.fill(
                        kv_buf,
                        tap=column_tap(col, part_tiles, tile_keys, head_dim),
                        wait=sync_fills,
                    )
                for side, cons in enumerate(out_conss):
                    cons.drain(
                        out_buf, tap=out_side_tap(side, head_dim), wait=True
                    )

        runtime_args = [q_pack_ty, kv_buf_ty, out_buf_ty]
        runtime_args += [fifo.prod() for fifo in q_l2]
        runtime_args += [fifo.prod() for fifo in kv_l2]
        runtime_args += [fifo.cons() for fifo in out_l2]
        runtime = Runtime(sequence, runtime_args)
        flat_workers = [w for chain in workers for w in chain]
        program = Program(NPU2(), runtime, flat_workers)
        if trace_size > 0:
            from aie.utils.trace.events import CoreEvent

            traced_workers = [
                workers[head][pos]
                for head in range(HEADS)
                for pos in (0, CHAIN_LEN - 1)
            ]
            program.enable_trace(
                trace_size,
                workers=traced_workers,
                coretile_events=[
                    CoreEvent.INSTR_EVENT_0,
                    CoreEvent.INSTR_EVENT_1,
                ],
            )
        return program.resolve_program()

    return iron.jit(
        source_files=[
            str(KERNEL_ZERO),
            str(KERNEL_TILE_ROW),
            str(KERNEL_FINISH),
            str(KERNEL_READ_MODE),
            str(KERNEL_STEP),
            str(KERNEL_WRITE),
            str(KERNEL_COMMON),
            str(KERNEL_EXCHANGE),
        ],
        compile_flags=COMPILE_FLAGS,
        aiecc_flags=["--reclaim-runtime-bds"] if reclaim_bds else [],
    )(build)


def pack(q, k, v, head_dim=DEFAULT_HEAD_DIM, tile_keys=TILE_KEYS, window=0,
         valid_keys=None):
    """Pack one layer's q/k/v into the column input streams.

    q is `[HEADS, ROWS, head_dim]`; k and v are `[ROWS, keys, head_dim]`.
    A non-zero window keeps only the last `window` keys.  The return dict is
    the host side of `build_program`; `prepare` adds the synthetic reference.
    """
    keys = k.shape[1]
    effective = min(keys, window) if window > 0 else keys
    if effective <= 0 or effective % (CHAIN_LEN * tile_keys):
        raise SystemExit(
            f"effective keys must be a multiple of {CHAIN_LEN * tile_keys}"
        )
    part = effective // CHAIN_LEN
    if part % tile_keys:
        raise SystemExit(f"partition must be a multiple of {tile_keys}")
    part_tiles = part // tile_keys
    if valid_keys is None:
        valid_keys = [effective] * ROWS
    if len(valid_keys) != ROWS:
        raise SystemExit(f"valid_keys needs {ROWS} entries")
    if effective < keys:
        k = k[:, -effective:, :]
        v = v[:, -effective:, :]

    kv_parts = [[None] * CHAIN_LEN for _ in range(ROWS)]
    for slot in range(ROWS):
        for pos in range(CHAIN_LEN):
            start = pos * part
            kpart = k[slot, start : start + part]
            vpart = v[slot, start : start + part]
            kv_parts[slot][pos] = np.stack(
                [
                    kpart.reshape(part_tiles, tile_keys, head_dim),
                    vpart.reshape(part_tiles, tile_keys, head_dim),
                ],
                axis=1,
            ).reshape(-1)

    # Each column starts with a config prelude object (the mode word) and then
    # its key partition; the two column sets duplicate the partition.
    def config_object(mode):
        obj = np.zeros(2 * tile_keys * head_dim, dtype=bfloat16)
        words = obj.view(np.int32)
        words[0] = mode
        for i, count in enumerate(valid_keys):
            words[1 + i] = count
        return obj

    kv_cols = np.concatenate(
        [
            np.concatenate(
                [config_object(CONFIG_MODES[col])]
                + [kv_parts[slot][col % CHAIN_LEN] for slot in range(ROWS)]
            )
            for col in range(COLUMNS)
        ]
    )

    return {
        "keys": keys,
        "window": window,
        "effective": effective,
        "part": part,
        "part_tiles": part_tiles,
        "q": q,
        "k": k,
        "v": v,
        "q_cols": np.concatenate(
            [
                q[(col // CHAIN_LEN) * CHAIN_LEN + row].reshape(-1)
                for col in range(COLUMNS)
                for row in range(ROWS)
            ]
        ),
        "kv_cols": kv_cols,
    }


def prepare(
    keys, seed, window=0, head_dim=DEFAULT_HEAD_DIM, tile_keys=TILE_KEYS
):
    """Build the synthetic host inputs and reference for one layer."""
    rng = np.random.default_rng(seed)
    q = (
        rng.normal(0.0, 1.0, (HEADS, ROWS, head_dim))
        .astype(np.float32)
        .astype(bfloat16)
    )
    k = (
        rng.normal(0.0, 1.0, (ROWS, keys, head_dim))
        .astype(np.float32)
        .astype(bfloat16)
    )
    v = (
        rng.normal(0.0, 1.0, (ROWS, keys, head_dim))
        .astype(np.float32)
        .astype(bfloat16)
    )
    data = pack(q, k, v, head_dim, tile_keys, window)
    k = data["k"]
    v = data["v"]
    expected = np.stack(
        [
            np.stack(
                [
                    reference(
                        q[h][slot : slot + 1], k[slot], v[slot], head_dim
                    )[0]
                    for slot in range(ROWS)
                ]
            )
            for h in range(HEADS)
        ]
    )
    data["expected"] = expected
    data["tolerance"] = max(1e-3, 1e-2 * float(np.max(np.abs(expected))))
    return data


def main():
    args = parse_args()
    head_dim = args.head_dim
    tile_keys = args.tile_keys
    vector_exp = not args.scalar_exp
    if tile_keys != 16:
        # The vector softmax is a 16-key path; fall back to the precise
        # scalar path rather than the fast scalar approximation.
        vector_exp = False
    if args.no_compute and not args.no_trace:
        raise SystemExit("--no-compute requires --no-trace")
    data = prepare(
        args.keys, args.seed, args.window, head_dim, tile_keys
    )
    part = data["part"]
    part_tiles = data["part_tiles"]
    q = data["q"]
    kv_cols = data["kv_cols"]
    expected = data["expected"]
    tolerance = data["tolerance"]

    print(
        f"keys: {args.keys}, window: {args.window}, "
        f"effective: {data['effective']}, "
        f"partitions: {CHAIN_LEN} x {part}, "
        f"tiles/partition: {part_tiles}, heads: {HEADS}, "
        f"columns: {COLUMNS}, head_dim: {head_dim}, "
        f"tile_keys: {tile_keys}"
    )
    if not common.npu_available():
        print("ERROR: no NPU device available")
        return 1

    program = build_program(
        part_tiles,
        compute=not args.no_compute,
        rounds=args.rounds,
        sync_fills=args.sync_fills,
        reclaim_bds=args.reclaim_bds,
        head_dim=head_dim,
        tile_keys=tile_keys,
        precise=not (args.fast_accum or vector_exp),
        vector_exp=vector_exp,
        kv_l1_depth=args.kv_l1_depth,
        kv_l2_depth=args.kv_l2_depth,
    )
    from aie import iron

    out = iron.zeros((HEADS * ROWS * head_dim,), dtype=bfloat16)
    args_in = [
        iron.tensor(data["q_cols"], dtype=bfloat16),
        iron.tensor(kv_cols, dtype=bfloat16),
        out,
    ]
    intervals = {}
    kernel_dir = None
    try:
        if args.no_trace:
            from aie.utils.benchmark import run_iters

            bench = run_iters(
                program, *args_in, warmup=args.warmup, iters=args.iters
            )
            stats = bench.npu or bench.dispatch or bench.e2e
            source = (
                "npu" if bench.npu else "dispatch" if bench.dispatch else "e2e"
            )
        else:
            intervals, kernel_dir = common.run_traced(
                program, args_in, f"attention_eight_chains_{args.keys}"
            )
            elapsed = 0.0
    except common.NpuUnavailable as exc:
        print(f"ERROR: {exc}")
        return 1
    except Exception as exc:
        if common.is_device_error(exc):
            print(f"ERROR: {exc}")
            return 1
        raise

    if args.no_compute:
        print(
            f"{source}: median {stats.median_us:.1f} us, "
            f"min {stats.min_us:.1f} us, p95 {stats.p95_us:.1f} us, "
            f"n {stats.n}"
        )
        if bench.e2e is not stats:
            print(f"e2e: median {bench.e2e.median_us:.1f} us")
        print("no-compute baseline (output not checked)")
        return 0

    actual = np.asarray(out, dtype=np.float32).reshape(HEADS, ROWS, head_dim)
    error = np.abs(actual - expected)
    ratio = float(error.max()) / tolerance
    if args.no_trace:
        print(
            f"{source}: median {stats.median_us:.1f} us, "
            f"min {stats.min_us:.1f} us, p95 {stats.p95_us:.1f} us, "
            f"n {stats.n}"
        )
        if bench.e2e is not stats:
            print(f"e2e: median {bench.e2e.median_us:.1f} us")
        if bench.dispatch_overhead is not None:
            print(
                f"dispatch overhead: median "
                f"{bench.dispatch_overhead.median_us:.1f} us"
            )
    else:
        import statistics

        top = common.top_level_intervals(intervals)
        cycles = common.total_cycles(top)
        bodies = [
            interval["cycles"]
            for interval in top
            if interval["depth"] == 0
        ]
        merges = [
            interval["cycles"]
            for intervals_by_tile in intervals.values()
            for interval in intervals_by_tile
            if interval["depth"] == 1
        ]
        print(f"layer cycles: {cycles}")
        print(f"cycles/key: {cycles / args.keys:.3f}")
        print(
            f"workers: {len(top)}, body min/median/max: "
            f"{min(bodies)}/{int(statistics.median(bodies))}/{max(bodies)}"
        )
        if merges:
            print(
                f"merge min/median/max: "
                f"{min(merges)}/{int(statistics.median(merges))}/{max(merges)}"
            )
        common.print_program_size(kernel_dir)
    print(f"max abs error: {error.max():.6f}")
    print(f"worst tolerance ratio: {ratio:.3f}")
    if ratio <= 1.0:
        print("verified attention layer")
        return 0
    print("FAILED attention layer")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
