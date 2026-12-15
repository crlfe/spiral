"""Build the fixed next design and emit its command template.

The template is the full fixed topology: eight groups, four computes per
group, with runtime-patched config, split, broadcast and output addresses. The
compute program is a native Q4_0 or Q6_K transport tile.

Outputs, under ``--out`` (default ``src/next/build``):

- ``train_template.h``: the command chunks and host patch table.
- ``xclbin.txt``: the xclbin path for the generated design.

Build the default 8x4 design, or a smaller bring-up shape:

    python src/next/build.py
    python src/next/build.py --format q6_k --groups 1 --computes 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from aie import iron
from aie.dialects import arith
from aie.dialects._arith_enum_gen import CmpIPredicate
from aie.helpers.taplib import TensorAccessPattern
from aie.ir import IndexType, IntegerType
from aie.iron.controlflow import else_, if_, range_ as iron_range_

HERE = Path(__file__).resolve().parent
NPU_DIR = HERE / "npu"
SRC_ROOT = HERE.parent
if str(NPU_DIR) not in sys.path:
    sys.path.insert(0, str(NPU_DIR))

from command import (  # noqa: E402
    assemble,
    patches,
    split_stream,
    write_header,
)
from design import (  # noqa: E402
    ComputeContext,
    ControlContext,
    Design,
    DesignConfig,
)

MAX_WAVES = 16
CONFIG_LEN = 32
Q4_0_TILE_SOURCE = NPU_DIR / "q4_0_tile.aie.cc"
Q6_K_TILE_SOURCE = NPU_DIR / "q6_k_tile.aie.cc"
Q4_0_HEADERS = [
    SRC_ROOT / "quants/q4_0/layout.h",
    SRC_ROOT / "quants/q4_0/unpack.aie.h",
    SRC_ROOT / "quants/q4_0/mmul.aie.h",
    SRC_ROOT / "quants/common/mmul.aie.h",
    SRC_ROOT / "quants/common/scale.aie.h",
    SRC_ROOT / "quants/common/tile.h",
]
Q6_K_HEADERS = [
    SRC_ROOT / "quants/q6_k/layout.h",
    SRC_ROOT / "quants/q6_k/unpack.aie.h",
    SRC_ROOT / "quants/q6_k/mmul.aie.h",
    SRC_ROOT / "quants/common/q6_scale.aie.h",
    SRC_ROOT / "quants/common/mmul.aie.h",
    SRC_ROOT / "quants/common/scale.aie.h",
    SRC_ROOT / "quants/common/tile.h",
]
FORMATS = {
    "q4_0": {
        "code": 2,
        "tile_rows": 64,
        "source": Q4_0_TILE_SOURCE,
        "headers": Q4_0_HEADERS,
        "split_bytes": 576,
        "bcast_bytes": 512,
    },
    "q6_k": {
        "code": 14,
        "tile_rows": 256,
        "source": Q6_K_TILE_SOURCE,
        "headers": Q6_K_HEADERS,
        "split_bytes": 3392,
        "bcast_bytes": 2048,
    },
    "mixed": {
        "code": 0,
        "tile_rows": 0,
        "source": None,
        "headers": Q4_0_HEADERS + Q6_K_HEADERS,
        "split_bytes": 3392,
        "bcast_bytes": 2048,
    },
}


def build(
    groups: int,
    computes: int,
    bands: int,
    max_col_tiles: int,
    tiles_per_object: int,
    format: str,
    broadcast_all: bool = False,
    wave_rows: int = 0,
    early_return: bool = False,
):
    spec = FORMATS[format]
    if bands < 2 or bands % 2 != 0:
        raise ValueError("bands must be an even number >= 2")
    if max_col_tiles == 1 and tiles_per_object != 1:
        raise ValueError("max_col_tiles=1 requires tiles_per_object=1")
    if tiles_per_object < 1 or tiles_per_object > max_col_tiles:
        raise ValueError("tiles_per_object must be in 1..max_col_tiles")
    if max_col_tiles % tiles_per_object != 0:
        raise ValueError("max_col_tiles must be a multiple of tiles_per_object")
    if format == "mixed" and max_col_tiles == 1:
        raise ValueError("mixed format requires max_col_tiles > 1")
    if wave_rows <= 0:
        wave_rows = spec["tile_rows"] if format != "mixed" else 256
    if wave_rows % 8 != 0:
        raise ValueError("wave_rows must be a multiple of 8")
    if format == "q4_0" and wave_rows % 64 != 0:
        raise ValueError("q4_0 wave_rows must be a multiple of 64")
    if format == "q6_k" and wave_rows % 256 != 0:
        raise ValueError("q6_k wave_rows must be a multiple of 256")
    if format == "mixed" and wave_rows % 256 != 0:
        raise ValueError("mixed wave_rows must be a multiple of 256")
    config = DesignConfig(
        groups=groups,
        computes_per_group=computes,
        ring_slots=bands,
        input_bcast_bytes=wave_rows * 8,
        input_split_bytes=spec["split_bytes"] * tiles_per_object,
        output_bytes=max_col_tiles * 128,
        accum_bytes=bands * max_col_tiles * 256,
        config_bytes=CONFIG_LEN * 4,
    )
    bc_w = config.input_bcast_words
    sp_w = config.input_split_words
    out_w = config.output_words
    split_words = groups * MAX_WAVES * bands * max_col_tiles * computes * sp_w
    buf_words = groups * MAX_WAVES * bands * computes * out_w
    config_words = groups * MAX_WAVES * bc_w

    design = Design(config)

    def make_kernel(name: str, source: Path):
        kernel_flags = []
        if early_return:
            kernel_flags.append("-DNEXT_EARLY_RETURN=1")
        if name == "q4_0_tile" and format == "mixed":
            kernel_flags.append("-DNEXT_GROUP_Q4=0")
        return iron.ExternalFunction(
            name,
            arg_types=[
                np.ndarray[(sp_w,), np.dtype[np.int32]],
                np.ndarray[(bc_w,), np.dtype[np.int32]],
                np.ndarray[(CONFIG_LEN,), np.dtype[np.int32]],
                np.ndarray[(CONFIG_LEN,), np.dtype[np.int32]],
                np.ndarray[(bands * max_col_tiles * 64,), np.dtype[np.float32]],
                np.int32,
                np.int32,
                np.int32,
                np.int32,
                np.int32,
                np.int32,
                np.ndarray[(out_w,), np.dtype[np.int32]],
            ],
            include_dirs=[str(SRC_ROOT)],
            source_file=str(source),
            compile_flags=kernel_flags or None,
        )

    if format == "mixed":
        kernels = [
            make_kernel("q4_0_tile", Q4_0_TILE_SOURCE),
            make_kernel("q6_k_tile", Q6_K_TILE_SOURCE),
        ]
    elif format == "q4_0":
        kernels = [make_kernel("q4_0_tile", Q4_0_TILE_SOURCE)]
    else:
        kernels = [make_kernel("q6_k_tile", Q6_K_TILE_SOURCE)]

    config_kernel = iron.ExternalFunction(
        "next_config_copy",
        arg_types=[
            np.ndarray[(bc_w,), np.dtype[np.int32]],
            np.ndarray[(CONFIG_LEN,), np.dtype[np.int32]],
        ],
        include_dirs=[str(SRC_ROOT)],
        source_string=f"""
#include <aie_api/aie.hpp>
#include <stdint.h>
extern "C" void next_config_copy(const int32_t* src, int32_t* dst) {{
  const int32_t group = static_cast<int32_t>(aie::tile::current().id().col);
  dst[0] = src[0];
  dst[1] = src[1];
  dst[2] = src[18 + group];
  dst[3] = src[3];
  dst[4] = src[4];
  dst[5] = src[26 + group];
  dst[6] = src[6];
  dst[12] = src[12];
  dst[13] = src[13];
  dst[14] = src[14];
  dst[15] = src[15];
  dst[16] = src[16];
  dst[17] = src[17];
}}
""",
    )

    def compute(ctx: ComputeContext, split_receive, config_copy,
                kernel0, kernel1=None):
        config_obj = ctx.input_bcast[0]
        config_obj.cons.acquire(1)
        config_copy(config_obj.buf, ctx.config)
        config_obj.prod.release(1)

        index_ty = IndexType.get()
        i32 = IntegerType.get_signless(32)
        zero_i32 = arith.constant(i32, 0)
        one_i32 = arith.constant(i32, 1)
        two_i32 = arith.constant(i32, 2)

        def invoke(kernel, packed, act_buf, band, first, tiles, out,
                   k_index, clear, write):
            kernel(
                packed,
                act_buf,
                ctx.config,
                ctx.config,
                ctx.accum,
                band * max_col_tiles + first,
                first,
                tiles,
                k_index,
                clear,
                write,
                out,
            )

        def invoke_any(packed, act_buf, band, first, tiles, out,
                       k_index, clear, write):
            if format == "mixed":
                fmt_value = ctx.config[0]
                two = arith.constant(i32, 2)
                with if_(arith.cmpi(CmpIPredicate.eq, fmt_value, two)) as branch:
                    invoke(kernel0, packed, act_buf, band, first, tiles, out,
                           k_index, clear, write)
                with else_(branch):
                    invoke(kernel1, packed, act_buf, band, first, tiles, out,
                           k_index, clear, write)
            else:
                invoke(kernel0, packed, act_buf, band, first, tiles, out,
                       k_index, clear, write)

        if max_col_tiles == 1:
            act = ctx.input_bcast[1]
            act.cons.acquire(1)
            k_zero = zero_i32
            clear = ctx.config[1]
            legacy_write = arith.select(
                arith.cmpi(CmpIPredicate.eq, ctx.config[15], zero_i32),
                one_i32,
                ctx.config[12],
            )
            for pair in range(0, bands, 2):
                split_receive.start(0, sp_w)
                split_receive.start(1, sp_w)
                splits = (split_receive.take(0), split_receive.take(1))
                for offset in range(2):
                    band = pair + offset
                    out = ctx.output[band]
                    out.prod.acquire(1)
                    invoke_any(splits[offset], act.buf, band, 0, 1, out.buf,
                               k_zero, clear, legacy_write)
                    out.cons.release(1)
                split_receive.release(1)
                split_receive.release(0)
            act.prod.release(1)
        else:
            col_tiles = ctx.config[2]
            raw_max_obj = ctx.config[3]
            raw_k_per_obj = ctx.config[13]
            raw_k_total = ctx.config[16]
            raw_n_blocks = ctx.config[14]
            k_per_obj = arith.select(
                arith.cmpi(CmpIPredicate.sgt, raw_k_per_obj, zero_i32),
                raw_k_per_obj,
                one_i32,
            )
            k_total = arith.select(
                arith.cmpi(CmpIPredicate.sgt, raw_k_total, zero_i32),
                raw_k_total,
                one_i32,
            )
            n_blocks = arith.select(
                arith.cmpi(CmpIPredicate.sgt, raw_n_blocks, zero_i32),
                raw_n_blocks,
                one_i32,
            )
            raw_tile_words = ctx.config[4]
            max_obj_tiles = arith.select(
                arith.cmpi(CmpIPredicate.sgt, raw_max_obj, zero_i32),
                raw_max_obj,
                one_i32,
            )
            tile_words = arith.select(
                arith.cmpi(CmpIPredicate.sgt, raw_tile_words, zero_i32),
                raw_tile_words,
                one_i32,
            )
            object_count = arith.select(
                arith.cmpi(CmpIPredicate.sgt, col_tiles, zero_i32),
                arith.divui(
                    arith.addi(col_tiles,
                               arith.subi(max_obj_tiles, one_i32)),
                    max_obj_tiles,
                ),
                zero_i32,
            )
            clear_base = ctx.config[1]
            write_base = ctx.config[12]
            gate = ctx.config[15]
            last_k_total = arith.subi(k_total, one_i32)

            def object_params(object_index):
                first_col_tile = arith.muli(object_index, max_obj_tiles)
                remaining = arith.subi(col_tiles, first_col_tile)
                live = arith.select(
                    arith.cmpi(CmpIPredicate.slt, remaining, max_obj_tiles),
                    remaining,
                    max_obj_tiles,
                )
                words = arith.muli(live, tile_words)
                return first_col_tile, live, words

            def process_object(packed, act_buf, band, first_col_tile, live,
                               out_buf, k_index, clear, write):
                invoke_any(packed, act_buf, band, first_col_tile, live,
                           out_buf, k_index, clear, write)

            def process_block(block_i, act_buf):
                k_start = arith.muli(block_i, k_per_obj)
                remaining = arith.subi(k_total, k_start)
                k_this = arith.select(
                    arith.cmpi(CmpIPredicate.slt, remaining, k_per_obj),
                    remaining,
                    k_per_obj,
                )
                with if_(arith.cmpi(CmpIPredicate.sgt, k_this, zero_i32)):
                    with if_(arith.cmpi(CmpIPredicate.sgt, object_count, zero_i32)):
                        for k_local in iron_range_(k_this):
                            k_i = arith.index_cast(i32, k_local)
                            global_k = arith.addi(k_start, k_i)
                            clear = arith.select(
                                arith.cmpi(CmpIPredicate.eq, global_k, zero_i32),
                                clear_base,
                                zero_i32,
                            )
                            write_gated = arith.select(
                                arith.cmpi(CmpIPredicate.eq, global_k,
                                           last_k_total),
                                write_base,
                                zero_i32,
                            )
                            write = arith.select(
                                arith.cmpi(CmpIPredicate.eq, gate, zero_i32),
                                one_i32,
                                write_gated,
                            )
                            for band in range(bands):
                                out_buf = ctx.output[band].buf
                                for pair in iron_range_(object_count // 2):
                                    p2 = arith.muli(
                                        arith.index_cast(i32, pair), two_i32
                                    )
                                    first2, live2, words2 = object_params(p2)
                                    p3 = arith.addi(p2, one_i32)
                                    first3, live3, words3 = object_params(p3)
                                    split_receive.start(0, words2)
                                    split_receive.start(1, words3)
                                    packed0 = split_receive.take(0)
                                    process_object(packed0, act_buf, band,
                                                   first2, live2, out_buf,
                                                   k_i, clear, write)
                                    split_receive.release(0)
                                    packed1 = split_receive.take(1)
                                    process_object(packed1, act_buf, band,
                                                   first3, live3, out_buf,
                                                   k_i, clear, write)
                                    split_receive.release(1)
                                with if_(
                                    arith.cmpi(
                                        CmpIPredicate.eq,
                                        arith.remui(object_count, two_i32),
                                        one_i32,
                                    )
                                ):
                                    last_obj = arith.subi(object_count, one_i32)
                                    first_last, live_last, words_last = (
                                        object_params(last_obj)
                                    )
                                    split_receive.start(0, words_last)
                                    packed = split_receive.take(0)
                                    process_object(packed, act_buf, band,
                                                   first_last, live_last,
                                                   out_buf, k_i, clear, write)
                                    split_receive.release(0)

            def consume_activation_blocks():
                with if_(arith.cmpi(CmpIPredicate.sgt, n_blocks, zero_i32)):
                    for pair in iron_range_(n_blocks // 2):
                        b0 = arith.muli(arith.index_cast(i32, pair), two_i32)
                        slot1 = ctx.input_bcast[1]
                        slot1.cons.acquire(1)
                        process_block(b0, slot1.buf)
                        slot1.prod.release(1)
                        slot0 = ctx.input_bcast[0]
                        slot0.cons.acquire(1)
                        process_block(arith.addi(b0, one_i32), slot0.buf)
                        slot0.prod.release(1)
                    with if_(
                        arith.cmpi(
                            CmpIPredicate.eq,
                            arith.remui(n_blocks, two_i32),
                            one_i32,
                        )
                    ):
                        last_block = arith.subi(n_blocks, one_i32)
                        slot1 = ctx.input_bcast[1]
                        slot1.cons.acquire(1)
                        process_block(last_block, slot1.buf)
                        slot1.prod.release(1)
                    with if_(arith.cmpi(CmpIPredicate.ne, ctx.config[17], zero_i32)):
                        pad_slot = ctx.input_bcast[1]
                        pad_slot.cons.acquire(1)
                        pad_slot.prod.release(1)

            active = arith.cmpi(CmpIPredicate.sgt, col_tiles, zero_i32)
            with if_(active):
                for band in range(bands):
                    ctx.output[band].prod.acquire(1)
            consume_activation_blocks()
            with if_(active):
                with if_(arith.cmpi(CmpIPredicate.ne, ctx.config[6], zero_i32)):
                    tail_words = ctx.config[5]
                    with if_(arith.cmpi(CmpIPredicate.sgt, tail_words, zero_i32)):
                        split_receive.start(0, tail_words)
                        tail_packed = split_receive.take(0)
                        split_receive.release(0)
                for band in range(bands):
                    ctx.output[band].cons.release(1)

    def control(ctx: ControlContext, buf, split, config):
        split_task = iron.TaskGroup()
        for g in range(groups):
            ctx.groups[g].input_split.fill(
                split,
                tap=TensorAccessPattern(
                    [split_words],
                    g * bands * max_col_tiles * computes * sp_w,
                    [bands * max_col_tiles * computes * sp_w],
                    [1],
                ),
                group=split_task,
                wait=True,
            )

        task = iron.TaskGroup()
        if broadcast_all:
            ctx.broadcast_all.fill(
                config,
                tap=TensorAccessPattern(
                    [config_words],
                    0,
                    [bc_w],
                    [1],
                ),
                group=task,
                wait=True,
            )
            ctx.broadcast_all.fill(
                buf,
                tap=TensorAccessPattern(
                    [buf_words],
                    0,
                    [bc_w],
                    [1],
                ),
                group=task,
                wait=True,
            )
        else:
            for g in range(groups):
                ctx.groups[g].input_bcast.fill(
                    config,
                    tap=TensorAccessPattern(
                        [config_words],
                        g * bc_w,
                        [bc_w],
                        [1],
                    ),
                    group=task,
                    wait=True,
                )
                ctx.groups[g].input_bcast.fill(
                    buf,
                    tap=TensorAccessPattern(
                        [buf_words],
                        g * bc_w,
                        [bc_w],
                        [1],
                    ),
                    group=task,
                    wait=True,
                )
                ctx.groups[g].output.drain(
                    buf,
                    tap=TensorAccessPattern(
                        [buf_words],
                        g * bands * computes * out_w,
                        [bands * computes * out_w],
                        [1],
                    ),
                    group=task,
                    wait=True,
                )
        if broadcast_all:
            for g in range(groups):
                ctx.groups[g].output.drain(
                    buf,
                    tap=TensorAccessPattern(
                        [buf_words],
                        g * bands * computes * out_w,
                        [bands * computes * out_w],
                        [1],
                    ),
                    group=task,
                    wait=True,
                )
        task.finish()
        split_task.finish()

    return design.build(
        control,
        [
            np.ndarray[(buf_words,), np.dtype[np.int32]],
            np.ndarray[(split_words,), np.dtype[np.int32]],
            np.ndarray[(config_words,), np.dtype[np.int32]],
        ],
        compute,
        [config_kernel, *kernels],
    )


@iron.jit(
    source_files=[
        str(Q4_0_TILE_SOURCE),
        str(Q6_K_TILE_SOURCE),
        *Q4_0_HEADERS,
        *Q6_K_HEADERS,
    ]
)
def train_tile(
    buf: iron.InOut,
    split: iron.In,
    config: iron.In,
    *,
    groups: iron.CompileTime[int] = 8,
    computes: iron.CompileTime[int] = 4,
    bands: iron.CompileTime[int] = 2,
    max_col_tiles: iron.CompileTime[int] = 1,
    tiles_per_object: iron.CompileTime[int] = 1,
    format: iron.CompileTime[str] = "q4_0",
    broadcast_all: iron.CompileTime[int] = 0,
    wave_rows: iron.CompileTime[int] = 0,
    early_return: iron.CompileTime[int] = 0,
):
    return build(
        groups, computes, bands, max_col_tiles, tiles_per_object, format,
        bool(broadcast_all), wave_rows, bool(early_return)
    )


def emit(
    out: Path,
    groups: int,
    computes: int,
    bands: int,
    max_col_tiles: int,
    tiles_per_object: int,
    format: str,
    broadcast_all: bool = False,
    wave_rows: int = 0,
    early_return: bool = False,
) -> None:
    spec = train_tile.specialize(
        groups=groups, computes=computes, bands=bands,
        max_col_tiles=max_col_tiles, tiles_per_object=tiles_per_object,
        format=format, broadcast_all=int(broadcast_all),
        wave_rows=wave_rows, early_return=int(early_return)
    )
    xclbin, _ = spec.compile()
    words = train_tile.instructions(
        groups=groups, computes=computes, bands=bands,
        max_col_tiles=max_col_tiles, tiles_per_object=tiles_per_object,
        format=format, broadcast_all=int(broadcast_all), wave_rows=wave_rows,
        early_return=int(early_return)
    )

    gh, gp, gw, ge = split_stream(words)
    prelude_entries = patches(gp, "prelude")
    if broadcast_all:
        group_entries = patches(gw, "broadcast_all")
    else:
        group_entries = patches(gw, "group", ("config", "input", "out"))

    one = assemble(gh, [gp, gw, ge], [len(gp), len(gw), len(ge)])
    if not np.array_equal(one, words):
        raise RuntimeError("train rebuild is not exact")

    effective_wave_rows = wave_rows
    if effective_wave_rows <= 0:
        effective_wave_rows = (
            FORMATS[format]["tile_rows"] if format != "mixed" else 256
        )
    config = DesignConfig(
        groups=groups,
        computes_per_group=computes,
        ring_slots=bands,
        input_bcast_bytes=effective_wave_rows * 8,
        input_split_bytes=FORMATS[format]["split_bytes"] * tiles_per_object,
        output_bytes=max_col_tiles * 128,
        accum_bytes=bands * max_col_tiles * 256,
        config_bytes=CONFIG_LEN * 4,
    )
    out.mkdir(parents=True, exist_ok=True)
    chunks = (("prelude", gp), ("group", gw), ("epilogue", ge))
    table = {
        "layout": {
            "groups": groups,
            "computes": computes,
            "ring_slots": bands,
            "col_tiles": max_col_tiles,
            "tiles_per_object": tiles_per_object,
            "format_code": FORMATS[format]["code"],
            "tile_rows": FORMATS[format]["tile_rows"],
            "wave_rows": effective_wave_rows,
            "broadcast_all": int(broadcast_all),
            "max_waves": MAX_WAVES,
            "bc_w": config.input_bcast_words,
            "sp_w": config.input_split_words,
            "out_w": config.output_words,
            "buf_words": (
                groups
                * MAX_WAVES
                * bands
                * computes
                * config.output_words
            ),
            "split_words": (
                groups
                * MAX_WAVES
                * bands
                * max_col_tiles
                * computes
                * config.input_split_words
            ),
        },
        "header": [int(x) for x in gh],
        "chunks": {
            "prelude": {"ops": len(gp)},
            "group": {"ops": len(gw)},
            "all": {"ops": 0},
            "epilogue": {"ops": len(ge)},
        },
    }
    write_header(
        out / "train_template.h",
        "spiral::next::cmd",
        table,
        chunks,
        prelude_entries,
        group_entries,
        [],
    )
    (out / "xclbin.txt").write_text(str(xclbin) + "\n")
    print(f"wrote {out / 'train_template.h'}")
    print(f"wrote {out / 'xclbin.txt'} ({xclbin})")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, default=HERE / "build", help="output directory"
    )
    parser.add_argument("--groups", type=int, default=8)
    parser.add_argument("--computes", type=int, default=4)
    parser.add_argument("--bands", type=int, default=2)
    parser.add_argument("--max-col-tiles", type=int, default=1)
    parser.add_argument("--tiles-per-object", type=int, default=1)
    parser.add_argument("--broadcast-all", action="store_true")
    parser.add_argument("--wave-rows", type=int, default=0)
    parser.add_argument("--early-return", action="store_true")
    parser.add_argument("--format", choices=sorted(FORMATS), default="q4_0")
    args = parser.parse_args(argv)
    emit(args.out, args.groups, args.computes, args.bands,
         args.max_col_tiles, args.tiles_per_object, args.format,
         args.broadcast_all, args.wave_rows, args.early_return)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
