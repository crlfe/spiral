"""Build the fixed next design and emit its command template.

The template is the full fixed topology: eight groups, four computes per
group, with runtime-patched config, split, broadcast and output addresses. The
compute program processes generic config-driven transport tiles for Q4_0,
Q6_K, or both formats.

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
from dataclasses import dataclass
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

# Per-compute config words after next_config_copy has selected this group's
# col_tiles and tail_words from the broadcast config object.
CFG_FORMAT = 0
CFG_CLEAR = 1
CFG_COL_TILES = 2
CFG_MAX_OBJECT_TILES = 3
CFG_TILE_WORDS = 4
CFG_SPLIT_WORDS = 5
CFG_FINAL_WAVE = 6
CFG_WRITE = 12
CFG_K_PER_OBJECT = 13
CFG_OBJECT_COUNT = 14
CFG_WRITE_GATE = 15
CFG_K_TOTAL = 16
CFG_PAD_OBJECTS = 17
CFG_GROUP_COL_TILES = 18
CFG_GROUP_TAIL_WORDS = 26

Q4_0_TILE_SOURCE = NPU_DIR / "q4_0_tile.aie.cc"
Q6_K_TILE_SOURCE = NPU_DIR / "q6_k_tile.aie.cc"
TILE_COMMON_HEADER = NPU_DIR / "tile_common.aie.h"
Q4_0_HEADERS = (
    TILE_COMMON_HEADER,
    SRC_ROOT / "quants/q4_0/layout.h",
    SRC_ROOT / "quants/q4_0/unpack.aie.h",
    SRC_ROOT / "quants/q4_0/mmul.aie.h",
    SRC_ROOT / "quants/common/mmul.aie.h",
    SRC_ROOT / "quants/common/scale.aie.h",
    SRC_ROOT / "quants/common/tile.h",
)
Q6_K_HEADERS = (
    TILE_COMMON_HEADER,
    SRC_ROOT / "quants/q6_k/layout.h",
    SRC_ROOT / "quants/q6_k/unpack.aie.h",
    SRC_ROOT / "quants/q6_k/mmul.aie.h",
    SRC_ROOT / "quants/common/q6_scale.aie.h",
    SRC_ROOT / "quants/common/mmul.aie.h",
    SRC_ROOT / "quants/common/scale.aie.h",
    SRC_ROOT / "quants/common/tile.h",
)


@dataclass(frozen=True)
class KernelSpec:
    name: str
    source: Path
    headers: tuple[Path, ...]
    flags: tuple[str, ...] = ()


Q4_0_KERNEL = KernelSpec("q4_0_tile", Q4_0_TILE_SOURCE, Q4_0_HEADERS)
Q6_K_KERNEL = KernelSpec("q6_k_tile", Q6_K_TILE_SOURCE, Q6_K_HEADERS)

FORMATS = {
    "q4_0": {
        "code": 2,
        "tile_rows": 64,
        "wave_rows": 64,
        "kernels": (Q4_0_KERNEL,),
    },
    "q6_k": {
        "code": 14,
        "tile_rows": 256,
        "wave_rows": 256,
        "kernels": (Q6_K_KERNEL,),
    },
    "mixed": {
        "code": 0,
        "tile_rows": 0,
        "wave_rows": 256,
        "kernels": (
            KernelSpec(
                "q4_0_tile",
                Q4_0_TILE_SOURCE,
                Q4_0_HEADERS,
                ("-DNEXT_GROUP_Q4=0",),
            ),
            Q6_K_KERNEL,
        ),
    },
}

# Unique source/header files needed by the JIT cache key.
JIT_FILES = tuple(
    dict.fromkeys(
        path
        for spec in FORMATS.values()
        for kernel in spec["kernels"]
        for path in (kernel.source, *kernel.headers)
    )
)


def make_layout(
    groups: int,
    computes: int,
    bands: int,
    max_col_tiles: int,
    format: str,
    wave_rows: int,
):
    """Return the format spec, design config, and resolved wave rows."""
    spec = FORMATS[format]
    if bands < 2 or bands % 2 != 0:
        raise ValueError("bands must be an even number >= 2")
    wave_rows = wave_rows or spec["wave_rows"]
    if wave_rows % spec["wave_rows"] != 0:
        raise ValueError(
            f"{format} wave_rows must be a multiple of {spec['wave_rows']}"
        )
    config = DesignConfig(
        groups=groups,
        computes_per_group=computes,
        ring_slots=bands,
        input_bcast_bytes=wave_rows * 8,
        output_bytes=max_col_tiles * 128,
        accum_bytes=bands * max_col_tiles * 256,
        config_bytes=CONFIG_LEN * 4,
    )
    return spec, config, wave_rows


def build(
    groups: int,
    computes: int,
    bands: int,
    max_col_tiles: int,
    format: str,
    broadcast_all: bool = False,
    wave_rows: int = 0,
    early_return: bool = False,
):
    spec, config, _ = make_layout(
        groups, computes, bands, max_col_tiles, format, wave_rows
    )
    bc_w = config.input_bcast_words
    sp_w = config.input_split_words
    out_w = config.output_words
    split_words = groups * MAX_WAVES * bands * max_col_tiles * computes * sp_w
    buf_words = groups * MAX_WAVES * bands * computes * out_w
    config_words = groups * MAX_WAVES * bc_w

    design = Design(config)

    def make_kernel(kernel: KernelSpec):
        kernel_flags = list(kernel.flags)
        if early_return:
            kernel_flags.append("-DNEXT_EARLY_RETURN=1")
        return iron.ExternalFunction(
            kernel.name,
            arg_types=[
                np.ndarray[(sp_w,), np.dtype[np.int32]],
                np.ndarray[(bc_w,), np.dtype[np.int32]],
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
            source_file=str(kernel.source),
            compile_flags=kernel_flags or None,
        )

    kernels = [make_kernel(kernel) for kernel in spec["kernels"]]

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
  dst[{CFG_FORMAT}] = src[{CFG_FORMAT}];
  dst[{CFG_CLEAR}] = src[{CFG_CLEAR}];
  dst[{CFG_COL_TILES}] = src[{CFG_GROUP_COL_TILES} + group];
  dst[{CFG_MAX_OBJECT_TILES}] = src[{CFG_MAX_OBJECT_TILES}];
  dst[{CFG_TILE_WORDS}] = src[{CFG_TILE_WORDS}];
  dst[{CFG_SPLIT_WORDS}] = src[{CFG_GROUP_TAIL_WORDS} + group];
  dst[{CFG_FINAL_WAVE}] = src[{CFG_FINAL_WAVE}];
  dst[{CFG_WRITE}] = src[{CFG_WRITE}];
  dst[{CFG_K_PER_OBJECT}] = src[{CFG_K_PER_OBJECT}];
  dst[{CFG_OBJECT_COUNT}] = src[{CFG_OBJECT_COUNT}];
  dst[{CFG_WRITE_GATE}] = src[{CFG_WRITE_GATE}];
  dst[{CFG_K_TOTAL}] = src[{CFG_K_TOTAL}];
  dst[{CFG_PAD_OBJECTS}] = src[{CFG_PAD_OBJECTS}];
}}
""",
    )

    def compute(ctx: ComputeContext, split_receive, config_copy,
                kernel0, kernel1=None):
        config_obj = ctx.input_bcast[0]
        config_obj.cons.acquire(1)
        config_copy(config_obj.buf, ctx.config)
        config_obj.prod.release(1)

        i32 = IntegerType.get_signless(32)
        zero_i32 = arith.constant(i32, 0)
        one_i32 = arith.constant(i32, 1)
        two_i32 = arith.constant(i32, 2)

        def positive_or_one(raw):
            return arith.select(
                arith.cmpi(CmpIPredicate.sgt, raw, zero_i32),
                raw,
                one_i32,
            )

        def invoke(kernel, packed, act_buf, band, first, tiles, out,
                   k_index, clear, write):
            kernel(
                packed,
                act_buf,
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
                fmt_value = ctx.config[CFG_FORMAT]
                with if_(
                    arith.cmpi(CmpIPredicate.eq, fmt_value, two_i32)
                ) as branch:
                    invoke(kernel0, packed, act_buf, band, first, tiles, out,
                           k_index, clear, write)
                with else_(branch):
                    invoke(kernel1, packed, act_buf, band, first, tiles, out,
                           k_index, clear, write)
            else:
                invoke(kernel0, packed, act_buf, band, first, tiles, out,
                       k_index, clear, write)

        col_tiles = ctx.config[CFG_COL_TILES]
        k_per_obj = positive_or_one(ctx.config[CFG_K_PER_OBJECT])
        k_total = positive_or_one(ctx.config[CFG_K_TOTAL])
        n_blocks = positive_or_one(ctx.config[CFG_OBJECT_COUNT])
        max_obj_tiles = positive_or_one(ctx.config[CFG_MAX_OBJECT_TILES])
        tile_words = positive_or_one(ctx.config[CFG_TILE_WORDS])
        object_count = arith.select(
            arith.cmpi(CmpIPredicate.sgt, col_tiles, zero_i32),
            arith.divui(
                arith.addi(
                    col_tiles,
                    arith.subi(max_obj_tiles, one_i32),
                ),
                max_obj_tiles,
            ),
            zero_i32,
        )
        clear_base = ctx.config[CFG_CLEAR]
        write_base = ctx.config[CFG_WRITE]
        gate = ctx.config[CFG_WRITE_GATE]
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
                                invoke_any(packed0, act_buf, band,
                                           first2, live2, out_buf,
                                           k_i, clear, write)
                                split_receive.release(0)
                                packed1 = split_receive.take(1)
                                invoke_any(packed1, act_buf, band,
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
                                invoke_any(packed, act_buf, band,
                                           first_last, live_last, out_buf,
                                           k_i, clear, write)
                                split_receive.release(0)

        def consume_activation_blocks():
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
            with if_(
                arith.cmpi(
                    CmpIPredicate.ne,
                    ctx.config[CFG_PAD_OBJECTS],
                    zero_i32,
                )
            ):
                pad_slot = ctx.input_bcast[1]
                pad_slot.cons.acquire(1)
                pad_slot.prod.release(1)

        active = arith.cmpi(CmpIPredicate.sgt, col_tiles, zero_i32)
        with if_(active):
            for band in range(bands):
                ctx.output[band].prod.acquire(1)
        consume_activation_blocks()
        with if_(active):
            with if_(
                arith.cmpi(
                    CmpIPredicate.ne,
                    ctx.config[CFG_FINAL_WAVE],
                    zero_i32,
                )
            ):
                tail_words = ctx.config[CFG_SPLIT_WORDS]
                with if_(arith.cmpi(CmpIPredicate.sgt, tail_words, zero_i32)):
                    split_receive.start(0, tail_words)
                    tail_packed = split_receive.take(0)
                    split_receive.release(0)
            for band in range(bands):
                ctx.output[band].cons.release(1)

    def control(ctx: ControlContext, buf, split, config):
        def tap(total: int, offset: int, length: int) -> TensorAccessPattern:
            return TensorAccessPattern([total], offset, [length], [1])

        def fill(target, source, total, offset, length, group):
            target.fill(
                source,
                tap=tap(total, offset, length),
                group=group,
                wait=True,
            )

        def drain(target, source, total, offset, length, group):
            target.drain(
                source,
                tap=tap(total, offset, length),
                group=group,
                wait=True,
            )

        split_stride = bands * max_col_tiles * computes * sp_w
        split_task = iron.TaskGroup()
        for g in range(groups):
            fill(
                ctx.groups[g].input_split,
                split,
                split_words,
                g * split_stride,
                split_stride,
                split_task,
            )

        task = iron.TaskGroup()
        if broadcast_all:
            fill(ctx.broadcast_all, config, config_words, 0, bc_w, task)
            fill(ctx.broadcast_all, buf, buf_words, 0, bc_w, task)

        out_stride = bands * computes * out_w
        for g in range(groups):
            if not broadcast_all:
                fill(
                    ctx.groups[g].input_bcast,
                    config,
                    config_words,
                    g * bc_w,
                    bc_w,
                    task,
                )
                fill(
                    ctx.groups[g].input_bcast,
                    buf,
                    buf_words,
                    g * bc_w,
                    bc_w,
                    task,
                )
            drain(
                ctx.groups[g].output,
                buf,
                buf_words,
                g * out_stride,
                out_stride,
                task,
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


@iron.jit(source_files=[str(path) for path in JIT_FILES])
def train_tile(
    buf: iron.InOut,
    split: iron.In,
    config: iron.In,
    *,
    groups: iron.CompileTime[int] = 8,
    computes: iron.CompileTime[int] = 4,
    bands: iron.CompileTime[int] = 2,
    max_col_tiles: iron.CompileTime[int] = 1,
    format: iron.CompileTime[str] = "q4_0",
    broadcast_all: iron.CompileTime[int] = 0,
    wave_rows: iron.CompileTime[int] = 0,
    early_return: iron.CompileTime[int] = 0,
):
    return build(
        groups, computes, bands, max_col_tiles, format,
        bool(broadcast_all), wave_rows, bool(early_return)
    )


def emit(
    out: Path,
    groups: int,
    computes: int,
    bands: int,
    max_col_tiles: int,
    format: str,
    broadcast_all: bool = False,
    wave_rows: int = 0,
    early_return: bool = False,
) -> None:
    spec, config, wave_rows = make_layout(
        groups, computes, bands, max_col_tiles, format, wave_rows
    )
    spec_obj = train_tile.specialize(
        groups=groups, computes=computes, bands=bands,
        max_col_tiles=max_col_tiles,
        format=format, broadcast_all=int(broadcast_all),
        wave_rows=wave_rows, early_return=int(early_return)
    )
    xclbin, _ = spec_obj.compile()
    words = train_tile.instructions(
        groups=groups, computes=computes, bands=bands,
        max_col_tiles=max_col_tiles,
        format=format, broadcast_all=int(broadcast_all),
        wave_rows=wave_rows, early_return=int(early_return)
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

    out.mkdir(parents=True, exist_ok=True)
    chunks = (("prelude", gp), ("group", gw), ("epilogue", ge))
    table = {
        "layout": {
            "groups": groups,
            "computes": computes,
            "ring_slots": bands,
            "col_tiles": max_col_tiles,
            "format_code": spec["code"],
            "tile_rows": spec["tile_rows"],
            "wave_rows": wave_rows,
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
    parser.add_argument("--broadcast-all", action="store_true")
    parser.add_argument("--wave-rows", type=int, default=0)
    parser.add_argument("--early-return", action="store_true")
    parser.add_argument("--format", choices=sorted(FORMATS), default="q4_0")
    args = parser.parse_args(argv)
    emit(args.out, args.groups, args.computes, args.bands,
         args.max_col_tiles, args.format,
         args.broadcast_all, args.wave_rows, args.early_return)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
