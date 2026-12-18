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
from ml_dtypes import bfloat16
from aie import iron
from aie.dialects import arith
from aie.dialects._arith_enum_gen import CmpIPredicate
from aie.dialects.scf import IfOp
from aie.dialects.scf import yield_ as scf_yield
from aie.helpers.taplib import TensorAccessPattern
from aie.ir import InsertionPoint, IntegerType
from aie.iron.controlflow import (
    else_,
    if_,
)
from aie.iron.controlflow import (
    range_ as iron_range_,
)
from aie.iron.controlflow import (
    yield_ as iron_yield,
)

HERE = Path(__file__).resolve().parent
NPU_DIR = HERE / "npu"
SRC_ROOT = HERE.parent
if str(NPU_DIR) not in sys.path:
    sys.path.insert(0, str(NPU_DIR))

from command import (  # noqa: E402
    assemble,
    patches,
    split_stream,
    split_stream_attention,
    write_header,
)
from design import (  # noqa: E402
    RING_SLOTS,
    ComputeContext,
    ControlContext,
    Design,
    DesignConfig,
)

MAX_WAVES = 16
CONFIG_LEN = 64

# Broadcast config object layout. The common fields occupy the first 16 words
# in the same order as the per-compute config so next_config_copy can copy
# them with one vector load/store. Per-group fields are arrays indexed by
# group and selected by next_config_copy.
SRC_FORMAT = 0
SRC_CLEAR = 1
SRC_FINAL_WAVE = 2
SRC_WRITE = 3
SRC_FULL_OBJECT_TILES = 4
SRC_FULL_OBJECT_WORDS = 5
SRC_K_PER_OBJECT = 6
SRC_BLOCK_COUNT = 7
SRC_BLOCK_PAIRS = 8
SRC_LAST_BLOCK_K = 10
SRC_LAST_K_TOTAL = 11
SRC_K_TOTAL = 12
SRC_GROUP_COL_TILES = 16
SRC_GROUP_TAIL_WORDS = 24
SRC_GROUP_OBJECT_COUNT = 32
SRC_GROUP_OBJECT_PAIRS = 40
SRC_GROUP_OBJECT_ODD = 48
SRC_GROUP_TAIL_OBJECT_FIRST = 56
SRC_GROUP_TAIL_OBJECT_TILES = 64
SRC_GROUP_TAIL_OBJECT_WORDS = 72
SRC_GROUP_ACTIVE_CHUNKS = 80

# Per-compute config words after next_config_copy has selected this group's
# schedule and split tail words. Words 0..15 are the copied common block.
CFG_FORMAT = 0
CFG_CLEAR = 1
CFG_FINAL_WAVE = 2
CFG_WRITE = 3
CFG_FULL_OBJECT_TILES = 4
CFG_FULL_OBJECT_WORDS = 5
CFG_K_PER_OBJECT = 6
CFG_BLOCK_COUNT = 7
CFG_BLOCK_PAIRS = 8
CFG_LAST_BLOCK_K = 10
CFG_LAST_K_TOTAL = 11
CFG_OBJECT_COUNT = 16
CFG_TOKEN_POSITION = 9
CFG_OBJECT_PAIRS = 17
CFG_OBJECT_ODD = 18
CFG_TAIL_OBJECT_FIRST = 19
CFG_TAIL_OBJECT_TILES = 20
CFG_TAIL_OBJECT_WORDS = 21
CFG_SPLIT_WORDS = 22
CFG_COL_TILES = 23
CFG_ACTIVE_CHUNKS = 24
CFG_EPILOGUE = 13
CFG_SOFTCAP = 14
CFG_SOFTINV = 15
CFG_ROWS = 25
CFG_CHAINED_INPUT = 26
CFG_MAX_ROWS = 27
CFG_OUTPUT_COL_TILES = 28
CFG_WAVE_ROWS = 29
CFG_MAX_COL_TILES = 30
CFG_OUTPUT_SLOT_TILES = 31
CFG_ATTN_HEAD_DIM = 32
CFG_ATTN_WINDOW = 33
CFG_ATTN_MAX_KEYS = 34
CFG_ATTN_CACHE_BASE = 35
CFG_ATTN_SCALE_BITS = 36
CFG_ATTN_Q_GAIN_BITS = 37
CFG_ATTN_K_GAIN_BITS = 38
CFG_ATTN_EPS_BITS = 39
CFG_ATTN_FLAGS = 40
CFG_ATTN_ROWS_PER_OBJ = 41
CFG_ATTN_INV_DIM_BITS = 42
CFG_WAVE_KIND = 43
CFG_ATTN_GROUP = 44
CFG_ATTN_COMPUTE = 45
CFG_ATTN_HEAD = 46
CFG_ATTN_CHAIN = 47
CFG_ATTN_KEYS = 48
CFG_ATTN_OBJECTS = 49
CFG_ATTN_TAIL_ROWS = 50
SRC_BATCH_ROWS = 88
SRC_CHAINED_INPUT = 89
SRC_OUTPUT_COL_TILES = 90
SRC_WAVE_ROWS = 91
SRC_MAX_COL_TILES = 92
SRC_ATTN_HEAD_DIM = 96
SRC_ATTN_WINDOW = 97
SRC_ATTN_MAX_KEYS = 98
SRC_ATTN_CACHE_BASE = 99
SRC_ATTN_SCALE_BITS = 100
SRC_ATTN_Q_GAIN_BITS = 101
SRC_ATTN_K_GAIN_BITS = 102
SRC_ATTN_EPS_BITS = 103
SRC_ATTN_FLAGS = 104
SRC_ATTN_ROWS_PER_OBJ = 105
SRC_ATTN_INV_DIM_BITS = 106
SRC_ATTN_KEYS = 107
SRC_ATTN_OBJECTS = 108
SRC_ATTN_TAIL_ROWS = 109
SRC_WAVE_KIND = 93
# Word 9 of the common block is free and copied verbatim by next_config_copy.
# Runner patches it per submit from HostBuffers.position for attention waves.
SRC_TOKEN_POSITION = 9

Q4_0_TILE_SOURCE = NPU_DIR / "q4_0_tile.aie.cc"
TILE_DISPATCH_SOURCE = NPU_DIR / "tile_dispatch.aie.cc"
Q6_K_TILE_SOURCE = NPU_DIR / "q6_k_tile.aie.cc"
STORE_TILE_SOURCE = NPU_DIR / "store_tile.aie.cc"
STORE_DISPATCH_SOURCE = NPU_DIR / "store_dispatch.aie.cc"
STORE_GEGLU_SOURCE = NPU_DIR / "store_geglu_tile.aie.cc"
STORE_SOFTCAP_SOURCE = NPU_DIR / "store_softcap_tile.aie.cc"
HEAD_PREPROCESS_SOURCE = NPU_DIR / "head_preprocess.aie.cc"
ATTENTION_STREAM_SOURCE = NPU_DIR / "attention_stream.aie.cc"
ATTENTION_WRITE_SOURCE = NPU_DIR / "attention_write.aie.cc"
ATTN_MAX_DIM = 512
ATTN_HEADS = 8
ATTN_RAW_ELEMS = (ATTN_HEADS + 2) * ATTN_MAX_DIM
ATTN_ROPE_ELEMS = ATTN_MAX_DIM
ATTN_Q_ELEMS = ATTN_HEADS * ATTN_MAX_DIM
ATTN_KV_ELEMS = 2 * ATTN_MAX_DIM
ATTN_RAW_OFF = 0
ATTN_ROPE_OFF = ATTN_RAW_ELEMS
ATTN_Q_OFF = ATTN_ROPE_OFF + ATTN_ROPE_ELEMS
ATTN_KV_OFF = ATTN_Q_OFF + ATTN_Q_ELEMS
ATTN_SCRATCH_ELEMS = ATTN_KV_OFF + ATTN_KV_ELEMS
ATTN_RAW_OFF_WORDS = ATTN_RAW_OFF // 2
ATTN_ROPE_OFF_WORDS = ATTN_ROPE_OFF // 2
ATTN_Q_OFF_WORDS = ATTN_Q_OFF // 2
ATTN_KV_OFF_WORDS = ATTN_KV_OFF // 2
CACHE_WORDS = 8 * 1024 * 1024  # persistent host cache BO capacity (32 MiB)
TILE_COMMON_HEADER = NPU_DIR / "tile_common.aie.h"
Q4_0_HEADERS = (
    TILE_COMMON_HEADER,
    NPU_DIR / "q4_0_mv.aie.h",
    SRC_ROOT / "quants/common/scale.aie.h",
)
Q6_K_HEADERS = (
    TILE_COMMON_HEADER,
    NPU_DIR / "q6_k_mv.aie.h",
    SRC_ROOT / "quants/q6_k/layout.h",
    SRC_ROOT / "quants/q6_k/unpack.aie.h",
    SRC_ROOT / "quants/common/q6_scale.aie.h",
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
STORE_TILE_HEADERS = (TILE_COMMON_HEADER,)

FORMATS = {
    "q4_0": {
        "code": 2,
        "tile_rows": 64,
        "wave_rows": 256,
        "kernels": (Q4_0_KERNEL,),
    },
    "q6_k": {
        "code": 14,
        "tile_rows": 256,
        "wave_rows": 1024,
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
        [
            STORE_TILE_SOURCE,
            STORE_DISPATCH_SOURCE,
            TILE_DISPATCH_SOURCE,
            STORE_GEGLU_SOURCE,
            STORE_SOFTCAP_SOURCE,
            HEAD_PREPROCESS_SOURCE,
            ATTENTION_STREAM_SOURCE,
            ATTENTION_WRITE_SOURCE,
            *STORE_TILE_HEADERS,
            *(
                path
                for spec in FORMATS.values()
                for kernel in spec["kernels"]
                for path in (kernel.source, *kernel.headers)
            ),
        ]
    )
)


@dataclass(frozen=True)
class Layout:
    spec: dict
    config: DesignConfig
    max_col_tiles: int
    wave_rows: int
    output_col_tiles: int
    batch_rows: int
    max_batch_rows: int
    input_value_budget: int
    output_tile_budget: int
    accum_tile_row_budget: int
    attention_ready: bool = False
    attn_scratch_bytes: int = 0


def make_layout(
    groups: int,
    computes: int,
    max_col_tiles: int,
    format: str,
    wave_rows: int,
    output_col_tiles: int = 0,
    batch_rows: int = 1,
    input_value_budget: int = 0,
    output_tile_budget: int = 0,
    accum_tile_row_budget: int = 0,
    max_batch_rows: int = 0,
):
    """Resolve physical buffer budgets and fallback geometry.

    The three budgets and max_batch_rows size the compiled buffers and define
    the planner's runtime geometry limits. Geometry arguments are only
    fallback defaults; when a budget is omitted it is derived from those
    fallback geometry values for backward compatibility.
    """
    spec = FORMATS[format]
    if max_col_tiles <= 0:
        raise ValueError("max_col_tiles must be positive")
    wave_rows = wave_rows or spec["wave_rows"]
    if wave_rows % spec["wave_rows"] != 0:
        raise ValueError(
            f"{format} wave_rows must be a multiple of {spec['wave_rows']}"
        )
    if output_col_tiles <= 0:
        output_col_tiles = max_col_tiles
    if max_col_tiles % output_col_tiles != 0:
        raise ValueError(
            "max_col_tiles must be divisible by output_col_tiles"
        )
    if max_batch_rows <= 0:
        max_batch_rows = batch_rows
    if max_batch_rows < 1 or max_batch_rows > 16:
        raise ValueError("max_batch_rows must be in 1..16")
    if batch_rows < 1 or batch_rows > max_batch_rows:
        raise ValueError("batch_rows must be in 1..max_batch_rows")
    if input_value_budget <= 0:
        input_value_budget = wave_rows * batch_rows
    if output_tile_budget <= 0:
        output_tile_budget = output_col_tiles * batch_rows
    if accum_tile_row_budget <= 0:
        accum_tile_row_budget = max_col_tiles * batch_rows
    if input_value_budget % 32 != 0:
        raise ValueError(
            "input_value_budget must be a multiple of 32 bf16 values"
        )
    if output_tile_budget % 2 != 0:
        raise ValueError("output_tile_budget must be a multiple of 2 tiles")
    if accum_tile_row_budget < 1:
        raise ValueError("accum_tile_row_budget must be positive")
    if wave_rows * batch_rows > input_value_budget:
        raise ValueError("fallback wave_rows * batch_rows exceeds input budget")
    if output_col_tiles * batch_rows > output_tile_budget:
        raise ValueError(
            "fallback output_col_tiles * batch_rows exceeds output budget"
        )
    if max_col_tiles * batch_rows > accum_tile_row_budget:
        raise ValueError(
            "fallback max_col_tiles * batch_rows exceeds accumulator budget"
        )
    bc_words = (input_value_budget * 2) // 4
    out_words = (output_tile_budget * 32) // 4
    attention_ready = (
        groups == 8
        and computes == 4
        and bc_words == computes * out_words
        and bc_words == 512
        and out_words == 128
    )
    attn_scratch_bytes = (
        ATTN_SCRATCH_ELEMS * 2 if attention_ready else 0
    )
    config = DesignConfig(
        groups=groups,
        computes_per_group=computes,
        input_bcast_bytes=input_value_budget * 2,
        output_bytes=output_tile_budget * 32,
        accum_bytes=RING_SLOTS * accum_tile_row_budget * 64,
        config_bytes=CONFIG_LEN * 4,
        attn_scratch_bytes=attn_scratch_bytes,
    )
    return Layout(
        spec=spec,
        config=config,
        max_col_tiles=max_col_tiles,
        wave_rows=wave_rows,
        output_col_tiles=output_col_tiles,
        batch_rows=batch_rows,
        max_batch_rows=max_batch_rows,
        input_value_budget=input_value_budget,
        output_tile_budget=output_tile_budget,
        accum_tile_row_budget=accum_tile_row_budget,
        attention_ready=attention_ready,
        attn_scratch_bytes=attn_scratch_bytes,
    )


def build(
    groups: int,
    computes: int,
    max_col_tiles: int,
    format: str,
    broadcast_all: bool = False,
    wave_rows: int = 0,
    early_return: bool = False,
    output_col_tiles: int = 0,
    batch_rows: int = 1,
    input_value_budget: int = 0,
    output_tile_budget: int = 0,
    accum_tile_row_budget: int = 0,
    max_batch_rows: int = 0,
):
    layout = make_layout(
        groups, computes, max_col_tiles, format, wave_rows, output_col_tiles,
        batch_rows, input_value_budget, output_tile_budget,
        accum_tile_row_budget, max_batch_rows
    )
    spec, config = layout.spec, layout.config
    max_col_tiles = layout.max_col_tiles
    wave_rows = layout.wave_rows
    output_col_tiles = layout.output_col_tiles
    max_batch_rows = layout.max_batch_rows
    output_tile_budget = layout.output_tile_budget
    accum_tile_row_budget = layout.accum_tile_row_budget
    output_chunks = max_col_tiles // output_col_tiles
    if broadcast_all and output_chunks != 1:
        raise ValueError("broadcast_all requires output_col_tiles == max_col_tiles")
    bc_w = config.input_bcast_words
    sp_w = config.input_split_words
    out_w = config.output_words
    split_words = groups * MAX_WAVES * RING_SLOTS * max_col_tiles * computes * sp_w
    buf_words = (
        groups * MAX_WAVES * RING_SLOTS * computes * out_w * output_chunks
    )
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
                np.ndarray[(RING_SLOTS * accum_tile_row_budget * 16,), np.dtype[np.float32]],
                np.int32,
                np.int32,
                np.int32,
                np.int32,
            ],
            include_dirs=[str(SRC_ROOT)],
            source_file=str(kernel.source),
            compile_flags=kernel_flags or None,
        )

    kernels = [make_kernel(kernel) for kernel in spec["kernels"]]
    if format == "mixed":
        kernels = [
            iron.ExternalFunction(
                "next_tile_dispatch",
                arg_types=[
                    np.ndarray[(sp_w,), np.dtype[np.int32]],
                    np.ndarray[(bc_w,), np.dtype[np.int32]],
                    np.ndarray[(CONFIG_LEN,), np.dtype[np.int32]],
                    np.ndarray[
                        (RING_SLOTS * accum_tile_row_budget * 16,),
                        np.dtype[np.float32],
                    ],
                    np.int32,
                    np.int32,
                    np.int32,
                    np.int32,
                ],
                include_dirs=[str(SRC_ROOT)],
                source_file=str(TILE_DISPATCH_SOURCE),
            )
        ]
    store_flags = ["-DNEXT_EARLY_RETURN=1"] if early_return else None
    store_kernel = iron.ExternalFunction(
        "next_store_dispatch",
        arg_types=[
            np.ndarray[(RING_SLOTS * accum_tile_row_budget * 16,), np.dtype[np.float32]],
            np.ndarray[(CONFIG_LEN,), np.dtype[np.int32]],
            np.int32,
            np.int32,
            np.ndarray[(out_w,), np.dtype[np.int32]],
        ],
        include_dirs=[str(SRC_ROOT)],
        source_file=str(STORE_DISPATCH_SOURCE),
        compile_flags=store_flags,
    )

    attention_ready = layout.attention_ready
    if attention_ready:
        scratch_elems = layout.attn_scratch_bytes // 2
        accum_elems = RING_SLOTS * accum_tile_row_budget * 16
        scratch_ty = np.ndarray[(scratch_elems,), np.dtype[bfloat16]]
        cfg_ty = np.ndarray[(CONFIG_LEN,), np.dtype[np.int32]]
        state_ty = np.ndarray[(accum_elems,), np.dtype[np.float32]]
        ring_ty = np.ndarray[(bc_w,), np.dtype[np.int32]]
        out_ty = np.ndarray[(out_w,), np.dtype[np.int32]]
        preprocess_kernel = iron.ExternalFunction(
            "decode_head_preprocess",
            arg_types=[
                scratch_ty,
                np.int32,
                np.int32,
                np.int32,
                np.int32,
                cfg_ty,
            ],
            include_dirs=[str(SRC_ROOT), str(NPU_DIR)],
            source_file=str(HEAD_PREPROCESS_SOURCE),
            compile_flags=[
                "-DATTN_PROD_SCRATCH=1",
                "-DATTN_CFG_HEAD_DIM=32",
                "-DATTN_CFG_INV_DIM=42",
                "-DATTN_CFG_Q_GAIN=37",
                "-DATTN_CFG_K_GAIN=38",
                "-DATTN_EPS=1.0e-6f",
            ],
        )
        attention_kernel = iron.ExternalFunction(
            "decode_stream_attention_state_op",
            arg_types=[
                scratch_ty,
                np.int32,
                ring_ty,
                state_ty,
                np.int32,
                np.int32,
                cfg_ty,
            ],
            include_dirs=[str(SRC_ROOT), str(NPU_DIR)],
            source_file=str(ATTENTION_STREAM_SOURCE),
            compile_flags=[
                "-DATTN_PROD_SCRATCH=1",
                "-DATTN_CFG_HEAD_DIM=32",
                "-DATTN_CFG_SCALE=36",
                "-DATTN_CFG_ROWS=41",
            ],
        )
        attention_write_kernel = iron.ExternalFunction(
            "decode_stream_attention_write",
            arg_types=[state_ty, scratch_ty, np.int32, cfg_ty],
            include_dirs=[str(SRC_ROOT), str(NPU_DIR)],
            source_file=str(ATTENTION_WRITE_SOURCE),
            compile_flags=[
                "-DATTN_CFG_HEAD_DIM=32",
            ],
        )

        def make_copy(name, src_type, dst_type):
            return iron.ExternalFunction(
                name,
                arg_types=[src_type, dst_type, np.int32, np.int32, np.int32],
                source_string=f"""
#include <stdint.h>
extern "C" void {name}(const void* src, void* dst, int32_t src_off,
                       int32_t dst_off, int32_t words) {{
  const uint32_t* s = reinterpret_cast<const uint32_t*>(src) + src_off;
  uint32_t* d = reinterpret_cast<uint32_t*>(dst) + dst_off;
  for (int32_t i = 0; i < words; ++i) d[i] = s[i];
}}
""",
            )

        copy_ring_to_scratch = make_copy(
            "next_copy_ring_to_scratch", ring_ty, scratch_ty
        )
        copy_scratch_to_ring = make_copy(
            "next_copy_scratch_to_ring", scratch_ty, out_ty
        )
    else:
        preprocess_kernel = attention_kernel = attention_write_kernel = None
        copy_ring_to_scratch = copy_scratch_to_ring = None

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
  const int32_t row = static_cast<int32_t>(aie::tile::current().id().row);
  aie::store_v(dst, aie::load_v<16>(src));
  dst[{CFG_OBJECT_COUNT}] = src[{SRC_GROUP_OBJECT_COUNT} + group];
  dst[{CFG_OBJECT_PAIRS}] = src[{SRC_GROUP_OBJECT_PAIRS} + group];
  dst[{CFG_OBJECT_ODD}] = src[{SRC_GROUP_OBJECT_ODD} + group];
  dst[{CFG_TAIL_OBJECT_FIRST}] = src[{SRC_GROUP_TAIL_OBJECT_FIRST} + group];
  dst[{CFG_TAIL_OBJECT_TILES}] = src[{SRC_GROUP_TAIL_OBJECT_TILES} + group];
  dst[{CFG_TAIL_OBJECT_WORDS}] = src[{SRC_GROUP_TAIL_OBJECT_WORDS} + group];
  dst[{CFG_SPLIT_WORDS}] = src[{SRC_GROUP_TAIL_WORDS} + group];
  dst[{CFG_COL_TILES}] = src[{SRC_GROUP_COL_TILES} + group];
  dst[{CFG_ACTIVE_CHUNKS}] = src[{SRC_GROUP_ACTIVE_CHUNKS} + group];
  dst[{CFG_ROWS}] = src[{SRC_BATCH_ROWS}];
  dst[{CFG_CHAINED_INPUT}] = src[{SRC_CHAINED_INPUT}];
  dst[{CFG_MAX_ROWS}] = {max_batch_rows};
  dst[{CFG_OUTPUT_COL_TILES}] = src[{SRC_OUTPUT_COL_TILES}];
  dst[{CFG_WAVE_ROWS}] = src[{SRC_WAVE_ROWS}];
  dst[{CFG_MAX_COL_TILES}] = src[{SRC_MAX_COL_TILES}];
  dst[{CFG_OUTPUT_SLOT_TILES}] = {output_tile_budget};
  dst[{CFG_ATTN_HEAD_DIM}] = src[{SRC_ATTN_HEAD_DIM}];
  dst[{CFG_ATTN_WINDOW}] = src[{SRC_ATTN_WINDOW}];
  dst[{CFG_ATTN_MAX_KEYS}] = src[{SRC_ATTN_MAX_KEYS}];
  dst[{CFG_ATTN_CACHE_BASE}] = src[{SRC_ATTN_CACHE_BASE}];
  dst[{CFG_ATTN_SCALE_BITS}] = src[{SRC_ATTN_SCALE_BITS}];
  dst[{CFG_ATTN_Q_GAIN_BITS}] = src[{SRC_ATTN_Q_GAIN_BITS}];
  dst[{CFG_ATTN_K_GAIN_BITS}] = src[{SRC_ATTN_K_GAIN_BITS}];
  dst[{CFG_ATTN_EPS_BITS}] = src[{SRC_ATTN_EPS_BITS}];
  dst[{CFG_ATTN_FLAGS}] = src[{SRC_ATTN_FLAGS}];
  dst[{CFG_ATTN_ROWS_PER_OBJ}] = src[{SRC_ATTN_ROWS_PER_OBJ}];
  dst[{CFG_ATTN_INV_DIM_BITS}] = src[{SRC_ATTN_INV_DIM_BITS}];
  dst[{CFG_WAVE_KIND}] = src[{SRC_WAVE_KIND}];
  dst[{CFG_ATTN_GROUP}] = group;
  dst[{CFG_ATTN_COMPUTE}] = row;
  dst[{CFG_ATTN_HEAD}] = ((group >> 2) << 2) | row;
  dst[{CFG_ATTN_CHAIN}] = group & 3;
  dst[{CFG_ATTN_KEYS}] = src[{SRC_ATTN_KEYS}];
  dst[{CFG_ATTN_OBJECTS}] = src[{SRC_ATTN_OBJECTS}];
  dst[{CFG_ATTN_TAIL_ROWS}] = src[{SRC_ATTN_TAIL_ROWS}];
}}
""",
    )

    def emit_config_copy(ctx, config_copy):
        config_obj = ctx.input_bcast[0]
        config_obj.cons.acquire(1)
        config_copy(config_obj.buf, ctx.config)
        config_obj.prod.release(1)

    def emit_matmul(ctx, split_receive, store_kernel, kernel0, kernel1):
        i32 = IntegerType.get_signless(32)
        zero_i32 = arith.constant(i32, 0)
        one_i32 = arith.constant(i32, 1)
        two_i32 = arith.constant(i32, 2)
        three_i32 = arith.constant(i32, 3)
        out_col_tiles_value = ctx.config[CFG_OUTPUT_COL_TILES]
        max_col_tiles_value = ctx.config[CFG_MAX_COL_TILES]
        band_bases = [zero_i32]
        for band in range(1, RING_SLOTS):
            band_bases.append(
                arith.muli(arith.constant(i32, band), max_col_tiles_value)
            )

        def invoke(kernel, packed, act_buf, band_offset, first, tiles,
                   k_index, clear):
            kernel(
                packed,
                act_buf,
                ctx.config,
                ctx.accum,
                arith.addi(band_offset, first),
                tiles,
                k_index,
                clear,
            )

        def invoke_any(packed, act_buf, band_offset, first, tiles,
                       k_index, clear):
            invoke(kernel0, packed, act_buf, band_offset, first, tiles,
                   k_index, clear)

        full_obj_tiles = ctx.config[CFG_FULL_OBJECT_TILES]
        full_obj_words = ctx.config[CFG_FULL_OBJECT_WORDS]
        k_per_obj = ctx.config[CFG_K_PER_OBJECT]
        block_count = ctx.config[CFG_BLOCK_COUNT]
        block_pairs = ctx.config[CFG_BLOCK_PAIRS]
        last_block_k = ctx.config[CFG_LAST_BLOCK_K]
        last_k_total = ctx.config[CFG_LAST_K_TOTAL]
        object_count = ctx.config[CFG_OBJECT_COUNT]
        object_pairs = ctx.config[CFG_OBJECT_PAIRS]
        object_odd = ctx.config[CFG_OBJECT_ODD]
        tail_obj_first = ctx.config[CFG_TAIL_OBJECT_FIRST]
        tail_obj_tiles = ctx.config[CFG_TAIL_OBJECT_TILES]
        tail_obj_words = ctx.config[CFG_TAIL_OBJECT_WORDS]
        col_tiles = ctx.config[CFG_COL_TILES]
        clear_base = ctx.config[CFG_CLEAR]
        last_block = arith.subi(block_count, one_i32)
        last_obj = arith.subi(object_count, one_i32)


        def object_params(object_index):
            first_col_tile = arith.muli(object_index, full_obj_tiles)
            is_tail = arith.cmpi(CmpIPredicate.eq, object_index, last_obj)
            live = arith.select(is_tail, tail_obj_tiles, full_obj_tiles)
            words = arith.select(is_tail, tail_obj_words, full_obj_words)
            return first_col_tile, live, words

        def process_block(block_i, act_buf):
            k_start = arith.muli(block_i, k_per_obj)
            last_this = arith.select(
                arith.cmpi(CmpIPredicate.eq, block_i, last_block),
                last_block_k,
                k_per_obj,
            )
            k_this = arith.select(
                arith.cmpi(CmpIPredicate.slt, block_i, block_count),
                last_this,
                zero_i32,
            )
            for k_local in iron_range_(k_this):
                k_i = arith.index_cast(i32, k_local)
                global_k = arith.addi(k_start, k_i)
                clear = arith.select(
                    arith.cmpi(CmpIPredicate.eq, global_k, zero_i32),
                    clear_base,
                    zero_i32,
                )
                for band_local in iron_range_(RING_SLOTS):
                    band_offset = arith.muli(
                        arith.index_cast(i32, band_local),
                        max_col_tiles_value,
                    )
                    for pair in iron_range_(object_pairs):
                        p2 = arith.muli(
                            arith.index_cast(i32, pair), two_i32
                        )
                        first2, live2, words2 = object_params(p2)
                        p3 = arith.addi(p2, one_i32)
                        first3, live3, words3 = object_params(p3)
                        split_receive.start(0, words2)
                        split_receive.start(1, words3)
                        packed0 = split_receive.take(0)
                        invoke_any(packed0, act_buf, band_offset,
                                   first2, live2, k_i, clear)
                        split_receive.release(0)
                        packed1 = split_receive.take(1)
                        invoke_any(packed1, act_buf, band_offset,
                                   first3, live3, k_i, clear)
                        split_receive.release(1)
                    with if_(
                        arith.cmpi(
                            CmpIPredicate.ne, object_odd, zero_i32
                        )
                    ):
                        split_receive.start(0, tail_obj_words)
                        packed = split_receive.take(0)
                        invoke_any(packed, act_buf, band_offset,
                                   tail_obj_first, tail_obj_tiles,
                                   k_i, clear)
                        split_receive.release(0)

        def consume_activation_blocks():
            slot0, slot1 = ctx.input_bcast
            buf0, buf1 = slot0.buf.op, slot1.buf.op
            total_blocks = arith.muli(block_pairs, two_i32)
            # The stream starts on slot 1 after config used slot 0, alternates
            # on each block, and closes with one pad slot back in slot 1.
            slot1.cons.acquire(1)
            for block_local, carried, _ in iron_range_(
                total_blocks, iter_args=[buf1]
            ):
                block_i = arith.index_cast(i32, block_local)
                process_block(block_i, carried[0])
                slot1_turn = arith.cmpi(
                    CmpIPredicate.eq,
                    arith.remui(block_i, two_i32),
                    zero_i32,
                )
                handoff = IfOp(slot1_turn, [buf1.type], has_else=True)
                with InsertionPoint(handoff.then_block):
                    slot1.prod.release(1)
                    slot0.cons.acquire(1)
                    scf_yield([buf0])
                with InsertionPoint(handoff.else_block):
                    slot0.prod.release(1)
                    slot1.cons.acquire(1)
                    scf_yield([buf1])
                iron_yield([handoff.results[0]])
            slot1.prod.release(1)

        consume_activation_blocks()
        tail_words = ctx.config[CFG_SPLIT_WORDS]
        with if_(
            arith.andi(
                arith.cmpi(
                    CmpIPredicate.ne,
                    ctx.config[CFG_FINAL_WAVE],
                    zero_i32,
                ),
                arith.cmpi(CmpIPredicate.sgt, tail_words, zero_i32),
            )
        ):
            split_receive.start(0, tail_words)
            tail_packed = split_receive.take(0)
            split_receive.release(0)
        epilogue = ctx.config[CFG_EPILOGUE]
        active_chunks = ctx.config[CFG_ACTIVE_CHUNKS]
        chunk_step = arith.select(
            arith.cmpi(CmpIPredicate.eq, epilogue, two_i32),
            arith.muli(two_i32, out_col_tiles_value),
            out_col_tiles_value,
        )
        for chunk in iron_range_(active_chunks):
            chunk_i = arith.index_cast(i32, chunk)
            chunk_first = arith.muli(chunk_i, chunk_step)
            remaining = arith.subi(col_tiles, chunk_first)
            tiles_this_chunk = arith.select(
                arith.cmpi(CmpIPredicate.slt, remaining, chunk_step),
                remaining,
                chunk_step,
            )
            for band in range(RING_SLOTS):
                out_slot = ctx.output[band]
                out_slot.prod.acquire(1)
                store_kernel(
                    ctx.accum,
                    ctx.config,
                    arith.addi(band_bases[band], chunk_first),
                    tiles_this_chunk,
                    out_slot.buf,
                )
                out_slot.cons.release(1)

    def emit_preprocess(ctx, preprocess_kernel, copy_ring_to_scratch,
                        copy_scratch_to_ring):
        i32 = IntegerType.get_signless(32)
        zero = arith.constant(i32, 0)
        one = arith.constant(i32, 1)
        slots = ctx.input_bcast
        raw_slot_order = [slots[1], slots[0], slots[1], slots[0], slots[1]]
        for index, slot in enumerate(raw_slot_order):
            slot.cons.acquire(1)
            copy_ring_to_scratch(
                slot.buf,
                ctx.attn_scratch,
                zero,
                arith.constant(i32, ATTN_RAW_OFF_WORDS + index * bc_w),
                arith.constant(i32, bc_w),
            )
            slot.prod.release(1)
        rope_slot = slots[0]
        rope_slot.cons.acquire(1)
        copy_ring_to_scratch(
            rope_slot.buf,
            ctx.attn_scratch,
            zero,
            arith.constant(i32, ATTN_ROPE_OFF_WORDS),
            arith.constant(i32, bc_w),
        )
        rope_slot.prod.release(1)
        pad_slot = slots[1]
        pad_slot.cons.acquire(1)
        pad_slot.prod.release(1)

        preprocess_kernel(
            ctx.attn_scratch,
            arith.constant(i32, ATTN_RAW_OFF),
            arith.constant(i32, ATTN_ROPE_OFF),
            arith.constant(i32, ATTN_Q_OFF),
            arith.constant(i32, ATTN_KV_OFF),
            ctx.config,
        )
        head = ctx.config[CFG_ATTN_HEAD]
        head_dim = ctx.config[CFG_ATTN_HEAD_DIM]
        head_words = arith.shrui(head_dim, one)
        base_word = arith.addi(
            arith.constant(i32, ATTN_Q_OFF_WORDS),
            arith.muli(head, head_words),
        )
        for chunk in range(2):
            out_slot = ctx.output[chunk]
            out_slot.prod.acquire(1)
            src_word = arith.addi(
                base_word, arith.constant(i32, chunk * out_w))
            copy_scratch_to_ring(
                ctx.attn_scratch, out_slot.buf, src_word, zero,
                arith.constant(i32, out_w),
            )
            out_slot.cons.release(1)

        flags = ctx.config[CFG_ATTN_FLAGS]
        with if_(arith.cmpi(CmpIPredicate.ne,
                            arith.andi(flags, one), zero)):
            compute_index = ctx.config[CFG_ATTN_COMPUTE]
            kv_rel = arith.muli(compute_index, arith.constant(i32, out_w))
            with if_(arith.cmpi(CmpIPredicate.slt, kv_rel, head_dim)):
                kv_word = arith.addi(
                    arith.constant(i32, ATTN_KV_OFF_WORDS), kv_rel)
                out_slot = ctx.output[0]
                out_slot.prod.acquire(1)
                copy_scratch_to_ring(
                    ctx.attn_scratch, out_slot.buf, kv_word, zero,
                    arith.constant(i32, out_w),
                )
                out_slot.cons.release(1)

    def emit_attention(ctx, attention_kernel, attention_write_kernel,
                       copy_ring_to_scratch, copy_scratch_to_ring):
        i32 = IntegerType.get_signless(32)
        zero = arith.constant(i32, 0)
        one = arith.constant(i32, 1)
        two = arith.constant(i32, 2)
        three = arith.constant(i32, 3)
        four = arith.constant(i32, 4)
        q_off = arith.constant(i32, ATTN_Q_OFF)
        slots = ctx.input_bcast
        compute_index = ctx.config[CFG_ATTN_COMPUTE]
        slice_word = arith.muli(compute_index, arith.constant(i32, out_w))
        for chunk in range(2):
            slot = slots[1] if chunk == 0 else slots[0]
            slot.cons.acquire(1)
            copy_ring_to_scratch(
                slot.buf,
                ctx.attn_scratch,
                slice_word,
                arith.constant(
                    i32, ATTN_Q_OFF_WORDS + chunk * out_w),
                arith.constant(i32, out_w),
            )
            slot.prod.release(1)
        attention_kernel(ctx.attn_scratch, q_off, slots[0].buf,
                         ctx.accum, four, zero, ctx.config)
        objects = ctx.config[CFG_ATTN_OBJECTS]
        tail_rows = ctx.config[CFG_ATTN_TAIL_ROWS]
        last_object = arith.subi(objects, one)
        for obj in iron_range_(objects):
            obj_i = arith.index_cast(i32, obj)
            is_even = arith.cmpi(
                CmpIPredicate.eq, arith.remui(obj_i, two), zero)
            is_last = arith.cmpi(CmpIPredicate.eq, obj_i, last_object)
            has_tail = arith.cmpi(CmpIPredicate.eq, tail_rows, one)
            mode = arith.select(arith.andi(is_last, has_tail), three, zero)
            with if_(is_even):
                slot = slots[1]
                slot.cons.acquire(1)
                attention_kernel(ctx.attn_scratch, q_off, slot.buf,
                                 ctx.accum, mode, zero, ctx.config)
                slot.prod.release(1)
            with if_(arith.cmpi(CmpIPredicate.ne,
                                arith.remui(obj_i, two), zero)):
                slot = slots[0]
                slot.cons.acquire(1)
                attention_kernel(ctx.attn_scratch, q_off, slot.buf,
                                 ctx.accum, mode, zero, ctx.config)
                slot.prod.release(1)
        even_objects = arith.cmpi(
            CmpIPredicate.eq, arith.andi(objects, one), zero)
        with if_(even_objects):
            pad_slot = slots[1]
            pad_slot.cons.acquire(1)
            pad_slot.prod.release(1)

        chain = ctx.config[CFG_ATTN_CHAIN]
        with if_(arith.cmpi(CmpIPredicate.eq, chain, zero)):
            attention_kernel(ctx.attn_scratch, q_off, slots[0].buf,
                             ctx.accum, one, zero, ctx.config)
        with if_(arith.cmpi(CmpIPredicate.ne, chain, zero)):
            attention_kernel(ctx.attn_scratch, q_off, slots[0].buf,
                             ctx.accum, two, zero, ctx.config)
            with if_(arith.cmpi(CmpIPredicate.ne, chain, three)):
                attention_kernel(ctx.attn_scratch, q_off, slots[0].buf,
                                 ctx.accum, one, zero, ctx.config)
            with if_(arith.cmpi(CmpIPredicate.eq, chain, three)):
                attention_write_kernel(ctx.accum, ctx.attn_scratch, q_off,
                                       ctx.config)
                for chunk in range(2):
                    out_slot = ctx.output[chunk]
                    out_slot.prod.acquire(1)
                    copy_scratch_to_ring(
                        ctx.attn_scratch,
                        out_slot.buf,
                        arith.constant(
                            i32, ATTN_Q_OFF_WORDS + chunk * out_w),
                        zero,
                        arith.constant(i32, out_w),
                    )
                    out_slot.cons.release(1)

    if attention_ready:
        def compute(ctx: ComputeContext, split_receive, config_copy,
                    store_kernel, kernel0, preprocess_kernel, attention_kernel,
                    attention_write_kernel, copy_ring_to_scratch,
                    copy_scratch_to_ring, kernel1=None):
            emit_config_copy(ctx, config_copy)
            i32 = IntegerType.get_signless(32)
            one = arith.constant(i32, 1)
            two = arith.constant(i32, 2)
            three = arith.constant(i32, 3)
            mode = ctx.config[CFG_WAVE_KIND]
            with if_(arith.cmpi(CmpIPredicate.slt, mode, one)):
                emit_matmul(ctx, split_receive, store_kernel, kernel0, kernel1)
            with if_(arith.cmpi(CmpIPredicate.eq, mode, one)):
                emit_preprocess(ctx, preprocess_kernel, copy_ring_to_scratch,
                                copy_scratch_to_ring)
            with if_(arith.cmpi(CmpIPredicate.eq, mode, two)):
                emit_attention(ctx, attention_kernel, attention_write_kernel,
                               copy_ring_to_scratch, copy_scratch_to_ring)
            with if_(arith.cmpi(CmpIPredicate.eq, mode, three)):
                pad_slot = ctx.input_bcast[1]
                pad_slot.cons.acquire(1)
                pad_slot.prod.release(1)

        compute_args = [
            config_kernel,
            store_kernel,
            kernels[0],
            preprocess_kernel,
            attention_kernel,
            attention_write_kernel,
            copy_ring_to_scratch,
            copy_scratch_to_ring,
        ]
        if len(kernels) > 1:
            compute_args.append(kernels[1])
    else:
        def compute(ctx: ComputeContext, split_receive, config_copy,
                    store_kernel, kernel0, kernel1=None):
            emit_config_copy(ctx, config_copy)
            emit_matmul(ctx, split_receive, store_kernel, kernel0, kernel1)

        compute_args = [config_kernel, store_kernel, *kernels]

    def control(ctx: ControlContext, buf, split, config, cache, position):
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

        split_stride = RING_SLOTS * max_col_tiles * computes * sp_w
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

        out_stride = RING_SLOTS * computes * out_w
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
                g * output_chunks * out_stride,
                output_chunks * out_stride,
                task,
            )
        task.finish()
        if not broadcast_all:
            attn_io_words = 2 * computes * out_w
            pre_task = iron.TaskGroup()
            for g in range(groups):
                fill(
                    ctx.groups[g].input_bcast,
                    config,
                    config_words,
                    g * bc_w,
                    bc_w,
                    pre_task,
                )
                fill(
                    ctx.groups[g].input_bcast,
                    buf,
                    buf_words,
                    g * 6 * bc_w,
                    6 * bc_w,
                    pre_task,
                )
                drain(
                    ctx.groups[g].output,
                    buf,
                    buf_words,
                    g * output_chunks * out_stride,
                    attn_io_words,
                    pre_task,
                )
                drain(
                    ctx.groups[g].output,
                    cache,
                    CACHE_WORDS,
                    g * bc_w,
                    bc_w,
                    pre_task,
                )
                fill(
                    ctx.groups[g].input_bcast,
                    buf,
                    buf_words,
                    0,
                    bc_w,
                    pre_task,
                )
            pre_task.finish()
            att_task = iron.TaskGroup()
            for g in range(groups):
                fill(
                    ctx.groups[g].input_bcast,
                    config,
                    config_words,
                    g * bc_w,
                    bc_w,
                    att_task,
                )
                fill(
                    ctx.groups[g].input_bcast,
                    buf,
                    buf_words,
                    g * 6 * bc_w,
                    attn_io_words,
                    att_task,
                )
                fill(
                    ctx.groups[g].input_bcast,
                    cache,
                    CACHE_WORDS,
                    g * bc_w,
                    bc_w,
                    att_task,
                )
                fill(
                    ctx.groups[g].input_bcast,
                    cache,
                    CACHE_WORDS,
                    g * bc_w,
                    bc_w,
                    att_task,
                )
                drain(
                    ctx.groups[g].output,
                    buf,
                    buf_words,
                    g * output_chunks * out_stride,
                    attn_io_words,
                    att_task,
                )
            att_task.finish()
        split_task.finish()

    return design.build(
        control,
        [
            np.ndarray[(buf_words,), np.dtype[np.int32]],
            np.ndarray[(split_words,), np.dtype[np.int32]],
            np.ndarray[(config_words,), np.dtype[np.int32]],
            np.ndarray[(CACHE_WORDS,), np.dtype[np.int32]],
            np.int32,
        ],
        compute,
        compute_args,
    )


@iron.jit(source_files=[str(path) for path in JIT_FILES])
def train_tile(
    buf: iron.InOut,
    split: iron.In,
    config: iron.In,
    *,
    groups: iron.CompileTime[int] = 8,
    computes: iron.CompileTime[int] = 4,
    max_col_tiles: iron.CompileTime[int] = 1,
    format: iron.CompileTime[str] = "q4_0",
    broadcast_all: iron.CompileTime[int] = 0,
    wave_rows: iron.CompileTime[int] = 0,
    early_return: iron.CompileTime[int] = 0,
    output_col_tiles: iron.CompileTime[int] = 0,
    batch_rows: iron.CompileTime[int] = 1,
    input_value_budget: iron.CompileTime[int] = 0,
    output_tile_budget: iron.CompileTime[int] = 0,
    accum_tile_row_budget: iron.CompileTime[int] = 0,
    max_batch_rows: iron.CompileTime[int] = 0,
):
    return build(
        groups, computes, max_col_tiles, format,
        bool(broadcast_all), wave_rows, bool(early_return),
        output_col_tiles, batch_rows, input_value_budget, output_tile_budget,
        accum_tile_row_budget, max_batch_rows,
    )


def emit(
    out: Path,
    groups: int,
    computes: int,
    max_col_tiles: int,
    format: str,
    broadcast_all: bool = False,
    wave_rows: int = 0,
    early_return: bool = False,
    output_col_tiles: int = 0,
    batch_rows: int = 1,
    input_value_budget: int = 0,
    output_tile_budget: int = 0,
    accum_tile_row_budget: int = 0,
    max_batch_rows: int = 0,
) -> None:
    layout = make_layout(
        groups, computes, max_col_tiles, format, wave_rows, output_col_tiles,
        batch_rows, input_value_budget, output_tile_budget,
        accum_tile_row_budget, max_batch_rows
    )
    spec, config = layout.spec, layout.config
    max_col_tiles = layout.max_col_tiles
    wave_rows = layout.wave_rows
    output_col_tiles = layout.output_col_tiles
    batch_rows = layout.batch_rows
    compile_args = dict(
        groups=groups, computes=computes,
        max_col_tiles=max_col_tiles,
        format=format, broadcast_all=int(broadcast_all),
        wave_rows=wave_rows, early_return=int(early_return),
        output_col_tiles=output_col_tiles, batch_rows=batch_rows,
        input_value_budget=layout.input_value_budget,
        output_tile_budget=layout.output_tile_budget,
        accum_tile_row_budget=layout.accum_tile_row_budget,
        max_batch_rows=layout.max_batch_rows,
    )
    spec_obj = train_tile.specialize(**compile_args)
    xclbin, _ = spec_obj.compile()
    words = train_tile.instructions(**compile_args)

    if broadcast_all:
        gh, gp, gw, ge = split_stream(words)
        prelude_entries = patches(gp, "prelude")
        group_entries = patches(gw, "broadcast_all")
        preprocess_entries = None
        attention_entries = None
        gpre = []
        gatt = []
        one = assemble(gh, [gp, gw, ge], [len(gp), len(gw), len(ge)])
        chunks = (
            ("prelude", gp),
            ("group", gw),
            ("preprocess", gpre),
            ("attention", gatt),
            ("epilogue", ge),
        )
    else:
        gh, gp, gw, gpre, gatt, ge = split_stream_attention(words, groups)
        prelude_entries = patches(gp, "prelude")
        group_entries = patches(gw, "group", ("config", "input", "out"))
        preprocess_entries = patches(gpre, "preprocess")
        attention_entries = patches(gatt, "attention")
        one = assemble(
            gh,
            [gp, gw, gpre, gatt, ge],
            [len(gp), len(gw), len(gpre), len(gatt), len(ge)],
        )
        chunks = (
            ("prelude", gp),
            ("group", gw),
            ("preprocess", gpre),
            ("attention", gatt),
            ("epilogue", ge),
        )
    if not np.array_equal(one, words):
        raise RuntimeError("train rebuild is not exact")

    out.mkdir(parents=True, exist_ok=True)
    table = {
        "layout": {
            "groups": groups,
            "computes": computes,
            "ring_slots": RING_SLOTS,
            "col_tiles": layout.max_col_tiles,
            "output_col_tiles": layout.output_col_tiles,
            "format_code": spec["code"],
            "tile_rows": spec["tile_rows"],
            "wave_rows": layout.wave_rows,
            "default_batch_rows": layout.batch_rows,
            "max_batch_rows": layout.max_batch_rows,
            "input_value_budget": layout.input_value_budget,
            "output_tile_budget": layout.output_tile_budget,
            "accum_tile_row_budget": layout.accum_tile_row_budget,
            "broadcast_all": int(broadcast_all),
            "max_waves": MAX_WAVES,
            "bc_w": config.input_bcast_words,
            "sp_w": config.input_split_words,
            "out_w": config.output_words,
            "cache_words": CACHE_WORDS,
            "buf_words": (
                groups
                * MAX_WAVES
                * RING_SLOTS
                * computes
                * config.output_words
            ),
            "split_words": (
                groups
                * MAX_WAVES
                * RING_SLOTS
                * max_col_tiles
                * computes
                * config.input_split_words
            ),
        },
        "header": [int(x) for x in gh],
        "chunks": {
            "prelude": {"ops": len(gp)},
            "group": {"ops": len(gw)},
            "preprocess": {"ops": len(gpre)},
            "attention": {"ops": len(gatt)},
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
        preprocess_entries,
        attention_entries,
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
    parser.add_argument("--max-col-tiles", type=int, default=4)
    parser.add_argument("--broadcast-all", action="store_true")
    parser.add_argument("--wave-rows", type=int, default=0)
    parser.add_argument("--early-return", action="store_true")
    parser.add_argument("--output-col-tiles", type=int, default=0)
    parser.add_argument("--batch-rows", type=int, default=1)
    parser.add_argument("--input-value-budget", type=int, default=0)
    parser.add_argument("--output-tile-budget", type=int, default=0)
    parser.add_argument("--accum-tile-row-budget", type=int, default=0)
    parser.add_argument("--max-batch-rows", type=int, default=0)
    parser.add_argument("--format", choices=sorted(FORMATS), default="q4_0")
    args = parser.parse_args(argv)
    emit(args.out, args.groups, args.computes, args.max_col_tiles,
         args.format, args.broadcast_all, args.wave_rows, args.early_return,
         args.output_col_tiles, args.batch_rows, args.input_value_budget,
         args.output_tile_budget, args.accum_tile_row_budget,
         args.max_batch_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
