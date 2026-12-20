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
import glob
import struct
import subprocess
import sys
import tempfile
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
    op_words,
    patches,
    preprocess_layout,
    split_stream,
    split_stream_attention,
    write_header,
)
from design import (  # noqa: E402
    BCAST_ALL_CTRL_PACKET_ID,
    BCAST_CTRL_PACKET_ID,
    RING_SLOTS,
    ComputeContext,
    ControlContext,
    Design,
    DesignConfig,
)
from pinned import encode_control_packet  # noqa: E402

MAX_WAVES = 16
CONFIG_LEN = 64

# Compute-tile program memory overlay layout. Only the format tile kernel is
# resident in the slot; the resident worker below the slot never changes.
# The Q4_0 image is 3712 B for power-of-two tiles-per-slot and 4000 B otherwise
# (constant non-power-of-two division pulls in __divsi3), so keep at least
# 0x1000 capacity.
OVERLAY_PM_BASE = 0x20000
OVERLAY_SLOT_OFFSET = 0x3000
OVERLAY_SLOT_ADDR = OVERLAY_PM_BASE + OVERLAY_SLOT_OFFSET
OVERLAY_SLOT_BYTES = 0x4000 - OVERLAY_SLOT_OFFSET
OVERLAY_LOCK_ID = 12
OVERLAY_LOCK_ADDR = 0x1F000 + OVERLAY_LOCK_ID * 0x10
OVERLAY_PACKET_BYTES = 16
OVERLAY_SLOT_PACKETS = OVERLAY_SLOT_BYTES // OVERLAY_PACKET_BYTES
OVERLAY_STREAM_WORDS = OVERLAY_SLOT_PACKETS * 6 + 3
OVERLAY_PROGRAM_WORDS = 2 * OVERLAY_STREAM_WORDS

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
# Optional band-1 schedule overrides; zero means reuse band 0.
CFG_BAND1_COL_TILES = 48
CFG_BAND1_TAIL_TILES = 49
CFG_BAND1_TAIL_WORDS = 50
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
CFG_ATTN_KEYS = 44
CFG_ATTN_OBJECTS = 45
CFG_ATTN_TAIL_ROWS = 46
CFG_ATTN_GROUP = 51
CFG_ATTN_COMPUTE = 52
CFG_ATTN_HEAD = 53
CFG_ATTN_CHAIN = 54
CFG_OVERLAY_GATE = 47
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
SRC_WAVE_KIND = 107
SRC_ATTN_KEYS = 108
SRC_ATTN_OBJECTS = 109
SRC_ATTN_TAIL_ROWS = 110
SRC_OVERLAY_GATE = 111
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
ATTN_GAIN_ELEMS = 2 * ATTN_MAX_DIM
ATTN_RAW_OFF = 0
ATTN_ROPE_OFF = ATTN_RAW_ELEMS
ATTN_Q_OFF = ATTN_ROPE_OFF + ATTN_ROPE_ELEMS
ATTN_KV_OFF = ATTN_Q_OFF + ATTN_Q_ELEMS
ATTN_GAIN_OFF = ATTN_KV_OFF + ATTN_KV_ELEMS
ATTN_SCRATCH_ELEMS = ATTN_GAIN_OFF + ATTN_GAIN_ELEMS
ATTN_RAW_OFF_WORDS = ATTN_RAW_OFF // 2
ATTN_ROPE_OFF_WORDS = ATTN_ROPE_OFF // 2
ATTN_Q_OFF_WORDS = ATTN_Q_OFF // 2
ATTN_KV_OFF_WORDS = ATTN_KV_OFF // 2
ATTN_GAIN_OFF_WORDS = ATTN_GAIN_OFF // 2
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
            Path(__file__).resolve(),
            NPU_DIR / "design.py",
            NPU_DIR / "pinned.py",
            NPU_DIR / "dynamic_dma.py",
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
    copy_offsets = (
        ATTN_RAW_OFF_WORDS,
        ATTN_ROPE_OFF_WORDS,
        ATTN_Q_OFF_WORDS,
        ATTN_KV_OFF_WORDS,
        ATTN_GAIN_OFF_WORDS,
    )
    if attention_ready and (
        bc_words % 16 != 0
        or out_words % 16 != 0
        or any(offset % 16 != 0 for offset in copy_offsets)
    ):
        raise ValueError(
            "attention copy offsets and lengths must be multiples of 16 words"
        )
    config = DesignConfig(
        groups=groups,
        computes_per_group=computes,
        input_bcast_bytes=input_value_budget * 2,
        output_bytes=output_tile_budget * 32,
        accum_bytes=RING_SLOTS * accum_tile_row_budget * 64,
        config_bytes=CONFIG_LEN * 4,
        attn_scratch_bytes=attn_scratch_bytes,
        overlay_ready=format == "mixed",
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

    overlay_enabled = config.overlay_ready
    if overlay_enabled:
        kernels = [
            iron.ExternalFunction(
                "next_tile_slot_call",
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
                source_string=f"""
#include <stdint.h>
typedef void (*next_slot_fn)(const uint8_t*, const uint16_t*,
                             const int32_t*, float*, int32_t, int32_t,
                             int32_t, int32_t);
extern "C" void next_tile_slot_call(const uint8_t* packed,
                                    const uint16_t* inputs,
                                    const int32_t* config, float* accum,
                                    int32_t accum_tile_base,
                                    int32_t tile_count,
                                    int32_t k_tile_index,
                                    int32_t clear_accum) {{
  reinterpret_cast<next_slot_fn>({OVERLAY_SLOT_ADDR:#x})(
      packed, inputs, config, accum, accum_tile_base, tile_count,
      k_tile_index, clear_accum);
}}
""",
            )
        ]
    else:
        kernels = [make_kernel(kernel) for kernel in spec["kernels"]]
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
            "decode_head_preprocess_gain",
            arg_types=[
                scratch_ty,
                np.int32,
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
            # Callers pass word offsets and lengths that are multiples of 16
            # (64 bytes), checked by make_layout, so use one vector load/store
            # per block.
            return iron.ExternalFunction(
                name,
                arg_types=[src_type, dst_type, np.int32, np.int32, np.int32],
                compile_flags=["-Oz"],
                source_string=f"""
#include <aie_api/aie.hpp>
#include <stdint.h>
extern "C" void {name}(const void* src, void* dst, int32_t src_off,
                       int32_t dst_off, int32_t words) {{
  const int32_t* s = reinterpret_cast<const int32_t*>(src) + src_off;
  int32_t* d = reinterpret_cast<int32_t*>(dst) + dst_off;
  for (int32_t i = 0; i < words; i += 16) {{
    aie::store_v(d + i, aie::load_v<16>(s + i));
  }}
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
  const int32_t* p = src + 16 + group;
  const int32_t col_tiles = *p; p += 8;
  const int32_t split_words = *p; p += 8;
  const int32_t object_count = *p; p += 8;
  const int32_t object_pairs = *p; p += 8;
  const int32_t object_odd = *p; p += 8;
  const int32_t tail_first = *p; p += 8;
  const int32_t tail_tiles = *p; p += 8;
  const int32_t tail_words = *p; p += 8;
  const int32_t active_chunks = *p;
  int32_t* q = dst + 16;
  *q++ = object_count;
  *q++ = object_pairs;
  *q++ = object_odd;
  *q++ = tail_first;
  *q++ = tail_tiles;
  *q++ = tail_words;
  *q++ = split_words;
  *q++ = col_tiles;
  *q++ = active_chunks;
  const int32_t* s = src + 88;
  *q++ = *s++;
  *q++ = *s++;
  *q++ = {max_batch_rows};
  *q++ = *s++;
  *q++ = *s++;
  *q++ = *s++;
  *q++ = {output_tile_budget};
  aie::store_v(dst + 32, aie::load_v<16>(src + 96));
  q = dst + 51;
  *q++ = group;
  *q++ = row;
  *q++ = ((group >> 2) << 2) | row;
  *q = group & 3;
  dst[{CFG_BAND1_COL_TILES}] = src[112];
  dst[{CFG_BAND1_TAIL_TILES}] = src[113];
  dst[{CFG_BAND1_TAIL_WORDS}] = src[114];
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


        def object_params(object_index, tail_tiles_value, tail_words_value):
            first_col_tile = arith.muli(object_index, full_obj_tiles)
            is_tail = arith.cmpi(CmpIPredicate.eq, object_index, last_obj)
            live = arith.select(is_tail, tail_tiles_value, full_obj_tiles)
            words = arith.select(is_tail, tail_words_value, full_obj_words)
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
                    band_i = arith.index_cast(i32, band_local)
                    band_offset = arith.muli(
                        band_i,
                        max_col_tiles_value,
                    )
                    use_b1 = arith.andi(
                        arith.cmpi(CmpIPredicate.eq, band_i, one_i32),
                        arith.cmpi(
                            CmpIPredicate.ne,
                            ctx.config[CFG_BAND1_COL_TILES],
                            zero_i32,
                        ),
                    )
                    band_tail_tiles = arith.select(
                        use_b1,
                        ctx.config[CFG_BAND1_TAIL_TILES],
                        tail_obj_tiles,
                    )
                    band_tail_words = arith.select(
                        use_b1,
                        ctx.config[CFG_BAND1_TAIL_WORDS],
                        tail_obj_words,
                    )
                    for pair in iron_range_(object_pairs):
                        p2 = arith.muli(
                            arith.index_cast(i32, pair), two_i32
                        )
                        first2, live2, words2 = object_params(
                            p2, band_tail_tiles, band_tail_words
                        )
                        p3 = arith.addi(p2, one_i32)
                        first3, live3, words3 = object_params(
                            p3, band_tail_tiles, band_tail_words
                        )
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
                        split_receive.start(0, band_tail_words)
                        packed = split_receive.take(0)
                        invoke_any(packed, act_buf, band_offset,
                                   tail_obj_first, band_tail_tiles,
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
            for band in range(RING_SLOTS):
                band_col_tiles = col_tiles
                if band == 1:
                    band_col_tiles = arith.select(
                        arith.cmpi(
                            CmpIPredicate.ne,
                            ctx.config[CFG_BAND1_COL_TILES],
                            zero_i32,
                        ),
                        ctx.config[CFG_BAND1_COL_TILES],
                        col_tiles,
                    )
                remaining = arith.subi(band_col_tiles, chunk_first)
                tiles_this_chunk = arith.select(
                    arith.cmpi(CmpIPredicate.slt, remaining, chunk_step),
                    remaining,
                    chunk_step,
                )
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
        gain_slot = slots[1]
        gain_slot.cons.acquire(1)
        copy_ring_to_scratch(
            gain_slot.buf,
            ctx.attn_scratch,
            zero,
            arith.constant(i32, ATTN_GAIN_OFF_WORDS),
            arith.constant(i32, bc_w),
        )
        gain_slot.prod.release(1)

        preprocess_kernel(
            ctx.attn_scratch,
            arith.constant(i32, ATTN_RAW_OFF),
            arith.constant(i32, ATTN_ROPE_OFF),
            arith.constant(i32, ATTN_GAIN_OFF),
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
            # The KV row is head_dim words, split into out_w-word chunks. Every
            # compute writes its chunk to both output slots so the compute
            # output ring and the memtile output ring close an even cycle.
            # Runner patches the same number of cache drains to consume all
            # eight output slots, overwriting the same cache row repeatedly.
            # out_w is fixed at 128 words by attention_ready.
            kv_chunks = arith.shrui(head_dim, arith.constant(i32, 7))
            kv_mask = arith.subi(kv_chunks, one)
            kv_chunk = arith.andi(compute_index, kv_mask)
            kv_rel = arith.muli(kv_chunk, arith.constant(i32, out_w))
            kv_word = arith.addi(
                arith.constant(i32, ATTN_KV_OFF_WORDS), kv_rel)
            for out_index in (0, 1):
                out_slot = ctx.output[out_index]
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
        base_rows = ctx.config[CFG_ATTN_ROWS_PER_OBJ]
        last_object = arith.subi(objects, one)
        for obj in iron_range_(objects):
            obj_i = arith.index_cast(i32, obj)
            is_even = arith.cmpi(
                CmpIPredicate.eq, arith.remui(obj_i, two), zero)
            is_last = arith.cmpi(CmpIPredicate.eq, obj_i, last_object)
            has_tail = arith.cmpi(CmpIPredicate.eq, tail_rows, one)
            row_count = arith.select(
                arith.andi(is_last, has_tail), one, base_rows)
            with if_(is_even):
                slot = slots[1]
                slot.cons.acquire(1)
                attention_kernel(ctx.attn_scratch, q_off, slot.buf,
                                 ctx.accum, zero, row_count, ctx.config)
                slot.prod.release(1)
            with if_(arith.cmpi(CmpIPredicate.ne,
                                arith.remui(obj_i, two), zero)):
                slot = slots[0]
                slot.cons.acquire(1)
                attention_kernel(ctx.attn_scratch, q_off, slot.buf,
                                 ctx.accum, zero, row_count, ctx.config)
                slot.prod.release(1)
        even_objects = arith.cmpi(
            CmpIPredicate.eq, arith.andi(objects, one), zero)
        with if_(even_objects):
            pad_slot = slots[1]
            pad_slot.cons.acquire(1)
            pad_slot.prod.release(1)

        chain = ctx.config[CFG_ATTN_CHAIN]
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
            zero = arith.constant(i32, 0)
            one = arith.constant(i32, 1)
            two = arith.constant(i32, 2)
            three = arith.constant(i32, 3)
            if overlay_enabled:
                with if_(arith.cmpi(
                    CmpIPredicate.ne,
                    ctx.config[CFG_OVERLAY_GATE],
                    zero,
                )):
                    ctx.overlay_gate.acquire(1)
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
            if overlay_enabled:
                i32 = IntegerType.get_signless(32)
                with if_(arith.cmpi(
                    CmpIPredicate.ne,
                    ctx.config[CFG_OVERLAY_GATE],
                    arith.constant(i32, 0),
                )):
                    ctx.overlay_gate.acquire(1)
            emit_matmul(ctx, split_receive, store_kernel, kernel0, kernel1)

        compute_args = [config_kernel, store_kernel, *kernels]

    def control_body(ctx: ControlContext, buf, split, config, cache, position,
                     program):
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
            for g, kind in preprocess_layout():
                if kind == "config":
                    fill(
                        ctx.groups[g].input_bcast,
                        config,
                        config_words,
                        g * bc_w,
                        bc_w,
                        pre_task,
                    )
                elif kind == "input":
                    # Gather the valid slot prefixes of the QKV/rope slabs.
                    slab_words = RING_SLOTS * computes * out_w
                    input_tap = TensorAccessPattern(
                        [buf_words],
                        g * 6 * bc_w,
                        [6, RING_SLOTS * computes, out_w // 2],
                        [slab_words, out_w, 1],
                    )
                    ctx.groups[g].input_bcast.fill(
                        buf,
                        tap=input_tap,
                        group=pre_task,
                        wait=True,
                    )
                elif kind == "out":
                    drain(
                        ctx.groups[g].output,
                        buf,
                        buf_words,
                        g * output_chunks * out_stride,
                        attn_io_words,
                        pre_task,
                    )
                elif kind.startswith("cache_output"):
                    drain(
                        ctx.groups[g].output,
                        cache,
                        CACHE_WORDS,
                        g * bc_w,
                        bc_w,
                        pre_task,
                    )
                elif kind == "pad":
                    fill(
                        ctx.groups[g].input_bcast,
                        buf,
                        buf_words,
                        0,
                        bc_w,
                        pre_task,
                    )
                else:
                    raise ValueError(f"unknown preprocess transfer {kind!r}")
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
        if overlay_enabled:
            for stream_offset in (0, OVERLAY_STREAM_WORDS):
                ov_task = iron.TaskGroup()
                overlay_tap = TensorAccessPattern(
                    [OVERLAY_PROGRAM_WORDS],
                    stream_offset,
                    [OVERLAY_STREAM_WORDS],
                    [1],
                )
                for g in range(groups):
                    ctx.groups[g].control_bcast.fill_raw(
                        program,
                        tap=overlay_tap,
                        group=ov_task,
                        wait=True,
                    )
                ov_task.finish()
        split_task.finish()

    if overlay_enabled:
        # Position is patched directly into the per-compute config by Runner,
        # so the overlay ABI replaces the scalar argument with the program BO.
        # This also keeps the runtime-sequence host BO count at five.
        def control(ctx: ControlContext, buf, split, config, cache, program):
            control_body(ctx, buf, split, config, cache, None, program)

        control_arg_types = [
            np.ndarray[(buf_words,), np.dtype[np.int32]],
            np.ndarray[(split_words,), np.dtype[np.int32]],
            np.ndarray[(config_words,), np.dtype[np.int32]],
            np.ndarray[(CACHE_WORDS,), np.dtype[np.int32]],
            np.ndarray[(OVERLAY_PROGRAM_WORDS,), np.dtype[np.int32]],
        ]
    else:
        def control(ctx: ControlContext, buf, split, config, cache, position):
            control_body(ctx, buf, split, config, cache, position, None)

        control_arg_types = [
            np.ndarray[(buf_words,), np.dtype[np.int32]],
            np.ndarray[(split_words,), np.dtype[np.int32]],
            np.ndarray[(config_words,), np.dtype[np.int32]],
            np.ndarray[(CACHE_WORDS,), np.dtype[np.int32]],
            np.int32,
        ]

    return design.build(
        control,
        control_arg_types,
        compute,
        compute_args,
    )


def _compile_overlay_image(kernel: KernelSpec, early_return: bool,
                           extra_flags: tuple[str, ...] = ()) -> bytes:
    """Compile and link one format tile at the fixed overlay slot address."""
    from aie.utils import config as aie_config

    peano = Path(aie_config.peano_install_dir()) / "bin"
    clang = peano / "clang++"
    linker = peano / "ld.lld"
    builtins = sorted(glob.glob(
        str(Path(aie_config.peano_install_dir()) /
            "lib/clang/*/lib/aie2p-none-unknown-elf/libclang_rt.builtins.a")
    ))
    flags = [
        "-std=c++20", "-O2", "-DNDEBUG", "-Wno-parentheses",
        "-Wno-attributes", "-Wno-macro-redefined", "-Wno-empty-body",
        "--system-header-prefix=aie_api/", "-Werror=undef",
        "-D__AIE_API_AIE_ADF_HPP__", "--target=aie2p-none-unknown-elf",
        "-ffunction-sections", "-fdata-sections", "-fstack-size-section",
        f"-I{aie_config.cxx_header_path()}", f"-I{SRC_ROOT}",
        f"-I{NPU_DIR}",
    ]
    if early_return:
        flags.append("-DNEXT_EARLY_RETURN=1")
    flags.extend(kernel.flags)
    flags.extend(extra_flags)
    with tempfile.TemporaryDirectory(prefix="spiral_overlay_") as tmp:
        tmp = Path(tmp)
        obj = tmp / (kernel.name + ".o")
        elf = tmp / (kernel.name + ".elf")
        script = tmp / "slot.ld"
        script.write_text(
            f"SECTIONS {{\n"
            f"  . = {OVERLAY_SLOT_ADDR:#x};\n"
            f"  .text : {{\n"
            f"    KEEP(*(.text.{kernel.name}))\n"
            f"    KEEP(*(.text*))\n"
            f"  }}\n"
            f"}}\n"
        )
        subprocess.run(
            [str(clang), *flags, "-c", str(kernel.source), "-o", str(obj)],
            check=True, capture_output=True, text=True,
        )
        link = [str(linker), "-T", str(script), "-e", kernel.name,
                str(obj), *builtins, "-o", str(elf)]
        subprocess.run(link, check=True, capture_output=True, text=True)
        symbols = subprocess.check_output(
            ["readelf", "-sW", str(elf)], text=True
        )
        entry = None
        for line in symbols.splitlines():
            fields = line.split()
            if len(fields) >= 8 and fields[7] == kernel.name:
                entry = int(fields[1], 16)
                break
        if entry != OVERLAY_SLOT_ADDR:
            raise RuntimeError(
                f"overlay {kernel.name} entry is {entry!r}, "
                f"expected {OVERLAY_SLOT_ADDR:#x}"
            )
        data = elf.read_bytes()
        phoff = struct.unpack_from("<I", data, 28)[0]
        phentsize = struct.unpack_from("<H", data, 42)[0]
        phnum = struct.unpack_from("<H", data, 44)[0]
        payload = None
        for i in range(phnum):
            ph = struct.unpack_from("<IIIIIIII", data, phoff + i * phentsize)
            p_type, p_offset, _vaddr, p_paddr, p_filesz = ph[:5]
            if p_type == 1 and p_paddr == OVERLAY_SLOT_ADDR:
                payload = data[p_offset : p_offset + p_filesz]
                break
        if payload is None:
            raise RuntimeError(
                f"overlay {kernel.name} has no load segment at "
                f"{OVERLAY_SLOT_ADDR:#x}"
            )
        if len(payload) > OVERLAY_SLOT_BYTES:
            raise RuntimeError(
                f"overlay {kernel.name} is {len(payload)} B, exceeds "
                f"slot capacity {OVERLAY_SLOT_BYTES} B"
            )
        return payload


def _encode_overlay_stream(image: bytes, packet_id: int) -> list[int]:
    if len(image) > OVERLAY_SLOT_BYTES:
        raise RuntimeError("overlay image exceeds slot capacity")
    padded = image + b"\0" * (OVERLAY_SLOT_BYTES - len(image))
    words: list[int] = []
    for offset in range(0, OVERLAY_SLOT_BYTES, OVERLAY_PACKET_BYTES):
        data = struct.unpack_from("<4I", padded, offset)
        words.extend(encode_control_packet(
            packet_id, OVERLAY_SLOT_ADDR + offset, data
        ))
    words.extend(encode_control_packet(packet_id, OVERLAY_LOCK_ADDR, [1]))
    if len(words) != OVERLAY_STREAM_WORDS:
        raise RuntimeError(
            f"overlay stream is {len(words)} words, expected "
            f"{OVERLAY_STREAM_WORDS}"
        )
    return words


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

    overlay_enabled = layout.config.overlay_ready
    gover4 = gover6 = []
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
        (gh, gp, gw, gpre, gatt, gover4, gover6,
         ge) = split_stream_attention(words, groups)
        prelude_entries = patches(gp, "prelude")
        group_entries = patches(gw, "group", ("config", "input", "out"))
        preprocess_entries = patches(gpre, "preprocess")
        attention_entries = patches(gatt, "attention")
        assembled = [gp, gw, gpre, gatt]
        counts = [len(gp), len(gw), len(gpre), len(gatt)]
        if overlay_enabled:
            assembled.extend([gover4, gover6])
            counts.extend([len(gover4), len(gover6)])
        assembled.append(ge)
        counts.append(len(ge))
        one = assemble(gh, assembled, counts)
        chunks = (
            ("prelude", gp),
            ("group", gw),
            ("preprocess", gpre),
            ("attention", gatt),
            ("epilogue", ge),
        )
    if not np.array_equal(one, words):
        raise RuntimeError("train rebuild is not exact")

    overlay = {
        "enabled": int(overlay_enabled),
        "program_words": 1,
        "stream_words": 0,
        "streams": [0],
        "q4_words": [0],
        "q6_words": [0],
        "q4_ops": 0,
        "q6_ops": 0,
        "q4_patches": [],
        "q6_patches": [],
    }
    if overlay_enabled:
        q4_image = _compile_overlay_image(Q4_0_KERNEL, early_return)
        q6_image = _compile_overlay_image(Q6_K_KERNEL, early_return)
        q4_stream = _encode_overlay_stream(q4_image, BCAST_CTRL_PACKET_ID)
        q6_stream = _encode_overlay_stream(q6_image, BCAST_CTRL_PACKET_ID)
        overlay = {
            "enabled": 1,
            "program_words": OVERLAY_PROGRAM_WORDS,
            "stream_words": OVERLAY_STREAM_WORDS,
            "streams": q4_stream + q6_stream,
            "q4_words": op_words(gover4),
            "q6_words": op_words(gover6),
            "q4_ops": len(gover4),
            "q6_ops": len(gover6),
            "q4_patches": patches(gover4, "overlay_q4"),
            "q6_patches": patches(gover6, "overlay_q6"),
        }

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
        overlay=overlay,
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
