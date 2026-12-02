#!/usr/bin/env python3
"""Explore Q4_0 dequantization + bf16 mmul formulations on AIE2P.

`aie::mmul` is emulated on XDNA2: every bf16 shape expands to element-wise
vector MACs, and the generic interface rebuilds its operand broadcasts on each
call.  This standalone prototype keeps the operands in the compute tile's L1
(`Buffer(initial_value=...)`) and brackets only the kernel body with
`event0()`/`event1()`, so the probes compare dequantization and mmul structure
without host transfers or launch overhead.

Q4_0 tile shapes are included:

- `256x16`: the production transport tile, 64-row records (two native
  blocks per record).
- `32x32`: one native Q4_0 block deep and four column tiles wide, so no
  record straddles a block boundary.
- `64x32` and `64x16`: two native blocks deep, for the N-major scalar probes
  below.  The `64x16` shape is the single-tile tail of a `64x32` pair.

Four four-row activation groups are processed per invocation, so the
weight-reuse probes can amortise one dequantization over two or four groups.

Two probes use the scalar form of `aie::mac(accumulator, weights, input)` so a
dequantized row of 32 output columns is applied to one input scalar without
building an input broadcast:

- `fused_64x32`: one N-major 64x32 tile, scales per block then 16 payload bytes
  per K row.
- `fused_pair_64x16`: two independent N-major 64x16 tiles, reconstructed as one
  32-lane row; on a `64x16` shape the same code runs the single-tile tail and
  stores only the low 16 lanes of the 32-lane product.

The `_pipe` probes select the same variants but run the K sweep through
`aie::pipelined_loop`, trading a few cycles for a much smaller kernel.

Nothing here imports `src/`.  The Python side packs canonical Q4_0 blocks into
the tile and builds the NumPy reference; the C++ side is
`mmul_q4_0.aie.cc`.

usage:
  python mmul_q4_0.py --list
  python mmul_q4_0.py
  python mmul_q4_0.py --shape 32x32 --probe fused_separate
  python mmul_q4_0.py --probe reuse_all_mmul8
"""

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bench_common  # noqa: E402

KERNEL = HERE / "mmul_q4_0.aie.cc"
TRACE_SIZE = 1 << 20

GROUP_ROWS = 4
ROW_GROUPS = 4
INPUT_ROWS = GROUP_ROWS * ROW_GROUPS
TILE_COLS = 8
BLOCK_ROWS = 32
BLOCKS_BYTES = 18
SCALE_BYTES_PER_BLOCK = TILE_COLS * 2
PAYLOAD_BYTES_PER_BLOCK = 8 * 16


@dataclass(frozen=True)
class Shape:
    name: str
    rows: int
    cols: int
    record_rows: int

    @property
    def cols_tiles(self):
        return self.cols // TILE_COLS

    @property
    def cols_pairs(self):
        return self.cols // 16

    @property
    def rows_records(self):
        return self.rows // self.record_rows

    @property
    def rows_records_per_tile(self):
        return min(self.rows_records, 256 // self.record_rows)

    @property
    def blocks_per_record(self):
        return self.record_rows // BLOCK_ROWS

    @property
    def tiles_per_block(self):
        return BLOCK_ROWS // 8

    @property
    def record_bytes(self):
        # Keep the payload region 32-byte aligned for load_v<32>.
        return 32 + self.blocks_per_record * PAYLOAD_BYTES_PER_BLOCK

    @property
    def records_per_transport_tile(self):
        return 16 // TILE_COLS

    @property
    def transport_tile_bytes(self):
        return (
            self.rows_records_per_tile
            * self.records_per_transport_tile
            * self.record_bytes
        )

    @property
    def weight_tiles(self):
        return (
            self.cols_tiles
            * self.rows_records
            * self.blocks_per_record
            * self.tiles_per_block
        )

    @property
    def dequant_bf16(self):
        return self.weight_tiles * 64

    @property
    def mmul_floats(self):
        return ROW_GROUPS * self.cols_tiles * 32

    @property
    def out_floats(self):
        # The dequant-only probe stores bf16 tiles in the same f32 buffer.
        # Staged probes sweep up to 32 input vectors.
        return max(self.mmul_floats, self.dequant_bf16 // 2, 32 * 32)


SHAPES = [
    Shape("256x16", 256, 16, 64),
    Shape("32x32", 32, 32, 32),
    Shape("64x32", 64, 32, 64),
    Shape("64x16", 64, 16, 64),
]


@dataclass(frozen=True)
class Probe:
    name: str
    variant: int
    note: str
    loop: int = 0
    peel: tuple[int, int, int] = (2, 1, 0)

    @property
    def dequant_only(self):
        return self.variant == 0

    @property
    def mmul_only(self):
        return self.variant == 1

    @property
    def row_mac(self):
        return self.variant == 7

    @property
    def staged(self):
        return self.variant in (8, 9, 10, 11)

    @property
    def stage_nmajor(self):
        return self.variant in (10, 11)

    @property
    def scalar_tile(self):
        return self.variant == 13

    @property
    def scalar_pair(self):
        return self.variant == 14

    @property
    def scalar(self):
        return self.scalar_tile or self.scalar_pair


PROBES = [
    Probe("dequant_only", 0, "weights only, no mmul"),
    Probe("mmul_only", 1, "pre-dequantized weights, no decode"),
    Probe("fused_separate", 2, "baseline: decode per row group"),
    Probe("manual_2col", 3, "shared A broadcasts across two columns"),
    Probe("reuse_pair_mmul4", 4, "one decode per two groups, 4x8x8"),
    Probe("reuse_pair_mmul8", 5, "one decode per two groups, 8x8x8"),
    Probe("reuse_all_mmul8", 6, "one decode per four groups, 8x8x8"),
    Probe("row_mac_2x32", 7, "no mmul: 2x32 weights, four-row MAC batch"),
    Probe("stage_kmajor", 8, "decode all, apply from K-major scratch"),
    Probe("stage_kmajor_fused", 9, "decode+store+apply vector 0, then rest"),
    Probe("stage_nmajor", 10, "decode all, apply from N-major scratch"),
    Probe("stage_nmajor_fused", 11, "decode+store+apply vector 0, then rest"),
    Probe("manual_elem32", 12, "mul_elem_32/mac_elem_32, hoisted accumulators"),
    Probe("fused_64x32", 13, "N-major 64x32 tile, scalar mac"),
    Probe("fused_pair_64x16", 14, "two N-major 64x16 tiles, scalar mac + tail"),
    Probe("fused_64x32_pipe", 13, "pipelined K loop", loop=1,
          peel=(1, 0, 0)),
    Probe("fused_pair_64x16_pipe", 14, "pipelined K loop + tail", loop=1,
          peel=(1, 0, 0)),
]


def make_raw(shape, seed):
    """Canonical column-major GGUF Q4_0 bytes, including subnormal scales."""
    rng = np.random.default_rng(seed)
    blocks_per_col = shape.rows // BLOCK_ROWS
    raw = np.empty(
        shape.cols * blocks_per_col * BLOCKS_BYTES, dtype=np.uint8
    )
    offset = 0
    for col in range(shape.cols):
        for block in range(blocks_per_col):
            quant = rng.integers(0, 16, BLOCK_ROWS, dtype=np.uint8)
            edge = (0x0001, 0x03FF, 0x8001, 0x83FF, 0x0200, 0x8200)
            if block == 0 and col < len(edge):
                bits = edge[col]
            else:
                if rng.random() < 0.5:
                    bits = int(rng.integers(1, 0x0400))
                else:
                    bits = int(
                        np.array([rng.uniform(0.02, 2.0)], dtype=np.float16)
                        .view(np.uint16)[0]
                    )
                if rng.random() < 0.5:
                    bits |= 0x8000
            raw[offset : offset + 2] = np.array(
                [bits], dtype=np.uint16
            ).view(np.uint8)
            raw[offset + 2 : offset + BLOCKS_BYTES] = (
                quant[:16] | (quant[16:] << 4)
            )
            offset += BLOCKS_BYTES
    return raw


def repack(raw, shape):
    """Canonical bytes -> packed transport tile(s) for one tile shape."""
    packed = np.zeros(
        shape.cols_pairs * shape.transport_tile_bytes, dtype=np.uint8
    )
    src_stride = (shape.rows // BLOCK_ROWS) * BLOCKS_BYTES
    for cols_tile in range(shape.cols_tiles):
        col_pair = cols_tile // 2
        local_col = cols_tile % 2
        for row_record in range(shape.rows_records):
            local_row = row_record % shape.rows_records_per_tile
            rows_tile = row_record // shape.rows_records_per_tile
            tile = (
                rows_tile * shape.cols_pairs + col_pair
            ) * shape.transport_tile_bytes
            record = (
                tile + (local_col * shape.rows_records_per_tile + local_row)
                * shape.record_bytes
            )
            for block in range(shape.blocks_per_record):
                payloads = record + 32 + block * 128
                scales = record + block * SCALE_BYTES_PER_BLOCK
                for c in range(TILE_COLS):
                    col_index = cols_tile * TILE_COLS + c
                    block_index = row_record * shape.blocks_per_record + block
                    src = col_index * src_stride + block_index * BLOCKS_BYTES
                    packed[scales + c * 2 : scales + c * 2 + 2] = raw[
                        src : src + 2
                    ]
                    for payload_index in range(8):
                        payload = payloads + payload_index * 16
                        for payload_row in range(4):
                            block_row = payload_index * 4 + payload_row
                            if block_row < 16:
                                quant = raw[src + 2 + block_row] & 0x0F
                            else:
                                quant = raw[src + 2 + block_row - 16] >> 4
                            signed = (int(quant) - 8) & 0x0F
                            byte_index = payload + payload_row * 4 + c // 2
                            if c % 2 == 0:
                                packed[byte_index] = (
                                    packed[byte_index] & 0xF0
                                ) | signed
                            else:
                                packed[byte_index] = (
                                    packed[byte_index] & 0x0F
                                ) | (signed << 4)
    return packed


def dequant_weights(raw, shape):
    """Canonical Q4_0 -> [rows][cols] f32 weights."""
    blocks_per_col = shape.rows // BLOCK_ROWS
    blocks = raw.reshape(shape.cols, blocks_per_col, BLOCKS_BYTES)
    weights = np.empty((shape.rows, shape.cols), dtype=np.float32)
    for col in range(shape.cols):
        for block in range(blocks_per_col):
            payload = blocks[col, block, 2:]
            scale = np.frombuffer(
                blocks[col, block, :2].tobytes(), dtype=np.float16
            )[0].astype(np.float32)
            quant = np.empty(BLOCK_ROWS, dtype=np.int16)
            quant[:16] = payload & 0x0F
            quant[16:] = payload >> 4
            start = block * BLOCK_ROWS
            weights[start : start + BLOCK_ROWS, col] = (
                quant.astype(np.float32) - 8.0
            ) * scale
    return weights


def dequant_order(weights, shape):
    """Expected DEQUANT_ONLY stream: [col tile][record][block][tile][64]."""
    tiles = []
    for cols_tile in range(shape.cols_tiles):
        for record in range(shape.rows_records):
            for block in range(shape.blocks_per_record):
                for tile in range(shape.tiles_per_block):
                    row = (
                        record * shape.record_rows
                        + block * BLOCK_ROWS
                        + tile * 8
                    )
                    col = cols_tile * TILE_COLS
                    tiles.append(
                        weights[row : row + 8, col : col + 8]
                        .reshape(-1)
                        .astype(bfloat16)
                    )
    return np.concatenate(tiles)


def make_rowmac_packing(raw, shape):
    """Native 32x32 layout: 32 column scales, then 2x32 row-pair payloads."""
    if shape.rows != 32 or shape.cols != 32:
        raise ValueError("row_mac_2x32 is defined for 32x32 only")
    packed = np.zeros(64 + (shape.rows // 2) * 32, dtype=np.uint8)
    stride = (shape.rows // BLOCK_ROWS) * BLOCKS_BYTES
    for c in range(shape.cols):
        src = c * stride
        packed[c * 2 : c * 2 + 2] = raw[src : src + 2]
    for pair in range(shape.rows // 2):
        for row_in_pair in range(2):
            row = pair * 2 + row_in_pair
            for c in range(shape.cols):
                src = c * stride
                if row < 16:
                    quant = raw[src + 2 + row] & 0x0F
                else:
                    quant = raw[src + 2 + row - 16] >> 4
                signed = (int(quant) - 8) & 0x0F
                byte = 64 + pair * 32 + row_in_pair * 16 + c // 2
                if c % 2 == 0:
                    packed[byte] = (packed[byte] & 0xF0) | signed
                else:
                    packed[byte] = (packed[byte] & 0x0F) | (signed << 4)
    return packed


def make_rowmac_loop_packing(raw, shape):
    """Native 32x32 layout: 32 scales, then one 32-column row per K."""
    if shape.rows != 32 or shape.cols != 32:
        raise ValueError("row_mac_loop is defined for 32x32 only")
    packed = np.zeros(64 + shape.rows * 16, dtype=np.uint8)
    stride = (shape.rows // BLOCK_ROWS) * BLOCKS_BYTES
    for c in range(shape.cols):
        src = c * stride
        packed[c * 2 : c * 2 + 2] = raw[src : src + 2]
    for k in range(shape.rows):
        for c in range(shape.cols):
            src = c * stride
            if k < 16:
                quant = raw[src + 2 + k] & 0x0F
            else:
                quant = raw[src + 2 + k - 16] >> 4
            signed = (int(quant) - 8) & 0x0F
            byte = 64 + k * 16 + c // 2
            if c % 2 == 0:
                packed[byte] = (packed[byte] & 0xF0) | signed
            else:
                packed[byte] = (packed[byte] & 0x0F) | (signed << 4)
    return packed


def make_stage_nmajor_packing(raw, shape):
    """32 scales, then one 32-value column of K weights per output column."""
    if shape.rows != 32 or shape.cols != 32:
        raise ValueError("staged decode is defined for 32x32 only")
    packed = np.zeros(64 + shape.cols * 16, dtype=np.uint8)
    stride = (shape.rows // BLOCK_ROWS) * BLOCKS_BYTES
    for c in range(shape.cols):
        src = c * stride
        packed[c * 2 : c * 2 + 2] = raw[src : src + 2]
    for n in range(shape.cols):
        for k in range(shape.rows):
            src = n * stride
            if k < 16:
                quant = raw[src + 2 + k] & 0x0F
            else:
                quant = raw[src + 2 + k - 16] >> 4
            signed = (int(quant) - 8) & 0x0F
            byte = 64 + n * 16 + k // 2
            if k % 2 == 0:
                packed[byte] = (packed[byte] & 0xF0) | signed
            else:
                packed[byte] = (packed[byte] & 0x0F) | (signed << 4)
    return packed


def make_nmajor_packing(raw, shape, tile_cols):
    """Canonical bytes -> N-major tiles for the scalar-mac probes.

    Each tile holds `tile_cols` output columns: block-major fp16 scales, then
    one 16-byte record per K row.  A 16-column row only needs 8 bytes but is
    padded to 16 so every 128-bit load is aligned.  Consecutive tiles are
    independent, so a 64x32 probe built with `tile_cols=16` can be run as a
    pair or as a single-tile tail.
    """
    if (
        shape.rows % BLOCK_ROWS
        or tile_cols % 16
        or shape.cols % tile_cols
    ):
        raise ValueError("N-major tiles need whole blocks and column pairs")
    blocks = shape.rows // BLOCK_ROWS
    src_stride = blocks * BLOCKS_BYTES
    row_bytes = max(16, tile_cols // 2)
    tile_bytes = blocks * tile_cols * 2 + shape.rows * row_bytes
    tiles = shape.cols // tile_cols
    packed = np.zeros(tiles * tile_bytes, dtype=np.uint8)
    for tile in range(tiles):
        base = tile * tile_bytes
        offset = base
        for block in range(blocks):
            for c in range(tile_cols):
                col = tile * tile_cols + c
                src = col * src_stride + block * BLOCKS_BYTES
                packed[offset : offset + 2] = raw[src : src + 2]
                offset += 2
        row_base = base + blocks * tile_cols * 2
        for k in range(shape.rows):
            block = k // BLOCK_ROWS
            block_row = k % BLOCK_ROWS
            row = row_base + k * row_bytes
            for c in range(tile_cols):
                col = tile * tile_cols + c
                src = col * src_stride + block * BLOCKS_BYTES
                if block_row < 16:
                    quant = raw[src + 2 + block_row] & 0x0F
                else:
                    quant = raw[src + 2 + block_row - 16] >> 4
                signed = (int(quant) - 8) & 0x0F
                byte = row + c // 2
                if c % 2 == 0:
                    packed[byte] = (packed[byte] & 0xF0) | signed
                else:
                    packed[byte] = (packed[byte] & 0x0F) | (signed << 4)
    return packed


def make_inputs(shape, seed):
    rng = np.random.default_rng(seed + 1000)
    rows = rng.integers(-4, 5, (INPUT_ROWS, shape.rows)).astype(np.float32)
    packed = np.concatenate(
        [
            rows[
                group * GROUP_ROWS : (group + 1) * GROUP_ROWS,
                tile * 8 : (tile + 1) * 8,
            ].reshape(-1)
            for group in range(ROW_GROUPS)
            for tile in range(shape.rows // 8)
        ]
    )
    return rows.astype(bfloat16), packed.astype(bfloat16)


def mmul_order(expected, shape):
    """[rows][cols] f32 -> [row group][column tile][4][8]."""
    return (
        expected.reshape(
            ROW_GROUPS, GROUP_ROWS, shape.cols_tiles, TILE_COLS
        )
        .transpose(0, 2, 1, 3)
        .reshape(-1)
    )


def build_case(shape, seed):
    raw = make_raw(shape, seed)
    packed = repack(raw, shape)
    weights = dequant_weights(raw, shape)
    weights_bf16 = weights.astype(bfloat16)
    dequant_flat = dequant_order(weights, shape)
    inputs_rows, packed_inputs = make_inputs(shape, seed)
    expected_matrix = inputs_rows.astype(np.float32) @ weights_bf16.astype(
        np.float32
    )
    case = {
        "packed": packed,
        "weights_flat": dequant_flat,
        "inputs": packed_inputs,
        "expected_mmul": mmul_order(expected_matrix, shape),
        "expected_scalar": expected_matrix.reshape(-1),
    }
    if shape.rows == 64 and shape.cols == 32:
        case["scalar32_packed"] = make_nmajor_packing(raw, shape, 32)
    if shape.rows == 64 and shape.cols in (16, 32):
        case["scalar16_packed"] = make_nmajor_packing(raw, shape, 16)
    if shape.rows == 32 and shape.cols == 32:
        case["rowmac_packed"] = make_rowmac_packing(raw, shape)
        case["stage_kmajor_packed"] = make_rowmac_loop_packing(raw, shape)
        case["stage_nmajor_packed"] = make_stage_nmajor_packing(raw, shape)
        case["rowmac_inputs"] = inputs_rows.astype(bfloat16).reshape(-1)
        case["expected_rowmac"] = expected_matrix.reshape(
            ROW_GROUPS, GROUP_ROWS, shape.cols
        ).reshape(-1)
        stage_rng = np.random.default_rng(seed + 2000)
        stage_rows = stage_rng.integers(-4, 5, (32, shape.rows)).astype(
            np.float32
        )
        stage_expected = stage_rows @ weights_bf16.astype(np.float32)
        case["stage_inputs"] = stage_rows.astype(bfloat16).reshape(-1)
        case["expected_stage"] = stage_expected.reshape(-1)
    return case


def build_program(probe, shape, case, stage_inputs=1):
    from aie import iron
    from aie.iron import (
        Buffer,
        ExternalFunction,
        ObjectFifo,
        Out,
        Program,
        Runtime,
        Worker,
    )
    from aie.iron.device import NPU2
    flags = [
        f"-DMMUL_Q4_0_VARIANT={probe.variant}",
        f"-DBENCH_ROWS={shape.rows}",
        f"-DBENCH_COLS={shape.cols}",
        f"-DBENCH_RECORD_ROWS={shape.record_rows}",
    ]
    if probe.staged:
        flags.append(f"-DSTAGE_INPUTS={stage_inputs}")
    if probe.scalar:
        flags.append(f"-DSCALAR_LOOP={probe.loop}")
        if probe.loop:
            front, back, preamble = probe.peel
            flags.append(f"-DSCALAR_PEEL_FRONT={front}")
            flags.append(f"-DSCALAR_PEEL_BACK={back}")
            flags.append(f"-DSCALAR_PREAMBLE={preamble}")
    input_count = 32 if probe.staged else INPUT_ROWS
    inputs_ty = np.ndarray[
        (input_count * shape.rows,), np.dtype[bfloat16]
    ]
    out_ty = np.ndarray[(shape.out_floats,), np.dtype[np.float32]]
    scratch_ty = np.ndarray[(32 * 32,), np.dtype[bfloat16]]

    if probe.mmul_only:
        initial_weights = np.frombuffer(
            case["weights_flat"].tobytes(), dtype=np.uint8
        ).copy()
    elif probe.scalar_tile:
        initial_weights = case["scalar32_packed"]
    elif probe.scalar_pair:
        initial_weights = case["scalar16_packed"]
    elif probe.staged:
        initial_weights = (
            case["stage_nmajor_packed"]
            if probe.stage_nmajor
            else case["stage_kmajor_packed"]
        )
    elif probe.row_mac:
        initial_weights = case["rowmac_packed"]
    else:
        initial_weights = case["packed"]
    if probe.staged:
        initial_inputs = case["stage_inputs"]
    elif probe.row_mac:
        initial_inputs = case["rowmac_inputs"]
    else:
        initial_inputs = case["inputs"]
    packed_ty = np.ndarray[(initial_weights.size,), np.dtype[np.uint8]]

    def build_program(
        out: Out,
        *,
        trace_size: iron.CompileTime[np.int32] = 0,
        trace_config: iron.CompileTime[object] = None,
    ):
        weights_buf = Buffer(
            packed_ty, initial_value=initial_weights, name="packed"
        )
        inputs_buf = Buffer(
            inputs_ty, initial_value=initial_inputs, name="inputs"
        )
        scratch_buf = Buffer(
            scratch_ty,
            initial_value=np.zeros(32 * 32, dtype=bfloat16),
            name="scratch",
        )
        object_tag = f"{shape.name}_{probe.name}"
        if probe.loop:
            front, back, preamble = probe.peel
            object_tag += f"_p{front}{back}{preamble}"
        kernel = ExternalFunction(
            "mmul_q4_0",
            object_file_name=(
                f"mmul_q4_0_{object_tag}_{stage_inputs}.o"
                if probe.staged
                else f"mmul_q4_0_{object_tag}.o"
            ),
            source_file=str(KERNEL),
            arg_types=[packed_ty, inputs_ty, out_ty, scratch_ty],
            compile_flags=flags,
        )
        out_fifo = ObjectFifo(out_ty, name="out", depth=1)

        def core_body(weights, inputs, out_prod, scratch, kernel):
            out_buf = out_prod.acquire(1)
            kernel(weights, inputs, out_buf, scratch)
            out_prod.release(1)

        worker = Worker(
            core_body,
            [weights_buf, inputs_buf, out_fifo.prod(), scratch_buf, kernel],
            trace=1,
            stack_size=8192,
        )

        def sequence(out_buf, out_cons):
            out_cons.drain(out_buf, wait=True)

        runtime = Runtime(sequence, [out_ty, out_fifo.cons()])
        program = Program(NPU2(), runtime, [worker])
        if trace_size > 0:
            program.enable_trace(trace_size, workers=[worker])
        return program.resolve_program()

    return iron.jit(source_files=[str(KERNEL)], compile_flags=flags)(
        build_program
    )


def check(probe, out, case, shape, stage_inputs=1):
    out = np.asarray(out)
    if probe.dequant_only:
        actual = out.view(np.uint8).view(bfloat16)[: shape.dequant_bf16]
        expected = case["weights_flat"]
        error = np.abs(actual.astype(np.float32) - expected.astype(np.float32))
        return float(error.max()), "exact" if not error.max() else "mismatch"

    if probe.scalar:
        count = ROW_GROUPS * GROUP_ROWS * shape.cols
        actual = out[:count]
        expected = case["expected_scalar"][:count]
    elif probe.staged:
        count = stage_inputs * shape.cols
        actual = out[:count]
        expected = case["expected_stage"][:count]
    elif probe.row_mac:
        actual = out[: ROW_GROUPS * GROUP_ROWS * shape.cols]
        expected = case["expected_rowmac"]
    else:
        actual = out[: shape.mmul_floats]
        expected = case["expected_mmul"]
    error = np.abs(actual.astype(np.float32) - expected.astype(np.float32))
    scale = max(float(np.max(np.abs(expected))), 1e-9)
    return float(error.max()), f"{float(error.max()) / scale:.2e} rel"


def parse_intervals(path):
    """Parse event0/event1 intervals, tolerating an unflushed final event."""
    with open(path) as trace_file:
        data = json.load(trace_file)
    by_tile = defaultdict(list)
    for entry in data:
        if entry.get("ph") != "B":
            continue
        name = entry.get("name")
        if name not in ("INSTR_EVENT_0", "INSTR_EVENT_1"):
            continue
        by_tile[entry.get("pid", 0)].append((entry["ts"], name))
    intervals = []
    for events in by_tile.values():
        events.sort()
        stack = []
        for timestamp, name in events:
            if name == "INSTR_EVENT_0":
                stack.append(timestamp)
            elif stack:
                intervals.append((stack.pop(), timestamp))
    return intervals


def run(probe, shape, case, repeat, stage_inputs=1):
    from aie import iron
    from aie.utils.trace import TraceConfig

    program = build_program(probe, shape, case, stage_inputs)
    out = iron.zeros((shape.out_floats,), dtype=np.float32)
    trace_file = bench_common.TMP_ROOT / f"{shape.name}_{probe.name}.txt"
    trace_json = bench_common.TMP_ROOT / f"{shape.name}_{probe.name}.json"
    trace_config = TraceConfig(trace_size=TRACE_SIZE, trace_file=str(trace_file))

    best = None
    last_error = None
    result = None
    attempts = max(3, repeat)
    for _ in range(attempts):
        program(
            out,
            trace_size=TRACE_SIZE,
            trace_config=trace_config,
        )
        try:
            trace_config.trace_to_json(
                trace_config.physical_mlir_path, str(trace_json)
            )
            intervals = parse_intervals(trace_json)
            # Ignore the trailing empty pair used to flush the stream.
            measured = [
                end - start
                for start, end in intervals
                if end - start >= 32
            ]
            if not measured:
                raise RuntimeError("no complete trace intervals")
            cycles = sum(measured)
        except (RuntimeError, ValueError) as exc:
            last_error = exc
            continue
        result = np.asarray(out).copy()
        best = cycles if best is None else min(best, cycles)
        if repeat <= 1:
            break
    if best is None:
        raise last_error or RuntimeError("trace capture failed")
    error, note = check(probe, result, case, shape, stage_inputs)
    return best, error, note


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--shape",
        action="append",
        default=[],
        help="run only this tile shape (repeatable)",
    )
    parser.add_argument(
        "--probe", action="append", default=[], help="run only this probe"
    )
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument(
        "--stage-inputs",
        default="1,2,4,8,16,32",
        help="comma-separated input-vector counts for staged probes",
    )
    parser.add_argument(
        "--peel",
        default=None,
        help="front,back,preamble loop_options for _pipe probes",
    )
    parser.add_argument("--json", default=None)
    args = parser.parse_args(argv)

    if args.list:
        for shape in SHAPES:
            print(f"{shape.name:<10} record_rows={shape.record_rows}")
        for probe in PROBES:
            print(f"{probe.name:<20} {probe.note}")
        return 0
    if not bench_common.npu_available():
        print("ERROR: no NPU device available")
        return 1

    shapes = [s for s in SHAPES if not args.shape or s.name in args.shape]
    missing_shapes = set(args.shape) - {s.name for s in shapes}
    if missing_shapes:
        print(f"unknown shape(s): {', '.join(sorted(missing_shapes))}")
        return 2
    selected = [p for p in PROBES if not args.probe or p.name in args.probe]
    missing = set(args.probe) - {p.name for p in selected}
    if missing:
        print(f"unknown probe(s): {', '.join(sorted(missing))}")
        return 2
    if args.peel:
        try:
            peel = tuple(int(value) for value in args.peel.split(","))
        except ValueError:
            print("--peel needs three comma-separated integers")
            return 2
        if len(peel) != 3:
            print("--peel needs front,back,preamble")
            return 2
        selected = [
            replace(probe, peel=peel) if probe.loop else probe
            for probe in selected
        ]
    if not shapes or not selected:
        raise SystemExit("no probe selected")
    stage_counts = [
        int(value) for value in args.stage_inputs.split(",") if value.strip()
    ]

    rows = []
    for shape in shapes:
        case = build_case(shape, args.seed)
        print(
            f"\n{shape.name}: {shape.rows}x{shape.cols} Q4_0 tile, "
            f"{shape.record_rows}-row records, {ROW_GROUPS} x "
            f"{GROUP_ROWS}-row groups, best of {max(1, args.repeat)}"
        )
        print(
            f"{'probe':<24} {'cycles':>8} {'cyc/group':>10} "
            f"{'weights/cyc':>12} {'max err':>10}  notes"
        )
        print("-" * 96)
        for probe in selected:
            if (probe.row_mac or probe.staged) and not (
                shape.rows == 32 and shape.cols == 32
            ):
                continue
            if probe.scalar_tile and not (
                shape.rows == 64 and shape.cols == 32
            ):
                continue
            if probe.scalar_pair and not (
                shape.rows == 64 and shape.cols in (16, 32)
            ):
                continue
            counts = stage_counts if probe.staged else [1]
            for stage_inputs in counts:
                cycles, error, note = run(
                    probe, shape, case, args.repeat, stage_inputs
                )
                weights_per_cycle = (shape.rows * shape.cols) / cycles
                label = (
                    f"{probe.name}@{stage_inputs}"
                    if probe.staged
                    else probe.name
                )
                rows.append(
                    {
                        "shape": shape.name,
                        "probe": probe.name,
                        "stage_inputs": stage_inputs if probe.staged else None,
                        "cycles": cycles,
                        "cycles_per_group": cycles / ROW_GROUPS,
                        "weights_per_cycle": weights_per_cycle,
                        "max_error": error,
                        "note": note,
                    }
                )
                print(
                    f"{label:<24} {cycles:8d} "
                    f"{cycles / ROW_GROUPS:10.1f} "
                    f"{weights_per_cycle:12.2f} {error:10.3g}  {note}"
                )

    if args.json:
        with open(args.json, "w") as out_file:
            json.dump(
                {"seed": args.seed, "rows": rows},
                out_file,
                indent=1,
            )
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
