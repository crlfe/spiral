#pragma once

#include <stdint.h>

#include <aie_api/aie.hpp>
#include <aie_api/utils.hpp>

#include "quants/common/mmul.aie.h"
#include "quants/q4_0/layout.h"
#include "quants/q4_0/unpack.aie.h"

namespace spiral::quants::q4_0 {

// Fused unpack and mmul for a 256-row x 16-column transport tile. Two column
// tiles are processed together to expose independent mmul accumulators. The
// caller must zero outputs and select aie::rounding_mode::conv_even before
// calling this.
template <int weights_rows, int weights_cols>
inline void unpack_mmul(const uint8_t* packed,
                        const bfloat16* inputs,
                        float* outputs) {
  static_assert(weights_rows % kTransportTileRows == 0,
                "weights_rows must be a multiple of the transport tile");
  static_assert(weights_cols % kTransportTileCols == 0,
                "weights_cols must cover whole 16-column tiles");

  constexpr int kColsTiles = weights_cols / kTileCols;
  constexpr int kColsPairs = weights_cols / kTransportTileCols;
  constexpr int kRowsRecords = weights_rows / kRecordRows;
  constexpr int kTilesPerBlock = kBlockRows / spiral::quants::kMmulWeightsRows;
  constexpr int kMmulInputsElems = spiral::quants::kMmulInputsElems;
  constexpr int kMmulOutputsElems = spiral::quants::kMmulOutputsElems;
  using InputVec = aie::vector<bfloat16, kMmulInputsElems>;
  using OutputVec = aie::vector<float, kMmulOutputsElems>;

  const auto input_tiles = reinterpret_cast<const InputVec*>(inputs);
  auto output_tiles = reinterpret_cast<OutputVec*>(outputs);

  for (int weights_cols_tile = 0; weights_cols_tile < kColsTiles;
       weights_cols_tile += 2) {
    OutputVec* outputs_tile0 = output_tiles + weights_cols_tile;
    OutputVec* outputs_tile1 = outputs_tile0 + 1;
    const int col_pair = weights_cols_tile / 2;

    for (int weights_rows_record = 0; weights_rows_record < kRowsRecords;
         ++weights_rows_record) {
      const int local_row = weights_rows_record % kRowsRecordsPerTile;
      const int rows_tile = weights_rows_record / kRowsRecordsPerTile;
      const uint8_t* tile =
          packed + (rows_tile * kColsPairs + col_pair) *
                       kPackedTransportTileBytes;
      const uint8_t* payloads0 = record_payloads(tile, 0, local_row);
      const uint8_t* payloads1 = record_payloads(tile, 1, local_row);
      const uint8_t* scales0 = record_scales(tile, 0, local_row);
      const uint8_t* scales1 = record_scales(tile, 1, local_row);

      const int weights_rows_start = weights_rows_record * kRecordRows;
      const InputVec* inputs_slice =
          input_tiles + weights_rows_start / spiral::quants::kMmulWeightsRows;

      MMUL accumulator0(*outputs_tile0);
      MMUL accumulator1(*outputs_tile1);

      // Both column records contribute 16 scales each; decode all 32 once.
      aie::vector<bfloat16, 32> hi32;
      aie::vector<bfloat16, 32> lo32;
      split_fp16x32_exact(scales0, scales1, hi32, lo32);

#pragma unroll
      for (int block = 0; block < kBlocksPerRecord; ++block) {
        aie::vector<bfloat16, kMmulWeightsElems> hi0;
        aie::vector<bfloat16, kMmulWeightsElems> lo0;
        aie::vector<bfloat16, kMmulWeightsElems> hi1;
        aie::vector<bfloat16, kMmulWeightsElems> lo1;
        detail::expand_scale64(hi32, block, hi0);
        detail::expand_scale64(lo32, block, lo0);
        detail::expand_scale64(hi32, kBlocksPerRecord + block, hi1);
        detail::expand_scale64(lo32, kBlocksPerRecord + block, lo1);

#pragma unroll
        for (int tile_index = 0; tile_index < kTilesPerBlock; ++tile_index) {
          const int absolute_tile = block * kTilesPerBlock + tile_index;
          const InputVec& inputs_tile = inputs_slice[absolute_tile];

          spiral::quants::mmul_weights_tile(
              accumulator0, inputs_tile,
              detail::dequantize_tile(payloads0, block, tile_index, hi0, lo0));
          spiral::quants::mmul_weights_tile(
              accumulator1, inputs_tile,
              detail::dequantize_tile(payloads1, block, tile_index, hi1, lo1));
        }
      }

      *outputs_tile0 = accumulator0.template to_vector<float>();
      *outputs_tile1 = accumulator1.template to_vector<float>();
    }
  }
}

// Fused unpack and mmul for one 64-row record pair per 16-column tile: two
// 288-byte records, the first for columns 0-7 and the second for 8-15. This is
// the single-record form used when the host extracts 64-row tiles from the
// canonical 256-row transport. The caller must zero outputs and select
// `aie::rounding_mode::conv_even` before calling this.
template <int weights_cols>
inline void unpack_mmul_64(const uint8_t* packed,
                           const bfloat16* inputs,
                           float* outputs) {
  static_assert(weights_cols % kTransportTileCols == 0,
                "weights_cols must cover whole 16-column tiles");

  constexpr int kColsPairs = weights_cols / kTransportTileCols;
  constexpr int kTilesPerBlock = kBlockRows / spiral::quants::kMmulWeightsRows;
  constexpr int kMmulInputsElems = spiral::quants::kMmulInputsElems;
  constexpr int kMmulOutputsElems = spiral::quants::kMmulOutputsElems;
  using InputVec = aie::vector<bfloat16, kMmulInputsElems>;
  using OutputVec = aie::vector<float, kMmulOutputsElems>;

  const auto input_tiles = reinterpret_cast<const InputVec*>(inputs);
  auto output_tiles = reinterpret_cast<OutputVec*>(outputs);

  for (int col_pair = 0; col_pair < kColsPairs; ++col_pair) {
    const uint8_t* tile = packed + col_pair * 2 * kPackedRecordBytes;
    const uint8_t* scales0 = tile;
    const uint8_t* payloads0 = tile + kPackedScalesPerRecordBytes;
    const uint8_t* scales1 = tile + kPackedRecordBytes;
    const uint8_t* payloads1 = scales1 + kPackedScalesPerRecordBytes;

    OutputVec* outputs_tile0 = output_tiles + 2 * col_pair;
    OutputVec* outputs_tile1 = outputs_tile0 + 1;

    MMUL accumulator0(*outputs_tile0);
    MMUL accumulator1(*outputs_tile1);

    aie::vector<bfloat16, 32> hi32;
    aie::vector<bfloat16, 32> lo32;
    split_fp16x32_exact(scales0, scales1, hi32, lo32);

#pragma unroll
    for (int block = 0; block < kBlocksPerRecord; ++block) {
      aie::vector<bfloat16, kMmulWeightsElems> hi0;
      aie::vector<bfloat16, kMmulWeightsElems> lo0;
      aie::vector<bfloat16, kMmulWeightsElems> hi1;
      aie::vector<bfloat16, kMmulWeightsElems> lo1;
      detail::expand_scale64(hi32, block, hi0);
      detail::expand_scale64(lo32, block, lo0);
      detail::expand_scale64(hi32, kBlocksPerRecord + block, hi1);
      detail::expand_scale64(lo32, kBlocksPerRecord + block, lo1);

      aie::pipelined_loop<1>(
          kTilesPerBlock, [&](auto tile_idx) __aie_inline {
        const int tile_index = static_cast<int>(tile_idx);
        const int absolute_tile = block * kTilesPerBlock + tile_index;
        const InputVec& inputs_tile = input_tiles[absolute_tile];
        spiral::quants::mmul_weights_tile(
            accumulator0, inputs_tile,
            detail::dequantize_tile(payloads0, block, tile_index, hi0, lo0));
        spiral::quants::mmul_weights_tile(
            accumulator1, inputs_tile,
            detail::dequantize_tile(payloads1, block, tile_index, hi1, lo1));
      });
    }

    *outputs_tile0 = accumulator0.template to_vector<float>();
    *outputs_tile1 = accumulator1.template to_vector<float>();
  }
}


// Grouped 64-row form: process N adjacent 16-column tiles with one shared
// activation load per row tile. Each output buffer holds 64 floats (two
// OutputVec records) and is separated by output_stride floats.
template <int N>
inline void unpack_mmul_64_grouped(const uint8_t* packed,
                                   int tile_bytes,
                                   const bfloat16* inputs,
                                   float* outputs,
                                   int output_stride) {
  static_assert(N >= 1, "group must contain at least one tile");
  constexpr int kTilesPerBlock = kBlockRows / spiral::quants::kMmulWeightsRows;
  constexpr int kMmulInputsElems = spiral::quants::kMmulInputsElems;
  constexpr int kMmulOutputsElems = spiral::quants::kMmulOutputsElems;
  using InputVec = aie::vector<bfloat16, kMmulInputsElems>;
  using OutputVec = aie::vector<float, kMmulOutputsElems>;

  const auto input_tiles = reinterpret_cast<const InputVec*>(inputs);
  const uint8_t* tiles[N];
  OutputVec* out0[N];
  OutputVec* out1[N];
  MMUL acc0[N];
  MMUL acc1[N];
  aie::vector<bfloat16, 32> hi32[N];
  aie::vector<bfloat16, 32> lo32[N];

#pragma unroll
  for (int n = 0; n < N; ++n) {
    tiles[n] = packed + n * tile_bytes;
    auto* base = reinterpret_cast<OutputVec*>(outputs + n * output_stride);
    out0[n] = base;
    out1[n] = base + 1;
    acc0[n] = MMUL(*out0[n]);
    acc1[n] = MMUL(*out1[n]);
    split_fp16x32_exact(tiles[n], tiles[n] + kPackedRecordBytes,
                        hi32[n], lo32[n]);
  }

#pragma unroll
  for (int block = 0; block < kBlocksPerRecord; ++block) {
    aie::vector<bfloat16, kMmulWeightsElems> hi0[N];
    aie::vector<bfloat16, kMmulWeightsElems> lo0[N];
    aie::vector<bfloat16, kMmulWeightsElems> hi1[N];
    aie::vector<bfloat16, kMmulWeightsElems> lo1[N];
#pragma unroll
    for (int n = 0; n < N; ++n) {
      detail::expand_scale64(hi32[n], block, hi0[n]);
      detail::expand_scale64(lo32[n], block, lo0[n]);
      detail::expand_scale64(hi32[n], kBlocksPerRecord + block, hi1[n]);
      detail::expand_scale64(lo32[n], kBlocksPerRecord + block, lo1[n]);
    }
    aie::pipelined_loop<1>(
        kTilesPerBlock, [&](auto tile_idx) __aie_inline {
      const int tile_index = static_cast<int>(tile_idx);
      const int absolute_tile = block * kTilesPerBlock + tile_index;
      const InputVec& inputs_tile = input_tiles[absolute_tile];
#pragma unroll
      for (int n = 0; n < N; ++n) {
        const uint8_t* scales1 = tiles[n] + kPackedRecordBytes;
        const uint8_t* payloads0 =
            tiles[n] + kPackedScalesPerRecordBytes;
        const uint8_t* payloads1 =
            scales1 + kPackedScalesPerRecordBytes;
        spiral::quants::mmul_weights_tile(
            acc0[n], inputs_tile,
            detail::dequantize_tile(payloads0, block, tile_index,
                                    hi0[n], lo0[n]));
        spiral::quants::mmul_weights_tile(
            acc1[n], inputs_tile,
            detail::dequantize_tile(payloads1, block, tile_index,
                                    hi1[n], lo1[n]));
      }
    });
  }

#pragma unroll
  for (int n = 0; n < N; ++n) {
    *out0[n] = acc0[n].template to_vector<float>();
    *out1[n] = acc1[n].template to_vector<float>();
  }
}

}  // namespace spiral::quants::q4_0
