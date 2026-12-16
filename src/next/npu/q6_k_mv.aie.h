#pragma once

// Single-activation-vector Q6_K matrix-vector path for the next design.
//
// The shared Q6_K dequantizer produces row-major 8x8 bf16 weight tiles. For
// one activation vector we apply each tile to two groups of four K rows in
// 32-lane bf16 MACs: lanes 0..7 accumulate K rows 0/4, lanes 8..15 rows 1/5,
// and so on for the eight tile rows modulo four. The four 8-lane partial
// groups are folded once per tile into the eight output columns of the
// 8-column record. Two records produce the 16 contiguous outputs.

#include <stdint.h>

#include <aie_api/aie.hpp>

#include "quants/common/tile.h"
#include "quants/q6_k/layout.h"
#include "quants/q6_k/unpack.aie.h"

namespace spiral::next::q6_k_mv {

using Acc = aie::accum<accfloat, 32>;
using Bf32 = aie::vector<bfloat16, 32>;
using F32 = aie::vector<float, 32>;
using F8 = aie::vector<float, 8>;

static inline __attribute__((always_inline)) F8 reduce_groups(const F32& v) {
  const auto s01 = aie::add(v.template extract<8>(0),
                            v.template extract<8>(1));
  const auto s23 = aie::add(v.template extract<8>(2),
                            v.template extract<8>(3));
  return aie::add(s01, s23);
}

template <int weights_rows, int weights_cols>
inline void unpack_mv(const uint8_t* packed,
                      const bfloat16* inputs,
                      float* outputs) {
  using namespace spiral::quants::q6_k;
  static_assert(weights_rows % kRecordRows == 0,
                "weights_rows must be a multiple of the record depth");
  static_assert(weights_cols == 16,
                "next Q6_K MV expects one 16-column tile");
  static_assert(kTileCols == 8, "Q6_K inner tile width changed");

  constexpr int kColsPairs = weights_cols / kTransportTileCols;
  constexpr int kRowsRecords = weights_rows / kRecordRows;
  constexpr int kTilesPerChunk = kUnpackTileRows / kTileRows;
  constexpr int kTilesPerQuad = 4;
  static_assert(kTilesPerChunk % kTilesPerQuad == 0,
                "Q6_K quad decode expects four tiles per chunk");
  using WeightVec = aie::vector<bfloat16, spiral::quants::kMmulWeightsElems>;

  Acc acc0(aie::zeros<float, 32>());
  Acc acc1(aie::zeros<float, 32>());
  for (int weights_rows_record = 0; weights_rows_record < kRowsRecords;
       ++weights_rows_record) {
    const uint8_t* tile = transport_tile(packed, 0, weights_rows_record,
                                         kColsPairs);
    aie::vector<bfloat16, kPackedChunkScalesBytes> d_hi32_0, d_lo32_0;
    aie::vector<bfloat16, kPackedChunkScalesBytes> d_hi32_1, d_lo32_1;
    detail::load_d16(tile, 0, d_hi32_0, d_lo32_0);
    detail::load_d16(tile, 1, d_hi32_1, d_lo32_1);

    for (int chunk_index = 0; chunk_index < kChunksPerRecord; ++chunk_index) {
      const uint8_t* packed_chunk0 =
          chunk(record_payloads(tile, 0), chunk_index);
      const uint8_t* packed_chunk1 =
          chunk(record_payloads(tile, 1), chunk_index);
      aie::vector<bfloat16, kPackedChunkScalesBytes> hi32_0, mid32_0, lo32_0;
      aie::vector<bfloat16, kPackedChunkScalesBytes> hi32_1, mid32_1, lo32_1;
      detail::load_chunk_scales32(d_hi32_0, d_lo32_0,
                                  chunk_scales(tile, 0, chunk_index), hi32_0,
                                  mid32_0, lo32_0);
      detail::load_chunk_scales32(d_hi32_1, d_lo32_1,
                                  chunk_scales(tile, 1, chunk_index), hi32_1,
                                  mid32_1, lo32_1);

      const bfloat16* chunk_inputs =
          inputs + weights_rows_record * kRecordRows +
          chunk_index * kUnpackTileRows;
      const Bf32 x0 = aie::load_v<32>(chunk_inputs);
      const Bf32 x1 = aie::load_v<32>(chunk_inputs + 32);

#pragma unroll 1
      for (int quad = 0; quad < kTilesPerChunk / kTilesPerQuad; ++quad) {
        const int tile0 = quad * kTilesPerQuad;
        WeightVec values0, values1, values2, values3;
        WeightVec values4, values5, values6, values7;
        detail::dequantize_quad(packed_chunk0, tile0, hi32_0, mid32_0,
                                lo32_0, quad * 2, values0, values1, values2,
                                values3);
        detail::dequantize_quad(packed_chunk1, tile0, hi32_1, mid32_1,
                                lo32_1, quad * 2, values4, values5, values6,
                                values7);
        const Bf32 xsel = (quad == 0) ? x0 : x1;
        WeightVec* rec0[4] = {&values0, &values1, &values2, &values3};
        WeightVec* rec1[4] = {&values4, &values5, &values6, &values7};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const Bf32 a_lo = ::shuffle(
              ::extract_v4bfloat16_broadcast_to_v32bfloat16(xsel, j * 2),
              T16_8x4);
          const Bf32 a_hi = ::shuffle(
              ::extract_v4bfloat16_broadcast_to_v32bfloat16(xsel,
                                                            j * 2 + 1),
              T16_8x4);
          acc0 = aie::mac(acc0, rec0[j]->template extract<32>(0), a_lo);
          acc0 = aie::mac(acc0, rec0[j]->template extract<32>(1), a_hi);
          acc1 = aie::mac(acc1, rec1[j]->template extract<32>(0), a_lo);
          acc1 = aie::mac(acc1, rec1[j]->template extract<32>(1), a_hi);
        }
      }
    }
  }
  const auto out0 = reduce_groups(acc0.template to_vector<float>());
  const auto out1 = reduce_groups(acc1.template to_vector<float>());
  const auto prev = aie::load_v<16>(outputs);
  const auto total = aie::add(prev, aie::concat(out0, out1));
  aie::store_v(outputs, total);
}

}  // namespace spiral::next::q6_k_mv
