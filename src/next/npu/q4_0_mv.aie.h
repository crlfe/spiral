#pragma once

// mv N-major Q4_0 dequantization and matrix-vector multiply for the next design.
//
// One 64-row x 16-column tile is stored as 64 bytes of canonical fp16 scales
// (two 32-row blocks x 16 columns) followed by 64 rows of 8-byte signed int4
// payloads. The kernel processes one activation vector at a time: pairs of K
// rows are decoded into one 32-lane bf16 weight vector, applied with a
// two-half activation broadcast, and folded into 16 output columns.

#include <stdint.h>

#include <aie_api/aie.hpp>

#include "next/npu/tile_common.aie.h"
#include "quants/common/scale.aie.h"

namespace spiral::next::q4_0_mv {

using spiral::next::tile::kTileCols;

constexpr int kTileRows = 64;
constexpr int kBlocks = 2;
constexpr int kBlockRows = 32;
constexpr int kBlockScaleBytes = kTileCols * 2;
constexpr int kScaleBytes = kBlocks * kBlockScaleBytes;
constexpr int kRowBytes = kTileCols / 2;
constexpr int kPayloadBytes = kTileRows * kRowBytes;
constexpr int kPackedTileBytes = kScaleBytes + kPayloadBytes;

static_assert(kPackedTileBytes == 576, "Q4_0 tile size changed");

using Acc = aie::accum<accfloat, 32>;
using Bf32 = aie::vector<bfloat16, 32>;
using Bf16 = aie::vector<bfloat16, 16>;

static inline __attribute__((always_inline)) void process_single(
    const uint8_t* tile, const bfloat16* activations, float* dst) {
  const auto init = aie::load_v<16>(dst);
  Acc acc(aie::concat(init, aie::zeros<float, 16>()));

  Bf32 hi_all;
  Bf32 lo_all;
  spiral::quants::split_fp16_exact<32>(aie::load_v<64>(tile),
                                       hi_all, lo_all);
  const uint8_t* rows = tile + kScaleBytes;
  for (int block = 0; block < kBlocks; ++block) {
    Bf32 hi = aie::concat(hi_all.template extract<16>(block),
                          hi_all.template extract<16>(block));
    Bf32 lo = aie::concat(lo_all.template extract<16>(block),
                          lo_all.template extract<16>(block));
#pragma unroll 4
    for (int pair = 0; pair < kBlockRows / 2; ++pair) {
      const int k_row = block * kBlockRows + pair * 2;
      const auto quant = aie::load_v<16>(rows + k_row * kRowBytes)
                             .template cast_to<int4>();
      const auto quant_float = aie::to_float<bfloat16>(quant, 0);
      auto scaled = aie::mul(quant_float, hi);
      scaled = aie::mac(scaled, quant_float, lo);
      const auto weights = scaled.template to_vector<bfloat16>();
      const Bf16 a0 = aie::broadcast<bfloat16, 16>(activations[k_row]);
      const Bf16 a1 = aie::broadcast<bfloat16, 16>(activations[k_row + 1]);
      const Bf32 av = aie::concat(a0, a1);
      acc = aie::mac(acc, weights, av);
    }
  }
  const auto values = acc.template to_vector<float>();
  const auto sum = aie::add(values.template extract<16>(0),
                            values.template extract<16>(1));
  aie::store_v(dst, sum);
}

}  // namespace spiral::next::q4_0_mv
