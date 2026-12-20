// One Q4_0 output band for one reduction step.
//
// A split slot carries one 64-row x 16-column N-major Q4_0 tile for one output
// band. The band's f32 accumulator persists across waves; config word 1 clears
// it on the first K step. The compute worker materializes the final band as
// bf16 through the common next_store_tile kernel. With more than one
// activation row, the tile is unpacked once into a local bf16 buffer and
// reused by a generic bf16 mmul across rows; the single-row path keeps the
// fused dequant/MAC form.

#include <stdint.h>

#include <aie_api/aie.hpp>

#include "next/npu/q4_0_mv.aie.h"
#include "next/npu/tile_common.aie.h"

namespace {

using spiral::next::tile::kCfgChainedInput;
using spiral::next::tile::kCfgMaxRows;
using spiral::next::tile::kCfgOutputColTiles;
using spiral::next::tile::kCfgOutputSlotTiles;
using spiral::next::tile::kCfgRows;
using spiral::next::tile::kCfgWaveRows;
using spiral::next::tile::kOutputsElems;
using spiral::next::tile::kTileCols;
using spiral::next::q4_0_mv::Acc;
using spiral::next::q4_0_mv::Bf16;
using spiral::next::q4_0_mv::Bf32;

static_assert(spiral::next::q4_0_mv::kTileRows == 64,
              "Q4_0 tile rows changed");

static inline __attribute__((always_inline)) void clear_accum_tiles(
    float* dst, int32_t tile_count) {
  const auto zeros = aie::zeros<float, kOutputsElems>();
  for (int32_t t = 0; t < tile_count; ++t) {
    aie::store_v(dst + t * kOutputsElems, zeros);
  }
}

static inline __attribute__((always_inline)) void unpack_tile(
    const uint8_t* tile, bfloat16* out) {
  using namespace spiral::next::q4_0_mv;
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
      aie::store_v(out + k_row * kTileCols, weights);
    }
  }
}

static inline __attribute__((always_inline)) void process_unpacked_row(
    const bfloat16* weights_row_major, const bfloat16* activations,
    float* dst) {
  const auto init = aie::load_v<16>(dst);
  Acc acc(aie::concat(init, aie::zeros<float, 16>()));
#pragma unroll 4
  for (int k = 0; k < spiral::next::q4_0_mv::kTileRows; k += 2) {
    const Bf32 weights = aie::load_v<32>(weights_row_major + k * kTileCols);
    const Bf16 a0 = aie::broadcast<bfloat16, 16>(activations[k]);
    const Bf16 a1 = aie::broadcast<bfloat16, 16>(activations[k + 1]);
    const Bf32 av = aie::concat(a0, a1);
    acc = aie::mac(acc, weights, av);
  }
  const auto values = acc.template to_vector<float>();
  const auto sum = aie::add(values.template extract<16>(0),
                            values.template extract<16>(1));
  aie::store_v(dst, sum);
}

static inline __attribute__((always_inline)) const bfloat16* activation_base(
    const uint16_t* inputs, const int32_t* config, int32_t k_tile_index) {
  const auto* base = reinterpret_cast<const bfloat16*>(inputs);
  if (config[kCfgChainedInput] != 0) {
    const int32_t slot_tiles = config[kCfgOutputSlotTiles];
    // output_col_tiles is always a positive multiple of four; avoid a signed
    // divide and __divsi3 while keeping runtime geometry support.
    int32_t tiles_per_slot = config[kCfgOutputColTiles] >> 2;
    if (tiles_per_slot <= 0) tiles_per_slot = 1;
    int32_t slot = 0;
    int32_t in_slot = k_tile_index;
    while (in_slot >= tiles_per_slot) {
      in_slot -= tiles_per_slot;
      ++slot;
    }
    return base + slot * slot_tiles * 16 +
           in_slot * spiral::next::q4_0_mv::kTileRows;
  }
  return base + k_tile_index * spiral::next::q4_0_mv::kTileRows;
}

static inline __attribute__((always_inline)) int32_t activation_row_stride(
    const int32_t* config) {
  return config[kCfgChainedInput] != 0
      ? config[kCfgOutputColTiles] * 16
      : config[kCfgWaveRows];
}

}  // namespace

NEXT_TILE_FN void q4_0_tile(const uint8_t* packed,
                          const uint16_t* inputs,
                          const int32_t* config,
                          float* accum,
                          int32_t accum_tile_base,
                          int32_t tile_count,
                          int32_t k_tile_index,
                          int32_t clear_accum) {
  NEXT_TILE_EARLY_RETURN();
  aie::scoped_mode rounding{aie::rounding_mode::conv_even};
  const int32_t rows = config[kCfgRows] > 0 ? config[kCfgRows] : 1;
  if (clear_accum != 0) {
    const int32_t clear_tiles = rows == 1 ? tile_count : tile_count * rows;
    clear_accum_tiles(
        accum + accum_tile_base * rows * kOutputsElems, clear_tiles);
  }

  const bfloat16* acts =
      activation_base(inputs, config, k_tile_index);
  if (rows == 1) {
    float* dst = accum + accum_tile_base * kOutputsElems;
    for (int32_t t = 0; t < tile_count; ++t) {
      spiral::next::q4_0_mv::process_single(
          packed + t * spiral::next::q4_0_mv::kPackedTileBytes, acts,
          dst + t * kOutputsElems);
    }
    return;
  }

  const int32_t row_stride = activation_row_stride(config);
  alignas(64) bfloat16 unpacked[spiral::next::q4_0_mv::kTileRows *
                                spiral::next::q4_0_mv::kTileCols];
  for (int32_t t = 0; t < tile_count; ++t) {
    unpack_tile(packed + t * spiral::next::q4_0_mv::kPackedTileBytes,
                unpacked);
    for (int32_t r = 0; r < rows; ++r) {
      const bfloat16* row_acts = acts + r * row_stride;
      float* dst =
          accum + ((accum_tile_base + t) * rows + r) * kOutputsElems;
      process_unpacked_row(unpacked, row_acts, dst);
    }
  }
}
