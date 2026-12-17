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
using spiral::next::tile::kCfgPrenormEps;
using spiral::next::tile::kCfgPrenormInvK;
using spiral::next::tile::kCfgPrenormR;
using spiral::next::tile::kCfgPrenormSum;
using spiral::next::tile::kCfgOutputColTiles;
using spiral::next::tile::kCfgOutputSlotTiles;
using spiral::next::tile::kCfgRows;
using spiral::next::tile::kCfgWaveRows;
using spiral::next::tile::kOutputsElems;
using spiral::next::tile::kTileCols;
using spiral::next::q4_0_mv::Acc;
using spiral::next::q4_0_mv::Bf16;
using spiral::next::q4_0_mv::Bf32;

constexpr int32_t kFormatQ4_0 = 2;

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

static inline float prenorm_bits_to_float(int32_t bits) {
  union {
    int32_t bits;
    float value;
  } v{bits};
  return v.value;
}

static inline int32_t prenorm_float_to_bits(float value) {
  union {
    int32_t bits;
    float value;
  } v;
  v.value = value;
  return v.bits;
}

// Apply the gain and accumulate the raw sum of squares for one K block.
// The activation object holds the block in its first wave_rows bf16 entries
// and the matching gain slice in the next wave_rows entries.
static inline __attribute__((always_inline)) float prenorm_scale_sum(
    const uint16_t* inputs, int32_t* config) {
  auto* act = reinterpret_cast<bfloat16*>(
      const_cast<uint16_t*>(inputs));
  const int32_t wave_rows = config[spiral::next::tile::kCfgWaveRows];
  const bfloat16* gain = act + wave_rows;
  aie::accum<accfloat, 32> acc(aie::zeros<float, 32>());
  for (int32_t i = 0; i < wave_rows; i += 32) {
    const auto x = aie::load_v<32>(act + i);
    const auto g = aie::load_v<32>(gain + i);
    acc = aie::mac(acc, x, x);
    aie::store_v(act + i, aie::mul(x, g).template to_vector<bfloat16>());
  }
  const float raw_sum = aie::reduce_add(acc.template to_vector<float>());
  const float sum =
      prenorm_bits_to_float(config[kCfgPrenormSum]) + raw_sum;
  config[kCfgPrenormSum] = prenorm_float_to_bits(sum);
  return sum;
}

static inline __attribute__((always_inline)) const bfloat16* activation_ptr(
    const uint16_t* inputs, const int32_t* config, int32_t k_tile_index,
    int32_t row, int32_t rows) {
  (void)rows;
  const auto* base = reinterpret_cast<const bfloat16*>(inputs);
  if (config[kCfgChainedInput] != 0) {
    const int32_t output_col_tiles = config[kCfgOutputColTiles];
    const int32_t slot_tiles = config[kCfgOutputSlotTiles];
    const int32_t tiles_per_slot = output_col_tiles / 4;
    const int32_t slot = k_tile_index / tiles_per_slot;
    const int32_t in_slot = k_tile_index % tiles_per_slot;
    const int32_t offset =
        slot * slot_tiles * 16 + row * output_col_tiles * 16 +
        in_slot * spiral::next::q4_0_mv::kTileRows;
    return base + offset;
  }
  return base + row * config[kCfgWaveRows] +
         k_tile_index * spiral::next::q4_0_mv::kTileRows;
}

}  // namespace

extern "C" void q4_0_tile(const uint8_t* packed,
                          const uint16_t* inputs,
                          int32_t* config,
                          float* accum,
                          int32_t accum_tile_base,
                          int32_t tile_count,
                          int32_t k_tile_index,
                          int32_t clear_accum) {
  if (config[0] != kFormatQ4_0) return;
  NEXT_TILE_EARLY_RETURN();
  aie::scoped_mode rounding{aie::rounding_mode::conv_even};
  const int32_t rows = config[kCfgRows] > 0 ? config[kCfgRows] : 1;
  if (config[kCfgPrenormInvK] != 0 && k_tile_index == 0 &&
      accum_tile_base == 0) {
    const float sum = prenorm_scale_sum(inputs, config);
    const float inv_k =
        prenorm_bits_to_float(config[kCfgPrenormInvK]);
    const float eps =
        prenorm_bits_to_float(config[kCfgPrenormEps]);
    config[kCfgPrenormR] =
        prenorm_float_to_bits(aie::invsqrt(sum * inv_k + eps));
  }
  if (rows == 1) {
    float* dst = accum + accum_tile_base * kOutputsElems;
    if (clear_accum != 0) clear_accum_tiles(dst, tile_count);
    const bfloat16* acts =
        activation_ptr(inputs, config, k_tile_index, 0, rows);
    for (int32_t t = 0; t < tile_count; ++t) {
      spiral::next::q4_0_mv::process_single(
          packed + t * spiral::next::q4_0_mv::kPackedTileBytes, acts,
          dst + t * kOutputsElems);
    }
    return;
  }

  if (clear_accum != 0) {
    for (int32_t t = 0; t < tile_count; ++t) {
      for (int32_t r = 0; r < rows; ++r) {
        aie::store_v(
            accum + ((accum_tile_base + t) * rows + r) * kOutputsElems,
            aie::zeros<float, kOutputsElems>());
      }
    }
  }
  alignas(64) bfloat16 unpacked[spiral::next::q4_0_mv::kTileRows *
                                spiral::next::q4_0_mv::kTileCols];
  for (int32_t t = 0; t < tile_count; ++t) {
    unpack_tile(packed + t * spiral::next::q4_0_mv::kPackedTileBytes,
                unpacked);
    for (int32_t r = 0; r < rows; ++r) {
      const bfloat16* acts =
          activation_ptr(inputs, config, k_tile_index, r, rows);
      float* dst =
          accum + ((accum_tile_base + t) * rows + r) * kOutputsElems;
      process_unpacked_row(unpacked, acts, dst);
    }
  }
}
