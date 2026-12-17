// Shared compute-tile frame for the next-design quantized tile kernels.
//
// Each tile processes one activation vector against one 16-column weight tile
// and produces 16 f32 outputs for one output row.

#pragma once

#include <stdint.h>
#include <aie_api/aie.hpp>

#ifndef NEXT_TILE_FN
#define NEXT_TILE_FN extern "C"
#endif

#ifndef NEXT_STORE_FN
#define NEXT_STORE_FN extern "C"
#endif

#ifndef NEXT_EARLY_RETURN
#define NEXT_EARLY_RETURN 0
#endif

#if NEXT_EARLY_RETURN
#define NEXT_TILE_EARLY_RETURN() return
#else
#define NEXT_TILE_EARLY_RETURN() ((void)0)
#endif

namespace spiral::next::tile {

constexpr int kTileCols = 16;
constexpr int kOutputsElems = kTileCols;

// Per-compute runtime config words written by next_config_copy.
constexpr int kCfgRows = 25;
constexpr int kCfgChainedInput = 26;
constexpr int kCfgMaxRows = 27;
constexpr int kCfgOutputColTiles = 28;
constexpr int kCfgWaveRows = 29;
constexpr int kCfgMaxColTiles = 30;
constexpr int kCfgOutputSlotTiles = 31;
constexpr int kCfgEpilogue = 13;
constexpr int kCfgSoftcap = 14;
constexpr int kCfgSoftinv = 15;
constexpr int kCfgPrenormEps = 33;
constexpr int kCfgPrenormSum = 34;
constexpr int kCfgPrenormR = 35;
constexpr int kCfgPrenormInvK = 36;

using VecF = aie::vector<float, kTileCols>;
using VecBf = aie::vector<bfloat16, kTileCols>;

__attribute__((always_inline)) inline void clear_outputs(float* accum) {
  aie::store_v(accum, aie::zeros<float, kTileCols>());
}

__attribute__((always_inline)) inline float bits_to_float(int32_t word) {
  union {
    uint32_t bits;
    float value;
  } v{static_cast<uint32_t>(word)};
  return v.value;
}

__attribute__((always_inline)) inline VecBf to_bf16(const VecF& v) {
  return aie::accum<accfloat, kTileCols>(v)
      .template to_vector<bfloat16>();
}

__attribute__((always_inline)) inline const bfloat16* inputs_at(
    const uint16_t* inputs, int32_t k_tile_index, int32_t tile_rows) {
  return reinterpret_cast<const bfloat16*>(inputs) +
         k_tile_index * tile_rows;
}

}  // namespace spiral::next::tile
