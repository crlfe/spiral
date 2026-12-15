// Shared compute-tile frame for the next-design quantized tile kernels.

#pragma once

#include <stdint.h>
#include <aie_api/aie.hpp>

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
constexpr int kOutputsElems = 4 * kTileCols;
constexpr int kOutputHalf = kOutputsElems / 2;

using HalfVecF = aie::vector<float, kOutputHalf>;
using HalfVecBf = aie::vector<bfloat16, kOutputHalf>;

__attribute__((always_inline)) inline void clear_outputs(float* accum) {
  for (int i = 0; i < kOutputsElems; ++i) accum[i] = 0.0f;
}

__attribute__((always_inline)) inline HalfVecBf to_bf16(const HalfVecF& v) {
  return aie::accum<accfloat, kOutputHalf>(v)
      .template to_vector<bfloat16>();
}

__attribute__((always_inline)) inline void store_half(const HalfVecBf& v,
                                                       bfloat16* out) {
  constexpr int kChunk = 8;
  aie::store_v(out + 0 * kChunk, v.template extract<kChunk>(0));
  aie::store_v(out + 1 * kChunk, v.template extract<kChunk>(1));
  aie::store_v(out + 2 * kChunk, v.template extract<kChunk>(2));
  aie::store_v(out + 3 * kChunk, v.template extract<kChunk>(3));
}

__attribute__((always_inline)) inline const bfloat16* inputs_at(
    const uint16_t* inputs, int32_t k_tile_index, int32_t tile_rows) {
  return reinterpret_cast<const bfloat16*>(inputs) +
         k_tile_index * tile_rows * 4;
}

}  // namespace spiral::next::tile
