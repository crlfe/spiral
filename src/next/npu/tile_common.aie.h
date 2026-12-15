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

__attribute__((always_inline)) inline void clear_outputs(float* accum) {
  for (int i = 0; i < kOutputsElems; ++i) accum[i] = 0.0f;
}

__attribute__((always_inline)) inline void write_outputs(const float* accum,
                                                         bfloat16* out) {
  for (int i = 0; i < kOutputsElems; ++i) out[i] = bfloat16(accum[i]);
}

__attribute__((always_inline)) inline const bfloat16* inputs_at(
    const uint16_t* inputs, int32_t k_tile_index, int32_t tile_rows) {
  return reinterpret_cast<const bfloat16*>(inputs) +
         k_tile_index * tile_rows * 4;
}

}  // namespace spiral::next::tile
