// Unified Q4_0/Q6_K reduction-step dispatch.
//
// The worker always calls one entry point; the config word selects the format.

#include <stdint.h>

#include <aie_api/aie.hpp>

#include "next/npu/tile_common.aie.h"
#define NEXT_TILE_FN static inline __attribute__((always_inline))
#include "next/npu/q4_0_tile.aie.cc"
#include "next/npu/q6_k_tile.aie.cc"
#undef NEXT_TILE_FN

extern "C" void next_tile_dispatch(const uint8_t* packed,
                                   const uint16_t* inputs,
                                   const int32_t* config,
                                   float* accum,
                                   int32_t accum_tile_base,
                                   int32_t tile_count,
                                   int32_t k_tile_index,
                                   int32_t clear_accum) {
  if (config[0] == 2) {
    q4_0_tile(packed, inputs, const_cast<int32_t*>(config), accum,
              accum_tile_base, tile_count, k_tile_index, clear_accum);
  } else if (config[0] == 14) {
    q6_k_tile(packed, inputs, config, accum, accum_tile_base, tile_count,
              k_tile_index, clear_accum);
  }
}
