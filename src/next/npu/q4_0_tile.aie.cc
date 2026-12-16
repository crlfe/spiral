// One Q4_0 output band for one reduction step.
//
// A split slot carries one 64-row x 16-column N-major Q4_0 tile for one output
// band. The band's f32 accumulator persists across waves; config word 1 clears
// it on the first K step. The compute worker materializes the final band as
// bf16 through the common next_store_tile kernel. Each tile processes one
// activation vector and writes 16 output values.

#include <stdint.h>

#include <aie_api/aie.hpp>

#include "next/npu/q4_0_mv.aie.h"
#include "next/npu/tile_common.aie.h"

namespace {

using spiral::next::tile::kOutputsElems;
using namespace spiral::next::q4_0_mv;

constexpr int32_t kFormatQ4_0 = 2;

static_assert(kTileRows == 64, "Q4_0 tile rows changed");

static inline __attribute__((always_inline)) void clear_accum_tiles(
    float* dst, int32_t tile_count) {
  const auto zeros = aie::zeros<float, kOutputsElems>();
  for (int32_t t = 0; t < tile_count; ++t) {
    aie::store_v(dst + t * kOutputsElems, zeros);
  }
}

}  // namespace

extern "C" void q4_0_tile(const uint8_t* packed,
                          const uint16_t* inputs,
                          const int32_t* config,
                          float* accum,
                          int32_t accum_tile_base,
                          int32_t tile_count,
                          int32_t k_tile_index,
                          int32_t clear_accum) {
  if (config[0] != kFormatQ4_0) return;
  NEXT_TILE_EARLY_RETURN();
  aie::scoped_mode rounding{aie::rounding_mode::conv_even};
  const bfloat16* tile_inputs =
      reinterpret_cast<const bfloat16*>(inputs) +
      k_tile_index * kTileRows;
  float* dst = accum + accum_tile_base * kOutputsElems;
  if (clear_accum != 0) clear_accum_tiles(dst, tile_count);
  for (int32_t t = 0; t < tile_count; ++t) {
    process_single(packed + t * kPackedTileBytes, tile_inputs,
                   dst + t * kOutputsElems);
  }
}
