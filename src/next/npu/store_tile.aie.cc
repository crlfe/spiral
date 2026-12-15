// Common compute-tile output pass: convert f32 accumulator tiles to bf16.

#include <stdint.h>

#include <aie_api/aie.hpp>

#include "next/npu/tile_common.aie.h"

extern "C" void next_store_tile(const float* accum,
                                int32_t accum_tile_base,
                                int32_t tile_count,
                                bfloat16* out,
                                int32_t out_tile_base) {
  NEXT_TILE_EARLY_RETURN();
  aie::scoped_mode rounding{aie::rounding_mode::conv_even};

  using namespace spiral::next::tile;
  for (int32_t t = 0; t < tile_count; ++t) {
    const float* src = accum + (accum_tile_base + t) * kOutputsElems;
    bfloat16* dst = out + (out_tile_base + t) * kOutputsElems;
    const HalfVecF lo = aie::load_v<kOutputsElems / 2>(src);
    const HalfVecF hi =
        aie::load_v<kOutputsElems / 2>(src + kOutputsElems / 2);
    store_half(to_bf16(lo), dst);
    store_half(to_bf16(hi), dst + kOutputsElems / 2);
  }
}
