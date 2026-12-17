// Common compute-tile output pass: convert f32 accumulator tiles to bf16.
// Accumulators are tile-major [tile][row][16]; output slots are row-major
// [row][tile][16]. With the prenorm flag set, multiply by reciprocal RMS.

#include <stdint.h>

#include <aie_api/aie.hpp>

#include "next/npu/tile_common.aie.h"

namespace {

static inline float bits_to_float(int32_t word) {
  union {
    int32_t bits;
    float value;
  } v{word};
  return v.value;
}

static inline float prenorm_scale(int32_t r_word) {
  return bits_to_float(r_word);
}

}  // namespace

extern "C" void next_store_tile(const float* accum,
                                int32_t accum_tile_base,
                                int32_t tile_count,
                                bfloat16* out,
                                int32_t out_tile_base,
                                int32_t rows,
                                int32_t row_stride_tiles,
                                int32_t r_word) {
  NEXT_TILE_EARLY_RETURN();
  aie::scoped_mode rounding{aie::rounding_mode::conv_even};

  using namespace spiral::next::tile;
  if (rows <= 0) rows = 1;
  const auto rv = aie::broadcast<float, kOutputsElems>(
      prenorm_scale(r_word));
  for (int32_t r = 0; r < rows; ++r) {
    for (int32_t t = 0; t < tile_count; ++t) {
      const float* src =
          accum +
          ((accum_tile_base + t) * rows + r) * kOutputsElems;
      bfloat16* dst =
          out + (out_tile_base + r * row_stride_tiles + t) * kOutputsElems;
      const auto scaled =
          aie::mul(aie::load_v<kOutputsElems>(src), rv);
      aie::store_v(dst, scaled.template to_vector<bfloat16>());
    }
  }
}
