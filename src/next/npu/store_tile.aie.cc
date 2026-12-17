// Common compute-tile output pass: convert f32 accumulator tiles to bf16.
// Accumulators are tile-major [tile][row][16]; output slots are row-major
// [row][tile][16]. With the prenorm flag set, multiply by reciprocal RMS.

#include <stdint.h>

#include <aie_api/aie.hpp>

#include "next/npu/tile_common.aie.h"

NEXT_STORE_FN void next_store_tile(const float* accum,
                                const int32_t* config,
                                int32_t accum_tile_base,
                                int32_t tile_count,
                                bfloat16* out) {
  NEXT_TILE_EARLY_RETURN();
  aie::scoped_mode rounding{aie::rounding_mode::conv_even};

  using namespace spiral::next::tile;
  const int32_t rows = config[kCfgRows] > 0 ? config[kCfgRows] : 1;
  const int32_t row_stride_tiles = config[kCfgOutputColTiles];
  const auto rv = aie::broadcast<float, kOutputsElems>(
      bits_to_float(config[kCfgPrenormR]));
  for (int32_t r = 0; r < rows; ++r) {
    for (int32_t t = 0; t < tile_count; ++t) {
      const float* src =
          accum +
          ((accum_tile_base + t) * rows + r) * kOutputsElems;
      bfloat16* dst =
          out + (r * row_stride_tiles + t) * kOutputsElems;
      const auto scaled =
          aie::mul(aie::load_v<kOutputsElems>(src), rv);
      aie::store_v(dst, scaled.template to_vector<bfloat16>());
    }
  }
}
