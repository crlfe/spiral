// Softcap output epilogue: y = cap * tanh(x / cap), applied to each f32
// accumulator tile row before narrowing to bf16. Config words carry the two
// f32 scale factors bit-exactly; accumulators are [tile][row][16].

#include <stdint.h>

#include <aie_api/aie.hpp>

#include "next/npu/tile_common.aie.h"

namespace {

using spiral::next::tile::kOutputsElems;
using spiral::next::tile::VecBf;
using spiral::next::tile::VecF;

static inline VecBf softcap(const VecF& v, float cap, float inv) {
  const VecBf t =
      aie::tanh(aie::mul(v, inv).template to_vector<float>());
  return aie::mul(t, aie::broadcast<bfloat16, kOutputsElems>(bfloat16(cap)))
      .template to_vector<bfloat16>();
}

}  // namespace

NEXT_STORE_FN void next_store_softcap_tile(const float* accum,
                                        const int32_t* config,
                                        int32_t accum_tile_base,
                                        int32_t tile_count,
                                        bfloat16* out) {
  NEXT_TILE_EARLY_RETURN();
  aie::scoped_mode rounding{aie::rounding_mode::conv_even};
  using namespace spiral::next::tile;
  const int32_t rows = config[kCfgRows] > 0 ? config[kCfgRows] : 1;
  const int32_t row_stride_tiles = config[kCfgOutputColTiles];
  const float cap = bits_to_float(config[kCfgSoftcap]);
  const float inv = bits_to_float(config[kCfgSoftinv]);
  for (int32_t r = 0; r < rows; ++r) {
    for (int32_t t = 0; t < tile_count; ++t) {
      const VecF v = aie::load_v<kOutputsElems>(
          accum + ((accum_tile_base + t) * rows + r) * kOutputsElems);
      aie::store_v(
          out + (r * row_stride_tiles + t) * kOutputsElems,
          softcap(v, cap, inv));
    }
  }
}
