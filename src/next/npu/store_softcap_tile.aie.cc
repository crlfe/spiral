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

static inline float bits_to_float(int32_t word) {
  union {
    uint32_t bits;
    float value;
  } v{static_cast<uint32_t>(word)};
  return v.value;
}

static inline VecBf softcap(const VecF& v, float cap, float inv) {
  const VecBf t =
      aie::tanh(aie::mul(v, inv).template to_vector<float>());
  return aie::mul(t, aie::broadcast<bfloat16, kOutputsElems>(bfloat16(cap)))
      .template to_vector<bfloat16>();
}

}  // namespace

extern "C" void next_store_softcap_tile(const float* accum,
                                        int32_t accum_tile_base,
                                        int32_t tile_count,
                                        bfloat16* out,
                                        int32_t out_tile_base,
                                        int32_t cap_word,
                                        int32_t inv_word,
                                        int32_t rows,
                                        int32_t row_stride_tiles) {
  NEXT_TILE_EARLY_RETURN();
  aie::scoped_mode rounding{aie::rounding_mode::conv_even};
  if (rows <= 0) rows = 1;
  const float cap = bits_to_float(cap_word);
  const float inv = bits_to_float(inv_word);
  for (int32_t r = 0; r < rows; ++r) {
    for (int32_t t = 0; t < tile_count; ++t) {
      const VecF v = aie::load_v<kOutputsElems>(
          accum + ((accum_tile_base + t) * rows + r) * kOutputsElems);
      aie::store_v(
          out + (out_tile_base + r * row_stride_tiles + t) * kOutputsElems,
          softcap(v, cap, inv));
    }
  }
}
