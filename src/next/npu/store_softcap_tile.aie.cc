// Softcap output epilogue: y = cap * tanh(x / cap), applied to one f32
// accumulator tile before narrowing to bf16. Config words carry the two f32
// scale factors bit-exactly.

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
                                        int32_t inv_word) {
  NEXT_TILE_EARLY_RETURN();
  aie::scoped_mode rounding{aie::rounding_mode::conv_even};
  const float cap = bits_to_float(cap_word);
  const float inv = bits_to_float(inv_word);
  const float* base = accum + accum_tile_base * kOutputsElems;
  for (int32_t t = 0; t < tile_count; ++t) {
    const VecF v = aie::load_v<kOutputsElems>(base + t * kOutputsElems);
    aie::store_v(out + (out_tile_base + t) * kOutputsElems,
                 softcap(v, cap, inv));
  }
}
