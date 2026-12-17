// GEGLU output pass: combine paired gate/up f32 accumulator tiles into one
// bf16 tile for each activation row. The input accumulation order is
// [gate, up] per output tile; accumulator tiles are [tile][row][16]. With the
// prenorm flag set, scale both gate and up by reciprocal RMS first.

#include <stdint.h>

#include <aie_api/aie.hpp>

#include "next/npu/tile_common.aie.h"

namespace {

using HalfVecF = aie::vector<float, 16>;
using HalfVecBf = aie::vector<bfloat16, 16>;

constexpr float kGeluC = 0.7978845608028654f;
constexpr float kGeluA = 0.044715f;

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

static inline HalfVecBf narrow(const HalfVecF& v) {
  return aie::accum<accfloat, 16>(v).template to_vector<bfloat16>();
}

static inline HalfVecF widen(const HalfVecBf& v) {
  return aie::accum<accfloat, 16>(v).template to_vector<float>();
}

static inline HalfVecBf bmul(const HalfVecBf& a, const HalfVecBf& b) {
  return aie::mul(a, b).template to_vector<bfloat16>();
}

static inline HalfVecBf geglu(const HalfVecF& gate_f, const HalfVecF& up_f) {
  const HalfVecBf one = aie::broadcast<bfloat16, 16>(bfloat16(1.0f));
  const HalfVecBf half = aie::broadcast<bfloat16, 16>(bfloat16(0.5f));
  const HalfVecBf a = aie::broadcast<bfloat16, 16>(bfloat16(kGeluA));
  const HalfVecBf c = aie::broadcast<bfloat16, 16>(bfloat16(kGeluC));
  const HalfVecBf gate = narrow(gate_f);
  const HalfVecBf up = narrow(up_f);
  const HalfVecBf x2 = bmul(gate, gate);
  const HalfVecBf poly = aie::add(one, bmul(a, x2));
  const HalfVecBf inner = bmul(c, bmul(gate, poly));
  const HalfVecBf t = aie::tanh(widen(inner));
  const HalfVecBf gelu = bmul(bmul(gate, aie::add(one, t)), half);
  return bmul(gelu, up);
}

}  // namespace

extern "C" void next_store_geglu_tile(const float* accum,
                                      int32_t accum_tile_base,
                                      int32_t accum_tiles,
                                      bfloat16* out,
                                      int32_t out_tile_base,
                                      int32_t rows,
                                      int32_t row_stride_tiles,
                                      int32_t r_word) {
  NEXT_TILE_EARLY_RETURN();
  aie::scoped_mode rounding{aie::rounding_mode::conv_even};
  if (rows <= 0) rows = 1;
  const auto rv = aie::broadcast<float, 16>(prenorm_scale(r_word));
  const int32_t result_tiles = accum_tiles / 2;
  for (int32_t r = 0; r < rows; ++r) {
    for (int32_t t = 0; t < result_tiles; ++t) {
      const float* gate =
          accum +
          ((accum_tile_base + 2 * t + 0) * rows + r) * 16;
      const float* up =
          accum +
          ((accum_tile_base + 2 * t + 1) * rows + r) * 16;
      const HalfVecF gate_v = aie::mul(
          aie::load_v<16>(gate), rv).template to_vector<float>();
      const HalfVecF up_v = aie::mul(
          aie::load_v<16>(up), rv).template to_vector<float>();
      aie::store_v(out + (out_tile_base + r * row_stride_tiles + t) * 16,
                   geglu(gate_v, up_v));
    }
  }
}
