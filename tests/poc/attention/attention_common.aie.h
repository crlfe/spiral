#pragma once

#include <stdint.h>

#include <aie_api/aie.hpp>

namespace spiral::poc::attention {

constexpr int kRows = 4;
constexpr int kHeadDim = 512;
constexpr int kTileKeys = 8;
constexpr int kLane = 32;
constexpr float kScale = 0.04419417382415922f;  // 1 / sqrt(512)

using BfVec = aie::vector<bfloat16, kLane>;

struct State {
  float m[kRows];
  float l[kRows];
  float acc[kRows * kHeadDim];
};

static inline float fast_exp(float x) {
  if (x < -20.0f) {
    return 0.0f;
  }
  constexpr float kLog2E = 1.4426950408889634f;
  const float y = x * kLog2E;
  int n = static_cast<int>(y);
  float f = y - static_cast<float>(n);
  if (f < 0.0f) {
    f += 1.0f;
    n -= 1;
  }
  const float p =
      1.0f +
      f * (0.6931471805599453f +
           f * (0.2402265069591007f +
                f * (0.05550410866482158f +
                     f * (0.009618129107628477f +
                          f * 0.0013333558146428443f))));
  union {
    float f32;
    uint32_t u32;
  } scale;
  scale.u32 = static_cast<uint32_t>(n + 127) << 23;
  return p * scale.f32;
}

static inline float dot_row(const bfloat16* a, const bfloat16* b) {
  float sum = 0.0f;
#pragma unroll
  for (int d = 0; d < kHeadDim; d += kLane) {
    const BfVec av = aie::load_v<kLane>(a + d);
    const BfVec bv = aie::load_v<kLane>(b + d);
    sum += aie::reduce_add(aie::mul(av, bv).template to_vector<float>());
  }
  return sum;
}

static inline void update_output(float* acc, const bfloat16* v, float corr,
                                 float p) {
#pragma unroll 8
  for (int d = 0; d < kHeadDim; ++d) {
    acc[d] = acc[d] * corr + p * static_cast<float>(v[d]);
  }
}

}  // namespace spiral::poc::attention
