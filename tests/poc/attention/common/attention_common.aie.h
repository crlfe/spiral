#pragma once

#include <stdint.h>

#include <aie_api/aie.hpp>
#include <aie_api/utils.hpp>

namespace spiral::poc::attention {

#ifndef ATTN_HEAD_DIM
#define ATTN_HEAD_DIM 512
#endif
#ifndef ATTN_TILE_KEYS
#define ATTN_TILE_KEYS 16
#endif

constexpr int kRows = 4;
constexpr int kHeadDim = ATTN_HEAD_DIM;
constexpr int kTileKeys = ATTN_TILE_KEYS;
constexpr int kLane = 32;
static_assert(kHeadDim == 256 || kHeadDim == 512, "attention head dim");
constexpr float kScale = kHeadDim == 256 ? 0.0625f : 0.04419417382415922f;

using BfVec = aie::vector<bfloat16, kLane>;

struct State {
  float m[kRows];
  float l[kRows];
  float pad[8];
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
#pragma unroll 4
  for (int d = 0; d < kHeadDim; d += kLane) {
    const BfVec av = aie::load_v<kLane>(a + d);
    const BfVec bv = aie::load_v<kLane>(b + d);
    sum += aie::reduce_add(aie::mul(av, bv).template to_vector<float>());
  }
  return sum;
}

// Rescale the f32 accumulator once per tile.  The accumulator is split into
// bf16 hi/lo limbs because exact f32 vector multiplication is not native.
static inline void rescale_output(float* acc, float corr) {
  const BfVec ones = aie::broadcast<bfloat16, kLane>(bfloat16(1.0f));
  const BfVec cv = aie::broadcast<bfloat16, kLane>(bfloat16(corr));
#pragma unroll 4
  for (int d = 0; d < kHeadDim; d += kLane) {
    aie::accum<accfloat, kLane> y;
    y.from_vector(aie::load_v<kLane>(acc + d));
    const BfVec y_hi = y.template to_vector<bfloat16>();
    const BfVec y_lo = aie::msc(y, y_hi, ones).template to_vector<bfloat16>();
    aie::accum<accfloat, kLane> result = aie::mul(y_hi, cv);
    result = aie::mac(result, y_lo, cv);
    aie::store_v(acc + d, result.template to_vector<float>());
  }
}

// accum += p * V[key].
#ifdef ATTN_PRECISE_ACCUM
// Split p into bf16 hi/lo limbs so the softmax weight keeps about 16 mantissa
// bits; V is already bf16.
static inline void add_output(float* acc, const bfloat16* v, float p) {
  const bfloat16 p_hi = bfloat16(p);
  const bfloat16 p_lo = bfloat16(p - float(p_hi));
  const BfVec pv_hi = aie::broadcast<bfloat16, kLane>(p_hi);
  const BfVec pv_lo = aie::broadcast<bfloat16, kLane>(p_lo);
#pragma unroll 4
  for (int d = 0; d < kHeadDim; d += kLane) {
    aie::accum<accfloat, kLane> y;
    y.from_vector(aie::load_v<kLane>(acc + d));
    const BfVec vv = aie::load_v<kLane>(v + d);
    y = aie::mac(y, vv, pv_hi);
    y = aie::mac(y, vv, pv_lo);
    aie::store_v(acc + d, y.template to_vector<float>());
  }
}
#else
static inline void add_output(float* acc, const bfloat16* v, float p) {
  const BfVec pv = aie::broadcast<bfloat16, kLane>(bfloat16(p));
#pragma unroll 4
  for (int d = 0; d < kHeadDim; d += kLane) {
    aie::accum<accfloat, kLane> y;
    y.from_vector(aie::load_v<kLane>(acc + d));
    const BfVec vv = aie::load_v<kLane>(v + d);
    y = aie::mac(y, vv, pv);
    aie::store_v(acc + d, y.template to_vector<float>());
  }
}
#endif

}  // namespace spiral::poc::attention
