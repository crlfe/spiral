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
#ifndef ATTN_SCALE
constexpr float kScale = kHeadDim == 256 ? 0.0625f : 0.04419417382415922f;
#else
constexpr float kScale = ATTN_SCALE;
#endif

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

#ifdef ATTN_VECTOR_EXP
// exp(x) for 32 f32 lanes.  x is split into bf16 hi/lo limbs so the exponent
// keeps f32 precision; the polynomial and the 2^f split follow the bf16 exp
// kernel.  x <= 0 in the attention softmax.
static inline aie::vector<bfloat16, 32> exp_f32_vec(
    aie::vector<float, 32> x) {
  using acc_t = aie::accum<accfloat, 32>;
  using bf_t = aie::vector<bfloat16, 32>;
  auto bf = [](int16_t bits) {
    return aie::broadcast<int16_t, 32>(bits).cast_to<bfloat16>();
  };
  auto acc = [](float c) {
    return acc_t(aie::broadcast<float, 32>(c));
  };
  const bf_t one = bf(0x3f80);

  acc_t xa;
  xa.from_vector(x);
  const bf_t xh = xa.to_vector<bfloat16>();
  const bf_t xl = aie::msc(xa, xh, one).to_vector<bfloat16>();

  // t = x * log2(e), with the x_hi/x_lo limbs.
  acc_t t = aie::mul(xh, bf(0x36ec));
  t = aie::mac(t, xh, bf(0xbb2c));
  t = aie::mac(t, xh, bf(0x3fb9));
  t = aie::mac(t, xl, bf(0x3fb9));

  const auto magic = aie::broadcast<float, 32>(12582912.0f);
  const auto tv = t.to_vector<float>();
  const auto tm = aie::add(tv, magic);
  const acc_t f(aie::sub(tv, aie::sub(tm, magic)));
  const bf_t f_hi = f.to_vector<bfloat16>();
  const bf_t f_lo = aie::msc(f, f_hi, one).to_vector<bfloat16>();

  acc_t p = aie::mac(acc(0.05590642f), f_hi, bf(0x3c1d));
  auto step = [&](float c) {
    const bf_t hi = p.to_vector<bfloat16>();
    const bf_t lo = aie::msc(p, hi, one).to_vector<bfloat16>();
    acc_t q = aie::mac(acc(c), hi, f_hi);
    q = aie::mac(q, hi, f_lo);
    p = aie::mac(q, lo, f_hi);
  };
  p = aie::mac(acc(0.24024099f), p.to_vector<bfloat16>(), f_hi);
  step(0.69312419f);
  step(1.0f);

  const auto bits = p.to_vector<float>().cast_to<int32_t>();
  const auto scaled = aie::add(bits, aie::upshift(tm.cast_to<int32_t>(), 23));
  return acc_t(scaled.cast_to<float>()).to_vector<bfloat16>();
}
#endif

}  // namespace spiral::poc::attention
