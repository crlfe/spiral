#include <stdint.h>
#include <aie_api/aie.hpp>

#ifndef ATTN_HEAD_DIM
#define ATTN_HEAD_DIM 256
#endif
#ifndef ATTN_SCALE
#define ATTN_SCALE 1.0f
#endif

namespace {
constexpr int kHeadDim = ATTN_HEAD_DIM;
constexpr int kTileKeys = 16;
constexpr int kLane = 32;
using BfVec = aie::vector<bfloat16, kLane>;
using FVec = aie::vector<float, kLane>;

static __attribute__((noinline)) float fast_exp(float x) {
  if (x < -20.0f) return 0.0f;
  const float y = x * 1.4426950408889634f;
  int n = static_cast<int>(y);
  float f = y - static_cast<float>(n);
  if (f < 0.0f) {
    f += 1.0f;
    --n;
  }
  const float p = 1.0f + f * (0.6931471805599453f +
      f * (0.2402265069591007f +
      f * (0.05550410866482158f +
      f * (0.009618129107628477f + f * 0.0013333558146428443f))));
  union { float f32; uint32_t u32; } scale;
  scale.u32 = static_cast<uint32_t>(n + 127) << 23;
  return p * scale.f32;
}

static inline void scale_acc(float* acc, float corr) {
  const FVec cv = aie::broadcast<float, kLane>(corr);
  #pragma unroll 1
  for (int d = 0; d < kHeadDim; d += kLane) {
    const auto v = aie::load_v<kLane>(acc + d);
    const FVec scaled = aie::mul(v, cv).template to_vector<float>();
    aie::store_v(acc + d, scaled);
  }
}

static inline void add_v(float* acc, const bfloat16* v, float p) {
  const auto pv = aie::broadcast<bfloat16, kLane>(bfloat16(p));
  #pragma unroll 1
  for (int d = 0; d < kHeadDim; d += kLane) {
    aie::accum<accfloat, kLane> y;
    y.from_vector(aie::load_v<kLane>(acc + d));
    const auto vv = aie::load_v<kLane>(v + d);
    y = aie::mac(y, vv, pv);
    aie::store_v(acc + d, y.template to_vector<float>());
  }
}
}  // namespace

#ifdef DECODE_ATTN_TILE
extern "C" void decode_attention_tile(const bfloat16* q,
                                      const bfloat16* kv,
                                      float* state,
                                      int32_t reset) {
  if (reset) {
    state[0] = -1.0e30f;
    state[1] = 0.0f;
    #pragma unroll 1
    for (int d = 0; d < kHeadDim; ++d) state[16 + d] = 0.0f;
  }
  const bfloat16* k = kv;
  const bfloat16* v = kv + kTileKeys * kHeadDim;
  float scores[kTileKeys];
#pragma unroll 1
  for (int j = 0; j < kTileKeys; ++j) {
    const bfloat16* kj = k + j * kHeadDim;
    float sum = 0.0f;
    for (int d = 0; d < kHeadDim; d += kLane) {
      const auto qv = aie::load_v<kLane>(q + d);
      const auto kvv = aie::load_v<kLane>(kj + d);
      sum += aie::reduce_add(
          aie::mul(qv, kvv).template to_vector<float>());
    }
    scores[j] = sum * ATTN_SCALE;
  }
  float m_new = scores[0];
#pragma unroll
  for (int j = 1; j < kTileKeys; ++j) {
    m_new = scores[j] > m_new ? scores[j] : m_new;
  }
  const float m_old = state[0];
  if (m_new < m_old) m_new = m_old;
  const float corr = fast_exp(m_old - m_new);
  state[0] = m_new;
  scale_acc(state + 16, corr);
  float sum_p = 0.0f;
#pragma unroll 1
  for (int j = 0; j < kTileKeys; ++j) {
    const float p = fast_exp(scores[j] - m_new);
    sum_p += p;
    add_v(state + 16, v + j * kHeadDim, p);
  }
  state[1] = state[1] * corr + sum_p;
}
#endif

#ifdef DECODE_ATTN_WRITE
extern "C" void decode_attention_write(const float* state, bfloat16* out) {
  const float inv = 1.0f / state[1];
  const FVec iv = aie::broadcast<float, kLane>(inv);
  #pragma unroll 1
  for (int d = 0; d < kHeadDim; d += kLane) {
    const FVec v = aie::mul(
        aie::load_v<kLane>(state + 16 + d), iv).template to_vector<float>();
    aie::accum<accfloat, kLane> a;
    a.from_vector(v);
    aie::store_v(out + d, a.template to_vector<bfloat16>());
  }
}
#endif
