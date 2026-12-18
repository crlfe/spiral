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
constexpr int kStateLane = 16;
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

static inline void tile_step(const bfloat16* q, const bfloat16* kv,
                             float* state, int32_t reset, int32_t valid) {
  if (reset) {
    state[0] = -1.0e30f;
    state[1] = 0.0f;
    #pragma unroll 1
    for (int d = 0; d < kHeadDim; ++d) state[16 + d] = 0.0f;
  }
  float scores[kTileKeys];
  #pragma unroll 1
  for (int j = 0; j < kTileKeys; ++j) {
    const bfloat16* kj = kv + j * (2 * kHeadDim);
    float sum = 0.0f;
    for (int d = 0; d < kHeadDim; d += kLane) {
      const auto qv = aie::load_v<kLane>(q + d);
      const auto kvv = aie::load_v<kLane>(kj + d);
      sum += aie::reduce_add(
          aie::mul(qv, kvv).template to_vector<float>());
    }
    scores[j] = sum * ATTN_SCALE;
  }
  #pragma unroll 1
  for (int j = valid; j < kTileKeys; ++j) scores[j] = -1.0e30f;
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
    add_v(state + 16, kv + j * (2 * kHeadDim) + kHeadDim, p);
  }
  state[1] = state[1] * corr + sum_p;
}

static inline void send_step(const float* state) {
  aie::vector<float, 16> header = aie::broadcast<float, 16>(0.0f);
  header[0] = state[0];
  header[1] = state[1];
  put_mcd(header);
  #pragma unroll 1
  for (int d = 0; d < kHeadDim; d += kStateLane) {
    put_mcd(aie::load_v<kStateLane>(state + 16 + d));
  }
}

static inline void recv_step(float* state) {
  const auto header = get_scd_v16float();
  const float m_in = header[0];
  const float l_in = header[1];
  const bool local_wins = state[0] >= m_in;
  const float m_new = local_wins ? state[0] : m_in;
  const float diff = local_wins ? (m_in - state[0]) : (state[0] - m_in);
  const float corr = fast_exp(diff);
  const float c_local = local_wins ? 1.0f : corr;
  const float c_in = local_wins ? corr : 1.0f;
  state[1] = state[1] * c_local + l_in * c_in;
  state[0] = m_new;
  #pragma unroll 1
  for (int d = 0; d < kHeadDim; d += kStateLane) {
    const aie::vector<float, 16> incoming = get_scd_v16float();
    const aie::vector<float, 16> acc =
        aie::load_v<16>(state + 16 + d);
    const aie::vector<float, 16> merged = aie::add(
        aie::mul(acc, c_local), aie::mul(incoming, c_in));
    aie::store_v(state + 16 + d, merged);
  }
}
}  // namespace

// mode 0: attention key-tile update; 1: cascade send; 2: cascade merge.
extern "C" void decode_cache_attention_state_op(const bfloat16* q,
                                                const bfloat16* kv,
                                                float* state,
                                                int32_t mode,
                                                int32_t reset,
                                                const int32_t* cfg) {
  if (mode == 0) {
    tile_step(q, kv, state, reset, cfg[0]);
  } else if (mode == 1) {
    send_step(state);
  } else {
    recv_step(state);
  }
}
