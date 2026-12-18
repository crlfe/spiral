#include <stdint.h>
#include <aie_api/aie.hpp>
#include "scalar_f32.aie.h"

#ifndef ATTN_CFG_HEAD_DIM
#define ATTN_CFG_HEAD_DIM 0
#endif
#ifndef ATTN_CFG_SCALE
#define ATTN_CFG_SCALE 1
#endif
#ifndef ATTN_CFG_ROWS
#define ATTN_CFG_ROWS 2
#endif

namespace {
constexpr int kLane = 32;
using BfVec = aie::vector<bfloat16, kLane>;
using FVec = aie::vector<float, kLane>;

static inline float bits_to_float(int32_t bits) {
  union { int32_t i; float f; } v{bits};
  return v.f;
}

static __attribute__((noinline)) float fast_exp(float x) {
  if (next_flt(x, -20.0f)) return 0.0f;
  const float y = next_smul(x, 1.4426950408889634f);
  int32_t n = next_ftoi(y);
  float f = y - next_itof(n);
  if (next_fneg(f)) { f += 1.0f; --n; }
  const float p = 1.0f + next_smul(f, 0.6931471805599453f +
      next_smul(f, 0.2402265069591007f +
      next_smul(f, 0.05550410866482158f +
      next_smul(f, 0.009618129107628477f +
      next_smul(f, 0.0013333558146428443f)))));
  union { float f32; uint32_t u32; } scale;
  scale.u32 = static_cast<uint32_t>(n + 127) << 23;
  return next_smul(p, scale.f32);
}

static inline void scale_acc(float* acc, float corr, int head_dim) {
  const FVec cv = aie::broadcast<float, kLane>(corr);
  #pragma unroll 1
  for (int d = 0; d < head_dim; d += kLane) {
    const auto v = aie::load_v<kLane>(acc + d);
    const FVec scaled = aie::mul(v, cv).template to_vector<float>();
    aie::store_v(acc + d, scaled);
  }
}

static inline void add_v(float* acc, const bfloat16* v, float p,
                         int head_dim) {
  const auto pv = aie::broadcast<bfloat16, kLane>(bfloat16(p));
  #pragma unroll 1
  for (int d = 0; d < head_dim; d += kLane) {
    aie::accum<accfloat, kLane> y;
    y.from_vector(aie::load_v<kLane>(acc + d));
    const auto vv = aie::load_v<kLane>(v + d);
    y = aie::mac(y, vv, pv);
    aie::store_v(acc + d, y.template to_vector<float>());
  }
}

static inline void reset_state(float* state, int head_dim) {
  state[0] = -1.0e30f;
  state[1] = 0.0f;
  #pragma unroll 1
  for (int d = 0; d < head_dim; ++d) state[16 + d] = 0.0f;
}

static inline void stream_rows(const bfloat16* q, const bfloat16* kv,
                               float* state, int head_dim, float scale,
                               int rows, int reset) {
  if (reset) reset_state(state, head_dim);
  #pragma unroll 1
  for (int r = 0; r < rows; ++r) {
    const bfloat16* k = kv + r * (2 * head_dim);
    const bfloat16* v = k + head_dim;
    float sum = 0.0f;
    for (int d = 0; d < head_dim; d += kLane) {
      const auto qv = aie::load_v<kLane>(q + d);
      const auto kvv = aie::load_v<kLane>(k + d);
      sum += aie::reduce_add(
          aie::mul(qv, kvv).template to_vector<float>());
    }
    const float score = next_smul(sum, scale);
    const float m_old = state[0];
    float p;
    if (next_fgt(score, m_old)) {
      const float corr = fast_exp(m_old - score);
      state[0] = score;
      state[1] = next_smul(state[1], corr);
      scale_acc(state + 16, corr, head_dim);
      p = 1.0f;
    } else {
      p = fast_exp(score - m_old);
    }
    state[1] += p;
    add_v(state + 16, v, p, head_dim);
  }
}

static inline void send_step(const float* state, int head_dim) {
  aie::vector<float, 16> header = aie::broadcast<float, 16>(0.0f);
  header[0] = state[0];
  header[1] = state[1];
  put_mcd(header);
  #pragma unroll 1
  for (int d = 0; d < head_dim; d += 16) {
    put_mcd(aie::load_v<16>(state + 16 + d));
  }
}

static inline void recv_step(float* state, int head_dim) {
  const auto header = get_scd_v16float();
  const float m_in = header[0];
  const float l_in = header[1];
  const bool local_wins = !next_fgt(m_in, state[0]);
  const float m_new = local_wins ? state[0] : m_in;
  const float diff = local_wins ? (m_in - state[0]) : (state[0] - m_in);
  const float corr = fast_exp(diff);
  const float c_local = local_wins ? 1.0f : corr;
  const float c_in = local_wins ? corr : 1.0f;
  state[1] = next_smul(state[1], c_local) + next_smul(l_in, c_in);
  state[0] = m_new;
  #pragma unroll 1
  for (int d = 0; d < head_dim; d += 16) {
    const aie::vector<float, 16> incoming = get_scd_v16float();
    const aie::vector<float, 16> acc =
        aie::load_v<16>(state + 16 + d);
    const aie::vector<float, 16> merged = aie::add(
        aie::mul(acc, c_local), aie::mul(incoming, c_in));
    aie::store_v(state + 16 + d, merged);
  }
}
}  // namespace

#ifdef ATTN_PROD_SCRATCH
// Production calls pass an explicit row count and never use the old reset-
// inside-stream flag: the worker resets once with mode 4 before streaming.
static inline void stream_attention_state(const bfloat16* q,
                                          const bfloat16* kv, float* state,
                                          int32_t mode, int32_t rows_arg,
                                          const int32_t* cfg) {
  const int head_dim = cfg[ATTN_CFG_HEAD_DIM];
  const float scale = bits_to_float(cfg[ATTN_CFG_SCALE]);
  if (mode == 4) {
    reset_state(state, head_dim);
  } else if (mode == 0) {
    stream_rows(q, kv, state, head_dim, scale, rows_arg, 0);
  } else if (mode == 1) {
    send_step(state, head_dim);
  } else {
    recv_step(state, head_dim);
  }
}

extern "C" void decode_stream_attention_state_op(
    const bfloat16* scratch, int32_t q_off, const bfloat16* kv,
    float* state, int32_t mode, int32_t rows_arg, const int32_t* cfg) {
  stream_attention_state(scratch + q_off, kv, state, mode, rows_arg, cfg);
}
#else
static inline void stream_attention_state(const bfloat16* q,
                                          const bfloat16* kv, float* state,
                                          int32_t mode, int32_t reset_flag,
                                          const int32_t* cfg) {
  const int head_dim = cfg[ATTN_CFG_HEAD_DIM];
  const float scale = bits_to_float(cfg[ATTN_CFG_SCALE]);
  if (mode == 4) {
    reset_state(state, head_dim);
  } else if (mode == 0 || mode == 3) {
    const int rows = (mode == 3) ? 1 : cfg[ATTN_CFG_ROWS];
    stream_rows(q, kv, state, head_dim, scale, rows, reset_flag);
  } else if (mode == 1) {
    send_step(state, head_dim);
  } else {
    recv_step(state, head_dim);
  }
}

extern "C" void decode_stream_attention_state_op(const bfloat16* q,
                                                 const bfloat16* kv,
                                                 float* state,
                                                 int32_t mode,
                                                 int32_t reset_flag,
                                                 const int32_t* cfg) {
  stream_attention_state(q, kv, state, mode, reset_flag, cfg);
}
#endif
