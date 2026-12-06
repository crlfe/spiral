#include "attention_common.aie.h"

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

extern "C" void attention_tile(const bfloat16* q, const bfloat16* kv,
                               float* state_buf) {
  using namespace spiral::poc::attention;
#ifndef ATTN_DISABLE_EVENTS
  event0();
#endif
  const bfloat16* k = kv;
  const bfloat16* v = kv + kTileKeys * kHeadDim;
  auto* state = reinterpret_cast<State*>(state_buf);

  float scores[kRows][kTileKeys];
#pragma unroll 1
  for (int j = 0; j < kTileKeys; ++j) {
    aie::accum<accfloat, kLane> partial[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      partial[r] = aie::accum<accfloat, kLane>(
          aie::broadcast<float, kLane>(0.0f));
    }
    // One K block feeds all four query rows; reduce once per row/key.
    for (int d = 0; d < kHeadDim; d += kLane) {
      const BfVec k_vec = aie::load_v<kLane>(k + j * kHeadDim + d);
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        const BfVec q_vec =
            aie::load_v<kLane>(q + r * kHeadDim + d);
        partial[r] = aie::mac(partial[r], q_vec, k_vec);
      }
    }
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      scores[r][j] =
          aie::reduce_add(partial[r].template to_vector<float>()) * kScale;
    }
  }

#ifdef ATTN_VECTOR_EXP
#if ATTN_TILE_KEYS == 16
#pragma unroll 1
  for (int r = 0; r < kRows; r += 2) {
    const auto s0 = aie::load_v<16>(scores[r]);
    const auto s1 = aie::load_v<16>(scores[r + 1]);
    const float m0 = aie::reduce_max(s0);
    const float m1 = aie::reduce_max(s1);
    const float n0 = m0 > state->m[r] ? m0 : state->m[r];
    const float n1 = m1 > state->m[r + 1] ? m1 : state->m[r + 1];
    const float c0 = fast_exp(state->m[r] - n0);
    const float c1 = fast_exp(state->m[r + 1] - n1);
    state->m[r] = n0;
    state->m[r + 1] = n1;

    float* acc0 = state->acc + r * kHeadDim;
    float* acc1 = state->acc + (r + 1) * kHeadDim;
    if (c0 != 1.0f) {
      rescale_output(acc0, c0);
    }
    if (c1 != 1.0f) {
      rescale_output(acc1, c1);
    }

    const auto sh0 = aie::sub(s0, aie::broadcast<float, 16>(n0));
    const auto sh1 = aie::sub(s1, aie::broadcast<float, 16>(n1));
    aie::vector<float, 32> x;
    x.template insert<16>(0, sh0);
    x.template insert<16>(1, sh1);
    const auto p = exp_f32_vec(x);
    const auto p0 = p.template extract<16>(0);
    const auto p1 = p.template extract<16>(1);
    aie::accum<accfloat, 16> q0(p0);
    aie::accum<accfloat, 16> q1(p1);
    const auto f0 = q0.template to_vector<float>();
    const auto f1 = q1.template to_vector<float>();
    float pv0[16];
    float pv1[16];
    aie::store_v(pv0, f0);
    aie::store_v(pv1, f1);
    const float sum0 = aie::reduce_add(f0);
    const float sum1 = aie::reduce_add(f1);
#pragma unroll 1
    for (int j = 0; j < 16; ++j) {
      add_output(acc0, v + j * kHeadDim, pv0[j]);
      add_output(acc1, v + j * kHeadDim, pv1[j]);
    }
    state->l[r] = state->l[r] * c0 + sum0;
    state->l[r + 1] = state->l[r + 1] * c1 + sum1;
  }
#else
#pragma unroll 1
  for (int r = 0; r < kRows; ++r) {
    float m_tile = scores[r][0];
#pragma unroll
    for (int j = 1; j < kTileKeys; ++j) {
      m_tile = scores[r][j] > m_tile ? scores[r][j] : m_tile;
    }
    const float m_old = state->m[r];
    const float m_new = m_tile > m_old ? m_tile : m_old;
    const float corr = fast_exp(m_old - m_new);
    state->m[r] = m_new;
    float* acc = state->acc + r * kHeadDim;
    rescale_output(acc, corr);
    float sum_p = 0.0f;
#pragma unroll 1
    for (int j = 0; j < kTileKeys; ++j) {
      const float p = fast_exp(scores[r][j] - m_new);
      sum_p += p;
      add_output(acc, v + j * kHeadDim, p);
    }
    state->l[r] = state->l[r] * corr + sum_p;
  }
#endif
#else
#pragma unroll 1
  for (int r = 0; r < kRows; ++r) {
    float m_tile = scores[r][0];
#pragma unroll
    for (int j = 1; j < kTileKeys; ++j) {
      m_tile = scores[r][j] > m_tile ? scores[r][j] : m_tile;
    }
    const float m_old = state->m[r];
    const float m_new = m_tile > m_old ? m_tile : m_old;
    const float corr = fast_exp(m_old - m_new);
    state->m[r] = m_new;
    float* acc = state->acc + r * kHeadDim;
#ifdef ATTN_PRECISE_ACCUM
    if (corr != 1.0f) {
      rescale_output(acc, corr);
    }
#else
    rescale_output(acc, corr);
#endif
    float sum_p = 0.0f;
#pragma unroll 1
    for (int j = 0; j < kTileKeys; ++j) {
      const float p = fast_exp(scores[r][j] - m_new);
      sum_p += p;
      add_output(acc, v + j * kHeadDim, p);
    }
    state->l[r] = state->l[r] * corr + sum_p;
  }
#endif
#ifndef ATTN_DISABLE_EVENTS
  event1();
#endif
}
