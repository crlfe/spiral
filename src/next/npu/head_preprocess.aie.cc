#include <stdint.h>
#include <aie_api/aie.hpp>
#include "scalar_f32.aie.h"

#ifndef ATTN_EPS
#define ATTN_EPS 1.0e-6f
#endif
#ifndef ATTN_CFG_HEAD_DIM
#define ATTN_CFG_HEAD_DIM 0
#endif
#ifndef ATTN_CFG_INV_DIM
#define ATTN_CFG_INV_DIM 1
#endif
#ifndef ATTN_CFG_Q_GAIN
#define ATTN_CFG_Q_GAIN 2
#endif
#ifndef ATTN_CFG_K_GAIN
#define ATTN_CFG_K_GAIN 3
#endif

namespace {
constexpr int kLane = 32;
using BfVec = aie::vector<bfloat16, kLane>;
using Acc = aie::accum<accfloat, kLane>;

static inline float bits_to_float(int32_t bits) {
  union {
    int32_t i;
    float f;
  } v{bits};
  return v.f;
}

static inline float sum_sq_bf16(const bfloat16* x, int head_dim) {
  Acc acc(aie::zeros<float, kLane>());
  #pragma unroll 1
  for (int d = 0; d < head_dim; d += kLane) {
    const BfVec v = aie::load_v<kLane>(x + d);
    acc = aie::mac(acc, v, v);
  }
  return aie::reduce_add(acc.template to_vector<float>());
}

// Q/K vectors use the pair-split layout [even dims | odd dims]; the bf16
// cos/sin table has the same half split and is computed per token on the host.
static inline void norm_rope_split(const bfloat16* src, const bfloat16* cs,
                                   float scale, int half, bfloat16* dst) {
  const BfVec sv = aie::broadcast<bfloat16, kLane>(bfloat16(scale));
  #pragma unroll 1
  for (int j = 0; j < half; j += kLane) {
    const BfVec ev = aie::mul(
        aie::load_v<kLane>(src + j), sv).template to_vector<bfloat16>();
    const BfVec od = aie::mul(
        aie::load_v<kLane>(src + half + j), sv)
        .template to_vector<bfloat16>();
    const BfVec c = aie::load_v<kLane>(cs + j);
    const BfVec s = aie::load_v<kLane>(cs + half + j);
    const BfVec rot_e = aie::sub(aie::mul(ev, c), aie::mul(od, s))
        .template to_vector<bfloat16>();
    const BfVec rot_o = aie::add(aie::mul(ev, s), aie::mul(od, c))
        .template to_vector<bfloat16>();
    aie::store_v(dst + j, rot_e);
    aie::store_v(dst + half + j, rot_o);
  }
}

static inline void norm_copy(const bfloat16* src, float scale,
                             int head_dim, bfloat16* dst) {
  const BfVec sv = aie::broadcast<bfloat16, kLane>(bfloat16(scale));
  #pragma unroll 1
  for (int d = 0; d < head_dim; d += kLane) {
    const BfVec y = aie::mul(
        aie::load_v<kLane>(src + d), sv).template to_vector<bfloat16>();
    aie::store_v(dst + d, y);
  }
}

using FVec = aie::vector<float, kLane>;

static inline BfVec scaled_gain(const bfloat16* gain, float scale) {
  const BfVec gb = aie::load_v<kLane>(gain);
  const FVec gf = aie::accum<accfloat, kLane>(gb).template to_vector<float>();
  const FVec sf = aie::broadcast<float, kLane>(scale);
  const FVec product = aie::mul(gf, sf);
  return aie::accum<accfloat, kLane>(product).template to_vector<bfloat16>();
}

static inline void norm_rope_gain(const bfloat16* src, const bfloat16* cs,
                                  const bfloat16* gain, float scale, int half,
                                  bfloat16* dst) {
  #pragma unroll 1
  for (int j = 0; j < half; j += kLane) {
    const BfVec ge = scaled_gain(gain + j, scale);
    const BfVec go = scaled_gain(gain + half + j, scale);
    const BfVec ev = aie::mul(
        aie::load_v<kLane>(src + j), ge).template to_vector<bfloat16>();
    const BfVec od = aie::mul(
        aie::load_v<kLane>(src + half + j), go)
        .template to_vector<bfloat16>();
    const BfVec c = aie::load_v<kLane>(cs + j);
    const BfVec s = aie::load_v<kLane>(cs + half + j);
    const BfVec rot_e = aie::sub(aie::mul(ev, c), aie::mul(od, s))
        .template to_vector<bfloat16>();
    const BfVec rot_o = aie::add(aie::mul(ev, s), aie::mul(od, c))
        .template to_vector<bfloat16>();
    aie::store_v(dst + j, rot_e);
    aie::store_v(dst + half + j, rot_o);
  }
}

static inline void preprocess_rows_gain(const bfloat16* raw_qkv,
                                        const bfloat16* rope_cs,
                                        const bfloat16* gain_vec,
                                        bfloat16* q_out, bfloat16* kv_out,
                                        int head_dim, float inv_dim,
                                        float eps) {
  const auto prev_rounding = aie::swap_rounding(aie::rounding_mode::conv_even);
  const int half = head_dim >> 1;
  constexpr int kRows = 10;  // 8 Q heads, shared K, shared V
  const bfloat16* q_gain = gain_vec;
  const bfloat16* k_gain = gain_vec + head_dim;
  #pragma unroll 1
  for (int h = 0; h < kRows; ++h) {
    const bfloat16* src = raw_qkv + h * head_dim;
    const float mean = next_smul(sum_sq_bf16(src, head_dim), inv_dim);
    const float scale = aie::invsqrt(mean + eps);
    if (h == 9) {
      norm_copy(src, scale, head_dim, kv_out + head_dim);
    } else {
      const bfloat16* gain = h == 8 ? k_gain : q_gain;
      bfloat16* dst = h == 8 ? kv_out : q_out + h * head_dim;
      norm_rope_gain(src, rope_cs, gain, scale, half, dst);
    }
  }
  aie::set_rounding(prev_rounding);
}

static inline void preprocess_rows(const bfloat16* raw_qkv,
                                   const bfloat16* rope_cs,
                                   bfloat16* q_out, bfloat16* kv_out,
                                   int head_dim, float inv_dim,
                                   float q_gain, float k_gain) {
  const auto prev_rounding = aie::swap_rounding(aie::rounding_mode::conv_even);
  const int half = head_dim >> 1;
  constexpr int kRows = 10;  // 8 Q heads, shared K, shared V
  #pragma unroll 1
  for (int h = 0; h < kRows; ++h) {
    const bfloat16* src = raw_qkv + h * head_dim;
    const float gain = h < 8 ? q_gain : (h == 8 ? k_gain : 1.0f);
    const float mean = next_smul(sum_sq_bf16(src, head_dim), inv_dim);
    const float scale = next_smul(aie::invsqrt(mean + ATTN_EPS), gain);
    if (h == 9) {
      norm_copy(src, scale, head_dim, kv_out + head_dim);
    } else {
      bfloat16* dst = (h == 8) ? kv_out : (q_out + h * head_dim);
      norm_rope_split(src, rope_cs, scale, half, dst);
    }
  }
  aie::set_rounding(prev_rounding);
}
}  // namespace

#ifdef ATTN_PROD_SCRATCH
extern "C" void decode_head_preprocess_gain(bfloat16* scratch,
                                            int32_t raw_off,
                                            int32_t rope_off,
                                            int32_t gain_off,
                                            int32_t q_off,
                                            int32_t kv_off,
                                            const int32_t* cfg) {
  const int head_dim = cfg[ATTN_CFG_HEAD_DIM];
  preprocess_rows_gain(scratch + raw_off, scratch + rope_off,
                       scratch + gain_off, scratch + q_off,
                       scratch + kv_off, head_dim,
                       bits_to_float(cfg[ATTN_CFG_INV_DIM]),
                       bits_to_float(cfg[39]));
}
#else
// cfg: [head_dim, float_bits(inv_dim), float_bits(q_gain),
//       float_bits(k_gain)]
extern "C" void decode_head_preprocess(const bfloat16* raw_qkv,
                                       const bfloat16* rope_cs,
                                       bfloat16* q_out,
                                       bfloat16* kv_out,
                                       const int32_t* cfg) {
  const int head_dim = cfg[ATTN_CFG_HEAD_DIM];
  preprocess_rows(raw_qkv, rope_cs, q_out, kv_out, head_dim,
                  bits_to_float(cfg[ATTN_CFG_INV_DIM]),
                  bits_to_float(cfg[ATTN_CFG_Q_GAIN]),
                  bits_to_float(cfg[ATTN_CFG_K_GAIN]));
}
#endif
