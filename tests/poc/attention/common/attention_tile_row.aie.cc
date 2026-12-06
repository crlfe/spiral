#include "attention_common.aie.h"

// One query row (slot) against its own K/V cache tile.  The four rows of the
// state are independent slots, so the worker streams one slot's K/V at a time.
extern "C" void attention_tile_row(const bfloat16* q, const bfloat16* kv,
                                   float* state_buf, int32_t row,
                                   const int32_t* config, int32_t pos,
                                   int32_t tile) {
  using namespace spiral::poc::attention;
#ifndef ATTN_DISABLE_EVENTS
  event0();
#endif
  const bfloat16* k = kv;
  const bfloat16* v = kv + kTileKeys * kHeadDim;
  auto* state = reinterpret_cast<State*>(state_buf);
  const bfloat16* q_row = q + row * kHeadDim;

  float scores[kTileKeys];
#pragma unroll 1
  for (int j = 0; j < kTileKeys; ++j) {
    aie::accum<accfloat, kLane> partial = aie::accum<accfloat, kLane>(
        aie::broadcast<float, kLane>(0.0f));
    for (int d = 0; d < kHeadDim; d += kLane) {
      const BfVec k_vec = aie::load_v<kLane>(k + j * kHeadDim + d);
      const BfVec q_vec = aie::load_v<kLane>(q_row + d);
      partial = aie::mac(partial, q_vec, k_vec);
    }
    scores[j] =
        aie::reduce_add(partial.template to_vector<float>()) * kScale;
  }

  // The host compacts the valid keys to the front and pads the tail to a
  // tile multiple.  config[1 + row] is this slot's valid count; the padding
  // lanes are set below the score range so they contribute nothing.
  constexpr int kPart = ATTN_PART_TILES * kTileKeys;
  const int valid_tile =
      config[1 + row] - pos * kPart - tile * kTileKeys;
  if (valid_tile <= 0) {
#ifndef ATTN_DISABLE_EVENTS
    event1();
#endif
    return;
  }
  for (int j = valid_tile < kTileKeys ? valid_tile : kTileKeys;
       j < kTileKeys; ++j) {
    scores[j] = -100.0f;
  }

  float m_tile = scores[0];
#pragma unroll
  for (int j = 1; j < kTileKeys; ++j) {
    m_tile = scores[j] > m_tile ? scores[j] : m_tile;
  }
  const float m_old = state->m[row];
  const float m_new = m_tile > m_old ? m_tile : m_old;
  const float corr = fast_exp(m_old - m_new);
  state->m[row] = m_new;

  float* acc = state->acc + row * kHeadDim;
#ifdef ATTN_PRECISE_ACCUM
  if (corr != 1.0f) {
    rescale_output(acc, corr);
  }
#else
  rescale_output(acc, corr);
#endif

  float sum_p = 0.0f;
#ifdef ATTN_VECTOR_EXP
#if ATTN_TILE_KEYS == 16
  const auto svec = aie::load_v<ATTN_TILE_KEYS>(scores);
  const auto shifted = aie::sub(
      svec, aie::broadcast<float, ATTN_TILE_KEYS>(m_new));
  aie::vector<float, 32> x = aie::broadcast<float, 32>(0.0f);
  x.template insert<ATTN_TILE_KEYS>(0, shifted);
  const auto p = exp_f32_vec(x);
  const auto p0 = p.template extract<ATTN_TILE_KEYS>(0);
  aie::accum<accfloat, ATTN_TILE_KEYS> pacc(p0);
  const auto pf = pacc.template to_vector<float>();
  float pv[ATTN_TILE_KEYS];
  aie::store_v(pv, pf);
  // The tail lanes are padding; force their weight to zero.  The vector
  // exponential may not be finite at the padding score, so do not fold it
  // into the sum.
  for (int j = valid_tile < kTileKeys ? valid_tile : kTileKeys;
       j < kTileKeys; ++j) {
    pv[j] = 0.0f;
  }
  sum_p = 0.0f;
  for (int j = 0; j < kTileKeys; ++j) {
    sum_p += pv[j];
    add_output(acc, v + j * kHeadDim, pv[j]);
  }
#else
  for (int j = 0; j < kTileKeys && j < valid_tile; ++j) {
    const float p = fast_exp(scores[j] - m_new);
    sum_p += p;
    add_output(acc, v + j * kHeadDim, p);
  }
#endif
#else
  for (int j = 0; j < kTileKeys && j < valid_tile; ++j) {
    const float p = fast_exp(scores[j] - m_new);
    sum_p += p;
    add_output(acc, v + j * kHeadDim, p);
  }
#endif
  state->l[row] = state->l[row] * corr + sum_p;
#ifndef ATTN_DISABLE_EVENTS
  event1();
#endif
}
