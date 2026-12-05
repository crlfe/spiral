#include "attention_common.aie.h"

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
    // Most tiles do not raise the running max.  Skipping the rescale keeps
    // the f32 accumulator exact instead of round-tripping it through bf16
    // hi/lo limbs for corr == 1.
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
#ifndef ATTN_DISABLE_EVENTS
  event1();
#endif
}
