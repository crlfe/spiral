#include "attention_common.aie.h"

extern "C" void attention_tile(const bfloat16* q, const bfloat16* kv,
                               float* state_buf) {
  using namespace spiral::poc::attention;
  event0();
  const bfloat16* k = kv;
  const bfloat16* v = kv + kTileKeys * kHeadDim;
  auto* state = reinterpret_cast<State*>(state_buf);
  float scores[kRows][kTileKeys];
  for (int j = 0; j < kTileKeys; ++j) {
    for (int r = 0; r < kRows; ++r) {
      scores[r][j] =
          dot_row(q + r * kHeadDim, k + j * kHeadDim) * kScale;
    }
  }
  for (int j = 0; j < kTileKeys; ++j) {
    for (int r = 0; r < kRows; ++r) {
      const float score = scores[r][j];
      const float m_old = state->m[r];
      const float m_new = score > m_old ? score : m_old;
      const float corr = fast_exp(m_old - m_new);
      const float p = fast_exp(score - m_new);
      state->m[r] = m_new;
      state->l[r] = state->l[r] * corr + p;
      update_output(state->acc + r * kHeadDim, v + j * kHeadDim, corr, p);
    }
  }
  event1();
}
