#include "attention_common.aie.h"

extern "C" void attention_final(const float* state_buf, bfloat16* out) {
  using namespace spiral::poc::attention;
  const auto* state = reinterpret_cast<const State*>(state_buf);
  for (int r = 0; r < kRows; ++r) {
    const float inv = 1.0f / state->l[r];
    for (int d = 0; d < kHeadDim; ++d) {
      out[r * kHeadDim + d] =
          bfloat16(state->acc[r * kHeadDim + d] * inv);
    }
  }
}
