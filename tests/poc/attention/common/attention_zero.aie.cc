#include "attention_common.aie.h"

extern "C" void attention_zero(float* state_buf) {
  using namespace spiral::poc::attention;
#ifdef ATTN_CHAIN_TRACE_BEGIN
  event0();
#endif
  auto* state = reinterpret_cast<State*>(state_buf);
  for (int r = 0; r < kRows; ++r) {
    state->m[r] = -1.0e30f;
    state->l[r] = 0.0f;
    for (int d = 0; d < kHeadDim; ++d) {
      state->acc[r * kHeadDim + d] = 0.0f;
    }
  }
}
