#include <stdint.h>
#include <aie_api/aie.hpp>
#include "scalar_f32.aie.h"

#ifndef ATTN_CFG_HEAD_DIM
#define ATTN_CFG_HEAD_DIM 0
#endif

namespace {
constexpr int kLane = 32;
using FVec = aie::vector<float, kLane>;
}  // namespace

extern "C" void decode_stream_attention_write(const float* state,
                                              bfloat16* scratch,
                                              int32_t q_off,
                                              const int32_t* cfg) {
  bfloat16* out = scratch + q_off;
  const int head_dim = cfg[ATTN_CFG_HEAD_DIM];
  const FVec iv = aie::inv(aie::broadcast<float, kLane>(state[1]));
  #pragma unroll 1
  for (int d = 0; d < head_dim; d += kLane) {
    const FVec v = aie::mul(
        aie::load_v<kLane>(state + 16 + d), iv).template to_vector<float>();
    aie::accum<accfloat, kLane> a;
    a.from_vector(v);
    aie::store_v(out + d, a.template to_vector<bfloat16>());
  }
}
