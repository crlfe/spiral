#pragma once

#include <stdint.h>

#include <aie_api/aie.hpp>

#include "../common/attention_common.aie.h"

namespace spiral::poc::attention::chain4 {

using Header = aie::vector<float, 16>;

static inline void send_state(const State* state) {
  Header header = aie::broadcast<float, 16>(0.0f);
  for (int r = 0; r < kRows; ++r) {
    header[r] = state->m[r];
    header[4 + r] = state->l[r];
  }
  put_mcd(header);
  for (int i = 0; i < kRows * kHeadDim; i += 16) {
    put_mcd(aie::load_v<16>(state->acc + i));
  }
}

// Read the west state, merge it into this tile's local partial, and leave the
// result in `state`.  The cascade payload is f32; only the final bf16 store
// rounds.
static inline void recv_merge(State* state) {
  const Header header = get_scd_v16float();
  float m_in[kRows];
  float l_in[kRows];
  for (int r = 0; r < kRows; ++r) {
    m_in[r] = header[r];
    l_in[r] = header[4 + r];
  }

  float m_new[kRows];
  float c_local[kRows];
  float c_in[kRows];
  for (int r = 0; r < kRows; ++r) {
    m_new[r] = state->m[r] > m_in[r] ? state->m[r] : m_in[r];
    c_local[r] = fast_exp(state->m[r] - m_new[r]);
    c_in[r] = fast_exp(m_in[r] - m_new[r]);
    state->l[r] = state->l[r] * c_local[r] + l_in[r] * c_in[r];
    state->m[r] = m_new[r];
  }

  for (int i = 0; i < kRows * kHeadDim; i += 16) {
    const int r = i / kHeadDim;
    const aie::vector<float, 16> incoming = get_scd_v16float();
    const aie::vector<float, 16> acc = aie::load_v<16>(state->acc + i);
    const aie::vector<float, 16> merged = aie::add(
        aie::mul(acc, c_local[r]), aie::mul(incoming, c_in[r]));
    aie::store_v(state->acc + i, merged);
  }
}

static inline void write_output(const State* state, bfloat16* out) {
  for (int r = 0; r < kRows; ++r) {
    const aie::vector<float, 16> inv =
        aie::broadcast<float, 16>(1.0f / state->l[r]);
    for (int d = 0; d < kHeadDim; d += 16) {
      const int i = r * kHeadDim + d;
      const auto scaled = aie::mul(aie::load_v<16>(state->acc + i), inv);
      aie::store_v(out + i, scaled.template to_vector<bfloat16>());
    }
  }
}

}  // namespace spiral::poc::attention::chain4
