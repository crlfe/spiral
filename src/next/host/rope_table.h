#pragma once

// Host-side RoPE cos/sin table generation for the head preprocess kernel.
// The table is pair-split bf16: [cos, sin], one entry per rotary pair, matching
// Gemma 4's normal (adjacent-pair) RoPE and proportional rope_freqs factors.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace spiral::next {

inline uint16_t float_to_bf16_bits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7fffu + lsb;
  return static_cast<uint16_t>(bits >> 16);
}

inline float bf16_bits_to_float(uint16_t bits) {
  const uint32_t value = static_cast<uint32_t>(bits) << 16;
  float f = 0.0f;
  std::memcpy(&f, &value, sizeof(f));
  return f;
}

// out has `head_dim` uint16_t entries: cos[head_dim/2] then sin[head_dim/2].
// freq_factors may be null (SWA/plain RoPE), otherwise it must hold
// head_dim/2 proportional factors.
inline void fill_rope_table_bf16(float position, float base, int head_dim,
                                 const float* freq_factors,
                                 uint16_t* out, float freq_scale = 1.0f) {
  if (out == nullptr || head_dim <= 0 || (head_dim & 1)) return;
  const int pairs = head_dim / 2;
  const float theta_scale =
      std::pow(base, -2.0f / static_cast<float>(head_dim));
  float theta = position;
  for (int j = 0; j < pairs; ++j) {
    const float ff = freq_factors == nullptr ? 1.0f : freq_factors[j];
    const float angle = (theta * freq_scale) / ff;
    out[j] = float_to_bf16_bits(std::cos(angle));
    out[pairs + j] = float_to_bf16_bits(std::sin(angle));
    theta *= theta_scale;
  }
}

}  // namespace spiral::next
