#pragma once

// AIE2P scalar float multiply/divide/convert/compare avoid the soft-float
// libcalls (__mulsf3, __divsf3, __floatsisf, __fixsfsi, __gesf2) that would
// otherwise be linked into every compute tile. These helpers route through
// single-lane vector hardware operations and IEEE bit-order compares.

#include <aie_api/aie.hpp>
#include <stdint.h>

static inline float next_fbits_to_float(uint32_t bits) {
  union { float f; uint32_t u; } v;
  v.u = bits;
  return v.f;
}

static inline uint32_t next_float_bits(float x) {
  union { float f; uint32_t u; } v;
  v.f = x;
  return v.u;
}

__attribute__((noinline, weak)) float next_smul(float a, float b) {
  return ::aie::mul(::aie::broadcast<float, 16>(a), b)
      .template to_vector<float>()[0];
}

static inline float next_fdiv(float a, float b) {
  const auto invb = ::aie::inv(::aie::broadcast<float, 16>(b));
  return ::aie::mul(invb, a).template to_vector<float>()[0];
}

static inline float next_itof(int32_t n) {
  return ::aie::to_float(n);
}

static inline int32_t next_ftoi(float x) {
  return ::aie::to_fixed<int32_t>(x);
}

static inline int32_t next_forder(float x) {
  const uint32_t u = next_float_bits(x);
  if (u & 0x80000000u) {
    return static_cast<int32_t>(0x80000000u - u);
  }
  return static_cast<int32_t>(u);
}

static inline bool next_fgt(float a, float b) {
  return next_forder(a) > next_forder(b);
}

static inline bool next_flt(float a, float b) {
  return next_forder(a) < next_forder(b);
}

static inline bool next_fge(float a, float b) {
  return next_forder(a) >= next_forder(b);
}

static inline bool next_fneg(float x) {
  return (next_float_bits(x) & 0x80000000u) != 0;
}
