// Resident slot dispatcher for the real dequant-mmul tails.
//
// The resident owns the common output zeroing, rounding mode and tracing; the
// slot contains only the format-specific dequant+mmul body.  The format is
// selected by the image in the slot, not by the entry point.

#include <stdint.h>

#include <aie_api/aie.hpp>

using bf16 = uint16_t;

namespace {
constexpr int kOutputElems = (16 / 8) * 32;  // 256x16 tile
}

static inline void stage(int slot, const uint8_t *packed,
                         const bf16 *inputs, float *outputs) {
  for (int i = 0; i < kOutputElems; ++i) {
    outputs[i] = 0.0f;
  }
  aie::scoped_mode rounding{aie::rounding_mode::conv_even};
  event0();
  if (slot == 0) {
    reinterpret_cast<void (*)(const uint8_t *, const bf16 *, float *)>(0x22000)(
        packed, inputs, outputs);
  } else {
    reinterpret_cast<void (*)(const uint8_t *, const bf16 *, float *)>(0x23000)(
        packed, inputs, outputs);
  }
  event1();
}

extern "C" void stage_a_q4(const uint8_t *packed, const bf16 *inputs,
                           float *outputs) {
  stage(0, packed, inputs, outputs);
}

extern "C" void stage_a_q6(const uint8_t *packed, const bf16 *inputs,
                           float *outputs) {
  stage(0, packed, inputs, outputs);
}

extern "C" void stage_b_q4(const uint8_t *packed, const bf16 *inputs,
                           float *outputs) {
  stage(1, packed, inputs, outputs);
}

extern "C" void stage_b_q6(const uint8_t *packed, const bf16 *inputs,
                           float *outputs) {
  stage(1, packed, inputs, outputs);
}
