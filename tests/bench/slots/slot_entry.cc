// Format-only slot tail: the common zeroing, rounding mode and events live in
// the resident.  The slot contains only the dequant+mmul body.

#include <stdint.h>

#include <aie_api/aie.hpp>

#define QUANTS_STRINGIFY_(x) #x
#define QUANTS_STRINGIFY(x) QUANTS_STRINGIFY_(x)

// clang-format off
#include QUANTS_STRINGIFY(quants/QUANTS_FORMAT/mmul.aie.h)
// clang-format on

extern "C" void slot_entry(const uint8_t *packed,
                           const bfloat16 *inputs, float *outputs) {
  using namespace spiral::quants::QUANTS_FORMAT;
  unpack_mmul<QUANTS_WEIGHTS_ROWS, QUANTS_WEIGHTS_COLS>(packed, inputs,
                                                        outputs);
}
