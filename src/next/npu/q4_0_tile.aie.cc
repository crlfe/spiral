// Two Q4_0 output bands for one reduction step.
//
// Each split slot carries one 64-row x 16-column Q4_0 tile for a different
// output band. Both bands share the broadcasted 64-row input step. The kernel
// keeps a persistent f32 accumulator and either clears it (the first K step)
// or accumulates into it; both bands are written as bf16 on every step so the
// output ring stays balanced. Only the final step's output is meaningful.

#include <stdint.h>

#include <aie_api/aie.hpp>

#include "quants/q4_0/mmul.aie.h"

namespace {

constexpr int32_t kFormatQ4_0 = 2;
constexpr int32_t kConfigWords = 16;
constexpr int kTileRows = 64;
constexpr int kTileCols = 16;
constexpr int kOutputsElems = 4 * kTileCols;

static_assert(kTileRows == spiral::quants::q4_0::kRecordRows);

}  // namespace

extern "C" void q4_0_tile(const uint8_t* packed0,
                          const uint8_t* packed1,
                          const uint16_t* inputs,
                          const int32_t* config,
                          int32_t* config_out,
                          float* accum,
                          bfloat16* out0,
                          bfloat16* out1) {
  for (int32_t i = 0; i < kConfigWords; ++i) config_out[i] = config[i];
  if (config[0] != kFormatQ4_0) return;
  if (config[1] != 0) {
    for (int i = 0; i < 2 * kOutputsElems; ++i) accum[i] = 0.0f;
  }

  aie::scoped_mode rounding{aie::rounding_mode::conv_even};
  spiral::quants::q4_0::unpack_mmul_64<kTileCols>(
      packed0, reinterpret_cast<const bfloat16*>(inputs), accum);
  spiral::quants::q4_0::unpack_mmul_64<kTileCols>(
      packed1, reinterpret_cast<const bfloat16*>(inputs),
      accum + kOutputsElems);

  for (int i = 0; i < kOutputsElems; ++i) {
    out0[i] = bfloat16(accum[i]);
    out1[i] = bfloat16(accum[kOutputsElems + i]);
  }
}
