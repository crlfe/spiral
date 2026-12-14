// Two Q6_K output bands for one reduction step.
//
// Each split slot carries one 256-row x 16-column Q6_K tile for a different
// output band. Both bands share the broadcasted 256-row input step. The kernel
// keeps a persistent f32 accumulator and either clears it (the first K step)
// or accumulates into it; both bands are written as bf16 on every step so the
// output ring stays balanced. Only the final step's output is meaningful.

#include <stdint.h>

#include <aie_api/aie.hpp>

#include "quants/q6_k/mmul.aie.h"

namespace {

constexpr int32_t kFormatQ6K = 14;
constexpr int32_t kConfigWords = 16;
constexpr int kTileRows = 256;
constexpr int kTileCols = 16;
constexpr int kOutputsElems = 4 * kTileCols;

static_assert(kTileRows == spiral::quants::q6_k::kTransportTileRows);

}  // namespace

extern "C" void q6_k_tile(const uint8_t* packed0,
                          const uint8_t* packed1,
                          const uint16_t* inputs,
                          const int32_t* config,
                          int32_t* config_out,
                          float* accum,
                          bfloat16* out0,
                          bfloat16* out1) {
  for (int32_t i = 0; i < kConfigWords; ++i) config_out[i] = config[i];
  if (config[0] != kFormatQ6K) return;
  if (config[1] != 0) {
    for (int i = 0; i < 2 * kOutputsElems; ++i) accum[i] = 0.0f;
  }

  aie::scoped_mode rounding{aie::rounding_mode::conv_even};
  spiral::quants::q6_k::unpack_mmul<kTileRows, kTileCols>(
      packed0, reinterpret_cast<const bfloat16*>(inputs), accum);
  spiral::quants::q6_k::unpack_mmul<kTileRows, kTileCols>(
      packed1, reinterpret_cast<const bfloat16*>(inputs),
      accum + kOutputsElems);

  for (int i = 0; i < kOutputsElems; ++i) {
    out0[i] = bfloat16(accum[i]);
    out1[i] = bfloat16(accum[kOutputsElems + i]);
  }
}
