// One Q4_0 output band for one reduction step.
//
// A split slot carries one 64-row x 16-column Q4_0 tile for one output band.
// The band's f32 accumulator persists across waves; config word 1 clears it on
// the first K step. The band is written as bf16 on every step so the output
// ring stays balanced; only the final step's output is meaningful.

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

extern "C" void q4_0_tile(const uint8_t* packed,
                          const uint16_t* inputs,
                          const int32_t* config,
                          int32_t* config_out,
                          float* accum,
                          int32_t band_slot,
                          int32_t col_tile,
                          bfloat16* out) {
  for (int32_t i = 0; i < kConfigWords; ++i) config_out[i] = config[i];
  if (config[0] != kFormatQ4_0) return;
  float* band_accum = accum + band_slot * kOutputsElems;
  if (config[1] != 0) {
    for (int i = 0; i < kOutputsElems; ++i) band_accum[i] = 0.0f;
  }

  aie::scoped_mode rounding{aie::rounding_mode::conv_even};
  spiral::quants::q4_0::unpack_mmul_64<kTileCols>(
      packed, reinterpret_cast<const bfloat16*>(inputs), band_accum);

  bfloat16* tile_out = out + col_tile * kOutputsElems;
  for (int i = 0; i < kOutputsElems; ++i) {
    tile_out[i] = bfloat16(band_accum[i]);
  }
}
