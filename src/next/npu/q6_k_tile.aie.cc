// One Q6_K output band for one reduction step.
//
// A split slot carries one 256-row x 16-column Q6_K tile for one output band.
// The band's f32 accumulator persists across waves; config word 1 clears it on
// the first K step. The band is written as bf16 on every step so the output
// ring stays balanced; only the final step's output is meaningful.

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

extern "C" void q6_k_tile(const uint8_t* packed,
                          const uint16_t* inputs,
                          const int32_t* config,
                          int32_t* config_out,
                          float* accum,
                          int32_t band_slot,
                          int32_t col_tile,
                          bfloat16* out) {
  for (int32_t i = 0; i < kConfigWords; ++i) config_out[i] = config[i];
  if (config[0] != kFormatQ6K) return;
  float* band_accum = accum + band_slot * kOutputsElems;
  if (config[1] != 0) {
    for (int i = 0; i < kOutputsElems; ++i) band_accum[i] = 0.0f;
  }

  aie::scoped_mode rounding{aie::rounding_mode::conv_even};
  spiral::quants::q6_k::unpack_mmul<kTileRows, kTileCols>(
      packed, reinterpret_cast<const bfloat16*>(inputs), band_accum);

  bfloat16* tile_out = out + col_tile * kOutputsElems;
  for (int i = 0; i < kOutputsElems; ++i) {
    tile_out[i] = bfloat16(band_accum[i]);
  }
}
