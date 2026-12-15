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
constexpr int32_t kConfigWords = 32;
constexpr int kTileRows = 256;
constexpr int kTileCols = 16;
constexpr int kOutputsElems = 4 * kTileCols;
constexpr int kPackedTileBytes = spiral::quants::q6_k::kPackedTransportTileBytes;

static_assert(kTileRows == spiral::quants::q6_k::kTransportTileRows);

}  // namespace

extern "C" void q6_k_tile(const uint8_t* packed,
                          const uint16_t* inputs,
                          const int32_t* config,
                          int32_t* config_out,
                          float* accum,
                          int32_t accum_tile_base,
                          int32_t out_tile_base,
                          int32_t tile_count,
                          int32_t k_tile_index,
                          int32_t clear_accum,
                          int32_t write_output,
                          bfloat16* out) {
  (void)config_out;
  if (config[0] != kFormatQ6K) return;
#ifndef NEXT_EARLY_RETURN
#define NEXT_EARLY_RETURN 0
#endif
#if NEXT_EARLY_RETURN
  return;
#endif

  aie::scoped_mode rounding{aie::rounding_mode::conv_even};
  const bfloat16* tile_inputs =
      reinterpret_cast<const bfloat16*>(inputs) +
      k_tile_index * kTileRows * 4;
  for (int32_t t = 0; t < tile_count; ++t) {
    float* band_accum =
        accum + (accum_tile_base + t) * kOutputsElems;
    if (clear_accum != 0) {
      for (int i = 0; i < kOutputsElems; ++i) band_accum[i] = 0.0f;
    }
    spiral::quants::q6_k::unpack_mmul<kTileRows, kTileCols>(
        packed + t * kPackedTileBytes,
        tile_inputs, band_accum);
    if (write_output) {
      bfloat16* tile_out = out + (out_tile_base + t) * kOutputsElems;
      for (int i = 0; i < kOutputsElems; ++i) {
        tile_out[i] = bfloat16(band_accum[i]);
      }
    }
  }
}
