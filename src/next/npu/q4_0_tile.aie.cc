// One Q4_0 output band for one reduction step.
//
// A split slot carries one 64-row x 16-column Q4_0 tile for one output band.
// The band's f32 accumulator persists across waves; config word 1 clears it on
// the first K step. The band is written as bf16 on every step so the output
// ring stays balanced; only the final step's output is meaningful.

#include <stdint.h>

#include <aie_api/aie.hpp>

#include "next/npu/tile_common.aie.h"
#include "quants/q4_0/mmul.aie.h"

namespace {

using spiral::next::tile::kOutputsElems;
using spiral::next::tile::kTileCols;

constexpr int32_t kFormatQ4_0 = 2;
constexpr int kTileRows = 64;
constexpr int kPackedTileBytes = 2 * spiral::quants::q4_0::kPackedRecordBytes;

static_assert(kTileRows == spiral::quants::q4_0::kRecordRows);

}  // namespace

extern "C" void q4_0_tile(const uint8_t* packed,
                          const uint16_t* inputs,
                          const int32_t* config,
                          float* accum,
                          int32_t accum_tile_base,
                          int32_t out_tile_base,
                          int32_t tile_count,
                          int32_t k_tile_index,
                          int32_t clear_accum,
                          int32_t write_output,
                          bfloat16* out) {
  if (config[0] != kFormatQ4_0) return;
  NEXT_TILE_EARLY_RETURN();

#ifndef NEXT_GROUP_Q4
#define NEXT_GROUP_Q4 1
#endif
  aie::scoped_mode rounding{aie::rounding_mode::conv_even};
  const bfloat16* tile_inputs =
      spiral::next::tile::inputs_at(inputs, k_tile_index, kTileRows);
#if NEXT_GROUP_Q4
  int32_t base = 0;
  while (base + 2 <= tile_count) {
    for (int32_t t = 0; t < 2; ++t) {
      float* band_accum = accum + (accum_tile_base + base + t) * kOutputsElems;
      if (clear_accum != 0) spiral::next::tile::clear_outputs(band_accum);
    }
    spiral::quants::q4_0::unpack_mmul_64_grouped<2>(
        packed + base * kPackedTileBytes, kPackedTileBytes,
        tile_inputs, accum + (accum_tile_base + base) * kOutputsElems,
        kOutputsElems);
    if (write_output) {
      for (int32_t t = 0; t < 2; ++t) {
        const float* band_accum =
            accum + (accum_tile_base + base + t) * kOutputsElems;
        bfloat16* tile_out = out + (out_tile_base + base + t) * kOutputsElems;
        spiral::next::tile::write_outputs(band_accum, tile_out);
      }
    }
    base += 2;
  }
  if (base < tile_count) {
    float* band_accum = accum + (accum_tile_base + base) * kOutputsElems;
    if (clear_accum != 0) spiral::next::tile::clear_outputs(band_accum);
    spiral::quants::q4_0::unpack_mmul_64<kTileCols>(
        packed + base * kPackedTileBytes, tile_inputs, band_accum);
    if (write_output) {
      bfloat16* tile_out = out + (out_tile_base + base) * kOutputsElems;
      spiral::next::tile::write_outputs(band_accum, tile_out);
    }
  }
#else
  for (int32_t t = 0; t < tile_count; ++t) {
    float* band_accum = accum + (accum_tile_base + t) * kOutputsElems;
    if (clear_accum != 0) spiral::next::tile::clear_outputs(band_accum);
    spiral::quants::q4_0::unpack_mmul_64<kTileCols>(
        packed + t * kPackedTileBytes, tile_inputs, band_accum);
    if (write_output) {
      bfloat16* tile_out = out + (out_tile_base + t) * kOutputsElems;
      spiral::next::tile::write_outputs(band_accum, tile_out);
    }
  }
#endif
}
