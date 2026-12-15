// One Q4_0 output band for one reduction step.
//
// A split slot carries one 64-row x 16-column Q4_0 tile for one output band.
// The band's f32 accumulator persists across waves; config word 1 clears it on
// the first K step. The compute worker materializes the final band as bf16
// through the common next_store_tile kernel.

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
                          int32_t tile_count,
                          int32_t k_tile_index,
                          int32_t clear_accum) {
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
    base += 2;
  }
  if (base < tile_count) {
    float* band_accum = accum + (accum_tile_base + base) * kOutputsElems;
    if (clear_accum != 0) spiral::next::tile::clear_outputs(band_accum);
    spiral::quants::q4_0::unpack_mmul_64<kTileCols>(
        packed + base * kPackedTileBytes, tile_inputs, band_accum);
  }
#else
  for (int32_t t = 0; t < tile_count; ++t) {
    float* band_accum = accum + (accum_tile_base + t) * kOutputsElems;
    if (clear_accum != 0) spiral::next::tile::clear_outputs(band_accum);
    spiral::quants::q4_0::unpack_mmul_64<kTileCols>(
        packed + t * kPackedTileBytes, tile_inputs, band_accum);
  }
#endif
}
