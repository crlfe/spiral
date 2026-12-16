// One Q6_K output band for one reduction step.
//
// A split slot carries one 256-row x 16-column Q6_K tile for one output band.
// The band's f32 accumulator persists across waves; config word 1 clears it on
// the first K step. The compute worker materializes the final band as bf16
// through the common next_store_tile kernel.

#include <stdint.h>

#include <aie_api/aie.hpp>

#include "next/npu/tile_common.aie.h"
#include "next/npu/q6_k_mv.aie.h"

namespace {

using spiral::next::tile::kOutputsElems;
using spiral::next::tile::kTileCols;

constexpr int32_t kFormatQ6K = 14;
constexpr int kTileRows = 256;
constexpr int kPackedTileBytes = spiral::quants::q6_k::kPackedTransportTileBytes;

static_assert(kTileRows == spiral::quants::q6_k::kTransportTileRows);

}  // namespace

extern "C" void q6_k_tile(const uint8_t* packed,
                          const uint16_t* inputs,
                          const int32_t* config,
                          float* accum,
                          int32_t accum_tile_base,
                          int32_t tile_count,
                          int32_t k_tile_index,
                          int32_t clear_accum) {
  if (config[0] != kFormatQ6K) return;
  NEXT_TILE_EARLY_RETURN();

  aie::scoped_mode rounding{aie::rounding_mode::conv_even};
  const bfloat16* tile_inputs =
      spiral::next::tile::inputs_at(inputs, k_tile_index, kTileRows);
  float* dst = accum + accum_tile_base * kOutputsElems;
  if (clear_accum != 0) {
    for (int32_t t = 0; t < tile_count; ++t) {
      spiral::next::tile::clear_outputs(dst + t * kOutputsElems);
    }
  }
  for (int32_t t = 0; t < tile_count; ++t) {
    spiral::next::q6_k_mv::unpack_mv<kTileRows, kTileCols>(
        packed + t * kPackedTileBytes,
        tile_inputs, dst + t * kOutputsElems);
  }
}
