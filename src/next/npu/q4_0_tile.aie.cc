// One Q4_0 64-row record pair for the next-design compute tile.
//
// The split stream delivers one packed 64-row x 16-column Q4_0 tile. The
// broadcast stream delivers one 64-row step of four bf16 input vectors. The
// kernel checks the config header, accumulates the Q4_0 tile, and stores bf16
// outputs in the native [column tile][input vec][8] order.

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
                          bfloat16* output) {
  for (int32_t i = 0; i < kConfigWords; ++i) config_out[i] = config[i];
  if (config[0] != kFormatQ4_0) return;

  aie::scoped_mode rounding{aie::rounding_mode::conv_even};
  alignas(64) float accum[kOutputsElems] = {};
  spiral::quants::q4_0::unpack_mmul_64<kTileCols>(
      packed, reinterpret_cast<const bfloat16*>(inputs), accum);

  for (int i = 0; i < kOutputsElems; ++i) {
    output[i] = bfloat16(accum[i]);
  }
}
