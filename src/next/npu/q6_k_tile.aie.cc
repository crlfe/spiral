// One Q6_K transport tile for the next-design compute tile.
//
// The split stream delivers one packed 256-row x 16-column Q6_K transport
// tile. The broadcast stream delivers one 256-row step of four bf16 input
// vectors. The kernel checks the config header, accumulates the Q6_K tile,
// and stores bf16 outputs in the native [column tile][input vec][8] order.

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
static_assert(kTileCols == spiral::quants::q6_k::kTransportTileCols);

}  // namespace

extern "C" void q6_k_tile(const uint8_t* packed,
                          const uint16_t* inputs,
                          const int32_t* config,
                          int32_t* config_out,
                          bfloat16* output) {
  for (int32_t i = 0; i < kConfigWords; ++i) config_out[i] = config[i];
  if (config[0] != kFormatQ6K) return;

  aie::scoped_mode rounding{aie::rounding_mode::conv_even};
  alignas(64) float accum[kOutputsElems] = {};
  spiral::quants::q6_k::unpack_mmul<kTileRows, kTileCols>(
      packed, reinterpret_cast<const bfloat16*>(inputs), accum);

  for (int i = 0; i < kOutputsElems; ++i) {
    output[i] = bfloat16(accum[i]);
  }
}
