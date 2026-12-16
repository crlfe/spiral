// Device shim for `q4_0_tile.py`.
//
// Includes the real next-design tile kernel in this translation unit and wraps
// repeated invocations in event0()/event1() pairs so the trace measures only
// the kernel calls over pre-loaded L1 buffers.

#include <stdint.h>

#include <aie_api/aie.hpp>

#include "next/npu/q4_0_tile.aie.cc"

extern "C" void q4_0_tile_bench(const uint8_t* packed,
                                const uint16_t* inputs,
                                const int32_t* config,
                                float* accum) {
  const int32_t accum_tile_base = config[4];
  const int32_t tile_count = config[1];
  const int32_t k_tile_index = config[2];
  const int32_t clear_accum = config[3];
  const int32_t iterations = config[5];
  for (int32_t i = 0; i < iterations; ++i) {
    event0();
    q4_0_tile(packed, inputs, config, accum, accum_tile_base, tile_count,
              k_tile_index, clear_accum);
    event1();
  }
}
