// Fused Q4_0 block: the shared assembly loop plus the tile mmul.

#include "program_block_impl.h"

#include "quants/q4_0/mmul.aie.h"

extern "C" void program_q4_block(const uint8_t* restrict block,
                                 uint8_t* restrict carry,
                                 const uint16_t* restrict inputs,
                                 float* restrict outputs,
                                 int32_t* restrict state,
                                 int32_t tile_bytes,
                                 int32_t row_limit,
                                 int32_t cols_bands) {
  program_block::run(block, carry, inputs, outputs, state, tile_bytes,
                     row_limit, cols_bands, PROGRAM_TILES_PER_GROUP,
                     PROGRAM_INPUT_ELEMS,
                     &spiral::quants::q4_0::unpack_mmul<256, 16>);
}
