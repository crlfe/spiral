#include <aie_api/aie.hpp>

#include "quants/q4_0/mmul.aie.h"

#ifndef FLOW_TILE_BYTES
#define FLOW_TILE_BYTES 2304
#endif
#ifndef FLOW_BLOCK_BYTES
#define FLOW_BLOCK_BYTES 2048
#endif
#ifndef FLOW_SLICE_ELEMS
#define FLOW_SLICE_ELEMS 64
#endif
#ifndef FLOW_COL_TILES
#define FLOW_COL_TILES 32
#endif
#ifndef FLOW_TOKENS
#define FLOW_TOKENS 4
#endif
#ifndef FLOW_ROW_ELEMS
#define FLOW_ROW_ELEMS 1024
#endif

// One row tile is 256 K rows against four tokens, the mmul's M dimension. The
// input for a row tile is 32 mmul row tiles x 4 tokens x 8 and its output is
// two 8-column tiles x 4 tokens x 8 columns.
static_assert(FLOW_TOKENS == 4, "the stream probe runs four tokens");
constexpr int32_t kRowInputs = 1024;
constexpr int32_t kRowOutputs = 64;
static_assert(FLOW_ROW_ELEMS == kRowInputs,
              "a row tile's input is 32 x 4 x 8 elements");
static_assert(FLOW_SLICE_ELEMS == kRowOutputs,
              "a row tile's output is two 8-column tiles x 4 x 8");

// Copy a byte range from a 64-byte-aligned block into the carry buffer.
static inline void flow_copy(uint8_t * restrict dst,
                             const uint8_t * restrict src, int32_t n) {
    int32_t i = 0;
    for (; i + 64 <= n; i += 64) {
        aie::store_v(
            reinterpret_cast<uint32_t *>(dst + i),
            aie::load_v<16>(reinterpret_cast<const uint32_t *>(src + i)));
    }
    for (; i < n; ++i) {
        dst[i] = src[i];
    }
}

// One complete 256x16 Q4_0 transport tile against one row tile of input. The
// accumulator is the destination slice, so consecutive row bands add up in
// place; flow_zero clears it once per col band.
static inline void flow_tile(float * restrict slice,
                             const uint8_t * restrict packed,
                             const bfloat16 * restrict inputs) {
    spiral::quants::q4_0::unpack_mmul<256, 16>(packed, inputs, slice);
}

// Drain one L1 stream block. Tiles fully inside the block are taken in place;
// a tile that straddles the boundary is assembled in the carry buffer. The
// state carries the carry length and the col-tile index across blocks, and is
// reset on the first block of each row band. A call also names the row tile
// inside the acquired input object, so one acquire can cover several rows.
extern "C" void flow_stream(
    const uint8_t * restrict block,
    uint8_t * restrict carry,
    int32_t * restrict state,
    const bfloat16 * restrict inputs,
    float * restrict accum,
    int32_t block_index,
    int32_t row_tile,
    int32_t n_tiles
) {
    aie::scoped_mode rounding{aie::rounding_mode::conv_even};
    const bfloat16 * restrict row_inputs =
        inputs + row_tile * FLOW_ROW_ELEMS;
    int32_t pos = 0;
    int32_t carry_len = state[0];
    int32_t tile = state[1];
    if (block_index == 0) {
        carry_len = 0;
        tile = 0;
    }

    while (tile < n_tiles) {
        if (carry_len == 0 && pos + FLOW_TILE_BYTES <= FLOW_BLOCK_BYTES) {
            flow_tile(
                accum + tile * FLOW_SLICE_ELEMS, block + pos, row_inputs);
            pos += FLOW_TILE_BYTES;
            ++tile;
        } else {
            const int32_t need = FLOW_TILE_BYTES - carry_len;
            const int32_t avail = FLOW_BLOCK_BYTES - pos;
            const int32_t n = need < avail ? need : avail;
            flow_copy(carry + carry_len, block + pos, n);
            pos += n;
            carry_len += n;
            if (carry_len == FLOW_TILE_BYTES) {
                flow_tile(
                    accum + tile * FLOW_SLICE_ELEMS, carry, row_inputs);
                carry_len = 0;
                ++tile;
            }
        }
        if (pos == FLOW_BLOCK_BYTES) {
            break;
        }
    }

    state[0] = carry_len;
    state[1] = tile;
}
