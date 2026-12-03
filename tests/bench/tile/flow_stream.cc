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
#ifndef FLOW_TILE_ROWS
#define FLOW_TILE_ROWS 256
#endif

// One row tile is FLOW_TILE_ROWS K rows against four tokens, the mmul's M
// dimension. The input is (FLOW_TILE_ROWS / 8) mmul row tiles x 4 tokens x 8
// and its output is two 8-column tiles x 4 tokens x 8 columns.
static_assert(FLOW_TOKENS == 4, "the stream probe runs four tokens");
static_assert(FLOW_TILE_ROWS == 64 || FLOW_TILE_ROWS == 256,
              "stream tiles are one 64-row record or four");
constexpr int32_t kRowInputs = FLOW_TOKENS * FLOW_TILE_ROWS;
constexpr int32_t kRowOutputs = 64;
static_assert(FLOW_ROW_ELEMS == kRowInputs,
              "a row tile's input is (rows / 8) x 4 x 8 elements");
static_assert(FLOW_SLICE_ELEMS == kRowOutputs,
              "a row tile's output is two 8-column tiles x 4 x 8");
static_assert(FLOW_TILE_BYTES == (FLOW_TILE_ROWS == 64 ? 576 : 2304),
              "tile bytes must match the q4_0 tile rows");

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

// One 64x16 Q4_0 record pair: two 288 B records, one per 8-column half. This
// is the single-record form of q4_0::unpack_mmul, kept local to the probe.
static inline void flow_tile_64(float * restrict slice,
                                const uint8_t * restrict packed,
                                const bfloat16 * restrict inputs) {
    using namespace spiral::quants;
    using namespace spiral::quants::q4_0;
    constexpr int kTilesPerBlock = kBlockRows / kMmulWeightsRows;
    using InputVec = aie::vector<bfloat16, kMmulInputsElems>;
    using OutputVec = aie::vector<float, kMmulOutputsElems>;

    const uint8_t *scales0 = packed;
    const uint8_t *payloads0 = packed + kPackedScalesPerRecordBytes;
    const uint8_t *scales1 = packed + kPackedRecordBytes;
    const uint8_t *payloads1 = scales1 + kPackedScalesPerRecordBytes;

    auto *output_tiles = reinterpret_cast<OutputVec *>(slice);
    const auto *input_tiles = reinterpret_cast<const InputVec *>(inputs);

    MMUL accumulator0(*output_tiles);
    MMUL accumulator1(*(output_tiles + 1));

    aie::vector<bfloat16, 32> hi32;
    aie::vector<bfloat16, 32> lo32;
    split_fp16x32_exact(scales0, scales1, hi32, lo32);

#pragma unroll
    for (int block = 0; block < kBlocksPerRecord; ++block) {
        aie::vector<bfloat16, kMmulWeightsElems> hi0;
        aie::vector<bfloat16, kMmulWeightsElems> lo0;
        aie::vector<bfloat16, kMmulWeightsElems> hi1;
        aie::vector<bfloat16, kMmulWeightsElems> lo1;
        detail::expand_scale64(hi32, block, hi0);
        detail::expand_scale64(lo32, block, lo0);
        detail::expand_scale64(hi32, kBlocksPerRecord + block, hi1);
        detail::expand_scale64(lo32, kBlocksPerRecord + block, lo1);

#pragma unroll
        for (int tile_index = 0; tile_index < kTilesPerBlock; ++tile_index) {
            const int absolute_tile =
                block * kTilesPerBlock + tile_index;
            const InputVec &inputs_tile = input_tiles[absolute_tile];
            mmul_weights_tile(
                accumulator0, inputs_tile,
                detail::dequantize_tile(payloads0, block, tile_index, hi0, lo0));
            mmul_weights_tile(
                accumulator1, inputs_tile,
                detail::dequantize_tile(payloads1, block, tile_index, hi1, lo1));
        }
    }

    *output_tiles = accumulator0.template to_vector<float>();
    *(output_tiles + 1) = accumulator1.template to_vector<float>();
}

// One complete Q4_0 weight tile against one row tile of input. The
// accumulator is the destination slice, so consecutive row bands add up in
// place; flow_zero clears it once per col band.
static inline void flow_tile(float * restrict slice,
                             const uint8_t * restrict packed,
                             const bfloat16 * restrict inputs) {
#if FLOW_TILE_ROWS == 64
    flow_tile_64(slice, packed, inputs);
#else
    spiral::quants::q4_0::unpack_mmul<256, 16>(packed, inputs, slice);
#endif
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
