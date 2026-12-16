#pragma once

// Next-design Q4_0 packed layout: one 64-row x 16-column tile per split object.
//
// The byte size matches the legacy pair of 64x8 records (576 bytes), but the
// tile is stored N-major so the compute kernel can decode one output-column row
// at a time:
//
//   64 bytes   2 blocks x 16 columns of canonical fp16 scales
//   512 bytes  64 rows x 16 signed int4 weights (8 bytes per row)
//
// This header stays host-only so the runner and tests can repack canonical
// GGUF Q4_0 bytes without AIE headers.

#include <stdint.h>
#include <string.h>

namespace spiral::next::q4_0_nmajor {

constexpr int kTileRows = 64;
constexpr int kTileCols = 16;
constexpr int kBlocks = 2;
constexpr int kBlockRows = 32;
constexpr int kBlockScaleBytes = kTileCols * 2;
constexpr int kScaleBytes = kBlocks * kBlockScaleBytes;
constexpr int kRowBytes = kTileCols / 2;
constexpr int kPayloadBytes = kTileRows * kRowBytes;
constexpr int kPackedTileBytes = kScaleBytes + kPayloadBytes;
constexpr int kSourceBlockBytes = 18;
constexpr int kSourceBlockPayloadBytes = 16;

static_assert(kPackedTileBytes == 576, "Q4_0 next tile size changed");
static_assert(kScaleBytes == 64, "Q4_0 next scale region changed");
static_assert(kPayloadBytes == 512, "Q4_0 next payload region changed");

inline uint16_t load_u16(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) |
         (static_cast<uint16_t>(p[1]) << 8);
}

inline void store_u16(uint8_t* p, uint16_t value) {
  p[0] = static_cast<uint8_t>(value);
  p[1] = static_cast<uint8_t>(value >> 8);
}

constexpr int64_t tile_count(int64_t weights_rows, int64_t weights_cols) {
  if (weights_rows <= 0 || weights_cols <= 0) return 0;
  if (weights_rows % kTileRows != 0 || weights_cols % kTileCols != 0) {
    return 0;
  }
  return (weights_rows / kTileRows) * (weights_cols / kTileCols);
}

constexpr int64_t packed_bytes(int64_t weights_rows, int64_t weights_cols) {
  return tile_count(weights_rows, weights_cols) * kPackedTileBytes;
}

// Repack canonical column-major Q4_0 bytes into row-tile-major, then
// column-tile-major 64x16 N-major tiles.
inline int64_t repack_weights(const uint8_t* src,
                              int64_t src_col_stride_bytes,
                              uint8_t* dst,
                              int64_t dst_capacity,
                              int64_t weights_rows,
                              int64_t weights_cols) {
  const int64_t tiles = tile_count(weights_rows, weights_cols);
  const int64_t bytes = tiles * kPackedTileBytes;
  if (tiles == 0 || bytes > dst_capacity || src == nullptr || dst == nullptr) {
    return 0;
  }
  if (src_col_stride_bytes <
      (weights_rows / kBlockRows) * kSourceBlockBytes) {
    return 0;
  }

  const int64_t row_tiles = weights_rows / kTileRows;
  const int64_t col_tiles = weights_cols / kTileCols;
  memset(dst, 0, static_cast<size_t>(bytes));

  for (int64_t row_tile = 0; row_tile < row_tiles; ++row_tile) {
    for (int64_t col_tile = 0; col_tile < col_tiles; ++col_tile) {
      uint8_t* tile =
          dst + (row_tile * col_tiles + col_tile) * kPackedTileBytes;
      for (int block = 0; block < kBlocks; ++block) {
        const int64_t source_block =
            row_tile * kBlocks + block;
        for (int c = 0; c < kTileCols; ++c) {
          const int64_t source_col = col_tile * kTileCols + c;
          const uint8_t* block_src =
              src + source_col * src_col_stride_bytes +
              source_block * kSourceBlockBytes;
          store_u16(tile + block * kBlockScaleBytes + c * 2,
                    load_u16(block_src));
          const uint8_t* payload = block_src + 2;
          uint8_t* row_base =
              tile + kScaleBytes + block * kBlockRows * kRowBytes;
          for (int br = 0; br < kBlockRows; ++br) {
            const uint8_t quant =
                br < 16 ? static_cast<uint8_t>(payload[br] & 0x0F)
                        : static_cast<uint8_t>(payload[br - 16] >> 4);
            const uint8_t signed_quant =
                static_cast<uint8_t>((quant - 8) & 0x0F);
            uint8_t* out = row_base + br * kRowBytes + c / 2;
            if ((c & 1) == 0) {
              *out = static_cast<uint8_t>((*out & 0xF0) | signed_quant);
            } else {
              *out = static_cast<uint8_t>((*out & 0x0F) |
                                          (signed_quant << 4));
            }
          }
        }
      }
    }
  }
  return bytes;
}

}  // namespace spiral::next::q4_0_nmajor
