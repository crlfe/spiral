#pragma once

// Host-side layout conversion between GGML row-major bf16 tiles and the
// next runner's native broadcast/output order.
//
// Runner input for a K step is [k_tile][inputs_vec][8], where k_tile is one
// 8-row mmul tile. Runner output for one 16-column band is
// [column_tile][inputs_vec][8]. The logical GGML view is [inputs_vec][K] or
// [inputs_vec][columns].

#include <cstddef>
#include <cstdint>

namespace spiral::next {

// Pack one K step from logical [vecs][src_stride] bf16 bits into
// [k_step/8][vecs][8]. k_step must be a multiple of 8.
inline void pack_inputs(const uint16_t* src, size_t vecs, size_t src_stride,
                        size_t k_offset, size_t k_step, uint16_t* dst) {
  for (size_t tile = 0; tile < k_step / 8; ++tile) {
    for (size_t vec = 0; vec < vecs; ++vec) {
      const uint16_t* row = src + vec * src_stride + k_offset + tile * 8;
      uint16_t* out = dst + (tile * vecs + vec) * 8;
      for (size_t lane = 0; lane < 8; ++lane) out[lane] = row[lane];
    }
  }
}

// Unpack one [cols/8][vecs][8] band tile into a row-major [vecs][stride]
// destination starting at column `col_offset`. cols must be a multiple of 8.
inline void unpack_band_tile(const uint16_t* src, size_t vecs, size_t cols,
                             uint16_t* dst, size_t dst_stride,
                             size_t col_offset) {
  for (size_t col = 0; col < cols; ++col) {
    const size_t tile = col / 8;
    const size_t lane_col = col % 8;
    for (size_t vec = 0; vec < vecs; ++vec) {
      dst[vec * dst_stride + col_offset + col] =
          src[(tile * vecs + vec) * 8 + lane_col];
    }
  }
}

}  // namespace spiral::next
