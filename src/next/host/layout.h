#pragma once

// Host-side layout conversion between GGML row-major bf16 tiles and the
// next runner's native order. The next design carries one activation vector,
// so both directions are contiguous copies.

#include <cstddef>
#include <cstdint>

namespace spiral::next {

// Copy one activation slice of k_step bf16 values from src at k_offset.
inline void pack_input(const uint16_t* src, size_t src_stride,
                       size_t k_offset, size_t k_step, uint16_t* dst) {
  (void)src_stride;
  for (size_t i = 0; i < k_step; ++i) dst[i] = src[k_offset + i];
}

// Copy one 16-column output tile into a row-major destination.
inline void unpack_band_tile(const uint16_t* src, size_t cols,
                             uint16_t* dst, size_t dst_stride,
                             size_t col_offset) {
  (void)dst_stride;
  for (size_t col = 0; col < cols; ++col) {
    dst[col_offset + col] = src[col];
  }
}

}  // namespace spiral::next
