#pragma once

// Persistent KV-cache geometry shared by the planner, backend, and Runner.
//
// One key row is row-interleaved BF16: [K head_dim | V head_dim]. In int32
// words that is exactly head_dim words. Layers with a non-zero sliding window
// use a fixed ring of `window` rows; dense layers grow linearly to capacity.
// Rows are grouped contiguously by attention chain partition p = slot % 4 so
// one streaming BD can feed each cascade column.

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace spiral::next {

struct CacheLayerGeometry {
  int32_t head_dim = 0;
  int32_t window = 0;      // 0 for dense/full attention
  int32_t max_keys = 0;    // ring size for SWA, capacity for dense
};

inline int32_t cache_row_words(int32_t head_dim) {
  return head_dim;  // 2 * head_dim bf16 values
}

inline size_t cache_layer_words(const CacheLayerGeometry& g) {
  return static_cast<size_t>(g.max_keys) *
         static_cast<size_t>(cache_row_words(g.head_dim));
}

inline size_t cache_layer_bytes(const CacheLayerGeometry& g) {
  return cache_layer_words(g) * sizeof(int32_t);
}

inline int32_t cache_slot(int32_t position, const CacheLayerGeometry& g) {
  if (position < 0) return 0;
  if (g.window > 0 && g.max_keys > 0) return position % g.max_keys;
  return position;
}

inline int32_t cache_valid_keys(int32_t position,
                                const CacheLayerGeometry& g) {
  if (position < 0) return 0;
  const int64_t count = static_cast<int64_t>(position) + 1;
  if (g.window > 0) {
    return static_cast<int32_t>(
        std::min<int64_t>(count, g.window));
  }
  return static_cast<int32_t>(
      std::min<int64_t>(count, g.max_keys));
}

// Number of valid rows in logical partition p (slot % partitions == p).
inline int32_t cache_partition_keys(int32_t valid_keys, int32_t partition,
                                    int32_t partitions = 4) {
  if (partition < 0 || partition >= partitions || valid_keys <= 0) return 0;
  return (valid_keys + partitions - 1 - partition) / partitions;
}

// Word offset of partition p's first row inside its layer cache.
inline size_t cache_partition_base_words(size_t layer_base_words,
                                         int32_t partition,
                                         const CacheLayerGeometry& g,
                                         int32_t partitions = 4) {
  const size_t rows_per_partition =
      (static_cast<size_t>(g.max_keys) + partitions - 1) / partitions;
  return layer_base_words +
         static_cast<size_t>(partition) * rows_per_partition *
             static_cast<size_t>(cache_row_words(g.head_dim));
}

// Row index within the contiguous partition for physical cache slot.
inline int32_t cache_partition_row(int32_t slot, int32_t partition,
                                   int32_t partitions = 4) {
  if (partition < 0 || partition >= partitions || slot < 0) return 0;
  return slot / partitions;
}

// Word offset of one key row in the persistent cache BO.
inline size_t cache_row_offset_words(size_t layer_base_words, int32_t slot,
                                     const CacheLayerGeometry& g,
                                     int32_t partitions = 4) {
  const int32_t partition = slot % partitions;
  const int32_t row = cache_partition_row(slot, partition, partitions);
  return cache_partition_base_words(layer_base_words, partition, g,
                                    partitions) +
         static_cast<size_t>(row) * cache_row_words(g.head_dim);
}

}  // namespace spiral::next
