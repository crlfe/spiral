// Host-side unit test for attention integration helpers (no NPU/XRT).
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>

#include "next/host/attention_config.h"
#include "next/host/cache_layout.h"
#include "next/host/rope_table.h"

int main() {
  using namespace spiral::next;

  CacheLayerGeometry swa{256, 512, 512};
  CacheLayerGeometry dense{512, 0, 4096};
  assert(cache_row_words(256) == 256);
  assert(cache_layer_bytes(swa) == 512 * 256 * 4);
  assert(cache_slot(513, swa) == 1);
  assert(cache_slot(2049, dense) == 2049);
  assert(cache_valid_keys(100, swa) == 101);
  assert(cache_valid_keys(513, swa) == 512);
  assert(cache_valid_keys(2049, dense) == 2050);
  assert(cache_partition_keys(1, 0) == 1 &&
         cache_partition_keys(1, 1) == 0);
  assert(cache_partition_keys(512, 0) == 128);
  assert(cache_partition_keys(2057, 0) == 515 &&
         cache_partition_keys(2057, 3) == 514);
  assert(cache_row_offset_words(1000, 5, swa) ==
         1000 + 128 * 256 + 1 * 256);
  assert(cache_row_offset_words(0, 2059, dense) ==
         static_cast<size_t>(3) * 1024 * 512 + static_cast<size_t>(514) * 512);

  uint16_t swa_rope[256];
  fill_rope_table_bf16(0.0f, 10000.0f, 256, nullptr, swa_rope);
  assert(bf16_bits_to_float(swa_rope[0]) == 1.0f);
  assert(bf16_bits_to_float(swa_rope[128]) == 0.0f);

  float factors[128];
  for (int j = 0; j < 128; ++j) factors[j] = j < 64 ? 1.0f : 1e30f;
  uint16_t dense_rope[256];
  fill_rope_table_bf16(123.0f, 1000000.0f, 256, factors, dense_rope);
  assert(float_to_bf16_bits(std::cos(123.0f)) == dense_rope[0]);
  assert(float_to_bf16_bits(std::sin(123.0f)) == dense_rope[128]);
  assert(bf16_bits_to_float(dense_rope[100]) == 1.0f);
  assert(std::fabs(bf16_bits_to_float(dense_rope[128 + 100])) < 1e-20f);

  uint32_t words[128] = {};
  AttentionSourceConfig cfg;
  cfg.head_dim = 512;
  cfg.max_keys = 4096;
  cfg.cache_base_words = 77;
  cfg.q_norm_gain = 0.96484375f;
  cfg.k_norm_gain = 0.064941406f;
  cfg.flags = kAttnFlagHasKvWrite | kAttnFlagDense;
  write_attention_source_config(words, cfg);
  assert(words[kSrcAttnHeadDim] == 512);
  assert(words[kSrcAttnMaxKeys] == 4096);
  assert(words[kSrcAttnScaleBits] == 0x3f800000u);
  assert(words[kSrcAttnFlags] == 3);
  assert(words[kSrcAttnCacheBase] == 77);

  std::cout << "attention helper tests passed\n";
  return 0;
}
