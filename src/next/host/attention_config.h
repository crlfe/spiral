#pragma once

// Shared C++ view of the attention source-config words consumed by
// src/next/build.py::next_config_copy (SRC_ATTN_* -> CFG_ATTN_*).

#include <cstdint>
#include <cstring>

namespace spiral::next {

inline constexpr int kSrcAttnHeadDim = 96;
inline constexpr int kSrcAttnWindow = 97;
inline constexpr int kSrcAttnMaxKeys = 98;
inline constexpr int kSrcAttnCacheBase = 99;
inline constexpr int kSrcAttnScaleBits = 100;
inline constexpr int kSrcAttnQNormGainBits = 101;
inline constexpr int kSrcAttnKNormGainBits = 102;
inline constexpr int kSrcAttnEpsBits = 103;
inline constexpr int kSrcAttnFlags = 104;
inline constexpr int kSrcAttnRowsPerObj = 105;
inline constexpr int kSrcAttnInvDimBits = 106;
inline constexpr int kSrcWaveKind = 107;
inline constexpr int kSrcAttnKeys = 108;
inline constexpr int kSrcAttnObjects = 109;
inline constexpr int kSrcAttnTailRows = 110;

inline constexpr uint32_t kAttnFlagHasKvWrite = 1u << 0;
inline constexpr uint32_t kAttnFlagDense = 1u << 1;
inline constexpr uint32_t kAttnFlagVectorGain = 1u << 2;

struct AttentionSourceConfig {
  int32_t head_dim = 0;
  int32_t window = 0;
  int32_t max_keys = 0;
  int32_t cache_base_words = 0;
  float scale = 1.0f;
  float q_norm_gain = 1.0f;
  float k_norm_gain = 1.0f;
  float eps = 1e-6f;
  uint32_t flags = 0;
  int32_t rows_per_object = 1;
};

inline int32_t float_bits_i32(float value) {
  int32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

// Writes words 96..105 of one group's source config block.
inline void write_attention_source_config(uint32_t* words,
                                          const AttentionSourceConfig& cfg) {
  words[kSrcAttnHeadDim] = static_cast<uint32_t>(cfg.head_dim);
  words[kSrcAttnWindow] = static_cast<uint32_t>(cfg.window);
  words[kSrcAttnMaxKeys] = static_cast<uint32_t>(cfg.max_keys);
  words[kSrcAttnCacheBase] = static_cast<uint32_t>(cfg.cache_base_words);
  words[kSrcAttnScaleBits] = static_cast<uint32_t>(float_bits_i32(cfg.scale));
  words[kSrcAttnQNormGainBits] =
      static_cast<uint32_t>(float_bits_i32(cfg.q_norm_gain));
  words[kSrcAttnKNormGainBits] =
      static_cast<uint32_t>(float_bits_i32(cfg.k_norm_gain));
  words[kSrcAttnEpsBits] = static_cast<uint32_t>(float_bits_i32(cfg.eps));
  words[kSrcAttnFlags] = cfg.flags;
  words[kSrcAttnRowsPerObj] = static_cast<uint32_t>(cfg.rows_per_object);
}

}  // namespace spiral::next
