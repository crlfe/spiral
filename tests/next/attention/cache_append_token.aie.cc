#include <stdint.h>
#include <aie_api/aie.hpp>

#ifndef ATTN_HEAD_DIM
#define ATTN_HEAD_DIM 256
#endif

// Device append stage: currently copies the packed [K, V] row into the cache
// drain buffer.  Norm/RoPE will replace the copy in the production kernel.
extern "C" void decode_cache_append_one(const bfloat16* in_kv,
                                        bfloat16* out_kv) {
  constexpr int kRow = 2 * ATTN_HEAD_DIM;
  constexpr int kLane = 32;
  #pragma unroll 1
  for (int i = 0; i < kRow; i += kLane) {
    aie::store_v(out_kv + i, aie::load_v<kLane>(in_kv + i));
  }
}
