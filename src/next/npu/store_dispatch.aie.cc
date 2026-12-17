// Unified compute-tile output epilogue dispatch.
//
// The worker supplies only the per-chunk base and tile count; the epilogue
// mode (normal, GEGLU, or softcap) and all immutable geometry/scale fields
// come from the per-compute config object.

#include <stdint.h>

#include <aie_api/aie.hpp>

#include "next/npu/tile_common.aie.h"

#define NEXT_STORE_FN static inline __attribute__((always_inline))
#include "next/npu/store_tile.aie.cc"
#include "next/npu/store_geglu_tile.aie.cc"
#include "next/npu/store_softcap_tile.aie.cc"
#undef NEXT_STORE_FN

extern "C" void next_store_dispatch(const float* accum,
                                    const int32_t* config,
                                    int32_t accum_tile_base,
                                    int32_t tile_count,
                                    bfloat16* out) {
  const int32_t epilogue =
      config[spiral::next::tile::kCfgEpilogue];
  if (epilogue == 2) {
    next_store_geglu_tile(accum, config, accum_tile_base, tile_count, out);
  } else if (epilogue == 3) {
    next_store_softcap_tile(accum, config, accum_tile_base, tile_count, out);
  } else {
    next_store_tile(accum, config, accum_tile_base, tile_count, out);
  }
}
