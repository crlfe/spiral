#include <stdint.h>
#include <aie_api/aie.hpp>

#include "next/grouped_loop.h"

#ifndef MMUL_TILE_COLUMNS
#define MMUL_TILE_COLUMNS 16
#endif

#ifndef MMUL_TILE_EARLY_RETURN
#define MMUL_TILE_EARLY_RETURN 0
#endif

// Quads of 16-column transport tiles. The group body loads the activation row
// once and keeps one accumulator per tile; grouped_loop handles the pair and
// single tails.
extern "C" void mmul_tile_grouped(const int32_t* act,
                                  const int32_t* weights,
                                  float* accum,
                                  int32_t first_tile,
                                  int32_t live_tiles,
                                  int32_t tile_rows,
                                  int32_t tile_elems,
                                  int32_t tile_stride,
                                  int32_t row_tiles,
                                  int32_t col_tiles) {
#if MMUL_TILE_EARLY_RETURN
  (void)act;
  (void)weights;
  (void)accum;
  (void)first_tile;
  (void)live_tiles;
  (void)tile_rows;
  (void)tile_elems;
  (void)tile_stride;
  (void)row_tiles;
  (void)col_tiles;
  return;
#else
  const bfloat16* a = reinterpret_cast<const bfloat16*>(act);
  const bfloat16* w = reinterpret_cast<const bfloat16*>(weights);

  auto body = [&]<int N>(int base) {
    const int32_t first = first_tile + base;
    const int32_t row_tile = first / col_tiles;
    const int32_t col_tile = first % col_tiles;
    const bfloat16* row = a + row_tile * tile_rows;

    aie::vector<float, MMUL_TILE_COLUMNS> acc[N];
    const bfloat16* wt[N];
    float* dst[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
      wt[i] = w + (base + i) * tile_stride;
      dst[i] = accum + (col_tile + i) * MMUL_TILE_COLUMNS;
      acc[i] = aie::load_v<MMUL_TILE_COLUMNS>(dst[i]);
    }

    auto row_body = [&]<int R>(int rbase) {
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const int rr = rbase + r;
        const int offset = (rr * MMUL_TILE_COLUMNS) % tile_elems;
        const auto a = row[rr];
#pragma unroll
        for (int i = 0; i < N; ++i) {
          auto v = aie::load_v<MMUL_TILE_COLUMNS>(wt[i] + offset);
          acc[i] = aie::add(
              acc[i], aie::mul(v, a).template to_vector<float>());
        }
      }
    };
    grouped_loop<4, 4>(tile_rows, row_body);

#pragma unroll
    for (int i = 0; i < N; ++i) aie::store_v(dst[i], acc[i]);
  };

  grouped_loop<4>(live_tiles, body);
#endif
}
