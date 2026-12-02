// Dedicated single-vector bf16 matrix-vector multiply for `mv.py`.
//
// `a` is an MV_ROWS x MV_K row-major weight tile, `b` is the MV_K input vector,
// and `c` receives the output in the first MV_ROWS lanes of a 32-lane block.
// Rows past MV_ROWS and columns past MV_K are zero. The tile is held
// column-major in registers, so `aie::accumulate` folds the K reduction into
// one vector accumulator with no horizontal sum.

#include <aie_api/aie.hpp>

#ifndef MV_ROWS
#error "MV_ROWS must be defined"
#endif
#ifndef MV_K
#error "MV_K must be defined"
#endif
#ifndef MV_ITERS
#error "MV_ITERS must be defined"
#endif

extern "C" void mv_kernel(const bfloat16* a, const bfloat16* b, float* c) {
  constexpr unsigned kRows = 8;
  constexpr unsigned kLanes = 32;
  static_assert(MV_ROWS <= kRows, "mv probe covers one 8-row block");
  static_assert(MV_K == 4 || MV_K == 8, "mv probe covers K=4 or K=8");

  aie::vector<bfloat16, kLanes> cols[MV_K];
  for (unsigned j = 0; j < MV_K; ++j) {
    bfloat16 tmp[kLanes];
    for (unsigned r = 0; r < kLanes; ++r)
      tmp[r] = r < MV_ROWS ? a[r * MV_K + j] : bfloat16(0.0f);
    cols[j] = aie::load_v<kLanes>(tmp);
  }
  bfloat16 x_tmp[kRows];
  for (unsigned j = 0; j < kRows; ++j)
    x_tmp[j] = j < MV_K ? b[j] : bfloat16(0.0f);
  const auto xv = aie::load_v<kRows>(x_tmp);

  aie::accum<accfloat, kLanes> acc = aie::zeros<accfloat, kLanes>();

  event0();
  for (int i = 0; i < MV_ITERS; ++i) {
    if constexpr (MV_K == 8) {
      acc = aie::accumulate<kLanes>(acc, xv, 0, cols[0], cols[1], cols[2],
                                    cols[3], cols[4], cols[5], cols[6],
                                    cols[7]);
    } else {
      acc = aie::accumulate<kLanes>(acc, xv, 0, cols[0], cols[1], cols[2],
                                    cols[3]);
    }
  }
  event1();

  aie::store_v(c, acc.template to_vector<float>());
}
