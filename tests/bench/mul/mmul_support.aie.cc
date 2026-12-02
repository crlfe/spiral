// One bf16 mmul shape, held in registers, for `mmul_support.py`.
//
// MMUL_M, MMUL_K and MMUL_N select aie::mmul<M, K, N>; MMUL_CHAINS adds a
// second independent accumulator over a second weight tile, which is the
// pattern the fused Q4_0 kernel uses for two adjacent column tiles.
//
// MMUL_STREAM > 0 streams that many weight/input tiles, one per iteration, so
// the emulated mmul's operand preparation cannot be hoisted out of the timed
// loop. MMUL_STREAM == 0 loads one tile outside the loop.

#include <aie_api/aie.hpp>

#ifndef MMUL_M
#error "MMUL_M must be defined"
#endif
#ifndef MMUL_K
#error "MMUL_K must be defined"
#endif
#ifndef MMUL_N
#error "MMUL_N must be defined"
#endif
#ifndef MMUL_CHAINS
#error "MMUL_CHAINS must be defined"
#endif
#ifndef MMUL_MANUAL
#define MMUL_MANUAL 0
#endif
#ifndef MMUL_STREAM
#define MMUL_STREAM 0
#endif
#ifndef MMUL_ITERS
#error "MMUL_ITERS must be defined"
#endif

using MM = aie::mmul<MMUL_M, MMUL_K, MMUL_N, bfloat16, bfloat16>;

extern "C" void mmul_support(const bfloat16* a, const bfloat16* b, float* c) {
  constexpr int kATile = MMUL_M * MMUL_K;
  constexpr int kBTile = MMUL_CHAINS * MMUL_K * MMUL_N;

#if MMUL_MANUAL
  static_assert(MMUL_M == 4 && MMUL_K == 8 && MMUL_N == 8,
                "manual probe is defined for 4x8x8");
  using OutVec = aie::vector<float, MMUL_M * MMUL_N>;
  aie::accum<accfloat, MMUL_M * MMUL_N> acc0(
      aie::zeros<float, MMUL_M * MMUL_N>());
#if MMUL_CHAINS > 1
  aie::accum<accfloat, MMUL_M * MMUL_N> acc1(
      aie::zeros<float, MMUL_M * MMUL_N>());
#endif

  auto step = [&](const bfloat16* at, const bfloat16* bt) {
    auto av = aie::load_v<MMUL_M * MMUL_K>(at);
    auto bv0 = aie::load_v<MMUL_K * MMUL_N>(bt);
#if MMUL_CHAINS > 1
    auto bv1 = aie::load_v<MMUL_K * MMUL_N>(bt + MMUL_K * MMUL_N);
#endif
    acc0 = mac_4x8_8x8_bf16(av, bv0, acc0, false);
#if MMUL_CHAINS > 1
    acc1 = mac_4x8_8x8_bf16(av, bv1, acc1, false);
#endif
  };

  event0();
  for (int i = 0; i < MMUL_ITERS; ++i) {
    const int slot = MMUL_STREAM ? (i % MMUL_STREAM) : 0;
    step(a + slot * kATile, b + slot * kBTile);
  }
  event1();

  aie::store_v(c, acc0.template to_vector<float>());
#if MMUL_CHAINS > 1
  aie::store_v(c + MMUL_M * MMUL_N,
               acc1.template to_vector<float>());
#endif
#else
  MM acc0;
#if MMUL_CHAINS > 1
  MM acc1;
#endif

  auto step = [&](const bfloat16* at, const bfloat16* bt) {
    auto av = aie::load_v<MMUL_M * MMUL_K>(at);
    auto bv0 = aie::load_v<MMUL_K * MMUL_N>(bt);
#if MMUL_CHAINS > 1
    auto bv1 = aie::load_v<MMUL_K * MMUL_N>(bt + MMUL_K * MMUL_N);
#endif
    acc0.mac(av, bv0);
#if MMUL_CHAINS > 1
    acc1.mac(av, bv1);
#endif
  };

  event0();
  for (int i = 0; i < MMUL_ITERS; ++i) {
    const int slot = MMUL_STREAM ? (i % MMUL_STREAM) : 0;
    step(a + slot * kATile, b + slot * kBTile);
  }
  event1();

  auto out0 = acc0.template to_vector<float>();
  aie::store_v(c, out0);
#if MMUL_CHAINS > 1
  auto out1 = acc1.template to_vector<float>();
  aie::store_v(c + MMUL_M * MMUL_N, out1);
#endif
#endif
}
