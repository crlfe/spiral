// Tile-oriented single-vector bf16 matvec for `mv_tile.py`.
//
// The weight tile is MV_K rows (the reduction) x MV_COLS columns (the
// outputs). One vmac consumes two consecutive rows and one 16-column tile: a
// 32-lane load is [row r x 16, row r+1 x 16], and the coefficient is
// [x[r] x 16, x[r+1] x 16]. MV_CHAINS independent accumulators each own a
// different pair of rows per step; their partial sums are added at the end,
// then the two 16-lane halves of each merged accumulator are added to produce
// the 16 outputs of that column tile.
//
// The weight tile is stored row-pair-major then column-tile-major:
// (row_pair, column_tile) selects one 32-lane block. One coefficient vector
// serves every column tile of the same row pair.
//
// MV_INPUTS > 1 streams a ring of input vectors, one per K sweep, so the
// coefficient builds cannot be hoisted out of the timed loop. MV_LOOP selects
// the K-sweep structure: 0 = rolled chunks with the chunk's steps unrolled,
// 1 = aie::peeled_loop over the whole K sweep, 2 = aie::pipelined_loop.

#include <aie_api/aie.hpp>
#include <aie_api/utils.hpp>

#ifndef MV_K
#error "MV_K must be defined"
#endif
#ifndef MV_COLS
#define MV_COLS 16
#endif
#ifndef MV_CHAINS
#define MV_CHAINS 4
#endif
#ifndef MV_CHUNK_K
#define MV_CHUNK_K MV_K
#endif
#ifndef MV_INPUTS
#define MV_INPUTS 1
#endif
#ifndef MV_LOOP
#define MV_LOOP 0
#endif
#ifndef MV_LOAD_VEC
#define MV_LOAD_VEC 0
#endif
#ifndef MV_SCALAR
#define MV_SCALAR 0
#endif
#ifndef MV_PEEL_FRONT
#define MV_PEEL_FRONT 2
#endif
#ifndef MV_PEEL_BACK
#define MV_PEEL_BACK 1
#endif
#ifndef MV_ITERS
#error "MV_ITERS must be defined"
#endif

extern "C" void mv_tile_kernel(const bfloat16* a, const bfloat16* b,
                               float* c) {
  static_assert(MV_SCALAR == 0 || MV_SCALAR == 32,
                "MV_SCALAR selects the pair layout (0) or a 32-lane scalar");
  constexpr unsigned kColsPerTile = MV_SCALAR == 0 ? 16 : 32;
  constexpr unsigned kLanes = 32;
  constexpr unsigned kRowsPerVmac = MV_SCALAR == 0 ? 2 : 1;
  constexpr unsigned kRowsPerStep = kRowsPerVmac * MV_CHAINS;
  static_assert(MV_COLS % kColsPerTile == 0,
                "MV_COLS must cover whole vmac column tiles");
  static_assert(MV_K % kRowsPerStep == 0,
                "MV_K must cover whole chain steps");
  static_assert(MV_CHAINS == 1 || MV_CHAINS == 2 || MV_CHAINS == 4,
                "use one, two or four chains");
  static_assert(MV_K % MV_CHUNK_K == 0 && MV_CHUNK_K % kRowsPerStep == 0,
                "the K sweep must use whole chain chunks");
  static_assert(MV_INPUTS >= MV_ITERS ||
                    (MV_INPUTS & (MV_INPUTS - 1)) == 0,
                "MV_INPUTS must be a power of two unless it covers all sweeps");
  constexpr unsigned kColTiles = MV_COLS / kColsPerTile;
  constexpr unsigned kChunks = MV_K / MV_CHUNK_K;
  constexpr unsigned kChunkSteps = MV_CHUNK_K / kRowsPerStep;
  constexpr unsigned kTotalSteps = MV_K / kRowsPerStep;

  static_assert(MV_LOAD_VEC == 0 || (MV_SCALAR == 0 && kRowsPerStep == 8),
                "vector input load is defined for the pair layout, four chains");

  aie::accum<accfloat, kLanes> acc[MV_CHAINS][kColTiles];
#pragma unroll
  for (unsigned c = 0; c < MV_CHAINS; ++c)
#pragma unroll
    for (unsigned ct = 0; ct < kColTiles; ++ct)
      acc[c][ct] = aie::zeros<accfloat, kLanes>();

  auto step_impl = [&]<bool Scalar>(unsigned s, const bfloat16* bt) {
#if MV_LOAD_VEC
    const auto xv = aie::load_v<8>(bt + s * kRowsPerStep);
#endif
#pragma unroll
    for (unsigned c = 0; c < MV_CHAINS; ++c) {
      const unsigned r = s * kRowsPerStep + c * kRowsPerVmac;
      if constexpr (Scalar) {
#pragma unroll
        for (unsigned ct = 0; ct < kColTiles; ++ct) {
          auto w = aie::load_v<kLanes>(a + r * MV_COLS + ct * kLanes);
          acc[c][ct] = aie::mac(acc[c][ct], w, bt[r]);
        }
      } else {
        constexpr unsigned kPairCols = 16;
        auto coeff = aie::concat(
#if MV_LOAD_VEC
            aie::broadcast<bfloat16, kPairCols>(xv[c * kRowsPerVmac]),
            aie::broadcast<bfloat16, kPairCols>(xv[c * kRowsPerVmac + 1]));
#else
            aie::broadcast<bfloat16, kPairCols>(bt[r]),
            aie::broadcast<bfloat16, kPairCols>(bt[r + 1]));
#endif
#pragma unroll
        for (unsigned ct = 0; ct < kColTiles; ++ct) {
          auto w = aie::load_v<kLanes>(a + (r / 2 * kColTiles + ct) * kLanes);
          acc[c][ct] = aie::mac(acc[c][ct], w, coeff);
        }
      }
    }
  };

  auto step = [&](unsigned s, const bfloat16* bt) {
    step_impl.template operator()<MV_SCALAR != 0>(s, bt);
  };

  event0();
  if constexpr (MV_LOOP == 0) {
    // One rolled loop covers every chunk of every sweep, so the tile never
    // nests a rolled chunk loop inside the timed loop. The chunk's K sweep
    // is unrolled so its coefficient vectors stay in registers for the chunk.
    for (unsigned it = 0; it < MV_ITERS * kChunks; ++it) {
      const unsigned sweep = it / kChunks;
#if MV_INPUTS >= MV_ITERS
      const bfloat16* bt = b + sweep * MV_K;
#else
      const bfloat16* bt = b + (sweep & (MV_INPUTS - 1)) * MV_K;
#endif
      const unsigned chunk = it % kChunks;
#pragma unroll
      for (unsigned s = 0; s < kChunkSteps; ++s)
        step(chunk * kChunkSteps + s, bt);
    }
  } else if constexpr (MV_LOOP == 1) {
    for (int t = 0; t < MV_ITERS; ++t) {
#if MV_INPUTS >= MV_ITERS
      const bfloat16* bt = b + t * MV_K;
#else
      const bfloat16* bt = b + (t & (MV_INPUTS - 1)) * MV_K;
#endif
      aie::peeled_loop<
          kTotalSteps,
          aie::loop_options{MV_PEEL_FRONT, MV_PEEL_BACK, 0}>(
          kTotalSteps,
          [&](auto idx) __aie_inline { step(static_cast<unsigned>(idx), bt); });
    }
  } else {
    for (int t = 0; t < MV_ITERS; ++t) {
#if MV_INPUTS >= MV_ITERS
      const bfloat16* bt = b + t * MV_K;
#else
      const bfloat16* bt = b + (t & (MV_INPUTS - 1)) * MV_K;
#endif
      aie::pipelined_loop<
          kTotalSteps,
          aie::loop_options{MV_PEEL_FRONT, MV_PEEL_BACK, 0}>(
          kTotalSteps,
          [&](auto idx) __aie_inline { step(static_cast<unsigned>(idx), bt); });
    }
  }
  event1();

  auto store_tile = [&]<bool Scalar>(unsigned ct) {
    auto sum = acc[0][ct];
#pragma unroll
    for (unsigned c = 1; c < MV_CHAINS; ++c)
      sum = aie::add(sum, acc[c][ct]);

    if constexpr (Scalar) {
      aie::store_v(c + ct * kColsPerTile, sum.template to_vector<float>());
    } else {
      constexpr unsigned kPairCols = 16;
      auto v = sum.template to_vector<float>();
      // A 16-lane float add does not legalize, so merge the two 16-lane halves
      // in a 32-lane add against a 16-lane shuffle and store the low half.
      auto merged = aie::add(v, aie::shuffle_down(v, kPairCols));
      aie::store_v(c + ct * kPairCols,
                   merged.template extract<kPairCols>(0));
    }
  };

#pragma unroll
  for (unsigned ct = 0; ct < kColTiles; ++ct)
    store_tile.template operator()<MV_SCALAR != 0>(ct);

}
