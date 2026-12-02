// Standalone Q4_0 dequantization + mmul probes for `mmul_q4_0.py`.
//
// This file deliberately does not include anything from `src/`.  The packed
// layout matches the canonical Q4_0 64-row x 8-column record so that the
// numbers are comparable with the production kernel, but the packing itself
// lives in the Python driver.
//
// Every probe consumes the same 256x16 transport tile and writes the same
// [row_group][column_tile][4][8] f32 output, except DEQUANT_ONLY.  The
// row_group is four activation rows (the production M=4 chunk); four groups
// are processed per invocation so reusing dequantized weights is visible.

#include <stdint.h>

#ifndef SCALAR_LOOP
#define SCALAR_LOOP 0
#endif
#ifndef SCALAR_PEEL_FRONT
#define SCALAR_PEEL_FRONT 2
#endif
#ifndef SCALAR_PEEL_BACK
#define SCALAR_PEEL_BACK 1
#endif
#ifndef SCALAR_PREAMBLE
#define SCALAR_PREAMBLE 0
#endif

#include <aie_api/aie.hpp>
#if SCALAR_LOOP
#include <aie_api/utils.hpp>
#endif

#ifndef MMUL_Q4_0_VARIANT
#error "MMUL_Q4_0_VARIANT must name a probe"
#endif

namespace bench {

#ifndef BENCH_ROWS
#define BENCH_ROWS 256
#endif
#ifndef BENCH_COLS
#define BENCH_COLS 16
#endif
#ifndef BENCH_RECORD_ROWS
#define BENCH_RECORD_ROWS 64
#endif
#ifndef STAGE_INPUTS
#define STAGE_INPUTS 1
#endif

constexpr int kRows = BENCH_ROWS;
constexpr int kCols = BENCH_COLS;
constexpr int kTileCols = 8;
constexpr int kColsTiles = kCols / kTileCols;
constexpr int kColsPairs = kCols / 16;
constexpr int kRowGroups = 4;
constexpr int kGroupRows = 4;
constexpr int kRecordRows = BENCH_RECORD_ROWS;
constexpr int kRowsRecords = kRows / kRecordRows;
constexpr int kRowsRecordsPerTile =
    kRowsRecords < (256 / kRecordRows) ? kRowsRecords : (256 / kRecordRows);
constexpr int kBlockRows = 32;
constexpr int kBlocksPerRecord = kRecordRows / kBlockRows;
constexpr int kMmulRows = 8;
constexpr int kMmulCols = 8;
constexpr int kTilesPerBlock = kBlockRows / kMmulRows;
constexpr int kInputVecElems = kGroupRows * kMmulRows;
constexpr int kOutputVecElems = kGroupRows * kMmulCols;
constexpr int kPayloadBytes = 16;
constexpr int kPayloadsPerBlock = 8;
constexpr int kTilePayloadBytes = 2 * kPayloadBytes;
constexpr int kBlockPayloadRegionBytes = kPayloadsPerBlock * kPayloadBytes;
constexpr int kScaleBytesPerBlock = kTileCols * 2;
constexpr int kPackedScalesPerRecordBytes = 32;
constexpr int kPackedPayloadsPerRecordBytes =
    kBlocksPerRecord * kBlockPayloadRegionBytes;
constexpr int kPackedRecordBytes =
    kPackedScalesPerRecordBytes + kPackedPayloadsPerRecordBytes;
constexpr int kRecordsPerTransportTile = 16 / kTileCols;
constexpr int kPackedTransportTileBytes =
    kRowsRecordsPerTile * kRecordsPerTransportTile * kPackedRecordBytes;

using InputVec = aie::vector<bfloat16, kInputVecElems>;
using WeightVec = aie::vector<bfloat16, kMmulRows * kMmulCols>;
using OutputVec = aie::vector<float, kOutputVecElems>;
using MMUL4 = aie::mmul<4, 8, 8, bfloat16, bfloat16>;
using MMUL8 = aie::mmul<8, 8, 8, bfloat16, bfloat16>;

static_assert(kRecordRows == 32 || kRecordRows == 64,
              "record depth must cover one or two Q4_0 blocks");
static_assert(kCols % 16 == 0, "column tile must contain whole pairs");
static_assert(kRows % kRecordRows == 0, "rows must contain whole records");
static_assert(kPackedTransportTileBytes % 64 == 0,
              "transport tile must stay 64-byte aligned");

inline const uint8_t* record_ptr(const uint8_t* tile,
                                 int local_col,
                                 int local_row) {
  return tile +
         (local_col * kRowsRecordsPerTile + local_row) * kPackedRecordBytes;
}

inline const uint8_t* record_payloads(const uint8_t* tile,
                                      int local_col,
                                      int local_row) {
  return record_ptr(tile, local_col, local_row) + kPackedScalesPerRecordBytes;
}

inline const uint8_t* record_scales(const uint8_t* tile,
                                    int local_col,
                                    int local_row) {
  return record_ptr(tile, local_col, local_row);
}

// Exact canonical fp16 -> two bf16 terms.  Copied into this standalone probe
// so the experiment does not depend on `src/quants`.
template <unsigned Elems>
static inline __attribute__((always_inline)) void split_fp16_exact(
    const aie::vector<uint8_t, 2 * Elems>& bytes,
    aie::vector<bfloat16, Elems>& hi,
    aie::vector<bfloat16, Elems>& lo) {
  const auto low8 = aie::filter_even(bytes);
  const auto high8 = aie::filter_odd(bytes);
  const auto low_bits =
      aie::to_float<bfloat16>(low8).template cast_to<uint16_t>();
  const auto high = aie::unpack(high8);

  const auto zero = aie::zeros<uint16_t, Elems>();
  const auto one = aie::broadcast<uint16_t, Elems>(1);
  const auto sign_mask = aie::broadcast<uint16_t, Elems>(0x80u);
  const auto exponent_mask = aie::broadcast<uint16_t, Elems>(0x7cu);
  const auto top_mask = aie::broadcast<uint16_t, Elems>(3u);
  const auto two_mask = aie::broadcast<uint16_t, Elems>(2u);
  const auto hi_bias = aie::broadcast<uint16_t, Elems>(112u << 7);
  const auto sub_bias = aie::broadcast<uint16_t, Elems>(0x3780u);
  const auto lo_bias = aie::broadcast<uint16_t, Elems>(25u << 7);

  const auto sign = aie::upshift(aie::bit_and(sign_mask, high), 8);
  const auto exponent = aie::bit_and(exponent_mask, high);
  const auto top = aie::bit_and(top_mask, high);
  const auto denorm = aie::eq(static_cast<uint16_t>(0), exponent);
  const auto exponent7 = aie::upshift(exponent, 5);

  auto hi_normal = aie::bit_or(
      sign, aie::add(aie::upshift(aie::bit_or(exponent, top), 5), hi_bias));

  auto hi_sub = aie::add(
      aie::add(sub_bias, aie::upshift(aie::bit_and(two_mask, top), 6)),
      aie::upshift(
          aie::select(zero, one, aie::eq(static_cast<uint16_t>(3), top)), 6));
  hi_sub = aie::bit_or(hi_sub, sign);
  hi_sub = aie::select(zero, hi_sub, aie::neq(static_cast<uint16_t>(0), top));
  hi = aie::select(hi_normal, hi_sub, denorm).template cast_to<bfloat16>();

  const auto delta = aie::add(aie::sub(exponent7, lo_bias),
                              aie::select(zero, aie::upshift(one, 7), denorm));
  auto lo_bits = aie::add(low_bits, delta);
  lo_bits = aie::bit_or(lo_bits, sign);
  lo = aie::select(zero, lo_bits, aie::neq(static_cast<uint8_t>(0), low8))
           .template cast_to<bfloat16>();
}

inline void split_scales(const uint8_t* p0,
                         const uint8_t* p1,
                         aie::vector<bfloat16, 32>& hi,
                         aie::vector<bfloat16, 32>& lo) {
  split_fp16_exact<32>(aie::concat(aie::load_v<32>(p0), aie::load_v<32>(p1)),
                       hi, lo);
}

template <unsigned Elems>
static inline __attribute__((always_inline)) void expand_scale64(
    const aie::vector<bfloat16, Elems>& terms,
    int chunk,
    aie::vector<bfloat16, kMmulRows * kMmulCols>& out) {
  const auto short_terms = terms.template extract<kTileCols>(chunk);
  out = aie::broadcast_vector<kTileCols, bfloat16, kMmulRows * kMmulCols>(
      short_terms, 0);
}

inline WeightVec dequantize_tile(const uint8_t* payloads,
                                 int block,
                                 int tile_index,
                                 const WeightVec& hi,
                                 const WeightVec& lo) {
  using PayloadVec = aie::vector<uint8_t, kTilePayloadBytes>;
  const auto payload_tiles = reinterpret_cast<const PayloadVec*>(
      payloads + block * kBlockPayloadRegionBytes);
  const auto quant = payload_tiles[tile_index].template cast_to<int4>();
  const auto quant_float = aie::to_float<bfloat16>(quant, 0);
  auto accumulator = aie::mul(quant_float, hi);
  accumulator = aie::mac(accumulator, quant_float, lo);
  return accumulator.template to_vector<bfloat16>();
}

inline const InputVec* input_base(const bfloat16* inputs,
                                  int group,
                                  int record,
                                  int block,
                                  int tile) {
  return reinterpret_cast<const InputVec*>(inputs) +
         group * (kRows / kMmulRows) + record * (kRecordRows / kMmulRows) +
         block * kTilesPerBlock + tile;
}

// One scalar from the mmul-tiled input layout: [group][K tile][row][8].
inline const bfloat16* scalar_input(const bfloat16* inputs,
                                    int group,
                                    int k_row,
                                    int row) {
  return inputs + group * kGroupRows * kRows +
         (k_row / kMmulRows) * kGroupRows * kMmulRows +
         row * kMmulRows + (k_row % kMmulRows);
}

// ---------------------------------------------------------------------------
// Manual two-column mmul.
//
// The exact AIE2P `aie::mmul<4,8,8>` is eight element-wise MACs.  Its input
// broadcasts depend only on A, so a fused two-column call can build them once
// and use them for both weight tiles.  This is the path that the generic
// `aie::mmul` interface cannot express.
// ---------------------------------------------------------------------------
inline void broadcast_a(const InputVec& x, InputVec (&out)[8]) {
  const auto xt = ::shuffle(x, x, T16_4x8);
  out[0] =
      ::shuffle(::extract_v4bfloat16_broadcast_to_v32bfloat16(xt, 0), T16_8x4);
  out[1] =
      ::shuffle(::extract_v4bfloat16_broadcast_to_v32bfloat16(xt, 1), T16_8x4);
  out[2] =
      ::shuffle(::extract_v4bfloat16_broadcast_to_v32bfloat16(xt, 2), T16_8x4);
  out[3] =
      ::shuffle(::extract_v4bfloat16_broadcast_to_v32bfloat16(xt, 3), T16_8x4);
  out[4] =
      ::shuffle(::extract_v4bfloat16_broadcast_to_v32bfloat16(xt, 4), T16_8x4);
  out[5] =
      ::shuffle(::extract_v4bfloat16_broadcast_to_v32bfloat16(xt, 5), T16_8x4);
  out[6] =
      ::shuffle(::extract_v4bfloat16_broadcast_to_v32bfloat16(xt, 6), T16_8x4);
  out[7] =
      ::shuffle(::extract_v4bfloat16_broadcast_to_v32bfloat16(xt, 7), T16_8x4);
}

inline void broadcast_b(const WeightVec& y, InputVec (&out)[8]) {
  const auto lo = y.template extract<32>(0);
  const auto hi = y.template extract<32>(1);
  out[0] = ::extract_v8bfloat16_broadcast_to_v32bfloat16(lo, 0);
  out[1] = ::extract_v8bfloat16_broadcast_to_v32bfloat16(lo, 1);
  out[2] = ::extract_v8bfloat16_broadcast_to_v32bfloat16(lo, 2);
  out[3] = ::extract_v8bfloat16_broadcast_to_v32bfloat16(lo, 3);
  out[4] = ::extract_v8bfloat16_broadcast_to_v32bfloat16(hi, 0);
  out[5] = ::extract_v8bfloat16_broadcast_to_v32bfloat16(hi, 1);
  out[6] = ::extract_v8bfloat16_broadcast_to_v32bfloat16(hi, 2);
  out[7] = ::extract_v8bfloat16_broadcast_to_v32bfloat16(hi, 3);
}

inline OutputVec mac_manual(const OutputVec& initial,
                            const InputVec (&a)[8],
                            const InputVec (&b)[8]) {
  aie::accum<accfloat, kOutputVecElems> acc(initial);
  acc = aie::mac(acc, a[0], b[0]);
  acc = aie::mac(acc, a[1], b[1]);
  acc = aie::mac(acc, a[2], b[2]);
  acc = aie::mac(acc, a[3], b[3]);
  acc = aie::mac(acc, a[4], b[4]);
  acc = aie::mac(acc, a[5], b[5]);
  acc = aie::mac(acc, a[6], b[6]);
  acc = aie::mac(acc, a[7], b[7]);
  return acc.template to_vector<float>();
}

inline void mmul_manual_2col(const InputVec& inputs,
                             const WeightVec& w0,
                             const WeightVec& w1,
                             OutputVec* out0,
                             OutputVec* out1) {
  InputVec a[8];
  InputVec b0[8];
  InputVec b1[8];
  broadcast_a(inputs, a);
  broadcast_b(w0, b0);
  broadcast_b(w1, b1);
  *out0 = mac_manual(*out0, a, b0);
  *out1 = mac_manual(*out1, a, b1);
}


using StageVec = aie::vector<bfloat16, 32>;

inline StageVec decode_stage_row(const uint8_t* payload, int k,
                                 const StageVec& hi, const StageVec& lo) {
  const auto quant =
      aie::load_v<16>(payload + k * 16).template cast_to<int4>();
  const auto quant_float = aie::to_float<bfloat16>(quant, 0);
  auto values = aie::mul(quant_float, hi);
  values = aie::mac(values, quant_float, lo);
  return values.template to_vector<bfloat16>();
}

inline StageVec decode_stage_col(const uint8_t* payload, int n,
                                 bfloat16 hi, bfloat16 lo) {
  const auto quant =
      aie::load_v<16>(payload + n * 16).template cast_to<int4>();
  const auto quant_float = aie::to_float<bfloat16>(quant, 0);
  const auto h = aie::broadcast<bfloat16, 32>(hi);
  const auto l = aie::broadcast<bfloat16, 32>(lo);
  auto values = aie::mul(quant_float, h);
  values = aie::mac(values, quant_float, l);
  return values.template to_vector<bfloat16>();
}

inline float dot_stage(const StageVec& w, const StageVec& x) {
  return aie::reduce_add<float>(aie::mul(w, x));
}

inline void apply_stage_rows(const bfloat16* scratch, const bfloat16* x,
                             float* out) {
  const auto xv = aie::load_v<32>(x);
  aie::accum<accfloat, 32> acc(aie::zeros<float, 32>());
  for (int k = 0; k < 32; ++k) {
    acc = aie::mac(acc, aie::load_v<32>(scratch + k * 32),
                   aie::broadcast<bfloat16, 32>(xv[k]));
  }
  aie::store_v(out, acc.template to_vector<float>());
}

inline void apply_stage_cols(const bfloat16* scratch, const bfloat16* x,
                             float* out) {
  const auto xv = aie::load_v<32>(x);
  for (int n = 0; n < 32; ++n) {
    out[n] = dot_stage(aie::load_v<32>(scratch + n * 32), xv);
  }
}

}  // namespace bench

using namespace bench;

extern "C" void mmul_q4_0(const uint8_t* packed,
                          const bfloat16* inputs,
                          float* outputs,
                          bfloat16* scratch) {
  aie::scoped_mode rounding{aie::rounding_mode::conv_even};
  constexpr int kOutElems = kRowGroups * kColsTiles * kOutputVecElems;
  for (int i = 0; i < kOutElems; ++i) {
    outputs[i] = 0.0f;
  }

  auto* output_tiles = reinterpret_cast<OutputVec*>(outputs);
  const uint8_t* tile = packed;

#if MMUL_Q4_0_VARIANT < 2
  event0();
#endif

#if MMUL_Q4_0_VARIANT == 0
  // DEQUANT_ONLY: no mmul.  Writes every dequantized 8x8 tile as bf16.
  auto* weight_tiles = reinterpret_cast<WeightVec*>(outputs);
  int weight_tile = 0;
  for (int weights_cols_tile = 0; weights_cols_tile < kColsTiles;
       ++weights_cols_tile) {
    const int col_pair = weights_cols_tile / 2;
    const int local_col = weights_cols_tile % 2;
    for (int weights_rows_record = 0; weights_rows_record < kRowsRecords;
         ++weights_rows_record) {
      const int local_row = weights_rows_record % kRowsRecordsPerTile;
      const int rows_tile = weights_rows_record / kRowsRecordsPerTile;
      const uint8_t* record_tile = tile + (rows_tile * kColsPairs + col_pair) *
                                              kPackedTransportTileBytes;
      const uint8_t* payloads =
          record_payloads(record_tile, local_col, local_row);
      const uint8_t* scales = record_scales(record_tile, local_col, local_row);
      aie::vector<bfloat16, 16> hi16;
      aie::vector<bfloat16, 16> lo16;
      split_fp16_exact<16>(aie::load_v<32>(scales), hi16, lo16);
#pragma unroll
      for (int block = 0; block < kBlocksPerRecord; ++block) {
        WeightVec hi;
        WeightVec lo;
        expand_scale64(hi16, block, hi);
        expand_scale64(lo16, block, lo);
#pragma unroll
        for (int tile_index = 0; tile_index < kTilesPerBlock; ++tile_index) {
          weight_tiles[weight_tile++] =
              dequantize_tile(payloads, block, tile_index, hi, lo);
        }
      }
    }
  }

#elif MMUL_Q4_0_VARIANT == 1
  // MMUL_ONLY: `packed` already holds dequantized bf16 weights in the same
  // order DEQUANT_ONLY writes, so this isolates the mmul cost.
  const auto* weights = reinterpret_cast<const WeightVec*>(packed);
  constexpr int kWeightTilesPerColumn =
      kRowsRecords * kBlocksPerRecord * kTilesPerBlock;
  for (int group = 0; group < kRowGroups; ++group) {
    for (int weights_cols_tile = 0; weights_cols_tile < kColsTiles;
         weights_cols_tile += 2) {
      OutputVec* outputs_tile0 =
          output_tiles + group * kColsTiles + weights_cols_tile;
      OutputVec* outputs_tile1 = outputs_tile0 + 1;
      for (int weights_rows_record = 0; weights_rows_record < kRowsRecords;
           ++weights_rows_record) {
        MMUL4 accumulator0(*outputs_tile0);
        MMUL4 accumulator1(*outputs_tile1);
#pragma unroll
        for (int block = 0; block < kBlocksPerRecord; ++block) {
#pragma unroll
          for (int tile_index = 0; tile_index < kTilesPerBlock; ++tile_index) {
            const InputVec& inputs_tile = *input_base(
                inputs, group, weights_rows_record, block, tile_index);
            const int index =
                weights_cols_tile * kWeightTilesPerColumn +
                weights_rows_record * kBlocksPerRecord * kTilesPerBlock +
                block * kTilesPerBlock + tile_index;
            const WeightVec& w0 = weights[index];
            const WeightVec& w1 = weights[index + kWeightTilesPerColumn];
            accumulator0.mac(inputs_tile, w0);
            accumulator1.mac(inputs_tile, w1);
          }
        }
        *outputs_tile0 = accumulator0.template to_vector<float>();
        *outputs_tile1 = accumulator1.template to_vector<float>();
      }
    }
  }

#elif MMUL_Q4_0_VARIANT == 2
  // FUSED_SEPARATE: production shape.  Dequantize once per activation row
  // group and issue two-column aie::mmul<4,8,8> chains.
  for (int group = 0; group < kRowGroups; ++group) {
    for (int weights_cols_tile = 0; weights_cols_tile < kColsTiles;
         weights_cols_tile += 2) {
      const int col_pair = weights_cols_tile / 2;
      OutputVec* outputs_tile0 =
          output_tiles + group * kColsTiles + weights_cols_tile;
      OutputVec* outputs_tile1 = outputs_tile0 + 1;
      for (int weights_rows_record = 0; weights_rows_record < kRowsRecords;
           ++weights_rows_record) {
        event0();
        const int local_row = weights_rows_record % kRowsRecordsPerTile;
        const int rows_tile = weights_rows_record / kRowsRecordsPerTile;
        const uint8_t* record_tile =
            tile +
            (rows_tile * kColsPairs + col_pair) * kPackedTransportTileBytes;
        const uint8_t* payloads0 = record_payloads(record_tile, 0, local_row);
        const uint8_t* payloads1 = record_payloads(record_tile, 1, local_row);
        const uint8_t* scales0 = record_scales(record_tile, 0, local_row);
        const uint8_t* scales1 = record_scales(record_tile, 1, local_row);

        MMUL4 accumulator0(*outputs_tile0);
        MMUL4 accumulator1(*outputs_tile1);

        aie::vector<bfloat16, 32> hi32;
        aie::vector<bfloat16, 32> lo32;
        split_scales(scales0, scales1, hi32, lo32);

#pragma unroll
        for (int block = 0; block < kBlocksPerRecord; ++block) {
          WeightVec hi0;
          WeightVec lo0;
          WeightVec hi1;
          WeightVec lo1;
          expand_scale64(hi32, block, hi0);
          expand_scale64(lo32, block, lo0);
          expand_scale64(hi32, 2 + block, hi1);
          expand_scale64(lo32, 2 + block, lo1);
#pragma unroll
          for (int tile_index = 0; tile_index < kTilesPerBlock; ++tile_index) {
            const InputVec& inputs_tile = *input_base(
                inputs, group, weights_rows_record, block, tile_index);
            accumulator0.mac(
                inputs_tile,
                dequantize_tile(payloads0, block, tile_index, hi0, lo0));
            accumulator1.mac(
                inputs_tile,
                dequantize_tile(payloads1, block, tile_index, hi1, lo1));
          }
        }
        *outputs_tile0 = accumulator0.template to_vector<float>();
        *outputs_tile1 = accumulator1.template to_vector<float>();
        event1();
      }
    }
  }

#elif MMUL_Q4_0_VARIANT == 3
  // MANUAL_2COL: same work as FUSED_SEPARATE but bypasses aie::mmul so the
  // input broadcasts are shared between the two weight columns.
  for (int group = 0; group < kRowGroups; ++group) {
    for (int weights_cols_tile = 0; weights_cols_tile < kColsTiles;
         weights_cols_tile += 2) {
      const int col_pair = weights_cols_tile / 2;
      OutputVec* outputs_tile0 =
          output_tiles + group * kColsTiles + weights_cols_tile;
      OutputVec* outputs_tile1 = outputs_tile0 + 1;
      for (int weights_rows_record = 0; weights_rows_record < kRowsRecords;
           ++weights_rows_record) {
        event0();
        const int local_row = weights_rows_record % kRowsRecordsPerTile;
        const int rows_tile = weights_rows_record / kRowsRecordsPerTile;
        const uint8_t* record_tile =
            tile +
            (rows_tile * kColsPairs + col_pair) * kPackedTransportTileBytes;
        const uint8_t* payloads0 = record_payloads(record_tile, 0, local_row);
        const uint8_t* payloads1 = record_payloads(record_tile, 1, local_row);
        const uint8_t* scales0 = record_scales(record_tile, 0, local_row);
        const uint8_t* scales1 = record_scales(record_tile, 1, local_row);

        aie::vector<bfloat16, 32> hi32;
        aie::vector<bfloat16, 32> lo32;
        split_scales(scales0, scales1, hi32, lo32);

#pragma unroll
        for (int block = 0; block < kBlocksPerRecord; ++block) {
          WeightVec hi0;
          WeightVec lo0;
          WeightVec hi1;
          WeightVec lo1;
          expand_scale64(hi32, block, hi0);
          expand_scale64(lo32, block, lo0);
          expand_scale64(hi32, 2 + block, hi1);
          expand_scale64(lo32, 2 + block, lo1);
#pragma unroll
          for (int tile_index = 0; tile_index < kTilesPerBlock; ++tile_index) {
            const InputVec& inputs_tile = *input_base(
                inputs, group, weights_rows_record, block, tile_index);
            const WeightVec w0 =
                dequantize_tile(payloads0, block, tile_index, hi0, lo0);
            const WeightVec w1 =
                dequantize_tile(payloads1, block, tile_index, hi1, lo1);
            mmul_manual_2col(inputs_tile, w0, w1, outputs_tile0, outputs_tile1);
          }
        }
        event1();
      }
    }
  }

#elif MMUL_Q4_0_VARIANT == 4
  // REUSE_PAIR_MMUL4: two activation row groups share one dequantization.
  for (int pair = 0; pair < kRowGroups / 2; ++pair) {
    const int group0 = pair * 2;
    const int group1 = group0 + 1;
    for (int weights_cols_tile = 0; weights_cols_tile < kColsTiles;
         weights_cols_tile += 2) {
      const int col_pair = weights_cols_tile / 2;
      OutputVec* out00 = output_tiles + group0 * kColsTiles + weights_cols_tile;
      OutputVec* out01 = out00 + 1;
      OutputVec* out10 = output_tiles + group1 * kColsTiles + weights_cols_tile;
      OutputVec* out11 = out10 + 1;
      for (int weights_rows_record = 0; weights_rows_record < kRowsRecords;
           ++weights_rows_record) {
        event0();
        const int local_row = weights_rows_record % kRowsRecordsPerTile;
        const int rows_tile = weights_rows_record / kRowsRecordsPerTile;
        const uint8_t* record_tile =
            tile +
            (rows_tile * kColsPairs + col_pair) * kPackedTransportTileBytes;
        const uint8_t* payloads0 = record_payloads(record_tile, 0, local_row);
        const uint8_t* payloads1 = record_payloads(record_tile, 1, local_row);
        const uint8_t* scales0 = record_scales(record_tile, 0, local_row);
        const uint8_t* scales1 = record_scales(record_tile, 1, local_row);

        MMUL4 a00(*out00);
        MMUL4 a01(*out01);
        MMUL4 a10(*out10);
        MMUL4 a11(*out11);

        aie::vector<bfloat16, 32> hi32;
        aie::vector<bfloat16, 32> lo32;
        split_scales(scales0, scales1, hi32, lo32);

#pragma unroll
        for (int block = 0; block < kBlocksPerRecord; ++block) {
          WeightVec hi0;
          WeightVec lo0;
          WeightVec hi1;
          WeightVec lo1;
          expand_scale64(hi32, block, hi0);
          expand_scale64(lo32, block, lo0);
          expand_scale64(hi32, 2 + block, hi1);
          expand_scale64(lo32, 2 + block, lo1);
#pragma unroll
          for (int tile_index = 0; tile_index < kTilesPerBlock; ++tile_index) {
            const WeightVec w0 =
                dequantize_tile(payloads0, block, tile_index, hi0, lo0);
            const WeightVec w1 =
                dequantize_tile(payloads1, block, tile_index, hi1, lo1);
            const InputVec& in0 = *input_base(
                inputs, group0, weights_rows_record, block, tile_index);
            const InputVec& in1 = *input_base(
                inputs, group1, weights_rows_record, block, tile_index);
            a00.mac(in0, w0);
            a01.mac(in0, w1);
            a10.mac(in1, w0);
            a11.mac(in1, w1);
          }
        }
        *out00 = a00.template to_vector<float>();
        *out01 = a01.template to_vector<float>();
        *out10 = a10.template to_vector<float>();
        *out11 = a11.template to_vector<float>();
        event1();
      }
    }
  }

#elif MMUL_Q4_0_VARIANT == 5
  // REUSE_PAIR_MMUL8: same reuse as REUSE_PAIR_MMUL4 but one 8x8x8 shape.
  for (int pair = 0; pair < kRowGroups / 2; ++pair) {
    const int group0 = pair * 2;
    const int group1 = group0 + 1;
    for (int weights_cols_tile = 0; weights_cols_tile < kColsTiles;
         weights_cols_tile += 2) {
      const int col_pair = weights_cols_tile / 2;
      OutputVec* out00 = output_tiles + group0 * kColsTiles + weights_cols_tile;
      OutputVec* out01 = out00 + 1;
      OutputVec* out10 = output_tiles + group1 * kColsTiles + weights_cols_tile;
      OutputVec* out11 = out10 + 1;
      for (int weights_rows_record = 0; weights_rows_record < kRowsRecords;
           ++weights_rows_record) {
        event0();
        const int local_row = weights_rows_record % kRowsRecordsPerTile;
        const int rows_tile = weights_rows_record / kRowsRecordsPerTile;
        const uint8_t* record_tile =
            tile +
            (rows_tile * kColsPairs + col_pair) * kPackedTransportTileBytes;
        const uint8_t* payloads0 = record_payloads(record_tile, 0, local_row);
        const uint8_t* payloads1 = record_payloads(record_tile, 1, local_row);
        const uint8_t* scales0 = record_scales(record_tile, 0, local_row);
        const uint8_t* scales1 = record_scales(record_tile, 1, local_row);

        auto c00 = aie::concat(*out00, *out10);
        auto c01 = aie::concat(*out01, *out11);
        MMUL8 accumulator0(c00);
        MMUL8 accumulator1(c01);

        aie::vector<bfloat16, 32> hi32;
        aie::vector<bfloat16, 32> lo32;
        split_scales(scales0, scales1, hi32, lo32);

#pragma unroll
        for (int block = 0; block < kBlocksPerRecord; ++block) {
          WeightVec hi0;
          WeightVec lo0;
          WeightVec hi1;
          WeightVec lo1;
          expand_scale64(hi32, block, hi0);
          expand_scale64(lo32, block, lo0);
          expand_scale64(hi32, 2 + block, hi1);
          expand_scale64(lo32, 2 + block, lo1);
#pragma unroll
          for (int tile_index = 0; tile_index < kTilesPerBlock; ++tile_index) {
            const WeightVec w0 =
                dequantize_tile(payloads0, block, tile_index, hi0, lo0);
            const WeightVec w1 =
                dequantize_tile(payloads1, block, tile_index, hi1, lo1);
            const InputVec* in = input_base(inputs, group0, weights_rows_record,
                                            block, tile_index);
            const auto inputs_tile =
                aie::load_v<64>(reinterpret_cast<const bfloat16*>(in));
            accumulator0.mac(inputs_tile, w0);
            accumulator1.mac(inputs_tile, w1);
          }
        }
        auto c0 = accumulator0.template to_vector<float>();
        auto c1 = accumulator1.template to_vector<float>();
        *out00 = c0.template extract<kOutputVecElems>(0);
        *out10 = c0.template extract<kOutputVecElems>(1);
        *out01 = c1.template extract<kOutputVecElems>(0);
        *out11 = c1.template extract<kOutputVecElems>(1);
        event1();
      }
    }
  }

#elif MMUL_Q4_0_VARIANT == 6
  // REUSE_ALL_MMUL8: one dequantization feeds four activation row groups.
  for (int weights_cols_tile = 0; weights_cols_tile < kColsTiles;
       weights_cols_tile += 2) {
    const int col_pair = weights_cols_tile / 2;
    OutputVec* out00 = output_tiles + 0 * kColsTiles + weights_cols_tile;
    OutputVec* out01 = out00 + 1;
    OutputVec* out10 = output_tiles + 1 * kColsTiles + weights_cols_tile;
    OutputVec* out11 = out10 + 1;
    OutputVec* out20 = output_tiles + 2 * kColsTiles + weights_cols_tile;
    OutputVec* out21 = out20 + 1;
    OutputVec* out30 = output_tiles + 3 * kColsTiles + weights_cols_tile;
    OutputVec* out31 = out30 + 1;
    for (int weights_rows_record = 0; weights_rows_record < kRowsRecords;
         ++weights_rows_record) {
      event0();
      const int local_row = weights_rows_record % kRowsRecordsPerTile;
      const int rows_tile = weights_rows_record / kRowsRecordsPerTile;
      const uint8_t* record_tile = tile + (rows_tile * kColsPairs + col_pair) *
                                              kPackedTransportTileBytes;
      const uint8_t* payloads0 = record_payloads(record_tile, 0, local_row);
      const uint8_t* payloads1 = record_payloads(record_tile, 1, local_row);
      const uint8_t* scales0 = record_scales(record_tile, 0, local_row);
      const uint8_t* scales1 = record_scales(record_tile, 1, local_row);

      MMUL8 a0(aie::concat(*out00, *out10));
      MMUL8 b0(aie::concat(*out01, *out11));
      MMUL8 a1(aie::concat(*out20, *out30));
      MMUL8 b1(aie::concat(*out21, *out31));

      aie::vector<bfloat16, 32> hi32;
      aie::vector<bfloat16, 32> lo32;
      split_scales(scales0, scales1, hi32, lo32);

#pragma unroll
      for (int block = 0; block < kBlocksPerRecord; ++block) {
        WeightVec hi0;
        WeightVec lo0;
        WeightVec hi1;
        WeightVec lo1;
        expand_scale64(hi32, block, hi0);
        expand_scale64(lo32, block, lo0);
        expand_scale64(hi32, 2 + block, hi1);
        expand_scale64(lo32, 2 + block, lo1);
#pragma unroll
        for (int tile_index = 0; tile_index < kTilesPerBlock; ++tile_index) {
          const WeightVec w0 =
              dequantize_tile(payloads0, block, tile_index, hi0, lo0);
          const WeightVec w1 =
              dequantize_tile(payloads1, block, tile_index, hi1, lo1);
          const auto in0 = aie::load_v<64>(reinterpret_cast<const bfloat16*>(
              input_base(inputs, 0, weights_rows_record, block, tile_index)));
          const auto in1 = aie::load_v<64>(reinterpret_cast<const bfloat16*>(
              input_base(inputs, 2, weights_rows_record, block, tile_index)));
          a0.mac(in0, w0);
          b0.mac(in0, w1);
          a1.mac(in1, w0);
          b1.mac(in1, w1);
        }
      }
      auto c00 = a0.template to_vector<float>();
      auto c01 = b0.template to_vector<float>();
      auto c10 = a1.template to_vector<float>();
      auto c11 = b1.template to_vector<float>();
      *out00 = c00.template extract<kOutputVecElems>(0);
      *out10 = c00.template extract<kOutputVecElems>(1);
      *out01 = c01.template extract<kOutputVecElems>(0);
      *out11 = c01.template extract<kOutputVecElems>(1);
      *out20 = c10.template extract<kOutputVecElems>(0);
      *out30 = c10.template extract<kOutputVecElems>(1);
      *out21 = c11.template extract<kOutputVecElems>(0);
      *out31 = c11.template extract<kOutputVecElems>(1);
      event1();
    }
  }

#elif MMUL_Q4_0_VARIANT == 7
  // ROW_MAC_2X32: no aie::mmul.  Scales are one per column for the native
  // 32-row block; each payload holds two K rows x 32 columns.  Dequantize the
  // pair once, then MAC it into four activation-row accumulators.
  static_assert(kRows == 32 && kCols == 32,
                "row_mac_2x32 needs the native 32x32 tile");
  {
    auto scale_bits = aie::load_v<64>(packed);
    aie::vector<bfloat16, 32> hi;
    aie::vector<bfloat16, 32> lo;
    split_fp16_exact<32>(scale_bits, hi, lo);
    const auto hi64 = aie::concat(hi, hi);
    const auto lo64 = aie::concat(lo, lo);
    const uint8_t* payload = packed + 64;

    for (int group = 0; group < kRowGroups; ++group) {
      event0();
      aie::accum<accfloat, 32> acc0(aie::zeros<float, 32>());
      aie::accum<accfloat, 32> acc1(aie::zeros<float, 32>());
      aie::accum<accfloat, 32> acc2(aie::zeros<float, 32>());
      aie::accum<accfloat, 32> acc3(aie::zeros<float, 32>());

#pragma unroll
      for (int pair = 0; pair < kRows / 2; ++pair) {
        const auto quant =
            aie::load_v<32>(payload + pair * 32).template cast_to<int4>();
        const auto quant_float = aie::to_float<bfloat16>(quant, 0);
        auto values = aie::mul(quant_float, hi64);
        values = aie::mac(values, quant_float, lo64);
        const auto weights = values.template to_vector<bfloat16>();
        const auto w0 = weights.template extract<32>(0);
        const auto w1 = weights.template extract<32>(1);

        const bfloat16* in0 = inputs + (group * 4 + 0) * kRows + pair * 2;
        const bfloat16* in1 = inputs + (group * 4 + 1) * kRows + pair * 2;
        const bfloat16* in2 = inputs + (group * 4 + 2) * kRows + pair * 2;
        const bfloat16* in3 = inputs + (group * 4 + 3) * kRows + pair * 2;
        acc0 = aie::mac(acc0, w0, aie::broadcast<bfloat16, 32>(in0[0]));
        acc0 = aie::mac(acc0, w1, aie::broadcast<bfloat16, 32>(in0[1]));
        acc1 = aie::mac(acc1, w0, aie::broadcast<bfloat16, 32>(in1[0]));
        acc1 = aie::mac(acc1, w1, aie::broadcast<bfloat16, 32>(in1[1]));
        acc2 = aie::mac(acc2, w0, aie::broadcast<bfloat16, 32>(in2[0]));
        acc2 = aie::mac(acc2, w1, aie::broadcast<bfloat16, 32>(in2[1]));
        acc3 = aie::mac(acc3, w0, aie::broadcast<bfloat16, 32>(in3[0]));
        acc3 = aie::mac(acc3, w1, aie::broadcast<bfloat16, 32>(in3[1]));
      }

      aie::store_v(outputs + group * 128 + 0 * 32,
                   acc0.template to_vector<float>());
      aie::store_v(outputs + group * 128 + 1 * 32,
                   acc1.template to_vector<float>());
      aie::store_v(outputs + group * 128 + 2 * 32,
                   acc2.template to_vector<float>());
      aie::store_v(outputs + group * 128 + 3 * 32,
                   acc3.template to_vector<float>());
      event1();
    }
  }

#elif MMUL_Q4_0_VARIANT == 8
  // STAGE_KMAJOR: decode the whole 32x32 Q4_0 region to bf16 L1 scratch in
  // K-major order, then apply the scratch tile to STAGE_INPUTS input vectors.
  static_assert(kRows == 32 && kCols == 32,
                "staged decode needs the native 32x32 tile");
  {
    auto scale_bits = aie::load_v<64>(packed);
    StageVec hi;
    StageVec lo;
    split_fp16_exact<32>(scale_bits, hi, lo);
    const uint8_t* payload = packed + 64;

    event0();
    for (int k = 0; k < 32; ++k) {
      aie::store_v(scratch + k * 32,
                   decode_stage_row(payload, k, hi, lo));
    }
    event1();
    for (int m = 0; m < STAGE_INPUTS; ++m) {
      event0();
      apply_stage_rows(scratch, inputs + m * 32, outputs + m * 32);
      event1();
    }
  }

#elif MMUL_Q4_0_VARIANT == 9
  // STAGE_KMAJOR_FUSED: decode each row, store it, and apply it to input
  // vector 0 in the same pass; then apply the scratch to the other vectors.
  static_assert(kRows == 32 && kCols == 32,
                "staged decode needs the native 32x32 tile");
  {
    auto scale_bits = aie::load_v<64>(packed);
    StageVec hi;
    StageVec lo;
    split_fp16_exact<32>(scale_bits, hi, lo);
    const uint8_t* payload = packed + 64;

    event0();
    const auto x0 = aie::load_v<32>(inputs);
    aie::accum<accfloat, 32> acc0(aie::zeros<float, 32>());
    for (int k = 0; k < 32; ++k) {
      const auto w = decode_stage_row(payload, k, hi, lo);
      aie::store_v(scratch + k * 32, w);
      acc0 = aie::mac(acc0, w, aie::broadcast<bfloat16, 32>(x0[k]));
    }
    aie::store_v(outputs, acc0.template to_vector<float>());
    event1();
    for (int m = 1; m < STAGE_INPUTS; ++m) {
      event0();
      apply_stage_rows(scratch, inputs + m * 32, outputs + m * 32);
      event1();
    }
  }

#elif MMUL_Q4_0_VARIANT == 10
  // STAGE_NMAJOR: decode the region into N-major bf16 scratch, then apply
  // each output column as a dot product against each input vector.
  static_assert(kRows == 32 && kCols == 32,
                "staged decode needs the native 32x32 tile");
  {
    auto scale_bits = aie::load_v<64>(packed);
    StageVec hi;
    StageVec lo;
    split_fp16_exact<32>(scale_bits, hi, lo);
    alignas(64) bfloat16 hi_arr[32];
    alignas(64) bfloat16 lo_arr[32];
    aie::store_v(hi_arr, hi);
    aie::store_v(lo_arr, lo);
    const uint8_t* payload = packed + 64;

    event0();
    for (int n = 0; n < 32; ++n) {
      aie::store_v(scratch + n * 32,
                   decode_stage_col(payload, n, hi_arr[n], lo_arr[n]));
    }
    event1();
    for (int m = 0; m < STAGE_INPUTS; ++m) {
      event0();
      apply_stage_cols(scratch, inputs + m * 32, outputs + m * 32);
      event1();
    }
  }

#elif MMUL_Q4_0_VARIANT == 11
  // STAGE_NMAJOR_FUSED: decode each output column, store it, and apply it to
  // input vector 0 in the same pass; then apply the scratch to the rest.
  static_assert(kRows == 32 && kCols == 32,
                "staged decode needs the native 32x32 tile");
  {
    auto scale_bits = aie::load_v<64>(packed);
    StageVec hi;
    StageVec lo;
    split_fp16_exact<32>(scale_bits, hi, lo);
    alignas(64) bfloat16 hi_arr[32];
    alignas(64) bfloat16 lo_arr[32];
    aie::store_v(hi_arr, hi);
    aie::store_v(lo_arr, lo);
    const uint8_t* payload = packed + 64;

    event0();
    const auto x0 = aie::load_v<32>(inputs);
    for (int n = 0; n < 32; ++n) {
      const auto w = decode_stage_col(payload, n, hi_arr[n], lo_arr[n]);
      aie::store_v(scratch + n * 32, w);
      outputs[n] = dot_stage(w, x0);
    }
    event1();
    for (int m = 1; m < STAGE_INPUTS; ++m) {
      event0();
      apply_stage_cols(scratch, inputs + m * 32, outputs + m * 32);
      event1();
    }
  }

#elif MMUL_Q4_0_VARIANT == 12
  // MANUAL_ELEM32: build the 4x8x8 emulated mmul from mul_elem_32 and
  // mac_elem_32 directly.  Accumulators are hoisted across records, so the
  // first K-tile uses mul_elem_32 and every later term uses mac_elem_32.
  for (int group = 0; group < kRowGroups; ++group) {
    for (int weights_cols_tile = 0; weights_cols_tile < kColsTiles;
         weights_cols_tile += 2) {
      const int col_pair = weights_cols_tile / 2;
      OutputVec* outputs_tile0 =
          output_tiles + group * kColsTiles + weights_cols_tile;
      OutputVec* outputs_tile1 = outputs_tile0 + 1;

      aie::accum<accfloat, 32> acc0(aie::zeros<float, 32>());
      aie::accum<accfloat, 32> acc1(aie::zeros<float, 32>());
      bool first0 = true;
      bool first1 = true;

      for (int weights_rows_record = 0; weights_rows_record < kRowsRecords;
           ++weights_rows_record) {
        event0();
        const int local_row = weights_rows_record % kRowsRecordsPerTile;
        const int rows_tile = weights_rows_record / kRowsRecordsPerTile;
        const uint8_t* record_tile =
            tile + (rows_tile * kColsPairs + col_pair) *
                       kPackedTransportTileBytes;
        const uint8_t* payloads0 = record_payloads(record_tile, 0, local_row);
        const uint8_t* payloads1 = record_payloads(record_tile, 1, local_row);
        const uint8_t* scales0 = record_scales(record_tile, 0, local_row);
        const uint8_t* scales1 = record_scales(record_tile, 1, local_row);

        aie::vector<bfloat16, 32> hi32;
        aie::vector<bfloat16, 32> lo32;
        split_scales(scales0, scales1, hi32, lo32);

#pragma unroll
        for (int block = 0; block < kBlocksPerRecord; ++block) {
          WeightVec hi0;
          WeightVec lo0;
          WeightVec hi1;
          WeightVec lo1;
          expand_scale64(hi32, block, hi0);
          expand_scale64(lo32, block, lo0);
          expand_scale64(hi32, 2 + block, hi1);
          expand_scale64(lo32, 2 + block, lo1);
#pragma unroll
          for (int tile_index = 0; tile_index < kTilesPerBlock; ++tile_index) {
            const InputVec& inputs_tile = *input_base(
                inputs, group, weights_rows_record, block, tile_index);
            const WeightVec w0 =
                dequantize_tile(payloads0, block, tile_index, hi0, lo0);
            const WeightVec w1 =
                dequantize_tile(payloads1, block, tile_index, hi1, lo1);

            InputVec a[8];
            InputVec b0[8];
            InputVec b1[8];
            broadcast_a(inputs_tile, a);
            broadcast_b(w0, b0);
            broadcast_b(w1, b1);

            if (first0) {
              acc0 = ::mul_elem_32(a[0], b0[0]);
              first0 = false;
            } else {
              acc0 = ::mac_elem_32(a[0], b0[0], acc0);
            }
            acc0 = ::mac_elem_32(a[1], b0[1], acc0);
            acc0 = ::mac_elem_32(a[2], b0[2], acc0);
            acc0 = ::mac_elem_32(a[3], b0[3], acc0);
            acc0 = ::mac_elem_32(a[4], b0[4], acc0);
            acc0 = ::mac_elem_32(a[5], b0[5], acc0);
            acc0 = ::mac_elem_32(a[6], b0[6], acc0);
            acc0 = ::mac_elem_32(a[7], b0[7], acc0);

            if (first1) {
              acc1 = ::mul_elem_32(a[0], b1[0]);
              first1 = false;
            } else {
              acc1 = ::mac_elem_32(a[0], b1[0], acc1);
            }
            acc1 = ::mac_elem_32(a[1], b1[1], acc1);
            acc1 = ::mac_elem_32(a[2], b1[2], acc1);
            acc1 = ::mac_elem_32(a[3], b1[3], acc1);
            acc1 = ::mac_elem_32(a[4], b1[4], acc1);
            acc1 = ::mac_elem_32(a[5], b1[5], acc1);
            acc1 = ::mac_elem_32(a[6], b1[6], acc1);
            acc1 = ::mac_elem_32(a[7], b1[7], acc1);
          }
        }
        event1();
      }

      *outputs_tile0 = acc0.template to_vector<float>();
      *outputs_tile1 = acc1.template to_vector<float>();
    }
  }

#elif MMUL_Q4_0_VARIANT == 13
  // FUSED_64X32: one N-major 64x32 tile.  Each K row dequantizes to a 32-lane
  // weight vector and is applied to the four activation rows with the scalar
  // form of aie::mac, so no input broadcast is built.
  static_assert(kRows == 64 && kCols == 32,
                "fused_64x32 needs a 64x32 tile");
  {
    constexpr int kBlockScaleBytes = kCols * 2;
    constexpr int kRowBytes = kCols / 2;
    const uint8_t* scales = packed;
    const uint8_t* rows = packed + kBlocksPerRecord * kBlockScaleBytes;
    for (int group = 0; group < kRowGroups; ++group) {
      event0();
      aie::accum<accfloat, 32> acc0(aie::zeros<float, 32>());
      aie::accum<accfloat, 32> acc1(aie::zeros<float, 32>());
      aie::accum<accfloat, 32> acc2(aie::zeros<float, 32>());
      aie::accum<accfloat, 32> acc3(aie::zeros<float, 32>());

      for (int block = 0; block < kBlocksPerRecord; ++block) {
        aie::vector<bfloat16, 32> hi;
        aie::vector<bfloat16, 32> lo;
        split_fp16_exact<32>(
            aie::load_v<64>(scales + block * kBlockScaleBytes), hi, lo);
#if SCALAR_LOOP
        aie::pipelined_loop<
            kBlockRows,
            aie::loop_options{SCALAR_PEEL_FRONT, SCALAR_PEEL_BACK,
                              SCALAR_PREAMBLE}>(
            kBlockRows, [&](auto idx) __aie_inline {
              const int k_row =
                  block * kBlockRows + static_cast<int>(idx);
              const uint8_t* row = rows + k_row * kRowBytes;
              const auto quant =
                  aie::load_v<16>(row).template cast_to<int4>();
              const auto quant_float = aie::to_float<bfloat16>(quant, 0);
              auto values = aie::mul(quant_float, hi);
              values = aie::mac(values, quant_float, lo);
              const auto weights = values.template to_vector<bfloat16>();
              acc0 = aie::mac(acc0, weights,
                              *scalar_input(inputs, group, k_row, 0));
              acc1 = aie::mac(acc1, weights,
                              *scalar_input(inputs, group, k_row, 1));
              acc2 = aie::mac(acc2, weights,
                              *scalar_input(inputs, group, k_row, 2));
              acc3 = aie::mac(acc3, weights,
                              *scalar_input(inputs, group, k_row, 3));
            });
#else
#pragma unroll
        for (int k = 0; k < kBlockRows; ++k) {
          const uint8_t* row = rows + (block * kBlockRows + k) * kRowBytes;
          const auto quant = aie::load_v<16>(row).template cast_to<int4>();
          const auto quant_float = aie::to_float<bfloat16>(quant, 0);
          auto values = aie::mul(quant_float, hi);
          values = aie::mac(values, quant_float, lo);
          const auto weights = values.template to_vector<bfloat16>();
          const int k_row = block * kBlockRows + k;
          acc0 = aie::mac(acc0, weights,
                          *scalar_input(inputs, group, k_row, 0));
          acc1 = aie::mac(acc1, weights,
                          *scalar_input(inputs, group, k_row, 1));
          acc2 = aie::mac(acc2, weights,
                          *scalar_input(inputs, group, k_row, 2));
          acc3 = aie::mac(acc3, weights,
                          *scalar_input(inputs, group, k_row, 3));
        }
#endif
      }

      float* group_out = outputs + group * kGroupRows * kCols;
      aie::store_v(group_out + 0 * kCols,
                   acc0.template to_vector<float>());
      aie::store_v(group_out + 1 * kCols,
                   acc1.template to_vector<float>());
      aie::store_v(group_out + 2 * kCols,
                   acc2.template to_vector<float>());
      aie::store_v(group_out + 3 * kCols,
                   acc3.template to_vector<float>());
      event1();
    }
  }

#elif MMUL_Q4_0_VARIANT == 14
  // FUSED_PAIR_64X16: two independent N-major 64x16 tiles.  A pair is joined
  // into one 32-lane row; a lone tile keeps only the low 16 lanes of the
  // 32-lane product.  Both use the scalar form of aie::mac, so no input
  // broadcast is built.
  static_assert(kRows == 64 && (kCols == 16 || kCols == 32),
                "fused_pair_64x16 needs a 64x16 or 64x32 shape");
  {
    constexpr int kPairCols = 16;
    constexpr int kTiles = kCols / kPairCols;
    constexpr int kBlockScaleBytes = kPairCols * 2;
    constexpr int kRowsBase = kBlocksPerRecord * kBlockScaleBytes;
    // A 16-column row needs 8 payload bytes, padded to a 16-byte record so
    // every 128-bit load is aligned.
    constexpr int kRowBytes = 16;
    constexpr int kTileBytes = kRowsBase + kRows * kRowBytes;
    const uint8_t* tile0 = packed;

    if constexpr (kTiles == 2) {
      const uint8_t* tile1 = packed + kTileBytes;
      for (int group = 0; group < kRowGroups; ++group) {
        event0();
        aie::accum<accfloat, 32> acc0(aie::zeros<float, 32>());
        aie::accum<accfloat, 32> acc1(aie::zeros<float, 32>());
        aie::accum<accfloat, 32> acc2(aie::zeros<float, 32>());
        aie::accum<accfloat, 32> acc3(aie::zeros<float, 32>());

        for (int block = 0; block < kBlocksPerRecord; ++block) {
          aie::vector<bfloat16, 32> hi;
          aie::vector<bfloat16, 32> lo;
          split_fp16_exact<32>(
              aie::concat(aie::load_v<32>(tile0 + block * kBlockScaleBytes),
                          aie::load_v<32>(tile1 + block * kBlockScaleBytes)),
              hi, lo);
#if SCALAR_LOOP
          aie::pipelined_loop<
            kBlockRows,
            aie::loop_options{SCALAR_PEEL_FRONT, SCALAR_PEEL_BACK,
                              SCALAR_PREAMBLE}>(
              kBlockRows, [&](auto idx) __aie_inline {
                const int k_row =
                    block * kBlockRows + static_cast<int>(idx);
                const uint8_t* row0 =
                    tile0 + kRowsBase + k_row * kRowBytes;
                const uint8_t* row1 =
                    tile1 + kRowsBase + k_row * kRowBytes;
                const auto bytes = aie::filter_even(
                    aie::concat(aie::load_v<16>(row0),
                                aie::load_v<16>(row1)),
                    8);
                const auto quant = bytes.template cast_to<int4>();
                const auto quant_float =
                    aie::to_float<bfloat16>(quant, 0);
                auto values = aie::mul(quant_float, hi);
                values = aie::mac(values, quant_float, lo);
                const auto weights =
                    values.template to_vector<bfloat16>();
                acc0 = aie::mac(acc0, weights,
                                *scalar_input(inputs, group, k_row, 0));
                acc1 = aie::mac(acc1, weights,
                                *scalar_input(inputs, group, k_row, 1));
                acc2 = aie::mac(acc2, weights,
                                *scalar_input(inputs, group, k_row, 2));
                acc3 = aie::mac(acc3, weights,
                                *scalar_input(inputs, group, k_row, 3));
              });
#else
#pragma unroll
          for (int k = 0; k < kBlockRows; ++k) {
            const int k_row = block * kBlockRows + k;
            const uint8_t* row0 = tile0 + kRowsBase + k_row * kRowBytes;
            const uint8_t* row1 = tile1 + kRowsBase + k_row * kRowBytes;
            // A K row is 8 bytes; load 16 and keep the low half of each tile.
            const auto bytes = aie::filter_even(
                aie::concat(aie::load_v<16>(row0), aie::load_v<16>(row1)), 8);
            const auto quant = bytes.template cast_to<int4>();
            const auto quant_float = aie::to_float<bfloat16>(quant, 0);
            auto values = aie::mul(quant_float, hi);
            values = aie::mac(values, quant_float, lo);
            const auto weights = values.template to_vector<bfloat16>();
            acc0 = aie::mac(acc0, weights,
                            *scalar_input(inputs, group, k_row, 0));
            acc1 = aie::mac(acc1, weights,
                            *scalar_input(inputs, group, k_row, 1));
            acc2 = aie::mac(acc2, weights,
                            *scalar_input(inputs, group, k_row, 2));
            acc3 = aie::mac(acc3, weights,
                            *scalar_input(inputs, group, k_row, 3));
          }
#endif
        }

        float* group_out = outputs + group * kGroupRows * kCols;
        aie::store_v(group_out + 0 * kCols,
                     acc0.template to_vector<float>());
        aie::store_v(group_out + 1 * kCols,
                     acc1.template to_vector<float>());
        aie::store_v(group_out + 2 * kCols,
                     acc2.template to_vector<float>());
        aie::store_v(group_out + 3 * kCols,
                     acc3.template to_vector<float>());
        event1();
      }
    } else {
      for (int group = 0; group < kRowGroups; ++group) {
        event0();
        aie::accum<accfloat, 32> acc0(aie::zeros<float, 32>());
        aie::accum<accfloat, 32> acc1(aie::zeros<float, 32>());
        aie::accum<accfloat, 32> acc2(aie::zeros<float, 32>());
        aie::accum<accfloat, 32> acc3(aie::zeros<float, 32>());

        for (int block = 0; block < kBlocksPerRecord; ++block) {
          aie::vector<bfloat16, 16> hi16;
          aie::vector<bfloat16, 16> lo16;
          split_fp16_exact<16>(
              aie::load_v<32>(tile0 + block * kBlockScaleBytes), hi16, lo16);
          // Only the low 16 lanes of the 32-lane product are stored.
          const auto hi = aie::concat(hi16, hi16);
          const auto lo = aie::concat(lo16, lo16);
#if SCALAR_LOOP
          aie::pipelined_loop<
            kBlockRows,
            aie::loop_options{SCALAR_PEEL_FRONT, SCALAR_PEEL_BACK,
                              SCALAR_PREAMBLE}>(
              kBlockRows, [&](auto idx) __aie_inline {
                const int k_row =
                    block * kBlockRows + static_cast<int>(idx);
                const uint8_t* row =
                    tile0 + kRowsBase + k_row * kRowBytes;
                const auto quant =
                    aie::load_v<16>(row).template cast_to<int4>();
                const auto quant_float =
                    aie::to_float<bfloat16>(quant, 0);
                auto values = aie::mul(quant_float, hi);
                values = aie::mac(values, quant_float, lo);
                const auto weights =
                    values.template to_vector<bfloat16>();
                acc0 = aie::mac(acc0, weights,
                                *scalar_input(inputs, group, k_row, 0));
                acc1 = aie::mac(acc1, weights,
                                *scalar_input(inputs, group, k_row, 1));
                acc2 = aie::mac(acc2, weights,
                                *scalar_input(inputs, group, k_row, 2));
                acc3 = aie::mac(acc3, weights,
                                *scalar_input(inputs, group, k_row, 3));
              });
#else
#pragma unroll
          for (int k = 0; k < kBlockRows; ++k) {
            const int k_row = block * kBlockRows + k;
            const uint8_t* row = tile0 + kRowsBase + k_row * kRowBytes;
            const auto quant = aie::load_v<16>(row).template cast_to<int4>();
            const auto quant_float = aie::to_float<bfloat16>(quant, 0);
            auto values = aie::mul(quant_float, hi);
            values = aie::mac(values, quant_float, lo);
            const auto weights = values.template to_vector<bfloat16>();
            acc0 = aie::mac(acc0, weights,
                            *scalar_input(inputs, group, k_row, 0));
            acc1 = aie::mac(acc1, weights,
                            *scalar_input(inputs, group, k_row, 1));
            acc2 = aie::mac(acc2, weights,
                            *scalar_input(inputs, group, k_row, 2));
            acc3 = aie::mac(acc3, weights,
                            *scalar_input(inputs, group, k_row, 3));
          }
#endif
        }

        float* group_out = outputs + group * kGroupRows * kCols;
        aie::store_v(group_out + 0 * kCols,
                     acc0.template to_vector<float>().template extract<16>(0));
        aie::store_v(group_out + 1 * kCols,
                     acc1.template to_vector<float>().template extract<16>(0));
        aie::store_v(group_out + 2 * kCols,
                     acc2.template to_vector<float>().template extract<16>(0));
        aie::store_v(group_out + 3 * kCols,
                     acc3.template to_vector<float>().template extract<16>(0));
        event1();
      }
    }
  }

#else
#error "unknown MMUL_Q4_0_VARIANT"
#endif

#if MMUL_Q4_0_VARIANT < 2
  event1();
#endif
  // End with an empty pair so the closing event of the last real interval is
  // not the final packet in the stream.
  event0();
  event1();
}
