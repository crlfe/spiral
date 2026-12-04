#include "program.h"

#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif
#include <vector>

#include "design_meta.h"
#include "generate_txn.h"
#include "generate_txn_prenorm.h"
#include "quants/q4_0/repack.h"
#include "quants/q6_k/repack.h"
#include "txn_concat.h"

namespace spiral {
namespace {

constexpr uint32_t kRunOpcode = 3;
constexpr int kRunTimeoutMs = 60000;

using RepackFn = int64_t (*)(const uint8_t*, int64_t, uint8_t*, int64_t,
                             int64_t, int64_t);
using PackedBytesFn = int64_t (*)(int64_t, int64_t);

constexpr int32_t kInputParts = 4;
constexpr int32_t kWeightParts = 2;
constexpr int32_t kMaxChainOps = 4;
constexpr size_t kConfigObjectBytes = design::kInputGroupElems * sizeof(uint16_t);
constexpr size_t kChainConfigBytes = kMaxChainOps * kConfigObjectBytes;

bool is_diagnostic_mode(int32_t format) {
  return format == design::kModeFifo || format == design::kModeRawCheck ||
         format == design::kModeTileCheck;
}

void split_parts(int32_t total, int32_t parts, int32_t* out,
                 int32_t& padded) {
  padded = std::max(total, parts);
  const int32_t base = padded / parts;
  const int32_t extra = padded % parts;
  for (int32_t i = 0; i < parts; ++i) {
    out[i] = base + (i < extra ? 1 : 0);
  }
}

size_t align_up(size_t value, size_t align) {
  return (value + align - 1) / align * align;
}

size_t max_instruction_words() {
  int32_t input_parts[kInputParts] = {};
  int32_t weight_parts[kWeightParts] = {};
  int32_t input_padded = 0;
  int32_t weight_padded = 0;
  split_parts(design::kMaxInputGroups, kInputParts, input_parts,
              input_padded);
  split_parts(design::kMaxWeightBlocks, kWeightParts, weight_parts,
              weight_padded);
  auto normal = generate_txn_main_sequence(
      input_parts[0], input_parts[1], input_parts[2], input_parts[3],
      weight_parts[0], weight_parts[1],
      design::kMaxWeightBlocks * (design::kL2StreamBytes / 4));
  auto prenorm = generate_txn_main_prenorm_sequence(
      input_parts[0], input_parts[1], input_parts[2], input_parts[3],
      weight_parts[0], weight_parts[1],
      design::kMaxWeightBlocks * (design::kL2StreamBytes / 4));
  if (!normal.has_value() || !prenorm.has_value()) {
    throw std::runtime_error("transaction generation failed");
  }
  return std::max(normal->size(), prenorm->size()) * kMaxChainOps;
}

RepackFn repack_fn(int32_t format) {
  if (format == design::kFormatQ4_0) {
    return spiral::quants::q4_0::repack_weights;
  }
  return spiral::quants::q6_k::repack_weights;
}

PackedBytesFn packed_bytes_fn(int32_t format) {
  if (format == design::kFormatQ4_0) {
    return spiral::quants::q4_0::packed_bytes;
  }
  return spiral::quants::q6_k::packed_bytes;
}

int32_t tile_bytes(int32_t format) {
  return format == design::kFormatQ4_0
             ? spiral::quants::q4_0::kPackedRecordBytes * 2
             : spiral::quants::q6_k::kPackedTransportTileBytes;
}

int32_t tile_rows(int32_t format) {
  return format == design::kFormatQ4_0 ? design::kTileRowsQ4_0
                                       : design::kTileRowsQ6_K;
}

int32_t transport_bytes(int32_t format) {
  return format == design::kFormatQ4_0
             ? spiral::quants::q4_0::kPackedTransportTileBytes
             : spiral::quants::q6_k::kPackedTransportTileBytes;
}

// The canonical repack needs whole 256-row transport tiles. Q4_0 accepts a
// 64-row shape, so pad the raw tail with zero blocks before repacking; the
// extra K rows are zero weights and the live tile count stops before them.
std::vector<uint8_t> pad_raw_256(int32_t format, const uint8_t* raw,
                                 int64_t stride, int32_t rows, int32_t cols,
                                 int64_t& padded_stride) {
  padded_stride = stride;
  if (rows % design::kRowsStep == 0) {
    return {};
  }
  if (format != design::kFormatQ4_0) {
    throw std::invalid_argument(
        "only Q4_0 supports rows below a 256-row transport tile");
  }
  const int32_t host_rows =
      ((rows + design::kRowsStep - 1) / design::kRowsStep) *
      design::kRowsStep;
  const int32_t block_rows = spiral::quants::q4_0::kBlockRows;
  const int32_t block_bytes = spiral::quants::q4_0::kBlockBytes;
  const int64_t real_bytes =
      static_cast<int64_t>(rows / block_rows) * block_bytes;
  padded_stride =
      static_cast<int64_t>(host_rows / block_rows) * block_bytes;
  std::vector<uint8_t> padded(
      static_cast<size_t>(cols) * static_cast<size_t>(padded_stride), 0);
  for (int32_t col = 0; col < cols; ++col) {
    std::memcpy(padded.data() + static_cast<int64_t>(col) * padded_stride,
                raw + static_cast<int64_t>(col) * stride,
                static_cast<size_t>(real_bytes));
  }
  return padded;
}

uint16_t float_to_bf16_bits(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7fffu + lsb;
  return static_cast<uint16_t>(bits >> 16);
}

float bf16_bits_to_float(uint16_t bits) {
  const uint32_t wide = static_cast<uint32_t>(bits) << 16;
  float value;
  std::memcpy(&value, &wide, sizeof(value));
  return value;
}

void write_config(uint32_t* buf, int32_t format, int32_t tile_bytes,
                  int32_t rows_steps, int32_t cols_bands,
                  int32_t weights_blocks, int32_t total_tiles,
                  int32_t tile_rows, int32_t row_tiles,
                  int32_t input_pad, int32_t weight_pad, float soft_cap,
                  int32_t epilogue, bool prenorm, float prenorm_eps,
                  float prenorm_inv_k) {
  std::memset(buf, 0, design::kConfigLen * sizeof(uint32_t));
  buf[design::kCfgFormat] = static_cast<uint32_t>(format);
  buf[design::kCfgTileBytes] = static_cast<uint32_t>(tile_bytes);
  buf[design::kCfgRowsSteps] = static_cast<uint32_t>(rows_steps);
  buf[design::kCfgColsBands] = static_cast<uint32_t>(cols_bands);
  buf[design::kCfgWeightsBlocks] = static_cast<uint32_t>(weights_blocks);
  buf[design::kCfgTotalTiles] = static_cast<uint32_t>(total_tiles);
  buf[design::kCfgTileRows] = static_cast<uint32_t>(tile_rows);
  buf[design::kCfgRowTiles] = static_cast<uint32_t>(row_tiles);
  buf[design::kCfgInputPad] = static_cast<uint32_t>(input_pad);
  buf[design::kCfgWeightPad] = static_cast<uint32_t>(weight_pad);
  buf[design::kCfgEpilogue] = static_cast<uint32_t>(epilogue);
  buf[design::kCfgPrenorm] = prenorm ? 1u : 0u;
  uint32_t eps_bits = 0;
  uint32_t inv_k_bits = 0;
  std::memcpy(&eps_bits, &prenorm_eps, sizeof(eps_bits));
  std::memcpy(&inv_k_bits, &prenorm_inv_k, sizeof(inv_k_bits));
  buf[design::kCfgPrenormEps] = eps_bits;
  buf[design::kCfgPrenormInvK] = inv_k_bits;
  if (soft_cap != 0.0f) {
    const uint16_t cap_hi = float_to_bf16_bits(soft_cap);
    const uint16_t cap_lo = float_to_bf16_bits(
        soft_cap - bf16_bits_to_float(cap_hi));
    const float inv = 1.0f / soft_cap;
    const uint16_t inv_hi = float_to_bf16_bits(inv);
    const uint16_t inv_lo = float_to_bf16_bits(inv - bf16_bits_to_float(inv_hi));
    buf[design::kCfgSoftCapHiLo] =
        static_cast<uint32_t>(cap_hi) |
        (static_cast<uint32_t>(cap_lo) << 16);
    buf[design::kCfgSoftInvHiLo] =
        static_cast<uint32_t>(inv_hi) |
        (static_cast<uint32_t>(inv_lo) << 16);
  }
}

// Copy repacked transport tiles into the block-major host layout:
// [group][block][compute][L1]. Q4_0 takes one 64-row record pair from each
// 256-row transport tile; Q6_K streams the whole transport tile.
void fill_weights(uint8_t* dst, const uint8_t* packed, int32_t format,
                  int32_t row_tiles, int32_t cols_bands, int32_t tile_bytes,
                  int32_t group_bytes) {
  const int64_t cols_pairs =
      static_cast<int64_t>(cols_bands) * design::kBandCols /
      design::kColsTile;
  const int32_t tiles_per_band = design::kBandCols / design::kColsTile;
  const int32_t steps_per_tile = design::kRowsStep / tile_rows(format);
  const int32_t tbytes =
      format == design::kFormatQ4_0 ? transport_bytes(format) : tile_bytes;
  const int32_t record =
      format == design::kFormatQ4_0
          ? spiral::quants::q4_0::kPackedRecordBytes
          : tbytes;
  for (int32_t g = 0; g < design::kGroups; ++g) {
    for (int32_t c = 0; c < design::kComputesPerGroup; ++c) {
      for (int32_t row = 0; row < row_tiles; ++row) {
        for (int32_t band = 0; band < cols_bands; ++band) {
          const int64_t col_pair =
              band * tiles_per_band + g * design::kComputesPerGroup + c;
          const int64_t source =
              static_cast<int64_t>(row / steps_per_tile) * cols_pairs +
              col_pair;
          const int64_t stream_offset =
              static_cast<int64_t>(row * cols_bands + band) * tile_bytes;
          const uint8_t* src = packed + source * tbytes;
          if (steps_per_tile > 1) {
            const int32_t local = row % steps_per_tile;
            // First record of the pair, then the second 8-column half.
            for (int32_t half = 0; half < 2; ++half) {
              const uint8_t* record_src =
                  src + (half * steps_per_tile + local) * record;
              const int64_t offset =
                  stream_offset + half * static_cast<int64_t>(record);
              for (int64_t copied = 0; copied < record;) {
                const int64_t block =
                    (offset + copied) / design::kL1StreamBytes;
                const int64_t within =
                    (offset + copied) % design::kL1StreamBytes;
                const int64_t count = std::min<int64_t>(
                    record - copied,
                    static_cast<int64_t>(design::kL1StreamBytes) - within);
                uint8_t* out = dst + static_cast<int64_t>(g) * group_bytes +
                               block * design::kL2StreamBytes +
                               c * design::kL1StreamBytes + within;
                std::memcpy(out, record_src + copied, count);
                copied += count;
              }
            }
            continue;
          }
          for (int64_t copied = 0; copied < tile_bytes;) {
            const int64_t block = (stream_offset + copied) /
                                  design::kL1StreamBytes;
            const int64_t within = (stream_offset + copied) %
                                   design::kL1StreamBytes;
            const int64_t count = std::min<int64_t>(
                tile_bytes - copied,
                static_cast<int64_t>(design::kL1StreamBytes) - within);
            uint8_t* out = dst + static_cast<int64_t>(g) * group_bytes +
                           block * design::kL2StreamBytes +
                           c * design::kL1StreamBytes + within;
            std::memcpy(out, src + copied, count);
            copied += count;
          }
        }
      }
    }
  }
}

// Pack [inputs_vecs][weights_rows] bfloat16 bits into one object per row group.
void fill_inputs(uint32_t* buf, int32_t rows_steps, int32_t weights_rows,
                 const uint16_t* inputs) {
  auto* objects = reinterpret_cast<uint16_t*>(buf);
  constexpr int32_t kColsPerChunk = 8;
  for (int32_t row = 0; row < rows_steps; ++row) {
    const int32_t group = row / design::kInputGroupRows;
    const int32_t within = row % design::kInputGroupRows;
    uint16_t* dst = objects + group * design::kInputGroupElems +
                    within * design::kInputElems;
    for (int32_t chunk = 0; chunk < design::kRowsStep / kColsPerChunk;
         ++chunk) {
      for (int32_t vec = 0; vec < design::kInputsVecs; ++vec) {
        const int64_t base =
            static_cast<int64_t>(vec) * weights_rows +
            row * design::kRowsStep + chunk * kColsPerChunk;
        uint16_t* chunk_dst =
            dst + chunk * design::kInputsVecs * kColsPerChunk +
            vec * kColsPerChunk;
        const int64_t live = std::max<int64_t>(
            0, std::min<int64_t>(kColsPerChunk,
                                 weights_rows - (row * design::kRowsStep +
                                                 chunk * kColsPerChunk)));
        if (live > 0) {
          std::memcpy(chunk_dst, inputs + base,
                      static_cast<size_t>(live) * sizeof(uint16_t));
        }
        if (live < kColsPerChunk) {
          std::memset(chunk_dst + live, 0,
                      (kColsPerChunk - live) * sizeof(uint16_t));
        }
      }
    }
  }
}

// Convert the device [N/8][vec][8] chain layout to the host API's
// [inputs_vecs][outputs_cols] matrix.
void unpack_outputs(const uint16_t* raw, uint16_t* outputs, int32_t cols_bands,
                    int32_t outputs_cols, int32_t outputs_col_offset) {
  constexpr int32_t kHalfCols = design::kColsTile / 2;
  constexpr int32_t kBlockElems = design::kInputsVecs * kHalfCols;
  constexpr int32_t kBlocksPerBand = design::kBandCols / kHalfCols;
  constexpr int32_t kBlocksPerCompute = design::kColsTile / kHalfCols;
  constexpr int32_t kBlocksPerGroup =
      design::kComputesPerGroup * kBlocksPerCompute;
  for (int32_t g = 0; g < design::kGroups; ++g) {
    for (int32_t c = 0; c < design::kComputesPerGroup; ++c) {
      for (int32_t band = 0; band < cols_bands; ++band) {
        const int32_t col_base =
            band * design::kBandCols +
            (g * design::kComputesPerGroup + c) * design::kColsTile;
        for (int32_t half = 0; half < 2; ++half) {
          const int32_t block = band * kBlocksPerBand +
                                g * kBlocksPerGroup +
                                c * kBlocksPerCompute + half;
          const int32_t raw_base = block * kBlockElems;
          const int32_t half_base = half * kHalfCols;
          for (int32_t vec = 0; vec < design::kInputsVecs; ++vec) {
            const int64_t out_index =
                static_cast<int64_t>(vec) * outputs_cols +
                outputs_col_offset + col_base + half_base;
            std::memcpy(outputs + out_index,
                        raw + raw_base + vec * kHalfCols,
                        static_cast<size_t>(kHalfCols) * sizeof(uint16_t));
          }
        }
      }
    }
  }
}

int32_t shape_tile_bytes(const MatmulShape& shape) {
  if (is_diagnostic_mode(shape.format)) {
    if (design::kProduction) {
      throw std::invalid_argument(
          "diagnostic modes are disabled in the production build");
    }
    if (shape.tile_bytes <= 0 ||
        shape.tile_bytes > design::kL1StreamBytes) {
      throw std::invalid_argument(
          "probe tile_bytes must fit one L1 block");
    }
    return shape.tile_bytes;
  }
  if (shape.format == design::kFormatQ4_0 ||
      shape.format == design::kFormatQ6K) {
    return tile_bytes(shape.format);
  }
  throw std::invalid_argument("unknown format or diagnostic mode");
}

void check_shape(const MatmulShape& shape, int32_t& rows_steps,
                 int32_t& row_tiles, int32_t& cols_bands,
                 int32_t& total_tiles, int32_t& weights_blocks) {
  const int32_t block_bytes = shape_tile_bytes(shape);
  const int32_t trows = tile_rows(shape.format);
  if (shape.inputs_vecs != design::kInputsVecs) {
    throw std::invalid_argument("inputs_vecs does not match the design");
  }
  if (shape.weights_rows <= 0 ||
      shape.weights_rows % trows != 0) {
    throw std::invalid_argument(
        "weights_rows must be a positive multiple of the tile rows");
  }
  if (shape.weights_cols <= 0 ||
      shape.weights_cols % design::kBandCols != 0) {
    throw std::invalid_argument("weights_cols must be a positive multiple of 512");
  }
  rows_steps =
      (shape.weights_rows + design::kRowsStep - 1) / design::kRowsStep;
  row_tiles = shape.weights_rows / trows;
  cols_bands = shape.weights_cols / design::kBandCols;
  if (rows_steps > design::kMaxRowsSteps) {
    throw std::invalid_argument("weights_rows exceeds the design limit");
  }
  if (cols_bands > design::kMaxBandsPerChunk) {
    throw std::invalid_argument("weights_cols exceeds one band chunk");
  }
  total_tiles = row_tiles * cols_bands;
  if (total_tiles > design::kMaxTotalTiles) {
    throw std::invalid_argument("call needs too many input objects");
  }
  const int64_t bytes =
      static_cast<int64_t>(total_tiles) * block_bytes;
  weights_blocks = static_cast<int32_t>(
      (bytes + design::kL1StreamBytes - 1) / design::kL1StreamBytes);
  if (weights_blocks > design::kMaxWeightBlocks) {
    throw std::invalid_argument("call needs too many weight blocks");
  }
}

}  // namespace

using Clock = std::chrono::steady_clock;

double elapsed_us(Clock::time_point start) {
  return std::chrono::duration<double, std::micro>(Clock::now() - start)
      .count();
}

double now_us() {
  return std::chrono::duration<double, std::micro>(
             Clock::now().time_since_epoch())
      .count();
}

struct LoadedDevice {
  xrt::device device;
  xrt::xclbin xclbin;

  LoadedDevice() : device(0), xclbin(std::string("aie.xclbin")) {
    device.register_xclbin(xclbin);
  }
};

struct Program::Impl {
  size_t instr_words;
  uint64_t next_weight_id = 1;
  uint64_t last_weight_id = 0;
  LoadedDevice loaded;
  xrt::hw_context context;
  xrt::kernel kernel;
  // One independent set of BOs and a run object per in-flight call.  Keeping
  // several lets the caller start the next call before waiting on the previous
  // one, which hides the launch/pipeline-fill delay.
  std::vector<xrt::run> runs;
  std::vector<xrt::bo> instrs;
  std::vector<xrt::bo> inputs;
  std::vector<xrt::bo> configs;
  std::vector<xrt::bo> outputs;
  std::vector<bool> busy;
  int32_t next_slot = 0;
  int32_t outstanding = 0;
  int32_t max_outstanding = 0;
  xrt::bo weights;
  // Held for the lifetime of the Program.  Writing 0 asks the kernel for the
  // lowest permitted CPU DMA latency, which keeps the CPU out of deep idle
  // states while we are waiting on the NPU.
  int dma_latency_fd = -1;

  ~Impl() {
#if defined(__linux__)
    if (dma_latency_fd >= 0) {
      ::close(dma_latency_fd);
      dma_latency_fd = -1;
    }
#endif
  }

  Impl()
      : instr_words(max_instruction_words()),
        loaded(),
        context(loaded.device, loaded.xclbin.get_uuid(),
                xrt::hw_context::access_mode::exclusive),
        kernel(context, "MLIR_AIE"),
        weights(loaded.device, design::kWeightWords * sizeof(uint32_t),
                xrt::bo::flags::host_only, kernel.group_id(3)) {
    int32_t depth = 2;
    if (const char* env = std::getenv("SPIRAL_PIPELINE_SLOTS")) {
      const int32_t configured = std::atoi(env);
      if (configured > 0) {
        depth = std::min(configured, 8);
      }
    }
    runs.reserve(depth);
    instrs.reserve(depth);
    inputs.reserve(depth);
    configs.reserve(depth);
    outputs.reserve(depth);
    for (int32_t i = 0; i < depth; ++i) {
      runs.emplace_back(kernel);
      instrs.emplace_back(loaded.device, instr_words * sizeof(uint32_t),
                          xrt::bo::flags::cacheable, kernel.group_id(1));
      inputs.emplace_back(loaded.device, design::kInputWords * sizeof(uint32_t),
                          xrt::bo::flags::host_only, kernel.group_id(4));
      configs.emplace_back(loaded.device, kChainConfigBytes,
                           xrt::bo::flags::host_only, kernel.group_id(5));
      outputs.emplace_back(loaded.device,
                           design::kMaxOutputElems * sizeof(uint16_t),
                           xrt::bo::flags::host_only, kernel.group_id(6));
    }
    busy.assign(static_cast<size_t>(depth), false);
#if defined(__linux__)
    // PM QoS is opt-in: keeping the CPU out of deep idle helps prompt
    // submission but costs decode, so the default leaves the node alone.
    const char* enable = std::getenv("SPIRAL_DMA_LATENCY");
    if (enable != nullptr && *enable != '\0' &&
        std::strcmp(enable, "0") != 0) {
      const char* latency_path = std::getenv("SPIRAL_DMA_LATENCY_PATH");
      if (latency_path == nullptr || *latency_path == '\0') {
        latency_path = "/dev/cpu_dma_latency";
      }
      dma_latency_fd = ::open(latency_path, O_WRONLY);
      if (dma_latency_fd < 0) {
        throw std::runtime_error(
            std::string("SPIRAL_DMA_LATENCY: cannot open ") + latency_path +
            ": " + std::strerror(errno));
      }
      const uint32_t zero = 0;
      if (::write(dma_latency_fd, &zero, sizeof(zero)) !=
          static_cast<ssize_t>(sizeof(zero))) {
        const std::string error = std::strerror(errno);
        ::close(dma_latency_fd);
        dma_latency_fd = -1;
        throw std::runtime_error(std::string("SPIRAL_DMA_LATENCY: write ") +
                                 latency_path + " failed: " + error);
      }
    }
#endif
  }
};

struct PreparedWeights::Impl {
  const Program* owner = nullptr;
  uint64_t id = 0;
  MatmulShape shape;
  int32_t rows_steps = 0;
  int32_t row_tiles = 0;
  int32_t cols_bands = 0;
  int32_t total_tiles = 0;
  int32_t weights_blocks = 0;
  int32_t tile_bytes = 0;
  int32_t input_pad = 0;
  int32_t weight_pad = 0;
  int32_t group_bytes = 0;
  int32_t segments = 1;
  bool equal_segments = true;
  bool prenorm = false;
  int32_t prenorm_k = 0;
  float prenorm_eps = 0.0f;
  std::vector<uint16_t> prenorm_weight;
  size_t bo_bytes = 0;
  std::shared_ptr<xrt::bo> weights_bo;
  std::vector<uint8_t> weights;
  std::vector<uint32_t> txn;
};

PreparedWeights::PreparedWeights() = default;
PreparedWeights::~PreparedWeights() = default;
PreparedWeights::PreparedWeights(PreparedWeights&&) noexcept = default;
PreparedWeights& PreparedWeights::operator=(PreparedWeights&&) noexcept =
    default;

struct PreparedChain::Impl {
  const Program* owner = nullptr;
  std::vector<MatmulShape> shapes;
  int32_t rows_steps = 0;
  int32_t input_pad = 0;
  int32_t weights_rows = 0;
  int32_t final_cols_bands = 0;
  int32_t final_cols = 0;
  std::vector<uint32_t> txn;
  std::shared_ptr<xrt::bo> weights_bo;
  std::vector<uint8_t> configs;
};

PreparedChain::PreparedChain() = default;
PreparedChain::~PreparedChain() = default;
PreparedChain::PreparedChain(PreparedChain&&) noexcept = default;
PreparedChain& PreparedChain::operator=(PreparedChain&&) noexcept = default;

Program::Program() : impl_(std::make_unique<Impl>()) {}
Program::~Program() = default;
Program::Program(Program&&) noexcept = default;
Program& Program::operator=(Program&&) noexcept = default;

void validate_prenorm_spec(const MatmulShape& shape) {
  if (!design::kPrenormAvailable) {
    throw std::invalid_argument(
        "the diagnostic build does not link the RMS-norm prelude");
  }
  const int32_t k = shape.weights_rows;
  if (shape.prenorm_spec.weight == nullptr || shape.prenorm_spec.k != k ||
      k <= 0 || k % 256 != 0 ||
      design::kPrenormWeightOffset + 2 * k * 2 >
          design::kInputGroupElems * 2) {
    throw std::invalid_argument(
        "prenorm weight must match weights_rows, be a multiple of 256 and fit "
        "the config object");
  }
}

void convert_prenorm_weight(int32_t k, const float* weight,
                            std::vector<uint16_t>& out) {
  out.resize(static_cast<size_t>(2) * k);
  for (int32_t chunk = 0; chunk < k / 8; ++chunk) {
    for (int32_t i = 0; i < 8; ++i) {
      const float value = weight[chunk * 8 + i];
      const uint16_t hi = float_to_bf16_bits(value);
      const uint16_t lo = float_to_bf16_bits(value - bf16_bits_to_float(hi));
      out[chunk * 16 + i] = hi;
      out[chunk * 16 + 8 + i] = lo;
    }
  }
}

PreparedWeights Program::prepare(const MatmulShape& shape,
                                 const uint8_t* raw_weights,
                                 int64_t raw_stride,
                                 int32_t weights_col_offset) {
  const bool probe = is_diagnostic_mode(shape.format);
  if (!probe && raw_weights == nullptr) {
    throw std::invalid_argument("null weight buffer");
  }
  if (!probe && raw_stride <= 0) {
    throw std::invalid_argument("raw_stride must be positive");
  }
  if (weights_col_offset < 0 ||
      weights_col_offset % design::kBandCols != 0) {
    throw std::invalid_argument(
        "weights_col_offset must be a non-negative multiple of 512");
  }

  int32_t rows_steps = 0;
  int32_t row_tiles = 0;
  int32_t cols_bands = 0;
  int32_t total_tiles = 0;
  int32_t weights_blocks = 0;
  check_shape(shape, rows_steps, row_tiles, cols_bands, total_tiles,
              weights_blocks);

  std::vector<uint8_t> packed;
  if (!probe) {
    const uint8_t* chunk =
        raw_weights + static_cast<int64_t>(weights_col_offset) * raw_stride;
    int64_t src_stride = raw_stride;
    int32_t src_rows = shape.weights_rows;
    std::vector<uint8_t> padded =
        pad_raw_256(shape.format, chunk, raw_stride, shape.weights_rows,
                    shape.weights_cols, src_stride);
    if (!padded.empty()) {
      chunk = padded.data();
      src_rows = (shape.weights_rows + design::kRowsStep - 1) /
                 design::kRowsStep * design::kRowsStep;
    }
    const int64_t packed_size =
        packed_bytes_fn(shape.format)(src_rows, shape.weights_cols);
    if (packed_size <= 0) {
      throw std::invalid_argument("unsupported weight shape");
    }
    packed.resize(packed_size);
    const int64_t written =
        repack_fn(shape.format)(chunk, src_stride, packed.data(),
                                packed.size(), src_rows,
                                shape.weights_cols);
    if (written != packed_size) {
      throw std::runtime_error("weight repack failed");
    }
  }

  return prepare_packed(shape, std::move(packed));
}

PreparedWeights Program::prepare(const MatmulShape& shape,
                                 const WeightSegment* segments,
                                 int32_t segment_count) {
  if (segments == nullptr || segment_count <= 0) {
    throw std::invalid_argument("at least one weight segment is required");
  }
  if (shape.format != design::kFormatQ4_0 &&
      shape.format != design::kFormatQ6K) {
    throw std::invalid_argument(
        "combined weights require Q4_0 or Q6_K");
  }
  int32_t total_cols = 0;
  for (int32_t i = 0; i < segment_count; ++i) {
    const auto& seg = segments[i];
    if (seg.raw_weights == nullptr || seg.raw_stride <= 0 ||
        seg.weights_cols <= 0 || seg.weights_cols % 16 != 0) {
      throw std::invalid_argument("invalid weight segment");
    }
    if (seg.weights_col_offset < 0 ||
        seg.weights_col_offset % design::kBandCols != 0) {
      throw std::invalid_argument(
          "segment weights_col_offset must be a non-negative multiple of 512");
    }
    total_cols += seg.weights_cols;
  }
  if (total_cols != shape.weights_cols) {
    throw std::invalid_argument(
        "segment column count does not match shape.weights_cols");
  }

  const int32_t transport = transport_bytes(shape.format);
  const int64_t rows_tiles =
      (shape.weights_rows + design::kRowsStep - 1) / design::kRowsStep;
  const int32_t total_pairs = shape.weights_cols / design::kColsTile;
  std::vector<uint8_t> combined(
      static_cast<size_t>(rows_tiles) * total_pairs * transport);
  int32_t pair_offset = 0;
  for (int32_t i = 0; i < segment_count; ++i) {
    const auto& seg = segments[i];
    const uint8_t* chunk =
        seg.raw_weights +
        static_cast<int64_t>(seg.weights_col_offset) * seg.raw_stride;
    int64_t src_stride = seg.raw_stride;
    int32_t src_rows = shape.weights_rows;
    std::vector<uint8_t> padded =
        pad_raw_256(shape.format, chunk, seg.raw_stride, shape.weights_rows,
                    seg.weights_cols, src_stride);
    if (!padded.empty()) {
      chunk = padded.data();
      src_rows = (shape.weights_rows + design::kRowsStep - 1) /
                 design::kRowsStep * design::kRowsStep;
    }
    const int64_t seg_size =
        packed_bytes_fn(shape.format)(src_rows, seg.weights_cols);
    if (seg_size <= 0) {
      throw std::invalid_argument("unsupported segment weight shape");
    }
    std::vector<uint8_t> packed(static_cast<size_t>(seg_size));
    const int64_t written =
        repack_fn(shape.format)(chunk, src_stride, packed.data(),
                                seg_size, src_rows, seg.weights_cols);
    if (written != seg_size) {
      throw std::runtime_error("segment weight repack failed");
    }
    const int32_t seg_pairs = seg.weights_cols / design::kColsTile;
    for (int64_t row_tile = 0; row_tile < rows_tiles; ++row_tile) {
      const uint8_t* src =
          packed.data() +
          static_cast<size_t>(row_tile) * seg_pairs * transport;
      uint8_t* dst =
          combined.data() +
          (static_cast<size_t>(row_tile) * total_pairs + pair_offset) *
              transport;
      std::memcpy(dst, src, static_cast<size_t>(seg_pairs) * transport);
    }
    pair_offset += seg_pairs;
  }
  PreparedWeights prepared =
      prepare_packed(shape, std::move(combined), segment_count);
  bool equal_segments = true;
  for (int32_t i = 1; i < segment_count; ++i) {
    equal_segments =
        equal_segments && segments[i].weights_cols == segments[0].weights_cols;
  }
  prepared.impl_->equal_segments = equal_segments;
  return prepared;
}

PreparedWeights Program::prepare_packed(const MatmulShape& shape,
                                          std::vector<uint8_t> packed,
                                          int32_t segment_count) {
  int32_t rows_steps = 0;
  int32_t row_tiles = 0;
  int32_t cols_bands = 0;
  int32_t total_tiles = 0;
  int32_t weights_blocks = 0;
  check_shape(shape, rows_steps, row_tiles, cols_bands, total_tiles,
              weights_blocks);
  const int32_t bytes = shape_tile_bytes(shape);
  const bool probe = is_diagnostic_mode(shape.format);

  PreparedWeights prepared;
  prepared.impl_ = std::make_unique<PreparedWeights::Impl>();
  auto& impl = *prepared.impl_;
  impl.owner = this;
  impl.id = impl_->next_weight_id++;
  impl.shape = shape;
  impl.prenorm = shape.prenorm;
  if (shape.prenorm) {
    validate_prenorm_spec(shape);
    impl.prenorm_k = shape.weights_rows;
    impl.prenorm_eps = shape.prenorm_spec.eps;
    convert_prenorm_weight(shape.weights_rows, shape.prenorm_spec.weight,
                           impl.prenorm_weight);
  }
  impl.rows_steps = rows_steps;
  impl.row_tiles = row_tiles;
  impl.cols_bands = cols_bands;
  impl.total_tiles = total_tiles;
  impl.weights_blocks = weights_blocks;
  impl.tile_bytes = bytes;
  impl.segments = segment_count;
  impl.group_bytes = weights_blocks * design::kL2StreamBytes;
  impl.weights.assign(
      design::kGroups * static_cast<size_t>(impl.group_bytes), 0);
  if (!probe) {
    fill_weights(impl.weights.data(), packed.data(), shape.format, row_tiles,
                 cols_bands, bytes, impl.group_bytes);
  }

  int32_t input_parts[kInputParts] = {};
  int32_t weight_parts[kWeightParts] = {};
  int32_t input_padded = 0;
  int32_t weight_padded = 0;
  const int32_t input_groups =
      (rows_steps + design::kInputGroupRows - 1) /
      design::kInputGroupRows;
  split_parts(input_groups, kInputParts, input_parts, input_padded);
  split_parts(weights_blocks, kWeightParts, weight_parts, weight_padded);
  impl.input_pad = input_padded - input_groups;
  impl.weight_pad = weight_padded - weights_blocks;

  const int32_t group_stride_words =
      weights_blocks * (design::kL2StreamBytes / 4);
  std::optional<std::vector<uint32_t>> sequence;
  if (shape.prenorm) {
    sequence = generate_txn_main_prenorm_sequence(
        input_parts[0], input_parts[1], input_parts[2], input_parts[3],
        weight_parts[0], weight_parts[1], group_stride_words);
  } else {
    sequence = generate_txn_main_sequence(
        input_parts[0], input_parts[1], input_parts[2], input_parts[3],
        weight_parts[0], weight_parts[1], group_stride_words);
  }
  if (!sequence.has_value()) {
    throw std::runtime_error("transaction generation failed");
  }
  impl.txn = std::move(*sequence);

  // Resident compact weight buffer.  The transaction above uses a group
  // stride of weights_blocks * L2.  The device prefetches the next L2 block
  // while streaming, including past the final block of the last group, so
  // leave one zeroed block of mapped guard space; without it the over-read
  // raises AMD-Vi IO_PAGE_FAULTs and stalls the call.
  const size_t data_bytes =
      static_cast<size_t>(design::kGroups) * impl.group_bytes;
  const size_t bo_bytes = data_bytes + design::kL2StreamBytes;
  impl.bo_bytes = bo_bytes;
  impl.weights.resize(bo_bytes, 0);
  impl.weights_bo = std::make_shared<xrt::bo>(
      impl_->loaded.device, bo_bytes, xrt::bo::flags::host_only,
      impl_->kernel.group_id(3));
  if (!impl.weights.empty()) {
    impl.weights_bo->write(impl.weights.data(), bo_bytes, 0);
    impl.weights_bo->sync(XCL_BO_SYNC_BO_TO_DEVICE);
  }
  impl.weights.clear();
  impl.weights.shrink_to_fit();
  return prepared;
}

PreparedWeights Program::prepare_prenorm(const PreparedWeights& base,
                                         const PrenormSpec& spec) {
  if (!impl_) {
    throw std::runtime_error("Program is not initialized");
  }
  if (!base.impl_) {
    throw std::invalid_argument("PreparedWeights is empty");
  }
  const auto& b = *base.impl_;
  if (b.owner != this) {
    throw std::invalid_argument(
        "PreparedWeights belongs to a different Program");
  }
  if (b.shape.prenorm) {
    throw std::invalid_argument("PreparedWeights already has a prelude");
  }
  MatmulShape shape = b.shape;
  shape.prenorm = true;
  shape.prenorm_spec = spec;
  validate_prenorm_spec(shape);

  PreparedWeights prepared;
  prepared.impl_ = std::make_unique<PreparedWeights::Impl>();
  auto& impl = *prepared.impl_;
  impl.owner = this;
  impl.id = impl_->next_weight_id++;
  impl.shape = shape;
  impl.rows_steps = b.rows_steps;
  impl.row_tiles = b.row_tiles;
  impl.cols_bands = b.cols_bands;
  impl.total_tiles = b.total_tiles;
  impl.weights_blocks = b.weights_blocks;
  impl.tile_bytes = b.tile_bytes;
  impl.input_pad = b.input_pad;
  impl.weight_pad = b.weight_pad;
  impl.group_bytes = b.group_bytes;
  impl.segments = b.segments;
  impl.equal_segments = b.equal_segments;
  impl.bo_bytes = b.bo_bytes;
  impl.weights_bo = b.weights_bo;
  impl.prenorm = true;
  impl.prenorm_k = spec.k;
  impl.prenorm_eps = spec.eps;
  convert_prenorm_weight(spec.k, spec.weight, impl.prenorm_weight);

  int32_t input_parts[kInputParts] = {};
  int32_t weight_parts[kWeightParts] = {};
  int32_t input_padded = 0;
  int32_t weight_padded = 0;
  const int32_t input_groups =
      (b.rows_steps + design::kInputGroupRows - 1) /
      design::kInputGroupRows;
  split_parts(input_groups, kInputParts, input_parts, input_padded);
  split_parts(b.weights_blocks, kWeightParts, weight_parts, weight_padded);
  if (input_padded - input_groups != b.input_pad ||
      weight_padded - b.weights_blocks != b.weight_pad) {
    throw std::runtime_error("prepared padding does not reproduce");
  }
  const int32_t group_stride_words =
      b.weights_blocks * (design::kL2StreamBytes / 4);
  auto sequence = generate_txn_main_prenorm_sequence(
      input_parts[0], input_parts[1], input_parts[2], input_parts[3],
      weight_parts[0], weight_parts[1], group_stride_words);
  if (!sequence.has_value()) {
    throw std::runtime_error("transaction generation failed");
  }
  impl.txn = std::move(*sequence);
  return prepared;
}

int32_t Program::pipeline_slots() const {
  return impl_ ? static_cast<int32_t>(impl_->runs.size()) : 1;
}

int32_t Program::max_outstanding() const {
  return impl_ ? impl_->max_outstanding : 0;
}

RunTicket Program::submit(const MatmulShape& shape,
                          const PreparedWeights& weights,
                          const uint16_t* inputs, uint16_t* outputs,
                          int32_t outputs_cols, int32_t outputs_col_offset) {
  if (!impl_) {
    throw std::runtime_error("Program is not initialized");
  }
  if (!weights.impl_) {
    throw std::invalid_argument("PreparedWeights is empty");
  }
  if (inputs == nullptr || outputs == nullptr) {
    throw std::invalid_argument("null input or output buffer");
  }
  const auto& prepared = *weights.impl_;
  if (prepared.owner != this) {
    throw std::invalid_argument(
        "PreparedWeights belongs to a different Program");
  }
  if (shape.format != prepared.shape.format ||
      shape.weights_rows != prepared.shape.weights_rows ||
      shape.weights_cols != prepared.shape.weights_cols ||
      shape.prenorm != prepared.shape.prenorm) {
    throw std::invalid_argument("shape does not match prepared weights");
  }
  if (shape.epilogue != kEpilogueNone &&
      shape.epilogue != kEpilogueSoftcap &&
      shape.epilogue != kEpilogueGeglu) {
    throw std::invalid_argument("unknown tile epilogue");
  }
  if (shape.epilogue == kEpilogueSoftcap) {
    if (shape.soft_cap == 0.0f) {
      throw std::invalid_argument(
          "softcap epilogue requires a nonzero soft_cap");
    }
  } else if (shape.soft_cap != 0.0f) {
    throw std::invalid_argument(
        "soft_cap is only valid with the softcap epilogue");
  }
  if (shape.epilogue == kEpilogueGeglu) {
    if (prepared.segments != 2 || !prepared.equal_segments) {
      throw std::invalid_argument(
          "GEGLU epilogue needs two equal-width segments (gate, up)");
    }
    if (shape.weights_cols % (2 * design::kBandCols) != 0) {
      throw std::invalid_argument(
          "GEGLU epilogue needs an even number of bands");
    }
  }
  const int32_t out_cols = shape.epilogue == kEpilogueGeglu
                               ? shape.weights_cols / 2
                               : shape.weights_cols;
  if (outputs_col_offset < 0 ||
      outputs_cols < outputs_col_offset + out_cols) {
    throw std::invalid_argument("output buffer is too small");
  }

  const int32_t slots = static_cast<int32_t>(impl_->runs.size());
  int32_t slot = -1;
  for (int32_t k = 0; k < slots; ++k) {
    const int32_t candidate = (impl_->next_slot + k) % slots;
    if (!impl_->busy[static_cast<size_t>(candidate)]) {
      slot = candidate;
      break;
    }
  }
  if (slot < 0) {
    throw std::runtime_error("all pipeline slots are busy");
  }
  impl_->next_slot = (slot + 1) % slots;
  impl_->busy[static_cast<size_t>(slot)] = true;
  ++impl_->outstanding;
  impl_->max_outstanding =
      std::max(impl_->max_outstanding, impl_->outstanding);

  RunTicket ticket;
  ticket.slot = slot;
  ticket.cols_bands = shape.epilogue == kEpilogueGeglu
                          ? prepared.cols_bands / 2
                          : prepared.cols_bands;
  ticket.outputs = outputs;
  ticket.outputs_cols = outputs_cols;
  ticket.outputs_col_offset = outputs_col_offset;
  ticket.start_time = now_us();
  RunTimings& timings = ticket.timings;

  if (prepared.txn.size() > impl_->instr_words) {
    throw std::runtime_error("instruction buffer overflow");
  }
  auto stage = Clock::now();
  impl_->instrs[static_cast<size_t>(slot)].write(
      prepared.txn.data(), prepared.txn.size() * sizeof(uint32_t), 0);
  impl_->instrs[static_cast<size_t>(slot)].sync(XCL_BO_SYNC_BO_TO_DEVICE);
  timings.txn_us = elapsed_us(stage);

  stage = Clock::now();
  xrt::bo* weight_bo = prepared.weights_bo
                           ? prepared.weights_bo.get()
                           : &impl_->weights;
  if (!prepared.weights_bo) {
    // Fallback for handles created before per-handle BOs existed.
    const size_t max_group_bytes =
        static_cast<size_t>(design::kMaxWeightBlocks) *
        design::kL2StreamBytes;
    auto* weight_dst = impl_->weights.map<uint8_t*>();
    if (prepared.id != impl_->last_weight_id) {
      for (int32_t g = 0; g < design::kGroups; ++g) {
        const size_t group_offset =
            static_cast<size_t>(g) * max_group_bytes;
        std::memcpy(weight_dst + group_offset,
                    prepared.weights.data() +
                        static_cast<size_t>(g) * prepared.group_bytes,
                    prepared.group_bytes);
        impl_->weights.sync(XCL_BO_SYNC_BO_TO_DEVICE, prepared.group_bytes,
                            group_offset);
      }
      impl_->last_weight_id = prepared.id;
    }
  }
  timings.upload_us = elapsed_us(stage);

  stage = Clock::now();
  auto* config_buf =
      impl_->configs[static_cast<size_t>(slot)].map<uint32_t*>();
  std::memset(config_buf, 0, design::kInputGroupElems * sizeof(uint16_t));
  write_config(config_buf, shape.format, prepared.tile_bytes,
               prepared.rows_steps, prepared.cols_bands,
               prepared.weights_blocks, prepared.total_tiles,
               tile_rows(shape.format), prepared.row_tiles,
               prepared.input_pad, prepared.weight_pad, shape.soft_cap,
               shape.epilogue, shape.prenorm, prepared.prenorm_eps,
               prepared.prenorm ? 1.0f / prepared.prenorm_k : 0.0f);
  if (prepared.prenorm) {
    std::memcpy(
        reinterpret_cast<uint8_t*>(config_buf) +
            design::kPrenormWeightOffset,
        prepared.prenorm_weight.data(),
        prepared.prenorm_weight.size() * sizeof(uint16_t));
  }
  impl_->configs[static_cast<size_t>(slot)].sync(
      XCL_BO_SYNC_BO_TO_DEVICE,
      design::kInputGroupElems * sizeof(uint16_t), 0);
  auto* input_map =
      impl_->inputs[static_cast<size_t>(slot)].map<uint32_t*>();
  fill_inputs(input_map, prepared.rows_steps, shape.weights_rows, inputs);
  const int32_t input_groups =
      (prepared.rows_steps + design::kInputGroupRows - 1) /
      design::kInputGroupRows;
  const size_t input_objects = input_groups + prepared.input_pad;
  impl_->inputs[static_cast<size_t>(slot)].sync(
      XCL_BO_SYNC_BO_TO_DEVICE,
      input_objects * design::kInputGroupElems * sizeof(uint16_t), 0);
  timings.input_us = elapsed_us(stage);

  stage = Clock::now();
  auto& run = impl_->runs[static_cast<size_t>(slot)];
  run.set_arg(0, kRunOpcode);
  run.set_arg(1, impl_->instrs[static_cast<size_t>(slot)]);
  run.set_arg(2, static_cast<uint32_t>(prepared.txn.size()));
  run.set_arg(3, *weight_bo);
  run.set_arg(4, impl_->inputs[static_cast<size_t>(slot)]);
  run.set_arg(5, impl_->configs[static_cast<size_t>(slot)]);
  run.set_arg(6, impl_->outputs[static_cast<size_t>(slot)]);
  run.start();
  timings.start_us = elapsed_us(stage);
  return ticket;
}

void Program::finish(RunTicket& ticket) {
  if (!impl_ || ticket.slot < 0) {
    return;
  }
  const size_t slot = static_cast<size_t>(ticket.slot);
  auto& timings = ticket.timings;
  auto stage = Clock::now();
  impl_->runs[slot].wait2(std::chrono::milliseconds(kRunTimeoutMs));
  timings.wait_us = elapsed_us(stage);

  stage = Clock::now();
  impl_->outputs[slot].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
  timings.sync_us = elapsed_us(stage);
  timings.kernel_us = timings.start_us + timings.wait_us + timings.sync_us;

  stage = Clock::now();
  unpack_outputs(impl_->outputs[slot].map<const uint16_t*>(),
                 ticket.outputs, ticket.cols_bands, ticket.outputs_cols,
                 ticket.outputs_col_offset);
  timings.unpack_us = elapsed_us(stage);
  timings.total_us = now_us() - ticket.start_time;

  impl_->busy[slot] = false;
  if (impl_->outstanding > 0) {
    --impl_->outstanding;
  }
  ticket.slot = -1;
}

PreparedChain Program::prepare_chain(const ChainOp* ops, int32_t count) {
  if (!impl_) {
    throw std::runtime_error("Program is not initialized");
  }
  if (ops == nullptr || count <= 0 || count > kMaxChainOps) {
    throw std::invalid_argument(
        "prepare_chain needs 1..kMaxChainOps operations");
  }

  PreparedChain chain;
  chain.impl_ = std::make_unique<PreparedChain::Impl>();
  auto& c = *chain.impl_;
  c.owner = this;
  c.shapes.reserve(static_cast<size_t>(count));

  std::vector<std::vector<uint32_t>> bases;
  std::vector<txn_concat::OpPatch> patches;
  std::vector<size_t> weight_offsets(static_cast<size_t>(count), 0);
  size_t weight_bytes = 0;
  int32_t previous_cols = 0;

  for (int32_t i = 0; i < count; ++i) {
    const ChainOp& op = ops[i];
    if (op.weights == nullptr || !op.weights->impl_) {
      throw std::invalid_argument("chain operation has no prepared weights");
    }
    const auto& p = *op.weights->impl_;
    if (p.owner != this) {
      throw std::invalid_argument(
          "chain PreparedWeights belongs to a different Program");
    }
    if (op.shape.format != p.shape.format ||
        op.shape.weights_rows != p.shape.weights_rows ||
        op.shape.weights_cols != p.shape.weights_cols) {
      throw std::invalid_argument(
          "chain shape does not match prepared weights");
    }
    if (op.shape.prenorm) {
      if (i != 0) {
        throw std::invalid_argument(
            "the prelude is only supported on the first chain operation");
      }
      if (!p.shape.prenorm) {
        throw std::invalid_argument(
            "chain prelude needs a prenorm prepared handle");
      }
      if (op.shape.prenorm_spec.k != 0 &&
          op.shape.prenorm_spec.k != p.prenorm_k) {
        throw std::invalid_argument(
            "chain prelude shape does not match prepared weights");
      }
    } else if (p.shape.prenorm) {
      throw std::invalid_argument(
          "chain operation lost its prenorm prepared handle");
    }
    if (op.shape.epilogue != kEpilogueNone &&
        op.shape.epilogue != kEpilogueSoftcap &&
        op.shape.epilogue != kEpilogueGeglu) {
      throw std::invalid_argument("unknown tile epilogue");
    }
    if (op.shape.epilogue == kEpilogueSoftcap) {
      if (op.shape.soft_cap == 0.0f) {
        throw std::invalid_argument(
            "softcap epilogue requires a nonzero soft_cap");
      }
    } else if (op.shape.soft_cap != 0.0f) {
      throw std::invalid_argument(
          "soft_cap is only valid with the softcap epilogue");
    }
    if (op.shape.epilogue == kEpilogueGeglu) {
      if (p.segments != 2 || !p.equal_segments) {
        throw std::invalid_argument(
            "GEGLU epilogue needs two equal-width segments (gate, up)");
      }
      if (op.shape.weights_cols % (2 * design::kBandCols) != 0) {
        throw std::invalid_argument(
            "GEGLU epilogue needs an even number of bands");
      }
    }
    const int32_t out_cols =
        op.shape.epilogue == kEpilogueGeglu
            ? op.shape.weights_cols / 2
            : op.shape.weights_cols;
    if (i > 0 && op.shape.weights_rows > previous_cols) {
      throw std::invalid_argument(
          "chain input is wider than the previous operation's output");
    }
    previous_cols = out_cols;

    weight_offsets[static_cast<size_t>(i)] = align_up(weight_bytes, 64);
    weight_bytes = weight_offsets[static_cast<size_t>(i)] + p.bo_bytes;

    c.shapes.push_back(op.shape);
    bases.push_back(p.txn);

    txn_concat::OpPatch patch;
    patch.config_offset = static_cast<uint64_t>(i) * kConfigObjectBytes;
    patch.weight_offset = weight_offsets[static_cast<size_t>(i)];
    patch.output_offset = 0;
    patch.input_from_output = i > 0;
    patches.push_back(patch);
  }

  // One weight BO with every operation's resident stream at its offset.
  const size_t bo_bytes = weight_bytes + design::kL2StreamBytes;
  c.weights_bo = std::make_unique<xrt::bo>(
      impl_->loaded.device, bo_bytes, xrt::bo::flags::host_only,
      impl_->kernel.group_id(3));
  auto* weight_dst = c.weights_bo->map<uint8_t*>();
  std::memset(weight_dst, 0, bo_bytes);
  for (int32_t i = 0; i < count; ++i) {
    const auto& p = *ops[i].weights->impl_;
    const auto* src = p.weights_bo->map<uint8_t*>();
    std::memcpy(weight_dst + weight_offsets[static_cast<size_t>(i)], src,
                p.bo_bytes);
  }
  c.weights_bo->sync(XCL_BO_SYNC_BO_TO_DEVICE);

  // One config object per operation.
  c.configs.assign(static_cast<size_t>(count) * kConfigObjectBytes, 0);
  for (int32_t i = 0; i < count; ++i) {
    const auto& p = *ops[i].weights->impl_;
    auto* config = reinterpret_cast<uint32_t*>(
        c.configs.data() + static_cast<size_t>(i) * kConfigObjectBytes);
    write_config(config, ops[i].shape.format, p.tile_bytes, p.rows_steps,
                 p.cols_bands, p.weights_blocks, p.total_tiles,
                 tile_rows(ops[i].shape.format), p.row_tiles, p.input_pad,
                 p.weight_pad, ops[i].shape.soft_cap, ops[i].shape.epilogue,
                 ops[i].shape.prenorm, p.prenorm_eps,
                 ops[i].shape.prenorm ? 1.0f / p.prenorm_k : 0.0f);
    if (ops[i].shape.prenorm) {
      std::memcpy(
          c.configs.data() +
              static_cast<size_t>(i) * kConfigObjectBytes +
              design::kPrenormWeightOffset,
          p.prenorm_weight.data(),
          p.prenorm_weight.size() * sizeof(uint16_t));
    }
  }

  c.txn = txn_concat::concat(bases, patches);
  if (c.txn.size() > impl_->instr_words) {
    throw std::runtime_error("chain instruction stream overflow");
  }

  const auto& first = *ops[0].weights->impl_;
  const auto& last = *ops[count - 1].weights->impl_;
  c.rows_steps = first.rows_steps;
  c.input_pad = first.input_pad;
  c.weights_rows = ops[0].shape.weights_rows;
  c.final_cols_bands = last.cols_bands;
  c.final_cols = ops[count - 1].shape.weights_cols;
  return chain;
}

void Program::run_chain(const PreparedChain& chain, const uint16_t* inputs,
                        uint16_t* outputs, int32_t outputs_cols,
                        int32_t outputs_col_offset, RunTimings* timings) {
  if (!impl_) {
    throw std::runtime_error("Program is not initialized");
  }
  if (!chain.impl_) {
    throw std::invalid_argument("PreparedChain is empty");
  }
  const auto& c = *chain.impl_;
  if (c.owner != this) {
    throw std::invalid_argument(
        "PreparedChain belongs to a different Program");
  }
  if (inputs == nullptr || outputs == nullptr) {
    throw std::invalid_argument("null input or output buffer");
  }
  if (outputs_col_offset < 0 ||
      outputs_cols < outputs_col_offset + c.final_cols) {
    throw std::invalid_argument("output buffer is too small");
  }
  if (c.txn.size() > impl_->instr_words) {
    throw std::runtime_error("chain instruction stream overflow");
  }

  const int32_t slots = static_cast<int32_t>(impl_->runs.size());
  int32_t slot = -1;
  for (int32_t k = 0; k < slots; ++k) {
    const int32_t candidate = (impl_->next_slot + k) % slots;
    if (!impl_->busy[static_cast<size_t>(candidate)]) {
      slot = candidate;
      break;
    }
  }
  if (slot < 0) {
    throw std::runtime_error("all pipeline slots are busy");
  }
  impl_->next_slot = (slot + 1) % slots;
  impl_->busy[static_cast<size_t>(slot)] = true;
  ++impl_->outstanding;
  impl_->max_outstanding =
      std::max(impl_->max_outstanding, impl_->outstanding);

  RunTimings t;
  const double start_time = now_us();
  const auto slot_index = static_cast<size_t>(slot);

  auto stage = Clock::now();
  impl_->instrs[slot_index].write(c.txn.data(),
                                  c.txn.size() * sizeof(uint32_t), 0);
  impl_->instrs[slot_index].sync(XCL_BO_SYNC_BO_TO_DEVICE);
  t.txn_us = elapsed_us(stage);

  stage = Clock::now();
  auto* config_buf = impl_->configs[slot_index].map<uint32_t*>();
  std::memcpy(config_buf, c.configs.data(), c.configs.size());
  impl_->configs[slot_index].sync(XCL_BO_SYNC_BO_TO_DEVICE,
                                  c.configs.size(), 0);
  fill_inputs(impl_->inputs[slot_index].map<uint32_t*>(), c.rows_steps,
              c.weights_rows, inputs);
  const int32_t input_groups =
      (c.rows_steps + design::kInputGroupRows - 1) /
      design::kInputGroupRows;
  const size_t input_objects = input_groups + c.input_pad;
  impl_->inputs[slot_index].sync(
      XCL_BO_SYNC_BO_TO_DEVICE,
      input_objects * design::kInputGroupElems * sizeof(uint16_t), 0);
  t.input_us = elapsed_us(stage);

  stage = Clock::now();
  auto& run = impl_->runs[slot_index];
  run.set_arg(0, kRunOpcode);
  run.set_arg(1, impl_->instrs[slot_index]);
  run.set_arg(2, static_cast<uint32_t>(c.txn.size()));
  run.set_arg(3, *c.weights_bo);
  run.set_arg(4, impl_->inputs[slot_index]);
  run.set_arg(5, impl_->configs[slot_index]);
  run.set_arg(6, impl_->outputs[slot_index]);
  run.start();
  t.start_us = elapsed_us(stage);

  stage = Clock::now();
  run.wait2(std::chrono::milliseconds(kRunTimeoutMs));
  t.wait_us = elapsed_us(stage);

  stage = Clock::now();
  impl_->outputs[slot_index].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
  t.sync_us = elapsed_us(stage);
  t.kernel_us = t.start_us + t.wait_us + t.sync_us;

  stage = Clock::now();
  unpack_outputs(impl_->outputs[slot_index].map<const uint16_t*>(),
                 outputs, c.final_cols_bands, outputs_cols,
                 outputs_col_offset);
  t.unpack_us = elapsed_us(stage);
  t.total_us = now_us() - start_time;

  impl_->busy[slot_index] = false;
  if (impl_->outstanding > 0) {
    --impl_->outstanding;
  }
  if (timings) {
    *timings = t;
  }
}

void Program::run(const MatmulShape& shape, const PreparedWeights& weights,
                  const uint16_t* inputs, uint16_t* outputs,
                  int32_t outputs_cols, int32_t outputs_col_offset,
                  RunTimings* timings) {
  RunTicket ticket =
      submit(shape, weights, inputs, outputs, outputs_cols, outputs_col_offset);
  finish(ticket);
  if (timings) {
    *timings = ticket.timings;
  }
}

void Program::run(const MatmulShape& shape, const uint8_t* raw_weights,
                  int64_t raw_stride, int32_t weights_col_offset,
                  const uint16_t* inputs, uint16_t* outputs,
                  int32_t outputs_cols, int32_t outputs_col_offset,
                  RunTimings* timings) {
  const auto start = Clock::now();
  auto weights =
      prepare(shape, raw_weights, raw_stride, weights_col_offset);
  const double prepare_us = elapsed_us(start);
  run(shape, weights, inputs, outputs, outputs_cols, outputs_col_offset,
      timings);
  if (timings) {
    timings->prepare_us = prepare_us;
    timings->total_us += prepare_us;
  }
}

}  // namespace spiral
