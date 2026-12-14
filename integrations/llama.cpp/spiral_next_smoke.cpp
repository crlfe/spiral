// One-node E2B-shaped smoke for the next planner and runner.
//
// The test constructs a real ggml MUL_MAT node (Q4_0 weight, BF16 activation),
// plans it, packs the activation rows into the runner layout, executes the
// train, and unpacks the two output bands into a row-major result.

#include "ggml-impl.h"

#include "layout.h"
#include "spiral_planner.h"
#include "train_template.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int32_t kRows = 1536;
constexpr int32_t kCols = 512;
constexpr int64_t kColumnStride = (kRows / 32) * 18;
constexpr size_t kVecs = 4;
constexpr size_t kInputBytes = spiral::next::cmd::kBcW * 4;
constexpr size_t kOutputBytes = spiral::next::cmd::kOutW * 4;

std::vector<uint8_t> read_file(const std::string& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) throw std::runtime_error("cannot open " + path);
  const std::streamsize size = file.tellg();
  file.seekg(0);
  std::vector<uint8_t> bytes(static_cast<size_t>(size));
  file.read(reinterpret_cast<char*>(bytes.data()), size);
  if (file.gcount() != size) throw std::runtime_error("short read " + path);
  return bytes;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: spiral-next-smoke CASE_DIR XCLBIN\n";
    return 2;
  }
  const std::string case_dir = argv[1];
  const std::string xclbin = argv[2];

  const auto weight_bytes = read_file(case_dir + "/weights.bin");
  const auto input_bytes = read_file(case_dir + "/inputs.bin");
  const auto expected_bytes = read_file(case_dir + "/expected.bin");
  if (weight_bytes.size() !=
          static_cast<size_t>(kCols) * static_cast<size_t>(kColumnStride) ||
      input_bytes.size() != kVecs * kRows * 2 ||
      expected_bytes.size() != kVecs * kCols * 2) {
    throw std::runtime_error("unexpected smoke fixture size");
  }

  ggml_tensor weight{};
  weight.type = GGML_TYPE_Q4_0;
  weight.ne[0] = kRows;
  weight.ne[1] = kCols;
  weight.nb[1] = static_cast<size_t>(kColumnStride);
  weight.data = const_cast<uint8_t*>(weight_bytes.data());

  ggml_tensor input{};
  input.type = GGML_TYPE_BF16;
  input.ne[0] = kRows;
  input.ne[1] = kVecs;
  input.nb[1] = kRows * sizeof(uint16_t);
  input.data = const_cast<uint8_t*>(input_bytes.data());

  ggml_tensor output{};
  output.op = GGML_OP_MUL_MAT;
  output.src[0] = &weight;
  output.src[1] = &input;

  ggml_tensor* nodes[] = {&output};
  ggml_cgraph graph{};
  graph.n_nodes = 1;
  graph.nodes = nodes;

  spiral::next::Planner planner;
  auto planned = planner.plan(graph);
  if (planned.trains.size() != 1) {
    throw std::runtime_error("planner did not produce one train");
  }
  const auto& train = planned.trains[0];
  const size_t waves = train.train.waves.size();
  if (waves == 0 || train.io_bytes == 0) {
    throw std::runtime_error("planner produced an empty train");
  }

  std::vector<uint8_t> io(train.io_bytes, 0);
  const size_t step_rows = kInputBytes / (kVecs * 2);
  const auto* input_bits = reinterpret_cast<const uint16_t*>(input_bytes.data());
  for (size_t wave = 0; wave < waves; ++wave) {
    const auto& groups = train.train.waves[wave].groups;
    const auto& first = groups[0];
    if (first.input.bytes != kInputBytes) {
      throw std::runtime_error("unexpected input span");
    }
    spiral::next::pack_inputs(input_bits, kVecs, kRows, wave * step_rows,
                              step_rows, reinterpret_cast<uint16_t*>(
                                             io.data() + first.input.offset));
  }

  spiral::next::HostBuffers buffers;
  buffers.configs = train.config_words.data();
  buffers.configs_bytes = train.config_words.size() * sizeof(uint32_t);
  buffers.io = io.data();
  buffers.io_bytes = io.size();

  spiral::next::Runner runner(xclbin);
  auto weights =
      runner.prepare(train.train, train.weights.data(), train.weights.size());
  const auto start = std::chrono::steady_clock::now();
  auto ticket = runner.submit(train.train, weights, buffers);
  runner.wait(ticket);
  const auto end = std::chrono::steady_clock::now();
  const double elapsed_us =
      std::chrono::duration<double, std::micro>(end - start).count();

  std::vector<uint16_t> result(kVecs * kCols, 0);
  const auto& final_groups = train.train.waves.back().groups;
  const auto* expected = reinterpret_cast<const uint16_t*>(expected_bytes.data());
  const int32_t bands = spiral::next::cmd::kRingSlots;
  const int32_t computes = spiral::next::cmd::kComputes;
  for (size_t g = 0; g < final_groups.size(); ++g) {
    if (final_groups[g].output.bytes == 0) continue;
    for (int32_t band = 0; band < bands; ++band) {
      for (int32_t compute = 0; compute < computes; ++compute) {
        const size_t column =
            ((g * bands + band) * computes + compute) * 16;
        const auto* tile =
            reinterpret_cast<const uint16_t*>(io.data()) +
            final_groups[g].output.offset / 2 +
            (band * computes + compute) * (kOutputBytes / 2);
        spiral::next::unpack_band_tile(tile, kVecs, 16, result.data(), kCols,
                                       column);
      }
    }
  }

  int worst_ulp = 0;
  for (size_t vec = 0; vec < kVecs; ++vec) {
    for (size_t col = 0; col < kCols; ++col) {
      const int delta =
          std::abs(static_cast<int>(result[vec * kCols + col]) -
                   static_cast<int>(expected[vec * kCols + col]));
      if (delta > worst_ulp) worst_ulp = delta;
    }
  }
  if (worst_ulp > 1) {
    std::cerr << "FAIL: worst bf16 ULP delta " << worst_ulp << "\n";
    return 1;
  }
  std::cout << "PASS: planner+runner 1536x512 Q4_0, " << waves
            << " waves, " << elapsed_us << " us, worst bf16 ULP "
            << worst_ulp << "\n";
  return 0;
}
