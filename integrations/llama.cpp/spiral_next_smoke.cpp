// One-node E2B-shaped smoke for the next planner and runner.
//
// The test constructs a real ggml MUL_MAT node (Q4_0 weight, BF16 activation),
// plans it, packs the activation rows into the runner layout, executes the
// train, and unpacks the two output bands into a row-major result.

#include "ggml-impl.h"

#include "spiral_next_backend.h"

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
    std::cerr << "usage: spiral-next-smoke CASE_DIR XCLBIN [FORMAT]\n";
    return 2;
  }
  const std::string case_dir = argv[1];
  const std::string xclbin = argv[2];

  const auto weight_bytes = read_file(case_dir + "/weights.bin");
  const auto input_bytes = read_file(case_dir + "/inputs.bin");
  const auto expected_bytes = read_file(case_dir + "/expected.bin");
  std::ifstream meta_in(case_dir + "/meta.txt");
  if (!meta_in) throw std::runtime_error("cannot open meta.txt");
  int rows = 0, cols = 0, vecs = 0;
  std::string format_name;
  meta_in >> rows >> cols >> vecs >> format_name;
  if (rows <= 0 || cols <= 0 || vecs <= 0) {
    throw std::runtime_error("invalid smoke meta");
  }
  const int format = format_name == "q4_0" ? 2 : 14;
  const int32_t kRows = rows;
  const int32_t kCols = cols;
  const size_t kVecs = static_cast<size_t>(vecs);
  const int64_t kColumnStride =
      format == 2 ? (static_cast<int64_t>(kRows) / 32) * 18
                  : (static_cast<int64_t>(kRows) / 256) * 210;
  if (weight_bytes.size() !=
          static_cast<size_t>(kCols) * static_cast<size_t>(kColumnStride) ||
      input_bytes.size() != kVecs * static_cast<size_t>(kRows) * 2 ||
      expected_bytes.size() != kVecs * static_cast<size_t>(kCols) * 2) {
    throw std::runtime_error("unexpected smoke fixture size");
  }
  ggml_tensor weight{};
  weight.type =
      format == 2 ? GGML_TYPE_Q4_0 : GGML_TYPE_Q6_K;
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

  std::vector<float> output_data(kVecs * kCols, 0.0f);
  output.type = GGML_TYPE_F32;
  output.ne[0] = kCols;
  output.ne[1] = kVecs;
  output.nb[1] = kCols * sizeof(float);
  output.data = output_data.data();

  auto cache = spiral::next::backend::create(xclbin.c_str());
  if (!cache) {
    std::cerr << "FAIL: cannot create next backend cache\n";
    return 1;
  }
  if (!spiral::next::backend::optimize(*cache, &graph)) {
    std::cerr << "FAIL: planner cache did not accept the node\n";
    return 1;
  }
  if (graph.nodes[0]->extra == nullptr) {
    std::cerr << "FAIL: optimizer did not stamp node->extra\n";
    return 1;
  }
  const auto start = std::chrono::steady_clock::now();
  const auto status = spiral::next::backend::compute(*cache, &graph, nullptr);
  const auto end = std::chrono::steady_clock::now();
  if (status != spiral::next::backend::ComputeStatus::done) {
    std::cerr << "FAIL: cached compute failed\n";
    return 1;
  }
  const double elapsed_us =
      std::chrono::duration<double, std::micro>(end - start).count();

  std::vector<uint16_t> got_bits(kVecs * kCols, 0);
  ggml_fp32_to_bf16_row_ref(output_data.data(),
                            reinterpret_cast<ggml_bf16_t*>(got_bits.data()),
                            static_cast<int64_t>(got_bits.size()));
  const auto* expected = reinterpret_cast<const uint16_t*>(expected_bytes.data());
  int worst_ulp = 0;
  for (size_t i = 0; i < got_bits.size(); ++i) {
    const int delta = std::abs(static_cast<int>(got_bits[i]) -
                               static_cast<int>(expected[i]));
    if (delta > worst_ulp) worst_ulp = delta;
  }

  if (worst_ulp > 1) {
    std::cerr << "FAIL: worst bf16 ULP delta " << worst_ulp << "\n";
    return 1;
  }
  std::cout << "PASS: cached planner+runner " << kRows << "x" << kCols
            << (format == 2 ? " Q4_0, " : " Q6_K, ") << elapsed_us
            << " us, worst bf16 ULP " << worst_ulp << "\n";
  return 0;
}
