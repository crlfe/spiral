// Repeated Q4_0/Q6_K format switches through one Runner/backend cache.
//
// The mixed template keeps the worker resident and reprograms only the format
// tile slot. Each case is planned, executed, and checked against its golden
// bf16 output; alternating cases force the Q4_0 <-> Q6_K overlay transitions.

#include "ggml-impl.h"

#include "spiral_next_backend.h"

#include <cmath>
#include <cstdlib>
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

int run_case(spiral::next::backend::Cache& cache, const std::string& case_dir,
             int iteration) {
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
  const int64_t column_stride =
      format == 2 ? (static_cast<int64_t>(rows) / 32) * 18
                  : (static_cast<int64_t>(rows) / 256) * 210;
  if (weight_bytes.size() !=
          static_cast<size_t>(cols) * static_cast<size_t>(column_stride) ||
      input_bytes.size() !=
          static_cast<size_t>(vecs) * static_cast<size_t>(rows) * 2 ||
      expected_bytes.size() !=
          static_cast<size_t>(vecs) * static_cast<size_t>(cols) * 2) {
    throw std::runtime_error("unexpected smoke fixture size");
  }

  ggml_tensor weight{};
  weight.type = format == 2 ? GGML_TYPE_Q4_0 : GGML_TYPE_Q6_K;
  weight.ne[0] = rows;
  weight.ne[1] = cols;
  weight.nb[1] = static_cast<size_t>(column_stride);
  weight.data = const_cast<uint8_t*>(weight_bytes.data());

  ggml_tensor input{};
  input.type = GGML_TYPE_BF16;
  input.ne[0] = rows;
  input.ne[1] = vecs;
  input.nb[1] = rows * sizeof(uint16_t);
  input.data = const_cast<uint8_t*>(input_bytes.data());

  ggml_tensor output{};
  output.op = GGML_OP_MUL_MAT;
  output.src[0] = &weight;
  output.src[1] = &input;
  ggml_tensor* nodes[] = {&output};
  ggml_cgraph graph{};
  graph.n_nodes = 1;
  graph.nodes = nodes;

  std::vector<float> output_data(
      static_cast<size_t>(vecs) * static_cast<size_t>(cols), 0.0f);
  output.type = GGML_TYPE_F32;
  output.ne[0] = cols;
  output.ne[1] = vecs;
  output.nb[1] = cols * sizeof(float);
  output.data = output_data.data();

  if (!spiral::next::backend::optimize(cache, &graph) ||
      graph.nodes[0]->extra == nullptr) {
    std::cerr << "FAIL: planner did not accept " << case_dir << "\n";
    return 1;
  }
  if (spiral::next::backend::compute(cache, &graph, nullptr) !=
      spiral::next::backend::ComputeStatus::done) {
    std::cerr << "FAIL: compute failed for " << case_dir << "\n";
    return 1;
  }

  std::vector<uint16_t> got_bits(output_data.size(), 0);
  ggml_fp32_to_bf16_row_ref(
      output_data.data(),
      reinterpret_cast<ggml_bf16_t*>(got_bits.data()),
      static_cast<int64_t>(got_bits.size()));
  const auto* expected =
      reinterpret_cast<const uint16_t*>(expected_bytes.data());
  int worst_ulp = 0;
  for (size_t i = 0; i < got_bits.size(); ++i) {
    const int delta = std::abs(static_cast<int>(got_bits[i]) -
                               static_cast<int>(expected[i]));
    if (delta > worst_ulp) worst_ulp = delta;
  }
  if (worst_ulp > 1) {
    std::cerr << "FAIL: iteration " << iteration << " format "
              << format_name << " worst bf16 ULP " << worst_ulp << "\n";
    return 1;
  }
  std::cout << "PASS overlay iteration " << iteration << " "
            << format_name << " " << rows << "x" << cols
            << " worst bf16 ULP " << worst_ulp << "\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "usage: overlay_runner_test XCLBIN CASE_DIR...\n";
    return 2;
  }
  auto cache = spiral::next::backend::create(argv[1]);
  if (!cache) {
    std::cerr << "FAIL: cannot create next backend cache\n";
    return 1;
  }
  int iteration = 0;
  int passes = 5;
  if (const char* raw = std::getenv("SPIRAL_OVERLAY_REPS")) {
    const int value = std::atoi(raw);
    if (value > 0) passes = value;
  }
  // Repeat the alternating sequence enough times to cover repeated reloads.
  for (int pass = 0; pass < passes; ++pass) {
    for (int i = 2; i < argc; ++i) {
      if (run_case(*cache, argv[i], iteration++) != 0) return 1;
    }
  }
  return 0;
}
