// Two independent MUL_MAT nodes sharing one activation, packed into one train.

#include "ggml-impl.h"
#include "spiral_next_backend.h"

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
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
struct Fixture {
  int rows = 0, cols = 0, vecs = 0;
  int format = 2;
  std::vector<uint8_t> weights, expected;
};
Fixture load(const std::string& dir) {
  Fixture f;
  f.weights = read_file(dir + "/weights.bin");
  f.expected = read_file(dir + "/expected.bin");
  std::ifstream meta(dir + "/meta.txt");
  std::string name;
  meta >> f.rows >> f.cols >> f.vecs >> name;
  f.format = name == "q4_0" ? 2 : 14;
  return f;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) return 2;
  const std::string xclbin = argv[3];
  Fixture a = load(argv[1]);
  Fixture b = load(argv[2]);
  if (a.rows != b.rows || a.vecs != b.vecs) return 2;
  const auto inputs = read_file(std::string(argv[1]) + "/inputs.bin");
  const int64_t stride =
      a.format == 2 ? (static_cast<int64_t>(a.rows) / 32) * 18
                    : (static_cast<int64_t>(a.rows) / 256) * 210;
  ggml_tensor weight_a{}, weight_b{}, input{};
  weight_a.type = GGML_TYPE_Q4_0;
  weight_a.ne[0] = a.rows;
  weight_a.ne[1] = a.cols;
  weight_a.nb[1] = static_cast<size_t>(stride);
  weight_a.data = a.weights.data();
  weight_b.type = GGML_TYPE_Q4_0;
  weight_b.ne[0] = b.rows;
  weight_b.ne[1] = b.cols;
  weight_b.nb[1] = static_cast<size_t>(stride);
  weight_b.data = b.weights.data();
  input.type = GGML_TYPE_BF16;
  input.ne[0] = a.rows;
  input.ne[1] = a.vecs;
  input.nb[1] = static_cast<size_t>(a.rows) * 2;
  input.data = const_cast<uint8_t*>(inputs.data());

  std::vector<float> out_a(static_cast<size_t>(a.vecs * a.cols), 0.0f);
  std::vector<float> out_b(static_cast<size_t>(b.vecs * b.cols), 0.0f);
  ggml_tensor node_a{}, node_b{};
  node_a.op = GGML_OP_MUL_MAT;
  node_a.src[0] = &weight_a;
  node_a.src[1] = &input;
  node_a.type = GGML_TYPE_F32;
  node_a.ne[0] = a.cols;
  node_a.ne[1] = a.vecs;
  node_a.nb[1] = static_cast<size_t>(a.cols) * 4;
  node_a.data = out_a.data();
  node_b.op = GGML_OP_MUL_MAT;
  node_b.src[0] = &weight_b;
  node_b.src[1] = &input;
  node_b.type = GGML_TYPE_F32;
  node_b.ne[0] = b.cols;
  node_b.ne[1] = b.vecs;
  node_b.nb[1] = static_cast<size_t>(b.cols) * 4;
  node_b.data = out_b.data();
  ggml_tensor* nodes[] = {&node_a, &node_b};
  ggml_cgraph graph{};
  graph.n_nodes = 2;
  graph.nodes = nodes;
  auto cache = spiral::next::backend::create(xclbin.c_str());
  if (!cache || !spiral::next::backend::optimize(*cache, &graph)) {
    std::cerr << "FAIL: optimize\n";
    return 1;
  }
  if (graph.nodes[0]->extra == nullptr ||
      graph.nodes[0]->extra != graph.nodes[1]->extra) {
    std::cerr << "FAIL: nodes were not packed into one entry\n";
    return 1;
  }
  if (spiral::next::backend::compute(*cache, &graph, nullptr) !=
      spiral::next::backend::ComputeStatus::done) {
    std::cerr << "FAIL: compute\n";
    return 1;
  }
  auto verify = [&](const std::vector<float>& got, const Fixture& f) {
    std::vector<uint16_t> bits(static_cast<size_t>(f.vecs * f.cols));
    ggml_fp32_to_bf16_row_ref(got.data(),
                              reinterpret_cast<ggml_bf16_t*>(bits.data()),
                              static_cast<int64_t>(bits.size()));
    const auto* want = reinterpret_cast<const uint16_t*>(f.expected.data());
    for (size_t i = 0; i < bits.size(); ++i) {
      if (std::abs(static_cast<int>(bits[i]) - static_cast<int>(want[i])) > 1) {
        std::cerr << "FAIL: ULP at " << i << "\n";
        return false;
      }
    }
    return true;
  };
  if (!verify(out_a, a) || !verify(out_b, b)) return 1;
  std::cout << "PASS: two-op shared train " << a.rows << "x" << a.cols << "\n";
  return 0;
}
