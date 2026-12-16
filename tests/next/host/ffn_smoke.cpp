// Fused Q4_0 GEGLU FFN-chain smoke: gate/up/GLU/down in one two-wave train.

#include "ggml-impl.h"
#include "spiral_next_backend.h"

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
    std::cerr << "usage: ffn_smoke CASE_DIR XCLBIN\n";
    return 2;
  }
  const std::string dir = argv[1];
  const std::string xclbin = argv[2];
  int k = 0, hidden = 0, cols = 0, down_cols = 0, vecs = 1;
  {
    std::ifstream meta(dir + "/meta.txt");
    if (!meta) throw std::runtime_error("cannot open meta.txt");
    meta >> k >> hidden >> cols >> down_cols >> vecs;
  }
  if (k <= 0 || hidden <= 0 || cols <= 0 || down_cols <= 0) {
    throw std::runtime_error("invalid FFN smoke meta");
  }
  auto gate_raw = read_file(dir + "/gate.raw");
  auto up_raw = read_file(dir + "/up.raw");
  auto down_raw = read_file(dir + "/down.raw");
  auto input = read_file(dir + "/input.bin");
  auto expected = read_file(dir + "/expected.bin");

  ggml_tensor gate_w{}, up_w{}, down_w{}, in{}, gate{}, up{}, glu{}, down{};
  gate_w.type = up_w.type = down_w.type = GGML_TYPE_Q4_0;
  gate_w.ne[0] = k;
  gate_w.ne[1] = hidden;
  gate_w.nb[1] = (k / 32) * 18;
  gate_w.data = gate_raw.data();
  up_w = gate_w;
  up_w.data = up_raw.data();
  down_w.ne[0] = hidden;
  down_w.ne[1] = down_cols;
  down_w.nb[1] = (hidden / 32) * 18;
  down_w.data = down_raw.data();
  in.type = GGML_TYPE_BF16;
  in.ne[0] = k;
  in.ne[1] = vecs;
  in.nb[1] = k * 2;
  in.data = input.data();

  const size_t out_elems =
      static_cast<size_t>(vecs) * static_cast<size_t>(down_cols);
  std::vector<float> gv(static_cast<size_t>(vecs) * hidden);
  std::vector<float> uv(static_cast<size_t>(vecs) * hidden);
  std::vector<float> glv(static_cast<size_t>(vecs) * hidden);
  std::vector<float> dv(out_elems);
  gate.op = GGML_OP_MUL_MAT;
  gate.type = GGML_TYPE_F32;
  gate.src[0] = &gate_w;
  gate.src[1] = &in;
  gate.ne[0] = hidden;
  gate.ne[1] = vecs;
  gate.nb[1] = hidden * 4;
  gate.data = gv.data();
  up.op = GGML_OP_MUL_MAT;
  up.type = GGML_TYPE_F32;
  up.src[0] = &up_w;
  up.src[1] = &in;
  up.ne[0] = hidden;
  up.ne[1] = vecs;
  up.nb[1] = hidden * 4;
  up.data = uv.data();
  glu.op = GGML_OP_GLU;
  glu.op_params[0] = GGML_GLU_OP_GEGLU;
  glu.type = GGML_TYPE_F32;
  glu.src[0] = &gate;
  glu.src[1] = &up;
  glu.ne[0] = hidden;
  glu.ne[1] = vecs;
  glu.nb[0] = 4;
  glu.nb[1] = hidden * 4;
  glu.data = glv.data();
  down.op = GGML_OP_MUL_MAT;
  down.type = GGML_TYPE_F32;
  down.src[0] = &down_w;
  down.src[1] = &glu;
  down.ne[0] = down_cols;
  down.ne[1] = vecs;
  down.nb[1] = down_cols * 4;
  down.data = dv.data();

  ggml_tensor* nodes[] = {&gate, &up, &glu, &down};
  ggml_cgraph graph{};
  graph.n_nodes = 4;
  graph.nodes = nodes;
  auto cache = spiral::next::backend::create(xclbin.c_str());
  if (!cache) {
    std::cerr << "FAIL: cannot create next backend cache\n";
    return 1;
  }
  if (!spiral::next::backend::optimize(*cache, &graph)) {
    std::cerr << "FAIL: optimizer did not accept FFN chain\n";
    return 1;
  }
  if (spiral::next::backend::compute(*cache, &graph, nullptr) !=
      spiral::next::backend::ComputeStatus::done) {
    std::cerr << "FAIL: FFN chain compute failed\n";
    return 1;
  }
  const auto* want = reinterpret_cast<const uint16_t*>(expected.data());
  std::vector<uint16_t> got(out_elems);
  ggml_fp32_to_bf16_row_ref(
      dv.data(), reinterpret_cast<ggml_bf16_t*>(got.data()),
      static_cast<int64_t>(out_elems));
  // The native bf16 tanh in the GEGLU epilogue is an approximation; compare
  // against the matching bf16 reference by error relative to the output scale
  // (same convention as the production GEGLU chain test).
  double max_abs = 0.0;
  double max_ref = 0.0;
  int worst_ulp = 0;
  for (size_t i = 0; i < out_elems; ++i) {
    const float g = ggml_bf16_to_fp32(
        *reinterpret_cast<const ggml_bf16_t*>(&got[i]));
    const float w = ggml_bf16_to_fp32(
        *reinterpret_cast<const ggml_bf16_t*>(&want[i]));
    max_abs = std::max(max_abs, static_cast<double>(std::fabs(g - w)));
    max_ref = std::max(max_ref, static_cast<double>(std::fabs(w)));
    if (!(g == 0.0f && w == 0.0f)) {
      worst_ulp = std::max(
          worst_ulp, std::abs(static_cast<int>(got[i]) -
                              static_cast<int>(want[i])));
    }
  }
  const double rel = max_ref > 0.0 ? max_abs / max_ref : max_abs;
  if (rel > 1e-2) {
    std::cerr << "FAIL: GEGLU FFN chain relative error " << rel << "\n";
    return 1;
  }
  std::cout << "PASS: fused Q4_0 GEGLU FFN chain " << k << "->" << hidden
            << "->" << down_cols << ", rel error " << rel
            << ", worst bf16 ULP " << worst_ulp << "\n";

  // A split prefill ubatch can carry zero rows for KV-shared layers. Those
  // entries must be valid no-ops rather than compute failures.
  ggml_tensor in_zero = in;
  in_zero.ne[1] = 0;
  ggml_tensor gate0 = gate, up0 = up, glu0 = glu, down0 = down;
  gate0.src[1] = &in_zero;
  up0.src[1] = &in_zero;
  glu0.src[0] = &gate0;
  glu0.src[1] = &up0;
  down0.src[1] = &glu0;
  gate0.ne[1] = up0.ne[1] = glu0.ne[1] = down0.ne[1] = 0;
  ggml_tensor* zero_nodes[] = {&gate0, &up0, &glu0, &down0};
  ggml_cgraph zero_graph{};
  zero_graph.n_nodes = 4;
  zero_graph.nodes = zero_nodes;
  if (!spiral::next::backend::optimize(*cache, &zero_graph) ||
      spiral::next::backend::compute(*cache, &zero_graph, nullptr) !=
          spiral::next::backend::ComputeStatus::done) {
    std::cerr << "FAIL: zero-row prefill entry was not a no-op\n";
    return 1;
  }
  std::cout << "PASS: zero-row prefill entry skipped\n";
  return 0;
}
