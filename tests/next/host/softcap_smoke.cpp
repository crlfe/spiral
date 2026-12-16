// Fused head scale/tanh/scale softcap smoke: one head entry, no CPU nodes.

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

void set_scale(ggml_tensor* node, float scale) {
  std::memcpy(node->op_params, &scale, sizeof(scale));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: softcap_smoke CASE_DIR XCLBIN\n";
    return 2;
  }
  const std::string dir = argv[1];
  const std::string xclbin = argv[2];
  int k = 0, cols = 0;
  float cap = 0.0f;
  {
    std::ifstream meta(dir + "/meta.txt");
    if (!meta) throw std::runtime_error("cannot open meta.txt");
    meta >> k >> cols >> cap;
  }
  auto weights = read_file(dir + "/weights.raw");
  auto input = read_file(dir + "/input.bin");
  auto expected = read_file(dir + "/expected.bin");

  ggml_tensor weight{}, in{}, head{}, scale_in{}, tanh_op{}, scale_out{};
  weight.type = GGML_TYPE_Q4_0;
  weight.ne[0] = k;
  weight.ne[1] = cols;
  weight.nb[1] = (k / 32) * 18;
  weight.data = weights.data();
  in.type = GGML_TYPE_BF16;
  in.ne[0] = k;
  in.ne[1] = 1;
  in.nb[1] = k * 2;
  in.data = input.data();

  std::vector<float> logits(static_cast<size_t>(cols));
  std::vector<float> scaled(static_cast<size_t>(cols));
  std::vector<float> th(static_cast<size_t>(cols));
  std::vector<float> out(static_cast<size_t>(cols));
  head.op = GGML_OP_MUL_MAT;
  head.type = GGML_TYPE_F32;
  head.src[0] = &weight;
  head.src[1] = &in;
  head.ne[0] = cols;
  head.ne[1] = 1;
  head.nb[0] = 4;
  head.nb[1] = cols * 4;
  head.data = logits.data();

  scale_in.op = GGML_OP_SCALE;
  scale_in.type = GGML_TYPE_F32;
  scale_in.src[0] = &head;
  scale_in.ne[0] = cols;
  scale_in.ne[1] = 1;
  scale_in.nb[0] = 4;
  scale_in.nb[1] = cols * 4;
  scale_in.data = scaled.data();
  set_scale(&scale_in, 1.0f / cap);

  tanh_op.op = GGML_OP_UNARY;
  tanh_op.type = GGML_TYPE_F32;
  tanh_op.op_params[0] = GGML_UNARY_OP_TANH;
  tanh_op.src[0] = &scale_in;
  tanh_op.ne[0] = cols;
  tanh_op.ne[1] = 1;
  tanh_op.nb[0] = 4;
  tanh_op.nb[1] = cols * 4;
  tanh_op.data = th.data();

  scale_out.op = GGML_OP_SCALE;
  scale_out.type = GGML_TYPE_F32;
  scale_out.src[0] = &tanh_op;
  scale_out.ne[0] = cols;
  scale_out.ne[1] = 1;
  scale_out.nb[0] = 4;
  scale_out.nb[1] = cols * 4;
  scale_out.data = out.data();
  set_scale(&scale_out, cap);

  ggml_tensor* nodes[] = {&head, &scale_in, &tanh_op, &scale_out};
  ggml_cgraph graph{};
  graph.n_nodes = 4;
  graph.nodes = nodes;
  auto cache = spiral::next::backend::create(xclbin.c_str());
  if (!cache || !spiral::next::backend::optimize(*cache, &graph)) {
    std::cerr << "FAIL: optimizer did not accept softcap chain\n";
    return 1;
  }
  // A null CPU backend proves the three activation nodes are fused into the
  // head entry rather than executed by host fallback.
  if (spiral::next::backend::compute(*cache, &graph, nullptr) !=
      spiral::next::backend::ComputeStatus::done) {
    std::cerr << "FAIL: fused softcap compute failed\n";
    return 1;
  }
  std::vector<uint16_t> got(static_cast<size_t>(cols));
  ggml_fp32_to_bf16_row_ref(
      out.data(), reinterpret_cast<ggml_bf16_t*>(got.data()), cols);
  const auto* want = reinterpret_cast<const uint16_t*>(expected.data());
  double max_abs = 0.0;
  double max_ref = 0.0;
  int worst = 0;
  for (int i = 0; i < cols; ++i) {
    const float g = ggml_bf16_to_fp32(
        *reinterpret_cast<const ggml_bf16_t*>(&got[i]));
    const float w = ggml_bf16_to_fp32(
        *reinterpret_cast<const ggml_bf16_t*>(&want[i]));
    const double d = std::fabs(g - w);
    if (d > max_abs) { max_abs = d; worst = i; }
    max_ref = std::max(max_ref, static_cast<double>(std::fabs(w)));
  }
  const double rel = max_ref > 0.0 ? max_abs / max_ref : max_abs;
  // Production softcap golden tolerance is 5e-2 because the native bf16
  // vtanh approximation dominates the error.
  if (rel > 5e-2) {
    const float gw = ggml_bf16_to_fp32(
        *reinterpret_cast<const ggml_bf16_t*>(&got[worst]));
    const float ww = ggml_bf16_to_fp32(
        *reinterpret_cast<const ggml_bf16_t*>(&want[worst]));
    std::cerr << "FAIL: softcap relative error " << rel
              << " worst col " << worst << " got " << gw << " want " << ww
              << "\n";
    return 1;
  }
  std::cout << "PASS: fused Q4_0 head softcap " << k << "x" << cols
            << ", rel error " << rel << "\n";
  return 0;
}
