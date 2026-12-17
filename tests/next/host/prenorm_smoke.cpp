// Single-token Q4_0 RMSNorm-gain prelude smoke.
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
  if (argc < 4) {
    std::cerr << "usage: prenorm_smoke CASE_DIR XCLBIN MAX_REL\n";
    return 2;
  }
  const std::string dir = argv[1];
  const std::string xclbin = argv[2];
  const double max_rel = std::stod(argv[3]);
  std::ifstream meta(dir + "/meta.txt");
  int k = 0, cols = 0;
  float eps = 0.0f;
  meta >> k >> cols >> eps;
  auto weight_bytes = read_file(dir + "/weights.bin");
  auto input_bytes = read_file(dir + "/input.bin");
  auto gain_bytes = read_file(dir + "/gain.bin");
  auto expected_bytes = read_file(dir + "/expected.bin");
  auto expected_f32_bytes = read_file(dir + "/expected_f32.bin");
  if (static_cast<int>(input_bytes.size()) != k * 4 ||
      static_cast<int>(gain_bytes.size()) != k * 4 ||
      static_cast<int>(expected_bytes.size()) != cols * 2 ||
      static_cast<int>(expected_f32_bytes.size()) != cols * 4) {
    throw std::runtime_error("bad fixture size");
  }
  const int64_t col_stride = (k / 32) * 18;
  if (static_cast<int64_t>(weight_bytes.size()) !=
      static_cast<int64_t>(cols) * col_stride) {
    throw std::runtime_error("bad weight fixture size");
  }
  std::vector<float> input_f32(k), gain_f32(k), output_data(cols, 0.0f);
  std::memcpy(input_f32.data(), input_bytes.data(), input_bytes.size());
  std::memcpy(gain_f32.data(), gain_bytes.data(), gain_bytes.size());

  ggml_tensor weight{}, raw{}, gain{}, norm{}, mul{}, out{};
  weight.type = GGML_TYPE_Q4_0;
  weight.ne[0] = k;
  weight.ne[1] = cols;
  weight.ne[2] = weight.ne[3] = 1;
  weight.nb[0] = 18;
  weight.nb[1] = static_cast<size_t>(col_stride);
  weight.data = weight_bytes.data();
  raw.type = GGML_TYPE_F32;
  raw.ne[0] = k;
  raw.ne[1] = 1;
  raw.ne[2] = raw.ne[3] = 1;
  raw.nb[0] = sizeof(float);
  raw.nb[1] = k * sizeof(float);
  raw.nb[2] = raw.nb[3] = raw.nb[1];
  raw.data = input_f32.data();
  gain.type = GGML_TYPE_F32;
  gain.ne[0] = k;
  gain.ne[1] = 1;
  gain.ne[2] = gain.ne[3] = 1;
  gain.nb[0] = sizeof(float);
  gain.nb[1] = k * sizeof(float);
  gain.nb[2] = gain.nb[3] = gain.nb[1];
  gain.data = gain_f32.data();
  norm.op = GGML_OP_RMS_NORM;
  norm.type = GGML_TYPE_F32;
  norm.ne[0] = k;
  norm.ne[1] = 1;
  norm.ne[2] = norm.ne[3] = 1;
  norm.nb[0] = sizeof(float);
  norm.nb[1] = k * sizeof(float);
  norm.nb[2] = norm.nb[3] = norm.nb[1];
  norm.src[0] = &raw;
  std::memcpy(norm.op_params, &eps, sizeof(eps));
  mul.op = GGML_OP_MUL;
  mul.type = GGML_TYPE_F32;
  mul.ne[0] = k;
  mul.ne[1] = 1;
  mul.ne[2] = mul.ne[3] = 1;
  mul.nb[0] = sizeof(float);
  mul.nb[1] = k * sizeof(float);
  mul.nb[2] = mul.nb[3] = mul.nb[1];
  mul.src[0] = &norm;
  mul.src[1] = &gain;
  out.op = GGML_OP_MUL_MAT;
  out.type = GGML_TYPE_F32;
  out.ne[0] = cols;
  out.ne[1] = 1;
  out.ne[2] = out.ne[3] = 1;
  out.nb[0] = sizeof(float);
  out.nb[1] = cols * sizeof(float);
  out.nb[2] = out.nb[3] = out.nb[1];
  out.src[0] = &weight;
  out.src[1] = &mul;
  out.data = output_data.data();

  ggml_tensor* nodes[] = {&norm, &mul, &out};
  ggml_cgraph graph{};
  graph.n_nodes = 3;
  graph.nodes = nodes;

  auto cache = spiral::next::backend::create(xclbin.c_str());
  if (!cache || !spiral::next::backend::optimize(*cache, &graph)) {
    std::cerr << "FAIL: prenorm optimize\n";
    return 1;
  }
  if (spiral::next::backend::compute(*cache, &graph, nullptr) !=
      spiral::next::backend::ComputeStatus::done) {
    std::cerr << "FAIL: prenorm compute\n";
    return 1;
  }
  std::vector<uint16_t> got(cols, 0);
  ggml_fp32_to_bf16_row_ref(output_data.data(),
                            reinterpret_cast<ggml_bf16_t*>(got.data()), cols);
  const auto* expected = reinterpret_cast<const uint16_t*>(expected_bytes.data());
  const auto* expected_f32 =
      reinterpret_cast<const float*>(expected_f32_bytes.data());
  double max_abs = 0.0, max_ref = 0.0, rms_abs = 0.0, rms_ref = 0.0;
  double bf16_max_abs = 0.0, bf16_max_ref = 0.0;
  int worst_ulp = 0, worst_i = 0;
  for (int i = 0; i < cols; ++i) {
    const double diff =
        std::fabs(static_cast<double>(output_data[i]) - expected_f32[i]);
    const double ref = std::fabs(static_cast<double>(expected_f32[i]));
    if (diff > max_abs) {
      max_abs = diff;
      worst_i = i;
    }
    max_ref = std::max(max_ref, ref);
    rms_abs += diff * diff;
    rms_ref += ref * ref;
    const uint16_t gb = got[i], eb = expected[i];
    const float gf =
        ggml_bf16_to_fp32(*reinterpret_cast<const ggml_bf16_t*>(&gb));
    const float ef =
        ggml_bf16_to_fp32(*reinterpret_cast<const ggml_bf16_t*>(&eb));
    bf16_max_abs = std::max(bf16_max_abs,
                            static_cast<double>(std::fabs(gf - ef)));
    bf16_max_ref = std::max(bf16_max_ref, static_cast<double>(std::fabs(ef)));
    worst_ulp =
        std::max(worst_ulp, std::abs(static_cast<int>(gb) - static_cast<int>(eb)));
  }
  const double rel = max_ref > 0.0 ? max_abs / max_ref : max_abs;
  const double rms_rel =
      rms_ref > 0.0 ? std::sqrt(rms_abs / rms_ref) : std::sqrt(rms_abs);
  const double bf16_rel =
      bf16_max_ref > 0.0 ? bf16_max_abs / bf16_max_ref : bf16_max_abs;
  std::cout << "PRENORM k=" << k << " cols=" << cols
            << " f32_max_abs=" << max_abs << " f32_max_ref=" << max_ref
            << " f32_rel=" << rel << " f32_rms_rel=" << rms_rel
            << " bf16_max_abs=" << bf16_max_abs
            << " bf16_rel=" << bf16_rel << " worst_bf16_ulp=" << worst_ulp
            << " worst_i=" << worst_i << " got=" << output_data[worst_i]
            << " ref=" << expected_f32[worst_i] << "\n";
  if (rel > max_rel) {
    std::cerr << "FAIL: prenorm rel " << rel << " > " << max_rel << "\n";
    return 1;
  }
  return 0;
}
