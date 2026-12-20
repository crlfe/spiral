// Hand-built one-layer Runner test: preprocess wave appends KV to the
// persistent cache BO and writes pair-split Q scratch to io; attention wave
// streams the cache through the broadcast ring and writes the merged heads.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "next/host/attention_config.h"
#include "next/host/cache_layout.h"
#include "runner.h"
#include "train_template.h"

namespace {

using spiral::next::Group;
using spiral::next::HostBuffers;
using spiral::next::Runner;
using spiral::next::Span;
using spiral::next::Train;
using spiral::next::TrainTicket;
using spiral::next::TrainWeights;
using spiral::next::Wave;
using spiral::next::WaveKind;
using spiral::next::WeightSource;

std::vector<uint8_t> read_file(const std::string& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) throw std::runtime_error("cannot open " + path);
  const std::streamsize size = file.tellg();
  file.seekg(0);
  std::vector<uint8_t> bytes(static_cast<size_t>(size));
  file.read(reinterpret_cast<char*>(bytes.data()), size);
  return bytes;
}

float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

int32_t f32_bits(float f) {
  int32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  return bits;
}

std::map<std::string, int64_t> read_meta(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::map<std::string, int64_t> meta;
  std::string key;
  int64_t value = 0;
  while (in >> key >> value) meta[key] = value;
  return meta;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: attention_runner_test CASE_DIR XCLBIN\n";
    return 2;
  }
  const std::string dir = argv[1];
  const std::string xclbin = argv[2];
  const auto meta = read_meta(dir + "/meta.txt");
  constexpr int HEADS = 8;
  const int D = static_cast<int>(meta.at("head_dim"));
  const int keys = static_cast<int>(meta.at("keys"));
  const int position = static_cast<int>(meta.at("position"));
  const int max_keys = static_cast<int>(meta.at("max_keys"));
  const int window = static_cast<int>(meta.at("window"));
  const int q_s0 = static_cast<int>(meta.at("q_scratch0_word"));
  const int q_s1 = static_cast<int>(meta.at("q_scratch1_word"));
  const int out0 = static_cast<int>(meta.at("out0_word"));
  const int out1 = static_cast<int>(meta.at("out1_word"));
  const int out_w = static_cast<int>(meta.at("out_w"));
  const int q_obj = static_cast<int>(meta.at("q_obj_words"));
  const int cache_row_off = static_cast<int>(meta.at("cache_row_word_offset"));

  auto io_bytes = read_file(dir + "/io.bin");
  auto cache_in = read_file(dir + "/cache_in.bin");
  auto configs_bytes = read_file(dir + "/configs.bin");
  auto expected_bytes = read_file(dir + "/expected_out.bin");
  auto expected_cache = read_file(dir + "/expected_cache_row.bin");

  if (io_bytes.size() % 4 || configs_bytes.size() % 4) {
    throw std::runtime_error("unaligned input file");
  }
  std::vector<uint32_t> io(io_bytes.size() / 4);
  std::memcpy(io.data(), io_bytes.data(), io_bytes.size());
  std::vector<uint32_t> configs(configs_bytes.size() / 4);
  std::memcpy(configs.data(), configs_bytes.data(), configs_bytes.size());

  using namespace spiral::next::cmd;
  constexpr int kGroups = 8;
  constexpr int kComputes = 4;
  const int kInputWords = static_cast<int>(io.size());
  const int q_payload_words = 6 * kBcW;
  const int gains_word = static_cast<int>(meta.at("gains_word"));
  const size_t q_bytes = static_cast<size_t>(q_obj) * 4;
  const size_t config_bytes = static_cast<size_t>(kBcW) * 4;
  Train train;
  train.attention_gains = Span{static_cast<size_t>(gains_word) * 4,
                               static_cast<size_t>(kBcW) * 4};
  train.attention_host_upload = Span{0, io.size() * 4};
  train.preprocess_tap_wrap =
      static_cast<uint32_t>(meta.at("preprocess_tap_wrap"));
  train.weights.resize(kGroups);
  train.waves.resize(2);
  Wave& pre = train.waves[0];
  pre.kind = WaveKind::preprocess;
  pre.groups.resize(kGroups);
  Wave& att = train.waves[1];
  att.kind = WaveKind::attention;
  att.groups.resize(kGroups);
  auto config_span = [&](int wave, int g) -> Span {
    return Span{
        static_cast<size_t>(wave * kGroups + g) * config_bytes, config_bytes};
  };
  for (int g = 0; g < kGroups; ++g) {
    Group& gp = pre.groups[g];
    gp.config = config_span(0, g);
    const bool active = (g == 0 || g == 4);
    if (active) {
      gp.input = Span{0, static_cast<size_t>(q_payload_words) * 4};
      const int side = g / 4;
      gp.output = Span{
          static_cast<size_t>(side == 0 ? q_s0 : q_s1) * 4, q_bytes};
    }
    Group& ga = att.groups[g];
    ga.config = config_span(1, g);
    const int side = g / 4;
    ga.input = Span{
        static_cast<size_t>(side == 0 ? q_s0 : q_s1) * 4, q_bytes};
    if (g == 3 || g == 7) {
      ga.output = Span{
          static_cast<size_t>(side == 0 ? out0 : out1) * 4, q_bytes};
    }
  }

  HostBuffers buffers;
  buffers.configs = configs.data();
  buffers.configs_bytes = configs.size() * 4;
  buffers.io = io.data();
  buffers.io_bytes = io.size() * 4;
  buffers.position = position;

  uint8_t dummy_weight = 0;
  WeightSource source;
  source.data = &dummy_weight;
  Runner runner(xclbin);
  if (cache_in.size() > runner.cache_bytes()) {
    throw std::runtime_error("cache fixture exceeds persistent cache");
  }
  runner.write_cache(cache_in.data(), cache_in.size(), 0);
  TrainWeights prepared = runner.prepare(train, &source, 1);
  // Submit twice to cover the ring-parity closure across repeated trains.
  for (int pass = 0; pass < 2; ++pass) {
    TrainTicket ticket = runner.submit(train, prepared, buffers);
    runner.wait(ticket);
  }

  // Verify persistent cache row written by preprocess.
  const size_t row_words = static_cast<size_t>(D);
  std::vector<uint16_t> got_row(row_words * 2, 0);
  runner.read_cache(got_row.data(), row_words * 4,
                    static_cast<size_t>(cache_row_off) * 4);
  const auto* want_row = reinterpret_cast<const uint16_t*>(expected_cache.data());
  float max_row = 0.0f;
  float max_row_ref = 1e-6f;
  for (size_t i = 0; i < got_row.size(); ++i) {
    const float a = bf16_to_f32(got_row[i]);
    const float b = bf16_to_f32(want_row[i]);
    max_row = std::max(max_row, std::fabs(a - b));
    max_row_ref = std::max(max_row_ref, std::fabs(b));
  }
  const float row_rel = max_row / max_row_ref;

  // Verify attention output heads from writer group output streams.
  const auto* expected = reinterpret_cast<const float*>(expected_bytes.data());
  const auto* io_bf16 = reinterpret_cast<const uint16_t*>(io.data());
  const int chunk_bf16 = out_w * 2;
  float max_err = 0.0f;
  float max_ref = 1e-6f;
  for (int side = 0; side < 2; ++side) {
    const int region = (side == 0 ? out0 : out1) * 2;
    for (int c = 0; c < kComputes; ++c) {
      const int head = side * 4 + c;
      for (int chunk = 0; chunk < 2; ++chunk) {
        const int dst = chunk * chunk_bf16;
        const int take = std::min(chunk_bf16, D - dst);
        if (take <= 0) break;
        const int src = region + (chunk * kComputes + c) * chunk_bf16;
        for (int i = 0; i < take; ++i) {
          const float got = bf16_to_f32(io_bf16[src + i]);
          const float ref = expected[head * D + dst + i];
          max_err = std::max(max_err, std::fabs(got - ref));
          max_ref = std::max(max_ref, std::fabs(ref));
        }
      }
    }
  }
  const float attn_rel = max_err / max_ref;
  std::cout << "D=" << D << " keys=" << keys << " pos=" << position
            << " attn_rel=" << attn_rel << " cache_row_rel=" << row_rel
            << "\n";
  if (!std::isfinite(attn_rel) || attn_rel > 0.02f) {
    std::cerr << "FAIL attention relative error " << attn_rel << "\n";
    return 1;
  }
  if (!std::isfinite(row_rel) || row_rel > 0.02f) {
    std::cerr << "FAIL cache row relative error " << row_rel << "\n";
    return 1;
  }
  std::cout << "PASS attention runner layer\n";
  return 0;
}
