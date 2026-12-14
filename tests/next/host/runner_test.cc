// End-to-end test for the next-design Runner with a real Q4_0 tile.
//
// The generated header supplies the topology. The test reads a deterministic
// 64-row x 16-column Q4_0 fixture (packed weights, packed inputs and bf16
// reference), repeats it for every group/wave/compute, and checks each output.

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "runner.h"
#include "train_template.h"

namespace {

using spiral::next::Group;
using spiral::next::HostBuffers;
using spiral::next::Runner;
using spiral::next::Train;
using spiral::next::TrainTimings;
using spiral::next::TrainTicket;
using spiral::next::TrainWeights;
using spiral::next::WeightSource;

constexpr size_t kQ4TileBytes = 576;
constexpr size_t kQ4InputBytes = 512;
constexpr size_t kQ4ExpectedBytes = 128;
constexpr size_t kQ4SplitBytes = 2304;
constexpr size_t kRingSlots = 2;

static_assert(spiral::next::cmd::kSpW * 4 == kQ4SplitBytes,
              "split object must match the generated split slot");
static_assert(spiral::next::cmd::kOutW * 2 == kQ4ExpectedBytes / 2,
              "output object must hold 64 bf16 values");

std::vector<uint8_t> read_bytes(const std::string& path, size_t size) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("cannot open " + path);
  std::vector<uint8_t> bytes(size);
  file.read(reinterpret_cast<char*>(bytes.data()), bytes.size());
  if (file.gcount() != static_cast<std::streamsize>(size)) {
    throw std::runtime_error("short read from " + path);
  }
  return bytes;
}

int check_outputs(const std::vector<uint32_t>& io, size_t waves,
                  const std::vector<uint16_t>& expected) {
  constexpr size_t kGroups = spiral::next::cmd::kGroups;
  constexpr size_t kComputes = spiral::next::cmd::kComputes;
  constexpr size_t kBcW = spiral::next::cmd::kBcW;
  constexpr size_t kOutW = spiral::next::cmd::kOutW;
  const size_t input_words = waves * kGroups * kBcW;
  const auto* bits = reinterpret_cast<const uint16_t*>(io.data());
  for (size_t wave = 0; wave < waves; ++wave) {
    for (size_t group = 0; group < kGroups; ++group) {
      const size_t seed = wave * kGroups + group;
      const size_t out_base = (input_words + seed * kComputes * kOutW) * 2;
      for (size_t compute = 0; compute < kComputes; ++compute) {
        const uint16_t* out = bits + out_base + compute * kOutW * 2;
        for (size_t i = 0; i < expected.size(); ++i) {
          if (out[i] != expected[i]) {
            std::cerr << "FAIL w" << wave << " g" << group << " c" << compute
                      << " i" << i << ": " << out[i] << " want " << expected[i]
                      << "\n";
            return 1;
          }
        }
      }
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "usage: runner_test XCLBIN WAVES CASE_DIR\n";
    return 2;
  }
  const size_t waves = std::stoul(argv[2]);
  const std::string case_dir = argv[3];
  constexpr size_t kGroups = spiral::next::cmd::kGroups;
  constexpr size_t kComputes = spiral::next::cmd::kComputes;
  constexpr size_t kBcW = spiral::next::cmd::kBcW;
  constexpr size_t kSpW = spiral::next::cmd::kSpW;
  (void)kSpW;
  constexpr size_t kOutW = spiral::next::cmd::kOutW;
  if (kGroups < 1 || kComputes < 1 || waves < 1) {
    std::cerr << "invalid generated topology\n";
    return 2;
  }

  const auto weights = read_bytes(case_dir + "/weights.bin", kQ4TileBytes);
  const auto inputs = read_bytes(case_dir + "/inputs.bin", kQ4InputBytes);
  const auto expected_bytes =
      read_bytes(case_dir + "/expected.bin", kQ4ExpectedBytes);
  std::vector<uint16_t> expected(kQ4ExpectedBytes / 2);
  std::memcpy(expected.data(), expected_bytes.data(), expected_bytes.size());

  const size_t group_weight_words = waves * kRingSlots * kComputes * kSpW;
  const size_t group_weight_bytes = group_weight_words * 4;
  std::vector<uint32_t> weight_words(kGroups * group_weight_words, 0);
  auto* weight_bytes = reinterpret_cast<uint8_t*>(weight_words.data());
  for (size_t group = 0; group < kGroups; ++group) {
    for (size_t wave = 0; wave < waves; ++wave) {
      for (size_t slot = 0; slot < kRingSlots; ++slot) {
        for (size_t compute = 0; compute < kComputes; ++compute) {
          const size_t at =
              (((group * waves + wave) * kRingSlots + slot) * kComputes +
               compute) *
              kQ4SplitBytes;
          std::memcpy(weight_bytes + at, weights.data(), weights.size());
        }
      }
    }
  }

  std::vector<WeightSource> sources(kGroups);
  for (size_t group = 0; group < kGroups; ++group) {
    sources[group].data = weight_bytes + group * group_weight_bytes;
    sources[group].stride = static_cast<int64_t>(group_weight_bytes);
    sources[group].format = 2;
  }

  Train train;
  train.weights.resize(kGroups);
  for (size_t group = 0; group < kGroups; ++group) {
    train.weights[group] = {group * group_weight_bytes, group_weight_bytes};
  }
  train.waves.resize(waves);
  const size_t input_words = waves * kGroups * kBcW;
  const size_t output_words = waves * kGroups * kComputes * kOutW;
  for (size_t wave = 0; wave < waves; ++wave) {
    train.waves[wave].groups.resize(kGroups);
    for (size_t group = 0; group < kGroups; ++group) {
      const size_t seed = wave * kGroups + group;
      Group& dst = train.waves[wave].groups[group];
      dst.config = {seed * kBcW * 4, kBcW * 4};
      dst.input = {seed * kBcW * 4, kBcW * 4};
      dst.output = {(input_words + seed * kComputes * kOutW) * 4,
                    kComputes * kOutW * 4};
    }
  }

  std::vector<uint32_t> configs(waves * kGroups * kBcW, 0);
  for (size_t seed = 0; seed < waves * kGroups; ++seed) {
    configs[seed * kBcW] = 2;  // ggml_type Q4_0
  }

  std::vector<uint32_t> io(input_words + output_words, 0);
  auto* io_bytes = reinterpret_cast<uint8_t*>(io.data());
  for (size_t seed = 0; seed < waves * kGroups; ++seed) {
    std::memcpy(io_bytes + seed * kBcW * 4, inputs.data(), inputs.size());
  }

  HostBuffers buffers;
  buffers.configs = configs.data();
  buffers.configs_bytes = configs.size() * sizeof(uint32_t);
  buffers.io = io.data();
  buffers.io_bytes = io.size() * sizeof(uint32_t);

  Runner runner(argv[1]);
  TrainWeights prepared = runner.prepare(train, sources.data(), sources.size());

  for (int iter = 0; iter < 2; ++iter) {
    std::fill(io.begin() + input_words, io.end(), 0);
    TrainTicket ticket = runner.submit(train, prepared, buffers);
    runner.wait(ticket);
    if (const int status = check_outputs(io, waves, expected)) return status;
    const TrainTimings& timings = ticket.timings();
    if (timings.total_us <= 0 || timings.wait_us <= 0) {
      std::cerr << "FAIL missing timings\n";
      return 1;
    }
    std::cout << "iter " << iter << ": build " << timings.build_us
              << " us, upload " << timings.upload_us << " us, start "
              << timings.start_us << " us, wait " << timings.wait_us
              << " us, total " << timings.total_us << " us\n";
  }

  std::cout << "PASS: Q4_0 " << kGroups << "x" << kComputes << ", "
            << waves << " waves\n";
  return 0;
}
