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

#include "layout.h"
#include "runner.h"
#include "train_template.h"

namespace {

constexpr size_t kVecs = 4;
constexpr size_t kBandCols = 16;

using spiral::next::Group;
using spiral::next::HostBuffers;
using spiral::next::Runner;
using spiral::next::Train;
using spiral::next::TrainTimings;
using spiral::next::TrainTicket;
using spiral::next::TrainWeights;
using spiral::next::WeightSource;


std::vector<uint8_t> read_file(const std::string& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) throw std::runtime_error("cannot open " + path);
  const std::streamsize size = file.tellg();
  file.seekg(0);
  std::vector<uint8_t> bytes(static_cast<size_t>(size));
  file.read(reinterpret_cast<char*>(bytes.data()), size);
  if (file.gcount() != size) {
    throw std::runtime_error("short read from " + path);
  }
  return bytes;
}

int check_outputs(const std::vector<uint32_t>& io, size_t waves,
                  const std::vector<std::vector<uint16_t>>& expected,
                  size_t idle_groups) {
  constexpr size_t kGroups = spiral::next::cmd::kGroups;
  constexpr size_t kComputes = spiral::next::cmd::kComputes;
  constexpr size_t kRingSlots = spiral::next::cmd::kRingSlots;
  constexpr size_t kBcW = spiral::next::cmd::kBcW;
  constexpr size_t kOutW = spiral::next::cmd::kOutW;
  constexpr size_t kInputObjects = 3;
  const size_t input_words = waves * kGroups * kInputObjects * kBcW;
  const auto* bits = reinterpret_cast<const uint16_t*>(io.data());
  const size_t wave = waves - 1;
  const bool long_reduction = waves > 3;
  std::vector<uint16_t> logical(kVecs * kBandCols);
  for (size_t group = 0; group < kGroups - idle_groups; ++group) {
    const size_t seed = wave * kGroups + group;
    const size_t out_base =
        (input_words + seed * kRingSlots * kComputes * kOutW) * 2;
    for (size_t slot = 0; slot < kRingSlots; ++slot) {
      for (size_t compute = 0; compute < kComputes; ++compute) {
        const uint16_t* out =
            bits + out_base + (slot * kComputes + compute) * kOutW * 2;
        spiral::next::unpack_band_tile(out, kVecs, kBandCols, logical.data(),
                                       kBandCols, 0);
        const auto& want =
            expected[(group * kRingSlots + slot) * kComputes + compute];
        for (size_t i = 0; i < want.size(); ++i) {
          const int delta = std::abs(static_cast<int>(logical[i]) -
                                     static_cast<int>(want[i]));
          if (logical[i] != want[i] && !(long_reduction && delta <= 1)) {
            std::cerr << "FAIL final w" << wave << " g" << group << " s"
                      << slot << " c" << compute << " i" << i << ": "
                      << logical[i] << " want " << want[i] << "\n";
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
  if (argc < 5) {
    std::cerr << "usage: runner_test XCLBIN WAVES CASE_DIR FORMAT [IDLE]\n";
    return 2;
  }
  const size_t waves = std::stoul(argv[2]);
  const std::string case_dir = argv[3];
  const int format = std::stoi(argv[4]);
  const size_t idle_groups = argc > 5 ? std::stoul(argv[5]) : 0;
  constexpr size_t kGroups = spiral::next::cmd::kGroups;
  constexpr size_t kComputes = spiral::next::cmd::kComputes;
  constexpr size_t kRingSlots = spiral::next::cmd::kRingSlots;
  constexpr size_t kBcW = spiral::next::cmd::kBcW;
  constexpr size_t kSpW = spiral::next::cmd::kSpW;
  constexpr size_t kOutW = spiral::next::cmd::kOutW;
  if (kGroups < 1 || kComputes < 1 || waves < 1) {
    std::cerr << "invalid generated topology\n";
    return 2;
  }

  const auto inputs = read_file(case_dir + "/inputs.bin");
  std::vector<std::vector<uint8_t>> canonical(
      kGroups * kRingSlots * kComputes);
  std::vector<std::vector<uint16_t>> expected(
      kGroups * kRingSlots * kComputes);
  for (size_t group = 0; group < kGroups; ++group) {
    for (size_t slot = 0; slot < kRingSlots; ++slot) {
      for (size_t compute = 0; compute < kComputes; ++compute) {
        const size_t index =
            (group * kRingSlots + slot) * kComputes + compute;
        const std::string stem = std::to_string(group) + "_" +
                                 std::to_string(slot) + "_" +
                                 std::to_string(compute);
        canonical[index] = read_file(case_dir + "/weights_" + stem + ".bin");
        const auto bytes = read_file(case_dir + "/expected_" + stem + ".bin");
        expected[index].resize(bytes.size() / 2);
        std::memcpy(expected[index].data(), bytes.data(), bytes.size());
      }
    }
  }

  const size_t tile_bytes = (format == 2) ? 576 : 3392;
  const size_t tile_words = tile_bytes / 4;
  const size_t slot_bytes = kSpW * 4;
  const size_t object_tiles = slot_bytes / tile_bytes;
  const size_t stream_words = waves * kRingSlots * tile_words;
  const size_t slots =
      (stream_words * 4 + slot_bytes - 1) / slot_bytes;
  const size_t usable_words = slots * kSpW;
  const uint32_t tail_words =
      static_cast<uint32_t>(usable_words - stream_words);
  const size_t group_weight_bytes = kComputes * slots * slot_bytes;

  std::vector<WeightSource> sources(kGroups * kRingSlots * kComputes);
  for (size_t group = 0; group < kGroups; ++group) {
    for (size_t slot = 0; slot < kRingSlots; ++slot) {
      for (size_t compute = 0; compute < kComputes; ++compute) {
        const size_t index =
            (group * kRingSlots + slot) * kComputes + compute;
        sources[index].data = canonical[index].data();
        sources[index].stride = canonical[index].size() / 16;
        sources[index].format = format;
        sources[index].rows =
            (format == 2)
                ? static_cast<int32_t>(sources[index].stride / 18 * 32)
                : static_cast<int32_t>(sources[index].stride / 210 * 256);
        sources[index].cols = 16;
        sources[index].group = static_cast<int32_t>(group);
        sources[index].slot = static_cast<int32_t>(slot);
        sources[index].compute = static_cast<int32_t>(compute);
      }
    }
  }

  Train train;
  train.weights.resize(kGroups);
  for (size_t group = 0; group < kGroups; ++group) {
    train.weights[group] =
        group < kGroups - idle_groups
            ? spiral::next::Span{group * group_weight_bytes, group_weight_bytes}
            : spiral::next::Span{};
  }
  train.waves.resize(waves);
  constexpr size_t kInputObjects = 3;
  const size_t input_words = waves * kGroups * kInputObjects * kBcW;
  const size_t output_words =
      waves * kGroups * spiral::next::cmd::kRingSlots * kComputes * kOutW;
  for (size_t wave = 0; wave < waves; ++wave) {
    train.waves[wave].groups.resize(kGroups);
    for (size_t group = 0; group < kGroups; ++group) {
      const size_t seed = wave * kGroups + group;
      const size_t input_seed = seed * kInputObjects;
      Group& dst = train.waves[wave].groups[group];
      if (group >= kGroups - idle_groups) continue;
      dst.config = {seed * kBcW * 4, kBcW * 4};
      dst.input = {input_seed * kBcW * 4, kInputObjects * kBcW * 4};
      dst.output = {
          (input_words + seed * spiral::next::cmd::kRingSlots * kComputes *
                             kOutW) * 4,
          spiral::next::cmd::kRingSlots * kComputes * kOutW * 4};
    }
  }

  std::vector<uint32_t> configs(waves * kGroups * kBcW, 0);
  for (size_t wave = 0; wave < waves; ++wave) {
    for (size_t group = 0; group < kGroups; ++group) {
      const size_t seed = wave * kGroups + group;
      uint32_t* cfg = configs.data() + seed * kBcW;
      cfg[0] = format;
      cfg[1] = (wave == 0) ? 1 : 0;
      cfg[2] = (wave + 1 == waves) ? 1 : 0;
      cfg[3] = 1;
      cfg[4] = static_cast<uint32_t>(object_tiles);
      cfg[5] = static_cast<uint32_t>(object_tiles * tile_words);
      cfg[6] = 1;
      cfg[7] = 1;
      cfg[8] = 1;
      cfg[10] = 1;
      cfg[11] = 0;
      cfg[12] = 1;
      cfg[16 + group] = 1;
      cfg[24 + group] = tail_words;
      cfg[32 + group] = 1;  // object count
      cfg[40 + group] = 0;  // object pairs
      cfg[48 + group] = 1;  // object odd
      cfg[56 + group] = 0;  // tail object first tile
      cfg[64 + group] = 1;  // tail object tiles
      cfg[72 + group] = static_cast<uint32_t>(tile_words);
      cfg[80 + group] = 1;  // active output chunks
    }
  }

  std::vector<uint32_t> io(input_words + output_words, 0);
  auto* io_bytes = reinterpret_cast<uint8_t*>(io.data());
  const size_t input_object_bytes = kBcW * 4;
  const size_t k_step_rows = input_object_bytes / (kVecs * 2);
  const size_t k_total_rows = waves * k_step_rows;
  if (inputs.size() < kVecs * k_total_rows * 2) {
    throw std::runtime_error("input fixture is too short");
  }
  const auto* input_bits = reinterpret_cast<const uint16_t*>(inputs.data());
  std::vector<uint16_t> packed_step(input_object_bytes / 2);
  for (size_t wave = 0; wave < waves; ++wave) {
    spiral::next::pack_inputs(input_bits, kVecs, k_total_rows,
                              wave * k_step_rows, k_step_rows,
                              packed_step.data());
    for (size_t group = 0; group < kGroups - idle_groups; ++group) {
      const size_t seed = (wave * kGroups + group) * kInputObjects;
      std::memcpy(io_bytes + seed * input_object_bytes, packed_step.data(),
                  input_object_bytes);
    }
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
    if (const int status = check_outputs(io, waves, expected, idle_groups)) {
      return status;
    }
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

  // Two calls in flight use separate slots from the runner's buffer pool.
  std::vector<uint32_t> io2 = io;
  std::fill(io.begin() + input_words, io.end(), 0);
  std::fill(io2.begin() + input_words, io2.end(), 0);
  HostBuffers buffers2 = buffers;
  buffers2.io = io2.data();
  TrainTicket ticket1 = runner.submit(train, prepared, buffers);
  TrainTicket ticket2 = runner.submit(train, prepared, buffers2);
  runner.wait(ticket1);
  if (const int status = check_outputs(io, waves, expected, idle_groups)) {
    return status;
  }
  runner.wait(ticket2);
  if (const int status = check_outputs(io2, waves, expected, idle_groups)) {
    return status;
  }

  std::cout << "PASS: format " << format << " " << kGroups << "x"
            << kComputes << ", " << waves << " waves, two in flight\n";
  return 0;
}
