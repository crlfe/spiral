// End-to-end test for the next-design Runner against the full 8x4 template.
//
// Builds a hand-written multi-wave Plan with every group active, prepares the
// split weights, submits and waits twice, and checks each group's four compute
// outputs.

#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

#include "runner.h"

namespace {

constexpr size_t kGroups = 8;
constexpr size_t kComputes = 4;
constexpr size_t kWaves = 3;
constexpr size_t kWords = 16;
constexpr size_t kInBytes = kWords * sizeof(uint32_t);
constexpr size_t kOutGroupWords = kComputes * kWords;
constexpr size_t kOutGroupBytes = kOutGroupWords * sizeof(uint32_t);
constexpr size_t kInputWords = kWaves * kGroups * kWords;
constexpr size_t kOutputWords = kWaves * kGroups * kOutGroupWords;
constexpr size_t kIoWords = kInputWords + kOutputWords;
constexpr size_t kGroupSplitWords = kWaves * kComputes * kWords;
constexpr size_t kGroupSplitBytes = kGroupSplitWords * sizeof(uint32_t);

size_t input_offset(size_t wave, size_t group) {
  return ((wave * kGroups + group) * kWords) * sizeof(uint32_t);
}

size_t output_offset(size_t wave, size_t group) {
  return (kInputWords + (wave * kGroups + group) * kOutGroupWords) *
         sizeof(uint32_t);
}

uint32_t input_value(size_t wave, size_t group, size_t word) {
  return static_cast<uint32_t>(100 + wave * 10 + group + word);
}

uint32_t split_value(size_t group, size_t wave, size_t compute, size_t word) {
  return static_cast<uint32_t>(
      10000 + group * 1000 + wave * 100 + compute * 10 + word);
}

int check_outputs(const uint32_t* io) {
  for (size_t wave = 0; wave < kWaves; ++wave) {
    for (size_t group = 0; group < kGroups; ++group) {
      const uint32_t* out =
          io + output_offset(wave, group) / sizeof(uint32_t);
      for (size_t compute = 0; compute < kComputes; ++compute) {
        for (size_t word = 0; word < kWords; ++word) {
          const uint32_t want = input_value(wave, group, word) +
                                split_value(group, wave, compute, word);
          const uint32_t got = out[compute * kWords + word];
          if (got != want) {
            std::cerr << "FAIL w" << wave << " g" << group << " c" << compute
                      << " word" << word << ": " << got << " want " << want
                      << "\n";
            return 1;
          }
        }
      }
    }
  }
  for (size_t wave = 0; wave < kWaves; ++wave) {
    for (size_t group = 0; group < kGroups; ++group) {
      const uint32_t* in = io + input_offset(wave, group) / sizeof(uint32_t);
      for (size_t word = 0; word < kWords; ++word) {
        if (in[word] != input_value(wave, group, word)) {
          std::cerr << "FAIL w" << wave << " g" << group << " input" << word
                    << " was overwritten\n";
          return 1;
        }
      }
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: runner_test XCLBIN\n";
    return 2;
  }

  std::array<uint32_t, kGroups * kGroupSplitWords> split{};
  for (size_t group = 0; group < kGroups; ++group) {
    for (size_t wave = 0; wave < kWaves; ++wave) {
      for (size_t compute = 0; compute < kComputes; ++compute) {
        for (size_t word = 0; word < kWords; ++word) {
          const size_t at = (group * kWaves * kComputes +
                             wave * kComputes + compute) *
                            kWords + word;
          split[at] = split_value(group, wave, compute, word);
        }
      }
    }
  }

  std::array<spiral::next::WeightSource, kGroups> sources{};
  for (size_t group = 0; group < kGroups; ++group) {
    sources[group].data = reinterpret_cast<const uint8_t*>(
        split.data() + group * kGroupSplitWords);
    sources[group].stride = static_cast<int64_t>(kGroupSplitBytes);
    sources[group].format = 0;
  }

  spiral::next::Train train;
  train.weights.resize(kGroups);
  for (size_t group = 0; group < kGroups; ++group) {
    train.weights[group] = {
        group * kGroupSplitBytes,
        kGroupSplitBytes,
    };
  }
  train.waves.resize(kWaves);
  for (size_t wave = 0; wave < kWaves; ++wave) {
    train.waves[wave].groups.resize(kGroups);
    for (size_t group = 0; group < kGroups; ++group) {
      train.waves[wave].groups[group].input = {
          input_offset(wave, group),
          kInBytes,
      };
      train.waves[wave].groups[group].output = {
          output_offset(wave, group),
          kOutGroupBytes,
      };
    }
  }

  std::array<uint32_t, kIoWords> io{};
  for (size_t wave = 0; wave < kWaves; ++wave) {
    for (size_t group = 0; group < kGroups; ++group) {
      uint32_t* in = io.data() + input_offset(wave, group) / sizeof(uint32_t);
      for (size_t word = 0; word < kWords; ++word) {
        in[word] = input_value(wave, group, word);
      }
    }
  }

  spiral::next::HostBuffers buffers;
  buffers.io = io.data();
  buffers.io_bytes = sizeof(io);

  spiral::next::Runner runner(argv[1]);
  spiral::next::TrainWeights weights =
      runner.prepare(train, sources.data(), sources.size());

  for (int iter = 0; iter < 2; ++iter) {
    std::memset(io.data() + kInputWords, 0,
                kOutputWords * sizeof(uint32_t));
    spiral::next::TrainTicket ticket = runner.submit(train, weights, buffers);
    runner.wait(ticket);
    if (const int status = check_outputs(io.data())) return status;
    const spiral::next::TrainTimings& timings = ticket.timings();
    if (timings.total_us <= 0 || timings.wait_us <= 0) {
      std::cerr << "FAIL missing timings\n";
      return 1;
    }
    std::cout << "iter " << iter << ": build " << timings.build_us
              << " us, upload " << timings.upload_us << " us, start "
              << timings.start_us << " us, wait " << timings.wait_us
              << " us, total " << timings.total_us << " us\n";
  }

  std::cout << "PASS: runner full 8x4 train\n";
  return 0;
}
