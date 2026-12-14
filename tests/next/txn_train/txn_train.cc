// Train-level control program assembled from generated chunks.
//
// Reads the header and chunks emitted by build_chunks.py, copies one wave
// block per wave, patches the split/broadcast/drain offsets, uploads the
// instruction stream and runs it with the generated xclbin.
//
// Build and run through run.py; this program expects the build directory as
// its first argument.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>

#include "insts_chunks.h"

namespace {

constexpr uint32_t kRunOpcode = 3;
constexpr int kTimeoutMs = 60000;
constexpr int kMaxTestWaves = 512;

using Clock = std::chrono::steady_clock;

double elapsed_us(Clock::time_point start) {
  return std::chrono::duration<double, std::micro>(Clock::now() - start)
      .count();
}

void patch_word(std::vector<uint32_t>& words, size_t at, uint64_t value) {
  words.at(at) = static_cast<uint32_t>(value & 0xFFFFFFFFu);
  words.at(at + 1) = static_cast<uint32_t>((value >> 32) & 0xFFFFFFFFu);
}

std::vector<uint32_t> build_command(int waves, int max_waves) {
  using namespace txn_train;
  std::vector<uint32_t> words(kHeader, kHeader + 4);
  std::vector<uint32_t> prelude(kPrelude, kPrelude + sizeof(kPrelude) / 4);
  for (const Patch& patch : kPreludePatches) {
    patch_word(prelude, patch.length_word, static_cast<uint64_t>(waves) * kSpW);
    patch_word(prelude, patch.offset_word,
               static_cast<uint64_t>(patch.group) * max_waves * kSpW * 4);
  }
  words.insert(words.end(), prelude.begin(), prelude.end());

  for (int wave = 0; wave < waves; ++wave) {
    std::vector<uint32_t> block(kGroup, kGroup + sizeof(kGroup) / 4);
    for (const Patch& patch : kGroupPatches) {
      const int g = patch.group;
      int dest = wave + 1;
      if (patch.kind == kBcast) {
        patch_word(
            block, patch.offset_word,
            static_cast<uint64_t>(g * (max_waves + 1) + wave) * kBcW * 4);
      } else if (patch.kind == kOut) {
        if (dest >= waves) dest = max_waves;
        patch_word(
            block, patch.offset_word,
            static_cast<uint64_t>(g * (max_waves + 1) + dest) * kBcW * 4);
      }
    }
    words.insert(words.end(), block.begin(), block.end());
  }
  words.insert(words.end(), kEpilogue, kEpilogue + sizeof(kEpilogue) / 4);

  words[2] = kPreludeOps + waves * kGroupOps + kEpilogueOps;
  words[3] = static_cast<uint32_t>(4 * words.size());
  return words;
}

void fill_host(std::vector<uint32_t>& buf, std::vector<uint32_t>& split,
               int waves, int max_waves) {
  using namespace txn_train;
  std::fill(buf.begin(), buf.end(), 0);
  std::fill(split.begin(), split.end(), 0);
  for (int g = 0; g < kGroups; ++g) {
    const uint32_t initial = 100 * (g + 1);
    const size_t at = static_cast<size_t>(g * (max_waves + 1)) * kBcW;
    std::fill(buf.begin() + at, buf.begin() + at + kBcW, initial);
    for (int wave = 0; wave < waves; ++wave) {
      const uint32_t value = 1000 * (g + 1) + 10 * wave;
      const size_t sat =
          static_cast<size_t>(g * max_waves + wave) * kSpW;
      std::fill(split.begin() + sat, split.begin() + sat + kSpW, value);
    }
  }
}

int check(const std::vector<uint32_t>& buf, int waves, int max_waves) {
  using namespace txn_train;
  for (int g = 0; g < kGroups; ++g) {
    uint32_t total = 100 * (g + 1);
    for (int wave = 0; wave < waves; ++wave) {
      total += 1000 * (g + 1) + 10 * wave;
      const int slot = (wave + 1 == waves) ? max_waves : wave + 1;
      const size_t at =
          static_cast<size_t>(g * (max_waves + 1) + slot) * kBcW;
      if (buf.at(at) != total) {
        std::cerr << "FAIL group " << g << " wave " << wave << ": "
                  << buf.at(at) << " want " << total << "\n";
        return 1;
      }
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: txn_train XCLBIN WAVES [ITERS]\n";
    return 2;
  }
  const std::string xclbin_path = argv[1];
  const int waves = std::stoi(argv[2]);
  const int iters = argc > 3 ? std::stoi(argv[3]) : 20;
  if (waves < 1 || waves > kMaxTestWaves) {
    throw std::runtime_error("waves outside 1..kMaxTestWaves");
  }

  const int max_waves = std::max(txn_train::kMaxWaves, waves);
  auto command = build_command(waves, max_waves);
  std::vector<uint32_t> buf(static_cast<size_t>(txn_train::kGroups) *
                            (max_waves + 1) * txn_train::kBcW);
  std::vector<uint32_t> split(static_cast<size_t>(txn_train::kGroups) *
                              max_waves * txn_train::kSpW);
  fill_host(buf, split, waves, max_waves);

  xrt::device device(0);
  xrt::xclbin xclbin(xclbin_path);
  device.register_xclbin(xclbin);
  xrt::hw_context context(device, xclbin.get_uuid());
  xrt::kernel kernel(context, "MLIR_AIE");

  xrt::bo insts(device, command.size() * 4, xrt::bo::flags::cacheable,
                kernel.group_id(1));
  std::memcpy(insts.map<void*>(), command.data(), command.size() * 4);
  insts.sync(XCL_BO_SYNC_BO_TO_DEVICE);

  xrt::bo buf_bo(device, buf.size() * 4, xrt::bo::flags::host_only,
                 kernel.group_id(3));
  xrt::bo split_bo(device, split.size() * 4, xrt::bo::flags::host_only,
                   kernel.group_id(4));
  std::memcpy(buf_bo.map<void*>(), buf.data(), buf.size() * 4);
  std::memcpy(split_bo.map<void*>(), split.data(), split.size() * 4);
  buf_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  split_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);

  xrt::run run(kernel);
  run.set_arg(0, kRunOpcode);
  run.set_arg(1, insts);
  run.set_arg(2, static_cast<uint32_t>(command.size() * 4));
  run.set_arg(3, buf_bo);
  run.set_arg(4, split_bo);

  constexpr int kHookup = 5;
  for (int i = 0; i < kHookup; ++i) {
    run.start();
    run.wait2(std::chrono::milliseconds(kTimeoutMs));
  }
  double total_us = 0;
  double min_us = 1e18;
  for (int i = 0; i < iters; ++i) {
    auto start = Clock::now();
    run.start();
    run.wait2(std::chrono::milliseconds(kTimeoutMs));
    const double us = elapsed_us(start);
    total_us += us;
    if (us < min_us) min_us = us;
  }
  buf_bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
  const auto* got = buf_bo.map<const uint32_t*>();
  std::vector<uint32_t> result(got, got + buf.size());

  if (const int status = check(result, waves, max_waves)) {
    return status;
  }
  const double avg = total_us / iters;
  std::cout << "PASS: " << waves << " waves, " << iters << " iterations, "
            << "avg " << avg << " us (" << avg / waves << " us/wave), min "
            << min_us << " us\n";
  return 0;
}
