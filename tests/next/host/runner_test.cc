// End-to-end test for the next-design Runner against the one-group template.
//
// Builds a hand-written one-train, one-wave, one-group Plan, prepares the
// split weights, submits and waits twice, and checks the output region.

#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

#include "runner.h"

namespace {

constexpr size_t kWords = 16;
constexpr size_t kInBytes = kWords * sizeof(uint32_t);
constexpr size_t kOutBytes = kWords * sizeof(uint32_t);

int check_output(const uint32_t* io, uint32_t want) {
  for (size_t i = 0; i < kWords; ++i) {
    const uint32_t got = io[kWords + i];
    if (got != want) {
      std::cerr << "FAIL output[" << i << "]=" << got << " want " << want
                << "\n";
      return 1;
    }
  }
  for (size_t i = 0; i < kWords; ++i) {
    if (io[i] != 100) {
      std::cerr << "FAIL input[" << i << "] was overwritten: " << io[i]
                << "\n";
      return 1;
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

  uint32_t split[kWords];
  for (uint32_t& value : split) value = 1000;

  spiral::next::WeightSource source;
  source.data = reinterpret_cast<const uint8_t*>(split);
  source.stride = static_cast<int64_t>(sizeof(split));
  source.format = 0;

  spiral::next::Train train;
  train.weights.push_back({0, kInBytes});
  spiral::next::Wave wave;
  wave.groups.resize(1);
  wave.groups[0].input = {0, kInBytes};
  wave.groups[0].output = {kInBytes, kOutBytes};
  train.waves.push_back(wave);

  spiral::next::Plan plan;
  plan.trains.push_back(train);

  uint32_t io[2 * kWords];
  for (size_t i = 0; i < kWords; ++i) {
    io[i] = 100;
    io[kWords + i] = 0;
  }

  spiral::next::HostBuffers buffers;
  buffers.io = io;
  buffers.io_bytes = sizeof(io);

  spiral::next::Runner runner(argv[1]);
  spiral::next::TrainWeights weights =
      runner.prepare(plan.trains[0], &source, 1);

  for (int iter = 0; iter < 2; ++iter) {
    for (size_t i = 0; i < kWords; ++i) io[kWords + i] = 0;
    spiral::next::TrainTicket ticket =
        runner.submit(plan.trains[0], weights, buffers);
    runner.wait(ticket);
    if (const int status = check_output(io, 1100)) return status;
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

  std::cout << "PASS: runner one-group train\n";
  return 0;
}
