#pragma once

// Train runner: the C++ counterpart of the current `spiral::Program` API, at
// train granularity. It owns the loaded design, the BOs, command construction
// and dispatch; callers hand it a passive Train and prepared weights.
//
// XRT stays in runner.cc, behind the pimpl.
//
// The implementation consumes the generated 8x4 command template and its
// Q4_0 or Q6_K compute program. A train's waves are reduction steps; config
// word 1 clears the persistent accumulator. All groups must be active in every
// wave; the remaining format/epilogue variants fill in as the template grows.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "plan.h"

namespace spiral::next {

// Host-side inputs for one train. The runner owns the device-side config,
// weight and combined broadcast/output buffers; configs and io point at the
// caller's regions that are copied into them. Prepared weights come from
// TrainWeights.
struct HostBuffers {
  const void* configs = nullptr;
  size_t configs_bytes = 0;
  void* io = nullptr;
  size_t io_bytes = 0;
  // Current decode token position for attention cache/ring/valid-count logic.
  int32_t position = 0;
};

// Prepared train weights: per-group weight spans, already repacked from the
// canonical WeightSource bytes into the row-tail object layout.
class TrainWeights {
 public:
  TrainWeights();
  ~TrainWeights();

  TrainWeights(TrainWeights&&) noexcept;
  TrainWeights& operator=(TrainWeights&&) noexcept;
  TrainWeights(const TrainWeights&) = delete;
  TrainWeights& operator=(const TrainWeights&) = delete;

 private:
  friend class Runner;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

struct TrainTimings {
  double build_us = 0;    // plan scan + command patch
  double upload_us = 0;   // host buffers/weights to the device
  double start_us = 0;
  double wait_us = 0;
  double sync_us = 0;
  double total_us = 0;
  std::vector<double> wave_us;
};

// One train in flight. submit() returns a ticket and wait() releases it.
class TrainTicket {
 public:
  TrainTicket();
  ~TrainTicket();

  TrainTicket(TrainTicket&&) noexcept;
  TrainTicket& operator=(TrainTicket&&) noexcept;
  TrainTicket(const TrainTicket&) = delete;
  TrainTicket& operator=(const TrainTicket&) = delete;

  const TrainTimings& timings() const;

 private:
  friend class Runner;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Canonical weight bytes for one source tensor. The runner repacks these into
// the train's weight buffer; the plan only describes the destination.
//
// The Q4_0/Q6_K path packs each reduction tile from one or two canonical
// sources and maps the tiles to split slots in wave order. A zero rows/cols
// falls back to copying already-prepared bytes.
struct WeightSource {
  const uint8_t* data = nullptr;
  int64_t stride = 0;           // bytes per weights column
  int32_t format = 0;           // ggml_type, mapped by the runner
  int32_t rows = 0;             // canonical reduction rows
  int32_t cols = 0;             // canonical output columns
  int32_t group = -1;           // -1: every group
  int32_t slot = -1;            // -1: every output band
  int32_t compute = -1;         // -1: every compute in the group
  int32_t col_tile = -1;        // -1: every column tile for that compute
  int32_t chunk = -1;           // -1: every repeated column chunk
  // Optional reduction-row permutation for attention output projections.
  // 0 keeps canonical row-tile order; 1 matches the D=512 attention writer
  // layout [head halves interleaved by chunk].
  int32_t row_layout = 0;
};

class Runner {
 public:
  // artifact is the xclbin/PDI bundle for the fixed design.
  explicit Runner(std::string artifact);
  ~Runner();

  Runner(Runner&&) noexcept;
  Runner& operator=(Runner&&) noexcept;
  Runner(const Runner&) = delete;
  Runner& operator=(const Runner&) = delete;

  // Repack the canonical weight sources into this train's weight buffer. The
  // group weight spans address the resulting stream.
  TrainWeights prepare(const Train& train, const WeightSource* sources,
                       size_t count);

  // Start a train and return without waiting. The host config/io buffers and
  // the prepared weights must stay valid until wait().
  TrainTicket submit(const Train& train, const TrainWeights& weights,
                     const HostBuffers& buffers);

  // Wait for a submitted train, sync outputs, and fill the ticket's timings.
  void wait(TrainTicket& ticket);

  // Persistent host cache BO shared across train submissions. The device
  // accesses it as a runtime buffer argument; CPU access is only for the
  // prefill handoff or final inspection, never during decode submits.
  size_t cache_bytes() const;
  void write_cache(const void* source, size_t bytes, size_t offset = 0);
  void read_cache(void* dest, size_t bytes, size_t offset = 0);

 private:
  struct Impl;
  std::shared_ptr<Impl> impl_;
};

}  // namespace spiral::next
