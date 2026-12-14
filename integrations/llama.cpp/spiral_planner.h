#pragma once

// GGML-facing train planner.
//
// This component lives in the llama.cpp integration because its input is the
// real ggml_cgraph during the backend's optimization pass. It deliberately
// does not define a second graph view: it walks ggml nodes and emits passive
// Train objects for the host runner.
//
// Add src/next/host to the include path (the integration CMake should export
// SPIRAL_NEXT_HOST_DIR). XRT and AIE stay out of this header; the runner owns
// them.
//
// This is an initial API sketch; no planner implementation is included.

#include <cstdint>

#include "plan.h"

struct ggml_cgraph;

namespace spiral::next {

struct PlannerOptions {
  bool fuse_prologues = true;    // norm/prelude into the consuming matmul
  bool fuse_epilogues = true;    // softcap/GEGLU/store into the producer
  bool allow_npu_attention = false;
  bool allow_npu_norm = false;
  bool allow_npu_rope = false;
  bool allow_npu_softmax = false;
  uint32_t max_waves = 0;        // 0: planner default
};

// Plan one backend graph into an execution-ordered Plan.
//
// Nodes that must run on the host, cannot be fused/placed, or select the next
// wave's weights end a train. The caller runs those host steps between the
// returned trains; they are not part of a Train's waves.
class Planner {
 public:
  explicit Planner(PlannerOptions options = {});

  Plan plan(const ggml_cgraph& graph) const;

 private:
  PlannerOptions options_;
};

}  // namespace spiral::next
