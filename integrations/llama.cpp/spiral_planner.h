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
// The initial planner only handles Q4_0 MUL_MAT nodes without fusion.

#include <cstdint>
#include <vector>

#include "runner.h"

struct ggml_cgraph;
struct ggml_tensor;

namespace spiral::next {

struct PlannerOptions {
  bool fuse_prologues = true;    // norm/prelude into the consuming matmul
  bool fuse_epilogues = true;    // softcap/GEGLU/store into the producer
  bool allow_npu_attention = true;
  bool allow_npu_norm = false;
  bool allow_npu_rope = false;
  bool allow_npu_softmax = false;
  uint32_t max_waves = 0;        // 0: planner default
};

struct PlannedOutput {
  int32_t node_index = -1;
  int32_t group = -1;
  int32_t band = 0;
  int32_t compute = 0;
  int32_t col_tile = 0;
  size_t io_offset = 0;
  int64_t column_offset = 0;
};

// Runtime geometry selected for one planned train. Physical template buffers
// are sized independently; the geometry must fit the template budgets.
struct TrainGeometry {
  int32_t batch_rows = 1;
  int32_t wave_rows = 0;
  int32_t output_col_tiles = 0;
  int32_t max_col_tiles = 0;
};

// RMSNorm gain prelude fused into a consuming Q4 matmul. The raw activation
// and gain are packed per K block; the norm/mul nodes are skipped on the host.
struct PrenormInfo {
  bool enabled = false;
  const ggml_tensor* raw_input = nullptr;
  const ggml_tensor* gain = nullptr;
  const ggml_tensor* norm_node = nullptr;
  const ggml_tensor* mul_node = nullptr;
  float eps = 0.0f;
};

// Runtime attention host data for a fused attention train. All offsets are
// byte offsets in the train's IO buffer.
struct AttentionTrainInfo {
  bool enabled = false;
  int32_t head_dim = 0;
  int32_t rope_node_index = -1;
  int32_t q_norm_mul_node = -1;
  int32_t k_norm_mul_node = -1;
  bool vector_gain = false;
  size_t rope_offset_bytes = 0;
  size_t gains_offset_bytes = 0;
  int32_t rope_words_per_slot = 0;
};

// One host-ready train: passive plan data, canonical weight sources, the
// config buffer contents, and the IO buffer size.
struct PlannedTrain {
  int32_t node_index = -1;
  std::vector<int32_t> node_indices;
  std::vector<int32_t> skipped_nodes;
  // Per-wave flag: 1 means the wave reads the previous wave's drained output
  // instead of the host activation input.
  std::vector<uint8_t> wave_chained_input;
  PrenormInfo prenorm;
  AttentionTrainInfo attention;
  const ggml_tensor* input_tensor = nullptr;
  TrainGeometry geometry;
  int64_t column_offset = 0;
  std::vector<int32_t> active_col_tiles;
  std::vector<PlannedOutput> outputs;
  Train train;
  std::vector<WeightSource> weights;
  std::vector<uint32_t> config_words;
  size_t io_bytes = 0;
};

// One backend graph, split into independently runnable trains.
struct PlannedGraph {
  std::vector<PlannedTrain> trains;
};

// Plan one backend graph into execution-ordered trains.
//
// This initial minimal planner handles only supported Q4_0 MUL_MAT nodes. It
// does not fuse prologues/epilogues or form chains. Each supported node becomes
// one train; the caller runs the remaining graph nodes through its CPU
// fallback.
class Planner {
 public:
  explicit Planner(PlannerOptions options = {});

  PlannedGraph plan(const ggml_cgraph& graph) const;

 private:
  PlannerOptions options_;
};

}  // namespace spiral::next
