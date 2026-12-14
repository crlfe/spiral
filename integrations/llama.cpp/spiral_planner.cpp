// Minimal GGML graph planner for the next-design train runner.

#include "spiral_planner.h"

#include "ggml-impl.h"
#include "train_template.h"

#include <stdexcept>

namespace spiral::next {
namespace {

constexpr int32_t kTileRows = 64;
constexpr int32_t kTileCols = 16;
constexpr int32_t kFormatQ4_0 = 2;
constexpr size_t kInputBytes = cmd::kBcW * 4;
constexpr size_t kConfigBytes = cmd::kBcW * 4;
constexpr size_t kOutputBytes = cmd::kOutW * 4;

}  // namespace

Planner::Planner(PlannerOptions options) : options_(options) {}

PlannedGraph Planner::plan(const ggml_cgraph& graph) const {
  PlannedGraph planned;
  const int32_t columns_per_group =
      cmd::kComputes * cmd::kRingSlots * kTileCols;

  for (int32_t node_index = 0; node_index < graph.n_nodes; ++node_index) {
    const ggml_tensor* node = graph.nodes[node_index];
    if (node == nullptr || node->op != GGML_OP_MUL_MAT) continue;
    const ggml_tensor* weight = node->src[0];
    const ggml_tensor* input = node->src[1];
    if (weight == nullptr || input == nullptr) continue;
    if (weight->type != GGML_TYPE_Q4_0 ||
        (input->type != GGML_TYPE_BF16 && input->type != GGML_TYPE_F32)) {
      continue;
    }

    const int64_t rows = weight->ne[0];
    const int64_t cols = weight->ne[1];
    if (rows <= 0 || cols <= 0 || rows % kTileRows != 0) continue;
    if (cols % columns_per_group != 0) continue;
    if (weight->nb[1] <= 0 || weight->data == nullptr) continue;

    const int64_t chunk_capacity =
        static_cast<int64_t>(cmd::kGroups) * columns_per_group;
    const size_t waves = static_cast<size_t>(rows / kTileRows);
    const size_t group_weight_bytes =
        waves * cmd::kRingSlots * cmd::kComputes * cmd::kSpW * 4;
    const size_t group_output_bytes =
        cmd::kRingSlots * cmd::kComputes * kOutputBytes;
    const size_t input_bytes = waves * kInputBytes;
    const size_t output_bytes =
        waves * static_cast<size_t>(cmd::kGroups) * group_output_bytes;

    for (int64_t column_offset = 0; column_offset < cols;
         column_offset += chunk_capacity) {
      const int64_t chunk_cols =
          std::min(chunk_capacity, cols - column_offset);
      const int64_t active_groups = chunk_cols / columns_per_group;
      if (active_groups < 1 || active_groups > cmd::kGroups) continue;

      PlannedTrain train;
      train.node_index = node_index;
      train.column_offset = column_offset;
      train.train.weights.resize(cmd::kGroups);
      for (size_t g = 0; g < static_cast<size_t>(active_groups); ++g) {
        train.train.weights[g] = {g * group_weight_bytes, group_weight_bytes};
      }

      train.config_words.assign(
          waves * static_cast<size_t>(cmd::kGroups) * cmd::kBcW, 0);
      train.train.waves.resize(waves);
      for (size_t wave = 0; wave < waves; ++wave) {
        Wave& out_wave = train.train.waves[wave];
        out_wave.groups.resize(cmd::kGroups);
        for (size_t g = 0; g < static_cast<size_t>(active_groups); ++g) {
          const size_t object = wave * cmd::kGroups + g;
          Group& group = out_wave.groups[g];
          group.config = {object * kConfigBytes, kConfigBytes};
          group.input = {wave * kInputBytes, kInputBytes};
          group.output = {
              input_bytes + object * group_output_bytes,
              group_output_bytes,
          };
          train.config_words[object * cmd::kBcW] =
              static_cast<uint32_t>(kFormatQ4_0);
          train.config_words[object * cmd::kBcW + 1] = (wave == 0) ? 1 : 0;
        }
      }

      for (size_t g = 0; g < static_cast<size_t>(active_groups); ++g) {
        for (size_t band = 0; band < cmd::kRingSlots; ++band) {
          for (size_t compute = 0; compute < cmd::kComputes; ++compute) {
            const int64_t column =
                column_offset +
                static_cast<int64_t>(
                    ((g * cmd::kRingSlots + band) * cmd::kComputes + compute) *
                    kTileCols);
            WeightSource source;
            source.data = static_cast<const uint8_t*>(weight->data) +
                          column * static_cast<size_t>(weight->nb[1]);
            source.stride = weight->nb[1];
            source.format = kFormatQ4_0;
            source.rows = static_cast<int32_t>(rows);
            source.cols = kTileCols;
            source.group = static_cast<int32_t>(g);
            source.slot = static_cast<int32_t>(band);
            source.compute = static_cast<int32_t>(compute);
            train.weights.push_back(source);
          }
        }
      }
      train.io_bytes = input_bytes + output_bytes;
      planned.trains.push_back(std::move(train));
    }
  }
  return planned;
}

}  // namespace spiral::next
