// Structural test for the minimal GGML planner.

#include "ggml-impl.h"

#include "spiral_planner.h"
#include "train_template.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

using spiral::next::PlannedGraph;
using spiral::next::Planner;

namespace {

constexpr int32_t kRows = 1536;
constexpr int32_t kCols = 512;
constexpr int64_t kColumnStride = (kRows / 32) * 18;

void check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

}  // namespace

int main() {
  std::vector<uint8_t> weight_data(
      static_cast<size_t>(kCols) * static_cast<size_t>(kColumnStride));
  std::vector<uint16_t> input_data(kRows);

  ggml_tensor weight{};
  weight.type = GGML_TYPE_Q4_0;
  weight.ne[0] = kRows;
  weight.ne[1] = kCols;
  weight.nb[1] = static_cast<size_t>(kColumnStride);
  weight.data = weight_data.data();

  ggml_tensor input{};
  input.type = GGML_TYPE_BF16;
  input.ne[0] = kRows;
  input.ne[1] = 1;
  input.nb[1] = kRows * sizeof(uint16_t);
  input.data = input_data.data();

  ggml_tensor output{};
  output.op = GGML_OP_MUL_MAT;
  output.src[0] = &weight;
  output.src[1] = &input;

  ggml_tensor* nodes[] = {&output};
  ggml_cgraph graph{};
  graph.n_nodes = 1;
  graph.nodes = nodes;

  Planner planner;
  const PlannedGraph planned = planner.plan(graph);
  check(planned.trains.size() == 1, "expected one planned train");
  const auto& train = planned.trains[0];
  const int32_t active_groups =
      kCols / (spiral::next::cmd::kComputes *
               spiral::next::cmd::kRingSlots * 16);
  const size_t waves = kRows / 64;
  const size_t wave_rows = spiral::next::cmd::kWaveRows;
  const size_t wave_k_tiles = wave_rows / 64;
  const size_t k_objects = (waves + wave_k_tiles - 1) / wave_k_tiles;
  check(active_groups == 4, "expected four active groups");
  check(train.train.waves.size() == 1, "expected one whole-op wave");
  check(train.weights.size() ==
            static_cast<size_t>(active_groups) *
                spiral::next::cmd::kRingSlots *
                spiral::next::cmd::kComputes,
        "wrong weight source count");
  check(train.config_words.size() ==
            spiral::next::cmd::kGroups * spiral::next::cmd::kBcW,
        "wrong config size");

  for (size_t wave = 0; wave < train.train.waves.size(); ++wave) {
    const auto& groups = train.train.waves[wave].groups;
    check(groups.size() == spiral::next::cmd::kGroups, "wrong group count");
    for (size_t g = 0; g < groups.size(); ++g) {
      const bool active = g < static_cast<size_t>(active_groups);
      check((groups[g].input.bytes != 0) == active, "wrong active group");
    }
  }
  const size_t object = 0;
  check(train.config_words[object * spiral::next::cmd::kBcW] == 2,
        "wrong config format");
  check(train.config_words[object * spiral::next::cmd::kBcW + 1] == 1,
        "first wave must clear the accumulator");
  check(train.config_words[6] == wave_k_tiles,
        "wrong k tiles per object");
  check(train.config_words[7] == k_objects, "wrong block count");
  check(train.config_words[12] == waves, "wrong total k tile count");
  check(train.config_words[8] == k_objects / 2, "wrong block pairs");
  check(train.config_words[10] ==
            waves - (k_objects - 1) * wave_k_tiles,
        "wrong last block k");
  check(train.config_words[11] == waves - 1, "wrong last k total");
  check(train.config_words[5] == 7 * 144, "wrong full object words");
  check(train.config_words[32] == 1, "wrong object count");
  check(train.config_words[40] == 0, "wrong object pairs");
  check(train.config_words[48] == 1, "wrong object odd flag");
  check(train.config_words[56] == 0, "wrong tail object first tile");
  check(train.config_words[64] == 1, "wrong tail object tiles");
  check(train.config_words[72] == 144, "wrong tail object words");

  for (const auto& source : train.weights) {
    check(source.data >= weight_data.data(), "source data before tensor");
    check(source.data < weight_data.data() + weight_data.size(),
          "source data outside tensor");
    check(source.stride == kColumnStride, "wrong source stride");
    check(source.rows == kRows && source.cols == 16, "wrong source shape");
  }

  std::cout << "PASS: planner 1536x512 Q4_0, " << waves << " waves, "
            << active_groups << " active groups, " << train.weights.size()
            << " weight sources\n";

  setenv("SPIRAL_NEXT_GEOMETRY", "wave_rows=128, output_cols=4, max_cols=4",
         1);
  const PlannedGraph overridden = planner.plan(graph);
  unsetenv("SPIRAL_NEXT_GEOMETRY");
  check(overridden.trains.size() == 1, "override train missing");
  check(overridden.trains[0].geometry.wave_rows == 128,
        "override wave_rows ignored");
  check(overridden.trains[0].geometry.output_col_tiles == 4,
        "override output_cols ignored");
  check(overridden.trains[0].geometry.max_col_tiles == 4,
        "override max_cols ignored");
  std::cout << "PASS: planner geometry override\n";

  // Singleton tiny matmuls are left to host fallback once enough NPU trains
  // amortise the switch, while larger matmuls remain planned.
  constexpr int32_t kSmallNodes = 8;
  std::vector<std::vector<uint8_t>> small_weights(
      kSmallNodes,
      std::vector<uint8_t>(static_cast<size_t>(256) *
                           static_cast<size_t>(kColumnStride)));
  std::vector<std::vector<uint16_t>> small_inputs(kSmallNodes,
                                                  std::vector<uint16_t>(kRows));
  std::vector<ggml_tensor> small_w(kSmallNodes);
  std::vector<ggml_tensor> small_in(kSmallNodes);
  std::vector<ggml_tensor> small_out(kSmallNodes);
  std::vector<ggml_tensor*> graph2_nodes(kSmallNodes + 1);
  for (int32_t i = 0; i < kSmallNodes; ++i) {
    small_w[i].type = GGML_TYPE_Q4_0;
    small_w[i].ne[0] = kRows;
    small_w[i].ne[1] = 256;
    small_w[i].nb[1] = static_cast<size_t>(kColumnStride);
    small_w[i].data = small_weights[i].data();
    small_in[i].type = GGML_TYPE_BF16;
    small_in[i].ne[0] = kRows;
    small_in[i].ne[1] = 1;
    small_in[i].nb[1] = kRows * sizeof(uint16_t);
    small_in[i].data = small_inputs[i].data();
    small_out[i].op = GGML_OP_MUL_MAT;
    small_out[i].src[0] = &small_w[i];
    small_out[i].src[1] = &small_in[i];
    graph2_nodes[i] = &small_out[i];
  }
  ggml_tensor large_out{};
  large_out.op = GGML_OP_MUL_MAT;
  large_out.src[0] = &weight;
  large_out.src[1] = &input;
  graph2_nodes[kSmallNodes] = &large_out;
  ggml_cgraph graph2{};
  graph2.n_nodes = kSmallNodes + 1;
  graph2.nodes = graph2_nodes.data();
  const PlannedGraph planned2 = planner.plan(graph2);
  check(planned2.trains.size() == 1, "expected small matmuls to fall back");
  check(planned2.trains[0].node_index == kSmallNodes,
        "expected the large matmul to remain planned");
  std::cout << "PASS: planner offloads " << kSmallNodes
            << " singleton small matmuls, keeps large matmul\n";
  return 0;
}
