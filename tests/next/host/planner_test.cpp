// Structural test for the minimal GGML planner.

#include "ggml-impl.h"

#include "spiral_planner.h"
#include "train_template.h"

#include <cstdint>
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
  return 0;
}
