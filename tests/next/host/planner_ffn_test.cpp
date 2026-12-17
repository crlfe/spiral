// FFN-chain geometry regression test for the runtime planner.

#include "ggml-impl.h"

#include "spiral_planner.h"
#include "train_template.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

using spiral::next::PlannedGraph;
using spiral::next::PlannedTrain;
using spiral::next::Planner;

namespace {

void check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

size_t active_groups(const PlannedTrain& train) {
  size_t count = 0;
  if (train.train.waves.empty()) return 0;
  for (const auto& group : train.train.waves[0].groups) {
    if (group.output.bytes != 0) ++count;
  }
  return count;
}

PlannedTrain plan_ffn(int hidden) {
  constexpr int k = 256;
  constexpr int cols = 1536;
  constexpr int rows = 4;
  const size_t gate_bytes =
      static_cast<size_t>(hidden) * (k / 32) * 18;
  const size_t down_bytes =
      static_cast<size_t>(cols) * (hidden / 32) * 18;
  std::vector<uint8_t> gate_raw(gate_bytes);
  std::vector<uint8_t> up_raw(gate_bytes);
  std::vector<uint8_t> down_raw(down_bytes);
  std::vector<uint16_t> input_data(static_cast<size_t>(k) * rows);
  std::vector<float> gate_data(static_cast<size_t>(hidden) * rows);
  std::vector<float> up_data(static_cast<size_t>(hidden) * rows);
  std::vector<float> glu_data(static_cast<size_t>(hidden) * rows);
  std::vector<float> down_data(static_cast<size_t>(cols) * rows);

  ggml_tensor gate_w{}, up_w{}, down_w{}, in{};
  ggml_tensor gate{}, up{}, glu{}, down{};
  gate_w.type = up_w.type = down_w.type = GGML_TYPE_Q4_0;
  gate_w.ne[0] = k;
  gate_w.ne[1] = hidden;
  gate_w.nb[1] = (k / 32) * 18;
  gate_w.data = gate_raw.data();
  up_w = gate_w;
  up_w.data = up_raw.data();
  down_w.ne[0] = hidden;
  down_w.ne[1] = cols;
  down_w.nb[1] = (hidden / 32) * 18;
  down_w.data = down_raw.data();
  in.type = GGML_TYPE_BF16;
  in.ne[0] = k;
  in.ne[1] = rows;
  in.nb[1] = k * 2;
  in.data = input_data.data();

  gate.op = GGML_OP_MUL_MAT;
  gate.type = GGML_TYPE_F32;
  gate.src[0] = &gate_w;
  gate.src[1] = &in;
  gate.ne[0] = hidden;
  gate.ne[1] = rows;
  gate.nb[1] = hidden * 4;
  gate.data = gate_data.data();
  up.op = GGML_OP_MUL_MAT;
  up.type = GGML_TYPE_F32;
  up.src[0] = &up_w;
  up.src[1] = &in;
  up.ne[0] = hidden;
  up.ne[1] = rows;
  up.nb[1] = hidden * 4;
  up.data = up_data.data();
  glu.op = GGML_OP_GLU;
  glu.op_params[0] = GGML_GLU_OP_GEGLU;
  glu.type = GGML_TYPE_F32;
  glu.src[0] = &gate;
  glu.src[1] = &up;
  glu.ne[0] = hidden;
  glu.ne[1] = rows;
  glu.nb[0] = 4;
  glu.nb[1] = hidden * 4;
  glu.data = glu_data.data();
  down.op = GGML_OP_MUL_MAT;
  down.type = GGML_TYPE_F32;
  down.src[0] = &down_w;
  down.src[1] = &glu;
  down.ne[0] = cols;
  down.ne[1] = rows;
  down.nb[1] = cols * 4;
  down.data = down_data.data();

  ggml_tensor* nodes[] = {&gate, &up, &glu, &down};
  ggml_cgraph graph{};
  graph.n_nodes = 4;
  graph.nodes = nodes;

  Planner planner;
  const PlannedGraph planned = planner.plan(graph);
  check(planned.trains.size() == 1, "expected one FFN chain train");
  return planned.trains[0];
}

}  // namespace

int main() {
  setenv("SPIRAL_NEXT_GEOMETRY", "rows=4", 1);
  const PlannedTrain balanced = plan_ffn(6144);
  check(balanced.geometry.batch_rows == 4,
        "fixed-64 expected 4 batch rows");
  check(balanced.geometry.output_col_tiles == 8,
        "fixed-64 expected 8 output columns");
  check(balanced.geometry.wave_rows == 128,
        "fixed-64 expected wave 128");
  check(active_groups(balanced) == 6,
        "fixed-64 expected six active FFN groups");

  const PlannedTrain uneven = plan_ffn(7680);
  check(uneven.geometry.output_col_tiles == 4,
        "hidden-7680 expected 4 output columns");
  check(active_groups(uneven) == 8,
        "hidden-7680 expected eight active FFN groups");
  unsetenv("SPIRAL_NEXT_GEOMETRY");

  std::cout << "PASS: FFN geometry fixed-64 balanced 6 groups, "
            << "hidden-7680 uneven 8 groups\n";
  return 0;
}
