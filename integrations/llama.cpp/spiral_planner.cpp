// Minimal GGML graph planner for the next-design train runner.

#include "spiral_planner.h"

#include "ggml-impl.h"
#include "train_template.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace spiral::next {
namespace {

constexpr int32_t kTileRows = spiral::next::cmd::kTileRows;
constexpr int32_t kTileCols = 16;
constexpr int32_t kFormatCode = spiral::next::cmd::kFormatCode;
constexpr size_t kInputBytes = cmd::kBcW * 4;
constexpr size_t kConfigBytes = cmd::kBcW * 4;
constexpr size_t kOutputBytes = cmd::kOutW * 4;
constexpr size_t kSourceBatchRows = 88;
constexpr size_t kSourceChainedInput = 89;
constexpr size_t kSourceOutputColTiles = 90;
constexpr size_t kSourceWaveRows = 91;
constexpr size_t kSourceMaxColTiles = 92;
constexpr size_t kSourcePrenormEps = 94;
constexpr size_t kSourcePrenormInvK = 95;

struct PrenormMatch {
  const ggml_tensor* raw_input = nullptr;
  const ggml_tensor* gain = nullptr;
  const ggml_tensor* norm = nullptr;
  const ggml_tensor* mul = nullptr;
  float eps = 0.0f;
};

bool is_contiguous_tensor(const ggml_tensor* tensor) {
  if (tensor == nullptr) return false;
  const size_t elem_bytes =
      tensor->type == GGML_TYPE_F32 ? 4 :
      (tensor->type == GGML_TYPE_BF16 ? 2 : 0);
  if (elem_bytes == 0) return false;
  if (tensor->ne[0] != 1 && tensor->nb[0] != elem_bytes) return false;
  size_t next = elem_bytes * static_cast<size_t>(tensor->ne[0]);
  for (int i = 1; i < GGML_MAX_DIMS; ++i) {
    if (tensor->ne[i] != 1 && tensor->nb[i] != next) return false;
    next *= static_cast<size_t>(tensor->ne[i]);
  }
  return true;
}

bool match_prenorm_input(const ggml_tensor* input, int64_t weight_rows,
                         PrenormMatch& match) {
  if (input == nullptr || input->op != GGML_OP_MUL ||
      input->view_src != nullptr || input->src[0] == nullptr ||
      input->src[1] == nullptr) {
    return false;
  }
  const ggml_tensor* norm = input->src[0];
  const ggml_tensor* gain = input->src[1];
  if (norm->op != GGML_OP_RMS_NORM || norm->view_src != nullptr ||
      norm->type != GGML_TYPE_F32 || !is_contiguous_tensor(norm) ||
      norm->src[0] == nullptr || gain->type != GGML_TYPE_F32 ||
      !is_contiguous_tensor(gain) || gain->view_src != nullptr ||
      gain->ne[0] != weight_rows || gain->ne[1] != 1 ||
      gain->ne[2] != 1 || gain->ne[3] != 1) {
    return false;
  }
  const ggml_tensor* raw = norm->src[0];
  if (raw->view_src != nullptr || !is_contiguous_tensor(raw) ||
      (raw->type != GGML_TYPE_F32 && raw->type != GGML_TYPE_BF16) ||
      norm->ne[0] != weight_rows || norm->ne[1] != 1 || norm->ne[2] != 1 ||
      norm->ne[3] != 1 || input->ne[0] != weight_rows || input->ne[1] != 1 ||
      input->ne[2] != 1 || input->ne[3] != 1 ||
      raw->ne[0] != weight_rows || raw->ne[1] != 1 || raw->ne[2] != 1 ||
      raw->ne[3] != 1) {
    return false;
  }
  float eps = 0.0f;
  std::memcpy(&eps, norm->op_params, sizeof(eps));
  if (!std::isfinite(eps) || eps < 0.0f) return false;
  match.raw_input = raw;
  match.gain = gain;
  match.norm = norm;
  match.mul = input;
  match.eps = eps;
  return true;
}

struct GeometryOverride {
  int32_t batch_rows = 0;
  int32_t wave_rows = 0;
  int32_t output_col_tiles = 0;
  int32_t max_col_tiles = 0;
};

GeometryOverride read_geometry_override() {
  GeometryOverride override;
  const char* raw = std::getenv("SPIRAL_NEXT_GEOMETRY");
  if (raw == nullptr || *raw == '\0') return override;
  const char* p = raw;
  while (*p != '\0') {
    while (*p == ',' || *p == ' ' || *p == '\t') ++p;
    if (*p == '\0') break;
    const char* key = p;
    while (*p != '\0' && *p != '=' && *p != ',') ++p;
    const char* key_end = p;
    while (key_end > key && (key_end[-1] == ' ' || key_end[-1] == '\t')) {
      --key_end;
    }
    if (*p != '=') {
      while (*p != '\0' && *p != ',') ++p;
      continue;
    }
    ++p;
    char* end = nullptr;
    const long value = std::strtol(p, &end, 10);
    if (end == p) {
      while (*p != '\0' && *p != ',') ++p;
      continue;
    }
    p = end;
    while (*p != '\0' && *p != ',') ++p;
    if (value <= 0) continue;
    const std::string name(key, key_end);
    if (name == "rows" || name == "batch_rows") {
      override.batch_rows = static_cast<int32_t>(value);
    } else if (name == "wave_rows") {
      override.wave_rows = static_cast<int32_t>(value);
    } else if (name == "output_cols" || name == "output_col_tiles") {
      override.output_col_tiles = static_cast<int32_t>(value);
    } else if (name == "max_cols" || name == "max_col_tiles") {
      override.max_col_tiles = static_cast<int32_t>(value);
    }
  }
  return override;
}

bool same_geometry(const TrainGeometry& a, const TrainGeometry& b) {
  return a.batch_rows == b.batch_rows && a.wave_rows == b.wave_rows &&
         a.output_col_tiles == b.output_col_tiles &&
         a.max_col_tiles == b.max_col_tiles;
}

bool geometry_fits_budgets(const TrainGeometry& g) {
  if (g.batch_rows < 1 || g.batch_rows > cmd::kMaxBatchRows ||
      g.wave_rows <= 0 || g.output_col_tiles <= 0 ||
      g.max_col_tiles <= 0) {
    return false;
  }
  const int64_t rows = g.batch_rows;
  return static_cast<int64_t>(g.wave_rows) * rows <=
             cmd::kInputValueBudget &&
         static_cast<int64_t>(g.output_col_tiles) * rows <=
             cmd::kOutputTileBudget &&
         static_cast<int64_t>(g.max_col_tiles) * rows <=
             cmd::kAccumTileRowBudget;
}

TrainGeometry choose_geometry(int32_t tile_rows, int64_t input_rows,
                              bool allow_batch,
                              const GeometryOverride& override =
                                  GeometryOverride{},
                              bool reserve_gain = false) {
  int32_t rows = 1;
  if (allow_batch && input_rows > 1) {
    rows = static_cast<int32_t>(std::min<int64_t>(
        cmd::kMaxBatchRows, input_rows));
  }
  if (override.batch_rows > 0 && rows > override.batch_rows) {
    rows = override.batch_rows;
  }
  const int64_t denominator = rows;
  auto floor_aligned = [&](int64_t budget, int32_t align) -> int32_t {
    int64_t value = budget / denominator;
    if (align > 1) value = (value / align) * align;
    return static_cast<int32_t>(std::max<int64_t>(value, align));
  };
  int32_t output_col_tiles = floor_aligned(cmd::kOutputTileBudget, 4);
  if (override.output_col_tiles > 0 &&
      override.output_col_tiles % 4 == 0) {
    output_col_tiles = override.output_col_tiles;
  }
  const int64_t wave_budget =
      reserve_gain ? cmd::kInputValueBudget / 2 : cmd::kInputValueBudget;
  int32_t wave_rows =
      floor_aligned(wave_budget, std::max(tile_rows, 1));
  if (override.wave_rows > 0) {
    wave_rows = override.wave_rows;
  }
  const int64_t min_col_cap =
      std::max<int64_t>(32, 2LL * output_col_tiles);
  int32_t max_col_tiles = static_cast<int32_t>(std::max<int64_t>(
      1, std::min<int64_t>(min_col_cap,
                           cmd::kAccumTileRowBudget / denominator)));
  if (override.max_col_tiles > 0) {
    max_col_tiles = override.max_col_tiles;
  }
  return TrainGeometry{rows, wave_rows, output_col_tiles, max_col_tiles};
}

// Per-group config arrays in the broadcast config object.
constexpr size_t kGroupFieldBases[] = {16, 24, 32, 40, 48, 56, 64, 72, 80};

void clear_group_fields(uint32_t* config, size_t groups) {
  for (size_t base : kGroupFieldBases) {
    for (size_t g = 0; g < groups; ++g) config[base + g] = 0;
  }
}

void copy_group_fields(uint32_t* dst, const uint32_t* src, size_t src_group,
                       size_t dst_group) {
  for (size_t base : kGroupFieldBases) {
    dst[base + dst_group] = src[base + src_group];
  }
}

bool can_merge_sequential(const PlannedTrain& a, const PlannedTrain& b,
                          const std::vector<int>& node_counts) {
  if (cmd::kBroadcastAll) return false;
  if (a.prenorm.enabled || b.prenorm.enabled) return false;
  if (a.node_indices.size() != 1 || b.node_indices.size() != 1) return false;
  if (a.node_index == b.node_index) return false;
  if (node_counts[a.node_index] != 1 || node_counts[b.node_index] != 1) {
    return false;
  }
  if (a.train.waves.empty() || b.train.waves.empty()) return false;
  if (b.node_index != a.node_index + 1) return false;
  if (a.input_tensor == nullptr || a.input_tensor != b.input_tensor ||
      !same_geometry(a.geometry, b.geometry)) {
    return false;
  }
  if (a.train.waves.size() != b.train.waves.size()) return false;
  if (a.active_col_tiles != b.active_col_tiles) return false;
  if (a.train.wave_k_tiles != b.train.wave_k_tiles) return false;
  if (a.weights.empty() || b.weights.empty()) return false;
  if (a.weights[0].rows != b.weights[0].rows ||
      a.weights[0].format != b.weights[0].format) {
    return false;
  }
  return true;
}

void merge_sequential(PlannedTrain& a, PlannedTrain& b) {
  const size_t waves_a = a.train.waves.size();
  const size_t waves_b = b.train.waves.size();
  const size_t total_waves = waves_a + waves_b;
  const size_t io_shift = a.io_bytes;
  const int32_t tile_rows = a.weights[0].format == 2 ? 64 : 256;
  const size_t row_tiles =
      static_cast<size_t>(a.weights[0].rows / tile_rows);
  size_t sum_a_k = 0;
  for (int32_t k : a.train.wave_k_tiles) sum_a_k += static_cast<size_t>(k);
  if (row_tiles == 0) return;
  const size_t a_chunks = sum_a_k / row_tiles;

  const int32_t node_format = a.weights.empty() ? 2 : a.weights[0].format;
  const size_t node_tile_bytes = node_format == 2 ? 576 : 3392;
  const size_t slot_bytes = static_cast<size_t>(cmd::kSpW) * 4;
  std::vector<size_t> combined_tail_words(cmd::kGroups, 0);
  size_t weight_cursor = 0;
  std::vector<Span> weights(cmd::kGroups);
  for (size_t g = 0; g < cmd::kGroups; ++g) {
    if (a.active_col_tiles.size() <= g ||
        a.active_col_tiles[g] == 0 ||
        a.train.weights[g].bytes == 0) {
      continue;
    }
    const size_t col_tiles = static_cast<size_t>(a.active_col_tiles[g]);
    // Each wave carries a full K reduction; phases are the waves of that
    // train with the same tile geometry.
    size_t used_a = 0;
    for (size_t w = 0; w < waves_a; ++w) {
      const int32_t kt = a.train.wave_k_tiles.empty()
                             ? 1
                             : a.train.wave_k_tiles[w];
      used_a += static_cast<size_t>(kt) * cmd::kRingSlots *
                col_tiles * node_tile_bytes;
    }
    size_t used_b = 0;
    for (size_t w = 0; w < waves_b; ++w) {
      const int32_t kt = b.train.wave_k_tiles.empty()
                             ? 1
                             : b.train.wave_k_tiles[w];
      used_b += static_cast<size_t>(kt) * cmd::kRingSlots *
                col_tiles * node_tile_bytes;
    }
    const size_t used_bytes = used_a + used_b;
    const size_t slots = (used_bytes + slot_bytes - 1) / slot_bytes;
    const size_t group_bytes =
        static_cast<size_t>(cmd::kComputes) * slots * slot_bytes;
    weights[g] = {weight_cursor, group_bytes};
    combined_tail_words[g] =
        static_cast<uint32_t>(slots * static_cast<size_t>(cmd::kSpW) -
                              used_bytes / 4);
    weight_cursor += group_bytes;
  }

  std::vector<uint32_t> config_words(
      total_waves * static_cast<size_t>(cmd::kGroups) * cmd::kBcW, 0);
  for (size_t wave = 0; wave < waves_a; ++wave) {
    for (size_t g = 0; g < cmd::kGroups; ++g) {
      const size_t src = (wave * cmd::kGroups + g) * cmd::kBcW;
      std::copy_n(a.config_words.data() + src, cmd::kBcW,
                  config_words.data() + src);
    }
  }
  for (size_t wave = 0; wave < waves_b; ++wave) {
    for (size_t g = 0; g < cmd::kGroups; ++g) {
      const size_t src = (wave * cmd::kGroups + g) * cmd::kBcW;
      const size_t dst = ((waves_a + wave) * cmd::kGroups + g) * cmd::kBcW;
      std::copy_n(b.config_words.data() + src, cmd::kBcW,
                  config_words.data() + dst);
    }
  }
  for (size_t wave = 0; wave < total_waves; ++wave) {
    const bool is_last = (wave + 1 == total_waves);
    for (size_t g = 0; g < cmd::kGroups; ++g) {
      const size_t base = (wave * cmd::kGroups + g) * cmd::kBcW;
      config_words[base + 2] = is_last ? 1 : 0;
      if (weights[g].bytes != 0) {
        config_words[base + 24 + g] = combined_tail_words[g];
      }
    }
  }
  a.config_words = std::move(config_words);

  auto input_end = [](const std::vector<Wave>& waves) {
    size_t end = 0;
    for (const Wave& wave : waves) {
      for (const Group& group : wave.groups) {
        if (group.input.bytes) {
          end = std::max(end, group.input.offset + group.input.bytes);
        }
      }
    }
    return end;
  };
  const size_t a_input_end = input_end(a.train.waves);
  const size_t b_input_end = input_end(b.train.waves);
  bool share_input = a_input_end != 0 && b_input_end == a_input_end &&
                     waves_a == waves_b;
  if (share_input) {
    for (size_t wave = 0; wave < waves_b && share_input; ++wave) {
      const Wave& wa = a.train.waves[wave];
      const Wave& wb = b.train.waves[wave];
      if (wa.groups.size() != wb.groups.size()) {
        share_input = false;
        break;
      }
      for (size_t g = 0; g < wb.groups.size(); ++g) {
        const Span& ina = wa.groups[g].input;
        const Span& inb = wb.groups[g].input;
        if (ina.offset != inb.offset || ina.bytes != inb.bytes) {
          share_input = false;
          break;
        }
      }
    }
  }
  const size_t output_shift = share_input ? io_shift - b_input_end : io_shift;
  std::vector<Wave> combined_waves(total_waves);
  for (size_t wave = 0; wave < waves_a; ++wave) {
    combined_waves[wave] = a.train.waves[wave];
  }
  for (size_t wave = 0; wave < waves_b; ++wave) {
    Wave w = b.train.waves[wave];
    for (size_t g = 0; g < w.groups.size(); ++g) {
      Group& group = w.groups[g];
      const size_t object =
          (waves_a + wave) * cmd::kGroups + g;
      if (group.config.bytes != 0) {
        group.config = {object * static_cast<size_t>(cmd::kBcW) * 4,
                        static_cast<size_t>(cmd::kBcW) * 4};
      }
      if (!share_input && group.input.bytes != 0) {
        group.input.offset += io_shift;
      }
      if (group.output.bytes != 0) group.output.offset += output_shift;
    }
    combined_waves[waves_a + wave] = std::move(w);
  }
  a.train.waves = std::move(combined_waves);
  a.train.weights = std::move(weights);

  for (WeightSource& source : a.weights) {
    if (source.chunk < 0) source.chunk = 0;
  }
  for (WeightSource& source : b.weights) {
    if (source.chunk < 0) {
      source.chunk = static_cast<int32_t>(a_chunks);
    } else {
      source.chunk += static_cast<int32_t>(a_chunks);
    }
    a.weights.push_back(source);
  }
  for (PlannedOutput& out : b.outputs) {
    out.io_offset += output_shift;
    a.outputs.push_back(out);
  }
  for (Span span : b.train.output_spans) {
    span.offset += output_shift;
    a.train.output_spans.push_back(span);
  }
  for (int32_t k : b.train.wave_k_tiles) {
    a.train.wave_k_tiles.push_back(k);
  }
  for (int32_t node : b.node_indices) a.node_indices.push_back(node);
  a.io_bytes += share_input ? b.io_bytes - b_input_end : b.io_bytes;
}

}  // namespace

Planner::Planner(PlannerOptions options) : options_(options) {}
namespace {

bool can_merge_trains(const PlannedTrain& a, const PlannedTrain& b,
                      const std::vector<int>& node_counts) {
  if (cmd::kBroadcastAll) return false;
  if (a.node_indices.size() != 1 || b.node_indices.size() != 1) return false;
  if (a.node_index == b.node_index) return false;
  if (node_counts[a.node_index] != 1 || node_counts[b.node_index] != 1) {
    return false;
  }
  if (a.train.waves.size() != b.train.waves.size() ||
      a.train.waves.empty()) {
    return false;
  }
  if (a.input_tensor == nullptr || a.input_tensor != b.input_tensor ||
      !same_geometry(a.geometry, b.geometry)) {
    return false;
  }
  if (a.prenorm.enabled != b.prenorm.enabled ||
      (a.prenorm.enabled &&
       (a.prenorm.raw_input != b.prenorm.raw_input ||
        a.prenorm.gain != b.prenorm.gain ||
        a.prenorm.eps != b.prenorm.eps))) {
    return false;
  }
  if (a.weights.empty() || b.weights.empty() ||
      a.weights[0].rows != b.weights[0].rows ||
      a.weights[0].format != b.weights[0].format) {
    return false;
  }
  if (a.active_col_tiles.size() + b.active_col_tiles.size() >
      static_cast<size_t>(cmd::kGroups)) {
    return false;
  }
  return true;
}

void merge_train(PlannedTrain& a, PlannedTrain& b) {
  const size_t n_a = a.active_col_tiles.size();
  const size_t n_b = b.active_col_tiles.size();
  const size_t waves = a.train.waves.size();
  const size_t io_shift = a.io_bytes;
  size_t weight_shift = 0;
  for (const Span& span : a.train.weights) {
    if (span.bytes) {
      weight_shift = std::max(weight_shift, span.offset + span.bytes);
    }
  }
  std::vector<Span> weights(cmd::kGroups);
  for (size_t g = 0; g < n_a; ++g) weights[g] = a.train.weights[g];
  for (size_t g = 0; g < n_b; ++g) {
    Span span = b.train.weights[g];
    span.offset += weight_shift;
    weights[n_a + g] = span;
  }

  std::vector<uint32_t> config_words(
      waves * static_cast<size_t>(cmd::kGroups) * cmd::kBcW, 0);
  const size_t config_bytes_per_wave =
      static_cast<size_t>(cmd::kGroups) * cmd::kBcW;
  for (size_t wave = 0; wave < waves; ++wave) {
    for (size_t g = 0; g < n_a; ++g) {
      const size_t src = (wave * cmd::kGroups + g) * cmd::kBcW;
      const size_t dst = (wave * cmd::kGroups + g) * cmd::kBcW;
      std::copy_n(a.config_words.data() + src, cmd::kBcW,
                  config_words.data() + dst);
      clear_group_fields(config_words.data() + dst, cmd::kGroups);
      copy_group_fields(config_words.data() + dst,
                        a.config_words.data() + src, g, g);
    }
    for (size_t g = 0; g < n_b; ++g) {
      const size_t src = (wave * cmd::kGroups + g) * cmd::kBcW;
      const size_t dst = (wave * cmd::kGroups + n_a + g) * cmd::kBcW;
      std::copy_n(b.config_words.data() + src, cmd::kBcW,
                  config_words.data() + dst);
      clear_group_fields(config_words.data() + dst, cmd::kGroups);
      copy_group_fields(config_words.data() + dst,
                        b.config_words.data() + src, g, n_a + g);
    }
  }
  (void)config_bytes_per_wave;
  a.config_words = std::move(config_words);

  for (size_t wave = 0; wave < waves; ++wave) {
    Wave combined;
    combined.groups.resize(cmd::kGroups);
    for (size_t g = 0; g < n_a; ++g) {
      Group group = a.train.waves[wave].groups[g];
      const size_t object = wave * cmd::kGroups + g;
      group.config = {object * static_cast<size_t>(cmd::kBcW) * 4,
                      static_cast<size_t>(cmd::kBcW) * 4};
      combined.groups[g] = group;
    }
    for (size_t g = 0; g < n_b; ++g) {
      Group group = b.train.waves[wave].groups[g];
      const size_t object = wave * cmd::kGroups + n_a + g;
      group.config = {object * static_cast<size_t>(cmd::kBcW) * 4,
                      static_cast<size_t>(cmd::kBcW) * 4};
      group.input.offset += io_shift;
      group.output.offset += io_shift;
      combined.groups[n_a + g] = group;
    }
    a.train.waves[wave] = std::move(combined);
  }
  a.train.weights = std::move(weights);
  for (PlannedOutput& out : b.outputs) {
    out.io_offset += io_shift;
    out.group += static_cast<int32_t>(n_a);
    a.outputs.push_back(out);
  }
  for (Span span : b.train.output_spans) {
    span.offset += io_shift;
    a.train.output_spans.push_back(span);
  }
  for (WeightSource& source : b.weights) {
    if (source.group >= 0) source.group += static_cast<int32_t>(n_a);
    a.weights.push_back(source);
  }
  a.active_col_tiles.insert(a.active_col_tiles.end(),
                            b.active_col_tiles.begin(),
                            b.active_col_tiles.end());
  for (int32_t node : b.node_indices) a.node_indices.push_back(node);
  a.io_bytes += b.io_bytes;
}

}  // namespace


PlannedGraph Planner::plan(const ggml_cgraph& graph) const {
  PlannedGraph planned;
  const GeometryOverride geometry_override = read_geometry_override();
  const int32_t group_unit_cols =
      cmd::kComputes * cmd::kRingSlots * kTileCols;
  const int32_t min_col_tiles = 1;

  auto build_ffn_chain = [&](int32_t node_index,
                             PlannedTrain& train) -> bool {
    if (node_index + 3 >= graph.n_nodes) return false;
    const ggml_tensor* gate = graph.nodes[node_index];
    const ggml_tensor* up = graph.nodes[node_index + 1];
    const ggml_tensor* glu = graph.nodes[node_index + 2];
    const ggml_tensor* down = graph.nodes[node_index + 3];
    if (gate == nullptr || up == nullptr || glu == nullptr ||
        down == nullptr || gate->op != GGML_OP_MUL_MAT ||
        up->op != GGML_OP_MUL_MAT || down->op != GGML_OP_MUL_MAT ||
        glu->op != GGML_OP_GLU || glu->op_params[0] != GGML_GLU_OP_GEGLU) {
      return false;
    }
    const ggml_tensor* gate_w = gate->src[0];
    const ggml_tensor* up_w = up->src[0];
    const ggml_tensor* down_w = down->src[0];
    const ggml_tensor* gate_in = gate->src[1];
    const ggml_tensor* up_in = up->src[1];
    if (gate_w == nullptr || up_w == nullptr || down_w == nullptr ||
        gate_in == nullptr || up_in == nullptr ||
        gate_in->data != up_in->data || glu->src[0] != gate ||
        glu->src[1] != up || down->src[1] != glu) {
      return false;
    }
    if (glu->type != GGML_TYPE_F32 || glu->nb[0] != 4 ||
        gate->ne[0] != up->ne[0] || glu->ne[0] != gate->ne[0]) {
      return false;
    }
    for (int32_t d = 1; d < GGML_MAX_DIMS; ++d) {
      if (glu->ne[d] != gate->ne[d]) return false;
    }
    for (int32_t j = 0; j < graph.n_nodes; ++j) {
      const ggml_tensor* n = graph.nodes[j];
      if (n == nullptr) continue;
      for (int32_t s = 0; s < GGML_MAX_SRC; ++s) {
        const ggml_tensor* src = n->src[s];
        if ((src == gate || src == up) && n != glu) return false;
        if (src == glu && n != down) return false;
      }
    }
    if (gate_w->type != GGML_TYPE_Q4_0 || up_w->type != GGML_TYPE_Q4_0 ||
        down_w->type != GGML_TYPE_Q4_0 ||
        gate_w->data == nullptr || up_w->data == nullptr ||
        down_w->data == nullptr || gate_w->nb[1] <= 0 ||
        up_w->nb[1] <= 0 || down_w->nb[1] <= 0) {
      return false;
    }
    if ((gate_in->type != GGML_TYPE_BF16 &&
         gate_in->type != GGML_TYPE_F32) ||
        (gate_w->ne[0] <= 0) || (gate_w->ne[0] % 64 != 0) ||
        gate_w->ne[0] != up_w->ne[0] ||
        gate_w->ne[1] <= 0 || gate_w->ne[1] != up_w->ne[1] ||
        down_w->ne[0] != gate_w->ne[1] ||
        down_w->ne[1] <= 0) {
      return false;
    }
    const int64_t input_rows = gate_in->ne[1] > 0 ? gate_in->ne[1] : 1;
    constexpr size_t kTileBytes = 576;
    constexpr size_t kTileWords = kTileBytes / 4;
    const int32_t tile_rows = 64;
    const size_t computes = static_cast<size_t>(cmd::kComputes);
    const size_t ring_slots = static_cast<size_t>(cmd::kRingSlots);
    const size_t groups = static_cast<size_t>(cmd::kGroups);
    const size_t unit_cols = computes * ring_slots * kTileCols;
    PrenormMatch prenorm_match;
    bool prenorm_candidate =
        gate_in == up_in &&
        match_prenorm_input(gate_in, gate_w->ne[0], prenorm_match);
    TrainGeometry geometry = choose_geometry(
        tile_rows, input_rows, true, geometry_override, prenorm_candidate);
    if (prenorm_candidate &&
        (geometry.batch_rows != 1 ||
         2 * static_cast<size_t>(geometry.wave_rows) >
             static_cast<size_t>(cmd::kInputValueBudget))) {
      prenorm_candidate = false;
      geometry = choose_geometry(
          tile_rows, input_rows, true, geometry_override, false);
    }
    if (!geometry_fits_budgets(geometry) || geometry.wave_rows <= 0 ||
        geometry.wave_rows % tile_rows != 0 ||
        geometry.output_col_tiles <= 0 ||
        geometry.output_col_tiles % 4 != 0 ||
        2 * static_cast<size_t>(geometry.output_col_tiles) >
            static_cast<size_t>(geometry.max_col_tiles)) {
      return false;
    }
    const int32_t batch_rows = geometry.batch_rows;
    const size_t initial_output_col_tiles =
        static_cast<size_t>(geometry.output_col_tiles);
    const size_t object_tiles =
        (static_cast<size_t>(cmd::kSpW) * 4) / kTileBytes;
    if (object_tiles == 0) return false;
    const size_t rows = static_cast<size_t>(gate_w->ne[0]);
    const size_t cols = static_cast<size_t>(gate_w->ne[1]);
    const size_t down_cols = static_cast<size_t>(down_w->ne[1]);
    if (cols % kTileCols != 0) return false;
    const size_t total_hidden_tiles = cols / kTileCols;
    const size_t slots_per_group = ring_slots * computes;
    size_t active_groups_geglu = 0;
    size_t total_chunks_geglu = 0;
    size_t chosen_output_col_tiles = 0;
    const size_t slot_budget_tiles =
        static_cast<size_t>(cmd::kOutputTileBudget);
    const size_t slot_budget_values = slot_budget_tiles * 16;
    if (slot_budget_values == 0 ||
        static_cast<size_t>(cmd::kInputValueBudget) % slot_budget_values != 0) {
      return false;
    }
    const size_t slots_per_object =
        static_cast<size_t>(cmd::kInputValueBudget) / slot_budget_values;
    bool have_best = false;
    size_t best_work = 0;
    size_t best_groups = 0;
    size_t best_wave_rows = 0;
    size_t best_candidate = 0;
    for (size_t candidate = initial_output_col_tiles; candidate >= 4;
         candidate -= 4) {
      if (candidate * static_cast<size_t>(batch_rows) > slot_budget_tiles) {
        continue;
      }
      const size_t tiles_per_chunk = slots_per_group * candidate;
      if (tiles_per_chunk == 0 ||
          total_hidden_tiles % tiles_per_chunk != 0) {
        continue;
      }
      const size_t total_chunks = total_hidden_tiles / tiles_per_chunk;
      if (total_chunks == 0) continue;
      const size_t max_groups = std::min(groups, total_chunks);
      const size_t max_chunks =
          (total_chunks + max_groups - 1) / max_groups;
      if (max_chunks == 0 ||
          2 * candidate * max_chunks >
              static_cast<size_t>(geometry.max_col_tiles)) {
        continue;
      }
      const size_t active_groups =
          (total_chunks + max_chunks - 1) / max_chunks;
      size_t wave_rows_candidate = slots_per_object * candidate * 16;
      if (geometry_override.wave_rows > 0) {
        wave_rows_candidate =
            static_cast<size_t>(geometry_override.wave_rows);
      }
      if (wave_rows_candidate == 0 ||
          wave_rows_candidate % tile_rows != 0 ||
          wave_rows_candidate * static_cast<size_t>(batch_rows) >
              static_cast<size_t>(cmd::kInputValueBudget) ||
          (prenorm_candidate &&
           2 * wave_rows_candidate >
               static_cast<size_t>(cmd::kInputValueBudget))) {
        continue;
      }
      geometry.output_col_tiles = static_cast<int32_t>(candidate);
      geometry.wave_rows = static_cast<int32_t>(wave_rows_candidate);
      if (!geometry_fits_budgets(geometry)) continue;
      const size_t work_per_group = candidate * max_chunks;
      const bool better =
          !have_best || work_per_group < best_work ||
          (work_per_group == best_work &&
           (wave_rows_candidate > best_wave_rows ||
            (wave_rows_candidate == best_wave_rows &&
             candidate > best_candidate)));
      if (better) {
        have_best = true;
        best_work = work_per_group;
        best_groups = active_groups;
        best_wave_rows = wave_rows_candidate;
        best_candidate = candidate;
      }
    }
    if (!have_best || best_candidate == 0) return false;
    chosen_output_col_tiles = best_candidate;
    active_groups_geglu = best_groups;
    const size_t output_col_tiles = chosen_output_col_tiles;
    total_chunks_geglu = total_hidden_tiles /
        (slots_per_group * output_col_tiles);
    std::vector<size_t> geglu_chunks(active_groups_geglu, 0);
    const size_t base_chunks =
        total_chunks_geglu / active_groups_geglu;
    const size_t extra_chunks =
        total_chunks_geglu % active_groups_geglu;
    for (size_t g = 0; g < active_groups_geglu; ++g) {
      geglu_chunks[g] = base_chunks + (g < extra_chunks ? 1 : 0);
    }
    std::vector<size_t> geglu_hidden_prefix(active_groups_geglu + 1, 0);
    std::vector<size_t> geglu_chunk_prefix(active_groups_geglu + 1, 0);
    for (size_t g = 0; g < active_groups_geglu; ++g) {
      geglu_chunk_prefix[g + 1] =
          geglu_chunk_prefix[g] + geglu_chunks[g];
      geglu_hidden_prefix[g + 1] =
          geglu_hidden_prefix[g] +
          geglu_chunks[g] * slots_per_group * output_col_tiles;
    }
    if (geglu_hidden_prefix.back() != total_hidden_tiles) return false;
    geometry.output_col_tiles = static_cast<int32_t>(output_col_tiles);
    geometry.wave_rows = static_cast<int32_t>(best_wave_rows);
    if (down_w->ne[0] != gate_w->ne[1] || down_cols % unit_cols != 0) {
      return false;
    }
    const size_t total_units_down = down_cols / unit_cols;
    const size_t max_units_per_group =
        static_cast<size_t>(geometry.max_col_tiles);
    if (total_units_down == 0 ||
        total_units_down > groups * max_units_per_group) {
      return false;
    }
    const size_t active_groups_down =
        std::min(groups, total_units_down);
    std::vector<int32_t> down_active(active_groups_down, 0);
    const size_t base_units = total_units_down / active_groups_down;
    const size_t extra_units = total_units_down % active_groups_down;
    for (size_t g = 0; g < active_groups_down; ++g) {
      down_active[g] =
          static_cast<int32_t>(base_units + (g < extra_units ? 1 : 0));
    }

    const size_t wave_k =
        static_cast<size_t>(geometry.wave_rows) / tile_rows;
    const size_t k_tiles_geglu = rows / tile_rows;
    const size_t k_objects_geglu =
        (k_tiles_geglu + wave_k - 1) / wave_k;
    const size_t padded_geglu =
        k_objects_geglu + (k_objects_geglu % 2);
    const size_t input_bytes_geglu = (padded_geglu + 1) * kInputBytes;
    const size_t k_tiles_down = cols / tile_rows;
    const size_t k_objects_down =
        (k_tiles_down + wave_k - 1) / wave_k;
    const size_t padded_down =
        k_objects_down + (k_objects_down % 2);
    const size_t down_input_bytes = (padded_down + 1) * kInputBytes;
    const size_t group_output_bytes =
        ring_slots * computes * kOutputBytes;
    const size_t wave0_output_bytes =
        total_chunks_geglu * group_output_bytes;
    if (down_input_bytes < wave0_output_bytes) return false;

    std::vector<size_t> down_chunks(active_groups_down, 0);
    std::vector<size_t> down_output_prefix(active_groups_down + 1, 0);
    for (size_t g = 0; g < active_groups_down; ++g) {
      down_chunks[g] =
          (static_cast<size_t>(down_active[g]) + output_col_tiles - 1) /
          output_col_tiles;
      down_output_prefix[g + 1] =
          down_output_prefix[g] + down_chunks[g] * group_output_bytes;
    }
    const size_t down_output_bytes = down_output_prefix.back();
    const size_t chain_offset = input_bytes_geglu;
    const size_t down_out_base = chain_offset + down_input_bytes;
    const size_t io_bytes = down_out_base + down_output_bytes;

    std::vector<uint32_t> config_words(
        2 * groups * static_cast<size_t>(cmd::kBcW), 0);
    auto write_config = [&](size_t wave, size_t g, size_t active_col_tiles,
                            uint32_t epilogue, size_t active_chunks,
                            uint32_t tail_words, size_t k_tiles,
                            size_t k_objects, size_t padded_blocks) {
      const size_t object = wave * groups + g;
      const size_t base = object * static_cast<size_t>(cmd::kBcW);
      config_words[base + 0] = 2;  // Q4_0
      config_words[base + 1] = 1;  // clear on first K step
      config_words[base + 2] = (wave + 1 == 2) ? 1 : 0;
      config_words[base + 3] = 1;  // write output
      config_words[base + 4] = static_cast<uint32_t>(object_tiles);
      config_words[base + 5] =
          static_cast<uint32_t>(object_tiles * kTileWords);
      config_words[base + 6] = static_cast<uint32_t>(wave_k);
      config_words[base + 7] = static_cast<uint32_t>(k_objects);
      config_words[base + 8] = static_cast<uint32_t>(padded_blocks / 2);
      config_words[base + 10] = static_cast<uint32_t>(
          k_tiles - (k_objects - 1) * wave_k);
      config_words[base + 11] = static_cast<uint32_t>(k_tiles - 1);
      config_words[base + 12] = static_cast<uint32_t>(k_tiles);
      config_words[base + 13] = epilogue;
      const size_t obj_count =
          (active_col_tiles + object_tiles - 1) / object_tiles;
      const size_t tail_first = (obj_count - 1) * object_tiles;
      const size_t tail_tiles = active_col_tiles - tail_first;
      config_words[base + 16 + g] =
          static_cast<uint32_t>(active_col_tiles);
      config_words[base + 24 + g] = tail_words;
      config_words[base + 32 + g] = static_cast<uint32_t>(obj_count);
      config_words[base + 40 + g] = static_cast<uint32_t>(obj_count / 2);
      config_words[base + 48 + g] = static_cast<uint32_t>(obj_count % 2);
      config_words[base + 56 + g] = static_cast<uint32_t>(tail_first);
      config_words[base + 64 + g] = static_cast<uint32_t>(tail_tiles);
      config_words[base + 72 + g] =
          static_cast<uint32_t>(tail_tiles * kTileWords);
      config_words[base + 80 + g] = static_cast<uint32_t>(active_chunks);
      config_words[base + kSourceBatchRows] =
          static_cast<uint32_t>(batch_rows);
      config_words[base + kSourceChainedInput] =
          static_cast<uint32_t>(wave == 1 ? 1 : 0);
      config_words[base + kSourceOutputColTiles] =
          static_cast<uint32_t>(geometry.output_col_tiles);
      config_words[base + kSourceWaveRows] =
          static_cast<uint32_t>(geometry.wave_rows);
      config_words[base + kSourceMaxColTiles] =
          static_cast<uint32_t>(geometry.max_col_tiles);
      if (prenorm_candidate && wave == 0) {
        uint32_t eps_bits = 0;
        const float inv_k = 1.0f / static_cast<float>(rows);
        uint32_t inv_k_bits = 0;
        std::memcpy(&eps_bits, &prenorm_match.eps, sizeof(eps_bits));
        std::memcpy(&inv_k_bits, &inv_k, sizeof(inv_k_bits));
        config_words[base + kSourcePrenormEps] = eps_bits;
        config_words[base + kSourcePrenormInvK] = inv_k_bits;
      }
    };

    const size_t slot_bytes = static_cast<size_t>(cmd::kSpW) * 4;
    std::vector<uint32_t> group_tail_words(groups, 0);
    train = PlannedTrain{};
    train.node_index = node_index;
    train.node_indices = {node_index, node_index + 1, node_index + 2,
                          node_index + 3};
    train.wave_chained_input = {0, 1};
    train.wave_prenorm = {static_cast<uint8_t>(prenorm_candidate ? 1 : 0), 0};
    if (prenorm_candidate) {
      train.prenorm.enabled = true;
      train.prenorm.raw_input = prenorm_match.raw_input;
      train.prenorm.gain = prenorm_match.gain;
      train.prenorm.norm_node = prenorm_match.norm;
      train.prenorm.mul_node = prenorm_match.mul;
      train.prenorm.eps = prenorm_match.eps;
    }
    train.input_tensor = gate_in;
    train.geometry = geometry;
    train.active_col_tiles = down_active;
    train.train.weights.resize(groups);
    size_t weight_offset = 0;
    for (size_t g = 0; g < groups; ++g) {
      size_t used_bytes = 0;
      if (g < active_groups_geglu) {
        const size_t col_tiles_geglu =
            2 * output_col_tiles * geglu_chunks[g];
        used_bytes += k_tiles_geglu * ring_slots * col_tiles_geglu *
                      kTileBytes;
      }
      if (g < active_groups_down) {
        used_bytes += k_tiles_down * ring_slots *
                      static_cast<size_t>(down_active[g]) * kTileBytes;
      }
      const size_t slots =
          (used_bytes + slot_bytes - 1) / slot_bytes;
      const size_t group_bytes = computes * slots * slot_bytes;
      group_tail_words[g] = static_cast<uint32_t>(
          slots * static_cast<size_t>(cmd::kSpW) - used_bytes / 4);
      train.train.weights[g] = {weight_offset, group_bytes};
      weight_offset += group_bytes;
    }

    train.train.waves.resize(2);
    train.train.wave_k_tiles = {
        static_cast<int32_t>(k_tiles_geglu),
        static_cast<int32_t>(k_tiles_down)};
    for (size_t g = 0; g < groups; ++g) {
      train.train.waves[0].groups.resize(groups);
      train.train.waves[1].groups.resize(groups);
    }
    for (size_t g = 0; g < active_groups_geglu; ++g) {
      Group& group = train.train.waves[0].groups[g];
      group.config = {
          g * kConfigBytes, static_cast<size_t>(kConfigBytes)};
      group.input = {0, input_bytes_geglu};
      group.output = {
          chain_offset + geglu_chunk_prefix[g] * group_output_bytes,
          geglu_chunks[g] * group_output_bytes};
    }
    for (size_t g = 0; g < active_groups_down; ++g) {
      Group& group = train.train.waves[1].groups[g];
      const size_t object = groups + g;
      group.config = {object * kConfigBytes,
                      static_cast<size_t>(kConfigBytes)};
      group.input = {chain_offset, down_input_bytes};
      group.output = {down_out_base + down_output_prefix[g],
                      down_chunks[g] * group_output_bytes};
      train.train.output_spans.push_back(group.output);
    }
    for (size_t g = 0; g < active_groups_geglu; ++g) {
      write_config(
          0, g, 2 * output_col_tiles * geglu_chunks[g], 2, geglu_chunks[g],
          group_tail_words[g], k_tiles_geglu, k_objects_geglu, padded_geglu);
    }
    for (size_t g = 0; g < active_groups_down; ++g) {
      write_config(1, g, static_cast<size_t>(down_active[g]), 0,
                   down_chunks[g], group_tail_words[g], k_tiles_down,
                   k_objects_down, padded_down);
    }

    // Wave 0 weights: interleave gate/up columns inside each band so the
    // GEGLU store pairs adjacent accumulator tiles.  Group output memory order
    // (chunk-major, then band-major/compute-minor) maps to contiguous hidden
    // tiles.
    for (size_t g = 0; g < active_groups_geglu; ++g) {
      const size_t col_tiles_geglu =
          2 * output_col_tiles * geglu_chunks[g];
      for (size_t band = 0; band < ring_slots; ++band) {
        for (size_t compute = 0; compute < computes; ++compute) {
          for (size_t t = 0; t < col_tiles_geglu; ++t) {
            const size_t q = band * computes + compute;
            const size_t chunk = t / (2 * output_col_tiles);
            const size_t local = (t % (2 * output_col_tiles)) / 2;
            const size_t hidden_tile =
                geglu_hidden_prefix[g] +
                (chunk * slots_per_group + q) * output_col_tiles + local;
            const ggml_tensor* owner =
                (t % 2 == 0) ? gate_w : up_w;
            WeightSource source;
            source.data = static_cast<const uint8_t*>(owner->data) +
                          (hidden_tile * kTileCols) *
                              static_cast<size_t>(owner->nb[1]);
            source.stride = owner->nb[1];
            source.format = 2;
            source.rows = static_cast<int32_t>(rows);
            source.cols = kTileCols;
            source.group = static_cast<int32_t>(g);
            source.slot = static_cast<int32_t>(band);
            source.compute = static_cast<int32_t>(compute);
            source.col_tile = static_cast<int32_t>(t);
            source.chunk = 0;
            train.weights.push_back(source);
          }
        }
      }
    }
    // Wave 1 weights: the down projection over the L2 activation produced by
    // the GEGLU wave.
    int64_t down_group_column = 0;
    for (size_t g = 0; g < active_groups_down; ++g) {
      const size_t active = static_cast<size_t>(down_active[g]);
      for (size_t band = 0; band < ring_slots; ++band) {
        for (size_t compute = 0; compute < computes; ++compute) {
          for (size_t col_tile = 0; col_tile < active; ++col_tile) {
            const int64_t column =
                down_group_column +
                static_cast<int64_t>(
                    (band * computes + compute) * active + col_tile) *
                    kTileCols;
            WeightSource source;
            source.data = static_cast<const uint8_t*>(down_w->data) +
                          column * static_cast<size_t>(down_w->nb[1]);
            source.stride = down_w->nb[1];
            source.format = 2;
            source.rows = static_cast<int32_t>(cols);
            source.cols = kTileCols;
            source.group = static_cast<int32_t>(g);
            source.slot = static_cast<int32_t>(band);
            source.compute = static_cast<int32_t>(compute);
            source.col_tile = static_cast<int32_t>(col_tile);
            source.chunk = 1;
            train.weights.push_back(source);
          }
        }
      }
      down_group_column +=
          static_cast<int64_t>(unit_cols * active);
    }
    const size_t wide_out_bytes = static_cast<size_t>(cmd::kOutW) * 4;
    constexpr size_t kTileOutBytes = 32;
    int64_t out_column = 0;
    for (size_t g = 0; g < active_groups_down; ++g) {
      const size_t active = static_cast<size_t>(down_active[g]);
      const size_t group_output_base =
          down_out_base + down_output_prefix[g];
      for (size_t band = 0; band < ring_slots; ++band) {
        for (size_t compute = 0; compute < computes; ++compute) {
          for (size_t col_tile = 0; col_tile < active; ++col_tile) {
            const int64_t column =
                out_column +
                static_cast<int64_t>(
                    (band * computes + compute) * active + col_tile) *
                    kTileCols;
            PlannedOutput out;
            out.node_index = node_index + 3;
            out.group = static_cast<int32_t>(g);
            out.band = static_cast<int32_t>(band);
            out.compute = static_cast<int32_t>(compute);
            out.col_tile = static_cast<int32_t>(col_tile);
            const size_t chunk = col_tile / output_col_tiles;
            const size_t chunk_tile = col_tile % output_col_tiles;
            out.io_offset =
                group_output_base + chunk * group_output_bytes +
                (band * computes + compute) * wide_out_bytes +
                chunk_tile * kTileOutBytes;
            out.column_offset = column;
            train.outputs.push_back(out);
          }
        }
      }
      out_column += static_cast<int64_t>(unit_cols * active);
    }
    train.config_words = std::move(config_words);
    train.io_bytes = io_bytes;
    return true;
  };

  std::vector<bool> consumed(static_cast<size_t>(graph.n_nodes), false);
  for (int32_t node_index = 0; node_index < graph.n_nodes; ++node_index) {
    if (consumed[static_cast<size_t>(node_index)]) continue;
    const ggml_tensor* node = graph.nodes[node_index];
    if (node == nullptr || node->op != GGML_OP_MUL_MAT) continue;
    if (!cmd::kBroadcastAll) {
      PlannedTrain chain;
      if (build_ffn_chain(node_index, chain)) {
        planned.trains.push_back(std::move(chain));
        for (int32_t j = 0; j < 4; ++j) {
          consumed[static_cast<size_t>(node_index + j)] = true;
        }
        continue;
      }
    }
    const ggml_tensor* weight = node->src[0];
    const ggml_tensor* input = node->src[1];
    if (weight == nullptr || input == nullptr) continue;
    const bool format_matches =
        (kFormatCode == 0 &&
         (weight->type == GGML_TYPE_Q4_0 || weight->type == GGML_TYPE_Q6_K)) ||
        (kFormatCode == 2 && weight->type == GGML_TYPE_Q4_0) ||
        (kFormatCode == 14 && weight->type == GGML_TYPE_Q6_K);
    if (!format_matches ||
        (input->type != GGML_TYPE_BF16 && input->type != GGML_TYPE_F32)) {
      continue;
    }
    const int32_t node_format =
        weight->type == GGML_TYPE_Q4_0 ? 2 : 14;
    const int32_t node_tile_rows =
        (kFormatCode == 0) ? (node_format == 2 ? 64 : 256) : cmd::kTileRows;
    PrenormMatch prenorm_match;
    bool prenorm_candidate =
        node_format == 2 && weight->type == GGML_TYPE_Q4_0 &&
        match_prenorm_input(input, weight->ne[0], prenorm_match);
    TrainGeometry geometry = choose_geometry(
        node_tile_rows, input->ne[1] > 0 ? input->ne[1] : 1,
        node_format == 2, geometry_override, prenorm_candidate);
    if (prenorm_candidate &&
        (geometry.batch_rows != 1 ||
         2 * static_cast<size_t>(geometry.wave_rows) >
             static_cast<size_t>(cmd::kInputValueBudget))) {
      prenorm_candidate = false;
      geometry = choose_geometry(
          node_tile_rows, input->ne[1] > 0 ? input->ne[1] : 1,
          node_format == 2, geometry_override, false);
    }
    if (!geometry_fits_budgets(geometry) ||
        geometry.wave_rows <= 0 ||
        geometry.wave_rows % node_tile_rows != 0 ||
        geometry.output_col_tiles <= 0) {
      continue;
    }
    const size_t node_tile_bytes = node_format == 2 ? 576 : 3392;
    const size_t node_tile_words = node_tile_bytes / 4;
    const int32_t object_tiles = static_cast<int32_t>(
        (static_cast<size_t>(cmd::kSpW) * 4) / node_tile_bytes);

    const int64_t rows = weight->ne[0];
    int64_t cols = weight->ne[1];
    if (rows <= 0 || cols <= 0 || rows % node_tile_rows != 0) continue;
    if (cols % (static_cast<int64_t>(group_unit_cols) * min_col_tiles) != 0) {
      continue;
    }
    if (weight->nb[1] <= 0 || weight->data == nullptr) continue;

    struct BatchItem {
      int32_t node_index = -1;
      const ggml_tensor* node = nullptr;
      const ggml_tensor* weight = nullptr;
      int64_t cols = 0;
      int64_t col_offset = 0;
    };
    std::vector<BatchItem> batch;
    batch.push_back({node_index, node, weight, cols, 0});
    if (!cmd::kBroadcastAll) {
      int64_t virtual_cols = cols;
      const int64_t max_units_per_chunk_early =
          static_cast<int64_t>(cmd::kGroups) * geometry.max_col_tiles;
      for (int32_t next_index = node_index + 1;
           next_index < graph.n_nodes; ++next_index) {
        if (consumed[static_cast<size_t>(next_index)]) continue;
        const ggml_tensor* next = graph.nodes[next_index];
        if (next == nullptr || next->op != GGML_OP_MUL_MAT) continue;
        const ggml_tensor* next_weight = next->src[0];
        const ggml_tensor* next_input = next->src[1];
        if (next_weight == nullptr || next_input == nullptr) continue;
        const bool next_format_matches =
            (kFormatCode == 0 &&
             (next_weight->type == GGML_TYPE_Q4_0 ||
              next_weight->type == GGML_TYPE_Q6_K)) ||
            (kFormatCode == 2 && next_weight->type == GGML_TYPE_Q4_0) ||
            (kFormatCode == 14 && next_weight->type == GGML_TYPE_Q6_K);
        if (!next_format_matches ||
            (next_input->type != GGML_TYPE_BF16 &&
             next_input->type != GGML_TYPE_F32)) {
          continue;
        }
        if (next_input->data != input->data ||
            next_weight->type != weight->type ||
            next_weight->ne[0] != rows ||
            next_weight->ne[1] <= 0 ||
            next_weight->ne[1] % (static_cast<int64_t>(group_unit_cols) *
                                  min_col_tiles) != 0 ||
            next_weight->nb[1] <= 0 || next_weight->data == nullptr) {
          break;
        }
        const int64_t next_cols = next_weight->ne[1];
        if ((virtual_cols + next_cols) / (group_unit_cols * min_col_tiles) >
            max_units_per_chunk_early) {
          break;
        }
        batch.push_back({next_index, next, next_weight, next_cols,
                         virtual_cols});
        consumed[static_cast<size_t>(next_index)] = true;
        virtual_cols += next_cols;
      }
      cols = virtual_cols;
    }
    auto map_column = [&](int64_t column) {
      struct MappedColumn {
        int32_t node_index;
        const ggml_tensor* weight;
        int64_t local_col;
      };
      for (const BatchItem& item : batch) {
        if (column >= item.col_offset &&
            column < item.col_offset + item.cols) {
          return MappedColumn{item.node_index, item.weight,
                              column - item.col_offset};
        }
      }
      return MappedColumn{batch[0].node_index, batch[0].weight, 0};
    };

    const size_t k_tiles_total =
        static_cast<size_t>(rows / node_tile_rows);
    const size_t wave_k_tiles = std::max<size_t>(
        1, static_cast<size_t>(geometry.wave_rows) /
               static_cast<size_t>(node_tile_rows));
    const size_t waves_per_phase =
        (k_tiles_total + wave_k_tiles - 1) / wave_k_tiles;
    const int64_t unit_cols =
        static_cast<int64_t>(group_unit_cols) * min_col_tiles;
    if (cols % unit_cols != 0) continue;
    const int64_t max_units_per_group =
        geometry.max_col_tiles / min_col_tiles;
    const int64_t total_units_all = cols / unit_cols;
    const int64_t max_units_per_chunk =
        static_cast<int64_t>(cmd::kGroups) * max_units_per_group;
    const int64_t chunk_count =
        (total_units_all + max_units_per_chunk - 1) / max_units_per_chunk;
    if (chunk_count < 1) continue;
    std::vector<int64_t> chunk_units;
    chunk_units.reserve(static_cast<size_t>(chunk_count));
    const int64_t base_chunk_units = total_units_all / chunk_count;
    const int64_t extra_chunk_units = total_units_all % chunk_count;
    for (int64_t c = 0; c < chunk_count; ++c) {
      chunk_units.push_back(
          base_chunk_units + (c < extra_chunk_units ? 1 : 0));
    }
    struct ChunkSpec {
      int64_t column_offset = 0;
      std::vector<int32_t> active_col_tiles;
    };
    std::vector<ChunkSpec> specs;
    specs.reserve(static_cast<size_t>(chunk_count));
    int64_t cursor_col = 0;
    bool valid_chunks = true;
    for (int64_t c = 0; c < chunk_count; ++c) {
      const int64_t chunk_cols = chunk_units[c] * unit_cols;
      const int64_t total_units = chunk_units[c];
      int64_t active_groups = std::min<int64_t>(cmd::kGroups, total_units);
      if (cmd::kBroadcastAll) {
        active_groups = cmd::kGroups;
      }
      if (active_groups < 1 || active_groups > cmd::kGroups ||
          (!cmd::kBroadcastAll && total_units < active_groups) ||
          total_units > active_groups * max_units_per_group) {
        valid_chunks = false;
        break;
      }
      ChunkSpec spec;
      spec.column_offset = cursor_col;
      const int64_t base_units = total_units / active_groups;
      const int64_t extra_units = total_units % active_groups;
      for (int64_t g = 0; g < active_groups; ++g) {
        const int64_t units = base_units + (g < extra_units ? 1 : 0);
        spec.active_col_tiles.push_back(
            static_cast<int32_t>(units * min_col_tiles));
      }
      specs.push_back(std::move(spec));
      cursor_col += chunk_cols;
    }
    if (!valid_chunks) continue;

    bool same_shape = true;
    for (size_t c = 1; c < specs.size(); ++c) {
      if (specs[c].active_col_tiles != specs[0].active_col_tiles) {
        same_shape = false;
        break;
      }
    }
    const size_t phase_count = specs.size();
    const bool merged_columns = same_shape && phase_count > 1;
    const size_t column_phases = merged_columns ? phase_count : 1;
    const size_t total_phases = column_phases;
    const size_t k_objects_per_phase =
        (k_tiles_total + wave_k_tiles - 1) / wave_k_tiles;
    const size_t total_waves = total_phases;
    const size_t padded_blocks =
        k_objects_per_phase + (k_objects_per_phase % 2);
    const size_t input_stream_bytes = (padded_blocks + 1) * kInputBytes;
    const size_t input_bytes = total_waves * input_stream_bytes;
    const size_t group_output_chunk_bytes =
        cmd::kRingSlots * cmd::kComputes * kOutputBytes;

    const size_t block_pairs = padded_blocks / 2;
    const uint32_t last_block_k = static_cast<uint32_t>(
        k_tiles_total - (k_objects_per_phase - 1) * wave_k_tiles);
    const uint32_t last_k_total =
        static_cast<uint32_t>(k_tiles_total - 1);
    const uint32_t full_object_words = static_cast<uint32_t>(
        static_cast<size_t>(object_tiles) * node_tile_words);

    const int32_t batch_rows = geometry.batch_rows;
    auto build_phases = [&](const std::vector<size_t>& phase_indices,
                            bool merged) -> PlannedTrain {
      const size_t pcount = phase_indices.size();
      const std::vector<int32_t>& active = specs[phase_indices[0]].active_col_tiles;
      std::vector<size_t> active_chunks(active.size(), 0);
      std::vector<size_t> output_prefix(active.size() + 1, 0);
      for (size_t g = 0; g < active.size(); ++g) {
        if (active[g] > 0) {
          active_chunks[g] =
              (static_cast<size_t>(active[g]) +
               static_cast<size_t>(geometry.output_col_tiles) - 1) /
              static_cast<size_t>(geometry.output_col_tiles);
        }
        output_prefix[g + 1] =
            output_prefix[g] + active_chunks[g] * group_output_chunk_bytes;
      }
      const size_t phase_output_bytes = output_prefix.back();
      const size_t output_bytes = total_phases * phase_output_bytes;
      PlannedTrain train;
      train.node_index = batch[0].node_index;
      train.geometry = geometry;
      for (const BatchItem& item : batch) {
        train.node_indices.push_back(item.node_index);
      }
      train.input_tensor = input;
      if (prenorm_candidate) {
        train.prenorm.enabled = true;
        train.prenorm.raw_input = prenorm_match.raw_input;
        train.prenorm.gain = prenorm_match.gain;
        train.prenorm.norm_node = prenorm_match.norm;
        train.prenorm.mul_node = prenorm_match.mul;
        train.prenorm.eps = prenorm_match.eps;
      }
      train.column_offset = specs[phase_indices[0]].column_offset;
      train.active_col_tiles = active;
      const size_t local_phases = pcount;
      const size_t local_waves_total = local_phases;
      train.wave_prenorm.assign(
          local_waves_total, static_cast<uint8_t>(prenorm_candidate ? 1 : 0));
      train.train.weights.resize(cmd::kGroups);
      std::vector<uint32_t> group_tail_words(active.size(), 0);
      size_t weight_offset = 0;
      for (size_t g = 0; g < active.size(); ++g) {
        if (active[g] == 0) continue;
        const size_t tile_phases = merged ? local_phases : 1;
        const size_t bytes_per_compute =
            k_tiles_total * cmd::kRingSlots *
            static_cast<size_t>(active[g]) * node_tile_bytes * tile_phases;
        const size_t slot_bytes = static_cast<size_t>(cmd::kSpW) * 4;
        const size_t slots =
            (bytes_per_compute + slot_bytes - 1) / slot_bytes;
        const size_t group_bytes =
            static_cast<size_t>(cmd::kComputes) * slots * slot_bytes;
        const size_t total_words =
            slots * static_cast<size_t>(cmd::kSpW);
        const size_t used_words = bytes_per_compute / 4;
        group_tail_words[g] =
            static_cast<uint32_t>(total_words - used_words);
        train.train.weights[g] = {weight_offset, group_bytes};
        weight_offset += group_bytes;
      }
      train.config_words.assign(
          local_waves_total * static_cast<size_t>(cmd::kGroups) * cmd::kBcW, 0);
      train.train.waves.resize(local_waves_total);
      train.train.wave_k_tiles.resize(local_waves_total);
      auto set_group_schedule = [&](size_t base, size_t index,
                                    int32_t col_tiles) {
        uint32_t object_count = 0;
        uint32_t tail_first = 0;
        uint32_t tail_tiles = 0;
        uint32_t tail_words = 0;
        if (col_tiles > 0) {
          const uint32_t ct = static_cast<uint32_t>(col_tiles);
          const uint32_t ot = static_cast<uint32_t>(object_tiles);
          const uint32_t tw = static_cast<uint32_t>(node_tile_words);
          object_count = (ct + ot - 1) / ot;
          tail_first = (object_count - 1) * ot;
          tail_tiles = ct - tail_first;
          tail_words = tail_tiles * tw;
        }
        train.config_words[base + 32 + index] = object_count;
        train.config_words[base + 40 + index] = object_count / 2;
        train.config_words[base + 48 + index] = object_count % 2;
        train.config_words[base + 56 + index] = tail_first;
        train.config_words[base + 64 + index] = tail_tiles;
        train.config_words[base + 72 + index] = tail_words;
      };
      for (size_t wave = 0; wave < local_waves_total; ++wave) {
        const size_t phase_index = wave;
        const size_t spec_index =
            phase_indices[merged ? phase_index : 0];
        const ChunkSpec& spec = specs[spec_index];
        train.train.wave_k_tiles[wave] =
            static_cast<int32_t>(k_tiles_total);
        Wave& out_wave = train.train.waves[wave];
        out_wave.groups.resize(cmd::kGroups);
        for (size_t g = 0; g < active.size(); ++g) {
          if (active[g] == 0) continue;
          const size_t object = wave * cmd::kGroups + g;
          Group& group = out_wave.groups[g];
          group.config = {object * kConfigBytes, kConfigBytes};
          group.input = {wave * input_stream_bytes, input_stream_bytes};
          const size_t group_output_base =
              input_bytes + phase_index * phase_output_bytes +
              output_prefix[g];
          group.output = {
              group_output_base,
              active_chunks[g] * group_output_chunk_bytes};
          const size_t base = object * cmd::kBcW;
          train.config_words[base] =
              static_cast<uint32_t>(node_format);
          train.config_words[base + 1] = 1;
          train.config_words[base + 2] =
              (wave + 1 == local_waves_total) ? 1 : 0;
          train.config_words[base + 3] = 1;
          train.config_words[base + 4] =
              static_cast<uint32_t>(object_tiles);
          train.config_words[base + 5] = full_object_words;
          train.config_words[base + 6] =
              static_cast<uint32_t>(wave_k_tiles);
          train.config_words[base + 7] =
              static_cast<uint32_t>(k_objects_per_phase);
          train.config_words[base + 8] =
              static_cast<uint32_t>(block_pairs);
          train.config_words[base + 10] = last_block_k;
          train.config_words[base + 11] = last_k_total;
          train.config_words[base + 12] =
              static_cast<uint32_t>(k_tiles_total);
          if (cmd::kBroadcastAll) {
            for (size_t j = 0; j < active.size(); ++j) {
              train.config_words[base + 16 + j] =
                  static_cast<uint32_t>(active[j]);
              train.config_words[base + 24 + j] =
                  group_tail_words[j];
              train.config_words[base + 80 + j] =
                  static_cast<uint32_t>(active_chunks[j]);
              train.config_words[base + kSourceBatchRows] =
                  static_cast<uint32_t>(batch_rows);
              train.config_words[base + kSourceChainedInput] = 0;
              train.config_words[base + kSourceOutputColTiles] =
                  static_cast<uint32_t>(geometry.output_col_tiles);
              train.config_words[base + kSourceWaveRows] =
                  static_cast<uint32_t>(geometry.wave_rows);
              train.config_words[base + kSourceMaxColTiles] =
                  static_cast<uint32_t>(geometry.max_col_tiles);
              set_group_schedule(base, j, active[j]);
            }
          } else {
            train.config_words[base + 16 + g] =
                static_cast<uint32_t>(active[g]);
            train.config_words[base + 24 + g] =
                group_tail_words[g];
            train.config_words[base + 80 + g] =
                static_cast<uint32_t>(active_chunks[g]);
            train.config_words[base + kSourceBatchRows] =
                static_cast<uint32_t>(batch_rows);
            train.config_words[base + kSourceChainedInput] = 0;
            train.config_words[base + kSourceOutputColTiles] =
                static_cast<uint32_t>(geometry.output_col_tiles);
            train.config_words[base + kSourceWaveRows] =
                static_cast<uint32_t>(geometry.wave_rows);
            train.config_words[base + kSourceMaxColTiles] =
                static_cast<uint32_t>(geometry.max_col_tiles);
            set_group_schedule(base, g, active[g]);
          }
          if (prenorm_candidate) {
            uint32_t eps_bits = 0;
            uint32_t inv_k_bits = 0;
            const float inv_k = 1.0f / static_cast<float>(rows);
            std::memcpy(&eps_bits, &prenorm_match.eps, sizeof(eps_bits));
            std::memcpy(&inv_k_bits, &inv_k, sizeof(inv_k_bits));
            train.config_words[base + kSourcePrenormEps] = eps_bits;
            train.config_words[base + kSourcePrenormInvK] = inv_k_bits;
          }
          (void)spec;
        }
      }
      for (size_t pi = 0; pi < pcount; ++pi) {
        const size_t spec_index = phase_indices[pi];
        const ChunkSpec& spec = specs[spec_index];
        int64_t group_column = spec.column_offset;
        for (size_t g = 0; g < active.size(); ++g) {
          const int32_t col_tiles = active[g];
          if (col_tiles == 0) continue;
          for (size_t band = 0; band < static_cast<size_t>(cmd::kRingSlots);
               ++band) {
            for (size_t compute = 0;
                 compute < static_cast<size_t>(cmd::kComputes); ++compute) {
              for (int32_t col_tile = 0; col_tile < col_tiles; ++col_tile) {
                const int64_t column =
                    group_column +
                    static_cast<int64_t>(
                        (band * cmd::kComputes + compute) * col_tiles +
                        col_tile) *
                        kTileCols;
                const auto mapped = map_column(column);
                WeightSource source;
                source.data =
                    static_cast<const uint8_t*>(mapped.weight->data) +
                    mapped.local_col *
                        static_cast<size_t>(mapped.weight->nb[1]);
                source.stride = mapped.weight->nb[1];
                source.format = node_format;
                source.rows = static_cast<int32_t>(rows);
                source.cols = kTileCols;
                source.group = static_cast<int32_t>(g);
                source.slot = static_cast<int32_t>(band);
                source.compute = static_cast<int32_t>(compute);
                source.col_tile = col_tile;
                source.chunk = merged ? static_cast<int32_t>(spec_index) : -1;
                train.weights.push_back(source);
              }
            }
          }
          group_column += static_cast<int64_t>(group_unit_cols) * col_tiles;
        }
      }
      const size_t wide_out_bytes = static_cast<size_t>(cmd::kOutW) * 4;
      constexpr size_t kTileOutBytes = 32;
      for (size_t pi = 0; pi < pcount; ++pi) {
        const size_t spec_index = phase_indices[pi];
        const ChunkSpec& spec = specs[spec_index];
        {
          const size_t phase_index = merged ? pi : 0;
          int64_t out_column = spec.column_offset;
          for (size_t g = 0; g < active.size(); ++g) {
            const int32_t col_tiles = active[g];
            if (col_tiles == 0) continue;
            const size_t group_io_base =
                input_bytes + phase_index * phase_output_bytes +
                output_prefix[g];
            const size_t group_output_size =
                active_chunks[g] * group_output_chunk_bytes;
            train.train.output_spans.push_back(
                Span{group_io_base, group_output_size});
            for (int32_t band = 0; band < cmd::kRingSlots; ++band) {
              for (int32_t compute = 0; compute < cmd::kComputes; ++compute) {
                const size_t wide_base =
                    static_cast<size_t>(band * cmd::kComputes + compute) *
                    wide_out_bytes;
                for (int32_t col_tile = 0; col_tile < col_tiles; ++col_tile) {
                  const int64_t column =
                      out_column +
                      static_cast<int64_t>(
                          (band * cmd::kComputes + compute) * col_tiles +
                          col_tile) *
                          kTileCols;
                  const auto mapped = map_column(column);
                  PlannedOutput out;
                  out.node_index = mapped.node_index;
                  out.group = static_cast<int32_t>(g);
                  out.band = band;
                  out.compute = compute;
                  out.col_tile = col_tile;
                  const size_t chunk =
                      static_cast<size_t>(col_tile) /
                      static_cast<size_t>(geometry.output_col_tiles);
                  const size_t chunk_tile =
                      static_cast<size_t>(col_tile) %
                      static_cast<size_t>(geometry.output_col_tiles);
                  out.io_offset =
                      group_io_base + chunk * group_output_chunk_bytes +
                      wide_base + chunk_tile * kTileOutBytes;
                  out.column_offset = mapped.local_col;
                  train.outputs.push_back(out);
                }
              }
            }
            out_column += static_cast<int64_t>(group_unit_cols) * col_tiles;
          }
        }
      }
      train.io_bytes = input_bytes + output_bytes;
      return train;
    };

    if (merged_columns) {
      std::vector<size_t> all_phases(phase_count);
      for (size_t i = 0; i < phase_count; ++i) all_phases[i] = i;
      planned.trains.push_back(build_phases(all_phases, merged_columns));
    } else {
      for (size_t c = 0; c < phase_count; ++c) {
        planned.trains.push_back(build_phases({c}, false));
      }
    }
  }

  // Fuse a final head matmul followed by scale/tanh/scale softcap into the
  // head train epilogue, skipping the three host activation nodes.
  auto fuse_softcap = [&](PlannedTrain& train) -> bool {
    if (train.node_indices.size() != 1 ||
        train.node_indices[0] != train.node_index) {
      return false;
    }
    const int32_t head_index = train.node_index;
    if (head_index < 0 || head_index + 3 >= graph.n_nodes) return false;
    const ggml_tensor* head = graph.nodes[head_index];
    const ggml_tensor* scale_in = graph.nodes[head_index + 1];
    const ggml_tensor* tanh = graph.nodes[head_index + 2];
    const ggml_tensor* scale_out = graph.nodes[head_index + 3];
    if (head == nullptr || scale_in == nullptr || tanh == nullptr ||
        scale_out == nullptr || head->op != GGML_OP_MUL_MAT ||
        scale_in->op != GGML_OP_SCALE || tanh->op != GGML_OP_UNARY ||
        scale_out->op != GGML_OP_SCALE ||
        tanh->op_params[0] != GGML_UNARY_OP_TANH ||
        scale_in->src[0] != head || tanh->src[0] != scale_in ||
        scale_out->src[0] != tanh) {
      return false;
    }
    if (head->type != GGML_TYPE_F32 || scale_in->type != GGML_TYPE_F32 ||
        tanh->type != GGML_TYPE_F32 || scale_out->type != GGML_TYPE_F32) {
      return false;
    }
    for (int32_t d = 0; d < GGML_MAX_DIMS; ++d) {
      if (scale_in->ne[d] != head->ne[d] ||
          tanh->ne[d] != head->ne[d] ||
          scale_out->ne[d] != head->ne[d]) {
        return false;
      }
    }
    for (int32_t j = 0; j < graph.n_nodes; ++j) {
      const ggml_tensor* n = graph.nodes[j];
      if (n == nullptr) continue;
      for (int32_t s = 0; s < GGML_MAX_SRC; ++s) {
        const ggml_tensor* src = n->src[s];
        if ((src == head && n != scale_in) ||
            (src == scale_in && n != tanh) ||
            (src == tanh && n != scale_out) ||
            src == scale_out) {
          return false;
        }
      }
    }
    const float inv = ggml_get_op_params_f32(scale_in, 0);
    const float inv_bias = ggml_get_op_params_f32(scale_in, 1);
    const float cap = ggml_get_op_params_f32(scale_out, 0);
    const float cap_bias = ggml_get_op_params_f32(scale_out, 1);
    if (!std::isfinite(inv) || !std::isfinite(cap) || inv == 0.0f ||
        cap == 0.0f || inv_bias != 0.0f || cap_bias != 0.0f) {
      return false;
    }
    for (PlannedOutput& out : train.outputs) {
      if (out.node_index != head_index) return false;
      out.node_index = head_index + 3;
    }
    train.node_indices = {head_index, head_index + 1, head_index + 2,
                          head_index + 3};
    uint32_t cap_bits = 0;
    uint32_t inv_bits = 0;
    std::memcpy(&cap_bits, &cap, sizeof(cap_bits));
    std::memcpy(&inv_bits, &inv, sizeof(inv_bits));
    for (size_t obj = 0; obj < train.config_words.size();
         obj += static_cast<size_t>(cmd::kBcW)) {
      if (train.config_words[obj] == 0) continue;
      if (obj + 15 >= train.config_words.size()) return false;
      train.config_words[obj + 13] = 3;
      train.config_words[obj + 14] = cap_bits;
      train.config_words[obj + 15] = inv_bits;
    }
    return true;
  };
  std::vector<int32_t> head_train_counts(static_cast<size_t>(graph.n_nodes), 0);
  for (const PlannedTrain& train : planned.trains) {
    if (train.node_index >= 0 &&
        train.node_index < static_cast<int32_t>(head_train_counts.size())) {
      ++head_train_counts[static_cast<size_t>(train.node_index)];
    }
  }
  for (PlannedTrain& train : planned.trains) {
    if (train.node_index >= 0 &&
        train.node_index < static_cast<int32_t>(head_train_counts.size()) &&
        head_train_counts[static_cast<size_t>(train.node_index)] == 1) {
      fuse_softcap(train);
    }
  }

  // Pack compatible single-chunk nodes that share the same activation into
  // one train with disjoint group sets. This is a conservative first step
  // toward planner.py's multi-op waves.
  std::vector<int> node_counts(static_cast<size_t>(graph.n_nodes), 0);
  for (const PlannedTrain& train : planned.trains) {
    for (int32_t node_index : train.node_indices) {
      if (node_index >= 0 &&
          node_index < static_cast<int32_t>(node_counts.size())) {
        ++node_counts[static_cast<size_t>(node_index)];
      }
    }
  }
  std::vector<PlannedTrain> packed;
  packed.reserve(planned.trains.size());
  for (PlannedTrain& train : planned.trains) {
    if (!packed.empty() &&
        can_merge_trains(packed.back(), train, node_counts)) {
      merge_train(packed.back(), train);
    } else if (!packed.empty() &&
               can_merge_sequential(packed.back(), train, node_counts)) {
      merge_sequential(packed.back(), train);
    } else {
      packed.push_back(std::move(train));
    }
  }
  // Small isolated matmuls are dominated by the per-entry launch floor on the
  // NPU.  When a graph has enough NPU work to amortise host fallback, leave
  // singleton tiny matmuls to the CPU fallback so their weights remain in the
  // host placeholder and they execute alongside the other host ops.
  constexpr int64_t kCpuOffloadMaxWeightElems = 512 * 1024;
  if (packed.size() >= 8) {
    std::vector<PlannedTrain> kept;
    kept.reserve(packed.size());
    for (PlannedTrain& train : packed) {
      bool offload = false;
      if (train.node_indices.size() == 1 && train.node_index >= 0 &&
          train.node_index < graph.n_nodes) {
        const ggml_tensor* node = graph.nodes[train.node_index];
        const ggml_tensor* weight =
            node != nullptr ? node->src[0] : nullptr;
        if (weight != nullptr && weight->ne[0] > 0 && weight->ne[1] > 0 &&
            weight->ne[0] * weight->ne[1] <= kCpuOffloadMaxWeightElems) {
          offload = true;
        }
      }
      if (!offload) kept.push_back(std::move(train));
    }
    if (!kept.empty()) packed = std::move(kept);
  }
  planned.trains = std::move(packed);
  for (PlannedTrain& train : planned.trains) {
    if (!train.prenorm.enabled) continue;
    bool ok = true;
    int32_t norm_index = -1;
    int32_t mul_index = -1;
    for (int32_t j = 0; j < graph.n_nodes; ++j) {
      const ggml_tensor* n = graph.nodes[j];
      if (n == train.prenorm.norm_node) norm_index = j;
      if (n == train.prenorm.mul_node) mul_index = j;
    }
    if (norm_index < 0 || mul_index < 0) ok = false;
    for (int32_t j = 0; j < graph.n_nodes && ok; ++j) {
      const ggml_tensor* n = graph.nodes[j];
      if (n == nullptr) continue;
      for (int32_t s = 0; s < GGML_MAX_SRC; ++s) {
        const ggml_tensor* src = n->src[s];
        if (src == train.prenorm.norm_node &&
            n != train.prenorm.mul_node) {
          ok = false;
          break;
        }
        if (src == train.prenorm.mul_node) {
          if (n->op != GGML_OP_MUL_MAT || n->src[1] != src) {
            ok = false;
            break;
          }
          bool in_train = false;
          for (int32_t node_index : train.node_indices) {
            if (node_index == j) {
              in_train = true;
              break;
            }
          }
          if (!in_train) {
            ok = false;
            break;
          }
        }
      }
    }
    if (ok) {
      for (int32_t index : {norm_index, mul_index}) {
        if (std::find(train.skipped_nodes.begin(),
                      train.skipped_nodes.end(), index) ==
            train.skipped_nodes.end()) {
          train.skipped_nodes.push_back(index);
        }
      }
      train.prenorm.raw_input = nullptr;
      train.prenorm.gain = nullptr;
      train.prenorm.norm_node = nullptr;
      train.prenorm.mul_node = nullptr;
    } else {
      train.prenorm = PrenormInfo{};
      train.skipped_nodes.clear();
      train.wave_prenorm.assign(train.train.waves.size(), 0);
      for (size_t base = 0; base < train.config_words.size();
           base += static_cast<size_t>(cmd::kBcW)) {
        if (base + kSourcePrenormInvK >= train.config_words.size()) break;
        train.config_words[base + kSourcePrenormEps] = 0;
        train.config_words[base + kSourcePrenormInvK] = 0;
      }
    }
  }
  return planned;
}

}  // namespace spiral::next
