#include "spiral_next_backend.h"

#include "ggml-impl.h"
#include "ggml-backend.h"
#include "layout.h"
#include "runner.h"
#include "spiral_planner.h"
#include "train_template.h"
#include "next/host/rope_table.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace spiral::next::backend {
namespace {

constexpr uint64_t kLinkMagic = 0x5358ull << 48;  // "SX"

struct Chunk {
  PlannedTrain planned;
  std::shared_ptr<TrainWeights> weights;
  std::vector<uint8_t> io;
};

struct Entry {
  int32_t node_index = -1;
  std::vector<int32_t> node_indices;
  std::vector<int32_t> skipped_nodes;
  std::vector<int32_t> output_ids;
  std::vector<Chunk> chunks;
};

struct Plan {
  uint32_t id = 0;
  uint64_t key = 0;
  std::vector<Entry> entries;
  std::vector<int32_t> entry_at;
};

}  // namespace

struct Cache {
  std::unique_ptr<Runner> runner;
  std::unordered_map<uint64_t, uint32_t> key_to_id;
  std::unordered_map<uint32_t, Plan> plans;
  std::unordered_map<uint64_t, std::shared_ptr<TrainWeights>> weights;
  uint32_t next_id = 1;
};

namespace {

struct ProfileTicketAccum {
  double build = 0.0;
  double upload = 0.0;
  double start = 0.0;
  double wait = 0.0;
  double sync = 0.0;
};
thread_local ProfileTicketAccum profile_tickets;

double opt_us() {
  using Clock = std::chrono::steady_clock;
  static const Clock::time_point epoch = Clock::now();
  return std::chrono::duration<double, std::micro>(
             Clock::now() - epoch)
      .count();
}

uint64_t graph_key(const ggml_cgraph* cgraph) {
  uint64_t key = 0xcbf29ce484222325ull;
  auto mix = [&key](uint64_t value) {
    key ^= value;
    key *= 0x100000001b3ull;
  };
  for (int32_t i = 0; i < cgraph->n_nodes; ++i) {
    const ggml_tensor* node = cgraph->nodes[i];
    mix(static_cast<uint64_t>(node->op));
    for (const char* p = node->name; p != nullptr && *p != '\0'; ++p) {
      mix(static_cast<unsigned char>(*p));
    }
    if (node->op != GGML_OP_MUL_MAT) continue;
    const ggml_tensor* weight = node->src[0];
    const ggml_tensor* input = node->src[1];
    if (weight != nullptr) {
      mix(reinterpret_cast<uintptr_t>(weight));
      mix(reinterpret_cast<uintptr_t>(weight->data));
      mix(weight_epoch(weight));
      mix(static_cast<uint64_t>(weight->type));
      mix(static_cast<uint64_t>(weight->ne[0]));
      mix(static_cast<uint64_t>(weight->ne[1]));
      mix(static_cast<uint64_t>(weight->nb[1]));
    }
    if (input != nullptr) {
      mix(static_cast<uint64_t>(input->type));
      mix(static_cast<uint64_t>(input->ne[0]));
      mix(static_cast<uint64_t>(input->ne[1]));
    }
    mix(static_cast<uint64_t>(node->type));
    mix(static_cast<uint64_t>(node->ne[0]));
  }
  return key;
}

void* pack_link(uint32_t plan_id, uint32_t entry_index) {
  const uint64_t value = kLinkMagic |
                         (static_cast<uint64_t>(plan_id) << 16) |
                         static_cast<uint64_t>(entry_index + 1);
  return reinterpret_cast<void*>(static_cast<uintptr_t>(value));
}

bool decode_link(const void* extra, uint32_t& plan_id, uint32_t& entry_index) {
  const uint64_t value =
      static_cast<uint64_t>(reinterpret_cast<uintptr_t>(extra));
  if ((value >> 48) != (kLinkMagic >> 48)) return false;
  plan_id = static_cast<uint32_t>((value >> 16) & 0xffffffffu);
  const uint32_t entry = static_cast<uint32_t>(value & 0xffffu);
  if (entry == 0) return false;
  entry_index = entry - 1;
  return true;
}

bool entry_contains(const Entry& entry, int32_t node) {
  for (int32_t candidate : entry.node_indices) {
    if (candidate == node) return true;
  }
  for (int32_t candidate : entry.skipped_nodes) {
    if (candidate == node) return true;
  }
  return false;
}

void clear_links(Cache& cache, ggml_cgraph* cgraph) {
  for (int32_t i = 0; i < cgraph->n_nodes; ++i) {
    ggml_tensor* node = cgraph->nodes[i];
    uint32_t plan_id = 0;
    uint32_t entry = 0;
    if (decode_link(node->extra, plan_id, entry) &&
        cache.plans.count(plan_id) != 0) {
      node->extra = nullptr;
    }
  }
}

}  // namespace

bool supports_mul_mat(const ggml_tensor* op) {
  if (op == nullptr || op->op != GGML_OP_MUL_MAT) return false;
  const ggml_tensor* weight = op->src[0];
  const ggml_tensor* input = op->src[1];
  if (weight == nullptr || input == nullptr || op->src[2] != nullptr ||
      op->src[3] != nullptr || op->type != GGML_TYPE_F32) {
    return false;
  }
  const bool format_matches =
      (spiral::next::cmd::kFormatCode == 2 &&
       weight->type == GGML_TYPE_Q4_0) ||
      (spiral::next::cmd::kFormatCode == 14 &&
       weight->type == GGML_TYPE_Q6_K);
  if (!format_matches || weight->view_src != nullptr ||
      !ggml_is_contiguous(weight) || weight->ne[2] != 1 ||
      weight->ne[3] != 1) {
    return false;
  }
  if ((input->type != GGML_TYPE_F32 && input->type != GGML_TYPE_BF16) ||
      !ggml_is_contiguous(input) || input->view_src != nullptr ||
      input->ne[0] != weight->ne[0]) {
    return false;
  }
  if (!ggml_is_contiguous(op) || op->ne[0] != weight->ne[1]) return false;
  const int64_t rows = weight->ne[0];
  const int64_t cols = weight->ne[1];
  if (rows <= 0 || cols <= 0 ||
      rows % spiral::next::cmd::kTileRows != 0) {
    return false;
  }
  const int64_t group_unit =
      spiral::next::cmd::kComputes * spiral::next::cmd::kRingSlots * 16;
  const int64_t min_col_tiles = 1;
  return cols % (group_unit * min_col_tiles) == 0;
}

std::shared_ptr<Cache> create(const char* xclbin) {
  if (xclbin == nullptr || xclbin[0] == '\0') return nullptr;
  try {
    auto cache = std::make_shared<Cache>();
    cache->runner = std::make_unique<Runner>(xclbin);
    return cache;
  } catch (const std::exception& error) {
    GGML_LOG_ERROR("spiral next: cannot load %s: %s\n", xclbin, error.what());
    return nullptr;
  }
}

bool optimize(Cache& cache, ggml_cgraph* cgraph) {
  if (cgraph == nullptr || cache.runner == nullptr) return false;
  const bool debug = std::getenv("SPIRAL_NEXT_DEBUG") != nullptr;
  if (debug) {
    std::fprintf(stderr, "spiral next: optimize nodes=%d\n",
                 cgraph->n_nodes);
  }
  uint64_t key = graph_key(cgraph);
  const char* name_filter = std::getenv("SPIRAL_NEXT_TENSOR");
  const bool first_only = std::getenv("SPIRAL_NEXT_MATMUL_ONLY") != nullptr;
  if (name_filter != nullptr) {
    for (const char* p = name_filter; *p != '\0'; ++p) {
      key = (key ^ static_cast<unsigned char>(*p)) * 0x100000001b3ull;
    }
  }
  if (first_only) key = (key ^ 0x9e3779b97f4a7c15ull) * 0x100000001b3ull;
  clear_links(cache, cgraph);

  auto cached = cache.key_to_id.find(key);
  if (cached != cache.key_to_id.end()) {
    auto found = cache.plans.find(cached->second);
    if (found != cache.plans.end()) {
      Plan& plan = found->second;
      for (size_t e = 0; e < plan.entries.size(); ++e) {
        for (int32_t node : plan.entries[e].node_indices) {
          if (node >= 0 && node < cgraph->n_nodes) {
            cgraph->nodes[node]->extra =
                pack_link(plan.id, static_cast<uint32_t>(e));
          }
        }
        for (int32_t node : plan.entries[e].skipped_nodes) {
          if (node >= 0 && node < cgraph->n_nodes) {
            cgraph->nodes[node]->extra =
                pack_link(plan.id, static_cast<uint32_t>(e));
          }
        }
      }
      if (debug) {
        std::fprintf(stderr, "spiral next: cache hit %zu trains\n",
                     plan.entries.size());
      }
      if (std::getenv("SPIRAL_NEXT_PROFILE") != nullptr) {
        std::fprintf(stderr, "SPIRAL_PROFILE OPT_HIT nodes=%d entries=%zu t=%.1f\n",
                     cgraph->n_nodes, plan.entries.size(), opt_us());
      }
      return true;
    }
  }

  try {
    const bool opt_profile = std::getenv("SPIRAL_NEXT_PROFILE") != nullptr;
    const double opt_start = opt_profile ? opt_us() : 0.0;
    if (cache.weights.size() > 2048) cache.weights.clear();
    auto weight_key = [&](const PlannedTrain& pt) {
      uint64_t h = 0xcbf29ce484222325ull;
      auto mix = [&h](uint64_t value) {
        h ^= value;
        h *= 0x100000001b3ull;
      };
      for (const Span& span : pt.train.weights) {
        mix(span.offset);
        mix(span.bytes);
      }
      mix(pt.train.waves.size());
      mix(pt.train.wave_k_tiles.size());
      for (int32_t value : pt.train.wave_k_tiles) mix(value);
      mix(pt.weights.size());
      for (const WeightSource& source : pt.weights) {
        mix(reinterpret_cast<uintptr_t>(source.data));
        mix(static_cast<uint64_t>(source.stride));
        mix(static_cast<uint64_t>(source.format));
        mix(static_cast<uint64_t>(source.rows));
        mix(static_cast<uint64_t>(source.cols));
        mix(static_cast<uint64_t>(source.group));
        mix(static_cast<uint64_t>(source.slot));
        mix(static_cast<uint64_t>(source.compute));
        mix(static_cast<uint64_t>(source.col_tile));
        mix(static_cast<uint64_t>(source.chunk));
        mix(static_cast<uint64_t>(source.row_layout));
      }
      for (int32_t node_index : pt.node_indices) {
        if (node_index < 0 || node_index >= cgraph->n_nodes) continue;
        const ggml_tensor* node = cgraph->nodes[node_index];
        if (node != nullptr && node->src[0] != nullptr) {
          mix(weight_epoch(node->src[0]));
        }
      }
      return h;
    };
    PlannerOptions planner_options;
    planner_options.allow_npu_attention =
        std::getenv("SPIRAL_NEXT_NO_ATTN") == nullptr;
    Planner planner(planner_options);
    PlannedGraph planned = planner.plan(*cgraph);
    const double plan_done = opt_profile ? opt_us() : 0.0;
    if (debug) {
      for (int32_t d = 0; d < cgraph->n_nodes; ++d) {
        const ggml_tensor* n = cgraph->nodes[d];
        if (n->op != GGML_OP_MUL_MAT || n->src[0] == nullptr ||
            n->src[1] == nullptr) {
          continue;
        }
        std::fprintf(stderr,
                     "spiral next debug: node=%d name=%s wtype=%d K=%lld N=%lld itype=%d\n",
                     d, n->name, static_cast<int>(n->src[0]->type),
                     static_cast<long long>(n->src[0]->ne[0]),
                     static_cast<long long>(n->src[0]->ne[1]),
                     static_cast<int>(n->src[1]->type));
      }
      size_t attention_trains = 0;
      for (const auto& t : planned.trains) {
        if (t.attention.enabled) ++attention_trains;
      }
      std::fprintf(stderr,
                   "spiral next debug: planned trains=%zu attention=%zu\n",
                   planned.trains.size(), attention_trains);
    }
    if (planned.trains.empty()) return false;

    if (cache.plans.size() >= 8) {
      cache.plans.clear();
      cache.key_to_id.clear();
    }
    Plan plan;
    plan.id = cache.next_id++;
    plan.key = key;
    plan.entry_at.assign(static_cast<size_t>(cgraph->n_nodes), -1);
    double prepare_us = 0.0;
    for (auto& pt : planned.trains) {
      if (pt.node_index < 0 || pt.node_index >= cgraph->n_nodes) continue;
      if (name_filter != nullptr &&
          std::strstr(cgraph->nodes[pt.node_index]->name, name_filter) ==
              nullptr) {
        continue;
      }
      const bool can_append =
          !plan.entries.empty() &&
          plan.entries.back().node_indices.size() == 1 &&
          pt.node_indices.size() == 1 &&
          plan.entries.back().node_index == pt.node_index;
      if (!can_append) {
        if (first_only) break;
        Entry entry;
        entry.node_index = pt.node_index;
        entry.node_indices = pt.node_indices;
        entry.skipped_nodes = pt.skipped_nodes;
        if (entry.node_indices.empty()) {
          entry.node_indices.push_back(pt.node_index);
        }
        const int32_t entry_index =
            static_cast<int32_t>(plan.entries.size());
        for (int32_t node : entry.node_indices) {
          if (node >= 0 && node < cgraph->n_nodes) {
            plan.entry_at[node] = entry_index;
          }
        }
        for (int32_t node : entry.skipped_nodes) {
          if (node >= 0 && node < cgraph->n_nodes) {
            plan.entry_at[node] = entry_index;
          }
        }
        plan.entries.push_back(std::move(entry));
      } else if (!pt.skipped_nodes.empty()) {
        Entry& existing = plan.entries.back();
        const int32_t entry_index =
            static_cast<int32_t>(plan.entries.size() - 1);
        for (int32_t node : pt.skipped_nodes) {
          if (node < 0 || node >= cgraph->n_nodes) continue;
          if (!entry_contains(existing, node)) {
            existing.skipped_nodes.push_back(node);
          }
          plan.entry_at[node] = entry_index;
        }
      }
      Entry& entry = plan.entries.back();
      Chunk chunk;
      chunk.planned = std::move(pt);
      chunk.io.assign(chunk.planned.io_bytes, 0);
      const double prep_start = opt_profile ? opt_us() : 0.0;
      const uint64_t wkey = weight_key(chunk.planned);
      auto found_weights = cache.weights.find(wkey);
      if (found_weights != cache.weights.end()) {
        chunk.weights = found_weights->second;
      } else {
        chunk.weights = std::make_shared<TrainWeights>(
            cache.runner->prepare(chunk.planned.train,
                                  chunk.planned.weights.data(),
                                  chunk.planned.weights.size()));
        cache.weights.emplace(wkey, chunk.weights);
      }
      if (opt_profile) prepare_us += opt_us() - prep_start;
      entry.chunks.push_back(std::move(chunk));
    }

    if (plan.entries.empty()) return false;
    for (Entry& entry : plan.entries) {
      for (const Chunk& chunk : entry.chunks) {
        for (const PlannedOutput& out : chunk.planned.outputs) {
          if (std::find(entry.output_ids.begin(), entry.output_ids.end(),
                        out.node_index) == entry.output_ids.end()) {
            entry.output_ids.push_back(out.node_index);
          }
        }
      }
    }
    for (size_t e = 0; e < plan.entries.size(); ++e) {
      for (int32_t node : plan.entries[e].node_indices) {
        if (node >= 0 && node < cgraph->n_nodes) {
          cgraph->nodes[node]->extra =
              pack_link(plan.id, static_cast<uint32_t>(e));
        }
      }
      for (int32_t node : plan.entries[e].skipped_nodes) {
        if (node >= 0 && node < cgraph->n_nodes) {
          cgraph->nodes[node]->extra =
              pack_link(plan.id, static_cast<uint32_t>(e));
        }
      }
    }
    if (debug) {
      std::fprintf(stderr, "spiral next: cached %zu trains for %d nodes\n",
                   plan.entries.size(), cgraph->n_nodes);
    }
    if (opt_profile) {
      std::fprintf(
          stderr,
          "SPIRAL_PROFILE OPT_MISS nodes=%d entries=%zu plan_us=%.1f prepare_us=%.1f total_us=%.1f t=%.1f\n",
          cgraph->n_nodes, plan.entries.size(), plan_done - opt_start,
          prepare_us, opt_us() - opt_start, opt_us());
    }
    const uint32_t id = plan.id;
    cache.key_to_id.emplace(key, id);
    cache.plans.emplace(id, std::move(plan));
    return true;
  } catch (const std::exception& error) {
    GGML_LOG_ERROR("spiral next: plan failed: %s\n", error.what());
    return false;
  }
}

namespace {

double profile_us() {
  using Clock = std::chrono::steady_clock;
  static const Clock::time_point epoch = Clock::now();
  return std::chrono::duration<double, std::micro>(
             Clock::now() - epoch)
      .count();
}

bool run_cpu_range(ggml_backend* cpu, ggml_cgraph* cgraph, int32_t node,
                   int32_t count) {
  if (cpu == nullptr || count <= 0) return false;
  ggml_cgraph sub{};
  sub.n_nodes = count;
  sub.nodes = cgraph->nodes + node;
  sub.use_counts = cgraph->use_counts;
  sub.visited_hash_set = cgraph->visited_hash_set;
  sub.order = cgraph->order;
  return ggml_backend_graph_compute(cpu, &sub) == GGML_STATUS_SUCCESS;
}

bool read_i32_at(const ggml_tensor* tensor, int64_t index, int32_t& out,
                 int depth = 0) {
  if (tensor == nullptr || depth > 16 || index < 0) return false;
  if (tensor->op == GGML_OP_NONE) {
    if (tensor->type != GGML_TYPE_I32 || tensor->data == nullptr) {
      return false;
    }
    if (index >= tensor->ne[0] * tensor->ne[1] * tensor->ne[2] * tensor->ne[3]) {
      return false;
    }
    out = static_cast<const int32_t*>(tensor->data)[index];
    return true;
  }
  if (tensor->op == GGML_OP_RESHAPE || tensor->op == GGML_OP_VIEW ||
      tensor->op == GGML_OP_CPY) {
    return read_i32_at(tensor->src[0], index, out, depth + 1);
  }
  if (tensor->op == GGML_OP_GET_ROWS) {
    const ggml_tensor* src = tensor->src[0];
    const ggml_tensor* ids = tensor->src[1];
    if (src == nullptr || ids == nullptr || ids->type != GGML_TYPE_I32 ||
        ids->data == nullptr) {
      return false;
    }
    const int64_t row_len = src->ne[0] > 0 ? src->ne[0] : 1;
    const int64_t id_index = index / row_len;
    const int64_t col = index % row_len;
    const int64_t ids_count =
        ids->ne[0] * ids->ne[1] * ids->ne[2] * ids->ne[3];
    if (id_index >= ids_count) return false;
    const int32_t row = static_cast<const int32_t*>(ids->data)[id_index];
    if (row < 0) return false;
    return read_i32_at(src, static_cast<int64_t>(row) * row_len + col,
                       out, depth + 1);
  }
  return false;
}

bool resolve_attention_position(const ggml_cgraph* cgraph,
                                const spiral::next::AttentionTrainInfo& info,
                                int64_t row, int32_t& out) {
  if (cgraph == nullptr || info.rope_node_index < 0 ||
      info.rope_node_index >= cgraph->n_nodes) {
    return false;
  }
  const ggml_tensor* rope = cgraph->nodes[info.rope_node_index];
  if (rope == nullptr || rope->op != GGML_OP_ROPE ||
      rope->src[1] == nullptr) {
    return false;
  }
  return read_i32_at(rope->src[1], row, out);
}

bool write_gain_bf16(const ggml_tensor* gain, uint8_t* dst, int32_t dim) {
  if (gain == nullptr || gain->data == nullptr || dim <= 0 ||
      gain->ne[0] != dim) {
    return false;
  }
  if (gain->type == GGML_TYPE_F32) {
    ggml_fp32_to_bf16_row_ref(
        static_cast<const float*>(gain->data),
        reinterpret_cast<ggml_bf16_t*>(dst), dim);
    return true;
  }
  if (gain->type == GGML_TYPE_BF16) {
    std::memcpy(dst, gain->data, static_cast<size_t>(dim) * 2);
    return true;
  }
  return false;
}

void fill_ones_bf16(uint8_t* dst, int32_t dim) {
  auto* out = reinterpret_cast<uint16_t*>(dst);
  for (int32_t i = 0; i < dim; ++i) out[i] = 0x3f80u;
}

thread_local std::vector<std::vector<uint16_t>> result_buffers;

bool execute_entry(Cache& cache, Entry& entry, ggml_cgraph* cgraph,
                   std::vector<std::vector<uint16_t>>& deferred) {
  if (cache.runner == nullptr || entry.chunks.empty() ||
      entry.node_indices.empty()) {
    return false;
  }
  const auto& planned0 = entry.chunks[0].planned;
  const bool prenorm = planned0.prenorm.enabled;
  const ggml_tensor* primary = cgraph->nodes[entry.node_index];
  if (primary == nullptr) return false;
  const ggml_tensor* primary_src1 = primary->src[1];
  const ggml_tensor* gain_tensor = nullptr;
  if (prenorm) {
    const ggml_tensor* mul = primary_src1;
    if (mul == nullptr || mul->op != GGML_OP_MUL ||
        mul->src[0] == nullptr || mul->src[1] == nullptr) {
      return false;
    }
    const ggml_tensor* norm = mul->src[0];
    if (norm->op != GGML_OP_RMS_NORM || norm->src[0] == nullptr) {
      return false;
    }
    gain_tensor = mul->src[1];
    primary_src1 = norm->src[0];
    if (gain_tensor->type != GGML_TYPE_F32 ||
        gain_tensor->ne[0] != primary->src[0]->ne[0] ||
        primary_src1->ne[1] != 1) {
      return false;
    }
  }
  if (primary_src1 == nullptr) return false;
  const int64_t rows = primary->src[0] != nullptr ? primary->src[0]->ne[0] : 0;
  const int64_t total_rows = primary_src1->ne[1];
  if (rows <= 0 || total_rows < 0) return false;
  // KV-shared layers can prune a prefill ubatch to zero rows when the batch
  // does not contain the output token. The graph still carries those nodes,
  // so this entry is a valid no-op.
  if (total_rows == 0) return true;

  const auto& geometry = planned0.geometry;
  const int32_t batch_rows = geometry.batch_rows;
  if (batch_rows < 1 ||
      batch_rows > spiral::next::cmd::kMaxBatchRows ||
      geometry.wave_rows <= 0 || geometry.output_col_tiles <= 0 ||
      geometry.max_col_tiles <= 0) {
    return false;
  }
  if (static_cast<int64_t>(geometry.wave_rows) * batch_rows >
          spiral::next::cmd::kInputValueBudget ||
      static_cast<int64_t>(geometry.output_col_tiles) * batch_rows >
          spiral::next::cmd::kOutputTileBudget ||
      static_cast<int64_t>(geometry.max_col_tiles) * batch_rows >
          spiral::next::cmd::kAccumTileRowBudget) {
    return false;
  }
  for (const Chunk& chunk : entry.chunks) {
    const auto& other = chunk.planned.geometry;
    if (other.batch_rows != geometry.batch_rows ||
        other.wave_rows != geometry.wave_rows ||
        other.output_col_tiles != geometry.output_col_tiles ||
        other.max_col_tiles != geometry.max_col_tiles) {
      return false;
    }
    if (chunk.planned.prenorm.enabled != prenorm) return false;
    if (chunk.planned.attention.enabled && batch_rows != 1) return false;
  }
  if (prenorm && (batch_rows != 1 || total_rows != 1)) return false;

  const std::vector<int32_t>& output_ids = entry.output_ids;
  if (output_ids.empty()) return false;
  std::vector<const ggml_tensor*> output_nodes;
  std::vector<uint16_t*> results;
  output_nodes.reserve(output_ids.size());
  results.reserve(output_ids.size());
  if (result_buffers.size() < output_ids.size()) {
    result_buffers.resize(output_ids.size());
  }
  for (size_t p = 0; p < output_ids.size(); ++p) {
    const int32_t node_index = output_ids[p];
    if (node_index < 0 || node_index >= cgraph->n_nodes) return false;
    const ggml_tensor* node = cgraph->nodes[node_index];
    if (node == nullptr || node->src[0] == nullptr ||
        node->data == nullptr || node->type != GGML_TYPE_F32 ||
        node->ne[0] <= 0 || node->ne[1] != total_rows) {
      return false;
    }
    output_nodes.push_back(node);
    if (node_index == entry.node_index) {
      const size_t needed =
          static_cast<size_t>(node->ne[0]) * static_cast<size_t>(batch_rows);
      auto& buffer = result_buffers[p];
      if (buffer.size() < needed) buffer.resize(needed);
      results.push_back(buffer.data());
    } else {
      results.push_back(nullptr);
    }
  }

  constexpr size_t kBandCols = 16;
  constexpr size_t kTileOutBytes = 32;
  const int32_t bands = spiral::next::cmd::kRingSlots;
  const int32_t computes = spiral::next::cmd::kComputes;
  const int32_t max_col_tiles = geometry.max_col_tiles;

  const auto& first_waves = planned0.train.waves;
  if (first_waves.empty()) return false;
  const size_t waves_count = first_waves.size();
  std::vector<std::vector<Span>> wave_input_spans(waves_count);
  std::vector<size_t> wave_input_bytes(waves_count, 0);
  for (size_t wave = 0; wave < waves_count; ++wave) {
    for (const Group& group : first_waves[wave].groups) {
      if (group.input.bytes == 0) continue;
      if (wave_input_bytes[wave] == 0) wave_input_bytes[wave] = group.input.bytes;
      if (group.input.bytes != wave_input_bytes[wave]) return false;
      bool seen = false;
      for (const Span& existing : wave_input_spans[wave]) {
        if (existing.offset == group.input.offset &&
            existing.bytes == group.input.bytes) {
          seen = true;
          break;
        }
      }
      if (!seen) wave_input_spans[wave].push_back(group.input);
    }
    if (wave_input_bytes[wave] == 0 ||
        wave_input_bytes[wave] % 2 != 0) {
      return false;
    }
  }
  const size_t step_rows =
      spiral::next::cmd::kFormatCode == 0
          ? (primary->src[0]->type == GGML_TYPE_Q4_0 ? 64 : 256)
          : static_cast<size_t>(spiral::next::cmd::kTileRows);
  const size_t step_bytes = step_rows * 2;
  if (rows % static_cast<int64_t>(step_rows) != 0) return false;
  const size_t k_tiles_total = static_cast<size_t>(rows) / step_rows;
  if (k_tiles_total == 0) return false;
  const size_t wave_rows = static_cast<size_t>(geometry.wave_rows);
  if (wave_rows % step_rows != 0) return false;
  const size_t step_rows_per_object = wave_rows / step_rows;
  if (step_rows_per_object == 0) return false;
  const size_t input_object_bytes =
      static_cast<size_t>(spiral::next::cmd::kBcW) * 4;
  if (input_object_bytes == 0 ||
      wave_rows * static_cast<size_t>(batch_rows) * 2 >
          input_object_bytes) {
    return false;
  }
  std::vector<int32_t> wave_k_tiles = planned0.train.wave_k_tiles;
  if (wave_k_tiles.empty()) wave_k_tiles.assign(waves_count, 1);
  if (wave_k_tiles.size() != waves_count) return false;
  std::vector<uint8_t> chained = planned0.wave_chained_input;
  if (chained.empty()) chained.assign(waves_count, 0);
  if (chained.size() != waves_count) return false;
  for (const Chunk& chunk : entry.chunks) {
    if (chunk.planned.train.waves.size() != waves_count) return false;
    if (!chunk.planned.train.wave_k_tiles.empty() &&
        chunk.planned.train.wave_k_tiles != wave_k_tiles) {
      return false;
    }
    if (!chunk.planned.wave_chained_input.empty() &&
        chunk.planned.wave_chained_input != chained) {
      return false;
    }
  }
  for (size_t wave = 0; wave < waves_count; ++wave) {
    if (chained[wave]) continue;
    if (wave_k_tiles[wave] <= 0 ||
        static_cast<size_t>(wave_k_tiles[wave]) != k_tiles_total) {
      return false;
    }
    if (wave_input_bytes[wave] % input_object_bytes != 0) return false;
  }

  for (size_t p = 0; p < output_nodes.size(); ++p) {
    if (output_ids[p] == entry.node_index) continue;
    const int64_t cols = output_nodes[p]->ne[0];
    deferred[static_cast<size_t>(output_ids[p])].assign(
        static_cast<size_t>(total_rows * cols), 0);
  }

  const size_t row_out_bytes =
      static_cast<size_t>(geometry.output_col_tiles) * kTileOutBytes;
  if (row_out_bytes == 0 ||
      row_out_bytes * static_cast<size_t>(batch_rows) >
          static_cast<size_t>(spiral::next::cmd::kOutW) * 4) {
    return false;
  }

  if (prenorm) {
    if (gain_tensor == nullptr || gain_tensor->data == nullptr ||
        gain_tensor->type != GGML_TYPE_F32 ||
        gain_tensor->ne[0] != rows) {
      return false;
    }
  }
  std::vector<float> normalized_f32;
  if (prenorm) normalized_f32.resize(static_cast<size_t>(rows));
  std::vector<TrainTicket> tickets;
  tickets.reserve(entry.chunks.size());

  for (int64_t row = 0; row < total_rows; row += batch_rows) {
    const int64_t batch_actual =
        std::min<int64_t>(batch_rows, total_rows - row);
    if (prenorm) {
      if (primary_src1->type == GGML_TYPE_F32) {
        const auto* base = static_cast<const uint8_t*>(primary_src1->data);
        const auto* src = reinterpret_cast<const float*>(
            base + row * primary_src1->nb[1]);
        const auto* gain =
            reinterpret_cast<const float*>(gain_tensor->data);
        double sum = 0.0;
        for (int64_t i = 0; i < rows; ++i) {
          sum += static_cast<double>(src[i]) * static_cast<double>(src[i]);
        }
        const float mean = static_cast<float>(sum / rows);
        const float scale = 1.0f / std::sqrt(mean + planned0.prenorm.eps);
        for (int64_t i = 0; i < rows; ++i) {
          normalized_f32[static_cast<size_t>(i)] =
              src[i] * scale * gain[i];
        }
      } else if (primary_src1->type == GGML_TYPE_BF16) {
        const auto* base = static_cast<const uint8_t*>(primary_src1->data);
        const auto* src = reinterpret_cast<const ggml_bf16_t*>(
            base + row * primary_src1->nb[1]);
        const auto* gain =
            reinterpret_cast<const float*>(gain_tensor->data);
        double sum = 0.0;
        for (int64_t i = 0; i < rows; ++i) {
          const float x = ggml_bf16_to_fp32(src[i]);
          sum += static_cast<double>(x) * static_cast<double>(x);
        }
        const float mean = static_cast<float>(sum / rows);
        const float scale = 1.0f / std::sqrt(mean + planned0.prenorm.eps);
        for (int64_t i = 0; i < rows; ++i) {
          normalized_f32[static_cast<size_t>(i)] =
              ggml_bf16_to_fp32(src[i]) * scale * gain[i];
        }
      } else {
        return false;
      }
    }

    tickets.clear();
    for (Chunk& chunk : entry.chunks) {
      for (size_t wave = 0; wave < waves_count; ++wave) {
        const auto& spans = wave_input_spans[wave];
        if (spans.empty() || chained[wave]) continue;
        for (const Span& input : spans) {
          if (input.offset + input.bytes > chunk.io.size()) return false;
          std::memset(chunk.io.data() + input.offset, 0, input.bytes);
        }
        const Span& first = spans[0];
        const size_t pack_bytes =
            std::min(first.bytes, wave_input_bytes[wave]);
        const size_t k_objects =
            wave_input_bytes[wave] / input_object_bytes;
        for (size_t obj = 0; obj < k_objects; ++obj) {
          const size_t k_start = obj * step_rows_per_object;
          if (k_start >= k_tiles_total) break;
          const size_t k_count =
              std::min(step_rows_per_object, k_tiles_total - k_start);
          const size_t rows_this = k_count * step_rows;
          if (rows_this * 2 > wave_rows * 2) return false;
          if (obj * input_object_bytes + rows_this * 2 > pack_bytes) {
            return false;
          }
          auto* object = chunk.io.data() + first.offset +
                         obj * input_object_bytes;
          const size_t k_offset = k_start * step_rows;
          for (int32_t rb = 0; rb < batch_rows; ++rb) {
            if (rb >= batch_actual) break;
            auto* dst = reinterpret_cast<ggml_bf16_t*>(
                object + static_cast<size_t>(rb) * wave_rows * 2);
            if (prenorm) {
              if (rb != 0) return false;
              ggml_fp32_to_bf16_row_ref(
                  normalized_f32.data() + k_offset, dst, rows_this);
            } else if (primary_src1->type == GGML_TYPE_F32) {
              const auto* base =
                  static_cast<const uint8_t*>(primary_src1->data);
              const auto* src = reinterpret_cast<const float*>(
                  base + (row + rb) * primary_src1->nb[1]);
              ggml_fp32_to_bf16_row_ref(src + k_offset, dst, rows_this);
            } else if (primary_src1->type == GGML_TYPE_BF16) {
              const auto* base =
                  static_cast<const uint8_t*>(primary_src1->data);
              const auto* src = reinterpret_cast<const ggml_bf16_t*>(
                  base + (row + rb) * primary_src1->nb[1]);
              std::memcpy(dst, src + k_offset,
                          static_cast<size_t>(rows_this) * 2);
            } else {
              return false;
            }
          }
        }
        for (size_t si = 1; si < spans.size(); ++si) {
          std::memcpy(chunk.io.data() + spans[si].offset,
                      chunk.io.data() + first.offset,
                      std::min(spans[si].bytes, wave_input_bytes[wave]));
        }
      }
      int32_t attention_position = 0;
      if (chunk.planned.attention.enabled) {
        const auto& ai = chunk.planned.attention;
        if (!resolve_attention_position(cgraph, ai, row,
                                        attention_position)) {
          return false;
        }
        if (ai.rope_node_index < 0 || ai.rope_node_index >= cgraph->n_nodes) {
          return false;
        }
        const ggml_tensor* rope = cgraph->nodes[ai.rope_node_index];
        if (rope == nullptr || rope->op != GGML_OP_ROPE ||
            ai.head_dim <= 0) {
          return false;
        }
        const int32_t rope_dims = static_cast<int32_t>(rope->op_params[1]);
        if (rope_dims != ai.head_dim) return false;
        float freq_base = 0.0f;
        float freq_scale = 1.0f;
        std::memcpy(&freq_base, rope->op_params + 5, sizeof(freq_base));
        std::memcpy(&freq_scale, rope->op_params + 6, sizeof(freq_scale));
        const float* factors = nullptr;
        if (rope->src[2] != nullptr && rope->src[2]->data != nullptr) {
          if (rope->src[2]->type != GGML_TYPE_F32 ||
              rope->src[2]->ne[0] < ai.head_dim / 2) {
            return false;
          }
          factors = static_cast<const float*>(rope->src[2]->data);
        }
        if (ai.head_dim <= 0 || ai.head_dim > 512) return false;
        uint16_t rope_table[512];
        spiral::next::fill_rope_table_bf16(
            static_cast<float>(attention_position), freq_base, ai.head_dim,
            factors, rope_table, freq_scale);
        const size_t slot_stride_bytes =
            static_cast<size_t>(spiral::next::cmd::kOutW) * 4;
        const size_t valid_words =
            ai.rope_words_per_slot > 0
                ? static_cast<size_t>(ai.rope_words_per_slot)
                : static_cast<size_t>(spiral::next::cmd::kOutW) / 2;
        const size_t rope_words = static_cast<size_t>(ai.head_dim) / 2;
        for (size_t w = 0; w < rope_words; ++w) {
          const size_t slot = w / valid_words;
          const size_t in_slot = w % valid_words;
          const size_t off =
              ai.rope_offset_bytes + slot * slot_stride_bytes + in_slot * 4;
          if (off + 4 > chunk.io.size()) return false;
          std::memcpy(chunk.io.data() + off, rope_table + 2 * w, 4);
        }
        const size_t gain_bytes =
            static_cast<size_t>(ai.head_dim) * 2 * 2;
        if (ai.gains_offset_bytes + gain_bytes > chunk.io.size()) {
          return false;
        }
        uint8_t* gains = chunk.io.data() + ai.gains_offset_bytes;
        const ggml_tensor* q_mul =
            ai.q_norm_mul_node >= 0 && ai.q_norm_mul_node < cgraph->n_nodes
                ? cgraph->nodes[ai.q_norm_mul_node]
                : nullptr;
        const ggml_tensor* k_mul =
            ai.k_norm_mul_node >= 0 && ai.k_norm_mul_node < cgraph->n_nodes
                ? cgraph->nodes[ai.k_norm_mul_node]
                : nullptr;
        if (q_mul == nullptr ||
            !write_gain_bf16(q_mul->src[1], gains, ai.head_dim)) {
          return false;
        }
        uint8_t* k_dst = gains + static_cast<size_t>(ai.head_dim) * 2;
        if (k_mul != nullptr) {
          if (!write_gain_bf16(k_mul->src[1], k_dst, ai.head_dim)) {
            return false;
          }
        } else {
          fill_ones_bf16(k_dst, ai.head_dim);
        }
      }
      HostBuffers buffers;
      buffers.configs = chunk.planned.config_words.data();
      buffers.configs_bytes =
          chunk.planned.config_words.size() * sizeof(uint32_t);
      buffers.io = chunk.io.data();
      buffers.io_bytes = chunk.io.size();
      buffers.position = attention_position;
      tickets.push_back(cache.runner->submit(chunk.planned.train,
                                             *chunk.weights, buffers));
    }

    for (size_t index = 0; index < entry.chunks.size(); ++index) {
      Chunk& chunk = entry.chunks[index];
      cache.runner->wait(tickets[index]);
      if (std::getenv("SPIRAL_NEXT_PROFILE") != nullptr) {
        const TrainTimings& timings = tickets[index].timings();
        profile_tickets.build += timings.build_us;
        profile_tickets.upload += timings.upload_us;
        profile_tickets.start += timings.start_us;
        profile_tickets.wait += timings.wait_us;
        profile_tickets.sync += timings.sync_us;
      }
      for (const PlannedOutput& out : chunk.planned.outputs) {
        size_t pos = output_nodes.size();
        if (output_nodes.size() == 1) {
          if (output_ids[0] != out.node_index) return false;
          pos = 0;
        } else {
          for (size_t p = 0; p < output_nodes.size(); ++p) {
            if (output_ids[p] == out.node_index) {
              pos = p;
              break;
            }
          }
        }
        if (pos == output_nodes.size()) return false;
        const int64_t cols = output_nodes[pos]->ne[0];
        if (out.column_offset < 0 || out.band < 0 || out.compute < 0 ||
            out.group < 0 || out.band >= bands || out.compute >= computes ||
            out.col_tile >= max_col_tiles ||
            out.column_offset + static_cast<int64_t>(kBandCols) > cols) {
          return false;
        }
        for (int64_t rb = 0; rb < batch_actual; ++rb) {
          const size_t tile_offset =
              out.io_offset + static_cast<size_t>(rb) * row_out_bytes;
          if (tile_offset + kTileOutBytes > chunk.io.size()) return false;
          const auto* tile = reinterpret_cast<const uint16_t*>(
              chunk.io.data() + tile_offset);
          uint16_t* dst_row = nullptr;
          if (results[pos] != nullptr) {
            dst_row = results[pos] +
                      static_cast<size_t>(rb) * static_cast<size_t>(cols);
          } else {
            auto& bits = deferred[static_cast<size_t>(output_ids[pos])];
            const int64_t dst_row_index = row + rb;
            dst_row = bits.data() +
                      static_cast<size_t>(dst_row_index * cols);
          }
          unpack_band_tile(tile, kBandCols, dst_row,
                           static_cast<size_t>(cols),
                           static_cast<size_t>(out.column_offset));
        }
      }
    }

    for (size_t p = 0; p < output_nodes.size(); ++p) {
      const ggml_tensor* node = output_nodes[p];
      const int64_t cols = node->ne[0];
      if (output_ids[p] != entry.node_index) continue;
      auto* dst_base = static_cast<uint8_t*>(node->data);
      for (int64_t rb = 0; rb < batch_actual; ++rb) {
        const int64_t dst_row = row + rb;
        auto* dst = reinterpret_cast<float*>(
            dst_base + dst_row * node->nb[1]);
        ggml_bf16_to_fp32_row(
            reinterpret_cast<const ggml_bf16_t*>(
                results[p] +
                static_cast<size_t>(rb) * static_cast<size_t>(cols)),
            dst, cols);
      }
    }
  }
  return true;
}

}  // namespace

ComputeStatus compute(Cache& cache, ggml_cgraph* cgraph, ggml_backend* cpu) {
  if (cgraph == nullptr) return ComputeStatus::none;
  Plan* plan = nullptr;
  for (int32_t i = 0; i < cgraph->n_nodes; ++i) {
    uint32_t plan_id = 0;
    uint32_t entry = 0;
    if (!decode_link(cgraph->nodes[i]->extra, plan_id, entry)) continue;
    auto found = cache.plans.find(plan_id);
    if (found != cache.plans.end()) {
      plan = &found->second;
      break;
    }
  }
  if (plan == nullptr) {
    auto found = cache.key_to_id.find(graph_key(cgraph));
    if (found != cache.key_to_id.end()) {
      auto p = cache.plans.find(found->second);
      if (p != cache.plans.end()) plan = &p->second;
    }
  }
  if (plan == nullptr) return ComputeStatus::none;

  const bool profile = std::getenv("SPIRAL_NEXT_PROFILE") != nullptr;
  const bool profile_cpu_ops =
      profile && std::getenv("SPIRAL_NEXT_PROFILE_CPU_OPS") != nullptr;
  static int profile_call = 0;
  const int call_id = ++profile_call;
  const double call_start = profile ? profile_us() : 0.0;
  double planned_us = 0.0;
  double cpu_us = 0.0;
  int32_t planned_entries = 0;
  int32_t cpu_nodes = 0;
  int32_t cpu_run_start = -1;
  std::vector<std::vector<uint16_t>> deferred(
      static_cast<size_t>(cgraph->n_nodes));
  auto commit_deferred = [&](int32_t node_index) -> bool {
    if (node_index < 0 || node_index >= cgraph->n_nodes) return false;
    auto& bits = deferred[static_cast<size_t>(node_index)];
    if (bits.empty()) return true;
    const ggml_tensor* node = cgraph->nodes[node_index];
    if (node == nullptr || node->data == nullptr ||
        node->src[0] == nullptr) {
      return false;
    }
    const int64_t cols = node->ne[0];
    const int64_t rows = node->ne[1];
    if (rows <= 0 || cols <= 0 ||
        bits.size() != static_cast<size_t>(rows * cols)) {
      return false;
    }
    auto* base = static_cast<uint8_t*>(node->data);
    for (int64_t r = 0; r < rows; ++r) {
      auto* dst = reinterpret_cast<float*>(base + r * node->nb[1]);
      ggml_bf16_to_fp32_row(
          reinterpret_cast<const ggml_bf16_t*>(
              bits.data() + static_cast<size_t>(r * cols)),
          dst, cols);
    }
    bits.clear();
    return true;
  };
  auto flush_cpu = [&](int32_t end) -> bool {
    if (cpu_run_start < 0) return true;
    const int32_t start = cpu_run_start;
    cpu_run_start = -1;
    if (profile_cpu_ops) {
      bool ok = true;
      for (int32_t j = start; j < end; ++j) {
        const double t0 = profile_us();
        ok = run_cpu_range(cpu, cgraph, j, 1);
        const double us = profile_us() - t0;
        cpu_us += us;
        ++cpu_nodes;
        const ggml_tensor* n = cgraph->nodes[j];
        std::fprintf(
            stderr,
            "SPIRAL_PROFILE CPU_NODE call=%d node=%d op=%s name=%s us=%.1f\n",
            call_id, j, ggml_op_name(n->op), n->name, us);
        if (!ok) break;
      }
      return ok;
    }
    const double t0 = profile ? profile_us() : 0.0;
    const bool ok = run_cpu_range(cpu, cgraph, start, end - start);
    const double us = profile ? profile_us() - t0 : 0.0;
    if (profile) {
      cpu_us += us;
      cpu_nodes += end - start;
      std::fprintf(stderr,
                   "SPIRAL_PROFILE CPU call=%d start=%d count=%d us=%.1f\n",
                   call_id, start, end - start, us);
    }
    return ok;
  };
  int32_t i = 0;
  for (; i < cgraph->n_nodes; ++i) {
    ggml_tensor* node = cgraph->nodes[i];
    uint32_t plan_id = 0;
    uint32_t entry_index = 0;
    bool planned = decode_link(node->extra, plan_id, entry_index) &&
                   plan_id == plan->id &&
                   entry_index < plan->entries.size() &&
                   entry_contains(plan->entries[entry_index], i);
    int32_t entry_at = -1;
    if (planned) {
      entry_at = static_cast<int32_t>(entry_index);
    } else if (i < static_cast<int32_t>(plan->entry_at.size())) {
      const int32_t candidate = plan->entry_at[i];
      if (candidate >= 0 &&
          entry_contains(plan->entries[candidate], i)) {
        entry_at = candidate;
      }
    }
    if (entry_at >= 0) {
      if (!flush_cpu(i)) return ComputeStatus::failed;
      if (plan->entries[entry_at].node_index != i) {
        // Packed with an earlier node in the same entry; commit its output
        // at the original graph position so intervening host work cannot
        // clobber the tensor buffer.
        if (!commit_deferred(i)) return ComputeStatus::failed;
        continue;
      }
      const bool verbose_profile =
          std::getenv("SPIRAL_NEXT_PROFILE_VERBOSE") != nullptr;
      if (verbose_profile) {
        const Entry& entry = plan->entries[entry_at];
        const Chunk* first_chunk =
            entry.chunks.empty() ? nullptr : &entry.chunks[0];
        std::fprintf(
            stderr,
            "SPIRAL_PROFILE START call=%d node=%d name=%s chunks=%zu waves=%zu",
            call_id, i, node->name ? node->name : "", entry.chunks.size(),
            first_chunk ? first_chunk->planned.train.waves.size() : 0);
        if (first_chunk && !first_chunk->planned.config_words.empty()) {
          const uint32_t* cw = first_chunk->planned.config_words.data();
          std::fprintf(
              stderr,
              " cfg0=%u cfg1=%u cfg2=%u cfg3=%u cfg4=%u cfg5=%u cfg6=%u cfg7=%u cfg8=%u cfg10=%u cfg11=%u cfg12=%u sched=%u,%u,%u,%u,%u,%u,%u,%u",
              cw[0], cw[1], cw[2], cw[3], cw[4], cw[5], cw[6], cw[7], cw[8],
              cw[10], cw[11], cw[12], cw[16], cw[17], cw[18], cw[19],
              cw[20], cw[21], cw[22], cw[23]);
        }
        std::fprintf(stderr, "\n");
      }
      const double entry_start = profile ? profile_us() : 0.0;
      if (profile) profile_tickets = ProfileTicketAccum{};
      const bool entry_ok =
          execute_entry(cache, plan->entries[entry_at], cgraph, deferred);
      const double entry_us = profile ? profile_us() - entry_start : 0.0;
      if (profile) {
        planned_us += entry_us;
        ++planned_entries;
        const Entry& entry = plan->entries[entry_at];
        const Chunk* first_chunk = entry.chunks.empty() ? nullptr : &entry.chunks[0];
        const size_t waves = first_chunk == nullptr
                                 ? 0
                                 : first_chunk->planned.train.waves.size();
        size_t io_bytes = 0;
        for (const Chunk& chunk : entry.chunks) io_bytes += chunk.io.size();
        std::fprintf(
            stderr,
            "SPIRAL_PROFILE ENTRY call=%d node=%d name=%s nodes=%zu chunks=%zu waves=%zu io=%zu us=%.1f build=%.1f upload=%.1f start=%.1f wait=%.1f sync=%.1f\n",
            call_id, i, node->name ? node->name : "",
            entry.node_indices.size(), entry.chunks.size(), waves, io_bytes,
            entry_us, profile_tickets.build, profile_tickets.upload,
            profile_tickets.start, profile_tickets.wait,
            profile_tickets.sync);
      }
      if (!entry_ok) return ComputeStatus::failed;
      continue;
    }
    if (cpu_run_start < 0) cpu_run_start = i;
  }
  if (!flush_cpu(cgraph->n_nodes)) return ComputeStatus::failed;
  if (profile) {
    std::fprintf(
        stderr,
        "SPIRAL_PROFILE CALL call=%d nodes=%d entries=%d planned_us=%.1f cpu_nodes=%d cpu_us=%.1f total_us=%.1f\n",
        call_id, cgraph->n_nodes, planned_entries, planned_us, cpu_nodes,
        cpu_us, profile_us() - call_start);
  }
  return ComputeStatus::done;
}

}  // namespace spiral::next::backend
