#include "spiral_next_backend.h"

#include "ggml-impl.h"
#include "ggml-backend.h"
#include "layout.h"
#include "runner.h"
#include "spiral_planner.h"
#include "train_template.h"

#include <algorithm>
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
  uint32_t next_id = 1;
};

namespace {

uint64_t graph_key(const ggml_cgraph* cgraph) {
  uint64_t key = 0xcbf29ce484222325ull;
  auto mix = [&key](uint64_t value) {
    key ^= value;
    key *= 0x100000001b3ull;
  };
  for (int32_t i = 0; i < cgraph->n_nodes; ++i) {
    const ggml_tensor* node = cgraph->nodes[i];
    mix(static_cast<uint64_t>(node->op));
    for (int j = 0; j < 4; ++j) mix(static_cast<uint64_t>(node->ne[j]));
    for (const char* p = node->name; p != nullptr && *p != '\0'; ++p) {
      mix(static_cast<unsigned char>(*p));
    }
    if (node->op == GGML_OP_MUL_MAT && node->src[0] != nullptr) {
      mix(reinterpret_cast<uintptr_t>(node->src[0]));
      mix(reinterpret_cast<uintptr_t>(node->src[0]->data));
      mix(weight_epoch(node->src[0]));
    }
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
  int64_t min_col_tiles =
      (spiral::next::cmd::kColTiles == 1) ? 1 : 2;
  if (spiral::next::cmd::kObjectTiles > min_col_tiles) {
    min_col_tiles = spiral::next::cmd::kObjectTiles;
  }
  if (spiral::next::cmd::kBroadcastAll) {
    return cols % (group_unit * min_col_tiles *
                   spiral::next::cmd::kGroups) == 0;
  }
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
        const int32_t node = plan.entries[e].node_index;
        if (node >= 0 && node < cgraph->n_nodes) {
          cgraph->nodes[node]->extra =
              pack_link(plan.id, static_cast<uint32_t>(e));
        }
      }
      if (debug) {
        std::fprintf(stderr, "spiral next: cache hit %zu trains\n",
                     plan.entries.size());
      }
      return true;
    }
  }

  try {
    Planner planner;
    PlannedGraph planned = planner.plan(*cgraph);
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
      std::fprintf(stderr, "spiral next debug: planned trains=%zu\n",
                   planned.trains.size());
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
    for (auto& pt : planned.trains) {
      if (pt.node_index < 0 || pt.node_index >= cgraph->n_nodes) continue;
      if (name_filter != nullptr &&
          std::strstr(cgraph->nodes[pt.node_index]->name, name_filter) ==
              nullptr) {
        continue;
      }
      if (plan.entries.empty() ||
          plan.entries.back().node_index != pt.node_index) {
        if (first_only) break;
        Entry entry;
        entry.node_index = pt.node_index;
        plan.entry_at[pt.node_index] =
            static_cast<int32_t>(plan.entries.size());
        plan.entries.push_back(std::move(entry));
      }
      Entry& entry = plan.entries.back();
      Chunk chunk;
      chunk.planned = std::move(pt);
      chunk.io.assign(chunk.planned.io_bytes, 0);
      chunk.weights = std::make_shared<TrainWeights>(
          cache.runner->prepare(chunk.planned.train,
                                chunk.planned.weights.data(),
                                chunk.planned.weights.size()));
      entry.chunks.push_back(std::move(chunk));
    }

    if (plan.entries.empty()) return false;
    for (size_t e = 0; e < plan.entries.size(); ++e) {
      const int32_t node = plan.entries[e].node_index;
      cgraph->nodes[node]->extra = pack_link(plan.id, static_cast<uint32_t>(e));
    }
    if (debug) {
      std::fprintf(stderr, "spiral next: cached %zu trains for %d nodes\n",
                   plan.entries.size(), cgraph->n_nodes);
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

bool execute_entry(Cache& cache, Entry& entry, const ggml_tensor* node) {
  const ggml_tensor* weight = node->src[0];
  const ggml_tensor* src1 = node->src[1];
  if (weight == nullptr || src1 == nullptr || node->data == nullptr ||
      cache.runner == nullptr || entry.chunks.empty()) {
    return false;
  }
  if (node->type != GGML_TYPE_F32) return false;
  const int64_t rows = weight->ne[0];
  const int64_t cols = weight->ne[1];
  const int64_t total_rows = src1->ne[1];
  if (rows <= 0 || cols <= 0 || total_rows <= 0) return false;

  constexpr size_t kVecs = 4;
  constexpr size_t kBandCols = 16;
  constexpr size_t kWideOutBytes = spiral::next::cmd::kOutW * 4;
  constexpr size_t kTileOutBytes = 128;
  const int32_t bands = spiral::next::cmd::kRingSlots;
  const int32_t computes = spiral::next::cmd::kComputes;
  const int32_t max_col_tiles = spiral::next::cmd::kColTiles;

  const auto& first_waves = entry.chunks[0].planned.train.waves;
  if (first_waves.empty()) return false;
  std::vector<Span> wave_inputs(first_waves.size());
  size_t wave_input_bytes = 0;
  for (size_t wave = 0; wave < first_waves.size(); ++wave) {
    for (const Group& group : first_waves[wave].groups) {
      if (group.input.bytes != 0) {
        wave_inputs[wave] = group.input;
        if (wave_input_bytes == 0) wave_input_bytes = group.input.bytes;
        break;
      }
    }
  }
  if (wave_input_bytes == 0 || wave_input_bytes % (kVecs * 2) != 0) {
    return false;
  }
  const size_t step_rows = wave_input_bytes / (kVecs * 2);
  if (first_waves.size() * step_rows > static_cast<size_t>(rows)) return false;

  std::vector<uint16_t> activation(static_cast<size_t>(kVecs * rows), 0);
  std::vector<uint8_t> packed_steps(first_waves.size() * wave_input_bytes, 0);
  std::vector<uint16_t> result(static_cast<size_t>(kVecs * cols), 0);
  std::vector<TrainTicket> tickets;
  tickets.reserve(entry.chunks.size());

  for (int64_t row_base = 0; row_base < total_rows; row_base += kVecs) {
    const int64_t input_rows =
        std::min<int64_t>(static_cast<int64_t>(kVecs), total_rows - row_base);
    std::fill(activation.begin(), activation.end(), 0);
    if (src1->type == GGML_TYPE_F32) {
      const auto* base = static_cast<const uint8_t*>(src1->data);
      for (int64_t r = 0; r < input_rows; ++r) {
        const auto* row = reinterpret_cast<const float*>(
            base + (row_base + r) * src1->nb[1]);
        ggml_fp32_to_bf16_row_ref(
            row,
            reinterpret_cast<ggml_bf16_t*>(activation.data() + r * rows),
            rows);
      }
    } else if (src1->type == GGML_TYPE_BF16) {
      const auto* base = static_cast<const uint8_t*>(src1->data);
      for (int64_t r = 0; r < input_rows; ++r) {
        std::memcpy(activation.data() + r * rows,
                    base + (row_base + r) * src1->nb[1],
                    static_cast<size_t>(rows) * 2);
      }
    } else {
      return false;
    }

    for (size_t wave = 0; wave < first_waves.size(); ++wave) {
      if (wave_inputs[wave].bytes != 0 &&
          wave_inputs[wave].bytes != wave_input_bytes) {
        return false;
      }
      pack_inputs(activation.data(), kVecs, static_cast<size_t>(rows),
                  wave * step_rows, step_rows,
                  reinterpret_cast<uint16_t*>(
                      packed_steps.data() + wave * wave_input_bytes));
    }

    tickets.clear();
    for (Chunk& chunk : entry.chunks) {
      if (chunk.planned.train.waves.size() != first_waves.size()) {
        return false;
      }
      for (size_t wave = 0; wave < first_waves.size(); ++wave) {
        const Span input = wave_inputs[wave];
        if (input.bytes == 0) continue;
        if (input.offset + input.bytes > chunk.io.size()) return false;
        std::memcpy(chunk.io.data() + input.offset,
                    packed_steps.data() + wave * wave_input_bytes,
                    input.bytes);
      }
      HostBuffers buffers;
      buffers.configs = chunk.planned.config_words.data();
      buffers.configs_bytes =
          chunk.planned.config_words.size() * sizeof(uint32_t);
      buffers.io = chunk.io.data();
      buffers.io_bytes = chunk.io.size();
      tickets.push_back(cache.runner->submit(chunk.planned.train,
                                             *chunk.weights, buffers));
    }

    std::fill(result.begin(), result.end(), 0);
    for (size_t index = 0; index < entry.chunks.size(); ++index) {
      Chunk& chunk = entry.chunks[index];
      cache.runner->wait(tickets[index]);

      const auto& waves = chunk.planned.train.waves;
      const Wave& final_wave = waves.back();
      int64_t group_column = chunk.planned.column_offset;
      for (size_t g = 0; g < final_wave.groups.size(); ++g) {
        const Span output = final_wave.groups[g].output;
        if (output.bytes == 0) continue;
        if (g >= chunk.planned.active_col_tiles.size()) return false;
        const int32_t col_tiles = chunk.planned.active_col_tiles[g];
        if (col_tiles < 1 || col_tiles > max_col_tiles) return false;
        for (int32_t band = 0; band < bands; ++band) {
          for (int32_t compute = 0; compute < computes; ++compute) {
            const size_t wide_offset =
                output.offset +
                static_cast<size_t>(band * computes + compute) * kWideOutBytes;
            for (int32_t col_tile = 0; col_tile < col_tiles; ++col_tile) {
              const int64_t column =
                  group_column +
                  static_cast<int64_t>(
                      (band * computes + compute) * col_tiles + col_tile) *
                      kBandCols;
              if (column + static_cast<int64_t>(kBandCols) >
                  static_cast<int64_t>(cols)) {
                return false;
              }
              const size_t tile_offset =
                  wide_offset + static_cast<size_t>(col_tile) * kTileOutBytes;
              if (tile_offset + kTileOutBytes > chunk.io.size()) return false;
              const auto* tile = reinterpret_cast<const uint16_t*>(
                  chunk.io.data() + tile_offset);
              unpack_band_tile(tile, kVecs, kBandCols, result.data(),
                               static_cast<size_t>(cols),
                               static_cast<size_t>(column));
            }
          }
        }
        group_column +=
            static_cast<int64_t>(bands * computes * col_tiles) * kBandCols;
      }
    }

    auto* dst_base = static_cast<uint8_t*>(node->data);
    for (int64_t r = 0; r < input_rows; ++r) {
      auto* dst =
          reinterpret_cast<float*>(dst_base + (row_base + r) * node->nb[1]);
      ggml_bf16_to_fp32_row(
          reinterpret_cast<const ggml_bf16_t*>(result.data() + r * cols), dst,
          cols);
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

  int32_t cpu_run_start = -1;
  auto flush_cpu = [&](int32_t end) -> bool {
    if (cpu_run_start < 0) return true;
    const int32_t start = cpu_run_start;
    cpu_run_start = -1;
    return run_cpu_range(cpu, cgraph, start, end - start);
  };
  int32_t i = 0;
  for (; i < cgraph->n_nodes; ++i) {
    ggml_tensor* node = cgraph->nodes[i];
    uint32_t plan_id = 0;
    uint32_t entry_index = 0;
    bool planned = decode_link(node->extra, plan_id, entry_index) &&
                   plan_id == plan->id &&
                   entry_index < plan->entries.size() &&
                   plan->entries[entry_index].node_index == i;
    int32_t entry_at = -1;
    if (planned) {
      entry_at = static_cast<int32_t>(entry_index);
    } else if (i < static_cast<int32_t>(plan->entry_at.size())) {
      entry_at = plan->entry_at[i];
    }
    if (entry_at >= 0) {
      if (!flush_cpu(i)) return ComputeStatus::failed;
      if (!execute_entry(cache, plan->entries[entry_at], node)) {
        return ComputeStatus::failed;
      }
      continue;
    }
    if (cpu_run_start < 0) cpu_run_start = i;
  }
  if (!flush_cpu(cgraph->n_nodes)) return ComputeStatus::failed;
  return ComputeStatus::done;
}

}  // namespace spiral::next::backend
