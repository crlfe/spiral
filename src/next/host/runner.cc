// Initial next-design train runner implementation.
//
// The command template comes from src/next/build.py for the fixed 8x4 Q4_0 or
// Q6_K design. The runner owns the XRT device/kernel and the three train
// buffers: configs, weights, and one combined broadcast/output buffer.

#include "runner.h"

#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <functional>
#include <mutex>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "next/q4_0_nmajor.h"
#include "next/host/attention_config.h"
#include "next/host/cache_layout.h"
#include "quants/q6_k/repack.h"
#include "train_template.h"

namespace spiral::next {
namespace {

using Clock = std::chrono::steady_clock;
constexpr uint32_t kRunOpcode = 3;
constexpr int kTimeoutMs = 60000;

double elapsed_us(Clock::time_point start) {
  return std::chrono::duration<double, std::micro>(Clock::now() - start)
      .count();
}

void patch_word(std::vector<uint32_t>& words, size_t at, uint64_t value) {
  if (at + 1 >= words.size()) throw std::runtime_error("patch out of range");
  words[at] = static_cast<uint32_t>(value & 0xFFFFFFFFu);
  words[at + 1] = static_cast<uint32_t>((value >> 32) & 0xFFFFFFFFu);
}

void check_bytes_for_bd(const Span& span, const char* what) {
  if (span.offset % 4 != 0 || span.bytes % 4 != 0) {
    throw std::runtime_error(std::string(what) + " is not word aligned");
  }
  if (span.bytes / 4 > 0xFFFFFFFFull) {
    throw std::runtime_error(std::string(what) + " exceeds a BD length");
  }
}

std::vector<Span> merge_ranges(std::vector<Span> spans) {
  spans.erase(std::remove_if(spans.begin(), spans.end(),
                             [](const Span& span) { return span.bytes == 0; }),
              spans.end());
  std::sort(spans.begin(), spans.end(),
            [](const Span& a, const Span& b) { return a.offset < b.offset; });
  std::vector<Span> merged;
  for (const Span& span : spans) {
    if (!merged.empty() &&
        span.offset <= merged.back().offset + merged.back().bytes) {
      const size_t end = std::max(merged.back().offset + merged.back().bytes,
                                  span.offset + span.bytes);
      merged.back().bytes = end - merged.back().offset;
    } else {
      merged.push_back(span);
    }
  }
  return merged;
}

const Group& group_at(const Wave& wave, int g) {
  if (g < 0 || static_cast<size_t>(g) >= wave.groups.size()) {
    throw std::runtime_error("group index outside wave");
  }
  return wave.groups[g];
}

uint32_t config_word(const HostBuffers& buffers, const Group& group,
                     int word) {
  if (buffers.configs == nullptr) {
    throw std::runtime_error("attention wave needs config source data");
  }
  if ((group.config.offset & 3u) != 0 ||
      static_cast<size_t>(word + 1) * 4 > group.config.bytes ||
      group.config.offset + static_cast<size_t>(word + 1) * 4 >
          buffers.configs_bytes) {
    throw std::runtime_error("config span is too small for attention fields");
  }
  const auto* words = reinterpret_cast<const uint32_t*>(
      static_cast<const uint8_t*>(buffers.configs) + group.config.offset);
  return words[word];
}

int32_t config_i32(const HostBuffers& buffers, const Group& group,
                   int word) {
  return static_cast<int32_t>(config_word(buffers, group, word));
}

struct AttnGroupInfo {
  CacheLayerGeometry geom;
  int32_t cache_base = 0;
  uint32_t flags = 0;
  int32_t rows_per_object = 1;
};

AttnGroupInfo read_attn_info(const HostBuffers& buffers, const Group& group) {
  using namespace spiral::next;
  AttnGroupInfo info;
  info.geom.head_dim = config_i32(buffers, group, kSrcAttnHeadDim);
  info.geom.window = config_i32(buffers, group, kSrcAttnWindow);
  info.geom.max_keys = config_i32(buffers, group, kSrcAttnMaxKeys);
  info.cache_base = config_i32(buffers, group, kSrcAttnCacheBase);
  info.flags = config_word(buffers, group, kSrcAttnFlags);
  info.rows_per_object = config_i32(buffers, group, kSrcAttnRowsPerObj);
  if (info.rows_per_object <= 0) info.rows_per_object = 1;
  return info;
}

struct CacheTransfer {
  size_t offset_words = 0;
  size_t length_words = 0;
};

CacheTransfer cache_attention_fill(const HostBuffers& buffers,
                                   const Group& group, int partition,
                                   int slot_words, bool pad) {
  using namespace spiral::next;
  const AttnGroupInfo info = read_attn_info(buffers, group);
  const int valid = cache_valid_keys(buffers.position, info.geom);
  const int keys = cache_partition_keys(valid, partition, 4);
  const int objects =
      (keys + info.rows_per_object - 1) / info.rows_per_object;
  const int object_words = info.geom.head_dim * info.rows_per_object;
  if (object_words != slot_words) {
    throw std::runtime_error(
        "attention cache object does not match broadcast ring slot");
  }
  CacheTransfer out;
  const bool need_pad = (objects % 2) == 0;
  if (pad) {
    if (!need_pad) return out;
    out.offset_words =
        cache_partition_base_words(info.cache_base, partition, info.geom, 4);
    out.length_words = static_cast<size_t>(object_words);
    return out;
  }
  out.offset_words =
      cache_partition_base_words(info.cache_base, partition, info.geom, 4);
  out.length_words = static_cast<size_t>(objects) * object_words;
  return out;
}

CacheTransfer cache_preprocess_append(const HostBuffers& buffers,
                                      const Group& group) {
  using namespace spiral::next;
  const AttnGroupInfo info = read_attn_info(buffers, group);
  CacheTransfer out;
  if ((info.flags & kAttnFlagHasKvWrite) == 0) return out;
  const int slot = cache_slot(buffers.position, info.geom);
  out.offset_words =
      cache_row_offset_words(info.cache_base, slot, info.geom, 4);
  out.length_words =
      static_cast<size_t>(cache_row_words(info.geom.head_dim));
  return out;
}

}  // namespace

struct TrainWeights::Impl {
  std::shared_ptr<xrt::bo> bo;
  size_t bytes = 0;
  // Kept for opt-in per-wave replay profiling.
  std::vector<WeightSource> sources;
};

struct TrainTicket::Impl {
  std::unique_ptr<xrt::run> run;
  std::shared_ptr<xrt::bo> io_bo;
  std::shared_ptr<xrt::bo> config_bo;
  std::shared_ptr<xrt::bo> insts_bo;
  std::function<void()> release;
  void* io_data = nullptr;
  std::vector<Span> outputs;
  std::vector<Span> output_ranges;
  TrainTimings timings;
  Clock::time_point start;
  bool done = false;
};

struct Runner::Impl {
  struct BufferSlot {
    std::shared_ptr<xrt::bo> io;
    std::shared_ptr<xrt::bo> config;
    std::shared_ptr<xrt::bo> insts;
    size_t io_bytes = 0;
    size_t config_bytes = 0;
    size_t insts_bytes = 0;
    bool in_use = false;
  };

  xrt::device device;
  xrt::xclbin xclbin;
  std::unique_ptr<xrt::hw_context> context;
  std::unique_ptr<xrt::kernel> kernel;
  std::shared_ptr<xrt::bo> cache;
  std::shared_ptr<xrt::bo> program;
  int loaded_format = -1;
  std::mutex pool_mutex;
  std::vector<std::unique_ptr<BufferSlot>> slots;

  explicit Impl(const std::string& artifact)
      : device(0), xclbin(artifact) {
    device.register_xclbin(xclbin);
    context = std::make_unique<xrt::hw_context>(device, xclbin.get_uuid());
    kernel = std::make_unique<xrt::kernel>(*context, "MLIR_AIE");
    cache = std::make_shared<xrt::bo>(
        device, static_cast<size_t>(cmd::kCacheWords) * 4,
        xrt::bo::flags::host_only, kernel->group_id(6));
    {
      const size_t cache_bytes =
          static_cast<size_t>(cmd::kCacheWords) * 4;
      std::memset(cache->map<void*>(), 0, cache_bytes);
      cache->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    if constexpr (cmd::kOverlayEnabled) {
      program = std::make_shared<xrt::bo>(
          device, static_cast<size_t>(cmd::kOverlayProgramWords) * 4,
          xrt::bo::flags::host_only, kernel->group_id(7));
      auto* words = program->map<uint32_t*>();
      static_assert(sizeof(cmd::kOverlayStreams) ==
                        static_cast<size_t>(cmd::kOverlayProgramWords) * 4,
                    "overlay stream header size mismatch");
      std::memcpy(words, cmd::kOverlayStreams, sizeof(cmd::kOverlayStreams));
      program->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
  }

  static void ensure_bo(std::shared_ptr<xrt::bo>& bo, size_t& capacity,
                        size_t bytes, xrt::bo::flags flags, int group_id,
                        xrt::device& device) {
    if (!bo || capacity < bytes) {
      bo = std::make_shared<xrt::bo>(device, bytes, flags, group_id);
      capacity = bytes;
    }
  }

  size_t acquire_slot(size_t io_bytes, size_t config_bytes,
                      size_t insts_bytes) {
    std::lock_guard<std::mutex> lock(pool_mutex);
    size_t index = slots.size();
    for (size_t i = 0; i < slots.size(); ++i) {
      if (!slots[i]->in_use) {
        index = i;
        break;
      }
    }
    if (index == slots.size()) {
      slots.push_back(std::make_unique<BufferSlot>());
    }
    BufferSlot& slot = *slots[index];
    ensure_bo(slot.io, slot.io_bytes, io_bytes, xrt::bo::flags::host_only,
              kernel->group_id(3), device);
    ensure_bo(slot.config, slot.config_bytes, config_bytes,
              xrt::bo::flags::host_only, kernel->group_id(5), device);
    ensure_bo(slot.insts, slot.insts_bytes, insts_bytes,
              xrt::bo::flags::cacheable, kernel->group_id(1), device);
    slot.in_use = true;
    return index;
  }

  void release_slot(size_t index) {
    std::lock_guard<std::mutex> lock(pool_mutex);
    if (index < slots.size()) slots[index]->in_use = false;
  }

  BufferSlot& slot(size_t index) { return *slots[index]; }

  struct BuiltCommand {
    std::vector<uint32_t> words;
    std::vector<size_t> overlay_config_words;
    int loaded_format = -1;
  };

  BuiltCommand build_command(const Train& train, const HostBuffers& buffers,
                             int loaded_format) const {
    using namespace spiral::next::cmd;
    if (train.waves.empty()) throw std::runtime_error("train has no waves");
    if (train.weights.size() != kGroups) {
      throw std::runtime_error("train does not have one weight span per group");
    }

    BuiltCommand built;
    std::vector<uint32_t>& words = built.words;
    words.assign(kHeader, kHeader + sizeof(kHeader) / 4);
    words.insert(words.end(), kPrelude, kPrelude + sizeof(kPrelude) / 4);
    for (const Patch& patch : kPreludePatches) {
      if (patch.kind != kSplit) continue;
      const Span& span = train.weights[patch.group];
      check_bytes_for_bd(span, "split span");
      patch_word(words, 4 + patch.length_word, span.bytes / 4);
      patch_word(words, 4 + patch.offset_word, span.offset);
    }

    uint32_t op_count = kPreludeOps;
    int next_format = loaded_format;
    for (const Wave& wave : train.waves) {
      if constexpr (kOverlayEnabled) {
        if (wave.kind == WaveKind::matmul) {
          int32_t format = wave.format;
          if (format == 0) {
            if (wave.groups.empty()) {
              throw std::runtime_error("matmul wave has no groups");
            }
            format = config_i32(buffers, wave.groups[0], 0);
          }
          if (format != 2 && format != 14) {
            throw std::runtime_error(
                "overlay template does not support weight format");
          }
          if (format != next_format) {
            const uint32_t* image =
                format == 2 ? kOverlayQ4 : kOverlayQ6;
            const size_t image_words =
                format == 2
                    ? sizeof(kOverlayQ4) / sizeof(kOverlayQ4[0])
                    : sizeof(kOverlayQ6) / sizeof(kOverlayQ6[0]);
            const size_t overlay_offset = words.size();
            words.insert(words.end(), image, image + image_words);
            op_count += format == 2 ? kOverlayQ4Ops : kOverlayQ6Ops;
            const Patch* opatches =
                format == 2 ? kOverlayQ4Patches : kOverlayQ6Patches;
            const size_t opatch_count =
                format == 2 ? kOverlayQ4PatchCount : kOverlayQ6PatchCount;
            const size_t stream_offset_words =
                format == 2 ? 0u : static_cast<size_t>(kOverlayStreamWords);
            for (size_t pi = 0; pi < opatch_count; ++pi) {
              const Patch& patch = opatches[pi];
              const Group& group = group_at(wave, patch.group);
              Span span;
              if (group.config.bytes != 0) {
                span.offset = stream_offset_words * 4;
                span.bytes = static_cast<size_t>(kOverlayStreamWords) * 4;
              }
              check_bytes_for_bd(span, "overlay span");
              patch_word(words, overlay_offset + patch.length_word,
                         span.bytes / 4);
              patch_word(words, overlay_offset + patch.offset_word,
                         span.offset);
              if (group.config.bytes != 0) {
                if (group.config.bytes <
                        static_cast<size_t>(kSrcOverlayGate + 1) * 4 ||
                    (group.config.offset & 3u) != 0) {
                  throw std::runtime_error(
                      "matmul config span is too small for overlay gate");
                }
                built.overlay_config_words.push_back(
                    group.config.offset / 4 + kSrcOverlayGate);
              }
            }
            next_format = format;
          }
        }
      }
      const size_t chunk_offset = words.size();
      const Patch* patches = kGroupPatches;
      size_t patch_count = sizeof(kGroupPatches) / sizeof(kGroupPatches[0]);
      if (wave.kind == WaveKind::matmul) {
        words.insert(words.end(), kGroup, kGroup + sizeof(kGroup) / 4);
        op_count += kGroupOps;
      } else if (wave.kind == WaveKind::preprocess) {
        words.insert(words.end(), kPreprocess,
                     kPreprocess + sizeof(kPreprocess) / 4);
        patches = kPreprocessPatches;
        patch_count =
            sizeof(kPreprocessPatches) / sizeof(kPreprocessPatches[0]);
        op_count += kPreprocessOps;
      } else if (wave.kind == WaveKind::attention) {
        words.insert(words.end(), kAttention,
                     kAttention + sizeof(kAttention) / 4);
        patches = kAttentionPatches;
        patch_count =
            sizeof(kAttentionPatches) / sizeof(kAttentionPatches[0]);
        op_count += kAttentionOps;
      } else {
        throw std::runtime_error("unknown wave kind");
      }
      for (size_t pi = 0; pi < patch_count; ++pi) {
        const Patch& patch = patches[pi];
        const Group& group = group_at(wave, patch.group);
        Span dynamic_span;
        const Span* span = nullptr;
        if (patch.kind == kConfig) {
          span = &group.config;
        } else if (patch.kind == kAllConfig) {
          span = &group_at(wave, 0).config;
        } else if (patch.kind == kBcast || patch.kind == kInput) {
          span = &group.input;
        } else if (patch.kind == kAllInput) {
          span = &group_at(wave, 0).input;
        } else if (patch.kind == kOut) {
          span = &group.output;
        } else if (patch.kind == kCacheOutput ||
                   patch.kind == kCacheOutput1 ||
                   patch.kind == kCacheOutput2 ||
                   patch.kind == kCacheOutput3) {
          const int cache_drain =
              patch.kind == kCacheOutput ? 0 :
              (patch.kind == kCacheOutput1 ? 1 :
               (patch.kind == kCacheOutput2 ? 2 : 3));
          const CacheTransfer tr = cache_preprocess_append(buffers, group);
          const size_t extra_words =
              tr.length_words ? (8u * static_cast<size_t>(kOutW)) /
                                    tr.length_words
                              : 0;
          if (tr.length_words && (8u * static_cast<size_t>(kOutW)) %
                                         tr.length_words != 0) {
            throw std::runtime_error(
                "attention head_dim does not divide the KV drain window");
          }
          if (static_cast<size_t>(cache_drain) < extra_words) {
            dynamic_span.offset = tr.offset_words * 4;
            dynamic_span.bytes = tr.length_words * 4;
          }
          span = &dynamic_span;
        } else if (patch.kind == kCacheInput) {
          const int partition = patch.group % 4;
          const CacheTransfer tr = cache_attention_fill(
              buffers, group, partition, kBcW, false);
          dynamic_span.offset = tr.offset_words * 4;
          dynamic_span.bytes = tr.length_words * 4;
          span = &dynamic_span;
        } else if (patch.kind == kCachePad) {
          const int partition = patch.group % 4;
          const CacheTransfer tr = cache_attention_fill(
              buffers, group, partition, kBcW, true);
          dynamic_span.offset = tr.offset_words * 4;
          dynamic_span.bytes = tr.length_words * 4;
          span = &dynamic_span;
        } else if (patch.kind == kPad) {
          if (train.attention_gains.bytes == 0) continue;
          dynamic_span = train.attention_gains;
          span = &dynamic_span;
        } else {
          continue;
        }
        if (span->bytes != 0) check_bytes_for_bd(*span, "group span");
        patch_word(words, chunk_offset + patch.length_word, span->bytes / 4);
        patch_word(words, chunk_offset + patch.offset_word, span->offset);
        if (wave.kind == WaveKind::preprocess && patch.kind == kInput &&
            train.preprocess_tap_wrap != 0) {
          const size_t tap_word = chunk_offset + patch.length_word + 3;
          if (tap_word >= words.size()) {
            throw std::runtime_error("preprocess tap patch out of range");
          }
          const uint32_t wrap = train.preprocess_tap_wrap & 0x3ffu;
          words[tap_word] =
              (words[tap_word] & ~(0x3ffu << 20)) | (wrap << 20);
        }
      }
    }

    words.insert(words.end(), kEpilogue, kEpilogue + sizeof(kEpilogue) / 4);
    op_count += kEpilogueOps;
    words[2] = op_count;
    words[3] = static_cast<uint32_t>(4 * words.size());
    built.loaded_format = next_format;
    return built;
  }
};

TrainWeights::TrainWeights() = default;
TrainWeights::~TrainWeights() = default;
TrainWeights::TrainWeights(TrainWeights&&) noexcept = default;
TrainWeights& TrainWeights::operator=(TrainWeights&&) noexcept = default;

TrainTicket::TrainTicket() = default;
TrainTicket::~TrainTicket() = default;
TrainTicket::TrainTicket(TrainTicket&&) noexcept = default;
TrainTicket& TrainTicket::operator=(TrainTicket&&) noexcept = default;

const TrainTimings& TrainTicket::timings() const {
  if (!impl_) throw std::runtime_error("empty train ticket");
  return impl_->timings;
}

Runner::Runner(std::string artifact)
    : impl_(std::make_shared<Impl>(artifact)) {}
Runner::~Runner() = default;
Runner::Runner(Runner&&) noexcept = default;
Runner& Runner::operator=(Runner&&) noexcept = default;

TrainWeights Runner::prepare(const Train& train, const WeightSource* sources,
                             size_t count) {
  using namespace spiral::next::cmd;
  if (count == 0 || sources == nullptr) {
    throw std::runtime_error("prepare needs at least one weight source");
  }
  size_t max_end = 0;
  for (const Span& span : train.weights) {
    check_bytes_for_bd(span, "split span");
    max_end = std::max(max_end, span.offset + span.bytes);
  }
  if (max_end == 0) max_end = kBcW * 4;
  if (max_end % 4 != 0) throw std::runtime_error("weight buffer not aligned");
  auto bo = std::make_shared<xrt::bo>(
      impl_->device, max_end, xrt::bo::flags::host_only,
      impl_->kernel->group_id(4));
  auto* mapped = bo->map<uint8_t*>();
  std::memset(mapped, 0, max_end);

  // Repack each canonical source once. Quantized sources map to split objects;
  // already-prepared sources keep the old per-group copy path.
  std::vector<std::vector<uint8_t>> tile_blobs(count);
  std::vector<size_t> tile_counts(count, 0);
  std::vector<size_t> source_tile_bytes(count, 0);
  bool any_tile = false;
  for (size_t i = 0; i < count; ++i) {
    const WeightSource& source = sources[i];
    if (!source.data) throw std::runtime_error("missing weight source data");
    if (source.group >= static_cast<int32_t>(train.weights.size())) {
      throw std::runtime_error("weight source group is out of range");
    }
    if (source.slot >= kRingSlots) {
      throw std::runtime_error("weight source slot is out of range");
    }
    if (source.compute >= kComputes) {
      throw std::runtime_error("weight source compute is out of range");
    }
    if ((source.format == 2 || source.format == 14) && source.rows > 0 &&
        source.cols > 0) {
      if (source.cols != 16) {
        throw std::runtime_error("quantized prepare expects 16 columns");
      }
      if (source.format == 2) {
        if (source.rows % 64 != 0) {
          throw std::runtime_error("Q4_0 prepare expects 64-row multiples");
        }
        const int64_t stride =
            source.stride > 0 ? source.stride : (source.rows / 32) * 18;
        const size_t tile_bytes =
            spiral::next::q4_0_nmajor::kPackedTileBytes;
        source_tile_bytes[i] = tile_bytes;
        tile_counts[i] = static_cast<size_t>(source.rows) / 64;
        tile_blobs[i].resize(tile_counts[i] * tile_bytes);
        const int64_t bytes = spiral::next::q4_0_nmajor::repack_weights(
            source.data, stride, tile_blobs[i].data(), tile_blobs[i].size(),
            source.rows, 16);
        if (bytes != static_cast<int64_t>(tile_blobs[i].size())) {
          throw std::runtime_error("Q4_0 source repack failed");
        }
      } else {
        if (source.rows % 256 != 0) {
          throw std::runtime_error("Q6_K prepare expects 256-row multiples");
        }
        const int64_t stride = source.stride > 0 ? source.stride : 210;
        const size_t tile_bytes =
            spiral::quants::q6_k::kPackedTransportTileBytes;
        source_tile_bytes[i] = tile_bytes;
        tile_counts[i] = static_cast<size_t>(source.rows) / 256;
        tile_blobs[i].resize(tile_counts[i] * tile_bytes);
        const int64_t bytes = spiral::quants::q6_k::repack_weights(
            source.data, stride, tile_blobs[i].data(), tile_blobs[i].size(),
            source.rows, 16);
        if (bytes != static_cast<int64_t>(tile_blobs[i].size())) {
          throw std::runtime_error("Q6_K source repack failed");
        }
      }
      any_tile = true;
    }
  }
  if (any_tile) {
    for (size_t i = 0; i < count; ++i) {
      if (tile_blobs[i].empty()) {
        throw std::runtime_error("mixed prepared and canonical weight sources");
      }
    }
  }

  for (size_t g = 0; g < train.weights.size(); ++g) {
    const Span& span = train.weights[g];
    if (!span.bytes) continue;
    if (any_tile) {
      const size_t slot_bytes = static_cast<size_t>(kSpW) * 4;
      size_t tile_bytes = 0;
      size_t tile_rows = 0;
      size_t group_sources = 0;
      int32_t max_col_tile = -1;
      for (size_t candidate = 0; candidate < count; ++candidate) {
        const WeightSource& source = sources[candidate];
        if (source.group == static_cast<int32_t>(g) ||
            source.group < 0) {
          if (source_tile_bytes[candidate] == 0) continue;
          if (tile_bytes == 0) {
            tile_bytes = source_tile_bytes[candidate];
            tile_rows = source.format == 2 ? 64 : 256;
          } else if (tile_bytes != source_tile_bytes[candidate]) {
            throw std::runtime_error(
                "mixed weight formats inside one group");
          }
          ++group_sources;
          if (source.col_tile > max_col_tile) {
            max_col_tile = source.col_tile;
          }
        }
      }
      if (tile_bytes == 0 || slot_bytes < tile_bytes) {
        throw std::runtime_error("split object is too small for a tile");
      }
      const size_t tiles_per_object = slot_bytes / tile_bytes;
      size_t col_tiles = 0;
      if (max_col_tile >= 0) {
        col_tiles = static_cast<size_t>(max_col_tile + 1);
      } else {
        if (group_sources == 0 ||
            group_sources % (kRingSlots * kComputes) != 0) {
          throw std::runtime_error("split sources are not ring aligned");
        }
        col_tiles = group_sources / (kRingSlots * kComputes);
      }
      if (col_tiles == 0 || col_tiles > static_cast<size_t>(kAccumTileRowBudget)) {
        throw std::runtime_error("split sources have invalid col_tiles");
      }
      const size_t waves = train.waves.size();
      if (waves == 0 ||
          (!train.wave_k_tiles.empty() &&
           train.wave_k_tiles.size() != waves)) {
        throw std::runtime_error("split span does not match train waves");
      }

      std::vector<std::vector<uint8_t>> streams(kComputes);
      auto find_source = [&](size_t compute, size_t slot, size_t col_tile,
                             size_t chunk) {
        size_t source_index = count;
        int best_score = -1;
        for (size_t candidate = 0; candidate < count; ++candidate) {
          const WeightSource& source = sources[candidate];
          if (source.group >= 0 &&
              source.group != static_cast<int32_t>(g)) {
            continue;
          }
          if (source.slot >= 0 &&
              source.slot != static_cast<int32_t>(slot)) {
            continue;
          }
          if (source.compute >= 0 &&
              source.compute != static_cast<int32_t>(compute)) {
            continue;
          }
          if (source.col_tile >= 0 &&
              source.col_tile != static_cast<int32_t>(col_tile)) {
            continue;
          }
          if (source.chunk >= 0 &&
              source.chunk != static_cast<int32_t>(chunk)) {
            continue;
          }
          int score = 0;
          if (source.group == static_cast<int32_t>(g)) score += 16;
          if (source.slot == static_cast<int32_t>(slot)) score += 8;
          if (source.compute == static_cast<int32_t>(compute)) score += 4;
          if (source.col_tile == static_cast<int32_t>(col_tile)) score += 2;
          if (source.chunk == static_cast<int32_t>(chunk)) score += 1;
          if (score > best_score) {
            best_score = score;
            source_index = candidate;
          }
        }
        if (source_index >= count) {
          throw std::runtime_error("missing weight tile source");
        }
        return source_index;
      };
      auto source_tile = [&](size_t source_index, size_t row_tile) {
        if (row_tile >= tile_counts[source_index]) {
          throw std::runtime_error("not enough weight tiles for split object");
        }
        size_t canonical_tile = row_tile;
        if (sources[source_index].row_layout == 1) {
          const size_t tr = sources[source_index].format == 2 ? 64 : 256;
          const size_t rows = static_cast<size_t>(sources[source_index].rows);
          if (rows != 4096 || 256 % tr != 0) {
            throw std::runtime_error("invalid attention row layout");
          }
          const size_t block_tiles = 256 / tr;
          const size_t p = row_tile / block_tiles;
          const size_t j = row_tile % block_tiles;
          if (p >= 16) {
            throw std::runtime_error("attention row layout out of range");
          }
          const size_t side = p / 8;
          const size_t ps = p % 8;
          const size_t half = ps / 4;
          const size_t head_in_side = ps % 4;
          const size_t head = side * 4 + head_in_side;
          const size_t head_tiles = 512 / tr;
          canonical_tile = head * head_tiles + half * block_tiles + j;
          if (canonical_tile >= tile_counts[source_index]) {
            throw std::runtime_error("attention row layout overflow");
          }
        } else if (sources[source_index].row_layout != 0) {
          throw std::runtime_error("unknown weight row layout");
        }
        return tile_blobs[source_index].data() +
               canonical_tile * source_tile_bytes[source_index];
      };

      const bool legacy_k = train.wave_k_tiles.empty();
      const size_t legacy_row_tiles =
          tile_counts.empty() ? 0 : tile_counts[0];
      if (legacy_k && legacy_row_tiles == 0) {
        throw std::runtime_error("weight source has no row tiles");
      }
      size_t k_tile_cursor = 0;
      for (size_t wave_index = 0; wave_index < waves; ++wave_index) {
        const size_t k_tiles =
            legacy_k ? 1
                     : static_cast<size_t>(train.wave_k_tiles[wave_index]);
        for (size_t k_local = 0; k_local < k_tiles; ++k_local) {
          const size_t global_k = k_tile_cursor + k_local;
          const size_t chunk =
              legacy_k ? (global_k / legacy_row_tiles)
                       : wave_index;
          const size_t row_tile =
              legacy_k ? (global_k % legacy_row_tiles)
                       : k_local;
          size_t group_sources = 0;
          int32_t max_col_tile = -1;
          for (size_t candidate = 0; candidate < count; ++candidate) {
            const WeightSource& source = sources[candidate];
            if (source.group >= 0 &&
                source.group != static_cast<int32_t>(g)) {
              continue;
            }
            if (source.chunk >= 0 &&
                source.chunk != static_cast<int32_t>(chunk)) {
              continue;
            }
            ++group_sources;
            if (source.col_tile > max_col_tile) {
              max_col_tile = source.col_tile;
            }
          }
          size_t col_tiles = 0;
          if (max_col_tile >= 0) {
            col_tiles = static_cast<size_t>(max_col_tile + 1);
          } else if (group_sources == 0) {
            // This group is inactive in the current wave.
            continue;
          } else {
            if (group_sources % (kRingSlots * kComputes) != 0) {
              throw std::runtime_error(
                  "split sources are not ring aligned");
            }
            col_tiles = group_sources / (kRingSlots * kComputes);
          }
          if (col_tiles == 0) continue;
          if (col_tiles > static_cast<size_t>(kAccumTileRowBudget)) {
            throw std::runtime_error("split sources have invalid col_tiles");
          }
          for (size_t slot = 0; slot < kRingSlots; ++slot) {
            size_t slot_sources = 0;
            int32_t slot_max_col_tile = -1;
            for (size_t candidate = 0; candidate < count; ++candidate) {
              const WeightSource& src = sources[candidate];
              if (src.group >= 0 &&
                  src.group != static_cast<int32_t>(g)) {
                continue;
              }
              if (src.chunk >= 0 &&
                  src.chunk != static_cast<int32_t>(chunk)) {
                continue;
              }
              if (src.slot >= 0 &&
                  src.slot != static_cast<int32_t>(slot)) {
                continue;
              }
              ++slot_sources;
              if (src.col_tile > slot_max_col_tile) {
                slot_max_col_tile = src.col_tile;
              }
            }
            if (slot_sources == 0) {
              throw std::runtime_error(
                  "missing weight tiles for ring slot");
            }
            size_t slot_col_tiles = static_cast<size_t>(
                slot_max_col_tile + 1);
            if (slot_max_col_tile < 0) {
              const size_t ring_computes =
                  kRingSlots * kComputes;
              if (slot_sources % ring_computes != 0) {
                throw std::runtime_error(
                    "slot sources are not ring aligned");
              }
              slot_col_tiles = slot_sources / ring_computes;
            }
            const size_t row_entries =
                (slot_col_tiles + tiles_per_object - 1) /
                tiles_per_object;
            for (size_t obj = 0; obj < row_entries; ++obj) {
              const size_t col_start = obj * tiles_per_object;
              const size_t live = std::min(
                  tiles_per_object, slot_col_tiles - col_start);
              for (size_t compute = 0; compute < kComputes; ++compute) {
                std::vector<uint8_t>& stream = streams[compute];
                for (size_t t = 0; t < live; ++t) {
                  const size_t s = find_source(
                      compute, slot, col_start + t, chunk);
                  const uint8_t* src = source_tile(s, row_tile);
                  stream.insert(stream.end(), src, src + tile_bytes);
                }
              }
            }
          }
        }
        k_tile_cursor += k_tiles;
      }

      size_t max_stream = 0;
      for (const auto& stream : streams) {
        if (stream.size() > max_stream) max_stream = stream.size();
      }
      const size_t slots =
          (max_stream + slot_bytes - 1) / slot_bytes;
      if (span.bytes !=
          static_cast<size_t>(kComputes) * slots * slot_bytes) {
        throw std::runtime_error("split span exact size mismatch");
      }
      for (size_t slot = 0; slot < slots; ++slot) {
        for (size_t compute = 0; compute < kComputes; ++compute) {
          const size_t src_off = slot * slot_bytes;
          const size_t dst_off =
              span.offset + (slot * kComputes + compute) * slot_bytes;
          if (src_off >= streams[compute].size()) continue;
          const size_t copy_len = std::min(
              slot_bytes, streams[compute].size() - src_off);
          std::memcpy(mapped + dst_off,
                      streams[compute].data() + src_off, copy_len);
        }
      }
    } else {
      const size_t source_index = (count == 1) ? 0 : g;
      if (source_index >= count) {
        throw std::runtime_error("missing weight source for group");
      }
      std::memcpy(mapped + span.offset, sources[source_index].data,
                  span.bytes);
    }
  }

  bo->sync(XCL_BO_SYNC_BO_TO_DEVICE);
  TrainWeights weights;
  weights.impl_ = std::make_unique<TrainWeights::Impl>();
  weights.impl_->bo = std::move(bo);
  weights.impl_->bytes = max_end;
  weights.impl_->sources.assign(sources, sources + count);
  return weights;
}

size_t Runner::cache_bytes() const {
  using namespace spiral::next::cmd;
  return static_cast<size_t>(kCacheWords) * 4;
}

void Runner::write_cache(const void* source, size_t bytes, size_t offset) {
  if (source == nullptr && bytes != 0) {
    throw std::runtime_error("missing cache source");
  }
  if (offset > cache_bytes() || bytes > cache_bytes() - offset) {
    throw std::runtime_error("cache write outside persistent cache BO");
  }
  if (bytes == 0) return;
  auto* mapped = impl_->cache->map<uint8_t*>();
  std::memcpy(mapped + offset, source, bytes);
  impl_->cache->sync(XCL_BO_SYNC_BO_TO_DEVICE, bytes, offset);
}

void Runner::read_cache(void* dest, size_t bytes, size_t offset) {
  if (dest == nullptr && bytes != 0) {
    throw std::runtime_error("missing cache destination");
  }
  if (offset > cache_bytes() || bytes > cache_bytes() - offset) {
    throw std::runtime_error("cache read outside persistent cache BO");
  }
  if (bytes == 0) return;
  impl_->cache->sync(XCL_BO_SYNC_BO_FROM_DEVICE, bytes, offset);
  auto* mapped = impl_->cache->map<const uint8_t*>();
  std::memcpy(dest, mapped + offset, bytes);
}

TrainTicket Runner::submit(const Train& train, const TrainWeights& weights,
                           const HostBuffers& buffers) {
  using namespace spiral::next::cmd;
  if (!weights.impl_ || !weights.impl_->bo) {
    throw std::runtime_error("weights were not prepared");
  }
  auto ticket_impl = std::make_unique<TrainTicket::Impl>();
  ticket_impl->start = Clock::now();

  const int initial_loaded_format = impl_->loaded_format;
  Runner::Impl::BuiltCommand built =
      impl_->build_command(train, buffers, initial_loaded_format);
  std::vector<uint32_t>& command = built.words;
  ticket_impl->timings.build_us = elapsed_us(ticket_impl->start);

  size_t io_end = 0;
  size_t config_end = 0;
  std::vector<Span> input_spans;
  for (size_t g = 0; g < train.weights.size(); ++g) {
    const Span& span = train.weights[g];
    if (span.offset + span.bytes > weights.impl_->bytes) {
      throw std::runtime_error("weight span outside prepared weights");
    }
  }
  if (train.attention_gains.bytes != 0) {
    input_spans.push_back(train.attention_gains);
  }
  if (train.attention_host_upload.bytes != 0) {
    input_spans.push_back(train.attention_host_upload);
  }
  for (size_t wi = 0; wi < train.waves.size(); ++wi) {
    const Wave& wave = train.waves[wi];
    if (wave.groups.size() != kGroups) {
      throw std::runtime_error(
          "wave does not have one group per physical group");
    }
    const bool chained =
        wi < train.wave_chained_input.size() &&
        train.wave_chained_input[wi] != 0;
    for (const Group& group : wave.groups) {
      const size_t config_end_g = group.config.offset + group.config.bytes;
      const size_t input_end = group.input.offset + group.input.bytes;
      const size_t output_end = group.output.offset + group.output.bytes;
      if (config_end_g > buffers.configs_bytes) {
        throw std::runtime_error("config span outside config buffer");
      }
      if (input_end > buffers.io_bytes || output_end > buffers.io_bytes) {
        throw std::runtime_error("group span outside io buffer");
      }
      config_end = std::max(config_end, config_end_g);
      io_end = std::max(io_end, input_end);
      io_end = std::max(io_end, output_end);
      if (group.input.bytes && !chained) input_spans.push_back(group.input);
    }
  }
  if (config_end == 0) {
    throw std::runtime_error("train has no config spans");
  }
  if (!buffers.configs) throw std::runtime_error("missing config buffer");
  if (train.attention_gains.bytes != 0) {
    if (train.attention_gains.offset + train.attention_gains.bytes >
        buffers.io_bytes) {
      throw std::runtime_error("attention gains span outside io buffer");
    }
    io_end = std::max(io_end, train.attention_gains.offset +
                                  train.attention_gains.bytes);
  }
  if (train.attention_host_upload.bytes != 0) {
    if (train.attention_host_upload.offset +
            train.attention_host_upload.bytes > buffers.io_bytes) {
      throw std::runtime_error(
          "attention host upload span outside io buffer");
    }
    io_end = std::max(io_end, train.attention_host_upload.offset +
                                  train.attention_host_upload.bytes);
  }
  if (io_end == 0) io_end = kBcW * 4;
  if (io_end % 4 != 0) throw std::runtime_error("io buffer not aligned");
  if (!buffers.io) throw std::runtime_error("missing io buffer");

  const size_t slot_index = impl_->acquire_slot(
      io_end, config_end, command.size() * 4);
  Runner::Impl::BufferSlot& slot = impl_->slot(slot_index);
  const std::vector<Span> input_ranges = merge_ranges(input_spans);
  const auto upload_start = Clock::now();
  auto* io_mapped = slot.io->map<uint8_t*>();
  auto upload_inputs = [&]() {
    for (const Span& range : input_ranges) {
      const size_t end =
          std::min(range.offset + range.bytes, buffers.io_bytes);
      if (end > range.offset) {
        std::memcpy(io_mapped + range.offset,
                    static_cast<const uint8_t*>(buffers.io) + range.offset,
                    end - range.offset);
      }
      if (end < range.offset + range.bytes) {
        std::memset(io_mapped + end, 0, range.offset + range.bytes - end);
      }
      slot.io->sync(XCL_BO_SYNC_BO_TO_DEVICE, range.bytes, range.offset);
    }
  };
  upload_inputs();

  // next_config_copy reads source words 0..114; the remaining words in each
  // 512-word config object are unused padding. Copy only the live prefix so
  // short matmul/attention configs do not rewrite tens of KiB of zeros.
  constexpr size_t kLiveConfigWords = 128;
  auto* cfg_map = static_cast<uint8_t*>(slot.config->map<void*>());
  const auto* cfg_src = static_cast<const uint8_t*>(buffers.configs);
  for (const Wave& wave : train.waves) {
    for (const Group& group : wave.groups) {
      if (group.config.bytes == 0) continue;
      if (group.config.offset + group.config.bytes > config_end ||
          group.config.offset + group.config.bytes > buffers.configs_bytes) {
        throw std::runtime_error("config span outside source buffer");
      }
      const size_t copy_bytes =
          std::min(group.config.bytes, kLiveConfigWords * 4);
      std::memcpy(cfg_map + group.config.offset,
                  cfg_src + group.config.offset, copy_bytes);
    }
  }
  // Patch the token position into every group's common config block after
  // the static plan is copied; next_config_copy selects it per compute tile.
  // Source word 9 is reserved for SRC_TOKEN_POSITION.
  {
    auto* cfg_words = slot.config->map<uint32_t*>();
    for (const Wave& wave : train.waves) {
      for (const Group& group : wave.groups) {
        if (group.config.bytes >=
                static_cast<size_t>(kSrcOverlayGate + 1) * 4 &&
            group.config.offset +
                    static_cast<size_t>(kSrcOverlayGate + 1) * 4 <=
                config_end &&
            (group.config.offset & 3u) == 0) {
          cfg_words[group.config.offset / 4 + kSrcOverlayGate] = 0;
        }
        if (group.config.bytes < 40 ||
            group.config.offset + 40 > config_end ||
            (group.config.offset & 3u) != 0) {
          continue;
        }
        cfg_words[group.config.offset / 4 + 9] =
            static_cast<uint32_t>(buffers.position);
      }
      if (wave.kind == WaveKind::attention) {
        for (size_t g = 0; g < wave.groups.size(); ++g) {
          const Group& group = wave.groups[g];
          if (group.config.bytes < 111 * 4 ||
              group.config.offset + 111 * 4 > config_end ||
              (group.config.offset & 3u) != 0) {
            throw std::runtime_error("attention config span is too small");
          }
          const AttnGroupInfo info = read_attn_info(buffers, group);
          const int valid = cache_valid_keys(buffers.position, info.geom);
          const int partition = static_cast<int>(g % 4);
          const int keys = cache_partition_keys(valid, partition, 4);
          const int objects =
              (keys + info.rows_per_object - 1) / info.rows_per_object;
          const int tail_rows =
              keys == 0 ? 0
                        : (keys % info.rows_per_object == 0
                               ? info.rows_per_object
                               : keys % info.rows_per_object);
          uint32_t* words = cfg_words + group.config.offset / 4;
          words[kSrcAttnKeys] = static_cast<uint32_t>(keys);
          words[kSrcAttnObjects] = static_cast<uint32_t>(objects);
          words[kSrcAttnTailRows] = static_cast<uint32_t>(tail_rows);
        }
      }
    }
    for (const size_t word_index : built.overlay_config_words) {
      if (word_index * 4 + 4 > config_end) {
        throw std::runtime_error("overlay config word outside config span");
      }
      cfg_words[word_index] = 1;
    }
  }
  slot.config->sync(XCL_BO_SYNC_BO_TO_DEVICE);

  bool profile_waves = std::getenv("SPIRAL_NEXT_PROFILE_WAVES") != nullptr;
  bool profile_attention = false;
  bool profile_matmul_chain = false;
  if (profile_waves) {
    bool attention_train = false;
    bool all_matmul = true;
    for (const Wave& wave : train.waves) {
      if (wave.kind == WaveKind::preprocess ||
          wave.kind == WaveKind::attention) {
        attention_train = true;
      }
      if (wave.kind != WaveKind::matmul) all_matmul = false;
    }
    profile_attention = attention_train && train.waves.size() > 1;
    profile_matmul_chain =
        !attention_train && all_matmul && train.waves.size() > 1;
    if (profile_matmul_chain) {
      if (train.wave_k_tiles.size() != train.waves.size()) {
        profile_matmul_chain = false;
      } else {
        for (const WeightSource& src : weights.impl_->sources) {
          if (src.chunk < 0 ||
              static_cast<size_t>(src.chunk) >= train.waves.size()) {
            profile_matmul_chain = false;
            break;
          }
        }
      }
    }
    if (profile_attention) {
      std::vector<int> group_waves(kGroups, 0);
      for (const Wave& wave : train.waves) {
        if (wave.kind != WaveKind::matmul) continue;
        for (size_t g = 0; g < wave.groups.size() && g < kGroups; ++g) {
          const Group& group = wave.groups[g];
          if (group.config.bytes >= (18 + g) * 4 &&
              config_i32(buffers, group, static_cast<int>(16 + g)) > 0) {
            ++group_waves[g];
          }
        }
      }
      for (int count : group_waves) {
        if (count > 1) {
          profile_attention = false;
          break;
        }
      }
    }
    profile_waves = profile_attention || profile_matmul_chain;
  }
  if (profile_waves) {
    auto run_profile_command =
        [&](const Runner::Impl::BuiltCommand& cmd,
            const std::shared_ptr<xrt::bo>& weight_bo) -> double {
      const size_t bytes = cmd.words.size() * 4;
      if (bytes > slot.insts_bytes) {
        throw std::runtime_error("wave command exceeds instruction buffer");
      }
      std::memcpy(slot.insts->map<void*>(), cmd.words.data(), bytes);
      slot.insts->sync(XCL_BO_SYNC_BO_TO_DEVICE);
      auto wave_run = std::make_unique<xrt::run>(*impl_->kernel);
      wave_run->set_arg(0, kRunOpcode);
      wave_run->set_arg(1, *slot.insts);
      wave_run->set_arg(2, static_cast<uint32_t>(bytes));
      wave_run->set_arg(3, *slot.io);
      wave_run->set_arg(4, *weight_bo);
      wave_run->set_arg(5, *slot.config);
      wave_run->set_arg(6, *impl_->cache);
      if constexpr (kOverlayEnabled) {
        wave_run->set_arg(7, *impl_->program);
      } else {
        wave_run->set_arg(7, buffers.position);
      }
      const auto wave_start = Clock::now();
      wave_run->start();
      wave_run->wait2(std::chrono::milliseconds(kTimeoutMs));
      return elapsed_us(wave_start);
    };
    auto active_in_wave = [&](const Wave& wave, size_t g) -> bool {
      if (wave.kind != WaveKind::matmul || g >= wave.groups.size()) {
        return false;
      }
      const Group& group = wave.groups[g];
      if (group.config.bytes < (18 + g) * 4) return false;
      return config_i32(buffers, group, static_cast<int>(16 + g)) > 0;
    };

    if (profile_attention) {
      int format_state = initial_loaded_format;
      for (size_t wi = 0; wi < train.waves.size(); ++wi) {
        const Wave& wave = train.waves[wi];
        Train partial = train;
        partial.waves.assign(1, wave);
        for (size_t g = 0; g < partial.weights.size(); ++g) {
          if (!active_in_wave(wave, g)) partial.weights[g] = Span{};
        }
        Runner::Impl::BuiltCommand wave_built =
            impl_->build_command(partial, buffers, format_state);
        format_state = wave_built.loaded_format;
        const double wave_us =
            run_profile_command(wave_built, weights.impl_->bo);
        std::fprintf(stderr,
                     "SPIRAL_PROFILE WAVE wi=%zu kind=%d fmt=%d words=%zu "
                     "us=%.1f\n",
                     wi, static_cast<int>(wave.kind), wave.format,
                     wave_built.words.size(), wave_us);
      }
    } else {
      // A chained matmul train shares each group's prepared weight stream
      // across waves, so replay each wave with a compact standalone stream
      // built from the same canonical weight sources.
      const size_t wave_count = train.waves.size();
      const std::vector<WeightSource>& all_sources =
          weights.impl_->sources;
      const size_t slot_bytes = static_cast<size_t>(cmd::kSpW) * 4;
      for (size_t wi = 0; wi < wave_count; ++wi) {
        const Wave& wave = train.waves[wi];
        const size_t k_tiles =
            train.wave_k_tiles.size() == wave_count
                ? static_cast<size_t>(train.wave_k_tiles[wi])
                : 0;
        if (k_tiles == 0 || all_sources.empty()) {
          throw std::runtime_error(
              "profile wave needs prepared weight sources and k tiles");
        }
        size_t tile_bytes = 0;
        for (const WeightSource& src : all_sources) {
          if (src.chunk >= 0 &&
              static_cast<size_t>(src.chunk) != wi) {
            continue;
          }
          size_t tb = 0;
          if (src.format == 2) {
            tb = spiral::next::q4_0_nmajor::kPackedTileBytes;
          } else if (src.format == 14) {
            tb = spiral::quants::q6_k::kPackedTransportTileBytes;
          } else {
            throw std::runtime_error(
                "profile wave weights are not quantized tiles");
          }
          if (tile_bytes == 0) {
            tile_bytes = tb;
          } else if (tile_bytes != tb) {
            throw std::runtime_error(
                "mixed weight formats in profile wave");
          }
        }
        if (tile_bytes == 0) {
          throw std::runtime_error("profile wave has no weight tiles");
        }
        Train single = train;
        single.waves.assign(1, wave);
        single.wave_k_tiles = {train.wave_k_tiles[wi]};
        single.weights.assign(kGroups, Span{});
        std::vector<uint32_t> wave_tail_words(kGroups, 0);
        size_t cursor = 0;
        for (size_t g = 0; g < kGroups; ++g) {
          size_t group_sources = 0;
          int32_t max_col_tile = -1;
          for (const WeightSource& src : all_sources) {
            if (src.group >= 0 && src.group != static_cast<int32_t>(g)) {
              continue;
            }
            if (src.chunk >= 0 &&
                static_cast<size_t>(src.chunk) != wi) {
              continue;
            }
            ++group_sources;
            if (src.col_tile > max_col_tile) {
              max_col_tile = src.col_tile;
            }
          }
          if (group_sources == 0) continue;
          size_t col_tiles = 0;
          if (max_col_tile >= 0) {
            col_tiles = static_cast<size_t>(max_col_tile + 1);
          } else {
            const size_t ring_computes =
                static_cast<size_t>(cmd::kRingSlots) *
                static_cast<size_t>(cmd::kComputes);
            if (group_sources % ring_computes != 0) {
              throw std::runtime_error(
                  "profile wave sources are not ring aligned");
            }
            col_tiles = group_sources / ring_computes;
          }
          const size_t used_bytes =
              k_tiles * static_cast<size_t>(cmd::kRingSlots) *
              col_tiles * tile_bytes;
          const size_t slots =
              (used_bytes + slot_bytes - 1) / slot_bytes;
          const size_t span_bytes =
              static_cast<size_t>(cmd::kComputes) * slots * slot_bytes;
          single.weights[g] = {cursor, span_bytes};
          cursor += span_bytes;
          wave_tail_words[g] = static_cast<uint32_t>(
              slots * static_cast<size_t>(cmd::kSpW) - used_bytes / 4);
        }
        std::vector<WeightSource> wave_sources;
        for (const WeightSource& src : all_sources) {
          if (src.chunk >= 0 && static_cast<size_t>(src.chunk) != wi) {
            continue;
          }
          WeightSource copy = src;
          if (copy.chunk >= 0) copy.chunk = 0;
          wave_sources.push_back(copy);
        }
        TrainWeights wave_weights =
            prepare(single, wave_sources.data(), wave_sources.size());
        // Build a standalone command; borrow an active group config for any
        // wave-inactive group so its worker receives a zero-active config.
        int ref_group = -1;
        for (size_t g = 0; g < wave.groups.size(); ++g) {
          if (active_in_wave(wave, g)) {
            ref_group = static_cast<int>(g);
            break;
          }
        }
        std::vector<std::pair<size_t, size_t>> noop_configs;
        if (ref_group >= 0) {
          const size_t ref_bytes =
              wave.groups[ref_group].config.bytes;
          for (size_t g = 0; g < wave.groups.size(); ++g) {
            if (active_in_wave(wave, g)) continue;
            Group& current = single.waves[0].groups[g];
            if (current.config.bytes != 0 || current.input.bytes != 0) {
              continue;
            }
            const size_t dst_off = g * ref_bytes;
            if (wave.groups[ref_group].config.bytes < 3 * 4 ||
                dst_off + ref_bytes > slot.config_bytes) {
              continue;
            }
            current.config = {dst_off, ref_bytes};
            current.input = wave.groups[ref_group].input;
            noop_configs.emplace_back(
                wave.groups[ref_group].config.offset, dst_off);
          }
        }
        Runner::Impl::BuiltCommand wave_built =
            impl_->build_command(single, buffers, initial_loaded_format);
        auto* profile_cfg = slot.config->map<uint32_t*>();
        bool config_changed = false;
        std::vector<std::pair<size_t, uint32_t>> saved_config;
        for (size_t g = 0; g < wave.groups.size(); ++g) {
          if (!active_in_wave(wave, g)) continue;
          const Group& group = wave.groups[g];
          if (group.config.bytes < 25 * 4 ||
              group.config.offset + 25 * 4 > config_end ||
              (group.config.offset & 3u) != 0) {
            throw std::runtime_error(
                "profile wave config is too small for final/tail words");
          }
          const size_t base = group.config.offset / 4;
          const size_t final_word = base + 2;
          const size_t tail_word = base + 24 + g;
          if (profile_cfg[final_word] != 1) {
            saved_config.emplace_back(final_word, profile_cfg[final_word]);
            profile_cfg[final_word] = 1;
            config_changed = true;
          }
          if (profile_cfg[tail_word] != wave_tail_words[g]) {
            saved_config.emplace_back(tail_word, profile_cfg[tail_word]);
            profile_cfg[tail_word] = wave_tail_words[g];
            config_changed = true;
          }
        }
        if (!noop_configs.empty()) {
          const size_t ref_bytes =
              wave.groups[ref_group].config.bytes;
          for (const auto& item : noop_configs) {
            std::memcpy(profile_cfg + item.second / 4,
                        profile_cfg + item.first / 4, ref_bytes);
          }
          config_changed = true;
        }
        if (config_changed) {
          slot.config->sync(XCL_BO_SYNC_BO_TO_DEVICE);
        }
        // A fresh weight BO after host repacking leaves the NPU idle; run
        // once warm-up and report the median of three warm replays.
        run_profile_command(wave_built, wave_weights.impl_->bo);
        double warm[3] = {0.0, 0.0, 0.0};
        for (double& sample : warm) {
          sample = run_profile_command(wave_built, wave_weights.impl_->bo);
        }
        std::sort(warm, warm + 3);
        const double wave_us = warm[1];
        std::fprintf(stderr,
                     "SPIRAL_PROFILE WAVE wi=%zu kind=%d fmt=%d words=%zu "
                     "us=%.1f standalone=1\n",
                     wi, static_cast<int>(wave.kind), wave.format,
                     wave_built.words.size(), wave_us);
        if (!saved_config.empty()) {
          for (const auto& entry : saved_config) {
            profile_cfg[entry.first] = entry.second;
          }
          slot.config->sync(XCL_BO_SYNC_BO_TO_DEVICE);
        }
      }
    }
    // Restore initial IO contents before the normal fused train run.
    upload_inputs();
  }

  std::memcpy(slot.insts->map<void*>(), command.data(), command.size() * 4);
  slot.insts->sync(XCL_BO_SYNC_BO_TO_DEVICE);
  ticket_impl->timings.upload_us = elapsed_us(upload_start);

  const auto start = Clock::now();
  auto run = std::make_unique<xrt::run>(*impl_->kernel);
  run->set_arg(0, kRunOpcode);
  run->set_arg(1, *slot.insts);
  run->set_arg(2, static_cast<uint32_t>(command.size() * 4));
  run->set_arg(3, *slot.io);
  run->set_arg(4, *weights.impl_->bo);
  run->set_arg(5, *slot.config);
  run->set_arg(6, *impl_->cache);
  if constexpr (kOverlayEnabled) {
    run->set_arg(7, *impl_->program);
  } else {
    run->set_arg(7, buffers.position);
  }
  run->start();
  if constexpr (kOverlayEnabled) {
    impl_->loaded_format = built.loaded_format;
  }
  ticket_impl->timings.start_us = elapsed_us(start);
  ticket_impl->run = std::move(run);
  ticket_impl->io_bo = slot.io;
  ticket_impl->config_bo = slot.config;
  ticket_impl->insts_bo = slot.insts;
  ticket_impl->io_data = buffers.io;
  ticket_impl->release = [impl = impl_, slot_index]() {
    impl->release_slot(slot_index);
  };
  if (!train.output_spans.empty()) {
    for (const Span& span : train.output_spans) {
      if (span.bytes) ticket_impl->outputs.push_back(span);
    }
  } else {
    for (const Wave& wave : train.waves) {
      for (const Group& group : wave.groups) {
        if (group.output.bytes) ticket_impl->outputs.push_back(group.output);
      }
    }
  }
  ticket_impl->output_ranges = merge_ranges(ticket_impl->outputs);
  TrainTicket ticket;
  ticket.impl_ = std::move(ticket_impl);
  return ticket;
}

void Runner::wait(TrainTicket& ticket) {
  if (!ticket.impl_ || !ticket.impl_->run) {
    throw std::runtime_error("empty or already finished train ticket");
  }
  if (ticket.impl_->done) return;
  const auto wait_start = Clock::now();
  ticket.impl_->run->wait2(std::chrono::milliseconds(kTimeoutMs));
  ticket.impl_->timings.wait_us = elapsed_us(wait_start);

  const auto sync_start = Clock::now();
  for (const Span& range : ticket.impl_->output_ranges) {
    ticket.impl_->io_bo->sync(XCL_BO_SYNC_BO_FROM_DEVICE,
                              range.bytes, range.offset);
  }
  auto* mapped = ticket.impl_->io_bo->map<const uint8_t*>();
  if (ticket.impl_->io_data) {
    for (const Span& span : ticket.impl_->outputs) {
      std::memcpy(static_cast<uint8_t*>(ticket.impl_->io_data) + span.offset,
                  mapped + span.offset, span.bytes);
    }
  }
  ticket.impl_->timings.sync_us = elapsed_us(sync_start);
  ticket.impl_->timings.total_us = elapsed_us(ticket.impl_->start);
  if (ticket.impl_->release) {
    ticket.impl_->release();
    ticket.impl_->release = {};
  }
  ticket.impl_->done = true;
}

}  // namespace spiral::next
