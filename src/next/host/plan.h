#pragma once

// Passive train-plan data shared by the planner and the runner.
//
// This header must stay free of XRT, AIE, GGML and any other integration
// types. The llama.cpp planner produces a Plan; the runner consumes one Train
// at a time. The plan describes waves of groups; the runner derives the DMA
// descriptors from the spans. Fused prologues/epilogues and on-chip
// producer/consumer edges therefore need no transfer entries.
//
// The runner manages three buffers for the trains: configs, weights, and one
// combined broadcast/output buffer. A Span is an offset and length inside one
// of those buffers; the containing field names the buffer. All spans are in
// bytes. The config span is the runtime handle: it selects the compute program
// and carries the slot and operation config.
//
// This is an initial API sketch; the structures are deliberately explicit
// rather than opaque so they can be built, dumped and tested without the NPU.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace spiral::next {

// A contiguous byte range inside one runner-managed buffer. Offsets and
// lengths are size_t so weight buffers can exceed 2 GiB.
//
// The buffer is implied by where the span is used: Group input/output spans use
// the combined broadcast/output buffer; a Group's config span uses the config
// buffer; Train::weights uses the weight buffer. There is no buffer id because
// the runner owns exactly those three buffers.
//
// A span is the host-side region the runner and command builder address. DMA
// tap sizes/strides that read or write a subset of a full device buffer belong
// to the command template/config, not to the plan. The planner therefore packs
// the live part into a contiguous span; if a shape cannot be packed that way,
// the access pattern needs a plan-level descriptor rather than being hidden in
// the config.
struct Span {
  size_t offset = 0;   // bytes
  size_t bytes = 0;
};

// One group's work in a wave.
//
// The config span selects the resident compute program and carries the
// operation's slot/config; the plan does not need a separate unit or kernel
// id. Weights are train-level per group; the group's config, broadcast input
// and output differ by group and live here. The planner packs all
// broadcast/activation objects for one group and wave into one contiguous
// input span, and all output objects into one contiguous output span; the
// config describes the object boundaries.
struct Group {
  Span config;                  // in the config buffer; empty when inactive
  Span input;                   // in the combined broadcast/output buffer
  Span output;                  // in the combined broadcast/output buffer
};

// Command stream pattern used for one wave. Matmul waves consume the existing
// group weight/activation streams; attention waves will select dedicated
// preprocess and cache-stream chunks in the fixed template.
enum class WaveKind : uint8_t {
  matmul = 0,
  preprocess = 1,
  attention = 2,
};

// One scheduling frontier. The vector is indexed by physical group, so its
// position is the group index; inactive groups have empty spans.
struct Wave {
  WaveKind kind = WaveKind::matmul;
  // Weight format code for matmul waves (2 = Q4_0, 14 = Q6_K); 0 lets the
  // runner fall back to source config word 0 for legacy hand-built waves.
  int32_t format = 0;
  std::vector<Group> groups;
};

// One NPU train. Host operations are train boundaries and are owned by the
// caller (for example, the llama.cpp backend).
struct Train {
  // One train-level split span per physical group, indexed by group. Empty
  // entries are groups with no active wave in this train.
  std::vector<Span> weights;
  std::vector<Wave> waves;
  // Optional useful output spans. When empty, callers fall back to every
  // wave's group output spans.
  std::vector<Span> output_spans;
  // Host-filled gain payload transferred by the preprocess pad descriptor.
  Span attention_gains;
  // Optional host upload span for attention payload regions (RoPE slab).
  Span attention_host_upload;
  // Preprocess input fill TAP inner wrap in words; 0 keeps the template value.
  uint32_t preprocess_tap_wrap = 0;
  // Number of K row tiles carried by each train wave. Empty means one per
  // wave for legacy hand-built trains.
  std::vector<int32_t> wave_k_tiles;
  // Per-wave flag: 1 means the wave consumes a device-produced intermediate
  // instead of the host activation input, so its group input span is not
  // uploaded by the runner. Empty means every wave takes host input.
  std::vector<uint8_t> wave_chained_input;
};

// The complete scheduled plan: execution-ordered NPU trains.
struct Plan {
  std::vector<Train> trains;
};

}  // namespace spiral::next
