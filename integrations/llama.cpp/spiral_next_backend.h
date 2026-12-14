#pragma once

// Graph-optimize cache and compute path for the next-design runner.

#include <memory>

struct ggml_cgraph;
struct ggml_backend;

namespace spiral::next::backend {

struct Cache;

std::shared_ptr<Cache> create(const char* xclbin);

// Build and cache the next Runner plan for cgraph. Returns false when the graph
// has no supported train.
bool optimize(Cache& cache, ggml_cgraph* cgraph);

enum class ComputeStatus { none, done, failed };

// Execute a cached plan. `cpu` handles nodes not covered by the plan.
ComputeStatus compute(Cache& cache, ggml_cgraph* cgraph, ggml_backend* cpu);

}  // namespace spiral::next::backend
