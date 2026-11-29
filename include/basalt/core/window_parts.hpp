// include/basalt/core/window_parts.hpp - where a model says its decode windows spend their time, for the shared
// serve code to read before and after a window.
#pragma once

#include <cstdint>

namespace basalt::core {

/// What a model can say about where its decode windows spend time. Every field is a running total since the
/// session started and only grows (a smaller value than before means the model reset it: start again from it).
/// The shared serve code reads it before and after a window and takes the difference.
struct WindowParts {
    double gpu_wait_ms = 0;     ///< host waiting for the GPU (the GPU is running)
    double cpu_offload_ms = 0;  ///< host computing offloaded work (CPU experts)
    double host_ms = 0;         ///< host work between GPU steps (the GPU idles)
    double launch_ms = 0;       ///< host time launching graphs/kernels
    int64_t offload_misses = 0; ///< offloaded units of work (e.g. experts computed on the CPU)
    int64_t offload_bytes = 0;  ///< bytes moved for offloaded work (0: not counted)
    int slowest_stage = -1;     ///< the pipeline stage that took longest, -1 when not known
};

}  // namespace basalt::core
