// include/basalt/core/region_copy.hpp - a running state's device regions packed into one device buffer and back, in a
// few launches instead of a copy per region (a checkpoint of a model with hundreds of regions).
#pragma once

#include "basalt/core/checkpoint_regions.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::core {

/// The regions' bytes back to back into `dst` (device memory), queued on `stream`.
cudaError_t regions_gather(const std::vector<DeviceRegion>& regions, uint8_t* dst, cudaStream_t stream);
/// The bytes back to back in `src` (device memory) into the regions, queued on `stream`.
cudaError_t regions_scatter(const std::vector<DeviceRegion>& regions, const uint8_t* src, cudaStream_t stream);

/// One device-accessible span copy (`src` -> `dst`, `bytes` long).
struct SpanCopy {
    void* dst = nullptr;
    const void* src = nullptr;
    uint64_t bytes = 0;
};

/// Copies each span in `copies[0..count)` via SM 16-byte loads/stores on `stream` (both endpoints device-accessible).
/// Batches up to 64 spans per launch and spreads blocks across them so even a single multi-MiB span saturates the bus.
cudaError_t copy_spans_sm(const SpanCopy* copies, int count, cudaStream_t stream);

/// Permutes `count` row-major MXFP4 W_down device matrices (`downs[0..count)`, each `[n_embd][n_ff]`) in-place
/// into the column-major sparse layout (`kernels::cpu::mxfp4_permute_down_colmajor`), using `scratch` of at least one
/// matrix's bytes (`n_embd * (n_ff / 32) * 17`). Batches up to `min(64, scratch_bytes / down_bytes)` per launch.
cudaError_t permute_mxfp4_down_colmajor_batch(uint8_t* const* downs, int count, int n_embd, int n_ff, uint8_t* scratch,
                                              size_t scratch_bytes, cudaStream_t stream);

}  // namespace basalt::core
