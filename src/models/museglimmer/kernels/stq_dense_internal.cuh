// src/models/museglimmer/kernels/stq_dense_internal.cuh - internal declarations shared between stq_dense.cu
// (T = 1..8 decode + input/output/SwiGLU stages) and stq_dense_ws.cu (T = 9..64 weight-stationary decode).
#pragma once

#include "stq_pair_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::museglimmer::stq_detail {

constexpr int kDecodeWarps = 4;

struct DenseRowsArgs {
    const uint32_t* w0;
    const uint32_t* w1;
    const __half* hi;
    const __half* lo;
    const float* inv;
    float* out;
    int K, rows, T, n, n_mat;
    uint32_t mult, mask0, mask1;
};

/// Launches the T = 9..64 weight-stationary dense STQ decode kernels (implemented in stq_dense_ws.cu).
void launch_dense_ws(const DenseRowsArgs& a, cudaStream_t st);

}  // namespace basalt::models::museglimmer::stq_detail
