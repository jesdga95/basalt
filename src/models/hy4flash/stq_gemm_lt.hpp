// src/models/hy4flash/stq_gemm_lt.hpp - pinned zero-workspace cuBLASLt FP16->FP32 GEMM for STQ prompt experts.
#pragma once

#include <cublasLt.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace basalt::models::hy4flash {

/// Runs Y[M, N] (FP32, ld=M) = W[K, M]^T (FP16, ld=K) . X[K, N] (FP16, ld=K) on `lt` with zero workspace and
/// split-K = 1. Algorithms are selected once per width bucket on `ref_device` (all sharing the shape's reference
/// algoId, split-K = 1, reduction = NONE, workspace = 0) and checked on both `ref_device` and `peer_device`
/// (when `peer_device >= 0`), so both cards execute the identical cuBLASLt algorithm regardless of SM count or
/// default cuBLAS workspace state.
bool stq_lt_gemm_f16(cublasLtHandle_t lt, int dev, int ref_device, int peer_device, int M, int N, int K,
                     const uint16_t* W, const uint16_t* X, float* Y, cudaStream_t stream);

}  // namespace basalt::models::hy4flash
