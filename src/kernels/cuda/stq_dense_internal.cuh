// src/kernels/cuda/stq_dense_internal.cuh - internal declarations shared between stq_dense.cu
// (T = 1..8 decode + input/output/SwiGLU stages) and stq_dense_ws.cu (T = 9..64 weight-stationary decode).
#pragma once

#include "stq_pair_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

namespace basalt::kernels::stq_detail {

constexpr int kDecodeWarps = 4;

/// Cached SM count of the current CUDA device (lock-free, safe inside CUDA Graph capture).
inline int current_device_sm_count() {
    static std::atomic<int> cache[32]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) return 70;
    int n = cache[dev].load(std::memory_order_relaxed);
    if (n <= 0) {
        int attr = 0;
        if (cudaDeviceGetAttribute(&attr, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && attr > 0) {
            n = attr;
            cache[dev].store(n, std::memory_order_relaxed);
        } else {
            n = 70;
        }
    }
    return n;
}

struct DenseRowsArgs {
    const uint32_t* w0;
    const uint32_t* w1;
    const __half* hi;
    const float* inv;
    float* out;
    int K, rows, T, n, n_mat;
    uint32_t mult, mask0, mask1;
    // The second matrix's rate (a lone launch or a same-rate dual carries m0's): a mixed-rate dual decodes each
    // matrix at its own rate. Appended last so w0/w1 keep their parameter offsets.
    int n1;
    uint32_t mult1, mask0_1, mask1_1;
    // Each matrix's codeword mask (0xFFFF for W16, 0x3FFFF for W18): a dual's two matrices may differ in window.
    uint32_t cw_mask, cw_mask1;
    // 0: PAIR1 codebook; 1: EXL3 mul1 codebook (n / n1 are then rate_words = 8 k2). Appended last so w0/w1 keep
    // their parameter offsets.
    int cb;
    // Activation slots: 1 (single matrix, or dual gate/up where slot = matrix m) or n_parts (a single n_parts=4 matrix
    // whose parts [part_end[0..3]) each carry their own suh). Appended last for the same reason.
    int n_slots;
    int part_end[4];
};

/// Activation slot of output row `row` (part index when n_slots > 1; the caller uses matrix index m when n_slots == 1).
__device__ __forceinline__ int dense_slot_of(const DenseRowsArgs& a, int row) {
    if (a.n_slots <= 1) return 0;
    for (int i = 0; i < a.n_slots; ++i)
        if (a.part_end[i] > row) return i;
    return a.n_slots - 1;
}

/// Launches the T = 9..64 weight-stationary dense STQ decode kernels (implemented in stq_dense_ws.cu).
void launch_dense_ws(const DenseRowsArgs& a, cudaStream_t st);

}  // namespace basalt::kernels::stq_detail
