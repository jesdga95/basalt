// include/basalt/backend/cuda/turing/turing_warp_reduce.cuh
// Exact warp-level integer reduction helpers for Turing (sm_75), where Ampere's
// __reduce_{add,min,max,or}_sync (redux.sync) intrinsics do not exist.
#pragma once

#include <cstdint>

namespace basalt::backend::cuda::turing {

#if defined(__CUDACC__)

__device__ __forceinline__ unsigned reduce_add_sync(unsigned mask, unsigned val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_add_sync(mask, val);
#else
    unsigned v = val;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(mask, v, off);
    return v;
#endif
}

__device__ __forceinline__ int reduce_add_sync(unsigned mask, int val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_add_sync(mask, val);
#else
    int v = val;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(mask, v, off);
    return v;
#endif
}

__device__ __forceinline__ unsigned reduce_or_sync(unsigned mask, unsigned val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_or_sync(mask, val);
#else
    unsigned v = val;
    for (int off = 16; off > 0; off >>= 1) v |= __shfl_xor_sync(mask, v, off);
    return v;
#endif
}

__device__ __forceinline__ unsigned reduce_min_sync(unsigned mask, unsigned val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_min_sync(mask, val);
#else
    unsigned v = val;
    for (int off = 16; off > 0; off >>= 1) {
        const unsigned other = __shfl_xor_sync(mask, v, off);
        v = other < v ? other : v;
    }
    return v;
#endif
}

__device__ __forceinline__ int reduce_min_sync(unsigned mask, int val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_min_sync(mask, val);
#else
    int v = val;
    for (int off = 16; off > 0; off >>= 1) {
        const int other = __shfl_xor_sync(mask, v, off);
        v = other < v ? other : v;
    }
    return v;
#endif
}

__device__ __forceinline__ unsigned reduce_max_sync(unsigned mask, unsigned val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_max_sync(mask, val);
#else
    unsigned v = val;
    for (int off = 16; off > 0; off >>= 1) {
        const unsigned other = __shfl_xor_sync(mask, v, off);
        v = other > v ? other : v;
    }
    return v;
#endif
}

__device__ __forceinline__ int reduce_max_sync(unsigned mask, int val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_max_sync(mask, val);
#else
    int v = val;
    for (int off = 16; off > 0; off >>= 1) {
        const int other = __shfl_xor_sync(mask, v, off);
        v = other > v ? other : v;
    }
    return v;
#endif
}

#endif  // defined(__CUDACC__)

}  // namespace basalt::backend::cuda::turing
