// src/models/ernie55/kernels/ops_common.cuh - what every part of ops.cu shares: the launch helpers' namespace alias,
// the block width and slot count of the mHC kernels, and the warp and block sums.
#pragma once

#include "basalt/kernels/pdl.hpp"
#include "basalt/models/ernie55/kernels.hpp"

#include <cuda_runtime.h>

namespace basalt::models::ernie55 {
namespace {

namespace bk = basalt::kernels;

constexpr int kThreads = 256;
constexpr int kSlots = kHcCoef + 1;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = 0.f;
#pragma unroll
    for (int i = 0; i < kThreads / 32; ++i) r += red[i];
    __syncthreads();
    return r;
}

__device__ __forceinline__ float sigmoidf_ieee(float v) { return 1.0f / (1.0f + expf(-v)); }

}  // namespace
}  // namespace basalt::models::ernie55
