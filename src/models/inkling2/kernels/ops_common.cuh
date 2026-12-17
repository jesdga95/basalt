// src/models/inkling2/kernels/ops_common.cuh - what the parts of ops.cu share: the namespace alias, the block width,
// the launch-error check, the warp and block sums, the int8 scales and the sigmoid.
#pragma once

#include "basalt/kernels/pdl.hpp"
#include "basalt/models/inkling2/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::inkling2 {
namespace {

namespace bk = basalt::kernels;

constexpr int kThreads = 256;
constexpr int kPerThread = kWidth / kThreads;   // 9
static_assert(kWidth % kThreads == 0, "the width splits evenly over a block");

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("inkling2 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}
__device__ __forceinline__ void int8_scales(const float (&v)[4], float f, int lane, float (&scale)[2]) {
    float a = 0.f;
#pragma unroll
    for (int u = 0; u < 4; ++u) a = fmaxf(a, fabsf(v[u] * f));
#pragma unroll
    for (int m = 8; m; m >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, m));
    scale[lane >> 4] = __half2float(__float2half_rn(a / 127.f));
}

// Sums of N values per thread over a block of kThreads, in a fixed order; every thread gets the N results.
template <int N>
__device__ __forceinline__ void block_sums(float (&v)[N], float* red) {
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = warp_sum(v[i]);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0)
#pragma unroll
        for (int i = 0; i < N; ++i) red[i * (kThreads / 32) + w] = v[i];
    __syncthreads();
#pragma unroll
    for (int i = 0; i < N; ++i) {
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < kThreads / 32; ++j) s += red[i * (kThreads / 32) + j];
        v[i] = s;
    }
    __syncthreads();
}

__device__ __forceinline__ float sigmoidf_(float v) { return 1.f / (1.f + expf(-v)); }

}  // namespace
}  // namespace basalt::models::inkling2
