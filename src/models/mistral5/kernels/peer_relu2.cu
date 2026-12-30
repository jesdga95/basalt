// src/models/mistral5/kernels/peer_relu2.cu - capped squared ReLU and active-slot P2P return for non-Blackwell peer prompt MMQ paths.
// Compiled for PEER_ADA / PEER_AMPERE alongside peer.cu so non-Blackwell peer cards can execute them directly.
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/throw.hpp"

#include <cuda_runtime.h>

namespace basalt::models::mistral5 {
namespace {

constexpr int kThreads = 256;

__global__ void __launch_bounds__(kThreads) peer_relu2_cap_kernel(const float* __restrict__ in,
                                                                 float* __restrict__ out, int64_t n, float cap) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = cap * tanhf(in[i] / cap);
    out[i] = v > 0.0f ? v * v : 0.0f;
}

__global__ void __launch_bounds__(kThreads) peer_scatter_active_p2p_kernel(const float* __restrict__ src,
                                                                           const int32_t* __restrict__ dst,
                                                                           const int32_t* __restrict__ bounds_end,
                                                                           int pair_off, int width,
                                                                           float* __restrict__ peer_rows) {
    const int i = blockIdx.x;
    if (i >= bounds_end[0]) return;
    const int local_p = dst[i];
    const int global_p = pair_off + local_p;
    const int w4 = width >> 2;
    const float4* __restrict__ s4 = reinterpret_cast<const float4*>(src + (size_t) local_p * width);
    float4* __restrict__ d4 = reinterpret_cast<float4*>(peer_rows + (size_t) global_p * width);
    for (int j = threadIdx.x; j < w4; j += kThreads) d4[j] = s4[j];
}

}  // namespace

void peer_relu2_cap(const float* in, float* out, int64_t n, float cap, void* stream) {
    if (n <= 0) return;
    const int64_t grid = (n + kThreads - 1) / kThreads;
    peer_relu2_cap_kernel<<<(unsigned) grid, kThreads, 0, (cudaStream_t) stream>>>(in, out, n, cap);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) basalt::throw_runtime("mistral5 peer_relu2_cap: %s", cudaGetErrorString(e));
}

void peer_scatter_active_p2p(const float* src, const int32_t* dst, const int32_t* bounds_end, int max_pairs,
                             int pair_off, int width, float* peer_rows, void* stream) {
    if (max_pairs <= 0 || (width & 3) != 0) return;
    peer_scatter_active_p2p_kernel<<<max_pairs, kThreads, 0, (cudaStream_t) stream>>>(src, dst, bounds_end, pair_off,
                                                                                      width, peer_rows);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) basalt::throw_runtime("mistral5 peer_scatter_active_p2p: %s", cudaGetErrorString(e));
}

}  // namespace basalt::models::mistral5
