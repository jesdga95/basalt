// src/models/mistral5/kernels/peer_ops.cu - restore peer expert rows before the usual slot-order sum.
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/throw.hpp"

#include <cuda_runtime.h>

namespace basalt::models::mistral5 {
namespace {

constexpr int kThreads = 256;

__global__ void __launch_bounds__(kThreads) peer_scatter_active_kernel(const float* __restrict__ peer,
                                                                       const int32_t* __restrict__ ids_peer, int width,
                                                                       float* __restrict__ ex_rows) {
    const int p = blockIdx.x;
    if (ids_peer[p] < 0) return;
    const size_t off = (size_t) p * width;
    for (int i = threadIdx.x; i < width; i += kThreads) ex_rows[off + i] = peer[off + i];
}

}  // namespace

void peer_scatter_active(const float* peer, const int32_t* ids_peer, int pairs, int width, float* ex_rows, void* stream) {
    if (pairs <= 0) return;
    peer_scatter_active_kernel<<<pairs, kThreads, 0, (cudaStream_t) stream>>>(peer, ids_peer, width, ex_rows);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) basalt::throw_runtime("mistral5 peer_scatter_active: %s", cudaGetErrorString(e));
}

}  // namespace basalt::models::mistral5
