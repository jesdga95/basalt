// src/models/mistral5/kernels/peer_read.cu - the rows of a prompt pass that a second card computed, handed over through pinned host memory.
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/throw.hpp"

#include <cuda_runtime.h>

namespace basalt::models::mistral5 {

namespace {

constexpr int kThreads = 256;

__global__ void __launch_bounds__(kThreads) copy_peer_read_rows_kernel(const float* __restrict__ src, const int32_t* __restrict__ ids_peer,
                                                                  int width, float* __restrict__ dst) {
    const int p = blockIdx.x;
    if (ids_peer[p] < 0) return;
    const float* s = src + (size_t) p * width;
    float* d = dst + (size_t) p * width;
    for (int i = threadIdx.x; i < width; i += kThreads) d[i] = s[i];
}

}  // namespace

void copy_peer_read_rows(const float* src, const int32_t* ids_peer, int pairs, int width, float* dst, void* stream) {
    if (pairs <= 0) return;
    copy_peer_read_rows_kernel<<<pairs, kThreads, 0, (cudaStream_t) stream>>>(src, ids_peer, width, dst);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) basalt::throw_runtime("mistral5 copy_peer_read_rows: %s", cudaGetErrorString(e));
}

}  // namespace basalt::models::mistral5
