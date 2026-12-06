// src/models/glm5next/kernels/latent_store.cu - see latent_store.hpp.
#include "models/glm5next/kernels/latent_store.hpp"

#include "models/glm5next/kernels/cache_rows.cuh"

#include <cuda_runtime.h>

namespace basalt::models::glm5next {
namespace {

constexpr int kWarps = 8;   // rows per block

__global__ void latent_store_q8_kernel(const float* __restrict__ src, uint8_t* __restrict__ rows, int64_t first_row,
                                       int n_rows, int d, int row_bytes) {
    const int row = blockIdx.x * kWarps + (threadIdx.x >> 5);
    if (row >= n_rows) return;   // the last block's idle warps must not write past the window's rows
    const int lane = threadIdx.x & 31;
    const float* s = src + (size_t) row * d;
    uint8_t* out = rows + (size_t) (first_row + row) * (size_t) row_bytes;
    for (int c = lane; c < d; c += 32) rows::put_q8(s[c], c, d, out);
}

}  // namespace

void latent_store_q8(const float* src, uint8_t* rows, int64_t first_row, int n_rows, int d, cudaStream_t stream) {
    if (n_rows <= 0 || d <= 0) return;
    const int blocks = (n_rows + kWarps - 1) / kWarps;
    latent_store_q8_kernel<<<blocks, kWarps * 32, 0, stream>>>(src, rows, first_row, n_rows, d, rows::row_bytes(d));
}

}  // namespace basalt::models::glm5next
