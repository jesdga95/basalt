// src/models/deepseek41/proj_edit.cu - the --proj-edit subtraction on the device: one block per row, the block's
// threads taking the row's dot products with the edit's basis directions (warp shuffle, then the eight warps' partial
// sums through shared memory), then the row's values written back in place. No host sync, so the launch is
// CUDA-graph safe; reads along d are coalesced.
#include "models/deepseek41/proj_edit.hpp"

#include <cuda_runtime.h>

namespace basalt::models::deepseek41 {

namespace {

constexpr int kBlock = 256;   // eight full warps

__device__ void proj_edit_stage(float* y, const float* q_basis, int n_embd, int rank, float scale, int row_idx,
                                int tid) {
    float* row = y + (size_t) row_idx * (size_t) n_embd;
    // the eight warps' partial dot products, one column per basis direction (+1 padding avoids 16-bank conflicts)
    __shared__ float smem[8][kProjEditMaxRank + 1];
    const int lane = tid & 31, warp = tid >> 5;

    // dot_k = sum_d y[t, d] * Q(k, d), each warp over its share of d
    for (int k = 0; k < rank; ++k) {
        const float* b = q_basis + (size_t) k * (size_t) n_embd;
        float acc = 0.0f;
        for (int d = tid; d < n_embd; d += kBlock) acc += row[d] * b[d];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) smem[warp][k] = acc;
    }
    __syncthreads();
    // the row's dot products: thread k sums the eight warps' partials of direction k (only thread k touches column
    // k, so writing the sum back into column 0 races nothing)
    if (tid < rank) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += smem[w][tid];
        smem[0][tid] = s;
    }
    __syncthreads();

    // y[t, d] -= scale * sum_k dot_k * Q(k, d)
    for (int d = tid; d < n_embd; d += kBlock) {
        float corr = 0.0f;
        for (int k = 0; k < rank; ++k) corr += smem[0][k] * q_basis[(size_t) k * (size_t) n_embd + d];
        row[d] -= scale * corr;
    }
}

__global__ void proj_edit_kernel(float* y, const float* q_basis, int n_embd, int rank, float scale) {
    proj_edit_stage(y, q_basis, n_embd, rank, scale, (int) blockIdx.x, (int) threadIdx.x);
}

}  // namespace

void proj_edit_apply(float* y, const float* q_basis, int rows, int n_embd, int rank, float scale, void* stream) {
    if (!y || !q_basis || rows <= 0 || rank <= 0 || rank > kProjEditMaxRank || n_embd <= 0 || scale == 0.0f) return;
    proj_edit_kernel<<<rows, kBlock, 0, (cudaStream_t) stream>>>(y, q_basis, n_embd, rank, scale);
}

}  // namespace basalt::models::deepseek41
