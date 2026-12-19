// src/core/expert_tier_unpermute.cu - GPU inverse of mxfp4_permute_down_colmajor: restores row-major block_mxfp4
// W_down matrices when transferring sparse column-major RAM experts to VRAM.
#include "basalt/core/expert_tier.hpp"

#include <cstdint>

namespace basalt::core {
namespace {

__device__ __forceinline__ void unpermute_mxfp4_down_stage(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                                                           int n_embd, int n_groups, int cg, int ch, int tid) {
    const int r = ch * 64 + tid;
    if (r >= n_embd) return;
    const size_t col_stride = (size_t) (n_embd >> 1);
    const uint8_t* g = src + (size_t) cg * ((size_t) n_embd * 17u);
    const uint8_t* cols = g + (size_t) n_embd;
    uint8_t* out = dst + ((size_t) r * (size_t) n_groups + (size_t) cg) * 17u;
    out[0] = g[r];
    const size_t row_byte = (size_t) ch * 32u + (size_t) (tid & 31);
    const int shift = (tid >= 32) ? 4 : 0;
#pragma unroll
    for (int m = 0; m < 16; ++m) {
        const uint8_t b_lo = cols[(size_t) m * col_stride + row_byte];
        const uint8_t b_hi = cols[(size_t) (m + 16) * col_stride + row_byte];
        out[1 + m] = (uint8_t) (((b_lo >> shift) & 0x0Fu) | (((b_hi >> shift) & 0x0Fu) << 4));
    }
}

__global__ void unpermute_mxfp4_down_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                                            int n_embd, int n_groups) {
    unpermute_mxfp4_down_stage(src, dst, n_embd, n_groups, (int) blockIdx.x, (int) blockIdx.y, (int) threadIdx.x);
}

__device__ __forceinline__ void copy_u4_stage(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n_vec,
                                              size_t i) {
    if (i < n_vec) dst[i] = src[i];
}

__global__ void copy_u4_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n_vec) {
    copy_u4_stage(src, dst, n_vec, (size_t) blockIdx.x * blockDim.x + threadIdx.x);
}

}  // namespace

void unpermute_mxfp4_down_gpu(const uint8_t* src_colmajor, uint8_t* dst_rowmajor, int n_embd, int n_ff,
                              cudaStream_t stream) {
    if (!src_colmajor || !dst_rowmajor || n_embd <= 0 || n_ff <= 0) return;
    const int n_groups = n_ff / 32;
    const int n_chunks = n_embd / 64;
    const dim3 grid((unsigned int) n_groups, (unsigned int) n_chunks, 1u);
    const dim3 block(64u, 1u, 1u);
    unpermute_mxfp4_down_kernel<<<grid, block, 0, stream>>>(src_colmajor, dst_rowmajor, n_embd, n_groups);
}

void unpermute_mxfp4_down_inplace_gpu(uint8_t* down_dev, uint8_t* scratch_dev, int n_embd, int n_ff,
                                      cudaStream_t stream) {
    if (!down_dev || !scratch_dev || n_embd <= 0 || n_ff <= 0) return;
    const int n_groups = n_ff / 32;
    const int n_chunks = n_embd / 64;
    const dim3 grid((unsigned int) n_groups, (unsigned int) n_chunks, 1u);
    const dim3 block(64u, 1u, 1u);
    unpermute_mxfp4_down_kernel<<<grid, block, 0, stream>>>(down_dev, scratch_dev, n_embd, n_groups);
    const size_t bytes = (size_t) n_embd * (size_t) n_groups * 17u;
    const size_t n_vec = bytes / 16u;
    const unsigned int threads = 256u;
    const unsigned int blocks = (unsigned int) ((n_vec + threads - 1u) / threads);
    copy_u4_kernel<<<blocks, threads, 0, stream>>>((const uint4*) scratch_dev, (uint4*) down_dev, n_vec);
}

}  // namespace basalt::core
