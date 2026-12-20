// src/core/expert_tier_unpermute.cu - GPU inverse of mxfp4_permute_down_colmajor: restores row-major block_mxfp4
// W_down matrices when transferring sparse column-major RAM experts to VRAM.
//
// Transposes through shared memory in tiles of 64 rows x 16 groups (17,408 B SMEM) so both the column-major reads
// from src and the row-major writes to dst are fully coalesced (avoiding 32x write amplification on 1-byte strided
// stores).
#include "basalt/core/expert_tier.hpp"

#include <cstdint>

namespace basalt::core {
namespace {

constexpr int kTileRows = 64;
constexpr int kTileGroups = 16;
constexpr int kTileRowStride = kTileGroups * 17;   // 272 bytes (multiple of 16)
constexpr int kTileBytes = kTileRows * kTileRowStride;

__device__ __forceinline__ void unpermute_tile_to_smem(const uint8_t* __restrict__ src, uint8_t* __restrict__ smem,
                                                       int n_embd, int cg0, int tg, int ch, int tid_block,
                                                       int n_threads) {
    const size_t col_stride = (size_t) (n_embd >> 1);
    const int total = tg * kTileRows;
    for (int wi = tid_block; wi < total; wi += n_threads) {
        const int tid = wi & 63;   // row within chunk [0..63]
        const int gl = wi >> 6;    // group within tile [0..tg-1]
        const int cg = cg0 + gl;
        const int r = ch * kTileRows + tid;
        const uint8_t* g = src + (size_t) cg * ((size_t) n_embd * 17u);
        const uint8_t* cols = g + (size_t) n_embd;
        uint8_t* out = smem + (size_t) tid * (size_t) kTileRowStride + (size_t) gl * 17u;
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
}

__device__ __forceinline__ void store_tile_from_smem(const uint8_t* __restrict__ smem, uint8_t* __restrict__ dst,
                                                     int n_groups, int cg0, int tg, int ch, int tid_block,
                                                     int n_threads) {
    const size_t row_stride = (size_t) n_groups * 17u;
    const size_t cg_off = (size_t) cg0 * 17u;
    const int tg_bytes = tg * 17;
    const int warp_id = tid_block >> 5;
    const int lane = tid_block & 31;
    const int n_warps = n_threads >> 5;
    const bool aligned4 = ((row_stride & 3u) == 0u) && ((cg_off & 3u) == 0u) && ((tg_bytes & 3) == 0) &&
                          ((((uintptr_t) dst) & 3u) == 0u);
    if (aligned4) {
        const int words_per_row = tg_bytes >> 2;
        for (int rl = warp_id; rl < kTileRows; rl += n_warps) {
            const int r = ch * kTileRows + rl;
            const uint32_t* s4 = (const uint32_t*) (smem + (size_t) rl * (size_t) kTileRowStride);
            uint32_t* d4 = (uint32_t*) (dst + (size_t) r * row_stride + cg_off);
            for (int wc = lane; wc < words_per_row; wc += 32) d4[wc] = s4[wc];
        }
    } else {
        for (int rl = warp_id; rl < kTileRows; rl += n_warps) {
            const int r = ch * kTileRows + rl;
            const uint8_t* sb = smem + (size_t) rl * (size_t) kTileRowStride;
            uint8_t* db = dst + (size_t) r * row_stride + cg_off;
            for (int bc = lane; bc < tg_bytes; bc += 32) db[bc] = sb[bc];
        }
    }
}

__global__ void unpermute_mxfp4_down_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                                            int n_embd, int n_groups) {
    __shared__ alignas(16) uint8_t smem[kTileBytes];
    const int cg0 = (int) blockIdx.x * kTileGroups;
    const int tg = (cg0 + kTileGroups <= n_groups) ? kTileGroups : (n_groups - cg0);
    const int ch = (int) blockIdx.y;
    unpermute_tile_to_smem(src, smem, n_embd, cg0, tg, ch, (int) threadIdx.x, (int) blockDim.x);
    __syncthreads();
    store_tile_from_smem(smem, dst, n_groups, cg0, tg, ch, (int) threadIdx.x, (int) blockDim.x);
}

__global__ void copy_u4_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n_vec) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_vec) dst[i] = src[i];
}

__global__ void unpermute_mxfp4_down_batch_inplace_kernel(uint8_t* __restrict__ down_base, size_t slot_stride,
                                                          int n_experts, uint8_t* __restrict__ scratch_dev,
                                                          int n_embd, int n_groups) {
    __shared__ alignas(16) uint8_t smem[kTileBytes];
    const size_t down_bytes = (size_t) n_embd * (size_t) n_groups * 17u;
    const size_t n_vec = down_bytes / 16u;
    const int n_chunks = n_embd / kTileRows;
    uint8_t* __restrict__ scr = scratch_dev + (size_t) blockIdx.x * down_bytes;
    for (int e = (int) blockIdx.x; e < n_experts; e += (int) gridDim.x) {
        uint8_t* __restrict__ dst = down_base + (size_t) e * slot_stride;
        for (int ch = 0; ch < n_chunks; ++ch) {
            for (int cg0 = 0; cg0 < n_groups; cg0 += kTileGroups) {
                const int tg = (cg0 + kTileGroups <= n_groups) ? kTileGroups : (n_groups - cg0);
                unpermute_tile_to_smem(dst, smem, n_embd, cg0, tg, ch, (int) threadIdx.x, (int) blockDim.x);
                __syncthreads();
                store_tile_from_smem(smem, scr, n_groups, cg0, tg, ch, (int) threadIdx.x, (int) blockDim.x);
                __syncthreads();
            }
        }
        uint4* __restrict__ d4 = (uint4*) dst;
        const uint4* __restrict__ s4 = (const uint4*) scr;
        for (size_t vi = (size_t) threadIdx.x; vi < n_vec; vi += (size_t) blockDim.x) d4[vi] = s4[vi];
        __syncthreads();
    }
}

}  // namespace

void unpermute_mxfp4_down_gpu(const uint8_t* src_colmajor, uint8_t* dst_rowmajor, int n_embd, int n_ff,
                              cudaStream_t stream) {
    if (!src_colmajor || !dst_rowmajor || n_embd <= 0 || n_ff <= 0) return;
    const int n_groups = n_ff / 32;
    const int n_chunks = n_embd / kTileRows;
    const int n_gtiles = (n_groups + kTileGroups - 1) / kTileGroups;
    const dim3 grid((unsigned int) n_gtiles, (unsigned int) n_chunks, 1u);
    unpermute_mxfp4_down_kernel<<<grid, 256u, 0, stream>>>(src_colmajor, dst_rowmajor, n_embd, n_groups);
}

void unpermute_mxfp4_down_inplace_gpu(uint8_t* down_dev, uint8_t* scratch_dev, int n_embd, int n_ff,
                                      cudaStream_t stream) {
    if (!down_dev || !scratch_dev || n_embd <= 0 || n_ff <= 0) return;
    unpermute_mxfp4_down_gpu(down_dev, scratch_dev, n_embd, n_ff, stream);
    const size_t bytes = (size_t) n_embd * (size_t) (n_ff / 32) * 17u;
    const size_t n_vec = bytes / 16u;
    const unsigned int threads = 256u;
    const unsigned int blocks = (unsigned int) ((n_vec + threads - 1u) / threads);
    copy_u4_kernel<<<blocks, threads, 0, stream>>>((const uint4*) scratch_dev, (uint4*) down_dev, n_vec);
}

void unpermute_mxfp4_down_batch_inplace_gpu(uint8_t* down_base, size_t slot_stride, int n_experts,
                                            uint8_t* scratch_dev, int scratch_slots, int n_embd, int n_ff,
                                            cudaStream_t stream) {
    if (!down_base || !scratch_dev || n_experts <= 0 || scratch_slots <= 0 || n_embd <= 0 || n_ff <= 0) return;
    const int n_groups = n_ff / 32;
    const int blocks = n_experts < scratch_slots ? n_experts : scratch_slots;
    unpermute_mxfp4_down_batch_inplace_kernel<<<(unsigned int) blocks, 256u, 0, stream>>>(
        down_base, slot_stride, n_experts, scratch_dev, n_embd, n_groups);
}

}  // namespace basalt::core
