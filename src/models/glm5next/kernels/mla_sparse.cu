// src/models/glm5next/kernels/mla_sparse.cu - see mla_sparse.hpp: nope sparse-MQA attention.
//
// The chunked scoring, softmax and weighted sum come from the shared basalt/kernels/mqa_chunk.cuh stage (the same one
// DeepSeek-V4.1 and Hy3 use) - latent width 512, one block per (chunk of 64 cells, group of 16 heads, token), with the
// Rope template set to 0 so the nope model skips every rotary term and the row type is fp32. The window half of that
// stage is unused here: GLM has no sliding-window ring, all attended cells come from one latent cache gathered by ids.
// The merge of the per-chunk (max, sum-of-weights, weighted-latent) partials is written here directly (it is short) with
// no attention sink and no inverse RoPE, matching the chunk stage's partials so the double-precision reference agrees.
#include "models/glm5next/kernels/mla_sparse.hpp"

#include "basalt/kernels/mma_f16.cuh"
#include "basalt/kernels/mqa_chunk.cuh"
#include <cuda_fp16.h>

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::glm5next {
namespace {

namespace mqa = basalt::kernels::mqa;

// mqa::chunk takes 8 or 16 heads a block with the same bits per head: 16, as deepseek41 and hy4flash run it, reads a
// chunk's rows once for twice the heads; 8 for a head count 16 does not divide.

// The fp32 latent row: 512 contiguous floats, key == value, no rope half, no scales.
struct RowF32 {
    using Raw4 = float4;
    using Raw2 = float2;
    using Scales = mqa::NoScales;
    static constexpr int kRowBytes = mqa::kLatent * 4;
    static __device__ __forceinline__ Scales scales(const uint8_t*) { return {}; }
    static __device__ __forceinline__ Raw4 load4(const uint8_t* r, int i) { return reinterpret_cast<const float4*>(r)[i]; }
    static __device__ __forceinline__ Raw2 load2(const uint8_t* r, int i) { return reinterpret_cast<const float2*>(r)[i]; }
    static __device__ __forceinline__ void cvt4(const float4& v, float k[4]) { k[0] = v.x; k[1] = v.y; k[2] = v.z; k[3] = v.w; }
    static __device__ __forceinline__ void cvt4(const Raw4& v, const Scales&, int, float k[4]) { cvt4(v, k); }
    static __device__ __forceinline__ void cvt2(const Raw2& v, float k[2]) { k[0] = v.x; k[1] = v.y; }
};

// One block per (chunk of cells, group of HB heads, token). All chunks gather from the one latent cache by ids.
template <int kHeadsPerBlock>
__global__ void __launch_bounds__(mqa::kThreads) mla_partial_kernel(const float* __restrict__ q_abs,
                                                                    const float* __restrict__ latent,
                                                                    const int32_t* __restrict__ ids,
                                                                    const int32_t* __restrict__ cache_len, float scale,
                                                                    int n_head, int n_sel, int n_chunks, float* o_part,
                                                                    float* ml) {
    const int slot = blockIdx.x;
    const int c = slot;
    const int head0 = blockIdx.y * kHeadsPerBlock;
    const int t = blockIdx.z;
    const int tid = threadIdx.x;

    __shared__ float4 qs[kHeadsPerBlock * mqa::kLatent / 4];
    __shared__ float sc[kHeadsPerBlock][mqa::kChunk];
    __shared__ int rowid[mqa::kChunk];

    int r = -1;
    if (tid < mqa::kChunk) {
        const int j = c * mqa::kChunk + tid;
        if (j < n_sel) {
            const int id = ids[(size_t) t * n_sel + j];
            if (id >= 0 && id < cache_len[t]) r = id;
        }
        rowid[tid] = r;
    }
    const bool any = __syncthreads_or(tid < mqa::kChunk && r >= 0);
    float* mlp0 = ml + (((size_t) t * n_head + head0) * n_chunks + slot) * 2;
    if (!any) {
        if (tid < kHeadsPerBlock) {
            float* m = mlp0 + (size_t) tid * n_chunks * 2;
            m[0] = -INFINITY;
            m[1] = 0.f;
        }
        return;
    }

    const float4* qg = reinterpret_cast<const float4*>(q_abs + ((size_t) t * n_head + head0) * mqa::kLatent);
    for (int i = tid; i < kHeadsPerBlock * mqa::kLatent / 4; i += mqa::kThreads) qs[i] = qg[i];
    __syncthreads();

    float* o0 = o_part + (((size_t) t * n_head + head0) * n_chunks + slot) * mqa::kLatent;
    mqa::chunk<RowF32, RowF32, kHeadsPerBlock, 0>(false, reinterpret_cast<const uint8_t*>(latent), scale, qs, sc, rowid, mlp0,
                                                  (size_t) n_chunks * 2, o0, (size_t) n_chunks * mqa::kLatent);
}

// Merge one head's chunks into its weighted latent (no sink, no rope). Thread tid takes latent values 2*tid, 2*tid+1.
__global__ void __launch_bounds__(mqa::kLatent / 2) mla_merge_kernel(const float* __restrict__ o_part,
                                                                     const float* __restrict__ ml, int n_chunks,
                                                                     int n_head, float* __restrict__ out) {
    const int h = blockIdx.x, t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t head = (size_t) t * n_head + h;
    const float* mlp = ml + head * n_chunks * 2;
    const float* op = o_part + head * n_chunks * mqa::kLatent;

    float M = -INFINITY;
    for (int c = 0; c < n_chunks; ++c) M = fmaxf(M, mlp[2 * c]);
    float denom = 0.f, acc0 = 0.f, acc1 = 0.f;
    for (int c = 0; c < n_chunks; ++c) {
        const float m = mlp[2 * c];
        if (m == -INFINITY) continue;
        const float e = expf(m - M);
        denom = fmaf(mlp[2 * c + 1], e, denom);
        const float2 v = *reinterpret_cast<const float2*>(op + (size_t) c * mqa::kLatent + 2 * tid);
        acc0 = fmaf(v.x, e, acc0);
        acc1 = fmaf(v.y, e, acc1);
    }
    const float inv = denom > 0.f ? 1.0f / denom : 0.f;
    reinterpret_cast<float2*>(out + head * mqa::kLatent)[tid] = make_float2(acc0 * inv, acc1 * inv);
}


#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
namespace mma_f16 = basalt::kernels::mma_f16;

constexpr int kMmaG = 2;       // M = 32 heads per block
constexpr int kMmaCells = 32;  // keys per shared-memory tile
constexpr int kMmaLd = 520;    // 512 + 8 halfs (16-byte aligned, bank-conflict free)
constexpr int kMmaPLd = 40;    // 32 + 8 halfs

constexpr size_t mla_mma512_smem() {
    constexpr int M = 16 * kMmaG;
    return (size_t) (M * kMmaLd + kMmaCells * kMmaLd + M * kMmaPLd) * sizeof(uint16_t)
         + (size_t) (2 * M * kMmaCells + 2 * M) * sizeof(float);
}

__device__ __forceinline__ float mma_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float mma_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ uint32_t f32x2_to_h2_clamped(float a, float b) {
    const __half ha = mma_f16::f32_to_h_clamped(a);
    const __half hb = mma_f16::f32_to_h_clamped(b);
    return (uint32_t) __half_as_ushort(ha) | ((uint32_t) __half_as_ushort(hb) << 16);
}

__device__ __forceinline__ uint4 fetch_f32_row8_as_h16(const float* __restrict__ latent, size_t cell, int ch) {
    const float4* row = reinterpret_cast<const float4*>(latent + cell * 512 + ch * 8);
    const float4 v0 = row[0];
    const float4 v1 = row[1];
    return make_uint4(f32x2_to_h2_clamped(v0.x, v0.y), f32x2_to_h2_clamped(v0.z, v0.w),
                      f32x2_to_h2_clamped(v1.x, v1.y), f32x2_to_h2_clamped(v1.z, v1.w));
}

// One block (256 threads, 8 warps) per (32-head tile, token): FP16 Tensor-Core sparse MLA attention (nope, D = 512).
// Q: [T, n_head, 512] FP32, K = V = latent: [context, 512] FP32, out: [T, n_head, 512] FP32.
__global__ void __launch_bounds__(256) mla_sparse_mma512_kernel(
    const float* __restrict__ q_abs, const float* __restrict__ latent,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ cache_len,
    float scale, int n_head, int n_sel, float* __restrict__ out) {
    extern __shared__ __align__(16) unsigned char smraw[];
    constexpr int W = 512, D = 512, M = 16 * kMmaG;
    uint16_t* qh = (uint16_t*) smraw;
    uint16_t* ks = qh + M * kMmaLd;
    uint16_t* ph = ks + kMmaCells * kMmaLd;
    float* sp = (float*) (ph + M * kMmaPLd);   // [2][M][32]
    float* alpha_s = sp + 2 * M * 32;
    float* l_s = alpha_s + M;

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int h0 = blockIdx.x * M;
    const int t = blockIdx.y;
    const int clen = cache_len[t];

    // Load Q[t, h0..h0+M-1, 0..511] * scale -> FP16 shared memory (vectorized float4 -> 2x uint32)
    for (int i = tid; i < M * (D / 4); i += 256) {
        const int h = i / (D / 4), e4 = i - h * (D / 4);
        const int gh = h0 + h;
        uint2 u = make_uint2(0, 0);
        if (gh < n_head) {
            const float4 qv = reinterpret_cast<const float4*>(q_abs + ((size_t) t * n_head + gh) * D)[e4];
            u.x = f32x2_to_h2_clamped(qv.x * scale, qv.y * scale);
            u.y = f32x2_to_h2_clamped(qv.z * scale, qv.w * scale);
        }
        *reinterpret_cast<uint2*>(qh + h * kMmaLd + e4 * 4) = u;
    }

    float m[2 * kMmaG], l[2 * kMmaG];
#pragma unroll
    for (int hh = 0; hh < 2 * kMmaG; ++hh) {
        m[hh] = -INFINITY;
        l[hh] = 0.0f;
    }
    if (tid < M) l_s[tid] = 0.0f;

    float acc[8 * kMmaG][4];
#pragma unroll
    for (int j = 0; j < 8 * kMmaG; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    const int id = lane >> 3, r8 = lane & 7, rg = w % kMmaG, dq = w / kMmaG;
    const int kh = (w / kMmaG) & 1, cp = w / (2 * kMmaG);
    const int32_t* sel = ids + (size_t) t * n_sel;

    // 32 cells * (512 / 8) chunks / 256 threads = 8 chunks per thread
    constexpr int kPer = kMmaCells * (D / 8) / 256;
    uint4 pre[kPer];
    auto fetch = [&](int j0) {
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            const int i = tid + k * 256, c = i / (D / 8), ch = i - c * (D / 8);
            const int32_t cell = (j0 + c < n_sel) ? sel[j0 + c] : -1;
            pre[k] = (cell >= 0 && cell < clen) ? fetch_f32_row8_as_h16(latent, (size_t) cell, ch)
                                                : make_uint4(0, 0, 0, 0);
        }
    };

    auto tile_mask = [&](int j0) -> uint32_t {
        const int j = j0 + lane;
        const int32_t cell = (j < n_sel) ? sel[j] : -1;
        return __ballot_sync(0xffffffffu, cell >= 0 && cell < clen);
    };

    // Find first non-empty tile
    int j0 = 0;
    uint32_t vmask = 0;
    while (j0 < n_sel) {
        vmask = tile_mask(j0);
        if (vmask) break;
        j0 += kMmaCells;
    }
    if (j0 < n_sel) fetch(j0);

    while (j0 < n_sel) {
        // Find next non-empty tile
        int jnext = j0 + kMmaCells;
        uint32_t nmask = 0;
        while (jnext < n_sel) {
            nmask = tile_mask(jnext);
            if (nmask) break;
            jnext += kMmaCells;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            const int i = tid + k * 256, c = i / (D / 8), ch = i - c * (D / 8);
            *reinterpret_cast<uint4*>(ks + c * kMmaLd + ch * 8) = pre[k];
        }
        __syncthreads();
        if (jnext < n_sel) fetch(jnext);

        {   // S = Q K^T over D = 512 (16 k-steps of 16 per kh half = 8 pairs of 32)
            float c[kMmaG][4];
#pragma unroll
            for (int nt = 0; nt < kMmaG; ++nt) c[nt][0] = c[nt][1] = c[nt][2] = c[nt][3] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int kb = (kh * 16 + kk * 2) * 16;
                uint32_t b[kMmaG][4];
#pragma unroll
                for (int nt = 0; nt < kMmaG; ++nt)
                    mma_f16::ldsm4(b[nt], ks + ((cp * kMmaG + nt) * 8 + r8) * kMmaLd + kb + id * 8);
#pragma unroll
                for (int s2 = 0; s2 < 2; ++s2) {
                    const int kd = kb + s2 * 16;
                    uint32_t ah[4];
                    mma_f16::ldsm4(ah, qh + (rg * 16 + (id & 1) * 8 + r8) * kMmaLd + kd + (id >> 1) * 8);
#pragma unroll
                    for (int nt = 0; nt < kMmaG; ++nt)
                        mma_f16::mma16816h(c[nt], ah, b[nt][2 * s2], b[nt][2 * s2 + 1]);
                }
            }
            const int row = rg * 16 + (lane >> 2);
#pragma unroll
            for (int nt = 0; nt < kMmaG; ++nt) {
                const int col = (cp * kMmaG + nt) * 8 + (lane & 3) * 2;
                sp[(kh * M + row) * 32 + col] = c[nt][0];
                sp[(kh * M + row) * 32 + col + 1] = c[nt][1];
                sp[(kh * M + row + 8) * 32 + col] = c[nt][2];
                sp[(kh * M + row + 8) * 32 + col + 1] = c[nt][3];
            }
        }
        __syncthreads();

        // Online softmax: 1 lane per key in the 32-key tile
#pragma unroll
        for (int hh = 0; hh < 2 * kMmaG; ++hh) {
            const int h = w * 2 * kMmaG + hh;
            const bool valid = ((vmask >> lane) & 1u) != 0;
            const float sc = valid ? sp[h * 32 + lane] + sp[(M + h) * 32 + lane] : -INFINITY;
            const float mx = mma_warp_max(sc);
            const float nm = fmaxf(m[hh], mx);
            const float alpha = (nm > -INFINITY && m[hh] > -INFINITY) ? expf(m[hh] - nm) : 0.0f;
            const float pr = (valid && nm > -INFINITY) ? expf(sc - nm) : 0.0f;
            const float sum = mma_warp_sum(pr);
            l[hh] = l[hh] * alpha + sum;
            m[hh] = nm;
            ph[h * kMmaPLd + lane] = __half_as_ushort(__float2half_rn(pr));
            if (lane == 0) {
                alpha_s[h] = alpha;
                l_s[h] = l[hh];
            }
        }
        __syncthreads();

        // O = O * alpha + P V (V is ks[:, 0..511])
        {
            const float a0 = alpha_s[rg * 16 + (lane >> 2)], a1 = alpha_s[rg * 16 + (lane >> 2) + 8];
#pragma unroll
            for (int j = 0; j < 8 * kMmaG; ++j) {
                acc[j][0] *= a0; acc[j][1] *= a0;
                acc[j][2] *= a1; acc[j][3] *= a1;
            }
#pragma unroll
            for (int s2 = 0; s2 < 2; ++s2) {
                uint32_t ah[4];
                mma_f16::ldsm4(ah, ph + (rg * 16 + (id & 1) * 8 + r8) * kMmaPLd + s2 * 16 + (id >> 1) * 8);
#pragma unroll
                for (int jj = 0; jj < 4 * kMmaG; ++jj) {
                    uint32_t b[4];
                    mma_f16::ldsm4t(b, ks + (s2 * 16 + (id & 1) * 8 + r8) * kMmaLd + dq * (W / (2 * kMmaG)) + jj * 16 +
                                       (id >> 1) * 8);
                    mma_f16::mma16816h(acc[2 * jj], ah, b[0], b[1]);
                    mma_f16::mma16816h(acc[2 * jj + 1], ah, b[2], b[3]);
                }
            }
        }
        j0 = jnext;
        vmask = nmask;
    }

    __syncthreads();
    const int row = rg * 16 + (lane >> 2);
    const int g0 = h0 + row, g1 = h0 + row + 8;
    const float i0 = l_s[row] > 0.0f ? 1.0f / l_s[row] : 0.0f;
    const float i1 = l_s[row + 8] > 0.0f ? 1.0f / l_s[row + 8] : 0.0f;
#pragma unroll
    for (int j = 0; j < 8 * kMmaG; ++j) {
        const int d = dq * (W / (2 * kMmaG)) + j * 8 + (lane & 3) * 2;
        if (g0 < n_head) {
            float* o0 = out + ((size_t) t * n_head + g0) * W + d;
            o0[0] = acc[j][0] * i0;
            o0[1] = acc[j][1] * i0;
        }
        if (g1 < n_head) {
            float* o1 = out + ((size_t) t * n_head + g1) * W + d;
            o1[0] = acc[j][2] * i1;
            o1[1] = acc[j][3] * i1;
        }
    }
}
#endif

}  // namespace

size_t mla_sparse_workspace_floats(int n_tokens, int n_head, int n_sel) {
    const size_t n_chunks = (size_t) (n_sel + mqa::kChunk - 1) / mqa::kChunk;
    return (size_t) n_tokens * n_head * n_chunks * (mqa::kLatent + 2);
}

void mla_sparse(const float* q_abs, const float* latent, const int32_t* ids, const int32_t* cache_len, float* out,
                float scale, int n_tokens, int n_head, int n_sel, float* workspace, cudaStream_t stream) {
    if (n_tokens <= 0 || n_head <= 0 || n_sel <= 0 || n_head % 8 != 0) return;
    if (n_tokens >= 16 && (n_head % (16 * kMmaG)) == 0) {
        static bool smem_ok = false;
        const size_t smem = mla_mma512_smem();
        if (!smem_ok) {
            smem_ok = cudaFuncSetAttribute(mla_sparse_mma512_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem) == cudaSuccess;
            if (!smem_ok) (void) cudaGetLastError();
        }
        if (smem_ok) {
            mla_sparse_mma512_kernel<<<dim3((unsigned) (n_head / (16 * kMmaG)), (unsigned) n_tokens), 256, smem, stream>>>(
                q_abs, latent, ids, cache_len, scale, n_head, n_sel, out);
            return;
        }
    }
    const int n_chunks = (n_sel + mqa::kChunk - 1) / mqa::kChunk;
    float* o_part = workspace;
    float* ml = workspace + (size_t) n_tokens * n_head * n_chunks * mqa::kLatent;
    if (n_head % 16 == 0)
        mla_partial_kernel<16><<<dim3(n_chunks, n_head / 16, n_tokens), mqa::kThreads, 0, stream>>>(
            q_abs, latent, ids, cache_len, scale, n_head, n_sel, n_chunks, o_part, ml);
    else
        mla_partial_kernel<8><<<dim3(n_chunks, n_head / 8, n_tokens), mqa::kThreads, 0, stream>>>(
            q_abs, latent, ids, cache_len, scale, n_head, n_sel, n_chunks, o_part, ml);
    mla_merge_kernel<<<dim3(n_head, n_tokens), mqa::kLatent / 2, 0, stream>>>(o_part, ml, n_chunks, n_head, out);
}

}  // namespace basalt::models::glm5next
