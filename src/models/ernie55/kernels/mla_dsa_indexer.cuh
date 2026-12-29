// src/models/ernie55/kernels/mla_dsa_indexer.cuh - the Lightning Indexer kernels of mla_dsa.cu: the indexer K
// element loader, the score kernels (pre-Ampere, tensor-core and generic) and the cached single-block select.
#pragma once

#include "mla_dsa_common.cuh"

#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::models::ernie55 {
namespace {

__device__ __forceinline__ float load_idx_k_elem(const uint8_t* cache, size_t cell, int d, int idx_dim, bool fp8) {
    if (!fp8) {
        const __half* src = reinterpret_cast<const __half*>(cache) + cell * (size_t) idx_dim;
        return __half2float(src[d]);
    }
    const uint8_t* row = cache + cell * (size_t) kIdxFp4RowBytes;
    const uint8_t byte = row[d >> 1];
    const uint8_t nib = (d & 1) ? (byte >> 4) : (byte & 0x0F);
    const uint8_t e = row[64 + (d >> 5)];
    const float sc = ldexpf(1.0f, (int) e - 127);
    return kE2M1[nib] * sc;
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
// Fast shared-Q, warp-per-key Lightning Indexer scorer for idx_dim == 128 && idx_heads <= 64 (pre-Ampere fallback).
__global__ void dsa_indexer_score_fast128_kernel(const float* __restrict__ iq, const float* __restrict__ iweights,
                                                 const uint8_t* __restrict__ idx_k_cache, const int32_t* __restrict__ pos,
                                                 int idx_heads, int top_k, int win_size, bool fp8,
                                                 float* __restrict__ scores_buf, int scores_stride) {
    constexpr int kDim = 128;
    bk::pdl_wait();
    const int t = blockIdx.y;
    const int p = pos[t];
    const int seq_len = p + 1;
    const int older_n = seq_len > win_size ? (seq_len - win_size) : 0;
    if (older_n <= top_k) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sq[64][kDim];
    __shared__ float sw[64];

    const float wscale = rsqrtf((float) (kDim * idx_heads));
    if (tid < idx_heads) sw[tid] = iweights[(size_t) t * idx_heads + tid] * wscale;

    const float* iq_t = iq + (size_t) t * idx_heads * kDim;
    const int total_q = idx_heads * kDim;
    for (int i = tid; i < total_q; i += blockDim.x) {
        sq[i >> 7][i & 127] = iq_t[i];
    }
    __syncthreads();

    float* out_s = scores_buf + (size_t) t * scores_stride;
    const int gw = blockIdx.x * 8 + wid;
    const int gstride = gridDim.x * 8;

    for (int j = gw; j < older_n; j += gstride) {
        float k0, k1, k2, k3;
        if (!fp8) {
            const __half* row = reinterpret_cast<const __half*>(idx_k_cache) + (size_t) j * kDim;
            k0 = __half2float(row[lane]);
            k1 = __half2float(row[lane + 32]);
            k2 = __half2float(row[lane + 64]);
            k3 = __half2float(row[lane + 96]);
        } else {
            const uint8_t* row = idx_k_cache + (size_t) j * (size_t) kIdxFp4RowBytes;
            const float sc0 = ldexpf(1.0f, (int) row[64] - 127);
            const float sc1 = ldexpf(1.0f, (int) row[65] - 127);
            const float sc2 = ldexpf(1.0f, (int) row[66] - 127);
            const float sc3 = ldexpf(1.0f, (int) row[67] - 127);
            const uint8_t b0 = row[lane >> 1];
            const uint8_t b1 = row[16 + (lane >> 1)];
            const uint8_t b2 = row[32 + (lane >> 1)];
            const uint8_t b3 = row[48 + (lane >> 1)];
            const bool hi = (lane & 1) != 0;
            k0 = kE2M1[hi ? (b0 >> 4) : (b0 & 0x0F)] * sc0;
            k1 = kE2M1[hi ? (b1 >> 4) : (b1 & 0x0F)] * sc1;
            k2 = kE2M1[hi ? (b2 >> 4) : (b2 & 0x0F)] * sc2;
            k3 = kE2M1[hi ? (b3 >> 4) : (b3 & 0x0F)] * sc3;
        }

        float total = 0.0f;
        for (int h = 0; h < idx_heads; ++h) {
            const float* qh = sq[h];
            float dot = fmaf(qh[lane], k0,
                        fmaf(qh[lane + 32], k1,
                        fmaf(qh[lane + 64], k2, qh[lane + 96] * k3)));
            dot = warp_sum(dot);
            if (dot > 0.0f) total = fmaf(dot, sw[h], total);
        }
        if (lane == 0) out_s[j] = total;
    }
}
#endif

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800

// Tensor-Core BF16 Lightning Indexer scorer for idx_dim == 128 && idx_heads <= 64 (CUDA-graph & PDL safe).
// MXFP4 E2M1 + UE8M0 index keys are bit-exact in BF16; two tokens share each 32-key tile in XOR-swizzled shared
// memory (41.5 KB total <= 48 KB default limit, 2 blocks/SM, zero opt-in attribute needed during graph capture).
constexpr int kIdxTcDim = 128;
constexpr int kIdxTcHeads = 64;
constexpr int kIdxTcTok = 2;
constexpr int kIdxTcRows = 32;
constexpr int kIdxTcThreads = 256;

__device__ __forceinline__ int swiz_idx128(int row, int col8) {
    return row * kIdxTcDim + ((col8 ^ (row & 7)) << 3);
}

__device__ __forceinline__ void ldsm4_idx(uint32_t d[4], const void* p) {
    const uint32_t a = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a));
}

__device__ __forceinline__ void mma16816_bf16(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 f8_to_bf16x8(const float k[8]) {
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(k[0], k[1]);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(k[2], k[3]);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(k[4], k[5]);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(k[6], k[7]);
    return make_uint4(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1),
                      *reinterpret_cast<const uint32_t*>(&b2), *reinterpret_cast<const uint32_t*>(&b3));
}

template <bool FP8>
__global__ void __launch_bounds__(kIdxTcThreads) dsa_indexer_score_tc128_kernel(
    const float* __restrict__ iq, const float* __restrict__ iweights, const uint8_t* __restrict__ idx_k_cache,
    const int32_t* __restrict__ pos, int n_tokens, int idx_heads, int top_k, int win_size,
    float* __restrict__ scores_buf, int scores_stride) {
    bk::pdl_wait();
    const int t0 = blockIdx.y * kIdxTcTok;
    const int nt = min(kIdxTcTok, n_tokens - t0);
    int older_t[kIdxTcTok];
    int max_older = 0;
#pragma unroll
    for (int u = 0; u < kIdxTcTok; ++u) {
        if (u < nt) {
            const int seq_len = pos[t0 + u] + 1;
            const int o = seq_len > win_size ? (seq_len - win_size) : 0;
            older_t[u] = o > top_k ? o : 0;
            if (older_t[u] > max_older) max_older = older_t[u];
        } else {
            older_t[u] = 0;
        }
    }
    if (max_older == 0 || (int) blockIdx.x * kIdxTcRows >= max_older) return;

    __shared__ __align__(128) uint16_t As[kIdxTcTok * kIdxTcHeads * kIdxTcDim];
    __shared__ __align__(128) uint16_t Bs[kIdxTcRows * kIdxTcDim];
    __shared__ float part[kIdxTcTok][4][kIdxTcRows];
    __shared__ float wsh[kIdxTcTok][kIdxTcHeads];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r8 = lane & 7;
    const int id = lane >> 3;
    const int tok = warp >> 2;
    const int hgrp = warp & 3;

    const float wscale = rsqrtf((float) (kIdxTcDim * idx_heads));
    if (tid < kIdxTcTok * kIdxTcHeads) {
        const int u = tid >> 6;
        const int h = tid & 63;
        wsh[u][h] = (u < nt && h < idx_heads && older_t[u] > 0)
                        ? (iweights[(size_t) (t0 + u) * idx_heads + h] * wscale)
                        : 0.0f;
    }

    // Load up to kIdxTcTok * 64 query heads into XOR-swizzled BF16 shared memory (8 floats -> uint4 per iter).
    constexpr int kQChunks = kIdxTcTok * kIdxTcHeads * (kIdxTcDim / 8);
    for (int i = tid; i < kQChunks; i += kIdxTcThreads) {
        const int r = i >> 4;
        const int col8 = i & 15;
        const int u = r >> 6;
        const int h = r & 63;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (u < nt && h < idx_heads && older_t[u] > 0) {
            const float* qp = iq + ((size_t) (t0 + u) * idx_heads + h) * kIdxTcDim + (col8 << 3);
            const float4 f0 = *reinterpret_cast<const float4*>(qp);
            const float4 f1 = *reinterpret_cast<const float4*>(qp + 4);
            const float qv[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
            v = f8_to_bf16x8(qv);
        }
        *reinterpret_cast<uint4*>(As + swiz_idx128(r, col8)) = v;
    }
    __syncthreads();

    const float w0 = wsh[tok][hgrp * 16 + (lane >> 2)];
    const float w1 = wsh[tok][hgrp * 16 + (lane >> 2) + 8];
    const int older_tok = older_t[tok];
    float* const out_tok = (tok < nt) ? (scores_buf + (size_t) (t0 + tok) * scores_stride) : nullptr;
    const int m_base = warp * 16;

    constexpr int kKChunks = kIdxTcRows * (kIdxTcDim / 8);   // 32 * 16 = 512 (2 chunks per thread)
    for (int base = (int) blockIdx.x * kIdxTcRows; base < max_older; base += (int) gridDim.x * kIdxTcRows) {
#pragma unroll
        for (int i = tid; i < kKChunks; i += kIdxTcThreads) {
            const int r = i >> 4;
            const int col8 = i & 15;
            const int j = base + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (j < max_older) {
                if constexpr (FP8) {
                    const uint8_t* row = idx_k_cache + (size_t) j * (size_t) kIdxFp4RowBytes;
                    const uint32_t w = *reinterpret_cast<const uint32_t*>(row + (col8 << 2));
                    const uint8_t e = row[64 + (col8 >> 2)];
                    const float sc = e ? __uint_as_float((uint32_t) e << 23) : __uint_as_float(0x00400000u);
                    float kv[8];
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint32_t b = (w >> (q * 8)) & 0xffu;
                        kv[2 * q] = kE2M1[b & 0x0fu] * sc;
                        kv[2 * q + 1] = kE2M1[b >> 4] * sc;
                    }
                    v = f8_to_bf16x8(kv);
                } else {
                    const __half2* hp =
                        reinterpret_cast<const __half2*>(reinterpret_cast<const __half*>(idx_k_cache) + (size_t) j * kIdxTcDim) +
                        (col8 << 2);
                    float kv[8];
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 f = __half22float2(hp[q]);
                        kv[2 * q] = f.x;
                        kv[2 * q + 1] = f.y;
                    }
                    v = f8_to_bf16x8(kv);
                }
            }
            *reinterpret_cast<uint4*>(Bs + swiz_idx128(r, col8)) = v;
        }
        __syncthreads();

        float acc[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;

#pragma unroll
        for (int k0 = 0; k0 < kIdxTcDim; k0 += 16) {
            uint32_t a[4];
            ldsm4_idx(a, As + swiz_idx128(m_base + (id & 1) * 8 + r8, (k0 >> 3) + (id >> 1)));
#pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
                uint32_t b[4];
                ldsm4_idx(b, Bs + swiz_idx128(nb * 16 + (id >> 1) * 8 + r8, (k0 >> 3) + (id & 1)));
                mma16816_bf16(acc[2 * nb], a, b[0], b[1]);
                mma16816_bf16(acc[2 * nb + 1], a, b[2], b[3]);
            }
        }

        // In-register ReLU * w reduction across this warp's 16 heads for all 32 keys.
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            float se = fmaxf(acc[n][0], 0.0f) * w0 + fmaxf(acc[n][2], 0.0f) * w1;
            float so = fmaxf(acc[n][1], 0.0f) * w0 + fmaxf(acc[n][3], 0.0f) * w1;
            se += __shfl_xor_sync(0xffffffffu, se, 16);
            so += __shfl_xor_sync(0xffffffffu, so, 16);
            se += __shfl_xor_sync(0xffffffffu, se, 8);
            so += __shfl_xor_sync(0xffffffffu, so, 8);
            se += __shfl_xor_sync(0xffffffffu, se, 4);
            so += __shfl_xor_sync(0xffffffffu, so, 4);
            if (lane < 4) {
                part[tok][hgrp][n * 8 + lane * 2] = se;
                part[tok][hgrp][n * 8 + lane * 2 + 1] = so;
            }
        }
        __syncthreads();

        // Coalesced 32-lane global write of all 32 keys per token.
        if (hgrp == 0 && out_tok != nullptr) {
            const int j = base + lane;
            if (j < older_tok) {
                out_tok[j] = part[tok][0][lane] + part[tok][1][lane] + part[tok][2][lane] + part[tok][3][lane];
            }
        }
        __syncthreads();
    }
}

#endif  // __CUDA_ARCH__ >= 800

// Multi-block single-pass scorer across all SMs: computes score_pos(j) once into scores_buf[t * stride + j]
// whenever older_n > top_k (zero work on fast path older_n <= top_k).
__global__ void dsa_indexer_score_kernel(const float* __restrict__ iq, const float* __restrict__ iweights,
                                         const uint8_t* __restrict__ idx_k_cache, const int32_t* __restrict__ pos,
                                         int idx_heads, int idx_dim, int top_k, int win_size, bool fp8,
                                         float* __restrict__ scores_buf, int scores_stride) {
    const int t = blockIdx.y;
    const int p = pos[t];
    const int seq_len = p + 1;
    const int older_n = seq_len > win_size ? (seq_len - win_size) : 0;
    if (older_n <= top_k) return;

    __shared__ float sw[64];
    const float wscale = rsqrtf((float) (idx_dim * idx_heads));
    if (threadIdx.x < idx_heads) sw[threadIdx.x] = iweights[(size_t) t * idx_heads + threadIdx.x] * wscale;
    __syncthreads();

    const float* iq_t = iq + (size_t) t * idx_heads * idx_dim;
    float* out_s = scores_buf + (size_t) t * scores_stride;
    const int step = gridDim.x * blockDim.x;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < older_n; j += step) {
        float k_reg[128];
        for (int d = 0; d < idx_dim; ++d) k_reg[d] = load_idx_k_elem(idx_k_cache, (size_t) j, d, idx_dim, fp8);
        float total = 0.0f;
        for (int h = 0; h < idx_heads; ++h) {
            const float* qh = iq_t + (size_t) h * idx_dim;
            float dot = 0.0f;
            for (int d = 0; d < idx_dim; ++d) dot += qh[d] * k_reg[d];
            if (dot > 0.0f) total += dot * sw[h];
        }
        out_s[j] = total;
    }
}

__device__ __forceinline__ uint32_t fp32_to_ordered(float f) {
    uint32_t u = __float_as_uint(f);
    if (u == 0x80000000u) u = 0u;   // normalize -0.0f -> +0.0f
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Fast exact single-block top-K selection (prefill & fallback when sel_ws == nullptr): 1024 threads, 3-pass
// 11+11+10-bit order-preserving radix histogram with coalesced float4 loads and warp-aggregated shared atomics,
// followed by deterministic index-order compaction (strictly-greater first, then lowest-index ties).
constexpr int kSelSingleThreads = 1024;

__global__ void __launch_bounds__(kSelSingleThreads) dsa_indexer_select_cached_kernel(
    const float* __restrict__ scores_buf, int scores_stride, const int32_t* __restrict__ pos, int top_k, int win_size,
    int32_t* __restrict__ out_idx) {
    bk::pdl_wait();
    const int t = blockIdx.x;
    const int tid = threadIdx.x;   // 0..1023
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int width = top_k + win_size;
    int32_t* dst = out_idx + (size_t) t * width;
    const int p = pos[t];
    const int seq_len = p + 1;
    const int older_n = seq_len > win_size ? (seq_len - win_size) : 0;
    const int swa_n = seq_len < win_size ? seq_len : win_size;
    const int keep_k = older_n < top_k ? older_n : top_k;

    if (older_n <= top_k) {
        for (int i = tid; i < width; i += kSelSingleThreads) {
            if (i < seq_len) dst[i] = i;
            else dst[i] = -1;
        }
        return;
    }

    const float* sc_row = scores_buf + (size_t) t * scores_stride;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(sc_row) & 15u) == 0u);
    const int n4 = aligned4 ? (older_n >> 2) : 0;
    const int tail0 = n4 << 2;

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int s_gt_count;
    __shared__ int s_done;
    __shared__ int s_gt_pos;
    __shared__ int s_eq_pos;
    __shared__ int s_warp_gt[32];
    __shared__ int s_warp_eq[32];

    if (tid == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_gt_count = 0;
        s_done = 0;
    }
    __syncthreads();

    auto hist_add = [&](int bin) {
        const unsigned same = __match_any_sync(0xffffffffu, bin);
        if (bin >= 0 && lane == (__ffs(same) - 1)) atomicAdd(&s_hist[bin], (uint32_t) __popc(same));
    };

    for (int pass = 0; pass < 3; ++pass) {
        if (s_done) break;
        const int shift = pass == 0 ? 21 : (pass == 1 ? 10 : 0);
        const int nb = pass == 2 ? 1024 : 2048;
        const uint32_t bin_mask = (uint32_t) (nb - 1);
        const uint32_t cur_prefix = s_prefix;
        const uint32_t cur_mask = s_mask;
        for (int i = tid; i < nb; i += kSelSingleThreads) s_hist[i] = 0u;
        __syncthreads();

        if (n4 > 0) {
            const float4* sc4 = reinterpret_cast<const float4*>(sc_row);
            for (int base = 0; base < n4; base += kSelSingleThreads) {
                const int idx4 = base + tid;
                const bool ok = idx4 < n4;
                const float4 v = ok ? sc4[idx4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const float vals[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    int bin = -1;
                    if (ok) {
                        const uint32_t key = fp32_to_ordered(vals[q]);
                        if ((key & cur_mask) == cur_prefix) bin = (int) ((key >> shift) & bin_mask);
                    }
                    hist_add(bin);
                }
            }
        }
        for (int base = tail0; base < older_n; base += kSelSingleThreads) {
            const int j = base + tid;
            int bin = -1;
            if (j < older_n) {
                const uint32_t key = fp32_to_ordered(sc_row[j]);
                if ((key & cur_mask) == cur_prefix) bin = (int) ((key >> shift) & bin_mask);
            }
            hist_add(bin);
        }
        __syncthreads();

        if (tid < 32) {
            const int per = nb / 32;
            const int top = nb - 1 - lane * per;
            int s = 0;
            for (int j = 0; j < per; ++j) s += (int) s_hist[top - j];
            int incl = s;
            for (int o = 1; o < 32; o <<= 1) {
                const int v = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += v;
            }
            const int need = keep_k - s_gt_count;
            const unsigned hit = __ballot_sync(0xffffffffu, incl >= need);
            const int first = hit ? (__ffs(hit) - 1) : 31;
            if (lane == first) {
                int c = incl - s;
                int b = top;
                while (b > top - per + 1 && c + (int) s_hist[b] < need) {
                    c += (int) s_hist[b];
                    --b;
                }
                const int bin_cnt = (int) s_hist[b];
                s_gt_count += c;
                s_prefix = cur_prefix | ((uint32_t) b << shift);
                s_mask = cur_mask | (bin_mask << shift);
                if (s_gt_count + bin_cnt == keep_k) s_done = 1;
            }
        }
        __syncthreads();
    }

    const uint32_t prefix = s_prefix;
    const uint32_t prefix_hi = prefix | ~s_mask;
    if (tid == 0) {
        s_gt_pos = 0;
        s_eq_pos = s_gt_count;
    }
    __syncthreads();

    const uint32_t lane_lt = (1u << lane) - 1u;
    for (int base = 0; base < older_n; base += kSelSingleThreads) {
        const int j = base + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (j < older_n) {
            const uint32_t key = fp32_to_ordered(sc_row[j]);
            is_gt = key > prefix_hi;
            is_eq = !is_gt && (key >= prefix);
        }
        const uint32_t gt_mask = __ballot_sync(0xffffffffu, is_gt);
        const uint32_t eq_mask = __ballot_sync(0xffffffffu, is_eq);
        if (lane == 0) {
            s_warp_gt[warp] = __popc(gt_mask);
            s_warp_eq[warp] = __popc(eq_mask);
        }
        __syncthreads();
        if (tid < 32) {
            const int gc = s_warp_gt[lane];
            const int ec = s_warp_eq[lane];
            int gp = gc, ep = ec;
            for (int o = 1; o < 32; o <<= 1) {
                const int vg = __shfl_up_sync(0xffffffffu, gp, o);
                const int ve = __shfl_up_sync(0xffffffffu, ep, o);
                if (lane >= o) { gp += vg; ep += ve; }
            }
            const int base_g = s_gt_pos, base_e = s_eq_pos;
            s_warp_gt[lane] = base_g + gp - gc;
            s_warp_eq[lane] = base_e + ep - ec;
            if (lane == 31) {
                s_gt_pos = base_g + gp;
                s_eq_pos = base_e + ep;
            }
        }
        __syncthreads();
        if (is_gt) {
            const int slot = s_warp_gt[warp] + __popc(gt_mask & lane_lt);
            if (slot < keep_k) dst[slot] = j;
        } else if (is_eq) {
            const int slot = s_warp_eq[warp] + __popc(eq_mask & lane_lt);
            if (slot < keep_k) dst[slot] = j;
        }
        __syncthreads();
    }

    for (int i = tid; i < width - keep_k; i += kSelSingleThreads) {
        if (i < swa_n) dst[keep_k + i] = seq_len - swa_n + i;
        else dst[keep_k + i] = -1;
    }
}

}  // namespace
}  // namespace basalt::models::ernie55
