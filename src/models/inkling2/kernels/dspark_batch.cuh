// src/models/inkling2/kernels/dspark_batch.cuh - the batched multi-session kernels of dspark.cu: the commit and draft
// kernels with their entry points.
#pragma once

#include "dspark_common.cuh"
#include "dspark_head.cuh"
#include "dspark_mix.cuh"

#include "basalt/kernels/head_proxy.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/models/inkling2/dspark_kernels.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/throw.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace basalt::models::inkling2 {

// ---- batched multi-session commit & draft kernels -----------------------------------------------------------------------

namespace {

struct DsRopeFreq {
    float inv[kHeadDim / 2];
};

DsRopeFreq make_ds_rope(float base) {
    DsRopeFreq f{};
    for (int i = 0; i < kHeadDim / 2; ++i) f.inv[i] = (float) std::pow((double) base, -2.0 * (double) i / (double) kHeadDim);
    return f;
}

__device__ __forceinline__ float block_sum_128(float v, float* red) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) red[w] = v;
    __syncthreads();
    const float s = red[0] + red[1] + red[2] + red[3];
    __syncthreads();
    return s;
}

// Thread d of a kHeadDim-thread block writes dim d of a cell's K and V row of one head: fp16, or with `ks` set the int8
// cache's rule (attn_qk_prepare's: per 64 values, scale amax / 127 stored fp16, codes rounded to nearest against the stored
// scale; a group is two warps). Every thread of the block calls it.
__device__ __forceinline__ void store_kv_row(int64_t row, int d, float k, float v, uint16_t* kc, uint16_t* vc, uint16_t* ks,
                                             uint16_t* vs) {
    const int64_t at = row * kHeadDim + d;
    if (!ks) {
        reinterpret_cast<__half*>(kc)[at] = __float2half_rn(k);
        reinterpret_cast<__half*>(vc)[at] = __float2half_rn(v);
        return;
    }
    __shared__ float mk[kHeadDim / 32], mv[kHeadDim / 32];
    float ak = fabsf(k), av = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, o));
        av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, o));
    }
    if ((d & 31) == 0) {
        mk[d >> 5] = ak;
        mv[d >> 5] = av;
    }
    __syncthreads();
    const int w0 = (d >> 5) & ~1;
    ak = fmaxf(mk[w0], mk[w0 + 1]);
    av = fmaxf(mv[w0], mv[w0 + 1]);
    const __half hk = __float2half_rn(ak / 127.0f), hv = __float2half_rn(av / 127.0f);
    const float sk = __half2float(hk), sv = __half2float(hv);
    const float qk = sk > 0.0f ? rintf(k / sk) : 0.0f, qv = sv > 0.0f ? rintf(v / sv) : 0.0f;
    reinterpret_cast<int8_t*>(kc)[at] = (int8_t) fmaxf(-127.0f, fminf(127.0f, qk));
    reinterpret_cast<int8_t*>(vc)[at] = (int8_t) fmaxf(-127.0f, fminf(127.0f, qv));
    if ((d & 63) == 0) {
        ks[row * (kHeadDim / 64) + d / 64] = __half_as_ushort(hk);
        vs[row * (kHeadDim / 64) + d / 64] = __half_as_ushort(hv);
    }
}

__global__ void __launch_bounds__(kThreads) mix_batch_kernel(const float* tap, int64_t tap_stride, DsMixArgs a,
                                                             float* __restrict__ out, int64_t out_stride,
                                                             const int32_t* pos, DsCommitSegs segs, int fr_cap) {
    pdl_wait();
    __shared__ float red[kThreads / 32];
    const int r = (int) blockIdx.x, j = (int) blockIdx.y;
    const int sk = segs.at_d ? basalt::kernels::seg_of(*segs.at_d, r) : 0;
    mix_stage(r, j, tap, tap_stride, a, out, out_stride, pos, segs.fr[sk], fr_cap, nullptr, red);
}

__global__ void __launch_bounds__(kHeadDim) kv_commit_batch_kernel(const float* kb, const float* vb,
                                                                   const float* __restrict__ k_norm, float eps,
                                                                   DsRopeFreq rope, const int32_t* pos, DsCommitSegs segs,
                                                                   int64_t cap) {
    pdl_wait();
    __shared__ float red[kHeadDim / 32];
    __shared__ float xs[kHeadDim];
    const int t = (int) blockIdx.x, head = (int) blockIdx.y, d = (int) threadIdx.x;
    const float x = kb[((int64_t) t * kKvHeads + head) * kHeadDim + d];
    const float inv = rsqrtf(block_sum_128(x * x, red) / (float) kHeadDim + eps);
    float y = x * inv * k_norm[d];
    xs[d] = y;
    __syncthreads();
    constexpr int half = kHeadDim / 2;
    const int i = d < half ? d : d - half;
    const int32_t p = pos[t];
    float sn, cs;
    sincosf((float) p * rope.inv[i], &sn, &cs);
    y = d < half ? y * cs - xs[d + half] * sn : y * cs + xs[d - half] * sn;
    const int sk = segs.at_d ? basalt::kernels::seg_of(*segs.at_d, t) : 0;
    const int64_t cell = cap > 0 ? (int64_t) p % cap : (int64_t) p;
    store_kv_row(cell * kKvHeads + head, d, y, vb[((int64_t) t * kKvHeads + head) * kHeadDim + d], segs.k[sk], segs.v[sk],
                 segs.ks[sk], segs.vs[sk]);
}

__global__ void __launch_bounds__(kThreads) block_inputs_batch_kernel(const uint16_t* __restrict__ emb,
                                                                      const int32_t* meta,
                                                                      const float* __restrict__ norm, float eps,
                                                                      const float* __restrict__ mask, int block,
                                                                      float* __restrict__ x, int32_t* __restrict__ prev,
                                                                      float* __restrict__ state, DsBatchFr frs, int fr_cap,
                                                                      float* __restrict__ fr_out,
                                                                      const uint16_t* __restrict__ w1,
                                                                      uint16_t* __restrict__ w1_row) {
    __shared__ float red[kThreads / 32];
    const int t = (int) blockIdx.x, b = (int) blockIdx.y;
    block_inputs_stage(t, emb, meta + 2 * b, norm, eps, mask, x + (int64_t) b * block * kWidth, nullptr, prev + b,
                       state + (int64_t) b * 2 * kDsRank, frs.fr[b], fr_cap, fr_out + (int64_t) b * kWidth, w1,
                       w1_row + (int64_t) b * kDsRank, red);
}

__global__ void __launch_bounds__(kHeadDim) block_qk_prep_batch_kernel(const float* q, const float* kb, const float* vb,
                                                                       const float* __restrict__ q_norm,
                                                                       const float* __restrict__ k_norm, float eps,
                                                                       DsRopeFreq rope, const int32_t* meta,
                                                                       int block, float* q_out, DsBatchKv kv, int64_t cap) {
    pdl_wait();
    __shared__ float red[kHeadDim / 32];
    __shared__ float xs[kHeadDim];
    const int row = (int) blockIdx.x, j = (int) blockIdx.y, d = (int) threadIdx.x;
    const int b = row / block, t = row - b * block;
    const bool is_q = j < kHeads;
    const int head = is_q ? j : j - kHeads;
    const float x = is_q ? q[((int64_t) row * kHeads + head) * kHeadDim + d]
                         : kb[((int64_t) row * kKvHeads + head) * kHeadDim + d];
    const float inv = rsqrtf(block_sum_128(x * x, red) / (float) kHeadDim + eps);
    float y = x * inv * (is_q ? q_norm[d] : k_norm[d]);
    xs[d] = y;
    __syncthreads();
    constexpr int half = kHeadDim / 2;
    const int i = d < half ? d : d - half;
    const int32_t p = meta[2 * b + 1] + t;
    float sn, cs;
    sincosf((float) p * rope.inv[i], &sn, &cs);
    y = d < half ? y * cs - xs[d + half] * sn : y * cs + xs[d - half] * sn;
    if (is_q) {
        q_out[((int64_t) row * kHeads + head) * kHeadDim + d] = y;
        return;
    }
    const int64_t cell = cap > 0 ? (int64_t) p % cap : (int64_t) p;
    store_kv_row(cell * kKvHeads + head, d, y, vb[((int64_t) row * kKvHeads + head) * kHeadDim + d], kv.k[b], kv.v[b], kv.ks[b],
                 kv.vs[b]);
}

__global__ void __launch_bounds__(256) pack_draft_rows_kernel(const float* h_chunk, int block, int slot0,
                                                              int n_max, float* __restrict__ hd_all) {
    pdl_wait();
    const int row = (int) blockIdx.x;
    const int c = row / n_max, i = row - c * n_max;
    const float4* src = reinterpret_cast<const float4*>(h_chunk + ((int64_t) c * block + 1 + i) * kWidth);
    float4* dst = reinterpret_cast<float4*>(hd_all + ((int64_t) (slot0 + c) * n_max + i) * kWidth);
    for (int j = threadIdx.x; j < kWidth / 4; j += 256) dst[j] = src[j];
}

// A copy's columns (q8_1 rows of NB blocks) in the layout the tensor-core screens read: for group g and column c,
// the eight code words in the order a B fragment's thread t takes them (words t and 4 + t), and for a column pair the scales
// {d, d', 1.5 s, 1.5 s'} (s = d times the code sum, screen_x's terms). Columns past `cols` up to the next kMmaCols are zeros.
template <int NB>
__global__ void __launch_bounds__(256) screen_cols_kernel(const Q81* __restrict__ x, int cols, int cols_pad,
                                                          int* __restrict__ xq, float* __restrict__ xm) {
    pdl_wait();
    const int i = (int) blockIdx.x * 256 + threadIdx.x;
    if (i >= NB * cols_pad) return;
    const int g = i / cols_pad, c = i - g * cols_pad;
    int q[8] = {};
    float d = 0.f, s15 = 0.f;
    if (c < cols) {
        const Q81& b = x[(size_t) c * NB + g];
        const int* qs = reinterpret_cast<const int*>(b.qs);
        int sum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            q[k] = qs[k];
            sum = __dp4a(0x01010101, q[k], sum);
        }
        d = __low2float(b.ds);
        s15 = __fmul_rn(__fmul_rn(d, (float) sum), 1.5f);
    }
    int4* dq = reinterpret_cast<int4*>(xq + (size_t) i * 8);
    dq[0] = make_int4(q[0], q[4], q[1], q[5]);
    dq[1] = make_int4(q[2], q[6], q[3], q[7]);
    float* dm = xm + ((size_t) g * (cols_pad / 2) + c / 2) * 4 + (c & 1);
    dm[0] = d;
    dm[2] = s15;
}

__device__ __forceinline__ void screen_mma(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    int d_lo[2] = {0, 0};
    int d_hi[2] = {0, 0};
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
        : "+r"(d_lo[0]), "+r"(d_lo[1]) : "r"(a[0]), "r"(b0));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
        : "+r"(d_hi[0]), "+r"(d_hi[1]) : "r"(a[1]), "r"(b0));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
        : "+r"(d_lo[0]), "+r"(d_lo[1]) : "r"(a[2]), "r"(b1));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
        : "+r"(d_hi[0]), "+r"(d_hi[1]) : "r"(a[3]), "r"(b1));
    d[0] = d_lo[0]; d[1] = d_lo[1]; d[2] = d_hi[0]; d[3] = d_hi[1];
#endif
}

__device__ __forceinline__ void cp16(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src)
                 : "memory");
#elif defined(__CUDA_ARCH__)
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
}

// head_base_kernel's scores for any number of columns on int8 tensor cores, bit for bit: a group's integer dot (its 32 2-bit levels times the
// column's codes) is exact in int32 whichever instruction computes it, so mma.sync m16n8k32 takes it for 16 copy rows x 8
// columns. A word's levels at shift 2 t are a B fragment thread t's codes (screen_acc pairs them so), so lane t's A
// registers are the words shifted by 2 t. The float terms follow screen_acc's order: each quarter of the row (18 groups,
// one reference warp's) is summed from zero in group order as fma(scale, fma(d, P, -1.5 s), acc), and the quarters are
// added in warp order. A block takes four tiles (128 copy rows, a warp 16 of them) against every column, kMmaCols columns
// at a time; a step is one word of the rows (two groups): the rows' words and scales and the columns' codes and scales
// for it are copied into a ring of shared memory kMmaStages - 1 steps ahead.
constexpr int kMmaTiles = 4;
constexpr int kMmaThreads = 32 * 2 * kMmaTiles;
constexpr int kMmaCols = 32;
constexpr int kMmaStages = 4;
struct MmaStage {
    uint4 w[kMmaTiles][32];             // the rows' word of the step
    uint32_t s[kMmaTiles][32];          // their two groups' scales
    int q[2][kMmaCols * 8];             // the columns' codes (screen_cols_kernel's order), a group each
    float4 m[2][kMmaCols / 2];          // the columns' scales
};
constexpr int kMmaPieces = (int) sizeof(MmaStage) / 16;
constexpr int kMmaCopies = (kMmaPieces + kMmaThreads - 1) / kMmaThreads;   // a thread's 16-byte copies of a stage

__global__ void __launch_bounds__(kMmaThreads, 2) head_base_mma_kernel(const uint4* __restrict__ wq,
                                                                       const uint32_t* __restrict__ sc,
                                                                       const int* __restrict__ xq,
                                                                       const float4* __restrict__ xm, int cols,
                                                                       int cols_pad, int64_t n_tiles, int64_t n_pad,
                                                                       float* __restrict__ approx) {
    constexpr int kNw4 = kWidth / 64, kQuarter = kNw4 / 4;
    constexpr int kW = kMmaTiles * 32, kS = kMmaTiles * 8, kQ = 2 * kMmaCols * 2;   // pieces: words, scales, codes
    __shared__ MmaStage ring[kMmaStages];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int64_t tile0 = (int64_t) blockIdx.x * kMmaTiles;
    const int n_here = (int) (n_tiles - tile0 < kMmaTiles ? n_tiles - tile0 : kMmaTiles);
    const int steps = cols_pad / kMmaCols * kNw4;
    // this thread's pieces of a stage (16-byte copies): its k-th piece of step s (word w4 of chunk c) is copied from
    // src[k] + w4 * w_step[k] + c * c_step[k] (the rows' parts are constant data, the columns' are not)
    const char* src[kMmaCopies];
    int w_step[kMmaCopies], c_step[kMmaCopies];
#pragma unroll
    for (int k = 0; k < kMmaCopies; ++k) {
        const int p = tid + k * kMmaThreads;
        if (p < kW) {
            const int t = min(p >> 5, n_here - 1);
            src[k] = reinterpret_cast<const char*>(wq + (size_t) (tile0 + t) * kNw4 * 32 + (p & 31));
            w_step[k] = 32 * 16, c_step[k] = 0;
        } else if (p < kW + kS) {
            const int i = p - kW, t = min(i >> 3, n_here - 1);
            src[k] = reinterpret_cast<const char*>(sc + (size_t) (tile0 + t) * kNw4 * 32 + (i & 7) * 4);
            w_step[k] = 32 * 4, c_step[k] = 0;
        } else if (p < kW + kS + kQ) {
            const int i = p - kW - kS, h = i / (kQ / 2), j = i - h * (kQ / 2);
            src[k] = reinterpret_cast<const char*>(xq + (size_t) h * cols_pad * 8 + j * 4);
            w_step[k] = 2 * cols_pad * 32, c_step[k] = kMmaCols * 32;
        } else {
            const int i = p - kW - kS - kQ, h = i / (kMmaCols / 2), j = i - h * (kMmaCols / 2);
            src[k] = reinterpret_cast<const char*>(xm + (size_t) h * (cols_pad / 2) + (p < kMmaPieces ? j : 0));
            w_step[k] = cols_pad * 16, c_step[k] = kMmaCols * 8;
        }
    }
    auto stage = [&](int s) {
        if (s < steps) {
            char* dst = reinterpret_cast<char*>(&ring[s % kMmaStages]);
            const int w4 = s % kNw4, c = s / kNw4;
#pragma unroll
            for (int k = 0; k < kMmaCopies; ++k)
                if (tid + k * kMmaThreads < kMmaPieces)
                    cp16(dst + (tid + k * kMmaThreads) * 16, src[k] + w4 * w_step[k] + c * c_step[k]);
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };
    pdl_wait();
#pragma unroll
    for (int s = 0; s < kMmaStages - 1; ++s) stage(s);
    const int tl = warp >> 1, l0 = (warp & 1) * 16 + gid, sh = 2 * tig;
    const int64_t row0 = (tile0 + tl) * 32 + l0;
    const bool live = tl < n_here;
    float acc[kMmaCols / 8][4], tot[kMmaCols / 8][4];
    for (int s = 0; s < steps; ++s) {
        const int w4 = s % kNw4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group %0;\n" ::"n"(kMmaStages - 2) : "memory");
#endif
        __syncthreads();
        stage(s + kMmaStages - 1);
        if (w4 == 0) {
#pragma unroll
            for (int t = 0; t < kMmaCols / 8; ++t)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[t][e] = 0.f, tot[t][e] = 0.f;
        }
        const MmaStage& st = ring[s % kMmaStages];
        const uint4 wa = st.w[tl][l0], wb = st.w[tl][l0 + 8];
        const uint32_t sa = st.s[tl][l0], sb = st.s[tl][l0 + 8];
        const uint32_t va[4] = {wa.x, wa.y, wa.z, wa.w}, vb[4] = {wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const uint32_t a[4] = {(va[2 * hh] >> sh) & 0x03030303u, (vb[2 * hh] >> sh) & 0x03030303u,
                                   (va[2 * hh + 1] >> sh) & 0x03030303u, (vb[2 * hh + 1] >> sh) & 0x03030303u};
            const float sga = __half2float(__ushort_as_half((unsigned short) (hh ? (sa >> 16) : (sa & 0xffff))));
            const float sgb = __half2float(__ushort_as_half((unsigned short) (hh ? (sb >> 16) : (sb & 0xffff))));
#pragma unroll
            for (int t = 0; t < kMmaCols / 8; ++t) {
                const int2 bq = *reinterpret_cast<const int2*>(&st.q[hh][(t * 8 + gid) * 8 + 2 * tig]);
                const float4 m = st.m[hh][t * 4 + tig];
                int p[4];
                screen_mma(p, a, (uint32_t) bq.x, (uint32_t) bq.y);
                acc[t][0] = __fmaf_rn(sga, __fmaf_rn(m.x, (float) p[0], -m.z), acc[t][0]);
                acc[t][1] = __fmaf_rn(sga, __fmaf_rn(m.y, (float) p[1], -m.w), acc[t][1]);
                acc[t][2] = __fmaf_rn(sgb, __fmaf_rn(m.x, (float) p[2], -m.z), acc[t][2]);
                acc[t][3] = __fmaf_rn(sgb, __fmaf_rn(m.y, (float) p[3], -m.w), acc[t][3]);
            }
        }
        if (w4 % kQuarter == kQuarter - 1) {
#pragma unroll
            for (int t = 0; t < kMmaCols / 8; ++t)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    tot[t][e] = w4 < kQuarter ? acc[t][e] : __fadd_rn(tot[t][e], acc[t][e]);
                    acc[t][e] = 0.f;
                }
        }
        if (w4 == kNw4 - 1 && live) {
            const int c0 = s / kNw4 * kMmaCols;
#pragma unroll
            for (int t = 0; t < kMmaCols / 8; ++t) {
                const int c = c0 + t * 8 + 2 * tig;
                if (c < cols) {
                    approx[(size_t) c * n_pad + row0] = tot[t][0];
                    approx[(size_t) c * n_pad + row0 + 8] = tot[t][2];
                }
                if (c + 1 < cols) {
                    approx[(size_t) (c + 1) * n_pad + row0] = tot[t][1];
                    approx[(size_t) (c + 1) * n_pad + row0 + 8] = tot[t][3];
                }
            }
        }
    }
}

__global__ void __launch_bounds__(kStepWarps * 32) markov_step_batch_kernel(const float* ctx_h,
                                                                            const float* ctx_f,
                                                                            const float* __restrict__ bias,
                                                                            const uint16_t* __restrict__ w_sp,
                                                                            const uint16_t* w1_row,
                                                                            float* state, int step_i,
                                                                            int n_max, float* __restrict__ latent,
                                                                            Q81* __restrict__ lat_q8) {
    pdl_wait();
    __shared__ float xs[2 * kDsRank];
    __shared__ float s_lat[32];
    const int blk = (int) blockIdx.x, b = (int) blockIdx.y;
    const float* st_in = state + ((size_t) b * 2 + (step_i & 1)) * kDsRank;
    float* st_out = state + ((size_t) b * 2 + ((step_i + 1) & 1)) * kDsRank;
    markov_step_stage(blk, ctx_h + ((size_t) b * n_max + step_i) * kDsRnn, ctx_f + (size_t) b * kDsRnn, bias, w_sp,
                      w1_row + (size_t) b * kDsRank, st_in, st_out, latent ? latent + (size_t) b * kDsRank : nullptr, xs,
                      lat_q8 ? lat_q8 + (size_t) b * kFoldNb : nullptr, s_lat);
}

// head_step_batch's scores and tile summaries for every slot of a call at once, bit for bit: the fold copy's group dots
// on int8 tensor cores (as head_base_mma_kernel: exact int32, then screen_acc's float terms in group order), the score
// capf(approx + dot + bias, cap) into shared memory, then a warp per tile takes each slot's softmax partial and best kPer
// rows with head_step_kernel's code. A block takes kStepTiles tiles (a warp 16 rows) and the slots' latents
// (screen_cols_kernel's layout); the copy is read once for all the slots.
constexpr int kStepTiles = 2;
constexpr int kStepThreads = 32 * 2 * kStepTiles;
constexpr int kStepSlotsMax = 64;
struct StepSmem {
    float v[kStepTiles][kStepSlotsMax][32];
};
__global__ void __launch_bounds__(kStepThreads) head_step_mma_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                                                                     const int* xq, const float4* xm, const float* approx,
                                                                     const float* __restrict__ fold_bp, float cap, int64_t n_rows,
                                                                     int n_tiles, int step_i, int n_max, int64_t n_pad, int count,
                                                                     uint8_t* __restrict__ scratch, size_t scratch_stride) {
    constexpr int kNw4 = kDsRank / 64;
    extern __shared__ __align__(16) uint8_t step_smem[];
    StepSmem& sm = *reinterpret_cast<StepSmem*>(step_smem);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int tile0 = (int) blockIdx.x * kStepTiles, tl = warp >> 1, tile = tile0 + tl;
    const int l0 = (warp & 1) * 16 + gid, sh = 2 * tig;
    const bool live = tile < n_tiles;
    uint4 wa[kNw4], wb[kNw4];
    uint32_t sa[kNw4], sb[kNw4];
#pragma unroll
    for (int j = 0; j < kNw4; ++j) {   // constant data: read before the wait
        const size_t at = ((size_t) (live ? tile : 0) * kNw4 + j) * 32 + l0;
        wa[j] = __ldcs(wq + at);
        wb[j] = __ldcs(wq + at + 8);
        sa[j] = __ldcs(sc + at);
        sb[j] = __ldcs(sc + at + 8);
    }
    const int64_t row0 = (int64_t) tile * 32 + l0;
    const float fba = live ? __ldg(fold_bp + row0) : 0.f, fbb = live ? __ldg(fold_bp + row0 + 8) : 0.f;
    const bool reala = live && token_of(row0, n_tiles) < n_rows, realb = live && token_of(row0 + 8, n_tiles) < n_rows;
    pdl_wait();
    pdl_launch_dependents();
    const int cols8 = (count + 7) / 8 * 8;
    const float ninf = __int_as_float(0xff800000);
    for (int t = 0; t < cols8 / 8; ++t) {
        float ap[4];   // the head terms, requested before the dots
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int c = t * 8 + 2 * tig + (e & 1);
            const bool hi = e >= 2;
            ap[e] = c < count && (hi ? realb : reala) ? approx[((size_t) c * n_max + step_i) * n_pad + row0 + (hi ? 8 : 0)] : 0.f;
        }
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int j = 0; j < kNw4; ++j) {
            const uint32_t va[4] = {wa[j].x, wa[j].y, wa[j].z, wa[j].w}, vb[4] = {wb[j].x, wb[j].y, wb[j].z, wb[j].w};
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int g = 2 * j + hh;
                const uint32_t a[4] = {(va[2 * hh] >> sh) & 0x03030303u, (vb[2 * hh] >> sh) & 0x03030303u,
                                       (va[2 * hh + 1] >> sh) & 0x03030303u, (vb[2 * hh + 1] >> sh) & 0x03030303u};
                const float sga = __half2float(__ushort_as_half((unsigned short) (hh ? (sa[j] >> 16) : (sa[j] & 0xffff))));
                const float sgb = __half2float(__ushort_as_half((unsigned short) (hh ? (sb[j] >> 16) : (sb[j] & 0xffff))));
                const int2 bq = __ldg(reinterpret_cast<const int2*>(xq + ((size_t) g * cols8 + t * 8 + gid) * 8) + tig);
                const float4 m = __ldg(xm + (size_t) g * (cols8 / 2) + t * 4 + tig);
                int p[4];
                screen_mma(p, a, (uint32_t) bq.x, (uint32_t) bq.y);
                acc[0] = __fmaf_rn(sga, __fmaf_rn(m.x, (float) p[0], -m.z), acc[0]);
                acc[1] = __fmaf_rn(sga, __fmaf_rn(m.y, (float) p[1], -m.w), acc[1]);
                acc[2] = __fmaf_rn(sgb, __fmaf_rn(m.x, (float) p[2], -m.z), acc[2]);
                acc[3] = __fmaf_rn(sgb, __fmaf_rn(m.y, (float) p[3], -m.w), acc[3]);
            }
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int c = t * 8 + 2 * tig + (e & 1);
            const bool hi = e >= 2;
            if (c < count) {
                float v = ninf;
                if (hi ? realb : reala) v = capf(ap[e] + acc[e] + (hi ? fbb : fba), cap);
                sm.v[tl][c][l0 + (hi ? 8 : 0)] = v;
            }
        }
    }
    __syncthreads();
    // a warp per tile and half the slots, kSumm slots at a time side by side: head_step_kernel's warp code (lane = row)
    constexpr int kSumm = 4;
    const int ptile = tile0 + tl;
    if (ptile >= n_tiles) return;
    const int half = (count + 1) / 2, b0 = (warp & 1) * half, b1 = min(count, b0 + half);
    for (int bs = b0; bs < b1; bs += kSumm) {
        float v[kSumm], m[kSumm], e[kSumm];
#pragma unroll
        for (int u = 0; u < kSumm; ++u) v[u] = bs + u < b1 ? sm.v[tl][bs + u][lane] : ninf;
#pragma unroll
        for (int u = 0; u < kSumm; ++u) m[u] = v[u];
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int u = 0; u < kSumm; ++u) m[u] = fmaxf(m[u], __shfl_xor_sync(0xffffffffu, m[u], o));
#pragma unroll
        for (int u = 0; u < kSumm; ++u) e[u] = v[u] > ninf ? __expf(v[u] - m[u]) : 0.0f;
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int u = 0; u < kSumm; ++u) e[u] += __shfl_xor_sync(0xffffffffu, e[u], o);
#pragma unroll
        for (int u = 0; u < kSumm; ++u)
            if (lane == 0 && bs + u < b1)
                reinterpret_cast<float2*>(scratch + (size_t) (bs + u) * scratch_stride)[(size_t) n_tiles * px::kPer + ptile] =
                    make_float2(m[u], e[u]);
        for (int k = 0; k < px::kPer; ++k) {
            float bv[kSumm];
            int bi[kSumm];
#pragma unroll
            for (int u = 0; u < kSumm; ++u) bv[u] = v[u], bi[u] = lane;
#pragma unroll
            for (int o = 16; o; o >>= 1)
#pragma unroll
                for (int u = 0; u < kSumm; ++u) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv[u], o);
                    const int oi = __shfl_xor_sync(0xffffffffu, bi[u], o);
                    if (ov > bv[u] || (ov == bv[u] && oi < bi[u])) { bv[u] = ov; bi[u] = oi; }
                }
#pragma unroll
            for (int u = 0; u < kSumm; ++u) {
                if (lane == 0 && bs + u < b1)
                    reinterpret_cast<float2*>(scratch + (size_t) (bs + u) * scratch_stride)[ptile * px::kPer + k] =
                        make_float2(bv[u], __int_as_float(ptile * 32 + bi[u]));
                if (lane == bi[u]) v[u] = ninf;
            }
        }
    }
}

__global__ void __launch_bounds__(512) head_final_batch_kernel(DsHead h, const Q81* __restrict__ hq,
                                                               const Q81* __restrict__ lat_step, int n_tiles, int step_i,
                                                               int n_max, const uint8_t* __restrict__ scratch,
                                                               size_t scratch_stride, int32_t* __restrict__ prev,
                                                               int32_t* __restrict__ ids, float* __restrict__ conf,
                                                               const uint16_t* __restrict__ w1,
                                                               uint16_t* __restrict__ w1_row,
                                                               const Q81* __restrict__ h_eff_step,
                                                               const DsDrawMeta* __restrict__ dm_all,
                                                               int32_t* __restrict__ q_ids_all, float* __restrict__ q_p_all) {
    __shared__ Q81 xh[kHeadNb], xl[kFoldNb];
    __shared__ px::Final f;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, b = (int) blockIdx.x;
    pdl_wait();
    pdl_launch_dependents();
    if (tid == 0) f.cnt = 0;
    const Q81* xh_g = h_eff_step ? (h_eff_step + (size_t) b * kHeadNb) : (hq + ((size_t) b * n_max + step_i) * kHeadNb);
    const Q81* xl_g = h.fold ? (lat_step + (size_t) b * kFoldNb) : nullptr;
    exact_x(xh_g, xl_g, xh, xl, tid, 512);
    const float2* cand = reinterpret_cast<const float2*>(scratch + (size_t) b * scratch_stride);
    const float2* part = cand + (size_t) n_tiles * px::kPer;
    int32_t* prev_b = prev + b;
    int32_t* ids_b = ids + (size_t) b * kDsBlock;
    float* conf_b = conf + (size_t) b * kDsBlock;
    uint16_t* w1_b = w1_row + (size_t) b * kDsRank;
    const DsDrawMeta* dm_b = dm_all ? dm_all + b : nullptr;
    int32_t* qi_b = q_ids_all ? q_ids_all + ((size_t) b * kDsDrafts + step_i) * kDsQMax : nullptr;
    float* qp_b = q_p_all ? q_p_all + ((size_t) b * kDsDrafts + step_i) * kDsQMax : nullptr;
    const float delta = (dm_b != nullptr && dm_b->temperature > 0.0f && dm_b->delta > 0.0f) ? dm_b->delta : px::kDelta;
    const int n = collect_tiles(f, n_tiles, cand, part, prev_b, conf_b + step_i, delta);
    if (n == 0) {
        if (tid == 0) {
            *prev_b = 0;
            ids_b[step_i] = 0;
            conf_b[step_i] = 1.0f;
            if (qi_b && qp_b) {
                qi_b[0] = *prev_b;
                qp_b[0] = 1.0f;
                for (int j = 1; j < kDsQMax; ++j) { qi_b[j] = -1; qp_b[j] = 0.0f; }
            }
        }
        if (warp == 0) reinterpret_cast<uint4*>(w1_b)[lane] = reinterpret_cast<const uint4*>(w1)[lane];
        return;
    }
    for (int c = warp; c < n; c += 16) {
        const int64_t tok = token_of(f.list[c], n_tiles);
        const float y = exact_logit(h, tok, xh, xl, lane);
        __syncwarp();
        if (lane == 0) {
            f.ex[c] = y;
            f.list[c] = (int) tok;
        }
    }
    __syncthreads();
    pick_or_draw_block(f, n, n_tiles, part, step_i, dm_b, prev_b, conf_b + step_i, qi_b, qp_b);
    __syncthreads();
    const int pick = *prev_b;
    if (tid == 0) ids_b[step_i] = pick;
    if (warp == 0) reinterpret_cast<uint4*>(w1_b)[lane] = reinterpret_cast<const uint4*>(w1 + (int64_t) pick * kDsRank)[lane];
}

}  // namespace

void dspark_mix_batch(const float* tap, int64_t tap_stride, int rows, const DsMixArgs& a, float* out, int64_t out_stride,
                      const int32_t* pos, const DsCommitSegs& segs, int fr_cap, void* stream) {
    if (rows <= 0) return;
    launch_pdl(mix_batch_kernel, dim3((unsigned) rows, kDsMixes), dim3(kThreads), 0, (cudaStream_t) stream, tap, tap_stride, a,
               out, out_stride, pos, segs, fr_cap);
    check("mix batch");
}

void dspark_kv_commit_batch(const float* kb, const float* vb, const float* k_norm, float eps, float rope_base,
                            const int32_t* pos, int rows, const DsCommitSegs& segs, int64_t cap, void* stream) {
    if (rows <= 0) return;
    launch_pdl(kv_commit_batch_kernel, dim3((unsigned) rows, kKvHeads), dim3(kHeadDim), 0, (cudaStream_t) stream, kb, vb,
               k_norm, eps, make_ds_rope(rope_base), pos, segs, cap);
    check("kv commit batch");
}

void dspark_block_inputs_batch(const uint16_t* embedding, const int32_t* meta, const float* embed_norm, float eps,
                               const float* mask, int block, int count, float* x, int32_t* prev, float* state,
                               const DsBatchFr& frs, int fr_cap, float* fr_out, const uint16_t* w1, uint16_t* w1_row,
                               void* stream) {
    if (count <= 0) return;
    block_inputs_batch_kernel<<<dim3((unsigned) block, (unsigned) count), kThreads, 0, (cudaStream_t) stream>>>(
        embedding, meta, embed_norm, eps, mask, block, x, prev, state, frs, fr_cap, fr_out, w1, w1_row);
    check("block inputs batch");
}

void dspark_block_qk_prep_batch(const float* q, const float* kb, const float* vb, const float* q_norm, const float* k_norm,
                                float eps, float rope_base, const int32_t* meta, int block, int count, float* q_out,
                                const DsBatchKv& kv, int64_t cap, void* stream) {
    if (count <= 0) return;
    launch_pdl(block_qk_prep_batch_kernel, dim3((unsigned) (count * block), kHeads + kKvHeads), dim3(kHeadDim), 0,
               (cudaStream_t) stream, q, kb, vb, q_norm, k_norm, eps, make_ds_rope(rope_base), meta, block, q_out, kv, cap);
    check("block qk prep batch");
}

void dspark_pack_draft_rows(const float* h_chunk, int block, int count_chunk, int slot0, int n_max, float* hd_all,
                            void* stream) {
    if (count_chunk <= 0 || n_max <= 0) return;
    launch_pdl(pack_draft_rows_kernel, dim3((unsigned) (count_chunk * n_max)), dim3(256), 0, (cudaStream_t) stream, h_chunk,
               block, slot0, n_max, hd_all);
    check("pack draft rows");
}

size_t dspark_head_base_cols_bytes(int cols) {
    const size_t cols_pad = (size_t) (cols + kMmaCols - 1) / kMmaCols * kMmaCols;
    return cols_pad * kHeadNb * (8 * sizeof(int) + 2 * sizeof(float));
}

void dspark_head_base_batch(const DsHead& h, const void* hq, int count, int n_max, void* cols_scratch, float* approx,
                            void* stream) {
    if (count <= 0 || n_max < 1 || n_max > kDsDrafts) return;
    const cudaStream_t s = (cudaStream_t) stream;
    const int cols = count * n_max, cols_pad = (cols + kMmaCols - 1) / kMmaCols * kMmaCols;
    int* xq = (int*) cols_scratch;
    float* xm = (float*) (xq + (size_t) cols_pad * kHeadNb * 8);
    launch_pdl(screen_cols_kernel<kHeadNb>, dim3((unsigned) ((kHeadNb * cols_pad + 255) / 256)), dim3(256), 0, s, (const Q81*) hq, cols,
               cols_pad, xq, xm);
    const int64_t n_tiles = px::tiles(h.n_vocab);
    launch_pdl(head_base_mma_kernel, dim3((unsigned) ((n_tiles + kMmaTiles - 1) / kMmaTiles)), dim3(kMmaThreads), 0, s,
               (const uint4*) h.head_sc, (const uint32_t*) px::scales(const_cast<void*>(h.head_sc), h.n_vocab, kWidth),
               (const int*) xq, (const float4*) xm, cols, cols_pad, n_tiles, dspark_screen_rows(h.n_vocab), approx);
    check("head base batch");
}

void dspark_markov_step_batch(const float* ctx_h, const float* ctx_f, const float* bias, const uint16_t* w_sp,
                              const uint16_t* w1_row, float* state, int step_i, int n_max, int count, float* latent,
                              void* stream, void* lat_q8) {
    if (count <= 0) return;
    launch_pdl(markov_step_batch_kernel, dim3(kStepBlocks, (unsigned) count), dim3(kStepWarps * 32), 0, (cudaStream_t) stream,
               ctx_h, ctx_f, bias, w_sp, w1_row, state, step_i, n_max, latent, static_cast<Q81*>(lat_q8));
    check("Markov step batch");
}

size_t dspark_head_step_cols_bytes(int count) {
    return (size_t) (count + 7) / 8 * 8 * kFoldNb * (8 * sizeof(int) + 2 * sizeof(float));
}

void dspark_head_pick_batch(const DsHead& h, const void* hq, const void* latq_step, const float* approx, int step_i,
                            int n_max, int count, void* cols_scratch, void* scratch, size_t scratch_stride, int32_t* prev,
                            int32_t* ids, float* conf, const uint16_t* w1, uint16_t* w1_row, void* stream,
                            const void* h_eff_q_step, const DsDrawMeta* draw_meta, int32_t* q_ids, float* q_p) {
    if (count <= 0) return;
    if (count > kStepSlotsMax) basalt::throw_runtime("inkling2 dspark head pick batch: more slots than a call takes");
    const cudaStream_t s = (cudaStream_t) stream;
    const int tiles = (int) px::tiles(h.n_vocab);
    const int64_t n_pad = dspark_screen_rows(h.n_vocab);
    static bool smem_set[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (!smem_set[dev] && cudaFuncSetAttribute(head_step_mma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               (int) sizeof(StepSmem)) != cudaSuccess)
        basalt::throw_runtime("inkling2 dspark head pick batch: shared memory");
    smem_set[dev] = true;
    const int cols8 = (count + 7) / 8 * 8;
    int* xq = (int*) cols_scratch;
    float* xm = (float*) (xq + (size_t) cols8 * kFoldNb * 8);
    launch_pdl(screen_cols_kernel<kFoldNb>, dim3((unsigned) ((kFoldNb * cols8 + 255) / 256)), dim3(256), 0, s, (const Q81*) latq_step,
               count, cols8, xq, xm);
    launch_pdl(head_step_mma_kernel, dim3((unsigned) ((tiles + kStepTiles - 1) / kStepTiles)), dim3(kStepThreads), sizeof(StepSmem), s,
               (const uint4*) h.fold_sc, (const uint32_t*) px::scales(const_cast<void*>(h.fold_sc), h.n_vocab, kDsRank),
               (const int*) xq, (const float4*) xm, approx, h.fold_bp, h.cap, h.n_vocab, tiles, step_i, n_max, n_pad, count, (uint8_t*) scratch,
               scratch_stride);
    launch_pdl(head_final_batch_kernel, dim3((unsigned) count), dim3(512), 0, s, h, (const Q81*) hq, (const Q81*) latq_step,
               tiles, step_i, n_max, (const uint8_t*) scratch, scratch_stride, prev, ids, conf, w1, w1_row,
               static_cast<const Q81*>(h_eff_q_step), draw_meta, q_ids, q_p);
    check("head pick batch");
}

}  // namespace basalt::models::inkling2
