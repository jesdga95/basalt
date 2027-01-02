// DeepSeek-V4.1 prompt-chunk sparse MQA on tensor cores: one block per (chunk of 64 keys, group of 16 heads, token).
// The key rows are gathered once into shared memory and serve as both K and V. The chunk statistics and the merge with
// the sink follow the layout of the scalar kernel in attn_mqa.cu.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "basalt/models/deepseek41/prefill_attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/throw.hpp"
#include "cache_rows.cuh"
#include "mqa_tc_helpers.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>

namespace basalt::models::deepseek41 {
namespace {

using mqa_tc::e4m3x2_to_h2;
using mqa_tc::fp4x8_to_h8;
using mqa_tc::ldsm4;
using mqa_tc::ldsm4t;
using mqa_tc::mma16816_hacc;

constexpr int kMmaCells = 32;
constexpr int kLd = kAttnHeadDim + 8;   // 520 halves (zero bank conflicts for ldmatrix)
constexpr int kPLd = kMmaCells + 8;     // 40 halves
constexpr int kSpLd = kMmaCells + 1;    // 33 floats: row-stride padding (bank-conflict-free sp)
constexpr int kBlockHeads = 32;         // 2 blocks of 32 heads = 64 heads total
constexpr int kThreads = 512;           // 16 warps/block (4 warps/sub-core)

constexpr size_t kSmemBytes = (size_t) (kBlockHeads * kLd + kMmaCells * kLd + kBlockHeads * kPLd) * 2 +
                              (2 * (size_t) kBlockHeads * kSpLd + 2 * kBlockHeads) * sizeof(float) +
                              kMmaCells * sizeof(int);

__device__ __forceinline__ void rotate_pair_cs(float& x0, float& x1, float c, float s) {
    const float a = x0 * c - x1 * s;
    const float b = x0 * s + x1 * c;
    x0 = a;
    x1 = b;
}

// Single-pass fused Flash-MLA kernel for DeepSeek-V4.1 prompt chunks:
// - 2 blocks per token (32 heads/block, 16 warps = 512 threads): eliminates o_part global write/read, mqa_tc_merge,
//   and redundant Q reloads (1x Q load instead of 10x).
// - 16 threads/key coalesced 128-bit loads directly from FP8 window (528 B) and FP4 compressed (288 B) rows.
// - 2x-rate FP16-accumulate MMA (mma.m16n8k16.f16.f16.f16.f16) flushed to FP32 per 32-dim pair (QK^T) and per 32-key
//   tile (PV), hardware __expf softmax, and fused in-register inverse RoPE on dims 448..511.
template <bool kPacked>
__global__ void __launch_bounds__(kThreads, 1) mqa_tc_fused_kernel(MqaArgs a, bool sparse) {
    extern __shared__ __align__(128) unsigned char smraw[];
    constexpr int M = kBlockHeads;
    uint16_t* qh = reinterpret_cast<uint16_t*>(smraw);
    uint16_t* ks = qh + M * kLd;
    uint16_t* ph = ks + kMmaCells * kLd;
    float* sp = reinterpret_cast<float*>(ph + M * kPLd);   // [2][M][kSpLd]
    float* alpha_s = sp + 2 * M * kSpLd;
    float* l_s = alpha_s + M;
    int* row_ok = reinterpret_cast<int*>(l_s + M);

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int h0 = (int) blockIdx.x * M, t = (int) blockIdx.y;
    const int id = lane >> 3, r8 = lane & 7;
    const int rg = w & 1;
    const int kh = (w >> 1) & 1;
    const int cp = w >> 2;   // 0..3 (8 keys/warp)
    const int dq = w >> 1;   // 0..7 (64 dims/warp)
    const int c_load = tid >> 4, l16 = tid & 15;

    // Load scaled Q (32 x 512 floats = 4096 float4 = 8 float4/thread) -> FP16 in smem.
    const float4* qg4 = reinterpret_cast<const float4*>(a.q + ((size_t) t * kAttnHeads + h0) * kAttnHeadDim);
    const float sc_q = a.scale;
#pragma unroll
    for (int i = tid; i < M * (kAttnHeadDim / 4); i += kThreads) {
        const float4 v = qg4[i];
        const __half2 h01 = __floats2half2_rn(v.x * sc_q, v.y * sc_q);
        const __half2 h23 = __floats2half2_rn(v.z * sc_q, v.w * sc_q);
        const int h = i >> 7, e4 = i & 127;
        *reinterpret_cast<uint2*>(qh + h * kLd + e4 * 4) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    }

    float m[2], l[2];
    m[0] = a.sinks[h0 + w * 2];
    m[1] = a.sinks[h0 + w * 2 + 1];
    l[0] = 1.f;
    l[1] = 1.f;
    if (tid < M) l_s[tid] = 1.f;

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

    const int wn = a.win_n[t];
    const int64_t wstart = a.win_start[t];
    const int wcap = a.win_cap;
    const int n_sel = sparse ? a.n_sel : 0;
    const int comp_lim = sparse ? a.comp_limit[t] : 0;
    const int32_t* sel_row = sparse ? (a.sel + (size_t) t * n_sel) : nullptr;
    const uint8_t* win_base = static_cast<const uint8_t*>(a.win);
    const uint8_t* comp_base = static_cast<const uint8_t*>(a.comp);

    auto run_mma_tile = [&]() {
        // S = Q K^T (2x-rate FP16 MMA per 32-dim pair, flushed to FP32 every kk for <3e-4 accuracy).
        {
            float cf[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int kb = (kh * 16 + kk * 2) * 16;
                uint32_t b[4], ah0[4], ah1[4];
                ldsm4(b, ks + (cp * 8 + r8) * kLd + kb + id * 8);
                ldsm4(ah0, qh + (rg * 16 + (id & 1) * 8 + r8) * kLd + kb + (id >> 1) * 8);
                ldsm4(ah1, qh + (rg * 16 + (id & 1) * 8 + r8) * kLd + kb + 16 + (id >> 1) * 8);
                uint32_t ch[2] = {0u, 0u};
                mma16816_hacc(ch, ah0, b[0], b[1]);
                mma16816_hacc(ch, ah1, b[2], b[3]);
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&ch[0]));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&ch[1]));
                cf[0] += f0.x; cf[1] += f0.y; cf[2] += f1.x; cf[3] += f1.y;
            }
            const int row = rg * 16 + (lane >> 2);
            const int col = cp * 8 + (lane & 3) * 2;
            sp[(kh * M + row) * kSpLd + col] = cf[0];
            sp[(kh * M + row) * kSpLd + col + 1] = cf[1];
            sp[(kh * M + row + 8) * kSpLd + col] = cf[2];
            sp[(kh * M + row + 8) * kSpLd + col + 1] = cf[3];
        }
        __syncthreads();

        // Online softmax: 2 heads/warp, 1 lane/key; both heads' shfl reductions interleaved.
        const bool valid_lane = row_ok[lane] != 0;
        const int ha = w * 2, hb = ha + 1;
        const float sc0 = valid_lane ? (sp[ha * kSpLd + lane] + sp[(M + ha) * kSpLd + lane]) : -INFINITY;
        const float sc1 = valid_lane ? (sp[hb * kSpLd + lane] + sp[(M + hb) * kSpLd + lane]) : -INFINITY;
        float mx0 = sc0, mx1 = sc1;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
        }
        const float nm0 = fmaxf(m[0], mx0), nm1 = fmaxf(m[1], mx1);
        const float alpha0 = __expf(m[0] - nm0), alpha1 = __expf(m[1] - nm1);
        const float p0 = valid_lane ? __expf(sc0 - nm0) : 0.f;
        const float p1 = valid_lane ? __expf(sc1 - nm1) : 0.f;
        float sum0 = p0, sum1 = p1;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, o);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, o);
        }
        l[0] = l[0] * alpha0 + sum0; l[1] = l[1] * alpha1 + sum1;
        m[0] = nm0; m[1] = nm1;
        ph[ha * kPLd + lane] = __half_as_ushort(__float2half_rn(p0));
        ph[hb * kPLd + lane] = __half_as_ushort(__float2half_rn(p1));
        if (lane == 0) { alpha_s[ha] = alpha0; alpha_s[hb] = alpha1; l_s[ha] = l[0]; l_s[hb] = l[1]; }
        __syncthreads();

        // O = O * alpha + P V (2x-rate FP16 MMA per 32-key tile -> FP32 acc[]).
        {
            const float a0 = alpha_s[rg * 16 + (lane >> 2)], a1 = alpha_s[rg * 16 + (lane >> 2) + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j][0] *= a0; acc[j][1] *= a0;
                acc[j][2] *= a1; acc[j][3] *= a1;
            }
            uint32_t d[8][2];
#pragma unroll
            for (int j = 0; j < 8; ++j) d[j][0] = d[j][1] = 0u;
#pragma unroll
            for (int s2 = 0; s2 < 2; ++s2) {
                uint32_t ah[4];
                ldsm4(ah, ph + (rg * 16 + (id & 1) * 8 + r8) * kPLd + s2 * 16 + (id >> 1) * 8);
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    uint32_t b[4];
                    ldsm4t(b, ks + (s2 * 16 + (id & 1) * 8 + r8) * kLd + dq * 64 + jj * 16 + (id >> 1) * 8);
                    mma16816_hacc(d[2 * jj], ah, b[0], b[1]);
                    mma16816_hacc(d[2 * jj + 1], ah, b[2], b[3]);
                }
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d[j][0]));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d[j][1]));
                acc[j][0] += f0.x; acc[j][1] += f0.y;
                acc[j][2] += f1.x; acc[j][3] += f1.y;
            }
        }
    };

    // Phase 1: Window rows (FP8 packed or FP16).
    for (int j0 = 0; j0 < wn; j0 += kMmaCells) {
        __syncthreads();
        const int j = j0 + c_load;
        const bool vc = j < wn;
        int r = -1;
        if (vc) {
            r = (int) ((wstart + j) % wcap);
            if (r < 0) r += wcap;
        }
        if (l16 == 0) row_ok[c_load] = vc ? 1 : 0;
        uint16_t* dst = ks + c_load * kLd + l16 * 32;
        if constexpr (kPacked) {
            if (vc) {
                const uint8_t* row = win_base + (size_t) r * kWinRowBytes;
                const uint4 u0 = reinterpret_cast<const uint4*>(row)[l16 * 2];
                const uint4 u1 = reinterpret_cast<const uint4*>(row)[l16 * 2 + 1];
                const __half2 hs = __float2half2_rn(rows::ue8m0_value(row[kLatent + l16]));
                *reinterpret_cast<uint4*>(dst) = make_uint4(
                    e4m3x2_to_h2(u0.x & 0xffffu, hs), e4m3x2_to_h2(u0.x >> 16, hs),
                    e4m3x2_to_h2(u0.y & 0xffffu, hs), e4m3x2_to_h2(u0.y >> 16, hs));
                *reinterpret_cast<uint4*>(dst + 8) = make_uint4(
                    e4m3x2_to_h2(u0.z & 0xffffu, hs), e4m3x2_to_h2(u0.z >> 16, hs),
                    e4m3x2_to_h2(u0.w & 0xffffu, hs), e4m3x2_to_h2(u0.w >> 16, hs));
                *reinterpret_cast<uint4*>(dst + 16) = make_uint4(
                    e4m3x2_to_h2(u1.x & 0xffffu, hs), e4m3x2_to_h2(u1.x >> 16, hs),
                    e4m3x2_to_h2(u1.y & 0xffffu, hs), e4m3x2_to_h2(u1.y >> 16, hs));
                *reinterpret_cast<uint4*>(dst + 24) = make_uint4(
                    e4m3x2_to_h2(u1.z & 0xffffu, hs), e4m3x2_to_h2(u1.z >> 16, hs),
                    e4m3x2_to_h2(u1.w & 0xffffu, hs), e4m3x2_to_h2(u1.w >> 16, hs));
            } else {
                const uint4 z = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst) = z;
                *reinterpret_cast<uint4*>(dst + 8) = z;
                *reinterpret_cast<uint4*>(dst + 16) = z;
                *reinterpret_cast<uint4*>(dst + 24) = z;
            }
        } else {
            if (vc) {
                const uint4* src = reinterpret_cast<const uint4*>(win_base + (size_t) r * kAttnHeadDim * 2) + l16 * 4;
                *reinterpret_cast<uint4*>(dst) = src[0];
                *reinterpret_cast<uint4*>(dst + 8) = src[1];
                *reinterpret_cast<uint4*>(dst + 16) = src[2];
                *reinterpret_cast<uint4*>(dst + 24) = src[3];
            } else {
                const uint4 z = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst) = z;
                *reinterpret_cast<uint4*>(dst + 8) = z;
                *reinterpret_cast<uint4*>(dst + 16) = z;
                *reinterpret_cast<uint4*>(dst + 24) = z;
            }
        }
        __syncthreads();
        run_mma_tile();
    }

    // Phase 2: Selected compressed rows (FP4 packed or FP16).
    if constexpr (kPacked) {
        // Prefetch: the next compressed tile's raw words are loaded into registers across the current tile's compute.
        struct CompRaw { int r; uint4 q; uint16_t sc16; };   // raw payload of one compressed tile row slice; r < 0 => invalid/padding
        auto fetch_comp = [&](int j0) {
            int rr = -1;
            const int j = j0 + c_load;
            if (j < n_sel) {
                const int idc = sel_row[j];
                if (idc >= 0 && idc < comp_lim) rr = idc;
            }
            uint4 q = make_uint4(0, 0, 0, 0);
            uint16_t sc = 0;
            if (rr >= 0) {
                const uint8_t* row = comp_base + (size_t) rr * kCompRowBytes;
                q = reinterpret_cast<const uint4*>(row)[l16];
                sc = reinterpret_cast<const uint16_t*>(row + kLatent / 2)[l16];
            }
            return CompRaw{rr, q, sc};
        };
        auto store_comp = [&](const CompRaw& f) {
            if (l16 == 0) row_ok[c_load] = f.r >= 0 ? 1 : 0;
            uint16_t* dst = ks + c_load * kLd + l16 * 32;
            if (f.r >= 0) {
                const uint16_t sc16 = f.sc16;
                const __half2 hs0 = __half2half2(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) (sc16 & 0xffu), __NV_E4M3)));
                const __half2 hs1 = __half2half2(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) (sc16 >> 8), __NV_E4M3)));
                *reinterpret_cast<uint4*>(dst) = fp4x8_to_h8(f.q.x, hs0);
                *reinterpret_cast<uint4*>(dst + 8) = fp4x8_to_h8(f.q.y, hs0);
                *reinterpret_cast<uint4*>(dst + 16) = fp4x8_to_h8(f.q.z, hs1);
                *reinterpret_cast<uint4*>(dst + 24) = fp4x8_to_h8(f.q.w, hs1);
            } else {
                const uint4 z = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst) = z;
                *reinterpret_cast<uint4*>(dst + 8) = z;
                *reinterpret_cast<uint4*>(dst + 16) = z;
                *reinterpret_cast<uint4*>(dst + 24) = z;
            }
        };
        if (n_sel > 0) {
            CompRaw f = fetch_comp(0);
            for (int j0 = 0; j0 < n_sel; j0 += kMmaCells) {
                const bool any = __syncthreads_or(f.r >= 0);   // protect ks from the previous PV + skip vote for the prefetched tile
                if (!any) {
                    if (j0 + kMmaCells < n_sel) f = fetch_comp(j0 + kMmaCells);
                    continue;
                }
                store_comp(f);
                __syncthreads();                               // ks and row_ok ready for run_mma_tile
                if (j0 + kMmaCells < n_sel) f = fetch_comp(j0 + kMmaCells);   // next tile's loads in flight across run_mma_tile
                run_mma_tile();
            }
        }
    } else {
        for (int j0 = 0; j0 < n_sel; j0 += kMmaCells) {
            const int j = j0 + c_load;
            int r = -1;
            if (j < n_sel) {
                const int id_c = sel_row[j];
                if (id_c >= 0 && id_c < comp_lim) r = id_c;
            }
            const bool any = __syncthreads_or(r >= 0);
            if (!any) continue;
            if (l16 == 0) row_ok[c_load] = r >= 0 ? 1 : 0;
            uint16_t* dst = ks + c_load * kLd + l16 * 32;
            if constexpr (kPacked) {
                if (r >= 0) {
                    const uint8_t* row = comp_base + (size_t) r * kCompRowBytes;
                    const uint4 q = reinterpret_cast<const uint4*>(row)[l16];
                    const uint16_t sc16 = reinterpret_cast<const uint16_t*>(row + kLatent / 2)[l16];
                    const __half2 hs0 = __half2half2(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) (sc16 & 0xffu), __NV_E4M3)));
                    const __half2 hs1 = __half2half2(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) (sc16 >> 8), __NV_E4M3)));
                    *reinterpret_cast<uint4*>(dst) = fp4x8_to_h8(q.x, hs0);
                    *reinterpret_cast<uint4*>(dst + 8) = fp4x8_to_h8(q.y, hs0);
                    *reinterpret_cast<uint4*>(dst + 16) = fp4x8_to_h8(q.z, hs1);
                    *reinterpret_cast<uint4*>(dst + 24) = fp4x8_to_h8(q.w, hs1);
                } else {
                    const uint4 z = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(dst) = z;
                    *reinterpret_cast<uint4*>(dst + 8) = z;
                    *reinterpret_cast<uint4*>(dst + 16) = z;
                    *reinterpret_cast<uint4*>(dst + 24) = z;
                }
            } else {
                if (r >= 0) {
                    const uint4* src = reinterpret_cast<const uint4*>(comp_base + (size_t) r * kAttnHeadDim * 2) + l16 * 4;
                    *reinterpret_cast<uint4*>(dst) = src[0];
                    *reinterpret_cast<uint4*>(dst + 8) = src[1];
                    *reinterpret_cast<uint4*>(dst + 16) = src[2];
                    *reinterpret_cast<uint4*>(dst + 24) = src[3];
                } else {
                    const uint4 z = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(dst) = z;
                    *reinterpret_cast<uint4*>(dst + 8) = z;
                    *reinterpret_cast<uint4*>(dst + 16) = z;
                    *reinterpret_cast<uint4*>(dst + 24) = z;
                }
            }
            __syncthreads();
            run_mma_tile();
        }
    }

    __syncthreads();
    // Normalize, apply fused inverse RoPE on dims 448..511 (dq == 7), and store float2 to a.out.
    const int row = rg * 16 + (lane >> 2);
    const float i0 = 1.f / l_s[row], i1 = 1.f / l_s[row + 8];
    const float pos_f = (float) a.pos[t];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int dd = dq * 64 + j * 8 + (lane & 3) * 2;
        float x0 = acc[j][0] * i0, x1 = acc[j][1] * i0;
        float y0 = acc[j][2] * i1, y1 = acc[j][3] * i1;
        if (dq == 7) {
            const float step = a.rope.step[(dd - kAttnNopeDim) >> 1];
            float s, c;
            sincosf(pos_f * step, &s, &c);
            c *= a.rope.mscale;
            s *= -a.rope.mscale;   // inverse rotation
            rotate_pair_cs(x0, x1, c, s);
            rotate_pair_cs(y0, y1, c, s);
        }
        *reinterpret_cast<float2*>(a.out + ((size_t) t * kAttnHeads + h0 + row) * kAttnHeadDim + dd) = make_float2(x0, x1);
        *reinterpret_cast<float2*>(a.out + ((size_t) t * kAttnHeads + h0 + row + 8) * kAttnHeadDim + dd) = make_float2(y0, y1);
    }
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) basalt::throw_runtime("%s: %s", what, cudaGetErrorString(e));
}

template <bool kPacked>
void launch_fused(const MqaArgs& a, bool sparse, cudaStream_t s) {
    static std::atomic<bool> attr[64];   // the shared-memory opt-in is per device
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64 || !attr[dev].load(std::memory_order_acquire)) {
        cudaFuncSetAttribute(mqa_tc_fused_kernel<kPacked>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kSmemBytes);
        if (dev >= 0 && dev < 64) attr[dev].store(true, std::memory_order_release);
    }
    mqa_tc_fused_kernel<kPacked><<<dim3(kAttnHeads / kBlockHeads, a.n_tokens), kThreads, kSmemBytes, s>>>(a, sparse);
    check("mqa_tc_fused");
}

}  // namespace

void sparse_mqa_tc(const MqaArgs& a, float* workspace, void* stream) {
    (void) workspace;
    const bool packed = a.win_type == LatentType::Fp8;
    if (a.n_tokens < 1 || a.n_sel > 512 || a.n_sel < 0 || (a.win_type != LatentType::Fp8 && a.win_type != LatentType::F16) ||
        (a.sel && a.n_sel > 0 && a.comp_type != (packed ? LatentType::Fp4 : LatentType::F16)))
        basalt::throw_invalid("sparse_mqa_tc: arguments");
    cudaStream_t s = (cudaStream_t) stream;
    const bool sparse = a.sel != nullptr && a.n_sel > 0;
    if (packed) launch_fused<true>(a, sparse, s);
    else launch_fused<false>(a, sparse, s);
}

}  // namespace basalt::models::deepseek41
