// Router: adapted from the gating and top-k selection of build_moe_ffn in llama.cpp (src/llama-graph.cpp): sqrt-softplus or
// sigmoid scores, a bias for the choice, the unbiased scores of the chosen normalised.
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
#include "basalt/kernels/router.hpp"

#include "basalt/kernels/pdl.hpp"
#include "sm_count_cache.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace basalt::kernels {
namespace {

constexpr int kMaxTok = 8;          // tokens per logits launch
constexpr int kLogitThreads = 256;  // one block per gate row
constexpr int kMaxVec = 8;          // float4 per thread: n_embd <= 4 * kMaxVec * kLogitThreads
constexpr int kMaxExpert = 512;
constexpr int kRowsMinTok = 64;     // tokens from which a launch takes several gate rows a block
constexpr int kWideTok = 32;        // tokens from which a 2304-wide launch takes 8 gate rows a block (a batch window)
constexpr int kXregWindowTok = 17;  // tokens from which a BF16 gate's batch window takes the register-cached path
constexpr int kBatchRows = 128;     // the rows of the widest batch window

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ float4 load_w4(const float* __restrict__ p, int i) {
    return reinterpret_cast<const float4*>(p)[i];
}
__device__ __forceinline__ float4 load_w4(const uint16_t* __restrict__ p, int i) {
    const uint2 u = reinterpret_cast<const uint2*>(p)[i];
    return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
                       __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
}

__device__ __forceinline__ float4 ld_cs_f4(const void* p) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

// G gate rows per block for 5120-wide FP32 rows (5 float4s per thread), c-outer streaming over gate with cache-streaming
// loads so each activation float4 is read once for G rows and each weight float4 once for NT tokens. Stages the first
// column group of immutable gate weights ahead of pdl_wait() so weight fetches overlap the producer's tail. Preserves
// router_logits_row's exact per-thread/warp summation order bit-for-bit.
template <int G, int NT>
__global__ void __launch_bounds__(kLogitThreads)
router_logits_5120_kernel(const float* x, const float* __restrict__ gate, int n_expert, float* __restrict__ logits) {
    constexpr int n_embd = 5120;
    constexpr int kWarps = kLogitThreads / 32;
    __shared__ float red[G][NT][kWarps];
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r0 = (int) blockIdx.x * G;
    float4 w0[G];
#pragma unroll
    for (int g = 0; g < G; ++g)
        w0[g] = ld_cs_f4(reinterpret_cast<const float4*>(gate + (size_t) (r0 + g) * n_embd) + tid);
    pdl_wait();
    pdl_launch_dependents();
    float acc[G][NT] = {};
#pragma unroll
    for (int c = 0; c < 5; ++c) {
        const int i = tid + c * kLogitThreads;
        float4 vx[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) vx[t] = reinterpret_cast<const float4*>(x + (size_t) t * n_embd)[i];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float4 wg =
                (c == 0) ? w0[g] : ld_cs_f4(reinterpret_cast<const float4*>(gate + (size_t) (r0 + g) * n_embd) + i);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                acc[g][t] = fmaf(wg.x, vx[t].x, acc[g][t]);
                acc[g][t] = fmaf(wg.y, vx[t].y, acc[g][t]);
                acc[g][t] = fmaf(wg.z, vx[t].z, acc[g][t]);
                acc[g][t] = fmaf(wg.w, vx[t].w, acc[g][t]);
            }
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float sum = warp_sum(acc[g][t]);
            if (lane == 0) red[g][t][warp] = sum;
        }
    }
    __syncthreads();
    if (tid < G * NT) {
        const int g = tid / NT, t = tid % NT;
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < kWarps; ++i) s += red[g][t][i];
        logits[(size_t) t * n_expert + r0 + g] = s;
    }
}

// Stage: one gate row against up to kMaxTok token vectors. The row is loaded once into registers, each thread owns
// fixed columns, and the warp and block sums run in a fixed order for every token.
template <typename W, int NV>
__device__ void router_logits_row(const W* __restrict__ gate_row, const float* __restrict__ x, int n_embd,
                                  int n_tokens, float* __restrict__ logits, int n_expert, int row, float* red) {
    // Full groups of columns need no per-thread bounds checks.
    constexpr int count = NV ? NV : kMaxVec;
    const int n4 = n_embd >> 2;
    float4 w[count];
#pragma unroll
    for (int c = 0; c < count; ++c) {
        const int i = threadIdx.x + c * kLogitThreads;
        if (NV || i < n4) w[c] = load_w4(gate_row, i);
    }
    // the gate row is constant: it is read while the kernel before finishes (inside a PdlScope)
    pdl_wait();
    pdl_launch_dependents();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int t = 0; t < kMaxTok; ++t) {
        if (t >= n_tokens) break;
        const float4* xv = reinterpret_cast<const float4*>(x + (size_t) t * n_embd);
        float acc = 0.f;
#pragma unroll
        for (int c = 0; c < count; ++c) {
            const int i = threadIdx.x + c * kLogitThreads;
            if (NV || i < n4) {
                const float4 v = xv[i];
                acc = fmaf(w[c].x, v.x, acc);
                acc = fmaf(w[c].y, v.y, acc);
                acc = fmaf(w[c].z, v.z, acc);
                acc = fmaf(w[c].w, v.w, acc);
            }
        }
        acc = warp_sum(acc);
        if (lane == 0) red[t * (kLogitThreads / 32) + warp] = acc;
    }
    __syncthreads();
    if (threadIdx.x < n_tokens) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < kLogitThreads / 32; ++i) s += red[threadIdx.x * (kLogitThreads / 32) + i];
        logits[(size_t) threadIdx.x * n_expert + row] = s;
    }
}

template <typename W, int NV = 0>
__global__ void __launch_bounds__(kLogitThreads)
router_logits_kernel(const float* __restrict__ x, const W* __restrict__ gate, int n_embd, int n_expert,
                     int n_tokens, float* __restrict__ logits) {
    __shared__ float red[kMaxTok * (kLogitThreads / 32)];
    const int row = blockIdx.x;
    // blockIdx.y: a group of kMaxTok tokens of the launch
    const int t0 = blockIdx.y * kMaxTok;
    router_logits_row<W, NV>(gate + (size_t) row * n_embd, x + (size_t) t0 * n_embd, n_embd, min(kMaxTok, n_tokens - t0),
                             logits + (size_t) t0 * n_expert, n_expert, row, red);
}

// router_logits_row<uint16_t, 3> for 3072-wide BF16 rows, one to four tokens, 512 experts: three packed uint2 groups a
// lane cover a gate row exactly. Only these immutable weights are staged across the launch dependency (plain
// ld.global, issued before the wait); the token reads stay after it, and each sum keeps router_logits_row's order.
template <int NT>
__global__ void __launch_bounds__(kLogitThreads, 2)
router_early_3072_kernel(const float* __restrict__ x, const uint16_t* __restrict__ gate, float* __restrict__ logits) {
    __shared__ float red[NT * (kLogitThreads / 32)];
    const int row = blockIdx.x;
    const auto* weights = reinterpret_cast<const uint2*>(gate + (size_t) row * 3072);
    uint2 bits[3];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const uint2* p = weights + threadIdx.x + kLogitThreads * c;
        asm volatile("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(bits[c].x), "=r"(bits[c].y) : "l"(p) : "memory");
    }
    pdl_wait();
    pdl_launch_dependents();
    float4 w[3];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const uint2 u = bits[c];
        w[c] = make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
                           __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float4* xv = reinterpret_cast<const float4*>(x + (size_t) t * 3072);
        float acc = 0.f;
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const float4 v = xv[threadIdx.x + c * kLogitThreads];
            acc = fmaf(w[c].x, v.x, acc);
            acc = fmaf(w[c].y, v.y, acc);
            acc = fmaf(w[c].z, v.z, acc);
            acc = fmaf(w[c].w, v.w, acc);
        }
        acc = warp_sum(acc);
        if (lane == 0) red[t * (kLogitThreads / 32) + warp] = acc;
    }
    __syncthreads();
    if (threadIdx.x < NT) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < kLogitThreads / 32; ++i) s += red[threadIdx.x * (kLogitThreads / 32) + i];
        logits[(size_t) threadIdx.x * 512 + row] = s;
    }
}

// One gate row a block for 3072-wide BF16 rows: router_logits_row without ragged bounds, the token count specialized.
template <int NT>
__global__ void __launch_bounds__(kLogitThreads, 2)
router_logits_3072_kernel(const float* __restrict__ x, const uint16_t* __restrict__ gate, float* __restrict__ logits) {
    __shared__ float red[NT * (kLogitThreads / 32)];
    const int row = blockIdx.x;
    router_logits_row<uint16_t, 3>(gate + (size_t) row * 3072, x, 3072, NT, logits, 512, row, red);
}

// The sums of 32 values across a warp's lanes, one value left a lane: lane l ends with the sum over the lanes of a[l].
// Each stage pairs the lanes xor 16, 8, 4, 2, 1 like warp_sum does and adds the same two numbers, so the bits are warp_sum's,
// but a lane trades half of its values for the partner's other half instead of shuffling all of them: 31 shuffles for the 32
// values where warp_sum takes 160.
__device__ __forceinline__ void warp_sums32(float (&a)[32], int lane) {
#define BASALT_SUMS_STAGE(N, MASK)                                        \
    {                                                                      \
        const bool hi = (lane & (MASK)) != 0;                              \
        _Pragma("unroll") for (int i = 0; i < (N); ++i) {                  \
            const float send = hi ? a[i] : a[i + (N)];                     \
            const float keep = hi ? a[i + (N)] : a[i];                     \
            a[i] = keep + __shfl_xor_sync(0xffffffffu, send, (MASK));      \
        }                                                                  \
    }
    BASALT_SUMS_STAGE(16, 16)
    BASALT_SUMS_STAGE(8, 8)
    BASALT_SUMS_STAGE(4, 4)
    BASALT_SUMS_STAGE(2, 2)
    BASALT_SUMS_STAGE(1, 1)
#undef BASALT_SUMS_STAGE
}

// The same logits, MT token vectors held in registers per thread while sweeping e_per_block gate rows from L2:
// x is read once (or a few times for smaller T) instead of once per small expert group. Each (row, token) sum runs in
// router_logits_row's exact order (thread columns, then the warp tree, then the warps in order), so the bits match.
// A thread keeps 32 / MT experts' partial sums for its MT tokens (32 values), and the warp trees of all 32 run together.
template <typename W, int NV, int MT>
__device__ void router_logits_xreg_stage(const float* __restrict__ x, const W* __restrict__ gate, int n_embd,
                                         int n_expert, int n_tokens, int e_per_block, int bx, int by,
                                         float* __restrict__ logits, float (*red)[kLogitThreads / 32][MT][32]) {
    constexpr int kWarps = kLogitThreads / 32;
    constexpr int kEB = 32 / MT;   // experts a thread runs at once
    static_assert(32 % MT == 0, "router_logits_xreg_stage: MT tokens and 32 / MT experts fill a warp's 32 values");

    const int e0 = bx * e_per_block;
    const int e1 = min(e0 + e_per_block, n_expert);
    const int t0 = by * MT;
    const int nt = min(MT, n_tokens - t0);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;

    float4 xv[MT][NV];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t < nt) {
            const float4* xr = reinterpret_cast<const float4*>(x + (size_t) (t0 + t) * n_embd);
#pragma unroll
            for (int c = 0; c < NV; ++c) xv[t][c] = xr[threadIdx.x + c * kLogitThreads];
        } else {
#pragma unroll
            for (int c = 0; c < NV; ++c) xv[t][c] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }

    int par = 0;
    for (int eb = e0; eb < e1; eb += 32, par ^= 1) {
#pragma unroll 1
        for (int sb = 0; sb < MT; ++sb) {
            if (eb + sb * kEB >= e1) break;
            float acc[32];
#pragma unroll
            for (int g = 0; g < kEB; ++g) {
                const W* ge = gate + (size_t) min(eb + sb * kEB + g, e1 - 1) * n_embd;
#pragma unroll
                for (int t = 0; t < MT; ++t) acc[g * MT + t] = 0.f;
#pragma unroll
                for (int c = 0; c < NV; ++c) {
                    const float4 wc = load_w4(ge, threadIdx.x + c * kLogitThreads);
#pragma unroll
                    for (int t = 0; t < MT; ++t) {
                        float v = acc[g * MT + t];
                        v = fmaf(wc.x, xv[t][c].x, v);
                        v = fmaf(wc.y, xv[t][c].y, v);
                        v = fmaf(wc.z, xv[t][c].z, v);
                        v = fmaf(wc.w, xv[t][c].w, v);
                        acc[g * MT + t] = v;
                    }
                }
            }
            warp_sums32(acc, lane);
            red[par][warp][sb][lane] = acc[0];   // the sum of this warp's lanes for value `lane` = (expert g, token t)
        }
        __syncthreads();
#pragma unroll
        for (int idx = threadIdx.x; idx < MT * 32; idx += kLogitThreads) {
            const int sb = idx >> 5, l = idx & 31;
            const int e = eb + sb * kEB + l / MT, t = l % MT;
            if (e < e1 && t < nt) {
                float sum = 0.f;
#pragma unroll
                for (int i = 0; i < kWarps; ++i) sum += red[par][i][sb][l];
                logits[(size_t) (t0 + t) * n_expert + e] = sum;
            }
        }
    }
}

template <typename W, int NV, int MT>
__global__ void __launch_bounds__(kLogitThreads)
router_logits_xreg_kernel(const float* __restrict__ x, const W* __restrict__ gate, int n_embd, int n_expert,
                          int n_tokens, int e_per_block, float* __restrict__ logits) {
    __shared__ float red[2][kLogitThreads / 32][MT][32];
    router_logits_xreg_stage<W, NV, MT>(x, gate, n_embd, n_expert, n_tokens, e_per_block, (int) blockIdx.x,
                                        (int) blockIdx.y, logits, red);
}

__device__ __forceinline__ float sqrt_softplus(float x) {
    const float sp = x > 20.f ? x : logf(1.f + expf(x));
    return sqrtf(sp);
}

__device__ __forceinline__ float score(float x, int gate) {
    return gate == 0 ? sqrt_softplus(x) : gate == 1 ? 1.f / (1.f + expf(-x)) : x;
}

// Shared memory of one token's selection.
struct SelectScratch {
    float wmax[kMaxExpert / 32];   // each warp's largest biased score
    float lb[kMaxExpert];          // the candidates' biased scores and experts, in no particular order
    int le[kMaxExpert];
    float thr;
    int n;
    float sel[16];
};

// Stage: one token, one thread per expert. An expert's rank counts the experts ahead of it (higher biased score, or
// equal and a lower index); ranks below k are the selection, in rank order. The k-th largest warp maximum bounds the
// k-th score from below (k distinct experts reach it), so only experts at or above it can rank below k, and they are
// ranked among themselves.
// kPrior (--route-prior): the experts `held` holds gain `prior` on the score the rank is taken from; their weights stay s.
template <bool kPrior, bool kSigmoid10 = false>
__device__ void router_select_token(const float* __restrict__ logits, const float* __restrict__ bias, int n_expert,
                                    int k, float scale, int gate, int32_t* __restrict__ ids, float* __restrict__ weights,
                                    SelectScratch& sh, const ResidentTabs& held, float prior) {
    if constexpr (kSigmoid10) {
        n_expert = 512;
        k = 10;
        gate = (int) RouterGate::Sigmoid;
    }
    // the block is whole warps (blockDim.x = n_expert rounded up to 32); the threads past n_expert are padding that scores
    // -inf, is never read from the logits or the bias, and ranks behind every real expert
    const int e = threadIdx.x, lane = e & 31, warp = e >> 5, nw = kSigmoid10 ? 16 : (blockDim.x >> 5);
    float s = 0.f, b = -INFINITY;
    if (kSigmoid10 || e < n_expert) {
        s = score(logits[e], gate);
        b = bias ? s + bias[e] : s;
        if (kPrior && held.held(e)) b += prior;
        if (isnan(b)) { b = -INFINITY; s = 0.f; }
    }
    float m = b;
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) sh.wmax[warp] = m;
    if (e == 0) sh.n = 0;
    __syncthreads();
    // Every lane still has its warp maximum. Rank it against all other warps in one vote.
    static_assert(kMaxExpert / 32 <= 32);
    if (nw >= k) {
        const float v = lane < nw ? sh.wmax[lane] : -INFINITY;
        const unsigned ahead = __ballot_sync(0xffffffffu, v > m || (v == m && lane < warp));
        if (lane == 0 && __popc(ahead) == k - 1) sh.thr = m;
    }
    __syncthreads();
    const bool cand = nw < k || b >= sh.thr;
    if (nw < k) {
        sh.lb[e] = b;
        sh.le[e] = e;
        if (e == 0) sh.n = blockDim.x;
    } else if (cand) {
        const int i = atomicAdd(&sh.n, 1);
        sh.lb[i] = b;
        sh.le[i] = e;
    }
    if constexpr (kSigmoid10) {
        __shared__ float unbiased[512];
        if (cand) unbiased[e] = s;
        __syncthreads();
        for (int i = warp; i < sh.n; i += 16) {
            const float v = sh.lb[i];
            const int id = sh.le[i];
            int rank = 0;
            for (int base = 0; base < sh.n; base += 32) {
                const int j = base + lane;
                const bool ahead = j < sh.n && (sh.lb[j] > v || (sh.lb[j] == v && sh.le[j] < id));
                rank += __popc(__ballot_sync(0xffffffffu, ahead));
                if (rank >= k) break;
            }
            if (rank < k && lane == 0) {
                sh.sel[rank] = unbiased[id];
                ids[rank] = id;
            }
        }
        __syncthreads();
        if (e < k) {
            float sum = 0.f;
#pragma unroll
            for (int r = 0; r < 10; ++r) sum += sh.sel[r];
            weights[e] = sh.sel[e] / (sum + 1e-20f) * scale;
        }
        return;
    }
    __syncthreads();
    if (cand) {
        int rank = 0;
        for (int j = 0; j < sh.n; ++j) rank += (sh.lb[j] > b) | ((sh.lb[j] == b) & (sh.le[j] < e));
        if (rank < k) {
            sh.sel[rank] = s;
            ids[rank] = e;
        }
    }
    __syncthreads();
    // A lane per selected rank. Every lane folds the same scores in rank order.
    if (e >= k) return;
    if (gate == 2) {   // softmax over the chosen logits, the largest first
        float sum = 0.f;
        for (int r = 0; r < k; ++r) sum += expf(sh.sel[r] - sh.sel[0]);
        weights[e] = expf(sh.sel[e] - sh.sel[0]) / sum * scale;
    } else {
        float sum = 0.f;
        for (int r = 0; r < k; ++r) sum += sh.sel[r];
        if (isfinite(sum)) {
            const float denom = sum + 1e-20f;
            weights[e] = sh.sel[e] / denom * scale;
        } else {
            int n_inf = 0;
            for (int r = 0; r < k; ++r) n_inf += isinf(sh.sel[r]);
            if (n_inf > 0) {
                const float w_inf = scale / (float) n_inf;
                weights[e] = isinf(sh.sel[e]) ? w_inf : 0.f;
            } else {
                double dsum = 0.0;
                for (int r = 0; r < k; ++r) dsum += (double) sh.sel[r];
                const double denom = dsum + 1e-20;
                weights[e] = (float) ((double) sh.sel[e] / denom) * scale;
            }
        }
    }
}

// Selection and latent projection read the same residual but do not depend on each other: blocks [0, nt) are the
// 512-way top-10 choice of one token each (router_select_kernel<false, true>'s bits), the rest project R latent rows a
// half-block (two independent 256-lane tiles a block) in native_bf16.cu's 3072-input column order (bf16_gemv_fp32_mmvf's
// bits). That file builds with --use_fast_math, so every multiply-add and sum here is the explicit FTZ instruction.
// Only the immutable latent weights are read before the wait. No early launch_dependents: a dependent starts when the
// whole grid has finished, so it never sees a partial choice or projection.
__device__ __forceinline__ float route_sum(float a, float b) {
    float v;
    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(v) : "f"(a), "f"(b));
    return v;
}

__device__ __forceinline__ float route_mac(float a, float b, float c) {
    float v;
    asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(v) : "f"(a), "f"(b), "f"(c));
    return v;
}

template <int NT, int R, int Tiles>
__global__ void __launch_bounds__(512, 2)
router_latent_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int nt, float scale,
                     int32_t* __restrict__ ids, float* __restrict__ weights, const float* __restrict__ x,
                     const uint16_t* __restrict__ w, float* __restrict__ y) {
    const int b = blockIdx.x;
    if (b < nt) {
        pdl_wait();
        __shared__ SelectScratch sh;
        router_select_token<false, true>(logits + b * 512, bias, 512, 10, scale, (int) RouterGate::Sigmoid, ids + b * 10,
                                         weights + b * 10, sh, ResidentTabs{}, 0.f);
        return;
    }
    constexpr int items = R * NT;
    const int half = threadIdx.x >> 8, t = threadIdx.x & 255, lane = t & 31;
    constexpr int blocks = 768 / (2 * R);
    const int tile = Tiles == 1 ? 0 : (b - nt) / blocks;
    const int r0 = ((b - nt - tile * blocks) * 2 + half) * R;
    x += tile * NT * 3072;
    y += tile * NT * 768;
    uint32_t wd[R][6];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int i = 0; i < 6; ++i) wd[r][i] = reinterpret_cast<const uint32_t*>(w + (r0 + r) * 3072)[t + i * 256];
    pdl_wait();
    float acc[items] = {};
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        float2 v[NT];
#pragma unroll
        for (int k = 0; k < NT; ++k) v[k] = reinterpret_cast<const float2*>(x + k * 3072)[t + i * 256];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float a = __uint_as_float(wd[r][i] << 16), d = __uint_as_float(wd[r][i] & 0xffff0000u);
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                acc[r * NT + k] = route_mac(a, v[k].x, acc[r * NT + k]);
                acc[r * NT + k] = route_mac(d, v[k].y, acc[r * NT + k]);
            }
        }
    }
    // mmvf_warp_sum's xor butterfly, then the eight warp results in the original's second tree (its two zero-lane steps
    // included).
    __shared__ float part[2][items][9];
#pragma unroll
    for (int j = 0; j < items; ++j) {
        float s = acc[j];
#pragma unroll
        for (int d = 16; d; d >>= 1) s = route_sum(s, __shfl_xor_sync(~0u, s, d));
        if (lane == 0) part[half][j][t >> 5] = s;
    }
    __syncthreads();
    if (t < items) {
        float q[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) q[i] = route_sum(route_sum(part[half][t][i], 0.f), 0.f);
        y[(t % NT) * 768 + r0 + t / NT] = route_sum(route_sum(route_sum(q[0], q[4]), route_sum(q[2], q[6])),
                                                    route_sum(route_sum(q[1], q[5]), route_sum(q[3], q[7])));
    }
}

template <bool kPrior, bool kSigmoid10 = false>
__global__ void router_select_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int n_expert,
                                     int k, float scale, int gate, int32_t* __restrict__ ids, float* __restrict__ weights,
                                     ResidentTabs held, float prior) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ SelectScratch sh;
    const int t = blockIdx.x;
    router_select_token<kPrior, kSigmoid10>(logits + (size_t) t * n_expert, bias, n_expert, k, scale, gate,
                                            ids + (size_t) t * k, weights + (size_t) t * k, sh, held, prior);
}

// G gate rows per block for n_embd == 2304 (576 float4s = 2 * 256 + 64) with PDL overlap: a block reads its tokens'
// activations once for G rows (2 for a decode window, 8 for a batch window, where those reads bound the launch) while
// preserving router_logits_row's exact FP32 summation order bit-for-bit, whatever G.
template <int G>
__global__ void __launch_bounds__(kLogitThreads)
router_logits_2304_kernel(const float* __restrict__ x, const float* __restrict__ gate, int n_expert, int n_tokens,
                          float* __restrict__ logits) {
    constexpr int n_embd = 2304, n4 = n_embd >> 2;
    __shared__ float red[G][kMaxTok * (kLogitThreads / 32)];
    const int r0 = blockIdx.x * G, t0 = blockIdx.y * kMaxTok, nt = min(kMaxTok, n_tokens - t0);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float4 w[G][3];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float4* gr = reinterpret_cast<const float4*>(gate + (size_t) (r0 + g) * n_embd);
        w[g][0] = gr[tid];
        w[g][1] = gr[tid + kLogitThreads];
        if (tid + 2 * kLogitThreads < n4) w[g][2] = gr[tid + 2 * kLogitThreads];
    }
    pdl_wait();
    pdl_launch_dependents();
    for (int t = 0; t < nt; ++t) {
        const float4* xv = reinterpret_cast<const float4*>(x + (size_t) (t0 + t) * n_embd);
        float acc[G] = {};
        const float4 v0 = xv[tid];
        const float4 v1 = xv[tid + kLogitThreads];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            acc[g] = fmaf(w[g][0].x, v0.x, acc[g]);
            acc[g] = fmaf(w[g][0].y, v0.y, acc[g]);
            acc[g] = fmaf(w[g][0].z, v0.z, acc[g]);
            acc[g] = fmaf(w[g][0].w, v0.w, acc[g]);
            acc[g] = fmaf(w[g][1].x, v1.x, acc[g]);
            acc[g] = fmaf(w[g][1].y, v1.y, acc[g]);
            acc[g] = fmaf(w[g][1].z, v1.z, acc[g]);
            acc[g] = fmaf(w[g][1].w, v1.w, acc[g]);
        }
        if (tid + 2 * kLogitThreads < n4) {
            const float4 v2 = xv[tid + 2 * kLogitThreads];
#pragma unroll
            for (int g = 0; g < G; ++g) {
                acc[g] = fmaf(w[g][2].x, v2.x, acc[g]);
                acc[g] = fmaf(w[g][2].y, v2.y, acc[g]);
                acc[g] = fmaf(w[g][2].z, v2.z, acc[g]);
                acc[g] = fmaf(w[g][2].w, v2.w, acc[g]);
            }
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float sum = warp_sum(acc[g]);
            if (lane == 0) red[g][t * (kLogitThreads / 32) + warp] = sum;
        }
    }
    __syncthreads();
    static_assert(G * kMaxTok <= kLogitThreads, "a thread a row and token");
    const int g = tid / kMaxTok, t = tid % kMaxTok;
    if (g < G && t < nt) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < kLogitThreads / 32; ++i) s += red[g][t * (kLogitThreads / 32) + i];
        logits[(size_t) (t0 + t) * n_expert + r0 + g] = s;
    }
}

// G gate rows per block for BF16 gates of n_embd == 3072 (768 packed uint2s = 3 * 256: no bounds checks): the rows' 24
// bytes a thread held packed in registers before the wait, a block's tokens read once for its G rows (2 for one token,
// 4 for a window), each (row, token) sum in router_logits_row's exact order, so router_logits_kernel<uint16_t>'s bits.
template <int G>
__global__ void __launch_bounds__(kLogitThreads)
router_logits_3072_bf16_kernel(const float* __restrict__ x, const uint16_t* __restrict__ gate, int n_expert,
                               int n_tokens, float* __restrict__ logits) {
    constexpr int n_embd = 3072;
    static_assert(n_embd / 4 == 3 * kLogitThreads, "three uint2 of a row a thread");
    __shared__ float red[G][kMaxTok * (kLogitThreads / 32)];
    const int r0 = blockIdx.x * G, t0 = blockIdx.y * kMaxTok, nt = min(kMaxTok, n_tokens - t0);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    uint2 w[G][3];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const uint2* gr = reinterpret_cast<const uint2*>(gate + (size_t) (r0 + g) * n_embd);
#pragma unroll
        for (int c = 0; c < 3; ++c) w[g][c] = gr[tid + c * kLogitThreads];
    }
    pdl_wait();
    pdl_launch_dependents();
    for (int t = 0; t < nt; ++t) {
        const float4* xv = reinterpret_cast<const float4*>(x + (size_t) (t0 + t) * n_embd);
        const float4 v[3] = {xv[tid], xv[tid + kLogitThreads], xv[tid + 2 * kLogitThreads]};
        float acc[G] = {};
#pragma unroll
        for (int c = 0; c < 3; ++c) {
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const uint2 u = w[g][c];
                acc[g] = fmaf(__uint_as_float(u.x << 16), v[c].x, acc[g]);
                acc[g] = fmaf(__uint_as_float(u.x & 0xffff0000u), v[c].y, acc[g]);
                acc[g] = fmaf(__uint_as_float(u.y << 16), v[c].z, acc[g]);
                acc[g] = fmaf(__uint_as_float(u.y & 0xffff0000u), v[c].w, acc[g]);
            }
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float sum = warp_sum(acc[g]);
            if (lane == 0) red[g][t * (kLogitThreads / 32) + warp] = sum;
        }
    }
    __syncthreads();
    static_assert(G * kMaxTok <= kLogitThreads, "a thread a row and token");
    const int g = tid / kMaxTok, t = tid % kMaxTok;
    if (g < G && t < nt) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < kLogitThreads / 32; ++i) s += red[g][t * (kLogitThreads / 32) + i];
        logits[(size_t) (t0 + t) * n_expert + r0 + g] = s;
    }
}

// Warp-register Top-k router selection for NE in {128, 256} (4 warps = 4 tokens per block, zero barriers): bitwise identical to
// router_select_kernel, with or without a bias, the softmax gate included.
template <int NE>
__global__ void __launch_bounds__(128)
router_select_warp_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int n_tokens, int k,
                          float scale, int gate, int32_t* __restrict__ ids, float* __restrict__ weights) {
    constexpr int EP = NE / 32;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int t = blockIdx.x * 4 + warp;
    float bias_reg[EP];
#pragma unroll
    for (int j = 0; j < EP; ++j) bias_reg[j] = bias ? bias[lane + 32 * j] : 0.f;
    pdl_wait();
    pdl_launch_dependents();
    if (t >= n_tokens) return;
    const float* tl = logits + (size_t) t * NE;
    float s[EP], b[EP];
#pragma unroll
    for (int j = 0; j < EP; ++j) {
        s[j] = score(tl[lane + 32 * j], gate);
        b[j] = bias ? s[j] + bias_reg[j] : s[j];
        if (isnan(b[j])) { b[j] = -INFINITY; s[j] = 0.f; }
    }
    unsigned used = 0u;
    int sel_id = 0;
    float sel_s = 0.f;
    for (int r = 0; r < k; ++r) {
        float bv = -INFINITY, bs = 0.f;
        int bi = NE;
#pragma unroll
        for (int j = 0; j < EP; ++j) {
            if (used & (1u << j)) continue;
            const int idx = lane + 32 * j;
            if (b[j] > bv || (b[j] == bv && idx < bi)) {
                bv = b[j];
                bi = idx;
                bs = s[j];
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            const float os = __shfl_xor_sync(0xffffffffu, bs, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
                bs = os;
            }
        }
        if (lane == r) {
            sel_id = bi;
            sel_s = bs;
        }
        if ((bi & 31) == lane) used |= 1u << (bi >> 5);
    }
    if (gate == 2) {   // softmax over the chosen logits, the largest first
        const float x = expf(sel_s - __shfl_sync(0xffffffffu, sel_s, 0));
        float sum = 0.f;
        for (int r = 0; r < k; ++r) sum += __shfl_sync(0xffffffffu, x, r);
        if (lane < k) {
            ids[(size_t) t * k + lane] = sel_id;
            weights[(size_t) t * k + lane] = x / sum * scale;
        }
        return;
    }
    float sum = 0.f;
    for (int r = 0; r < k; ++r) sum += __shfl_sync(0xffffffffu, sel_s, r);
    float w = 0.f;
    if (isfinite(sum)) {
        w = sel_s / (sum + 1e-20f) * scale;
    } else {
        const int n_inf = __popc(__ballot_sync(0xffffffffu, lane < k && isinf(sel_s)));
        if (n_inf > 0) {
            w = isinf(sel_s) ? (scale / (float) n_inf) : 0.f;
        } else {
            double dsum = 0.0;
            for (int r = 0; r < k; ++r) dsum += (double) __shfl_sync(0xffffffffu, sel_s, r);
            w = (float) ((double) sel_s / (dsum + 1e-20)) * scale;
        }
    }
    if (lane < k) {
        ids[(size_t) t * k + lane] = sel_id;
        weights[(size_t) t * k + lane] = w;
    }
}

int sm_count() {
    static SmCountCache<> cache;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 1;
    }
    return cache.get(dev, [](int d, int& v) {
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    });
}

// The gate rows' blocks of the register-cached path for `nt` tokens in groups of `group`: a prompt's table; a batch window's (at
// most kBatchRows tokens) as many powers of two from 8 to 64 (32 for the five-vector tile) as fit one wave of blocks on the device
// while giving each block at least one sub-batch of `32 / group` experts.
int xreg_blocks(int nt, int group, int n_expert, bool xreg3) {
    if (nt > kBatchRows) return nt >= 1024 ? 1 : nt >= 512 ? 2 : nt >= 256 ? 4 : 8;
    const int k_eb = 32 / group;
    const int sub_batches = n_expert / k_eb;
    const int cap = (xreg3 ? 3 : 2) * sm_count();
    const int max_b = xreg3 ? 64 : 32;
    const int groups = (nt + group - 1) / group;
    int blocks = 8;
    while (blocks < max_b && blocks * 2 <= sub_batches && groups * (blocks * 2) <= cap) blocks *= 2;
    return blocks;
}

template <typename W>
void router_logits_impl(const float* x, const W* gate, int n_tokens, const RouterArgs& a, float* logits, int blocks_force, void* stream) {
    if (n_tokens <= 0) return;
    if (a.n_expert < 1 || a.n_expert > kMaxExpert || a.n_embd % 128 || a.n_embd > 4 * kMaxVec * kLogitThreads || a.k < 1 || a.k > 16 || a.k > a.n_expert)
        throw std::invalid_argument("router: unsupported geometry");
    cudaStream_t st = (cudaStream_t) stream;
    constexpr int kLaunchTok = kMaxTok * 65535;   // grid.y limit
    // a prompt's many tokens: cache kXregTok token vectors in registers and sweep experts from L2
    constexpr int kXregTok = 4;
    constexpr int kXregBigTok = 16;       // a long chunk: 16 token vectors a block read each gate row a quarter as often
    constexpr int kXregBigMinTok = 4096;  // from which the 16-token blocks still fill the card (a block takes all experts)
    const bool xreg3 = a.n_embd == 4 * 3 * kLogitThreads;
    const bool xreg5 = a.n_embd == 4 * 5 * kLogitThreads;
    const bool rows2_2304 = n_tokens >= 2 && a.n_embd == 2304 && a.n_expert % 2 == 0;
    if (blocks_force > 0 && !(xreg3 || xreg5)) throw std::invalid_argument("router: the register-cached path needs n_embd 3072 or 5120");
    for (int t0 = 0; t0 < n_tokens; t0 += kLaunchTok) {
        const int nt = n_tokens - t0 < kLaunchTok ? n_tokens - t0 : kLaunchTok;
        const bool xreg_ok = xreg3 || xreg5;
        const bool fast_3072_bf16 = std::is_same_v<W, uint16_t> && a.n_embd == 3072 &&
                                    ((nt >= 2 && a.n_expert % 4 == 0) || (nt == 1 && a.n_expert % 2 == 0));
        // the register-cached path from a prompt's 64 tokens, and for a BF16 gate from the first token past one decode window
        // where the packed 3072-wide kernel does not apply
        const bool use_xreg = blocks_force > 0 ? true : blocks_force < 0 ? false
                              : nt >= kRowsMinTok || (std::is_same_v<W, uint16_t> && nt >= kXregWindowTok && !fast_3072_bf16);
        if (xreg_ok && use_xreg) {
            const int blocks_e = blocks_force > 0 ? blocks_force : xreg_blocks(nt, kXregTok, a.n_expert, xreg3);
            const int e_per_block = (a.n_expert + blocks_e - 1) / blocks_e;
            const int gx = (a.n_expert + e_per_block - 1) / e_per_block;
            const dim3 grid(gx, (nt + kXregTok - 1) / kXregTok);
            if (xreg3 && nt >= kXregBigMinTok) {
                router_logits_xreg_kernel<W, 3, kXregBigTok><<<dim3(1, (nt + kXregBigTok - 1) / kXregBigTok), kLogitThreads, 0, st>>>(
                    x + (size_t) t0 * a.n_embd, gate, a.n_embd, a.n_expert, nt, a.n_expert, logits + (size_t) t0 * a.n_expert);
                continue;
            }
            if (xreg3)
                router_logits_xreg_kernel<W, 3, kXregTok><<<grid, kLogitThreads, 0, st>>>(
                    x + (size_t) t0 * a.n_embd, gate, a.n_embd, a.n_expert, nt, e_per_block,
                    logits + (size_t) t0 * a.n_expert);
            else
                router_logits_xreg_kernel<W, 5, kXregTok><<<grid, kLogitThreads, 0, st>>>(
                    x + (size_t) t0 * a.n_embd, gate, a.n_embd, a.n_expert, nt, e_per_block,
                    logits + (size_t) t0 * a.n_expert);
            continue;
        }
        if constexpr (std::is_same_v<W, uint16_t>) {
            if (a.n_embd == 3072 && nt >= 2 && a.n_expert % 4 == 0) {
                launch_pdl(router_logits_3072_bf16_kernel<4>, dim3(a.n_expert / 4, (nt + kMaxTok - 1) / kMaxTok), dim3(kLogitThreads), 0, st,
                           x + (size_t) t0 * a.n_embd, gate, a.n_expert, nt, logits + (size_t) t0 * a.n_expert);
                continue;
            }
            if (a.n_embd == 3072 && nt == 1 && a.n_expert % 2 == 0) {
                launch_pdl(router_logits_3072_bf16_kernel<2>, dim3(a.n_expert / 2, 1), dim3(kLogitThreads), 0, st,
                           x + (size_t) t0 * a.n_embd, gate, a.n_expert, nt, logits + (size_t) t0 * a.n_expert);
                continue;
            }
        }
        if constexpr (std::is_same_v<W, float>) {
            if (a.n_embd == 5120 && nt >= 2 && nt <= 6 && a.n_expert % 3 == 0) {
                const auto go = [&]<int NT>() {
                    launch_pdl(router_logits_5120_kernel<3, NT>, dim3(a.n_expert / 3), dim3(kLogitThreads), 0, st,
                               x + (size_t) t0 * a.n_embd, gate, a.n_expert, logits + (size_t) t0 * a.n_expert);
                };
                switch (nt) {
                    case 2: go.template operator()<2>(); break;
                    case 3: go.template operator()<3>(); break;
                    case 4: go.template operator()<4>(); break;
                    case 5: go.template operator()<5>(); break;
                    default: go.template operator()<6>(); break;
                }
                continue;
            }
            if (a.n_embd == 5120 && nt >= 7 && nt <= 8 && a.n_expert >= 64 && a.n_expert % 4 == 0) {
                if (nt == 7)
                    launch_pdl(router_logits_5120_kernel<4, 7>, dim3(a.n_expert / 4), dim3(kLogitThreads), 0, st,
                               x + (size_t) t0 * a.n_embd, gate, a.n_expert, logits + (size_t) t0 * a.n_expert);
                else
                    launch_pdl(router_logits_5120_kernel<4, 8>, dim3(a.n_expert / 4), dim3(kLogitThreads), 0, st,
                               x + (size_t) t0 * a.n_embd, gate, a.n_expert, logits + (size_t) t0 * a.n_expert);
                continue;
            }
            if (rows2_2304 && nt >= kWideTok && a.n_expert % 8 == 0) {
                launch_pdl(router_logits_2304_kernel<8>, dim3(a.n_expert / 8, (nt + kMaxTok - 1) / kMaxTok), dim3(kLogitThreads), 0, st,
                           x + (size_t) t0 * a.n_embd, gate, a.n_expert, nt, logits + (size_t) t0 * a.n_expert);
                continue;
            }
            if (rows2_2304) {
                launch_pdl(router_logits_2304_kernel<2>, dim3(a.n_expert / 2, (nt + kMaxTok - 1) / kMaxTok), dim3(kLogitThreads), 0, st,
                           x + (size_t) t0 * a.n_embd, gate, a.n_expert, nt, logits + (size_t) t0 * a.n_expert);
                continue;
            }
        }
        auto kernel = router_logits_kernel<W>;
        if constexpr (std::is_same_v<W, uint16_t>) {
            if (xreg3) kernel = router_logits_kernel<W, 3>;
        } else if constexpr (std::is_same_v<W, float>) {
            if (xreg5) kernel = router_logits_kernel<W, 5>;
        }
        launch_pdl(kernel, dim3(a.n_expert, (nt + kMaxTok - 1) / kMaxTok), dim3(kLogitThreads), 0, st,
                   x + (size_t) t0 * a.n_embd, gate, a.n_embd, a.n_expert, nt, logits + (size_t) t0 * a.n_expert);
    }
}

}  // namespace

void router_logits(const float* x, const float* gate, int n_tokens, const RouterArgs& a, float* logits, void* stream) {
    router_logits_impl(x, gate, n_tokens, a, logits, 0, stream);
}

void router(const float* x, const float* gate, const float* bias, int n_tokens, const RouterArgs& a, float* logits,
            int32_t* ids, float* weights, void* stream) {
    // Overlap the small per-token selection grid with router_logits' tail when no outer PdlScope is active.
    if (!pdl_state().on && n_tokens < kRowsMinTok) {
        const PdlScope pdl(true, true);
        router_logits(x, gate, n_tokens, a, logits, stream);
        router_select(logits, bias, n_tokens, a, ids, weights, stream);
        return;
    }
    router_logits(x, gate, n_tokens, a, logits, stream);
    router_select(logits, bias, n_tokens, a, ids, weights, stream);
}

void router_logits_3072(const float* x, const uint16_t* gate, int rows, float* logits, void* stream) {
    const auto launch = [&]<int N>() {
        launch_pdl(router_early_3072_kernel<N>, dim3(512), dim3(kLogitThreads), 0, (cudaStream_t) stream, x, gate, logits);
    };
    switch (rows) {
        case 1: launch.template operator()<1>(); break;
        case 2: launch.template operator()<2>(); break;
        case 3: launch.template operator()<3>(); break;
        case 4: launch.template operator()<4>(); break;
        default: throw std::invalid_argument("router_logits_3072: row count");
    }
    if (!stream) cudaStreamSynchronize(nullptr);
}

void router_logits_bf16(const float* x, const uint16_t* gate, int n_tokens, const RouterArgs& a, float* logits, void* stream) {
    if (a.n_embd == 3072 && a.n_expert == 512 && a.k == 10 && n_tokens >= 3 && n_tokens <= 4) {
        const dim3 grid(512), block(kLogitThreads);
        const auto st = (cudaStream_t) stream;
        if (n_tokens == 3) launch_pdl(router_logits_3072_kernel<3>, grid, block, 0, st, x, gate, logits);
        else launch_pdl(router_logits_3072_kernel<4>, grid, block, 0, st, x, gate, logits);
        return;
    }
    router_logits_impl(x, gate, n_tokens, a, logits, 0, stream);
}

void router_logits_bf16_blocks(const float* x, const uint16_t* gate, int n_tokens, const RouterArgs& a, float* logits, int blocks,
                               void* stream) {
    router_logits_impl(x, gate, n_tokens, a, logits, blocks, stream);
}

void router_bf16(const float* x, const uint16_t* gate, const float* bias, int n_tokens, const RouterArgs& a, float* logits,
                 int32_t* ids, float* weights, void* stream) {
    router_logits_bf16(x, gate, n_tokens, a, logits, stream);
    router_select(logits, bias, n_tokens, a, ids, weights, stream);
}

void router_select_latent(const float* logits, const float* bias, int nt, float scale, int32_t* ids, float* weights,
                          const float* x, const uint16_t* w, float* y, void* stream) {
    const auto dispatch = [&]<int N, int Tiles>() {
        constexpr int R = 2;
        launch_pdl(router_latent_kernel<N, R, Tiles>, dim3(nt + Tiles * (768 / (2 * R))), dim3(512), 0,
                   (cudaStream_t) stream, logits, bias, nt, scale, ids, weights, x, w, y);
    };
    switch (nt) {
        case 1: dispatch.template operator()<1, 1>(); break;
        case 2: dispatch.template operator()<2, 1>(); break;
        case 3: dispatch.template operator()<3, 1>(); break;
        case 4: dispatch.template operator()<4, 1>(); break;
        case 6: dispatch.template operator()<3, 2>(); break;
        case 8: dispatch.template operator()<4, 2>(); break;
        case 12: dispatch.template operator()<4, 3>(); break;
        case 16: dispatch.template operator()<4, 4>(); break;
        case 32: dispatch.template operator()<4, 8>(); break;
        default: throw std::invalid_argument("router_select_latent: token count");
    }
    if (!stream) cudaStreamSynchronize(nullptr);
}

bool router_select_latent_rows(int rows) {
    return (rows >= 1 && rows <= 4) || rows == 6 || rows == 8 || rows == 12 || rows == 16 || rows == 32;
}

void router_select(const float* logits, const float* bias, int n_tokens, const RouterArgs& a, int32_t* ids, float* weights,
                   void* stream) {
    if (n_tokens <= 0) return;
    if (a.n_expert < 1 || a.n_expert > kMaxExpert || a.k < 1 || a.k > 16 || a.k > a.n_expert)
        throw std::invalid_argument("router_select: unsupported geometry");
    cudaStream_t st = (cudaStream_t) stream;
    const int n_thread = (a.n_expert + 31) & ~31;   // whole warps; the generic kernel pads the experts past n_expert
    if (a.prior > 0.0f && a.held.n > 0)
        launch_pdl(router_select_kernel<true>, dim3(n_tokens), dim3(n_thread), 0, st, logits, bias, a.n_expert, a.k, a.weight_scale,
                   (int) a.gate, ids, weights, a.held, a.prior);
    else if (a.n_expert == 512 && a.k == 10 && a.gate == RouterGate::Sigmoid)
        launch_pdl(router_select_kernel<false, true>, dim3(n_tokens), dim3(512), 0, st, logits, bias, a.n_expert, a.k, a.weight_scale,
                   (int) a.gate, ids, weights, a.held, 0.0f);
    else if (a.n_expert == 128)
        launch_pdl(router_select_warp_kernel<128>, dim3((n_tokens + 3) / 4), dim3(128), 0, st, logits, bias, n_tokens, a.k, a.weight_scale,
                   (int) a.gate, ids, weights);
    else if (a.n_expert == 256)
        launch_pdl(router_select_warp_kernel<256>, dim3((n_tokens + 3) / 4), dim3(128), 0, st, logits, bias, n_tokens, a.k, a.weight_scale,
                   (int) a.gate, ids, weights);
    else
        launch_pdl(router_select_kernel<false>, dim3(n_tokens), dim3(n_thread), 0, st, logits, bias, a.n_expert, a.k, a.weight_scale,
                   (int) a.gate, ids, weights, a.held, 0.0f);
    if (!stream) cudaStreamSynchronize(nullptr);
}

}  // namespace basalt::kernels
