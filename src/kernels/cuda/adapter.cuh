// src/kernels/cuda/adapter.cuh - the low-rank step's stages, shared by the projections' kernels and the routed experts'.
// The one-block-a-row reduction and the plan walk are adapted from basalt-qwen4-lora (ReGo2552, MIT).
#pragma once

#include "basalt/kernels/adapter.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <type_traits>

namespace basalt::kernels::adapter {

constexpr int kThreads = 256, kWarps = kThreads / 32;

__device__ __forceinline__ float rd(float v) { return v; }
__device__ __forceinline__ float rd(__half v) { return __half2float(v); }
__device__ __forceinline__ float rd(__nv_bfloat16 v) { return __bfloat162float(v); }
template <class T> __device__ __forceinline__ T zero_v() { return 0.0f; }
template <> __device__ __forceinline__ __half zero_v<__half>() { return __short_as_half(0); }
template <> __device__ __forceinline__ __nv_bfloat16 zero_v<__nv_bfloat16>() { return __short_as_bfloat16(0); }
__device__ __forceinline__ void wr(float& d, float v) { d = v; }
__device__ __forceinline__ void wr(__nv_bfloat16& d, float v) { d = __float2bfloat16_rn(v); }

struct SamePos {
    __device__ static int at(int i) { return i; }
};

constexpr int kRanks = 8;         // ranks a pass of `shrink` takes

/// The ranks r0 .. r0 + G - 1 of z[t][r] = A[r] . x[t] for the rows t of `mask`, given to `put(t, r, value)`. A thread sums its
/// own columns, a warp its lanes, the block its warps: the order is the same whatever R or G is and wherever z goes. The loads of
/// U columns of the G ranks are in flight together.
template <int R, class Pos, int G = kRanks, class F, class X, class Put>
__device__ __forceinline__ void shrink_pass(const F* a, int r0, int rank, int in, const X* x, int64_t ld, unsigned mask,
                                            float (*part)[R][G], const Put& put) {
    constexpr int U = R * G > 64 ? 2 : 4;   // columns at a time: the sums of a wide block leave registers for two
    using Xi = std::conditional_t<R <= 8, X, float>;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float s[G][R] = {};
    for (int i0 = tid; i0 < in; i0 += U * kThreads) {
        Xi xi[U][R];
        F ai[U][G];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int i = i0 + u * kThreads;
            const bool there = i < in;
#pragma unroll
            for (int t = 0; t < R; ++t) {
                const bool live = there && (R == 1 || (mask >> t & 1));
                if constexpr (R <= 8) xi[u][t] = live ? x[t * ld + Pos::at(i)] : zero_v<X>();
                else xi[u][t] = live ? rd(x[t * ld + Pos::at(i)]) : 0.0f;
            }
#pragma unroll
            for (int g = 0; g < G; ++g) ai[u][g] = there && r0 + g < rank ? a[(int64_t) (r0 + g) * in + i] : zero_v<F>();
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if constexpr (R <= 8) {
                float xv[R];
#pragma unroll
                for (int t = 0; t < R; ++t) xv[t] = rd(xi[u][t]);
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float av = rd(ai[u][g]);
#pragma unroll
                    for (int t = 0; t < R; ++t) s[g][t] = fmaf(av, xv[t], s[g][t]);
                }
            } else {
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float av = rd(ai[u][g]);
#pragma unroll
                    for (int t = 0; t < R; ++t) s[g][t] = fmaf(av, xi[u][t], s[g][t]);
                }
            }
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (r0 + g >= rank) break;
#pragma unroll
        for (int t = 0; t < R; ++t) {
            float v = s[g][t];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) part[warp][t][g] = v;
        }
    }
    __syncthreads();
    if (tid < G * R && r0 + tid % G < rank) {
        const int t = tid / G, g = tid % G;
        float v = part[0][t][g];
#pragma unroll
        for (int w = 1; w < kWarps; ++w) v += part[w][t][g];
        put(t, r0 + g, v);
    }
}

/// Every rank of it, into the block's own z.
template <int R, class Pos, class F, class X>
__device__ __forceinline__ void shrink(const F* a, int rank, int in, const X* x, int64_t ld, unsigned mask, float (*z)[kMaxRank],
                                       float (*part)[R][kRanks]) {
    for (int r0 = 0; r0 < rank; r0 += kRanks) {
        shrink_pass<R, Pos, kRanks>(a, r0, rank, in, x, ld, mask, part, [&](int t, int r, float v) { z[t][r] = v; });
        __syncthreads();
    }
}

/// y[t][j] += scale (z[t] . B[:, j]) + bias[j] for the columns lo .. hi - 1 and the rows of `mask`; Full: all R of them. C: a
/// thread's columns at a time; Threads: block width. Rank accumulation stays sequential (r = 0 .. rank - 1) regardless of R, C,
/// or Threads so windows and prompt chunks produce bit-identical results.
template <int R, bool Full, int C, int Threads = kThreads, class F, class Y>
__device__ __forceinline__ void expand_rows(const F* b, const float* bias, float scale, int rank, int out, int lo, int hi, Y* y,
                                            int64_t ld, unsigned mask, const float* z, int64_t z_ld) {
    constexpr int U = R * C > 64 ? 2 : (Threads < kThreads && R * C <= 8 ? 8 : 4);
    for (int j0 = lo + (int) threadIdx.x; j0 < hi; j0 += C * Threads) {
        float s[C][R] = {};
        for (int r0 = 0; r0 < rank; r0 += U) {
            float zr[U][R];
            F bj[U][C];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const bool there = r0 + u < rank;
#pragma unroll
                for (int t = 0; t < R; ++t) zr[u][t] = there && (Full || (mask >> t & 1)) ? z[t * z_ld + r0 + u] : 0.0f;
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    const int j = j0 + c * Threads;
                    bj[u][c] = there && j < hi ? b[(int64_t) (r0 + u) * out + j] : zero_v<F>();
                }
            }
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    const float bv = rd(bj[u][c]);
#pragma unroll
                    for (int t = 0; t < R; ++t) s[c][t] = fmaf(bv, zr[u][t], s[c][t]);
                }
        }
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const int j = j0 + c * Threads;
            if (j >= hi) break;
            const float add = bias ? bias[j] : 0.0f;
            float v[R];
#pragma unroll
            for (int t = 0; t < R; ++t) v[t] = Full || (mask >> t & 1) ? rd(y[t * ld + j]) : 0.0f;
#pragma unroll
            for (int t = 0; t < R; ++t) {
                if (rank) v[t] = fmaf(scale, s[c][t], v[t]);
                if (bias) v[t] += add;
                if (Full || (mask >> t & 1)) wr(y[t * ld + j], v[t]);
            }
        }
    }
}

template <int R, int C = 4, int Threads = kThreads, class F, class Y>
__device__ __forceinline__ void expand(const F* b, const float* bias, float scale, int rank, int out, int lo, int hi, Y* y,
                                       int64_t ld, unsigned mask, const float* z, int64_t z_ld) {
    if (R == 1 || mask == (1u << R) - 1u)
        expand_rows<R, true, C, Threads>(b, bias, scale, rank, out, lo, hi, y, ld, mask, z, z_ld);
    else
        expand_rows<R, false, C, Threads>(b, bias, scale, rank, out, lo, hi, y, ld, mask, z, z_ld);
}

/// `run` with the factor type of `f` (its rows are widened as they are read).
template <class Run>
__device__ __forceinline__ void with_type(const Factors& f, const Run& run) {
    if (f.type == Num::F32) run((const float*) f.a, (const float*) f.b);
    else if (f.type == Num::F16) run((const __half*) f.a, (const __half*) f.b);
    else run((const __nv_bfloat16*) f.a, (const __nv_bfloat16*) f.b);
}

void launched(const char* what);

}  // namespace basalt::kernels::adapter
