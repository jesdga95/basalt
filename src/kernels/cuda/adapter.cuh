// src/kernels/cuda/adapter.cuh - the low-rank step's stages, shared by the projections' kernels and the routed experts'.
// The one-block-a-row reduction and the plan walk are adapted from basalt-qwen4-lora (ReGo2552, MIT).
#pragma once

#include "basalt/kernels/adapter.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <type_traits>

namespace basalt::kernels::adapter {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kRanks = 8;     // rank granularity for scratch padding
constexpr int kWarpK = 128;   // 32 lanes x 4 elements per warp
constexpr int kPairK = 256;   // 2 warps x 128 elements matching the 256-lane reduction stride
constexpr int kZTile = 32;    // rank tile staged in shared memory for 32-row wide-head expand

template <int R>
constexpr unsigned kFullMask = ~0u >> (32 - R);

__device__ __forceinline__ float rd(float v) { return v; }
__device__ __forceinline__ float rd(__half v) { return __half2float(v); }
__device__ __forceinline__ float rd(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ void wr(float& d, float v) { d = v; }
__device__ __forceinline__ void wr(__nv_bfloat16& d, float v) { d = __float2bfloat16_rn(v); }

static_assert(std::is_trivially_copyable_v<__half2_raw> && std::is_trivially_copyable_v<__nv_bfloat162_raw>);

__device__ __forceinline__ float4 rd4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ float4 rd4(const __half* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    __half2_raw r0, r1;
    memcpy(&r0, &u.x, sizeof(r0));
    memcpy(&r1, &u.y, sizeof(r1));
    const float2 a = __half22float2(__half2(r0));
    const float2 b = __half22float2(__half2(r1));
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ float4 rd4(const __nv_bfloat16* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    __nv_bfloat162_raw r0, r1;
    memcpy(&r0, &u.x, sizeof(r0));
    memcpy(&r1, &u.y, sizeof(r1));
    const float2 a = __bfloat1622float2(__nv_bfloat162(r0));
    const float2 b = __bfloat1622float2(__nv_bfloat162(r1));
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ void wr4(float* p, float4 v) { *reinterpret_cast<float4*>(p) = v; }
__device__ __forceinline__ void wr4(__nv_bfloat16* p, float4 v) {
    const __nv_bfloat162_raw a = __float22bfloat162_rn(make_float2(v.x, v.y));
    const __nv_bfloat162_raw b = __float22bfloat162_rn(make_float2(v.z, v.w));
    uint2 u;
    memcpy(&u.x, &a, sizeof(a));
    memcpy(&u.y, &b, sizeof(b));
    *reinterpret_cast<uint2*>(p) = u;
}

template <class T>
__device__ __forceinline__ bool aligned4_ptr(const T* p) {
    constexpr uintptr_t align = sizeof(T) == 4 ? 15u : 7u;
    return (reinterpret_cast<uintptr_t>(p) & align) == 0u;
}

struct SamePos {
    __device__ static int at(int i) { return i; }
};

/// `run` with the factor type of `f` (its rows are widened as they are read).
template <class Run>
__device__ __forceinline__ void with_type(const Factors& f, const Run& run) {
    if (f.type == Num::F32) run((const float*) f.a, (const float*) f.b);
    else if (f.type == Num::F16) run((const __half*) f.a, (const __half*) f.b);
    else run((const __nv_bfloat16*) f.a, (const __nv_bfloat16*) f.b);
}

/// Accumulate R rows x G ranks into 4 lane-local accumulators (s.x, s.y, s.z, s.w) matching the exact
/// 256-thread stride-256 partition: lane `l` of warp `kw` sums indices k + kw * 128 + 4 * l + c (c = 0..3)
/// independently per c for k = 0, 256, 512, ...
template <int R, int G, class Pos, bool Full, class F, class X>
__device__ __forceinline__ void shrink_pair_accum(const F* __restrict__ a, int r0, int rank, int in,
                                                  const X* __restrict__ x, int64_t ld, unsigned mask,
                                                  int kw, int lane, float4 (&s)[G][R]) {
    constexpr int U = (R * G >= 8) ? 2 : 4;
    const int lane_off = kw * kWarpK + lane * 4;
    const int in_full = in & ~(kPairK - 1);
    const bool full_g = (r0 + G <= rank);
    if constexpr (std::is_same_v<Pos, SamePos>) {
        const bool x_vec = (R == 1 || (ld & 3) == 0) && aligned4_ptr(x);
        const bool a_vec = ((in & 3) == 0) && aligned4_ptr(a);
        if (x_vec && a_vec) {
            int k = 0;
            for (; k + U * kPairK <= in_full; k += U * kPairK) {
                float4 xv[U][R];
                float4 av[U][G];
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    const int base = k + u * kPairK + lane_off;
#pragma unroll
                    for (int t = 0; t < R; ++t)
                        xv[u][t] = (Full || (mask >> t & 1)) ? rd4(x + (int64_t) t * ld + base)
                                                             : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
                    for (int g = 0; g < G; ++g)
                        av[u][g] = (full_g || r0 + g < rank) ? rd4(a + (int64_t) (r0 + g) * in + base)
                                                             : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
#pragma unroll
                for (int u = 0; u < U; ++u) {
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        if (!full_g && r0 + g >= rank) break;
#pragma unroll
                        for (int t = 0; t < R; ++t) {
                            s[g][t].x = fmaf(av[u][g].x, xv[u][t].x, s[g][t].x);
                            s[g][t].y = fmaf(av[u][g].y, xv[u][t].y, s[g][t].y);
                            s[g][t].z = fmaf(av[u][g].z, xv[u][t].z, s[g][t].z);
                            s[g][t].w = fmaf(av[u][g].w, xv[u][t].w, s[g][t].w);
                        }
                    }
                }
            }
            for (; k < in_full; k += kPairK) {
                const int base = k + lane_off;
                float4 xv[R];
#pragma unroll
                for (int t = 0; t < R; ++t)
                    xv[t] = (Full || (mask >> t & 1)) ? rd4(x + (int64_t) t * ld + base)
                                                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    if (!full_g && r0 + g >= rank) break;
                    const float4 av = rd4(a + (int64_t) (r0 + g) * in + base);
#pragma unroll
                    for (int t = 0; t < R; ++t) {
                        s[g][t].x = fmaf(av.x, xv[t].x, s[g][t].x);
                        s[g][t].y = fmaf(av.y, xv[t].y, s[g][t].y);
                        s[g][t].z = fmaf(av.z, xv[t].z, s[g][t].z);
                        s[g][t].w = fmaf(av.w, xv[t].w, s[g][t].w);
                    }
                }
            }
            if (in_full < in) {
                const int base = in_full + lane_off;
                auto tail1 = [&](int c, auto pick) {
                    const int idx = base + c;
                    if (idx >= in) return;
                    float xv[R];
#pragma unroll
                    for (int t = 0; t < R; ++t) xv[t] = (Full || (mask >> t & 1)) ? rd(x[(int64_t) t * ld + idx]) : 0.0f;
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        if (!full_g && r0 + g >= rank) break;
                        const float av = rd(a[(int64_t) (r0 + g) * in + idx]);
#pragma unroll
                        for (int t = 0; t < R; ++t) pick(s[g][t]) = fmaf(av, xv[t], pick(s[g][t]));
                    }
                };
                tail1(0, [](float4& v) -> float& { return v.x; });
                tail1(1, [](float4& v) -> float& { return v.y; });
                tail1(2, [](float4& v) -> float& { return v.z; });
                tail1(3, [](float4& v) -> float& { return v.w; });
            }
            return;
        }
    }
    // Generic scalar path (PairPos or unaligned pointers/strides): identical per-component 256-lane accumulation order.
    for (int k = 0; k < in; k += kPairK) {
        const int base = k + lane_off;
        auto step1 = [&](int c, auto pick) {
            const int idx = base + c;
            if (idx >= in) return;
            const int px = Pos::at(idx);
            float xv[R];
#pragma unroll
            for (int t = 0; t < R; ++t) xv[t] = (Full || (mask >> t & 1)) ? rd(x[(int64_t) t * ld + px]) : 0.0f;
#pragma unroll
            for (int g = 0; g < G; ++g) {
                if (r0 + g >= rank) break;
                const float av = rd(a[(int64_t) (r0 + g) * in + idx]);
#pragma unroll
                for (int t = 0; t < R; ++t) pick(s[g][t]) = fmaf(av, xv[t], pick(s[g][t]));
            }
        };
        step1(0, [](float4& v) -> float& { return v.x; });
        step1(1, [](float4& v) -> float& { return v.y; });
        step1(2, [](float4& v) -> float& { return v.z; });
        step1(3, [](float4& v) -> float& { return v.w; });
    }
}

/// Reduce 4-component lane accumulators within each 8-lane sub-warp in the exact 32-lane warp butterfly order
/// (XOR 16, 8, 4 via lane XOR 4, 2, 1; XOR 2 and 1 locally as (x + z) + (y + w)).
template <int R, int G>
__device__ __forceinline__ void subwarp_reduce_256(int r0, int rank, float4 (&s)[G][R], float (&wval)[G][R]) {
#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (r0 + g >= rank) break;
#pragma unroll
        for (int t = 0; t < R; ++t) {
            float x = s[g][t].x, y = s[g][t].y, z = s[g][t].z, w = s[g][t].w;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                x += __shfl_xor_sync(0xffffffffu, x, o);
                y += __shfl_xor_sync(0xffffffffu, y, o);
                z += __shfl_xor_sync(0xffffffffu, z, o);
                w += __shfl_xor_sync(0xffffffffu, w, o);
            }
            wval[g][t] = (x + z) + (y + w);
        }
    }
}

/// Phase 1 (barrier-free) of 2-warp exact-256 shrink: active warp-pairs accumulate, reduce sub-warps, and warp kw==1
/// writes its 4 sub-warp sums into `part[(g * R + t) * 4 + (lane >> 3)]`. Caller performs one block-uniform __syncthreads().
template <int R, int G, class Pos, class X>
__device__ __forceinline__ void shrink_pair_work(bool active_pair, const Factors& f, int r0, int in, const X* x, int64_t ld,
                                                 unsigned mask, int kw, int lane, float* part, float (&wval)[G][R]) {
    if (!active_pair) return;
    float4 s[G][R];
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int t = 0; t < R; ++t) s[g][t] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const bool full = (R == 1 || mask == kFullMask<R>);
    with_type(f, [&](const auto* a, const auto*) {
        if (full) shrink_pair_accum<R, G, Pos, true>(a, r0, f.rank, in, x, ld, mask, kw, lane, s);
        else shrink_pair_accum<R, G, Pos, false>(a, r0, f.rank, in, x, ld, mask, kw, lane, s);
    });
    subwarp_reduce_256<R, G>(r0, f.rank, s, wval);
    if (kw == 1 && (lane & 7) == 0) {
        const int sub = lane >> 3;
#pragma unroll
        for (int g = 0; g < G; ++g) {
            if (r0 + g >= f.rank) break;
#pragma unroll
            for (int t = 0; t < R; ++t) part[(g * R + t) * 4 + sub] = wval[g][t];
        }
    }
}

/// Phase 2 (barrier-free) of 2-warp exact-256 shrink: after the block-uniform __syncthreads(), warp kw==0 gathers
/// sub-warps 0..3 and linearly folds 0..7 in exact order ((((((w0+w1)+w2)+w3)+w4)+w5)+w6)+w7.
template <int R, int G, class Put>
__device__ __forceinline__ void shrink_pair_finish(bool active_pair, int r0, int rank, int kw, int lane, const float* part,
                                                   const float (&wval)[G][R], const Put& put) {
    if (!active_pair || kw != 0) return;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (r0 + g >= rank) break;
#pragma unroll
        for (int t = 0; t < R; ++t) {
            const float w0 = wval[g][t];
            const float w1 = __shfl_sync(0xffffffffu, w0, 8);
            const float w2 = __shfl_sync(0xffffffffu, w0, 16);
            const float w3 = __shfl_sync(0xffffffffu, w0, 24);
            if (lane == 0) {
                const float* p4 = part + (g * R + t) * 4;
                float v = ((w0 + w1) + w2) + w3;
                v = (((v + p4[0]) + p4[1]) + p4[2]) + p4[3];
                put(t, r0 + g, v);
            }
        }
    }
}

/// Shared 4-warp-pair single-row shrink stage used by step_kernel and routed-expert window_kernel.
/// Every warp in the 256-thread block reaches the exact same block-uniform __syncthreads() sites.
template <class Pos, class X>
__device__ __forceinline__ void shrink_row_4pair(int warp, int lane, const Factors& f, int in, const X* x, float* z,
                                                 float (&part)[4][2 * 4]) {
    const int pair = warp >> 1;
    const int kw = warp & 1;
    if (f.rank <= 4) {
        const int r0 = pair;
        const bool active = r0 < f.rank;
        float wval[1][1];
        shrink_pair_work<1, 1, Pos>(active, f, r0, in, x, 0, 1u, kw, lane, part[pair], wval);
        __syncthreads();
        shrink_pair_finish<1, 1>(active, r0, f.rank, kw, lane, part[pair], wval,
                                 [&](int, int rr, float v) { z[rr] = v; });
        __syncthreads();
    } else {
        constexpr int kStep = 2;
        constexpr int kStride = 4 * kStep;
        const int iters = (f.rank + kStride - 1) / kStride;
        for (int it = 0; it < iters; ++it) {
            const int r0 = it * kStride + pair * kStep;
            const bool active = r0 < f.rank;
            float wval[kStep][1];
            shrink_pair_work<1, kStep, Pos>(active, f, r0, in, x, 0, 1u, kw, lane, part[pair], wval);
            __syncthreads();
            shrink_pair_finish<1, kStep>(active, r0, f.rank, kw, lane, part[pair], wval,
                                         [&](int, int rr, float v) { z[rr] = v; });
            __syncthreads();
        }
    }
}

/// 256-thread multi-row shrink with unpredicated interior U-way batched loads and exact 256-lane reduction.
/// Caller provides flat `part[kWarps * R * G]` and performs any post-store barrier needed between adapters.
template <int R, int G, bool Full, class X, class Put>
__device__ __forceinline__ void shrink_256(int tid, const Factors& f, int r0, int in, const X* __restrict__ x,
                                           int64_t ld, unsigned mask, float* part, const Put& put) {
    constexpr int U = (R * G >= 128 && !std::is_same_v<X, float>) ? 1 : ((R * G >= 16) ? 2 : 4);
    const int lane = tid & 31, warp = tid >> 5;
    const int in_full = in & ~(kThreads - 1);
    const bool full_g = (r0 + G <= f.rank);
    float s[G][R] = {};
    with_type(f, [&](const auto* a, const auto*) {
        using F = std::remove_cv_t<std::remove_pointer_t<decltype(a)>>;
        int i0 = tid;
        if constexpr (U > 1) {
            if (full_g) {
                for (; i0 + (U - 1) * kThreads < in_full; i0 += U * kThreads) {
                    X xi[U][R];
                    F ai[U][G];
#pragma unroll
                    for (int u = 0; u < U; ++u) {
                        const int i = i0 + u * kThreads;
#pragma unroll
                        for (int t = 0; t < R; ++t)
                            if (Full || (mask >> t & 1)) xi[u][t] = x[(int64_t) t * ld + i];
#pragma unroll
                        for (int g = 0; g < G; ++g) ai[u][g] = a[(int64_t) (r0 + g) * in + i];
                    }
#pragma unroll
                    for (int u = 0; u < U; ++u) {
                        float xv[R];
#pragma unroll
                        for (int t = 0; t < R; ++t) xv[t] = (Full || (mask >> t & 1)) ? rd(xi[u][t]) : 0.0f;
#pragma unroll
                        for (int g = 0; g < G; ++g) {
                            const float av = rd(ai[u][g]);
#pragma unroll
                            for (int t = 0; t < R; ++t) s[g][t] = fmaf(av, xv[t], s[g][t]);
                        }
                    }
                }
            }
        }
        for (; i0 < in; i0 += kThreads) {
            float xv[R];
#pragma unroll
            for (int t = 0; t < R; ++t) xv[t] = (Full || (mask >> t & 1)) ? rd(x[(int64_t) t * ld + i0]) : 0.0f;
#pragma unroll
            for (int g = 0; g < G; ++g) {
                if (!full_g && r0 + g >= f.rank) break;
                const float av = rd(a[(int64_t) (r0 + g) * in + i0]);
#pragma unroll
                for (int t = 0; t < R; ++t) s[g][t] = fmaf(av, xv[t], s[g][t]);
            }
        }
    });
#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (r0 + g >= f.rank) break;
#pragma unroll
        for (int t = 0; t < R; ++t) {
            float v = s[g][t];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) part[(warp * R + t) * G + g] = v;
        }
    }
    __syncthreads();
    if (tid < G * R && r0 + tid % G < f.rank) {
        const int t = tid / G, g = tid % G;
        float v = part[t * G + g];
#pragma unroll
        for (int w = 1; w < kWarps; ++w) v += part[(w * R + t) * G + g];
        put(t, r0 + g, v);
    }
}

/// Cooperative shared-memory tiled prompt-chunk shrink (R=8, G=8, 4 warp-pairs = 256 threads, K=256).
/// Every warp-pair computes a 4x4 sub-tile via 128-bit LDS loads into float4 accumulators matching the exact
/// 256-lane stride partition, then finishes with subwarp_reduce_256 + 8-warp linear sum (0-ULP identical to shrink_256).
template <class X, class Put>
__device__ __forceinline__ void shrink_chunk_pair_8x8(int tid, const Factors& f, int r0, int in, const X* __restrict__ x,
                                                      int64_t ld, int n_rows, float* sX, float* sA, const Put& put) {
    constexpr int R = 8, G = 8, Wr = 2, Wg = 2, Rw = R / Wr, Gw = G / Wg, kPairs = Wr * Wg;
    const int warp = tid >> 5, lane = tid & 31;
    const int kw = warp & 1, tw = warp >> 1;
    const int wr = tw / Wg, wg = tw % Wg;
    const int row_base = wr * Rw, rank_base = wg * Gw;
    const int lane_off = kw * kWarpK + lane * 4;

    float4 s[Gw][Rw];
#pragma unroll
    for (int g = 0; g < Gw; ++g)
#pragma unroll
        for (int t = 0; t < Rw; ++t) s[g][t] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int in_full = in & ~(kPairK - 1);
    const bool x_vec = ((ld & 3) == 0) && aligned4_ptr(x);
    const bool full_r = n_rows == R;
    const bool full_g = r0 + G <= f.rank;

    with_type(f, [&](const auto* a, const auto*) {
        const bool a_vec = ((in & 3) == 0) && aligned4_ptr(a);
        if (in_full > 0) {
            if (x_vec && a_vec && full_r && full_g) {
#pragma unroll 1
                for (int k = 0; k < in_full; k += kPairK) {
                    const int base = k + lane_off;
                    {
                        const float4 vx0 = rd4(x + (int64_t) tw * ld + base);
                        const float4 vx1 = rd4(x + (int64_t) (tw + kPairs) * ld + base);
                        wr4(sX + tw * kPairK + lane_off, vx0);
                        wr4(sX + (tw + kPairs) * kPairK + lane_off, vx1);
                    }
                    {
                        const float4 va0 = rd4(a + (int64_t) (r0 + tw) * in + base);
                        const float4 va1 = rd4(a + (int64_t) (r0 + tw + kPairs) * in + base);
                        wr4(sA + tw * kPairK + lane_off, va0);
                        wr4(sA + (tw + kPairs) * kPairK + lane_off, va1);
                    }
                    __syncthreads();

                    float4 xv[Rw];
#pragma unroll
                    for (int t = 0; t < Rw; ++t) xv[t] = rd4(sX + (row_base + t) * kPairK + lane_off);
#pragma unroll
                    for (int g = 0; g < Gw; ++g) {
                        const float4 av = rd4(sA + (rank_base + g) * kPairK + lane_off);
#pragma unroll
                        for (int t = 0; t < Rw; ++t) {
                            s[g][t].x = fmaf(av.x, xv[t].x, s[g][t].x);
                            s[g][t].y = fmaf(av.y, xv[t].y, s[g][t].y);
                            s[g][t].z = fmaf(av.z, xv[t].z, s[g][t].z);
                            s[g][t].w = fmaf(av.w, xv[t].w, s[g][t].w);
                        }
                    }
                    __syncthreads();
                }
            } else {
#pragma unroll 1
                for (int k = 0; k < in_full; k += kPairK) {
                    const int base = k + lane_off;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int r = tw + i * kPairs;
                        float4 vx = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        if (r < n_rows) {
                            const X* xp = x + (int64_t) r * ld + base;
                            vx = x_vec ? rd4(xp) : make_float4(rd(xp[0]), rd(xp[1]), rd(xp[2]), rd(xp[3]));
                        }
                        wr4(sX + r * kPairK + lane_off, vx);
                        float4 va = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        if (r0 + r < f.rank) {
                            const auto* ap = a + (int64_t) (r0 + r) * in + base;
                            va = a_vec ? rd4(ap) : make_float4(rd(ap[0]), rd(ap[1]), rd(ap[2]), rd(ap[3]));
                        }
                        wr4(sA + r * kPairK + lane_off, va);
                    }
                    __syncthreads();

                    float4 xv[Rw];
#pragma unroll
                    for (int t = 0; t < Rw; ++t) xv[t] = rd4(sX + (row_base + t) * kPairK + lane_off);
#pragma unroll
                    for (int g = 0; g < Gw; ++g) {
                        if (r0 + rank_base + g >= f.rank) break;
                        const float4 av = rd4(sA + (rank_base + g) * kPairK + lane_off);
#pragma unroll
                        for (int t = 0; t < Rw; ++t) {
                            s[g][t].x = fmaf(av.x, xv[t].x, s[g][t].x);
                            s[g][t].y = fmaf(av.y, xv[t].y, s[g][t].y);
                            s[g][t].z = fmaf(av.z, xv[t].z, s[g][t].z);
                            s[g][t].w = fmaf(av.w, xv[t].w, s[g][t].w);
                        }
                    }
                    __syncthreads();
                }
            }
        }
        if (in_full < in) {
            const int base = in_full + lane_off;
            auto tail1 = [&](int c, auto pick) {
                const int idx = base + c;
                if (idx >= in) return;
                float xv[Rw];
#pragma unroll
                for (int t = 0; t < Rw; ++t)
                    xv[t] = (row_base + t < n_rows) ? rd(x[(int64_t) (row_base + t) * ld + idx]) : 0.0f;
#pragma unroll
                for (int g = 0; g < Gw; ++g) {
                    if (r0 + rank_base + g >= f.rank) break;
                    const float av = rd(a[(int64_t) (r0 + rank_base + g) * in + idx]);
#pragma unroll
                    for (int t = 0; t < Rw; ++t) pick(s[g][t]) = fmaf(av, xv[t], pick(s[g][t]));
                }
            };
            tail1(0, [](float4& v) -> float& { return v.x; });
            tail1(1, [](float4& v) -> float& { return v.y; });
            tail1(2, [](float4& v) -> float& { return v.z; });
            tail1(3, [](float4& v) -> float& { return v.w; });
        }
    });

    float wval[Gw][Rw];
    subwarp_reduce_256<Rw, Gw>(r0 + rank_base, f.rank, s, wval);
    // Reuse sX (2048 floats) for the 4 warp-pairs' 4-sub-warp partials (4 * 4 * 4 * 4 = 256 floats).
    float* part = sX + tw * (Gw * Rw * 4);
    if (kw == 1 && (lane & 7) == 0) {
        const int sub = lane >> 3;
#pragma unroll
        for (int g = 0; g < Gw; ++g) {
            if (r0 + rank_base + g >= f.rank) break;
#pragma unroll
            for (int t = 0; t < Rw; ++t) part[(g * Rw + t) * 4 + sub] = wval[g][t];
        }
    }
    __syncthreads();
    shrink_pair_finish<Rw, Gw>(true, r0 + rank_base, f.rank, kw, lane, part, wval,
                               [&](int t, int rr, float v) {
                                   if (row_base + t < n_rows) put(row_base + t, rr, v);
                               });
}

/// Direct-z C == 1 expand for narrow decode (one column per thread): unpredicated U-way batched loads + batched Y epilogue.
template <int R, bool Full, int Threads, class Y>
__device__ __forceinline__ void expand_col1_direct(int tid, const Factors& f, int out, int lo, int hi, Y* __restrict__ y,
                                                   int64_t ld, unsigned mask, const float* __restrict__ z, int64_t z_ld) {
    constexpr int U = R <= 4 ? 8 : (R <= 8 ? 4 : 2);
    const int j = lo + tid;
    if (j >= hi) return;
    float s[R] = {};
    const int rank = f.rank;
    if (rank > 0) {
        with_type(f, [&](const auto*, const auto* b) {
            using F = std::remove_cv_t<std::remove_pointer_t<decltype(b)>>;
            const F* bp = b + j;
            int r0 = 0;
            for (; r0 + U <= rank; r0 += U) {
                F bj[U];
                float zr[U][R];
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    bj[u] = bp[(int64_t) (r0 + u) * out];
#pragma unroll
                    for (int t = 0; t < R; ++t)
                        zr[u][t] = (Full || (mask >> t & 1)) ? z[(int64_t) t * z_ld + r0 + u] : 0.0f;
                }
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    const float bv = rd(bj[u]);
#pragma unroll
                    for (int t = 0; t < R; ++t) s[t] = fmaf(bv, zr[u][t], s[t]);
                }
            }
            for (; r0 < rank; ++r0) {
                const float bv = rd(bp[(int64_t) r0 * out]);
#pragma unroll
                for (int t = 0; t < R; ++t) {
                    if (Full || (mask >> t & 1)) s[t] = fmaf(bv, z[(int64_t) t * z_ld + r0], s[t]);
                }
            }
        });
    }
    const float add = f.bias ? f.bias[j] : 0.0f;
    float v[R];
#pragma unroll
    for (int t = 0; t < R; ++t) v[t] = (Full || (mask >> t & 1)) ? rd(y[(int64_t) t * ld + j]) : 0.0f;
#pragma unroll
    for (int t = 0; t < R; ++t) {
        if (!Full && !(mask >> t & 1)) continue;
        float val = v[t];
        if (rank) val = fmaf(f.scale, s[t], val);
        if (f.bias) val += add;
        wr(y[(int64_t) t * ld + j], val);
    }
}

/// Single-pass 32-row wide-head C == 1 expand: stages z[k][t] in 16-byte-aligned shared memory (consecutive threads
/// write consecutive t for zero write bank conflicts, and uniform k reads keep 128-bit LDS broadcasts), prefetches
/// U = 4 rows of B, and batches Y read-modify-writes in groups of 8 rows.
template <int R, bool Full, int Threads, class Y>
__device__ __forceinline__ void expand_head_smem_col1(int tid, const Factors& f, int out, int lo, int hi, Y* __restrict__ y,
                                                      int64_t ld, unsigned mask, const float* __restrict__ z, int64_t z_ld,
                                                      float (&sz)[kZTile][R]) {
    constexpr int U = 4;
    const int j = lo + tid;
    const bool active = j < hi;
    float s[R] = {};
    const int rank = f.rank;
    if (rank > 0) {
        with_type(f, [&](const auto*, const auto* b) {
            using F = std::remove_cv_t<std::remove_pointer_t<decltype(b)>>;
            for (int rb = 0; rb < rank; rb += kZTile) {
                const int r_lim = rank - rb < kZTile ? rank - rb : kZTile;
                for (int idx = tid; idx < kZTile * R; idx += Threads) {
                    const int k = idx / R, t = idx % R;
                    sz[k][t] = (k < r_lim && (Full || (mask >> t & 1))) ? z[(int64_t) t * z_ld + rb + k] : 0.0f;
                }
                __syncthreads();
                if (active) {
                    const F* br = b + (int64_t) rb * out + j;
                    int k = 0;
                    for (; k + U <= r_lim; k += U) {
                        F bj[U];
#pragma unroll
                        for (int u = 0; u < U; ++u) bj[u] = br[(int64_t) (k + u) * out];
#pragma unroll
                        for (int u = 0; u < U; ++u) {
                            const float bv = rd(bj[u]);
#pragma unroll
                            for (int t = 0; t < R; ++t) s[t] = fmaf(bv, sz[k + u][t], s[t]);
                        }
                    }
                    for (; k < r_lim; ++k) {
                        const float bv = rd(br[(int64_t) k * out]);
#pragma unroll
                        for (int t = 0; t < R; ++t) s[t] = fmaf(bv, sz[k][t], s[t]);
                    }
                }
                __syncthreads();
            }
        });
    }
    if (!active) return;
    const float add = f.bias ? f.bias[j] : 0.0f;
    constexpr int B = 8;
#pragma unroll
    for (int t0 = 0; t0 < R; t0 += B) {
        float v[B];
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const int t = t0 + b;
            v[b] = (Full || (mask >> t & 1)) ? rd(y[(int64_t) t * ld + j]) : 0.0f;
        }
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const int t = t0 + b;
            if (!Full && !(mask >> t & 1)) continue;
            float val = v[b];
            if (rank) val = fmaf(f.scale, s[t], val);
            if (f.bias) val += add;
            wr(y[(int64_t) t * ld + j], val);
        }
    }
}

/// Direct-z vectorized contiguous-4 expand (4 cols/thread via rd4/wr4) with U-way batched B loads and batched Y RMW.
/// Sequential rank order r = 0 .. rank - 1 is preserved bit-for-bit; falls back to scalar for unaligned pointers or tails.
template <int R, bool Full, int Threads, class Y>
__device__ __forceinline__ void expand_vec4_direct(int tid, const Factors& f, int out, int lo, int hi, Y* __restrict__ y,
                                                   int64_t ld, unsigned mask, const float* __restrict__ z, int64_t z_ld) {
    constexpr int U = (R >= 16) ? 2 : 4;
    const int rank = f.rank;
    const bool vec_ok = ((lo & 3) == 0) && ((out & 3) == 0) && (R == 1 || (ld & 3) == 0) &&
                        aligned4_ptr(y) && (rank == 0 || (f.type == Num::F32 ? aligned4_ptr((const float*) f.b) : aligned4_ptr((const __half*) f.b)));
    for (int base = lo; base < hi; base += Threads * 4) {
        const int j = base + tid * 4;
        if (j >= hi) continue;
        const bool full4 = vec_ok && (j + 4 <= hi);
        float4 s[R];
#pragma unroll
        for (int t = 0; t < R; ++t) s[t] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (rank > 0) {
            with_type(f, [&](const auto*, const auto* b) {
                const auto* bp = b + j;
                if (full4) {
                    int r0 = 0;
                    for (; r0 + U <= rank; r0 += U) {
                        float4 bv[U];
#pragma unroll
                        for (int u = 0; u < U; ++u) bv[u] = rd4(bp + (int64_t) (r0 + u) * out);
#pragma unroll
                        for (int u = 0; u < U; ++u) {
#pragma unroll
                            for (int t = 0; t < R; ++t) {
                                if (Full || (mask >> t & 1)) {
                                    const float zv = z[(int64_t) t * z_ld + r0 + u];
                                    s[t].x = fmaf(bv[u].x, zv, s[t].x);
                                    s[t].y = fmaf(bv[u].y, zv, s[t].y);
                                    s[t].z = fmaf(bv[u].z, zv, s[t].z);
                                    s[t].w = fmaf(bv[u].w, zv, s[t].w);
                                }
                            }
                        }
                    }
                    for (; r0 < rank; ++r0) {
                        const float4 bv = rd4(bp + (int64_t) r0 * out);
#pragma unroll
                        for (int t = 0; t < R; ++t) {
                            if (Full || (mask >> t & 1)) {
                                const float zv = z[(int64_t) t * z_ld + r0];
                                s[t].x = fmaf(bv.x, zv, s[t].x);
                                s[t].y = fmaf(bv.y, zv, s[t].y);
                                s[t].z = fmaf(bv.z, zv, s[t].z);
                                s[t].w = fmaf(bv.w, zv, s[t].w);
                            }
                        }
                    }
                } else {
                    for (int r = 0; r < rank; ++r) {
                        const auto* br = bp + (int64_t) r * out;
                        const float b0 = rd(br[0]);
                        const float b1 = (j + 1 < hi) ? rd(br[1]) : 0.0f;
                        const float b2 = (j + 2 < hi) ? rd(br[2]) : 0.0f;
                        const float b3 = (j + 3 < hi) ? rd(br[3]) : 0.0f;
#pragma unroll
                        for (int t = 0; t < R; ++t) {
                            if (Full || (mask >> t & 1)) {
                                const float zv = z[(int64_t) t * z_ld + r];
                                s[t].x = fmaf(b0, zv, s[t].x);
                                s[t].y = fmaf(b1, zv, s[t].y);
                                s[t].z = fmaf(b2, zv, s[t].z);
                                s[t].w = fmaf(b3, zv, s[t].w);
                            }
                        }
                    }
                }
            });
        }
        if (full4) {
            float4 add = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (f.bias) add = aligned4_ptr(f.bias) ? rd4(f.bias + j)
                                                   : make_float4(f.bias[j], f.bias[j + 1], f.bias[j + 2], f.bias[j + 3]);
            constexpr int B = R < 4 ? R : 4;
#pragma unroll
            for (int t0 = 0; t0 < R; t0 += B) {
                float4 v[B];
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    const int t = t0 + b;
                    v[b] = (Full || (mask >> t & 1)) ? rd4(y + (int64_t) t * ld + j) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    const int t = t0 + b;
                    if (!Full && !(mask >> t & 1)) continue;
                    if (rank) {
                        v[b].x = fmaf(f.scale, s[t].x, v[b].x);
                        v[b].y = fmaf(f.scale, s[t].y, v[b].y);
                        v[b].z = fmaf(f.scale, s[t].z, v[b].z);
                        v[b].w = fmaf(f.scale, s[t].w, v[b].w);
                    }
                    if (f.bias) {
                        v[b].x += add.x; v[b].y += add.y; v[b].z += add.z; v[b].w += add.w;
                    }
                    wr4(y + (int64_t) t * ld + j, v[b]);
                }
            }
        } else {
            const float a0 = f.bias ? f.bias[j] : 0.0f;
            const float a1 = (f.bias && j + 1 < hi) ? f.bias[j + 1] : 0.0f;
            const float a2 = (f.bias && j + 2 < hi) ? f.bias[j + 2] : 0.0f;
            const float a3 = (f.bias && j + 3 < hi) ? f.bias[j + 3] : 0.0f;
#pragma unroll
            for (int t = 0; t < R; ++t) {
                if (!Full && !(mask >> t & 1)) continue;
                Y* yp = y + (int64_t) t * ld + j;
                auto store1 = [&](int c, float sc, float ad) {
                    if (j + c >= hi) return;
                    float v = rd(yp[c]);
                    if (rank) v = fmaf(f.scale, sc, v);
                    if (f.bias) v += ad;
                    wr(yp[c], v);
                };
                store1(0, s[t].x, a0);
                store1(1, s[t].y, a1);
                store1(2, s[t].z, a2);
                store1(3, s[t].w, a3);
            }
        }
    }
}

void launched(const char* what);

}  // namespace basalt::kernels::adapter
