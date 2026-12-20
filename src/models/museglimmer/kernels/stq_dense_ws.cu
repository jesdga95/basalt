// src/models/museglimmer/kernels/stq_dense_ws.cu - weight-stationary dense STQ-Trellis (PAIR1) decode kernels for
// T = 9..64 (WS16 for --spec 16 with all-register accumulators, WS32 band-pair, WS64 single-band with 2-stage
// cp.async.cg weight staging). All variants execute the exact same NWARP = 4 K-block partition, mma.m16n8k16 order,
// and warp reduction order as stq_dense.cu (T = 1..8), guaranteeing 32-bit row identity across T = 1..64.
#include "stq_dense_internal.cuh"

#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::museglimmer::stq_detail {
namespace {

namespace bk = basalt::kernels;

// The decode policies of stq_dense.cu's twin kernels here: the dynamic policy resolves the rate and decode
// parameters per matrix (m = 0: w0, m = 1: w1) of a dual launch, the static one ignores m.
template<int N>
struct StaticWsPolicy {
    using LW = StaticPairWin<N>;
    static constexpr bool kStatic = true;
    static constexpr int kN = N;
    static __device__ __forceinline__ LW make(int lane, int) { return LW(lane); }
    static __device__ __forceinline__ int rate_n(const DenseRowsArgs&, int) { return N; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PairParams&,
                                                uint32_t (&af)[4]) {
        lw.frag(w, af);
    }
};

template<int KIND>
struct DynWsPolicy {
    using LW = DynPairWin<KIND>;
    static constexpr bool kStatic = false;
    static constexpr int kN = 0;
    static __device__ __forceinline__ LW make(int lane, int n) { return LW(lane, n); }
    static __device__ __forceinline__ int rate_n(const DenseRowsArgs& a, int m) { return m == 0 ? a.n : a.n1; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PairParams& pp,
                                                uint32_t (&af)[4]) {
        lw.frag(w, pp.mult, pp.mask0, pp.mask1, af);
    }
};

// ---- WS16 (T = 9..16, --spec 16): all-register accumulators, 16 KiB SMEM, 5 blocks/SM --------------------------------

template<class Policy>
__device__ __forceinline__ void ws16_stage(const DenseRowsArgs& a, unsigned bx, int warp, int lane,
                                           float (*part)[kDecodeWarps][16][16], uint32_t (*wsmem)[2][256]) {
    constexpr int G_MAX = 2;
    using LW = typename Policy::LW;
    const int pbands = a.rows / 32, m = (int) bx / pbands, pb = (int) bx % pbands;
    const int n = Policy::rate_n(a, m);
    const int W = n >> 1;
    const LW lw = Policy::make(lane, n);
    const PairParams pp{(m == 0) ? a.mult : a.mult1, (m == 0) ? a.mask0 : a.mask0_1, (m == 0) ? a.mask1 : a.mask1_1};
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int b0 = warp * nb / kDecodeWarps, b1 = (warp + 1) * nb / kDecodeWarps;
    const uint32_t* pair_tiles = (m == 0 ? a.w0 : a.w1) + (size_t) pb * (size_t) kt_n * (size_t) n;

    auto issue_half = [&](int stage, int hidx) {
        const uint4* src4 = (const uint4*) (pair_tiles + (size_t) (4 * hidx) * (size_t) n);
        uint4* dst4 = (uint4*) wsmem[warp][stage];
        if (lane < n) cp_async_cg_16(dst4 + lane, src4 + lane);
        if constexpr (!Policy::kStatic || Policy::kN > 32) {
            if (lane + 32 < n) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
        }
        cp_async_commit();
    };
    if (b0 < b1) issue_half(0, 2 * b0);
    bk::pdl_wait();

    const size_t row0 = (size_t) m * (size_t) a.T;
    const int gid = lane >> 2, tig = lane & 3;
    const uint2* __restrict__ xh0 = (const uint2*) (a.hi + (row0 + (size_t) gid) * (size_t) a.K) + tig;
    const uint2* __restrict__ xh1 = (const uint2*) (a.hi + (row0 + (size_t) min(8 + gid, a.T - 1)) * (size_t) a.K) + tig;

    float rh0[G_MAX][4] = {};
    float rh1[G_MAX][4] = {};

    if (b0 < b1) {
        int stage = 0;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            float dh0[G_MAX][4] = {};
            float dh1[G_MAX][4] = {};
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) issue_half(stage ^ 1, 2 * b + half + 1);
                if (has_next) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncwarp();
                const uint32_t* cur = wsmem[warp][stage];
#pragma unroll 1
                for (int i = 0; i < 4; ++i) {
                    const int xoff = 32 * b + 16 * half + 4 * i;
                    const uint2 hv0 = __ldg(xh0 + xoff);
                    const uint2 hv1 = __ldg(xh1 + xoff);
                    const uint32_t* t0 = cur + i * n;
                    const uint32_t* t1 = t0 + W;
                    uint32_t w0[LW::NW], af[4];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                    Policy::frag(lw, w0, pp, af);
                    mma16816(dh0[0], af, hv0.x, hv0.y);
                    mma16816(dh0[1], af, hv1.x, hv1.y);
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                    Policy::frag(lw, w0, pp, af);
                    mma16816(dh1[0], af, hv0.x, hv0.y);
                    mma16816(dh1[1], af, hv1.x, hv1.y);
                }
                __syncwarp();
                stage ^= 1;
            }
#pragma unroll
            for (int g = 0; g < G_MAX; ++g) {
                const int c0 = min(8 * g + 2 * tig, a.T - 1);
                const int c1 = min(8 * g + 2 * tig + 1, a.T - 1);
                const float s0 = __ldg(a.inv + (row0 + (size_t) c0) * (size_t) nb + b);
                const float s1 = __ldg(a.inv + (row0 + (size_t) c1) * (size_t) nb + b);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float sc = (j & 1) ? s1 : s0;
                    rh0[g][j] = fmaf(dh0[g][j], sc, rh0[g][j]);
                    rh1[g][j] = fmaf(dh1[g][j], sc, rh1[g][j]);
                }
            }
        }
    }
    // Signal dependents only after the K-loop: launching them earlier parks their blocks on SM slots while they wait.
    bk::pdl_launch_dependents();
#pragma unroll
    for (int g = 0; g < G_MAX; ++g) {
        const int c0 = 8 * g + 2 * tig, c1 = c0 + 1;
        if (c0 < a.T) {
            part[0][warp][c0][gid] = rh0[g][0];
            part[0][warp][c0][gid + 8] = rh0[g][2];
            part[1][warp][c0][gid] = rh1[g][0];
            part[1][warp][c0][gid + 8] = rh1[g][2];
        }
        if (c1 < a.T) {
            part[0][warp][c1][gid] = rh0[g][1];
            part[0][warp][c1][gid + 8] = rh0[g][3];
            part[1][warp][c1][gid] = rh1[g][1];
            part[1][warp][c1][gid + 8] = rh1[g][3];
        }
    }
    __syncthreads();
    float* om = a.out + (size_t) m * (size_t) a.T * (size_t) a.rows;
    for (int idx = (int) threadIdx.x; idx < 32 * a.T; idx += 32 * kDecodeWarps) {
        const int c = idx >> 5, o = idx & 31, s2 = o >> 4, o16 = o & 15;
        float v = part[s2][0][c][o16];
#pragma unroll
        for (int w = 1; w < kDecodeWarps; ++w) v += part[s2][w][c][o16];
        om[(size_t) c * (size_t) a.rows + 32 * pb + o] = v;
    }
}

template<class Policy>
__global__ void __launch_bounds__(32 * kDecodeWarps, 5) stq_dense_ws16_kernel(DenseRowsArgs a) {
    __shared__ float part[2][kDecodeWarps][16][16];        // 8 KiB
    alignas(16) __shared__ uint32_t wsmem[kDecodeWarps][2][256];   // 8 KiB
    ws16_stage<Policy>(a, blockIdx.x, threadIdx.x >> 5, threadIdx.x & 31, part, wsmem);
}

// ---- WS32 (T = 17..32): band-pair, 24 KiB SMEM, 4 blocks/SM ----------------------------------------------------------

template<class Policy>
__device__ __forceinline__ void ws32_stage(const DenseRowsArgs& a, unsigned bx, int warp, int lane,
                                           float (*rsmem)[1024], uint32_t (*wsmem)[2][256]) {
    constexpr int G_MAX = 4;
    using LW = typename Policy::LW;
    const int pbands = a.rows / 32, m = (int) bx / pbands, pb = (int) bx % pbands;
    const int n = Policy::rate_n(a, m);
    const int W = n >> 1;
    const LW lw = Policy::make(lane, n);
    const PairParams pp{(m == 0) ? a.mult : a.mult1, (m == 0) ? a.mask0 : a.mask0_1, (m == 0) ? a.mask1 : a.mask1_1};
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int b0 = warp * nb / kDecodeWarps, b1 = (warp + 1) * nb / kDecodeWarps;
    const uint32_t* pair_tiles = (m == 0 ? a.w0 : a.w1) + (size_t) pb * (size_t) kt_n * (size_t) n;

    auto issue_half = [&](int stage, int hidx) {
        const uint4* src4 = (const uint4*) (pair_tiles + (size_t) (4 * hidx) * (size_t) n);
        uint4* dst4 = (uint4*) wsmem[warp][stage];
        if (lane < n) cp_async_cg_16(dst4 + lane, src4 + lane);
        if constexpr (!Policy::kStatic || Policy::kN > 32) {
            if (lane + 32 < n) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
        }
        cp_async_commit();
    };
    if (b0 < b1) issue_half(0, 2 * b0);
    bk::pdl_wait();

    const size_t row0 = (size_t) m * (size_t) a.T;
    const int gid = lane >> 2, tig = lane & 3;
    // rsmem[warp]: [band2(2)][group(4)][j(4)][lane(32)] = 1024 floats = 4 KiB/warp (16 KiB/CTA).
    float* rw = rsmem[warp];
    auto ridx = [&](int bd, int grp, int j) { return ((bd * G_MAX + grp) * 4 + j) * 32 + lane; };

    float run0[G_MAX][4] = {};
    float run1[G_MAX][4] = {};

    if (b0 < b1) {
#pragma unroll
        for (int k = 0; k < G_MAX * 8; ++k) rw[k * 32 + lane] = 0.f;
        int stage = 0;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            float dh0[G_MAX][4] = {};
            float dh1[G_MAX][4] = {};
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) issue_half(stage ^ 1, 2 * b + half + 1);
                if (has_next) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncwarp();
                const uint32_t* cur = wsmem[warp][stage];
#pragma unroll 1
                for (int i = 0; i < 4; ++i) {
                    const int xoff = 32 * b + 16 * half + 4 * i;
                    uint2 hv[G_MAX];
#pragma unroll
                    for (int g = 0; g < G_MAX; ++g) {
                        if (8 * g < a.T) {
                            const size_t xr = (row0 + (size_t) min(8 * g + gid, a.T - 1)) * (size_t) a.K;
                            hv[g] = __ldg((const uint2*) (a.hi + xr) + tig + xoff);
                        }
                    }
                    const uint32_t* t0 = cur + i * n;
                    const uint32_t* t1 = t0 + W;
                    uint32_t w0[LW::NW], af[4];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                    Policy::frag(lw, w0, pp, af);
#pragma unroll
                    for (int g = 0; g < G_MAX; ++g)
                        if (8 * g < a.T) mma16816(dh0[g], af, hv[g].x, hv[g].y);
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                    Policy::frag(lw, w0, pp, af);
#pragma unroll
                    for (int g = 0; g < G_MAX; ++g)
                        if (8 * g < a.T) mma16816(dh1[g], af, hv[g].x, hv[g].y);
                }
                __syncwarp();
                stage ^= 1;
            }
#pragma unroll
            for (int g = 0; g < G_MAX; ++g) {
                if (8 * g < a.T) {
                    const int c0 = min(8 * g + 2 * tig, a.T - 1);
                    const int c1 = min(8 * g + 2 * tig + 1, a.T - 1);
                    const float s0 = __ldg(a.inv + (row0 + (size_t) c0) * (size_t) nb + b);
                    const float s1 = __ldg(a.inv + (row0 + (size_t) c1) * (size_t) nb + b);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float sc = (j & 1) ? s1 : s0;
                        rw[ridx(0, g, j)] = fmaf(dh0[g][j], sc, rw[ridx(0, g, j)]);
                        rw[ridx(1, g, j)] = fmaf(dh1[g][j], sc, rw[ridx(1, g, j)]);
                    }
                }
            }
        }
#pragma unroll
        for (int g = 0; g < G_MAX; ++g) {
            if (8 * g < a.T) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    run0[g][j] = rw[ridx(0, g, j)];
                    run1[g][j] = rw[ridx(1, g, j)];
                }
            }
        }
        __syncwarp();
    }
    // Signal dependents only after the K-loop: launching them earlier parks their blocks on SM slots while they wait.
    bk::pdl_launch_dependents();
    auto pidx = [](int bd, int tok, int o16) { return (bd * 32 + tok) * 16 + o16; };
#pragma unroll
    for (int g = 0; g < G_MAX; ++g) {
        const int c0 = 8 * g + 2 * tig, c1 = c0 + 1;
        if (c0 < a.T) {
            rw[pidx(0, c0, gid)] = run0[g][0];
            rw[pidx(0, c0, gid + 8)] = run0[g][2];
            rw[pidx(1, c0, gid)] = run1[g][0];
            rw[pidx(1, c0, gid + 8)] = run1[g][2];
        }
        if (c1 < a.T) {
            rw[pidx(0, c1, gid)] = run0[g][1];
            rw[pidx(0, c1, gid + 8)] = run0[g][3];
            rw[pidx(1, c1, gid)] = run1[g][1];
            rw[pidx(1, c1, gid + 8)] = run1[g][3];
        }
    }
    __syncthreads();
    float* om = a.out + (size_t) m * (size_t) a.T * (size_t) a.rows;
    for (int idx = (int) threadIdx.x; idx < 32 * a.T; idx += 32 * kDecodeWarps) {
        const int c = idx >> 5, o = idx & 31, s2 = o >> 4, o16 = o & 15;
        const int off = pidx(s2, c, o16);
        float v = rsmem[0][off];
#pragma unroll
        for (int w = 1; w < kDecodeWarps; ++w) v += rsmem[w][off];
        om[(size_t) c * (size_t) a.rows + 32 * pb + o] = v;
    }
}

template<class Policy>
__global__ void __launch_bounds__(32 * kDecodeWarps, 4) stq_dense_ws32_kernel(DenseRowsArgs a) {
    __shared__ float rsmem[kDecodeWarps][1024];             // 16 KiB
    alignas(16) __shared__ uint32_t wsmem[kDecodeWarps][2][256];   // 8 KiB
    ws32_stage<Policy>(a, blockIdx.x, threadIdx.x >> 5, threadIdx.x & 31, rsmem, wsmem);
}

// ---- WS64 (T = 33..64): single band with 2-stage cp.async.cg weights, 24 KiB SMEM, 3 blocks/SM -----------------------

template<class Policy>
__device__ __forceinline__ void ws64_stage(const DenseRowsArgs& a, unsigned bx, int warp, int lane,
                                           float (*rsmem)[1024], uint32_t (*wsmem)[2][256]) {
    constexpr int G_MAX = 8;
    using LW = typename Policy::LW;
    const int bands = a.rows / 16, m = (int) bx / bands, band = (int) bx % bands;
    const int n = Policy::rate_n(a, m);
    const int W = n >> 1;
    const LW lw = Policy::make(lane, n);
    const PairParams pp{(m == 0) ? a.mult : a.mult1, (m == 0) ? a.mask0 : a.mask0_1, (m == 0) ? a.mask1 : a.mask1_1};
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int b0 = warp * nb / kDecodeWarps, b1 = (warp + 1) * nb / kDecodeWarps;
    const uint32_t* pair_tiles = (m == 0 ? a.w0 : a.w1) + (size_t) (band >> 1) * (size_t) kt_n * (size_t) n;
    const int band_off = (band & 1) * W;

    auto issue_half = [&](int stage, int hidx) {
        const uint4* src4 = (const uint4*) (pair_tiles + (size_t) (4 * hidx) * (size_t) n);
        uint4* dst4 = (uint4*) wsmem[warp][stage];
        if (lane < n) cp_async_cg_16(dst4 + lane, src4 + lane);
        if constexpr (!Policy::kStatic || Policy::kN > 32) {
            if (lane + 32 < n) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
        }
        cp_async_commit();
    };
    if (b0 < b1) issue_half(0, 2 * b0);
    bk::pdl_wait();

    const size_t row0 = (size_t) m * (size_t) a.T;
    const int gid = lane >> 2, tig = lane & 3;
    float* rw = rsmem[warp];
    auto ridx = [&](int g, int j) { return (g * 4 + j) * 32 + lane; };

    if (b0 < b1) {
#pragma unroll
        for (int k = 0; k < G_MAX * 4; ++k) rw[k * 32 + lane] = 0.f;
        int stage = 0;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            float dh[G_MAX][4] = {};
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) issue_half(stage ^ 1, 2 * b + half + 1);
                if (has_next) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncwarp();
                const uint32_t* cur = wsmem[warp][stage] + band_off;
#pragma unroll 1
                for (int i = 0; i < 4; ++i) {
                    const uint32_t* tptr = cur + i * n;
                    uint32_t w0[LW::NW], af[4];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = tptr[lw.idx[j]];
                    Policy::frag(lw, w0, pp, af);
                    const int xoff = 32 * b + 16 * half + 4 * i;
#pragma unroll
                    for (int g = 0; g < G_MAX; ++g) {
                        if (8 * g < a.T) {
                            const size_t xr = (row0 + (size_t) min(8 * g + gid, a.T - 1)) * (size_t) a.K;
                            const uint2 hv = __ldg((const uint2*) (a.hi + xr) + tig + xoff);
                            mma16816(dh[g], af, hv.x, hv.y);
                        }
                    }
                }
                __syncwarp();
                stage ^= 1;
            }
#pragma unroll
            for (int g = 0; g < G_MAX; ++g) {
                if (8 * g < a.T) {
                    const int c0 = min(8 * g + 2 * tig, a.T - 1);
                    const int c1 = min(8 * g + 2 * tig + 1, a.T - 1);
                    const float s0 = __ldg(a.inv + (row0 + (size_t) c0) * (size_t) nb + b);
                    const float s1 = __ldg(a.inv + (row0 + (size_t) c1) * (size_t) nb + b);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float sc = (j & 1) ? s1 : s0;
                        rw[ridx(g, j)] = fmaf(dh[g][j], sc, rw[ridx(g, j)]);
                    }
                }
            }
        }
    }
    float run[G_MAX][4] = {};
    if (b0 < b1) {
#pragma unroll
        for (int g = 0; g < G_MAX; ++g) {
            if (8 * g < a.T) {
#pragma unroll
                for (int j = 0; j < 4; ++j) run[g][j] = rw[ridx(g, j)];
            }
        }
        __syncwarp();
    }
    // Signal dependents only after the K-loop: launching them earlier parks their blocks on SM slots while they wait.
    bk::pdl_launch_dependents();
#pragma unroll
    for (int g = 0; g < G_MAX; ++g) {
        const int c0 = 8 * g + 2 * tig, c1 = c0 + 1;
        if (c0 < a.T) {
            rw[c0 * 16 + gid] = run[g][0];
            rw[c0 * 16 + gid + 8] = run[g][2];
        }
        if (c1 < a.T) {
            rw[c1 * 16 + gid] = run[g][1];
            rw[c1 * 16 + gid + 8] = run[g][3];
        }
    }
    __syncthreads();
    float* om = a.out + (size_t) m * (size_t) a.T * (size_t) a.rows;
    for (int idx = (int) threadIdx.x; idx < 16 * a.T; idx += 32 * kDecodeWarps) {
        const int c = idx >> 4, o = idx & 15;
        const int off = c * 16 + o;
        float v = rsmem[0][off];
#pragma unroll
        for (int w = 1; w < kDecodeWarps; ++w) v += rsmem[w][off];
        om[(size_t) c * (size_t) a.rows + 16 * band + o] = v;
    }
}

template<class Policy>
__global__ void __launch_bounds__(32 * kDecodeWarps, 3) stq_dense_ws64_kernel(DenseRowsArgs a) {
    __shared__ float rsmem[kDecodeWarps][1024];             // 16 KiB
    alignas(16) __shared__ uint32_t wsmem[kDecodeWarps][2][256];   // 8 KiB
    ws64_stage<Policy>(a, blockIdx.x, threadIdx.x >> 5, threadIdx.x & 31, rsmem, wsmem);
}

template<class Kernel>
void launch_ws_grid(Kernel kernel, dim3 grd, dim3 blk, cudaStream_t st, const DenseRowsArgs& a) {
    // Same Blackwell sub-wave PDL load-imbalance guard as stq_dense.cu (launch_t8_grid): sub-wave grids (< 512 blocks)
    // launch plain so all SMs receive an even share of blocks.
    if (grd.x < 512u) {
        (void) bk::pdl_consume_plain();
        kernel<<<grd, blk, 0, st>>>(a);
    } else {
        bk::launch_pdl(kernel, grd, blk, 0, st, a);
    }
}

}  // namespace

void launch_dense_ws(const DenseRowsArgs& a, cudaStream_t st) {
    const dim3 blk(32 * kDecodeWarps);
    if (a.T <= 16) {
        const dim3 grd((unsigned) (a.n_mat * (a.rows / 32)));
        if (a.n_mat == 2 && a.n != a.n1) {
            // Mixed-rate dual: stq_dense_swiglu / stq_dense_mlp keep both rates within one Dyn bucket.
            if (a.n <= 42 && a.n1 <= 42) launch_ws_grid(stq_dense_ws16_kernel<DynWsPolicy<1>>, grd, blk, st, a);
            else launch_ws_grid(stq_dense_ws16_kernel<DynWsPolicy<2>>, grd, blk, st, a);
        } else {
            // Static rates: the hot 40..64 (the -v2 packs' 46..62 among them); every other rate runs dynamic.
            switch (a.n) {
                case 40: launch_ws_grid(stq_dense_ws16_kernel<StaticWsPolicy<40>>, grd, blk, st, a); break;
                case 46: launch_ws_grid(stq_dense_ws16_kernel<StaticWsPolicy<46>>, grd, blk, st, a); break;
                case 48: launch_ws_grid(stq_dense_ws16_kernel<StaticWsPolicy<48>>, grd, blk, st, a); break;
                case 50: launch_ws_grid(stq_dense_ws16_kernel<StaticWsPolicy<50>>, grd, blk, st, a); break;
                case 52: launch_ws_grid(stq_dense_ws16_kernel<StaticWsPolicy<52>>, grd, blk, st, a); break;
                case 54: launch_ws_grid(stq_dense_ws16_kernel<StaticWsPolicy<54>>, grd, blk, st, a); break;
                case 56: launch_ws_grid(stq_dense_ws16_kernel<StaticWsPolicy<56>>, grd, blk, st, a); break;
                case 58: launch_ws_grid(stq_dense_ws16_kernel<StaticWsPolicy<58>>, grd, blk, st, a); break;
                case 60: launch_ws_grid(stq_dense_ws16_kernel<StaticWsPolicy<60>>, grd, blk, st, a); break;
                case 62: launch_ws_grid(stq_dense_ws16_kernel<StaticWsPolicy<62>>, grd, blk, st, a); break;
                case 64: launch_ws_grid(stq_dense_ws16_kernel<StaticWsPolicy<64>>, grd, blk, st, a); break;
                default:
                    if (a.n <= 42) launch_ws_grid(stq_dense_ws16_kernel<DynWsPolicy<1>>, grd, blk, st, a);
                    else launch_ws_grid(stq_dense_ws16_kernel<DynWsPolicy<2>>, grd, blk, st, a);
                    break;
            }
        }
    } else if (a.T <= 32) {
        const dim3 grd((unsigned) (a.n_mat * (a.rows / 32)));
        if (a.n_mat == 2 && a.n != a.n1) {
            if (a.n <= 42 && a.n1 <= 42) launch_ws_grid(stq_dense_ws32_kernel<DynWsPolicy<1>>, grd, blk, st, a);
            else launch_ws_grid(stq_dense_ws32_kernel<DynWsPolicy<2>>, grd, blk, st, a);
        } else {
            switch (a.n) {
                case 40: launch_ws_grid(stq_dense_ws32_kernel<StaticWsPolicy<40>>, grd, blk, st, a); break;
                case 48: launch_ws_grid(stq_dense_ws32_kernel<StaticWsPolicy<48>>, grd, blk, st, a); break;
                case 56: launch_ws_grid(stq_dense_ws32_kernel<StaticWsPolicy<56>>, grd, blk, st, a); break;
                case 64: launch_ws_grid(stq_dense_ws32_kernel<StaticWsPolicy<64>>, grd, blk, st, a); break;
                default:
                    if (a.n <= 42) launch_ws_grid(stq_dense_ws32_kernel<DynWsPolicy<1>>, grd, blk, st, a);
                    else launch_ws_grid(stq_dense_ws32_kernel<DynWsPolicy<2>>, grd, blk, st, a);
                    break;
            }
        }
    } else {
        const dim3 grd((unsigned) (a.n_mat * (a.rows / 16)));
        if (a.n_mat == 2 && a.n != a.n1) {
            if (a.n <= 42 && a.n1 <= 42) launch_ws_grid(stq_dense_ws64_kernel<DynWsPolicy<1>>, grd, blk, st, a);
            else launch_ws_grid(stq_dense_ws64_kernel<DynWsPolicy<2>>, grd, blk, st, a);
        } else {
            switch (a.n) {
                case 40: launch_ws_grid(stq_dense_ws64_kernel<StaticWsPolicy<40>>, grd, blk, st, a); break;
                case 48: launch_ws_grid(stq_dense_ws64_kernel<StaticWsPolicy<48>>, grd, blk, st, a); break;
                case 56: launch_ws_grid(stq_dense_ws64_kernel<StaticWsPolicy<56>>, grd, blk, st, a); break;
                case 64: launch_ws_grid(stq_dense_ws64_kernel<StaticWsPolicy<64>>, grd, blk, st, a); break;
                default:
                    if (a.n <= 42) launch_ws_grid(stq_dense_ws64_kernel<DynWsPolicy<1>>, grd, blk, st, a);
                    else launch_ws_grid(stq_dense_ws64_kernel<DynWsPolicy<2>>, grd, blk, st, a);
                    break;
            }
        }
    }
}

}  // namespace basalt::models::museglimmer::stq_detail
