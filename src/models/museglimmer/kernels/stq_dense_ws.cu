// src/models/museglimmer/kernels/stq_dense_ws.cu - weight-stationary dense STQ-Trellis (PAIR1) decode kernels for
// T = 9..64 (WS16 for --spec 16, WS32 band-pair cp.async.cg for T = 17..32, WS64 for T = 33..64).
// All variants use the exact same NWARP = 4 K-block partition, mma.m16n8k16 order, and warp reduction order as
// stq_dense.cu (T = 1..8), guaranteeing 32-bit row identity across T = 1..64.
#include "stq_dense_internal.cuh"

#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::museglimmer::stq_detail {
namespace {

namespace bk = basalt::kernels;

template<int N>
struct StaticWsPolicy {
    using LW = StaticPairWin<N>;
    static constexpr bool kStatic = true;
    static constexpr int kN = N;
    static __device__ __forceinline__ LW make(int lane, int) { return LW(lane); }
    static __device__ __forceinline__ int rate_n(const DenseRowsArgs&) { return N; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const DenseRowsArgs&,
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
    static __device__ __forceinline__ int rate_n(const DenseRowsArgs& a) { return a.n; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const DenseRowsArgs& a,
                                                uint32_t (&af)[4]) {
        lw.frag(w, a.mult, a.mask0, a.mask1, af);
    }
};

// ---- WS16 (T = 9..16) & WS32 (T = 17..32): Weight-Stationary band-pair (32 outputs/block, 2-stage cp.async.cg) -------
// 1x weight load + 1x PAIR1 decode reused across all G_MAX = 2 (WS16) or G_MAX = 4 (WS32) token groups.
// Static SMEM: WS16 = 16 KiB rsmem + 8 KiB wsmem = 24 KiB; WS32 = 32 KiB rsmem + 8 KiB wsmem = 40 KiB (<= 48 KiB).

template<class Policy, int G_MAX>
__device__ __forceinline__ void ws_pair_stage(const DenseRowsArgs& a, unsigned bx, int warp, int lane,
                                              float (*rsmem)[G_MAX * 512], uint32_t (*wsmem)[2][256]) {
    using LW = typename Policy::LW;
    const int n = Policy::rate_n(a);
    const int W = n >> 1;
    const LW lw = Policy::make(lane, n);
    const int pbands = a.rows / 32, m = (int) bx / pbands, pb = (int) bx % pbands;
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int b0 = warp * nb / kDecodeWarps, b1 = (warp + 1) * nb / kDecodeWarps;
    const uint32_t* pair_tiles = (m == 0 ? a.w0 : a.w1) + (size_t) pb * (size_t) kt_n * (size_t) n;

    bk::pdl_launch_dependents();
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
    // rsmem[warp] layout during K-loop: [band2(2)][group(G_MAX)][hilo(2)][j(4)][lane(32)] = G_MAX * 512 floats.
    float* rw = rsmem[warp];
    auto ridx = [&](int bd, int grp, int hl, int j) {
        return (((bd * G_MAX + grp) * 2 + hl) * 4 + j) * 32 + lane;
    };

    float run0[G_MAX][4] = {};
    float run1[G_MAX][4] = {};

    if (b0 < b1) {
#pragma unroll
        for (int k = 0; k < G_MAX * 16; ++k) rw[k * 32 + lane] = 0.f;
        int stage = 0;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            float dh0[G_MAX][4] = {};
            float dl0[G_MAX][4] = {};
            float dh1[G_MAX][4] = {};
            float dl1[G_MAX][4] = {};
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
                    uint2 hv[G_MAX], lv[G_MAX];
#pragma unroll
                    for (int g = 0; g < G_MAX; ++g) {
                        if (8 * g < a.T) {
                            const size_t xr = (row0 + (size_t) min(8 * g + gid, a.T - 1)) * (size_t) a.K;
                            hv[g] = __ldg((const uint2*) (a.hi + xr) + tig + xoff);
                            lv[g] = __ldg((const uint2*) (a.lo + xr) + tig + xoff);
                        }
                    }
                    const uint32_t* t0 = cur + i * n;
                    const uint32_t* t1 = t0 + W;
                    uint32_t w0[LW::NW], af[4];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                    Policy::frag(lw, w0, a, af);
#pragma unroll
                    for (int g = 0; g < G_MAX; ++g) {
                        if (8 * g < a.T) {
                            mma16816(dh0[g], af, hv[g].x, hv[g].y);
                            mma16816(dl0[g], af, lv[g].x, lv[g].y);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                    Policy::frag(lw, w0, a, af);
#pragma unroll
                    for (int g = 0; g < G_MAX; ++g) {
                        if (8 * g < a.T) {
                            mma16816(dh1[g], af, hv[g].x, hv[g].y);
                            mma16816(dl1[g], af, lv[g].x, lv[g].y);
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
                        rw[ridx(0, g, 0, j)] = fmaf(dh0[g][j], sc, rw[ridx(0, g, 0, j)]);
                        rw[ridx(0, g, 1, j)] = fmaf(dl0[g][j], sc, rw[ridx(0, g, 1, j)]);
                        rw[ridx(1, g, 0, j)] = fmaf(dh1[g][j], sc, rw[ridx(1, g, 0, j)]);
                        rw[ridx(1, g, 1, j)] = fmaf(dl1[g][j], sc, rw[ridx(1, g, 1, j)]);
                    }
                }
            }
        }
#pragma unroll
        for (int g = 0; g < G_MAX; ++g) {
            if (8 * g < a.T) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    run0[g][j] = rw[ridx(0, g, 0, j)] + rw[ridx(0, g, 1, j)];
                    run1[g][j] = rw[ridx(1, g, 0, j)] + rw[ridx(1, g, 1, j)];
                }
            }
        }
        __syncwarp();
    }
    // Reuse rsmem[warp] as part[band2(2)][tok(8 * G_MAX)][o16(16)] (G_MAX * 256 floats <= G_MAX * 512 floats).
    auto pidx = [](int bd, int tok, int o16) { return (bd * (8 * G_MAX) + tok) * 16 + o16; };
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
__global__ void __launch_bounds__(32 * kDecodeWarps, 4) stq_dense_ws16_kernel(DenseRowsArgs a) {
    __shared__ float rsmem[kDecodeWarps][1024];
    alignas(16) __shared__ uint32_t wsmem[kDecodeWarps][2][256];
    ws_pair_stage<Policy, 2>(a, blockIdx.x, threadIdx.x >> 5, threadIdx.x & 31, rsmem, wsmem);
}

template<class Policy>
__global__ void __launch_bounds__(32 * kDecodeWarps, 2) stq_dense_ws32_kernel(DenseRowsArgs a) {
    __shared__ float rsmem[kDecodeWarps][2048];
    alignas(16) __shared__ uint32_t wsmem[kDecodeWarps][2][256];
    ws_pair_stage<Policy, 4>(a, blockIdx.x, threadIdx.x >> 5, threadIdx.x & 31, rsmem, wsmem);
}

// ---- WS64 (T = 33..64): Weight-Stationary single band (16 outputs/block, 1x PAIR1 decode across 8 groups) ------------

template<class Policy>
__device__ __forceinline__ void ws64_stage(const DenseRowsArgs& a, unsigned bx, int warp, int lane,
                                           float (*rsmem)[2048]) {
    constexpr int G_MAX = 8;
    using LW = typename Policy::LW;
    const int n = Policy::rate_n(a);
    const LW lw = Policy::make(lane, n);
    const int bands = a.rows / 16, m = (int) bx / bands, band = (int) bx % bands;
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int b0 = warp * nb / kDecodeWarps, b1 = (warp + 1) * nb / kDecodeWarps;
    const size_t bwords = (size_t) (band >> 1) * (size_t) kt_n * (size_t) n + (size_t) (band & 1) * (size_t) (n >> 1);
    const uint32_t* tiles = (m == 0 ? a.w0 : a.w1) + bwords;

    bk::pdl_launch_dependents();
    bk::pdl_wait();

    const size_t row0 = (size_t) m * (size_t) a.T;
    const int gid = lane >> 2, tig = lane & 3;
    float* rw = rsmem[warp];
    auto ridx = [&](int g, int hl, int j) { return ((g * 2 + hl) * 4 + j) * 32 + lane; };

    float run[G_MAX][4] = {};

    if (b0 < b1) {
#pragma unroll
        for (int k = 0; k < G_MAX * 8; ++k) rw[k * 32 + lane] = 0.f;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            float dh[G_MAX][4] = {};
            float dl[G_MAX][4] = {};
            const uint32_t* tb = tiles + (size_t) (8 * b) * (size_t) n;
#pragma unroll 1
            for (int i = 0; i < 8; ++i) {
                const uint32_t* tptr = tb + (size_t) i * (size_t) n;
                uint32_t w0[LW::NW], af[4];
#pragma unroll
                for (int j = 0; j < LW::NW; ++j) w0[j] = __ldg(tptr + lw.idx[j]);
                Policy::frag(lw, w0, a, af);
                const int xoff = 32 * b + 4 * i;
#pragma unroll
                for (int g = 0; g < G_MAX; ++g) {
                    if (8 * g < a.T) {
                        const size_t xr = (row0 + (size_t) min(8 * g + gid, a.T - 1)) * (size_t) a.K;
                        const uint2 hv = __ldg((const uint2*) (a.hi + xr) + tig + xoff);
                        const uint2 lv = __ldg((const uint2*) (a.lo + xr) + tig + xoff);
                        mma16816(dh[g], af, hv.x, hv.y);
                        mma16816(dl[g], af, lv.x, lv.y);
                    }
                }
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
                        rw[ridx(g, 0, j)] = fmaf(dh[g][j], sc, rw[ridx(g, 0, j)]);
                        rw[ridx(g, 1, j)] = fmaf(dl[g][j], sc, rw[ridx(g, 1, j)]);
                    }
                }
            }
        }
#pragma unroll
        for (int g = 0; g < G_MAX; ++g) {
            if (8 * g < a.T) {
#pragma unroll
                for (int j = 0; j < 4; ++j) run[g][j] = rw[ridx(g, 0, j)] + rw[ridx(g, 1, j)];
            }
        }
        __syncwarp();
    }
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
__global__ void __launch_bounds__(32 * kDecodeWarps, 2) stq_dense_ws64_kernel(DenseRowsArgs a) {
    __shared__ float rsmem[kDecodeWarps][2048];
    ws64_stage<Policy>(a, blockIdx.x, threadIdx.x >> 5, threadIdx.x & 31, rsmem);
}

}  // namespace

void launch_dense_ws(const DenseRowsArgs& a, cudaStream_t st) {
    const dim3 blk(32 * kDecodeWarps);
    if (a.T <= 16) {
        const dim3 grd((unsigned) (a.n_mat * (a.rows / 32)));
        switch (a.n) {
            case 40: bk::launch_pdl(stq_dense_ws16_kernel<StaticWsPolicy<40>>, grd, blk, 0, st, a); break;
            case 48: bk::launch_pdl(stq_dense_ws16_kernel<StaticWsPolicy<48>>, grd, blk, 0, st, a); break;
            case 56: bk::launch_pdl(stq_dense_ws16_kernel<StaticWsPolicy<56>>, grd, blk, 0, st, a); break;
            case 64: bk::launch_pdl(stq_dense_ws16_kernel<StaticWsPolicy<64>>, grd, blk, 0, st, a); break;
            default:
                if (a.n <= 42) bk::launch_pdl(stq_dense_ws16_kernel<DynWsPolicy<1>>, grd, blk, 0, st, a);
                else bk::launch_pdl(stq_dense_ws16_kernel<DynWsPolicy<2>>, grd, blk, 0, st, a);
                break;
        }
    } else if (a.T <= 32) {
        const dim3 grd((unsigned) (a.n_mat * (a.rows / 32)));
        switch (a.n) {
            case 40: bk::launch_pdl(stq_dense_ws32_kernel<StaticWsPolicy<40>>, grd, blk, 0, st, a); break;
            case 48: bk::launch_pdl(stq_dense_ws32_kernel<StaticWsPolicy<48>>, grd, blk, 0, st, a); break;
            case 56: bk::launch_pdl(stq_dense_ws32_kernel<StaticWsPolicy<56>>, grd, blk, 0, st, a); break;
            case 64: bk::launch_pdl(stq_dense_ws32_kernel<StaticWsPolicy<64>>, grd, blk, 0, st, a); break;
            default:
                if (a.n <= 42) bk::launch_pdl(stq_dense_ws32_kernel<DynWsPolicy<1>>, grd, blk, 0, st, a);
                else bk::launch_pdl(stq_dense_ws32_kernel<DynWsPolicy<2>>, grd, blk, 0, st, a);
                break;
        }
    } else {
        const dim3 grd((unsigned) (a.n_mat * (a.rows / 16)));
        switch (a.n) {
            case 40: bk::launch_pdl(stq_dense_ws64_kernel<StaticWsPolicy<40>>, grd, blk, 0, st, a); break;
            case 48: bk::launch_pdl(stq_dense_ws64_kernel<StaticWsPolicy<48>>, grd, blk, 0, st, a); break;
            case 56: bk::launch_pdl(stq_dense_ws64_kernel<StaticWsPolicy<56>>, grd, blk, 0, st, a); break;
            case 64: bk::launch_pdl(stq_dense_ws64_kernel<StaticWsPolicy<64>>, grd, blk, 0, st, a); break;
            default:
                if (a.n <= 42) bk::launch_pdl(stq_dense_ws64_kernel<DynWsPolicy<1>>, grd, blk, 0, st, a);
                else bk::launch_pdl(stq_dense_ws64_kernel<DynWsPolicy<2>>, grd, blk, 0, st, a);
                break;
        }
    }
}

}  // namespace basalt::models::museglimmer::stq_detail
