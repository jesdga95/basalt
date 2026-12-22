// src/kernels/cuda/exl3_band_pair.cuh - fused band-pair cp.async.cg multi-rate PAIR1 kernel for exl3_kernels.cu.
// Processes contiguous even/odd band pairs (2k, 2k+1) in one block, streams 16-byte chunks into warp-private SMEM
// with a 2-stage cp.async.cg L2::evict_first pipeline, reuses transformed activations 2x across both bands, and stays
// zero-spill (STACK:0) across both NARROW (nc <= 4) and 1-pass WIDE (nc = 5..8) paths for all 21 PAIR1 rates.
#pragma once

#include "exl3_rows.cuh"

#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
namespace {

__device__ __forceinline__ uint64_t pair_l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ void pair_cp_async_cg_16_ef(void* smem_ptr, const void* glob_ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned smem_addr = (unsigned) __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(glob_ptr), "l"(pol));
#else
    (void) pol;
    *(uint4*) smem_ptr = __ldg((const uint4*) glob_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template<int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

template<bool CHECK_OVER_32 = true>
__device__ __forceinline__ void pair_issue_half_ef(uint32_t* dst, const uint32_t* pair_tiles, int n, int hidx,
                                                   int lane, uint64_t pol) {
    const uint4* src4 = (const uint4*) (pair_tiles + (size_t) (4 * hidx) * (size_t) n);
    uint4* dst4 = (uint4*) dst;
    if (lane < n) pair_cp_async_cg_16_ef(dst4 + lane, src4 + lane, pol);
    if constexpr (CHECK_OVER_32) {
        if (lane + 32 < n) pair_cp_async_cg_16_ef(dst4 + lane + 32, src4 + lane + 32, pol);
    }
    cp_async_commit();
}

template<int KIND>
__device__ __forceinline__ void pair_frag(const PairLaneWin<KIND>& lw, const uint32_t (&w)[PairLaneWin<KIND>::NW],
                                          uint32_t mult, uint32_t mask0, uint32_t mask1, uint32_t (&a)[4]) {
    if constexpr (KIND == 1) {
        const uint32_t v = __funnelshift_r(w[0], w[1], lw.sh[0]);
        a[0] = pair_bits_rot3(bfe16(v, lw.d[0]), mult, mask0, mask1);
        a[1] = pair_bits_rot3(bfe16(v, lw.d[2]), mult, mask0, mask1);
        a[2] = pair_bits_rot3(bfe16(v, lw.d[1]), mult, mask0, mask1);
        a[3] = pair_bits_rot3(v & 0xffffu, mult, mask0, mask1);
    } else {
        const uint32_t v0 = __funnelshift_r(w[0], w[1], lw.sh[0]);
        const uint32_t v1 = __funnelshift_r(w[2], w[3], lw.sh[1]);
        a[0] = pair_bits_rot3(bfe16(v0, lw.d[0]), mult, mask0, mask1);
        a[1] = pair_bits_rot3(bfe16(v1, lw.d[1]), mult, mask0, mask1);
        a[2] = pair_bits_rot3(v0 & 0xffffu, mult, mask0, mask1);
        a[3] = pair_bits_rot3(v1 & 0xffffu, mult, mask0, mask1);
    }
}

// Compile-time PAIR1 bit-window extractor for specialized KIND=2 high-rate paths.
template<int N>
struct FastPairLaneWin {
    static constexpr int W = N >> 1;
    static constexpr int kind = LaneWin<0, N>::kind;
    static constexpr int NW = LaneWin<0, N>::NW;
    int idx[NW];
    int sh[2];
    __device__ __forceinline__ explicit FastPairLaneWin(int lane) {
        const int e0 = pair_step_end(N, 8 * lane - 1);
#pragma unroll
        for (int g = 0; g < (kind == 1 ? 1 : 2); ++g) {
            const int e = e0 + (kind == 1 ? pair_step_end(N, 7) : pair_step_end(N, 4 * g + 3));
            const int hi = (e - 1) >> 5, m1 = hi == 0 ? W - 1 : hi - 1;
            sh[g] = ((hi + 1) << 5) - e;
            idx[2 * g] = hi;
            idx[2 * g + 1] = m1;
        }
    }
    static __device__ __forceinline__ uint32_t ext16(uint32_t v, int o) {
        if (o == 0) return v & 0xffffu;
        if (o == 8) return __byte_perm(v, 0u, 0x4421);
        if (o == 16) return v >> 16;
        return (v >> o) & 0xffffu;
    }
    __device__ __forceinline__ void frag(const uint32_t (&w)[NW], uint32_t (&a)[4]) const {
        constexpr PairRow p = pair_row(N);
        constexpr uint32_t m1 = pair_mask1_rot3(p);
        if constexpr (kind == 1) {
            const uint32_t v = __funnelshift_r(w[0], w[1], sh[0]);
            a[0] = pair_bits_rot3(ext16(v, pair_step_end(N, 7) - pair_step_end(N, 1)), p.mult, p.mask0, m1);
            a[1] = pair_bits_rot3(ext16(v, pair_step_end(N, 7) - pair_step_end(N, 5)), p.mult, p.mask0, m1);
            a[2] = pair_bits_rot3(ext16(v, pair_step_end(N, 7) - pair_step_end(N, 3)), p.mult, p.mask0, m1);
            a[3] = pair_bits_rot3(v & 0xffffu, p.mult, p.mask0, m1);
        } else {
            const uint32_t v0 = __funnelshift_r(w[0], w[1], sh[0]);
            const uint32_t v1 = __funnelshift_r(w[2], w[3], sh[1]);
            a[0] = pair_bits_rot3(ext16(v0, pair_step_end(N, 3) - pair_step_end(N, 1)), p.mult, p.mask0, m1);
            a[1] = pair_bits_rot3(ext16(v1, pair_step_end(N, 7) - pair_step_end(N, 5)), p.mult, p.mask0, m1);
            a[2] = pair_bits_rot3(v0 & 0xffffu, p.mult, p.mask0, m1);
            a[3] = pair_bits_rot3(v1 & 0xffffu, p.mult, p.mask0, m1);
        }
    }
};

// 2-stage cp.async.cg L2::evict_first band-pair inner loop (NARROW: nc <= 4, compile-time rate N).
template<int N, int STAGE_W>
__device__ __forceinline__ void band_pair_cpasync_narrow_static(
    const uint32_t* __restrict__ pair_tiles, int b0, int b1, const ActRef& x,
    int row0, int nc, int n_in, float (*part0)[16], float (*part1)[16],
    uint32_t (*wsmem)[STAGE_W], int lane, bool preloaded_stage0) {
    constexpr int W = N >> 1;
    using LW = FastPairLaneWin<N>;
    const LW lw(lane);
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad;
    const int eb = gid & 3, ec0 = (2 * tig) & 3, ec1 = ec0 + 1;
    const size_t xrow = (size_t) (row0 + min(eb, nc - 1)) * (size_t) n_in;
    const uint2* __restrict__ xh = (const uint2*) ((gid >= 4 ? x.lo : x.hi) + xrow) + tig;
    const uint32_t inv_off0 = (uint32_t) (row0 + min(ec0, nc - 1)) * (uint32_t) nb;
    const uint32_t inv_off1 = (uint32_t) (row0 + min(ec1, nc - 1)) * (uint32_t) nb;

    float rh0[4] = {0.f, 0.f, 0.f, 0.f};
    float rh1[4] = {0.f, 0.f, 0.f, 0.f};

    if (b0 < b1) {
        const uint64_t pol = pair_l2_evict_first_policy();
        if (!preloaded_stage0) pair_issue_half_ef<(N > 32)>(wsmem[0], pair_tiles, N, 2 * b0, lane, pol);
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            float dh0[4] = {0.f, 0.f, 0.f, 0.f};
            float dh1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) pair_issue_half_ef<(N > 32)>(wsmem[half ^ 1], pair_tiles, N, 2 * b + half + 1, lane, pol);
                uint2 h[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) h[i] = __ldg(xh + 32 * b + 16 * half + 4 * i);
                if (has_next) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncwarp();
                const uint32_t* cur = wsmem[half];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t* t0 = cur + i * N;
                    const uint32_t* t1 = t0 + W;
                    uint32_t w0[LW::NW], a[4];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                    lw.frag(w0, a);
                    mma16816(dh0, a, h[i].x, h[i].y);
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                    lw.frag(w0, a);
                    mma16816(dh1, a, h[i].x, h[i].y);
                }
                __syncwarp();
            }
            const float s0 = __ldg(x.inv + (size_t) (inv_off0 + (uint32_t) b));
            const float s1 = __ldg(x.inv + (size_t) (inv_off1 + (uint32_t) b));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                rh0[j] = fmaf(dh0[j], j & 1 ? s1 : s0, rh0[j]);
                rh1[j] = fmaf(dh1[j], j & 1 ? s1 : s0, rh1[j]);
            }
        }
    }
    float run0[4], run1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        run0[j] = rh0[j] + __shfl_xor_sync(0xffffffffu, rh0[j], 2);
        run1[j] = rh1[j] + __shfl_xor_sync(0xffffffffu, rh1[j], 2);
    }
    if (tig >= 2) return;
    if (ec0 < nc) {
        part0[ec0][gid] = run0[0]; part0[ec0][gid + 8] = run0[2];
        part1[ec0][gid] = run1[0]; part1[ec0][gid + 8] = run1[2];
    }
    if (ec1 < nc) {
        part0[ec1][gid] = run0[1]; part0[ec1][gid + 8] = run0[3];
        part1[ec1][gid] = run1[1]; part1[ec1][gid + 8] = run1[3];
    }
}

// 2-stage cp.async.cg L2::evict_first band-pair inner loop (WIDE: nc = 5..8, compile-time rate N).
// Stashes band-1 running sums in part0/part1 (bank-conflict-free); when HOIST_HL is true, also stashes band-0
// running sums in stash_r0 so all 8 activation loads h[4], l[4] hoist ahead of cp_async_wait at STACK:0.
template<int N, int STAGE_W, bool HOIST_HL>
__device__ __forceinline__ void band_pair_cpasync_wide_static(
    const uint32_t* __restrict__ pair_tiles, int b0, int b1, const ActRef& x,
    int row0, int nc, int n_in, float (*part0)[16], float (*part1)[16], float* stash_r0,
    uint32_t (*wsmem)[STAGE_W], int lane, bool preloaded_stage0) {
    constexpr int W = N >> 1;
    using LW = FastPairLaneWin<N>;
    const LW lw(lane);
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad;
    const int eb = gid, ec0 = 2 * tig, ec1 = ec0 + 1;
    const size_t xrow = (size_t) (row0 + min(eb, nc - 1)) * (size_t) n_in;
    const uint2* __restrict__ xh = (const uint2*) (x.hi + xrow) + tig;
    const ptrdiff_t xl_delta = (const uint2*) x.lo - (const uint2*) x.hi;
    const uint32_t inv_off0 = (uint32_t) (row0 + min(ec0, nc - 1)) * (uint32_t) nb;
    const uint32_t inv_off1 = (uint32_t) (row0 + min(ec1, nc - 1)) * (uint32_t) nb;

    float run0[4] = {0.f, 0.f, 0.f, 0.f};
    float run1[4] = {0.f, 0.f, 0.f, 0.f};

    if (b0 < b1) {
        float rh0[4] = {0.f, 0.f, 0.f, 0.f};
        float rl0[4] = {0.f, 0.f, 0.f, 0.f};
        float* p0 = &part0[0][0];
        float* p1 = &part1[0][0];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            p0[j * 32 + lane] = 0.f;
            p1[j * 32 + lane] = 0.f;
            if constexpr (HOIST_HL) {
                stash_r0[j * 32 + lane] = 0.f;
                stash_r0[(j + 4) * 32 + lane] = 0.f;
            }
        }
        const uint64_t pol = pair_l2_evict_first_policy();
        if (!preloaded_stage0) pair_issue_half_ef<(N > 32)>(wsmem[0], pair_tiles, N, 2 * b0, lane, pol);
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            float dh0[4] = {0.f, 0.f, 0.f, 0.f};
            float dl0[4] = {0.f, 0.f, 0.f, 0.f};
            float dh1[4] = {0.f, 0.f, 0.f, 0.f};
            float dl1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) pair_issue_half_ef<(N > 32)>(wsmem[half ^ 1], pair_tiles, N, 2 * b + half + 1, lane, pol);
                const uint2* xhp = xh + 32 * b + 16 * half;
                if constexpr (HOIST_HL) {
                    uint2 h[4], l[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        h[i] = __ldg(xhp + 4 * i);
                        l[i] = __ldg(xhp + 4 * i + xl_delta);
                    }
                    if (has_next) cp_async_wait<1>();
                    else cp_async_wait<0>();
                    __syncwarp();
                    const uint32_t* cur = wsmem[half];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t* t0 = cur + i * N;
                        const uint32_t* t1 = t0 + W;
                        uint32_t w0[LW::NW], a[4];
#pragma unroll
                        for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                        lw.frag(w0, a);
                        mma16816(dh0, a, h[i].x, h[i].y);
                        mma16816(dl0, a, l[i].x, l[i].y);
#pragma unroll
                        for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                        lw.frag(w0, a);
                        mma16816(dh1, a, h[i].x, h[i].y);
                        mma16816(dl1, a, l[i].x, l[i].y);
                    }
                } else {
                    uint2 hv[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) hv[i] = __ldg(xhp + 4 * i);
                    if (has_next) cp_async_wait<1>();
                    else cp_async_wait<0>();
                    __syncwarp();
                    const uint32_t* cur = wsmem[half];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint2 lv = __ldg(xhp + 4 * i + xl_delta);
                        const uint32_t* t0 = cur + i * N;
                        const uint32_t* t1 = t0 + W;
                        uint32_t w0[LW::NW], a[4];
#pragma unroll
                        for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                        lw.frag(w0, a);
                        mma16816(dh0, a, hv[i].x, hv[i].y);
                        mma16816(dl0, a, lv.x, lv.y);
#pragma unroll
                        for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                        lw.frag(w0, a);
                        mma16816(dh1, a, hv[i].x, hv[i].y);
                        mma16816(dl1, a, lv.x, lv.y);
                    }
                }
                __syncwarp();
            }
            const float s0 = __ldg(x.inv + (size_t) (inv_off0 + (uint32_t) b));
            const float s1 = __ldg(x.inv + (size_t) (inv_off1 + (uint32_t) b));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sc = j & 1 ? s1 : s0;
                if constexpr (HOIST_HL) {
                    stash_r0[j * 32 + lane] = fmaf(dh0[j], sc, stash_r0[j * 32 + lane]);
                    stash_r0[(j + 4) * 32 + lane] = fmaf(dl0[j], sc, stash_r0[(j + 4) * 32 + lane]);
                } else {
                    rh0[j] = fmaf(dh0[j], sc, rh0[j]);
                    rl0[j] = fmaf(dl0[j], sc, rl0[j]);
                }
                p0[j * 32 + lane] = fmaf(dh1[j], sc, p0[j * 32 + lane]);
                p1[j * 32 + lane] = fmaf(dl1[j], sc, p1[j * 32 + lane]);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (HOIST_HL) run0[j] = stash_r0[j * 32 + lane] + stash_r0[(j + 4) * 32 + lane];
            else run0[j] = rh0[j] + rl0[j];
            run1[j] = p0[j * 32 + lane] + p1[j * 32 + lane];
        }
        __syncwarp();
    }
    if (ec0 < nc) {
        part0[ec0][gid] = run0[0]; part0[ec0][gid + 8] = run0[2];
        part1[ec0][gid] = run1[0]; part1[ec0][gid + 8] = run1[2];
    }
    if (ec1 < nc) {
        part0[ec1][gid] = run0[1]; part0[ec1][gid + 8] = run0[3];
        part1[ec1][gid] = run1[1]; part1[ec1][gid + 8] = run1[3];
    }
}

// 2-stage cp.async.cg L2::evict_first band-pair inner loop (NARROW: nc <= 4, unified multi-rate for KIND).
template<int KIND, int STAGE_W>
__device__ __forceinline__ void band_pair_cpasync_narrow(
    const uint32_t* __restrict__ pair_tiles, int n, uint32_t mult, uint32_t mask0, uint32_t mask1,
    int b0, int b1, const ActRef& x, int row0, int nc, int n_in,
    float (*part0)[16], float (*part1)[16], uint32_t (*wsmem)[STAGE_W], int lane, bool preloaded_stage0) {
    using LW = PairLaneWin<KIND>;
    const LW lw(lane, n);
    const int W = n >> 1;
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad;
    const int eb = gid & 3, ec0 = (2 * tig) & 3, ec1 = ec0 + 1;
    const size_t xrow = (size_t) (row0 + min(eb, nc - 1)) * (size_t) n_in;
    const uint2* __restrict__ xh = (const uint2*) ((gid >= 4 ? x.lo : x.hi) + xrow) + tig;
    const uint32_t inv_off0 = (uint32_t) (row0 + min(ec0, nc - 1)) * (uint32_t) nb;
    const uint32_t inv_off1 = (uint32_t) (row0 + min(ec1, nc - 1)) * (uint32_t) nb;

    float rh0[4] = {0.f, 0.f, 0.f, 0.f};
    float rh1[4] = {0.f, 0.f, 0.f, 0.f};

    if (b0 < b1) {
        const uint64_t pol = pair_l2_evict_first_policy();
        if (!preloaded_stage0) pair_issue_half_ef<true>(wsmem[0], pair_tiles, n, 2 * b0, lane, pol);
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            float dh0[4] = {0.f, 0.f, 0.f, 0.f};
            float dh1[4] = {0.f, 0.f, 0.f, 0.f};
            auto do_half = [&](int half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) pair_issue_half_ef<true>(wsmem[half ^ 1], pair_tiles, n, 2 * b + half + 1, lane, pol);
                uint2 h[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) h[i] = __ldg(xh + 32 * b + 16 * half + 4 * i);
                if (has_next) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncwarp();
                const uint32_t* cur = wsmem[half];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t* t0 = cur + i * n;
                    const uint32_t* t1 = t0 + W;
                    uint32_t w0[LW::NW], a[4];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                    pair_frag<KIND>(lw, w0, mult, mask0, mask1, a);
                    mma16816(dh0, a, h[i].x, h[i].y);
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                    pair_frag<KIND>(lw, w0, mult, mask0, mask1, a);
                    mma16816(dh1, a, h[i].x, h[i].y);
                }
                __syncwarp();
            };
            if constexpr (KIND == 1) {
#pragma unroll
                for (int half = 0; half < 2; ++half) do_half(half);
            } else {
#pragma unroll 1
                for (int half = 0; half < 2; ++half) do_half(half);
            }
            const float s0 = __ldg(x.inv + (size_t) (inv_off0 + (uint32_t) b));
            const float s1 = __ldg(x.inv + (size_t) (inv_off1 + (uint32_t) b));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                rh0[j] = fmaf(dh0[j], j & 1 ? s1 : s0, rh0[j]);
                rh1[j] = fmaf(dh1[j], j & 1 ? s1 : s0, rh1[j]);
            }
        }
    }
    float run0[4], run1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        run0[j] = rh0[j] + __shfl_xor_sync(0xffffffffu, rh0[j], 2);
        run1[j] = rh1[j] + __shfl_xor_sync(0xffffffffu, rh1[j], 2);
    }
    if (tig >= 2) return;
    if (ec0 < nc) {
        part0[ec0][gid] = run0[0]; part0[ec0][gid + 8] = run0[2];
        part1[ec0][gid] = run1[0]; part1[ec0][gid + 8] = run1[2];
    }
    if (ec1 < nc) {
        part0[ec1][gid] = run0[1]; part0[ec1][gid + 8] = run0[3];
        part1[ec1][gid] = run1[1]; part1[ec1][gid + 8] = run1[3];
    }
}

// 2-stage cp.async.cg L2::evict_first band-pair inner loop (WIDE: nc = 5..8, 1-pass for all rates of KIND).
// When HOIST_HL is true (LOW_RATE path), stashes band-0 running sums rh0/rl0 alongside band-1 rh1/rl1 in SMEM
// (bank-conflict-free) so all 8 activation loads h[4], l[4] hoist ahead of cp_async_wait at STACK:0.
template<int KIND, int STAGE_W, bool HOIST_HL>
__device__ __forceinline__ void band_pair_cpasync_wide(
    const uint32_t* __restrict__ pair_tiles, int n, uint32_t mult, uint32_t mask0, uint32_t mask1,
    int b0, int b1, const ActRef& x, int row0, int nc, int n_in,
    float (*part0)[16], float (*part1)[16], float* stash_r0, uint32_t (*wsmem)[STAGE_W],
    int lane, bool preloaded_stage0) {
    using LW = PairLaneWin<KIND>;
    const LW lw(lane, n);
    const int W = n >> 1;
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad;
    const int eb = gid, ec0 = 2 * tig, ec1 = ec0 + 1;
    const size_t xrow = (size_t) (row0 + min(eb, nc - 1)) * (size_t) n_in;
    const uint2* __restrict__ xh = (const uint2*) (x.hi + xrow) + tig;
    const ptrdiff_t xl_delta = (const uint2*) x.lo - (const uint2*) x.hi;
    const uint32_t inv_off0 = (uint32_t) (row0 + min(ec0, nc - 1)) * (uint32_t) nb;
    const uint32_t inv_off1 = (uint32_t) (row0 + min(ec1, nc - 1)) * (uint32_t) nb;

    float run0[4] = {0.f, 0.f, 0.f, 0.f};
    float run1[4] = {0.f, 0.f, 0.f, 0.f};

    if (b0 < b1) {
        float rh0[4] = {0.f, 0.f, 0.f, 0.f};
        float rl0[4] = {0.f, 0.f, 0.f, 0.f};
        float* p0 = &part0[0][0];
        float* p1 = &part1[0][0];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            p0[j * 32 + lane] = 0.f;
            p1[j * 32 + lane] = 0.f;
            if constexpr (HOIST_HL) {
                stash_r0[j * 32 + lane] = 0.f;
                stash_r0[(j + 4) * 32 + lane] = 0.f;
            }
        }
        const uint64_t pol = pair_l2_evict_first_policy();
        if (!preloaded_stage0) pair_issue_half_ef<true>(wsmem[0], pair_tiles, n, 2 * b0, lane, pol);
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            float dh0[4] = {0.f, 0.f, 0.f, 0.f};
            float dl0[4] = {0.f, 0.f, 0.f, 0.f};
            float dh1[4] = {0.f, 0.f, 0.f, 0.f};
            float dl1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) pair_issue_half_ef<true>(wsmem[half ^ 1], pair_tiles, n, 2 * b + half + 1, lane, pol);
                const uint2* xhp = xh + 32 * b + 16 * half;
                if constexpr (HOIST_HL) {
                    uint2 h[4], l[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        h[i] = __ldg(xhp + 4 * i);
                        l[i] = __ldg(xhp + 4 * i + xl_delta);
                    }
                    if (has_next) cp_async_wait<1>();
                    else cp_async_wait<0>();
                    __syncwarp();
                    const uint32_t* cur = wsmem[half];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t* t0 = cur + i * n;
                        const uint32_t* t1 = t0 + W;
                        uint32_t w0[LW::NW], a[4];
#pragma unroll
                        for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                        pair_frag<KIND>(lw, w0, mult, mask0, mask1, a);
                        mma16816(dh0, a, h[i].x, h[i].y);
                        mma16816(dl0, a, l[i].x, l[i].y);
#pragma unroll
                        for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                        pair_frag<KIND>(lw, w0, mult, mask0, mask1, a);
                        mma16816(dh1, a, h[i].x, h[i].y);
                        mma16816(dl1, a, l[i].x, l[i].y);
                    }
                } else {
                    if (has_next) cp_async_wait<1>();
                    else cp_async_wait<0>();
                    __syncwarp();
                    const uint32_t* cur = wsmem[half];
#pragma unroll 1
                    for (int i = 0; i < 4; ++i) {
                        const uint2 hv = __ldg(xhp + 4 * i);
                        const uint2 lv = __ldg(xhp + 4 * i + xl_delta);
                        const uint32_t* t0 = cur + i * n;
                        const uint32_t* t1 = t0 + W;
                        uint32_t w0[LW::NW], a[4];
#pragma unroll
                        for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                        pair_frag<KIND>(lw, w0, mult, mask0, mask1, a);
                        mma16816(dh0, a, hv.x, hv.y);
                        mma16816(dl0, a, lv.x, lv.y);
#pragma unroll
                        for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                        pair_frag<KIND>(lw, w0, mult, mask0, mask1, a);
                        mma16816(dh1, a, hv.x, hv.y);
                        mma16816(dl1, a, lv.x, lv.y);
                    }
                }
                __syncwarp();
            }
            const float s0 = __ldg(x.inv + (size_t) (inv_off0 + (uint32_t) b));
            const float s1 = __ldg(x.inv + (size_t) (inv_off1 + (uint32_t) b));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sc = j & 1 ? s1 : s0;
                if constexpr (HOIST_HL) {
                    stash_r0[j * 32 + lane] = fmaf(dh0[j], sc, stash_r0[j * 32 + lane]);
                    stash_r0[(j + 4) * 32 + lane] = fmaf(dl0[j], sc, stash_r0[(j + 4) * 32 + lane]);
                } else {
                    rh0[j] = fmaf(dh0[j], sc, rh0[j]);
                    rl0[j] = fmaf(dl0[j], sc, rl0[j]);
                }
                p0[j * 32 + lane] = fmaf(dh1[j], sc, p0[j * 32 + lane]);
                p1[j * 32 + lane] = fmaf(dl1[j], sc, p1[j * 32 + lane]);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (HOIST_HL) run0[j] = stash_r0[j * 32 + lane] + stash_r0[(j + 4) * 32 + lane];
            else run0[j] = rh0[j] + rl0[j];
            run1[j] = p0[j * 32 + lane] + p1[j * 32 + lane];
        }
        __syncwarp();
    }
    if (ec0 < nc) {
        part0[ec0][gid] = run0[0]; part0[ec0][gid + 8] = run0[2];
        part1[ec0][gid] = run1[0]; part1[ec0][gid + 8] = run1[2];
    }
    if (ec1 < nc) {
        part0[ec1][gid] = run0[1]; part0[ec1][gid + 8] = run0[3];
        part1[ec1][gid] = run1[1]; part1[ec1][gid + 8] = run1[3];
    }
}

template<bool LOW_RATE, typename MaskFn>
__device__ __forceinline__ void pair_dispatch_band_tile(
    const uint32_t* __restrict__ tiles, int n, MaskFn&& get_masks, int b0, int b1, const ActRef& xm,
    int row0, int nc, int n_in, float (*part0)[16], float (*part1)[16], float* stash_r0,
    uint32_t (*wsmem)[LOW_RATE ? 168 : 256], int lane, bool pre) {
    constexpr int STAGE_W = LOW_RATE ? 168 : 256;
    if (nc <= 4) {
        switch (n) {
            case 24: band_pair_cpasync_narrow_static<24, STAGE_W>(tiles, b0, b1, xm, row0, nc, n_in, part0, part1, wsmem, lane, pre); break;
            case 26: band_pair_cpasync_narrow_static<26, STAGE_W>(tiles, b0, b1, xm, row0, nc, n_in, part0, part1, wsmem, lane, pre); break;
            case 28: band_pair_cpasync_narrow_static<28, STAGE_W>(tiles, b0, b1, xm, row0, nc, n_in, part0, part1, wsmem, lane, pre); break;
            case 30: band_pair_cpasync_narrow_static<30, STAGE_W>(tiles, b0, b1, xm, row0, nc, n_in, part0, part1, wsmem, lane, pre); break;
            case 32: band_pair_cpasync_narrow_static<32, STAGE_W>(tiles, b0, b1, xm, row0, nc, n_in, part0, part1, wsmem, lane, pre); break;
            case 34: band_pair_cpasync_narrow_static<34, STAGE_W>(tiles, b0, b1, xm, row0, nc, n_in, part0, part1, wsmem, lane, pre); break;
            case 36: band_pair_cpasync_narrow_static<36, STAGE_W>(tiles, b0, b1, xm, row0, nc, n_in, part0, part1, wsmem, lane, pre); break;
            case 40: band_pair_cpasync_narrow_static<40, STAGE_W>(tiles, b0, b1, xm, row0, nc, n_in, part0, part1, wsmem, lane, pre); break;
            case 42: band_pair_cpasync_narrow_static<42, STAGE_W>(tiles, b0, b1, xm, row0, nc, n_in, part0, part1, wsmem, lane, pre); break;
            default:
                if constexpr (!LOW_RATE) {
                    switch (n) {
                        case 44: band_pair_cpasync_narrow_static<44, STAGE_W>(tiles, b0, b1, xm, row0, nc, n_in, part0, part1, wsmem, lane, pre); return;
                        case 46: band_pair_cpasync_narrow_static<46, STAGE_W>(tiles, b0, b1, xm, row0, nc, n_in, part0, part1, wsmem, lane, pre); return;
                        case 48: band_pair_cpasync_narrow_static<48, STAGE_W>(tiles, b0, b1, xm, row0, nc, n_in, part0, part1, wsmem, lane, pre); return;
                        case 52: band_pair_cpasync_narrow_static<52, STAGE_W>(tiles, b0, b1, xm, row0, nc, n_in, part0, part1, wsmem, lane, pre); return;
                        case 54: band_pair_cpasync_narrow_static<54, STAGE_W>(tiles, b0, b1, xm, row0, nc, n_in, part0, part1, wsmem, lane, pre); return;
                        case 56: band_pair_cpasync_narrow_static<56, STAGE_W>(tiles, b0, b1, xm, row0, nc, n_in, part0, part1, wsmem, lane, pre); return;
                        case 64: band_pair_cpasync_narrow_static<64, STAGE_W>(tiles, b0, b1, xm, row0, nc, n_in, part0, part1, wsmem, lane, pre); return;
                        default: break;
                    }
                }
                {
                    uint32_t mult, mask0, mask1;
                    get_masks(mult, mask0, mask1);
                    if constexpr (LOW_RATE) {
                        band_pair_cpasync_narrow<1, STAGE_W>(tiles, n, mult, mask0, mask1, b0, b1, xm, row0, nc, n_in,
                                                             part0, part1, wsmem, lane, pre);
                    } else {
                        if (n <= 42)
                            band_pair_cpasync_narrow<1, STAGE_W>(tiles, n, mult, mask0, mask1, b0, b1, xm, row0, nc, n_in,
                                                                 part0, part1, wsmem, lane, pre);
                        else
                            band_pair_cpasync_narrow<2, STAGE_W>(tiles, n, mult, mask0, mask1, b0, b1, xm, row0, nc, n_in,
                                                                 part0, part1, wsmem, lane, pre);
                    }
                }
                break;
        }
    } else {
        switch (n) {
            case 24: band_pair_cpasync_wide_static<24, STAGE_W, LOW_RATE>(tiles, b0, b1, xm, row0, nc, n_in, part0, part1, stash_r0, wsmem, lane, pre); break;
            case 26: band_pair_cpasync_wide_static<26, STAGE_W, LOW_RATE>(tiles, b0, b1, xm, row0, nc, n_in, part0, part1, stash_r0, wsmem, lane, pre); break;
            case 28: band_pair_cpasync_wide_static<28, STAGE_W, LOW_RATE>(tiles, b0, b1, xm, row0, nc, n_in, part0, part1, stash_r0, wsmem, lane, pre); break;
            case 30: band_pair_cpasync_wide_static<30, STAGE_W, LOW_RATE>(tiles, b0, b1, xm, row0, nc, n_in, part0, part1, stash_r0, wsmem, lane, pre); break;
            case 32: band_pair_cpasync_wide_static<32, STAGE_W, LOW_RATE>(tiles, b0, b1, xm, row0, nc, n_in, part0, part1, stash_r0, wsmem, lane, pre); break;
            case 34: band_pair_cpasync_wide_static<34, STAGE_W, LOW_RATE>(tiles, b0, b1, xm, row0, nc, n_in, part0, part1, stash_r0, wsmem, lane, pre); break;
            case 36: band_pair_cpasync_wide_static<36, STAGE_W, LOW_RATE>(tiles, b0, b1, xm, row0, nc, n_in, part0, part1, stash_r0, wsmem, lane, pre); break;
            default: {
                uint32_t mult, mask0, mask1;
                get_masks(mult, mask0, mask1);
                if constexpr (LOW_RATE) {
                    band_pair_cpasync_wide<1, STAGE_W, true>(tiles, n, mult, mask0, mask1, b0, b1, xm, row0, nc, n_in,
                                                             part0, part1, stash_r0, wsmem, lane, pre);
                } else {
                    if (n <= 42)
                        band_pair_cpasync_wide<1, STAGE_W, false>(tiles, n, mult, mask0, mask1, b0, b1, xm, row0, nc, n_in,
                                                                  part0, part1, nullptr, wsmem, lane, pre);
                    else
                        band_pair_cpasync_wide<2, STAGE_W, false>(tiles, n, mult, mask0, mask1, b0, b1, xm, row0, nc, n_in,
                                                                  part0, part1, nullptr, wsmem, lane, pre);
                }
                break;
            }
        }
    }
}

template<int NWARP, bool LOW_RATE>
__device__ __forceinline__ void exl3_pair_bands_v8_stage(const PairV8Args& a,
                                                         float (*part)[NWARP][8][16],
                                                         float* stash_r0,
                                                         uint32_t (*wsmem)[2][LOW_RATE ? 168 : 256]) {
    const int pbands = a.n_out / 32, m = (int) blockIdx.x / pbands, pb = (int) blockIdx.x % pbands, kt_n = a.n_in / 16;
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    float* om = a.out + (size_t) m * a.cap * a.n_out;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = a.n_in / kHad;
    const int b0 = warp * nb / NWARP, b1 = (warp + 1) * nb / NWARP;
    pdl_launch_dependents();
    bool preloaded = false;
    if ((int) blockIdx.y < a.total_groups && b0 < b1) {
        int b_i = 0;
        while (b_i + 1 < a.n_buckets && (int) blockIdx.y >= a.buckets[b_i].end) ++b_i;
        const PairV8Bucket& bk0 = a.buckets[b_i];
        const int g0 = a.grp_idx[bk0.idx_off + ((int) blockIdx.y - bk0.off)];
        if (a.grp_start[g0] < a.grp_start[g0 + 1]) {
            const int n0 = bk0.n;
            const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g0] : (size_t) 0;
            const uint32_t* t0 = (const uint32_t*) (a.grp_ptr[g0] + moff + (size_t) m * bk0.up_off) +
                                 (size_t) pb * (size_t) kt_n * (size_t) n0 + (size_t) (8 * b0) * (size_t) n0;
            pair_issue_half_ef<true>(wsmem[warp][0], t0, n0, 0, lane, pair_l2_evict_first_policy());
            preloaded = true;
        }
    }
    pdl_wait();
    for (int gi = (int) blockIdx.y; gi < a.total_groups; gi += (int) gridDim.y) {
        int bi = 0;
        while (bi + 1 < a.n_buckets && gi >= a.buckets[bi].end) ++bi;
        const PairV8Bucket& bk = a.buckets[bi];
        const int g = a.grp_idx[bk.idx_off + (gi - bk.off)];
        const int n = bk.n;
        const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g] : (size_t) 0;
        const size_t bwords = (size_t) pb * (size_t) kt_n * (size_t) n;
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff + (size_t) m * bk.up_off) + bwords;
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        auto get_masks = [&](uint32_t& mult, uint32_t& mask0, uint32_t& mask1) {
            mult = bk.mult; mask0 = bk.mask0; mask1 = bk.mask1;
        };
        for (int e = e0; e < e1; e += 8) {
            const int nc = min(8, e1 - e);
            const bool pre = preloaded && (gi == (int) blockIdx.y) && (e == e0);
            pair_dispatch_band_tile<LOW_RATE>(tiles, n, get_masks, b0, b1, xm, e, nc, a.n_in,
                                              part[0][warp], part[1][warp],
                                              LOW_RATE ? stash_r0 + warp * 256 : nullptr,
                                              wsmem[warp], lane, pre);
            __syncthreads();
            for (int idx = (int) threadIdx.x; idx < 32 * nc; idx += 32 * NWARP) {
                const int c = idx >> 5, o = idx & 31, s2 = o >> 4, o16 = o & 15;
                float v = part[s2][0][c][o16];
#pragma unroll
                for (int w = 1; w < NWARP; ++w) v += part[s2][w][c][o16];
                om[(size_t) (e + c) * a.n_out + 32 * pb + o] = v;
            }
            if (e + 8 < e1 || gi + (int) gridDim.y < a.total_groups) __syncthreads();
        }
    }
}

// Band-pair multi-rate kernel: LOW_RATE=true handles KIND=1 batches (N <= 42) with compact 168-word SMEM stages
// and hoisted WIDE activation loads; LOW_RATE=false handles mixed/high-rate batches up to N=64. Both stay
// STACK:0 across all 21 PAIR1 rates and all NWARP configurations.
template<int NWARP, bool LOW_RATE>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 4 ? 6 : (NWARP == 5 ? 4 : (NWARP == 6 ? 4 : 3)))
exl3_pair_bands_v8_kernel(PairV8Args a) {
    __shared__ float part[2][NWARP][8][16];
    __shared__ float stash_r0[LOW_RATE ? NWARP * 256 : 1];
    alignas(16) __shared__ uint32_t wsmem[NWARP][2][LOW_RATE ? 168 : 256];
    exl3_pair_bands_v8_stage<NWARP, LOW_RATE>(a, part, stash_r0, wsmem);
}

// Device-planned band-pair multi-rate PAIR1 stage for exl3_expert_grouped_v8_dev.
template<int NWARP>
__device__ __forceinline__ void exl3_pair_bands_v8_dev_stage(const PairV8DevArgs& a, unsigned bx, unsigned by,
                                                             float (*part)[NWARP][8][16],
                                                             uint32_t (*wsmem)[2][256]) {
    const int pbands = a.n_out / 32, m = (int) bx / pbands, pb = (int) bx % pbands, kt_n = a.n_in / 16;
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    float* om = a.out + (size_t) m * a.cap * a.n_out;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = a.n_in / kHad;
    const int b0 = warp * nb / NWARP, b1 = (warp + 1) * nb / NWARP;
    pdl_launch_dependents();
    pdl_wait();
    const int ng = *a.n_groups;
    for (int g = (int) by; g < ng; g += (int) gridDim.y) {
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        if (e0 >= e1) continue;
        const int ex = a.ent_expert_ids[a.ent_dst[e0]];
        if (ex < 0) continue;
        const Exl3ExpertDesc& d = a.descs[ex];
        const int n = a.is_down ? (int) d.d_n : (int) d.gu_n;
        const size_t moff = a.is_down ? (size_t) d.down_off : (size_t) m * (size_t) d.up_off;
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff) + (size_t) pb * (size_t) kt_n * (size_t) n;
        auto get_masks = [&](uint32_t& mult, uint32_t& mask0, uint32_t& mask1) {
            const Exl3ExpertDesc& dm = a.descs[a.ent_expert_ids[a.ent_dst[e0]]];
            mult = a.is_down ? dm.d_mult : dm.gu_mult;
            mask0 = a.is_down ? dm.d_mask0 : dm.gu_mask0;
            mask1 = a.is_down ? dm.d_mask1 : dm.gu_mask1;
        };
        for (int e = e0; e < e1; e += 8) {
            const int nc = min(8, e1 - e);
            pair_dispatch_band_tile<false>(tiles, n, get_masks, b0, b1, xm, e, nc, a.n_in,
                                           part[0][warp], part[1][warp], nullptr, wsmem[warp], lane, false);
            __syncthreads();
            for (int idx = (int) threadIdx.x; idx < 32 * nc; idx += 32 * NWARP) {
                const int c = idx >> 5, o = idx & 31, s2 = o >> 4, o16 = o & 15;
                float v = part[s2][0][c][o16];
#pragma unroll
                for (int w = 1; w < NWARP; ++w) v += part[s2][w][c][o16];
                om[(size_t) (e + c) * a.n_out + 32 * pb + o] = v;
            }
            if (e + 8 < e1 || g + (int) gridDim.y < ng) __syncthreads();
        }
    }
}

template<int NWARP>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 4 ? 6 : (NWARP == 5 ? 4 : (NWARP == 6 ? 4 : 3)))
exl3_pair_bands_v8_dev_kernel(PairV8DevArgs a) {
    __shared__ float part[2][NWARP][8][16];
    alignas(16) __shared__ uint32_t wsmem[NWARP][2][256];
    exl3_pair_bands_v8_dev_stage<NWARP>(a, blockIdx.x, blockIdx.y, part, wsmem);
}

}  // namespace
}  // namespace basalt::kernels
