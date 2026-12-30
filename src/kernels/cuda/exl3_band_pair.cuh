// src/kernels/cuda/exl3_band_pair.cuh - fused band-pair cp.async.cg multi-rate PAIR1 kernel for exl3_kernels.cu.
// Processes contiguous even/odd band pairs (2k, 2k+1) in one block, streams 16-byte chunks into warp-private SMEM
// with a 2-stage cp.async.cg L2::evict_first pipeline, reuses transformed activations 2x across both bands, and stays
// STACK:0 across both NARROW (nc <= 4) and 1-pass WIDE (nc = 5..8) paths for all 25 W16 and 11 W18 PAIR1 rates and all
// NWARP configurations. Single-window kernels (W16 / W18) carry one extraction path; the mixed kernel selects the
// block-uniform bucket window per group.
#pragma once

#include "exl3_pair_rows.cuh"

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

template<int KIND, int W>
__device__ __forceinline__ void load_pair_words(const PairLaneWin<KIND, W>& lw, const uint32_t* tile,
                                                uint32_t (&w)[PairLaneWin<KIND, W>::NW]) {
    if constexpr (W == 18) {
        lw.load(tile, w);
    } else {
#pragma unroll
        for (int j = 0; j < PairLaneWin<KIND, W>::NW; ++j) w[j] = tile[lw.idx[j]];
    }
}

template<int KIND, int W>
__device__ __forceinline__ void pair_frag(const PairLaneWin<KIND, W>& lw,
                                          const uint32_t (&w)[PairLaneWin<KIND, W>::NW], uint32_t mult,
                                          uint32_t mask0, uint32_t mask1, uint32_t (&a)[4]) {
    constexpr uint32_t kMask = PairLaneWin<KIND, W>::kMask;
    if constexpr (KIND == 1) {
        const uint32_t v = __funnelshift_r(w[0], w[1], lw.sh[0]);
        a[0] = pair_bits_rot3((v >> lw.d[0]) & kMask, mult, mask0, mask1);
        a[1] = pair_bits_rot3((v >> lw.d[2]) & kMask, mult, mask0, mask1);
        a[2] = pair_bits_rot3((v >> lw.d[1]) & kMask, mult, mask0, mask1);
        a[3] = pair_bits_rot3(v & kMask, mult, mask0, mask1);
    } else {
        const uint32_t v0 = __funnelshift_r(w[0], w[1], lw.sh[0]);
        uint32_t v1;
        if constexpr (W == 18) {
            if (lw.n64) {
                v1 = w[0];
            } else {
                v1 = __funnelshift_r(w[2], lw.same ? w[1] : w[0], lw.sh[1]);
            }
        } else {
            v1 = __funnelshift_r(w[2], w[3], lw.sh[1]);
        }
        a[0] = pair_bits_rot3((v0 >> lw.d[0]) & kMask, mult, mask0, mask1);
        a[1] = pair_bits_rot3((v1 >> lw.d[1]) & kMask, mult, mask0, mask1);
        a[2] = pair_bits_rot3(v0 & kMask, mult, mask0, mask1);
        a[3] = pair_bits_rot3(v1 & kMask, mult, mask0, mask1);
    }
}

// Compile-time PAIR1 bit-window extractor for specialized KIND=2 high-rate paths (W16 or W18).
template<int N, int W = 16>
struct FastPairLaneWin {
    static constexpr int TW = N >> 1;
    static constexpr int kind = LaneWin<0, N, W>::kind;
    // W18 keeps the certified fast paths: N=64 reads two words (one LDS + a warp shuffle, second window is
    // w[0]); N=48 (Sushi OPT1) keeps both windows in one adjacent word pair {hiB-1, hiB}, two loads and no third
    // word or 64-bit shift, with window A a direct shift on lanes hiA == hiB - 1; other W18 rates read two or three
    // words (hi1 - hi0 in {0, 1}) with pure 32-bit funnels. W16 keeps the original four-word path bit-identically.
    static constexpr bool kOpt = W == 18;
    static constexpr bool kPair64 = kOpt && N == 64;
    static constexpr bool kPair48 = kOpt && N == 48;
    static constexpr int NW = kind == 1 ? 2 : (kPair64 || kPair48) ? 2 : kOpt ? 3 : 4;
    static constexpr uint32_t kMask = (1u << W) - 1u;
    int idx[NW];
    int sh[2];
    bool same;
    __device__ __forceinline__ explicit FastPairLaneWin(int lane) {
        if constexpr (kPair64) {
            idx[0] = lane;
            idx[1] = (lane + 31) & 31;
            sh[0] = 16;
            sh[1] = 0;
            same = true;
        } else if constexpr (kPair48) {
            const int e0 = pair_step_end(N, 8 * lane - 1);
            const int ea = e0 + pair_step_end(N, 3), eb = e0 + pair_step_end(N, 7);
            const int hi0 = (ea - 1) >> 5, hi1 = (eb - 1) >> 5;
            idx[0] = hi1;
            idx[1] = hi1 == 0 ? TW - 1 : hi1 - 1;
            sh[0] = ((hi0 + 1) << 5) - ea;
            sh[1] = ((hi1 + 1) << 5) - eb;
            same = hi1 == hi0;
        } else if constexpr (kOpt && kind == 1) {
            const int e0 = pair_step_end(N, 8 * lane - 1);
            const int e = e0 + pair_step_end(N, 7);
            const int hi = (e - 1) >> 5;
            idx[0] = hi;
            idx[1] = hi == 0 ? TW - 1 : hi - 1;
            sh[0] = ((hi + 1) << 5) - e;
        } else if constexpr (kOpt) {
            const int e0 = pair_step_end(N, 8 * lane - 1);
            const int ea = e0 + pair_step_end(N, 3), eb = e0 + pair_step_end(N, 7);
            const int hi0 = (ea - 1) >> 5, hi1 = (eb - 1) >> 5;
            idx[0] = hi0;
            idx[1] = hi0 == 0 ? TW - 1 : hi0 - 1;
            idx[2] = hi1;
            sh[0] = ((hi0 + 1) << 5) - ea;
            sh[1] = ((hi1 + 1) << 5) - eb;
            same = hi1 == hi0;
        } else {
            const int e0 = pair_step_end(N, 8 * lane - 1);
#pragma unroll
            for (int g = 0; g < (kind == 1 ? 1 : 2); ++g) {
                const int e = e0 + (kind == 1 ? pair_step_end(N, 7) : pair_step_end(N, 4 * g + 3));
                const int hi = (e - 1) >> 5, m1 = hi == 0 ? TW - 1 : hi - 1;
                sh[g] = ((hi + 1) << 5) - e;
                idx[2 * g] = hi;
                idx[2 * g + 1] = m1;
            }
        }
    }
    __device__ __forceinline__ void load(const uint32_t* tile, uint32_t (&w)[NW]) const {
        if constexpr (kPair64) {
            w[0] = tile[idx[0]];
            w[1] = __shfl_sync(0xffffffffu, w[0], idx[1]);
        } else if constexpr (kPair48) {
            w[0] = tile[idx[0]];
            w[1] = tile[idx[1]];
        } else if constexpr (kOpt && kind == 1) {
            w[0] = tile[idx[0]];
            w[1] = tile[idx[1]];
        } else if constexpr (kOpt) {
            w[0] = tile[idx[0]];
            w[1] = tile[idx[1]];
            w[2] = tile[idx[2]];
        } else {
#pragma unroll
            for (int j = 0; j < NW; ++j) w[j] = tile[idx[j]];
        }
    }
    static __device__ __forceinline__ uint32_t ext(uint32_t v, int o) {
        if constexpr (W == 16) {
            if (o == 8) return __byte_perm(v, 0u, 0x4421);
        }
        return (v >> o) & kMask;
    }
    __device__ __forceinline__ void frag(const uint32_t (&w)[NW], uint32_t (&a)[4]) const {
        constexpr PairRow p = pair_row(N);
        constexpr uint32_t m1 = pair_mask1_rot3(p);
        if constexpr (kind == 1) {
            const uint32_t v = __funnelshift_r(w[0], w[1], sh[0]);
            a[0] = pair_bits_rot3(ext(v, pair_step_end(N, 7) - pair_step_end(N, 1)), p.mult, p.mask0, m1);
            a[1] = pair_bits_rot3(ext(v, pair_step_end(N, 7) - pair_step_end(N, 5)), p.mult, p.mask0, m1);
            a[2] = pair_bits_rot3(ext(v, pair_step_end(N, 7) - pair_step_end(N, 3)), p.mult, p.mask0, m1);
            a[3] = pair_bits_rot3(v & kMask, p.mult, p.mask0, m1);
        } else {
            uint32_t v0, v1;
            if constexpr (kPair48) {
                v0 = same ? __funnelshift_r(w[0], w[1], sh[0]) : (w[1] >> sh[0]);
                v1 = __funnelshift_r(w[0], w[1], sh[1]);
            } else {
                v0 = __funnelshift_r(w[0], w[1], sh[0]);
                if constexpr (kPair64) {
                    v1 = w[0];
                } else if constexpr (kOpt) {
                    v1 = __funnelshift_r(w[2], same ? w[1] : w[0], sh[1]);
                } else {
                    v1 = __funnelshift_r(w[2], w[3], sh[1]);
                }
            }
            a[0] = pair_bits_rot3(ext(v0, pair_step_end(N, 3) - pair_step_end(N, 1)), p.mult, p.mask0, m1);
            a[1] = pair_bits_rot3(ext(v1, pair_step_end(N, 7) - pair_step_end(N, 5)), p.mult, p.mask0, m1);
            a[2] = pair_bits_rot3(v0 & kMask, p.mult, p.mask0, m1);
            a[3] = pair_bits_rot3(v1 & kMask, p.mult, p.mask0, m1);
        }
    }
};

// 2-stage cp.async.cg L2::evict_first band-pair inner loop (NARROW: nc <= 4, compile-time rate N).
template<int N, int STAGE_W, int W = 16>
__device__ __forceinline__ void band_pair_cpasync_narrow_static(
    const uint32_t* __restrict__ pair_tiles, int b0, int b1, const ActRef& x,
    int row0, int nc, int n_in, float (*part0)[16], float (*part1)[16],
    uint32_t (*wsmem)[STAGE_W], int lane, bool preloaded_stage0) {
    constexpr int TW = N >> 1;
    using LW = FastPairLaneWin<N, W>;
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
                    const uint32_t* t1 = t0 + TW;
                    uint32_t w0[LW::NW], a[4];
                    lw.load(t0, w0);
                    lw.frag(w0, a);
                    mma16816(dh0, a, h[i].x, h[i].y);
                    lw.load(t1, w0);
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

// 2-stage cp.async.cg L2::evict_first band-pair inner loop (NARROW: nc <= 4, unified multi-rate for all rates of KIND, W16/W18).
template<int KIND, int STAGE_W, int W = 16>
__device__ __forceinline__ void band_pair_cpasync_narrow(
    const uint32_t* __restrict__ pair_tiles, int n, uint32_t mult, uint32_t mask0, uint32_t mask1,
    int b0, int b1, const ActRef& x, int row0, int nc, int n_in,
    float (*part0)[16], float (*part1)[16], uint32_t (*wsmem)[STAGE_W], int lane, bool preloaded_stage0) {
    using LW = PairLaneWin<KIND, W>;
    const LW lw(lane, n);
    const int TW = n >> 1;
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
                    const uint32_t* t1 = t0 + TW;
                    uint32_t w0[LW::NW], a[4];
                    load_pair_words<KIND, W>(lw, t0, w0);
                    pair_frag<KIND, W>(lw, w0, mult, mask0, mask1, a);
                    mma16816(dh0, a, h[i].x, h[i].y);
                    load_pair_words<KIND, W>(lw, t1, w0);
                    pair_frag<KIND, W>(lw, w0, mult, mask0, mask1, a);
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

// 2-stage cp.async.cg band-pair inner loop (WIDE: nc = 5..8, 1-pass for all rates of KIND, W16/W18).
// When HOIST_HL is true (LOW_RATE path), stashes band-0 running sums rh0/rl0 alongside band-1 rh1/rl1 in SMEM
// (bank-conflict-free) so all 8 activation loads h[4], l[4] hoist ahead of cp_async_wait at STACK:0.
// Lane-window selector for WIDE: NSTATIC > 0 uses the compile-time single-rate extractor, NSTATIC == 0 the dynamic one.
template<int NSTATIC, int KIND, int W>
struct WideLane {
    using type = FastPairLaneWin<NSTATIC, W>;
    static constexpr int NW = type::NW;
    static constexpr bool kStatic = true;
    type lw;
    __device__ __forceinline__ WideLane(int lane, int) : lw(lane) {}
    __device__ __forceinline__ void load(const uint32_t* tile, uint32_t (&w)[NW]) const { lw.load(tile, w); }
    __device__ __forceinline__ void frag(const uint32_t (&w)[NW], uint32_t mult, uint32_t mask0, uint32_t mask1,
                                         uint32_t (&a)[4]) const { lw.frag(w, a); }
};
template<int KIND, int W>
struct WideLane<0, KIND, W> {
    using type = PairLaneWin<KIND, W>;
    static constexpr int NW = type::NW;
    static constexpr bool kStatic = false;
    type lw;
    __device__ __forceinline__ WideLane(int lane, int n) : lw(lane, n) {}
    __device__ __forceinline__ void load(const uint32_t* tile, uint32_t (&w)[NW]) const {
        load_pair_words<KIND, W>(lw, tile, w);
    }
    __device__ __forceinline__ void frag(const uint32_t (&w)[NW], uint32_t mult, uint32_t mask0, uint32_t mask1,
                                         uint32_t (&a)[4]) const { pair_frag<KIND, W>(lw, w, mult, mask0, mask1, a); }
};

template<int NSTATIC, int KIND, int STAGE_W, bool HOIST_HL, int W = 16>
__device__ __forceinline__ void band_pair_cpasync_wide_impl(
    const uint32_t* __restrict__ pair_tiles, int n, uint32_t mult, uint32_t mask0, uint32_t mask1,
    int b0, int b1, const ActRef& x, int row0, int nc, int n_in,
    float (*part0)[16], float (*part1)[16], float* stash_r0, uint32_t (*wsmem)[STAGE_W],
    int lane, bool preloaded_stage0) {
    using WL = WideLane<NSTATIC, KIND, W>;
    WL lw(lane, n);
    const int TW = n >> 1;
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
        constexpr bool kOver32 = (NSTATIC == 0 || NSTATIC > 32);
        if (!preloaded_stage0) pair_issue_half_ef<kOver32>(wsmem[0], pair_tiles, n, 2 * b0, lane, pol);
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            float dh0[4] = {0.f, 0.f, 0.f, 0.f};
            float dl0[4] = {0.f, 0.f, 0.f, 0.f};
            float dh1[4] = {0.f, 0.f, 0.f, 0.f};
            float dl1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) pair_issue_half_ef<kOver32>(wsmem[half ^ 1], pair_tiles, n, 2 * b + half + 1, lane, pol);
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
                        const uint32_t* t1 = t0 + TW;
                        uint32_t w0[WL::NW], a[4];
                        lw.load(t0, w0);
                        lw.frag(w0, mult, mask0, mask1, a);
                        mma16816(dh0, a, h[i].x, h[i].y);
                        mma16816(dl0, a, l[i].x, l[i].y);
                        lw.load(t1, w0);
                        lw.frag(w0, mult, mask0, mask1, a);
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
                        const uint32_t* t1 = t0 + TW;
                        uint32_t w0[WL::NW], a[4];
                        lw.load(t0, w0);
                        lw.frag(w0, mult, mask0, mask1, a);
                        mma16816(dh0, a, hv.x, hv.y);
                        mma16816(dl0, a, lv.x, lv.y);
                        lw.load(t1, w0);
                        lw.frag(w0, mult, mask0, mask1, a);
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

template<int KIND, int STAGE_W, bool HOIST_HL, int W = 16>
__device__ __forceinline__ void band_pair_cpasync_wide(
    const uint32_t* __restrict__ pair_tiles, int n, uint32_t mult, uint32_t mask0, uint32_t mask1,
    int b0, int b1, const ActRef& x, int row0, int nc, int n_in,
    float (*part0)[16], float (*part1)[16], float* stash_r0, uint32_t (*wsmem)[STAGE_W],
    int lane, bool preloaded_stage0) {
    band_pair_cpasync_wide_impl<0, KIND, STAGE_W, HOIST_HL, W>(pair_tiles, n, mult, mask0, mask1, b0, b1, x, row0,
                                                              nc, n_in, part0, part1, stash_r0, wsmem, lane,
                                                              preloaded_stage0);
}

// W18 WIDE dispatch: all 11 admitted W18 rates use the compile-time extractor (no dynamic PairLaneWin on the
// prefill nc=5..8 path); only an unexpected rate reaches the dynamic fallback.
template<int STAGE_W, typename MaskFn>
__device__ __forceinline__ void band_pair_w18_wide(
    const uint32_t* __restrict__ pair_tiles, int n, MaskFn&& get_masks,
    int b0, int b1, const ActRef& x, int row0, int nc, int n_in,
    float (*part0)[16], float (*part1)[16], uint32_t (*wsmem)[STAGE_W], int lane, bool preloaded_stage0) {
#define BASALT_W18W_CASE(N) case N: band_pair_cpasync_wide_impl<N, 2, STAGE_W, false, 18>(pair_tiles, N, 0u, 0u, 0u, b0, b1, x, row0, nc, n_in, part0, part1, nullptr, wsmem, lane, preloaded_stage0); break;
    switch (n) {
        BASALT_W18W_CASE(44) BASALT_W18W_CASE(46) BASALT_W18W_CASE(48) BASALT_W18W_CASE(50) BASALT_W18W_CASE(52)
        BASALT_W18W_CASE(54) BASALT_W18W_CASE(56) BASALT_W18W_CASE(58) BASALT_W18W_CASE(60) BASALT_W18W_CASE(62)
        BASALT_W18W_CASE(64)
        default: {
            uint32_t mult, mask0, mask1;
            get_masks(mult, mask0, mask1);
            band_pair_cpasync_wide_impl<0, 2, STAGE_W, false, 18>(pair_tiles, n, mult, mask0, mask1, b0, b1, x,
                                                                  row0, nc, n_in, part0, part1, nullptr, wsmem,
                                                                  lane, preloaded_stage0);
            break;
        }
    }
#undef BASALT_W18W_CASE
}

// Low-rate static NARROW dispatch for W16 KIND=1 rates (n24..n36, n40, n42); n16..n22 and n38 use dynamic KIND=1.
template<int STAGE_W, typename MaskFn>
__device__ __forceinline__ void band_pair_cpasync_narrow_low(
    const uint32_t* __restrict__ pair_tiles, int n, MaskFn&& get_masks,
    int b0, int b1, const ActRef& x, int row0, int nc, int n_in,
    float (*part0)[16], float (*part1)[16], uint32_t (*wsmem)[STAGE_W], int lane, bool preloaded_stage0) {
    switch (n) {
        case 24: band_pair_cpasync_narrow_static<24, STAGE_W, 16>(pair_tiles, b0, b1, x, row0, nc, n_in, part0, part1, wsmem, lane, preloaded_stage0); break;
        case 26: band_pair_cpasync_narrow_static<26, STAGE_W, 16>(pair_tiles, b0, b1, x, row0, nc, n_in, part0, part1, wsmem, lane, preloaded_stage0); break;
        case 28: band_pair_cpasync_narrow_static<28, STAGE_W, 16>(pair_tiles, b0, b1, x, row0, nc, n_in, part0, part1, wsmem, lane, preloaded_stage0); break;
        case 30: band_pair_cpasync_narrow_static<30, STAGE_W, 16>(pair_tiles, b0, b1, x, row0, nc, n_in, part0, part1, wsmem, lane, preloaded_stage0); break;
        case 32: band_pair_cpasync_narrow_static<32, STAGE_W, 16>(pair_tiles, b0, b1, x, row0, nc, n_in, part0, part1, wsmem, lane, preloaded_stage0); break;
        case 34: band_pair_cpasync_narrow_static<34, STAGE_W, 16>(pair_tiles, b0, b1, x, row0, nc, n_in, part0, part1, wsmem, lane, preloaded_stage0); break;
        case 36: band_pair_cpasync_narrow_static<36, STAGE_W, 16>(pair_tiles, b0, b1, x, row0, nc, n_in, part0, part1, wsmem, lane, preloaded_stage0); break;
        case 40: band_pair_cpasync_narrow_static<40, STAGE_W, 16>(pair_tiles, b0, b1, x, row0, nc, n_in, part0, part1, wsmem, lane, preloaded_stage0); break;
        case 42: band_pair_cpasync_narrow_static<42, STAGE_W, 16>(pair_tiles, b0, b1, x, row0, nc, n_in, part0, part1, wsmem, lane, preloaded_stage0); break;
        default: {
            uint32_t mult, mask0, mask1;
            get_masks(mult, mask0, mask1);
            band_pair_cpasync_narrow<1, STAGE_W, 16>(pair_tiles, n, mult, mask0, mask1, b0, b1, x, row0, nc,
                                                     n_in, part0, part1, wsmem, lane, preloaded_stage0);
            break;
        }
    }
}

// Low-rate static WIDE dispatch for W16 KIND=1 rates (n24..n36); remaining low rates use dynamic KIND=1.
template<int STAGE_W, bool HOIST_HL, typename MaskFn>
__device__ __forceinline__ void band_pair_cpasync_wide_low(
    const uint32_t* __restrict__ pair_tiles, int n, MaskFn&& get_masks,
    int b0, int b1, const ActRef& x, int row0, int nc, int n_in,
    float (*part0)[16], float (*part1)[16], float* stash_r0, uint32_t (*wsmem)[STAGE_W],
    int lane, bool preloaded_stage0) {
#define BASALT_W16WL_CASE(N) case N: band_pair_cpasync_wide_impl<N, 1, STAGE_W, HOIST_HL, 16>(pair_tiles, N, 0u, 0u, 0u, b0, b1, x, row0, nc, n_in, part0, part1, stash_r0, wsmem, lane, preloaded_stage0); break;
    switch (n) {
        BASALT_W16WL_CASE(24) BASALT_W16WL_CASE(26) BASALT_W16WL_CASE(28) BASALT_W16WL_CASE(30)
        BASALT_W16WL_CASE(32) BASALT_W16WL_CASE(34) BASALT_W16WL_CASE(36)
        default: {
            uint32_t mult, mask0, mask1;
            get_masks(mult, mask0, mask1);
            band_pair_cpasync_wide<1, STAGE_W, HOIST_HL, 16>(pair_tiles, n, mult, mask0, mask1, b0, b1, x, row0,
                                                             nc, n_in, part0, part1, stash_r0, wsmem, lane,
                                                             preloaded_stage0);
            break;
        }
    }
#undef BASALT_W16WL_CASE
}

// High-rate band-pair dispatch (W16 or W18, block-uniform per group): compile-time static extractors for the
// core KIND=2 rates, generic KIND=2 PairLaneWin for the rest, and NARROW / WIDE loops.
template<int STAGE_W, int W, bool WITH_LOW = true, typename MaskFn>
__device__ __forceinline__ void band_pair_high(
    const uint32_t* __restrict__ pair_tiles, int n, MaskFn&& get_masks,
    int b0, int b1, const ActRef& x, int row0, int nc, int n_in,
    float (*part0)[16], float (*part1)[16], uint32_t (*wsmem)[STAGE_W], int lane, bool preloaded_stage0) {
    if (nc <= 4) {
        if constexpr (W == 18) {
            switch (n) {
                case 44: band_pair_cpasync_narrow_static<44, STAGE_W, 18>(pair_tiles, b0, b1, x, row0, nc, n_in, part0, part1, wsmem, lane, preloaded_stage0); break;
                case 46: band_pair_cpasync_narrow_static<46, STAGE_W, 18>(pair_tiles, b0, b1, x, row0, nc, n_in, part0, part1, wsmem, lane, preloaded_stage0); break;
                case 48: band_pair_cpasync_narrow_static<48, STAGE_W, 18>(pair_tiles, b0, b1, x, row0, nc, n_in, part0, part1, wsmem, lane, preloaded_stage0); break;
                case 50: band_pair_cpasync_narrow_static<50, STAGE_W, 18>(pair_tiles, b0, b1, x, row0, nc, n_in, part0, part1, wsmem, lane, preloaded_stage0); break;
                case 52: band_pair_cpasync_narrow_static<52, STAGE_W, 18>(pair_tiles, b0, b1, x, row0, nc, n_in, part0, part1, wsmem, lane, preloaded_stage0); break;
                case 54: band_pair_cpasync_narrow_static<54, STAGE_W, 18>(pair_tiles, b0, b1, x, row0, nc, n_in, part0, part1, wsmem, lane, preloaded_stage0); break;
                case 56: band_pair_cpasync_narrow_static<56, STAGE_W, 18>(pair_tiles, b0, b1, x, row0, nc, n_in, part0, part1, wsmem, lane, preloaded_stage0); break;
                case 58: band_pair_cpasync_narrow_static<58, STAGE_W, 18>(pair_tiles, b0, b1, x, row0, nc, n_in, part0, part1, wsmem, lane, preloaded_stage0); break;
                case 60: band_pair_cpasync_narrow_static<60, STAGE_W, 18>(pair_tiles, b0, b1, x, row0, nc, n_in, part0, part1, wsmem, lane, preloaded_stage0); break;
                case 62: band_pair_cpasync_narrow_static<62, STAGE_W, 18>(pair_tiles, b0, b1, x, row0, nc, n_in, part0, part1, wsmem, lane, preloaded_stage0); break;
                case 64: band_pair_cpasync_narrow_static<64, STAGE_W, 18>(pair_tiles, b0, b1, x, row0, nc, n_in, part0, part1, wsmem, lane, preloaded_stage0); break;
                default: {
                    uint32_t mult, mask0, mask1;
                    get_masks(mult, mask0, mask1);
                    band_pair_cpasync_narrow<2, STAGE_W, 18>(pair_tiles, n, mult, mask0, mask1, b0, b1, x, row0, nc,
                                                             n_in, part0, part1, wsmem, lane, preloaded_stage0);
                    break;
                }
            }
        } else {
            switch (n) {
                case 44: band_pair_cpasync_narrow_static<44, STAGE_W, 16>(pair_tiles, b0, b1, x, row0, nc, n_in, part0, part1, wsmem, lane, preloaded_stage0); break;
                case 46: band_pair_cpasync_narrow_static<46, STAGE_W, 16>(pair_tiles, b0, b1, x, row0, nc, n_in, part0, part1, wsmem, lane, preloaded_stage0); break;
                case 48: band_pair_cpasync_narrow_static<48, STAGE_W, 16>(pair_tiles, b0, b1, x, row0, nc, n_in, part0, part1, wsmem, lane, preloaded_stage0); break;
                case 52: band_pair_cpasync_narrow_static<52, STAGE_W, 16>(pair_tiles, b0, b1, x, row0, nc, n_in, part0, part1, wsmem, lane, preloaded_stage0); break;
                case 54: band_pair_cpasync_narrow_static<54, STAGE_W, 16>(pair_tiles, b0, b1, x, row0, nc, n_in, part0, part1, wsmem, lane, preloaded_stage0); break;
                case 56: band_pair_cpasync_narrow_static<56, STAGE_W, 16>(pair_tiles, b0, b1, x, row0, nc, n_in, part0, part1, wsmem, lane, preloaded_stage0); break;
                case 64: band_pair_cpasync_narrow_static<64, STAGE_W, 16>(pair_tiles, b0, b1, x, row0, nc, n_in, part0, part1, wsmem, lane, preloaded_stage0); break;
                default:
                    if constexpr (WITH_LOW && W == 16) {
                        if (n <= 42) {
                            band_pair_cpasync_narrow_low<STAGE_W>(pair_tiles, n, get_masks, b0, b1, x,
                                                                  row0, nc, n_in, part0, part1, wsmem, lane,
                                                                  preloaded_stage0);
                            break;
                        }
                    }
                    {
                        uint32_t mult, mask0, mask1;
                        get_masks(mult, mask0, mask1);
                        band_pair_cpasync_narrow<2, STAGE_W, W>(pair_tiles, n, mult, mask0, mask1, b0, b1, x,
                                                                row0, nc, n_in, part0, part1, wsmem, lane,
                                                                preloaded_stage0);
                    }
                    break;
            }
        }
    } else {
        if constexpr (W == 16) {
            if constexpr (WITH_LOW) {
                if (n <= 42) {
                    band_pair_cpasync_wide_low<STAGE_W, false>(pair_tiles, n, get_masks, b0, b1, x, row0,
                                                               nc, n_in, part0, part1, nullptr, wsmem, lane,
                                                               preloaded_stage0);
                    return;
                }
            }
            uint32_t mult, mask0, mask1;
            get_masks(mult, mask0, mask1);
            band_pair_cpasync_wide<2, STAGE_W, false, 16>(pair_tiles, n, mult, mask0, mask1, b0, b1, x, row0, nc,
                                                          n_in, part0, part1, nullptr, wsmem, lane,
                                                          preloaded_stage0);
        } else {
            band_pair_w18_wide<STAGE_W>(pair_tiles, n, get_masks, b0, b1, x, row0, nc,
                                        n_in, part0, part1, wsmem, lane, preloaded_stage0);
        }
    }
}

template<int NWARP, bool LOW_RATE, int WSPEC = 0>
__device__ __forceinline__ void exl3_pair_bands_v8_stage(const PairV8Args& a,
                                                         float (*part)[NWARP][8][16],
                                                         float* stash_r0,
                                                         uint32_t (*wsmem)[2][LOW_RATE ? 168 : 256]) {
    constexpr int STAGE_W = LOW_RATE ? 168 : 256;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = a.n_in / kHad;
    pdl_launch_dependents();
    bool preloaded = false;
    if ((int) blockIdx.y < a.total_groups) {
        const int b0 = warp * nb / NWARP, b1 = (warp + 1) * nb / NWARP;
        if (b0 < b1) {
            int b_i = 0;
            while (b_i + 1 < a.n_buckets && (int) blockIdx.y >= a.buckets[b_i].end) ++b_i;
            const PairV8Bucket& bk0 = a.buckets[b_i];
            const int g0 = a.grp_idx[bk0.idx_off + ((int) blockIdx.y - bk0.off)];
            if (a.grp_start[g0] < a.grp_start[g0 + 1]) {
                const int pbands = a.n_out / 32, m = (int) blockIdx.x / pbands, pb = (int) blockIdx.x % pbands,
                          kt_n = a.n_in / 16;
                const int n0 = bk0.n;
                const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g0] : (size_t) 0;
                const uint32_t* t0 = (const uint32_t*) (a.grp_ptr[g0] + moff + (size_t) m * bk0.up_off) +
                                     (size_t) pb * (size_t) kt_n * (size_t) n0 + (size_t) (8 * b0) * (size_t) n0;
                pair_issue_half_ef<true>(wsmem[warp][0], t0, n0, 0, lane, pair_l2_evict_first_policy());
                preloaded = true;
            }
        }
    }
    pdl_wait();
    for (int gi = (int) blockIdx.y; gi < a.total_groups; gi += (int) gridDim.y) {
        int bi = 0;
        while (bi + 1 < a.n_buckets && gi >= a.buckets[bi].end) ++bi;
        const PairV8Bucket& bk = a.buckets[bi];
        const int g = a.grp_idx[bk.idx_off + (gi - bk.off)];
        const int n = bk.n;
        const int pbands = a.n_out / 32, m = (int) blockIdx.x / pbands, pb = (int) blockIdx.x % pbands,
                  kt_n = a.n_in / 16;
        const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                        a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
        float* om = a.out + (size_t) m * a.cap * a.n_out;
        const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g] : (size_t) 0;
        const size_t bwords = (size_t) pb * (size_t) kt_n * (size_t) n;
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff + (size_t) m * bk.up_off) + bwords;
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        const bool more_groups = gi + (int) gridDim.y < a.total_groups;
        const int b0 = warp * nb / NWARP, b1 = (warp + 1) * nb / NWARP;
        auto get_masks = [&](uint32_t& mult, uint32_t& mask0, uint32_t& mask1) {
            mult = bk.mult; mask0 = bk.mask0; mask1 = bk.mask1;
        };
        for (int e = e0; e < e1; e += 8) {
            const int nc = min(8, e1 - e);
            const bool pre = preloaded && (gi == (int) blockIdx.y) && (e == e0);
            if constexpr (LOW_RATE) {
                if (nc <= 4) {
                    band_pair_cpasync_narrow_low<STAGE_W>(tiles, n, get_masks, b0, b1, xm,
                                                         e, nc, a.n_in, part[0][warp], part[1][warp],
                                                         wsmem[warp], lane, pre);
                } else {
                    band_pair_cpasync_wide_low<STAGE_W, true>(tiles, n, get_masks, b0, b1, xm,
                                                              e, nc, a.n_in, part[0][warp], part[1][warp],
                                                              stash_r0 + warp * 256, wsmem[warp], lane, pre);
                }
            } else if constexpr (WSPEC == 18) {
                band_pair_high<STAGE_W, 18, false>(tiles, n, get_masks, b0, b1, xm, e, nc,
                                                   a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre);
            } else if constexpr (WSPEC == 16) {
                // The W16 specialization receives high-rate buckets only; low-rate buckets keep the LOW_RATE kernel.
                band_pair_high<STAGE_W, 16, false>(tiles, n, get_masks, b0, b1, xm, e, nc,
                                                   a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre);
            } else if (NWARP != 8 && bk.window == cpu::kStqPairW18Window) {
                band_pair_high<STAGE_W, 18, false>(tiles, n, get_masks, b0, b1, xm, e, nc,
                                                   a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre);
            } else {
                band_pair_high<STAGE_W, 16, true>(tiles, n, get_masks, b0, b1, xm, e, nc,
                                                  a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, pre);
            }
            __syncthreads();
            for (int idx = (int) threadIdx.x; idx < 32 * nc; idx += 32 * NWARP) {
                const int c = idx >> 5, o = idx & 31, s2 = o >> 4, o16 = o & 15;
                float v = part[s2][0][c][o16];
#pragma unroll
                for (int w = 1; w < NWARP; ++w) v += part[s2][w][c][o16];
                om[(size_t) (e + c) * a.n_out + 32 * pb + o] = v;
            }
            if (e + 8 < e1 || more_groups) __syncthreads();
        }
    }
}

// Band-pair multi-rate kernel: LOW_RATE=true handles KIND=1 batches (N <= 42) with compact 168-word SMEM stages
// and hoisted WIDE activation loads; LOW_RATE=false handles high-rate batches up to N=64: WSPEC=18 / 16 are
// single-window specializations, WSPEC=0 is the mixed-window kernel selecting the block-uniform bucket window.
// At eight warps the launcher separates W18, so WSPEC=0 only combines low and high W16 rates.
template<int NWARP, bool LOW_RATE, int WSPEC = 0>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 4 ? 6 : (NWARP == 5 ? 4 : 3))
exl3_pair_bands_v8_kernel(PairV8Args a) {
    __shared__ float part[2][NWARP][8][16];
    __shared__ float stash_r0[LOW_RATE ? NWARP * 256 : 1];
    alignas(16) __shared__ uint32_t wsmem[NWARP][2][LOW_RATE ? 168 : 256];
    exl3_pair_bands_v8_stage<NWARP, LOW_RATE, WSPEC>(a, part, stash_r0, wsmem);
}

// Device-planned band-pair multi-rate PAIR1 stage for exl3_expert_grouped_v8_dev (W16 and W18).
template<int NWARP>
__device__ __forceinline__ void exl3_pair_bands_v8_dev_stage(const PairV8DevArgs& a, unsigned bx, unsigned by,
                                                             float (*part)[NWARP][8][16],
                                                             uint32_t (*wsmem)[2][256], uint32_t (*sm_meta)[3]) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = a.n_in / kHad;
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
        const int window = a.is_down ? (int) d.d_window : (int) d.gu_window;
        if (lane == 0) {
            sm_meta[warp][0] = a.is_down ? d.d_mult : d.gu_mult;
            sm_meta[warp][1] = a.is_down ? d.d_mask0 : d.gu_mask0;
            sm_meta[warp][2] = a.is_down ? d.d_mask1 : d.gu_mask1;
        }
        __syncwarp();
        const int pbands = a.n_out / 32, m = (int) bx / pbands, pb = (int) bx % pbands, kt_n = a.n_in / 16;
        const size_t moff = a.is_down ? (size_t) d.down_off : (size_t) m * (size_t) d.up_off;
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff) + (size_t) pb * (size_t) kt_n * (size_t) n;
        const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                        a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
        float* om = a.out + (size_t) m * a.cap * a.n_out;
        const bool more_groups = g + (int) gridDim.y < ng;
        const int b0 = warp * nb / NWARP, b1 = (warp + 1) * nb / NWARP;
        auto get_masks = [&](uint32_t& mult, uint32_t& mask0, uint32_t& mask1) {
            mult = sm_meta[warp][0]; mask0 = sm_meta[warp][1]; mask1 = sm_meta[warp][2];
        };
        for (int e = e0; e < e1; e += 8) {
            const int nc = min(8, e1 - e);
            if (window == cpu::kStqPairW18Window) {
                uint32_t mult, mask0, mask1;
                get_masks(mult, mask0, mask1);
#pragma unroll 1
                for (int sub = 0; sub < nc; sub += 4) {
                    band_pair_cpasync_narrow<2, 256, 18>(tiles, n, mult, mask0, mask1, b0, b1, xm, e + sub,
                                                         min(4, nc - sub), a.n_in, part[0][warp] + sub,
                                                         part[1][warp] + sub, wsmem[warp], lane, false);
                }
            } else {
                band_pair_high<256, 16, true>(tiles, n, get_masks, b0, b1, xm, e, nc,
                                              a.n_in, part[0][warp], part[1][warp], wsmem[warp], lane, false);
            }
            __syncthreads();
            for (int idx = (int) threadIdx.x; idx < 32 * nc; idx += 32 * NWARP) {
                const int c = idx >> 5, o = idx & 31, s2 = o >> 4, o16 = o & 15;
                float v = part[s2][0][c][o16];
#pragma unroll
                for (int w = 1; w < NWARP; ++w) v += part[s2][w][c][o16];
                om[(size_t) (e + c) * a.n_out + 32 * pb + o] = v;
            }
            if (e + 8 < e1 || more_groups) __syncthreads();
        }
    }
}

template<int NWARP>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 4 ? 6 : (NWARP == 5 ? 4 : 3))
exl3_pair_bands_v8_dev_kernel(PairV8DevArgs a) {
    __shared__ float part[2][NWARP][8][16];
    alignas(16) __shared__ uint32_t wsmem[NWARP][2][256];
    __shared__ uint32_t sm_meta[NWARP][3];
    exl3_pair_bands_v8_dev_stage<NWARP>(a, blockIdx.x, blockIdx.y, part, wsmem, sm_meta);
}

}  // namespace
}  // namespace basalt::kernels
