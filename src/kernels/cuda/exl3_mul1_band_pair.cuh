// src/kernels/cuda/exl3_mul1_band_pair.cuh - fused band-pair cp.async.cg mul1 kernel (K2 = 6, 7, 8) for
// exl3_kernels.cu.  Processes 1 or 2 contiguous output bands ([NBANDS * pb .. NBANDS * pb + NBANDS)) per block,
// streams 16-byte chunks into warp-private SMEM with a 2-stage cp.async.cg pipeline (L1 bypass for weights, keeping
// activations hot in L1), reuses activations 2x in registers across band pairs, and retains single-block W_up weights
// in SMEM across multi-chunk (e > e0) passes.
#pragma once

#include "exl3_band_pair.cuh"

#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
namespace {

// Compile-time mul1 bit-window extractor for K2 in {6, 7, 8} using integer ALU ext16 (LOP3/SHR) to keep PRMT free
// for tile_frag<K2, 0>.  Specializes K2 == 8 (W = 32, 4 bits/step) to NW = 2 SMEM loads per tile.
template<int K2>
struct FastMul1LaneWin {
    static constexpr int W = 4 * K2;
    static constexpr int NW = (K2 == 8) ? 2 : 4;
    int idx_k8[K2 == 8 ? 2 : 1];
    uint32_t p_idx;
    uint32_t p_sh;

    __device__ __forceinline__ explicit FastMul1LaneWin(int lane) {
        if constexpr (K2 == 8) {
            idx_k8[0] = lane;
            idx_k8[1] = (lane == 0) ? 31 : (lane - 1);
            p_idx = 0;
            p_sh = 0;
        } else {
            const int e0 = step_end(K2, 8 * lane - 1);
            uint32_t pi = 0, ps = 0;
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const int e = e0 + step_end(K2, 4 * g + 3);
                const int hi = (e - 1) >> 5;
                const int m1 = (hi == 0) ? (W - 1) : (hi - 1);
                const int sh = ((hi + 1) << 5) - e;
                pi |= (uint32_t) hi << (16 * g);
                pi |= (uint32_t) m1 << (16 * g + 8);
                ps |= (uint32_t) sh << (8 * g);
            }
            p_idx = pi;
            p_sh = ps;
        }
    }

    __device__ __forceinline__ int idx(int j) const {
        if constexpr (K2 == 8) return idx_k8[j];
        else return (int) ((p_idx >> (8 * j)) & 0xffu);
    }

    __device__ __forceinline__ int sh(int g) const {
        return (int) ((p_sh >> (8 * g)) & 0xffu);
    }

    static __device__ __forceinline__ uint32_t ext16(uint32_t v, int o) {
        if (o == 0) return v & 0xffffu;
        if (o == 8) return __byte_perm(v, 0u, 0x4421);
        if (o == 16) return v >> 16;
        return (v >> o) & 0xffffu;
    }

    __device__ __forceinline__ void states(const uint32_t (&w)[NW], uint32_t (&st)[8]) const {
        if constexpr (K2 == 8) {
            const uint32_t v0 = __funnelshift_r(w[0], w[1], 16);
            st[0] = ext16(v0, 12);
            st[1] = ext16(v0, 8);
            st[2] = ext16(v0, 4);
            st[3] = v0 & 0xffffu;
            const uint32_t v1 = w[0];
            st[4] = ext16(v1, 12);
            st[5] = ext16(v1, 8);
            st[6] = ext16(v1, 4);
            st[7] = v1 & 0xffffu;
        } else {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const uint32_t v = __funnelshift_r(w[2 * g], w[2 * g + 1], sh(g));
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    st[4 * g + i] = ext16(v, step_end(K2, 4 * g + 3) - step_end(K2, 4 * g + i));
            }
        }
    }
};

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* glob_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned smem_addr = (unsigned) __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
#else
    *(uint4*) smem_ptr = __ldg((const uint4*) glob_ptr);
#endif
}

// W = 4 * K2 words/tile; 4 tiles = 16 * K2 words = 4 * K2 uint4s (24, 28, 32 <= 32 lanes!).
template<int K2, int NBANDS>
__device__ __forceinline__ void issue_mul1_half(
    uint32_t* dst_stage, const uint32_t* tiles0, int band_stride, int hidx, int lane) {
    constexpr int W = 4 * K2;    // words per tile
    constexpr int U4 = 4 * K2;   // uint4s per 4-tile half-block (<= 32)
    constexpr int HW = 16 * K2;  // words per 4-tile half-block
    if (lane < U4) {
        const size_t woff = (size_t) (4 * hidx) * W;
        cp_async_cg_16((uint4*) dst_stage + lane, (const uint4*) (tiles0 + woff) + lane);
        if constexpr (NBANDS == 2) {
            cp_async_cg_16((uint4*) (dst_stage + HW) + lane, (const uint4*) (tiles0 + (size_t) band_stride + woff) + lane);
        }
    }
    cp_async_commit();
}

// 2-stage cp.async.cg mul1 inner loop (NARROW: nc <= 4).
template<int K2, int NBANDS>
__device__ __forceinline__ void mul1_bands_narrow(
    const uint32_t* tiles0, int band_stride, int b0, int b1, const ActRef& x,
    size_t row0, int nc, int n_in, float (*part)[16 * NBANDS],
    uint32_t (*wsmem)[NBANDS * 16 * K2], int lane, bool preloaded_stage0, bool reuse_smem) {
    constexpr int W = 4 * K2;
    constexpr int HW = 16 * K2;
    using LW = FastMul1LaneWin<K2>;
    const LW lw(lane);
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad;
    const int eb = gid & 3, ec0 = (2 * tig) & 3, ec1 = ec0 + 1;
    const size_t xrow = (row0 + min(eb, nc - 1)) * (size_t) n_in;
    const uint2* __restrict__ xh = (const uint2*) ((gid >= 4 ? x.lo : x.hi) + xrow) + tig;
    const float* __restrict__ inv0 = x.inv + (row0 + min(ec0, nc - 1)) * (size_t) nb;
    const float* __restrict__ inv1 = x.inv + (row0 + min(ec1, nc - 1)) * (size_t) nb;

    float rh0[4] = {0.f, 0.f, 0.f, 0.f};
    float rh1[4] = {0.f, 0.f, 0.f, 0.f};

    if (b0 < b1) {
        if (!reuse_smem && !preloaded_stage0) issue_mul1_half<K2, NBANDS>(wsmem[0], tiles0, band_stride, 2 * b0, lane);
        int stage = 0;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            float dh0[4] = {0.f, 0.f, 0.f, 0.f};
            float dh1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (!reuse_smem && has_next)
                    issue_mul1_half<K2, NBANDS>(wsmem[stage ^ 1], tiles0, band_stride, 2 * b + half + 1, lane);
                uint2 h[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) h[i] = __ldg(xh + 32 * b + 16 * half + 4 * i);
                if (!reuse_smem) {
                    if (has_next) cp_async_wait<1>();
                    else cp_async_wait<0>();
                    __syncwarp();
                }
                const uint32_t* cur0 = wsmem[stage];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t* t0 = cur0 + i * W;
                    uint32_t w0[LW::NW], st[8], a[4];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx(j)];
                    lw.states(w0, st);
                    tile_frag<K2, 0>(st, a);
                    turing_mma_f16(dh0, a, h[i].x, h[i].y);
                    if constexpr (NBANDS == 2) {
                        const uint32_t* t1 = cur0 + HW + i * W;
#pragma unroll
                        for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx(j)];
                        lw.states(w0, st);
                        tile_frag<K2, 0>(st, a);
                        turing_mma_f16(dh1, a, h[i].x, h[i].y);
                    }
                }
                if (!reuse_smem) __syncwarp();
                stage ^= 1;
            }
            const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sc = (j & 1) ? s1 : s0;
                rh0[j] = fmaf(dh0[j], sc, rh0[j]);
                if constexpr (NBANDS == 2) rh1[j] = fmaf(dh1[j], sc, rh1[j]);
            }
        }
    }
    float run0[4], run1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        run0[j] = rh0[j] + __shfl_xor_sync(0xffffffffu, rh0[j], 2);
        if constexpr (NBANDS == 2) run1[j] = rh1[j] + __shfl_xor_sync(0xffffffffu, rh1[j], 2);
    }
    if (tig >= 2) return;
    if (ec0 < nc) {
        part[ec0][gid] = run0[0];
        part[ec0][gid + 8] = run0[2];
        if constexpr (NBANDS == 2) {
            part[ec0][16 + gid] = run1[0];
            part[ec0][24 + gid] = run1[2];
        }
    }
    if (ec1 < nc) {
        part[ec1][gid] = run0[1];
        part[ec1][gid + 8] = run0[3];
        if constexpr (NBANDS == 2) {
            part[ec1][16 + gid] = run1[1];
            part[ec1][24 + gid] = run1[3];
        }
    }
}

// 2-stage cp.async.cg mul1 inner loop (WIDE: nc = 5..8).
// For NBANDS == 2, stashes band-1 running sums rh1/rl1 in warp-private part[warp][8][32] (8 * 32 = 256 floats,
// bank-conflict-free) so the kernel stays strictly zero-spill (STACK:0) with zero extra shared memory.
template<int K2, int NBANDS>
__device__ __forceinline__ void mul1_bands_wide(
    const uint32_t* tiles0, int band_stride, int b0, int b1, const ActRef& x,
    size_t row0, int nc, int n_in, float (*part)[16 * NBANDS],
    uint32_t (*wsmem)[NBANDS * 16 * K2], int lane, bool preloaded_stage0, bool reuse_smem) {
    constexpr int W = 4 * K2;
    constexpr int HW = 16 * K2;
    using LW = FastMul1LaneWin<K2>;
    const LW lw(lane);
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad;
    const int eb = gid, ec0 = 2 * tig, ec1 = ec0 + 1;
    const size_t xrow = (row0 + min(eb, nc - 1)) * (size_t) n_in;
    const uint2* __restrict__ xh = (const uint2*) (x.hi + xrow) + tig;
    const uint2* __restrict__ xl = (const uint2*) (x.lo + xrow) + tig;
    const size_t inv_off0 = (row0 + min(ec0, nc - 1)) * (size_t) nb;
    const size_t inv_off1 = (row0 + min(ec1, nc - 1)) * (size_t) nb;

    float run0[4] = {0.f, 0.f, 0.f, 0.f};
    float run1[4] = {0.f, 0.f, 0.f, 0.f};

    if (b0 < b1) {
        float rh0[4] = {0.f, 0.f, 0.f, 0.f};
        float rl0[4] = {0.f, 0.f, 0.f, 0.f};
        float* p = &part[0][0];
        if constexpr (NBANDS == 2) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                p[j * 32 + lane] = 0.f;
                p[(j + 4) * 32 + lane] = 0.f;
            }
        }
        if (!reuse_smem && !preloaded_stage0) issue_mul1_half<K2, NBANDS>(wsmem[0], tiles0, band_stride, 2 * b0, lane);
        int stage = 0;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            float dh0[4] = {0.f, 0.f, 0.f, 0.f};
            float dl0[4] = {0.f, 0.f, 0.f, 0.f};
            float dh1[4] = {0.f, 0.f, 0.f, 0.f};
            float dl1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (!reuse_smem) {
                    if (has_next) {
                        issue_mul1_half<K2, NBANDS>(wsmem[stage ^ 1], tiles0, band_stride, 2 * b + half + 1, lane);
                        cp_async_wait<1>();
                    } else {
                        cp_async_wait<0>();
                    }
                    __syncwarp();
                }
                const uint32_t* cur0 = wsmem[stage];
#pragma unroll 1
                for (int i = 0; i < 4; ++i) {
                    const uint2 hv = __ldg(xh + 32 * b + 16 * half + 4 * i);
                    const uint2 lv = __ldg(xl + 32 * b + 16 * half + 4 * i);
                    const uint32_t* t0 = cur0 + i * W;
                    uint32_t w0[LW::NW], st[8], a[4];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx(j)];
                    lw.states(w0, st);
                    tile_frag<K2, 0>(st, a);
                    turing_mma_f16(dh0, a, hv.x, hv.y);
                    turing_mma_f16(dl0, a, lv.x, lv.y);
                    if constexpr (NBANDS == 2) {
                        const uint32_t* t1 = cur0 + HW + i * W;
#pragma unroll
                        for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx(j)];
                        lw.states(w0, st);
                        tile_frag<K2, 0>(st, a);
                        turing_mma_f16(dh1, a, hv.x, hv.y);
                        turing_mma_f16(dl1, a, lv.x, lv.y);
                    }
                }
                if (!reuse_smem) __syncwarp();
                stage ^= 1;
            }
            const float s0 = __ldg(x.inv + inv_off0 + b), s1 = __ldg(x.inv + inv_off1 + b);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sc = (j & 1) ? s1 : s0;
                rh0[j] = fmaf(dh0[j], sc, rh0[j]);
                rl0[j] = fmaf(dl0[j], sc, rl0[j]);
                if constexpr (NBANDS == 2) {
                    p[j * 32 + lane] = fmaf(dh1[j], sc, p[j * 32 + lane]);
                    p[(j + 4) * 32 + lane] = fmaf(dl1[j], sc, p[(j + 4) * 32 + lane]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            run0[j] = rh0[j] + rl0[j];
            if constexpr (NBANDS == 2) run1[j] = p[j * 32 + lane] + p[(j + 4) * 32 + lane];
        }
        if constexpr (NBANDS == 2) __syncwarp();
    }
    if (ec0 < nc) {
        part[ec0][gid] = run0[0];
        part[ec0][gid + 8] = run0[2];
        if constexpr (NBANDS == 2) {
            part[ec0][16 + gid] = run1[0];
            part[ec0][24 + gid] = run1[2];
        }
    }
    if (ec1 < nc) {
        part[ec1][gid] = run0[1];
        part[ec1][gid + 8] = run0[3];
        if constexpr (NBANDS == 2) {
            part[ec1][16 + gid] = run1[1];
            part[ec1][24 + gid] = run1[3];
        }
    }
}

// Fused band-pair / single-band cp.async.cg mul1 kernel for K2 in {6, 7, 8}.
// Preloads stage 0 of the first active group ahead of pdl_wait(); keeps RowsArgs free of __restrict__ so PDL
// ordering passes with 0 allowlist entries.  Retains SMEM weights across multi-chunk passes when b1 - b0 == 1.
template<int K2, int NWARP, int NBANDS>
__global__ void __launch_bounds__(32 * NWARP, NBANDS == 1 ? 4 : (NWARP <= 6 ? 4 : 3))
exl3_mul1_bands_kernel(RowsArgs a) {
    constexpr int W = 4 * K2, HW = 16 * K2, OUTS = 16 * NBANDS;
    __shared__ float part[NWARP][8][OUTS];
    alignas(16) __shared__ uint32_t wsmem[NWARP][2][NBANDS * HW];
    const int bands = a.n_out / OUTS, m = (int) blockIdx.x / bands, pb = (int) blockIdx.x % bands, kt_n = a.n_in / 16;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = a.n_in / kHad;
    const int b0 = warp * nb / NWARP, b1 = (warp + 1) * nb / NWARP;
    const int band_stride = kt_n * W;
    const int ng = a.grp_idx ? a.bucket_n : *a.n_groups;
    pdl_launch_dependents();
    if ((int) blockIdx.y < ng && b0 < b1) {
        const int g0 = a.grp_idx ? a.grp_idx[blockIdx.y] : (int) blockIdx.y;
        if (a.grp_start[g0] < a.grp_start[g0 + 1]) {
            const size_t moff0 = a.grp_mat_off ? (size_t) a.grp_mat_off[g0] : a.mat_off;
            const uint32_t* t0 = (const uint32_t*) (a.grp_ptr[g0] + moff0 + (size_t) m * a.mat_stride) +
                                 (size_t) (NBANDS * pb) * (size_t) band_stride;
            issue_mul1_half<K2, NBANDS>(wsmem[warp][0], t0, band_stride, 2 * b0, lane);
        }
    }
    pdl_wait();
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    for (int gi = (int) blockIdx.y; gi < ng; gi += (int) gridDim.y) {
        const int g = a.grp_idx ? a.grp_idx[gi] : gi;
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        if (e0 >= e1) continue;
        const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g] : a.mat_off;
        const uint32_t* t0 = (const uint32_t*) (a.grp_ptr[g] + moff + (size_t) m * a.mat_stride) +
                             (size_t) (NBANDS * pb) * (size_t) band_stride;
        const bool more_groups = gi + (int) gridDim.y < ng;
        for (int e = e0; e < e1; e += 8) {
            const int nc = min(8, e1 - e);
            const bool pre = (gi == (int) blockIdx.y) && (e == e0);
            const bool reuse = (b1 - b0 == 1) && (e > e0);
            if (nc <= 4) {
                mul1_bands_narrow<K2, NBANDS>(t0, band_stride, b0, b1, xm, (size_t) e, nc, a.n_in, part[warp], wsmem[warp],
                                              lane, pre, reuse);
            } else {
                mul1_bands_wide<K2, NBANDS>(t0, band_stride, b0, b1, xm, (size_t) e, nc, a.n_in, part[warp], wsmem[warp],
                                            lane, pre, reuse);
            }
            __syncthreads();
            float* om = a.out + (size_t) m * a.cap * a.n_out;
            for (int idx = (int) threadIdx.x; idx < OUTS * nc; idx += 32 * NWARP) {
                const int c = idx / OUTS, o = idx % OUTS;
                float v = part[0][c][o];
#pragma unroll
                for (int w = 1; w < NWARP; ++w) v += part[w][c][o];
                om[(size_t) (e + c) * a.n_out + OUTS * pb + o] = v;
            }
            if (e + 8 < e1 || more_groups) __syncthreads();
        }
    }
}

}  // namespace
}  // namespace basalt::kernels
