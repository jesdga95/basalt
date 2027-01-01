// src/kernels/cuda/fitq_rows_impl.cuh - header-only __device__ m16n8k32 INT8 MMA row stages for FITQ 2.0.
// Decode (T <= 8) and routed experts use 4-warp K-split (1 band = 16 rows/CTA) to fill every SM.
// Prefill (T > 8) uses weight-stationary NT=4 (32 tok/CTA) or NT=8 (64 tok/CTA) so each decoded weight tile
// feeds NT consecutive MMAs. Bias reduction is fused inline from per-block scale * sum_a (zero bias kernels).
#pragma once

#include "fitq_common.cuh"
#include "basalt/kernels/fitq_kernels.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace basalt::kernels::fitq_dev {

constexpr int kRowsWarps = 4;

struct WarpTileSmem {
    alignas(16) uint32_t words[48];
    alignas(16) uint8_t q[2][256];
};

struct KSplitRedSmem {
    float acc[kRowsWarps - 1][32][4];
    float b[kRowsWarps - 1][8];
};

__device__ __forceinline__ void load_a_frag_16x32(const uint8_t* q0, const uint8_t* q1, int lane, uint32_t (&a)[4]) {
    const int gid = lane >> 2, tid = lane & 3;
    a[0] = *reinterpret_cast<const uint32_t*>(q0 + gid * 16 + tid * 4);
    a[1] = *reinterpret_cast<const uint32_t*>(q0 + (gid + 8) * 16 + tid * 4);
    a[2] = *reinterpret_cast<const uint32_t*>(q1 + gid * 16 + tid * 4);
    a[3] = *reinterpret_cast<const uint32_t*>(q1 + (gid + 8) * 16 + tid * 4);
}

template <int CodeIdx>
__device__ __forceinline__ void decode_a_pair(const uint32_t* w_kt0, int lane,
                                              const FitqV4Lane<CodeIdx>* v4, WarpTileSmem* ws, uint32_t (&a)[4]) {
    using T = FitqTraits<CodeIdx>;
    if constexpr (CodeIdx >= 5) {
        v4->decode_pair(w_kt0, lane, a);
    } else {
        decode_tile_s8_warp<CodeIdx>(w_kt0, ws->words, ws->q[0], lane);
        decode_tile_s8_warp<CodeIdx>(w_kt0 + T::W, ws->words, ws->q[1], lane);
        load_a_frag_16x32(ws->q[0], ws->q[1], lane, a);
    }
}

struct Plain8WarpSmem {
    alignas(16) uint4 q[16][8];
};

__device__ __forceinline__ void load_plain8_block128_swizzled(const uint8_t* w_band, int n_in, int kblk,
                                                              Plain8WarpSmem& sm, int lane) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = i * 32 + lane;
        const int row = idx >> 3;
        const int vec = idx & 7;
        uint4 v = __ldg(reinterpret_cast<const uint4*>(w_band + (size_t) row * (size_t) n_in + kblk) + vec);
        v.x ^= 0x80808080u;
        v.y ^= 0x80808080u;
        v.z ^= 0x80808080u;
        v.w ^= 0x80808080u;
        sm.q[row][vec ^ (row & 7)] = v;
    }
    __syncwarp();
}

__device__ __forceinline__ void load_plain8_a_pair_smem(const Plain8WarpSmem& sm, int p, int gid, int tid,
                                                        uint32_t (&a)[4]) {
    const int v0 = p * 2, v1 = p * 2 + 1;
    const int s = gid & 7;
    a[0] = reinterpret_cast<const uint32_t*>(&sm.q[gid][v0 ^ s])[tid];
    a[1] = reinterpret_cast<const uint32_t*>(&sm.q[gid + 8][v0 ^ s])[tid];
    a[2] = reinterpret_cast<const uint32_t*>(&sm.q[gid][v1 ^ s])[tid];
    a[3] = reinterpret_cast<const uint32_t*>(&sm.q[gid + 8][v1 ^ s])[tid];
}

template <bool Atomic = false>
__device__ __forceinline__ void write_band_epilogue(const float* s_row_band, float unit, float c_eff,
                                                    const float (&acc)[4], float b0, float b1, int valid_tok,
                                                    int t0, int gid, int tid, float* y_base, int ld_y, int r_base) {
    const float sc_r0 = __ldg(s_row_band + gid) * unit;
    const float sc_r1 = __ldg(s_row_band + gid + 8) * unit;
    if (tid * 2 + 0 < valid_tok) {
        const float v0 = (c_eff == 0.0f) ? acc[0] : fmaf(-c_eff, b0, acc[0]);
        const float v2 = (c_eff == 0.0f) ? acc[2] : fmaf(-c_eff, b0, acc[2]);
        float* p0 = y_base + (size_t) (t0 + tid * 2 + 0) * (size_t) ld_y + r_base + gid;
        if constexpr (Atomic) {
            atomicAdd(p0, sc_r0 * v0);
            atomicAdd(p0 + 8, sc_r1 * v2);
        } else {
            *p0 = sc_r0 * v0;
            *(p0 + 8) = sc_r1 * v2;
        }
    }
    if (tid * 2 + 1 < valid_tok) {
        const float v1 = (c_eff == 0.0f) ? acc[1] : fmaf(-c_eff, b1, acc[1]);
        const float v3 = (c_eff == 0.0f) ? acc[3] : fmaf(-c_eff, b1, acc[3]);
        float* p1 = y_base + (size_t) (t0 + tid * 2 + 1) * (size_t) ld_y + r_base + gid;
        if constexpr (Atomic) {
            atomicAdd(p1, sc_r0 * v1);
            atomicAdd(p1 + 8, sc_r1 * v3);
        } else {
            *p1 = sc_r0 * v1;
            *(p1 + 8) = sc_r1 * v3;
        }
    }
}

template <int CodeIdx, bool SplitK = false>
__device__ __forceinline__ void fitq_band_ksplit_cta(const uint32_t* w_band, const float* s_row_band, float unit,
                                                     const int8_t* a_base, const float* sc_base,
                                                     const int32_t* sa_base, int n_in, int act_stride_k, int t0,
                                                     int n_tok, float* y_base, int ld_y, int r_base,
                                                     KSplitRedSmem& red, WarpTileSmem* ws, int warp, int lane,
                                                     int ks = 0, int n_ks = 1) {
    using T = FitqTraits<CodeIdx>;
    const int n_blocks = n_in / kHad;
    const int n_sc_blocks = act_stride_k / kHad;
    const int gid = lane >> 2, tid = lane & 3;
    const int valid_tok = min(8, n_tok);
    const bool tok_ok = (gid < valid_tok);
    const bool c0_ok = (tid * 2 + 0 < valid_tok);
    const bool c1_ok = (tid * 2 + 1 < valid_tok);
    const FitqV4Lane<CodeIdx> v4(lane);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float b0 = 0.0f, b1 = 0.0f;
    const int blk0 = SplitK ? (ks * kRowsWarps + warp) : warp;
    const int blk_step = SplitK ? (kRowsWarps * n_ks) : kRowsWarps;
    for (int blk = blk0; blk < n_blocks; blk += blk_step) {
        int32_t isum[4] = {0, 0, 0, 0};
        if constexpr (CodeIdx >= 5 && T::W > 16 && T::W <= 32) {
            const uint32_t* wb = w_band + (size_t) (blk * 8) * (size_t) T::W + lane;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint32_t wr[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    wr[i] = (T::W == 32 || lane < T::W) ? __ldcs(wb + (h * 4 + i) * T::W) : 0u;
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const int p = h * 2 + q;
                    const int kt0 = blk * 8 + p * 2;
                    uint32_t af[4];
                    v4.decode_from_reg(wr[2 * q], wr[2 * q], lane, 0, T::wc, af[0], af[1]);
                    v4.decode_from_reg(wr[2 * q + 1], wr[2 * q + 1], lane, 0, T::wc, af[2], af[3]);
                    uint32_t bx0 = 0u, bx1 = 0u;
                    if (tok_ok) {
                        const int8_t* ar = a_base + (size_t) (t0 + gid) * (size_t) act_stride_k + (size_t) kt0 * 16;
                        bx0 = __ldg(reinterpret_cast<const uint32_t*>(ar + tid * 4));
                        bx1 = __ldg(reinterpret_cast<const uint32_t*>(ar + 16 + tid * 4));
                    }
                    mma_s8_m16n8k32(isum, af, bx0, bx1);
                }
            }
        } else {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int kt0 = blk * 8 + p * 2;
                uint32_t af[4];
                decode_a_pair<CodeIdx>(w_band + (size_t) kt0 * (size_t) T::W, lane, &v4, ws, af);
                uint32_t bx0 = 0u, bx1 = 0u;
                if (tok_ok) {
                    const int8_t* ar = a_base + (size_t) (t0 + gid) * (size_t) act_stride_k + (size_t) kt0 * 16;
                    bx0 = __ldg(reinterpret_cast<const uint32_t*>(ar + tid * 4));
                    bx1 = __ldg(reinterpret_cast<const uint32_t*>(ar + 16 + tid * 4));
                }
                mma_s8_m16n8k32(isum, af, bx0, bx1);
            }
        }
        const float s0 = c0_ok ? __ldg(sc_base + (size_t) (t0 + tid * 2 + 0) * (size_t) n_sc_blocks + blk) : 0.0f;
        const float s1 = c1_ok ? __ldg(sc_base + (size_t) (t0 + tid * 2 + 1) * (size_t) n_sc_blocks + blk) : 0.0f;
        acc[0] = fmaf((float) isum[0], s0, acc[0]);
        acc[1] = fmaf((float) isum[1], s1, acc[1]);
        acc[2] = fmaf((float) isum[2], s0, acc[2]);
        acc[3] = fmaf((float) isum[3], s1, acc[3]);
        if (c0_ok) b0 = fmaf(s0, (float) __ldg(sa_base + (size_t) (t0 + tid * 2 + 0) * (size_t) n_sc_blocks + blk), b0);
        if (c1_ok) b1 = fmaf(s1, (float) __ldg(sa_base + (size_t) (t0 + tid * 2 + 1) * (size_t) n_sc_blocks + blk), b1);
    }
    if (warp > 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) red.acc[warp - 1][lane][i] = acc[i];
        if (gid == 0) {
            red.b[warp - 1][tid * 2 + 0] = b0;
            red.b[warp - 1][tid * 2 + 1] = b1;
        }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int w = 0; w < kRowsWarps - 1; ++w) {
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] += red.acc[w][lane][i];
            b0 += red.b[w][tid * 2 + 0];
            b1 += red.b[w][tid * 2 + 1];
        }
        write_band_epilogue<SplitK>(s_row_band, unit, T::c_eff, acc, b0, b1, valid_tok, t0, gid, tid, y_base, ld_y, r_base);
    }
}

template <int CodeIdx, int NT>
__device__ __forceinline__ void fitq_band_ws_warp(const uint32_t* w_band, const float* s_row_band, float unit,
                                                  const int8_t* a_base, const float* sc_base, const int32_t* sa_base,
                                                  int n_in, int act_stride_k, int t_base, int n_tok_total,
                                                  float* y_base, int ld_y, int r_base, WarpTileSmem* ws, int lane) {
    using T = FitqTraits<CodeIdx>;
    const int n_blocks = n_in / kHad;
    const int n_sc_blocks = act_stride_k / kHad;
    const int gid = lane >> 2, tid = lane & 3;
    const FitqV4Lane<CodeIdx> v4(lane);

    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    }
    for (int blk = 0; blk < n_blocks; ++blk) {
        int32_t isum[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) isum[nt][0] = isum[nt][1] = isum[nt][2] = isum[nt][3] = 0;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int kt0 = blk * 8 + p * 2;
            uint32_t af[4];
            decode_a_pair<CodeIdx>(w_band + (size_t) kt0 * (size_t) T::W, lane, &v4, ws, af);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int vt = max(0, min(8, n_tok_total - nt * 8));
                uint32_t bx0 = 0u, bx1 = 0u;
                if (gid < vt) {
                    const int8_t* ar = a_base + (size_t) (t_base + nt * 8 + gid) * (size_t) act_stride_k + (size_t) kt0 * 16;
                    bx0 = *reinterpret_cast<const uint32_t*>(ar + tid * 4);
                    bx1 = *reinterpret_cast<const uint32_t*>(ar + 16 + tid * 4);
                }
                mma_s8_m16n8k32(isum[nt], af, bx0, bx1);
            }
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int vt = max(0, min(8, n_tok_total - nt * 8));
            const int t0 = t_base + nt * 8;
            const bool c0 = (tid * 2 + 0 < vt);
            const bool c1 = (tid * 2 + 1 < vt);
            const float s0 = c0 ? sc_base[(size_t) (t0 + tid * 2 + 0) * (size_t) n_sc_blocks + blk] : 0.0f;
            const float s1 = c1 ? sc_base[(size_t) (t0 + tid * 2 + 1) * (size_t) n_sc_blocks + blk] : 0.0f;
            const float sa0 = (c0 && T::c_eff != 0.0f)
                                  ? (-T::c_eff * (float) sa_base[(size_t) (t0 + tid * 2 + 0) * (size_t) n_sc_blocks + blk])
                                  : 0.0f;
            const float sa1 = (c1 && T::c_eff != 0.0f)
                                  ? (-T::c_eff * (float) sa_base[(size_t) (t0 + tid * 2 + 1) * (size_t) n_sc_blocks + blk])
                                  : 0.0f;
            acc[nt][0] = fmaf((float) isum[nt][0] + sa0, s0, acc[nt][0]);
            acc[nt][1] = fmaf((float) isum[nt][1] + sa1, s1, acc[nt][1]);
            acc[nt][2] = fmaf((float) isum[nt][2] + sa0, s0, acc[nt][2]);
            acc[nt][3] = fmaf((float) isum[nt][3] + sa1, s1, acc[nt][3]);
        }
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int vt = max(0, min(8, n_tok_total - nt * 8));
        if (vt > 0)
            write_band_epilogue(s_row_band, unit, 0.0f, acc[nt], 0.0f, 0.0f, vt,
                                t_base + nt * 8, gid, tid, y_base, ld_y, r_base);
    }
}

template <bool SplitK = false>
__device__ __forceinline__ void plain8_band_ksplit_cta(const uint8_t* w_band, const float* s_row_band,
                                                       const int8_t* a_base, const float* sc_base, int n_in,
                                                       int act_stride_k, int t0, int n_tok, float* y_base, int ld_y,
                                                       int r_base, KSplitRedSmem& red, Plain8WarpSmem& sm, int warp,
                                                       int lane, int ks = 0, int n_ks = 1) {
    const int n_blocks = n_in / kHad;
    const int n_sc_blocks = act_stride_k / kHad;
    const int gid = lane >> 2, tid = lane & 3;
    const int valid_tok = min(8, n_tok);
    const bool tok_ok = (gid < valid_tok);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int blk0 = SplitK ? (ks * kRowsWarps + warp) : warp;
    const int blk_step = SplitK ? (kRowsWarps * n_ks) : kRowsWarps;
    for (int blk = blk0; blk < n_blocks; blk += blk_step) {
        int32_t isum[4] = {0, 0, 0, 0};
        const int kblk = blk * kHad;
        load_plain8_block128_swizzled(w_band, n_in, kblk, sm, lane);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int k0 = kblk + p * 32;
            uint32_t af[4];
            load_plain8_a_pair_smem(sm, p, gid, tid, af);
            uint32_t bx0 = 0u, bx1 = 0u;
            if (tok_ok) {
                const int8_t* ar = a_base + (size_t) (t0 + gid) * (size_t) act_stride_k + k0;
                bx0 = *reinterpret_cast<const uint32_t*>(ar + tid * 4);
                bx1 = *reinterpret_cast<const uint32_t*>(ar + 16 + tid * 4);
            }
            mma_s8_m16n8k32(isum, af, bx0, bx1);
        }
        __syncwarp();
        const float s0 = (tid * 2 + 0 < valid_tok) ? sc_base[(size_t) (t0 + tid * 2 + 0) * (size_t) n_sc_blocks + blk] : 0.0f;
        const float s1 = (tid * 2 + 1 < valid_tok) ? sc_base[(size_t) (t0 + tid * 2 + 1) * (size_t) n_sc_blocks + blk] : 0.0f;
        acc[0] = fmaf((float) isum[0], s0, acc[0]);
        acc[1] = fmaf((float) isum[1], s1, acc[1]);
        acc[2] = fmaf((float) isum[2], s0, acc[2]);
        acc[3] = fmaf((float) isum[3], s1, acc[3]);
    }
    if (warp > 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) red.acc[warp - 1][lane][i] = acc[i];
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int w = 0; w < kRowsWarps - 1; ++w)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] += red.acc[w][lane][i];
        write_band_epilogue<SplitK>(s_row_band, 1.0f, 0.0f, acc, 0.0f, 0.0f, valid_tok, t0, gid, tid, y_base, ld_y, r_base);
    }
}

template <int NT>
__device__ __forceinline__ void plain8_band_ws_warp(const uint8_t* w_band, const float* s_row_band,
                                                    const int8_t* a_base, const float* sc_base, int n_in,
                                                    int act_stride_k, int t_base, int n_tok_total, float* y_base,
                                                    int ld_y, int r_base, Plain8WarpSmem& sm, int lane) {
    const int n_blocks = n_in / kHad;
    const int n_sc_blocks = act_stride_k / kHad;
    const int gid = lane >> 2, tid = lane & 3;
    float acc[NT][4];
    int vtok[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
        vtok[nt] = max(0, min(8, n_tok_total - nt * 8));
    }
    for (int blk = 0; blk < n_blocks; ++blk) {
        int32_t isum[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) isum[nt][0] = isum[nt][1] = isum[nt][2] = isum[nt][3] = 0;
        const int kblk = blk * kHad;
        load_plain8_block128_swizzled(w_band, n_in, kblk, sm, lane);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int k0 = kblk + p * 32;
            uint32_t af[4];
            load_plain8_a_pair_smem(sm, p, gid, tid, af);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                uint32_t bx0 = 0u, bx1 = 0u;
                if (gid < vtok[nt]) {
                    const int8_t* ar = a_base + (size_t) (t_base + nt * 8 + gid) * (size_t) act_stride_k + k0;
                    bx0 = *reinterpret_cast<const uint32_t*>(ar + tid * 4);
                    bx1 = *reinterpret_cast<const uint32_t*>(ar + 16 + tid * 4);
                }
                mma_s8_m16n8k32(isum[nt], af, bx0, bx1);
            }
        }
        __syncwarp();
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int t0 = t_base + nt * 8;
            const float s0 = (tid * 2 + 0 < vtok[nt]) ? sc_base[(size_t) (t0 + tid * 2 + 0) * (size_t) n_sc_blocks + blk] : 0.0f;
            const float s1 = (tid * 2 + 1 < vtok[nt]) ? sc_base[(size_t) (t0 + tid * 2 + 1) * (size_t) n_sc_blocks + blk] : 0.0f;
            acc[nt][0] = fmaf((float) isum[nt][0], s0, acc[nt][0]);
            acc[nt][1] = fmaf((float) isum[nt][1], s1, acc[nt][1]);
            acc[nt][2] = fmaf((float) isum[nt][2], s0, acc[nt][2]);
            acc[nt][3] = fmaf((float) isum[nt][3], s1, acc[nt][3]);
        }
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        if (vtok[nt] > 0)
            write_band_epilogue(s_row_band, 1.0f, 0.0f, acc[nt], 0.0f, 0.0f, vtok[nt],
                                t_base + nt * 8, gid, tid, y_base, ld_y, r_base);
    }
}

template <int CodeIdx>
__device__ __forceinline__ void fitq_expert_rows_stage(unsigned bx, unsigned by, unsigned tx, KSplitRedSmem& red,
                                                       WarpTileSmem* smem, FitqExpertRowsArgs a) {
    pdl_wait();
    using T = FitqTraits<CodeIdx>;
    const int warp = (int) (tx >> 5), lane = (int) (tx & 31);
    const int g_slot = (int) by;
    if (g_slot >= a.n_groups_launch) return;
    const int g = a.grp_idx ? a.grp_idx[g_slot] : g_slot;
    if (g >= *a.n_groups) return;
    const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
    if (e0 >= e1) return;
    const int band_global = (int) bx;
    const int bands_per_mat = a.n_out / 16;
    if (band_global >= a.n_mats * bands_per_mat) return;
    const int m = (band_global >= bands_per_mat) ? 1 : 0;
    const int band = m ? (band_global - bands_per_mat) : band_global;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(a.grp_ptr[g]);
    const size_t vec_off = a.grp_vec_off ? (size_t) a.grp_vec_off[g] : a.vec_off;
    const size_t mat_base = (a.grp_mat_off ? (size_t) a.grp_mat_off[g] : a.mat_off) + (size_t) m * a.up_off;
    const FitqExpertTailDev tl = fitq_expert_tail_dev(blob + vec_off, a.n_embd, a.n_ff);
    const float* s_row = (a.n_mats == 2) ? (m == 0 ? tl.gu_s_row : tl.gu_s_row + a.n_ff) : tl.dn_s_row;
    const float unit = (a.n_mats == 2) ? tl.unit_gu : tl.unit_d;
    const uint32_t* w_band = reinterpret_cast<const uint32_t*>(blob + mat_base) +
                             (size_t) band * (size_t) (a.n_in / 16) * (size_t) T::W;
    float* y_base = a.out + (size_t) m * (size_t) a.cap_entries * (size_t) a.n_out;
    for (int t0 = e0; t0 < e1; t0 += 8) {
        fitq_band_ksplit_cta<CodeIdx>(w_band, s_row + band * 16, unit, a.act.a, a.act.scale, a.act.sum_a,
                                      a.n_in, a.n_in, t0, e1 - t0, y_base, a.n_out, band * 16, red,
                                      smem ? &smem[warp] : nullptr, warp, lane);
        if (t0 + 8 < e1) __syncthreads();
    }
}

template <int CodeIdx, bool SplitK = false>
__device__ __forceinline__ void fitq_dense_decode_stage(unsigned bx, unsigned by, unsigned bz, unsigned gz,
                                                        unsigned tx, KSplitRedSmem& red, WarpTileSmem* smem,
                                                        FitqDenseRowsArgs a) {
    pdl_wait();
    using T = FitqTraits<CodeIdx>;
    const int warp = (int) (tx >> 5), lane = (int) (tx & 31);
    const int t0 = (int) by * 8;
    if (t0 >= a.T) return;
    const int bands_per_group = a.n_out / 16;
    const int band_global = (int) bx;
    if (band_global >= a.n_groups * bands_per_group) return;
    const int grp = band_global / bands_per_group, band_in_g = band_global % bands_per_group;
    const uint32_t* w_band = reinterpret_cast<const uint32_t*>(a.w) +
                             (size_t) band_global * (size_t) (a.n_in / 16) * (size_t) T::W;
    fitq_band_ksplit_cta<CodeIdx, SplitK>(w_band, a.s_row + band_global * 16, a.unit,
                                          a.act.a + (size_t) grp * (size_t) a.n_in,
                                          a.act.scale + (size_t) (grp * a.n_in / kHad),
                                          a.act.sum_a + (size_t) (grp * a.n_in / kHad),
                                          a.n_in, a.act_stride_k, t0, a.T - t0, a.y, a.n_groups * a.n_out,
                                          grp * a.n_out + band_in_g * 16, red, smem ? &smem[warp] : nullptr, warp, lane,
                                          SplitK ? (int) bz : 0, SplitK ? (int) gz : 1);
}

template <int CodeIdx, int NT>
__device__ __forceinline__ void fitq_dense_ws_stage(unsigned bx, unsigned by, unsigned tx, WarpTileSmem* smem,
                                                    FitqDenseRowsArgs a) {
    pdl_wait();
    using T = FitqTraits<CodeIdx>;
    const int warp = (int) (tx >> 5), lane = (int) (tx & 31);
    const int t_base = (int) by * (8 * NT);
    if (t_base >= a.T) return;
    const int bands_per_group = a.n_out / 16;
    const int band_global = (int) bx * kRowsWarps + warp;
    if (band_global >= a.n_groups * bands_per_group) return;
    const int grp = band_global / bands_per_group, band_in_g = band_global % bands_per_group;
    const uint32_t* w_band = reinterpret_cast<const uint32_t*>(a.w) +
                             (size_t) band_global * (size_t) (a.n_in / 16) * (size_t) T::W;
    fitq_band_ws_warp<CodeIdx, NT>(w_band, a.s_row + band_global * 16, a.unit,
                                   a.act.a + (size_t) grp * (size_t) a.n_in,
                                   a.act.scale + (size_t) (grp * a.n_in / kHad),
                                   a.act.sum_a + (size_t) (grp * a.n_in / kHad),
                                   a.n_in, a.act_stride_k, t_base, a.T - t_base, a.y, a.n_groups * a.n_out,
                                   grp * a.n_out + band_in_g * 16, smem ? &smem[warp] : nullptr, lane);
}

template <bool SplitK = false>
__device__ __forceinline__ void plain8_dense_decode_stage(unsigned bx, unsigned by, unsigned bz, unsigned gz,
                                                          unsigned tx, KSplitRedSmem& red, Plain8WarpSmem& sm,
                                                          FitqDenseRowsArgs a) {
    pdl_wait();
    const int warp = (int) (tx >> 5), lane = (int) (tx & 31);
    const int t0 = (int) by * 8;
    if (t0 >= a.T) return;
    const int bands_per_group = a.n_out / 16, band_global = (int) bx;
    if (band_global >= a.n_groups * bands_per_group) return;
    const int grp = band_global / bands_per_group, band_in_g = band_global % bands_per_group;
    plain8_band_ksplit_cta<SplitK>(a.w + (size_t) band_global * 16u * (size_t) a.n_in, a.s_row + band_global * 16,
                                   a.act.a + (size_t) grp * (size_t) a.n_in,
                                   a.act.scale + (size_t) (grp * a.n_in / kHad),
                                   a.n_in, a.act_stride_k, t0, a.T - t0, a.y, a.n_groups * a.n_out,
                                   grp * a.n_out + band_in_g * 16, red, sm, warp, lane,
                                   SplitK ? (int) bz : 0, SplitK ? (int) gz : 1);
}

template <int NT>
__device__ __forceinline__ void plain8_dense_ws_stage(unsigned bx, unsigned by, unsigned tx, Plain8WarpSmem& sm,
                                                      FitqDenseRowsArgs a) {
    pdl_wait();
    const int warp = (int) (tx >> 5), lane = (int) (tx & 31);
    const int t_base = (int) by * (8 * NT);
    if (t_base >= a.T) return;
    const int bands_per_group = a.n_out / 16, band_global = (int) bx * kRowsWarps + warp;
    if (band_global >= a.n_groups * bands_per_group) return;
    const int grp = band_global / bands_per_group, band_in_g = band_global % bands_per_group;
    plain8_band_ws_warp<NT>(a.w + (size_t) band_global * 16u * (size_t) a.n_in, a.s_row + band_global * 16,
                            a.act.a + (size_t) grp * (size_t) a.n_in,
                            a.act.scale + (size_t) (grp * a.n_in / kHad),
                            a.n_in, a.act_stride_k, t_base, a.T - t_base, a.y, a.n_groups * a.n_out,
                            grp * a.n_out + band_in_g * 16, sm, lane);
}

template <int CodeIdx, bool SplitK = false>
__device__ __forceinline__ void fitq_dense_pair_decode_stage(unsigned bx, unsigned by, unsigned bz, unsigned gz,
                                                             unsigned tx, KSplitRedSmem& red, WarpTileSmem* smem,
                                                             FitqDensePairArgs a) {
    pdl_wait();
    using T = FitqTraits<CodeIdx>;
    const int warp = (int) (tx >> 5), lane = (int) (tx & 31);
    const int t0 = (int) by * 8;
    if (t0 >= a.T) return;
    const int bands = a.n_out / 16;
    if ((int) bx >= 2 * bands) return;
    const bool second = ((int) bx >= bands);
    const int band = second ? (int) bx - bands : (int) bx;
    const uint32_t* w_band = reinterpret_cast<const uint32_t*>(second ? a.w1 : a.w0) +
                             (size_t) band * (size_t) (a.n_in / 16) * (size_t) T::W;
    fitq_band_ksplit_cta<CodeIdx, SplitK>(w_band, (second ? a.s_row1 : a.s_row0) + band * 16,
                                          second ? a.unit1 : a.unit0, a.act.a, a.act.scale, a.act.sum_a,
                                          a.n_in, a.n_in, t0, a.T - t0, second ? a.y1 : a.y0, a.n_out,
                                          band * 16, red, smem ? &smem[warp] : nullptr, warp, lane,
                                          SplitK ? (int) bz : 0, SplitK ? (int) gz : 1);
}

template <bool SplitK = false>
__device__ __forceinline__ void plain8_dense_pair_decode_stage(unsigned bx, unsigned by, unsigned bz, unsigned gz,
                                                               unsigned tx, KSplitRedSmem& red, Plain8WarpSmem& sm,
                                                               FitqDensePairArgs a) {
    pdl_wait();
    const int warp = (int) (tx >> 5), lane = (int) (tx & 31);
    const int t0 = (int) by * 8;
    if (t0 >= a.T) return;
    const int bands = a.n_out / 16;
    if ((int) bx >= 2 * bands) return;
    const bool second = ((int) bx >= bands);
    const int band = second ? (int) bx - bands : (int) bx;
    plain8_band_ksplit_cta<SplitK>((second ? a.w1 : a.w0) + (size_t) band * 16u * (size_t) a.n_in,
                                   (second ? a.s_row1 : a.s_row0) + band * 16, a.act.a, a.act.scale,
                                   a.n_in, a.n_in, t0, a.T - t0, second ? a.y1 : a.y0, a.n_out,
                                   band * 16, red, sm, warp, lane,
                                   SplitK ? (int) bz : 0, SplitK ? (int) gz : 1);
}

}  // namespace basalt::kernels::fitq_dev
