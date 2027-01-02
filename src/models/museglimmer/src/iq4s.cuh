// Lossless 4-bit SOA layout + exact integer sub-scale dp4a verify GEMV & F16 dequant
// for IQ3_S, IQ3_XXS, IQ4_XS, Q3_K, IQ2_S, IQ2_XS, IQ2_XXS, Q2_K.
#pragma once

#include "quant/basalt-quant-common.h"
#include "qdot.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>

namespace gl {

#ifndef GL_IQ4S_DEFINED
#define GL_IQ4S_DEFINED
struct IQ4S {
    uint4* q = nullptr;      // 16B nibbles per 32-value group (low nibble: 0..15, high nibble: 16..31)
    int8_t* sc = nullptr;    // 1B exact integer sub-scale per 32-value group (IQ3_S/IQ3_XXS/IQ4_XS/IQ2_XXS)
    uint16_t* sc2 = nullptr; // 2B packed (int8_t lo, int8_t hi) sub-scales per 32-value group (Q3_K/IQ2_S/IQ2_XS/Q2_K)
    uint16_t* m2 = nullptr;  // 2B packed (uint8_t m_lo, uint8_t m_hi) min scales per 32-value group (Q2_K)
    uint32_t* bd = nullptr;  // 4B FP32 block scale per 256-value super-block (or packed half2 dm for Q2_K)
    uint32_t orig_type = 0;  // T_IQ3_S, T_IQ3_XXS, T_IQ4_XS, T_Q3_K, T_IQ2_S, T_IQ2_XS, T_IQ2_XXS, T_Q2_K
};
#endif

namespace iq4s_impl {

__device__ __constant__ int8_t kvalues_iq3xxs[16] = {
    -62, -52, -44, -36, -28, -20, -12, -4,
      4,  12,  20,  28,  36,  44,  52, 62
};

__device__ __constant__ int8_t kvalues_q3k[16] = {
    -4, -3, -2, -1, 0, 1, 2, 3,
     0,  0,  0,  0, 0, 0, 0, 0
};

__device__ __constant__ int8_t kvalues_iq2[16] = {
    -43, -25, -8, 8, 25, 43, 0, 0,
      0,   0,  0, 0,  0,  0, 0, 0
};

__device__ __forceinline__ uint8_t iq3s_to_nib(int8_t v) {
    return (uint8_t) (((int) v + 15) >> 1);
}

__device__ __forceinline__ uint8_t iq3xxs_to_nib(int8_t v) {
    const int av = v < 0 ? -v : v;
    const int idx = min((av - 4) >> 3, 7);
    return (uint8_t) (v < 0 ? (7 - idx) : (8 + idx));
}

__device__ __forceinline__ uint8_t iq2_to_nib(int8_t v) {
    const int av = v < 0 ? -v : v;
    const int idx = (av > 30) ? 2 : ((av > 15) ? 1 : 0);
    return (uint8_t) (v < 0 ? (2 - idx) : (3 + idx));
}

__device__ __forceinline__ uint32_t sign_nib(uint32_t aux, int w) {
    const uint32_t v = (aux >> (7 * (w >> 1))) & 127u;
    const uint32_t s = v ^ ((__popc(v) & 1u) << 7);
    return (s >> (4 * (w & 1))) & 15u;
}

__device__ __forceinline__ uint32_t apply_sign_bytes(uint32_t g, uint32_t nib) {
    const uint32_t b = (nib * 0x204081u) & 0x01010101u;
    const uint32_t m = (b << 8) - b;
    return (g ^ m) + b;
}

template <GgmlType TYPE>
__global__ void k_convert_to_iq4s(const char* __restrict__ src, size_t row_stride, int nrows, int ncols,
                                  uint4* __restrict__ dst_q, int8_t* __restrict__ dst_sc,
                                  uint16_t* __restrict__ dst_sc2, uint16_t* __restrict__ dst_m2,
                                  uint32_t* __restrict__ dst_bd) {
    const int nb = ncols >> 5;
    const size_t total = (size_t) nrows * (size_t) nb;
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int row = (int) (idx / (size_t) nb);
    const int g = (int) (idx % (size_t) nb);
    const int kbx = g >> 3;
    const int ib = g & 7;
    const char* wr = src + (size_t) row * row_stride;

    uint8_t out_b[16];
    if constexpr (TYPE == T_IQ3_S) {
        const block_iq3_s* b = (const block_iq3_s*) wr + kbx;
        if (ib == 0) {
            const float bd = 2.0f * __half2float(b->d);
            dst_bd[idx >> 3] = *reinterpret_cast<const uint32_t*>(&bd);
        }
        dst_sc[idx] = (int8_t) (1 + 2 * ((b->scales[ib >> 1] >> (4 * (ib & 1))) & 0x0F));
        const uint32_t qh = b->qh[ib];
        const uint32_t sg = (uint32_t) b->signs[4 * ib + 0] | ((uint32_t) b->signs[4 * ib + 1] << 8) |
                            ((uint32_t) b->signs[4 * ib + 2] << 16) | ((uint32_t) b->signs[4 * ib + 3] << 24);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint32_t g_lo = apply_sign_bytes(iq3s_grid[b->qs[8 * ib + t] | (((qh >> t) & 1u) << 8)],
                                                   (sg >> (4 * t)) & 15u);
            const uint32_t g_hi = apply_sign_bytes(iq3s_grid[b->qs[8 * ib + 4 + t] | (((qh >> (4 + t)) & 1u) << 8)],
                                                   (sg >> (16 + 4 * t)) & 15u);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint8_t n0 = iq3s_to_nib((int8_t) ((g_lo >> (8 * k)) & 0xFF));
                const uint8_t n1 = iq3s_to_nib((int8_t) ((g_hi >> (8 * k)) & 0xFF));
                out_b[4 * t + k] = (uint8_t) (n0 | (n1 << 4));
            }
        }
    } else if constexpr (TYPE == T_IQ3_XXS) {
        const block_iq3_xxs* b = (const block_iq3_xxs*) wr + kbx;
        if (ib == 0) {
            const float bd = 0.25f * __half2float(b->d);
            dst_bd[idx >> 3] = *reinterpret_cast<const uint32_t*>(&bd);
        }
        const uint16_t* a16 = (const uint16_t*) (b->qs + 64 + 4 * ib);
        const uint32_t aux = (uint32_t) a16[0] | ((uint32_t) a16[1] << 16);
        dst_sc[idx] = (int8_t) (1 + 2 * (aux >> 28));
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint32_t g_lo = apply_sign_bytes(iq3xxs_grid[b->qs[8 * ib + t]], sign_nib(aux, t));
            const uint32_t g_hi = apply_sign_bytes(iq3xxs_grid[b->qs[8 * ib + 4 + t]], sign_nib(aux, 4 + t));
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint8_t n0 = iq3xxs_to_nib((int8_t) ((g_lo >> (8 * k)) & 0xFF));
                const uint8_t n1 = iq3xxs_to_nib((int8_t) ((g_hi >> (8 * k)) & 0xFF));
                out_b[4 * t + k] = (uint8_t) (n0 | (n1 << 4));
            }
        }
    } else if constexpr (TYPE == T_IQ4_XS) {
        const block_iq4_xs* b = (const block_iq4_xs*) wr + kbx;
        if (ib == 0) {
            const float bd = __half2float(b->d);
            dst_bd[idx >> 3] = *reinterpret_cast<const uint32_t*>(&bd);
        }
        const int ls = ((b->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((b->scales_h >> (2 * ib)) & 3) << 4);
        dst_sc[idx] = (int8_t) (ls - 32);
        const uint8_t* qs = b->qs + 16 * ib;
#pragma unroll
        for (int i = 0; i < 16; ++i) out_b[i] = qs[i];
    } else if constexpr (TYPE == T_Q3_K) {
        const block_q3_K* b = (const block_q3_K*) wr + kbx;
        if (ib == 0) {
            const float bd = __half2float(b->d);
            dst_bd[idx >> 3] = *reinterpret_cast<const uint32_t*>(&bd);
        }
        auto q3_sc = [&](int is) -> int {
            const int isc_low = is & 7;
            const int sc_low = (b->scales[isc_low] >> (4 * (is >> 3))) & 0xF;
            const int isc_high = is & 3;
            const int sc_high = ((b->scales[8 + isc_high] >> (2 * (is >> 2))) & 3) << 4;
            return (sc_low | sc_high) - 32;
        };
        const uint8_t s0 = (uint8_t) (int8_t) q3_sc(2 * ib + 0);
        const uint8_t s1 = (uint8_t) (int8_t) q3_sc(2 * ib + 1);
        dst_sc2[idx] = (uint16_t) s0 | ((uint16_t) s1 << 8);
        const int n = ib >> 2, jj = ib & 3;
        const uint8_t* qs = b->qs + 32 * n;
        const uint8_t* hm = b->hmask;
        const uint8_t mask = (uint8_t) (1u << ib);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int v0 = ((qs[i] >> (2 * jj)) & 3) - ((hm[i] & mask) ? 0 : 4);
            const int v1 = ((qs[16 + i] >> (2 * jj)) & 3) - ((hm[16 + i] & mask) ? 0 : 4);
            out_b[i] = (uint8_t) ((v0 + 4) | ((v1 + 4) << 4));
        }
    } else if constexpr (TYPE == T_IQ2_S) {
        const block_iq2_s* b = (const block_iq2_s*) wr + kbx;
        if (ib == 0) {
            const float bd = 0.125f * __half2float(b->d);
            dst_bd[idx >> 3] = *reinterpret_cast<const uint32_t*>(&bd);
        }
        const uint8_t s0 = (uint8_t) (1 + 2 * (b->scales[ib] & 0xF));
        const uint8_t s1 = (uint8_t) (1 + 2 * (b->scales[ib] >> 4));
        dst_sc2[idx] = (uint16_t) s0 | ((uint16_t) s1 << 8);
        const uint32_t qh = b->qh[ib];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int l_lo = t >> 1, l_hi = 2 + (t >> 1), w = t & 1;
            const int idx_lo = b->qs[4 * ib + l_lo] | ((qh << (8 - 2 * l_lo)) & 0x300);
            const int idx_hi = b->qs[4 * ib + l_hi] | ((qh << (8 - 2 * l_hi)) & 0x300);
            const uint8_t sg_lo = b->qs[QK_K / 8 + 4 * ib + l_lo];
            const uint8_t sg_hi = b->qs[QK_K / 8 + 4 * ib + l_hi];
            const uint32_t g_lo = apply_sign_bytes(reinterpret_cast<const uint32_t*>(iq2s_grid + idx_lo)[w],
                                                   (sg_lo >> (4 * w)) & 15u);
            const uint32_t g_hi = apply_sign_bytes(reinterpret_cast<const uint32_t*>(iq2s_grid + idx_hi)[w],
                                                   (sg_hi >> (4 * w)) & 15u);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint8_t n0 = iq2_to_nib((int8_t) ((g_lo >> (8 * k)) & 0xFF));
                const uint8_t n1 = iq2_to_nib((int8_t) ((g_hi >> (8 * k)) & 0xFF));
                out_b[4 * t + k] = (uint8_t) (n0 | (n1 << 4));
            }
        }
    } else if constexpr (TYPE == T_IQ2_XS) {
        const block_iq2_xs* b = (const block_iq2_xs*) wr + kbx;
        if (ib == 0) {
            const float bd = 0.125f * __half2float(b->d);
            dst_bd[idx >> 3] = *reinterpret_cast<const uint32_t*>(&bd);
        }
        const uint8_t s0 = (uint8_t) (1 + 2 * (b->scales[ib] & 0xF));
        const uint8_t s1 = (uint8_t) (1 + 2 * (b->scales[ib] >> 4));
        dst_sc2[idx] = (uint16_t) s0 | ((uint16_t) s1 << 8);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int l_lo = t >> 1, l_hi = 2 + (t >> 1), w = t & 1;
            const uint16_t q_lo = b->qs[4 * ib + l_lo];
            const uint16_t q_hi = b->qs[4 * ib + l_hi];
            const uint32_t g_lo = apply_sign_bytes(reinterpret_cast<const uint32_t*>(iq2xs_grid + (q_lo & 511))[w],
                                                   sign_nib((uint32_t) (q_lo >> 9), w));
            const uint32_t g_hi = apply_sign_bytes(reinterpret_cast<const uint32_t*>(iq2xs_grid + (q_hi & 511))[w],
                                                   sign_nib((uint32_t) (q_hi >> 9), w));
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint8_t n0 = iq2_to_nib((int8_t) ((g_lo >> (8 * k)) & 0xFF));
                const uint8_t n1 = iq2_to_nib((int8_t) ((g_hi >> (8 * k)) & 0xFF));
                out_b[4 * t + k] = (uint8_t) (n0 | (n1 << 4));
            }
        }
    } else if constexpr (TYPE == T_IQ2_XXS) {
        const block_iq2_xxs* b = (const block_iq2_xxs*) wr + kbx;
        if (ib == 0) {
            const float bd = 0.125f * __half2float(b->d);
            dst_bd[idx >> 3] = *reinterpret_cast<const uint32_t*>(&bd);
        }
        const uint16_t* a16 = (const uint16_t*) (b->qs + 4 * ib + 2);
        const uint32_t aux = (uint32_t) a16[0] | ((uint32_t) a16[1] << 16);
        dst_sc[idx] = (int8_t) (1 + 2 * (aux >> 28));
        const uint8_t* q2 = (const uint8_t*) (b->qs + 4 * ib);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int l_lo = t >> 1, l_hi = 2 + (t >> 1), w = t & 1;
            const uint32_t g_lo = apply_sign_bytes(reinterpret_cast<const uint32_t*>(iq2xxs_grid + q2[l_lo])[w],
                                                   sign_nib(aux, 2 * l_lo + w));
            const uint32_t g_hi = apply_sign_bytes(reinterpret_cast<const uint32_t*>(iq2xxs_grid + q2[l_hi])[w],
                                                   sign_nib(aux, 2 * l_hi + w));
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint8_t n0 = iq2_to_nib((int8_t) ((g_lo >> (8 * k)) & 0xFF));
                const uint8_t n1 = iq2_to_nib((int8_t) ((g_hi >> (8 * k)) & 0xFF));
                out_b[4 * t + k] = (uint8_t) (n0 | (n1 << 4));
            }
        }
    } else if constexpr (TYPE == T_Q2_K) {
        const block_q2_K* b = (const block_q2_K*) wr + kbx;
        if (ib == 0) {
            dst_bd[idx >> 3] = *reinterpret_cast<const uint32_t*>(&b->dm);
        }
        const uint8_t s0 = b->scales[2 * ib + 0];
        const uint8_t s1 = b->scales[2 * ib + 1];
        dst_sc2[idx] = (uint16_t) (s0 & 0xF) | ((uint16_t) (s1 & 0xF) << 8);
        dst_m2[idx] = (uint16_t) (s0 >> 4) | ((uint16_t) (s1 >> 4) << 8);
        const int n = ib >> 2, j = ib & 3;
        const uint8_t* qs = b->qs + 32 * n;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int q0 = (qs[i] >> (2 * j)) & 3;
            const int q1 = (qs[16 + i] >> (2 * j)) & 3;
            out_b[i] = (uint8_t) (q0 | (q1 << 4));
        }
    }
    dst_q[idx] = *reinterpret_cast<const uint4*>(out_b);
}

template <GgmlType TYPE, int T, int R>
__global__ void __launch_bounds__(256) k_iq4s_gemv(const uint4* __restrict__ q, const int8_t* __restrict__ sc_arr,
                                                   const uint16_t* __restrict__ sc2_arr,
                                                   const uint16_t* __restrict__ m2_arr,
                                                   const uint32_t* __restrict__ bd_arr, int rows, int cols,
                                                   const block_q8_1* __restrict__ y, float* __restrict__ out,
                                                   int out_stride) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * R;
    const int nb = cols >> 5;

    const uint4* qr[R];
    const int8_t* scr[R];
    const uint16_t* sc2r[R];
    const uint16_t* m2r[R];
    const uint32_t* bdr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(row0 + r, rows - 1);
        qr[r] = q + (size_t) row * nb;
        bdr[r] = bd_arr + (size_t) row * (nb >> 3);
        if constexpr (TYPE == T_Q3_K || TYPE == T_IQ2_S || TYPE == T_IQ2_XS || TYPE == T_Q2_K) {
            sc2r[r] = sc2_arr + (size_t) row * nb;
            if constexpr (TYPE == T_Q2_K) m2r[r] = m2_arr + (size_t) row * nb;
        } else {
            scr[r] = sc_arr + (size_t) row * nb;
        }
    }

    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;

    uint4 nw[R];
    int8_t nsc[R];
    uint16_t nsc2[R];
    uint16_t nm2[R];
    uint32_t nbd[R];
    if (lane < nb) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r >= rows) break;
            nw[r] = __ldcs(qr[r] + lane);
            nbd[r] = __ldg(bdr[r] + (lane >> 3));
            if constexpr (TYPE == T_Q3_K || TYPE == T_IQ2_S || TYPE == T_IQ2_XS || TYPE == T_Q2_K) {
                nsc2[r] = __ldg(sc2r[r] + lane);
                if constexpr (TYPE == T_Q2_K) nm2[r] = __ldg(m2r[r] + lane);
            } else {
                nsc[r] = __ldg(scr[r] + lane);
            }
        }
    }

    for (int bi = lane; bi < nb; bi += 32) {
        uint4 cw[R];
        int8_t csc[R];
        uint16_t csc2[R];
        uint16_t cm2[R];
        uint32_t cbd[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            cw[r] = nw[r];
            cbd[r] = nbd[r];
            if constexpr (TYPE == T_Q3_K || TYPE == T_IQ2_S || TYPE == T_IQ2_XS || TYPE == T_Q2_K) {
                csc2[r] = nsc2[r];
                if constexpr (TYPE == T_Q2_K) cm2[r] = nm2[r];
            } else {
                csc[r] = nsc[r];
            }
        }
        const int nbi = bi + 32;
        if (nbi < nb) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (row0 + r >= rows) break;
                nw[r] = __ldcs(qr[r] + nbi);
                nbd[r] = __ldg(bdr[r] + (nbi >> 3));
                if constexpr (TYPE == T_Q3_K || TYPE == T_IQ2_S || TYPE == T_IQ2_XS || TYPE == T_Q2_K) {
                    nsc2[r] = __ldg(sc2r[r] + nbi);
                    if constexpr (TYPE == T_Q2_K) nm2[r] = __ldg(m2r[r] + nbi);
                } else {
                    nsc[r] = __ldg(scr[r] + nbi);
                }
            }
        }

        int a0[T][4], a1[T][4];
        float da[T], sa[T];
        float sa_lo[T], sa_hi[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const block_q8_1* yb = y + (size_t) t * nb + bi;
            const int* yq = reinterpret_cast<const int*>(yb->qs);
            a0[t][0] = __ldg(yq + 0); a0[t][1] = __ldg(yq + 1); a0[t][2] = __ldg(yq + 2); a0[t][3] = __ldg(yq + 3);
            a1[t][0] = __ldg(yq + 4); a1[t][1] = __ldg(yq + 5); a1[t][2] = __ldg(yq + 6); a1[t][3] = __ldg(yq + 7);
            const float2 ds = __half22float2(__ldg(&yb->ds));
            da[t] = ds.x;
            sa[t] = ds.y;
            if constexpr (TYPE == T_Q2_K) {
                int s0 = __dp4a(0x01010101, a0[t][0], 0);
                s0 = __dp4a(0x01010101, a0[t][1], s0);
                s0 = __dp4a(0x01010101, a0[t][2], s0);
                s0 = __dp4a(0x01010101, a0[t][3], s0);
                int s1 = __dp4a(0x01010101, a1[t][0], 0);
                s1 = __dp4a(0x01010101, a1[t][1], s1);
                s1 = __dp4a(0x01010101, a1[t][2], s1);
                s1 = __dp4a(0x01010101, a1[t][3], s1);
                sa_lo[t] = (float) s0 * da[t];
                sa_hi[t] = (float) s1 * da[t];
            }
        }

#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r >= rows) break;
            const uint4 w = cw[r];
            if constexpr (TYPE == T_IQ3_S) {
                const float bd = *reinterpret_cast<const float*>(&cbd[r]);
                const float A = bd * (float) csc[r];
                const float B = 7.5f * A;
                const int w0_lo = (int) (w.x) & 0x0F0F0F0F, w0_hi = (int) (w.x >> 4) & 0x0F0F0F0F;
                const int w1_lo = (int) (w.y) & 0x0F0F0F0F, w1_hi = (int) (w.y >> 4) & 0x0F0F0F0F;
                const int w2_lo = (int) (w.z) & 0x0F0F0F0F, w2_hi = (int) (w.z >> 4) & 0x0F0F0F0F;
                const int w3_lo = (int) (w.w) & 0x0F0F0F0F, w3_hi = (int) (w.w >> 4) & 0x0F0F0F0F;
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    int s = __dp4a(w0_lo, a0[t][0], 0);
                    s = __dp4a(w0_hi, a1[t][0], s);
                    s = __dp4a(w1_lo, a0[t][1], s);
                    s = __dp4a(w1_hi, a1[t][1], s);
                    s = __dp4a(w2_lo, a0[t][2], s);
                    s = __dp4a(w2_hi, a1[t][2], s);
                    s = __dp4a(w3_lo, a0[t][3], s);
                    s = __dp4a(w3_hi, a1[t][3], s);
                    acc[r][t] += A * (float) s * da[t] - B * sa[t];
                }
            } else if constexpr (TYPE == T_IQ3_XXS || TYPE == T_IQ4_XS || TYPE == T_IQ2_XXS) {
                const float bd = *reinterpret_cast<const float*>(&cbd[r]);
                const float A = bd * (float) csc[r];
                const int8_t* tbl = (TYPE == T_IQ3_XXS) ? kvalues_iq3xxs :
                                    (TYPE == T_IQ4_XS) ? kvalues_iq4nl : kvalues_iq2;
                const int2 v0 = fnx::get_int_from_table_16((int) w.x, tbl);
                const int2 v1 = fnx::get_int_from_table_16((int) w.y, tbl);
                const int2 v2 = fnx::get_int_from_table_16((int) w.z, tbl);
                const int2 v3 = fnx::get_int_from_table_16((int) w.w, tbl);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    int s = __dp4a(v0.x, a0[t][0], 0);
                    s = __dp4a(v0.y, a1[t][0], s);
                    s = __dp4a(v1.x, a0[t][1], s);
                    s = __dp4a(v1.y, a1[t][1], s);
                    s = __dp4a(v2.x, a0[t][2], s);
                    s = __dp4a(v2.y, a1[t][2], s);
                    s = __dp4a(v3.x, a0[t][3], s);
                    s = __dp4a(v3.y, a1[t][3], s);
                    acc[r][t] += A * (float) s * da[t];
                }
            } else if constexpr (TYPE == T_Q2_K) {
                const float2 dm2 = __half22float2(*reinterpret_cast<const __half2*>(&cbd[r]));
                const float A_lo = dm2.x * (float) (csc2[r] & 0xFF);
                const float A_hi = dm2.x * (float) (csc2[r] >> 8);
                const float M_lo = dm2.y * (float) (cm2[r] & 0xFF);
                const float M_hi = dm2.y * (float) (cm2[r] >> 8);
                const int w0_lo = (int) (w.x) & 0x03030303, w0_hi = (int) (w.x >> 4) & 0x03030303;
                const int w1_lo = (int) (w.y) & 0x03030303, w1_hi = (int) (w.y >> 4) & 0x03030303;
                const int w2_lo = (int) (w.z) & 0x03030303, w2_hi = (int) (w.z >> 4) & 0x03030303;
                const int w3_lo = (int) (w.w) & 0x03030303, w3_hi = (int) (w.w >> 4) & 0x03030303;
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    int s_lo = __dp4a(w0_lo, a0[t][0], 0);
                    s_lo = __dp4a(w1_lo, a0[t][1], s_lo);
                    s_lo = __dp4a(w2_lo, a0[t][2], s_lo);
                    s_lo = __dp4a(w3_lo, a0[t][3], s_lo);
                    int s_hi = __dp4a(w0_hi, a1[t][0], 0);
                    s_hi = __dp4a(w1_hi, a1[t][1], s_hi);
                    s_hi = __dp4a(w2_hi, a1[t][2], s_hi);
                    s_hi = __dp4a(w3_hi, a1[t][3], s_hi);
                    acc[r][t] += (A_lo * (float) s_lo + A_hi * (float) s_hi) * da[t] -
                                 (M_lo * sa_lo[t] + M_hi * sa_hi[t]);
                }
            } else {
                const float bd = *reinterpret_cast<const float*>(&cbd[r]);
                const int s0 = (int) (int8_t) (csc2[r] & 0xFF);
                const int s1 = (int) (int8_t) (csc2[r] >> 8);
                const float A_lo = bd * (float) s0;
                const float A_hi = bd * (float) s1;
                const int8_t* tbl = (TYPE == T_Q3_K) ? kvalues_q3k : kvalues_iq2;
                const int2 v0 = fnx::get_int_from_table_16((int) w.x, tbl);
                const int2 v1 = fnx::get_int_from_table_16((int) w.y, tbl);
                const int2 v2 = fnx::get_int_from_table_16((int) w.z, tbl);
                const int2 v3 = fnx::get_int_from_table_16((int) w.w, tbl);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    int s_lo = __dp4a(v0.x, a0[t][0], 0);
                    s_lo = __dp4a(v1.x, a0[t][1], s_lo);
                    s_lo = __dp4a(v2.x, a0[t][2], s_lo);
                    s_lo = __dp4a(v3.x, a0[t][3], s_lo);
                    int s_hi = __dp4a(v0.y, a1[t][0], 0);
                    s_hi = __dp4a(v1.y, a1[t][1], s_hi);
                    s_hi = __dp4a(v2.y, a1[t][2], s_hi);
                    s_hi = __dp4a(v3.y, a1[t][3], s_hi);
                    acc[r][t] += (A_lo * (float) s_lo + A_hi * (float) s_hi) * da[t];
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && row0 + r < rows) out[(size_t) t * out_stride + (row0 + r)] = v;
        }
    }
}

template <GgmlType TYPE>
__global__ void k_dequant_iq4s_f16(const uint4* __restrict__ q, const int8_t* __restrict__ sc_arr,
                                   const uint16_t* __restrict__ sc2_arr, const uint16_t* __restrict__ m2_arr,
                                   const uint32_t* __restrict__ bd_arr, size_t n_groups, __half* __restrict__ dst) {
    const size_t g = (size_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (g >= n_groups) return;
    const int lane = threadIdx.x & 31;
    const uint8_t* wb = reinterpret_cast<const uint8_t*>(q + g);
    const uint8_t b = wb[lane & 15];
    const int nib = (lane < 16) ? (b & 0xF) : (b >> 4);
    float val = 0.0f;
    if constexpr (TYPE == T_IQ3_S) {
        const float bd = 0.5f * (*reinterpret_cast<const float*>(&bd_arr[g >> 3]));
        const float d_sub = bd * (float) sc_arr[g];
        val = (float) (2 * nib - 15) * d_sub;
    } else if constexpr (TYPE == T_IQ3_XXS || TYPE == T_IQ4_XS || TYPE == T_IQ2_XXS) {
        const float bd = *reinterpret_cast<const float*>(&bd_arr[g >> 3]);
        const float d_sub = bd * (float) sc_arr[g];
        const int8_t* tbl = (TYPE == T_IQ3_XXS) ? kvalues_iq3xxs :
                            (TYPE == T_IQ4_XS) ? kvalues_iq4nl : kvalues_iq2;
        val = (float) tbl[nib] * d_sub;
    } else if constexpr (TYPE == T_Q2_K) {
        const float2 dm2 = __half22float2(*reinterpret_cast<const __half2*>(&bd_arr[g >> 3]));
        const float d_sub = dm2.x * (float) (lane < 16 ? (sc2_arr[g] & 0xFF) : (sc2_arr[g] >> 8));
        const float m_sub = dm2.y * (float) (lane < 16 ? (m2_arr[g] & 0xFF) : (m2_arr[g] >> 8));
        val = (float) nib * d_sub - m_sub;
    } else {
        const float bd = *reinterpret_cast<const float*>(&bd_arr[g >> 3]);
        const int s = (lane < 16) ? (int) (int8_t) (sc2_arr[g] & 0xFF) : (int) (int8_t) (sc2_arr[g] >> 8);
        const float d_sub = bd * (float) s;
        if constexpr (TYPE == T_Q3_K) {
            val = (float) (nib - 4) * d_sub;
        } else {
            val = (float) kvalues_iq2[nib] * d_sub;
        }
    }
    dst[(size_t) g * 32 + lane] = __float2half(val);
}

template <GgmlType TYPE>
inline void launch_iq4s_gemv(const IQ4S& w, int rows, int cols, const void* y, float* out, int out_stride, int T,
                             cudaStream_t s) {
    const int rpw = (T <= 8) ? 4 : 2;
    const dim3 grid((rows + 8 * rpw - 1) / (8 * rpw));
    const block_q8_1* yq = (const block_q8_1*) y;
    auto launch = [&](auto tt) {
        constexpr int TT = decltype(tt)::value;
        if (rpw == 4) {
            k_iq4s_gemv<TYPE, TT, 4><<<grid, 256, 0, s>>>(w.q, w.sc, w.sc2, w.m2, w.bd, rows, cols, yq, out, out_stride);
        } else {
            k_iq4s_gemv<TYPE, TT, 2><<<grid, 256, 0, s>>>(w.q, w.sc, w.sc2, w.m2, w.bd, rows, cols, yq, out, out_stride);
        }
    };
    switch (T) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 7: launch(std::integral_constant<int, 7>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
        case 9: launch(std::integral_constant<int, 9>{}); break;
        case 10: launch(std::integral_constant<int, 10>{}); break;
        case 11: launch(std::integral_constant<int, 11>{}); break;
        case 12: launch(std::integral_constant<int, 12>{}); break;
        case 13: launch(std::integral_constant<int, 13>{}); break;
        case 14: launch(std::integral_constant<int, 14>{}); break;
        case 15: launch(std::integral_constant<int, 15>{}); break;
        case 16: launch(std::integral_constant<int, 16>{}); break;
        default: throw std::runtime_error("iq4s_gemv: unsupported T");
    }
}

struct IQ4SSegs {
    const uint4* q[4];
    const int8_t* sc[4];
    const uint16_t* sc2[4];
    const uint32_t* bd[4];
    float* out[4];
    int end[4];
    int stride[4];
};

__device__ __forceinline__ int iq4s_seg(const IQ4SSegs& g, int row) {
    return (row >= g.end[0]) + (row >= g.end[1]) + (row >= g.end[2]);
}
template <typename F>
__device__ __forceinline__ F iq4s_pick(int s, F a, F b, F c, F d) {
    return s == 0 ? a : s == 1 ? b : s == 2 ? c : d;
}

template <GgmlType TYPE, int T, int R>
__global__ void __launch_bounds__(256) k_iq4s_segs(const IQ4SSegs g, int rows, int cols,
                                                   const block_q8_1* __restrict__ y) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * R;
    const int nb = cols >> 5;

    const uint4* qr[R];
    const int8_t* scr[R];
    const uint16_t* sc2r[R];
    const uint32_t* bdr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(row0 + r, rows - 1);
        const int s = iq4s_seg(g, row);
        const int base = s == 0 ? 0 : g.end[s - 1];
        const int lr = row - base;
        qr[r] = iq4s_pick(s, g.q[0], g.q[1], g.q[2], g.q[3]) + (size_t) lr * nb;
        bdr[r] = iq4s_pick(s, g.bd[0], g.bd[1], g.bd[2], g.bd[3]) + (size_t) lr * (nb >> 3);
        if constexpr (TYPE == T_Q3_K || TYPE == T_IQ2_S || TYPE == T_IQ2_XS) {
            sc2r[r] = iq4s_pick(s, g.sc2[0], g.sc2[1], g.sc2[2], g.sc2[3]) + (size_t) lr * nb;
        } else {
            scr[r] = iq4s_pick(s, g.sc[0], g.sc[1], g.sc[2], g.sc[3]) + (size_t) lr * nb;
        }
    }

    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;

    uint4 nw[R];
    int8_t nsc[R];
    uint16_t nsc2[R];
    uint32_t nbd[R];
    if (lane < nb) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r >= rows) break;
            nw[r] = __ldcs(qr[r] + lane);
            nbd[r] = __ldg(bdr[r] + (lane >> 3));
            if constexpr (TYPE == T_Q3_K || TYPE == T_IQ2_S || TYPE == T_IQ2_XS) nsc2[r] = __ldg(sc2r[r] + lane);
            else nsc[r] = __ldg(scr[r] + lane);
        }
    }

    for (int bi = lane; bi < nb; bi += 32) {
        uint4 cw[R];
        int8_t csc[R];
        uint16_t csc2[R];
        uint32_t cbd[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            cw[r] = nw[r];
            cbd[r] = nbd[r];
            if constexpr (TYPE == T_Q3_K || TYPE == T_IQ2_S || TYPE == T_IQ2_XS) csc2[r] = nsc2[r];
            else csc[r] = nsc[r];
        }
        const int nbi = bi + 32;
        if (nbi < nb) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (row0 + r >= rows) break;
                nw[r] = __ldcs(qr[r] + nbi);
                nbd[r] = __ldg(bdr[r] + (nbi >> 3));
                if constexpr (TYPE == T_Q3_K || TYPE == T_IQ2_S || TYPE == T_IQ2_XS) nsc2[r] = __ldg(sc2r[r] + nbi);
                else nsc[r] = __ldg(scr[r] + nbi);
            }
        }

        int a0[T][4], a1[T][4];
        float da[T], sa[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const block_q8_1* yb = y + (size_t) t * nb + bi;
            const int* yq = reinterpret_cast<const int*>(yb->qs);
            a0[t][0] = __ldg(yq + 0); a0[t][1] = __ldg(yq + 1); a0[t][2] = __ldg(yq + 2); a0[t][3] = __ldg(yq + 3);
            a1[t][0] = __ldg(yq + 4); a1[t][1] = __ldg(yq + 5); a1[t][2] = __ldg(yq + 6); a1[t][3] = __ldg(yq + 7);
            const float2 ds = __half22float2(__ldg(&yb->ds));
            da[t] = ds.x;
            sa[t] = ds.y;
        }

#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r >= rows) break;
            const uint4 w = cw[r];
            const float bd = *reinterpret_cast<const float*>(&cbd[r]);
            if constexpr (TYPE == T_IQ3_S) {
                const float A = bd * (float) csc[r];
                const float B = 7.5f * A;
                const int w0_lo = (int) (w.x) & 0x0F0F0F0F, w0_hi = (int) (w.x >> 4) & 0x0F0F0F0F;
                const int w1_lo = (int) (w.y) & 0x0F0F0F0F, w1_hi = (int) (w.y >> 4) & 0x0F0F0F0F;
                const int w2_lo = (int) (w.z) & 0x0F0F0F0F, w2_hi = (int) (w.z >> 4) & 0x0F0F0F0F;
                const int w3_lo = (int) (w.w) & 0x0F0F0F0F, w3_hi = (int) (w.w >> 4) & 0x0F0F0F0F;
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    int s = __dp4a(w0_lo, a0[t][0], 0);
                    s = __dp4a(w0_hi, a1[t][0], s);
                    s = __dp4a(w1_lo, a0[t][1], s);
                    s = __dp4a(w1_hi, a1[t][1], s);
                    s = __dp4a(w2_lo, a0[t][2], s);
                    s = __dp4a(w2_hi, a1[t][2], s);
                    s = __dp4a(w3_lo, a0[t][3], s);
                    s = __dp4a(w3_hi, a1[t][3], s);
                    acc[r][t] += A * (float) s * da[t] - B * sa[t];
                }
            } else if constexpr (TYPE == T_IQ3_XXS || TYPE == T_IQ4_XS || TYPE == T_IQ2_XXS) {
                const float A = bd * (float) csc[r];
                const int8_t* tbl = (TYPE == T_IQ3_XXS) ? kvalues_iq3xxs :
                                    (TYPE == T_IQ4_XS) ? kvalues_iq4nl : kvalues_iq2;
                const int2 v0 = fnx::get_int_from_table_16((int) w.x, tbl);
                const int2 v1 = fnx::get_int_from_table_16((int) w.y, tbl);
                const int2 v2 = fnx::get_int_from_table_16((int) w.z, tbl);
                const int2 v3 = fnx::get_int_from_table_16((int) w.w, tbl);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    int s = __dp4a(v0.x, a0[t][0], 0);
                    s = __dp4a(v0.y, a1[t][0], s);
                    s = __dp4a(v1.x, a0[t][1], s);
                    s = __dp4a(v1.y, a1[t][1], s);
                    s = __dp4a(v2.x, a0[t][2], s);
                    s = __dp4a(v2.y, a1[t][2], s);
                    s = __dp4a(v3.x, a0[t][3], s);
                    s = __dp4a(v3.y, a1[t][3], s);
                    acc[r][t] += A * (float) s * da[t];
                }
            } else {
                const float A_lo = bd * (float) (int) (int8_t) (csc2[r] & 0xFF);
                const float A_hi = bd * (float) (int) (int8_t) (csc2[r] >> 8);
                const int8_t* tbl = (TYPE == T_Q3_K) ? kvalues_q3k : kvalues_iq2;
                const int2 v0 = fnx::get_int_from_table_16((int) w.x, tbl);
                const int2 v1 = fnx::get_int_from_table_16((int) w.y, tbl);
                const int2 v2 = fnx::get_int_from_table_16((int) w.z, tbl);
                const int2 v3 = fnx::get_int_from_table_16((int) w.w, tbl);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    int s_lo = __dp4a(v0.x, a0[t][0], 0);
                    s_lo = __dp4a(v1.x, a0[t][1], s_lo);
                    s_lo = __dp4a(v2.x, a0[t][2], s_lo);
                    s_lo = __dp4a(v3.x, a0[t][3], s_lo);
                    int s_hi = __dp4a(v0.y, a1[t][0], 0);
                    s_hi = __dp4a(v1.y, a1[t][1], s_hi);
                    s_hi = __dp4a(v2.y, a1[t][2], s_hi);
                    s_hi = __dp4a(v3.y, a1[t][3], s_hi);
                    acc[r][t] += (A_lo * (float) s_lo + A_hi * (float) s_hi) * da[t];
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && row0 + r < rows) {
                const int row = row0 + r;
                const int s = iq4s_seg(g, row);
                const int base = s == 0 ? 0 : g.end[s - 1];
                float* out = iq4s_pick(s, g.out[0], g.out[1], g.out[2], g.out[3]);
                const int st = iq4s_pick(s, g.stride[0], g.stride[1], g.stride[2], g.stride[3]);
                out[(size_t) t * st + (row - base)] = v;
            }
        }
    }
}

template <GgmlType TYPE>
inline void launch_iq4s_segs_t(const IQ4SSegs& g, int total, int cols, const block_q8_1* yq, int T, cudaStream_t s) {
    const int rpw = (T <= 8) ? 4 : 2;
    const dim3 grid((total + 8 * rpw - 1) / (8 * rpw));
    auto launch = [&](auto tt) {
        constexpr int TT = decltype(tt)::value;
        if (rpw == 4) k_iq4s_segs<TYPE, TT, 4><<<grid, 256, 0, s>>>(g, total, cols, yq);
        else k_iq4s_segs<TYPE, TT, 2><<<grid, 256, 0, s>>>(g, total, cols, yq);
    };
    switch (T) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 7: launch(std::integral_constant<int, 7>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
        default: throw std::runtime_error("iq4s_gemv_segs: unsupported T");
    }
}

inline void launch_iq4s_gemv_segs(const IQ4S* w, const int* rows, float* const* out, const int* out_stride, int n,
                                  int cols, const void* y, int T, cudaStream_t s) {
    bool same = (w[0].orig_type != T_Q2_K);
    for (int i = 1; i < n; ++i) {
        if (w[i].orig_type != w[0].orig_type) { same = false; break; }
    }
    if (!same) {
        for (int i = 0; i < n; ++i) {
            switch (w[i].orig_type) {
                case T_IQ3_S: launch_iq4s_gemv<T_IQ3_S>(w[i], rows[i], cols, y, out[i], out_stride[i], T, s); break;
                case T_IQ3_XXS: launch_iq4s_gemv<T_IQ3_XXS>(w[i], rows[i], cols, y, out[i], out_stride[i], T, s); break;
                case T_IQ4_XS: launch_iq4s_gemv<T_IQ4_XS>(w[i], rows[i], cols, y, out[i], out_stride[i], T, s); break;
                case T_Q3_K: launch_iq4s_gemv<T_Q3_K>(w[i], rows[i], cols, y, out[i], out_stride[i], T, s); break;
                case T_IQ2_S: launch_iq4s_gemv<T_IQ2_S>(w[i], rows[i], cols, y, out[i], out_stride[i], T, s); break;
                case T_IQ2_XS: launch_iq4s_gemv<T_IQ2_XS>(w[i], rows[i], cols, y, out[i], out_stride[i], T, s); break;
                case T_IQ2_XXS: launch_iq4s_gemv<T_IQ2_XXS>(w[i], rows[i], cols, y, out[i], out_stride[i], T, s); break;
                case T_Q2_K: launch_iq4s_gemv<T_Q2_K>(w[i], rows[i], cols, y, out[i], out_stride[i], T, s); break;
                default: throw std::runtime_error("iq4s_gemv_segs: unsupported type");
            }
        }
        return;
    }
    IQ4SSegs g{};
    int end = 0;
    for (int i = 0; i < 4; ++i) {
        const int k = (i < n) ? i : (n - 1);
        if (i < n) end += rows[i];
        g.q[i] = w[k].q; g.sc[i] = w[k].sc; g.sc2[i] = w[k].sc2; g.bd[i] = w[k].bd;
        g.out[i] = out[k]; g.end[i] = end; g.stride[i] = out_stride[k];
    }
    const int total = g.end[n - 1];
    const block_q8_1* yq = (const block_q8_1*) y;
    switch (w[0].orig_type) {
        case T_IQ3_S: launch_iq4s_segs_t<T_IQ3_S>(g, total, cols, yq, T, s); break;
        case T_IQ3_XXS: launch_iq4s_segs_t<T_IQ3_XXS>(g, total, cols, yq, T, s); break;
        case T_IQ4_XS: launch_iq4s_segs_t<T_IQ4_XS>(g, total, cols, yq, T, s); break;
        case T_Q3_K: launch_iq4s_segs_t<T_Q3_K>(g, total, cols, yq, T, s); break;
        case T_IQ2_S: launch_iq4s_segs_t<T_IQ2_S>(g, total, cols, yq, T, s); break;
        case T_IQ2_XS: launch_iq4s_segs_t<T_IQ2_XS>(g, total, cols, yq, T, s); break;
        case T_IQ2_XXS: launch_iq4s_segs_t<T_IQ2_XXS>(g, total, cols, yq, T, s); break;
        default: throw std::runtime_error("iq4s_gemv_segs: unsupported type");
    }
}

}  // namespace iq4s_impl
}  // namespace gl
