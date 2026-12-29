// Turing (sm_75) INT8 Tensor Core (mma.sync m8n8k16) multi-token verify GEMV for IQ/K/Q8_0 types.
#pragma once

#include "quant/basalt-quant-common.h"
#include "qdot.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace gl {
namespace tc_verify {

__device__ __forceinline__ void m8n8k16(int (&d)[2], uint32_t a0, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a0), "r"(b0));
}

__device__ __forceinline__ uint32_t tc_sign_nib(uint32_t aux, int w) {
    const uint32_t v = (aux >> (7 * (w >> 1))) & 127u;
    const uint32_t s = v ^ ((__popc(v) & 1u) << 7);
    return (s >> (4 * (w & 1))) & 15u;
}

__device__ __forceinline__ uint32_t tc_signed(uint32_t g, uint32_t nib) {
    const uint32_t b = (nib * 0x204081u) & 0x01010101u;
    const uint32_t m = (b << 8) - b;
    return (g ^ m) + b;
}

__device__ __forceinline__ uint32_t tc_pack4(int8_t a, int8_t b, int8_t c, int8_t d) {
    return ((uint32_t) (uint8_t) a) |
           ((uint32_t) (uint8_t) b << 8) |
           ((uint32_t) (uint8_t) c << 16) |
           ((uint32_t) (uint8_t) d << 24);
}

// Decode 32-value sub-block `ib` (0..7) of super-block `kbx` for thread `t` (0..3):
// `lo` holds K = 4t..4t+3 (first 16 values), `hi` holds K = 16+4t..16+4t+3 (second 16 values).
template <GgmlType TYPE>
__device__ __forceinline__ void decode_sub32(const char* wr, int kbx, int ib, int t, uint32_t& lo, uint32_t& hi,
                                             float& dw_lo, float& dw_hi, float& min_lo, float& min_hi) {
    min_lo = 0.0f;
    min_hi = 0.0f;
    if constexpr (TYPE == T_IQ3_S) {
        const block_iq3_s* b = (const block_iq3_s*) wr + kbx;
        const uint32_t qh = b->qh[ib];
        const uint16_t* s16 = (const uint16_t*) (b->signs + 4 * ib);
        const uint32_t sg = (uint32_t) s16[0] | ((uint32_t) s16[1] << 16);
        lo = tc_signed(__ldg(&iq3s_grid[b->qs[8 * ib + t] | (((qh >> t) & 1u) << 8)]), (sg >> (4 * t)) & 15u);
        hi = tc_signed(__ldg(&iq3s_grid[b->qs[8 * ib + 4 + t] | (((qh >> (4 + t)) & 1u) << 8)]),
                       (sg >> (16 + 4 * t)) & 15u);
        const float d = __half2float(b->d) * (float) (1 + 2 * ((b->scales[ib >> 1] >> (4 * (ib & 1))) & 0x0F));
        dw_lo = d;
        dw_hi = d;
    } else if constexpr (TYPE == T_IQ3_XXS) {
        const block_iq3_xxs* b = (const block_iq3_xxs*) wr + kbx;
        const uint16_t* a16 = (const uint16_t*) (b->qs + 64 + 4 * ib);
        const uint32_t aux = (uint32_t) a16[0] | ((uint32_t) a16[1] << 16);
        lo = tc_signed(__ldg(&iq3xxs_grid[b->qs[8 * ib + t]]), tc_sign_nib(aux, t));
        hi = tc_signed(__ldg(&iq3xxs_grid[b->qs[8 * ib + 4 + t]]), tc_sign_nib(aux, 4 + t));
        const float d = __half2float(b->d) * (0.5f + (float) (aux >> 28)) * 0.5f;
        dw_lo = d;
        dw_hi = d;
    } else if constexpr (TYPE == T_Q3_K) {
        const block_q3_K* b = (const block_q3_K*) wr + kbx;
        const int n = ib >> 2, jj = ib & 3;
        const int shift = 2 * jj;
        const uint16_t* qs16 = reinterpret_cast<const uint16_t*>(b->qs + 32 * n + 4 * t);
        const uint16_t* hm16 = reinterpret_cast<const uint16_t*>(b->hmask + 4 * t);
        const uint32_t q_lo = (uint32_t) qs16[0] | ((uint32_t) qs16[1] << 16);
        const uint32_t q_hi = (uint32_t) qs16[8] | ((uint32_t) qs16[9] << 16);
        const uint32_t h_lo = (uint32_t) hm16[0] | ((uint32_t) hm16[1] << 16);
        const uint32_t h_hi = (uint32_t) hm16[8] | ((uint32_t) hm16[9] << 16);
        const uint32_t v_lo = (q_lo >> shift) & 0x03030303u;
        const uint32_t v_hi = (q_hi >> shift) & 0x03030303u;
        const uint32_t m_lo = ((h_lo >> ib) & 0x01010101u) ^ 0x01010101u;
        const uint32_t m_hi = ((h_hi >> ib) & 0x01010101u) ^ 0x01010101u;
        lo = v_lo | (m_lo * 0xFCu);
        hi = v_hi | (m_hi * 0xFCu);
        auto q3_sc = [&](int is) -> int {
            const int isc_low = is & 7;
            const int sc_low = (b->scales[isc_low] >> (4 * (is >> 3))) & 0xF;
            const int isc_high = is & 3;
            const int sc_high = ((b->scales[8 + isc_high] >> (2 * (is >> 2))) & 3) << 4;
            return (sc_low | sc_high) - 32;
        };
        const float d = __half2float(b->d);
        dw_lo = d * (float) q3_sc(2 * ib + 0);
        dw_hi = d * (float) q3_sc(2 * ib + 1);
    } else if constexpr (TYPE == T_IQ4_XS) {
        const block_iq4_xs* b = (const block_iq4_xs*) wr + kbx;
        const uint32_t q4 = *reinterpret_cast<const uint32_t*>(b->qs + 16 * ib + 4 * t);
        const int2 v = fnx::get_int_from_table_16((int) q4, kvalues_iq4nl);
        lo = (uint32_t) v.x;
        hi = (uint32_t) v.y;
        const int ls = ((b->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((b->scales_h >> (2 * ib)) & 3) << 4);
        const float d = __half2float(b->d) * (float) (ls - 32);
        dw_lo = d;
        dw_hi = d;
    } else if constexpr (TYPE == T_IQ2_S) {
        const block_iq2_s* b = (const block_iq2_s*) wr + kbx;
        const uint32_t qh = b->qh[ib];
        const int l_lo = t >> 1;
        const int l_hi = 2 + (t >> 1);
        const int w = t & 1;
        const int idx_lo = b->qs[4 * ib + l_lo] | ((qh << (8 - 2 * l_lo)) & 0x300);
        const int idx_hi = b->qs[4 * ib + l_hi] | ((qh << (8 - 2 * l_hi)) & 0x300);
        const uint32_t* gp_lo = reinterpret_cast<const uint32_t*>(iq2s_grid + idx_lo);
        const uint32_t* gp_hi = reinterpret_cast<const uint32_t*>(iq2s_grid + idx_hi);
        const uint8_t sg_lo = b->qs[QK_K / 8 + 4 * ib + l_lo];
        const uint8_t sg_hi = b->qs[QK_K / 8 + 4 * ib + l_hi];
        lo = tc_signed(__ldg(&gp_lo[w]), (sg_lo >> (4 * w)) & 15u);
        hi = tc_signed(__ldg(&gp_hi[w]), (sg_hi >> (4 * w)) & 15u);
        const float d = __half2float(b->d);
        dw_lo = d * (0.5f + (float) (b->scales[ib] & 0xF)) * 0.25f;
        dw_hi = d * (0.5f + (float) (b->scales[ib] >> 4)) * 0.25f;
    } else if constexpr (TYPE == T_IQ2_XS) {
        const block_iq2_xs* b = (const block_iq2_xs*) wr + kbx;
        const int l_lo = t >> 1;
        const int l_hi = 2 + (t >> 1);
        const int w = t & 1;
        const uint16_t q_lo = b->qs[4 * ib + l_lo];
        const uint16_t q_hi = b->qs[4 * ib + l_hi];
        const uint32_t* gp_lo = reinterpret_cast<const uint32_t*>(iq2xs_grid + (q_lo & 511));
        const uint32_t* gp_hi = reinterpret_cast<const uint32_t*>(iq2xs_grid + (q_hi & 511));
        lo = tc_signed(__ldg(&gp_lo[w]), tc_sign_nib((uint32_t) (q_lo >> 9), w));
        hi = tc_signed(__ldg(&gp_hi[w]), tc_sign_nib((uint32_t) (q_hi >> 9), w));
        const float d = __half2float(b->d);
        dw_lo = d * (0.5f + (float) (b->scales[ib] & 0xF)) * 0.25f;
        dw_hi = d * (0.5f + (float) (b->scales[ib] >> 4)) * 0.25f;
    } else if constexpr (TYPE == T_IQ2_XXS) {
        const block_iq2_xxs* b = (const block_iq2_xxs*) wr + kbx;
        const uint16_t* a16 = (const uint16_t*) (b->qs + 4 * ib + 2);
        const uint32_t aux = (uint32_t) a16[0] | ((uint32_t) a16[1] << 16);
        const uint8_t* q2 = (const uint8_t*) (b->qs + 4 * ib);
        const int l_lo = t >> 1;
        const int l_hi = 2 + (t >> 1);
        const int w = t & 1;
        const uint32_t* gp_lo = reinterpret_cast<const uint32_t*>(iq2xxs_grid + q2[l_lo]);
        const uint32_t* gp_hi = reinterpret_cast<const uint32_t*>(iq2xxs_grid + q2[l_hi]);
        lo = tc_signed(__ldg(&gp_lo[w]), tc_sign_nib(aux, 2 * l_lo + w));
        hi = tc_signed(__ldg(&gp_hi[w]), tc_sign_nib(aux, 2 * l_hi + w));
        const float d = __half2float(b->d) * (0.5f + (float) (aux >> 28)) * 0.25f;
        dw_lo = d;
        dw_hi = d;
    } else if constexpr (TYPE == T_Q2_K) {
        const block_q2_K* b = (const block_q2_K*) wr + kbx;
        const int n = ib >> 2, j = ib & 3;
        const uint8_t* qs = b->qs + 32 * n;
        int8_t ql[4], qh[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            ql[k] = (int8_t) ((qs[4 * t + k] >> (2 * j)) & 3);
            qh[k] = (int8_t) ((qs[16 + 4 * t + k] >> (2 * j)) & 3);
        }
        lo = tc_pack4(ql[0], ql[1], ql[2], ql[3]);
        hi = tc_pack4(qh[0], qh[1], qh[2], qh[3]);
        const uint8_t s0 = b->scales[2 * ib + 0];
        const uint8_t s1 = b->scales[2 * ib + 1];
        const float2 dm2 = __half22float2(b->dm);
        dw_lo = dm2.x * (float) (s0 & 0xF);
        dw_hi = dm2.x * (float) (s1 & 0xF);
        min_lo = dm2.y * (float) (s0 >> 4);
        min_hi = dm2.y * (float) (s1 >> 4);
    } else if constexpr (TYPE == T_Q8_0) {
        // Group 8 consecutive Q8_0 blocks (256 values) per step; callers pass kbx*8 + ib.
        const block_q8_0* b = (const block_q8_0*) wr + kbx * 8 + ib;
        lo = (uint32_t) fnx::get_int_b2(b->qs, t);
        hi = (uint32_t) fnx::get_int_b2(b->qs, 4 + t);
        const float d = __half2float(b->d);
        dw_lo = d;
        dw_hi = d;
    }
}

template <GgmlType TYPE, int MT, int kStepBlocks, int SH_T>
__global__ void __launch_bounds__(256) k_iq_tc_verify(const char* __restrict__ w, size_t w_stride, int nrows, int ncols,
                                                      const block_q8_1* __restrict__ y, int ystride, int T,
                                                      float* __restrict__ out, int out_stride) {
    constexpr int R = 8 * MT;
    constexpr int kTileQ8 = kStepBlocks * 8;
    constexpr size_t kBlkBytes = (TYPE == T_Q8_0) ? 8 * sizeof(block_q8_0) :
                                 (TYPE == T_IQ3_S) ? sizeof(block_iq3_s) :
                                 (TYPE == T_IQ3_XXS) ? sizeof(block_iq3_xxs) :
                                 (TYPE == T_Q3_K) ? sizeof(block_q3_K) :
                                 (TYPE == T_IQ4_XS) ? sizeof(block_iq4_xs) :
                                 (TYPE == T_IQ2_S) ? sizeof(block_iq2_s) :
                                 (TYPE == T_IQ2_XS) ? sizeof(block_iq2_xs) :
                                 (TYPE == T_IQ2_XXS) ? sizeof(block_iq2_xxs) : sizeof(block_q2_K);
    constexpr int kMaxSegBytes = kStepBlocks * (int) kBlkBytes + 16;
    constexpr int kSegU4 = (kMaxSegBytes + 15) / 16;
    constexpr int kStrideU4 = kSegU4 + ((kSegU4 & 1) == 0 ? 1 : 0);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row0 = blockIdx.x * R;
    const int nkb = ncols >> 8;

    __shared__ block_q8_1 sh[SH_T * kTileQ8];
    __shared__ __align__(16) uint4 s_w[R][kStrideU4];
    __shared__ uint8_t s_off[R];
    float acc[MT][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        acc[mt][0] = 0.0f;
        acc[mt][1] = 0.0f;
    }

    for (int kb0 = 0; kb0 < nkb; kb0 += kStepBlocks) {
        const int kb_cnt = min(kStepBlocks, nkb - kb0);
        const int qb_cnt = kb_cnt * 8;
        const int total = T * qb_cnt;
        for (int idx = threadIdx.x; idx < total; idx += 256) {
            const int j = idx / qb_cnt;
            const int qb = idx - j * qb_cnt;
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(&y[(size_t) j * ystride + kb0 * 8 + qb]);
            uint32_t* d32 = reinterpret_cast<uint32_t*>(&sh[j * kTileQ8 + qb]);
#pragma unroll
            for (int k = 0; k < 9; ++k) d32[k] = s32[k];
        }
        const int bytes = kb_cnt * (int) kBlkBytes;
        for (int r = warp; r < R; r += 8) {
            const int row = row0 + r;
            if (row < nrows) {
                const char* ptr = w + (size_t) row * w_stride + (size_t) kb0 * kBlkBytes;
                const uintptr_t addr = (uintptr_t) ptr;
                const int head = (int) (addr & 15u);
                const uint4* wr4 = reinterpret_cast<const uint4*>(addr - head);
                const int u4_cnt = (head + bytes + 15) >> 4;
                if (lane == 0) s_off[r] = (uint8_t) head;
                for (int k = lane; k < u4_cnt; k += 32) s_w[r][k] = __ldcs(wr4 + k);
            }
        }
        __syncthreads();

        for (int c = 0; c < kb_cnt; ++c) {
            const int k_q8 = c * 8 + warp;
            uint32_t b0 = 0, b1 = 0;
            if (g < T) {
                const uint32_t* yq = reinterpret_cast<const uint32_t*>(sh[g * kTileQ8 + k_q8].qs);
                b0 = yq[t];
                b1 = yq[4 + t];
            }
            const float d8a = (2 * t < T) ? __low2float(sh[(2 * t) * kTileQ8 + k_q8].ds) : 0.0f;
            const float d8b = (2 * t + 1 < T) ? __low2float(sh[(2 * t + 1) * kTileQ8 + k_q8].ds) : 0.0f;
            float sumx_a = 0.0f, sumx_b = 0.0f;
            float sumx_hi_a = 0.0f, sumx_hi_b = 0.0f;
            if constexpr (TYPE == T_Q2_K) {
                int sx0 = fnx::qd_dp4a((int) b0, 0x01010101, 0);
                int sx1 = fnx::qd_dp4a((int) b1, 0x01010101, 0);
                sx0 += __shfl_xor_sync(0xFFFFFFFFu, sx0, 1);
                sx0 += __shfl_xor_sync(0xFFFFFFFFu, sx0, 2);
                sx1 += __shfl_xor_sync(0xFFFFFFFFu, sx1, 1);
                sx1 += __shfl_xor_sync(0xFFFFFFFFu, sx1, 2);
                const int sxa = __shfl_sync(0xFFFFFFFFu, sx0, (2 * t) * 4);
                const int sxb = __shfl_sync(0xFFFFFFFFu, sx0, (2 * t + 1) * 4);
                const int syha = __shfl_sync(0xFFFFFFFFu, sx1, (2 * t) * 4);
                const int syhb = __shfl_sync(0xFFFFFFFFu, sx1, (2 * t + 1) * 4);
                sumx_a = (float) sxa * d8a;
                sumx_b = (float) sxb * d8b;
                sumx_hi_a = (float) syha * d8a;
                sumx_hi_b = (float) syhb * d8b;
            }

#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int r = mt * 8 + g;
                const int row = row0 + r;
                uint32_t lo = 0, hi = 0;
                float dw_lo = 0.f, dw_hi = 0.f, min_lo = 0.f, min_hi = 0.f;
                if (row < nrows) {
                    const char* row_ptr = reinterpret_cast<const char*>(&s_w[r][0]) + s_off[r];
                    decode_sub32<TYPE>(row_ptr, c, warp, t, lo, hi, dw_lo, dw_hi, min_lo, min_hi);
                }
                int d_lo[2] = {0, 0}, d_hi[2] = {0, 0};
                m8n8k16(d_lo, lo, b0);
                m8n8k16(d_hi, hi, b1);
                if constexpr (TYPE == T_IQ3_S || TYPE == T_IQ3_XXS || TYPE == T_IQ4_XS || TYPE == T_IQ2_XXS ||
                              TYPE == T_Q8_0) {
                    acc[mt][0] += dw_lo * d8a * (float) (d_lo[0] + d_hi[0]);
                    acc[mt][1] += dw_lo * d8b * (float) (d_lo[1] + d_hi[1]);
                } else if constexpr (TYPE == T_Q2_K) {
                    acc[mt][0] += (dw_lo * (float) d_lo[0] + dw_hi * (float) d_hi[0]) * d8a -
                                  (min_lo * sumx_a + min_hi * sumx_hi_a);
                    acc[mt][1] += (dw_lo * (float) d_lo[1] + dw_hi * (float) d_hi[1]) * d8b -
                                  (min_lo * sumx_b + min_hi * sumx_hi_b);
                } else {
                    acc[mt][0] += (dw_lo * (float) d_lo[0] + dw_hi * (float) d_hi[0]) * d8a;
                    acc[mt][1] += (dw_lo * (float) d_lo[1] + dw_hi * (float) d_hi[1]) * d8b;
                }
            }
        }
        __syncthreads();
    }

    float* red = reinterpret_cast<float*>(sh);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const size_t base = ((size_t) warp * MT + mt) * 64 + g * 8 + 2 * t;
        red[base + 0] = acc[mt][0];
        red[base + 1] = acc[mt][1];
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < R * 8; idx += 256) {
        const int r = idx >> 3;
        const int c = idx & 7;
        const int row = row0 + r;
        if (row < nrows && c < T) {
            const int mt = r >> 3;
            const int gr = r & 7;
            float s = 0.0f;
#pragma unroll
            for (int widx = 0; widx < 8; ++widx) {
                s += red[((size_t) widx * MT + mt) * 64 + gr * 8 + c];
            }
            out[(size_t) c * out_stride + row] = s;
        }
    }
}

template <GgmlType TYPE>
inline bool launch_iq_tc_verify(const char* w, size_t w_stride, int nrows, int ncols, const block_q8_1* y, int ystride,
                                int T, float* out, int out_stride, cudaStream_t s) {
    if (T < 2 || T > 8 || (ncols % 256) != 0) return false;
    if (T <= 4 && TYPE != T_Q8_0) {
        const int mt = (nrows >= 4096) ? (TYPE == T_IQ4_XS ? 2 : 3) : 1;
        const int R = 8 * mt;
        dim3 grid((nrows + R - 1) / R);
        if (mt == 3) {
            k_iq_tc_verify<TYPE, 3, 4, 4><<<grid, 256, 0, s>>>(w, w_stride, nrows, ncols, y, ystride, T, out, out_stride);
        } else if (mt == 2) {
            k_iq_tc_verify<TYPE, 2, 4, 4><<<grid, 256, 0, s>>>(w, w_stride, nrows, ncols, y, ystride, T, out, out_stride);
        } else {
            k_iq_tc_verify<TYPE, 1, 4, 4><<<grid, 256, 0, s>>>(w, w_stride, nrows, ncols, y, ystride, T, out, out_stride);
        }
        return true;
    }
    const int mt = (nrows >= 4096) ? 2 : 1;
    const int R = 8 * mt;
    dim3 grid((nrows + R - 1) / R);
    if (mt == 2) {
        k_iq_tc_verify<TYPE, 2, 2, 8><<<grid, 256, 0, s>>>(w, w_stride, nrows, ncols, y, ystride, T, out, out_stride);
    } else {
        k_iq_tc_verify<TYPE, 1, 2, 8><<<grid, 256, 0, s>>>(w, w_stride, nrows, ncols, y, ystride, T, out, out_stride);
    }
    return true;
}

}  // namespace tc_verify
}  // namespace gl
