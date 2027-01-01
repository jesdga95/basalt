// src/kernels/cuda/fitq_vhead_rescore.cu - exact rescoring kernel for fitq_plain8_vhead.
//
// Compiled WITHOUT --use_fast_math to match fitq_dense.cu / fitq_rows_hi.cu IEEE-754 arithmetic bit-for-bit.
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "fitq_vhead_common.cuh"

#include <atomic>
#include <cstdlib>

namespace basalt::kernels::fitq_vhead_detail {
namespace {

// Exact rescoring of surviving rows in 8-column slabs: scans 16-row bands (16 coalesced threads/band), routing
// dense bands (>= kBandMmaPairs surviving (r, r+8) pairs) to coalesced mma_s8_m16n8k32 and sparse bands to pair-shared
// DP4A (half_p=0/1 exchange loads via warp shuffle to halve LSU pressure). Matches fitq_plain8_dec_kernel<false>
// bit-for-bit on every surviving row and leaves non-surviving rows untouched.
template <int NB>
__global__ void __launch_bounds__(VRESCORE)
fitq_plain8_vrescore_kernel(const uint8_t* __restrict__ w, const float* __restrict__ s_row, float unit,
                            FitqActBuf act, float* __restrict__ y, int n_out, int ncols,
                            const FitqVheadScratch* __restrict__ vs, const int* __restrict__ col_from) {
    constexpr int N_IN = NB * kHad;
    constexpr int XI = N_IN / 4;
    constexpr size_t kBandBytes = 16u * (size_t) N_IN;
    const int slab_max = ncols < 8 ? ncols : 8;
    extern __shared__ __align__(16) uint8_t smem[];
    int* sx_i = reinterpret_cast<int*>(smem);
    float* ssc = reinterpret_cast<float*>(sx_i + (size_t) slab_max * XI);
    uint2* pair_list = reinterpret_cast<uint2*>(ssc + (size_t) slab_max * NB);
    uint32_t* band_list = reinterpret_cast<uint32_t*>(pair_list + VLIST);
    __shared__ float thr[8];
    __shared__ float warp_acc_lo[VRESCORE / 32][4][8];
    __shared__ float warp_acc_hi[VRESCORE / 32][4][8];
    __shared__ unsigned n_pairs_q;
    __shared__ unsigned n_bands_q;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, t = lane & 3;
    const int sw = lane >> 3, sl = lane & 7, half_p = sl >> 2;
    pdl_wait();
    const int cf = col_from != nullptr ? max(0, *(volatile const int*) col_from) : 0;
    if (cf >= ncols) return;
    const int n_bands = n_out >> 4;
    constexpr int bands_per_step = VRESCORE / 16;
    for (int c0 = (cf / 8) * 8; c0 < ncols; c0 += 8) {
        const int sc = min(8, ncols - c0);
        const int sc_from = max(0, cf - c0);
        const int* a_src = reinterpret_cast<const int*>(act.a + (size_t) c0 * N_IN);
        for (int i = tid; i < sc * XI; i += blockDim.x) sx_i[i] = __ldg(a_src + i);
        const float* sc_src = act.scale + (size_t) c0 * NB;
        for (int i = tid; i < sc * NB; i += blockDim.x) ssc[i] = __ldg(sc_src + i);
        if (tid < sc) thr[tid] = __ldcg(&vs->thr[c0 + tid]);
        if (tid == 0) {
            n_pairs_q = 0u;
            n_bands_q = 0u;
        }
        __syncthreads();
        for (int b0 = blockIdx.x * bands_per_step; b0 < n_bands; b0 += gridDim.x * bands_per_step) {
            const int band = b0 + (tid >> 4);
            const int r_in_b = tid & 15;
            uint32_t row_cm = 0u;
            if (band < n_bands) {
                const int r = (band << 4) + r_in_b;
                for (int cc = sc_from; cc < sc; ++cc) {
                    const float v = __ldcg(y + (size_t) (c0 + cc) * n_out + r);
                    if (v >= thr[cc]) row_cm |= (1u << cc);
                }
            }
            const uint32_t other_cm = __shfl_xor_sync(0xffffffffu, row_cm, 8);
            const uint32_t pair_cm = row_cm | other_cm;
            const bool is_lo = (r_in_b < 8);
            const uint32_t pair_mask = __ballot_sync(0xffffffffu, is_lo && (pair_cm != 0u));
            const int half_shift = (lane & 16);
            const unsigned half_pairs = (pair_mask >> half_shift) & 0x00FFu;
            const int band_npairs = __popc(half_pairs);
            const bool use_band_mma = (band_npairs >= kBandMmaPairs);
            const bool emit_band = (r_in_b == 0) && use_band_mma;
            const bool emit_pair = is_lo && !use_band_mma && (pair_cm != 0u);

            const unsigned b_bits = __ballot_sync(0xffffffffu, emit_band);
            const unsigned p_bits = __ballot_sync(0xffffffffu, emit_pair);
            const unsigned low_mask = (1u << lane) - 1u;
            const int b_tot = __popc(b_bits);
            const int p_tot = __popc(p_bits);
            bool full = false;
            if (b_tot > 0) {
                unsigned b_base = 0u;
                if (lane == 0) b_base = atomicAdd(&n_bands_q, (unsigned) b_tot);
                b_base = __shfl_sync(0xffffffffu, b_base, 0);
                if (b_base + (unsigned) b_tot > (unsigned) (VBLIST - bands_per_step)) full = true;
                if (emit_band) band_list[b_base + (unsigned) __popc(b_bits & low_mask)] = (uint32_t) band;
            }
            if (p_tot > 0) {
                unsigned p_base = 0u;
                if (lane == 0) p_base = atomicAdd(&n_pairs_q, (unsigned) p_tot);
                p_base = __shfl_sync(0xffffffffu, p_base, 0);
                if (p_base + (unsigned) p_tot > (unsigned) (VLIST - bands_per_step * 8)) full = true;
                if (emit_pair) {
                    const uint32_t packed_idx = ((uint32_t) band << 3) | (uint32_t) r_in_b;
                    const uint32_t packed_cm = (other_cm << 8) | row_cm;
                    pair_list[p_base + (unsigned) __popc(p_bits & low_mask)] = make_uint2(packed_idx, packed_cm);
                }
            }
            if (__syncthreads_or(full) || b0 + gridDim.x * bands_per_step >= n_bands) {
                const unsigned nbq = n_bands_q;
                for (unsigned idx = (unsigned) warp; idx < nbq; idx += VRESCORE / 32) {
                    const int b = (int) band_list[idx];
                    const uint8_t* hi3_band = w + (size_t) b * kBandBytes;
                    const uint8_t* lo5_band = hi3_band + (size_t) NB * kHi3BlkBytes;
                    const bool c0_ok = (2 * t + 0 >= sc_from && 2 * t + 0 < sc);
                    const bool c1_ok = (2 * t + 1 >= sc_from && 2 * t + 1 < sc);
                    const bool tok_ok = (gid >= sc_from && gid < sc);
                    static_assert(NB % 4 == 0, "NB must be a multiple of 4");
                    float acc[4][4];
#pragma unroll
                    for (int swi = 0; swi < 4; ++swi)
                        acc[swi][0] = acc[swi][1] = acc[swi][2] = acc[swi][3] = 0.0f;
                    for (int blk0 = 0; blk0 < NB; blk0 += 4) {
#pragma unroll
                        for (int swi = 0; swi < 4; ++swi) {
                            const int blk = blk0 + swi;
                            const uint8_t* h3 = hi3_band + (size_t) blk * kHi3BlkBytes;
                            const uint8_t* l5 = lo5_band + (size_t) blk * kLo5BlkBytes;
                            const uint4 b76 = __ldcs(reinterpret_cast<const uint4*>(h3) + lane);
                            const uint2 b5 = __ldcs(reinterpret_cast<const uint2*>(h3 + kHi3B76Bytes) + lane);
                            const uint4 b41_0 = __ldcs(reinterpret_cast<const uint4*>(l5) + lane);
                            const uint4 b41_1 = __ldcs(reinterpret_cast<const uint4*>(l5 + kLo5B41Bytes) + lane);
                            const uint2 b0w = __ldcs(reinterpret_cast<const uint2*>(l5 + 2 * kLo5B41Bytes) + lane);
                            const uint32_t w76[4] = {b76.x, b76.y, b76.z, b76.w};
                            const uint32_t lo_arr[4] = {b41_0.x, b41_0.z, b41_1.x, b41_1.z};
                            const uint32_t hi_arr[4] = {b41_0.y, b41_0.w, b41_1.y, b41_1.w};
                            int32_t isum[4] = {0, 0, 0, 0};
#pragma unroll
                            for (int p = 0; p < 4; ++p) {
                                const uint32_t w5_4 = ((p < 2 ? b5.x : b5.y) >> ((p & 1) * 4)) & 0x0F0F0F0Fu;
                                const uint32_t w0_4 = ((p < 2 ? b0w.x : b0w.y) >> ((p & 1) * 4)) & 0x0F0F0F0Fu;
                                uint32_t a[4];
                                unpack_exact_a(w76[p], w5_4, lo_arr[p], hi_arr[p], w0_4, a);
                                uint32_t bx0 = 0u, bx1 = 0u;
                                if (tok_ok) {
                                    const int* xp = sx_i + (size_t) gid * XI + blk * 32 + p * 8 + t;
                                    bx0 = (uint32_t) xp[0];
                                    bx1 = (uint32_t) xp[4];
                                }
                                mma_s8_m16n8k32(isum, a, bx0, bx1);
                            }
                            const float s0 = c0_ok ? ssc[(size_t) (2 * t + 0) * NB + blk] : 0.0f;
                            const float s1 = c1_ok ? ssc[(size_t) (2 * t + 1) * NB + blk] : 0.0f;
                            acc[swi][0] = fmaf((float) isum[0], s0, acc[swi][0]);
                            acc[swi][1] = fmaf((float) isum[1], s1, acc[swi][1]);
                            acc[swi][2] = fmaf((float) isum[2], s0, acc[swi][2]);
                            acc[swi][3] = fmaf((float) isum[3], s1, acc[swi][3]);
                        }
                    }
                    const int r_base = b << 4;
                    const float sc_r0 = __ldg(s_row + r_base + gid) * unit;
                    const float sc_r1 = __ldg(s_row + r_base + gid + 8) * unit;
                    if (c0_ok) {
                        const float th0 = thr[2 * t + 0];
                        float* p0 = y + (size_t) (c0 + 2 * t + 0) * n_out + r_base + gid;
                        if (__ldcg(p0) >= th0) {
                            float s = acc[0][0] + acc[1][0];
                            s += acc[2][0];
                            s += acc[3][0];
                            *p0 = sc_r0 * s;
                        }
                        if (__ldcg(p0 + 8) >= th0) {
                            float s = acc[0][2] + acc[1][2];
                            s += acc[2][2];
                            s += acc[3][2];
                            *(p0 + 8) = sc_r1 * s;
                        }
                    }
                    if (c1_ok) {
                        const float th1 = thr[2 * t + 1];
                        float* p1 = y + (size_t) (c0 + 2 * t + 1) * n_out + r_base + gid;
                        if (__ldcg(p1) >= th1) {
                            float s = acc[0][1] + acc[1][1];
                            s += acc[2][1];
                            s += acc[3][1];
                            *p1 = sc_r0 * s;
                        }
                        if (__ldcg(p1 + 8) >= th1) {
                            float s = acc[0][3] + acc[1][3];
                            s += acc[2][3];
                            s += acc[3][3];
                            *(p1 + 8) = sc_r1 * s;
                        }
                    }
                }
                const unsigned npq = n_pairs_q;
                for (unsigned idx = (unsigned) warp; idx < npq; idx += VRESCORE / 32) {
                    const uint2 e = pair_list[idx];
                    const int band_p = (int) (e.x >> 3);
                    const int r_lo_in = (int) (e.x & 7u);
                    const uint32_t cm_lo = e.y & 0xFFu;
                    const uint32_t cm_hi = (e.y >> 8) & 0xFFu;
                    const uint32_t cm_any = cm_lo | cm_hi;
                    const int mma_lane = r_lo_in * 4 + t;
                    const int m_lo = 2 * half_p;
                    const int m_hi = 2 * half_p + 1;
                    const uint8_t* hi3_band = w + (size_t) band_p * kBandBytes;
                    const uint8_t* lo5_band = hi3_band + (size_t) NB * kHi3BlkBytes;
                    if (sl == 0) {
                        uint32_t cm0 = cm_any;
                        while (cm0 != 0u) {
                            const int cc = __ffs((int) cm0) - 1;
                            cm0 &= cm0 - 1u;
                            warp_acc_lo[warp][sw][cc] = 0.0f;
                            warp_acc_hi[warp][sw][cc] = 0.0f;
                        }
                    }
                    constexpr uint32_t M = 0xFFFFFFFFu;
                    for (int blk = sw; blk < NB; blk += 4) {
                        const uint8_t* h3 = hi3_band + (size_t) blk * kHi3BlkBytes;
                        const uint8_t* l5 = lo5_band + (size_t) blk * kLo5BlkBytes;
                        // Split global loads across half_p=0 and half_p=1 and exchange via warp shuffle.
                        uint4 b76, b41_0, b41_1;
                        uint2 b5, b0w;
                        if (half_p == 0) {
                            b76 = __ldcs(reinterpret_cast<const uint4*>(h3) + mma_lane);
                            b5 = __ldcs(reinterpret_cast<const uint2*>(h3 + kHi3B76Bytes) + mma_lane);
                            b41_0 = __ldcs(reinterpret_cast<const uint4*>(l5) + mma_lane);
                            b41_1 = make_uint4(0u, 0u, 0u, 0u);
                            b0w = make_uint2(0u, 0u);
                        } else {
                            b76 = make_uint4(0u, 0u, 0u, 0u);
                            b5 = make_uint2(0u, 0u);
                            b41_0 = make_uint4(0u, 0u, 0u, 0u);
                            b41_1 = __ldcs(reinterpret_cast<const uint4*>(l5 + kLo5B41Bytes) + mma_lane);
                            b0w = __ldcs(reinterpret_cast<const uint2*>(l5 + 2 * kLo5B41Bytes) + mma_lane);
                        }
                        // Unconditional shuffles so every lane participates under mask 0xFFFFFFFF.
                        const uint32_t s_b76_x = __shfl_xor_sync(M, b76.x, 4);
                        const uint32_t s_b76_y = __shfl_xor_sync(M, b76.y, 4);
                        const uint32_t s_b76_z = __shfl_xor_sync(M, b76.z, 4);
                        const uint32_t s_b76_w = __shfl_xor_sync(M, b76.w, 4);
                        const uint32_t s_b5_x = __shfl_xor_sync(M, b5.x, 4);
                        const uint32_t s_b5_y = __shfl_xor_sync(M, b5.y, 4);
                        const uint32_t s_b41_0_x = __shfl_xor_sync(M, b41_0.x, 4);
                        const uint32_t s_b41_0_y = __shfl_xor_sync(M, b41_0.y, 4);
                        const uint32_t s_b41_0_z = __shfl_xor_sync(M, b41_0.z, 4);
                        const uint32_t s_b41_0_w = __shfl_xor_sync(M, b41_0.w, 4);
                        const uint32_t s_b41_1_x = __shfl_xor_sync(M, b41_1.x, 4);
                        const uint32_t s_b41_1_y = __shfl_xor_sync(M, b41_1.y, 4);
                        const uint32_t s_b41_1_z = __shfl_xor_sync(M, b41_1.z, 4);
                        const uint32_t s_b41_1_w = __shfl_xor_sync(M, b41_1.w, 4);
                        const uint32_t s_b0_x = __shfl_xor_sync(M, b0w.x, 4);
                        const uint32_t s_b0_y = __shfl_xor_sync(M, b0w.y, 4);
                        const uint32_t b76_arr[4] = {
                            half_p == 0 ? b76.x : s_b76_x,
                            half_p == 0 ? b76.y : s_b76_y,
                            half_p == 0 ? b76.z : s_b76_z,
                            half_p == 0 ? b76.w : s_b76_w,
                        };
                        const uint2 b5_sh = make_uint2(half_p == 0 ? b5.x : s_b5_x, half_p == 0 ? b5.y : s_b5_y);
                        const uint32_t b41_0_x = half_p == 0 ? b41_0.x : s_b41_0_x;
                        const uint32_t b41_0_y = half_p == 0 ? b41_0.y : s_b41_0_y;
                        const uint32_t b41_0_z = half_p == 0 ? b41_0.z : s_b41_0_z;
                        const uint32_t b41_0_w = half_p == 0 ? b41_0.w : s_b41_0_w;
                        const uint32_t b41_1_x = half_p == 1 ? b41_1.x : s_b41_1_x;
                        const uint32_t b41_1_y = half_p == 1 ? b41_1.y : s_b41_1_y;
                        const uint32_t b41_1_z = half_p == 1 ? b41_1.z : s_b41_1_z;
                        const uint32_t b41_1_w = half_p == 1 ? b41_1.w : s_b41_1_w;
                        const uint2 b0_sh = make_uint2(half_p == 1 ? b0w.x : s_b0_x, half_p == 1 ? b0w.y : s_b0_y);
                        const uint32_t b41_arr[4] = {
                            half_p ? b41_0_y : b41_0_x,
                            half_p ? b41_0_w : b41_0_z,
                            half_p ? b41_1_y : b41_1_x,
                            half_p ? b41_1_w : b41_1_z,
                        };
                        uint32_t w4_lo[4], w4_hi[4];
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const uint32_t b5_p = ((p < 2 ? b5_sh.x : b5_sh.y) >> ((p & 1) * 4)) & 0x0F0F0F0Fu;
                            const uint32_t b0_p = ((p < 2 ? b0_sh.x : b0_sh.y) >> ((p & 1) * 4)) & 0x0F0F0F0Fu;
                            if (cm_lo != 0u) {
                                w4_lo[p] = ((((b76_arr[p] >> (2 * m_lo)) & 0x03030303u) << 6) |
                                            (((b5_p >> m_lo) & 0x01010101u) << 5) |
                                            ((b41_arr[p] & 0x0F0F0F0Fu) << 1) |
                                            ((b0_p >> m_lo) & 0x01010101u)) ^ 0x80808080u;
                            }
                            if (cm_hi != 0u) {
                                w4_hi[p] = ((((b76_arr[p] >> (2 * m_hi)) & 0x03030303u) << 6) |
                                            (((b5_p >> m_hi) & 0x01010101u) << 5) |
                                            (((b41_arr[p] >> 4) & 0x0F0F0F0Fu) << 1) |
                                            ((b0_p >> m_hi) & 0x01010101u)) ^ 0x80808080u;
                            }
                        }
                        uint32_t cm = cm_any;
                        while (cm != 0u) {
                            const int cc = __ffs((int) cm) - 1;
                            cm &= cm - 1u;
                            const int* xp = sx_i + (size_t) cc * XI + blk * 32 + half_p * 4 + t;
                            const int x0 = xp[0], x1 = xp[8], x2 = xp[16], x3 = xp[24];
                            const float sc_b = ssc[(size_t) cc * NB + blk];
                            if ((cm_lo >> cc) & 1u) {
                                int isum = 0;
                                isum = DP4A((int) w4_lo[0], x0, isum);
                                isum = DP4A((int) w4_lo[1], x1, isum);
                                isum = DP4A((int) w4_lo[2], x2, isum);
                                isum = DP4A((int) w4_lo[3], x3, isum);
#pragma unroll
                                for (int o = 4; o; o >>= 1) isum += __shfl_xor_sync(M, isum, o);
                                if (sl == 0) {
                                    warp_acc_lo[warp][sw][cc] =
                                        fmaf((float) isum, sc_b, warp_acc_lo[warp][sw][cc]);
                                }
                            }
                            if ((cm_hi >> cc) & 1u) {
                                int isum = 0;
                                isum = DP4A((int) w4_hi[0], x0, isum);
                                isum = DP4A((int) w4_hi[1], x1, isum);
                                isum = DP4A((int) w4_hi[2], x2, isum);
                                isum = DP4A((int) w4_hi[3], x3, isum);
#pragma unroll
                                for (int o = 4; o; o >>= 1) isum += __shfl_xor_sync(M, isum, o);
                                if (sl == 0) {
                                    warp_acc_hi[warp][sw][cc] =
                                        fmaf((float) isum, sc_b, warp_acc_hi[warp][sw][cc]);
                                }
                            }
                        }
                    }
                    __syncwarp();
                    if (lane == 0) {
                        if (cm_lo != 0u) {
                            const int r_lo = (band_p << 4) + r_lo_in;
                            const float sr = __ldg(s_row + r_lo) * unit;
                            uint32_t cm = cm_lo;
                            while (cm != 0u) {
                                const int cc = __ffs((int) cm) - 1;
                                cm &= cm - 1u;
                                float sum = warp_acc_lo[warp][0][cc] + warp_acc_lo[warp][1][cc];
                                sum += warp_acc_lo[warp][2][cc];
                                sum += warp_acc_lo[warp][3][cc];
                                y[(size_t) (c0 + cc) * n_out + r_lo] = sr * sum;
                            }
                        }
                        if (cm_hi != 0u) {
                            const int r_hi = (band_p << 4) + r_lo_in + 8;
                            const float sr = __ldg(s_row + r_hi) * unit;
                            uint32_t cm = cm_hi;
                            while (cm != 0u) {
                                const int cc = __ffs((int) cm) - 1;
                                cm &= cm - 1u;
                                float sum = warp_acc_hi[warp][0][cc] + warp_acc_hi[warp][1][cc];
                                sum += warp_acc_hi[warp][2][cc];
                                sum += warp_acc_hi[warp][3][cc];
                                y[(size_t) (c0 + cc) * n_out + r_hi] = sr * sum;
                            }
                        }
                    }
                }
                __syncthreads();
                if (tid == 0) {
                    n_pairs_q = 0u;
                    n_bands_q = 0u;
                }
                __syncthreads();
            }
        }
    }
}

template <int NB>
constexpr size_t vrescore_smem(int slab_max) {
    return (size_t) slab_max * ((size_t) NB * kHad + (size_t) NB * sizeof(float)) +
           (size_t) VLIST * sizeof(uint2) + (size_t) VBLIST * sizeof(uint32_t);
}
static_assert(vrescore_smem<40>(8) + 2 * (VRESCORE / 32) * 4 * 8 * sizeof(float) <= 99u * 1024u,
              "max rescore total smem must fit within 99 KiB opt-in limit");

template <int NB>
int vrescore_grid(int dev, int sms, int n_out, int slab_max) {
    static std::atomic<int> grid_max[64][9];
    int gm = grid_max[dev][slab_max].load(std::memory_order_acquire);
    if (gm == 0) {
        int per_sm = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, fitq_plain8_vrescore_kernel<NB>, VRESCORE,
                                                      vrescore_smem<NB>(slab_max));
        gm = (sms > 0 ? sms : 1) * (per_sm > 0 ? per_sm : 1);
        grid_max[dev][slab_max].store(gm, std::memory_order_release);
    }
    const int n_bands = n_out / 16;
    return n_bands < gm ? n_bands : gm;
}

template <int NB>
void vrescore_launch_nb(const uint8_t* w, const float* s_row, float unit, FitqActBuf act, float* y, int n_out,
                        int ncols, const FitqVheadScratch* vs, const int* col_from, cudaStream_t s) {
    static int sms[64] = {};
    static std::atomic<bool> ready[64];
    const int dev = cur_device();
    if (!ready[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(vhead_mutex());
        if (!ready[dev].load(std::memory_order_relaxed)) {
            cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
            const cudaError_t ae = cudaFuncSetAttribute(
                fitq_plain8_vrescore_kernel<NB>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                (int) vrescore_smem<NB>(8));
            if (ae != cudaSuccess) {
                basalt::log::error("basalt", "fitq_plain8_vhead: shared-memory opt-in failed: %s",
                                   cudaGetErrorString(ae));
                std::abort();
            }
            if (sms[dev] <= 0) sms[dev] = 1;
            ready[dev].store(true, std::memory_order_release);
        }
    }
    const int slab_max = ncols < 8 ? ncols : 8;
    const unsigned rgrid = (unsigned) vrescore_grid<NB>(dev, sms[dev], n_out, slab_max);
    launch_pdl(fitq_plain8_vrescore_kernel<NB>, dim3(rgrid), dim3(VRESCORE),
               vrescore_smem<NB>(slab_max), s, w, s_row, unit, act, y, n_out, ncols, vs, col_from);
}

}  // namespace

void fitq_plain8_vrescore_launch(int nb, const uint8_t* w, const float* s_row, float unit, FitqActBuf act, float* y,
                                 int n_out, int ncols, const FitqVheadScratch* vs, const int* col_from,
                                 cudaStream_t s) {
    switch (nb) {
        case 16: vrescore_launch_nb<16>(w, s_row, unit, act, y, n_out, ncols, vs, col_from, s); break;
        case 20: vrescore_launch_nb<20>(w, s_row, unit, act, y, n_out, ncols, vs, col_from, s); break;
        case 32: vrescore_launch_nb<32>(w, s_row, unit, act, y, n_out, ncols, vs, col_from, s); break;
        case 40: vrescore_launch_nb<40>(w, s_row, unit, act, y, n_out, ncols, vs, col_from, s); break;
        default: std::exit(1);
    }
}

}  // namespace basalt::kernels::fitq_vhead_detail
