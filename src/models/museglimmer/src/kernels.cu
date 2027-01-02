#define FNX_HIP 0
#include "qdot.cuh"
#include "kernels.hpp"
#include "iq_tc_verify.cuh"
#include "iq4s.cuh"
#include <cstring>
#include <cstdlib>
#include <mma.h>
#include <type_traits>

#include <cstdio>
#include <stdexcept>
#include <string>

namespace gl {
namespace {
inline void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float wmaxf(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float block_sum(float v, float* sh) {
    v = wsum(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = (blockDim.x + 31) >> 5;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float s = 0.f;
    for (int i = 0; i < nw; ++i) s += sh[i];
    return s;
}
__device__ __forceinline__ float block_max(float v, float* sh) {
    v = wmaxf(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = (blockDim.x + 31) >> 5;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float s = -INFINITY;
    for (int i = 0; i < nw; ++i) s = fmaxf(s, sh[i]);
    return s;
}
}  // namespace

// ------------------------------------------------------------------ q8_1 quantization
__global__ void k_quantize(const float* x, block_q8_1* q, int n, int rows) {
    const int row = blockIdx.y, b = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b >= n / 32 || row >= rows) return;
    const float xi = x[(size_t) row * n + b * 32 + lane];
    const float amax = wmaxf(fabsf(xi)), sum = wsum(xi);
    const float d = amax / 127.0f;
    const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
    block_q8_1& y = q[(size_t) row * (n / 32) + b];
    y.qs[lane] = qv;
    if (lane == 0) y.ds = make_half2(__float2half(d), __float2half(sum));
}
void quantize_q8_1(const float* x, void* q, int ncols, int rows, cudaStream_t s) {
    dim3 grid((ncols / 32 + 7) / 8, rows);
    k_quantize<<<grid, 256, 0, s>>>(x, (block_q8_1*) q, ncols, rows);
    ck(cudaGetLastError(), "quantize_q8_1");
}

// ------------------------------------------------------------------ quantized matvec (q8_1 activations)
template <GgmlType type> constexpr int vdr_of() {
    if constexpr (type == T_Q4_0) return fnx::VDR_Q4_0;
    else if constexpr (type == T_Q5_1) return fnx::VDR_Q5_1;
    else if constexpr (type == T_Q8_0) return fnx::VDR_Q8_0;
    else if constexpr (type == T_Q2_0) return fnx::VDR_Q2_0;
    else if constexpr (type == T_Q2_K) return fnx::VDR_Q2_K;
    else if constexpr (type == T_Q3_K) return fnx::VDR_Q3_K;
    else if constexpr (type == T_Q4_K) return fnx::VDR_Q4_K;
    else if constexpr (type == T_Q5_K) return fnx::VDR_Q5_K;
    else if constexpr (type == T_Q6_K) return fnx::VDR_Q6_K;
    else if constexpr (type == T_IQ4_NL) return fnx::VDR_IQ4_NL;
    else if constexpr (type == T_IQ4_XS) return fnx::VDR_IQ4_XS;
    else if constexpr (type == T_IQ3_S) return fnx::VDR_IQ3_S;
    else if constexpr (type == T_IQ3_XXS) return fnx::VDR_IQ3_XXS;
    else if constexpr (type == T_IQ2_S) return fnx::VDR_IQ2_S;
    else if constexpr (type == T_IQ2_XS) return fnx::VDR_IQ2_XS;
    else if constexpr (type == T_IQ2_XXS) return fnx::VDR_IQ2_XXS;
    else if constexpr (type == T_IQ1_S) return fnx::VDR_IQ1_S;
    else return fnx::VDR_IQ1_M;
}

template <GgmlType type> __device__ __forceinline__ float vdot(const void* v, const block_q8_1* y, int kbx, int iqs) {
    if constexpr (type == T_Q4_0) return fnx::vec_dot_q4_0_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_Q5_1) return fnx::vec_dot_q5_1_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_Q8_0) return fnx::vec_dot_q8_0_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_Q2_0) return fnx::vec_dot_q2_0_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_Q2_K) return fnx::vec_dot_q2_K_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_Q3_K) return fnx::vec_dot_q3_K_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_Q4_K) return fnx::vec_dot_q4_K_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_Q5_K) return fnx::vec_dot_q5_K_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_Q6_K) return fnx::vec_dot_q6_K_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_IQ4_NL) return fnx::vec_dot_iq4_nl_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_IQ4_XS) return fnx::vec_dot_iq4_xs_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_IQ3_S) return fnx::vec_dot_iq3_s_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_IQ3_XXS) return fnx::vec_dot_iq3_xxs_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_IQ2_S) return fnx::vec_dot_iq2_s_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_IQ2_XS) return fnx::vec_dot_iq2_xs_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_IQ2_XXS) return fnx::vec_dot_iq2_xxs_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_IQ1_S) return fnx::vec_dot_iq1_s_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_IQ1_M) return fnx::vec_dot_iq1_m_q8_1(v, y, kbx, iqs);
    else return 0.f;
}

constexpr int MMVQ_THREADS = 128;

template <GgmlType type, int G>
__global__ void __launch_bounds__(MMVQ_THREADS) k_mmvq_dense(const char* __restrict__ w, size_t w_stride,
                                                             size_t row_bytes, int nrows, int ncols,
                                                             const block_q8_1* __restrict__ y, int ystride,
                                                             int T, float* __restrict__ out, int out_stride) {
    constexpr int qk = fnx::qtraits<type>::qk, qi = fnx::qtraits<type>::qi, vdr = vdr_of<type>();
    constexpr int per_block = qi / vdr;
    static_assert(G >= per_block && G % per_block == 0, "G must cover a block");
    constexpr int bpi = G / per_block;
    const int gl = threadIdx.x % G, row = blockIdx.x * (MMVQ_THREADS / G) + threadIdx.x / G;
    const int bpr = ncols / qk;
    const bool live = row < nrows;
    const char* wr = w + (size_t) (live ? row : 0) * w_stride;
    float tmp[kMaxT] = {};
    if (live) {
        for (int kbx = gl / per_block; kbx < bpr; kbx += bpi) {
            const int kby = kbx * (qk / QK8_1);
            const int kqs = vdr * (gl % per_block);
#pragma unroll
            for (int j = 0; j < kMaxT; ++j) {
                if (j >= T) break;
                tmp[j] += vdot<type>(wr, y + (size_t) j * ystride + kby, kbx, kqs);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < kMaxT; ++j) {
        if (j >= T) break;
        float v = tmp[j];
#pragma unroll
        for (int o = G / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (live && gl == 0) out[(size_t) j * out_stride + row] = v;
    }
}

template <GgmlType type, int G>
__global__ void __launch_bounds__(MMVQ_THREADS) k_mmvq_dense_1(const char* __restrict__ w, size_t w_stride,
                                                               int nrows, int ncols, const block_q8_1* __restrict__ y,
                                                               float* __restrict__ out) {
    constexpr int qk = fnx::qtraits<type>::qk, qi = fnx::qtraits<type>::qi, vdr = vdr_of<type>();
    constexpr int per_block = qi / vdr;
    static_assert(G >= per_block && G % per_block == 0, "G must cover a block");
    constexpr int bpi = G / per_block;
    const int gl = threadIdx.x % G, row = blockIdx.x * (MMVQ_THREADS / G) + threadIdx.x / G;
    const int bpr = ncols / qk;
    const bool live = row < nrows;
    const char* wr = w + (size_t) (live ? row : 0) * w_stride;
    float tmp = 0.f;
    if (live) {
        for (int kbx = gl / per_block; kbx < bpr; kbx += bpi) {
            const int kby = kbx * (qk / QK8_1);
            const int kqs = vdr * (gl % per_block);
            tmp += vdot<type>(wr, y + kby, kbx, kqs);
        }
    }
#pragma unroll
    for (int o = G / 2; o; o >>= 1) tmp += __shfl_xor_sync(0xffffffffu, tmp, o);
    if (live && gl == 0) out[row] = tmp;
}

// weight-reusing multi-token dot: the weight block is loaded once per (row, kbx) and dotted with all T activations
template <GgmlType type>
__device__ __forceinline__ void vdot_multi(const char* wr, int kbx, int kqs, const block_q8_1* y, int ystride, int T,
                                           float* tmp) {
    if constexpr (type == T_Q4_K) {
        const block_q4_K* b = (const block_q4_K*) wr + kbx;
        const int bq8_offset = QR4_K * ((kqs / 2) / (QI8_1 / 2));
        const int* q4 = (const int*) (b->qs + 16 * bq8_offset + 4 * ((kqs / 2) % 4));
        int v[2];
        v[0] = q4[0];
        v[1] = q4[4];
        const uint16_t* scales = (const uint16_t*) b->scales;
        const int jj = bq8_offset / 2;
        const int jm = jj & 1;
        const uint32_t s0 = scales[jm + 0];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = (uint32_t) -(int32_t) (jj >= 2);
        uint16_t aux[2];
        aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        const uint8_t* sc = (const uint8_t*) aux;
        const uint8_t* m = sc + 2;
        int u[2 * QR4_K];
        float d8[QR4_K];
        for (int j = 0; j < T; ++j) {
            const block_q8_1* b8 = y + (size_t) j * ystride;
#pragma unroll
            for (int i = 0; i < QR4_K; ++i) {
                const block_q8_1* bq8i = b8 + bq8_offset + i;
                d8[i] = __low2float(bq8i->ds);
                const int* q8 = (const int*) bq8i->qs + ((kqs / 2) % 4);
                u[2 * i + 0] = q8[0];
                u[2 * i + 1] = q8[4];
            }
            tmp[j] += fnx::vec_dot_q4_K_q8_1_impl_vmmq(v, u, sc, m, b->dm, d8);
        }
    } else if constexpr (type == T_Q6_K) {
        const block_q6_K* b = (const block_q6_K*) wr + kbx;
        const int bq8_offset = 2 * QR6_K * (kqs / (QI6_K / 2)) + (kqs % (QI6_K / 2)) / (QI6_K / 4);
        const int scale_offset = (QI6_K / 4) * (kqs / (QI6_K / 2)) + (kqs % (QI6_K / 2)) / (QI6_K / 8);
        const int vh_shift = 2 * ((kqs % (QI6_K / 2)) / (QI6_K / 4));
        const int vl = fnx::get_int_b2(b->ql, kqs);
        const int vh = fnx::get_int_b2(b->qh, (QI6_K / 4) * (kqs / (QI6_K / 2)) + kqs % (QI6_K / 4)) >> vh_shift;
        const int8_t* scales = b->scales + scale_offset;
        int u[QR6_K];
        float d8[QR6_K];
        for (int j = 0; j < T; ++j) {
            const block_q8_1* b8 = y + (size_t) j * ystride;
#pragma unroll
            for (int i = 0; i < QR6_K; ++i) {
                u[i] = fnx::get_int_b4(b8[bq8_offset + 2 * i].qs, kqs % QI8_1);
                d8[i] = __low2float(b8[bq8_offset + 2 * i].ds);
            }
            tmp[j] += fnx::vec_dot_q6_K_q8_1_impl_mmvq(vl, vh, u, scales, b->d, d8);
        }
    } else if constexpr (type == T_Q4_0) {
        const block_q4_0* b = (const block_q4_0*) wr + kbx;
        int v[fnx::VDR_Q4_0], u[2 * fnx::VDR_Q4_0];
#pragma unroll
        for (int i = 0; i < fnx::VDR_Q4_0; ++i) v[i] = fnx::get_int_b2(b->qs, kqs + i);
        for (int j = 0; j < T; ++j) {
            const block_q8_1* b8 = y + (size_t) j * ystride;
#pragma unroll
            for (int i = 0; i < fnx::VDR_Q4_0; ++i) {
                u[2 * i + 0] = fnx::get_int_b4(b8->qs, kqs + i);
                u[2 * i + 1] = fnx::get_int_b4(b8->qs, kqs + i + QI4_0);
            }
            tmp[j] += fnx::vec_dot_q4_0_q8_1_impl<fnx::VDR_Q4_0>(v, u, b->d, b8->ds);
        }
    } else if constexpr (type == T_Q8_0) {
        const block_q8_0* b = (const block_q8_0*) wr + kbx;
        int v[fnx::VDR_Q8_0];
#pragma unroll
        for (int i = 0; i < fnx::VDR_Q8_0; ++i) v[i] = fnx::get_int_b2(b->qs, kqs + i);
        const float d = __half2float(b->d);
        for (int j = 0; j < T; ++j) {
            const block_q8_1* b8 = y + (size_t) j * ystride;
            int sumi = 0;
#pragma unroll
            for (int i = 0; i < fnx::VDR_Q8_0; ++i) sumi = fnx::qd_dp4a(v[i], fnx::get_int_b4(b8->qs, kqs + i), sumi);
            tmp[j] += d * __low2float(b8->ds) * (float) sumi;
        }
    } else if constexpr (type == T_Q2_0) {
        const block_q2_0* b = (const block_q2_0*) wr + kbx;
        const float d2 = __half2float(b->d);
        const int16_t* qs = (const int16_t*) b->qs + kqs * 4;
        int qx[4], qy[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int q = qs[k];
            const int qe = __byte_perm(0x020100FF, 0x020100FF, q >> 0);
            const int qo = __byte_perm(0x020100FF, 0x020100FF, q >> 2);
            qx[k] = __byte_perm(qe, qo, 0x5140);
            qy[k] = __byte_perm(qe, qo, 0x7362);
        }
        for (int j = 0; j < T; ++j) {
            const block_q8_1* b8 = y + (size_t) j * ystride + kqs;
            int sumi = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                sumi = fnx::qd_dp4a(fnx::get_int_b4(b8->qs, k * 2 + 0), qx[k], sumi);
                sumi = fnx::qd_dp4a(fnx::get_int_b4(b8->qs, k * 2 + 1), qy[k], sumi);
            }
            tmp[j] += d2 * __low2float(b8->ds) * (float) sumi;
        }
    } else if constexpr (type == T_Q2_K) {
        const block_q2_K* b = (const block_q2_K*) wr + kbx;
        const int scale_offset = kqs - kqs % QI8_1 + (kqs % QI8_1) / (QI8_1 / 2);
        const int bq8_offset = QR2_K * (kqs / QI8_1);
        const int v = fnx::get_int_b4(b->qs, kqs);
        int vi[QR2_K], sc[QR2_K], mvec[QR2_K];
#pragma unroll
        for (int i = 0; i < QR2_K; ++i) {
            const uint8_t s = b->scales[scale_offset + 2 * i];
            sc[i] = s & 0xF;
            int m = s >> 4;
            m |= m << 8;
            m |= m << 16;
            mvec[i] = m;
            vi[i] = (v >> (2 * i)) & 0x03030303;
        }
        const float2 dm2f = __half22float2(b->dm);
        for (int j = 0; j < T; ++j) {
            const block_q8_1* b8 = y + (size_t) j * ystride;
            float sumf_d = 0.f, sumf_m = 0.f;
#pragma unroll
            for (int i = 0; i < QR2_K; ++i) {
                const int u = fnx::get_int_b4(b8[bq8_offset + i].qs, kqs % QI8_1);
                const float d8 = __low2float(b8[bq8_offset + i].ds);
                sumf_d += d8 * (float) (fnx::qd_dp4a(vi[i], u, 0) * sc[i]);
                sumf_m += d8 * (float) fnx::qd_dp4a(mvec[i], u, 0);
            }
            tmp[j] += dm2f.x * sumf_d - dm2f.y * sumf_m;
        }
    } else if constexpr (type == T_Q3_K) {
        const block_q3_K* b = (const block_q3_K*) wr + kbx;
        const int bq8_offset = QR3_K * (kqs / (QI3_K / 2));
        const int scale_offset = kqs - kqs % QI8_1 + (kqs % QI8_1) / (QI8_1 / 2);
        const int vl = fnx::get_int_b2(b->qs, kqs);
        const int vh = ~fnx::get_int_b2(b->hmask, kqs % (QI3_K / 2)) >> bq8_offset;
        int vi[QR3_K], sc[QR3_K];
#pragma unroll
        for (int i = 0; i < QR3_K; ++i) {
            const int isc = scale_offset + 2 * i;
            const int isc_low = isc % (QK_K / 32);
            const int sc_low = (b->scales[isc_low] >> (4 * (isc / (QK_K / 32)))) & 0xF;
            const int isc_high = isc % (QK_K / 64);
            const int sc_high = ((b->scales[(QK_K / 32) + isc_high] >> (2 * (isc / (QK_K / 64)))) & 3) << 4;
            sc[i] = (sc_low | sc_high) - 32;
            const int vil = (vl >> (2 * i)) & 0x03030303;
            const int vih = ((vh >> i) << 2) & 0x04040404;
            vi[i] = __vsubss4(vil, vih);
        }
        const float d3 = __half2float(b->d);
        for (int j = 0; j < T; ++j) {
            const block_q8_1* b8 = y + (size_t) j * ystride;
            float sumf = 0.f;
#pragma unroll
            for (int i = 0; i < QR3_K; ++i) {
                const int u = fnx::get_int_b4(b8[bq8_offset + i].qs, kqs % QI8_1);
                const float d8 = __low2float(b8[bq8_offset + i].ds);
                sumf += d8 * (float) (fnx::qd_dp4a(vi[i], u, 0) * sc[i]);
            }
            tmp[j] += d3 * sumf;
        }
    } else if constexpr (type == T_IQ4_NL) {
        const block_iq4_nl* b = (const block_iq4_nl*) wr + kbx;
        int2 v[fnx::VDR_Q4_0];
#pragma unroll
        for (int l = 0; l < fnx::VDR_Q4_0; ++l)
            v[l] = fnx::get_int_from_table_16(fnx::get_int_b2(b->qs, kqs + l), kvalues_iq4nl);
        const float d = __half2float(b->d);
        for (int j = 0; j < T; ++j) {
            const block_q8_1* b8 = y + (size_t) j * ystride;
            const int* q8 = (const int*) b8->qs + kqs;
            int sumi = 0;
#pragma unroll
            for (int l = 0; l < fnx::VDR_Q4_0; ++l) {
                sumi = fnx::qd_dp4a(v[l].x, q8[l + 0], sumi);
                sumi = fnx::qd_dp4a(v[l].y, q8[l + 4], sumi);
            }
            tmp[j] += d * __low2float(b8->ds) * (float) sumi;
        }
    } else if constexpr (type == T_IQ4_XS) {
        const block_iq4_xs* b = (const block_iq4_xs*) wr + kbx;
        const uint2 q01 = __ldcs(reinterpret_cast<const uint2*>(b->qs + kqs * 4));
        const uint2 q23 = __ldcs(reinterpret_cast<const uint2*>(b->qs + kqs * 4 + 8));
        const uint32_t qv[4] = {q01.x, q01.y, q23.x, q23.y};
        int2 v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = fnx::get_int_from_table_16((int) qv[k], kvalues_iq4nl);
        const uint16_t* sh_p = reinterpret_cast<const uint16_t*>(b);
        const uint16_t d_h = __ldcs(sh_p + 0);
        const uint16_t sh  = __ldcs(sh_p + 1);
        const uint8_t sl   = __ldcs(reinterpret_cast<const uint8_t*>(b->scales_l) + (kqs >> 3));
        const int ls = ((sl >> (kqs & 0x04)) & 0x0F) | (((sh >> (kqs >> 1)) & 0x03) << 4);
        const float dl = __half2float(__ushort_as_half(d_h)) * (float) (ls - 32);
        for (int j = 0; j < T; ++j) {
            const block_q8_1* b8 = y + (size_t) j * ystride + (kqs >> 2);
            const int* yqs = reinterpret_cast<const int*>(b8->qs);
            int sumi = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                sumi = fnx::qd_dp4a(v[k].x, yqs[k + 0], sumi);
                sumi = fnx::qd_dp4a(v[k].y, yqs[k + 4], sumi);
            }
            tmp[j] += dl * __low2float(b8->ds) * (float) sumi;
        }
    } else if constexpr (type == T_IQ3_S) {
        const block_iq3_s* b = (const block_iq3_s*) wr + kbx;
        const int2 qs_packed = make_int2(fnx::get_int_b2(b->qs, kqs + 0), fnx::get_int_b2(b->qs, kqs + 1));
        const int qh = b->qh[kqs / 2];
        const int signs_packed_32 = fnx::get_int_b2(b->signs, kqs / 2);
        int gl[4], gh[4];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int l0 = 2 * l;
            const uint32_t g0 = __ldg(&iq3s_grid[fnx::qd_packed_byte(qs_packed, l0 + 0) | ((qh << (8 - l0)) & 0x100)]);
            const uint32_t g1 = __ldg(&iq3s_grid[fnx::qd_packed_byte(qs_packed, l0 + 1) | ((qh << (7 - l0)) & 0x100)]);
            const uint32_t sgn = fnx::qd_packed_byte((uint32_t) signs_packed_32, l);
            const int signs0 = __vcmpne4(((sgn & 0x03) << 7) | ((sgn & 0x0C) << 21), 0x00000000);
            const int signs1 = __vcmpne4(((sgn & 0x30) << 3) | ((sgn & 0xC0) << 17), 0x00000000);
            gl[l] = __vsub4((int) g0 ^ signs0, signs0);
            gh[l] = __vsub4((int) g1 ^ signs1, signs1);
        }
        const float dw = __half2float(b->d) * (float) (1 + 2 * ((b->scales[kqs / 4] >> ((kqs << 1) & 0x04)) & 0x0F));
        for (int j = 0; j < T; ++j) {
            const block_q8_1* b8 = y + (size_t) j * ystride + kqs / 2;
            const int* yqs = reinterpret_cast<const int*>(b8->qs);
            int sumi = 0;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                sumi = fnx::qd_dp4a(gl[l], yqs[2 * l + 0], sumi);
                sumi = fnx::qd_dp4a(gh[l], yqs[2 * l + 1], sumi);
            }
            tmp[j] += dw * __low2float(b8->ds) * (float) sumi;
        }
    } else if constexpr (type == T_IQ3_XXS) {
        const block_iq3_xxs* b = (const block_iq3_xxs*) wr + kbx;
        const int2 q3_packed = make_int2(fnx::get_int_b2(b->qs, kqs), fnx::get_int_b2(b->qs, kqs + 1));
        const uint32_t aux32 = fnx::get_int_b2(b->qs, QK_K / 16 + kqs / 2);
        int gl[4], gh[4];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int l0 = 2 * l;
            const uint32_t g0 = __ldg(&iq3xxs_grid[fnx::qd_packed_byte(q3_packed, l0 + 0)]);
            const uint32_t g1 = __ldg(&iq3xxs_grid[fnx::qd_packed_byte(q3_packed, l0 + 1)]);
            const uint32_t signs = fnx::unpack_ksigns(aux32 >> (7 * l));
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            gl[l] = __vsub4((int) g0 ^ signs0, signs0);
            gh[l] = __vsub4((int) g1 ^ signs1, signs1);
        }
        const int ls = aux32 >> 28;
        const float d = __half2float(b->d);
        for (int j = 0; j < T; ++j) {
            const block_q8_1* b8 = y + (size_t) j * ystride + kqs / 2;
            const int* yqs = reinterpret_cast<const int*>(b8->qs);
            int sumi = 0;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                sumi = fnx::qd_dp4a(gl[l], yqs[2 * l + 0], sumi);
                sumi = fnx::qd_dp4a(gh[l], yqs[2 * l + 1], sumi);
            }
            sumi = (ls * sumi + sumi / 2) / 2;
            tmp[j] += d * __low2float(b8->ds) * (float) sumi;
        }
    } else if constexpr (type == T_IQ2_S) {
        const block_iq2_s* b = (const block_iq2_s*) wr + kbx;
        const int qs_packed = fnx::get_int_b2(b->qs, kqs / 2);
        const int qh = b->qh[kqs / 2];
        const int signs_packed_32 = fnx::get_int_b2(b->qs, QK_K / 32 + kqs / 2);
        const int ls0 = b->scales[kqs / 2] & 0x0F;
        const int ls1 = b->scales[kqs / 2] >> 4;
        int gl[4], gh[4];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int l0 = 2 * l;
            const int* grid_pos = (const int*) (iq2s_grid + (fnx::qd_packed_byte((uint32_t) qs_packed, l) | ((qh << (8 - l0)) & 0x300)));
            const uint32_t sgn = fnx::qd_packed_byte((uint32_t) signs_packed_32, l);
            const int signs0 = __vcmpne4(((sgn & 0x03) << 7) | ((sgn & 0x0C) << 21), 0x00000000);
            const int signs1 = __vcmpne4(((sgn & 0x30) << 3) | ((sgn & 0xC0) << 17), 0x00000000);
            gl[l] = __vsub4(__ldg(&grid_pos[0]) ^ signs0, signs0);
            gh[l] = __vsub4(__ldg(&grid_pos[1]) ^ signs1, signs1);
        }
        const float d = __half2float(b->d);
        for (int j = 0; j < T; ++j) {
            const block_q8_1* b8 = y + (size_t) j * ystride + kqs / 2;
            const int* yqs = reinterpret_cast<const int*>(b8->qs);
            int sumi0 = 0, sumi1 = 0;
#pragma unroll
            for (int l = 0; l < 2; ++l) {
                sumi0 = fnx::qd_dp4a(gl[l], yqs[2 * l + 0], sumi0);
                sumi0 = fnx::qd_dp4a(gh[l], yqs[2 * l + 1], sumi0);
            }
#pragma unroll
            for (int l = 2; l < 4; ++l) {
                sumi1 = fnx::qd_dp4a(gl[l], yqs[2 * l + 0], sumi1);
                sumi1 = fnx::qd_dp4a(gh[l], yqs[2 * l + 1], sumi1);
            }
            const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
            tmp[j] += d * __low2float(b8->ds) * (float) sumi;
        }
    } else if constexpr (type == T_IQ2_XS) {
        const block_iq2_xs* b = (const block_iq2_xs*) wr + kbx;
        const int2 q2_packed = make_int2(fnx::get_int_b2(b->qs, kqs + 0), fnx::get_int_b2(b->qs, kqs + 1));
        const int ls0 = b->scales[kqs / 2] & 0x0F;
        const int ls1 = b->scales[kqs / 2] >> 4;
        int gl[4], gh[4];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t q2l = fnx::qd_packed_u16(q2_packed, l);
            const uint2 gp = __ldg((const uint2*) iq2xs_grid + (q2l & 0x1FF));
            const uint32_t signs = fnx::unpack_ksigns(q2l >> 9);
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            gl[l] = __vsub4((int) gp.x ^ signs0, signs0);
            gh[l] = __vsub4((int) gp.y ^ signs1, signs1);
        }
        const float d = __half2float(b->d);
        for (int j = 0; j < T; ++j) {
            const block_q8_1* b8 = y + (size_t) j * ystride + kqs / 2;
            const int* yqs = reinterpret_cast<const int*>(b8->qs);
            int sumi0 = 0, sumi1 = 0;
#pragma unroll
            for (int l = 0; l < 2; ++l) {
                sumi0 = fnx::qd_dp4a(gl[l], yqs[2 * l + 0], sumi0);
                sumi0 = fnx::qd_dp4a(gh[l], yqs[2 * l + 1], sumi0);
            }
#pragma unroll
            for (int l = 2; l < 4; ++l) {
                sumi1 = fnx::qd_dp4a(gl[l], yqs[2 * l + 0], sumi1);
                sumi1 = fnx::qd_dp4a(gh[l], yqs[2 * l + 1], sumi1);
            }
            const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
            tmp[j] += d * __low2float(b8->ds) * (float) sumi;
        }
    } else if constexpr (type == T_IQ2_XXS) {
        const block_iq2_xxs* b = (const block_iq2_xxs*) wr + kbx;
        const int q2 = fnx::get_int_b2(b->qs, kqs);
        const uint32_t aux32 = fnx::get_int_b2(b->qs, kqs + 1);
        int gl[4], gh[4];
#pragma unroll
        for (int k0 = 0; k0 < 4; ++k0) {
            const uint2 gp = __ldg((const uint2*) iq2xxs_grid + fnx::qd_packed_byte((uint32_t) q2, k0));
            const uint32_t signs = fnx::unpack_ksigns(aux32 >> (7 * k0));
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            gl[k0] = __vsub4((int) gp.x ^ signs0, signs0);
            gh[k0] = __vsub4((int) gp.y ^ signs1, signs1);
        }
        const int ls = (aux32 >> 27) | 1;
        const float d = __half2float(b->d);
        for (int j = 0; j < T; ++j) {
            const block_q8_1* b8 = y + (size_t) j * ystride + kqs / 2;
            const int* yqs = reinterpret_cast<const int*>(b8->qs);
            int sumi = 0;
#pragma unroll
            for (int k0 = 0; k0 < 4; ++k0) {
                sumi = fnx::qd_dp4a(gl[k0], yqs[2 * k0 + 0], sumi);
                sumi = fnx::qd_dp4a(gh[k0], yqs[2 * k0 + 1], sumi);
            }
            sumi = sumi * ls / 8;
            tmp[j] += d * __low2float(b8->ds) * (float) sumi;
        }
    } else if constexpr (type == T_IQ1_S) {
        const block_iq1_s* b = (const block_iq1_s*) wr + kbx;
        const int qs_packed = fnx::get_int_b2(b->qs, kqs);
        const int qh = b->qh[kqs];
        int g0[4], g1[4];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int grid = (int) __ldg(&iq1s_grid_gpu[fnx::qd_packed_byte((uint32_t) qs_packed, l) | (((qh >> (3 * l)) & 7) << 8)]);
            g0[l] = (grid >> 0) & 0x0F0F0F0F;
            g1[l] = (grid >> 4) & 0x0F0F0F0F;
        }
        const float d1q = __half2float(b->d) * (((qh >> 11) & 0x0E) + 1);
        const float delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
        for (int j = 0; j < T; ++j) {
            const block_q8_1* b8 = y + (size_t) j * ystride + kqs;
            const int* yqs = reinterpret_cast<const int*>(b8->qs);
            int sumi = 0, sumy = 0;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int u0 = yqs[2 * l + 0], u1 = yqs[2 * l + 1];
                sumi = fnx::qd_dp4a(g0[l], u0, sumi);
                sumi = fnx::qd_dp4a(g1[l], u1, sumi);
                sumy = fnx::qd_dp4a(u0, 0x01010101, sumy);
                sumy = fnx::qd_dp4a(u1, 0x01010101, sumy);
            }
            tmp[j] += d1q * __low2float(b8->ds) * ((float) sumi + delta * (float) sumy);
        }
    } else if constexpr (type == T_IQ1_M) {
        const block_iq1_m* b = (const block_iq1_m*) wr + kbx;
        const int qs_packed = fnx::get_int_b4(b->qs, kqs);
        int g0[4], g1[4];
        float dl_arr[4];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int qhl = b->qh[2 * kqs + l / 2] >> (4 * (l & 1));
            const int grid = (int) __ldg(&iq1s_grid_gpu[fnx::qd_packed_byte((uint32_t) qs_packed, l) | ((qhl & 0x07) << 8)]);
            g0[l] = (grid >> 0) & 0x0F0F0F0F;
            g1[l] = (grid >> 4) & 0x0F0F0F0F;
            dl_arr[l] = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f * IQ1M_DELTA / 0x08);
        }
        const uint16_t* sc = (const uint16_t*) b->scales;
        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        const float d_base = __half2float(scale.f16);
        const int tmp_sc = sc[kqs / 2] >> (6 * (kqs & 1));
        const int sc0 = 2 * ((tmp_sc >> 0) & 0x07) + 1;
        const int sc1 = 2 * ((tmp_sc >> 3) & 0x07) + 1;
        for (int j = 0; j < T; ++j) {
            const block_q8_1* b8 = y + (size_t) j * ystride + kqs;
            const int* yqs = reinterpret_cast<const int*>(b8->qs);
            int sumi0 = 0, sumi1 = 0;
            float sumf0 = 0.f, sumf1 = 0.f;
#pragma unroll
            for (int l = 0; l < 2; ++l) {
                const int u0 = yqs[2 * l + 0], u1 = yqs[2 * l + 1];
                sumi0 = fnx::qd_dp4a(g0[l], u0, sumi0);
                sumi0 = fnx::qd_dp4a(g1[l], u1, sumi0);
                const int sumy = fnx::qd_dp4a(u0, 0x01010101, fnx::qd_dp4a(u1, 0x01010101, 0));
                sumf0 += dl_arr[l] * (float) sumy;
            }
#pragma unroll
            for (int l = 2; l < 4; ++l) {
                const int u0 = yqs[2 * l + 0], u1 = yqs[2 * l + 1];
                sumi1 = fnx::qd_dp4a(g0[l], u0, sumi1);
                sumi1 = fnx::qd_dp4a(g1[l], u1, sumi1);
                const int sumy = fnx::qd_dp4a(u0, 0x01010101, fnx::qd_dp4a(u1, 0x01010101, 0));
                sumf1 += dl_arr[l] * (float) sumy;
            }
            tmp[j] += d_base * __low2float(b8->ds) * (((float) sumi0 + sumf0) * (float) sc0 + ((float) sumi1 + sumf1) * (float) sc1);
        }
    } else {
        for (int j = 0; j < T; ++j)
            tmp[j] += vdot<type>(wr, y + (size_t) j * ystride, kbx, kqs);
    }
}

template <GgmlType type, int G>
__global__ void __launch_bounds__(MMVQ_THREADS) k_mmvq_dense_multi(const char* __restrict__ w, size_t w_stride,
                                                                   int nrows, int ncols, const block_q8_1* __restrict__ y,
                                                                   int ystride, int T, float* __restrict__ out,
                                                                   int out_stride) {
    constexpr int qk = fnx::qtraits<type>::qk, qi = fnx::qtraits<type>::qi, vdr = vdr_of<type>();
    constexpr int per_block = qi / vdr;
    static_assert(G >= per_block && G % per_block == 0, "G must cover a block");
    constexpr int bpi = G / per_block;
    const int gl = threadIdx.x % G, row = blockIdx.x * (MMVQ_THREADS / G) + threadIdx.x / G;
    const int bpr = ncols / qk;
    const bool live = row < nrows;
    const char* wr = w + (size_t) (live ? row : 0) * w_stride;
    float tmp[kMaxT] = {};
    if (live) {
        for (int kbx = gl / per_block; kbx < bpr; kbx += bpi) {
            const int kby = kbx * (qk / QK8_1);
            const int kqs = vdr * (gl % per_block);
            vdot_multi<type>(wr, kbx, kqs, y + (size_t) kby, ystride, T, tmp);
        }
    }
#pragma unroll
    for (int j = 0; j < kMaxT; ++j) {
        if (j >= T) break;
        float v = tmp[j];
#pragma unroll
        for (int o = G / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (live && gl == 0) out[(size_t) j * out_stride + row] = v;
    }
}

// Tiled multi-token GEMV for T>1: one block handles rows_per_block output rows (8 warps, each warp
// loops over its share of rows), activation q8_1 K-tile (2048 values x T tokens) staged once in shared memory.
template <GgmlType type>
__global__ void __launch_bounds__(256) k_mmvq_dense_tiled(const char* __restrict__ w, size_t w_stride, int nrows,
                                                          int ncols, const block_q8_1* __restrict__ y, int ystride,
                                                          int T, float* __restrict__ out, int out_stride,
                                                          int rows_per_block) {
    constexpr int qk = fnx::qtraits<type>::qk, qi = fnx::qtraits<type>::qi, vdr = vdr_of<type>();
    constexpr int per_block = qi / vdr;
    constexpr int bpi = 32 / per_block;
    constexpr int kTileValues = 1024;
    constexpr int kTileQ8 = kTileValues / QK8_1;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * rows_per_block;
    const int row1 = min(nrows, row0 + rows_per_block);
    extern __shared__ __align__(16) unsigned char smem[];
    block_q8_1* sh = (block_q8_1*) smem;
    const int q8_per_row = ncols / QK8_1;
    for (int kt = 0; kt < ncols; kt += kTileValues) {
        const int tile_qb0 = kt / QK8_1;
        const int qb_valid = min(kTileQ8, q8_per_row - tile_qb0);
        const int total = T * qb_valid;
        for (int idx = threadIdx.x; idx < total; idx += 256) {
            const int j = idx / qb_valid, qb = idx % qb_valid;
            block_q8_1& dst = sh[j * kTileQ8 + qb];
            const block_q8_1& src = y[(size_t) j * ystride + tile_qb0 + qb];
            const uint32_t* s32 = (const uint32_t*) &src;
            uint32_t* d32 = (uint32_t*) &dst;
#pragma unroll
            for (int w = 0; w < 9; ++w) d32[w] = s32[w];
        }
        __syncthreads();
        const int wb_tile = min(kTileValues / qk, (ncols - kt) / qk);
        for (int row = row0 + warp; row < row1; row += 8) {
            const char* wr = w + (size_t) row * w_stride;
            float tmp[kMaxT] = {};
            for (int kw = lane / per_block; kw < wb_tile; kw += bpi) {
                const int kbx = kt / qk + kw;
                const int kqs = vdr * (lane % per_block);
                vdot_multi<type>(wr, kbx, kqs, sh + kw * (qk / QK8_1), kTileQ8, T, tmp);
            }
#pragma unroll
            for (int j = 0; j < kMaxT; ++j) {
                if (j >= T) break;
                float v = tmp[j];
#pragma unroll
                for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0) {
                    float* dst = out + (size_t) j * out_stride + row;
                    *dst = (kt == 0) ? v : *dst + v;
                }
            }
        }
        __syncthreads();
    }
}

template <GgmlType type, int G, int TT>
__global__ void __launch_bounds__(MMVQ_THREADS) k_mmvq_dense_multi_t(const char* __restrict__ w, size_t w_stride,
                                                                     int nrows, int ncols,
                                                                     const block_q8_1* __restrict__ y,
                                                                     int ystride, float* __restrict__ out,
                                                                     int out_stride) {
    constexpr int qk = fnx::qtraits<type>::qk, qi = fnx::qtraits<type>::qi, vdr = vdr_of<type>();
    constexpr int per_block = qi / vdr;
    static_assert(G >= per_block && G % per_block == 0, "G must cover a block");
    constexpr int bpi = G / per_block;
    const int gl = threadIdx.x % G, row = blockIdx.x * (MMVQ_THREADS / G) + threadIdx.x / G;
    const int bpr = ncols / qk;
    const bool live = row < nrows;
    const char* wr = w + (size_t) (live ? row : 0) * w_stride;
    float tmp[TT] = {};
    if (live) {
        for (int kbx = gl / per_block; kbx < bpr; kbx += bpi) {
            const int kby = kbx * (qk / QK8_1);
            const int kqs = vdr * (gl % per_block);
            vdot_multi<type>(wr, kbx, kqs, y + (size_t) kby, ystride, TT, tmp);
        }
    }
#pragma unroll
    for (int j = 0; j < TT; ++j) {
        float v = tmp[j];
#pragma unroll
        for (int o = G / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (live && gl == 0) out[(size_t) j * out_stride + row] = v;
    }
}

template <GgmlType type, int G>
void mmvq_multi_launch_g(const QWeight& W, const void* y, int ystride, int T, float* out, int out_stride, cudaStream_t s) {
    constexpr size_t rows_per_block = MMVQ_THREADS / (size_t) G;
    dim3 grid((W.nrows + (int) rows_per_block - 1) / (int) rows_per_block);
    auto launch = [&](auto tt) {
        constexpr int TT = decltype(tt)::value;
        k_mmvq_dense_multi_t<type, G, TT><<<grid, MMVQ_THREADS, 0, s>>>((const char*) W.data, W.row_stride, W.nrows,
                                                                        W.ncols, (const block_q8_1*) y, ystride, out,
                                                                        out_stride);
    };
    switch (T) {
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 7: launch(std::integral_constant<int, 7>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
        default:
            k_mmvq_dense_multi<type, G><<<grid, MMVQ_THREADS, 0, s>>>((const char*) W.data, W.row_stride, W.nrows,
                                                                     W.ncols, (const block_q8_1*) y, ystride, T, out,
                                                                     out_stride);
            break;
    }
}

template <GgmlType type, int G>
void mmvq_launch_g(const QWeight& W, const void* y, int ystride, int T, float* out, int out_stride, cudaStream_t s) {
    constexpr size_t rows_per_block = MMVQ_THREADS / (size_t) G;
    dim3 grid((W.nrows + (int) rows_per_block - 1) / (int) rows_per_block);
    if (T == 1) {
        k_mmvq_dense_1<type, G><<<grid, MMVQ_THREADS, 0, s>>>((const char*) W.data, W.row_stride, W.nrows, W.ncols,
                                                              (const block_q8_1*) y, out);
    } else {
        k_mmvq_dense<type, G><<<grid, MMVQ_THREADS, 0, s>>>((const char*) W.data, W.row_stride, 0, W.nrows, W.ncols,
                                                            (const block_q8_1*) y, ystride, T, out, out_stride);
    }
}

template <GgmlType type>
void mmvq_dense_t(const QWeight& W, const void* y, int ystride, int T, float* out, int out_stride, cudaStream_t s) {
    if constexpr (type == T_IQ3_S || type == T_IQ3_XXS || type == T_Q3_K || type == T_IQ4_XS || type == T_IQ2_S ||
                  type == T_IQ2_XS || type == T_IQ2_XXS || type == T_Q2_K || type == T_Q8_0) {
        if (tc_verify::launch_iq_tc_verify<type>((const char*) W.data, W.row_stride, W.nrows, W.ncols,
                                                 (const block_q8_1*) y, ystride, T, out, out_stride, s)) {
            ck(cudaGetLastError(), "mmvq_dense_tc");
            return;
        }
    }
    constexpr int qk = fnx::qtraits<type>::qk, qi = fnx::qtraits<type>::qi, vdr = vdr_of<type>();
    constexpr int per_block = qi / vdr;
    constexpr bool can_multi = (type != T_Q5_K && type != T_Q5_1);
    const int lanes = (W.ncols / qk) * per_block;
    int G = per_block;
    while (G < lanes && G < 32) G *= 2;
    if (T > 1 && T <= 16 && can_multi && G == 32) {
        if constexpr (type == T_Q4_K || type == T_Q6_K || type == T_Q4_0) {
            int rb = 8;
            while (rb < 64 && W.nrows / (rb * 2) >= 32) rb *= 2;
            dim3 grid((W.nrows + rb - 1) / rb);
            const int sh_bytes = T * 32 * (int) sizeof(block_q8_1);
            k_mmvq_dense_tiled<type><<<grid, 256, sh_bytes, s>>>((const char*) W.data, W.row_stride, W.nrows, W.ncols,
                                                                 (const block_q8_1*) y, ystride, T, out, out_stride, rb);
        } else {
            mmvq_multi_launch_g<type, 32>(W, y, ystride, T, out, out_stride, s);
        }
        ck(cudaGetLastError(), "mmvq_dense");
        return;
    }
    if constexpr (per_block <= 2) { if (G == 2) { mmvq_launch_g<type, 2>(W, y, ystride, T, out, out_stride, s); ck(cudaGetLastError(), "mmvq_dense"); return; } }
    if constexpr (per_block <= 4) { if (G == 4) { mmvq_launch_g<type, 4>(W, y, ystride, T, out, out_stride, s); ck(cudaGetLastError(), "mmvq_dense"); return; } }
    if constexpr (per_block <= 8) { if (G == 8) { mmvq_launch_g<type, 8>(W, y, ystride, T, out, out_stride, s); ck(cudaGetLastError(), "mmvq_dense"); return; } }
    if constexpr (per_block <= 16) { if (G == 16) { mmvq_launch_g<type, 16>(W, y, ystride, T, out, out_stride, s); ck(cudaGetLastError(), "mmvq_dense"); return; } }
    mmvq_launch_g<type, 32>(W, y, ystride, T, out, out_stride, s);
    ck(cudaGetLastError(), "mmvq_dense");
}

// A BF16 matrix (the drafter's selector hidden and convolution projections as the release stores them) times q8_1
// activation rows: 4 warps/CTA (128 threads), R output rows per warp (R=2 shares activation loads across 2 rows
// for wide windows T>=5 while keeping exact per-row arithmetic), walking 8 q8_1 blocks (256 columns) per iteration.
template <int T, int R = 1>
__global__ void __launch_bounds__(128) k_mmvq_dense_bf16(const uint16_t* __restrict__ w, int nrows, int ncols,
                                                          const block_q8_1* __restrict__ y, int ystride,
                                                          float* __restrict__ out, int out_stride) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const int row0 = (blockIdx.x * nw + warp) * R;
    if (row0 >= nrows) return;
    const int nb = ncols >> 5;
    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;
    if ((ncols & 255) == 0 && ((reinterpret_cast<uintptr_t>(w)) & 15) == 0) {
        const int b_off = lane >> 2;
        const int sub = lane & 3;
        for (int b0 = 0; b0 < nb; b0 += 8) {
            const int b = b0 + b_off;
            int lo[T], hi[T];
            float d[T];
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const block_q8_1* yb = y + (size_t) t * ystride + b;
                d[t] = __half2float(__low2half(yb->ds));
                const int* qp = reinterpret_cast<const int*>(&yb->qs[sub * 8]);
                lo[t] = __ldg(qp);
                hi[t] = __ldg(qp + 1);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int row = row0 + r;
                if (row >= nrows) break;
                const uint4 w8 = __ldg(reinterpret_cast<const uint4*>(w + (size_t) row * ncols + b * 32 + sub * 8));
                const float w0 = __uint_as_float((w8.x & 0xFFFFu) << 16);
                const float w1 = __uint_as_float(w8.x & 0xFFFF0000u);
                const float w2 = __uint_as_float((w8.y & 0xFFFFu) << 16);
                const float w3 = __uint_as_float(w8.y & 0xFFFF0000u);
                const float w4 = __uint_as_float((w8.z & 0xFFFFu) << 16);
                const float w5 = __uint_as_float(w8.z & 0xFFFF0000u);
                const float w6 = __uint_as_float((w8.w & 0xFFFFu) << 16);
                const float w7 = __uint_as_float(w8.w & 0xFFFF0000u);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    acc[r][t] += d[t] * (w0 * (float) (int8_t) (lo[t] & 0xFF)
                                       + w1 * (float) (int8_t) ((lo[t] >> 8) & 0xFF)
                                       + w2 * (float) (int8_t) ((lo[t] >> 16) & 0xFF)
                                       + w3 * (float) (int8_t) (lo[t] >> 24)
                                       + w4 * (float) (int8_t) (hi[t] & 0xFF)
                                       + w5 * (float) (int8_t) ((hi[t] >> 8) & 0xFF)
                                       + w6 * (float) (int8_t) ((hi[t] >> 16) & 0xFF)
                                       + w7 * (float) (int8_t) (hi[t] >> 24));
                }
            }
        }
    } else {
        for (int b = 0; b < nb; ++b) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int row = row0 + r;
                if (row >= nrows) break;
                const float wv = __uint_as_float((uint32_t) w[(size_t) row * ncols + b * 32 + lane] << 16);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const block_q8_1* yb = y + (size_t) t * ystride + b;
                    acc[r][t] += wv * (__half2float(yb->ds.x) * (float) yb->qs[lane]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        if (row >= nrows) break;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) out[(size_t) t * out_stride + row] = v;
        }
    }
}
void mmvq_dense_bf16(const QWeight& W, const void* y, int ystride, int T, float* out, int out_stride, cudaStream_t s) {
    if (T <= 0 || T > kMaxT) throw std::runtime_error("mmvq_dense_bf16: bad T");
    const int rpw = (T >= 5 && W.nrows >= 512) ? 2 : 1;
    const int blocks = (W.nrows + 4 * rpw - 1) / (4 * rpw);
#define MMVQ_BF16_LAUNCH(TT) \
    do { \
        if (rpw == 2) k_mmvq_dense_bf16<TT, 2><<<blocks, 128, 0, s>>>((const uint16_t*) W.data, W.nrows, W.ncols, (const block_q8_1*) y, ystride, out, out_stride); \
        else k_mmvq_dense_bf16<TT, 1><<<blocks, 128, 0, s>>>((const uint16_t*) W.data, W.nrows, W.ncols, (const block_q8_1*) y, ystride, out, out_stride); \
    } while (0)
    switch (T) {
        case 1: MMVQ_BF16_LAUNCH(1); break;   case 2: MMVQ_BF16_LAUNCH(2); break;
        case 3: MMVQ_BF16_LAUNCH(3); break;   case 4: MMVQ_BF16_LAUNCH(4); break;
        case 5: MMVQ_BF16_LAUNCH(5); break;   case 6: MMVQ_BF16_LAUNCH(6); break;
        case 7: MMVQ_BF16_LAUNCH(7); break;   case 8: MMVQ_BF16_LAUNCH(8); break;
        case 9: MMVQ_BF16_LAUNCH(9); break;   case 10: MMVQ_BF16_LAUNCH(10); break;
        case 11: MMVQ_BF16_LAUNCH(11); break; case 12: MMVQ_BF16_LAUNCH(12); break;
        case 13: MMVQ_BF16_LAUNCH(13); break; case 14: MMVQ_BF16_LAUNCH(14); break;
        case 15: MMVQ_BF16_LAUNCH(15); break; default: MMVQ_BF16_LAUNCH(16); break;
    }
#undef MMVQ_BF16_LAUNCH
    ck(cudaGetLastError(), "mmvq_dense_bf16");
}

void mmvq_dense(const QWeight& W, const void* y, int ystride, int T, float* out, int out_stride, cudaStream_t s) {
    if (T > kMaxT) throw std::runtime_error("mmvq_dense: T > 16");
    if (W.nv.codes) { nvf4_gemv(W.nv, W.nrows, W.ncols, y, out, out_stride, T, s); return; }
    if (W.iq4s.q) { iq4s_gemv(W.iq4s, W.nrows, W.ncols, y, out, out_stride, T, s); return; }
    if (W.q6s.ql) { q6s_gemv(W.q6s, W.nrows, W.ncols, y, out, out_stride, T, s); return; }
    if (W.q8s.q) { q8s_gemv(W.q8s, W.nrows, W.ncols, y, out, out_stride, T, s); return; }
    if (W.ks.q) { q4ks_gemv(W.ks, W.nrows, W.ncols, y, out, out_stride, T, s); return; }
    if (W.type == T_BF16) { mmvq_dense_bf16(W, y, ystride, T, out, out_stride, s); return; }
    switch (W.type) {
        case T_Q4_0: mmvq_dense_t<T_Q4_0>(W, y, ystride, T, out, out_stride, s); break;
        case T_Q2_0: mmvq_dense_t<T_Q2_0>(W, y, ystride, T, out, out_stride, s); break;
        case T_Q2_K: mmvq_dense_t<T_Q2_K>(W, y, ystride, T, out, out_stride, s); break;
        case T_Q3_K: mmvq_dense_t<T_Q3_K>(W, y, ystride, T, out, out_stride, s); break;
        case T_Q4_K: mmvq_dense_t<T_Q4_K>(W, y, ystride, T, out, out_stride, s); break;
        case T_Q5_K: mmvq_dense_t<T_Q5_K>(W, y, ystride, T, out, out_stride, s); break;
        case T_Q6_K: mmvq_dense_t<T_Q6_K>(W, y, ystride, T, out, out_stride, s); break;
        case T_Q8_0: mmvq_dense_t<T_Q8_0>(W, y, ystride, T, out, out_stride, s); break;
        case T_IQ4_NL: mmvq_dense_t<T_IQ4_NL>(W, y, ystride, T, out, out_stride, s); break;
        case T_IQ4_XS: mmvq_dense_t<T_IQ4_XS>(W, y, ystride, T, out, out_stride, s); break;
        case T_IQ3_S: mmvq_dense_t<T_IQ3_S>(W, y, ystride, T, out, out_stride, s); break;
        case T_IQ3_XXS: mmvq_dense_t<T_IQ3_XXS>(W, y, ystride, T, out, out_stride, s); break;
        case T_IQ2_S: mmvq_dense_t<T_IQ2_S>(W, y, ystride, T, out, out_stride, s); break;
        case T_IQ2_XS: mmvq_dense_t<T_IQ2_XS>(W, y, ystride, T, out, out_stride, s); break;
        case T_IQ2_XXS: mmvq_dense_t<T_IQ2_XXS>(W, y, ystride, T, out, out_stride, s); break;
        case T_IQ1_S: mmvq_dense_t<T_IQ1_S>(W, y, ystride, T, out, out_stride, s); break;
        case T_IQ1_M: mmvq_dense_t<T_IQ1_M>(W, y, ystride, T, out, out_stride, s); break;
        default: throw std::runtime_error("mmvq_dense: weight type " + std::to_string(W.type) + " not handled");
    }
}

// ------------------------------------------------------------------ dequantization helpers
__device__ __forceinline__ void q4k_scale_min(const uint8_t* sc, int j, float& d, float& m) {
    if (j < 4) { d = (float) (sc[j] & 63); m = (float) (sc[j + 4] & 63); }
    else { d = (float) ((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4)); m = (float) ((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)); }
}
__device__ __forceinline__ float dequant_at(const uint8_t* row, uint32_t type, int idx) {
    if (type == T_Q4_K) {
        const block_q4_K* b = (const block_q4_K*) row + idx / 256;
        const int within = idx % 256, sub = within / 32;
        const int g = within / 64, rem = within % 64;
        const int byte = g * 32 + (rem % 32);
        const int shift = (rem / 32) * 4;
        float sc, mn;
        q4k_scale_min(b->scales, sub, sc, mn);
        const float q = (float) ((b->qs[byte] >> shift) & 0xF);
        const float d = __half2float(__low2half(b->dm));
        const float dmin = __half2float(__high2half(b->dm));
        return d * sc * q - dmin * mn;
    } else if (type == T_Q6_K) {
        const block_q6_K* b = (const block_q6_K*) row + idx / 256;
        const int within = idx % 256, sb = within / 16, p = within % 16;
        const int r = sb / 2, col = (sb % 2) * 16 + p;
        const int g = r / 4, sq = (r / 2) % 2, half = r % 2;
        const int qlb = b->ql[g * 64 + half * 32 + col];
        const int qhb = b->qh[g * 32 + col];
        const int lo = (qlb >> (4 * sq)) & 0xF;
        const int hi = (qhb >> (2 * (r % 4))) & 3;
        const int q = (lo | (hi << 4)) - 32;
        const int sc = (int8_t) b->scales[sb];
        return __half2float(b->d) * (float) sc * (float) q;
    } else if (type == T_Q4_0) {
        const block_q4_0* b = (const block_q4_0*) row + idx / 32;
        const int within = idx % 32;
        const uint8_t byte = b->qs[within % 16];
        const int nib = within < 16 ? (byte & 0xF) : (byte >> 4);
        return __half2float(b->d) * (float) (nib - 8);
    } else if (type == T_F32) {
        return ((const float*) row)[idx];
    } else if (type == T_F16) {
        return __half2float(((const __half*) row)[idx]);
    } else if (type == T_BF16) {
        const uint32_t u = ((const uint16_t*) row)[idx];
        return __uint_as_float(u << 16);
    }
    return 0.f;
}

__global__ void k_dequant_rows(const uint8_t* table, uint32_t type, size_t row_stride, int ncols, const int* ids,
                               int nids, float* out) {
    const int row = blockIdx.x;
    if (row >= nids) return;
    const int id = ids[row];
    const uint8_t* base = table + (size_t) id * row_stride;
    float* o = out + (size_t) row * ncols;
    for (int i = threadIdx.x; i < ncols; i += blockDim.x) o[i] = dequant_at(base, type, i);
}
void dequant_rows(const void* table, uint32_t type, size_t row_stride, int ncols, const int* ids, int nids, float* out,
                  cudaStream_t s) {
    if (nids <= 0) return;
    k_dequant_rows<<<nids, 256, 0, s>>>((const uint8_t*) table, type, row_stride, ncols, ids, nids, out);
    ck(cudaGetLastError(), "dequant_rows");
}

// ------------------------------------------------------------------ norms / activations
__global__ void k_rmsnorm_rows(float* x, int n, const float* __restrict__ w, float eps, int centered) {
    const int row = blockIdx.x;
    float* xr = x + (size_t) row * n;
    __shared__ float sh[32];
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = xr[i]; ss += v * v; }
    const float inv = rsqrtf(block_sum(ss, sh) / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float f = 1.0f;
        if (w) f = centered ? (1.0f + w[i]) : w[i];
        xr[i] = xr[i] * inv * f;
    }
}
void rmsnorm_rows(float* x, int rows, int n, const float* weight, float eps, bool centered, cudaStream_t s) {
    k_rmsnorm_rows<<<rows, 256, 0, s>>>(x, n, weight, eps, centered ? 1 : 0);
    ck(cudaGetLastError(), "rmsnorm_rows");
}

__global__ void k_rmsnorm_heads(float* x, int nheads, int hd, const float* __restrict__ w, float post_scale,
                                float eps) {
    const int m = blockIdx.x;   // (token * nheads + head)
    float* xr = x + (size_t) m * hd;
    __shared__ float sh[8];
    float ss = 0.f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) { const float v = xr[i]; ss += v * v; }
    const float inv = rsqrtf(block_sum(ss, sh) / (float) hd + eps);
    for (int i = threadIdx.x; i < hd; i += blockDim.x) xr[i] = xr[i] * inv * (w ? w[i] : 1.0f) * post_scale;
}
void rmsnorm_heads(float* x, int rows, int nheads, int hd, const float* weight, float post_scale, float eps,
                   cudaStream_t s) {
    k_rmsnorm_heads<<<rows * nheads, 128, 0, s>>>(x, nheads, hd, weight, post_scale, eps);
    ck(cudaGetLastError(), "rmsnorm_heads");
}

template <bool NEOX>
__global__ void k_rope_rows(float* x, int nheads, int hd, const float* __restrict__ inv_freq, int pos0,
                            const int* __restrict__ pos0p) {
    const int row = blockIdx.x;   // one block per token row
    const int p0 = pos0p ? *pos0p : pos0;
    const int n = nheads * hd;
    float* xr = x + (size_t) row * n;
    const int pos = p0 + row;
    for (int h = 0; h < nheads; ++h) {
        float* v = xr + h * hd;
        for (int i = threadIdx.x; i < hd / 2; i += blockDim.x) {
            const float theta = (float) pos * inv_freq[i];
            float s, c;
            sincosf(theta, &s, &c);
            if constexpr (NEOX) {
                const float a = v[i], b = v[i + hd / 2];
                v[i] = a * c - b * s;
                v[i + hd / 2] = b * c + a * s;
            } else {
                const float a = v[2 * i], b = v[2 * i + 1];
                v[2 * i] = a * c - b * s;
                v[2 * i + 1] = b * c + a * s;
            }
        }
    }
}
void rope_rows(float* x, int rows, int nheads, int hd, const float* inv_freq, int pos0, cudaStream_t s, bool neox,
               const int* pos0p) {
    if (neox) k_rope_rows<true><<<rows, 64, 0, s>>>(x, nheads, hd, inv_freq, pos0, pos0p);
    else k_rope_rows<false><<<rows, 64, 0, s>>>(x, nheads, hd, inv_freq, pos0, pos0p);
    ck(cudaGetLastError(), "rope_rows");
}

__global__ void k_add_rows(float* dst, const float* src, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] += src[i];
}
void add_rows(float* dst, const float* src, int rows, int n, cudaStream_t s) {
    const int total = rows * n;
    int blocks = (total + 255) / 256; if (blocks > 4096) blocks = 4096;
    k_add_rows<<<blocks, 256, 0, s>>>(dst, src, total);
    ck(cudaGetLastError(), "add_rows");
}

__global__ void k_swiglu(const float* g, const float* u, float* out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float x = g[i];
        out[i] = (x / (1.0f + expf(-x))) * u[i];
    }
}
void swiglu_rows(const float* gate, const float* up, float* out, int rows, int n, cudaStream_t s) {
    const int total = rows * n;
    int blocks = (total + 255) / 256; if (blocks > 4096) blocks = 4096;
    k_swiglu<<<blocks, 256, 0, s>>>(gate, up, out, total);
    ck(cudaGetLastError(), "swiglu_rows");
}

__global__ void k_attn_gate(float* o, const float* g, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        o[i] *= 1.0f / (1.0f + expf(-g[i]));
}
void attn_gate_rows(float* o, const float* gate, int rows, int nhead, int hd, cudaStream_t s) {
    const int total = rows * nhead * hd;
    int blocks = (total + 255) / 256; if (blocks > 4096) blocks = 4096;
    k_attn_gate<<<blocks, 256, 0, s>>>(o, gate, total);
    ck(cudaGetLastError(), "attn_gate_rows");
}

// ------------------------------------------------------------------ attention softmax with causal/window mask
__global__ void k_attn_softmax(float* scores, __half* probs, int nhead, int rows, int nkeys, int key_start, int pos0, int window) {
    const int m = blockIdx.x;   // row = token*nhead + head
    const int t = m / nhead;
    const int qpos = pos0 + t;
    int lo = 0;
    if (window > 0) lo = qpos - window + 1;
    if (lo < 0) lo = 0;
    int jlo = lo - key_start;
    if (jlo < 0) jlo = 0;
    int jhi = qpos - key_start + 1;
    if (jhi > nkeys) jhi = nkeys;
    float* row = scores + (size_t) m * nkeys;
    __shared__ float sh[32];
    if (jlo >= jhi) {
        __half* prow = probs + (size_t) m * nkeys;
        for (int j = threadIdx.x; j < nkeys; j += blockDim.x) prow[j] = __float2half(0.f);
        return;
    }
    float mx = -INFINITY;
    for (int j = jlo + threadIdx.x; j < jhi; j += blockDim.x) mx = fmaxf(mx, row[j]);
    mx = block_max(mx, sh);
    float sum = 0.f;
    for (int j = jlo + threadIdx.x; j < jhi; j += blockDim.x) {
        const float e = expf(row[j] - mx);
        row[j] = e;
        sum += e;
    }
    sum = block_sum(sum, sh);
    const float inv = sum > 0.f ? 1.0f / sum : 0.f;
    __half* prow = probs + (size_t) m * nkeys;
    for (int j = threadIdx.x; j < nkeys; j += blockDim.x) {
        if (j < jlo || j >= jhi) prow[j] = __float2half(0.f);
        else prow[j] = __float2half(row[j] * inv);
    }
}
void attn_softmax(float* scores, __half* probs, int nhead, int rows, int nkeys, int key_start, int pos0, int window,
                  cudaStream_t s) {
    k_attn_softmax<<<rows * nhead, 256, 0, s>>>(scores, probs, nhead, rows, nkeys, key_start, pos0, window);
    ck(cudaGetLastError(), "attn_softmax");
}


// ------------------------------------------------------------------ drafter helpers
__global__ void k_attn_softmax_noncausal(float* scores, int group, int nkeys, int key_start, int pos0, int window) {
    const int m = blockIdx.x;
    const int t = m / group;
    const int qpos = pos0 + t;
    int jlo = qpos - window + 1 - key_start;
    if (jlo < 0) jlo = 0;
    const int jhi = nkeys;
    float* row = scores + (size_t) m * nkeys;
    __shared__ float sh[32];
    if (jlo >= jhi) {
        for (int j = threadIdx.x; j < nkeys; j += blockDim.x) row[j] = 0.f;
        return;
    }
    float mx = -INFINITY;
    for (int j = jlo + threadIdx.x; j < jhi; j += blockDim.x) mx = fmaxf(mx, row[j]);
    mx = block_max(mx, sh);
    float sum = 0.f;
    for (int j = jlo + threadIdx.x; j < jhi; j += blockDim.x) {
        const float e = expf(row[j] - mx);
        row[j] = e;
        sum += e;
    }
    sum = block_sum(sum, sh);
    const float inv = sum > 0.f ? 1.0f / sum : 0.f;
    for (int j = threadIdx.x; j < nkeys; j += blockDim.x) {
        if (j < jlo || j >= jhi) row[j] = 0.f;
        else row[j] *= inv;
    }
}
void attn_softmax_noncausal(float* scores, int group, int rows, int nkeys, int key_start, int pos0, int window,
                            cudaStream_t s) {
    k_attn_softmax_noncausal<<<rows * group, 256, 0, s>>>(scores, group, nkeys, key_start, pos0, window);
    ck(cudaGetLastError(), "attn_softmax_noncausal");
}

__global__ void k_dyn_conv2_pre(const float* __restrict__ x, const float* __restrict__ dyn, int ld_dyn,
                                const float* __restrict__ base, float* __restrict__ out, int T, int H, int group) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * H) return;
    const int t = idx / H, c = idx % H, groups = H / group;
    const float* dr = dyn + (size_t) t * ld_dyn;
    float acc = (base[c] + dr[c / group]) * x[idx];
    if (t > 0) acc += (base[H + c] + dr[groups + c / group]) * x[idx - H];
    out[idx] = acc;
}
void dyn_conv2_pre(const float* x, const float* dyn, int ld_dyn, const float* base, float* out, int T, int H, int group,
                   cudaStream_t s) {
    const int total = T * H;
    int blocks = (total + 255) / 256;
    k_dyn_conv2_pre<<<blocks, 256, 0, s>>>(x, dyn, ld_dyn, base, out, T, H, group);
    ck(cudaGetLastError(), "dyn_conv2_pre");
}

// Fused dyn_conv2_pre + quantize_q8_1: computes d_xt_ (needed on P2P rank 1 for drafter MLP TP2) and q8_1
// for rank 0 in one launch, eliminating one HBM write+read pass over d_xt_ per conv layer.
__global__ void k_dyn_conv2_pre_quant(const float* __restrict__ x, const float* __restrict__ dyn, int ld_dyn,
                                      const float* __restrict__ base, float* __restrict__ out,
                                      block_q8_1* __restrict__ q, int T, int H, int group) {
    const int row = blockIdx.y;
    const int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int nb = H >> 5;
    if (row >= T || b >= nb) return;
    const int c = b * 32 + lane;
    const int idx = row * H + c;
    const int groups = H / group;
    const float* dr = dyn + (size_t) row * ld_dyn;
    float xi = (base[c] + dr[c / group]) * x[idx];
    if (row > 0) xi += (base[H + c] + dr[groups + c / group]) * x[idx - H];
    if (out) out[idx] = xi;
    const float amax = wmaxf(fabsf(xi)), sum = wsum(xi);
    const float d = amax / 127.0f;
    block_q8_1& qb = q[(size_t) row * nb + b];
    qb.qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
    if (lane == 0) qb.ds = make_half2(__float2half(d), __float2half(sum));
}
void dyn_conv2_pre_quant_q8_1(const float* x, const float* dyn, int ld_dyn, const float* base, float* out, void* q8,
                              int T, int H, int group, cudaStream_t s) {
    if ((H % 32) != 0) {
        dyn_conv2_pre(x, dyn, ld_dyn, base, out, T, H, group, s);
        quantize_q8_1(out, q8, H, T, s);
        return;
    }
    dim3 grid((H / 32 + 7) / 8, T);
    k_dyn_conv2_pre_quant<<<grid, 256, 0, s>>>(x, dyn, ld_dyn, base, out, (block_q8_1*) q8, T, H, group);
    ck(cudaGetLastError(), "dyn_conv2_pre_quant_q8_1");
}

__global__ void k_dyn_conv2_add_post(float* __restrict__ x, const float* __restrict__ tmp, const float* __restrict__ tmp2,
                                     const float* __restrict__ dyn, int ld_dyn, const float* __restrict__ base_post,
                                     int T, int H, int group) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * H) return;
    const int t = idx / H, c = idx % H, groups = H / group;
    const float* dr = dyn + (size_t) t * ld_dyn;
    const float v0 = tmp2 ? (tmp[idx] + tmp2[idx]) : tmp[idx];
    float acc = (base_post[c] + dr[2 * groups + c / group]) * v0;
    if (t > 0) {
        const float v1 = tmp2 ? (tmp[idx - H] + tmp2[idx - H]) : tmp[idx - H];
        acc += (base_post[H + c] + dr[3 * groups + c / group]) * v1;
    }
    x[idx] += acc;
}
void dyn_conv2_add_post(float* x, const float* tmp, const float* dyn, int ld_dyn, const float* base_post, int T, int H,
                        int group, cudaStream_t s, const float* tmp2) {
    const int total = T * H;
    int blocks = (total + 255) / 256;
    k_dyn_conv2_add_post<<<blocks, 256, 0, s>>>(x, tmp, tmp2, dyn, ld_dyn, base_post, T, H, group);
    ck(cudaGetLastError(), "dyn_conv2_add_post");
}

__global__ void k_pack_q_heads(const float* __restrict__ q, float* __restrict__ dst, int rows, int nhead, int group,
                               int kh, int hd) {
    const int total = rows * group * hd;
    for (int m = blockIdx.x * blockDim.x + threadIdx.x; m < total; m += gridDim.x * blockDim.x) {
        const int t = m / (group * hd), r = m % (group * hd), j = r / hd, d = r % hd;
        dst[(size_t) (t * group + j) * hd + d] = q[(size_t) (t * nhead + kh * group + j) * hd + d];
    }
}
void pack_q_heads(const float* q, float* dst, int rows, int nhead, int group, int kh, int hd, cudaStream_t s) {
    const int total = rows * group * hd;
    int blocks = (total + 255) / 256;
    k_pack_q_heads<<<blocks, 256, 0, s>>>(q, dst, rows, nhead, group, kh, hd);
    ck(cudaGetLastError(), "pack_q_heads");
}

__global__ void k_unpack_q_heads(const float* __restrict__ src, float* __restrict__ q, int rows, int nhead, int group,
                                 int kh, int hd) {
    const int total = rows * group * hd;
    for (int m = blockIdx.x * blockDim.x + threadIdx.x; m < total; m += gridDim.x * blockDim.x) {
        const int t = m / (group * hd), r = m % (group * hd), j = r / hd, d = r % hd;
        q[(size_t) (t * nhead + kh * group + j) * hd + d] = src[(size_t) (t * group + j) * hd + d];
    }
}
void unpack_q_heads(const float* src, float* q, int rows, int nhead, int group, int kh, int hd, cudaStream_t s) {
    const int total = rows * group * hd;
    int blocks = (total + 255) / 256;
    k_unpack_q_heads<<<blocks, 256, 0, s>>>(src, q, rows, nhead, group, kh, hd);
    ck(cudaGetLastError(), "unpack_q_heads");
}

__global__ void k_gather_ring(const float* __restrict__ ring, int cap, int start, int n, int row_floats,
                              float* __restrict__ dst) {
    const int i = blockIdx.x;
    if (i >= n) return;
    const int slot = (start + i) % cap;
    const float* src = ring + (size_t) slot * row_floats;
    float* out = dst + (size_t) i * row_floats;
    for (int j = threadIdx.x; j < row_floats; j += blockDim.x) out[j] = src[j];
}
void gather_ring(const float* ring, int cap, int start, int n, int row_floats, float* dst, cudaStream_t s) {
    k_gather_ring<<<n, 256, 0, s>>>(ring, cap, start, n, row_floats, dst);
    ck(cudaGetLastError(), "gather_ring");
}


// ------------------------------------------------------------------ topk + logprobs for drafter
__device__ __forceinline__ uint32_t float_asc_key(float f) {
    const uint32_t b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}

__global__ void k_logits_topk_logprobs(const float* __restrict__ logits, int vocab, int topk,
                                       int* __restrict__ out_ids, float* __restrict__ out_vals,
                                       float* __restrict__ out_logz) {
    const int row = blockIdx.x;
    const float* lg = logits + (size_t) row * vocab;
    __shared__ float sh[32];
    __shared__ int hist[2048];
    __shared__ int s_ids[256];
    __shared__ float s_vals[256];
    __shared__ int cnt;

    float mx = -INFINITY;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) mx = fmaxf(mx, lg[i]);
    mx = block_max(mx, sh);

    if (threadIdx.x == 0) cnt = 0;
    __syncthreads();
    const float cut = mx - 6.0f;
    float sum = 0.f;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float v = lg[i];
        sum += expf(v - mx);
        if (v >= cut) {
            const int slot = atomicAdd(&cnt, 1);
            if (slot < 256) {
                s_ids[slot] = i;
                s_vals[slot] = v;
            }
        }
    }
    sum = block_sum(sum, sh);
    const float logz = mx + logf(sum);

    const int got = cnt;
    if (got >= topk && got <= 256) {
        if (threadIdx.x == 0) {
            out_logz[row] = logz;
            for (int k = 0; k < topk; ++k) {
                int best = k;
                float bv = s_vals[k];
                int bi = s_ids[k];
                for (int j = k + 1; j < got; ++j) {
                    if (s_vals[j] > bv || (s_vals[j] == bv && s_ids[j] < bi)) {
                        best = j;
                        bv = s_vals[j];
                        bi = s_ids[j];
                    }
                }
                s_vals[best] = s_vals[k];
                s_ids[best] = s_ids[k];
                out_ids[(size_t) row * topk + k] = bi;
                out_vals[(size_t) row * topk + k] = bv;
            }
        }
        return;
    }

    // Fallback: 11/11/10-bit radix select for extreme flat distributions
    __shared__ uint32_t s_prefix;
    __shared__ int s_remaining;
    if (threadIdx.x == 0) { s_prefix = 0; s_remaining = topk; }
    __syncthreads();
#pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = pass == 0 ? 21 : (pass == 1 ? 10 : 0);
        const int bits = pass == 2 ? 10 : 11;
        const int nb = 1 << bits;
        for (int i = threadIdx.x; i < nb; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        const uint32_t prefix = s_prefix;
        const uint32_t hi_mask = (pass == 0) ? 0u : ~((1u << (shift + bits)) - 1u);
        for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
            const uint32_t u = float_asc_key(lg[i]);
            if ((u & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(u >> shift) & (nb - 1)], 1);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const int remaining = s_remaining;
            int chosen = 0, above = 0;
            for (int b = nb - 1; b >= 0; --b) {
                if (above + hist[b] >= remaining) { chosen = b; break; }
                above += hist[b];
            }
            s_remaining = remaining - above;
            s_prefix |= (uint32_t) chosen << shift;
        }
        __syncthreads();
    }
    const uint32_t prefix = s_prefix;

    if (threadIdx.x == 0) cnt = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float v = lg[i];
        const uint32_t u = float_asc_key(v);
        if (u > prefix) {
            const int slot = atomicAdd(&cnt, 1);
            if (slot < topk) {
                out_ids[(size_t) row * topk + slot] = i;
                out_vals[(size_t) row * topk + slot] = v;
            }
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float v = lg[i];
        if (float_asc_key(v) == prefix) {
            const int slot = atomicAdd(&cnt, 1);
            if (slot < topk) {
                out_ids[(size_t) row * topk + slot] = i;
                out_vals[(size_t) row * topk + slot] = v;
            }
        }
    }
    if (threadIdx.x == 0) out_logz[row] = logz;
}

constexpr int kTopkSplits = 24;

// Pass 1: find per-split max and all 192 (24 splits * 8 warps) warp maxes.
// The topk-th largest of the 192 warp maxes is mathematically <= the global topk-th largest element,
// so filtering by that cut in Pass 2 guarantees >= topk candidates even on ultra-peaky logits without
// triggering the slow 1-block radix fallback.
__global__ void k_topk_p1_max(const float* __restrict__ logits, int vocab, int* __restrict__ cand_cnt,
                              float* __restrict__ part_max, float* __restrict__ warp_max) {
    const int row = blockIdx.x, sp = blockIdx.y;
    if (sp == 0 && threadIdx.x == 0) cand_cnt[row] = 0;
    const float* r = logits + (size_t) row * vocab;
    const int ch = ((vocab + kTopkSplits - 1) / kTopkSplits + 3) & ~3;
    const int lo = sp * ch, hi = min(vocab, lo + ch);
    float mx = -INFINITY;
    if (lo < hi) {
        if (((reinterpret_cast<uintptr_t>(r + lo)) & 15) == 0) {
            int i = lo + threadIdx.x * 4;
            for (; i + 3 < hi; i += blockDim.x * 4) {
                const float4 v = *reinterpret_cast<const float4*>(r + i);
                mx = fmaxf(mx, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
            }
            for (; i < hi; ++i) mx = fmaxf(mx, r[i]);
        } else {
            for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) mx = fmaxf(mx, r[i]);
        }
    }
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    mx = wmaxf(mx);
    if (l == 0) warp_max[row * 192 + sp * 8 + w] = mx;
    __shared__ float sh[8];
    if (l == 0) sh[w] = mx;
    __syncthreads();
    if (w == 0) {
        float bm = l < 8 ? sh[l] : -INFINITY;
        bm = wmaxf(bm);
        if (l == 0) part_max[row * kTopkSplits + sp] = bm;
    }
}

__global__ void k_topk_p2_sum_cands(const float* __restrict__ logits, int vocab, int topk,
                                    const float* __restrict__ part_max, const float* __restrict__ warp_max,
                                    float* __restrict__ part_sum, int* __restrict__ cand_cnt,
                                    int* __restrict__ cand_ids, float* __restrict__ cand_vals) {
    const int row = blockIdx.x, sp = blockIdx.y;
    const float* r = logits + (size_t) row * vocab;
    __shared__ float s_mx, s_cut;
    __shared__ float sh[32];
    __shared__ float wm[192];
    if (threadIdx.x < 192) wm[threadIdx.x] = warp_max[row * 192 + threadIdx.x];
    if ((threadIdx.x >> 5) == 0) {
        float m = threadIdx.x < kTopkSplits ? part_max[row * kTopkSplits + threadIdx.x] : -INFINITY;
        m = wmaxf(m);
        if (threadIdx.x == 0) s_mx = m;
    }
    __syncthreads();
    if ((threadIdx.x >> 5) == 0) {
        const int lane = threadIdx.x & 31;
        float v[6];
        int idx[6];
#pragma unroll
        for (int j = 0; j < 6; ++j) { idx[j] = lane + j * 32; v[j] = wm[idx[j]]; }
        float kth = -INFINITY;
        for (int k = 0; k < topk; ++k) {
            float bv = -INFINITY; int bj = -1;
#pragma unroll
            for (int j = 0; j < 6; ++j) {
                if (v[j] > bv) { bv = v[j]; bj = idx[j]; }
            }
#pragma unroll
            for (int o = 16; o; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oj = __shfl_xor_sync(0xffffffffu, bj, o);
                if (ov > bv || (ov == bv && oj < bj)) { bv = ov; bj = oj; }
            }
            kth = bv;
#pragma unroll
            for (int j = 0; j < 6; ++j) if (idx[j] == bj) v[j] = -INFINITY;
        }
        if (lane == 0) s_cut = kth;
    }
    __syncthreads();
    const float mx = s_mx;
    const float cut = s_cut;
    const int ch = ((vocab + kTopkSplits - 1) / kTopkSplits + 3) & ~3;
    const int lo = sp * ch, hi = min(vocab, lo + ch);
    float sm = 0.f;
    if (lo < hi) {
        if (((reinterpret_cast<uintptr_t>(r + lo)) & 15) == 0) {
            int i = lo + threadIdx.x * 4;
            for (; i + 3 < hi; i += blockDim.x * 4) {
                const float4 v = *reinterpret_cast<const float4*>(r + i);
                sm += expf(v.x - mx) + expf(v.y - mx) + expf(v.z - mx) + expf(v.w - mx);
                if (v.x >= cut) { int s = atomicAdd(&cand_cnt[row], 1); if (s < 256) { cand_ids[row*256+s] = i;   cand_vals[row*256+s] = v.x; } }
                if (v.y >= cut) { int s = atomicAdd(&cand_cnt[row], 1); if (s < 256) { cand_ids[row*256+s] = i+1; cand_vals[row*256+s] = v.y; } }
                if (v.z >= cut) { int s = atomicAdd(&cand_cnt[row], 1); if (s < 256) { cand_ids[row*256+s] = i+2; cand_vals[row*256+s] = v.z; } }
                if (v.w >= cut) { int s = atomicAdd(&cand_cnt[row], 1); if (s < 256) { cand_ids[row*256+s] = i+3; cand_vals[row*256+s] = v.w; } }
            }
            for (; i < hi; ++i) {
                const float v = r[i];
                sm += expf(v - mx);
                if (v >= cut) { int s = atomicAdd(&cand_cnt[row], 1); if (s < 256) { cand_ids[row*256+s] = i; cand_vals[row*256+s] = v; } }
            }
        } else {
            for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
                const float v = r[i];
                sm += expf(v - mx);
                if (v >= cut) { int s = atomicAdd(&cand_cnt[row], 1); if (s < 256) { cand_ids[row*256+s] = i; cand_vals[row*256+s] = v; } }
            }
        }
    }
    sm = block_sum(sm, sh);
    if (threadIdx.x == 0) part_sum[row * kTopkSplits + sp] = sm;
}

__global__ void k_topk_p3_fast(int topk, const float* __restrict__ part_max, const float* __restrict__ part_sum,
                               const int* __restrict__ cand_cnt, const int* __restrict__ cand_ids,
                               const float* __restrict__ cand_vals, int* __restrict__ out_ids,
                               float* __restrict__ out_vals, float* __restrict__ out_logz) {
    const int row = blockIdx.x;
    __shared__ float slz;
    if ((threadIdx.x >> 5) == 0) {
        const int l = threadIdx.x & 31;
        float mx = l < kTopkSplits ? part_max[row * kTopkSplits + l] : -INFINITY;
        float sm = l < kTopkSplits ? part_sum[row * kTopkSplits + l] : 0.f;
        mx = wmaxf(mx); sm = wsum(sm);
        if (l == 0) slz = mx + logf(sm);
    }
    __syncthreads();
    if (threadIdx.x == 0) out_logz[row] = slz;
    const int got = cand_cnt[row];
    if (got < topk || got > 256) return;
    __shared__ int s_ids[256];
    __shared__ float s_vals[256];
    if (threadIdx.x < got) {
        s_ids[threadIdx.x] = cand_ids[row * 256 + threadIdx.x];
        s_vals[threadIdx.x] = cand_vals[row * 256 + threadIdx.x];
    }
    __syncthreads();
    if ((threadIdx.x >> 5) == 0) {
        const int lane = threadIdx.x & 31;
        for (int k = 0; k < topk; ++k) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
            int bj = k;
            for (int j = k + lane; j < got; j += 32) {
                const float v = s_vals[j];
                const int id = s_ids[j];
                if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; bj = j; }
            }
#pragma unroll
            for (int o = 16; o; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                const int oj = __shfl_xor_sync(0xffffffffu, bj, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bj = oj; }
            }
            if (lane == 0) {
                s_vals[bj] = s_vals[k];
                s_ids[bj] = s_ids[k];
                out_ids[(size_t) row * topk + k] = bi;
                out_vals[(size_t) row * topk + k] = bv;
            }
            __syncwarp();
        }
    }
}

__global__ void k_topk_p3_radix(const float* __restrict__ logits, int vocab, int topk,
                                const int* __restrict__ cand_cnt, int* __restrict__ out_ids,
                                float* __restrict__ out_vals) {
    const int row = blockIdx.x;
    const int got = cand_cnt[row];
    if (got >= topk && got <= 256) return;
    const float* r = logits + (size_t) row * vocab;
    __shared__ int hist[2048];
    __shared__ uint32_t s_prefix;
    __shared__ int s_remaining, cnt;
    if (threadIdx.x == 0) { s_prefix = 0; s_remaining = topk; }
    __syncthreads();
#pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = pass == 0 ? 21 : (pass == 1 ? 10 : 0);
        const int bits = pass == 2 ? 10 : 11;
        const int nb = 1 << bits;
        for (int i = threadIdx.x; i < nb; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        const uint32_t prefix = s_prefix;
        const uint32_t hi_mask = (pass == 0) ? 0u : ~((1u << (shift + bits)) - 1u);
        for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
            const uint32_t u = float_asc_key(r[i]);
            if ((u & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(u >> shift) & (nb - 1)], 1);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const int remaining = s_remaining;
            int chosen = 0, above = 0;
            for (int b = nb - 1; b >= 0; --b) {
                if (above + hist[b] >= remaining) { chosen = b; break; }
                above += hist[b];
            }
            s_remaining = remaining - above;
            s_prefix |= (uint32_t) chosen << shift;
        }
        __syncthreads();
    }
    const uint32_t prefix = s_prefix;
    if (threadIdx.x == 0) cnt = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float v = r[i];
        if (float_asc_key(v) > prefix) {
            const int slot = atomicAdd(&cnt, 1);
            if (slot < topk) { out_ids[(size_t) row * topk + slot] = i; out_vals[(size_t) row * topk + slot] = v; }
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float v = r[i];
        if (float_asc_key(v) == prefix) {
            const int slot = atomicAdd(&cnt, 1);
            if (slot < topk) { out_ids[(size_t) row * topk + slot] = i; out_vals[(size_t) row * topk + slot] = v; }
        }
    }
}

void logits_topk_logprobs(const float* logits, int rows, int vocab, int topk, int* out_ids, float* out_vals,
                          float* out_logz, cudaStream_t s, TopkScratch* scratch) {
    if (scratch && rows <= 16 && topk <= 32 && vocab >= 4096) {
        k_topk_p1_max<<<dim3(rows, kTopkSplits), 256, 0, s>>>(logits, vocab, scratch->cand_cnt, scratch->part_max,
                                                              scratch->warp_max);
        k_topk_p2_sum_cands<<<dim3(rows, kTopkSplits), 256, 0, s>>>(logits, vocab, topk, scratch->part_max,
                                                                    scratch->warp_max, scratch->part_sum,
                                                                    scratch->cand_cnt, scratch->cand_ids,
                                                                    scratch->cand_vals);
        k_topk_p3_fast<<<rows, 256, 0, s>>>(topk, scratch->part_max, scratch->part_sum, scratch->cand_cnt,
                                           scratch->cand_ids, scratch->cand_vals, out_ids, out_vals, out_logz);
        k_topk_p3_radix<<<rows, 512, 0, s>>>(logits, vocab, topk, scratch->cand_cnt, out_ids, out_vals);
    } else {
        k_logits_topk_logprobs<<<rows, 512, 0, s>>>(logits, vocab, topk, out_ids, out_vals, out_logz);
    }
    ck(cudaGetLastError(), "logits_topk_logprobs");
}

// ------------------------------------------------------------------ INT8 (Q8_0, group=32) KV cache & online-softmax attention
__global__ void k_store_kv_q8(KvQ8* __restrict__ dst, const float* __restrict__ src, int rows, int pos0, int cap) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int g = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float v = src[(size_t) r * 128 + g * 32 + lane];
    const float amax = wmaxf(fabsf(v));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
    KvQ8& out = dst[(pos0 + r) % cap];
    out.qs[g * 32 + lane] = q;
    if (lane == 0) out.d[g] = __float2half(d);
}
void store_kv_q8(KvQ8* dst, const float* src, int rows, int pos0, int cap, cudaStream_t s) {
    k_store_kv_q8<<<rows, 128, 0, s>>>(dst, src, rows, pos0, cap);
    ck(cudaGetLastError(), "store_kv_q8");
}

__global__ void k_cast_f32_f16(const float* __restrict__ src, __half* __restrict__ dst, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = __float2half(src[i]);
}
void cast_f32_f16(const float* src, __half* dst, int n, cudaStream_t s) {
    int blocks = (n + 255) / 256; if (blocks > 4096) blocks = 4096;
    k_cast_f32_f16<<<blocks, 256, 0, s>>>(src, dst, n);
    ck(cudaGetLastError(), "cast_f32_f16");
}

__global__ void k_dequant_kv_chunk(const KvQ8* __restrict__ kv, int cap, int start, int n, __half* __restrict__ out) {
    const int i = blockIdx.x;
    if (i >= n) return;
    const int slot = (start + i) % cap;
    const KvQ8& r = kv[slot];
    const int d = threadIdx.x, g = d >> 5;
    out[(size_t) i * 128 + d] = __float2half((float) r.qs[d] * __half2float(r.d[g]));
}
void dequant_kv_chunk(const KvQ8* kv, int cap, int start, int n, __half* out, cudaStream_t s) {
    k_dequant_kv_chunk<<<n, 128, 0, s>>>(kv, cap, start, n, out);
    ck(cudaGetLastError(), "dequant_kv_chunk");
}

__global__ void k_attn_state_init(float* mx, float* l, float* o, int M) {
    const int m = blockIdx.x, d = threadIdx.x;
    if (m >= M) return;
    if (d == 0) { mx[m] = -INFINITY; l[m] = 0.0f; }
    o[(size_t) m * 128 + d] = 0.0f;
}
void attn_state_init(float* mx, float* l, float* o, int M, cudaStream_t s) {
    k_attn_state_init<<<M, 128, 0, s>>>(mx, l, o, M);
    ck(cudaGetLastError(), "attn_state_init");
}

__global__ void k_attn_softmax_update(const float* __restrict__ scores, __half* __restrict__ probs,
                                      float* __restrict__ mx, float* __restrict__ l, float* __restrict__ scale_old,
                                      int M, int nkeys, int key_start, int pos0, int nhead, int window) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int t = m / nhead;
    const int qpos = pos0 + t;
    const int qlo = window > 0 ? max(0, qpos - window + 1) : 0;
    const int qhi = qpos + 1;
    const int jlo = max(0, qlo - key_start);
    const int jhi = min(nkeys, qhi - key_start);
    const float* row = scores + (size_t) m * nkeys;
    __half* prow = probs + (size_t) m * nkeys;
    __shared__ float sh[32];
    float cmax = -INFINITY;
    for (int j = jlo + threadIdx.x; j < jhi; j += blockDim.x) cmax = fmaxf(cmax, row[j]);
    cmax = block_max(cmax, sh);
    const float old_mx = mx[m], old_l = l[m];
    const float new_mx = fmaxf(old_mx, cmax);
    const float scale = (old_l > 0.0f && old_mx > -INFINITY) ? expf(old_mx - new_mx) : 0.0f;
    float csum = 0.0f;
    for (int j = jlo + threadIdx.x; j < jhi; j += blockDim.x) {
        const float e = expf(row[j] - new_mx);
        prow[j] = __float2half(e);
        csum += e;
    }
    for (int j = threadIdx.x; j < jlo; j += blockDim.x) prow[j] = __float2half(0.0f);
    for (int j = jhi + threadIdx.x; j < nkeys; j += blockDim.x) prow[j] = __float2half(0.0f);
    csum = block_sum(csum, sh);
    if (threadIdx.x == 0) {
        scale_old[m] = scale;
        mx[m] = new_mx;
        l[m] = old_l * scale + csum;
    }
}
void attn_softmax_update(const float* scores, __half* probs, float* mx, float* l, float* scale_old,
                         int M, int nkeys, int key_start, int pos0, int nhead, int window, cudaStream_t s) {
    k_attn_softmax_update<<<M, 256, 0, s>>>(scores, probs, mx, l, scale_old, M, nkeys, key_start, pos0, nhead, window);
    ck(cudaGetLastError(), "attn_softmax_update");
}

__global__ void k_attn_accum(float* __restrict__ o, const float* __restrict__ ochunk,
                             const float* __restrict__ scale_old, int M) {
    const int m = blockIdx.x, d = threadIdx.x;
    if (m >= M) return;
    const float* c = ochunk + (size_t) m * 128;
    float* oo = o + (size_t) m * 128;
    oo[d] = oo[d] * scale_old[m] + c[d];
}
void attn_accum(float* o, const float* ochunk, const float* scale_old, int M, cudaStream_t s) {
    k_attn_accum<<<M, 128, 0, s>>>(o, ochunk, scale_old, M);
    ck(cudaGetLastError(), "attn_accum");
}

__global__ void k_attn_normalize(float* __restrict__ o, const float* __restrict__ l, int M) {
    const int m = blockIdx.x, d = threadIdx.x;
    if (m >= M) return;
    float* oo = o + (size_t) m * 128;
    const float ls = l[m];
    oo[d] = ls > 0.0f ? oo[d] / ls : 0.0f;
}
void attn_normalize(float* o, const float* l, int M, cudaStream_t s) {
    k_attn_normalize<<<M, 128, 0, s>>>(o, l, M);
    ck(cudaGetLastError(), "attn_normalize");
}


// ------------------------------------------------------------------ fused optimizations (ported ideas from qwen4 TP2)
__global__ void k_rmsnorm_quant(const float* __restrict__ x, int n, const float* __restrict__ w, float eps,
                                block_q8_1* __restrict__ q, int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + (size_t) row * n;
    __shared__ float sh[32];
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = xr[i]; ss += v * v; }
    const float inv = rsqrtf(block_sum(ss, sh) / (float) n + eps);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int g = warp; g < n / 32; g += nw) {
        const int c = g * 32 + lane;
        const float y = xr[c] * inv * (w ? w[c] : 1.0f);
        const float amax = wmaxf(fabsf(y)), sum = wsum(y);
        const float d = amax / 127.0f;
        block_q8_1& out = q[(size_t) row * (n / 32) + g];
        out.qs[lane] = amax == 0.f ? 0 : (int8_t) roundf(y / d);
        if (lane == 0) out.ds = make_half2(__float2half(d), __float2half(sum));
    }
}
void rmsnorm_quant_q8_1(const float* x, int rows, int n, const float* w, float eps, void* q8, cudaStream_t s) {
    // Decode rows are small: a single block per row with 1024 threads shortens the serial group loop.
    const int threads = rows <= 32 ? 1024 : 256;
    k_rmsnorm_quant<<<rows, threads, 0, s>>>(x, n, w, eps, (block_q8_1*) q8, rows);
    ck(cudaGetLastError(), "rmsnorm_quant_q8_1");
}

__global__ void k_rmsnorm_to(const float* __restrict__ x, float* __restrict__ xn, int n, const float* __restrict__ w,
                             float eps, int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + (size_t) row * n;
    float* yr = xn + (size_t) row * n;
    __shared__ float sh[32];
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = xr[i]; ss += v * v; }
    const float inv = rsqrtf(block_sum(ss, sh) / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * inv * (w ? w[i] : 1.0f);
}
void rmsnorm_to(const float* x, float* xn, int rows, int n, const float* w, float eps, cudaStream_t s) {
    k_rmsnorm_to<<<rows, 256, 0, s>>>(x, xn, n, w, eps, rows);
    ck(cudaGetLastError(), "rmsnorm_to");
}

__global__ void k_norm_add(float* __restrict__ x, const float* __restrict__ o, const float* __restrict__ o2, int n,
                           const float* __restrict__ w, float eps, int rows,
                           const uint32_t* __restrict__ my_flag, const uint32_t* __restrict__ ep_base, int ex_idx) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    if (my_flag) {
        if (threadIdx.x == 0) {
            const uint32_t target = *ep_base;
            const volatile uint32_t* f = reinterpret_cast<const volatile uint32_t*>(my_flag + ex_idx);
            while (*f < target) {}
        }
        __syncthreads();
    }
    const float* orow = o + (size_t) row * n;
    const float* o2row = o2 ? o2 + (size_t) row * n : nullptr;
    float* xrow = x + (size_t) row * n;
    __shared__ float sh[32];
    if (n <= 8 * 1024 && blockDim.x == 1024) {
        // Cache local+peer partials in registers so peer PCIe reads happen once and all bursts stay in flight
        // together, keeping the exact element order and bit-for-bit FP32 arithmetic.
        float lr[8], pr[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = threadIdx.x + k * 1024;
            if (i < n) { lr[k] = orow[i]; pr[k] = o2row ? __ldg(o2row + i) : 0.f; }
        }
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = threadIdx.x + k * 1024;
            if (i < n) { const float v = o2row ? (lr[k] + pr[k]) : lr[k]; pr[k] = v; ss += v * v; }
        }
        const float inv = rsqrtf(block_sum(ss, sh) / (float) n + eps);
        float xr_l[8], w_l[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = threadIdx.x + k * 1024;
            if (i < n) { xr_l[k] = xrow[i]; w_l[k] = w ? __ldg(w + i) : 1.0f; }
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = threadIdx.x + k * 1024;
            if (i < n) xrow[i] = xr_l[k] + pr[k] * inv * w_l[k];
        }
        return;
    }
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = o2row ? orow[i] + o2row[i] : orow[i];
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, sh) / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = o2row ? orow[i] + o2row[i] : orow[i];
        xrow[i] += v * inv * (w ? w[i] : 1.0f);
    }
}
void norm_add_rows(float* x, const float* o, int rows, int n, const float* w, float eps, cudaStream_t s) {
    const int threads = rows <= 32 ? 1024 : 256;
    k_norm_add<<<rows, threads, 0, s>>>(x, o, nullptr, n, w, eps, rows, nullptr, nullptr, 0);
    ck(cudaGetLastError(), "norm_add_rows");
}
/// Tail fused with the two-rank sum: o2 is the peer rank's partial (read over peer access), summed inline instead
/// of a separate allreduce kernel writing both buffers first. Bit-identical to reduce-then-tail.
void norm_add_reduce_rows(float* x, const float* o, const float* o2, int rows, int n, const float* w, float eps,
                          cudaStream_t s, const uint32_t* my_flag, const uint32_t* ep_base, int ex_idx) {
    const int threads = rows <= 32 ? 1024 : 256;
    k_norm_add<<<rows, threads, 0, s>>>(x, o, o2, n, w, eps, rows, my_flag, ep_base, ex_idx);
    ck(cudaGetLastError(), "norm_add_reduce_rows");
}

__global__ void k_norm_add_rmsnorm_quant(float* __restrict__ x, const float* __restrict__ o,
                                         const float* __restrict__ o2, int n,
                                         const float* __restrict__ w_post, float post_eps,
                                         const float* __restrict__ w_next, float rms_eps,
                                         block_q8_1* __restrict__ q, int rows,
                                         const uint32_t* __restrict__ my_flag, const uint32_t* __restrict__ ep_base,
                                         int ex_idx) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    if (my_flag) {
        if (threadIdx.x == 0) {
            const uint32_t target = *ep_base;
            const volatile uint32_t* f = reinterpret_cast<const volatile uint32_t*>(my_flag + ex_idx);
            while (*f < target) {}
        }
        __syncthreads();
    }
    float* xr = x + (size_t) row * n;
    const float* orow = o + (size_t) row * n;
    const float* o2row = o2 ? o2 + (size_t) row * n : nullptr;
    __shared__ float sh[32];
    if (n <= 8 * 1024 && blockDim.x == 1024) {
        // Single pipelined PCIe read of peer partial + pipelined xr/w_post load, bit-identical to the two-pass loop.
        float lr[8], pr[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = threadIdx.x + k * 1024;
            if (i < n) { lr[k] = orow[i]; pr[k] = o2row ? __ldg(o2row + i) : 0.f; }
        }
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = threadIdx.x + k * 1024;
            if (i < n) { const float v = o2row ? (lr[k] + pr[k]) : lr[k]; pr[k] = v; ss += v * v; }
        }
        const float inv_post = rsqrtf(block_sum(ss, sh) / (float) n + post_eps);
        float xr_l[8], wp_l[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = threadIdx.x + k * 1024;
            if (i < n) { xr_l[k] = xr[i]; wp_l[k] = w_post ? __ldg(w_post + i) : 1.0f; }
        }
        float sx = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = threadIdx.x + k * 1024;
            if (i < n) { const float xn = xr_l[k] + pr[k] * inv_post * wp_l[k]; xr[i] = xn; sx += xn * xn; }
        }
        __syncthreads();
        const float inv_rms = rsqrtf(block_sum(sx, sh) / (float) n + rms_eps);
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        for (int g = warp; g < n / 32; g += 32) {
            const int c = g * 32 + lane;
            const float y = xr[c] * inv_rms * (w_next ? __ldg(w_next + c) : 1.0f);
            const float amax = wmaxf(fabsf(y)), sum = wsum(y);
            const float d = amax / 127.0f;
            block_q8_1& out = q[(size_t) row * (n / 32) + g];
            out.qs[lane] = amax == 0.f ? 0 : (int8_t) roundf(y / d);
            if (lane == 0) out.ds = make_half2(__float2half(d), __float2half(sum));
        }
        return;
    }
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = o2row ? orow[i] + o2row[i] : orow[i];
        ss += v * v;
    }
    const float inv_post = rsqrtf(block_sum(ss, sh) / (float) n + post_eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = o2row ? orow[i] + o2row[i] : orow[i];
        xr[i] += v * inv_post * (w_post ? w_post[i] : 1.0f);
    }
    __syncthreads();
    float sx = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = xr[i]; sx += v * v; }
    const float inv_rms = rsqrtf(block_sum(sx, sh) / (float) n + rms_eps);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int g = warp; g < n / 32; g += nw) {
        const int c = g * 32 + lane;
        const float y = xr[c] * inv_rms * (w_next ? w_next[c] : 1.0f);
        const float amax = wmaxf(fabsf(y)), sum = wsum(y);
        const float d = amax / 127.0f;
        block_q8_1& out = q[(size_t) row * (n / 32) + g];
        out.qs[lane] = amax == 0.f ? 0 : (int8_t) roundf(y / d);
        if (lane == 0) out.ds = make_half2(__float2half(d), __float2half(sum));
    }
}
void norm_add_reduce_quant_q8_1(float* x, const float* o, const float* o2, int rows, int n, const float* w_post,
                                float post_eps, const float* w_next, float rms_eps, void* q8, cudaStream_t s,
                                const uint32_t* my_flag, const uint32_t* ep_base, int ex_idx) {
    const int threads = rows <= 32 ? 1024 : 256;
    k_norm_add_rmsnorm_quant<<<rows, threads, 0, s>>>(x, o, o2, n, w_post, post_eps, w_next, rms_eps,
                                                      (block_q8_1*) q8, rows, my_flag, ep_base, ex_idx);
    ck(cudaGetLastError(), "norm_add_reduce_quant_q8_1");
}
void norm_add_rmsnorm_quant_q8_1(float* x, const float* o, int rows, int n, const float* w_post, float post_eps,
                                const float* w_next, float rms_eps, void* q8, cudaStream_t s) {
    const int threads = rows <= 32 ? 1024 : 256;
    k_norm_add_rmsnorm_quant<<<rows, threads, 0, s>>>(x, o, nullptr, n, w_post, post_eps, w_next, rms_eps,
                                                       (block_q8_1*) q8, rows, nullptr, nullptr, 0);
    ck(cudaGetLastError(), "norm_add_rmsnorm_quant_q8_1");
}

__global__ void k_peer_publish_flag(uint32_t* __restrict__ peer_flag, const uint32_t* __restrict__ ep_base) {
    __threadfence_system();
    *reinterpret_cast<volatile uint32_t*>(peer_flag) = *ep_base;
}
void peer_publish_flag(uint32_t* peer_flag, const uint32_t* ep_base, cudaStream_t s) {
    k_peer_publish_flag<<<1, 1, 0, s>>>(peer_flag, ep_base);
    ck(cudaGetLastError(), "peer_publish_flag");
}

__global__ void k_swiglu_quant(const float* __restrict__ g, const float* __restrict__ u, int n,
                               block_q8_1* __restrict__ q, int rows, int out_stride_blocks, int out_block_off) {
    const int row = blockIdx.y;
    if (row >= rows) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int b = blockIdx.x * (blockDim.x >> 5) + warp;
    if (b >= n / 32) return;
    const float* gr = g + (size_t) row * n;
    const float* ur = u + (size_t) row * n;
    const int c = b * 32 + lane;
    const float x = gr[c];
    const float xi = (x / (1.0f + expf(-x))) * ur[c];
    const float amax = wmaxf(fabsf(xi)), sum = wsum(xi);
    const float d = amax / 127.0f;
    block_q8_1& out = q[(size_t) row * out_stride_blocks + out_block_off + b];
    out.qs[lane] = amax == 0.f ? 0 : (int8_t) roundf(xi / d);
    if (lane == 0) out.ds = make_half2(__float2half(d), __float2half(sum));
}
void swiglu_quant_q8_1(const float* g, const float* u, int rows, int n, void* q8, cudaStream_t s) {
    const int ng = n / 32;
    const int gx = (ng + 7) / 8;
    k_swiglu_quant<<<dim3(gx, rows), 256, 0, s>>>(g, u, n, (block_q8_1*) q8, rows, ng, 0);
    ck(cudaGetLastError(), "swiglu_quant_q8_1");
}
void swiglu_quant_q8_1_strided(const float* g, const float* u, int rows, int n, int out_stride_blocks,
                                int out_block_off, void* q8, cudaStream_t s) {
    const int ng = n / 32;
    const int gx = (ng + 7) / 8;
    k_swiglu_quant<<<dim3(gx, rows), 256, 0, s>>>(g, u, n, (block_q8_1*) q8, rows, out_stride_blocks, out_block_off);
    ck(cudaGetLastError(), "swiglu_quant_q8_1_strided");
}

// q/k weightless RMS norm (with stored scale weights) + RoPE in one launch: one block per (row, head) for q heads then k heads
__global__ void k_qk_norm_rope(float* __restrict__ q, float* __restrict__ k, int nhead, int nkv, int hd,
                               const float* __restrict__ qnorm, const float* __restrict__ knorm,
                               const float* __restrict__ inv_freq, int pos0, const int* __restrict__ pos0p,
                               int rope, float qscale, float eps) {
    const int p0 = pos0p ? *pos0p : pos0;
    const int blocks_per_row = nhead + nkv;
    const int row = blockIdx.x / blocks_per_row, h = blockIdx.x % blocks_per_row;
    const bool is_q = h < nhead;
    const int hh = is_q ? h : h - nhead;
    float* base = is_q ? q + ((size_t) row * nhead + hh) * hd : k + ((size_t) row * nkv + hh) * hd;
    __shared__ float sh[8];
    float ss = 0.f;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) { const float v = base[d]; ss += v * v; }
    const float inv = rsqrtf(block_sum(ss, sh) / (float) hd + eps);
    const float* w = is_q ? qnorm : knorm;
    const float post = is_q ? qscale : 1.0f;
    __shared__ float buf[128];
    for (int d = threadIdx.x; d < hd; d += blockDim.x) buf[d] = base[d] * inv * (w ? w[d] : 1.0f) * post;
    __syncthreads();
    if (rope) {
        const int pos = p0 + row;
        for (int i = threadIdx.x; i < hd / 2; i += blockDim.x) {
            float sn, cs;
            sincosf((float) pos * inv_freq[i], &sn, &cs);
            // NeoX half-split pairs (i, i + hd/2), as the release's rotary positions rotate (upstream
            // museglimmer kernels/attn.cu: dim i partners dim i + head_dim/2).
            const float a = buf[i], b = buf[i + hd / 2];
            base[i] = a * cs - b * sn;
            base[i + hd / 2] = b * cs + a * sn;
        }
    } else {
        for (int d = threadIdx.x; d < hd; d += blockDim.x) base[d] = buf[d];
    }
}
void qk_norm_rope(float* q, float* k, int rows, int nhead, int nkv, int hd, const float* qnorm,
                  const float* knorm, const float* inv_freq, int pos0, bool rope, float qscale, float eps,
                  cudaStream_t s, const int* pos0p) {
    k_qk_norm_rope<<<rows * (nhead + nkv), 128, 0, s>>>(q, k, nhead, nkv, hd, qnorm, knorm, inv_freq, pos0, pos0p,
                                                        rope ? 1 : 0, qscale, eps);
    ck(cudaGetLastError(), "qk_norm_rope");
}

__global__ void k_store_kv_q8_pair(KvQ8* __restrict__ kdst, KvQ8* __restrict__ vdst, const float* __restrict__ k,
                                   const float* __restrict__ v, int rows, int pos0, const int* __restrict__ pos0p,
                                   int cap) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int p0 = pos0p ? *pos0p : pos0;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool isv = warp >= 4;
    const int g = warp & 3;
    const float* src = (isv ? v : k) + (size_t) r * 128;
    KvQ8* dst = isv ? vdst : kdst;
    const float val = src[g * 32 + lane];
    const float amax = wmaxf(fabsf(val));
    const float d = amax / 127.0f;
    KvQ8& out = dst[(p0 + r) % cap];
    out.qs[g * 32 + lane] = amax == 0.f ? 0 : (int8_t) roundf(val / d);
    if (lane == 0) out.d[g] = __float2half(d);
}
void store_kv_q8_pair(KvQ8* kdst, KvQ8* vdst, const float* k, const float* v, int rows, int pos0, int cap,
                      cudaStream_t s, const int* pos0p) {
    k_store_kv_q8_pair<<<rows, 256, 0, s>>>(kdst, vdst, k, v, rows, pos0, pos0p, cap);
    ck(cudaGetLastError(), "store_kv_q8_pair");
}

// Fused QK RMSNorm + RoPE + KV Q8_0 store (1 block per (row, head_slot), nhead Q + 1 K + 1 V)
__global__ void k_qk_norm_rope_store_kv(float* __restrict__ q, const float* __restrict__ k,
                                         const float* __restrict__ v, KvQ8* __restrict__ kdst,
                                         KvQ8* __restrict__ vdst, int cap, int nhead, int hd,
                                         const float* __restrict__ qnorm, const float* __restrict__ knorm,
                                         const float* __restrict__ inv_freq, int pos0, const int* __restrict__ pos0p,
                                         int rope, float qscale, float eps) {
    const int p0 = pos0p ? *pos0p : pos0;
    const int slots = nhead + 2;
    const int row = blockIdx.x / slots, h = blockIdx.x % slots;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;

    if (h == nhead + 1) {
        // V head: quantize directly to vdst
        const float val = v[(size_t) row * 128 + warp * 32 + lane];
        const float amax = wmaxf(fabsf(val));
        const float d = amax / 127.0f;
        KvQ8& out = vdst[(p0 + row) % cap];
        out.qs[warp * 32 + lane] = amax == 0.f ? 0 : (int8_t) roundf(val / d);
        if (lane == 0) out.d[warp] = __float2half(d);
        return;
    }

    const bool is_q = h < nhead;
    const float* src = is_q ? (q + ((size_t) row * nhead + h) * hd) : (k + (size_t) row * hd);
    __shared__ float sh[8];
    const float val_in = src[tid];
    const float inv = rsqrtf(block_sum(val_in * val_in, sh) / (float) hd + eps);
    const float* w = is_q ? qnorm : knorm;
    const float post = is_q ? qscale : 1.0f;
    __shared__ float buf[128];
    buf[tid] = val_in * inv * (w ? w[tid] : 1.0f) * post;
    __syncthreads();

    if (rope) {
        const int pos = p0 + row;
        if (tid < hd / 2) {
            float sn, cs;
            sincosf((float) pos * inv_freq[tid], &sn, &cs);
            // NeoX half-split pairs (tid, tid + hd/2).
            const float a = buf[tid], b = buf[tid + hd / 2];
            buf[tid] = a * cs - b * sn;
            buf[tid + hd / 2] = b * cs + a * sn;
        }
        __syncthreads();
    }

    if (is_q) {
        q[((size_t) row * nhead + h) * hd + tid] = buf[tid];
    } else {
        const float val = buf[warp * 32 + lane];
        const float amax = wmaxf(fabsf(val));
        const float d = amax / 127.0f;
        KvQ8& out = kdst[(p0 + row) % cap];
        out.qs[warp * 32 + lane] = amax == 0.f ? 0 : (int8_t) roundf(val / d);
        if (lane == 0) out.d[warp] = __float2half(d);
    }
}
void qk_norm_rope_store_kv(float* q, float* k, const float* v, KvQ8* kdst, KvQ8* vdst, int cap, int rows, int nhead,
                           int hd, const float* qnorm, const float* knorm, const float* inv_freq, int pos0, bool rope,
                           float qscale, float eps, cudaStream_t s, const int* pos0p) {
    if (hd != 128) {
        qk_norm_rope(q, k, rows, nhead, 1, hd, qnorm, knorm, inv_freq, pos0, rope, qscale, eps, s, pos0p);
        store_kv_q8_pair(kdst, vdst, k, v, rows, pos0, cap, s, pos0p);
        return;
    }
    k_qk_norm_rope_store_kv<<<rows * (nhead + 2), 128, 0, s>>>(q, k, v, kdst, vdst, cap, nhead, hd, qnorm, knorm,
                                                                inv_freq, pos0, pos0p, rope ? 1 : 0, qscale, eps);
    ck(cudaGetLastError(), "qk_norm_rope_store_kv");
}

// Fast decode/prefill attention for a short context: one block per (token, head), 4 warps split the keys, INT8 KV read directly.
__global__ void k_attn_q8_fast(const float* __restrict__ q, const KvQ8* __restrict__ kv_k, const KvQ8* __restrict__ kv_v,
                               int cap, int nhead, int pos0, int window, float* __restrict__ out,
                               const int* __restrict__ pos0p) {
    const int m = blockIdx.x, t = m / nhead;
    const int qpos = (pos0p ? *pos0p : pos0) + t;
    const int lo = window > 0 ? max(0, qpos - window + 1) : 0;
    const int hi = qpos + 1;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* qp = q + (size_t) m * 128;
    float qv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = qp[lane + 32 * i];
    float acc[4] = {0, 0, 0, 0};
    float mw = -INFINITY, lw = 0.f;
    for (int j = lo + warp; j < hi; j += 4) {
        const int slot = j % cap;
        const KvQ8& kr = kv_k[slot];
        const KvQ8& vr = kv_v[slot];
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane + 32 * i, g = d >> 5;
            dot += qv[i] * (float) kr.qs[d] * __half2float(kr.d[g]);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        const float mnew = fmaxf(mw, dot);
        const float alpha = mw == -INFINITY ? 0.f : expf(mw - mnew);
        const float p = expf(dot - mnew);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane + 32 * i, g = d >> 5;
            const float vv = (float) vr.qs[d] * __half2float(vr.d[g]);
            acc[i] = acc[i] * alpha + p * vv;
        }
        lw = lw * alpha + p;
        mw = mnew;
    }
    __shared__ float sm[4], sl[4], so[4][4][32];
    if (lane == 0) { sm[warp] = mw; sl[warp] = lw; }
#pragma unroll
    for (int i = 0; i < 4; ++i) so[warp][i][lane] = acc[i];
    __syncthreads();
    float gmax = -INFINITY;
#pragma unroll
    for (int w = 0; w < 4; ++w) gmax = fmaxf(gmax, sm[w]);
    float gl = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) if (sl[w] > 0.f) gl += sl[w] * expf(sm[w] - gmax);
    float og[4] = {0, 0, 0, 0};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const float sc = sl[w] > 0.f ? expf(sm[w] - gmax) : 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) og[i] += so[w][i][lane] * sc;
    }
    float* op = out + (size_t) m * 128;
#pragma unroll
    for (int i = 0; i < 4; ++i) op[lane + 32 * i] = gl > 0.f ? og[i] / gl : 0.f;
}
void attn_q8_fast(const float* q, const KvQ8* kv_k, const KvQ8* kv_v, int cap, int rows, int nhead, int pos0,
                  int window, float* out, cudaStream_t s, const int* pos0p) {
    k_attn_q8_fast<<<rows * nhead, 128, 0, s>>>(q, kv_k, kv_v, cap, nhead, pos0, window, out, pos0p);
    ck(cudaGetLastError(), "attn_q8_fast");
}

__global__ void k_attn_q8_fast_split(const float* __restrict__ q, const KvQ8* __restrict__ kv_k,
                                     const KvQ8* __restrict__ kv_v, int cap, int nhead, int pos0, int window,
                                     int nparts, float* __restrict__ part_o, float* __restrict__ part_ml,
                                     const int* __restrict__ pos0p) {
    const int m = blockIdx.x, sp = blockIdx.y;
    const int t = m / nhead, qpos = (pos0p ? *pos0p : pos0) + t;
    const int lo_all = window > 0 ? max(0, qpos - window + 1) : 0;
    const int hi_all = qpos + 1;
    const int total = hi_all - lo_all;
    const int chunk = (total + nparts - 1) / nparts;
    const int lo = lo_all + sp * chunk;
    const int hi = min(hi_all, lo + chunk);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* qp = q + (size_t) m * 128;
    float qv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = qp[lane + 32 * i];
    float acc[4] = {0, 0, 0, 0};
    float mw = -INFINITY, lw = 0.f;
    for (int j = lo + warp; j < hi; j += 4) {
        const int slot = j % cap;
        const KvQ8& kr = kv_k[slot];
        const KvQ8& vr = kv_v[slot];
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane + 32 * i, g = d >> 5;
            dot += qv[i] * (float) kr.qs[d] * __half2float(kr.d[g]);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        const float mnew = fmaxf(mw, dot);
        const float alpha = mw == -INFINITY ? 0.f : expf(mw - mnew);
        const float p = expf(dot - mnew);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane + 32 * i, g = d >> 5;
            const float vv = (float) vr.qs[d] * __half2float(vr.d[g]);
            acc[i] = acc[i] * alpha + p * vv;
        }
        lw = lw * alpha + p;
        mw = mnew;
    }
    __shared__ float sm[4], sl[4], so[4][4][32];
    if (lane == 0) { sm[warp] = mw; sl[warp] = lw; }
#pragma unroll
    for (int i = 0; i < 4; ++i) so[warp][i][lane] = acc[i];
    __syncthreads();
    float gmax = -INFINITY;
#pragma unroll
    for (int w = 0; w < 4; ++w) gmax = fmaxf(gmax, sm[w]);
    float gl = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) if (sl[w] > 0.f) gl += sl[w] * expf(sm[w] - gmax);
    float og[4] = {0, 0, 0, 0};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const float sc = sl[w] > 0.f ? expf(sm[w] - gmax) : 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) og[i] += so[w][i][lane] * sc;
    }
    float* op = part_o + ((size_t) m * nparts + sp) * 128;
#pragma unroll
    for (int i = 0; i < 4; ++i) op[lane + 32 * i] = og[i];
    if (lane == 0) {
        part_ml[((size_t) m * nparts + sp) * 2 + 0] = gmax;
        part_ml[((size_t) m * nparts + sp) * 2 + 1] = gl;
    }
}
void attn_q8_fast_split(const float* q, const KvQ8* kv_k, const KvQ8* kv_v, int cap, int rows, int nhead, int pos0,
                        int window, int nparts, float* part_o, float* part_ml, cudaStream_t s,
                        const int* pos0p) {
    k_attn_q8_fast_split<<<dim3(rows * nhead, nparts), 128, 0, s>>>(q, kv_k, kv_v, cap, nhead, pos0, window, nparts,
                                                                 part_o, part_ml, pos0p);
    ck(cudaGetLastError(), "attn_q8_fast_split");
}

__device__ __forceinline__ void hmma_1688(float c[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

// GQA 16:1 shared-KV split-K attention: 1 block = (token row t, key partition sp), 16 warps (512 threads) = 16 Q heads
// sharing 1 KV head. Each step loads BK=8 KvQ8 keys once into SMEM for all 16 Q heads -> 16x less KV HBM traffic.
template <int NH, int BK>
__global__ void __launch_bounds__(128) k_attn_q8_gqa_split(const float* __restrict__ q,
                                                             const KvQ8* __restrict__ kv_k,
                                                             const KvQ8* __restrict__ kv_v, int cap, int pos0,
                                                             const int* __restrict__ pos0p,
                                                             int window, int nparts, float* __restrict__ part_o,
                                                             float* __restrict__ part_ml, unsigned skip_mask) {
    const int t = blockIdx.x, sp = blockIdx.y;
    if (skip_mask & (1u << t)) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int p0 = pos0p ? *pos0p : pos0;
    const int qpos = p0 + t;
    const int lo_all = window > 0 ? max(0, qpos - window + 1) : 0;
    const int hi_all = qpos + 1;
    const int total = hi_all - lo_all;
    const int chunk = (total + nparts - 1) / nparts;
    const int lo = lo_all + sp * chunk;
    const int hi = min(hi_all, lo + chunk);

    const int g4 = lane >> 2;
    const int l4 = lane & 3;
    const int c0 = l4 * 2;

    uint32_t q_frag[16][2];
    const float* qt = q + (size_t) t * NH * 128;
#pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
        const int kcol = ks * 8 + c0;
        const __half2 h0 = __floats2half2_rn(qt[g4 * 128 + kcol], qt[g4 * 128 + kcol + 1]);
        const __half2 h1 = __floats2half2_rn(qt[(g4 + 8) * 128 + kcol], qt[(g4 + 8) * 128 + kcol + 1]);
        q_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&h0);
        q_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&h1);
    }

    float o_frag[16][4];
#pragma unroll
    for (int nb = 0; nb < 16; ++nb)
#pragma unroll
        for (int i = 0; i < 4; ++i) o_frag[nb][i] = 0.0f;
    float m_lo = -INFINITY, m_hi = -INFINITY;
    float l_lo = 0.0f, l_hi = 0.0f;

    __shared__ __half kv_sh[32][136];
    __shared__ __half p_sh[4][16][8];
    __shared__ float ml_sh[4][16][2];

    const int u_sub = tid >> 4;  // 0..7
    const int g16 = tid & 15;    // 0..15 (8 bytes per thread)

    for (int j0 = lo; j0 < hi; j0 += 32) {
        const int cnt = min(32, hi - j0);
        for (int base_u = 0; base_u < 32; base_u += 8) {
            const int u = base_u + u_sub;
            const int d0 = g16 * 8;
            if (u < cnt) {
                const int slot = (j0 + u) % cap;
                const uint2 v2 = __ldg(reinterpret_cast<const uint2*>(&kv_k[slot].qs[d0]));
                const float dk = __half2float(__ldg(&kv_k[slot].d[g16 >> 2]));
                const int* vp = reinterpret_cast<const int*>(&v2);
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 0]) =
                    __floats2half2_rn((float) (int8_t) (vp[0] & 0xFF) * dk, (float) (int8_t) ((vp[0] >> 8) & 0xFF) * dk);
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 2]) =
                    __floats2half2_rn((float) (int8_t) ((vp[0] >> 16) & 0xFF) * dk, (float) (int8_t) (vp[0] >> 24) * dk);
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 4]) =
                    __floats2half2_rn((float) (int8_t) (vp[1] & 0xFF) * dk, (float) (int8_t) ((vp[1] >> 8) & 0xFF) * dk);
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 6]) =
                    __floats2half2_rn((float) (int8_t) ((vp[1] >> 16) & 0xFF) * dk, (float) (int8_t) (vp[1] >> 24) * dk);
            } else {
                *reinterpret_cast<uint4*>(&kv_sh[u][d0]) = make_uint4(0, 0, 0, 0);
            }
        }
        uint2 pv[4];
        float pdv[4];
#pragma unroll
        for (int bu = 0; bu < 4; ++bu) {
            const int u = bu * 8 + u_sub;
            if (u < cnt) {
                const int slot = (j0 + u) % cap;
                pv[bu] = __ldg(reinterpret_cast<const uint2*>(&kv_v[slot].qs[g16 * 8]));
                pdv[bu] = __half2float(__ldg(&kv_v[slot].d[g16 >> 2]));
            }
        }
        __syncthreads();

        const int jw0 = j0 + warp * 8;
        if (jw0 < hi) {
            float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const int kcol = ks * 8 + c0;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_sh[warp * 8 + g4][kcol]);
                hmma_1688(sc, q_frag[ks][0], q_frag[ks][1], b0);
            }
            const bool ok0 = (jw0 + c0) < hi;
            const bool ok1 = (jw0 + c0 + 1) < hi;
            float rmax0 = fmaxf(ok0 ? sc[0] : -INFINITY, ok1 ? sc[1] : -INFINITY);
            float rmax1 = fmaxf(ok0 ? sc[2] : -INFINITY, ok1 ? sc[3] : -INFINITY);
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));
            const float new_m0 = fmaxf(m_lo, rmax0);
            const float new_m1 = fmaxf(m_hi, rmax1);
            const float alpha0 = (m_lo == -INFINITY) ? 0.0f : __expf(m_lo - new_m0);
            const float alpha1 = (m_hi == -INFINITY) ? 0.0f : __expf(m_hi - new_m1);
            const float e00 = ok0 ? __expf(sc[0] - new_m0) : 0.0f;
            const float e01 = ok1 ? __expf(sc[1] - new_m0) : 0.0f;
            const float e10 = ok0 ? __expf(sc[2] - new_m1) : 0.0f;
            const float e11 = ok1 ? __expf(sc[3] - new_m1) : 0.0f;
            *reinterpret_cast<__half2*>(&p_sh[warp][g4][c0]) = __floats2half2_rn(e00, e01);
            *reinterpret_cast<__half2*>(&p_sh[warp][g4 + 8][c0]) = __floats2half2_rn(e10, e11);
            float rsum0 = e00 + e01;
            float rsum1 = e10 + e11;
            rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
            rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
            rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
            rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
            m_lo = new_m0;
            m_hi = new_m1;
            l_lo = l_lo * alpha0 + rsum0;
            l_hi = l_hi * alpha1 + rsum1;
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
                o_frag[nb][0] *= alpha0;
                o_frag[nb][1] *= alpha0;
                o_frag[nb][2] *= alpha1;
                o_frag[nb][3] *= alpha1;
            }
        }
        __syncthreads();

#pragma unroll
        for (int bu = 0; bu < 4; ++bu) {
            const int u = bu * 8 + u_sub;
            const int d0 = g16 * 8;
            if (u < cnt) {
                const int* vp = reinterpret_cast<const int*>(&pv[bu]);
                const float dv = pdv[bu];
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 0]) =
                    __floats2half2_rn((float) (int8_t) (vp[0] & 0xFF) * dv, (float) (int8_t) ((vp[0] >> 8) & 0xFF) * dv);
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 2]) =
                    __floats2half2_rn((float) (int8_t) ((vp[0] >> 16) & 0xFF) * dv, (float) (int8_t) (vp[0] >> 24) * dv);
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 4]) =
                    __floats2half2_rn((float) (int8_t) (vp[1] & 0xFF) * dv, (float) (int8_t) ((vp[1] >> 8) & 0xFF) * dv);
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 6]) =
                    __floats2half2_rn((float) (int8_t) ((vp[1] >> 16) & 0xFF) * dv, (float) (int8_t) (vp[1] >> 24) * dv);
            } else {
                *reinterpret_cast<uint4*>(&kv_sh[u][d0]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        if (jw0 < hi) {
            const int k0 = warp * 8 + c0;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&p_sh[warp][g4][c0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&p_sh[warp][g4 + 8][c0]);
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
                const int dcol = nb * 8 + g4;
                const __half2 vb = __halves2half2(kv_sh[k0][dcol], kv_sh[k0 + 1][dcol]);
                hmma_1688(o_frag[nb], a0, a1, *reinterpret_cast<const uint32_t*>(&vb));
            }
        }
        __syncthreads();
    }

    if (l4 == 0) {
        ml_sh[warp][g4][0] = m_lo;
        ml_sh[warp][g4][1] = l_lo;
        ml_sh[warp][g4 + 8][0] = m_hi;
        ml_sh[warp][g4 + 8][1] = l_hi;
    }
    float (*o_sh)[128] = reinterpret_cast<float (*)[128]>(kv_sh);
    for (int idx = tid; idx < 16 * 128; idx += 128) o_sh[idx >> 7][idx & 127] = 0.0f;
    __syncthreads();

    const float gm0 = fmaxf(fmaxf(ml_sh[0][g4][0], ml_sh[1][g4][0]),
                            fmaxf(ml_sh[2][g4][0], ml_sh[3][g4][0]));
    const float gm1 = fmaxf(fmaxf(ml_sh[0][g4 + 8][0], ml_sh[1][g4 + 8][0]),
                            fmaxf(ml_sh[2][g4 + 8][0], ml_sh[3][g4 + 8][0]));
    const float sc0 = (l_lo > 0.f) ? __expf(m_lo - gm0) : 0.f;
    const float sc1 = (l_hi > 0.f) ? __expf(m_hi - gm1) : 0.f;
    for (int w = 0; w < 4; ++w) {
        if (warp == w && (l_lo > 0.f || l_hi > 0.f)) {
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
                const int d0 = nb * 8 + c0;
                o_sh[g4][d0] += o_frag[nb][0] * sc0;
                o_sh[g4][d0 + 1] += o_frag[nb][1] * sc0;
                o_sh[g4 + 8][d0] += o_frag[nb][2] * sc1;
                o_sh[g4 + 8][d0 + 1] += o_frag[nb][3] * sc1;
            }
        }
        __syncthreads();
    }
    if (warp == 0) {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
            const int d0 = nb * 8 + c0;
            const int m0 = t * NH + g4, m1 = t * NH + g4 + 8;
            part_o[((size_t) m0 * nparts + sp) * 128 + d0] = o_sh[g4][d0];
            part_o[((size_t) m0 * nparts + sp) * 128 + d0 + 1] = o_sh[g4][d0 + 1];
            part_o[((size_t) m1 * nparts + sp) * 128 + d0] = o_sh[g4 + 8][d0];
            part_o[((size_t) m1 * nparts + sp) * 128 + d0 + 1] = o_sh[g4 + 8][d0 + 1];
        }
        if (l4 == 0) {
            float gl0 = 0.f, gl1 = 0.f;
            for (int w = 0; w < 4; ++w) {
                if (ml_sh[w][g4][1] > 0.f) gl0 += ml_sh[w][g4][1] * __expf(ml_sh[w][g4][0] - gm0);
                if (ml_sh[w][g4 + 8][1] > 0.f) gl1 += ml_sh[w][g4 + 8][1] * __expf(ml_sh[w][g4 + 8][0] - gm1);
            }
            const int m0 = t * NH + g4, m1 = t * NH + g4 + 8;
            part_ml[((size_t) m0 * nparts + sp) * 2 + 0] = gm0;
            part_ml[((size_t) m0 * nparts + sp) * 2 + 1] = gl0;
            part_ml[((size_t) m1 * nparts + sp) * 2 + 0] = gm1;
            part_ml[((size_t) m1 * nparts + sp) * 2 + 1] = gl1;
        }
    }
}

// Two verification rows of one sequence share every KV tile load. Rows 2i and 2i+1 are paired only when their
// split chunk is equal (full attention, so lo is common); each row still runs the single-row kernel's exact
// arithmetic in its own 4 warps (same warp-to-8-key partition, same online-softmax order, same 4-warp merge),
// with keys beyond its own hi masked. A row whose hi is shorter therefore gets bit-identical partials.
template <int NH>
__global__ void __launch_bounds__(256) k_attn_q8_gqa_split_pair(const float* __restrict__ q,
                                                                  const KvQ8* __restrict__ kv_k,
                                                                  const KvQ8* __restrict__ kv_v, int cap, int pos0,
                                                                  const int* __restrict__ pos0p, int nparts,
                                                                  float* __restrict__ part_o,
                                                                  float* __restrict__ part_ml, unsigned pair_ok) {
    const int pi = blockIdx.x, sp = blockIdx.y;
    if (!(pair_ok & (1u << pi))) return;
    const int t0 = pi * 2, t1 = t0 + 1;
    const int tid = threadIdx.x, wg = tid >> 5, lane = tid & 31;
    const int slot = wg >> 2, warp = wg & 3;
    const int t = slot ? t1 : t0;
    const int p0 = pos0p ? *pos0p : pos0;
    // Both rows of this pair have the same ceil((p0+r+1)/nparts) chunk; the last row's key end is the block's.
    const int chunk = (p0 + t0 + 1 + nparts - 1) / nparts;
    const int lo = sp * chunk;
    const int hi0 = min(p0 + t0 + 1, lo + chunk);
    const int hi1 = min(p0 + t1 + 1, lo + chunk);
    const int hi = slot ? hi1 : hi0;
    const int hi_max = max(hi0, hi1);

    const int g4 = lane >> 2, l4 = lane & 3, c0 = l4 * 2;

    uint32_t q_frag[16][2];
    const float* qt = q + (size_t) t * NH * 128;
#pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
        const int kcol = ks * 8 + c0;
        const __half2 h0 = __floats2half2_rn(qt[g4 * 128 + kcol], qt[g4 * 128 + kcol + 1]);
        const __half2 h1 = __floats2half2_rn(qt[(g4 + 8) * 128 + kcol], qt[(g4 + 8) * 128 + kcol + 1]);
        q_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&h0);
        q_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&h1);
    }

    float o_frag[16][4];
#pragma unroll
    for (int nb = 0; nb < 16; ++nb)
#pragma unroll
        for (int i = 0; i < 4; ++i) o_frag[nb][i] = 0.0f;
    float m_lo = -INFINITY, m_hi = -INFINITY;
    float l_lo = 0.0f, l_hi = 0.0f;

    __shared__ __half kv_sh[32][136];
    __shared__ __half p_sh[8][16][8];
    __shared__ float ml_sh[8][16][2];
    __shared__ float o_sh[2][16][128];

    for (int j0 = lo; j0 < hi_max; j0 += 32) {
        const int cnt = min(32, hi_max - j0);
        // Both rows' warps cooperate on one K tile load: 512 (key, 8-byte chunk) items over 256 threads.
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = tid + pass * 256;
            const int u = idx >> 4, ge = idx & 15, d0 = ge * 8;
            if (u < cnt) {
                const int kslot = (j0 + u) % cap;
                const uint2 v2 = __ldg(reinterpret_cast<const uint2*>(&kv_k[kslot].qs[d0]));
                const float dk = __half2float(__ldg(&kv_k[kslot].d[ge >> 2]));
                const int* vp = reinterpret_cast<const int*>(&v2);
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 0]) =
                    __floats2half2_rn((float) (int8_t) (vp[0] & 0xFF) * dk, (float) (int8_t) ((vp[0] >> 8) & 0xFF) * dk);
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 2]) =
                    __floats2half2_rn((float) (int8_t) ((vp[0] >> 16) & 0xFF) * dk,
                                      (float) (int8_t) (vp[0] >> 24) * dk);
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 4]) =
                    __floats2half2_rn((float) (int8_t) (vp[1] & 0xFF) * dk, (float) (int8_t) ((vp[1] >> 8) & 0xFF) * dk);
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 6]) =
                    __floats2half2_rn((float) (int8_t) ((vp[1] >> 16) & 0xFF) * dk,
                                      (float) (int8_t) (vp[1] >> 24) * dk);
            } else {
                *reinterpret_cast<uint4*>(&kv_sh[u][d0]) = make_uint4(0, 0, 0, 0);
            }
        }
        uint2 pv[2];
        float pdv[2];
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = tid + pass * 256;
            const int u = idx >> 4, ge = idx & 15;
            if (u < cnt) {
                const int kslot = (j0 + u) % cap;
                pv[pass] = __ldg(reinterpret_cast<const uint2*>(&kv_v[kslot].qs[ge * 8]));
                pdv[pass] = __half2float(__ldg(&kv_v[kslot].d[ge >> 2]));
            }
        }
        __syncthreads();

        const int jw0 = j0 + warp * 8;
        if (jw0 < hi) {
            float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const int kcol = ks * 8 + c0;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_sh[warp * 8 + g4][kcol]);
                hmma_1688(sc, q_frag[ks][0], q_frag[ks][1], b0);
            }
            const bool ok0 = (jw0 + c0) < hi;
            const bool ok1 = (jw0 + c0 + 1) < hi;
            float rmax0 = fmaxf(ok0 ? sc[0] : -INFINITY, ok1 ? sc[1] : -INFINITY);
            float rmax1 = fmaxf(ok0 ? sc[2] : -INFINITY, ok1 ? sc[3] : -INFINITY);
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));
            const float new_m0 = fmaxf(m_lo, rmax0);
            const float new_m1 = fmaxf(m_hi, rmax1);
            const float alpha0 = (m_lo == -INFINITY) ? 0.0f : __expf(m_lo - new_m0);
            const float alpha1 = (m_hi == -INFINITY) ? 0.0f : __expf(m_hi - new_m1);
            const float e00 = ok0 ? __expf(sc[0] - new_m0) : 0.0f;
            const float e01 = ok1 ? __expf(sc[1] - new_m0) : 0.0f;
            const float e10 = ok0 ? __expf(sc[2] - new_m1) : 0.0f;
            const float e11 = ok1 ? __expf(sc[3] - new_m1) : 0.0f;
            *reinterpret_cast<__half2*>(&p_sh[wg][g4][c0]) = __floats2half2_rn(e00, e01);
            *reinterpret_cast<__half2*>(&p_sh[wg][g4 + 8][c0]) = __floats2half2_rn(e10, e11);
            float rsum0 = e00 + e01;
            float rsum1 = e10 + e11;
            rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
            rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
            rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
            rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
            m_lo = new_m0;
            m_hi = new_m1;
            l_lo = l_lo * alpha0 + rsum0;
            l_hi = l_hi * alpha1 + rsum1;
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
                o_frag[nb][0] *= alpha0;
                o_frag[nb][1] *= alpha0;
                o_frag[nb][2] *= alpha1;
                o_frag[nb][3] *= alpha1;
            }
        }
        __syncthreads();

        for (int pass = 0; pass < 2; ++pass) {
            const int idx = tid + pass * 256;
            const int u = idx >> 4, ge = idx & 15, d0 = ge * 8;
            if (u < cnt) {
                const int* vp = reinterpret_cast<const int*>(&pv[pass]);
                const float dv = pdv[pass];
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 0]) =
                    __floats2half2_rn((float) (int8_t) (vp[0] & 0xFF) * dv, (float) (int8_t) ((vp[0] >> 8) & 0xFF) * dv);
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 2]) =
                    __floats2half2_rn((float) (int8_t) ((vp[0] >> 16) & 0xFF) * dv,
                                      (float) (int8_t) (vp[0] >> 24) * dv);
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 4]) =
                    __floats2half2_rn((float) (int8_t) (vp[1] & 0xFF) * dv, (float) (int8_t) ((vp[1] >> 8) & 0xFF) * dv);
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 6]) =
                    __floats2half2_rn((float) (int8_t) ((vp[1] >> 16) & 0xFF) * dv,
                                      (float) (int8_t) (vp[1] >> 24) * dv);
            } else {
                *reinterpret_cast<uint4*>(&kv_sh[u][d0]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        if (jw0 < hi) {
            const int k0 = warp * 8 + c0;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&p_sh[wg][g4][c0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&p_sh[wg][g4 + 8][c0]);
            if (j0 + 32 <= hi) {
#pragma unroll
                for (int nb = 0; nb < 16; ++nb) {
                    const int dcol = nb * 8 + g4;
                    const __half2 vb = __halves2half2(kv_sh[k0][dcol], kv_sh[k0 + 1][dcol]);
                    hmma_1688(o_frag[nb], a0, a1, *reinterpret_cast<const uint32_t*>(&vb));
                }
            } else {
                // This row's key end falls inside the tile: its shorter-range V entries must be zero, as the
                // single-row kernel's `u < cnt` staging does. Keys before hi are the shared tile's exact values.
                const int gk0 = j0 + k0;
                const bool keep0 = gk0 < hi;
                const bool keep1 = gk0 + 1 < hi;
#pragma unroll
                for (int nb = 0; nb < 16; ++nb) {
                    const int dcol = nb * 8 + g4;
                    const __half h0 = keep0 ? kv_sh[k0][dcol] : __ushort_as_half(0);
                    const __half h1 = keep1 ? kv_sh[k0 + 1][dcol] : __ushort_as_half(0);
                    const __half2 vb = __halves2half2(h0, h1);
                    hmma_1688(o_frag[nb], a0, a1, *reinterpret_cast<const uint32_t*>(&vb));
                }
            }
        }
        __syncthreads();
    }

    if (l4 == 0) {
        ml_sh[wg][g4][0] = m_lo;
        ml_sh[wg][g4][1] = l_lo;
        ml_sh[wg][g4 + 8][0] = m_hi;
        ml_sh[wg][g4 + 8][1] = l_hi;
    }
    for (int idx = tid; idx < 2 * 16 * 128; idx += 256) {
        const int sl = idx >> 11, rem = idx & 2047;
        o_sh[sl][rem >> 7][rem & 127] = 0.0f;
    }
    __syncthreads();

    const int wb = slot * 4;
    const float gm0 = fmaxf(fmaxf(ml_sh[wb + 0][g4][0], ml_sh[wb + 1][g4][0]),
                            fmaxf(ml_sh[wb + 2][g4][0], ml_sh[wb + 3][g4][0]));
    const float gm1 = fmaxf(fmaxf(ml_sh[wb + 0][g4 + 8][0], ml_sh[wb + 1][g4 + 8][0]),
                            fmaxf(ml_sh[wb + 2][g4 + 8][0], ml_sh[wb + 3][g4 + 8][0]));
    const float sc0 = (l_lo > 0.f) ? __expf(m_lo - gm0) : 0.f;
    const float sc1 = (l_hi > 0.f) ? __expf(m_hi - gm1) : 0.f;
    for (int w = 0; w < 4; ++w) {
        if (warp == w && (l_lo > 0.f || l_hi > 0.f)) {
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
                const int d0 = nb * 8 + c0;
                o_sh[slot][g4][d0] += o_frag[nb][0] * sc0;
                o_sh[slot][g4][d0 + 1] += o_frag[nb][1] * sc0;
                o_sh[slot][g4 + 8][d0] += o_frag[nb][2] * sc1;
                o_sh[slot][g4 + 8][d0 + 1] += o_frag[nb][3] * sc1;
            }
        }
        __syncthreads();
    }
    if (warp == 0) {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
            const int d0 = nb * 8 + c0;
            const int m0 = t * NH + g4, m1 = t * NH + g4 + 8;
            part_o[((size_t) m0 * nparts + sp) * 128 + d0] = o_sh[slot][g4][d0];
            part_o[((size_t) m0 * nparts + sp) * 128 + d0 + 1] = o_sh[slot][g4][d0 + 1];
            part_o[((size_t) m1 * nparts + sp) * 128 + d0] = o_sh[slot][g4 + 8][d0];
            part_o[((size_t) m1 * nparts + sp) * 128 + d0 + 1] = o_sh[slot][g4 + 8][d0 + 1];
        }
        if (l4 == 0) {
            float gl0 = 0.f, gl1 = 0.f;
            for (int w = 0; w < 4; ++w) {
                if (ml_sh[wb + w][g4][1] > 0.f) gl0 += ml_sh[wb + w][g4][1] * __expf(ml_sh[wb + w][g4][0] - gm0);
                if (ml_sh[wb + w][g4 + 8][1] > 0.f)
                    gl1 += ml_sh[wb + w][g4 + 8][1] * __expf(ml_sh[wb + w][g4 + 8][0] - gm1);
            }
            const int m0 = t * NH + g4, m1 = t * NH + g4 + 8;
            part_ml[((size_t) m0 * nparts + sp) * 2 + 0] = gm0;
            part_ml[((size_t) m0 * nparts + sp) * 2 + 1] = gl0;
            part_ml[((size_t) m1 * nparts + sp) * 2 + 0] = gm1;
            part_ml[((size_t) m1 * nparts + sp) * 2 + 1] = gl1;
        }
    }
}

template <int NH, int TT>
__global__ void __launch_bounds__(128) k_attn_q8_gqa_split_t2(const float* __restrict__ q,
                                                                const KvQ8* __restrict__ kv_k,
                                                                const KvQ8* __restrict__ kv_v, int cap, int pos0,
                                                                const int* __restrict__ pos0p,
                                                                int window, int nparts, float* __restrict__ part_o,
                                                                float* __restrict__ part_ml) {
    const int tg = blockIdx.x, sp = blockIdx.y;
    const int t0 = tg * TT;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int p0 = pos0p ? *pos0p : pos0;
    const int lo_all = window > 0 ? max(0, p0 + t0 - window + 1) : 0;
    const int hi_all = p0 + t0 + TT;
    const int total = hi_all - lo_all;
    const int chunk = (total + nparts - 1) / nparts;
    const int lo = lo_all + sp * chunk;
    const int hi = min(hi_all, lo + chunk);

    const int g4 = lane >> 2, l4 = lane & 3, c0 = l4 * 2;
    uint32_t q_frag[TT][16][2];
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        const float* qt = q + (size_t) (t0 + t) * NH * 128;
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const int kcol = ks * 8 + c0;
            const __half2 h0 = __floats2half2_rn(qt[g4 * 128 + kcol], qt[g4 * 128 + kcol + 1]);
            const __half2 h1 = __floats2half2_rn(qt[(g4 + 8) * 128 + kcol], qt[(g4 + 8) * 128 + kcol + 1]);
            q_frag[t][ks][0] = *reinterpret_cast<const uint32_t*>(&h0);
            q_frag[t][ks][1] = *reinterpret_cast<const uint32_t*>(&h1);
        }
    }

    float o_frag[TT][16][4];
    float m_lo[TT], m_hi[TT], l_lo[TT], l_hi[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        m_lo[t] = -INFINITY; m_hi[t] = -INFINITY;
        l_lo[t] = 0.0f; l_hi[t] = 0.0f;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb)
#pragma unroll
            for (int i = 0; i < 4; ++i) o_frag[t][nb][i] = 0.0f;
    }

    __shared__ __half kv_sh[32][136];
    __shared__ __half p_sh[4][TT][16][8];
    __shared__ float ml_sh[4][16][2];

    const int u_sub = tid >> 4, g16 = tid & 15;
    for (int j0 = lo; j0 < hi; j0 += 32) {
        const int cnt = min(32, hi - j0);
        for (int base_u = 0; base_u < 32; base_u += 8) {
            const int u = base_u + u_sub, d0 = g16 * 8;
            if (u < cnt) {
                const int slot = (j0 + u) % cap;
                const uint2 v2 = __ldg(reinterpret_cast<const uint2*>(&kv_k[slot].qs[d0]));
                const float dk = __half2float(__ldg(&kv_k[slot].d[g16 >> 2]));
                const int* vp = reinterpret_cast<const int*>(&v2);
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 0]) =
                    __floats2half2_rn((float) (int8_t) (vp[0] & 0xFF) * dk, (float) (int8_t) ((vp[0] >> 8) & 0xFF) * dk);
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 2]) =
                    __floats2half2_rn((float) (int8_t) ((vp[0] >> 16) & 0xFF) * dk, (float) (int8_t) (vp[0] >> 24) * dk);
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 4]) =
                    __floats2half2_rn((float) (int8_t) (vp[1] & 0xFF) * dk, (float) (int8_t) ((vp[1] >> 8) & 0xFF) * dk);
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 6]) =
                    __floats2half2_rn((float) (int8_t) ((vp[1] >> 16) & 0xFF) * dk, (float) (int8_t) (vp[1] >> 24) * dk);
            } else {
                *reinterpret_cast<uint4*>(&kv_sh[u][d0]) = make_uint4(0, 0, 0, 0);
            }
        }
        uint2 pv[4];
        float pdv[4];
#pragma unroll
        for (int bu = 0; bu < 4; ++bu) {
            const int u = bu * 8 + u_sub;
            if (u < cnt) {
                const int slot = (j0 + u) % cap;
                pv[bu] = __ldg(reinterpret_cast<const uint2*>(&kv_v[slot].qs[g16 * 8]));
                pdv[bu] = __half2float(__ldg(&kv_v[slot].d[g16 >> 2]));
            }
        }
        __syncthreads();

        const int jw0 = j0 + warp * 8;
        if (jw0 < hi) {
            float sc[TT][4];
#pragma unroll
            for (int t = 0; t < TT; ++t)
#pragma unroll
                for (int i = 0; i < 4; ++i) sc[t][i] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const int kcol = ks * 8 + c0;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_sh[warp * 8 + g4][kcol]);
#pragma unroll
                for (int t = 0; t < TT; ++t) hmma_1688(sc[t], q_frag[t][ks][0], q_frag[t][ks][1], b0);
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const int qpos = p0 + t0 + t;
                const int j_lo_t = window > 0 ? max(0, qpos - window + 1) : 0;
                const int j_hi_t = qpos + 1;
                const int j0c = jw0 + c0;
                const bool ok0 = (j0c >= j_lo_t && j0c < j_hi_t);
                const bool ok1 = (j0c + 1 >= j_lo_t && j0c + 1 < j_hi_t);
                float rmax0 = fmaxf(ok0 ? sc[t][0] : -INFINITY, ok1 ? sc[t][1] : -INFINITY);
                float rmax1 = fmaxf(ok0 ? sc[t][2] : -INFINITY, ok1 ? sc[t][3] : -INFINITY);
                rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
                rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
                rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
                rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));
                const float nm0 = fmaxf(m_lo[t], rmax0), nm1 = fmaxf(m_hi[t], rmax1);
                const float a0 = (m_lo[t] == -INFINITY) ? 0.f : __expf(m_lo[t] - nm0);
                const float a1 = (m_hi[t] == -INFINITY) ? 0.f : __expf(m_hi[t] - nm1);
                const float e00 = ok0 ? __expf(sc[t][0] - nm0) : 0.f;
                const float e01 = ok1 ? __expf(sc[t][1] - nm0) : 0.f;
                const float e10 = ok0 ? __expf(sc[t][2] - nm1) : 0.f;
                const float e11 = ok1 ? __expf(sc[t][3] - nm1) : 0.f;
                *reinterpret_cast<__half2*>(&p_sh[warp][t][g4][c0]) = __floats2half2_rn(e00, e01);
                *reinterpret_cast<__half2*>(&p_sh[warp][t][g4 + 8][c0]) = __floats2half2_rn(e10, e11);
                float rs0 = e00 + e01, rs1 = e10 + e11;
                rs0 += __shfl_xor_sync(0xffffffffu, rs0, 1);
                rs0 += __shfl_xor_sync(0xffffffffu, rs0, 2);
                rs1 += __shfl_xor_sync(0xffffffffu, rs1, 1);
                rs1 += __shfl_xor_sync(0xffffffffu, rs1, 2);
                m_lo[t] = nm0; m_hi[t] = nm1;
                l_lo[t] = l_lo[t] * a0 + rs0;
                l_hi[t] = l_hi[t] * a1 + rs1;
#pragma unroll
                for (int nb = 0; nb < 16; ++nb) {
                    o_frag[t][nb][0] *= a0; o_frag[t][nb][1] *= a0;
                    o_frag[t][nb][2] *= a1; o_frag[t][nb][3] *= a1;
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int bu = 0; bu < 4; ++bu) {
            const int u = bu * 8 + u_sub, d0 = g16 * 8;
            if (u < cnt) {
                const int* vp = reinterpret_cast<const int*>(&pv[bu]);
                const float dv = pdv[bu];
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 0]) =
                    __floats2half2_rn((float) (int8_t) (vp[0] & 0xFF) * dv, (float) (int8_t) ((vp[0] >> 8) & 0xFF) * dv);
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 2]) =
                    __floats2half2_rn((float) (int8_t) ((vp[0] >> 16) & 0xFF) * dv, (float) (int8_t) (vp[0] >> 24) * dv);
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 4]) =
                    __floats2half2_rn((float) (int8_t) (vp[1] & 0xFF) * dv, (float) (int8_t) ((vp[1] >> 8) & 0xFF) * dv);
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 6]) =
                    __floats2half2_rn((float) (int8_t) ((vp[1] >> 16) & 0xFF) * dv, (float) (int8_t) (vp[1] >> 24) * dv);
            } else {
                *reinterpret_cast<uint4*>(&kv_sh[u][d0]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        if (jw0 < hi) {
            const int k0 = warp * 8 + c0;
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
                const int dcol = nb * 8 + g4;
                const __half2 vb = __halves2half2(kv_sh[k0][dcol], kv_sh[k0 + 1][dcol]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&vb);
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&p_sh[warp][t][g4][c0]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&p_sh[warp][t][g4 + 8][c0]);
                    hmma_1688(o_frag[t][nb], a0, a1, b0);
                }
            }
        }
        __syncthreads();
    }

    float (*o_sh)[128] = reinterpret_cast<float (*)[128]>(kv_sh);
    for (int t = 0; t < TT; ++t) {
        if (l4 == 0) {
            ml_sh[warp][g4][0] = m_lo[t]; ml_sh[warp][g4][1] = l_lo[t];
            ml_sh[warp][g4 + 8][0] = m_hi[t]; ml_sh[warp][g4 + 8][1] = l_hi[t];
        }
        for (int idx = tid; idx < 16 * 128; idx += 128) o_sh[idx >> 7][idx & 127] = 0.0f;
        __syncthreads();
        const float gm0 = fmaxf(fmaxf(ml_sh[0][g4][0], ml_sh[1][g4][0]), fmaxf(ml_sh[2][g4][0], ml_sh[3][g4][0]));
        const float gm1 = fmaxf(fmaxf(ml_sh[0][g4 + 8][0], ml_sh[1][g4 + 8][0]), fmaxf(ml_sh[2][g4 + 8][0], ml_sh[3][g4 + 8][0]));
        const float sc0 = (l_lo[t] > 0.f) ? __expf(m_lo[t] - gm0) : 0.f;
        const float sc1 = (l_hi[t] > 0.f) ? __expf(m_hi[t] - gm1) : 0.f;
        for (int w = 0; w < 4; ++w) {
            if (warp == w && (l_lo[t] > 0.f || l_hi[t] > 0.f)) {
#pragma unroll
                for (int nb = 0; nb < 16; ++nb) {
                    const int d0 = nb * 8 + c0;
                    o_sh[g4][d0] += o_frag[t][nb][0] * sc0; o_sh[g4][d0 + 1] += o_frag[t][nb][1] * sc0;
                    o_sh[g4 + 8][d0] += o_frag[t][nb][2] * sc1; o_sh[g4 + 8][d0 + 1] += o_frag[t][nb][3] * sc1;
                }
            }
            __syncthreads();
        }
        if (warp == 0) {
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
                const int d0 = nb * 8 + c0;
                const int m0 = (t0 + t) * NH + g4, m1 = (t0 + t) * NH + g4 + 8;
                part_o[((size_t) m0 * nparts + sp) * 128 + d0] = o_sh[g4][d0];
                part_o[((size_t) m0 * nparts + sp) * 128 + d0 + 1] = o_sh[g4][d0 + 1];
                part_o[((size_t) m1 * nparts + sp) * 128 + d0] = o_sh[g4 + 8][d0];
                part_o[((size_t) m1 * nparts + sp) * 128 + d0 + 1] = o_sh[g4 + 8][d0 + 1];
            }
            if (l4 == 0) {
                float gl0 = 0.f, gl1 = 0.f;
                for (int w = 0; w < 4; ++w) {
                    if (ml_sh[w][g4][1] > 0.f) gl0 += ml_sh[w][g4][1] * __expf(ml_sh[w][g4][0] - gm0);
                    if (ml_sh[w][g4 + 8][1] > 0.f) gl1 += ml_sh[w][g4 + 8][1] * __expf(ml_sh[w][g4 + 8][0] - gm1);
                }
                const int m0 = (t0 + t) * NH + g4, m1 = (t0 + t) * NH + g4 + 8;
                part_ml[((size_t) m0 * nparts + sp) * 2 + 0] = gm0;
                part_ml[((size_t) m0 * nparts + sp) * 2 + 1] = gl0;
                part_ml[((size_t) m1 * nparts + sp) * 2 + 0] = gm1;
                part_ml[((size_t) m1 * nparts + sp) * 2 + 1] = gl1;
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ unsigned tc_pack_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ void tc_ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
__device__ __forceinline__ void tc_ldmatrix_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                                 unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
__device__ __forceinline__ void tc_mma_f16_k8(float& c0, float& c1, float& c2, float& c3, unsigned a0, unsigned a1,
                                              unsigned b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(b0));
}
__device__ __forceinline__ unsigned tc_smem_u32(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ int tc_swizzle_c(int r, int c) { return c ^ (r & 7); }

// Tensor-core FlashDecoding (NInfer-style) sharing KV across all 16 query heads and up to RPC consecutive rows of
// a verification/decode chunk, with software KV prefetch + ldmatrix.sync.x4 + exp2f.
// Parameterized by tile length KN (32 for 2-CTA/SM occupancy at deep full-attention, 64 for <=32-tile/wide runs)
// and MIN_CTAS launch_bounds.
template <int KN, int RPC, int WM, int WN, int MIN_CTAS>
__global__ void __launch_bounds__(WM * WN * 32, MIN_CTAS)
k_attn_q8_tc_64(const float* __restrict__ q, const KvQ8* __restrict__ kv_k,
                                const KvQ8* __restrict__ kv_v, int cap, int rows, int pos0,
                                const int* __restrict__ pos0p, int window, int nparts, float* __restrict__ part_o,
                                float* __restrict__ part_ml) {
    constexpr int kD = 128, kGroup = 16, kChunks = 16;
    constexpr int kWarps = WM * WN, kThreads = kWarps * 32;
    constexpr int kRowsPerWarp = RPC / WM, kNPerWarp = KN / WN, kNTiles = kNPerWarp / 8;
    constexpr int kTotalChunks = KN * kChunks, kChunksPerThread = kTotalChunks / kThreads;
    constexpr float kLog2e = 1.44269504088896340736f;

    const int row_group = blockIdx.x, split = blockIdx.y;
    const int row0 = row_group * RPC;
    if (row0 >= rows) return;
    const int p0 = pos0p ? *pos0p : pos0;
    const int rows_valid = min(RPC, rows - row0);
    const int min_pos = p0 + row0, max_pos = p0 + row0 + rows_valid - 1;
    const int lo_all = window > 0 ? max(0, min_pos - window + 1) : 0;
    const int hi_all = max_pos + 1;
    const int n_all = hi_all - lo_all, n_tiles = (n_all + KN - 1) / KN;
    const int active = min(nparts, max(1, n_tiles));

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp / WN, wn = warp % WN, gid = lane >> 2, tig = lane & 3;
    if (split >= active || n_all <= 0) {
        if (wn == 0 && tig == 0) {
            for (int rm = 0; rm < kRowsPerWarp; ++rm) {
                const int tok = row0 + wm * kRowsPerWarp + rm;
                if (tok < rows) {
                    const int m0 = tok * kGroup + gid, m1 = m0 + 8;
                    part_ml[((size_t) m0 * nparts + split) * 2 + 0] = -INFINITY;
                    part_ml[((size_t) m0 * nparts + split) * 2 + 1] = 0.f;
                    part_ml[((size_t) m1 * nparts + split) * 2 + 0] = -INFINITY;
                    part_ml[((size_t) m1 * nparts + split) * 2 + 1] = 0.f;
                }
            }
        }
        return;
    }

    const int base_tiles = n_tiles / active, rem_tiles = n_tiles % active;
    const int my_tiles = base_tiles + (split < rem_tiles ? 1 : 0);
    const int first_tile = split * base_tiles + min(split, rem_tiles);
    const int lo = lo_all + first_tile * KN, hi = min(hi_all, lo + my_tiles * KN);
    const int max_q_lo = window > 0 ? max(0, max_pos - window + 1) : 0;

    extern __shared__ __align__(16) unsigned char tc_smem_raw[];
    __half* k_s = reinterpret_cast<__half*>(tc_smem_raw);
    __half* v_s = k_s + KN * kD;

    unsigned q_reg[kRowsPerWarp][16][2];
#pragma unroll
    for (int rm = 0; rm < kRowsPerWarp; ++rm) {
        const int tok = row0 + wm * kRowsPerWarp + rm;
        if (tok < rows) {
            const float* q0 = q + ((size_t) tok * kGroup + gid) * kD;
            const float* q1 = q + ((size_t) tok * kGroup + gid + 8) * kD;
#pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const int c = ks * 8 + tig * 2;
                q_reg[rm][ks][0] = tc_pack_h2(q0[c] * kLog2e, q0[c + 1] * kLog2e);
                q_reg[rm][ks][1] = tc_pack_h2(q1[c] * kLog2e, q1[c + 1] * kLog2e);
            }
        } else {
#pragma unroll
            for (int ks = 0; ks < 16; ++ks) { q_reg[rm][ks][0] = 0u; q_reg[rm][ks][1] = 0u; }
        }
    }

    float m_stat[kRowsPerWarp][2], l_stat[kRowsPerWarp][2], o_acc[kRowsPerWarp][16][4];
#pragma unroll
    for (int rm = 0; rm < kRowsPerWarp; ++rm) {
        m_stat[rm][0] = m_stat[rm][1] = -INFINITY;
        l_stat[rm][0] = l_stat[rm][1] = 0.f;
#pragma unroll
        for (int ds = 0; ds < 16; ++ds) o_acc[rm][ds][0] = o_acc[rm][ds][1] = o_acc[rm][ds][2] = o_acc[rm][ds][3] = 0.f;
    }

    uint2 pk_raw[kChunksPerThread], pv_raw[kChunksPerThread];
    __half pk_sc[kChunksPerThread], pv_sc[kChunksPerThread];
    const auto prefetch_kv = [&](int tile, int count) {
#pragma unroll
        for (int p = 0; p < kChunksPerThread; ++p) {
            const int idx = tid + p * kThreads, r = idx / kChunks, c = idx % kChunks;
            if (r < count) {
                const int raw_pos = tile + r;
                const int slot = (window == 0) ? raw_pos : (raw_pos % cap);
                pk_raw[p] = __ldg(reinterpret_cast<const uint2*>(&kv_k[slot].qs[c * 8]));
                pk_sc[p] = __ldg(&kv_k[slot].d[c >> 2]);
                pv_raw[p] = __ldg(reinterpret_cast<const uint2*>(&kv_v[slot].qs[c * 8]));
                pv_sc[p] = __ldg(&kv_v[slot].d[c >> 2]);
            } else {
                pk_raw[p] = make_uint2(0, 0);
                pk_sc[p] = __float2half(0.f);
                pv_raw[p] = make_uint2(0, 0);
                pv_sc[p] = __float2half(0.f);
            }
        }
    };
    const auto dequant8 = [](uint2 raw, __half sc_h) -> uint4 {
        const float sc = __half2float(sc_h);
        const int* vp = reinterpret_cast<const int*>(&raw);
        uint4 out;
        __half2* hh = reinterpret_cast<__half2*>(&out);
        hh[0] = __floats2half2_rn((float) (int8_t) (vp[0] & 0xFF) * sc, (float) (int8_t) ((vp[0] >> 8) & 0xFF) * sc);
        hh[1] = __floats2half2_rn((float) (int8_t) ((vp[0] >> 16) & 0xFF) * sc, (float) (int8_t) (vp[0] >> 24) * sc);
        hh[2] = __floats2half2_rn((float) (int8_t) (vp[1] & 0xFF) * sc, (float) (int8_t) ((vp[1] >> 8) & 0xFF) * sc);
        hh[3] = __floats2half2_rn((float) (int8_t) ((vp[1] >> 16) & 0xFF) * sc, (float) (int8_t) (vp[1] >> 24) * sc);
        return out;
    };
    const auto store_kv = [&]() {
#pragma unroll
        for (int p = 0; p < kChunksPerThread; ++p) {
            const int idx = tid + p * kThreads, r = idx / kChunks, c = idx % kChunks, sw = tc_swizzle_c(r, c);
            *reinterpret_cast<uint4*>(k_s + r * kD + sw * 8) = dequant8(pk_raw[p], pk_sc[p]);
            *reinterpret_cast<uint4*>(v_s + r * kD + sw * 8) = dequant8(pv_raw[p], pv_sc[p]);
        }
    };

    const int n_base = wn * kNPerWarp;
    prefetch_kv(lo, min(KN, hi - lo));
    for (int tile = lo; tile < hi; tile += KN) {
        const int count = min(KN, hi - tile);
        store_kv();
        __syncthreads();
        if (tile + KN < hi) prefetch_kv(tile + KN, min(KN, hi - (tile + KN)));

        float s_acc[kRowsPerWarp][kNTiles][4];
#pragma unroll
        for (int rm = 0; rm < kRowsPerWarp; ++rm)
#pragma unroll
            for (int nt = 0; nt < kNTiles; ++nt) s_acc[rm][nt][0] = s_acc[rm][nt][1] = s_acc[rm][nt][2] = s_acc[rm][nt][3] = 0.f;

#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
            const int n_row = n_base + nt * 8 + (lane & 7), k_group = (lane >> 3) & 3;
#pragma unroll
            for (int kg = 0; kg < 16; kg += 4) {
                unsigned b0, b1, b2, b3;
                tc_ldmatrix_x4(b0, b1, b2, b3, tc_smem_u32(k_s + n_row * kD + tc_swizzle_c(n_row, kg + k_group) * 8));
#pragma unroll
                for (int rm = 0; rm < kRowsPerWarp; ++rm) {
                    tc_mma_f16_k8(s_acc[rm][nt][0], s_acc[rm][nt][1], s_acc[rm][nt][2], s_acc[rm][nt][3],
                                  q_reg[rm][kg + 0][0], q_reg[rm][kg + 0][1], b0);
                    tc_mma_f16_k8(s_acc[rm][nt][0], s_acc[rm][nt][1], s_acc[rm][nt][2], s_acc[rm][nt][3],
                                  q_reg[rm][kg + 1][0], q_reg[rm][kg + 1][1], b1);
                    tc_mma_f16_k8(s_acc[rm][nt][0], s_acc[rm][nt][1], s_acc[rm][nt][2], s_acc[rm][nt][3],
                                  q_reg[rm][kg + 2][0], q_reg[rm][kg + 2][1], b2);
                    tc_mma_f16_k8(s_acc[rm][nt][0], s_acc[rm][nt][1], s_acc[rm][nt][2], s_acc[rm][nt][3],
                                  q_reg[rm][kg + 3][0], q_reg[rm][kg + 3][1], b3);
                }
            }
        }

        const bool need_mask = (tile + KN - 1 > min_pos) || (tile + count < tile + KN) || (tile < max_q_lo);
        unsigned p_frag[kRowsPerWarp][kNTiles][2];
#pragma unroll
        for (int rm = 0; rm < kRowsPerWarp; ++rm) {
            const int tok = row0 + wm * kRowsPerWarp + rm;
            const int q_pos = tok < rows ? (p0 + tok) : -1;
            const int q_lo = (window > 0 && tok < rows) ? max(0, q_pos - window + 1) : 0;
            float m_loc0 = -INFINITY, m_loc1 = -INFINITY;
            if (need_mask) {
#pragma unroll
                for (int nt = 0; nt < kNTiles; ++nt) {
                    const int k0 = tile + n_base + nt * 8 + 2 * tig, k1 = k0 + 1;
                    if (k0 < q_lo || k0 > q_pos || k0 >= hi) { s_acc[rm][nt][0] = -INFINITY; s_acc[rm][nt][2] = -INFINITY; }
                    if (k1 < q_lo || k1 > q_pos || k1 >= hi) { s_acc[rm][nt][1] = -INFINITY; s_acc[rm][nt][3] = -INFINITY; }
                    m_loc0 = fmaxf(m_loc0, fmaxf(s_acc[rm][nt][0], s_acc[rm][nt][1]));
                    m_loc1 = fmaxf(m_loc1, fmaxf(s_acc[rm][nt][2], s_acc[rm][nt][3]));
                }
            } else {
#pragma unroll
                for (int nt = 0; nt < kNTiles; ++nt) {
                    m_loc0 = fmaxf(m_loc0, fmaxf(s_acc[rm][nt][0], s_acc[rm][nt][1]));
                    m_loc1 = fmaxf(m_loc1, fmaxf(s_acc[rm][nt][2], s_acc[rm][nt][3]));
                }
            }
            m_loc0 = fmaxf(m_loc0, __shfl_xor_sync(0xffffffffu, m_loc0, 1));
            m_loc0 = fmaxf(m_loc0, __shfl_xor_sync(0xffffffffu, m_loc0, 2));
            m_loc1 = fmaxf(m_loc1, __shfl_xor_sync(0xffffffffu, m_loc1, 1));
            m_loc1 = fmaxf(m_loc1, __shfl_xor_sync(0xffffffffu, m_loc1, 2));
            const float mn0 = fmaxf(m_stat[rm][0], m_loc0), mn1 = fmaxf(m_stat[rm][1], m_loc1);
            const float a0 = (m_stat[rm][0] == -INFINITY) ? 0.f : exp2f(m_stat[rm][0] - mn0);
            const float a1 = (m_stat[rm][1] == -INFINITY) ? 0.f : exp2f(m_stat[rm][1] - mn1);
            m_stat[rm][0] = mn0;
            m_stat[rm][1] = mn1;
            float l_loc0 = 0.f, l_loc1 = 0.f;
#pragma unroll
            for (int nt = 0; nt < kNTiles; ++nt) {
                const float p00 = (s_acc[rm][nt][0] == -INFINITY) ? 0.f : exp2f(s_acc[rm][nt][0] - mn0);
                const float p01 = (s_acc[rm][nt][1] == -INFINITY) ? 0.f : exp2f(s_acc[rm][nt][1] - mn0);
                const float p10 = (s_acc[rm][nt][2] == -INFINITY) ? 0.f : exp2f(s_acc[rm][nt][2] - mn1);
                const float p11 = (s_acc[rm][nt][3] == -INFINITY) ? 0.f : exp2f(s_acc[rm][nt][3] - mn1);
                l_loc0 += p00 + p01;
                l_loc1 += p10 + p11;
                p_frag[rm][nt][0] = tc_pack_h2(p00, p01);
                p_frag[rm][nt][1] = tc_pack_h2(p10, p11);
            }
            l_loc0 += __shfl_xor_sync(0xffffffffu, l_loc0, 1);
            l_loc0 += __shfl_xor_sync(0xffffffffu, l_loc0, 2);
            l_loc1 += __shfl_xor_sync(0xffffffffu, l_loc1, 1);
            l_loc1 += __shfl_xor_sync(0xffffffffu, l_loc1, 2);
            l_stat[rm][0] = l_stat[rm][0] * a0 + l_loc0;
            l_stat[rm][1] = l_stat[rm][1] * a1 + l_loc1;
#pragma unroll
            for (int ds = 0; ds < 16; ++ds) {
                o_acc[rm][ds][0] *= a0;
                o_acc[rm][ds][1] *= a0;
                o_acc[rm][ds][2] *= a1;
                o_acc[rm][ds][3] *= a1;
            }
        }

#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
            const int v_row = n_base + nt * 8 + (lane & 7), d_group = (lane >> 3) & 3;
#pragma unroll
            for (int dg = 0; dg < 16; dg += 4) {
                unsigned b0, b1, b2, b3;
                tc_ldmatrix_x4_t(b0, b1, b2, b3, tc_smem_u32(v_s + v_row * kD + tc_swizzle_c(v_row, dg + d_group) * 8));
#pragma unroll
                for (int rm = 0; rm < kRowsPerWarp; ++rm) {
                    tc_mma_f16_k8(o_acc[rm][dg + 0][0], o_acc[rm][dg + 0][1], o_acc[rm][dg + 0][2],
                                  o_acc[rm][dg + 0][3], p_frag[rm][nt][0], p_frag[rm][nt][1], b0);
                    tc_mma_f16_k8(o_acc[rm][dg + 1][0], o_acc[rm][dg + 1][1], o_acc[rm][dg + 1][2],
                                  o_acc[rm][dg + 1][3], p_frag[rm][nt][0], p_frag[rm][nt][1], b1);
                    tc_mma_f16_k8(o_acc[rm][dg + 2][0], o_acc[rm][dg + 2][1], o_acc[rm][dg + 2][2],
                                  o_acc[rm][dg + 2][3], p_frag[rm][nt][0], p_frag[rm][nt][1], b2);
                    tc_mma_f16_k8(o_acc[rm][dg + 3][0], o_acc[rm][dg + 3][1], o_acc[rm][dg + 3][2],
                                  o_acc[rm][dg + 3][3], p_frag[rm][nt][0], p_frag[rm][nt][1], b3);
                }
            }
        }
        __syncthreads();
    }

    const float inv_log2e = 1.0f / kLog2e;
    if constexpr (WN == 1) {
#pragma unroll
        for (int rm = 0; rm < kRowsPerWarp; ++rm) {
            const int tok = row0 + wm * kRowsPerWarp + rm;
            if (tok >= rows) continue;
            const int m0_idx = tok * kGroup + gid, m1_idx = m0_idx + 8;
            float* po0 = part_o + ((size_t) m0_idx * nparts + split) * 128;
            float* po1 = part_o + ((size_t) m1_idx * nparts + split) * 128;
#pragma unroll
            for (int ds = 0; ds < 16; ++ds) {
                const int d = ds * 8 + 2 * tig;
                *reinterpret_cast<float2*>(po0 + d) = make_float2(o_acc[rm][ds][0], o_acc[rm][ds][1]);
                *reinterpret_cast<float2*>(po1 + d) = make_float2(o_acc[rm][ds][2], o_acc[rm][ds][3]);
            }
            if (tig == 0) {
                part_ml[((size_t) m0_idx * nparts + split) * 2 + 0] = m_stat[rm][0] * inv_log2e;
                part_ml[((size_t) m0_idx * nparts + split) * 2 + 1] = l_stat[rm][0];
                part_ml[((size_t) m1_idx * nparts + split) * 2 + 0] = m_stat[rm][1] * inv_log2e;
                part_ml[((size_t) m1_idx * nparts + split) * 2 + 1] = l_stat[rm][1];
            }
        }
    } else {
        float* ml_s = reinterpret_cast<float*>(tc_smem_raw);
        float* o_s = ml_s + kWarps * kRowsPerWarp * kGroup * 2;
#pragma unroll
        for (int rm = 0; rm < kRowsPerWarp; ++rm) {
            const int base_m = ((wm * WN + wn) * kRowsPerWarp + rm) * kGroup;
            if (tig == 0) {
                ml_s[(base_m + gid) * 2 + 0] = m_stat[rm][0];
                ml_s[(base_m + gid) * 2 + 1] = l_stat[rm][0];
                ml_s[(base_m + gid + 8) * 2 + 0] = m_stat[rm][1];
                ml_s[(base_m + gid + 8) * 2 + 1] = l_stat[rm][1];
            }
            float* os0 = o_s + (base_m + gid) * kD;
            float* os1 = o_s + (base_m + gid + 8) * kD;
#pragma unroll
            for (int ds = 0; ds < 16; ++ds) {
                const int d = ds * 8 + 2 * tig;
                *reinterpret_cast<float2*>(os0 + d) = make_float2(o_acc[rm][ds][0], o_acc[rm][ds][1]);
                *reinterpret_cast<float2*>(os1 + d) = make_float2(o_acc[rm][ds][2], o_acc[rm][ds][3]);
            }
        }
        __syncthreads();
        if (wn == 0) {
#pragma unroll
            for (int rm = 0; rm < kRowsPerWarp; ++rm) {
                const int tok = row0 + wm * kRowsPerWarp + rm;
                if (tok >= rows) continue;
#pragma unroll
                for (int h_off = 0; h_off < 2; ++h_off) {
                    const int h_loc = gid + h_off * 8;
                    float mg = -INFINITY;
#pragma unroll
                    for (int w = 0; w < WN; ++w)
                        mg = fmaxf(mg, ml_s[(((wm * WN + w) * kRowsPerWarp + rm) * kGroup + h_loc) * 2]);
                    float lg = 0.f, ws[WN];
#pragma unroll
                    for (int w = 0; w < WN; ++w) {
                        const int bm = ((wm * WN + w) * kRowsPerWarp + rm) * kGroup + h_loc;
                        const float mw = ml_s[bm * 2];
                        ws[w] = (mw == -INFINITY) ? 0.f : exp2f(mw - mg);
                        lg += ml_s[bm * 2 + 1] * ws[w];
                    }
                    const int m_idx = tok * kGroup + h_loc;
                    float* od = part_o + ((size_t) m_idx * nparts + split) * 128;
#pragma unroll
                    for (int ds = 0; ds < 16; ++ds) {
                        const int d = ds * 8 + 2 * tig;
                        float a0 = 0.f, a1 = 0.f;
#pragma unroll
                        for (int w = 0; w < WN; ++w) {
                            const int bm = ((wm * WN + w) * kRowsPerWarp + rm) * kGroup + h_loc;
                            const float2 v = *reinterpret_cast<const float2*>(o_s + bm * kD + d);
                            a0 += v.x * ws[w];
                            a1 += v.y * ws[w];
                        }
                        *reinterpret_cast<float2*>(od + d) = make_float2(a0, a1);
                    }
                    if (tig == 0) {
                        part_ml[((size_t) m_idx * nparts + split) * 2 + 0] = mg * inv_log2e;
                        part_ml[((size_t) m_idx * nparts + split) * 2 + 1] = lg;
                    }
                }
            }
        }
    }
}

template <int KN, int RPC, int WM, int WN, int MIN_CTAS>
static void launch_attn_q8_tc_64(const float* q, const KvQ8* kv_k, const KvQ8* kv_v, int cap, int rows, int pos0,
                                 const int* pos0p, int window, int nparts, float* part_o, float* part_ml,
                                 cudaStream_t s) {
    constexpr int kWarps = WM * WN, kRowsPerWarp = RPC / WM;
    constexpr size_t smem_kv = (size_t) 2 * KN * 128 * sizeof(__half);
    constexpr size_t smem_red = (WN > 1) ? (size_t) kWarps * kRowsPerWarp * 16 * 130 * sizeof(float) : 0;
    constexpr size_t smem = smem_kv > smem_red ? smem_kv : smem_red;
    const dim3 grid((rows + RPC - 1) / RPC, nparts);
    k_attn_q8_tc_64<KN, RPC, WM, WN, MIN_CTAS><<<grid, kWarps * 32, smem, s>>>(
        q, kv_k, kv_v, cap, rows, pos0, pos0p, window, nparts, part_o, part_ml);
    ck(cudaGetLastError(), "attn_q8_tc_split");
}

void attn_q8_tc_split(const float* q, const KvQ8* kv_k, const KvQ8* kv_v, int cap, int rows, int nhead, int pos0,
                      int window, int nparts, float* part_o, float* part_ml, cudaStream_t s, const int* pos0p) {
    if (nhead != 16) {
        attn_q8_fast_split(q, kv_k, kv_v, cap, rows, nhead, pos0, window, nparts, part_o, part_ml, s, pos0p);
        return;
    }
    // For full-attention (window == 0), KN=32 halves SMEM (16 KB) & reduces register pressure so 2 CTAs/SM run
    // concurrently across nparts=136 splits (256 threads/SM, zero spilling), while sliding/RPC=8 uses KN=64 or 32.
    if (window == 0 && nparts >= 68) {
        if (rows == 1) launch_attn_q8_tc_64<32, 1, 1, 4, 2>(q, kv_k, kv_v, cap, rows, pos0, pos0p, window, nparts, part_o, part_ml, s);
        else if (rows == 2) launch_attn_q8_tc_64<32, 2, 2, 2, 2>(q, kv_k, kv_v, cap, rows, pos0, pos0p, window, nparts, part_o, part_ml, s);
        else launch_attn_q8_tc_64<32, 4, 4, 1, 2>(q, kv_k, kv_v, cap, rows, pos0, pos0p, window, nparts, part_o, part_ml, s);
    } else {
        if (rows == 1) launch_attn_q8_tc_64<64, 1, 1, 4, 1>(q, kv_k, kv_v, cap, rows, pos0, pos0p, window, nparts, part_o, part_ml, s);
        else if (rows == 2) launch_attn_q8_tc_64<64, 2, 2, 2, 1>(q, kv_k, kv_v, cap, rows, pos0, pos0p, window, nparts, part_o, part_ml, s);
        else if (rows <= 4) launch_attn_q8_tc_64<64, 4, 4, 1, 1>(q, kv_k, kv_v, cap, rows, pos0, pos0p, window, nparts, part_o, part_ml, s);
        else launch_attn_q8_tc_64<64, 8, 8, 1, 1>(q, kv_k, kv_v, cap, rows, pos0, pos0p, window, nparts, part_o, part_ml, s);
    }
}

void attn_q8_gqa_split(const float* q, const KvQ8* kv_k, const KvQ8* kv_v, int cap, int rows, int nhead, int pos0,
                       int window, int nparts, float* part_o, float* part_ml, cudaStream_t s, const int* pos0p,
                       unsigned pair_ok) {
    if (nhead == 16) {
        const unsigned paired = pair_ok & (rows >= 2 ? ((1u << (rows / 2)) - 1u) : 0u);
        if (paired) {
            k_attn_q8_gqa_split_pair<16><<<dim3(rows / 2, nparts), 256, 0, s>>>(
                q, kv_k, kv_v, cap, pos0, pos0p, nparts, part_o, part_ml, paired);
            ck(cudaGetLastError(), "attn_q8_gqa_split_pair");
        }
        unsigned skip = 0;
        for (int i = 0; i < rows / 2; ++i)
            if (paired & (1u << i)) skip |= 3u << (2 * i);
        const unsigned all = rows >= 32 ? 0xFFFFFFFFu : ((1u << rows) - 1u);
        if (skip != all) {
            k_attn_q8_gqa_split<16, 32><<<dim3(rows, nparts), 128, 0, s>>>(
                q, kv_k, kv_v, cap, pos0, pos0p, window, nparts, part_o, part_ml, skip);
            ck(cudaGetLastError(), "attn_q8_gqa_split");
        }
    } else {
        attn_q8_fast_split(q, kv_k, kv_v, cap, rows, nhead, pos0, window, nparts, part_o, part_ml, s, pos0p);
    }
}

__global__ void k_attn_q8_fast_merge(const float* __restrict__ part_o, const float* __restrict__ part_ml,
                                     int nparts, float* __restrict__ out) {
    const int m = blockIdx.x, d = threadIdx.x;
    const size_t base = (size_t) m * nparts;
    __shared__ float s_m[256], s_l[256];
    for (int p = d; p < nparts; p += blockDim.x) {
        s_m[p] = part_ml[(base + p) * 2 + 0];
        s_l[p] = part_ml[(base + p) * 2 + 1];
    }
    __syncthreads();
    float gmax = -INFINITY;
    for (int p = 0; p < nparts; ++p) gmax = fmaxf(gmax, s_m[p]);
    float gl = 0.f, acc = 0.f;
    for (int p = 0; p < nparts; ++p) {
        const float l = s_l[p];
        if (l > 0.f) {
            const float w = __expf(s_m[p] - gmax);
            gl += l * w;
            acc += part_o[(base + p) * 128 + d] * w;
        }
    }
    out[(size_t) m * 128 + d] = gl > 0.f ? acc / gl : 0.f;
}
void attn_q8_fast_merge(const float* part_o, const float* part_ml, int rows, int nhead, int nparts, float* out,
                        cudaStream_t s) {
    k_attn_q8_fast_merge<<<rows * nhead, 128, 0, s>>>(part_o, part_ml, nparts, out);
    ck(cudaGetLastError(), "attn_q8_fast_merge");
}

__global__ void k_attn_q8_fast_merge_gate_q8(const float* __restrict__ part_o, const float* __restrict__ part_ml,
                                             const float* __restrict__ gate, int nparts, block_q8_1* __restrict__ q) {
    const int m = blockIdx.x, d = threadIdx.x;
    const size_t base = (size_t) m * nparts;
    __shared__ float s_m[256], s_l[256];
    for (int p = d; p < nparts; p += blockDim.x) {
        s_m[p] = part_ml[(base + p) * 2 + 0];
        s_l[p] = part_ml[(base + p) * 2 + 1];
    }
    __syncthreads();
    float gmax = -INFINITY;
    for (int p = 0; p < nparts; ++p) gmax = fmaxf(gmax, s_m[p]);
    float gl = 0.f, acc = 0.f;
    for (int p = 0; p < nparts; ++p) {
        const float l = s_l[p];
        if (l > 0.f) {
            const float w = __expf(s_m[p] - gmax);
            gl += l * w;
            acc += part_o[(base + p) * 128 + d] * w;
        }
    }
    const float out_v = gl > 0.f ? acc / gl : 0.f;
    const float g = gate[(size_t) m * 128 + d];
    const float xi = out_v * (1.0f / (1.0f + expf(-g)));
    const float amax = wmaxf(fabsf(xi)), sum = wsum(xi);
    const float ds = amax / 127.0f;
    block_q8_1& y = q[(size_t) m * 4 + (d >> 5)];
    y.qs[d & 31] = amax == 0.f ? 0 : (int8_t) roundf(xi / ds);
    if ((d & 31) == 0) y.ds = make_half2(__float2half(ds), __float2half(sum));
}
void attn_q8_fast_merge_gate_q8(const float* part_o, const float* part_ml, const float* gate, int rows, int nhead,
                                int nparts, void* q8, cudaStream_t s) {
    k_attn_q8_fast_merge_gate_q8<<<rows * nhead, 128, 0, s>>>(part_o, part_ml, gate, nparts, (block_q8_1*) q8);
    ck(cudaGetLastError(), "attn_q8_fast_merge_gate_q8");
}

__global__ void k_attn_gate_quant_q8(const float* __restrict__ attn_o, const float* __restrict__ gate,
                                     block_q8_1* __restrict__ q) {
    const int m = blockIdx.x, d = threadIdx.x;
    const float g = gate[(size_t) m * 128 + d];
    const float xi = attn_o[(size_t) m * 128 + d] * (1.0f / (1.0f + expf(-g)));
    const float amax = wmaxf(fabsf(xi)), sum = wsum(xi);
    const float ds = amax / 127.0f;
    block_q8_1& y = q[(size_t) m * 4 + (d >> 5)];
    y.qs[d & 31] = amax == 0.f ? 0 : (int8_t) roundf(xi / ds);
    if ((d & 31) == 0) y.ds = make_half2(__float2half(ds), __float2half(sum));
}
void attn_gate_quant_q8(const float* attn_o, const float* gate, int rows, int nhead, int hd, void* q8, cudaStream_t s) {
    if (hd != 128) throw std::runtime_error("attn_gate_quant_q8: expected hd == 128");
    k_attn_gate_quant_q8<<<rows * nhead, 128, 0, s>>>(attn_o, gate, (block_q8_1*) q8);
    ck(cudaGetLastError(), "attn_gate_quant_q8");
}

__global__ void k_allreduce2_peer(float* __restrict__ b0, float* __restrict__ b1, size_t n) {
    if ((n & 3) == 0) {
        const size_t n4 = n >> 2;
        float4* p0 = reinterpret_cast<float4*>(b0);
        float4* p1 = reinterpret_cast<float4*>(b1);
        for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
            const float4 a = p0[i], b = p1[i];
            const float4 s = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
            p0[i] = s;
            p1[i] = s;
        }
        return;
    }
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float s = b0[i] + b1[i];
        b0[i] = s;
        b1[i] = s;
    }
}
void allreduce2_peer(float* b0, float* b1, size_t n, cudaStream_t s) {
    const size_t work = (n & 3) == 0 ? (n >> 2) : n;
    int blocks = (int) ((work + 255) / 256);
    if (blocks > 1024) blocks = 1024;
    k_allreduce2_peer<<<blocks, 256, 0, s>>>(b0, b1, n);
    ck(cudaGetLastError(), "allreduce2_peer");
}


// ------------------------------------------------------------------ prefill helpers (dequant weights to f16, f16 activations)
__global__ void k_deq_q4k_full(const uint8_t* __restrict__ src, __half* __restrict__ dst) {
    const int bi = blockIdx.x, within = threadIdx.x;
    const block_q4_K* b = (const block_q4_K*) src + bi;
    const int sub = within / 32;
    float sc, mn;
    q4k_scale_min(b->scales, sub, sc, mn);
    const int g = within / 64, rem = within % 64;
    const int byte = g * 32 + (rem % 32), shift = (rem / 32) * 4;
    const float q = (float) ((b->qs[byte] >> shift) & 0xF);
    const float d = __half2float(__low2half(b->dm));
    const float dmin = __half2float(__high2half(b->dm));
    dst[(size_t) bi * 256 + within] = __float2half(d * sc * q - dmin * mn);
}
__global__ void k_deq_q6k_full(const uint8_t* __restrict__ src, __half* __restrict__ dst) {
    const int bi = blockIdx.x, within = threadIdx.x;
    const block_q6_K* b = (const block_q6_K*) src + bi;
    const int sb = within / 16, p = within % 16;
    const int r = sb / 2, col = (sb % 2) * 16 + p;
    const int g = r / 4, sq = (r / 2) % 2, half = r % 2;
    const int qlb = b->ql[g * 64 + half * 32 + col];
    const int qhb = b->qh[g * 32 + col];
    const int lo = (qlb >> (4 * sq)) & 0xF;
    const int hi = (qhb >> (2 * (r % 4))) & 3;
    const int q = (lo | (hi << 4)) - 32;
    const int sc = (int8_t) b->scales[sb];
    dst[(size_t) bi * 256 + within] = __float2half(__half2float(b->d) * (float) sc * (float) q);
}
__global__ void k_deq_q40_full(const uint8_t* __restrict__ src, __half* __restrict__ dst, int nblocks) {
    const int bi = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (bi >= nblocks) return;
    const int within = threadIdx.x & 31;
    const block_q4_0* b = (const block_q4_0*) src + bi;
    const uint8_t byte = b->qs[within % 16];
    const int nib = within < 16 ? (byte & 0xF) : (byte >> 4);
    dst[(size_t) bi * 32 + within] = __float2half(__half2float(b->d) * (float) (nib - 8));
}
__global__ void k_deq_q80_full(const uint8_t* __restrict__ src, __half* __restrict__ dst, int nblocks) {
    const int bi = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (bi >= nblocks) return;
    const int within = threadIdx.x & 31;
    const block_q8_0* b = (const block_q8_0*) src + bi;
    dst[(size_t) bi * 32 + within] = __float2half(__half2float(b->d) * (float) b->qs[within]);
}
__global__ void k_deq_q20_full(const uint8_t* __restrict__ src, __half* __restrict__ dst, int nblocks) {
    const int bi = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (bi >= nblocks) return;
    const int e = threadIdx.x & 63;
    const block_q2_0* b = (const block_q2_0*) src + bi;
    const int q = (b->qs[e >> 2] >> ((e & 3) * 2)) & 3;
    dst[(size_t) bi * 64 + e] = __float2half((float) (q - 1) * __half2float(b->d));
}
__global__ void k_deq_q2k_full(const uint8_t* __restrict__ src, __half* __restrict__ dst) {
    const int bi = blockIdx.x, within = threadIdx.x;
    const block_q2_K* b = (const block_q2_K*) src + bi;
    const int n = within >> 7, rem128 = within & 127;
    const int j = rem128 >> 5, rem32 = rem128 & 31;
    const int is = n * 8 + j * 2 + (rem32 >> 4);
    const uint8_t sc = b->scales[is];
    const float dl = __half2float(__low2half(b->dm)) * (float) (sc & 0xF);
    const float ml = __half2float(__high2half(b->dm)) * (float) (sc >> 4);
    const int q = (b->qs[n * 32 + rem32] >> (2 * j)) & 3;
    dst[(size_t) bi * 256 + within] = __float2half(dl * (float) q - ml);
}
__global__ void k_deq_q3k_full(const uint8_t* __restrict__ src, __half* __restrict__ dst) {
    const int bi = blockIdx.x, within = threadIdx.x;
    const block_q3_K* b = (const block_q3_K*) src + bi;
    const int n = within >> 7, rem128 = within & 127;
    const int jj = rem128 >> 5, t = rem128 & 31;
    const int is = n * 8 + jj * 2 + (t >= 16 ? 1 : 0);
    uint32_t aux[4];
    memcpy(aux, b->scales, 12);
    const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu, tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    const int8_t sc8 = (int8_t) ((aux[is >> 2] >> (8 * (is & 3))) & 0xFF);
    const float dl = __half2float(b->d) * (float) (sc8 - 32);
    const int q2 = (b->qs[n * 32 + t] >> (2 * jj)) & 3;
    const uint8_t m = (uint8_t) (1u << (n * 4 + jj));
    const int q = q2 - ((b->hmask[t] & m) ? 0 : 4);
    dst[(size_t) bi * 256 + within] = __float2half(dl * (float) q);
}
__global__ void k_deq_iq4xs_full(const uint8_t* __restrict__ src, __half* __restrict__ dst) {
    const int bi = blockIdx.x, within = threadIdx.x;
    const block_iq4_xs* b = (const block_iq4_xs*) src + bi;
    const int ib = within >> 5, rem = within & 31;
    const int ls = ((b->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((b->scales_h >> (2 * ib)) & 3) << 4);
    const float dl = __half2float(b->d) * (float) (ls - 32);
    const uint8_t byte = b->qs[ib * 16 + (rem & 15)];
    const int idx = (rem < 16) ? (byte & 0xF) : (byte >> 4);
    dst[(size_t) bi * 256 + within] = __float2half(dl * (float) kvalues_iq4nl[idx]);
}
__global__ void k_deq_iq4nl_full(const uint8_t* __restrict__ src, __half* __restrict__ dst, int nblocks) {
    const int bi = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (bi >= nblocks) return;
    const int within = threadIdx.x & 31;
    const block_iq4_nl* b = (const block_iq4_nl*) src + bi;
    const uint8_t byte = b->qs[within & 15];
    const int idx = (within < 16) ? (byte & 0xF) : (byte >> 4);
    dst[(size_t) bi * 32 + within] = __float2half(__half2float(b->d) * (float) kvalues_iq4nl[idx]);
}
template <GgmlType TYPE>
__global__ void k_deq_iq_grid32_full(const uint8_t* __restrict__ src, __half* __restrict__ dst, int nblocks) {
    // 256 threads = 8 blocks of 32 threads; each thread writes 8 values (1 grid entry).
    const int bi = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (bi >= nblocks) return;
    const int g32 = threadIdx.x & 31;
    const int ib = g32 >> 2, l = g32 & 3;
    __half* out = dst + (size_t) bi * 256 + g32 * 8;
    if constexpr (TYPE == T_IQ2_XXS) {
        const block_iq2_xxs* b = (const block_iq2_xxs*) src + bi;
        const uint32_t w0 = (uint32_t) fnx::get_int_b2(b->qs + 4 * ib, 0);
        const uint32_t aux = (uint32_t) fnx::get_int_b2(b->qs + 4 * ib, 1);
        const float db = __half2float(b->d) * (0.5f + (float) (aux >> 28)) * 0.25f;
        const uint8_t* grid = (const uint8_t*) (iq2xxs_grid + ((w0 >> (8 * l)) & 0xFF));
        const uint8_t signs = ksigns_iq2xs[(aux >> (7 * l)) & 127];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            out[j] = __float2half(db * (float) grid[j] * ((signs & kmask_iq2xs[j]) ? -1.f : 1.f));
    } else if constexpr (TYPE == T_IQ2_XS) {
        const block_iq2_xs* b = (const block_iq2_xs*) src + bi;
        const float db = __half2float(b->d) * (0.5f + (float) ((l < 2) ? (b->scales[ib] & 0xF) : (b->scales[ib] >> 4))) * 0.25f;
        const uint16_t q = b->qs[4 * ib + l];
        const uint8_t* grid = (const uint8_t*) (iq2xs_grid + (q & 511));
        const uint8_t signs = ksigns_iq2xs[q >> 9];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            out[j] = __float2half(db * (float) grid[j] * ((signs & kmask_iq2xs[j]) ? -1.f : 1.f));
    } else if constexpr (TYPE == T_IQ2_S) {
        const block_iq2_s* b = (const block_iq2_s*) src + bi;
        const float db = __half2float(b->d) * (0.5f + (float) ((l < 2) ? (b->scales[ib] & 0xF) : (b->scales[ib] >> 4))) * 0.25f;
        const int idx = b->qs[4 * ib + l] | ((b->qh[ib] << (8 - 2 * l)) & 0x300);
        const uint8_t* grid = (const uint8_t*) (iq2s_grid + idx);
        const uint8_t signs = b->qs[QK_K / 8 + 4 * ib + l];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            out[j] = __float2half(db * (float) grid[j] * ((signs & kmask_iq2xs[j]) ? -1.f : 1.f));
    } else if constexpr (TYPE == T_IQ3_XXS) {
        const block_iq3_xxs* b = (const block_iq3_xxs*) src + bi;
        const uint8_t* qs = b->qs + 8 * ib;
        uint32_t aux;
        memcpy(&aux, b->qs + QK_K / 4 + 4 * ib, 4);
        const float db = __half2float(b->d) * (0.5f + (float) (aux >> 28)) * 0.5f;
        const uint8_t signs = ksigns_iq2xs[(aux >> (7 * l)) & 127];
        const uint8_t* g1 = (const uint8_t*) (iq3xxs_grid + qs[2 * l + 0]);
        const uint8_t* g2 = (const uint8_t*) (iq3xxs_grid + qs[2 * l + 1]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            out[j + 0] = __float2half(db * (float) g1[j] * ((signs & kmask_iq2xs[j + 0]) ? -1.f : 1.f));
            out[j + 4] = __float2half(db * (float) g2[j] * ((signs & kmask_iq2xs[j + 4]) ? -1.f : 1.f));
        }
    } else if constexpr (TYPE == T_IQ3_S) {
        const block_iq3_s* b = (const block_iq3_s*) src + bi;
        const uint8_t* qs = b->qs + 8 * ib;
        const uint8_t* signs = b->signs + 4 * ib;
        const int sc = (ib & 1) ? (b->scales[ib >> 1] >> 4) : (b->scales[ib >> 1] & 0xF);
        const float db = __half2float(b->d) * (float) (1 + 2 * sc);
        const uint8_t qh = b->qh[ib];
        const uint8_t* g1 = (const uint8_t*) (iq3s_grid + (qs[2 * l + 0] | ((qh << (8 - 2 * l)) & 256)));
        const uint8_t* g2 = (const uint8_t*) (iq3s_grid + (qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            out[j + 0] = __float2half(db * (float) g1[j] * ((signs[l] & kmask_iq2xs[j + 0]) ? -1.f : 1.f));
            out[j + 4] = __float2half(db * (float) g2[j] * ((signs[l] & kmask_iq2xs[j + 4]) ? -1.f : 1.f));
        }
    } else if constexpr (TYPE == T_IQ1_S) {
        const block_iq1_s* b = (const block_iq1_s*) src + bi;
        const uint16_t qh = b->qh[ib];
        const float dl = __half2float(b->d) * (float) (2 * ((qh >> 12) & 7) + 1);
        const float delta = (qh & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA;
        const uint32_t grid = iq1s_grid_gpu[b->qs[4 * ib + l] | (((qh >> (3 * l)) & 7) << 8)];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int sh = (j < 4) ? (8 * j) : (8 * (j - 4) + 4);
            const int g = (int) ((grid >> sh) & 0xF) - 1;
            out[j] = __float2half(dl * ((float) g + delta));
        }
    } else if constexpr (TYPE == T_IQ1_M) {
        const block_iq1_m* b = (const block_iq1_m*) src + bi;
        const uint16_t* sc = (const uint16_t*) b->scales;
        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        const float d = __half2float(scale.f16);
        const int sh = 6 * (ib & 1) + (l >= 2 ? 3 : 0);
        const float dl = d * (float) (2 * ((sc[ib >> 1] >> sh) & 0x7) + 1);
        const uint8_t qs = b->qs[4 * ib + l];
        const uint8_t qh = b->qh[2 * ib + (l >> 1)];
        const int idx = qs | ((l & 1) ? ((qh << 4) & 0x700) : ((qh << 8) & 0x700));
        const float delta = (qh & ((l & 1) ? 0x80 : 0x08)) ? -IQ1S_DELTA : IQ1S_DELTA;
        const uint32_t grid = iq1s_grid_gpu[idx];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int sh = (j < 4) ? (8 * j) : (8 * (j - 4) + 4);
            const int g = (int) ((grid >> sh) & 0xF) - 1;
            out[j] = __float2half(dl * ((float) g + delta));
        }
    }
}
void dequant_matrix_f16(const void* src, uint32_t type, size_t nblocks, __half* dst, cudaStream_t s) {
    if (type == T_Q4_K) k_deq_q4k_full<<<(unsigned) nblocks, 256, 0, s>>>((const uint8_t*) src, dst);
    else if (type == T_Q6_K) k_deq_q6k_full<<<(unsigned) nblocks, 256, 0, s>>>((const uint8_t*) src, dst);
    else if (type == T_Q4_0) k_deq_q40_full<<<(unsigned) ((nblocks + 7) / 8), 256, 0, s>>>((const uint8_t*) src, dst, (int) nblocks);
    else if (type == T_Q8_0) k_deq_q80_full<<<(unsigned) ((nblocks + 7) / 8), 256, 0, s>>>((const uint8_t*) src, dst, (int) nblocks);
    else if (type == T_Q2_0) k_deq_q20_full<<<(unsigned) ((nblocks + 3) / 4), 256, 0, s>>>((const uint8_t*) src, dst, (int) nblocks);
    else if (type == T_Q2_K) k_deq_q2k_full<<<(unsigned) nblocks, 256, 0, s>>>((const uint8_t*) src, dst);
    else if (type == T_Q3_K) k_deq_q3k_full<<<(unsigned) nblocks, 256, 0, s>>>((const uint8_t*) src, dst);
    else if (type == T_IQ4_XS) k_deq_iq4xs_full<<<(unsigned) nblocks, 256, 0, s>>>((const uint8_t*) src, dst);
    else if (type == T_IQ4_NL) k_deq_iq4nl_full<<<(unsigned) ((nblocks + 7) / 8), 256, 0, s>>>((const uint8_t*) src, dst, (int) nblocks);
    else if (type == T_IQ2_XXS) k_deq_iq_grid32_full<T_IQ2_XXS><<<(unsigned) ((nblocks + 7) / 8), 256, 0, s>>>((const uint8_t*) src, dst, (int) nblocks);
    else if (type == T_IQ2_XS) k_deq_iq_grid32_full<T_IQ2_XS><<<(unsigned) ((nblocks + 7) / 8), 256, 0, s>>>((const uint8_t*) src, dst, (int) nblocks);
    else if (type == T_IQ2_S) k_deq_iq_grid32_full<T_IQ2_S><<<(unsigned) ((nblocks + 7) / 8), 256, 0, s>>>((const uint8_t*) src, dst, (int) nblocks);
    else if (type == T_IQ3_XXS) k_deq_iq_grid32_full<T_IQ3_XXS><<<(unsigned) ((nblocks + 7) / 8), 256, 0, s>>>((const uint8_t*) src, dst, (int) nblocks);
    else if (type == T_IQ3_S) k_deq_iq_grid32_full<T_IQ3_S><<<(unsigned) ((nblocks + 7) / 8), 256, 0, s>>>((const uint8_t*) src, dst, (int) nblocks);
    else if (type == T_IQ1_S) k_deq_iq_grid32_full<T_IQ1_S><<<(unsigned) ((nblocks + 7) / 8), 256, 0, s>>>((const uint8_t*) src, dst, (int) nblocks);
    else if (type == T_IQ1_M) k_deq_iq_grid32_full<T_IQ1_M><<<(unsigned) ((nblocks + 7) / 8), 256, 0, s>>>((const uint8_t*) src, dst, (int) nblocks);
    else throw std::runtime_error("dequant_matrix_f16: unsupported weight type " + std::to_string(type));
    ck(cudaGetLastError(), "dequant_matrix_f16");
}

__global__ void k_rmsnorm_to_f16(const float* __restrict__ x, __half* __restrict__ xh, int n,
                                 const float* __restrict__ w, float eps, int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + (size_t) row * n;
    __half* yr = xh + (size_t) row * n;
    __shared__ float sh[32];
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = xr[i]; ss += v * v; }
    const float inv = rsqrtf(block_sum(ss, sh) / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = __float2half(xr[i] * inv * (w ? w[i] : 1.0f));
}
void rmsnorm_to_f16(const float* x, __half* xh, int rows, int n, const float* w, float eps, cudaStream_t s) {
    k_rmsnorm_to_f16<<<rows, 256, 0, s>>>(x, xh, n, w, eps, rows);
    ck(cudaGetLastError(), "rmsnorm_to_f16");
}

__global__ void k_swiglu_to_f16(const float* __restrict__ g, const float* __restrict__ u, __half* __restrict__ out,
                                int n, int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* gr = g + (size_t) row * n, *ur = u + (size_t) row * n;
    __half* orow = out + (size_t) row * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float x = gr[i];
        orow[i] = __float2half((x / (1.0f + expf(-x))) * ur[i]);
    }
}
void swiglu_to_f16(const float* g, const float* u, __half* out, int rows, int n, cudaStream_t s) {
    k_swiglu_to_f16<<<rows, 256, 0, s>>>(g, u, out, n, rows);
    ck(cudaGetLastError(), "swiglu_to_f16");
}

__global__ void k_embed_lookup(const uint8_t* __restrict__ table, uint32_t type, size_t row_stride, int ncols,
                               int lo, int hi, const uint32_t* __restrict__ ids, float* __restrict__ out) {
    const int row = blockIdx.x;
    const uint32_t id = ids[row];
    float* dst = out + (size_t) row * ncols;
    if ((int) id < lo || (int) id >= hi) {
        for (int c = threadIdx.x; c < ncols; c += blockDim.x) dst[c] = 0.f;
        return;
    }
    const uint8_t* base = table + (size_t) (id - (uint32_t) lo) * row_stride;
    for (int c = threadIdx.x; c < ncols; c += blockDim.x) dst[c] = dequant_at(base, type, c);
}
void embed_lookup_rows(const uint8_t* table, uint32_t type, size_t row_stride, int ncols, int lo, int hi,
                       const uint32_t* ids, int rows, float* out, cudaStream_t s) {
    k_embed_lookup<<<rows, 256, 0, s>>>(table, type, row_stride, ncols, lo, hi, ids, out);
    ck(cudaGetLastError(), "embed_lookup_rows");
}


__global__ void k_store_ring_rows(float* __restrict__ dst, const float* __restrict__ src, int rows, int pos,
                                  const int* __restrict__ pos0p, int cap, int row_floats) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int p0 = pos0p ? *pos0p : pos;
    const int slot = (p0 + r) % cap;
    float* d = dst + (size_t) slot * row_floats;
    const float* s = src + (size_t) r * row_floats;
    for (int i = threadIdx.x; i < row_floats; i += blockDim.x) d[i] = s[i];
}
void store_ring_rows(float* dst, const float* src, int rows, int pos, int cap, int row_floats, cudaStream_t s,
                     const int* pos0p) {
    k_store_ring_rows<<<rows, 256, 0, s>>>(dst, src, rows, pos, pos0p, cap, row_floats);
    ck(cudaGetLastError(), "store_ring_rows");
}

// Drafter non-causal 16:1 GQA ring attention (reads FP32 ring KV directly into SMEM, no gather_ring/Sgemm)
template <int GROUP, int BK>
__global__ void __launch_bounds__(GROUP * 32) k_drafter_attn_f32_ring(
    const float* __restrict__ q, const float* __restrict__ kv_k, const float* __restrict__ kv_v, int cap, int rows,
    int nhead, int nkv, int pos0, const int* __restrict__ pos0p, int window, int nparts, float* __restrict__ part_o,
    float* __restrict__ part_ml) {
    const int tkh = blockIdx.x, sp = blockIdx.y;
    const int t = tkh / nkv, kh = tkh % nkv;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = kh * GROUP + w;
    const int p0 = pos0p ? *pos0p : pos0;
    const int qpos = p0 + t;
    const int lo_all = max(0, qpos - window + 1);
    const int hi_all = p0 + rows;
    const int total = hi_all - lo_all;
    const int chunk = (total + nparts - 1) / nparts;
    const int lo = lo_all + sp * chunk;
    const int hi = min(hi_all, lo + chunk);

    const int m = t * nhead + h;
    const float* qp = q + (size_t) m * 128;
    float qv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = qp[lane + 32 * i];

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    float mw = -INFINITY, lw = 0.f;

    __shared__ float k_sh[BK][128];
    __shared__ float v_sh[BK][128];
    const int kd = nkv * 128;
    const int kh_off = kh * 128;

    for (int j0 = lo; j0 < hi; j0 += BK) {
        const int cnt = min(BK, hi - j0);
        const int n_elems = cnt * 128;
        for (int idx = threadIdx.x; idx < n_elems; idx += GROUP * 32) {
            const int u = idx >> 7, d = idx & 127;
            const int slot = (j0 + u) % cap;
            k_sh[u][d] = kv_k[(size_t) slot * kd + kh_off + d];
            v_sh[u][d] = kv_v[(size_t) slot * kd + kh_off + d];
        }
        __syncthreads();
        for (int u = 0; u < cnt; ++u) {
            float dot = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) dot += qv[i] * k_sh[u][lane + 32 * i];
#pragma unroll
            for (int o = 16; o; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
            const float mnew = fmaxf(mw, dot);
            const float alpha = mw == -INFINITY ? 0.f : expf(mw - mnew);
            const float p = expf(dot - mnew);
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = acc[i] * alpha + p * v_sh[u][lane + 32 * i];
            lw = lw * alpha + p;
            mw = mnew;
        }
        __syncthreads();
    }

    float* op = part_o + ((size_t) m * nparts + sp) * 128;
#pragma unroll
    for (int i = 0; i < 4; ++i) op[lane + 32 * i] = acc[i];
    if (lane == 0) {
        part_ml[((size_t) m * nparts + sp) * 2 + 0] = mw;
        part_ml[((size_t) m * nparts + sp) * 2 + 1] = lw;
    }
}

// DFlash2 drafter's sliding-window block attention on tensor cores (sm_75+), ported from the release engine's
// FP16 TC sliding-window kernel: one CTA per (kv head, split), two warps covering the block's rows x group heads
// as 16-row mma tiles (mma.m16n8k8, ldmatrix with XOR-swizzled shared memory). Q arrives pre-scaled by the prep
// pass's 1/sqrt(hd); K/V are read from the F32 ring and rounded to F16 at staging. The block's own rows are keys
// for every query (hi = pos0 + rows, as the scalar kernel reads them) and each row's window floor is its own
// position. Partials use the split-merge layout attn_q8_fast_merge reads; a split with no key tiles writes
// (-inf, 0) so the merge skips it. Natural-exp domain throughout (no log2 folding), matching the scalar kernel.
__device__ __forceinline__ unsigned dswa_pack_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ void dswa_ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                                 unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
__device__ __forceinline__ void dswa_ldmatrix_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                                   unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
__device__ __forceinline__ void dswa_mma_f16_k8(float& c0, float& c1, float& c2, float& c3,
                                                unsigned a0, unsigned a1, unsigned b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(b0));
}
__device__ __forceinline__ unsigned dswa_smem_u32(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

template <int KN>
__global__ void __launch_bounds__(64) k_drafter_attn_tc_swa(
    const float* __restrict__ q, const float* __restrict__ kv_k, const float* __restrict__ kv_v, int cap, int rows,
    int nhead, int nkv, int pos0, const int* __restrict__ pos0p, int window, int nparts, float* __restrict__ part_o,
    float* __restrict__ part_ml) {
    constexpr int kD = 128, kG = 4;             // the drafter: 32 query heads over 8 kv heads, group 4
    constexpr int kChunks = kD / 8, kNTiles = KN / 8;
    const int kh = blockIdx.x, sp = blockIdx.y;
    const int p0 = pos0p ? *pos0p : pos0;
    const int hi_all = p0 + rows;
    const int lo_glob = max(0, p0 - window + 1);
    const int tiles = (hi_all - lo_glob + KN - 1) / KN;
    const int active = min(nparts, max(tiles, 1));

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tig = lane & 3;
    // This warp's two mma rows over the block's (token, head-in-group) enumeration rr = tok*kG + g.
    const int r0 = warp * 16 + gid, r1 = r0 + 8;
    const int tok0 = r0 / kG, qh0 = kh * kG + (r0 % kG);
    const int tok1 = r1 / kG, qh1 = kh * kG + (r1 % kG);
    const bool live0 = tok0 < rows, live1 = tok1 < rows;
    const int qpos0 = p0 + (live0 ? tok0 : rows - 1), qpos1 = p0 + (live1 ? tok1 : rows - 1);

    unsigned q_reg[16][2];
#pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
        const int c = ks * 8 + tig * 2;
        if (live0) {
            const float2 f0 = *reinterpret_cast<const float2*>(q + ((size_t) tok0 * nhead + qh0) * kD + c);
            q_reg[ks][0] = dswa_pack_h2(f0.x, f0.y);
        } else {
            q_reg[ks][0] = 0u;
        }
        if (live1) {
            const float2 f1 = *reinterpret_cast<const float2*>(q + ((size_t) tok1 * nhead + qh1) * kD + c);
            q_reg[ks][1] = dswa_pack_h2(f1.x, f1.y);
        } else {
            q_reg[ks][1] = 0u;
        }
    }

    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    float o_acc[16][4];
#pragma unroll
    for (int ds = 0; ds < 16; ++ds) {
        o_acc[ds][0] = o_acc[ds][1] = o_acc[ds][2] = o_acc[ds][3] = 0.f;
    }

    __shared__ __align__(16) __half k_s[KN * kD], v_s[KN * kD];
    const int kd = nkv * kD;
    const int it0 = (tiles * sp) / active, it1 = (tiles * (sp + 1)) / active;
    for (int it = it0; it < it1; ++it) {
        const int key0 = lo_glob + it * KN;
        const int valid_k = min(KN, hi_all - key0);
        // Stage the tile's keys and values from the ring (slot = position % cap), F32 -> F16 with the XOR swizzle.
        for (int idx = tid; idx < KN * kChunks; idx += 64) {
            const int r = idx / kChunks, c = idx % kChunks, sw = c ^ (r & 7);
            uint4 kk = make_uint4(0, 0, 0, 0), vv = kk;
            if (r < valid_k) {
                const int slot = (key0 + r) % cap;
                const float* kp = kv_k + (size_t) slot * kd + kh * kD + c * 8;
                const float* vp = kv_v + (size_t) slot * kd + kh * kD + c * 8;
                const float4 ka = *reinterpret_cast<const float4*>(kp), kb = *reinterpret_cast<const float4*>(kp + 4);
                const float4 va = *reinterpret_cast<const float4*>(vp), vb = *reinterpret_cast<const float4*>(vp + 4);
                __half2* hk = reinterpret_cast<__half2*>(&kk);
                __half2* hv = reinterpret_cast<__half2*>(&vv);
                hk[0] = __floats2half2_rn(ka.x, ka.y); hk[1] = __floats2half2_rn(ka.z, ka.w);
                hk[2] = __floats2half2_rn(kb.x, kb.y); hk[3] = __floats2half2_rn(kb.z, kb.w);
                hv[0] = __floats2half2_rn(va.x, va.y); hv[1] = __floats2half2_rn(va.z, va.w);
                hv[2] = __floats2half2_rn(vb.x, vb.y); hv[3] = __floats2half2_rn(vb.z, vb.w);
            }
            *reinterpret_cast<uint4*>(k_s + r * kD + sw * 8) = kk;
            *reinterpret_cast<uint4*>(v_s + r * kD + sw * 8) = vv;
        }
        __syncthreads();

        // QK^T for this warp's 16 rows against the tile's KN keys.
        float s_acc[kNTiles][4];
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
            const int nr = nt * 8 + (lane & 7), kg0 = (lane >> 3) & 3;
#pragma unroll
            for (int i = 0; i < 4; ++i) s_acc[nt][i] = 0.f;
#pragma unroll
            for (int kg = 0; kg < 16; kg += 4) {
                unsigned b0, b1, b2, b3;
                dswa_ldmatrix_x4(b0, b1, b2, b3,
                                 dswa_smem_u32(k_s + nr * kD + (kg + kg0 ^ (nr & 7)) * 8));
                dswa_mma_f16_k8(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                q_reg[kg + 0][0], q_reg[kg + 0][1], b0);
                dswa_mma_f16_k8(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                q_reg[kg + 1][0], q_reg[kg + 1][1], b1);
                dswa_mma_f16_k8(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                q_reg[kg + 2][0], q_reg[kg + 2][1], b2);
                dswa_mma_f16_k8(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                q_reg[kg + 3][0], q_reg[kg + 3][1], b3);
            }
        }
        __syncthreads();

        // Mask (past the tile's keys, below a row's window floor, dead rows), then online softmax in natural exp.
        float ml0 = -INFINITY, ml1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
            const int c0 = key0 + nt * 8 + 2 * tig, c1 = c0 + 1;
            if (!(live0 && c0 < key0 + valid_k && c0 >= qpos0 - window + 1)) s_acc[nt][0] = -INFINITY;
            if (!(live0 && c1 < key0 + valid_k && c1 >= qpos0 - window + 1)) s_acc[nt][1] = -INFINITY;
            if (!(live1 && c0 < key0 + valid_k && c0 >= qpos1 - window + 1)) s_acc[nt][2] = -INFINITY;
            if (!(live1 && c1 < key0 + valid_k && c1 >= qpos1 - window + 1)) s_acc[nt][3] = -INFINITY;
            ml0 = fmaxf(ml0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            ml1 = fmaxf(ml1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        ml0 = fmaxf(ml0, __shfl_xor_sync(0xffffffffu, ml0, 1));
        ml0 = fmaxf(ml0, __shfl_xor_sync(0xffffffffu, ml0, 2));
        ml1 = fmaxf(ml1, __shfl_xor_sync(0xffffffffu, ml1, 1));
        ml1 = fmaxf(ml1, __shfl_xor_sync(0xffffffffu, ml1, 2));
        const float mn0 = fmaxf(m0, ml0), mn1 = fmaxf(m1, ml1);
        const float a0 = (m0 == -INFINITY) ? 0.f : expf(m0 - mn0);
        const float a1 = (m1 == -INFINITY) ? 0.f : expf(m1 - mn1);
        m0 = mn0;
        m1 = mn1;
        unsigned pf[kNTiles][2];
        float ll0 = 0.f, ll1 = 0.f;
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
            const float p00 = (s_acc[nt][0] == -INFINITY) ? 0.f : expf(s_acc[nt][0] - mn0);
            const float p01 = (s_acc[nt][1] == -INFINITY) ? 0.f : expf(s_acc[nt][1] - mn0);
            const float p10 = (s_acc[nt][2] == -INFINITY) ? 0.f : expf(s_acc[nt][2] - mn1);
            const float p11 = (s_acc[nt][3] == -INFINITY) ? 0.f : expf(s_acc[nt][3] - mn1);
            ll0 += p00 + p01;
            ll1 += p10 + p11;
            pf[nt][0] = dswa_pack_h2(p00, p01);
            pf[nt][1] = dswa_pack_h2(p10, p11);
        }
        ll0 += __shfl_xor_sync(0xffffffffu, ll0, 1);
        ll0 += __shfl_xor_sync(0xffffffffu, ll0, 2);
        ll1 += __shfl_xor_sync(0xffffffffu, ll1, 1);
        ll1 += __shfl_xor_sync(0xffffffffu, ll1, 2);
        l0 = l0 * a0 + ll0;
        l1 = l1 * a1 + ll1;
#pragma unroll
        for (int ds = 0; ds < 16; ++ds) {
            o_acc[ds][0] *= a0; o_acc[ds][1] *= a0;
            o_acc[ds][2] *= a1; o_acc[ds][3] *= a1;
        }
        // P @ V for the tile's 8-key slice against all 128 output dims.
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
            const int vr = nt * 8 + (lane & 7), dg0 = (lane >> 3) & 3;
#pragma unroll
            for (int dg = 0; dg < 16; dg += 4) {
                unsigned b0, b1, b2, b3;
                dswa_ldmatrix_x4_t(b0, b1, b2, b3,
                                   dswa_smem_u32(v_s + vr * kD + ((dg + dg0) ^ (vr & 7)) * 8));
                dswa_mma_f16_k8(o_acc[dg + 0][0], o_acc[dg + 0][1], o_acc[dg + 0][2], o_acc[dg + 0][3],
                                pf[nt][0], pf[nt][1], b0);
                dswa_mma_f16_k8(o_acc[dg + 1][0], o_acc[dg + 1][1], o_acc[dg + 1][2], o_acc[dg + 1][3],
                                pf[nt][0], pf[nt][1], b1);
                dswa_mma_f16_k8(o_acc[dg + 2][0], o_acc[dg + 2][1], o_acc[dg + 2][2], o_acc[dg + 2][3],
                                pf[nt][0], pf[nt][1], b2);
                dswa_mma_f16_k8(o_acc[dg + 3][0], o_acc[dg + 3][1], o_acc[dg + 3][2], o_acc[dg + 3][3],
                                pf[nt][0], pf[nt][1], b3);
            }
        }
        __syncthreads();
    }

    // Partials in the split-merge layout: part_o[(tok*nhead+qh)*nparts + sp] over 128 dims, part_ml the (m, l) pair.
    const int mi0 = tok0 * nhead + qh0, mi1 = tok1 * nhead + qh1;
    if (tig == 0) {
        part_ml[((size_t) mi0 * nparts + sp) * 2 + 0] = m0;
        part_ml[((size_t) mi0 * nparts + sp) * 2 + 1] = l0;
        part_ml[((size_t) mi1 * nparts + sp) * 2 + 0] = m1;
        part_ml[((size_t) mi1 * nparts + sp) * 2 + 1] = l1;
    }
#pragma unroll
    for (int ds = 0; ds < 16; ++ds) {
        const int d = ds * 8 + 2 * tig;
        *reinterpret_cast<float2*>(part_o + ((size_t) mi0 * nparts + sp) * kD + d) =
            make_float2(o_acc[ds][0], o_acc[ds][1]);
        *reinterpret_cast<float2*>(part_o + ((size_t) mi1 * nparts + sp) * kD + d) =
            make_float2(o_acc[ds][2], o_acc[ds][3]);
    }
}

void drafter_attn_tc_swa(const float* q, const float* kv_k, const float* kv_v, int cap, int rows, int nhead,
                         int nkv, int pos0, const int* pos0p, int window, int nparts, float* part_o, float* part_ml,
                         float* out, cudaStream_t s) {
    if (nhead != 32 || nkv != 8 || rows < 1 || rows > 8 || nparts < 1 || nparts > 32)
        throw std::runtime_error("drafter_attn_tc_swa: unsupported geometry");
    k_drafter_attn_tc_swa<32><<<dim3(nkv, nparts), 64, 0, s>>>(q, kv_k, kv_v, cap, rows, nhead, nkv, pos0, pos0p,
                                                               window, nparts, part_o, part_ml);
    ck(cudaGetLastError(), "drafter_attn_tc_swa");
    attn_q8_fast_merge(part_o, part_ml, rows, nhead, nparts, out, s);
}

void drafter_attn_f32_ring(const float* q, const float* kv_k, const float* kv_v, int cap, int rows, int nhead,
                           int nkv, int pos0, const int* pos0p, int window, int nparts, float* part_o, float* part_ml,
                           float* out, cudaStream_t s) {
    const int group = nhead / nkv;
    if (group == 16) {
        k_drafter_attn_f32_ring<16, 8><<<dim3(rows * nkv, nparts), 512, 0, s>>>(
            q, kv_k, kv_v, cap, rows, nhead, nkv, pos0, pos0p, window, nparts, part_o, part_ml);
    } else if (group == 8) {
        k_drafter_attn_f32_ring<8, 8><<<dim3(rows * nkv, nparts), 256, 0, s>>>(
            q, kv_k, kv_v, cap, rows, nhead, nkv, pos0, pos0p, window, nparts, part_o, part_ml);
    } else if (group == 4) {
        k_drafter_attn_f32_ring<4, 8><<<dim3(rows * nkv, nparts), 128, 0, s>>>(
            q, kv_k, kv_v, cap, rows, nhead, nkv, pos0, pos0p, window, nparts, part_o, part_ml);
    } else {
        throw std::runtime_error("drafter_attn_f32_ring: unsupported GQA group " + std::to_string(group));
    }
    ck(cudaGetLastError(), "drafter_attn_f32_ring");
    attn_q8_fast_merge(part_o, part_ml, rows, nhead, nparts, out, s);
}


// ------------------------------------------------------------------ split Q4_0 layout + q4s_gemv (ported from qwen4 TP2)
__global__ void k_q4_to_q4s(const uint8_t* __restrict__ src, size_t row_stride, int nrows, int ncols, uint4* __restrict__ q4,
                            uint16_t* __restrict__ d4) {
    const int nb = ncols / 32;
    const size_t total = (size_t) nrows * nb;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t) gridDim.x * blockDim.x) {
        const int row = (int) (idx / nb), b = (int) (idx % nb);
        const uint8_t* blk = src + (size_t) row * row_stride + (size_t) b * 18;
        uint16_t db;
        memcpy(&db, blk, 2);
        d4[idx] = db;
        uint4 v;
        memcpy(&v, blk + 2, 16);
        q4[idx] = v;
    }
}
void q4s_convert(const void* src, size_t row_stride, int nrows, int ncols, uint4* q, uint16_t* d, cudaStream_t s) {
    const int nb = ncols / 32;
    const size_t total = (size_t) nrows * nb;
    int blocks = (int) ((total + 255) / 256);
    if (blocks > 4096) blocks = 4096;
    k_q4_to_q4s<<<blocks, 256, 0, s>>>((const uint8_t*) src, row_stride, nrows, ncols, q, d);
    ck(cudaGetLastError(), "q4s_convert");
}

template <int T, int R>
__global__ void __launch_bounds__(256) k_q4s(const uint4* __restrict__ q4, const uint16_t* __restrict__ d4, int rows, int cols,
                                             const block_q8_1* __restrict__ y, float* __restrict__ out, int out_stride) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * R, nb = cols >> 5;
    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;
    for (int b = lane; b < nb; b += 32) {
        int a0[T][4], a1[T][4];
        float da[T], sa[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const block_q8_1* yb = y + (size_t) t * nb + b;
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
            const uint4 w = __ldcs(q4 + (size_t) (row0 + r) * nb + b);
            const float dw = __half2float(__ushort_as_half(__ldcs(d4 + (size_t) (row0 + r) * nb + b)));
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
                acc[r][t] = fmaf(dw, (float) s * da[t] - 8.0f * sa[t], acc[r][t]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && row0 + r < rows) out[(size_t) t * out_stride + row0 + r] = v;
        }
}

template <int T, int R, int TC>
__global__ void __launch_bounds__(256) k_q4s_tc(const uint4* __restrict__ q4, const uint16_t* __restrict__ d4, int rows,
                                                int cols, const block_q8_1* __restrict__ y, float* __restrict__ out,
                                                int out_stride) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * R, nb = cols >> 5;
    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;
    for (int b = lane; b < nb; b += 32) {
        uint4 w[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = min(row0 + r, rows - 1);
            w[r] = __ldcs(q4 + (size_t) row * nb + b);
            dw[r] = __half2float(__ushort_as_half(__ldcs(d4 + (size_t) row * nb + b)));
        }
#pragma unroll
        for (int t0 = 0; t0 < T; t0 += TC) {
            int a0[TC][4], a1[TC][4];
            float da[TC], sa[TC];
#pragma unroll
            for (int tt = 0; tt < TC; ++tt) {
                const int t = min(t0 + tt, T - 1);
                const block_q8_1* yb = y + (size_t) t * nb + b;
                const int* yq = reinterpret_cast<const int*>(yb->qs);
                a0[tt][0] = __ldg(yq + 0); a0[tt][1] = __ldg(yq + 1); a0[tt][2] = __ldg(yq + 2); a0[tt][3] = __ldg(yq + 3);
                a1[tt][0] = __ldg(yq + 4); a1[tt][1] = __ldg(yq + 5); a1[tt][2] = __ldg(yq + 6); a1[tt][3] = __ldg(yq + 7);
                const float2 ds = __half22float2(__ldg(&yb->ds));
                da[tt] = ds.x; sa[tt] = ds.y;
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (row0 + r >= rows) continue;
                const int w0_lo = (int) (w[r].x) & 0x0F0F0F0F, w0_hi = (int) (w[r].x >> 4) & 0x0F0F0F0F;
                const int w1_lo = (int) (w[r].y) & 0x0F0F0F0F, w1_hi = (int) (w[r].y >> 4) & 0x0F0F0F0F;
                const int w2_lo = (int) (w[r].z) & 0x0F0F0F0F, w2_hi = (int) (w[r].z >> 4) & 0x0F0F0F0F;
                const int w3_lo = (int) (w[r].w) & 0x0F0F0F0F, w3_hi = (int) (w[r].w >> 4) & 0x0F0F0F0F;
#pragma unroll
                for (int tt = 0; tt < TC; ++tt) {
                    if (t0 + tt >= T) break;
                    int s = __dp4a(w0_lo, a0[tt][0], 0);
                    s = __dp4a(w0_hi, a1[tt][0], s);
                    s = __dp4a(w1_lo, a0[tt][1], s);
                    s = __dp4a(w1_hi, a1[tt][1], s);
                    s = __dp4a(w2_lo, a0[tt][2], s);
                    s = __dp4a(w2_hi, a1[tt][2], s);
                    s = __dp4a(w3_lo, a0[tt][3], s);
                    s = __dp4a(w3_hi, a1[tt][3], s);
                    acc[r][t0 + tt] = fmaf(dw[r], (float) s * da[tt] - 8.0f * sa[tt], acc[r][t0 + tt]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && row0 + r < rows) out[(size_t) t * out_stride + row0 + r] = v;
        }
}

void q4s_gemv(const Q4S& w, int rows, int cols, const void* y, float* out, int out_stride, int T, cudaStream_t s) {
    if (cols % 32) throw std::runtime_error("q4s_gemv: cols must be multiple of 32");
    if (T < 1 || T > 16) throw std::runtime_error("q4s_gemv: T out of range");
    const block_q8_1* yq = (const block_q8_1*) y;
    if (T <= 8) {
        const int rpw = T <= 2 ? (rows >= 8192 ? 2 : 1) : (rows >= 4096 ? 4 : (rows >= 512 ? 2 : 1));
        const dim3 grid((rows + 8 * rpw - 1) / (8 * rpw));
        auto launch = [&](auto tt) {
            constexpr int TT = decltype(tt)::value;
            if (rpw == 4) k_q4s<TT, 4><<<grid, 256, 0, s>>>(w.q, w.d, rows, cols, yq, out, out_stride);
            else if (rpw == 2) k_q4s<TT, 2><<<grid, 256, 0, s>>>(w.q, w.d, rows, cols, yq, out, out_stride);
            else k_q4s<TT, 1><<<grid, 256, 0, s>>>(w.q, w.d, rows, cols, yq, out, out_stride);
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
            default: break;
        }
    } else {
        const int rpw = rows >= 4096 ? 4 : (rows >= 1024 ? 2 : 1);
        const dim3 grid((rows + 8 * rpw - 1) / (8 * rpw));
        auto launch = [&](auto tt) {
            constexpr int TT = decltype(tt)::value;
            if (rpw == 4) k_q4s_tc<TT, 4, 4><<<grid, 256, 0, s>>>(w.q, w.d, rows, cols, yq, out, out_stride);
            else if (rpw == 2) k_q4s_tc<TT, 2, 4><<<grid, 256, 0, s>>>(w.q, w.d, rows, cols, yq, out, out_stride);
            else k_q4s_tc<TT, 1, 4><<<grid, 256, 0, s>>>(w.q, w.d, rows, cols, yq, out, out_stride);
        };
        switch (T) {
            case 9: launch(std::integral_constant<int, 9>{}); break;
            case 10: launch(std::integral_constant<int, 10>{}); break;
            case 11: launch(std::integral_constant<int, 11>{}); break;
            case 12: launch(std::integral_constant<int, 12>{}); break;
            case 13: launch(std::integral_constant<int, 13>{}); break;
            case 14: launch(std::integral_constant<int, 14>{}); break;
            case 15: launch(std::integral_constant<int, 15>{}); break;
            case 16: launch(std::integral_constant<int, 16>{}); break;
            default: break;
        }
    }
    ck(cudaGetLastError(), "q4s_gemv");
}

struct Q4Segs {
    const uint4* q[4];
    const uint16_t* d[4];
    float* out[4];
    int end[4];
    int stride[4];
};
__device__ __forceinline__ int q4s_seg(const Q4Segs& g, int row) {
    return row < g.end[0] ? 0 : row < g.end[1] ? 1 : row < g.end[2] ? 2 : 3;
}
template <typename F> __device__ __forceinline__ F q4s_pick(int s, F a, F b, F c, F d) {
    return s == 0 ? a : s == 1 ? b : s == 2 ? c : d;
}

template <int T, int R>
__global__ void __launch_bounds__(256) k_q4s_segs(const Q4Segs g, int rows, int cols,
                                                  const block_q8_1* __restrict__ y) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * R, nb = cols >> 5;
    const uint4* qr[R];
    const uint16_t* dr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(row0 + r, rows - 1);
        const int s = q4s_seg(g, row);
        const int base = s == 0 ? 0 : g.end[s - 1];
        const int lr = row - base;
        qr[r] = q4s_pick(s, g.q[0], g.q[1], g.q[2], g.q[3]) + (size_t) lr * nb;
        dr[r] = q4s_pick(s, g.d[0], g.d[1], g.d[2], g.d[3]) + (size_t) lr * nb;
    }
    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;
    for (int b = lane; b < nb; b += 32) {
        int a0[T][4], a1[T][4];
        float da[T], sa[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const block_q8_1* yb = y + (size_t) t * nb + b;
            const int* yq = reinterpret_cast<const int*>(yb->qs);
            a0[t][0] = __ldg(yq + 0); a0[t][1] = __ldg(yq + 1); a0[t][2] = __ldg(yq + 2); a0[t][3] = __ldg(yq + 3);
            a1[t][0] = __ldg(yq + 4); a1[t][1] = __ldg(yq + 5); a1[t][2] = __ldg(yq + 6); a1[t][3] = __ldg(yq + 7);
            const float2 ds = __half22float2(__ldg(&yb->ds));
            da[t] = ds.x; sa[t] = ds.y;
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r >= rows) break;
            const uint4 w = __ldcs(qr[r] + b);
            const float dw = __half2float(__ushort_as_half(__ldcs(dr[r] + b)));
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
                acc[r][t] = fmaf(dw, (float) s * da[t] - 8.0f * sa[t], acc[r][t]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && row0 + r < rows) {
                const int row = row0 + r;
                const int s = q4s_seg(g, row);
                const int base = s == 0 ? 0 : g.end[s - 1];
                float* out = q4s_pick(s, g.out[0], g.out[1], g.out[2], g.out[3]);
                const int st = q4s_pick(s, g.stride[0], g.stride[1], g.stride[2], g.stride[3]);
                out[(size_t) t * st + (row - base)] = v;
            }
        }
}

void q4s_gemv_segs(const Q4S* w, const int* rows, float* const* out, const int* out_stride, int n, int cols,
                   const void* y, int T, cudaStream_t s) {
    if (n < 1 || n > 4 || T < 1 || T > 8) {
        for (int i = 0; i < n; ++i) q4s_gemv(w[i], rows[i], cols, y, out[i], out_stride[i], T, s);
        return;
    }
    Q4Segs g{};
    int end = 0;
    for (int i = 0; i < 4; ++i) {
        const int k = std::min(i, n - 1);
        if (i < n) end += rows[i];
        g.q[i] = w[k].q; g.d[i] = w[k].d;
        g.out[i] = out[k]; g.end[i] = end; g.stride[i] = out_stride[k];
    }
    const int total = g.end[n - 1];
    const int rpw = T <= 2 ? (total >= 8192 ? 2 : 1) : (total >= 4096 ? 4 : (total >= 512 ? 2 : 1));
    const dim3 grid((total + 8 * rpw - 1) / (8 * rpw));
    const block_q8_1* yq = (const block_q8_1*) y;
    auto launch = [&](auto tt) {
        constexpr int TT = decltype(tt)::value;
        if (rpw == 4) k_q4s_segs<TT, 4><<<grid, 256, 0, s>>>(g, total, cols, yq);
        else if (rpw == 2) k_q4s_segs<TT, 2><<<grid, 256, 0, s>>>(g, total, cols, yq);
        else k_q4s_segs<TT, 1><<<grid, 256, 0, s>>>(g, total, cols, yq);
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
        default: break;
    }
    ck(cudaGetLastError(), "q4s_gemv_segs");
}

__global__ void k_rmsnorm_to_quant(const float* __restrict__ x, float* __restrict__ xn, int n,
                                   const float* __restrict__ w, float eps, block_q8_1* __restrict__ q, int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + (size_t) row * n;
    float* yr = xn + (size_t) row * n;
    __shared__ float sh[32];
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = xr[i]; ss += v * v; }
    const float inv = rsqrtf(block_sum(ss, sh) / (float) n + eps);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int g = warp; g < n / 32; g += nw) {
        const int c = g * 32 + lane;
        const float y = xr[c] * inv * (w ? w[c] : 1.0f);
        yr[c] = y;
        const float amax = wmaxf(fabsf(y)), sum = wsum(y);
        const float d = amax / 127.0f;
        block_q8_1& out = q[(size_t) row * (n / 32) + g];
        out.qs[lane] = amax == 0.f ? 0 : (int8_t) roundf(y / d);
        if (lane == 0) out.ds = make_half2(__float2half(d), __float2half(sum));
    }
}
void rmsnorm_to_quant_q8_1(const float* x, float* xn, int rows, int n, const float* w, float eps, void* q8,
                           cudaStream_t s) {
    const int threads = rows <= 32 ? 1024 : 256;
    k_rmsnorm_to_quant<<<rows, threads, 0, s>>>(x, xn, n, w, eps, (block_q8_1*) q8, rows);
    ck(cudaGetLastError(), "rmsnorm_to_quant_q8_1");
}

template <bool NEOX>
__global__ void k_drafter_qk_prep_store(float* __restrict__ q, float* __restrict__ k, const float* __restrict__ v,
                                        float* __restrict__ kdst, float* __restrict__ vdst, int cap, int nhead,
                                        int nkv, int hd, const float* __restrict__ qnorm,
                                        const float* __restrict__ knorm, const float* __restrict__ inv_freq, int pos0,
                                        const int* __restrict__ pos0p, float qscale, float eps) {
    const int p0 = pos0p ? *pos0p : pos0;
    const int slots = nhead + 2 * nkv;
    const int row = blockIdx.x / slots, h = blockIdx.x % slots;
    const int tid = threadIdx.x;
    const int pos = p0 + row;
    const int slot = pos % cap;

    if (h >= nhead + nkv) {
        const int kv = h - (nhead + nkv);
        const float* sp = v + ((size_t) row * nkv + kv) * hd;
        float* dp = vdst + ((size_t) slot * nkv + kv) * hd;
        dp[tid] = sp[tid];
        return;
    }

    const bool is_q = h < nhead;
    const int hh = is_q ? h : (h - nhead);
    float* base = is_q ? (q + ((size_t) row * nhead + hh) * hd) : (k + ((size_t) row * nkv + hh) * hd);
    __shared__ float sh[8];
    const float val_in = base[tid];
    const float inv = rsqrtf(block_sum(val_in * val_in, sh) / (float) hd + eps);
    const float* w = is_q ? qnorm : knorm;
    const float post = is_q ? qscale : 1.0f;
    __shared__ float buf[128];
    buf[tid] = val_in * inv * (w ? w[tid] : 1.0f) * post;
    __syncthreads();

    if (tid < hd / 2) {
        float sn, cs;
        sincosf((float) pos * inv_freq[tid], &sn, &cs);
        if constexpr (NEOX) {
            const float a = buf[tid], b = buf[tid + hd / 2];
            buf[tid] = a * cs - b * sn;
            buf[tid + hd / 2] = b * cs + a * sn;
        } else {
            const float a = buf[2 * tid], b = buf[2 * tid + 1];
            buf[2 * tid] = a * cs - b * sn;
            buf[2 * tid + 1] = b * cs + a * sn;
        }
    }
    __syncthreads();

    if (is_q) {
        base[tid] = buf[tid];
    } else {
        kdst[((size_t) slot * nkv + hh) * hd + tid] = buf[tid];
    }
}
void drafter_qk_prep_store(float* q, float* k, const float* v, float* kdst, float* vdst, int cap, int rows, int nhead,
                           int nkv, int hd, const float* qnorm, const float* knorm, const float* inv_freq, int pos0,
                           const int* pos0p, bool neox, float qscale, float eps, cudaStream_t s) {
    if (hd != 128) {
        rmsnorm_heads(q, rows, nhead, hd, qnorm, qscale, eps, s);
        rmsnorm_heads(k, rows, nkv, hd, knorm, 1.0f, eps, s);
        rope_rows(q, rows, nhead, hd, inv_freq, pos0, s, neox, pos0p);
        rope_rows(k, rows, nkv, hd, inv_freq, pos0, s, neox, pos0p);
        store_ring_rows(kdst, k, rows, pos0, cap, nkv * hd, s, pos0p);
        store_ring_rows(vdst, v, rows, pos0, cap, nkv * hd, s, pos0p);
        return;
    }
    if (neox) {
        k_drafter_qk_prep_store<true><<<rows * (nhead + 2 * nkv), 128, 0, s>>>(
            q, k, v, kdst, vdst, cap, nhead, nkv, hd, qnorm, knorm, inv_freq, pos0, pos0p, qscale, eps);
    } else {
        k_drafter_qk_prep_store<false><<<rows * (nhead + 2 * nkv), 128, 0, s>>>(
            q, k, v, kdst, vdst, cap, nhead, nkv, hd, qnorm, knorm, inv_freq, pos0, pos0p, qscale, eps);
    }
    ck(cudaGetLastError(), "drafter_qk_prep_store");
}


// ------------------------------------------------------------------ split Q4_K layout (32-value groups: 16B nibbles + A,B f16 scales) + q4ks_gemv
__global__ void k_q4k_to_q4ks(const uint8_t* __restrict__ src, size_t row_stride, int nrows, int ncols,
                              uint4* __restrict__ q, uint16_t* __restrict__ ab, uint32_t* __restrict__ dm) {
    const int kb_per_row = ncols / 256;
    const int row = blockIdx.x / kb_per_row, kb = blockIdx.x % kb_per_row;
    const int sub = threadIdx.x >> 4, j = threadIdx.x & 15;
    const block_q4_K* blk = (const block_q4_K*) (src + (size_t) row * row_stride) + kb;
    const int base = (sub / 2) * 32;
    const int plane = sub & 1;
    const uint8_t p0 = plane ? (blk->qs[base + j] >> 4) : (blk->qs[base + j] & 0xF);
    const uint8_t p1 = plane ? (blk->qs[base + j + 16] >> 4) : (blk->qs[base + j + 16] & 0xF);
    const int out_idx = row * (ncols / 32) + kb * 8 + sub;
    uint8_t* dst = (uint8_t*) (q + out_idx);
    dst[j] = (uint8_t) (p0 | (p1 << 4));
    if (threadIdx.x < 8) {
        const int s = threadIdx.x;
        float sc, mn;
        q4k_scale_min(blk->scales, s, sc, mn);
        const int i = row * (ncols / 32) + kb * 8 + s;
        ab[i] = (uint16_t) ((uint8_t) lroundf(sc) | ((uint16_t) (uint8_t) lroundf(mn) << 8));
    }
    if (threadIdx.x == 8) dm[row * kb_per_row + kb] = *reinterpret_cast<const uint32_t*>(&blk->dm);
}
void q4k_to_q4ks(const void* src, size_t row_stride, int nrows, int ncols, Q4KS& out, cudaStream_t s) {
    if (ncols % 256) throw std::runtime_error("q4k_to_q4ks: cols must be multiple of 256");
    const int nb = ncols / 32;
    ck(cudaMalloc(&out.q, (size_t) nrows * nb * sizeof(uint4)), "q4ks q");
    ck(cudaMalloc(&out.ab, (size_t) nrows * nb * sizeof(uint16_t)), "q4ks ab");
    ck(cudaMalloc(&out.dm, (size_t) nrows * (size_t) (ncols / 256) * sizeof(uint32_t)), "q4ks dm");
    const int blocks = nrows * (ncols / 256);
    k_q4k_to_q4ks<<<blocks, 128, 0, s>>>((const uint8_t*) src, row_stride, nrows, ncols, out.q, out.ab, out.dm);
    ck(cudaGetLastError(), "q4k_to_q4ks");
}

template <int T, int R>
__global__ void __launch_bounds__(256) k_q4ks(const uint4* __restrict__ q, const uint16_t* __restrict__ ab,
                                              const uint32_t* __restrict__ dm, int rows, int cols,
                                              const block_q8_1* __restrict__ y, float* __restrict__ out, int out_stride) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * R, nb = cols >> 5;
    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;
    uint4 nw[R]; uint16_t nab[R]; uint32_t ndm[R];
    if (lane < nb) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = min(row0 + r, rows - 1);
            const size_t idx = (size_t) row * nb + lane;
            nw[r] = __ldcs(q + idx);
            nab[r] = __ldg(ab + idx);
            ndm[r] = __ldg(dm + (idx >> 3));
        }
    }
    for (int bi = lane; bi < nb; bi += 32) {
        uint4 cw[R]; uint16_t cab[R]; uint32_t cdm[R];
#pragma unroll
        for (int r = 0; r < R; ++r) { cw[r] = nw[r]; cab[r] = nab[r]; cdm[r] = ndm[r]; }
        const int nbi = bi + 32;
        if (nbi < nb) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int row = min(row0 + r, rows - 1);
                const size_t idx = (size_t) row * nb + nbi;
                nw[r] = __ldcs(q + idx);
                nab[r] = __ldg(ab + idx);
                ndm[r] = __ldg(dm + (idx >> 3));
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
            da[t] = ds.x; sa[t] = ds.y;
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r >= rows) break;
            const uint4 w = cw[r];
            const __half2 dmp = *reinterpret_cast<const __half2*>(&cdm[r]);
            const float A = __half2float(__low2half(dmp)) * (float) (cab[r] & 0xFF);
            const float B = __half2float(__high2half(dmp)) * (float) (cab[r] >> 8);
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
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && row0 + r < rows) out[(size_t) t * out_stride + row0 + r] = v;
        }
}

template <int T, int R, int TC>
__global__ void __launch_bounds__(256) k_q4ks_tc(const uint4* __restrict__ q, const uint16_t* __restrict__ ab,
                                                 const uint32_t* __restrict__ dm, int rows, int cols,
                                                 const block_q8_1* __restrict__ y, float* __restrict__ out, int out_stride) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * R, nb = cols >> 5;
    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;
    for (int bi = lane; bi < nb; bi += 32) {
        uint4 w[R]; float A[R], B[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = min(row0 + r, rows - 1);
            w[r] = __ldcs(q + (size_t) row * nb + bi);
            const uint16_t abv = __ldg(ab + (size_t) row * nb + bi);
            const uint32_t dmv = __ldg(dm + (((size_t) row * nb + bi) >> 3));
            const __half2 dmp = *reinterpret_cast<const __half2*>(&dmv);
            A[r] = __half2float(__low2half(dmp)) * (float) (abv & 0xFF);
            B[r] = __half2float(__high2half(dmp)) * (float) (abv >> 8);
        }
#pragma unroll
        for (int t0 = 0; t0 < T; t0 += TC) {
            int a0[TC][4], a1[TC][4];
            float da[TC], sa[TC];
#pragma unroll
            for (int tt = 0; tt < TC; ++tt) {
                const int t = min(t0 + tt, T - 1);
                const block_q8_1* yb = y + (size_t) t * nb + bi;
                const int* yq = reinterpret_cast<const int*>(yb->qs);
                a0[tt][0] = __ldg(yq + 0); a0[tt][1] = __ldg(yq + 1); a0[tt][2] = __ldg(yq + 2); a0[tt][3] = __ldg(yq + 3);
                a1[tt][0] = __ldg(yq + 4); a1[tt][1] = __ldg(yq + 5); a1[tt][2] = __ldg(yq + 6); a1[tt][3] = __ldg(yq + 7);
                const float2 ds = __half22float2(__ldg(&yb->ds));
                da[tt] = ds.x; sa[tt] = ds.y;
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (row0 + r >= rows) continue;
                const int w0_lo = (int) (w[r].x) & 0x0F0F0F0F, w0_hi = (int) (w[r].x >> 4) & 0x0F0F0F0F;
                const int w1_lo = (int) (w[r].y) & 0x0F0F0F0F, w1_hi = (int) (w[r].y >> 4) & 0x0F0F0F0F;
                const int w2_lo = (int) (w[r].z) & 0x0F0F0F0F, w2_hi = (int) (w[r].z >> 4) & 0x0F0F0F0F;
                const int w3_lo = (int) (w[r].w) & 0x0F0F0F0F, w3_hi = (int) (w[r].w >> 4) & 0x0F0F0F0F;
#pragma unroll
                for (int tt = 0; tt < TC; ++tt) {
                    if (t0 + tt >= T) break;
                    int s = __dp4a(w0_lo, a0[tt][0], 0);
                    s = __dp4a(w0_hi, a1[tt][0], s);
                    s = __dp4a(w1_lo, a0[tt][1], s);
                    s = __dp4a(w1_hi, a1[tt][1], s);
                    s = __dp4a(w2_lo, a0[tt][2], s);
                    s = __dp4a(w2_hi, a1[tt][2], s);
                    s = __dp4a(w3_lo, a0[tt][3], s);
                    s = __dp4a(w3_hi, a1[tt][3], s);
                    acc[r][t0 + tt] += A[r] * (float) s * da[tt] - B[r] * sa[tt];
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && row0 + r < rows) out[(size_t) t * out_stride + row0 + r] = v;
        }
}

void q4ks_gemv(const Q4KS& w, int rows, int cols, const void* y, float* out, int out_stride, int T, cudaStream_t s) {
    if (cols % 32) throw std::runtime_error("q4ks_gemv: cols must be multiple of 32");
    if (T < 1 || T > 16) throw std::runtime_error("q4ks_gemv: T out of range");
    const block_q8_1* yq = (const block_q8_1*) y;
    auto pick_r = [&](int T_) {
        if (T_ <= 2) return rows >= 4096 ? 2 : 1;
        if (T_ <= 4) return rows >= 2048 ? 2 : 1;
        return rows >= 4096 ? 2 : 1;
    };
    const int rpw = pick_r(T);
    const dim3 grid((rows + 8 * rpw - 1) / (8 * rpw));
    if (T <= 8) {
        auto launch = [&](auto tt) {
            constexpr int TT = decltype(tt)::value;
            if (rpw == 4) k_q4ks<TT, 4><<<grid, 256, 0, s>>>(w.q, w.ab, w.dm, rows, cols, yq, out, out_stride);
            else if (rpw == 2) k_q4ks<TT, 2><<<grid, 256, 0, s>>>(w.q, w.ab, w.dm, rows, cols, yq, out, out_stride);
            else k_q4ks<TT, 1><<<grid, 256, 0, s>>>(w.q, w.ab, w.dm, rows, cols, yq, out, out_stride);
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
            default: break;
        }
    } else {
        auto launch = [&](auto tt) {
            constexpr int TT = decltype(tt)::value;
            if (rpw == 4) k_q4ks_tc<TT, 4, 4><<<grid, 256, 0, s>>>(w.q, w.ab, w.dm, rows, cols, yq, out, out_stride);
            else if (rpw == 2) k_q4ks_tc<TT, 2, 4><<<grid, 256, 0, s>>>(w.q, w.ab, w.dm, rows, cols, yq, out, out_stride);
            else k_q4ks_tc<TT, 1, 4><<<grid, 256, 0, s>>>(w.q, w.ab, w.dm, rows, cols, yq, out, out_stride);
        };
        switch (T) {
            case 9: launch(std::integral_constant<int, 9>{}); break;
            case 10: launch(std::integral_constant<int, 10>{}); break;
            case 11: launch(std::integral_constant<int, 11>{}); break;
            case 12: launch(std::integral_constant<int, 12>{}); break;
            case 13: launch(std::integral_constant<int, 13>{}); break;
            case 14: launch(std::integral_constant<int, 14>{}); break;
            case 15: launch(std::integral_constant<int, 15>{}); break;
            case 16: launch(std::integral_constant<int, 16>{}); break;
            default: break;
        }
    }
    ck(cudaGetLastError(), "q4ks_gemv");
}

struct Q4KSegs {
    const uint4* q[4];
    const uint16_t* ab[4];
    const uint32_t* dm[4];
    float* out[4];
    int end[4];
    int stride[4];
};
__device__ __forceinline__ int q4k_seg(const Q4KSegs& g, int row) {
    return row < g.end[0] ? 0 : row < g.end[1] ? 1 : row < g.end[2] ? 2 : 3;
}
template <typename F> __device__ __forceinline__ F q4k_pick(int s, F a, F b, F c, F d) {
    return s == 0 ? a : s == 1 ? b : s == 2 ? c : d;
}

template <int T, int R>
__global__ void __launch_bounds__(256) k_q4ks_segs(const Q4KSegs g, int rows, int cols,
                                                   const block_q8_1* __restrict__ y) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * R, nb = cols >> 5;
    const uint4* qr[R];
    const uint16_t* abr[R];
    const uint32_t* dmr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(row0 + r, rows - 1);
        const int s = q4k_seg(g, row);
        const int base = s == 0 ? 0 : g.end[s - 1];
        const int lr = row - base;
        qr[r] = q4k_pick(s, g.q[0], g.q[1], g.q[2], g.q[3]) + (size_t) lr * nb;
        abr[r] = q4k_pick(s, g.ab[0], g.ab[1], g.ab[2], g.ab[3]) + (size_t) lr * nb;
        dmr[r] = q4k_pick(s, g.dm[0], g.dm[1], g.dm[2], g.dm[3]) + (size_t) lr * (nb >> 3);
    }
    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;
    uint4 nw[R]; uint16_t nab[R]; uint32_t ndm[R];
    if (lane < nb) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r >= rows) break;
            nw[r] = __ldcs(qr[r] + lane);
            nab[r] = __ldg(abr[r] + lane);
            ndm[r] = __ldg(dmr[r] + (lane >> 3));
        }
    }
    for (int bi = lane; bi < nb; bi += 32) {
        uint4 cw[R]; uint16_t cab[R]; uint32_t cdm[R];
#pragma unroll
        for (int r = 0; r < R; ++r) { cw[r] = nw[r]; cab[r] = nab[r]; cdm[r] = ndm[r]; }
        const int nbi = bi + 32;
        if (nbi < nb) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (row0 + r >= rows) break;
                nw[r] = __ldcs(qr[r] + nbi);
                nab[r] = __ldg(abr[r] + nbi);
                ndm[r] = __ldg(dmr[r] + (nbi >> 3));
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
            da[t] = ds.x; sa[t] = ds.y;
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r >= rows) break;
            const uint4 w = cw[r];
            const __half2 dmp = *reinterpret_cast<const __half2*>(&cdm[r]);
            const float A = __half2float(__low2half(dmp)) * (float) (cab[r] & 0xFF);
            const float B = __half2float(__high2half(dmp)) * (float) (cab[r] >> 8);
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
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && row0 + r < rows) {
                const int row = row0 + r;
                const int s = q4k_seg(g, row);
                const int base = s == 0 ? 0 : g.end[s - 1];
                float* out = q4k_pick(s, g.out[0], g.out[1], g.out[2], g.out[3]);
                const int st = q4k_pick(s, g.stride[0], g.stride[1], g.stride[2], g.stride[3]);
                out[(size_t) t * st + (row - base)] = v;
            }
        }
}

void q4ks_gemv_segs(const Q4KS* w, const int* rows, float* const* out, const int* out_stride, int n, int cols,
                    const void* y, int T, cudaStream_t s) {
    if (n < 1 || n > 4 || T < 1 || T > 8) {
        for (int i = 0; i < n; ++i) q4ks_gemv(w[i], rows[i], cols, y, out[i], out_stride[i], T, s);
        return;
    }
    Q4KSegs g{};
    int end = 0;
    for (int i = 0; i < 4; ++i) {
        const int k = std::min(i, n - 1);
        if (i < n) end += rows[i];
        g.q[i] = w[k].q; g.ab[i] = w[k].ab; g.dm[i] = w[k].dm;
        g.out[i] = out[k]; g.end[i] = end; g.stride[i] = out_stride[k];
    }
    const int total = g.end[n - 1];
    const int rpw = (T <= 3) ? 4 : 2;
    const dim3 grid((total + 8 * rpw - 1) / (8 * rpw));
    const block_q8_1* yq = (const block_q8_1*) y;
    auto launch = [&](auto tt) {
        constexpr int TT = decltype(tt)::value;
        if (rpw == 4) k_q4ks_segs<TT, 4><<<grid, 256, 0, s>>>(g, total, cols, yq);
        else k_q4ks_segs<TT, 2><<<grid, 256, 0, s>>>(g, total, cols, yq);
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
        default: break;
    }
    ck(cudaGetLastError(), "q4ks_gemv_segs");
}

__global__ void k_dequant_q4ks_f16(const uint4* __restrict__ q, const uint16_t* __restrict__ ab,
                                   const uint32_t* __restrict__ dm, int total_groups, __half* __restrict__ dst) {
    const int g = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (g >= total_groups) return;
    const int lane = threadIdx.x & 31;
    const uint4 w = q[g];
    const uint8_t* bytes = (const uint8_t*) &w;
    const int byte = lane & 15;
    const int nib = (lane >= 16) ? ((int) bytes[byte] >> 4) : ((int) bytes[byte] & 0xF);
    const uint16_t abv = ab[g];
    const uint32_t dmv = dm[g >> 3];
    const __half2 dmp = *reinterpret_cast<const __half2*>(&dmv);
    const float A = __half2float(__low2half(dmp)) * (float) (abv & 0xFF);
    const float B = __half2float(__high2half(dmp)) * (float) (abv >> 8);
    dst[(size_t) g * 32 + lane] = __float2half(A * (float) nib - B);
}
void dequant_q4ks_f16(const Q4KS& w, int nrows, int ncols, __half* dst, cudaStream_t s) {
    const int total = nrows * (ncols / 32);
    const int blocks = (total + 7) / 8;
    k_dequant_q4ks_f16<<<blocks, 256, 0, s>>>(w.q, w.ab, w.dm, total, dst);
    ck(cudaGetLastError(), "dequant_q4ks_f16");
}

void to_iq4s(const void* src, uint32_t type, size_t row_stride, int nrows, int ncols, IQ4S& out, cudaStream_t s) {
    if (ncols % 256) throw std::runtime_error("to_iq4s: cols must be multiple of 256");
    const size_t ng = (size_t) nrows * (size_t) (ncols >> 5);
    const size_t nkb = (size_t) nrows * (size_t) (ncols >> 8);
    out = {};
    out.orig_type = type;
    ck(cudaMalloc(&out.q, ng * 16), "iq4s malloc q");
    ck(cudaMalloc(&out.bd, nkb * sizeof(uint32_t)), "iq4s malloc bd");
    if (type == T_Q3_K || type == T_IQ2_S || type == T_IQ2_XS || type == T_Q2_K) {
        ck(cudaMalloc(&out.sc2, ng * sizeof(uint16_t)), "iq4s malloc sc2");
        if (type == T_Q2_K) ck(cudaMalloc(&out.m2, ng * sizeof(uint16_t)), "iq4s malloc m2");
    } else {
        ck(cudaMalloc(&out.sc, ng * sizeof(int8_t)), "iq4s malloc sc");
    }
    const int blocks = (int) ((ng + 255) / 256);
    switch (type) {
        case T_IQ3_S:
            iq4s_impl::k_convert_to_iq4s<T_IQ3_S><<<blocks, 256, 0, s>>>((const char*) src, row_stride, nrows, ncols, out.q, out.sc, out.sc2, out.m2, out.bd);
            break;
        case T_IQ3_XXS:
            iq4s_impl::k_convert_to_iq4s<T_IQ3_XXS><<<blocks, 256, 0, s>>>((const char*) src, row_stride, nrows, ncols, out.q, out.sc, out.sc2, out.m2, out.bd);
            break;
        case T_IQ4_XS:
            iq4s_impl::k_convert_to_iq4s<T_IQ4_XS><<<blocks, 256, 0, s>>>((const char*) src, row_stride, nrows, ncols, out.q, out.sc, out.sc2, out.m2, out.bd);
            break;
        case T_Q3_K:
            iq4s_impl::k_convert_to_iq4s<T_Q3_K><<<blocks, 256, 0, s>>>((const char*) src, row_stride, nrows, ncols, out.q, out.sc, out.sc2, out.m2, out.bd);
            break;
        case T_IQ2_S:
            iq4s_impl::k_convert_to_iq4s<T_IQ2_S><<<blocks, 256, 0, s>>>((const char*) src, row_stride, nrows, ncols, out.q, out.sc, out.sc2, out.m2, out.bd);
            break;
        case T_IQ2_XS:
            iq4s_impl::k_convert_to_iq4s<T_IQ2_XS><<<blocks, 256, 0, s>>>((const char*) src, row_stride, nrows, ncols, out.q, out.sc, out.sc2, out.m2, out.bd);
            break;
        case T_IQ2_XXS:
            iq4s_impl::k_convert_to_iq4s<T_IQ2_XXS><<<blocks, 256, 0, s>>>((const char*) src, row_stride, nrows, ncols, out.q, out.sc, out.sc2, out.m2, out.bd);
            break;
        case T_Q2_K:
            iq4s_impl::k_convert_to_iq4s<T_Q2_K><<<blocks, 256, 0, s>>>((const char*) src, row_stride, nrows, ncols, out.q, out.sc, out.sc2, out.m2, out.bd);
            break;
        default:
            throw std::runtime_error("to_iq4s: unsupported type");
    }
    ck(cudaGetLastError(), "to_iq4s");
}

void iq4s_gemv(const IQ4S& w, int rows, int cols, const void* y, float* out, int out_stride, int T, cudaStream_t s) {
    switch (w.orig_type) {
        case T_IQ3_S: iq4s_impl::launch_iq4s_gemv<T_IQ3_S>(w, rows, cols, y, out, out_stride, T, s); break;
        case T_IQ3_XXS: iq4s_impl::launch_iq4s_gemv<T_IQ3_XXS>(w, rows, cols, y, out, out_stride, T, s); break;
        case T_IQ4_XS: iq4s_impl::launch_iq4s_gemv<T_IQ4_XS>(w, rows, cols, y, out, out_stride, T, s); break;
        case T_Q3_K: iq4s_impl::launch_iq4s_gemv<T_Q3_K>(w, rows, cols, y, out, out_stride, T, s); break;
        case T_IQ2_S: iq4s_impl::launch_iq4s_gemv<T_IQ2_S>(w, rows, cols, y, out, out_stride, T, s); break;
        case T_IQ2_XS: iq4s_impl::launch_iq4s_gemv<T_IQ2_XS>(w, rows, cols, y, out, out_stride, T, s); break;
        case T_IQ2_XXS: iq4s_impl::launch_iq4s_gemv<T_IQ2_XXS>(w, rows, cols, y, out, out_stride, T, s); break;
        case T_Q2_K: iq4s_impl::launch_iq4s_gemv<T_Q2_K>(w, rows, cols, y, out, out_stride, T, s); break;
        default: throw std::runtime_error("iq4s_gemv: unsupported orig_type");
    }
    ck(cudaGetLastError(), "iq4s_gemv");
}

void iq4s_gemv_segs(const IQ4S* w, const int* rows, float* const* out, const int* out_stride, int n, int cols,
                    const void* y, int T, cudaStream_t s) {
    if (n < 1 || n > 4 || T < 1 || T > 8) {
        for (int i = 0; i < n; ++i) iq4s_gemv(w[i], rows[i], cols, y, out[i], out_stride[i], T, s);
        return;
    }
    iq4s_impl::launch_iq4s_gemv_segs(w, rows, out, out_stride, n, cols, y, T, s);
    ck(cudaGetLastError(), "iq4s_gemv_segs");
}

void dequant_iq4s_f16(const IQ4S& w, int nrows, int ncols, __half* dst, cudaStream_t s) {
    const size_t ng = (size_t) nrows * (size_t) (ncols >> 5);
    const int blocks = (int) ((ng + 7) / 8);
    switch (w.orig_type) {
        case T_IQ3_S:
            iq4s_impl::k_dequant_iq4s_f16<T_IQ3_S><<<blocks, 256, 0, s>>>(w.q, w.sc, w.sc2, w.m2, w.bd, ng, dst);
            break;
        case T_IQ3_XXS:
            iq4s_impl::k_dequant_iq4s_f16<T_IQ3_XXS><<<blocks, 256, 0, s>>>(w.q, w.sc, w.sc2, w.m2, w.bd, ng, dst);
            break;
        case T_IQ4_XS:
            iq4s_impl::k_dequant_iq4s_f16<T_IQ4_XS><<<blocks, 256, 0, s>>>(w.q, w.sc, w.sc2, w.m2, w.bd, ng, dst);
            break;
        case T_Q3_K:
            iq4s_impl::k_dequant_iq4s_f16<T_Q3_K><<<blocks, 256, 0, s>>>(w.q, w.sc, w.sc2, w.m2, w.bd, ng, dst);
            break;
        case T_IQ2_S:
            iq4s_impl::k_dequant_iq4s_f16<T_IQ2_S><<<blocks, 256, 0, s>>>(w.q, w.sc, w.sc2, w.m2, w.bd, ng, dst);
            break;
        case T_IQ2_XS:
            iq4s_impl::k_dequant_iq4s_f16<T_IQ2_XS><<<blocks, 256, 0, s>>>(w.q, w.sc, w.sc2, w.m2, w.bd, ng, dst);
            break;
        case T_IQ2_XXS:
            iq4s_impl::k_dequant_iq4s_f16<T_IQ2_XXS><<<blocks, 256, 0, s>>>(w.q, w.sc, w.sc2, w.m2, w.bd, ng, dst);
            break;
        case T_Q2_K:
            iq4s_impl::k_dequant_iq4s_f16<T_Q2_K><<<blocks, 256, 0, s>>>(w.q, w.sc, w.sc2, w.m2, w.bd, ng, dst);
            break;
        default:
            throw std::runtime_error("dequant_iq4s_f16: unsupported orig_type");
    }
    ck(cudaGetLastError(), "dequant_iq4s_f16");
}


// ------------------------------------------------------------------ split Q8_0 layout (head) + q8s_gemv
__global__ void k_q6k_to_q8s(const uint8_t* __restrict__ src, size_t row_stride, int nrows, int ncols,
                             int8_t* __restrict__ q, uint16_t* __restrict__ d) {
    const int gw = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int nb = ncols / 32;
    const int row = gw / nb, g = gw % nb;
    if (row >= nrows) return;
    const uint8_t* base = src + (size_t) row * row_stride;
    const float x = dequant_at(base, T_Q6_K, g * 32 + lane);
    const float amax = wmaxf(fabsf(x));
    const float sc = amax / 127.0f;
    q[(size_t) row * ncols + g * 32 + lane] = amax == 0.f ? 0 : (int8_t) roundf(x / sc);
    if (lane == 0) d[(size_t) row * nb + g] = __half_as_ushort(__float2half(sc));
}
void q8k_to_q8s(const void* src, size_t row_stride, int nrows, int ncols, Q8S& out, cudaStream_t s) {
    if (ncols % 32) throw std::runtime_error("q8k_to_q8s: cols must be multiple of 32");
    const int nb = ncols / 32;
    ck(cudaMalloc(&out.q, (size_t) nrows * ncols), "q8s q");
    ck(cudaMalloc(&out.d, (size_t) nrows * nb * sizeof(uint16_t)), "q8s d");
    const int groups = nrows * nb;
    k_q6k_to_q8s<<<(groups + 7) / 8, 256, 0, s>>>((const uint8_t*) src, row_stride, nrows, ncols, out.q, out.d);
    ck(cudaGetLastError(), "q8k_to_q8s");
}

__global__ void k_q8_0_to_q8s(const uint8_t* __restrict__ src, size_t row_stride, int nrows, int nb,
                              int8_t* __restrict__ q, uint16_t* __restrict__ d) {
    const int gw = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (gw >= nrows * nb) return;
    const int r = gw / nb, b = gw % nb;
    const block_q8_0* blk = reinterpret_cast<const block_q8_0*>(src + (size_t) r * row_stride) + b;
    q[(size_t) gw * 32 + lane] = blk->qs[lane];
    if (lane == 0) d[gw] = __half_as_ushort(blk->d);
}

void q8_0_to_q8s(const void* src, size_t row_stride, int nrows, int ncols, Q8S& out, cudaStream_t s) {
    if (ncols % 32) throw std::runtime_error("q8_0_to_q8s: cols must be multiple of 32");
    const int nb = ncols / 32;
    ck(cudaMalloc(&out.q, (size_t) nrows * ncols), "q8s q");
    ck(cudaMalloc(&out.d, (size_t) nrows * nb * sizeof(uint16_t)), "q8s d");
    const int groups = nrows * nb;
    k_q8_0_to_q8s<<<(groups + 7) / 8, 256, 0, s>>>((const uint8_t*) src, row_stride, nrows, nb, out.q, out.d);
    ck(cudaGetLastError(), "q8_0_to_q8s");
}

__global__ void k_bf16_to_q8s(const uint8_t* __restrict__ src, size_t row_stride, int nrows, int ncols,
                              int8_t* __restrict__ q, uint16_t* __restrict__ d) {
    const int gw = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int nb = ncols / 32;
    const int row = gw / nb, g = gw % nb;
    if (row >= nrows) return;
    const uint16_t* rowp = reinterpret_cast<const uint16_t*>(src + (size_t) row * row_stride);
    const float x = __uint_as_float(((uint32_t) rowp[g * 32 + lane]) << 16);
    const float amax = wmaxf(fabsf(x));
    const float sc = amax / 127.0f;
    const float inv = sc > 0.f ? 1.0f / sc : 0.f;
    int qi = sc > 0.f ? __float2int_rn(x * inv) : 0;
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    q[(size_t) row * ncols + g * 32 + lane] = (int8_t) qi;
    if (lane == 0) d[(size_t) row * nb + g] = __half_as_ushort(__float2half(sc));
}

void bf16_to_q8s(const void* src, size_t row_stride, int nrows, int ncols, Q8S& out, cudaStream_t s) {
    if (ncols % 32) throw std::runtime_error("bf16_to_q8s: cols must be multiple of 32");
    const int nb = ncols / 32;
    ck(cudaMalloc(&out.q, (size_t) nrows * ncols), "q8s q");
    ck(cudaMalloc(&out.d, (size_t) nrows * nb * sizeof(uint16_t)), "q8s d");
    const int groups = nrows * nb;
    k_bf16_to_q8s<<<(groups + 7) / 8, 256, 0, s>>>((const uint8_t*) src, row_stride, nrows, ncols, out.q, out.d);
    ck(cudaGetLastError(), "bf16_to_q8s");
}

template <int T, int R>
__global__ void __launch_bounds__(256) k_q8s(const int8_t* __restrict__ q, const uint16_t* __restrict__ d, int rows,
                                             int cols, const block_q8_1* __restrict__ y, float* __restrict__ out,
                                             int out_stride) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * R, nb = cols >> 5;
    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;
    for (int b = lane; b < nb; b += 32) {
        int a0[T][4], a1[T][4];
        float da[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const block_q8_1* yb = y + (size_t) t * nb + b;
            const int* yq = reinterpret_cast<const int*>(yb->qs);
            a0[t][0] = yq[0]; a0[t][1] = yq[1]; a0[t][2] = yq[2]; a0[t][3] = yq[3];
            a1[t][0] = yq[4]; a1[t][1] = yq[5]; a1[t][2] = yq[6]; a1[t][3] = yq[7];
            da[t] = __half2float(__low2half(yb->ds));
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r >= rows) break;
            const int4* wp = reinterpret_cast<const int4*>(q + ((size_t) (row0 + r) * nb + b) * 32);
            const int4 w0 = wp[0], w1 = wp[1];
            const float dw = __half2float(__ushort_as_half(__ldg(d + (size_t) (row0 + r) * nb + b)));
#pragma unroll
            for (int t = 0; t < T; ++t) {
                int s = __dp4a(w0.x, a0[t][0], 0);
                s = __dp4a(w0.y, a0[t][1], s);
                s = __dp4a(w0.z, a0[t][2], s);
                s = __dp4a(w0.w, a0[t][3], s);
                s = __dp4a(w1.x, a1[t][0], s);
                s = __dp4a(w1.y, a1[t][1], s);
                s = __dp4a(w1.z, a1[t][2], s);
                s = __dp4a(w1.w, a1[t][3], s);
                acc[r][t] += dw * da[t] * (float) s;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && row0 + r < rows) out[(size_t) t * out_stride + row0 + r] = v;
        }
}

template <int T, int R, int TC>
__global__ void __launch_bounds__(256) k_q8s_tc(const int8_t* __restrict__ q, const uint16_t* __restrict__ d,
                                                int rows, int cols, const block_q8_1* __restrict__ y,
                                                float* __restrict__ out, int out_stride) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * R, nb = cols >> 5;
    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;
    for (int b = lane; b < nb; b += 32) {
        int4 w0[R], w1[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = min(row0 + r, rows - 1);
            const int4* wp = reinterpret_cast<const int4*>(q + ((size_t) row * nb + b) * 32);
            w0[r] = wp[0]; w1[r] = wp[1];
            dw[r] = __half2float(__ushort_as_half(__ldg(d + (size_t) row * nb + b)));
        }
#pragma unroll
        for (int t0 = 0; t0 < T; t0 += TC) {
            int a0[TC][4], a1[TC][4];
            float da[TC];
#pragma unroll
            for (int tt = 0; tt < TC; ++tt) {
                const int t = min(t0 + tt, T - 1);
                const block_q8_1* yb = y + (size_t) t * nb + b;
                const int* yq = reinterpret_cast<const int*>(yb->qs);
                a0[tt][0] = yq[0]; a0[tt][1] = yq[1]; a0[tt][2] = yq[2]; a0[tt][3] = yq[3];
                a1[tt][0] = yq[4]; a1[tt][1] = yq[5]; a1[tt][2] = yq[6]; a1[tt][3] = yq[7];
                da[tt] = __half2float(__low2half(yb->ds));
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (row0 + r >= rows) continue;
#pragma unroll
                for (int tt = 0; tt < TC; ++tt) {
                    if (t0 + tt >= T) break;
                    int s = __dp4a(w0[r].x, a0[tt][0], 0);
                    s = __dp4a(w0[r].y, a0[tt][1], s);
                    s = __dp4a(w0[r].z, a0[tt][2], s);
                    s = __dp4a(w0[r].w, a0[tt][3], s);
                    s = __dp4a(w1[r].x, a1[tt][0], s);
                    s = __dp4a(w1[r].y, a1[tt][1], s);
                    s = __dp4a(w1[r].z, a1[tt][2], s);
                    s = __dp4a(w1[r].w, a1[tt][3], s);
                    acc[r][t0 + tt] += dw[r] * da[tt] * (float) s;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && row0 + r < rows) out[(size_t) t * out_stride + row0 + r] = v;
        }
}

void q8s_gemv(const Q8S& w, int rows, int cols, const void* y, float* out, int out_stride, int T, cudaStream_t s) {
    if (cols % 32) throw std::runtime_error("q8s_gemv: cols must be multiple of 32");
    if (T < 1 || T > 16) throw std::runtime_error("q8s_gemv: T out of range");
    const block_q8_1* yq = (const block_q8_1*) y;
    int rpw = T <= 2 ? (rows >= 8192 ? 2 : 1)
                     : (T <= 4 ? (rows >= 512 ? 4 : 1)
                              : (rows >= 1024 ? 4 : (rows >= 512 ? 2 : 1)));
    if (const char* e = std::getenv("GL_NVF4_RPW")) {   // tuning override: force the row-sharing factor
        const int v = std::atoi(e);
        if (v == 1 || v == 2 || v == 4) rpw = v;
    }
    const dim3 grid((rows + 8 * rpw - 1) / (8 * rpw));
    if (T <= 4) {
        auto launch = [&](auto tt) {
            constexpr int TT = decltype(tt)::value;
            if (rpw == 4) k_q8s<TT, 4><<<grid, 256, 0, s>>>(w.q, w.d, rows, cols, yq, out, out_stride);
            else if (rpw == 2) k_q8s<TT, 2><<<grid, 256, 0, s>>>(w.q, w.d, rows, cols, yq, out, out_stride);
            else k_q8s<TT, 1><<<grid, 256, 0, s>>>(w.q, w.d, rows, cols, yq, out, out_stride);
        };
        switch (T) {
            case 1: launch(std::integral_constant<int, 1>{}); break;
            case 2: launch(std::integral_constant<int, 2>{}); break;
            case 3: launch(std::integral_constant<int, 3>{}); break;
            case 4: launch(std::integral_constant<int, 4>{}); break;
            default: break;
        }
    } else {
        auto launch = [&](auto tt) {
            constexpr int TT = decltype(tt)::value;
            if (rpw == 4) k_q8s_tc<TT, 4, 4><<<grid, 256, 0, s>>>(w.q, w.d, rows, cols, yq, out, out_stride);
            else if (rpw == 2) k_q8s_tc<TT, 2, 4><<<grid, 256, 0, s>>>(w.q, w.d, rows, cols, yq, out, out_stride);
            else k_q8s_tc<TT, 1, 4><<<grid, 256, 0, s>>>(w.q, w.d, rows, cols, yq, out, out_stride);
        };
        switch (T) {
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
            default: break;
        }
    }
    ck(cudaGetLastError(), "q8s_gemv");
}

// ------------------------------------------------------------------ NVFP4 (pack type 45): planes, gemv, dequant
// E2M1 value doubled, as the int8 kvalues_fp4 table holds it: {0,1,2,3,4,6,8,12} with the sign bit negating.
__device__ __forceinline__ int e2m1_x2(int nib) {
    const int m = nib & 7;
    const int e = m >> 1, man = m & 1;
    const int v = (e == 0) ? man : ((2 + man) << (e - 1));
    return (nib & 8) ? -v : v;
}

// One UE4M3 byte (unsigned E4M3, bias 7) halved as float, bit-identical to __half2float(__float2half(ue4m3 * 0.5f)).
// Keeping the 0.5 factor here lets dp4a multiply by doubled E2M1 codes directly with zero rounding change.
__device__ __forceinline__ float ue4m3_half_exact(unsigned b) {
    const unsigned mag = b & 0x7Fu;
    const float norm = __uint_as_float((mag << 20) + 0x3B800000u);
    const float sub = static_cast<float>(mag) * (1.0f / 1024.0f);
    return (mag >= 8u) ? norm : sub;
}

// The pack's NVFP4_PLANES scale byte of (row, group) — include/basalt/kernels/nvfp4_planes.hpp: 512-byte tiles of
// 128 rows x 4 groups, row-block major.
__device__ __forceinline__ size_t nvfp4_scale_index(int64_t row, int64_t group, int64_t K) {
    return ((row / 128) * (K / 64) + group / 4) * 512 + (row & 31) * 16 + ((row & 127) >> 5) * 4 + (group & 3);
}

__global__ void k_nvf4_extract(const uint8_t* __restrict__ planes, int rows_total, int K, int row0, int col0,
                               int rows_loc, int cols_loc, uint8_t* __restrict__ codes_out,
                               uint8_t* __restrict__ sc_out) {
    const int r = blockIdx.x;
    if (r >= rows_loc) return;
    const int gr = row0 + r;
    const uint8_t* src = planes + (size_t) gr * (K >> 1) + (col0 >> 1);
    uint8_t* dst = codes_out + (size_t) r * (cols_loc >> 1);
    for (int i = threadIdx.x; i < cols_loc >> 1; i += blockDim.x) dst[i] = src[i];
    const uint8_t* scales = planes + (size_t) rows_total * (K >> 1);
    uint8_t* dsc = sc_out + (size_t) r * (cols_loc >> 4);
    const int g0 = col0 >> 4;
    for (int g = threadIdx.x; g < cols_loc >> 4; g += blockDim.x)
        dsc[g] = scales[nvfp4_scale_index(gr, g0 + g, K)];
}

void nvf4_load(const void* host_planes, int rows_total, int K, int row0, int col0, int rows_loc, int cols_loc, float S,
               NVF4& out, cudaStream_t s) {
    if (rows_total <= 0 || K <= 0 || rows_total % 128 || K % 64 || cols_loc <= 0 || cols_loc % 64 || rows_loc <= 0 ||
        row0 < 0 || col0 < 0 || row0 + rows_loc > rows_total || col0 + cols_loc > K)
        throw std::runtime_error("nvf4_load: bad slice rows " + std::to_string(rows_total) + "x" + std::to_string(K) +
                                 " at " + std::to_string(row0) + "," + std::to_string(col0) + " +" +
                                 std::to_string(rows_loc) + "x" + std::to_string(cols_loc));
    const size_t plane_bytes = (size_t) rows_total * K / 64 * 36;
    void* tmp = nullptr;
    ck(cudaMalloc(&tmp, plane_bytes), "nvf4 planes");
    ck(cudaMemcpyAsync(tmp, host_planes, plane_bytes, cudaMemcpyHostToDevice, s), "nvf4 planes h2d");
    uint8_t* codes = nullptr;
    uint8_t* sc = nullptr;
    ck(cudaMalloc(&codes, (size_t) rows_loc * cols_loc / 2), "nvf4 codes");
    ck(cudaMalloc(&sc, (size_t) rows_loc * (cols_loc / 16)), "nvf4 scales");
    k_nvf4_extract<<<rows_loc, 256, 0, s>>>((const uint8_t*) tmp, rows_total, K, row0, col0, rows_loc, cols_loc, codes, sc);
    ck(cudaGetLastError(), "nvf4 extract");
    cudaFree(tmp);  // the extract kernel is done; the slice stays in codes/sc
    out.codes = codes;
    out.sc = sc;
    out.S = S;
}

// Four consecutive columns' doubled E2M1 values packed as int8 bytes of one int, low column first. The values are
// signed (down to -12): place each as a byte, never OR a sign-extended negative, which would poison the whole int.
__device__ __forceinline__ int nvf4_pack4(const uint8_t* cb, int m) {
    const uint8_t b0 = cb[2 * m], b1 = cb[2 * m + 1];
    return (int)((uint8_t)e2m1_x2(b0 & 15)) | ((int)((uint8_t)e2m1_x2(b0 >> 4)) << 8)
         | ((int)((uint8_t)e2m1_x2(b1 & 15)) << 16) | ((int)((uint8_t)e2m1_x2(b1 >> 4)) << 24);
}

// 8 E2M1 nibbles in one 32-bit code word -> two words of four doubled int8 values (the dp4a form), branch-free.
// Ninfer's NVFP4 narrow kernel (nvfp4_int8_narrow_mma.cuh, e2m1_word): the sign masks are built with PRMT's
// sign-replicate mode and the magnitudes come from two byte_perm tables.
__device__ __forceinline__ unsigned nvf4_prmt_sign(unsigned a, unsigned b, unsigned s) {
    unsigned result;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(result) : "r"(a), "r"(b), "r"(s));
    return result;
}
__device__ __forceinline__ void nvf4_e2m1_word(unsigned x, unsigned& q0, unsigned& q1) {
    const unsigned sel0 = x & 0x7777u;
    const unsigned sel1 = (x >> 16) & 0x7777u;
    const unsigned p0 = __byte_perm(0x03020100u, 0x0C080604u, sel0);
    const unsigned p1 = __byte_perm(0x03020100u, 0x0C080604u, sel1);
    const unsigned n0 = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, sel0);
    const unsigned n1 = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, sel1);
    const unsigned me = nvf4_prmt_sign(x << 4, 0u, 0xBA98u);
    const unsigned mo = nvf4_prmt_sign(x, 0u, 0xBA98u);
    const unsigned m0 = __byte_perm(me, mo, 0x5140u);
    const unsigned m1 = __byte_perm(me, mo, 0x7362u);
    q0 = (p0 & ~m0) | (n0 & m0);
    q1 = (p1 & ~m1) | (n1 & m1);
}

template <int T, int R>
__global__ void __launch_bounds__(256) k_nvf4_gemv(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ sc,
                                                   float S, int rows, int cols, const block_q8_1* __restrict__ y,
                                                   float* __restrict__ out, int out_stride) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const int row0 = (blockIdx.x * nw + warp) * R, nb = cols >> 5;
    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;
    for (int b = lane; b < nb; b += 32) {
        int a0[T][4], a1[T][4];
        float da[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const block_q8_1* yb = y + (size_t) t * nb + b;
            const int* yq = reinterpret_cast<const int*>(yb->qs);
            a0[t][0] = yq[0]; a0[t][1] = yq[1]; a0[t][2] = yq[2]; a0[t][3] = yq[3];
            a1[t][0] = yq[4]; a1[t][1] = yq[5]; a1[t][2] = yq[6]; a1[t][3] = yq[7];
            da[t] = __half2float(__low2half(yb->ds));
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r >= rows) break;
            const int row = row0 + r;
            const uint4 cw = __ldg(reinterpret_cast<const uint4*>(codes + (size_t) row * (cols >> 1) + b * 16));
            unsigned w0, w1, w2, w3, w4, w5, w6, w7;
            nvf4_e2m1_word(cw.x, w0, w1);
            nvf4_e2m1_word(cw.y, w2, w3);
            nvf4_e2m1_word(cw.z, w4, w5);
            nvf4_e2m1_word(cw.w, w6, w7);
            const uint16_t sc2u = __ldg(reinterpret_cast<const uint16_t*>(sc + (size_t) row * (cols >> 4) + 2 * b));
            const float s0 = ue4m3_half_exact(sc2u & 0xFFu) * S;
            const float s1 = ue4m3_half_exact(sc2u >> 8) * S;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                int d0 = __dp4a((int) w0, a0[t][0], 0);
                d0 = __dp4a((int) w1, a0[t][1], d0);
                d0 = __dp4a((int) w2, a0[t][2], d0);
                d0 = __dp4a((int) w3, a0[t][3], d0);
                int d1 = __dp4a((int) w4, a1[t][0], 0);
                d1 = __dp4a((int) w5, a1[t][1], d1);
                d1 = __dp4a((int) w6, a1[t][2], d1);
                d1 = __dp4a((int) w7, a1[t][3], d1);
                acc[r][t] += da[t] * (s0 * (float) d0 + s1 * (float) d1);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && row0 + r < rows) out[(size_t) t * out_stride + row0 + r] = v;
        }
}

template <int T, int R, int TC>
__global__ void __launch_bounds__(256) k_nvf4_gemv_tc(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ sc,
                                                      float S, int rows, int cols, const block_q8_1* __restrict__ y,
                                                      float* __restrict__ out, int out_stride) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const int row0 = (blockIdx.x * nw + warp) * R, nb = cols >> 5;
    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;
    for (int b = lane; b < nb; b += 32) {
        int wtmp[R][8];
        float s0[R], s1[R];
        // Decode every row's block once, then dot each against the token chunk.
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = min(row0 + r, rows - 1);
            const uint4 cw = __ldg(reinterpret_cast<const uint4*>(codes + (size_t) row * (cols >> 1) + b * 16));
            unsigned w0, w1, w2, w3, w4, w5, w6, w7;
            nvf4_e2m1_word(cw.x, w0, w1);
            nvf4_e2m1_word(cw.y, w2, w3);
            nvf4_e2m1_word(cw.z, w4, w5);
            nvf4_e2m1_word(cw.w, w6, w7);
            wtmp[r][0] = (int) w0; wtmp[r][1] = (int) w1; wtmp[r][2] = (int) w2; wtmp[r][3] = (int) w3;
            wtmp[r][4] = (int) w4; wtmp[r][5] = (int) w5; wtmp[r][6] = (int) w6; wtmp[r][7] = (int) w7;
            const uint16_t sc2u = __ldg(reinterpret_cast<const uint16_t*>(sc + (size_t) row * (cols >> 4) + 2 * b));
            s0[r] = ue4m3_half_exact(sc2u & 0xFFu) * S;
            s1[r] = ue4m3_half_exact(sc2u >> 8) * S;
        }
#pragma unroll
        for (int t0 = 0; t0 < T; t0 += TC) {
            int a0[TC][4], a1[TC][4];
            float da[TC];
#pragma unroll
            for (int tt = 0; tt < TC; ++tt) {
                const int t = min(t0 + tt, T - 1);
                const block_q8_1* yb = y + (size_t) t * nb + b;
                const int* yq = reinterpret_cast<const int*>(yb->qs);
                a0[tt][0] = yq[0]; a0[tt][1] = yq[1]; a0[tt][2] = yq[2]; a0[tt][3] = yq[3];
                a1[tt][0] = yq[4]; a1[tt][1] = yq[5]; a1[tt][2] = yq[6]; a1[tt][3] = yq[7];
                da[tt] = __half2float(__low2half(yb->ds));
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (row0 + r >= rows) continue;
#pragma unroll
                for (int tt = 0; tt < TC; ++tt) {
                    if (t0 + tt >= T) break;
                    int d0 = __dp4a(wtmp[r][0], a0[tt][0], 0);
                    d0 = __dp4a(wtmp[r][1], a0[tt][1], d0);
                    d0 = __dp4a(wtmp[r][2], a0[tt][2], d0);
                    d0 = __dp4a(wtmp[r][3], a0[tt][3], d0);
                    int d1 = __dp4a(wtmp[r][4], a1[tt][0], 0);
                    d1 = __dp4a(wtmp[r][5], a1[tt][1], d1);
                    d1 = __dp4a(wtmp[r][6], a1[tt][2], d1);
                    d1 = __dp4a(wtmp[r][7], a1[tt][3], d1);
                    acc[r][t0 + tt] += da[tt] * (s0[r] * (float) d0 + s1[r] * (float) d1);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && row0 + r < rows) out[(size_t) t * out_stride + row0 + r] = v;
        }
}

void nvf4_gemv(const NVF4& w, int rows, int cols, const void* y, float* out, int out_stride, int T, cudaStream_t s) {
    if (!w.codes || !w.sc) throw std::runtime_error("nvf4_gemv: no weights");
    if (cols % 32) throw std::runtime_error("nvf4_gemv: cols must be multiple of 32");
    if (T < 1 || T > 16) throw std::runtime_error("nvf4_gemv: T out of range");
    const block_q8_1* yq = (const block_q8_1*) y;
    int rpw = T <= 2 ? (rows >= 4096 ? 2 : 1)
                     : (rows >= 2048 ? 4 : (rows >= 512 ? 2 : 1));
    if (const char* e = std::getenv("GL_NVF4_RPW")) {   // tuning override: force the row-sharing factor
        const int v = std::atoi(e);
        if (v == 1 || v == 2 || v == 4) rpw = v;
    }
    const int warps = (T >= 3 && rpw == 4) ? 4 : 8;
    const dim3 grid((rows + warps * rpw - 1) / (warps * rpw));
    const int threads = warps * 32;
#define NVF4_LAUNCH_TT(TT)                                                                     \
    {                                                                                          \
        constexpr int TTv = TT;                                                                \
        if (rpw == 4) k_nvf4_gemv<TTv, 4><<<grid, threads, 0, s>>>(w.codes, w.sc, w.S, rows, cols, yq, out, out_stride); \
        else if (rpw == 2) k_nvf4_gemv<TTv, 2><<<grid, threads, 0, s>>>(w.codes, w.sc, w.S, rows, cols, yq, out, out_stride); \
        else k_nvf4_gemv<TTv, 1><<<grid, threads, 0, s>>>(w.codes, w.sc, w.S, rows, cols, yq, out, out_stride);           \
    }
#define NVF4_LAUNCH_TC(TT)                                                                     \
    {                                                                                          \
        constexpr int TTv = TT;                                                                \
        if (rpw == 4) k_nvf4_gemv_tc<TTv, 4, 4><<<grid, threads, 0, s>>>(w.codes, w.sc, w.S, rows, cols, yq, out, out_stride); \
        else if (rpw == 2) k_nvf4_gemv_tc<TTv, 2, 4><<<grid, threads, 0, s>>>(w.codes, w.sc, w.S, rows, cols, yq, out, out_stride); \
        else k_nvf4_gemv_tc<TTv, 1, 4><<<grid, threads, 0, s>>>(w.codes, w.sc, w.S, rows, cols, yq, out, out_stride);       \
    }
    switch (T) {
        case 1: NVF4_LAUNCH_TT(1); break;
        case 2: NVF4_LAUNCH_TT(2); break;
        case 3: NVF4_LAUNCH_TT(3); break;
        case 4: NVF4_LAUNCH_TT(4); break;
        case 5: NVF4_LAUNCH_TC(5); break;
        case 6: NVF4_LAUNCH_TC(6); break;
        case 7: NVF4_LAUNCH_TC(7); break;
        case 8: NVF4_LAUNCH_TC(8); break;
        case 9: NVF4_LAUNCH_TC(9); break;
        case 10: NVF4_LAUNCH_TC(10); break;
        case 11: NVF4_LAUNCH_TC(11); break;
        case 12: NVF4_LAUNCH_TC(12); break;
        case 13: NVF4_LAUNCH_TC(13); break;
        case 14: NVF4_LAUNCH_TC(14); break;
        case 15: NVF4_LAUNCH_TC(15); break;
        case 16: NVF4_LAUNCH_TC(16); break;
        default: break;
    }
#undef NVF4_LAUNCH_TT
#undef NVF4_LAUNCH_TC
    ck(cudaGetLastError(), "nvf4_gemv");
}

template <int T, int R, int TC>
__global__ void __launch_bounds__(128) k_nvf4_gemv_segs_tc(Nvf4Segs g, int cols, const block_q8_1* __restrict__ y) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int grow0 = (blockIdx.x * 4 + warp) * R;
    const int total = g.cum[g.nsegs - 1];
    if (grow0 >= total) return;
    int seg = 0;
    while (seg + 1 < g.nsegs && grow0 >= g.cum[seg]) ++seg;
    const int prev = seg ? g.cum[seg - 1] : 0;
    const int row0 = grow0 - prev;
    const int seg_rows = g.cum[seg] - prev;
    const uint8_t* codes = g.codes[seg];
    const uint8_t* sc = g.sc[seg];
    const float S = g.S[seg];
    float* out = g.out[seg];
    const int out_stride = g.out_stride[seg];
    const int nb = cols >> 5;
    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;
    for (int b = lane; b < nb; b += 32) {
        int wtmp[R][8];
        float s0[R], s1[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = min(row0 + r, seg_rows - 1);
            const uint4 cw = __ldg(reinterpret_cast<const uint4*>(codes + (size_t) row * (cols >> 1) + b * 16));
            unsigned w0, w1, w2, w3, w4, w5, w6, w7;
            nvf4_e2m1_word(cw.x, w0, w1);
            nvf4_e2m1_word(cw.y, w2, w3);
            nvf4_e2m1_word(cw.z, w4, w5);
            nvf4_e2m1_word(cw.w, w6, w7);
            wtmp[r][0] = (int) w0; wtmp[r][1] = (int) w1; wtmp[r][2] = (int) w2; wtmp[r][3] = (int) w3;
            wtmp[r][4] = (int) w4; wtmp[r][5] = (int) w5; wtmp[r][6] = (int) w6; wtmp[r][7] = (int) w7;
            const uint16_t sc2u = __ldg(reinterpret_cast<const uint16_t*>(sc + (size_t) row * (cols >> 4) + 2 * b));
            s0[r] = ue4m3_half_exact(sc2u & 0xFFu) * S;
            s1[r] = ue4m3_half_exact(sc2u >> 8) * S;
        }
#pragma unroll
        for (int t0 = 0; t0 < T; t0 += TC) {
            int a0[TC][4], a1[TC][4];
            float da[TC];
#pragma unroll
            for (int tt = 0; tt < TC; ++tt) {
                const int t = min(t0 + tt, T - 1);
                const block_q8_1* yb = y + (size_t) t * nb + b;
                const int* yq = reinterpret_cast<const int*>(yb->qs);
                a0[tt][0] = __ldg(yq + 0); a0[tt][1] = __ldg(yq + 1); a0[tt][2] = __ldg(yq + 2); a0[tt][3] = __ldg(yq + 3);
                a1[tt][0] = __ldg(yq + 4); a1[tt][1] = __ldg(yq + 5); a1[tt][2] = __ldg(yq + 6); a1[tt][3] = __ldg(yq + 7);
                da[tt] = __half2float(__low2half(yb->ds));
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (row0 + r >= seg_rows) continue;
#pragma unroll
                for (int tt = 0; tt < TC; ++tt) {
                    if (t0 + tt >= T) break;
                    int d0 = __dp4a(wtmp[r][0], a0[tt][0], 0);
                    d0 = __dp4a(wtmp[r][1], a0[tt][1], d0);
                    d0 = __dp4a(wtmp[r][2], a0[tt][2], d0);
                    d0 = __dp4a(wtmp[r][3], a0[tt][3], d0);
                    int d1 = __dp4a(wtmp[r][4], a1[tt][0], 0);
                    d1 = __dp4a(wtmp[r][5], a1[tt][1], d1);
                    d1 = __dp4a(wtmp[r][6], a1[tt][2], d1);
                    d1 = __dp4a(wtmp[r][7], a1[tt][3], d1);
                    acc[r][t0 + tt] += da[tt] * (s0[r] * (float) d0 + s1[r] * (float) d1);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && row0 + r < seg_rows) out[(size_t) t * out_stride + row0 + r] = v;
        }
}

void nvf4_gemv_segs(const Nvf4Segs& segs, int cols, const void* y, int T, cudaStream_t s) {
    if (segs.nsegs <= 0 || segs.nsegs > 4) throw std::runtime_error("nvf4_gemv_segs: bad nsegs");
    if (cols % 32) throw std::runtime_error("nvf4_gemv_segs: cols must be multiple of 32");
    if (T < 1 || T > 16) throw std::runtime_error("nvf4_gemv_segs: T out of range");
    const int total = segs.cum[segs.nsegs - 1];
    const block_q8_1* yq = (const block_q8_1*) y;
    const int rpw = T <= 2 ? 2 : 4;
    const dim3 grid((total + 4 * rpw - 1) / (4 * rpw));
#define NVF4_SEGS_L(TT) \
    if (rpw == 4) k_nvf4_gemv_segs_tc<TT, 4, 4><<<grid, 128, 0, s>>>(segs, cols, yq); \
    else k_nvf4_gemv_segs_tc<TT, 2, 4><<<grid, 128, 0, s>>>(segs, cols, yq);
    switch (T) {
        case 1: NVF4_SEGS_L(1); break; case 2: NVF4_SEGS_L(2); break;
        case 3: NVF4_SEGS_L(3); break; case 4: NVF4_SEGS_L(4); break;
        case 5: NVF4_SEGS_L(5); break; case 6: NVF4_SEGS_L(6); break;
        case 7: NVF4_SEGS_L(7); break; case 8: NVF4_SEGS_L(8); break;
        case 9: NVF4_SEGS_L(9); break; case 10: NVF4_SEGS_L(10); break;
        case 11: NVF4_SEGS_L(11); break; case 12: NVF4_SEGS_L(12); break;
        case 13: NVF4_SEGS_L(13); break; case 14: NVF4_SEGS_L(14); break;
        case 15: NVF4_SEGS_L(15); break; case 16: NVF4_SEGS_L(16); break;
        default: break;
    }
#undef NVF4_SEGS_L
    ck(cudaGetLastError(), "nvf4_gemv_segs");
}

__global__ void k_dequant_nvf4_f16(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ sc, float S, int nrows,
                                   int ncols, __half* __restrict__ dst) {
    const size_t total = (size_t) nrows * (ncols >> 1);  // one byte: two columns
    const size_t rpb = ncols >> 1;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t) gridDim.x * blockDim.x) {
        const size_t row = i / rpb;
        const int c2 = (int)(i % rpb);
        const uint8_t b = codes[i];
        const float s = ue4m3_half_exact(sc[row * (ncols >> 4) + (c2 >> 3)]) * S;
        dst[2 * i] = __float2half((float) e2m1_x2(b & 15) * s);
        dst[2 * i + 1] = __float2half((float) e2m1_x2(b >> 4) * s);
    }
}

void dequant_nvf4_f16(const NVF4& w, int nrows, int ncols, __half* dst, cudaStream_t s) {
    if (!w.codes || !w.sc) throw std::runtime_error("dequant_nvf4_f16: no weights");
    if (ncols % 32) throw std::runtime_error("dequant_nvf4_f16: cols must be multiple of 32");
    const size_t total = (size_t) nrows * (ncols >> 1);
    size_t blocks = (total + 255) / 256;
    if (blocks > 4096) blocks = 4096;
    k_dequant_nvf4_f16<<<(int) blocks, 256, 0, s>>>(w.codes, w.sc, w.S, nrows, ncols, dst);
    ck(cudaGetLastError(), "dequant_nvf4_f16");
}

__global__ void k_nvf4_rows(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ sc, float S, int ncols,
                            const int* __restrict__ rowids, int nids, float* __restrict__ out) {
    const int r = blockIdx.x;
    if (r >= nids) return;
    const int row = rowids[r];
    const uint8_t* cb = codes + (size_t) row * (ncols >> 1);
    const uint8_t* srow = sc + (size_t) row * (ncols >> 4);
    float* o = out + (size_t) r * ncols;
    for (int i = threadIdx.x; i < ncols; i += blockDim.x) {
        const uint8_t b = cb[i >> 1];
        const int nib = (i & 1) ? (b >> 4) : (b & 15);
        o[i] = (float) e2m1_x2(nib) * ue4m3_half_exact(srow[i >> 4]) * S;
    }
}

void nvf4_rows(const NVF4& w, int ncols, const int* rowids, int nids, float* out, cudaStream_t s) {
    if (!w.codes || !w.sc) throw std::runtime_error("nvf4_rows: no weights");
    if (nids <= 0) return;
    k_nvf4_rows<<<nids, 256, 0, s>>>(w.codes, w.sc, w.S, ncols, rowids, nids, out);
    ck(cudaGetLastError(), "nvf4_rows");
}

// Embedding lookup over an NVF4 matrix: ids outside [lo, lo+rows_held) get a zero row, as k_embed_lookup does.
__global__ void k_nvf4_embed(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ sc, float S, int ncols,
                             int lo, int rows_held, const uint32_t* __restrict__ ids, int nids, float* __restrict__ out) {
    const int row = blockIdx.x;
    if (row >= nids) return;
    const int id = (int) ids[row];
    float* dst = out + (size_t) row * ncols;
    if (id < lo || id >= lo + rows_held) {
        for (int c = threadIdx.x; c < ncols; c += blockDim.x) dst[c] = 0.f;
        return;
    }
    const uint8_t* cb = codes + (size_t)(id - lo) * (ncols >> 1);
    const uint8_t* srow = sc + (size_t)(id - lo) * (ncols >> 4);
    for (int c = threadIdx.x; c < ncols; c += blockDim.x) {
        const uint8_t b = cb[c >> 1];
        const int nib = (c & 1) ? (b >> 4) : (b & 15);
        dst[c] = (float) e2m1_x2(nib) * ue4m3_half_exact(srow[c >> 4]) * S;
    }
}

void nvf4_embed_rows(const NVF4& w, int ncols, int lo, int rows_held, const uint32_t* ids, int nids, float* out,
                     cudaStream_t s) {
    if (!w.codes || !w.sc) throw std::runtime_error("nvf4_embed_rows: no weights");
    if (nids <= 0) return;
    k_nvf4_embed<<<nids, 256, 0, s>>>(w.codes, w.sc, w.S, ncols, lo, rows_held, ids, nids, out);
    ck(cudaGetLastError(), "nvf4_embed_rows");
}

// The tail columns [cap, stride) of each logits row become -INFINITY: a packed vocabulary's zero rows must not win a
// sample or an argmax.
__global__ void k_logits_mask_tail(float* __restrict__ logits, int rows, int stride, int cap) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t tail = (size_t)(stride - cap);
    if (i >= (size_t) rows * tail) return;
    logits[(size_t)(i / tail) * stride + cap + (int)(i % tail)] = -INFINITY;
}
void logits_mask_tail(float* logits, int rows, int stride, int cap, cudaStream_t s) {
    if (cap >= stride || rows <= 0) return;
    const size_t total = (size_t) rows * (stride - cap);
    size_t blocks = (total + 255) / 256;
    if (blocks > 4096) blocks = 4096;
    k_logits_mask_tail<<<(int) blocks, 256, 0, s>>>(logits, rows, stride, cap);
    ck(cudaGetLastError(), "logits_mask_tail");
}

__global__ void k_cast_f16_f32(const __half* __restrict__ src, float* __restrict__ dst, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        dst[i] = __half2float(src[i]);
}
void cast_f16_f32(const __half* src, float* dst, int n, cudaStream_t s) {
    int blocks = (n + 255) / 256;
    if (blocks > 4096) blocks = 4096;
    k_cast_f16_f32<<<blocks, 256, 0, s>>>(src, dst, n);
    ck(cudaGetLastError(), "cast_f16_f32");
}

__global__ void k_logits_argmax(const float* __restrict__ logits, int local_vocab, int vocab_offset,
                                int* __restrict__ out_ids, float* __restrict__ out_vals) {
    const int row = blockIdx.x;
    const float* xr = logits + (size_t) row * local_vocab;
    float best_v = -INFINITY;
    int best_i = 0;
    for (int i = threadIdx.x; i < local_vocab; i += blockDim.x) {
        const float v = xr[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, o);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sv[16];
    __shared__ int si[16];
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    if (l == 0) { sv[w] = best_v; si[w] = best_i; }
    __syncthreads();
    if (w == 0) {
        float fv = l < nw ? sv[l] : -INFINITY;
        int fi = l < nw ? si[l] : 0;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, fv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, fi, o);
            if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
        }
        if (l == 0) {
            out_ids[row] = vocab_offset + fi;
            out_vals[row] = fv;
        }
    }
}
void logits_argmax(const float* logits, int rows, int local_vocab, int vocab_offset, int* out_ids, float* out_vals,
                   cudaStream_t s) {
    k_logits_argmax<<<rows, 512, 0, s>>>(logits, local_vocab, vocab_offset, out_ids, out_vals);
    ck(cudaGetLastError(), "logits_argmax");
}

__global__ void k_logits_sample_cand(float* __restrict__ logits, int local_vocab, int vocab_offset, float out_mult,
                                     float softcap, float inv_t, float thresh, int* __restrict__ cand_ids,
                                     float* __restrict__ cand_vals, int* __restrict__ cand_cnt,
                                     float* __restrict__ out_max, float* __restrict__ out_sum) {
    (void) thresh;
    const int row = blockIdx.x;
    float* lg = logits + (size_t) row * local_vocab;
    __shared__ float sh[32];
    __shared__ int hist[2048];
    __shared__ uint32_t s_prefix;
    __shared__ int s_remaining;
    __shared__ int s_cnt;

    float mx = -INFINITY;
    for (int i = threadIdx.x; i < local_vocab; i += blockDim.x) {
        const float v = softcap * tanhf(lg[i] * out_mult / softcap) * inv_t;
        lg[i] = v;
        mx = fmaxf(mx, v);
    }
    mx = block_max(mx, sh);
    float sum = 0.f;
    for (int i = threadIdx.x; i < local_vocab; i += blockDim.x) sum += expf(lg[i] - mx);
    sum = block_sum(sum, sh);

    const int topk = local_vocab < 256 ? local_vocab : 256;
    if (threadIdx.x == 0) {
        out_max[row] = mx;
        out_sum[row] = sum;
        cand_cnt[row] = topk;
        s_prefix = 0;
        s_remaining = topk;
        s_cnt = 0;
    }
    __syncthreads();

#pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = pass == 0 ? 21 : (pass == 1 ? 10 : 0);
        const int bits = pass == 2 ? 10 : 11;
        const int nb = 1 << bits;
        for (int i = threadIdx.x; i < nb; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        const uint32_t prefix = s_prefix;
        const uint32_t hi_mask = (pass == 0) ? 0u : ~((1u << (shift + bits)) - 1u);
        for (int i = threadIdx.x; i < local_vocab; i += blockDim.x) {
            const uint32_t u = float_asc_key(lg[i]);
            if ((u & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(u >> shift) & (nb - 1)], 1);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const int remaining = s_remaining;
            int chosen = 0, above = 0;
            for (int b = nb - 1; b >= 0; --b) {
                if (above + hist[b] >= remaining) { chosen = b; break; }
                above += hist[b];
            }
            s_remaining = remaining - above;
            s_prefix |= (uint32_t) chosen << shift;
        }
        __syncthreads();
    }
    const uint32_t prefix = s_prefix;
    int* cids = cand_ids + (size_t) row * kMaxCand;
    float* cvals = cand_vals + (size_t) row * kMaxCand;

    for (int i = threadIdx.x; i < local_vocab; i += blockDim.x) {
        const float v = lg[i];
        if (float_asc_key(v) > prefix) {
            const int slot = atomicAdd(&s_cnt, 1);
            if (slot < topk) {
                cids[slot] = vocab_offset + i;
                cvals[slot] = v;
            }
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < local_vocab; i += blockDim.x) {
        const float v = lg[i];
        if (float_asc_key(v) == prefix) {
            const int slot = atomicAdd(&s_cnt, 1);
            if (slot < topk) {
                cids[slot] = vocab_offset + i;
                cvals[slot] = v;
            }
        }
    }
}
// Multi-block sampling head: the single-block kernel above leaves most SMs idle (only `rows` blocks) and its
// radix passes run latency-bound. Same algorithm and selection semantics, split across kSampleSplits column
// chunks per row with float4 loads; the last block of a row's histogram pass (ticket pattern) reduces the
// partials, picks the next prefix bits and re-zeroes the histogram. out_max is exact (max is order-free);
// out_sum sums per-chunk partials, so it can differ from the single-block reduction by a few ULP.
constexpr int kSampleSplits = 24;

__global__ void __launch_bounds__(256)
k_sample_p1(float* __restrict__ logits, int vocab, float out_mult, float softcap, float inv_t,
            int* __restrict__ cand_cnt, SampleScratch* __restrict__ sc, int rows) {
    const int row = blockIdx.y, split = blockIdx.x;
    if (row >= rows) return;
    float* lg = logits + (size_t) row * vocab;
    if (split == 0) {
        for (int i = threadIdx.x; i < 2048; i += blockDim.x) sc->hist[row * 2048 + i] = 0;
        if (threadIdx.x == 0) {
            sc->arrive[row] = 0;
            sc->gcnt[row] = 0;
            sc->prefix[row] = 0;
            sc->remaining[row] = vocab < 256 ? vocab : 256;
            cand_cnt[row] = vocab < 256 ? vocab : 256;
        }
    }
    const int ch = ((vocab + kSampleSplits - 1) / kSampleSplits + 3) & ~3;
    const int lo = split * ch, hi = min(vocab, lo + ch);
    float mx = -INFINITY;
    if (lo < hi) {
        if (((reinterpret_cast<uintptr_t>(lg + lo)) & 15) == 0) {
            int i = lo + threadIdx.x * 4;
            for (; i + 3 < hi; i += blockDim.x * 4) {
                float4 v = *reinterpret_cast<const float4*>(lg + i);
                v.x = softcap * tanhf(v.x * out_mult / softcap) * inv_t;
                v.y = softcap * tanhf(v.y * out_mult / softcap) * inv_t;
                v.z = softcap * tanhf(v.z * out_mult / softcap) * inv_t;
                v.w = softcap * tanhf(v.w * out_mult / softcap) * inv_t;
                *reinterpret_cast<float4*>(lg + i) = v;
                mx = fmaxf(mx, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
            }
            for (; i < hi; ++i) {
                const float v = softcap * tanhf(lg[i] * out_mult / softcap) * inv_t;
                lg[i] = v;
                mx = fmaxf(mx, v);
            }
        } else {
            for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
                const float v = softcap * tanhf(lg[i] * out_mult / softcap) * inv_t;
                lg[i] = v;
                mx = fmaxf(mx, v);
            }
        }
    }
    __shared__ float sh[32];
    mx = block_max(mx, sh);
    if (threadIdx.x == 0) sc->part_max[row * kSampleSplits + split] = mx;
}

__global__ void __launch_bounds__(256)
k_sample_hist(float* __restrict__ logits, int vocab, int pass, float* __restrict__ out_max,
              float* __restrict__ out_sum, SampleScratch* __restrict__ sc, int rows) {
    const int row = blockIdx.y, split = blockIdx.x;
    if (row >= rows) return;
    const float* lg = logits + (size_t) row * vocab;   // softcap-transformed in place by p1
    __shared__ float sh[32];
    __shared__ float s_mx;
    __shared__ int s_last;
    __shared__ int s_chunk[256];
    float mx = -INFINITY, sm = 0.f;
    if (pass == 0) {
        if ((threadIdx.x >> 5) == 0) {
            float m = threadIdx.x < kSampleSplits ? sc->part_max[row * kSampleSplits + threadIdx.x] : -INFINITY;
            m = wmaxf(m);
            if (threadIdx.x == 0) s_mx = m;
        }
        __syncthreads();
        mx = s_mx;
    }
    const int shift = pass == 0 ? 21 : (pass == 1 ? 10 : 0);
    const int bits = pass == 2 ? 10 : 11;
    const int nb = 1 << bits;
    const uint32_t prefix = sc->prefix[row];
    const uint32_t hi_mask = (pass == 0) ? 0u : ~((1u << (shift + bits)) - 1u);
    const int ch = ((vocab + kSampleSplits - 1) / kSampleSplits + 3) & ~3;
    const int lo = split * ch, hi = min(vocab, lo + ch);
    int* hist = sc->hist + row * 2048;
    if (lo < hi) {
        if (((reinterpret_cast<uintptr_t>(lg + lo)) & 15) == 0) {
            int i = lo + threadIdx.x * 4;
            for (; i + 3 < hi; i += blockDim.x * 4) {
                const float4 v = *reinterpret_cast<const float4*>(lg + i);
                if (pass == 0) sm += expf(v.x - mx) + expf(v.y - mx) + expf(v.z - mx) + expf(v.w - mx);
                uint32_t u;
                u = float_asc_key(v.x); if ((u & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(u >> shift) & (nb - 1)], 1);
                u = float_asc_key(v.y); if ((u & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(u >> shift) & (nb - 1)], 1);
                u = float_asc_key(v.z); if ((u & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(u >> shift) & (nb - 1)], 1);
                u = float_asc_key(v.w); if ((u & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(u >> shift) & (nb - 1)], 1);
            }
            for (; i < hi; ++i) {
                const float v = lg[i];
                if (pass == 0) sm += expf(v - mx);
                const uint32_t u = float_asc_key(v);
                if ((u & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(u >> shift) & (nb - 1)], 1);
            }
        } else {
            for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
                const float v = lg[i];
                if (pass == 0) sm += expf(v - mx);
                const uint32_t u = float_asc_key(v);
                if ((u & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(u >> shift) & (nb - 1)], 1);
            }
        }
    }
    if (pass == 0) {
        sm = block_sum(sm, sh);
        if (threadIdx.x == 0) sc->part_sum[row * kSampleSplits + split] = sm;
    }
    // Ticket: the row's last split block reduces the partials, picks this pass's prefix bits and re-zeroes
    // the histogram for the next pass. The threadfence publishes this block's atomic adds before the ticket.
    __syncthreads();
    __threadfence();
    if (threadIdx.x == 0) {
        const int n = atomicAdd(&sc->arrive[row], 1);
        s_last = (n == kSampleSplits - 1);
        if (s_last) sc->arrive[row] = 0;
    }
    __syncthreads();
    if (!s_last) return;
    if (pass == 0 && threadIdx.x == 0) {
        out_max[row] = s_mx;
        float total = 0.f;
        for (int p = 0; p < kSampleSplits; ++p) total += sc->part_sum[row * kSampleSplits + p];
        out_sum[row] = total;
    }
    const int csize = nb >> 8;
    {
        int local = 0;
        const int base = threadIdx.x * csize;
        for (int b = base; b < base + csize; ++b) local += hist[b];
        s_chunk[threadIdx.x] = local;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int remaining = sc->remaining[row];
        int above = 0, chosen_chunk = -1;
        for (int t = 255; t >= 0; --t) {
            if (above + s_chunk[t] >= remaining) { chosen_chunk = t; break; }
            above += s_chunk[t];
        }
        if (chosen_chunk < 0) chosen_chunk = 0;
        const int cbase = chosen_chunk * csize;
        int ab = above, chosen = cbase;
        for (int b = cbase + csize - 1; b >= cbase; --b) {
            if (ab + hist[b] >= remaining) { chosen = b; break; }
            ab += hist[b];
        }
        sc->remaining[row] = remaining - ab;
        sc->prefix[row] |= (uint32_t) chosen << shift;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) hist[i] = 0;
}

__global__ void __launch_bounds__(256)
k_sample_gather(const float* __restrict__ logits, int vocab, int vocab_offset, int eq_phase,
                int* __restrict__ cand_ids, float* __restrict__ cand_vals, SampleScratch* __restrict__ sc, int rows) {
    const int row = blockIdx.y, split = blockIdx.x;
    if (row >= rows) return;
    const float* lg = logits + (size_t) row * vocab;
    const uint32_t prefix = sc->prefix[row];
    const int topk = vocab < 256 ? vocab : 256;
    int* cids = cand_ids + (size_t) row * kMaxCand;
    float* cvals = cand_vals + (size_t) row * kMaxCand;
    const int ch = ((vocab + kSampleSplits - 1) / kSampleSplits + 3) & ~3;
    const int lo = split * ch, hi = min(vocab, lo + ch);
    if (lo < hi) {
        if (((reinterpret_cast<uintptr_t>(lg + lo)) & 15) == 0) {
            int i = lo + threadIdx.x * 4;
            for (; i + 3 < hi; i += blockDim.x * 4) {
                const float4 v = *reinterpret_cast<const float4*>(lg + i);
                uint32_t u;
                u = float_asc_key(v.x); bool hit = eq_phase ? (u == prefix) : (u > prefix);
                if (hit) { int slot = atomicAdd(&sc->gcnt[row], 1); if (slot < topk) { cids[slot] = vocab_offset + i; cvals[slot] = v.x; } }
                u = float_asc_key(v.y); hit = eq_phase ? (u == prefix) : (u > prefix);
                if (hit) { int slot = atomicAdd(&sc->gcnt[row], 1); if (slot < topk) { cids[slot] = vocab_offset + i + 1; cvals[slot] = v.y; } }
                u = float_asc_key(v.z); hit = eq_phase ? (u == prefix) : (u > prefix);
                if (hit) { int slot = atomicAdd(&sc->gcnt[row], 1); if (slot < topk) { cids[slot] = vocab_offset + i + 2; cvals[slot] = v.z; } }
                u = float_asc_key(v.w); hit = eq_phase ? (u == prefix) : (u > prefix);
                if (hit) { int slot = atomicAdd(&sc->gcnt[row], 1); if (slot < topk) { cids[slot] = vocab_offset + i + 3; cvals[slot] = v.w; } }
            }
            for (; i < hi; ++i) {
                const float v = lg[i];
                const uint32_t u = float_asc_key(v);
                if ((eq_phase ? (u == prefix) : (u > prefix))) {
                    const int slot = atomicAdd(&sc->gcnt[row], 1);
                    if (slot < topk) { cids[slot] = vocab_offset + i; cvals[slot] = v; }
                }
            }
        } else {
            for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
                const float v = lg[i];
                const uint32_t u = float_asc_key(v);
                if ((eq_phase ? (u == prefix) : (u > prefix))) {
                    const int slot = atomicAdd(&sc->gcnt[row], 1);
                    if (slot < topk) { cids[slot] = vocab_offset + i; cvals[slot] = v; }
                }
            }
        }
    }
}

void logits_sample_cand(float* logits, int rows, int local_vocab, int vocab_offset, float out_mult, float softcap,
                        float inv_t, float thresh, int* cand_ids, float* cand_vals, int* cand_cnt, float* out_max,
                        float* out_sum, cudaStream_t s, SampleScratch* scratch) {
    if (scratch && rows > 0 && rows <= 16 && local_vocab >= 4096) {
        const dim3 grid(kSampleSplits, (unsigned) rows);
        k_sample_p1<<<grid, 256, 0, s>>>(logits, local_vocab, out_mult, softcap, inv_t, cand_cnt, scratch, rows);
        k_sample_hist<<<grid, 256, 0, s>>>(logits, local_vocab, 0, out_max, out_sum, scratch, rows);
        k_sample_hist<<<grid, 256, 0, s>>>(logits, local_vocab, 1, out_max, out_sum, scratch, rows);
        k_sample_hist<<<grid, 256, 0, s>>>(logits, local_vocab, 2, out_max, out_sum, scratch, rows);
        k_sample_gather<<<grid, 256, 0, s>>>(logits, local_vocab, vocab_offset, 0, cand_ids, cand_vals, scratch, rows);
        k_sample_gather<<<grid, 256, 0, s>>>(logits, local_vocab, vocab_offset, 1, cand_ids, cand_vals, scratch, rows);
    } else {
        k_logits_sample_cand<<<rows, 512, 0, s>>>(logits, local_vocab, vocab_offset, out_mult, softcap, inv_t, thresh,
                                                  cand_ids, cand_vals, cand_cnt, out_max, out_sum);
    }
    ck(cudaGetLastError(), "logits_sample_cand");
}

// ------------------------------------------------------------------ Prefill FlashAttention (BT=8 tokens x 16 Q heads sharing 1 KV head, HMMA.1688)
// 1 block = 8 token rows x 16 Q heads (256 threads = 8 warps, 1 token per warp).
// Q[16][128] and O[16][128] stay in registers; 8 warps share one kv_sh[32][136] tile -> 8x16 = 128x less KV HBM traffic.
// Stage a full-attention layer's KvQ8 prefix [from, to) into contiguous F16 rows for the FA2 prompt kernel: one
// block per position, 128 threads widening qs x d into half. The full-attention ring never wraps (cap = context),
// so a position is its own slot.
__global__ void k_stage_kv_f16(const KvQ8* __restrict__ kv_k, const KvQ8* __restrict__ kv_v,
                               __half* __restrict__ dk, __half* __restrict__ dv, int from, int to) {
    const int pos = from + blockIdx.x;
    if (pos >= to) return;
    const int d = threadIdx.x;
    const float kk = __half2float(kv_k[pos].d[d >> 5]);
    const float vv = __half2float(kv_v[pos].d[d >> 5]);
    dk[(size_t) pos * 128 + d] = __float2half((float) kv_k[pos].qs[d] * kk);
    dv[(size_t) pos * 128 + d] = __float2half((float) kv_v[pos].qs[d] * vv);
}
void stage_kv_f16(const KvQ8* kv_k, const KvQ8* kv_v, __half* dk, __half* dv, int from, int to, cudaStream_t s) {
    if (to <= from) return;
    k_stage_kv_f16<<<(unsigned)(to - from), 128, 0, s>>>(kv_k, kv_v, dk, dv, from, to);
    ck(cudaGetLastError(), "stage_kv_f16");
}

// Stage a ring-wrapped KvQ8 slice [key_start, key_start + nkeys) into contiguous F16 rows [0, nkeys) for sliding FA2.
__global__ void k_stage_kv_ring_f16(const KvQ8* __restrict__ kv_k, const KvQ8* __restrict__ kv_v, int cap,
                                    __half* __restrict__ dk, __half* __restrict__ dv, int key_start, int nkeys) {
    const int j = blockIdx.x;
    if (j >= nkeys) return;
    const int slot = (key_start + j) % cap;
    const int d = threadIdx.x;
    const float kk = __half2float(kv_k[slot].d[d >> 5]);
    const float vv = __half2float(kv_v[slot].d[d >> 5]);
    dk[(size_t) j * 128 + d] = __float2half((float) kv_k[slot].qs[d] * kk);
    dv[(size_t) j * 128 + d] = __float2half((float) kv_v[slot].qs[d] * vv);
}
void stage_kv_ring_f16(const KvQ8* kv_k, const KvQ8* kv_v, int cap, __half* dk, __half* dv, int key_start, int nkeys,
                       cudaStream_t s) {
    if (nkeys <= 0) return;
    k_stage_kv_ring_f16<<<(unsigned) nkeys, 128, 0, s>>>(kv_k, kv_v, cap, dk, dv, key_start, nkeys);
    ck(cudaGetLastError(), "stage_kv_ring_f16");
}

__global__ void __launch_bounds__(256) k_pf_flash_attn_q8(const float* __restrict__ q,
                                                          const KvQ8* __restrict__ kv_k,
                                                          const KvQ8* __restrict__ kv_v, int cap, int rows, int pos0,
                                                          int window, float* __restrict__ out) {
    const int t0 = blockIdx.x * 16;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int j_lo = window > 0 ? max(0, (pos0 + t0) - window + 1) : 0;
    const int t_last = min(rows - 1, t0 + 15);
    const int j_hi_block = pos0 + t_last + 1;

    const int g4 = lane >> 2;    // 0..7 (row within 8)
    const int l4 = lane & 3;     // 0..3 (col pair)
    const int c0 = l4 * 2;

    int t_tok[2];
    bool live_tok[2];
    int j_lo_tok[2], j_hi_tok[2];
    uint32_t q_frag[2][16][2];
    float o_frag[2][16][4];
    float m_lo[2], m_hi[2], l_lo[2], l_hi[2];

#pragma unroll
    for (int u = 0; u < 2; ++u) {
        t_tok[u] = t0 + warp + u * 8;
        live_tok[u] = t_tok[u] < rows;
        const int qpos = pos0 + (live_tok[u] ? t_tok[u] : rows - 1);
        j_hi_tok[u] = live_tok[u] ? (qpos + 1) : 0;
        j_lo_tok[u] = window > 0 ? max(0, qpos - window + 1) : 0;
        m_lo[u] = -INFINITY; m_hi[u] = -INFINITY;
        l_lo[u] = 0.0f; l_hi[u] = 0.0f;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb)
#pragma unroll
            for (int i = 0; i < 4; ++i) o_frag[u][nb][i] = 0.0f;
        if (live_tok[u]) {
            const float* qt = q + (size_t) t_tok[u] * 16 * 128;
#pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const int kcol = ks * 8 + c0;
                const __half2 h0 = __floats2half2_rn(qt[g4 * 128 + kcol], qt[g4 * 128 + kcol + 1]);
                const __half2 h1 = __floats2half2_rn(qt[(g4 + 8) * 128 + kcol], qt[(g4 + 8) * 128 + kcol + 1]);
                q_frag[u][ks][0] = *reinterpret_cast<const uint32_t*>(&h0);
                q_frag[u][ks][1] = *reinterpret_cast<const uint32_t*>(&h1);
            }
        }
    }

    __shared__ __half kv_sh[32][136];
    __shared__ __half p_sh[8][2][16][32];

    const int u_sub = tid >> 4;  // 0..15
    const int g16 = tid & 15;    // 0..15 (8 bytes per thread)

    for (int j0 = j_lo; j0 < j_hi_block; j0 += 32) {
        const int cnt = min(32, j_hi_block - j0);
        // 1) All 8 warps cooperatively load and dequantize K[cnt][128] once into kv_sh using coalesced 8B loads
        for (int base_u = 0; base_u < 32; base_u += 16) {
            const int u = base_u + u_sub;
            const int d0 = g16 * 8;
            if (u < cnt) {
                const int slot = (j0 + u) % cap;
                const uint2 v2 = __ldg(reinterpret_cast<const uint2*>(&kv_k[slot].qs[d0]));
                const float dk = __half2float(__ldg(&kv_k[slot].d[g16 >> 2]));
                const int* vp = reinterpret_cast<const int*>(&v2);
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 0]) =
                    __floats2half2_rn((float) (int8_t) (vp[0] & 0xFF) * dk, (float) (int8_t) ((vp[0] >> 8) & 0xFF) * dk);
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 2]) =
                    __floats2half2_rn((float) (int8_t) ((vp[0] >> 16) & 0xFF) * dk, (float) (int8_t) (vp[0] >> 24) * dk);
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 4]) =
                    __floats2half2_rn((float) (int8_t) (vp[1] & 0xFF) * dk, (float) (int8_t) ((vp[1] >> 8) & 0xFF) * dk);
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 6]) =
                    __floats2half2_rn((float) (int8_t) ((vp[1] >> 16) & 0xFF) * dk, (float) (int8_t) (vp[1] >> 24) * dk);
            } else {
                *reinterpret_cast<uint4*>(&kv_sh[u][d0]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // 2) QK^T + register online softmax (no 18KB s_sh!) for both tokens of this warp
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            if (live_tok[u] && j0 < j_hi_tok[u] && j0 + cnt > j_lo_tok[u]) {
                float sc[4][4];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                    for (int i = 0; i < 4; ++i) sc[nt][i] = 0.0f;
#pragma unroll
                for (int ks = 0; ks < 16; ++ks) {
                    const int kcol = ks * 8 + c0;
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_sh[nt * 8 + g4][kcol]);
                        hmma_1688(sc[nt], q_frag[u][ks][0], q_frag[u][ks][1], b0);
                    }
                }
                float rmax0 = -INFINITY, rmax1 = -INFINITY;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int kj = j0 + nt * 8 + c0;
                    const bool ok0 = (kj >= j_lo_tok[u] && kj < j_hi_tok[u]);
                    const bool ok1 = (kj + 1 >= j_lo_tok[u] && kj + 1 < j_hi_tok[u]);
                    if (!ok0) { sc[nt][0] = -INFINITY; sc[nt][2] = -INFINITY; }
                    if (!ok1) { sc[nt][1] = -INFINITY; sc[nt][3] = -INFINITY; }
                    rmax0 = fmaxf(rmax0, fmaxf(sc[nt][0], sc[nt][1]));
                    rmax1 = fmaxf(rmax1, fmaxf(sc[nt][2], sc[nt][3]));
                }
                rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
                rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
                rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
                rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));
                const float new_m0 = fmaxf(m_lo[u], rmax0);
                const float new_m1 = fmaxf(m_hi[u], rmax1);
                const float alpha0 = (m_lo[u] == -INFINITY) ? 0.0f : __expf(m_lo[u] - new_m0);
                const float alpha1 = (m_hi[u] == -INFINITY) ? 0.0f : __expf(m_hi[u] - new_m1);
                float rsum0 = 0.0f, rsum1 = 0.0f;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const float e00 = (sc[nt][0] > -1e30f) ? __expf(sc[nt][0] - new_m0) : 0.0f;
                    const float e01 = (sc[nt][1] > -1e30f) ? __expf(sc[nt][1] - new_m0) : 0.0f;
                    const float e10 = (sc[nt][2] > -1e30f) ? __expf(sc[nt][2] - new_m1) : 0.0f;
                    const float e11 = (sc[nt][3] > -1e30f) ? __expf(sc[nt][3] - new_m1) : 0.0f;
                    const int col = nt * 8 + c0;
                    *reinterpret_cast<__half2*>(&p_sh[warp][u][g4][col]) = __floats2half2_rn(e00, e01);
                    *reinterpret_cast<__half2*>(&p_sh[warp][u][g4 + 8][col]) = __floats2half2_rn(e10, e11);
                    rsum0 += e00 + e01;
                    rsum1 += e10 + e11;
                }
                rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
                rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
                rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
                rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
                m_lo[u] = new_m0;
                m_hi[u] = new_m1;
                l_lo[u] = l_lo[u] * alpha0 + rsum0;
                l_hi[u] = l_hi[u] * alpha1 + rsum1;
#pragma unroll
                for (int nb = 0; nb < 16; ++nb) {
                    o_frag[u][nb][0] *= alpha0;
                    o_frag[u][nb][1] *= alpha0;
                    o_frag[u][nb][2] *= alpha1;
                    o_frag[u][nb][3] *= alpha1;
                }
            }
        }
        __syncthreads();

        // 3) Cooperatively load and dequantize V[cnt][128] into kv_sh using coalesced 8B loads
        for (int base_u = 0; base_u < 32; base_u += 16) {
            const int u = base_u + u_sub;
            const int d0 = g16 * 8;
            if (u < cnt) {
                const int slot = (j0 + u) % cap;
                const uint2 v2 = __ldg(reinterpret_cast<const uint2*>(&kv_v[slot].qs[d0]));
                const float dv = __half2float(__ldg(&kv_v[slot].d[g16 >> 2]));
                const int* vp = reinterpret_cast<const int*>(&v2);
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 0]) =
                    __floats2half2_rn((float) (int8_t) (vp[0] & 0xFF) * dv, (float) (int8_t) ((vp[0] >> 8) & 0xFF) * dv);
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 2]) =
                    __floats2half2_rn((float) (int8_t) ((vp[0] >> 16) & 0xFF) * dv, (float) (int8_t) (vp[0] >> 24) * dv);
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 4]) =
                    __floats2half2_rn((float) (int8_t) (vp[1] & 0xFF) * dv, (float) (int8_t) ((vp[1] >> 8) & 0xFF) * dv);
                *reinterpret_cast<__half2*>(&kv_sh[u][d0 + 6]) =
                    __floats2half2_rn((float) (int8_t) ((vp[1] >> 16) & 0xFF) * dv, (float) (int8_t) (vp[1] >> 24) * dv);
            } else {
                *reinterpret_cast<uint4*>(&kv_sh[u][d0]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // 4) PV: O[16][128] += P[16][32] @ V[32][128] for both tokens
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            if (live_tok[u] && j0 < j_hi_tok[u] && j0 + cnt > j_lo_tok[u]) {
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int k0 = ks * 8 + c0;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&p_sh[warp][u][g4][k0]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&p_sh[warp][u][g4 + 8][k0]);
#pragma unroll
                    for (int nb = 0; nb < 16; ++nb) {
                        const int dcol = nb * 8 + g4;
                        const __half2 vb = __halves2half2(kv_sh[k0][dcol], kv_sh[k0 + 1][dcol]);
                        hmma_1688(o_frag[u][nb], a0, a1, *reinterpret_cast<const uint32_t*>(&vb));
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int u = 0; u < 2; ++u) {
        if (live_tok[u]) {
            float* ot = out + (size_t) t_tok[u] * 16 * 128;
            const float inv0 = l_lo[u] > 0.0f ? (1.0f / l_lo[u]) : 0.0f;
            const float inv1 = l_hi[u] > 0.0f ? (1.0f / l_hi[u]) : 0.0f;
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
                const int d0 = nb * 8 + c0;
                ot[g4 * 128 + d0] = o_frag[u][nb][0] * inv0;
                ot[g4 * 128 + d0 + 1] = o_frag[u][nb][1] * inv0;
                ot[(g4 + 8) * 128 + d0] = o_frag[u][nb][2] * inv1;
                ot[(g4 + 8) * 128 + d0 + 1] = o_frag[u][nb][3] * inv1;
            }
        }
    }
}

void pf_flash_attn_q8(const float* q, const KvQ8* kv_k, const KvQ8* kv_v, int cap, int rows, int nhead, int pos0,
                      int window, float* out, cudaStream_t s) {
    if (nhead != 16) throw std::runtime_error("pf_flash_attn_q8: expected nhead==16");
    k_pf_flash_attn_q8<<<(rows + 15) / 16, 256, 0, s>>>(q, kv_k, kv_v, cap, rows, pos0, window, out);
    ck(cudaGetLastError(), "pf_flash_attn_q8");
}

__global__ void k_dequant_q8s_f16(const int8_t* __restrict__ q, const uint16_t* __restrict__ d, int total_groups,
                                  __half* __restrict__ dst) {
    const int g = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (g >= total_groups) return;
    const int lane = threadIdx.x & 31;
    const float sc = __half2float(__ushort_as_half(d[g]));
    const int8_t v = q[(size_t) g * 32 + lane];
    dst[(size_t) g * 32 + lane] = __float2half((float) v * sc);
}
void dequant_q8s_f16(const Q8S& w, int nrows, int ncols, __half* dst, cudaStream_t s) {
    const int total = nrows * (ncols / 32);
    k_dequant_q8s_f16<<<(total + 7) / 8, 256, 0, s>>>(w.q, w.d, total, dst);
    ck(cudaGetLastError(), "dequant_q8s_f16");
}

// ------------------------------------------------------------------ Fused Q4KS SMEM dequant + HMMA.1688 GEMM
// Computes out[t][r] = sum_k W_q4ks[r][k] * Xh[t][k], for t < M, r < nrows, k < ncols.
// Block tile: 64 output rows (BM=64) x 64 tokens (BN=64), K-step = 32 (one Q4KS group).
// 256 threads = 8 warps (4 row-tiles of 16 x 2 token-tiles of 32).
__global__ void __launch_bounds__(256) k_q4ks_gemm_mma(const uint4* __restrict__ q, const uint16_t* __restrict__ ab,
                                                     const uint32_t* __restrict__ dm, int nrows, int ncols,
                                                     const __half* __restrict__ xh, int M, float* __restrict__ out) {
    const int r0 = blockIdx.x * 64;
    const int t0 = blockIdx.y * 64;
    if (r0 >= nrows || t0 >= M) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int w_r = warp >> 1;      // 0..3 -> 16 rows each
    const int w_t = warp & 1;       // 0..1 -> 32 tokens each (4 x 8-col blocks)
    const int nb = ncols >> 5;

    __shared__ __half w_sh[64][40];
    __shared__ __half x_sh[64][40];

    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;

    const int group_in_tile = tid >> 2;   // 0..63 (one row of 32 cols per 4 threads)
    const int sub_lane = tid & 3;         // 0..3 (8 cols each)

    for (int bi = 0; bi < nb; ++bi) {
        // 1) Dequantize 64 rows x 32 cols of Q4KS into w_sh
        {
            const int row = r0 + group_in_tile;
            if (row < nrows) {
                const size_t idx = (size_t) row * nb + bi;
                const uint4 w = q[idx];
                const uint8_t* bytes = (const uint8_t*) &w;
                const uint16_t abv = ab[idx];
                const uint32_t dmv = dm[idx >> 3];
                const __half2 dmp = *reinterpret_cast<const __half2*>(&dmv);
                const float A = __half2float(__low2half(dmp)) * (float) (abv & 0xFF);
                const float B = __half2float(__high2half(dmp)) * (float) (abv >> 8);
                const int c0 = sub_lane * 8;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int col = c0 + k;
                    const uint8_t byte = bytes[col & 15];
                    const int nib = (col >= 16) ? (byte >> 4) : (byte & 0xF);
                    w_sh[group_in_tile][col] = __float2half(A * (float) nib - B);
                }
            } else {
                const int c0 = sub_lane * 8;
#pragma unroll
                for (int k = 0; k < 8; ++k) w_sh[group_in_tile][c0 + k] = __float2half(0.0f);
            }
        }
        // 2) Load 64 tokens x 32 cols of Xh into x_sh (uint4 = 8 halfs per thread)
        {
            const int tok = t0 + group_in_tile;
            const int c0 = sub_lane * 8;
            if (tok < M) {
                *reinterpret_cast<uint4*>(&x_sh[group_in_tile][c0]) =
                    *reinterpret_cast<const uint4*>(&xh[(size_t) tok * ncols + bi * 32 + c0]);
            } else {
                *reinterpret_cast<uint4*>(&x_sh[group_in_tile][c0]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // 3) 4 steps of k=8 HMMA.1688
        const int g4 = lane >> 2;   // 0..7 (row in 8-row group)
        const int l4 = lane & 3;    // 0..3 (k-pair)
        const int wr0 = w_r * 16;
#pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&w_sh[wr0 + g4][ks + l4 * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&w_sh[wr0 + g4 + 8][ks + l4 * 2]);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int tok_base = w_t * 32 + nt * 8;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&x_sh[tok_base + g4][ks + l4 * 2]);
                hmma_1688(acc[nt], a0, a1, b0);
            }
        }
        __syncthreads();
    }

    // 4) Store output[t][r] (column t = tok_base + (lane&3)*2 + {0,1}, row r = wr0 + (lane>>2) + {0,8})
    const int r_lo = r0 + w_r * 16 + (lane >> 2);
    const int r_hi = r_lo + 8;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int tc0 = t0 + w_t * 32 + nt * 8 + (lane & 3) * 2;
        if (tc0 < M) {
            if (r_lo < nrows) out[(size_t) tc0 * nrows + r_lo] = acc[nt][0];
            if (r_hi < nrows) out[(size_t) tc0 * nrows + r_hi] = acc[nt][2];
        }
        if (tc0 + 1 < M) {
            if (r_lo < nrows) out[(size_t) (tc0 + 1) * nrows + r_lo] = acc[nt][1];
            if (r_hi < nrows) out[(size_t) (tc0 + 1) * nrows + r_hi] = acc[nt][3];
        }
    }
}

void q4ks_gemm_mma(const Q4KS& w, int nrows, int ncols, const __half* xh, int M, float* out, cudaStream_t s) {
    dim3 grid((nrows + 63) / 64, (M + 63) / 64);
    k_q4ks_gemm_mma<<<grid, 256, 0, s>>>(w.q, w.ab, w.dm, nrows, ncols, xh, M, out);
    ck(cudaGetLastError(), "q4ks_gemm_mma");
}

__global__ void k_swiglu_f16_to_f16(const __half* __restrict__ g, const __half* __restrict__ u,
                                    __half* __restrict__ out, int n, int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const __half* gr = g + (size_t) row * n, *ur = u + (size_t) row * n;
    __half* orow = out + (size_t) row * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float x = __half2float(gr[i]);
        orow[i] = __float2half((x / (1.0f + expf(-x))) * __half2float(ur[i]));
    }
}
void swiglu_f16_to_f16(const __half* g, const __half* u, __half* out, int rows, int n, cudaStream_t s) {
    k_swiglu_f16_to_f16<<<rows, 256, 0, s>>>(g, u, out, n, rows);
    ck(cudaGetLastError(), "swiglu_f16_to_f16");
}

__global__ void k_swiglu_interleaved_f16(const __half* __restrict__ gu, __half* __restrict__ out, int n, int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const __half* gr = gu + (size_t) row * (2 * n);
    const __half* ur = gr + n;
    __half* orow = out + (size_t) row * n;
    if ((n & 1) == 0) {
        const __half2* g2 = reinterpret_cast<const __half2*>(gr);
        const __half2* u2 = reinterpret_cast<const __half2*>(ur);
        __half2* o2 = reinterpret_cast<__half2*>(orow);
        const int n2 = n >> 1;
        for (int i = threadIdx.x; i < n2; i += blockDim.x) {
            const float2 gv = __half22float2(g2[i]);
            const float2 uv = __half22float2(u2[i]);
            const float r0 = (gv.x / (1.0f + expf(-gv.x))) * uv.x;
            const float r1 = (gv.y / (1.0f + expf(-gv.y))) * uv.y;
            o2[i] = __floats2half2_rn(r0, r1);
        }
        return;
    }
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float x = __half2float(gr[i]);
        orow[i] = __float2half((x / (1.0f + expf(-x))) * __half2float(ur[i]));
    }
}
void swiglu_interleaved_f16(const __half* gu, __half* out, int rows, int n, cudaStream_t s) {
    k_swiglu_interleaved_f16<<<rows, 512, 0, s>>>(gu, out, n, rows);
    ck(cudaGetLastError(), "swiglu_interleaved_f16");
}

__global__ void k_split_qgkv_f16_to_f32(const __half* __restrict__ src, int rows, int qd, int kd,
                                        float* __restrict__ q, float* __restrict__ gate, float* __restrict__ k,
                                        float* __restrict__ v) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int stride = 2 * qd + 2 * kd;
    const __half* sr = src + (size_t) row * stride;
    float* qr = q + (size_t) row * qd;
    float* gr = gate + (size_t) row * qd;
    float* kr = k + (size_t) row * kd;
    float* vr = v + (size_t) row * kd;
    for (int i = threadIdx.x; i < qd; i += blockDim.x) {
        qr[i] = __half2float(sr[i]);
        gr[i] = __half2float(sr[qd + i]);
    }
    for (int i = threadIdx.x; i < kd; i += blockDim.x) {
        kr[i] = __half2float(sr[2 * qd + i]);
        vr[i] = __half2float(sr[2 * qd + kd + i]);
    }
}
void split_qgkv_f16_to_f32(const __half* src, int rows, int qd, int kd, float* q, float* gate, float* k, float* v,
                           cudaStream_t s) {
    k_split_qgkv_f16_to_f32<<<rows, 256, 0, s>>>(src, rows, qd, kd, q, gate, k, v);
    ck(cudaGetLastError(), "split_qgkv_f16_to_f32");
}

__global__ void k_allreduce2_peer_f16(__half* __restrict__ b0, __half* __restrict__ b1, size_t n) {
    if ((n & 7) == 0) {
        const size_t n8 = n >> 3;
        uint4* p0 = reinterpret_cast<uint4*>(b0);
        uint4* p1 = reinterpret_cast<uint4*>(b1);
        for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += gridDim.x * blockDim.x) {
            uint4 a = p0[i], b = p1[i];
            __half2* ah = reinterpret_cast<__half2*>(&a);
            const __half2* bh = reinterpret_cast<const __half2*>(&b);
#pragma unroll
            for (int k = 0; k < 4; ++k) ah[k] = __hadd2(ah[k], bh[k]);
            p0[i] = a;
            p1[i] = a;
        }
        return;
    }
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const __half s = __float2half(__half2float(b0[i]) + __half2float(b1[i]));
        b0[i] = s;
        b1[i] = s;
    }
}
void allreduce2_peer_f16(__half* b0, __half* b1, size_t n, cudaStream_t s) {
    const size_t work = (n & 7) == 0 ? (n >> 3) : n;
    int blocks = (int) ((work + 255) / 256);
    if (blocks > 1024) blocks = 1024;
    k_allreduce2_peer_f16<<<blocks, 256, 0, s>>>(b0, b1, n);
    ck(cudaGetLastError(), "allreduce2_peer_f16");
}

__global__ void k_norm_add_f16(float* __restrict__ x, const __half* __restrict__ o, int n,
                               const float* __restrict__ w, float eps, int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const __half* orow = o + (size_t) row * n;
    float* xrow = x + (size_t) row * n;
    __shared__ float sh[32];
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = __half2float(orow[i]); ss += v * v; }
    const float inv = rsqrtf(block_sum(ss, sh) / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) xrow[i] += __half2float(orow[i]) * inv * (w ? w[i] : 1.0f);
}
void norm_add_rows_f16(float* x, const __half* o, int rows, int n, const float* w, float eps, cudaStream_t s) {
    k_norm_add_f16<<<rows, 512, 0, s>>>(x, o, n, w, eps, rows);
    ck(cudaGetLastError(), "norm_add_rows_f16");
}

__global__ void k_norm_add_rmsnorm_f16(float* __restrict__ x, const __half* __restrict__ o,
                                       __half* __restrict__ xh, int n, const float* __restrict__ w_post,
                                       float post_eps, const float* __restrict__ w_next, float rms_eps, int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    float* xr = x + (size_t) row * n;
    const __half* orow = o + (size_t) row * n;
    __half* xhrow = xh + (size_t) row * n;
    __shared__ float sh[32];
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = __half2float(orow[i]); ss += v * v; }
    const float inv_post = rsqrtf(block_sum(ss, sh) / (float) n + post_eps);
    float sx = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float xv = xr[i] + __half2float(orow[i]) * inv_post * (w_post ? w_post[i] : 1.0f);
        xr[i] = xv;
        sx += xv * xv;
    }
    const float inv_rms = rsqrtf(block_sum(sx, sh) / (float) n + rms_eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        xhrow[i] = __float2half(xr[i] * inv_rms * (w_next ? w_next[i] : 1.0f));
}
void norm_add_rmsnorm_f16(float* x, const __half* o, __half* xh, int rows, int n, const float* w_post, float post_eps,
                          const float* w_next, float rms_eps, cudaStream_t s) {
    k_norm_add_rmsnorm_f16<<<rows, 512, 0, s>>>(x, o, xh, n, w_post, post_eps, w_next, rms_eps, rows);
    ck(cudaGetLastError(), "norm_add_rmsnorm_f16");
}

// Fused bidirectional P2P F16 reduce + post-norm (+ optional next-layer rmsnorm).
// For n % 8 == 0 && n <= 8192 (n = 6656 here), each of the 512 threads holds at most 2 uint4 (16 halves) in
// registers so the peer partial over NVLink/PCIe is read only ONCE, with vectorized float4/uint4 local traffic.
__global__ void k_norm_add_reduce_rows_f16(float* __restrict__ x, const __half* __restrict__ o0,
                                           const __half* __restrict__ o1, int n, const float* __restrict__ w,
                                           float eps, int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    float* xr = x + (size_t) row * n;
    const __half* r0 = o0 + (size_t) row * n;
    const __half* r1 = o1 + (size_t) row * n;
    __shared__ float sh[32];
    if ((n & 7) == 0 && n <= 8192) {
        const int n8 = n >> 3;
        const uint4* u0 = reinterpret_cast<const uint4*>(r0);
        const uint4* u1 = reinterpret_cast<const uint4*>(r1);
        float ss = 0.f;
        uint4 sbuf[2];
        int k = 0;
        for (int iv = threadIdx.x; iv < n8; iv += blockDim.x, ++k) {
            uint4 a = u0[iv];
            const uint4 b = __ldg(u1 + iv);
            __half2* ha = reinterpret_cast<__half2*>(&a);
            const __half2* hb = reinterpret_cast<const __half2*>(&b);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                ha[j] = __hadd2(ha[j], hb[j]);
                const float2 f = __half22float2(ha[j]);
                ss += f.x * f.x + f.y * f.y;
            }
            sbuf[k] = a;
        }
        const float inv = rsqrtf(block_sum(ss, sh) / (float) n + eps);
        k = 0;
        for (int iv = threadIdx.x; iv < n8; iv += blockDim.x, ++k) {
            const int base = iv << 3;
            float4 x0 = *reinterpret_cast<const float4*>(xr + base);
            float4 x1 = *reinterpret_cast<const float4*>(xr + base + 4);
            const float4 w0 = w ? *reinterpret_cast<const float4*>(w + base) : make_float4(1.f, 1.f, 1.f, 1.f);
            const float4 w1 = w ? *reinterpret_cast<const float4*>(w + base + 4) : make_float4(1.f, 1.f, 1.f, 1.f);
            const __half2* sh2 = reinterpret_cast<const __half2*>(&sbuf[k]);
            const float2 f0 = __half22float2(sh2[0]), f1 = __half22float2(sh2[1]);
            const float2 f2 = __half22float2(sh2[2]), f3 = __half22float2(sh2[3]);
            x0.x += f0.x * inv * w0.x; x0.y += f0.y * inv * w0.y;
            x0.z += f1.x * inv * w0.z; x0.w += f1.y * inv * w0.w;
            x1.x += f2.x * inv * w1.x; x1.y += f2.y * inv * w1.y;
            x1.z += f3.x * inv * w1.z; x1.w += f3.y * inv * w1.w;
            *reinterpret_cast<float4*>(xr + base) = x0;
            *reinterpret_cast<float4*>(xr + base + 4) = x1;
        }
        return;
    }
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = __half2float(__hadd(r0[i], r1[i]));
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, sh) / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = __half2float(__hadd(r0[i], r1[i]));
        xr[i] += v * inv * (w ? w[i] : 1.0f);
    }
}

__global__ void k_norm_add_reduce_rmsnorm_f16(float* __restrict__ x, const __half* __restrict__ o0,
                                              const __half* __restrict__ o1, __half* __restrict__ xh,
                                              int n, const float* __restrict__ w_post, float post_eps,
                                              const float* __restrict__ w_next, float rms_eps, int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    float* xr = x + (size_t) row * n;
    const __half* r0 = o0 + (size_t) row * n;
    const __half* r1 = o1 + (size_t) row * n;
    __half* xhrow = xh + (size_t) row * n;
    __shared__ float sh[32];
    if ((n & 7) == 0 && n <= 8192) {
        const int n8 = n >> 3;
        const uint4* u0 = reinterpret_cast<const uint4*>(r0);
        const uint4* u1 = reinterpret_cast<const uint4*>(r1);
        float ss = 0.f;
        uint4 sbuf[2];
        int k = 0;
        for (int iv = threadIdx.x; iv < n8; iv += blockDim.x, ++k) {
            uint4 a = u0[iv];
            const uint4 b = __ldg(u1 + iv);
            __half2* ha = reinterpret_cast<__half2*>(&a);
            const __half2* hb = reinterpret_cast<const __half2*>(&b);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                ha[j] = __hadd2(ha[j], hb[j]);
                const float2 f = __half22float2(ha[j]);
                ss += f.x * f.x + f.y * f.y;
            }
            sbuf[k] = a;
        }
        const float inv_post = rsqrtf(block_sum(ss, sh) / (float) n + post_eps);
        float sx = 0.f;
        k = 0;
        for (int iv = threadIdx.x; iv < n8; iv += blockDim.x, ++k) {
            const int base = iv << 3;
            float4 x0 = *reinterpret_cast<const float4*>(xr + base);
            float4 x1 = *reinterpret_cast<const float4*>(xr + base + 4);
            const float4 w0 = w_post ? *reinterpret_cast<const float4*>(w_post + base) : make_float4(1.f, 1.f, 1.f, 1.f);
            const float4 w1 = w_post ? *reinterpret_cast<const float4*>(w_post + base + 4) : make_float4(1.f, 1.f, 1.f, 1.f);
            const __half2* sh2 = reinterpret_cast<const __half2*>(&sbuf[k]);
            const float2 f0 = __half22float2(sh2[0]), f1 = __half22float2(sh2[1]);
            const float2 f2 = __half22float2(sh2[2]), f3 = __half22float2(sh2[3]);
            x0.x += f0.x * inv_post * w0.x; x0.y += f0.y * inv_post * w0.y;
            x0.z += f1.x * inv_post * w0.z; x0.w += f1.y * inv_post * w0.w;
            x1.x += f2.x * inv_post * w1.x; x1.y += f2.y * inv_post * w1.y;
            x1.z += f3.x * inv_post * w1.z; x1.w += f3.y * inv_post * w1.w;
            *reinterpret_cast<float4*>(xr + base) = x0;
            *reinterpret_cast<float4*>(xr + base + 4) = x1;
            sx += x0.x * x0.x + x0.y * x0.y + x0.z * x0.z + x0.w * x0.w +
                  x1.x * x1.x + x1.y * x1.y + x1.z * x1.z + x1.w * x1.w;
        }
        const float inv_rms = rsqrtf(block_sum(sx, sh) / (float) n + rms_eps);
        for (int iv = threadIdx.x; iv < n8; iv += blockDim.x) {
            const int base = iv << 3;
            const float4 x0 = *reinterpret_cast<const float4*>(xr + base);
            const float4 x1 = *reinterpret_cast<const float4*>(xr + base + 4);
            const float4 wn0 = w_next ? *reinterpret_cast<const float4*>(w_next + base) : make_float4(1.f, 1.f, 1.f, 1.f);
            const float4 wn1 = w_next ? *reinterpret_cast<const float4*>(w_next + base + 4) : make_float4(1.f, 1.f, 1.f, 1.f);
            uint4 out_u;
            __half2* oh = reinterpret_cast<__half2*>(&out_u);
            oh[0] = __floats2half2_rn(x0.x * inv_rms * wn0.x, x0.y * inv_rms * wn0.y);
            oh[1] = __floats2half2_rn(x0.z * inv_rms * wn0.z, x0.w * inv_rms * wn0.w);
            oh[2] = __floats2half2_rn(x1.x * inv_rms * wn1.x, x1.y * inv_rms * wn1.y);
            oh[3] = __floats2half2_rn(x1.z * inv_rms * wn1.z, x1.w * inv_rms * wn1.w);
            *reinterpret_cast<uint4*>(xhrow + base) = out_u;
        }
        return;
    }
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = __half2float(__hadd(r0[i], r1[i]));
        ss += v * v;
    }
    const float inv_post = rsqrtf(block_sum(ss, sh) / (float) n + post_eps);
    float sx = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = __half2float(__hadd(r0[i], r1[i]));
        const float xv = xr[i] + v * inv_post * (w_post ? w_post[i] : 1.0f);
        xr[i] = xv;
        sx += xv * xv;
    }
    const float inv_rms = rsqrtf(block_sum(sx, sh) / (float) n + rms_eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        xhrow[i] = __float2half(xr[i] * inv_rms * (w_next ? w_next[i] : 1.0f));
}

void norm_add_reduce_rows_f16(float* x, const __half* o0, const __half* o1, int rows, int n, const float* w,
                              float eps, cudaStream_t s) {
    k_norm_add_reduce_rows_f16<<<rows, 512, 0, s>>>(x, o0, o1, n, w, eps, rows);
    ck(cudaGetLastError(), "norm_add_reduce_rows_f16");
}
void norm_add_reduce_rmsnorm_f16(float* x, const __half* o0, const __half* o1, __half* xh, int rows, int n,
                                 const float* w_post, float post_eps, const float* w_next, float rms_eps,
                                 cudaStream_t s) {
    k_norm_add_reduce_rmsnorm_f16<<<rows, 512, 0, s>>>(x, o0, o1, xh, n, w_post, post_eps, w_next, rms_eps, rows);
    ck(cudaGetLastError(), "norm_add_reduce_rmsnorm_f16");
}

// Assemble row-major [rows, half] FP16 halves from rank 0 (h0) and rank 1 (h1) and accumulate in FP32 into dst[rows, 2*half].
__global__ void k_add_tap_halves_f16_to_f32(float* __restrict__ dst, const __half* __restrict__ h0,
                                            const __half* __restrict__ h1, int rows, int half) {
    const size_t total = (size_t) rows * (size_t) (half * 2);
    const int n4 = half >> 2;
    const int row_v = n4 * 2;
    const size_t total_v = (size_t) rows * (size_t) row_v;
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_v) return;
    (void) total;
    const int r = (int) (idx / (size_t) row_v);
    const int col_v = (int) (idx - (size_t) r * (size_t) row_v);
    const __half* src = (col_v < n4) ? (h0 + (size_t) r * half + col_v * 4)
                                     : (h1 + (size_t) r * half + (col_v - n4) * 4);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(src));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(src + 2));
    float4* d4 = reinterpret_cast<float4*>(dst + (size_t) r * (half * 2) + col_v * 4);
    float4 cur = *d4;
    cur.x += f0.x; cur.y += f0.y; cur.z += f1.x; cur.w += f1.y;
    *d4 = cur;
}
void add_tap_halves_f16_to_f32(float* dst, const __half* h0, const __half* h1, int rows, int half, cudaStream_t s) {
    if ((half & 3) != 0) throw std::runtime_error("add_tap_halves_f16_to_f32: half % 4 != 0");
    const size_t total_v = (size_t) rows * (size_t) (half / 2);
    const int blocks = (int) ((total_v + 255) / 256);
    k_add_tap_halves_f16_to_f32<<<blocks, 256, 0, s>>>(dst, h0, h1, rows, half);
    ck(cudaGetLastError(), "add_tap_halves_f16_to_f32");
}

__global__ void k_attn_gate_to_f16(const float* __restrict__ o, const float* __restrict__ gate,
                                     __half* __restrict__ out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        out[i] = __float2half(o[i] * (1.0f / (1.0f + expf(-gate[i]))));
    }
}
void attn_gate_to_f16(const float* o, const float* gate, __half* out, int rows, int nhead, int hd, cudaStream_t s) {
    const int n = rows * nhead * hd;
    int blocks = (n + 255) / 256;
    if (blocks > 4096) blocks = 4096;
    k_attn_gate_to_f16<<<blocks, 256, 0, s>>>(o, gate, out, n);
    ck(cudaGetLastError(), "attn_gate_to_f16");
}

// ------------------------------------------------------------------ compact split Q6_K layout (Q6S, lossless 210B/256)
__global__ void k_q6k_to_q6s(const uint8_t* __restrict__ src, size_t row_stride, int nrows, int ncols,
                             uint4* __restrict__ ql, uint2* __restrict__ qh, uint16_t* __restrict__ sc,
                             uint16_t* __restrict__ d) {
    const int kb_per_row = ncols / 256;
    const int row = blockIdx.x / kb_per_row, kb = blockIdx.x % kb_per_row;
    const int sub = threadIdx.x;  // 0..7
    const block_q6_K* blk = (const block_q6_K*) (src + (size_t) row * row_stride) + kb;
    const int out_idx = row * (ncols / 32) + kb * 8 + sub;

    const int h = sub >> 2, g = sub & 3;
    const uint8_t* qlp = blk->ql + h * 64 + (g & 1) * 32;
    const uint8_t* qhp = blk->qh + h * 32;
    const int ql_sh = (g >> 1) * 4;
    const int qh_sh = g * 2;

    uint8_t q6[32];
    for (int i = 0; i < 32; ++i) {
        const uint8_t lo4 = (qlp[i] >> ql_sh) & 0xF;
        const uint8_t hi2 = (qhp[i] >> qh_sh) & 0x3;
        q6[i] = lo4 | (hi2 << 4);
    }

    uint4 qlv;
    uint8_t* qlb = (uint8_t*) &qlv;
    for (int b = 0; b < 4; ++b) {
        qlb[b + 0] = (q6[b + 0] & 0xF) | ((q6[b + 4] & 0xF) << 4);
        qlb[b + 4] = (q6[b + 8] & 0xF) | ((q6[b + 12] & 0xF) << 4);
        qlb[b + 8] = (q6[b + 16] & 0xF) | ((q6[b + 20] & 0xF) << 4);
        qlb[b + 12] = (q6[b + 24] & 0xF) | ((q6[b + 28] & 0xF) << 4);
    }
    ql[out_idx] = qlv;

    uint2 qhv;
    uint8_t* qhb = (uint8_t*) &qhv;
    for (int b = 0; b < 4; ++b) {
        qhb[b + 0] = ((q6[b + 0] >> 4) & 3) | (((q6[b + 4] >> 4) & 3) << 2)
                   | (((q6[b + 8] >> 4) & 3) << 4) | (((q6[b + 12] >> 4) & 3) << 6);
        qhb[b + 4] = ((q6[b + 16] >> 4) & 3) | (((q6[b + 20] >> 4) & 3) << 2)
                   | (((q6[b + 24] >> 4) & 3) << 4) | (((q6[b + 28] >> 4) & 3) << 6);
    }
    qh[out_idx] = qhv;

    const int8_t s0 = blk->scales[sub * 2 + 0];
    const int8_t s1 = blk->scales[sub * 2 + 1];
    sc[out_idx] = (uint16_t) ((uint8_t) s0 | ((uint16_t) (uint8_t) s1 << 8));
    if (sub == 0) d[row * kb_per_row + kb] = *reinterpret_cast<const uint16_t*>(&blk->d);
}
void q6k_to_q6s(const void* src, size_t row_stride, int nrows, int ncols, Q6S& out, cudaStream_t s) {
    if (ncols % 256) throw std::runtime_error("q6k_to_q6s: cols must be multiple of 256");
    const int nb = ncols / 32;
    const int nkb = ncols / 256;
    ck(cudaMalloc(&out.ql, (size_t) nrows * nb * sizeof(uint4)), "q6s ql");
    ck(cudaMalloc(&out.qh, (size_t) nrows * nb * sizeof(uint2)), "q6s qh");
    ck(cudaMalloc(&out.sc, (size_t) nrows * nb * sizeof(uint16_t)), "q6s sc");
    ck(cudaMalloc(&out.d, (size_t) nrows * nkb * sizeof(uint16_t)), "q6s d");
    k_q6k_to_q6s<<<nrows * nkb, 8, 0, s>>>((const uint8_t*) src, row_stride, nrows, ncols,
                                           out.ql, out.qh, out.sc, out.d);
    ck(cudaGetLastError(), "q6k_to_q6s");
}

__device__ __forceinline__ int q6_signed4(uint32_t u6) {
    return (int) __vsub4(u6, 0x20202020u);
}

template <int T, int R>
__global__ void __launch_bounds__(256) k_q6s(const uint4* __restrict__ ql, const uint2* __restrict__ qh,
                                             const uint16_t* __restrict__ sc, const uint16_t* __restrict__ d,
                                             int rows, int cols, const block_q8_1* __restrict__ y,
                                             float* __restrict__ out, int out_stride) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * R, nb = cols >> 5;
    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;
    uint4 nwql[R]; uint2 nwqh[R]; uint16_t nwsc[R]; uint16_t nwd[R];
    if (lane < nb) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r >= rows) break;
            const size_t idx = (size_t) (row0 + r) * nb + lane;
            nwql[r] = __ldcs(ql + idx);
            nwqh[r] = __ldcs(qh + idx);
            nwsc[r] = __ldg(sc + idx);
            nwd[r] = __ldg(d + (idx >> 3));
        }
    }
    for (int bi = lane; bi < nb; bi += 32) {
        uint4 cwql[R]; uint2 cwqh[R]; uint16_t csc[R]; uint16_t cd[R];
#pragma unroll
        for (int r = 0; r < R; ++r) { cwql[r] = nwql[r]; cwqh[r] = nwqh[r]; csc[r] = nwsc[r]; cd[r] = nwd[r]; }
        const int nbi = bi + 32;
        if (nbi < nb) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (row0 + r >= rows) break;
                const size_t idx = (size_t) (row0 + r) * nb + nbi;
                nwql[r] = __ldcs(ql + idx);
                nwqh[r] = __ldcs(qh + idx);
                nwsc[r] = __ldg(sc + idx);
                nwd[r] = __ldg(d + (idx >> 3));
            }
        }
        int a0[T][4], a1[T][4];
        float da[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const block_q8_1* yb = y + (size_t) t * nb + bi;
            const int* yq = reinterpret_cast<const int*>(yb->qs);
            a0[t][0] = __ldg(yq + 0); a0[t][1] = __ldg(yq + 1); a0[t][2] = __ldg(yq + 2); a0[t][3] = __ldg(yq + 3);
            a1[t][0] = __ldg(yq + 4); a1[t][1] = __ldg(yq + 5); a1[t][2] = __ldg(yq + 6); a1[t][3] = __ldg(yq + 7);
            da[t] = __half2float(__low2half(__ldg(&yb->ds)));
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r >= rows) break;
            const uint4 wql = cwql[r];
            const uint2 wqh = cwqh[r];
            const uint16_t scv = csc[r];
            const float dv = __half2float(__ushort_as_half(cd[r]));
            const float sc0 = dv * (float) (int8_t) (scv & 0xFF);
            const float sc1 = dv * (float) (int8_t) (scv >> 8);

            const int w0 = q6_signed4((wql.x & 0x0F0F0F0Fu) | ((wqh.x & 0x03030303u) << 4));
            const int w1 = q6_signed4(((wql.x >> 4) & 0x0F0F0F0Fu) | ((wqh.x & 0x0C0C0C0Cu) << 2));
            const int w2 = q6_signed4((wql.y & 0x0F0F0F0Fu) | (wqh.x & 0x30303030u));
            const int w3 = q6_signed4(((wql.y >> 4) & 0x0F0F0F0Fu) | ((wqh.x & 0xC0C0C0C0u) >> 2));
            const int w4 = q6_signed4((wql.z & 0x0F0F0F0Fu) | ((wqh.y & 0x03030303u) << 4));
            const int w5 = q6_signed4(((wql.z >> 4) & 0x0F0F0F0Fu) | ((wqh.y & 0x0C0C0C0Cu) << 2));
            const int w6 = q6_signed4((wql.w & 0x0F0F0F0Fu) | (wqh.y & 0x30303030u));
            const int w7 = q6_signed4(((wql.w >> 4) & 0x0F0F0F0Fu) | ((wqh.y & 0xC0C0C0C0u) >> 2));
#pragma unroll
            for (int t = 0; t < T; ++t) {
                int s0 = __dp4a(w0, a0[t][0], 0);
                s0 = __dp4a(w1, a0[t][1], s0);
                s0 = __dp4a(w2, a0[t][2], s0);
                s0 = __dp4a(w3, a0[t][3], s0);
                int s1 = __dp4a(w4, a1[t][0], 0);
                s1 = __dp4a(w5, a1[t][1], s1);
                s1 = __dp4a(w6, a1[t][2], s1);
                s1 = __dp4a(w7, a1[t][3], s1);
                acc[r][t] += da[t] * (sc0 * (float) s0 + sc1 * (float) s1);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && row0 + r < rows) out[(size_t) t * out_stride + row0 + r] = v;
        }
}

template <int T, int R, int TC>
__global__ void __launch_bounds__(256) k_q6s_tc(const uint4* __restrict__ ql, const uint2* __restrict__ qh,
                                                const uint16_t* __restrict__ sc, const uint16_t* __restrict__ d,
                                                int rows, int cols, const block_q8_1* __restrict__ y,
                                                float* __restrict__ out, int out_stride) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * R, nb = cols >> 5;
    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;
    for (int bi = lane; bi < nb; bi += 32) {
        uint4 wql[R]; uint2 wqh[R]; float sc0[R], sc1[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t idx = (size_t) min(row0 + r, rows - 1) * nb + bi;
            wql[r] = __ldcs(ql + idx);
            wqh[r] = __ldcs(qh + idx);
            const uint16_t scv = __ldg(sc + idx);
            const float dv = __half2float(__ushort_as_half(__ldg(d + (idx >> 3))));
            sc0[r] = dv * (float) (int8_t) (scv & 0xFF);
            sc1[r] = dv * (float) (int8_t) (scv >> 8);
        }
#pragma unroll
        for (int t0 = 0; t0 < T; t0 += TC) {
            int a0[TC][4], a1[TC][4];
            float da[TC];
#pragma unroll
            for (int tt = 0; tt < TC; ++tt) {
                const int t = min(t0 + tt, T - 1);
                const block_q8_1* yb = y + (size_t) t * nb + bi;
                const int* yq = reinterpret_cast<const int*>(yb->qs);
                a0[tt][0] = __ldg(yq + 0); a0[tt][1] = __ldg(yq + 1); a0[tt][2] = __ldg(yq + 2); a0[tt][3] = __ldg(yq + 3);
                a1[tt][0] = __ldg(yq + 4); a1[tt][1] = __ldg(yq + 5); a1[tt][2] = __ldg(yq + 6); a1[tt][3] = __ldg(yq + 7);
                da[tt] = __half2float(__low2half(__ldg(&yb->ds)));
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (row0 + r >= rows) continue;
                const int w0 = q6_signed4((wql[r].x & 0x0F0F0F0Fu) | ((wqh[r].x & 0x03030303u) << 4));
                const int w1 = q6_signed4(((wql[r].x >> 4) & 0x0F0F0F0Fu) | ((wqh[r].x & 0x0C0C0C0Cu) << 2));
                const int w2 = q6_signed4((wql[r].y & 0x0F0F0F0Fu) | (wqh[r].x & 0x30303030u));
                const int w3 = q6_signed4(((wql[r].y >> 4) & 0x0F0F0F0Fu) | ((wqh[r].x & 0xC0C0C0C0u) >> 2));
                const int w4 = q6_signed4((wql[r].z & 0x0F0F0F0Fu) | ((wqh[r].y & 0x03030303u) << 4));
                const int w5 = q6_signed4(((wql[r].z >> 4) & 0x0F0F0F0Fu) | ((wqh[r].y & 0x0C0C0C0Cu) << 2));
                const int w6 = q6_signed4((wql[r].w & 0x0F0F0F0Fu) | (wqh[r].y & 0x30303030u));
                const int w7 = q6_signed4(((wql[r].w >> 4) & 0x0F0F0F0Fu) | ((wqh[r].y & 0xC0C0C0C0u) >> 2));
#pragma unroll
                for (int tt = 0; tt < TC; ++tt) {
                    if (t0 + tt >= T) break;
                    int s0 = __dp4a(w0, a0[tt][0], 0);
                    s0 = __dp4a(w1, a0[tt][1], s0);
                    s0 = __dp4a(w2, a0[tt][2], s0);
                    s0 = __dp4a(w3, a0[tt][3], s0);
                    int s1 = __dp4a(w4, a1[tt][0], 0);
                    s1 = __dp4a(w5, a1[tt][1], s1);
                    s1 = __dp4a(w6, a1[tt][2], s1);
                    s1 = __dp4a(w7, a1[tt][3], s1);
                    acc[r][t0 + tt] += da[tt] * (sc0[r] * (float) s0 + sc1[r] * (float) s1);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && row0 + r < rows) out[(size_t) t * out_stride + row0 + r] = v;
        }
}

void q6s_gemv(const Q6S& w, int rows, int cols, const void* y, float* out, int out_stride, int T, cudaStream_t s) {
    if (cols % 32) throw std::runtime_error("q6s_gemv: cols must be multiple of 32");
    if (T < 1 || T > 16) throw std::runtime_error("q6s_gemv: T out of range");
    const block_q8_1* yq = (const block_q8_1*) y;
    const int rpw = T <= 2 ? (rows >= 4096 ? 2 : 1)
                           : (T <= 4 ? (rows >= 4096 ? 4 : (rows >= 512 ? 2 : 1))
                                     : (rows >= 8192 ? 4 : (rows >= 4096 ? 2 : 1)));
    const dim3 grid((rows + 8 * rpw - 1) / (8 * rpw));
    if (T <= 4) {
        auto launch = [&](auto tt) {
            constexpr int TT = decltype(tt)::value;
            if (rpw == 4) k_q6s<TT, 4><<<grid, 256, 0, s>>>(w.ql, w.qh, w.sc, w.d, rows, cols, yq, out, out_stride);
            else if (rpw == 2) k_q6s<TT, 2><<<grid, 256, 0, s>>>(w.ql, w.qh, w.sc, w.d, rows, cols, yq, out, out_stride);
            else k_q6s<TT, 1><<<grid, 256, 0, s>>>(w.ql, w.qh, w.sc, w.d, rows, cols, yq, out, out_stride);
        };
        switch (T) {
            case 1: launch(std::integral_constant<int, 1>{}); break;
            case 2: launch(std::integral_constant<int, 2>{}); break;
            case 3: launch(std::integral_constant<int, 3>{}); break;
            case 4: launch(std::integral_constant<int, 4>{}); break;
            default: break;
        }
    } else {
        auto launch = [&](auto tt) {
            constexpr int TT = decltype(tt)::value;
            if (rpw == 4) k_q6s_tc<TT, 4, 4><<<grid, 256, 0, s>>>(w.ql, w.qh, w.sc, w.d, rows, cols, yq, out, out_stride);
            else if (rpw == 2) k_q6s_tc<TT, 2, 4><<<grid, 256, 0, s>>>(w.ql, w.qh, w.sc, w.d, rows, cols, yq, out, out_stride);
            else k_q6s_tc<TT, 1, 4><<<grid, 256, 0, s>>>(w.ql, w.qh, w.sc, w.d, rows, cols, yq, out, out_stride);
        };
        switch (T) {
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
            default: break;
        }
    }
    ck(cudaGetLastError(), "q6s_gemv");
}

__global__ void k_dequant_q6s_f16(const uint4* __restrict__ ql, const uint2* __restrict__ qh,
                                  const uint16_t* __restrict__ sc, const uint16_t* __restrict__ d,
                                  int total_groups, __half* __restrict__ dst) {
    const int g = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (g >= total_groups) return;
    const int lane = threadIdx.x & 31;
    const uint4 wql = ql[g];
    const uint2 wqh = qh[g];
    const uint16_t scv = sc[g];
    const float dv = __half2float(__ushort_as_half(d[g >> 3]));
    const float scv_f = dv * (float) (int8_t) (lane < 16 ? (scv & 0xFF) : (scv >> 8));
    // Map lane (0..31) to ql/qh bit position matching k_q6k_to_q6s packing
    const int chunk = lane >> 3;        // 0..3 -> wql.{x,y,z,w}
    const int in_c = lane & 7;          // 0..7: 0..3 low nib, 4..7 high nib
    const int b = in_c & 3;
    const uint32_t ql_w = chunk == 0 ? wql.x : (chunk == 1 ? wql.y : (chunk == 2 ? wql.z : wql.w));
    const uint8_t ql_byte = (uint8_t) ((ql_w >> (b * 8)) & 0xFF);
    const int lo4 = (in_c >= 4) ? (ql_byte >> 4) : (ql_byte & 0xF);
    const uint32_t qh_w = (lane < 16) ? wqh.x : wqh.y;
    const uint8_t qh_byte = (uint8_t) ((qh_w >> (b * 8)) & 0xFF);
    const int qh_pair = (lane >> 2) & 3;
    const int hi2 = (qh_byte >> (qh_pair * 2)) & 3;
    const int q6 = (lo4 | (hi2 << 4)) - 32;
    dst[(size_t) g * 32 + lane] = __float2half(scv_f * (float) q6);
}
void dequant_q6s_f16(const Q6S& w, int nrows, int ncols, __half* dst, cudaStream_t s) {
    const int total = nrows * (ncols / 32);
    k_dequant_q6s_f16<<<(total + 7) / 8, 256, 0, s>>>(w.ql, w.qh, w.sc, w.d, total, dst);
    ck(cudaGetLastError(), "dequant_q6s_f16");
}

}  // namespace gl
