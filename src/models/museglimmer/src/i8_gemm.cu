// INT8 prefill path helpers: quantize the split Q4KS/Q6S weights and F16 activations with an in-place
// block-256 Walsh-Hadamard transform (orthogonal: (X H)(W H)^T = X W^T) to suppress activation/weight
// outliers before per-row int8 quantization, then scale the int32 cuBLAS results back to F16.
#include "kernels.hpp"
#include "iq4s.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace gl {
namespace {

__device__ __forceinline__ float i8_half_bits(uint16_t b) {
    const __half h = *reinterpret_cast<const __half *>(&b);
    return __half2float(h);
}

__device__ __forceinline__ float2 i8_half2_bits(uint32_t b) {
    const __half2 h2 = *reinterpret_cast<const __half2 *>(&b);
    return __half22float2(h2);
}

__device__ __forceinline__ float i8_block_max(float v, float * sh) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    float out = (threadIdx.x < (int) ((blockDim.x + 31) / 32)) ? sh[threadIdx.x] : 0.0f;
    if (wid == 0) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) out = fmaxf(out, __shfl_down_sync(0xFFFFFFFFu, out, off));
        if (lane == 0) sh[0] = out;
    }
    __syncthreads();
    return sh[0];
}

__device__ __forceinline__ int i8_clamp_round(float v) {
    if (isnan(v)) return 0;
    int q = __float2int_rn(v);
    q = q > 127 ? 127 : (q < -127 ? -127 : q);
    return q;
}

__device__ __forceinline__ uint32_t i8_pack4(int a, int b, int c, int d) {
    return ((uint32_t) (uint8_t) (int8_t) a) |
           ((uint32_t) (uint8_t) (int8_t) b << 8) |
           ((uint32_t) (uint8_t) (int8_t) c << 16) |
           ((uint32_t) (uint8_t) (int8_t) d << 24);
}

// 256-point orthonormal Walsh-Hadamard transform in-place within one warp (8 elements/thread).
__device__ __forceinline__ void i8_wht256_warp(float (&v)[8]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
#pragma unroll
        for (int st = 1; st <= 16; st <<= 1) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, v[r], st);
            v[r] = (lane & st) ? (o - v[r]) : (v[r] + o);
        }
    }
#pragma unroll
    for (int r = 0; r < 8; r += 2) {
        const float a = v[r], b = v[r + 1];
        v[r] = a + b;
        v[r + 1] = a - b;
    }
#pragma unroll
    for (int r = 0; r < 8; r += 4) {
        for (int i = 0; i < 2; ++i) {
            const float a = v[r + i], b = v[r + i + 2];
            v[r + i] = a + b;
            v[r + i + 2] = a - b;
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = v[i], b = v[i + 4];
        v[i] = (a + b) * 0.0625f;
        v[i + 4] = (a - b) * 0.0625f;
    }
}

// Q4KS row -> block-256 WHT -> per-row scaled int8.
__global__ void k_q4ks_to_i8_row(const uint4 * __restrict__ q, const uint16_t * __restrict__ ab,
                                 const uint32_t * __restrict__ dm, int nrows, int ncols,
                                 int8_t * __restrict__ dst, float * __restrict__ row_scale) {
    const int row = blockIdx.x;
    if (row >= nrows) return;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nkb = ncols >> 8;
    const int ngroups = ncols >> 5;
    __shared__ float red[32];
    extern __shared__ __half sh_h[];

    float local = 0.0f;
    for (int kb = wid; kb < nkb; kb += 8) {
        const float2 dmv = i8_half2_bits(dm[(size_t) row * nkb + kb]);
        float v[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int g = kb * 8 + r;
            const uint16_t a = ab[(size_t) row * ngroups + g];
            const float A = dmv.x * (float) (a & 0xFF);
            const float B = dmv.y * (float) (a >> 8);
            const uint8_t * qb = reinterpret_cast<const uint8_t *>(q + (size_t) row * ngroups + g);
            const int qval = (lane < 16) ? (qb[lane] & 0xF) : (qb[lane - 16] >> 4);
            v[r] = A * (float) qval - B;
        }
        i8_wht256_warp(v);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            local = fmaxf(local, fabsf(v[r]));
            sh_h[kb * 256 + r * 32 + lane] = __float2half(v[r]);
        }
    }
    const float mx = i8_block_max(local, red);
    const float scale = mx > 0.0f ? mx / 127.0f : 0.0f;
    const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
    if (threadIdx.x == 0) row_scale[row] = scale;

    const __half2 * sh2 = reinterpret_cast<const __half2 *>(sh_h);
    uint32_t * drow4 = reinterpret_cast<uint32_t *>(dst + (size_t) row * ncols);
    const int n4 = ncols >> 2;
    for (int i = threadIdx.x; i < n4; i += 256) {
        const float2 f0 = __half22float2(sh2[2 * i]);
        const float2 f1 = __half22float2(sh2[2 * i + 1]);
        drow4[i] = i8_pack4(i8_clamp_round(f0.x * inv), i8_clamp_round(f0.y * inv),
                            i8_clamp_round(f1.x * inv), i8_clamp_round(f1.y * inv));
    }
}

// Q6S row -> block-256 WHT -> per-row scaled int8.
__global__ void k_q6s_to_i8_row(const uint4 * __restrict__ ql, const uint2 * __restrict__ qh,
                                const uint16_t * __restrict__ sc, const uint16_t * __restrict__ d,
                                int nrows, int ncols, int8_t * __restrict__ dst, float * __restrict__ row_scale) {
    const int row = blockIdx.x;
    if (row >= nrows) return;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nkb = ncols >> 8;
    const int ngroups = ncols >> 5;
    __shared__ float red[32];
    extern __shared__ __half sh_h[];

    const int w = lane >> 3;
    const int o = lane & 3;
    const int is_hi = (lane >> 2) & 1;
    const int sh_q = 4 * (w & 1) + 2 * is_hi;

    float local = 0.0f;
    for (int kb = wid; kb < nkb; kb += 8) {
        const float dh = i8_half_bits(d[(size_t) row * nkb + kb]);
        float v[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int g = kb * 8 + r;
            const uint16_t sc16 = sc[(size_t) row * ngroups + g];
            const float scv = (float) (int8_t) ((w >> 1) ? (sc16 >> 8) : (sc16 & 0xFF));
            const uint32_t qlw = reinterpret_cast<const uint32_t *>(ql + (size_t) row * ngroups + g)[w];
            const uint32_t qhw = reinterpret_cast<const uint32_t *>(qh + (size_t) row * ngroups + g)[w >> 1];
            const int nib = is_hi ? (int) ((qlw >> (8 * o + 4)) & 0xF) : (int) ((qlw >> (8 * o)) & 0xF);
            const int top2 = (int) ((qhw >> (8 * o + sh_q)) & 3);
            const int q6 = nib | (top2 << 4);
            v[r] = dh * scv * (float) (q6 - 32);
        }
        i8_wht256_warp(v);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            local = fmaxf(local, fabsf(v[r]));
            sh_h[kb * 256 + r * 32 + lane] = __float2half(v[r]);
        }
    }
    const float mx = i8_block_max(local, red);
    const float scale = mx > 0.0f ? mx / 127.0f : 0.0f;
    const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
    if (threadIdx.x == 0) row_scale[row] = scale;

    const __half2 * sh2 = reinterpret_cast<const __half2 *>(sh_h);
    uint32_t * drow4 = reinterpret_cast<uint32_t *>(dst + (size_t) row * ncols);
    const int n4 = ncols >> 2;
    for (int i = threadIdx.x; i < n4; i += 256) {
        const float2 f0 = __half22float2(sh2[2 * i]);
        const float2 f1 = __half22float2(sh2[2 * i + 1]);
        drow4[i] = i8_pack4(i8_clamp_round(f0.x * inv), i8_clamp_round(f0.y * inv),
                            i8_clamp_round(f1.x * inv), i8_clamp_round(f1.y * inv));
    }
}

// Q8S row -> block-256 WHT -> per-row scaled int8.
__global__ void k_q8s_to_i8_row(const int8_t * __restrict__ q, const uint16_t * __restrict__ d,
                                int nrows, int ncols, int8_t * __restrict__ dst, float * __restrict__ row_scale) {
    const int row = blockIdx.x;
    if (row >= nrows) return;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nkb = ncols >> 8;
    const int ngroups = ncols >> 5;
    __shared__ float red[32];
    extern __shared__ __half sh_h[];

    float local = 0.0f;
    for (int kb = wid; kb < nkb; kb += 8) {
        float v[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int g = kb * 8 + r;
            const float sc = i8_half_bits(d[(size_t) row * ngroups + g]);
            v[r] = sc * (float) q[(size_t) row * ncols + g * 32 + lane];
        }
        i8_wht256_warp(v);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            local = fmaxf(local, fabsf(v[r]));
            sh_h[kb * 256 + r * 32 + lane] = __float2half(v[r]);
        }
    }
    const float mx = i8_block_max(local, red);
    const float scale = mx > 0.0f ? mx / 127.0f : 0.0f;
    const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
    if (threadIdx.x == 0) row_scale[row] = scale;

    const __half2 * sh2 = reinterpret_cast<const __half2 *>(sh_h);
    uint32_t * drow4 = reinterpret_cast<uint32_t *>(dst + (size_t) row * ncols);
    const int n4 = ncols >> 2;
    for (int i = threadIdx.x; i < n4; i += 256) {
        const float2 f0 = __half22float2(sh2[2 * i]);
        const float2 f1 = __half22float2(sh2[2 * i + 1]);
        drow4[i] = i8_pack4(i8_clamp_round(f0.x * inv), i8_clamp_round(f0.y * inv),
                            i8_clamp_round(f1.x * inv), i8_clamp_round(f1.y * inv));
    }
}

// IQ4S row -> block-256 WHT -> per-row scaled int8 (single kernel, zero FP16 round-trip).
template <GgmlType TYPE>
__global__ void k_iq4s_to_i8_row(const uint4 * __restrict__ q, const int8_t * __restrict__ sc_arr,
                                 const uint16_t * __restrict__ sc2_arr, const uint16_t * __restrict__ m2_arr,
                                 const uint32_t * __restrict__ bd_arr, int nrows, int ncols,
                                 int8_t * __restrict__ dst, float * __restrict__ row_scale) {
    const int row = blockIdx.x;
    if (row >= nrows) return;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nkb = ncols >> 8;
    const int ngroups = ncols >> 5;
    __shared__ float red[32];
    extern __shared__ __half sh_h[];

    float local = 0.0f;
    for (int kb = wid; kb < nkb; kb += 8) {
        float v[8];
        if constexpr (TYPE == T_IQ3_S) {
            const float bd = 0.5f * (*reinterpret_cast<const float *>(&bd_arr[(size_t) row * nkb + kb]));
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int g = kb * 8 + r;
                const float d_sub = bd * (float) sc_arr[(size_t) row * ngroups + g];
                const uint8_t * qb = reinterpret_cast<const uint8_t *>(q + (size_t) row * ngroups + g);
                const int qval = (lane < 16) ? (qb[lane] & 0xF) : (qb[lane - 16] >> 4);
                v[r] = (float) (2 * qval - 15) * d_sub;
            }
        } else if constexpr (TYPE == T_IQ3_XXS || TYPE == T_IQ4_XS || TYPE == T_IQ2_XXS) {
            const float bd = *reinterpret_cast<const float *>(&bd_arr[(size_t) row * nkb + kb]);
            const int8_t * tbl = (TYPE == T_IQ3_XXS) ? iq4s_impl::kvalues_iq3xxs :
                                 (TYPE == T_IQ4_XS) ? kvalues_iq4nl : iq4s_impl::kvalues_iq2;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int g = kb * 8 + r;
                const float d_sub = bd * (float) sc_arr[(size_t) row * ngroups + g];
                const uint8_t * qb = reinterpret_cast<const uint8_t *>(q + (size_t) row * ngroups + g);
                const int qval = (lane < 16) ? (qb[lane] & 0xF) : (qb[lane - 16] >> 4);
                v[r] = (float) tbl[qval] * d_sub;
            }
        } else if constexpr (TYPE == T_Q2_K) {
            const float2 dm2 = i8_half2_bits(bd_arr[(size_t) row * nkb + kb]);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int g = kb * 8 + r;
                const uint16_t sc16 = sc2_arr[(size_t) row * ngroups + g];
                const uint16_t m16 = m2_arr[(size_t) row * ngroups + g];
                const float d_sub = dm2.x * (float) (lane < 16 ? (sc16 & 0xFF) : (sc16 >> 8));
                const float m_sub = dm2.y * (float) (lane < 16 ? (m16 & 0xFF) : (m16 >> 8));
                const uint8_t * qb = reinterpret_cast<const uint8_t *>(q + (size_t) row * ngroups + g);
                const int qval = (lane < 16) ? (qb[lane] & 0xF) : (qb[lane - 16] >> 4);
                v[r] = (float) qval * d_sub - m_sub;
            }
        } else {
            const float bd = *reinterpret_cast<const float *>(&bd_arr[(size_t) row * nkb + kb]);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int g = kb * 8 + r;
                const uint16_t sc16 = sc2_arr[(size_t) row * ngroups + g];
                const int s = (lane < 16) ? (int) (int8_t) (sc16 & 0xFF) : (int) (int8_t) (sc16 >> 8);
                const float d_sub = bd * (float) s;
                const uint8_t * qb = reinterpret_cast<const uint8_t *>(q + (size_t) row * ngroups + g);
                const int qval = (lane < 16) ? (qb[lane] & 0xF) : (qb[lane - 16] >> 4);
                if constexpr (TYPE == T_Q3_K) v[r] = (float) (qval - 4) * d_sub;
                else v[r] = (float) iq4s_impl::kvalues_iq2[qval] * d_sub;
            }
        }
        i8_wht256_warp(v);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            local = fmaxf(local, fabsf(v[r]));
            sh_h[kb * 256 + r * 32 + lane] = __float2half(v[r]);
        }
    }
    const float mx = i8_block_max(local, red);
    const float scale = mx > 0.0f ? mx / 127.0f : 0.0f;
    const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
    if (threadIdx.x == 0) row_scale[row] = scale;

    const __half2 * sh2 = reinterpret_cast<const __half2 *>(sh_h);
    uint32_t * drow4 = reinterpret_cast<uint32_t *>(dst + (size_t) row * ncols);
    const int n4 = ncols >> 2;
    for (int i = threadIdx.x; i < n4; i += 256) {
        const float2 f0 = __half22float2(sh2[2 * i]);
        const float2 f1 = __half22float2(sh2[2 * i + 1]);
        drow4[i] = i8_pack4(i8_clamp_round(f0.x * inv), i8_clamp_round(f0.y * inv),
                            i8_clamp_round(f1.x * inv), i8_clamp_round(f1.y * inv));
    }
}

// F16 rows -> block-256 WHT -> per-row scaled int8.
__global__ void k_f16_to_i8_row(const __half * __restrict__ x, int rows, int cols,
                                int8_t * __restrict__ dst, float * __restrict__ row_scale) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nkb = cols >> 8;
    __shared__ float red[32];
    extern __shared__ __half sh_h[];

    const __half * xr = x + (size_t) row * cols;
    float local = 0.0f;
    for (int kb = wid; kb < nkb; kb += 8) {
        float v[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) v[r] = __half2float(xr[kb * 256 + r * 32 + lane]);
        i8_wht256_warp(v);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            local = fmaxf(local, fabsf(v[r]));
            sh_h[kb * 256 + r * 32 + lane] = __float2half(v[r]);
        }
    }
    const float mx = i8_block_max(local, red);
    const float scale = mx > 0.0f ? mx / 127.0f : 0.0f;
    const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
    if (threadIdx.x == 0) row_scale[row] = scale;

    const __half2 * sh2 = reinterpret_cast<const __half2 *>(sh_h);
    uint32_t * drow4 = reinterpret_cast<uint32_t *>(dst + (size_t) row * cols);
    const int n4 = cols >> 2;
    for (int i = threadIdx.x; i < n4; i += 256) {
        const float2 f0 = __half22float2(sh2[2 * i]);
        const float2 f1 = __half22float2(sh2[2 * i + 1]);
        drow4[i] = i8_pack4(i8_clamp_round(f0.x * inv), i8_clamp_round(f0.y * inv),
                            i8_clamp_round(f1.x * inv), i8_clamp_round(f1.y * inv));
    }
}

// NVFP4 rows -> block-256 WHT -> per-row scaled int8, decoded straight from the pack's code planes: one pass over
// codes and scales, no FP16 materialisation of the weights (the route's F16 round trip cost two extra passes).
__device__ __forceinline__ float nvf4_x2_value(int nib) {
    const int m = nib & 7;
    const int e = m >> 1, man = m & 1;
    const int v = (e == 0) ? man : ((2 + man) << (e - 1));
    return (nib & 8) ? -(float) v : (float) v;
}
__device__ __forceinline__ float nvf4_ue4m3_half(unsigned b) {
    const unsigned mag = b & 0x7Fu;
    const float norm = __uint_as_float((mag << 20) + 0x3B800000u);
    const float sub = static_cast<float>(mag) * (1.0f / 1024.0f);
    return (mag >= 8u) ? norm : sub;
}
__global__ void k_nvf4_to_i8_row(const uint8_t *__restrict__ codes, const uint8_t *__restrict__ sc, float S,
                                 int nrows, int ncols, int8_t *dst, float *row_scale) {
    const int row = blockIdx.x;
    if (row >= nrows) return;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nkb = ncols >> 8;
    __shared__ float red[32];
    extern __shared__ __half sh_h[];

    const uint8_t *crow = codes + (size_t) row * (ncols >> 1);
    const uint8_t *srow = sc + (size_t) row * (ncols >> 4);
    float local = 0.0f;
    for (int kb = wid; kb < nkb; kb += 8) {
        float v[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            // value kb*256 + r*32 + lane of the row: its code byte and its 16-value UE4M3 scale (halved as stored,
            // so x2-value * sc is the true weight, exactly as the float decoders read it).
            const int col = kb * 256 + r * 32 + lane;
            const uint8_t cb = crow[col >> 1];
            const int nib = (lane & 1) ? (cb >> 4) : (cb & 15);
            const float scf = nvf4_ue4m3_half(srow[col >> 4]);
            v[r] = nvf4_x2_value(nib) * scf * S;
        }
        i8_wht256_warp(v);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            local = fmaxf(local, fabsf(v[r]));
            sh_h[kb * 256 + r * 32 + lane] = __float2half(v[r]);
        }
    }
    const float mx = i8_block_max(local, red);
    const float scale = mx > 0.0f ? mx / 127.0f : 0.0f;
    const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
    if (threadIdx.x == 0) row_scale[row] = scale;

    const __half2 *sh2 = reinterpret_cast<const __half2 *>(sh_h);
    uint32_t *drow4 = reinterpret_cast<uint32_t *>(dst + (size_t) row * ncols);
    const int n4 = ncols >> 2;
    for (int i = threadIdx.x; i < n4; i += 256) {
        const float2 f0 = __half22float2(sh2[2 * i]);
        const float2 f1 = __half22float2(sh2[2 * i + 1]);
        drow4[i] = i8_pack4(i8_clamp_round(f0.x * inv), i8_clamp_round(f0.y * inv),
                            i8_clamp_round(f1.x * inv), i8_clamp_round(f1.y * inv));
    }
}

// G int32 cuBLAS results (row-major M x n_tile each) -> scaled sum as F16 at out[:, n_off : n_off + n_tile].
__global__ void k_i8_scale_sum_f16(const int32_t * __restrict__ c, int M, int n_tile, int n_off, int out_ld,
                                   const float * __restrict__ ascale, int groups, const float * __restrict__ wscale,
                                   int wscale_stride, __half * __restrict__ out) {
    const int64_t total4 = (int64_t) M * (n_tile >> 2);
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total4) return;
    const int m = (int) (idx / (n_tile >> 2));
    const int n4 = (int) (idx - (int64_t) m * (n_tile >> 2)) * 4;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int g = 0; g < groups; ++g) {
        const int4 ci = *reinterpret_cast<const int4 *>(
            c + ((size_t) g * M + m) * n_tile + n4);
        const float a = ascale[(size_t) g * M + m];
        const float4 ws = *reinterpret_cast<const float4 *>(wscale + (size_t) g * wscale_stride + n_off + n4);
        acc.x += a * ws.x * (float) ci.x;
        acc.y += a * ws.y * (float) ci.y;
        acc.z += a * ws.z * (float) ci.z;
        acc.w += a * ws.w * (float) ci.w;
    }
    const __half2 h01 = __floats2half2_rn(acc.x, acc.y);
    const __half2 h23 = __floats2half2_rn(acc.z, acc.w);
    __half2 * dr = reinterpret_cast<__half2 *>(out + (size_t) m * out_ld + n_off + n4);
    dr[0] = h01;
    dr[1] = h23;
}

// Fused int32->f32 scale + split (q, gate, k, v) from [M, 2*qd + 2*kd].
__global__ void k_i8_scale_split_qgkv_f32(const int32_t * __restrict__ c, int M, int qd, int kd,
                                          const float * __restrict__ ascale, const float * __restrict__ wscale,
                                          float * __restrict__ q, float * __restrict__ gate,
                                          float * __restrict__ k, float * __restrict__ v) {
    const int stride = 2 * qd + 2 * kd;
    const int n4 = stride >> 2;
    const int64_t total4 = (int64_t) M * n4;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total4) return;
    const int m = (int) (idx / n4);
    const int col = (int) (idx - (int64_t) m * n4) * 4;
    const int4 ci = *reinterpret_cast<const int4 *>(c + (size_t) m * stride + col);
    const float a = ascale[m];
    const float4 ws = *reinterpret_cast<const float4 *>(wscale + col);
    const float4 out4 = make_float4((float) ci.x * a * ws.x, (float) ci.y * a * ws.y,
                                    (float) ci.z * a * ws.z, (float) ci.w * a * ws.w);
    float * dst = nullptr;
    int off = 0, dst_ld = 0;
    if (col < qd) {
        dst = q; off = col; dst_ld = qd;
    } else if (col < 2 * qd) {
        dst = gate; off = col - qd; dst_ld = qd;
    } else if (col < 2 * qd + kd) {
        dst = k; off = col - 2 * qd; dst_ld = kd;
    } else {
        dst = v; off = col - (2 * qd + kd); dst_ld = kd;
    }
    *reinterpret_cast<float4 *>(dst + (size_t) m * dst_ld + off) = out4;
}

// Fused int32->f32 scale + SwiGLU(gate, up) -> F16 for [M, N].
__global__ void k_i8_scale_swiglu_f16(const int32_t * __restrict__ cg, const int32_t * __restrict__ cu, int M, int N,
                                      const float * __restrict__ ascale, const float * __restrict__ wg_scale,
                                      const float * __restrict__ wu_scale, __half * __restrict__ out) {
    const int n4 = N >> 2;
    const int64_t total4 = (int64_t) M * n4;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total4) return;
    const int m = (int) (idx / n4);
    const int col = (int) (idx - (int64_t) m * n4) * 4;
    const size_t off = (size_t) m * N + col;
    const int4 ig = *reinterpret_cast<const int4 *>(cg + off);
    const int4 iu = *reinterpret_cast<const int4 *>(cu + off);
    const float a = ascale[m];
    const float4 wg = *reinterpret_cast<const float4 *>(wg_scale + col);
    const float4 wu = *reinterpret_cast<const float4 *>(wu_scale + col);
    const float g0 = (float) ig.x * a * wg.x, u0 = (float) iu.x * a * wu.x;
    const float g1 = (float) ig.y * a * wg.y, u1 = (float) iu.y * a * wu.y;
    const float g2 = (float) ig.z * a * wg.z, u2 = (float) iu.z * a * wu.z;
    const float g3 = (float) ig.w * a * wg.w, u3 = (float) iu.w * a * wu.w;
    const float r0 = (g0 / (1.0f + __expf(-g0))) * u0;
    const float r1 = (g1 / (1.0f + __expf(-g1))) * u1;
    const float r2 = (g2 / (1.0f + __expf(-g2))) * u2;
    const float r3 = (g3 / (1.0f + __expf(-g3))) * u3;
    __half2 * dr = reinterpret_cast<__half2 *>(out + off);
    dr[0] = __floats2half2_rn(r0, r1);
    dr[1] = __floats2half2_rn(r2, r3);
}

__global__ void k_i8_scale_swiglu_quant_i8(const int32_t * __restrict__ cg, const int32_t * __restrict__ cu, int N,
                                           const float * __restrict__ ascale, const float * __restrict__ wg_scale,
                                           const float * __restrict__ wu_scale, int8_t * __restrict__ dst,
                                           float * __restrict__ row_scale) {
    const int row = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nkb = N >> 8;
    __shared__ float red[32];
    extern __shared__ __half sh_h[];

    const float a = ascale[row];
    const size_t roff = (size_t) row * N;
    const int n4 = N >> 2;
    __half2 * sh2 = reinterpret_cast<__half2 *>(sh_h);
    for (int i = threadIdx.x; i < n4; i += 256) {
        const int col = i << 2;
        const int4 ig = *reinterpret_cast<const int4 *>(cg + roff + col);
        const int4 iu = *reinterpret_cast<const int4 *>(cu + roff + col);
        const float4 wg = *reinterpret_cast<const float4 *>(wg_scale + col);
        const float4 wu = *reinterpret_cast<const float4 *>(wu_scale + col);
        const float g0 = (float) ig.x * a * wg.x, u0 = (float) iu.x * a * wu.x;
        const float g1 = (float) ig.y * a * wg.y, u1 = (float) iu.y * a * wu.y;
        const float g2 = (float) ig.z * a * wg.z, u2 = (float) iu.z * a * wu.z;
        const float g3 = (float) ig.w * a * wg.w, u3 = (float) iu.w * a * wu.w;
        sh2[2 * i + 0] = __floats2half2_rn((g0 / (1.0f + __expf(-g0))) * u0, (g1 / (1.0f + __expf(-g1))) * u1);
        sh2[2 * i + 1] = __floats2half2_rn((g2 / (1.0f + __expf(-g2))) * u2, (g3 / (1.0f + __expf(-g3))) * u3);
    }
    __syncthreads();

    float local = 0.0f;
    for (int kb = wid; kb < nkb; kb += 8) {
        float v[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) v[r] = __half2float(sh_h[kb * 256 + r * 32 + lane]);
        i8_wht256_warp(v);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            local = fmaxf(local, fabsf(v[r]));
            sh_h[kb * 256 + r * 32 + lane] = __float2half(v[r]);
        }
    }
    const float mx = i8_block_max(local, red);
    const float scale = mx > 0.0f ? mx / 127.0f : 0.0f;
    const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
    if (threadIdx.x == 0) row_scale[row] = scale;

    uint32_t * drow4 = reinterpret_cast<uint32_t *>(dst + roff);
    for (int i = threadIdx.x; i < n4; i += 256) {
        const float2 f0 = __half22float2(sh2[2 * i]);
        const float2 f1 = __half22float2(sh2[2 * i + 1]);
        drow4[i] = i8_pack4(i8_clamp_round(f0.x * inv), i8_clamp_round(f0.y * inv),
                            i8_clamp_round(f1.x * inv), i8_clamp_round(f1.y * inv));
    }
}

__global__ void k_attn_gate_quant_i8(const float * __restrict__ o, const float * __restrict__ gate,
                                     int8_t * __restrict__ dst, float * __restrict__ row_scale, int cols) {
    const int row = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nkb = cols >> 8;
    __shared__ float red[32];
    extern __shared__ __half sh_h[];

    const size_t roff = (size_t) row * cols;
    float local = 0.0f;
    for (int kb = wid; kb < nkb; kb += 8) {
        float v[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int c = kb * 256 + r * 32 + lane;
            const float gv = o[roff + c] * (1.0f / (1.0f + expf(-gate[roff + c])));
            v[r] = __half2float(__float2half(gv));
        }
        i8_wht256_warp(v);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            local = fmaxf(local, fabsf(v[r]));
            sh_h[kb * 256 + r * 32 + lane] = __float2half(v[r]);
        }
    }
    const float mx = i8_block_max(local, red);
    const float scale = mx > 0.0f ? mx / 127.0f : 0.0f;
    const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
    if (threadIdx.x == 0) row_scale[row] = scale;

    const __half2 * sh2 = reinterpret_cast<const __half2 *>(sh_h);
    uint32_t * drow4 = reinterpret_cast<uint32_t *>(dst + roff);
    const int n4 = cols >> 2;
    for (int i = threadIdx.x; i < n4; i += 256) {
        const float2 f0 = __half22float2(sh2[2 * i]);
        const float2 f1 = __half22float2(sh2[2 * i + 1]);
        drow4[i] = i8_pack4(i8_clamp_round(f0.x * inv), i8_clamp_round(f0.y * inv),
                            i8_clamp_round(f1.x * inv), i8_clamp_round(f1.y * inv));
    }
}

}  // namespace

void dequant_q4ks_to_i8_row(const Q4KS & w, int nrows, int ncols, int /*groups*/, int8_t * dst, float * scale,
                            int /*scale_stride*/, cudaStream_t s) {
    k_q4ks_to_i8_row<<<nrows, 256, (size_t) ncols * 2, s>>>(w.q, w.ab, w.dm, nrows, ncols, dst, scale);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("dequant_q4ks_to_i8_row: ") + cudaGetErrorString(e));
}

void dequant_q6s_to_i8_row(const Q6S & w, int nrows, int ncols, int /*groups*/, int8_t * dst, float * scale,
                           int /*scale_stride*/, cudaStream_t s) {
    k_q6s_to_i8_row<<<nrows, 256, (size_t) ncols * 2, s>>>(w.ql, w.qh, w.sc, w.d, nrows, ncols, dst, scale);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("dequant_q6s_to_i8_row: ") + cudaGetErrorString(e));
}

void dequant_q8s_to_i8_row(const Q8S & w, int nrows, int ncols, int /*groups*/, int8_t * dst, float * scale,
                           int /*scale_stride*/, cudaStream_t s) {
    k_q8s_to_i8_row<<<nrows, 256, (size_t) ncols * 2, s>>>(w.q, w.d, nrows, ncols, dst, scale);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("dequant_q8s_to_i8_row: ") + cudaGetErrorString(e));
}

void dequant_iq4s_to_i8_row(const IQ4S & w, int nrows, int ncols, int /*groups*/, int8_t * dst, float * scale,
                            int /*scale_stride*/, cudaStream_t s) {
    const size_t sh = (size_t) ncols * 2;
    switch (w.orig_type) {
        case T_IQ3_S:
            k_iq4s_to_i8_row<T_IQ3_S><<<nrows, 256, sh, s>>>(w.q, w.sc, w.sc2, w.m2, w.bd, nrows, ncols, dst, scale);
            break;
        case T_IQ3_XXS:
            k_iq4s_to_i8_row<T_IQ3_XXS><<<nrows, 256, sh, s>>>(w.q, w.sc, w.sc2, w.m2, w.bd, nrows, ncols, dst, scale);
            break;
        case T_IQ4_XS:
            k_iq4s_to_i8_row<T_IQ4_XS><<<nrows, 256, sh, s>>>(w.q, w.sc, w.sc2, w.m2, w.bd, nrows, ncols, dst, scale);
            break;
        case T_Q3_K:
            k_iq4s_to_i8_row<T_Q3_K><<<nrows, 256, sh, s>>>(w.q, w.sc, w.sc2, w.m2, w.bd, nrows, ncols, dst, scale);
            break;
        case T_IQ2_S:
            k_iq4s_to_i8_row<T_IQ2_S><<<nrows, 256, sh, s>>>(w.q, w.sc, w.sc2, w.m2, w.bd, nrows, ncols, dst, scale);
            break;
        case T_IQ2_XS:
            k_iq4s_to_i8_row<T_IQ2_XS><<<nrows, 256, sh, s>>>(w.q, w.sc, w.sc2, w.m2, w.bd, nrows, ncols, dst, scale);
            break;
        case T_IQ2_XXS:
            k_iq4s_to_i8_row<T_IQ2_XXS><<<nrows, 256, sh, s>>>(w.q, w.sc, w.sc2, w.m2, w.bd, nrows, ncols, dst, scale);
            break;
        case T_Q2_K:
            k_iq4s_to_i8_row<T_Q2_K><<<nrows, 256, sh, s>>>(w.q, w.sc, w.sc2, w.m2, w.bd, nrows, ncols, dst, scale);
            break;
        default:
            throw std::runtime_error("dequant_iq4s_to_i8_row: unsupported type");
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("dequant_iq4s_to_i8_row: ") + cudaGetErrorString(e));
}

void quantize_f16_to_i8_row(const __half * x, int rows, int cols, int /*groups*/, int8_t * dst, float * scale,
                            cudaStream_t s) {
    k_f16_to_i8_row<<<rows, 256, (size_t) cols * 2, s>>>(x, rows, cols, dst, scale);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("quantize_f16_to_i8_row: ") + cudaGetErrorString(e));
}

void dequant_nvf4_to_i8_row(const NVF4 & w, int nrows, int ncols, int8_t * dst, float * scale,
                            cudaStream_t s) {
    if (!w.codes || !w.sc) throw std::runtime_error("dequant_nvf4_to_i8_row: no weights");
    k_nvf4_to_i8_row<<<nrows, 256, (size_t) ncols * 2, s>>>(w.codes, w.sc, w.S, nrows, ncols, dst, scale);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("dequant_nvf4_to_i8_row: ") + cudaGetErrorString(e));
}

void i8_scale_sum_f16(const int32_t * c, int M, int n_tile, int n_off, int out_ld, const float * ascale, int groups,
                      const float * wscale, int wscale_stride, __half * out, cudaStream_t s) {
    const int64_t total4 = (int64_t) M * (n_tile >> 2);
    const int blocks = (int) ((total4 + 255) / 256);
    k_i8_scale_sum_f16<<<blocks, 256, 0, s>>>(c, M, n_tile, n_off, out_ld, ascale, groups, wscale, wscale_stride, out);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("i8_scale_sum_f16: ") + cudaGetErrorString(e));
}

void i8_scale_split_qgkv_f32(const int32_t * c, int M, int qd, int kd, const float * ascale, const float * wscale,
                             float * q, float * gate, float * k, float * v, cudaStream_t s) {
    const int64_t total4 = (int64_t) M * ((2 * qd + 2 * kd) >> 2);
    const int blocks = (int) ((total4 + 255) / 256);
    k_i8_scale_split_qgkv_f32<<<blocks, 256, 0, s>>>(c, M, qd, kd, ascale, wscale, q, gate, k, v);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("i8_scale_split_qgkv_f32: ") + cudaGetErrorString(e));
}

void i8_scale_swiglu_f16(const int32_t * cg, const int32_t * cu, int M, int N, const float * ascale,
                         const float * wg_scale, const float * wu_scale, __half * out, cudaStream_t s) {
    const int64_t total4 = (int64_t) M * (N >> 2);
    const int blocks = (int) ((total4 + 255) / 256);
    k_i8_scale_swiglu_f16<<<blocks, 256, 0, s>>>(cg, cu, M, N, ascale, wg_scale, wu_scale, out);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("i8_scale_swiglu_f16: ") + cudaGetErrorString(e));
}

void i8_scale_swiglu_quant_i8(const int32_t * cg, const int32_t * cu, int M, int N, const float * ascale,
                              const float * wg_scale, const float * wu_scale, int8_t * dst, float * row_scale,
                              cudaStream_t s) {
    k_i8_scale_swiglu_quant_i8<<<M, 256, (size_t) N * 2, s>>>(cg, cu, N, ascale, wg_scale, wu_scale, dst, row_scale);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("i8_scale_swiglu_quant_i8: ") + cudaGetErrorString(e));
}

void attn_gate_quant_i8(const float * o, const float * gate, int8_t * dst, float * row_scale, int rows, int nhead, int hd,
                        cudaStream_t s) {
    const int cols = nhead * hd;
    k_attn_gate_quant_i8<<<rows, 256, (size_t) cols * 2, s>>>(o, gate, dst, row_scale, cols);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("attn_gate_quant_i8: ") + cudaGetErrorString(e));
}

}  // namespace gl
