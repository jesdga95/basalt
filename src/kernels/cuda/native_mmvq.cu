// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{quantize.cu,vecdotq.cuh,mmvq.cu,common.cuh}
// and ggml/src/ggml-common.h.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/packed_byte.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/pdl.hpp"
#include "native_mmvq_wide.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <string>

namespace basalt::kernels {
namespace {

constexpr int QK = 256;
constexpr int Q8K = 32;
constexpr int QI = 32;
constexpr int VDR = 2;
constexpr int WARPS = 4;
constexpr int WARP = 32;
constexpr int QUANT_THREADS = 256;

struct Q5KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
struct Q20Block {
    half d;
    uint8_t qs[16];
};
struct Q3KBlock {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    half d;
};
struct IQ4XSBlock {
    half d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
struct Q4KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct Q6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
struct Q40Block {
    half d;
    uint8_t qs[16];
};
struct Q50Block {
    half d;
    uint8_t qh[4];
    uint8_t qs[16];
};
struct Q80Block {
    half d;
    int8_t qs[32];
};
struct IQ4NLBlock {
    half d;
    uint8_t qs[16];
};
static_assert(sizeof(Q5KBlock) == 176 && alignof(Q5KBlock) == 4);
static_assert(sizeof(Q81Block) == 36 && alignof(Q81Block) == 4);
static_assert(sizeof(Q20Block) == 18 && alignof(Q20Block) == 2 && offsetof(Q20Block, qs) == 2);
static_assert(sizeof(Q3KBlock) == 110 && alignof(Q3KBlock) == 2 && offsetof(Q3KBlock, qs) == 32 &&
              offsetof(Q3KBlock, scales) == 96 && offsetof(Q3KBlock, d) == 108);
static_assert(sizeof(IQ4XSBlock) == 136 && alignof(IQ4XSBlock) == 2 &&
              offsetof(IQ4XSBlock, scales_h) == 2 && offsetof(IQ4XSBlock, scales_l) == 4 &&
              offsetof(IQ4XSBlock, qs) == 8);
static_assert(offsetof(Q5KBlock, scales) == 4 && offsetof(Q5KBlock, qh) == 16 &&
              offsetof(Q5KBlock, qs) == 48 && offsetof(Q81Block, qs) == 4);
static_assert(sizeof(Q4KBlock) == 144 && alignof(Q4KBlock) == 4 &&
              offsetof(Q4KBlock, scales) == 4 && offsetof(Q4KBlock, qs) == 16);
static_assert(sizeof(Q6KBlock) == 210 && alignof(Q6KBlock) == 2 &&
              offsetof(Q6KBlock, qh) == 128 && offsetof(Q6KBlock, scales) == 192 &&
              offsetof(Q6KBlock, d) == 208);
static_assert(sizeof(Q40Block) == 18 && alignof(Q40Block) == 2 && offsetof(Q40Block, qs) == 2);
static_assert(sizeof(Q50Block) == 22 && alignof(Q50Block) == 2 &&
              offsetof(Q50Block, qh) == 2 && offsetof(Q50Block, qs) == 6);
static_assert(sizeof(Q80Block) == 34 && alignof(Q80Block) == 2 && offsetof(Q80Block, qs) == 2);
static_assert(sizeof(IQ4NLBlock) == 18 && alignof(IQ4NLBlock) == 2 && offsetof(IQ4NLBlock, qs) == 2);

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    }
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, offset, WARP));
    }
    return x;
}

__launch_bounds__(QUANT_THREADS, 1)
__global__ void native_quantize_q8_1_kernel(const float* __restrict__ x,
                                           Q81Block* __restrict__ y, int n_in) {
    pdl_launch_dependents();
    pdl_wait();
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (i >= n_in) return; // n_in is a multiple of 32: only whole warps return.
    const float xi = x[i];
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);   // q8_1_finite.hpp - the same bits for every finite block
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / Q8K].qs[i % Q8K] = q;
    if (i % Q8K == 0) y[i / Q8K].ds = q8_1_ds(d, sum);
}

__launch_bounds__(QUANT_THREADS, 1)
__global__ void native_swiglu_quantize_q8_1_kernel(const float* __restrict__ gate,
                                                   const float* __restrict__ up,
                                                   Q81Block* __restrict__ y, int n_in) {
    pdl_launch_dependents();
    pdl_wait();
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (i >= n_in) return; // n_in is a multiple of 32: only whole warps return.
    const float gi = gate[i];
    const float xi = __fmul_rn(__fdividef(gi, __fadd_rn(1.0f, __expf(-gi))), up[i]);
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);   // q8_1_finite.hpp - the same bits for every finite block
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / Q8K].qs[i % Q8K] = q;
    if (i % Q8K == 0) y[i / Q8K].ds = q8_1_ds(d, sum);
}

// Exact pinned vec_dot_q5_K_q8_1_impl_vmmq expression and integer dot order.
__device__ __forceinline__ float q5_q8_dot_impl(
    const int* __restrict__ vl, const int* __restrict__ vh, const int* __restrict__ u,
    const uint32_t scm, const half2& dm5,
    const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0f0f0f0f;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0f0f0f0f;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = DP4A(v0i, u[2 * i], DP4A(v1i, u[2 * i + 1], 0));
        const int dot2 = DP4A(0x01010101, u[2 * i], DP4A(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * (int) packed_byte(scm, i));
        sumf_m += d8[i] * (dot2 * (int) packed_byte(scm, 2 + i));
    }
    const float2 dm5f = __half22float2(dm5);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

__device__ __forceinline__ float q5_q8_dot(const Q5KBlock* __restrict__ bq5,
                                          const Q81Block* __restrict__ bq8, int iqs) {
    int vl[2];
    int vh[2];
    int u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
    vl[0] = ql[0];
    vl[1] = ql[4];
    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;

    const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5->scales);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) |
                     ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) |
                     ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint32_t scm = pack_scale_min(aux);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const Q81Block* bq8i = bq8 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return q5_q8_dot_impl(vl, vh, u, scm, bq5->dm, d8);
}

// The generic ncols=1 oracle uses 4 warps and 1 row (or 4 rows for small K),
// eight weight blocks per K iteration, warp-ascending shared sum, then XOR tree.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q5_k_mmvq_kernel(const Q5KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = VDR * WARPS * WARP / QI;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    pdl_wait();
    const int blocks_per_row = n_in / QK;
    float tmp[ROWS] = {};
    for (int kbx = tid / (QI / VDR); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * (QK / Q8K);
        const int kqs = VDR * (tid % (QI / VDR));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            // The source assumes allocator padding for partial row groups. This
            // guard preserves every valid row's math without an out-of-bounds read.
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q5_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q2_0_q8_1: each thread handles one 32-element chunk.
// The weight block is only 2-byte aligned, so qs is intentionally loaded as
// int16_t, unlike the naturally 4-byte aligned activation codes.
__device__ __forceinline__ float q2_q8_dot(const Q20Block* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const float d2 = w->d;
    const int16_t* qs = reinterpret_cast<const int16_t*>(w->qs) + iqs * 4;
    const Q81Block* chunk = x + iqs;
    const int* q8 = reinterpret_cast<const int*>(chunk->qs);
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = qs[j];
        const int u = q8[j * 2];
        const int v = q8[j * 2 + 1];
        const int qe = __byte_perm(0x020100ff, 0x020100ff, q >> 0);
        const int qo = __byte_perm(0x020100ff, 0x020100ff, q >> 2);
        const int qx = __byte_perm(qe, qo, 0x5140);
        const int qy = __byte_perm(qe, qo, 0x7362);
        sumi = DP4A(u, qx, sumi);
        sumi = DP4A(v, qy, sumi);
    }
    const float d8 = __low2float(chunk->ds);
    return d2 * d8 * sumi;
}

// Q2_0 generic MMVQ: QK=64, QI=2, VDR=1, 64 blocks per iteration.
// Preserve the same outer accumulation and cross-warp reduction as the oracle.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q2_0_mmvq_kernel(const Q20Block* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 2;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 64;
    float tmp[ROWS] = {};
    for (int kbx = tid / 2; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 2;
        const int kqs = tid % 2;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q2_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Q3_K's 110-byte stride gives alternate blocks only two-byte alignment.
// Preserve the pinned helper's pair of 16-bit loads and little-endian combine.
__device__ __forceinline__ int load_int_b2(const void* ptr, int i32) {
    const auto* x = static_cast<const uint16_t*>(ptr);
    int value = x[2 * i32] << 0;
    value |= x[2 * i32 + 1] << 16;
    return value;
}

__device__ __forceinline__ float q3_q8_dot_impl(int vl, int vh, const int* __restrict__ u,
                                              const uint8_t* __restrict__ scales,
                                              int scale_offset, float d3,
                                              const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int isc = scale_offset + 2 * i;
        const int isc_low = isc % 8;
        const int sc_shift_low = 4 * (isc / 8);
        const int sc_low = (scales[isc_low] >> sc_shift_low) & 0xf;
        const int isc_high = isc % 4;
        const int sc_shift_high = 2 * (isc / 4);
        const int sc_high = ((scales[8 + isc_high] >> sc_shift_high) & 3) << 4;
        const int sc = (sc_low | sc_high) - 32;
        const int vil = (vl >> (2 * i)) & 0x03030303;
        const int vih = ((vh >> i) << 2) & 0x04040404;
        const int vi = __vsubss4(vil, vih);
        sumf += d8[i] * (DP4A(vi, u[i], 0) * sc);
    }
    return d3 * sumf;
}

__device__ __forceinline__ float q3_q8_dot(const Q3KBlock* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const int bq8_offset = 4 * (iqs / 8);
    const int scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
    const float d = w->d;
    const int vl = load_int_b2(w->qs, iqs);
    const int vh = ~load_int_b2(w->hmask, iqs % 8) >> bq8_offset;
    int u[4];
    float d8[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        u[i] = reinterpret_cast<const int*>(x[bq8_offset + i].qs)[iqs % 8];
        d8[i] = __low2float(x[bq8_offset + i].ds);
    }
    return q3_q8_dot_impl(vl, vh, u, w->scales, scale_offset, d, d8);
}

// Q3_K generic MMVQ: QK=256, QI=16, VDR=1, eight blocks per iteration.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q3_k_mmvq_kernel(const Q3KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 16;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 16; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = tid % 16;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q3_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// The pinned nonlinear IQ4 codebook and its CUDA two-stage byte lookup. The
// explicit alignment satisfies the four 32-bit table loads; values are unchanged.
__device__ __align__(4) int8_t iq4nl_values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ int2 iq4_table_lookup(int q4) {
    const uint32_t* table32 = reinterpret_cast<const uint32_t*>(iq4nl_values);
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = 0x32103210 | ((q4 & 0x88888888) >> 1);
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

// Exact pinned vec_dot_iq4_xs_q8_1: a lane consumes one 32-element subblock,
// computes integer dot products, applies signed scale in the integer domain,
// then multiplies the two half scales and integer sum in the original order.
__device__ __forceinline__ float iq4_xs_q8_dot(const IQ4XSBlock* __restrict__ w,
                                              const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = reinterpret_cast<const int*>(w->qs)[iqs + j];
        const int2 v = iq4_table_lookup(aux_q4);
        const int u0 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
        const int u1 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
        sumi = DP4A(v.x, u0, sumi);
        sumi = DP4A(v.y, u1, sumi);
    }
    const int ls = ((w->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0f) |
                   (((w->scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    const float d = __half2float(w->d) * __low2float(x[iqs / 4].ds);
    return d * sumi;
}

// IQ4_XS generic MMVQ: QK=256, QI=32, VDR=4,16 blocks per iteration.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_iq4_xs_mmvq_kernel(const IQ4XSBlock* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 4 * WARPS * WARP / 32;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    pdl_wait();
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 8; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = 4 * (tid % 8);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += iq4_xs_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q4_K_q8_1_impl_vmmq expression and integer dot order.
__device__ __forceinline__ float q4_q8_dot_impl(
    const int* __restrict__ v, const int* __restrict__ u,
    const uint32_t scm, const half2& dm4,
    const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0f0f0f0f;
        const int v1i = (v[1] >> (4 * i)) & 0x0f0f0f0f;
        const int dot1 = DP4A(v1i, u[2 * i + 1], DP4A(v0i, u[2 * i], 0));
        const int dot2 = DP4A(0x01010101, u[2 * i + 1], DP4A(0x01010101, u[2 * i], 0));
        sumf_d += d8[i] * (dot1 * (int) packed_byte(scm, i));
        sumf_m += d8[i] * (dot2 * (int) packed_byte(scm, 2 + i));
    }
    const float2 dm4f = __half22float2(dm4);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

__device__ __forceinline__ float q4_q8_dot(const Q4KBlock* __restrict__ bq4,
                                          const Q81Block* __restrict__ bq8, int iqs) {
    int v[2];
    int u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = reinterpret_cast<const int*>(bq4->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    v[0] = ql[0];
    v[1] = ql[4];

    const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq4->scales);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) |
                     ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) |
                     ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint32_t scm = pack_scale_min(aux);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const Q81Block* bq8i = bq8 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return q4_q8_dot_impl(v, u, scm, bq4->dm, d8);
}

// The generic ncols=1 oracle uses 4 warps and 1 row (or 4 rows for small K),
// eight weight blocks per K iteration, warp-ascending shared sum, then XOR tree.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q4_k_mmvq_kernel(const Q4KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = VDR * WARPS * WARP / QI;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    pdl_wait();
    const int blocks_per_row = n_in / QK;
    float tmp[ROWS] = {};
    for (int kbx = tid / (QI / VDR); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * (QK / Q8K);
        const int kqs = VDR * (tid % (QI / VDR));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            // The source assumes allocator padding for partial row groups. This
            // guard preserves every valid row's math without an out-of-bounds read.
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q4_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q6_K_q8_1: keep signed per-16-element scales,
// signed-byte subtraction, DP4A order, and the float accumulation sequence.
// sc[i] is the block's scales[4 * i] at the lane's scale offset.
__device__ __forceinline__ float q6_q8_dot_sc(int vl, int vh, const int* __restrict__ u, const int (&sc)[2], float d,
                                              const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = __vsubss4(vil | vih, 0x20202020);
        sumf += d8[i] * (DP4A(vi, u[i], 0) * sc[i]);
    }
    return d * sumf;
}

__device__ __forceinline__ float q6_q8_dot_impl(int vl, int vh, const int* __restrict__ u,
                                              const int8_t* __restrict__ scales,
                                              float d, const float* __restrict__ d8) {
    const int sc[2] = {scales[0], scales[4]};
    return q6_q8_dot_sc(vl, vh, u, sc, d, d8);
}

__device__ __forceinline__ float q6_q8_dot(const Q6KBlock* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int vl = load_int_b2(w->ql, iqs);
    const int vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
    int u[2];
    float d8[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        u[i] = reinterpret_cast<const int*>(x[bq8_offset + 2 * i].qs)[iqs % 8];
        d8[i] = __low2float(x[bq8_offset + 2 * i].ds);
    }
    return q6_q8_dot_impl(vl, vh, u, w->scales + scale_offset, w->d, d8);
}

// Q6_K generic MMVQ: QK=256, QI=32, VDR=1, four blocks per iteration.  Mapped: output row r is weight row rows[r].
template<bool SmallK, bool Mapped>
__device__ __forceinline__ void q6_k_mmvq_body(const Q6KBlock* __restrict__ w, const Q81Block* __restrict__ x,
                                               float* __restrict__ y, int n_in, int n_out,
                                               const int32_t* __restrict__ rows,
                                               const float* __restrict__ gate = nullptr) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 32;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    pdl_wait();
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 32; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = tid % 32;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const int wr = Mapped ? __ldg(rows + row0 + i) : row0 + i;
                const std::size_t block = std::size_t(wr) * blocks_per_row + kbx;
                tmp[i] += q6_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) {
            // the shared expert's scalar gate: sigmoid_scale_rows_kernel's expression on the stored row
            if (gate != nullptr) y[row0 + i] = tmp[i] * __fdividef(1.0f, 1.0f + __expf(-gate[0]));
            else y[row0 + i] = tmp[i];
        }
    }
}
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q6_k_mmvq_kernel(const Q6KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    q6_k_mmvq_body<SmallK, false>(w, x, y, n_in, n_out, nullptr);
}
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q6_k_mmvq_rows_kernel(const Q6KBlock* __restrict__ w, const int32_t* __restrict__ rows,
                                             const Q81Block* __restrict__ x, float* __restrict__ y, int n_in,
                                             int n_out) {
    q6_k_mmvq_body<SmallK, true>(w, x, y, n_in, n_out, rows);
}

// The shared expert of one token on Q6_K projections in three launches, every value the bits of the unfused chain
// (native_quantize_q8_1, gate and up MMVQ, native_swiglu_quantize_q8_1, down MMVQ, the scalar gate's MMVF and
// sigmoid_scale_rows_kernel).
// One warp quantizes 32 values of x into q8_1 block ib: native_quantize_q8_1_kernel's arithmetic.
__device__ __forceinline__ void q8_1_block_store(float xi, Q81Block* __restrict__ y, int ib, int lane) {
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);
    y[ib].qs[lane] = q8_1_quant(xi, d, amax);
    if (lane == 0) y[ib].ds = q8_1_ds(d, sum);
}

// blockIdx.y 0: gate rows, 1: up rows (one row a block, the Q6_K MMVQ's large-K body on xq); 2: block 0 dots x with the scalar gate's BF16 row, bf16_f32_mmvf_kernel<GBS>'s pairs and
// reductions with each of its GBS threads' work done by one of these 128.
template<int GBS>
__launch_bounds__(WARPS * WARP, 1)
__global__ void shexp_q6k_gu_kernel(const float* __restrict__ x, const Q81Block* __restrict__ xq,
                                    const Q6KBlock* __restrict__ wg, const Q6KBlock* __restrict__ wu,
                                    const uint16_t* __restrict__ wgi, float* __restrict__ gate, float* __restrict__ up,
                                    float* __restrict__ g, int n_embd, int n_ff) {
    pdl_wait();   // x and xq are earlier launches'
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    if (blockIdx.y == 2) {
        if (blockIdx.x != 0) return;
        constexpr int NV = (GBS + WARPS * WARP - 1) / (WARPS * WARP);
        __shared__ float partials[32];
        if (tid < 32) partials[tid] = 0.0f;
        __syncthreads();
        const uint32_t* w2 = reinterpret_cast<const uint32_t*>(wgi);
        const float2* x2 = reinterpret_cast<const float2*>(x);
#pragma unroll
        for (int j = 0; j < NV; ++j) {
            const int v = tid + j * WARPS * WARP;   // whole warps: GBS is a multiple of 32
            if (v >= GBS) break;
            float acc = 0.0f;
            for (int pair = v; pair < n_embd / 2; pair += GBS) {
                const uint32_t weight = w2[pair];
                const float2 input = x2[pair];
                acc = __fmaf_rn(f32_from_bf16((uint16_t) weight), input.x, acc);
                acc = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), input.y, acc);
            }
            acc = warp_sum(acc);
            if (GBS == 32) {
                if (v == 0) g[0] = acc;
            } else if ((v & 31) == 0) {
                partials[v / 32] = acc;
            }
        }
        if (GBS > 32) {
            __syncthreads();
            if (tid < 32) {
                const float acc = warp_sum(partials[tid]);
                if (tid == 0) g[0] = acc;
            }
        }
        return;
    }
    q6_k_mmvq_body<false, false>(blockIdx.y == 0 ? wg : wu, xq, blockIdx.y == 0 ? gate : up, n_embd, n_ff, nullptr);
}

// The down projection: every block makes the whole SwiGLU q8_1 row in shared memory (native_swiglu_quantize_q8_1's
// arithmetic), then the Q6_K MMVQ body, the scalar gate applied as each row is stored.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void shexp_q6k_down_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                      const Q6KBlock* __restrict__ wd, const float* __restrict__ g,
                                      float* __restrict__ y, int n_ff, int n_embd) {
    extern __shared__ Q81Block hs[];
    pdl_wait();   // gate and up are the previous launch's
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    for (int i = tid; i < n_ff; i += WARPS * WARP) {
        const float gi = gate[i];
        const float xi = __fmul_rn(__fdividef(gi, __fadd_rn(1.0f, __expf(-gi))), up[i]);
        q8_1_block_store(xi, hs, i / 32, i & 31);
    }
    __syncthreads();
    q6_k_mmvq_body<SmallK, false>(wd, hs, y, n_ff, n_embd, nullptr, g);
}

// The four 32-element formats use native two-byte loads and VDR=2. The affine
// Q4_0/Q5_0 correction consumes the original-input sum stored in Q8_1, exactly
// as the pinned CUDA dot does; a signed-integer code substitution would differ.
__device__ __forceinline__ float small_q8_dot(const Q40Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = load_int_b2(w->qs, iqs + i);
        const int vi0 = (v >> 0) & 0x0f0f0f0f;
        const int vi1 = (v >> 4) & 0x0f0f0f0f;
        sumi = DP4A(vi0, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        sumi = DP4A(vi1, reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    const float2 ds = __half22float2(x->ds);
    const float d = w->d;
    return d * (sumi * ds.x - 4 * ds.y);
}

__device__ __forceinline__ float small_q8_dot(const Q50Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl = load_int_b2(w->qs, iqs + i);
        const int vh = load_int_b2(w->qh, 0) >> (4 * (iqs + i));
        int vi0 = (vl >> 0) & 0x0f0f0f0f;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = DP4A(vi0, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        int vi1 = (vl >> 4) & 0x0f0f0f0f;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = DP4A(vi1, reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    const float2 ds = __half22float2(x->ds);
    const float d = w->d;
    return d * (sumi * ds.x - 8 * ds.y);
}

__device__ __forceinline__ float small_q8_dot(const Q80Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = load_int_b2(w->qs, iqs + i);
        const int u = reinterpret_cast<const int*>(x->qs)[iqs + i];
        sumi = DP4A(v, u, sumi);
    }
    const float d0 = w->d;
    const float d1 = __low2float(x->ds);
    return d0 * d1 * float(sumi);
}

// Q8_0 weight words and scales, plain or (Stream) cache-streaming; the same values either way.
template<bool Stream> __device__ __forceinline__ int q80_word(const int8_t* qs, int i32) {
    if constexpr (Stream) {
        const auto* x = reinterpret_cast<const unsigned short*>(qs);
        int value = __ldcs(x + 2 * i32);
        value |= __ldcs(x + 2 * i32 + 1) << 16;
        return value;
    } else {
        return load_int_b2(qs, i32);
    }
}
template<bool Stream> __device__ __forceinline__ float q80_scale(const Q80Block* b) {
    if constexpr (Stream) return __half2float(__ldcs(&b->d));
    else return b->d;
}
template<bool Stream> __device__ __forceinline__ float small_q8_dot_s(const Q80Block* __restrict__ w,
                                                                    const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = q80_word<Stream>(w->qs, iqs + i);
        const int u = reinterpret_cast<const int*>(x->qs)[iqs + i];
        sumi = DP4A(v, u, sumi);
    }
    const float d0 = q80_scale<Stream>(w);
    const float d1 = __low2float(x->ds);
    return d0 * d1 * float(sumi);
}

__device__ __forceinline__ float small_q8_dot(const IQ4NLBlock* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    const int* q8 = reinterpret_cast<const int*>(x->qs) + iqs;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int2 v = iq4_table_lookup(load_int_b2(w->qs, iqs + i));
        sumi = DP4A(v.x, q8[i], sumi);
        sumi = DP4A(v.y, q8[i + 4], sumi);
    }
    const float d = __half2float(w->d) * __low2float(x->ds);
    return d * sumi;
}

// QI=4 for Q4_0/Q5_0/IQ4_NL and QI=8 for Q8_0. With VDR=2 this preserves
// the pinned 64/32-block iteration and 2048/1024-element small-K thresholds.
template<typename Weight, int Qi, bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_small_mmvq_kernel(const Weight* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 2 * WARPS * WARP / Qi;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 32;
    float tmp[ROWS] = {};
    for (int kbx = tid / (Qi / 2); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kqs = 2 * (tid % (Qi / 2));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += small_q8_dot(w + block, x + kbx, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}


// The Q8_0 one-column kernel: the same per-row arithmetic as native_small_mmvq_kernel, with the first weight blocks
// loaded before pdl_wait (weights are constant) and the dependents let in at the start, so the launch overlaps the
// previous kernel's tail. Plain launches run it unchanged. Stream: the weights are read cache-streaming.
// NCOLS > 1 (not SmallK): columns j read x + j * (n_in / 32) and write y + j * n_out, each weight block loaded once
// for all of them; each column's sums are the one-column kernel's in the same order, so it is BITWISE a one-column
// call on that column, like native_mmvq_multi_kernel's exact layout (which this replaces for Q8_0).
// The body takes the block's index `bx` (blockIdx.x in its own launch; a segment's own index in a segmented launch).
template<bool SmallK, bool Stream, int NCOLS>
__device__ __forceinline__ void small_q80_body(const Q80Block* __restrict__ w, const Q81Block* __restrict__ x,
                                               float* __restrict__ y, int n_in, int n_out, int bx) {
    static_assert(NCOLS == 1 || !SmallK, "columns take the one-row layout");
    constexpr int Qi = 8;
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 2 * WARPS * WARP / Qi;
    constexpr int NPRE = 3;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * bx;
    const int blocks_per_row = n_in / 32;
    const int x_stride = n_in / 32;
    const int kbx0 = tid / (Qi / 2);
    const int kqs = 2 * (tid % (Qi / 2));
    float d0[ROWS][NPRE];
    int v0[ROWS][NPRE], v1[ROWS][NPRE];
#pragma unroll
    for (int p = 0; p < NPRE; ++p) {
        const int kbx = kbx0 + p * BLOCKS_PER_ITER;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (kbx < blocks_per_row && row0 + i < n_out) {
                const Q80Block* b = w + std::size_t(row0 + i) * blocks_per_row + kbx;
                v0[i][p] = q80_word<Stream>(b->qs, kqs);
                v1[i][p] = q80_word<Stream>(b->qs, kqs + 1);
                d0[i][p] = q80_scale<Stream>(b);
            }
        }
    }
    pdl_launch_dependents();
    pdl_wait();
    float tmp[NCOLS][ROWS] = {};
#pragma unroll
    for (int p = 0; p < NPRE; ++p) {
        const int kbx = kbx0 + p * BLOCKS_PER_ITER;
        if (kbx < blocks_per_row) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const Q81Block* xj = x + std::size_t(j) * x_stride + kbx;
                const int* u = reinterpret_cast<const int*>(xj->qs);
                const float d1 = __low2float(xj->ds);
#pragma unroll
                for (int i = 0; i < ROWS; ++i) {
                    if (row0 + i < n_out) {
                        int sumi = 0;
                        sumi = DP4A(v0[i][p], u[kqs], sumi);
                        sumi = DP4A(v1[i][p], u[kqs + 1], sumi);
                        tmp[j][i] += d0[i][p] * d1 * float(sumi);
                    }
                }
            }
        }
    }
    for (int kbx = kbx0 + NPRE * BLOCKS_PER_ITER; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                if constexpr (NCOLS == 1) {
                    tmp[0][i] += small_q8_dot_s<Stream>(w + block, x + kbx, kqs);
                } else {
                    const int a0 = q80_word<Stream>(w[block].qs, kqs), a1 = q80_word<Stream>(w[block].qs, kqs + 1);
                    const float d = q80_scale<Stream>(w + block);
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) {
                        const Q81Block* xj = x + std::size_t(j) * x_stride + kbx;
                        const int* u = reinterpret_cast<const int*>(xj->qs);
                        int sumi = 0;
                        sumi = DP4A(a0, u[kqs], sumi);
                        sumi = DP4A(a1, u[kqs + 1], sumi);
                        tmp[j][i] += d * __low2float(xj->ds) * float(sumi);
                    }
                }
            }
        }
    }
    __shared__ float partial[WARPS - 1][NCOLS][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < WARPS - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

template<bool SmallK, bool Stream = false, int NCOLS = 1>
__launch_bounds__(WARPS * WARP, NCOLS > 1 ? 8 : 1)
__global__ void native_small_q80_kernel(const Q80Block* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    small_q80_body<SmallK, Stream, NCOLS>(w, x, y, n_in, n_out, int(blockIdx.x));
}

// A segmented launch: up to three row ranges of one matrix, each with its own input and output, the blocks of segment
// i after those of the segments before it. Each block runs as block (its index - the segment's first) of the segment's
// own launch, so every output is that launch's bits.
struct SegArgs {
    int end[3];               // a segment's last block + 1, cumulative
    int row0[3], n_out[3];    // its first row in the matrix and its rows
    const Q81Block* x[3];
    float* y[3];
};
struct SegPick {
    int bx, row0, n_out;
    const Q81Block* x;
    float* y;
};
__device__ __forceinline__ SegPick seg_pick(const SegArgs& a, int b) {
    const int i = b < a.end[0] ? 0 : b < a.end[1] ? 1 : 2;
    return {b - (i == 0 ? 0 : i == 1 ? a.end[0] : a.end[1]), i == 0 ? a.row0[0] : i == 1 ? a.row0[1] : a.row0[2],
            i == 0 ? a.n_out[0] : i == 1 ? a.n_out[1] : a.n_out[2], i == 0 ? a.x[0] : i == 1 ? a.x[1] : a.x[2],
            i == 0 ? a.y[0] : i == 1 ? a.y[1] : a.y[2]};
}

template<int NCOLS>
__launch_bounds__(WARPS * WARP, NCOLS > 1 ? 8 : 1)
__global__ void native_small_q80_seg_kernel(const Q80Block* __restrict__ w, SegArgs a, int n_in) {
    const SegPick p = seg_pick(a, int(blockIdx.x));
    small_q80_body<false, false, NCOLS>(w + std::size_t(p.row0) * (n_in / 32), p.x, p.y, n_in, p.n_out, p.bx);
}

// n_heads block-diagonal products in one launch: head h multiplies its own n_out rows by its own activation row.
// Each head's blocks run as its own native_small_q80_kernel launch would (SmallK included), so every output is that
// call's bits.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_small_q80_heads_kernel(const Q80Block* __restrict__ w, const Q81Block* __restrict__ x,
                                              float* __restrict__ y, int n_in, int n_out) {
    const std::size_t blocks = std::size_t(n_in / 32);
    const std::size_t h = std::size_t(blockIdx.y);
    small_q80_body<SmallK, false, 1>(w + h * std::size_t(n_out) * blocks, x + h * blocks, y + h * std::size_t(n_out),
                                     n_in, n_out, int(blockIdx.x));
}

// ============================ ncols = 2..8 (speculative verify, small batches) ============================
//
// One generic kernel for every format, parameterized by the format's iteration traits below, which are
// transcribed from the ncols = 1 kernels above (same thread-to-block mapping, same blocks per iteration, same
// small-K rule). Column j reads activation blocks x + j * (n_in / 32) and writes y + j * n_out. Each (column,
// row) value is accumulated over kbx in the same order, summed across warps in the same order and reduced with
// the same warp tree as the ncols = 1 kernel, so every column is BITWISE equal to a single-column call on that
// column (checked by mmvq_multi_parity). The ncols = 1 kernels are untouched.
constexpr int MAX_NCOLS = 8;

// Each format splits its dot product into `load` (everything that depends only on the weight block: codes,
// unpacked scales, block scale) and `apply` (the activation loads and the original *_impl expression). `load` runs
// once per (row, block) and `apply` once per column, so adding columns adds only activation work. `apply` calls
// the same impl functions, in the same order, with the same values as the ncols = 1 dot, which is what keeps
// every column bitwise equal to it.
struct Q5KTraits {
    using Block = Q5KBlock;
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * WARP / QI;
    __device__ static int kqs(int tid) { return VDR * (tid % (QI / VDR)); }
    struct W { int vl[2], vh[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ bq5, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
        r.vl[0] = ql[0];
        r.vl[1] = ql[4];
        r.vh[0] = qh[0] >> r.bq8_offset;
        r.vh[1] = qh[4] >> r.bq8_offset;
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq5->dm;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ bq8, int iqs) {
        int u[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + r.bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        return q5_q8_dot_impl(r.vl, r.vh, u, pack_scale_min(r.aux), r.dm, d8);
    }
};
struct Q4KTraits {
    using Block = Q4KBlock;
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * WARP / QI;
    __device__ static int kqs(int tid) { return VDR * (tid % (QI / VDR)); }
    struct W { int v[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ bq4, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq4->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        r.v[0] = ql[0];
        r.v[1] = ql[4];
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq4->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq4->dm;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ bq8, int iqs) {
        int u[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + r.bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        return q4_q8_dot_impl(r.v, u, pack_scale_min(r.aux), r.dm, d8);
    }
};
struct Q20Traits {
    using Block = Q20Block;
    static constexpr int DIV = 64, T = 2, KBY = 2, BPI = WARPS * WARP / 2;
    __device__ static int kqs(int tid) { return tid % 2; }
    struct W { int qx[4], qy[4]; float d2; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.d2 = w->d;
        const int16_t* qs = reinterpret_cast<const int16_t*>(w->qs) + iqs * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = qs[j];
            const int qe = __byte_perm(0x020100ff, 0x020100ff, q >> 0);
            const int qo = __byte_perm(0x020100ff, 0x020100ff, q >> 2);
            r.qx[j] = __byte_perm(qe, qo, 0x5140);
            r.qy[j] = __byte_perm(qe, qo, 0x7362);
        }
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        const Q81Block* chunk = x + iqs;
        const int* q8 = reinterpret_cast<const int*>(chunk->qs);
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = DP4A(q8[j * 2], r.qx[j], sumi);
            sumi = DP4A(q8[j * 2 + 1], r.qy[j], sumi);
        }
        const float d8 = __low2float(chunk->ds);
        return r.d2 * d8 * sumi;
    }
};
struct Q3KTraits {
    using Block = Q3KBlock;
    static constexpr int DIV = 256, T = 16, KBY = 8, BPI = WARPS * WARP / 16;
    __device__ static int kqs(int tid) { return tid % 16; }
    struct W { int vl, vh; float d; const uint8_t* scales; int scale_offset, bq8_offset; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 8);
        r.scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
        r.d = w->d;
        r.vl = load_int_b2(w->qs, iqs);
        r.vh = ~load_int_b2(w->hmask, iqs % 8) >> r.bq8_offset;
        r.scales = w->scales;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int u[4];
        float d8[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            u[i] = reinterpret_cast<const int*>(x[r.bq8_offset + i].qs)[iqs % 8];
            d8[i] = __low2float(x[r.bq8_offset + i].ds);
        }
        return q3_q8_dot_impl(r.vl, r.vh, u, r.scales, r.scale_offset, r.d, d8);
    }
};
struct Q6KTraits {
    using Block = Q6KBlock;
    static constexpr int DIV = 256, T = 32, KBY = 8, BPI = WARPS * WARP / 32;
    __device__ static int kqs(int tid) { return tid % 32; }
    struct W { int vl, vh; float d; const int8_t* scales; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int vh_shift = 2 * ((iqs % 16) / 8);
        r.vl = load_int_b2(w->ql, iqs);
        r.vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
        r.scales = w->scales + scale_offset;
        r.d = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int u[2];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            u[i] = reinterpret_cast<const int*>(x[r.bq8_offset + 2 * i].qs)[iqs % 8];
            d8[i] = __low2float(x[r.bq8_offset + 2 * i].ds);
        }
        return q6_q8_dot_impl(r.vl, r.vh, u, r.scales, r.d, d8);
    }
};
struct IQ4XSTraits {
    using Block = IQ4XSBlock;
    static constexpr int DIV = 256, T = 8, KBY = 8, BPI = 4 * WARPS * WARP / 32;
    __device__ static int kqs(int tid) { return 4 * (tid % 8); }
    struct W { int2 v[4]; int ls; float dw; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.v[j] = iq4_table_lookup(reinterpret_cast<const int*>(w->qs)[iqs + j]);
        r.ls = ((w->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0f) | (((w->scales_h >> (iqs / 2)) & 0x03) << 4);
        r.dw = __half2float(w->d);
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u0 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
            const int u1 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
            sumi = DP4A(r.v[j].x, u0, sumi);
            sumi = DP4A(r.v[j].y, u1, sumi);
        }
        sumi *= r.ls - 32;
        const float d = r.dw * __low2float(x[iqs / 4].ds);
        return d * sumi;
    }
};
// The four 32-element formats: `load` keeps the block pointer (their decode is a few integer ops) and `apply` is
// the unchanged small_q8_dot. Their per-column cost is small; the win above is for the K and IQ formats.
template<typename Weight, int Qi>
struct SmallTraits {
    using Block = Weight;
    static constexpr int DIV = 32, T = Qi / 2, KBY = 1, BPI = 2 * WARPS * WARP / Qi;
    __device__ static int kqs(int tid) { return 2 * (tid % (Qi / 2)); }
    struct W { const Weight* w; };
    __device__ static W load(const Block* __restrict__ w, int) { return W{w}; }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int k) { return small_q8_dot(r.w, x, k); }
};

// NW warps per block and ROWS rows per block. The EXACT layout (NW = 4, ROWS = 1, or 4 for small K) is the
// ncols = 1 layout and keeps every column bitwise equal to a single-column call. The UPSTREAM layout is
// llama.cpp's generic multi-column table (ncols 2-4: 4 warps; 5-8: 2 warps; always 2 rows per block): faster,
// equal to ncols = 1 only to float rounding (the cross-warp reduction groups partial sums differently).
bool g_multi_exact = true;   // the upstream layout is not the default

template<typename F, int NCOLS, int NW, int ROWS>
__device__ __forceinline__ void mmvq_multi_body(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                                float* __restrict__ y, int n_in, int n_out, int bx) {
    constexpr int BPI = F::BPI * NW / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * bx;
    const int blocks_per_row = n_in / F::DIV;
    pdl_wait();
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[NCOLS][ROWS] = {};
    for (int kbx = tid / F::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * F::KBY;
        const int kqs = F::kqs(tid);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename F::W wv = F::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < NCOLS; ++j)                         // then per column
                    tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[NW - 1 > 0 ? NW - 1 : 1][NCOLS][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < NW - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

template<typename F, int NCOLS, int NW, int ROWS>
__launch_bounds__(NW * WARP, (ROWS <= 2 ? 4 : 1))
__global__ void native_mmvq_multi_kernel(const typename F::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    mmvq_multi_body<F, NCOLS, NW, ROWS>(w, x, y, n_in, n_out, int(blockIdx.x));
}

// Tiles of MAX_NCOLS columns side by side (blockIdx.y: tile): each tile is native_mmvq_multi_kernel's exact layout on
// its columns, so every column keeps a single-column call's bits; ROWS rows a block read each column once per block.
template<typename F, int ROWS>
__launch_bounds__(WARPS * WARP, (ROWS <= 2 ? 4 : 1))
__global__ void native_mmvq_tiles_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    const std::size_t tile = blockIdx.y;
    mmvq_multi_body<F, MAX_NCOLS, WARPS, ROWS>(w, x + tile * MAX_NCOLS * (n_in / Q8K), y + tile * MAX_NCOLS * n_out,
                                               n_in, n_out, int(blockIdx.x));
}

template<typename F, int NCOLS>
__launch_bounds__(WARPS * WARP, 4)   // native_mmvq_multi_kernel's bound at one row a block
__global__ void native_mmvq_multi_seg_kernel(const typename F::Block* __restrict__ w, SegArgs a, int n_in) {
    const SegPick p = seg_pick(a, int(blockIdx.x));
    mmvq_multi_body<F, NCOLS, WARPS, 1>(w + std::size_t(p.row0) * (n_in / F::DIV), p.x, p.y, n_in, p.n_out, p.bx);
}

// ---------------------------------------------------------------- Q6_K columns on short rows (exact layout)
// With few blocks per row the exact layout's one-row block does little work per launch slot and its threads reload the
// columns' q8_1 words for every row.  Here a block stages the columns once, per lane as {u0, u1, d8_0, d8_1} (the words
// and scales Q6KTraits::apply reads), and each warp walks whole rows.  Lane L adds the blocks kbx = w + 4 i of each
// reference warp w at iqs L in ascending kbx (that warp's sum), then the four sums in warp order (the partial[] fold),
// then warp_sum: the exact layout's order, so every column is bitwise a single-column call's.
constexpr int kStagedWarps = 8;
constexpr int kStagedMaxBlocks = 8;   // blocks of 256 per row that take it
constexpr int kStagedRowsPerSm = 16;  // and the fewest rows per SM
constexpr int kStagedRowsPerWarp = 2;

// A lane's words of one Q6_K block (Q6KTraits::load's, scales read too), so a warp's rows can be read before their dots.
struct Q6Words {
    int vl, vh, sc[2];
    float d;
};
__device__ __forceinline__ Q6Words q6_words(const Q6KBlock* __restrict__ b, int lane) {
    const Q6KTraits::W r = Q6KTraits::load(b, lane);
    return {r.vl, r.vh, {r.scales[0], r.scales[4]}, r.d};
}

// Stage: block `block` of `n_blocks` stages the columns in `xs` and its warps take rows block * kStagedWarps + warp,
// then n_blocks * kStagedWarps further on, kStagedRowsPerWarp of them at a time: all their NB blocks' words are read
// before the first dot, and each row's sums are the ones above in the same order.
template<int NCOLS, int NB>
__device__ __forceinline__ void q6_k_staged_rows(const Q6KBlock* __restrict__ w, const Q81Block* __restrict__ x,
                                                 float* __restrict__ y, int n_out, float4* xs, int block,
                                                 int n_blocks) {
    const int lane = int(threadIdx.x), warp = int(threadIdx.y);
    const int x_stride = NB * 256 / Q8K;
    for (int i = warp * WARP + lane; i < NB * NCOLS * WARP; i += kStagedWarps * WARP) {
        const int L = i % WARP, j = (i / WARP) % NCOLS, kbx = i / (WARP * NCOLS);
        const Q81Block* xb = x + std::size_t(j) * x_stride + kbx * 8 + 4 * (L / 16) + (L % 16) / 8;
        xs[i] = make_float4(__int_as_float(reinterpret_cast<const int*>(xb[0].qs)[L % 8]),
                            __int_as_float(reinterpret_cast<const int*>(xb[2].qs)[L % 8]), __low2float(xb[0].ds),
                            __low2float(xb[2].ds));
    }
    __syncthreads();
    const int step = n_blocks * kStagedWarps;
    for (int row0 = block * kStagedWarps + warp; row0 < n_out; row0 += kStagedRowsPerWarp * step) {
        Q6Words wv[kStagedRowsPerWarp][NB];
#pragma unroll
        for (int r = 0; r < kStagedRowsPerWarp; ++r) {
            const Q6KBlock* wr = w + std::size_t(min(row0 + r * step, n_out - 1)) * NB;
#pragma unroll
            for (int kbx = 0; kbx < NB; ++kbx) wv[r][kbx] = q6_words(wr + kbx, lane);
        }
#pragma unroll
        for (int r = 0; r < kStagedRowsPerWarp; ++r) {
            const int row = row0 + r * step;
            if (row >= n_out) break;
            float acc[NCOLS][4];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j)
#pragma unroll
                for (int v = 0; v < 4; ++v) acc[j][v] = 0.0f;
#pragma unroll
            for (int kbx = 0; kbx < NB; ++kbx) {
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const float4 xv = xs[(kbx * NCOLS + j) * WARP + lane];
                    const int u[2] = {__float_as_int(xv.x), __float_as_int(xv.y)};
                    const float d8[2] = {xv.z, xv.w};
                    acc[j][kbx % 4] += q6_q8_dot_sc(wv[r][kbx].vl, wv[r][kbx].vh, u, wv[r][kbx].sc, wv[r][kbx].d, d8);
                }
            }
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                float t = acc[j][0];
#pragma unroll
                for (int v = 1; v < 4; ++v) t += acc[j][v];
                t = warp_sum(t);
                if (lane == 0) y[std::size_t(j) * n_out + row] = t;
            }
        }
    }
}

template<int NCOLS, int NB>
__launch_bounds__(kStagedWarps * WARP)
__global__ void native_q6_k_staged_kernel(const Q6KBlock* __restrict__ w, const Q81Block* __restrict__ x,
                                          float* __restrict__ y, int n_out) {
    __shared__ float4 xs[NB * NCOLS * WARP];
    pdl_wait();
    q6_k_staged_rows<NCOLS, NB>(w, x, y, n_out, xs, int(blockIdx.x), int(gridDim.x));
}

// The device's SM count, per device.
int device_sms() {
    static std::atomic<int> known[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    int v = known[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            v = sms;
        } else {
            (void) cudaGetLastError();
            v = -1;
        }
        known[dev].store(v, std::memory_order_release);
    }
    return v > 0 ? v : 0;
}

// Rows shorter than kStagedMaxBlocks blocks, at least kStagedRowsPerSm per SM. Each warp takes kStagedRowsPerWarp rows:
// the staging is shared by enough rows, and the blocks still end often enough for the kernels of the head's other
// branches (a cluster launch needs several free slots at once) to start beside it.
template<int NCOLS>
bool launch_q6_k_staged(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, cudaStream_t s) {
    const int sms = device_sms();
    if (n_in / 256 >= kStagedMaxBlocks || sms == 0 || n_out < kStagedRowsPerSm * sms) return false;
    constexpr int kRowsPerBlock = kStagedWarps * kStagedRowsPerWarp;
    const dim3 grid(unsigned((n_out + kRowsPerBlock - 1) / kRowsPerBlock)), threads(WARP, kStagedWarps);
    const auto* w = static_cast<const Q6KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    switch (n_in / 256) {
    case 1: launch_pdl(native_q6_k_staged_kernel<NCOLS, 1>, grid, threads, 0, s, w, x, y, n_out); return true;
    case 2: launch_pdl(native_q6_k_staged_kernel<NCOLS, 2>, grid, threads, 0, s, w, x, y, n_out); return true;
    case 3: launch_pdl(native_q6_k_staged_kernel<NCOLS, 3>, grid, threads, 0, s, w, x, y, n_out); return true;
    case 4: launch_pdl(native_q6_k_staged_kernel<NCOLS, 4>, grid, threads, 0, s, w, x, y, n_out); return true;
    case 5: launch_pdl(native_q6_k_staged_kernel<NCOLS, 5>, grid, threads, 0, s, w, x, y, n_out); return true;
    case 6: launch_pdl(native_q6_k_staged_kernel<NCOLS, 6>, grid, threads, 0, s, w, x, y, n_out); return true;
    case 7: launch_pdl(native_q6_k_staged_kernel<NCOLS, 7>, grid, threads, 0, s, w, x, y, n_out); return true;
    default: return false;
    }
}

bool launch_q80_mma(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, cudaStream_t s);

template<typename F, int NCOLS>
void launch_multi_n(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, cudaStream_t s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    if (!g_multi_exact) {
        constexpr int NW = NCOLS <= 4 ? 4 : 2;
        const unsigned blocks = unsigned((std::size_t(n_out) + 1) / 2);
        launch_pdl(native_mmvq_multi_kernel<F, NCOLS, NW, 2>, dim3(blocks), dim3(WARP, NW), 0, s, w, x, y, n_in, n_out);
        return;
    }
    if constexpr (std::is_same_v<F, Q6KTraits>) {
        if (launch_q6_k_staged<NCOLS>(weights, x_q8_1, y, n_in, n_out, s)) return;
    }
    const dim3 threads(WARP, WARPS);
    // Q8_0 at 2-3 columns in the one-row layout: the weights loaded before the wait, as at one column (4+ columns
    // measured slower: the preloaded words cost occupancy where the activation loads bind)
    if constexpr (std::is_same_v<F, SmallTraits<Q80Block, 8>> && NCOLS <= 3) {
        if (n_in / F::DIV >= F::BPI) {
            launch_pdl(native_small_q80_kernel<false, false, NCOLS>, dim3(unsigned(n_out)), threads, 0, s, w, x, y, n_in,
                       n_out);
            return;
        }
    }
    if constexpr (std::is_same_v<F, SmallTraits<Q80Block, 8>> && NCOLS >= 4) {
        if (n_in / F::DIV >= F::BPI && launch_q80_mma(weights, x_q8_1, y, n_in, n_out, NCOLS, s)) return;
    }
    if (n_in / F::DIV < F::BPI) {
        constexpr int ROWS = 2;
        const unsigned blocks = unsigned((std::size_t(n_out) + ROWS - 1) / ROWS);
        launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, ROWS>, dim3(blocks), threads, 0, s, w, x, y, n_in, n_out);
    } else {
        launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, 1>, dim3(unsigned(n_out)), threads, 0, s, w, x, y, n_in,
                   n_out);
    }
}

template<typename F>
void launch_multi(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                  void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 2: launch_multi_n<F, 2>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 3: launch_multi_n<F, 3>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 4: launch_multi_n<F, 4>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 5: launch_multi_n<F, 5>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 6: launch_multi_n<F, 6>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 7: launch_multi_n<F, 7>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 8: launch_multi_n<F, 8>(weights, x_q8_1, y, n_in, n_out, s); break;
        default: throw std::invalid_argument("native MMVQ multi-column launch requires 2 <= ncols <= 8");
    }
}

// ---------------------------------------------------------------- IQ4_XS columns on int8 tensor cores (MMVQ_MMA)
// For a 32-value sub-block the integer dot of a weight row and a column's q8_1 block is exact in int32 whichever
// instruction computes it, so mma.sync m16n8k32 s8 takes it for 16 rows x 8 columns at once (A: the codebook values,
// B: the q8_1 codes, C = 0).  The rest is IQ4XSTraits::apply's arithmetic on that integer, and the float terms are
// summed in the exact layout's order (native_mmvq_multi_kernel, NW = 4): thread tid = 32 y + L adds the sub-blocks
// k = 8 kbx + s with k % 128 == tid in ascending k, warp 0 adds the other warps' sums in warp order, and warp_sum's
// butterfly (16, 8, 4, 2, 1) adds the lanes.  Here warp w takes sub-block s = w of every block, i.e. the lanes
// L = 8 m + w (m = kbx % 4) of the four reference warps y = kbx % 16 / 4.  It walks the blocks chain by chain
// (c = kbx % 16 ascending, kbx ascending within a chain), so each chain is one reference thread's sum; it folds chain
// c = 4 y + m into v[m] in reference-warp order and does the butterfly's first two steps (m ^ 2, then m ^ 1); the
// block does the last three (w ^ 4, w ^ 2, w ^ 1).  So every column is BITWISE the exact layout's, and with it a
// single-column call's (mmvq_multi_parity checks it).
//
// A block owns 16 MT consecutive rows.  Block kbx of those rows (136 bytes each) and the columns' eight q8_1 blocks
// at kbx are one ring slot, cp.async'd STAGES - 1 slots ahead in the same chain order.
constexpr int kMvRowBytes = 144;   // a staged row: the 136-byte block, padded so the A loads hit 32 banks
constexpr int kMvColWords = 76;    // a staged column: eight 9-word q8_1 blocks, padded so the B loads do too
template<int MT> struct MvCfg {
    static constexpr int R = 16 * MT;                                    // rows per block
    static constexpr int STAGES = MT == 1 ? 8 : 6;
    static constexpr int WBYTES = R * kMvRowBytes;                       // weight bytes of a slot
    static constexpr int SLOT = WBYTES + MAX_NCOLS * kMvColWords * 4;
    static constexpr int SMEM = STAGES * SLOT;
};
static_assert(sizeof(IQ4XSBlock) == 136 && sizeof(Q81Block) == 36, "the blocks this stages");
static_assert(MvCfg<1>::SMEM <= 48 * 1024 && MvCfg<2>::SMEM <= 48 * 1024, "static shared memory");
static_assert(MAX_NCOLS * MvCfg<2>::R * 9 * 4 <= MvCfg<2>::SMEM && MAX_NCOLS * MvCfg<1>::R * 9 * 4 <= MvCfg<1>::SMEM,
              "the partial sums reuse the ring");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template<int N> __device__ __forceinline__ void mv_cp(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src), "n"(N) : "memory");
}
__device__ __forceinline__ void mv_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template<int N> __device__ __forceinline__ void mv_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
// d = A (16 x 32 s8, row) * B (32 x 8 s8, col), C = 0: the exact int32 dots
__device__ __forceinline__ void mv_mma(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}
// iq4_table_lookup's CUDA lookup with the codebook words in registers: the same int8 values
__device__ __forceinline__ int2 mv_iq4_lookup(uint32_t q4, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    const uint32_t sel = 0x32103210 | ((q4 & 0x88888888) >> 1);
    const uint32_t r0 = __byte_perm(__byte_perm(t0, t1, q4), __byte_perm(t2, t3, q4), sel);
    const uint32_t r1 = __byte_perm(__byte_perm(t0, t1, q4 >> 16), __byte_perm(t2, t3, q4 >> 16), sel >> 16);
    return make_int2(__byte_perm(r0, r1, 0x6420), __byte_perm(r0, r1, 0x7531));
}
// The next block in chain order: kbx + 16 in the same chain, else the next chain's first.
__device__ __forceinline__ int mv_next(int kbx, int nb) { return kbx + 16 < nb ? kbx + 16 : (kbx & 15) + 1; }

// One slot for warp w (sub-block w): MT mma tiles, each term added to acc[mt][q] as IQ4XSTraits::apply computes it.
// C fragment q: row 16 mt + g (q < 2) or + 8, column 2 t + (q & 1).
template<int MT>
__device__ __forceinline__ void mv_slot(float (&acc)[MT][4], const uint8_t* slot, int ncols, int w, int g, int t,
                                        uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    const uint32_t* sx = reinterpret_cast<const uint32_t*>(slot + MvCfg<MT>::WBYTES);
    uint32_t b0 = 0, b1 = 0;
    if (g < ncols) {
        const uint32_t* xp = sx + g * kMvColWords + 9 * w;
        b0 = xp[1 + t];
        b1 = xp[5 + t];
    }
    const float d8a = 2 * t < ncols ? __low2float(*reinterpret_cast<const half2*>(sx + (2 * t) * kMvColWords + 9 * w))
                                    : 0.0f;
    const float d8b = 2 * t + 1 < ncols
                          ? __low2float(*reinterpret_cast<const half2*>(sx + (2 * t + 1) * kMvColWords + 9 * w))
                          : 0.0f;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        uint32_t a[4];
        int ls[2];
        float dw[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            // the row's d | scales_h << 16, its scales_l, and qs word 4 w + t (values 4t.. low, 16+4t.. high)
            const uint32_t* wr = reinterpret_cast<const uint32_t*>(slot + (16 * mt + 8 * h + g) * kMvRowBytes);
            const uint32_t h0 = wr[0], h1 = wr[1];
            const int2 v = mv_iq4_lookup(wr[2 + 4 * w + t], t0, t1, t2, t3);
            a[h] = (uint32_t) v.x;
            a[2 + h] = (uint32_t) v.y;
            ls[h] = (int) (((h1 >> (4 * w)) & 0x0f) | (((h0 >> (16 + 2 * w)) & 0x03) << 4));
            dw[h] = __half2float(__ushort_as_half((unsigned short) (h0 & 0xffffu)));
        }
        int si[4];
        mv_mma(si, a, b0, b1);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            int sumi = si[q];
            sumi *= ls[q >> 1] - 32;
            const float d = dw[q >> 1] * ((q & 1) ? d8b : d8a);
            acc[mt][q] += d * sumi;
        }
    }
}
#endif

template<int MT>
__global__ void __launch_bounds__(256, 2) native_iq4_xs_mma_kernel(const IQ4XSBlock* __restrict__ w,
                                                                const Q81Block* __restrict__ x, float* __restrict__ y,
                                                                int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using C = MvCfg<MT>;
    __shared__ __align__(16) uint8_t s_mv[C::SMEM];
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.x * C::R;
    const int nb = n_in / 256;
    const size_t row_bytes = (size_t) nb * 136;
    const size_t col_bytes = (size_t) nb * 8 * 36;   // q8_1 bytes of an activation column
    const uint8_t* wb = reinterpret_cast<const uint8_t*>(w);
    const uint8_t* xb = reinterpret_cast<const uint8_t*>(x);
    const bool w8 = (reinterpret_cast<std::uintptr_t>(wb) & 7) == 0;    // then so is every weight block
    const bool x16 = (reinterpret_cast<std::uintptr_t>(xb) & 15) == 0;  // then so is every run of 8 q8_1 blocks
    const int last = n_out - 1;   // rows past n_out stage a valid row, never stored
    auto issue_w = [&](int kbx, int sl) {
        uint8_t* d = s_mv + sl * C::SLOT;
        const uint8_t* src = wb + (size_t) kbx * 136;
        if (w8) {
            for (int q = tid; q < C::R * 17; q += 256) {
                const int rr = q / 17, wq = q - rr * 17;
                mv_cp<8>(d + rr * kMvRowBytes + 8 * wq, src + (size_t) min(row0 + rr, last) * row_bytes + 8 * wq);
            }
        } else {
            for (int q = tid; q < C::R * 34; q += 256) {
                const int rr = q / 34, wq = q - rr * 34;
                mv_cp<4>(d + rr * kMvRowBytes + 4 * wq, src + (size_t) min(row0 + rr, last) * row_bytes + 4 * wq);
            }
        }
    };
    auto issue_x = [&](int kbx, int sl) {
        uint8_t* d = s_mv + sl * C::SLOT + C::WBYTES;
        const uint8_t* src = xb + (size_t) kbx * 288;
        if (x16) {
            for (int q = tid; q < ncols * 18; q += 256) {
                const int cc = q / 18, wq = q - cc * 18;
                mv_cp<16>(d + cc * (kMvColWords * 4) + 16 * wq, src + cc * col_bytes + 16 * wq);
            }
        } else {
            for (int q = tid; q < ncols * 72; q += 256) {
                const int cc = q / 72, wq = q - cc * 72;
                mv_cp<4>(d + cc * (kMvColWords * 4) + 4 * wq, src + cc * col_bytes + 4 * wq);
            }
        }
    };
    // weights (constant) before pdl_wait, activations after it; group 0 holds all of the first weights
    int kb = 0;
#pragma unroll
    for (int p = 0; p < C::STAGES - 1; ++p) {
        if (p < nb) issue_w(kb, p);
        kb = mv_next(kb, nb);
    }
    pdl_wait();
    kb = 0;
#pragma unroll
    for (int p = 0; p < C::STAGES - 1; ++p) {
        if (p < nb) issue_x(kb, p);
        kb = mv_next(kb, nb);
        mv_commit();
    }
    const uint32_t* tbl = reinterpret_cast<const uint32_t*>(iq4nl_values);
    const uint32_t t0 = tbl[0], t1 = tbl[1], t2 = tbl[2], t3 = tbl[3];
    int i = 0;   // slots consumed; kb is the block of slot i + STAGES - 1
    // chain c (one reference thread's sum): its blocks c, c + 16, ... in turn, from 0
    auto chain = [&](int c, float (&acc)[MT][4]) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[mt][q] = 0.0f;
        for (int kbx = c; kbx < nb; kbx += 16) {
            mv_wait<C::STAGES - 2>();   // slot i is here (this thread's copies) ...
            __syncthreads();            // ... and everyone's; slot (i - 1) % STAGES is free again
            if (i + C::STAGES - 1 < nb) {
                const int sl = (i + C::STAGES - 1) % C::STAGES;
                issue_w(kb, sl);
                issue_x(kb, sl);
                kb = mv_next(kb, nb);
            }
            mv_commit();
            mv_slot<MT>(acc, s_mv + (i % C::STAGES) * C::SLOT, ncols, wp, g, t, t0, t1, t2, t3);
            ++i;
        }
    };
    float v[MT][4][4];   // [mt][m][q]: lane L = 8 m + wp's sum over the reference warps
#pragma unroll
    for (int m = 0; m < 4; ++m) {   // reference warp 0: the sum starts as its chain
        float acc[MT][4];
        chain(m, acc);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) v[mt][m][q] = acc[mt][q];
    }
    for (int y4 = 1; y4 < 4; ++y4) {   // reference warps 1..3 in order
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            float acc[MT][4];
            chain(4 * y4 + m, acc);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int q = 0; q < 4; ++q) v[mt][m][q] = v[mt][m][q] + acc[mt][q];
        }
    }
    mv_wait<0>();
    __syncthreads();
    float* s_part = reinterpret_cast<float*>(s_mv);   // [column][row][9]: warp w's sum at w
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int q = 0; q < 4; ++q) {   // the butterfly's steps 16 (m ^ 2) and 8 (m ^ 1)
            const int row = 16 * mt + 8 * (q >> 1) + g, col = 2 * t + (q & 1);
            const float a0 = v[mt][0][q] + v[mt][2][q];
            const float a1 = v[mt][1][q] + v[mt][3][q];
            s_part[(col * C::R + row) * 9 + wp] = a0 + a1;
        }
    __syncthreads();
    {   // steps 4, 2 and 1: lanes w and w + 4, then 0..1 and 2..3, then 0 and 1
        const int row = tid % C::R, col = tid / C::R;
        if (col < ncols && row0 + row < n_out) {
            const float* p = s_part + (col * C::R + row) * 9;
            const float c0 = p[0] + p[4], c1 = p[1] + p[5], c2 = p[2] + p[6], c3 = p[3] + p[7];
            const float d0 = c0 + c2, d1 = c1 + c3;
            y[(size_t) col * n_out + row0 + row] = d0 + d1;
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();   // the host launches it only where device code for int8 MMA was built
#endif
}

// ncols > 1 IQ4_XS in exact mode on native_iq4_xs_mma_kernel where the device runs it (the same bits);
// native_mmvq_set_mma turns it on for tests.
bool g_mmvq_mma = false;
// the fewest columns that take it (one more where the projection narrows its input)
int g_mmvq_mma_min_t = 4;
std::atomic<long> g_mmvq_mma_launches{0};
// The current device's SM count if it runs native_iq4_xs_mma_kernel (int8 MMA, with
// device code for it in this build), else 0; per device
int mmvq_mma_sms() {
    static std::atomic<int> known[64];   // 0 unknown, -1 no, else the SM count
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    int v = known[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int major = 0, sms = 0;
        cudaFuncAttributes f1{}, f2{};
        const bool q = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                       cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                       cudaFuncGetAttributes(&f1, native_iq4_xs_mma_kernel<1>) == cudaSuccess &&
                       cudaFuncGetAttributes(&f2, native_iq4_xs_mma_kernel<2>) == cudaSuccess;
        if (!q) (void) cudaGetLastError();
        v = q && major >= 8 && f1.ptxVersion >= 80 && f2.ptxVersion >= 80 && sms > 0
                ? sms : -1;
        known[dev].store(v, std::memory_order_release);
    }
    return v > 0 ? v : 0;
}
// 32 rows per block while that still gives every SM a block, else 16
void launch_iq4_xs_mma(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, int sms,
                       cudaStream_t s) {
    const auto* w = static_cast<const IQ4XSBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    if ((n_out + 31) / 32 >= sms)
        launch_pdl(native_iq4_xs_mma_kernel<2>, dim3(unsigned((n_out + 31) / 32)), dim3(256), 0, s, w, x, y, n_in,
                   n_out, ncols);
    else
        launch_pdl(native_iq4_xs_mma_kernel<1>, dim3(unsigned((n_out + 15) / 16)), dim3(256), 0, s, w, x, y, n_in,
                   n_out, ncols);
    g_mmvq_mma_launches.fetch_add(1, std::memory_order_relaxed);
}

// ---------------------------------------------------------------- Q8_0 columns on int8 tensor cores
// The one-row exact layout (native_small_q80_kernel, 4 warps, 32 blocks an iteration) has thread tid = 32 y + L add, in
// ascending kbx, the terms d_w * d_x * float(sumi) of the blocks kbx = tid / 4 (mod 32) at the 8 values 8 (tid % 4)..,
// then warp 0 adds warps 1, 2, 3 in order, then warp_sum's butterfly.  Each 8-value integer dot is exact whichever
// instruction computes it, so mma.sync m16n8k32 s8 computes it for 16 rows x 8 columns with A masked to the 8 values
// (four mmas a block).  Here warp w takes the chains c = kbx % 32 with c % 8 == w, i.e. reference lanes L = 4 w + grp of
// the four reference warps y = c / 8; it adds a chain's terms in ascending kbx exactly as the reference thread does,
// folds the four y in order, and the block replays the butterfly over L for every (row, column).  So every column is
// BITWISE a one-column call's (mmvq_multi_parity checks it).  A block owns 16 rows; the first chain's weights are read
// before pdl_wait.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void qm_mma(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                       uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}
__device__ __forceinline__ void qm_copy16(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src)
                 : "memory");
}
__device__ __forceinline__ void qm_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template<int N> __device__ __forceinline__ void qm_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
#endif
struct QmA { int a0, a1, a2, a3; float da, db; };   // rows g and g + 8: ints t and 4 + t of a block, and the scales

__device__ __forceinline__ void q80_mma_body(const Q80Block* __restrict__ w, const Q81Block* __restrict__ x,
                                             float* __restrict__ y, int n_in, int n_out, int ncols, int bx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NS = 3;            // 2 stages in flight + 1 free slot -> 1 __syncthreads() per 16-block step
    constexpr int kInFlight = 2;
    constexpr int kRowStride = 560;  // 16 Q80Blocks = 544 B (17 * 32B sectors), +16B pad -> 140 words (0 bank conflicts)
    __shared__ union {
        float part[8 * 16 * 33];
        alignas(16) uint8_t w[NS][16][kRowStride];
    } smem;
    const int tid = int(threadIdx.x);
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int row0 = bx * 16, nb = n_in / 32;
    const int np0 = (nb + 31) / 32, np1 = (nb + 15) / 32;
    const int total_steps = np0 + np1;
    auto step_k0 = [&](int s) -> int { return s < np0 ? 32 * s : 16 + 32 * (s - np0); };
    const int r1 = tid >> 4, c1 = tid & 15;
    const uint8_t* p1 = reinterpret_cast<const uint8_t*>(w + (size_t) min(row0 + r1, n_out - 1) * nb) + c1 * 16;
    const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(w) & 15u) == 0u) && ((nb & 7) == 0);
    auto request = [&](int k0, int slot) {
        if (aligned16 && k0 + 16 <= nb) {
            const size_t boff = (size_t) k0 * sizeof(Q80Block);
            qm_copy16(&smem.w[slot][r1][c1 * 16], p1 + boff);
            qm_copy16(&smem.w[slot][r1][256 + c1 * 16], p1 + boff + 256);
            if (c1 < 2) qm_copy16(&smem.w[slot][r1][512 + c1 * 16], p1 + boff + 512);
        } else {
            const int rem = min(16, nb - k0);
            const int n16 = rem * (int) (sizeof(Q80Block) / 2);
            const uint16_t* src = reinterpret_cast<const uint16_t*>(p1 - c1 * 16 + (size_t) k0 * sizeof(Q80Block));
            uint16_t* dst = reinterpret_cast<uint16_t*>(smem.w[slot][r1]);
            for (int i = c1; i < n16; i += 16) dst[i] = src[i];
        }
    };
    auto load_smem = [&](int slot, int half_blk) {
        const int off = (half_blk * 8 + wp) * (int) sizeof(Q80Block);
        const uint8_t* pa = smem.w[slot][g] + off;
        const uint8_t* pb = smem.w[slot][g + 8] + off;
        QmA r;
        r.a0 = load_int_b2(reinterpret_cast<const int8_t*>(pa + 2), t);
        r.a2 = load_int_b2(reinterpret_cast<const int8_t*>(pa + 2), 4 + t);
        r.a1 = load_int_b2(reinterpret_cast<const int8_t*>(pb + 2), t);
        r.a3 = load_int_b2(reinterpret_cast<const int8_t*>(pb + 2), 4 + t);
        r.da = __half2float(*reinterpret_cast<const half*>(pa));
        r.db = __half2float(*reinterpret_cast<const half*>(pb));
        return r;
    };
    for (int s = 0; s < kInFlight; ++s) {
        if (s < total_steps) request(step_k0(s), s);
        qm_commit();
    }
    pdl_launch_dependents();
    pdl_wait();
    const int xoff_g = min(g, ncols - 1) * nb;
    const int xoff_c0 = min(2 * t, ncols - 1) * nb;
    const int xoff_c1 = min(2 * t + 1, ncols - 1) * nb;
    float v[4][4];
    // grp 0: k 0-7 (ints 0, 1: lanes t < 2, a0 a1); 1: k 8-15 (t >= 2, a0 a1); 2: k 16-23 (t < 2, a2 a3); 3: t >= 2, a2 a3
    const bool lo = t < 2;
    auto block = [&](const QmA& A, int kbx, float (&acc)[4][4]) {
        const Q81Block& xgb = x[xoff_g + kbx];
        const uint32_t b0 = g < ncols ? (uint32_t) reinterpret_cast<const int*>(xgb.qs)[t] : 0u;
        const uint32_t b1 = g < ncols ? (uint32_t) reinterpret_cast<const int*>(xgb.qs)[4 + t] : 0u;
        const float dx0 = __low2float(x[xoff_c0 + kbx].ds), dx1 = __low2float(x[xoff_c1 + kbx].ds);
#pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            const bool mine = (grp & 1) ? !lo : lo, hi = grp >= 2;
            const uint32_t m0 = mine && !hi ? (uint32_t) A.a0 : 0u, m1 = mine && !hi ? (uint32_t) A.a1 : 0u;
            const uint32_t m2 = mine && hi ? (uint32_t) A.a2 : 0u, m3 = mine && hi ? (uint32_t) A.a3 : 0u;
            int si[4];
            qm_mma(si, m0, m1, m2, m3, b0, b1);
            acc[grp][0] += A.da * dx0 * float(si[0]);
            acc[grp][1] += A.da * dx1 * float(si[1]);
            acc[grp][2] += A.db * dx0 * float(si[2]);
            acc[grp][3] += A.db * dx1 * float(si[3]);
        }
    };
    int st = 0, slot_r = 0, slot_w = 2;
#pragma unroll 1
    for (int pp = 0; pp < 2; ++pp) {   // pp=0: chains (0,1); pp=1: chains (2,3)
        float acc0[4][4], acc1[4][4];
#pragma unroll
        for (int a = 0; a < 4; ++a)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                acc0[a][q] = 0.0f;
                acc1[a][q] = 0.0f;
            }
        for (int k0 = 16 * pp; k0 < nb; k0 += 32, ++st) {
            qm_wait<kInFlight - 1>();
            __syncthreads();
            if (st + kInFlight < total_steps) request(step_k0(st + kInFlight), slot_w);
            qm_commit();
            const int kbx0 = k0 + wp;
            if (kbx0 < nb) block(load_smem(slot_r, 0), kbx0, acc0);
            const int kbx1 = k0 + 8 + wp;
            if (kbx1 < nb) block(load_smem(slot_r, 1), kbx1, acc1);
            slot_w = slot_r;
            slot_r = (slot_r == 2) ? 0 : slot_r + 1;
        }
#pragma unroll
        for (int a = 0; a < 4; ++a)
#pragma unroll
            for (int q = 0; q < 4; ++q)
                v[a][q] = pp == 0 ? __fadd_rn(acc0[a][q], acc1[a][q])
                                  : __fadd_rn(__fadd_rn(v[a][q], acc0[a][q]), acc1[a][q]);
    }
    qm_wait<0>();
    __syncthreads();
    // lane L = 4 wp + grp's sums, [column][row][L]
#pragma unroll
    for (int grp = 0; grp < 4; ++grp)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int row = g + 8 * (q >> 1), col = 2 * t + (q & 1);
            smem.part[(col * 16 + row) * 33 + 4 * wp + grp] = v[grp][q];
        }
    __syncthreads();
    if (tid < 16 * ncols) {   // warp_sum's butterfly (16, 8, 4, 2, 1) as lane 0 sees it
        const int row = tid % 16, col = tid / 16;
        const float* p = smem.part + (col * 16 + row) * 33;
        float r16[16], r8[8], r4[4];
#pragma unroll
        for (int L = 0; L < 16; ++L) r16[L] = p[L] + p[L + 16];
#pragma unroll
        for (int L = 0; L < 8; ++L) r8[L] = r16[L] + r16[L + 8];
#pragma unroll
        for (int L = 0; L < 4; ++L) r4[L] = r8[L] + r8[L + 4];
        const float r2a = r4[0] + r4[2], r2b = r4[1] + r4[3];
        if (row0 + row < n_out) y[(size_t) col * n_out + row0 + row] = r2a + r2b;
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

__global__ void __launch_bounds__(256) native_q80_mma_kernel(const Q80Block* __restrict__ w,
                                                             const Q81Block* __restrict__ x, float* __restrict__ y,
                                                             int n_in, int n_out, int ncols) {
    q80_mma_body(w, x, y, n_in, n_out, ncols, int(blockIdx.x));
}

__global__ void __launch_bounds__(256) native_q80_mma_seg_kernel(const Q80Block* __restrict__ w, SegArgs a, int n_in,
                                                                 int ncols) {
    const SegPick p = seg_pick(a, int(blockIdx.x));
    q80_mma_body(w + std::size_t(p.row0) * (n_in / 32), p.x, p.y, n_in, p.n_out, ncols, p.bx);
}

bool launch_q80_mma(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    // a head-sized product (many blocks of 16 rows) from 4 columns, others from 7 (narrow dense products lose at 4-6
    // columns, where 16-row blocks at two a SM hide less latency)
    if (mmvq_mma_sms() == 0 || ncols < (n_out >= 65536 ? 4 : 7)) return false;
    launch_pdl(native_q80_mma_kernel, dim3(unsigned((n_out + 15) / 16)), dim3(256), 0, s,
               static_cast<const Q80Block*>(weights), static_cast<const Q81Block*>(x_q8_1), y, n_in, n_out, ncols);
    return true;
}

constexpr int MAX_PLANES_NCOLS = 320;
constexpr int MAX_QUANT_NCOLS = 320;

void validate_shape(int n_in, int ncols, int block_elems = Q8K) {
    if (n_in <= 0 || n_in % block_elems != 0) {
        throw std::invalid_argument("native MMVQ requires n_in > 0 and divisible by its block element count");
    }
    if (ncols < 1 || ncols > MAX_NCOLS) throw std::invalid_argument("native MMVQ requires 1 <= ncols <= 8 (ncols " + std::to_string(ncols) + ", n_in " + std::to_string(n_in) + ")");
}
void validate_planes_shape(int n_in, int ncols, int block_elems = Q8K) {
    if (n_in <= 0 || n_in % block_elems != 0) {
        throw std::invalid_argument("native MMVQ requires n_in > 0 and divisible by its block element count");
    }
    if (ncols < 1 || ncols > MAX_PLANES_NCOLS) {
        throw std::invalid_argument("native planes MMVQ requires 1 <= ncols <= " + std::to_string(MAX_PLANES_NCOLS) + " (ncols " + std::to_string(ncols) + ", n_in " + std::to_string(n_in) + ")");
    }
}
void validate_quant_shape(int n_in, int ncols, int block_elems = Q8K) {
    if (n_in <= 0 || n_in % block_elems != 0) {
        throw std::invalid_argument("native MMVQ requires n_in > 0 and divisible by its block element count");
    }
    if (ncols < 1 || ncols > MAX_QUANT_NCOLS) {
        throw std::invalid_argument("native q8_1 quantize requires 1 <= ncols <= " + std::to_string(MAX_QUANT_NCOLS) + " (ncols " + std::to_string(ncols) + ", n_in " + std::to_string(n_in) + ")");
    }
}
void validate_pointer(const void* p) {
    if (!p || reinterpret_cast<std::uintptr_t>(p) % 4 != 0) {
        throw std::invalid_argument("native MMVQ requires non-null 4-byte aligned device pointers");
    }
}
void validate_stream(void* stream) {
    if (!stream) throw std::invalid_argument("native MMVQ requires an explicit non-null CUDA stream");
}
void launch_check() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("native MMVQ launch: ") + cudaGetErrorString(error));
    }
}


template<typename Weight, int Qi>
void small_mmvq(const void* weights, const void* x_q8_1, float* y,
                int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<SmallTraits<Weight, Qi>>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Weight*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 32 < 2 * WARPS * WARP / Qi) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        if constexpr (std::is_same_v<Weight, Q80Block>)
            launch_pdl(native_small_q80_kernel<true>, dim3(blocks), threads, 0, s, w, x, y, n_in, n_out);
        else
            native_small_mmvq_kernel<Weight, Qi, true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        if constexpr (std::is_same_v<Weight, Q80Block>)
            launch_pdl(native_small_q80_kernel<false>, dim3(unsigned(n_out)), threads, 0, s, w, x, y, n_in, n_out);
        else
            native_small_mmvq_kernel<Weight, Qi, false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

template<typename Weight, int Qi>
void small_f32(const void* weights, const float* x, void* scratch_q8_1,
               float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    small_mmvq<Weight, Qi>(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

} // namespace

void native_mmvq_set_multi_exact(bool exact) { g_multi_exact = exact; }
bool native_mmvq_multi_exact() { return g_multi_exact; }

void native_mmvq_set_mma(bool on) { g_mmvq_mma = on; g_mmvq_mma_min_t = 1; }   // tests: every column count
bool native_mmvq_mma() { return g_mmvq_mma; }
bool native_mmvq_mma_available() { return mmvq_mma_sms() > 0; }
long native_mmvq_mma_launches() { return g_mmvq_mma_launches.load(std::memory_order_relaxed); }

std::size_t native_q8_1_bytes(int n_in, int ncols) {
    validate_quant_shape(n_in, ncols);
    return std::size_t(ncols) * std::size_t(n_in / Q8K) * sizeof(Q81Block);
}

void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols, void* stream) {
    validate_quant_shape(n_in, ncols);
    validate_pointer(x);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    // Columns are contiguous and n_in is a multiple of 32, so ncols columns quantize as one vector of
    // ncols * n_in elements: every 32-element block stays inside one column.
    const int n_total = n_in * ncols;
    const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
    launch_pdl(native_quantize_q8_1_kernel, dim3(blocks), dim3(QUANT_THREADS), 0, static_cast<cudaStream_t>(stream), x,
               static_cast<Q81Block*>(x_q8_1), n_total);
    launch_check();
}

void native_swiglu_quantize_q8_1(const float* gate, const float* up, void* x_q8_1,
                                 int n_in, int ncols, void* stream) {
    validate_quant_shape(n_in, ncols);
    validate_pointer(gate);
    validate_pointer(up);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    const int n_total = n_in * ncols;
    const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
    launch_pdl(native_swiglu_quantize_q8_1_kernel, dim3(blocks), dim3(QUANT_THREADS), 0, static_cast<cudaStream_t>(stream),
               gate, up, static_cast<Q81Block*>(x_q8_1), n_total);
    launch_check();
}

void native_q5_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, QK);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<Q5KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q5KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / QK < VDR * WARPS * WARP / QI) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q5_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q5_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q5_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    // Validate all outputs before enqueueing the first operation.
    validate_shape(n_in, ncols, QK);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q5_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q2_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 64);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<Q20Traits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q20Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 64 < WARPS * WARP / 2) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q2_0_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q2_0_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q2_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 64);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q2_0_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q3_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<Q3KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q3KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 16) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q3_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q3_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_iq4_xs_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        if (g_multi_exact && g_mmvq_mma && ncols >= g_mmvq_mma_min_t + (n_in > n_out ? 1 : 0)) {
            if (const int sms = mmvq_mma_sms()) {
                launch_iq4_xs_mma(weights, x_q8_1, y, n_in, n_out, ncols, sms, static_cast<cudaStream_t>(stream));
                launch_check();
                return;
            }
        }
        launch_multi<IQ4XSTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const IQ4XSBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < 4 * WARPS * WARP / 32) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_iq4_xs_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_iq4_xs_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q4_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<Q4KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q4KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 16) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q4_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q4_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q6_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<Q6KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q6KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 32) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q6_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q6_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q6_k_mmvq_rows(const void* weights, const int32_t* rows, const void* x_q8_1, float* y, int n_in, int n_out,
                           void* stream) {
    validate_shape(n_in, 1, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(rows);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto* w = static_cast<const Q6KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 32) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q6_k_mmvq_rows_kernel<true><<<blocks, threads, 0, s>>>(w, rows, x, y, n_in, n_out);
    } else {
        native_q6_k_mmvq_rows_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, rows, x, y, n_in, n_out);
    }
    launch_check();
}

bool native_shexp_q6k_ok(int gate_type, int up_type, int down_type, int n_embd, int n_ff) {
    constexpr int kQ6K = 14;   // GGML_TYPE_Q6_K
    return gate_type == kQ6K && up_type == kQ6K && down_type == kQ6K && n_embd % 256 == 0 && n_ff % 256 == 0 &&
           n_embd / 256 >= WARPS * WARP / 32 && n_embd <= 16384 && n_ff <= 16384;
}

void native_shexp_q6k(const float* x, void* x_q8_1, const void* w_gate, const void* w_up, const void* w_down,
                      const uint16_t* w_gate_inp, float* gate, float* up, float* g, float* out, int n_embd, int n_ff,
                      void* stream) {
    validate_pointer(x);
    validate_pointer(w_gate);
    validate_pointer(w_up);
    validate_pointer(w_down);
    validate_pointer(w_gate_inp);
    validate_stream(stream);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    const auto* wg = static_cast<const Q6KBlock*>(w_gate);
    const auto* wu = static_cast<const Q6KBlock*>(w_up);
    validate_pointer(x_q8_1);
    const size_t hs = size_t(n_ff / 32) * sizeof(Q81Block);
    const dim3 grid((unsigned) n_ff, 3u);
    const auto* xq = static_cast<const Q81Block*>(x_q8_1);
    const unsigned qb = unsigned((n_embd + QUANT_THREADS - 1) / QUANT_THREADS);
    native_quantize_q8_1_kernel<<<qb, QUANT_THREADS, 0, s>>>(x, static_cast<Q81Block*>(x_q8_1), n_embd);
#define SHEXP_GU(N) case N: shexp_q6k_gu_kernel<N><<<grid, threads, 0, s>>>(x, xq, wg, wu, w_gate_inp, gate, up, g, n_embd, n_ff); break
    switch (mmvf_block_size(n_embd)) {
        SHEXP_GU(32); SHEXP_GU(64); SHEXP_GU(96); SHEXP_GU(128);
        SHEXP_GU(160); SHEXP_GU(192); SHEXP_GU(224); SHEXP_GU(256);
    }
#undef SHEXP_GU
    const auto* wd = static_cast<const Q6KBlock*>(w_down);
    if (n_ff / 256 < WARPS * WARP / 32) {
        const unsigned blocks = unsigned((std::size_t(n_embd) + WARPS - 1) / WARPS);
        shexp_q6k_down_kernel<true><<<blocks, threads, hs, s>>>(gate, up, wd, g, out, n_ff, n_embd);
    } else {
        shexp_q6k_down_kernel<false><<<unsigned(n_embd), threads, hs, s>>>(gate, up, wd, g, out, n_ff, n_embd);
    }
    launch_check();
}

void native_q4_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<Q40Block, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q5_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<Q50Block, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q8_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<Q80Block, 8>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q8_0_mmvq_heads(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int n_heads,
                            void* stream) {
    validate_shape(n_in, 1, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    if (n_heads <= 0 || n_heads > 65535) throw std::invalid_argument("native MMVQ heads take 1..65535 matrices");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto* w = static_cast<const Q80Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 32 < 2 * WARPS * WARP / 8) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        launch_pdl(native_small_q80_heads_kernel<true>, dim3(blocks, unsigned(n_heads)), threads, 0, s, w, x, y, n_in,
                   n_out);
    } else {
        launch_pdl(native_small_q80_heads_kernel<false>, dim3(unsigned(n_out), unsigned(n_heads)), threads, 0, s, w, x,
                   y, n_in, n_out);
    }
    launch_check();
}

void native_q8_0_mmvq_segments(const void* weights, const Q80Segments& seg, int n_in, int ncols, void* stream) {
    if (seg.n < 1 || seg.n > 3) throw std::invalid_argument("native_q8_0_mmvq_segments takes 1 to 3 segments");
    validate_shape(n_in, ncols, 32);
    validate_pointer(weights);
    validate_stream(stream);
    const auto* w = static_cast<const Q80Block*>(weights);
    const auto s = static_cast<cudaStream_t>(stream);
    const std::size_t row_bytes = std::size_t(n_in / 32) * sizeof(Q80Block);
    const auto separate = [&] {
        for (int i = 0; i < seg.n; ++i)
            native_q8_0_mmvq(static_cast<const uint8_t*>(weights) + seg.row0[i] * row_bytes, seg.x[i], seg.y[i], n_in,
                             seg.n_out[i], ncols, stream);
    };
    // the kernel each segment's own call takes (small_mmvq / launch_multi_n): one launch only where they all take the
    // one-row layout of the same kernel
    constexpr int BPI = 2 * WARPS * WARP / 8;
    bool mma = false;
    for (int i = 0; i < seg.n; ++i) {
        validate_pointer(seg.x[i]);
        validate_pointer(seg.y[i]);
        if (seg.n_out[i] <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
        const bool m = ncols >= 4 && mmvq_mma_sms() != 0 && ncols >= (seg.n_out[i] >= 65536 ? 4 : 7);
        if (i == 0) mma = m;
        else if (m != mma) return separate();
    }
    if (n_in / 32 < BPI || (ncols > 1 && !g_multi_exact)) return separate();
    const int rows_a_block = mma ? 16 : 1;
    SegArgs a{};
    int end = 0;
    for (int i = 0; i < 3; ++i) {
        const int k = i < seg.n ? i : seg.n - 1;   // past the last segment: an empty copy of it
        if (i < seg.n) end += (seg.n_out[i] + rows_a_block - 1) / rows_a_block;
        a.end[i] = end;
        a.row0[i] = seg.row0[k];
        a.n_out[i] = seg.n_out[k];
        a.x[i] = static_cast<const Q81Block*>(seg.x[k]);
        a.y[i] = seg.y[k];
    }
    const dim3 grid{unsigned(end)}, threads(WARP, WARPS);
    using F = SmallTraits<Q80Block, 8>;
    if (mma) {
        launch_pdl(native_q80_mma_seg_kernel, grid, dim3(256), 0, s, w, a, n_in, ncols);
    } else {
        switch (ncols) {
        case 1: launch_pdl(native_small_q80_seg_kernel<1>, grid, threads, 0, s, w, a, n_in); break;
        case 2: launch_pdl(native_small_q80_seg_kernel<2>, grid, threads, 0, s, w, a, n_in); break;
        case 3: launch_pdl(native_small_q80_seg_kernel<3>, grid, threads, 0, s, w, a, n_in); break;
        case 4: launch_pdl(native_mmvq_multi_seg_kernel<F, 4>, grid, threads, 0, s, w, a, n_in); break;
        case 5: launch_pdl(native_mmvq_multi_seg_kernel<F, 5>, grid, threads, 0, s, w, a, n_in); break;
        case 6: launch_pdl(native_mmvq_multi_seg_kernel<F, 6>, grid, threads, 0, s, w, a, n_in); break;
        case 7: launch_pdl(native_mmvq_multi_seg_kernel<F, 7>, grid, threads, 0, s, w, a, n_in); break;
        default: launch_pdl(native_mmvq_multi_seg_kernel<F, 8>, grid, threads, 0, s, w, a, n_in); break;
        }
    }
    launch_check();
}

// ============================ Q8_0 in planes (aligned codes [rows][n_in], fp16 scales [rows][n_in/32]) ============================

namespace {

struct Q8Planes {
    const int8_t* codes;
    const half* scales;       // per 32 values of a row, or
    const float* row_scales;  // one per row (the int8-row form: every block's d_w is 1, the sum times the row's scale)
};


// Q8_0 planes times Q8_1 columns in one fixed order at every column count: y[col][row] is (c0 + c1) + (c2 + c3), chain c
// the blocks kbx = c, c + 4, .. in order of acc = fmaf(d_w * d_x, float(dot), acc) from 0, dot the block's exact 32-value
// integer dot (then the softcap). Any kernel that computes those operands gives the same bits, so a column's result
// never depends on the columns beside it, and one column (a single stream) and a batch agree. Up to 3 columns: a warp a
// row, 4 lanes a block (dp4a, then a butterfly: the integer dot is exact in any order), 8 blocks a step. More: a block of
// 64 rows x 64 columns on int8 tensor cores (one mma.m16n8k32 a block per 16 x 8 tile), K staged through shared memory
// 4 blocks (one of each chain) a step. K a multiple of 256.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void qc_mma(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}
__device__ __forceinline__ void qc_copy16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void qc_copy8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src) : "memory");
}
// four 8 x 16-byte matrices of shared memory, lane L naming row L % 8 of matrix L / 8: an m16n8k32 int8 A fragment
__device__ __forceinline__ void qc_ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"((unsigned) __cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void qc_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template<int N> __device__ __forceinline__ void qc_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
#endif
__device__ __forceinline__ float qc_out(float v, float softcap) { return softcap > 0.0f ? softcap * tanhf(v * (1.0f / softcap)) : v; }

// steps in flight: a narrow block computes little a step, so it keeps more of K coming; a wide one two (two blocks an SM)
template<int CT, int CG> constexpr int kQcStages = CT * CG <= 2 ? 8 : 2;
constexpr int kQcStride = 144;   // a column's or a row's 4 blocks a step (144 / 128 bytes) in a 144-byte line: 36 words, so
                                 // the 8 lines of a fragment start 4 banks apart
// a block: RW row tiles of 16 rows times CG column groups of 8 CT columns, a warp each MT row tiles of a column group
// (a column's activations read once for MT tiles)
template<int CT, int CG, int RW> constexpr int kQcStageBytes = (8 * CT * CG + 16 * RW) * kQcStride + 16 * RW * 8;
// past the stages: the current step's scales as floats, the columns' [4][8 CT CG] then the rows' [16 RW][4] (converted once
// a step, not once a fragment)
template<int CT, int CG, int RW> constexpr int kQcSmemBytes = kQcStages<CT, CG> * kQcStageBytes<CT, CG, RW> + 4 * (8 * CT * CG + 16 * RW) * 4;

template<int CT, int CG, int RW, int MT>
__global__ void __launch_bounds__(32 * CG * RW / MT) native_q8p_chain_kernel(Q8Planes w, SegArgs a, int n_in, int ncols, float softcap) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NS = kQcStages<CT, CG>, ROWS = 16 * RW, COLS = 8 * CT * CG, SB = kQcStageBytes<CT, CG, RW>, NT = 32 * CG * RW / MT;
    extern __shared__ __align__(128) uint8_t qc_smem[];
    const SegPick p = seg_pick(a, int(blockIdx.y));
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int nb = n_in / 32, steps = nb / 4;
    const int c0 = int(blockIdx.x) * COLS, nc = min(COLS, ncols - c0);
    const int row0 = p.bx * ROWS;
    const uint8_t* xb = reinterpret_cast<const uint8_t*>(p.x + (size_t) c0 * nb);
    // a step: each column's 4 blocks (9 pieces of 16 bytes), each row's 4 blocks of codes (8 pieces) and scales (8 bytes);
    // piece i of a step is thread i % NT's; the rows' sources sit in shared memory and the columns' piece offsets in
    // registers, so a step's requests do no index arithmetic
    __shared__ const int8_t* s_wrow[ROWS];
    for (int i = tid; i < ROWS; i += NT) s_wrow[i] = w.codes + (size_t) (p.row0 + min(row0 + i, p.n_out - 1)) * n_in;
    __syncthreads();
    constexpr int AP = (9 * COLS + NT - 1) / NT, WPC = (8 * ROWS + NT - 1) / NT;
    int aoff[AP], adst[AP];   // a column piece's source offset (-1: none) and slot offset
#pragma unroll
    for (int k = 0; k < AP; ++k) {
        const int i = tid + k * NT, c = i / 9, part = i - 9 * c;
        aoff[k] = c < nc ? c * nb * 36 + part * 16 : -1;
        adst[k] = c * kQcStride + part * 16;
    }
    const half* const ssrc = w.scales + (w.row_scales != nullptr ? 0 : (size_t) (p.row0 + min(row0 + tid, p.n_out - 1)) * nb);
    const auto request = [&](int st, int slot, bool acts) {
        uint8_t* sm = qc_smem + slot * SB;
        if (acts) {
#pragma unroll
            for (int k = 0; k < AP; ++k)
                if (aoff[k] >= 0) qc_copy16(sm + adst[k], xb + aoff[k] + 144 * st);
        } else {
#pragma unroll
            for (int k = 0; k < WPC; ++k) {
                const int i = tid + k * NT;
                if (8 * ROWS % NT == 0 || i < 8 * ROWS)
                    qc_copy16(sm + COLS * kQcStride + (i >> 3) * kQcStride + (i & 7) * 16, s_wrow[i >> 3] + 128 * st + (i & 7) * 16);
            }
            if (tid < ROWS && w.row_scales == nullptr) qc_copy8(sm + (COLS + ROWS) * kQcStride + tid * 8, ssrc + 4 * st);
        }
    };
    for (int j = 0; j < NS && j < steps; ++j) request(j, j, false);
    pdl_launch_dependents();
    pdl_wait();
    for (int j = 0; j < NS; ++j) {
        if (j < steps) request(j, j, true);
        qc_commit();
    }
    const int rt = wp % (RW / MT), ch = wp / (RW / MT);   // row tiles MT rt .. MT rt + MT - 1
    float acc[4][MT][CT][4] = {};   // [chain]
    float* const dxf = reinterpret_cast<float*>(qc_smem + NS * SB);   // [kb][column]
    float* const dwf = dxf + 4 * COLS;                                // [row][kb]
    for (int st = 0; st < steps; ++st) {
        const uint8_t* sm = qc_smem + (st % NS) * SB;
        qc_wait<NS - 1>();
        __syncthreads();
        const uint8_t* xs = sm;
        const uint8_t* wsm = sm + COLS * kQcStride;
        const half* scs = reinterpret_cast<const half*>(sm + (COLS + ROWS) * kQcStride);
        for (int i = tid; i < 4 * COLS; i += NT) {
            const int c = i >> 2, kb = i & 3;
            dxf[kb * COLS + c] = __low2float(*reinterpret_cast<const half2*>(xs + c * kQcStride + kb * 36));
        }
        if (w.row_scales != nullptr)
            for (int i = tid; i < 4 * ROWS; i += NT) dwf[i] = 1.0f;
        else
            for (int i = tid; i < 4 * ROWS; i += NT) dwf[i] = __half2float(scs[i]);
        __syncthreads();
        // the rows' 4 scales of the step in one 16-byte read each; the codes by ldmatrix (matrices: rows 0-7 and 8-15 of
        // the tile, bytes 0-15 then 16-31 of the block: a0, a1, a2, a3)
        float4 sga[MT], sgb[MT];
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            sga[mi] = *reinterpret_cast<const float4*>(dwf + (16 * (MT * rt + mi) + g) * 4);
            sgb[mi] = *reinterpret_cast<const float4*>(dwf + (16 * (MT * rt + mi) + g + 8) * 4);
        }
        const uint8_t* wl = wsm + (16 * MT * rt + (lane & 7) + ((lane >> 3) & 1) * 8) * kQcStride + (lane >> 4) * 16;
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            uint32_t a0[MT], a1[MT], a2[MT], a3[MT];
            float da[MT], db[MT];
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                qc_ldsm_x4(a0[mi], a1[mi], a2[mi], a3[mi], wl + mi * 16 * kQcStride + kb * 32);
                da[mi] = reinterpret_cast<const float*>(&sga[mi])[kb];
                db[mi] = reinterpret_cast<const float*>(&sgb[mi])[kb];
            }
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                const int cb = 8 * CT * ch + 8 * ct;
                const uint8_t* xg = xs + (cb + g) * kQcStride + kb * 36 + 4 + 4 * t;   // a Q81Block: half2 ds, then 32 values
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xg), b1 = *reinterpret_cast<const uint32_t*>(xg + 16);
                const float2 dx = *reinterpret_cast<const float2*>(dxf + kb * COLS + cb + 2 * t);
                const float dx0 = dx.x, dx1 = dx.y;
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    int d[4];
                    qc_mma(d, a0[mi], a1[mi], a2[mi], a3[mi], b0, b1);
                    acc[kb][mi][ct][0] = fmaf(__fmul_rn(da[mi], dx0), float(d[0]), acc[kb][mi][ct][0]);
                    acc[kb][mi][ct][1] = fmaf(__fmul_rn(da[mi], dx1), float(d[1]), acc[kb][mi][ct][1]);
                    acc[kb][mi][ct][2] = fmaf(__fmul_rn(db[mi], dx0), float(d[2]), acc[kb][mi][ct][2]);
                    acc[kb][mi][ct][3] = fmaf(__fmul_rn(db[mi], dx1), float(d[3]), acc[kb][mi][ct][3]);
                }
            }
        }
        __syncthreads();
        if (st + NS < steps) {
            request(st + NS, st % NS, false);
            request(st + NS, st % NS, true);
        }
        qc_commit();
    }
#pragma unroll
    for (int mi = 0; mi < MT; ++mi)
#pragma unroll
    for (int ct = 0; ct < CT; ++ct)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int row = row0 + 16 * (MT * rt + mi) + g + 8 * (q >> 1), col = 8 * CT * ch + 8 * ct + 2 * t + (q & 1);
            if (row < p.n_out && col < nc) {
                const float v = __fadd_rn(__fadd_rn(acc[0][mi][ct][q], acc[1][mi][ct][q]), __fadd_rn(acc[2][mi][ct][q], acc[3][mi][ct][q]));
                p.y[(size_t) (c0 + col) * p.n_out + row] =
                    w.row_scales != nullptr ? __fmul_rn(v, w.row_scales[p.row0 + row]) : qc_out(v, softcap);
            }
        }
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

// The segments' (up to 3) rows for ncols columns, in the order above
// up to 3 columns: a warp a row (4 a block), lane group i (4 lanes, 8 bytes of a block each) the block kb0 + i of each
// 8, so groups i and i + 4 hold chain i % 4's two blocks of the step, added in order by group i
template<int NC>
__global__ void __launch_bounds__(128) native_q8p_chain_gemv_kernel(Q8Planes w, SegArgs a, int n_in, float softcap) {
    const SegPick p = seg_pick(a, int(blockIdx.x));
    const int lane = threadIdx.x & 31, gi = lane >> 2, q = lane & 3;
    const int row = p.bx * 4 + int(threadIdx.x >> 5);
    const int nb = n_in / 32;
    const bool valid = row < p.n_out;
    const int r = p.row0 + (valid ? row : p.n_out - 1);
    const int2* wc = reinterpret_cast<const int2*>(w.codes + (size_t) r * n_in) + q;
    const half* ws = w.scales + (w.row_scales != nullptr ? 0 : (size_t) r * nb);
    const float wrow = w.row_scales != nullptr ? __ldg(w.row_scales + r) : 0.0f;   // applied to the sum
    pdl_launch_dependents();
    pdl_wait();
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
#pragma unroll 2
    for (int kb0 = 0; kb0 < nb; kb0 += 8) {
        const int kbx = kb0 + gi;
        const int2 wq = __ldg(wc + 4 * kbx);
        const float dw = w.row_scales != nullptr ? 1.0f : __half2float(__ldg(ws + kbx));
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81Block* xb = p.x + (size_t) c * nb + kbx;
            const int* u = reinterpret_cast<const int*>(xb->qs) + 2 * q;
            int v = DP4A(wq.x, u[0], DP4A(wq.y, u[1], 0));
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            const float sc = __fmul_rn(dw, __low2float(xb->ds));
            const int v_hi = __shfl_down_sync(0xffffffffu, v, 16);
            const float sc_hi = __shfl_down_sync(0xffffffffu, sc, 16);
            acc[c] = fmaf(sc_hi, float(v_hi), fmaf(sc, float(v), acc[c]));
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {   // lanes 4 i hold chain i: (c0 + c1) + (c2 + c3)
        const float a1 = __shfl_down_sync(0xffffffffu, acc[c], 4);
        const float s01 = __fadd_rn(acc[c], a1);   // at lane 0: c0 + c1, at lane 8: c2 + c3
        const float s23 = __shfl_down_sync(0xffffffffu, s01, 8);
        if (valid && lane == 0)
            p.y[(size_t) c * p.n_out + row] =
                w.row_scales != nullptr ? __fmul_rn(__fadd_rn(s01, s23), wrow) : qc_out(__fadd_rn(s01, s23), softcap);
    }
}

// The int8-row form up to 3 columns, up to 3 matrices of one input in one launch: the planes' chain above (d_w 1,
// then the sum times the row's scale), a warp a row streaming it 16 bytes a lane - lane pair i the block i of each 16,
// so lanes 8 j + 2 c hold chain c's four blocks of the step (added in order by lane c). The steps' loads of a batch go
// out before any arithmetic, the first batch before the grid dependency wait (the weights do not depend on it).
struct I8Mats {
    const int8_t* w[3];
    const float* s[3];
    float* y[3];
    int n_out[3];
    int end[3];   // a matrix's last block + 1, cumulative
};
__device__ __forceinline__ uint4 i8_stream16(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
// SW: the input is silu(gate) * up, quantized by each block into its shared memory after the grid dependency wait
// with native_swiglu_quantize_q8_1_kernel's arithmetic (a warp a block), so its q8_1 has that kernel's bits
template<int NC, bool SW = false>
// x, gate and up are the launch before's outputs: no __restrict__, so none of their loads moves above pdl_wait
__global__ void __launch_bounds__(128) native_i8row_gemv_kernel(I8Mats m, const Q81Block* x, int n_in, const float* gate,
                                                                const float* up) {
    extern __shared__ Q81Block i8row_xs[];
    const int bx = int(blockIdx.x), k = bx < m.end[0] ? 0 : bx < m.end[1] ? 1 : 2;
    const int lane = threadIdx.x & 31, row = (bx - (k == 0 ? 0 : m.end[k - 1])) * 4 + int(threadIdx.x >> 5);
    const int n_out = m.n_out[k], nb = n_in / 32, steps = n_in / 512;
    const bool valid = row < n_out;
    const int r = valid ? row : n_out - 1;
    const uint8_t* wr = reinterpret_cast<const uint8_t*>(m.w[k] + (size_t) r * n_in) + 16 * lane;
    const int b = lane >> 1, h = lane & 1, src = 2 * (lane & 3);
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    constexpr int B = 8;
    for (int s0 = 0; s0 < steps; s0 += B) {
        uint4 wq[B];
#pragma unroll
        for (int i = 0; i < B; ++i)
            if (s0 + i < steps) wq[i] = i8_stream16(wr + (size_t) (s0 + i) * 512);
        if (s0 == 0) {
            pdl_launch_dependents();
            pdl_wait();
            if constexpr (SW) {
                // four of a warp's blocks at a time, their gate and up loads all in flight before the first reduction
                constexpr int U = 4;
                for (int j0 = int(threadIdx.x >> 5); j0 < NC * nb; j0 += 4 * U) {
                    float gv[U], uv[U];
#pragma unroll
                    for (int t = 0; t < U; ++t) {
                        const int j = j0 + 4 * t;
                        if (j < NC * nb) {
                            gv[t] = gate[j * 32 + lane];
                            uv[t] = up[j * 32 + lane];
                        }
                    }
#pragma unroll
                    for (int t = 0; t < U; ++t) {
                        const int j = j0 + 4 * t;
                        if (j < NC * nb) {
                            const float gi = gv[t];
                            const float xi = __fmul_rn(__fdividef(gi, __fadd_rn(1.0f, __expf(-gi))), uv[t]);
                            const float amax = warp_max(fabsf(xi));
                            const float sum = warp_sum(xi);
                            const float d = q8_1_finite(amax / 127.0f);
                            i8row_xs[j].qs[lane] = q8_1_quant(xi, d, amax);
                            if (lane == 0) i8row_xs[j].ds = q8_1_ds(d, sum);
                        }
                    }
                }
                __syncthreads();
                x = i8row_xs;
            }
        }
#pragma unroll
        for (int i = 0; i < B; ++i) {
            if (s0 + i >= steps) break;
            const int kb = (s0 + i) * 16 + b;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81Block* xb = x + (size_t) c * nb + kb;
                const int* u = reinterpret_cast<const int*>(xb->qs) + 4 * h;
                int v = DP4A(int(wq[i].x), u[0], DP4A(int(wq[i].y), u[1], DP4A(int(wq[i].z), u[2], DP4A(int(wq[i].w), u[3], 0))));
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                const float dx = __low2float(xb->ds);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int vj = __shfl_sync(0xffffffffu, v, src + 8 * j);
                    const float dj = __shfl_sync(0xffffffffu, dx, src + 8 * j);
                    acc[c] = fmaf(dj, float(vj), acc[c]);
                }
            }
        }
    }
    const float sc = valid ? __ldg(m.s[k] + row) : 0.0f;
#pragma unroll
    for (int c = 0; c < NC; ++c) {   // lane i holds chain i: (c0 + c1) + (c2 + c3)
        const float s01 = __fadd_rn(acc[c], __shfl_down_sync(0xffffffffu, acc[c], 1));
        const float s23 = __shfl_down_sync(0xffffffffu, s01, 2);
        if (valid && lane == 0) m.y[k][(size_t) c * n_out + row] = __fmul_rn(__fadd_rn(s01, s23), sc);
    }
}

template<int CT, int CG, int RW, int MT>
void launch_q8p_chain_as(Q8Planes w, const SegArgs& a, int tiles, int n_in, int ncols, cudaStream_t s, float softcap) {
    static std::atomic<bool> raised[64];   // the shared-memory opt-in is per device
    int dev = 0;
    cudaGetDevice(&dev);
    if (!raised[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(native_q8p_chain_kernel<CT, CG, RW, MT>, cudaFuncAttributeMaxDynamicSharedMemorySize, kQcSmemBytes<CT, CG, RW>) != cudaSuccess)
            throw std::runtime_error("native MMVQ: shared-memory opt-in failed");
        raised[dev].store(true, std::memory_order_release);
    }
    constexpr int COLS = 8 * CT * CG;
    launch_pdl(native_q8p_chain_kernel<CT, CG, RW, MT>, dim3(unsigned((ncols + COLS - 1) / COLS), unsigned(tiles)), dim3(32 * CG * RW / MT),
               kQcSmemBytes<CT, CG, RW>, s, w, a, n_in, ncols, softcap);
}

// The card's SMs, once per device
int sm_count() {
    static std::atomic<int> sms[64];
    int dev = 0;
    cudaGetDevice(&dev);
    int n = sms[dev].load(std::memory_order_relaxed);
    if (n == 0) {
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        sms[dev].store(n, std::memory_order_relaxed);
    }
    return n;
}

// The segments' (up to 3) rows for ncols columns, in the order above: 4 rows a block up to 3 columns, 32 x 8 up to 8,
// 32 x 16 up to 16, else the widest of 128 x 64, 64 x 64 and 64 x 32 whose blocks fill the card, or 32 x 64 (a small
// matrix: the shared expert's). The wider blocks read the columns' activations once for more rows (a warp 32 rows x 16
// columns); every shape gives a value the same chain.
void launch_q8p_chain(Q8Planes w, const int* row0, const int* n_out, const Q81Block* const* x, float* const* y, int n_seg, int n_in,
                      int ncols, cudaStream_t s, float softcap) {
    if (n_in % 256 != 0) throw std::invalid_argument("native MMVQ: Q8_0 planes need K a multiple of 256");
    // shape: 0 = 128 x 64, 1 = 64 x 64, 2 = 64 x 32, 3 = 32 x 64 (rows x columns)
    int shape = 3;
    if (ncols > 16) {
        constexpr int sr[3] = {128, 64, 64}, sc[3] = {64, 64, 32};
        for (int c = 0; c < 3 && shape == 3; ++c) {
            long blocks = 0;
            for (int i = 0; i < n_seg; ++i) blocks += (n_out[i] + sr[c] - 1) / sr[c];
            if (blocks * ((ncols + sc[c] - 1) / sc[c]) >= sm_count()) shape = c;
        }
    }
    const int rows = ncols <= 3 ? 4 : ncols <= 16 ? 32 : shape == 0 ? 128 : shape == 3 ? 32 : 64;
    SegArgs a{};
    int end = 0;
    for (int i = 0; i < 3; ++i) {
        const int k = i < n_seg ? i : n_seg - 1;
        if (i < n_seg) end += (n_out[k] + rows - 1) / rows;
        a.end[i] = end;
        a.row0[i] = row0[k];
        a.n_out[i] = n_out[k];
        a.x[i] = x[k];
        a.y[i] = y[k];
        if (((uintptr_t) x[k] & 15) != 0) throw std::invalid_argument("native MMVQ: Q8_1 columns must be 16-byte aligned");
    }
    if (ncols <= 3) {
        switch (ncols) {
        case 1: launch_pdl(native_q8p_chain_gemv_kernel<1>, dim3(unsigned(end)), dim3(128), 0, s, w, a, n_in, softcap); break;
        case 2: launch_pdl(native_q8p_chain_gemv_kernel<2>, dim3(unsigned(end)), dim3(128), 0, s, w, a, n_in, softcap); break;
        default: launch_pdl(native_q8p_chain_gemv_kernel<3>, dim3(unsigned(end)), dim3(128), 0, s, w, a, n_in, softcap); break;
        }
    } else if (ncols <= 8) {
        launch_q8p_chain_as<1, 1, 2, 1>(w, a, end, n_in, ncols, s, softcap);
    } else if (ncols <= 16) launch_q8p_chain_as<2, 1, 2, 1>(w, a, end, n_in, ncols, s, softcap);
    else if (shape == 0) launch_q8p_chain_as<2, 4, 8, 2>(w, a, end, n_in, ncols, s, softcap);
    else if (shape == 1) launch_q8p_chain_as<2, 4, 4, 2>(w, a, end, n_in, ncols, s, softcap);
    else if (shape == 2) launch_q8p_chain_as<2, 2, 4, 2>(w, a, end, n_in, ncols, s, softcap);
    else launch_q8p_chain_as<2, 4, 2, 1>(w, a, end, n_in, ncols, s, softcap);
}

}  // namespace

void native_q8_planes_mmvq(const void* planes, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                           void* stream, float softcap) {
    validate_planes_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(planes);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto* codes = static_cast<const int8_t*>(planes);
    const auto* scales = reinterpret_cast<const half*>(codes + std::size_t(n_out) * n_in);
    const int row0 = 0;
    const Q81Block* xs = static_cast<const Q81Block*>(x_q8_1);
    launch_q8p_chain({codes, scales, nullptr}, &row0, &n_out, &xs, &y, 1, n_in, ncols, static_cast<cudaStream_t>(stream), softcap);
    launch_check();
}

void native_q8_planes_mmvq_segments(const void* planes, int total_rows, const Q80Segments& seg, int n_in, int ncols,
                                    void* stream) {
    if (seg.n < 1 || seg.n > 3) throw std::invalid_argument("native_q8_planes_mmvq_segments takes 1 to 3 segments");
    validate_planes_shape(n_in, ncols, 32);
    validate_pointer(planes);
    validate_stream(stream);
    const auto* codes = static_cast<const int8_t*>(planes);
    const auto* scales = reinterpret_cast<const half*>(codes + std::size_t(total_rows) * n_in);
    const Q8Planes w{codes, scales, nullptr};
    const Q81Block* xs[3];
    for (int i = 0; i < seg.n; ++i) {
        validate_pointer(seg.x[i]);
        validate_pointer(seg.y[i]);
        if (seg.n_out[i] <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
        xs[i] = static_cast<const Q81Block*>(seg.x[i]);
    }
    launch_q8p_chain(w, seg.row0, seg.n_out, xs, seg.y, seg.n, n_in, ncols, static_cast<cudaStream_t>(stream), 0.0f);
    launch_check();
}

void native_i8row_mmvq_multi(const I8RowMat* mats, int n, const void* x_q8_1, int n_in, int ncols, void* stream) {
    if (n < 1 || n > 3) throw std::invalid_argument("native_i8row_mmvq_multi takes 1 to 3 matrices");
    validate_planes_shape(n_in, ncols, 32);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    if (ncols > 3 || n_in % 512 != 0) {   // the tensor-core tiles (or the 8-block steps): the same chain, a launch each
        for (int i = 0; i < n; ++i) native_i8row_mmvq(mats[i].w, x_q8_1, mats[i].y, n_in, mats[i].n_out, ncols, stream);
        return;
    }
    I8Mats m{};
    int end = 0;
    for (int i = 0; i < 3; ++i) {
        const int k = i < n ? i : n - 1;
        validate_pointer(mats[k].w);
        validate_pointer(mats[k].y);
        if (mats[k].n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
        if (((uintptr_t) mats[k].w & 15) != 0) throw std::invalid_argument("native MMVQ: int8 rows must be 16-byte aligned");
        if (i < n) end += (mats[k].n_out + 3) / 4;
        m.w[i] = static_cast<const int8_t*>(mats[k].w);
        m.s[i] = reinterpret_cast<const float*>(m.w[i] + std::size_t(mats[k].n_out) * n_in);
        m.y[i] = mats[k].y;
        m.n_out[i] = mats[k].n_out;
        m.end[i] = end;
    }
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
    case 1: launch_pdl(native_i8row_gemv_kernel<1>, dim3(unsigned(end)), dim3(128), 0, s, m, x, n_in, (const float*) nullptr, (const float*) nullptr); break;
    case 2: launch_pdl(native_i8row_gemv_kernel<2>, dim3(unsigned(end)), dim3(128), 0, s, m, x, n_in, (const float*) nullptr, (const float*) nullptr); break;
    default: launch_pdl(native_i8row_gemv_kernel<3>, dim3(unsigned(end)), dim3(128), 0, s, m, x, n_in, (const float*) nullptr, (const float*) nullptr); break;
    }
    launch_check();
}

bool native_i8row_swiglu_down_supported(int n_in, int ncols, const void* weights) {
    return ncols >= 1 && ncols <= 3 && n_in % 512 == 0 && n_in <= 8192 && ((uintptr_t) weights & 15) == 0;
}

void native_i8row_swiglu_down(const float* gate, const float* up, const void* weights, float* y, int n_in, int n_out,
                              int ncols, void* stream) {
    if (!native_i8row_swiglu_down_supported(n_in, ncols, weights) || n_out <= 0)
        throw std::invalid_argument("native_i8row_swiglu_down: 1 to 3 columns of a multiple of 512 up to 8192, aligned rows");
    validate_pointer(gate);
    validate_pointer(up);
    validate_pointer(y);
    validate_stream(stream);
    I8Mats m{};
    const int end = (n_out + 3) / 4;
    for (int i = 0; i < 3; ++i) {
        m.w[i] = static_cast<const int8_t*>(weights);
        m.s[i] = reinterpret_cast<const float*>(m.w[i] + std::size_t(n_out) * n_in);
        m.y[i] = y;
        m.n_out[i] = n_out;
        m.end[i] = end;
    }
    const auto s = static_cast<cudaStream_t>(stream);
    const size_t smem = std::size_t(ncols) * (n_in / 32) * sizeof(Q81Block);
    switch (ncols) {
    case 1: launch_pdl(native_i8row_gemv_kernel<1, true>, dim3(unsigned(end)), dim3(128), smem, s, m, (const Q81Block*) nullptr, n_in, gate, up); break;
    case 2: launch_pdl(native_i8row_gemv_kernel<2, true>, dim3(unsigned(end)), dim3(128), smem, s, m, (const Q81Block*) nullptr, n_in, gate, up); break;
    default: launch_pdl(native_i8row_gemv_kernel<3, true>, dim3(unsigned(end)), dim3(128), smem, s, m, (const Q81Block*) nullptr, n_in, gate, up); break;
    }
    launch_check();
}

void native_i8row_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_planes_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto* codes = static_cast<const int8_t*>(weights);
    const auto* rs = reinterpret_cast<const float*>(codes + std::size_t(n_out) * n_in);
    if (ncols <= 3 && n_in % 512 == 0 && ((uintptr_t) weights & 15) == 0) {
        const I8RowMat m{weights, y, n_out};
        native_i8row_mmvq_multi(&m, 1, x_q8_1, n_in, ncols, stream);
        return;
    }
    const int row0 = 0;
    const Q81Block* xs = static_cast<const Q81Block*>(x_q8_1);
    launch_q8p_chain({codes, nullptr, rs}, &row0, &n_out, &xs, &y, 1, n_in, ncols, static_cast<cudaStream_t>(stream), 0.0f);
    launch_check();
}

void native_i8row_mmvq_segments(const void* weights, int total_rows, const Q80Segments& seg, int n_in, int ncols,
                                void* stream) {
    if (seg.n < 1 || seg.n > 3) throw std::invalid_argument("native_i8row_mmvq_segments takes 1 to 3 segments");
    validate_planes_shape(n_in, ncols, 32);
    validate_pointer(weights);
    validate_stream(stream);
    const auto* codes = static_cast<const int8_t*>(weights);
    const Q8Planes w{codes, nullptr, reinterpret_cast<const float*>(codes + std::size_t(total_rows) * n_in)};
    const Q81Block* xs[3];
    for (int i = 0; i < seg.n; ++i) {
        validate_pointer(seg.x[i]);
        validate_pointer(seg.y[i]);
        if (seg.n_out[i] <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
        xs[i] = static_cast<const Q81Block*>(seg.x[i]);
    }
    launch_q8p_chain(w, seg.row0, seg.n_out, xs, seg.y, seg.n, n_in, ncols, static_cast<cudaStream_t>(stream), 0.0f);
    launch_check();
}

void native_q8_0_mmvq_stream(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, void* stream) {
    validate_shape(n_in, 1, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto* w = static_cast<const Q80Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 32 < 2 * WARPS * WARP / 8)   // small_mmvq<Q80Block, 8>'s choice, so the same layout
        launch_pdl(native_small_q80_kernel<true, true>, dim3(unsigned((std::size_t(n_out) + WARPS - 1) / WARPS)), threads,
                   0, s, w, x, y, n_in, n_out);
    else
        launch_pdl(native_small_q80_kernel<false, true>, dim3(unsigned(n_out)), threads, 0, s, w, x, y, n_in, n_out);
    launch_check();
}

void native_iq4_nl_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<IQ4NLBlock, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

bool native_mmvq_supported(int ggml_type) noexcept {
    return ggml_type == 2 || ggml_type == 6 || ggml_type == 7 || ggml_type == 8 || ggml_type == 11 ||
           ggml_type == 12 || ggml_type == 13 || ggml_type == 14 || ggml_type == 20 ||
           ggml_type == 23 || ggml_type == 42 || ggml_type == 16 || ggml_type == 17 || ggml_type == 18 ||
           ggml_type == 21 || ggml_type == 22 || ggml_type == 29 || ggml_type == kNativeI8Row;
}

std::size_t native_mmvq_weight_bytes(int ggml_type, int n_in, int n_out) {
    if (ggml_type == kNativeI8Row) {
        validate_planes_shape(n_in, 1, 32);
        if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
        return std::size_t(n_in) * std::size_t(n_out) + 4 * std::size_t(n_out);
    }
    int block_elems, block_bytes;
    switch (ggml_type) {
    case 2: block_elems = 32; block_bytes = 18; break;
    case 6: block_elems = 32; block_bytes = 22; break;
    case 7: block_elems = 32; block_bytes = 24; break;
    case 8: block_elems = 32; block_bytes = 34; break;
    case 20: block_elems = 32; block_bytes = 18; break;
    case 11: block_elems = 256; block_bytes = 110; break;
    case 12: block_elems = 256; block_bytes = 144; break;
    case 13: block_elems = 256; block_bytes = 176; break;
    case 14: block_elems = 256; block_bytes = 210; break;
    case 23: block_elems = 256; block_bytes = 136; break;
    case 42: block_elems = 64; block_bytes = 18; break;
    case 16: case 17: case 18: case 21: case 22: case 29:
        block_elems = 256; block_bytes = (int) iq_row_bytes(ggml_type, 256); break;
    default: throw std::invalid_argument("unsupported native MMVQ GGML type");
    }
    validate_shape(n_in, 1, block_elems);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    const std::size_t row_bytes = std::size_t(n_in / block_elems) * block_bytes;
    if (row_bytes > std::numeric_limits<std::size_t>::max() / std::size_t(n_out)) {
        throw std::length_error("native MMVQ weight byte count overflows size_t");
    }
    return row_bytes * std::size_t(n_out);
}

void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                 int n_in, int n_out, int ncols, void* stream) {
    // the types whose kernels take at most MAX_NCOLS columns run a wider call in tiles of MAX_NCOLS columns: a column's
    // dots are its own, so its bits do not depend on its tile (the weights come from L2 after the first)
    if (ggml_type == kNativeI8Row) return native_i8row_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream);
    const bool tiled = ncols > MAX_NCOLS && ggml_type != 7 && ggml_type != 16 && ggml_type != 17 && ggml_type != 18 &&
                       ggml_type != 21 && ggml_type != 22 && ggml_type != 29;
    if (tiled) {
        if (g_multi_exact && n_out > 0 && n_in > 0 &&
            weights && (reinterpret_cast<std::uintptr_t>(weights) % 4 == 0) &&
            x_q8_1 && (reinterpret_cast<std::uintptr_t>(x_q8_1) % 4 == 0) &&
            y && (reinterpret_cast<std::uintptr_t>(y) % 4 == 0) &&
            stream &&
            native_mmvq_wide(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream)) {
            return;
        }
        const size_t xrow = native_q8_1_bytes(n_in, 1);
        int c0 = 0;
        if (ggml_type == 14 && g_multi_exact && n_in % 256 == 0 && n_out > 0) {   // Q6_K: the whole tiles in one launch
            const int tiles = ncols / MAX_NCOLS;
            const auto* w = static_cast<const Q6KBlock*>(weights);
            const auto* x = static_cast<const Q81Block*>(x_q8_1);
            const auto s = static_cast<cudaStream_t>(stream);
            constexpr int ROWS = 2;
            const dim3 grid(unsigned((n_out + ROWS - 1) / ROWS), unsigned(tiles)), threads(WARP, WARPS);
            launch_pdl(native_mmvq_tiles_kernel<Q6KTraits, ROWS>, grid, threads, 0, s, w, x, y, n_in, n_out);
            launch_check();
            c0 = tiles * MAX_NCOLS;
        }
        for (; c0 < ncols; c0 += MAX_NCOLS)
            native_mmvq(ggml_type, weights, (const uint8_t*) x_q8_1 + (size_t) c0 * xrow, y + (size_t) c0 * n_out, n_in,
                        n_out, std::min(MAX_NCOLS, ncols - c0), stream);
        return;
    }
    switch (ggml_type) {
    case 2: native_q4_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 6: native_q5_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 7: iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 8: native_q8_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 20: native_iq4_nl_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 11: native_q3_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 12: native_q4_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 13: native_q5_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 14: native_q6_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 23: native_iq4_xs_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 42: native_q2_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 16: case 17: case 18: case 21: case 22: case 29:
        iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    default: throw std::invalid_argument("unsupported native MMVQ GGML type");
    }
}


} // namespace basalt::kernels
