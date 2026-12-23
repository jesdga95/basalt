#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "sm_count_cache.hpp"

#include <cuda_runtime.h>
#include <limits>
#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {

// The FP32-activation MMVF implementation below is adapted from llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d, ggml/src/ggml-cuda/{mmvf.cu,common.cuh}.
// Scope: ordinary contiguous BF16 matrix, one FP32 activation vector, no fusion/ids/channels.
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
__device__ __forceinline__ float mmvf_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}


// P (a power of two, at most 32) items a lane, each summed over the warp by mmvf_warp_sum's xor tree: the tree's first steps run
// per item while the items outnumber the lanes' halves, then every step halves the items (each lane keeps one half, sends the
// other to its xor partner, and adds what comes back), a shuffle an item instead of five.  Every sum adds the same two partial
// values in the same tree, so each item is bit-identical to mmvf_warp_sum's.  Lane l ends with item (l & (P - 1)).
template <int P>
__device__ __forceinline__ float mmvf_warp_scatter(float (&a)[P]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int off = 16; off >= P; off >>= 1)
#pragma unroll
        for (int i = 0; i < P; ++i) a[i] += __shfl_xor_sync(0xffffffffu, a[i], off, 32);
#pragma unroll
    for (int half = P / 2; half >= 1; half >>= 1) {
        const bool up = (lane & half) != 0;
#pragma unroll
        for (int i = 0; i < half; ++i) {
            const float mine = up ? a[i + half] : a[i];
            const float other = up ? a[i] : a[i + half];
            a[i] = mine + __shfl_xor_sync(0xffffffffu, other, half, 32);
        }
    }
    return a[0];
}

// Reduce one warp's contribution per item. An odd stride puts adjacent items in
// different banks. The final warp supplies the unused lanes' zeros in registers.
template <int Block, int P>
__device__ __forceinline__ float mmvf_block_scatter(float (&values)[P]) {
    static_assert(P <= 32 && (P & (P - 1)) == 0, "the items of a block reduce as one warp's scatter");
    float sum = mmvf_warp_scatter<P>(values);
    if constexpr (Block > 32) {
        constexpr int warps = Block / 32;
        __shared__ float partial[P][warps | 1];
        const int t = threadIdx.x, lane = t & 31;
        if (lane < P) partial[lane][t >> 5] = sum;
        __syncthreads();
        if (t < P) {
            // Each lane adds one item's warp sums. The first two XOR stages
            // pair each of the at most eight warps with zero.
            static_assert(warps <= 8);
            float q[8] = {};
#pragma unroll
            for (int i = 0; i < warps; ++i) q[i] = partial[t][i] + 0.f;
            sum = ((q[0] + q[4]) + (q[2] + q[6])) + ((q[1] + q[5]) + (q[3] + q[7]));
        }
    }
    return sum;
}

template <int BLOCK_SIZE>
__global__ void bf16_f32_mmvf_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                    float* __restrict__ y, int n_in) {
    const int t = threadIdx.x;
    const uint16_t* row = w + (size_t) blockIdx.x * n_in;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    const float2* inputs2 = reinterpret_cast<const float2*>(x);
    // the weights are constant data: the row's first pair is staged and the rest pulled into L2 before pdl_wait, so its
    // bytes arrive during the previous kernel's tail (as in bf16_f32_mmvf_pair_kernel)
    const int npairs = n_in / 2;
    const uint32_t first_weight = t < npairs ? weights2[t] : 0u;
    for (int pair = t + BLOCK_SIZE; pair < npairs; pair += BLOCK_SIZE)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(weights2 + pair));
    pdl_wait();
    __shared__ float partials[32];
    if constexpr (BLOCK_SIZE > 32) {
        if (t < 32) partials[t] = 0.0f;
        __syncthreads();
    }
    float acc = 0.0f;
    for (int pair = t; pair < npairs; pair += BLOCK_SIZE) {
        const uint32_t weight = pair == t ? first_weight : weights2[pair];
        const float2 input = inputs2[pair];
        // Match the two ordered multiply-adds in ggml_cuda_mad, not a pair sum followed by one add.
        acc = __fmaf_rn(f32_from_bf16((uint16_t) weight), input.x, acc);
        acc = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), input.y, acc);
    }
    acc = mmvf_warp_sum(acc);
    if constexpr (BLOCK_SIZE > 32) {
        // All lanes have the same reduced value; one store avoids a same-value shared-memory race.
        if ((t & 31) == 0) partials[t / 32] = acc;
        __syncthreads();
        if (t < 32) acc = mmvf_warp_sum(partials[t]);
    }
    if (t == 0) y[blockIdx.x] = acc;
}

// the same kernel for up to 8 activation rows a token tile (blockIdx.y: tile, tokens 8 y ..) and R weight rows a block
// (blockIdx.x: rows R x ..): each weight row is read once per tile and each activation row once per block, and every
// (row, token) keeps its own accumulator with exactly the single-row kernel's order (pairs, two ordered FMAs, the same
// warp and block reductions), so each output is bit-identical to a bf16_f32_mmvf_kernel launch of its own.
template <int BLOCK_SIZE, int NT, int R, int Pairs = 0, bool Full = false>
__global__ void bf16_f32_mmvf_multi_kernel(const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
                                          float* __restrict__ y, int64_t ldy, int n_in, int n_tok, int n_out) {
    pdl_wait();
    const int t = threadIdx.x;
    const int r0 = blockIdx.x * R, k0 = blockIdx.y * NT;
    x += (size_t) k0 * ldx;
    y += (size_t) k0 * ldy;
    n_tok = Full ? NT : min(n_tok - k0, NT);
    float acc[R][NT];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;
    // A full set of pairs per thread allows the next loads to run ahead of the two FMAs.
    const int end = Pairs ? t + Pairs * BLOCK_SIZE : n_in / 2;
    for (int pair = t; pair < end; pair += BLOCK_SIZE) {
        float2 in[NT];
#pragma unroll
        for (int k = 0; k < NT; ++k)
            in[k] = k < n_tok ? reinterpret_cast<const float2*>(x + (size_t) k * ldx)[pair] : make_float2(0.f, 0.f);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (!Pairs && r0 + r >= n_out) break;
            const uint32_t weight = reinterpret_cast<const uint32_t*>(w + (size_t) (r0 + r) * n_in)[pair];
            const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                acc[r][k] = __fmaf_rn(w0, in[k].x, acc[r][k]);
                acc[r][k] = __fmaf_rn(w1, in[k].y, acc[r][k]);
            }
        }
    }
    constexpr int P = R * NT;
    float* flat = &acc[0][0];
    const float sum = mmvf_block_scatter<BLOCK_SIZE, P>(*reinterpret_cast<float(*)[P]>(flat));
    if (t < P) {
        const int r = t / NT, k = t % NT;
        if (k < n_tok && r0 + r < n_out) y[(size_t) k * ldy + r0 + r] = sum;
    }
}

// A warp's P values summed over its 32 lanes as a reduce-scatter: lane l ends with the total of value index (l >> (5 -
// log2 P)), each total the same tree as the full butterfly of mmvf_warp_sum (pairs at lane distance 16, 8, 4, 2, 1, and
// a + b is b + a), so the bits are those of P separate mmvf_warp_sums for a shuffle an item instead of five.
template <int P>
__device__ __forceinline__ float mmvf_reduce_scatter(float (&v)[P], int lane) {
    static_assert(P >= 1 && P <= 32 && (P & (P - 1)) == 0, "a power of two up to 32");
    int o = 16;
#pragma unroll
    for (int m = P; m > 1; m >>= 1, o >>= 1) {
        const bool upper = (lane & o) != 0;
#pragma unroll
        for (int i = 0; i < m / 2; ++i) {
            const float send = upper ? v[i] : v[i + m / 2];
            const float keep = upper ? v[i + m / 2] : v[i];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
        }
    }
    float x = v[0];
#pragma unroll
    for (; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

// bf16_f32_mmvf_multi_kernel<256, 8, *> for n_in == 2048 (four pairs a thread), bit for bit: a block keeps its tile's
// eight activation rows in registers and walks RB weight rows four at a time (each activation row is read once for RB
// rows, not once for four), and a group's 32 (row, token) sums leave the warps as one reduce-scatter and a second-stage
// tree over the eight warps' partials, the arithmetic of the two mmvf_warp_sums of the original (its zero lanes included).
// x is the launch before's output: no __restrict__, so its loads stay below pdl_wait.
template <int RB>
__global__ void __launch_bounds__(256, 2) bf16_f32_mmvf_x2048_kernel(const float* x, int64_t ldx,
                                                                      const uint16_t* __restrict__ w, float* __restrict__ y,
                                                                      int64_t ldy, int n_tok, int n_out) {
    constexpr int NT = 8, PPT = 4, BS = 256, N_IN = 2048;
    pdl_wait();
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int k0 = blockIdx.y * NT;
    x += (size_t) k0 * ldx;
    y += (size_t) k0 * ldy;
    n_tok = min(n_tok - k0, NT);
    float2 in[PPT][NT];
#pragma unroll
    for (int ii = 0; ii < PPT; ++ii)
#pragma unroll
        for (int k = 0; k < NT; ++k)
            in[ii][k] = k < n_tok ? reinterpret_cast<const float2*>(x + (size_t) k * ldx)[t + ii * BS] : make_float2(0.f, 0.f);
    __shared__ float partials[2][32][9];   // [group parity][item][warp], a row of nine: no bank conflicts either way
    const int rbase = blockIdx.x * RB;
#pragma unroll 1
    for (int g = 0; g < RB / 4; ++g) {
        const int r0 = rbase + g * 4;
        float acc[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) acc[i] = 0.0f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r0 + r >= n_out) break;
            uint32_t wd[PPT];
#pragma unroll
            for (int ii = 0; ii < PPT; ++ii) wd[ii] = reinterpret_cast<const uint32_t*>(w + (size_t) (r0 + r) * N_IN)[t + ii * BS];
#pragma unroll
            for (int ii = 0; ii < PPT; ++ii) {
                const float w0 = f32_from_bf16((uint16_t) wd[ii]), w1 = f32_from_bf16((uint16_t) (wd[ii] >> 16));
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    acc[r * NT + k] = __fmaf_rn(w0, in[ii][k].x, acc[r * NT + k]);
                    acc[r * NT + k] = __fmaf_rn(w1, in[ii][k].y, acc[r * NT + k]);
                }
            }
        }
        float* const pb = &partials[g & 1][0][0];
        pb[lane * 9 + warp] = mmvf_reduce_scatter<32>(acc, lane);   // lane l: item l's total over this warp
        __syncthreads();
        if (warp == 0) {
            // the original's second warp sum over partials[0..31] (warps 0..7, then zeros): each of the first eight is
            // added to a zero first, then the xor tree 4, 2, 1
            float q[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) q[i] = pb[lane * 9 + i] + 0.0f;
            const float e = ((q[0] + q[4]) + (q[2] + q[6])) + ((q[1] + q[5]) + (q[3] + q[7]));
            const int r = lane >> 3, k = lane & 7;
            if (k < n_tok && r0 + r < n_out) y[(size_t) k * ldy + r0 + r] = e;
        }
    }
}

// bf16_f32_mmvf_x2048_kernel's tile for the other widths a batch window runs (n_in == 2 * BS * PPT, so a thread's PPT pairs, the
// pairs t, t + BS, .., are its whole chain of the single-row kernel): the tile's eight activation rows stay in registers while
// the block walks RB weight rows four at a time, and a group's 32 (row, token) sums leave the warps as one reduce-scatter. The
// BS / 32 warps' totals meet in the single-row kernel's second warp sum, whose lanes past the warps hold zeros.
template <int BS, int PPT, int RB>
__device__ __forceinline__ void bf16_f32_mmvf_xwide_stage(const float* x, int64_t ldx, const uint16_t* __restrict__ w,
                                                          float* __restrict__ y, int64_t ldy, int n_tok, int n_out,
                                                          int bx, int by, float (*partials)[32][9]) {
    constexpr int NT = 8, NW = BS / 32, N_IN = 2 * BS * PPT;
    static_assert(BS % 32 == 0 && NW <= 8 && RB % 4 == 0, "whole warps, at most eight, weight rows in groups of four");
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int k0 = by * NT;
    x += (size_t) k0 * ldx;
    y += (size_t) k0 * ldy;
    n_tok = min(n_tok - k0, NT);
    float2 in[PPT][NT];
#pragma unroll
    for (int ii = 0; ii < PPT; ++ii)
#pragma unroll
        for (int k = 0; k < NT; ++k)
            in[ii][k] = k < n_tok ? reinterpret_cast<const float2*>(x + (size_t) k * ldx)[t + ii * BS] : make_float2(0.f, 0.f);
    const int rbase = bx * RB;
#pragma unroll 1
    for (int g = 0; g < RB / 4; ++g) {
        const int r0 = rbase + g * 4;
        float acc[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) acc[i] = 0.0f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r0 + r >= n_out) break;
            uint32_t wd[PPT];
#pragma unroll
            for (int ii = 0; ii < PPT; ++ii) wd[ii] = reinterpret_cast<const uint32_t*>(w + (size_t) (r0 + r) * N_IN)[t + ii * BS];
#pragma unroll
            for (int ii = 0; ii < PPT; ++ii) {
                const float w0 = f32_from_bf16((uint16_t) wd[ii]), w1 = f32_from_bf16((uint16_t) (wd[ii] >> 16));
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    acc[r * NT + k] = __fmaf_rn(w0, in[ii][k].x, acc[r * NT + k]);
                    acc[r * NT + k] = __fmaf_rn(w1, in[ii][k].y, acc[r * NT + k]);
                }
            }
        }
        float* const pb = &partials[g & 1][0][0];
        pb[lane * 9 + warp] = mmvf_reduce_scatter<32>(acc, lane);   // lane l: item l's total over this warp
        __syncthreads();
        if (warp == 0) {
            // the single-row kernel's second warp sum over partials[0..31] (the warps' totals, then zeros): each of the first
            // eight is added to a zero first, then the xor tree 4, 2, 1
            float q[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) q[i] = (i < NW ? pb[lane * 9 + i] : 0.0f) + 0.0f;
            const float e = ((q[0] + q[4]) + (q[2] + q[6])) + ((q[1] + q[5]) + (q[3] + q[7]));
            const int r = lane >> 3, k = lane & 7;
            if (k < n_tok && r0 + r < n_out) y[(size_t) k * ldy + r0 + r] = e;
        }
    }
}

template <int BS, int PPT, int RB, int MINB>
__global__ void __launch_bounds__(BS, MINB) bf16_f32_mmvf_xwide_kernel(const float* x, int64_t ldx, const uint16_t* __restrict__ w,
                                                                       float* __restrict__ y, int64_t ldy, int n_tok, int n_out) {
    pdl_wait();
    __shared__ float partials[2][32][9];   // [group parity][item][warp], a row of nine: no bank conflicts either way
    bf16_f32_mmvf_xwide_stage<BS, PPT, RB>(x, ldx, w, y, ldy, n_tok, n_out, (int) blockIdx.x, (int) blockIdx.y, partials);
}

// Same x-stationary 2048-column tile as bf16_f32_mmvf_x2048_kernel for two weights sharing x:
// blocks [0, b0_count) cover (w0, y0, n0) and blocks [b0_count, b0_count + b1_count) cover (w1, y1, n1), so no block
// ever straddles the boundary and the inner loop has no per-row branch.
template <int RB>
__global__ void __launch_bounds__(256, 2) bf16_f32_mmvf_pair_x2048_kernel(const float* x, int64_t ldx,
                                                                           const uint16_t* __restrict__ w0,
                                                                           float* __restrict__ y0, int64_t ldy0, int n0,
                                                                           const uint16_t* __restrict__ w1,
                                                                           float* __restrict__ y1, int64_t ldy1, int n1,
                                                                           int b0_count, int n_tok) {
    constexpr int NT = 8, PPT = 4, BS = 256, N_IN = 2048;
    pdl_wait();
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int k0 = blockIdx.y * NT;
    const bool hi = (int) blockIdx.x >= b0_count;
    const uint16_t* const __restrict__ w = hi ? w1 : w0;
    const int64_t ldy = hi ? ldy1 : ldy0;
    float* const __restrict__ y = (hi ? y1 : y0) + (size_t) k0 * ldy;
    const int rbase = (hi ? (int) blockIdx.x - b0_count : (int) blockIdx.x) * RB;
    const int n_out = hi ? n1 : n0;
    x += (size_t) k0 * ldx;
    n_tok = min(n_tok - k0, NT);
    float2 in[PPT][NT];
#pragma unroll
    for (int ii = 0; ii < PPT; ++ii)
#pragma unroll
        for (int k = 0; k < NT; ++k)
            in[ii][k] = k < n_tok ? reinterpret_cast<const float2*>(x + (size_t) k * ldx)[t + ii * BS] : make_float2(0.f, 0.f);
    __shared__ float partials[2][32][9];
#pragma unroll 1
    for (int g = 0; g < RB / 4; ++g) {
        const int r0 = rbase + g * 4;
        if (r0 >= n_out) break;
        float acc[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) acc[i] = 0.0f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r0 + r >= n_out) break;
            uint32_t wd[PPT];
#pragma unroll
            for (int ii = 0; ii < PPT; ++ii) wd[ii] = reinterpret_cast<const uint32_t*>(w + (size_t) (r0 + r) * N_IN)[t + ii * BS];
#pragma unroll
            for (int ii = 0; ii < PPT; ++ii) {
                const float a = f32_from_bf16((uint16_t) wd[ii]), b = f32_from_bf16((uint16_t) (wd[ii] >> 16));
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    acc[r * NT + k] = __fmaf_rn(a, in[ii][k].x, acc[r * NT + k]);
                    acc[r * NT + k] = __fmaf_rn(b, in[ii][k].y, acc[r * NT + k]);
                }
            }
        }
        float* const pb = &partials[g & 1][0][0];
        pb[lane * 9 + warp] = mmvf_reduce_scatter<32>(acc, lane);
        __syncthreads();
        if (warp == 0) {
            float q[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) q[i] = pb[lane * 9 + i] + 0.0f;
            const float e = ((q[0] + q[4]) + (q[2] + q[6])) + ((q[1] + q[5]) + (q[3] + q[7]));
            const int r = lane >> 3, k = lane & 7;
            if (k < n_tok && r0 + r < n_out) y[(size_t) k * ldy + r0 + r] = e;
        }
    }
}

// bf16_f32_mmvf_multi_kernel over two matrices of the same input width as one: rows [0, n0) are w0's into y0, rows
// [n0, n0 + n1) w1's into y1, R rows a block.  Each (row, token) keeps the single-row kernel's order exactly, so every
// output is bit-identical to its own bf16_f32_mmvf_kernel launch.
template <int BLOCK_SIZE, int NT, int R>
__global__ void bf16_f32_mmvf_pair_kernel(const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w0,
                                         float* __restrict__ y0, int64_t ldy0, int n0, const uint16_t* __restrict__ w1,
                                         float* __restrict__ y1, int64_t ldy1, int n1, int n_in, int n_tok) {
    const int t = threadIdx.x;
    const int r0 = blockIdx.x * R, k0 = blockIdx.y * NT;
    x += (size_t) k0 * ldx;
    n_tok = min(n_tok - k0, NT);
    const int n_out = n0 + n1;
    const uint32_t* wr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int g = min(r0 + r, n_out - 1);
        wr[r] = reinterpret_cast<const uint32_t*>(g < n0 ? w0 + (size_t) g * n_in : w1 + (size_t) (g - n0) * n_in);
    }
    // the weights are constant data: each row's first pair is staged and the rest are pulled into L2 before pdl_wait, so
    // the rows' bytes arrive during the previous kernel's tail
    const int npairs = n_in / 2;
    uint32_t first_weight[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        first_weight[r] = t < npairs ? wr[r][t] : 0u;
        for (int pair = t + BLOCK_SIZE; pair < npairs; pair += BLOCK_SIZE)
            asm volatile("prefetch.global.L2 [%0];" ::"l"(wr[r] + pair));
    }
    pdl_wait();
    float acc[R][NT];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;
    for (int pair = t; pair < npairs; pair += BLOCK_SIZE) {
        float2 in[NT];
#pragma unroll
        for (int k = 0; k < NT; ++k)
            in[k] = k < n_tok ? reinterpret_cast<const float2*>(x + (size_t) k * ldx)[pair] : make_float2(0.f, 0.f);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r0 + r >= n_out) break;
            const uint32_t weight = pair == t ? first_weight[r] : wr[r][pair];
            const float a = f32_from_bf16((uint16_t) weight), b = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                acc[r][k] = __fmaf_rn(a, in[k].x, acc[r][k]);
                acc[r][k] = __fmaf_rn(b, in[k].y, acc[r][k]);
            }
        }
    }
    constexpr int P = R * NT;
    float* flat = &acc[0][0];
    const float sum = mmvf_block_scatter<BLOCK_SIZE, P>(*reinterpret_cast<float(*)[P]>(flat));
    if (t < P) {
        const int r = t / NT, k = t % NT;
        const int g = r0 + r;
        if (g < n_out && k < n_tok) {
            if (g < n0) y0[(size_t) (k0 + k) * ldy0 + g] = sum;
            else y1[(size_t) (k0 + k) * ldy1 + (g - n0)] = sum;
        }
    }
}

// bf16_f32_mmvf_kernel<BS> for n_in == 2 BS PPT (PPT pairs a thread), bit for bit, over a window of a few tokens: a
// block holds its tile's NT activation rows and R weight rows' words in registers, every word in flight at once (a row
// past n_out reads the last row again, its sums never stored); the R NT (row, token) sums, padded to P (a power of two),
// leave the warps as one reduce-scatter (lane l: item l >> SH) and warp 0 adds the NW warps' partials in the original's
// second mmvf_warp_sum tree (its zero lanes included).  One group of rows a block avoids serializing groups on x reuse.
// Two weights sharing x as one launch: blocks [0, b0_count) cover (w0, y0, n0), the rest (w1, y1, n1).  The block's
// rows are bulk-prefetched into L2 before pdl_wait (constant data); x is the launch before's output: no __restrict__,
// its loads stay below pdl_wait.
template <int BS, int PPT, int NT, int R>
__global__ void __launch_bounds__(BS, NT * PPT > 24 ? 1 : 2)
    bf16_f32_mmvf_xs_kernel(const float* x, int64_t ldx, const uint16_t* __restrict__ w0, float* __restrict__ y0,
                            int64_t ldy0, int n0, const uint16_t* __restrict__ w1, float* __restrict__ y1, int64_t ldy1,
                            int n1, int b0_count, int n_tok) {
    constexpr int N_IN = 2 * BS * PPT, NW = BS / 32, S = NW + 1;
    constexpr int P = R * NT <= 1 ? 1 : R * NT <= 2 ? 2 : R * NT <= 4 ? 4 : R * NT <= 8 ? 8 : R * NT <= 16 ? 16 : 32;
    constexpr int SH = P == 32 ? 0 : P == 16 ? 1 : P == 8 ? 2 : P == 4 ? 3 : P == 2 ? 4 : 5;
    static_assert((NW == 6 || NW == 8) && R * NT <= 32, "6 or 8 warps, a warp's items");
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const bool hi = (int) blockIdx.x >= b0_count;
    const uint16_t* const __restrict__ w = hi ? w1 : w0;
    const int64_t ldy = hi ? ldy1 : ldy0;
    const int n_out = hi ? n1 : n0;
    const int r0 = (hi ? (int) blockIdx.x - b0_count : (int) blockIdx.x) * R;
    if (t == 0) {
        const uintptr_t base = reinterpret_cast<uintptr_t>(w + (size_t) r0 * N_IN);
        const uintptr_t end = reinterpret_cast<uintptr_t>(w + (size_t) min(r0 + R, n_out) * N_IN);
        const uintptr_t lo = (base + 15) & ~(uintptr_t) 15;
        const uintptr_t hi_end = end & ~(uintptr_t) 15;
        if (hi_end > lo)
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(lo), "r"((uint32_t) (hi_end - lo)) : "memory");
    }
    pdl_wait();
    const int k0 = blockIdx.y * NT;
    float* const __restrict__ y = (hi ? y1 : y0) + (size_t) k0 * ldy;
    x += (size_t) k0 * ldx;
    n_tok = min(n_tok - k0, NT);
    float2 in[PPT][NT];
#pragma unroll
    for (int ii = 0; ii < PPT; ++ii)
#pragma unroll
        for (int k = 0; k < NT; ++k)
            in[ii][k] = k < n_tok ? reinterpret_cast<const float2*>(x + (size_t) k * ldx)[t + ii * BS] : make_float2(0.f, 0.f);
    uint32_t wd[R][PPT];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int ii = 0; ii < PPT; ++ii)
            wd[r][ii] = reinterpret_cast<const uint32_t*>(w + (size_t) min(r0 + r, n_out - 1) * N_IN)[t + ii * BS];
    float acc[P];
#pragma unroll
    for (int i = 0; i < P; ++i) acc[i] = 0.0f;
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int ii = 0; ii < PPT; ++ii) {
            const float a = f32_from_bf16((uint16_t) wd[r][ii]), b = f32_from_bf16((uint16_t) (wd[r][ii] >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                acc[r * NT + k] = __fmaf_rn(a, in[ii][k].x, acc[r * NT + k]);
                acc[r * NT + k] = __fmaf_rn(b, in[ii][k].y, acc[r * NT + k]);
            }
        }
    __shared__ float partials[P][S];   // [item][warp], a row of NW + 1: no bank conflicts either way
    const float v = mmvf_reduce_scatter<P>(acc, lane);
    if ((lane & ((1 << SH) - 1)) == 0) partials[lane >> SH][warp] = v;
    __syncthreads();
    if (warp == 0 && lane < R * NT) {
        // the original's second warp sum over its 32 partials (warps 0..NW-1, then zeros): each partial added to a zero
        // first, then the xor tree 4, 2, 1 (with six warps the seventh and eighth are zeros, and q + 0 is q)
        float q[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) q[i] = i < NW ? partials[lane][i] + 0.0f : 0.0f;
        const float e = NW == 8 ? ((q[0] + q[4]) + (q[2] + q[6])) + ((q[1] + q[5]) + (q[3] + q[7]))
                                : ((q[0] + q[4]) + q[2]) + ((q[1] + q[5]) + q[3]);
        const int r = lane / NT, k = lane % NT;
        if (k < n_tok && r0 + r < n_out) y[(size_t) k * ldy + r0 + r] = e;
    }
}

int sm_count() {
    static SmCountCache<> cache;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 1;
    }
    return cache.get(dev, [](int d, int& v) {
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    });
}

// The weight rows a block of the activation-stationary tile takes (8, 16 or 32): the fewest waves of blocks, times the rows a
// block walks plus, for the one-block-an-SM tile, what a wave spends loading its activations (about twelve rows' time); a tie
// takes the larger for the one-block-an-SM tile (it reads the activations fewer times) and the smaller for the three-block one.
int xs_pick(int64_t n_out, unsigned tiles, int blocks_per_sm) {
    const int64_t wave = (int64_t) blocks_per_sm * sm_count();
    int best = 8;
    int64_t best_cost = INT64_MAX;
    for (const int rb : {8, 16, 32}) {
        const int64_t blocks = ((n_out + rb - 1) / rb) * (int64_t) tiles;
        const int64_t cost = ((blocks + wave - 1) / wave) * (rb + (blocks_per_sm == 1 ? 12 : 0));
        if (cost < best_cost || (cost == best_cost && blocks_per_sm == 1)) best = rb, best_cost = cost;
    }
    return best;
}

// the 2048-wide tile's own pick: the smallest RB that keeps the grid to one wave (two blocks an SM), else 32
int xs_pick_2048(int64_t n_out, unsigned tiles) {
    const int64_t wave = 2 * (int64_t) sm_count();
    return ((n_out + 7) / 8) * (int64_t) tiles <= wave ? 8 : ((n_out + 15) / 16) * (int64_t) tiles <= wave ? 16 : 32;
}

template <int BS, int PPT, int MINB>
void launch_xs(int rb, const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy, int n_tok, int n_out, unsigned tiles,
               cudaStream_t st) {
    const dim3 g((unsigned) ((n_out + rb - 1) / rb), tiles);
    if (rb == 32) launch_pdl(bf16_f32_mmvf_xwide_kernel<BS, PPT, 32, MINB>, g, dim3(BS), 0, st, x, ldx, w, y, ldy, n_tok, n_out);
    else if (rb == 16) launch_pdl(bf16_f32_mmvf_xwide_kernel<BS, PPT, 16, MINB>, g, dim3(BS), 0, st, x, ldx, w, y, ldy, n_tok, n_out);
    else if (rb == 8) launch_pdl(bf16_f32_mmvf_xwide_kernel<BS, PPT, 8, MINB>, g, dim3(BS), 0, st, x, ldx, w, y, ldy, n_tok, n_out);
    else throw std::invalid_argument("bf16_gemv_fp32_mmvf_multi_rb: rb is 0, 8, 16 or 32");
}

// bf16_f32_mmvf_xs_kernel for n_in 384, 768, 1536 or 3072 and a window of up to 32 tokens, or n_in 5632 and up to 6
// (false: another shape, or x/w not aligned for its pair loads). Tile width NT and rows a block R: one token a row a
// block; few rows (<= sm_count): two-token tiles of four rows, more blocks for the same x; then wider tiles as the rows
// grow, and nine tokens as one tile where a second tile would read the weights again. A 5632-wide row keeps 11 pairs
// a thread, so its tiles stay at four tokens and a wider window reads its weights once in the plain kernel.
bool mmvf_xs(const float* x, int64_t ldx, const uint16_t* w0, float* y0, int64_t ldy0, int n0, const uint16_t* w1,
             float* y1, int64_t ldy1, int n1, int64_t n_in, int n_tok, cudaStream_t st) {
    if ((n_in != 384 && n_in != 768 && n_in != 1536 && n_in != 3072 && n_in != 5632) || n_tok < 1 ||
        n_tok > (n_in == 5632 ? 6 : 32) || (ldx & 1) != 0 || !x || !w0 || !y0 ||
        !w1 || !y1 || (reinterpret_cast<uintptr_t>(x) & 7u) != 0 || (reinterpret_cast<uintptr_t>(w0) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(w1) & 3u) != 0)
        return false;
    using Fn = void (*)(const float*, int64_t, const uint16_t*, float*, int64_t, int, const uint16_t*, float*, int64_t,
                        int, int, int);
    Fn fn = nullptr;
    int nt = 1, r = 1, bs = 192;
#define XS(BS, PPT, NT_, R_) (fn = bf16_f32_mmvf_xs_kernel<BS, PPT, NT_, R_>, nt = NT_, r = R_, bs = BS)
    if (n_in == 384) {
        if (n_tok == 1) XS(192, 1, 1, 8);
        else if (n_tok == 2) XS(192, 1, 2, 8);
        else if (n_tok <= 4) XS(192, 1, 4, 8);
        else if (n_tok == 9) XS(192, 1, 9, 3);
        else XS(192, 1, 8, 4);
    } else if (n_in == 768) {
        if (n_tok == 1) XS(192, 2, 1, 8);
        else if (n_tok == 2) XS(192, 2, 2, 8);
        else if (n_tok <= 4) XS(192, 2, 4, 4);
        else if (n_tok == 9) XS(192, 2, 9, 3);
        else XS(192, 2, 8, 4);
    } else if (n_in == 1536) {
        if (n_tok == 1) XS(256, 3, 1, 8);
        else if (n_tok == 2) XS(256, 3, 2, 8);
        else if (n_tok <= 4) XS(256, 3, 4, 4);
        else if (n_tok == 9) XS(256, 3, 9, 3);
        else XS(256, 3, 8, 4);
    } else if (n_in == 5632) {
        if (n_tok == 1) XS(256, 11, 1, 1);
        else if (n_tok == 2) XS(256, 11, 2, 2);
        else XS(256, 11, 4, 2);
    } else {
        const int n_out = n0 + n1, sms = sm_count();
        if (n_tok == 1) XS(256, 6, 1, 1);
        else if (n_tok == 2) XS(256, 6, 2, 2);
        else if (n_out <= sms) XS(256, 6, 2, 4);
        else if (n_out <= 4 * sms) {
            if (n_tok <= 4) XS(256, 6, 4, 4);
            else if (n_tok <= 8) XS(256, 6, 4, 8);
            else XS(256, 6, 5, 6);
        } else if (n_tok <= 4) XS(256, 6, 4, 2);
        else if (n_tok == 9) XS(256, 6, 9, 3);
        else XS(256, 6, 8, 2);
    }
#undef XS
    const int b0 = (n0 + r - 1) / r, b1 = (n1 + r - 1) / r;
    launch_pdl(fn, dim3((unsigned) (b0 + b1), (unsigned) ((n_tok + nt - 1) / nt)), dim3(bs), 0, st,
               x, ldx, w0, y0, ldy0, n0, n1 > 0 ? w1 : w0, n1 > 0 ? y1 : y0, n1 > 0 ? ldy1 : ldy0, n1, b0, n_tok);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf xs launch: ") + cudaGetErrorString(e));
    return true;
}

}  // namespace

void bf16_gemv_fp32_mmvf_multi_rb(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                                  int64_t n_in, int64_t n_out, int n_tok, int rb, void* stream) {
    if (rb < 0 && n_out > 0 && n_out <= std::numeric_limits<int>::max() &&
        mmvf_xs(x, ldx, w, y, ldy, (int) n_out, w, y, ldy, 0, n_in, n_tok, (cudaStream_t) stream))
        return;
    if (n_tok == 1 && ldy >= n_out) { bf16_gemv_fp32_mmvf(x, w, y, n_in, n_out, stream); return; }
    if (n_tok < 1 || n_in <= 0 || (n_in & 1) != 0 || n_out <= 0 || (ldx & 1) != 0 || x == nullptr ||
        w == nullptr || y == nullptr || (reinterpret_cast<uintptr_t>(x) & 7u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf_multi: even n_in/ldx, aligned pointers");
    const cudaStream_t st = (cudaStream_t) stream;
    // a window wider than one tile: tiles of 8 tokens side by side, two or four weight rows a block (each activation
    // row read once per block)
    const unsigned tiles = (unsigned) ((n_tok + 7) / 8);
    const int rows = tiles >= 4 ? 4 : 2;   // a window of up to 16 tokens: two weight rows a block, so a block reads each activation row once for both
    const int bs = mmvf_block_size(n_in);
    const bool g2048 = n_in == 2048 && bs == 256, g3072 = n_in == 3072 && bs == 256, g768 = n_in == 768 && bs == 192;
    if (rb > 0 && !(g2048 || g3072 || g768))
        throw std::invalid_argument("bf16_gemv_fp32_mmvf_multi_rb: no activation-stationary tile for this n_in");
    // a narrow product (under 512 weight rows) in a window the tiled kernel still takes two rows a block for (up to 24 tokens)
    // has too few blocks for the wide tile
    const bool narrow = rb < 0 && !g2048 && n_out < 512 && tiles < 4;
    if (rb != 0 && !narrow && (g2048 || g3072 || g768) && (tiles >= 2 || rb > 0)) {
        // one block a tile of eight tokens and RB weight rows, the tile's activations held in registers; the 2048-wide tile
        // runs two blocks an SM, the 3072-wide one block (its registers hold six pairs of eight rows), the 768-wide three
        int pick = rb;
        if (pick < 0) pick = g2048 ? xs_pick_2048(n_out, tiles) : xs_pick(n_out, tiles, g768 ? 3 : 1);
        if (g2048) {   // the original 2048-wide tile, as it was
            const dim3 g2((unsigned) ((n_out + pick - 1) / pick), tiles);
            if (pick == 32) launch_pdl(bf16_f32_mmvf_x2048_kernel<32>, g2, dim3(256), 0, st, x, ldx, w, y, ldy, n_tok, (int) n_out);
            else if (pick == 16) launch_pdl(bf16_f32_mmvf_x2048_kernel<16>, g2, dim3(256), 0, st, x, ldx, w, y, ldy, n_tok, (int) n_out);
            else if (pick == 8) launch_pdl(bf16_f32_mmvf_x2048_kernel<8>, g2, dim3(256), 0, st, x, ldx, w, y, ldy, n_tok, (int) n_out);
            else throw std::invalid_argument("bf16_gemv_fp32_mmvf_multi_rb: rb is 0, 8, 16 or 32");
        }
        else if (g3072) launch_xs<256, 6, 1>(pick, x, ldx, w, y, ldy, n_tok, (int) n_out, tiles, st);
        else launch_xs<192, 2, 3>(pick, x, ldx, w, y, ldy, n_tok, (int) n_out, tiles, st);
        const cudaError_t r2 = cudaGetLastError();
        if (r2 != cudaSuccess)
            throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi launch: ") + cudaGetErrorString(r2));
        return;
    }
    const dim3 grid((unsigned) ((n_out + rows - 1) / rows), tiles);
#define MMVF_M(N) case N: \
    if (tiles >= 4) launch_pdl(bf16_f32_mmvf_multi_kernel<N, 8, 4>, grid, dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, \
                               n_tok, (int) n_out); \
    else if (tiles > 1) launch_pdl(bf16_f32_mmvf_multi_kernel<N, 8, 2>, grid, dim3(N), 0, st, x, ldx, w, y, ldy, \
                                   (int) n_in, n_tok, (int) n_out); \
    else if (n_tok <= 4) launch_pdl(bf16_f32_mmvf_multi_kernel<N, 4, 2>, grid, dim3(N), 0, st, x, ldx, w, y, ldy, \
                                    (int) n_in, n_tok, (int) n_out); \
    else launch_pdl(bf16_f32_mmvf_multi_kernel<N, 8, 2>, grid, dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, \
                    (int) n_out); \
    break
    // The latent projections have complete pairs of output rows. Keep the single-token
    // reduction geometry and specialize the longer dot only on a full token tile.
    if (n_tok == 4 && n_in == 3072 && n_out == 768 && mmvf_block_size(n_in) == 256)
        launch_pdl(bf16_f32_mmvf_multi_kernel<256, 4, 2, 6, true>, grid, dim3(256), 0, st, x, ldx, w, y, ldy,
                   3072, n_tok, (int) n_out);
    else if (n_tok <= 4 && n_in == 768 && n_out == 3072 && mmvf_block_size(n_in) == 192)
        launch_pdl(bf16_f32_mmvf_multi_kernel<192, 4, 2, 2>, grid, dim3(192), 0, st, x, ldx, w, y, ldy, 768, n_tok, (int) n_out);
    else switch (mmvf_block_size(n_in)) {
        MMVF_M(32); MMVF_M(64); MMVF_M(96); MMVF_M(128);
        MMVF_M(160); MMVF_M(192); MMVF_M(224); MMVF_M(256);
    }
#undef MMVF_M
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi launch: ") + cudaGetErrorString(result));
}

void bf16_gemv_fp32_mmvf_multi(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                               int64_t n_in, int64_t n_out, int n_tok, void* stream) {
    bf16_gemv_fp32_mmvf_multi_rb(x, ldx, w, y, ldy, n_in, n_out, n_tok, -1, stream);
}

void bf16_gemv_fp32_mmvf(const float* x, const uint16_t* w, float* y,
                         int64_t n_in, int64_t n_out, void* stream) {
    if (n_in <= 0 || (n_in & 1) != 0 || n_in > std::numeric_limits<int>::max() ||
        n_out <= 0 || n_out > std::numeric_limits<int>::max())
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: require positive even n_in and positive n_out <= INT_MAX");
    if (x == nullptr || w == nullptr || y == nullptr ||
        (reinterpret_cast<uintptr_t>(x) & 7u) != 0 ||
        (reinterpret_cast<uintptr_t>(w) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(y) & 3u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: null or misaligned pointer");
    const cudaStream_t st = (cudaStream_t) stream;
#define MMVF_CASE(N) case N: \
    launch_pdl(bf16_f32_mmvf_kernel<N>, dim3((unsigned) n_out), dim3(N), 0, st, x, w, y, (int) n_in); break
    switch (mmvf_block_size(n_in)) {
        MMVF_CASE(32);
        MMVF_CASE(64);
        MMVF_CASE(96);
        MMVF_CASE(128);
        MMVF_CASE(160);
        MMVF_CASE(192);
        MMVF_CASE(224);
        MMVF_CASE(256);
    }
#undef MMVF_CASE
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf launch: ") + cudaGetErrorString(result));
}



void bf16_gemv_fp32_mmvf_cols(const float* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, int ncols,
                              void* stream) {
    // columns contiguous: the existing multi-row kernel (weight read once, each output bitwise its one-row call),
    // up to 8 rows per launch
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = ncols - c0 < 8 ? ncols - c0 : 8;
        if (nc == 1) bf16_gemv_fp32_mmvf(x + (size_t) c0 * n_in, w, y + (size_t) c0 * n_out, n_in, n_out, stream);
        else bf16_gemv_fp32_mmvf_multi(x + (size_t) c0 * n_in, n_in, w, y + (size_t) c0 * n_out, n_out, n_in, n_out, nc,
                                       stream);
    }
}

void bf16_gemv_fp32_mmvf_pair(const float* x, int64_t ldx, const uint16_t* w0, float* y0, int64_t ldy0, int64_t n0,
                              const uint16_t* w1, float* y1, int64_t ldy1, int64_t n1, int64_t n_in, int n_tok,
                              void* stream) {
    if (n_tok < 1 || n_in <= 0 || (n_in & 1) != 0 || n0 < 1 || n1 < 1 || n0 + n1 > std::numeric_limits<int>::max() ||
        (ldx & 1) != 0 || !x || !w0 || !w1 || !y0 || !y1 || (reinterpret_cast<uintptr_t>(x) & 7u) != 0 ||
        (reinterpret_cast<uintptr_t>(w0) & 3u) != 0 || (reinterpret_cast<uintptr_t>(w1) & 3u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf_pair: even n_in/ldx, aligned pointers, rows in both");
    const cudaStream_t st = (cudaStream_t) stream;
    if (mmvf_xs(x, ldx, w0, y0, ldy0, (int) n0, w1, y1, ldy1, (int) n1, n_in, n_tok, st)) return;
    const int n_out = (int) (n0 + n1);
    const unsigned tiles = (unsigned) ((n_tok + 7) / 8);
    if (tiles >= 2 && n_in == 2048 && mmvf_block_size(n_in) == 256) {
        const int64_t wave = 2 * (int64_t) sm_count();
        auto pair_blocks = [&](int rb) -> int64_t {
            return ((n0 + rb - 1) / rb + (n1 + rb - 1) / rb) * (int64_t) tiles;
        };
        const int rb = pair_blocks(8) <= wave ? 8 : pair_blocks(16) <= wave ? 16 : 32;
        const int b0_count = (int) ((n0 + rb - 1) / rb);
        const int b1_count = (int) ((n1 + rb - 1) / rb);
        const dim3 g2((unsigned) (b0_count + b1_count), tiles);
        if (rb == 32)
            launch_pdl(bf16_f32_mmvf_pair_x2048_kernel<32>, g2, dim3(256), 0, st, x, ldx, w0, y0, ldy0, (int) n0,
                       w1, y1, ldy1, (int) n1, b0_count, n_tok);
        else if (rb == 16)
            launch_pdl(bf16_f32_mmvf_pair_x2048_kernel<16>, g2, dim3(256), 0, st, x, ldx, w0, y0, ldy0, (int) n0,
                       w1, y1, ldy1, (int) n1, b0_count, n_tok);
        else
            launch_pdl(bf16_f32_mmvf_pair_x2048_kernel<8>, g2, dim3(256), 0, st, x, ldx, w0, y0, ldy0, (int) n0,
                       w1, y1, ldy1, (int) n1, b0_count, n_tok);
        const cudaError_t r2 = cudaGetLastError();
        if (r2 != cudaSuccess)
            throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_pair launch: ") + cudaGetErrorString(r2));
        return;
    }
    // one tile: as few rows a block as keep the launch to one wave; wider windows: the multi kernel's choice
    const int sms = sm_count();
    const int rows = tiles >= 4 ? 4 : tiles > 1 ? 2 : n_out <= sms ? 1 : n_out <= 2 * sms ? 2 : 4;
    const dim3 grid((unsigned) ((n_out + rows - 1) / rows), tiles);
    const int ni = (int) n_in, n0i = (int) n0, n1i = (int) n1;
#define MMVF_P(N, NT, R) launch_pdl(bf16_f32_mmvf_pair_kernel<N, NT, R>, grid, dim3(N), 0, st, x, ldx, w0, y0, ldy0, n0i, \
                                    w1, y1, ldy1, n1i, ni, n_tok)
#define MMVF_PR(N, NT) \
    if (rows == 4) MMVF_P(N, NT, 4); \
    else if (rows == 2) MMVF_P(N, NT, 2); \
    else MMVF_P(N, NT, 1);
#define MMVF_PC(N) case N: \
    if (n_tok == 1) { MMVF_PR(N, 1) } \
    else if (n_tok <= 4) { MMVF_PR(N, 4) } \
    else { MMVF_PR(N, 8) } \
    break
    switch (mmvf_block_size(n_in)) {
        MMVF_PC(32); MMVF_PC(64); MMVF_PC(96); MMVF_PC(128);
        MMVF_PC(160); MMVF_PC(192); MMVF_PC(224); MMVF_PC(256);
    }
#undef MMVF_PC
#undef MMVF_PR
#undef MMVF_P
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_pair launch: ") + cudaGetErrorString(result));
}

}  // namespace basalt::kernels
