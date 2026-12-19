#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>
#include <atomic>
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

// Exact final reduction over NW warp partials (NW = BLOCK_SIZE / 32, 1..8), bit-identical to mmvf_warp_sum over
// partials[0..31] with partials[NW..31] == 0.0f: XOR off=16 adds +0.0f (normalizing -0.0f to +0.0f), then off=4,2,1.
template <int NW>
__device__ __forceinline__ float mmvf_warps_reduce(const float* p) {
    if constexpr (NW == 1) return p[0];
    float q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) q[i] = i < NW ? (p[i] + 0.0f) : 0.0f;
    if constexpr (NW == 2) return q[0] + q[1];
    if constexpr (NW <= 4) return (q[0] + q[2]) + (q[1] + q[3]);
    return ((q[0] + q[4]) + (q[2] + q[6])) + ((q[1] + q[5]) + (q[3] + q[7]));
}

template <int BLOCK_SIZE>
__global__ void bf16_f32_mmvf_kernel(const float* x, const uint16_t* w,
                                    float* __restrict__ y, int n_in) {
    constexpr int NW = BLOCK_SIZE / 32;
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
    __shared__ float partials[NW + 1];
    float acc = 0.0f;
    for (int pair = t; pair < npairs; pair += BLOCK_SIZE) {
        const uint32_t weight = pair == t ? first_weight : weights2[pair];
        const float2 input = inputs2[pair];
        // Match the two ordered multiply-adds in ggml_cuda_mad, not a pair sum followed by one add.
        acc = __fmaf_rn(f32_from_bf16((uint16_t) weight), input.x, acc);
        acc = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), input.y, acc);
    }
    acc = mmvf_warp_sum(acc);
    if constexpr (NW > 1) {
        if ((t & 31) == 0) partials[t >> 5] = acc;
        __syncthreads();
        if (t == 0) y[blockIdx.x] = mmvf_warps_reduce<NW>(partials);
    } else {
        if (t == 0) y[blockIdx.x] = acc;
    }
}

// the same kernel for up to 8 activation rows a token tile (blockIdx.y: tile, tokens NT y ..) and R weight rows a block
// (blockIdx.x: rows R x ..): each weight row is read once per tile and each activation row once per block, and every
// (row, token) keeps its own accumulator with exactly the single-row kernel's order (pairs, two ordered FMAs, the same
// warp and block reductions), so each output is bit-identical to a bf16_f32_mmvf_kernel launch of its own.
template <int BLOCK_SIZE, int NT, int R>
__global__ void bf16_f32_mmvf_multi_kernel(const float* x, int64_t ldx, const uint16_t* w,
                                          float* __restrict__ y, int64_t ldy, int n_in, int n_tok, int n_out) {
    constexpr int NW = BLOCK_SIZE / 32;
    constexpr int P = R * NT;
    static_assert(P <= 32 && (P & (P - 1)) == 0, "the items of a block reduce as one warp's scatter");
    const int t = threadIdx.x;
    const int r0 = blockIdx.x * R, k0 = blockIdx.y * NT;
    const int npairs = n_in / 2;
    const uint32_t* wr[R];
    uint32_t first_weight[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int gr = r0 + r < n_out ? r0 + r : n_out - 1;
        wr[r] = reinterpret_cast<const uint32_t*>(w + (size_t) gr * n_in);
        first_weight[r] = t < npairs ? wr[r][t] : 0u;
        for (int pair = t + BLOCK_SIZE; pair < npairs; pair += BLOCK_SIZE)
            asm volatile("prefetch.global.L2 [%0];" ::"l"(wr[r] + pair));
    }
    pdl_wait();
    x += (size_t) k0 * ldx;
    y += (size_t) k0 * ldy;
    n_tok = min(n_tok - k0, NT);
    __shared__ float partials[P][NW + 1];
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
            const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                acc[r][k] = __fmaf_rn(w0, in[k].x, acc[r][k]);
                acc[r][k] = __fmaf_rn(w1, in[k].y, acc[r][k]);
            }
        }
    }
    float* flat = &acc[0][0];
    const float sum = mmvf_warp_scatter<P>(*reinterpret_cast<float(*)[P]>(flat));
    if constexpr (NW > 1) {
        const int lane = t & 31, warp = t >> 5;
        if (lane < P) partials[lane][warp] = sum;
        __syncthreads();
        if (t < P) {
            const int r = t / NT, k = t % NT;
            if (k < n_tok && r0 + r < n_out) y[(size_t) k * ldy + r0 + r] = mmvf_warps_reduce<NW>(partials[t]);
        }
    } else if (t < P) {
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

// Weight-stationary decode stage (N_IN = 2 * BS * PPT): stages all R * PPT uint32_t weight words in registers before
// pdl_wait (plain LDG.E, stays above ACQBULK), then sweeps n_tok activation rows in NT-token tiles keeping weights in
// registers (one HBM weight read for the whole decode window, high occupancy for small-K / T=1 decode).
// Bit-identical to bf16_f32_mmvf_kernel. x and w are non-__restrict__ so x stays below pdl_wait and w stays above it.
template <int BS, int PPT, int NT, int R>
__device__ void bf16_f32_mmvf_wstat_stage(const float* x, int64_t ldx, const uint16_t* w, float* __restrict__ y,
                                          int64_t ldy, int n_tok, int n_out, int bx) {
    constexpr int NW = BS / 32;
    constexpr int N_IN = 2 * BS * PPT;
    constexpr int P = R * NT;
    constexpr int S = 32 / P;
    static_assert(P <= 32 && (P & (P - 1)) == 0, "valid wstat tiling");

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int r0 = bx * R;

    uint32_t wd[R][PPT];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int gr = (R == 1) ? r0 : (r0 + r < n_out ? r0 + r : n_out - 1);
        const uint32_t* rw = reinterpret_cast<const uint32_t*>(w + (size_t) gr * N_IN);
#pragma unroll
        for (int ii = 0; ii < PPT; ++ii) wd[r][ii] = rw[t + ii * BS];
    }

    pdl_wait();

    if constexpr (NT <= 4) {
        // Single-tile path (n_tok <= NT): no outer k0 loop and single SMEM buffer.
        const int nt = (NT == 1) ? 1 : min(n_tok, NT);
        float acc[P];
#pragma unroll
        for (int i = 0; i < P; ++i) acc[i] = 0.0f;
#pragma unroll
        for (int ii = 0; ii < PPT; ++ii) {
            float2 in[NT];
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if constexpr (NT == 1)
                    in[k] = reinterpret_cast<const float2*>(x)[t + ii * BS];
                else
                    in[k] = k < nt ? reinterpret_cast<const float2*>(x + (size_t) k * ldx)[t + ii * BS]
                                   : make_float2(0.f, 0.f);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float w0 = f32_from_bf16((uint16_t) wd[r][ii]);
                const float w1 = f32_from_bf16((uint16_t) (wd[r][ii] >> 16));
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    acc[r * NT + k] = __fmaf_rn(w0, in[k].x, acc[r * NT + k]);
                    acc[r * NT + k] = __fmaf_rn(w1, in[k].y, acc[r * NT + k]);
                }
            }
        }
        const float sum = mmvf_reduce_scatter<P>(acc, lane);
        if constexpr (NW > 1) {
            __shared__ float partials[P][NW + 1];
            if ((lane & (S - 1)) == 0) partials[lane / S][warp] = sum;
            __syncthreads();
            pdl_launch_dependents();
            if (warp == 0 && lane < P) {
                const int r = lane / NT, k = lane % NT;
                if ((NT == 1 || k < nt) && (R == 1 || r0 + r < n_out))
                    y[(size_t) k * ldy + r0 + r] = mmvf_warps_reduce<NW>(partials[lane]);
            }
        } else if ((lane & (S - 1)) == 0) {
            const int item = lane / S;
            const int r = item / NT, k = item % NT;
            if ((NT == 1 || k < nt) && (R == 1 || r0 + r < n_out)) y[(size_t) k * ldy + r0 + r] = sum;
        }
    } else {
        __shared__ float partials[2][P][NW + 1];
        int buf = 0;
        for (int k0 = 0; k0 < n_tok; k0 += NT, buf ^= 1) {
            const int nt = min(n_tok - k0, NT);
            const float* xk = x + (size_t) k0 * ldx;
            float* yk = y + (size_t) k0 * ldy;
            float acc[P];
#pragma unroll
            for (int i = 0; i < P; ++i) acc[i] = 0.0f;
#pragma unroll
            for (int ii = 0; ii < PPT; ++ii) {
                float2 in[NT];
#pragma unroll
                for (int k = 0; k < NT; ++k)
                    in[k] = k < nt ? reinterpret_cast<const float2*>(xk + (size_t) k * ldx)[t + ii * BS]
                                   : make_float2(0.f, 0.f);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float w0 = f32_from_bf16((uint16_t) wd[r][ii]);
                    const float w1 = f32_from_bf16((uint16_t) (wd[r][ii] >> 16));
#pragma unroll
                    for (int k = 0; k < NT; ++k) {
                        acc[r * NT + k] = __fmaf_rn(w0, in[k].x, acc[r * NT + k]);
                        acc[r * NT + k] = __fmaf_rn(w1, in[k].y, acc[r * NT + k]);
                    }
                }
            }
            const float sum = mmvf_reduce_scatter<P>(acc, lane);
            if constexpr (NW > 1) {
                float* const pb = &partials[buf][0][0];
                if ((lane & (S - 1)) == 0) pb[(lane / S) * (NW + 1) + warp] = sum;
                __syncthreads();
                if (k0 + NT >= n_tok) pdl_launch_dependents();
                if (warp == 0 && lane < P) {
                    const int r = lane / NT, k = lane % NT;
                    if (k < nt && (R == 1 || r0 + r < n_out))
                        yk[(size_t) k * ldy + r0 + r] = mmvf_warps_reduce<NW>(pb + lane * (NW + 1));
                }
            } else if ((lane & (S - 1)) == 0) {
                const int item = lane / S;
                const int r = item / NT, k = item % NT;
                if (k < nt && (R == 1 || r0 + r < n_out)) yk[(size_t) k * ldy + r0 + r] = sum;
            }
        }
    }
}

template <int BS, int PPT, int NT, int R>
__global__ void __launch_bounds__(BS) bf16_f32_mmvf_wstat_kernel(const float* x, int64_t ldx, const uint16_t* w,
                                                                 float* __restrict__ y, int64_t ldy, int n_tok,
                                                                 int n_out) {
    bf16_f32_mmvf_wstat_stage<BS, PPT, NT, R>(x, ldx, w, y, ldy, n_tok, n_out, (int) blockIdx.x);
}

// X-stationary tiled decode stage (N_IN = 2 * BS * PPT): stages PRE weight rows before pdl_wait (plain LDG.E, stays
// above ACQBULK), loads NT activation rows once into registers in parallel after pdl_wait, and sweeps RB weight rows in
// groups of G rows using mmvf_reduce_scatter<G * NT>. Bit-identical to bf16_f32_mmvf_kernel.
template <int BS, int PPT, int NT, int G, int RB, int PRE>
__device__ void bf16_f32_mmvf_xstat_stage(const float* x, int64_t ldx, const uint16_t* w, float* __restrict__ y,
                                          int64_t ldy, int n_tok, int n_out, int bx, int by) {
    constexpr int NW = BS / 32;
    constexpr int N_IN = 2 * BS * PPT;
    constexpr int P = G * NT;
    constexpr int S = 32 / P;
    static_assert(RB % G == 0 && P <= 32 && (P & (P - 1)) == 0 && PRE >= 1 && PRE <= G, "valid xstat tiling");

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rbase = bx * RB;
    const int k0 = by * NT;

    uint32_t pre_w[PRE][PPT];
#pragma unroll
    for (int r = 0; r < PRE; ++r) {
        const int gr = (RB == 1) ? rbase : (rbase + r < n_out ? rbase + r : n_out - 1);
        const uint32_t* rw = reinterpret_cast<const uint32_t*>(w + (size_t) gr * N_IN);
        if constexpr (PPT == 6) {
            pre_w[r][0] = rw[t];
#pragma unroll
            for (int ii = 1; ii < PPT; ++ii) asm volatile("prefetch.global.L2 [%0];" ::"l"(rw + t + ii * BS));
        } else {
#pragma unroll
            for (int ii = 0; ii < PPT; ++ii) pre_w[r][ii] = rw[t + ii * BS];
        }
    }

    pdl_wait();

    if constexpr (PPT == 6) {
#pragma unroll
        for (int r = 0; r < PRE; ++r) {
            const int gr = (RB == 1) ? rbase : (rbase + r < n_out ? rbase + r : n_out - 1);
            const uint32_t* rw = reinterpret_cast<const uint32_t*>(w + (size_t) gr * N_IN);
#pragma unroll
            for (int ii = 1; ii < PPT; ++ii) pre_w[r][ii] = rw[t + ii * BS];
        }
    }

    x += (size_t) k0 * ldx;
    y += (size_t) k0 * ldy;
    const int nt = min(n_tok - k0, NT);

    float2 in[PPT][NT];
#pragma unroll
    for (int ii = 0; ii < PPT; ++ii) {
#pragma unroll
        for (int k = 0; k < NT; ++k)
            in[ii][k] = k < nt ? reinterpret_cast<const float2*>(x + (size_t) k * ldx)[t + ii * BS] : make_float2(0.f, 0.f);
    }

    if constexpr (RB == G) {
        float acc[P];
#pragma unroll
        for (int i = 0; i < P; ++i) acc[i] = 0.0f;
#pragma unroll
        for (int r = 0; r < G; ++r) {
            if (rbase + r >= n_out) break;
            uint32_t wd[PPT];
            if (r < PRE) {
#pragma unroll
                for (int ii = 0; ii < PPT; ++ii) wd[ii] = pre_w[r < PRE ? r : 0][ii];
            } else {
                const uint32_t* rw = reinterpret_cast<const uint32_t*>(w + (size_t) (rbase + r) * N_IN);
#pragma unroll
                for (int ii = 0; ii < PPT; ++ii) wd[ii] = rw[t + ii * BS];
            }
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
        __shared__ float partials[P][NW + 1];
        const float sum = mmvf_reduce_scatter<P>(acc, lane);
        if ((lane & (S - 1)) == 0) partials[lane / S][warp] = sum;
        __syncthreads();
        pdl_launch_dependents();
        if (warp == 0 && lane < P) {
            const int r = lane / NT, k = lane % NT;
            if (k < nt && (RB == 1 || rbase + r < n_out))
                y[(size_t) k * ldy + rbase + r] = mmvf_warps_reduce<NW>(partials[lane]);
        }
    } else {
        __shared__ float partials[2][P][NW + 1];
#pragma unroll 1
        for (int g = 0; g < RB / G; ++g) {
            const int r0 = rbase + g * G;
            if (r0 >= n_out) break;
            float acc[P];
#pragma unroll
            for (int i = 0; i < P; ++i) acc[i] = 0.0f;
#pragma unroll
            for (int r = 0; r < G; ++r) {
                if (r0 + r >= n_out) break;
                uint32_t wd[PPT];
                if (g == 0 && r < PRE) {
#pragma unroll
                    for (int ii = 0; ii < PPT; ++ii) wd[ii] = pre_w[r < PRE ? r : 0][ii];
                } else {
                    const uint32_t* rw = reinterpret_cast<const uint32_t*>(w + (size_t) (r0 + r) * N_IN);
#pragma unroll
                    for (int ii = 0; ii < PPT; ++ii) wd[ii] = rw[t + ii * BS];
                }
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
            const float sum = mmvf_reduce_scatter<P>(acc, lane);
            if ((lane & (S - 1)) == 0) pb[(lane / S) * (NW + 1) + warp] = sum;
            __syncthreads();
            if (g + 1 == RB / G || r0 + G >= n_out) pdl_launch_dependents();
            if (warp == 0 && lane < P) {
                const int r = lane / NT, k = lane % NT;
                if (k < nt && r0 + r < n_out)
                    y[(size_t) k * ldy + r0 + r] = mmvf_warps_reduce<NW>(pb + lane * (NW + 1));
            }
        }
    }
}

template <int BS, int PPT, int NT, int G, int RB, int PRE>
__global__ void __launch_bounds__(BS, 2) bf16_f32_mmvf_xstat_kernel(const float* x, int64_t ldx, const uint16_t* w,
                                                                    float* __restrict__ y, int64_t ldy, int n_tok,
                                                                    int n_out) {
    bf16_f32_mmvf_xstat_stage<BS, PPT, NT, G, RB, PRE>(x, ldx, w, y, ldy, n_tok, n_out, (int) blockIdx.x,
                                                       (int) blockIdx.y);
}

// Same x-stationary 2048-column tile for two weights sharing x:
// blocks [0, b0_count) cover (w0, y0, n0) and blocks [b0_count, b0_count + b1_count) cover (w1, y1, n1), so no block
// ever straddles the boundary and the inner loop has no per-row branch.
template <int RB>
__global__ void __launch_bounds__(256, 2) bf16_f32_mmvf_pair_x2048_kernel(const float* x, int64_t ldx,
                                                                           const uint16_t* w0,
                                                                           float* __restrict__ y0, int64_t ldy0, int n0,
                                                                           const uint16_t* w1,
                                                                           float* __restrict__ y1, int64_t ldy1, int n1,
                                                                           int b0_count, int n_tok) {
    const bool hi = (int) blockIdx.x >= b0_count;
    const uint16_t* const w = hi ? w1 : w0;
    const int64_t ldy = hi ? ldy1 : ldy0;
    float* const __restrict__ y = hi ? y1 : y0;
    const int bx = hi ? (int) blockIdx.x - b0_count : (int) blockIdx.x;
    const int n_out = hi ? n1 : n0;
    bf16_f32_mmvf_xstat_stage<256, 4, 8, 4, RB, 2>(x, ldx, w, y, ldy, n_tok, n_out, bx, (int) blockIdx.y);
}

// bf16_f32_mmvf_multi_kernel over two matrices of the same input width as one: rows [0, n0) are w0's into y0, rows
// [n0, n0 + n1) w1's into y1, R rows a block.  Each (row, token) keeps the single-row kernel's order exactly, so every
// output is bit-identical to its own bf16_f32_mmvf_kernel launch.
template <int BLOCK_SIZE, int NT, int R>
__global__ void bf16_f32_mmvf_pair_kernel(const float* x, int64_t ldx, const uint16_t* w0,
                                         float* __restrict__ y0, int64_t ldy0, int n0, const uint16_t* w1,
                                         float* __restrict__ y1, int64_t ldy1, int n1, int n_in, int n_tok) {
    constexpr int NW = BLOCK_SIZE / 32;
    constexpr int P = R * NT;
    static_assert(P <= 32 && (P & (P - 1)) == 0, "the items of a block reduce as one warp's scatter");
    const int t = threadIdx.x;
    const int r0 = blockIdx.x * R, k0 = blockIdx.y * NT;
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
    x += (size_t) k0 * ldx;
    n_tok = min(n_tok - k0, NT);
    __shared__ float partials[P][NW + 1];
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
    float* flat = &acc[0][0];
    const float sum = mmvf_warp_scatter<P>(*reinterpret_cast<float(*)[P]>(flat));
    if constexpr (NW > 1) {
        const int lane = t & 31, warp = t >> 5;
        if (lane < P) partials[lane][warp] = sum;
        __syncthreads();
        if (t < P) {
            const int r = t / NT, k = t % NT;
            const int g = r0 + r;
            if (g < n_out && k < n_tok) {
                const float out = mmvf_warps_reduce<NW>(partials[t]);
                if (g < n0) y0[(size_t) (k0 + k) * ldy0 + g] = out;
                else y1[(size_t) (k0 + k) * ldy1 + (g - n0)] = out;
            }
        }
    } else if (t < P) {
        const int r = t / NT, k = t % NT;
        const int g = r0 + r;
        if (g < n_out && k < n_tok) {
            if (g < n0) y0[(size_t) (k0 + k) * ldy0 + g] = sum;
            else y1[(size_t) (k0 + k) * ldy1 + (g - n0)] = sum;
        }
    }
}

int sm_count(cudaStream_t stream) {
    static std::atomic<int> sms[64];
    int dev = -1;
#if CUDART_VERSION >= 12080
    if (stream != nullptr && stream != cudaStreamLegacy && stream != cudaStreamPerThread) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const cudaError_t ce = cudaStreamIsCapturing(stream, &cap);
        if (ce == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
            if (cudaStreamGetDevice(stream, &dev) != cudaSuccess) {
                (void) cudaGetLastError();
                dev = -1;
            }
        } else if (ce != cudaSuccess) {
            (void) cudaGetLastError();
        }
    }
#else
    (void) stream;
#endif
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 1;
    }
    if (dev < 0 || dev >= 64) return 1;
    int v = sms[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int attr = 0;
        if (cudaDeviceGetAttribute(&attr, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && attr > 0) v = attr;
        else {
            (void) cudaGetLastError();
            v = 1;
        }
        sms[dev].store(v, std::memory_order_release);
    }
    return v;
}

bool try_launch_fast(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy, int64_t n_in,
                     int64_t n_out, int n_tok, cudaStream_t st) {
    const int sms = sm_count(st);
    const unsigned tiles = (unsigned) ((n_tok + 7) / 8);
    if (n_in == 768) {
        if (n_tok == 1) {
            if (n_out >= 4 * sms)
                launch_pdl(bf16_f32_mmvf_wstat_kernel<192, 2, 1, 4>, dim3((unsigned) ((n_out + 3) / 4)), dim3(192), 0,
                           st, x, ldx, w, y, ldy, n_tok, (int) n_out);
            else if (n_out >= 2 * sms)
                launch_pdl(bf16_f32_mmvf_wstat_kernel<192, 2, 1, 2>, dim3((unsigned) ((n_out + 1) / 2)), dim3(192), 0,
                           st, x, ldx, w, y, ldy, n_tok, (int) n_out);
            else
                launch_pdl(bf16_f32_mmvf_wstat_kernel<192, 2, 1, 1>, dim3((unsigned) n_out), dim3(192), 0, st, x, ldx, w,
                           y, ldy, n_tok, (int) n_out);
            return true;
        }
        if (n_tok <= 4) {
            if (n_out >= 4 * sms)
                launch_pdl(bf16_f32_mmvf_wstat_kernel<192, 2, 4, 4>, dim3((unsigned) ((n_out + 3) / 4)), dim3(192), 0,
                           st, x, ldx, w, y, ldy, n_tok, (int) n_out);
            else if (n_out >= 2 * sms)
                launch_pdl(bf16_f32_mmvf_wstat_kernel<192, 2, 4, 2>, dim3((unsigned) ((n_out + 1) / 2)), dim3(192), 0,
                           st, x, ldx, w, y, ldy, n_tok, (int) n_out);
            else
                launch_pdl(bf16_f32_mmvf_wstat_kernel<192, 2, 4, 1>, dim3((unsigned) n_out), dim3(192), 0, st, x, ldx, w,
                           y, ldy, n_tok, (int) n_out);
            return true;
        }
        if (n_tok <= 64) {
            if (n_out >= 4 * sms)
                launch_pdl(bf16_f32_mmvf_wstat_kernel<192, 2, 8, 4>, dim3((unsigned) ((n_out + 3) / 4)), dim3(192), 0,
                           st, x, ldx, w, y, ldy, n_tok, (int) n_out);
            else if (n_out >= 2 * sms)
                launch_pdl(bf16_f32_mmvf_wstat_kernel<192, 2, 8, 2>, dim3((unsigned) ((n_out + 1) / 2)), dim3(192), 0,
                           st, x, ldx, w, y, ldy, n_tok, (int) n_out);
            else
                launch_pdl(bf16_f32_mmvf_wstat_kernel<192, 2, 8, 1>, dim3((unsigned) n_out), dim3(192), 0, st, x, ldx, w,
                           y, ldy, n_tok, (int) n_out);
            return true;
        }
        return false;
    }
    if (n_in == 3072) {
        if (n_tok == 1) return false;
        if (n_tok <= 4) {
            if (n_out <= sms)
                launch_pdl(bf16_f32_mmvf_xstat_kernel<256, 6, 4, 1, 1, 1>, dim3((unsigned) n_out, 1), dim3(256), 0, st, x,
                           ldx, w, y, ldy, n_tok, (int) n_out);
            else
                launch_pdl(bf16_f32_mmvf_xstat_kernel<256, 6, 4, 2, 2, 2>, dim3((unsigned) ((n_out + 1) / 2), 1),
                           dim3(256), 0, st, x, ldx, w, y, ldy, n_tok, (int) n_out);
            return true;
        }
        const int64_t t1 = n_out * (int64_t) tiles;
        const int64_t t2 = ((n_out + 1) / 2) * (int64_t) tiles;
        const int64_t t4 = ((n_out + 3) / 4) * (int64_t) tiles;
        if (t1 <= sms)
            launch_pdl(bf16_f32_mmvf_xstat_kernel<256, 6, 8, 1, 1, 1>, dim3((unsigned) n_out, tiles), dim3(256), 0, st, x,
                       ldx, w, y, ldy, n_tok, (int) n_out);
        else if (t2 <= sms)
            launch_pdl(bf16_f32_mmvf_xstat_kernel<256, 6, 8, 2, 2, 2>, dim3((unsigned) ((n_out + 1) / 2), tiles),
                       dim3(256), 0, st, x, ldx, w, y, ldy, n_tok, (int) n_out);
        else if (t4 <= sms + sms / 4)
            launch_pdl(bf16_f32_mmvf_xstat_kernel<256, 6, 8, 2, 4, 1>, dim3((unsigned) ((n_out + 3) / 4), tiles),
                       dim3(256), 0, st, x, ldx, w, y, ldy, n_tok, (int) n_out);
        else
            launch_pdl(bf16_f32_mmvf_xstat_kernel<256, 6, 8, 2, 8, 1>, dim3((unsigned) ((n_out + 7) / 8), tiles),
                       dim3(256), 0, st, x, ldx, w, y, ldy, n_tok, (int) n_out);
        return true;
    }
    if (n_in == 2048) {
        if (n_tok == 1) {
            launch_pdl(bf16_f32_mmvf_wstat_kernel<256, 4, 1, 1>, dim3((unsigned) n_out), dim3(256), 0, st, x, ldx, w, y,
                       ldy, n_tok, (int) n_out);
            return true;
        }
        if (n_tok <= 4) {
            if (n_out <= sms)
                launch_pdl(bf16_f32_mmvf_xstat_kernel<256, 4, 4, 1, 1, 1>, dim3((unsigned) n_out, 1), dim3(256), 0, st, x,
                           ldx, w, y, ldy, n_tok, (int) n_out);
            else if (n_out <= 2 * sms)
                launch_pdl(bf16_f32_mmvf_xstat_kernel<256, 4, 4, 2, 2, 2>, dim3((unsigned) ((n_out + 1) / 2), 1),
                           dim3(256), 0, st, x, ldx, w, y, ldy, n_tok, (int) n_out);
            else
                launch_pdl(bf16_f32_mmvf_xstat_kernel<256, 4, 4, 4, 4, 4>, dim3((unsigned) ((n_out + 3) / 4), 1),
                           dim3(256), 0, st, x, ldx, w, y, ldy, n_tok, (int) n_out);
            return true;
        }
        const int64_t wave = 2 * (int64_t) sms;
        if (n_out * (int64_t) tiles <= sms)
            launch_pdl(bf16_f32_mmvf_xstat_kernel<256, 4, 8, 1, 1, 1>, dim3((unsigned) n_out, tiles), dim3(256), 0, st, x,
                       ldx, w, y, ldy, n_tok, (int) n_out);
        else if (((n_out + 3) / 4) * (int64_t) tiles <= wave)
            launch_pdl(bf16_f32_mmvf_xstat_kernel<256, 4, 8, 4, 4, 2>, dim3((unsigned) ((n_out + 3) / 4), tiles),
                       dim3(256), 0, st, x, ldx, w, y, ldy, n_tok, (int) n_out);
        else if (((n_out + 7) / 8) * (int64_t) tiles <= wave)
            launch_pdl(bf16_f32_mmvf_xstat_kernel<256, 4, 8, 4, 8, 2>, dim3((unsigned) ((n_out + 7) / 8), tiles),
                       dim3(256), 0, st, x, ldx, w, y, ldy, n_tok, (int) n_out);
        else if (((n_out + 15) / 16) * (int64_t) tiles <= wave)
            launch_pdl(bf16_f32_mmvf_xstat_kernel<256, 4, 8, 4, 16, 2>, dim3((unsigned) ((n_out + 15) / 16), tiles),
                       dim3(256), 0, st, x, ldx, w, y, ldy, n_tok, (int) n_out);
        else
            launch_pdl(bf16_f32_mmvf_xstat_kernel<256, 4, 8, 4, 32, 2>, dim3((unsigned) ((n_out + 31) / 32), tiles),
                       dim3(256), 0, st, x, ldx, w, y, ldy, n_tok, (int) n_out);
        return true;
    }
    return false;
}

}  // namespace

void bf16_gemv_fp32_mmvf_multi(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                               int64_t n_in, int64_t n_out, int n_tok, void* stream) {
    if (n_tok == 1 && ldy >= n_out) { bf16_gemv_fp32_mmvf(x, w, y, n_in, n_out, stream); return; }
    if (n_tok < 1 || n_in <= 0 || (n_in & 1) != 0 || n_out <= 0 || (ldx & 1) != 0 || x == nullptr ||
        w == nullptr || y == nullptr || (reinterpret_cast<uintptr_t>(x) & 7u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf_multi: even n_in/ldx, aligned pointers");
    const cudaStream_t st = (cudaStream_t) stream;
    if (try_launch_fast(x, ldx, w, y, ldy, n_in, n_out, n_tok, st)) {
        const cudaError_t r2 = cudaGetLastError();
        if (r2 != cudaSuccess)
            throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi launch: ") + cudaGetErrorString(r2));
        return;
    }
    const unsigned tiles = (unsigned) ((n_tok + 7) / 8);
    const int sms = sm_count(st);
    const int rows = tiles >= 4 ? 4 : tiles > 1 ? 2 : (n_out <= sms ? 1 : 2);
    const dim3 grid((unsigned) ((n_out + rows - 1) / rows), tiles);
#define MMVF_M(N) case N: \
    if (tiles >= 4) launch_pdl(bf16_f32_mmvf_multi_kernel<N, 8, 4>, grid, dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, \
                               n_tok, (int) n_out); \
    else if (tiles > 1) launch_pdl(bf16_f32_mmvf_multi_kernel<N, 8, 2>, grid, dim3(N), 0, st, x, ldx, w, y, ldy, \
                                   (int) n_in, n_tok, (int) n_out); \
    else if (n_tok <= 4) { \
        if (rows == 1) launch_pdl(bf16_f32_mmvf_multi_kernel<N, 4, 1>, grid, dim3(N), 0, st, x, ldx, w, y, ldy, \
                                  (int) n_in, n_tok, (int) n_out); \
        else launch_pdl(bf16_f32_mmvf_multi_kernel<N, 4, 2>, grid, dim3(N), 0, st, x, ldx, w, y, ldy, \
                        (int) n_in, n_tok, (int) n_out); \
    } else { \
        if (rows == 1) launch_pdl(bf16_f32_mmvf_multi_kernel<N, 8, 1>, grid, dim3(N), 0, st, x, ldx, w, y, ldy, \
                                  (int) n_in, n_tok, (int) n_out); \
        else launch_pdl(bf16_f32_mmvf_multi_kernel<N, 8, 2>, grid, dim3(N), 0, st, x, ldx, w, y, ldy, \
                        (int) n_in, n_tok, (int) n_out); \
    } \
    break
    switch (mmvf_block_size(n_in)) {
        MMVF_M(32); MMVF_M(64); MMVF_M(96); MMVF_M(128);
        MMVF_M(160); MMVF_M(192); MMVF_M(224); MMVF_M(256);
    }
#undef MMVF_M
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi launch: ") + cudaGetErrorString(result));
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
    if (try_launch_fast(x, n_in, w, y, n_out, n_in, n_out, 1, st)) {
        const cudaError_t result = cudaGetLastError();
        if (result != cudaSuccess)
            throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf launch: ") + cudaGetErrorString(result));
        return;
    }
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
    const int n_out = (int) (n0 + n1);
    const unsigned tiles = (unsigned) ((n_tok + 7) / 8);
    const int sms = sm_count(st);
    if (tiles >= 2 && n_in == 2048 && mmvf_block_size(n_in) == 256) {
        const int64_t wave = 2 * (int64_t) sms;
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
