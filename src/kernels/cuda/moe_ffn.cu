// src/kernels/cuda/moe_ffn.cu - the routed-expert FFN steps of moe_ffn.hpp.
//
// The expert products run on INT8 dot products (dp4a): the activations are rounded to INT8 with a scale per 16 values, in the
// order the weights' nibbles come (so a 32-bit word of weights meets four activations per half), and an E2M1 code becomes
// twice its value as an INT8 through two byte permutes.  A group's integer sum scales by the weight's UE4M3 scale, half
// (for the doubled codes) and the activation scale; the tensor scale applies once at the end.
#include "basalt/kernels/moe_ffn.hpp"

#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>

namespace basalt::kernels::moe {
namespace {

constexpr int kWarps = 4;              // warps of an expert-product block
constexpr int kRowsPerWarp = 4;        // output rows a warp computes
constexpr int kRowsPerBlock = kWarps * kRowsPerWarp;
constexpr int kMaxExperts = 512;       // top_k's shared probabilities
constexpr int kMaxUsed = 16;

// the value of a UE4M3 code (the codes of finite scales: below 127): 2^-9 m for the subnormals, (8 + m) 2^(e - 10) else
__device__ __forceinline__ float ue4m3(unsigned c) {
    const unsigned e = c >> 3, m = c & 7;
    return e == 0 ? (float) m * (1.0f / 512.0f) : (float) (8 + m) * __int_as_float((int) ((e + 117) << 23));
}

__device__ __forceinline__ float silu(float x) { return x / (1.0f + __expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// warp_sum of N values at once (N a power of two up to 32), every sum's tree warp_sum's (lane l with l ^ 16, then ^ 8,
// ^ 4, ^ 2, ^ 1; each add the same pair of operands): while values remain, a level's lanes keep half of them, the half
// their bit picks, and add the partner's; past that the one value goes on as in warp_sum. Lane l ends with the sum of
// value sum_index<N>(l).
template <int N> __device__ __forceinline__ float warp_sums(float (&v)[N]) {
    const int lane = threadIdx.x & 31;
    int n = N;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        if (n > 1) {
            const bool hi = lane & o;
#pragma unroll
            for (int j = 0; j < N / 2; ++j) {
                if (j >= n / 2) break;
                const float send = hi ? v[j] : v[j + n / 2], keep = hi ? v[j + n / 2] : v[j];
                v[j] = keep + __shfl_xor_sync(0xffffffffu, send, o);
            }
            n /= 2;
        } else {
            v[0] += __shfl_xor_sync(0xffffffffu, v[0], o);
        }
    }
    return v[0];
}
template <int N> __device__ __forceinline__ int sum_index(int lane) {
    int j = 0, n = N;
    for (int o = 16; o > 0 && n > 1; o >>= 1, n /= 2)
        if (lane & o) j += n / 2;
    return j;
}

// four E2M1 codes (the nibbles of the low 16 bits of h, the lowest first) as four INT8 holding twice their values
__device__ __forceinline__ int e2m1x4_s8(unsigned h) {
    const unsigned mag = __byte_perm(0x03020100u, 0x0C080604u, h & 0x7777u);                    // 0 1 2 3 | 4 6 8 12
    const unsigned neg = __byte_perm(0x0000FF00u, 0u, (h >> 3) & 0x1111u);                      // 0xFF where the sign is set
    return (int) __vsub4(mag ^ neg, neg);
}

// one 16-value group's integer dot product: its two code words against 16 INT8 activations in the weights' nibble order
__device__ __forceinline__ int group_dot(unsigned wa, unsigned wb, const int* __restrict__ xq4) {
    int acc = __dp4a(e2m1x4_s8(wa & 0xFFFFu), xq4[0], 0);
    acc = __dp4a(e2m1x4_s8(wa >> 16), xq4[1], acc);
    acc = __dp4a(e2m1x4_s8(wb & 0xFFFFu), xq4[2], acc);
    return __dp4a(e2m1x4_s8(wb >> 16), xq4[3], acc);
}

// Rows of `cols` values (cols / 64 blocks of 36 bytes) of x against the activations in shared memory (INT8 in the nibble
// order, a scale per group), one block a lane.
__device__ __forceinline__ float row_dot(const uint8_t* __restrict__ row, int blocks, const int8_t* xq, const float* xs, int lane) {
    float sum = 0.0f;
    for (int b = lane; b < blocks; b += 32) {
        const uint32_t* w = reinterpret_cast<const uint32_t*>(row + (size_t) b * 36);
        uint32_t v[9];
#pragma unroll
        for (int i = 0; i < 9; ++i) v[i] = w[i];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int gi = group_dot(v[1 + 2 * s], v[2 + 2 * s], reinterpret_cast<const int*>(xq + 64 * b + 16 * s));
            sum += (float) gi * (ue4m3((v[0] >> (8 * s)) & 0xFF) * 0.5f * xs[4 * b + s]);
        }
    }
    return warp_sum(sum);
}

// 16 values (16-byte aligned) rounded to INT8 with their scale amax / 127, stored in the order v0 v8 v1 v9, then the same pairs up to v7 v15
__device__ __forceinline__ void quantize_group(const float* __restrict__ x16, int8_t* __restrict__ q16, float* __restrict__ scale) {
    float v[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 f = reinterpret_cast<const float4*>(x16)[i];
        v[4 * i] = f.x; v[4 * i + 1] = f.y; v[4 * i + 2] = f.z; v[4 * i + 3] = f.w;
    }
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
    *scale = amax / 127.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    uint32_t out[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t word = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int slot = 4 * w + b, src = (slot & 1) ? (slot >> 1) + 8 : (slot >> 1);
            word |= (uint32_t) (uint8_t) (int8_t) __float2int_rn(v[src] * inv) << (8 * b);
        }
        out[w] = word;
    }
    *reinterpret_cast<uint4*>(q16) = make_uint4(out[0], out[1], out[2], out[3]);
}

// The routed experts' chain (router, top-k, quantize, gate/up, down) runs as programmatic dependents: each kernel waits for
// the one before it first (the router after loading its constant weights), then lets the next start.
__global__ void quantize_kernel(const float* __restrict__ x, int groups, int8_t* __restrict__ q, float* __restrict__ s) {
    pdl_wait();
    pdl_launch_dependents();
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g < groups) quantize_group(x + (size_t) g * 16, q + (size_t) g * 16, s + g);
}

// gate and up of expert idx[p] over x_t: a block computes kRowsPerBlock output rows (a warp kRowsPerWarp of them, both matrices)
__global__ void __launch_bounds__(32 * kWarps) gate_up_kernel(Experts e, const int8_t* __restrict__ xq, const float* __restrict__ xs,
                                                              const int32_t* __restrict__ idx, int n_used, float* __restrict__ h) {
    extern __shared__ __align__(16) unsigned char smem[];
    pdl_wait();
    pdl_launch_dependents();
    int8_t* sq = reinterpret_cast<int8_t*>(smem);
    float* ss = reinterpret_cast<float*>(smem + e.hidden);
    const int p = blockIdx.y, t = p / n_used, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int i = threadIdx.x; i < e.hidden / 16; i += blockDim.x) reinterpret_cast<uint4*>(sq)[i] = reinterpret_cast<const uint4*>(xq + (size_t) t * e.hidden)[i];
    for (int i = threadIdx.x; i < e.hidden / 16; i += blockDim.x) ss[i] = xs[(size_t) t * (e.hidden / 16) + i];
    __syncthreads();
    const uint8_t* blob = e.base + (size_t) idx[p] * e.blob;
    const size_t row_bytes = (size_t) (e.hidden / 64) * 36, mat = (size_t) e.ff * row_bytes;
    const float* tail = reinterpret_cast<const float*>(blob + 3 * mat);
    const float s_gate = tail[0], s_up = tail[1];
#pragma unroll
    for (int j = 0; j < kRowsPerWarp; ++j) {
        const int r = blockIdx.x * kRowsPerBlock + warp * kRowsPerWarp + j;
        if (r >= e.ff) break;
        const float g = row_dot(blob + (size_t) r * row_bytes, e.hidden / 64, sq, ss, lane) * s_gate;
        const float u = row_dot(blob + mat + (size_t) r * row_bytes, e.hidden / 64, sq, ss, lane) * s_up;
        if (lane == 0) h[(size_t) p * e.ff + r] = silu(g) * u;
    }
}

// down of expert idx[p] over h_p (rounded to INT8 here, once per block): a lane a group of 16 of the ff inputs
__global__ void __launch_bounds__(32 * kWarps) down_kernel(Experts e, const float* __restrict__ h, const int32_t* __restrict__ idx,
                                                           float* __restrict__ y) {
    extern __shared__ __align__(16) unsigned char smem[];
    pdl_wait();
    pdl_launch_dependents();
    int8_t* sq = reinterpret_cast<int8_t*>(smem);
    float* ss = reinterpret_cast<float*>(smem + e.ff);
    const int p = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (threadIdx.x < e.ff / 16) quantize_group(h + (size_t) p * e.ff + 16 * threadIdx.x, sq + 16 * threadIdx.x, ss + threadIdx.x);
    __syncthreads();
    const uint8_t* blob = e.base + (size_t) idx[p] * e.blob;
    const size_t gu_row = (size_t) (e.hidden / 64) * 36, row_bytes = (size_t) (e.ff / 64) * 36;
    const uint8_t* down = blob + 2 * (size_t) e.ff * gu_row;
    const float s_down = reinterpret_cast<const float*>(down + (size_t) e.hidden * row_bytes)[2];
#pragma unroll
    for (int j = 0; j < kRowsPerWarp; ++j) {
        const int c = blockIdx.x * kRowsPerBlock + warp * kRowsPerWarp + j;
        if (c >= e.hidden) break;
        float sum = 0.0f;
        for (int g = lane; g < e.ff / 16; g += 32) {
            const uint8_t* blk = down + (size_t) c * row_bytes + (size_t) (g >> 2) * 36;
            const unsigned sc = (unsigned) blk[g & 3];
            const uint32_t* w = reinterpret_cast<const uint32_t*>(blk + 4 + 8 * (g & 3));
            const int gi = group_dot(w[0], w[1], reinterpret_cast<const int*>(sq + 16 * g));
            sum += (float) gi * (ue4m3(sc) * 0.5f * ss[g]);
        }
        sum = warp_sum(sum);
        if (lane == 0) y[(size_t) p * e.hidden + c] = sum * s_down;
    }
}

// ---- the grouped forms: an expert's rows once against each of its pairs, every pair's sums as gate_up's and down's


constexpr int kPairChunk = 8;          // the grouped kernels' work item: up to this many pairs of one expert

// a block: each expert's count and the first entry of its run, then each pair into its expert's run (the order within a
// run is free: a pair's sums never meet another's) and the work items: chunk q of expert e as e | q << 9, every expert's
// chunks in expert order, their count first
__global__ void __launch_bounds__(kMaxExperts) group_pairs_kernel(const int32_t* __restrict__ idx, int pairs, int n_expert,
                                                                  int32_t* __restrict__ bounds, int32_t* __restrict__ pair,
                                                                  int32_t* __restrict__ items) {
    __shared__ int32_t cnt[kMaxExperts], cur[kMaxExperts], wsum[kMaxExperts / 32], wch[kMaxExperts / 32];
    pdl_wait();
    pdl_launch_dependents();
    const int e = threadIdx.x, lane = e & 31, w = e >> 5;
    cnt[e] = 0;
    __syncthreads();
    for (int i = e; i < pairs; i += blockDim.x) atomicAdd(&cnt[idx[i]], 1);
    __syncthreads();
    const int c = e < n_expert ? cnt[e] : 0, ch = (c + kPairChunk - 1) / kPairChunk;
    int incl = c, ci = ch;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, incl, o), u = __shfl_up_sync(0xffffffffu, ci, o);
        if (lane >= o) { incl += v; ci += u; }
    }
    if (lane == 31) { wsum[w] = incl; wch[w] = ci; }
    __syncthreads();
    int base = 0, cbase = 0;
    for (int k = 0; k < w; ++k) { base += wsum[k]; cbase += wch[k]; }
    const int first = base + incl - c, cfirst = cbase + ci - ch;
    cur[e] = first;
    if (e < n_expert) {
        bounds[e] = first;
        for (int q = 0; q < ch; ++q) items[1 + cfirst + q] = e | (q << 9);
    }
    if (e == n_expert - 1) {
        bounds[n_expert] = first + c;
        items[0] = cfirst + ch;
    }
    __syncthreads();
    for (int i = e; i < pairs; i += blockDim.x) pair[atomicAdd(&cur[idx[i]], 1)] = i;
}

// one 16-value group's integer dot product from its four converted weight words (group_dot's, the same order)
__device__ __forceinline__ int group_dot_s8(const int (&w)[4], const int* __restrict__ xq4) {
    int acc = __dp4a(w[0], xq4[0], 0);
    acc = __dp4a(w[1], xq4[1], acc);
    acc = __dp4a(w[2], xq4[2], acc);
    return __dp4a(w[3], xq4[3], acc);
}


// gate_up for work item blockIdx.y (up to kPairChunk pairs of one expert): a block kRowsPerBlock output rows as
// gate_up_kernel's, each warp's rows' words read and converted once for the item's pairs; each pair's sums formed as gate_up_kernel forms
// them (a lane its blocks' group terms in order, then the warp's butterfly)
__global__ void __launch_bounds__(32 * kWarps) gate_up_grouped_kernel(Experts e, const int8_t* __restrict__ xq,
                                                                      const float* __restrict__ xs, const int32_t* __restrict__ bounds,
                                                                      const int32_t* __restrict__ pair, const int32_t* __restrict__ items,
                                                                      int n_used, float* __restrict__ h) {
    extern __shared__ __align__(16) unsigned char smem[];
    pdl_wait();
    pdl_launch_dependents();
    if ((int) blockIdx.y >= items[0]) return;
    const int item = items[1 + blockIdx.y], ex = item & 511;
    const int b0 = bounds[ex] + (item >> 9) * kPairChunk, b1 = min(b0 + kPairChunk, bounds[ex + 1]);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int hq = e.hidden, hs = e.hidden / 16;
    int8_t* sq = reinterpret_cast<int8_t*>(smem);
    float* ss = reinterpret_cast<float*>(smem + (size_t) kPairChunk * hq);
    const uint8_t* blob = e.base + (size_t) ex * e.blob;
    const size_t row_bytes = (size_t) (e.hidden / 64) * 36, mat = (size_t) e.ff * row_bytes;
    const float* tail = reinterpret_cast<const float*>(blob + 3 * mat);
    const float s_gate = tail[0], s_up = tail[1];
    const int blocks = e.hidden / 64;
    for (int c0 = b0; c0 < b1; c0 += kPairChunk) {
        const int n = min(kPairChunk, b1 - c0);
        __syncthreads();
        for (int i = 0; i < n; ++i) {
            const int t = pair[c0 + i] / n_used;
            for (int j = threadIdx.x; j < hq / 16; j += blockDim.x)
                reinterpret_cast<uint4*>(sq + (size_t) i * hq)[j] = reinterpret_cast<const uint4*>(xq + (size_t) t * hq)[j];
            for (int j = threadIdx.x; j < hs; j += blockDim.x) ss[i * hs + j] = xs[(size_t) t * hs + j];
        }
        __syncthreads();
#pragma unroll 1
        for (int jr = 0; jr < kRowsPerWarp; ++jr) {
            const int r = blockIdx.x * kRowsPerBlock + warp * kRowsPerWarp + jr;
            if (r >= e.ff) break;
            float sg[kPairChunk], su[kPairChunk];
#pragma unroll
            for (int i = 0; i < kPairChunk; ++i) sg[i] = su[i] = 0.0f;
            for (int b = lane; b < blocks; b += 32) {
                const uint32_t* wg = reinterpret_cast<const uint32_t*>(blob + (size_t) r * row_bytes + (size_t) b * 36);
                const uint32_t* wu = reinterpret_cast<const uint32_t*>(blob + mat + (size_t) r * row_bytes + (size_t) b * 36);
                uint32_t vg[9], vu[9];
#pragma unroll
                for (int k = 0; k < 9; ++k) { vg[k] = wg[k]; vu[k] = wu[k]; }
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int cg[4] = {e2m1x4_s8(vg[1 + 2 * s] & 0xFFFFu), e2m1x4_s8(vg[1 + 2 * s] >> 16),
                                       e2m1x4_s8(vg[2 + 2 * s] & 0xFFFFu), e2m1x4_s8(vg[2 + 2 * s] >> 16)};
                    const int cu[4] = {e2m1x4_s8(vu[1 + 2 * s] & 0xFFFFu), e2m1x4_s8(vu[1 + 2 * s] >> 16),
                                       e2m1x4_s8(vu[2 + 2 * s] & 0xFFFFu), e2m1x4_s8(vu[2 + 2 * s] >> 16)};
                    const float wsg = ue4m3((vg[0] >> (8 * s)) & 0xFF) * 0.5f, wsu = ue4m3((vu[0] >> (8 * s)) & 0xFF) * 0.5f;
#pragma unroll
                    for (int i = 0; i < kPairChunk; ++i) {
                        if (i >= n) break;
                        const int4 xv = *reinterpret_cast<const int4*>(sq + (size_t) i * hq + 64 * b + 16 * s);   // one 16-byte load
                        const int x4[4] = {xv.x, xv.y, xv.z, xv.w};
                        const float xsv = ss[i * hs + 4 * b + s];
                        const int gg = group_dot_s8(cg, x4), gu = group_dot_s8(cu, x4);
                        sg[i] += (float) gg * (wsg * xsv);
                        su[i] += (float) gu * (wsu * xsv);
                    }
                }
            }
            float v[2 * kPairChunk];   // the gate sums, then the up sums
#pragma unroll
            for (int i = 0; i < kPairChunk; ++i) { v[i] = sg[i]; v[kPairChunk + i] = su[i]; }
            const float mine = warp_sums<2 * kPairChunk>(v), other = __shfl_xor_sync(0xffffffffu, mine, 16);
            const int i = sum_index<2 * kPairChunk>(lane);   // i < kPairChunk: a gate sum, its up sum in lane ^ 16
            if (i < n && (lane & 1) == 0) {
                const float g = mine * s_gate, u = other * s_up;
                h[(size_t) pair[c0 + i] * e.ff + r] = silu(g) * u;
            }
        }
    }
}

// down for work item blockIdx.y: each pair's h rounded to INT8 as down_kernel does, a lane a group of 16 of the ff
// inputs, each row's words read and converted once for the item's pairs
__global__ void __launch_bounds__(32 * kWarps) down_grouped_kernel(Experts e, const float* __restrict__ h,
                                                                   const int32_t* __restrict__ bounds, const int32_t* __restrict__ pair,
                                                                   const int32_t* __restrict__ items, float* __restrict__ y) {
    extern __shared__ __align__(16) unsigned char smem[];
    pdl_wait();
    pdl_launch_dependents();
    if ((int) blockIdx.y >= items[0]) return;
    const int item = items[1 + blockIdx.y], ex = item & 511;
    const int b0 = bounds[ex] + (item >> 9) * kPairChunk, b1 = min(b0 + kPairChunk, bounds[ex + 1]);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int ng = e.ff / 16;
    int8_t* sq = reinterpret_cast<int8_t*>(smem);
    float* ss = reinterpret_cast<float*>(smem + (size_t) kPairChunk * e.ff);
    const uint8_t* blob = e.base + (size_t) ex * e.blob;
    const size_t gu_row = (size_t) (e.hidden / 64) * 36, row_bytes = (size_t) (e.ff / 64) * 36;
    const uint8_t* down = blob + 2 * (size_t) e.ff * gu_row;
    const float s_down = reinterpret_cast<const float*>(down + (size_t) e.hidden * row_bytes)[2];
    for (int c0 = b0; c0 < b1; c0 += kPairChunk) {
        const int n = min(kPairChunk, b1 - c0);
        __syncthreads();
        for (int j = threadIdx.x; j < n * ng; j += blockDim.x) {
            const int i = j / ng, gq = j - i * ng;
            quantize_group(h + (size_t) pair[c0 + i] * e.ff + 16 * gq, sq + (size_t) i * e.ff + 16 * gq, ss + i * ng + gq);
        }
        __syncthreads();
#pragma unroll 1
        for (int jr = 0; jr < kRowsPerWarp; ++jr) {
            const int c = blockIdx.x * kRowsPerBlock + warp * kRowsPerWarp + jr;
            if (c >= e.hidden) break;
            float sum[kPairChunk];
#pragma unroll
            for (int i = 0; i < kPairChunk; ++i) sum[i] = 0.0f;
            for (int g = lane; g < ng; g += 32) {
                const uint8_t* blk = down + (size_t) c * row_bytes + (size_t) (g >> 2) * 36;
                const unsigned sc = (unsigned) blk[g & 3];
                const uint32_t* w = reinterpret_cast<const uint32_t*>(blk + 4 + 8 * (g & 3));
                const uint32_t w0 = w[0], w1 = w[1];
                const int cw[4] = {e2m1x4_s8(w0 & 0xFFFFu), e2m1x4_s8(w0 >> 16), e2m1x4_s8(w1 & 0xFFFFu), e2m1x4_s8(w1 >> 16)};
                const float ws = ue4m3(sc) * 0.5f;
#pragma unroll
                for (int i = 0; i < kPairChunk; ++i) {
                    if (i >= n) break;
                    const int4 xv = *reinterpret_cast<const int4*>(sq + (size_t) i * e.ff + 16 * g);   // one 16-byte load
                    const int x4[4] = {xv.x, xv.y, xv.z, xv.w};
                    const int gi = group_dot_s8(cw, x4);
                    sum[i] += (float) gi * (ws * ss[i * ng + g]);
                }
            }
            const float v = warp_sums<kPairChunk>(sum);
            const int i = sum_index<kPairChunk>(lane);
            if (i < n && (lane & 3) == 0) y[(size_t) pair[c0 + i] * e.hidden + c] = v * s_down;
        }
    }
}

// softmax and the n_used largest of a token's logits (a block of 256 threads per token)
__global__ void top_k_kernel(const float* __restrict__ logits, int ld, int n_expert, int n_used, int32_t* __restrict__ idx,
                             float* __restrict__ wgt) {
    __shared__ float p[kMaxExperts];
    __shared__ float red[32];
    __shared__ float top_v[kMaxUsed];
    __shared__ int top_i[kMaxUsed];
    pdl_wait();
    pdl_launch_dependents();
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarps = blockDim.x >> 5;
    const float* l = logits + (size_t) t * ld;
    float m = -INFINITY;
    for (int i = tid; i < n_expert; i += blockDim.x) m = fmaxf(m, l[i]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    m = red[0];
    for (int w = 1; w < nwarps; ++w) m = fmaxf(m, red[w]);
    __syncthreads();
    float z = 0.0f;
    for (int i = tid; i < n_expert; i += blockDim.x) {
        const float v = __expf(l[i] - m);
        p[i] = v;
        z += v;
    }
    z = warp_sum(z);
    if (lane == 0) red[warp] = z;
    __syncthreads();
    z = 0.0f;
    for (int w = 0; w < nwarps; ++w) z += red[w];
    __syncthreads();
    for (int i = tid; i < n_expert; i += blockDim.x) p[i] /= z;
    __syncthreads();
    if (tid < 32) {   // n_used rounds of arg-max over the warp's slice of the probabilities, ties to the lower expert
        float sum = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            float bv = -1.0f;
            int bi = 0x7FFFFFFF;
            for (int i = lane; i < n_expert; i += 32)
                if (p[i] > bv) { bv = p[i]; bi = i; }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { top_v[k] = bv; top_i[k] = bi; p[bi] = -2.0f; }
            sum += bv;
            __syncwarp();
        }
        if (lane == 0) {
            const float inv = 1.0f / fmaxf(sum, 6.103515625e-5f);
            for (int k = 0; k < n_used; ++k) {
                idx[(size_t) t * n_used + k] = top_i[k];
                wgt[(size_t) t * n_used + k] = top_v[k] * inv;
            }
        }
    }
}

// the pairs grouped by expert (one block: a prompt chunk's pairs are few)
__global__ void __launch_bounds__(1024) group_kernel(const int32_t* __restrict__ idx, int pairs, int n_used, int n_expert,
                                                     int32_t* __restrict__ bounds, int32_t* __restrict__ tok,
                                                     int32_t* __restrict__ dst, int32_t* __restrict__ exp) {
    __shared__ int32_t cnt[kMaxExperts], cur[kMaxExperts];
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) atomicAdd(&cnt[idx[i]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int run = 0;
        for (int e = 0; e < n_expert; ++e) {
            bounds[e] = run;
            cur[e] = run;
            run += cnt[e];
        }
        bounds[n_expert] = run;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) {
        const int e = idx[i], at = atomicAdd(&cur[e], 1);
        tok[at] = i / n_used;
        dst[at] = i;
        exp[at] = e;
    }
}

// logits[t][r] = x_t . w_r for the router's rows: a warp a row, its weights in registers while it walks the tokens
template <int NC>
__global__ void __launch_bounds__(256) router_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w, int T, int rows,
                                                     float* __restrict__ logits, int ld) {
    const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= rows) return;
    constexpr int K = NC * 256;
    float wr[NC * 8];
#pragma unroll
    for (int i = 0; i < NC; ++i) {
        const uint4 u = reinterpret_cast<const uint4*>(w + (size_t) r * K)[i * 32 + lane];
        const uint32_t v[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wr[8 * i + 2 * j] = __uint_as_float(v[j] << 16);
            wr[8 * i + 2 * j + 1] = __uint_as_float(v[j] & 0xFFFF0000u);
        }
    }
    pdl_wait();
    pdl_launch_dependents();
    // block row y takes tokens y, y + gridDim.y, ...: a token's sum is the same whatever the split
    for (int t = blockIdx.y; t < T; t += gridDim.y) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < NC; ++i) {
            const float4* xp = reinterpret_cast<const float4*>(x + (size_t) t * K) + (size_t) (i * 32 + lane) * 2;
            const float4 a = xp[0], b = xp[1];
            acc += wr[8 * i] * a.x + wr[8 * i + 1] * a.y + wr[8 * i + 2] * a.z + wr[8 * i + 3] * a.w;
            acc += wr[8 * i + 4] * b.x + wr[8 * i + 5] * b.y + wr[8 * i + 6] * b.z + wr[8 * i + 7] * b.w;
        }
        acc = warp_sum(acc);
        if (lane == 0) logits[(size_t) t * ld + r] = acc;
    }
}

__device__ __forceinline__ float load_y(const float* y, size_t i) { return y[i]; }
__device__ __forceinline__ float load_y(const __half* y, size_t i) { return __half2float(y[i]); }

template <typename Y>
__global__ void combine_kernel(uint16_t* __restrict__ resid, const Y* __restrict__ y, const float* __restrict__ wgt,
                               const float* __restrict__ sgate, int ld, const float* __restrict__ shared, int n_used, int hidden) {
    const int t = blockIdx.x;
    const float sg = 1.0f / (1.0f + __expf(-sgate[(size_t) t * ld]));
    for (int c = threadIdx.x; c < hidden; c += blockDim.x) {
        float routed = 0.0f;
        for (int k = 0; k < n_used; ++k) routed += wgt[(size_t) t * n_used + k] * load_y(y, ((size_t) t * n_used + k) * hidden + c);
        const size_t at = (size_t) t * hidden + c;
        const float r = __uint_as_float((uint32_t) resid[at] << 16);
        resid[at] = __bfloat16_as_ushort(__float2bfloat16_rn((r + routed) + sg * shared[at]));
    }
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

}  // namespace

size_t tail_offset(int hidden, int ff) {
    return 2 * (size_t) ff * (size_t) (hidden / 64) * 36 + (size_t) hidden * (size_t) (ff / 64) * 36;
}

size_t blob_bytes(int hidden, int ff) { return (tail_offset(hidden, ff) + 16 + 143) / 144 * 144; }

void router(const float* x, const uint16_t* w, int T, int hidden, int rows, float* logits, int ld, void* stream) {
    if (T <= 0) return;
    if (hidden != 2048) {
        basalt::log::error("basalt", "moe router: hidden %d (the kernel is built for 2048)", hidden);
        std::abort();
    }
    // a window's tokens over block rows of about four each, so many rows do not walk one block's tokens in turn
    launch_pdl(router_kernel<8>, dim3((unsigned) ((rows + 7) / 8), (unsigned) ((T + 3) / 4)), dim3(256), 0, (cudaStream_t) stream, x, w, T,
               rows, logits, ld);
    check("moe router");
}

void top_k(const float* logits, int ld, int T, int n_expert, int n_used, int32_t* idx, float* wgt, void* stream) {
    if (T <= 0) return;
    if (n_expert > kMaxExperts || n_used > kMaxUsed || n_used > n_expert) {
        basalt::log::error("basalt", "moe top_k: %d experts, %d used", n_expert, n_used);
        std::abort();
    }
    launch_pdl(top_k_kernel, dim3(T), dim3(256), 0, (cudaStream_t) stream, logits, ld, n_expert, n_used, idx, wgt);
    check("moe top_k");
}

void group(const int32_t* idx, int T, int n_used, int n_expert, int32_t* bounds, int32_t* tok, int32_t* dst, int32_t* exp, void* stream) {
    if (T <= 0) return;
    if (n_expert > kMaxExperts || (size_t) T * n_used > 32768) {
        basalt::log::error("basalt", "moe group: %d experts, %d pairs", n_expert, T * n_used);
        std::abort();
    }
    group_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(idx, T * n_used, n_used, n_expert, bounds, tok, dst, exp);
    check("moe group");
}

void quantize(const float* x, int rows, int cols, int8_t* q, float* s, void* stream) {
    if (rows <= 0) return;
    const int groups = rows * (cols / 16);
    launch_pdl(quantize_kernel, dim3((unsigned) ((groups + 127) / 128)), dim3(128), 0, (cudaStream_t) stream, x, groups, q, s);
    check("moe quantize");
}

void gate_up(const Experts& e, const int8_t* xq, const float* xs, const int32_t* idx, int T, int n_used, float* h, void* stream) {
    if (T <= 0) return;
    const size_t smem = (size_t) e.hidden + (size_t) e.hidden / 16 * sizeof(float);
    launch_pdl(gate_up_kernel, dim3((unsigned) ((e.ff + kRowsPerBlock - 1) / kRowsPerBlock), (unsigned) (T * n_used)), dim3(32 * kWarps),
               smem, (cudaStream_t) stream, e, xq, xs, idx, n_used, h);
    check("moe gate_up");
}

void down(const Experts& e, const float* h, const int32_t* idx, int T, int n_used, float* y, void* stream) {
    if (T <= 0) return;
    const size_t smem = (size_t) e.ff + (size_t) e.ff / 16 * sizeof(float);
    launch_pdl(down_kernel, dim3((unsigned) ((e.hidden + kRowsPerBlock - 1) / kRowsPerBlock), (unsigned) (T * n_used)), dim3(32 * kWarps),
               smem, (cudaStream_t) stream, e, h, idx, y);
    check("moe down");
}

int group_items_max(int n_expert, int T, int n_used) { return std::min(n_expert, T * n_used) + (T * n_used + kPairChunk - 1) / kPairChunk; }

void group_pairs(const int32_t* idx, int T, int n_used, int n_expert, int32_t* bounds, int32_t* pair, int32_t* items, void* stream) {
    if (T <= 0) return;
    if (n_expert > kMaxExperts) {
        basalt::log::error("basalt", "moe group_pairs: %d experts, %d pairs", n_expert, T * n_used);
        std::abort();
    }
    launch_pdl(group_pairs_kernel, dim3(1), dim3(kMaxExperts), 0, (cudaStream_t) stream, idx, T * n_used, n_expert, bounds, pair, items);
    check("moe group_pairs");
}

void gate_up_grouped(const Experts& e, const int8_t* xq, const float* xs, const int32_t* bounds, const int32_t* pair,
                     const int32_t* items, int T, int n_used, float* h, void* stream) {
    if (T <= 0) return;
    const size_t smem = (size_t) kPairChunk * ((size_t) e.hidden + (size_t) e.hidden / 16 * sizeof(float));
    const unsigned ny = (unsigned) group_items_max(e.n_expert, T, n_used);
    launch_pdl(gate_up_grouped_kernel, dim3((unsigned) ((e.ff + kRowsPerBlock - 1) / kRowsPerBlock), ny), dim3(32 * kWarps), smem,
               (cudaStream_t) stream, e, xq, xs, bounds, pair, items, n_used, h);
    check("moe gate_up_grouped");
}

void down_grouped(const Experts& e, const float* h, const int32_t* bounds, const int32_t* pair, const int32_t* items, int T,
                  int n_used, float* y, void* stream) {
    if (T <= 0) return;
    const size_t smem = (size_t) kPairChunk * ((size_t) e.ff + (size_t) e.ff / 16 * sizeof(float));
    const unsigned ny = (unsigned) group_items_max(e.n_expert, T, n_used);
    launch_pdl(down_grouped_kernel, dim3((unsigned) ((e.hidden + kRowsPerBlock - 1) / kRowsPerBlock), ny), dim3(32 * kWarps), smem,
               (cudaStream_t) stream, e, h, bounds, pair, items, y);
    check("moe down_grouped");
}

void combine(uint16_t* resid, const float* y, const float* wgt, const float* sgate, int ld, const float* shared, int T, int n_used,
             int hidden, void* stream) {
    if (T <= 0) return;
    combine_kernel<float><<<T, 256, 0, (cudaStream_t) stream>>>(resid, y, wgt, sgate, ld, shared, n_used, hidden);
    check("moe combine");
}

void combine_f16(uint16_t* resid, const uint16_t* y, const float* wgt, const float* sgate, int ld, const float* shared, int T,
                 int n_used, int hidden, void* stream) {
    if (T <= 0) return;
    combine_kernel<__half><<<T, 256, 0, (cudaStream_t) stream>>>(resid, reinterpret_cast<const __half*>(y), wgt, sgate, ld, shared, n_used, hidden);
    check("moe combine");
}

}  // namespace basalt::kernels::moe
