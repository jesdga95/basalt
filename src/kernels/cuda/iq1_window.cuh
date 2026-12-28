// src/kernels/cuda/iq1_window.cuh - an IQ1_S expert's gate and up rows (5120 values) for a decode window's few tokens.
//
// native_gu2_kernel stages the 8 KB grid for every sixteen rows and adds the activations' 32-value sums up again for every row. Here one block a SM stages the grid, the
// window's activations by word and call and their sums once and walks over the rows of all experts, two a warp. The integers and the order of every float sum are
// native_gu2_kernel's, so the bits are the same. The down rows are in iq1_window_down.cuh: another file of the module takes them.
#pragma once

#include "gu2.cuh"
#include "iq_kernels_files.hpp"

#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

namespace basalt::kernels {
namespace {
namespace iq1w {

constexpr int kTok = 6, kCalls = 160;   // tokens a block stages, calls of 32 values a gate row
constexpr int kTokWide = 12;            // ... with more shared memory than a kernel gets unasked (a window that chats share)
constexpr int kWarps = 24;              // warps of the one block a SM

template<int TOK>
struct Acts {
    uint32_t w[TOK][8][kCalls];            // the activations: word j of call k
    float d[TOK][kCalls], y[TOK][kCalls];  // a call's scale, and the sum of its values (below 2^13: exact)
};

// gu2::rows2 with the staged activations: rows r, r + 1 for the entries e .. e + n - 1 (n <= NC)
template<int NC, int TOK>
__device__ __forceinline__ void rows2(const uint8_t* rowA, int rb, int r, int e, int n, const int32_t* __restrict__ ent_tok, const Acts<TOK>& sx,
                                      float* __restrict__ dst, int n_ff, const uint32_t* grid, int lane) {
    using F = gu2::Fmt2<19>;
    const uint8_t* rowB = rowA + rb;
    int tk[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) tk[c] = ent_tok[e + min(c, n - 1)];
    float sA[NC], sB[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) sA[c] = sB[c] = 0.0f;
#pragma unroll
    for (int it = 0; it < kCalls / 32; ++it) {
        const int k = lane + 32 * it;
        const typename F::W wa = F::load(rowA, k, grid), wb = F::load(rowB, k, grid);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c < n) {
                int ia = 0, ib = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int u = (int) sx.w[tk[c]][j][k];
                    ia = ggml_cuda_dp4a(wa.g[j], u, ia);
                    ib = ggml_cuda_dp4a(wb.g[j], u, ib);
                }
                const float d = sx.d[tk[c]][k], y = sx.y[tk[c]][k];
                sA[c] = __fmaf_rn(__fmul_rn(wa.dw * wa.ls, d), __fmaf_rn(wa.delta, y, (float) ia), sA[c]);
                sB[c] = __fmaf_rn(__fmul_rn(wb.dw * wb.ls, d), __fmaf_rn(wb.delta, y, (float) ib), sB[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (c < n) {
            sA[c] = warp_sum(sA[c]);
            sB[c] = warp_sum(sB[c]);
            if (lane == 2 * c) dst[(size_t) (e + c) * n_ff + r] = sA[c];
            if (lane == 2 * c + 1) dst[(size_t) (e + c) * n_ff + r + 1] = sB[c];
        }
    }
}

template<int TOK>
__device__ __forceinline__ void gu_block(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                                         const int32_t* __restrict__ ent_tok, const block_q8_1* __restrict__ xq, const NativeExpertLayout& L, float* __restrict__ gate,
                                         float* __restrict__ up, uint32_t* grid, Acts<TOK>& sx) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, n_ff = (int) L.n_ff, rb = (int) L.gu_row, ng = *n_groups;
    for (int i = tid; i < 1024; i += 32 * kWarps) ((uint2*) grid)[i] = ((const uint2*) iq1s_grid_gpu)[i];
    int T = 0;   // the window's tokens that some expert is asked for
    for (int e = lane, ne = grp_start[ng]; e < ne; e += 32) T = max(T, ent_tok[e] + 1);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) T = max(T, __shfl_xor_sync(0xffffffffu, T, o));
    for (int i = tid; i < T * kCalls; i += 32 * kWarps) {
        const int t = i / kCalls, k = i - t * kCalls;
        int y = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int u = get_int_b4(xq[i].qs, j);
            sx.w[t][j][k] = (uint32_t) u;
            y = ggml_cuda_dp4a(u, 0x01010101, y);
        }
        sx.d[t][k] = __low2float(xq[i].ds);
        sx.y[t][k] = (float) y;
    }
    __syncthreads();
    for (int p = (int) blockIdx.x * kWarps + warp, total = ng * n_ff, step = (int) gridDim.x * kWarps; p < total; p += step) {   // p: a pair of rows
        const int g = p / n_ff, row = 2 * (p - g * n_ff), e1 = grp_start[g + 1];
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + (size_t) row * rb;   // the up rows follow the gate rows
        float* dst = row >= n_ff ? up : gate;
        const int r = row >= n_ff ? row - n_ff : row;
        for (int e = grp_start[g]; e < e1; e += 3) {
            const int n = min(3, e1 - e);
            if (n == 1) rows2<1, TOK>(wr, rb, r, e, 1, ent_tok, sx, dst, n_ff, grid, lane);
            else if (n == 2) rows2<2, TOK>(wr, rb, r, e, 2, ent_tok, sx, dst, n_ff, grid, lane);
            else rows2<3, TOK>(wr, rb, r, e, 3, ent_tok, sx, dst, n_ff, grid, lane);
        }
    }
}

__global__ void __launch_bounds__(32 * kWarps, 1) gu_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                            const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                                                            const block_q8_1* __restrict__ xq, NativeExpertLayout L, float* __restrict__ gate,
                                                            float* __restrict__ up) {
    pdl_launch_dependents();   // as native_gu2_kernel
    __shared__ alignas(16) uint32_t grid[2048];
    __shared__ Acts<kTok> sx;
    gu_block<kTok>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, gate, up, grid, sx);
}

struct alignas(16) Wide {
    uint32_t grid[2048];
    Acts<kTokWide> sx;
};
__global__ void __launch_bounds__(32 * kWarps, 1) gu_wide_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                                 const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                                                                 const block_q8_1* __restrict__ xq, NativeExpertLayout L, float* __restrict__ gate,
                                                                 float* __restrict__ up) {
    pdl_launch_dependents();
    extern __shared__ Wide iq1w_wide[];
    Wide& s = iq1w_wide[0];
    gu_block<kTokWide>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, gate, up, s.grid, s.sx);
}

// The device's SM count, per device (0: unknown)
inline int sms() {
    static std::atomic<int> known[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return 0; }
    int v = known[dev].load(std::memory_order_acquire);
    if (v == 0) {
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) { (void) cudaGetLastError(); return 0; }
        known[dev].store(v, std::memory_order_release);
    }
    return v;
}
// May the current device's kernels take the wide one's shared memory? Asked once for each.
inline bool wide() {
    static std::atomic<int> known[64];   // 1: yes, 2: no
    int dev = 0, most = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int v = known[dev].load(std::memory_order_acquire);
    if (v == 0) {
        const bool ok = cudaDeviceGetAttribute(&most, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess && most >= (int) sizeof(Wide) &&
                        cudaFuncSetAttribute(gu_wide_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Wide)) == cudaSuccess;
        if (!ok) (void) cudaGetLastError();
        known[dev].store(v = ok ? 1 : 2, std::memory_order_release);
    }
    return v == 1;
}
// whether L's gate and up rows are of the staged shape; `tokens`: the most a window has
inline bool gu_takes(const NativeExpertLayout& L, int tokens) {
    return iq_files::iq1_window_on() && tokens >= 1 && (tokens <= kTok || (tokens <= kTokWide && wide())) && L.n_embd == 32 * kCalls && L.n_ff % 2 == 0 && L.up_row == L.gu_row && L.up_off == (size_t) L.n_ff * L.gu_row && sms() > 0;
}

}  // namespace iq1w
}  // namespace
}  // namespace basalt::kernels
