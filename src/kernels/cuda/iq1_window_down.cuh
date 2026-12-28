// src/kernels/cuda/iq1_window_down.cuh - an IQ1_S expert's down rows (2304 values) for a decode window's few tokens (its gate and up rows: iq1_window.cuh).
//
// native_down_sub8_kernel reads the grid from global memory, a gather of 32 lines a lookup. This one keeps its layout, with the grid in shared memory and its rows asked for
// before the wait. The integers and the order of every float sum are row_dot_sub8's, so the bits are the same.
#pragma once

#include "iq_kernels_down.cuh"
#include "iq_kernels_files.hpp"

#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {
namespace {
namespace iq1w {

// the 128-byte lines of [a, a + bytes) asked for into L2, one a lane (bytes <= 31 lines)
__device__ __forceinline__ void ask(const uint8_t* a, int bytes, int lane) {
    const uint8_t* p = (const uint8_t*) ((uintptr_t) a & ~(uintptr_t) 127) + 128 * lane;
    if (p < a + bytes) asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
}

// row_dot_sub8 of 72 calls with the grid in shared memory
template<int NC, bool EXACT_N>
__device__ __forceinline__ void sub8(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n, int t, float (&s)[NC], const uint32_t* grid) {
    using F = Fmt<19>;
    using S = Split<19>;
    float a[4][NC];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int c = 0; c < NC; ++c) a[i][c] = 0.0f;
#pragma unroll
        for (int k = t + 8 * i; k < kDownSub8Calls; k += 32) {
            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
            const typename S::W w = S::template load<true>(row, kbx, iqs, grid);
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (EXACT_N || c < n) a[i][c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            s[c] = __fadd_rn(__fadd_rn(a[0][c], a[2][c]), __fadd_rn(a[1][c], a[3][c]));
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
        }
    }
}

template<bool DEP>
__global__ void __launch_bounds__(256, 3) down_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                      const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                                                      const block_q8_1* __restrict__ hq, NativeExpertLayout L, float* __restrict__ out) {
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = lane & 7, rb = (int) L.d_row, hb = (int) (L.n_ff / 32);
    const int first = (int) blockIdx.x * kDownSub8Rows + 4 * warp, r = first + (lane >> 3);
    const size_t off_rows = L.down_off + (size_t) first * rb;
    ask((const uint8_t*) grp_ptr[blockIdx.y] + off_rows, 4 * rb, lane);
    __shared__ alignas(16) uint32_t s_grid[2048];
    const uint32_t* grid = stage_iq_grid<19, true>(s_grid, threadIdx.x, 256);
    if constexpr (DEP) {
        pdl_wait();
        pdl_launch_dependents();
    }
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {   // the group stride, as native_down_sub8_kernel
        const uint8_t* mine = (const uint8_t*) grp_ptr[g] + off_rows;
        if (g != (int) blockIdx.y) ask(mine, 4 * rb, lane);
        const uint8_t* wr = mine + (lane >> 3) * rb;
        for (int e = grp_start[g], e1 = grp_start[g + 1]; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            if (n == 1) {
                const int off1[1] = {e * hb};
                float s1[1];
                sub8<1, true>(wr, hq, off1, 1, t, s1, grid);
                if (t == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0];
            } else if (n == 2) {
                const int off2[2] = {e * hb, (e + 1) * hb};
                float s2[2];
                sub8<2, true>(wr, hq, off2, 2, t, s2, grid);
                if (t < 2) out[(size_t) ent_dst[e + t] * L.n_embd + r] = t == 0 ? s2[0] : s2[1];
            } else {
                int off[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c) off[c] = (e + min(c, n - 1)) * hb;
                float s[GRP_NC];
                sub8<GRP_NC, false>(wr, hq, off, n, t, s, grid);
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && t == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c];
            }
        }
    }
}

// whether L's down rows are of that shape
inline bool down_takes(const NativeExpertLayout& L) { return iq_files::iq1_window_on() && L.n_ff == 32 * kDownSub8Calls; }

}  // namespace iq1w
}  // namespace
}  // namespace basalt::kernels
