// src/kernels/cuda/native_mmvq_kq.cuh - Q4_K and Q5_K matrices of 5, 9 or 24 blocks a row, two to eight columns.
//
// The exact layout (native_mmvq_multi.cuh) spreads such a row over four warps with little work each, reads the columns'
// q8_1 words again for every row, and folds every (row, column) with five lane exchanges of its own. Here a warp walks
// whole rows: it reads the next blocks before it computes the present ones, the columns' words stand in registers or once
// in the block's shared memory, and the sums of several rows and columns share their exchanges.
//
// Bits. Thread (r, L) of the exact layout adds the blocks 2 r + L / 16 + 8 i of a row in ascending i, the four warps'
// sums are added in the order of r, and warp_sum ends the row. Lane L does the same additions here, r after r, and
// warp_sums adds the same pairs of partial sums as warp_sum. The products are formed as floats: a dot of eight bytes
// times a six-bit scale stays below 2^24, so it is the integer product exactly. Every column is therefore bitwise a
// single-column call's (mmvq_multi_parity).
#pragma once

#include "native_mmvq_multi.cuh"

#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace basalt::kernels {
namespace {

constexpr float kKqOne = 12582912.0f;      // 1.5 * 2^23: an integer below 2^22 added to its bits is that float plus the integer
constexpr int kKqBits = 0x4B400000;
__device__ __forceinline__ float kq_float(int v) { return __int_as_float(kKqBits + v) - kKqOne; }

// A lane's words of one block: the header (scale, min, the twelve bytes of six-bit scales and mins) and its codes.
template<typename F>
struct KqLane;
template<>
struct KqLane<Q4KTraits> {
    uint4 h;
    int v[2];
    __device__ __forceinline__ void read(const Q4KBlock* __restrict__ b, int q) {
        const int* c = reinterpret_cast<const int*>(b->qs + 32 * (q / 4) + 4 * (q % 4));
        h = *reinterpret_cast<const uint4*>(b);
        v[0] = c[0];
        v[1] = c[4];
    }
    __device__ __forceinline__ void codes(int, int* c) const {
        c[0] = v[0] & 0x0f0f0f0f;
        c[1] = v[1] & 0x0f0f0f0f;
        c[2] = (v[0] >> 4) & 0x0f0f0f0f;
        c[3] = (v[1] >> 4) & 0x0f0f0f0f;
    }
};
template<>
struct KqLane<Q5KTraits> {
    uint4 h;
    int v[2], u[2];
    __device__ __forceinline__ void read(const Q5KBlock* __restrict__ b, int q) {
        const int* c = reinterpret_cast<const int*>(b->qs + 32 * (q / 4) + 4 * (q % 4));
        const int* d = reinterpret_cast<const int*>(b->qh + 4 * (q % 4));
        h = *reinterpret_cast<const uint4*>(b);
        v[0] = c[0];
        v[1] = c[4];
        u[0] = d[0];
        u[1] = d[4];
    }
    __device__ __forceinline__ void codes(int q, int* c) const {
        const int s = 2 * (q / 4);
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int k = 0; k < 2; ++k)
                c[2 * i + k] = ((v[k] >> (4 * i)) & 0x0f0f0f0f) | (((u[k] >> (s + i)) << 4) & 0x10101010);
    }
};

// The even block a lane's step s of a row of nb blocks starts with (the lanes 16 to 31 take the odd one behind it). A
// step whose block is one of the first eight begins a warp's sum of the exact layout.
__host__ __device__ constexpr int kq_at(int nb, int s) {
    for (int r = 0; r < 4; ++r)
        for (int k = 2 * r; k < nb; k += 8)
            if (s-- == 0) return k;
    return 0;
}

template<int N, typename Fn>
__device__ __forceinline__ void kq_steps(const Fn& fn) {
    [&]<int... I>(std::integer_sequence<int, I...>) { (fn.template operator()<I>(), ...); }(std::make_integer_sequence<int, N>{});
}

// warp_sum of N values a lane: at each distance (16, 8, 4, 2, 1) two values share one exchange, the lower lane of a pair
// going on with the first of them and the upper lane with the second, so N values take about N exchanges, not 5 N. On
// return v[0] is value `which`, and `writes` names one lane for each.
template<int N, int Dist>
__device__ __forceinline__ void warp_sums(float* v, int lane, int& which, bool& writes) {
    if constexpr (Dist > 0) {
        const bool up = (lane & Dist) != 0;
#pragma unroll
        for (int m = 0; m < N / 2; ++m) {
            const float a = v[2 * m], b = v[2 * m + 1];
            const float mine = up ? b : a, other = up ? a : b;
            v[m] = mine + __shfl_xor_sync(0xffffffffu, other, Dist);
        }
        if constexpr (N % 2 == 1) v[N / 2] = v[N - 1] + __shfl_xor_sync(0xffffffffu, v[N - 1], Dist);
        warp_sums<(N + 1) / 2, Dist / 2>(v, lane, which, writes);
        const bool alone = N % 2 == 1 && which == N / 2;   // the odd one out went on in both lanes
        writes = writes && !(alone && up);
        which = 2 * which + (up && !alone ? 1 : 0);
    } else {
        which = 0;
        writes = true;
    }
}

// Rows of NB blocks, NC columns: NW warps a block, each with the rows warp, warp + step, ... (`rows` of them), D steps
// read ahead, the sums of R rows folded together. Regs: the columns' words stand in registers, else in shared memory.
template<typename F, int NC, int NB, int D, int NW, bool Regs, int R>
__launch_bounds__(NW * WARP, 1)
__global__ void native_kq_rows_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x, float* __restrict__ y, int n_out,
                                      int rows) {
    constexpr int S = (NB + 1) / 2, GROUPS = (S + D - 1) / D;
    __shared__ int4 su[Regs ? 1 : S][NC][WARP];
    __shared__ float2 sd[Regs ? 1 : S][NC][WARP / 4];
    const int lane = int(threadIdx.x), warp = int(threadIdx.y), half = lane / 16, q = lane % 16, step = int(gridDim.x) * NW;
    const int jq = q / 4, sh = 16 * (jq & 1);
    const bool hi = jq >= 2;
    int row = int(blockIdx.x) * NW + warp;
    KqLane<F> nxt[D];
    const auto read = [&]<int g>(int at_row) {   // the words of a row's group g
        const typename F::Block* const b = w + std::size_t(min(at_row, n_out - 1)) * NB;
        kq_steps<D>([&]<int d>() {
            if constexpr (g * D + d < S) {
                constexpr int k0 = kq_at(NB, g * D + d);
                nxt[d].read(b + min(k0 + half, NB - 1), q);
            }
        });
    };
    read.template operator()<0>(row);   // weights only: allowed before the wait
    pdl_wait();
    int4 ru[Regs ? S : 1][NC];
    float2 rd[Regs ? S : 1][NC];
    const auto words = [&](int j, int k, int qq, int4& u, float2& d) {
        const Q81Block* b = x + std::size_t(j) * (NB * 8) + k * 8 + 2 * (qq / 4);
        const int* c0 = reinterpret_cast<const int*>(b[0].qs) + qq % 4;
        const int* c1 = reinterpret_cast<const int*>(b[1].qs) + qq % 4;
        u = make_int4(c0[0], c0[4], c1[0], c1[4]);
        d = make_float2(__low2float(b[0].ds), __low2float(b[1].ds));
    };
    if constexpr (Regs) {
        kq_steps<S>([&]<int s>() {
            constexpr int k0 = kq_at(NB, s);
#pragma unroll
            for (int j = 0; j < NC; ++j) words(j, min(k0 + half, NB - 1), q, ru[s][j], rd[s][j]);
        });
    } else {
        for (int i = warp * WARP + lane; i < S * NC * WARP; i += NW * WARP) {
            const int L = i % WARP, j = (i / WARP) % NC, s = i / (WARP * NC), k = 2 * s + L / 16;
            int4 u;
            float2 d;
            // Both half-warps read the tile before the odd tail is masked out.
            words(j, min(k, NB - 1), L % 16, u, d);
            su[s][j][L] = u;
            if (L % 4 == 0) sd[s][j][L / 4] = d;
        }
        __syncthreads();
    }
    for (int n = 0; n < rows && row < n_out; n += R, row += R * step) {
        float sums[NC * R];
        kq_steps<R>([&]<int r>() {
            const int this_row = row + r * step;
            float acc[NC], t[NC];
#pragma unroll
            for (int j = 0; j < NC; ++j) acc[j] = t[j] = 0.0f;
            kq_steps<GROUPS>([&]<int g>() {
                KqLane<F> cur[D];
#pragma unroll
                for (int d = 0; d < D; ++d) cur[d] = nxt[d];
                if constexpr (g + 1 < GROUPS) read.template operator()<g + 1>(this_row);
                else read.template operator()<0>(this_row + step);
                kq_steps<D>([&]<int d>() {
                    if constexpr (g * D + d < S) {
                        constexpr int s = g * D + d, k0 = kq_at(NB, s);
                        const KqLane<F>& k = cur[d];
                        // the lane's two scales and mins, unpacked as in the reference dot
                        const uint32_t s0 = (k.h.y >> sh) & 0xffffu, s2 = (k.h.z >> sh) & 0xffffu, s4 = (k.h.w >> sh) & 0xffffu;
                        const uint32_t sc = hi ? ((s4 & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) : (s0 & 0x3f3fu);
                        const uint32_t mi = hi ? (((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) : (s2 & 0x3f3fu);
                        const float scale[2] = {kq_float(int(sc & 0xffu)), kq_float(int(sc >> 8))};
                        const float least[2] = {kq_float(int(mi & 0xffu)), kq_float(int(mi >> 8))};
                        const float2 dm = __half22float2(*reinterpret_cast<const half2*>(&k.h.x));
                        int c[4];
                        k.codes(q, c);
                        const bool on = k0 + half < NB;
                        if constexpr (s > 0 && k0 < 8) {
#pragma unroll
                            for (int j = 0; j < NC; ++j) {
                                acc[j] += t[j];
                                t[j] = 0.0f;
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NC; ++j) {
                            const int4 u4 = Regs ? ru[Regs ? s : 0][j] : su[Regs ? 0 : k0 / 2][j][lane];
                            const float2 d2 = Regs ? rd[Regs ? s : 0][j] : sd[Regs ? 0 : k0 / 2][j][lane / 4];
                            const int u[4] = {u4.x, u4.y, u4.z, u4.w};
                            const float d8[2] = {d2.x, d2.y};
                            float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
                            for (int i = 0; i < 2; ++i) {
                                const float dot = __int_as_float(DP4A(c[2 * i + 1], u[2 * i + 1], DP4A(c[2 * i], u[2 * i], kKqBits))) - kKqOne;
                                const float sum = __int_as_float(DP4A(0x01010101, u[2 * i + 1], DP4A(0x01010101, u[2 * i], kKqBits))) - kKqOne;
                                sumf_d += d8[i] * (dot * scale[i]);
                                sumf_m += d8[i] * (sum * least[i]);
                            }
                            const float v = dm.x * sumf_d - dm.y * sumf_m;
                            if (k0 + 1 < NB || on) t[j] += v;
                        }
                    }
                });
            });
#pragma unroll
            for (int j = 0; j < NC; ++j) sums[r * NC + j] = acc[j] + t[j];
        });
        int which = 0;
        bool writes = false;
        warp_sums<NC * R, WARP / 2>(sums, lane, which, writes);
        const int to = row + which / NC * step;
        if (writes && to < n_out) y[std::size_t(which % NC) * n_out + to] = sums[0];
    }
}

// The shapes it takes, each as it measured fastest on a card with 36 SMs (sm_120); false: the caller's kernel runs.
// `sms`: the device's SM count.
template<typename F, int NCOLS>
bool launch_kq_rows(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int sms, cudaStream_t s) {
    // rows for every warp, and a block's header is read as one 16-byte word
    if (sms <= 0 || n_out < 16 * sms || (reinterpret_cast<std::uintptr_t>(weights) & 15) != 0) return false;
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    // NW warps a block and a_sm blocks on every SM: each warp's rows
    const auto grid = [&](int nw, int a_sm, int& rows) {
        const int blocks = sms * a_sm;
        rows = (n_out + blocks * nw - 1) / (blocks * nw);
        return dim3(unsigned(blocks));
    };
    int rows = 0;
    switch (n_in / QK) {
        case 5:
            if constexpr (NCOLS <= 3) {
                constexpr int kRows = 16, NW = 4;
                launch_pdl(native_kq_rows_kernel<F, NCOLS, 5, 3, NW, true, 2>, dim3(unsigned((n_out + kRows * NW - 1) / (kRows * NW))),
                           dim3(WARP, NW), 0, s, w, x, y, n_out, kRows);
            } else {
                // Fold fewer rows at wide windows to keep the partial sums in registers.
                constexpr int kFold = NCOLS == 8 ? 2 : NCOLS == 7 ? 3 : 4;
                const dim3 g = grid(4, 4, rows);
                launch_pdl(native_kq_rows_kernel<F, NCOLS, 5, 3, 4, false, kFold>, g, dim3(WARP, 4), 0, s, w, x, y, n_out, rows);
            }
            return true;
        case 9:
            if constexpr (NCOLS >= 3) {
                const dim3 g = grid(4, 4, rows);
                launch_pdl(native_kq_rows_kernel<F, NCOLS, 9, 5, 4, false, 1>, g, dim3(WARP, 4), 0, s, w, x, y, n_out, rows);
                return true;
            }
            return false;
        case 24:   // 12 steps of 6 columns fill the block's shared memory: more columns take the exact layout
            if constexpr (std::is_same_v<F, Q5KTraits> && NCOLS >= 5 && NCOLS <= 6) {
                const dim3 g = grid(4, 4, rows);
                launch_pdl(native_kq_rows_kernel<F, NCOLS, 24, 6, 4, false, 1>, g, dim3(WARP, 4), 0, s, w, x, y, n_out, rows);
                return true;
            }
            return false;
        default: return false;
    }
}

}  // namespace
}  // namespace basalt::kernels
