// src/models/qwen4exp/kernels/dense_sk.cu - int8-row projections of a decode window of any width: tiles of 1 to 8 tokens
// in one pass over the weights, and windows past 8 tokens in dense_sk_mma_kernel, the same arithmetic on tensor cores.
// In the tile kernel a warp owns a weight row and every lane holds a contiguous run of it in registers before the
// activations arrive (the loads are in flight beside the previous kernel's tail); the window's q8_1 rows are staged in shared memory
// once per CTA.  The shape follows NInfer's sliced-K projection kernels (Apache-2.0).
//
// A row's float arithmetic is dense_tc's int8 path, term for term, so a window's rows carry the bits of the tensor-core
// kernels (and of the mid chain, which shares them) at any window size: exact int32 dots of the 32-value blocks, each
// logical warp's blocks added in order (acc = fmaf(d_x, dot, acc)), the logical warps' sums in dense_tc's order, the row
// scale last.  Logical warp w = 4 q + h owns blocks 16 c + 4 h .. + 3 of the 512-value chunks c = q, q + Q, .. (Q = 2
// at K = 2048, the pair kernel; 6 at K = 4096, the one-matrix kernel's 24 logical warps).
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kRowsPerCta = 8;   // a warp a row
constexpr int kQ81B = 36;        // q8_1 block: half2 (d, sum), 32 codes

// The lanes' share of a row: CH 16-byte chunks (NBL = CH / 2 blocks).  K = 4096: lane L holds logical warp
// (q, h)'s chunk c = L / 4 (h = L % 4) whole; K = 2048: lanes 2 G and 2 G + 1 split chunk-quarter G's four blocks.
// A logical warp's chain runs through its lanes in order: step(L) is the lane's place in it, pred(L) the lane before.
template <int CH>
struct Chain {
    static constexpr int K = CH * 512, NB = K / 32, NBL = CH / 2, Q = CH == 8 ? 6 : 2, NC = K / 512;
    static constexpr int kSteps = CH == 8 ? 2 : 4;
    __device__ static int step(int L) { return CH == 8 ? (L >> 2 >= Q ? 1 : 0) : ((L >> 3) >> 1) * 2 + (L & 1); }
    __device__ static int pred(int L) { return CH == 8 ? L - 4 * Q : ((L & 1) ? L - 1 : L - 15); }
    // the lane ending logical warp (q, h)'s chain
    __device__ static int last(int q, int h) {
        const int c = q + (NC - 1 - q) / Q * Q;   // its last chunk
        return CH == 8 ? 4 * c + h : 2 * (4 * c + h) + 1;
    }
    // shared-memory offset of lane run L's 16-byte chunk j: the chunks swizzled within the run, so a quarter warp's
    // reads of one chunk index fall in distinct banks
    __device__ static int chunk_off(int L, int j) { return L * CH * 16 + 16 * (j ^ (CH == 8 ? (L & 7) : ((L >> 1) & 3))); }
};
static_assert(Chain<4>::K == 2048 && Chain<8>::K == 4096, "chain shapes");

template <int T, int CH>
__global__ void __launch_bounds__(kRowsPerCta * 32) dense_sk_kernel(const uint8_t* __restrict__ w0, float* __restrict__ y0, int n0,
                                                                    const uint8_t* __restrict__ w1, float* __restrict__ y1, int n1,
                                                                    const uint8_t* __restrict__ x) {
    static_assert(T >= 1 && T <= 8, "a tile of one to eight columns");
    using C = Chain<CH>;
    constexpr int K = C::K, NB = C::NB, NBL = C::NBL;
    __shared__ __align__(16) int8_t codes[T][K];
    __shared__ float dsc[T][NB];
    __shared__ float part[kRowsPerCta][T][32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // blockIdx.y: the window's tile of T columns (a column's dots and sums are its own: its bits do not depend on the tile)
    x += (size_t) blockIdx.y * T * NB * kQ81B;
    const int g = blockIdx.x * kRowsPerCta + warp;
    const bool second = g >= n0;
    const int row = second ? g - n0 : g, n_out = second ? n1 : n0;
    const uint8_t* wm = second ? w1 : w0;
    uint4 wv[CH];
    if (g < n0 + n1) {
        const uint8_t* wr = wm + (size_t) row * K + (size_t) lane * CH * 16;
#pragma unroll
        for (int i = 0; i < CH; ++i) wv[i] = __ldg(reinterpret_cast<const uint4*>(wr) + i);
    }
    const float rscale = g < n0 + n1 ? __ldg(reinterpret_cast<const float*>(wm + (size_t) n_out * K) + row) : 0.0f;
    pdl_wait();
    pdl_launch_dependents();
    float* y = (second ? y1 : y0) + (size_t) blockIdx.y * T * n_out;   // the output pointers only after the wait (pdl_order)
    // stage the window: block b of token t -> its 32 codes and its scale
    for (int u = tid; u < T * NB; u += kRowsPerCta * 32) {
        const int t = u / NB, b = u - t * NB;
        const uint8_t* blk = x + ((size_t) t * NB + b) * kQ81B;
        dsc[t][b] = __half2float(*reinterpret_cast<const __half*>(blk));
        const uint32_t* q = reinterpret_cast<const uint32_t*>(blk + 4);
        uint4 a0, a1;
        a0.x = q[0]; a0.y = q[1]; a0.z = q[2]; a0.w = q[3];
        a1.x = q[4]; a1.y = q[5]; a1.z = q[6]; a1.w = q[7];
        *reinterpret_cast<uint4*>(&codes[t][C::chunk_off(b / NBL, 2 * (b % NBL))]) = a0;
        *reinterpret_cast<uint4*>(&codes[t][C::chunk_off(b / NBL, 2 * (b % NBL) + 1)]) = a1;
    }
    __syncthreads();
    if (g >= n0 + n1) return;
    // the exact dots of the lane's blocks
    int dot[T][NBL];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int k = 0; k < NBL; ++k) {
            const uint4 a0 = *reinterpret_cast<const uint4*>(&codes[t][C::chunk_off(lane, 2 * k)]);
            const uint4 a1 = *reinterpret_cast<const uint4*>(&codes[t][C::chunk_off(lane, 2 * k + 1)]);
            const uint4 b0 = wv[2 * k], b1 = wv[2 * k + 1];
            int s = __dp4a((int) b0.x, (int) a0.x, 0);
            s = __dp4a((int) b0.y, (int) a0.y, s);
            s = __dp4a((int) b0.z, (int) a0.z, s);
            s = __dp4a((int) b0.w, (int) a0.w, s);
            s = __dp4a((int) b1.x, (int) a1.x, s);
            s = __dp4a((int) b1.y, (int) a1.y, s);
            s = __dp4a((int) b1.z, (int) a1.z, s);
            s = __dp4a((int) b1.w, (int) a1.w, s);
            dot[t][k] = s;
        }
    // each logical warp's chain, lane after lane
    const int my_step = C::step(lane), pred = C::pred(lane) & 31;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
#pragma unroll
    for (int st = 0; st < C::kSteps; ++st) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float in = __shfl_sync(0xffffffffu, acc[t], pred);
            if (my_step == st) {
                float a = st == 0 ? 0.0f : in;
#pragma unroll
                for (int k = 0; k < NBL; ++k) a = fmaf(dsc[t][lane * NBL + k], (float) dot[t][k], a);
                acc[t] = a;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) part[warp][t][lane] = acc[t];
    __syncwarp();
    if (lane < T) {   // the logical warps' sums: h = w(0, h) + w(1, h) + .., then (h0 + h1) + (h2 + h3)
        const float* pw = part[warp][lane];
        float h[4];
#pragma unroll
        for (int hb = 0; hb < 4; ++hb) {
            float v = pw[C::last(0, hb)];
#pragma unroll
            for (int q = 1; q < C::Q; ++q) v += pw[C::last(q, hb)];
            h[hb] = v;
        }
        y[(size_t) lane * n_out + row] = __fmul_rn((h[0] + h[1]) + (h[2] + h[3]), rscale);
    }
}

// The tensor-core form of dense_sk_kernel for wide windows: the same arithmetic, so a column's bits are the ones the
// dp4a form gives it.  A block's int32 dot is exact either way (m16n8k32 over the block's 32 codes); the float side
// replays dense_sk_kernel's order exactly: logical warp (q, h)'s chain takes the blocks of chunks c = q, q + Q, ..
// (blocks 4 (4 c + h) .. + 3) in order, each fmaf(block scale, dot, a) from a = 0; h = chain(0, h) + chain(1, h) + ..;
// then ((h0 + h1) + (h2 + h3)) * row scale.  A CTA takes 16 rows by 32 tokens (blockIdx.y the token tile); warp h runs
// the h chains, and the four meet in shared memory.
__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
constexpr int kMmaTokens = 32, kMmaNt = kMmaTokens / 8;
constexpr int kMmaWideFrom = 8;   // windows of more columns take the tensor-core form
constexpr int kMmaWideRm4 = 48;  // and of more than this, its 64-row CTAs

// RM: the CTA's 16-row tiles (one for windows of few tiles, so the grid fills the device; four for wide windows, so a
// token tile's codes are read once per 64 rows).  The bits do not depend on RM.
template <int CH, int RM>
__global__ void __launch_bounds__(128) dense_sk_mma_kernel(const uint8_t* __restrict__ w0, float* __restrict__ y0, int n0,
                                                           const uint8_t* __restrict__ w1, float* __restrict__ y1, int n1,
                                                           const uint8_t* __restrict__ x, int ncols) {
    using C = Chain<CH>;
    constexpr int K = C::K, NB = C::NB, Q = C::Q, NC = C::NC, R = 16 * RM;
    __shared__ float hs[4][R][kMmaTokens + 1];
    const int hb = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q4 = lane & 3;
    const int r0 = blockIdx.x * R;   // over both matrices (each a multiple of R rows)
    const bool second = r0 >= n0;
    const int row = second ? r0 - n0 : r0, n_out = second ? n1 : n0;
    const uint8_t* wm = second ? w1 : w0;
    const uint8_t* wa = wm + (size_t) (row + g) * K + q4 * 4;
    const int tok0 = blockIdx.y * kMmaTokens;
    pdl_wait();
    pdl_launch_dependents();
    float* y = second ? y1 : y0;
    int tb[kMmaNt], tc0[kMmaNt], tc1[kMmaNt];   // the B column (token tok0 + 8 nt + g) and the C columns, clamped
#pragma unroll
    for (int nt = 0; nt < kMmaNt; ++nt) {
        tb[nt] = min(tok0 + nt * 8 + g, ncols - 1);
        tc0[nt] = min(tok0 + nt * 8 + 2 * q4, ncols - 1);
        tc1[nt] = min(tok0 + nt * 8 + 2 * q4 + 1, ncols - 1);
    }
    float v[RM][kMmaNt][4];
#pragma unroll 1
    for (int q = 0; q < Q; ++q) {
        float acc[RM][kMmaNt][4];
#pragma unroll
        for (int mi = 0; mi < RM; ++mi)
#pragma unroll
            for (int nt = 0; nt < kMmaNt; ++nt) acc[mi][nt][0] = acc[mi][nt][1] = acc[mi][nt][2] = acc[mi][nt][3] = 0.0f;
#pragma unroll 1
        for (int c = q; c < NC; c += Q) {
            const int b0 = 4 * (4 * c + hb);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int b = b0 + k;
                uint32_t bb[kMmaNt][2];
                float s0[kMmaNt], s1[kMmaNt];
#pragma unroll
                for (int nt = 0; nt < kMmaNt; ++nt) {
                    const uint8_t* xb = x + ((size_t) tb[nt] * NB + b) * kQ81B + 4 + q4 * 4;
                    bb[nt][0] = __ldg(reinterpret_cast<const uint32_t*>(xb));
                    bb[nt][1] = __ldg(reinterpret_cast<const uint32_t*>(xb + 16));
                    s0[nt] = __half2float(__ldg(reinterpret_cast<const __half*>(x + ((size_t) tc0[nt] * NB + b) * kQ81B)));
                    s1[nt] = __half2float(__ldg(reinterpret_cast<const __half*>(x + ((size_t) tc1[nt] * NB + b) * kQ81B)));
                }
#pragma unroll
                for (int mi = 0; mi < RM; ++mi) {
                    const uint8_t* wr = wa + (size_t) mi * 16 * K + b * 32;
                    uint32_t a[4];
                    a[0] = __ldg(reinterpret_cast<const uint32_t*>(wr));
                    a[1] = __ldg(reinterpret_cast<const uint32_t*>(wr + (size_t) 8 * K));
                    a[2] = __ldg(reinterpret_cast<const uint32_t*>(wr + 16));
                    a[3] = __ldg(reinterpret_cast<const uint32_t*>(wr + (size_t) 8 * K + 16));
#pragma unroll
                    for (int nt = 0; nt < kMmaNt; ++nt) {
                        int d[4] = {0, 0, 0, 0};
                        mma_s8(d, a, bb[nt][0], bb[nt][1]);
                        acc[mi][nt][0] = fmaf(s0[nt], (float) d[0], acc[mi][nt][0]);   // row g, column 2 q4
                        acc[mi][nt][1] = fmaf(s1[nt], (float) d[1], acc[mi][nt][1]);   // row g, column 2 q4 + 1
                        acc[mi][nt][2] = fmaf(s0[nt], (float) d[2], acc[mi][nt][2]);   // row g + 8
                        acc[mi][nt][3] = fmaf(s1[nt], (float) d[3], acc[mi][nt][3]);
                    }
                }
            }
        }
#pragma unroll
        for (int mi = 0; mi < RM; ++mi)
#pragma unroll
            for (int nt = 0; nt < kMmaNt; ++nt)
#pragma unroll
                for (int e = 0; e < 4; ++e) v[mi][nt][e] = q == 0 ? acc[mi][nt][e] : v[mi][nt][e] + acc[mi][nt][e];
    }
#pragma unroll
    for (int mi = 0; mi < RM; ++mi)
#pragma unroll
        for (int nt = 0; nt < kMmaNt; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) hs[hb][mi * 16 + g + (e >> 1) * 8][nt * 8 + 2 * q4 + (e & 1)] = v[mi][nt][e];
    __syncthreads();
    for (int i = threadIdx.x; i < R * kMmaTokens; i += 128) {
        const int r = i % R, t = i / R;
        if (tok0 + t >= ncols) break;
        const float rs = __ldg(reinterpret_cast<const float*>(wm + (size_t) n_out * K) + row + r);
        y[(size_t) (tok0 + t) * n_out + row + r] = __fmul_rn((hs[0][r][t] + hs[1][r][t]) + (hs[2][r][t] + hs[3][r][t]), rs);
    }
}

template <int CH, int RM>
void launch_mma(int ncols, const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* x, cudaStream_t s) {
    launch_pdl(dense_sk_mma_kernel<CH, RM>, dim3((unsigned) ((n0 + n1) / (16 * RM)), (unsigned) ((ncols + kMmaTokens - 1) / kMmaTokens)),
               dim3(128), (size_t) 0, s, (const uint8_t*) w0, y0, n0, (const uint8_t*) w1, y1, n1, (const uint8_t*) x, ncols);
}

template <int T, int CH>
void launch_sk(int tiles, const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* x, cudaStream_t s) {
    launch_pdl(dense_sk_kernel<T, CH>, dim3((unsigned) ((n0 + n1) / kRowsPerCta), (unsigned) tiles), dim3(kRowsPerCta * 32), (size_t) 0,
               s, (const uint8_t*) w0, y0, n0, (const uint8_t*) w1, y1, n1, (const uint8_t*) x);
}

// tiles of eight columns in one launch, then the last tile of fewer (its own launch)
template <int CH>
void launch_ch(int ncols, const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* x, cudaStream_t s) {
    constexpr int NB = Chain<CH>::NB;
    if (ncols > kMmaWideFrom && n0 % 64 == 0 && n1 % 64 == 0) {   // the tensor-core form, the same bits
        if (ncols > kMmaWideRm4) launch_mma<CH, 4>(ncols, w0, y0, n0, w1, y1, n1, x, s);
        else launch_mma<CH, 1>(ncols, w0, y0, n0, w1, y1, n1, x, s);
        return;
    }
    const int full = ncols / 8, rest = ncols % 8;
    if (full > 0) launch_sk<8, CH>(full, w0, y0, n0, w1, y1, n1, x, s);
    if (rest == 0) return;
    const size_t c0 = (size_t) full * 8;
    const void* xr = (const uint8_t*) x + c0 * NB * kQ81B;
    float* y0r = y0 + c0 * n0;
    float* y1r = y1 != nullptr ? y1 + c0 * n1 : nullptr;
    switch (rest) {
        case 1: launch_sk<1, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
        case 2: launch_sk<2, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
        case 3: launch_sk<3, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
        case 4: launch_sk<4, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
        case 5: launch_sk<5, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
        case 6: launch_sk<6, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
        default: launch_sk<7, CH>(1, w0, y0r, n0, w1, y1r, n1, xr, s); break;
    }
}

}  // namespace

bool dense_sk_supported(int n_in, int ncols, int n_out0, int n_out1, const void* w0, const void* w1, const void* x) noexcept {
    return (n_in == 2048 || n_in == 4096) && ncols >= 1 && ncols <= 8 * 65535 && n_out0 % kRowsPerCta == 0 && (w1 == nullptr || n_out1 % kRowsPerCta == 0) &&
           ((uintptr_t) w0 & 15) == 0 && (w1 == nullptr || ((uintptr_t) w1 & 15) == 0) && ((uintptr_t) x & 3) == 0;
}

void dense_sk(const void* w0, float* y0, int n_out0, const void* w1, float* y1, int n_out1, const void* x_q8_1, int n_in, int ncols,
              void* stream) {
    const auto s = (cudaStream_t) stream;
    if (n_in == 2048) launch_ch<4>(ncols, w0, y0, n_out0, w1, y1, w1 ? n_out1 : 0, x_q8_1, s);
    else launch_ch<8>(ncols, w0, y0, n_out0, w1, y1, w1 ? n_out1 : 0, x_q8_1, s);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "dense_sk: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
