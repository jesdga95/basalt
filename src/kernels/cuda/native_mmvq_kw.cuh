// src/kernels/cuda/native_mmvq_kw.cuh - lab (LAB_KW=1): Q4_K and Q5_K matrices for a window of 4 to 16 tokens on the tensor cores: every weight is read once and the products cost next to nothing, so the time is the
// time to read the matrix, whatever the number of tokens.
//
// A block of threads takes tiles of 16 rows. Each of its warps owns KB of a row's NB blocks for the whole launch: the tokens' values for them stay in its registers, the
// weights stream through shared memory (cp.async, D steps deep). A product of 16 rows, 32 values and 8 tokens is one mma.m16n8k32 of bytes: exactly one sub-block with its own
// scale and minimum, and one q8_1 block of a token with its own scale. The warps' sums meet in shared memory, in the order of the warps.
//
// Not the bits of native_mmvq: the integers are the same, but 32 products are added before the first rounding where the exact layout rounds after eight. The order is fixed,
// so a call gives the same bits every time, and a row's bits do not depend on the other rows or tokens of the call.
#pragma once

#include "native_mmvq_multi.cuh"

#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace basalt::kernels {
namespace kw {

constexpr int M = 16;                      // rows of a tile
constexpr float kOne = 12582912.0f;        // 1.5 * 2^23: an integer below 2^22 added to its bits is that float plus the integer
constexpr int kBits = 0x4B400000;
__device__ __forceinline__ float as_float(int v) { return __int_as_float(kBits + v) - kOne; }

template<typename F> struct Fmt;
template<> struct Fmt<Q4KTraits> { static constexpr int kCodes = 16; static constexpr bool kHigh = false; };
template<> struct Fmt<Q5KTraits> { static constexpr int kCodes = 48; static constexpr bool kHigh = true; };

__device__ __forceinline__ void copy16(uint8_t* dst, const uint8_t* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void mma(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(kBits));
}

template<typename F, int NB, int NW, int NT, int D>
struct Shape {
    static constexpr int BS = int(sizeof(typename F::Block)), KB = NB / NW;
    static_assert(NW * KB == NB && BS % 16 == 0);
    static constexpr int kRing = D * M * BS, kActs = KB * 8 * NT * 64, kPart = NT * 4 * WARP;          // bytes a warp, bytes a warp, floats a warp
    static constexpr int kBytes = NW * (kRing + kActs) + 2 * NW * kPart * 4;
};

// `rows` rows a group (a multiple of 16), `groups` groups: group i's matrix behind that of i - 1, its values a token at [token][group][NB * 256], its sums at
// y[token * stride + group * rows + row]. T tokens, at most 8 NT.
// (launched through launch_pdl: x comes from the kernel before and is read after pdl_wait, so it is not __restrict__: the compiler would move those reads above the wait)
template<typename F, int NB, int NW, int NT, int D>
__global__ void __launch_bounds__(NW * WARP, 1) stream_kernel(const uint8_t* __restrict__ w, const Q81Block* x, float* y, int rows, int groups, int T, long long stride) {
    using S = Shape<F, NB, NW, NT, D>;
    constexpr int BS = S::BS, KB = S::KB, RB = NB * BS, E = BS / 16, CALLS = (M * E + WARP - 1) / WARP, Q = Fmt<F>::kCodes;
    extern __shared__ __align__(16) uint8_t smem[];
    const int tid = int(threadIdx.x), lane = tid % WARP, warp = tid / WARP, g = lane / 4, t = lane % 4;
    uint8_t* const ring = smem + warp * S::kRing;
    float4* const acts = reinterpret_cast<float4*>(smem + NW * S::kRing + warp * S::kActs);
    float* const part = reinterpret_cast<float*>(smem + NW * (S::kRing + S::kActs));

    const int group = int(blockIdx.x) % groups, first = int(blockIdx.x) / groups, per = (int(gridDim.x) + groups - 1 - group) / groups, tiles = rows / M;
    const int mine = first < tiles ? (tiles - first + per - 1) / per : 0, steps = mine * KB;
    const uint8_t* const wg = w + (std::size_t(group) * rows * NB + warp * KB) * BS;

    // where the lane's 16-byte pieces of a step (16 rows, one block each) come from and go to
    int from[CALLS], to[CALLS];
#pragma unroll
    for (int i = 0; i < CALLS; ++i) {
        const int e = lane + WARP * i, r = e / E, c = e % E;
        from[i] = r * RB + 16 * c;
        to[i] = r * BS + 16 * c;
    }
    const auto stage = [&](int s) {
        if (s < steps) {
            const uint8_t* const src = wg + std::size_t(first + s / KB * per) * M * RB + s % KB * BS;
            uint8_t* const dst = ring + s % D * (M * BS);
#pragma unroll
            for (int i = 0; i < CALLS; ++i)
                if (lane + WARP * i < M * E) copy16(dst + to[i], src + from[i]);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
#pragma unroll
    for (int s = 0; s < D - 1; ++s) stage(s);   // weights only: allowed before the wait
    pdl_wait();

    // the tokens' values for the warp's blocks: the lane's two words of each product, and for each q8_1 block its scale and the scale times the sum of its values
    uint32_t b[KB][8][NT][2];
#pragma unroll
    for (int k = 0; k < KB; ++k)
#pragma unroll
        for (int sb = 0; sb < 8; ++sb)
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int tok = 8 * n + g;
                float d = 0.0f;
                b[k][sb][n][0] = b[k][sb][n][1] = 0u;
                if (tok < T) {
                    const Q81Block* const q = x + (std::size_t(tok) * groups + group) * (NB * 8) + (warp * KB + k) * 8 + sb;
                    b[k][sb][n][0] = reinterpret_cast<const uint32_t*>(q->qs)[2 * t];
                    b[k][sb][n][1] = reinterpret_cast<const uint32_t*>(q->qs)[2 * t + 1];
                    d = __low2float(q->ds);
                }
                int sum = DP4A(0x01010101, int(b[k][sb][n][0]), DP4A(0x01010101, int(b[k][sb][n][1]), 0));
                sum += __shfl_xor_sync(0xffffffffu, sum, 1);
                sum += __shfl_xor_sync(0xffffffffu, sum, 2);
                if (t == 0) reinterpret_cast<float2*>(acts + (k * 8 + sb) * NT * 4 + n * 4)[g] = make_float2(d, d * float(sum));
            }
    __syncwarp();

    for (int i = 0; i < mine; ++i) {
        float acc[NT][4];
#pragma unroll
        for (int n = 0; n < NT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
#pragma unroll
        for (int k = 0; k < KB; ++k) {
            const int s = i * KB + k;
            stage(s + D - 1);
            if constexpr (D == 2) asm volatile("cp.async.wait_group 1;" ::: "memory");
            else if constexpr (D == 3) asm volatile("cp.async.wait_group 2;" ::: "memory");
            else asm volatile("cp.async.wait_group 3;" ::: "memory");
            static_assert(D >= 2 && D <= 4);
            const uint8_t* const buf = ring + s % D * (M * BS);
            const uint8_t* const row[2] = {buf + g * BS, buf + (g + 8) * BS};
            float fs[2][8], fm[2][8];
            uint2 high[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const uint4 h = *reinterpret_cast<const uint4*>(row[r]);
                const float2 dm = __half22float2(*reinterpret_cast<const half2*>(&h.x));
                const uint32_t sc[2] = {h.y & 0x3f3f3f3fu, (h.w & 0x0f0f0f0fu) | ((h.y >> 2) & 0x30303030u)};
                const uint32_t mi[2] = {h.z & 0x3f3f3f3fu, ((h.w >> 4) & 0x0f0f0f0fu) | ((h.z >> 2) & 0x30303030u)};
#pragma unroll
                for (int sb = 0; sb < 8; ++sb) {
                    fs[r][sb] = dm.x * as_float(int((sc[sb / 4] >> (8 * (sb % 4))) & 0xffu));
                    fm[r][sb] = -dm.y * as_float(int((mi[sb / 4] >> (8 * (sb % 4))) & 0xffu));
                }
                high[r] = Fmt<F>::kHigh ? *reinterpret_cast<const uint2*>(row[r] + 16 + 8 * t) : make_uint2(0u, 0u);
            }
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint2 v0 = *reinterpret_cast<const uint2*>(row[0] + Q + 32 * p + 8 * t), v1 = *reinterpret_cast<const uint2*>(row[1] + Q + 32 * p + 8 * t);
#pragma unroll
                for (int l = 0; l < 2; ++l) {
                    const int sb = 2 * p + l;
                    const auto code = [&](uint32_t v, uint32_t u) {
                        const uint32_t low = (v >> (4 * l)) & 0x0f0f0f0fu;
                        return Fmt<F>::kHigh ? low | (((u >> sb) << 4) & 0x10101010u) : low;
                    };
                    const uint32_t a0 = code(v0.x, high[0].x), a2 = code(v0.y, high[0].y), a1 = code(v1.x, high[1].x), a3 = code(v1.y, high[1].y);
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        int c[4];
                        mma(c, a0, a1, a2, a3, b[k][sb][n][0], b[k][sb][n][1]);
                        const float4 q = acts[(k * 8 + sb) * NT * 4 + n * 4 + t];   // scale and sum of the tokens 2 t and 2 t + 1
                        acc[n][0] += __fmaf_rn(__int_as_float(c[0]) - kOne, fs[0][sb] * q.x, fm[0][sb] * q.y);
                        acc[n][1] += __fmaf_rn(__int_as_float(c[1]) - kOne, fs[0][sb] * q.z, fm[0][sb] * q.w);
                        acc[n][2] += __fmaf_rn(__int_as_float(c[2]) - kOne, fs[1][sb] * q.x, fm[1][sb] * q.y);
                        acc[n][3] += __fmaf_rn(__int_as_float(c[3]) - kOne, fs[1][sb] * q.z, fm[1][sb] * q.w);
                    }
                }
            }
        }
        // the warps' parts of the tile's sums
        float* const half = part + (i & 1) * (NW * S::kPart);
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int f = 0; f < 4; ++f) half[warp * S::kPart + (4 * n + f) * WARP + lane] = acc[n][f];
        __syncthreads();
        const int row0 = (first + i * per) * M;
        for (int slot = tid; slot < S::kPart; slot += NW * WARP) {
            const int ln = slot % WARP, f = slot / WARP % 4, n = slot / (4 * WARP), tok = 8 * n + 2 * (ln % 4) + f % 2;
            if (tok < T) {
                float v = half[slot];
#pragma unroll
                for (int o = 1; o < NW; ++o) v += half[o * S::kPart + slot];
                y[std::size_t(tok) * stride + std::size_t(group) * rows + row0 + ln / 4 + f / 2 * 8] = v;
            }
        }
    }
}

// Loads the kernel on the current device and gives it its shared memory, once.
template<typename F, int NB, int NW, int NT, int D>
cudaError_t prepare() {
    static bool ready[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (ready[dev & 15]) return cudaSuccess;
    const cudaError_t e = cudaFuncSetAttribute(stream_kernel<F, NB, NW, NT, D>, cudaFuncAttributeMaxDynamicSharedMemorySize, Shape<F, NB, NW, NT, D>::kBytes);
    ready[dev & 15] = e == cudaSuccess;
    return e;
}

template<typename F, int NB, int NW, int NT, int D>
cudaError_t launch(const void* w, const void* x, float* y, int rows, int groups, int T, long long stride, int blocks, cudaStream_t s) {
    constexpr int bytes = Shape<F, NB, NW, NT, D>::kBytes;
    if (const cudaError_t e = prepare<F, NB, NW, NT, D>(); e != cudaSuccess) return e;
    const int most = rows / M * groups;
    launch_pdl(stream_kernel<F, NB, NW, NT, D>, dim3(unsigned(blocks < most ? blocks : most)), dim3(NW * WARP), bytes, s, static_cast<const uint8_t*>(w), static_cast<const Q81Block*>(x), y,
               rows, groups, T, stride);
    return cudaPeekAtLastError();
}

}  // namespace kw
}  // namespace basalt::kernels

namespace basalt::kernels {
namespace kw {

/// lab: LAB_KW=N: matrices for N tokens and more (up to 16) go through stream_kernel; 0 or unset: never.
inline int least() {
    static const int n = [] { const char* v = std::getenv("LAB_KW"); return v != nullptr ? std::atoi(v) : 0; }();
    return n;
}

inline int sms() {
    static int known[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    int& n = known[dev & 15];
    if (n == 0 && cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) n = 36;
    return n;
}

// The shapes of a large mixture-of-experts model's matrices, each as it measured best on a card of 36 processors: warps a block, steps deep, blocks a processor.
template<typename Fn>
bool each_shape(const Fn& fn) {   // fn<F, NB, NW, D>(blocks a processor); true: taken
    return fn.template operator()<Q4KTraits, 32, 8, 2>(1) || fn.template operator()<Q4KTraits, 5, 5, 2>(2) || fn.template operator()<Q5KTraits, 20, 5, 2>(1) ||
           fn.template operator()<Q5KTraits, 9, 3, 3>(2) || fn.template operator()<Q5KTraits, 16, 4, 2>(2) || fn.template operator()<Q5KTraits, 24, 6, 2>(1);
}

/// A kernel's first launch can wait for the whole card, and the card may wait for a word the host has yet to raise: all of them are loaded at the first call on a card.
inline void load_all() {
    static bool loaded[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (loaded[dev & 15]) return;
    loaded[dev & 15] = true;
    each_shape([&]<typename F, int NB, int NW, int D>(int) {   // (&: without a capture nvcc warns about its way to a plain function)
        (void) prepare<F, NB, NW, 1, D>();
        (void) prepare<F, NB, NW, 2, D>();
        return false;
    });
}

/// `groups` matrices of `rows` rows and n_in values each; false: the caller's own kernels.
inline bool run(int type, const void* w, const void* x, float* y, int n_in, int rows, int groups, int T, cudaStream_t s) {
    if (least() <= 0 || (type != 12 && type != 13)) return false;
    load_all();
    if (T < least() || T > 16 || n_in % 256 != 0 || rows % M != 0 || (reinterpret_cast<std::uintptr_t>(w) & 15) != 0) return false;
    return each_shape([&]<typename F, int NB, int NW, int D>(int a_sm) {
        if (n_in != NB * 256 || (type == 12) != std::is_same_v<F, Q4KTraits>) return false;
        const int blocks = sms() * a_sm;
        const long long stride = (long long) rows * groups;
        const cudaError_t e = T <= 8 ? launch<F, NB, NW, 1, D>(w, x, y, rows, groups, T, stride, blocks, s) : launch<F, NB, NW, 2, D>(w, x, y, rows, groups, T, stride, blocks, s);
        if (e != cudaSuccess) throw std::runtime_error(std::string("native MMVQ stream launch: ") + cudaGetErrorString(e));
        return true;
    });
}

}  // namespace kw
}  // namespace basalt::kernels
