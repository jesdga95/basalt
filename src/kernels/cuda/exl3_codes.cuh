// src/kernels/cuda/exl3_codes.cuh - the EXL3 and STQ-PAIR1 trellis decoding primitives shared by exl3_kernels.cu
// and the decode MoE peer's persistent kernel: the PAIR1 codeword decode, the tile and window helpers, the mul1
// codebook value and the 128-point Hadamard transform.  Device code only: no kernels and no host launcher.
// The trellis layout, the mul1 codebook and the tile order are ExLlamaV3's (exllamav3_ext/quant, commit
// bd1f519172406a9560bd5c90e61000691bb69a07; MIT, Copyright (c) 2025 Turboderp, see THIRD_PARTY_LICENSES).  The
// kernels are Basalt's own.
#pragma once

#include "basalt/kernels/cpu/exl3_cpu.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {
namespace {

constexpr int kHad = cpu::kExl3Had;

// The two fp16 weights of a PAIR1 codeword, low half first, scaled by 4096.0h (0x6c00) into normal fp16 range so
// HMMA never hits FP16 subnormal inputs (e == 0 happens on ~25% of halves before scaling).
// All 25 PAIR1 rates have rot in {3, 19}; pre-swapping mask1's 16-bit halves for rot == 19 collapses all rates to
// an immediate rot = 3 because __hadd2(lo, hi) is commutative in the two halves.
__device__ __forceinline__ uint32_t pair_bits_rot3(uint32_t cw, uint32_t mult, uint32_t mask0, uint32_t mask1_rot3) {
    const uint32_t product = cw * mult;
    const uint32_t h0 = product & mask0;
    const uint32_t h1 = __funnelshift_l(product, product, 3) & mask1_rot3;
    const uint32_t lo = __byte_perm(h0, h1, 0x5410);
    const uint32_t hi = __byte_perm(h0, h1, 0x7632);
    const __half2 sum = __hadd2(*(const __half2*) &lo, *(const __half2*) &hi);
    const __half2 scale = __halves2half2(__ushort_as_half(0x6c00u), __ushort_as_half(0x6c00u));
    const __half2 w = __hmul2(sum, scale);
    return *(const uint32_t*) &w;
}

// PAIR1_ROWS, verbatim from Sushi's src/exl3/expert_exl3.zig (one row per even rate n = 24, 26, ..., 64), with
// n = 16, 18, 20, 22 prepended reusing the n24/n26 row.
struct PairRow {
    uint32_t mult, rot, mask0, mask1;
};
constexpr PairRow kPairRows[25] = {
    {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},   // n16
    {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},   // n18
    {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},   // n20
    {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},   // n22
    {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},   // n24
    {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},   // n26
    {0x7AA2BE15u, 3, 0x8ED78C13u, 0x8ECE8C03u},   // n28
    {0x7B229E11u, 3, 0x8ED78C13u, 0x8ECE8C03u},   // n30
    {0x3B22BE15u, 3, 0x8ED78C13u, 0x8ECE8C03u},   // n32
    {0x46C63E17u, 19, 0x8F9A8E6E, 0x8E258FFEu},   // n34
    {0x46C63E17u, 19, 0x8F9A8E6E, 0x8E258FFEu},   // n36
    {0x46C63E17u, 19, 0x8E6E8F9A, 0x8E258FFEu},   // n38
    {0x46C63E17u, 19, 0x8F9A8E6E, 0x8E258FFEu},   // n40
    {0xF75D60FFu, 19, 0x8E6E8F9A, 0x8E258FFEu},   // n42
    {0xF75D60FFu, 19, 0x8E6E8F9A, 0x8E258FFEu},   // n44
    {0xF75D60FFu, 19, 0x8E6E8F9A, 0x8E258FFEu},   // n46
    {0xF75D60FFu, 19, 0x8E6E8F9A, 0x8E258FFEu},   // n48
    {0xF75D60FFu, 19, 0x8E6E8F9A, 0x8E258FFEu},   // n50
    {0xF75D60FFu, 19, 0x8E6E8F9A, 0x8E258FFEu},   // n52
    {0xF75D60FFu, 19, 0x8E6E8F9A, 0x8E258FFEu},   // n54
    {0x82439F67u, 19, 0x8E6E8F9A, 0x8E258FAEu},   // n56
    {0xE2C7FC0Du, 19, 0x8F408FB0, 0x8F918F89u},   // n58
    {0xE2C7FC0Du, 19, 0x8F408FA0, 0x8F118FC9u},   // n60
    {0xE2C7FC0Du, 19, 0x8F408FA0, 0x8F118FC9u},   // n62
    {0xE2C7FC0Du, 19, 0x8F408FA0, 0x8F118FC9u},   // n64
};
__host__ __device__ constexpr PairRow pair_row(int n) { return kPairRows[(n - cpu::kStqPairMinN) / 2]; }
// The row of a rate known only at run time, on the device: the same table, read with constant indices.
__device__ __forceinline__ PairRow pair_row_dyn(int n) {
    switch (n) {
#define X(I) case cpu::kStqPairMinN + 2 * I: return kPairRows[I];
        X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15) X(16) X(17) X(18) X(19) X(20)
        X(21) X(22) X(23) X(24)
#undef X
        default: return kPairRows[0];
    }
}
__host__ __device__ constexpr uint32_t pair_mask1_rot3(const PairRow& p) {
    return p.rot == 19 ? ((p.mask1 >> 16) | (p.mask1 << 16)) : p.mask1;
}

// the bit just past step t's last bit (cpu::exl3_step_end)
__host__ __device__ constexpr int step_end(int k2, int t) {
    return k2 % 2 == 0 ? (t + 1) * (k2 / 2) : ((t + 1) / 2) * k2 + (t % 2 == 0 ? k2 / 2 : 0);
}

// STQ-Trellis (PAIR1): the same trellis with a pair codebook.  Step t ends at ((t + 1) n) >> 4 and a tile is n / 2
// words (2 n bytes); N is the rate, 0 for the mul1 codebook.  Everything below is templated on (K2, N) so one code
// path serves both codebooks.
__host__ __device__ constexpr int pair_step_end(int n, int t) { return ((t + 1) * n) >> 4; }
template<int K2, int N> __host__ __device__ constexpr int step_end_of(int t) { return N ? pair_step_end(N, t) : step_end(K2, t); }
template<int K2, int N> __host__ __device__ constexpr int tile_words() { return N ? N / 2 : 4 * K2; }
// words from one input tile of a band to the next: mul1 stores [OT][IT][tile], PAIR1 [OT/2][IT][2][tile]
template<int K2, int N> __host__ __device__ constexpr int tile_stride() { return N ? 2 * tile_words<K2, N>() : tile_words<K2, N>(); }

// The codebook value of a state: fp16(fma(1024 + S, k_inv, k_bias)), S the byte sum of state * 0x83DCD12D; 0x6400
// is 1024 as fp16 and its mantissa step there is 1.
__device__ __forceinline__ float mul1(uint32_t state) {
    const uint32_t s = __dp4a(state * cpu::kExl3Mul1, 0x01010101u, 0x6400u);
    return __half2float(__hfma(__ushort_as_half((unsigned short) s), __ushort_as_half((unsigned short) 0x1eee),
                               __ushort_as_half((unsigned short) 0xc931)));
}

// The 64 stream bits that end at bit `e` of a tail-biting tile of tile_words() uint32 words, most significant bit
// first.
template<int K2, int N = 0>
__device__ __forceinline__ uint64_t window(const uint32_t* __restrict__ tile, int e) {
    constexpr int W = tile_words<K2, N>();
    const int hi = (e - 1) >> 5, s = ((hi + 1) << 5) - e;
    const int m1 = hi == 0 ? W - 1 : hi - 1, m2 = m1 == 0 ? W - 1 : m1 - 1;
    const uint64_t w = ((uint64_t) __ldg(tile + m1) << 32) | __ldg(tile + hi);
    return (w >> s) | (((uint64_t) __ldg(tile + m2) << 32) << (32 - s));
}

// The same window's last 32 bits.
template<int K2, int N = 0>
__device__ __forceinline__ uint32_t window32(const uint32_t* __restrict__ tile, int e) {
    constexpr int W = tile_words<K2, N>();
    const int hi = (e - 1) >> 5, s = ((hi + 1) << 5) - e;
    return __funnelshift_r(__ldg(tile + hi), __ldg(tile + (hi == 0 ? W - 1 : hi - 1)), s);
}

// The states of steps 8 lane .. 8 lane + 7.  Step 8 lane is even, so the steps' ends relative to the first are the
// same for every lane.  W is the codeword window width (16 for W16 / EXL3, 18 for PAIR1 W18); eight states span
// 16 bits more than seven steps: one 32-bit window up to 2 bits per weight for W16 (and none for W18 at rates >= 44,
// where the odd-step pairs fit in two 32-bit windows), two 64-bit windows otherwise.
template<int K2, int N = 0, int W = 16>
__device__ __forceinline__ void states8(const uint32_t* __restrict__ tile, int lane, uint32_t (&st)[8]) {
    constexpr uint32_t kMask = (1u << W) - 1u;
    const int e0 = step_end_of<K2, N>(8 * lane - 1);   // the bit before step 8 lane
    constexpr int kEnd[8] = {step_end_of<K2, N>(0), step_end_of<K2, N>(1), step_end_of<K2, N>(2), step_end_of<K2, N>(3),
                             step_end_of<K2, N>(4), step_end_of<K2, N>(5), step_end_of<K2, N>(6), step_end_of<K2, N>(7)};
    if constexpr (N > 0) {
        // PAIR1 uses only the four odd steps 1, 3, 5, 7: one 32-bit window covers rates whose odd-step span plus the
        // window fits; otherwise one 32-bit window per pair of odd steps.
        if constexpr (kEnd[7] - kEnd[1] + W <= 32) {
            const uint32_t v = window32<K2, N>(tile, e0 + kEnd[7]);
#pragma unroll
            for (int i = 1; i < 8; i += 2) st[i] = (v >> (kEnd[7] - kEnd[i])) & kMask;
        } else if constexpr (N == 48 && W == 18) {
            // Sushi OPT1: n48's two windows always fit in the same pair of adjacent words {hiB-1, hiB}: no third
            // word load and no 64-bit double shift. Window A is a shift of the low word on lanes hiA == hiB - 1.
            constexpr int TW = tile_words<K2, N>();
            const int ea = e0 + kEnd[3], eb = e0 + kEnd[7];
            const int hi0 = (ea - 1) >> 5, hi1 = (eb - 1) >> 5;
            const int m1 = hi1 == 0 ? TW - 1 : hi1 - 1;
            const int s0 = ((hi0 + 1) << 5) - ea, s1 = ((hi1 + 1) << 5) - eb;
            const uint32_t w_hi = __ldg(tile + hi1), w_lo = __ldg(tile + m1);
            const uint32_t v0 = hi1 == hi0 ? __funnelshift_r(w_hi, w_lo, s0) : (w_lo >> s0);
            const uint32_t v1 = __funnelshift_r(w_hi, w_lo, s1);
            st[1] = (v0 >> (kEnd[3] - kEnd[1])) & kMask;
            st[3] = v0 & kMask;
            st[5] = (v1 >> (kEnd[7] - kEnd[5])) & kMask;
            st[7] = v1 & kMask;
        } else if constexpr (N > 0 && W == 18 && kEnd[3] - kEnd[1] + W <= 32 && kEnd[7] - kEnd[5] + W <= 32) {
            // PAIR1 KIND=2: both windows are pure 32-bit funnels; the second window starts in the same or the next
            // word, so read two words and only a third when hi1 == hi0 + 1.
            constexpr int TW = tile_words<K2, N>();
            const int ea = e0 + kEnd[3], eb = e0 + kEnd[7];
            const int hi0 = (ea - 1) >> 5, hi1 = (eb - 1) >> 5;
            const int m0 = hi0 == 0 ? TW - 1 : hi0 - 1;
            const int s0 = ((hi0 + 1) << 5) - ea, s1 = ((hi1 + 1) << 5) - eb;
            const uint32_t w0 = __ldg(tile + hi0), w1 = __ldg(tile + m0);
            const uint32_t v0 = __funnelshift_r(w0, w1, s0);
            uint32_t v1;
            if (hi1 == hi0) {
                v1 = __funnelshift_r(w0, w1, s1);
            } else {
                const uint32_t w2 = __ldg(tile + hi1);
                v1 = __funnelshift_r(w2, w0, s1);
            }
            st[1] = (v0 >> (kEnd[3] - kEnd[1])) & kMask;
            st[3] = v0 & kMask;
            st[5] = (v1 >> (kEnd[7] - kEnd[5])) & kMask;
            st[7] = v1 & kMask;
        } else if constexpr (kEnd[3] - kEnd[1] + W <= 32 && kEnd[7] - kEnd[5] + W <= 32) {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const uint32_t v = window32<K2, N>(tile, e0 + kEnd[4 * g + 3]);
                st[4 * g + 1] = (v >> (kEnd[4 * g + 3] - kEnd[4 * g + 1])) & kMask;
                st[4 * g + 3] = v & kMask;
            }
        } else {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const uint64_t v = window<K2, N>(tile, e0 + kEnd[4 * g + 3]);
                st[4 * g + 1] = (uint32_t) (v >> (kEnd[4 * g + 3] - kEnd[4 * g + 1])) & kMask;
                st[4 * g + 3] = (uint32_t) v & kMask;
            }
        }
    } else if constexpr (kEnd[7] - kEnd[0] + W <= 32) {
        const uint32_t v = window32<K2, N>(tile, e0 + kEnd[7]);
#pragma unroll
        for (int i = 0; i < 8; ++i) st[i] = (v >> (kEnd[7] - kEnd[i])) & kMask;
    } else if constexpr (kEnd[3] - kEnd[0] + W <= 32 && kEnd[7] - kEnd[4] + W <= 32) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint32_t v = window32<K2, N>(tile, e0 + kEnd[4 * g + 3]);
#pragma unroll
            for (int i = 0; i < 4; ++i) st[4 * g + i] = (v >> (kEnd[4 * g + 3] - kEnd[4 * g + i])) & kMask;
        }
    } else {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint64_t v = window<K2, N>(tile, e0 + kEnd[4 * g + 3]);
#pragma unroll
            for (int i = 0; i < 4; ++i) st[4 * g + i] = (uint32_t) (v >> (kEnd[4 * g + 3] - kEnd[4 * g + i])) & kMask;
        }
    }
}

// states8's reads, split in two so a tile's words can be loaded ahead of the arithmetic: the tile words that
// hold lane `lane`'s eight states, and the shifts that take them out (the same windows as states8).
template<int K2, int N = 0, int W = 16>
struct LaneWin {
    static constexpr int TW = tile_words<K2, N>();
    static constexpr uint32_t kMask = (1u << W) - 1u;
    static constexpr int first_step = N > 0 ? 1 : 0;
    static constexpr int kind = step_end_of<K2, N>(7) - step_end_of<K2, N>(first_step) + W <= 32 ? 1
                              : (step_end_of<K2, N>(3) - step_end_of<K2, N>(first_step) + W <= 32 &&
                                 step_end_of<K2, N>(7) - step_end_of<K2, N>(4 + first_step) + W <= 32) ? 2 : 3;
    // PAIR1 KIND=2 windows always start in the same or the next 32-bit word (hi1 - hi0 in {0, 1}), so a lane reads
    // at most three distinct words (two when both windows share the same hi word). N=48 and N=64 W18 are the
    // two-word cases (Sushi OPT1/OPT2 adapted to the CUDA lane layout).
    static constexpr bool kPairDedup = N > 0 && kind == 2 && W == 18;
    static constexpr bool kPair64 = kPairDedup && N == 64 && W == 18;
    static constexpr bool kPair48 = kPairDedup && N == 48 && W == 18;
    static constexpr int NW = kind == 1 ? 2 : (kPair64 || kPair48) ? 2 : kPairDedup ? 3 : (kind == 2 ? 4 : 6);
    int idx[NW];
    int sh[2];
    bool same = false;
    __device__ __forceinline__ explicit LaneWin(int lane) {
        if constexpr (kPair64) {
            idx[0] = lane;
            idx[1] = (lane + 31) & 31;
            sh[0] = 16;
            sh[1] = 0;
            same = true;
        } else if constexpr (kPair48) {
            const int e0 = step_end_of<K2, N>(8 * lane - 1);
            const int ea = e0 + step_end_of<K2, N>(3), eb = e0 + step_end_of<K2, N>(7);
            const int hi0 = (ea - 1) >> 5, hi1 = (eb - 1) >> 5;
            idx[0] = hi1;
            idx[1] = hi1 == 0 ? TW - 1 : hi1 - 1;
            sh[0] = ((hi0 + 1) << 5) - ea;
            sh[1] = ((hi1 + 1) << 5) - eb;
            same = hi1 == hi0;
        } else if constexpr (kPairDedup) {
            const int e0 = step_end_of<K2, N>(8 * lane - 1);
            const int ea = e0 + step_end_of<K2, N>(3), eb = e0 + step_end_of<K2, N>(7);
            const int hi0 = (ea - 1) >> 5, hi1 = (eb - 1) >> 5;
            idx[0] = hi0;
            idx[1] = hi0 == 0 ? TW - 1 : hi0 - 1;
            idx[2] = hi1;
            sh[0] = ((hi0 + 1) << 5) - ea;
            sh[1] = ((hi1 + 1) << 5) - eb;
            same = hi1 == hi0;
        } else {
            const int e0 = step_end_of<K2, N>(8 * lane - 1);
#pragma unroll
            for (int g = 0; g < (kind == 1 ? 1 : 2); ++g) {
                const int e = e0 + (kind == 1 ? step_end_of<K2, N>(7) : step_end_of<K2, N>(4 * g + 3));
                const int hi = (e - 1) >> 5, m1 = hi == 0 ? TW - 1 : hi - 1;
                sh[g] = ((hi + 1) << 5) - e;
                if constexpr (kind == 3) {
                    idx[3 * g] = hi;
                    idx[3 * g + 1] = m1;
                    idx[3 * g + 2] = m1 == 0 ? TW - 1 : m1 - 1;
                } else {
                    idx[2 * g] = hi;
                    idx[2 * g + 1] = m1;
                }
            }
        }
    }
    __device__ __forceinline__ void load(const uint32_t* tile, uint32_t (&w)[NW]) const {
        if constexpr (kPair48) {
            w[0] = tile[idx[0]];
            w[1] = tile[idx[1]];
        } else if constexpr (kPair64) {
            w[0] = tile[idx[0]];
            w[1] = __shfl_sync(0xffffffffu, w[0], idx[1]);
        } else if constexpr (kPairDedup) {
            w[0] = tile[idx[0]];
            w[1] = tile[idx[1]];
            w[2] = tile[idx[2]];
        } else {
#pragma unroll
            for (int j = 0; j < NW; ++j) w[j] = tile[idx[j]];
        }
    }
    __device__ __forceinline__ void load_global(const uint32_t* tile, uint32_t (&w)[NW]) const {
        if constexpr (kPair48) {
            w[0] = __ldg(tile + idx[0]);
            w[1] = __ldg(tile + idx[1]);
        } else if constexpr (kPair64) {
            w[0] = __ldg(tile + idx[0]);
            w[1] = __shfl_sync(0xffffffffu, w[0], idx[1]);
        } else if constexpr (kPairDedup) {
            w[0] = __ldg(tile + idx[0]);
            w[1] = __ldg(tile + idx[1]);
            w[2] = __ldg(tile + idx[2]);
        } else {
#pragma unroll
            for (int j = 0; j < NW; ++j) w[j] = __ldg(tile + idx[j]);
        }
    }
    // the W bits at offset o of v, zero-extended
    static __device__ __forceinline__ uint32_t field(uint32_t v, int o) {
        // 16 bits as a byte permute after a shift by o % 8: states that share the residue share the shift, and at a
        // whole byte offset (every one at N 64) no shift is left
        if constexpr (W == 16) return __byte_perm(v >> (o & 7), 0u, (o >> 3) == 0 ? 0x4410 : (o >> 3) == 1 ? 0x4421 : 0x4432);
        else return (v >> o) & kMask;
    }
    __device__ __forceinline__ void states(const uint32_t (&w)[NW], uint32_t (&st)[8]) const {
        if constexpr (kind == 1) {
            const uint32_t v = __funnelshift_r(w[0], w[1], sh[0]);
            if constexpr (N > 0) {
#pragma unroll
                for (int i = 1; i < 8; i += 2) st[i] = field(v, step_end_of<K2, N>(7) - step_end_of<K2, N>(i));
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) st[i] = field(v, step_end_of<K2, N>(7) - step_end_of<K2, N>(i));
            }
        } else if constexpr (kPair48) {
            const uint32_t w_hi = w[0], w_lo = w[1];
            const uint32_t v0 = same ? __funnelshift_r(w_hi, w_lo, sh[0]) : (w_lo >> sh[0]);
            const uint32_t v1 = __funnelshift_r(w_hi, w_lo, sh[1]);
            st[1] = field(v0, step_end_of<K2, N>(3) - step_end_of<K2, N>(1));
            st[3] = field(v0, 0);
            st[5] = field(v1, step_end_of<K2, N>(7) - step_end_of<K2, N>(5));
            st[7] = field(v1, 0);
        } else if constexpr (kPair64) {
            const uint32_t v0 = __funnelshift_r(w[0], w[1], sh[0]);
            st[1] = field(v0, step_end_of<K2, N>(3) - step_end_of<K2, N>(1));
            st[3] = field(v0, 0);
            st[5] = field(w[0], step_end_of<K2, N>(7) - step_end_of<K2, N>(5));
            st[7] = field(w[0], 0);
        } else if constexpr (kPairDedup) {
            const uint32_t v0 = __funnelshift_r(w[0], w[1], sh[0]);
            const uint32_t v1 = __funnelshift_r(w[2], same ? w[1] : w[0], sh[1]);
            st[1] = field(v0, step_end_of<K2, N>(3) - step_end_of<K2, N>(1));
            st[3] = field(v0, 0);
            st[5] = field(v1, step_end_of<K2, N>(7) - step_end_of<K2, N>(5));
            st[7] = field(v1, 0);
        } else if constexpr (kind == 2) {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const uint32_t v = __funnelshift_r(w[2 * g], w[2 * g + 1], sh[g]);
                if constexpr (N > 0) {
                    st[4 * g + 1] = field(v, step_end_of<K2, N>(4 * g + 3) - step_end_of<K2, N>(4 * g + 1));
                    st[4 * g + 3] = field(v, 0);
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        st[4 * g + i] = field(v, step_end_of<K2, N>(4 * g + 3) - step_end_of<K2, N>(4 * g + i));
                }
            }
        } else {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const uint64_t x = ((uint64_t) w[3 * g + 1] << 32) | w[3 * g];
                const uint64_t v = (x >> sh[g]) | (((uint64_t) w[3 * g + 2] << 32) << (32 - sh[g]));
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    st[4 * g + i] = (uint32_t) (v >> (step_end_of<K2, N>(4 * g + 3) - step_end_of<K2, N>(4 * g + i))) &
                                    kMask;
            }
        }
    }
};

// In place over a block of 128 threads: the normalized Sylvester-Hadamard transform of the block's values, the
// butterflies of the scalar hadamard128. Stages 1..16 stay within a 32-thread warp (bit-exact shuffle, 0 barriers);
// only stages 32 and 64 exchange across warps via shared memory (4 barriers total instead of 14).
__device__ __forceinline__ float fwht128(float v, float* sm, int i) {
#pragma unroll
    for (int len = 1; len < 32; len <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, v, len);
        v = (i & len) ? o - v : v + o;
    }
#pragma unroll
    for (int len = 32; len < kHad; len <<= 1) {
        sm[i] = v;
        __syncthreads();
        const float o = sm[i ^ len];
        v = (i & len) ? o - v : v + o;
        __syncthreads();
    }
    return v * 0.08838834764831845f;
}

}  // namespace
}  // namespace basalt::kernels
