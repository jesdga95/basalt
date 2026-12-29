// src/kernels/cuda/stq_pair_common.cuh - header-only device helpers shared by the dense STQ-Trellis (PAIR1) decode
// and prompt kernels (no __global__ definitions).
// Codebook constants (PAIR1_ROWS, pair1-w16-v1, digest c089b4eb) match tools/convert/stq.py and exl3_common.cuh.
#pragma once

#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/ptx_async.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels::stq_detail {

constexpr int kHad = 128;

struct PairRow {
    uint32_t mult, rot, mask0, mask1;
};

__host__ __device__ constexpr PairRow pair_row(int n) {
    constexpr PairRow kRows[21] = {
        {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},    // n24
        {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},    // n26
        {0x7AA2BE15u, 3, 0x8ED78C13u, 0x8ECE8C03u},    // n28
        {0x7B229E11u, 3, 0x8ED78C13u, 0x8ECE8C03u},    // n30
        {0x3B22BE15u, 3, 0x8ED78C13u, 0x8ECE8C03u},    // n32
        {0x46C63E17u, 19, 0x8F9A8E6Eu, 0x8E258FFEu},   // n34
        {0x46C63E17u, 19, 0x8F9A8E6Eu, 0x8E258FFEu},   // n36
        {0x46C63E17u, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n38
        {0x46C63E17u, 19, 0x8F9A8E6Eu, 0x8E258FFEu},   // n40
        {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n42
        {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n44
        {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n46
        {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n48
        {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n50
        {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n52
        {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n54
        {0x82439F67u, 19, 0x8E6E8F9Au, 0x8E258FAEu},   // n56
        {0xE2C7FC0Du, 19, 0x8F408FB0u, 0x8F918F89u},   // n58
        {0xE2C7FC0Du, 19, 0x8F408FA0u, 0x8F118FC9u},   // n60
        {0xE2C7FC0Du, 19, 0x8F408FA0u, 0x8F118FC9u},   // n62
        {0xE2C7FC0Du, 19, 0x8F408FA0u, 0x8F118FC9u},   // n64
    };
    return kRows[(n - 24) / 2];
}
__host__ __device__ constexpr uint32_t pair_mask1_rot3(const PairRow& p) {
    return p.rot == 19 ? ((p.mask1 >> 16) | (p.mask1 << 16)) : p.mask1;
}
__host__ __device__ constexpr int pair_step_end(int n, int t) { return ((t + 1) * n) >> 4; }
/// The codeword mask of a window width: 16 bits (W16) or 18 bits (W18, rates 44..64). Both windows share the
/// PAIR1_ROWS table; only the extraction widens (src/kernels/cpu/stq_pair_cpu.cpp window_bits).
__host__ __device__ constexpr uint32_t pair_cw_mask(int window) { return window == 18 ? 0x3FFFFu : 0xFFFFu; }

/// One matrix's PAIR1 decode parameters (a mixed-rate or mixed-window dual's two matrices differ).
struct PairParams {
    uint32_t mult, mask0, mask1, cw_mask;
};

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

__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// FP16-accumulate MMA (used for per-128-K-block partial sums folded into FP32 outer accum; the higher-rate form).
__device__ __forceinline__ void mma16816_f16(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Fold one FP16 pair-accumulated 16x8 block into FP32 outer accumulators with identical rounding order in every
// decode kernel, so all T = 1..64 produce bit-identical rows.
__device__ __forceinline__ void fold_f16_block(float (&rh0)[4], float (&rh1)[4],
                                               const uint32_t (&dh0)[2], const uint32_t (&dh1)[2],
                                               float s0, float s1) {
    const float2 p0a = __half22float2(*reinterpret_cast<const __half2*>(&dh0[0]));
    const float2 p0b = __half22float2(*reinterpret_cast<const __half2*>(&dh0[1]));
    const float2 p1a = __half22float2(*reinterpret_cast<const __half2*>(&dh1[0]));
    const float2 p1b = __half22float2(*reinterpret_cast<const __half2*>(&dh1[1]));
    rh0[0] = fmaf(p0a.x, s0, rh0[0]);
    rh0[1] = fmaf(p0a.y, s1, rh0[1]);
    rh0[2] = fmaf(p0b.x, s0, rh0[2]);
    rh0[3] = fmaf(p0b.y, s1, rh0[3]);
    rh1[0] = fmaf(p1a.x, s0, rh1[0]);
    rh1[1] = fmaf(p1a.y, s1, rh1[1]);
    rh1[2] = fmaf(p1b.x, s0, rh1[2]);
    rh1[3] = fmaf(p1b.y, s1, rh1[3]);
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* glob_ptr) {
    const unsigned smem_addr = (unsigned) __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}

// The same with an L2 policy. A decode pass reads a weight once: with ptx::evict_first_policy() its line is the first to
// leave L2, and the activations stay.
__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* glob_ptr, uint64_t pol) {
    const unsigned smem_addr = (unsigned) __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(glob_ptr), "l"(pol));
}

__device__ __forceinline__ void cp_async_ca_8(void* smem_ptr, const void* glob_ptr) {
    const unsigned smem_addr = (unsigned) __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(smem_addr), "l"(glob_ptr));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }

template<int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}

// Compile-time PAIR1 bit-window extractor for hot rates. `cw_mask` is runtime (0xFFFF for W16, 0x3FFFF for W18) so
// one instantiation serves both windows: every W18 rate (n >= 44) takes kind 2, and both windows satisfy hi1 - hi0 in
// {0, 1}. N = 64 reads 1 word + 1 warp shuffle (v1 == w[0]); N = 48 (COMPACT) reads 2 words {hi1, hi1 - 1} (window 0
// funnels {w[1], w[1]} when hi1 == hi0 + 1, leaving 28 valid bits vs <= 24 needed); other COMPACT kind-2 rates read
// 3 words {hi0, hi0 - 1, hi1}, while COMPACT = false keeps the 4-word load. Callers must invoke load()/load_ldg() from
// a warp-convergent region with warp-uniform tile pointer.
template<int N, bool COMPACT = true>
struct StaticPairWin {
    static constexpr int W = N >> 1;
    static constexpr int kind = (pair_step_end(N, 7) - pair_step_end(N, 1) + 16 <= 32) ? 1 : 2;
    static constexpr bool kPair64 = (N == 64);
    static constexpr bool kPair48 = COMPACT && (N == 48);
    static constexpr bool kPair3 = COMPACT && kind == 2 && !kPair64 && !kPair48;
    static constexpr int NW = (kind == 1 || kPair64 || kPair48) ? 2 : (kPair3 ? 3 : 4);
    int idx[NW];
    int sh[2];
    bool same;
    __device__ __forceinline__ explicit StaticPairWin(int lane) {
        if constexpr (kPair64) {
            idx[0] = lane;
            idx[1] = (lane + 31) & 31;
            sh[0] = 16;
            sh[1] = 0;
            same = true;
        } else if constexpr (kPair48) {
            const int e0 = pair_step_end(N, 8 * lane - 1);
            const int ea = e0 + pair_step_end(N, 3), eb = e0 + pair_step_end(N, 7);
            const int hi0 = (ea - 1) >> 5, hi1 = (eb - 1) >> 5;
            idx[0] = hi1;
            idx[1] = hi1 == 0 ? W - 1 : hi1 - 1;
            sh[0] = ((hi0 + 1) << 5) - ea;
            sh[1] = ((hi1 + 1) << 5) - eb;
            same = hi1 == hi0;
        } else if constexpr (kind == 1) {
            const int e0 = pair_step_end(N, 8 * lane - 1);
            const int e = e0 + pair_step_end(N, 7);
            const int hi = (e - 1) >> 5;
            idx[0] = hi;
            idx[1] = hi == 0 ? W - 1 : hi - 1;
            sh[0] = ((hi + 1) << 5) - e;
            sh[1] = 0;
            same = true;
        } else if constexpr (kPair3) {
            const int e0 = pair_step_end(N, 8 * lane - 1);
            const int ea = e0 + pair_step_end(N, 3), eb = e0 + pair_step_end(N, 7);
            const int hi0 = (ea - 1) >> 5, hi1 = (eb - 1) >> 5;
            idx[0] = hi0;
            idx[1] = hi0 == 0 ? W - 1 : hi0 - 1;
            idx[2] = hi1;
            sh[0] = ((hi0 + 1) << 5) - ea;
            sh[1] = ((hi1 + 1) << 5) - eb;
            same = hi1 == hi0;
        } else {
            const int e0 = pair_step_end(N, 8 * lane - 1);
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const int e = e0 + pair_step_end(N, 4 * g + 3);
                const int hi = (e - 1) >> 5, m1 = hi == 0 ? W - 1 : hi - 1;
                sh[g] = ((hi + 1) << 5) - e;
                idx[2 * g] = hi;
                idx[2 * g + 1] = m1;
            }
            same = false;
        }
    }
    __device__ __forceinline__ void load(const uint32_t* tile, uint32_t (&w)[NW]) const {
        if constexpr (kPair64) {
            w[0] = tile[idx[0]];
            w[1] = __shfl_sync(0xffffffffu, w[0], idx[1]);
        } else {
#pragma unroll
            for (int j = 0; j < NW; ++j) w[j] = tile[idx[j]];
        }
    }
    __device__ __forceinline__ void load_ldg(const uint32_t* tile, uint32_t (&w)[NW]) const {
        if constexpr (kPair64) {
            w[0] = __ldg(tile + idx[0]);
            w[1] = __shfl_sync(0xffffffffu, w[0], idx[1]);
        } else {
#pragma unroll
            for (int j = 0; j < NW; ++j) w[j] = __ldg(tile + idx[j]);
        }
    }
    __device__ __forceinline__ void frag(const uint32_t (&w)[NW], uint32_t cw_mask, uint32_t (&a)[4]) const {
        constexpr PairRow p = pair_row(N);
        constexpr uint32_t m1 = pair_mask1_rot3(p);
        uint32_t st1, st3, st5, st7;
        if constexpr (kind == 1) {
            const uint32_t v = __funnelshift_r(w[0], w[1], sh[0]);
            st1 = (v >> (pair_step_end(N, 7) - pair_step_end(N, 1))) & cw_mask;
            st3 = (v >> (pair_step_end(N, 7) - pair_step_end(N, 3))) & cw_mask;
            st5 = (v >> (pair_step_end(N, 7) - pair_step_end(N, 5))) & cw_mask;
            st7 = v & cw_mask;
        } else {
            uint32_t v0, v1;
            if constexpr (kPair48) {
                v0 = __funnelshift_r(same ? w[0] : w[1], w[1], sh[0]);
                v1 = __funnelshift_r(w[0], w[1], sh[1]);
            } else if constexpr (kPair64) {
                v0 = __funnelshift_r(w[0], w[1], sh[0]);
                v1 = w[0];
            } else if constexpr (kPair3) {
                v0 = __funnelshift_r(w[0], w[1], sh[0]);
                v1 = __funnelshift_r(w[2], same ? w[1] : w[0], sh[1]);
            } else {
                v0 = __funnelshift_r(w[0], w[1], sh[0]);
                v1 = __funnelshift_r(w[2], w[3], sh[1]);
            }
            st1 = (v0 >> (pair_step_end(N, 3) - pair_step_end(N, 1))) & cw_mask;
            st3 = v0 & cw_mask;
            st5 = (v1 >> (pair_step_end(N, 7) - pair_step_end(N, 5))) & cw_mask;
            st7 = v1 & cw_mask;
        }
        a[0] = pair_bits_rot3(st1, p.mult, p.mask0, m1);
        a[1] = pair_bits_rot3(st5, p.mult, p.mask0, m1);
        a[2] = pair_bits_rot3(st3, p.mult, p.mask0, m1);
        a[3] = pair_bits_rot3(st7, p.mult, p.mask0, m1);
    }
};

// Runtime PAIR1 bit-window extractor covering all 21 even rates: KIND = 1 for n <= 42, KIND = 2 for n >= 44.
template<int KIND>
struct DynPairWin {
    static constexpr int NW = KIND == 1 ? 2 : 4;
    int idx[NW];
    int sh[KIND];
    uint32_t d[KIND == 1 ? 3 : 2];
    __device__ __forceinline__ DynPairWin(int lane, int n) {
        const int W = n >> 1;
        const int e0 = pair_step_end(n, 8 * lane - 1);
        const int e1 = pair_step_end(n, 1), e3 = pair_step_end(n, 3);
        const int e5 = pair_step_end(n, 5), e7 = pair_step_end(n, 7);
        if constexpr (KIND == 1) {
            const int e = e0 + e7;
            const int hi = (e - 1) >> 5;
            idx[0] = hi;
            idx[1] = hi == 0 ? W - 1 : hi - 1;
            sh[0] = ((hi + 1) << 5) - e;
            d[0] = (uint32_t) (e7 - e1);
            d[1] = (uint32_t) (e7 - e3);
            d[2] = (uint32_t) (e7 - e5);
        } else {
            const int ea = e0 + e3, eb = e0 + e7;
            const int hi0 = (ea - 1) >> 5, hi1 = (eb - 1) >> 5;
            idx[0] = hi0;
            idx[1] = hi0 == 0 ? W - 1 : hi0 - 1;
            idx[2] = hi1;
            idx[3] = hi1 == 0 ? W - 1 : hi1 - 1;
            sh[0] = ((hi0 + 1) << 5) - ea;
            sh[1] = ((hi1 + 1) << 5) - eb;
            d[0] = (uint32_t) (e3 - e1);
            d[1] = (uint32_t) (e7 - e5);
        }
    }
    __device__ __forceinline__ void load(const uint32_t* tile, uint32_t (&w)[NW]) const {
#pragma unroll
        for (int j = 0; j < NW; ++j) w[j] = tile[idx[j]];
    }
    __device__ __forceinline__ void load_ldg(const uint32_t* tile, uint32_t (&w)[NW]) const {
#pragma unroll
        for (int j = 0; j < NW; ++j) w[j] = __ldg(tile + idx[j]);
    }
    __device__ __forceinline__ void frag(const uint32_t (&w)[NW], uint32_t mult, uint32_t mask0, uint32_t mask1,
                                         uint32_t cw_mask, uint32_t (&a)[4]) const {
        if constexpr (KIND == 1) {
            const uint32_t v = __funnelshift_r(w[0], w[1], sh[0]);
            a[0] = pair_bits_rot3((v >> d[0]) & cw_mask, mult, mask0, mask1);
            a[1] = pair_bits_rot3((v >> d[2]) & cw_mask, mult, mask0, mask1);
            a[2] = pair_bits_rot3((v >> d[1]) & cw_mask, mult, mask0, mask1);
            a[3] = pair_bits_rot3(v & cw_mask, mult, mask0, mask1);
        } else {
            const uint32_t v0 = __funnelshift_r(w[0], w[1], sh[0]);
            const uint32_t v1 = __funnelshift_r(w[2], w[3], sh[1]);
            a[0] = pair_bits_rot3((v0 >> d[0]) & cw_mask, mult, mask0, mask1);
            a[1] = pair_bits_rot3((v1 >> d[1]) & cw_mask, mult, mask0, mask1);
            a[2] = pair_bits_rot3(v0 & cw_mask, mult, mask0, mask1);
            a[3] = pair_bits_rot3(v1 & cw_mask, mult, mask0, mask1);
        }
    }
};

// ---- Dense EXL3 (mul1 codebook) decode: runtime-k2 analogues of exl3_common.cuh's step_end / LaneWin and
// exl3_rows.cuh's tile_frag<K2, 0>. Bit-identical to the compile-time exl3 kernels. k2 is the half-bit-rate (dense
// EXL3 types 224+k2, k2 in {8,12}); a mul1 launch's DenseRowsArgs::n is rate_words = 8*k2.
__host__ __device__ constexpr int mul1_step_end(int k2, int t) {
    return k2 % 2 == 0 ? (t + 1) * (k2 / 2) : ((t + 1) / 2) * k2 + (t % 2 == 0 ? k2 / 2 : 0);
}
// The host-side kind of a rate (argument: k2, NOT rate_words): 1 (2 words), 2 (4 words) or 3 (6 words) per lane per
// tile. k2=8 -> kind 2, k2=12 -> kind 3.
__host__ __device__ constexpr int mul1_kind(int k2) {
    return mul1_step_end(k2, 7) - mul1_step_end(k2, 0) + 16 <= 32 ? 1
         : (mul1_step_end(k2, 3) - mul1_step_end(k2, 0) + 16 <= 32 &&
            mul1_step_end(k2, 7) - mul1_step_end(k2, 4) + 16 <= 32) ? 2
                                                                   : 3;
}

template<int KIND>
struct Mul1Win {
    static constexpr int NW = KIND == 1 ? 2 : KIND == 2 ? 4 : 6;   // words a lane reads per tile
    int idx[NW];
    int sh[2];
    int k2;
    __device__ __forceinline__ Mul1Win(int lane, int k2_) : k2(k2_) {
        const int W = 4 * k2_;
        const int e0 = mul1_step_end(k2, 8 * lane - 1);
#pragma unroll
        for (int g = 0; g < (KIND == 1 ? 1 : 2); ++g) {
            const int e = e0 + (KIND == 1 ? mul1_step_end(k2, 7) : mul1_step_end(k2, 4 * g + 3));
            const int hi = (e - 1) >> 5, m1 = hi == 0 ? W - 1 : hi - 1;
            sh[g] = ((hi + 1) << 5) - e;
            if constexpr (KIND == 3) {
                idx[3 * g] = hi;
                idx[3 * g + 1] = m1;
                idx[3 * g + 2] = m1 == 0 ? W - 1 : m1 - 1;
            } else {
                idx[2 * g] = hi;
                idx[2 * g + 1] = m1;
            }
        }
    }
    __device__ __forceinline__ void load(const uint32_t* tile, uint32_t (&w)[NW]) const {
#pragma unroll
        for (int j = 0; j < NW; ++j) w[j] = tile[idx[j]];
    }
    __device__ __forceinline__ void load_ldg(const uint32_t* tile, uint32_t (&w)[NW]) const {
#pragma unroll
        for (int j = 0; j < NW; ++j) w[j] = __ldg(tile + idx[j]);
    }
    static __device__ __forceinline__ uint32_t field16(uint32_t v, int o) {
        return __byte_perm(v >> (o & 7), 0u, (o >> 3) == 0 ? 0x4410 : (o >> 3) == 1 ? 0x4421 : 0x4432);
    }
    __device__ __forceinline__ void states(const uint32_t (&w)[NW], int k2, uint32_t (&st)[8]) const {
        if constexpr (KIND == 1) {
            const uint32_t v = __funnelshift_r(w[0], w[1], sh[0]);
#pragma unroll
            for (int i = 0; i < 8; ++i) st[i] = field16(v, mul1_step_end(k2, 7) - mul1_step_end(k2, i));
        } else if constexpr (KIND == 2) {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const uint32_t v = __funnelshift_r(w[2 * g], w[2 * g + 1], sh[g]);
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    st[4 * g + i] = field16(v, mul1_step_end(k2, 4 * g + 3) - mul1_step_end(k2, 4 * g + i));
            }
        } else {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const uint64_t x = ((uint64_t) w[3 * g + 1] << 32) | w[3 * g];
                const uint64_t v = (x >> sh[g]) | (((uint64_t) w[3 * g + 2] << 32) << (32 - sh[g]));
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    st[4 * g + i] = (uint32_t) (v >> (mul1_step_end(k2, 4 * g + 3) - mul1_step_end(k2, 4 * g + i))) &
                                    0xffffu;
            }
        }
    }
};

// One tile's A fragment from a mul1 window's words: mul1 codebook value -> fp16 pair, bit-identical to
// exl3_rows.cuh's tile_frag<K2, 0> (and exl3_codes.cuh's mul1()).
template<int KIND>
__device__ __forceinline__ void mul1_frag(const Mul1Win<KIND>& lw, const uint32_t (&w)[Mul1Win<KIND>::NW], int k2,
                                          uint32_t (&af)[4]) {
    uint32_t st[8], s[8];
    lw.states(w, k2, st);
#pragma unroll
    for (int j = 0; j < 8; ++j) s[j] = __dp4a(st[j] * 0x83DCD12Du, 0x01010101u, 0x6400u);
    const __half2 k_inv =
        __halves2half2(__ushort_as_half((unsigned short) 0x1eee), __ushort_as_half((unsigned short) 0x1eee));
    const __half2 k_bias =
        __halves2half2(__ushort_as_half((unsigned short) 0xc931), __ushort_as_half((unsigned short) 0xc931));
    constexpr int kStep[4] = {0, 4, 2, 6};
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t p = __byte_perm(s[kStep[r]], s[kStep[r] + 1], 0x5410);
        const __half2 h = __hfma2(*(const __half2*) &p, k_inv, k_bias);
        af[r] = *(const uint32_t*) &h;
    }
}

// Normalized 128-point Sylvester-Hadamard transform over a 128-thread block (matches exl3_common.cuh bit-for-bit).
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

// Position of input i (0..127) inside a 128-value block stored in mma B-fragment order per 16-input tile.
__device__ __forceinline__ int frag_pos(int i) {
    const int r = i & 15, t = (r & 7) >> 1, j = (r & 1) + ((r >> 3) << 1);
    return (i & ~15) + 4 * t + j;
}

// Power-of-two per-128-block scaling into single FP16 (11-bit mantissa; decode path), stored in coalesced tile-major
// layout hi[((m * (n/16) + kt) * T + t) * 16 + frag_pos16] and inv[(m * (n/128) + blk) * T + t] so every warp's
// 8-token LDG.E.64 reads 2 contiguous 128-byte cache lines instead of 8 scattered rows.
__device__ __forceinline__ void split128_hi(float v, float* smax, __half* hi, float* inv,
                                            int m, int t, int T, int n, int blk, unsigned tx) {
    const int warp = tx >> 5, lane = tx & 31;
    float mx = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) smax[warp] = mx;
    __syncthreads();
    const float amax = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
    const bool live = amax >= 0x1p-100f;
    const int ex = live ? (int) ((__float_as_uint(amax) >> 23) & 0xff) - 126 : 0;
    // Scale amax to <= 2^6 = 64 so a 128-element partial dot product with PAIR1 weights (|w| <= 4) is bounded by
    // 32768 < 65504 (overflow-proof for FP16-accumulate MMA) while retaining 20 binary orders of normal FP16 range.
    const float s = live ? __uint_as_float((uint32_t) (127 + 6 - ex) << 23) : 0.f;
    const size_t kt = (size_t) blk * 8u + (size_t) (tx >> 4);
    const size_t p = (((size_t) m * (size_t) (n >> 4) + kt) * (size_t) T + (size_t) t) * 16u +
                     (size_t) frag_pos((int) (tx & 15u));
    hi[p] = __float2half_rn(v * s);
    if (tx == 0) {
        inv[((size_t) m * (size_t) (n / kHad) + (size_t) blk) * (size_t) T + (size_t) t] =
            live ? __uint_as_float((uint32_t) (127 + ex - 6) << 23) : 0.f;
    }
}

// Power-of-two per-128-block scaling into single FP16 (11-bit mantissa; prompt path), stored in mma B-fragment order.
// Writes `inv` in coalesced K-block-major layout inv[(mat * nb + blk) * M + t] so every CTA's 128-token block reads
// 4 contiguous cache lines per K-block instead of 128 strided lines.
__device__ __forceinline__ void split128_hi_t(float v, float* smax, __half* hi, float* inv,
                                              int mat, int t, int M, int n, int blk, unsigned tx) {
    const int warp = tx >> 5, lane = tx & 31;
    float m = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) smax[warp] = m;
    __syncthreads();
    const float amax = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
    const bool live = amax >= 0x1p-100f;
    // Scale amax to <= 2^6 = 64 so a 128-element partial dot product with PAIR1 weights (|w| <= 4) is bounded by
    // 32768 < 65504 (overflow-proof for FP16-accumulate MMA) while retaining 20 binary orders of normal FP16 range.
    const int ex = live ? (int) ((__float_as_uint(amax) >> 23) & 0xff) - 126 : 0;
    const float s = live ? __uint_as_float((uint32_t) (127 + 6 - ex) << 23) : 0.f;
    const __half h = __float2half_rn(v * s);
    const size_t row = (size_t) mat * (size_t) M + (size_t) t;
    const size_t p = row * (size_t) n + (size_t) blk * kHad + frag_pos((int) tx);
    hi[p] = h;
    if (tx == 0) {
        const size_t nb = (size_t) (n / kHad);
        inv[((size_t) mat * nb + (size_t) blk) * (size_t) M + (size_t) t] =
            live ? __uint_as_float((uint32_t) (127 + ex - 6) << 23) : 0.f;
    }
}

__device__ __forceinline__ float load_act(const void* x, bool x_bf16, size_t idx) {
    if (x_bf16) return __bfloat162float(__ushort_as_bfloat16(static_cast<const uint16_t*>(x)[idx]));
    return static_cast<const float*>(x)[idx];
}

}  // namespace basalt::kernels::stq_detail
