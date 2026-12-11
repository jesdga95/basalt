// src/kernels/cuda/exl3_kernels.cu - see include/basalt/kernels/exl3_kernels.hpp.
//
// The trellis layout, the mul1 codebook and the tile order are ExLlamaV3's (exllamav3_ext/quant, commit
// bd1f519172406a9560bd5c90e61000691bb69a07; MIT, Copyright (c) 2025 Turboderp, see THIRD_PARTY_LICENSES).  The
// kernels are Basalt's own.
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>

namespace basalt::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e)); std::exit(1); }
}

constexpr int kHad = cpu::kExl3Had;

// The two fp16 weights of a PAIR1 codeword, low half first, scaled by 4096.0h (0x6c00) into normal fp16 range so
// HMMA never hits FP16 subnormal inputs (e == 0 happens on ~25% of halves before scaling).
// All 21 PAIR1 rates have rot in {3, 19}; pre-swapping mask1's 16-bit halves for rot == 19 collapses all rates to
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

__device__ __forceinline__ uint32_t pair_bits(uint32_t cw, uint32_t mult, uint32_t rot, uint32_t mask0, uint32_t mask1) {
    const uint32_t m1 = rot == 19 ? ((mask1 >> 16) | (mask1 << 16)) : mask1;
    return pair_bits_rot3(cw, mult, mask0, m1);
}

// PAIR1_ROWS, verbatim from Sushi's src/exl3/expert_exl3.zig (one row per even rate n = 24, 26, ..., 64).
struct PairRow {
    uint32_t mult, rot, mask0, mask1;
};
constexpr PairRow kPairRows[21] = {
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
__host__ __device__ constexpr PairRow pair_row(int n) { return kPairRows[(n - 24) / 2]; }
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
// same for every lane.  Eight states span 16 bits more than seven steps: one 32-bit window up to 2 bits per weight,
// two up to 5, two 64-bit windows above.
template<int K2, int N = 0>
__device__ __forceinline__ void states8(const uint32_t* __restrict__ tile, int lane, uint32_t (&st)[8]) {
    const int e0 = step_end_of<K2, N>(8 * lane - 1);   // the bit before step 8 lane
    constexpr int kEnd[8] = {step_end_of<K2, N>(0), step_end_of<K2, N>(1), step_end_of<K2, N>(2), step_end_of<K2, N>(3),
                             step_end_of<K2, N>(4), step_end_of<K2, N>(5), step_end_of<K2, N>(6), step_end_of<K2, N>(7)};
    if constexpr (N > 0) {
        // PAIR1 uses only the four odd steps 1, 3, 5, 7: one 32-bit window covers up to N = 40 (vs 34 for all 8).
        if constexpr (kEnd[7] - kEnd[1] + 16 <= 32) {
            const uint32_t v = window32<K2, N>(tile, e0 + kEnd[7]);
#pragma unroll
            for (int i = 1; i < 8; i += 2) st[i] = (v >> (kEnd[7] - kEnd[i])) & 0xffffu;
        } else {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const uint32_t v = window32<K2, N>(tile, e0 + kEnd[4 * g + 3]);
                st[4 * g + 1] = (v >> (kEnd[4 * g + 3] - kEnd[4 * g + 1])) & 0xffffu;
                st[4 * g + 3] = v & 0xffffu;
            }
        }
    } else if constexpr (kEnd[7] - kEnd[0] + 16 <= 32) {
        const uint32_t v = window32<K2, N>(tile, e0 + kEnd[7]);
#pragma unroll
        for (int i = 0; i < 8; ++i) st[i] = (v >> (kEnd[7] - kEnd[i])) & 0xffffu;
    } else if constexpr (kEnd[3] - kEnd[0] + 16 <= 32 && kEnd[7] - kEnd[4] + 16 <= 32) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint32_t v = window32<K2, N>(tile, e0 + kEnd[4 * g + 3]);
#pragma unroll
            for (int i = 0; i < 4; ++i) st[4 * g + i] = (v >> (kEnd[4 * g + 3] - kEnd[4 * g + i])) & 0xffffu;
        }
    } else {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint64_t v = window<K2, N>(tile, e0 + kEnd[4 * g + 3]);
#pragma unroll
            for (int i = 0; i < 4; ++i) st[4 * g + i] = (uint32_t) (v >> (kEnd[4 * g + 3] - kEnd[4 * g + i])) & 0xffffu;
        }
    }
}

// states8's reads, split in two so a tile's words can be loaded ahead of the arithmetic: the tile words that
// hold lane `lane`'s eight states, and the shifts that take them out (the same windows as states8).
template<int K2, int N = 0>
struct LaneWin {
    static constexpr int W = tile_words<K2, N>();
    static constexpr int first_step = N > 0 ? 1 : 0;
    static constexpr int kind = step_end_of<K2, N>(7) - step_end_of<K2, N>(first_step) + 16 <= 32 ? 1
                              : (step_end_of<K2, N>(3) - step_end_of<K2, N>(first_step) + 16 <= 32 &&
                                 step_end_of<K2, N>(7) - step_end_of<K2, N>(4 + first_step) + 16 <= 32) ? 2 : 3;
    static constexpr int NW = kind == 1 ? 2 : kind == 2 ? 4 : 6;   // words a lane reads per tile
    int idx[NW];
    int sh[2];
    __device__ __forceinline__ explicit LaneWin(int lane) {
        const int e0 = step_end_of<K2, N>(8 * lane - 1);
#pragma unroll
        for (int g = 0; g < (kind == 1 ? 1 : 2); ++g) {
            const int e = e0 + (kind == 1 ? step_end_of<K2, N>(7) : step_end_of<K2, N>(4 * g + 3));
            const int hi = (e - 1) >> 5, m1 = hi == 0 ? W - 1 : hi - 1;
            sh[g] = ((hi + 1) << 5) - e;
            if constexpr (kind == 3) {
                idx[3 * g] = hi;
                idx[3 * g + 1] = m1;
                idx[3 * g + 2] = m1 == 0 ? W - 1 : m1 - 1;
            } else {
                idx[2 * g] = hi;
                idx[2 * g + 1] = m1;
            }
        }
    }
    // the 16 bits at offset o of v, zero-extended: a byte permute after a shift by o % 8 (states that share the
    // residue share the shift)
    static __device__ __forceinline__ uint32_t field16(uint32_t v, int o) {
        return __byte_perm(v >> (o & 7), 0u, (o >> 3) == 0 ? 0x4410 : (o >> 3) == 1 ? 0x4421 : 0x4432);
    }
    __device__ __forceinline__ void states(const uint32_t (&w)[NW], uint32_t (&st)[8]) const {
        if constexpr (kind == 1) {
            const uint32_t v = __funnelshift_r(w[0], w[1], sh[0]);
            if constexpr (N > 0) {
#pragma unroll
                for (int i = 1; i < 8; i += 2) st[i] = field16(v, step_end_of<K2, N>(7) - step_end_of<K2, N>(i));
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) st[i] = field16(v, step_end_of<K2, N>(7) - step_end_of<K2, N>(i));
            }
        } else if constexpr (kind == 2) {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const uint32_t v = __funnelshift_r(w[2 * g], w[2 * g + 1], sh[g]);
                if constexpr (N > 0) {
                    st[4 * g + 1] = field16(v, step_end_of<K2, N>(4 * g + 3) - step_end_of<K2, N>(4 * g + 1));
                    st[4 * g + 3] = field16(v, 0);
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        st[4 * g + i] = field16(v, step_end_of<K2, N>(4 * g + 3) - step_end_of<K2, N>(4 * g + i));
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
                                    0xffffu;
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

__global__ void exl3_copy_kernel(const float* __restrict__ x, float* __restrict__ y, long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i];
}

__global__ void exl3_copy_f4_kernel(const float4* __restrict__ x, float4* __restrict__ y, long long n4) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) y[i] = x[i];
}

// The group whose entries [grp_start[g], grp_start[g + 1]) hold e, or -1.
__device__ __forceinline__ int group_of(const int32_t* __restrict__ grp_start, int ng, int e) {
    if (ng <= 0 || e < grp_start[0] || e >= grp_start[ng]) return -1;
    int lo = 0, hi = ng - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (grp_start[mid] <= e) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

// An activation as the tensor cores read it: per 128-value block a power-of-two scale s (the block's largest
// magnitude to [2^13, 2^14)), and v s = hi + lo as two fp16 values, so hi + lo carries about 22 bits of v.  Each
// 16-value tile is stored in mma B-fragment order: position 4 t + j holds input 2 t + {0, 1, 8, 9}[j].
struct ActRef {
    __half* hi;
    __half* lo;
    float* inv;   // 1 / s per block
};

__device__ __forceinline__ int frag_pos(int i) {   // the stored position of input i of a block
    const int r = i & 15, t = (r & 7) >> 1, j = (r & 1) + ((r >> 3) << 1);
    return (i & ~15) + 4 * t + j;
}

// Over a block of 128 threads: thread i's value v of block `blk` of row `row` (n values a row) into the split form.
__device__ __forceinline__ void split128(float v, float* smax, const ActRef& a, size_t row, int n, int blk, unsigned tx) {
    const int warp = tx >> 5, lane = tx & 31;
    float m = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) smax[warp] = m;
    __syncthreads();
    const float amax = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
    // amax = f 2^ex, f in [0.5, 1); the scales are powers of two built from the exponent bits.  A block below 2^-100
    // (zero, subnormal, or too small for 2^(14 - ex) to be finite) is stored as exact zeros.
    const bool live = amax >= 0x1p-100f;
    const int ex = live ? (int) ((__float_as_uint(amax) >> 23) & 0xff) - 126 : 0;
    const float s = live ? __uint_as_float((uint32_t) (127 + 14 - ex) << 23) : 0.f;
    const float x = v * s;
    const __half h = __float2half_rn(x);
    const size_t p = row * (size_t) n + (size_t) blk * kHad + frag_pos(tx);
    a.hi[p] = h;
    a.lo[p] = __float2half_rn(x - __half2float(h));
    if (tx == 0) a.inv[row * (size_t) (n / kHad) + blk] = live ? __uint_as_float((uint32_t) (127 + ex - 14) << 23) : 0.f;
}

// x[m][e] = H (suh_m * x[tok[e]]) for the gate (m = 0) and the up (m = 1) matrix of entry e's expert, split.
// Grid (2 n_embd / 128, cap), 128 threads.
__device__ __forceinline__ void exl3_in_stage(unsigned bx, unsigned by, unsigned tx, float* sm, float* smax,
                                              const unsigned long long* __restrict__ grp_ptr,
                                              const int32_t* __restrict__ grp_start,
                                              const int32_t* __restrict__ n_groups,
                                              const int32_t* __restrict__ ent_tok, const float* __restrict__ x, ActRef xa,
                                              size_t vec_off, const uint32_t* __restrict__ grp_vec_off, int n_embd,
                                              int n_ff, long long cap,
                                              const Exl3ExpertDesc* __restrict__ descs = nullptr,
                                              const int32_t* __restrict__ ent_expert_ids = nullptr,
                                              const int32_t* __restrict__ ent_dst = nullptr) {
    pdl_launch_dependents();
    const int e = by, g = group_of(grp_start, *n_groups, e);
    if (g < 0) return;
    const int nb = n_embd / kHad, m = bx / nb, b = bx % nb, i = b * kHad + tx;
    size_t vo = grp_vec_off ? (size_t) grp_vec_off[g] : vec_off;
    if (descs) {
        const int ex = ent_expert_ids[ent_dst[e]];
        if (ex < 0) return;
        vo = (size_t) descs[ex].vec_off;
    }
    const __half* suh = (const __half*) (grp_ptr[g] + vo) + (m ? n_embd + n_ff : 0);
    const float v = fwht128(x[(size_t) ent_tok[e] * n_embd + i] * __half2float(suh[i]), sm, tx);
    split128(v, smax, xa, (size_t) m * cap + e, n_embd, b, tx);
}

__global__ void __launch_bounds__(kHad) exl3_in_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                       const int32_t* __restrict__ grp_start,
                                                       const int32_t* __restrict__ n_groups,
                                                       const int32_t* __restrict__ ent_tok, const float* __restrict__ x,
                                                       ActRef xa, size_t vec_off,
                                                       const uint32_t* __restrict__ grp_vec_off, int n_embd, int n_ff,
                                                       long long cap) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    exl3_in_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, smax, grp_ptr, grp_start, n_groups, ent_tok, x, xa,
                  vec_off, grp_vec_off, n_embd, n_ff, cap);
}

__global__ void __launch_bounds__(kHad) exl3_in_v8_dev_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                              const int32_t* __restrict__ grp_start,
                                                              const int32_t* __restrict__ n_groups,
                                                              const int32_t* __restrict__ ent_tok,
                                                              const int32_t* __restrict__ ent_dst,
                                                              const int32_t* __restrict__ ent_expert_ids,
                                                              const Exl3ExpertDesc* __restrict__ descs,
                                                              const float* __restrict__ x, ActRef xa, int n_embd,
                                                              int n_ff, long long cap) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    exl3_in_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, smax, grp_ptr, grp_start, n_groups, ent_tok, x, xa,
                  0, nullptr, n_embd, n_ff, cap, descs, ent_expert_ids, ent_dst);
}

// h[e] = H (suh_d * act(g, u)), split,  g = H (gate inner) * svh_g,  u = H (up inner) * svh_u.
// Grid (n_ff / 128, cap).  When gate_softcap > 0: SiTU-GLU. Else when swiglu_limit > 0: clamped SwiGLU.
__device__ __forceinline__ void exl3_mid_stage(unsigned bx, unsigned by, unsigned tx, float* sm, float* smax,
                                               const unsigned long long* __restrict__ grp_ptr,
                                               const int32_t* __restrict__ grp_start,
                                               const int32_t* __restrict__ n_groups, const float* __restrict__ gu,
                                               ActRef ha, size_t vec_off, const uint32_t* __restrict__ grp_vec_off,
                                               int n_embd, int n_ff, long long cap, float swiglu_limit,
                                               float gate_softcap = 0.f, float up_softcap = 0.f,
                                               const Exl3ExpertDesc* __restrict__ descs = nullptr,
                                               const int32_t* __restrict__ ent_expert_ids = nullptr,
                                               const int32_t* __restrict__ ent_dst = nullptr) {
    pdl_launch_dependents();
    pdl_wait();
    const int e = by, g = group_of(grp_start, *n_groups, e);
    if (g < 0) return;
    const int i = bx * kHad + tx;
    size_t vo = grp_vec_off ? (size_t) grp_vec_off[g] : vec_off;
    if (descs) {
        const int ex = ent_expert_ids[ent_dst[e]];
        if (ex < 0) return;
        vo = (size_t) descs[ex].vec_off;
    }
    const __half* vec = (const __half*) (grp_ptr[g] + vo);
    float gv = fwht128(gu[(size_t) e * n_ff + i], sm, tx) * __half2float(vec[n_embd + i]);
    float uv = fwht128(gu[((size_t) cap + e) * n_ff + i], sm, tx) * __half2float(vec[2 * n_embd + n_ff + i]);
    float h;
    if (gate_softcap > 0.f) {
        const float sg = __fmul_rn(gate_softcap * tanhf(gv / gate_softcap), 1.f / (1.f + expf(-gv)));
        const float su = up_softcap > 0.f ? (up_softcap * tanhf(uv / up_softcap)) : uv;
        h = __fmul_rn(sg, su);
    } else {
        if (swiglu_limit > 0.f) {
            gv = fminf(gv, swiglu_limit);
            uv = fmaxf(fminf(uv, swiglu_limit), -swiglu_limit);
        }
        h = (gv / (1.f + expf(-gv))) * uv;
    }
    split128(fwht128(h * __half2float(vec[2 * (n_embd + n_ff) + i]), sm, tx), smax, ha, (size_t) e, n_ff, bx, tx);
}

__global__ void __launch_bounds__(kHad) exl3_mid_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                        const int32_t* __restrict__ grp_start,
                                                        const int32_t* __restrict__ n_groups, const float* __restrict__ gu,
                                                        ActRef ha, size_t vec_off,
                                                        const uint32_t* __restrict__ grp_vec_off, int n_embd, int n_ff,
                                                        long long cap, float swiglu_limit,
                                                        float gate_softcap, float up_softcap) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    exl3_mid_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, smax, grp_ptr, grp_start, n_groups, gu, ha,
                   vec_off, grp_vec_off, n_embd, n_ff, cap, swiglu_limit, gate_softcap, up_softcap);
}

__global__ void __launch_bounds__(kHad) exl3_mid_v8_dev_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                               const int32_t* __restrict__ grp_start,
                                                               const int32_t* __restrict__ n_groups,
                                                               const int32_t* __restrict__ ent_dst,
                                                               const int32_t* __restrict__ ent_expert_ids,
                                                               const Exl3ExpertDesc* __restrict__ descs,
                                                               const float* __restrict__ gu, ActRef ha, int n_embd,
                                                               int n_ff, long long cap, float swiglu_limit) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    exl3_mid_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, smax, grp_ptr, grp_start, n_groups, gu, ha,
                   0, nullptr, n_embd, n_ff, cap, swiglu_limit, 0.f, 0.f, descs, ent_expert_ids, ent_dst);
}

// out[dst[e]] = H (down inner) * svh_d.  Grid (n_embd / 128, cap).
__device__ __forceinline__ void exl3_out_stage(unsigned bx, unsigned by, unsigned tx, float* sm,
                                               const unsigned long long* __restrict__ grp_ptr,
                                               const int32_t* __restrict__ grp_start,
                                               const int32_t* __restrict__ n_groups,
                                               const int32_t* __restrict__ ent_dst, const float* __restrict__ dn,
                                               float* __restrict__ out, size_t vec_off,
                                               const uint32_t* __restrict__ grp_vec_off, int n_embd, int n_ff,
                                               const Exl3ExpertDesc* __restrict__ descs = nullptr,
                                               const int32_t* __restrict__ ent_expert_ids = nullptr) {
    pdl_wait();
    const int e = by, g = group_of(grp_start, *n_groups, e);
    if (g < 0) return;
    const int i = bx * kHad + tx;
    size_t vo = grp_vec_off ? (size_t) grp_vec_off[g] : vec_off;
    if (descs) {
        const int ex = ent_expert_ids[ent_dst[e]];
        if (ex < 0) return;
        vo = (size_t) descs[ex].vec_off;
    }
    const __half* svh = (const __half*) (grp_ptr[g] + vo) + 2 * (n_embd + n_ff) + n_ff;
    out[(size_t) ent_dst[e] * n_embd + i] = fwht128(dn[(size_t) e * n_embd + i], sm, tx) * __half2float(svh[i]);
}

__global__ void __launch_bounds__(kHad) exl3_out_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                        const int32_t* __restrict__ grp_start,
                                                        const int32_t* __restrict__ n_groups,
                                                        const int32_t* __restrict__ ent_dst, const float* __restrict__ dn,
                                                        float* __restrict__ out, size_t vec_off,
                                                        const uint32_t* __restrict__ grp_vec_off, int n_embd, int n_ff) {
    __shared__ float sm[kHad];
    exl3_out_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, grp_ptr, grp_start, n_groups, ent_dst, dn, out,
                   vec_off, grp_vec_off, n_embd, n_ff);
}

__global__ void __launch_bounds__(kHad) exl3_out_v8_dev_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                               const int32_t* __restrict__ grp_start,
                                                               const int32_t* __restrict__ n_groups,
                                                               const int32_t* __restrict__ ent_dst,
                                                               const int32_t* __restrict__ ent_expert_ids,
                                                               const Exl3ExpertDesc* __restrict__ descs,
                                                               const float* __restrict__ dn, float* __restrict__ out,
                                                               int n_embd, int n_ff) {
    __shared__ float sm[kHad];
    exl3_out_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, grp_ptr, grp_start, n_groups, ent_dst, dn, out,
                   0, nullptr, n_embd, n_ff, descs, ent_expert_ids);
}

struct RowsArgs {
    const unsigned long long* grp_ptr;
    const int32_t* grp_start;
    const int32_t* n_groups;
    ActRef x;            // [n_mat][cap][n_in] split: the entries' transformed inputs
    float* out;          // [n_mat][cap][n_out]: their inner products
    size_t mat_off;      // the first matrix in the blob
    size_t mat_stride;   // bytes from one matrix to the next
    long long cap;
    int n_mat, n_in, n_out;
    const int32_t* grp_idx = nullptr;      // null: groups 0..*n_groups-1; non-null: bucket indices
    const uint32_t* grp_mat_off = nullptr; // null: scalar mat_off; non-null: per-group byte offset
    int bucket_n = 0;                      // count of groups in grp_idx when grp_idx != nullptr
};

// d += A B on the tensor cores: A 16 x 16 fp16 (four registers of the A fragment), B 16 x 8 fp16, d 16 x 8 fp32.
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// One tile's A fragment from lane l's eight states.  mul1: lane l's eight steps are outputs l / 4 (steps 0..3) and
// l / 4 + 8 (steps 4..7) against inputs 2 (l % 4) + {0, 1, 8, 9}, the fragment's rows g, g + 8 and columns 2 t,
// 2 t + 1, 2 t + 8, 2 t + 9.  A weight is the mul1 codebook's fp16 value, two to an hfma2.  PAIR1: lane l's pairs
// 4 l .. 4 l + 3 are its odd steps 8 l + 1, + 3, + 5, + 7; pair 4 l + i decodes to inputs 2 (l % 4) + 8 (i % 2) and
// + 1 at output l / 4 + 8 (i / 2), so register r holds the pair's two weights at the same fragment slot.
template<int K2, int N = 0>
__device__ __forceinline__ void tile_frag(const uint32_t (&st)[8], uint32_t (&a)[4]) {
    if constexpr (N) {
        constexpr PairRow p = pair_row(N);
        constexpr uint32_t m1 = pair_mask1_rot3(p);
        constexpr int kPair[4] = {0, 2, 1, 3};   // the pair of A register r
#pragma unroll
        for (int r = 0; r < 4; ++r) a[r] = pair_bits_rot3(st[2 * kPair[r] + 1], p.mult, p.mask0, m1);
    } else {
        uint32_t s[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = __dp4a(st[j] * cpu::kExl3Mul1, 0x01010101u, 0x6400u);
        const __half2 k_inv = __halves2half2(__ushort_as_half((unsigned short) 0x1eee), __ushort_as_half((unsigned short) 0x1eee));
        const __half2 k_bias = __halves2half2(__ushort_as_half((unsigned short) 0xc931), __ushort_as_half((unsigned short) 0xc931));
        constexpr int kStep[4] = {0, 4, 2, 6};   // the first of the two steps in A register r
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint32_t p = __byte_perm(s[kStep[r]], s[kStep[r] + 1], 0x5410);
            const __half2 w = __hfma2(*(const __half2*) &p, k_inv, k_bias);
            a[r] = *(const uint32_t*) &w;
        }
    }
}

// One warp, blocks [b0, b1) of 128 inputs of one band of 16 outputs, entries row0 .. row0 + nc - 1 (nc <= 8) of
// one expert: a block's tile words and activations are loaded first, then the tensor cores sum its hi and lo parts,
// and each block's hi and lo sums are scaled into running sums, added at the end.  Up to four entries (NARROW) share
// one mma, columns 0..3 their hi parts and 4..7 their lo parts; five to eight take an mma for the hi parts and one
// for the lo parts, with the same sums in the same order, so an entry's result does not depend on the others.  A
// column past the entries reads the last entry's row and is never written.  The warp's sums go to
// part[entry][output].
template<int K2, int N, bool NARROW>
__device__ __forceinline__ void band_rows(const uint32_t* __restrict__ tiles, int b0, int b1, const ActRef& x,
                                          size_t row0, int nc, int n_in, float (*part)[16], int lane) {
    constexpr int W = tile_words<K2, N>();
    using LW = LaneWin<K2, N>;
    const LW lw(lane);
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad;
    // the entry of B column gid, and of C columns 2 tig, 2 tig + 1
    const int eb = NARROW ? (gid & 3) : gid, ec0 = NARROW ? (2 * tig) & 3 : 2 * tig, ec1 = ec0 + 1;
    const size_t xrow = (row0 + min(eb, nc - 1)) * (size_t) n_in;
    const uint2* __restrict__ xh = (const uint2*) ((NARROW && gid >= 4 ? x.lo : x.hi) + xrow) + tig;
    const uint2* __restrict__ xl = (const uint2*) (x.lo + xrow) + tig;
    const float* __restrict__ inv0 = x.inv + (row0 + min(ec0, nc - 1)) * (size_t) nb;
    const float* __restrict__ inv1 = x.inv + (row0 + min(ec1, nc - 1)) * (size_t) nb;
    float rh[4] = {0.f, 0.f, 0.f, 0.f}, rl[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int b = b0; b < b1; ++b) {
        const uint32_t* __restrict__ tb = tiles + (size_t) (8 * b) * tile_stride<K2, N>();
        const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
        float dh[4] = {0.f, 0.f, 0.f, 0.f}, dl[4] = {0.f, 0.f, 0.f, 0.f};
        if constexpr (N > 0) {
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const uint32_t* __restrict__ th = tb + (size_t) (4 * half) * tile_stride<K2, N>();
                uint32_t w[4][LW::NW];
                uint2 h[4], l[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w[i][j] = __ldg(th + i * tile_stride<K2, N>() + lw.idx[j]);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    h[i] = __ldg(xh + 32 * b + 16 * half + 4 * i);
                    if constexpr (!NARROW) l[i] = __ldg(xl + 32 * b + 16 * half + 4 * i);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t st[8], a[4];
                    lw.states(w[i], st);
                    tile_frag<K2, N>(st, a);
                    mma16816(dh, a, h[i].x, h[i].y);
                    if constexpr (!NARROW) mma16816(dl, a, l[i].x, l[i].y);
                }
            }
        } else {
            uint32_t w[8][LW::NW];
            uint2 h[8], l[8];
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < LW::NW; ++j) w[i][j] = __ldg(tb + i * tile_stride<K2, N>() + lw.idx[j]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                h[i] = __ldg(xh + 32 * b + 4 * i);
                if constexpr (!NARROW) l[i] = __ldg(xl + 32 * b + 4 * i);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t st[8], a[4];
                lw.states(w[i], st);
                tile_frag<K2, N>(st, a);
                mma16816(dh, a, h[i].x, h[i].y);
                if constexpr (!NARROW) mma16816(dl, a, l[i].x, l[i].y);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            rh[j] = fmaf(dh[j], j & 1 ? s1 : s0, rh[j]);
            if constexpr (!NARROW) rl[j] = fmaf(dl[j], j & 1 ? s1 : s0, rl[j]);
        }
    }
    float run[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)   // NARROW: columns 4..7 (lanes with tig 2, 3) are the lo parts of columns 0..3
        run[j] = rh[j] + (NARROW ? __shfl_xor_sync(0xffffffffu, rh[j], 2) : rl[j]);
    if (NARROW && tig >= 2) return;
    if (ec0 < nc) { part[ec0][gid] = run[0]; part[ec0][gid + 8] = run[2]; }
    if (ec1 < nc) { part[ec1][gid] = run[1]; part[ec1][gid + 8] = run[3]; }
}

// Up to 8 entries of one expert on one band: each of the block's NWARP warps takes a run of the band's 128-input
// blocks, and their sums are added in warp order.
template<int K2, int N, int NWARP>
__device__ __forceinline__ void band_entries(const uint32_t* __restrict__ tiles, const ActRef& x, size_t row0, int nc,
                                             int n_in, float* __restrict__ out, int n_out, int band,
                                             float (*part)[8][16]) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = n_in / kHad;
    if (nc <= 4) band_rows<K2, N, true>(tiles, warp * nb / NWARP, (warp + 1) * nb / NWARP, x, row0, nc, n_in, part[warp], lane);
    else band_rows<K2, N, false>(tiles, warp * nb / NWARP, (warp + 1) * nb / NWARP, x, row0, nc, n_in, part[warp], lane);
    __syncthreads();
    if (threadIdx.x < 16 * nc) {
        const int c = threadIdx.x >> 4, o = threadIdx.x & 15;
        float v = part[0][c][o];
#pragma unroll
        for (int w = 1; w < NWARP; ++w) v += part[w][c][o];
        out[(size_t) c * n_out + 16 * band + o] = v;
    }
    __syncthreads();
}

// The tile words of output band `band` of a matrix of kt_n input tiles: mul1 stores [OT][IT][tile]; PAIR1 stores
// [OT/2][IT][2][tile], so a band is half of an output tile pair.
template<int K2, int N>
__host__ __device__ constexpr size_t band_words(int band, int kt_n) {
    constexpr int W = tile_words<K2, N>();
    return N ? (size_t) ((band / 2) * kt_n * 2 * W + (band % 2) * W) : (size_t) band * kt_n * W;
}

// Grid (bands of every matrix, groups side by side), 32 NWARP threads: a block per band; a block row strides over
// the groups past the grid's.
template<int K2, int N, int NWARP>
__device__ __forceinline__ void exl3_rows_stage(const RowsArgs& a, unsigned bx, unsigned by,
                                                float (*part)[8][16]) {
    constexpr int W = tile_words<K2, N>();
    const int bands = a.n_out / 16, m = bx / bands, band = bx % bands, kt_n = a.n_in / 16;
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    float* om = a.out + (size_t) m * a.cap * a.n_out;
    const int ng = a.grp_idx ? a.bucket_n : *a.n_groups;
    pdl_launch_dependents();
    if ((int) by < ng && (N == 0 || (band & 1) == 0)) {   // PAIR1 pair-row (2*W) covers bands 2k and 2k+1 together
        const int g0 = a.grp_idx ? a.grp_idx[by] : (int) by;
        const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g0] : a.mat_off;
        const char* t0 = (const char*) (a.grp_ptr[g0] + moff + m * a.mat_stride) +
                         band_words<K2, N>(band, kt_n) * sizeof(uint32_t);
        for (int o = 128 * threadIdx.x; o < kt_n * tile_stride<K2, N>() * 4; o += 128 * blockDim.x)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(t0 + o));
    }
    pdl_wait();
    for (int bi = by; bi < ng; bi += gridDim.y) {
        const int g = a.grp_idx ? a.grp_idx[bi] : bi;
        const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g] : a.mat_off;
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff + m * a.mat_stride) +
                                band_words<K2, N>(band, kt_n);
        const int e1 = a.grp_start[g + 1];
        for (int e = a.grp_start[g]; e < e1; e += 8)
            band_entries<K2, N, NWARP>(tiles, xm, (size_t) e, min(8, e1 - e), a.n_in, om + (size_t) e * a.n_out, a.n_out,
                                       band, part);
    }
}

template<int K2, int N, int NWARP>
__global__ void __launch_bounds__(32 * NWARP) exl3_rows_kernel(RowsArgs a) {
    __shared__ float part[NWARP][8][16];
    exl3_rows_stage<K2, N, NWARP>(a, blockIdx.x, blockIdx.y, part);
}

// Single-dispatch multi-rate PAIR1 kernel for exl3_expert_grouped_v8: fuses all PAIR1 rate buckets of one
// matrix pass (GU or Down) into one grid (n_mat * bands, total_groups). Every block owns one expert `g`, so
// rate N and PairRow are block-uniform (0% warp divergence); N <= 42 (KIND=1, NW=2) and N >= 44 (KIND=2, NW=4)
// execute concurrently across different SMs.
constexpr int kMaxPairV8Buckets = 21;

struct PairV8Bucket {
    int32_t off;       // cumulative group start in [0 .. total_groups)
    int32_t end;       // cumulative group end in [0 .. total_groups)
    int32_t idx_off;   // start offset in grp_idx[] (= Exl3RateBucket::off)
    int32_t n;         // PAIR1 rate N in 24..64 (even)
    size_t up_off;     // gate->up byte stride (GU only; 0 for Down)
    uint32_t mult;     // pre-resolved PAIR1 multiplier
    uint32_t mask0;    // pre-resolved PAIR1 mask0
    uint32_t mask1;    // pre-resolved PAIR1 mask1 (half-swapped for rot == 19 -> always rot == 3)
};

struct PairV8Args {
    const unsigned long long* grp_ptr;
    const int32_t* grp_start;
    const int32_t* grp_idx;
    const uint32_t* grp_mat_off;   // nullptr for GU, grp_down_off for Down
    ActRef x;
    float* out;
    long long cap;
    int n_mat, n_in, n_out;
    int total_groups;
    int n_buckets;
    PairV8Bucket buckets[kMaxPairV8Buckets];
};

__device__ __forceinline__ uint32_t bfe16(uint32_t v, uint32_t pos) { return (v >> pos) & 0xffffu; }

template<int KIND>
struct PairLaneWin {
    static constexpr int NW = KIND == 1 ? 2 : 4;
    int idx[NW];
    int sh[KIND];
    uint32_t d[KIND == 1 ? 3 : 2];
    __device__ __forceinline__ PairLaneWin(int lane, int n) {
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
    __device__ __forceinline__ void frag(const uint32_t (&w)[NW], uint32_t mult, uint32_t mask0, uint32_t mask1,
                                         uint32_t (&a)[4]) const {
        if constexpr (KIND == 1) {
            const uint32_t v = __funnelshift_r(w[0], w[1], sh[0]);
            a[0] = pair_bits_rot3(bfe16(v, d[0]), mult, mask0, mask1);
            a[1] = pair_bits_rot3(bfe16(v, d[2]), mult, mask0, mask1);
            a[2] = pair_bits_rot3(bfe16(v, d[1]), mult, mask0, mask1);
            a[3] = pair_bits_rot3(v & 0xffffu, mult, mask0, mask1);
        } else {
            const uint32_t v0 = __funnelshift_r(w[0], w[1], sh[0]);
            const uint32_t v1 = __funnelshift_r(w[2], w[3], sh[1]);
            a[0] = pair_bits_rot3(bfe16(v0, d[0]), mult, mask0, mask1);
            a[1] = pair_bits_rot3(bfe16(v1, d[1]), mult, mask0, mask1);
            a[2] = pair_bits_rot3(v0 & 0xffffu, mult, mask0, mask1);
            a[3] = pair_bits_rot3(v1 & 0xffffu, mult, mask0, mask1);
        }
    }
};

template<int KIND, bool NARROW>
__device__ __forceinline__ void band_rows_pair_dyn(const uint32_t* __restrict__ tiles, int n, uint32_t mult,
                                                   uint32_t mask0, uint32_t mask1, int b0, int b1, const ActRef& x,
                                                   size_t row0, int nc, int n_in, float (*part)[16], int lane) {
    using LW = PairLaneWin<KIND>;
    const LW lw(lane, n);
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad;
    const int eb = NARROW ? (gid & 3) : gid, ec0 = NARROW ? (2 * tig) & 3 : 2 * tig, ec1 = ec0 + 1;
    const size_t xrow = (row0 + min(eb, nc - 1)) * (size_t) n_in;
    const uint2* __restrict__ xh = (const uint2*) ((NARROW && gid >= 4 ? x.lo : x.hi) + xrow) + tig;
    const uint2* __restrict__ xl = (const uint2*) (x.lo + xrow) + tig;
    const float* __restrict__ inv0 = x.inv + (row0 + min(ec0, nc - 1)) * (size_t) nb;
    const float* __restrict__ inv1 = x.inv + (row0 + min(ec1, nc - 1)) * (size_t) nb;
    float rh[4] = {0.f, 0.f, 0.f, 0.f}, rl[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int b = b0; b < b1; ++b) {
        const uint32_t* __restrict__ tb = tiles + (size_t) (8 * b) * (size_t) n;
        float dh[4] = {0.f, 0.f, 0.f, 0.f}, dl[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            const uint32_t* __restrict__ th = tb + (size_t) (4 * half) * (size_t) n;
            uint32_t w[4][LW::NW];
            uint2 h[4], l[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < LW::NW; ++j) w[i][j] = __ldg(th + (size_t) i * (size_t) n + lw.idx[j]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                h[i] = __ldg(xh + 32 * b + 16 * half + 4 * i);
                if constexpr (!NARROW) l[i] = __ldg(xl + 32 * b + 16 * half + 4 * i);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t a[4];
                lw.frag(w[i], mult, mask0, mask1, a);
                mma16816(dh, a, h[i].x, h[i].y);
                if constexpr (!NARROW) mma16816(dl, a, l[i].x, l[i].y);
            }
        }
        const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            rh[j] = fmaf(dh[j], j & 1 ? s1 : s0, rh[j]);
            if constexpr (!NARROW) rl[j] = fmaf(dl[j], j & 1 ? s1 : s0, rl[j]);
        }
    }
    float run[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        run[j] = rh[j] + (NARROW ? __shfl_xor_sync(0xffffffffu, rh[j], 2) : rl[j]);
    if (NARROW && tig >= 2) return;
    if (ec0 < nc) { part[ec0][gid] = run[0]; part[ec0][gid + 8] = run[2]; }
    if (ec1 < nc) { part[ec1][gid] = run[1]; part[ec1][gid + 8] = run[3]; }
}

template<int KIND, int NWARP>
__device__ __forceinline__ void band_entries_pair_dyn(const uint32_t* __restrict__ tiles, int n, uint32_t mult,
                                                      uint32_t mask0, uint32_t mask1, const ActRef& x, size_t row0,
                                                      int nc, int n_in, float* __restrict__ out, int n_out, int band,
                                                      float (*part)[8][16], bool more) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = n_in / kHad;
    if (nc <= 4)
        band_rows_pair_dyn<KIND, true>(tiles, n, mult, mask0, mask1, warp * nb / NWARP, (warp + 1) * nb / NWARP, x,
                                       row0, nc, n_in, part[warp], lane);
    else
        band_rows_pair_dyn<KIND, false>(tiles, n, mult, mask0, mask1, warp * nb / NWARP, (warp + 1) * nb / NWARP, x,
                                        row0, nc, n_in, part[warp], lane);
    __syncthreads();
    if (threadIdx.x < 16 * nc) {
        const int c = threadIdx.x >> 4, o = threadIdx.x & 15;
        float v = part[0][c][o];
#pragma unroll
        for (int w = 1; w < NWARP; ++w) v += part[w][c][o];
        out[(size_t) c * n_out + 16 * band + o] = v;
    }
    if (more) __syncthreads();
}

template<int NWARP>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 4 ? 8 : (NWARP == 5 ? 6 : 4)) exl3_pair_rows_v8_kernel(PairV8Args a) {
    __shared__ float part[NWARP][8][16];
    const int bands = a.n_out / 16, m = (int) blockIdx.x / bands, band = (int) blockIdx.x % bands, kt_n = a.n_in / 16;
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    float* om = a.out + (size_t) m * a.cap * a.n_out;
    pdl_launch_dependents();
    if ((int) blockIdx.y < a.total_groups && (band & 1) == 0) {
        int b0 = 0;
        while (b0 + 1 < a.n_buckets && (int) blockIdx.y >= a.buckets[b0].end) ++b0;
        const PairV8Bucket& bk0 = a.buckets[b0];
        const int g0 = a.grp_idx[bk0.idx_off + ((int) blockIdx.y - bk0.off)];
        const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g0] : (size_t) 0;
        const char* t0 = (const char*) (a.grp_ptr[g0] + moff + (size_t) m * bk0.up_off) +
                         ((size_t) (band >> 1) * (size_t) kt_n * (size_t) bk0.n) * sizeof(uint32_t);
        for (int o = 128 * threadIdx.x; o < kt_n * bk0.n * 4; o += 128 * blockDim.x)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(t0 + o));
    }
    pdl_wait();
    for (int gi = (int) blockIdx.y; gi < a.total_groups; gi += (int) gridDim.y) {
        int bi = 0;
        while (bi + 1 < a.n_buckets && gi >= a.buckets[bi].end) ++bi;
        const PairV8Bucket& bk = a.buckets[bi];
        const int g = a.grp_idx[bk.idx_off + (gi - bk.off)];
        const int n = bk.n;
        const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g] : (size_t) 0;
        const size_t bwords = (size_t) (band >> 1) * (size_t) kt_n * (size_t) n + (size_t) (band & 1) * (size_t) (n >> 1);
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff + (size_t) m * bk.up_off) + bwords;
        const int e1 = a.grp_start[g + 1];
        const bool more_groups = gi + (int) gridDim.y < a.total_groups;
        if (n <= 42) {
            for (int e = a.grp_start[g]; e < e1; e += 8)
                band_entries_pair_dyn<1, NWARP>(tiles, n, bk.mult, bk.mask0, bk.mask1, xm, (size_t) e, min(8, e1 - e),
                                                a.n_in, om + (size_t) e * a.n_out, a.n_out, band, part,
                                                e + 8 < e1 || more_groups);
        } else {
            for (int e = a.grp_start[g]; e < e1; e += 8)
                band_entries_pair_dyn<2, NWARP>(tiles, n, bk.mult, bk.mask0, bk.mask1, xm, (size_t) e, min(8, e1 - e),
                                                a.n_in, om + (size_t) e * a.n_out, a.n_out, band, part,
                                                e + 8 < e1 || more_groups);
        }
    }
}

struct PairV8DevArgs {
    const unsigned long long* grp_ptr;
    const int32_t* grp_start;
    const int32_t* n_groups;
    const int32_t* ent_dst;
    const int32_t* ent_expert_ids;
    const Exl3ExpertDesc* descs;
    ActRef x;
    float* out;
    long long cap;
    int n_mat, n_in, n_out;
    int is_down;
};

template<int NWARP>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 4 ? 8 : (NWARP == 5 ? 6 : 4)) exl3_pair_rows_v8_dev_kernel(
    PairV8DevArgs a) {
    __shared__ float part[NWARP][8][16];
    const int bands = a.n_out / 16, m = (int) blockIdx.x / bands, band = (int) blockIdx.x % bands, kt_n = a.n_in / 16;
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    float* om = a.out + (size_t) m * a.cap * a.n_out;
    pdl_launch_dependents();
    // Prefetch the first active group's band weights into L2 while waiting for exl3_in / exl3_mid to finish; the plan
    // arrays (n_groups, grp_start, ent_dst, ent_expert_ids, grp_ptr) and descriptors are immutable during the chain.
    if ((band & 1) == 0) {
        const int ng0 = *a.n_groups;
        if ((int) blockIdx.y < ng0) {
            const int e0 = a.grp_start[blockIdx.y];
            if (e0 < a.grp_start[blockIdx.y + 1]) {
                const int ex0 = a.ent_expert_ids[a.ent_dst[e0]];
                if (ex0 >= 0) {
                    const Exl3ExpertDesc& d0 = a.descs[ex0];
                    const int n0 = a.is_down ? (int) d0.d_n : (int) d0.gu_n;
                    const size_t moff0 = a.is_down ? (size_t) d0.down_off : (size_t) m * (size_t) d0.up_off;
                    const char* t0 = (const char*) (a.grp_ptr[blockIdx.y] + moff0) +
                                     ((size_t) (band >> 1) * (size_t) kt_n * (size_t) n0) * sizeof(uint32_t);
                    for (int o = 128 * threadIdx.x; o < kt_n * n0 * 4; o += 128 * blockDim.x)
                        asm volatile("prefetch.global.L2 [%0];" :: "l"(t0 + o));
                }
            }
        }
    }
    pdl_wait();
    const int ng = *a.n_groups;
    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        if (e0 >= e1) continue;
        const int ex = a.ent_expert_ids[a.ent_dst[e0]];
        if (ex < 0) continue;
        const Exl3ExpertDesc& d = a.descs[ex];
        const int n = a.is_down ? (int) d.d_n : (int) d.gu_n;
        const uint32_t mult = a.is_down ? d.d_mult : d.gu_mult;
        const uint32_t mask0 = a.is_down ? d.d_mask0 : d.gu_mask0;
        const uint32_t mask1 = a.is_down ? d.d_mask1 : d.gu_mask1;
        const size_t moff = a.is_down ? (size_t) d.down_off : (size_t) m * (size_t) d.up_off;
        const size_t bwords = (size_t) (band >> 1) * (size_t) kt_n * (size_t) n + (size_t) (band & 1) * (size_t) (n >> 1);
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff) + bwords;
        const bool more_groups = g + (int) gridDim.y < ng;
        if (n <= 42) {
            for (int e = e0; e < e1; e += 8)
                band_entries_pair_dyn<1, NWARP>(tiles, n, mult, mask0, mask1, xm, (size_t) e, min(8, e1 - e),
                                                a.n_in, om + (size_t) e * a.n_out, a.n_out, band, part,
                                                e + 8 < e1 || more_groups);
        } else {
            for (int e = e0; e < e1; e += 8)
                band_entries_pair_dyn<2, NWARP>(tiles, n, mult, mask0, mask1, xm, (size_t) e, min(8, e1 - e),
                                                a.n_in, om + (size_t) e * a.n_out, a.n_out, band, part,
                                                e + 8 < e1 || more_groups);
        }
    }
}

// One 128 x 128 block (input block kb, output block nb) of matrix M in the original basis: all the tile's 128 rows in
// shared memory at once, a row's 129 floats apart so a warp's lanes, which take neighbouring rows, fall in different
// banks.  Four passes, each with every thread busy: the 64 trellis tiles decoded with the inputs' stage of 1; the
// inputs' stages 2 to 16; the inputs' stages 32 and 64 with the outputs' stages 1 to 4; the outputs' stages 8 to 32
// with 64, whose pairing of rows r and r + 64, the scales and fp16(suh * svh * value / 128) finish in registers.
constexpr int kDqRow = kHad + 1;
constexpr int kDqHalf = kHad / 2;   // outputs a half
constexpr int kDqT = 512;           // threads a block
constexpr size_t kDqSmem = (size_t) kHad * kDqRow * sizeof(float);   // the tile's rows

constexpr int kDqBatch = 4;   // experts one dequantizer launch covers

// One matrix of one expert: its trellis, its two scale vectors and where its rows go.  A launch covers the gate and up
// matrices of up to kDqBatch experts, or their downs, so one launch has enough tiles to fill the SMs (a single
// expert's gate and up are 200 tiles, about one per SM).
struct DqMat {
    const uint32_t* w;
    const __half* suh;
    const __half* svh;
    uint16_t* dst;
    int n_in, n_out, row_mul, row_add;
    int nkb, blocks, base;   // input blocks, tiles, and this matrix's first tile in the launch
};

struct DqArgs {
    DqMat m[2 * kDqBatch];
    int nm;
};

// the butterflies of stages 1 .. n / 2 over v[0], v[step], .. (n values)
template<int N>
__device__ __forceinline__ void dq_bfly(float* v, int step = 1) {
#pragma unroll
    for (int h = 1; h < N; h <<= 1)
#pragma unroll
        for (int m = 0; m < N; ++m)
            if (!(m & h)) {
                const float a = v[m * step], c = v[(m + h) * step];
                v[m * step] = a + c;
                v[(m + h) * step] = a - c;
            }
}

template<int K2, int N>
__device__ void exl3_dequant_stage(const DqMat& M, int kb, int nb) {
    const uint32_t* __restrict__ w = M.w;
    const __half* __restrict__ suh = M.suh;
    const __half* __restrict__ svh = M.svh;
    uint16_t* __restrict__ dst = M.dst;
    const int n_in = M.n_in, row_mul = M.row_mul, row_add = M.row_add;
    extern __shared__ float sm[];   // [output of the tile][input], rows kDqRow apart
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int kt_n = n_in / 16;
    {   // the tile's 64 tiles over the warps; a lane's inputs r0, r0 + 1 and r0 + 8, r0 + 9 are stage 1's pairs
        const int r0 = (lane & 3) * 2;
#pragma unroll 1
        for (int j = warp; j < 64; j += kDqT / 32) {
            const int kt = j & 7, n8 = j >> 3;
            const uint32_t* tp = w + band_words<K2, N>(8 * nb + n8, kt_n) + (size_t) (8 * kb + kt) * tile_stride<K2, N>();
            uint32_t st[8];
            states8<K2, N>(tp, lane, st);
            float* o = sm + (16 * n8 + (lane >> 2)) * kDqRow + 16 * kt + r0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float a, c;
                if constexpr (N) {
                    constexpr PairRow p = pair_row(N);
                    const uint32_t bits = pair_bits(st[2 * i + 1], p.mult, p.rot, p.mask0, p.mask1);
                    a = __half2float(__ushort_as_half((unsigned short) (bits & 0xffffu)));
                    c = __half2float(__ushort_as_half((unsigned short) (bits >> 16)));
                } else {
                    a = mul1(st[2 * i]);
                    c = mul1(st[2 * i + 1]);
                }
                float* e = o + (i >> 1) * 8 * kDqRow + (i & 1) * 8;
                e[0] = a + c;
                e[1] = a - c;
            }
        }
    }
    __syncthreads();
    {   // the inputs' stages 2 to 16: a row's 8 groups of 16 values 2 apart, the tile's 1024 groups two a thread
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = t + kDqT * u;
            const int g = idx >> 7;
            float* e = sm + (idx & 127) * kDqRow + (g & 1) + ((g >> 1) << 5);
            float v[16];
#pragma unroll
            for (int m = 0; m < 16; ++m) v[m] = e[2 * m];
            dq_bfly<16>(v);
#pragma unroll
            for (int m = 0; m < 16; ++m) e[2 * m] = v[m];
        }
    }
    __syncthreads();
    {   // 8 outputs x 4 inputs 32 apart: the inputs' stages 32 and 64, then the outputs' stages 1 to 4
        float* e = sm + (t >> 5) * 8 * kDqRow + (t & 31);
        float v[32];   // [input][output]
#pragma unroll
        for (int m = 0; m < 32; ++m) v[m] = e[(m & 7) * kDqRow + (m >> 3) * 32];
#pragma unroll
        for (int r = 0; r < 8; ++r) dq_bfly<4>(v + r, 8);
#pragma unroll
        for (int c = 0; c < 4; ++c) dq_bfly<8>(v + 8 * c);
#pragma unroll
        for (int m = 0; m < 32; ++m) e[(m & 7) * kDqRow + (m >> 3) * 32] = v[m];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i) {   // an input's 16 outputs 8 apart: stages 8 to 32, then 64, the scales, the rounding
        const int idx = t + kDqT * i;
        const int k = idx & 127, j = idx >> 7;
        float v[16];
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            v[m] = sm[(8 * m + j) * kDqRow + k];
            v[8 + m] = sm[(kDqHalf + 8 * m + j) * kDqRow + k];
        }
        dq_bfly<8>(v);
        dq_bfly<8>(v + 8);
        const int c = kb * kHad + k;
        const float sc = __half2float(suh[c]);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int r = nb * kHad + 8 * m + j;
            const float a = v[m], b = v[8 + m];
            const float v0 = (a + b) * 0.0078125f * sc * __half2float(svh[r]);
            const float v1 = (a - b) * 0.0078125f * sc * __half2float(svh[r + kDqHalf]);
            dst[(size_t) (r * row_mul + row_add) * n_in + c] = __half_as_ushort(__float2half(v0));
            dst[(size_t) ((r + kDqHalf) * row_mul + row_add) * n_in + c] = __half_as_ushort(__float2half(v1));
        }
    }
}

template<int K2, int N>
__global__ void __launch_bounds__(kDqT) exl3_dequant_kernel(DqArgs a) {
    int i = 0;   // the matrix this tile belongs to (the launch's tiles are one flat list)
    while (i + 1 < a.nm && blockIdx.x >= a.m[i].base + a.m[i].blocks) ++i;
    const DqMat& M = a.m[i];
    const int idx = (int) blockIdx.x - M.base;
    exl3_dequant_stage<K2, N>(M, idx % M.nkb, idx / M.nkb);
}

// the tile's rows are more than the 48 KiB a block may take statically: ask for them as dynamic shared memory (per device)
template<int K2, int N>
void set_smem() {
    int dev = 0;
    (void) cudaGetDevice(&dev);
    static std::atomic<uint64_t> done_mask{0};
    if (dev >= 0 && dev < 64 && (done_mask.load(std::memory_order_acquire) & (1ull << dev))) return;
    (void) cudaFuncSetAttribute((const void*) exl3_dequant_kernel<K2, N>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                (int) kDqSmem);
    check("exl3 dequantizer shared memory");
    if (dev >= 0 && dev < 64) done_mask.fetch_or(1ull << dev, std::memory_order_release);
}

#define EXL3_RATES(X) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(10) X(12) X(14) X(16)
#define STQ_PAIR_RATES(X) X(24) X(26) X(28) X(30) X(32) X(34) X(36) X(38) X(40) X(42) \
                          X(44) X(46) X(48) X(50) X(52) X(54) X(56) X(58) X(60) X(62) X(64)

// a band's warps: five where the input's 128-value blocks split evenly over them, else eight
template<int NWARP>
void launch_rows_w(int k2, dim3 grid, cudaStream_t s, const RowsArgs& a) {
    switch (k2) {
#define X(K2) case K2: launch_pdl(exl3_rows_kernel<K2, 0, NWARP>, grid, dim3(32 * NWARP), 0, s, a); break;
        EXL3_RATES(X)
#undef X
        default: basalt::log::error("basalt", "exl3_expert_grouped: bitrate %d/2", k2); std::exit(1);
    }
}

template<int NWARP>
void launch_pair_rows_w(int n, dim3 grid, cudaStream_t s, const RowsArgs& a) {
    switch (n) {
#define X(N) case N: launch_pdl(exl3_rows_kernel<0, N, NWARP>, grid, dim3(32 * NWARP), 0, s, a); break;
        STQ_PAIR_RATES(X)
#undef X
        default: basalt::log::error("basalt", "exl3_expert_grouped: PAIR1 rate %d", n); std::exit(1);
    }
}

void launch_rows(int k2, dim3 grid, cudaStream_t s, const RowsArgs& a) {
    const int nb = a.n_in / kHad;
    if (nb % 5 == 0) launch_rows_w<5>(k2, grid, s, a);
    else launch_rows_w<8>(k2, grid, s, a);
}

void launch_pair_rows(int n, dim3 grid, cudaStream_t s, const RowsArgs& a) {
    const int nb = a.n_in / kHad;
    if (nb % 4 == 0) launch_pair_rows_w<4>(n, grid, s, a);
    else if (nb % 5 == 0) launch_pair_rows_w<5>(n, grid, s, a);
    else launch_pair_rows_w<8>(n, grid, s, a);
}

bool try_launch_pair_v8(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* grp_idx,
                        const uint32_t* grp_mat_off, const Exl3RateBucket* buckets, int n_buckets, const ActRef& x,
                        float* out, long long cap, int n_mat, int n_in, int n_out, cudaStream_t s) {
    int n_active = 0, total = 0;
    for (int bi = 0; bi < n_buckets; ++bi) {
        if (buckets[bi].count <= 0) continue;
        if (!cpu::stq_pair_supported(buckets[bi].type)) return false;
        ++n_active;
        total += buckets[bi].count;
    }
    if (n_active < 1 || n_active > kMaxPairV8Buckets || total <= 0) return false;
    PairV8Args a{};
    a.grp_ptr = grp_ptr;
    a.grp_start = grp_start;
    a.grp_idx = grp_idx;
    a.grp_mat_off = grp_mat_off;
    a.x = x;
    a.out = out;
    a.cap = cap;
    a.n_mat = n_mat;
    a.n_in = n_in;
    a.n_out = n_out;
    a.total_groups = total;
    int pos = 0, out_bi = 0;
    for (int bi = 0; bi < n_buckets; ++bi) {
        const Exl3RateBucket& b = buckets[bi];
        if (b.count <= 0) continue;
        const int n = cpu::stq_pair_n(b.type);
        const PairRow pr = kPairRows[(n - 24) / 2];
        a.buckets[out_bi++] = {pos, pos + b.count, b.off, n, b.up_off, pr.mult, pr.mask0, pair_mask1_rot3(pr)};
        pos += b.count;
    }
    a.n_buckets = out_bi;
    const dim3 grid((unsigned) (n_mat * (n_out / 16)), (unsigned) (total > 65535 ? 65535 : total));
    const int nb = n_in / kHad;
    if (nb % 4 == 0) launch_pdl(exl3_pair_rows_v8_kernel<4>, grid, dim3(32 * 4), 0, s, a);
    else if (nb % 5 == 0) launch_pdl(exl3_pair_rows_v8_kernel<5>, grid, dim3(32 * 5), 0, s, a);
    else launch_pdl(exl3_pair_rows_v8_kernel<8>, grid, dim3(32 * 8), 0, s, a);
    return true;
}

size_t al256(size_t n) { return (n + 255) & ~(size_t) 255; }

// Matrices of one type in the original basis: matrix m's row r is dst row (r * row_mul + row_add), n_in values, laid
// out as one flat list of (input block, output block) tiles.
void dequant_matrices(int type, DqArgs& a, int nm, cudaStream_t s) {
    int base = 0;
    for (int i = 0; i < nm; ++i) {
        DqMat& M = a.m[i];
        M.nkb = M.n_in / kHad;
        M.blocks = M.nkb * (M.n_out / kHad);
        M.base = base;
        base += M.blocks;
    }
    a.nm = nm;
    if (base <= 0) return;
    if (cpu::stq_pair_supported(type)) {   // PAIR1: the same launch, the pair codebook and the pair-major tile order
        switch (cpu::stq_pair_n(type)) {
#define X(N)                                                                                        \
    case N:                                                                                         \
        set_smem<0, N>();                                                                           \
        exl3_dequant_kernel<0, N><<<(unsigned) base, kDqT, kDqSmem, s>>>(a);                        \
        break;
            STQ_PAIR_RATES(X)
#undef X
            default: basalt::log::error("basalt", "exl3 dequantizer: PAIR1 type %d", type); std::exit(1);
        }
        check("exl3 dequantizer");
        return;
    }
    switch (cpu::exl3_k2(type)) {
#define X(K2)                                                                                 \
    case K2:                                                                                  \
        set_smem<K2, 0>();                                                                    \
        exl3_dequant_kernel<K2, 0><<<(unsigned) base, kDqT, kDqSmem, s>>>(a);                 \
        break;
        EXL3_RATES(X)
#undef X
        default: basalt::log::error("basalt", "exl3 dequantizer: type %d", type); std::exit(1);
    }
    check("exl3 dequantizer");
}

}  // namespace

bool exl3_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept {
    // the dequantizer's grid y is n_out / 128
    const bool pair = cpu::stq_pair_supported(gu_type) && cpu::stq_pair_supported(d_type);
    return (pair || (cpu::exl3_supported(gu_type) && cpu::exl3_supported(d_type))) && n_embd > 0 && n_ff > 0 &&
           n_embd % kHad == 0 && n_ff % kHad == 0 && n_embd / kHad <= 65535 && n_ff / kHad <= 65535;
}

NativeExpertLayout exl3_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
    NativeExpertLayout L;
    L.gu_type = gu_type;
    L.up_type = gu_type;
    L.d_type = d_type;
    L.n_embd = n_embd;
    L.n_ff = n_ff;
    const bool pair = cpu::stq_pair_supported(gu_type);
    L.gu_row = pair ? cpu::stq_pair_matrix_bytes(gu_type, n_embd, 1) : cpu::exl3_matrix_bytes(gu_type, n_embd, 1);
    L.up_row = L.gu_row;
    L.d_row = pair ? cpu::stq_pair_matrix_bytes(d_type, n_ff, 1) : cpu::exl3_matrix_bytes(d_type, n_ff, 1);
    L.up_off = (size_t) n_ff * L.gu_row;
    L.down_off = 2 * L.up_off;
    L.bytes = L.down_off + (size_t) n_embd * L.d_row + cpu::exl3_vec_bytes(n_embd, n_ff);
    return L;
}

// [2 cap][n_embd] of split gate and up inputs, [2 cap][n_ff] of their inner products, [cap][n_ff] of split down
// inputs, [cap][n_embd] of its inner products
size_t exl3_expert_scratch_bytes(int64_t cap, int64_t n_embd, int64_t n_ff) {
    const size_t c = (size_t) cap, f = sizeof(float), h = sizeof(__half);
    auto split = [&](size_t rows, int64_t n) { return 2 * al256(rows * (size_t) n * h) + al256(rows * (size_t) (n / kHad) * f); };
    return split(2 * c, n_embd) + al256(2 * c * (size_t) n_ff * f) + split(c, n_ff) + al256(c * (size_t) n_embd * f);
}

void exl3_copy_rows(const float* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    if ((((uintptr_t) x | (uintptr_t) y) & 15u) == 0 && (n & 3) == 0) {
        const long long n4 = (long long) (n >> 2);
        exl3_copy_f4_kernel<<<(unsigned) ((n4 + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
            (const float4*) x, (float4*) y, n4);
    } else {
        exl3_copy_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, y, (long long) n);
    }
    check("exl3_copy_rows");
}

void exl3_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                         const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                         int64_t cap_entries, const float* x, void* scratch, float* out, void* stream,
                         int64_t grid_groups, float swiglu_limit, float gate_softcap, float up_softcap) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    if (!exl3_expert_supported(L.gu_type, L.d_type, L.n_embd, L.n_ff)) {
        basalt::log::error("basalt", "exl3_expert_grouped: types %d / %d at %lld x %lld", L.gu_type, L.d_type,
                           (long long) L.n_embd, (long long) L.n_ff);
        std::exit(1);
    }
    if (cap_entries > 65535 || cap_groups > 65535) {   // grid y
        basalt::log::error("basalt", "exl3_expert_grouped: %lld entries, %lld groups", (long long) cap_entries,
                           (long long) cap_groups);
        std::exit(1);
    }
    cudaStream_t s = (cudaStream_t) stream;
    const int ne = (int) L.n_embd, nf = (int) L.n_ff;
    const size_t c = (size_t) cap_entries, f = sizeof(float);
    uint8_t* p = (uint8_t*) scratch;
    auto split = [&](size_t rows, int n) {
        ActRef r;
        r.hi = (__half*) p;
        p += al256(rows * (size_t) n * sizeof(__half));
        r.lo = (__half*) p;
        p += al256(rows * (size_t) n * sizeof(__half));
        r.inv = (float*) p;
        p += al256(rows * (size_t) (n / kHad) * f);
        return r;
    };
    const ActRef xa = split(2 * c, ne);
    float* gu = (float*) p;
    p += al256(2 * c * (size_t) nf * f);
    const ActRef ha = split(c, nf);
    float* dn = (float*) p;
    const size_t vec_off = L.bytes - cpu::exl3_vec_bytes(ne, nf);
    const unsigned gy = (unsigned) ((grid_groups <= 0 || grid_groups > cap_groups) ? cap_groups : grid_groups);
    const unsigned ce = (unsigned) cap_entries;

    exl3_in_kernel<<<dim3((unsigned) (2 * ne / kHad), ce), kHad, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x, xa, vec_off,
                                                                       nullptr, ne, nf, (long long) cap_entries);
    PdlScope pdl(true);   // the four after the first start early (the plan and the weights predate the call)
    RowsArgs a{grp_ptr, grp_start, n_groups, xa, gu, 0, L.up_off, (long long) cap_entries, 2, ne, nf};
    if (cpu::stq_pair_supported(L.gu_type)) launch_pair_rows(cpu::stq_pair_n(L.gu_type), dim3((unsigned) (2 * nf / 16), gy), s, a);
    else launch_rows(cpu::exl3_k2(L.gu_type), dim3((unsigned) (2 * nf / 16), gy), s, a);
    launch_pdl(exl3_mid_kernel, dim3((unsigned) (nf / kHad), ce), dim3(kHad), 0, s, grp_ptr, grp_start, n_groups,
               (const float*) gu, ha, vec_off, (const uint32_t*) nullptr, ne, nf, (long long) cap_entries, swiglu_limit,
               gate_softcap, up_softcap);
    RowsArgs d{grp_ptr, grp_start, n_groups, ha, dn, L.down_off, (size_t) 0, (long long) cap_entries, 1, nf, ne};
    if (cpu::stq_pair_supported(L.d_type)) launch_pair_rows(cpu::stq_pair_n(L.d_type), dim3((unsigned) (ne / 16), gy), s, d);
    else launch_rows(cpu::exl3_k2(L.d_type), dim3((unsigned) (ne / 16), gy), s, d);
    launch_pdl(exl3_out_kernel, dim3((unsigned) (ne / kHad), ce), dim3(kHad), 0, s, grp_ptr, grp_start, n_groups, ent_dst,
               (const float*) dn, out, vec_off, (const uint32_t*) nullptr, ne, nf);
    check("exl3_expert_grouped");
}

void exl3_expert_grouped_v8(int64_t n_embd, int64_t n_ff, const unsigned long long* grp_ptr,
                            const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                            const int32_t* ent_tok, const uint32_t* grp_vec_off, const uint32_t* grp_down_off,
                            const int32_t* gu_grp_idx, const Exl3RateBucket* gu_buckets, int n_gu_buckets,
                            const int32_t* d_grp_idx, const Exl3RateBucket* d_buckets, int n_d_buckets,
                            int64_t cap_entries, const float* x, void* scratch, float* out, void* stream,
                            float swiglu_limit, float gate_softcap, float up_softcap) {
    if (cap_entries <= 0 || n_gu_buckets <= 0 || n_d_buckets <= 0) return;
    if (n_embd <= 0 || n_ff <= 0 || n_embd % kHad != 0 || n_ff % kHad != 0 || cap_entries > 65535) {
        basalt::log::error("basalt", "exl3_expert_grouped_v8: bad geometry %lld x %lld, entries %lld",
                           (long long) n_embd, (long long) n_ff, (long long) cap_entries);
        std::exit(1);
    }
    cudaStream_t s = (cudaStream_t) stream;
    const int ne = (int) n_embd, nf = (int) n_ff;
    const size_t c = (size_t) cap_entries, f = sizeof(float);
    uint8_t* p = (uint8_t*) scratch;
    auto split = [&](size_t rows, int n) {
        ActRef r;
        r.hi = (__half*) p;
        p += al256(rows * (size_t) n * sizeof(__half));
        r.lo = (__half*) p;
        p += al256(rows * (size_t) n * sizeof(__half));
        r.inv = (float*) p;
        p += al256(rows * (size_t) (n / kHad) * f);
        return r;
    };
    const ActRef xa = split(2 * c, ne);
    float* gu = (float*) p;
    p += al256(2 * c * (size_t) nf * f);
    const ActRef ha = split(c, nf);
    float* dn = (float*) p;
    const unsigned ce = (unsigned) cap_entries;

    exl3_in_kernel<<<dim3((unsigned) (2 * ne / kHad), ce), kHad, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x, xa,
                                                                         0, grp_vec_off, ne, nf, (long long) cap_entries);
    PdlScope pdl(true);
    if (!try_launch_pair_v8(grp_ptr, grp_start, gu_grp_idx, nullptr, gu_buckets, n_gu_buckets, xa, gu,
                            (long long) cap_entries, 2, ne, nf, s)) {
        for (int bi = 0; bi < n_gu_buckets; ++bi) {
            const Exl3RateBucket& b = gu_buckets[bi];
            if (b.count <= 0) continue;
            RowsArgs a{grp_ptr, grp_start, n_groups, xa, gu, 0, b.up_off, (long long) cap_entries, 2, ne, nf,
                       gu_grp_idx + b.off, nullptr, b.count};
            const dim3 grid((unsigned) (2 * nf / 16), (unsigned) b.count);
            if (cpu::stq_pair_supported(b.type)) launch_pair_rows(cpu::stq_pair_n(b.type), grid, s, a);
            else launch_rows(cpu::exl3_k2(b.type), grid, s, a);
        }
    }
    launch_pdl(exl3_mid_kernel, dim3((unsigned) (nf / kHad), ce), dim3(kHad), 0, s, grp_ptr, grp_start, n_groups,
               (const float*) gu, ha, (size_t) 0, grp_vec_off, ne, nf, (long long) cap_entries, swiglu_limit,
               gate_softcap, up_softcap);
    if (!try_launch_pair_v8(grp_ptr, grp_start, d_grp_idx, grp_down_off, d_buckets, n_d_buckets, ha, dn,
                            (long long) cap_entries, 1, nf, ne, s)) {
        for (int bi = 0; bi < n_d_buckets; ++bi) {
            const Exl3RateBucket& b = d_buckets[bi];
            if (b.count <= 0) continue;
            RowsArgs d{grp_ptr, grp_start, n_groups, ha, dn, 0, (size_t) 0, (long long) cap_entries, 1, nf, ne,
                       d_grp_idx + b.off, grp_down_off, b.count};
            const dim3 grid((unsigned) (ne / 16), (unsigned) b.count);
            if (cpu::stq_pair_supported(b.type)) launch_pair_rows(cpu::stq_pair_n(b.type), grid, s, d);
            else launch_rows(cpu::exl3_k2(b.type), grid, s, d);
        }
    }
    launch_pdl(exl3_out_kernel, dim3((unsigned) (ne / kHad), ce), dim3(kHad), 0, s, grp_ptr, grp_start, n_groups, ent_dst,
               (const float*) dn, out, (size_t) 0, grp_vec_off, ne, nf);
    check("exl3_expert_grouped_v8");
}

Exl3ExpertDesc exl3_expert_desc_pair1(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
    if (!cpu::stq_pair_supported(gu_type) || !cpu::stq_pair_supported(d_type) ||
        !exl3_expert_supported(gu_type, d_type, n_embd, n_ff)) {
        basalt::log::error("basalt", "exl3_expert_desc_pair1: unsupported types %d / %d at %lld x %lld",
                           gu_type, d_type, (long long) n_embd, (long long) n_ff);
        std::exit(1);
    }
    const NativeExpertLayout L = exl3_expert_layout(gu_type, d_type, n_embd, n_ff);
    const int gn = cpu::stq_pair_n(gu_type);
    const int dn = cpu::stq_pair_n(d_type);
    const PairRow gpr = kPairRows[(gn - 24) / 2];
    const PairRow dpr = kPairRows[(dn - 24) / 2];
    Exl3ExpertDesc d{};
    d.vec_off = (uint32_t) (L.bytes - cpu::exl3_vec_bytes(n_embd, n_ff));
    d.up_off = (uint32_t) L.up_off;
    d.down_off = (uint32_t) L.down_off;
    d.gu_n = (uint16_t) gn;
    d.d_n = (uint16_t) dn;
    d.gu_mult = gpr.mult;
    d.gu_mask0 = gpr.mask0;
    d.gu_mask1 = pair_mask1_rot3(gpr);
    d.d_mult = dpr.mult;
    d.d_mask0 = dpr.mask0;
    d.d_mask1 = pair_mask1_rot3(dpr);
    return d;
}

void exl3_expert_grouped_v8_dev(int64_t n_embd, int64_t n_ff, const Exl3ExpertDesc* expert_descs,
                                const int32_t* ent_expert_ids, const unsigned long long* grp_ptr,
                                const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const float* x,
                                void* scratch, float* out, void* stream, int64_t grid_groups, float swiglu_limit) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    if (n_embd <= 0 || n_ff <= 0 || n_embd % kHad != 0 || n_ff % kHad != 0 || cap_entries > 65535 ||
        !expert_descs || !ent_expert_ids) {
        basalt::log::error("basalt", "exl3_expert_grouped_v8_dev: bad geometry %lld x %lld, entries %lld",
                           (long long) n_embd, (long long) n_ff, (long long) cap_entries);
        std::exit(1);
    }
    cudaStream_t s = (cudaStream_t) stream;
    const int ne = (int) n_embd, nf = (int) n_ff;
    const size_t c = (size_t) cap_entries, f = sizeof(float);
    uint8_t* p = (uint8_t*) scratch;
    auto take = [&](size_t bytes) {
        uint8_t* r = p;
        p += al256(bytes);
        return r;
    };
    ActRef xa{(__half*) take(2 * c * (size_t) ne * 2), (__half*) take(2 * c * (size_t) ne * 2),
              (float*) take(2 * c * (size_t) (ne / kHad) * f)};
    ActRef ha{(__half*) take(c * (size_t) nf * 2), (__half*) take(c * (size_t) nf * 2),
              (float*) take(c * (size_t) (nf / kHad) * f)};
    float* gu = (float*) take(2 * c * (size_t) nf * f);
    float* dn = (float*) take(c * (size_t) ne * f);
    const unsigned ce = (unsigned) cap_entries;
    const unsigned gg = (unsigned) ((grid_groups > 0 && grid_groups < cap_groups) ? grid_groups : cap_groups);
    // Plain launch: exl3_in_stage has no pdl_wait and reads the plan arrays written before this call; the four
    // dependent stages below use launch_pdl inside the caller's PdlScope (and prefetch weights ahead of pdl_wait).
    exl3_in_v8_dev_kernel<<<dim3((unsigned) (2 * ne / kHad), ce), kHad, 0, s>>>(
        grp_ptr, grp_start, n_groups, ent_tok, ent_dst, ent_expert_ids, expert_descs, x, xa, ne, nf,
        (long long) cap_entries);
    {
        PairV8DevArgs a{grp_ptr, grp_start, n_groups, ent_dst, ent_expert_ids, expert_descs, xa, gu,
                        (long long) cap_entries, 2, ne, nf, 0};
        const dim3 grid((unsigned) (2 * nf / 16), gg);
        const int nb = ne / kHad;
        if (nb % 4 == 0) launch_pdl(exl3_pair_rows_v8_dev_kernel<4>, grid, dim3(32 * 4), 0, s, a);
        else if (nb % 5 == 0) launch_pdl(exl3_pair_rows_v8_dev_kernel<5>, grid, dim3(32 * 5), 0, s, a);
        else launch_pdl(exl3_pair_rows_v8_dev_kernel<8>, grid, dim3(32 * 8), 0, s, a);
    }
    launch_pdl(exl3_mid_v8_dev_kernel, dim3((unsigned) (nf / kHad), ce), dim3(kHad), 0, s, grp_ptr, grp_start, n_groups,
               ent_dst, ent_expert_ids, expert_descs, (const float*) gu, ha, ne, nf, (long long) cap_entries,
               swiglu_limit);
    {
        PairV8DevArgs d{grp_ptr, grp_start, n_groups, ent_dst, ent_expert_ids, expert_descs, ha, dn,
                        (long long) cap_entries, 1, nf, ne, 1};
        const dim3 grid((unsigned) (ne / 16), gg);
        const int nb = nf / kHad;
        if (nb % 4 == 0) launch_pdl(exl3_pair_rows_v8_dev_kernel<4>, grid, dim3(32 * 4), 0, s, d);
        else if (nb % 5 == 0) launch_pdl(exl3_pair_rows_v8_dev_kernel<5>, grid, dim3(32 * 5), 0, s, d);
        else launch_pdl(exl3_pair_rows_v8_dev_kernel<8>, grid, dim3(32 * 8), 0, s, d);
    }
    launch_pdl(exl3_out_v8_dev_kernel, dim3((unsigned) (ne / kHad), ce), dim3(kHad), 0, s, grp_ptr, grp_start, n_groups,
               ent_dst, ent_expert_ids, expert_descs, (const float*) dn, out, ne, nf);
    check("exl3_expert_grouped_v8_dev");
}

void exl3_dequant_gu_f16(const NativeExpertLayout& L, const void* blob, uint16_t* dst, void* stream) {
    exl3_dequant_gu_f16_multi(L, &blob, &dst, 1, stream);
}

void exl3_dequant_gu_f16_multi(const NativeExpertLayout& L, const void* const* blobs, uint16_t* const* dst, int n,
                               void* stream) {
    if (n <= 0) return;
    n = std::min(n, kDqBatch);
    const int ne = (int) L.n_embd, nf = (int) L.n_ff;
    DqArgs a{};
    for (int i = 0; i < n; ++i) {
        const uint8_t* b = (const uint8_t*) blobs[i];
        const __half* vec = (const __half*) (b + L.bytes - cpu::exl3_vec_bytes(ne, nf));
        for (int mat = 0; mat < 2; ++mat) {   // row 2 r = gate r, row 2 r + 1 = up r
            DqMat& M = a.m[2 * i + mat];
            M.w = (const uint32_t*) (b + (mat ? L.up_off : 0));
            M.suh = vec + (mat ? ne + nf : 0);
            M.svh = vec + ne + (mat ? ne + nf : 0);
            M.dst = dst[i];
            M.n_in = ne; M.n_out = nf; M.row_mul = 2; M.row_add = mat;
        }
    }
    dequant_matrices(L.gu_type, a, 2 * n, (cudaStream_t) stream);
}

void exl3_dequant_down_f16(const NativeExpertLayout& L, const void* blob, uint16_t* dst, void* stream) {
    exl3_dequant_down_f16_multi(L, &blob, &dst, 1, stream);
}

void exl3_dequant_down_f16_multi(const NativeExpertLayout& L, const void* const* blobs, uint16_t* const* dst, int n,
                                 void* stream) {
    if (n <= 0) return;
    n = std::min(n, kDqBatch);
    const int ne = (int) L.n_embd, nf = (int) L.n_ff;
    DqArgs a{};
    for (int i = 0; i < n; ++i) {
        const uint8_t* b = (const uint8_t*) blobs[i];
        const __half* vec = (const __half*) (b + L.bytes - cpu::exl3_vec_bytes(ne, nf)) + 2 * (ne + nf);
        DqMat& M = a.m[i];
        M.w = (const uint32_t*) (b + L.down_off);
        M.suh = vec; M.svh = vec + nf;
        M.dst = dst[i];
        M.n_in = nf; M.n_out = ne; M.row_mul = 1; M.row_add = 0;
    }
    dequant_matrices(L.d_type, a, n, (cudaStream_t) stream);
}

}  // namespace basalt::kernels
