// src/models/inkling2/kernels/attn_mma_split.cuh - the INT8 MMA slice reader of attn.cu: the tile staging and
// expansion, the slice kernel that streams one tile of keys at a time, and the combine of a row's slices.
#pragma once

#include "attn_common.cuh"

#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/models/inkling2/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::inkling2 {
namespace {

// A split streams one tile of keys at a time. Q and the running numerator stay live across tiles.
constexpr int kMmaRows = 16;
constexpr int kMmaLd = kHeadDim + 8;
constexpr int kMmaPanel = kHeadDim / kWarps;
constexpr float kMmaProbabilityScale = 0x1p15f;

struct MmaVTile {
    __half row[kTile][kMmaLd];
};

struct MmaRawTile {
    uint4 code[2][kTile][kHeadDim / 16];
    uint32_t scale[2][kTile];
};

__device__ __forceinline__ void mma_copy16(void* dst, const void* src, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                 "r"(attn_mma::smem_u32(dst)), "l"(src), "r"(valid ? 16 : 0) : "memory");
#elif defined(__CUDA_ARCH__)
    *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void mma_prefetch(MmaRawTile& raw, const uint8_t* kc, const uint8_t* vc,
                                            int tile, int hi, int g, int64_t cap, int tid) {
    constexpr int pieces = kHeadDim / 16;
    constexpr int keys_per_pass = kWarps * 32 / pieces;
    const int piece = tid % pieces;
    if (tile < hi) {
        const bool whole = tile + kTile <= hi;
        const bool unwrapped = hi <= cap;
#pragma unroll
        for (int j = tid / pieces; j < kTile; j += keys_per_pass) {
            const int key = tile + j;
            const bool valid = whole || key < hi;
            const int64_t cell = !valid ? 0 : unwrapped ? key : key % cap;
            const size_t offset = ((size_t) cell * kKvHeads + g) * kKvInt8RowBytes;
            mma_copy16(&raw.code[0][j][piece], kc + offset + 16 * piece, valid);
            mma_copy16(&raw.code[1][j][piece], vc + offset + 16 * piece, valid);
            if (piece == 0) {
                const auto copy_scale = [valid](uint32_t* dst, const uint8_t* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::
                                 "r"(attn_mma::smem_u32(dst)), "l"(src), "r"(valid ? 4 : 0) : "memory");
#elif defined(__CUDA_ARCH__)
                    *dst = valid ? *reinterpret_cast<const uint32_t*>(src) : 0u;
#endif
                };
                copy_scale(&raw.scale[0][j], kc + offset + kHeadDim);
                copy_scale(&raw.scale[1][j], vc + offset + kHeadDim);
            }
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

__device__ __forceinline__ void mma_wait(int outstanding) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (outstanding == 2) asm volatile("cp.async.wait_group 2;" ::: "memory");
    else if (outstanding == 1) asm volatile("cp.async.wait_group 1;" ::: "memory");
    else asm volatile("cp.async.wait_group 0;" ::: "memory");
#else
    (void) outstanding;
#endif
}

constexpr int kMmaPieces = kHeadDim / 16;
constexpr int kMmaKeysPerPass = kWarps * 32 / kMmaPieces;
constexpr int kMmaPasses = kTile / kMmaKeysPerPass;
static_assert(kTile % kMmaKeysPerPass == 0);

__device__ __forceinline__ void mma_store_halves(__half* dst, const uint32_t (&halves)[8]) {
    *reinterpret_cast<uint4*>(dst) = make_uint4(halves[0], halves[1], halves[2], halves[3]);
    *reinterpret_cast<uint4*>(dst + 8) = make_uint4(halves[4], halves[5], halves[6], halves[7]);
}

__device__ __forceinline__ void mma_store_key_piece(uint4 code, uint32_t scales, __half* dst, __half2& ksc, int piece) {
    uint32_t halves[8];
    unpack16_int8_h2<false>(code, __half2{}, halves);
    mma_store_halves(dst, halves);
    if (piece == 0) ksc = *reinterpret_cast<const __half2*>(&scales);
}

__device__ __forceinline__ void mma_store_value_piece(uint4 code, unsigned scales, __half* dst, int piece) {
    scales = __shfl_sync(0xffffffffu, scales, 0, kMmaPieces);
    const __half scale = __ushort_as_half((uint16_t) (scales >> (16 * (piece / 4))));
    uint32_t halves[8];
    unpack16_int8_h2(code, __half2half2(scale), halves);
    mma_store_halves(dst, halves);
}

__device__ __forceinline__ void mma_expand(const MmaRawTile& raw, __half (&k)[kTile][kMmaLd], __half2 (&ksc)[kTile],
                                           MmaVTile& v, int tid) {
    const int piece = tid % kMmaPieces;
#pragma unroll
    for (int j = tid / kMmaPieces; j < kTile; j += kMmaKeysPerPass) {
        const uint32_t key_scales = piece == 0 ? raw.scale[0][j] : 0u;
        const uint32_t value_scales = piece == 0 ? raw.scale[1][j] : 0u;
        mma_store_key_piece(raw.code[0][j][piece], key_scales, &k[j][piece * 16], ksc[j], piece);
        mma_store_value_piece(raw.code[1][j][piece], value_scales, &v.row[j][piece * 16], piece);
    }
}

// Each lane holds its own part of the next tile, without a shared raw-copy ring.
struct MmaRegisterTile {
    uint4 code[2][kMmaPasses];
    uint32_t scale[2][kMmaPasses];
};

__device__ __forceinline__ MmaRegisterTile mma_load_register_tile(const uint8_t* kc, const uint8_t* vc,
                                                                 int tile, int hi, int g, int64_t cap, int tid) {
    MmaRegisterTile result{};
    const int piece = tid % kMmaPieces;
    const bool unwrapped = hi <= cap;
#pragma unroll
    for (int pass = 0; pass < kMmaPasses; ++pass) {
        const int key = tile + tid / kMmaPieces + pass * kMmaKeysPerPass;
        if (key < hi) {
            const int64_t cell = unwrapped ? key : key % cap;
            const size_t offset = ((size_t) cell * kKvHeads + g) * kKvInt8RowBytes;
            result.code[0][pass] = *reinterpret_cast<const uint4*>(kc + offset + 16 * piece);
            result.code[1][pass] = *reinterpret_cast<const uint4*>(vc + offset + 16 * piece);
            if (piece == 0) {
                result.scale[0][pass] = *reinterpret_cast<const uint32_t*>(kc + offset + kHeadDim);
                result.scale[1][pass] = *reinterpret_cast<const uint32_t*>(vc + offset + kHeadDim);
            }
        }
    }
    return result;
}

__device__ __forceinline__ void mma_expand(const MmaRegisterTile& raw, __half (&k)[kTile][kMmaLd], __half2 (&ksc)[kTile],
                                           MmaVTile& v, int tid) {
    const int piece = tid % kMmaPieces;
#pragma unroll
    for (int pass = 0; pass < kMmaPasses; ++pass) {
        const int j = tid / kMmaPieces + pass * kMmaKeysPerPass;
        mma_store_key_piece(raw.code[0][pass], raw.scale[0][pass], &k[j][piece * 16], ksc[j], piece);
        mma_store_value_piece(raw.code[1][pass], raw.scale[1][pass], &v.row[j][piece * 16], piece);
    }
}

template <int Slabs>
struct alignas(16) MmaSmem {
    __half k[kTile][kMmaLd];
    MmaVTile v;
    __half2 ksc[kTile];
    float score[Slabs * kMmaRows][kTile + 2];
    __half prob[Slabs * kMmaRows][kTile + 8];
    float m[Slabs * kMmaRows], l[Slabs * kMmaRows], corr[Slabs * kMmaRows];
};

template <int Slabs, bool Direct = false>
__device__ __forceinline__ void attn_mma_slice(const AttnArgs& a, int first, int end, int g, int lo, int hi, int s, int z,
                                               const uint8_t* kc, const uint8_t* vc, MmaSmem<Slabs>& sm,
                                               MmaRawTile* raw, MmaVTile* alternate_v, int stages, bool primed,
                                               float* part_ml, float* part_acc, int tid) {
    using namespace attn_mma;
    constexpr int m_rows = Slabs * kMmaRows;
    constexpr int warps_per_slab = kWarps / Slabs;
    const int active = (end - first) * kGroup;
    const int warp = tid / 32, lane = tid % 32;
    const int lane_row = lane / 4, lane_pair = 2 * (lane % 4);
    if (tid < m_rows) {
        sm.m[tid] = -INFINITY;
        sm.l[tid] = 0.f;
    }
    const int score_m = (warp / warps_per_slab) * kMmaRows;
    constexpr int n_fragments = kTile / (8 * warps_per_slab);
    const int score_n = (warp % warps_per_slab) * n_fragments * 8;
    const int quad = tid / 4, member = tid % 4;
    const int pos = quad < active ? a.pos[first + quad / kGroup] : -1;
    const size_t query_head = (size_t) (first + quad / kGroup) * kHeads + g * kGroup + quad % kGroup;
    const auto query = [&](int m) -> const float* {
        const size_t qh = (size_t) (first + m / kGroup) * kHeads + g * kGroup + m % kGroup;
        return m < active ? a.q + qh * kHeadDim + lane_pair : nullptr;
    };
    const auto pack = [](const float* q, int d) -> unsigned {
        const float2 f = q ? *reinterpret_cast<const float2*>(q + d) : make_float2(0.f, 0.f);
        const __half2 pair = __floats2half2_rn(f.x, f.y);
        return *reinterpret_cast<const unsigned*>(&pair);
    };
    const float* qa = query(score_m + lane_row);
    const float* qb = query(score_m + lane_row + 8);
    MmaRegisterTile next{};
    if constexpr (Direct) {
        next = mma_load_register_tile(kc, vc, lo, hi, g, a.cap, tid);
    } else {
        for (int ahead = primed ? 1 : 0; ahead < stages - 1; ++ahead)
            mma_prefetch(raw[ahead], kc, vc, lo + ahead * kTile, hi, g, a.cap, tid);
    }
    unsigned q_frag[kHeadDim / 16][4];
#pragma unroll
    for (int d = 0; d < kHeadDim / 16; ++d) {
        q_frag[d][0] = pack(qa, d * 16);
        q_frag[d][1] = pack(qb, d * 16);
        q_frag[d][2] = pack(qa, d * 16 + 8);
        q_frag[d][3] = pack(qb, d * 16 + 8);
    }
    float acc[Slabs][kMmaPanel / 8][4] = {};
    int current = 0, future = stages - 1;
    bool odd = false;
    for (int tile = lo; tile < hi; tile += kTile) {
        MmaVTile& v = alternate_v && odd ? *alternate_v : sm.v;
        if constexpr (Direct) {
            const MmaRegisterTile current_tile = next;
            if (tile + kTile < hi) next = mma_load_register_tile(kc, vc, tile + kTile, hi, g, a.cap, tid);
            mma_expand(current_tile, sm.k, sm.ksc, v, tid);
        } else {
            if (!primed || stages > 1 || tile != lo)
                mma_prefetch(raw[future], kc, vc, tile + (stages - 1) * kTile, hi, g, a.cap, tid);
            mma_wait(stages - 1);
            // Each thread consumes its own copies; the value scale's copying lane broadcasts inside its warp.
            mma_expand(raw[current], sm.k, sm.ksc, v, tid);
        }
        __syncthreads();

        // Keep QK partials separate for each key's scale groups; combine them in fp32.
        constexpr int scale_group = kHeadDim / 2;
        float scores[2][n_fragments][4] = {};
#pragma unroll
        for (int d = 0; d < kHeadDim; d += 16) {
            const auto& q = q_frag[d / 16];
#pragma unroll
            for (int n = 0; n < n_fragments; ++n) {
                unsigned b0, b1;
                ldsm_x2(b0, b1, &sm.k[score_n + 8 * n + (lane & 7)][d + ((lane >> 3) & 1) * 8]);
                mma16816(scores[d / scale_group][n], q[0], q[1], q[2], q[3], b0, b1);
            }
        }
#pragma unroll
        for (int n = 0; n < n_fragments; ++n) {
            const int col = score_n + 8 * n + lane_pair;
            const float2 key0 = __half22float2(sm.ksc[col]), key1 = __half22float2(sm.ksc[col + 1]);
            const auto& s0 = scores[0][n];
            const auto& s1 = scores[1][n];
            *reinterpret_cast<float2*>(&sm.score[score_m + lane_row][col]) =
                make_float2(fmaf(s1[0], key0.y, s0[0] * key0.x), fmaf(s1[1], key1.y, s0[1] * key1.x));
            *reinterpret_cast<float2*>(&sm.score[score_m + lane_row + 8][col]) =
                make_float2(fmaf(s1[2], key0.y, s0[2] * key0.x), fmaf(s1[3], key1.y, s0[3] * key1.x));
        }
        __syncthreads();

        // A quad reduces one row. The denominator keeps the full FP32 weights, not the rounded PV operands.
        if (quad < active) {
            const unsigned quad_mask = 0xfu << (lane & ~3);
            float weights[kTile / 4];
            float m = sm.m[quad];
#pragma unroll
            for (int j = 0; j < kTile / 4; ++j) {
                const int key_col = 4 * j + member;
                const int dist = pos - (tile + key_col);
                float score = -INFINITY;
                if (dist >= 0) {
                    float bias = 0.f;
                    if (dist < kExtent) {
#pragma unroll
                        for (int i = 0; i < kRel; ++i)
                            bias = fmaf(a.r[query_head * kRel + i], a.rel_table[i * kExtent + dist], bias);
                    }
                    score = sm.score[quad][key_col] * a.scale + bias;
                }
                weights[j] = score;
                m = fmaxf(m, score);
            }
            m = fmaxf(m, __shfl_xor_sync(quad_mask, m, 1));
            m = fmaxf(m, __shfl_xor_sync(quad_mask, m, 2));
            const float corr = m == -INFINITY ? 1.f : expf(sm.m[quad] - m);
            float sum = 0.f;
#pragma unroll
            for (int j = 0; j < kTile / 4; ++j) {
                const float p = weights[j] == -INFINITY ? 0.f : expf(weights[j] - m);
                sm.prob[quad][4 * j + member] = __float2half_rn(p * kMmaProbabilityScale);
                sum += p;
            }
            sum += __shfl_xor_sync(quad_mask, sum, 1);
            sum += __shfl_xor_sync(quad_mask, sum, 2);
            // All lanes finish reading the old maximum before the first lane changes it.
            __syncwarp(quad_mask);
            if (member == 0) {
                sm.m[quad] = m;
                sm.l[quad] = sm.l[quad] * corr + sum;
                sm.corr[quad] = corr;
            }
        } else if (quad < m_rows) {
#pragma unroll
            for (int j = 0; j < kTile / 4; ++j) sm.prob[quad][4 * j + member] = __float2half_rn(0.f);
            if (member == 0) sm.corr[quad] = 1.f;
        }
        __syncthreads();

        // PV: each warp keeps its channel panel in registers through the whole slice.
#pragma unroll
        for (int slab = 0; slab < Slabs; ++slab) {
            const int m = slab * kMmaRows;
            const float c0 = sm.corr[m + lane_row], c1 = sm.corr[m + lane_row + 8];
#pragma unroll
            for (int n = 0; n < kMmaPanel / 8; ++n) {
                acc[slab][n][0] *= c0;
                acc[slab][n][1] *= c0;
                acc[slab][n][2] *= c1;
                acc[slab][n][3] *= c1;
            }
#pragma unroll
            for (int j = 0; j < kTile; j += 16) {
                unsigned a0, a1, a2, a3;
                ldsm_x4(a0, a1, a2, a3, &sm.prob[m + (lane & 15)][j + (lane >> 4) * 8]);
#pragma unroll
                for (int n = 0; n < kMmaPanel / 8; n += 2) {
                    const int col = warp * kMmaPanel + n * 8;
                    unsigned b0, b1, b2, b3;
                    ldsm_x4_t(b0, b1, b2, b3, &v.row[j + (lane & 15)][col + (lane >> 4) * 8]);
                    mma16816(acc[slab][n], a0, a1, a2, a3, b0, b1);
                    mma16816(acc[slab][n + 1], a0, a1, a2, a3, b2, b3);
                }
            }
        }
        // K is dead after the score barrier. With alternating V buffers the next iteration can
        // stage K/V before the other warps finish PV; the next score barrier protects P and corr.
        if (!alternate_v) __syncthreads();
        odd = !odd;
        if constexpr (!Direct) {
            if (++current == stages) current = 0;
            if (++future == stages) future = 0;
        }
    }
    if constexpr (!Direct) mma_wait(0);

    // Undo the PV operand's scale before the shared split merge sees the numerator.
    constexpr float inv_prob_scale = 1.f / kMmaProbabilityScale;
#pragma unroll
    for (int slab = 0; slab < Slabs; ++slab)
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const int m = slab * kMmaRows + lane_row + pair * 8;
            if (m >= active) continue;
            const size_t qh = (size_t) (first + m / kGroup) * kHeads + g * kGroup + m % kGroup;
            const size_t slot = qh * z + s;
#pragma unroll
            for (int n = 0; n < kMmaPanel / 8; ++n) {
                const int col = warp * kMmaPanel + n * 8 + lane_pair;
                *reinterpret_cast<float2*>(part_acc + slot * kHeadDim + col) =
                    make_float2(acc[slab][n][2 * pair] * inv_prob_scale,
                                acc[slab][n][2 * pair + 1] * inv_prob_scale);
            }
            if (warp == 0 && lane_pair == 0) {
                part_ml[slot * 2] = sm.m[m];
                part_ml[slot * 2 + 1] = sm.l[m];
            }
        }
    __syncthreads();
}

// Registers: a window's tiles go through each thread's registers, as the direct plan's do, instead of a shared raw-copy
// ring, so a block needs only the slice's tiles in shared memory (and three can share a multiprocessor).
template <int MaxSlabs, bool Narrow, bool Direct = false, bool Registers = false>
__global__ void __launch_bounds__(kWarps * 32, Registers ? kRegisterResident : 2) attn_mma_split_kernel(AttnArgs a, int rows, int min_keys, int z,
                                                                       int stages, bool ping_pong, int prime_span,
                                                                       float* part_ml, float* part_acc) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto* extra = smem_raw + sizeof(MmaSmem<MaxSlabs>);
    auto* alternate_v = ping_pong ? reinterpret_cast<MmaVTile*>(extra) : nullptr;
    auto* raw = reinterpret_cast<MmaRawTile*>(extra + (ping_pong ? sizeof(MmaVTile) : 0));
    const int seg = blockIdx.x, g = blockIdx.y;
    const bk::WindowSegs& at = seg_table(a.seg);
    const bool batched = at.n > 0;
    if (batched && seg >= at.n) return;
    const int begin = batched ? at.row0[seg] : 0;
    const int end = batched ? at.row0[seg + 1] : rows;
    const auto* kc = static_cast<const uint8_t*>(batched ? a.seg.c[seg].k : a.k_cache);
    const auto* vc = static_cast<const uint8_t*>(batched ? a.seg.c[seg].v : a.v_cache);
    int primed_tile = -1;
    if constexpr (Narrow && !Direct && !Registers) {
        // Only the already committed, unwrapped prefix is safe to touch before the prepare wait.
        const int tile = blockIdx.z * prime_span;
        if (prime_span > 0 && tile + kTile < a.min_full_keys && tile + kTile <= a.cap) {
            mma_prefetch(raw[0], kc, vc, tile, tile + kTile, g, a.cap, threadIdx.x);
            primed_tile = tile;
        }
    }
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    if constexpr (Direct) {
        const int n = a.pos[begin] + 1;
        if (n < min_keys) return;
        const int span = span_of(n, c_slices), splits = (n + span - 1) / span;
        auto& sm = *reinterpret_cast<MmaSmem<1>*>(smem_raw);
        for (int s = blockIdx.z; s < splits; s += gridDim.z) {
            const int lo = s * span, hi = min(n, lo + span);
            attn_mma_slice<1, true>(a, begin, begin + 1, g, lo, hi, s, z, kc, vc, sm, nullptr,
                                    alternate_v, 0, false, part_ml, part_acc, threadIdx.x);
        }
    } else {
    for (int s = blockIdx.z; s < z; s += gridDim.z) {
        // Partition at a span or a tail tile boundary so a row takes the same steps in every window.
        for (int first = begin; first < end;) {
            const int n = a.pos[first] + 1, span = span_of(n, c_slices), lo = s * span;
            if (n < min_keys || lo >= n) {
                ++first;
                continue;
            }
            int hi = min(n, lo + span);
            const int tiles = (hi + kTile - 1) / kTile;
            int last = first + 1;
            for (; last < end && (last - first + 1) * kGroup <= MaxSlabs * kMmaRows; ++last) {
                const int next = a.pos[last] + 1, next_hi = min(next, lo + span);
                if (next < min_keys || next <= lo || span_of(next, c_slices) != span || (next_hi + kTile - 1) / kTile != tiles ||
                    (last - first + 1) * kGroup > MaxSlabs * kMmaRows)
                    break;
                hi = max(hi, next_hi);
            }
            const bool primed = primed_tile == lo && hi >= lo + kTile;
            if (primed_tile >= 0 && !primed) mma_wait(0);
            primed_tile = -1;
            if constexpr (MaxSlabs == 2) {
                if ((last - first) * kGroup > kMmaRows) {
                    attn_mma_slice<2, Registers>(a, first, last, g, lo, hi, s, z, kc, vc,
                                                 *reinterpret_cast<MmaSmem<2>*>(smem_raw), raw, alternate_v, stages, primed,
                                                 part_ml, part_acc, threadIdx.x);
                    first = last;
                    continue;
                }
            }
            attn_mma_slice<1, Registers>(a, first, last, g, lo, hi, s, z, kc, vc, *reinterpret_cast<MmaSmem<1>*>(smem_raw),
                                         raw, alternate_v, stages, primed, part_ml, part_acc, threadIdx.x);
            first = last;
        }
    }
    if (primed_tile >= 0) mma_wait(0);
    }
}

// A 32-thread warp block per (row, head, 32-channel Q8_1 block): merges the row's slices with the sink, gates, and
// writes fp32 and/or q8_1 while keeping 96*rows blocks active across SMs with coalesced part_ml reads and 8-way MLP.
__global__ void __launch_bounds__(32) attn_combine_kernel(AttnArgs a, int z, int mma_z, const float* __restrict__ part_ml,
                                                          const float* __restrict__ part_acc, float* __restrict__ out) {
    __shared__ float sm_f[kMaxSplits], sm_l[kMaxSplits];
    const int r = blockIdx.x, h = blockIdx.y >> 2, wb = blockIdx.y & 3, lane = threadIdx.x;
    const int d = wb * 32 + lane;
    const int c = h * kHeadDim + d;
    int p, lo, n;
    row_keys(a, r, p, lo, n);
    const float gmul = a.gate ? (1.f / (1.f + expf(-a.gate[(size_t) r * a.gate_ld + c]))) : 1.f;
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const size_t base = ((size_t) r * kHeads + h) * z;
    const float t = a.sink[(size_t) r * kHeads + h];
    float mm = t, ll = 0.f, aa = 0.f;
    if (mma_z > 0 && a.window > 0) {
        const int k0 = lo >> 6, k1 = p >> 6, cnt = k1 - k0 + 1;
        float mlane = t;
        for (int i = lane; i < cnt; i += 32) {
            const int s = (k0 + i) & (kWindowMmaSplits - 1);
            const float2 ml = *reinterpret_cast<const float2*>(part_ml + (base + s) * 2);
            sm_f[i] = ml.x;
            sm_l[i] = ml.y;
            mlane = fmaxf(mlane, ml.x);
        }
        mm = warp_max(mlane);
        __syncwarp();
        for (int i = lane; i < cnt; i += 32) sm_f[i] = expf(sm_f[i] - mm);
        __syncwarp();
        ll = expf(t - mm);
        const float* pa = part_acc + base * kHeadDim + d;
        int i = 0;
        for (; i + 4 <= cnt; i += 4) {
            const float a0 = pa[((k0 + i + 0) & (kWindowMmaSplits - 1)) * kHeadDim];
            const float a1 = pa[((k0 + i + 1) & (kWindowMmaSplits - 1)) * kHeadDim];
            const float a2 = pa[((k0 + i + 2) & (kWindowMmaSplits - 1)) * kHeadDim];
            const float a3 = pa[((k0 + i + 3) & (kWindowMmaSplits - 1)) * kHeadDim];
            ll = fmaf(sm_l[i + 0], sm_f[i + 0], ll); aa = fmaf(a0, sm_f[i + 0], aa);
            ll = fmaf(sm_l[i + 1], sm_f[i + 1], ll); aa = fmaf(a1, sm_f[i + 1], aa);
            ll = fmaf(sm_l[i + 2], sm_f[i + 2], ll); aa = fmaf(a2, sm_f[i + 2], aa);
            ll = fmaf(sm_l[i + 3], sm_f[i + 3], ll); aa = fmaf(a3, sm_f[i + 3], aa);
        }
        for (; i < cnt; ++i) {
            const float a0 = pa[((k0 + i) & (kWindowMmaSplits - 1)) * kHeadDim];
            ll = fmaf(sm_l[i], sm_f[i], ll);
            aa = fmaf(a0, sm_f[i], aa);
        }
    } else {
        const int span = span_of(n, a.int8 ? c_slices : kMaxSplits);
        const int splits = mma_z > 0 ? min(mma_z, (n + 63) / 64) : (n + span - 1) / span;
        float mlane = t;
        for (int s = lane; s < splits; s += 32) {
            const float2 ml = *reinterpret_cast<const float2*>(part_ml + (base + s) * 2);
            sm_f[s] = ml.x;
            sm_l[s] = ml.y;
            mlane = fmaxf(mlane, ml.x);
        }
        mm = warp_max(mlane);
        __syncwarp();
        for (int s = lane; s < splits; s += 32) sm_f[s] = expf(sm_f[s] - mm);
        __syncwarp();
        ll = expf(t - mm);
        const float* pa = part_acc + base * kHeadDim + d;
        int s = 0;
        for (; s + 8 <= splits; s += 8) {
            const float a0 = pa[(s + 0) * kHeadDim];
            const float a1 = pa[(s + 1) * kHeadDim];
            const float a2 = pa[(s + 2) * kHeadDim];
            const float a3 = pa[(s + 3) * kHeadDim];
            const float a4 = pa[(s + 4) * kHeadDim];
            const float a5 = pa[(s + 5) * kHeadDim];
            const float a6 = pa[(s + 6) * kHeadDim];
            const float a7 = pa[(s + 7) * kHeadDim];
            ll = fmaf(sm_l[s + 0], sm_f[s + 0], ll); aa = fmaf(a0, sm_f[s + 0], aa);
            ll = fmaf(sm_l[s + 1], sm_f[s + 1], ll); aa = fmaf(a1, sm_f[s + 1], aa);
            ll = fmaf(sm_l[s + 2], sm_f[s + 2], ll); aa = fmaf(a2, sm_f[s + 2], aa);
            ll = fmaf(sm_l[s + 3], sm_f[s + 3], ll); aa = fmaf(a3, sm_f[s + 3], aa);
            ll = fmaf(sm_l[s + 4], sm_f[s + 4], ll); aa = fmaf(a4, sm_f[s + 4], aa);
            ll = fmaf(sm_l[s + 5], sm_f[s + 5], ll); aa = fmaf(a5, sm_f[s + 5], aa);
            ll = fmaf(sm_l[s + 6], sm_f[s + 6], ll); aa = fmaf(a6, sm_f[s + 6], aa);
            ll = fmaf(sm_l[s + 7], sm_f[s + 7], ll); aa = fmaf(a7, sm_f[s + 7], aa);
        }
        for (; s < splits; ++s) {
            const float a0 = pa[s * kHeadDim];
            ll = fmaf(sm_l[s], sm_f[s], ll);
            aa = fmaf(a0, sm_f[s], aa);
        }
    }
    float o = aa / ll;
    if (a.gate) o *= gmul;
    if (out) out[(size_t) r * kHeads * kHeadDim + c] = o;
    if (a.q8) {
        const float amax = warp_max(fabsf(o));
        const float sum = warp_sum(o);
        const float dq = bk::q8_1_finite(amax / 127.0f);
        Q81& b = reinterpret_cast<Q81*>(a.q8)[(size_t) r * (kHeads * kHeadDim / 32) + c / 32];
        b.qs[lane] = bk::q8_1_quant(o, dq, amax);
        if (lane == 0) b.ds = bk::q8_1_ds(dq, sum);
    }
}

}  // namespace
}  // namespace basalt::models::inkling2
