// src/models/mistral5/kernels/sdsa_attend.cuh - pipelined BF16 MMA attention stages (chunked decode and whole-row
// prompt) and parallel (head, row) merge stage (fp32 and bit-exact fused Q8_1) for Mistral 5 sparse MQA.
#pragma once

#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/q8_1_fm.cuh"
#include "basalt/models/mistral5/kernels.hpp"
#include "sdsa_tail_cache.cuh"
#include "kernels/cuda/fp4_cvt.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::mistral5 {
namespace {
namespace bk = ::basalt::kernels;

constexpr int kAttnThreads = 256;
constexpr int kAttnKeys = 32;
constexpr int kAttnChunk = 64;
constexpr int kAttnSlice = 128;           // rows a scratch holds
constexpr int kKvLd = kSdsaHeadDim + 8;   // bf16 a staged row: 528 B, so ldmatrix's 8 rows hit 32 banks
constexpr int kPLd = kAttnKeys + 8;
constexpr int kMaxCachedChunks = 64;

struct Part {
    float m, l;
};

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x2(uint32_t& r0, uint32_t& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x2_t(uint32_t& r0, uint32_t& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint2 e4m3x4_to_bf16x4(uint32_t c4) {
    uint32_t h0, h1;
    ::basalt::kernels::e4m3x4_f16x2(c4, h0, h1);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    return make_uint2(pack_bf16(f0.x, f0.y), pack_bf16(f1.x, f1.y));
}

// Each signed code c as the float 2^23 + (c + 128) (its biased byte under the exponent of 2^23), less 2^23 + 128: exact
// for all 256 codes, with no half conversions.
__device__ __forceinline__ uint2 int8x4_to_bf16x4(uint32_t c4) {
    const uint32_t u4 = c4 ^ 0x80808080u;
    constexpr float kBias = -(8388608.0f + 128.0f);   // -(2^23 + 128)
    const float f0 = __uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7650u)) + kBias;
    const float f1 = __uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7651u)) + kBias;
    const float f2 = __uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7652u)) + kBias;
    const float f3 = __uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7653u)) + kBias;
    return make_uint2(pack_bf16(f0, f1), pack_bf16(f2, f3));
}

template <KvFmt F>
__device__ __forceinline__ void unpack16_to_smem(uint4 raw, __nv_bfloat16* dst) {
    const uint2 p0 = F == KvFmt::Fp8 ? e4m3x4_to_bf16x4(raw.x) : int8x4_to_bf16x4(raw.x);
    const uint2 p1 = F == KvFmt::Fp8 ? e4m3x4_to_bf16x4(raw.y) : int8x4_to_bf16x4(raw.y);
    *reinterpret_cast<uint4*>(dst) = make_uint4(p0.x, p0.y, p1.x, p1.y);
    const uint2 p2 = F == KvFmt::Fp8 ? e4m3x4_to_bf16x4(raw.z) : int8x4_to_bf16x4(raw.z);
    const uint2 p3 = F == KvFmt::Fp8 ? e4m3x4_to_bf16x4(raw.w) : int8x4_to_bf16x4(raw.w);
    *reinterpret_cast<uint4*>(dst + 8) = make_uint4(p2.x, p2.y, p3.x, p3.y);
}

// Single K/V staging buffer plus unioned s/p keeps static block smem within half of the 48 KiB carveout for 2 blocks/SM
// (and shrinks for MAX_H == 8 so higher CTA residency fits).
template <int MAX_H = kSdsaMaxHeads>
struct AttnSmem {
    union {
        __nv_bfloat16 kv[kAttnKeys][kKvLd];
        float rotated[MAX_H][kSdsaHeadDim];
    };
    union {
        float s[2][MAX_H][kAttnKeys];
        __nv_bfloat16 p[2][MAX_H][kPLd];
    };
    float ks[2][kAttnKeys], vs[2][kAttnKeys];
    float m[MAX_H], l[MAX_H], alpha[MAX_H];
};
static_assert(sizeof(AttnSmem<kSdsaMaxHeads>) <= 22528, "AttnSmem<16> must fit 2 blocks per SM in 48 KiB static smem");
static_assert(sizeof(AttnSmem<8>) <= 20480, "AttnSmem<8> must fit 3+ blocks per SM on sm_120");

template <KvFmt F>
struct RawTile {
    uint4 a0, a1;
};
template <>
struct RawTile<KvFmt::Bf16> {
    uint4 a0, a0b, a1, a1b;
};

__device__ __forceinline__ uint4 load_u4_checked(const uint8_t* p, bool aligned16) {
    if (aligned16) return *reinterpret_cast<const uint4*>(p);
    const uint32_t* w = reinterpret_cast<const uint32_t*>(p);
    return make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ float4 load_f4_checked(const uint8_t* p, bool aligned16) {
    if (aligned16) return *reinterpret_cast<const float4*>(p);
    const float* f = reinterpret_cast<const float*>(p);
    return make_float4(f[0], f[1], f[2], f[3]);
}

// One warp per head. Same butterfly order as kv4_hadamard256, with the last three stages local to each lane.
__device__ __forceinline__ void rotate_head(const float* src, float (&v)[8], int lane) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float x = src[i * 32 + lane];
#pragma unroll
        for (int h = 1; h < 32; h *= 2) {
            const float b = __shfl_xor_sync(0xffffffffu, x, h);
            x = (lane & h) ? b - x : x + b;
        }
        v[i] = x;
    }
#pragma unroll
    for (int h = 1; h < 8; h *= 2) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i & h) continue;
            const float a = v[i], b = v[i + h];
            v[i] = a + b;
            v[i + h] = a - b;
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= 0.0625f;
}

__device__ __forceinline__ uint4 load_nvfp4(const uint8_t* row, int part, int e_off) {
    const auto* w = reinterpret_cast<const uint32_t*>(row + part * 128 + e_off / 2);
    return make_uint4(w[0], w[1], row[256 + part * 16 + e_off / 16], 0);
}

__device__ __forceinline__ void unpack_nvfp4(uint4 raw, __nv_bfloat16* dst) {
    const float s = bk::kv4_e4m3_value(raw.z) * 16384.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint8_t b = (uint8_t) ((i < 4 ? raw.x : raw.y) >> (8 * (i & 3)));
        reinterpret_cast<uint32_t*>(dst)[i] =
            pack_bf16(bk::kv4_e2m1_value14(b & 15) * s, bk::kv4_e2m1_value14(b >> 4) * s);
    }
}

__device__ void kv_store_nvfp4_stage(const float* k, const float* v, int64_t ld, const int32_t* pos,
                                     uint8_t* cache, int64_t cs, int32_t* tail_tags) {
    __shared__ float xs[kSdsaHeadDim];
    const int r = blockIdx.x, d = threadIdx.x;
    if (tail_tags && d == 0) kv_tail_invalidate(tail_tags, pos[r]);
    uint8_t* row = cache + (size_t) pos[r] * cs;
    for (int part = 0; part < 2; ++part) {
        const float y = bk::kv4_hadamard256((part ? v : k)[(size_t) r * ld + d], xs, d);
        const uint32_t sc = bk::kv4_group_scale(bk::kv4_amax16(y));
        const uint32_t code = bk::kv4_group_code(y, bk::kv4_e4m3_value(sc));
        const uint32_t next = __shfl_down_sync(0xffffffffu, code, 1);
        if (!(d & 1)) row[part * 128 + d / 2] = (uint8_t) (code | (next << 4));
        if (!(d & 15)) row[256 + part * 16 + d / 16] = (uint8_t) sc;
    }
}

struct ResolvedRow {
    const uint8_t* p = nullptr;
    bool a16 = true;
};

template <KvFmt F>
__device__ __forceinline__ RawTile<F> load_raw_part(ResolvedRow row0, ResolvedRow row1, int part, int e_off) {
    RawTile<F> r{};
    if constexpr (F == KvFmt::Bf16) {
        const size_t boff = (size_t) (part * kSdsaHeadDim + e_off) * 2;
        if (row0.p) {
            const uint8_t* p = row0.p + boff;
            r.a0 = load_u4_checked(p, row0.a16);
            r.a0b = load_u4_checked(p + 16, row0.a16);
        }
        if (row1.p) {
            const uint8_t* p = row1.p + boff;
            r.a1 = load_u4_checked(p, row1.a16);
            r.a1b = load_u4_checked(p + 16, row1.a16);
        }
    } else if constexpr (F == KvFmt::Nvfp4) {
        if (row0.p) r.a0 = load_nvfp4(row0.p, part, e_off);
        if (row1.p) r.a1 = load_nvfp4(row1.p, part, e_off);
    } else {
        const size_t boff = (size_t) (part * kSdsaHeadDim + e_off);
        if (row0.p) r.a0 = load_u4_checked(row0.p + boff, row0.a16);
        if (row1.p) r.a1 = load_u4_checked(row1.p + boff, row1.a16);
    }
    return r;
}

template <KvFmt F, int MAX_H>
__device__ __forceinline__ void store_raw_tile(const RawTile<F>& r, AttnSmem<MAX_H>& sm, int kk0, int kk1, int e_off) {
    if constexpr (F == KvFmt::Bf16) {
        *reinterpret_cast<uint4*>(&sm.kv[kk0][e_off]) = r.a0;
        *reinterpret_cast<uint4*>(&sm.kv[kk0][e_off + 8]) = r.a0b;
        *reinterpret_cast<uint4*>(&sm.kv[kk1][e_off]) = r.a1;
        *reinterpret_cast<uint4*>(&sm.kv[kk1][e_off + 8]) = r.a1b;
    } else if constexpr (F == KvFmt::Nvfp4) {
        unpack_nvfp4(r.a0, &sm.kv[kk0][e_off]);
        unpack_nvfp4(r.a1, &sm.kv[kk1][e_off]);
    } else {
        unpack16_to_smem<F>(r.a0, &sm.kv[kk0][e_off]);
        unpack16_to_smem<F>(r.a1, &sm.kv[kk1][e_off]);
    }
}

// Warps 0-3 take dims 0-127 (scale group 0), 4-7 dims 128-255; K and V global gathers overlap with PV and QK^T MMAs.
// WHOLE_ROW == false: chunk c of row r0 + blockIdx.y into parts/outs; WHOLE_ROW == true: all keys of row r0 + blockIdx.x
// normalised directly into out.
template <KvFmt F, bool WHOLE_ROW, int MAX_H = kSdsaMaxHeads>
__device__ void attend_tiles_body(const float* __restrict__ q, int64_t ld_q, const int32_t* __restrict__ pos,
                                  const int32_t* __restrict__ sel, int heads, int top_k, float scale,
                                  const uint8_t* __restrict__ cache, size_t rb, int chunks, Part* __restrict__ parts,
                                  float* __restrict__ outs, float* __restrict__ out, int r0, AttnSmem<MAX_H>& sm,
                                  KvTail tail = {}) {
    static_assert(MAX_H == 8 || MAX_H == kSdsaMaxHeads, "MAX_H must be 8 or kSdsaMaxHeads");
    const int rs = WHOLE_ROW ? (int) blockIdx.x : (int) blockIdx.y;
    const int r = r0 + rs;
    const int c = WHOLE_ROW ? 0 : (int) blockIdx.x;
    const int32_t n = pos[r] + 1;
    const int32_t nk = n > top_k ? top_k : n;
    const int32_t k0 = WHOLE_ROW ? 0 : c * kAttnChunk;
    if (k0 >= nk) return;
    const int32_t k1 = WHOLE_ROW ? nk : min(nk, k0 + kAttnChunk);
    const bool aligned16 = ((((uintptr_t) cache) | rb) & 15u) == 0u;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int grp = warp >> 2, wq = warp & 3;
    const int kk0 = tid >> 4, kk1 = kk0 + 16;
    const int e_off = (tid & 15) * 16;
    const bool use_sel = n > top_k;
    const int32_t* sel_r = sel + (size_t) r * top_k;

    auto key_at = [&](int32_t t_base, int kk) -> int32_t {
        return use_sel ? __ldg(sel_r + t_base + kk) : t_base + kk;
    };
    // The eight-head decode block shares each key across 16 lanes and the scale load. Resolve it once
    // before staging Q, keeping the tag probes out of the register-heavy MMA loop.
    constexpr bool share_rows = !WHOLE_ROW && MAX_H == 8;
    __shared__ const uint8_t* resolved[share_rows ? kAttnChunk : 1];
    if constexpr (share_rows) {
        if (tid < k1 - k0) {
            const int key = key_at(k0, tid);
            const uint8_t* hit = tail_row_ptr(tail, key, kv_row_bytes(F));
            resolved[tid] = key < 0 ? nullptr : (hit ? hit : cache + (size_t) key * rb);
        }
        __syncthreads();
    }
    auto load_scales = [&](int32_t t_base, int nt_cur) -> float4 {
        if (tid >= kAttnKeys || tid >= nt_cur) return make_float4(0.f, 0.f, 0.f, 0.f);
        if constexpr (F == KvFmt::Bf16 || F == KvFmt::Nvfp4) return make_float4(1.f, 1.f, 1.f, 1.f);
        if constexpr (share_rows) {
            const uint8_t* p = resolved[t_base - k0 + tid];
            return p ? load_f4_checked(p + 2 * kSdsaHeadDim, aligned16) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        const int32_t key = key_at(t_base, tid);
        const uint8_t* rp = tail.tags ? tail_row_ptr(tail, key, kv_row_bytes(F)) : nullptr;
        return load_f4_checked((rp ? rp : cache + (size_t) key * rb) + 2 * kSdsaHeadDim, rp ? true : aligned16);
    };

    constexpr int kQRegs = (MAX_H == 8) ? 2 : 4;
    uint32_t qa[8][kQRegs];
    if constexpr (F == KvFmt::Nvfp4) {
        for (int h = warp; h < heads; h += 8) {
            float v[8];
            rotate_head(q + (size_t) r * ld_q + h * kSdsaHeadDim, v, lane);
#pragma unroll
            for (int i = 0; i < 8; ++i) sm.rotated[h][32 * i + lane] = v[i];
        }
        __syncthreads();
    }
    {
        const float* qr = q + (size_t) r * ld_q;
        auto at = [&](int h, int d) {
            if (h >= heads) return 0.f;
            if constexpr (F == KvFmt::Nvfp4) return sm.rotated[h][d];
            return qr[(size_t) h * kSdsaHeadDim + d];
        };
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int d = grp * 128 + ks * 16 + 2 * t;
            qa[ks][0] = pack_bf16(at(g, d), at(g, d + 1));
            if constexpr (MAX_H == 8) {
                qa[ks][1] = pack_bf16(at(g, d + 8), at(g, d + 9));
            } else {
                qa[ks][1] = pack_bf16(at(g + 8, d), at(g + 8, d + 1));
                qa[ks][2] = pack_bf16(at(g, d + 8), at(g, d + 9));
                qa[ks][3] = pack_bf16(at(g + 8, d + 8), at(g + 8, d + 9));
            }
        }
    }
    if constexpr (F == KvFmt::Nvfp4) __syncthreads();
    if (tid < MAX_H) {
        sm.m[tid] = -INFINITY;
        sm.l[tid] = 0.f;
    }

    auto resolve_row = [&](int32_t base, int kk, int count) -> ResolvedRow {
        if (kk >= count) return {};
        if constexpr (share_rows) return {resolved[base - k0 + kk], aligned16};
        const int k = key_at(base, kk);
        if (k < 0) return {};
        if (!share_rows && tail.tags) {
            if (const uint8_t* hit = tail_row_ptr(tail, k, kv_row_bytes(F))) return {hit, true};
        }
        return {cache + (size_t) k * rb, aligned16};
    };

    int nt = min(kAttnKeys, k1 - k0);
    ResolvedRow rr0 = resolve_row(k0, kk0, nt);
    ResolvedRow rr1 = resolve_row(k0, kk1, nt);
    RawTile<F> rk = load_raw_part<F>(rr0, rr1, 0, e_off);
    float4 sc_reg = load_scales(k0, nt);

    constexpr int kORegs = (MAX_H == 8) ? 2 : 4;
    float o[4][kORegs] = {};
    for (int32_t t0 = k0; t0 < k1; t0 += kAttnKeys) {
        store_raw_tile<F, MAX_H>(rk, sm, kk0, kk1, e_off);
        if (tid < kAttnKeys) {
            sm.ks[0][tid] = sc_reg.x;
            sm.ks[1][tid] = sc_reg.y;
            sm.vs[0][tid] = sc_reg.z;
            sm.vs[1][tid] = sc_reg.w;
        }
        __syncthreads();

        // Issue V global loads into registers reusing rr0/rr1 so memory latency overlaps with QK^T MMA.
        const RawTile<F> rv = load_raw_part<F>(rr0, rr1, 1, e_off);

        {
            float acc[4] = {};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t b0, b1;
                ldsm_x2(b0, b1, &sm.kv[wq * 8 + (lane & 7)][grp * 128 + ks * 16 + ((lane >> 3) & 1) * 8]);
                if constexpr (MAX_H == 8) {
                    const uint32_t a4[4] = {qa[ks][0], 0u, qa[ks][1], 0u};
                    mma_bf16(acc, a4, b0, b1);
                } else {
                    mma_bf16(acc, qa[ks], b0, b1);
                }
            }
            const int kk = wq * 8 + 2 * t;
            sm.s[grp][g][kk] = acc[0] * sm.ks[grp][kk];
            sm.s[grp][g][kk + 1] = acc[1] * sm.ks[grp][kk + 1];
            if constexpr (MAX_H > 8) {
                sm.s[grp][g + 8][kk] = acc[2] * sm.ks[grp][kk];
                sm.s[grp][g + 8][kk + 1] = acc[3] * sm.ks[grp][kk + 1];
            }
        }
        __syncthreads();

        {
            const int h = tid >> 4, kp = (tid & 15) * 2;
            float sv[2] = {-INFINITY, -INFINITY}, mx = -INFINITY;
            if (h < MAX_H) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    sv[e] = h < heads && kp + e < nt ? (sm.s[0][h][kp + e] + sm.s[1][h][kp + e]) * scale : -INFINITY;
                    mx = fmaxf(mx, sv[e]);
                }
            }
            __syncthreads();   // sm.s is read by all threads before sm.p reuses its union storage
            if (h < MAX_H) {   // warp-uniform for both MAX_H == 8 (warps 0..3) and MAX_H == 16 (all warps)
#pragma unroll
                for (int o2 = 8; o2; o2 >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o2));
                const float mo = sm.m[h], mn = fmaxf(mo, mx);
                float ps = 0.f;
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float pv = sv[e] == -INFINITY ? 0.f : expf(sv[e] - mn);
                    ps += pv;
                    sm.p[0][h][kp + e] = __float2bfloat16_rn(pv * sm.vs[0][kp + e]);
                    sm.p[1][h][kp + e] = __float2bfloat16_rn(pv * sm.vs[1][kp + e]);
                }
#pragma unroll
                for (int o2 = 8; o2; o2 >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o2);
                __syncwarp();
                if ((tid & 15) == 0) {
                    const float a = mo == -INFINITY ? 0.f : expf(mo - mn);
                    sm.alpha[h] = a;
                    sm.l[h] = sm.l[h] * a + ps;
                    sm.m[h] = mn;
                }
            }
        }
        store_raw_tile<F, MAX_H>(rv, sm, kk0, kk1, e_off);
        __syncthreads();

        const int32_t t_next = t0 + kAttnKeys;
        const bool has_next = t_next < k1;
        if (has_next) {
            nt = min(kAttnKeys, k1 - t_next);
            rr0 = resolve_row(t_next, kk0, nt);
            rr1 = resolve_row(t_next, kk1, nt);
            rk = load_raw_part<F>(rr0, rr1, 0, e_off);
            sc_reg = load_scales(t_next, nt);
        }

        {
            const float a0 = sm.alpha[g];
            if constexpr (MAX_H > 8) {
                const float a1 = sm.alpha[g + 8];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    o[j][0] *= a0; o[j][1] *= a0; o[j][2] *= a1; o[j][3] *= a1;
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    o[j][0] *= a0; o[j][1] *= a0;
                }
            }
#pragma unroll
            for (int ks = 0; ks < kAttnKeys / 16; ++ks) {
                uint32_t pa[4];
                const int p_row = (MAX_H == 8) ? (lane & 7) : (lane & 15);
                ldsm_x4(pa, &sm.p[grp][p_row][ks * 16 + (lane >> 4) * 8]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t b0, b1;
                    ldsm_x2_t(b0, b1, &sm.kv[ks * 16 + (lane & 15)][grp * 128 + wq * 32 + j * 8]);
                    if constexpr (MAX_H == 8) {
                        float oc[4] = {o[j][0], o[j][1], 0.f, 0.f};
                        mma_bf16(oc, pa, b0, b1);
                        o[j][0] = oc[0];
                        o[j][1] = oc[1];
                    } else {
                        mma_bf16(o[j], pa, b0, b1);
                    }
                }
            }
        }
        if (has_next) __syncthreads();
    }

    if constexpr (WHOLE_ROW) {
        float* dst = out + (size_t) r * heads * kSdsaHeadDim;
        if constexpr (F == KvFmt::Nvfp4) {
            __syncthreads();
            dst = &sm.rotated[0][0];
        }
        const float l0 = sm.l[g];
        const float l1 = (MAX_H > 8 && g + 8 < kSdsaMaxHeads) ? sm.l[g + 8] : 1.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = grp * 128 + wq * 32 + j * 8 + 2 * t;
            if (g < heads)
                *reinterpret_cast<float2*>(dst + g * kSdsaHeadDim + d) =
                    make_float2(o[j][0] / l0, o[j][1] / l0);
            if constexpr (MAX_H > 8) {
                if (g + 8 < heads)
                    *reinterpret_cast<float2*>(dst + (g + 8) * kSdsaHeadDim + d) =
                        make_float2(o[j][2] / l1, o[j][3] / l1);
            }
        }
        if constexpr (F == KvFmt::Nvfp4) {
            __syncthreads();
            for (int h = warp; h < heads; h += 8) {
                float v[8];
                rotate_head(sm.rotated[h], v, lane);
#pragma unroll
                for (int i = 0; i < 8; ++i) out[((size_t) r * heads + h) * kSdsaHeadDim + 32 * i + lane] = v[i];
            }
        }
    } else {
        const size_t pi = ((size_t) rs * chunks + c) * kSdsaMaxHeads;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = grp * 128 + wq * 32 + j * 8 + 2 * t;
            if (g < heads) *reinterpret_cast<float2*>(outs + (pi + g) * kSdsaHeadDim + d) = make_float2(o[j][0], o[j][1]);
            if constexpr (MAX_H > 8) {
                if (g + 8 < heads)
                    *reinterpret_cast<float2*>(outs + (pi + g + 8) * kSdsaHeadDim + d) = make_float2(o[j][2], o[j][3]);
            }
        }
        if (tid < heads) parts[pi + tid] = {sm.m[tid], sm.l[tid]};
    }
}

template <KvFmt F, bool WHOLE_ROW, int MAX_H = kSdsaMaxHeads>
__device__ void attend_tiles_stage(const float* __restrict__ q, int64_t ld_q, const int32_t* __restrict__ pos,
                                   const int32_t* __restrict__ sel, int heads, int top_k, float scale,
                                   const uint8_t* __restrict__ cache, size_t rb, int chunks, Part* __restrict__ parts,
                                   float* __restrict__ outs, float* __restrict__ out, int r0, KvTail tail = {}) {
    __shared__ __align__(16) AttnSmem<MAX_H> sm;
    attend_tiles_body<F, WHOLE_ROW, MAX_H>(q, ld_q, pos, sel, heads, top_k, scale, cache, rb, chunks, parts, outs, out,
                                           r0, sm, tail);
}

// Block per (head, row), 256 threads (1 per head dim): computes per-head chunk weights once in smem, reduces coalesced,
// and writes fp32 (Q8 == false) or bit-exact Q8_1 blocks (Q8 == true, 1 warp = 32 values = 1 block).
template <bool Q8, bool Rotate>
__device__ void merge_stage(const int32_t* __restrict__ pos, int heads, int top_k, int chunks,
                            const Part* __restrict__ parts, const float* __restrict__ outs, float* __restrict__ out,
                            ::basalt::kernels::Q81Fm* __restrict__ out_q8, int r0) {
    const int h = (int) blockIdx.x, rs = (int) blockIdx.y, r = r0 + rs;
    const int d = (int) threadIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    const int64_t nk = n > top_k ? top_k : n;
    const int nc = (int) ((nk + kAttnChunk - 1) / kAttnChunk);
    __shared__ float s_a[kMaxCachedChunks];
    __shared__ float s_M, s_L;
    if (d == 0) {
        float M = -INFINITY;
        for (int c = 0; c < nc; ++c) M = fmaxf(M, parts[((size_t) rs * chunks + c) * kSdsaMaxHeads + h].m);
        float L = 0.f;
        for (int c = 0; c < nc; ++c) {
            const size_t pi = ((size_t) rs * chunks + c) * kSdsaMaxHeads + h;
            const float a = expf(parts[pi].m - M);
            if (c < kMaxCachedChunks) s_a[c] = a;
            L += parts[pi].l * a;
        }
        s_M = M;
        s_L = L;
    }
    __syncthreads();
    const float M = s_M, L = s_L;
    float O = 0.f;
    if (nc <= kMaxCachedChunks) {
        for (int c = 0; c < nc; ++c) {
            const size_t pi = ((size_t) rs * chunks + c) * kSdsaMaxHeads + h;
            O += outs[pi * kSdsaHeadDim + d] * s_a[c];
        }
    } else {
        for (int c = 0; c < nc; ++c) {
            const size_t pi = ((size_t) rs * chunks + c) * kSdsaMaxHeads + h;
            O += outs[pi * kSdsaHeadDim + d] * expf(parts[pi].m - M);
        }
    }
    float val = O / L;
    if constexpr (Rotate) {
        __shared__ float xs[kSdsaHeadDim];
        val = bk::kv4_hadamard256(val, xs, d);
    }
    if constexpr (Q8) {
        const size_t blk_idx = ((size_t) r * heads + h) * (kSdsaHeadDim / 32) + (size_t) (d >> 5);
        ::basalt::kernels::q8_1_store_fm(val, out_q8, blk_idx, d & 31);
    } else {
        out[((size_t) r * heads + h) * kSdsaHeadDim + d] = val;
    }
}

}  // namespace
}  // namespace basalt::models::mistral5
