// src/models/mistral5/kernels/sdsa_attend_tc.cuh - SM120 native m16n8k32 Tensor Core whole-row sparse attention
// (KvFmt::Int8 s8/u8 and KvFmt::Fp8 e4m3) using K32 K/V ping-pong cp.async.cg staging (~24 KiB SMEM, 4 CTAs/SM for H=8),
// V overlapped across both QK^T and softmax, 2-term residual Q and P splits (zero extra K/V reads or P max reductions),
// half-warp parallel softmax, and in-register 4x4 warp V transpose.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"
#include "../../../kernels/cuda/mx_mma.cuh"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace {

constexpr int kTcThreads = 256;
constexpr int kTcKeys = 32;
constexpr int kTcD = kSdsaHeadDim;   // 256
constexpr float kTcLog2e = 1.44269504088896340736f;
static_assert(kTcD == 256, "sdsa_attend_tc assumes head_dim == 256");

__device__ __forceinline__ uint32_t tc_smem_u32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }

__device__ __forceinline__ void tc_cp_async16(void* dst, const void* src, int src_bytes) {
    // Cache in L2 (.cg) rather than L1 (.ca) for non-contiguous gather loads.
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(tc_smem_u32(dst)), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void tc_cp_async4(void* dst, const void* src, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(tc_smem_u32(dst)), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void tc_cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void tc_cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }

__device__ __forceinline__ float tc_exp2(float x) {
    float r;
    asm volatile("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return r;
}
// A tile far below the running softmax maximum can still have a tiny nonzero weight. Bound the
// reciprocal so even 448 / amax is finite and multiplying a zero lane cannot produce a NaN.
constexpr float kTcMinAmax = 0x1p-119f;

__device__ __forceinline__ float tc_rcp(float x) {
    float r;
    asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ uint8_t tc_to_e4m3(float x) {
    return (uint8_t) __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float tc_from_e4m3(uint8_t c) {
    __nv_fp8_e4m3 v;
    v.__x = c;
    return (float) v;
}

template <int WIDTH>
__device__ __forceinline__ float tc_red_max(float v) {
#pragma unroll
    for (int o = WIDTH / 2; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
template <int WIDTH>
__device__ __forceinline__ float tc_red_sum(float v) {
#pragma unroll
    for (int o = WIDTH / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ void tc_mma_s8(int32_t (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void tc_mma_u8s8(int32_t (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__device__ __forceinline__ void tc_mma_e4m3(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ void tc_mma_e4m3(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void tc_mma_e4m3(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    basalt::kernels::mxmma::mma_e4m3_f32(c, a, b0, b1);
}
#endif

// 16-byte-chunk XOR swizzle keeps cp.async.16 aligned and eliminates bank conflicts on QK^T LDS.U32 loads.
__device__ __forceinline__ int tc_swz(int k, int col) { return col ^ ((k & 7) << 4); }
__device__ __forceinline__ int tc_swz_q(int h, int col) { return col ^ ((h & 7) << 4); }

// 4x4 byte transpose across 4 lanes sharing t (r = g & 3 = (lane >> 2) & 3) in 2 SHFL + 2 PRMT.
__device__ __forceinline__ uint32_t tc_transpose_4x4_b8(uint32_t x, int r) {
    const uint32_t p = __shfl_xor_sync(0xffffffffu, x, 4);
    const uint32_t a = __byte_perm(x, p, (r & 1) ? 0x3715u : 0x6240u);
    const uint32_t q = __shfl_xor_sync(0xffffffffu, a, 8);
    return __byte_perm(a, q, (r & 2) ? 0x3276u : 0x5410u);
}

// K/V ping-pong + resident Q SMEM layout:
// 24,352 B (MAX_H=8 -> 4 CTAs/SM in 100 KiB!) / 31,808 B (MAX_H=16 -> 3 CTAs/SM in 100 KiB!).
template <int MAX_H>
struct AttnTcSmem {
    alignas(16) uint8_t k[kTcKeys][kTcD];
    alignas(16) uint8_t v[kTcKeys][kTcD];
    alignas(16) float sc[kTcKeys][4];
    alignas(16) uint8_t q_hi[2][MAX_H][128];
    alignas(16) uint8_t q_lo[2][MAX_H][128];
    alignas(16) float s[2][MAX_H][kTcKeys];
    alignas(16) uint8_t p_hi[2][MAX_H][kTcKeys];
    alignas(16) uint8_t p_lo[2][MAX_H][kTcKeys];
    float qs_hi[2][MAX_H], qs_lo[2][MAX_H];
    float p_scale[2][MAX_H];
    float m[MAX_H], l[MAX_H], alpha[MAX_H];
};
static_assert(sizeof(AttnTcSmem<8>) <= 24576, "AttnTcSmem<8> must fit 4 CTAs/SM in 100 KiB");
static_assert(sizeof(AttnTcSmem<kSdsaMaxHeads>) <= 32768, "AttnTcSmem<16> must fit 3 CTAs/SM in 100 KiB");

template <KvFmt F>
__device__ __forceinline__ void tc_quant_q4(float4 v, float inv, uint32_t& packed, float4& deq, float qsc) {
    if constexpr (F == KvFmt::Int8) {
        const float q0 = fmaxf(-127.f, fminf(127.f, rintf(v.x * inv)));
        const float q1 = fmaxf(-127.f, fminf(127.f, rintf(v.y * inv)));
        const float q2 = fmaxf(-127.f, fminf(127.f, rintf(v.z * inv)));
        const float q3 = fmaxf(-127.f, fminf(127.f, rintf(v.w * inv)));
        deq = make_float4(q0 * qsc, q1 * qsc, q2 * qsc, q3 * qsc);
        packed = (uint32_t) (uint8_t) (int8_t) q0 | ((uint32_t) (uint8_t) (int8_t) q1 << 8) |
                 ((uint32_t) (uint8_t) (int8_t) q2 << 16) | ((uint32_t) (uint8_t) (int8_t) q3 << 24);
    } else {
        const uint8_t c0 = tc_to_e4m3(v.x * inv), c1 = tc_to_e4m3(v.y * inv);
        const uint8_t c2 = tc_to_e4m3(v.z * inv), c3 = tc_to_e4m3(v.w * inv);
        deq = make_float4(tc_from_e4m3(c0) * qsc, tc_from_e4m3(c1) * qsc,
                          tc_from_e4m3(c2) * qsc, tc_from_e4m3(c3) * qsc);
        packed = (uint32_t) c0 | ((uint32_t) c1 << 8) | ((uint32_t) c2 << 16) | ((uint32_t) c3 << 24);
    }
}

// On Ada the FP8 product already widens K to half. Store four scaled half
// queries in the two existing words, avoiding a second FP8 rounding and MMA.
template <KvFmt F>
__device__ __forceinline__ void tc_pack_query(float4 v, uint32_t& hi, uint32_t& lo, float& scale_hi,
                                               float& scale_lo, float scale_log2, int lane) {
    const float amax = tc_red_max<32>(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    if constexpr (BASALT_CUDA_CC == 89 && F == KvFmt::Fp8) {
        const float inv = 1.f / fmaxf(amax, kTcMinAmax);
        hi = __half_as_ushort(__float2half_rn(v.x * inv)) | (uint32_t(__half_as_ushort(__float2half_rn(v.y * inv))) << 16);
        lo = __half_as_ushort(__float2half_rn(v.z * inv)) | (uint32_t(__half_as_ushort(__float2half_rn(v.w * inv))) << 16);
        if (lane == 0) {
            scale_hi = amax * scale_log2;
            scale_lo = 0.f;
        }
    } else {
        constexpr float kQMax = F == KvFmt::Int8 ? 127.f : 448.f;
        float4 dq, unused;
        const float qs0 = amax / kQMax;
        tc_quant_q4<F>(v, kQMax / fmaxf(amax, kTcMinAmax), hi, dq, qs0);
        const float4 rem = make_float4(v.x - dq.x, v.y - dq.y, v.z - dq.z, v.w - dq.w);
        const float a1 = fmaxf(fmaxf(fabsf(rem.x), fabsf(rem.y)), fmaxf(fabsf(rem.z), fabsf(rem.w)));
        const float amax1 = tc_red_max<32>(a1);
        const float qs1 = amax1 / kQMax;
        tc_quant_q4<F>(rem, kQMax / fmaxf(amax1, kTcMinAmax), lo, unused, qs1);
        if (lane == 0) {
            scale_hi = qs0 * scale_log2;
            scale_lo = qs1 * scale_log2;
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void tc_query_product(float (&hi)[4], float (&lo)[4], const uint32_t (&a)[4],
                                                 const uint32_t (&b)[4], uint32_t k0, uint32_t k1) {
    if constexpr (BASALT_CUDA_CC == 89) {
        using namespace basalt::kernels::mxmma;
        const uint32_t q0[4] = {a[0], a[1], b[0], b[1]}, q1[4] = {a[2], a[3], b[2], b[3]};
        mma_f16_k16(hi, q0, e4m3x2_half2(k0), e4m3x2_half2(k0 >> 16), hi);
        mma_f16_k16(hi, q1, e4m3x2_half2(k1), e4m3x2_half2(k1 >> 16), hi);
    } else {
        tc_mma_e4m3(hi, a, k0, k1);
        tc_mma_e4m3(lo, b, k0, k1);
    }
}
#endif

template <KvFmt F>
__device__ __forceinline__ void tc_quant_p1(float w, float inv, uint8_t& c_hi, uint8_t& c_lo) {
    const float wf = w * inv;
    if constexpr (F == KvFmt::Int8) {
        // Uniform u8 residual satisfies |wf - rintf(wf)| <= 0.5 -> scaled by 254 fits [-127, 127] with zero extra max.
        const float pf = fmaxf(0.f, fminf(255.f, rintf(wf)));
        const float pl = fmaxf(-127.f, fminf(127.f, rintf((wf - pf) * 254.0f)));
        c_hi = (uint8_t) pf;
        c_lo = (uint8_t) (int8_t) pl;
    } else {
        // E4M3 residual on [0, 448] satisfies |wf - pf| <= 16 -> scaled by exact pow2 16 fits [-256, 256].
        const uint8_t ch = tc_to_e4m3(wf);
        c_hi = ch;
        c_lo = tc_to_e4m3((wf - tc_from_e4m3(ch)) * 16.0f);
    }
}

template <int PART, bool ALIGNED16>
__device__ __forceinline__ void tc_issue_part(uint8_t (*dst)[kTcD], float (*sc)[4], const uint8_t* __restrict__ cache,
                                              size_t rb, const int32_t* __restrict__ sel_r, int32_t t_base, int nt,
                                              int tid, bool use_sel) {
    const int k0 = tid >> 4;
    const int k1 = k0 + 16;
    const int col = (tid & 15) * 16;
    const bool v0 = k0 < nt;
    const bool v1 = k1 < nt;
    const int32_t idx0 = v0 ? (use_sel ? __ldg(sel_r + t_base + k0) : (t_base + k0)) : 0;
    const int32_t idx1 = v1 ? (use_sel ? __ldg(sel_r + t_base + k1) : (t_base + k1)) : 0;
    const uint8_t* row0 = cache + (size_t) idx0 * rb + PART * kTcD;
    const uint8_t* row1 = cache + (size_t) idx1 * rb + PART * kTcD;
    const int sc0 = tc_swz(k0, col);
    const int sc1 = tc_swz(k1, col);
    if constexpr (ALIGNED16) {
        tc_cp_async16(&dst[k0][sc0], row0 + col, v0 ? 16 : 0);
        tc_cp_async16(&dst[k1][sc1], row1 + col, v1 ? 16 : 0);
        if constexpr (PART == 0) {
            if (tid < kTcKeys) {
                const bool vs = tid < nt;
                const int32_t idxs = vs ? (use_sel ? __ldg(sel_r + t_base + tid) : (t_base + tid)) : 0;
                tc_cp_async16(&sc[tid][0], cache + (size_t) idxs * rb + 2 * kTcD, vs ? 16 : 0);
            }
        }
    } else {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            tc_cp_async4(&dst[k0][sc0 + 4 * w], row0 + col + 4 * w, v0 ? 4 : 0);
            tc_cp_async4(&dst[k1][sc1 + 4 * w], row1 + col + 4 * w, v1 ? 4 : 0);
        }
        if constexpr (PART == 0) {
            if (tid < kTcKeys) {
                const bool vs = tid < nt;
                const int32_t idxs = vs ? (use_sel ? __ldg(sel_r + t_base + tid) : (t_base + tid)) : 0;
                const uint8_t* sp = cache + (size_t) idxs * rb + 2 * kTcD;
#pragma unroll
                for (int w = 0; w < 4; ++w) tc_cp_async4(&sc[tid][w], sp + 4 * w, vs ? 4 : 0);
            }
        }
    }
    tc_cp_async_commit();
}

template <KvFmt F, int MAX_H, bool ALIGNED16>
__device__ void attend_rows_tc_impl(const float* __restrict__ qr, int heads, float scale,
                                    const uint8_t* __restrict__ cache, size_t rb, const int32_t* __restrict__ sel_r,
                                    int32_t nk, float* __restrict__ out, int r, AttnTcSmem<MAX_H>& sm, bool use_sel) {
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int grp = warp >> 2, wq = warp & 3;

    // Prefetch tile 0 K + scales immediately so L2 latency overlaps Q quantization.
    tc_issue_part<0, ALIGNED16>(sm.k, sm.sc, cache, rb, sel_r, 0, min(kTcKeys, nk), tid, use_sel);

    // Pack Q into two words per (head, 128-half) directly into resident sm.q_hi/q_lo.
    // Keeping Q in SMEM frees 16-32 registers per thread so 3-4 CTAs/SM fit with zero spills.
    const float scale_log2 = scale * kTcLog2e;
#pragma unroll
    for (int hi = 0; hi < MAX_H / 8; ++hi) {
        const int h = warp + hi * 8;
#pragma unroll
        for (int gp = 0; gp < 2; ++gp) {
            uint32_t p_hi = 0u, p_lo = 0u;
            if (h < heads) {
                const float4 v = *reinterpret_cast<const float4*>(qr + (size_t) h * kTcD + gp * 128 + lane * 4);
                tc_pack_query<F>(v, p_hi, p_lo, sm.qs_hi[gp][h], sm.qs_lo[gp][h], scale_log2, lane);
            } else if (lane == 0) {
                sm.qs_hi[gp][h] = 0.f;
                sm.qs_lo[gp][h] = 0.f;
            }
            const int qoff = tc_swz_q(h, lane * 4);
            *reinterpret_cast<uint32_t*>(&sm.q_hi[gp][h][qoff]) = p_hi;
            *reinterpret_cast<uint32_t*>(&sm.q_lo[gp][h][qoff]) = p_lo;
        }
    }
    if (tid < MAX_H) {
        sm.m[tid] = -INFINITY;
        sm.l[tid] = 0.f;
    }

    constexpr int kQRegs = (MAX_H == 8) ? 2 : 4;
    float o[4][kQRegs] = {};
    constexpr float kPMax = (F == KvFmt::Int8) ? 255.0f : 448.0f;
    constexpr float kInvPMax = 1.0f / kPMax;
    constexpr float kPLoScale = (F == KvFmt::Int8) ? (1.0f / 254.0f) : (1.0f / 16.0f);

    for (int32_t t0 = 0; t0 < nk; t0 += kTcKeys) {
        tc_cp_async_wait_all();
        __syncthreads();   // K[t0] + sc[t0] ready; Q ready (iter 0); prev PV done reading sm.v/p/alpha/p_scale

        const int nt_cur = min(kTcKeys, nk - t0);
        tc_issue_part<1, ALIGNED16>(sm.v, sm.sc, cache, rb, sel_r, t0, nt_cur, tid, use_sel);

        // QK^T: 4 m16n8k32 steps over grp's 128 dims (Q_hi + Q_lo streamed from SMEM, sharing each K load).
        {
            const int kb = wq * 8 + g;
            const int kk = wq * 8 + 2 * t;
            const float ks_0 = sm.sc[kk][grp];
            const float ks_1 = sm.sc[kk + 1][grp];
            const float qs_hi0 = sm.qs_hi[grp][g];
            const float qs_lo0 = sm.qs_lo[grp][g];
            const float qs_hi1 = (MAX_H > 8) ? sm.qs_hi[grp][g + 8] : 0.f;
            const float qs_lo1 = (MAX_H > 8) ? sm.qs_lo[grp][g + 8] : 0.f;
            if constexpr (F == KvFmt::Int8) {
                int32_t acc_hi[4] = {}, acc_lo[4] = {};
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int c0 = ks * 32 + 4 * t;
                    const int d0 = grp * 128 + c0;
                    const int q0 = tc_swz_q(g, c0);
                    const int q1 = tc_swz_q(g, c0 + 16);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.k[kb][tc_swz(kb, d0)]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.k[kb][tc_swz(kb, d0 + 16)]);
                    const uint32_t ah[4] = {
                        *reinterpret_cast<const uint32_t*>(&sm.q_hi[grp][g][q0]),
                        (MAX_H > 8) ? *reinterpret_cast<const uint32_t*>(&sm.q_hi[grp][g + 8][q0]) : 0u,
                        *reinterpret_cast<const uint32_t*>(&sm.q_hi[grp][g][q1]),
                        (MAX_H > 8) ? *reinterpret_cast<const uint32_t*>(&sm.q_hi[grp][g + 8][q1]) : 0u,
                    };
                    const uint32_t al[4] = {
                        *reinterpret_cast<const uint32_t*>(&sm.q_lo[grp][g][q0]),
                        (MAX_H > 8) ? *reinterpret_cast<const uint32_t*>(&sm.q_lo[grp][g + 8][q0]) : 0u,
                        *reinterpret_cast<const uint32_t*>(&sm.q_lo[grp][g][q1]),
                        (MAX_H > 8) ? *reinterpret_cast<const uint32_t*>(&sm.q_lo[grp][g + 8][q1]) : 0u,
                    };
                    tc_mma_s8(acc_hi, ah, b0, b1);
                    tc_mma_s8(acc_lo, al, b0, b1);
                }
                sm.s[grp][g][kk] = ((float) acc_hi[0] * qs_hi0 + (float) acc_lo[0] * qs_lo0) * ks_0;
                sm.s[grp][g][kk + 1] = ((float) acc_hi[1] * qs_hi0 + (float) acc_lo[1] * qs_lo0) * ks_1;
                if constexpr (MAX_H > 8) {
                    sm.s[grp][g + 8][kk] = ((float) acc_hi[2] * qs_hi1 + (float) acc_lo[2] * qs_lo1) * ks_0;
                    sm.s[grp][g + 8][kk + 1] = ((float) acc_hi[3] * qs_hi1 + (float) acc_lo[3] * qs_lo1) * ks_1;
                }
            } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                float acc_hi[4] = {}, acc_lo[4] = {};
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int c0 = ks * 32 + 4 * t;
                    const int d0 = grp * 128 + c0;
                    const int q0 = tc_swz_q(g, c0);
                    const int q1 = tc_swz_q(g, c0 + 16);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.k[kb][tc_swz(kb, d0)]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.k[kb][tc_swz(kb, d0 + 16)]);
                    const uint32_t ah[4] = {
                        *reinterpret_cast<const uint32_t*>(&sm.q_hi[grp][g][q0]),
                        (MAX_H > 8) ? *reinterpret_cast<const uint32_t*>(&sm.q_hi[grp][g + 8][q0]) : 0u,
                        *reinterpret_cast<const uint32_t*>(&sm.q_hi[grp][g][q1]),
                        (MAX_H > 8) ? *reinterpret_cast<const uint32_t*>(&sm.q_hi[grp][g + 8][q1]) : 0u,
                    };
                    const uint32_t al[4] = {
                        *reinterpret_cast<const uint32_t*>(&sm.q_lo[grp][g][q0]),
                        (MAX_H > 8) ? *reinterpret_cast<const uint32_t*>(&sm.q_lo[grp][g + 8][q0]) : 0u,
                        *reinterpret_cast<const uint32_t*>(&sm.q_lo[grp][g][q1]),
                        (MAX_H > 8) ? *reinterpret_cast<const uint32_t*>(&sm.q_lo[grp][g + 8][q1]) : 0u,
                    };
                    tc_query_product(acc_hi, acc_lo, ah, al, b0, b1);
                }
                sm.s[grp][g][kk] = (acc_hi[0] * qs_hi0 + acc_lo[0] * qs_lo0) * ks_0;
                sm.s[grp][g][kk + 1] = (acc_hi[1] * qs_hi0 + acc_lo[1] * qs_lo0) * ks_1;
                if constexpr (MAX_H > 8) {
                    sm.s[grp][g + 8][kk] = (acc_hi[2] * qs_hi1 + acc_lo[2] * qs_lo1) * ks_0;
                    sm.s[grp][g + 8][kk + 1] = (acc_hi[3] * qs_hi1 + acc_lo[3] * qs_lo1) * ks_1;
                }
#endif
            }
        }
        __syncthreads();   // sm.s ready; all warps done reading sm.k (V[t0] still in flight)

        // Half-warp parallel online softmax (16 thr/head, 2 keys/lane): overlaps V[t0] cp.async.
        {
            const int sm_h = tid >> 4;
            const int sm_kp = (tid & 15) * 2;
            if (sm_h < MAX_H) {
                const float2 s0 = *reinterpret_cast<const float2*>(&sm.s[0][sm_h][sm_kp]);
                const float2 s1 = *reinterpret_cast<const float2*>(&sm.s[1][sm_h][sm_kp]);
                const bool live = sm_h < heads;
                const float sv0 = (live && sm_kp < nt_cur) ? (s0.x + s1.x) : -INFINITY;
                const float sv1 = (live && sm_kp + 1 < nt_cur) ? (s0.y + s1.y) : -INFINITY;
                const float mx = tc_red_max<16>(fmaxf(sv0, sv1));
                const float mo = sm.m[sm_h];
                const float mn = fmaxf(mo, mx);
                const float pv0 = (sv0 == -INFINITY) ? 0.f : tc_exp2(sv0 - mn);
                const float pv1 = (sv1 == -INFINITY) ? 0.f : tc_exp2(sv1 - mn);
                const float ps = tc_red_sum<16>(pv0 + pv1);
                const float w00 = pv0 * sm.sc[sm_kp][2];
                const float w01 = pv1 * sm.sc[sm_kp + 1][2];
                const float w10 = pv0 * sm.sc[sm_kp][3];
                const float w11 = pv1 * sm.sc[sm_kp + 1][3];
                const float pm0 = tc_red_max<16>(fmaxf(fabsf(w00), fabsf(w01)));
                const float pm1 = tc_red_max<16>(fmaxf(fabsf(w10), fabsf(w11)));
                const float inv0 = kPMax * tc_rcp(fmaxf(pm0, kTcMinAmax));
                const float inv1 = kPMax * tc_rcp(fmaxf(pm1, kTcMinAmax));
                uint8_t h00, l00, h01, l01, h10, l10, h11, l11;
                tc_quant_p1<F>(w00, inv0, h00, l00);
                tc_quant_p1<F>(w01, inv0, h01, l01);
                tc_quant_p1<F>(w10, inv1, h10, l10);
                tc_quant_p1<F>(w11, inv1, h11, l11);
                *reinterpret_cast<uint16_t*>(&sm.p_hi[0][sm_h][sm_kp]) = (uint16_t) h00 | ((uint16_t) h01 << 8);
                *reinterpret_cast<uint16_t*>(&sm.p_lo[0][sm_h][sm_kp]) = (uint16_t) l00 | ((uint16_t) l01 << 8);
                *reinterpret_cast<uint16_t*>(&sm.p_hi[1][sm_h][sm_kp]) = (uint16_t) h10 | ((uint16_t) h11 << 8);
                *reinterpret_cast<uint16_t*>(&sm.p_lo[1][sm_h][sm_kp]) = (uint16_t) l10 | ((uint16_t) l11 << 8);
                if ((tid & 15) == 0) {
                    const float a = (mo == -INFINITY) ? 0.f : tc_exp2(mo - mn);
                    sm.alpha[sm_h] = a;
                    sm.l[sm_h] = sm.l[sm_h] * a + ps;
                    sm.m[sm_h] = mn;
                    sm.p_scale[0][sm_h] = pm0 * kInvPMax;
                    sm.p_scale[1][sm_h] = pm1 * kInvPMax;
                }
            }
        }
        tc_cp_async_wait_all();
        __syncthreads();   // V[t0] and sm.p/alpha/p_scale ready; all warps done reading sm.sc

        const int32_t t_next = t0 + kTcKeys;
        if (t_next < nk) {
            tc_issue_part<0, ALIGNED16>(sm.k, sm.sc, cache, rb, sel_r, t_next, min(kTcKeys, nk - t_next), tid, use_sel);
        }

        // PV: 4 m16n8k32 N-tiles (32 dims) per warp, K[t0+32] + sc[t0+32] in flight.
        {
            const int r4 = g & 3;
            const int g4 = g & 4;
            const float a0 = sm.alpha[g];
            const float ps0 = sm.p_scale[grp][g];
            const float a1 = (MAX_H > 8) ? sm.alpha[g + 8] : 0.f;
            const float ps1 = (MAX_H > 8) ? sm.p_scale[grp][g + 8] : 0.f;
            const uint32_t ph[4] = {
                *reinterpret_cast<const uint32_t*>(&sm.p_hi[grp][g][4 * t]),
                (MAX_H > 8) ? *reinterpret_cast<const uint32_t*>(&sm.p_hi[grp][g + 8][4 * t]) : 0u,
                *reinterpret_cast<const uint32_t*>(&sm.p_hi[grp][g][16 + 4 * t]),
                (MAX_H > 8) ? *reinterpret_cast<const uint32_t*>(&sm.p_hi[grp][g + 8][16 + 4 * t]) : 0u,
            };
            const uint32_t pl[4] = {
                *reinterpret_cast<const uint32_t*>(&sm.p_lo[grp][g][4 * t]),
                (MAX_H > 8) ? *reinterpret_cast<const uint32_t*>(&sm.p_lo[grp][g + 8][4 * t]) : 0u,
                *reinterpret_cast<const uint32_t*>(&sm.p_lo[grp][g][16 + 4 * t]),
                (MAX_H > 8) ? *reinterpret_cast<const uint32_t*>(&sm.p_lo[grp][g + 8][16 + 4 * t]) : 0u,
            };
            const int kv0 = 4 * t + r4;
            const int kv1 = 16 + kv0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                o[j][0] *= a0;
                o[j][1] *= a0;
                if constexpr (MAX_H > 8) {
                    o[j][2] *= a1;
                    o[j][3] *= a1;
                }
                const int dcol = grp * 128 + wq * 32 + j * 8 + g4;
                const uint32_t b0 =
                    tc_transpose_4x4_b8(*reinterpret_cast<const uint32_t*>(&sm.v[kv0][tc_swz(kv0, dcol)]), r4);
                const uint32_t b1 =
                    tc_transpose_4x4_b8(*reinterpret_cast<const uint32_t*>(&sm.v[kv1][tc_swz(kv1, dcol)]), r4);
                if constexpr (F == KvFmt::Int8) {
                    int32_t acc_hi[4] = {}, acc_lo[4] = {};
                    tc_mma_u8s8(acc_hi, ph, b0, b1);
                    tc_mma_s8(acc_lo, pl, b0, b1);
                    o[j][0] += ((float) acc_hi[0] + (float) acc_lo[0] * kPLoScale) * ps0;
                    o[j][1] += ((float) acc_hi[1] + (float) acc_lo[1] * kPLoScale) * ps0;
                    if constexpr (MAX_H > 8) {
                        o[j][2] += ((float) acc_hi[2] + (float) acc_lo[2] * kPLoScale) * ps1;
                        o[j][3] += ((float) acc_hi[3] + (float) acc_lo[3] * kPLoScale) * ps1;
                    }
                } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    float acc_hi[4] = {}, acc_lo[4] = {};
                    tc_mma_e4m3(acc_hi, ph, b0, b1);
                    tc_mma_e4m3(acc_lo, pl, b0, b1);
                    o[j][0] += (acc_hi[0] + acc_lo[0] * kPLoScale) * ps0;
                    o[j][1] += (acc_hi[1] + acc_lo[1] * kPLoScale) * ps0;
                    if constexpr (MAX_H > 8) {
                        o[j][2] += (acc_hi[2] + acc_lo[2] * kPLoScale) * ps1;
                        o[j][3] += (acc_hi[3] + acc_lo[3] * kPLoScale) * ps1;
                    }
#endif
                }
            }
        }
    }

    float* out_r = out + (size_t) r * heads * kTcD;
    const float inv_l0 = 1.0f / sm.l[g];
    const float inv_l1 = (MAX_H > 8 && g + 8 < heads) ? (1.0f / sm.l[g + 8]) : 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = grp * 128 + wq * 32 + j * 8 + 2 * t;
        if (g < heads)
            *reinterpret_cast<float2*>(out_r + (size_t) g * kTcD + d) =
                make_float2(o[j][0] * inv_l0, o[j][1] * inv_l0);
        if constexpr (MAX_H > 8) {
            if (g + 8 < heads)
                *reinterpret_cast<float2*>(out_r + (size_t) (g + 8) * kTcD + d) =
                    make_float2(o[j][2] * inv_l1, o[j][3] * inv_l1);
        }
    }
}

template <KvFmt F, int MAX_H, bool ALIGNED16 = true>
__device__ void attend_rows_tc_stage(const float* __restrict__ q, int64_t ld_q, const int32_t* __restrict__ pos,
                                     const int32_t* __restrict__ sel, int heads, int top_k, float scale,
                                     const uint8_t* __restrict__ cache, size_t rb, float* __restrict__ out, int r0,
                                     AttnTcSmem<MAX_H>& sm) {
    const int r = r0 + (int) blockIdx.x;
    const int32_t n = pos[r] + 1;
    const int32_t nk = n > top_k ? top_k : n;
    if (nk <= 0) return;
    const float* qr = q + (size_t) r * ld_q;
    const int32_t* sel_r = sel + (size_t) r * top_k;
    attend_rows_tc_impl<F, MAX_H, ALIGNED16>(qr, heads, scale, cache, rb, sel_r, nk, out, r, sm, n > top_k);
}

// Fast-path for TP=2 Mistral 5 (heads == 8, 16B-aligned cache, n > top_k): recomputes lane masks per phase to hit
// REG:64, STACK:0, LOCAL:0 at 4 CTAs/SM in 24,352 B SMEM (vs 3 CTAs/SM in the general kernel).
template <KvFmt F>
__device__ void attend_rows_tc_h8_sel_stage(const float* __restrict__ q, int64_t ld_q, const int32_t* __restrict__ pos,
                                            const int32_t* __restrict__ sel, int top_k, float scale,
                                            const uint8_t* __restrict__ cache, size_t rb, float* __restrict__ out,
                                            AttnTcSmem<8>& sm) {
    const int32_t n = pos[blockIdx.x] + 1;
    if (n <= top_k || top_k <= kAttnChunk) return;
    const int tid = (int) threadIdx.x;
    tc_issue_part<0, true>(sm.k, sm.sc, cache, rb, sel + (size_t) blockIdx.x * top_k, 0, min(kTcKeys, top_k), tid,
                           true);
    {
        const int warp = tid >> 5, lane = tid & 31;
        const float* qr = q + (size_t) blockIdx.x * ld_q;
        const float scale_log2 = scale * kTcLog2e;
#pragma unroll
        for (int gp = 0; gp < 2; ++gp) {
            const float4 v = *reinterpret_cast<const float4*>(qr + (size_t) warp * kTcD + gp * 128 + lane * 4);
            uint32_t p_hi, p_lo;
            tc_pack_query<F>(v, p_hi, p_lo, sm.qs_hi[gp][warp], sm.qs_lo[gp][warp], scale_log2, lane);
            const int qoff = tc_swz_q(warp, lane * 4);
            *reinterpret_cast<uint32_t*>(&sm.q_hi[gp][warp][qoff]) = p_hi;
            *reinterpret_cast<uint32_t*>(&sm.q_lo[gp][warp][qoff]) = p_lo;
        }
    }
    if (tid < 8) {
        sm.m[tid] = -INFINITY;
        sm.l[tid] = 0.f;
    }
    float o[4][2] = {};
    constexpr float kPMax = (F == KvFmt::Int8) ? 255.0f : 448.0f;
    constexpr float kInvPMax = 1.0f / kPMax;
    constexpr float kPLoScale = (F == KvFmt::Int8) ? (1.0f / 254.0f) : (1.0f / 16.0f);

    for (int32_t t0 = 0; t0 < top_k; t0 += kTcKeys) {
        tc_cp_async_wait_all();
        __syncthreads();
        const int nt_cur = min(kTcKeys, top_k - t0);
        tc_issue_part<1, true>(sm.v, sm.sc, cache, rb, sel + (size_t) blockIdx.x * top_k, t0, nt_cur, tid, true);
        {
            const int grp = tid >> 7, wq = (tid >> 5) & 3, g = (tid >> 2) & 7, t = tid & 3;
            const int kb = wq * 8 + g, kk = wq * 8 + 2 * t;
            const float ks_0 = sm.sc[kk][grp], ks_1 = sm.sc[kk + 1][grp];
            const float qs_hi0 = sm.qs_hi[grp][g], qs_lo0 = sm.qs_lo[grp][g];
            if constexpr (F == KvFmt::Int8) {
                int32_t acc_hi[4] = {}, acc_lo[4] = {};
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int c0 = ks * 32 + 4 * t, d0 = grp * 128 + c0;
                    const int q0 = tc_swz_q(g, c0), q1 = tc_swz_q(g, c0 + 16);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.k[kb][tc_swz(kb, d0)]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.k[kb][tc_swz(kb, d0 + 16)]);
                    const uint32_t ah[4] = {*reinterpret_cast<const uint32_t*>(&sm.q_hi[grp][g][q0]), 0u,
                                            *reinterpret_cast<const uint32_t*>(&sm.q_hi[grp][g][q1]), 0u};
                    const uint32_t al[4] = {*reinterpret_cast<const uint32_t*>(&sm.q_lo[grp][g][q0]), 0u,
                                            *reinterpret_cast<const uint32_t*>(&sm.q_lo[grp][g][q1]), 0u};
                    tc_mma_s8(acc_hi, ah, b0, b1);
                    tc_mma_s8(acc_lo, al, b0, b1);
                }
                sm.s[grp][g][kk] = ((float) acc_hi[0] * qs_hi0 + (float) acc_lo[0] * qs_lo0) * ks_0;
                sm.s[grp][g][kk + 1] = ((float) acc_hi[1] * qs_hi0 + (float) acc_lo[1] * qs_lo0) * ks_1;
            } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                float acc_hi[4] = {}, acc_lo[4] = {};
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int c0 = ks * 32 + 4 * t, d0 = grp * 128 + c0;
                    const int q0 = tc_swz_q(g, c0), q1 = tc_swz_q(g, c0 + 16);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.k[kb][tc_swz(kb, d0)]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.k[kb][tc_swz(kb, d0 + 16)]);
                    const uint32_t ah[4] = {*reinterpret_cast<const uint32_t*>(&sm.q_hi[grp][g][q0]), 0u,
                                            *reinterpret_cast<const uint32_t*>(&sm.q_hi[grp][g][q1]), 0u};
                    const uint32_t al[4] = {*reinterpret_cast<const uint32_t*>(&sm.q_lo[grp][g][q0]), 0u,
                                            *reinterpret_cast<const uint32_t*>(&sm.q_lo[grp][g][q1]), 0u};
                    tc_query_product(acc_hi, acc_lo, ah, al, b0, b1);
                }
                sm.s[grp][g][kk] = (acc_hi[0] * qs_hi0 + acc_lo[0] * qs_lo0) * ks_0;
                sm.s[grp][g][kk + 1] = (acc_hi[1] * qs_hi0 + acc_lo[1] * qs_lo0) * ks_1;
#endif
            }
        }
        __syncthreads();
        {
            const int sm_h = tid >> 4, sm_kp = (tid & 15) * 2;
            if (sm_h < 8) {
                const float2 s0 = *reinterpret_cast<const float2*>(&sm.s[0][sm_h][sm_kp]);
                const float2 s1 = *reinterpret_cast<const float2*>(&sm.s[1][sm_h][sm_kp]);
                const float sv0 = (sm_kp < nt_cur) ? (s0.x + s1.x) : -INFINITY;
                const float sv1 = (sm_kp + 1 < nt_cur) ? (s0.y + s1.y) : -INFINITY;
                const float mx = tc_red_max<16>(fmaxf(sv0, sv1));
                const float mo = sm.m[sm_h], mn = fmaxf(mo, mx);
                const float pv0 = (sv0 == -INFINITY) ? 0.f : tc_exp2(sv0 - mn);
                const float pv1 = (sv1 == -INFINITY) ? 0.f : tc_exp2(sv1 - mn);
                const float ps = tc_red_sum<16>(pv0 + pv1);
                const float w00 = pv0 * sm.sc[sm_kp][2], w01 = pv1 * sm.sc[sm_kp + 1][2];
                const float w10 = pv0 * sm.sc[sm_kp][3], w11 = pv1 * sm.sc[sm_kp + 1][3];
                const float pm0 = tc_red_max<16>(fmaxf(fabsf(w00), fabsf(w01)));
                const float pm1 = tc_red_max<16>(fmaxf(fabsf(w10), fabsf(w11)));
                const float inv0 = kPMax * tc_rcp(fmaxf(pm0, kTcMinAmax));
                const float inv1 = kPMax * tc_rcp(fmaxf(pm1, kTcMinAmax));
                uint8_t h00, l00, h01, l01, h10, l10, h11, l11;
                tc_quant_p1<F>(w00, inv0, h00, l00);
                tc_quant_p1<F>(w01, inv0, h01, l01);
                tc_quant_p1<F>(w10, inv1, h10, l10);
                tc_quant_p1<F>(w11, inv1, h11, l11);
                *reinterpret_cast<uint16_t*>(&sm.p_hi[0][sm_h][sm_kp]) = (uint16_t) h00 | ((uint16_t) h01 << 8);
                *reinterpret_cast<uint16_t*>(&sm.p_lo[0][sm_h][sm_kp]) = (uint16_t) l00 | ((uint16_t) l01 << 8);
                *reinterpret_cast<uint16_t*>(&sm.p_hi[1][sm_h][sm_kp]) = (uint16_t) h10 | ((uint16_t) h11 << 8);
                *reinterpret_cast<uint16_t*>(&sm.p_lo[1][sm_h][sm_kp]) = (uint16_t) l10 | ((uint16_t) l11 << 8);
                if ((tid & 15) == 0) {
                    const float a = (mo == -INFINITY) ? 0.f : tc_exp2(mo - mn);
                    sm.alpha[sm_h] = a;
                    sm.l[sm_h] = sm.l[sm_h] * a + ps;
                    sm.m[sm_h] = mn;
                    sm.p_scale[0][sm_h] = pm0 * kInvPMax;
                    sm.p_scale[1][sm_h] = pm1 * kInvPMax;
                }
            }
        }
        tc_cp_async_wait_all();
        __syncthreads();
        const int32_t t_next = t0 + kTcKeys;
        if (t_next < top_k)
            tc_issue_part<0, true>(sm.k, sm.sc, cache, rb, sel + (size_t) blockIdx.x * top_k, t_next,
                                   min(kTcKeys, top_k - t_next), tid, true);
        {
            const int grp = tid >> 7, wq = (tid >> 5) & 3, g = (tid >> 2) & 7, t = tid & 3;
            const int r4 = g & 3, g4 = g & 4;
            const float a0 = sm.alpha[g], ps0 = sm.p_scale[grp][g];
            const uint32_t ph[4] = {*reinterpret_cast<const uint32_t*>(&sm.p_hi[grp][g][4 * t]), 0u,
                                    *reinterpret_cast<const uint32_t*>(&sm.p_hi[grp][g][16 + 4 * t]), 0u};
            const uint32_t pl[4] = {*reinterpret_cast<const uint32_t*>(&sm.p_lo[grp][g][4 * t]), 0u,
                                    *reinterpret_cast<const uint32_t*>(&sm.p_lo[grp][g][16 + 4 * t]), 0u};
            const int kv0 = 4 * t + r4, kv1 = 16 + kv0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                o[j][0] *= a0;
                o[j][1] *= a0;
                const int dcol = grp * 128 + wq * 32 + j * 8 + g4;
                const uint32_t b0 =
                    tc_transpose_4x4_b8(*reinterpret_cast<const uint32_t*>(&sm.v[kv0][tc_swz(kv0, dcol)]), r4);
                const uint32_t b1 =
                    tc_transpose_4x4_b8(*reinterpret_cast<const uint32_t*>(&sm.v[kv1][tc_swz(kv1, dcol)]), r4);
                if constexpr (F == KvFmt::Int8) {
                    int32_t acc_hi[4] = {}, acc_lo[4] = {};
                    tc_mma_u8s8(acc_hi, ph, b0, b1);
                    tc_mma_s8(acc_lo, pl, b0, b1);
                    o[j][0] += ((float) acc_hi[0] + (float) acc_lo[0] * kPLoScale) * ps0;
                    o[j][1] += ((float) acc_hi[1] + (float) acc_lo[1] * kPLoScale) * ps0;
                } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    float acc_hi[4] = {}, acc_lo[4] = {};
                    tc_mma_e4m3(acc_hi, ph, b0, b1);
                    tc_mma_e4m3(acc_lo, pl, b0, b1);
                    o[j][0] += (acc_hi[0] + acc_lo[0] * kPLoScale) * ps0;
                    o[j][1] += (acc_hi[1] + acc_lo[1] * kPLoScale) * ps0;
#endif
                }
            }
        }
    }
    const int grp = tid >> 7, wq = (tid >> 5) & 3, g = (tid >> 2) & 7, t = tid & 3;
    float* out_r = out + (size_t) blockIdx.x * 8 * kTcD;
    const float inv_l0 = 1.0f / sm.l[g];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = grp * 128 + wq * 32 + j * 8 + 2 * t;
        *reinterpret_cast<float2*>(out_r + (size_t) g * kTcD + d) =
            make_float2(o[j][0] * inv_l0, o[j][1] * inv_l0);
    }
}

template <KvFmt F, int MAX_H = kSdsaMaxHeads, bool ALIGNED16 = true, bool SKIP_SEL = false>
__global__ void __launch_bounds__(kTcThreads, 3) attend_rows_tc_kernel(
    const float* __restrict__ q, int64_t ld_q, const int32_t* __restrict__ pos, const int32_t* __restrict__ sel,
    int heads, int top_k, float scale, const uint8_t* __restrict__ cache, int64_t cs, float* __restrict__ out, int r0) {
    extern __shared__ __align__(16) uint8_t dyn_smem[];
    const int32_t n = pos[r0 + (int) blockIdx.x] + 1;
    const int32_t nk = n > top_k ? top_k : n;
    if constexpr (F == KvFmt::Int8
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                  || F == KvFmt::Fp8
#endif
    ) {
        if (nk <= 64 || (SKIP_SEL && n > top_k)) return;
        attend_rows_tc_stage<F, MAX_H, ALIGNED16>(q, ld_q, pos, sel, heads, top_k, scale, cache, (size_t) cs, out, r0,
                                                  *reinterpret_cast<AttnTcSmem<MAX_H>*>(dyn_smem));
    }
}

template <KvFmt F>
__global__ void __launch_bounds__(kTcThreads, 4) attend_rows_tc_h8_sel_kernel(
    const float* __restrict__ q, int64_t ld_q, const int32_t* __restrict__ pos, const int32_t* __restrict__ sel,
    int top_k, float scale, const uint8_t* __restrict__ cache, int64_t cs, float* __restrict__ out) {
    extern __shared__ __align__(16) uint8_t dyn_smem[];
    if constexpr (F == KvFmt::Int8
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                  || F == KvFmt::Fp8
#endif
    )
        attend_rows_tc_h8_sel_stage<F>(q, ld_q, pos, sel, top_k, scale, cache, (size_t) cs, out,
                                       *reinterpret_cast<AttnTcSmem<8>*>(dyn_smem));
}

template <typename K, int MAX_H>
inline void optin_tc_smem(K kernel) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return;
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int) sizeof(AttnTcSmem<MAX_H>)) != cudaSuccess)
        throw std::runtime_error("mistral5 sdsa_attend_rows: smem opt-in failed");
}

template <KvFmt F, int MAX_H>
inline void launch_attend_rows_tc_only(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows,
                                       int heads, int top_k, float scale, const uint8_t* kv, int64_t cs, float* out,
                                       cudaStream_t st) {
    const bool a16 = ((((uintptr_t) kv) | (size_t) cs) & 15u) == 0u;
    if constexpr (MAX_H == 8) {
        if (a16 && heads == 8) {
            static std::atomic<int> s[64];
            int dev = 0;
            if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 && !s[dev].load(std::memory_order_acquire)) {
                optin_tc_smem<decltype(&attend_rows_tc_h8_sel_kernel<F>), 8>(attend_rows_tc_h8_sel_kernel<F>);
                optin_tc_smem<decltype(&attend_rows_tc_kernel<F, 8, true, true>), 8>(attend_rows_tc_kernel<F, 8, true, true>);
                s[dev].store(1, std::memory_order_release);
            }
            attend_rows_tc_h8_sel_kernel<F><<<(unsigned) rows, kTcThreads, sizeof(AttnTcSmem<8>), st>>>(
                q, ld_q, pos, sel, top_k, scale, kv, cs, out);
            attend_rows_tc_kernel<F, 8, true, true><<<(unsigned) rows, kTcThreads, sizeof(AttnTcSmem<8>), st>>>(
                q, ld_q, pos, sel, heads, top_k, scale, kv, cs, out, 0);
            return;
        }
    }
    if (a16) {
        static std::atomic<int> s[64];
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 && !s[dev].load(std::memory_order_acquire)) {
            optin_tc_smem<decltype(&attend_rows_tc_kernel<F, MAX_H, true, false>), MAX_H>(
                attend_rows_tc_kernel<F, MAX_H, true, false>);
            s[dev].store(1, std::memory_order_release);
        }
        attend_rows_tc_kernel<F, MAX_H, true, false><<<(unsigned) rows, kTcThreads, sizeof(AttnTcSmem<MAX_H>), st>>>(
            q, ld_q, pos, sel, heads, top_k, scale, kv, cs, out, 0);
    } else {
        static std::atomic<int> s[64];
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 && !s[dev].load(std::memory_order_acquire)) {
            optin_tc_smem<decltype(&attend_rows_tc_kernel<F, MAX_H, false, false>), MAX_H>(
                attend_rows_tc_kernel<F, MAX_H, false, false>);
            s[dev].store(1, std::memory_order_release);
        }
        attend_rows_tc_kernel<F, MAX_H, false, false><<<(unsigned) rows, kTcThreads, sizeof(AttnTcSmem<MAX_H>), st>>>(
            q, ld_q, pos, sel, heads, top_k, scale, kv, cs, out, 0);
    }
}

}  // namespace
}  // namespace basalt::models::mistral5
