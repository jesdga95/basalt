// src/prefill/moe_fp4_sm110.cu - sm_110 (Thor iGPU) NVFP4 MoE prefill.
//
// The sm_120 kernels use block-scaled FP4 MMAs and TMA, neither of which exists on sm_110.
// This file reproduces the exact same plane layouts and quantizer arithmetic, but computes
// products by dequantizing packed E2M1 tiles to BF16 fragments in registers and running BF16
// k16 MMAs, folding each 16-value group's UE4M3 scale product into FP32 between chunks
// (exact: E2M1 codes and UE4M3 scales are both exactly representable in BF16). The E2M1
// rounding is software round-to-nearest-even; the UE4M3 scale rounding uses the E4M3 cvt,
// which sm_110 does have. Planning (plan / rebase / plan_blocks) stays on the host via
// D2H/H2D copies, as in the old stub; everything else is a real kernel.
#include "basalt/prefill/moe_fp4.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"

namespace basalt::prefill::fp4 {
namespace {

constexpr int kRowsPerBlock = 128;
constexpr int kKTile = 128;
constexpr int kACodeBytes = kTileTokens * kKTile / 2;  // 4096
constexpr int kAScaleBytes = kTileTokens * kKTile / 16;  // 512
constexpr int kAStage = kACodeBytes + kAScaleBytes;      // 4608
constexpr int kBRowBytes = kKTile / 64 * 36;             // 72

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill fp4: %s: %s", what, cudaGetErrorString(e));
        core::end_engine(1);
    }
}

// the byte of a 64-byte tile row holding logical byte lb of row rr (quantize's swizzle)
__device__ __forceinline__ int swz(int rr, int lb) { return (((lb >> 4) ^ ((rr >> 1) & 3)) << 4) + (lb & 15); }

// ---------------------------------------------------------------------------------- E2M1 / UE4M3 helpers

__device__ __forceinline__ float e2m1_value(unsigned c) {
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return (c & 8u) ? -kMag[c & 7u] : kMag[c & 7u];
}
__device__ __forceinline__ float ue4m3_to_float(unsigned b) {
    b &= 0x7Fu;
    const int e = (int)(b >> 3) & 15, m = (int)(b & 7u);
    if (e == 15 && m == 7) return 0.0f;
    return e == 0 ? std::ldexp(m / 8.0f, -6) : std::ldexp(1.0f + m / 8.0f, e - 7);
}
// Round to nearest even onto the E2M1 grid, saturating at 6; a negative zero keeps its sign.
__device__ __forceinline__ unsigned e2m1_round_code(float v) {
    if (std::isnan(v)) return 0x7u;
    const bool neg = std::signbit(v);
    const float a = std::fabs(v);
    unsigned code;
    // ties go to the even code: 0.25->0, 0.75->2, 1.25->2, 1.75->4, 2.5->4, 3.5->6, 5.0->6
    if (a > 5.0f) code = 7u;
    else if (a >= 3.5f) code = 6u;
    else if (a > 2.5f) code = 5u;
    else if (a >= 1.75f) code = 4u;
    else if (a > 1.25f) code = 3u;
    else if (a >= 0.75f) code = 2u;
    else if (a > 0.25f) code = 1u;
    else code = 0u;
    return code | (neg ? 8u : 0u);
}
// 16 values times inv into E2M1 codes in the sub-block layout (value j in byte j's low nibble,
// value j + 8 in its high nibble) - the software form of the cvt.e2m1x2 the sm_120 kernel uses.
__device__ __forceinline__ void e2m1_block(const float* x, float inv, uint32_t* w) {
    w[0] = w[1] = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t byte = (uint8_t)((e2m1_round_code(x[j + 8] * inv) << 4) | e2m1_round_code(x[j] * inv));
        w[j >> 2] |= (uint32_t) byte << (8 * (j & 3));
    }
}
// A sub-block's 16 dequantized values (codes w, scale sd_g) subtracted from x: the residual the
// second term rounds (the second term's amax is returned).
__device__ __forceinline__ float e2m1_residual(float* x, const uint32_t* w, float sd_g) {
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const unsigned c = (w[(j & 7) >> 2] >> (8 * (j & 3) + (j >= 8 ? 4 : 0))) & 15u;
        const float d = e2m1_value(c) * sd_g;
        x[j] -= d;
        m = fmaxf(m, fabsf(x[j]));
    }
    return m;
}
__device__ __forceinline__ void ld16(const float* p, float (&v)[16]) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float4 t = reinterpret_cast<const float4*>(p)[q];
        v[4 * q] = t.x; v[4 * q + 1] = t.y; v[4 * q + 2] = t.z; v[4 * q + 3] = t.w;
    }
}
__device__ __forceinline__ void ld16(const uint16_t* p, float (&v)[16]) {
    const uint4 u0 = reinterpret_cast<const uint4*>(p)[0], u1 = reinterpret_cast<const uint4*>(p)[1];
    const uint32_t words[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&words[q]));
        v[2 * q] = f.x; v[2 * q + 1] = f.y;
    }
}
// One UE4M3 scale byte for a 16-value block, exactly as the sm_120 quantizer rounds it.
__device__ __forceinline__ uint8_t e4m3_scale_byte(float bm, float inv_g) {
    return (uint8_t) __nv_cvt_float_to_fp8(bm * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float e4m3_scale_value(uint8_t sb, float g) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3))) * g;
}

// ---------------------------------------------------------------------------------------- quantizers

// One warp per row. TOKENS: row r goes to the token planes (codes [rows][cols/2], then scales
// [rows][cols/16], gs[r]); else to its expert's tile (bounds/tile_off). TWO: each row as two
// FP4 terms under one token scale, the k-tiles alternating first / second term of the same
// 128 columns. Same arithmetic as moe_fp4_quant.cuh's quantize_kernel.
template <int NBL, bool TOKENS, bool TWO = false, class XT = float>
__global__ void quantize_kernel(const XT* __restrict__ x, const int32_t* __restrict__ ids,
                                const int32_t* __restrict__ bounds, const int32_t* __restrict__ tile_off, int n,
                                uint8_t* __restrict__ a4, float* __restrict__ gs, int cols, int64_t ld, int64_t rows) {
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    int64_t pos = r, tile = 0;
    int rr = 0;
    if (!TOKENS) {
        int lo = 0, hi = n;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (bounds[mid] <= r) lo = mid; else hi = mid;
        }
        pos = (int64_t) tile_off[lo] * kTileTokens + (r - bounds[lo]);
        tile = pos / kTileTokens;
        rr = (int)(pos % kTileTokens);
    }
    const int nkt = (cols + kKTile - 1) / kKTile * (TWO ? 2 : 1), nb = cols / 16;
    const XT* xr = x + (ids ? ids[r] : r) * ld;
    float bm[NBL];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        float m = 0.0f;
        if (b < nb) {
            float v[16];
            ld16(xr + 16 * b, v);
#pragma unroll
            for (int j = 0; j < 16; ++j) m = fmaxf(m, fabsf(v[j]));
        }
        bm[i] = m;
        amax = fmaxf(amax, m);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float g = amax * (1.0f / (6.0f * 448.0f));
    if (lane == 0) gs[pos] = g;
    const float raw_inv_g = g > 0.0f ? 1.0f / g : 0.0f;
    const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
    uint8_t* tbase = a4 + tile * ((int64_t) nkt * kAStage);
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        if (b >= nb) continue;
        const uint8_t sb = e4m3_scale_byte(bm[i], inv_g);
        const float sd_g = e4m3_scale_value(sb, g);
        const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
        uint32_t w[2] = {0, 0};
        if constexpr (TWO) {
            float xv[16];
            ld16(xr + 16 * b, xv);
            e2m1_block(xv, inv, w);
            const float m2 = e2m1_residual(xv, w, sd_g);
            const uint8_t sb2 = e4m3_scale_byte(m2, inv_g);
            const float sd2_g = e4m3_scale_value(sb2, g);
            const float raw_inv2 = sd2_g > 0.0f ? 1.0f / sd2_g : 0.0f;
            const float inv2 = isfinite(raw_inv2) ? raw_inv2 : 0.0f;
            uint32_t w2[2];
            e2m1_block(xv, inv2, w2);
            const int b1 = (b / 8) * 16 + (b % 8), b2 = b1 + 8;
            if (TOKENS) {
                *(uint2*)(a4 + r * cols + 8 * b1) = make_uint2(w[0], w[1]);
                *(uint2*)(a4 + r * cols + 8 * b2) = make_uint2(w2[0], w2[1]);
                a4[rows * cols + r * 2 * nb + b1] = sb;
                a4[rows * cols + r * 2 * nb + b2] = sb2;
            } else {
                const int lb = (b % 8) * 8;
                uint8_t* k1 = tbase + (int64_t)(2 * (b / 8)) * kAStage;
                uint8_t* k2 = k1 + kAStage;
                *(uint2*)(k1 + rr * 64 + swz(rr, lb)) = make_uint2(w[0], w[1]);
                k1[kACodeBytes + rr * 8 + (b % 8)] = sb;
                *(uint2*)(k2 + rr * 64 + swz(rr, lb)) = make_uint2(w2[0], w2[1]);
                k2[kACodeBytes + rr * 8 + (b % 8)] = sb2;
            }
            continue;
        }
        float v[16];
        ld16(xr + 16 * b, v);
#pragma unroll
        for (int j = 0; j < 16; ++j) v[j] *= inv;
        e2m1_block(v, 1.0f, w);
        if (TOKENS) {
            *(uint2*)(a4 + r * (cols / 2) + 8 * b) = make_uint2(w[0], w[1]);
            a4[rows * (cols / 2) + r * nb + b] = sb;
            continue;
        }
        const int kt = b / 8, lb = (b % 8) * 8;
        uint8_t* ktp = tbase + (int64_t) kt * kAStage;
        *(uint2*)(ktp + rr * 64 + swz(rr, lb)) = make_uint2(w[0], w[1]);
        ktp[kACodeBytes + rr * 8 + (b % 8)] = sb;
    }
}

// FP16 rows to two-term FP4 tiles (the H rounding between gate/up and down). Single pass:
// each 16-value sub-block is loaded once into registers.
template <int NBL>
__global__ void quantize_f16_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ bounds,
                                    const int32_t* __restrict__ tile_off, int n, uint8_t* __restrict__ a4,
                                    float* __restrict__ gs, int cols, int64_t ld, int64_t rows) {
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows || r >= bounds[n]) return;
    int lo = 0, hi = n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (bounds[mid] <= r) lo = mid; else hi = mid;
    }
    const int64_t pos = (int64_t) tile_off[lo] * kTileTokens + (r - bounds[lo]);
    const int64_t tile = pos / kTileTokens;
    const int rr = (int)(pos % kTileTokens);
    const int nkt = (cols + kKTile - 1) / kKTile * 2, nb = cols / 16;
    const uint16_t* xr = x + r * ld;
    float xv[NBL][16];
    float bm[NBL];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        float m = 0.0f;
        if (b < nb) {
            const uint4* p = (const uint4*)(xr + 16 * b);
            const uint4 u0 = p[0], u1 = p[1];
            const uint32_t words[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&words[q]));
                xv[i][2 * q] = fv.x; xv[i][2 * q + 1] = fv.y;
                m = fmaxf(m, fmaxf(fabsf(fv.x), fabsf(fv.y)));
            }
        }
        bm[i] = m;
        amax = fmaxf(amax, m);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float g = amax * (1.0f / (6.0f * 448.0f));
    if (lane == 0) gs[pos] = g;
    const float raw_inv_g = g > 0.0f ? 1.0f / g : 0.0f;
    const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
    uint8_t* tbase = a4 + tile * ((int64_t) nkt * kAStage);
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        if (b >= nb) continue;
        const uint8_t sb = e4m3_scale_byte(bm[i], inv_g);
        const float sd_g = e4m3_scale_value(sb, g);
        const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
        uint32_t w[2];
        e2m1_block(xv[i], inv, w);
        const float m2 = e2m1_residual(xv[i], w, sd_g);
        const uint8_t sb2 = e4m3_scale_byte(m2, inv_g);
        const float sd2_g = e4m3_scale_value(sb2, g);
        const float raw_inv2 = sd2_g > 0.0f ? 1.0f / sd2_g : 0.0f;
        const float inv2 = isfinite(raw_inv2) ? raw_inv2 : 0.0f;
        uint32_t w2[2];
        e2m1_block(xv[i], inv2, w2);
        const int lb = (b % 8) * 8;
        uint8_t* k1 = tbase + (int64_t)(2 * (b / 8)) * kAStage;
        uint8_t* k2 = k1 + kAStage;
        *(uint2*)(k1 + rr * 64 + swz(rr, lb)) = make_uint2(w[0], w[1]);
        k1[kACodeBytes + rr * 8 + (b % 8)] = sb;
        *(uint2*)(k2 + rr * 64 + swz(rr, lb)) = make_uint2(w2[0], w2[1]);
        k2[kACodeBytes + rr * 8 + (b % 8)] = sb2;
    }
}

// BF16 rows to one-term FP4 tiles (run_batch's H rounding). amax_out: record each row's amax
// and stop (TP phase 1); amax_in: quantize with the full row's amax instead of the row's own.
template <int COLS>
__global__ void quantize_bf16_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ bounds,
                                     const int32_t* __restrict__ tile_off, int n, uint8_t* __restrict__ a4,
                                     float* __restrict__ gs, float* __restrict__ amax_out = nullptr,
                                     const float* __restrict__ amax_in = nullptr) {
    constexpr int kNb = COLS / 16, kNkt = COLS / kKTile, kNbl = (kNb + 31) / 32;
    const int64_t r0 = bounds[0], r1 = bounds[n];
    const int lane = threadIdx.x & 31;
    const int64_t warp_id = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int64_t warp_stride = (int64_t) gridDim.x * (blockDim.x >> 5);
    for (int64_t r = r0 + warp_id; r < r1; r += warp_stride) {
        int lo = 0, hi = n;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (bounds[mid] <= r) lo = mid; else hi = mid;
        }
        const int64_t pos = (int64_t) tile_off[lo] * kTileTokens + (r - bounds[lo]);
        const int64_t tile = pos / kTileTokens;
        const int rr = (int)(pos % kTileTokens);
        const uint16_t* xr = x + r * COLS;
        float xv[kNbl][16];
        float bm[kNbl];
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < kNbl; ++i) {
            const int b = lane + 32 * i;
            float m = 0.0f;
            if (b < kNb) {
                const uint4* p = reinterpret_cast<const uint4*>(xr + 16 * b);
                const uint4 u0 = p[0], u1 = p[1];
                const uint32_t words[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[q]));
                    xv[i][2 * q] = f2.x; xv[i][2 * q + 1] = f2.y;
                    m = fmaxf(m, fmaxf(fabsf(f2.x), fabsf(f2.y)));
                }
            }
            bm[i] = m;
            amax = fmaxf(amax, m);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        if (amax_out != nullptr) {
            if (lane == 0) amax_out[r] = amax;
            continue;
        }
        if (amax_in != nullptr) amax = amax_in[r];
        const float g = amax * (1.0f / (6.0f * 448.0f));
        if (lane == 0) gs[pos] = g;
        const float inv_g = amax > 0.0f ? 1.0f / g : 0.0f;
        uint8_t* tbase = a4 + tile * ((int64_t) kNkt * kAStage);
#pragma unroll
        for (int i = 0; i < kNbl; ++i) {
            const int b = lane + 32 * i;
            if (b >= kNb) continue;
            const uint8_t sb = e4m3_scale_byte(bm[i], inv_g);
            const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
            const float inv = sd > 0.0f ? 1.0f / (sd * g) : 0.0f;
            uint32_t w[2];
            e2m1_block(xv[i], inv, w);
            const int kt = b / 8, lb = (b % 8) * 8;
            uint8_t* ktp = tbase + (int64_t) kt * kAStage;
            *(uint2*)(ktp + rr * 64 + swz(rr, lb)) = make_uint2(w[0], w[1]);
            ktp[kACodeBytes + rr * 8 + (b % 8)] = sb;
        }
    }
}


// ------------------------------------------------------------------------------------------- GEMM
//
// One block: 128 activation rows x 64 weight rows (branch 0; SWIGLU adds branch 1 = the up rows),
// K in 128-value weight k-tiles, 64 values at a time. Packed codes and scales are staged in
// shared memory and dequantized to BF16 fragments in registers; BF16 k16 MMAs accumulate, with
// each 16-value group's scale product folded in FP32 per chunk. A rows come from an expert's
// tiles (TILED), from the token planes through ids (GATHER), or the same two through blk_off
// (FLAT). SWIGLU combines the gate/up accumulators with the blob's 16-byte tail, as mmq::swiglu.

// MoE tiles pack values j and j + 8 in one byte (sub-blocks of 16), so a k16 fragment's two
// consecutive K values come from the low nibbles of two adjacent bytes, and the +8 pair from
// their high nibbles.
__device__ __forceinline__ unsigned bf16_pair_lo(uint8_t lo_a, uint8_t lo_b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(e2m1_value(lo_a & 15u), e2m1_value(lo_b & 15u));
    return *reinterpret_cast<const unsigned*>(&v);
}
__device__ __forceinline__ unsigned bf16_pair_hi(uint8_t hi_a, uint8_t hi_b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(e2m1_value(hi_a >> 4), e2m1_value(hi_b >> 4));
    return *reinterpret_cast<const unsigned*>(&v);
}
__device__ __forceinline__ void mma_bf16_k16(float& c0, float& c1, float& c2, float& c3, unsigned a0, unsigned a1,
                                             unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float swiglu_tail(float g, float u, float4 s) {
    float g1, u1, t, e, d, rc, q, p, h;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(g1) : "f"(g), "f"(s.x));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(u1) : "f"(u), "f"(s.y));
    asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(g1));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rc) : "f"(d));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(q) : "f"(g1), "f"(rc));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(p) : "f"(u1), "f"(q));
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(h) : "f"(s.z), "f"(p));
    return h;
}
__device__ __forceinline__ float swiglu_cap(float g, float u, float4 s, float cg, float cu, float inv_cg,
                                            float inv_cu) {
    if (!(cg > 0.0f) && !(cu > 0.0f)) return swiglu_tail(g, u, s);
    g *= s.x;
    u *= s.y;
    float gc = g;
    if (cg > 0.0f) {
        float tg;
        asm("tanh.approx.f32 %0, %1;" : "=f"(tg) : "f"(g * inv_cg));
        gc = cg * tg;
    }
    float uc = u;
    if (cu > 0.0f) {
        float tu;
        asm("tanh.approx.f32 %0, %1;" : "=f"(tu) : "f"(u * inv_cu));
        uc = cu * tu;
    }
    float t, e, d, sig;
    asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(g));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(sig) : "f"(d));
    return __fmul_rn(__fmul_rn(gc, sig), uc) * s.z;
}
__device__ __forceinline__ float gelu_gate(float g, float u, float4 s) {
    g *= s.x;
    return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))) * (u * s.y) * s.z;
}
__device__ __forceinline__ float flat_gate(float cg, float cu, float limit, int gelu, float g, float u, float4 s,
                                           float inv_cg, float inv_cu) {
    if (gelu) return gelu_gate(g, u, s);
    if (limit > 0.0f) {
        g *= s.x;
        u *= s.y;
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
        return __fmul_rn(__fdividef(g, 1.0f + expf(-g)), u) * s.z;
    }
    return swiglu_cap(g, u, s, cg, cu, inv_cg, inv_cu);
}

struct GemmArgs {
    const uint8_t* blob[kMaxBatch];
    const uint8_t* base;
    size_t stride;
    const unsigned long long* blobs;
    size_t w_off;
    int w_cols, half, n;
    const uint8_t* a4;    // tiles, or (GATHER) the token codes
    const uint8_t* a4s;   // GATHER: the token sub-block scales
    const float* gs;
    const int32_t* bounds;
    const int32_t* tile_off;
    const int32_t* blk_off;
    const int32_t* ids;   // GATHER: row -> token
    float* dst;
    uint16_t* dst_f16;
    uint16_t* dst_bf16;
    int64_t ld_dst;
    size_t tail_off;
    const int32_t* dst_ids;
    float cg, cu, swiglu_limit;
    int gelu;
    bool two;
    int mode;  // 0 tiled, 1 gather, 2 flat-tiled, 3 flat-gather
};

template <bool SWIGLU, bool TWO, bool GATHER>
__global__ void __launch_bounds__(128) gemm_kernel(const GemmArgs a) {
    constexpr int branches = SWIGLU ? 2 : 1;
    constexpr int terms = TWO ? 2 : 1;
    __shared__ __align__(16) uint8_t a_codes[terms][128][32];
    __shared__ __align__(16) uint8_t a_scales[terms][128][4];
    __shared__ __align__(16) uint8_t b_codes[branches][64][32];
    __shared__ __align__(16) uint8_t b_scales[branches][64][4];

    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int warp_m = warp >> 1, warp_n = warp & 1;
    const int group = lane >> 2, tid4 = lane & 3;

    // ---- this block's expert and 128-row window
    int j;
    int64_t first_row;
    const uint8_t* blobp;
    if (a.mode >= 2) {
        const int y = (int) blockIdx.y;
        int lo = 0, hi = a.n;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (a.blk_off[mid] <= y) lo = mid; else hi = mid;
        }
        j = lo;
        first_row = (int64_t) a.bounds[j] + (int64_t) (y - a.blk_off[j]) * 128;
        blobp = a.blobs ? (const uint8_t*) a.blobs[j] : a.base + (size_t) j * a.stride;
    } else {
        j = (int) blockIdx.z;
        first_row = (int64_t) a.bounds[j] + (int64_t) blockIdx.y * 128;
        blobp = a.blob[j];
    }
    const int64_t cnt = (int64_t) a.bounds[j + 1] - a.bounds[j];
    const int nlive = (int) ((cnt - (first_row - a.bounds[j]) < 128 ? cnt - (first_row - a.bounds[j]) : 128));
    if (nlive <= 0) return;
    const int nkt = (a.w_cols + kKTile - 1) / kKTile;
    const size_t row_bytes = (size_t) (a.w_cols / 64) * 36;
    const int64_t tile_stride = (int64_t) nkt * terms * kAStage;
    const int rb = (int) blockIdx.x;  // 64-row block of (gate) rows
    constexpr bool gather = GATHER;

    auto row_gs = [&](int local) -> float {
        if (gather) return a.gs[a.ids[first_row + local]];
        const int64_t pos = (int64_t) a.tile_off[j] * kTileTokens + (first_row + local - a.bounds[j]);
        return a.gs[pos];
    };

    auto load_stage = [&](int kt, int ht) {
        // A: one row per thread, 64 values (32 code bytes + 4 scale bytes)
        {
            const int r = tid;
            const bool live = r < nlive;
            const int64_t abs_row = first_row + r;
#pragma unroll
            for (int u = 0; u < terms; ++u) {
                uint8_t* dc = a_codes[u][r];
                uint8_t* ds = a_scales[u][r];
                if (!live) {
                    *(uint4*) dc = make_uint4(0, 0, 0, 0);
                    *(uint32_t*) ds = 0;
                    continue;
                }
                if (gather) {
                    // Token planes: codes [T][terms * w_cols / 2], then scales [T][terms * w_cols / 16].
                    // With TWO the k-tiles interleave the terms: per k-tile 64 code bytes (term 1) then
                    // 64 code bytes (term 2), and 8 scale bytes (term 1) then 8 (term 2). This stage
                    // takes 32 code bytes and 4 scale bytes of one term's two halves.
                    const int tok = a.ids[abs_row];
                    const int64_t code_off = (int64_t) tok * (int64_t) terms * (a.w_cols / 2) +
                                             (int64_t) kt * terms * 64 + (int64_t) u * 64 + ht * 32;
                    const uint4* src = reinterpret_cast<const uint4*>(a.a4 + code_off);
                    *(uint4*) dc = src[0];
                    *(uint4*)(dc + 16) = src[1];
                    const int64_t sc_off = (int64_t) tok * (int64_t) terms * (a.w_cols / 16) +
                                           (int64_t) kt * terms * 8 + (int64_t) u * 8 + ht * 4;
                    *(uint32_t*) ds = *(const uint32_t*)(a.a4s + sc_off);
                } else {
                    const int64_t pos = (int64_t) a.tile_off[j] * kTileTokens + (abs_row - a.bounds[j]);
                    const int64_t tile = pos / kTileTokens;
                    const int rr = (int) (pos % kTileTokens);
                    const uint8_t* stage = a.a4 + tile * tile_stride + (int64_t) (TWO ? 2 * kt + u : kt) * kAStage;
                    *(uint4*) dc = *reinterpret_cast<const uint4*>(stage + rr * 64 + swz(rr, ht * 32));
                    *(uint4*)(dc + 16) = *reinterpret_cast<const uint4*>(stage + rr * 64 + swz(rr, ht * 32 + 16));
                    *(uint32_t*) ds = *(const uint32_t*)(stage + kACodeBytes + rr * 8 + ht * 4);
                }
            }
        }
        // B: one row per thread for rows < 64, each branch
        if (tid < 64) {
            const int brow = tid;
#pragma unroll
            for (int br = 0; br < branches; ++br) {
                const int wrow = SWIGLU && br ? a.half + rb * 64 + brow : rb * 64 + brow;
                // a 64-value half is one 36-byte chunk: 4 UE4M3 scale bytes, then 32 code bytes
                const uint8_t* chunk = blobp + a.w_off + (size_t) wrow * row_bytes + (size_t) kt * kBRowBytes + ht * 36;
                const uint8_t* src = chunk + 4;  // 4-aligned only: uint32 loads
                uint8_t* dst = b_codes[br][brow];
#pragma unroll
                for (int q = 0; q < 8; ++q)
                    *reinterpret_cast<uint32_t*>(dst + 4 * q) = *reinterpret_cast<const uint32_t*>(src + 4 * q);
                *(uint32_t*) b_scales[br][brow] = *(const uint32_t*) chunk;
            }
        }
        __syncthreads();
    };

    float acc_g[4][4][4] = {}, acc_u[4][4][4] = {};
    float (*acc)[4][4] = SWIGLU ? acc_g : acc_u;
    for (int kt = 0; kt < nkt; ++kt) {
#pragma unroll
        for (int ht = 0; ht < 2; ++ht) {
            // A partial last k-tile (w_cols % kKTile == 64, e.g. 704) has only its first 64 values:
            // the second half's stage and weight chunk do not exist. Other remainders are not supported.
            if (ht == 1 && kt == nkt - 1 && a.w_cols % kKTile != 0) continue;
            load_stage(kt, ht);
            __syncthreads();

#pragma unroll
            for (int chunk = 0; chunk < 4; ++chunk) {
#pragma unroll
                for (int mm = 0; mm < 4; ++mm) {
                    const int r0 = warp_m * 64 + mm * 16 + group, r1 = r0 + 8;
#pragma unroll
                    for (int u = 0; u < terms; ++u) {
                        const float as0 = ue4m3_to_float(a_scales[u][r0][chunk]);
                        const float as1 = ue4m3_to_float(a_scales[u][r1][chunk]);
                        unsigned a0, a1, a2, a3;
                        // Both token planes and expert tiles pack a 16-value sub-block as value j in
                        // byte j's low nibble and value j + 8 in its high one (the NVFP4 sub-block
                        // layout): K and K+1 are the low (or high) nibbles of adjacent bytes.
                        {
                            const int fb = chunk * 8 + 2 * tid4;
                            a0 = bf16_pair_lo(a_codes[u][r0][fb], a_codes[u][r0][fb + 1]);
                            a1 = bf16_pair_lo(a_codes[u][r1][fb], a_codes[u][r1][fb + 1]);
                            a2 = bf16_pair_hi(a_codes[u][r0][fb], a_codes[u][r0][fb + 1]);
                            a3 = bf16_pair_hi(a_codes[u][r1][fb], a_codes[u][r1][fb + 1]);
                        }
#pragma unroll
                        for (int mn = 0; mn < 4; ++mn) {
                            const int col = warp_n * 32 + mn * 8 + group;
                            const int oc = warp_n * 32 + mn * 8 + 2 * (lane & 3);
#pragma unroll
                            for (int br = 0; br < branches; ++br) {
                                const float bs0 = ue4m3_to_float(b_scales[br][oc][chunk]);
                                const float bs1 = ue4m3_to_float(b_scales[br][oc + 1][chunk]);
                                const int fb = chunk * 8 + 2 * tid4;  // B is always chunk-packed
                                const unsigned b0 = bf16_pair_lo(b_codes[br][col][fb], b_codes[br][col][fb + 1]);
                                const unsigned b1 = bf16_pair_hi(b_codes[br][col][fb], b_codes[br][col][fb + 1]);
                                float t[4] = {};
                                mma_bf16_k16(t[0], t[1], t[2], t[3], a0, a1, a2, a3, b0, b1);
                                if constexpr (SWIGLU) {
                                    if (br) {
                                        acc_u[mm][mn][0] += t[0] * (as0 * bs0);
                                        acc_u[mm][mn][1] += t[1] * (as0 * bs1);
                                        acc_u[mm][mn][2] += t[2] * (as1 * bs0);
                                        acc_u[mm][mn][3] += t[3] * (as1 * bs1);
                                    } else {
                                        acc_g[mm][mn][0] += t[0] * (as0 * bs0);
                                        acc_g[mm][mn][1] += t[1] * (as0 * bs1);
                                        acc_g[mm][mn][2] += t[2] * (as1 * bs0);
                                        acc_g[mm][mn][3] += t[3] * (as1 * bs1);
                                    }
                                } else {
                                    acc_u[mm][mn][0] += t[0] * (as0 * bs0);
                                    acc_u[mm][mn][1] += t[1] * (as0 * bs1);
                                    acc_u[mm][mn][2] += t[2] * (as1 * bs0);
                                    acc_u[mm][mn][3] += t[3] * (as1 * bs1);
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    __syncthreads();
    // ---- epilogue
    const float4 tail = SWIGLU ? *(const float4*)(blobp + a.tail_off) : make_float4(0, 0, 0, 0);
    const float inv_cg = a.cg > 0.0f ? 1.0f / a.cg : 0.0f;
    const float inv_cu = a.cu > 0.0f ? 1.0f / a.cu : 0.0f;
#pragma unroll
    for (int mm = 0; mm < 4; ++mm)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int local = warp_m * 64 + mm * 16 + (lane >> 2) + 8 * h;
            if (local >= nlive) continue;
            const int64_t abs_row = first_row + local;
            const int64_t out_row = a.dst_ids ? a.dst_ids[abs_row] : abs_row;
            const float g = row_gs(local);
            if constexpr (SWIGLU) {
                const int oc = rb * 64 + warp_n * 32 + 2 * (lane & 3);
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    float v[2];
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float gg = __fmul_rn(acc_g[mm][f][2 * h + e], g);
                        const float uu = __fmul_rn(acc_u[mm][f][2 * h + e], g);
                        v[e] = flat_gate(a.cg, a.cu, a.swiglu_limit, a.gelu, gg, uu, tail, inv_cg, inv_cu);
                    }
                    const int64_t dst = out_row * a.ld_dst + oc + 8 * f;
                    if (a.dst_bf16)
                        *reinterpret_cast<__nv_bfloat162*>(a.dst_bf16 + dst) = __floats2bfloat162_rn(v[0], v[1]);
                    else if (a.dst_f16)
                        *reinterpret_cast<__half2*>(a.dst_f16 + dst) = __floats2half2_rn(v[0], v[1]);
                    else
                        *reinterpret_cast<float2*>(a.dst + dst) = make_float2(v[0], v[1]);
                }
            } else {
                const int oc = rb * 64 + warp_n * 32 + 2 * (lane & 3);
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    float v[2];
#pragma unroll
                    for (int e = 0; e < 2; ++e) v[e] = __fmul_rn(acc[mm][f][2 * h + e], g);
                    const int64_t dst = out_row * a.ld_dst + oc + 8 * f;
                    if (a.dst_bf16)
                        *reinterpret_cast<__nv_bfloat162*>(a.dst_bf16 + dst) = __floats2bfloat162_rn(v[0], v[1]);
                    else if (a.dst_f16)
                        *reinterpret_cast<__half2*>(a.dst_f16 + dst) = __floats2half2_rn(v[0], v[1]);
                    else
                        *reinterpret_cast<float2*>(a.dst + dst) = make_float2(v[0], v[1]);
                }
            }
        }
}

__global__ void tails_kernel(const GemmArgs a, size_t off, int n, float* dst) {
    const int j = (int) blockIdx.x * blockDim.x + (int) threadIdx.x;
    if (j < n) *reinterpret_cast<float4*>(dst + 4 * j) = *(const float4*)(a.blob[j] + off);
}

// ------------------------------------------------------------------------------------------- host

}  // namespace

void d2h(void* dst, const void* src, size_t n) { cudaMemcpy(dst, src, n, cudaMemcpyDeviceToHost); }
void h2d(void* dst, const void* src, size_t n) { cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice); }

size_t a4_bytes(int64_t rows, int64_t cols, int experts) {
    return (size_t)((rows + kTileTokens - 1) / kTileTokens + experts) * (size_t)((cols + kKTile - 1) / kKTile) *
           kAStage;
}
size_t scale_count(int64_t rows, int experts) {
    return (size_t)((rows + kTileTokens - 1) / kTileTokens + experts) * kTileTokens;
}
size_t token_bytes(int64_t tokens, int64_t cols) { return (size_t) tokens * (size_t)(cols / 2 + cols / 16); }

void plan(const int32_t* bounds, int n, int32_t* tile_off, void* stream) {
    if (stream) cudaStreamSynchronize((cudaStream_t) stream);  // bounds were written on the callers stream
    std::vector<int32_t> b((size_t) n + 1);
    d2h(b.data(), bounds, b.size() * sizeof(int32_t));
    std::vector<int32_t> out((size_t) n + 1, 0);
    for (int i = 0; i < n; ++i) out[i + 1] = out[i] + (b[i + 1] - b[i] + kTileTokens - 1) / kTileTokens;
    h2d(tile_off, out.data(), out.size() * sizeof(int32_t));
}
void rebase(const int32_t* bounds, int n, int32_t* out, void* stream) {
    if (stream) cudaStreamSynchronize((cudaStream_t) stream);  // bounds were written on the callers stream
    std::vector<int32_t> b((size_t) n + 1);
    d2h(b.data(), bounds, b.size() * sizeof(int32_t));
    for (int i = 0; i <= n; ++i) b[i] -= b[0];
    h2d(out, b.data(), b.size() * sizeof(int32_t));
}
void plan_blocks(const int32_t* bounds, int n, int32_t* tile_off, int32_t* blk_off, void* stream, int32_t* blk_gate) {
    if (stream) cudaStreamSynchronize((cudaStream_t) stream);  // bounds were written on the callers stream
    if (n <= 0 || n > 1024) {
        basalt::log::error("basalt", "prefill fp4: %d experts to plan", n);
        core::end_engine(1);
    }
    std::vector<int32_t> b((size_t) n + 1);
    d2h(b.data(), bounds, b.size() * sizeof(int32_t));
    std::vector<int32_t> to((size_t) n + 1, 0), bo((size_t) n + 1, 0), bg((size_t) n + 1, 0);
    for (int i = 0; i < n; ++i) {
        const int64_t cnt = b[i + 1] - b[i];
        to[i + 1] = to[i] + (int)((cnt + kTileTokens - 1) / kTileTokens);
        bo[i + 1] = bo[i] + (int)((cnt + 2 * kTileTokens - 1) / (2 * kTileTokens));
        bg[i + 1] = bg[i] + (int)((cnt + 3 * kTileTokens - 1) / (3 * kTileTokens));
    }
    h2d(tile_off, to.data(), to.size() * sizeof(int32_t));
    h2d(blk_off, bo.data(), bo.size() * sizeof(int32_t));
    if (blk_gate) h2d(blk_gate, bg.data(), bg.size() * sizeof(int32_t));
}

template <bool TOKENS, bool TWO, class XT>
void launch_quantize(const XT* x, const int32_t* ids, const int32_t* bounds, const int32_t* tile_off, int n,
                     void* a4, float* gs, int64_t cols, int64_t ld, int64_t rows, cudaStream_t s) {
    const int nb = (int)(cols / 16);
    const int nbl = (nb + 31) / 32;
    if (nbl < 1 || nbl > 34) {
        basalt::log::error("basalt", "prefill fp4: %lld columns", (long long) cols);
        std::exit(1);
    }
    const unsigned grid = (unsigned)((rows + 7) / 8);
#define DISP(N)                                                                                                     \
    case N:                                                                                                         \
        quantize_kernel<N, TOKENS, TWO, XT><<<grid, 256, 0, s>>>(x, ids, bounds, tile_off, n, (uint8_t*) a4, gs,    \
                                                                 (int) cols, ld, rows);                              \
        break
    switch (nbl) {
        DISP(1); DISP(2); DISP(3); DISP(4); DISP(5); DISP(6); DISP(7); DISP(8); DISP(9); DISP(10); DISP(11); DISP(12); DISP(13); DISP(14); DISP(15); DISP(16); DISP(17); DISP(18); DISP(19); DISP(20); DISP(21); DISP(22); DISP(23); DISP(24); DISP(25); DISP(26); DISP(27); DISP(28); DISP(29); DISP(30); DISP(31); DISP(32); DISP(33); DISP(34);
        default:
            basalt::log::error("basalt", "prefill fp4: %lld columns (NBL %d)", (long long) cols, nbl);
            std::exit(1);
    }
#undef DISP
}

void quantize(const float* x, const int32_t* ids, const int32_t* bounds, const int32_t* tile_off, int n, void* a4,
              float* gs, int64_t cols, int64_t ld, int64_t rows, void* stream, bool two) {
    if (rows <= 0) return;
    if (two) {
        // Partial last k-tiles (w_cols % kKTile == 64, e.g. 704) are handled by the GEMM's ht skip.
        launch_quantize<false, true>(x, ids, bounds, tile_off, n, a4, gs, cols, ld, rows, (cudaStream_t) stream);
    } else {
        launch_quantize<false, false>(x, ids, bounds, tile_off, n, a4, gs, cols, ld, rows, (cudaStream_t) stream);
    }
    ck(cudaGetLastError(), "quantize");
}
void quantize_f16(const uint16_t* x, const int32_t* bounds, const int32_t* tile_off, int n, void* a4, float* gs,
                  int64_t cols, int64_t ld, int64_t rows, void* stream) {
    if (rows <= 0) return;
    const int nb = (int)(cols / 16);
    const int nbl = (nb + 31) / 32;
    const unsigned grid = (unsigned)((rows + 7) / 8);
    const cudaStream_t s = (cudaStream_t) stream;
#define DISP(N)                                                                                                     \
    case N:                                                                                                         \
        quantize_f16_kernel<N><<<grid, 256, 0, s>>>(x, bounds, tile_off, n, (uint8_t*) a4, gs, (int) cols, ld,      \
                                                    rows);                                                         \
        break
    switch (nbl) {
        DISP(1); DISP(2); DISP(3); DISP(4); DISP(5); DISP(6); DISP(7); DISP(8); DISP(9); DISP(10); DISP(11); DISP(12); DISP(13); DISP(14); DISP(15); DISP(16); DISP(17); DISP(18); DISP(19); DISP(20); DISP(21); DISP(22); DISP(23); DISP(24); DISP(25); DISP(26); DISP(27); DISP(28); DISP(29); DISP(30); DISP(31); DISP(32); DISP(33); DISP(34);
        default:
            basalt::log::error("basalt", "prefill fp4: %lld fp16 columns", (long long) cols);
            std::exit(1);
    }
#undef DISP
    ck(cudaGetLastError(), "quantize_f16");
}
void quantize_tokens_f16(const uint16_t* x, int64_t tokens, int64_t cols, int64_t ld, void* a4, float* gs,
                         void* stream) {
    if (tokens <= 0) return;
    launch_quantize<true, false>(x, nullptr, nullptr, nullptr, 0, a4, gs, cols, ld, tokens, (cudaStream_t) stream);
    ck(cudaGetLastError(), "quantize tokens f16");
}
void quantize_tokens(const float* x, int64_t tokens, int64_t cols, int64_t ld, void* a4, float* gs, void* stream,
                     bool two) {
    if (tokens <= 0) return;
    if (two) {
        if (cols % kKTile) {
            basalt::log::error("basalt", "prefill fp4: %lld token columns (two terms)", (long long) cols);
            std::exit(1);
        }
        launch_quantize<true, true>(x, nullptr, nullptr, nullptr, 0, a4, gs, cols, ld, tokens, (cudaStream_t) stream);
    } else {
        launch_quantize<true, false>(x, nullptr, nullptr, nullptr, 0, a4, gs, cols, ld, tokens, (cudaStream_t) stream);
    }
    ck(cudaGetLastError(), "quantize tokens");
}

void gather_tails(const Product& p, size_t tail_off, float* dst, void* stream) {
    GemmArgs a{};
    for (int j = 0; j < p.n; ++j) a.blob[j] = p.blob[j];
    tails_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(a, tail_off, p.n, dst);
    ck(cudaGetLastError(), "tails");
}

void run(const Product& p, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    if (p.base || p.blobs) {  // a layer's experts in one launch
        if (p.n <= 0 || p.blocks <= 0) return;
        if ((p.ids != nullptr) != p.swiglu || !p.blk_off) {
            basalt::log::error("basalt", "prefill fp4: a layer's experts need blk_off and token rows with the gate");
            std::exit(1);
        }
        if (p.w_cols % 64) {
            basalt::log::error("basalt", "prefill fp4: %lld weight columns", (long long) p.w_cols);
            std::exit(1);
        }
        GemmArgs a{};
        a.base = p.base; a.stride = p.stride; a.blobs = p.blobs; a.blk_off = p.blk_off;
        a.w_off = p.w_off; a.w_cols = (int) p.w_cols; a.half = (int)(p.w_rows / 2); a.n = p.n;
        a.a4 = (const uint8_t*) p.a4;
        a.a4s = p.ids ? (const uint8_t*) p.a4 + (size_t) p.tokens * (size_t)((p.two ? 2 : 1) * p.w_cols / 2) : nullptr;
        a.gs = p.gs; a.bounds = p.bounds; a.tile_off = p.tile_off; a.ids = p.ids;
        a.dst = p.dst; a.dst_f16 = p.dst_f16; a.ld_dst = p.ld_dst; a.tail_off = p.tail_off;
        a.dst_ids = p.dst_ids; a.cg = p.gate_softcap; a.cu = p.up_softcap; a.swiglu_limit = p.swiglu_limit;
        a.gelu = p.gelu ? 1 : 0; a.two = p.two; a.mode = p.ids ? 3 : 2;
        const dim3 grid((unsigned)(p.swiglu ? p.w_rows / 2 / 64 : p.w_rows / 64), (unsigned) p.blocks, 1);
        if (p.two && p.swiglu) {
            if (p.ids) gemm_kernel<true, true, true><<<grid, 128, 0, s>>>(a);
            else gemm_kernel<true, true, false><<<grid, 128, 0, s>>>(a);
        } else if (p.two) {
            if (p.ids) gemm_kernel<false, true, true><<<grid, 128, 0, s>>>(a);
            else gemm_kernel<false, true, false><<<grid, 128, 0, s>>>(a);
        } else if (p.swiglu) {
            if (p.ids) gemm_kernel<true, false, true><<<grid, 128, 0, s>>>(a);
            else gemm_kernel<true, false, false><<<grid, 128, 0, s>>>(a);
        } else {
            if (p.ids) gemm_kernel<false, false, true><<<grid, 128, 0, s>>>(a);
            else gemm_kernel<false, false, false><<<grid, 128, 0, s>>>(a);
        }
        ck(cudaGetLastError(), "gemm flat");
        return;
    }
    if (p.n <= 0 || p.max_rows <= 0) return;
    if ((p.ids != nullptr) != p.swiglu || p.gelu || p.w_cols % kKTile) {
        basalt::log::error("basalt", "prefill fp4: token rows go with the SwiGLU output only (whole k-tiles, no GELU)");
        std::exit(1);
    }
    GemmArgs a{};
    for (int j = 0; j < p.n; ++j) a.blob[j] = p.blob[j];
    a.w_off = p.w_off; a.w_cols = (int) p.w_cols; a.half = (int)(p.w_rows / 2);
    a.a4 = (const uint8_t*) p.a4;
    a.a4s = p.ids ? (const uint8_t*) p.a4 + (size_t) p.tokens * (size_t)(p.w_cols / 2) : nullptr;
    a.gs = p.gs; a.bounds = p.bounds; a.tile_off = p.tile_off; a.ids = p.ids;
    a.dst = p.dst; a.dst_f16 = p.dst_f16; a.ld_dst = p.ld_dst; a.tail_off = p.tail_off;
    a.mode = p.ids ? 1 : 0;
    const dim3 grid((unsigned)(p.swiglu ? p.w_rows / 2 / 64 : p.w_rows / 64),
                    (unsigned)((p.max_rows + 127) / 128), (unsigned) p.n);
    if (p.swiglu) {
        if (p.ids) gemm_kernel<true, false, true><<<grid, 128, 0, s>>>(a);
        else gemm_kernel<true, false, false><<<grid, 128, 0, s>>>(a);
    } else {
        if (p.ids) gemm_kernel<false, false, true><<<grid, 128, 0, s>>>(a);
        else gemm_kernel<false, false, false><<<grid, 128, 0, s>>>(a);
    }
    ck(cudaGetLastError(), "gemm");
}

int run_length(const Group& g, int i0, int64_t row_cap) {
    int n = 1;
    int64_t rows = g.bounds_host[i0 + 1] - g.bounds_host[i0];
    while (i0 + n < g.n && rows + (g.bounds_host[i0 + n + 1] - g.bounds_host[i0 + n]) <= row_cap) {
        rows += g.bounds_host[i0 + n + 1] - g.bounds_host[i0 + n];
        ++n;
    }
    return n;
}
void run_experts(const Group& g, int i0, int n, void* stream) {
    const int kN = g.n_embd, kFF = g.ff;
    if (kN <= 0 || kFF <= 0) {
        basalt::log::error("basalt", "prefill fp4: the group names no expert widths");
        std::exit(1);
    }
    const int32_t* bh = g.bounds_host + i0;
    const int64_t r0 = bh[0], nr = bh[n] - r0;
    int64_t maxr = 0;
    for (int i = 0; i < n; ++i) maxr = std::max<int64_t>(maxr, bh[i + 1] - bh[i]);
    Product gu;
    for (int i = 0; i < n; ++i) gu.blob[i] = g.blob[i0 + i];
    gu.w_off = 0; gu.w_rows = 2 * kFF; gu.w_cols = kN; gu.n = n;
    gu.a4 = g.a4x; gu.gs = g.gsx; gu.ids = g.ids; gu.tokens = g.tokens; gu.bounds = g.bounds_dev + i0;
    gu.swiglu = true; gu.tail_off = g.tail_off;
    gu.dst = g.h - r0 * kFF; gu.ld_dst = kFF; gu.max_rows = maxr;
    run(gu, stream);
    rebase(g.bounds_dev + i0, n, g.rel, stream);
    plan(g.rel, n, g.toh, stream);
    quantize(g.h, nullptr, g.rel, g.toh, n, g.a4h, g.gsh, kFF, kFF, nr, stream);
    Product dn;
    for (int i = 0; i < n; ++i) dn.blob[i] = gu.blob[i];
    dn.w_off = g.down_off; dn.w_rows = kN; dn.w_cols = kFF; dn.n = n;
    dn.a4 = g.a4h; dn.gs = g.gsh; dn.bounds = g.rel; dn.tile_off = g.toh;
    dn.dst = g.dm + r0 * kN; dn.ld_dst = kN; dn.max_rows = maxr;
    run(dn, stream);
}
int run_group(const Group& g, int64_t row_cap, void* stream) {
    int runs = 0;
    for (int i0 = 0; i0 < g.n;) {
        const int n = run_length(g, i0, row_cap);
        run_experts(g, i0, n, stream);
        i0 += n;
        ++runs;
    }
    return runs;
}

// phase 0: the whole batch; 1: gate/up and the down input's amax per row into amax_out;
// 2: the down input quantized with the amax of amax_in, and the down product (run_batches_tp)
void run_batch_phase(const Batch& b, void* stream, int phase, float* amax_out, const float* amax_in) {
    if (b.n <= 0 || b.total_rows <= 0) return;
    if (b.n > kMaxBatch) {
        basalt::log::error("basalt", "prefill fp4: batch of %d experts exceeds %d", b.n, kMaxBatch);
        std::exit(1);
    }
    const int kN = b.n_embd, kFF = b.ff;
    if (kN <= 0 || kFF <= 0) {
        basalt::log::error("basalt", "prefill fp4: the batch names no expert widths");
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const int64_t blocks = max_blocks(b.total_rows, b.n);
    const unsigned qblocks = (unsigned) std::min<int64_t>(1024, (b.total_rows + 7) / 8);
    const auto quantize_b = [&] {
        uint8_t* const a4 = (uint8_t*) b.a4h;
        if (kFF == 512)
            quantize_bf16_kernel<512><<<qblocks, 256, 0, s>>>(b.h_bf16, b.bounds, b.tile_off, b.n, a4, b.gsh, amax_out,
                                                              amax_in);
        else if (kFF == 256)
            quantize_bf16_kernel<256><<<qblocks, 256, 0, s>>>(b.h_bf16, b.bounds, b.tile_off, b.n, a4, b.gsh, amax_out,
                                                              amax_in);
        else
            quantize_bf16_kernel<640><<<qblocks, 256, 0, s>>>(b.h_bf16, b.bounds, b.tile_off, b.n, a4, b.gsh, amax_out,
                                                              amax_in);
        ck(cudaGetLastError(), "quantize_bf16");
    };
    if (phase != 2) {
        GemmArgs gu{};
        for (int j = 0; j < b.n; ++j) gu.blob[j] = b.blob[j];
        gu.w_off = 0; gu.w_cols = kN; gu.half = kFF; gu.n = b.n;
        gu.a4 = (const uint8_t*) b.a4x;
        gu.a4s = (const uint8_t*) b.a4x + (size_t) b.tokens * (size_t)(kN / 2);
        gu.gs = b.gsx; gu.bounds = b.bounds; gu.tile_off = b.tile_off; gu.blk_off = b.blk_off; gu.ids = b.ids;
        gu.dst_bf16 = b.h_bf16; gu.ld_dst = kFF; gu.tail_off = b.tail_off;
        gu.mode = 1;  // gather via blob[]; y is an upper bound, dead blocks return early
        gemm_kernel<true, false, true><<<dim3((unsigned)(kFF / 64), (unsigned)((b.total_rows + 127) / 128),
                                        (unsigned) b.n), 128, 0, s>>>(gu);
        ck(cudaGetLastError(), "batch gate/up");
    }
    quantize_b();
    if (phase == 1) return;
    GemmArgs dn{};
    for (int j = 0; j < b.n; ++j) dn.blob[j] = b.blob[j];
    dn.w_off = b.down_off; dn.w_cols = kFF; dn.half = kN / 2; dn.n = b.n;
    dn.a4 = (const uint8_t*) b.a4h; dn.gs = b.gsh;
    dn.bounds = b.bounds; dn.tile_off = b.tile_off; dn.blk_off = b.blk_off;
    dn.dst = b.dm; dn.dst_bf16 = b.dm16; dn.ld_dst = kN;
    dn.mode = 0;
    gemm_kernel<false, false, false><<<dim3((unsigned)(kN / 64), (unsigned)((b.total_rows + 127) / 128),
                                     (unsigned) b.n), 128, 0, s>>>(dn);
    ck(cudaGetLastError(), "batch down");
}

__global__ void tp_amax_scatter_kernel(const float* __restrict__ G, const int32_t* __restrict__ slot,
                                       float* __restrict__ out, int64_t rows) {
    const int64_t j = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= rows) return;
    const int32_t r = slot[j];
    out[j] = r >= 0 ? G[r] : 0.0f;
}
__global__ void tp_amax_gather_kernel(const float* __restrict__ buf, const int32_t* __restrict__ slot,
                                      float* __restrict__ G, int64_t rows) {
    const int64_t j = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= rows) return;
    const int32_t r = slot[j];
    if (r >= 0) G[r] = fmaxf(buf[j], buf[rows + j]);
}

bool tma_fits(int n_embd, int ff) { return n_embd % 128 == 0 && ff % 64 == 0; }
void run_batch(const Batch& b, void* stream) { run_batch_phase(b, stream, 0, nullptr, nullptr); }
void run_batches_tp(const Batch* bs, int nb, const TpAmax& h, void* stream) {
    if (nb <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    const int64_t rows = bs[0].total_rows;
    float* G = h.buf + 2 * rows + 4;
    cudaMemsetAsync(h.buf, 0, (size_t)(3 * rows + 4) * sizeof(float), s);
    for (int i = 0; i < nb; ++i) run_batch_phase(bs[i], stream, 1, G, nullptr);
    const unsigned nbk = (unsigned)((rows + 255) / 256);
    tp_amax_scatter_kernel<<<nbk, 256, 0, s>>>(G, h.slot, h.buf + (size_t) h.rank * rows, rows);
    h.exchange(h.user, h.buf, 2 * rows, stream);
    tp_amax_gather_kernel<<<nbk, 256, 0, s>>>(h.buf, h.slot, G, rows);
    for (int i = 0; i < nb; ++i) run_batch_phase(bs[i], stream, 2, nullptr, G);
}
void warm() { (void) cudaGetLastError(); }

}  // namespace basalt::prefill::fp4
