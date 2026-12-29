// src/prefill/moe_fp4_ada.cuh - NVFP4 MoE prefill via per-row symmetric int8 m16n8k32 tensor cores.
// Each expert's NVFP4 matrix is dequantized once per call into symmetric int8 rows with one FP32 scale per row,
// activations are stored as symmetric int8 rows with one FP32 scale per row, and the grouped GEMM accumulates
// pure int32 over K (same schedule as src/prefill/i8_gemm_ada.cuh). Row and token scales apply once at exit.
#pragma once

#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_fp4.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdlib>
#include <mutex>

namespace basalt::prefill::fp4 {
namespace {

constexpr int kAdaBT = 128;          // 2 x kTileTokens (matches plan_blocks_kernel / max_blocks)
constexpr int kAdaWide = 256;        // the rows of the FP8 kernel's blocks (blk_gate)
constexpr int kAdaBR = 128;          // 128 weight rows per CTA (64 gate + 64 up for SWIGLU)
constexpr int kAdaBK = 64;           // 64 K per cp.async stage (2 x k32 MMA steps)
constexpr int kAdaSt = 2;            // double-buffered stages
constexpr int kAdaWt = 2, kAdaWr = 4;
constexpr int kAdaThreads = kAdaWt * kAdaWr * 32;  // 256 (8 warps)
constexpr int kAdaWtok = kAdaBT / kAdaWt;          // 64 tokens per warp
constexpr int kAdaWrow = kAdaBR / kAdaWr;          // 32 rows per warp
constexpr int kAdaMt = kAdaWtok / 16;              // 4 token fragments per warp
constexpr int kAdaMr = kAdaWrow / 8;               // 4 row fragments per warp
constexpr int kAdaBlockBytes = 36;                 // NVFP4: 4 UE4M3 scales + 32 B E2M1 codes per 64 values

// UE4M3 scale byte as FP32 (sign bit ignored, NaN 0x7F/0xFF -> 0). Exact for normals and subnormals (no FTZ).
__device__ __forceinline__ float ada_ue4m3_f32(uint32_t sb) {
    const uint32_t a = sb & 127u;
    const uint32_t h = (a == 127u) ? 0u : (a << 7);
    return __half2float(__ushort_as_half((uint16_t) h)) * 256.0f;
}

__device__ __forceinline__ float ada_e2m1_f32(uint32_t c) {
    const uint32_t d = __byte_perm(0x03020100u, 0x0C080604u, c & 7u) & 0xFFu;
    const float mag = 0.5f * (float) d;
    return (c & 8u) ? -mag : mag;
}

__device__ __forceinline__ unsigned ada_su(const void* p) {
    return (unsigned) __cvta_generic_to_shared(p);
}
__device__ __forceinline__ void ada_ldsm2(unsigned& r0, unsigned& r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void ada_ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ada_cp16z(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 ::"r"(ada_su(dst)), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ int ada_sw(int row, int byte) {
    return row * kAdaBK + (byte ^ ((row & 3) << 4));
}
__device__ __forceinline__ void ada_mma_s8(int (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                           unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ------------------------------------------------------------------ planning

__global__ void plan_blocks_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ tile_off,
                                   int32_t* __restrict__ blk_off, int32_t* __restrict__ blk_wide,
                                   int4* __restrict__ map) {
    __shared__ int32_t ts[1024], bs[1024], ws[1024];
    const int j = threadIdx.x;
    const int cnt = j < n ? bounds[j + 1] - bounds[j] : 0;
    ts[j] = (cnt + kTileTokens - 1) / kTileTokens;
    bs[j] = (cnt + kAdaBT - 1) / kAdaBT;
    ws[j] = (cnt + kAdaWide - 1) / kAdaWide;
    __syncthreads();
    for (int o = 1; o < (int) blockDim.x; o <<= 1) {
        const int32_t a = j >= o ? ts[j - o] : 0, b = j >= o ? bs[j - o] : 0, w = j >= o ? ws[j - o] : 0;
        __syncthreads();
        ts[j] += a;
        bs[j] += b;
        ws[j] += w;
        __syncthreads();
    }
    if (j < n) {
        tile_off[j + 1] = ts[j];
        blk_off[j + 1] = bs[j];
        if (blk_wide) blk_wide[j + 1] = ws[j];
        if (map && cnt > 0) {   // an expert's wide blocks take even shares of its rows, in whole warps of 64
            const int nt = (cnt + kAdaWide - 1) / kAdaWide, per = ((cnt + nt - 1) / nt + 63) & ~63;
            for (int t = 0; t < nt; ++t) map[ws[j] - nt + t] = make_int4(j, bounds[j] + t * per, min(cnt - t * per, per), 0);
        }
    }
    if (j == 0) {
        tile_off[0] = 0;
        blk_off[0] = 0;
        if (blk_wide) blk_wide[0] = 0;
    }
}

__global__ void plan_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ tile_off) {
    if (threadIdx.x != 0) return;
    int t = 0;
    for (int j = 0; j < n; ++j) {
        tile_off[j] = t;
        t += (bounds[j + 1] - bounds[j] + kTileTokens - 1) / kTileTokens;
    }
    tile_off[n] = t;
}

__global__ void rebase_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ out) {
    const int i = threadIdx.x;
    if (i <= n) out[i] = bounds[i] - bounds[0];
}

// ------------------------------------------------------------------ activation quantizer (symmetric int8)

__device__ __forceinline__ float ada_load_elem(const float* p) { return *p; }
__device__ __forceinline__ float ada_load_elem(const uint16_t* p) { return __half2float(__ushort_as_half(*p)); }
__device__ __forceinline__ float4 ada_load4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ float4 ada_load4(const uint16_t* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ int8_t ada_q_i8(float v) {
    if (!isfinite(v)) return 0;
    int qi = __float2int_rn(v);
    qi = max(-127, min(127, qi));
    return (int8_t) qi;
}

// Compute per-row symmetric int8 scale and safe multiplier.
// For tiny finite amax (< 1e-36, where 127 / amax overflows FP32), pre-scale inputs by 2^64 before multiplying by inv.
// If amax is non-finite or s underflows to 0, both s and inv become 0 so quantized outputs stay finite.
__device__ __forceinline__ void ada_row_quant_params(float amax, float& s, float& x_scale, float& inv) {
    if (!isfinite(amax) || amax <= 0.0f) {
        s = 0.0f;
        x_scale = 1.0f;
        inv = 0.0f;
        return;
    }
    s = amax * (1.0f / 127.0f);
    if (s <= 0.0f || !isfinite(s)) {
        s = 0.0f;
        x_scale = 1.0f;
        inv = 0.0f;
        return;
    }
    const bool tiny = amax < 1e-36f;
    x_scale = tiny ? 1.8446744073709552e19f : 1.0f;  // 2^64
    inv = 127.0f / (amax * x_scale);
}

template <class In>
__global__ void ada_quantize_i8_kernel(const In* __restrict__ x, const int32_t* __restrict__ ids,
                                       int64_t rows, int cols, int64_t ld, int8_t* __restrict__ out,
                                       float* __restrict__ gs) {
    const int64_t r = blockIdx.x;
    if (r >= rows) return;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int64_t sr = ids ? (int64_t) ids[r] : r;
    const In* src = x + sr * ld;
    const int n4 = cols >> 2;
    const bool aligned = ((reinterpret_cast<uintptr_t>(src) & (sizeof(In) * 4 - 1)) == 0) && ((cols & 3) == 0);

    float amax = 0.0f;
    if (aligned) {
        for (int c4 = tid; c4 < n4; c4 += 256) {
            const float4 v = ada_load4(src + (c4 << 2));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    } else {
        for (int c = tid; c < cols; c += 256) amax = fmaxf(amax, fabsf(ada_load_elem(src + c)));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    __shared__ float smax[8];
    if (lane == 0) smax[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float w = lane < 8 ? smax[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) w = fmaxf(w, __shfl_xor_sync(0xffffffffu, w, o));
        if (lane == 0) smax[0] = w;
    }
    __syncthreads();

    const float row_amax = smax[0];
    float s, x_scale, inv;
    ada_row_quant_params(row_amax, s, x_scale, inv);
    if (tid == 0 && gs) gs[r] = s;

    int8_t* dst = out + r * (int64_t) cols;
    if (aligned) {
        for (int c4 = tid; c4 < n4; c4 += 256) {
            const float4 v = ada_load4(src + (c4 << 2));
            const auto q = [&](float val) -> int8_t { return ada_q_i8((val * x_scale) * inv); };
            *reinterpret_cast<char4*>(dst + (c4 << 2)) = make_char4(q(v.x), q(v.y), q(v.z), q(v.w));
        }
    } else {
        for (int c4 = tid; c4 < n4; c4 += 256) {
            const int c = c4 << 2;
            const auto q = [&](int j) -> int8_t {
                return ada_q_i8((ada_load_elem(src + c + j) * x_scale) * inv);
            };
            *reinterpret_cast<char4*>(dst + c) = make_char4(q(0), q(1), q(2), q(3));
        }
    }
}

// ------------------------------------------------------------------ NVFP4 -> symmetric int8 weight converter

struct AdaDeqArgs {
    const uint8_t* blob[kMaxExperts];
    const uint8_t* base;
    const unsigned long long* blobs;
    size_t stride, w_off;
    int8_t* out_w;
    float* out_s;
    int w_rows, w_cols, n;
};

__device__ __forceinline__ uint32_t ada_pack4_i8(float v0, float v1, float v2, float v3) {
    return (uint32_t) (uint8_t) ada_q_i8(v0) |
           ((uint32_t) (uint8_t) ada_q_i8(v1) << 8) |
           ((uint32_t) (uint8_t) ada_q_i8(v2) << 16) |
           ((uint32_t) (uint8_t) ada_q_i8(v3) << 24);
}

// One warp per weight row (4 warps per CTA). For w_cols <= 2048 (nblk <= 32), each lane keeps its 36-byte NVFP4 block
// entirely in registers across the amax reduction and write-out (single global read, coalesced uint4 writes).
__global__ void ada_dequant_nvfp4_to_i8_kernel(const AdaDeqArgs a) {
    const int lane = (int) threadIdx.x & 31;
    const int warp = (int) threadIdx.x >> 5;
    const int row = (int) blockIdx.x * 4 + warp;
    const int j = (int) blockIdx.y;
    if (row >= a.w_rows || j >= a.n) return;

    const int nblk = a.w_cols / 64;
    const size_t row_bytes = (size_t) nblk * kAdaBlockBytes;
    const uint8_t* blob = a.blobs ? (const uint8_t*) a.blobs[j]
                        : a.base  ? a.base + (size_t) j * a.stride
                                  : a.blob[j];
    const uint8_t* src_row = blob + a.w_off + (size_t) row * row_bytes;
    int8_t* dst_row = a.out_w + ((size_t) j * (size_t) a.w_rows + (size_t) row) * (size_t) a.w_cols;
    float* dst_s = a.out_s + (size_t) j * (size_t) a.w_rows + (size_t) row;

    if (nblk <= 32) {
        uint32_t sw = 0, c[8] = {};
        float amax = 0.0f;
        float sc[4] = {};
        if (lane < nblk) {
            const uint32_t* w = reinterpret_cast<const uint32_t*>(src_row + (size_t) lane * kAdaBlockBytes);
            sw = w[0];
#pragma unroll
            for (int i = 0; i < 8; ++i) c[i] = w[1 + i];
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                sc[sb] = ada_ue4m3_f32((sw >> (8 * sb)) & 0xFFu);
                const uint32_t w0 = c[2 * sb], w1 = c[2 * sb + 1];
                uint32_t m = 0;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t x0 = (w0 >> (8 * b)) & 0xFFu;
                    const uint32_t x1 = (w1 >> (8 * b)) & 0xFFu;
                    m = max(m, max(x0 & 7u, (x0 >> 4) & 7u));
                    m = max(m, max(x1 & 7u, (x1 >> 4) & 7u));
                }
                amax = fmaxf(amax, sc[sb] * fabsf(ada_e2m1_f32(m)));
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        float s, x_scale, inv;
        ada_row_quant_params(amax, s, x_scale, inv);
        if (lane == 0) *dst_s = s;
        if (lane < nblk) {
            uint4* out16 = reinterpret_cast<uint4*>(dst_row + lane * 64);
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const float k = sc[sb] * inv;
                const uint32_t w0 = c[2 * sb], w1 = c[2 * sb + 1];
                const uint32_t p0 = ada_pack4_i8(
                    (ada_e2m1_f32(w0 & 15u) * x_scale) * k, (ada_e2m1_f32((w0 >> 8) & 15u) * x_scale) * k,
                    (ada_e2m1_f32((w0 >> 16) & 15u) * x_scale) * k, (ada_e2m1_f32((w0 >> 24) & 15u) * x_scale) * k);
                const uint32_t p1 = ada_pack4_i8(
                    (ada_e2m1_f32(w1 & 15u) * x_scale) * k, (ada_e2m1_f32((w1 >> 8) & 15u) * x_scale) * k,
                    (ada_e2m1_f32((w1 >> 16) & 15u) * x_scale) * k, (ada_e2m1_f32((w1 >> 24) & 15u) * x_scale) * k);
                const uint32_t p2 = ada_pack4_i8(
                    (ada_e2m1_f32((w0 >> 4) & 15u) * x_scale) * k, (ada_e2m1_f32((w0 >> 12) & 15u) * x_scale) * k,
                    (ada_e2m1_f32((w0 >> 20) & 15u) * x_scale) * k, (ada_e2m1_f32((w0 >> 28) & 15u) * x_scale) * k);
                const uint32_t p3 = ada_pack4_i8(
                    (ada_e2m1_f32((w1 >> 4) & 15u) * x_scale) * k, (ada_e2m1_f32((w1 >> 12) & 15u) * x_scale) * k,
                    (ada_e2m1_f32((w1 >> 20) & 15u) * x_scale) * k, (ada_e2m1_f32((w1 >> 28) & 15u) * x_scale) * k);
                out16[sb] = make_uint4(p0, p1, p2, p3);
            }
        }
    } else {
        float amax = 0.0f;
        for (int blk = lane; blk < nblk; blk += 32) {
            const uint32_t* w = reinterpret_cast<const uint32_t*>(src_row + (size_t) blk * kAdaBlockBytes);
            const uint32_t sw = w[0];
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const float sc = ada_ue4m3_f32((sw >> (8 * sb)) & 0xFFu);
                const uint32_t w0 = w[1 + 2 * sb], w1 = w[2 + 2 * sb];
                uint32_t m = 0;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t x0 = (w0 >> (8 * b)) & 0xFFu;
                    const uint32_t x1 = (w1 >> (8 * b)) & 0xFFu;
                    m = max(m, max(x0 & 7u, (x0 >> 4) & 7u));
                    m = max(m, max(x1 & 7u, (x1 >> 4) & 7u));
                }
                amax = fmaxf(amax, sc * fabsf(ada_e2m1_f32(m)));
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        float s, x_scale, inv;
        ada_row_quant_params(amax, s, x_scale, inv);
        if (lane == 0) *dst_s = s;
        for (int blk = lane; blk < nblk; blk += 32) {
            const uint32_t* w = reinterpret_cast<const uint32_t*>(src_row + (size_t) blk * kAdaBlockBytes);
            const uint32_t sw = w[0];
            uint4* out16 = reinterpret_cast<uint4*>(dst_row + blk * 64);
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const float k = ada_ue4m3_f32((sw >> (8 * sb)) & 0xFFu) * inv;
                const uint32_t w0 = w[1 + 2 * sb], w1 = w[2 + 2 * sb];
                const uint32_t p0 = ada_pack4_i8(
                    (ada_e2m1_f32(w0 & 15u) * x_scale) * k, (ada_e2m1_f32((w0 >> 8) & 15u) * x_scale) * k,
                    (ada_e2m1_f32((w0 >> 16) & 15u) * x_scale) * k, (ada_e2m1_f32((w0 >> 24) & 15u) * x_scale) * k);
                const uint32_t p1 = ada_pack4_i8(
                    (ada_e2m1_f32(w1 & 15u) * x_scale) * k, (ada_e2m1_f32((w1 >> 8) & 15u) * x_scale) * k,
                    (ada_e2m1_f32((w1 >> 16) & 15u) * x_scale) * k, (ada_e2m1_f32((w1 >> 24) & 15u) * x_scale) * k);
                const uint32_t p2 = ada_pack4_i8(
                    (ada_e2m1_f32((w0 >> 4) & 15u) * x_scale) * k, (ada_e2m1_f32((w0 >> 12) & 15u) * x_scale) * k,
                    (ada_e2m1_f32((w0 >> 20) & 15u) * x_scale) * k, (ada_e2m1_f32((w0 >> 28) & 15u) * x_scale) * k);
                const uint32_t p3 = ada_pack4_i8(
                    (ada_e2m1_f32((w1 >> 4) & 15u) * x_scale) * k, (ada_e2m1_f32((w1 >> 12) & 15u) * x_scale) * k,
                    (ada_e2m1_f32((w1 >> 20) & 15u) * x_scale) * k, (ada_e2m1_f32((w1 >> 28) & 15u) * x_scale) * k);
                out16[sb] = make_uint4(p0, p1, p2, p3);
            }
        }
    }
}

// ------------------------------------------------------------------ epilogue ops

struct AdaGemmArgs {
    const uint8_t* blob[kMaxExperts];
    const uint8_t* base;
    const unsigned long long* blobs;
    size_t stride, tail_off;
    const int8_t* act;
    const float* gs;
    const int8_t* w_i8;
    const float* w_s;
    const int32_t *bounds, *blk_off, *ids, *dst_ids;
    float* dst;
    uint16_t* dst_f16;
    int64_t ld_dst;
    int n, e0, e1, w_rows, w_cols, half;
    float cg, cu, swiglu_limit;
    bool gelu;
};

__device__ __forceinline__ float ada_fast_tanh(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ float ada_fast_sigmoid(float x) {
    float t, e, d, r;
    asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(x));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return r;
}
__device__ __forceinline__ float ada_gelu_gate(float g, float u, float4 s) {
    g *= s.x;
    return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))) * (u * s.y) * s.z;
}
__device__ __forceinline__ float ada_swiglu_cap(float g, float u, float4 s, float cg, float cu, float inv_cg, float inv_cu) {
    g *= s.x;
    u *= s.y;
    const float tg = cg > 0.0f ? cg * ada_fast_tanh(g * inv_cg) : g;
    const float tu = cu > 0.0f ? cu * ada_fast_tanh(u * inv_cu) : u;
    const float sig = ada_fast_sigmoid(g);
    return __fmul_rn(__fmul_rn(tg, sig), tu) * s.z;
}
__device__ __forceinline__ float ada_swiglu_clamped(float g, float u, float4 s, float limit) {
    g *= s.x;
    u *= s.y;
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
    return __fmul_rn(__fdividef(g, 1.0f + expf(-g)), u) * s.z;
}
__device__ __forceinline__ float ada_swiglu_plain(float g, float u, float4 s) {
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

__global__ void ada_tails_kernel(AdaGemmArgs a, size_t tail_off, int n, float* dst) {
    const int j = threadIdx.x;
    if (j < n) *(float4*) (dst + 4 * j) = *(const float4*) (a.blob[j] + tail_off);
}

// ------------------------------------------------------------------ pure-int32 m16n8k32 GEMM kernel

// Mirrors src/prefill/i8_gemm_ada.cuh: 128 tokens x 128 rows, 2-stage cp.async16 ring (32.5 KiB smem),
// 8 warps (2 token x 4 row), pure int32 accumulation over all K, row/token scales applied once at exit.
template <bool GATHER, bool SWIGLU>
__global__ __launch_bounds__(kAdaThreads) void ada_i8_gemm_kernel(const AdaGemmArgs a) {
    __shared__ __align__(128) unsigned char act_s[kAdaSt * kAdaBT * kAdaBK];
    __shared__ __align__(128) unsigned char w_s[kAdaSt * kAdaBR * kAdaBK];
    __shared__ int32_t tok_s[kAdaBT];

    int j, tp;
    if (a.blk_off) {
        const int blk_lo = a.blk_off[a.e0];
        const int blk_hi = a.blk_off[a.e1];
        const int y = blk_lo + (int) blockIdx.y;
        if (y >= blk_hi) return;
        int lo = a.e0, hi = a.e1;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (a.blk_off[mid] <= y) lo = mid; else hi = mid;
        }
        j = lo;
        tp = y - a.blk_off[lo];
    } else {
        j = blockIdx.z;
        tp = blockIdx.y;
    }
    const int rb = blockIdx.x;
    const int cnt = a.bounds[j + 1] - a.bounds[j], first = tp * kAdaBT;
    if (first >= cnt) return;
    const int ntiles = first + kTileTokens < cnt ? 2 : 1;
    const int brow0 = a.bounds[j] + first;
    const int valid_rows = min(kAdaBT, cnt - first);

    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wtk = warp / kAdaWr, wrw = warp % kAdaWr;
    const bool live = wtk < ntiles;

    if constexpr (GATHER) {
        if (tid < valid_rows) tok_s[tid] = a.ids[brow0 + tid];
        __syncthreads();
    }

    const size_t w_idx = (size_t) (j - a.e0);
    const int8_t* w_base = a.w_i8 + w_idx * (size_t) a.w_rows * (size_t) a.w_cols;
    const float* ws_base = a.w_s + w_idx * (size_t) a.w_rows;
    const int k_tiles = a.w_cols / kAdaBK;
    const int row0 = SWIGLU ? rb * 64 : rb * kAdaBR;

    auto issue_stage = [&](int kt, int st) {
        unsigned char* const as = act_s + st * kAdaBT * kAdaBK;
        unsigned char* const ws = w_s + st * kAdaBR * kAdaBK;
        const int k0 = kt * kAdaBK;
        constexpr int ROW_CHUNKS = kAdaBK / 16;   // 4
        const int a_chunks = (ntiles * kTileTokens) * ROW_CHUNKS;
        for (int idx = tid; idx < a_chunks; idx += kAdaThreads) {
            const int r = idx / ROW_CHUNKS, c = (idx % ROW_CHUNKS) * 16;
            const bool ok = r < valid_rows;
            const int src_row = GATHER ? (ok ? tok_s[r] : 0) : (brow0 + (ok ? r : 0));
            ada_cp16z(as + ada_sw(r, c), a.act + (int64_t) src_row * a.w_cols + k0 + c, ok ? 16 : 0);
        }
        constexpr int W_CHUNKS = (kAdaBR * kAdaBK) / 16;
        for (int idx = tid; idx < W_CHUNKS; idx += kAdaThreads) {
            const int r = idx / ROW_CHUNKS, c = (idx % ROW_CHUNKS) * 16;
            const int wr = SWIGLU ? ((r >> 6) ? a.half + row0 + (r & 63) : row0 + (r & 63)) : (row0 + r);
            ada_cp16z(ws + ada_sw(r, c), w_base + (int64_t) wr * a.w_cols + k0 + c, 16);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    int acc[kAdaMt][kAdaMr][4] = {};
    const int am = lane >> 3, a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
    const int b_row = lane & 7, b_col = ((lane >> 3) & 1) * 16;

    if (k_tiles > 0) issue_stage(0, 0);
    for (int kt = 0; kt < k_tiles; ++kt) {
        if (kt + 1 < k_tiles) {
            issue_stage(kt + 1, (kt + 1) & 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        if (live) {
            const int st = kt & 1;
            const unsigned char* const as = act_s + st * kAdaBT * kAdaBK;
            const unsigned char* const ws = w_s + st * kAdaBR * kAdaBK;
#pragma unroll
            for (int ks = 0; ks < kAdaBK / 32; ++ks) {
                unsigned af[kAdaMt][4], bf[kAdaMr][2];
#pragma unroll
                for (int mt = 0; mt < kAdaMt; ++mt)
                    ada_ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                              ada_su(as + ada_sw(wtk * kAdaWtok + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
                for (int mr = 0; mr < kAdaMr; ++mr) {
                    const int br = SWIGLU ? ((mr >> 1) * 64 + wrw * 16 + (mr & 1) * 8) : (wrw * kAdaWrow + mr * 8);
                    ada_ldsm2(bf[mr][0], bf[mr][1],
                              ada_su(ws + ada_sw(br + b_row, ks * 32 + b_col)));
                }
#pragma unroll
                for (int mt = 0; mt < kAdaMt; ++mt)
#pragma unroll
                    for (int mr = 0; mr < kAdaMr; ++mr)
                        ada_mma_s8(acc[mt][mr], af[mt][0], af[mt][1], af[mt][2], af[mt][3], bf[mr][0], bf[mr][1]);
            }
        }
        __syncthreads();
    }

    if (!live) return;

    const int g8 = lane >> 2, quad = lane & 3;
    if constexpr (SWIGLU) {
        const uint8_t* blob = a.blobs ? (const uint8_t*) a.blobs[j]
                            : a.base  ? a.base + (size_t) j * a.stride
                                      : a.blob[j];
        const float4 tail = *reinterpret_cast<const float4*>(blob + a.tail_off);
        const bool sc = a.cg > 0.0f || a.cu > 0.0f;
        const float inv_cg = a.cg > 0.0f ? 1.0f / a.cg : 0.0f, inv_cu = a.cu > 0.0f ? 1.0f / a.cu : 0.0f;
#pragma unroll
        for (int mt = 0; mt < kAdaMt; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = wtk * kAdaWtok + mt * 16 + g8 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
                const int64_t sc_row = GATHER ? (int64_t) tok_s[lr] : (int64_t) (brow0 + lr);
                const float sa = a.gs ? a.gs[sc_row] : 1.0f;
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int col = row0 + wrw * 16 + r * 8 + 2 * quad;
                    const float2 sg = __ldg(reinterpret_cast<const float2*>(ws_base + col));
                    const float2 su = __ldg(reinterpret_cast<const float2*>(ws_base + a.half + col));
                    const float g0 = __fmul_rn(__fmul_rn((float) acc[mt][r][2 * h], sa), sg.x);
                    const float g1 = __fmul_rn(__fmul_rn((float) acc[mt][r][2 * h + 1], sa), sg.y);
                    const float u0 = __fmul_rn(__fmul_rn((float) acc[mt][r + 2][2 * h], sa), su.x);
                    const float u1 = __fmul_rn(__fmul_rn((float) acc[mt][r + 2][2 * h + 1], sa), su.y);
                    float v0, v1;
                    if (a.gelu) {
                        v0 = ada_gelu_gate(g0, u0, tail);
                        v1 = ada_gelu_gate(g1, u1, tail);
                    } else if (a.swiglu_limit > 0.0f) {
                        v0 = ada_swiglu_clamped(g0, u0, tail, a.swiglu_limit);
                        v1 = ada_swiglu_clamped(g1, u1, tail, a.swiglu_limit);
                    } else if (sc) {
                        v0 = ada_swiglu_cap(g0, u0, tail, a.cg, a.cu, inv_cg, inv_cu);
                        v1 = ada_swiglu_cap(g1, u1, tail, a.cg, a.cu, inv_cg, inv_cu);
                    } else {
                        v0 = ada_swiglu_plain(g0, u0, tail);
                        v1 = ada_swiglu_plain(g1, u1, tail);
                    }
                    if (a.dst_f16)
                        *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
        }
    } else {
#pragma unroll
        for (int mt = 0; mt < kAdaMt; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = wtk * kAdaWtok + mt * 16 + g8 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
                const int64_t sc_row = GATHER ? (int64_t) tok_s[lr] : (int64_t) (brow0 + lr);
                const float sa = a.gs ? a.gs[sc_row] : 1.0f;
#pragma unroll
                for (int mr = 0; mr < kAdaMr; ++mr) {
                    const int col = row0 + wrw * kAdaWrow + mr * 8 + 2 * quad;
                    const float2 sw2 = __ldg(reinterpret_cast<const float2*>(ws_base + col));
                    const float v0 = __fmul_rn(__fmul_rn((float) acc[mt][mr][2 * h], sa), sw2.x);
                    const float v1 = __fmul_rn(__fmul_rn((float) acc[mt][mr][2 * h + 1], sa), sw2.y);
                    if (a.dst_f16)
                        *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
        }
    }
}

// Per-device reusable scratch for dequantized int8 expert weights and row scales.
struct AdaI8Scratch {
    int8_t* w = nullptr;
    float* s = nullptr;
    size_t w_cap = 0;
    size_t s_cap = 0;
};

constexpr size_t kAdaMaxScratchBytes = (size_t) (256u << 20);

AdaI8Scratch& ada_i8_scratch(int dev, size_t w_need, size_t s_need) {
    if (w_need > kAdaMaxScratchBytes) {
        basalt::log::error("basalt", "prefill fp4: int8 expert scratch %zu B exceeds %zu B cap", w_need, kAdaMaxScratchBytes);
        core::end_engine(1);
    }
    static std::mutex mu;
    static AdaI8Scratch cache[64];
    std::lock_guard<std::mutex> lk(mu);
    AdaI8Scratch& sc = cache[dev];
    if (w_need > sc.w_cap) {
        if (sc.w) cudaFree(sc.w);
        sc.w_cap = std::max(w_need, (size_t) (32u << 20));
        ck(cudaMalloc(&sc.w, sc.w_cap), "ada i8 scratch w");
    }
    if (s_need > sc.s_cap) {
        if (sc.s) cudaFree(sc.s);
        sc.s_cap = std::max(s_need, (size_t) (256u << 10));
        ck(cudaMalloc(&sc.s, sc.s_cap), "ada i8 scratch s");
    }
    return sc;
}

template <bool SWIGLU>
__device__ __forceinline__ int ada_b_tile_row(int warp_n, int r) {
    return SWIGLU ? (r < 2 ? warp_n * 16 + r * 8 : 64 + warp_n * 16 + (r - 2) * 8) : warp_n * 32 + r * 8;
}

#if BASALT_CUDA_CC >= 89
#include "moe_fp8_ada.cuh"
#endif

}  // namespace

size_t a4_bytes(int64_t rows, int64_t cols, int) { return (size_t) rows * (size_t) cols; }
size_t scale_count(int64_t rows, int experts) { return (size_t) ((rows + kTileTokens - 1) / kTileTokens + experts) * kTileTokens; }
size_t token_bytes(int64_t tokens, int64_t cols) { return (size_t) tokens * (size_t) cols; }

void plan(const int32_t* bounds, int n, int32_t* tile_off, void* stream) {
    if (n <= 0) return;
    plan_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(bounds, n, tile_off);
    ck(cudaGetLastError(), "plan");
}
size_t batch_h_bytes(int64_t rows, int ff, int) { return (size_t) rows * (size_t) ff; }
size_t map_bytes(int64_t rows, int n) { return (size_t) (rows / kAdaWide + n) * 16; }
void plan_blocks(const int32_t* bounds, int n, int32_t* tile_off, int32_t* blk_off, void* stream, int32_t* blk_gate, void* map) {
    if (n <= 0 || n > 1024) {
        basalt::log::error("basalt", "prefill fp4: plan_blocks supports 1..1024 experts (got %d)", n);
        std::exit(1);
    }
    int p2 = 1;
    while (p2 < n) p2 <<= 1;
    plan_blocks_kernel<<<1, p2, 0, (cudaStream_t) stream>>>(bounds, n, tile_off, blk_off, blk_gate, static_cast<int4*>(map));
    ck(cudaGetLastError(), "plan_blocks");
}
void rebase(const int32_t* bounds, int n, int32_t* out, void* stream) {
    rebase_kernel<<<1, n + 1, 0, (cudaStream_t) stream>>>(bounds, n, out);
    ck(cudaGetLastError(), "rebase");
}
void quantize(const float* x, const int32_t* ids, const int32_t*, const int32_t*, int, void* a4, float* gs,
              int64_t cols, int64_t ld, int64_t rows, void* stream, bool) {
    if (rows <= 0) return;
    ada_quantize_i8_kernel<float><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(
        x, ids, rows, (int) cols, ld, static_cast<int8_t*>(a4), gs);
    ck(cudaGetLastError(), "quantize");
}
void quantize_f16(const uint16_t* x, const int32_t*, const int32_t*, int, void* a4, float* gs,
                  int64_t cols, int64_t ld, int64_t rows, void* stream) {
    if (rows <= 0) return;
    ada_quantize_i8_kernel<uint16_t><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(
        x, nullptr, rows, (int) cols, ld, static_cast<int8_t*>(a4), gs);
    ck(cudaGetLastError(), "quantize_f16");
}
void quantize_tokens(const float* x, int64_t tokens, int64_t cols, int64_t ld, void* a4, float* gs, void* stream, bool) {
    if (tokens <= 0) return;
    ada_quantize_i8_kernel<float><<<(unsigned) tokens, 256, 0, (cudaStream_t) stream>>>(
        x, nullptr, tokens, (int) cols, ld, static_cast<int8_t*>(a4), gs);
    ck(cudaGetLastError(), "quantize tokens");
}
void quantize_tokens_f16(const uint16_t* x, int64_t tokens, int64_t cols, int64_t ld, void* a4, float* gs, void* stream) {
    if (tokens <= 0) return;
    ada_quantize_i8_kernel<uint16_t><<<(unsigned) tokens, 256, 0, (cudaStream_t) stream>>>(
        x, nullptr, tokens, (int) cols, ld, static_cast<int8_t*>(a4), gs);
    ck(cudaGetLastError(), "quantize tokens f16");
}
void gather_tails(const Product& p, size_t tail_off, float* dst, void* stream) {
    if (p.n <= 0) return;
    if (p.n > kMaxExperts) {
        basalt::log::error("basalt", "prefill fp4: gather_tails supports 1..%d experts (got %d)", kMaxExperts, p.n);
        std::exit(1);
    }
    AdaGemmArgs a{};
    for (int j = 0; j < p.n; ++j) a.blob[j] = p.blob[j];
    ada_tails_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(a, tail_off, p.n, dst);
    ck(cudaGetLastError(), "tails");
}
void run(const Product& p, void* stream) {
    const bool flat = p.base != nullptr || p.blobs != nullptr;
    if (flat) {
        if (p.n <= 0 || p.blocks <= 0) return;
        if (p.w_rows % kAdaBR != 0 || p.w_cols % 64 != 0 || p.n > 1024 || (p.ids != nullptr) != p.swiglu || !p.blk_off) {
            basalt::log::error("basalt", "prefill fp4: bad Ada shape [%lld x %lld] n=%d",
                               (long long) p.w_rows, (long long) p.w_cols, p.n);
            std::exit(1);
        }
    } else {
        if (p.n <= 0 || p.max_rows <= 0) return;
        if (p.w_rows % kAdaBR != 0 || p.w_cols % 64 != 0 || p.n > kMaxExperts || (p.ids != nullptr) != p.swiglu) {
            basalt::log::error("basalt", "prefill fp4: bad Ada blob shape [%lld x %lld] n=%d",
                               (long long) p.w_rows, (long long) p.w_cols, p.n);
            std::exit(1);
        }
    }
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    if (dev < 0 || dev >= 64) {
        basalt::log::error("basalt", "prefill fp4: device %d out of range", dev);
        std::exit(1);
    }
    const size_t one_w = (size_t) p.w_rows * (size_t) p.w_cols;
    const size_t one_s = (size_t) p.w_rows * sizeof(float);
    const int max_chunk = std::max(1, (int) std::min<size_t>((size_t) p.n, kAdaMaxScratchBytes / one_w));
    const size_t w_need = (size_t) max_chunk * one_w;
    const size_t s_need = (size_t) max_chunk * one_s;
    AdaI8Scratch& sc = ada_i8_scratch(dev, w_need, s_need);

    cudaStream_t s = (cudaStream_t) stream;
    for (int e0 = 0; e0 < p.n; e0 += max_chunk) {
        const int chunk_n = std::min(max_chunk, p.n - e0);
        AdaDeqArgs da{};
        if (!flat) {
            for (int j = 0; j < chunk_n; ++j) da.blob[j] = p.blob[e0 + j];
        }
        da.base = p.base ? p.base + (size_t) e0 * p.stride : nullptr;
        da.blobs = p.blobs ? p.blobs + e0 : nullptr;
        da.stride = p.stride;
        da.w_off = p.w_off;
        da.out_w = sc.w;
        da.out_s = sc.s;
        da.w_rows = (int) p.w_rows;
        da.w_cols = (int) p.w_cols;
        da.n = chunk_n;
        const dim3 dgrid((unsigned) ((p.w_rows + 3) / 4), (unsigned) chunk_n);
        ada_dequant_nvfp4_to_i8_kernel<<<dgrid, 128, 0, s>>>(da);
        ck(cudaGetLastError(), "ada dequant i8");

        AdaGemmArgs a{};
        if (!flat) {
            for (int j = 0; j < chunk_n; ++j) a.blob[j] = p.blob[e0 + j];
        }
        a.base = p.base;
        a.blobs = p.blobs;
        a.stride = p.stride;
        a.tail_off = p.tail_off;
        a.act = static_cast<const int8_t*>(p.a4);
        a.gs = p.gs;
        a.w_i8 = sc.w;
        a.w_s = sc.s;
        a.bounds = flat ? p.bounds : (p.bounds + e0);
        a.blk_off = flat ? p.blk_off : nullptr;
        a.ids = p.ids;
        a.dst_ids = p.dst_ids;
        a.dst = p.dst;
        a.dst_f16 = p.dst_f16;
        a.ld_dst = p.ld_dst;
        a.n = flat ? p.n : chunk_n;
        a.e0 = flat ? e0 : 0;
        a.e1 = flat ? (e0 + chunk_n) : chunk_n;
        a.w_rows = (int) p.w_rows;
        a.w_cols = (int) p.w_cols;
        a.half = (int) (p.w_rows / 2);
        a.cg = p.gate_softcap;
        a.cu = p.up_softcap;
        a.swiglu_limit = p.swiglu_limit;
        a.gelu = p.gelu;
        const dim3 grid = flat ? dim3((unsigned) (p.w_rows / kAdaBR), (unsigned) p.blocks)
                               : dim3((unsigned) (p.w_rows / kAdaBR), (unsigned) ((p.max_rows + kAdaBT - 1) / kAdaBT),
                                      (unsigned) chunk_n);
        if (p.ids && p.swiglu)       ada_i8_gemm_kernel<true, true><<<grid, kAdaThreads, 0, s>>>(a);
        else if (!p.ids && p.swiglu) ada_i8_gemm_kernel<false, true><<<grid, kAdaThreads, 0, s>>>(a);
        else if (p.ids && !p.swiglu) ada_i8_gemm_kernel<true, false><<<grid, kAdaThreads, 0, s>>>(a);
        else                         ada_i8_gemm_kernel<false, false><<<grid, kAdaThreads, 0, s>>>(a);
        ck(cudaGetLastError(), "ada i8 gemm");
    }
}
int run_length(const Group& g, int i0, int64_t row_cap) {
    int max_n = kMaxExperts;
    if (g.n_embd > 0 && g.ff > 0) {
        const size_t one_gu = (size_t) (2 * g.ff) * (size_t) g.n_embd;
        const size_t one_dn = (size_t) g.n_embd * (size_t) g.ff;
        const size_t one_w = std::max(one_gu, one_dn);
        if (one_w > 0) max_n = std::max(1, (int) std::min<size_t>((size_t) kMaxExperts, kAdaMaxScratchBytes / one_w));
    }
    int n = 1;
    int64_t rows = g.bounds_host[i0 + 1] - g.bounds_host[i0];
    while (i0 + n < g.n && n < max_n && rows + (g.bounds_host[i0 + n + 1] - g.bounds_host[i0 + n]) <= row_cap) {
        rows += g.bounds_host[i0 + n + 1] - g.bounds_host[i0 + n];
        ++n;
    }
    return n;
}
bool group_h_f16() { return true; }
void run_experts(const Group& g, int i0, int n, void* stream) {
    const int64_t kN = g.n_embd, kFF = g.ff;
    if (kN <= 0 || kFF <= 0) { basalt::log::error("basalt", "prefill fp4: the group names no expert widths"); std::exit(1); }
    const int32_t* bh = g.bounds_host + i0;
    const int64_t r0 = bh[0];
    int64_t maxr = 0, run_rows = 0;
    for (int i = 0; i < n; ++i) {
        const int64_t cnt = bh[i + 1] - bh[i];
        maxr = std::max<int64_t>(maxr, cnt);
        run_rows += cnt;
    }
    uint16_t* h16 = reinterpret_cast<uint16_t*>(g.h);
    Product gu;
    for (int i = 0; i < n; ++i) gu.blob[i] = g.blob[i0 + i];
    gu.w_off = 0; gu.w_rows = 2 * kFF; gu.w_cols = kN; gu.n = n;
    gu.a4 = g.a4x; gu.gs = g.gsx; gu.ids = g.ids; gu.tokens = g.tokens; gu.bounds = g.bounds_dev + i0;
    gu.swiglu = true; gu.tail_off = g.tail_off;
    gu.dst_f16 = h16 - r0 * kFF; gu.ld_dst = kFF; gu.max_rows = maxr;
    run(gu, stream);
    rebase(g.bounds_dev + i0, n, g.rel, stream);
    quantize_f16(h16, g.rel, nullptr, n, g.a4h, g.gsh, kFF, kFF, run_rows, stream);
    Product dn;
    for (int i = 0; i < n; ++i) dn.blob[i] = gu.blob[i];
    dn.w_off = g.down_off; dn.w_rows = kN; dn.w_cols = kFF; dn.n = n;
    dn.a4 = g.a4h; dn.gs = g.gsh; dn.bounds = g.rel;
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

#if BASALT_CUDA_CC >= 89
bool tma_fits(int n_embd, int ff) { return ada8::width_ok(n_embd) && ada8::width_ok(ff); }
bool batch_supported(int n_embd, int ff) { return tma_fits(n_embd, ff); }
void quantize_batch_tokens(const float* x32, const uint16_t* x16, int64_t tokens, int cols, int ff, void* a4, float* gs, void* stream) {
    if (tokens <= 0) return;
    if (!tma_fits(cols, ff)) {
        if (x32) quantize_tokens(x32, tokens, cols, cols, a4, gs, stream);
        else quantize_tokens_f16(x16, tokens, cols, cols, a4, gs, stream);
    } else if (x32) {
        ada8::quantize_rows<ada8::In::F32>(x32, nullptr, 0, tokens, cols, static_cast<uint8_t*>(a4), gs, (cudaStream_t) stream);
    } else {
        ada8::quantize_rows<ada8::In::F16>(x16, nullptr, 0, tokens, cols, static_cast<uint8_t*>(a4), gs, (cudaStream_t) stream);
    }
}
// run_batch on the FP8 tensor cores: gate/up to BF16 H rows, their E4M3 rows, down to BF16 rows
static void run_batch_fp8(const Batch& b, cudaStream_t s) {
    if (!b.blk_gate || !b.map) {
        basalt::log::error("basalt", "prefill fp4: the FP8 batch names no wide plan");
        std::exit(1);
    }
    const int64_t tiles = ada8::max_tiles(b.total_rows, b.n);
    ada8::Args gu{};
    for (int j = 0; j < b.n; ++j) gu.blob[j] = b.blob[j];
    gu.w_off = 0;
    gu.tail_off = b.tail_off;
    gu.a = static_cast<const uint8_t*>(b.a4x);
    gu.gs = b.gsx;
    gu.tiles = b.blk_gate;
    gu.map = static_cast<const ada8::Tile*>(b.map);
    gu.first = b.first;
    gu.ids = b.ids;
    gu.dst = b.h_bf16;
    gu.ld_dst = b.ff;
    gu.n = b.n;
    gu.w_cols = b.n_embd;
    gu.half = b.ff;
    ada8::launch<true>(gu, tiles * (2 * b.ff / ada8::kN), s);
    ada8::quantize_rows<ada8::In::BF16>(b.h_bf16, b.bounds, b.n, b.total_rows, b.ff, static_cast<uint8_t*>(b.a4h), b.gsh, s);
    ada8::Args dn = gu;
    dn.w_off = b.down_off;
    dn.a = static_cast<const uint8_t*>(b.a4h);
    dn.gs = b.gsh;
    dn.ids = nullptr;
    dn.dst = b.dm16;
    dn.ld_dst = b.n_embd;
    dn.w_cols = b.ff;
    dn.half = b.n_embd / 2;
    ada8::launch<false>(dn, tiles * (b.n_embd / ada8::kN), s);
}
void run_batch(const Batch& b, void* stream) {
    if (b.n <= 0 || b.total_rows <= 0) return;
    if (b.n > kMaxBatch || !b.dm16 || !tma_fits(b.n_embd, b.ff)) {
        basalt::log::error("basalt", "prefill fp4: no flat batch for %d experts of [%d x %d]", b.n, b.n_embd, b.ff);
        std::exit(1);
    }
    run_batch_fp8(b, (cudaStream_t) stream);
}
#else
bool tma_fits(int, int) { return false; }
bool batch_supported(int, int) { return false; }
void quantize_batch_tokens(const float* x32, const uint16_t* x16, int64_t tokens, int cols, int, void* a4, float* gs, void* stream) {
    if (tokens <= 0) return;
    if (x32) quantize_tokens(x32, tokens, cols, cols, a4, gs, stream);
    else quantize_tokens_f16(x16, tokens, cols, cols, a4, gs, stream);
}
void run_batch(const Batch& b, void*) {
    if (b.n <= 0 || b.total_rows <= 0) return;
    basalt::log::error("basalt", "prefill fp4: flat FP8 batch requires sm_89 or higher");
    std::exit(1);
}
#endif
void warm() {}

}  // namespace basalt::prefill::fp4
