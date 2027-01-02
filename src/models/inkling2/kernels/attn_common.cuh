// src/models/inkling2/kernels/attn_common.cuh - what the parts of attn.cu share: the tile geometry, the INT8 slice
// count constant, the row-key helpers, the value unpackers for FP16, FP8, INT8 and NVFP4 rows, the shared-memory
// layout and the matrix-multiply helpers.
#pragma once

#include "attn_mma.cuh"

#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/throw.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::inkling2 {
namespace {

namespace bk = basalt::kernels;

constexpr int kWarps = 4;
constexpr int kTile = 32;
constexpr int kUnit = kWarps * kTile;        // keys of one pass of the block's warps
constexpr int kGroup = kHeads / kKvHeads;    // 3 query heads a key/value head
// the most slices a row takes (scratch, tables); a card's own count (slices.hpp, MmaDevice::slices) is at most this
constexpr int kMaxSplits = 64;
constexpr int kRegisterResident = 3;   // the register-staged window plans' blocks a multiprocessor (their launch bound)
constexpr int kWindowMmaSplits = 32;
constexpr int kMmaMinKeys = kMmaDeepMinKeys;
constexpr bool kMmaSingleton = true;  // a deep row uses the same arithmetic alone and in a verify window
constexpr int kVStride = kHeadDim / 2 + 4;   // words a value row takes in shared memory (the lanes' stores do not collide)

struct Q81 {
    half2 ds;
    int8_t qs[32];
};

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) basalt::throw_runtime("inkling2 %s: %s", what, cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}

// The card's slice count for INT8 caches (slices.hpp), set once when its attention plans are probed (mma_device). FP16 and
// E4M3 caches keep kMaxSplits.
__constant__ int c_slices = kMaxSplits;

// The keys a slice of a row with n keys covers: whole passes of the block, at most `slices` slices.
__host__ __device__ __forceinline__ int span_of(int n, int slices) {
    const int units = (n + kUnit * slices - 1) / (kUnit * slices);
    return (units > 1 ? units : 1) * kUnit;
}

__device__ __forceinline__ void row_keys(const AttnArgs& a, int r, int& p, int& lo, int& n) {
    p = a.pos[r];
    lo = a.window > 0 ? max(0, p - a.window + 1) : 0;
    n = p + 1 - lo;
}

__device__ __forceinline__ int wrap_cap(int key, int cap, bool pow2) {
    if (key < cap) return key;
    return pow2 ? (key & (cap - 1)) : (key % cap);
}

__device__ __forceinline__ void attn_cp16(void* dst, const void* src, bool ok) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::"r"(sa), "l"(src), "r"(ok ? 16 : 0) : "memory");
}

// 8 cache values as fp32 from 16 bytes of fp16 (or the first 8 of 16 bytes of E4M3, `hi` picking the other 8)
__device__ __forceinline__ void unpack8_f16(const uint4 u, float (&f)[8]) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 t = __half22float2(*reinterpret_cast<const __half2*>(&w[i]));
        f[2 * i] = t.x;
        f[2 * i + 1] = t.y;
    }
}
__device__ __forceinline__ void unpack16_fp8(const uint4 u, float (&f)[16]) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_fp8x2_e4m3 lo, hi;
        lo.__x = (__nv_fp8x2_storage_t) (w[i] & 0xFFFF);
        hi.__x = (__nv_fp8x2_storage_t) (w[i] >> 16);
        const float2 a = (float2) lo, b = (float2) hi;
        f[4 * i] = a.x;
        f[4 * i + 1] = a.y;
        f[4 * i + 2] = b.x;
        f[4 * i + 3] = b.y;
    }
}
// 16 INT8 codes times their fp16 scale as fp32 (exact: a code times an fp16 scale fits fp32's mantissa). A code's float is
// its byte, biased by 128, placed under 2^23's exponent, less 2^23 + 128: no integer conversion.
__device__ __forceinline__ void unpack16_int8(const uint4 u, float scale, float (&f)[16]) {
    const uint32_t w[4] = {u.x ^ 0x80808080u, u.y ^ 0x80808080u, u.z ^ 0x80808080u, u.w ^ 0x80808080u};
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            f[4 * i + j] = (__uint_as_float(__byte_perm(w[i], 0x4b000000u, 0x7650u | j)) - 8388736.f) * scale;
}
// A code's exact half is its biased byte under 1024's exponent, less 1152. When scaled, the fp16 product has the same
// bits as the exact fp32 product rounded to fp16.
template <bool Scaled = true>
__device__ __forceinline__ void unpack16_int8_h2(const uint4 u, __half2 scale, uint32_t (&h)[8]) {
    const uint32_t w[4] = {u.x ^ 0x80808080u, u.y ^ 0x80808080u, u.z ^ 0x80808080u, u.w ^ 0x80808080u};
    const __half2 bias = __half2half2(__ushort_as_half(0x6480u));   // 1152
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t b = __byte_perm(w[i], 0x64646464u, j ? 0x7362u : 0x5140u);
            __half2 v = __hsub2(*reinterpret_cast<const __half2*>(&b), bias);
            if constexpr (Scaled) v = __hmul2(v, scale);
            h[2 * i + j] = *reinterpret_cast<const uint32_t*>(&v);
        }
}
// A row's two fp16 scales (after its kHeadDim codes) as fp32.
__device__ __forceinline__ void row_scales(const uint8_t* row, float (&s)[2]) {
    const __half2 h = *reinterpret_cast<const __half2*>(row + kHeadDim);
    s[0] = __low2float(h);
    s[1] = __high2float(h);
}
// An NVFP4 row's eight E4M3 scale bytes (after its kHeadDim / 2 code bytes) and the two scales for quarter i (32 values).
__device__ __forceinline__ uint2 nvfp4_scales(const uint8_t* row) {
    return *reinterpret_cast<const uint2*>(row + kHeadDim / 2);
}
__device__ __forceinline__ uint32_t nvfp4_sc2(uint2 s8, int i) {
    return (i < 2 ? s8.x : s8.y) >> (16 * (i & 1));
}
// Vectorized hardware E2M1x8 -> fp16x8 decode with broadcast fp16x2 group scale (exact: every E2M1 * E4M3 product fits fp16).
__device__ __forceinline__ uint4 decode8_nvfp4_h2(uint32_t codes, unsigned sc_h2) {
    uint4 out;
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        ".reg .b32 t0, t1, t2, t3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 t0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 t1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 t2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 t3, b3;\n"
        "mul.rn.f16x2 %0, t0, %5;\n"
        "mul.rn.f16x2 %1, t1, %5;\n"
        "mul.rn.f16x2 %2, t2, %5;\n"
        "mul.rn.f16x2 %3, t3, %5;\n"
        "}\n"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "r"(codes), "r"(sc_h2));
    return out;
}
// Hardware E4M3x2 -> packed fp16x2 bits, and E2M1x4 (two code bytes) * broadcast fp16x2 scale -> two fp16x2 fragments.
__device__ __forceinline__ unsigned nvfp4_e4m3x2_h2(uint32_t pair16) {
    const __half2_raw sh = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(pair16 & 0xFFFFu), __NV_E4M3);
    return static_cast<unsigned>(sh.x) | (static_cast<unsigned>(sh.y) << 16);
}
__device__ __forceinline__ void decode4_nvfp4_h2(uint32_t byte0, uint32_t byte1, unsigned sc0_h2, unsigned sc1_h2,
                                                 unsigned& d0, unsigned& d1) {
    asm("{\n"
        ".reg .b8 a0, a1, a2, a3, c0, c1, c2, c3;\n"
        ".reg .b32 t0, t1;\n"
        "mov.b32 {a0, a1, a2, a3}, %2;\n"
        "mov.b32 {c0, c1, c2, c3}, %3;\n"
        "cvt.rn.f16x2.e2m1x2 t0, a0;\n"
        "cvt.rn.f16x2.e2m1x2 t1, c0;\n"
        "mul.rn.f16x2 %0, t0, %4;\n"
        "mul.rn.f16x2 %1, t1, %5;\n"
        "}\n"
        : "=r"(d0), "=r"(d1) : "r"(byte0), "r"(byte1), "r"(sc0_h2), "r"(sc1_h2));
}
__device__ __forceinline__ void nvfp4_sc2_h2(uint32_t sc2, unsigned& s0_h2, unsigned& s1_h2) {
    const __half2_raw sh = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(sc2 & 0xFFFFu), __NV_E4M3);
    const unsigned x = static_cast<unsigned>(sh.x), y = static_cast<unsigned>(sh.y);
    s0_h2 = x | (x << 16);
    s1_h2 = y | (y << 16);
}
// 32 NVFP4 codes (two 16-value groups, scale bytes in sc2 bits 0..7 and 8..15) as fp32.
__device__ __forceinline__ void unpack32_nvfp4(const uint4 u, uint32_t sc2, float (&f)[32]) {
    unsigned s0_h2, s1_h2;
    nvfp4_sc2_h2(sc2, s0_h2, s1_h2);
    const uint4 h[4] = {decode8_nvfp4_h2(u.x, s0_h2), decode8_nvfp4_h2(u.y, s0_h2),
                        decode8_nvfp4_h2(u.z, s1_h2), decode8_nvfp4_h2(u.w, s1_h2)};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w[4] = {h[i].x, h[i].y, h[i].z, h[i].w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&w[j]));
            f[8 * i + 2 * j] = v.x;
            f[8 * i + 2 * j + 1] = v.y;
        }
    }
}

struct Smem {
    float q[kGroup][kHeadDim];
    float rs[kGroup][kRel];
    uint32_t v[kWarps][kTile][kVStride];   // a tile's value rows as fp16 pairs
    float m[kWarps][kGroup], l[kWarps][kGroup];
    float acc[kWarps][kGroup][kHeadDim];
};

// Tensor-core MMA helpers (same m16n8k16 / ldmatrix PTX as src/kernels/cuda/gqa_attn.cu); attn_mma.cuh holds the shared ones
using attn_mma::ldsm_x2;
using attn_mma::ldsm_x4;
using attn_mma::mma16816;
__device__ __forceinline__ void ldsm_x2_t(unsigned& r0, unsigned& r1, const void* p) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];" : "=r"(r0), "=r"(r1) : "r"(a) : "memory");
}

// Convert 8 E4M3 bytes (packed in uint2) to 8 fp16 values (uint4) via hardware cvt.rn.f16x2.e4m3x2.
__device__ __forceinline__ uint4 fp8x8_to_f16x8(uint2 u) {
    __half2_raw h[4];
    h[0] = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (u.x & 0xFFFFu), __NV_E4M3);
    h[1] = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (u.x >> 16), __NV_E4M3);
    h[2] = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (u.y & 0xFFFFu), __NV_E4M3);
    h[3] = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (u.y >> 16), __NV_E4M3);
    return *reinterpret_cast<const uint4*>(h);
}

}  // namespace
}  // namespace basalt::models::inkling2
