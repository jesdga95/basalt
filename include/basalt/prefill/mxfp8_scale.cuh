// The two activation planes of moe_mxfp8.hpp and the power-of-two scale of each 32-value block.
#pragma once

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::mxfp8 {

__host__ __device__ inline size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~(size_t) 15; }

__device__ __forceinline__ uint8_t block_scale(float amax, float& inv) {
    uint8_t sb = 0u;
    inv = 0.0f;
    if (amax > 0.0f) {
        const float ratio = amax * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(ratio);
        int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
        if (e < -127) e = -127;
        if (e > 127) e = 127;
        sb = (uint8_t) (e + 127);
        inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
    }
    return sb;
}

// ---- CC < 12 (sm_110): the block-scaled m16n8k32 form does not exist there ----
// The k32 fragment layout splits cleanly: a0/a1 + b0 are K 0..15 and a2/a3 + b1 are K 16..31, so two plain
// m16n8k16 E4M3 MMAs produce the same dot product. The two UE8M0 block scales (activation * weight) are then
// folded into FP32 per output element. Both are exact powers of two, so t * (sa * sb) equals the scaled
// product bit for bit (no intermediate rounding); mxfp8::run and the dense kernels share this helper so their
// outputs are bitwise identical.
__device__ __forceinline__ float ue8m0_scale(unsigned b) {
    b &= 0xFFu;
    if (b == 0u) return __uint_as_float(0x00400000u);   // UE8M0 0x00 = 2^-127 (fp32 subnormal, exact)
    return __uint_as_float(b << 23);                    // 2^(b - 127)
}

__device__ __forceinline__ void mma_e4m3_k16(float& c0, float& c1, float& c2, float& c3, unsigned a0, unsigned a1,
                                             unsigned b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3) : "r"(a0), "r"(a1), "r"(b0));
}

// E2M1 codes (held in bits 5..2 of each byte, as the mixed E4M3 x E2M1 MMA reads them) to E4M3 bytes. Every
// E2M1 magnitude (0, .5, 1, 1.5, 2, 3, 4, 6) is exact in E4M3, so the conversion is lossless.
__device__ __forceinline__ unsigned e2m1_code_to_e4m3(unsigned b) {
    const unsigned c = (b >> 2) & 0xFu;
    const unsigned m = c & 7u;
    const unsigned v = __byte_perm(0x3C383000u, 0x4C484440u, m) & 0xFFu;   // 0,.5,1,1.5,2,3,4,6
    return v | ((c & 8u) << 4);                                            // E2M1 sign bit -> E4M3 sign bit
}

__device__ __forceinline__ unsigned e2m1x4_to_e4m3x4(unsigned x) {
    return e2m1_code_to_e4m3(x & 0xFFu) | (e2m1_code_to_e4m3((x >> 8) & 0xFFu) << 8) |
           (e2m1_code_to_e4m3((x >> 16) & 0xFFu) << 16) | (e2m1_code_to_e4m3(x >> 24) << 24);
}

// c[0..3] += (two k16 MMAs over K 0..31) * scale, per output element: c0/c1 are row g with columns 2t / 2t+1,
// c2/c3 are row g+8 with the same columns.
__device__ __forceinline__ void mma_mxfp8_scaled(float* c, const unsigned* a, unsigned b0, unsigned b1, float sa_lo,
                                                 float sa_hi, float sb_lo, float sb_hi) {
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    mma_e4m3_k16(t0, t1, t2, t3, a[0], a[1], b0);
    mma_e4m3_k16(t0, t1, t2, t3, a[2], a[3], b1);
    c[0] = __fadd_rn(c[0], __fmul_rn(t0, __fmul_rn(sa_lo, sb_lo)));
    c[1] = __fadd_rn(c[1], __fmul_rn(t1, __fmul_rn(sa_lo, sb_hi)));
    c[2] = __fadd_rn(c[2], __fmul_rn(t2, __fmul_rn(sa_hi, sb_lo)));
    c[3] = __fadd_rn(c[3], __fmul_rn(t3, __fmul_rn(sa_hi, sb_hi)));
}

// A warp writes one aligned block of 32 consecutive values to the activation planes.
__device__ __forceinline__ void put_block(float v, void* planes, size_t col, int rows, int width) {
    float amax = fabsf(v);
#pragma unroll
    for (int d = 16; d; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
    float scale;
    const uint8_t code = block_scale(amax, scale);
    auto* dst = static_cast<uint8_t*>(planes);
    dst[col] = (uint8_t) __nv_cvt_float_to_fp8(v * scale, __NV_SATFINITE, __NV_E4M3);
    if ((col & 31) == 0) dst[scale_off(rows, width) + col / 32] = code;
}

}  // namespace basalt::prefill::mxfp8
