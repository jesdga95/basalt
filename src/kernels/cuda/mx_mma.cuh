#pragma once
// src/kernels/cuda/mx_mma.cuh - the exact operand conversions and the k16 tensor-core products the int8-activation
// block kernels share (nvfp4_grouped_mma.cuh's grouped experts, native_mmvq_mx.cu's dense rows): E4M3 codes and int8
// activations as f16 pairs, BF16 weights against int8 activations as bf16 pairs, each conversion exact, so a k16 MMA
// from zero is the block's exact dot product up to its fp32 accumulation.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace basalt::kernels::mxmma {

/// MXFP8's UE8M0 block scale: 2^(u - 127), 0xFF (NaN) as 0, 0 as 2^-127.
__device__ __forceinline__ float ue8m0_f32(uint32_t u) {
    return u == 0xFFu ? 0.0f : u == 0u ? __uint_as_float(0x00400000u) : __uint_as_float(u << 23);
}

/// Two int8 (the low 16 bits, the lower byte the lower half) as an f16 pair, exactly.
__device__ __forceinline__ uint32_t s8x2_half2(uint32_t w) {
    const __half2 h = __halves2half2(__short2half_rn((short) (int8_t) (w & 0xFFu)), __short2half_rn((short) (int8_t) (w >> 8)));
    return *reinterpret_cast<const uint32_t*>(&h);
}

/// Two int8 (the low 16 bits, the lower byte the lower half) as a bf16 pair, exactly (|v| <= 128 has 8 bits).
__device__ __forceinline__ uint32_t s8x2_bf16x2(uint32_t w) {
    const __nv_bfloat162 b = __floats2bfloat162_rn((float) (int8_t) (w & 0xFFu), (float) (int8_t) (w >> 8));
    return *reinterpret_cast<const uint32_t*>(&b);
}

/// Two E4M3 codes (the low 16 bits) as an f16 pair, exactly.
__device__ __forceinline__ uint32_t e4m3x2_half2(uint32_t w) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w & 0xFFFFu), __NV_E4M3);
    return *reinterpret_cast<const uint32_t*>(&h);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
/// d = a b + c on mma.m16n8k16 with f16 operands and fp32 accumulation.
__device__ __forceinline__ void mma_f16_k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, const float (&c)[4]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}
/// d = a b + c on mma.m16n8k16 with bf16 operands and fp32 accumulation.
__device__ __forceinline__ void mma_bf16_k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, const float (&c)[4]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}
#endif

}  // namespace basalt::kernels::mxmma
