// include/basalt/backend/cuda/turing/turing_mma.cuh
// Native Turing (sm_75) Tensor Core MMA instructions and Ampere-shape decomposition helpers.
//
// Turing Tensor Cores support:
//   - FP16: mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32
//   - INT8: mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32
// Ampere's m16n8k16 (FP16) and m16n8k16/m16n8k32 (INT8) do NOT exist on sm_75.
#pragma once

#include <cstdint>

namespace basalt::backend::cuda::turing {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750

/// Native Turing FP16 Tensor Core MMA: D[16x8] += A[16x8] * B[8x8] (f32 accum).
__device__ __forceinline__ void mma_m16n8k8_f32_f16(
    float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

/// Decomposes Ampere m16n8k16 (FP16) into two Turing m16n8k8 instructions.
/// Register layout matches ldmatrix.m8n8.x4 for A (a[0..1] = k[0..7], a[2..3] = k[8..15])
/// and ldmatrix.m8n8.x2.trans for B (b0 = k[0..7], b1 = k[8..15]).
__device__ __forceinline__ void mma_m16n8k16_f32_f16_emu(
    float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    mma_m16n8k8_f32_f16(c, a[0], a[1], b0);
    mma_m16n8k8_f32_f16(c, a[2], a[3], b1);
}

/// Native Turing INT8 Tensor Core MMA: D[8x8] += A[8x16] * B[16x8] (s32 accum).
/// Register D holds 2 s32 values per thread; A holds 1 packed s8x4; B holds 1 packed s8x4.
__device__ __forceinline__ void mma_m8n8k16_s32_s8(
    int (&d)[2], uint32_t a0, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1}, {%2}, {%3}, {%0,%1};"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a0), "r"(b0));
}

/// Decomposes Ampere m16n8k16 (INT8) into two Turing m8n8k16 instructions (top and bottom 8 rows).
__device__ __forceinline__ void mma_m16n8k16_s32_s8_emu(
    int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    int d_lo[2] = {d[0], d[1]};
    int d_hi[2] = {d[2], d[3]};
    mma_m8n8k16_s32_s8(d_lo, a0, b0);
    mma_m8n8k16_s32_s8(d_hi, a1, b0);
    d[0] = d_lo[0];
    d[1] = d_lo[1];
    d[2] = d_hi[0];
    d[3] = d_hi[1];
}

/// Decomposes Ampere m16n8k32 (INT8) into four Turing m8n8k16 instructions.
__device__ __forceinline__ void mma_m16n8k32_s32_s8_emu(
    int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    int d_lo[2] = {d[0], d[1]};
    int d_hi[2] = {d[2], d[3]};
    mma_m8n8k16_s32_s8(d_lo, a[0], b0);
    mma_m8n8k16_s32_s8(d_hi, a[1], b0);
    mma_m8n8k16_s32_s8(d_lo, a[2], b1);
    mma_m8n8k16_s32_s8(d_hi, a[3], b1);
    d[0] = d_lo[0];
    d[1] = d_lo[1];
    d[2] = d_hi[0];
    d[3] = d_hi[1];
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750

}  // namespace basalt::backend::cuda::turing
