// src/kernels/cuda/iq_kernels_mma_common.cuh - the shared ring-buffer helpers of the
// int8 tensor-core mmvq kernels (iq2xs_mma.cuh, iq2s_mma.cuh, q4k_mma.cuh, q5k_mma.cuh,
// q6k_mma.cuh): cp.async 4/16-byte copies, group commit/wait, the m16n8k32 MMA, and the
// staged-column constants.  Each kernel keeps its own decode and config.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {

// The current device's SM count if it runs int8 tensor cores, else 0.  Defined in iq_mmvq.cu (native_mmvq.cu's
// copy is in an anonymous namespace, so it cannot be shared).
int mmvq_mma_sms();

namespace {

constexpr int kGmCols = 8;   // entries per pass: the mma's n8
constexpr int kM3ColWords = 148;   // a staged column: sixteen 9-word q8_1 blocks, padded (conflict-free B loads)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void gm_cp4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src)
                 : "memory");
}
__device__ __forceinline__ void gm_cp16(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src) : "memory");
}
__device__ __forceinline__ void gm_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template<int N> __device__ __forceinline__ void gm_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
// d = A (16 x 32 s8, row) * B (32 x 8 s8, col), C = 0: the exact int32 dots
__device__ __forceinline__ void gm_mma(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}
#endif

}  // namespace
}  // namespace basalt::kernels
