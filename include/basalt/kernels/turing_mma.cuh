// include/basalt/kernels/turing_mma.cuh - the sm_75 stand-ins shared by the shipped peer kernels and their GPU parity test.
//
// Both the sm_80+ instructions and the below-sm_80 fallbacks live here (selected by __CUDA_ARCH__), so the parity test
// exercises the same inline code the engine launches.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {

// d = A B (d starts from zero): sm_80+ m16n8k32 s8, below it four m8n8k16. Fragment layout (lane l: g = l/4, t = l%4):
// A a0 = row g k 0..15, a1 = row g+8 k 0..15, a2 = row g k 16..31, a3 = row g+8 k 16..31; B b0 = k 0..15,
// b1 = k 16..31. Each m16n8k32 A word is one lane's 4 k values, so the row-g words are a0 and a2 and the
// row-g+8 words a1 and a3.
__device__ __forceinline__ void turing_mma_s8(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%4};"
                 : "=r"(d[0]), "=r"(d[1]) : "r"(a0), "r"(b0), "r"(0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(d[0]), "+r"(d[1]) : "r"(a2), "r"(b1));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%4};"
                 : "=r"(d[2]), "=r"(d[3]) : "r"(a1), "r"(b0), "r"(0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(d[2]), "+r"(d[3]) : "r"(a3), "r"(b1));
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
#endif
}

// d += A B: sm_80+ m16n8k16 f16, below it two m16n8k8 (A 16 x 16 fp16, four registers; B 16 x 8 fp16, two registers).
__device__ __forceinline__ void turing_mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b1));
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

// The full-warp add: __reduce_add_sync on sm_80+, a shfl_xor butterfly below. v is read only, never overwritten.
__device__ __forceinline__ unsigned turing_warp_sum_add(unsigned v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    unsigned s = v;
#pragma unroll
    for (int m = 16; m; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m, 32);
    return s;
#else
    return __reduce_add_sync(0xffffffffu, v);
#endif
}

// The q80p screen's last-block threshold bin: v[i] is this lane's bin count in row i, tot[i] the row's warp sum.
// Returns the bin index (or -1 when fewer than `want` maxima), identical on all lanes; the caller writes it from lane 0.
template <int NROWS>
__device__ __forceinline__ int turing_screen_bin(const unsigned (&v)[NROWS], const unsigned (&tot)[NROWS],
                                                 unsigned want, int lane) {
    unsigned run = 0, row_v = 0;
    int rw = -1;
#pragma unroll
    for (int i = NROWS - 1; i >= 0; --i)
        if (rw < 0) {
            if (run + tot[i] >= want) { rw = i; row_v = v[i]; }
            else run += tot[i];
        }
    int bin = -1;
    if (rw >= 0) {
        unsigned suf = row_v;   // this bin's count and those of the bins above it in the row
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
            if (lane + o < 32) suf += u;
        }
        const unsigned m = __ballot_sync(0xffffffffu, run + suf >= want);
        bin = rw * 32 + 31 - __clz((int) m);
    }
    return bin;
}

}  // namespace basalt::kernels
