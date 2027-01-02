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


// A card without a block-scaled warp MMA: the e4m3 x e4m3 product is the identical dot product (each 32-element
// block's sum scaled once, as the block-scaled instruction scales it in its epilogue). There is no e4m3 x e2m1
// product here, so asking for one is a compile error rather than a wrong number.
// 0xFF is not a scale: the block-scaled instruction yields NaN there, so this propagates NaN too rather than turning
// a corrupt scale into a silent zero.
template <int KS>
__device__ __forceinline__ void mma_e4m3_sm110(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa,
                                               unsigned sfb) {
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    auto ue8m0 = [](unsigned w) -> float {
        const unsigned e = (w >> (KS * 8)) & 0xFFu;
        return e == 0u ? __uint_as_float(0x00400000u)
                       : (e == 0xFFu ? __uint_as_float(0x7FC00000u) : __uint_as_float(e << 23));
    };
    const float sa0 = ue8m0(__shfl_sync(0xffffffffu, sfa, (g << 2) | 0));
    const float sa1 = ue8m0(__shfl_sync(0xffffffffu, sfa, (g << 2) | 1));
    const float sb0 = ue8m0(__shfl_sync(0xffffffffu, sfb, (2 * t) << 2));
    const float sb1 = ue8m0(__shfl_sync(0xffffffffu, sfb, (2 * t + 1) << 2));
    c[0] += d0 * (sa0 * sb0);
    c[1] += d1 * (sa0 * sb1);
    c[2] += d2 * (sa1 * sb0);
    c[3] += d3 * (sa1 * sb1);
}

template <int KS, bool BF4>
__device__ __forceinline__ void mma_sm110(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa,
                                          unsigned sfb) {
    static_assert(!BF4, "no e2m1 block-scaled product on this capability: this build must never ask for one");
    mma_e4m3_sm110<KS>(c, a, b0, b1, sfa, sfb);
}

}  // namespace basalt::prefill::mxfp8
