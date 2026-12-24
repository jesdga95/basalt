// src/prefill/fp4_mma_compat.cuh - sm_90a / sm_100a drop-in fallback for NVFP4 block-scaled m16n8k64 MMA.
#pragma once

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace basalt::prefill::detail {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1000
__device__ __forceinline__ uint32_t f32_to_e2m1_rtne(float v) {
    const float a = fabsf(v);
    uint32_t m;
    if (a <= 0.25f) m = 0u;
    else if (a < 0.75f) m = 1u;
    else if (a <= 1.25f) m = 2u;
    else if (a < 1.75f) m = 3u;
    else if (a <= 2.5f) m = 4u;
    else if (a < 3.5f) m = 5u;
    else if (a <= 5.0f) m = 6u;
    else m = 7u;
    return m | ((__float_as_uint(v) >> 31) << 3);
}
#endif

__device__ __forceinline__ unsigned short f32x2_to_e2m1x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    unsigned short c;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
        : "=h"(c)
        : "f"(lo), "f"(hi));
    return c;
#elif defined(__CUDA_ARCH__)
    return static_cast<unsigned short>(f32_to_e2m1_rtne(lo) | (f32_to_e2m1_rtne(hi) << 4));
#else
    (void)lo;
    (void)hi;
    return 0;
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
__device__ __forceinline__ unsigned e2m1x2_to_f16x2(unsigned byte) {
#if __CUDA_ARCH__ >= 1000
    unsigned out;
    const unsigned short tmp = static_cast<unsigned short>(byte);
    asm("{ .reg .b8 lo, hi;\n"
        "  mov.b16 {lo, hi}, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, lo; }\n"
        : "=r"(out)
        : "h"(tmp));
    return out;
#else
    // sm_90a lacks cvt.rn.f16x2.e2m1x2: decode two 4-bit E2M1 nibbles bit-exactly into f16x2.
    static constexpr uint16_t kMag[8] = {0x0000u, 0x3800u, 0x3c00u, 0x3e00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u};
    const unsigned n0 = byte & 15u;
    const unsigned n1 = (byte >> 4) & 15u;
    const unsigned h0 = kMag[n0 & 7u] | ((n0 & 8u) << 12);
    const unsigned h1 = kMag[n1 & 7u] | ((n1 & 8u) << 12);
    return h0 | (h1 << 16);
#endif
}

__device__ __forceinline__ float ue4m3_to_f32(unsigned byte) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(byte), __NV_E4M3)));
}

// Drop-in replacement for mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64
// on Hopper (sm_90a) and Datacenter Blackwell (sm_100a): splits the 64-element K tile into its
// four 16-element UE4M3 scale sub-blocks and runs four mma.sync.m16n8k16.f32.f16.f16.f32 ops.
__device__ __forceinline__ void mma_fp4_emulated(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa,
                                                 unsigned sfb) {
    const int lane = threadIdx.x & 31;
    const int g0 = lane & ~3;
    const int tig = lane & 3;
    const unsigned shift = static_cast<unsigned>(tig * 8);

    const unsigned sa0_pack = __shfl_sync(0xffffffffu, sfa, g0);
    const unsigned sa1_pack = __shfl_sync(0xffffffffu, sfa, g0 | 1);
    const unsigned sb0_pack = __shfl_sync(0xffffffffu, sfb, tig * 8);
    const unsigned sb1_pack = __shfl_sync(0xffffffffu, sfb, tig * 8 + 4);

#pragma unroll
    for (int sb = 0; sb < 4; ++sb) {
        const unsigned a_row0 = (sb < 2) ? a[0] : a[2];
        const unsigned a_row1 = (sb < 2) ? a[1] : a[3];
        const unsigned b_col = (sb < 2) ? b0 : b1;
        const int sub16 = sb & 1;
        const int src_lo = g0 | (2 * sub16);
        const int src_hi = g0 | (2 * sub16 + 1);

        const unsigned ha0 = e2m1x2_to_f16x2((__shfl_sync(0xffffffffu, a_row0, src_lo) >> shift) & 0xFFu);
        const unsigned ha1 = e2m1x2_to_f16x2((__shfl_sync(0xffffffffu, a_row1, src_lo) >> shift) & 0xFFu);
        const unsigned ha2 = e2m1x2_to_f16x2((__shfl_sync(0xffffffffu, a_row0, src_hi) >> shift) & 0xFFu);
        const unsigned ha3 = e2m1x2_to_f16x2((__shfl_sync(0xffffffffu, a_row1, src_hi) >> shift) & 0xFFu);
        const unsigned hb0 = e2m1x2_to_f16x2((__shfl_sync(0xffffffffu, b_col, src_lo) >> shift) & 0xFFu);
        const unsigned hb1 = e2m1x2_to_f16x2((__shfl_sync(0xffffffffu, b_col, src_hi) >> shift) & 0xFFu);

        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                     : "r"(ha0), "r"(ha1), "r"(ha2), "r"(ha3), "r"(hb0), "r"(hb1));

        const float sa0 = ue4m3_to_f32((sa0_pack >> (8 * sb)) & 0xFFu);
        const float sa1 = ue4m3_to_f32((sa1_pack >> (8 * sb)) & 0xFFu);
        const float sb0 = ue4m3_to_f32((sb0_pack >> (8 * sb)) & 0xFFu);
        const float sb1 = ue4m3_to_f32((sb1_pack >> (8 * sb)) & 0xFFu);
        c[0] += t0 * (sa0 * sb0);
        c[1] += t1 * (sa0 * sb1);
        c[2] += t2 * (sa1 * sb0);
        c[3] += t3 * (sa1 * sb1);
    }
}
#endif

}  // namespace basalt::prefill::detail
