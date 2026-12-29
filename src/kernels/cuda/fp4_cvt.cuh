#pragma once

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
// src/kernels/cuda/fp4_cvt.cuh - the E2M1 / E4M3 -> FP16 conversions, shared by the tile experts (expert_tile.cuh) and
// the v3 prompt attention (qsa_prompt_attn.cu) and the decode verify attention (qsa_dec_attn.cu). cvt.rn.f16x2.e2m1x2 / cvt.rn.f16x2.e4m3x2 exist only on the arch- and
// family-specific targets, so only translation units built for BASALT_CUDA_ARCH_A include this header.

namespace basalt::kernels {

// the four bytes of a word as four f16 pairs of E2M1 codes, exactly: byte j (first code in its low nibble) as d[j]
__device__ __forceinline__ void e2m1x8_f16x2(uint32_t w, uint32_t (&d)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    // the conversions read the bytes in place, no shifts
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n"
        " cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(w));
#else
    // no table in memory: an E2M1 value as f16 has a zero low byte, so a byte permute looks up the high ones (four codes a
    // permute, three bits each) and a second one spreads them; the signs come from the codes' top bits
    const uint32_t m0 = __byte_perm(0x3e3c3800u, 0x46444240u, w & 0x7777u), m1 = __byte_perm(0x3e3c3800u, 0x46444240u, (w >> 16) & 0x7777u);
    const uint32_t v = w << 4;
    d[0] = __byte_perm(m0, 0u, 0x1404u) | (__byte_perm(v, w, 0x4000u) & 0x80008000u);
    d[1] = __byte_perm(m0, 0u, 0x3424u) | (__byte_perm(v, w, 0x5010u) & 0x80008000u);
    d[2] = __byte_perm(m1, 0u, 0x1404u) | (__byte_perm(v, w, 0x6020u) & 0x80008000u);
    d[3] = __byte_perm(m1, 0u, 0x3424u) | (__byte_perm(v, w, 0x7030u) & 0x80008000u);
#endif
}
// the two halves of a word as two f16 pairs of E4M3 codes, exactly (read in place)
__device__ __forceinline__ void e4m3x4_f16x2(uint32_t w, uint32_t& lo, uint32_t& hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm("{ .reg .b16 h0, h1; mov.b32 {h0, h1}, %2; cvt.rn.f16x2.e4m3x2 %0, h0; cvt.rn.f16x2.e4m3x2 %1, h1; }"
        : "=r"(lo), "=r"(hi) : "r"(w));
#else
    auto cvt1 = [](uint32_t b) -> uint32_t {
        const uint32_t s = (b & 0x80u) << 8;
        const uint32_t e = (b >> 3) & 0xfu;
        const uint32_t m = b & 0x7u;
        if (e == 0xfu && m == 0x7u) return s | 0x7e00u;
        if (e > 0) return s | ((e + 8u) << 10) | (m << 7);
        if (m == 0) return s;
        const uint32_t shift = (m >= 4u) ? 1u : (m >= 2u) ? 2u : 3u;
        return s | ((9u - shift) << 10) | (((m << shift) & 0x7u) << 7);
    };
    lo = cvt1(w & 0xffu) | (cvt1((w >> 8) & 0xffu) << 16);
    hi = cvt1((w >> 16) & 0xffu) | (cvt1((w >> 24) & 0xffu) << 16);
#endif
}

// The two E4M3 scale bytes of one raw NVFP4 block (db = the 16-bit pair, low byte = group 2b) as the FP16 pair
// {s_2b, s_2b + 1}. E4M3 -> FP16 is exact, subnormals included.
__device__ __forceinline__ __half2 nv4_scale_pair(uint32_t db) {
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) db, __NV_E4M3);
    return *reinterpret_cast<const __half2*>(&hr);   // the codes convert to their true E2M1 values: the scale stays raw
}

}  // namespace basalt::kernels
