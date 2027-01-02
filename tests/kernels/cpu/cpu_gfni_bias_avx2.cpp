// tests/kernels/cpu/cpu_gfni_bias_avx2.cpp - AVX2+BMI2 helpers compiled with TU-level ISA flags.
#include "cpu_gfni_bias_helpers.hpp"

#include <immintrin.h>

#include <cstring>

namespace basalt::test::cpu_gfni_bias {

uint64_t ksigns8_bmi2(uint64_t x) {
    const uint64_t s = _pdep_u64(x, 0x7F7F7F7F7F7F7F7Full);
    uint64_t p = s ^ (s >> 4);
    p ^= p >> 2;
    p ^= p >> 1;
    return s | ((p & 0x0101010101010101ull) << 7);
}

void ue4m3_simd4(const uint8_t* dp, float out[4]) {
    uint32_t d4;
    std::memcpy(&d4, dp, 4);
    const __m128i u = _mm_and_si128(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int) d4)), _mm_set1_epi32(0x7F));
    const __m128i is_sub = _mm_cmpgt_epi32(_mm_set1_epi32(8), u);
    const __m128i is_nan = _mm_cmpeq_epi32(u, _mm_set1_epi32(0x7F));
    const __m128 normal = _mm_castsi128_ps(_mm_add_epi32(_mm_slli_epi32(u, 20), _mm_set1_epi32(119 << 23)));
    const __m128 sub = _mm_mul_ps(_mm_cvtepi32_ps(u), _mm_set1_ps(1.0f / 1024.0f));
    const __m128 s = _mm_andnot_ps(_mm_castsi128_ps(is_nan), _mm_blendv_ps(normal, sub, _mm_castsi128_ps(is_sub)));
    _mm_storeu_ps(out, s);
}

}  // namespace basalt::test::cpu_gfni_bias
