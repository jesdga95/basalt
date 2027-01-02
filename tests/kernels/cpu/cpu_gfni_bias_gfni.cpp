// tests/kernels/cpu/cpu_gfni_bias_gfni.cpp - GFNI+BMI2 helper compiled with TU-level ISA flags.
#include "cpu_gfni_bias_helpers.hpp"

#include <immintrin.h>

namespace basalt::test::cpu_gfni_bias {

uint64_t ksigns8_gfni(uint64_t x) {
    const uint64_t s = _pdep_u64(x, 0x7F7F7F7F7F7F7F7Full);
    const __m128i v = _mm_cvtsi64_si128((long long) s);
    const __m128i mat = _mm_cvtsi64_si128(0x010204081020407FLL);
    return (uint64_t) _mm_cvtsi128_si64(_mm_gf2p8affine_epi64_epi8(v, mat, 0));
}

}  // namespace basalt::test::cpu_gfni_bias
