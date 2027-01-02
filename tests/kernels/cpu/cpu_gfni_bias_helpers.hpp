// tests/kernels/cpu/cpu_gfni_bias_helpers.hpp - ISA-isolated test helpers for cpu_gfni_bias_test.
#pragma once

#include <cstdint>

namespace basalt::test::cpu_gfni_bias {

uint64_t ksigns8_bmi2(uint64_t x);
void ue4m3_simd4(const uint8_t* dp, float out[4]);
#ifdef BASALT_HAVE_IQ512_GFNI
uint64_t ksigns8_gfni(uint64_t x);
#endif

}  // namespace basalt::test::cpu_gfni_bias
