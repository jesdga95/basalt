// src/adapter/add_expert_internal.hpp - internal SIMD/scalar kernels for CPU expert LoRA application.
#pragma once

#include "basalt/adapter/adapter.hpp"
#include "basalt/platform/compiler.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::adapter::detail {

// Compute z[r] = scale * dot(A_e[r, 0..in-1], h[0..in-1]) for r in [r0, r1).
// Uses the exact 16-lane reduction order of the scalar baseline for bit-exact parity.
void dot_rows_scalar(const uint8_t* a_expert, Num type, size_t in, float scale,
                     const float* h, size_t r0, size_t r1, float* z);

// Accumulate y[j] += sum_{r=0..R-1} z[r] * B_e[r, j] for j in [j0, j1).
// Accumulates in rank order r = 0..R-1 for bit-exact parity with the scalar baseline.
void axpy_cols_scalar(const uint8_t* b_expert, Num type, size_t R, size_t out,
                      const float* z, size_t j0, size_t j1, float* y);

#if defined(BASALT_ARCH_X86)
void dot_rows_avx2(const uint8_t* a_expert, Num type, size_t in, float scale,
                   const float* h, size_t r0, size_t r1, float* z);

void axpy_cols_avx2(const uint8_t* b_expert, Num type, size_t R, size_t out,
                    const float* z, size_t j0, size_t j1, float* y);
#endif

#if defined(BASALT_ARCH_ARM64)
void dot_rows_neon(const uint8_t* a_expert, Num type, size_t in, float scale,
                   const float* h, size_t r0, size_t r1, float* z);

void axpy_cols_neon(const uint8_t* b_expert, Num type, size_t R, size_t out,
                    const float* z, size_t j0, size_t j1, float* y);
#endif

}  // namespace basalt::adapter::detail
