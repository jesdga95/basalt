// include/basalt/kernels/cpu/kq_avx512.hpp - AVX-512 multi-token dot products for the K-quant and IQ4_XS expert rows
// against Q8_K activations, every token bit for bit ggml-cpu's single-token dot.  See src/kernels/cpu/kq_avx512.cpp.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::cpu {

/// Q2_K (10), Q3_K (11), Q4_K (12), Q5_K (13), Q6_K (14), IQ4_XS (23).
bool kq512_supported(int ggml_type) noexcept;
/// out[t][r] = w_r . a[t], rows [r0, r1), n a multiple of 256 within native_fmt's activation bound.  The caller checks cpu_avx512_ok().
void kq512_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                float* const* out, int r0, int r1);
/// Same rows without VBMI. The caller checks cpu_avx512_novbmi_ok().
void kq512_novbmi_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                       float* const* out, int r0, int r1);

}  // namespace basalt::kernels::cpu
