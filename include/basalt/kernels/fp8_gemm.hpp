// include/basalt/kernels/fp8_gemm.hpp - row-scaled E4M3 activations times row-scaled E4M3 weights on the FP8 tensor
// cores (W8A8): NInfer's TMA GEMM (Apache-2.0), shared by every model.  The device templates are in
// include/basalt/kernels/fp8_tma/fp8_gemm.cuh for callers that fuse their own epilogue; these entry points cover the plain
// projection.
//
// Layouts: activations x [tokens][k] E4M3 codes with one FP32 scale per token (x = codes * scale); weights w [rows][k]
// E4M3 codes with one BF16 scale per row; y[token][row] = (x[token] . w[row]) * x_scale[token] * w_scale[row].
// k a multiple of 128, rows a multiple of 64, every pointer 16-byte aligned.  Graph capture safe (the tensor maps are
// kernel arguments).
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

struct Fp8A8Gemm {
    const std::uint8_t* x = nullptr;     ///< [tokens][k] E4M3
    const float* x_scales = nullptr;     ///< [tokens]
    const std::uint8_t* w = nullptr;     ///< [rows][k] E4M3
    const std::uint16_t* w_scales = nullptr;   ///< [rows] BF16
    int rows = 0, k = 0, tokens = 0;
};

/// y = the product above, FP32 [tokens][rows].
void fp8_a8_gemm_f32(const Fp8A8Gemm& g, float* y, void* stream);

}  // namespace basalt::kernels
