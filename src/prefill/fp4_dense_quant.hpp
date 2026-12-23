// src/prefill/fp4_dense_quant.hpp - internal bridge to the single-pass FP4 quantizer TU.
#pragma once

#include <cstdint>

namespace basalt::prefill::fp4_dense::detail {

void launch_quantize_1pass(const float* x, uint8_t* codes, uint8_t* scales, float* gs, int64_t rows, int64_t cols,
                           int64_t ld, void* stream);

}  // namespace basalt::prefill::fp4_dense::detail
