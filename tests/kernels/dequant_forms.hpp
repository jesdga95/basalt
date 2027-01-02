// tests/kernels/dequant_forms.hpp - dequant_f16's kernel with BF16 and FP32 outputs, which the engine does not launch.
#pragma once

#include <cstdint>

namespace basalt::kernels {

/// As dequant_f16 (basalt/kernels/dequant_bf16.hpp), into BF16.
void dequant_bf16(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t* out,
                  void* stream);
/// The same into FP32.
void dequant_f32(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, float* out, void* stream);

}  // namespace basalt::kernels
