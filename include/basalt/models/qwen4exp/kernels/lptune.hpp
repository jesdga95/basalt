#pragma once
#include <cuda_runtime.h>

namespace basalt::models::qwen4exp {
// stride counts FP32 entries, including the convolution history after each matrix.
cudaError_t lptune_apply(float* state, size_t stride, const float* weights, float strength, cudaStream_t stream);
}  // namespace basalt::models::qwen4exp