#include "basalt/core/expert_prefill_gpu.hpp"

#include <cuda_runtime.h>

namespace basalt::core {
namespace {
__global__ void partial(const float* rows, const int32_t* map, const float* weights,
                        uint32_t picks, uint32_t width, float* out) {
    const uint32_t token = blockIdx.y;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    float sum = 0;
    for (uint32_t k = 0; k < picks; ++k) {
        const uint32_t route = token * picks + k;
        const int32_t row = map[route];
        if (row >= 0) sum = fmaf(weights[route], rows[(size_t)row * width + col], sum);
    }
    out[(size_t)token * width + col] = sum;
}
}

void expert_prefill_partial(const float* rows, const int32_t* map, const float* weights,
                            uint32_t tokens, uint32_t picks, uint32_t width, float* out, void* stream) {
    constexpr uint32_t threads = 256;
    partial<<<dim3((width + threads - 1) / threads, tokens), threads, 0, (cudaStream_t)stream>>>(
        rows, map, weights, picks, width, out);
}
}
