// Live Gated DeltaNet state, once per continuing response. Never part of a captured decode graph.
#include "basalt/models/qwen4exp/kernels/lptune.hpp"

namespace basalt::models::qwen4exp {
namespace {
// Basalt's recurrence is [key, tiled value head, value]. A warp owns one
// complete row. The published B/G tensors use grouped heads, not tiled ones.
__global__ void edit_rows(float* state, size_t stride, const float* weights, float scale) {
    const int head = blockIdx.x;
    const int layer = blockIdx.y;
    const int key = blockIdx.z * 4 + threadIdx.y;
    const int lane = threadIdx.x;
    const int group = (head % 16) * 2 + head / 16;
    const int row = (layer * 32 + group) * 128 + key;
    const float gain = weights[30 * 32 * 128 * 128 + row];
    float* s = state + layer * stride + (key * 32 + head) * 128;
    const float* bias = weights + row * 128;
    float v[4];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = s[lane + j * 32];
        ss = fmaf(v[j], v[j], ss);
    }
#pragma unroll
    for (int i = 16; i > 0; i >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, i);
    const float inv = rsqrtf(ss * (1.f / 128.f) + 1.e-12f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int index = lane + j * 32;
        s[index] = v[j] + scale * (bias[index] + gain * (v[j] * inv));
    }
}
}  // namespace

cudaError_t lptune_apply(float* state, size_t stride, const float* weights, float strength, cudaStream_t stream) {
    if (strength == 0.f) return cudaSuccess;
    if (!state || !weights || stride < 32 * 128 * 128 || !isfinite(strength) || strength < 0.f)
        return cudaErrorInvalidValue;
    edit_rows<<<dim3(32, 30, 32), dim3(32, 4), 0, stream>>>(state, stride, weights, 0.07f * strength);
    return cudaGetLastError();
}
}  // namespace basalt::models::qwen4exp