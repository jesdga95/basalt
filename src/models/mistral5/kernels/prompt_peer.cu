// src/models/mistral5/kernels/prompt_peer.cu - a prompt pass's routed pairs split between the main card and a second card
// that computes some of them: the split of the choices, the second card's weighted partial row a token, and its place among
// the main card's rows before latent_combine.
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {

namespace {

constexpr int kThreads = 256;
constexpr int kMaxSlots = 16;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

__device__ void split_stage(int i, const int32_t* __restrict__ ids, int n, const uint8_t* __restrict__ map,
                            int32_t* __restrict__ mine, int32_t* __restrict__ theirs) {
    if (i >= n) return;
    const int32_t id = ids[i];
    const bool p = id >= 0 && map[id];
    mine[i] = p ? -1 : id;
    theirs[i] = p ? id : -1;
}

// part[r] = the sum, in slot order, of rw * e over the row's slots with an id (e's row of pair r * k + slot)
__device__ void partial_stage(int r, const float* __restrict__ e, const int32_t* __restrict__ ids, const float* __restrict__ rw,
                              int k, int width, float* __restrict__ part) {
    float w[kMaxSlots];
#pragma unroll
    for (int j = 0; j < kMaxSlots; ++j) w[j] = (j < k && ids[(size_t) r * k + j] >= 0) ? rw[(size_t) r * k + j] : 0.f;
    float* o = part + (size_t) r * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float v = 0.f;
#pragma unroll
        for (int j = 0; j < kMaxSlots; ++j)
            if (w[j] != 0.f) v += w[j] * e[((size_t) r * k + j) * width + i];
        o[i] = v;
    }
}

// The row's slots the second card computed: the one with the largest weight takes part / weight and the others 0, so
// latent_combine's weighted sum over the slots adds the second card's part to the main card's pairs.
__device__ void place_stage(int r, float* __restrict__ e, const int32_t* __restrict__ ids, const uint8_t* __restrict__ map,
                            const float* __restrict__ rw, const float* __restrict__ part, int k, int width) {
    int s0 = -1;
    float best = 0.f;
    unsigned mask = 0;
    for (int j = 0; j < k; ++j) {
        const int32_t id = ids[(size_t) r * k + j];
        if (id >= 0 && map[id]) {
            mask |= 1u << j;
            const float a = fabsf(rw[(size_t) r * k + j]);
            if (s0 < 0 || a > best) s0 = j, best = a;
        }
    }
    if (!mask) return;
    const float inv = best > 0.f ? 1.0f / rw[(size_t) r * k + s0] : 0.f;
    for (int j = 0; j < k; ++j) {
        if (!(mask >> j & 1u)) continue;
        float* row = e + ((size_t) r * k + j) * width;
        const float* p = part + (size_t) r * width;
        for (int i = threadIdx.x; i < width; i += blockDim.x) row[i] = j == s0 ? p[i] * inv : 0.f;
    }
}

__global__ void split_kernel(const int32_t* ids, int n, const uint8_t* map, int32_t* mine, int32_t* theirs) {
    split_stage(blockIdx.x * blockDim.x + threadIdx.x, ids, n, map, mine, theirs);
}

__global__ void partial_kernel(const float* e, const int32_t* ids, const float* rw, int k, int width, float* part) {
    partial_stage(blockIdx.x, e, ids, rw, k, width, part);
}

__global__ void place_kernel(float* e, const int32_t* ids, const uint8_t* map, const float* rw, const float* part, int k,
                             int width) {
    place_stage(blockIdx.x, e, ids, map, rw, part, k, width);
}

}  // namespace

void prompt_split(const int32_t* ids, int n, const uint8_t* map, int32_t* mine, int32_t* theirs, void* stream) {
    if (n <= 0) return;
    split_kernel<<<(n + kThreads - 1) / kThreads, kThreads, 0, (cudaStream_t) stream>>>(ids, n, map, mine, theirs);
    check("prompt_split");
}

void prompt_partial(const float* e, const int32_t* ids, const float* rw, int rows, int k, int width, float* part, void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots) throw std::runtime_error("mistral5 prompt_partial: more than 16 slots a row");
    partial_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(e, ids, rw, k, width, part);
    check("prompt_partial");
}

void prompt_place(float* e, const int32_t* ids, const uint8_t* map, const float* rw, const float* part, int rows, int k,
                  int width, void* stream) {
    if (rows <= 0) return;
    if (k > 32) throw std::runtime_error("mistral5 prompt_place: more than 32 slots a row");
    place_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(e, ids, map, rw, part, k, width);
    check("prompt_place");
}

}  // namespace basalt::models::mistral5
