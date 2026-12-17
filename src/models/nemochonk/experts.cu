// MXFP4 routed experts. The router and the pointer table stay on device.
#include "experts.hpp"
#include "nano.hpp"

#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/fp8_tma/common.cuh"
#include "kernels/cuda/fp4_cvt.cuh"
#include "kernels/cuda/mx_mma.cuh"

#include <stdexcept>
#include <string>

namespace basalt::models::nemochonk {
namespace {

namespace bk = basalt::kernels;

__device__ __forceinline__ float dot8(uint32_t packed, float4 x0, float4 x1) {
    uint32_t pairs[4];
    bk::e2m1x8_f16x2(packed, pairs);
    float2 w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = __half22float2(*reinterpret_cast<const __half2*>(&pairs[i]));
    return (w[0].x * x0.x + w[0].y * x0.y) + (w[1].x * x0.z + w[1].y * x0.w)
         + (w[2].x * x1.x + w[2].y * x1.y) + (w[3].x * x1.z + w[3].y * x1.w);
}

// One warp owns a contiguous piece of a row. Fetch its E8M0 scales together
// so that reading mapped memory needs only one scale transaction per warp.
template <int Cols>
__device__ __forceinline__ float dot_stage(int lane, const uint8_t* w, const uint8_t* scales, const float* x) {
    static_assert(Cols % 256 == 0 && Cols <= 1024);
    const uint32_t s = lane < Cols / 32 ? scales[lane] : 0;
    const auto* words = reinterpret_cast<const uint32_t*>(w);
    const auto* vec = reinterpret_cast<const float4*>(x);
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < Cols / 256; ++i) {
        const int j = i * 32 + lane;
        const float scale = bk::mxmma::ue8m0_f32(__shfl_sync(0xffffffffu, s, j / 4));
        sum = fmaf(scale, dot8(words[j], vec[2 * j], vec[2 * j + 1]), sum);
    }
    return sum;
}

__device__ __forceinline__ void up_stage(int row, int slot, int lane, const uint8_t* const* table,
                                         const int* ids, const float* x, float* mid) {
    const uint8_t* w = table[ids[slot]];
    const uint8_t* s = w + kExpertMatrixBytes;
    const float dot = dot_stage<kExpertLatent>(lane, w + row * (kExpertLatent / 2),
                                               s + row * (kExpertLatent / 32), x);
    const float v = bk::fp8_tma::warp_reduce_sum(dot);
    if (lane == 0) {
        const float a = 16.f * tanhf(fmaxf(v, 0.f) / 16.f);
        mid[slot * kExpertHidden + row] = a * a;
    }
}

__global__ void up_kernel(const uint8_t* const* table, const int* ids, const float* x, float* mid) {
    up_stage(blockIdx.x * 4 + threadIdx.x / 32, blockIdx.y, threadIdx.x % 32, table, ids, x, mid);
}

__device__ __forceinline__ void down_stage(int row, int slot, int tid, const uint8_t* const* table,
                                           const int* ids, const float* mid, float* partial, float* sums) {
    constexpr int cols = kExpertHidden / 4;
    const uint8_t* w = table[ids[slot]] + kExpertMatrixBytes + kExpertScaleBytes;
    const uint8_t* s = w + kExpertMatrixBytes;
    const int start = (tid / 32) * cols;
    const int off = row * kExpertHidden + start;
    const float dot = dot_stage<cols>(tid % 32, w + off / 2, s + off / 32, mid + slot * kExpertHidden + start);
    const float v = bk::fp8_tma::block_reduce_sum<128>(dot, sums);
    if (tid == 0) partial[slot * kExpertLatent + row] = v;
}

__global__ void down_kernel(const uint8_t* const* table, const int* ids, const float* mid, float* partial) {
    __shared__ float sums[4];
    down_stage(blockIdx.x, blockIdx.y, threadIdx.x, table, ids, mid, partial, sums);
}

__device__ __forceinline__ void mix_stage(int channel, const float* weights, const float* partial, float* out) {
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < kExpertTopK; ++i) v = fmaf(weights[i], partial[i * kExpertLatent + channel], v);
    out[channel] = v;
}

__global__ void mix_kernel(const float* weights, const float* partial, float* out) {
    mix_stage(blockIdx.x * 128 + threadIdx.x, weights, partial, out);
}

constexpr int kExperts = 512;

struct Groups {
    int* bounds;
    int* tok;
    int* dst;
    int* expert;

    // Narrow grids visit the first sorted pair of each run, wide grids
    // visit each expert directly. An empty run never reads the blob.
    __device__ int group(int index, int count) const {
        if (count < kExperts) {
            const int e = expert[index];
            return bounds[e] == index ? e : -1;
        }
        return bounds[index] < bounds[index + 1] ? index : -1;
    }
};

// Keep each lane's portion of the row in registers across the entire run
// so every routed expert crosses the host bus at most once per batch.
template <int Cols>
struct PackedRow {
    static_assert(Cols % 256 == 0 && Cols <= 1024);
    uint32_t words[Cols / 256];
    float scale[Cols / 256];

    __device__ void load(int lane, const uint8_t* base, int offset) {
        const uint8_t* scales = base + kExpertMatrixBytes + offset / 32;
        const uint32_t s = lane < Cols / 32 ? scales[lane] : 0;
        const auto* w = reinterpret_cast<const uint32_t*>(base + offset / 2);
#pragma unroll
        for (int i = 0; i < Cols / 256; ++i) {
            const int j = i * 32 + lane;
            words[i] = w[j];
            scale[i] = bk::mxmma::ue8m0_f32(__shfl_sync(0xffffffffu, s, j / 4));
        }
    }

    __device__ float dot(int lane, const float* x) const {
        const auto* vec = reinterpret_cast<const float4*>(x);
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < Cols / 256; ++i) {
            const int j = i * 32 + lane;
            sum = fmaf(scale[i], dot8(words[i], vec[2 * j], vec[2 * j + 1]), sum);
        }
        return sum;
    }
};

__device__ __forceinline__ void grouped_up_stage(int row, int e, int lane, Groups g, const uint8_t* const* table,
                                                 const float* x, float* mid) {
    if (e < 0) return;
    PackedRow<kExpertLatent> packed;
    packed.load(lane, table[e], row * kExpertLatent);
    const int end = g.bounds[e + 1];
    for (int j = g.bounds[e]; j < end; ++j) {
        const float v = bk::fp8_tma::warp_reduce_sum(packed.dot(lane, x + g.tok[j] * kExpertLatent));
        if (lane == 0) {
            const float a = 16.f * tanhf(fmaxf(v, 0.f) / 16.f);
            mid[g.dst[j] * kExpertHidden + row] = a * a;
        }
    }
}

__global__ void grouped_up_kernel(Groups g, const uint8_t* const* table, const float* x, float* mid) {
    grouped_up_stage(blockIdx.x * 4 + threadIdx.x / 32, g.group(blockIdx.y, gridDim.y), threadIdx.x % 32,
                     g, table, x, mid);
}

__device__ __forceinline__ void grouped_down_stage(int row, int e, int tid, Groups g, const uint8_t* const* table,
                                                   const float* mid, float* partial, float (*sums)[4]) {
    if (e < 0) return;
    constexpr int cols = kExpertHidden / 4;
    const int start = (tid / 32) * cols;
    PackedRow<cols> packed;
    packed.load(tid % 32, table[e] + kExpertMatrixBytes + kExpertScaleBytes, row * kExpertHidden + start);
    const int end = g.bounds[e + 1];
    for (int j = g.bounds[e]; j < end; ++j) {
        const int slot = g.dst[j];
        const float dot = packed.dot(tid % 32, mid + slot * kExpertHidden + start);
        // Alternate scratch rows so warp zero can finish reading the last
        // reduction before the other warps write the next one.
        const float v = bk::fp8_tma::block_reduce_sum<128>(dot, sums[j & 1]);
        if (tid == 0) partial[slot * kExpertLatent + row] = v;
    }
}

__global__ void grouped_down_kernel(Groups g, const uint8_t* const* table, const float* mid, float* partial) {
    __shared__ float sums[2][4];
    grouped_down_stage(blockIdx.x, g.group(blockIdx.y, gridDim.y), threadIdx.x, g, table, mid, partial, sums);
}

__global__ void grouped_mix_kernel(const float* weights, const float* partial, float* out) {
    const int slot = blockIdx.y * kExpertTopK;
    mix_stage(blockIdx.x * 128 + threadIdx.x, weights + slot, partial + slot * kExpertLatent,
              out + blockIdx.y * kExpertLatent);
}

}  // namespace

void experts(const uint8_t* const* table, const int* ids, const float* weights, const float* x,
             float* mid, float* partial, float* out, cudaStream_t stream) {
    up_kernel<<<dim3(kExpertHidden / 4, kExpertTopK), 128, 0, stream>>>(table, ids, x, mid);
    down_kernel<<<dim3(kExpertLatent, kExpertTopK), 128, 0, stream>>>(table, ids, mid, partial);
    mix_kernel<<<kExpertLatent / 128, 128, 0, stream>>>(weights, partial, out);
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nemochonk experts: ") + cudaGetErrorString(e));
}

size_t experts_scratch_bytes(int n) {
    if (n < 0 || n > prompt_rows) throw std::invalid_argument("nemochonk: unsupported expert batch size");
    const int pairs = n * kExpertTopK;
    return (kExperts + 1 + 3 * pairs) * sizeof(int) + bk::moe_sort_scratch(pairs, kExperts);
}

void experts_batch(const uint8_t* const* table, const int* ids, const float* weights, const float* x,
                   float* mid, float* partial, float* out, int n, void* scratch, cudaStream_t stream) {
    if (n == 0) return;
    if (n == 1) return experts(table, ids, weights, x, mid, partial, out, stream);
    if (n < 0 || n > prompt_rows || !scratch) throw std::invalid_argument("nemochonk: invalid expert batch");
    const int pairs = n * kExpertTopK;
    auto* bounds = static_cast<int*>(scratch);
    auto* tok = bounds + kExperts + 1;
    Groups g{bounds, tok, tok + pairs, tok + 2 * pairs};
    bk::moe_sort(ids, n, kExpertTopK, kExperts, g.expert + pairs, g.bounds, g.tok, g.dst, g.expert, stream);
    const int groups = pairs < kExperts ? pairs : kExperts;
    grouped_up_kernel<<<dim3(kExpertHidden / 4, groups), 128, 0, stream>>>(g, table, x, mid);
    grouped_down_kernel<<<dim3(kExpertLatent, groups), 128, 0, stream>>>(g, table, mid, partial);
    grouped_mix_kernel<<<dim3(kExpertLatent / 128, n), 128, 0, stream>>>(weights, partial, out);
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nemochonk batched experts: ") + cudaGetErrorString(e));
}

}  // namespace basalt::models::nemochonk
