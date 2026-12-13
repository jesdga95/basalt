// src/models/qwen4exp/kernels/qsa_select_common.cuh - what the kernels of qsa_select.cu share: the indexer
// geometry, the block and top-k widths and the float-to-key order.
#pragma once

#include "basalt/models/qwen4exp/kernels/qsa.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace basalt::kernels {
namespace {

constexpr int IDX_DIM = 128, IDX_HEADS = 4, R = 4;
constexpr int SCORE_WARPS = 8;
constexpr int TOPK_T = 256;

// A lane owns four dimensions. Keep prefetched keys packed until their arithmetic starts.
__device__ __forceinline__ float4 key_dims(float4 k) { return k; }
__device__ __forceinline__ float4 key_dims(uint2 k) {
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&k.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&k.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ float4 read_key(const float* pooled, int64_t ps, const float* dead,
                                           int64_t b, int64_t n_bid, int lane) {
    if (b == n_bid) return reinterpret_cast<const float4*>(dead)[lane];
    const float* row = pooled + b * ps;   // the stride counts 4-byte words for both layouts
    if (qsa_pooled_fp16(IDX_DIM, ps)) return key_dims(reinterpret_cast<const uint2*>(row)[lane]);
    return reinterpret_cast<const float4*>(row)[lane];
}

__device__ __forceinline__ uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

}  // namespace
}  // namespace basalt::kernels
