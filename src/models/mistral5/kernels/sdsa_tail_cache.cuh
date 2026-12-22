// src/models/mistral5/kernels/sdsa_tail_cache.cuh - small direct-mapped VRAM cache for streamed KV tail rows.
// Mapped host memory reads bypass L2 on SM120, so a 4-row verify window would re-fetch shared tail rows up to 4x over
// PCIe; filling this cache once per layer keeps both intra-window and cross-token tail hits in VRAM.
#pragma once

#include "basalt/kernels/pdl.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace basalt::models::mistral5 {

namespace bk = basalt::kernels;

struct KvTail {
    uint8_t* data = nullptr;
    int32_t* tags = nullptr;
};

__device__ __forceinline__ int kv_tail_slot(int key) {
    return (int) (((uint32_t) key * 2654435761u) & (uint32_t) (kKvTailSlots - 1));
}

__device__ __forceinline__ uint8_t* tail_row_ptr(KvTail tail, int key, size_t rb) {
    if (tail.tags) {
        const int s = kv_tail_slot(key);
        if (tail.tags[s] == key) return tail.data + (size_t) s * rb;
    }
    return nullptr;
}

__global__ void __launch_bounds__(256) kv_tail_fill_kernel(
    const int32_t* __restrict__ pos, const int32_t* __restrict__ sel, int rows, int top_k, int resident,
    uint8_t* const* __restrict__ pages, uint8_t* __restrict__ data, int32_t* __restrict__ tags, size_t rb) {
    bk::pdl_wait();
    const int idx = (int) (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5));
    if (idx >= rows * top_k) return;
    const int lane = threadIdx.x & 31;
    const int r = idx / top_k, j = idx - r * top_k;
    const int32_t n = pos[r] + 1;
    const int32_t key = (n > top_k) ? sel[idx] : (j < n ? j : -1);
    if (key < resident) return;
    const int s = kv_tail_slot(key);
    int claimed = 0;
    if (lane == 0) {
        const int32_t cur = *reinterpret_cast<const volatile int32_t*>(tags + s);
        if (cur != key && cur != -2) claimed = (atomicCAS(tags + s, cur, -2) == cur);
    }
    claimed = __shfl_sync(0xffffffffu, claimed, 0);
    if (!claimed) return;
    const int p = key - resident;
    const uint8_t* src = pages[p / kKvPage] + (size_t) (p % kKvPage) * rb;
    uint8_t* dst = data + (size_t) s * rb;
    const int n4 = (int) (rb >> 4);
    for (int i = lane; i < n4; i += 32)
        reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
    __syncwarp();
    if (lane == 0) {
        __threadfence();
        atomicExch(tags + s, key);
    }
}

}  // namespace basalt::models::mistral5
