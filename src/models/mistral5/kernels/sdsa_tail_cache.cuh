// src/models/mistral5/kernels/sdsa_tail_cache.cuh - 4-way set-associative VRAM cache for streamed KV tail rows.
// Mapped host memory reads bypass L2 on SM120, so a 4-row verify window would re-fetch shared tail rows up to 4x over
// PCIe; filling this 16,384-slot cache (4,096 sets x 4 ways, ~83 MiB/card with MTP) once per layer keeps both
// intra-window and cross-token tail hits in VRAM with one 128-bit tag load per lookup.
//
// The trailing kKvTailSets words at tags + kKvTailSlots hold per-set state: bit 0 is 1 = FREE, 0 = BUSY, and bits
// 1..2 are the round-robin victim way (0..3). Memset to 0xff initializes all tags to -1 (empty) and all sets to FREE.
#pragma once

#include "basalt/kernels/pdl.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace basalt::models::mistral5 {

namespace bk = basalt::kernels;

static_assert(kKvTailWays == 4, "tail_row_ptr and tag loads assume 4 ways per set");
static_assert((kKvTailSets & (kKvTailSets - 1)) == 0, "kKvTailSets must be a power of 2");
static_assert(kKvTailTagInts == kKvTailSlots + kKvTailSets, "trailing state word per set");

struct KvTail {
    uint8_t* data = nullptr;
    int32_t* tags = nullptr;
    int32_t slot = 0;
};

__device__ __forceinline__ int32_t kv_tail_tag(int32_t slot, int key) {
    return (slot << kKvTailKeyBits) | key;
}

__device__ __forceinline__ int kv_tail_set(int32_t tag) {
    const uint32_t k = (uint32_t) tag & (uint32_t) kKvTailKeyMask;
    const uint32_t s = (uint32_t) tag >> kKvTailKeyBits;
    return (int) (((k ^ (s * 1009u)) * 2654435761u) & (uint32_t) (kKvTailSets - 1));
}

__device__ __forceinline__ void kv_tail_invalidate(int32_t* tail_tags, int32_t tag) {
    const int base = kv_tail_set(tag) * kKvTailWays;
#pragma unroll
    for (int w = 0; w < kKvTailWays; ++w) {
        if (tail_tags[base + w] == tag) tail_tags[base + w] = -1;
    }
}

__device__ __forceinline__ int4 load_tags_cv(const int32_t* p) {
    int4 t;
    asm volatile("ld.global.cv.v4.s32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(t.x), "=r"(t.y), "=r"(t.z), "=r"(t.w)
                 : "l"(p)
                 : "memory");
    return t;
}

__device__ __forceinline__ uint8_t* tail_row_ptr(KvTail tail, int key, size_t rb) {
    if (tail.tags) {
        const int32_t tag = kv_tail_tag(tail.slot, key);
        const int set = kv_tail_set(tag);
        const int4 t = reinterpret_cast<const int4*>(tail.tags)[set];
        const int base = set * kKvTailWays;
        if (t.x == tag) return tail.data + (size_t) base * rb;
        if (t.y == tag) return tail.data + (size_t) (base + 1) * rb;
        if (t.z == tag) return tail.data + (size_t) (base + 2) * rb;
        if (t.w == tag) return tail.data + (size_t) (base + 3) * rb;
    }
    return nullptr;
}

__global__ void __launch_bounds__(256) kv_tail_clear_slot_kernel(int32_t* __restrict__ tags, int32_t slot) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= kKvTailSlots) return;
    const int32_t t = tags[i];
    if (t >= 0 && (t >> kKvTailKeyBits) == slot) tags[i] = -1;
}

__global__ void __launch_bounds__(256) kv_tail_fill_kernel(
    const int32_t* __restrict__ pos, const int32_t* __restrict__ sel, int rows, int top_k, int resident,
    uint8_t* const* __restrict__ pages, uint8_t* __restrict__ data, int32_t* __restrict__ tags, size_t rb,
    int32_t tail_slot, const KvRows* __restrict__ row_cache) {
    bk::pdl_wait();
    const int idx = (int) (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5));
    if (idx >= rows * top_k || !data || !tags) return;
    const int lane = threadIdx.x & 31;
    const int r = idx / top_k, j = idx - r * top_k;
    int32_t slot_id = tail_slot;
    if (row_cache) {
        const KvRows* rc = row_cache + r;
        pages = rc->pages;
        slot_id = rc->tail_slot;
        if (!pages) return;
    }
    const int32_t n = pos[r] + 1;
    const int32_t key = (n > top_k) ? sel[idx] : (j < n ? j : -1);
    if (key < resident) return;
    const int32_t tag = kv_tail_tag(slot_id, key);
    const int set = kv_tail_set(tag);
    const int base = set * kKvTailWays;
    uint32_t* st_ptr = reinterpret_cast<uint32_t*>(tags + kKvTailSlots + set);
    int slot = -1;
    uint32_t cur_st = 0;
    if (lane == 0) {
        // Fast path: check all 4 tags in L2 before touching the per-set state word.
        const int4 fast = load_tags_cv(tags + base);
        if (fast.x != tag && fast.y != tag && fast.z != tag && fast.w != tag) {
            cur_st = *reinterpret_cast<const volatile uint32_t*>(st_ptr);
            // Non-blocking claim: if another warp holds this set, skip filling (zero-copy fallback this step).
            if ((cur_st & 1u) == 1u && atomicCAS(st_ptr, cur_st, cur_st & ~1u) == cur_st) {
                __threadfence();
                const int4 t = load_tags_cv(tags + base);
                if (t.x == tag || t.y == tag || t.z == tag || t.w == tag) {
                    atomicExch(st_ptr, cur_st | 1u);
                } else {
                    int w;
                    if (t.x == -1) w = 0;
                    else if (t.y == -1) w = 1;
                    else if (t.z == -1) w = 2;
                    else if (t.w == -1) w = 3;
                    else w = (int) ((cur_st >> 1) & 3u);
                    slot = base + w;
                    atomicExch(tags + slot, -2);
                }
            }
        }
    }
    slot = __shfl_sync(0xffffffffu, slot, 0);
    if (slot < 0) return;
    const int p = key - resident;
    const uint8_t* src = pages[p / kKvPage] + (size_t) (p % kKvPage) * rb;
    uint8_t* dst = data + (size_t) slot * rb;
    const int n4 = (int) (rb >> 4);
    for (int i = lane; i < n4; i += 32)
        reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
    __threadfence();
    __syncwarp();
    if (lane == 0) {
        atomicExch(tags + slot, tag);
        __threadfence();
        atomicExch(st_ptr, (cur_st + 2u) | 1u);
    }
}

}  // namespace basalt::models::mistral5
