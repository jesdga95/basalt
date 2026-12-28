// src/models/mistral5/kernels/sdsa_tail_cache.cuh - 4-way set-associative VRAM cache for host-VMM KV rows.
// Mapped host memory reads bypass L2, so a verify window would re-fetch shared rows over PCIe; filling this
// 16,384-slot cache (4,096 sets x 4 ways) once per layer keeps intra-window and cross-token hits in VRAM with one
// 128-bit tag load per lookup.
//
// The trailing kKvTailSets words at tags + kKvTailSlots hold per-set state: bit 0 is 1 = FREE, 0 = BUSY, and bits
// 1..2 are the round-robin victim way (0..3). Memset to 0xff initializes all tags to -1 (empty) and all sets to FREE.
#pragma once

#include "basalt/kernels/pdl.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;

static_assert(kKvTailWays == 4, "tail_row_ptr and tag loads assume 4 ways per set");
static_assert(kKvTailSets == 4096, "Fibonacci shift >> 20 assumes 4,096 sets");
static_assert(kKvTailSets >= 4 && (kKvTailSets & (kKvTailSets - 1)) == 0, "kKvTailSets must be a power of 2 >= 4");
static_assert(kKvTailTagInts == kKvTailSlots + kKvTailSets, "trailing state word per set");

struct KvTail {
    uint8_t* data = nullptr;
    int32_t* tags = nullptr;
};

__device__ __forceinline__ int kv_tail_set(int key) {
    return (int) ((((uint32_t) key * 2654435761u) >> 20) & (uint32_t) (kKvTailSets - 1));
}

__device__ __forceinline__ void kv_tail_invalidate(int32_t* tail_tags, int key) {
    if (key < 0) return;
    const int base = kv_tail_set(key) * kKvTailWays;
#pragma unroll
    for (int w = 0; w < kKvTailWays; ++w) {
        if (tail_tags[base + w] == key) tail_tags[base + w] = -1;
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

__device__ __forceinline__ const uint8_t* tail_row_ptr(KvTail tail, int key, size_t rb) {
    if (tail.tags && key >= 0) {
        const int set = kv_tail_set(key);
        const int4 t = reinterpret_cast<const int4*>(tail.tags)[set];
        const int base = set * kKvTailWays;
        if (t.x == key) return tail.data + (size_t) base * rb;
        if (t.y == key) return tail.data + (size_t) (base + 1) * rb;
        if (t.z == key) return tail.data + (size_t) (base + 2) * rb;
        if (t.w == key) return tail.data + (size_t) (base + 3) * rb;
    }
    return nullptr;
}

__global__ void __launch_bounds__(256) kv_tail_fill_kernel(
    const int32_t* __restrict__ pos, const int32_t* __restrict__ sel, int rows, int top_k, int fill_k,
    const uint8_t* __restrict__ kv_host, const uint8_t* const* __restrict__ row_kv, size_t kv_cs,
    KvTail tail_arg, int r0, size_t rb) {
    bk::pdl_wait();
    const int idx = (int) (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5));
    if (idx >= rows * fill_k) return;
    const int lane = threadIdx.x & 31;
    const int r = idx / fill_k, j = idx - r * fill_k;
    const int rr = r0 + r;
    const uint8_t* kv = row_kv ? row_kv[rr] : kv_host;
    const KvTail tail =
        row_kv ? (tail_arg.data && tail_arg.tags
                      ? KvTail{const_cast<uint8_t*>(reinterpret_cast<const uint8_t* const*>(tail_arg.data)[rr]),
                               reinterpret_cast<int32_t* const*>(tail_arg.tags)[rr]}
                      : KvTail{})
               : tail_arg;
    if (!kv || !tail.data || !tail.tags) return;
    if ((((uintptr_t) kv | (uintptr_t) tail.data | (uintptr_t) tail.tags) & 15u) != 0u) return;
    const int32_t n = pos[r] + 1;
    const int32_t key = (n > top_k) ? __ldg(sel + (size_t) r * top_k + j) : (j < n ? j : -1);
    if (key < 0) return;
    const int set = kv_tail_set(key);
    const int base = set * kKvTailWays;
    uint32_t* st_ptr = reinterpret_cast<uint32_t*>(tail.tags + kKvTailSlots + set);
    int slot = -1;
    uint32_t cur_st = 0;
    if (lane == 0) {
        // Fast path: check all 4 tags in L2 before touching the per-set state word.
        const int4 fast = load_tags_cv(tail.tags + base);
        if (fast.x != key && fast.y != key && fast.z != key && fast.w != key) {
            cur_st = *reinterpret_cast<const volatile uint32_t*>(st_ptr);
            // Non-blocking claim: if another warp holds this set, skip filling (zero-copy fallback this step).
            if ((cur_st & 1u) == 1u && atomicCAS(st_ptr, cur_st, cur_st & ~1u) == cur_st) {
                __threadfence();
                const int4 t = load_tags_cv(tail.tags + base);
                if (t.x == key || t.y == key || t.z == key || t.w == key) {
                    atomicExch(st_ptr, cur_st | 1u);
                } else {
                    int w;
                    if (t.x == -1) w = 0;
                    else if (t.y == -1) w = 1;
                    else if (t.z == -1) w = 2;
                    else if (t.w == -1) w = 3;
                    else w = (int) ((cur_st >> 1) & 3u);
                    slot = base + w;
                    atomicExch(tail.tags + slot, -2);
                }
            }
        }
    }
    slot = __shfl_sync(0xffffffffu, slot, 0);
    if (slot < 0) return;
    const uint8_t* src = kv + (size_t) key * kv_cs;
    uint8_t* dst = tail.data + (size_t) slot * rb;
    const int n4 = (int) (rb >> 4);
    for (int i = lane; i < n4; i += 32)
        reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
    __threadfence();
    __syncwarp();
    if (lane == 0) {
        atomicExch(tail.tags + slot, key);
        __threadfence();
        atomicExch(st_ptr, (cur_st + 2u) | 1u);
    }
}

}  // namespace
}  // namespace basalt::models::mistral5
