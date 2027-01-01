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
        atomicCAS(tail_tags + base + w, key, -1);
    }
}

__device__ __forceinline__ int32_t ld_relaxed_s32(const int32_t* p) {
    int32_t v;
    asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t ld_relaxed_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t cas_acquire_u32(uint32_t* p, uint32_t expected, uint32_t desired) {
    uint32_t old;
    asm volatile("atom.acquire.gpu.global.cas.b32 %0, [%1], %2, %3;"
                 : "=r"(old)
                 : "l"(p), "r"(expected), "r"(desired)
                 : "memory");
    return old;
}

__device__ __forceinline__ void st_relaxed_s32(int32_t* p, int32_t v) {
    asm volatile("st.relaxed.gpu.global.s32 [%0], %1;" : : "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void st_release_s32(int32_t* p, int32_t v) {
    asm volatile("st.release.gpu.global.s32 [%0], %1;" : : "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void st_release_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" : : "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ KvTail resolve_row_tail(const uint8_t* kv, const uint8_t* const* row_kv, KvTail tail_arg,
                                                   int rr) {
    const KvTail t =
        row_kv ? (tail_arg.data && tail_arg.tags
                      ? KvTail{const_cast<uint8_t*>(reinterpret_cast<const uint8_t* const*>(tail_arg.data)[rr]),
                               reinterpret_cast<int32_t* const*>(tail_arg.tags)[rr]}
                      : KvTail{})
               : tail_arg;
    if (!kv || !t.data || !t.tags) return {};
    if ((((uintptr_t) kv | (uintptr_t) t.data | (uintptr_t) t.tags) & 15u) != 0u) return {};
    return t;
}

__device__ __forceinline__ const uint8_t* tail_row_ptr(KvTail tail, int key, size_t rb) {
    if (tail.data && tail.tags && key >= 0) {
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
    const KvTail tail = resolve_row_tail(kv, row_kv, tail_arg, rr);
    if (!tail.data || !tail.tags) return;
    const int32_t n = pos[r] + 1;
    const int32_t key = (n > top_k) ? __ldg(sel + (size_t) r * top_k + j) : (j < n ? j : -1);
    if (key < 0) return;
    const int set = kv_tail_set(key);
    const int base = set * kKvTailWays;
    uint32_t* st_ptr = reinterpret_cast<uint32_t*>(tail.tags + kKvTailSlots + set);
    int slot = -1;
    uint32_t cur_st = 0;
    if (lane == 0) {
        // Fast path: device-scope atomic relaxed probes before touching the per-set state word.
        const int32_t f0 = ld_relaxed_s32(tail.tags + base);
        const int32_t f1 = ld_relaxed_s32(tail.tags + base + 1);
        const int32_t f2 = ld_relaxed_s32(tail.tags + base + 2);
        const int32_t f3 = ld_relaxed_s32(tail.tags + base + 3);
        if (f0 != key && f1 != key && f2 != key && f3 != key) {
            cur_st = ld_relaxed_u32(st_ptr);
            // Non-blocking claim: if another warp holds this set, skip filling (zero-copy fallback this step).
            if ((cur_st & 1u) == 1u && cas_acquire_u32(st_ptr, cur_st, cur_st & ~1u) == cur_st) {
                const int32_t t0 = ld_relaxed_s32(tail.tags + base);
                const int32_t t1 = ld_relaxed_s32(tail.tags + base + 1);
                const int32_t t2 = ld_relaxed_s32(tail.tags + base + 2);
                const int32_t t3 = ld_relaxed_s32(tail.tags + base + 3);
                if (t0 == key || t1 == key || t2 == key || t3 == key) {
                    st_release_u32(st_ptr, cur_st | 1u);
                } else {
                    int w;
                    if (t0 == -1) w = 0;
                    else if (t1 == -1) w = 1;
                    else if (t2 == -1) w = 2;
                    else if (t3 == -1) w = 3;
                    else w = (int) ((cur_st >> 1) & 3u);
                    slot = base + w;
                    st_relaxed_s32(tail.tags + slot, -2);
                }
            }
        }
    }
    slot = __shfl_sync(0xffffffffu, slot, 0);
    if (slot < 0) return;
    __syncwarp();
    __threadfence();
    const uint8_t* src = kv + (size_t) key * kv_cs;
    uint8_t* dst = tail.data + (size_t) slot * rb;
    const int n4 = (int) (rb >> 4);
    for (int i = lane; i < n4; i += 32)
        reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
    __threadfence();
    __syncwarp();
    if (lane == 0) {
        st_release_s32(tail.tags + slot, key);
        st_release_u32(st_ptr, (cur_st + 2u) | 1u);
    }
}

}  // namespace
}  // namespace basalt::models::mistral5
