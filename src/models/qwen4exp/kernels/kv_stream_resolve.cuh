#pragma once

#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "kv_disk_fp16.cuh"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

bool check(const char* what, std::string* err = nullptr) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    if (err != nullptr) { *err = std::string("kv_stream: ") + what + ": " + cudaGetErrorString(e); return false; }
    basalt::log::error("basalt", "kv_stream: %s: %s", what, cudaGetErrorString(e));
    std::exit(1);
}

constexpr int RT = 1024;   // the resolve block

// The per-block byte runs of the (up to four) pool arrays: block b of array i is bytes [b * len, (b + 1) * len).
struct Runs {
    const uint8_t* src[4];
    uint8_t* dst[4];
    int len[4];
    int n;
};

// The INT8 pools' runs: codes, then the fp16 scales (host and device callers).
__host__ __device__ Runs runs_int8(const QsaAttnPools& slots, const KvHostPools& host, const QsaShapes& s) {
    const int rows = (int) (s.n_head_kv * s.page_size);
    const int codes = rows * (int) s.head_dim, scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
    Runs r{};
    r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
    r.src[1] = (const uint8_t*) host.v_q;     r.dst[1] = (uint8_t*) slots.v_q;     r.len[1] = codes;
    r.src[2] = (const uint8_t*) host.k_scale; r.dst[2] = (uint8_t*) slots.k_scale; r.len[2] = scales;
    r.src[3] = (const uint8_t*) host.v_scale; r.dst[3] = (uint8_t*) slots.v_scale; r.len[3] = scales;
    r.n = 4;
    return r;
}

// The K8V5 pools' runs: Q8_0 K blocks, then Q5_1 V blocks (host and device callers).
__host__ __device__ Runs runs_k8v5(const QsaAttnPools& slots, const KvHostPools& host, const QsaShapes& s) {
    const int rows = (int) (s.n_head_kv * s.page_size);
    Runs r{};
    r.src[0] = (const uint8_t*) host.k_q80; r.dst[0] = (uint8_t*) slots.k_q80; r.len[0] = rows * (int) kv8_key_bytes((uint64_t) s.head_dim);
    r.src[1] = (const uint8_t*) host.v_q51; r.dst[1] = (uint8_t*) slots.v_q51; r.len[1] = rows * (int) kv8_value_bytes((uint64_t) s.head_dim);
    r.n = 2;
    return r;
}

// NVFP4 pool runs: packed K blocks, then packed V blocks (host and device callers).
__host__ __device__ Runs runs_q4(const QsaAttnPools& slots, const KvHostPools& host, const QsaShapes& s) {
    // (kv_q4_bytes_per_head is host-only; the same size from the block layout)
    const int bytes = (int) (s.n_head_kv * s.page_size) * (int) (s.head_dim / QK4_0) * (int) sizeof(block_q4_0);
    Runs r{};
    r.src[0] = (const uint8_t*) host.k_q4; r.dst[0] = (uint8_t*) slots.k_q4; r.len[0] = bytes;
    r.src[1] = (const uint8_t*) host.v_q4; r.dst[1] = (uint8_t*) slots.v_q4; r.len[1] = bytes;
    r.n = 2;
    return r;
}

// The FP16 pools' runs: the raw K/V planes, no scales (host and device callers).
__host__ __device__ Runs runs_fp16(const QsaAttnPools& slots, const KvHostPools& host, const QsaShapes& s) {
    const int bytes = (int) (s.n_head_kv * s.page_size) * (int) s.head_dim * 2;
    Runs r{};
    r.src[0] = (const uint8_t*) host.k_pool; r.dst[0] = (uint8_t*) slots.k_pool; r.len[0] = bytes;
    r.src[1] = (const uint8_t*) host.v_pool; r.dst[1] = (uint8_t*) slots.v_pool; r.len[1] = bytes;
    r.n = 2;
    return r;
}

Runs runs_of(const QsaAttnPools& slots, const KvHostPools& host, int fmt, const QsaShapes& s) {
    if (fmt == kKvK8V5) return runs_k8v5(slots, host, s);
    if (fmt == kKvQ4) return runs_q4(slots, host, s);
    return fmt == kKvInt8 ? runs_int8(slots, host, s) : runs_fp16(slots, host, s);
}

__device__ __forceinline__ Runs runs_from_slot(const QsaSegSlot& sl, const QsaShapes& s) {
    return sl.k_pool != nullptr ? runs_fp16(sl.pools(), sl.host, s)
         : sl.k_q80 != nullptr  ? runs_k8v5(sl.pools(), sl.host, s)
         : sl.k_q4 != nullptr   ? runs_q4(sl.pools(), sl.host, s)
                                : runs_int8(sl.pools(), sl.host, s);
}

__device__ __forceinline__ void copy_one_run(const uint8_t* src_base, uint8_t* dst_base, int len, long long b,
                                             long long dsl) {
    if (len <= 0) return;
    const uint4* src = reinterpret_cast<const uint4*>(src_base + b * len);
    uint4* dst = reinterpret_cast<uint4*>(dst_base + dsl * len);
    const int n16 = len >> 4;
    for (int i = (int) threadIdx.x; i < n16; i += (int) blockDim.x) dst[i] = src[i];
}

// Explicit 4-plane unroll keeps Runs in registers (zero stack/local spill).
__device__ __forceinline__ void copy_runs_unrolled(const Runs& r, long long b, long long dsl) {
    copy_one_run(r.src[0], r.dst[0], r.len[0], b, dsl);
    copy_one_run(r.src[1], r.dst[1], r.len[1], b, dsl);
    if (r.n > 2) {
        copy_one_run(r.src[2], r.dst[2], r.len[2], b, dsl);
        copy_one_run(r.src[3], r.dst[3], r.len[3], b, dsl);
    }
}

inline KvStreamCounters read_kv_counters(const int32_t* ctl) {
    int32_t c[kKvCtlInts] = {};
    KvStreamCounters r;
    if (ctl == nullptr || basalt::core::device_copy(c, ctl, sizeof(c), cudaMemcpyDeviceToHost) != cudaSuccess) return r;
    const unsigned long long* u = reinterpret_cast<const unsigned long long*>(c + 4);
    r.misses = u[0];
    r.lookups = u[1];
    r.calls = u[2];
    r.overflow = c[3] != 0;
    return r;
}

inline void kv_stream_check_params(const char* tag, int64_t n_slots, const QsaShapes& s, bool check_scale = true) {
    if (check_scale && s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        basalt::log::error("basalt", "%s: a block's scale run must be a multiple of 16 bytes", tag);
        std::exit(1);
    }
    if (n_slots >= 0 && n_slots < kKvStreamMinSlots) {
        basalt::log::error("basalt", "%s: %lld slots < %d resolve block", tag, (long long) n_slots, RT);
        std::exit(1);
    }
}

// Block-wide exclusive prefix sum of one int per thread (RT threads); `total` is the sum over the block.
__device__ int block_scan(int v, int* warp_sums, int& total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) warp_sums[w] = x;
    __syncthreads();
    if (w == 0) {
        int t = warp_sums[lane];
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, t, o);
            if (lane >= o) t += y;
        }
        warp_sums[lane] = t;
    }
    __syncthreads();
    total = warp_sums[31];
    const int excl = x - v + (w > 0 ? warp_sums[w - 1] : 0);
    __syncthreads();
    return excl;
}

// One block's part of a private (`SHARED=false`, KvStreamMap) or cross-slot shared (`SHARED=true`, KvSharedMap)
// CLOCK resolve (RT threads). When `SHARED` is true, every CTA in the grid MUST enter this (passing `owner < 0` or
// `n_q <= 0` for inactive padded segments) so the arrival barrier ctl[12] reaches `n_blocks` deterministically.
template <bool SHARED, typename Map>
__device__ bool resolve_clock_part(const Map& m, int32_t owner, int32_t* pt, const int32_t* __restrict__ ids,
                                   const int32_t* __restrict__ steps, int n_q, int cap, int page_size, int chunk,
                                   int n_chunks, int n_blocks) {
    __shared__ int s_lookups, s_cut, s_last;
    __shared__ int warp_sums[32];
    const int epoch = m.ctl[0] + 1;   // read before this block arrives: only the last block moves it
    if (threadIdx.x == 0) s_lookups = 0;
    __syncthreads();
    // 1. hits take this epoch and their reference bit; a missing block is claimed exactly once (-1 -> -2)
    int lookups = 0;
    if (!SHARED || (owner >= 0 && pt != nullptr && n_q > 0)) {
        for (int q = 0; q < n_q; ++q) {
            const int width = steps[q * kStepCount + kStepWidth];
            const int32_t* qi = ids + (long long) q * cap;
            for (int i = chunk * RT + (int) threadIdx.x; i < width; i += n_chunks * RT) {
                const int b = qi[i] / page_size;
                if (i > 0 && qi[i - 1] / page_size == b) continue;   // ids are ascending: one lookup per block
                ++lookups;
                const int sl = atomicCAS(&pt[b], -1, -2);
                if (sl >= 0) {
                    atomicExch(&m.slot_stamp[sl], epoch);
                    atomicExch(&m.slot_ref[sl], 1);
                } else if (sl == -1) {
                    const int idx = atomicAdd(&m.ctl[10], 1);
                    if (idx < (int) m.n_slots) {
                        if constexpr (SHARED) m.miss_owner[idx] = owner;
                        m.miss_block[idx] = b;
                    } else {
                        atomicExch(&pt[b], -1);
                    }
                }
            }
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);   // most threads see none: skip the shared atomic
    __threadfence();                                   // this thread's stamps and claims, before the block arrives
    __syncthreads();
    if (threadIdx.x == 0) {
        if (s_lookups > 0) atomicAdd(reinterpret_cast<unsigned long long*>(m.ctl + 4) + 1, (unsigned long long) s_lookups);
        s_last = atomicAdd(&m.ctl[12], 1) == n_blocks - 1;
    }
    __syncthreads();
    if (!s_last) return false;
    __threadfence();   // the other blocks' stores are visible below; they are read past L1 (__ldcg)
    // 2. one victim per miss: a clock sweep from the hand. A slot this call uses (stamp == epoch) is never taken;
    //    a referenced one loses its bit as the hand passes it and is taken on the next pass.
    const int raw_need = __ldcg(&m.ctl[10]), n = (int) m.n_slots;
    const int need = raw_need < n ? raw_need : n;
    int hand = m.ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += RT) {
        const int j = (int) (((long long) hand + threadIdx.x) % n);
        const bool mine = __ldcg(&m.slot_stamp[j]) == epoch;
        bool is_free;
        if constexpr (SHARED) is_free = m.slot_owner[j] < 0;
        else is_free = m.slot_block[j] < 0;
        const bool cand = !mine && (is_free || __ldcg(&m.slot_ref[j]) == 0);
        int total = 0;
        const int rank = block_scan(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (threadIdx.x == 0) s_cut = RT;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = threadIdx.x + 1;   // the hand stops just past the last slot taken
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;   // taken: a sweep that wraps around must not take it twice
        } else if (threadIdx.x < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        hand = (int) (((long long) hand + cut) % n);
        __syncthreads();
    }
    // 3. re-point the table; the copy kernel fills the slots
    const int placed = got < need ? got : need;
    for (int k = threadIdx.x; k < need; k += RT) {
        const int b = __ldcg(&m.miss_block[k]);
        if constexpr (SHARED) {
            const int o = __ldcg(&m.miss_owner[k]);
            if (k >= placed) { m.page_tables[o][b] = -1; continue; }
            const int sl = m.miss_slot[k];
            const int old_o = m.slot_owner[sl], old_b = m.slot_block[sl];
            if (old_o >= 0 && old_b >= 0) m.page_tables[old_o][old_b] = -1;
            m.slot_owner[sl] = o;
            m.slot_block[sl] = b;
            m.slot_stamp[sl] = epoch;
            m.slot_ref[sl] = 1;
            m.page_tables[o][b] = sl;
        } else {
            if (k >= placed) { m.page_table[b] = -1; continue; }
            const int sl = m.miss_slot[k];
            const int old = m.slot_block[sl];
            if (old >= 0) m.page_table[old] = -1;
            m.slot_block[sl] = b;
            m.slot_stamp[sl] = epoch;
            m.slot_ref[sl] = 1;
            m.page_table[b] = sl;
        }
    }
    if (threadIdx.x == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < raw_need) m.ctl[3] = 1;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long) placed;
        c[2] += 1ull;
        m.ctl[10] = 0;   // ready for the next call
        atomicExch(&m.ctl[12], 0);
    }
    return true;
}

__device__ __forceinline__ bool resolve_part(const KvStreamMap& m, const int32_t* __restrict__ ids,
                                             const int32_t* __restrict__ steps, int n_q, int cap, int page_size,
                                             int chunk, int n_chunks, int n_blocks) {
    return resolve_clock_part<false>(m, 0, m.page_table, ids, steps, n_q, cap, page_size, chunk, n_chunks, n_blocks);
}

}  // namespace
}  // namespace basalt::kernels
