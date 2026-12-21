// src/models/qwen4exp/kernels/kv_stream.cu - see include/basalt/models/qwen4exp/kernels/kv_stream.hpp.
#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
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

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "kv_stream: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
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

Runs runs_of(const QsaAttnPools& slots, const KvHostPools& host, int fmt, const QsaShapes& s) {
    const int rows = (int) (s.n_head_kv * s.page_size);
    Runs r{};
    if (fmt == kKvK8V5) {
        r = runs_k8v5(slots, host, s);
    } else if (fmt == kKvQ4) {
        r = runs_q4(slots, host, s);
    } else if (fmt == kKvInt8) {
        r = runs_int8(slots, host, s);
    } else {
        const int bytes = rows * (int) s.head_dim * 2;
        r.src[0] = (const uint8_t*) host.k_pool; r.dst[0] = (uint8_t*) slots.k_pool; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_pool; r.dst[1] = (uint8_t*) slots.v_pool; r.len[1] = bytes;
        r.n = 2;
    }
    return r;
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

// One block's part of a map's resolve (RT threads): phase 1 over the ids `chunk`, `chunk + n_chunks`, ... (RT each) of
// the rows [0, n_q) of `ids`; the last of the map's `n_blocks` blocks to finish runs phases 2 and 3 on the lists the
// others filled. The miss list's order follows the order the threads find the misses, as it always has.
__device__ bool resolve_part(const KvStreamMap& m, const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                             int n_q, int cap, int page_size, int chunk, int n_chunks, int n_blocks) {
    __shared__ int s_lookups, s_cut, s_last;
    __shared__ int warp_sums[32];
    const int epoch = m.ctl[0] + 1;   // read before this block arrives: only the last block moves it
    if (threadIdx.x == 0) s_lookups = 0;
    __syncthreads();
    // 1. hits take this epoch and their reference bit; a missing block is claimed exactly once (-1 -> -2)
    int lookups = 0;
    for (int q = 0; q < n_q; ++q) {
        const int width = steps[q * kStepCount + kStepWidth];
        const int32_t* qi = ids + (long long) q * cap;
        for (int i = chunk * RT + (int) threadIdx.x; i < width; i += n_chunks * RT) {
            const int b = qi[i] / page_size;
            if (i > 0 && qi[i - 1] / page_size == b) continue;   // ids are ascending: one lookup per block
            ++lookups;
            const int sl = m.page_table[b];
            if (sl >= 0) {
                m.slot_stamp[sl] = epoch;
                m.slot_ref[sl] = 1;
            } else if (sl == -1 && atomicCAS(&m.page_table[b], -1, -2) == -1) {
                const int idx = atomicAdd(&m.ctl[10], 1);
                if (idx < (int) m.n_slots) m.miss_block[idx] = b;
                else m.page_table[b] = -1;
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
        const bool cand = !mine && (m.slot_block[j] < 0 || __ldcg(&m.slot_ref[j]) == 0);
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
        if (k >= placed) { m.page_table[b] = -1; continue; }   // overflow: never happens with a legal n_slots
        const int sl = m.miss_slot[k];
        const int old = m.slot_block[sl];
        if (old >= 0) m.page_table[old] = -1;
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
        m.page_table[b] = sl;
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
        m.ctl[12] = 0;
    }
    return true;
}

// Grid (chunks, queries): block (c, q) walks chunk c of query q's ids.
__global__ void __launch_bounds__(RT) resolve_kernel(KvStreamMap m, const int32_t* __restrict__ ids,
                                                     const int32_t* __restrict__ steps, int cap, int page_size) {
    pdl_launch_dependents();
    pdl_wait();
    resolve_part(m, ids + (long long) blockIdx.y * cap, steps + (long long) blockIdx.y * kStepCount, 1, cap, page_size,
                 (int) blockIdx.x, (int) gridDim.x, (int) (gridDim.x * gridDim.y));
}

// Blocks blk, blk + nblk, ... of a copy: each copies one missed block's runs from the host copy into its slot, 16 B
// per thread.
__device__ void copy_misses(const KvStreamMap& m, const Runs& r, int blk, int nblk) {
    const int need = m.ctl[2];
    for (int k = blk; k < need; k += nblk) {
        const long long b = m.miss_block[k], sl = m.miss_slot[k];
        for (int a = 0; a < r.n; ++a) {
            const uint4* src = reinterpret_cast<const uint4*>(r.src[a] + b * r.len[a]);
            uint4* dst = reinterpret_cast<uint4*>(r.dst[a] + sl * r.len[a]);
            for (int i = threadIdx.x; i < r.len[a] / 16; i += blockDim.x) dst[i] = src[i];
        }
    }
}

__global__ void copy_kernel(KvStreamMap m, Runs r) {
    pdl_launch_dependents();
    pdl_wait();
    copy_misses(m, r, blockIdx.x, gridDim.x);
}

// Grid (chunks, segments): block (c, j) walks chunk c of segment j's rows, which resolve into its slot's map. A segment
// without a slot or rows, or a resident slot (null map), does nothing. The segments name distinct slots, so no two
// segments touch one map.
__global__ void __launch_bounds__(RT) resolve_seg_kernel(QsaSegTable t, const int32_t* __restrict__ ids,
                                                         const int32_t* __restrict__ steps, int cap, int page_size) {
    pdl_launch_dependents();
    pdl_wait();
    const QsaSeg sg = t.segs[blockIdx.y];
    if (sg.slot < 0 || sg.len <= 0) return;
    const KvStreamMap m = t.slots[sg.slot].map;
    if (m.ctl == nullptr) return;
    resolve_part(m, ids + (long long) sg.first * cap, steps + (long long) sg.first * kStepCount, sg.len, cap, page_size,
                 (int) blockIdx.x, (int) gridDim.x, (int) gridDim.x);
}

// Grid (copy blocks, segments): segment blockIdx.y's misses into its slot's pool.
__global__ void copy_seg_kernel(QsaSegTable t, QsaShapes s) {
    pdl_launch_dependents();
    pdl_wait();
    const QsaSeg sg = t.segs[blockIdx.y];
    if (sg.slot < 0 || sg.len <= 0) return;
    const QsaSegSlot& sl = t.slots[sg.slot];
    if (sl.map.ctl == nullptr) return;
    const Runs r = sl.k_q80 != nullptr ? runs_k8v5(sl.pools(), sl.host, s)
                   : sl.k_q4 != nullptr ? runs_q4(sl.pools(), sl.host, s)
                                        : runs_int8(sl.pools(), sl.host, s);
    copy_misses(sl.map, r, blockIdx.x, gridDim.x);
}

__global__ void reset_kernel(KvStreamMap m) {
    const long long i0 = (long long) blockIdx.x * blockDim.x + threadIdx.x, st = (long long) gridDim.x * blockDim.x;
    for (long long i = i0; i < m.n_blocks; i += st) m.page_table[i] = -1;
    for (long long i = i0; i < m.n_slots; i += st) {
        m.slot_block[i] = -1;
        m.slot_stamp[i] = -1;
        m.slot_ref[i] = 0;
    }
    if (i0 < kKvCtlInts) m.ctl[i0] = 0;
}

__global__ void ring_kernel(int32_t* table, long long n_blocks, long long n_slots) {
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n_blocks;
         i += (long long) gridDim.x * blockDim.x)
        table[i] = (int32_t) (i % n_slots);
}

}  // namespace

uint64_t kv_block_bytes(const QsaShapes& s, int fmt) {
    const uint64_t rows = (uint64_t) (s.n_head_kv * s.page_size);
    if (fmt == kKvK8V5) return rows * kv_k8v5_bytes_per_head((int) s.head_dim);
    if (fmt == kKvQ4) return rows * kv_q4_bytes_per_head((int) s.head_dim) * 2;
    return fmt == kKvInt8 ? rows * (uint64_t) s.head_dim * 2 + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 * 2
                : rows * (uint64_t) s.head_dim * 2 * 2;
}

void kv_stream_reset(const KvStreamMap& m, void* stream) {
    reset_kernel<<<128, 256, 0, (cudaStream_t) stream>>>(m);
    check("reset");
}

void kv_stream_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                       const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const QsaShapes& s,
                       void* stream) {
    if (n_q <= 0) return;
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        basalt::log::error("basalt", "kv_stream: a block's scale run must be a multiple of 16 bytes");
        std::exit(1);
    }
    // one sweep step looks at RT consecutive slots `(hand + thread) % n_slots`; with fewer slots than RT two
    // threads see the same slot and may both take it for two different misses.  The engine never streams with fewer
    // than qsa_kv_resident_min() / page_size = 5,120 slots, so this is a guard, not a limit.
    if (m.n_slots < kKvStreamMinSlots) {
        basalt::log::error("basalt", "kv_stream: %lld slots is fewer than the resolve block (%d): the clock sweep would take a "
                             "slot twice", (long long) m.n_slots, RT);
        std::exit(1);
    }
    launch_pdl(resolve_kernel, dim3((unsigned) ((cap + RT - 1) / RT), (unsigned) n_q), dim3(RT), 0, (cudaStream_t) stream,
               m, ids, steps, (int) cap, (int) s.page_size);
    check("resolve");
    launch_pdl(copy_kernel, dim3(96), dim3(128), 0, (cudaStream_t) stream, m, runs_of(slots, host, fmt, s));
    check("copy");
}

void kv_stream_resolve_seg(const QsaSegTable& t, const int32_t* ids, const int32_t* steps, int64_t cap,
                           const QsaShapes& s, void* stream) {
    static_assert(kKvStreamMinSlots == RT, "a streamed slot's pool holds at least one sweep step");
    if (t.n_seg <= 0) return;
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        basalt::log::error("basalt", "kv_stream: a block's scale run must be a multiple of 16 bytes");
        std::exit(1);
    }
    // the slots' pool sizes live in the device table: the caller holds every streamed slot to kKvStreamMinSlots
    launch_pdl(resolve_seg_kernel, dim3((unsigned) ((cap + RT - 1) / RT), (unsigned) t.n_seg), dim3(RT), 0,
               (cudaStream_t) stream, t, ids, steps, (int) cap, (int) s.page_size);
    check("resolve seg");
    launch_pdl(copy_seg_kernel, dim3(96, (unsigned) t.n_seg), dim3(128), 0, (cudaStream_t) stream, t, s);
    check("copy seg");
}

void kv_ring_table(int32_t* page_table, int64_t n_blocks, int64_t n_slots, void* stream) {
    ring_kernel<<<64, 256, 0, (cudaStream_t) stream>>>(page_table, n_blocks, n_slots);
    check("ring table");
}

void kv_ring_restore(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                     int64_t n_slots, const QsaShapes& s, void* stream) {
    const Runs r = runs_of(slots, host, fmt, s);
    for (int64_t b = b0; b < b1;) {
        const int64_t sl = b % n_slots, run = std::min<int64_t>(b1 - b, n_slots - sl);   // up to the ring's end
        for (int a = 0; a < r.n; ++a)
            if (cudaMemcpyAsync(r.dst[a] + sl * r.len[a], r.src[a] + b * r.len[a], (size_t) (run * r.len[a]),
                                cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
                check("ring restore");
        b += run;
    }
}

void kv_ring_save(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1, int64_t n_slots,
                  const QsaShapes& s, void* stream) {
    const Runs r = runs_of(slots, host, fmt, s);   // src: the host copy, dst: the ring
    for (int64_t b = b0; b < b1;) {
        const int64_t sl = b % n_slots, run = std::min<int64_t>(b1 - b, n_slots - sl);   // up to the ring's end
        for (int a = 0; a < r.n; ++a)
            if (cudaMemcpyAsync((void*) (r.src[a] + b * r.len[a]), r.dst[a] + sl * r.len[a], (size_t) (run * r.len[a]),
                                cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
                check("ring save");
        b += run;
    }
}

void kv_stage_from_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t n_blocks,
                        const QsaShapes& s, void* stream) {
    if (n_blocks <= 0) return;
    const Runs r = runs_of(stage, host, fmt, s);
    for (int a = 0; a < r.n; ++a)
        if (cudaMemcpyAsync(r.dst[a], r.src[a], (size_t) (n_blocks * r.len[a]), cudaMemcpyDefault,
                            (cudaStream_t) stream) != cudaSuccess)
            check("stage");
}

KvStreamCounters kv_stream_counters(const KvStreamMap& m) {
    int32_t c[kKvCtlInts] = {};
    KvStreamCounters r;
    if (m.ctl == nullptr || basalt::core::device_copy(c, m.ctl, sizeof(c), cudaMemcpyDeviceToHost) != cudaSuccess) return r;
    const unsigned long long* u = reinterpret_cast<const unsigned long long*>(c + 4);
    r.misses = u[0];
    r.lookups = u[1];
    r.calls = u[2];
    r.overflow = c[3] != 0;
    return r;
}

namespace {

__device__ __forceinline__ unsigned long long disk_gtimer_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ void copy_vec16(void* dst, const void* src, int bytes, int lane, int stride) {
    uint4* d = reinterpret_cast<uint4*>(dst);
    const uint4* s = reinterpret_cast<const uint4*>(src);
    const int n = bytes >> 4;
    for (int i = lane; i < n; i += stride) d[i] = s[i];
}

__device__ void disk_prepare_part(const KvStreamMap& m, const KvDiskDev& d, int layer) {
    __shared__ int s_placed, s_overflow, s_disk_n, s_ring_n, s_invalid, s_already_failed;
    __shared__ int64_t s_flushed;
    if (threadIdx.x == 0) {
        s_placed = m.ctl[2];
        s_overflow = m.ctl[3];
    }
    __syncthreads();

    if (s_placed == 0 && s_overflow == 0) {
        if (threadIdx.x == 0) {
            d.dev_ctl->active_seq = 0;
            d.dev_ctl->ring_count = 0;
            d.dev_ctl->miss_count = 0;
            d.dev_ctl->prep_failed = 0;
            d.dev_ctl->wait_failed = 0;
        }
        return;
    }

    if (threadIdx.x == 0) {
        s_already_failed = d.doorbell->failed != 0 ? 1 : 0;
        s_flushed = d.flushed_blocks != nullptr ? *d.flushed_blocks : 0;
        s_disk_n = 0;
        s_ring_n = 0;
        s_invalid = 0;
    }
    __syncthreads();

    if (s_already_failed != 0) {
        if (threadIdx.x == 0) {
            d.dev_ctl->active_seq = 0;
            d.dev_ctl->ring_count = 0;
            d.dev_ctl->miss_count = 0;
            d.dev_ctl->prep_failed = 1;
            d.dev_ctl->wait_failed = 0;
        }
        return;
    }

    if (s_overflow != 0 || s_placed < 0 || s_placed > d.staging_blocks) {
        if (threadIdx.x == 0) {
            d.doorbell->active_seq = 0;
            d.doorbell->miss_count = 0;
            d.doorbell->failed = 1;
            __threadfence_system();
            d.dev_ctl->active_seq = 0;
            d.dev_ctl->ring_count = 0;
            d.dev_ctl->miss_count = 0;
            d.dev_ctl->prep_failed = 1;
            d.dev_ctl->wait_failed = 0;
        }
        return;
    }

    for (int i = (int) threadIdx.x; i < s_placed; i += (int) blockDim.x) {
        const int32_t blk = m.miss_block[i];
        const int32_t slot = m.miss_slot[i];
        if (blk < 0 || blk >= d.max_blocks || slot < 0) {
            atomicExch(&s_invalid, 1);
            continue;
        }
        if ((int64_t) blk < s_flushed) {
            const int idx = atomicAdd(&s_disk_n, 1);
            d.miss_blocks[idx] = blk;
            d.miss_slots[idx] = slot;
        } else {
            const int idx = atomicAdd(&s_ring_n, 1);
            d.ring_blocks[idx] = blk;
            d.ring_slots[idx] = slot;
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        if (s_invalid != 0) {
            d.doorbell->active_seq = 0;
            d.doorbell->miss_count = 0;
            d.doorbell->failed = 1;
            __threadfence_system();
            d.dev_ctl->active_seq = 0;
            d.dev_ctl->ring_count = 0;
            d.dev_ctl->miss_count = 0;
            d.dev_ctl->prep_failed = 1;
            d.dev_ctl->wait_failed = 0;
            return;
        }
        uint64_t active_seq = 0;
        if (s_disk_n > 0) {
            const uint64_t seq = d.doorbell->gpu_seq + 1;
            d.doorbell->gpu_seq = seq;
            d.doorbell->active_seq = seq;
            d.doorbell->layer = (uint32_t) layer;
            d.doorbell->miss_count = (uint32_t) s_disk_n;
            __threadfence_system();
            d.doorbell->req_seq = seq;
            __threadfence_system();
            active_seq = seq;
        }
        d.dev_ctl->active_seq = active_seq;
        d.dev_ctl->ring_count = s_ring_n;
        d.dev_ctl->miss_count = s_disk_n;
        d.dev_ctl->prep_failed = 0;
        d.dev_ctl->wait_failed = 0;
    }
}

__global__ void __launch_bounds__(RT) resolve_disk_kernel(KvStreamMap m, KvDiskDev d, int layer,
                                                          const int32_t* __restrict__ ids,
                                                          const int32_t* __restrict__ steps, int cap, int page_size) {
    pdl_launch_dependents();
    pdl_wait();
    if (!resolve_part(m, ids + (long long) blockIdx.y * cap, steps + (long long) blockIdx.y * kStepCount, 1, cap,
                      page_size, (int) blockIdx.x, (int) gridDim.x, (int) (gridDim.x * gridDim.y)))
        return;
    __syncthreads();
    disk_prepare_part(m, d, layer);
}

__global__ void disk_ring_wait_kernel(QsaAttnPools slots, KvHostPools host, KvDiskDev d, unsigned long long* abort_word,
                                      unsigned long long timeout_ns) {
    pdl_launch_dependents();
    pdl_wait();
    // Read only immutable prepare fields; wait failures are written to wait_failed for disk_copy_staging_kernel.
    const int prep_failed = d.dev_ctl->prep_failed;
    const int n_ring = (prep_failed == 0) ? d.dev_ctl->ring_count : 0;
    if (n_ring > 0) {
        const int half_scale_elems = d.half_scale_bytes / (int) sizeof(uint16_t);
        for (int idx = (int) blockIdx.x; idx < n_ring; idx += (int) gridDim.x) {
            const int64_t blk = (int64_t) d.ring_blocks[idx];
            const int64_t rblk = host.ring_blocks > 0 ? (blk % host.ring_blocks) : blk;
            const int64_t dslot = (int64_t) d.ring_slots[idx];
            copy_vec16(const_cast<int8_t*>(slots.k_q) + dslot * d.half_code_bytes,
                       host.k_q + rblk * d.half_code_bytes, d.half_code_bytes, (int) threadIdx.x, (int) blockDim.x);
            copy_vec16(const_cast<int8_t*>(slots.v_q) + dslot * d.half_code_bytes,
                       host.v_q + rblk * d.half_code_bytes, d.half_code_bytes, (int) threadIdx.x, (int) blockDim.x);
            copy_vec16(const_cast<uint16_t*>(slots.k_scale) + dslot * half_scale_elems,
                       host.k_scale + rblk * half_scale_elems, d.half_scale_bytes, (int) threadIdx.x,
                       (int) blockDim.x);
            copy_vec16(const_cast<uint16_t*>(slots.v_scale) + dslot * half_scale_elems,
                       host.v_scale + rblk * half_scale_elems, d.half_scale_bytes, (int) threadIdx.x,
                       (int) blockDim.x);
        }
        __syncthreads();
    }

    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    if (prep_failed != 0) {
        if (abort_word != nullptr) {
            *abort_word = wait_abort_code_of(kWaitHostRelease, 1, __LINE__, 0);
            __threadfence_system();
        }
        return;
    }
    const uint64_t target = d.dev_ctl->active_seq;
    if (target == 0) return;

    if (d.doorbell->failed != 0) {
        d.dev_ctl->wait_failed = 1;
        if (abort_word != nullptr) {
            *abort_word = wait_abort_code_of(kWaitHostRelease, 1, __LINE__, 0);
            __threadfence_system();
        }
        return;
    }
    const unsigned long long t0 = disk_gtimer_ns();
    while (d.doorbell->done_seq < target) {
        if (d.doorbell->failed != 0) {
            d.dev_ctl->wait_failed = 1;
            if (abort_word != nullptr) {
                *abort_word = wait_abort_code_of(kWaitHostRelease, 1, __LINE__, 0);
                __threadfence_system();
            }
            return;
        }
        const unsigned long long elapsed = disk_gtimer_ns() - t0;
        if (elapsed >= kWaitPollNs &&
            wait_give_up(abort_word, elapsed, timeout_ns, wait_abort_code_of(kWaitHostRelease, 0, __LINE__, 0))) {
            d.doorbell->failed = 1;
            d.dev_ctl->wait_failed = 1;
            __threadfence_system();
            return;
        }
        __nanosleep(1000);
    }
    __threadfence_system();
    if (d.doorbell->failed != 0) {
        d.dev_ctl->wait_failed = 1;
        if (abort_word != nullptr) {
            *abort_word = wait_abort_code_of(kWaitHostRelease, 2, __LINE__, 0);
            __threadfence_system();
        }
    }
}

__global__ void disk_copy_staging_kernel(QsaAttnPools slots, KvDiskDev d) {
    pdl_launch_dependents();
    pdl_wait();
    const KvDiskDevCtl ctl = *d.dev_ctl;
    const int n_disk = (ctl.prep_failed == 0 && ctl.wait_failed == 0) ? ctl.miss_count : 0;
    if (n_disk <= 0) return;
    const int half_scale_elems = d.half_scale_bytes / (int) sizeof(uint16_t);
    for (int idx = (int) blockIdx.x; idx < n_disk; idx += (int) gridDim.x) {
        const int64_t dslot = (int64_t) d.miss_slots[idx];
        const uint8_t* src_codes = d.stage_codes + (int64_t) idx * kKvDiskPageBytes;
        const uint16_t* src_scales = d.stage_scales + (int64_t) idx * 2 * half_scale_elems;
        copy_vec16(const_cast<int8_t*>(slots.k_q) + dslot * d.half_code_bytes, src_codes, d.half_code_bytes,
                   (int) threadIdx.x, (int) blockDim.x);
        copy_vec16(const_cast<int8_t*>(slots.v_q) + dslot * d.half_code_bytes, src_codes + d.half_code_bytes,
                   d.half_code_bytes, (int) threadIdx.x, (int) blockDim.x);
        copy_vec16(const_cast<uint16_t*>(slots.k_scale) + dslot * half_scale_elems, src_scales, d.half_scale_bytes,
                   (int) threadIdx.x, (int) blockDim.x);
        copy_vec16(const_cast<uint16_t*>(slots.v_scale) + dslot * half_scale_elems, src_scales + half_scale_elems,
                   d.half_scale_bytes, (int) threadIdx.x, (int) blockDim.x);
    }
}

__global__ void disk_pack_stage_kernel(QsaAttnPools stage, int64_t stage_off, int64_t count, KvDiskDev d) {
    const int half_scale_elems = d.half_scale_bytes / (int) sizeof(uint16_t);
    for (int64_t idx = (int64_t) blockIdx.x; idx < count; idx += (int64_t) gridDim.x) {
        const int64_t sslot = stage_off + idx;
        uint8_t* dst_codes = d.stage_codes + idx * kKvDiskPageBytes;
        uint16_t* dst_scales = d.stage_scales + idx * 2 * half_scale_elems;
        copy_vec16(dst_codes, stage.k_q + sslot * d.half_code_bytes, d.half_code_bytes, (int) threadIdx.x,
                   (int) blockDim.x);
        copy_vec16(dst_codes + d.half_code_bytes, stage.v_q + sslot * d.half_code_bytes, d.half_code_bytes,
                   (int) threadIdx.x, (int) blockDim.x);
        copy_vec16(dst_scales, stage.k_scale + sslot * half_scale_elems, d.half_scale_bytes, (int) threadIdx.x,
                   (int) blockDim.x);
        copy_vec16(dst_scales + half_scale_elems, stage.v_scale + sslot * half_scale_elems, d.half_scale_bytes,
                   (int) threadIdx.x, (int) blockDim.x);
    }
}

__global__ void disk_unpack_stage_kernel(QsaAttnPools stage, int64_t stage_off, int64_t count, KvDiskDev d) {
    const int half_scale_elems = d.half_scale_bytes / (int) sizeof(uint16_t);
    for (int64_t idx = (int64_t) blockIdx.x; idx < count; idx += (int64_t) gridDim.x) {
        const int64_t sslot = stage_off + idx;
        const uint8_t* src_codes = d.stage_codes + idx * kKvDiskPageBytes;
        const uint16_t* src_scales = d.stage_scales + idx * 2 * half_scale_elems;
        copy_vec16(const_cast<int8_t*>(stage.k_q) + sslot * d.half_code_bytes, src_codes, d.half_code_bytes,
                   (int) threadIdx.x, (int) blockDim.x);
        copy_vec16(const_cast<int8_t*>(stage.v_q) + sslot * d.half_code_bytes, src_codes + d.half_code_bytes,
                   d.half_code_bytes, (int) threadIdx.x, (int) blockDim.x);
        copy_vec16(const_cast<uint16_t*>(stage.k_scale) + sslot * half_scale_elems, src_scales, d.half_scale_bytes,
                   (int) threadIdx.x, (int) blockDim.x);
        copy_vec16(const_cast<uint16_t*>(stage.v_scale) + sslot * half_scale_elems, src_scales + half_scale_elems,
                   d.half_scale_bytes, (int) threadIdx.x, (int) blockDim.x);
    }
}

}  // namespace

void kv_stream_resolve_disk(KvStreamMap m, const QsaAttnPools& slots, const KvHostPools& host, const KvDiskDev& disk,
                            int layer, const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap,
                            const QsaShapes& s, void* stream) {
    if (disk.doorbell == nullptr || disk.dev_ctl == nullptr || m.ctl == nullptr || n_q <= 0 || cap <= 0) return;
    if (m.n_slots < RT) {
        basalt::log::error("basalt", "kv_stream_resolve_disk: %lld slots < %d resolve block", (long long) m.n_slots, RT);
        std::exit(1);
    }
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        basalt::log::error("basalt", "kv_stream_resolve_disk: a block's scale run must be a multiple of 16 bytes");
        std::exit(1);
    }
    unsigned long long* abort_word = wait_abort_device_word();
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    launch_pdl(resolve_disk_kernel, dim3((unsigned) ((cap + RT - 1) / RT), (unsigned) n_q), dim3(RT), 0, cs, m, disk,
               layer, ids, steps, (int) cap, (int) s.page_size);
    check("resolve disk");
    launch_pdl(disk_ring_wait_kernel, dim3(96), dim3(128), 0, cs, slots, host, disk, abort_word,
               (unsigned long long) kKvDiskWaitTimeoutNs);
    check("disk ring wait");
    launch_pdl(disk_copy_staging_kernel, dim3(96), dim3(128), 0, cs, slots, disk);
    check("disk copy staging");
}

void kv_disk_pack_from_stage(const QsaAttnPools& stage, int64_t stage_off, int64_t count, const KvDiskDev& disk,
                             void* stream) {
    if (count <= 0) return;
    const unsigned blocks = (unsigned) std::min<int64_t>(count, 96);
    disk_pack_stage_kernel<<<blocks, 128, 0, static_cast<cudaStream_t>(stream)>>>(stage, stage_off, count, disk);
    check("disk pack stage");
}

void kv_disk_unpack_to_stage(const QsaAttnPools& stage, int64_t stage_off, int64_t count, const KvDiskDev& disk,
                             void* stream) {
    if (count <= 0) return;
    const unsigned blocks = (unsigned) std::min<int64_t>(count, 96);
    disk_unpack_stage_kernel<<<blocks, 128, 0, static_cast<cudaStream_t>(stream)>>>(stage, stage_off, count, disk);
    check("disk unpack stage");
}

}  // namespace basalt::kernels
