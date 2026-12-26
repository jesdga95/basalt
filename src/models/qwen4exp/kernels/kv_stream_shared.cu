// src/models/qwen4exp/kernels/kv_stream_shared.cu - see include/basalt/models/qwen4exp/kernels/kv_stream_shared.hpp.
#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream_shared.hpp"
#include "kv_disk_fp16.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int RT = 1024;   // shared resolve block (matches kKvStreamMinSlots)

bool check(const char* what, std::string* err = nullptr) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    if (err != nullptr) {
        *err = std::string("kv_stream_shared: ") + what + ": " + cudaGetErrorString(e);
        return false;
    }
    basalt::log::error("basalt", "kv_stream_shared: %s: %s", what, cudaGetErrorString(e));
    std::exit(1);
}

unsigned shared_copy_grid_ctas() {
    static std::atomic<int> grid_of[64];   // two CTAs per multiprocessor
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); dev = 0; }
    int gx = grid_of[dev].load(std::memory_order_acquire);
    if (gx == 0) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
            cudaGetLastError();
            sms = 0;
        }
        gx = 2 * (sms > 0 ? sms : 48);
        grid_of[dev].store(gx, std::memory_order_release);
    }
    return static_cast<unsigned>(gx);
}

struct SharedRuns {
    const uint8_t* src[4];
    uint8_t* dst[4];
    int len[4];
    int n;
};

__host__ __device__ SharedRuns runs_int8(const QsaAttnPools& slots, const KvHostPools& host, const QsaShapes& s) {
    const int rows = (int) (s.n_head_kv * s.page_size);
    const int codes = rows * (int) s.head_dim;
    const int scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
    SharedRuns r{};
    r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
    r.src[1] = (const uint8_t*) host.v_q;     r.dst[1] = (uint8_t*) slots.v_q;     r.len[1] = codes;
    r.src[2] = (const uint8_t*) host.k_scale; r.dst[2] = (uint8_t*) slots.k_scale; r.len[2] = scales;
    r.src[3] = (const uint8_t*) host.v_scale; r.dst[3] = (uint8_t*) slots.v_scale; r.len[3] = scales;
    r.n = 4;
    return r;
}

__host__ __device__ SharedRuns runs_k8v5(const QsaAttnPools& slots, const KvHostPools& host, const QsaShapes& s) {
    const int rows = (int) (s.n_head_kv * s.page_size);
    SharedRuns r{};
    r.src[0] = (const uint8_t*) host.k_q80; r.dst[0] = (uint8_t*) slots.k_q80; r.len[0] = rows * (int) kv8_key_bytes((uint64_t) s.head_dim);
    r.src[1] = (const uint8_t*) host.v_q51; r.dst[1] = (uint8_t*) slots.v_q51; r.len[1] = rows * (int) kv8_value_bytes((uint64_t) s.head_dim);
    r.n = 2;
    return r;
}

__host__ __device__ SharedRuns runs_q4(const QsaAttnPools& slots, const KvHostPools& host, const QsaShapes& s) {
    const int bytes = (int) (s.n_head_kv * s.page_size) * (int) (s.head_dim / QK4_0) * (int) sizeof(block_q4_0);
    SharedRuns r{};
    r.src[0] = (const uint8_t*) host.k_q4; r.dst[0] = (uint8_t*) slots.k_q4; r.len[0] = bytes;
    r.src[1] = (const uint8_t*) host.v_q4; r.dst[1] = (uint8_t*) slots.v_q4; r.len[1] = bytes;
    r.n = 2;
    return r;
}

__host__ __device__ SharedRuns runs_fp16(const QsaAttnPools& slots, const KvHostPools& host, const QsaShapes& s) {
    const int bytes = (int) (s.n_head_kv * s.page_size) * (int) s.head_dim * 2;
    SharedRuns r{};
    r.src[0] = (const uint8_t*) host.k_pool; r.dst[0] = (uint8_t*) slots.k_pool; r.len[0] = bytes;
    r.src[1] = (const uint8_t*) host.v_pool; r.dst[1] = (uint8_t*) slots.v_pool; r.len[1] = bytes;
    r.n = 2;
    return r;
}

SharedRuns runs_of(const QsaAttnPools& slots, const KvHostPools& host, int fmt, const QsaShapes& s) {
    if (fmt == kKvK8V5) return runs_k8v5(slots, host, s);
    if (fmt == kKvQ4) return runs_q4(slots, host, s);
    return fmt == kKvInt8 ? runs_int8(slots, host, s) : runs_fp16(slots, host, s);
}

__device__ __forceinline__ SharedRuns runs_from_slot(const QsaSegSlot& sl, const QsaShapes& s) {
    return sl.k_pool != nullptr ? runs_fp16(sl.pools(), sl.host, s)
         : sl.k_q80 != nullptr  ? runs_k8v5(sl.pools(), sl.host, s)
         : sl.k_q4 != nullptr   ? runs_q4(sl.pools(), sl.host, s)
                                : runs_int8(sl.pools(), sl.host, s);
}

__device__ int shared_block_scan(int v, int* warp_sums, int& total) {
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

// One block's share of a cross-slot global CLOCK resolve. Every CTA in the grid MUST execute this (passing owner < 0
// or n_q <= 0 for inactive padded segments) so the arrival barrier ctl[12] reaches n_blocks deterministically.
__device__ bool resolve_shared_part(const KvSharedMap& m, int32_t owner, int32_t* pt, const int32_t* ids,
                                    const int32_t* steps, int n_q, int cap, int page_size, int chunk, int n_chunks,
                                    int n_blocks) {
    __shared__ int s_lookups, s_cut, s_last;
    __shared__ int warp_sums[32];
    const int epoch = m.ctl[0] + 1;
    if (threadIdx.x == 0) s_lookups = 0;
    __syncthreads();

    int lookups = 0;
    if (owner >= 0 && pt != nullptr && n_q > 0) {
        for (int q = 0; q < n_q; ++q) {
            const int width = steps[q * kStepCount + kStepWidth];
            const int32_t* qi = ids + (long long) q * cap;
            for (int i = chunk * RT + (int) threadIdx.x; i < width; i += n_chunks * RT) {
                const int b = qi[i] / page_size;
                if (i > 0 && qi[i - 1] / page_size == b) continue;
                ++lookups;
                const int sl = atomicCAS(&pt[b], -1, -2);
                if (sl >= 0) {
                    atomicExch(&m.slot_stamp[sl], epoch);
                    atomicExch(&m.slot_ref[sl], 1);
                } else if (sl == -1) {
                    const int idx = atomicAdd(&m.ctl[10], 1);
                    if (idx < (int) m.n_slots) {
                        m.miss_owner[idx] = owner;
                        m.miss_block[idx] = b;
                    } else {
                        atomicExch(&pt[b], -1);
                    }
                }
            }
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        if (s_lookups > 0)
            atomicAdd(reinterpret_cast<unsigned long long*>(m.ctl + 4) + 1, (unsigned long long) s_lookups);
        s_last = atomicAdd(&m.ctl[12], 1) == n_blocks - 1;
    }
    __syncthreads();
    if (!s_last) return false;
    __threadfence();

    const int raw_need = __ldcg(&m.ctl[10]);
    const int n = (int) m.n_slots;
    const int need = raw_need < n ? raw_need : n;
    int hand = m.ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += RT) {
        const int j = (int) (((long long) hand + threadIdx.x) % n);
        const bool mine = __ldcg(&m.slot_stamp[j]) == epoch;
        const bool cand = !mine && (m.slot_owner[j] < 0 || __ldcg(&m.slot_ref[j]) == 0);
        int total = 0;
        const int rank = shared_block_scan(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (threadIdx.x == 0) s_cut = RT;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = threadIdx.x + 1;
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;
        } else if (threadIdx.x < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        hand = (int) (((long long) hand + cut) % n);
        __syncthreads();
    }

    const int placed = got < need ? got : need;
    for (int k = threadIdx.x; k < need; k += RT) {
        const int o = __ldcg(&m.miss_owner[k]);
        const int b = __ldcg(&m.miss_block[k]);
        if (k >= placed) {
            m.page_tables[o][b] = -1;
            continue;
        }
        const int sl = m.miss_slot[k];
        const int old_o = m.slot_owner[sl];
        const int old_b = m.slot_block[sl];
        if (old_o >= 0 && old_b >= 0) m.page_tables[old_o][old_b] = -1;
        m.slot_owner[sl] = o;
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
        m.page_tables[o][b] = sl;
    }
    if (threadIdx.x == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < raw_need) m.ctl[3] = 1;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long) placed;
        c[2] += 1ull;
        m.ctl[10] = 0;
        atomicExch(&m.ctl[12], 0);
    }
    return true;
}

__device__ __forceinline__ unsigned long long shared_gtimer_ns() {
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

// Solo RAM-streamed resolve into a shared pool.
__global__ void __launch_bounds__(RT) resolve_shared_solo_kernel(KvSharedMap m, int32_t owner, const int32_t* ids,
                                                                 const int32_t* steps, int cap, int page_size) {
    pdl_launch_dependents();
    pdl_wait();
    int32_t* pt = (owner >= 0 && owner < m.n_owners) ? m.page_tables[owner] : nullptr;
    resolve_shared_part(m, owner, pt, ids + (long long) blockIdx.y * cap, steps + (long long) blockIdx.y * kStepCount,
                        1, cap, page_size, (int) blockIdx.x, (int) gridDim.x, (int) (gridDim.x * gridDim.y));
}

__device__ __forceinline__ void copy_shared_run(const uint8_t* src_base, uint8_t* dst_base, int len, long long b,
                                                long long dsl) {
    if (len <= 0) return;
    const uint4* src = reinterpret_cast<const uint4*>(src_base + b * len);
    uint4* dst = reinterpret_cast<uint4*>(dst_base + dsl * len);
    const int n16 = len >> 4;
    for (int i = (int) threadIdx.x; i < n16; i += (int) blockDim.x) dst[i] = src[i];
}

__global__ void __launch_bounds__(128) copy_shared_solo_kernel(KvSharedMap m, SharedRuns r) {
    pdl_launch_dependents();
    pdl_wait();
    const int need = m.ctl[2];
    for (int k = (int) blockIdx.x; k < need; k += (int) gridDim.x) {
        const long long b = m.miss_block[k], sl = m.miss_slot[k];
        copy_shared_run(r.src[0], r.dst[0], r.len[0], b, sl);
        copy_shared_run(r.src[1], r.dst[1], r.len[1], b, sl);
        if (r.n > 2) {
            copy_shared_run(r.src[2], r.dst[2], r.len[2], b, sl);
            copy_shared_run(r.src[3], r.dst[3], r.len[3], b, sl);
        }
    }
}

// Batch RAM-streamed resolve across all segments into a shared pool.
__global__ void __launch_bounds__(RT) resolve_shared_seg_kernel(KvSharedMap m, QsaSegTable t, const int32_t* ids,
                                                                const int32_t* steps, int cap, int page_size) {
    pdl_launch_dependents();
    pdl_wait();
    const QsaSeg sg = t.segs[blockIdx.y];
    const int32_t owner = (sg.slot >= 0 && sg.len > 0) ? sg.slot : -1;
    int32_t* pt = owner >= 0 ? t.slots[owner].page_table : nullptr;
    const int32_t* q_ids = owner >= 0 ? (ids + (long long) sg.first * cap) : ids;
    const int32_t* q_steps = owner >= 0 ? (steps + (long long) sg.first * kStepCount) : steps;
    resolve_shared_part(m, owner, pt, q_ids, q_steps, owner >= 0 ? sg.len : 0, cap, page_size, (int) blockIdx.x,
                        (int) gridDim.x, (int) (gridDim.x * gridDim.y));
}

__global__ void __launch_bounds__(128) copy_shared_seg_kernel(KvSharedMap m, QsaSegTable t, QsaShapes s) {
    pdl_launch_dependents();
    pdl_wait();
    const int need = m.ctl[2];
    for (int k = (int) blockIdx.x; k < need; k += (int) gridDim.x) {
        const int32_t owner = m.miss_owner[k];
        const long long b = m.miss_block[k], dsl = m.miss_slot[k];
        const SharedRuns r = runs_from_slot(t.slots[owner], s);
        copy_shared_run(r.src[0], r.dst[0], r.len[0], b, dsl);
        copy_shared_run(r.src[1], r.dst[1], r.len[1], b, dsl);
        if (r.n > 2) {
            copy_shared_run(r.src[2], r.dst[2], r.len[2], b, dsl);
            copy_shared_run(r.src[3], r.dst[3], r.len[3], b, dsl);
        }
    }
}

// Disk prepare after resolve_shared_part:
// - `multi_owner == false` (solo): `layer_arg` is the flat stream_id (`owner * n_qsa + qsa_layer`), `d.flushed_blocks`
//   points directly to that stream's flushed count.
// - `multi_owner == true` (batch): `layer_arg` is `qsa_layer`, `d.flushed_blocks` is the base of `[n_owners * n_qsa]`,
//   and each miss records its `owner` in `d.miss_owners` / `d.ring_owners`.
__device__ void disk_prepare_shared_part(const KvSharedMap& m, const KvDiskDev& d, int layer_arg, bool multi_owner) {
    __shared__ int s_placed, s_overflow, s_disk_n, s_ring_n, s_invalid, s_already_failed;
    __shared__ int64_t s_flushed_solo;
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
        s_flushed_solo = (!multi_owner && d.flushed_blocks != nullptr) ? *d.flushed_blocks : 0;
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

    if (s_overflow != 0 || s_placed < 0 || s_placed > d.staging_blocks ||
        (multi_owner && (d.miss_owners == nullptr || d.ring_owners == nullptr || d.flushed_blocks == nullptr ||
                         d.n_qsa_layers <= 0))) {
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
        const int32_t owner = m.miss_owner[i];
        const int32_t blk = m.miss_block[i];
        const int32_t slot = m.miss_slot[i];
        if (blk < 0 || blk >= d.max_blocks || slot < 0 || (multi_owner && (owner < 0 || owner >= m.n_owners))) {
            atomicExch(&s_invalid, 1);
            continue;
        }
        const int64_t flushed =
            multi_owner ? d.flushed_blocks[(int64_t) owner * (int64_t) d.n_qsa_layers + layer_arg] : s_flushed_solo;
        if ((int64_t) blk < flushed) {
            const int idx = atomicAdd(&s_disk_n, 1);
            if (multi_owner) d.miss_owners[idx] = owner;
            d.miss_blocks[idx] = blk;
            d.miss_slots[idx] = slot;
        } else {
            const int idx = atomicAdd(&s_ring_n, 1);
            if (multi_owner) d.ring_owners[idx] = owner;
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
            d.doorbell->layer = (uint32_t) layer_arg;
            d.doorbell->miss_count = (uint32_t) s_disk_n;
            d.doorbell->multi_owner = multi_owner ? 1u : 0u;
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

__global__ void __launch_bounds__(RT) resolve_shared_disk_solo_kernel(KvSharedMap m, int32_t owner, KvDiskDev d,
                                                                      int stream_id, const int32_t* ids,
                                                                      const int32_t* steps, int cap, int page_size) {
    pdl_launch_dependents();
    pdl_wait();
    int32_t* pt = (owner >= 0 && owner < m.n_owners) ? m.page_tables[owner] : nullptr;
    if (!resolve_shared_part(m, owner, pt, ids + (long long) blockIdx.y * cap,
                             steps + (long long) blockIdx.y * kStepCount, 1, cap, page_size, (int) blockIdx.x,
                             (int) gridDim.x, (int) (gridDim.x * gridDim.y)))
        return;
    __syncthreads();
    disk_prepare_shared_part(m, d, stream_id, false);
}

__global__ void __launch_bounds__(RT) resolve_shared_disk_seg_kernel(KvSharedMap m, QsaSegTable t, KvDiskDev d,
                                                                     int qsa_layer, const int32_t* ids,
                                                                     const int32_t* steps, int cap, int page_size) {
    pdl_launch_dependents();
    pdl_wait();
    const QsaSeg sg = t.segs[blockIdx.y];
    const int32_t owner = (sg.slot >= 0 && sg.len > 0) ? sg.slot : -1;
    int32_t* pt = owner >= 0 ? t.slots[owner].page_table : nullptr;
    const int32_t* q_ids = owner >= 0 ? (ids + (long long) sg.first * cap) : ids;
    const int32_t* q_steps = owner >= 0 ? (steps + (long long) sg.first * kStepCount) : steps;
    if (!resolve_shared_part(m, owner, pt, q_ids, q_steps, owner >= 0 ? sg.len : 0, cap, page_size, (int) blockIdx.x,
                             (int) gridDim.x, (int) (gridDim.x * gridDim.y)))
        return;
    __syncthreads();
    disk_prepare_shared_part(m, d, qsa_layer, true);
}

__device__ void disk_ring_copy_one(const QsaAttnPools& slots, const KvHostPools& host, int64_t blk, int64_t dslot,
                                   const KvDiskDev& d) {
    const int64_t rblk = host.ring_blocks > 0 ? (blk % host.ring_blocks) : blk;
    if (d.fmt == kKvF16) {
        kv_disk_fp16::ring_copy(slots, host, rblk, dslot, d);
        return;
    }
    const int half_scale_elems = d.half_scale_bytes / (int) sizeof(uint16_t);
    copy_vec16(const_cast<int8_t*>(slots.k_q) + dslot * d.half_code_bytes,
               host.k_q + rblk * d.half_code_bytes, d.half_code_bytes, (int) threadIdx.x, (int) blockDim.x);
    copy_vec16(const_cast<int8_t*>(slots.v_q) + dslot * d.half_code_bytes,
               host.v_q + rblk * d.half_code_bytes, d.half_code_bytes, (int) threadIdx.x, (int) blockDim.x);
    copy_vec16(const_cast<uint16_t*>(slots.k_scale) + dslot * half_scale_elems,
               host.k_scale + rblk * half_scale_elems, d.half_scale_bytes, (int) threadIdx.x, (int) blockDim.x);
    copy_vec16(const_cast<uint16_t*>(slots.v_scale) + dslot * half_scale_elems,
               host.v_scale + rblk * half_scale_elems, d.half_scale_bytes, (int) threadIdx.x, (int) blockDim.x);
}

__device__ void disk_wait_doorbell(const KvDiskDev& d, unsigned long long* abort_word, unsigned long long timeout_ns,
                                   int prep_failed) {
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
    const unsigned long long t0 = shared_gtimer_ns();
    while (d.doorbell->done_seq < target) {
        if (d.doorbell->failed != 0) {
            d.dev_ctl->wait_failed = 1;
            if (abort_word != nullptr) {
                *abort_word = wait_abort_code_of(kWaitHostRelease, 1, __LINE__, 0);
                __threadfence_system();
            }
            return;
        }
        const unsigned long long elapsed = shared_gtimer_ns() - t0;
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

__global__ void __launch_bounds__(128) disk_ring_wait_shared_solo_kernel(QsaAttnPools slots, KvHostPools host,
                                                                         KvDiskDev d, unsigned long long* abort_word,
                                                                         unsigned long long timeout_ns) {
    pdl_launch_dependents();
    pdl_wait();
    const int prep_failed = d.dev_ctl->prep_failed;
    const int n_ring = (prep_failed == 0) ? d.dev_ctl->ring_count : 0;
    if (n_ring > 0) {
        for (int idx = (int) blockIdx.x; idx < n_ring; idx += (int) gridDim.x)
            disk_ring_copy_one(slots, host, (int64_t) d.ring_blocks[idx], (int64_t) d.ring_slots[idx], d);
        __syncthreads();
    }
    disk_wait_doorbell(d, abort_word, timeout_ns, prep_failed);
}

__global__ void __launch_bounds__(128) disk_ring_wait_shared_seg_kernel(QsaSegTable t, KvDiskDev d,
                                                                        unsigned long long* abort_word,
                                                                        unsigned long long timeout_ns) {
    pdl_launch_dependents();
    pdl_wait();
    const int prep_failed = d.dev_ctl->prep_failed;
    const int n_ring = (prep_failed == 0) ? d.dev_ctl->ring_count : 0;
    if (n_ring > 0) {
        const QsaAttnPools shared_pools = t.slots[0].pools();
        for (int idx = (int) blockIdx.x; idx < n_ring; idx += (int) gridDim.x) {
            const int32_t owner = d.ring_owners[idx];
            disk_ring_copy_one(shared_pools, t.slots[owner].host, (int64_t) d.ring_blocks[idx],
                               (int64_t) d.ring_slots[idx], d);
        }
        __syncthreads();
    }
    disk_wait_doorbell(d, abort_word, timeout_ns, prep_failed);
}

__global__ void __launch_bounds__(128) disk_copy_staging_shared_kernel(QsaAttnPools slots, KvDiskDev d) {
    pdl_launch_dependents();
    pdl_wait();
    const KvDiskDevCtl ctl = *d.dev_ctl;
    const int n_disk = (ctl.prep_failed == 0 && ctl.wait_failed == 0) ? ctl.miss_count : 0;
    if (n_disk <= 0) return;
    const int half_scale_elems = d.half_scale_bytes / (int) sizeof(uint16_t);
    for (int idx = (int) blockIdx.x; idx < n_disk; idx += (int) gridDim.x) {
        const int64_t dslot = (int64_t) d.miss_slots[idx];
        const uint8_t* src_codes = d.stage_codes + (int64_t) idx * 2 * (int64_t) d.half_code_bytes;
        if (d.fmt == kKvF16) {
            kv_disk_fp16::staging_to_slot(slots, dslot, src_codes, d);
            continue;
        }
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

__global__ void __launch_bounds__(128) disk_copy_staging_shared_seg_kernel(QsaSegTable t, KvDiskDev d) {
    pdl_launch_dependents();
    pdl_wait();
    const KvDiskDevCtl ctl = *d.dev_ctl;
    const int n_disk = (ctl.prep_failed == 0 && ctl.wait_failed == 0) ? ctl.miss_count : 0;
    if (n_disk <= 0) return;
    const QsaAttnPools slots = t.slots[0].pools();
    const int half_scale_elems = d.half_scale_bytes / (int) sizeof(uint16_t);
    for (int idx = (int) blockIdx.x; idx < n_disk; idx += (int) gridDim.x) {
        const int64_t dslot = (int64_t) d.miss_slots[idx];
        const uint8_t* src_codes = d.stage_codes + (int64_t) idx * 2 * (int64_t) d.half_code_bytes;
        if (d.fmt == kKvF16) {
            kv_disk_fp16::staging_to_slot(slots, dslot, src_codes, d);
            continue;
        }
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

__global__ void reset_shared_all_kernel(KvSharedMap m) {
    const long long i0 = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    const long long st = (long long) gridDim.x * blockDim.x;
    for (int32_t o = 0; o < m.n_owners; ++o) {
        int32_t* pt = m.page_tables != nullptr ? m.page_tables[o] : nullptr;
        if (pt == nullptr) continue;
        for (long long i = i0; i < m.n_blocks; i += st) pt[i] = -1;
    }
    for (long long j = i0; j < m.n_slots; j += st) {
        m.slot_owner[j] = -1;
        m.slot_block[j] = -1;
        m.slot_stamp[j] = -1;
        m.slot_ref[j] = 0;
    }
    if (i0 < kKvCtlInts) m.ctl[i0] = 0;
}

__global__ void evict_shared_slot_kernel(KvSharedMap m, int32_t owner, bool clear_page_table) {
    const long long i0 = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    const long long st = (long long) gridDim.x * blockDim.x;
    if (clear_page_table && owner >= 0 && owner < m.n_owners && m.page_tables != nullptr) {
        int32_t* pt = m.page_tables[owner];
        if (pt != nullptr) {
            for (long long i = i0; i < m.n_blocks; i += st) pt[i] = -1;
        }
    }
    for (long long j = i0; j < m.n_slots; j += st) {
        if (m.slot_owner[j] == owner) {
            m.slot_owner[j] = -1;
            m.slot_block[j] = -1;
            m.slot_stamp[j] = -1;
            m.slot_ref[j] = 0;
        }
    }
}

}  // namespace

bool kv_shared_bind_owner(const KvSharedMap& m, int32_t owner, int32_t* page_table, void* stream, std::string* err) {
    if (m.page_tables == nullptr || owner < 0 || owner >= m.n_owners) {
        if (err != nullptr) *err = "kv_stream_shared: invalid owner in bind_owner";
        return false;
    }
    const cudaError_t e =
        stream != nullptr
            ? cudaMemcpyAsync(m.page_tables + owner, &page_table, sizeof(int32_t*), cudaMemcpyHostToDevice,
                              static_cast<cudaStream_t>(stream))
            : basalt::core::device_copy(m.page_tables + owner, &page_table, sizeof(int32_t*), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
        if (err != nullptr) *err = std::string("kv_stream_shared: bind_owner: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool kv_shared_reset_all(const KvSharedMap& m, void* stream, std::string* err) {
    if (m.ctl == nullptr || m.n_slots <= 0) return true;
    reset_shared_all_kernel<<<shared_copy_grid_ctas(), 256, 0, static_cast<cudaStream_t>(stream)>>>(m);
    return check("reset_all", err);
}

bool kv_shared_evict_slot(const KvSharedMap& m, int32_t owner, void* stream, std::string* err, bool clear_page_table) {
    if (m.ctl == nullptr || m.n_slots <= 0 || owner < 0 || owner >= m.n_owners) return true;
    evict_shared_slot_kernel<<<shared_copy_grid_ctas(), 256, 0, static_cast<cudaStream_t>(stream)>>>(m, owner, clear_page_table);
    return check("evict_slot", err);
}

void kv_stream_resolve_shared_solo(const KvSharedMap& m, int32_t owner, const QsaAttnPools& slots,
                                   const KvHostPools& host, int fmt, const int32_t* ids, const int32_t* steps,
                                   int64_t n_q, int64_t cap, const QsaShapes& s, void* stream) {
    if (n_q <= 0 || m.ctl == nullptr) return;
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        basalt::log::error("basalt", "kv_stream_shared: a block's scale run must be a multiple of 16 bytes");
        std::exit(1);
    }
    if (m.n_slots < kKvStreamMinSlots) {
        basalt::log::error("basalt", "kv_stream_shared: %lld slots < %d resolve block", (long long) m.n_slots, RT);
        std::exit(1);
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    launch_pdl(resolve_shared_solo_kernel, dim3((unsigned) ((cap + RT - 1) / RT), (unsigned) n_q), dim3(RT), 0, cs, m,
               owner, ids, steps, (int) cap, (int) s.page_size);
    check("resolve shared solo");
    launch_pdl(copy_shared_solo_kernel, dim3(shared_copy_grid_ctas()), dim3(128), 0, cs, m,
               runs_of(slots, host, fmt, s));
    check("copy shared solo");
}

void kv_stream_resolve_shared_seg(const KvSharedMap& m, const QsaSegTable& t, const int32_t* ids, const int32_t* steps,
                                  int64_t cap, const QsaShapes& s, void* stream) {
    static_assert(kKvStreamMinSlots == RT, "a shared pool holds at least one sweep step");
    if (t.n_seg <= 0 || m.ctl == nullptr) return;
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        basalt::log::error("basalt", "kv_stream_shared: a block's scale run must be a multiple of 16 bytes");
        std::exit(1);
    }
    if (m.n_slots < kKvStreamMinSlots) {
        basalt::log::error("basalt", "kv_stream_shared: %lld slots < %d resolve block", (long long) m.n_slots, RT);
        std::exit(1);
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    launch_pdl(resolve_shared_seg_kernel, dim3((unsigned) ((cap + RT - 1) / RT), (unsigned) t.n_seg), dim3(RT), 0, cs,
               m, t, ids, steps, (int) cap, (int) s.page_size);
    check("resolve shared seg");
    launch_pdl(copy_shared_seg_kernel, dim3(shared_copy_grid_ctas()), dim3(128), 0, cs, m, t, s);
    check("copy shared seg");
}

void kv_stream_resolve_shared_disk_solo(const KvSharedMap& m, int32_t owner, const QsaAttnPools& slots,
                                        const KvHostPools& host, const KvDiskDev& disk, int stream_id,
                                        const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap,
                                        const QsaShapes& s, void* stream) {
    if (disk.doorbell == nullptr || disk.dev_ctl == nullptr || m.ctl == nullptr || n_q <= 0 || cap <= 0) return;
    if (m.n_slots < RT) {
        basalt::log::error("basalt", "kv_stream_resolve_shared_disk_solo: %lld slots < %d resolve block",
                           (long long) m.n_slots, RT);
        std::exit(1);
    }
    if (disk.fmt == kKvInt8 && s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        basalt::log::error("basalt", "kv_stream_resolve_shared_disk_solo: scale run must be a multiple of 16 bytes");
        std::exit(1);
    }
    unsigned long long* abort_word = wait_abort_device_word();
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const unsigned gx = shared_copy_grid_ctas();
    launch_pdl(resolve_shared_disk_solo_kernel, dim3((unsigned) ((cap + RT - 1) / RT), (unsigned) n_q), dim3(RT), 0, cs,
               m, owner, disk, stream_id, ids, steps, (int) cap, (int) s.page_size);
    check("resolve shared disk solo");
    launch_pdl(disk_ring_wait_shared_solo_kernel, dim3(gx), dim3(128), 0, cs, slots, host, disk, abort_word,
               (unsigned long long) kKvDiskWaitTimeoutNs);
    check("disk ring wait shared solo");
    launch_pdl(disk_copy_staging_shared_kernel, dim3(gx), dim3(128), 0, cs, slots, disk);
    check("disk copy staging shared solo");
}

void kv_stream_resolve_shared_disk_seg(const KvSharedMap& m, const QsaSegTable& t, const KvDiskDev& disk,
                                       int qsa_layer, const int32_t* ids, const int32_t* steps, int64_t cap,
                                       const QsaShapes& s, void* stream) {
    if (disk.doorbell == nullptr || disk.dev_ctl == nullptr || m.ctl == nullptr || t.n_seg <= 0 || cap <= 0) return;
    if (m.n_slots < RT) {
        basalt::log::error("basalt", "kv_stream_resolve_shared_disk_seg: %lld slots < %d resolve block",
                           (long long) m.n_slots, RT);
        std::exit(1);
    }
    if (disk.fmt == kKvInt8 && s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        basalt::log::error("basalt", "kv_stream_resolve_shared_disk_seg: scale run must be a multiple of 16 bytes");
        std::exit(1);
    }
    unsigned long long* abort_word = wait_abort_device_word();
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const unsigned gx = shared_copy_grid_ctas();
    launch_pdl(resolve_shared_disk_seg_kernel, dim3((unsigned) ((cap + RT - 1) / RT), (unsigned) t.n_seg), dim3(RT), 0,
               cs, m, t, disk, qsa_layer, ids, steps, (int) cap, (int) s.page_size);
    check("resolve shared disk seg");
    launch_pdl(disk_ring_wait_shared_seg_kernel, dim3(gx), dim3(128), 0, cs, t, disk, abort_word,
               (unsigned long long) kKvDiskWaitTimeoutNs);
    check("disk ring wait shared seg");
    launch_pdl(disk_copy_staging_shared_seg_kernel, dim3(gx), dim3(128), 0, cs, t, disk);
    check("disk copy staging shared seg");
}

KvStreamCounters kv_shared_counters(const KvSharedMap& m) {
    int32_t c[kKvCtlInts] = {};
    KvStreamCounters r;
    if (m.ctl == nullptr || basalt::core::device_copy(c, m.ctl, sizeof(c), cudaMemcpyDeviceToHost) != cudaSuccess)
        return r;
    const unsigned long long* u = reinterpret_cast<const unsigned long long*>(c + 4);
    r.misses = u[0];
    r.lookups = u[1];
    r.calls = u[2];
    r.overflow = c[3] != 0;
    return r;
}

}  // namespace basalt::kernels
