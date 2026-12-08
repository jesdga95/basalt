// src/models/qwen4exp/kernels/kv_ssd_tier.cu - 3-tier (VRAM -> RAM L2 -> NVMe SSD) QSA INT8 KV resolver.
#include "basalt/models/qwen4exp/kernels/kv_ssd_tier.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/direct_file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace basalt::kernels {
namespace {

void check_cuda(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "kv_ssd_tier: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void* alloc_aligned_4k(size_t bytes) {
    const size_t rounded = (bytes + 4095u) & ~size_t(4095u);
    return basalt::platform::DirectFile::alloc_aligned(rounded);
}

void free_aligned_4k(void* p) {
    basalt::platform::DirectFile::free_aligned(p);
}

template <typename T>
bool alloc_mapped_4k(size_t count, T*& h_out, T*& d_out) {
    const size_t bytes = (count * sizeof(T) + 4095u) & ~size_t(4095u);
    void* h = alloc_aligned_4k(bytes);
    if (!h) return false;
    std::memset(h, 0, bytes);
    if (cudaHostRegister(h, bytes, cudaHostRegisterMapped | cudaHostRegisterPortable) != cudaSuccess) {
        free_aligned_4k(h);
        return false;
    }
    void* d = nullptr;
    if (cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) {
        cudaHostUnregister(h);
        free_aligned_4k(h);
        return false;
    }
    h_out = static_cast<T*>(h);
    d_out = static_cast<T*>(d);
    return true;
}

template <typename T>
void free_mapped_4k(T*& h, T*& d) {
    if (h) {
        cudaHostUnregister(h);
        free_aligned_4k(h);
        h = nullptr;
        d = nullptr;
    }
}

constexpr int RT = 1024;

__device__ __forceinline__ void spin_pause_dev() {
#if __CUDA_ARCH__ >= 700
    __nanosleep(64);
#endif
}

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

// 1. Same VRAM CLOCK resolve as kv_stream.cu, followed immediately by partitioning VRAM misses into
//    RAM L2 hits vs SSD misses and ringing the CPU worker doorbell if any block is on SSD.
__device__ void ssd_resolve_and_ring_body(const KvStreamMap& m, const KvSsdTierDev& tier,
                                          const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                                          int n_q, int cap, int page_size) {
    __shared__ int s_nmiss, s_lookups, s_cut;
    __shared__ int s_ram_hits, s_ssd_misses, s_committed;
    __shared__ int warp_sums[32];

    const int epoch = m.ctl[0] + 1;
    if (threadIdx.x == 0) {
        // Zero-PCIe fast path: only wait on promote_seq and fence across PCIe if the previous step actually
        // touched the SSD (dev_ctl[2] != 0). When hot in VRAM/RAM, this avoids 60-120 PCIe fences per window.
        if (tier.dev_ctl[2] != 0) {
            while (tier.ring->promote_seq < tier.ring->gpu_seq && tier.ring->abort == 0) {
                spin_pause_dev();
            }
            __threadfence_system();
            tier.dev_ctl[2] = 0;
        }
        s_nmiss = 0;
        s_lookups = 0;
        s_ram_hits = 0;
        s_ssd_misses = 0;
        s_committed = 0;
    }
    __syncthreads();

    // Phase A: VRAM residency check + claim misses (-1 -> -2)
    int lookups = 0;
    for (int q = 0; q < n_q; ++q) {
        const int width = steps[q * kStepCount + kStepWidth];
        const int32_t* qi = ids + (long long) q * cap;
        for (int i = threadIdx.x; i < width; i += RT) {
            const int b = qi[i] / page_size;
            if (i > 0 && qi[i - 1] / page_size == b) continue;
            ++lookups;
            const int sl = m.page_table[b];
            if (sl >= 0) {
                m.slot_stamp[sl] = epoch;
                m.slot_ref[sl] = 1;
            } else if (sl == -1 && atomicCAS(&m.page_table[b], -1, -2) == -1) {
                const int idx = atomicAdd(&s_nmiss, 1);
                if (idx < (int) m.n_slots) m.miss_block[idx] = b;
                else m.page_table[b] = -1;
            }
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);
    __syncthreads();

    // Phase B: CLOCK victim selection in VRAM
    const int raw_need = s_nmiss, n = (int) m.n_slots;
    const int miss_cap = (int) (tier.max_miss < m.n_slots ? tier.max_miss : m.n_slots);
    const int need = raw_need < miss_cap ? raw_need : miss_cap;
    int hand = m.ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += RT) {
        const int j = (int) (((long long) hand + threadIdx.x) % n);
        const bool mine = m.slot_stamp[j] == epoch;
        const bool cand = !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
        int total = 0;
        const int rank = block_scan(cand ? 1 : 0, warp_sums, total);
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

    // Phase C: update VRAM page table & partition misses into RAM L2 hits vs SSD misses
    const int placed = got < need ? got : need;
    if (need > 0) {
        if (threadIdx.x == 0) {
            s_committed = tier.ring->committed_blocks;
        }
        __syncthreads();
    }
    const int committed = s_committed;
    for (int k = threadIdx.x; k < need; k += RT) {
        const int b = m.miss_block[k];
        if (k >= placed) {
            m.page_table[b] = -1;
            continue;
        }
        const int vsl = m.miss_slot[k];
        const int old = m.slot_block[vsl];
        if (old >= 0) m.page_table[old] = -1;
        m.slot_block[vsl] = b;
        m.slot_stamp[vsl] = epoch;
        m.slot_ref[vsl] = 1;
        m.page_table[b] = vsl;

        // Check write-ring for uncommitted tail blocks, else RAM L2 presence mirror, else NVMe SSD
        const bool in_write_ring = (tier.write_ring.ring_blocks > 0) && (b >= committed);
        if (in_write_ring) {
            const int hi = atomicAdd(&s_ram_hits, 1);
            const int wr_slot = (int) (b % tier.write_ring.ring_blocks);
            tier.ram_hit_blocks[hi] = b;
            tier.ram_hit_rslots[hi] = wr_slot | 0x40000000;
            tier.ram_hit_vslots[hi] = vsl;
        } else {
            const int rsl = tier.ram_table[b];
            if (rsl >= 0) {
                const int hi = atomicAdd(&s_ram_hits, 1);
                tier.ram_hit_blocks[hi] = b;
                tier.ram_hit_rslots[hi] = rsl;
                tier.ram_hit_vslots[hi] = vsl;
            } else {
                const int si = atomicAdd(&s_ssd_misses, 1);
                tier.req_blocks[si] = b;
                tier.req_vram_slots[si] = vsl;
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < raw_need) m.ctl[3] = 1;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long) placed;
        c[1] += (unsigned long long) s_lookups;
        c[2] += 1ull;

        tier.dev_ctl[0] = s_ram_hits;
        tier.dev_ctl[1] = s_ssd_misses;
        tier.dev_ctl[3] = committed;
        if (s_ram_hits > 0 || s_ssd_misses > 0) {
            tier.ring->ram_hit_count = (uint32_t) s_ram_hits;
            tier.ring->req_count = (uint32_t) s_ssd_misses;
            tier.ring->total_ram_hits += (uint64_t) s_ram_hits;
        }
        if (s_ssd_misses > 0) {
            tier.dev_ctl[2] = 1;
            tier.ring->total_ssd_misses += (uint64_t) s_ssd_misses;
            tier.ring->total_ssd_calls += 1ull;
            const uint32_t next_seq = tier.ring->gpu_seq + 1u;
            tier.ring->gpu_seq = next_seq;
            __threadfence_system();
            tier.ring->req_seq = next_seq;
            __threadfence_system();
        }
    }
}

// 2. Copy all RAM L2 hit codes + ALL missed blocks' scales (scales are always in RAM) to VRAM.
//    Runs in parallel with CPU IoRing SSD fetch!
__global__ void __launch_bounds__(RT)
ssd_resolve_and_ring_kernel(KvStreamMap m, KvSsdTierDev tier, const int32_t* __restrict__ ids,
                            const int32_t* __restrict__ steps, int n_q, int cap, int page_size) {
    ssd_resolve_and_ring_body(m, tier, ids, steps, n_q, cap, page_size);
}

__device__ void ssd_copy_ram_and_scales_body(const KvStreamMap& m, const QsaAttnPools& slots, const KvSsdTierDev& tier,
                                             int blk, int nblk) {
    // Part A: scales for every VRAM miss (write-ring, RAM L2 hits, and SSD misses alike) - 64 B K + 64 B V per block
    const int total_misses = m.ctl[2];
    if (total_misses == 0) return;  // VRAM-only fast path: zero PCIe reads!
    const int32_t committed = tier.dev_ctl[3];
    for (int k = blk; k < total_misses; k += nblk) {
        const long long b = m.miss_block[k];
        const long long vsl = m.miss_slot[k];
        if (threadIdx.x < 4) {  // 4 x uint4 = 64 B
            const bool from_wr = (tier.write_ring.ring_blocks > 0) && (b >= committed);
            const uint4* ks_src = from_wr
                ? reinterpret_cast<const uint4*>(tier.write_ring.k_scale + (b % tier.write_ring.ring_blocks) * 32)
                : reinterpret_cast<const uint4*>(tier.ram_k_scale + b * 32);
            const uint4* vs_src = from_wr
                ? reinterpret_cast<const uint4*>(tier.write_ring.v_scale + (b % tier.write_ring.ring_blocks) * 32)
                : reinterpret_cast<const uint4*>(tier.ram_v_scale + b * 32);
            uint4* ks_dst = reinterpret_cast<uint4*>(const_cast<uint16_t*>(slots.k_scale) + vsl * 32);
            uint4* vs_dst = reinterpret_cast<uint4*>(const_cast<uint16_t*>(slots.v_scale) + vsl * 32);
            ks_dst[threadIdx.x] = ks_src[threadIdx.x];
            vs_dst[threadIdx.x] = vs_src[threadIdx.x];
        }
    }

    // Part B: K+V codes for RAM L2 hits and live write-ring hits (2048 B K + 2048 B V = 128 x uint4 each)
    const int n_hits = tier.dev_ctl[0];
    for (int k = blk; k < n_hits; k += nblk) {
        const int raw_rsl = tier.ram_hit_rslots[k];
        const long long vsl = tier.ram_hit_vslots[k];
        const uint4* k_src = nullptr;
        const uint4* v_src = nullptr;
        if ((raw_rsl & 0x40000000) != 0) {
            const long long wr_slot = (long long) (raw_rsl & 0x3FFFFFFF);
            k_src = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(tier.write_ring.k_q) + wr_slot * kKvSsdHalfBytes);
            v_src = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(tier.write_ring.v_q) + wr_slot * kKvSsdHalfBytes);
        } else {
            const uint8_t* base = tier.ram_codes + (long long) raw_rsl * kKvSsdCodeBytes;
            k_src = reinterpret_cast<const uint4*>(base);
            v_src = reinterpret_cast<const uint4*>(base + kKvSsdHalfBytes);
        }
        uint4* k_dst = reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(const_cast<int8_t*>(slots.k_q)) + vsl * kKvSsdHalfBytes);
        uint4* v_dst = reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(const_cast<int8_t*>(slots.v_q)) + vsl * kKvSsdHalfBytes);
        for (int i = threadIdx.x; i < (int) (kKvSsdHalfBytes / 16); i += blockDim.x) {
            k_dst[i] = k_src[i];
            v_dst[i] = v_src[i];
        }
    }
}

__global__ void ssd_copy_ram_and_scales_kernel(KvStreamMap m, QsaAttnPools slots, KvSsdTierDev tier) {
    ssd_copy_ram_and_scales_body(m, slots, tier, blockIdx.x, gridDim.x);
}

// 3. Wait for CPU IoRing worker only when dev_ctl[1] (ssd_misses) > 0 (VRAM L2 check, zero PCIe on hot path).
__global__ void ssd_wait_kernel(KvSsdTierDev tier) {
    if (tier.dev_ctl[1] == 0) return;
    KvSsdRing* ring = tier.ring;
    const uint32_t target = ring->gpu_seq;
    while (ring->done_seq < target && ring->abort == 0) {
        spin_pause_dev();
    }
    __threadfence_system();
}

// 4. Copy SSD-fetched blocks from pinned staging_codes into their VRAM slots.
__device__ void ssd_copy_staging_body(const QsaAttnPools& slots, const KvSsdTierDev& tier, int blk, int nblk) {
    const int n_ssd = tier.dev_ctl[1];
    if (n_ssd == 0) return;
    for (int k = blk; k < n_ssd; k += nblk) {
        const long long vsl = tier.req_vram_slots[k];
        const uint8_t* base = tier.staging_codes + (long long) k * kKvSsdCodeBytes;
        const uint4* k_src = reinterpret_cast<const uint4*>(base);
        const uint4* v_src = reinterpret_cast<const uint4*>(base + kKvSsdHalfBytes);
        uint4* k_dst = reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(const_cast<int8_t*>(slots.k_q)) + vsl * kKvSsdHalfBytes);
        uint4* v_dst = reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(const_cast<int8_t*>(slots.v_q)) + vsl * kKvSsdHalfBytes);
        for (int i = threadIdx.x; i < (int) (kKvSsdHalfBytes / 16); i += blockDim.x) {
            k_dst[i] = k_src[i];
            v_dst[i] = v_src[i];
        }
    }
}

__global__ void ssd_copy_staging_kernel(QsaAttnPools slots, KvSsdTierDev tier) {
    ssd_copy_staging_body(slots, tier, blockIdx.x, gridDim.x);
}

// 5. Signal ack_seq after all staging copies finish so CPU worker can safely promote staging -> RAM L2.
__global__ void ssd_ack_kernel(KvSsdTierDev tier) {
    if (tier.dev_ctl[1] == 0) return;
    KvSsdRing* ring = tier.ring;
    __threadfence_system();
    ring->ack_seq = ring->gpu_seq;
    __threadfence_system();
}

// Multi-slot segment variants (for --serve with max-running >= 1)
__global__ void __launch_bounds__(RT)
ssd_resolve_seg_kernel(QsaSegTable t, const int32_t* __restrict__ ids,
                       const int32_t* __restrict__ steps, int cap, int page_size) {
    const QsaSeg sg = t.segs[blockIdx.x];
    if (sg.slot < 0 || sg.len <= 0) return;
    const QsaSegSlot& sl = t.slots[sg.slot];
    if (sl.map.ctl == nullptr || sl.ssd_tier.ring == nullptr) return;
    ssd_resolve_and_ring_body(sl.map, sl.ssd_tier, ids + (long long) sg.first * cap,
                              steps + (long long) sg.first * kStepCount, sg.len, cap, page_size);
}

__global__ void ssd_copy_ram_and_scales_seg_kernel(QsaSegTable t) {
    const QsaSeg sg = t.segs[blockIdx.y];
    if (sg.slot < 0 || sg.len <= 0) return;
    const QsaSegSlot& sl = t.slots[sg.slot];
    if (sl.map.ctl == nullptr || sl.ssd_tier.ring == nullptr) return;
    ssd_copy_ram_and_scales_body(sl.map, sl.pools(), sl.ssd_tier, blockIdx.x, gridDim.x);
}

__global__ void ssd_wait_seg_kernel(QsaSegTable t) {
    const QsaSeg sg = t.segs[blockIdx.x];
    if (sg.slot < 0 || sg.len <= 0) return;
    const QsaSegSlot& sl = t.slots[sg.slot];
    if (sl.ssd_tier.ring == nullptr || sl.ssd_tier.dev_ctl[1] == 0) return;
    KvSsdRing* ring = sl.ssd_tier.ring;
    const uint32_t target = ring->gpu_seq;
    while (ring->done_seq < target && ring->abort == 0) {
        spin_pause_dev();
    }
    __threadfence_system();
}

__global__ void ssd_copy_staging_seg_kernel(QsaSegTable t) {
    const QsaSeg sg = t.segs[blockIdx.y];
    if (sg.slot < 0 || sg.len <= 0) return;
    const QsaSegSlot& sl = t.slots[sg.slot];
    if (sl.ssd_tier.ring == nullptr) return;
    ssd_copy_staging_body(sl.pools(), sl.ssd_tier, blockIdx.x, gridDim.x);
}

__global__ void ssd_ack_seg_kernel(QsaSegTable t) {
    const QsaSeg sg = t.segs[blockIdx.x];
    if (sg.slot < 0 || sg.len <= 0) return;
    const QsaSegSlot& sl = t.slots[sg.slot];
    if (sl.ssd_tier.ring == nullptr || sl.ssd_tier.dev_ctl[1] == 0) return;
    KvSsdRing* ring = sl.ssd_tier.ring;
    __threadfence_system();
    ring->ack_seq = ring->gpu_seq;
    __threadfence_system();
}

// Process-wide shared RAM L2 pool across all QSA layers (MFlashKV §6.1-6.2):
// retrieval-heavy layers naturally claim more RAM L2 slots while local/sliding-window layers use fewer.
class KvSsdSharedRamPool {
public:
    static KvSsdSharedRamPool& get() {
        static KvSsdSharedRamPool p;
        return p;
    }

    bool acquire(int64_t total_slots, uint8_t*& h_out, uint8_t*& d_out, int64_t& actual_slots) {
        std::lock_guard<std::mutex> lk(mu_);
        if (ref_count_ == 0) {
            const int64_t want = std::max<int64_t>(1024, total_slots);
            if (!alloc_mapped_4k<uint8_t>((size_t) want * kKvSsdCodeBytes, h_codes_, d_codes_)) {
                return false;
            }
            n_slots_ = want;
            slot_owner_.assign((size_t) want, nullptr);
            slot_block_.assign((size_t) want, -1);
            slot_ref_.assign((size_t) want, 0);
            slot_dirty_.assign((size_t) want, 0);
            hand_ = 0;
        }
        ++ref_count_;
        h_out = h_codes_;
        d_out = d_codes_;
        actual_slots = n_slots_;
        return true;
    }

    void release_owner(KvSsdTier* owner) {
        std::lock_guard<std::mutex> lk(mu_);
        for (int64_t i = 0; i < n_slots_; ++i) {
            if (slot_owner_[(size_t) i] == owner) {
                slot_owner_[(size_t) i] = nullptr;
                slot_block_[(size_t) i] = -1;
                slot_ref_[(size_t) i] = 0;
                slot_dirty_[(size_t) i] = 0;
            }
        }
        if (ref_count_ > 0 && --ref_count_ == 0) {
            free_mapped_4k(h_codes_, d_codes_);
            n_slots_ = 0;
            slot_owner_.clear();
            slot_block_.clear();
            slot_ref_.clear();
            slot_dirty_.clear();
            hand_ = 0;
        }
    }

    void clear_owner(KvSsdTier* owner) {
        std::lock_guard<std::mutex> lk(mu_);
        for (int64_t i = 0; i < n_slots_; ++i) {
            if (slot_owner_[(size_t) i] == owner) {
                slot_owner_[(size_t) i] = nullptr;
                slot_block_[(size_t) i] = -1;
                slot_ref_[(size_t) i] = 0;
                slot_dirty_[(size_t) i] = 0;
            }
        }
    }

    int32_t alloc_slot_and_evict(KvSsdTier* owner, int32_t new_block, bool dirty) {
        std::lock_guard<std::mutex> lk(mu_);
        const int64_t n = n_slots_;
        for (;;) {
            const int64_t idx = hand_;
            hand_ = (hand_ + 1) % n;
            if (slot_owner_[(size_t) idx] == nullptr || slot_block_[(size_t) idx] < 0) {
                slot_owner_[(size_t) idx] = owner;
                slot_block_[(size_t) idx] = new_block;
                slot_ref_[(size_t) idx] = 1;
                slot_dirty_[(size_t) idx] = dirty ? 1 : 0;
                return (int32_t) idx;
            }
            if (slot_ref_[(size_t) idx] == 0) {
                KvSsdTier* prev = slot_owner_[(size_t) idx];
                const int32_t old = slot_block_[(size_t) idx];
                const bool was_dirty = slot_dirty_[(size_t) idx] != 0;
                if (prev != nullptr && old >= 0) prev->on_shared_evict(old, (int32_t) idx, was_dirty);
                slot_owner_[(size_t) idx] = owner;
                slot_block_[(size_t) idx] = new_block;
                slot_ref_[(size_t) idx] = 1;
                slot_dirty_[(size_t) idx] = dirty ? 1 : 0;
                return (int32_t) idx;
            }
            slot_ref_[(size_t) idx] = 0;
        }
    }

    ~KvSsdSharedRamPool() {
        free_mapped_4k(h_codes_, d_codes_);
    }

private:
    std::mutex mu_;
    int ref_count_ = 0;
    int64_t n_slots_ = 0;
    uint8_t* h_codes_ = nullptr;
    uint8_t* d_codes_ = nullptr;
    std::vector<KvSsdTier*> slot_owner_;
    std::vector<int32_t> slot_block_;
    std::vector<uint8_t> slot_ref_;
    std::vector<uint8_t> slot_dirty_;
    int64_t hand_ = 0;
};

// Sharded CPU I/O worker pool for all active KvSsdTier instances.
// Each KvSsdTier is pinned to one shard (round-robin on add) so multi-slot batches (e.g. 10 slots
// resolving the same QSA layer simultaneously) dispatch Windows IoRing SubmitIoRing IRPs in parallel
// across CPU cores instead of serializing on a single core's ~270K IOPS NTFS/NVMe dispatch ceiling.
class KvSsdSharedWorker {
public:
    static constexpr int kMaxShards = 4;

    static KvSsdSharedWorker& get() {
        static KvSsdSharedWorker w;
        return w;
    }

    void add(KvSsdTier* t) {
        const int sid = next_shard_.fetch_add(1, std::memory_order_relaxed) % kMaxShards;
        Shard& sh = shards_[sid];
        {
            std::lock_guard<std::mutex> lk(map_mu_);
            tier_shard_[t] = sid;
        }
        std::lock_guard<std::mutex> lk(sh.mu);
        sh.tiers.push_back(t);
        if (!sh.running) {
            sh.stop.store(false, std::memory_order_release);
            sh.running = true;
            sh.th = std::thread(&KvSsdSharedWorker::loop, this, sid);
        }
    }

    void remove(KvSsdTier* t) {
        int sid = -1;
        {
            std::lock_guard<std::mutex> lk(map_mu_);
            auto it = tier_shard_.find(t);
            if (it != tier_shard_.end()) {
                sid = it->second;
                tier_shard_.erase(it);
            }
        }
        if (sid < 0) return;
        Shard& sh = shards_[sid];
        std::thread to_join;
        {
            std::lock_guard<std::mutex> lk(sh.mu);
            sh.tiers.erase(std::remove(sh.tiers.begin(), sh.tiers.end(), t), sh.tiers.end());
            if (sh.tiers.empty() && sh.running) {
                sh.stop.store(true, std::memory_order_release);
                sh.running = false;
                to_join = std::move(sh.th);
            }
        }
        if (to_join.joinable()) to_join.join();
    }

    ~KvSsdSharedWorker() {
        for (int s = 0; s < kMaxShards; ++s) {
            shards_[s].stop.store(true, std::memory_order_release);
        }
        for (int s = 0; s < kMaxShards; ++s) {
            if (shards_[s].th.joinable()) shards_[s].th.join();
        }
    }

private:
    struct Shard {
        std::mutex mu;
        std::vector<KvSsdTier*> tiers;
        std::atomic<bool> stop{false};
        bool running = false;
        std::thread th;

        // Per-shard timing accumulators protected by stat_mu_ when snapshotting every 10 s.
        double io_ms = 0.0;
        double promote_ms = 0.0;
        double submit_ms = 0.0;
        double wait_ms = 0.0;
        uint64_t io_rounds = 0;
    };

    void maybe_log_stats() {
        using Clk = std::chrono::steady_clock;
        std::unique_lock<std::mutex> lk(stat_mu_, std::try_to_lock);
        if (!lk.owns_lock()) return;
        const Clk::time_point now_tp = Clk::now();
        if (!stat_init_) {
            stat_at_ = now_tp;
            stat_init_ = true;
            return;
        }
        if (now_tp - stat_at_ < std::chrono::seconds(10)) return;

        KvSsdCounters now{};
        uint64_t nvme_now = 0;
        int total_tiers = 0;
        int reg_tiers = 0;
        int active_shards = 0;
        double max_io_ms = 0.0, max_submit_ms = 0.0, max_wait_ms = 0.0, max_promote_ms = 0.0;
        uint64_t max_rounds = 0;

        for (int s = 0; s < kMaxShards; ++s) {
            Shard& sh = shards_[s];
            std::lock_guard<std::mutex> slk(sh.mu);
            if (!sh.tiers.empty()) ++active_shards;
            for (KvSsdTier* t : sh.tiers) {
                const KvSsdCounters c = t->counters();
                now.ram_hits += c.ram_hits;
                now.ssd_misses += c.ssd_misses;
                now.ssd_calls += c.ssd_calls;
                nvme_now += t->worker_nvme_requests();
                ++total_tiers;
                if (c.ioring_registered) ++reg_tiers;
            }
            if (sh.io_ms > max_io_ms) max_io_ms = sh.io_ms;
            if (sh.submit_ms > max_submit_ms) max_submit_ms = sh.submit_ms;
            if (sh.wait_ms > max_wait_ms) max_wait_ms = sh.wait_ms;
            if (sh.promote_ms > max_promote_ms) max_promote_ms = sh.promote_ms;
            if (sh.io_rounds > max_rounds) max_rounds = sh.io_rounds;
            sh.io_ms = sh.promote_ms = sh.submit_ms = sh.wait_ms = 0.0;
            sh.io_rounds = 0;
        }

        const uint64_t nvme = nvme_now - std::min(nvme_now, nvme_last_);
        const double secs = std::chrono::duration<double>(now_tp - stat_at_).count();
        const uint64_t ram = now.ram_hits - std::min(now.ram_hits, stat_last_.ram_hits);
        const uint64_t ssd = now.ssd_misses - std::min(now.ssd_misses, stat_last_.ssd_misses);
        if (ram + ssd > 0) {
            const double mib = (double) ssd * kKvSsdCodeBytes / 1048576.0;
            basalt::log::info("basalt", "KV SSD %.0fs: VRAM misses %llu from RAM L2, %llu from SSD (%.0f%%, "
                              "%.1f MiB, %.1f MiB/s) in %llu rounds; SSD wait %.0f ms (%.1f%% of the time, "
                              "%.2f ms a round; split: SSD %.0f ms, submit %.0f ms, RAM promote %.0f ms; "
                              "%.1f NVMe requests/round; workers=%d, reg=%d/%d)",
                              secs, (unsigned long long) ram, (unsigned long long) ssd,
                              100.0 * (double) ssd / (double) (ram + ssd), mib, mib / secs,
                              (unsigned long long) max_rounds, max_io_ms, 100.0 * max_io_ms / (secs * 1000.0),
                              max_rounds ? max_io_ms / (double) max_rounds : 0.0,
                              max_wait_ms, max_submit_ms, max_promote_ms,
                              max_rounds ? (double) nvme / (double) max_rounds : 0.0,
                              active_shards, reg_tiers, total_tiers);
        }
        stat_last_ = now;
        nvme_last_ = nvme_now;
        stat_at_ = now_tp;
    }

    void loop(int sid) {
        Shard& sh = shards_[sid];
        int idle_spins = 0;
        std::vector<KvSsdTier*> inflight;
        inflight.reserve(32);
        using Clk = std::chrono::steady_clock;
        auto ms_since = [](Clk::time_point a) {
            return std::chrono::duration<double, std::milli>(Clk::now() - a).count();
        };
        while (!sh.stop.load(std::memory_order_acquire)) {
            bool did_work = false;
            inflight.clear();
            {
                std::lock_guard<std::mutex> lk(sh.mu);
                const Clk::time_point t0 = Clk::now();
                double r_promote = 0.0, r_submit = 0.0;
                for (KvSsdTier* t : sh.tiers) {
                    if (t->promote_pending()) {
                        const Clk::time_point tp = Clk::now();
                        if (t->poll_promote()) did_work = true;
                        r_promote += ms_since(tp);
                    }
                    const Clk::time_point ts = Clk::now();
                    if (t->submit_pending_read()) {
                        inflight.push_back(t);
                        did_work = true;
                        r_submit += ms_since(ts);
                    }
                }
                const Clk::time_point tw = Clk::now();
                for (KvSsdTier* t : inflight) {
                    t->finish_pending_read();
                }
                if (!inflight.empty()) {
                    sh.wait_ms += ms_since(tw);
                    sh.submit_ms += r_submit;
                    sh.io_ms += ms_since(t0);
                    ++sh.io_rounds;
                }
                sh.promote_ms += r_promote;
            }
            if (sid == 0) {
                maybe_log_stats();
            }
            if (did_work) {
                idle_spins = 0;
            } else {
                ++idle_spins;
                if (idle_spins < 4000) {
                    basalt::platform::cpu_relax();
                } else {
                    std::this_thread::yield();
                }
            }
        }
    }

    Shard shards_[kMaxShards];
    std::atomic<int> next_shard_{0};
    std::mutex map_mu_;
    std::unordered_map<KvSsdTier*, int> tier_shard_;

    std::mutex stat_mu_;
    bool stat_init_ = false;
    std::chrono::steady_clock::time_point stat_at_{};
    KvSsdCounters stat_last_{};
    uint64_t nvme_last_ = 0;
};

}  // namespace

KvSsdTier::~KvSsdTier() {
    shutdown();
}

bool KvSsdTier::init(const std::string& ssd_dir, int64_t n_blocks, int64_t n_ram_slots, int64_t max_miss,
                     std::string* err, bool use_shared_ram, int64_t shared_total_slots) {
    shutdown();
    if (n_blocks <= 0 || n_ram_slots <= 0 || max_miss <= 0) {
        if (err) *err = "kv_ssd_tier: invalid dimensions";
        return false;
    }

    if (!store_.open(ssd_dir, kKvSsdCodeBytes, (uint64_t) n_blocks, err)) {
        return false;
    }

    use_shared_ram_ = use_shared_ram;
    int64_t effective_ram_slots = n_ram_slots;
    bool ok = true;
    ok = ok && alloc_mapped_4k<KvSsdRing>(1, h_ring_, dev_.ring);
    ok = ok && alloc_mapped_4k<int32_t>((size_t) n_blocks, h_ram_table_, dev_.ram_table);
    if (use_shared_ram_) {
        ok = ok && KvSsdSharedRamPool::get().acquire(
            shared_total_slots > 0 ? shared_total_slots : n_ram_slots,
            h_ram_codes_, dev_.ram_codes, effective_ram_slots);
    } else {
        ok = ok && alloc_mapped_4k<uint8_t>((size_t) n_ram_slots * kKvSsdCodeBytes, h_ram_codes_, dev_.ram_codes);
    }
    ok = ok && alloc_mapped_4k<uint16_t>((size_t) n_blocks * 32, h_ram_k_scale_, dev_.ram_k_scale);
    ok = ok && alloc_mapped_4k<uint16_t>((size_t) n_blocks * 32, h_ram_v_scale_, dev_.ram_v_scale);
    ok = ok && alloc_mapped_4k<uint8_t>((size_t) max_miss * kKvSsdCodeBytes, h_staging_codes_, dev_.staging_codes);
    ok = ok && alloc_mapped_4k<int32_t>((size_t) max_miss, h_req_blocks_, dev_.req_blocks);
    ok = ok && alloc_mapped_4k<int32_t>((size_t) max_miss, h_req_vram_slots_, dev_.req_vram_slots);
    if (!ok) {
        if (err) *err = "kv_ssd_tier: failed to allocate pinned mapped RAM buffers";
        shutdown();
        return false;
    }
    store_.register_read_buffer(h_staging_codes_, (size_t) max_miss * kKvSsdCodeBytes);

    if (cudaMalloc(&d_scratch_, ((size_t) max_miss * 3 + 4) * sizeof(int32_t)) != cudaSuccess) {
        if (err) *err = "kv_ssd_tier: cudaMalloc scratch failed";
        shutdown();
        return false;
    }
    cudaMemset(d_scratch_, 0, ((size_t) max_miss * 3 + 4) * sizeof(int32_t));
    dev_.dev_ctl = d_scratch_;
    dev_.ram_hit_blocks = d_scratch_ + 4;
    dev_.ram_hit_rslots = d_scratch_ + 4 + max_miss;
    dev_.ram_hit_vslots = d_scratch_ + 4 + 2 * max_miss;
    dev_.n_blocks = n_blocks;
    dev_.n_ram_slots = effective_ram_slots;
    dev_.max_miss = max_miss;

    std::fill_n(h_ram_table_, (size_t) n_blocks, -1);
    if (!use_shared_ram_) {
        ram_slot_block_.assign((size_t) n_ram_slots, -1);
        ram_slot_ref_.assign((size_t) n_ram_slots, 0);
        ram_slot_dirty_.assign((size_t) n_ram_slots, 0);
        ram_clock_hand_ = 0;
    }

    h_write_scratch_ = static_cast<uint8_t*>(alloc_aligned_4k(kKvSsdCodeBytes));
    if (!h_write_scratch_) {
        if (err) *err = "kv_ssd_tier: failed to allocate 4 KiB write scratch";
        shutdown();
        return false;
    }

    worker_last_seq_ = 0;
    pending_promote_seq_ = 0;
    pending_promote_count_ = 0;
    inflight_seq_ = 0;
    inflight_count_ = 0;
    inflight_submit_ok_ = true;
    worker_reqs_.reserve(256);
    io_errors_.store(0, std::memory_order_release);
    ready_ = true;
    KvSsdSharedWorker::get().add(this);
    return true;
}

void KvSsdTier::shutdown() {
    if (h_ring_) {
        h_ring_->abort = 1;
    }
    if (ready_) {
        KvSsdSharedWorker::get().remove(this);
    }
    if (d_scratch_) {
        cudaFree(d_scratch_);
        d_scratch_ = nullptr;
    }
    free_aligned_4k(h_write_scratch_);
    h_write_scratch_ = nullptr;
    free_mapped_4k(h_req_vram_slots_, dev_.req_vram_slots);
    free_mapped_4k(h_req_blocks_, dev_.req_blocks);
    store_.register_read_buffer(nullptr, 0);
    free_mapped_4k(h_staging_codes_, dev_.staging_codes);
    free_mapped_4k(h_ram_v_scale_, dev_.ram_v_scale);
    free_mapped_4k(h_ram_k_scale_, dev_.ram_k_scale);
    if (use_shared_ram_) {
        if (h_ram_codes_) {
            KvSsdSharedRamPool::get().release_owner(this);
            h_ram_codes_ = nullptr;
            dev_.ram_codes = nullptr;
        }
        use_shared_ram_ = false;
    } else {
        free_mapped_4k(h_ram_codes_, dev_.ram_codes);
    }
    free_mapped_4k(h_ram_table_, dev_.ram_table);
    free_mapped_4k(h_ring_, dev_.ring);
    dev_ = KvSsdTierDev{};
    store_.close();
    ram_slot_block_.clear();
    ram_slot_ref_.clear();
    ready_ = false;
}

void KvSsdTier::on_shared_evict(int32_t old_block, int32_t rsl, bool dirty) {
    if (dirty && ready_ && old_block >= 0 && old_block < dev_.n_blocks && h_ram_codes_) {
        if (!store_.write_blocks((uint64_t) old_block, h_ram_codes_ + (size_t) rsl * kKvSsdCodeBytes, 1)) {
            io_errors_.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (h_ram_table_ && old_block >= 0 && old_block < dev_.n_blocks) {
        h_ram_table_[old_block] = -1;
    }
}

int32_t KvSsdTier::alloc_ram_slot_and_evict(int32_t new_block, bool dirty) {
    if (use_shared_ram_) {
        return KvSsdSharedRamPool::get().alloc_slot_and_evict(this, new_block, dirty);
    }
    const int64_t n = dev_.n_ram_slots;
    for (;;) {
        const int64_t idx = ram_clock_hand_;
        ram_clock_hand_ = (ram_clock_hand_ + 1) % n;
        if (ram_slot_block_[(size_t) idx] < 0) {
            ram_slot_block_[(size_t) idx] = new_block;
            ram_slot_ref_[(size_t) idx] = 1;
            ram_slot_dirty_[(size_t) idx] = dirty ? 1 : 0;
            return (int32_t) idx;
        }
        if (ram_slot_ref_[(size_t) idx] == 0) {
            const int32_t old = ram_slot_block_[(size_t) idx];
            if (old >= 0) {
                if (ram_slot_dirty_[(size_t) idx] != 0) {
                    if (!store_.write_blocks((uint64_t) old, h_ram_codes_ + (size_t) idx * kKvSsdCodeBytes, 1)) {
                        io_errors_.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                h_ram_table_[old] = -1;
            }
            ram_slot_block_[(size_t) idx] = new_block;
            ram_slot_ref_[(size_t) idx] = 1;
            ram_slot_dirty_[(size_t) idx] = dirty ? 1 : 0;
            return (int32_t) idx;
        }
        ram_slot_ref_[(size_t) idx] = 0;
    }
}

bool KvSsdTier::put_block_host(int64_t block_id, const int8_t* k_q, const int8_t* v_q,
                               const uint16_t* k_scale, const uint16_t* v_scale, bool cache_in_ram) {
    if (!ready_ || block_id < 0 || block_id >= dev_.n_blocks) return false;
    std::memcpy(h_ram_k_scale_ + block_id * 32, k_scale, kKvSsdScaleBytes);
    std::memcpy(h_ram_v_scale_ + block_id * 32, v_scale, kKvSsdScaleBytes);
    std::memcpy(h_write_scratch_, k_q, kKvSsdHalfBytes);
    std::memcpy(h_write_scratch_ + kKvSsdHalfBytes, v_q, kKvSsdHalfBytes);
    if (!store_.write_blocks((uint64_t) block_id, h_write_scratch_, 1)) {
        return false;
    }
    if (cache_in_ram) {
        int32_t rsl = h_ram_table_[block_id];
        if (rsl < 0) rsl = alloc_ram_slot_and_evict((int32_t) block_id);
        std::memcpy(h_ram_codes_ + (size_t) rsl * kKvSsdCodeBytes, h_write_scratch_, kKvSsdCodeBytes);
        h_ram_table_[block_id] = rsl;
    }
    if (block_id + 1 > h_ring_->committed_blocks) {
        std::atomic_thread_fence(std::memory_order_release);
        h_ring_->committed_blocks = (int32_t) (block_id + 1);
    }
    return true;
}

bool KvSsdTier::put_blocks_bulk_host(int64_t first_block, int64_t n, const uint8_t* packed_codes_aligned,
                                     const uint16_t* k_scales, const uint16_t* v_scales) {
    if (!ready_ || first_block < 0 || n < 0 || first_block + n > dev_.n_blocks) return false;
    if (n == 0) return true;
    std::memcpy(h_ram_k_scale_ + first_block * 32, k_scales, (size_t) n * kKvSsdScaleBytes);
    std::memcpy(h_ram_v_scale_ + first_block * 32, v_scales, (size_t) n * kKvSsdScaleBytes);
    if (!store_.write_blocks((uint64_t) first_block, packed_codes_aligned, (uint64_t) n)) return false;
    if (first_block + n > h_ring_->committed_blocks) {
        std::atomic_thread_fence(std::memory_order_release);
        h_ring_->committed_blocks = (int32_t) (first_block + n);
    }
    return true;
}

void KvSsdTier::clear_ram_cache() {
    if (!ready_) return;
    std::fill_n(h_ram_table_, (size_t) dev_.n_blocks, -1);
    if (use_shared_ram_) {
        KvSsdSharedRamPool::get().clear_owner(this);
    } else {
        std::fill(ram_slot_block_.begin(), ram_slot_block_.end(), -1);
        std::fill(ram_slot_ref_.begin(), ram_slot_ref_.end(), (uint8_t) 0);
        ram_clock_hand_ = 0;
    }
}

bool KvSsdTier::warm_blocks_host(const int32_t* block_ids, size_t count) {
    if (!ready_ || count == 0 || !block_ids) return true;
    const int64_t committed = (int64_t) h_ring_->committed_blocks;
    std::vector<int32_t> to_load;
    to_load.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const int32_t b = block_ids[i];
        if (b < 0 || b >= committed) continue;
        if (h_ram_table_[b] >= 0) continue;
        to_load.push_back(b);
    }
    if (to_load.empty()) return true;

    std::vector<basalt::platform::KvSsdStore::ReadReq> reqs;
    std::vector<std::pair<int32_t, int32_t>> pairs;
    reqs.reserve(to_load.size());
    pairs.reserve(to_load.size());
    for (int32_t b : to_load) {
        if (h_ram_table_[b] >= 0) continue;
        const int32_t rsl = alloc_ram_slot_and_evict(b);
        reqs.push_back({(uint64_t) b, h_ram_codes_ + (size_t) rsl * kKvSsdCodeBytes, 1});
        pairs.push_back({b, rsl});
    }
    if (reqs.empty()) return true;
    if (!store_.read_blocks_batch(reqs.data(), reqs.size())) return false;
    std::atomic_thread_fence(std::memory_order_release);
    for (const auto& [b, rsl] : pairs) {
        h_ram_table_[b] = rsl;
    }
    return true;
}

void KvSsdTier::reset() {
    if (!ready_) return;
    // Wait for any in-flight promotion before mutating ram_table
    while (h_ring_->promote_seq < h_ring_->gpu_seq && h_ring_->abort == 0) {
        basalt::platform::cpu_relax();
    }
    clear_ram_cache();
    if (d_scratch_) cudaMemset(d_scratch_, 0, 4 * sizeof(int32_t));
    h_ring_->committed_blocks = 0;
    std::atomic_thread_fence(std::memory_order_release);
}

void KvSsdTier::attach_write_ring(const KvHostPools& dev_ring, const int8_t* h_k_q, const int8_t* h_v_q,
                                  const uint16_t* h_k_scale, const uint16_t* h_v_scale) {
    dev_.write_ring = dev_ring;
    h_ring_k_q_ = h_k_q;
    h_ring_v_q_ = h_v_q;
    h_ring_k_scale_ = h_k_scale;
    h_ring_v_scale_ = h_v_scale;
}

bool KvSsdTier::flush_committed(int64_t new_committed_blocks, bool cache_in_ram, bool force) {
    if (!ready_ || dev_.write_ring.ring_blocks <= 0 || !h_ring_k_q_) return false;
    const int64_t old_c = (int64_t) h_ring_->committed_blocks;
    const int64_t target = std::min(new_committed_blocks, dev_.n_blocks);
    if (target <= old_c) return true;

    // Optimization A (batched decode flush): keep up to 16 committed blocks (64 tokens = 64 KiB) in the
    // pinned write-ring so decode never issues tiny 4 KiB writes every 4 tokens (eliminates 4 KiB SSD WAF).
    constexpr int64_t kDecodeFlushMinBlocks = 16;
    const int64_t count = target - old_c;
    if (!force && count < kDecodeFlushMinBlocks) return true;

    // Wait for any background promotion before modifying ram_table
    while (h_ring_->promote_seq < h_ring_->gpu_seq && h_ring_->abort == 0) {
        basalt::platform::cpu_relax();
    }

    const int64_t rb = dev_.write_ring.ring_blocks;

    // Optimization B (Lazy Spill-Over): when cache_in_ram=true (decode path), insert blocks directly into
    // RAM L2 marked dirty=1 — 0 bytes written to SSD unless/until evicted from RAM L2!
    if (cache_in_ram) {
        for (int64_t b = old_c; b < target; ++b) {
            const int64_t wr = b % rb;
            std::memcpy(h_ram_k_scale_ + b * 32, h_ring_k_scale_ + wr * 32, kKvSsdScaleBytes);
            std::memcpy(h_ram_v_scale_ + b * 32, h_ring_v_scale_ + wr * 32, kKvSsdScaleBytes);
            int32_t rsl = h_ram_table_[b];
            if (rsl < 0) rsl = alloc_ram_slot_and_evict((int32_t) b, /*dirty=*/true);
            uint8_t* dst = h_ram_codes_ + (size_t) rsl * kKvSsdCodeBytes;
            std::memcpy(dst, h_ring_k_q_ + wr * kKvSsdHalfBytes, kKvSsdHalfBytes);
            std::memcpy(dst + kKvSsdHalfBytes, h_ring_v_q_ + wr * kKvSsdHalfBytes, kKvSsdHalfBytes);
            std::atomic_thread_fence(std::memory_order_release);
            h_ram_table_[b] = rsl;
        }
        std::atomic_thread_fence(std::memory_order_release);
        h_ring_->committed_blocks = (int32_t) target;
        return true;
    }

    // Bulk sequential SSD write (prefill chunks: 4 MiB aligned chunks, WAF ~1.15x)
    const size_t chunk_cap = (size_t) std::min<int64_t>(count, 1024);
    uint8_t* tmp = static_cast<uint8_t*>(alloc_aligned_4k(chunk_cap * kKvSsdCodeBytes));
    if (!tmp) return false;
    int64_t pos = old_c;
    while (pos < target) {
        const int64_t n = std::min<int64_t>(target - pos, (int64_t) chunk_cap);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t b = pos + i;
            const int64_t wr = b % rb;
            std::memcpy(h_ram_k_scale_ + b * 32, h_ring_k_scale_ + wr * 32, kKvSsdScaleBytes);
            std::memcpy(h_ram_v_scale_ + b * 32, h_ring_v_scale_ + wr * 32, kKvSsdScaleBytes);
            uint8_t* dst = tmp + (size_t) i * kKvSsdCodeBytes;
            std::memcpy(dst, h_ring_k_q_ + wr * kKvSsdHalfBytes, kKvSsdHalfBytes);
            std::memcpy(dst + kKvSsdHalfBytes, h_ring_v_q_ + wr * kKvSsdHalfBytes, kKvSsdHalfBytes);
        }
        if (!store_.write_blocks((uint64_t) pos, tmp, (uint64_t) n)) {
            free_aligned_4k(tmp);
            return false;
        }
        pos += n;
    }
    free_aligned_4k(tmp);
    std::atomic_thread_fence(std::memory_order_release);
    h_ring_->committed_blocks = (int32_t) target;
    return true;
}

bool KvSsdTier::stage_to_device(const KvHostPools& stage, int64_t n_blocks, void* stream) const {
    if (!ready_ || n_blocks <= 0) return true;
    const cudaStream_t cs = (cudaStream_t) stream;
    const int64_t committed = std::min<int64_t>(n_blocks, (int64_t) h_ring_->committed_blocks);

    // 1. Upload scales for committed blocks directly from pinned RAM (always resident)
    if (committed > 0) {
        if (cudaMemcpyAsync(stage.k_scale, h_ram_k_scale_, (size_t) committed * kKvSsdScaleBytes,
                            cudaMemcpyHostToDevice, cs) != cudaSuccess ||
            cudaMemcpyAsync(stage.v_scale, h_ram_v_scale_, (size_t) committed * kKvSsdScaleBytes,
                            cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            return false;
        }
        // Stream K+V codes in 1024-block (4 MiB) chunks: read RAM-L2 hits (incl. lazy dirty blocks) from RAM,
        // and read evicted blocks from SSD.
        constexpr int64_t kChunk = 1024;
        uint8_t* tmp_packed = static_cast<uint8_t*>(alloc_aligned_4k((size_t) kChunk * kKvSsdCodeBytes));
        std::vector<uint8_t> tmp_k((size_t) kChunk * kKvSsdHalfBytes), tmp_v((size_t) kChunk * kKvSsdHalfBytes);
        if (!tmp_packed) return false;
        for (int64_t b0 = 0; b0 < committed; b0 += kChunk) {
            const int64_t nb = std::min<int64_t>(kChunk, committed - b0);
            // Check if any block in [b0, b0+nb) is on SSD (ram_table == -1)
            bool any_ssd = false;
            for (int64_t i = 0; i < nb; ++i) {
                if (h_ram_table_[b0 + i] < 0) { any_ssd = true; break; }
            }
            if (any_ssd) {
                basalt::platform::KvSsdStore::ReadReq req{(uint64_t) b0, tmp_packed, (uint32_t) nb};
                if (!const_cast<basalt::platform::KvSsdStore&>(store_).read_blocks_batch(&req, 1)) {
                    free_aligned_4k(tmp_packed);
                    return false;
                }
            }
            for (int64_t i = 0; i < nb; ++i) {
                const int32_t rsl = h_ram_table_[b0 + i];
                const uint8_t* src = (rsl >= 0) ? (h_ram_codes_ + (size_t) rsl * kKvSsdCodeBytes)
                                                : (tmp_packed + (size_t) i * kKvSsdCodeBytes);
                std::memcpy(tmp_k.data() + (size_t) i * kKvSsdHalfBytes, src, kKvSsdHalfBytes);
                std::memcpy(tmp_v.data() + (size_t) i * kKvSsdHalfBytes, src + kKvSsdHalfBytes, kKvSsdHalfBytes);
            }
            if (cudaMemcpyAsync(reinterpret_cast<uint8_t*>(stage.k_q) + (size_t) b0 * kKvSsdHalfBytes,
                                tmp_k.data(), (size_t) nb * kKvSsdHalfBytes, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
                cudaMemcpyAsync(reinterpret_cast<uint8_t*>(stage.v_q) + (size_t) b0 * kKvSsdHalfBytes,
                                tmp_v.data(), (size_t) nb * kKvSsdHalfBytes, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
                cudaStreamSynchronize(cs) != cudaSuccess) {
                free_aligned_4k(tmp_packed);
                return false;
            }
        }
        free_aligned_4k(tmp_packed);
    }

    // 2. Any remaining uncommitted tail blocks [committed .. n_blocks) come from write_ring
    const int64_t rb = dev_.write_ring.ring_blocks;
    for (int64_t b = committed; b < n_blocks; ++b) {
        const int64_t wr = b % rb;
        if (cudaMemcpyAsync(reinterpret_cast<uint8_t*>(stage.k_q) + (size_t) b * kKvSsdHalfBytes,
                            h_ring_k_q_ + (size_t) wr * kKvSsdHalfBytes, kKvSsdHalfBytes, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
            cudaMemcpyAsync(reinterpret_cast<uint8_t*>(stage.v_q) + (size_t) b * kKvSsdHalfBytes,
                            h_ring_v_q_ + (size_t) wr * kKvSsdHalfBytes, kKvSsdHalfBytes, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
            cudaMemcpyAsync(stage.k_scale + (size_t) b * 32, h_ring_k_scale_ + (size_t) wr * 32,
                            kKvSsdScaleBytes, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
            cudaMemcpyAsync(stage.v_scale + (size_t) b * 32, h_ring_v_scale_ + (size_t) wr * 32,
                            kKvSsdScaleBytes, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            return false;
        }
    }
    return true;
}

KvSsdCounters KvSsdTier::counters() const {
    KvSsdCounters c{};
    if (!h_ring_) return c;
    c.ram_hits = h_ring_->total_ram_hits;
    c.ssd_misses = h_ring_->total_ssd_misses;
    c.ssd_calls = h_ring_->total_ssd_calls;
    c.ssd_io_errors = io_errors_.load(std::memory_order_acquire);
    c.using_ioring = store_.using_ioring();
    c.ioring_registered = store_.ioring_registered();
    return c;
}

bool KvSsdTier::poll_promote() {
    if (!h_ring_ || pending_promote_seq_ == 0) return false;
    if (h_ring_->abort != 0) {
        pending_promote_seq_ = 0;
        pending_promote_count_ = 0;
        return true;
    }
    if (h_ring_->ack_seq < pending_promote_seq_) return false;

    std::atomic_thread_fence(std::memory_order_acquire);
    for (uint32_t i = 0; i < pending_promote_count_; ++i) {
        const int32_t b = h_req_blocks_[i];
        if (b < 0 || b >= dev_.n_blocks) continue;
        if (h_ram_table_[b] >= 0) continue;
        const int32_t rsl = alloc_ram_slot_and_evict(b);
        std::memcpy(h_ram_codes_ + (size_t) rsl * kKvSsdCodeBytes,
                    h_staging_codes_ + (size_t) i * kKvSsdCodeBytes,
                    kKvSsdCodeBytes);
        std::atomic_thread_fence(std::memory_order_release);
        h_ram_table_[b] = rsl;
    }
    std::atomic_thread_fence(std::memory_order_release);
    h_ring_->promote_seq = pending_promote_seq_;
    pending_promote_seq_ = 0;
    pending_promote_count_ = 0;
    return true;
}

bool KvSsdTier::submit_pending_read() {
    if (!h_ring_ || pending_promote_seq_ != 0) return false;
    const uint32_t cur_seq = h_ring_->req_seq;
    if (cur_seq == worker_last_seq_) return false;

    std::atomic_thread_fence(std::memory_order_acquire);
    const uint32_t n_req = h_ring_->req_count;

    // GPU warps append SSD misses via atomicAdd in arbitrary order, scrambling contiguous QSA block runs.
    // Sort (block_id, vram_slot) pairs by block_id so adjacent blocks coalesce into multi-block NVMe reads
    // (up to 64 KiB) while preserving the 1:1 mapping for ssd_copy_staging_kernel and poll_promote().
    if (n_req > 1) {
        thread_local std::vector<std::pair<int32_t, int32_t>> sort_buf;
        sort_buf.resize(n_req);
        for (uint32_t i = 0; i < n_req; ++i) {
            sort_buf[i] = {h_req_blocks_[i], h_req_vram_slots_[i]};
        }
        std::sort(sort_buf.begin(), sort_buf.end(),
                  [](const std::pair<int32_t, int32_t>& a, const std::pair<int32_t, int32_t>& b) {
                      return a.first < b.first;
                  });
        for (uint32_t i = 0; i < n_req; ++i) {
            h_req_blocks_[i] = sort_buf[i].first;
            h_req_vram_slots_[i] = sort_buf[i].second;
        }
    }

    // Coalesce contiguous block runs (e.g. blocks b, b+1, b+2...) into larger NVMe reads (up to 64 KiB)
    // because staging_codes[i..i+run-1] are already contiguous in memory.
    worker_reqs_.clear();
    for (uint32_t i = 0; i < n_req; ) {
        const uint64_t start_blk = (uint64_t) h_req_blocks_[i];
        uint8_t* dst = h_staging_codes_ + (size_t) i * kKvSsdCodeBytes;
        uint32_t run = 1;
        while (i + run < n_req &&
               (uint64_t) h_req_blocks_[i + run] == start_blk + run &&
               run < 16u) {
            ++run;
        }
        worker_reqs_.push_back({start_blk, dst, run});
        i += run;
    }
    worker_nvme_reqs_ += worker_reqs_.size();

    inflight_seq_ = cur_seq;
    inflight_count_ = n_req;
    inflight_submit_ok_ = store_.submit_read_batch(worker_reqs_.data(), worker_reqs_.size());
    return true;
}

void KvSsdTier::finish_pending_read() {
    const bool ok = inflight_submit_ok_ && store_.wait_read_batch();
    if (!ok) {
        io_errors_.fetch_add(1, std::memory_order_relaxed);
        h_ring_->abort = 1;
        std::atomic_thread_fence(std::memory_order_release);
        worker_last_seq_ = inflight_seq_;
        return;
    }
    // Wake GPU immediately (zero extra latency!) and defer RAM L2 promotion until ack_seq arrives.
    std::atomic_thread_fence(std::memory_order_release);
    h_ring_->done_seq = inflight_seq_;
    worker_last_seq_ = inflight_seq_;
    pending_promote_seq_ = inflight_seq_;
    pending_promote_count_ = inflight_count_;
}

void kv_ssd_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvSsdTierDev& tier,
                    const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap,
                    const QsaShapes& s, void* stream) {
    if (n_q <= 0) return;
    if (m.n_slots < kKvStreamMinSlots) {
        basalt::log::error("basalt", "kv_ssd_resolve: %lld slots < min (%lld)",
                           (long long) m.n_slots, (long long) kKvStreamMinSlots);
        std::exit(1);
    }
    const cudaStream_t cs = (cudaStream_t) stream;
    ssd_resolve_and_ring_kernel<<<1, RT, 0, cs>>>(m, tier, ids, steps, (int) n_q, (int) cap, (int) s.page_size);
    check_cuda("ssd_resolve_and_ring");
    ssd_copy_ram_and_scales_kernel<<<96, 128, 0, cs>>>(m, slots, tier);
    check_cuda("ssd_copy_ram_and_scales");
    ssd_wait_kernel<<<1, 1, 0, cs>>>(tier);
    check_cuda("ssd_wait");
    ssd_copy_staging_kernel<<<96, 128, 0, cs>>>(slots, tier);
    check_cuda("ssd_copy_staging");
    ssd_ack_kernel<<<1, 1, 0, cs>>>(tier);
    check_cuda("ssd_ack");
}

void kv_ssd_resolve_seg(const QsaSegTable& t, const int32_t* ids, const int32_t* steps, int64_t cap,
                        const QsaShapes& s, void* stream) {
    if (t.n_seg <= 0) return;
    const cudaStream_t cs = (cudaStream_t) stream;
    const unsigned nseg = (unsigned) t.n_seg;
    // Scale X grid inversely with active segment count so 1-slot keeps full 96 blocks (4090/5090 friendly)
    // while 6-slot avoids launching 576 mostly-idle blocks per QSA layer.
    const unsigned gx = std::max<unsigned>(16u, std::min<unsigned>(96u, 96u / std::max<unsigned>(1u, nseg)));
    ssd_resolve_seg_kernel<<<nseg, RT, 0, cs>>>(t, ids, steps, (int) cap, (int) s.page_size);
    check_cuda("ssd_resolve_seg");
    ssd_copy_ram_and_scales_seg_kernel<<<dim3(gx, nseg), 128, 0, cs>>>(t);
    check_cuda("ssd_copy_ram_and_scales_seg");
    ssd_wait_seg_kernel<<<nseg, 1, 0, cs>>>(t);
    check_cuda("ssd_wait_seg");
    ssd_copy_staging_seg_kernel<<<dim3(gx, nseg), 128, 0, cs>>>(t);
    check_cuda("ssd_copy_staging_seg");
    ssd_ack_seg_kernel<<<nseg, 1, 0, cs>>>(t);
    check_cuda("ssd_ack_seg");
}

// Process-wide shared RAM L2 pool across all QSA layers (MFlashKV §6.1-6.2):
// retrieval-heavy layers naturally claim more RAM L2 slots while local/sliding-window layers use fewer.
class KvSsdSharedRamPool {
public:
    static KvSsdSharedRamPool& get() {
        static KvSsdSharedRamPool p;
        return p;
    }

    bool acquire(int64_t total_slots, uint8_t*& h_out, uint8_t*& d_out, int64_t& actual_slots) {
        std::lock_guard<std::mutex> lk(mu_);
        if (ref_count_ == 0) {
            const int64_t want = std::max<int64_t>(1024, total_slots);
            if (!alloc_mapped_4k<uint8_t>((size_t) want * kKvSsdCodeBytes, h_codes_, d_codes_)) {
                return false;
            }
            n_slots_ = want;
            slot_owner_.assign((size_t) want, nullptr);
            slot_block_.assign((size_t) want, -1);
            slot_ref_.assign((size_t) want, 0);
            slot_dirty_.assign((size_t) want, 0);
            hand_ = 0;
        }
        ++ref_count_;
        h_out = h_codes_;
        d_out = d_codes_;
        actual_slots = n_slots_;
        return true;
    }

    void release_owner(KvSsdTier* owner) {
        std::lock_guard<std::mutex> lk(mu_);
        for (int64_t i = 0; i < n_slots_; ++i) {
            if (slot_owner_[(size_t) i] == owner) {
                slot_owner_[(size_t) i] = nullptr;
                slot_block_[(size_t) i] = -1;
                slot_ref_[(size_t) i] = 0;
                slot_dirty_[(size_t) i] = 0;
            }
        }
        if (ref_count_ > 0 && --ref_count_ == 0) {
            free_mapped_4k(h_codes_, d_codes_);
            n_slots_ = 0;
            slot_owner_.clear();
            slot_block_.clear();
            slot_ref_.clear();
            slot_dirty_.clear();
            hand_ = 0;
        }
    }

    void clear_owner(KvSsdTier* owner) {
        std::lock_guard<std::mutex> lk(mu_);
        for (int64_t i = 0; i < n_slots_; ++i) {
            if (slot_owner_[(size_t) i] == owner) {
                slot_owner_[(size_t) i] = nullptr;
                slot_block_[(size_t) i] = -1;
                slot_ref_[(size_t) i] = 0;
                slot_dirty_[(size_t) i] = 0;
            }
        }
    }

    int32_t alloc_slot_and_evict(KvSsdTier* owner, int32_t new_block, bool dirty) {
        std::lock_guard<std::mutex> lk(mu_);
        const int64_t n = n_slots_;
        for (;;) {
            const int64_t idx = hand_;
            hand_ = (hand_ + 1) % n;
            if (slot_owner_[(size_t) idx] == nullptr || slot_block_[(size_t) idx] < 0) {
                slot_owner_[(size_t) idx] = owner;
                slot_block_[(size_t) idx] = new_block;
                slot_ref_[(size_t) idx] = 1;
                slot_dirty_[(size_t) idx] = dirty ? 1 : 0;
                return (int32_t) idx;
            }
            if (slot_ref_[(size_t) idx] == 0) {
                KvSsdTier* prev = slot_owner_[(size_t) idx];
                const int32_t old = slot_block_[(size_t) idx];
                const bool was_dirty = slot_dirty_[(size_t) idx] != 0;
                if (prev != nullptr && old >= 0) prev->on_shared_evict(old, (int32_t) idx, was_dirty);
                slot_owner_[(size_t) idx] = owner;
                slot_block_[(size_t) idx] = new_block;
                slot_ref_[(size_t) idx] = 1;
                slot_dirty_[(size_t) idx] = dirty ? 1 : 0;
                return (int32_t) idx;
            }
            slot_ref_[(size_t) idx] = 0;
        }
    }

    ~KvSsdSharedRamPool() {
        free_mapped_4k(h_codes_, d_codes_);
    }

private:
    std::mutex mu_;
    int ref_count_ = 0;
    int64_t n_slots_ = 0;
    uint8_t* h_codes_ = nullptr;
    uint8_t* d_codes_ = nullptr;
    std::vector<KvSsdTier*> slot_owner_;
    std::vector<int32_t> slot_block_;
    std::vector<uint8_t> slot_ref_;
    std::vector<uint8_t> slot_dirty_;
    int64_t hand_ = 0;
};

// Single shared CPU I/O worker thread for all active KvSsdTier instances (QSA layers run sequentially,
// so 1 thread services all layers without stealing CPU cores from the expert pool).
class KvSsdSharedWorker {
public:
    static KvSsdSharedWorker& get() {
        static KvSsdSharedWorker w;
        return w;
    }

    void add(KvSsdTier* t) {
        std::lock_guard<std::mutex> lk(mu_);
        tiers_.push_back(t);
        if (!running_) {
            stop_.store(false, std::memory_order_release);
            running_ = true;
            th_ = std::thread(&KvSsdSharedWorker::loop, this);
        }
    }

    void remove(KvSsdTier* t) {
        std::thread to_join;
        {
            std::lock_guard<std::mutex> lk(mu_);
            tiers_.erase(std::remove(tiers_.begin(), tiers_.end(), t), tiers_.end());
            if (tiers_.empty() && running_) {
                stop_.store(true, std::memory_order_release);
                running_ = false;
                to_join = std::move(th_);
            }
        }
        if (to_join.joinable()) to_join.join();
    }

    ~KvSsdSharedWorker() {
        stop_.store(true, std::memory_order_release);
        if (th_.joinable()) th_.join();
    }

private:
    void loop() {
        int idle_spins = 0;
        std::vector<KvSsdTier*> inflight;
        inflight.reserve(64);
        while (!stop_.load(std::memory_order_acquire)) {
            bool did_work = false;
            inflight.clear();
            {
                std::lock_guard<std::mutex> lk(mu_);
                for (KvSsdTier* t : tiers_) {
                    if (t->poll_promote()) did_work = true;
                    if (t->submit_pending_read()) {
                        inflight.push_back(t);
                        did_work = true;
                    }
                }
                for (KvSsdTier* t : inflight) {
                    t->finish_pending_read();
                }
            }
            if (did_work) {
                idle_spins = 0;
            } else {
                ++idle_spins;
                if (idle_spins < 4000) {
                    basalt::platform::cpu_relax();
                } else {
                    std::this_thread::yield();
                }
            }
        }
    }

    std::mutex mu_;
    std::vector<KvSsdTier*> tiers_;
    std::atomic<bool> stop_{false};
    bool running_ = false;
    std::thread th_;
};

}  // namespace basalt::kernels
