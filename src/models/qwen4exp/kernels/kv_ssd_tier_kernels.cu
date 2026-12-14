// src/models/qwen4exp/kernels/kv_ssd_tier_kernels.cu - the 3-tier KV resolver's device kernels:
// VRAM CLOCK resolve + RAM L2/SSD partition, the RAM->VRAM and staging copies, the worker wait and
// the ack, each with a multi-slot segment variant. Host helpers and RT come from the detail header.
#include "kv_ssd_tier_detail.hpp"
#include "kv_ssd_tier_kernels.cuh"
#include <cuda_runtime.h>

namespace basalt::kernels {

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
    const int miss_cap = (int) (tier.max_miss < m.n_slots ? tier.max_miss : m.n_slots);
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
                if (idx < miss_cap) m.miss_block[idx] = b;
                else m.page_table[b] = -1;
            }
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);
    __syncthreads();

    // Phase B: CLOCK victim selection in VRAM
    const int raw_need = s_nmiss, n = (int) m.n_slots;
    const int need = raw_need < miss_cap ? raw_need : miss_cap;
    int hand = m.ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += RT) {
        const int j = (int) (((long long) hand + threadIdx.x) % n);
        const bool mine = m.slot_stamp[j] == epoch;
        const bool cand = !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
        int total = 0;
        const int rank = kv_ssd_block_scan(cand ? 1 : 0, warp_sums, total);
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
            // Signal CPU eviction before any thread reads tier.ram_table[b] (Dekker pair with alloc_slot_and_evict).
            tier.ring->ram_busy = 1u;
            __threadfence_system();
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
            const int rsl = ((const volatile int32_t*) tier.ram_table)[b];
            if (rsl >= 0) {
                const int hi = atomicAdd(&s_ram_hits, 1);
                tier.ram_hit_blocks[hi] = b;
                tier.ram_hit_rslots[hi] = rsl;
                tier.ram_hit_vslots[hi] = vsl;
                // Perf P4: mark the RAM L2 slot's CLOCK ref bit so the CPU eviction scan sees the GPU-side hit.
                if (tier.ram_slot_ref != nullptr) tier.ram_slot_ref[rsl] = 1;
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
        if (need > 0 && s_ram_hits == 0) {
            tier.ring->ram_busy = 0u;
            __threadfence_system();
        }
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

// The VRAM page a block's K or V codes go to: INT8 k_q/v_q, NVFP4 k_q4/v_q4 (`half_bytes` per page either way).
__device__ __forceinline__ uint4* ssd_vram_half(const QsaAttnPools& slots, const KvSsdTierDev& tier, bool v,
                                                long long vsl) {
    uint8_t* base = tier.has_scales
        ? reinterpret_cast<uint8_t*>(const_cast<int8_t*>(v ? slots.v_q : slots.k_q))
        : const_cast<uint8_t*>(v ? slots.v_q4 : slots.k_q4);
    return reinterpret_cast<uint4*>(base + vsl * (long long) tier.half_bytes);
}

__device__ void ssd_copy_ram_and_scales_body(const KvStreamMap& m, const QsaAttnPools& slots, const KvSsdTierDev& tier,
                                             int blk, int nblk) {
    const int total_misses = m.ctl[2];
    if (total_misses == 0) return;  // VRAM-only fast path: zero PCIe reads!
    const int32_t committed = tier.dev_ctl[3];
    // Part A (INT8 only): scales for every VRAM miss (write-ring, RAM L2 hits, and SSD misses alike) - 64 B K + 64 B V
    // per block. NVFP4 carries its E4M3 scales inside the codes.
    if (tier.has_scales) {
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
    }

    // Part B: K+V codes for RAM L2 hits and live write-ring hits (`half_bytes` each: INT8 128, NVFP4 72 x uint4)
    const long long half = tier.half_bytes;
    const int n_hits = tier.dev_ctl[0];
    for (int k = blk; k < n_hits; k += nblk) {
        const int raw_rsl = tier.ram_hit_rslots[k];
        const long long vsl = tier.ram_hit_vslots[k];
        const uint4* k_src = nullptr;
        const uint4* v_src = nullptr;
        if ((raw_rsl & 0x40000000) != 0) {
            const long long wr_slot = (long long) (raw_rsl & 0x3FFFFFFF);
            const uint8_t* wk = tier.has_scales ? reinterpret_cast<const uint8_t*>(tier.write_ring.k_q) : tier.write_ring.k_q4;
            const uint8_t* wv = tier.has_scales ? reinterpret_cast<const uint8_t*>(tier.write_ring.v_q) : tier.write_ring.v_q4;
            k_src = reinterpret_cast<const uint4*>(wk + wr_slot * half);
            v_src = reinterpret_cast<const uint4*>(wv + wr_slot * half);
        } else {
            const uint8_t* base = tier.ram_codes + (long long) raw_rsl * tier.code_bytes;
            k_src = reinterpret_cast<const uint4*>(base);
            v_src = reinterpret_cast<const uint4*>(base + half);
        }
        uint4* k_dst = ssd_vram_half(slots, tier, false, vsl);
        uint4* v_dst = ssd_vram_half(slots, tier, true, vsl);
        for (int i = threadIdx.x; i < (int) (half / 16); i += blockDim.x) {
            k_dst[i] = k_src[i];
            v_dst[i] = v_src[i];
        }
    }
}

__global__ void ssd_copy_ram_and_scales_kernel(KvStreamMap m, QsaAttnPools slots, KvSsdTierDev tier) {
    ssd_copy_ram_and_scales_body(m, slots, tier, blockIdx.x, gridDim.x);
}

// 3. Release RAM L2 eviction lock after ssd_copy_ram_and_scales_kernel finishes, then wait for CPU IoRing worker if needed.
__global__ void ssd_wait_kernel(KvSsdTierDev tier) {
    if (tier.dev_ctl[0] > 0) {
        __threadfence_system();
        tier.ring->ram_busy = 0u;
        __threadfence_system();
    }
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
    const long long half = tier.half_bytes;
    for (int k = blk; k < n_ssd; k += nblk) {
        const long long vsl = tier.req_vram_slots[k];
        const uint8_t* base = tier.staging_codes + (long long) k * kKvSsdDiskBytes;
        const uint4* k_src = reinterpret_cast<const uint4*>(base);
        const uint4* v_src = reinterpret_cast<const uint4*>(base + half);
        uint4* k_dst = ssd_vram_half(slots, tier, false, vsl);
        uint4* v_dst = ssd_vram_half(slots, tier, true, vsl);
        for (int i = threadIdx.x; i < (int) (half / 16); i += blockDim.x) {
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
    if (sl.ssd_tier.ring == nullptr) return;
    if (sl.ssd_tier.dev_ctl[0] > 0) {
        __threadfence_system();
        sl.ssd_tier.ring->ram_busy = 0u;
        __threadfence_system();
    }
    if (sl.ssd_tier.dev_ctl[1] == 0) return;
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

}  // namespace basalt::kernels
