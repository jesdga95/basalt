// src/models/qwen4exp/kernels/kv_ssd_tier_io.cu - 3-tier KV host I/O: the write-ring put/flush paths, the
// staging read-back, and the per-part / split host readers. Lifecycle and drain live in kv_ssd_tier.cu.
#include "basalt/models/qwen4exp/kernels/kv_ssd_tier.hpp"
#include "kv_ssd_tier_detail.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/direct_file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cassert>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::kernels {


bool KvSsdTier::put_block_host(int64_t block_id, const uint8_t* k_codes, const uint8_t* v_codes,
                               const uint16_t* k_scale, const uint16_t* v_scale, bool cache_in_ram) {
    if (!ready_ || block_id < 0 || block_id >= dev_.n_blocks) return false;
    // Ordering dependency: this put assumes block_id has NO live pending eviction write -- a stale
    // bounce entry would serve the old bytes on a later RAM-miss read, and an in-flight drain's copy could land
    // the old bytes over this write. Guaranteed today because the only paths that put arbitrary block ids
    // (conversation restore/copy) call reset() first, which drains + clears the pending list under drain_busy_.
    // Do not add a put path that skips reset() without invalidating the pending entry for block_id here.
    assert(!find_pending(block_id, nullptr, 0) && "put_block_host on a block with a live pending eviction write");
    const uint32_t half = layout_.half_bytes;
    if (layout_.has_scales) {
        if (!k_scale || !v_scale) return false;
        std::memcpy(h_ram_k_scale_ + block_id * 32, k_scale, kKvSsdScaleBytes);
        std::memcpy(h_ram_v_scale_ + block_id * 32, v_scale, kKvSsdScaleBytes);
    }
    std::memcpy(h_write_scratch_, k_codes, half);
    std::memcpy(h_write_scratch_ + half, v_codes, half);   // the padding past `cb` stays zero
    if (!store_.write_blocks((uint64_t) block_id, h_write_scratch_, 1)) {
        return false;
    }
    if (cache_in_ram) {
        if (use_shared_ram_) {
            KvSsdSharedRamPool::get().put_slot_packed(this, &h_ram_table_[block_id], (int32_t) block_id,
                                                      h_write_scratch_, /*dirty=*/false, /*overwrite_existing=*/true);
        } else {
            ram_slot_put_packed_private((int32_t) block_id, h_write_scratch_, /*dirty=*/false,
                                        /*overwrite_existing=*/true);
        }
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
    // Same ordering dependency as put_block_host: callers must reset() first (drain + clear under
    // drain_busy_); a live pending entry here would serve stale bounce bytes and let an in-flight drain land old
    // bytes over this write. Restore/copy both reset before bulk-putting.
    for (int64_t b = first_block; b < first_block + n; ++b)
        assert(!find_pending(b, nullptr, 0) && "put_blocks_bulk_host over a block with a live pending eviction write");
    if (layout_.has_scales) {
        if (!k_scales || !v_scales) return false;
        std::memcpy(h_ram_k_scale_ + first_block * 32, k_scales, (size_t) n * kKvSsdScaleBytes);
        std::memcpy(h_ram_v_scale_ + first_block * 32, v_scales, (size_t) n * kKvSsdScaleBytes);
    }
    if (!store_.write_blocks((uint64_t) first_block, packed_codes_aligned, (uint64_t) n)) return false;
    if (first_block + n > h_ring_->committed_blocks) {
        std::atomic_thread_fence(std::memory_order_release);
        h_ring_->committed_blocks = (int32_t) (first_block + n);
    }
    return true;
}

void KvSsdTier::clear_ram_cache() {
    if (!ready_) return;
    if (use_shared_ram_) {
        KvSsdSharedRamPool::get().clear_owner(this, h_ram_table_, dev_.n_blocks);
    } else {
        std::lock_guard<std::mutex> lk(ram_l2_mu_);
        std::fill_n(h_ram_table_, (size_t) dev_.n_blocks, -1);
        std::fill(ram_slot_block_.begin(), ram_slot_block_.end(), -1);
        std::fill_n(h_ram_slot_ref_, (size_t) dev_.n_ram_slots, (uint8_t) 0);
        std::fill(ram_slot_dirty_.begin(), ram_slot_dirty_.end(), (uint8_t) 0);
        ram_clock_hand_ = 0;
    }
}

bool KvSsdTier::warm_blocks_host(const int32_t* block_ids, size_t count) {
    if (!ready_ || count == 0 || !block_ids) return true;
    const int64_t committed = (int64_t) h_ring_->committed_blocks;
    const uint32_t cb = layout_.code_bytes();
    std::vector<int32_t> to_load;
    to_load.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const int32_t b = block_ids[i];
        if (b < 0 || b >= committed) continue;
        if (h_ram_table_[b] >= 0) continue;
        to_load.push_back(b);
    }
    if (to_load.empty()) return true;

    // Read in bounded chunks into a 4 KiB-aligned staging buffer BEFORE allocating/publishing RAM L2 slots.
    // This eliminates slot-eviction aliasing when to_load.size() exceeds cache capacity or another tier evicts mid-batch.
    const size_t kWarmChunk = std::min<size_t>(256, std::max<size_t>(1, (size_t) (dev_.n_ram_slots / 2)));
    uint8_t* chunk_buf = read_scratch_4k(kWarmChunk * kKvSsdDiskBytes);
    if (!chunk_buf) return false;

    std::vector<uint8_t> resolved;
    std::vector<basalt::platform::KvSsdStore::ReadReq> reqs;
    for (size_t c0 = 0; c0 < to_load.size(); c0 += kWarmChunk) {
        const size_t cn = std::min<size_t>(kWarmChunk, to_load.size() - c0);
        resolved.assign(cn, 0);
        reqs.clear();
        for (size_t i = 0; i < cn; ++i) {
            const int32_t b = to_load[c0 + i];
            if (h_ram_table_[b] >= 0) {
                resolved[i] = 1;
                continue;
            }
            if (find_pending(b, chunk_buf + i * kKvSsdDiskBytes, cb)) {
                resolved[i] = 2;
            }
        }
        for (size_t i = 0; i < cn;) {
            if (resolved[i] != 0) {
                ++i;
                continue;
            }
            const size_t start = i;
            const int32_t start_blk = to_load[c0 + i];
            ++i;
            while (i < cn && resolved[i] == 0 && to_load[c0 + i] == start_blk + (int32_t) (i - start) &&
                   (i - start) < 16u) {
                ++i;
            }
            reqs.push_back({(uint64_t) start_blk, chunk_buf + start * kKvSsdDiskBytes, (uint32_t) (i - start)});
        }
        if (!reqs.empty() && !store_.read_blocks_batch(reqs.data(), (uint32_t) reqs.size())) {
            return false;
        }
        for (size_t i = 0; i < cn; ++i) {
            if (resolved[i] == 1) continue;
            const int32_t b = to_load[c0 + i];
            const uint8_t* src = chunk_buf + i * kKvSsdDiskBytes;
            if (use_shared_ram_) {
                KvSsdSharedRamPool::get().put_slot_packed(this, &h_ram_table_[b], b, src,
                                                          /*dirty=*/false, /*overwrite_existing=*/false);
            } else {
                ram_slot_put_packed_private(b, src, /*dirty=*/false, /*overwrite_existing=*/false);
            }
        }
    }
    return true;
}

void KvSsdTier::reset() {
    if (!ready_) return;
    // Perf O2: the worker now waits on submitted reads outside sh.mu, so wait for that wait to finish before
    // touching tier state -- otherwise a read in flight when reset() ran would promote stale staging bytes.
    while (read_inflight_.load(std::memory_order_acquire)) {
        basalt::platform::cpu_relax();
    }
    // Wait outside shard mu so worker poll_promote() can complete cleanly if a GPU read is finishing.
    while (h_ring_->promote_seq < h_ring_->gpu_seq && h_ring_->abort == 0) {
        basalt::platform::cpu_relax();
    }
    std::atomic_thread_fence(std::memory_order_acquire);

    KvSsdSharedWorker::get().with_tier_lock(this, [&] {
        bool exp = false;
        while (!drain_busy_.compare_exchange_strong(exp, true, std::memory_order_acq_rel)) {
            exp = false;
            std::this_thread::yield();
        }
        struct BusyGuard {
            std::atomic<bool>* f;
            ~BusyGuard() { f->store(false, std::memory_order_release); }
        } busy_guard{&drain_busy_};

        if (promote_pending() && h_ring_->abort == 0 && h_ring_->ack_seq >= pending_promote_seq_) {
            poll_promote();
        }
        clear_ram_cache();
        {
            std::lock_guard<std::mutex> lk(pending_mu_);
            pending_map_.clear();
            pending_count_.store(0, std::memory_order_release);
            ++pending_gen_;
        }
        pending_promote_seq_ = 0;
        pending_promote_count_ = 0;
        const uint32_t gseq = h_ring_->gpu_seq;
        worker_last_seq_ = gseq;
        h_ring_->promote_seq = gseq;
        h_ring_->done_seq = gseq;
        if (d_scratch_) cudaMemset(d_scratch_, 0, 4 * sizeof(int32_t));
        h_ring_->committed_blocks = 0;
        h_ring_->ram_busy = 0;
        h_ring_->abort = 0;
        std::atomic_thread_fence(std::memory_order_release);
    });
}

bool KvSsdTier::rewind(int64_t pos_cells, int64_t page_size) {
    if (!ready_) return true;
    if (pos_cells < 0 || page_size <= 0) return false;
    // Perf O2: same as reset() -- wait out any read the worker is still waiting on outside sh.mu.
    while (read_inflight_.load(std::memory_order_acquire)) {
        basalt::platform::cpu_relax();
    }
    while (h_ring_->promote_seq < h_ring_->gpu_seq && h_ring_->abort == 0) {
        basalt::platform::cpu_relax();
    }
    std::atomic_thread_fence(std::memory_order_acquire);

    const int64_t keep_blocks = pos_cells / page_size;
    const int64_t old_c = (int64_t) h_ring_->committed_blocks;
    if (keep_blocks >= old_c) return true;

    // Preserve prefix cells [keep_blocks * page_size .. pos_cells) of a non-aligned tail block before invalidation:
    // the write-ring wrapped long ago, so reload that one block from RAM L2 / pending / SSD back into write_ring.
    if (pos_cells % page_size != 0) {
        const size_t half = layout_.half_bytes;
        const bool scales = layout_.has_scales;
        std::vector<uint8_t> k_buf(half), v_buf(half);
        std::vector<uint16_t> ks_buf(scales ? 32 : 0), vs_buf(scales ? 32 : 0);
        if (!read_blocks_split_host(keep_blocks, 1, k_buf.data(), v_buf.data(),
                                    scales ? ks_buf.data() : nullptr, scales ? vs_buf.data() : nullptr) ||
            !write_ring_put_block_host(keep_blocks, k_buf.data(), v_buf.data(),
                                       scales ? ks_buf.data() : nullptr, scales ? vs_buf.data() : nullptr)) {
            return false;
        }
    }

    KvSsdSharedWorker::get().with_tier_lock(this, [&] {
        bool exp = false;
        while (!drain_busy_.compare_exchange_strong(exp, true, std::memory_order_acq_rel)) {
            exp = false;
            std::this_thread::yield();
        }
        struct BusyGuard {
            std::atomic<bool>* f;
            ~BusyGuard() { f->store(false, std::memory_order_release); }
        } busy_guard{&drain_busy_};

        if (promote_pending() && h_ring_->abort == 0 && h_ring_->ack_seq >= pending_promote_seq_) {
            poll_promote();
        }
        h_ring_->committed_blocks = (int32_t) keep_blocks;
        if (use_shared_ram_) {
            KvSsdSharedRamPool::get().invalidate_from(this, h_ram_table_, dev_.n_blocks, keep_blocks);
        } else {
            std::lock_guard<std::mutex> lk(ram_l2_mu_);
            std::fill(h_ram_table_ + keep_blocks, h_ram_table_ + dev_.n_blocks, -1);
            for (int64_t i = 0; i < dev_.n_ram_slots; ++i) {
                if (ram_slot_block_[(size_t) i] >= keep_blocks) {
                    ram_slot_block_[(size_t) i] = -1;
                    h_ram_slot_ref_[(size_t) i] = 0;
                    ram_slot_dirty_[(size_t) i] = 0;
                }
            }
        }
        {
            std::lock_guard<std::mutex> lk(pending_mu_);
            for (auto it = pending_map_.begin(); it != pending_map_.end();) {
                if (it->first >= keep_blocks) it = pending_map_.erase(it);
                else ++it;
            }
            pending_count_.store(pending_map_.size(), std::memory_order_release);
            ++pending_gen_;
        }
        pending_promote_seq_ = 0;
        pending_promote_count_ = 0;
        const uint32_t gseq = h_ring_->gpu_seq;
        worker_last_seq_ = gseq;
        h_ring_->promote_seq = gseq;
        h_ring_->done_seq = gseq;
        // Defensive reset of sequence/abort state alongside conversation rewind.
        h_ring_->abort = 0;
        std::atomic_thread_fence(std::memory_order_release);
    });
    return true;
}

void KvSsdTier::attach_write_ring(const KvHostPools& dev_ring, const uint8_t* h_k, const uint8_t* h_v,
                                  const uint16_t* h_k_scale, const uint16_t* h_v_scale) {
    dev_.write_ring = dev_ring;
    h_ring_k_q_ = h_k;
    h_ring_v_q_ = h_v;
    h_ring_k_scale_ = h_k_scale;
    h_ring_v_scale_ = h_v_scale;
}

bool KvSsdTier::flush_committed(int64_t new_committed_blocks, bool cache_in_ram, bool force) {
    if (dev_.write_ring.ring_blocks <= 0 || !h_ring_k_q_) return false;
    return flush_committed_from(write_ring_host(), new_committed_blocks, cache_in_ram, force);
}

KvSsdHostRing KvSsdTier::write_ring_host() const {
    KvSsdHostRing r;
    r.k = const_cast<uint8_t*>(h_ring_k_q_);
    r.v = const_cast<uint8_t*>(h_ring_v_q_);
    r.k_scale = const_cast<uint16_t*>(h_ring_k_scale_);
    r.v_scale = const_cast<uint16_t*>(h_ring_v_scale_);
    r.blocks = dev_.write_ring.ring_blocks;
    r.half_bytes = layout_.half_bytes;
    return r;
}

bool kv_ssd_ring_alloc(int64_t blocks, KvSsdLayout layout, KvHostPools& dev, KvSsdHostRing& host, void*& base) {
    dev = KvHostPools{};
    host = KvSsdHostRing{};
    base = nullptr;
    if (blocks <= 0) return false;
    const size_t codes = (size_t) blocks * layout.half_bytes;
    const size_t scales = layout.has_scales ? (size_t) blocks * kKvSsdScaleBytes : 0;
    uint8_t* h = nullptr;
    uint8_t* d = nullptr;
    if (cudaHostAlloc((void**) &h, 2 * codes + 2 * scales, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (cudaHostGetDevicePointer((void**) &d, h, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        cudaFreeHost(h);
        return false;
    }
    host.k = h;
    host.v = h + codes;
    host.blocks = blocks;
    host.half_bytes = layout.half_bytes;
    if (layout.has_scales) {   // INT8: codes, then the fp16 scales apart
        host.k_scale = reinterpret_cast<uint16_t*>(h + 2 * codes);
        host.v_scale = reinterpret_cast<uint16_t*>(h + 2 * codes + scales);
        dev.k_q = reinterpret_cast<int8_t*>(d);
        dev.v_q = reinterpret_cast<int8_t*>(d + codes);
        dev.k_scale = reinterpret_cast<uint16_t*>(d + 2 * codes);
        dev.v_scale = reinterpret_cast<uint16_t*>(d + 2 * codes + scales);
    } else {                   // NVFP4: block_q4_0 slots with their scales inline
        dev.k_q4 = d;
        dev.v_q4 = d + codes;
    }
    dev.ring_blocks = blocks;
    base = h;
    return true;
}

void kv_ssd_ring_free(void* base) {
    if (base != nullptr) cudaFreeHost(base);
}

void kv_ssd_ring_copy_block(const KvSsdHostRing& src, const KvSsdHostRing& dst, int64_t block) {
    const int64_t a = block % src.blocks, b = block % dst.blocks;
    const size_t half = src.half_bytes;
    std::memcpy(dst.k + (size_t) b * half, src.k + (size_t) a * half, half);
    std::memcpy(dst.v + (size_t) b * half, src.v + (size_t) a * half, half);
    if (src.k_scale != nullptr && dst.k_scale != nullptr) {
        std::memcpy(dst.k_scale + (size_t) b * 32, src.k_scale + (size_t) a * 32, kKvSsdScaleBytes);
        std::memcpy(dst.v_scale + (size_t) b * 32, src.v_scale + (size_t) a * 32, kKvSsdScaleBytes);
    }
    std::atomic_thread_fence(std::memory_order_release);
}

bool KvSsdTier::flush_committed_from(const KvSsdHostRing& ring, int64_t new_committed_blocks, bool cache_in_ram,
                                     bool force) {
    const bool scales = layout_.has_scales;
    if (!ready_ || ring.blocks <= 0 || !ring.k || !ring.v || ring.half_bytes != layout_.half_bytes ||
        (scales && (!ring.k_scale || !ring.v_scale)))
        return false;
    const int64_t old_c = (int64_t) h_ring_->committed_blocks;
    const int64_t target = std::min(new_committed_blocks, dev_.n_blocks);
    if (target <= old_c) return true;

    // Optimization A (batched decode flush): keep up to 16 committed blocks (64 tokens) in the pinned write-ring so
    // decode never issues tiny writes every 4 tokens (eliminates small-write SSD WAF).
    constexpr int64_t kDecodeFlushMinBlocks = 16;
    const int64_t count = target - old_c;
    if (!force && count < kDecodeFlushMinBlocks) return true;

    // Wait for any background promotion before modifying ram_table
    while (h_ring_->promote_seq < h_ring_->gpu_seq && h_ring_->abort == 0) {
        basalt::platform::cpu_relax();
    }
    std::atomic_thread_fence(std::memory_order_acquire);

    const int64_t rb = ring.blocks;
    const size_t half = layout_.half_bytes;

    // Optimization B (Lazy Spill-Over): when cache_in_ram=true (decode path), insert blocks directly into
    // RAM L2 marked dirty=1 -- 0 bytes written to SSD unless/until evicted from RAM L2!
    if (cache_in_ram) {
        if (scales) {
            for (int64_t b = old_c; b < target; ++b) {
                const int64_t wr = b % rb;
                std::memcpy(h_ram_k_scale_ + b * 32, ring.k_scale + wr * 32, kKvSsdScaleBytes);
                std::memcpy(h_ram_v_scale_ + b * 32, ring.v_scale + wr * 32, kKvSsdScaleBytes);
            }
        }
        if (use_shared_ram_) {
            // Perf O3: one mu_ hold for the whole run instead of one per block.
            KvSsdSharedRamPool::get().put_slot_split_range(this, h_ram_table_, old_c, target - old_c,
                                                           ring.k, ring.v, rb, half, /*dirty=*/true);
        } else {
            ram_slot_put_split_range_private(old_c, target - old_c, ring.k, ring.v, rb, /*dirty=*/true);
        }
        std::atomic_thread_fence(std::memory_order_release);
        h_ring_->committed_blocks = (int32_t) target;
        return true;
    }

    // Bulk sequential SSD write (prefill chunks: up to 1024 disk slots = 4 MiB, WAF ~1.15x)
    // Perf M2: per-tier member scratch grown on demand to min(count, 1024) disk slots instead of a per-call
    // up-to-4 MiB pinned alloc and free plus memset. One flush runs at a time per tier (the same single-writer
    // assumption the old per-call buffer relied on: two concurrent flushes would interleave committed_blocks).
    const size_t chunk_cap = (size_t) std::min<int64_t>(count, 1024);
    const size_t want = chunk_cap * kKvSsdDiskBytes;
    if (h_flush_scratch_n < want) {
        free_aligned_4k(h_flush_scratch_);
        h_flush_scratch_ = static_cast<uint8_t*>(alloc_aligned_4k(want));
        h_flush_scratch_n = h_flush_scratch_ ? want : 0;
        if (!h_flush_scratch_) return false;
    }
    uint8_t* tmp = h_flush_scratch_;
    std::memset(tmp, 0, want);   // the padding of each disk slot stays zero (stale K/V from a longer flush)
    int64_t pos = old_c;
    while (pos < target) {
        const int64_t n = std::min<int64_t>(target - pos, (int64_t) chunk_cap);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t b = pos + i;
            const int64_t wr = b % rb;
            if (scales) {
                std::memcpy(h_ram_k_scale_ + b * 32, ring.k_scale + wr * 32, kKvSsdScaleBytes);
                std::memcpy(h_ram_v_scale_ + b * 32, ring.v_scale + wr * 32, kKvSsdScaleBytes);
            }
            uint8_t* dst = tmp + (size_t) i * kKvSsdDiskBytes;
            std::memcpy(dst, ring.k + wr * half, half);
            std::memcpy(dst + half, ring.v + wr * half, half);
        }
        if (!store_.write_blocks((uint64_t) pos, tmp, (uint64_t) n)) {
            return false;
        }
        pos += n;
    }
    std::atomic_thread_fence(std::memory_order_release);
    h_ring_->committed_blocks = (int32_t) target;
    return true;
}

bool KvSsdTier::stage_to_device(const KvHostPools& stage, int64_t n_blocks, void* stream) const {
    if (!ready_ || n_blocks <= 0) return true;
    while (h_ring_->promote_seq < h_ring_->gpu_seq && h_ring_->abort == 0) {
        basalt::platform::cpu_relax();
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    const cudaStream_t cs = (cudaStream_t) stream;
    const int64_t committed = std::min<int64_t>(n_blocks, (int64_t) h_ring_->committed_blocks);
    const size_t half = layout_.half_bytes, cb = layout_.code_bytes();
    const bool scales = layout_.has_scales;
    uint8_t* stage_k = scales ? reinterpret_cast<uint8_t*>(stage.k_q) : stage.k_q4;
    uint8_t* stage_v = scales ? reinterpret_cast<uint8_t*>(stage.v_q) : stage.v_q4;
    if (!stage_k || !stage_v || (scales && (!stage.k_scale || !stage.v_scale))) return false;

    // 1. Upload scales (INT8) for committed blocks directly from pinned RAM (always resident)
    if (committed > 0) {
        if (scales &&
            (cudaMemcpyAsync(stage.k_scale, h_ram_k_scale_, (size_t) committed * kKvSsdScaleBytes,
                             cudaMemcpyHostToDevice, cs) != cudaSuccess ||
             cudaMemcpyAsync(stage.v_scale, h_ram_v_scale_, (size_t) committed * kKvSsdScaleBytes,
                             cudaMemcpyHostToDevice, cs) != cudaSuccess)) {
            return false;
        }
        // Stream K+V codes in 1024-block chunks: read RAM-L2 hits (incl. lazy dirty blocks) from RAM,
        // and read evicted blocks from SSD.
        constexpr int64_t kChunk = 1024;
        // Perf M2: per-tier scratch members (mutable: the method is const) grown on demand instead of per-call
        // 4 MiB + 2 x kChunk*half vectors -- a full-context stage no longer pins and frees ~12 MiB per call.
        const size_t packed_want = (size_t) kChunk * kKvSsdDiskBytes;
        const size_t half_want = (size_t) kChunk * half;
        if (h_stage_packed_n < packed_want || h_stage_half_n < half_want) {
            if (h_stage_packed_n < packed_want) {
                free_aligned_4k(h_stage_packed_);
                h_stage_packed_ = static_cast<uint8_t*>(alloc_aligned_4k(packed_want));
                h_stage_packed_n = h_stage_packed_ ? packed_want : 0;
            }
            if (h_stage_half_n < half_want) {
                free_aligned_4k(h_stage_k_);
                free_aligned_4k(h_stage_v_);
                h_stage_k_ = static_cast<uint8_t*>(alloc_aligned_4k(half_want));
                h_stage_v_ = h_stage_k_ ? static_cast<uint8_t*>(alloc_aligned_4k(half_want)) : nullptr;
                h_stage_half_n = (h_stage_k_ && h_stage_v_) ? half_want : 0;
            }
            if (!h_stage_packed_ || !h_stage_k_ || !h_stage_v_) return false;
        }
        uint8_t* tmp_packed = h_stage_packed_;
        uint8_t* tmp_k = h_stage_k_;
        uint8_t* tmp_v = h_stage_v_;
        // Sync after every chunk (as before): the scratch members are a single buffer set, so the next
        // chunk's memcpys must not overwrite what the previous async copies still read. A 4-buffer ring to
        // overlap host prep with the H2D copies was tried and reverted: the copies are small relative to the
        // host work (host-bound), so the win was <= ~2 ms on the largest restores -- not worth the complexity.
        for (int64_t b0 = 0; b0 < committed; b0 += kChunk) {
            const int64_t nb = std::min<int64_t>(kChunk, committed - b0);
            if (!read_committed_chunk(b0, nb, tmp_packed)) {
                return false;
            }
            for (int64_t i = 0; i < nb; ++i) {
                const uint8_t* src = tmp_packed + (size_t) i * kKvSsdDiskBytes;
                std::memcpy(tmp_k + (size_t) i * half, src, half);
                std::memcpy(tmp_v + (size_t) i * half, src + half, half);
            }
            if (cudaMemcpyAsync(stage_k + (size_t) b0 * half, tmp_k, (size_t) nb * half,
                                cudaMemcpyHostToDevice, cs) != cudaSuccess ||
                cudaMemcpyAsync(stage_v + (size_t) b0 * half, tmp_v, (size_t) nb * half,
                                cudaMemcpyHostToDevice, cs) != cudaSuccess ||
                cudaStreamSynchronize(cs) != cudaSuccess) {
                return false;
            }
        }
    }

    // 2. Any remaining uncommitted tail blocks [committed .. n_blocks) come from write_ring
    const int64_t rb = dev_.write_ring.ring_blocks;
    for (int64_t b = committed; b < n_blocks; ++b) {
        const int64_t wr = b % rb;
        if (cudaMemcpyAsync(stage_k + (size_t) b * half, h_ring_k_q_ + (size_t) wr * half, half,
                            cudaMemcpyHostToDevice, cs) != cudaSuccess ||
            cudaMemcpyAsync(stage_v + (size_t) b * half, h_ring_v_q_ + (size_t) wr * half, half,
                            cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            return false;
        }
        if (scales &&
            (cudaMemcpyAsync(stage.k_scale + (size_t) b * 32, h_ring_k_scale_ + (size_t) wr * 32,
                             kKvSsdScaleBytes, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
             cudaMemcpyAsync(stage.v_scale + (size_t) b * 32, h_ring_v_scale_ + (size_t) wr * 32,
                             kKvSsdScaleBytes, cudaMemcpyHostToDevice, cs) != cudaSuccess)) {
            return false;
        }
    }
    return true;
}

bool KvSsdTier::read_committed_chunk(int64_t first, int64_t nb, uint8_t* tmp_packed) const {
    if (nb <= 0) return true;
    const uint32_t cb = layout_.code_bytes();
    // Perf O4: thread_local scratch for the per-chunk resolved[] and reqs vectors instead of a heap alloc per
    // 256-block chunk on the hot restore path. Both are bounded by nb (<= the 256-block chunk size).
    thread_local std::vector<uint8_t> resolved;
    thread_local std::vector<basalt::platform::KvSsdStore::ReadReq> reqs;
    resolved.assign((size_t) nb, 0);
    reqs.clear();
    if (use_shared_ram_) {
        KvSsdSharedRamPool::get().copy_resident_range(this, h_ram_table_, first, nb, cb, tmp_packed, resolved.data());
    } else {
        std::lock_guard<std::mutex> lk(ram_l2_mu_);
        for (int64_t i = 0; i < nb; ++i) {
            const int32_t rsl = h_ram_table_[first + i];
            if (rsl >= 0 && rsl < dev_.n_ram_slots &&
                ram_slot_block_[(size_t) rsl] == (int32_t) (first + i)) {
                std::memcpy(tmp_packed + (size_t) i * kKvSsdDiskBytes, h_ram_codes_ + (size_t) rsl * cb, cb);
                resolved[(size_t) i] = 1;
            }
        }
    }
    for (int64_t i = 0; i < nb; ++i) {
        if (resolved[(size_t) i] == 0 &&
            find_pending(first + i, tmp_packed + (size_t) i * kKvSsdDiskBytes, cb)) {
            resolved[(size_t) i] = 1;
        }
    }
    constexpr int64_t kMaxRun = 16;
    for (int64_t i = 0; i < nb;) {
        if (resolved[(size_t) i] != 0) {
            ++i;
            continue;
        }
        const int64_t start = i;
        while (i < nb && resolved[(size_t) i] == 0 && i - start < kMaxRun) {
            ++i;
        }
        reqs.push_back(basalt::platform::KvSsdStore::ReadReq{
            (uint64_t) (first + start), tmp_packed + (size_t) start * kKvSsdDiskBytes, (uint32_t) (i - start)});
    }
    return reqs.empty() ||
           const_cast<basalt::platform::KvSsdStore&>(store_).read_blocks_batch(reqs.data(), (uint32_t) reqs.size());
}

// One implementation of the committed-range read for both host read APIs (see the declaration in the hpp).
bool KvSsdTier::fetch_committed_range(int64_t first_block, int64_t n_blocks,
                                      const std::function<void(int64_t, int64_t, const uint8_t*)>& out) const {
    if (n_blocks <= 0) return true;
    // Wait for any pending GPU promote before reading
    while (h_ring_->promote_seq < h_ring_->gpu_seq && h_ring_->abort == 0) {
        basalt::platform::cpu_relax();
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    const int64_t committed = (int64_t) h_ring_->committed_blocks;
    const int64_t end = std::min<int64_t>(first_block + n_blocks, committed);
    if (first_block >= end) return true;

    constexpr int64_t kChunk = 256;
    // Perf M2: grow-on-demand thread_local scratch (see read_scratch_4k) instead of a per-call 1 MiB alloc/free
    // that ran under the store's A1 mutex on every read.
    uint8_t* tmp_packed = read_scratch_4k((size_t) kChunk * kKvSsdDiskBytes);
    if (!tmp_packed) return false;
    bool ok = true;
    for (int64_t b0 = first_block; b0 < end && ok; b0 += kChunk) {
        const int64_t nb = std::min<int64_t>(kChunk, end - b0);
        ok = read_committed_chunk(b0, nb, tmp_packed);
        if (ok) {
            out(b0 - first_block, nb, tmp_packed);
        }
    }
    return ok;
}

bool KvSsdTier::read_blocks_split_host(int64_t first_block, int64_t n_blocks,
                                       uint8_t* k_dst, uint8_t* v_dst,
                                       uint16_t* k_scale_dst, uint16_t* v_scale_dst) const {
    if (!ready_ || first_block < 0 || n_blocks < 0 || first_block + n_blocks > dev_.n_blocks) return false;
    if (n_blocks == 0) return true;
    const bool scales = layout_.has_scales;
    if (!k_dst || !v_dst || (scales && (!k_scale_dst || !v_scale_dst))) return false;

    // One shared implementation for both read APIs: the committed part is fetched run-coalesced and copied out.
    // out_base is the chunk's first output index -- every chunk must write ITS OWN slice; writing i*half from every
    // chunk would make chunk 1..n overwrite chunk 0's slots instead of their own.
    const bool ok = fetch_committed_range(first_block, n_blocks, [&](int64_t out_base, int64_t nb, const uint8_t* packed) {
        const size_t half = layout_.half_bytes;
        for (int64_t i = 0; i < nb; ++i) {
            std::memcpy(k_dst + (size_t) (out_base + i) * half, packed + (size_t) i * kKvSsdDiskBytes, half);
            std::memcpy(v_dst + (size_t) (out_base + i) * half, packed + (size_t) i * kKvSsdDiskBytes + half, half);
        }
    });
    if (!ok) return false;

    // Scales are always-resident pinned RAM (never on SSD), and fetch_committed_range only resolves CODES: the
    // committed range's scales are a pure memcpy from the RAM scale arrays, exactly like read_part_host's scale
    // path. Without this the INT8 save image got zero scales (conversation_snapshot_test mismatch).
    if (scales) {
        const int64_t n_comm = std::min<int64_t>(first_block + n_blocks, (int64_t) h_ring_->committed_blocks) - first_block;
        if (n_comm > 0) {
            std::memcpy(k_scale_dst, h_ram_k_scale_ + (size_t) first_block * 32, (size_t) n_comm * kKvSsdScaleBytes);
            std::memcpy(v_scale_dst, h_ram_v_scale_ + (size_t) first_block * 32, (size_t) n_comm * kKvSsdScaleBytes);
        }
    }

    // The uncommitted tail lives in the pinned write-ring, never on SSD.
    const int64_t committed = (int64_t) h_ring_->committed_blocks;
    const int64_t tail_start = std::max<int64_t>(first_block, committed);
    const int64_t end_block = first_block + n_blocks;
    if (tail_start < end_block) {
        const int64_t rb = dev_.write_ring.ring_blocks;
        if (rb <= 0 || !h_ring_k_q_ || !h_ring_v_q_ || (scales && (!h_ring_k_scale_ || !h_ring_v_scale_))) return false;
        const size_t half = layout_.half_bytes;
        for (int64_t b = tail_start; b < end_block; ++b) {
            const int64_t out_idx = b - first_block;
            const int64_t wr = b % rb;
            std::memcpy(k_dst + (size_t) out_idx * half, h_ring_k_q_ + (size_t) wr * half, half);
            std::memcpy(v_dst + (size_t) out_idx * half, h_ring_v_q_ + (size_t) wr * half, half);
            if (scales) {
                std::memcpy(k_scale_dst + (size_t) out_idx * 32, h_ring_k_scale_ + (size_t) wr * 32, kKvSsdScaleBytes);
                std::memcpy(v_scale_dst + (size_t) out_idx * 32, h_ring_v_scale_ + (size_t) wr * 32, kKvSsdScaleBytes);
            }
        }
    }
    return true;
}

bool KvSsdTier::read_part_host(KvSsdPart part, int64_t first_block, int64_t n_blocks, uint8_t* dst) const {
    if (!ready_ || first_block < 0 || n_blocks < 0 || first_block + n_blocks > dev_.n_blocks) return false;
    if (n_blocks == 0) return true;
    const bool scales = layout_.has_scales;
    const bool code_part = part == kKvPartK || part == kKvPartV;
    if (code_part ? !dst : !(scales && dst)) return false;
    const size_t half = layout_.half_bytes;
    const size_t unit = code_part ? half : kKvSsdScaleBytes;

    const int64_t committed = (int64_t) h_ring_->committed_blocks;
    const int64_t end_block = first_block + n_blocks;
    const int64_t comm_end = std::min<int64_t>(end_block, committed);

    if (first_block < comm_end) {
        const int64_t n_comm = comm_end - first_block;
        if (!code_part) {
            // The scales are always-resident pinned RAM (never on SSD): a pure memcpy, no scratch, no I/O.
            const uint16_t* src_scale = part == kKvPartKScale ? h_ram_k_scale_ : h_ram_v_scale_;
            std::memcpy(dst, src_scale + (size_t) first_block * 32, (size_t) n_comm * kKvSsdScaleBytes);
        } else {
            // Codes come from RAM L2 / SSD / write-ring exactly like the split read -- but only the requested half
            // is touched by the copy-out below; the packed scratch still holds whole 4 KiB disk slots. The packed
            // layout is STRIDED (block i at packed + i*4096, this part's half at +0 / +half inside each slot),
            // so the copy-out must stride too -- a contiguous nb*unit copy would interleave K and V blocks.
            const int64_t sec_off = (part == kKvPartV ? half : 0);
            if (!fetch_committed_range(first_block, n_comm, [&](int64_t out_base, int64_t nb,
                                                                const uint8_t* packed) {
                    for (int64_t i = 0; i < nb; ++i)
                        std::memcpy(dst + (size_t) (out_base + i) * unit,
                                    packed + (size_t) i * kKvSsdDiskBytes + sec_off, unit);
                })) {
                return false;
            }
        }
    }

    const int64_t tail_start = std::max<int64_t>(first_block, committed);
    if (tail_start < end_block) {
        const int64_t rb = dev_.write_ring.ring_blocks;
        const uint8_t* ring_k = h_ring_k_q_;
        const uint8_t* ring_v = h_ring_v_q_;
        const uint16_t* ring_ks = h_ring_k_scale_;
        const uint16_t* ring_vs = h_ring_v_scale_;
        if (rb <= 0 || (code_part ? (!ring_k || !ring_v) : (scales && (!ring_ks || !ring_vs)))) return false;
        for (int64_t b = tail_start; b < end_block; ++b) {
            const int64_t out_idx = b - first_block;
            const int64_t wr = b % rb;
            if (code_part) {
                std::memcpy(dst + (size_t) out_idx * unit,
                            (part == kKvPartV ? ring_v : ring_k) + (size_t) wr * half, unit);
            } else {
                std::memcpy(dst + (size_t) out_idx * unit,
                            (part == kKvPartKScale ? ring_ks : ring_vs) + (size_t) wr * 32, kKvSsdScaleBytes);
            }
        }
    }
    return true;
}

bool KvSsdTier::write_ring_put_block_host(int64_t block_id, const uint8_t* k_src, const uint8_t* v_src,
                                          const uint16_t* k_scale_src, const uint16_t* v_scale_src) {
    const int64_t rb = dev_.write_ring.ring_blocks;
    if (!ready_ || rb <= 0 || block_id < 0 || block_id >= dev_.n_blocks) return false;
    const bool scales = layout_.has_scales;
    if (!h_ring_k_q_ || !h_ring_v_q_ || (scales && (!h_ring_k_scale_ || !h_ring_v_scale_))) return false;
    if (!k_src || !v_src || (scales && (!k_scale_src || !v_scale_src))) return false;
    const size_t half = layout_.half_bytes;
    const int64_t wr = block_id % rb;
    std::memcpy(const_cast<uint8_t*>(h_ring_k_q_) + (size_t) wr * half, k_src, half);
    std::memcpy(const_cast<uint8_t*>(h_ring_v_q_) + (size_t) wr * half, v_src, half);
    if (scales) {
        std::memcpy(const_cast<uint16_t*>(h_ring_k_scale_) + (size_t) wr * 32, k_scale_src, kKvSsdScaleBytes);
        std::memcpy(const_cast<uint16_t*>(h_ring_v_scale_) + (size_t) wr * 32, v_scale_src, kKvSsdScaleBytes);
    }
    std::atomic_thread_fence(std::memory_order_release);
    return true;
}


}  // namespace basalt::kernels
