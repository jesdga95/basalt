// src/models/qwen4exp/kernels/kv_ssd_tier.cu - 3-tier (VRAM -> RAM L2 -> NVMe SSD) QSA INT8 / NVFP4 KV
// resolver: tier lifecycle, deferred-eviction drain, and the shared I/O worker callbacks. The device kernels
// live in kv_ssd_tier_kernels.cu; the host put/flush/read paths in kv_ssd_tier_io.cu; shared helpers and the
// pool/worker in kv_ssd_tier_detail.hpp.
#include "basalt/models/qwen4exp/kernels/kv_ssd_tier.hpp"
#include "kv_ssd_tier_detail.hpp"
#include "kv_ssd_tier_kernels.cuh"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/direct_file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace basalt::kernels {

namespace {
inline uint64_t page_round_4k(uint64_t n) {
    return (n + 4095ull) & ~4095ull;
}
}  // namespace

uint64_t KvSsdTier::shared_ram_pinned_bytes() {
    return KvSsdSharedRamPool::get().pinned_bytes();
}

uint64_t KvSsdTier::estimate_shared_ram_pinned_bytes(int64_t total_slots, KvSsdLayout layout) {
    if (total_slots <= 0) return 0;
    const int64_t want = std::max<int64_t>(1024, total_slots);
    return page_round_4k((uint64_t) want * layout.code_bytes()) + page_round_4k((uint64_t) want);
}

uint64_t KvSsdTier::estimate_tier_pinned_bytes(int64_t n_blocks, int64_t max_miss, KvSsdLayout layout) {
    if (n_blocks <= 0 || max_miss <= 0) return 0;
    uint64_t b = 0;
    b += page_round_4k(sizeof(KvSsdRing));
    b += page_round_4k((uint64_t) n_blocks * sizeof(int32_t));
    if (layout.has_scales) b += 2 * page_round_4k((uint64_t) n_blocks * 32 * sizeof(uint16_t));
    b += page_round_4k((uint64_t) max_miss * kKvSsdDiskBytes);
    b += 2 * page_round_4k((uint64_t) max_miss * sizeof(int32_t));
    return b;
}

KvSsdTier::~KvSsdTier() {
    shutdown();
}

bool KvSsdTier::init(const std::string& ssd_dir, int64_t n_blocks, int64_t n_ram_slots, int64_t max_miss,
                     KvSsdLayout layout, std::string* err, bool use_shared_ram, int64_t shared_total_slots) {
    shutdown();
    if (n_blocks <= 0 || n_ram_slots <= 0 || max_miss <= 0) {
        if (err) *err = "kv_ssd_tier: invalid dimensions";
        return false;
    }
    if (layout.half_bytes == 0 || layout.half_bytes % 16 != 0 || layout.code_bytes() > kKvSsdDiskBytes) {
        if (err) *err = "kv_ssd_tier: a block's K+V must be a multiple of 16 B and fit one 4 KiB disk slot";
        return false;
    }
    layout_ = layout;
    const uint32_t code_bytes = layout.code_bytes();

    if (!store_.open(ssd_dir, kKvSsdDiskBytes, (uint64_t) n_blocks, err)) {
        return false;
    }

    use_shared_ram_ = use_shared_ram;
    int64_t effective_ram_slots = n_ram_slots;
    bool ok = true;
    ok = ok && alloc_mapped_4k<KvSsdRing>(1, h_ring_, dev_.ring);
    ok = ok && alloc_mapped_4k<int32_t>((size_t) n_blocks, h_ram_table_, dev_.ram_table);
    if (use_shared_ram_) {
        uint8_t* d_refs = nullptr;
        ok = ok && KvSsdSharedRamPool::get().acquire(
            shared_total_slots > 0 ? shared_total_slots : n_ram_slots, code_bytes,
            h_ram_codes_, dev_.ram_codes, effective_ram_slots);
        // Perf P4: expose the pool's mapped CLOCK ref bits (null until a successful acquire).
        if (ok) {
            d_refs = const_cast<uint8_t*>(KvSsdSharedRamPool::get().dev_slot_refs());
            if (!d_refs) ok = false;
        }
        dev_.ram_slot_ref = d_refs;
    } else {
        ok = ok && alloc_mapped_4k<uint8_t>((size_t) n_ram_slots * code_bytes, h_ram_codes_, dev_.ram_codes);
        // Perf P4: the non-shared tier's CLOCK ref bits become mapped too, so the kernel's hit marking reaches
        // them the same way. alloc_mapped_4k zero-fills, replacing the old assign(n, 0).
        ok = ok && alloc_mapped_4k<uint8_t>((size_t) n_ram_slots, h_ram_slot_ref_, dev_.ram_slot_ref);
    }
    if (layout.has_scales) {
        ok = ok && alloc_mapped_4k<uint16_t>((size_t) n_blocks * 32, h_ram_k_scale_, dev_.ram_k_scale);
        ok = ok && alloc_mapped_4k<uint16_t>((size_t) n_blocks * 32, h_ram_v_scale_, dev_.ram_v_scale);
    }
    ok = ok && alloc_mapped_4k<uint8_t>((size_t) max_miss * kKvSsdDiskBytes, h_staging_codes_, dev_.staging_codes);
    ok = ok && alloc_mapped_4k<int32_t>((size_t) max_miss, h_req_blocks_, dev_.req_blocks);
    ok = ok && alloc_mapped_4k<int32_t>((size_t) max_miss, h_req_vram_slots_, dev_.req_vram_slots);
    if (!ok) {
        if (err) *err = "kv_ssd_tier: failed to allocate pinned mapped RAM buffers";
        shutdown();
        return false;
    }
    store_.register_read_buffer(h_staging_codes_, (size_t) max_miss * kKvSsdDiskBytes);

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
    dev_.half_bytes = layout.half_bytes;
    dev_.code_bytes = code_bytes;
    dev_.has_scales = layout.has_scales;

    std::fill_n(h_ram_table_, (size_t) n_blocks, -1);
    if (!use_shared_ram_) {
        ram_slot_block_.assign((size_t) n_ram_slots, -1);
        ram_slot_dirty_.assign((size_t) n_ram_slots, 0);
        ram_clock_hand_ = 0;
    }

    h_write_scratch_ = static_cast<uint8_t*>(alloc_aligned_4k(kKvSsdDiskBytes));
    if (!h_write_scratch_) {
        if (err) *err = "kv_ssd_tier: failed to allocate 4 KiB write scratch";
        shutdown();
        return false;
    }
    std::memset(h_write_scratch_, 0, kKvSsdDiskBytes);

    {
        std::lock_guard<std::mutex> lk(pending_mu_);
        pending_map_.clear();
        pending_count_.store(0, std::memory_order_release);
        pending_total_ = 0;
    }

    worker_last_seq_ = 0;
    pending_promote_seq_ = 0;
    pending_promote_count_ = 0;
    inflight_seq_ = 0;
    inflight_count_ = 0;
    inflight_submit_ok_ = true;
    worker_reqs_.reserve(256);
    io_errors_.store(0, std::memory_order_release);
    pinned_scales_bytes_ =
        layout.has_scales ? 2 * page_round_4k((uint64_t) n_blocks * 32 * sizeof(uint16_t)) : 0;
    uint64_t st_bytes = page_round_4k(sizeof(KvSsdRing)) +
                        page_round_4k((uint64_t) n_blocks * sizeof(int32_t)) +
                        page_round_4k((uint64_t) max_miss * kKvSsdDiskBytes) +
                        2 * page_round_4k((uint64_t) max_miss * sizeof(int32_t));
    if (!use_shared_ram_) {
        st_bytes += page_round_4k((uint64_t) n_ram_slots * code_bytes) + page_round_4k((uint64_t) n_ram_slots);
    }
    pinned_staging_tables_bytes_ = st_bytes;
    ready_ = true;
    KvSsdSharedWorker::get().add(this);
    return true;
}

void KvSsdTier::shutdown() {
    if (h_ring_) {
        // Release any GPU wait kernel already spinning: abort is the permanent shutdown kill-switch, and setting
        // done_seq = promote_seq = gpu_seq unblocks both ssd_wait_kernel and ssd_resolve_and_ring_kernel.
        h_ring_->abort = 1;
        const uint32_t gseq = h_ring_->gpu_seq;
        h_ring_->promote_seq = gseq;
        h_ring_->done_seq = gseq;
        std::atomic_thread_fence(std::memory_order_release);
    }
    if (ready_) {
        KvSsdSharedWorker::get().remove(this);
    }
    // Land any pending dirty-eviction writes before closing the store. The worker has been removed (and joined)
    // above, so no further drain round will run; a final forced drain here ensures the SSD is consistent --
    // force waits out a drain still in flight from submit_pending_read instead of skipping it.
    drain_evict_writes(/*force=*/true);
    {
        std::lock_guard<std::mutex> lk(pending_mu_);
        pending_map_.clear();
        pending_count_.store(0, std::memory_order_release);
    }
    free_aligned_4k(h_drain_scratch_);
    h_drain_scratch_ = nullptr;
    if (d_scratch_) {
        cudaFree(d_scratch_);
        d_scratch_ = nullptr;
    }
    free_aligned_4k(h_write_scratch_);
    h_write_scratch_ = nullptr;
    // Perf M2: the flush scratch lives with the tier (not per call); free it here like every other member alloc.
    free_aligned_4k(h_flush_scratch_);
    h_flush_scratch_ = nullptr;
    h_flush_scratch_n = 0;
    free_aligned_4k(h_stage_packed_);
    h_stage_packed_ = nullptr;
    h_stage_packed_n = 0;
    free_aligned_4k(h_stage_k_);
    free_aligned_4k(h_stage_v_);
    h_stage_k_ = h_stage_v_ = nullptr;
    h_stage_half_n = 0;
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
            dev_.ram_slot_ref = nullptr;
        }
        use_shared_ram_ = false;
    } else {
        free_mapped_4k(h_ram_slot_ref_, dev_.ram_slot_ref);
        h_ram_slot_ref_ = nullptr;
        free_mapped_4k(h_ram_codes_, dev_.ram_codes);
    }
    free_mapped_4k(h_ram_table_, dev_.ram_table);
    free_mapped_4k(h_ring_, dev_.ring);
    dev_ = KvSsdTierDev{};
    store_.close();
    ram_slot_block_.clear();
    ram_slot_dirty_.clear();
    h_ring_k_q_ = h_ring_v_q_ = nullptr;
    h_ring_k_scale_ = h_ring_v_scale_ = nullptr;
    pinned_scales_bytes_ = 0;
    pinned_staging_tables_bytes_ = 0;
    ready_ = false;
}

bool KvSsdTier::write_ram_slot_to_ssd(int32_t block, int32_t rsl) {
    const uint32_t cb = layout_.code_bytes();
    const uint8_t* src = h_ram_codes_ + (size_t) rsl * cb;
    if (cb != kKvSsdDiskBytes) {
        uint8_t* bounce = disk_bounce(kKvSsdDiskBytes);
        if (!bounce) return false;
        std::memcpy(bounce, src, cb);   // the padding past `cb` stays zero
        src = bounce;
    }
    return store_.write_blocks((uint64_t) block, src, 1);
}

void KvSsdTier::on_shared_evict(int32_t old_block, int32_t rsl, bool dirty) {
    if (dirty && ready_ && old_block >= 0 && old_block < dev_.n_blocks && h_ram_codes_) {
        // Defer the SSD write (perf H2): this runs under the shared RAM pool's global mutex, so only the bounce
        // memcpy happens here -- the I/O lands later on the shard worker via drain_evict_writes. Readers that
        // need the block before the write lands are served from the bounce (find_pending). If the queue is full
        // or the copy fails, fall back to the old inline write so a dirty block is NEVER dropped.
        if (!queue_evict_write(old_block, rsl) && !write_ram_slot_to_ssd(old_block, rsl)) {
            io_errors_.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (h_ram_table_ && old_block >= 0 && old_block < dev_.n_blocks) {
        h_ram_table_[old_block] = -1;
    }
}

int32_t KvSsdTier::alloc_ram_slot_and_evict_locked(int32_t new_block, bool dirty) {
    const int64_t n = dev_.n_ram_slots;
    uint8_t* refs = h_ram_slot_ref_;   // mapped (perf P4): the kernel sets bits on RAM L2 hits
    int64_t busy_skips = 0;
    for (;;) {
        const int64_t idx = ram_clock_hand_;
        ram_clock_hand_ = (ram_clock_hand_ + 1) % n;
        if (ram_slot_block_[(size_t) idx] < 0) {
            ram_slot_block_[(size_t) idx] = new_block;
            refs[(size_t) idx] = 1;
            ram_slot_dirty_[(size_t) idx] = dirty ? 1 : 0;
            return (int32_t) idx;
        }
        if (refs[(size_t) idx] == 0) {
            const int32_t old = ram_slot_block_[(size_t) idx];
            if (old >= 0) {
                if (is_gpu_ram_busy()) {
                    if (++busy_skips >= n) {
                        busy_skips = 0;
                        std::this_thread::yield();
                    }
                    continue;
                }
                h_ram_table_[old] = -1;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                if (is_gpu_ram_busy()) {
                    h_ram_table_[old] = (int32_t) idx;
                    if (++busy_skips >= n) {
                        busy_skips = 0;
                        std::this_thread::yield();
                    }
                    continue;
                }
                if (ram_slot_dirty_[(size_t) idx] != 0) {
                    // Same deferral as on_shared_evict (perf H2), with the inline-write fallback.
                    if (!queue_evict_write(old, (int32_t) idx) && !write_ram_slot_to_ssd(old, (int32_t) idx)) {
                        io_errors_.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
            ram_slot_block_[(size_t) idx] = new_block;
            refs[(size_t) idx] = 1;
            ram_slot_dirty_[(size_t) idx] = dirty ? 1 : 0;
            return (int32_t) idx;
        }
        refs[(size_t) idx] = 0;
    }
}

void KvSsdTier::ram_slot_put_packed_private(int32_t block, const uint8_t* packed_codes, bool dirty,
                                            bool overwrite_existing) {
    std::lock_guard<std::mutex> lk(ram_l2_mu_);
    int32_t rsl = h_ram_table_[block];
    const bool resident =
        rsl >= 0 && rsl < dev_.n_ram_slots && ram_slot_block_[(size_t) rsl] == block;
    if (resident) {
        if (!overwrite_existing) {
            h_ram_slot_ref_[(size_t) rsl] = 1;
            return;
        }
        ram_slot_dirty_[(size_t) rsl] = dirty ? 1 : 0;
        h_ram_slot_ref_[(size_t) rsl] = 1;
    } else {
        rsl = alloc_ram_slot_and_evict_locked(block, dirty);
    }
    const uint32_t cb = layout_.code_bytes();
    std::memcpy(h_ram_codes_ + (size_t) rsl * cb, packed_codes, cb);
    std::atomic_thread_fence(std::memory_order_release);
    h_ram_table_[block] = rsl;
}

void KvSsdTier::ram_slot_put_split_range_private(int64_t first, int64_t n, const uint8_t* k_base,
                                                 const uint8_t* v_base, int64_t rb, bool dirty) {
    std::lock_guard<std::mutex> lk(ram_l2_mu_);
    const size_t half = layout_.half_bytes;
    const size_t cb = layout_.code_bytes();
    for (int64_t i = 0; i < n; ++i) {
        const int64_t b = first + i;
        const int64_t wr = b % rb;
        int32_t rsl = h_ram_table_[b];
        const bool resident =
            rsl >= 0 && rsl < dev_.n_ram_slots && ram_slot_block_[(size_t) rsl] == (int32_t) b;
        if (resident) {
            ram_slot_dirty_[(size_t) rsl] = dirty ? 1 : 0;
            h_ram_slot_ref_[(size_t) rsl] = 1;
        } else {
            rsl = alloc_ram_slot_and_evict_locked((int32_t) b, dirty);
        }
        uint8_t* dst = h_ram_codes_ + (size_t) rsl * cb;
        std::memcpy(dst, k_base + (size_t) wr * half, half);
        std::memcpy(dst + half, v_base + (size_t) wr * half, half);
        std::atomic_thread_fence(std::memory_order_release);
        h_ram_table_[b] = rsl;
    }
}

// Perf H2: the eviction write is split into (1) queue_evict_write -- a bounded memcpy of the dirty slot into a
// pending-write bounce, safe to run under the shared RAM pool's global mutex on the decode commit path -- and
// (2) drain_evict_writes -- the actual store_.write_blocks on the shard worker thread, outside every lock the
// decode path takes. The pending list doubles as the read-serving set: a reader whose block misses RAM L2 must
// check it BEFORE the SSD, or it would read pre-eviction bytes (the stale-KV class this fork keeps chasing).
// Ordering is safe under re-insertion: a block evicted dirty and later re-promoted/put is found in RAM L2 first
// (RAM -> pending -> SSD), and a stale pending entry can only ever serve a reader that would otherwise hit SSD.
// Locks: pending_mu_ is taken alone on read paths and by the drain; the pool mutex is taken alone by the queue
// path; neither is ever held while taking the other -- no cycle with the worker shard's sh.mu either.
bool KvSsdTier::queue_evict_write(int32_t block, int32_t rsl) {
    if (!ready_ || block < 0 || block >= dev_.n_blocks || !h_ram_codes_) return false;
    const uint32_t cb = layout_.code_bytes();
    auto buf = std::make_shared<PendingBuf>();
    std::memcpy(buf->bytes, h_ram_codes_ + (size_t) rsl * cb, cb);
    if (cb < kKvSsdDiskBytes) {
        std::memset(buf->bytes + cb, 0, kKvSsdDiskBytes - cb);
    }
    std::lock_guard<std::mutex> lk(pending_mu_);
    if (pending_map_.size() >= 4096 && pending_map_.find(block) == pending_map_.end()) return false;
    pending_map_[block] = PendingEntry{next_seq_++, std::move(buf)};
    pending_count_.store(pending_map_.size(), std::memory_order_release);
    ++pending_total_;
    return true;
}

bool KvSsdTier::find_pending(int64_t block, uint8_t* dst, size_t bytes) const {
    if (bytes > kKvSsdDiskBytes) return false;
    if (pending_count_.load(std::memory_order_acquire) == 0) return false;
    std::shared_ptr<const PendingBuf> data;
    {
        std::lock_guard<std::mutex> lk(pending_mu_);
        const auto it = pending_map_.find((int32_t) block);
        if (it == pending_map_.end()) return false;
        data = it->second.data;
    }
    if (dst && bytes && data) std::memcpy(dst, data->bytes, bytes);
    return true;
}

void KvSsdTier::set_drain_pre_io_hook(std::function<void()> h) {
    std::lock_guard<std::mutex> lk(pending_mu_);
    drain_pre_io_hook_ = std::move(h);
}

void KvSsdTier::set_read_fail_test(bool f) {
    read_fail_test_.store(f, std::memory_order_release);
}

bool KvSsdTier::drain_evict_writes(bool force) {
    // One drain at a time: two concurrent drains could write the same re-evicted block out of order (the older
    // entry landing last would leave stale SSD bytes). Non-forced callers skip when busy; forced callers (shutdown,
    // pre-read flush) wait cleanly.
    bool exp = false;
    if (!drain_busy_.compare_exchange_strong(exp, true, std::memory_order_acq_rel)) {
        if (!force) return false;
        do {
            exp = false;
            std::this_thread::yield();
        } while (!drain_busy_.compare_exchange_strong(exp, true, std::memory_order_acq_rel));
    }
    struct BusyGuard {
        std::atomic<bool>* f;
        ~BusyGuard() { f->store(false, std::memory_order_release); }
    } busy_guard{&drain_busy_};
    return drain_locked();
}

// Body of drain_evict_writes once drain_busy_ is held: the whole queue.
bool KvSsdTier::drain_locked() {
    // Perf O4: thread_local scratch for the batch vector instead of a heap alloc per drain.
    thread_local std::vector<DrainItem> batch;
    batch.clear();
    uint64_t gen = 0;
    {
        std::lock_guard<std::mutex> lk(pending_mu_);
        gen = pending_gen_;
        batch.reserve(pending_map_.size());
        for (const auto& kv : pending_map_) {
            batch.push_back(DrainItem{kv.first, kv.second.seq, kv.second.data});
        }
    }
    if (batch.empty()) return true;
    return drain_batch(std::move(batch), gen);
}

// Perf O1: drain only the pending entries whose block is in `blocks[0..n)`. The pre-read guard in
// submit_pending_read needs the blocks the GPU is about to read from SSD to be on SSD first; draining the
// whole queue (up to 4096 x 4 KiB of synchronous writes) before every read delayed submit_read_batch and
// lengthened the GPU's spin in ssd_wait_kernel. A pending entry for an un-requested block can never be
// served this round (the GPU reads SSD directly, bypassing find_pending), so it stays queued.
bool KvSsdTier::drain_blocks(const int32_t* blocks, uint32_t n, bool force) {
    if (!ready_ || n == 0 || !blocks) return true;
    bool exp = false;
    if (!drain_busy_.compare_exchange_strong(exp, true, std::memory_order_acq_rel)) {
        if (!force) return false;
        do {
            exp = false;
            std::this_thread::yield();
        } while (!drain_busy_.compare_exchange_strong(exp, true, std::memory_order_acq_rel));
    }
    struct BusyGuard {
        std::atomic<bool>* f;
        ~BusyGuard() { f->store(false, std::memory_order_release); }
    } busy_guard{&drain_busy_};

    // Membership set: sort+unique the requested blocks, then binary-search each pending entry.
    // Perf O4: thread_local scratch for want[] and batch instead of a heap alloc per drain_blocks call.
    thread_local std::vector<int32_t> want;
    thread_local std::vector<DrainItem> batch;
    want.assign(blocks, blocks + n);
    std::sort(want.begin(), want.end());
    want.erase(std::unique(want.begin(), want.end()), want.end());

    batch.clear();
    uint64_t gen = 0;
    {
        std::lock_guard<std::mutex> lk(pending_mu_);
        gen = pending_gen_;
        for (const auto& kv : pending_map_) {
            if (std::binary_search(want.begin(), want.end(), kv.first)) {
                batch.push_back(DrainItem{kv.first, kv.second.seq, kv.second.data});
            }
        }
    }
    if (batch.empty()) return true;
    return drain_batch(std::move(batch), gen);
}

// Shared batch body once drain_busy_ is held: test hook, coalesced writes, erase landed entries by seq.
bool KvSsdTier::drain_batch(std::vector<DrainItem>&& batch, uint64_t gen) {
    std::function<void()> hook;
    {
        std::lock_guard<std::mutex> lk(pending_mu_);
        hook = drain_pre_io_hook_;
    }
    // Test-only seam: block here (mid-batch, before any I/O) so a test can make reset()'s exclusion deterministic.
    if (hook) hook();
    // Sort by block id so contiguous dirty evictions coalesce into multi-block (up to 64 KiB) writes.
    std::sort(batch.begin(), batch.end(),
              [](const DrainItem& a, const DrainItem& b) { return a.block < b.block; });
    if (!h_drain_scratch_) {
        h_drain_scratch_ = static_cast<uint8_t*>(alloc_aligned_4k(16 * kKvSsdDiskBytes));
        if (!h_drain_scratch_) return false;
    }
    uint8_t* scratch = h_drain_scratch_;
    bool all_ok = true;
    // Perf O4: thread_local scratch for the done vector instead of a heap alloc per drain.
    thread_local std::vector<std::pair<int32_t, uint64_t>> done;
    done.clear();
    done.reserve(batch.size());
    for (size_t j = 0; j < batch.size();) {
        size_t run = 1;
        while (j + run < batch.size() && batch[j + run].block == batch[j].block + (int32_t) run && run < 16u) ++run;
        for (size_t i = 0; i < run; ++i)
            std::memcpy(scratch + i * kKvSsdDiskBytes, batch[j + i].data->bytes, kKvSsdDiskBytes);
        if (store_.write_blocks((uint64_t) batch[j].block, scratch, run)) {
            for (size_t i = 0; i < run; ++i) done.emplace_back(batch[j + i].block, batch[j + i].seq);
        } else {
            io_errors_.fetch_add(1, std::memory_order_relaxed);
            all_ok = false;
        }
        j += run;
    }
    std::lock_guard<std::mutex> lk(pending_mu_);
    if (pending_gen_ != gen) return all_ok;   // reset() happened mid-I/O: map belongs to a dead conversation
    if (done.empty()) return all_ok;
    for (const auto& d : done) {
        const auto it = pending_map_.find(d.first);
        if (it != pending_map_.end() && it->second.seq == d.second) {
            pending_map_.erase(it);
        }
    }
    pending_count_.store(pending_map_.size(), std::memory_order_release);
    return all_ok;
}

KvSsdCounters KvSsdTier::counters() const {
    KvSsdCounters c{};
    c.backend = store_.backend_name();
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
        const uint8_t* src = h_staging_codes_ + (size_t) i * kKvSsdDiskBytes;
        if (use_shared_ram_) {
            KvSsdSharedRamPool::get().put_slot_packed(this, &h_ram_table_[b], b, src,
                                                      /*dirty=*/false, /*overwrite_existing=*/false);
        } else {
            ram_slot_put_packed_private(b, src, /*dirty=*/false, /*overwrite_existing=*/false);
        }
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

    // req_count/req_blocks are stable for cur_seq (the GPU publishes them before bumping req_seq, and only one
    // seq is in flight per tier), so read them first and drain exactly those blocks.
    const uint32_t n_req = h_ring_->req_count;

    // Perf H2 stale-KV guard: the GPU resolve path reads SSD directly (bypassing the host find_pending check).
    // Perf O1: drain only the blocks about to be read (not the whole queue) before issuing the SSD read; on
    // failure zero staging and publish done_seq + promote_seq rather than setting abort, so we never promote
    // zeroed bytes into RAM L2 and never race with the next window's wait kernel.
    if (n_req > 0 && !drain_blocks(h_req_blocks_, n_req, /*force=*/true)) {
        io_errors_.fetch_add(1, std::memory_order_relaxed);
        const uint32_t z_n = std::min<uint32_t>(n_req, (uint32_t) dev_.max_miss);
        std::memset(h_staging_codes_, 0, (size_t) z_n * kKvSsdDiskBytes);
        std::atomic_thread_fence(std::memory_order_release);
        h_ring_->promote_seq = cur_seq;
        h_ring_->done_seq = cur_seq;
        worker_last_seq_ = cur_seq;
        return false;
    }

    std::atomic_thread_fence(std::memory_order_acquire);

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
        uint8_t* dst = h_staging_codes_ + (size_t) i * kKvSsdDiskBytes;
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
    // Perf O2: the worker waits on this read outside sh.mu; reset()/rewind() spin on this flag so they cannot
    // clear tier state while the read (and its pending promote) is still in flight.
    read_inflight_.store(true, std::memory_order_release);
    return true;
}

void KvSsdTier::finish_pending_read() {
    // The test seam overrides the result AFTER the store's wait completes, so the store's in-flight batch is
    // still reaped and the next submit is not desynced by leftover CQEs.
    const bool ok = inflight_submit_ok_ && store_.wait_read_batch() && !read_fail_test_.load(std::memory_order_acquire);
    if (!ok) {
        io_errors_.fetch_add(1, std::memory_order_relaxed);
        // Zero the miss region before advancing done_seq so the GPU's staging copy cannot pull stale bytes,
        // and advance promote_seq directly without setting pending_promote_seq_ so zeroed blocks are never
        // promoted into RAM L2. Keep `abort` strictly shutdown-only so back-to-back windows cannot race.
        const uint32_t z_n = std::min<uint32_t>(inflight_count_, (uint32_t) dev_.max_miss);
        std::memset(h_staging_codes_, 0, (size_t) z_n * kKvSsdDiskBytes);
        std::atomic_thread_fence(std::memory_order_release);
        h_ring_->promote_seq = inflight_seq_;
        h_ring_->done_seq = inflight_seq_;
        worker_last_seq_ = inflight_seq_;
        read_inflight_.store(false, std::memory_order_release);
        return;
    }
    // Wake GPU immediately (zero extra latency!) and defer RAM L2 promotion until ack_seq arrives.
    std::atomic_thread_fence(std::memory_order_release);
    h_ring_->done_seq = inflight_seq_;
    worker_last_seq_ = inflight_seq_;
    pending_promote_seq_ = inflight_seq_;
    pending_promote_count_ = inflight_count_;
    read_inflight_.store(false, std::memory_order_release);
}

}  // namespace basalt::kernels
