// src/models/qwen4exp/kernels/kv_ssd_tier_detail.hpp - shared host helpers and the process-wide
// RAM L2 pool / I/O worker for the 3-tier KV cache. Host code only; the device kernels live in
// kv_ssd_tier_kernels.cu. Every free function is inline so several translation units may include this.
#pragma once

#include "basalt/models/qwen4exp/kernels/kv_ssd_tier.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/direct_file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace basalt::kernels {

inline void check_cuda(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "kv_ssd_tier: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

inline void* alloc_aligned_4k(size_t bytes) {
    const size_t rounded = (bytes + 4095u) & ~size_t(4095u);
    return basalt::platform::DirectFile::alloc_aligned(rounded);
}

inline void free_aligned_4k(void* p) {
    basalt::platform::DirectFile::free_aligned(p);
}

template <typename T>
inline bool alloc_mapped_4k(size_t count, T*& h_out, T*& d_out) {
    const size_t bytes = (count * sizeof(T) + 4095u) & ~size_t(4095u);
    // cudaHostAlloc(Mapped) rather than a register-based pinning allocation: every GPU-WRITTEN buffer here (the
    // ref bits, the ring doorbells) needs a mapping the driver guarantees for device stores, and the register path
    // faulted the resolve kernel on this machine. cudaHostAlloc zero-fills and is page-aligned.
    void* h = nullptr;
    if (cudaHostAlloc(&h, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    void* d = nullptr;
    if (cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) {
        cudaFreeHost(h);
        return false;
    }
    h_out = static_cast<T*>(h);
    d_out = static_cast<T*>(d);
    return true;
}

template <typename T>
inline void free_mapped_4k(T*& h, T*& d) {
    if (h) {
        cudaFreeHost(h);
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

// Named distinctly from kv_stream.cu's block_scan: with separate compilation the
// inline device definition still emits a host symbol per TU, so a shared name collides at link.
inline __device__ int kv_ssd_block_scan(int v, int* warp_sums, int& total) {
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

// Process-wide shared RAM L2 pool across all QSA layers (MFlashKV §6.1-6.2):
// retrieval-heavy layers naturally claim more RAM L2 slots while local/sliding-window layers use fewer.
class KvSsdSharedRamPool {
public:
    static KvSsdSharedRamPool& get() {
        static KvSsdSharedRamPool p;
        return p;
    }

    bool acquire(int64_t total_slots, uint32_t slot_bytes, uint8_t*& h_out, uint8_t*& d_out, int64_t& actual_slots) {
        std::lock_guard<std::mutex> lk(mu_);
        if (ref_count_ == 0) {
            const int64_t want = std::max<int64_t>(1024, total_slots);
            if (!alloc_mapped_4k<uint8_t>((size_t) want * slot_bytes, h_codes_, d_codes_)) {
                return false;
            }
            // Perf P4: the CLOCK ref bits move to mapped memory so the resolve kernel can set them on GPU-side
            // RAM L2 hits (alloc_mapped_4k zero-fills the host view, which is the same mapping).
            if (!alloc_mapped_4k<uint8_t>((size_t) want, h_slot_ref_, d_slot_ref_)) {
                free_mapped_4k(h_codes_, d_codes_);
                h_codes_ = d_codes_ = nullptr;
                return false;
            }
            n_slots_ = want;
            slot_bytes_ = slot_bytes;
            slot_owner_.assign((size_t) want, nullptr);
            slot_block_.assign((size_t) want, -1);
            slot_dirty_.assign((size_t) want, 0);
            hand_ = 0;
        }
        if (slot_bytes != slot_bytes_) return false;   // one KV format per process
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
                h_slot_ref_[(size_t) i] = 0;
                slot_dirty_[(size_t) i] = 0;
            }
        }
        if (ref_count_ > 0 && --ref_count_ == 0) {
            free_mapped_4k(h_codes_, d_codes_);
            free_mapped_4k(h_slot_ref_, d_slot_ref_);
            h_slot_ref_ = d_slot_ref_ = nullptr;
            h_codes_ = d_codes_ = nullptr;
            n_slots_ = 0;
            slot_owner_.clear();
            slot_block_.clear();
            slot_dirty_.clear();
            hand_ = 0;
        }
    }

    void clear_owner(KvSsdTier* owner, int32_t* ram_table, int64_t n_blocks) {
        std::lock_guard<std::mutex> lk(mu_);
        if (ram_table && n_blocks > 0) {
            std::fill_n(ram_table, (size_t) n_blocks, -1);
        }
        for (int64_t i = 0; i < n_slots_; ++i) {
            if (slot_owner_[(size_t) i] == owner) {
                slot_owner_[(size_t) i] = nullptr;
                slot_block_[(size_t) i] = -1;
                h_slot_ref_[(size_t) i] = 0;
                slot_dirty_[(size_t) i] = 0;
            }
        }
    }

    void invalidate_from(KvSsdTier* owner, int32_t* ram_table, int64_t n_blocks, int64_t from_block) {
        std::lock_guard<std::mutex> lk(mu_);
        if (ram_table && n_blocks > 0) {
            const int64_t clamped = std::max<int64_t>(0, std::min<int64_t>(from_block, n_blocks));
            std::fill(ram_table + clamped, ram_table + n_blocks, -1);
        }
        for (int64_t i = 0; i < n_slots_; ++i) {
            if (slot_owner_[(size_t) i] == owner && slot_block_[(size_t) i] >= from_block) {
                slot_owner_[(size_t) i] = nullptr;
                slot_block_[(size_t) i] = -1;
                h_slot_ref_[(size_t) i] = 0;
                slot_dirty_[(size_t) i] = 0;
            }
        }
    }

    void copy_resident_range(const KvSsdTier* owner, const int32_t* ram_table, int64_t first, int64_t nb,
                             uint32_t code_bytes, uint8_t* tmp_packed, uint8_t* resolved) {
        std::lock_guard<std::mutex> lk(mu_);
        for (int64_t i = 0; i < nb; ++i) {
            const int32_t rsl = ram_table[first + i];
            if (rsl >= 0 && (int64_t) rsl < n_slots_ && slot_owner_[(size_t) rsl] == owner &&
                slot_block_[(size_t) rsl] == (int32_t) (first + i)) {
                std::memcpy(tmp_packed + (size_t) i * kKvSsdDiskBytes, h_codes_ + (size_t) rsl * code_bytes,
                            code_bytes);
                resolved[i] = 1;
            }
        }
    }

    bool put_slot_split(KvSsdTier* owner, int32_t* ram_table_entry, int32_t block,
                        const uint8_t* k, const uint8_t* v, size_t half, bool dirty) {
        std::lock_guard<std::mutex> lk(mu_);
        int32_t rsl = *ram_table_entry;
        if (rsl < 0 || rsl >= n_slots_ || slot_owner_[(size_t) rsl] != owner || slot_block_[(size_t) rsl] != block) {
            rsl = alloc_slot_and_evict_locked(owner, block, dirty);
        } else {
            slot_dirty_[(size_t) rsl] = dirty ? 1 : 0;
            h_slot_ref_[(size_t) rsl] = 1;
        }
        uint8_t* dst = h_codes_ + (size_t) rsl * slot_bytes_;
        std::memcpy(dst, k, half);
        std::memcpy(dst + half, v, half);
        std::atomic_thread_fence(std::memory_order_release);
        *ram_table_entry = rsl;
        return true;
    }

    // Perf O3: insert a run of blocks under ONE mu_ hold. The per-block put_slot_split took the mutex once per
    // block; a batch-verify that keeps many tokens commits many blocks in one flush call, so one hold for the
    // whole run cuts the lock acquisitions on the decode/verify commit path. k_at/v_at index the source by
    // block (the write-ring wraps, so the caller passes a lambda-free per-block pointer via k_base + (b%rb)*half).
    bool put_slot_split_range(KvSsdTier* owner, int32_t* ram_table, int64_t first, int64_t n,
                              const uint8_t* k_base, const uint8_t* v_base, int64_t rb, size_t half, bool dirty) {
        std::lock_guard<std::mutex> lk(mu_);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t b = first + i;
            const int64_t wr = b % rb;
            int32_t rsl = ram_table[b];
            if (rsl < 0 || rsl >= n_slots_ || slot_owner_[(size_t) rsl] != owner || slot_block_[(size_t) rsl] != (int32_t) b) {
                rsl = alloc_slot_and_evict_locked(owner, (int32_t) b, dirty);
            } else {
                slot_dirty_[(size_t) rsl] = dirty ? 1 : 0;
                h_slot_ref_[(size_t) rsl] = 1;
            }
            uint8_t* dst = h_codes_ + (size_t) rsl * slot_bytes_;
            std::memcpy(dst, k_base + (size_t) wr * half, half);
            std::memcpy(dst + half, v_base + (size_t) wr * half, half);
            std::atomic_thread_fence(std::memory_order_release);
            ram_table[b] = rsl;
        }
        return true;
    }

    bool put_slot_packed(KvSsdTier* owner, int32_t* ram_table_entry, int32_t block,
                         const uint8_t* packed_codes, bool dirty, bool overwrite_existing) {
        std::lock_guard<std::mutex> lk(mu_);
        int32_t rsl = *ram_table_entry;
        const bool resident =
            rsl >= 0 && rsl < n_slots_ && slot_owner_[(size_t) rsl] == owner && slot_block_[(size_t) rsl] == block;
        if (resident) {
            if (!overwrite_existing) {
                h_slot_ref_[(size_t) rsl] = 1;
                return true;
            }
            slot_dirty_[(size_t) rsl] = dirty ? 1 : 0;
            h_slot_ref_[(size_t) rsl] = 1;
        } else {
            rsl = alloc_slot_and_evict_locked(owner, block, dirty);
        }
        std::memcpy(h_codes_ + (size_t) rsl * slot_bytes_, packed_codes, slot_bytes_);
        std::atomic_thread_fence(std::memory_order_release);
        *ram_table_entry = rsl;
        return true;
    }

    private:
    int32_t alloc_slot_and_evict_locked(KvSsdTier* owner, int32_t new_block, bool dirty) {
        const int64_t n = n_slots_;
        int64_t busy_skips = 0;
        for (;;) {
            const int64_t idx = hand_;
            hand_ = (hand_ + 1) % n;
            if (slot_owner_[(size_t) idx] == nullptr || slot_block_[(size_t) idx] < 0) {
                slot_owner_[(size_t) idx] = owner;
                slot_block_[(size_t) idx] = new_block;
                h_slot_ref_[(size_t) idx] = 1;
                slot_dirty_[(size_t) idx] = dirty ? 1 : 0;
                return (int32_t) idx;
            }
            if (h_slot_ref_[(size_t) idx] == 0) {
                KvSsdTier* prev = slot_owner_[(size_t) idx];
                const int32_t old = slot_block_[(size_t) idx];
                const bool was_dirty = slot_dirty_[(size_t) idx] != 0;
                if (prev != nullptr && old >= 0) {
                    if (prev->is_gpu_ram_busy()) {
                        if (++busy_skips >= n) {
                            busy_skips = 0;
                            std::this_thread::yield();
                        }
                        continue;
                    }
                    // Dekker handshake: publish invalidation before re-checking GPU ram_busy.
                    prev->clear_ram_table_entry(old);
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    if (prev->is_gpu_ram_busy()) {
                        prev->restore_ram_table_entry(old, (int32_t) idx);
                        if (++busy_skips >= n) {
                            busy_skips = 0;
                            std::this_thread::yield();
                        }
                        continue;
                    }
                    prev->on_shared_evict(old, (int32_t) idx, was_dirty);
                }
                slot_owner_[(size_t) idx] = owner;
                slot_block_[(size_t) idx] = new_block;
                h_slot_ref_[(size_t) idx] = 1;
                slot_dirty_[(size_t) idx] = dirty ? 1 : 0;
                return (int32_t) idx;
            }
            h_slot_ref_[(size_t) idx] = 0;
        }
    }

    // Perf P4: device-mapped view of the CLOCK ref bits, read/written by the resolve kernel on RAM L2 hits.
    // Null when the pool has not been acquired.
public:
    // Perf P4: device-mapped view of the CLOCK ref bits, read/written by the resolve kernel on RAM L2 hits.
    // Null when the pool has not been acquired.
    const uint8_t* dev_slot_refs() const {
        return d_slot_ref_;
    }

    uint64_t pinned_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        if (ref_count_ <= 0 || n_slots_ <= 0) return 0;
        const uint64_t codes = (((uint64_t) n_slots_ * slot_bytes_) + 4095ull) & ~4095ull;
        const uint64_t refs = ((uint64_t) n_slots_ + 4095ull) & ~4095ull;
        return codes + refs;
    }

    ~KvSsdSharedRamPool() {
        free_mapped_4k(h_codes_, d_codes_);
        free_mapped_4k(h_slot_ref_, d_slot_ref_);
    }

private:
    mutable std::mutex mu_;
    int ref_count_ = 0;
    int64_t n_slots_ = 0;
    uint32_t slot_bytes_ = 0;
    uint8_t* h_codes_ = nullptr;
    uint8_t* d_codes_ = nullptr;
    std::vector<KvSsdTier*> slot_owner_;
    std::vector<int32_t> slot_block_;
    uint8_t* h_slot_ref_ = nullptr;   // mapped: GPU sets bits on RAM L2 hits (perf P4)
    uint8_t* d_slot_ref_ = nullptr;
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
        } else {
            sh.cv.notify_one();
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
            std::lock_guard<std::mutex> dlk(sh.drain_mu);
            std::lock_guard<std::mutex> lk(sh.mu);
            sh.tiers.erase(std::remove(sh.tiers.begin(), sh.tiers.end(), t), sh.tiers.end());
            if (sh.tiers.empty() && sh.running) {
                sh.stop.store(true, std::memory_order_release);
                sh.running = false;
                to_join = std::move(sh.th);
                sh.cv.notify_one();
            }
        }
        if (to_join.joinable()) to_join.join();
    }

    template <typename Fn>
    void with_tier_lock(KvSsdTier* t, Fn&& fn) {
        int sid = -1;
        {
            std::lock_guard<std::mutex> lk(map_mu_);
            auto it = tier_shard_.find(t);
            if (it != tier_shard_.end()) sid = it->second;
        }
        if (sid >= 0) {
            std::lock_guard<std::mutex> lk(shards_[sid].mu);
            fn();
        } else {
            fn();
        }
    }

    ~KvSsdSharedWorker() {
        for (int s = 0; s < kMaxShards; ++s) {
            {
                std::lock_guard<std::mutex> lk(shards_[s].mu);
                shards_[s].stop.store(true, std::memory_order_release);
            }
            shards_[s].cv.notify_one();
        }
        for (int s = 0; s < kMaxShards; ++s) {
            if (shards_[s].th.joinable()) shards_[s].th.join();
        }
    }

private:
    struct Shard {
        std::mutex drain_mu;
        std::mutex mu;
        std::condition_variable cv;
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
            const double mib = (double) ssd * kKvSsdDiskBytes / 1048576.0;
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
        int sleep_ms = 1;
        bool sleeping = false;
        std::vector<KvSsdTier*> inflight;
        std::vector<KvSsdTier*> to_drain;
        inflight.reserve(32);
        to_drain.reserve(32);
        using Clk = std::chrono::steady_clock;
        Clk::time_point idle_since{};
        auto ms_since = [](Clk::time_point a) {
            return std::chrono::duration<double, std::milli>(Clk::now() - a).count();
        };
        while (!sh.stop.load(std::memory_order_acquire)) {
            bool did_work = false;
            bool need_drain = false;
            inflight.clear();
            double r_promote = 0.0, r_submit = 0.0, r_io = 0.0;
            {
                std::lock_guard<std::mutex> lk(sh.mu);
                const Clk::time_point t0 = Clk::now();
                for (KvSsdTier* t : sh.tiers) {
                    if (t->has_pending_evict_writes()) need_drain = true;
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
                r_io = ms_since(t0);
                sh.promote_ms += r_promote;
            }
            // Perf O2: wait for the submitted reads OUTSIDE sh.mu so a slow NVMe read no longer blocks
            // co-shard tiers' submit_pending_read, nor add()/remove()/with_tier_lock (reset/rewind) for the
            // whole shard. finish_pending_read touches only tier-local state and the store, none of which
            // needs sh.mu; the stats are folded back under a second short lock.
            if (!inflight.empty()) {
                const Clk::time_point tw = Clk::now();
                for (KvSsdTier* t : inflight) {
                    t->finish_pending_read();
                }
                std::lock_guard<std::mutex> lk(sh.mu);
                sh.wait_ms += ms_since(tw);
                sh.submit_ms += r_submit;
                sh.io_ms += r_io;
                ++sh.io_rounds;
            }
            // Drain deferred dirty-eviction writes OUTSIDE sh.mu so SSD write I/O does not block reads/reset/stats.
            if (need_drain) {
                std::lock_guard<std::mutex> dlk(sh.drain_mu);
                to_drain.clear();
                {
                    std::lock_guard<std::mutex> lk(sh.mu);
                    for (KvSsdTier* t : sh.tiers) {
                        if (t->has_pending_evict_writes()) to_drain.push_back(t);
                    }
                }
                for (KvSsdTier* t : to_drain) {
                    t->drain_evict_writes();
                }
                if (!to_drain.empty()) did_work = true;
            }
            if (sid == 0) {
                maybe_log_stats();
            }
            if (did_work) {
                idle_spins = 0;
                sleep_ms = 1;
                sleeping = false;
            } else if (sleeping) {
                // Back off idle wakeups from 1 ms -> 10 ms after 2 s idle to cut P3 idle wakeups 10x.
                if (Clk::now() - idle_since >= std::chrono::seconds(2) && sleep_ms < 10) {
                    sleep_ms = std::min(10, sleep_ms * 2);
                }
                std::unique_lock<std::mutex> lk(sh.mu);
                sh.cv.wait_for(lk, std::chrono::milliseconds(sleep_ms), [&] {
                    return sh.stop.load(std::memory_order_acquire);
                });
            } else {
                ++idle_spins;
                if (idle_spins < 4000) {
                    basalt::platform::cpu_relax();
                } else {
                    if (idle_spins == 4000) {
                        idle_since = Clk::now();
                    } else if ((idle_spins & 255) == 0 &&
                               Clk::now() - idle_since >= std::chrono::milliseconds(100)) {
                        sleeping = true;
                        sleep_ms = 1;
                        continue;
                    }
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

// A 4 KiB-aligned buffer kept per thread: the bounce for RAM L2 slots that are not a whole disk slot (NVFP4) on the way
// to or from the SSD. A thread_local, because evictions run on whichever thread allocates a shared RAM L2 slot.
inline uint8_t* disk_bounce(size_t bytes) {
    struct Buf {
        uint8_t* p = nullptr;
        size_t n = 0;
        ~Buf() { free_aligned_4k(p); }
    };
    thread_local Buf buf;
    if (buf.n < bytes) {
        free_aligned_4k(buf.p);
        buf.n = (bytes + 4095u) & ~size_t(4095u);
        buf.p = static_cast<uint8_t*>(alloc_aligned_4k(buf.n));
        if (!buf.p) { buf.n = 0; return nullptr; }
        std::memset(buf.p, 0, buf.n);
    }
    return buf.p;
}

// Perf M2: the same grow-on-demand thread_local scratch for the committed-range host reads (fetch_committed_range)
// and the NVFP4 warm_blocks_host bounce. Both run on whichever thread calls the API, and both sizes are fixed per
// call shape (256 slots / to_load.size() slots), so a repeated small read reuses one pinned buffer instead of
// pinning and unpinning per call -- the old per-call alloc ran under the store's A1 mutex on the read path.
inline uint8_t* read_scratch_4k(size_t bytes) {
    struct Buf {
        uint8_t* p = nullptr;
        size_t n = 0;
        ~Buf() { free_aligned_4k(p); }
    };
    thread_local Buf buf;
    if (buf.n < bytes) {
        free_aligned_4k(buf.p);
        buf.n = (bytes + 4095u) & ~size_t(4095u);
        buf.p = static_cast<uint8_t*>(alloc_aligned_4k(buf.n));
        if (!buf.p) { buf.n = 0; return nullptr; }
    }
    return buf.p;
}

}  // namespace basalt::kernels
