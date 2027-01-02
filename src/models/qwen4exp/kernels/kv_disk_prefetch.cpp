// src/models/qwen4exp/kernels/kv_disk_prefetch.cpp - host async DirectFile prefetch engine for KvDiskBacking.
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>

#include "basalt/platform/compiler.hpp"
#include "basalt/platform/system.hpp"

namespace basalt::kernels {
namespace {

constexpr uint32_t kMaxReadInFlight = kKvDiskMaxReadInFlight;
constexpr uint32_t kMaxCoalesceBlocks = 64;
constexpr uint64_t kPfTagBit = 1ull << 62;

inline uint64_t make_pf_tag(uint32_t gen, uint32_t r_idx) {
    return kPfTagBit | (static_cast<uint64_t>(gen & 0x3FFFFFFFu) << 32) | static_cast<uint64_t>(r_idx);
}

inline bool is_pf_tag(uint64_t tag) { return (tag & kPfTagBit) != 0; }
inline uint32_t pf_tag_gen(uint64_t tag) { return static_cast<uint32_t>((tag >> 32) & 0x3FFFFFFFu); }
inline uint32_t pf_tag_run(uint64_t tag) { return static_cast<uint32_t>(tag & 0xFFFFFFFFull); }

}  // namespace

bool KvDiskBacking::init_prefetch(std::string& err) {
    if (fmt_ == kKvQ4) {   // NVFP4 carries its scales inline: no INT8 key cache, no prefetch pipeline
        pf_cap_ = 0;
        return true;
    }
    pf_cap_ = std::min<int64_t>(staging_blocks_, kKvDiskMaxPrefetchBlocks);
    const size_t pf_blk_bytes = (size_t) pf_cap_ * sizeof(int32_t);
    {
        void* h = nullptr;
        void* d = nullptr;
        const cudaError_t e1 = cudaHostAlloc(&h, pf_blk_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
        if (e1 != cudaSuccess) {
            err = std::string("kv_disk pf_blocks: cudaHostAlloc: ") + cudaGetErrorString(e1);
            return false;
        }
        std::memset(h, 0, pf_blk_bytes);
        const cudaError_t e2 = cudaHostGetDevicePointer(&d, h, 0);
        if (e2 != cudaSuccess) {
            cudaFreeHost(h);
            err = std::string("kv_disk pf_blocks: cudaHostGetDevicePointer: ") + cudaGetErrorString(e2);
            return false;
        }
        h_pf_blocks_ = static_cast<int32_t*>(h);
        d_pf_blocks_ = static_cast<int32_t*>(d);
        actual_bytes_.pinned += pf_blk_bytes;
    }

    const size_t pf_code_bytes = (size_t) pf_cap_ * (size_t) page_bytes_;
    h_pf_codes_ = static_cast<uint8_t*>(platform::DirectFile::alloc_aligned(pf_code_bytes));
    if (h_pf_codes_ == nullptr) {
        err = "kv_disk: aligned prefetch buffer allocation failed";
        return false;
    }
    actual_bytes_.pageable += pf_code_bytes;

    if (shapes_.idx_dim > 0) {
        const size_t q8_bytes = (size_t) n_layers_ * (size_t) max_blocks_ * (size_t) shapes_.idx_dim;
        const size_t sc_bytes = (size_t) n_layers_ * (size_t) max_blocks_ * sizeof(uint16_t);
        const size_t sy_bytes = (size_t) n_layers_ * sizeof(int32_t);
        if (cudaMalloc(&d_idx_q8p_codes_, q8_bytes) != cudaSuccess ||
            cudaMemset(d_idx_q8p_codes_, 0, q8_bytes) != cudaSuccess) {
            err = "kv_disk: cudaMalloc idx_q8p_codes failed";
            return false;
        }
        actual_bytes_.vram += q8_bytes;
        if (cudaMalloc(&d_idx_q8p_scales_, sc_bytes) != cudaSuccess ||
            cudaMemset(d_idx_q8p_scales_, 0, sc_bytes) != cudaSuccess) {
            err = "kv_disk: cudaMalloc idx_q8p_scales failed";
            return false;
        }
        actual_bytes_.vram += sc_bytes;
        if (cudaMalloc(&d_idx_q8p_synced_, sy_bytes) != cudaSuccess ||
            cudaMemset(d_idx_q8p_synced_, 0, sy_bytes) != cudaSuccess) {
            err = "kv_disk: cudaMalloc idx_q8p_synced failed";
            return false;
        }
        actual_bytes_.vram += sy_bytes;
    }

    const size_t hist_bytes = (size_t) kKvDiskPfMaxRows * (size_t) kKvDiskPfHistBins * sizeof(uint32_t);
    const size_t ctl_bytes = (size_t) (kKvDiskPfMaxRows + 8) * sizeof(int32_t);
    if (cudaMalloc(&d_pf_hist_, hist_bytes) != cudaSuccess || cudaMemset(d_pf_hist_, 0, hist_bytes) != cudaSuccess) {
        err = "kv_disk: cudaMalloc pf_hist failed";
        return false;
    }
    actual_bytes_.vram += hist_bytes;
    if (cudaMalloc(&d_pf_ctl_, ctl_bytes) != cudaSuccess || cudaMemset(d_pf_ctl_, 0, ctl_bytes) != cudaSuccess) {
        err = "kv_disk: cudaMalloc pf_ctl failed";
        return false;
    }
    actual_bytes_.vram += ctl_bytes;

    pf_.blocks.reserve((size_t) pf_cap_);
    pf_.runs.reserve((size_t) pf_cap_);
    pf_.blk_to_run.reserve((size_t) pf_cap_);
    pf_.run_state.reserve((size_t) pf_cap_);
    pf_ready_hits_.reserve((size_t) staging_blocks_);
    pf_pending_hits_.reserve((size_t) staging_blocks_);
    pf_miss_rem_.reserve((size_t) staging_blocks_);
    return true;
}

void KvDiskBacking::release_prefetch() {
    platform::DirectFile::free_aligned(h_pf_codes_);
    h_pf_codes_ = nullptr;
    if (h_pf_blocks_ != nullptr) {
        cudaFreeHost(h_pf_blocks_);
        h_pf_blocks_ = nullptr;
    }
    d_pf_blocks_ = nullptr;
    if (d_idx_q8p_codes_ != nullptr) { cudaFree(d_idx_q8p_codes_); d_idx_q8p_codes_ = nullptr; }
    if (d_idx_q8p_scales_ != nullptr) { cudaFree(d_idx_q8p_scales_); d_idx_q8p_scales_ = nullptr; }
    if (d_idx_q8p_synced_ != nullptr) { cudaFree(d_idx_q8p_synced_); d_idx_q8p_synced_ = nullptr; }
    if (d_pf_hist_ != nullptr) { cudaFree(d_pf_hist_); d_pf_hist_ = nullptr; }
    if (d_pf_ctl_ != nullptr) { cudaFree(d_pf_ctl_); d_pf_ctl_ = nullptr; }
    pf_ = PrefetchFlight{};
    pf_ready_hits_.clear();
    pf_ready_hits_.shrink_to_fit();
    pf_pending_hits_.clear();
    pf_pending_hits_.shrink_to_fit();
    pf_miss_rem_.clear();
    pf_miss_rem_.shrink_to_fit();
    pf_cap_ = 0;
}

void KvDiskBacking::reset_prefetch_device(int layer, int32_t limit) {
    if (d_idx_q8p_synced_ == nullptr) return;
    if (layer < 0) {
        if (limit <= 0 && n_layers_ > 0)
            (void) cudaMemset(d_idx_q8p_synced_, 0, (size_t) n_layers_ * sizeof(int32_t));
        else
            for (int l = 0; l < n_layers_; ++l) kv_disk_idx_q8p_rewind(prefetch_dev(l), limit, nullptr);
    } else if (layer < n_layers_) {
        kv_disk_idx_q8p_rewind(prefetch_dev(layer), limit, nullptr);
    }
    // Complete the default-stream rewind before callers enqueue work on non-blocking streams.
    (void) cudaStreamSynchronize(nullptr);
}

KvDiskPrefetchDev KvDiskBacking::prefetch_dev(int layer) const {
    KvDiskPrefetchDev d{};
    if (layer < 0 || layer >= n_layers_ || d_idx_q8p_codes_ == nullptr) return d;
    d.doorbell = d_doorbell_;
    d.pf_blocks = d_pf_blocks_;
    d.idx_q8p_codes = d_idx_q8p_codes_ + (int64_t) layer * max_blocks_ * shapes_.idx_dim;
    d.idx_q8p_scales = d_idx_q8p_scales_ + (int64_t) layer * max_blocks_;
    d.idx_q8p_synced = d_idx_q8p_synced_ + layer;
    d.pf_hist = d_pf_hist_;
    d.pf_ctl = d_pf_ctl_;
    d.flushed_blocks = d_flushed_blocks_ != nullptr ? (d_flushed_blocks_ + layer) : nullptr;
    d.max_blocks = max_blocks_;
    d.pf_cap = pf_cap_;
    d.idx_dim = (int) shapes_.idx_dim;
    d.layer = layer;
    return d;
}

void KvDiskBacking::drain_prefetch() {
    if (!prefetch_enabled() || !initialized_.load(std::memory_order_acquire) || !worker_.joinable()) return;
    uint64_t target = 0;
    {
        std::lock_guard<std::mutex> lk(drain_mu_);
        target = ++drain_req_;
        drain_pending_.store(true, std::memory_order_release);
    }
    file_.wake();
    std::unique_lock<std::mutex> lk(drain_mu_);
    drain_cv_.wait(lk, [&] { return drain_ack_ >= target || !initialized_.load(std::memory_order_acquire); });
}

void KvDiskBacking::pump_prefetch_cqes(bool block_all) {
    platform::Completion comps[128];
    while (pf_.runs_completed < pf_.runs_submitted) {
        const int n = file_.wait(comps, 128, block_all ? 50 : 0);
        if (n < 0) {
            pf_.runs_completed = pf_.runs_submitted;
            pf_.active_layer = -1;
            pf_.count = 0;
            return;
        }
        if (n == 0) {
            if (!block_all || stop_requested_.load(std::memory_order_acquire)) break;
            continue;
        }
        for (int j = 0; j < n; ++j) {
            if (comps[j].tag == platform::DirectFile::WAKE_TAG || !is_pf_tag(comps[j].tag)) continue;
            if (pf_tag_gen(comps[j].tag) != (pf_.gen & 0x3FFFFFFFu)) continue;
            const uint32_t r_idx = pf_tag_run(comps[j].tag);
            if (r_idx < pf_.runs_total) {
                const uint32_t expect = static_cast<uint32_t>(pf_.runs[r_idx] & 0xFFFFFFFFull) *
                                        static_cast<uint32_t>(page_bytes_);
                pf_.run_state[r_idx] = (comps[j].ok && comps[j].bytes == expect) ? 1u : 2u;
                ++pf_.runs_completed;
            }
        }
        // Only submit more prefetch runs when not draining.
        if (!block_all && pf_.runs_submitted < pf_.runs_total &&
            (pf_.runs_submitted - pf_.runs_completed) < kMaxReadInFlight) {
            const uint32_t room = kMaxReadInFlight - (pf_.runs_submitted - pf_.runs_completed);
            const uint32_t want = std::min<uint32_t>(pf_.runs_total - pf_.runs_submitted, room);
            platform::ReadRequest reqs[kMaxReadInFlight];
            for (uint32_t i = 0; i < want; ++i) {
                const uint32_t r_idx = pf_.runs_submitted + i;
                const uint32_t start = static_cast<uint32_t>(pf_.runs[r_idx] >> 32);
                const uint32_t n_blks = static_cast<uint32_t>(pf_.runs[r_idx] & 0xFFFFFFFFull);
                reqs[i] = platform::ReadRequest{
                    file_offset(pf_.active_layer, pf_.blocks[start]),
                    h_pf_codes_ + (size_t) start * (size_t) page_bytes_,
                    n_blks * static_cast<uint32_t>(page_bytes_),
                    make_pf_tag(pf_.gen, r_idx),
                };
            }
            std::string err;
            const size_t n_acc = file_.submit_batch(reqs, want, err);
            pf_.runs_submitted += static_cast<uint32_t>(n_acc);
            if (n_acc < want) pf_.runs_total = pf_.runs_submitted;
        }
        if (!block_all) break;
    }
    if (block_all && pf_.runs_completed >= pf_.runs_submitted) {
        pf_.active_layer = -1;
        pf_.count = 0;
        pf_.runs_total = pf_.runs_submitted = pf_.runs_completed = 0;
    }
}

void KvDiskBacking::handle_prefetch_request(uint32_t layer, uint32_t count) {
    if (error_latched_.load(std::memory_order_acquire)) return;
    if (layer >= (uint32_t) n_layers_ || count == 0 || (int64_t) count > pf_cap_) return;
    const LayerState& L = layers_[(size_t) layer];
    if (!L.registered || L.flushed_blocks <= 0) return;

    // Drain any prior layer's leftover prefetch CQEs before reusing h_pf_codes_.
    if (pf_has_inflight()) pump_prefetch_cqes(true);
    pf_.active_layer = -1;
    pf_.count = 0;
    pf_.blocks.clear();
    pf_.runs.clear();
    pf_.blk_to_run.clear();
    pf_.run_state.clear();

    for (uint32_t i = 0; i < count; ++i) {
        const int32_t blk = h_pf_blocks_[i];
        if (blk >= 0 && (int64_t) blk < L.flushed_blocks) pf_.blocks.push_back(blk);
    }
    if (pf_.blocks.empty()) return;
    std::sort(pf_.blocks.begin(), pf_.blocks.end());
    pf_.blocks.erase(std::unique(pf_.blocks.begin(), pf_.blocks.end()), pf_.blocks.end());

    const uint32_t n_blks = static_cast<uint32_t>(pf_.blocks.size());
    pf_.blk_to_run.resize(n_blks);
    for (uint32_t r = 0; r < n_blks;) {
        const int32_t start_blk = pf_.blocks[r];
        uint32_t len = 1;
        while (r + len < n_blks && len < kMaxCoalesceBlocks && pf_.blocks[r + len] == start_blk + (int32_t) len)
            ++len;
        const uint32_t r_idx = static_cast<uint32_t>(pf_.runs.size());
        pf_.runs.push_back((static_cast<uint64_t>(r) << 32) | static_cast<uint64_t>(len));
        for (uint32_t k = 0; k < len; ++k) pf_.blk_to_run[r + k] = r_idx;
        r += len;
    }

    pf_.active_layer = static_cast<int>(layer);
    pf_.gen = (pf_.gen + 1) & 0x3FFFFFFFu;
    pf_.count = n_blks;
    pf_.runs_total = static_cast<uint32_t>(pf_.runs.size());
    pf_.runs_submitted = 0;
    pf_.runs_completed = 0;
    pf_.run_state.assign(pf_.runs_total, 0u);

    const uint32_t want = std::min<uint32_t>(pf_.runs_total, kMaxReadInFlight);
    platform::ReadRequest reqs[kMaxReadInFlight];
    for (uint32_t i = 0; i < want; ++i) {
        const uint32_t start = static_cast<uint32_t>(pf_.runs[i] >> 32);
        const uint32_t len = static_cast<uint32_t>(pf_.runs[i] & 0xFFFFFFFFull);
        reqs[i] = platform::ReadRequest{
            file_offset(pf_.active_layer, pf_.blocks[start]),
            h_pf_codes_ + (size_t) start * (size_t) page_bytes_,
            len * static_cast<uint32_t>(page_bytes_),
            make_pf_tag(pf_.gen, i),
        };
    }
    std::string err;
    const size_t n_acc = file_.submit_batch(reqs, want, err);
    pf_.runs_submitted = static_cast<uint32_t>(n_acc);
    if (n_acc < want) pf_.runs_total = pf_.runs_submitted;
    {
        std::lock_guard<std::mutex> lk(cnt_mu_);
        counters_.prefetch_reads += (uint64_t) n_blks;
        counters_.prefetch_batches += 1;
    }
}

void KvDiskBacking::resolve_with_prefetch(uint32_t layer, uint32_t count, bool multi_owner) {
    if (error_latched_.load(std::memory_order_acquire)) {
        h_doorbell_->failed = 1;
        return;
    }
    if (count == 0 || (int64_t) count > staging_blocks_ ||
        (multi_owner ? (layer >= (uint32_t) n_qsa_layers_ || h_miss_owners_ == nullptr)
                     : (layer >= (uint32_t) n_layers_))) {
        latch_error("kv_disk: invalid read request metadata");
        return;
    }
    if (!multi_owner && !layers_[(size_t) layer].registered) {
        latch_error("kv_disk: read requested for unregistered layer");
        return;
    }

    const bool pf_on = !multi_owner && prefetch_enabled();
    if (pf_on) {
        // Harvest any prefetch completions that already landed before partitioning misses.
        if (pf_has_inflight()) pump_prefetch_cqes(false);
        // Stop submitting any further unsubmitted prefetch runs once exact misses are known.
        if (pf_.runs_submitted < pf_.runs_total) pf_.runs_total = pf_.runs_submitted;
    }

    miss_scratch_.resize(count);
    uint64_t prev_key = 0;
    bool sorted = true;
    for (uint32_t i = 0; i < count; ++i) {
        int32_t stream_id = static_cast<int32_t>(layer);
        if (multi_owner) {
            const int32_t owner = h_miss_owners_[i];
            if (owner < 0 || owner >= n_slots_) {
                latch_error("kv_disk: read requested for out-of-range owner " + std::to_string(owner));
                return;
            }
            stream_id = owner * n_qsa_layers_ + static_cast<int32_t>(layer);
            if (!layers_[(size_t) stream_id].registered) {
                latch_error("kv_disk: read requested for unregistered slot layer");
                return;
            }
        }
        const int32_t blk = h_miss_blocks_[i];
        if (blk < 0 || (int64_t) blk >= layers_[(size_t) stream_id].flushed_blocks) {
            latch_error("kv_disk: read requested for out-of-range or un-flushed block " + std::to_string(blk));
            return;
        }
        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(stream_id)) << 32) |
                             static_cast<uint64_t>(static_cast<uint32_t>(blk));
        if (i > 0 && key < prev_key) sorted = false;
        prev_key = key;
        miss_scratch_[i] = MissEntry{key, h_miss_slots_[i]};
    }
    if (!sorted) {
        std::sort(miss_scratch_.begin(), miss_scratch_.end(),
                  [](const MissEntry& a, const MissEntry& b) { return a.key < b.key; });
    }

    // Two-pointer merge of sorted exact misses against sorted prefetched blocks (deferring all host memcpys of
    // scales and ready prefetch blocks until AFTER residual DirectFile reads are submitted so copies overlap NVMe).
    const bool pf_match = pf_on && pf_.active_layer == static_cast<int>(layer) && pf_.count > 0;
    pf_ready_hits_.clear();
    pf_pending_hits_.clear();
    pf_miss_rem_.clear();
    run_scratch_.clear();
    uint64_t pf_hits = 0;

    if (!pf_match) {
        for (uint32_t r = 0; r < count;) {
            const uint64_t start_key = miss_scratch_[r].key;
            uint32_t len = 1;
            while (r + len < count && len < kMaxCoalesceBlocks &&
                   miss_scratch_[r + len].key == start_key + static_cast<uint64_t>(len)) {
                ++len;
            }
            run_scratch_.push_back((static_cast<uint64_t>(r) << 32) | static_cast<uint64_t>(len));
            r += len;
        }
    } else {
        uint32_t pf_idx = 0;
        for (uint32_t i = 0; i < count; ++i) {
            const int32_t blk = static_cast<int32_t>(miss_scratch_[i].key & 0xFFFFFFFFull);
            bool covered = false;
            while (pf_idx < pf_.count && pf_.blocks[pf_idx] < blk) ++pf_idx;
            if (pf_idx < pf_.count && pf_.blocks[pf_idx] == blk) {
                const uint32_t r_idx = pf_.blk_to_run[pf_idx];
                if (r_idx < pf_.runs_submitted) {
                    const uint8_t st = pf_.run_state[r_idx];
                    if (st == 1u) {
                        pf_ready_hits_.push_back(PendingPfHit{i, pf_idx, 0u});
                        ++pf_hits;
                        covered = true;
                    } else if (st == 0u) {
                        pf_pending_hits_.push_back(PendingPfHit{i, pf_idx, r_idx});
                        ++pf_hits;
                        covered = true;
                    }
                }
            }
            if (!covered) pf_miss_rem_.push_back(i);
        }
        // Coalesce ONLY residual unpredicted misses contiguous in both miss index and block ID.
        const uint32_t n_rem = static_cast<uint32_t>(pf_miss_rem_.size());
        for (uint32_t p = 0; p < n_rem;) {
            const uint32_t start_i = pf_miss_rem_[p];
            const uint64_t start_key = miss_scratch_[start_i].key;
            uint32_t len = 1;
            while (p + len < n_rem && len < kMaxCoalesceBlocks && pf_miss_rem_[p + len] == start_i + len &&
                   miss_scratch_[start_i + len].key == start_key + static_cast<uint64_t>(len)) {
                ++len;
            }
            run_scratch_.push_back((static_cast<uint64_t>(start_i) << 32) | static_cast<uint64_t>(len));
            p += len;
        }
    }

    const uint32_t n_runs = static_cast<uint32_t>(run_scratch_.size());
    uint32_t next_run = 0;
    uint32_t completed_runs = 0;
    uint32_t pending_hits_left = static_cast<uint32_t>(pf_pending_hits_.size());
    bool host_copies_done = false;
    bool read_ok = true;
    std::string first_err;
    std::string err;

    platform::ReadRequest reqs[kMaxReadInFlight];
    platform::Completion comps[128];

    auto do_host_copies = [&]() {
        if (host_copies_done) return;
        host_copies_done = true;
        if (!sorted || half_scale_elems_ > 0) {
            for (uint32_t i = 0; i < count; ++i) {
                const MissEntry& e = miss_scratch_[i];
                const int stream_id = static_cast<int>(e.key >> 32);
                const int32_t blk = static_cast<int32_t>(e.key & 0xFFFFFFFFull);
                if (!sorted) h_miss_slots_[i] = e.slot;
                if (half_scale_elems_ > 0) {
                    const LayerState& Ls = layers_[(size_t) stream_id];
                    std::memcpy(h_stage_scales_ + (size_t) i * 2 * (size_t) half_scale_elems_,
                                Ls.h_k_scale.data() + (size_t) blk * (size_t) half_scale_elems_,
                                (size_t) half_scale_bytes_);
                    std::memcpy(h_stage_scales_ + ((size_t) i * 2 + 1) * (size_t) half_scale_elems_,
                                Ls.h_v_scale.data() + (size_t) blk * (size_t) half_scale_elems_,
                                (size_t) half_scale_bytes_);
                }
            }
        }
        for (const PendingPfHit& rh : pf_ready_hits_) {
            std::memcpy(h_stage_codes_ + (size_t) rh.miss_idx * (size_t) page_bytes_,
                        h_pf_codes_ + (size_t) rh.pf_idx * (size_t) page_bytes_, (size_t) page_bytes_);
        }
    };

    auto finish_pf_run = [&](uint32_t pf_run, bool ok) {
        for (PendingPfHit& ph : pf_pending_hits_) {
            if (ph.pf_run != pf_run) continue;
            if (ok) {
                std::memcpy(h_stage_codes_ + (size_t) ph.miss_idx * (size_t) page_bytes_,
                            h_pf_codes_ + (size_t) ph.pf_idx * (size_t) page_bytes_, (size_t) page_bytes_);
            } else {
                // Re-read this block via exact fallback path if its prefetch CQE failed.
                const int32_t blk = static_cast<int32_t>(miss_scratch_[ph.miss_idx].key & 0xFFFFFFFFull);
                std::string rerr;
                if (!file_.read_all(file_offset((int) layer, blk),
                                    h_stage_codes_ + (size_t) ph.miss_idx * (size_t) page_bytes_,
                                    static_cast<uint32_t>(page_bytes_), rerr)) {
                    read_ok = false;
                    if (first_err.empty()) first_err = "kv_disk: fallback read failed: " + rerr;
                }
            }
            ph.pf_run = UINT32_MAX;
            --pending_hits_left;
        }
    };

    while (completed_runs < n_runs || pending_hits_left > 0) {
        if (read_ok && next_run < n_runs && (next_run - completed_runs) < kMaxReadInFlight) {
            const uint32_t room = kMaxReadInFlight - (next_run - completed_runs);
            const uint32_t want = std::min<uint32_t>(n_runs - next_run, room);
            for (uint32_t i = 0; i < want; ++i) {
                const uint32_t r_idx = next_run + i;
                const uint32_t start_i = static_cast<uint32_t>(run_scratch_[r_idx] >> 32);
                const uint32_t n_blks = static_cast<uint32_t>(run_scratch_[r_idx] & 0xFFFFFFFFull);
                const uint64_t k0 = miss_scratch_[start_i].key;
                const int stream_id = static_cast<int>(k0 >> 32);
                const int32_t blk0 = static_cast<int32_t>(k0 & 0xFFFFFFFFull);
                reqs[i] = platform::ReadRequest{
                    file_offset(stream_id, blk0),
                    h_stage_codes_ + (size_t) start_i * (size_t) page_bytes_,
                    n_blks * static_cast<uint32_t>(page_bytes_),
                    static_cast<uint64_t>(r_idx),
                };
            }
            const size_t n_acc = file_.submit_batch(reqs, want, err);
            next_run += static_cast<uint32_t>(n_acc);
            if (n_acc < want) {
                read_ok = false;
                if (first_err.empty()) first_err = "kv_disk: DirectFile::submit_batch failed: " + err;
            }
        }

        // Overlap scale & already-completed prefetch copies with the in-flight NVMe reads.
        do_host_copies();

        if (completed_runs == next_run && pending_hits_left == 0 && !read_ok) break;

        const int n = file_.wait(comps, 128, 5000);
        if (n < 0) {
            read_ok = false;
            if (first_err.empty()) first_err = "kv_disk: DirectFile::wait failed";
            break;
        }
        if (n == 0) {
            if (stop_requested_.load(std::memory_order_acquire)) {
                read_ok = false;
                if (first_err.empty()) first_err = "kv_disk: worker stopped during pending read";
                break;
            }
            continue;
        }
        for (int j = 0; j < n; ++j) {
            const uint64_t tag = comps[j].tag;
            if (tag == platform::DirectFile::WAKE_TAG) continue;
            if (is_pf_tag(tag)) {
                if (pf_tag_gen(tag) == (pf_.gen & 0x3FFFFFFFu)) {
                    const uint32_t pf_run = pf_tag_run(tag);
                    if (pf_run < pf_.runs_total) {
                        const uint32_t expect = static_cast<uint32_t>(pf_.runs[pf_run] & 0xFFFFFFFFull) *
                                                static_cast<uint32_t>(page_bytes_);
                        const bool ok = comps[j].ok && comps[j].bytes == expect;
                        pf_.run_state[pf_run] = ok ? 1u : 2u;
                        ++pf_.runs_completed;
                        if (pending_hits_left > 0) finish_pf_run(pf_run, ok);
                    }
                }
                continue;
            }
            const uint64_t r_idx = tag;
            const uint32_t expect = (r_idx < (uint64_t) n_runs)
                                        ? static_cast<uint32_t>(run_scratch_[(size_t) r_idx] & 0xFFFFFFFFull) *
                                              static_cast<uint32_t>(page_bytes_)
                                        : 0u;
            if (!comps[j].ok || expect == 0 || comps[j].bytes != expect) {
                read_ok = false;
                if (first_err.empty()) {
                    first_err = "kv_disk: short or failed disk read (bytes=" + std::to_string(comps[j].bytes) +
                                ", " + platform::os_error_text(comps[j].os_error) + ")";
                }
            }
            ++completed_runs;
        }
    }

    if (!read_ok) {
        latch_error(first_err);
        return;
    }
    do_host_copies();

    {
        std::lock_guard<std::mutex> lk(cnt_mu_);
        counters_.disk_reads += (uint64_t) count;
        counters_.bytes_read += (uint64_t) count * (uint64_t) page_bytes_;
        counters_.read_batches += 1;
        counters_.prefetch_hits += pf_hits;
    }
}

}  // namespace basalt::kernels
