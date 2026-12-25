// src/core/expert_tier_direct.cpp - unified-memory direct file->VRAM streaming path (shared host staging ring + SM copy).
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/region_copy.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

namespace basalt::core {

bool ExpertTier::open_direct_staging(uint64_t max_blob) {
    close_direct_staging();
    const uint64_t align = platform::DirectFile::alignment();
    // Keep the blob's offset within its first page so whole pieces land in the ring.
    if (max_blob > UINT64_MAX / kStageSlots - 2 * align) return false;
    stage_stride_ = ((max_blob + align - 1) / align + 1) * align;
    stage_bytes_ = stage_stride_ * (uint64_t) kStageSlots;
    stage_mapped_ = 0;
    std::vector<int> host_devices;
    host_devices.reserve(s_.gpus.cards.size());
    for (const auto& c : s_.gpus.cards) host_devices.push_back(c.device);
    const bool scoped = !host_devices.empty();
    const bool all_devices = scoped ? host_devices.size() > 1 : true;
    stage_buf_ = core::vmm::alloc_host(stage_bytes_, stage_mapped_, all_devices, scoped ? &host_devices : nullptr);
    if (stage_buf_ != nullptr) {
        stage_dev_ = stage_buf_;
    } else {
        void* p = nullptr;
        void* dp = nullptr;
        if (cudaHostAlloc(&p, (size_t) stage_bytes_, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostGetDevicePointer(&dp, p, 0) != cudaSuccess || dp == nullptr) {
            (void) cudaGetLastError();
            if (p) cudaFreeHost(p);
            stage_stride_ = stage_bytes_ = 0;
            return false;
        }
        stage_buf_ = static_cast<uint8_t*>(p);
        stage_dev_ = static_cast<const uint8_t*>(dp);
    }
    for (int i = 0; i < kStageSlots; ++i) {
        if (cudaEventCreateWithFlags(&stage_ev_[i], cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            close_direct_staging();
            return false;
        }
        stage_in_flight_[i] = false;
    }
    stage_head_ = 0;
    return true;
}

void ExpertTier::close_direct_staging() {
    for (int i = 0; i < kStageSlots; ++i) {
        if (stage_ev_[i]) {
            if (stage_in_flight_[i]) cudaEventSynchronize(stage_ev_[i]);
            cudaEventDestroy(stage_ev_[i]);
            stage_ev_[i] = nullptr;
        }
        stage_in_flight_[i] = false;
    }
    if (stage_buf_) {
        if (stage_mapped_ > 0) core::vmm::free_host(stage_buf_, stage_mapped_);
        else cudaFreeHost(stage_buf_);
        stage_buf_ = nullptr;
        stage_dev_ = nullptr;
        stage_mapped_ = 0;
    }
    stage_stride_ = 0;
    stage_bytes_ = 0;
    stage_head_ = 0;
    direct_pending_.clear();
}

void ExpertTier::wait_stage_all() {
    for (int i = 0; i < kStageSlots; ++i) {
        if (stage_ev_[i] && stage_in_flight_[i]) {
            cudaEventSynchronize(stage_ev_[i]);
            stage_in_flight_[i] = false;
        }
    }
}

void ExpertTier::drain_direct_pending() {
    // An interrupted CPU-only batch has no pending VRAM slots, but still owns the reader and ring.
    if (direct_pending_.empty() && !(direct_vram_ssd_ && reads_.busy())) return;
    std::string rerr;
    (void) reads_.wait(rerr);
    for (const DirectPending& p : direct_pending_) {
        if (p.vram_slot >= 0 && p.vram_slot < (int32_t) owner_.size()) {
            owner_[(size_t) p.vram_slot] = -1;
            busy_[(size_t) p.vram_slot] = 0;
        }
    }
    direct_pending_.clear();
}

bool ExpertTier::keep_for_prompt(uint64_t bytes, uint64_t free_bytes) {
    if (!can_keep_for_prompt()) return false;
    if (free_bytes < free_floor_) return false;
    const uint64_t room = free_bytes - free_floor_;
    int64_t keep = ext_.mapped_bytes();
    if (room < bytes) {
        if (!ext_.segmented() || bytes - room >= (uint64_t) keep) return false;
        // shrink rounds up. Stop at the last boundary which actually releases the deficit.
        keep = ext_.seg_start_below(keep - (int64_t) (bytes - room) + 1);
        if (keep <= 0) return false;
    }
    shrink_ext(keep);
    return keeping_for_prompt();
}

bool ExpertTier::open_extension(const std::vector<int64_t>& sizes, std::string& err) {
    if (keeping_for_prompt()) {
        // Replanning a different layout always drops the retained slots via lend_all().
        const int64_t mapped = ext_.mapped_bytes();
        if (!ext_.segmented() || ext_.grow(INT64_MAX, err)) {
            const int64_t added = ext_.mapped_bytes() - mapped;
            if (!added) return true;
            const cudaError_t zero = cudaMemsetAsync(ext_.device_slot(0) + mapped, 0, (size_t) added, copy_stream_);
            const cudaError_t ready = zero == cudaSuccess ? cudaStreamSynchronize(copy_stream_) : zero;
            if (ready == cudaSuccess) return true;
            err = std::string("clearing remapped expert slots: ") + cudaGetErrorString(ready);
            tier_failed_ = true;
            shrink();
            return false;
        }
        // A partial remap cannot serve decode. Retry the ordinary cold open.
        shrink();
    }
    if (direct_vram_ssd_ && s_.keep_direct && s_.lend_segment && vmm::supported()) {
        ext_.set_segment_bytes((int64_t) s_.lend_segment);
        if (ext_.open_sized(sizes, n_layers_, n_expert_, err, copy_stream_)) return true;
        ext_.set_segment_bytes(0);
        (void) cudaGetLastError();
    }
    return ext_.open_sized(sizes, n_layers_, n_expert_, err, copy_stream_);
}

void ExpertTier::seed_direct_ext() {
    std::vector<int32_t> kept;
    kept.swap(kept_direct_);
    if (!direct_vram_ssd_ || ext_per_layer_ <= 0 || !reads_.is_open() || stage_buf_ == nullptr) return;
    drain_direct_pending();
    std::string rerr;
    if (!reads_.wait(rerr)) {
        basalt::log::warn(s_.area.c_str(), "VRAM direct file tier seed skipped: %s", rerr.c_str());
        return;
    }
    wait_stage_all();
    const auto t0 = std::chrono::steady_clock::now();
    struct Item {
        int layer;
        int expert;
        int32_t slot;
        uint64_t bytes;
        bool reuse = false;
    };
    const int64_t nb = base_slots();
    std::vector<Item> items;
    items.reserve((size_t) n_layers_ * (size_t) ext_per_layer_);
    for (int l = 0; l < n_layers_; ++l) {
        const size_t base = (size_t) l * (size_t) n_expert_;
        const int64_t xlo = nb + (int64_t) l * ext_per_layer_;
        std::vector<uint8_t> claimed((size_t) ext_per_layer_, 0);
        int64_t free_slots = 0;
        for (int64_t s = 0; s < ext_per_layer_; ++s) {
            if (owner_[(size_t) (xlo + s)] >= 0) claimed[(size_t) s] = 1;
            else ++free_slots;
        }
        auto place_one = [&](int e) {
            if (free_slots <= 0) return;
            if (e < 0 || e >= n_expert_ || res_[base + (size_t) e] >= 0) return;
            // Avoid queuing duplicates within the same layer when recall_ overlaps ranked().
            for (size_t k = items.size(); k > 0 && items[k - 1].layer == l; --k)
                if (items[k - 1].expert == e) return;
            const uint64_t bytes = blob_bytes_at(l, e);
            // Tightest-fit empty ext_ slot matching capacity (respects multi-class ext_cap_ on v8 packs).
            int64_t best_s = -1;
            uint64_t best_cap = ~0ull;
            for (int64_t s = 0; s < ext_per_layer_; ++s) {
                if (claimed[(size_t) s]) continue;
                const uint64_t cap = slot_cap(l, (int32_t) (xlo + s));
                if (cap >= bytes && cap < best_cap) {
                    best_cap = cap;
                    best_s = s;
                }
            }
            if (best_s < 0) return;
            claimed[(size_t) best_s] = 1;
            --free_slots;
            items.push_back({l, e, (int32_t) (xlo + best_s), bytes});
        };
        if (l < (int) recall_.size()) {
            for (int32_t e : recall_[(size_t) l]) place_one(e);
            recall_[(size_t) l].clear();
        }
        for (int r = 0; r < n_expert_ && free_slots > 0; ++r) place_one(ranked(l, r));
    }
    if (items.empty()) return;
    // Keep the cold refill's logical slots and timestamps, including its tie breaks. Only
    // permute physical addresses of equal capacity in the same layer, before any writes.
    if (!kept.empty()) {
        size_t reused = 0;
        direct_phys_.resize((size_t) ext_.slots());
        std::iota(direct_phys_.begin(), direct_phys_.end(), 0);
        for (auto& it : items) {
            const int32_t src = kept[(size_t) it.layer * n_expert_ + it.expert];
            if (src < 0 || src / ext_per_layer_ != it.layer || slot_cap(it.layer, (int32_t) (nb + src)) != slot_cap(it.layer, it.slot))
                continue;
            auto first = direct_phys_.begin() + it.layer * ext_per_layer_;
            auto last = first + ext_per_layer_;
            auto at = std::find(first, last, src);
            if (at == last) continue;
            std::swap(*at, direct_phys_[(size_t) (it.slot - nb)]);
            it.reuse = true;
            ++reused;
        }
        basalt::log::info(s_.area.c_str(), "VRAM direct file tier reused %zu of %zu ext experts", reused, items.size());
    }
    size_t seeded = 0;
    uint64_t total_bytes = 0;
    std::vector<FileReads::Blob> batch;
    batch.reserve((size_t) kStageSlots);
    SpanCopy spans[kStageSlots];
    for (size_t i = 0; i < items.size(); i += (size_t) kStageSlots) {
        const size_t n = std::min<size_t>((size_t) kStageSlots, items.size() - i);
        batch.clear();
        for (size_t j = 0; j < n; ++j) {
            const Item& it = items[i + j];
            if (it.reuse) continue;
            const size_t k = batch.size();
            uint8_t* stage = stage_buf_ + k * stage_stride_;
            batch.push_back({blob_off_at(it.layer, it.expert), it.bytes, stage});
            spans[k] = {const_cast<uint8_t*>(slot_ptr(it.slot)), stage_dev_ + k * stage_stride_, it.bytes};
        }
        if (!batch.empty()) {
            reads_.start(batch);
            if (!reads_.wait(rerr)) {
                basalt::log::warn(s_.area.c_str(), "VRAM direct file tier seed read failed: %s", rerr.c_str());
                break;
            }
            const cudaError_t ce = core::copy_spans_sm(spans, (int) batch.size(), copy_stream_);
            if (ce != cudaSuccess || cudaStreamSynchronize(copy_stream_) != cudaSuccess) {
                (void) cudaGetLastError();
                basalt::log::warn(s_.area.c_str(), "VRAM direct file tier seed copy failed");
                break;
            }
            ext_zero_pending_ = false;
        }
        for (size_t j = 0; j < n; ++j) {
            const Item& it = items[i + j];
            const size_t idx = (size_t) it.layer * (size_t) n_expert_ + (size_t) it.expert;
            res_[idx] = it.slot;
            owner_[(size_t) it.slot] = it.expert;
            stamp_[idx] = ++tick_;
            if (it.reuse) continue;
            total_bytes += it.bytes;
            ++seeded;
        }
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    basalt::log::info(s_.area.c_str(), "VRAM direct file tier seeded %zu ext experts (%.2f GiB) in %.2f s",
                      seeded, (double) total_bytes / 1073741824.0, sec);
}

int ExpertTier::fetch_direct_ssd(int layer, Lookup& lk, const Use* use, const int* start) {
    if (!reads_.is_open() || stage_buf_ == nullptr) return 0;
    drain_direct_pending();
    int order[kMaxK];
    int n_ord = 0;
    for (int i = 0; i < lk.k; ++i) {
        if (lk.dev[i] || lk.peer[i] || lk.dropped[i]) continue;
        order[n_ord++] = i;
    }
    if (n_ord == 0) return 0;
    if (n_ord > 1 && (use != nullptr || start != nullptr)) {
        std::stable_sort(order, order + n_ord, [&](int a, int b) {
            const int na = use ? use[a].nt : start[a + 1] - start[a];
            const int nb = use ? use[b].nt : start[b + 1] - start[b];
            return na > nb;
        });
    }
    blobs_.clear();
    direct_pending_.clear();
    int started = 0;
    const size_t base = (size_t) layer * (size_t) n_expert_;
    for (int idx = 0; idx < n_ord; ++idx) {
        const int i = order[idx];
        const int e = lk.experts[i];
        // Duplicate expert in the same lookup: reuse the slot already queued in this batch.
        int32_t dup_slot = -1;
        for (const DirectPending& dp : direct_pending_) {
            if (dp.expert == e) {
                dup_slot = dp.vram_slot;
                break;
            }
        }
        if (dup_slot >= 0) {
            lk.dev[i] = slot_ptr(dup_slot);
            lk.host[i] = nullptr;
            lk.fetched[i] = true;
            --cpu_;
            ++fetched_;
            ++started;
            continue;
        }
        if ((int) blobs_.size() >= kStageSlots) break;
        const uint64_t bytes = blob_bytes_at(layer, e);
        uint64_t best = ~0ull;
        const int32_t vslot = oldest_slot(layer, /*homes_too=*/true, best, bytes);
        if (vslot < 0 || best == tick_) continue;
        const int ss = stage_head_;
        stage_head_ = (stage_head_ + 1) % kStageSlots;
        if (stage_in_flight_[ss]) {
            cudaEventSynchronize(stage_ev_[ss]);
            stage_in_flight_[ss] = false;
        }
        const int32_t old_e = owner_[(size_t) vslot];
        uint8_t* stage = stage_buf_ + (size_t) ss * stage_stride_;
        const uint64_t align = platform::DirectFile::alignment();
        const uint64_t off = blob_off_at(layer, e), skip = off % align;
        const uint64_t span = skip + bytes, padded = (span + align - 1) / align * align;
        // A final blob can end at EOF in the middle of a page. Only request known padding.
        const uint64_t rel = off - s_.range.offset;
        const bool fits = rel <= s_.range.bytes && padded - skip <= s_.range.bytes - rel;
        blobs_.push_back({off - skip, fits ? padded : span, stage});
        // Apply the same admission margin as promote(). The CPU can consume a cold miss from the
        // ring after await_reads(), without evicting a hotter expert or faulting the mapped pack.
        if ((s_.admit_uses > 0 && !lk.again[i]) ||
            (old_e >= 0 && s_.admit_margin > 0 && !looks_.empty() &&
             looks_[base + e] < looks_[base + old_e] + s_.admit_margin)) {
            lk.host[i] = stage + skip;
            lk.reading[i] = true;
            // CPU dispatch waits on this blob, including when a GPU read precedes it.
            read_index_[i] = (int) blobs_.size() - 1;
            blobs_.back().state = &read_states_[read_index_[i]];
            continue;
        }
        if (old_e >= 0) res_[base + (size_t) old_e] = -1;
        owner_[(size_t) vslot] = e;
        busy_[(size_t) vslot] = 1;
        stamp_[base + (size_t) e] = tick_;
        direct_pending_.push_back({layer, e, vslot, ss, bytes});
        lk.dev[i] = slot_ptr(vslot);
        lk.host[i] = nullptr;
        lk.fetched[i] = true;
        --cpu_;
        ++fetched_;
        ++started;
    }
    if (!blobs_.empty()) {
        read_ += (int64_t) blobs_.size();
        reads_.start(blobs_);
    }
    return started;
}

bool ExpertTier::await_direct_ssd(cudaStream_t main, std::string& err) {
    if (direct_pending_.empty()) return true;
    // The caller has already selected the destination slots. Stop this dispatch before it can use stale bytes.
    if (!reads_.wait(err)) {
        drain_direct_pending();
        return false;
    }
    SpanCopy spans[kStageSlots];
    const int n = (int) direct_pending_.size();
    for (int i = 0; i < n; ++i) {
        const DirectPending& p = direct_pending_[(size_t) i];
        const size_t skip = blob_off_at(p.layer, p.expert) % platform::DirectFile::alignment();
        spans[i] = {const_cast<uint8_t*>(slot_ptr(p.vram_slot)), stage_dev_ + (size_t) p.stage_slot * stage_stride_ + skip,
                    p.bytes};
    }
    if (const cudaError_t ce = core::copy_spans_sm(spans, n, main); ce != cudaSuccess) {
        err = std::string("direct VRAM copy failed: ") + cudaGetErrorString(ce);
        drain_direct_pending();
        return false;
    }
    for (const DirectPending& p : direct_pending_) {
        if (const cudaError_t ce = cudaEventRecord(stage_ev_[p.stage_slot], main); ce != cudaSuccess) {
            // The copy can still be reading any of the ring slots that have no fence.
            if (cudaStreamSynchronize(main) != cudaSuccess) tier_failed_ = true;
            err = std::string("recording direct VRAM copy completion: ") + cudaGetErrorString(ce);
            drain_direct_pending();
            return false;
        }
        stage_in_flight_[p.stage_slot] = true;
    }
    for (const DirectPending& p : direct_pending_) {
        res_[(size_t) p.layer * (size_t) n_expert_ + (size_t) p.expert] = p.vram_slot;
        busy_[(size_t) p.vram_slot] = 0;
        ++promoted_;
    }
    direct_pending_.clear();
    return true;
}

bool ExpertTier::save_profile(const char* why) const {
    if (s_.expert_profile_save.empty() || n_layers_ <= 0 || n_expert_ <= 0 || tick_ == 0) return false;
    const int total_layers = s_.profile_layers > 0 ? s_.profile_layers : n_layers_;
    std::vector<std::pair<int32_t, int32_t>> ranked;
    ranked.reserve((size_t) total_layers * n_expert_);
    for (int l = 0; l < n_layers_; ++l) {
        for (int e = 0; e < n_expert_; ++e) {
            ranked.emplace_back(l, e);
        }
    }
    std::stable_sort(ranked.begin(), ranked.end(), [&](const auto& a, const auto& b) {
        const size_t ia = (size_t) a.first * n_expert_ + a.second;
        const size_t ib = (size_t) b.first * n_expert_ + b.second;
        const bool ga = res_[ia] >= 0;
        const bool gb = res_[ib] >= 0;
        if (ga != gb) return ga > gb;
        const uint64_t sa = ia < stamp_.size() ? stamp_[ia] : 0;
        const uint64_t sb = ib < stamp_.size() ? stamp_[ib] : 0;
        if (sa != sb) return sa > sb;
        return a < b;
    });
    // Preserve full profile shape (e.g. drafter layer when --spec 0 disables MTP in this tier).
    for (int l = n_layers_; l < total_layers; ++l) {
        for (int e = 0; e < n_expert_; ++e) {
            ranked.emplace_back(l, e);
        }
    }
    std::string err;
    if (core::write_expert_profile(s_.expert_profile_save, total_layers, n_expert_, ranked, err)) {
        last_profile_save_ms_ = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        basalt::log::info(s_.area.c_str(), "expert profile saved to %s (%s, %dx%d, %zu pairs, ticks=%llu)",
                          s_.expert_profile_save.c_str(), why, total_layers, n_expert_, ranked.size(), (unsigned long long) tick_);
        return true;
    }
    basalt::log::warn(s_.area.c_str(), "expert profile save failed: %s", err.c_str());
    return false;
}

bool ExpertTier::maybe_save_profile() const {
    if (s_.expert_profile_save.empty() || s_.expert_profile_save_every <= 0.0 || tick_ == 0) return false;
    const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    const int64_t interval_ms = (int64_t) (s_.expert_profile_save_every * 60000.0);
    if (last_profile_save_ms_ != 0 && now_ms - last_profile_save_ms_ < interval_ms) return false;
    return save_profile("periodic");
}

}  // namespace basalt::core
