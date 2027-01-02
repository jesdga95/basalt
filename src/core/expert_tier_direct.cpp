// src/core/expert_tier_direct.cpp - unified-memory direct file->VRAM streaming path (shared host staging ring + SM copy).
#include "basalt/core/device.hpp"
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/region_copy.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <string>
#include <tuple>
#include <vector>

namespace basalt::core {

bool ExpertTier::shared_base() const {
    return s_.shared_direct && direct_vram_ssd_ && !s_.diag_tier_frozen && peers_.empty() && !split_stage();
}

uint64_t ExpertTier::direct_capacity(uint64_t bytes) const {
    const uint64_t page = platform::DirectFile::alignment();
    return (bytes + 2 * (page - 1)) / page * page;
}

bool ExpertTier::open_direct_base(std::vector<int64_t>& sizes, bool segmented, std::string& err) {
    finish_dispatch(false);
    overflow_host_ = nullptr;
    overflow_dev_ = nullptr;
    overflow_slots_ = 0;
    logical_owner_.clear();
    logical_res_.clear();
    prompt_hits_.clear();
    prompt_until_.clear();
    slot_prefix_.clear();
    if (shared_base() && !segmented && !base_cap_.empty() && vmm::host_granularity()) {
        auto padded = sizes;
        for (auto& bytes : padded) bytes = (int64_t) direct_capacity(bytes);
        cache_.request_shared(true);
        std::string why;
        if (cache_.open_sized(padded, n_layers_, n_expert_, why) && cache_.shared()) {
            slot_prefix_.assign(sizes.size(), 0);
            basalt::log::info(s_.area.c_str(), "shared direct homes: %llu slots, %llu bytes", (unsigned long long) sizes.size(),
                              (unsigned long long) std::accumulate(padded.begin(), padded.end(), uint64_t(0)));
            return true;
        }
        cache_.close();
        (void) cudaGetLastError();
        basalt::log::warn(s_.area.c_str(), "shared direct slots unavailable, using staged reads");
    }
    cache_.request_shared(false);
    return cache_.open_sized(sizes, n_layers_, n_expert_, err);
}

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
    if (shared_fills_ || retained_count_)
        basalt::log::info(s_.area.c_str(), "shared direct fills: %llu, retained: %llu, overflow: %llu",
                          (unsigned long long) shared_fills_, (unsigned long long) retained_count_, (unsigned long long) overflow_reads_);
    shared_fills_ = retained_count_ = overflow_reads_ = 0;
    wait_overflow();
    if (overflow_ev_) cudaEventDestroy(overflow_ev_);
    overflow_ev_ = nullptr;
    overflow_used_ = false;
    mapped_reads_.clear();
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
    wait_overflow();
    for (int i = 0; i < kStageSlots; ++i) {
        if (stage_ev_[i] && stage_in_flight_[i]) {
            if (cudaEventSynchronize(stage_ev_[i]) != cudaSuccess) tier_failed_ = true;
            stage_in_flight_[i] = false;
        }
    }
}

void ExpertTier::drain_direct_pending() {
    // An interrupted CPU-only batch has no pending VRAM slots, but still owns the reader and ring.
    if (direct_pending_.empty() && !(direct_vram_ssd_ && reads_.busy())) return;
    std::string rerr;
    (void) reads_.wait(rerr);
    finish_dispatch(false);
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
    core::FileReads& reads = direct_vram_ssd_ ? reads_ : fill_reads_;
    if (ext_per_layer_ <= 0 || !reads.is_open() || stage_buf_ == nullptr) return;
    drain_direct_pending();
    std::string rerr;
    if (!reads.wait(rerr)) {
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
    items.reserve((size_t) ext_slots());
    for (int l = 0; l < n_layers_; ++l) {
        const size_t base = (size_t) l * (size_t) n_expert_;
        const int64_t xlo = nb + ext_lo(l), xn = ext_live_n(l);
        std::vector<uint8_t> claimed((size_t) xn, 0);
        int64_t free_slots = 0;
        for (int64_t s = 0; s < xn; ++s) {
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
            for (int64_t s = 0; s < xn; ++s) {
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
            std::vector<int32_t> left;
            for (int32_t e : recall_[(size_t) l]) {
                const size_t before = items.size();
                place_one(e);
                if (items.size() == before && e >= 0 && e < n_expert_ && res_[base + (size_t) e] < 0)
                    left.push_back(e);
            }
            recall_[(size_t) l] = std::move(left);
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
            reads.start(batch);
            if (!reads.wait(rerr)) {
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

bool ExpertTier::wait_overflow() {
    if (!overflow_busy_) return true;
    if (cudaEventSynchronize(overflow_ev_) != cudaSuccess) {
        tier_failed_ = true;
        return false;
    }
    overflow_busy_ = false;
    return true;
}

// Only directory changes need undoing: a failed physical destination remains vacant.
void ExpertTier::finish_dispatch(bool success) {
    if (!success) {
        for (auto it = dispatch_changes_.rbegin(); it != dispatch_changes_.rend(); ++it) {
            logical_owner_[it->slot] = it->old;
            logical_res_[it->base + it->expert] = -1;
            if (it->old >= 0) logical_res_[it->base + it->old] = it->slot;
        }
        mapped_reads_.clear();
        overflow_used_ = false;
    }
    dispatch_changes_.clear();
}

// Select the arithmetic with the unmodified admission rule and the original slot directory.
// Lookups have already stamped every active expert, including all resident hits.
void ExpertTier::direct_dispatch(int layer, const Lookup& lk, const Use* use, const int* start, bool* gpu) {
    const size_t base = (size_t) layer * n_expert_;
    int order[kMaxK], n = 0;
    for (int i = 0; i < lk.k; ++i) {
        if (lk.dropped[i]) continue;
        gpu[i] = logical_res_[base + lk.experts[i]] >= 0;
        if (!gpu[i]) order[n++] = i;
    }
    const auto rows = [&](int i) { return use ? use[i].nt : start ? start[i + 1] - start[i] : 1; };
    std::stable_sort(order, order + n, [&](int a, int b) { return rows(a) > rows(b); });
    int staged = 0;
    for (int j = 0; j < n && staged < kStageSlots; ++j) {
        const int i = order[j], e = lk.experts[i];
        if (logical_res_[base + e] >= 0) { gpu[i] = true; continue; }
        uint64_t best;
        const int slot = oldest_slot(layer, true, best, blob_bytes_at(layer, e), 0, logical_owner_.data());
        if (slot < 0 || best == tick_) continue;
        ++staged;
        const int old = logical_owner_[slot];
        if (old >= 0 && looks_[base + e] < looks_[base + old] + s_.admit_margin) continue;
        dispatch_changes_.push_back({(int) base, e, old, slot});
        if (old >= 0) logical_res_[base + old] = -1;
        logical_res_[base + e] = slot;
        logical_owner_[slot] = e;
        gpu[i] = true;
    }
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
    bool gpu[kMaxK] = {};
    const bool retained = !logical_res_.empty();
    if (retained) {
        direct_dispatch(layer, lk, use, start, gpu);
        for (int i = 0; i < lk.k; ++i) {
            if (!lk.dev[i] || gpu[i]) continue;
            lk.host[i] = lk.dev[i];
            lk.dev[i] = nullptr;
        }
    }
    if (n_ord == 0) { finish_dispatch(true); return 0; }
    if (n_ord > 1 && (use != nullptr || start != nullptr)) {
        std::stable_sort(order, order + n_ord, [&](int a, int b) {
            const int na = use ? use[a].nt : start[a + 1] - start[a];
            const int nb = use ? use[b].nt : start[b + 1] - start[b];
            return na > nb;
        });
    }
    // Reserve the bounded staging queue for required device inputs before CPU fallbacks.
    if (retained && n_ord > kStageSlots)
        std::stable_partition(order, order + n_ord, [&](int i) { return gpu[i]; });
    blobs_.clear();
    direct_pending_.clear();
    int started = 0;
    const size_t base = (size_t) layer * (size_t) n_expert_;
    const uint8_t* hits = retained && !prompt_until_.empty() && token_ <= prompt_until_[layer]
        ? prompt_hits_.data() + base : nullptr;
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
        const uint64_t bytes = blob_bytes_at(layer, e);
        if ((int) blobs_.size() >= kStageSlots) {
            // A displaced logical hit beyond the ordinary reader's queue still needs
            // device arithmetic. The idle prompt banks cover the full model window.
            if (!gpu[i]) break;
            const int extra = (int) blobs_.size() - kStageSlots;
            if (!wait_overflow()) {
                drain_direct_pending();
                finish_dispatch(false);
                return 1;
            }
            const size_t at = (size_t) extra * stage_stride_;
            blobs_.push_back({blob_off_at(layer, e), bytes, overflow_host_ + at});
            lk.dev[i] = overflow_dev_ + at;
            lk.host[i] = nullptr;
            lk.fetched[i] = true;
            overflow_used_ = true;
            ++overflow_reads_;
            ++started;
            continue;
        }
        uint64_t best = ~0ull;
        const int32_t vslot = oldest_slot(layer, /*homes_too=*/true, best, bytes, 0, nullptr, hits);
        const bool no_slot = vslot < 0 || best == tick_;
        if (no_slot && !gpu[i]) continue;
        const int ss = stage_head_;
        stage_head_ = (stage_head_ + 1) % kStageSlots;
        if (stage_in_flight_[ss]) {
            if (cudaEventSynchronize(stage_ev_[ss]) != cudaSuccess) {
                tier_failed_ = true;
                drain_direct_pending();
                finish_dispatch(false);
                return 1;
            }
            stage_in_flight_[ss] = false;
        }
        const int32_t old_e = no_slot ? -1 : owner_[(size_t) vslot];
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
        const int margin = retained ? s_.prompt_admit_margin : s_.admit_margin;
        if (no_slot || (s_.admit_uses > 0 && !lk.again[i]) ||
            (old_e >= 0 && margin > 0 && vram_by_use() && looks_[base + e] < looks_[base + old_e] + margin)) {
            if (gpu[i]) {
                lk.dev[i] = stage_dev_ + (size_t) ss * stage_stride_ + skip;
                lk.host[i] = nullptr;
                lk.fetched[i] = true;
                mapped_reads_.push_back(ss);
                ++started;
                continue;
            }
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
        // The destination is private until the read succeeds. Keep the aligned prefix
        // in this slot, never in the tail of its neighbor.
        const bool shared = cache_.shared() && vslot < base_slots();
        if (shared) {
            const auto place = phys_.empty() ? vslot : phys_[(size_t) vslot];
            auto* dst = cache_.device_slot(place);
            const bool aligned = fits && skip % 256 == 0 && (uintptr_t) dst % align == 0;
            slot_prefix_[place] = aligned ? (uint32_t) skip : 0;
            blobs_.back() = {aligned ? off - skip : off, aligned ? padded : bytes, dst};
        }
        direct_pending_.push_back({layer, e, vslot, shared ? -1 : ss, bytes});
        if (retained && !gpu[i]) {
            lk.host[i] = slot_ptr(vslot);
            lk.reading[i] = true;
            read_index_[i] = (int) blobs_.size() - 1;
            blobs_.back().state = &read_states_[read_index_[i]];
        } else {
            lk.dev[i] = slot_ptr(vslot);
            lk.host[i] = nullptr;
            lk.fetched[i] = true;
        }
        --cpu_;
        ++fetched_;
        ++started;
    }
    if (!blobs_.empty()) {
        read_ += (int64_t) blobs_.size();
        reads_.start(blobs_);
    } else finish_dispatch(true);
    return started;
}

bool ExpertTier::await_direct_ssd(cudaStream_t main, std::string& err) {
    if (tier_failed_) { err = s_.name + ": direct expert dispatch unavailable"; return false; }
    if (direct_pending_.empty()) return (mapped_reads_.empty() && !overflow_used_) || finish_reads(err);
    // The caller has already selected the destination slots. Stop this dispatch before it can use stale bytes.
    if (!reads_.wait(err)) {
        drain_direct_pending();
        return false;
    }
    SpanCopy spans[kStageSlots];
    int n = 0;
    for (const DirectPending& p : direct_pending_) {
        if (p.stage_slot < 0) continue;
        const size_t skip = blob_off_at(p.layer, p.expert) % platform::DirectFile::alignment();
        spans[n++] = {const_cast<uint8_t*>(slot_ptr(p.vram_slot)), stage_dev_ + (size_t) p.stage_slot * stage_stride_ + skip,
                      p.bytes};
    }
    if (const cudaError_t ce = n ? core::copy_spans_sm(spans, n, main) : cudaSuccess; ce != cudaSuccess) {
        err = std::string("direct VRAM copy failed: ") + cudaGetErrorString(ce);
        drain_direct_pending();
        return false;
    }
    for (const DirectPending& p : direct_pending_) {
        if (p.stage_slot < 0) continue;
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
        shared_fills_ += p.stage_slot < 0;
        ++promoted_;
    }
    direct_pending_.clear();
    finish_dispatch(true);
    return true;
}

bool ExpertTier::lend_ext_only(uint64_t beside) {
    settle();
    if (tier_failed_) return false;
    const int64_t had = slots();
    shrink();
    if (tier_failed_ || ext_per_layer_) return false;
    basalt::log::info(s_.area.c_str(), "VRAM expert tier lends %.2f GiB: %lld of its %lld slots stay (permanent homes)",
                      (double) beside / 1073741824.0, (long long) slots(), (long long) had);
    return true;
}

bool ExpertTier::eligible_for_async_grow() const {
    return homes_.main > 0 && !reads_.is_open() && !direct_vram_ssd_ && !keeping_for_prompt() && peers_.empty() &&
           !tier_failed_ && !base_zero_pending_ && !ext_loan_zero_pending_ && !ext_grow_async_ &&
           !ext_partial_lend() && !s_.refill_beside_windows &&
           ext_per_layer_ == 0 && ext_n_ >= 1 && per_layer_ < n_expert_ && cache_.valid();
}

bool ExpertTier::can_grow_async() const {
    return eligible_for_async_grow() && pending_.empty() && queue_.empty() && peer_moves_.empty();
}

bool ExpertTier::grow_async(bool live_fit) {
    if (!can_grow_async()) return grow(live_fit);
    grow_start(live_fit);
    if (!bulk_pending_.empty() || !d2d_pending_.empty() || ext_zero_pending_ || ext_loan_zero_pending_) {
        ext_grow_async_ = true;
        (void) poll_bulk();   // Also handle an immediately failed submission.
    }
    return !tier_failed_ && !bulk_submit_failed_;
}

bool ExpertTier::poll_bulk() {
    if (bulk_pending_.empty() && d2d_pending_.empty() && !ext_zero_pending_ && !ext_loan_zero_pending_) {
        ext_grow_async_ = false;
        return true;
    }
    const cudaError_t status = cudaStreamQuery(copy_stream_);
    if (status == cudaErrorNotReady) return false;
    if (status != cudaSuccess) {
        basalt::log::error(s_.area.c_str(), "tier refill query: %s", cudaGetErrorString(status));
        bulk_submit_failed_ = true;   // Drain and roll back reservations instead of publishing the copies.
    }
    if (!finish_bulk()) tier_failed_ = true;
    return true;
}

std::vector<uint8_t*> ExpertTier::retain_prompt(int layer, const std::vector<int>& rows, uint8_t* ring, size_t bytes, int max_group) {
    std::vector<uint8_t*> dst(rows.size(), nullptr);
    if (!cache_.shared() || s_.prompt_admit_margin < 0 || per_layer_ != cap_per_layer_ || ext_per_layer_ || !live_.empty() ||
        s_.admit_uses || !vram_by_use() || layer < 0 || layer >= n_layers_ || (int) rows.size() != n_expert_ ||
        !direct_pending_.empty() || reads_.busy() || tier_failed_ || !retained_.empty()) return dst;
    if (logical_res_.empty()) {
        if (max_group <= 0 || max_group > kMaxK || !stage_stride_) return dst;
        const int extra = std::max(0, max_group - kStageSlots);
        if (extra) {
            if (!ring || bytes / stage_stride_ < (size_t) extra) return dst;
            void* device = nullptr;
            if (cudaHostGetDevicePointer(&device, ring, 0) != cudaSuccess ||
                (!overflow_ev_ && cudaEventCreateWithFlags(&overflow_ev_, cudaEventDisableTiming) != cudaSuccess)) {
                (void) cudaGetLastError();
                return dst;
            }
            overflow_host_ = ring;
            overflow_dev_ = static_cast<const uint8_t*>(device);
            overflow_slots_ = extra;
        }
        logical_owner_ = owner_;
        logical_res_ = res_;
    }
    const size_t base = (size_t) layer * n_expert_;
    if (prompt_hits_.empty()) {
        prompt_hits_.resize(res_.size());
        prompt_until_.resize(n_layers_);
    }
    prompt_until_[layer] = policy::mark_prompt_hits(rows, s_.top_k, token_, prompt_hits_.data() + base);
    std::vector<int> candidates;
    for (int e = 0; e < n_expert_; ++e)
        if (rows[e] > 1 && res_[base + e] < 0) candidates.push_back(e);
    std::stable_sort(candidates.begin(), candidates.end(), [&](int a, int b) { return rows[a] > rows[b]; });
    auto key = [&](int slot) {
        const int old = owner_[slot];
        return std::tuple{slot_cap(layer, slot), old < 0 ? uint64_t(0) : stamp_[base + old], slot};
    };
    for (int e : candidates) {
        int best = -1;
        const auto need = blob_bytes_at(layer, e);
        for (int s = (int) base_lo_[layer]; s < base_lo_[layer + 1]; ++s) {
            const int old = owner_[s];
            if (busy_[s] || (old >= 0 && rows[old]) || slot_cap(layer, s) < need) continue;
            if (best < 0 || key(s) < key(best)) best = s;
        }
        if (best < 0) continue;
        retained_.push_back({layer, e, best});
        if (owner_[best] >= 0) res_[base + owner_[best]] = -1;
        owner_[best] = -1;
        busy_[best] = 1;
        dst[e] = const_cast<uint8_t*>(slot_ptr(best));
    }
    return dst;
}

bool ExpertTier::finish_retained(cudaStream_t stream, bool success) {
    if (retained_.empty()) return success;
    if (cudaStreamSynchronize(stream) != cudaSuccess) tier_failed_ = true;
    for (const auto& w : retained_) {
        busy_[w.slot] = 0;
        if (!success || tier_failed_) continue;
        owner_[w.slot] = w.expert;
        ++retained_count_;
        res_[(size_t) w.layer * n_expert_ + w.expert] = w.slot;
    }
    retained_.clear();
    return success && !tier_failed_;
}

}  // namespace basalt::core
