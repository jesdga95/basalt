// src/core/expert_tier_unique.cpp - move unique expert homes to RAM for a prompt and restore them.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/ram_classes.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

bool ExpertTier::lend_unique(uint64_t miss) {
    if (tier_failed_ || unique_swap_ <= 0 || homes_.main <= 0 || homes_.file <= 0) return false;
    if (miss == 0) return true;
    // Drain claims, peer moves and reads before touching slots: a lent home must not be the target of an in-flight
    // move or a slot being written when it is copied out.
    settle();
    if (tier_failed_) return false;
    if (!pending_.empty() || !peer_moves_.empty() || !queue_.empty()) {
        basalt::log::error(s_.area.c_str(), "tier unique lend with expert moves still pending");
        tier_failed_ = true;
        return false;
    }
    for (const UniqueLent& u : unique_lent_) {
        const size_t idx = (size_t) u.layer * n_expert_ + (size_t) u.expert;
        if (ram_idx_[idx] != u.place || !unique_leased_[idx]) {
            basalt::log::error(s_.area.c_str(), "tier unique lend invariant lost (layer %d expert %d)", u.layer, u.expert);
            tier_failed_ = true;
            return false;
        }
    }
    const int64_t seg = cache_.segment_bytes();
    if (seg <= 0 || phys_.empty()) return false;
    const int64_t mapped = cache_.mapped_bytes();
    const int64_t mapped_slots = cache_.slots_within(mapped);
    // The keep boundary is a prefix of the arena; its tail is the deepest slot of every layer in turn. Keep the most
    // slots that still free `miss`, but never more per layer than the runway's places hold: a request larger than the
    // runway can lend is lent in part, and the caller plans its chunk from the room that freed.
    int64_t keep_b = (mapped - (int64_t) ((miss + (uint64_t) seg - 1) / (uint64_t) seg) * seg) / seg * seg;
    if (keep_b < seg) keep_b = seg;
    std::vector<int> moved;
    uint64_t freed = 0;
    int64_t kept_slots = 0;
    for (;;) {
        kept_slots = cache_.slots_within(keep_b);
        moved.assign((size_t) n_layers_, 0);
        freed = 0;
        bool fits = true;
        for (int l = 0; l < n_layers_ && fits; ++l) {
            const int64_t lo = base_lo_[(size_t) l];
            for (int64_t s = lo; s < lo + base_n(l); ++s) {
                if ((int64_t) phys_[(size_t) s] < kept_slots) continue;
                const int32_t e = owner_[(size_t) s];
                if (e < 0 || busy_[(size_t) s]) continue;
                if (++moved[(size_t) l] > (int) unique_swap_places_[(size_t) l].size()) {
                    fits = false;
                    break;
                }
                freed += blob_bytes_at(l, e);
            }
        }
        if (fits) break;
        if (keep_b >= mapped) return false;   // not even the deepest slots fit their places: lend nothing
        keep_b += seg;
        if (keep_b > mapped) keep_b = mapped;
    }
    if (freed == 0 || kept_slots >= mapped_slots) return false;
    const size_t old_n = unique_lent_.size();
    for (int l = 0; l < n_layers_; ++l) {
        const int64_t lo = base_lo_[(size_t) l];
        for (int64_t s = lo; s < lo + base_n(l); ++s) {
            if ((int64_t) phys_[(size_t) s] < kept_slots) continue;
            const int32_t e = owner_[(size_t) s];
            if (e < 0 || busy_[(size_t) s]) continue;
            const uint64_t bytes = blob_bytes_at(l, e);
            auto& swap = unique_swap_places_[(size_t) l];
            const size_t pick = core::policy::pick_tightest_place(swap, bytes, [&](int32_t p) { return place_cap(l, p); });
            if (pick >= swap.size()) {
                (void) cudaStreamSynchronize(copy_stream_);
                while (unique_lent_.size() > old_n) {
                    const UniqueLent u = unique_lent_.back();
                    unique_lent_.pop_back();
                    unique_swap_places_[(size_t) u.layer].push_back(u.place);
                }
                return false;
            }
            const int32_t place = swap[pick];
            swap.erase(swap.begin() + (ptrdiff_t) pick);
            if (const cudaError_t ce = cudaMemcpyAsync(place_ptr(l, place, e), slot_ptr((int32_t) s), (size_t) bytes,
                                                       cudaMemcpyDeviceToHost, copy_stream_); ce != cudaSuccess) {
                basalt::log::error(s_.area.c_str(), "tier unique lend copy: %s", cudaGetErrorString(ce));
                tier_failed_ = true;
                return false;
            }
            unique_lent_.push_back({l, e, (int32_t) s, place});
        }
    }
    if (const cudaError_t ce = cudaStreamSynchronize(copy_stream_); ce != cudaSuccess) {
        basalt::log::error(s_.area.c_str(), "tier unique lend sync: %s", cudaGetErrorString(ce));
        tier_failed_ = true;
        return false;
    }
    for (const UniqueLent& u : unique_lent_) {
        const size_t idx = (size_t) u.layer * n_expert_ + (size_t) u.expert;
        owner_[(size_t) u.slot] = -1;
        res_[idx] = -1;
        ram_idx_[idx] = u.place;
        unique_leased_[idx] = 1;
    }
    std::string err;
    ++backing_epoch_;
    if (!cache_.shrink(keep_b, err)) {
        basalt::log::error(s_.area.c_str(), "tier unique lend shrink: %s", err.c_str());
        tier_failed_ = true;
        return false;
    }
    count_live();
    const bool complete = freed >= miss;
    basalt::log::info(s_.area.c_str(), "VRAM expert tier lends %.2f GiB of unique homes to RAM; %zu homes stay off-card%s",
                      (double) freed / 1073741824.0, unique_lent_.size(),
                      complete ? "" : " (short of the prompt's ask; the chunk plans from what freed)");
    return !unique_lent_.empty();
}

bool ExpertTier::restore_unique_lent(std::string& err) {
    if (unique_lent_.empty()) return true;
    settle();
    if (tier_failed_) {
        err = s_.name + ": the VRAM expert tier could not be restored safely";
        return false;
    }
    if (!pending_.empty() || !peer_moves_.empty() || !queue_.empty()) {
        tier_failed_ = true;
        err = s_.name + ": cannot restore unique homes while expert moves are pending";
        return false;
    }
    for (const UniqueLent& u : unique_lent_) {
        const size_t idx = (size_t) u.layer * n_expert_ + (size_t) u.expert;
        if (ram_idx_[idx] != u.place || !unique_leased_[idx]) {
            basalt::log::error(s_.area.c_str(), "tier unique restore invariant lost (layer %d expert %d)", u.layer, u.expert);
            tier_failed_ = true;
            err = s_.name + ": lent unique home state is inconsistent";
            return false;
        }
    }
    if (cache_.mapped_bytes() < cache_.full_mapped_bytes()) {
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (!core::device_memory(-1, free_b, total_b, why)) {
            err = s_.name + ": cannot query the free device memory: " + why;
            return false;
        }
        const bool v8_tier = any_per_expert();
        const uint64_t mod_room = (v8_tier && token_ > 0) ? std::min<uint64_t>(modules_, 128ull << 20) : modules_;
        const uint64_t reclaim_room = homes_.main > 0 ? reserve_ : (mod_room > 0 ? std::min(reserve_, mod_room) : reserve_);
        const uint64_t keep = (v8_tier && token_ > 0) ? std::max(free_floor_, reclaim_room) : (reclaim_room + free_floor_);
        const int64_t mapped = cache_.mapped_bytes(), lent = cache_.full_mapped_bytes() - mapped;
        const bool all = free_b >= keep + (uint64_t) lent;
        const int64_t room = all ? lent : free_b > keep ? (int64_t) (free_b - keep) : 0;
        if (room > 0) {
            std::string e;
            ++backing_epoch_;
            const bool ok = cache_.grow(all ? INT64_MAX : mapped + room, e);
            count_live();
            if (!ok) basalt::log::warn(s_.area.c_str(), "VRAM expert tier partially takes back unique homes: %s", e.c_str());
        }
    }
    const int64_t mapped_slots = cache_.slots_within(cache_.mapped_bytes());
    std::vector<UniqueLent> restoring, pending;
    restoring.reserve(unique_lent_.size());
    for (const UniqueLent& u : unique_lent_) {
        if (phys_[(size_t) u.slot] < mapped_slots) restoring.push_back(u);
        else pending.push_back(u);
    }
    if (restoring.empty()) {
        unique_lent_ = std::move(pending);
        return true;
    }
    for (const UniqueLent& u : restoring) {
        const uint64_t bytes = blob_bytes_at(u.layer, u.expert);
        if (const cudaError_t ce = cudaMemcpyAsync(const_cast<uint8_t*>(slot_ptr(u.slot)), place_ptr(u.layer, u.place, u.expert),
                                                   (size_t) bytes, cudaMemcpyHostToDevice, copy_stream_); ce != cudaSuccess) {
            err = s_.name + ": failed to restore a lent unique home: " + cudaGetErrorString(ce);
            tier_failed_ = true;
            return false;
        }
    }
    if (const cudaError_t ce = cudaStreamSynchronize(copy_stream_); ce != cudaSuccess) {
        err = s_.name + ": failed to synchronize lent unique homes: " + cudaGetErrorString(ce);
        tier_failed_ = true;
        return false;
    }
    for (const UniqueLent& u : restoring) {
        const size_t idx = (size_t) u.layer * n_expert_ + (size_t) u.expert;
        owner_[(size_t) u.slot] = u.expert;
        res_[idx] = u.slot;
        ram_idx_[idx] = -1;
        unique_leased_[idx] = 0;
        unique_swap_places_[(size_t) u.layer].push_back(u.place);
    }
    unique_lent_ = std::move(pending);
    if (!unique_lent_.empty())
        basalt::log::info(s_.area.c_str(), "VRAM expert tier takes back %zu of its lent unique homes; %zu stay in RAM places",
                          restoring.size(), unique_lent_.size());
    return true;
}

}  // namespace basalt::core
