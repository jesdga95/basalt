#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/exact_slots.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

const uint8_t* ExpertTier::lent_copy(int layer, int expert, uint64_t untouched) const {
    if (!untouched || untouched > lent_bytes_ || tier_failed_) return nullptr;
    const uint8_t* p = lent_copies_[(size_t) layer * n_expert_ + expert];
    if (!p) return nullptr;
    // A segment boundary can cut a slot. Check both ends against the final loan after all retries.
    const uint8_t* base = cache_.device_slot(0) + (cache_.mapped_bytes() - lent_bytes_);
    return p >= base && p + blob_bytes_at(layer, expert) <= base + untouched ? p : nullptr;
}

bool ExpertTier::lend(uint64_t bytes, bool scratch, uint64_t preserve, int staged_layers) {
    if (tier_failed_ || (!scratch && lent_bytes_) || !partial_lend() || lent_per_layer_ > 0 || !cache_.valid()) return false;
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) return false;
    free_b += lent_bytes_;
    if (free_b >= bytes + free_floor_) return true;
    return lend_bytes(bytes + free_floor_ - free_b, scratch, preserve, staged_layers);
}

bool ExpertTier::lend_bytes(uint64_t miss, bool scratch, uint64_t preserve, int staged_layers) {
    if (tier_failed_ || (!scratch && lent_bytes_) || !partial_lend() || lent_per_layer_ > 0 || !cache_.valid() || miss > INT64_MAX)
        return false;
    if (!miss) return true;
    const uint64_t beside = ext_per_layer_ ? (uint64_t) ext_.bytes() : 0;
    const int64_t mapped = cache_.mapped_bytes() - (int64_t) lent_bytes_;
    int64_t keep_b = mapped;
    if (miss > beside) {   // whole segments of the arena's tail
        const int64_t more = (int64_t) (miss - beside), seg = cache_.segment_bytes();
        if (more >= mapped || seg <= 0) return false;
        keep_b = (mapped - more) / seg * seg;
    }
    std::vector<int64_t> keep((size_t) n_layers_);
    const int64_t kept_slots = cache_.slots_within(keep_b);
    for (int l = 0; l < n_layers_; ++l) {
        int64_t k = 0;
        while (k < live_n(l) && phys_[(size_t) (base_lo_[(size_t) l] + k)] < kept_slots) ++k;
        keep[(size_t) l] = k;
    }
    settle();
    const int64_t had = slots();
    const bool reuse = scratch && keep_b < mapped && cache_.mapped_bytes() >= cache_.full_bytes();
    const uint8_t* save_end = reuse ? cache_.device_slot(0) + keep_b + std::min<uint64_t>(preserve, mapped - keep_b) : nullptr;
    keep_hottest(keep, save_end, staged_layers);
    if (tier_failed_) return false;
    shrink();
    if (reuse) {
        // The caller can write the very same pages. keep_hottest has removed the owners in the
        // tail and synchronized their copies. The shorter live prefixes exclude it from placement.
        live_ = std::move(keep);
        lent_bytes_ += (uint64_t) (mapped - keep_b);
    } else if (keep_b < mapped) {
        std::string e;
        const bool ok = cache_.shrink(keep_b, e);
        count_live();
        if (!ok) {
            basalt::log::warn(s_.area.c_str(), "VRAM expert tier could not lend its slots: %s", e.c_str());
            return false;
        }
    }
    const int64_t now = cache_.mapped_bytes() - (int64_t) lent_bytes_;
    basalt::log::info(s_.area.c_str(), "VRAM expert tier lends %.2f GiB: %lld of its %lld slots stay (their most recent experts)",
                      (double) (beside + (uint64_t) (mapped - now)) / 1073741824.0, (long long) slots(), (long long) had);
    return true;
}

bool ExpertTier::reclaim_to(int64_t boundary, std::string& err) {
    if (tier_failed_ || lent_bytes_ || !partial_lend() || boundary < mapped_base()) {
        err = s_.name + ": invalid expert cache boundary";
        return false;
    }
    if (boundary == mapped_base()) return true;
    settle();
    std::string why;
    const bool full = cache_.grow(boundary, why);
    count_live();
    if (!full) basalt::log::warn(s_.area.c_str(), "partial expert cache restore: %s", why.c_str());
    if (restore(false)) return true;
    err = s_.name + ": failed to refill the expert cache";
    return false;
}

// The slots a prompt borrowed come back at the size planned at the start, or as many as the card holds above the tier's
// room and the reserve when what the prompt left (caches that grew) takes some of theirs; a later reclaim opens the
// planned size again once it fits.
bool ExpertTier::reclaim(std::string& err, bool restore_lent, bool* no_room) {
    if (no_room) *no_room = false;
    if (tier_failed_) { err = s_.name + ": the VRAM expert tier could not be restored safely"; return false; }
    if (lent_bytes_) {
        lent_bytes_ = 0;
        count_live();
        if (restore_lent && !restore(false)) { err = s_.name + ": failed to restore the VRAM expert tier"; return false; }
        return true;
    }
    // A copies-only tier (homes_.main == 0) has no fixed homes that prompts must fit beside: prompts borrow/lend from
    // this arena directly, so reclaiming down to modules_ + free_floor_ keeps expert slots alive without starving CUDA
    // graph capture or kernel module loading when vram-reserve-mib is 0. On v8 tiered caches, once decode has started
    // (token_ > 0), modules and graphs are already resident, so 128 MiB of scratch headroom above free_floor_ suffices.
    const bool v8_tier = any_per_expert();
    const uint64_t mod_room = (v8_tier && token_ > 0) ? std::min<uint64_t>(modules_, 128ull << 20) : modules_;
    const uint64_t reclaim_room = homes_.main > 0 ? reserve_ : (mod_room > 0 ? std::min(reserve_, mod_room) : reserve_);
    if (partial_lend() && lent_per_layer_ == 0 && cache_.mapped_bytes() < cache_.full_bytes()) {   // a bounded lend: map the tail again
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (!core::device_memory(-1, free_b, total_b, why)) {
            err = s_.name + ": cannot query the free device memory: " + why;
            return false;
        }
        const int64_t mapped = cache_.mapped_bytes(), lent = cache_.full_bytes() - mapped;
        const bool all = free_b >= free_floor_ + (uint64_t) lent;
        const uint64_t keep = (v8_tier && token_ > 0) ? std::max(free_floor_, reclaim_room) : (reclaim_room + free_floor_);
        const int64_t room = all ? lent : free_b > keep ? (int64_t) (free_b - keep) : 0;
        std::string e;
        const bool ok = cache_.grow(all ? INT64_MAX : mapped + room, e);
        count_live();
        if (!ok || !all)
            basalt::log::warn(s_.area.c_str(), "VRAM expert tier takes back %.2f of its %.2f GiB lent (%lld MiB free)%s%s",
                              (double) (cache_.mapped_bytes() - mapped) / 1073741824.0, (double) lent / 1073741824.0, (long long) (free_b >> 20),
                              ok ? "" : ": ", e.c_str());
        if (restore_lent && !restore(true)) { err = s_.name + ": failed to restore the VRAM expert tier"; return false; }
        return true;
    }
    const bool tiered_copies = homes_.main == 0 && any_per_expert();
    if (lent_per_layer_ == 0 && per_layer_ > 0 && per_layer_ < planned_per_layer_) {
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (core::device_memory(-1, free_b, total_b, why)) {
            const uint64_t scratch_b = (uint64_t) fetch_scratch_banks_ * fetch_scratch_bank_bytes_;
            const uint64_t avail = free_b + (uint64_t) cache_.mapped_bytes() + scratch_b;
            const int64_t could = tiered_copies
                ? fit_tiered_slots(avail, reclaim_room, free_floor_, planned_per_layer_)
                : core::policy::reclaim_slots(avail, reclaim_room, free_floor_, one_each_, planned_per_layer_);
            if (could > per_layer_) lend_all();
        }
    }
    if (lent_per_layer_ == 0) {
        open_fetch_scratch(/*after_reclaim=*/true);
        return true;
    }
    const int64_t want = std::max(lent_per_layer_, planned_per_layer_);
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        err = s_.name + ": cannot query the free device memory: " + why;
        return false;
    }
    const int64_t n = tiered_copies
        ? fit_tiered_slots(free_b, reclaim_room, free_floor_, want)
        : core::policy::reclaim_slots(free_b, reclaim_room, free_floor_, one_each_, want);
    if (n < 1) {
        if (no_room) *no_room = true;
        err = s_.name + ": the VRAM expert tier cannot take back any of its " + std::to_string(want) + " slots per layer (" +
              std::to_string(free_b >> 20) + " MiB free)";
        return false;
    }
    if (!reopen_base(n, err)) return false;
    open_fetch_scratch(/*after_reclaim=*/true);
    if (restore_lent && !restore(true)) { err = s_.name + ": failed to restore the VRAM expert tier"; return false; }
    if (n < want)
        basalt::log::warn(s_.area.c_str(), "VRAM expert tier takes back %lld of its %lld slots per layer (%lld MiB free)", (long long) n,
                          (long long) want, (long long) (free_b >> 20));
    return true;
}

}  // namespace basalt::core
