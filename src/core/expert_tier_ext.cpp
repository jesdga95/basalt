// src/core/expert_tier_ext.cpp - the slots beside the base arena: their plan after the start and when the budget changes.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/exact_slots.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

// The start's one plan of the slots beside the base arena: read once, after everything else the start allocates, then
// held for good (a prompt's shrink and grow open the same size again). An exact --expert-cache the card cannot hold
// stops the start.
bool ExpertTier::rebalance_weighted_base(uint64_t& free_b, uint64_t room, std::string& err) {
    if (homes_.main != 0 || s_.layer_weights.empty() || ext_n_ <= 0 || per_layer_ <= 0) return true;
    const int64_t new_cap = std::max<int64_t>(per_layer_, n_expert_ - ext_n_);
    bool overflow = false;
    for (int l = 0; l < n_layers_; ++l)
        if (base_n(l) > new_cap) { overflow = true; break; }
    if (!overflow) return true;
    // Moving slots to smaller experts can free room for a larger extension. Rebalance once more if it
    // would overfill a layer, then cap it. Only the final layout needs its experts copied back.
    settle();
    std::fill(res_.begin(), res_.end(), -1);
    for (int pass = 0; pass < 2; ++pass) {
        base_layer_cap_ = std::max<int64_t>(per_layer_, n_expert_ - ext_n_);
        if (!resize_weighted_base(free_b, room, err)) return false;
        if (ext_n_ <= n_expert_ - base_layer_cap_) break;
    }
    ext_n_ = std::min<int64_t>(ext_n_, n_expert_ - base_layer_cap_);
    if (recalled() ? restore(true) : seed_copies(per_layer_, /*base_shares=*/true)) return true;
    err = s_.name + ": failed to refill balanced VRAM expert tier";
    return false;
}

bool ExpertTier::resize_weighted_base(uint64_t& free_b, uint64_t room, std::string& err) {
    owner_.clear();
    busy_.clear();
    phys_.clear();
    live_.clear();
    base_cap_.clear();
    cache_.close();
    if (!reopen_base(per_layer_, err)) return false;
    uint64_t total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        err = s_.name + ": cannot query the free device memory: " + why;
        return false;
    }
    const int64_t uniform_ext = core::policy::grow_slots(free_b, room, free_floor_, one_each_, per_layer_, n_expert_, cap_per_layer_);
    const int64_t limit = cap_per_layer_ >= 0 && cap_per_layer_ < n_expert_ ? cap_per_layer_ : n_expert_;
    const int64_t max_ext = std::max<int64_t>(0, limit - per_layer_);
    ext_n_ = any_per_expert() ? std::max(uniform_ext, fit_tiered_ext_slots(free_b, room, free_floor_, max_ext)) : uniform_ext;
    return true;
}

bool ExpertTier::plan_ext(std::string& err) {
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        err = s_.name + ": cannot query the free device memory: " + why;
        return false;
    }
    const bool no_ext_source = homes_.main > 0 && cover_ == 0 && !direct_vram_ssd_ && exact_per_layer_ <= 0;
    // a lead-copies tier holds every expert its copy slots can take in the base slots (its RAM holds no more), so extra slots
    // beside the prompt workspaces could not be filled; an exact --expert-cache still opens them to honour the count
    const bool no_ext_filler = lead_on_ && exact_per_layer_ <= 0;
    if (per_layer_ >= n_expert_ || !cache_.valid() || no_ext_source || no_ext_filler) {
        ext_n_ = 0;
    } else {
        const int64_t uniform_ext = core::policy::grow_slots(free_b, reserve_ + modules_, free_floor_, one_each_, per_layer_, n_expert_, cap_per_layer_);
        const int64_t limit = cap_per_layer_ >= 0 && cap_per_layer_ < n_expert_ ? cap_per_layer_ : n_expert_;
        const int64_t max_ext = std::max<int64_t>(0, limit - per_layer_);
        ext_n_ = any_per_expert()
            ? std::max(uniform_ext, fit_tiered_ext_slots(free_b, reserve_ + modules_, free_floor_, max_ext))
            : uniform_ext;
        if (!rebalance_weighted_base(free_b, reserve_ + modules_, err)) return false;
    }
    if (!core::policy::holds_exact(exact_per_layer_, per_layer_, ext_n_)) {
        err = core::exact_slots_refusal(s_.expert_cache, per_layer_ + ext_n_, " per layer", free_b,
                                        s_.vram_reserve_mib);
        return false;
    }
    grow_start();
    if (!grow_finish()) { err = s_.name + ": failed to grow the VRAM expert tier"; return false; }
    return true;
}

// An explicit new --vram-reserve-mib: the one place the size is planned again after the start.
bool ExpertTier::replan(int64_t mib, std::string& err) {
    if (tier_failed_) { err = s_.name + ": the VRAM expert tier could not be restored safely"; return false; }
    set_free_floor(mib);
    lend_all();
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) {
        err = s_.name + ": cannot query the free device memory: " + why;
        return false;
    }
    base_layer_cap_ = 0;
    if (lent_per_layer_ > 0) {
        const int64_t n = (homes_.main == 0 && any_per_expert())
            ? fit_tiered_slots(free_b, reserve_, free_floor_, lent_per_layer_)
            : core::policy::reclaim_slots(free_b, reserve_, free_floor_, one_each_, lent_per_layer_);
        if (n >= 1 && !reopen_base(n, err)) return false;   // nothing fits above the new reserve: the slots stay lent
        if (n >= 1) planned_per_layer_ = n;
        if (!core::device_memory(-1, free_b, total_b, why)) {
            err = s_.name + ": cannot query the free device memory: " + why;
            return false;
        }
    }
    const bool no_ext_source = homes_.main > 0 && cover_ == 0 && !direct_vram_ssd_ && exact_per_layer_ <= 0;
    const bool no_ext_filler = lead_on_ && exact_per_layer_ <= 0;   // as in plan_ext
    if (per_layer_ >= n_expert_ || !cache_.valid() || no_ext_source || no_ext_filler) {
        ext_n_ = 0;
    } else {
        const uint64_t room = reserve_ + (token_ > 0 ? 0 : modules_);
        const int64_t uniform_ext = core::policy::grow_slots(free_b, room, free_floor_, one_each_, per_layer_, n_expert_, cap_per_layer_);
        const int64_t limit = cap_per_layer_ >= 0 && cap_per_layer_ < n_expert_ ? cap_per_layer_ : n_expert_;
        const int64_t max_ext = std::max<int64_t>(0, limit - per_layer_);
        ext_n_ = any_per_expert() ? std::max(uniform_ext, fit_tiered_ext_slots(free_b, room, free_floor_, max_ext)) : uniform_ext;
        if (!rebalance_weighted_base(free_b, room, err)) return false;
    }
    grow_start();
    if (!grow_finish()) { err = s_.name + ": failed to grow the VRAM expert tier"; return false; }
    open_fetch_scratch(/*after_reclaim=*/token_ > 0);
    return true;
}

}  // namespace basalt::core
