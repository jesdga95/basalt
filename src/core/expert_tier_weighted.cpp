// src/core/expert_tier_weighted.cpp - the tier's weight policy for the windows route_good_lossy changed
// (--route-tail-skip-share, --route-substitution-gap): what runs is looked up as lookup does, while the tier learns from
// what the router picked, each pick by the share of its token's router weight it carried.
#include "basalt/core/expert_tier.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>

namespace basalt::core {

int ExpertTier::slot_heat(size_t idx, uint64_t st, uint64_t recent_span) const {
    if (!weight_policy_) return (int) core::policy::look_score(looks_[idx], st, tick_, recent_span);
    const int base = (int) w_score_[idx];
    return st && recent_span && tick_ - st <= recent_span ? base + 2 * heat_unit() : base;
}

int ExpertTier::heat_margin() const {
    // the score of a pick of average weight is kWeightUnit / top_k
    return s_.admit_margin * heat_unit();
}

bool ExpertTier::beats_victim(int layer, int e, bool homes_too) const {
    uint64_t best = 0;
    const int32_t vs = oldest_slot(layer, homes_too, best, blob_bytes_at(layer, e));
    if (vs < 0 || best == tick_) return false;
    const size_t base = (size_t) layer * n_expert_;
    const int32_t vo = owner_[(size_t) vs];
    return heat(base + (size_t) e) >= (vo >= 0 ? heat(base + (size_t) vo) : 0) + heat_margin();
}

bool ExpertTier::lookup_weighted(int layer, const int32_t* uniq, int nu, const int32_t* orig, const int32_t* fin,
                                 const float* share, int n, Lookup& lk, std::string& err) {
    drain_direct_pending();
    land(layer);
    if (tier_failed_) {
        err = s_.name + ": the VRAM expert tier could not be restored safely";
        return false;
    }
    if (!weight_policy_) {
        err = s_.name + ": a weighted lookup on a tier without the weight policy";
        return false;
    }
    const uint64_t now = ++tick_;
    const size_t base = (size_t) layer * n_expert_;
    lk.k = nu;
    lk.n_promote = 0;
    if (reads_.is_open() && !direct_vram_ssd_ && !visit_reads_ && !read_misses(layer, uniq, nu, lk.reading, err)) return false;
    if (direct_vram_ssd_ || visit_reads_) std::fill(lk.reading, lk.reading + nu, false);
    int n_main_hits = 0, n_peer_hits = 0;
    // What runs: the final experts' sources, the hit counters and their stamps (no swap-in gives its slot away now).
    for (int i = 0; i < nu; ++i) {
        const int e = uniq[i];
        lk.experts[i] = e;
        lk.again[i] = false;
        lk.fetched[i] = false;
        lk.dev[i] = lk.peer[i] = lk.host[i] = nullptr;
        lk.dropped[i] = e == -1;
        if (lk.dropped[i]) continue;
        if (e < 0 || e >= n_expert_) {
            err = s_.name + ": router returned a bad expert id";
            return false;
        }
        const size_t idx = base + (size_t) e;
        stamp_[idx] = now;
        w_mark_[(size_t) e] = now;
        w_at_[(size_t) e] = i;
        map_.note(layer, e);
        if (const int32_t s = res_[idx]; s >= 0) {
            lk.dev[i] = slot_ptr(s);
            ++hits_;
            ++n_main_hits;
        } else if (!peers_.empty() && (lk.peer[i] = peer_blob(layer, e))) {
            ++peer_hits_;
            ++n_peer_hits;
        } else {
            lk.host[i] = blob_of(layer, e);
            const bool file = visit_reads_ ? std::exchange(from_file_[idx], (uint8_t) 0) != 0
                                           : core::policy::file_lookup(pinned(layer, e), lk.reading[i]);
            ++(file ? file_hits_ : ram_hits_);
            ++cpu_;
        }
    }
    const bool can_stage = cuda_pinned(layer) || promo_stage_ != nullptr;
    // What the router picked: the original expert of every entry kept, its share into its weight score; once an expert, a
    // miss towards its promotion when no GPU holds it.
    for (int x = 0; x < n; ++x) {
        const int e = orig[x];
        if (fin[x] < 0 || e < 0 || e >= n_expert_) continue;
        const size_t idx = base + (size_t) e;
        stamp_[idx] = now;
        const float p = std::isfinite(share[x]) ? std::clamp(share[x], 0.0f, 1.0f) : 0.0f;
        const auto gain = (uint32_t) std::max(1L, std::lround((double) p * (double) kWeightUnit));
        w_score_[idx] = std::min(kMaxWScore, w_score_[idx] + gain);
        if (w_seen_[(size_t) e] == now) continue;
        w_seen_[(size_t) e] = now;
        if (!profile_looks_.empty()) ++profile_looks_[idx];
        if (!looks_.empty()) core::policy::count_look(looks_[idx]);
        if (res_[idx] >= 0 || (!peers_.empty() && peer_blob(layer, e))) continue;
        const bool copyable = pinned(layer, e) && can_stage;
        // promote's rules: with the RAM tier caching the file the experts the CPU keeps computing, else a repeat miss
        const bool again = s_.admit_uses > 0 ? core::policy::count_use(uses_[idx], s_.admit_uses)
                           : reads_.is_open() ? !uses_.empty() && copyable && core::policy::count_use(uses_[idx])
                                              : core::policy::repeat_miss(last_miss_[idx], token_, core::policy::kPromoteWindow);
        last_miss_[idx] = token_ + 1;
        const int at = w_mark_[(size_t) e] == now ? w_at_[(size_t) e] : -1;
        if (at >= 0 && lk.host[at]) lk.again[at] = again;
        if (again && copyable && lk.n_promote < kMaxK) {
            lk.promote_queue[lk.n_promote] = e;
            lk.promote_at[lk.n_promote++] = at;
        }
    }
    if (!ema_main_.empty()) {
        const uint32_t obs = ++ema_obs_[(size_t) layer];
        const float alpha = 1.0f / (float) std::min<uint32_t>(obs, 16u);
        ema_main_[(size_t) layer] += alpha * ((float) n_main_hits - ema_main_[(size_t) layer]);
        ema_peer_[(size_t) layer] += alpha * ((float) n_peer_hits - ema_peer_[(size_t) layer]);
        rebalance_peer(layer, uniq, nu);
        upgrade_peer_to_main(layer, uniq, nu);
    }
    return true;
}

void ExpertTier::promote_weighted(int layer, const Lookup& lk) {
    if (s_.diag_tier_frozen) return;
    const bool pin_ok = cuda_pinned(layer);
    if (!pin_ok && promo_stage_ == nullptr) return;
    for (int q = 0; q < lk.n_promote; ++q) {
        const int e = lk.promote_queue[q], at = lk.promote_at[q];
        if (at >= 0 && (lk.dev[at] || lk.fetched[at])) continue;   // a bus copy took it this window
        if (res_[(size_t) layer * n_expert_ + (size_t) e] >= 0 || !pinned(layer, e)) continue;
        const uint8_t* src = blob_of(layer, e);
        if (pin_ok && move_to_peer(layer, e, src)) continue;
        if (s_.admit_margin > 0 && !beats_victim(layer, e, pin_ok)) continue;
        claim(layer, e, src, copy_stream_, /*homes_too=*/pin_ok, /*whole=*/false, /*later=*/true);
    }
}

void ExpertTier::stamp_ran(int layer, const int32_t* ids, int rows, int k, const uint8_t* keep) {
    const size_t base = (size_t) layer * n_expert_;
    for (int r = 0; r < rows; ++r) {
        if (!keep[r]) continue;
        for (int j = 0; j < k; ++j)
            if (const int e = ids[r * k + j]; e >= 0 && e < n_expert_) stamp_[base + (size_t) e] = tick_;
    }
}

}  // namespace basalt::core
