// src/core/expert_tier_peer.cpp - the routed-expert tiers' moves onto the second cards: which expert goes there and which one
// makes room for it.
#include "basalt/core/expert_tier.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>

namespace basalt::core {

void ExpertTier::peer_bandwidths(int layer, double& main_gbps, double& peer_gbps) const {
    main_gbps = peer_gbps = 0.0;
    if (s_.gpus.cards.empty() || peers_.empty()) return;
    main_gbps = s_.gpus.cards[0].info.mem_gbps;
    auto card_gbps = [&](int pdev) -> double {
        for (size_t i = 1; i < s_.gpus.cards.size(); ++i)
            if (s_.gpus.cards[i].device == pdev) return s_.gpus.cards[i].info.mem_gbps;
        return 0.0;
    };
    if (split_.on()) {
        double sum = 0.0;
        for (size_t c = 0; c < peers_.size(); ++c) {
            if (c >= split_.per.size() || split_.per[c] <= 0 || !peers_[c]) continue;
            const double g = card_gbps(peers_[c]->device());
            if (g <= 0.0) return;
            sum += g;
        }
        peer_gbps = sum;
        return;
    }
    const core::PeerExperts* p = peer_for(layer);
    if (p == nullptr) return;
    peer_gbps = card_gbps(p->device());
}

int32_t ExpertTier::oldest_peer_slot(int layer, uint64_t& best_stamp, uint16_t& best_looks, uint64_t need_bytes) const {
    const size_t base = (size_t) layer * n_expert_;
    int32_t slot = -1;
    best_stamp = ~0ull;
    best_looks = std::numeric_limits<uint16_t>::max();
    uint64_t best_cap = ~0ull;
    for (int64_t s = (int64_t) layer * homes_.peer; s < (int64_t) (layer + 1) * homes_.peer; ++s) {
        const uint64_t cap = !peer_slot_cap_.empty() ? peer_slot_cap_[(size_t) s] : s_.layers[(size_t) layer].blob_bytes;
        if (need_bytes > 0 && cap < need_bytes) continue;
        const int rank = (int) (s - (int64_t) layer * homes_.peer);
        const int32_t local = peer_local_of(layer, rank);
        const int card = peer_card_of(layer, rank);
        bool in_flight = false;
        for (const PeerMove& pm : peer_moves_)
            if (pm.card == card && pm.slot == local) { in_flight = true; break; }
        if (in_flight) continue;
        const int32_t po = peer_owner_[(size_t) s];
        const uint64_t st = stamp_[base + po];
        if (st == tick_) continue;
        if (!looks_.empty()) {
            const uint16_t lv = looks_[base + po];
            const bool better = slot < 0 || core::policy::yields_before(lv, st, best_looks, best_stamp) ||
                                (lv == best_looks && st == best_stamp && cap < best_cap);
            if (better) {
                best_looks = lv;
                best_stamp = st;
                best_cap = cap;
                slot = (int32_t) s;
            }
        } else if (st < best_stamp || (st == best_stamp && cap < best_cap)) {
            best_stamp = st;
            best_cap = cap;
            slot = (int32_t) s;
        }
    }
    return slot;
}

bool ExpertTier::move_to_peer(int layer, int e, const uint8_t* src) {
    if (homes_.peer == 0) return false;
    if (!peer_ram_backed_ &&
        (exact_places(layer) || (peer_compact_ && has_per_expert(layer)) ||
         (tiered_ram(layer) ? max_home_place_cap(layer) == 0 : free_places_[(size_t) layer].empty())))
        return false;
    for (int64_t s = (int64_t) layer * homes_.peer; s < (int64_t) (layer + 1) * homes_.peer; ++s)
        if (peer_owner_[(size_t) s] == e) return false;
    const uint64_t need = blob_bytes_at(layer, e);
    uint64_t oldest = ~0ull;
    uint16_t best_looks = 0;
    const int32_t slot = oldest_peer_slot(layer, oldest, best_looks, need);
    if (slot < 0) return false;
    uint64_t on_main = ~0ull;
    const int32_t main_slot = oldest_slot(layer, /*homes_too=*/true, on_main, need);
    const bool has_main = main_slot >= 0 && on_main != tick_;
    if (has_main && owner_[(size_t) main_slot] < 0) return false;   // fill a free main slot before evicting a peer home
    double main_gbps = 0.0, peer_gbps = 0.0;
    const bool uniform = !has_per_expert(layer) || peer_ram_backed_;
    if (uniform) peer_bandwidths(layer, main_gbps, peer_gbps);
    const float em = ema_main_.empty() ? 0.0f : ema_main_[(size_t) layer];
    const float ep = ema_peer_.empty() ? 0.0f : ema_peer_[(size_t) layer];
    if (!core::policy::prefer_peer_promotion(oldest, on_main, has_main, main_gbps, peer_gbps, em, ep, uniform))
        return false;
    const size_t base = (size_t) layer * n_expert_;
    if (s_.admit_margin > 0 && !looks_.empty() && (int) looks_[base + e] < (int) best_looks + s_.admit_margin)
        return false;
    const int32_t out_e = peer_owner_[(size_t) slot];
    const uint64_t in_bytes = need;
    int32_t place = -1;
    uint8_t* to = nullptr;
    uint64_t out_bytes = 0;
    if (!peer_ram_backed_) {
        out_bytes = out_e >= 0 ? blob_bytes_at(layer, out_e) : s_.layers[(size_t) layer].blob_bytes;
        place = take_home_place(layer, e, out_bytes);
        if (place < 0) return false;   // nowhere for the peer's home to go: it stays
        to = place_ptr(layer, place);
    }
    // `slot` is global (peer_owner_'s); the card is told its own number for it
    const int rank = (int) (slot - (int64_t) layer * homes_.peer);
    const int32_t local = peer_local_of(layer, rank);
    peer_moves_.push_back({layer, e, out_e, local, place, to, src, in_bytes, out_bytes});
    peer_moves_.back().card = peer_card_of(layer, rank);
    peer_owner_[(size_t) slot] = e;
    ++promoted_;
    return true;
}

void ExpertTier::rebalance_peer(int layer, const int32_t* ids, int k) {
    if (s_.diag_tier_frozen || peers_.empty() || homes_.peer == 0 || homes_.main != 0 || homes_.file != 0) return;
    if (lead_on_ || !cuda_pinned(layer)) return;
    if (!peer_ram_backed_ && (has_per_expert(layer) || free_places_[(size_t) layer].empty())) return;
    const uint32_t obs = ema_obs_[(size_t) layer];
    if (obs < 8u || (obs & 3u) != 0u) return;
    double main_gbps = 0.0, peer_gbps = 0.0;
    peer_bandwidths(layer, main_gbps, peer_gbps);
    const int dir = core::policy::peer_rebalance_dir(main_gbps, peer_gbps, ema_main_[(size_t) layer], ema_peer_[(size_t) layer]);
    if (dir <= 0) return;
    const size_t base = (size_t) layer * n_expert_;
    const uint64_t slot_stride = s_.layers[(size_t) layer].blob_bytes;
    // Main card overloaded: move one hot active main copy onto the peer, evicting the peer's coldest idle home.
    int hot_m = -1;
    uint16_t hot_looks = 0;
    for (int i = 0; i < k; ++i) {
        const int e = ids[i];
        if (e < 0 || e >= n_expert_) continue;
        const int32_t ms = res_[base + e];
        if (ms < 0 || busy_[(size_t) ms] || !pinned(layer, e) || peer_blob(layer, e) != nullptr) continue;
        bool on_peer = false;
        for (int64_t s = (int64_t) layer * homes_.peer; s < (int64_t) (layer + 1) * homes_.peer; ++s)
            if (peer_owner_[(size_t) s] == e) { on_peer = true; break; }
        if (on_peer) continue;
        const uint16_t lv = looks_.empty() ? 1 : looks_[base + e];
        if (hot_m < 0 || lv > hot_looks) { hot_m = e; hot_looks = lv; }
    }
    const uint64_t in_bytes = hot_m >= 0 ? blob_bytes_at(layer, hot_m) : 0;
    uint64_t oldest = ~0ull;
    uint16_t best_looks = 0;
    const int32_t slot = hot_m >= 0 ? oldest_peer_slot(layer, oldest, best_looks, in_bytes) : -1;
    if (slot < 0 || (!looks_.empty() && best_looks > hot_looks)) return;
    const int32_t out_e = peer_owner_[(size_t) slot];
    const int32_t place = peer_ram_backed_ ? -1 : take_place(layer, slot_stride);
    uint8_t* const to = place >= 0 ? place_ptr(layer, place) : nullptr;
    const uint64_t out_bytes = peer_ram_backed_ ? 0 : slot_stride;
    const int rank = (int) (slot - (int64_t) layer * homes_.peer);
    const int32_t local = peer_local_of(layer, rank);
    peer_moves_.push_back({layer, hot_m, out_e, local, place, to, ram_ptr(layer, hot_m),
                           peer_ram_backed_ ? in_bytes : slot_stride, out_bytes});
    peer_moves_.back().card = peer_card_of(layer, rank);
    peer_owner_[(size_t) slot] = hot_m;
    ema_main_[(size_t) layer] = std::max(0.0f, ema_main_[(size_t) layer] - 1.0f);
    ema_peer_[(size_t) layer] += 1.0f;
    ++promoted_;
}

}  // namespace basalt::core
