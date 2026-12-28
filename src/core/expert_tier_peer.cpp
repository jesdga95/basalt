// src/core/expert_tier_peer.cpp - peer placement at startup and exchanges during decode.
#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

int ExpertTier::peer_compact_count(OpenProbe& p, const std::vector<int>& rank_offset) const {
    if (!p.any_per_expert || peers_.empty()) return 0;
    if (p.ranked_bytes.empty()) {
        p.ranked_bytes.resize((size_t) n_layers_);
        for (int l = 0; l < n_layers_; ++l) {
            p.ranked_bytes[(size_t) l].resize((size_t) n_expert_);
            for (int r = 0; r < n_expert_; ++r) p.ranked_bytes[(size_t) l][(size_t) r] = blob_bytes_at(l, ranked(l, r));
        }
    }
    std::vector<uint64_t> eff_room = peer_init_room_;
    if (!s_.gpus.given.empty() && eff_room.size() > 1) {
        const std::vector<double> sh = model::peer_shares(s_.gpus, model::ShareUse::Experts);
        if (sh.size() == eff_room.size()) {
            uint64_t all = 0;
            for (uint64_t r : eff_room) all += r;
            for (size_t c = 0; c < eff_room.size(); ++c)
                eff_room[c] = std::min<uint64_t>(eff_room[c], (uint64_t) (sh[c] * (double) all));
        }
    }
    const uint64_t fetch_need = (uint64_t) core::policy::kPeerFetchSlots * p.max_blob;
    std::vector<uint64_t> base_res(eff_room.size(), 0);
    std::vector<uint64_t> fetch_res(eff_room.size(), 0);
    for (size_t c = 0; c < eff_room.size(); ++c) {
        base_res[c] = ((uint64_t) std::max(s_.peer_reserve_for(c), 0) << 20) + peer_prefill_keep(peer_init_room_[c]);
        fetch_res[c] = base_res[c] + fetch_need;
    }
    int n = core::policy::compact_peer_slots(blocks_, p.ranked_bytes, rank_offset, eff_room, fetch_res, n_expert_);
    if (n <= 0) n = core::policy::compact_peer_slots(blocks_, p.ranked_bytes, rank_offset, eff_room, base_res, n_expert_);
    return n;
}

// Second card `card` (1 = the first): its plain slots, then its prompt share's buffers, before the slots are sized.
bool ExpertTier::peer_card(size_t card, int device, std::string& err) {
    auto is_exl3_or_stq = [](int t) { return kernels::cpu::exl3_supported(t) || kernels::cpu::stq_pair_supported(t); };
    std::string pe;
    auto p = std::make_unique<core::PeerExperts>();
    p->set_lead_quantizer(s_.lead_quantizer);
    bool ok = p->open_plain(device, n_layers_, n_expert_, s_.n_embd, s_.n_ff, peer_rows_, pe);
    if (ok) {
        const auto& lay = kernels::cpu::expert_layout();
        for (int l = 0; l < n_layers_; ++l) {
            const ExpertTierSpec::Layer& el = s_.layers[(size_t) l];
            std::vector<int> gu_types, d_types;
            if (el.has_per_expert()) {
                gu_types = el.expert_gu_type;
                d_types = el.expert_d_type;
            } else if (!lay.expert_bytes.empty() && lay.n_layers == n_layers_ && lay.has_per_expert(l)) {
                gu_types = lay.expert_gu_type[(size_t) l];
                d_types = lay.expert_d_type[(size_t) l];
            }
            bool layer_stq = is_exl3_or_stq(el.gu_type) || is_exl3_or_stq(el.d_type);
            if (!layer_stq)
                for (int t : gu_types)
                    if (is_exl3_or_stq(t)) { layer_stq = true; break; }
            if (!layer_stq)
                for (int t : d_types)
                    if (is_exl3_or_stq(t)) { layer_stq = true; break; }
            if (layer_stq && !p->set_stq_layer(l, std::move(gu_types), std::move(d_types), pe)) {
                ok = false;
                break;
            }
        }
        if (ok) {
            peers_.push_back(std::move(p));
            ok = open_share(card - 1, pe);
        }
    }
    if (!ok) err = s_.name + ": a second card cannot open: " + pe;
    return ok;
}

// Every card is open with its share's buffers, so its room is what its slots will get.
uint64_t ExpertTier::peer_room(size_t card) const { return peers_[card - 1]->room(); }

// The blocks of layers, one slot of each layer as one_each counts them (bigger late layers go to more cards).
model::PeerSpec ExpertTier::peer_spec() const {
    model::PeerSpec s;
    s.deal = model::PeerDeal::Blocks;
    for (int l = 0; l < n_layers_; ++l) s.unit.push_back((s_.layers[(size_t) l].blob_bytes + 255) / 256 * 256);
    s.block_most = n_expert_;
    uint64_t prefill_keep = 0;
    if (s_.peer_prefill_reserve_bytes > 0 && !peers_.empty()) {
        uint64_t min_room = peers_[0]->room();
        for (size_t c = 1; c < peers_.size(); ++c) min_room = std::min(min_room, peers_[c]->room());
        prefill_keep = peer_prefill_keep(min_room);
    }
    s.reserve = ((uint64_t) std::max(s_.peer_reserve_mib, 0) << 20) + prefill_keep;
    if (!s_.peer_reserves_mib.empty()) {
        s.reserves.reserve(peers_.size());
        for (size_t c = 0; c < peers_.size(); ++c) s.reserves.push_back(((uint64_t) std::max(s_.peer_reserve_for(c), 0) << 20) + prefill_keep);
    }
    s.main_holds_all = main_homes_ >= n_expert_;
    return s;
}

// Each card's block, then each block's prompt-share prices.
bool ExpertTier::peer_place(const model::PeerPlacement& p, std::string&) {
    blocks_ = {};
    for (size_t c = 1; c < p.first.size(); ++c) {
        blocks_.lo.push_back(p.first[c]);
        blocks_.hi.push_back(p.end[c]);
        for (int l = p.first[c]; l < p.end[c]; ++l) layer_card_[(size_t) l] = (int) c - 1;
    }
    // Split homes: card c's share of a layer is its block's bytes of the deal over one slot in every layer, so no card
    // holds more than the block deal gave it. The blocks stay as each layer's prompt-share card.
    split_ = {};
    bool per_expert = false;
    for (const ExpertTierSpec::Layer& el : s_.layers) per_expert = per_expert || el.has_per_expert();
    if (s_.peer_split && blocks_.lo.size() > 1 && p.homes > 0 && !per_expert) {
        std::vector<uint64_t> block_unit(blocks_.lo.size(), 0);
        uint64_t all_unit = 0;
        for (size_t c = 0; c < blocks_.lo.size(); ++c)
            for (int l = blocks_.lo[c]; l < blocks_.hi[c]; ++l) {
                const uint64_t u = (s_.layers[(size_t) l].blob_bytes + 255) / 256 * 256;
                block_unit[c] += u;
                all_unit += u;
            }
        const std::vector<int> per = core::policy::split_counts(p.homes, block_unit, all_unit);
        bool every = true;
        for (int k : per) every = every && k > 0;
        if (every) split_ = core::policy::split_homes(per);
    }
    fill_share_rates();
    return true;
}

std::string ExpertTier::peer_main() const {
    char b[160];
    std::snprintf(b, sizeof b, "dense, KV, %lld of %d experts per layer (%.1f GiB)", (long long) per_layer_, n_expert_, cache_.gib());
    return b;
}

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
        if (vram_by_use()) {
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
    if (s_.admit_margin > 0 && vram_by_use() && (int) looks_[base + e] < (int) best_looks + s_.admit_margin)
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
        const uint16_t lv = vram_by_use() ? looks_[base + e] : 1;
        if (hot_m < 0 || lv > hot_looks) { hot_m = e; hot_looks = lv; }
    }
    const uint64_t in_bytes = hot_m >= 0 ? blob_bytes_at(layer, hot_m) : 0;
    uint64_t oldest = ~0ull;
    uint16_t best_looks = 0;
    const int32_t slot = hot_m >= 0 ? oldest_peer_slot(layer, oldest, best_looks, in_bytes) : -1;
    if (slot < 0 || (vram_by_use() && best_looks > hot_looks)) return;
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
