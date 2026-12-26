#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "expert_tier_internal.hpp"

#include <algorithm>
#include <cstdio>
#include <utility>

namespace basalt::core {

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

int ExpertTier::peer_take(int layer, const std::vector<int64_t>& ram_rows, int64_t main_rows, double main_bytes, int64_t peer_rows,
                          int tokens, double pre_route_cycles) const {
    if (rates_.empty()) return 0;
    const prefill::ShareRates& r = rates_[(size_t) layer];
    const double lead = r.sm_hz0 > 0 ? (double) tokens * pre_route_cycles / r.sm_hz0 : 0;
    const double in_row = (double) (prefill::mmq::q8_bytes(2, s_.n_embd) - prefill::mmq::q8_bytes(1, s_.n_embd));
    const double out_row = 4.0 * (double) s_.n_embd;
    const double act_bytes = tokens > 0 ? (double) tokens * in_row : -1.0;
    const prefill::PeerShare* sh = share_for(layer);
    const double out_cap = (tokens > 0 && sh && sh->can_reduce(tokens)) ? (double) tokens * out_row : -1.0;
    const double blob = (double) s_.layers[(size_t) layer].blob_bytes;
    const double cap_s = (sh && r.link1 > 0) ? (double) sh->stage_capacity(tokens) * blob / r.link1 : 0.0;
    const double peer_lead = (lead > 0.0 && cap_s > 0.0) ? std::min(lead, cap_s) : 0.0;
    return prefill::peer_take(r, ram_rows, main_rows, main_bytes, peer_rows, blob, in_row, out_row, lead, -1.0,
                              act_bytes, out_cap, peer_lead);
}

void ExpertTier::release_peer_reduce() {
    for (auto& sh : shares_)
        if (sh) sh->release_reduce();
}

// Second card `card`'s prompt share takes its buffers before the card's slots are sized, and the prices of its layers.
bool ExpertTier::open_share(size_t card, std::string& err) {
    // A model that states no prompt chunk has no prompt share: the peer holds and computes experts, and the model's own
    // prompt path reads them the way it reads the rest, so no staging goes on that card.
    if (!s_.share_max_tokens) return true;
    // EXL3/STQ packs use their own prompt path instead of MMQ PeerShare; skip staging so the peer keeps all VRAM for slots.
    auto is_exl3_or_stq = [](int t) { return kernels::cpu::exl3_supported(t) || kernels::cpu::stq_pair_supported(t); };
    const auto& lay = kernels::cpu::expert_layout();
    for (int l = 0; l < n_layers_; ++l) {
        const ExpertTierSpec::Layer& el = s_.layers[(size_t) l];
        if (is_exl3_or_stq(el.gu_type) || is_exl3_or_stq(el.d_type)) return true;
        for (int t : el.expert_gu_type)
            if (is_exl3_or_stq(t)) return true;
        for (int t : el.expert_d_type)
            if (is_exl3_or_stq(t)) return true;
        if (!lay.expert_bytes.empty() && lay.n_layers == n_layers_ && lay.has_per_expert(l)) {
            for (int t : lay.expert_gu_type[(size_t) l])
                if (is_exl3_or_stq(t)) return true;
            for (int t : lay.expert_d_type[(size_t) l])
                if (is_exl3_or_stq(t)) return true;
        }
    }
    prefill::PeerShare::Dims d;
    d.n_embd = s_.n_embd;
    d.n_ff = s_.n_ff;
    d.group_bytes = (size_t) s_.share_stride * (size_t) d.launch_experts;
    d.act_bytes = prefill::mmq::q8_bytes(s_.share_max_tokens, s_.n_embd);
    d.max_tokens = s_.share_max_tokens;
    d.max_rows = (int64_t) s_.share_max_tokens * s_.top_k;
    d.n_expert = n_expert_;
    d.peer_reserve_bytes = (size_t) ((uint64_t) std::max(s_.peer_reserve_for(card), 0) << 20);
    int main_dev = 0;
    cudaGetDevice(&main_dev);
    // the share runs on the card that holds the block's homes: start_peer hands it device pointers into that card's slots
    const int dev = peers_[card]->device();
    auto share = std::make_unique<prefill::PeerShare>();
    if (!share->open(main_dev, dev, d, err)) return false;
    shares_.push_back(std::move(share));
    return true;
}

}  // namespace basalt::core
