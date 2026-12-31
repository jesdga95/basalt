// src/models/deepseek41/prefill_ffn_peer.cpp - PrefillFfnImpl peer share and peer expert ordering.
#include "models/deepseek41/prefill_ffn_internal.hpp"
#include "basalt/ggml/ggml.h"

namespace basalt::models::deepseek41 {

// The second card that computes layer `tl`'s peer experts in --gpu-mode peer or --gpu-mode split, or null without one.
StqPeerPrefill* PrefillFfnImpl::stq_peer_for(int tl) const {
    if (!stq_peers_.empty() && tier_) {
        if (tl < 0 || (size_t) tl >= (size_t) g_.n_layers) return nullptr;
        const int idx = tier_->peer_card_index(tl);
        if (idx >= 0 && (size_t) idx < stq_peers_.size() && stq_peers_[(size_t) idx])
            return stq_peers_[(size_t) idx].get();
    }
    return split_stq_;
}

const prefill::ShareRates* PrefillFfnImpl::stq_share_rates_for(int tl) const {
    if (tier_)
        if (const prefill::ShareRates* r = tier_->share_rates_for(tl)) return r;
    return split_stq_ ? &split_stq_rates_ : nullptr;
}

prefill::PeerShare* PrefillFfnImpl::active_share(int tl) const {
    if (tier_)
        if (prefill::PeerShare* s = tier_->share_for(tl)) return s;
    return split_share_;
}

// A layer's formats and its clamped SwiGLU, for the second card.
prefill::PeerShare::Layer PrefillFfnImpl::share_layer(int il) const {
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
    prefill::PeerShare::Layer sl;
    sl.gu_type = el.gu_type;
    sl.d_type = el.d_type;
    sl.blob_bytes = el.blob_bytes;
    sl.stride = staged_stride(el);
    sl.gu_stride = sl.stride;
    sl.down_off = L.down_off;
    sl.d_stride = sl.stride;
    sl.zero_copy = el.gu_type != GGML_TYPE_NVFP4 && el.d_type != GGML_TYPE_NVFP4 && direct_weights(el, g_);
    const int n_ff = g_.n_ff_exp;
    const float limit = g_.clamp_exp[(size_t) il];
    if ((n_ff % 4) == 0) {
        sl.act_quant = [n_ff, limit, el](const float* gu, void* hq, const prefill::PeerShare::Launch& l, void* stream) {
            const prefill::mmq::ClampedTails tails =
                clamped_tails_of(el, nullptr, l.stage + staged_stride(el) * (size_t) l.q0, l.bounds, l.n);
            prefill::mmq::swiglu_clamped_quantize(gu, nullptr, hq, el.d_type, l.rows, n_ff, limit, stream, &tails);
        };
    } else {
        sl.act = [n_ff, limit, el](const float* gu, float* h, const prefill::PeerShare::Launch& l, void* stream) {
            const ExpertTails tails = tails_of(el, l.stage + staged_stride(el) * (size_t) l.q0, l.bounds, l.n);
            swiglu_split_clamped(gu, h, l.rows, n_ff, limit, stream, &tails);
        };
    }
    return sl;
}

// Starts the second card on `peer` experts of layer `il` (its homes and the RAM ones it takes), rows by `by`; its rows
// fill the layer's rows from `at` on (or reduce into `rows_ + at * n_embd`, setting `peer_acc`). Returns end in `end`.
bool PrefillFfnImpl::start_peer(int il, int T, const float* x, const float* w, const std::vector<std::vector<int32_t>>& by,
                                const std::vector<int>& peer, int64_t at, int64_t& end, int32_t* map_h,
                                const float*& peer_acc, void* stream, std::string& err, void* input_ready_event) {
    peer_acc = nullptr;
    const int K = g_.n_used;
    const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
    // Split homes: every second card holds residents of every layer, so each card's share runs its own
    // residents (RAM experts stay with the block owner's share); peer-side reduction is single-share only.
    const bool split_on = tier_ && tier_->peer_split().on();
    const int n_sh = split_on ? tier_->peer_share_count() : 1;
    const int block_card = tier_ ? tier_->peer_card_index(tl) : 0;
    if (!split_on && !active_share(tl)) {
        err = "deepseek41: missing peer share";
        return false;
    }
    std::vector<core::ExpertTier::Source> srcs(peer.size());
    for (size_t i = 0; i < peer.size(); ++i) srcs[i] = tier_->locate(tl, peer[i]);
    auto owner_of = [&](size_t i) -> int {
        if (!split_on) return 0;
        return srcs[i].peer ? tier_->home_card(tl, peer[i]) : block_card;
    };
    // Row offsets group by share: each share writes its experts' rows sequentially from its own dst base.
    end = at;
    for (int c = 0; c < n_sh; ++c)
        for (size_t i = 0; i < peer.size(); ++i) {
            if (owner_of(i) != c) continue;
            for (int32_t p : by[(size_t) peer[i]]) map_h[(size_t) p] = (int32_t) end++;
        }
    float* const dst = rows_ + (size_t) at * (size_t) g_.n_embd;
    prefill::PeerShare::Reduce red;
    red.w_main = w;
    red.w_count = (int64_t) T * K;
    red.acc_dst = dst;
    int64_t share_at = at;
    std::vector<prefill::PeerShare*> submitted;
    for (int c = 0; c < n_sh; ++c) {
        prefill::PeerShare* sh = split_on ? tier_->share_card(c) : active_share(tl);
        if (!sh) continue;
        std::vector<std::vector<int32_t>> tok(peer.size()), pair_idx(peer.size());
        std::vector<prefill::PeerShare::Expert> ex;
        int64_t share_rows = 0;
        for (size_t i = 0; i < peer.size(); ++i) {
            const int e = peer[i];
            if (owner_of(i) != c) continue;
            share_rows += (int64_t) by[(size_t) e].size();
            for (int32_t p : by[(size_t) e]) {
                tok[i].push_back(p / K);
                pair_idx[i].push_back(p);
            }
            prefill::PeerShare::Expert x1;
            x1.blob = srcs[i].peer ? srcs[i].peer : srcs[i].pinned;
            x1.on_peer = srcs[i].peer != nullptr;
            x1.tok = tok[i].data();
            x1.pair = pair_idx[i].data();
            x1.n = (int) tok[i].size();
            ex.push_back(x1);
        }
        if (ex.empty()) continue;
        const bool use_red = !split_on && w != nullptr;
        float* const dst_c = rows_ + (size_t) share_at * (size_t) g_.n_embd;
        if (!sh->run(share_layer(il), x, T, ex, dst_c, stream, err, use_red ? &red : nullptr, input_ready_event)) {
            for (auto* done : submitted) {   // settle shares already started before the caller reuses the buffers
                std::string jerr;
                (void) done->join(stream, jerr);   // a failed join may leave its GPU wait uninstalled: sync the event too
                if (void* ev = done->done_event()) cudaEventSynchronize((cudaEvent_t) ev);
            }
            return false;
        }
        submitted.push_back(sh);
        share_at += share_rows;
        if (use_red && red.active) {
            peer_acc = dst;
            for (size_t i = 0; i < peer.size(); ++i)
                for (int32_t p : by[(size_t) peer[i]]) map_h[(size_t) p] = -1;
        }
    }
    return true;
}

// Orders layer `tl`'s peer experts identically for `prepare_peer` and `routed_ahead`: up to `stage_capacity()` RAM
// experts lead so `prepare_peer` hides their host-to-device transfer during pre-route attention, and the remaining RAM
// experts interleave evenly among zero-copy peer-resident experts so staging overlaps compute without stalling `s_prod`.
std::vector<int> PrefillFfnImpl::peer_order(int tl) const {
    std::vector<int> ram, home;
    for (int e = g_.n_expert - 1; e >= 0; --e) {
        if (!on_peer_[(size_t) tl][(size_t) e]) continue;
        if (tier_->locate(tl, e).peer) home.push_back(e);
        else ram.push_back(e);
    }
    const prefill::PeerShare* sh = active_share(tl);
    const size_t pre_stage = sh && sh->stage_capacity() > 0 ? (size_t) sh->stage_capacity() : 12u;
    std::vector<int> out;
    out.reserve(ram.size() + home.size());
    const size_t lead = std::min(ram.size(), pre_stage);
    for (size_t i = 0; i < lead; ++i) out.push_back(ram[i]);
    const size_t rem_ram = ram.size() - lead;
    const size_t nh = home.size();
    if (rem_ram == 0) {
        out.insert(out.end(), home.begin(), home.end());
    } else if (nh == 0) {
        out.insert(out.end(), ram.begin() + (ptrdiff_t) lead, ram.end());
    } else {
        size_t ri = 0, hi = 0;
        while (ri < rem_ram || hi < nh) {
            // Emit whichever list is further behind its proportional share.
            if (hi == nh || (ri < rem_ram && (ri + 1) * nh <= (hi + 1) * rem_ram)) out.push_back(ram[lead + ri++]);
            else out.push_back(home[hi++]);
        }
    }
    return out;
}

// The second card's experts of layer `il` in a long chunk start their staging before its routing.
void PrefillFfnImpl::prepare_peer(int il) {
    const int tl = il - tier_lo_;   // the tier's and this card's own layer index
    prefill::PeerShare* sh = active_share(tl);
    if (!sh) return;
    const std::vector<int> order = peer_order(tl);
    const bool split_on = tier_ && tier_->peer_split().on();
    const int n_sh = split_on ? tier_->peer_share_count() : 1;
    const int block_card = tier_ ? tier_->peer_card_index(tl) : 0;
    for (int c = 0; c < n_sh; ++c) {
        prefill::PeerShare* sh_c = split_on ? tier_->share_card(c) : sh;
        if (!sh_c) continue;
        std::vector<prefill::PeerShare::Expert> ex;
        for (int e : order) {
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            if (split_on) {
                if (src.peer) {
                    if (tier_->home_card(tl, e) != c) continue;
                } else if (c != block_card) {
                    continue;
                }
            }
            prefill::PeerShare::Expert x1;
            x1.blob = src.peer ? src.peer : src.pinned;
            x1.on_peer = src.peer != nullptr;
            ex.push_back(x1);
        }
        if (!ex.empty()) sh_c->prepare(share_layer(il), ex);
    }
}

// Of the RAM experts `ram` (highest ids first, `rows` each), how many the second card takes beside its own experts. In a
// long chunk (`use_lead` true) the main card's link reads ahead while the layer's attention runs. `layer` is the tier's.
int PrefillFfnImpl::peer_count(int layer, const std::vector<int64_t>& ram_rows, int64_t main_rows, double main_bytes, int64_t peer_rows,
               int tokens, bool use_lead) const {
    const DevTensor* qb = m_.tensor(tier_lo_ + layer, "attn_q_b.weight");
    const double pre_cycles = use_lead ? ((qb && qb->type == GGML_TYPE_MXFP8) ? prefillp::kPreRouteCyclesMxfp8
                                                                               : prefillp::kPreRouteCycles)
                                       : 0.0;
    if (tier_ && tier_->share_for(layer)) {
        const ExpertLayer& el = m_.pack().experts[(size_t) (tier_lo_ + layer)];
        return tier_->peer_take(layer, ram_rows, main_rows, main_bytes, peer_rows, tokens, pre_cycles,
                                iq_layer(el) ? prefill::iq::macs_per_sm_cycle(el.gu_type, el.d_type)
                                             : prefill::kMmqMacsPerSmCycle,
                                /*add_return=*/true);
    }
    if (!split_share_) return 0;
    const ExpertLayer& el = m_.pack().experts[(size_t) (tier_lo_ + layer)];
    const double lead = split_rates_.sm_hz0 > 0 ? (double) tokens * pre_cycles / split_rates_.sm_hz0 : 0.0;
    const double in_row =
        (double) (basalt::prefill::mmq::q8_bytes(2, g_.n_embd) - basalt::prefill::mmq::q8_bytes(1, g_.n_embd));
    const double out_row = 4.0 * (double) g_.n_embd;
    const double act_bytes = tokens > 0 ? (double) tokens * in_row : -1.0;
    const double out_cap = (tokens > 0 && split_share_->can_reduce(tokens)) ? (double) tokens * out_row : -1.0;
    const double blob = (double) el.blob_bytes;
    const double cap_s =
        split_rates_.link1 > 0 ? (double) split_share_->stage_capacity() * blob / split_rates_.link1 : 0.0;
    const double peer_lead = (lead > 0.0 && cap_s > 0.0) ? std::min(lead, cap_s) : 0.0;
    return prefill::peer_take(split_rates_, ram_rows, main_rows, main_bytes, peer_rows, blob, in_row, out_row, lead,
                              -1.0, act_bytes, out_cap, peer_lead);
}

}  // namespace basalt::models::deepseek41
