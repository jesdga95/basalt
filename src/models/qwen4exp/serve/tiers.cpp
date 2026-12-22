// src/models/qwen4exp/serve/tiers.cpp - tiers operations for the persistent engine.
#include "basalt/models/qwen4exp/serve/record_event.hpp"
#include "basalt/models/qwen4exp/serve/usage_counts.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "engine.hpp"

namespace basalt::models::qwen4exp::serve {

namespace {
bool sync_event(cudaEvent_t ev, const char* what) {
    const cudaError_t e = cudaEventSynchronize(ev);
    if (e != cudaSuccess) {
        basalt::log::error("basalt serve", "%s: %s", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}

}  // namespace

// Seeds the adaptive tier's usage counts from the routing of the prompt just read, so the first adaptation rounds
// of a request already move the experts the new topic uses toward the GPUs.  The earlier usage decays to kSeedKeep and
// the prompt adds its routed-entry counts scaled to kSeedTokens tokens of usage.  Resident experts are always seeded;
// of the rest only the kSeedTop with the most prompt entries are (a peer-held one weighs kPeerHeldWeight, since it
// costs less to leave where it is than a CPU one).
void seed_usage_from_prompt(std::vector<float>& usage, const std::vector<uint32_t>& hist, int64_t tokens,
                            const std::vector<int32_t>& host_res, const std::vector<uint8_t>& loan_experts,
                            int64_t n_expert, const basalt::core::PeerExperts& peer) {
    constexpr double kSeedTokens = 64.0;
    constexpr float kSeedKeep = 0.3f;
    constexpr size_t kSeedTop = 32;
    if (tokens <= 0 || usage.empty() || hist.size() != usage.size() || host_res.size() != usage.size()) return;
    std::vector<uint8_t> allow(hist.size(), 1);
    std::vector<std::pair<float, size_t>> rank;
    for (size_t i = 0; i < hist.size(); ++i) {
        // The return's slots already have owners. They do not compete for the prompt's seed for CPU experts.
        if (hist[i] == 0 || host_res[i] >= 0 || (!loan_experts.empty() && loan_experts[i])) continue;
        allow[i] = 0;
        const bool on_peer = peer.valid() && peer.has((int64_t) i / n_expert, (int64_t) i % n_expert);
        rank.emplace_back((float) hist[i] * (on_peer ? kPeerHeldWeight : 1.0f), i);
    }
    const size_t k = std::min(rank.size(), kSeedTop);
    std::partial_sort(rank.begin(), rank.begin() + (ptrdiff_t) k, rank.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    for (size_t j = 0; j < k; ++j) allow[rank[j].second] = 1;
    const float scale = (float) (kSeedTokens / (double) tokens);
    for (size_t i = 0; i < hist.size(); ++i) usage[i] = usage[i] * kSeedKeep + (allow[i] ? scale * (float) hist[i] : 0.0f);
}

// The same with free places of the RAM copy instead of exchange buffers (see FileExpertSource::set_spares): each
// evicted expert's slot is copied into a free place, which becomes its home once the copies have landed.  A swap with
// no free place waits for a later round.  `released` gets the (layer, in) pairs whose places are free once the incoming
// experts are resident on the GPU.
template <class Swap, class CopyBack, class Wait>
bool resident_spare_swaps(basalt::core::FileExpertSource& src, const std::vector<int32_t>& host_res, int64_t n_expert,
                          std::vector<Swap>& swaps, CopyBack&& copy_back, Wait&& wait,
                          std::vector<std::pair<int32_t, int32_t>>& released) {
    if (!src.complement_ready() || swaps.empty()) return true;
    const size_t rel0 = released.size();
    struct Home { int32_t layer, out; uint64_t off; };
    std::vector<Home> homes;
    std::vector<Swap> kept;
    kept.reserve(swaps.size());
    for (const Swap& s : swaps) {
        if (!src.has_resident(s.layer, s.in) || src.has_resident(s.layer, s.out)) { kept.push_back(s); continue; }
        const int32_t slot = host_res[(size_t) s.layer * (size_t) n_expert + (size_t) s.out];
        if (slot < 0) continue;
        uint64_t off = 0;
        uint8_t* dst = src.spare_take(s.layer, off, s.out);
        if (dst == nullptr) continue;
        if (!copy_back(s.layer, s.out, slot, dst)) {
            basalt::log::error("basalt serve", "adaptive spare copy failed at layer %d slot %d (%s)",
                               (int) s.layer, (int) slot, cudaGetErrorString(cudaPeekAtLastError()));
            (void) wait();
            src.spare_return(s.layer, off);
            for (const Home& h : homes) src.spare_return(h.layer, h.off);
            released.resize(rel0);
            return false;
        }
        homes.push_back({s.layer, s.out, off});
        released.emplace_back(s.layer, s.in);
        kept.push_back(s);
    }
    if (!homes.empty()) {
        if (!wait()) {
            basalt::log::error("basalt serve", "adaptive spare wait failed (%s)",
                               cudaGetErrorString(cudaPeekAtLastError()));
            for (const Home& h : homes) src.spare_return(h.layer, h.off);
            released.resize(rel0);
            return false;
        }
        for (size_t hi = 0; hi < homes.size(); ++hi) {
            const Home& h = homes[hi];
            if (!src.spare_land(h.layer, h.out, h.off)) {
                basalt::log::error("basalt serve", "adaptive spare land failed at layer %d expert %d",
                                   (int) h.layer, (int) h.out);
                for (size_t hj = hi; hj < homes.size(); ++hj) src.spare_return(homes[hj].layer, homes[hj].off);
                released.resize(rel0);
                return false;
            }
        }
    }
    swaps.assign(kept.begin(), kept.end());
    return true;
}

// a layer split's later stages keep a copy of the residency table on their devices, and swap on their own
void Engine::res_upload() {
    if (d_res != nullptr) {
        const cudaError_t err = res_put(d_res);   // log-only: the uploads' control flow is unchanged
        if (err != cudaSuccess)
            basalt::log::warn("basalt serve", "the CUDA0 residency upload failed: %s", cudaGetErrorString(err));
    }
    for (auto& st : stages) {
        const basalt::core::OnDevice on(st->dev);
        const cudaError_t err = res_put(st->d_res);
        if (err != cudaSuccess)
            basalt::log::warn("basalt serve", "a stage's residency upload failed (device %d): %s", (int) st->dev,
                              cudaGetErrorString(err));
    }
}

// the peer tiers take the next most-routed CPU misses: each passes over what the primary (r0) or another tier
// holds or takes in this round; with one tier r0 is its whole view.  Only tier 0 bids on the traffic-fresh
// peer_usage view: it is the card coupled to the main tier (its demotes land there, its slots feed main's
// promotes), the tier the faster-forgetting win was measured on.  Deeper xpeers bid on leftovers with no
// upward path, where chasing traffic is churn; they keep the sticky table.
bool Engine::adapt_peers(const std::vector<int32_t>& r0, std::string& perr) {
    const int swaps_each = o.peer_adapt_swaps >= 0 ? o.peer_adapt_swaps : o.adapt_swaps;
    const float* counts = drive.d.peer_usage.empty() ? drive.d.usage.data() : drive.d.peer_usage.data();
    if (xpeers.empty()) return peer.adapt(counts, r0.data(), swaps_each, perr);
    const size_t nt = 1 + xpeers.size();
    auto tier = [&](size_t i) -> basalt::core::PeerExperts& { return i == 0 ? peer : *xpeers[i - 1]; };
    for (size_t t = 0; t < nt; ++t) {
        if (!tier(t).valid()) continue;
        std::vector<int32_t> seen = r0;
        for (size_t u = 0; u < nt; ++u) {
            if (u == t || !tier(u).valid()) continue;
            const std::vector<int32_t>& ru = tier(u).residency();
            for (size_t i = 0; i < seen.size() && i < ru.size(); ++i)
                if (ru[i] >= 0) seen[i] = 0;
            for (size_t i : tier(u).incoming())
                if (i < seen.size()) seen[i] = 0;
        }
        if (!tier(t).adapt(t == 0 ? counts : drive.d.usage.data(), seen.data(), swaps_each, perr)) return false;
    }
    return true;
}

void Engine::apply_pending(bool wait, bool exchanges) {
    if (peer.valid()) {
        if (!wait) peer.apply_pending(wait);
        else if (peer_landing) { peer.apply_pending(true); peer_landing = false; }
        else if (peer.has_pending()) { peer.issue_pending(true); peer_landing = true; }
    }
    for (size_t q = 0; q < xpeers.size(); ++q) {
        basalt::core::PeerExperts& x = *xpeers[q];
        if (!x.valid()) continue;
        if (!wait) x.apply_pending(wait);
        else if (xlanding[q]) { x.apply_pending(true); xlanding[q] = 0; }
        else if (x.has_pending()) { x.issue_pending(true); xlanding[q] = 1; }
    }
    if (pending.empty()) return;
    if (wait) {
        if (!sync_event(adapt_ev, "adaptive tier sync")) return;
    } else if (cudaEventQuery(adapt_ev) != cudaSuccess) return;
    for (auto& st : stages)
        if (st->adapt_live) {
            const basalt::core::OnDevice on(st->dev);
            if (wait) {
                if (!sync_event(st->adapt_ev, "adaptive stage sync")) return;
            } else if (cudaEventQuery(st->adapt_ev) != cudaSuccess) return;
        }
    for (auto& st : stages) st->adapt_live = false;
    if (exchanges) src.commit_exchanges();   // the resident RAM mode: the evicted experts take their places in RAM
    for (const auto& [i, slot] : pending) {
        host_res[(size_t) i] = slot;
        srcp->release((int64_t) i / g.n_expert, (int64_t) i % g.n_expert);   // in VRAM now: RAM not needed
    }
    for (const auto& [l, e] : pending_spare) src.spare_release(l, e);
    pending_spare.clear();
    pending.clear();
    res_upload();
    // a promoted expert is CUDA0's now: its peer slot takes the expert CUDA0 gave up (in RAM since the commit)
    for (const auto& p : promoted) {
        std::string perr;
        if (!peer.reassign(p[0], p[1], p[0], p[2], srcp->blob(p[0], p[2]), perr))
            basalt::log::warn("basalt serve", "%s", perr.c_str());
    }
    promoted.clear();
}

SwapRankInput Engine::rank_input() {
    const std::span<const int32_t> peers = peer.valid() ? std::span<const int32_t>(peer.residency()) : std::span<const int32_t>{};
    return {g.n_layers, g.n_expert, drive.d.usage, host_res, prof_rank, peers, loan_return_.state.protected_experts};
}

bool Engine::rank_swaps(const SwapRankInput& input, bool across, size_t base, size_t cap, size_t saturation,
                           std::vector<Swap>& swaps) {
    if (across) return swap_ranker_.across(input, base, cap, saturation, swaps);
    return swap_ranker_.by_layer(input, promote_load, cap, saturation, swaps);
}

// When the next round_begin starts a round, its ranking is made here, while the host waits on the lone slot's
// drafts; xq_round takes it if its arguments and the tables it read are unchanged by then.
void Engine::rank_ahead() {
    ahead_ready_ = false;
    if (!batch_adapt || xq_stage != 0 || (ba_win + 1) % o.adapt_every != 0) return;
    const SwapRankInput input = rank_input();
    const size_t base = (size_t) o.adapt_swaps;
    ahead_across_ = xq_across;
    ahead_base_ = base;
    ahead_cap_ = xq_saturated ? base * (size_t) kSatBoost : base;
    ahead_satn_ = base * (size_t) kSatRatio;
    ahead_in_.take(input);
    ahead_sat_ = rank_swaps(input, ahead_across_, base, ahead_cap_, ahead_satn_, ahead_swaps_);
    ahead_ready_ = true;
}

bool Engine::adapt() {
    const bool timing = basalt::core::diagnostics().decode_timing;
    if (!pending.empty()) return true;   // the previous swaps are still in flight
    const size_t cap = (size_t) o.adapt_swaps;
    rank_swaps(rank_input(), false, cap, cap, 0, ranked_swaps_);
    auto& swaps = ranked_swaps_;
    std::vector<int> staged_on;   // the devices whose adapt streams hold copies back (-1: CUDA0)
    {
        const auto& lay_sw = basalt::kernels::cpu::expert_layout();
        swaps.erase(std::remove_if(swaps.begin(), swaps.end(), [&](const Swap& s) {
            if (!lay_sw.has_per_expert(s.layer)) return false;
            const int stn = multi_gpu ? stage_of(s.layer) : 0;
            const basalt::core::ExpertCache& c = stn > 0 ? stages[(size_t) stn - 1]->cache : xcache;
            const uint64_t* soff = c.slot_offsets();
            if (soff == nullptr) return false;
            const int32_t sl = host_res[(size_t) s.layer * g.n_expert + s.out];
            if (sl < 0) return true;
            const uint64_t cap = (sl + 1 < c.full_slots() ? soff[sl + 1] : (uint64_t) c.full_bytes()) - soff[sl];
            return lay_sw.blob_size(s.layer, s.in) > cap;
        }), swaps.end());
    }
    const auto copy_back = [&](int32_t layer, int32_t out, int32_t slot, uint8_t* dst) -> bool {
        const int stn = multi_gpu ? stage_of(layer) : 0;
        GpuStage* gs = stn > 0 ? stages[(size_t) stn - 1].get() : nullptr;
        const basalt::core::ExpertCache& c = gs ? gs->cache : xcache;
        const basalt::core::OnDevice on(gs ? gs->dev : -1);
        staged_on.push_back(gs ? gs->dev : -1);
        const size_t bytes = (size_t) basalt::kernels::cpu::expert_layout().blob_size(layer, out);
        if (cudaMemcpyAsync(dst, c.device_slot(slot), bytes,
                            cudaMemcpyDeviceToHost, gs ? gs->adapt_stream : adapt_stream) != cudaSuccess) return false;
        if (timing) adapt_out_bytes.fetch_add(bytes, std::memory_order_relaxed);
        return true;
    };
    const auto wait_copies = [&]() -> bool {
        bool ok = true;
        for (const auto& st : stages)
            if (std::find(staged_on.begin(), staged_on.end(), st->dev) != staged_on.end()) {
                const basalt::core::OnDevice on(st->dev);
                ok = cudaStreamSynchronize(st->adapt_stream) == cudaSuccess && ok;
            }
        if (std::find(staged_on.begin(), staged_on.end(), -1) != staged_on.end())
            ok = cudaStreamSynchronize(adapt_stream) == cudaSuccess && ok;
        return ok;
    };
    if (!resident_spare_swaps(src, host_res, g.n_expert, swaps, copy_back, wait_copies, pending_spare)) return false;
    // A failed copy or fence can leave later stages without an event for this round.
    // Drain all live streams and discard the admissions so apply_pending cannot use
    // an old event to publish an incomplete copy or release its RAM source.
    const auto abandon = [&]() {
        const basalt::core::OnDevice on0(0);
        if (const auto e = cudaStreamSynchronize(adapt_stream); e != cudaSuccess)
            basalt::log::error("basalt serve", "adaptive tier drain failed: %s", cudaGetErrorString(e));
        for (auto& st : stages) {
            if (!st->adapt_live) continue;
            const basalt::core::OnDevice on(st->dev);
            if (const auto e = cudaStreamSynchronize(st->adapt_stream); e != cudaSuccess)
                basalt::log::error("basalt serve", "adaptive stage drain failed: %s", cudaGetErrorString(e));
            st->adapt_live = false;
        }
        pending.clear();
        pending_spare.clear();
        promoted.clear();
        res_upload();
        return false;
    };
    for (const Swap& s : swaps) {
        const size_t in = (size_t) s.layer * g.n_expert + s.in, out = (size_t) s.layer * g.n_expert + s.out;
        const int32_t slot = host_res[out];
        const uint8_t* b = srcp->blob(s.layer, s.in);
        const int stn = multi_gpu ? stage_of(s.layer) : 0;   // the swap stays in the layer's own cache
        GpuStage* gs = stn > 0 ? stages[(size_t) stn - 1].get() : nullptr;
        const basalt::core::OnDevice on(gs ? gs->dev : -1);
        const size_t bytes = (size_t) basalt::kernels::cpu::expert_layout().blob_size(s.layer, s.in);
        const cudaError_t copy = slot < 0 || b == nullptr ? cudaErrorInvalidValue :
            cudaMemcpyAsync(gs ? gs->cache.device_slot(slot) : xcache.device_slot(slot), b, bytes,
                            cudaMemcpyHostToDevice, gs ? gs->adapt_stream : adapt_stream);
        if (copy != cudaSuccess) {
            basalt::log::error("basalt serve", "adaptive swap copy failed (layer %d, slot %d): %s",
                               (int) s.layer, (int) slot, cudaGetErrorString(copy));
            (void) cudaGetLastError();
            return abandon();
        }
        if (timing) adapt_in_bytes.fetch_add(bytes, std::memory_order_relaxed);
        if (gs) gs->adapt_live = true;
        host_res[out] = basalt::core::kNotResident;   // evicted now: the CPU computes it meanwhile
        srcp->prefetch(s.layer, s.out);   // a file-backed arena released its pages: read them back ahead
        pending.emplace_back((int32_t) in, slot);      // resident once the copy has landed
        if (peer.valid() && peer.has(s.layer, s.in)) promoted.push_back({s.layer, s.in, s.out});
    }
    if (!swaps.empty() && !record_event(adapt_ev, adapt_stream, 0, "adaptive tier event record")) return abandon();
    for (auto& st : stages)
        if (st->adapt_live) {
            const basalt::core::OnDevice on(st->dev);
            if (!record_event(st->adapt_ev, st->adapt_stream, (int) st->dev, "adaptive stage event record"))
                return abandon();
        }
    // the routing counted since the start (each count adds up to 1 / (1 - --adapt-decay) over its decays: the
    // sum is proportional to the routing itself) - only with --expert-profile-save, else `heat` is empty
    for (size_t i = 0; i < heat.size(); ++i) heat[i] += (double) drive.d.usage[i];
    if (peer.valid()) {                   // multi-GPU: the peer tiers take the next most-routed CPU misses
        std::vector<int32_t> r0 = host_res;
        for (const auto& [i, slot] : pending) r0[(size_t) i] = slot;   // swapped into the primary already
        std::string perr;
        if (!adapt_peers(r0, perr)) {
            basalt::log::error("basalt serve", "%s", perr.c_str());
            return false;
        }
    }
    for (float& v : drive.d.usage) v *= o.adapt_decay;
    for (float& v : drive.d.peer_usage) v *= peer_decay;
    return true;
}

void Engine::xq_settle() {
    if (!xq_unsettled) return;
    (void) sync_event(adapt_ev, "adaptive settle sync");
    for (const auto& [l, e] : xq_spare_released) src.spare_release(l, e);
    xq_spare_released.clear();
    for (const auto& [l, e] : xq_released) srcp->release(l, e);
    xq_released.clear();
    res_upload();
    xq_unsettled = false;
}

bool Engine::xq_round() {
    xq_settle();
    const bool timing = basalt::core::diagnostics().decode_timing;
    // The base share goes first, then the peer, then the extra swaps of a saturated round.
    const size_t base = (size_t) o.adapt_swaps;
    const size_t cap = xq_saturated ? base * (size_t) kSatBoost : base;
    const size_t saturation = base * (size_t) kSatRatio;
    const SwapRankInput input = rank_input();
    if (ahead_ready_ && ahead_across_ == xq_across && ahead_base_ == base && ahead_cap_ == cap &&
        ahead_satn_ == saturation && ahead_in_.matches(input)) {
        ranked_swaps_.swap(ahead_swaps_);
        xq_saturated = ahead_sat_;
        ++ba_ahead;
    } else {
        xq_saturated = rank_swaps(input, xq_across, base, cap, saturation, ranked_swaps_);
    }
    ahead_ready_ = false;
    const auto& swaps = ranked_swaps_;
    xq.clear();
    size_t n_noplace = 0, n_novictim = 0, n_nomargin = 0;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    if (peer_excl) {
        xq_taken_.assign(host_res.size(), 0);
        for (const Swap& s : swaps) xq_taken_[(size_t) s.lout * g.n_expert + s.out] = 1;
    }
    auto plan = [&](Swap s) -> bool {
        // an expert only the peer holds is copied from its VRAM; it needs a RAM place for the one it replaces
        const bool p2p = peer_excl && peer.has(s.layer, s.in) && !src.has_resident(s.layer, s.in);
        if (p2p && src.has_resident(s.layer, s.out)) {
            // a lent slot's expert keeps its RAM place, which the incoming one would not have: the layer's
            // least-routed expert without one goes instead, if that is still a gain
            const float* u = drive.d.usage.data() + (size_t) s.layer * g.n_expert;
            int32_t best = -1;
            for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
                const size_t k = (size_t) s.layer * g.n_expert + e;
                if (host_res[k] < 0 || src.has_resident(s.layer, e) || xq_taken_[k]) continue;
                if (best < 0 || u[e] < u[best]) best = e;
            }
            if (best < 0) { ++n_novictim; return true; }
            if (u[s.in] - kPromoteMargin < u[best] + 1.5f) { ++n_nomargin; return true; }
            xq_taken_[(size_t) s.layer * g.n_expert + best] = 1;
            s.out = best;
        }
        const int32_t slot = host_res[(size_t) s.lout * g.n_expert + s.out];
        if (slot < 0) return true;
        if (lay.has_per_expert(s.layer) && xcache.slot_offsets() != nullptr) {
            const uint64_t* soff = xcache.slot_offsets();
            const uint64_t cap = (slot + 1 < xcache.full_slots() ? soff[slot + 1] : (uint64_t) xcache.full_bytes()) - soff[slot];
            if (lay.blob_size(s.layer, s.in) > cap) return true;
        }
        const bool xchg = src.complement_ready() && (p2p || src.has_resident(s.layer, s.in)) &&
                          !src.has_resident(s.lout, s.out);
        uint64_t off = 0;
        if (xchg) {
            uint8_t* dst = src.spare_take(s.lout, off, s.out);
            if (dst == nullptr) { ++n_noplace; return true; }   // no free place: a later round
            const size_t bytes = (size_t) lay.blob_size(s.lout, s.out);
            if (cudaMemcpyAsync(dst, xcache.device_slot(slot), bytes,
                                cudaMemcpyDeviceToHost, adapt_stream) != cudaSuccess) {
                basalt::log::error("basalt serve", "an eviction copy failed (layer %d, slot %d): %s",
                             (int) s.lout, (int) slot, cudaGetErrorString(cudaGetLastError()));
                (void) cudaStreamSynchronize(adapt_stream);
                src.spare_return(s.lout, off);
                return false;
            }
            if (timing) adapt_out_bytes.fetch_add(bytes, std::memory_order_relaxed);
        }
        if (p2p) peer.hold(s.layer, s.in);
        xq.push_back({s.layer, s.in, s.out, s.lout, slot, off, xchg,
                      peer.valid() && peer.has(s.layer, s.in), p2p});
        return true;
    };
    auto rollback_xq = [&]() {
        if (xq.empty()) return;
        (void) cudaStreamSynchronize(adapt_stream);
        for (const XSwap& x : xq)
            if (x.xchg) src.spare_return(x.lout, x.off);
        xq.clear();
    };
    const size_t n_base = std::min(swaps.size(), base);
    for (size_t i = 0; i < n_base; ++i)
        if (!plan(swaps[i])) { rollback_xq(); return false; }
    for (size_t i = 0; i < heat.size(); ++i) heat[i] += (double) drive.d.usage[i];
    std::vector<size_t> peer_takes;
    if (peer.valid()) {   // the peer tiers take the next most-routed CPU misses (not the ones moving to CUDA0)
        // r0 is CUDA0 after the round: its victims are gone, so a peer copy of one is no second copy to drop
        std::vector<int32_t> r0 = host_res;
        for (const XSwap& x : xq) {
            r0[(size_t) x.layer * g.n_expert + x.in] = x.slot;
            r0[(size_t) x.lout * g.n_expert + x.out] = basalt::core::kNotResident;
        }
        std::string perr;
        if (!adapt_peers(r0, perr)) {
            basalt::log::error("basalt serve", "%s", perr.c_str());
            rollback_xq();
            return false;
        }
        if (swaps.size() > n_base) {
            peer_takes = peer.incoming();
            for (const auto& xpe : xpeers)
                if (xpe->valid())
                    for (size_t i : xpe->incoming()) peer_takes.push_back(i);
        }
        std::sort(peer_takes.begin(), peer_takes.end());
    }
    for (size_t i = n_base; i < swaps.size(); ++i) {
        if (std::binary_search(peer_takes.begin(), peer_takes.end(),
                               (size_t) swaps[i].layer * g.n_expert + swaps[i].in)) continue;
        if (!plan(swaps[i])) { rollback_xq(); return false; }
    }
    xq_swapped += (int64_t) xq.size();
    xq_noplace += (int64_t) n_noplace;
    if ((n_noplace || n_novictim || n_nomargin) && basalt::core::diagnostics().decode_timing)
        basalt::log::info("basalt serve", "adaptive round: %lld swaps queued, %lld deferred (no free RAM place), "
                                         "%lld skipped (no eligible victim), %lld rejected (victim margin)",
                          (long long) xq.size(), (long long) n_noplace, (long long) n_novictim,
                          (long long) n_nomargin);
    if (!xq.empty()) {
        if (!record_event(adapt_ev, adapt_stream, 0, "adaptive tier event record")) {
            rollback_xq();
            return false;
        }
        xq_stage = 1;
    }
    for (float& v : drive.d.usage) v *= fast_decay;
    for (float& v : drive.d.peer_usage) v *= peer_fast_decay;
    return true;
}

// `wait`: step (3) waits for the copies even with the landed words (the batch windows, a drain)
bool Engine::xq_advance(bool wait) {
    if (xq_stage == 0) return true;
    ba_join();   // the round's copies may still be queuing on the worker; this step reads and clears what they write
    if (xq_stage == 2) ver.flush_post_launch();
    const bool nowait = xq_stage == 2 && xq_words && !wait && !xq_word_failed;
    if (!nowait && !sync_event(adapt_ev, "adaptive advance sync")) return false;
    if (xq_stage == 1) {
        const bool timing = basalt::core::diagnostics().decode_timing;
        // A failure after the eviction landings below must drop the round: re-entering stage 1 would
        // land them twice.  The victims are already non-resident and the incoming experts were never
        // marked resident, so dropping the bookkeeping leaves the CPU computing the incoming experts.
        auto drop_round = [&]() {
            xq.clear();
            xq_stage = 0;
            return false;
        };
        for (size_t i = 0; i < xq.size(); ++i) {
            const XSwap& x = xq[i];
            // a peer tier that dropped its own copy of the victim this round may have landed it in RAM first: the
            // victim is in RAM then, and the place taken for it goes back
            if (x.xchg && src.has_resident(x.lout, x.out)) src.spare_return(x.lout, x.off);
            else if (x.xchg && !src.spare_land(x.lout, x.out, x.off)) {
                basalt::log::error("basalt serve", "an evicted expert has no RAM place (layer %d, expert %d)",
                             (int) x.lout, (int) x.out);
                for (size_t j = i; j < xq.size(); ++j)
                    if (xq[j].xchg) src.spare_return(xq[j].lout, xq[j].off);
                res_upload();
                return drop_round();
            }
            host_res[(size_t) x.lout * g.n_expert + x.out] = basalt::core::kNotResident;
        }
        {   // the residency uploads go ahead of the incoming copies in the copy queue
            std::string perr;
            if (!ver.dm_presync(perr)) basalt::log::warn("basalt serve", "%s", perr.c_str());
            res_upload();
            ver.dm_fence(adapt_stream);
        }
        bool deferred = false, p2p = false;
        for (const XSwap& x : xq) {   // stream order keeps each behind its slot's eviction copy
            std::string perr;
            if (x.p2p) {
                if (!peer.copy_to(x.layer, x.in, xcache.device_slot(x.slot), adapt_stream, perr)) {
                    basalt::log::error("basalt serve", "%s", perr.c_str());
                    return drop_round();
                }
                if (timing)
                    adapt_in_bytes.fetch_add((uint64_t) basalt::kernels::cpu::expert_layout().blob_size(x.layer, x.in),
                                             std::memory_order_relaxed);
                p2p = true;
                continue;
            }
            deferred = true;
        }
        if (p2p && !record_event(p2p_ev, adapt_stream, 0, "adaptive p2p event record")) return drop_round();
        const uint32_t* pw = nullptr;   // this round's landed words and number
        // the landed words let a window use a swapped-in expert on the GPU the moment its own copy lands, which
        // rounds differently from the CPU's: off, a swap's experts are used only from the step that lands them
        constexpr bool kLandedWords = false;
        xq_words = kLandedWords && xq_pin != nullptr && ver.landed_ok();
        if (xq_words) {
            ++xq_no;
            uint32_t* w = xq_pin + (size_t) (xq_no % kXqPinRounds) * (size_t) (g.n_layers + 1);
            // a layer without an incoming RAM copy is in now (its copies out of the peer are ahead), the others
            // once their own copies are
            for (int64_t l = 0; l < g.n_layers; ++l) w[l] = xq_no;
            for (const XSwap& x : xq)
                if (!x.p2p) w[x.layer] = xq_no - 1;
            w[g.n_layers] = xq_no;
            if (cudaMemcpyAsync(ver.landed_words(), w, (size_t) g.n_layers * 4, cudaMemcpyHostToDevice, adapt_stream) !=
                cudaSuccess) {
                basalt::log::error("basalt serve", "the landed words' copy failed: %s", cudaGetErrorString(cudaGetLastError()));
                return drop_round();
            }
            pw = w;
        }
        xq_copy_ok.assign(xq.size(), 1);
        xq_word_failed = false;
        if (deferred) {   // the RAM copies are queued once the next window is launched, and run beside it
            auto copies = [this, pw, timing] {
                const auto& lay2 = basalt::kernels::cpu::expert_layout();
                std::vector<uint32_t> ord;   // layer order: a layer's word goes up right after its own copies
                for (uint32_t i = 0; i < (uint32_t) xq.size(); ++i)
                    if (!xq[i].p2p) ord.push_back(i);
                std::stable_sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return xq[a].layer < xq[b].layer; });
                uint64_t copied = 0;
                for (size_t k = 0; k < ord.size(); ++k) {
                    const uint32_t idx = ord[k];
                    const XSwap& x = xq[idx];
                    const uint8_t* b = srcp->blob(x.layer, x.in);
                    const size_t bytes = (size_t) lay2.blob_size(x.layer, x.in);
                    if (b == nullptr || cudaMemcpyAsync(xcache.device_slot(x.slot), b, bytes,
                                                        cudaMemcpyHostToDevice, adapt_stream) != cudaSuccess) {
                        xq_copy_ok[idx] = 0;
                        basalt::log::warn("basalt serve", "adaptive swap copy failed (layer %d, slot %d): %s",
                                     (int) x.layer, (int) x.slot, cudaGetErrorString(cudaGetLastError()));
                    } else if (timing) {
                        copied += bytes;
                    }
                    if (pw != nullptr && (k + 1 == ord.size() || xq[ord[k + 1]].layer != x.layer) &&
                        cudaMemcpyAsync(ver.landed_words() + x.layer, pw + g.n_layers, 4, cudaMemcpyHostToDevice,
                                        adapt_stream) != cudaSuccess) {
                        xq_word_failed = true;
                        basalt::log::warn("basalt serve", "the landed word's copy failed (layer %d): %s", (int) x.layer,
                                     cudaGetErrorString(cudaGetLastError()));
                    }
                }
                if (timing) adapt_in_bytes.fetch_add(copied, std::memory_order_relaxed);
                if (!record_event(adapt_ev, adapt_stream, 0, "adaptive tier event record"))
                    for (auto& ok : xq_copy_ok) ok = 0;   // the drain failed: keep the incoming experts non-resident
                (void) cudaStreamQuery(adapt_stream);
            };
            // a copy from pageable RAM holds the calling thread until the copy runs, and a window launched ahead of it
            // waits for that thread to serve its rings: such a round's copies are queued here, before the window
            if (std::all_of(xq.begin(), xq.end(), [&](const XSwap& x) { return x.p2p || srcp->pinned(x.layer, x.in); }))
                ver.set_post_launch(std::move(copies));
            else
                copies();
        } else {
            if (!record_event(adapt_ev, adapt_stream, 0, "adaptive tier event record")) return drop_round();
            (void) cudaStreamQuery(adapt_stream);
        }
        xq_stage = 2;
        return true;
    }
    // with the landed words the incoming experts are resident from the next window on while their copies land:
    // its gate/up launches wait for them, and what needs them done waits in xq_settle
    if (nowait && std::any_of(xq.begin(), xq.end(), [](const XSwap& x) { return x.p2p; }))
        if (!sync_event(p2p_ev, "adaptive p2p sync")) return false;   // a promotion's peer slot is refilled below
    for (size_t i = 0; i < xq.size(); ++i) {
        const XSwap& x = xq[i];
        const bool ok = i >= xq_copy_ok.size() || xq_copy_ok[i] != 0;
        if (!ok) continue;
        host_res[(size_t) x.layer * g.n_expert + x.in] = x.slot;
        if (x.xchg && !x.p2p) {
            if (nowait) xq_spare_released.emplace_back(x.layer, x.in);
            else src.spare_release(x.layer, x.in);
        }
        if (nowait) xq_released.emplace_back(x.layer, x.in);
        else srcp->release(x.layer, x.in);
    }
    if (nowait) {
        std::string perr;
        if (!ver.landed_need(xq_no, perr)) {
            basalt::log::error("basalt serve", "%s", perr.c_str());
            return false;
        }
        xq_unsettled = true;
    } else {
        res_upload();
    }
    for (size_t i = 0; i < xq.size(); ++i) {   // a promoted expert's peer slot takes the one CUDA0 gave up, from any layer
        const XSwap& x = xq[i];
        if (!x.promo || (i < xq_copy_ok.size() && xq_copy_ok[i] == 0)) continue;
        std::string perr;
        if (!peer.reassign(x.layer, x.in, x.lout, x.out, srcp->blob(x.lout, x.out), perr))
            basalt::log::warn("basalt serve", "%s", perr.c_str());
    }
    xq.clear();
    xq_copy_ok.clear();
    xq_word_failed = false;
    xq_stage = 0;
    return true;
}

bool Engine::xq_drain() {
    while (xq_stage != 0)
        if (!xq_advance(true)) return false;
    xq_settle();
    return true;
}

int Engine::init_tiers() {
    all_experts_resident = tp.active || (!host_res.empty() &&
        std::all_of(host_res.begin(), host_res.end(), [](int32_t r) { return r >= 0; }));
    if (usage_counts_wanted(o.adapt_every, o.adapt_swaps, all_experts_resident, multi_gpu, kv_floor)) {
        drive.d.usage.assign((size_t) (g.n_layers * g.n_expert), 0.0f);
        drive.d.peer_usage.assign(drive.d.usage.size(), 0.0f);
    }

    if (!o.expert_profile_save.empty() && !all_experts_resident) {
        if (drive.d.usage.empty() || host_res.empty())
            basalt::log::warn("basalt serve", "--expert-profile-save needs the adaptive tier (--adapt-every and "
                                 "--adapt-swaps above 0) and an expert profile: nothing will be saved");
        else
            heat.assign(drive.d.usage.size(), 0.0);
    }
    profile_saved_at = Clock::now();
    adapt_stream = nullptr;
    if (cudaStreamCreateWithFlags(&adapt_stream, cudaStreamNonBlocking) != cudaSuccess) {
        basalt::log::error("basalt serve", "cannot create the refill stream");
        return 1;
    }

    adapt_ev = nullptr;
    if (cudaEventCreateWithFlags(&adapt_ev, cudaEventDisableTiming) != cudaSuccess) {
        basalt::log::error("basalt serve", "cannot create the refill event");
        return 1;
    }

    // the peer's swaps land a window after their copies are queued, so no window waits for a copy
    peer_landing = false;
    xlanding = std::vector<uint8_t>(xpeers.size(), 0);

    // the profile's rank of each pair: of equally routed experts the better-ranked one comes in and the worse-ranked
    // one leaves first
    prof_rank = std::vector<int32_t>((size_t) (g.n_layers * g.n_expert), (int32_t) profile.size());
    for (size_t i = 0; i < profile.size(); ++i) {
        const int64_t pl = profile[i].first, pe = profile[i].second;
        if (pl >= 0 && pl < g.n_layers && pe >= 0 && pe < g.n_expert && prof_rank[(size_t) (pl * g.n_expert + pe)] == (int32_t) profile.size())
            prof_rank[(size_t) (pl * g.n_expert + pe)] = (int32_t) i;
    }

    // The resident RAM mode on one GPU, with or without the peer: a round's swaps move in three steps at window
    // boundaries, with no host copy and no blocking copy on the decode path.  (1) The evicted experts' slots are
    // copied by DMA into free places of the RAM copy (they stay resident meanwhile).  (2) Those places become
    // theirs, the CPU computes them, and the incoming experts are copied into the slots.  (3) The incoming experts
    // are resident and their RAM places free.  Step (2) waits for the eviction copies; at step (3) the next
    // window's gate/up launches wait for their own layer's incoming copies (the landed words below), so the loop
    // does not, and where an expert runs depends only on the window count, as with the plain rounds.
    adapt_fast = !multi_gpu;
    // Its rounds come every --adapt-every windows, so the counts decay less per round than the plain default
    // (--adapt-decay when given, else 0.85): the routing counts stay large enough for the thresholds and the peer
    // margin.
    fast_decay = o.adapt_decay_set ? o.adapt_decay : 0.85f;
    peer_decay = o.peer_adapt_decay_given ? o.peer_adapt_decay : o.adapt_decay;
    peer_fast_decay = o.peer_adapt_decay_given ? o.peer_adapt_decay : fast_decay;

    peer_excl = o.peer_exclusive && peer.valid() && src.complement_ready();
    // the rounds rank over all layers when at most one peer tier holds experts (not exclusively) and every layer's
    // blobs are one size (a slot then takes any layer's expert)
    xq_across = xpeers.empty() && !peer_excl && !basalt::kernels::cpu::expert_layout().has_per_expert(0);
    for (int64_t l = 1; xq_across && l < g.n_layers; ++l)
        xq_across = !basalt::kernels::cpu::expert_layout().has_per_expert(l) &&
                    basalt::kernels::cpu::expert_layout().blob_bytes(l) == basalt::kernels::cpu::expert_layout().blob_bytes(0);

    xq_stage = 0;   // 0 idle, 1 evictions copying to RAM, 2 incoming experts copying to their slots
    xq_saturated = false;   // the last round had at least kSatRatio times --adapt-swaps misses to swap
    xq_swapped = 0;
    xq_noplace = 0;

    xq_no = 0;
    xq_words = false;   // the round in flight writes the landed words
    xq_pin = nullptr;
    if (ver.landed_words() != nullptr &&
        cudaHostAlloc((void**) &xq_pin, (size_t) kXqPinRounds * (size_t) (g.n_layers + 1) * 4, cudaHostAllocPortable) !=
            cudaSuccess) {
        cudaGetLastError();
        xq_pin = nullptr;
    }
    p2p_ev = nullptr;   // the copies out of the peer's slots, which a promotion's reassign refills
    if (cudaEventCreateWithFlags(&p2p_ev, cudaEventDisableTiming) != cudaSuccess) {
        basalt::log::error("basalt serve", "cannot create the peer refill event");
        return 1;
    }
    // a round made resident before its copies were done: the bookkeeping that waits for them (the next round or
    // a drain), and the RAM pages of its experts
    xq_unsettled = false;
    return 0;
}

}  // namespace basalt::models::qwen4exp::serve
