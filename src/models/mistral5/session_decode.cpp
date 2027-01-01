// src/models/mistral5/session_decode.cpp - a Mistral 5 session's decode windows, the sampling calls on a window's rows, the
// experts' reports and SLEEP.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/expert_map.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/tier_reports.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/residency.hpp"
#include "models/mistral5/tp_experts.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

namespace {
std::vector<core::ExpertTier*> tiers_of(const Mistral5Model& m) {
    std::vector<core::ExpertTier*> out;
    out.reserve((size_t) m.cards());
    for (int c = 0; c < m.cards(); ++c) out.push_back(m.tier(c));
    return out;
}
}  // namespace

void Session::between_requests() {
    if (m_.tp2()) return;
    for (int c = 0; c < m_.cards(); ++c)
        if (TierExperts* ex = m_.experts(c)) ex->new_request();
}

void Session::end_prompt() {
    if (m_.tp2()) return;
    for (int c = 0; c < m_.cards(); ++c) {
        TierExperts* ex = m_.experts(c);
        if (!ex) continue;
        if (m_.slots() == 1) ex->new_request();
        else ex->rearm_copies();
    }
}

model::Result Session::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens < 1) return {model::Status::Error, "mistral5: an empty window"};
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "mistral5: the window runs past the context"};
    if (model::Result b = ensured(r.pos + r.n_tokens); !b.ok()) return b;   // a refusal leaves the state as it was
    std::string err;
    if (!prompt_end(err, /*defer_peer=*/true)) return {model::Status::Error, "mistral5: " + err};
    // Drawn MTP drafts (TP=2): eligibility from this request alone (the engine marks windows whose drafts are the
    // drafter's own; a seeded request never draws — draw_drafts is already false for it).
    drawn_active_ = m_.tp2() && r.drawn_drafts && r.sampling && r.sampling->draw_drafts && !r.sampling->greedy &&
                    r.sampling->temperature > 0.0f && draws_.bias() == nullptr && r.sampling->logit_bias == nullptr &&
                    r.sampling->allow_mask == nullptr;
    drawn_seed_ = r.sampling ? r.sampling->seed : 0;
    drawn_temp_ = r.sampling ? r.sampling->temperature : 0.0f;
    window_cold_ = false;
    capture_ms_ = 0.0;
    stale_ = true;   // until the window is in
    cells_valid_ = std::min(cells_valid_, r.pos);
    keep_restored(r.pos);
    if (!settle(r.pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    bool tp2_synced = false;
    for (int t0 = 0; t0 < r.n_tokens; t0 += w_.R) {
        const int n = std::min(w_.R, r.n_tokens - t0);
        const bool last = t0 + n == r.n_tokens;
        if (t0 > 0 && !settle(r.pos + t0, err)) return {model::Status::Error, "mistral5: " + err};
        const bool want = r.row_tokens || (last && (r.next_token || r.logits));
        const int head = !want ? 0 : r.row_tokens ? n : 1;
        const bool no_modifiers =
            draws_.bias() == nullptr &&
            (r.sampling == nullptr ||
             (r.sampling->logit_bias == nullptr && r.sampling->allow_mask == nullptr &&
              r.sampling->top_ids == nullptr &&
              (r.sampling->penalty_last_n == 0 ||
               (r.sampling->penalty_repeat == 1.0f && r.sampling->penalty_freq == 0.0f &&
                r.sampling->penalty_present == 0.0f))));
        const bool want_greedy_only =
            want && !(last && r.logits) && no_modifiers &&
            (r.history == nullptr || r.history_len == 0) &&
            (r.sampling == nullptr ||
             ((r.sampling->greedy || r.sampling->temperature <= 0.0f) && r.sampling->think_temperature <= 0.0f));
        // mx_vhead guarantees exact logits only on rows within Delta of the global top-64; require exact full-vocab
        // MMVQ whenever logits are returned, modifiers/masks/penalties apply, or top_k is unbounded.
        // (request_prefill sets draw_drafts on every unseeded request; greedy and top_k <= 64 remain exact.)
        const bool vhead_safe =
            want_greedy_only ||
            (want && !(last && r.logits) && no_modifiers && r.sampling != nullptr &&
             r.sampling->top_k > 0 && r.sampling->top_k <= bk::kSamplerNarrowMax);
        if (m_.tp2()) {
            const int keep_mode = want_greedy_only ? 1 : (vhead_safe ? std::max(2, r.sampling->top_k) : 0);
            const bool exact_logits = !vhead_safe;
            // draft-in-verify (session_internal.hpp): a whole window of picked rows whose MTP cache draft_begin_tp2 left
            // holding every position before it; greedy picks run its MTP rows in the window's graph. Drawn picks would run
            // them in a graph of their own after draw(), its first draft screened before draft_ctx takes the anchor: on
            // sampled text that cost draft length and decode speed, so greedy windows only.
            const bool div = keep_mode == 1 && div_fits(n) && r.tokens && t0 == 0 && last &&
                             head == n && mtp_exact_ == r.pos && mtp_anchor_ == r.tokens[0] && mtp_next_ == r.pos - 1;
            mtp_exact_ = -1;
            if (!forward_tp2(r.tokens + t0, n, r.pos + t0, head, keep_mode, err, exact_logits, div))
                return {model::Status::Error, "mistral5: " + err};
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
            head_rows_ = head;
            if (!want) continue;
            const int32_t* p = nullptr;
            bool compact = false;
            if (last_tp_greedy_) {
                // mirror draw() exactly for post-window resample_row / row_logprobs.
                bk::SamplerParams sp;
                if (r.sampling) sp = *r.sampling;
                else { sp.greedy = true; sp.temperature = 0.f; }
                sp.counter += (uint64_t) t0;
                sp.logit_bias = draws_.bias();
                sampling_ = sp;
                history_len_ = 0;
                if (const cudaError_t ce = cudaMemcpyAsync(pick_h_, pick_, (size_t) head * 4, cudaMemcpyDeviceToHost, stream_);
                    ce != cudaSuccess)
                    return {model::Status::Error,
                            model::pick_failure_message("mistral5", "tp2 greedy copy", {}, cudaGetErrorString(ce))};
                p = pick_h_;
            } else {
                err.clear();
                p = draw(r, t0, head, stream_, err, &compact);
            }
            if (p && div && cudaMemcpyAsync(div_h_, div_d_[0], 3 * 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
                return {model::Status::Error, "mistral5: the draft-in-verify read-back failed"};
            bool sync_ok = false;
            bool compact_redraw = false;
            cudaError_t sync_err = cudaSuccess;
            if (p) {
                if (last) {
                    cudaError_t e0 = cudaSuccess, e1 = cudaSuccess;
                    m_.tp_worker().run_pair([&] { e0 = core::window_sync::host_sync(stream_); },
                                            [&] { e1 = core::window_sync::host_sync(r1_.stream); });
                    sync_err = e0 != cudaSuccess ? e0 : e1;
                    sync_ok = sync_err == cudaSuccess && !m_.tp_timed_out_any();
                    tp2_synced = sync_ok;
                } else {
                    sync_err = core::window_sync::host_sync(stream_);
                    sync_ok = sync_err == cudaSuccess && !m_.tp_timed_out_any();
                }
            }
            if (sync_ok && compact && std::any_of(p, p + head, [](int32_t id) { return id < 0; })) {
                compact_redraw = true;
                err.clear();
                p = draw(r, t0, head, stream_, err, nullptr);
                if (p) {
                    sync_err = core::window_sync::host_sync(stream_);
                    sync_ok = sync_err == cudaSuccess;
                } else {
                    sync_ok = false;
                }
            }
            if (!sync_ok) {
                const bool timed_out = m_.tp_timed_out_any();
                const std::string msg = !p
                    ? model::pick_failure_message("mistral5", compact_redraw ? "tp2 compact redraw" : "tp2", err)
                    : timed_out
                          ? model::pick_failure_message("mistral5", compact_redraw ? "tp2 compact redraw" : "tp2", {},
                                                        "TP timeout")
                          : model::pick_failure_message("mistral5",
                                                        compact_redraw ? "tp2 compact redraw host sync" : "tp2 host sync",
                                                        {}, cudaGetErrorString(sync_err));
                m_.tp_recover_or_exit(2000);
                return {model::Status::Error, msg};
            }
            if (div) {   // the picks its MTP rows took, the accepted row and its draft (settle_tp2, draft_begin_tp2)
                div_win_ = true;
                div_pick_.assign(p, p + n);
                div_a_ = div_h_[0], div_tok_ = div_h_[1];
                std::memcpy(&div_prob_, div_h_ + 2, sizeof(float));
            }
            if (r.row_tokens) std::copy(p, p + n, r.row_tokens + t0);
            if (last && r.next_token) *r.next_token = p[head - 1];
            if (last && r.logits) {
                if (!ensure_full_logits_tp2(err)) return {model::Status::Error, "mistral5: " + err};
                if (core::device_copy(r.logits, logits_ + (size_t) (head - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4,
                                      cudaMemcpyDeviceToHost) != cudaSuccess)
                    return {model::Status::Error, "mistral5: copying the logits failed"};
            }
            continue;
        }
        // With no top_k and top_p at 1, min_p alone ends the list: every row it can keep is within -log(min_p) of the best.
        const bool to_depth = want && !(last && r.logits) && no_modifiers && r.sampling != nullptr && r.sampling->top_k <= 0 &&
                              r.sampling->top_p == 1.0f && r.sampling->min_keep <= 1 && r.sampling->min_p <= 1.0f &&
                              r.sampling->min_p >= std::exp(-kVheadDepth) && r.sampling->tfs_z <= 0.0f &&
                              (r.sampling->typical_p <= 0.0f || r.sampling->typical_p >= 1.0f) && r.sampling->top_a <= 0.0f &&
                              r.sampling->xtc_prob <= 0.0f && r.sampling->smooth_factor <= 0.0f &&
                              r.sampling->dyna_low == r.sampling->dyna_high;
        const int vhead = !m_.vproxy() || !bk::mx_vhead_supported(g_.n_embd, g_.n_vocab, head) ? 0 : vhead_safe ? 1 : to_depth ? 2 : 0;
        if (!forward(r.tokens + t0, n, r.pos + t0, head, nullptr, err, vhead)) return {model::Status::Error, "mistral5: " + err};
        hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        head_rows_ = head;
        if (!want) continue;
        bool compact = false;
        err.clear();
        const int32_t* p = draw(r, t0, head, stream_, err, &compact);
        if (!p) return {model::Status::Error, model::pick_failure_message("mistral5", nullptr, err)};
        if (const cudaError_t se = core::window_sync::host_sync(stream_); se != cudaSuccess)
            return {model::Status::Error, model::pick_failure_message("mistral5", "host sync", {}, cudaGetErrorString(se))};
        if (compact && std::any_of(p, p + head, [](int32_t id) { return id < 0; })) {
            err.clear();
            p = draw(r, t0, head, stream_, err, nullptr);
            if (!p) return {model::Status::Error, model::pick_failure_message("mistral5", "compact redraw", err)};
            if (const cudaError_t se = core::window_sync::host_sync(stream_); se != cudaSuccess)
                return {model::Status::Error,
                        model::pick_failure_message("mistral5", "compact redraw host sync", {}, cudaGetErrorString(se))};
        }
        if (r.row_tokens) std::copy(p, p + n, r.row_tokens + t0);
        if (last && r.next_token) *r.next_token = p[head - 1];
        if (last && r.logits &&
            core::device_copy(r.logits, logits_ + (size_t) (head - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4,
                              cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "mistral5: copying the logits failed"};
    }
    if (m_.tp2()) {
        if (!tp2_synced) {
            bool ok0 = false, ok1 = false;
            m_.tp_worker().run_pair([&] { ok0 = core::window_sync::host_sync(stream_) == cudaSuccess; },
                                    [&] { ok1 = core::window_sync::host_sync(r1_.stream) == cudaSuccess; });
            if (!ok0 || !ok1 || m_.tp_timed_out_any()) {
                m_.tp_recover_or_exit(2000);
                return {model::Status::Error, "mistral5: the tensor pair's window failed"};
            }
        }
    } else {
        bool bad = false;
        std::string first_err;
        for (int c = 0; c < m_.cards(); ++c) {
            const core::OnDevice on(m_.card_device(c));
            if (core::window_sync::host_sync(stream_of(c)) != cudaSuccess) {
                bad = true;
                if (first_err.empty()) first_err = "mistral5: the window failed";
            }
            std::string card_err;
            if (TierExperts* ex = m_.experts(c); ex && ex->failed(card_err)) {   // the window ran on, past an expert it did not get
                bad = true;
                if (first_err.empty()) first_err = card_err;
            }
        }
        if (bad) return {model::Status::Error, first_err};
    }
    stale_ = false;
    cells_valid_ = r.pos + r.n_tokens;
    return {};
}

model::Result Session::set_logit_bias(const float* bias) {
    std::string e;
    if (!draws_.set_bias(bias, stream_, e)) return {model::Status::Error, "mistral5: " + e};
    return {};
}

model::Result Session::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    std::string e;
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "mistral5: the row is not in the last window"};
    if (batch_logits_stale()) return {model::Status::Error, "mistral5: batch logits were overwritten by a later batch round"};
    if (!ensure_exact_logits(e)) return {model::Status::Error, "mistral5: " + e};
    int32_t t = 0;
    const core::HeadRows h{active_logits(), stream_, d_hist_, history_len_};
    if (!draws_.redraw(h, row, sampling_, allow_mask, bias, false, pick_ + w_.R, &t, e)) return {model::Status::Error, "mistral5: " + e};
    token = t;
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (row0 < 0 || n < 1 || row0 + n > head_rows_)
        return {model::Status::Error, "mistral5: the session keeps the last window's logits only"};
    if (batch_logits_stale()) return {model::Status::Error, "mistral5: batch logits were overwritten by a later batch round"};
    if (std::string e; !ensure_exact_logits(e)) return {model::Status::Error, "mistral5: " + e};
    float* d_out = lp_ + bk::row_logprobs_scratch_floats(n, g_.n_vocab);
    const core::HeadRows h{active_logits(), stream_, d_hist_, history_len_};
    if (draws_.logprobs(h, row0, n, picks, top, lp_, d_out, pick_ + w_.R, out) != core::HeadDraws::Logprobs::ok)
        return {model::Status::Error, "mistral5: the log probabilities failed"};
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "mistral5: no logits for that row"};
    if (batch_logits_stale()) return {model::Status::Error, "mistral5: batch logits were overwritten by a later batch round"};
    if (std::string e; !ensure_exact_logits(e)) return {model::Status::Error, "mistral5: " + e};
    if (core::device_copy(out, active_logits() + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "mistral5: copying the logits failed"};
    return {};
}

model::Result Session::set_history(const int32_t* tokens, int64_t n) {
    hist_.assign(tokens, tokens + n);
    return {};
}

std::string Session::info_words() const {
    if (m_.tp2()) return m_.tp_experts()->info_words(m_.kv_fmt() == KvFmt::Fp8 ? "kv=fp8" : "kv=int8");
    const std::vector<core::ExpertTier*> ts = tiers_of(m_);
    return core::tier_info_words(ts, m_.kv_fmt() == KvFmt::Fp8 ? "kv=fp8" : "kv=int8") +
           (!m_.split() && can_resize() ? " vram_elastic=1" : "");
}

Session::ExpertCounts Session::expert_counts() const {
    if (m_.tp2()) {
        const TpExpertStore* t = m_.tp_experts();
        return {t->hits(), t->lookups(), t->offloaded(), 0};
    }
    const std::vector<core::ExpertTier*> ts = tiers_of(m_);
    ExpertCounts n = core::tier_counts(ts);
    for (int c = 0; c < m_.cards(); ++c) {
        const core::ExpertTier* t = m_.tier(c);
        const TierExperts* ex = m_.experts(c);
        if (t && ex) n.hits += ex->copy_hits();
    }
    return n;
}

std::vector<Session::CardExperts> Session::experts_by_card() const {
    if (m_.tp2()) return m_.tp_experts()->experts_by_card();
    const std::vector<core::ExpertTier*> ts = tiers_of(m_);
    auto cards = core::tier_cards(ts);
    if (cards.size() == ts.size()) {
        for (size_t c = 0; c < ts.size(); ++c) {
            if (!ts[c]) continue;
            if (TierExperts* ex = m_.experts((int) c)) ex->report_copies(cards[c].slots, cards[c].bytes);
        }
    }
    return cards;
}

bool Session::can_resize() const {
    const auto* t = m_.tier();
    return m_.slots() == 1 && t && t->partial_lend() && !t->frozen();
}

// Between requests: finish any staging loan, settle pending promotions and refresh the tables used by the graphs.
bool Session::sync_experts(std::string& err) {
    if (m_.tp2()) {
        if (cudaStreamSynchronize(stream_) == cudaSuccess && prompt_end(err) && m_.experts()->prompt_begin(stream_, err) &&
            cudaStreamSynchronize(stream_) == cudaSuccess)
            return true;
        if (err.empty()) err = "the session stream failed";
        return false;
    }
    for (int c = 0; c < m_.cards(); ++c) {
        const core::OnDevice on(m_.card_device(c));
        const cudaStream_t st = stream_of(c);
        if (cudaStreamSynchronize(st) != cudaSuccess || !prompt_end(err) ||
            !m_.experts(c)->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) {
            if (err.empty()) err = "the session stream failed";
            return false;
        }
    }
    return true;
}

model::Result Session::set_vram_reserve(int64_t mib, int64_t& expert_slots) {
    if (m_.split())
        return {model::Status::NotImplemented, "mistral5: per-card VRAM reserve is not implemented for gpu-mode split"};
    if (!can_resize())
        return {model::Status::NotImplemented, "mistral5: VRAM needs one slot and a segmented, unfrozen expert cache"};
    auto* t = m_.tier();
    const int64_t before = (int64_t) (t->free_floor() >> 20);
    const int64_t target = mib < 0 ? m_.reserve_mib() : mib;
    std::string err;
    if (!sync_experts(err)) return {model::Status::Error, "mistral5: " + err};
    const int64_t positions = backed_;
    if (target > before) {
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess)
            return {model::Status::Error, "mistral5: cannot query free VRAM"};
        if ((uint64_t) target > (total_b >> 20))
            return {model::Status::Refused, "mistral5: reserve exceeds the card's capacity"};
        // Back this slot before lending. A longer turn must not have to allocate pages from the external grant.
        if (target > m_.reserve_mib() && !m_.vram_loan()) {
            if (auto r = ensured(m_.context()); !r.ok()) return r;
        }
    }
    t->settle();
    t->set_free_floor(target);
    const bool refused = target > before && !t->lend(0);
    if (refused) {
        t->set_free_floor(before);
        if (backed_ > positions) kv_trim(positions);
    }
    if (refused || target < before || (target == before && !m_.vram_loan())) {
        if (!t->reclaim(err, true)) {
            t->set_free_floor(before);
            std::string sync_err;
            if (!sync_experts(sync_err)) err += " (" + sync_err + ")";
            return {model::Status::Error, "mistral5: " + err};
        }
        if (!m_.vram_loan() && !t->grow(/*live_fit=*/true)) {
            t->set_free_floor(before);
            std::string grow_err = "failed to restore the VRAM expert tier copies";
            std::string sync_err;
            if (!sync_experts(sync_err)) grow_err += " (" + sync_err + ")";
            return {model::Status::Error, "mistral5: " + grow_err};
        }
    }
    if (!sync_experts(err)) return {model::Status::Error, "mistral5: " + err};
    expert_slots = t->gpu_slots();
    if (refused) return {model::Status::Refused, "mistral5: reserve exceeds the lendable expert cache"};
    return {};
}

bool Session::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    if (m_.tp2()) return false;   // the tensor pair's store keeps no per-card home map
    const std::vector<core::ExpertTier*> ts = tiers_of(m_);
    for (int c = 0; c < cards(); ++c) if (m_.experts(c)) m_.experts(c)->note_routes();
    if (!m_.split() || !m_.mtp()) return core::tier_map(ts, total, homes, routed);
    // Card 0's tier holds its block MoE layers and then the MTP layer, but the map lists every block layer of
    // every card first and the MTP layer last (core/expert_map.hpp). Move card 0's MTP pairs to the end.
    std::vector<uint8_t> pair_home, mtp_home;
    std::vector<uint32_t> lookups, mtp_look;
    bool any = false;
    const size_t per = (size_t) std::max(g_.n_expert, 0);
    for (size_t ci = 0; ci < ts.size(); ++ci) {
        core::ExpertTier* t = ts[ci];
        if (!t) continue;
        std::vector<uint8_t> ch;
        std::vector<uint32_t> cl;
        t->expert_pairs(ch, cl);
        if (ci == 0 && per > 0) {
            const size_t at = (size_t) std::max(m_.tier_block_layers(0), 0) * per;
            if (at + per <= ch.size()) {
                mtp_home.assign(ch.begin() + (ptrdiff_t) at, ch.begin() + (ptrdiff_t) (at + per));
                if (cl.size() == ch.size()) mtp_look.assign(cl.begin() + (ptrdiff_t) at, cl.begin() + (ptrdiff_t) (at + per));
                ch.erase(ch.begin() + (ptrdiff_t) at, ch.begin() + (ptrdiff_t) (at + per));
                if (cl.size() == ch.size() + per) cl.erase(cl.begin() + (ptrdiff_t) at, cl.begin() + (ptrdiff_t) (at + per));
            }
        }
        pair_home.insert(pair_home.end(), ch.begin(), ch.end());
        lookups.insert(lookups.end(), cl.begin(), cl.end());
        any = true;
    }
    pair_home.insert(pair_home.end(), mtp_home.begin(), mtp_home.end());
    lookups.insert(lookups.end(), mtp_look.begin(), mtp_look.end());
    total = (int64_t) pair_home.size();
    core::expert_map_build(pair_home, lookups, homes, routed);
    return any;
}

// The share of the routed experts no card holds (tensor and split modes; the start's window policy). One card and peer report none.
double Session::off_card_expert_share() const {
    const int64_t total = (int64_t) m_.pack().experts.size() * (int64_t) g_.n_expert;
    if (total <= 0) return 0.0;
    if (m_.tp2()) {
        const TpExpertStore* t = m_.tp_experts();
        return t ? off_card_share(total, t->gpu_slots()) : 0.0;
    }
    if (!m_.split()) return 0.0;
    return off_card_share(total, tiers_of(m_));
}

// SLEEP: the card's expert copies go back to the driver (every expert is in RAM); WAKE takes them again, refilled with the
// ones it held.
model::Result Session::set_low_memory(bool low, int64_t& expert_slots) {
    if (m_.tp2()) return set_low_memory_tp2(low, expert_slots);
    std::string e;
    if (!m_.split()) {
        core::ExpertTier* t = m_.tier();
        TierExperts* ex = m_.experts(0);
        if (!low) ex->set_parked(false);
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
        if (!prompt_end(e)) return {model::Status::Error, "mistral5: " + e};
        if (!ex->prompt_begin(stream_, e) || cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "mistral5: " + e};
        if (low) {
            t->lend_all();
        } else {
            if (!t->reclaim(e, true)) return {model::Status::Error, "mistral5: " + e};
            if (!m_.vram_loan(0) && !t->grow(/*live_fit=*/true))
                return {model::Status::Error, "mistral5: failed to restore the VRAM expert tier copies"};
        }
        if (!ex->prompt_begin(stream_, e) || cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "mistral5: " + e};
        if (low) ex->set_parked(true);
        expert_slots = t->gpu_slots();
        return {};
    }
    if (!prompt_end(e)) return {model::Status::Error, "mistral5: " + e};
    expert_slots = 0;
    for (int c = 0; c < m_.cards(); ++c) {
        const core::OnDevice on(m_.card_device(c));
        const cudaStream_t st = stream_of(c);
        core::ExpertTier* t = m_.tier(c);
        TierExperts* ex = m_.experts(c);
        if (!t || !ex) continue;
        if (!low) ex->set_parked(false);
        if (cudaStreamSynchronize(st) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
        if (!ex->prompt_begin(st, e) || cudaStreamSynchronize(st) != cudaSuccess)
            return {model::Status::Error, "mistral5: " + e};
        if (low) {
            t->lend_all();
        } else {
            if (!t->reclaim(e, true)) return {model::Status::Error, "mistral5: " + e};
            if (!m_.vram_loan(c) && !t->grow(/*live_fit=*/true))
                return {model::Status::Error, "mistral5: failed to restore the VRAM expert tier copies"};
        }
        if (!ex->prompt_begin(st, e) || cudaStreamSynchronize(st) != cudaSuccess)
            return {model::Status::Error, "mistral5: " + e};
        if (low) ex->set_parked(true);
        expert_slots += t->gpu_slots();
    }
    return {};
}

}  // namespace basalt::models::mistral5
