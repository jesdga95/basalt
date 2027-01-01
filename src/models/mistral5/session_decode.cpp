// src/models/mistral5/session_decode.cpp - a Mistral 5 session's decode windows, the sampling calls on a window's rows, the
// experts' reports and SLEEP.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/tier_reports.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/residency.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

void Session::between_requests() {
    if (!m_.tp2() && m_.experts()) m_.experts()->new_request();
}

void Session::end_prompt() {
    ds_.cached_anchor.clear();
    if (m_.tp2() || !m_.experts()) return;
    if (m_.slots() == 1) m_.experts()->new_request();
    else m_.experts()->rearm_copies();
}

model::Result Session::decode_window(const model::DecodeRequest& original) {
    auto r = original;
    // A single attempt may use the previous chain, and only at the same
    // settled state. An intervening settle, trim or restore invalidates it.
    const bool cached = !m_.tp2() && ds_.cached_anchor.matches(r.pos, r.tokens, r.n_tokens) &&
                        win_rows_ == 0 && win_pos_ == r.pos && mtp_next_ == r.pos - 1;
    ds_.cached_anchor.clear();
    ds_.probe = !m_.tp2() && r.probe_first_draft;   // every window, including reads, replaces a skipped launch's permission
    const int offered = std::exchange(ds_.offered, 0);
    ds_.collect = ds_.probe && r.sampling && proposal::eligible(*r.sampling) && !r.history && !r.history_len &&
                  !draws_.bias_on() && m_.slots() == 1 && !m_.batch_rows() && m_.mtp() && m_.draft_map() &&
                  !m_.experts()->peer() && g_.n_embd == 3072 && g_.n_vocab == 262144 && g_.n_latent == 768 &&
                  g_.n_used == 10 && g_.n_expert == 512 && g_.n_moe == 28;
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
    // Only the just-completed solo draft may supply scores. Validate its entire requested prefix first.
    // All lists are consumed on the host before reusing that pinned tail for the tiny proposal upload.
    int32_t tokens[1 + proposal::kDepth];
    bk::SamplerParams corrected;
    if (cached && ds_.collect && r.proposal_rows && r.tree_accepted && r.drawn_drafts && r.row_tokens &&
        !r.next_token && !r.logits && r.n_tokens > 1 && r.n_tokens <= w_.R && r.n_tokens - 1 <= offered &&
        std::equal(r.tokens + 1, r.tokens + r.n_tokens, ds_.io_h + Drafts::kPicks)) {
        const auto* lists = reinterpret_cast<const bk::MxScreenRows*>(ds_.io_h + Drafts::kLists);
        proposal::Table q{};
        const int depth = proposal::plan(lists, r.tokens + 1, r.n_tokens - 1, *r.sampling, q);
        if (depth) {
            auto* host = ds_.io_h + Drafts::kLists;
            auto* device = reinterpret_cast<proposal::Table*>(ds_.io + Drafts::kLists);
            std::memcpy(host, &q, sizeof(q));
            if (cudaMemcpyAsync(device, host, sizeof(q), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
                return {model::Status::Error, "mistral5: staging the proposal failed"};
            corrected = *r.sampling;
            corrected.drafts = device->draft;
            corrected.q_ids = device->ids[0];
            corrected.q_p = device->prob[0];
            corrected.q_n = proposal::kChoices;
            corrected.n_drawn = depth;
            tokens[0] = r.tokens[0];
            std::copy_n(q.draft, depth, tokens + 1);
            r.sampling = &corrected;
            r.tokens = tokens;
            r.n_tokens = depth + 1;
        }
    }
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
        // Plain greedy and narrow top_k picks use the same two stages. A solo min_p list
        // also needs an exact band below the best, selected after the tensor-pair path.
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
        int vhead = 0;
        if (m_.vproxy() && bk::mx_vhead_supported(g_.n_embd, g_.n_vocab, head)) {
            if (vhead_safe) vhead = 1;
            else if (to_depth) vhead = min_p_vhead(r.sampling->min_p);
        }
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
        // Retry overfull or invalid compact rows before any token reaches the caller.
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
    } else if (core::window_sync::host_sync(stream_) != cudaSuccess) {
        return {model::Status::Error, "mistral5: the window failed"};
    } else if (m_.experts()->failed(err)) {   // the window ran on, past an expert it did not get
        return {model::Status::Error, err};
    }
    if (r.sampling == &corrected) {
        int accepted = 0;
        while (accepted + 1 < r.n_tokens && r.row_tokens[accepted] == tokens[accepted + 1]) ++accepted;
        *r.tree_accepted = accepted;
        *r.proposal_rows = r.n_tokens;
        sampling_ = *original.sampling;
    }
    // Settle will still commit the target state and write every other row.
    if (cached) mtp_next_ = r.pos;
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
    const std::string kv = std::string("kv=") + kv_name(m_.kv_fmt());
    if (m_.tp2()) return m_.tp_experts()->info_words(kv.c_str());
    core::ExpertTier* t = m_.tier();
    return core::tier_info_words({&t, 1}, kv) +
           (can_resize() ? " vram_elastic=1" : "");
}

Session::ExpertCounts Session::expert_counts() const {
    if (m_.tp2()) {
        const TpExpertStore* t = m_.tp_experts();
        return {t->hits(), t->lookups(), t->offloaded(), 0};
    }
    const core::ExpertTier* t = m_.tier();
    if (!t) return {};
    return {t->hits() + m_.experts()->routed_hits(), t->lookups(), t->offloaded(), t->file_lookups(), t->peer_lookups()};
}

std::vector<Session::CardExperts> Session::experts_by_card() const {
    if (m_.tp2()) return m_.tp_experts()->experts_by_card();
    core::ExpertTier* const t = m_.tier();
    auto cards = core::tier_cards({&t, 1});
    if (cards.size() == 1)
        m_.experts()->report_copies(cards[0].slots, cards[0].bytes, prompt_ ? prompt_->retained_layers() : nullptr);
    return cards;
}

bool Session::can_resize() const {
    const auto* t = m_.tier();
    return m_.slots() == 1 && t && t->partial_lend() && !t->frozen();
}

// Between requests: finish any staging loan, settle pending promotions and refresh the tables used by the graphs.
bool Session::sync_experts(std::string& err) {
    if (cudaStreamSynchronize(stream_) == cudaSuccess && prompt_end(err) && m_.experts()->prompt_begin(stream_, err) &&
        cudaStreamSynchronize(stream_) == cudaSuccess)
        return true;
    if (err.empty()) err = "the session stream failed";
    return false;
}

model::Result Session::set_vram_reserve(int64_t mib, int64_t& expert_slots) {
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
    core::ExpertTier* const t = m_.tier();
    if (m_.experts()) m_.experts()->note_routes();
    return core::tier_map({&t, 1}, total, homes, routed);
}

// The share of the routed experts no card holds (tensor mode; the start's window policy). One card and peer report none.
double Session::off_card_expert_share() const {
    const TpExpertStore* t = m_.tp2() ? m_.tp_experts() : nullptr;
    const int64_t total = (int64_t) m_.pack().experts.size() * (int64_t) g_.n_expert;
    if (!t || total <= 0) return 0.0;
    return std::clamp((double) (total - t->gpu_slots()) / (double) total, 0.0, 1.0);
}

// SLEEP: the card's expert copies go back to the driver (every expert is in RAM); WAKE takes them again, refilled with the
// ones it held.
model::Result Session::set_low_memory(bool low, int64_t& expert_slots) {
    if (m_.tp2()) return set_low_memory_tp2(low, expert_slots);
    std::string e;
    core::ExpertTier* t = m_.tier();
    if (!low) m_.experts()->set_parked(false);
    if (!sync_experts(e)) return {model::Status::Error, "mistral5: " + e};
    if (low) {
        t->lend_all();
    } else {
        if (!t->reclaim(e, true)) return {model::Status::Error, "mistral5: " + e};
        if (!m_.vram_loan() && !t->grow(/*live_fit=*/true))
            return {model::Status::Error, "mistral5: failed to restore the VRAM expert tier copies"};
    }
    if (!m_.experts()->prompt_begin(stream_, e) || cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "mistral5: " + e};
    if (low) m_.experts()->set_parked(true);
    expert_slots = t->gpu_slots();
    return {};
}

}  // namespace basalt::models::mistral5
