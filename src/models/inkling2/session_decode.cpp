// src/models/inkling2/session_decode.cpp - a session's decode windows, the batch driver's hooks, sampling and the drafter's calls.
#include "models/inkling2/session_internal.hpp"

namespace basalt::models::inkling2 {

model::Result Session::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens < 1) return {model::Status::Error, "inkling2: an empty window"};
    if (stale_ && r.pos > 0) return stale();
    if (m_.wedged()) return wedged();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "inkling2: the window runs past the context"};
    const std::lock_guard<std::recursive_mutex> place(m_.placement_mu());
    std::string err;
    const int64_t loaned_before = m_.loaned();
    if (heat_tally_) settle_window(r.pos);
    if (r.pos == 0 && !restart_positions(r.n_tokens, 0)) return wedged();
    if (!ensure_positions(r.pos + r.n_tokens, err)) return grow_failed(err);
    if (heat_tally_) {   // the placement changes due at this position, before any row at or past it runs
        // a request whose part was read in windows (a short one) never went through prefill_chunk, so its start is
        // here: no rebalance scheduled yet, or one past a rewind
        if (rebalances() && (next_rebalance_ < 0 || next_rebalance_ > r.pos + kRebalanceRows)) rebalance_copies(r.pos, true);
        else if (rebalances() && r.pos >= next_rebalance_) rebalance_copies(r.pos, false);
        if (m_.loan_pending() && r.pos >= m_.loan_publish_at() && !publish_loan(r.pos)) return wedged();
        if (m_.wedged()) return wedged();
    }
    if (!admit(err)) return {model::Status::Error, "inkling2: " + err};
    const Admitted held{*this};
    hist_.resize((size_t) r.pos);
    if (r.pos == 0) stale_ = true;
    capture_ms_ = 0.0;
    for (int t0 = 0; t0 < r.n_tokens; t0 += kWindowRows) {
        const int n = std::min(kWindowRows, r.n_tokens - t0);
        const bool last = t0 + n == r.n_tokens;
        const bool want = r.row_tokens || (last && (r.next_token || r.logits));
        const int head = !want ? 0 : r.row_tokens ? n : 1;
        if (t0 > 0) fold_rows(win_rows_);   // a window wider than one call: the rows before its last call are prompt rows
        if (!forward(r.tokens + t0, nullptr, n, r.pos + t0, head, err)) {
            if (!m_.wedged() && m_.loaned() != loaned_before) {
                m_.wedge();
                basalt::log::error("basalt inkling2", "a window failed after publishing prompt loan copies; restart the engine");
            }
            return {model::Status::Error, "inkling2: " + err};
        }
        if (heat_tally_) {
            win_pos_ = r.pos;
            win_off_ = t0;
            win_rows_ = n;
        }
        lookups_ += (int64_t) n * g_.n_used * (int64_t) g_.visits.size();
        for (int i = 0; i < n; ++i) hist_.push_back(r.tokens[t0 + i]);
        head_rows_ = head;
        logits_ = head > 0 ? blog_ : nullptr;
        if (head > 0) logits_gen_ = ++sh_->logits_gen;
        if (!want) continue;
        if (!pick(r, r.row_tokens ? t0 : 0, head, err)) return {model::Status::Error, "inkling2: " + err};
        if (r.row_tokens)
            for (int i = 0; i < n; ++i) r.row_tokens[t0 + i] = picks_[(size_t) i];
        if (last && r.next_token) *r.next_token = picks_[(size_t) head - 1];
        if (last && r.logits)
            cudaMemcpyAsync(r.logits, logits_ + (size_t) (head - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost, stream_);
    }
    if (const model::Result done = end_call("the window failed"); !done.ok()) return done;
    stale_ = false;
    if (heat_tally_ && !m_.submit_loan(r.pos + kLoanLagRows)) return wedged();
    return {};
}

// The rows the last window keeps rank the copies; rejected drafts never count, so the ranking follows the token stream.
model::Result Session::decode_kept(model::ModelSession* const* sessions, const int* kept, int n) {
    for (int i = 0; i < n; ++i) {
        Session& s = *static_cast<Session*>(sessions[i]);
        if (s.win_rows_ > 0) s.fold_rows(std::clamp(kept[i] - s.win_off_, 0, s.win_rows_));
        for (const BatchSeg& b : batch_segs_)   // a batch's: on this session, its leader
            if (b.s == &s) fold_rows(std::clamp(kept[i], 0, b.rows), nullptr, b.row0);
    }
    batch_segs_.clear();
    // Several sessions (one alone rebalances in its windows): the copies follow the slots' lookups too, between windows,
    // after each kRebalanceRows a slot of kept rows. A request's first grows rank by the rows before it, which may be
    // another conversation's; what that ranking sent back returns once the slots' own rows route to it.
    if (heat_tally_ && !rebalances() && m_.copies() && !m_.lent() && m_.promoted() > 0 && m_.promoted() < m_.spill().spilled) {
        for (int i = 0; i < n; ++i) sh_->kept_since_rebalance += std::max(0, kept[i]);
        if (sh_->kept_since_rebalance >= kRebalanceRows * n) {
            sh_->kept_since_rebalance = 0;
            const std::lock_guard<std::recursive_mutex> place(m_.placement_mu());
            if (!feed_heat()) return wedged();
            const int64_t held = m_.card_copies();
            if (const int swaps = m_.rebalance(kRebalanceSwaps); swaps > 0 || m_.wedged())
                m_.log_copy_change(("rebalance between windows (" + std::to_string(swaps) + " swaps)").c_str(), held, 0, true);
            if (m_.wedged()) return wedged();
        }
    }
    return {};
}

// A window never crosses a position where the placement changes (a rebalance, the loan's publication, a cache grow that
// can send copies back), so every row runs under the placement its position fixes, whatever the windows' widths.
int Session::window_limit(int64_t pos) const {
    if (!heat_tally_ || sh_.use_count() > 1) return 0;
    int64_t room = INT64_MAX;
    const auto bound = [&](int64_t at) {
        if (at > pos) room = std::min(room, at - pos);
    };
    if (rebalances() && next_rebalance_ >= 0) bound(next_rebalance_after(pos));
    if (m_.loan_pending()) bound(m_.loan_publish_at());
    if (m_.promoted() > 0 && backed_ < m_.context())
        bound(backed_ > pos ? backed_ : (pos / kv_step() + 1) * kv_step());
    return room == INT64_MAX ? 0 : (int) std::min<int64_t>(room, kWindowRows);
}

bool Session::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    if (stale_) {
        err = stale().message;
        return false;
    }
    return ensure_positions(r.pos + r.n_tokens, err);
}

bool Session::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) {
    if (!admit(err)) return false;
    Admitted held{*this};   // passed to the driver (batch_end) once the stage succeeds
    if (!drop_stale_read_ahead(err)) return false;
    const bk::WindowSegs wsegs = v.w.device_segs();
    int max_seg_rows = 1;
    for (int i = 0; i < wsegs.n; ++i) max_seg_rows = std::max(max_seg_rows, wsegs.row0[i + 1] - wsegs.row0[i]);
    key.push_back((uint64_t) stage(v.w.tokens.data(), nullptr, v.w.rows, 0, v.w.positions.data(), &wsegs));
    const int m_rows = max_seg_rows * (kHeads / kKvHeads);
    key.push_back((uint64_t) (m_rows > 16 ? (m_rows + 31) / 32 : 0));
    key.push_back(cpu_ = cpu_layers());
    if (cpu_) sh_->cpu->wake();
    if (!check(err)) return false;
    ++sh_->logits_gen;
    tally_dirty_ = true;
    held.passed = true;
    return true;
}

bool Session::batch_end(std::optional<cudaError_t> synced) {
    if (synced) return complete(*synced);
    release();
    return false;
}

bool Session::batch_forward(const model::BatchView& v, std::string&) {
    view_ = &v;
    body(v.w.rows, v.w.rows, full_keys_of(v.w.max_pos, v.w.rows));
    view_ = nullptr;
    return true;
}

void Session::batch_take(const model::BatchView& v, int i) {
    const model::DecodeRequest& r = v.reqs[i];
    const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
    const int h = v.head[i];
    const int64_t V = g_.n_vocab;
    hist_.resize((size_t) r.pos);
    hist_.insert(hist_.end(), r.tokens, r.tokens + r.n_tokens);
    dspark_.note(r.pos, r.n_tokens);   // DSPARK HOOK
    lookups_ += (int64_t) r.n_tokens * g_.n_used * (int64_t) g_.visits.size();
    if (heat_tally_) {   // this session's rows of the batch, in its leader's routed ids, wait for decode_kept
        Session& lead = *static_cast<Session*>(v.ss[0]);
        if (i == 0) lead.batch_segs_.clear();
        lead.batch_segs_.push_back({this, sg.row0, sg.rows});
    }
    head_rows_ = h;
    if (h == 0) { logits_ = nullptr; return; }
    logits_ = blog_ + (size_t) (sg.row0 + sg.rows - h) * V;
    logits_gen_ = sh_->logits_gen;
    if (r.logits) cudaMemcpyAsync(r.logits, logits_ + (size_t) (h - 1) * V, (size_t) V * 4, cudaMemcpyDeviceToHost, v.stream);
}

// A batch window whose every request draws greedily with no logit bias and no penalty: the leader draws every row of
// the window in one launch (a row's pick reads its own logits only, so each segment's picks are its own draw's) and
// each session takes its head rows' picks; else each session draws its own.
bool Session::greedy_window(const model::BatchView& v) {
    for (int i = 0; i < v.n; ++i) {
        const model::DecodeRequest& r = v.reqs[i];
        if (static_cast<const Session*>(v.ss[i])->bias_on_) return false;
        if (!r.sampling) continue;
        if (!r.sampling->greedy && r.sampling->temperature > 0.f) return false;
        if (r.sampling->penalty_last_n > 0 && r.history != nullptr && r.history_len > 0) return false;
    }
    return true;
}

const int32_t* Session::batch_draw(const model::BatchView& v, int i, std::string& err) {
    if (!greedy_window(v)) return draw(v.reqs[i], 0, v.head[i], err, v.stream);
    if (!draw_setup(v.reqs[i], 0, v.head[i], err, v.stream)) return nullptr;
    Session& lead = *static_cast<Session*>(v.ss[0]);
    if (i == 0) {
        bk::SamplerParams gp;
        gp.greedy = true;
        gp.temperature = 0.f;
        bk::sample_tokens(blog_, v.w.rows, g_.n_vocab, nullptr, 0, gp, pick_all_, v.stream);
        if (cudaMemcpyAsync(pick_all_h_, pick_all_, (size_t) v.w.rows * 4, cudaMemcpyDeviceToHost, v.stream) != cudaSuccess) {
            err = "the pick failed";
            return nullptr;
        }
    }
    const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
    return lead.pick_all_h_ + (sg.row0 + sg.rows - v.head[i]);
}

// a draw of one row again, with optional allow mask and/or bias override
model::Result Session::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    std::string e;
    if (!logits_ || logits_gen_ != sh_->logits_gen || row < 0 || row >= head_rows_) return {model::Status::Error, "inkling2: the row is not in the last window"};
    if (allow_mask && !device_mask(d_mask_, allow_mask, e)) return {model::Status::Error, "inkling2: " + e};
    if (bias && !device_bias(d_resample_bias_, bias, e)) return {model::Status::Error, "inkling2: " + e};
    bk::SamplerParams sp = sampling_;
    sp.logit_bias = bias ? d_resample_bias_ : (bias_on_ ? d_bias_ : nullptr);
    sp.allow_mask = allow_mask ? d_mask_ : nullptr;
    sp.counter += (uint64_t) row;
    bk::sample_tokens(logits_ + (size_t) row * g_.n_vocab, 1, g_.n_vocab,
                      history_len_ > 0 ? d_hist_ + (size_t) row * history_len_ : nullptr, history_len_, sp, pick_ + 24, stream_);
    int32_t t = 0;
    if (cudaMemcpyAsync(&t, pick_ + 24, 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess || cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "inkling2: the masked draw failed"};
    token = t;
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (!logits_ || logits_gen_ != sh_->logits_gen || row0 < 0 || n < 1 || row0 + n > head_rows_) return {model::Status::Error, "inkling2: the session keeps the last window's logits only"};
    float* d_out = lp_ + bk::row_logprobs_scratch_floats(n, g_.n_vocab);
    int32_t* d_pick = pick_ + 16;
    cudaMemcpyAsync(d_pick, picks, (size_t) n * 4, cudaMemcpyHostToDevice, stream_);
    bk::row_logprobs(logits_ + (size_t) row0 * g_.n_vocab, n, g_.n_vocab, d_pick, top, d_out, lp_, stream_);
    if (cudaMemcpyAsync(out, d_out, (size_t) n * bk::kLogprobStride * 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "inkling2: the log probabilities failed"};
    return {};
}

// SLEEP / WAKE: the card's copies of the RAM experts go back to RAM (decode reads them there) and return at the wake; the
// driver moves the rest. A model that kept every expert on the card has nothing to lend: ok, no slots, SLEEP goes on.
model::Result Session::set_low_memory(bool low, int64_t& expert_slots) {
    if (m_.wedged()) return wedged();
    if (!m_.copies()) return {};
    const std::lock_guard<std::recursive_mutex> place(m_.placement_mu());
    if (cudaStreamSynchronize(stream_) != cudaSuccess || !feed_heat()) return wedged();
    if (low && !recall_loan(-1)) return wedged();
    if (!m_.lend(low))
        return {model::Status::Error, low ? "inkling2: the expert copies could not go back to RAM"
                                          : "inkling2: the expert copies could not come back to the card"};
    expert_slots = expert_pairs() - m_.spill().spilled + m_.promoted();
    return {};
}

// VRAM: the copies resize to leave `mib` free (< 0: the start's --vram-reserve-mib). A card that holds every expert has
// no copies to resize: refused unless it already leaves that much.
model::Result Session::set_vram_reserve(int64_t mib, int64_t& expert_slots) {
    if (m_.wedged()) return wedged();
    const std::lock_guard<std::recursive_mutex> place(m_.placement_mu());
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "inkling2: the session stream failed before resizing VRAM"};
    if (!feed_heat()) return wedged();
    const bool fits = m_.resize_reserve((uint64_t) (mib < 0 ? std::max(m_.flags().vram_reserve_mib, 0) : mib) << 20);
    expert_slots = m_.copies() ? expert_pairs() - m_.spill().spilled + m_.promoted() : -1;
    if (!fits) return {model::Status::Error, "inkling2: the card cannot leave " + std::to_string(mib) + " MiB free: the experts it holds are not copies, or the copies could not go back"};
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    if (!logits_ || logits_gen_ != sh_->logits_gen || row < 0 || row >= head_rows_) return {model::Status::Error, "inkling2: no logits for that row"};
    if (basalt::core::device_copy(out, logits_ + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "inkling2: copying the logits failed"};
    return {};
}

model::Result Session::set_history(const int32_t* tokens, int64_t n) {
    hist_.assign(tokens, tokens + n);
    return {};
}

model::Result Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    if (m_.wedged()) return wedged();
    DsDrawMeta dm{};
    if (has_sampling_ && !sampling_.greedy && sampling_.temperature > 0.0f && sampling_.draw_drafts) {
        dm.anchor = anchor;
        dm.pos = (int32_t) pos;
        dm.top_k = sampling_.top_k;
        dm.min_keep = sampling_.min_keep;
        dm.temperature = sampling_.temperature;
        dm.top_p = sampling_.top_p;
        dm.min_p = sampling_.min_p;
        dm.seed = sampling_.seed;
    }
    return dspark_.draft_begin(anchor, pos, n, stream_, dm.temperature > 0.0f ? &dm : nullptr);
}

model::Result Session::draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                          int count) {
    if (m_.wedged()) return wedged();
    if (!sh_->ds_batch || !sh_->ds_batch->on() || count <= 1)
        return ModelSession::draft_batch(peers, anchors, pos, n, count);
    if (count > bk::kWindowSegsMax) {
        for (int i = 0; i < count; ++i) {
            Session* s = dynamic_cast<Session*>(peers[i]);
            if (!s || s->sh_ != sh_) return ModelSession::draft_batch(peers, anchors, pos, n, count);
        }
        for (int i = 0; i < count; ++i) {
            Session* s = static_cast<Session*>(peers[i]);
            if (model::Result r = s->dspark_.draft_begin(anchors[i], pos[i], n[i], stream_); !r.ok()) return r;
        }
        return {};
    }
    DsparkHook* hooks[bk::kWindowSegsMax] = {};
    for (int i = 0; i < count; ++i) {
        Session* s = dynamic_cast<Session*>(peers[i]);
        if (!s || s->sh_ != sh_) return ModelSession::draft_batch(peers, anchors, pos, n, count);
        hooks[i] = &s->dspark_;
    }
    return sh_->ds_batch->draft(hooks, anchors, pos, n, count, stream_);
}

model::Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) {
    if (m_.wedged()) return wedged();
    return dspark_.draft_end(ids, conf, max_n, n, need, stream_);
}

// ---- conversations: the full-attention visits' cells by position (save_cells / restore_cells), the window rings and
// the convolutions' rings by checkpoint (running_state). A window ring holds its window (or the context) and
// kWindowRows positions past it, and a convolution ring kConvRing, so a checkpoint at `pos` is intact while the
// session has not run more than kWindowRows rows past it.
size_t Session::visit_row_bytes(bool ring) const {
    return (size_t) kv_cache_row_bytes(m_.cache_fp8() || (m_.cache_nvfp4() && ring), m_.cache_int8(),
                                       m_.cache_nvfp4() && !ring);
}

bool Session::device_bias(float*& dev, const float* host, std::string& err) {
    const size_t bytes = (size_t) g_.n_vocab * sizeof(float);
    if (dev == nullptr) {
        bool ok = true;
        dev = (float*) alloc(bytes, ok);
        if (!ok) {
            cudaGetLastError();
            err = "out of device memory for a logit bias";
            return false;
        }
    }
    if (cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
        err = "the logit bias upload failed";
        return false;
    }
    return true;
}

bool Session::device_mask(uint32_t*& dev, const uint32_t* host, std::string& err) {
    const size_t bytes = (((size_t) g_.n_vocab + 31u) / 32u) * sizeof(uint32_t);
    if (dev == nullptr) {
        bool ok = true;
        dev = (uint32_t*) alloc(bytes, ok);
        if (!ok) {
            cudaGetLastError();
            err = "out of device memory for a grammar mask";
            return false;
        }
    }
    if (cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
        err = "the grammar mask upload failed";
        return false;
    }
    return true;
}

// The draws of the `rows` rows of logits_, synced, into picks_.
bool Session::pick(const model::DecodeRequest& r, int t0, int rows, std::string& err) {
    const int32_t* p = draw(r, t0, rows, err, stream_);
    if (p == nullptr) return false;
    if (core::window_sync::host_sync(stream_) != cudaSuccess) {
        err = "the pick failed";
        return false;
    }
    picks_.assign(p, p + rows);
    return true;
}

// The draws of the `rows` rows of logits_, queued on `st`; the host array they land in, read once `st` has run.
const int32_t* Session::draw(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t st) {
    if (!draw_setup(r, t0, rows, err, st)) return nullptr;
    bk::sample_tokens(logits_, rows, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sampling_, pick_, st);
    if (cudaMemcpyAsync(pick_h_, pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        err = "the pick failed";
        return nullptr;
    }
    return pick_h_;
}

// The sampler's parameters and the penalties' history of the `rows` rows from row t0 of the request's window (the
// history queued on `st`), as the session's later draws of those rows read them.
bool Session::draw_setup(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t st) {
    bk::SamplerParams sp;
    if (r.sampling) sp = *r.sampling;
    else sp.greedy = true;
    if (!r.sampling) sp.temperature = 0.f;
    sp.counter += (uint64_t) t0;
    sp.logit_bias = bias_on_ ? d_bias_ : nullptr;
    const int hist_len = r.history != nullptr ? r.history_len : 0;
    history_len_ = 0;
    if (hist_len > 0) {   // the penalties' history of each row of the window
        const size_t n = (size_t) std::max(kWindowRows, rows) * (size_t) hist_len;
        if (d_hist_len_ < n) {
            const core::OnDevice on_main(m_.device());
            int32_t* fresh = nullptr;
            if (cudaMalloc(&fresh, n * sizeof(int32_t)) != cudaSuccess) {
                cudaGetLastError();
                err = "out of device memory for the sampling history";
                return false;
            }
            if (d_hist_) {
                (void) core::window_sync::host_sync(st);
                cudaFree(d_hist_);
            }
            d_hist_ = fresh;
            d_hist_len_ = n;
        }
        if (cudaMemcpyAsync(d_hist_, r.history + (size_t) t0 * hist_len, (size_t) rows * hist_len * 4,
                            cudaMemcpyHostToDevice, st) != cudaSuccess) {
            err = "the sampling history upload failed";
            return false;
        }
        history_len_ = hist_len;
    }
    sampling_ = sp;
    has_sampling_ = true;
    const int drawn_n = (r.drawn_drafts && t0 == 0 && rows > 1 && !sp.greedy && sp.temperature > 0.0f && sp.draw_drafts)
                            ? dspark_.drawn_prefix(r.tokens + 1, rows - 1)
                            : 0;
    if (drawn_n > 0) {
        sampling_.drafts = dspark_.ids_dev();
        sampling_.q_ids = dspark_.q_ids_dev();
        sampling_.q_p = dspark_.q_p_dev();
        sampling_.q_n = kDsQMax;
        sampling_.n_drawn = drawn_n;
    }
    return true;
}

}  // namespace basalt::models::inkling2
