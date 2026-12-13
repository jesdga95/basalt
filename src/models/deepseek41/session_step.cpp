// src/models/deepseek41/session_step.cpp - Session single-token stepping: the Engram rows, head and tail enqueue, graph run, step and rewind.
#include "models/deepseek41/session_internal.hpp"

namespace basalt::models::deepseek41 {

// Asks for the rows of the `n` tokens at window rows from.. (positions pos..) with read `slot` (0: row 0, from
// prepare_row0; 1: the window's others) on the first Engram layer (`first`), whose rows are read soonest, or on the
// others.
void Session::engram_issue(const int32_t* tokens, int n, int64_t pos, int from, int slot, bool first) {
    const EngramInfo& en = m_.pack().engram;
    const size_t cols = (size_t) en.hash.n_cols();
    int32_t prev[8] = {0};
    engram_prev(pos, prev);
    for (size_t k = 0; k < en.layers.size(); ++k) {
        if ((k == efirst_) != first) continue;
        ngram::PleReader::Ticket& t = eread_[k][(size_t) slot];
        finish_read(t);   // a failed window's read lands before its rows are asked for again
        engram_hash(en.hash, (int) k, tokens, n, pos, pos == 0 ? nullptr : prev, eids_.data());
        std::copy(eids_.begin(), eids_.begin() + (ptrdiff_t) (cols * n), erows_.begin());
        t = m_.engram_reader().issue(erows_.data(), cols * n, eraw_[k].data() + (size_t) from * cols * en.row_bytes);
    }
}

// A read whose rows no window takes ends before eraw_ is filled again.
void Session::finish_read(ngram::PleReader::Ticket& t) {
    if (!t.id) return;
    std::string e;
    m_.engram_reader().collect(t, e);
    t = {};
}

// Layer k's Engram rows of the window's `T` rows: both reads landed, dequantized into the mapped rows.
bool Session::engram_rows_of(size_t k, int T, std::string& err) {
    const EngramInfo& en = m_.pack().engram;
    for (ngram::PleReader::Ticket& t : eread_[k]) {
        if (t.id && !m_.engram_reader().collect(t, err)) return false;
        t = {};
    }
    for (int r = 0; r < en.hash.n_cols() * T; ++r)
        engram_row_f32(en.type, en.row_values, eraw_[k].data() + (size_t) r * en.row_bytes, erow_h_[k] + (size_t) r * 256);
    return true;
}

// Their projection by layer il's Engram matrix into `ekv`: the mapped rows `erow` and its scratch `q8`, all on the
// card current (in a batch, resolved from the session that owns this layer's rows).
bool Session::engram_project_of(int il, int T, void* s, float* erow, void* q8, float* ekv) {
    const DevTensor* kvw = m_.tensor(il, "engram_kv.weight");
    if (!kvw) return false;
    const int n_cols = m_.pack().engram.hash.n_cols();
    dense_f32(*kvw, erow, q8, ekv, n_cols * 256, (int) (5 * g_.n_embd), T, s);
    return true;
}

// Row 0 of the window after the drafts is `token` at `pos`: its embedding and its Engram reads are made while the
// drafter runs, for the window that starts there (take_row0).
void Session::prepare_row0(int32_t token, int64_t pos) {
    drop_row0();
    if ((int64_t) hist_.size() < pos) return;
    const size_t n = (size_t) g_.n_embd;
    std::string e;
    if (!m_.embedding_row(token, h_emb4_, e)) return;   // the window reads it again and reports why
    for (int s = 1; s < kHcMult; ++s) std::copy(h_emb4_, h_emb4_ + n, h_emb4_ + (size_t) s * n);
    if (!m_.pack().engram.layers.empty()) {
        engram_issue(&token, 1, pos, 0, 0, true);
        engram_issue(&token, 1, pos, 0, 0, false);
    }
    engram_prev(pos, row0_prev_);
    row0_token_ = token;
    row0_pos_ = pos;
    row0_ = true;
}

// Whether prepare_row0 made row 0 of a window of `token` at `pos`: the same token after the same n-gram tokens.
bool Session::take_row0(int32_t token, int64_t pos) {
    const int np = m_.pack().engram.hash.n_gram - 1;
    int32_t prev[8] = {0};
    engram_prev(pos, prev);
    if (row0_ && token == row0_token_ && pos == row0_pos_ && std::equal(prev, prev + np, row0_prev_)) {
        row0_ = false;
        return true;
    }
    drop_row0();
    return false;
}

void Session::drop_row0() {
    row0_ = false;
    for (auto& reads : eread_) finish_read(reads[0]);
}

// The layer's work up to the router and the expert inputs' copy to the host, optionally behind the previous
// layer's tail. Everything here is capturable: positions are read from device memory.
bool Session::enqueue_head(int il, int64_t pos, int32_t token, void* st, bool with_prev_tail, int T, bool allow_tap) {
    const size_t n = (size_t) g_.n_embd;
    if (with_prev_tail && !enqueue_tail(il - 1, pos, st, T)) return false;
    if (with_prev_tail && engram_ahead(il)) {
        const std::vector<int>& el = m_.pack().engram.layers;
        for (size_t k = 0; k < el.size(); ++k) {
            if (el[k] != il) continue;
            const DevTensor* gw = m_.tensor(il, "engram_gate.weight");
            if (!gw) return fail("layer " + std::to_string(il) + " has no Engram tensors");
            EngramArgs ea;
            ea.n_embd = (int) n;
            engram_apply(ekv_[k], (const float*) gw->ptr, nullptr, T, ea, x_, st);
        }
    }
    if (drafter_ && allow_tap) {
        const int slot = drafter_->feature_slot(il);
        if (slot >= 0) dspark_hc_mean(x_, T, (int) n, dfeat_ + (size_t) slot * n, drafter_->feature_floats(), st);
    }
    const float* pre_prev = il > 0 ? coef_f_[(il - 1) & 1] : nullptr;
    float* coef_f = coef_f_[il & 1];
    HcArgs hca;
    hca.n_embd = (int) n;
    hca.rms_eps = 1e-20f;
    hca.hc_eps = g_.hc_eps;
    hca.sinkhorn_iters = g_.sinkhorn_iters;
    RouterArgs ra;
    ra.n_expert = g_.n_expert;
    ra.n_embd = (int) n;
    ra.k = g_.n_used;
    ra.weight_scale = g_.weight_scale;
    if (lossy_) {   // a decode window with the lossy routing flags: the experts the GPUs hold
        ra.held = lossy_->held_tabs(il);
        ra.prior = lossy_->route_prior();
    }

    // each sublayer's mixes run beside its collapse: only its expansion reads them (captured after the collapse, so a
    // graph launch starts the collapse's branch first)
    DS_CUDA(cudaEventRecord(mix_ev_[0], stream_));
    if (pre_prev) {
        hc_pre_rms_norm(x_, pre_prev, kHcCoef, wf(il, "attn_norm.weight"), T, (int) n, g_.rms_eps, cur_, normed_, st);
    } else {
        // the collapse of layer 0 is stream 0 of each row (kernels: a graph's copy nodes start late)
        for (int t = 0; t < T; ++t) copy_rows(x_ + (size_t) t * kHcMult * n, cur_ + (size_t) t * n, (int) n, st);
        rms_norm(cur_, wf(il, "attn_norm.weight"), T, (int) n, g_.rms_eps, normed_, st);
    }
    DS_CUDA(cudaStreamWaitEvent(mix_st_, mix_ev_[0], 0));
    hc_mixes(x_, wf(il, "hc_attn_fn.weight"), wf(il, "hc_attn_scale.weight"), wf(il, "hc_attn_base.weight"), T, hca,
             hc_ws_, coef_a_, mix_st_);
    DS_CUDA(cudaEventRecord(mix_ev_[1], mix_st_));
    dump("hc_attn_pre", il, pos, cur_, n * sizeof(float));
    if (T == 1 ? !ops_->attention(il, pos, token, normed_, attn_out_, st, err_)
               : !ops_->attention_window(il, T, normed_, attn_out_, st, err_))
        return false;
    dump("attn_out", il, pos, attn_out_, n * sizeof(float));
    DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[1], 0));
    hc_post(attn_out_, x_, coef_a_, kHcCoef, T, (int) n, x2_, st);
    dump("hc_attn_post", il, pos, x2_, 4 * n * sizeof(float));

    // FFN sublayer (the collapse uses the attention sublayer's pre-mix: single-pass mHC); its mixes are read by the
    // next layer, so they join at the end of the head
    DS_CUDA(cudaEventRecord(mix_ev_[2], stream_));
    DS_CUDA(cudaStreamWaitEvent(mix_st_, mix_ev_[2], 0));
    hc_mixes(x2_, wf(il, "hc_ffn_fn.weight"), wf(il, "hc_ffn_scale.weight"), wf(il, "hc_ffn_base.weight"), T, hca,
             hc_ws_, coef_f, mix_st_);
    DS_CUDA(cudaEventRecord(mix_ev_[3], mix_st_));
    hc_pre_rms_norm(x2_, coef_a_, kHcCoef, wf(il, "ffn_norm.weight"), T, (int) n, g_.rms_eps, cur_, normed_, st);
    dump("hc_ffn_pre", il, pos, cur_, n * sizeof(float));
    // the routed experts' rows go out beside the router; the ids follow both
    DS_CUDA(cudaEventRecord(row_ev_[0], stream_));
    DS_CUDA(cudaStreamWaitEvent(row_st_, row_ev_[0], 0));
    ops_->stage_rows(T, normed_, row_st_);
    DS_CUDA(cudaEventRecord(row_ev_[1], row_st_));
    router(normed_, wf(il, "ffn_gate_inp.weight"), wf(il, "exp_probs_b.bias"), T, ra, rlogits_, ids_, rw_, st);
    if (lossy_ && lossy_->route_tail_skip() > 0)
        kernels::route_tail_skip(ids_, rw_, ra.held, T * g_.n_used, g_.n_used, lossy_->route_tail_skip(), g_.n_expert,
                                 lossy_->route_counts(), st);
    dump("ffn_moe_logits", il, pos, rlogits_, (size_t) g_.n_expert * sizeof(float));
    dump("ffn_moe_topk", il, pos, ids_, (size_t) g_.n_used * sizeof(int32_t));
    dump("ffn_moe_weights_scaled", il, pos, rw_, (size_t) g_.n_used * sizeof(float));
    DS_CUDA(cudaStreamWaitEvent(stream_, row_ev_[1], 0));
    ops_->stage_ids(T, ids_, st);
    DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[3], 0));
    // it needs no routing: it runs while the host finds the routed experts' places
    if (!fused_) return true;
    return T == 1 ? ops_->shared_expert(il, normed_, sh_out_, st, err_) : ops_->shared_expert_window(il, T, normed_, sh_out_, st, err_);
}

// Shared expert and its sum with the routed result (unless the head and the experts' call already did both), expansion into
// the next layer's input.
bool Session::enqueue_tail(int il, int64_t pos, void* st, int T) {
    const size_t n = (size_t) g_.n_embd;
    dump("ffn_moe_out", il, pos, moe_out_, n * sizeof(float));
    if (!fused_) {
        if (!ops_->shared_expert(il, normed_, sh_out_, st, err_)) return false;
        dump("ffn_shexp", il, pos, sh_out_, n * sizeof(float));
        add(moe_out_, sh_out_, ffn_sum_, (int) n, st);
    }
    hc_post(ffn_sum_, x2_, coef_f_[il & 1], kHcCoef, T, (int) n, x_, st);
    dump("l_out", il, pos, x_, 4 * n * sizeof(float));
    return true;
}

bool Session::run_head(int il, int64_t pos, int32_t token, bool with_prev_tail, int T) {
    const size_t lossy = lossy_ ? (size_t) g_.n_layers * 2 * kMaxWindow : 0;
    return run_graph(head_g_[lossy + (((size_t) graph_row(T) * g_.n_layers) + il) * 2 + (with_prev_tail ? 1 : 0)],
                     [&]() { return enqueue_head(il, pos, token, stream_, with_prev_tail, T, true); });
}

bool Session::run_loop_head(int p, int il, int64_t pos, int32_t token, bool with_prev_tail, int T, bool allow_tap) {
    const DsLoopAdapter& la = *m_.loop_adapter();
    const size_t np = (size_t) la.passes(), cl = (size_t) la.core_len();
    const size_t lossy = lossy_ ? (size_t) kMaxWindow * np * cl * 2 : 0;
    const size_t idx =
        lossy + ((((size_t) graph_row(T) * np + (size_t) p) * cl + (size_t) (il - la.core_start())) * 2 +
                 (with_prev_tail ? 1 : 0));
    return run_graph(loop_head_g_[idx],
                     [&]() { return enqueue_head(il, pos, token, stream_, with_prev_tail, T, allow_tap); });
}

bool Session::run_loop_tail(int p, int il, int64_t pos, int T) {
    const DsLoopAdapter& la = *m_.loop_adapter();
    const size_t np = (size_t) la.passes(), cl = (size_t) la.core_len();
    const size_t idx = ((size_t) graph_row(T) * np + (size_t) p) * cl + (size_t) (il - la.core_start());
    return run_graph(loop_tail_g_[idx], [&]() { return enqueue_tail(il, pos, stream_, T); });
}

void Session::note_decode_tokens(const int32_t* tokens, int T, int64_t pos) {
    if (!m_.loop_active()) return;
    const int32_t te = m_.loop_adapter()->think_end_id();
    if (te < 0) return;
    if (think_end_pos_ >= 0 && pos <= think_end_pos_) think_end_pos_ = -1;
    if (think_end_pos_ < 0) {
        for (int t = 0; t < T; ++t) {
            if (pos + t >= gen_pos0_ && tokens[t] == te) {
                think_end_pos_ = pos + t;
                break;
            }
        }
    }
}

bool Session::apply_loop_cd_rows(float* x_rows, const float* prev_rows, int T, int64_t pos, cudaStream_t st) {
    const DsLoopAdapter& la = *m_.loop_adapter();
    const size_t n = (size_t) g_.n_embd;
    const auto row_omega = [&](int t) {
        const int64_t p = pos + t;
        const int64_t gen = std::max<int64_t>(0, p - gen_pos0_);
        const bool after_think = think_end_pos_ >= 0 && p >= think_end_pos_;
        return la.effective_cd_omega(gen, after_think);
    };
    const float w0 = row_omega(0);
    bool uniform = true;
    for (int t = 1; t < T; ++t)
        if (row_omega(t) != w0) { uniform = false; break; }
    if (uniform) {
        if (w0 == 0.0f) return true;
        return ds41_loop_cd(x_rows, prev_rows, w0, T, kHcMult, (int) n, x_rows, st);
    }
    for (int t = 0; t < T; ++t) {
        const float wt = row_omega(t);
        if (wt == 0.0f) continue;
        const size_t off = (size_t) t * kHcMult * n;
        if (!ds41_loop_cd(x_rows + off, prev_rows + off, wt, 1, kHcMult, (int) n, x_rows + off, st)) return false;
    }
    return true;
}

// Feeds a short prompt or tail through decode windows without lending the VRAM expert tier.
// Uses kMaxWindow-sized windows when CUDA graphs are available; falls back to 1 token when dumping or without graphs.
bool Session::step_prompt_tokens(const int32_t* tokens, int n, int64_t pos, const std::function<void(int)>& progress,
                        const std::function<bool()>& stop, std::string& err) {
    const bool can_win = dump_dir_.empty() && op_[0] && op_[0]->graph_capable() &&
                         (!split_ || (op_[(size_t) head_] && op_[(size_t) head_]->graph_capable()));
    const int wmax = can_win ? kMaxWindow : 1;
    for (int i = 0; i < n;) {
        const int w = std::min(wmax, n - i);
        if (!step(tokens + i, w, pos + i, false, nullptr, nullptr, err)) return false;
        i += w;
        if (progress) progress(i);
        if (stop && stop()) break;
    }
    return true;
}

bool Session::step(const int32_t* tokens, int T, int64_t pos, bool want_out, int32_t* next, float* logits_out, std::string& err) {
    err_.clear();
    bool ok = flush_features(pos, err_) && step_impl(tokens, T, pos, want_out, next, logits_out);
    if (ok && drafter_) {
        feat_pos0_ = pos;
        feat_n_ = T;
    }
    if (!ok) err = err_.empty() ? "deepseek41: step failed" : err_;
    return ok;
}

// Rows of a window past `pos` were not accepted: the compressor state keeps only the ones before it. A later position
// than `pos` drops out of the n-gram history.
void Session::sync_rewind(int64_t pos) {
    last_drawn_.drawn = false;
    if (pos == 0) {
        whole_from_ = 0;
        kv_valid_ = 0;
        gen_pos0_ = 0;
        think_end_pos_ = -1;
        has_sampling_ = false;
    } else {
        if (think_end_pos_ >= 0 && pos <= think_end_pos_) think_end_pos_ = -1;
        if (pos < gen_pos0_) gen_pos0_ = pos;
    }
    if (prefill_ && (pos == 0 || (int64_t) hist_.size() > pos)) prefill_->cancel_ahead();
    for (int c = 0; c < nc_; ++c) {   // the window bookkeeping runs on the card whose caches it commits
        ToCard there(*this, c);
        if (!op_[(size_t) c]) continue;
        op_[(size_t) c]->commit_window(pos, stream_);
        if (pos == 0) op_[(size_t) c]->trim_positions();
    }
    if (pos == 0 && drafter_) drafter_->reset(dwin_);
    if (pos > 0 && (int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
}

// `T` rows at pos..; with T > 1 every row's pick lands in next[T] and the rows stay until a later call drops those past it.
bool Session::step_impl(const int32_t* tokens, int T, int64_t pos, bool want_out, int32_t* next, float* logits_out) {
    const size_t n = (size_t) g_.n_embd;
    struct EndOnFirst {   // every entry point is served from the first card: the window ends where it began
        Session& s;
        ~EndOnFirst() { s.set_card(0); }
    } end_on_first{*this};
    set_card(0);
    void* st = stream_;
    if (!prefillp::may_resume(pos, (int64_t) hist_.size(), whole_from_)) return fail(kSkippedRows);
    if (T > 1 && !dump_dir_.empty()) return fail("deepseek41: a decode window cannot run with tensor dumps");
    if (pos > 0 && (int64_t) hist_.size() < pos)
        return fail("positions must be consecutive from 0 (the session keeps one sequence)");
    if (pos == 0) {
        whole_from_ = 0;
        for (int c = 0; c < nc_; ++c) op_[(size_t) c]->reset();
        if (drafter_) drafter_->reset(dwin_);
    }
    {
        std::string se;
        for (int c = 0; c < nc_; ++c)
            if (!op_[(size_t) c]->stage_token(pos, T, stream_on(c), se)) return fail(se);
    }
    if (lossy_) lossy_->publish_held(stream_);   // ahead of the window's first router, on each card's stream
    if (split_ && cs_[(size_t) head_].lossy) cs_[(size_t) head_].lossy->publish_held(cs_[(size_t) head_].stream);
    const bool graphs =
        dump_dir_.empty() && op_[(size_t) 0]->graph_capable() && (!split_ || op_[(size_t) head_]->graph_capable());
    fused_ = graphs;

    // embeddings, each repeated into the four streams; row 0's may have been made while the drafter ran
    const int from = take_row0(tokens[0], pos) ? 1 : 0;
    for (int t = from; t < T; ++t) {
        float* row = h_emb4_ + (size_t) t * kHcMult * n;
        std::string e;
        if (!m_.embedding_row(tokens[t], row, e)) return fail(e);
        for (int s = 1; s < kHcMult; ++s) std::copy(row, row + n, row + (size_t) s * n);
    }
    DS_CUDA(cudaMemcpyAsync(x_, h_emb4_, n * kHcMult * T * sizeof(float), cudaMemcpyHostToDevice, stream_));
    hist_.resize((size_t) pos);   // a position before the end drops the rejected rows of a window
    hist_.insert(hist_.end(), tokens, tokens + T);
    kv_valid_ = (int64_t) hist_.size();
    dump("hc_init", -1, pos, x_, 4 * n * sizeof(float));

    // Engram rows of the window's rows not asked for with the drafts, requested now so the SSD reads overlap layer 0:
    // the first Engram layer's before layer 0's head; the others' once it is launched, since a request right after
    // another waits while the reader hands out that one's reads.
    const EngramInfo& en = m_.pack().engram;
    const int n_cols = en.hash.n_cols();
    const auto engram_ask = [&](bool first) {
        if (!en.layers.empty() && from < T) engram_issue(tokens + from, T - from, pos + from, from, 1, first);
    };
    engram_ask(true);

    const int32_t token = tokens[0];
    bool tail_pending = false;
    std::string err;

    // A layer's rows are dequantized into mapped memory that its projection reads, so no copy waits behind the
    // expert copies. The projection of an Engram layer past layer 1 runs one layer ahead, behind that layer's head,
    // while its experts run; the Engram layer's head then only adds the result.
    const auto engram_rows = [&](size_t k) { return engram_rows_of(k, T, err); };
    const auto engram_project = [&](size_t k, int il, void* s) { return engram_project_of(il, T, s, erow_d_[k], eq8_[k], ekv_[k]); };

    const int prelude_end = m_.loop_active() ? m_.loop_adapter()->core_start() : g_.n_layers;
    for (int il = 0; il < prelude_end; ++il) {
        const int card_run = m_.card_of(il);   // the card current runs this layer
        if (split_ && il == xcut_) {   // the window crosses to the head card: its last tail, the rows, the taps
            if (tail_pending) {
                if (!run_tail(il - 1, pos, T)) return false;
                tail_pending = false;
            }
            if (!hand_off_rows(T)) return false;
            // the drafter's rows on the head card must not change while one stage still reads them
            if (drafter_ && drafter_card_ == head_) drafter_->after_staging(stream_on(head_));
            set_card(head_);
            st = stream_;
            if (drafter_ && drafter_card_ == head_ && !carry_feature_slots(*this, T, 0, head_)) return false;
        }

        // the window's first taps on this card's rows wait for the last staging to have read them, and for the
        // last window's taps to have crossed the cut
        if (drafter_ && il == feat_first_on_[(size_t) card_run]) {
            if (card_run == drafter_card_) drafter_->after_staging(stream_);
            else if (split_) DS_CUDA(cudaStreamWaitEvent(stream_, feat_xfer_ev_on(drafter_card_), 0));
        }

        // Engram
        for (size_t k = 0; k < en.layers.size(); ++k) {
            if (en.layers[k] != il) continue;
            if (engram_ahead(il)) {
                DS_CUDA(cudaStreamWaitEvent(stream_, eng_ev_[k], 0));
                continue;
            }
            if (tail_pending) {
                if (!run_tail(il - 1, pos, T)) return false;
                tail_pending = false;
            }
            const DevTensor* gw = m_.tensor(il, "engram_gate.weight");
            if (!engram_rows(k)) return fail(err);
            dump("engram_rows", il, pos, erow_d_[k], (size_t) n_cols * T * 256 * sizeof(float));
            if (!gw || !engram_project(k, il, st)) return fail("layer " + std::to_string(il) + " has no Engram tensors");
            dump("engram_kv", il, pos, ekv_[k], 5 * n * sizeof(float));
            EngramArgs ea;
            ea.n_embd = (int) n;
            engram_apply(ekv_[k], (const float*) gw->ptr, nullptr, T, ea, x_, st);
            dump("engram_out", il, pos, x_, 4 * n * sizeof(float));
        }

        // the later Engram layers' reads and the tier's bookkeeping (promotions that land) run while the first head does
        if (!graphs) {
            if (!enqueue_head(il, pos, token, st, false)) return false;
            if (il == 0) engram_ask(false);
            if (il == 0 || (split_ && il == xcut_)) ops_->begin_token(pos, T);
            if (!ops_->routed_experts_staged(il, normed_, ids_, rw_, moe_out_, st, err_)) return false;
            if (!enqueue_tail(il, pos, st)) return false;
        } else {
            if (!run_head(il, pos, token, tail_pending, T)) return false;
            if (il == 0) engram_ask(false);
            if (il == 0 || (split_ && il == xcut_)) ops_->begin_token(pos, T);
            tail_pending = true;
            if (drafter_ && il == feat_last_) {   // every target row of the window is in the drafter's rows: their latents are made beside it
                // a drafter on the first card reads no cross there: card 1's taps cross here instead, behind the
                // last staging that still reads the drafter's rows
                const bool crossed = split_ && drafter_card_ == 0 && card_run == 1;
                if (crossed) {
                    drafter_->after_staging(stream_on(drafter_card_));
                    if (!carry_feature_slots(*this, T, 1, 0)) return false;
                }
                if (card_run == drafter_card_ || crossed) {
                    ToCard dc(*this, drafter_card_);   // stage() runs with the drafter's card current
                    std::string se;
                    DS_CUDA(cudaEventRecord(feat_ev_, stream_));
                    staged_ = drafter_->stage(dwin_, pos, T, dfeat_, feat_ev_, se);
                    if (!se.empty()) return fail(se);
                }
            }
            {
                ToCard ahead(*this, m_.card_of(il + 1));   // the projection's rows, scratch and wait stand on the card that runs the layer
                for (size_t k = 0; k < en.layers.size(); ++k) {
                    if (en.layers[k] != il + 1 || !engram_ahead(il + 1)) continue;
                    if (!engram_rows(k)) return fail(err);
                    DS_CUDA(cudaEventRecord(eng_go_, stream_));
                    DS_CUDA(cudaStreamWaitEvent(eng_st_, eng_go_, 0));
                    if (!engram_project(k, il + 1, eng_st_)) return fail("layer " + std::to_string(il + 1) + " has no Engram tensors");
                    DS_CUDA(cudaEventRecord(eng_ev_[k], eng_st_));
                }
            }
            if (T == 1 ? !ops_->routed_and_shared_staged(il, normed_, ids_, rw_, ffn_sum_, sh_out_, st, err_)
                       : !ops_->routed_shared_window(il, T, rw_, ffn_sum_, sh_out_, st, err_))
                return false;
        }
    }
    if (m_.loop_active()) {
        const DsLoopAdapter& la = *m_.loop_adapter();
        const int cs = la.core_start(), ce = la.core_end(), n_passes = la.passes();
        if (tail_pending) {
            if (!run_tail(cs - 1, pos, T)) return false;
            tail_pending = false;
        }
        if (split_ && cs == xcut_) {
            if (!hand_off_rows(T)) return false;
            if (drafter_ && drafter_card_ == head_) drafter_->after_staging(stream_on(head_));
            set_card(head_);
            st = stream_;
            ops_->begin_token(pos, T);
            if (drafter_ && drafter_card_ == head_ && !carry_feature_slots(*this, T, 0, head_)) return false;
        }
        DS_CUDA(cudaMemcpyAsync(loop_anchor_, x_, (size_t) T * kHcMult * n * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream_));
        DS_CUDA(cudaMemcpyAsync(loop_anchor_pre_, coef_f_[(cs - 1) & 1], (size_t) T * kHcCoef * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream_));
        struct SoloLoopReset {
            LayerOps* op;
            ~SoloLoopReset() { op->set_loop_state(0, false); }
        } solo_loop_reset{ops_};
        const auto wait_feat_first = [&](int il) -> bool {
            if (drafter_ && il == feat_first_on_[(size_t) head_]) {
                if (head_ == drafter_card_) drafter_->after_staging(stream_);
                else if (split_) DS_CUDA(cudaStreamWaitEvent(stream_, feat_xfer_ev_on(drafter_card_), 0));
            }
            return true;
        };
        const auto stage_drafter_if_last = [&](int il) -> bool {
            if (!drafter_ || il != feat_last_) return true;
            const bool crossed = split_ && drafter_card_ == 0 && head_ == 1;
            if (crossed) {
                drafter_->after_staging(stream_on(drafter_card_));
                if (!carry_feature_slots(*this, T, 1, 0)) return false;
            }
            if (head_ == drafter_card_ || crossed) {
                ToCard dc(*this, drafter_card_);
                std::string se;
                DS_CUDA(cudaEventRecord(feat_ev_, stream_));
                staged_ = drafter_->stage(dwin_, pos, T, dfeat_, feat_ev_, se);
                if (!se.empty()) return fail(se);
            }
            return true;
        };
        const auto run_routed = [&](int il) -> bool {
            if (fused_) {
                return T == 1 ? ops_->routed_and_shared_staged(il, normed_, ids_, rw_, ffn_sum_, sh_out_, st, err_)
                              : ops_->routed_shared_window(il, T, rw_, ffn_sum_, sh_out_, st, err_);
            }
            return ops_->routed_experts_staged(il, normed_, ids_, rw_, moe_out_, st, err_);
        };
        for (int p = 0; p < n_passes; ++p) {
            if (p >= 1) {
                if (loop_prev_ && p == n_passes - 1)
                    DS_CUDA(cudaMemcpyAsync(loop_prev_, x_, (size_t) T * kHcMult * n * sizeof(float),
                                            cudaMemcpyDeviceToDevice, stream_));
                const DsEntryWeights* ew = la.entry_for_pass(p);
                if (!ew || !ds41_entry_apply(loop_anchor_, x_, ew->gs, ew->gm, ew->a, ew->b, ew->rank, ew->is_zero,
                                             T, kHcMult, (int) n, x_, loop_entry_sc_, stream_))
                    return fail("deepseek41: decode loop entry_apply failed");
                DS_CUDA(cudaMemcpyAsync(coef_f_[(cs - 1) & 1], loop_anchor_pre_,
                                        (size_t) T * kHcCoef * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            }
            ops_->set_loop_state(p, (p >= 1) || la.control());
            const bool last_pass = (p == n_passes - 1);
            bool core_tail = false;
            for (int il = cs; il < ce; ++il) {
                if (last_pass && !wait_feat_first(il)) return false;
                if (!graphs) {
                    if (!enqueue_head(il, pos, token, st, false, T, last_pass)) return false;
                    if (last_pass && !stage_drafter_if_last(il)) return false;
                    if (!run_routed(il)) return false;
                    if (!enqueue_tail(il, pos, st, T)) return false;
                } else {
                    if (!run_loop_head(p, il, pos, token, core_tail, T, last_pass)) return false;
                    core_tail = true;
                    if (last_pass && !stage_drafter_if_last(il)) return false;
                    if (!run_routed(il)) return false;
                }
            }
            if (core_tail && !run_loop_tail(p, ce - 1, pos, T)) return false;
        }
        ops_->set_loop_state(0, false);
        if (loop_prev_ && la.cd_active()) {
            note_decode_tokens(tokens, T, pos);
            if (!apply_loop_cd_rows(x_, loop_prev_, T, pos, stream_))
                return fail("deepseek41: decode loop_cd failed");
        }
        ops_->set_loop_state(0, (n_passes > 1) || la.control());
        tail_pending = false;
        for (int il = ce; il < g_.n_layers; ++il) {
            if (!wait_feat_first(il)) return false;
            if (!graphs) {
                if (!enqueue_head(il, pos, token, st, false, T, true)) return false;
                if (!stage_drafter_if_last(il)) return false;
                if (!run_routed(il)) return false;
                if (!enqueue_tail(il, pos, st, T)) return false;
            } else {
                if (!run_head(il, pos, token, tail_pending, T)) return false;
                tail_pending = true;
                if (!stage_drafter_if_last(il)) return false;
                if (!run_routed(il)) return false;
            }
        }
    }
    if (tail_pending && !run_tail(g_.n_layers - 1, pos, T)) return false;
    if (!want_out && !next && !logits_out) {
        for (int c = 0; c < nc_; ++c) { ToCard there(*this, c); op_[(size_t) c]->end_window(); }
        for (int c = 0; c < nc_; ++c) DS_CUDA(core::window_sync::host_sync(stream_on(c)));
        return true;
    }

    // head: collapse with the last FFN's pre-mix, norm, Q6_K output matrix
    hc_pre(x_, coef_f_[(g_.n_layers - 1) & 1], kHcCoef, T, (int) n, cur_, st);
    dump("hc_out", -1, pos, cur_, n * sizeof(float));
    rms_norm(cur_, (const float*) m_.tensor("output_norm.weight")->ptr, T, (int) n, g_.rms_eps, normed_, st);
    dump("result_norm", -1, pos, normed_, n * sizeof(float));
    const DevTensor* head = m_.tensor("output.weight");
    dense_f32(*head, normed_, q8_, logits_, (int) n, g_.n_vocab, T, st);
    for (int c = 0; c < nc_; ++c) { ToCard there(*this, c); op_[(size_t) c]->end_window(); }
    if (T > 1) {
        if (draw_kernel_) {
            if (sampling_.n_drawn > 0)
                DS_CUDA(cudaMemcpyAsync(d_drawn_, h_drawn_, sizeof(DrawnPack), cudaMemcpyHostToDevice, stream_));
            kernels::sample_tokens(logits_, T, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sampling_, am_dev_, st);
        } else {
            argmax_rows(logits_, T, g_.n_vocab, am_dev_, am_ws_, st);
        }
        DS_CUDA(cudaMemcpyAsync(h_next_, am_dev_, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        if (logits_out) DS_CUDA(cudaMemcpyAsync(logits_out, logits_, (size_t) T * g_.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        DS_CUDA(core::window_sync::host_sync(stream_));
        std::copy(h_next_, h_next_ + T, next);
        return true;
    }
    if (next) {
        if (draw_kernel_)
            kernels::sample_tokens(logits_, 1, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sampling_, am_dev_, st);
        else
            argmax_index(logits_, g_.n_vocab, am_dev_, am_ws_, st);
        DS_CUDA(cudaMemcpyAsync(h_next_, am_dev_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    }
    if (logits_out)
        DS_CUDA(cudaMemcpyAsync(logits_out, logits_, (size_t) g_.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    DS_CUDA(core::window_sync::host_sync(stream_));
    if (next) *next = *h_next_;
    return true;
}

}  // namespace basalt::models::deepseek41
