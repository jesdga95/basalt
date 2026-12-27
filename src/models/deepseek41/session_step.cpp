// src/models/deepseek41/session_step.cpp - Session single-token stepping: the Engram rows, head and tail enqueue, graph run, step and rewind.
#include "basalt/core/lab_clock.hpp"
#include "models/deepseek41/session_internal.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cstring>

namespace basalt::models::deepseek41 {

// Asks for the rows of the `n` tokens at window rows from.. (positions pos..) with read `slot` (0: row 0, from
// prepare_row0; 1: the window's others) on the first Engram layer (`first`), whose rows are read soonest, or on the
// others.
void Session::engram_issue_prev(const int32_t* tokens, int n, int64_t pos, int from, int slot, bool first,
                                const int32_t* prev) {
    const EngramInfo& en = m_.pack().engram;
    const size_t cols = (size_t) en.hash.n_cols();
    for (size_t k = 0; k < en.layers.size(); ++k) {
        if ((k == efirst_) != first) continue;
        ngram::PleReader::Ticket& t = eread_[k][(size_t) slot];
        finish_read(t);   // a failed window's read lands before its rows are asked for again
        engram_hash(en.hash, (int) k, tokens, n, pos, pos == 0 ? nullptr : prev, eids_.data());
        std::copy(eids_.begin(), eids_.begin() + (ptrdiff_t) (cols * n), erows_.begin());
        t = m_.engram_reader().issue(erows_.data(), cols * n, eraw_[k].data() + (size_t) from * cols * en.row_bytes);
    }
}

void Session::engram_issue(const int32_t* tokens, int n, int64_t pos, int from, int slot, bool first) {
    int32_t prev[8] = {0};
    engram_prev(pos, prev);
    engram_issue_prev(tokens, n, pos, from, slot, first, prev);
}

bool Session::engram_ready(size_t k) const {
    for (const ngram::PleReader::Ticket& t : eread_[k])
        if (t.id && !m_.engram_reader().ready(t)) return false;
    return true;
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
    op_[(size_t) m_.card_of(il)]->adapt_chunk(il, At::Engram, erow, ekv, T, s);
    return true;
}

// Row 0 of the window after the drafts is `token` at `pos`: its embedding and its Engram reads are made while the
// drafter runs, for the window that starts there (take_row0).
void Session::prepare_row0(int32_t token, int64_t pos) {
    drop_row0();
    if ((int64_t) hist_.size() < pos) return;
    std::string e;
    if (!m_.embedding_row(token, h_emb_, e)) return;   // the window reads it again and reports why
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
    // A failed window can leave slot 1 writing the same rows as a new row-0 read.
    for (auto& reads : eread_)
        for (ngram::PleReader::Ticket& t : reads) finish_read(t);
}

// The layer's work up to the router and the expert inputs' copy to the host, optionally behind the previous
// layer's tail. Everything here is capturable: positions are read from device memory.
bool Session::enqueue_head(int il, int64_t pos, int32_t token, void* st, bool with_prev_tail, int T) {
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
    if (drafter_) {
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
        ra.held = lossy_->held_tabs(il - m_.tier_lo(card_));   // its tier knows its layers from 0
        ra.prior = lossy_->route_prior();
    }

    // each sublayer's mixes run beside its collapse: only its expansion reads them (captured after the collapse, so a
    // graph launch starts the collapse's branch first)
    const kernels::PdlScope pdl_layer(true, true);
    DS_CUDA(cudaEventRecord(mix_ev_[0], stream_));
    if (pre_prev) {
        hc_pre_rms_norm(x_, pre_prev, kHcCoef, wf(il, "attn_norm.weight"), T, (int) n, g_.rms_eps,
                        dump_dir_.empty() ? nullptr : cur_, normed_, st);
    } else {
        // Layer 0's Engram, if present, updated x_ before the head. Otherwise cur_ already holds the embeddings.
        if (engram_at(0))
            for (int t = 0; t < T; ++t) copy_rows(x_ + (size_t) t * kHcMult * n, cur_ + (size_t) t * n, (int) n, st);
        rms_norm(cur_, wf(il, "attn_norm.weight"), T, (int) n, g_.rms_eps, normed_, st);
    }
    {
        const kernels::PdlScope pdl_off(false);
        DS_CUDA(cudaStreamWaitEvent(mix_st_, mix_ev_[0], 0));
        if (!pre_prev && !need_x0()) broadcast_streams(cur_, x_, T, (int) n, mix_st_);
        hc_mixes(x_, wf(il, "hc_attn_fn.weight"), wf(il, "hc_attn_scale.weight"), wf(il, "hc_attn_base.weight"), T,
                 hca, hc_ws_, coef_a_, mix_st_);
        DS_CUDA(cudaEventRecord(mix_ev_[1], mix_st_));
    }
    dump("hc_attn_pre", il, pos, cur_, n * sizeof(float));
    if (T == 1 && !one_row_half(T) ? !ops_->attention(il, pos, token, normed_, attn_out_, st, err_)
               : !ops_->attention_window(il, T, normed_, attn_out_, st, err_))
        return false;
    dump("attn_out", il, pos, attn_out_, n * sizeof(float));
    DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[1], 0));
    hc_post(attn_out_, x_, coef_a_, kHcCoef, T, (int) n, x2_, st);
    dump("hc_attn_post", il, pos, x2_, 4 * n * sizeof(float));

    // FFN sublayer (the collapse uses the attention sublayer's pre-mix: single-pass mHC); its mixes are read by the
    // next layer, so they join at the end of the head
    {
        const kernels::PdlScope pdl_off(false);
        DS_CUDA(cudaEventRecord(mix_ev_[2], stream_));
        DS_CUDA(cudaStreamWaitEvent(mix_st_, mix_ev_[2], 0));
        hc_mixes(x2_, wf(il, "hc_ffn_fn.weight"), wf(il, "hc_ffn_scale.weight"), wf(il, "hc_ffn_base.weight"), T,
                 hca, hc_ws_, coef_f, mix_st_);
        DS_CUDA(cudaEventRecord(mix_ev_[3], mix_st_));
    }
    hc_pre_rms_norm(x2_, coef_a_, kHcCoef, wf(il, "ffn_norm.weight"), T, (int) n, g_.rms_eps,
                    dump_dir_.empty() ? nullptr : cur_, normed_, st);
    dump("hc_ffn_pre", il, pos, cur_, n * sizeof(float));
    // the routed experts' rows go out beside the router; the ids follow both
    {
        const kernels::PdlScope pdl_off(false);
        DS_CUDA(cudaEventRecord(row_ev_[0], stream_));
        DS_CUDA(cudaStreamWaitEvent(row_st_, row_ev_[0], 0));
        if (!ops_->stage_rows(T, normed_, row_st_, err_)) return false;
        DS_CUDA(cudaEventRecord(row_ev_[1], row_st_));
        if (far_) {   // lab: the shared expert's rows go to the other card; joined at the head's end
            ops_->far_send(il, T, normed_, row_st_);
            DS_CUDA(cudaEventRecord(row_ev_[0], row_st_));
        }
    }
    route_tokens(m_, il, normed_, wf(il, "exp_probs_b.bias"), T, ra, rlogits_, ids_, rw_, st);
    if (float* to = ops_->logits_out()) copy_words(rlogits_, to, T * g_.n_expert, st);   // lab: ahead of the ids
    const bool learns = lossy_ && lossy_->learning();   // lab
    const bool chosen = learns && lossy_->route_tail_skip() > 0 && ra.prior == 0.0f && T * g_.n_used <= kernels::kRouteTailSkipMax;   // the wishes are the router's own ids
    if (learns && !chosen)
        kernels::route_wants(rlogits_, wf(il, "exp_probs_b.bias"), ra.held, T, g_.n_expert, g_.n_used, ops_->wants_out(), st);
    if (lossy_ && lossy_->route_tail_skip() > 0)
        kernels::route_tail_skip(ids_, rw_, ra.held, T * g_.n_used, g_.n_used, lossy_->route_tail_skip(), g_.n_expert,
                                 lossy_->route_counts(), st, chosen ? ops_->wants_out() : nullptr);
    dump("ffn_moe_logits", il, pos, rlogits_, (size_t) g_.n_expert * sizeof(float));
    dump("ffn_moe_topk", il, pos, ids_, (size_t) g_.n_used * sizeof(int32_t));
    dump("ffn_moe_weights_scaled", il, pos, rw_, (size_t) g_.n_used * sizeof(float));
    DS_CUDA(cudaStreamWaitEvent(stream_, row_ev_[1], 0));
    ops_->stage_routes(T, ids_, rw_, st);
    bool named = false;
    if (const uint16_t* gate = m_.early_gate(il); gate != nullptr && ops_->early_out(il) != nullptr) {   // lab: which experts will a later layer ask for?
        if (core::ExpertTier::lab_warm() > 0) {   // LAB_WARM: the next layer's first choices that RAM holds, named beside the shared expert
            if (names_next(il) && !far_) {
                const kernels::PdlScope pdl_off(false);
                DS_CUDA(cudaEventRecord(row_ev_[0], stream_));
                DS_CUDA(cudaStreamWaitEvent(row_st_, row_ev_[0], 0));
                router_logits_bf16(normed_, gate, T, ra, rlogits_, row_st_);
                kernels::route_wants(rlogits_, wf(il + 1, "exp_probs_b.bias"), lossy_ ? lossy_->held_tabs(il + 1 - m_.tier_lo(card_)) : kernels::ResidentTabs{}, T,
                                     g_.n_expert, LayerOps::kEarlyIds, (int32_t*) ops_->early_out(il), row_st_, lossy_ != nullptr);
                DS_CUDA(cudaEventRecord(row_ev_[1], row_st_));
                named = true;
            }
        } else {
            router_logits_bf16(normed_, gate, T, ra, rlogits_, st);
            copy_words(rlogits_, ops_->early_out(il), T * g_.n_expert, st);
        }
    }
    DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[3], 0));
    // it needs no routing: it runs while the host finds the routed experts' places
    if (!fused_) return true;
    if (far_) {
        DS_CUDA(cudaStreamWaitEvent(stream_, row_ev_[0], 0));
        return true;
    }
    if (T == 1 && !one_row_half(T) ? !ops_->shared_expert(il, normed_, sh_out_, st, err_) : !ops_->shared_expert_window(il, T, normed_, sh_out_, st, err_)) return false;
    if (named) DS_CUDA(cudaStreamWaitEvent(stream_, row_ev_[1], 0));
    return true;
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
    ops_->adapt_window(il, At::Stream, x_, x_, T, st);
    dump("l_out", il, pos, x_, 4 * n * sizeof(float));
    return true;
}

// lab: LAB_WARM: does layer il's head name the experts the next layer will want?
bool Session::names_next(int il) const {
    return core::ExpertTier::lab_warm() > 0 && fused_ && il + 1 < g_.n_layers && m_.card_of(il + 1) == m_.card_of(il) && m_.early_gate(il) != nullptr && ops_->early_out(il) != nullptr;
}

cudaGraphExec_t& Session::head_graph(int il, bool with_prev_tail, int T) {
    if (one_row_half(T)) return pipe_head_g_[((lossy_ ? (size_t) g_.n_layers : 0) + (size_t) il) * 2 + (with_prev_tail ? 1 : 0)];
    const size_t set = (size_t) g_.n_layers * 2 * kMaxWindow, at = (lossy_ ? set : 0) + (far_ ? 2 * set : 0) + (adapter_ >= 0 ? 4 * set : 0);   // (far: lab)
    return head_g_[at + (((size_t) graph_row(T) * g_.n_layers) + il) * 2 + (with_prev_tail ? 1 : 0)];
}

// lab: a window that did not follow this session's last one (a new prompt, another chat in between) teaches nothing.
void Session::teach_maps(int64_t pos) {
    SeeShared* const see = m_.see();
    static const float rate = [] { const char* v = std::getenv("LAB_SEE_LEARN"); return v != nullptr ? (float) std::atof(v) : 0.0f; }();
    if (see == nullptr) return;
    const int64_t at = pos - 1 - see->pos;
    if (rate > 0 && see->asked_by == this && at >= 0 && at < see->rows) {
        std::vector<const std::vector<int32_t>*> truth;
        for (int c = 0; c < nc_; ++c) truth.push_back(op_[(size_t) c]->heavy_choices(nc_ == 1 ? g_.n_layers : c == 0 ? xcut_ : g_.n_layers - xcut_));
        if (std::none_of(truth.begin(), truth.end(), [](const auto* t) { return t == nullptr; }))
            for (const auto& map : see->maps) {
                const int c = m_.card_of(map->layer());
                ToCard there(*this, c);
                map->learn((int) at + 1, truth, rate, stream_on(c));
            }
    }
    see->rows = 0;
}

// lab: asked while the drafter runs on the other card: the drive has its time and that of the step's first layers for what they will need.
void Session::ask_before(int32_t token, int64_t pos) {
    SeeShared* const see = m_.see();
    if (see == nullptr || see->before == nullptr || !lossy_ || (int64_t) hist_.size() < pos) return;
    const size_t n = (size_t) g_.n_embd;
    const int64_t row = see->asked_by == this ? pos - 1 - see->pos : -1;   // the last token's row in the last window
    std::string e;
    for (size_t i = 0; i < see->before->reads().size(); ++i) {
        const int32_t r = see->before->reads()[i];
        float* const to = see->before->input((int) i);
        const auto kept = std::find_if(see->kept.begin(), see->kept.end(), [&](const SeeShared::Rows& k) { return k.layer == r - 1000; });
        if (r >= 1000 && row >= 0 && row < see->rows && kept != see->kept.end()) std::copy_n(kept->at + (size_t) row * n, n, to);
        else if (r >= 1000 || r > pos || !m_.embedding_row(r == 0 ? token : hist_[(size_t) (pos - r)], to, e)) std::fill_n(to, n, 0.0f);
    }
    ToCard there(*this, 0);
    see->before->ask_before(stream_);
    before_token_ = token, before_pos_ = pos, before_out_ = true, ++before_n_[0];
}

void Session::take_before() {
    if (!before_out_) return;
    static const int most = [] { const char* v = std::getenv("LAB_BEFORE_MOST"); return v != nullptr ? std::clamp(std::atoi(v), 1, 32) : 8; }();
    static const float from = [] { const char* v = std::getenv("LAB_BEFORE_FROM"); return v != nullptr ? (float) std::atof(v) : -100.0f; }();
    const Foresee::Name* names = nullptr;
    const int n = m_.see()->before->take(names);
    if (n < 0) return;
    before_out_ = false, before_n_[1] += n;
    std::string err;
    core::ExpertTier* const tier[2] = {op_[0]->expert_tier(err), nc_ > 1 ? op_[1]->expert_tier(err) : nullptr};
    int32_t pick[32];
    int k = 0;
    for (int i = 0; i < n && names[i].score >= from; ++i) {
        const int l = names[i].id / g_.n_expert, e = names[i].id % g_.n_expert, c = m_.card_of(l);
        if (tier[c] == nullptr) continue;
        if (tier[c]->at_hand_or_coming(l - m_.tier_lo(c), e)) tier[c]->keep_for_now(l - m_.tier_lo(c), e, true);
        else if (k < most) pick[k++] = names[i].id;
    }
    before_n_[2] += k;
    std::sort(pick, pick + k);
    for (int i = 0; i < k; ++i) {
        const int l = pick[i] / g_.n_expert, e = pick[i] % g_.n_expert, c = m_.card_of(l);
        ToCard there(*this, c);
        before_n_[3] += tier[c]->early(l - m_.tier_lo(c), e, nullptr, 0, c != 0 ? 1 : 2);
        tier[c]->keep_for_now(l - m_.tier_lo(c), e, true);
    }
    if (before_n_[0] % 200 == 0)
        basalt::log::info("basalt deepseek41", "lab before the step: asked %ld times; %.1f names, %.2f of them not at hand, %.2f reads begun a time", before_n_[0], (double) before_n_[1] / before_n_[0], (double) before_n_[2] / before_n_[0], (double) before_n_[3] / before_n_[0]);
}

// lab: LAB_FORESEE: at layer k's experts the learned map is asked for the later layers' heavy ones; when its names are here, those that nobody holds are read, at most LAB_FORESEE_MOST (8) a window,
// the best scored ones, the nearest layer first. They come behind every read a layer waits for (LabQueueReads::Job::patient).
bool Session::foresee(int il, int T, void* stream) {
    if (m_.see() == nullptr || !lossy_ || T > kMaxT) return true;
    if (half_ == Half::Whole) take_before();
    else if (half_ == Half::Second) take_sent(il);
    std::vector<Foresee::Name> sent;   // LAB_PIPE: for the other card, whose store is the other thread's
    for (const SeeShared::Rows& r : m_.see()->kept)
        if (il == r.layer && T <= SeeShared::kRows) DS_CUDA(cudaMemcpyAsync(r.at, normed_, (size_t) T * g_.n_embd * sizeof(float), cudaMemcpyDeviceToHost, (cudaStream_t) stream));
    std::string err;
    core::ExpertTier* tier[2] = {nullptr, nullptr};
    static const int most = [] { const char* v = std::getenv("LAB_FORESEE_MOST"); return v != nullptr ? std::clamp(std::atoi(v), 1, 32) : 8; }();
    // LAB_FORESEE_READ=x: from this score on a name is worth a read (the map names from LAB_FORESEE_FROM on). LAB_SEE_GUESTS=N: up to N a window of the ones that RAM holds for the second card's layers are copied to
    // its guest places (LAB_GUESTS), two at a time; while the first card runs none shortly before the window crosses: the rows that cross would stand behind them. LAB_SEE_GUESTS0=N: the same for the first card's own
    // layers, one at a time, the nearest layer first: a copy takes a quarter of a millisecond there.
    static const float read_from = [] { const char* v = std::getenv("LAB_FORESEE_READ"); return v != nullptr ? (float) std::atof(v) : -100.0f; }();
    static const int guests[2] = {[] { const char* v = std::getenv("LAB_SEE_GUESTS0"); return v != nullptr ? std::atoi(v) : 0; }(), [] { const char* v = std::getenv("LAB_SEE_GUESTS"); return v != nullptr ? std::atoi(v) : 0; }()};
    if (guests[0] + guests[1] > 0 && nc_ > 1) {
        if (il == 0) to_invite_[0].clear(), to_invite_[1].clear();
        for (int c = card_; c < 2; ++c) {
            if (to_invite_[c].empty() || (c != card_ && il >= xcut_ - 2)) continue;
            if (tier[0] == nullptr) tier[0] = op_[0]->expert_tier(err), tier[1] = op_[1]->expert_tier(err);
            ToCard there(*this, c);
            while (!to_invite_[c].empty() && tier[c]->guests_moving() < (c == 0 ? 1 : 2)) {
                const int l = to_invite_[c].back() / g_.n_expert, e = to_invite_[c].back() % g_.n_expert;
                to_invite_[c].pop_back();
                if ((c != card_ || l > il + 1) && tier[c]->in_ram_only(l - m_.tier_lo(c), e)) tier[c]->invite(l - m_.tier_lo(c), e), ++invited_;
            }
        }
    }
    for (const auto& see : m_.see()->maps) {
        if (half_ != Half::Whole && m_.card_of(see->layer()) != card_) continue;
        if (il == see->layer()) {
            see->ask(normed_, T, stream);
            seen_[0] += see == m_.see()->maps.front();
            continue;
        }
        const Foresee::Name* names = nullptr;
        const int n = il > see->layer() ? see->take(names) : -1;
        if (n < 0) continue;
        seen_[1] += n, seen_[5] += il > see->layer() + 4;
        if (tier[0] == nullptr) tier[0] = op_[0]->expert_tier(err), tier[1] = nc_ > 1 ? op_[1]->expert_tier(err) : nullptr;
        int32_t pick[32];
        int k = 0;
        std::vector<int32_t> ask[2];
        for (int i = 0; i < n && (k < most || guests[0] + guests[1] > 0); ++i) {
            const int l = names[i].id / g_.n_expert, e = names[i].id % g_.n_expert, c = m_.card_of(l);
            if (half_ == Half::First && c != card_) {
                sent.push_back(names[i]);
                continue;
            }
            if (l <= il || tier[c] == nullptr) continue;
            if (tier[c]->at_hand_or_coming(l - m_.tier_lo(c), e)) {
                tier[c]->keep_for_now(l - m_.tier_lo(c), e, c != card_);
                if (guests[c] > (int) ask[c].size() && nc_ > 1 && l > il + 1 && tier[c]->in_ram_only(l - m_.tier_lo(c), e)) ask[c].push_back(names[i].id);
                continue;
            }
            if (l > il + 1 && k < most && names[i].score >= read_from) pick[k++] = names[i].id;
        }
        for (int c = 0; c < 2; ++c) {   // taken from the end: on the card that runs the nearest layer first, for the other one the best score
            if (ask[c].empty()) continue;
            if (c == card_) std::sort(ask[c].begin(), ask[c].end(), std::greater<int32_t>());
            else std::reverse(ask[c].begin(), ask[c].end());
            to_invite_[c] = std::move(ask[c]);   // (a later map's names replace what is left of the earlier one's)
        }
        seen_[2] += k;
        std::sort(pick, pick + k);
        for (int i = 0; i < k; ++i) {
            const int l = pick[i] / g_.n_expert, c = m_.card_of(l);
            ToCard there(*this, c);
            const bool begun = tier[c]->early(l - m_.tier_lo(c), pick[i] % g_.n_expert, nullptr, 0, c != 0 && card_ == 0 ? 1 : 2);   // 1: the second card's part of the window is still to come
            seen_[3] += begun, seen_[4] += begun && c == 0;
        }
    }
    if (!sent.empty()) {
        const std::lock_guard<std::mutex> g(m_.see()->sent_mu);
        m_.see()->sent = std::move(sent);
    }
    if (il == g_.n_layers - 1 && seen_[0] > 0 && seen_[0] % 200 == 0)
        basalt::log::info("basalt deepseek41", "lab foresee: %ld windows; a window %.1f names, %.2f of them not at hand, %.2f reads begun (%.2f for the first card), %.2f guests, %.0f%% of the answers late, %.0f experts in a lesson", seen_[0],
                          (double) seen_[1] / seen_[0], (double) seen_[2] / seen_[0], (double) seen_[3] / seen_[0], (double) seen_[4] / seen_[0], (double) invited_ / seen_[0], 100.0 * (double) seen_[5] / (double) seen_[0], (double) m_.see()->maps.front()->lessons() / (double) seen_[0]);
    return true;
}

bool Session::run_head(int il, int64_t pos, int32_t token, bool with_prev_tail, int T) {
    return run_graph(head_graph(il, with_prev_tail, T), [&]() { return enqueue_head(il, pos, token, stream_, with_prev_tail, T); });
}

// lab: may layer il's head stand behind the sum of the layer before it, before the host joins the processor's share? Not where something else comes between
// the two (the cut, an Engram, the drafter's first row), and not the first time, when the graph is still to be made.
bool Session::head_follows(int il, int T) {
    static const bool on = [] { const char* v = std::getenv("LAB_NEXT_HEAD"); return v == nullptr || v[0] != '0'; }();
    if (!on || il >= g_.n_layers || (split_ && il == xcut_) || engram_at(il) || (drafter_ && il == feat_first_on_[(size_t) card_])) return false;
    return head_graph(il, true, T) != nullptr;
}

// lab (LAB_GHOST): layer il waits for experts from the file. The cards go on with what they have, only to learn which experts the next
// layers will ask for; those reads start at once. All that these layers write is either saved by the caller or written again by the true
// pass, which computes the same layers at the same position.
bool Session::ghost_run(int il) {
    const int end = split_ && il < xcut_ ? xcut_ : g_.n_layers;
    for (int g = il + 1; g < end && ops_->ghost_go(); ++g) {
        if (engram_at(g)) break;   // its rows of the word table are not staged yet
        if (drafter_ && g == feat_first_on_[(size_t) card_]) {   // the head writes the drafter's rows, as the true pass's does
            if (card_ == drafter_card_) drafter_->after_staging(stream_);
            else if (split_) DS_CUDA(cudaStreamWaitEvent(stream_, feat_xfer_ev_on(drafter_card_), 0));
        }
        if (!run_head(g, ghost_pos_, ghost_token_, true, ghost_T_)) return false;
        bool on = false;
        if (!(one_row_half(ghost_T_) ? ops_->ghost_window(g, ghost_T_, g + 1 < end && !engram_at(g + 1), rw_, ffn_sum_, sh_out_, stream_, on, err_)
                                     : ops_->ghost_layer(g, ghost_T_, g + 1 < end && !engram_at(g + 1), rw_, ffn_sum_, sh_out_, stream_, on, err_))) return false;
        if (!on) break;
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
    // lab: LAB_STEP_WAIT=x: as in a reply, a missing expert is waited for only where it carries the part x of a token's weight or more; the marks of the dialect and a conversation's
    // first tokens, which every later one looks at, wait from a twentieth on. Without it a message of 30 tokens waits for every expert of its own, longer than one of 60 that is
    // read as a prompt.
    static const float wait = [] { const char* v = std::getenv("LAB_STEP_WAIT"); return v != nullptr ? (float) std::atof(v) : 0.0f; }();
    std::optional<LossyWindow> lossy;
    if (wait > 0.0f && can_win) lossy.emplace(*this);
    for (int i = 0; i < n;) {
        const int w = std::min(wmax, n - i);
        if (lossy) {
            uint32_t marks = 0;
            for (int t = 0; t < w; ++t)
                if (pos + i + t < 4 || tokens[i + t] < 3 || tokens[i + t] >= 128798) marks |= 1u << t;
            const int was = card_;
            for (int c = 0; c < nc_; ++c) {
                set_card(c);
                if (lossy_) lossy_->set_row_waits(nullptr), lossy_->set_care(marks, wait, std::min(wait, 0.05f));
            }
            set_card(was);
        }
        if (!step(tokens + i, w, pos + i, false, nullptr, nullptr, err)) return false;
        i += w;
        if (progress) progress(i);
        if (stop && stop()) break;
    }
    return true;
}

bool Session::step(const int32_t* tokens, int T, int64_t pos, bool want_out, int32_t* next, float* logits_out, std::string& err) {
    err_.clear();
    kv_valid_ = std::min(kv_valid_, pos);
    bool ok = flush_features(pos, err_) && step_impl(tokens, T, pos, want_out, next, logits_out);
    if (ok) kv_valid_ = (int64_t) hist_.size();
    if (ok && drafter_) {
        feat_pos0_ = pos;
        feat_n_ = T;
    }
    if (!ok) {
        if (m_.far()) m_.far()->release();   // lab: no card waits for the other any longer
        // Early reads and their deferred projection or deferred peer share may still be in flight.
        for (int c = 0; c < nc_; ++c) {
            ToCard there(*this, c);
            if (op_[(size_t) c]) op_[(size_t) c]->end_window();
            (void) cudaStreamSynchronize(stream_);
            (void) cudaStreamSynchronize(mix_st_);
            (void) cudaStreamSynchronize(eng_st_);
            (void) cudaStreamSynchronize(row_st_);
        }
        drop_row0();
        err = err_.empty() ? "deepseek41: step failed" : err_;
    }
    return ok;
}

// Rows of a window past `pos` were not accepted: the compressor state keeps only the ones before it. A later position
// than `pos` drops out of the n-gram history.
void Session::sync_rewind(int64_t pos) {
    last_drawn_.drawn = false;
    if (pos == 0) {
        whole_from_ = 0;
        kv_valid_ = 0;
        has_sampling_ = false;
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
bool Session::step_impl(const int32_t* tokens, int T, int64_t pos, bool want_out, int32_t* next, float* logits_out, Half half) {
    const size_t n = (size_t) g_.n_embd;
    half_ = half;   // lab: LAB_PIPE: one card's layers alone
    const int card_lo = half == Half::Second ? head_ : 0, card_hi = half == Half::First ? 1 : nc_;
    auto& lab = lab::Clock::get();
    const auto lab_in = lab::Clock::C::now();
    ++lab::windows_begun;
    if (lab::Sens::get().size > 0) {   // lab
        static std::FILE* const f = [] { const char* v = std::getenv("LAB_SENS_LOG"); return v != nullptr ? std::fopen(v, "w") : nullptr; }();
        if (f != nullptr) std::fprintf(f, "%lld %d %ld\n", (long long) pos, T, lab::windows_begun), std::fflush(f);
    }
    struct EndOnFirst {   // every entry point is served from the first card: the window ends where it began
        Session& s;
        ~EndOnFirst() { s.set_card(0); }
    } end_on_first{*this};
    set_card(card_lo);
    void* st = stream_;
    if (!prefillp::may_resume(pos, (int64_t) hist_.size(), whole_from_)) return fail(kSkippedRows);
    if (T > 1 && !dump_dir_.empty()) return fail("deepseek41: a decode window cannot run with tensor dumps");
    if (pos > 0 && (int64_t) hist_.size() < pos)
        return fail("positions must be consecutive from 0 (the session keeps one sequence)");
    if (SeeShared* const see = m_.see(); see != nullptr && half != Half::Whole) {
        for (const auto& map : see->maps)
            if (m_.card_of(map->layer()) == card_) map->forget();
    } else if (see != nullptr) {   // lab
        if (see->before && (before_token_ != tokens[0] || before_pos_ != pos)) ask_before(tokens[0], pos);   // no drafter ran ahead of this step
        before_token_ = -1;
        take_before();
        teach_maps(pos);
        for (const auto& map : see->maps) map->forget();
        see->asked_by = this, see->pos = pos, see->rows = T;
    }
    if (pos == 0) {
        whole_from_ = 0;
        for (int c = 0; c < nc_; ++c) op_[(size_t) c]->reset();
        if (drafter_) drafter_->reset(dwin_);
    }
    // Issue the first Engram layer's SSD reads immediately at window entry (before stage_token and embedding upload)
    // so they overlap both window setup and layer 0; defer later Engram layers until after the first Engram layer's
    // head launches so they never contend with it on the SSD queue.
    const int from = half == Half::Second ? T : take_row0(tokens[0], pos) ? 1 : 0;   // (the second card's layers have no Engram, and their rows come from the first)
    const EngramInfo& en = m_.pack().engram;
    const int n_cols = en.hash.n_cols();
    if (!en.layers.empty() && from < T) {
        int32_t prev[8] = {0};
        const int np = en.hash.n_gram - 1;
        for (int j = 0; j < np; ++j) {
            const int64_t q = pos + from - np + j;
            prev[j] = q < 0 ? 0 : q >= pos ? tokens[q - pos] : hist_[(size_t) q];
        }
        engram_issue_prev(tokens + from, T - from, pos + from, from, 1, true, prev);
    }
    {
        std::string se;
        for (int c = card_lo; c < card_hi; ++c)
            if (!op_[(size_t) c]->stage_token(pos, T, stream_on(c), se)) return fail(se);
        const std::vector<int32_t> rows((size_t) T, adapter_);
        for (int c = card_lo; c < card_hi; ++c) op_[(size_t) c]->stage_adapters(rows, stream_on(c));
    }
    if (lossy_ && m_.see() != nullptr) lossy_->land_reads();   // lab: what was read ahead of the step counts
    if (lossy_) lossy_->publish_held(stream_);   // ahead of the window's first router, on each card's stream
    if (split_ && half == Half::Whole && cs_[(size_t) head_].lossy && m_.see() == nullptr) cs_[(size_t) head_].lossy->publish_held(cs_[(size_t) head_].stream);   // (with LAB_FORESEE at the cut: what was read for it meanwhile counts)
    const bool graphs =
        dump_dir_.empty() && op_[(size_t) 0]->graph_capable() && (!split_ || op_[(size_t) head_]->graph_capable());
    fused_ = graphs;

    // Upload 1x embeddings to cur_; layer 0 broadcasts cur_ -> x_ (four streams) on device in parallel with rms_norm.
    for (int t = from; t < T; ++t) {
        float* row = h_emb_ + (size_t) t * n;
        std::string e;
        if (!m_.embedding_row(tokens[t], row, e)) return fail(e);
    }
    if (half != Half::Second) {
        DS_CUDA(cudaMemcpyAsync(cur_, h_emb_, n * T * sizeof(float), cudaMemcpyHostToDevice, stream_));
        if (need_x0()) broadcast_streams(cur_, x_, T, (int) n, stream_);
    }
    hist_.resize((size_t) pos);   // a position before the end drops the rejected rows of a window
    hist_.insert(hist_.end(), tokens, tokens + T);
    dump("hc_init", -1, pos, x_, 4 * n * sizeof(float));

    const auto engram_ask = [&](bool first) {
        if (!en.layers.empty() && from < T) engram_issue(tokens + from, T - from, pos + from, from, 1, first);
    };

    const int32_t token = tokens[0];
    bool tail_pending = false, went = false;   // went: the layer's head is out already, behind the last layer's sum
    std::string err;

    // A layer's rows are dequantized into mapped memory that its projection reads, so no copy waits behind the
    // expert copies. The projection of an Engram layer past layer 1 runs one layer ahead, behind that layer's head,
    // while its experts run; the Engram layer's head then only adds the result.
    const auto engram_rows = [&](size_t k) { return engram_rows_of(k, T, err); };
    const auto engram_project = [&](size_t k, int il, void* s) { return engram_project_of(il, T, s, erow_d_[k], eq8_[k], ekv_[k]); };

    // not with STQ experts: they read their rows from normed_, which the layers of the look ahead write
    const bool stq = std::any_of(m_.pack().experts.begin(), m_.pack().experts.end(), [](const ExpertLayer& e) { return layer_is_exl3(e); });
    const bool ghost = core::ExpertTier::lab_ghost() && T <= kMaxT && graphs && !stq;
    ghost_pos_ = pos, ghost_token_ = token, ghost_T_ = T;
    const auto hand_ghost = [&] {
        LayerOps::Ghost& g = ghost_[card_];
        static const bool late = std::getenv("LAB_LATE") != nullptr;
        g.run = ghost ? [](void* s, int il) { return static_cast<Session*>(s)->ghost_run(il); } : (bool (*)(void*, int)) nullptr;
        g.coef_a = coef_a_;
        g.ctx = this, g.x2 = x2_, g.n_x2 = (int) (kHcMult * n), g.coef[0] = coef_f_[0], g.coef[1] = coef_f_[1], g.n_coef = kHcCoef;
        ops_->set_ghost(ghost || late ? &g : nullptr);
    };
    hand_ghost();
    for (int c = card_lo; c < card_hi; ++c) op_[(size_t) c]->set_late(graphs && T > 1);
    int planned = 0;
    for (int c = card_lo; c < card_hi; ++c) {   // lab: LAB_PLAN
        ToCard there(*this, c);
        const bool plan = core::ExpertTier::lab_plan() && graphs && T > 1 && T * g_.n_used <= CardPlan::kMax && lossy_ && lossy_->card_addrs(0) != nullptr && !lossy_->waits_for_reads();
        ops_->set_plan(plan ? ids_ : nullptr);
        ops_->set_two_windows(false);
        if (lossy_) lossy_->set_published(plan);
        planned += plan;
    }
    lab.planned = planned;
    far_ = planned == 2 && m_.far() != nullptr && T <= FarShared::kRows;   // lab: LAB_FAR
    for (int c = card_lo; c < card_hi; ++c) op_[(size_t) c]->set_far(far_ ? m_.far() : nullptr);
    if (far_ && !m_.far()->begin(0, T, stream_)) return fail("deepseek41: the other card's shared experts did not start");
    if (half == Half::Second) {   // lab: the rows of the first card's half wait in a hand-off slot
        if (!hand_off_in(T, {{this, pos, T}})) return false;
        if (drafter_ && drafter_card_ == head_) drafter_->after_staging(stream_);
        if (drafter_ && drafter_card_ == head_ && !carry_feature_slots(*this, T, 0, head_)) return false;
    }
    const int il_end = half == Half::First ? xcut_ : g_.n_layers;
    for (int il = half == Half::Second ? xcut_ : 0; il < il_end; ++il) {
        if (half == Half::First && !went && unwanted()) return false;   // another token than the one guessed
        const int card_run = m_.card_of(il);   // the card current runs this layer
        if (split_ && il == xcut_ && half == Half::Whole) {   // the window crosses to the head card: its last tail, the rows, the taps
            if (tail_pending) {
                if (!run_tail(il - 1, pos, T)) return false;
                tail_pending = false;
            }
            if (!hand_off_rows(T, {{this, pos, T}})) return false;
            // the drafter's rows on the head card must not change while one stage still reads them
            if (drafter_ && drafter_card_ == head_) drafter_->after_staging(stream_on(head_));
            op_[0]->end_window();   // lab: the first card is done: its waiting copies go now, not behind the other card's half
            set_card(head_);
            if (m_.see() != nullptr && lossy_) lossy_->land_reads(), lossy_->publish_held(stream_);
            hand_ghost();
            st = stream_;
            if (far_ && !m_.far()->begin(1, T, stream_)) return fail("deepseek41: the other card's shared experts did not start");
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

        // later Engram layers' reads launch behind the first Engram layer's head so they never contend with it on the SSD queue
        if (!graphs) {
            if (!enqueue_head(il, pos, token, st, false)) return false;
            if (!en.layers.empty() && il == en.layers[efirst_]) engram_ask(false);
            if (il == 0 || (split_ && il == xcut_)) ops_->begin_token(pos, T);
            if (!ops_->routed_experts_staged(il, normed_, ids_, rw_, moe_out_, st, err_)) return false;
            if (!enqueue_tail(il, pos, st)) return false;
        } else {
            if (!went && !run_head(il, pos, token, tail_pending, T)) return false;
            went = false;
            if (!foresee(il, T, st)) return false;   // lab
            if (far_ && (il == 0 || (split_ && il == xcut_)) && !m_.far()->start(card_run)) return fail("deepseek41: the other card's shared experts did not start");
            if (!en.layers.empty() && il == en.layers[efirst_]) engram_ask(false);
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
            size_t deferred_eng = en.layers.size();
            if (half == Half::Whole || il + 1 < il_end) {
                ToCard ahead(*this, m_.card_of(il + 1));   // the projection's rows, scratch and wait stand on the card that runs the layer
                for (size_t k = 0; k < en.layers.size(); ++k) {
                    if (en.layers[k] != il + 1 || !engram_ahead(il + 1)) continue;
                    if (il == 0 && !engram_ready(k)) {
                        // Layer 1's SSD reads may still be in flight: avoid blocking layer 0's MoE dispatch; collect
                        // and launch the projection on eng_st_ once layer 0's GPU/peer/CPU experts are already running.
                        // Queue the same head-to-projection dependency before dispatch, ahead of its CPU join.
                        DS_CUDA(cudaEventRecord(eng_go_, stream_));
                        DS_CUDA(cudaStreamWaitEvent(eng_st_, eng_go_, 0));
                        deferred_eng = k;
                        continue;
                    }
                    if (!engram_rows(k)) return fail(err);
                    DS_CUDA(cudaEventRecord(eng_go_, stream_));
                    DS_CUDA(cudaStreamWaitEvent(eng_st_, eng_go_, 0));
                    if (!engram_project(k, il + 1, eng_st_)) return fail("layer " + std::to_string(il + 1) + " has no Engram tensors");
                    DS_CUDA(cudaEventRecord(eng_ev_[k], eng_st_));
                }
            }
            struct DeferredEngram {
                Session* self;
                size_t k;
                int il_next;
                int T;
                std::string* err;
                bool ran;
                bool failed;
            } def_eng{this, deferred_eng, il + 1, T, &err, false, false};
            const auto run_deferred = [](void* ctx) -> bool {
                auto* d = static_cast<DeferredEngram*>(ctx);
                d->ran = true;
                Session& s = *d->self;
                ToCard ahead(s, s.m_.card_of(d->il_next));
                if (!s.engram_rows_of(d->k, d->T, *d->err)) { d->failed = true; return false; }
                if (!s.engram_project_of(d->il_next, d->T, s.eng_st_, s.erow_d_[d->k], s.eq8_[d->k], s.ekv_[d->k])) {
                    *d->err = "layer " + std::to_string(d->il_next) + " has no Engram tensors";
                    d->failed = true;
                    return false;
                }
                if (cudaEventRecord(s.eng_ev_[d->k], s.eng_st_) != cudaSuccess) {
                    *d->err = "cudaEventRecord(eng_ev_): failed";
                    d->failed = true;
                    return false;
                }
                return true;
            };
            if (deferred_eng < en.layers.size()) ops_->set_routed_overlap(run_deferred, &def_eng);
            struct Next {
                Session* self;
                int il, T;
                int64_t pos;
                int32_t token;
                bool* went;
            } next_layer{this, il + 1, T, pos, token, &went};
            if (head_follows(il + 1, T) && !(half == Half::First && unwanted()))
                ops_->set_next_head([](void* c) { auto* h = static_cast<Next*>(c); return *h->went = h->self->run_head(h->il, h->pos, h->token, true, h->T); }, &next_layer);
            if (names_next(il)) ops_->set_named();
            if (far_ && names_next(il)) {   // lab: the next layer's names, beside this layer's experts
                RouterArgs ra;
                ra.n_expert = g_.n_expert;
                ra.n_embd = (int) n;
                ra.k = g_.n_used;
                ra.weight_scale = g_.weight_scale;
                DS_CUDA(cudaEventRecord(row_ev_[0], stream_));
                DS_CUDA(cudaStreamWaitEvent(row_st_, row_ev_[0], 0));
                router_logits_bf16(normed_, m_.early_gate(il), T, ra, rlogits_, row_st_);
                kernels::route_wants(rlogits_, wf(il + 1, "exp_probs_b.bias"), lossy_ ? lossy_->held_tabs(il + 1 - m_.tier_lo(card_)) : kernels::ResidentTabs{}, T, g_.n_expert,
                                     LayerOps::kEarlyIds, (int32_t*) ops_->early_out(il), row_st_, lossy_ != nullptr);
                DS_CUDA(cudaEventRecord(row_ev_[1], row_st_));
                ops_->set_behind(row_ev_[1]);
            }
            ops_->set_staged_act(normed_);
            const bool routed_ok = T == 1 && !one_row_half(T) ? ops_->routed_and_shared_staged(il, normed_, ids_, rw_, ffn_sum_, sh_out_, st, err_)
                                          : ops_->routed_shared_window(il, T, rw_, ffn_sum_, sh_out_, st, err_);
            ops_->set_routed_overlap(nullptr, nullptr);
            ops_->set_next_head(nullptr, nullptr);
            if (!routed_ok) return def_eng.failed ? fail(err) : false;
            if (deferred_eng < en.layers.size() && !def_eng.ran && !run_deferred(&def_eng)) return fail(err);
        }
    }
    if (half == Half::First) {
        if (tail_pending && !run_tail(xcut_ - 1, pos, T)) return false;
        if (!hand_off_out(T, {{this, pos, T}})) return false;
        op_[0]->end_window();
        return true;
    }
    const auto lab_out = lab::Clock::C::now();
    struct LabEnds {   // LAB_WLOG: the step before its first and behind its last layer
        lab::Clock& c;
        lab::Clock::C::time_point in, out;
        ~LabEnds() {
            const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            if (c.wlog) c.before = ms(in, c.first), c.after = ms(out, lab::Clock::C::now());
        }
    } lab_ends{lab, lab_in, lab_out};
    if (tail_pending && !run_tail(g_.n_layers - 1, pos, T)) return false;
    if (!want_out && !next && !logits_out) {
        for (int c = 0; c < nc_; ++c) { ToCard there(*this, c); op_[(size_t) c]->end_window(); }
        for (int c = 0; c < nc_; ++c) DS_CUDA(core::window_sync::host_sync(stream_on(c)));
        return true;
    }

    // head: collapse with the last FFN's pre-mix, norm, output matrix
    {
        const kernels::PdlScope pdl_head(true, true);
        hc_pre_rms_norm(x_, coef_f_[(g_.n_layers - 1) & 1], kHcCoef,
                        (const float*) m_.tensor("output_norm.weight")->ptr, T, (int) n, g_.rms_eps,
                        dump_dir_.empty() ? nullptr : cur_, normed_, st);
        dump("hc_out", -1, pos, cur_, n * sizeof(float));
        dump("result_norm", -1, pos, normed_, n * sizeof(float));
        const DevTensor* head = m_.tensor("output.weight");
        if (!head || !head->ptr) return fail("deepseek41: missing output.weight");
        if (can_use_vhead(T, logits_out != nullptr)) {
            kernels::native_quantize_q8_1(normed_, head_q8_, (int) n, T, st);
            kernels::q6k_vhead(m_.vhead_proxy(), head->ptr, head_q8_, logits_, (int) n, g_.n_vocab, T, m_.vhead_ws(),
                               st);
            head_vstate_.record(true, T);
        } else {
            dense_f32(*head, normed_, q8_, logits_, (int) n, g_.n_vocab, T, st);
            head_vstate_.record(false, T);
        }
    }
    // lab: ahead of end_window: the promotions it queues are megabytes on the same copy engine
    if ((T > 1 || half == Half::Second) && draw_kernel_ && sampling_.n_drawn > 0)
        DS_CUDA(cudaMemcpyAsync(d_drawn_, h_drawn_, sizeof(DrawnPack), cudaMemcpyHostToDevice, stream_));
    for (int c = card_lo; c < nc_; ++c) { ToCard there(*this, c); op_[(size_t) c]->end_window(); }
    static const bool look_for_nan = std::getenv("LAB_NAN") != nullptr;   // lab
    if ((lossy_ && look_limit() > 0.0f) || look_for_nan) row_sure(logits_, T, (int) g_.n_vocab, h_sure_, st);   // lab
    if (T > 1) {
        if (draw_kernel_) {
            kernels::sample_tokens(logits_, T, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sampling_, am_dev_, st);
        } else {
            argmax_rows(logits_, T, g_.n_vocab, am_dev_, am_ws_, st);
        }
        DS_CUDA(cudaMemcpyAsync(h_next_, am_dev_, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        if (logits_out) DS_CUDA(cudaMemcpyAsync(logits_out, logits_, (size_t) T * g_.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        DS_CUDA(core::window_sync::host_sync(stream_));
        std::copy(h_next_, h_next_ + T, next);
        if (look_for_nan) {
            static long windows = 0, broken = 0;
            bool bad = false;
            for (int r = 0; r < T; ++r) bad = bad || !(h_sure_[r] > 0.0f);
            ++windows, broken += bad;
            for (int c = 0; c < nc_; ++c) { ToCard there(*this, c); op_[(size_t) c]->nan_report(pos, T); }
            if (bad) basalt::log::warn("basalt deepseek41", "lab: the logits of a window of %d rows at position %lld are broken (%ld of %ld windows)", T, (long long) pos, broken, windows);
        }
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
