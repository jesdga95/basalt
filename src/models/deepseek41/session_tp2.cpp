// src/models/deepseek41/session_tp2.cpp - gpu-mode tensor: one host thread runs both ranks' layers.
//
// Rank 1's streams, rows, graphs and layer state stand in cs_[1] (set_card(1) brings them in); nc_ stays 1, so the
// expert tier, the prompt path and the batch see rank 0 alone. A layer is each rank's head graph (with the last layer's
// tail in front of it) and then rank 0's routed experts as in peer mode. The two all-reduces of a layer sit inside the
// graphs: the attention's partial before its expansion, the FFN's (rank 0: the routed sum and its shared half, rank 1:
// its shared half) before the next one. Rank 1's graph goes out first, so it never waits on the host's expert phase.
#include "models/deepseek41/session_internal.hpp"

namespace basalt::models::deepseek41 {

bool Session::tp_init(std::string& err) {
    set_card(1);
    const bool ok = init_card(1, err);
    set_card(0);
    if (!ok) return false;
    kernels::TpLink link = kernels::TpLink::P2P;
    if (!kernels::tp_link_choose(cs_[0].dev, cs_[1].dev, std::string(), link, err)) return false;
    // a window's partials: at most kMaxWindow rows of the residual width (>= 65536 also gives rank 0 a head inbox); the
    // batch windows of several sessions have a pair of their own (session_tp2_batch.cpp)
    const int elems = std::max(65536, kMaxWindow * (int) g_.n_embd);
    if (!kernels::tp_sync_alloc(tp_sync_, cs_[0].dev, cs_[1].dev, elems, 0, link, err)) return false;
    if (!tp_batch_init(link, err)) return false;
    {   // the head's halves: rank 1's logits on its card, rank 0's staging, the event rank 0 waits on
        ToCard r1(*this, 1);
        const size_t half = (size_t) kMaxWindow * (size_t) (g_.n_vocab / 2) * sizeof(float);
        if (!buf(tp_logits1_, half / sizeof(float)) || cudaEventCreateWithFlags(&tp_head_ev_, cudaEventDisableTiming) != cudaSuccess) {
            err = "gpu-mode tensor: out of device memory for rank 1's head";
            return false;
        }
    }
    // the mirror's bounce: the sessions' one when they batch (reads run one at a time on the serving thread)
    tp_bounce_ = tp_batch_bounce(kTpBounce);
    if (!buf(tp_logits0_, (size_t) kMaxWindow * (size_t) (g_.n_vocab / 2)) || (!tp_bounce_ && !buf(tp_bounce_, kTpBounce))) {
        err = "gpu-mode tensor: out of device memory for rank 0's head";
        return false;
    }
    basalt::log::info("basalt deepseek41", "gpu-mode tensor: ranks on CUDA%d and CUDA%d over %s", cs_[0].dev, cs_[1].dev,
                      kernels::tp_link_name(link));
    return true;
}

// A failed window: the abort word releases every wait of the pair, both cards drain, the pair's counters start over.
// The ranks may have written different rows of this window's caches, so the sequence ends here: the next window
// starts at position 0 (a later position is refused as not consecutive).
bool Session::tp_failed() {
    if (!tp_sync_[0].valid()) return true;
    // a failure on the host leaves the other rank's wait spinning until its watchdog: the abort word ends it now, and
    // the recovery below then resets the pair
    kernels::tp_sync_abort(tp_sync_[0]);
    hist_.clear();
    kv_valid_ = 0;
    whole_from_ = 0;
    // the recovery raises the abort word and waits, bounded, for both cards; only then are the streams drained
    std::string e;
    if (!kernels::tp_sync_recover(tp_sync_, 2000, e)) {
        tp_dead_ = true;
        err_ = "deepseek41: gpu-mode tensor: " + e;
        return false;
    }
    for (int c = 1; c >= 0; --c) {
        ToCard there(*this, c);
        (void) cudaStreamSynchronize(stream_);
        (void) cudaStreamSynchronize(mix_st_);
        (void) cudaStreamSynchronize(row_st_);
        (void) cudaStreamSynchronize(eng_st_);
    }
    return true;
}

// A prompt chunk read by rank 0's prompt path (the dense products whole, the experts shared with the peer as in peer
// mode): rank 1 takes rank 0's caches and rolling state, once rank 0's stream has written them.
bool Session::tp_mirror(int64_t from, int64_t positions, std::string& err) {
    // the prompt path's own streams on card 0 as well
    if ((void) cudaSetDevice(cs_[0].dev), cudaDeviceSynchronize() != cudaSuccess) {
        err = "deepseek41: gpu-mode tensor: the prompt read failed";
        return false;
    }
    cudaStream_t s0 = stream_;
    ToCard r1(*this, 1);
    return op_[1]->mirror_from(*op_[0], from, positions, s0, stream_, tp_bounce_, kTpBounce, err);
}

// Each rank's half of the vocabulary: rank 1 collapses, norms and projects its copy of the rows; rank 0, after its own
// half, waits for it and brings its half of each row into logits_ over the link.
bool Session::tp_head(int T) {
    const int n = (int) g_.n_embd, V = (int) g_.n_vocab, Vh = V / 2;
    {
        ToCard r1(*this, 1);
        const DevTensor *w = m_.tensor_rn(1, "output.weight"), *nw = m_.tensor_rn(1, "output_norm.weight");
        if (!w || !nw) return fail("deepseek41: gpu-mode tensor: rank 1 has no head");
        hc_pre_rms_norm(x_, coef_f_[(g_.n_layers - 1) & 1], kHcCoef, (const float*) nw->ptr, T, n, g_.rms_eps, nullptr,
                        normed_, stream_);
        dense_f32(*w, normed_, q8_, tp_logits1_, n, Vh, T, stream_);
        DS_CUDA(cudaEventRecord(tp_head_ev_, stream_));
    }
    const DevTensor* w = m_.tensor_rn(0, "output.weight");
    if (!w) return fail("deepseek41: gpu-mode tensor: rank 0 has no head half");
    dense_f32(*w, normed_, q8_, T == 1 ? logits_ : tp_logits0_, n, Vh, T, stream_);
    if (T > 1)
        DS_CUDA(cudaMemcpy2DAsync(logits_, (size_t) V * 4, tp_logits0_, (size_t) Vh * 4, (size_t) Vh * 4, (size_t) T,
                                  cudaMemcpyDeviceToDevice, stream_));
    // rank 0's copy engine reads rank 1's half (plain device memory, which the peer link reaches; logits_ lives in
    // the session's mapped region of rank 0's pool, which rank 1 cannot address)
    DS_CUDA(cudaStreamWaitEvent(stream_, tp_head_ev_, 0));
    DS_CUDA(cudaMemcpy2DAsync(logits_ + Vh, (size_t) V * 4, tp_logits1_, (size_t) Vh * 4, (size_t) Vh * 4, (size_t) T,
                              cudaMemcpyDefault, stream_));
    head_vstate_.record(false, T);
    return true;
}

// Layer il's tails on both ranks, rank 1's first (its all-reduce waits for rank 0's).
bool Session::tp_tail_both(int il, int64_t pos, int T) {
    {
        ToCard r1(*this, 1);
        if (!run_tail(il, pos, T)) return false;
    }
    return run_tail(il, pos, T);
}

bool Session::step_tp(const int32_t* tokens, int T, int64_t pos, bool want_out, int32_t* next, float* logits_out) {
    const size_t n = (size_t) g_.n_embd;
    struct EndOnFirst {
        Session& s;
        ~EndOnFirst() { s.set_card(0); }
    } end_on_first{*this};
    set_card(0);
    if (tp_dead_ || tp_batch_broken())
        return fail("deepseek41: gpu-mode tensor: the ranks did not recover from a failed window; restart the engine");
    if (!dump_dir_.empty()) return fail("deepseek41: gpu-mode tensor does not dump tensors");
    if (pos > 0 && (int64_t) hist_.size() < pos)
        return fail("positions must be consecutive from 0 (the session keeps one sequence)");
    if (!op_[0]->graph_capable() || !op_[1]->graph_capable()) return fail("deepseek41: gpu-mode tensor runs captured windows");
    if (pos == 0) {
        whole_from_ = 0;
        op_[0]->reset();
        op_[1]->reset();
        if (drafter_) drafter_->reset(dwin_);
    }
    const int from = take_row0(tokens[0], pos) ? 1 : 0;
    const EngramInfo& en = m_.pack().engram;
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
        const std::vector<int32_t> rows((size_t) T, adapter_);
        for (int c = 1; c >= 0; --c) {
            ToCard there(*this, c);
            if (!op_[(size_t) c]->stage_token(pos, T, stream_, se)) return fail(se);
            op_[(size_t) c]->stage_adapters(rows, stream_);
        }
    }
    if (lossy_) lossy_->publish_held(stream_);
    fused_ = true;

    for (int t = from; t < T; ++t) {
        float* row = h_emb_ + (size_t) t * n;
        std::string e;
        if (!m_.embedding_row(tokens[t], row, e)) return fail(e);
    }
    for (int c = 1; c >= 0; --c) {   // both ranks start from the same rows
        ToCard there(*this, c);
        DS_CUDA(cudaMemcpyAsync(cur_, h_emb_, n * T * sizeof(float), cudaMemcpyHostToDevice, stream_));
        if (need_x0()) broadcast_streams(cur_, x_, T, (int) n, stream_);
    }
    hist_.resize((size_t) pos);
    hist_.insert(hist_.end(), tokens, tokens + T);

    const int32_t token = tokens[0];
    bool tail_pending = false;
    std::string err;
    // Rank 1's head goes out right before rank 0's, after rank 0's routed phase of the layer before: launched earlier,
    // its all-reduce would spin on its card through the experts' host phase, where a synchronous copy on that card
    // waits for it (a deadlock the pair's timeout ends).
    bool r1_out = false;
    const auto ahead_at = [&](int l) {
        for (size_t k = 0; k < en.layers.size(); ++k)
            if (en.layers[k] == l && engram_ahead(l)) return k;
        return en.layers.size();
    };
    const auto r1_head = [&](int l, bool prev_tail) {
        ToCard r1(*this, 1);
        if (const size_t k = ahead_at(l); k < en.layers.size() && cudaStreamWaitEvent(stream_, eng_ev_[k], 0) != cudaSuccess)
            return fail("deepseek41: gpu-mode tensor: rank 1 cannot wait for its Engram projection");
        return run_head(l, pos, token, prev_tail, T);
    };
    for (int il = 0; il < g_.n_layers; ++il) {
        if (drafter_ && il == feat_first_on_[0]) drafter_->after_staging(stream_);

        // Engram: the rows are read once into mapped host memory; each rank projects and adds them itself (a layer
        // past the first: projected one layer ahead beside the experts, added in the head)
        for (size_t k = 0; k < en.layers.size(); ++k) {
            if (en.layers[k] != il) continue;
            if (engram_ahead(il)) {   // rank 1 waited before its head went out
                DS_CUDA(cudaStreamWaitEvent(stream_, eng_ev_[k], 0));
                continue;
            }
            if (tail_pending) {
                if (!tp_tail_both(il - 1, pos, T)) return false;
                tail_pending = false;
            }
            if (!engram_rows_of(k, T, err)) return fail(err);
            for (int c = 1; c >= 0; --c) {
                ToCard there(*this, c);
                const DevTensor* gw = m_.tensor_r(c, il, "engram_gate.weight");
                if (!gw || !engram_project_of(il, T, stream_, erow_d_[k], eq8_[k], ekv_[k]))
                    return fail("layer " + std::to_string(il) + " has no Engram tensors on rank " + std::to_string(c));
                EngramArgs ea;
                ea.n_embd = (int) n;
                engram_apply(ekv_[k], (const float*) gw->ptr, nullptr, T, ea, x_, stream_);
            }
        }

        if (!r1_out && !r1_head(il, tail_pending)) return false;
        r1_out = false;
        if (!run_head(il, pos, token, tail_pending, T)) return false;
        if (!en.layers.empty() && il == en.layers[efirst_] && from < T)
            engram_issue(tokens + from, T - from, pos + from, from, 1, false);
        if (il == 0) ops_->begin_token(pos, T);
        tail_pending = true;
        // the next layer's Engram projection beside these experts; rows still on the SSD at layer 0 are taken once its
        // experts are in flight (the routed call's overlap hook), so no read holds their launch up
        struct Ahead {
            Session* s;
            size_t k;
            int il, T;
            std::string err;
            bool ran = false;
        } ahead{this, en.layers.size(), il + 1, T, {}, false};
        const auto project = [](void* ctx) -> bool {
            Ahead& a = *static_cast<Ahead*>(ctx);
            a.ran = true;
            Session& s = *a.s;
            if (!s.engram_rows_of(a.k, a.T, a.err)) return false;
            for (int c = 1; c >= 0; --c) {
                ToCard there(s, c);
                if (cudaEventRecord(s.eng_go_, s.stream_) != cudaSuccess || cudaStreamWaitEvent(s.eng_st_, s.eng_go_, 0) != cudaSuccess ||
                    !s.engram_project_of(a.il, a.T, s.eng_st_, s.erow_d_[a.k], s.eq8_[a.k], s.ekv_[a.k]) ||
                    cudaEventRecord(s.eng_ev_[a.k], s.eng_st_) != cudaSuccess) {
                    a.err = "layer " + std::to_string(a.il) + ": the Engram projection on rank " + std::to_string(c) + " failed";
                    return false;
                }
            }
            return true;
        };
        for (size_t k = 0; k < en.layers.size(); ++k)
            if (en.layers[k] == il + 1 && engram_ahead(il + 1)) ahead.k = k;
        const bool defer = ahead.k < en.layers.size() && il == 0 && !engram_ready(ahead.k);
        if (ahead.k < en.layers.size() && !defer && !project(&ahead)) return fail(ahead.err);
        struct Unhook {   // the hook points at this layer's `ahead`: it is gone before any return
            LayerOps* ops;
            bool on;
            ~Unhook() {
                if (on) ops->set_routed_overlap(nullptr, nullptr);
            }
        } unhook{ops_, defer};
        if (defer) ops_->set_routed_overlap(project, &ahead);
        if (drafter_ && il == feat_last_) {   // every target row of the window is in the drafter's rows
            std::string se;
            DS_CUDA(cudaEventRecord(feat_ev_, stream_));
            staged_ = drafter_->stage(dwin_, pos, T, dfeat_, feat_ev_, se);
            if (!se.empty()) return fail(se);
        }
        ops_->set_staged_act(normed_);
        const bool routed_ok = T == 1 ? ops_->routed_and_shared_staged(il, normed_, ids_, rw_, ffn_sum_, sh_out_, stream_, err_)
                                      : ops_->routed_shared_window(il, T, rw_, ffn_sum_, sh_out_, stream_, err_);
        if (defer) ops_->set_routed_overlap(nullptr, nullptr);
        unhook.on = false;
        if (!routed_ok) return ahead.err.empty() ? false : fail(ahead.err);
        if (defer && !ahead.ran && !project(&ahead)) return fail(ahead.err);
    }
    if (tail_pending && !tp_tail_both(g_.n_layers - 1, pos, T)) return false;
    bool ok = true;
    if (!want_out && !next && !logits_out) {
        op_[0]->end_window();
        DS_CUDA(core::window_sync::host_sync(stream_));
    } else {
        ok = emit_head(T, pos, want_out, next, logits_out);
    }
    {
        ToCard r1(*this, 1);   // rank 1 ended with the last all-reduce, before rank 0's head
        DS_CUDA(core::window_sync::host_sync(stream_));
    }
    if (kernels::tp_sync_timed_out(tp_sync_[0]) || kernels::tp_sync_timed_out(tp_sync_[1]))
        return fail("deepseek41: gpu-mode tensor: a rank waited past its timeout for the other");
    return ok;
}

}  // namespace basalt::models::deepseek41
