// src/models/deepseek41/session_tp2_batch.cpp - gpu-mode tensor: a batch window of several sessions on both ranks.
//
// The batch window of session_batch.cpp (every row through the dense products, each segment's attention through its own
// session's layer state) with the solo window's tensor split (session_tp2.cpp): each rank runs every layer on its own
// copy of the window rows with its half of the heads and of the shared expert, the two all-reduces of a layer sum the
// partials, and the routing and the routed experts are rank 0's (the second card a peer of its tier). Rank 1's part of
// a layer (the last layer's tail, then this layer's head) goes out right before rank 0's, after rank 0's routed phase
// of the layer before, as in the solo window: an all-reduce issued earlier would spin on its card through the experts'
// host phase. The head runs whole on rank 0, which holds the whole output matrix.
//
// The windows run directly (no graphs: measured, a window waits on the cards, not on the launches, and a card's graphs
// would take expert slots) on one all-reduce pair every session's batch windows share.
#include "models/deepseek41/session_internal.hpp"

#include <cstdint>
#include <cstdlib>
#include <functional>

namespace basalt::models::deepseek41 {

namespace {

struct TpBatchStore {
    kernels::TpSync pair[2];
    bool dead = false;   // the pair did not recover from a failed window
    int dev[2] = {0, 0};
    void* bounce = nullptr;   // the prompt mirror's bounce (rank 0's card), one for every session
    ~TpBatchStore() {
        if (bounce) {
            cudaSetDevice(dev[0]);
            cudaFree(bounce);
        }
        if (pair[0].valid()) kernels::tp_sync_free(pair);
    }
};

}  // namespace

bool Session::tp_batch_init(kernels::TpLink link, std::string& err) {
    std::shared_ptr<void>& slot = m_.tp_batch_store();
    if (slot || m_.sessions() < 2) return true;
    auto st = std::make_shared<TpBatchStore>();
    st->dev[0] = cs_[0].dev;
    st->dev[1] = cs_[1].dev;
    const int elems = std::max(65536, m_.batch_rows() * (int) g_.n_embd);
    if (!kernels::tp_sync_alloc(st->pair, cs_[0].dev, cs_[1].dev, elems, 0, link, err)) return false;
    slot = st;
    return true;
}

uint8_t* Session::tp_batch_bounce(size_t bytes) {
    auto* st = static_cast<TpBatchStore*>(m_.tp_batch_store().get());
    if (!st) return nullptr;
    if (!st->bounce) {
        core::OnDevice here(st->dev[0]);
        if (cudaMalloc(&st->bounce, bytes) != cudaSuccess) {
            st->bounce = nullptr;
            return nullptr;
        }
    }
    return (uint8_t*) st->bounce;
}

bool Session::tp_batch_usable() const {
    const auto* st = static_cast<const TpBatchStore*>(m_.tp_batch_store().get());
    return st && !st->dead;
}

bool Session::tp_batch_timed_out() const {
    const auto* st = static_cast<const TpBatchStore*>(m_.tp_batch_store().get());
    return st && (kernels::tp_sync_timed_out(st->pair[0]) || kernels::tp_sync_timed_out(st->pair[1]));
}

bool Session::tp_batch_broken() const {
    const auto* st = static_cast<const TpBatchStore*>(m_.tp_batch_store().get());
    return st && st->dead;
}

void Session::tp_batch_lost(model::BatchSession* const* segs, int n) {
    if (auto* st = static_cast<TpBatchStore*>(m_.tp_batch_store().get())) {
        std::string e;
        kernels::tp_sync_abort(st->pair[0]);   // a wait still spinning ends now; the recovery resets the pair
        if (!kernels::tp_sync_recover(st->pair, 2000, e)) {
            st->dead = true;
            // the shared rows may still be in use on a card: no session's window runs again (solo ones too)
            basalt::log::error("basalt deepseek41", "gpu-mode tensor: the batch windows' pair did not recover (%s): restart the engine", e.c_str());
        }
    }
    (void) tp_failed();   // the leader's own pair, and both its cards drained
    for (int i = 0; i < n; ++i) {
        Session* s = static_cast<Session*>(segs[i]);
        s->hist_.clear();
        s->kv_valid_ = 0;
        s->whole_from_ = 0;
    }
}

bool Session::batch_layers_tp(const model::BatchView& v) {
    const size_t n = (size_t) g_.n_embd;
    const int R = v.w.rows, L = g_.n_layers;
    const auto seg = [&](int i) { return static_cast<Session*>(v.ss[i]); };
    const auto row0 = [&](int i) { return (size_t) v.w.segs[(size_t) i].row0; };
    const auto rows = [&](int i) { return v.w.segs[(size_t) i].rows; };
    const EngramInfo& en = m_.pack().engram;
    auto* store = static_cast<TpBatchStore*>(m_.tp_batch_store().get());
    if (!store || store->dead) return fail("deepseek41: gpu-mode tensor: no batch windows");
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
    std::string err;
    set_card(0);
    if (lossy_) lossy_->publish_held(stream_);   // ahead of the window's first router
    // the rows' positions on each rank, once a window
    const int32_t* wpos[2] = {nullptr, nullptr};
    {
        int32_t p[kMaxRows], ad[kMaxRows];
        for (int i = 0; i < v.n; ++i)
            for (int t = 0; t < rows(i); ++t) p[row0(i) + (size_t) t] = (int32_t) (v.reqs[i].pos + t), ad[row0(i) + (size_t) t] = seg(i)->adapter_;
        for (int c = 1; c >= 0; --c) {
            ToCard there(*this, c);
            wpos[c] = op_[(size_t) c]->window_positions(p, R, stream_);
            op_[(size_t) c]->stage_adapters({ad, (size_t) R}, stream_);
        }
    }
    LayerOps* segs[2][kMaxRows];
    int r0[kMaxRows], nr[kMaxRows];
    for (int i = 0; i < v.n; ++i) {
        segs[0][i] = seg(i)->op_[0].get();
        segs[1][i] = seg(i)->op_[1].get();
        r0[i] = (int) row0(i);
        nr[i] = rows(i);
    }

    // The Engram rows of the next layer's segments, read while this layer's experts run (the routed phase's overlap
    // hook), as the solo window projects them; a layer whose rows were not read ahead reads them before its parts.
    // The hook then sends rank 1's part of the next layer: its launches leave the host's path between this layer's
    // experts and rank 0's next part (rank 1's all-reduce waits on its card for rank 0's; its stream is non-blocking,
    // so no synchronous copy of the expert phase waits for it).
    struct Rows {
        const model::BatchView* v;
        size_t k;
        bool ran = false;
        std::string err;
        std::function<bool()> early;   // rank 1's next part, sent beside the experts
        bool early_ran = false;
    };
    std::vector<uint8_t> rows_read(en.layers.size(), 0), r1_sent((size_t) L + 1, 0);
    const auto read_rows = [](void* ctx) -> bool {
        Rows& r = *static_cast<Rows*>(ctx);
        r.ran = true;
        for (size_t i = 0; r.k != SIZE_MAX && i < (size_t) r.v->n; ++i)
            if (!static_cast<Session*>(r.v->ss[i])->engram_rows_of(r.k, r.v->w.segs[i].rows, r.err)) return false;
        if (r.early) {
            r.early_ran = true;
            if (!r.early()) return false;
        }
        return true;
    };

    // The current rank's tail of layer il - 1 and its head of layer il (il == L: the last tail only); rank 0's ends with
    // the routed phase of layer il.
    std::function<bool(int)> part;
    part = [&](int il) -> bool {
        const int c = card_;
        void* st = stream_;
        const kernels::TpSync& pair = store->pair[c];
        const auto tail = [&]() -> bool {   // rank 0: its routed sum with its shared half; rank 1: its shared half
            kernels::tp_allreduce_f32(c == 0 ? ffn_sum_ : sh_out_, ffn_sum_, R * (int) n, pair, st);
            hc_post(ffn_sum_, x2_, coef_f_[(il - 1) & 1], kHcCoef, R, (int) n, x_, st);
            ops_->adapt_window(il - 1, At::Stream, x_, x_, R, st);
            return true;
        };
        if (il == L) {
            if (c == 1) {   // rank 1 is done: the head is rank 0's
                kernels::tp_allreduce_f32(sh_out_, ffn_sum_, R * (int) n, pair, st);
                return true;
            }
            return tail();
        }
        const float* pre_prev = il > 0 ? coef_f_[(il - 1) & 1] : nullptr;
        float* coef_f = coef_f_[il & 1];
        // the mixes and the norm before the attention
        const auto pre = [&]() -> bool {
            DS_CUDA(cudaEventRecord(mix_ev_[0], stream_));
            if (pre_prev) {
                hc_pre_rms_norm(x_, pre_prev, kHcCoef, wf(il, "attn_norm.weight"), R, (int) n, g_.rms_eps, nullptr, normed_, st);
            } else {
                if (engram_at(0))
                    for (int t = 0; t < R; ++t) copy_rows(x_ + (size_t) t * kHcMult * n, cur_ + (size_t) t * n, (int) n, st);
                rms_norm(cur_, wf(il, "attn_norm.weight"), R, (int) n, g_.rms_eps, normed_, st);
            }
            DS_CUDA(cudaStreamWaitEvent(mix_st_, mix_ev_[0], 0));
            if (!pre_prev && !need_x0()) broadcast_streams(cur_, x_, R, (int) n, mix_st_);
            hc_mixes(x_, wf(il, "hc_attn_fn.weight"), wf(il, "hc_attn_scale.weight"), wf(il, "hc_attn_base.weight"), R, hca, hc_ws_,
                     coef_a_, mix_st_);
            DS_CUDA(cudaEventRecord(mix_ev_[1], mix_st_));
            return true;
        };
        {
            if (il > 0 && !tail()) return false;
            for (size_t k = 0; k < en.layers.size(); ++k) {
                if (en.layers[k] != il) continue;
                const DevTensor* gw = m_.tensor_r(c, il, "engram_gate.weight");
                if (!gw) return fail("layer " + std::to_string(il) + " has no Engram tensors on rank " + std::to_string(c));
                EngramArgs ea;
                ea.n_embd = (int) n;
                for (int i = 0; i < v.n; ++i) {
                    Session* s = seg(i);
                    // this session's rank projects (its weights), into the card's shared Engram scratch
                    if (!engram_project_of(il, rows(i), st, s->erow_d_on(k, c), s->eq8_on(k, c), s->ekv_on(k, c)))
                        return fail("layer " + std::to_string(il) + " has no Engram tensors on rank " + std::to_string(c));
                    engram_apply(s->ekv_on(k, c), (const float*) gw->ptr, nullptr, rows(i), ea, x_ + row0(i) * kHcMult * n, st);
                }
            }
            if (drafter_ && c == 0) {   // the drafter's taps are rank 0's rows
                if (il == feat_first_on_[0]) drafter_->after_staging(stream_);
                if (const int slot = drafter_->feature_slot(il); slot >= 0)
                    for (int i = 0; i < v.n; ++i)
                        dspark_hc_mean(x_ + row0(i) * kHcMult * n, rows(i), (int) n, seg(i)->dfeat_on(0) + (size_t) slot * n,
                                       drafter_->feature_floats(), st);
            }
            if (!pre()) return false;
        }
        if (!op_[(size_t) c]->attention_rows(il, v.n, segs[c], r0, nr, R, wpos[c], normed_, attn_out_, st, err_)) return false;
        // each rank's half of the heads' projection summed on both (the same bits on each); then the FFN's mixes and
        // norm, the router and the shared expert
        const auto post = [&]() -> bool {
            kernels::tp_allreduce_f32(attn_out_, attn_out_, R * (int) n, pair, st);
            DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[1], 0));
            hc_post(attn_out_, x_, coef_a_, kHcCoef, R, (int) n, x2_, st);
            DS_CUDA(cudaEventRecord(mix_ev_[2], stream_));
            DS_CUDA(cudaStreamWaitEvent(mix_st_, mix_ev_[2], 0));
            hc_mixes(x2_, wf(il, "hc_ffn_fn.weight"), wf(il, "hc_ffn_scale.weight"), wf(il, "hc_ffn_base.weight"), R, hca, hc_ws_,
                     coef_f, mix_st_);
            DS_CUDA(cudaEventRecord(mix_ev_[3], mix_st_));
            hc_pre_rms_norm(x2_, coef_a_, kHcCoef, wf(il, "ffn_norm.weight"), R, (int) n, g_.rms_eps, nullptr, normed_, st);
            if (c == 1) {   // rank 1 adds its half of the shared expert; the routing is rank 0's
                DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[3], 0));
                return ops_->shared_expert_window(il, R, normed_, sh_out_, st, err_);
            }
            DS_CUDA(cudaEventRecord(row_ev_[0], stream_));
            DS_CUDA(cudaStreamWaitEvent(row_st_, row_ev_[0], 0));
            if (!ops_->stage_rows(R, normed_, row_st_, err_)) return false;
            DS_CUDA(cudaEventRecord(row_ev_[1], row_st_));
            if (lossy_) {   // the lossy routing flags: the experts the GPUs hold, as a solo window routes
                ra.held = lossy_->held_tabs(il - m_.tier_lo(0));
                ra.prior = lossy_->route_prior();
            }
            route_tokens(m_, il, normed_, wf(il, "exp_probs_b.bias"), R, ra, rlogits_, ids_, rw_, st);
            if (lossy_ && lossy_->route_tail_skip() > 0)
                kernels::route_tail_skip(ids_, rw_, ra.held, R * g_.n_used, g_.n_used, lossy_->route_tail_skip(), g_.n_expert,
                                         lossy_->route_counts(), st);
            DS_CUDA(cudaStreamWaitEvent(stream_, row_ev_[1], 0));
            ops_->stage_ids(R, ids_, st);
            if (!ops_->shared_expert_window(il, R, normed_, sh_out_, st, err_)) return false;
            DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[3], 0));
            return true;
        };
        if (!post()) return false;
        if (c == 1) return true;
        if (il == 0) ops_->begin_token(v.reqs[0].pos, R);
        if (drafter_ && il == feat_last_) {
            // the drafter stages one session's rows beside the window (it holds one staging); the others' go in when
            // they next draft (flush_features), as in the batch window of one card
            Session* s = seg(v.n - 1);
            std::string se;
            DS_CUDA(cudaEventRecord(s->feat_ev_on(0), stream_));
            s->staged_ = drafter_->stage(s->dwin_, v.reqs[v.n - 1].pos, rows(v.n - 1), s->dfeat_on(0), s->feat_ev_on(0), se);
            if (!se.empty()) return fail(se);
        }
        Rows ahead{&v, SIZE_MAX, false, {}, nullptr, false};
        for (size_t k = 0; k < en.layers.size(); ++k)
            if (en.layers[k] == il + 1) ahead.k = k;
        ahead.early = [&, next = il + 1]() {
            ToCard r1(*this, 1);
            return part(next);
        };
        struct Unhook {   // the hook points at this layer's `ahead`: gone before any way out, an exception's too
            LayerOps* ops;
            bool on;
            ~Unhook() {
                if (on) ops->set_routed_overlap(nullptr, nullptr);
            }
        } unhook{ops_, true};
        ops_->set_routed_overlap(read_rows, &ahead);
        ops_->set_staged_act(normed_);
        const bool ok = ops_->routed_shared_window(il, R, rw_, ffn_sum_, sh_out_, st, err_);
        {
            ops_->set_routed_overlap(nullptr, nullptr);
            unhook.on = false;
            if (ok && !ahead.ran && ahead.k != SIZE_MAX) {   // the hook did not run: the rows now, rank 1 in the loop
                ahead.early = nullptr;
                if (!read_rows(&ahead)) return fail(ahead.err.empty() ? err_ : ahead.err);
            }
            if (!ahead.err.empty()) return fail(ahead.err);
            if (!ok && ahead.early_ran) return false;
            if (ahead.k != SIZE_MAX) rows_read[ahead.k] = 1;
            if (ahead.early_ran) r1_sent[(size_t) il + 1] = 1;
        }
        return ok;
    };

    for (int il = 0; il <= L; ++il) {
        // the host's part first: this layer's Engram rows of every segment not read ahead, which both ranks project
        for (size_t k = 0; il < L && k < en.layers.size(); ++k)
            if (en.layers[k] == il && !rows_read[k])
                for (int i = 0; i < v.n; ++i)
                    if (!seg(i)->engram_rows_of(k, rows(i), err)) return fail(err);
        if (!r1_sent[(size_t) il]) {
            ToCard r1(*this, 1);
            if (!part(il)) return false;
        }
        if (!part(il)) return false;
    }
    {   // rank 1 ended with the last all-reduce: the batch stream's sync covers it
        ToCard r1(*this, 1);
        DS_CUDA(cudaEventRecord(tp_head_ev_, stream_));
    }
    DS_CUDA(cudaStreamWaitEvent(stream_, tp_head_ev_, 0));
    void* st = stream_;
    hc_pre(x_, coef_f_[(L - 1) & 1], kHcCoef, R, (int) n, cur_, st);
    rms_norm(cur_, (const float*) m_.tensor("output_norm.weight")->ptr, R, (int) n, g_.rms_eps, normed_, st);
    if (!run_batch_head(v, R, st)) return false;
    op_[0]->end_window();
    return true;
}

}  // namespace basalt::models::deepseek41
