// src/models/museglimmer/drafter.cpp - a Muse Glimmer session's drafter (drafter.hpp): the taps of a window's or a chunk's
// rows, their commit to the session's rings, and a block's drafts.
#include "models/museglimmer/drafter.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/spec/dflash2_block.hpp"
#include "models/museglimmer/session_internal.hpp"
#include "models/museglimmer/split_run.hpp"

#include <algorithm>
#include <cmath>

namespace basalt::models::museglimmer {
namespace {

// A tap's rows (bf16 in `act`) through its block of the feature projection, added into `dacc` (tap 0 writes it).
void tap_into(const DraftWeights& w, int j, const float* x, int rows, int E, void* act, float* dacc, float* tmp,
              const wg::Workspace& ws, cudaStream_t s) {
    wg::pack(x, E, E, rows, act, s);
    wg::Call c;
    c.fmt = wg::Format::Nvfp4;
    c.K = E;
    c.m[0] = {w.fc[j].w, w.fc[j].rows, w.fc[j].scale, j == 0 ? dacc : tmp, E};
    wg::gemm(c, act, rows, ws, s);
    if (j > 0) bk::add_scaled(dacc, tmp, nullptr, (int64_t) rows * E, s);
}

// The context of n rows (dacc: their projected taps) into the session's rings at pos .. (pos_dev: pos on the card, for a graph)
void commit_rows(const DraftWeights& w, const Geometry& g, const DraftState& ds, const float* dacc, int n, int64_t pos, void* act,
                 float* k, float* v, const int32_t* cpos, const wg::Workspace& ws, cudaStream_t s, const int32_t* pos_dev) {
    DraftOps ops{w, g, act, nullptr, ws, s};
    wg::norm_pack(dacc, w.hidden_norm, w.g.eps, g.n_embd, n, act, nullptr, s);
    spec::dflash2::context_layers(ops, w.g.layers, draft_shape(g), act, k, v, cpos, n, ds.dk.data(), ds.dv.data(), pos, ds.cells, s,
                                  pos_dev);
}

}  // namespace

void Session::drafter_tap(int j, const float* x, int rows) {
    if (!m_.has_drafter() || (view_ && no_context(*view_))) return;
    DraftScratch& d = x_->draft;
    tap_into(m_.drafter(), j, x, rows, g_.n_embd, d.dact, d.dacc, d.dtmp, x_->ws, stream_);
}

// The later card runs no projection in the split. Its activation holds the last tap and its matrix holds the rest.
void* PromptPath::saved_tap(int j) const {
    return j == kTaps - 1 ? dact_ : wb_ + (size_t) (kTaps - 2 - j) * kChunk * m_->geo().n_embd;
}

void PromptPath::finish_taps(const PromptPath& other, int dev, int rows, cudaStream_t st) {
    const size_t bytes = (size_t) rows * m_->geo().n_embd * sizeof(uint16_t);
    for (int j = 0; j < kTaps; ++j) {
        if (kTapLayers[j] < m_->cut().begin(1)) continue;
        split_check(cudaMemcpyPeerAsync(dact_, m_->device(), other.saved_tap(j), dev, bytes, st), "cudaMemcpyPeerAsync");
        project_tap(j, rows, tmp_, st);
    }
}

// A chunk's taps and its commit run the prompt path's products (the BF16 tensor cores over the weights' values, as its
// attention's): only the drafts depend on them.
void PromptPath::drafter_tap(int j, const float* x, int rows, cudaStream_t st) {
    if (!m_->has_drafter()) return;
    const int E = m_->geo().n_embd;
    // Pack where the residual lives. Only the BF16 input to the projection crosses the split.
    if (defer_taps_) {
        wg::pack(x, E, E, rows, saved_tap(j), st);
        return;
    }
    wg::pack(x, E, E, rows, dact_, st);
    if (main_) {
        int dev = 0;
        split_check(cudaGetDevice(&dev), "cudaGetDevice");
        split_check(cudaMemcpyPeerAsync(main_->dact_, m_->device(), dact_, dev, (size_t) rows * E * sizeof(uint16_t), st), "cudaMemcpyPeerAsync");
        split_check(cudaEventRecord(tap_sent_, st), "cudaEventRecord");
        {
            const core::OnDevice on(m_->device());
            split_check(cudaStreamWaitEvent(main_st_, tap_sent_, 0), "cudaStreamWaitEvent");
            main_->project_tap(j, rows, main_->dacc_, main_st_);
            split_check(cudaEventRecord(tap_used_, main_st_), "cudaEventRecord");
        }
        split_check(cudaStreamWaitEvent(st, tap_used_, 0), "cudaStreamWaitEvent");
        return;
    }
    project_tap(j, rows, dacc_, st);
}

void PromptPath::project_tap(int j, int rows, float* sum, cudaStream_t st) {
    const int E = m_->geo().n_embd;
    // the chunk's MLP output is spent once its layer has ended
    product(m_->drafter().fc[j], j == 0 ? sum : mlp_, E, dact_, rows, st);
    if (j > 0) bk::add_scaled(sum, mlp_, nullptr, (int64_t) rows * E, st);
}

void PromptPath::draft_commit(DraftState& ds, int rows, int64_t pos0, cudaStream_t st, bool earlier) {
    if (!m_->has_drafter()) return;
    const Geometry& g = m_->geo();
    const DraftWeights& w = m_->drafter();
    struct Ops {   // spec::dflash2::context_layers' products: the prompt path's
        PromptPath& p;
        const DraftWeights& w;
        int64_t kd;
        cudaStream_t s;
        spec::dflash2::LayerVecs layer(int l) const {
            const DraftLayer& L = w.layers[(size_t) l];
            return {L.attn_norm, L.ffn_norm, L.q_norm, L.k_norm, L.base_a, L.base_f};
        }
        void kv(int l, const void* a, float* k, float* v, int n) {
            p.product(w.layers[(size_t) l].k, k, kd, a, n, s);
            p.product(w.layers[(size_t) l].v, v, kd, a, n, s);
        }
    };
    const int64_t kd = (int64_t) w.g.n_kv * w.g.hd;
    Ops ops{*this, w, kd, st};
    // A chunk may hold more rows than the ring has cells: two of them would write one cell in one launch, in no order.
    const int64_t skip = std::max<int64_t>(0, rows - ds.cells);
    rows -= (int) skip;
    pos0 += skip;
    upload_positions(cpos_h_, cpos_, rows, pos0, st);
    // The norm consumes the earlier sum before the context layers reuse its rows.
    wg::norm_pack((earlier ? tmp_ : dacc_) + skip * g.n_embd, w.hidden_norm, w.g.eps, g.n_embd, rows, dact_, nullptr, st);
    spec::dflash2::context_layers(ops, w.g.layers, draft_shape(g), dact_, tmp_, tmp_ + (size_t) rows * kd, cpos_, rows, ds.dk.data(),
                                  ds.dv.data(), pos0, ds.cells, st);
    note_commit(ds, pos0, rows);
}

void Session::draft_commit(const float* dacc, int n, int64_t pos, cudaStream_t s) {
    if (!ds_) return;
    DraftScratch& d = x_->draft;
    upload_positions(ds_->cpos_h, d.cpos, n, pos, s);
    const auto commit = [&](const int32_t* pos_dev) {
        commit_rows(m_.drafter(), g_, *ds_, dacc, n, pos, d.dact, d.dk, d.dv, d.cpos, x_->ws, s, pos_dev);
    };
    // a graph keeps the sum it was captured on: the scratch's own
    if (graphs_drafts() && !view_ && s == stream_ && dacc == d.dacc) run_solo(commit_graphs_[n], d, n, 0, [&] { commit(d.cpos); });
    else commit(nullptr);
    note_commit(*ds_, pos, n);
}

// Direct the first time (kernels load lazily), then captured, then replayed. A graph that fails has written nothing the direct pass
// does not write again.
void Session::run_solo(SoloGraph& gr, const DraftScratch& d, int rows, int n, const std::function<void()>& body, int cap) {
    if (!gr.holds(*ds_, &d, rows, n, cap)) gr.bind(*ds_, &d, rows, n, cap);
    if (gr.failed || !gr.warm) {
        gr.warm = true;
        body();
        return;
    }
    std::string err;
    bool ok = gr.graph.valid();
    if (!ok && gr.graph.begin(stream_, err)) {
        body();
        ok = gr.graph.end(stream_, err);
    }
    if (ok && gr.graph.launch(stream_, err)) return;
    (void) cudaGetLastError();
    basalt::log::warn("basalt museglimmer", "no graph for the drafter's pass of %d rows, launched direct: %s", rows, err.c_str());
    gr.failed = true;
    gr.graph = core::CapturedGraph();
    body();
}

void Session::drop_draft_graphs() {
    block_graph_ = SoloGraph();
    commit_graphs_.clear();
}

void Session::cap_record_draft_begin(cudaStream_t s) {
    if (!cap_auto() || !cap_ev_[0]) return;
    cudaEventRecord(cap_ev_[0], s);
    cap_draft_cap_ = cap_nodes();
    cap_draft_pending_ = true;
}

void Session::cap_record_draft_end(cudaStream_t s) {
    if (!cap_auto() || !cap_ev_[1] || !cap_draft_pending_) return;
    cudaEventRecord(cap_ev_[1], s);
}

// A tree window's verify elapsed, paired with the draft that fed it. The cap change takes effect for
// the next draft only, and the draft graphs are dropped so no replay uses a graph captured for
// another cap. Runs between windows, after the window's sync, so no graph is in flight.
// Timings are stream-event elapsed times (draft: draft_begin..draft_end on the draft stream;
// verify: forward..draw on the session stream), i.e. device-cycle time including stream idle gaps
// between enqueued phases, excluding host time after the sync (compaction, token handling).
void Session::cap_observe_verify(int accepted, int offered, double verify_ms, double draft_ms, int draft_cap) {
    if (!cap_auto() || draft_ms < 0.0 || draft_cap == 0 || verify_ms < 0.0) return;
    TreeCapObservation o;
    o.cap = draft_cap;
    o.accepted_draft = accepted;
    o.offered = offered;
    o.draft_ms = draft_ms;
    o.verify_ms = verify_ms;
    const int next = cap_ctl_.observe(o);
    if (next != draft_cap) drop_draft_graphs();
    for (const TreeCapEvent& e : cap_ctl_.take_events()) {
        basalt::log::info("basalt museglimmer",
                          "tree-nodes auto: cap %d -> %d (%.1f -> %.1f tok/s, %+0.1f%%, %d windows)",
                          e.old_cap, e.new_cap, e.prior_rate, e.observed_rate, e.delta_pct, e.windows);
    }
}

void Session::draft_reset(int64_t pos) {
    if (!ds_) return;
    if (pos == 0) drop_draft_graphs();   // an emptied slot's rings may be given back
    note_reset(*ds_, pos);
}

// One block after `anchor`, the token at `pos`: a pass of one block (batch_draft.cpp).
model::Result Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    Session* self = this;
    return draft_blocks(&self, &anchor, &pos, &n, 1);
}

model::Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    n = 0;
    if (!ds_) return {model::Status::NotImplemented, "museglimmer: the pack has no drafter"};
    DraftState& ds = *ds_;
    if (ds.pending == 0) return {};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        ds.clear_offer();
        return {model::Status::Error, "museglimmer: the drafter failed"};
    }
    if (cap_auto() && cap_draft_pending_ && cap_ev_[0] && cap_ev_[1]) {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, cap_ev_[0], cap_ev_[1]) == cudaSuccess && ms >= 0.0f) cap_draft_ms_ = (double) ms;
        cap_draft_pending_ = false;
    }
    if (ds.tree_ready) {
        // a solo window: the whole tree (a row costs a window about 1% of a plain step's time, less than a node far down
        // a likely path is worth), its nodes marked as a tree's by the chance 2: the window takes them all, and its verify
        // reports the kept path's length, as deep as the tree goes
        const bk::DraftTree& tr = *ds.tree_h;
        n = std::min({tr.n_nodes, max_n + 1, ds.pending + 1}) - 1;
        for (int i = 0; i < n; ++i) {
            ids[i] = tr.tokens[i + 1];
            conf[i] = 2.0f;
        }
        ds.tree_offered = n;
        ds.pending = 0;
        return {};
    }
    n = std::min(ds.pending, max_n);
    for (int i = 0; i < n; ++i) {
        ids[i] = ds.ids_h[i];
        conf[i] = ds.conf_h[i];
    }
    ds.pending = 0;
    return {};
}

}  // namespace basalt::models::museglimmer
