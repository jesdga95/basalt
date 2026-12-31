// src/models/museglimmer/drafter.cpp - a Muse Glimmer session's drafter (drafter.hpp): the taps of a window's or a chunk's
// rows, their commit to the session's rings, and a block's drafts.
#include "models/museglimmer/drafter.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/spec/dflash2_block.hpp"
#include "models/museglimmer/drafter_device.hpp"
#include "models/museglimmer/session_internal.hpp"
#include "models/museglimmer/split_run.hpp"

#include <algorithm>
#include <cmath>

namespace basalt::models::museglimmer {
namespace {

// A tap's rows through its block of the feature projection, added into `dacc` (tap 0 writes it).
// STQ_PAIR1 takes FP32 `x` directly without packing to BF16; NVFP4 packs into `act` first.
void tap_into(const DraftWeights& w, int j, const float* x, int rows, int E, void* act, float* dacc, float* tmp,
              const wg::Workspace& ws, const StqDecodeScratch* stq, cudaStream_t s) {
    float* out = j == 0 ? dacc : tmp;
    if (w.stq_fc[j].blob) {
        stq_dense_gemm(dense_of(w.stq_fc[j]), x, false, out, E, rows, *stq, s);
    } else {
        wg::pack(x, E, E, rows, act, s);
        wg::Call c;
        c.fmt = wg::Format::Nvfp4;
        c.K = E;
        c.m[0] = {w.fc[j].w, w.fc[j].rows, w.fc[j].scale, out, E};
        wg::gemm(c, act, rows, ws, s);
    }
    if (j > 0) bk::add_scaled(dacc, tmp, nullptr, (int64_t) rows * E, s);
}

// The context of n rows (dacc: their projected taps) into the session's rings at pos .. (pos_dev: pos on the card, for a graph)
void commit_rows(const DraftWeights& w, const Geometry& g, const DraftState& ds, const float* dacc, int n, int64_t pos, void* act,
                 float* k, float* v, const int32_t* cpos, const wg::Workspace& ws, const StqDecodeScratch* stq, cudaStream_t s,
                 const int32_t* pos_dev) {
    bk::PdlScope pdl(w.has_stq, true);
    DraftOps ops{w, g, act, nullptr, ws, s, nullptr, stq};
    wg::norm_pack(dacc, w.hidden_norm, w.g.eps, g.n_embd, n, act, nullptr, s);
    spec::dflash2::context_layers(ops, w.g.layers, draft_shape(g), act, k, v, cpos, n, ds.dk.data(), ds.dv.data(), pos, ds.cells, s,
                                  pos_dev);
}

// A prompt chunk's context in slices of one window-gemm group (the same arithmetic as decode rows, on either card).
void commit_slices(const DraftWeights& w, const Geometry& g, const void* act, float* k, float* v, const int32_t* cpos, int rows,
                   int64_t pos0, DraftState& ds, const wg::Workspace& ws, cudaStream_t s) {
    const int E = g.n_embd;
    const spec::dflash2::Shape shp = draft_shape(g);
    DraftOps ops{w, g, nullptr, nullptr, ws, s};
    const int step = kernels::wgemm::kRows;
    for (int l = 0; l < w.g.layers; ++l) {
        for (int r0 = 0; r0 < rows; r0 += step) {
            const int n = std::min(step, rows - r0);
            ops.kv(l, static_cast<const uint16_t*>(act) + (size_t) r0 * (size_t) E, k, v, n);
            kernels::attn_qk_prepare(nullptr, k, v, nullptr, ops.layer(l).k_norm, shp.eps, shp.rope, cpos + (size_t) r0 * 3, n, 0,
                                     shp.n_kv, nullptr, ds.dk[(size_t) l], ds.dv[(size_t) l], pos0 + r0, s, shp.head_dim, false,
                                     ds.cells);
        }
    }
}

}  // namespace

void Session::drafter_tap(int j, const float* x, int rows) {
    if (!m_.has_drafter() || (view_ && no_context(*view_))) return;
    DraftScratch& d = x_->draft;
    tap_into(m_.drafter(), j, x, rows, g_.n_embd, d.dact, d.dacc, d.dtmp, x_->ws, &x_->stq, stream_);
}

void Session::drafter_tap_into(int j, const float* x, int rows, void* act, float* dacc, float* tmp, const wg::Workspace& ws,
                               cudaStream_t st, const StqDecodeScratch* stq) {
    if (!m_.has_drafter()) return;
    tap_into(m_.drafter(), j, x, rows, g_.n_embd, act, dacc, tmp, ws, stq ? stq : &x_->stq, st);
}

// The later card runs no projection in the split. Its activation holds the last tap and its matrix holds the rest.
void* PromptPath::saved_tap(int j) const {
    return j == kTaps - 1 ? dact_ : wb_ + (size_t) (kTaps - 2 - j) * kCheckpointGrid * m_->geo().n_embd;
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
    if (!main_ && m_->drafter().stq_fc[j].blob) {
        project_tap(j, rows, dacc_, st, x);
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

void PromptPath::project_tap(int j, int rows, float* sum, cudaStream_t st, const float* x_f32) {
    const int E = m_->geo().n_embd;
    // the chunk's MLP output is spent once its layer has ended
    float* out = j == 0 ? sum : mlp_;
    if (m_->drafter().stq_fc[j].blob)
        stq_product(m_->drafter().stq_fc[j], out, E, x_f32 ? static_cast<const void*>(x_f32) : dact_, rows, st, x_f32 == nullptr);
    else product(m_->drafter().fc[j], out, E, dact_, rows, st);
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
            const DraftLayer& L = w.layers[(size_t) l];
            if (L.stq_k.blob) p.stq_product(L.stq_k, k, kd, a, n, s);
            else p.product(L.k, k, kd, a, n, s);
            if (L.stq_v.blob) p.stq_product(L.stq_v, v, kd, a, n, s);
            else p.product(L.v, v, kd, a, n, s);
        }
    };
    const int64_t kd = (int64_t) w.g.n_kv * w.g.hd;
    Ops ops{*this, w, kd, st};
    // A chunk may hold more rows than the ring has cells: two of them would write one cell in one launch, in no order.
    const int64_t skip = std::max<int64_t>(0, rows - ds.cells);
    rows -= (int) skip;
    pos0 += skip;
    if (m_->drafter_offloaded()) {
        DrafterOffload& off = *m_->offload();
        DrafterOffload::PromptScratch& ps = off.prompt;
        const int E = g.n_embd;
        if (ps.stage_used) {
            if (const cudaError_t e = cudaEventSynchronize(ps.free); e != cudaSuccess) off.fail("waiting for prompt staging", e);
            ps.stage_used = false;
        }
        if (off.failed()) return;
        const size_t off_pos = ((size_t) kChunk * (size_t) E * 4 + 255) & ~size_t{255};
        int32_t* ph = reinterpret_cast<int32_t*>(ps.stage_h + off_pos);
        for (int i = 0; i < rows; ++i) ph[i * 3] = ph[i * 3 + 1] = ph[i * 3 + 2] = (int32_t) (pos0 + i);
        const size_t row_bytes = (size_t) rows * (size_t) E * 2;
        {
            const core::OnDevice on(m_->device());
            wg::norm_pack((earlier ? tmp_ : dacc_) + skip * g.n_embd, w.hidden_norm, w.g.eps, E, rows, dact_, nullptr, st);
            if (const cudaError_t e = cudaMemcpyAsync(ps.stage_h, dact_, row_bytes, cudaMemcpyDeviceToHost, st);
                e != cudaSuccess || cudaEventRecord(ps.ready, st) != cudaSuccess) {
                off.fail("copying the prompt's normed taps", cudaGetLastError());
                return;
            }
        }
        const core::OnDevice on(off.device);
        cudaError_t e = cudaStreamWaitEvent(off.stream, ps.ready, 0);
        if (e == cudaSuccess) e = cudaMemcpyAsync(ps.dact, ps.stage_h, row_bytes, cudaMemcpyHostToDevice, off.stream);
        if (e == cudaSuccess) e = cudaMemcpyAsync(ps.cpos, ph, (size_t) rows * 3 * 4, cudaMemcpyHostToDevice, off.stream);
        if (e == cudaSuccess) e = cudaEventRecord(ps.free, off.stream);
        if (e != cudaSuccess) {
            off.fail("copying the prompt's tap sum to the drafter", e);
            return;
        }
        ps.stage_used = true;
        commit_slices(w, g, ps.dact, ps.bk, ps.bv, ps.cpos, rows, pos0, ds, ps.ws, off.stream);
        note_commit(ds, pos0, rows);
        return;
    }
    upload_positions(cpos_h_, cpos_, rows, pos0, st);
    // The norm consumes the earlier sum before the context layers reuse its rows.
    wg::norm_pack((earlier ? tmp_ : dacc_) + skip * g.n_embd, w.hidden_norm, w.g.eps, g.n_embd, rows, dact_, nullptr, st);
    spec::dflash2::context_layers(ops, w.g.layers, draft_shape(g), dact_, tmp_, tmp_ + (size_t) rows * kd, cpos_, rows, ds.dk.data(),
                                  ds.dv.data(), pos0, ds.cells, st);
    note_commit(ds, pos0, rows);
}

void Session::draft_commit(const float* dacc, int n, int64_t pos, cudaStream_t s) {
    if (!ds_) return;
    if (m_.drafter_offloaded()) {
        DrafterOffload& off = *m_.offload();
        DraftScratch& d = off.scratch;
        const int E = g_.n_embd;
        wg::norm_pack(dacc, m_.drafter().hidden_norm, m_.drafter().g.eps, E, n, x_->draft.dact, nullptr, s);
        if (!off.to_device(x_->draft.dact, d.dact, (size_t) n * (size_t) E * 2, s)) return;
        for (int i = 0; i < n; ++i)
            ds_->cpos_h[i * 3] = ds_->cpos_h[i * 3 + 1] = ds_->cpos_h[i * 3 + 2] = (int32_t) (pos + i);
        if (!off.host_to_device(ds_->cpos_h, d.cpos, (size_t) n * 3 * 4)) return;
        const core::OnDevice on(off.device);
        DraftOps ops{m_.drafter(), g_, d.dact, nullptr, off.ws, off.stream};
        spec::dflash2::context_layers(ops, m_.drafter().g.layers, draft_shape(g_), d.dact, d.dk, d.dv, d.cpos, n, ds_->dk.data(),
                                      ds_->dv.data(), pos, ds_->cells, off.stream);
        note_commit(*ds_, pos, n);
        return;
    }
    DraftScratch& d = x_->draft;
    const int slot = ds_->pos_next++ % DraftState::kPosSlots;
    if (ds_->pos_ev_used[slot]) {
        cudaEventSynchronize(ds_->pos_ev[slot]);
        ds_->pos_ev_used[slot] = false;
    }
    int32_t* ph = ds_->pos_ring_h + (size_t) slot * kBatchRows * 3;
    for (int i = 0; i < n; ++i) ph[i * 3] = ph[i * 3 + 1] = ph[i * 3 + 2] = (int32_t) (pos + i);
    cudaMemcpyAsync(d.cpos, ph, (size_t) n * 3 * 4, cudaMemcpyHostToDevice, s);
    cudaEventRecord(ds_->pos_ev[slot], s);
    ds_->pos_ev_used[slot] = true;
    const auto commit = [&](const int32_t* pos_dev) {
        commit_rows(m_.drafter(), g_, *ds_, dacc, n, pos, d.dact, d.dk, d.dv, d.cpos, x_->ws, &x_->stq, s, pos_dev);
    };
    // a graph keeps the sum it was captured on: the scratch's own
    if (graphs_drafts() && !view_ && s == stream_ && dacc == d.dacc) run_solo(commit_graphs_[n], d, n, 0, [&] { commit(d.cpos); });
    else commit(nullptr);
    note_commit(*ds_, pos, n);
}

// Direct the first time (kernels load lazily), then captured, then replayed. A graph that fails has written nothing the direct pass
// does not write again.
void Session::run_solo(SoloGraph& gr, const DraftScratch& d, int rows, int n, const std::function<void()>& body) {
    if (!gr.holds(*ds_, &d, rows, n)) gr.bind(*ds_, &d, rows, n);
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
    if (m_.drafter_offloaded() && m_.offload()->failed())
        return {model::Status::Error, "museglimmer: " + m_.offload()->error};
    DraftState& ds = *ds_;
    if (ds.pending == 0) return {};
    if (cudaStreamSynchronize(stream_) != cudaSuccess || (m_.drafter_offloaded() && m_.offload()->failed())) {
        ds.clear_offer();
        return {model::Status::Error, "museglimmer: the drafter failed"};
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
