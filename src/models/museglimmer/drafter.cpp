// src/models/museglimmer/drafter.cpp - a Muse Glimmer session's drafter (drafter.hpp): the taps of a window's or a chunk's
// rows, their commit to the session's rings, and a block's drafts.
#include "models/museglimmer/drafter.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/spec/dflash2_block.hpp"
#include "models/museglimmer/session_internal.hpp"

#include <cmath>

namespace basalt::models::museglimmer {
namespace {

using Kind = spec::dflash2::Kind;

spec::dflash2::Shape draft_shape(const Geometry& g) {
    const DraftGeometry& d = g.draft;
    spec::dflash2::Shape sh;
    sh.H = g.n_embd;
    sh.n_head = d.n_head;
    sh.n_kv = d.n_kv;
    sh.head_dim = d.hd;
    sh.conv_group = d.conv_group;
    sh.ld_dyn = 4 * (int64_t) g.n_embd / d.conv_group;
    sh.window = d.window;
    sh.eps = d.eps;
    sh.rope = spec::dflash2::block_rope(d.hd, d.rope_base);
    return sh;
}

// The drafter's products on the window gemm (spec/dflash2_block.hpp's Ops): the NVFP4 projections as released against
// bf16 rows, the convolutions' BF16 kernel projections likewise.
struct Ops {
    const DraftWeights& w;
    const Geometry& g;
    void* abuf;                 // the products' bf16 rows
    float* xn;                  // the normed fp32 rows (the convolutions read them)
    const wg::Workspace& ws;
    cudaStream_t s;

    spec::dflash2::LayerVecs layer(int l) const {
        const DraftLayer& L = w.layers[(size_t) l];
        return {L.attn_norm, L.ffn_norm, L.q_norm, L.k_norm, L.base_a, L.base_f};
    }
    int ff() const { return w.g.n_ff; }
    const void* norm(Kind, int, const float* x, const float* nw, int R) {
        wg::norm_pack(x, nw, w.g.eps, g.n_embd, R, abuf, xn, s);
        return abuf;
    }
    const void* act_of(const float* x, int cols, int R) {
        wg::pack(x, cols, cols, R, abuf, s);
        return abuf;
    }
    const void* act(Kind, int, const float* x, int cols, int R) { return act_of(x, cols, R); }
    static wg::Matrix mat(const Mat& m, float* y, int64_t ld) { return {m.w, m.rows, m.scale, y, ld}; }
    void run(wg::Call& c, const void* a, int R) { wg::gemm(c, a, R, ws, s); }
    void prod(Kind k, int l, const void* a, float* y, int R) {
        const DraftLayer& L = w.layers[(size_t) l];
        wg::Call c;
        if (k == Kind::ConvA || k == Kind::ConvF) {
            const int64_t dyn = 4 * (int64_t) g.n_embd / w.g.conv_group;
            c.fmt = wg::Format::Bf16;
            c.K = g.n_embd;
            c.m[0] = {(const uint8_t*) (k == Kind::ConvA ? L.conv_a : L.conv_f), dyn, nullptr, y, dyn};
        } else {
            const Mat& m = k == Kind::O ? L.o : L.down;
            c.fmt = wg::Format::Nvfp4;
            c.K = m.K;
            c.m[0] = mat(m, y, m.rows);
        }
        run(c, a, R);
    }
    void qkv(int l, const float*, const void* a, float* q, float* k, float* v, int R) {
        const DraftLayer& L = w.layers[(size_t) l];
        wg::Call c;
        c.fmt = wg::Format::Nvfp4;
        c.K = g.n_embd;
        c.m[0] = mat(L.q, q, L.q.rows);
        c.m[1] = mat(L.k, k, L.k.rows);
        c.m[2] = mat(L.v, v, L.v.rows);
        c.n = 3;
        run(c, a, R);
    }
    void swiglu(int l, const float*, const void* a, float* h, int R) {
        const DraftLayer& L = w.layers[(size_t) l];
        wg::Call c;
        c.fmt = wg::Format::Nvfp4;
        c.K = g.n_embd;
        c.m[0] = mat(L.gate, h, L.gate.rows);
        c.m[1] = mat(L.up, nullptr, L.up.rows);
        c.n = 2;
        c.epi = wg::Epilogue::SwiGLU;
        run(c, a, R);
    }
    void kv(int l, const void* a, float* k, float* v, int n) {
        const DraftLayer& L = w.layers[(size_t) l];
        wg::Call c;
        c.fmt = wg::Format::Nvfp4;
        c.K = g.n_embd;
        c.m[0] = mat(L.k, k, L.k.rows);
        c.m[1] = mat(L.v, v, L.v.rows);
        c.n = 2;
        run(c, a, n);
    }
};

// rows' positions pos .. pos + n - 1 as [n][3] (every axis the same) in pinned `h`, then on the device in `d`
void upload_positions(int32_t* h, int32_t* d, int n, int64_t pos, cudaStream_t s) {
    for (int t = 0; t < n; ++t) h[t * 3] = h[t * 3 + 1] = h[t * 3 + 2] = (int32_t) (pos + t);
    cudaMemcpyAsync(d, h, (size_t) n * 3 * 4, cudaMemcpyHostToDevice, s);
}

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

// What the rings hold once rows pos .. pos + n - 1 are committed: a jump past the last row, a rewind below the first or
// a new conversation leave only these.
void note_commit(DraftState& ds, int64_t pos, int n) {
    if (pos == 0 || pos > ds.end || pos < ds.from) ds.from = pos;
    ds.end = pos + n;
}

// The context of n rows (dacc: their projected taps) into the session's rings at pos ..
void commit_rows(const DraftWeights& w, const Geometry& g, DraftState& ds, const float* dacc, int n, int64_t pos, void* act, float* k,
                 float* v, const int32_t* cpos, const wg::Workspace& ws, cudaStream_t s) {
    Ops ops{w, g, act, nullptr, ws, s};
    wg::norm_pack(dacc, w.hidden_norm, w.g.eps, g.n_embd, n, act, nullptr, s);
    spec::dflash2::context_layers(ops, w.g.layers, draft_shape(g), act, k, v, cpos, n, ds.dk.data(), ds.dv.data(), pos, ds.cells, s);
    note_commit(ds, pos, n);
}

}  // namespace

void Session::drafter_tap(int j, const float* x, int rows) {
    if (!m_.has_drafter()) return;
    DraftScratch& d = x_->draft;
    tap_into(m_.drafter(), j, x, rows, g_.n_embd, d.dact, d.dacc, d.dtmp, x_->ws, stream_);
}

// A chunk's taps and its commit run the prompt path's products (the BF16 tensor cores over the weights' values, as its
// attention's): only the drafts depend on them.
void PromptPath::drafter_tap(int j, const float* x, int rows, cudaStream_t st) {
    if (!m_->has_drafter()) return;
    const int E = m_->geo().n_embd;
    if (main_) {   // [split] a later card: the rows to the main card, whose path runs the tap (the staging free once it has)
        int dev = 0;
        cudaGetDevice(&dev);
        cudaMemcpyPeerAsync(main_->x_rows(), m_->device(), x, dev, (size_t) rows * E * 4, st);
        cudaEventRecord(tap_sent_, st);
        {
            const core::OnDevice on(m_->device());
            cudaStreamWaitEvent(main_st_, tap_sent_, 0);
            main_->drafter_tap(j, main_->x_rows(), rows, main_st_);
            cudaEventRecord(tap_used_, main_st_);
        }
        cudaStreamWaitEvent(st, tap_used_, 0);
        return;
    }
    wg::pack(x, E, E, rows, dact_, st);
    // the chunk's MLP output is spent once its layer has ended
    product(m_->drafter().fc[j], j == 0 ? dacc_ : mlp_, E, dact_, rows, st);
    if (j > 0) bk::add_scaled(dacc_, mlp_, nullptr, (int64_t) rows * E, st);
}

void PromptPath::draft_commit(DraftState& ds, int rows, int64_t pos0, cudaStream_t st) {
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
    upload_positions(cpos_h_, cpos_, rows, pos0, st);
    wg::norm_pack(dacc_, w.hidden_norm, w.g.eps, g.n_embd, rows, dact_, nullptr, st);
    spec::dflash2::context_layers(ops, w.g.layers, draft_shape(g), dact_, tmp_, tmp_ + (size_t) rows * kd, cpos_, rows, ds.dk.data(),
                                  ds.dv.data(), pos0, ds.cells, st);
    note_commit(ds, pos0, rows);
}

void Session::draft_commit(const float* dacc, int n, int64_t pos, cudaStream_t s) {
    if (!ds_) return;
    DraftScratch& d = x_->draft;
    upload_positions(ds_->cpos_h, d.cpos, n, pos, s);
    commit_rows(m_.drafter(), g_, *ds_, dacc, n, pos, d.dact, d.dk, d.dv, d.cpos, x_->ws, s);
}

void Session::draft_reset(int64_t pos) {
    if (!ds_) return;
    ds_->from = ds_->end = pos;
    ds_->pending = 0;
}

// One block after `anchor`, the token at `pos`: its drafts and their chances to the session's pinned buffers, read by
// draft_end. Nothing when the rings lack the row before pos or the context has no room for a block.
model::Result Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    if (!ds_) return {model::Status::NotImplemented, "museglimmer: the pack has no drafter"};
    DraftState& ds = *ds_;
    ds.pending = 0;
    ds.tree_ready = false;
    const DraftWeights& w = m_.drafter();
    const DraftGeometry& dg = w.g;
    const int B = dg.block, E = g_.n_embd;
    if (n < 1 || pos < 1 || pos - 1 < ds.from || pos > ds.end || m_.context() - pos < B) return {};
    if (model::Result b = kv_back(std::min<int64_t>(pos + B, m_.context())); !b.ok())
        return b.status == model::Status::Refused ? model::Result{} : b;
    Shared& sh = *sh_;   // the main scratch's drafter buffers (one pass at a time, in order across the sessions' streams)
    DraftScratch& d = sh.draft;
    const cudaStream_t s = stream_;
    cudaStreamWaitEvent(s, sh.draft_done, 0);
    ds.tok_h[0] = anchor;
    for (int i = 1; i < B; ++i) ds.tok_h[i] = dg.mask_id;
    cudaMemcpyAsync(d.tok, ds.tok_h, (size_t) B * 4, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(ds.anchor, ds.tok_h, 4, cudaMemcpyHostToDevice, s);
    upload_positions(ds.pos_h, d.bpos, B, pos, s);
    {
        bk::PdlScope pdl(true, true);
        const Mat& em = m_.embedding();
        embed_rows(em.w, em.scale, em.rows, d.tok, B, E, g_.rms_eps, d.x, s, false);
        spec::dflash2::Scratch<float> sc;
        sc.x = d.x, sc.xn = d.xn, sc.dyn = d.dyn, sc.bh = d.bh, sc.bq = d.bq, sc.bk = d.bk, sc.bv = d.bv, sc.bqo = d.bqo;
        sc.battn = d.battn, sc.bao = d.bao, sc.tmp = d.tmp, sc.h = d.h, sc.bpos = d.bpos;
        const spec::dflash2::Seg seg{ds.dk.data(), ds.dv.data(), pos, B, ds.cells, ds.from, nullptr};
        const int r0[2] = {0, B};
        Ops ops{w, g_, d.act, d.xn, sh.ws, s};
        spec::dflash2::block_layers(ops, dg.layers, draft_shape(g_), sc, &seg, 1, r0, B, d.att_cells, s);
        // rows 1 .. B - 1: normed, the model's head (its logits as the model draws from them), the selector's projection
        wg::norm_pack(d.x + E, w.norm, dg.eps, E, B - 1, d.act, nullptr, s);
        const Mat& hm = m_.head();
        wg::Call c;
        c.fmt = wg::Format::Nvfp4;
        c.K = E;
        c.m[0] = {hm.w, hm.rows, hm.scale, d.hraw, hm.rows};
        wg::gemm(c, d.act, B - 1, sh.ws, s);
        // the head's plain rows score the candidates, as the release's drafter was trained (its candidate logits are
        // the head's output before the model's multiplier and softcap; those leave the model's argmax as it is, but
        // the selector's walk weighs the logprobs' spread: the plain rows accept about a third more drafts)
        cudaMemcpy2DAsync(d.hl, (size_t) g_.n_vocab * 4, d.hraw, (size_t) hm.rows * 4, (size_t) g_.n_vocab * 4, B - 1,
                          cudaMemcpyDeviceToDevice, s);
        wg::Call cs;
        cs.fmt = wg::Format::Bf16;
        cs.K = E;
        cs.m[0] = {(const uint8_t*) w.sel_h, dg.rank, nullptr, d.sel, dg.rank};
        wg::gemm(cs, d.act, B - 1, sh.ws, s);
    }
    // spec::dflash2::draft_path's two steps, the candidates' best-first tree for a solo window (tree_window) walked beside
    // the path on the tree's stream (a batch window takes the path)
    bk::row_logprobs(d.hl, B - 1, g_.n_vocab, d.tok + 1, dg.top_k, d.lp, d.lp_scratch, s);
    cudaEventRecord(ds.tree_go, s);
    cudaStreamWaitEvent(ds.tree_stream, ds.tree_go, 0);
    bk::candidate_tree(d.lp, bk::kLogprobStride, dg.top_k, d.sel, w.pred, w.succ, dg.rank, ds.anchor, B - 1, std::min(B, kTreeNodes),
                       ds.tree, ds.tree_stream);
    cudaMemcpyAsync(ds.tree_h, ds.tree, sizeof(bk::DraftTree), cudaMemcpyDeviceToHost, ds.tree_stream);
    cudaEventRecord(ds.tree_done, ds.tree_stream);
    bk::candidate_path(d.lp, bk::kLogprobStride, dg.top_k, d.sel, w.pred, w.succ, dg.rank, ds.anchor, B - 1, ds.ids, ds.conf,
                       bk::CandidateDraw{}, s);
    cudaStreamWaitEvent(s, ds.tree_done, 0);
    cudaEventRecord(sh.draft_done, s);
    // a block costs one pass at any count: it offers all its drafts whatever was asked, and the policy picks the
    // window from their chances (asking for the last window's width would keep the windows from growing)
    const int k = (int) std::min<int64_t>({(int64_t) B - 1, (int64_t) max_window() - 1, m_.context() - pos - 1});
    cudaMemcpyAsync(ds.ids_h, ds.ids, (size_t) k * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(ds.conf_h, ds.conf, (size_t) k * 4, cudaMemcpyDeviceToHost, s);
    std::string err;
    if (!check(err)) return {model::Status::Error, "museglimmer: the drafter: " + err};
    ds.pending = k;
    ds.tree_drafts = k;
    ds.tree_ready = true;
    return {};
}

model::Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    n = 0;
    if (!ds_) return {model::Status::NotImplemented, "museglimmer: the pack has no drafter"};
    DraftState& ds = *ds_;
    if (ds.pending == 0) return {};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the drafter failed"};
    n = std::min(ds.pending, max_n);
    for (int i = 0; i < n; ++i) {
        ids[i] = ds.ids_h[i];
        conf[i] = ds.conf_h[i];
    }
    ds.pending = 0;
    return {};
}

}  // namespace basalt::models::museglimmer
