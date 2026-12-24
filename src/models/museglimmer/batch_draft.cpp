// src/models/museglimmer/batch_draft.cpp - the DFlash 2 drafter for several sessions at once: their blocks side by side in
// passes of as many blocks as the shared scratch's rows hold (the slots of a batch round), each block reading its own
// session's rings. A block's rows come out as they would alone (every product and the attention are row-independent,
// the attention's split set by the rings' cells alone), so its drafts are those of the same block alone; a batch's blocks
// have the rows its asks need. A pass of one block is draft_begin, which walks the block's best-first tree for a solo
// window (tree_window).
#include "models/museglimmer/drafter.hpp"
#include "models/museglimmer/drafter_device.hpp"
#include "models/museglimmer/session_internal.hpp"

namespace basalt::models::museglimmer {

model::Result Session::draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n, int count) {
    if (count <= 0) return {};
    std::vector<Session*> ss((size_t) count);
    for (int i = 0; i < count; ++i) {
        ss[(size_t) i] = dynamic_cast<Session*>(peers[i]);
        if (!ss[(size_t) i] || &ss[(size_t) i]->m_ != &m_) return {model::Status::Error, "museglimmer: a draft batch of sessions of another model"};
    }
    return draft_blocks(ss.data(), anchors, pos, n, count);
}

// Session i's block after anchors[i], the token at pos[i]; no block (and no drafts) when n[i] < 1, its rings lack the row
// before pos[i] or the context has no room for a block. Every block offers its B - 1 drafts, capped by the window and the
// context (the policy picks the window from their chances).
model::Result Session::draft_blocks(Session* const* ss, const int32_t* anchors, const int64_t* pos, const int* n, int count) {
    if (!m_.has_drafter()) return {model::Status::NotImplemented, "museglimmer: the pack has no drafter"};
    if (m_.drafter_offloaded()) return draft_blocks_offload(ss, anchors, pos, n, count);
    const DraftWeights& w = m_.drafter();
    const DraftGeometry& dg = w.g;
    const int E = g_.n_embd;
    const int64_t V = g_.n_vocab;
    const bool tree = count == 1 && !m_.cut().split();
    // A batch's blocks have the rows its longest ask needs, an even number: eight slots that verify 4 drafts each take one pass
    // of 48 rows, not two of 64. The drafter keeps nearly all of its accepted length at a shorter block than it was trained on
    // (DFlash, arXiv 2602.06036, table 8); the drafts change, never the output.
    constexpr int kBlockStep = 2;
    const int ask = count == 1 ? dg.block - 1 : *std::max_element(n, n + count);
    const int B = std::min(dg.block, (std::max(ask, 1) + kBlockStep) / kBlockStep * kBlockStep);
    struct Block {
        int slot, drafts, row;
    };
    std::vector<Block> act;
    int total = 0;
    for (int i = 0; i < count; ++i) {
        Session& x = *ss[i];
        DraftState& ds = *x.ds_;
        ds.pending = 0;
        ds.tree_ready = false;
        if (n[i] < 1 || pos[i] < 1 || pos[i] - 1 < ds.from || pos[i] > ds.end || m_.context() - pos[i] < B) continue;
        if (model::Result b = x.kv_back(std::min<int64_t>(pos[i] + B, m_.context())); !b.ok()) {
            if (b.status == model::Status::Refused) continue;
            return b;
        }
        // A batch needs only the requested prefix. A solo tree scores the whole block.
        int drafts = (int) std::min<int64_t>({B - 1, x.max_window() - 1, m_.context() - pos[i] - 1});
        if (count > 1) drafts = std::min(drafts, n[i]);
        act.push_back({i, drafts, total});
        total += tree ? B - 1 : drafts;
    }
    if (act.empty()) return {};
    // the passes run on the first block's session's stream, after every other session's own work; the main scratch's
    // drafter buffers take one pass at a time
    Shared& sh = *sh_;
    DraftScratch& d = sh.draft;
    const cudaStream_t s = ss[act[0].slot]->stream_;
    for (size_t a = 1; a < act.size(); ++a)
        if (cudaStreamSynchronize(ss[act[a].slot]->stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: a session's stream failed"};
    cudaStreamWaitEvent(s, sh.draft_done, 0);
    const int per = std::max(1, std::min(sh.R / B, kernels::kWindowSegsMax));
    // The layers need B rows per block, but the head and selector only need the chosen prefixes.
    // Keep them in the context projection's idle BF16 buffer across passes when they fit one window.
    const bool combine = act.size() > (size_t) per && total <= sh.R && total <= wg::kRows;
    for (size_t a0 = 0; a0 < act.size(); a0 += (size_t) per) {
        const int S = (int) std::min<size_t>((size_t) per, act.size() - a0), R = S * B;
        spec::dflash2::Seg seg[kernels::kWindowSegsMax];
        int r0[kernels::kWindowSegsMax + 1] = {};
        for (int k = 0; k < S; ++k) {
            const int i = act[a0 + (size_t) k].slot;
            DraftState& ds = *ss[i]->ds_;
            r0[k + 1] = r0[k] + B;
            ds.tok_h[0] = anchors[i];
            for (int t = 1; t < B; ++t) ds.tok_h[t] = dg.mask_id;
            cudaMemcpyAsync(d.tok + r0[k], ds.tok_h, (size_t) B * 4, cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync(ds.anchor, ds.tok_h, 4, cudaMemcpyHostToDevice, s);
            upload_positions(ds.pos_h, d.bpos + (size_t) r0[k] * 3, B, pos[i], s);
            seg[k] = {ds.dk.data(), ds.dv.data(), pos[i], B, ds.cells, ds.from, nullptr};
        }
        const size_t end = a0 + (size_t) S;
        const int start = act[a0].row;
        const int limit = end == act.size() ? total : act[end].row;
        const int base = combine ? 0 : start;
        const int Rh = limit - base;
        {
            bk::PdlScope pdl(true, true);
            embed_tokens(m_, d.tok, R, d.x, s, false);
            spec::dflash2::Scratch<float> sc;
            sc.x = d.x, sc.xn = d.xn, sc.dyn = d.dyn, sc.bq = d.bq, sc.bk = d.bk, sc.bv = d.bv, sc.bqo = d.bqo;
            sc.battn = d.battn, sc.tmp = d.tmp, sc.bpos = d.bpos;
            DraftOps ops{w, g_, d.act, d.xn, sh.ws, s, d.act_h};
            spec::dflash2::block_layers(ops, dg.layers, draft_shape(g_), sc, seg, S, r0, R, d.att_cells, s);
            // the drafts' rows: normed, the model's head (its logits as the model draws from them), the selector's projection
            const float* rows = d.x + E;
            if (S > 1) {
                for (int k = 0; k < S; ++k) {
                    const Block& b = act[a0 + (size_t) k];
                    cudaMemcpyAsync(d.tmp + (size_t) (b.row - start) * E, d.x + (size_t) (r0[k] + 1) * E,
                                    (size_t) b.drafts * E * 4, cudaMemcpyDeviceToDevice, s);
                }
                rows = d.tmp;
            }
            auto* packed = static_cast<uint16_t*>(combine ? d.dact : d.act);
            wg::norm_pack(rows, w.norm, dg.eps, E, limit - start, packed + (size_t) (start - base) * E, nullptr, s);
            if (combine && end < act.size()) continue;
            const Mat& hm = m_.head();
            product(sh, hm, sh.hraw, hm.rows, Rh, packed, s);
            // the head's plain rows score the candidates, as the release's drafter was trained (its candidate logits are
            // the head's output before the model's multiplier and softcap; those leave the model's argmax as it is, but
            // the selector's walk weighs the logprobs' spread: the plain rows accept about a third more drafts); the
            // logprobs read them in place, their first n_vocab of each row
            wg::Call cs;
            cs.fmt = wg::Format::Bf16;
            cs.K = E;
            cs.m[0] = {(const uint8_t*) w.sel_h, dg.rank, nullptr, d.sel, dg.rank};
            wg::gemm(cs, packed, Rh, sh.ws, s);
        }
        for (size_t a = combine ? 0 : a0; a < end; ++a) {
            const Block& b = act[a];
            DraftState& ds = *ss[b.slot]->ds_;
            const int row = b.row - base;
            const int depth = tree ? B - 1 : b.drafts;
            // Every block has the same B - 1 mask ids after its anchor, including the last pass's first block.
            bk::row_logprobs(sh.hraw + (size_t) row * m_.head().rows, depth, (int) V, d.tok + 1, dg.top_k, d.lp,
                             d.lp_scratch, s, m_.head().rows);
            if (tree) {
                // draft_end offers the tree's nodes directly. Only a batch or a split needs the separate path.
                bk::candidate_tree(d.lp, bk::kLogprobStride, dg.top_k, d.sel, w.pred, w.succ, dg.rank, ds.anchor, depth,
                                   std::min(B, kTreeNodes), ds.tree, s, ds.tree_scale, ds.tree_scale + kTreeNodes, d.pairs);
                cudaMemcpyAsync(ds.tree_h, ds.tree, sizeof(bk::DraftTree), cudaMemcpyDeviceToHost, s);
            } else {
                bk::candidate_path(d.lp, bk::kLogprobStride, dg.top_k, d.sel + (size_t) row * dg.rank, w.pred, w.succ, dg.rank,
                                   ds.anchor, depth, ds.ids, ds.conf, bk::CandidateDraw{}, s, nullptr, nullptr, d.pairs);
                cudaMemcpyAsync(ds.ids_h, ds.ids, (size_t) depth * 4, cudaMemcpyDeviceToHost, s);
                cudaMemcpyAsync(ds.conf_h, ds.conf, (size_t) depth * 4, cudaMemcpyDeviceToHost, s);
            }
            ds.pending = b.drafts;
            ds.tree_ready = tree;
        }
    }
    cudaEventRecord(sh.draft_done, s);
    // each session's draft_end syncs its own stream: it waits for the passes
    for (size_t a = 1; a < act.size(); ++a) cudaStreamWaitEvent(ss[act[a].slot]->stream_, sh.draft_done, 0);
    std::string err;
    if (!check(err)) return {model::Status::Error, "museglimmer: the drafter: " + err};
    return {};
}

// The drafter's blocks when it runs on another card: the embeddings and the head stay with the model on the main card;
// the block layers, the rings, the selector and every draft land on the drafter's card. Each crossing goes through the
// pinned staging slots of DrafterOffload.
model::Result Session::draft_blocks_offload(Session* const* ss, const int32_t* anchors, const int64_t* pos, const int* n, int count) {
    const DraftWeights& w = m_.drafter();
    const DraftGeometry& dg = w.g;
    const int B = dg.block, E = g_.n_embd;
    const int64_t V = g_.n_vocab;
    DrafterOffload& off = *m_.offload();
    if (off.failed()) return {model::Status::Error, "museglimmer: " + off.error};
    std::vector<int> act;
    for (int i = 0; i < count; ++i) {
        Session& x = *ss[i];
        DraftState& ds = *x.ds_;
        ds.pending = 0;
        ds.tree_ready = false;
        if (n[i] < 1 || pos[i] < 1 || pos[i] - 1 < ds.from || pos[i] > ds.end || m_.context() - pos[i] < B) continue;
        if (model::Result b = x.kv_back(std::min<int64_t>(pos[i] + B, m_.context())); !b.ok()) {
            if (b.status == model::Status::Refused) continue;
            return b;
        }
        act.push_back(i);
    }
    if (act.empty()) return {};
    Shared& shared = *sh_;
    DraftScratch& md = shared.draft;
    DraftScratch& dd = off.scratch;
    const cudaStream_t s = ss[act[0]]->stream_;
    for (size_t a = 1; a < act.size(); ++a)
        if (cudaStreamSynchronize(ss[act[a]]->stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: a session's stream failed"};
    cudaStreamWaitEvent(s, shared.draft_done, 0);
    const bool tree = count == 1 && !m_.cut().split();
    const int per = std::max(1, std::min(off.rows / B, kernels::kWindowSegsMax));
    for (size_t a0 = 0; a0 < act.size(); a0 += (size_t) per) {
        const int S = (int) std::min<size_t>((size_t) per, act.size() - a0), R = S * B;
        spec::dflash2::Seg seg[kernels::kWindowSegsMax];
        int r0[kernels::kWindowSegsMax + 1] = {};
        for (int k = 0; k < S; ++k) {
            const int i = act[a0 + (size_t) k];
            DraftState& ds = *ss[i]->ds_;
            r0[k + 1] = r0[k] + B;
            ds.tok_h[0] = anchors[i];
            for (int t = 1; t < B; ++t) ds.tok_h[t] = dg.mask_id;
            cudaMemcpyAsync(md.tok + r0[k], ds.tok_h, (size_t) B * 4, cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync(ds.anchor, md.tok + r0[k], 4, cudaMemcpyDeviceToDevice, s);
            upload_positions(ds.pos_h, md.bpos + (size_t) r0[k] * 3, B, pos[i], s);
            seg[k] = {ds.dk.data(), ds.dv.data(), pos[i], B, ds.cells, ds.from, nullptr};
        }
        embed_tokens(m_, md.tok, R, md.x, s, false);
        if (!off.to_device(md.x, dd.x, (size_t) R * (size_t) E * 4, s) ||
            !off.to_device(md.bpos, dd.bpos, (size_t) R * 3 * 4, s))
            return {model::Status::Error, "museglimmer: " + off.error};
        int kd[kernels::kWindowSegsMax], h0[kernels::kWindowSegsMax + 1] = {};
        for (int k = 0; k < S; ++k) {
            const int i = act[a0 + (size_t) k];
            kd[k] = (int) std::min<int64_t>({(int64_t) B - 1, (int64_t) ss[i]->max_window() - 1, m_.context() - pos[i] - 1});
            if (count > 1) kd[k] = std::min(kd[k], n[i]);
            h0[k + 1] = h0[k] + (tree ? B - 1 : kd[k]);
        }
        const int Rh = h0[S];
        {
            const core::OnDevice on(off.device);
            DraftOps ops{w, g_, dd.act, dd.xn, off.ws, off.stream, dd.act_h};
            spec::dflash2::Scratch<float> sc;
            sc.x = dd.x, sc.xn = dd.xn, sc.dyn = dd.dyn, sc.bq = dd.bq, sc.bk = dd.bk, sc.bv = dd.bv, sc.bqo = dd.bqo;
            sc.battn = dd.battn, sc.tmp = dd.tmp, sc.bpos = dd.bpos;
            spec::dflash2::block_layers(ops, dg.layers, draft_shape(g_), sc, seg, S, r0, R, dd.att_cells, off.stream);
            const float* rows = dd.x + E;
            if (S > 1) {
                for (int k = 0; k < S; ++k)
                    cudaMemcpyAsync(dd.tmp + (size_t) h0[k] * E, dd.x + (size_t) (r0[k] + 1) * E, (size_t) kd[k] * E * 4,
                                    cudaMemcpyDeviceToDevice, off.stream);
                rows = dd.tmp;
            }
            wg::norm_pack(rows, w.norm, dg.eps, E, Rh, dd.act, nullptr, off.stream);
        }
        if (!off.to_main(md.act, dd.act, (size_t) Rh * (size_t) E * 2, s))
            return {model::Status::Error, "museglimmer: " + off.error};
        {
            const Mat& hm = m_.head();
            product(shared, hm, shared.hraw, hm.rows, Rh, md.act, s);
            wg::Call cs;
            cs.fmt = wg::Format::Bf16;
            cs.K = E;
            cs.m[0] = {reinterpret_cast<const uint8_t*>(w.sel_h), dg.rank, nullptr, md.sel, dg.rank};
            wg::gemm(cs, md.act, Rh, shared.ws, s);
        }
        for (int k = 0; k < S; ++k) {
            const int i = act[a0 + (size_t) k];
            DraftState& ds = *ss[i]->ds_;
            const int64_t row = h0[k];
            const int depth = h0[k + 1] - h0[k];
            bk::row_logprobs(shared.hraw + (size_t) row * m_.head().rows, depth, (int) V, md.tok + r0[k] + 1, dg.top_k, md.lp,
                             md.lp_scratch, s, m_.head().rows);
            if (tree) {
                bk::candidate_tree(md.lp, bk::kLogprobStride, dg.top_k, md.sel + (size_t) row * dg.rank, w.pred, w.succ, dg.rank,
                                   ds.anchor, depth, std::min(B, kTreeNodes), ds.tree, s, ds.tree_scale, ds.tree_scale + kTreeNodes,
                                   md.pairs);
                cudaMemcpyAsync(ds.tree_h, ds.tree, sizeof(bk::DraftTree), cudaMemcpyDeviceToHost, s);
            } else {
                bk::candidate_path(md.lp, bk::kLogprobStride, dg.top_k, md.sel + (size_t) row * dg.rank, w.pred, w.succ, dg.rank,
                                   ds.anchor, depth, ds.ids, ds.conf, bk::CandidateDraw{}, s, nullptr, nullptr, md.pairs);
                cudaMemcpyAsync(ds.ids_h, ds.ids, (size_t) depth * 4, cudaMemcpyDeviceToHost, s);
                cudaMemcpyAsync(ds.conf_h, ds.conf, (size_t) depth * 4, cudaMemcpyDeviceToHost, s);
            }
            ds.pending = kd[k];
            ds.tree_ready = tree;
        }
    }
    cudaEventRecord(shared.draft_done, s);
    for (size_t a = 1; a < act.size(); ++a) cudaStreamWaitEvent(ss[act[a]]->stream_, shared.draft_done, 0);
    std::string err;
    if (off.failed()) return {model::Status::Error, "museglimmer: " + off.error};
    if (!check(err)) return {model::Status::Error, "museglimmer: the drafter: " + err};
    return {};
}

// The drafter's context of a batch window, inside its graph: every row's tap sum normed and through each drafter layer's k
// and v products once, then the keys and values prepared into each segment's session's rings in one launch a layer, a
// segment's cells from its first row's position on the card (the window's staged positions). A product's row does not
// depend on the rows beside it and the launch is bitwise one a segment, so each ring holds what its session's own commit of
// the segment writes. The rows' positions [R][3] were staged by batch_stage; batch_take notes each ring's new end.
void Session::batch_commit(const model::BatchView& v) {
    const DraftWeights& w = m_.drafter();
    const DraftGeometry& dg = w.g;
    const int R = v.w.rows, E = g_.n_embd;
    if (m_.drafter_offloaded()) {
        DrafterOffload& off = *m_.offload();
        DraftScratch& d = off.scratch;
        const cudaStream_t s = v.stream;
        wg::norm_pack(sh_->draft.dacc, w.hidden_norm, dg.eps, E, R, sh_->draft.dact, nullptr, s);
        if (!off.to_device(sh_->draft.dact, d.dact, (size_t) R * (size_t) E * 2, s) ||
            !off.to_device(sh_->draft.cpos, d.cpos, (size_t) R * 3 * 4, s) ||
            !off.to_device(x_->io + x_->R, d.bpos, (size_t) R * 4, s))
            return;
        const core::OnDevice on(off.device);
        DraftOps ops{w, g_, d.dact, nullptr, off.ws, off.stream};
        const spec::dflash2::Shape shp = draft_shape(g_);
        kernels::PrepSegs ps;
        ps.n = v.n;
        for (int i = 0; i < v.n; ++i) {
            ps.row0[i] = v.w.segs[(size_t) i].row0;
            ps.cell0[i] = d.bpos + ps.row0[i];
        }
        ps.row0[v.n] = R;
        for (int l = 0; l < dg.layers; ++l) {
            ops.kv(l, d.dact, d.dk, d.dv, R);
            for (int i = 0; i < v.n; ++i) {
                DraftState& ds = *static_cast<Session*>(v.ss[i])->ds_;
                ps.kc[i] = ds.dk[(size_t) l];
                ps.vc[i] = ds.dv[(size_t) l];
            }
            kernels::attn_qk_prepare_segs(nullptr, d.dk, d.dv, nullptr, ops.layer(l).k_norm, shp.eps, shp.rope, d.cpos, 0, shp.n_kv,
                                          nullptr, ps, off.stream, shp.head_dim, false, ds_->cells);
        }
        return;
    }
    DraftScratch& d = sh_->draft;
    const cudaStream_t s = v.stream;
    wg::norm_pack(d.dacc, w.hidden_norm, dg.eps, E, R, d.dact, nullptr, s);
    DraftOps ops{w, g_, d.dact, nullptr, sh_->ws, s};
    const spec::dflash2::Shape sh = draft_shape(g_);
    kernels::PrepSegs ps;
    ps.n = v.n;
    for (int i = 0; i < v.n; ++i) {
        ps.row0[i] = v.w.segs[(size_t) i].row0;
        ps.cell0[i] = x_->io + x_->R + ps.row0[i];   // the segment's first position (stage)
    }
    ps.row0[v.n] = R;
    for (int l = 0; l < dg.layers; ++l) {
        ops.kv(l, d.dact, d.dk, d.dv, R);
        for (int i = 0; i < v.n; ++i) {
            DraftState& ds = *static_cast<Session*>(v.ss[i])->ds_;
            ps.kc[i] = ds.dk[(size_t) l];
            ps.vc[i] = ds.dv[(size_t) l];
        }
        kernels::attn_qk_prepare_segs(nullptr, d.dk, d.dv, nullptr, ops.layer(l).k_norm, sh.eps, sh.rope, d.cpos, 0, sh.n_kv, nullptr, ps, s,
                                      sh.head_dim, false, ds_->cells);
    }
}

}  // namespace basalt::models::museglimmer
