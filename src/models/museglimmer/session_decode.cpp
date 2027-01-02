// src/models/museglimmer/session_decode.cpp - a Muse Glimmer session's decode windows (its own and a batch's) and the sampling
// calls on a window's rows.
#include "models/museglimmer/session_internal.hpp"

namespace basalt::models::museglimmer {

model::Result Session::decode_window(const model::DecodeRequest& r) {
    if (auto result = acquire_scratch(); !result.ok()) return result;
    if (r.n_tokens < 1) return {model::Status::Error, "museglimmer: an empty window"};
    keep_before(r.pos);
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "museglimmer: the window runs past the context"};
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) return b;
    if (model::Result t; tree_window(r, t)) return t;
    std::string err;
    cells_valid_ = std::min(cells_valid_, r.pos);
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    const int cap = m_.verify_rows();
    for (int t0 = 0; t0 < r.n_tokens; t0 += cap) {
        const int n = std::min(cap, r.n_tokens - t0);
        const bool last = t0 + n == r.n_tokens;
        const bool want = r.row_tokens || (last && (r.next_token || r.logits));
        const int head = !want ? 0 : r.row_tokens ? n : 1;
        const int64_t left = std::min<int64_t>(r.output_remaining, m_.context() - r.pos);
        if (!forward(r.tokens + t0, n, r.pos + t0, head, err, nullptr, false, left > t0 ? left - t0 : 0))
            return {model::Status::Error, "museglimmer: " + err};
        draft_commit(x_->draft.dacc, n, r.pos + t0, stream_);
        cells_valid_ = r.pos + t0 + n;
        for (int i = 0; i < n; ++i) hist_.push_back(r.tokens[t0 + i]);
        head_rows_ = head;
        batch_logits_ = nullptr;
        if (!want) continue;
        err.clear();
        const int32_t* p = draw(r, t0, head, err, stream_);
        if (!p) return {model::Status::Error, model::pick_failure_message("museglimmer", nullptr, err)};
        if (const cudaError_t se = core::window_sync::host_sync(stream_); se != cudaSuccess)
            return {model::Status::Error, model::pick_failure_message("museglimmer", "host sync", {}, cudaGetErrorString(se))};
        if (r.row_tokens) std::copy(p, p + n, r.row_tokens + t0);
        if (last && r.next_token) *r.next_token = p[head - 1];
        if (last && r.logits &&
            core::device_copy(r.logits, logits_ + (size_t) (head - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "museglimmer: copying the logits failed"};
    }
    if (!alone() && core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the window failed"};
    return {};
}

// A solo window over the drafter's tree: the request's drafts are the tree's first nodes (draft_end; best-first, so a
// prefix is a tree), row t node t at position pos + depth(t), its k and v in the cell of pos + t, its keys the cells of its
// ancestors (attention.hpp's key table), so each row gets the bits of a path window of its own path. Row t draws at its
// depth, as that window's row would; the kept path runs from the root through the nodes whose token is their parent's
// pick. Its cells, tap sums and logits then move to rows 0 .. L - 1: the session is where a path window of the kept drafts
// leaves it, and the output is the plain decode's. Rows after the tree's (a lookup's tokens the engine appended) are left
// out: the kept path is shorter, never wrong. On a split every card gets the key tables with the window's rows
// (split_window) and runs the same attention over its own layers' cells, so a row's bits are still those of its path's
// window; the kept path's cells then move on each card, on that card's stream. The later cards' taps come back with the
// rows as in any window (split_head_body), so the tap sums, the logits and the draws stay on the main card.
bool Session::tree_window(const model::DecodeRequest& r, model::Result& res) {
    if (!ds_ || !ds_->tree_ready) return false;
    ds_->tree_ready = false;
    const bk::DraftTree& tr = *ds_->tree_h;
    if (g_.n_layers > kTreeLayers || view_ || !r.tree_accepted || !r.row_tokens || r.history_len > 0 || r.n_tokens < 2 || tr.n_nodes > kTreeNodes ||
        r.tokens[0] != tr.tokens[0])
        return false;
    const int most = std::min({r.n_tokens, tr.n_nodes, ds_->tree_offered + 1});
    int N = 1;
    while (N < most && r.tokens[N] == tr.tokens[N]) ++N;
    bool chain = true;   // a chain of nodes is a plain window (with whatever follows it)
    for (int t = 1; t < N && chain; ++t) chain = tr.parent[t] == t - 1;
    if (N < 2 || chain) return false;
    const int32_t* tok = tr.tokens;
    const int32_t* par = tr.parent;
    const int32_t* dep = tr.depth;
    const int E = g_.n_embd;
    const int64_t V = g_.n_vocab;
    int32_t pos[kTreeNodes];
    int32_t* tab = tree_h_;
    int32_t* depth = tree_h_ + (size_t) x_->R * kTreeSlots;
    for (int t = 0; t < N; ++t) {
        depth[t] = dep[t];
        pos[t] = (int32_t) (r.pos + dep[t]);
        int32_t* row = tab + (size_t) t * kTreeSlots;
        row[0] = (int32_t) r.pos;
        for (int u = t; u >= 0; u = par[u]) row[1 + dep[u]] = (int32_t) (r.pos + u);
    }
    std::string err;
    cells_valid_ = std::min(cells_valid_, r.pos);
    if (!forward(tok, N, r.pos, N, err, pos, true)) {
        res = {model::Status::Error, "museglimmer: " + err};
        return true;
    }
    head_rows_ = 0;
    batch_logits_ = nullptr;
    err.clear();
    const int32_t* p = draw(r, 0, N, err, stream_, x_->tree + (size_t) x_->R * kTreeSlots);
    if (!p) {
        res = {model::Status::Error, model::pick_failure_message("museglimmer", "tree", err)};
        return true;
    }
    if (const cudaError_t se = core::window_sync::host_sync(stream_); se != cudaSuccess) {
        res = {model::Status::Error, model::pick_failure_message("museglimmer", "tree host sync", {}, cudaGetErrorString(se))};
        return true;
    }
    // the kept path: path[k] the node at depth k, out[k] the pick after it
    TreeCompact tc;
    int32_t out[kTreeNodes];
    int L = 0;
    for (int cur = 0;;) {
        tc.path[L] = cur;
        out[L++] = p[cur];
        int next = -1;
        for (int c = cur + 1; c < N && next < 0; ++c)
            if (par[c] == cur && tok[c] == p[cur]) next = c;
        if (next < 0) break;
        cur = next;
    }
    tc.len = L;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    for (int k = 0; k < L; ++k) hist_.push_back(tok[tc.path[k]]);
    if (tc.path[L - 1] != L - 1) {   // the path's cells, tap sums and logits to rows 0 .. L - 1, in order
        tc.w0 = r.pos;
        // each card moves its own layers' cells, on its own stream: the main card's on the session's, a later card's
        // ([split]) after its window's graph, and done before the call returns, so the later cards are idle between the
        // windows as they are after a path window (kv_back, a prompt chunk and the next window count on it)
        for (int card = 0; card < m_.cut().cards(); ++card) {
            const core::OnDevice on(m_.device_of(card));
            tc.n = 0;
            for (int l = m_.cut().begin(card); l < m_.cut().end(card); ++l, ++tc.n) {
                tc.c[tc.n] = caches_[(size_t) l];
                tc.cell_bytes[tc.n] = (int32_t) kv_cell_bytes(m_.layer_kv_type(l), g_.n_kv, g_.hd);
            }
            tree_compact(tc, card == 0 ? stream_ : sh_->split->cards[(size_t) card].stream);
        }
        if (m_.cut().split() && !split_sync()) {
            res = {model::Status::Error, "museglimmer: a card's stream failed"};
            return true;
        }
        float* dacc = x_->draft.dacc;
        for (int k = 1; k < L; ++k)
            if (tc.path[k] != k) {
                cudaMemcpyAsync(dacc + (size_t) k * E, dacc + (size_t) tc.path[k] * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
                cudaMemcpyAsync(logits_ + (size_t) k * V, logits_ + (size_t) tc.path[k] * V, (size_t) V * 4, cudaMemcpyDeviceToDevice,
                                stream_);
            }
    }
    head_rows_ = L;
    draft_commit(x_->draft.dacc, L, r.pos, stream_);
    cells_valid_ = r.pos + L;
    std::copy(out, out + L, r.row_tokens);
    *r.tree_accepted = L - 1;
    if (r.next_token) *r.next_token = out[L - 1];
    if (r.logits && core::device_copy(r.logits, logits_ + (size_t) (L - 1) * V, (size_t) V * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        res = {model::Status::Error, "museglimmer: copying the logits failed"};
        return true;
    }
    if (!alone() && core::window_sync::host_sync(stream_) != cudaSuccess) res = {model::Status::Error, "museglimmer: the window failed"};
    else res = {};
    return true;
}

bool Session::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    if (auto result = flush_pending_tree_commit(); !result.ok()) {
        err = result.message;
        return false;
    }
    tree_segment_ = false;
    if (ds_ && ds_->tree_ready) {
        ds_->tree_ready = false;
        const auto& tr = *ds_->tree_h;
        tree_segment_ = r.tree_accepted && r.row_tokens && !r.history_len && r.n_tokens >= 2 &&
                        r.n_tokens <= std::min({tr.n_nodes, ds_->tree_offered + 1, kRows}) &&
                        can_batch_tree() && draft_tree_enabled_ &&
                        std::equal(r.tokens, r.tokens + r.n_tokens, tr.tokens);
        // The last kept node is unknown until picks arrive. Explicit host-logit requests stage
        // their rows with the picks, so selecting the final row needs no second synchronization.
        if (tree_segment_ && r.logits && !tree_logits_h_) {
            if (cudaMallocHost((void**) &tree_logits_h_, (size_t) kRows * g_.n_vocab * 4) != cudaSuccess) {
                err = "cannot stage tree logits";
                return false;
            }
            pinned_.push_back(tree_logits_h_);
        }
    }
    keep_before(0);
    if (stale_) {
        err = stale().message;
        return false;
    }
    const int head = r.row_tokens ? r.n_tokens : (r.next_token || r.logits) ? 1 : 0;
    if (head > m_.verify_rows()) {
        err = "window head rows (" + std::to_string(head) + ") exceed session capacity (" +
              std::to_string(m_.verify_rows()) + ")";
        return false;
    }
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) {
        err = b.message;
        return false;
    }
    cells_valid_ = std::min(cells_valid_, r.pos);
    return true;
}

bool Session::batch_reserve_stage0(const model::DecodeRequest& r, std::string& err) {
    if (adapter_ >= 0 || adapted_) {
        err = "split pipeline does not support runtime adapters";
        return false;
    }
    const core::OnDevice on0(m_.device_of(0));
    if (!batch_reserve(r, err)) return false;
    if (pipe_ev_ && sh_->split && sh_->split->pipe_on) {
        if (cudaEventRecord(pipe_ev_, stream_) != cudaSuccess ||
            cudaStreamWaitEvent(sh_->split->stage0_stream, pipe_ev_, 0) != cudaSuccess) {
            err = "split stage 0 session wait failed";
            return false;
        }
    }
    return true;
}

bool Session::batch_reserve_stage1(const model::DecodeRequest&, std::string&) {
    return true;
}

bool Session::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) {
    if (auto result = acquire_scratch(); !result.ok()) {
        err = result.message;
        return false;
    }
    tree_copy_failed_ = false;
    if (sh_->split && sh_->split->pipe_on && v.stream == sh_->split->stage0_stream) {
        SplitShared& sp = *sh_->split;
        if (sp.pipe_broken.load(std::memory_order_acquire)) {
            err = "split pipeline disabled after an earlier error";
            return false;
        }
        const core::OnDevice on0(m_.device_of(0));
        const int ch = sp.chain_cursor;
        sp.chain_cursor ^= 1;
        pipe_chain_ = ch;
        SplitShared::PipeChain& pc = sp.pipe[ch];
        if (core::window_sync::host_sync(pc.chain_free) != cudaSuccess) {
            err = "split pipeline chain wait failed";
            return false;
        }
        const int R = x_->R;
        for (int r = 0; r < v.w.rows; ++r) {
            pc.io_h[r] = v.w.tokens[(size_t) r];
            pc.io_h[R + r] = v.w.positions[(size_t) r];
        }
        pc.rows = v.w.rows;
        pc.any_head = batch_has_head(v);
        pc.head = pc.any_head ? v.w.rows : 0;
        pc.commit = ds_ && !no_context(v);
        if (pc.commit)
            for (int r = 0; r < v.w.rows; ++r)
                pc.cpos_h[r * 3] = pc.cpos_h[r * 3 + 1] = pc.cpos_h[r * 3 + 2] = v.w.positions[(size_t) r];
        if (cudaStreamWaitEvent(sp.stage0_stream, pc.chain_free, 0) != cudaSuccess ||
            cudaMemcpyAsync(pc.io0, pc.io_h, (size_t) 2 * R * 4, cudaMemcpyHostToDevice, sp.stage0_stream) != cudaSuccess) {
            err = "split stage 0 input staging failed";
            return false;
        }
        return true;
    }
    bool any_tree = false;
    for (int i = 0; i < v.n; ++i) any_tree |= static_cast<Session*>(v.ss[i])->tree_segment_;
    if (v.n > kTreeBatchMaxSlots || !sh_->tree_h) {
        any_tree = false;
        for (int i = 0; i < v.n; ++i) static_cast<Session*>(v.ss[i])->tree_segment_ = false;
    }
    int32_t batch_pos[kBatchRows];
    if (any_tree) {
        for (int i = 0; i < v.n; ++i) {
            const auto& slot = *static_cast<Session*>(v.ss[i]);
            const auto& seg = v.w.segs[(size_t) i];
            for (int t = 0; t < seg.rows; ++t)
                batch_pos[seg.row0 + t] = (int32_t) v.reqs[i].pos + (slot.tree_segment_ ? slot.ds_->tree_h->depth[t] : t);
        }
    }
    key.push_back((uint64_t) any_tree);
    stage(v.w.tokens.data(), v.w.rows, 0, any_tree ? batch_pos : v.w.positions.data(), &v);
    if (!m_.cut().split()) ++sh_->blog_gen;
    if (adapted_) key.push_back(1);
    if (m_.kv_host_vmm()) {
        for (int i = 0; i < v.n; ++i) {
            key.push_back((uint64_t) host_dma_prefix(v.reqs[i].pos));
            key.push_back((uint64_t) host_stage_bucket(v.reqs[i].pos + v.reqs[i].n_tokens, m_.context()));
        }
    }
    const bool commit = ds_ && !no_context(v) && !any_tree;
    if (batch_dev_segs()) {
        const int bslot = (int) (sh_->batch_stage_n % kStage);
        if (sh_->batch_stage_broken || core::window_sync::host_sync(sh_->batch_ev[bslot]) != cudaSuccess) {
            err = "batch segment staging wait failed";
            return false;
        }
        auto* base_h = static_cast<uint8_t*>(sh_->batch_dev_h) + (size_t) bslot * sh_->batch_dev_bytes;
        *reinterpret_cast<bk::WindowSegs*>(base_h) = v.w.device_segs();
        int max_seg = 1;
        for (int i = 0; i < v.n; ++i) max_seg = std::max(max_seg, std::min(v.w.segs[(size_t) i].rows, kRows));
        const int rg_win = max_seg > 1 ? 4 : 1;
        const int rg_glob = max_seg > 4 && std::max<int64_t>(1024, m_.context()) > 4096 ? 8 : (max_seg > 1 ? 4 : 1);
        sh_->batch_rg_win = rg_win;
        sh_->batch_rg_glob = rg_glob;
        constexpr int kChunks = kBatchRows / kRows;
        auto* grp_h = reinterpret_cast<AttnGroupDev*>(base_h + sh_->batch_dev_grp_off);
        const auto fill_grp = [&](AttnGroupDev& dst, int r0, int n, int rg) -> int {
            int ngrp = 0;
            for (int k = 0; k < v.n; ++k) {
                const int b = std::max(v.w.segs[(size_t) k].row0, r0) - r0;
                const int e = std::min(v.w.segs[(size_t) k].row0 + v.w.segs[(size_t) k].rows, r0 + n) - r0;
                if (b >= e) continue;
                for (int r = b; r < e; r += rg) {
                    dst.grp_r0[ngrp] = (uint8_t) r;
                    dst.grp_rn[ngrp] = (uint8_t) std::min(rg, e - r);
                    dst.grp_seg[ngrp] = (uint8_t) k;
                    ++ngrp;
                }
            }
            dst.ngrp = ngrp;
            return ngrp;
        };
        int max_ngrp_win = 1, max_ngrp_glob = 1;
        for (int r0 = 0, ci = 0; r0 < v.w.rows; r0 += kRows, ++ci) {
            const int n = std::min(kRows, v.w.rows - r0);
            max_ngrp_win = std::max(max_ngrp_win, fill_grp(grp_h[ci], r0, n, rg_win));
            max_ngrp_glob = std::max(max_ngrp_glob, fill_grp(grp_h[kChunks + ci], r0, n, rg_glob));
        }
        auto bucket_ngrp = [](int n) { return n <= 2 ? 2 : n <= 4 ? 4 : n <= 8 ? 8 : n <= 12 ? 12 : kRows; };
        const int ngrp_win = bucket_ngrp(max_ngrp_win);
        const int ngrp_glob = bucket_ngrp(max_ngrp_glob);
        sh_->batch_ngrp_win = ngrp_win;
        sh_->batch_ngrp_glob = ngrp_glob;
        if (commit) {
            auto* dmeta = reinterpret_cast<bk::AttnBatchMeta*>(base_h + sh_->batch_dev_dmeta_off);
            *dmeta = {};
            dmeta->n = v.n;
            for (int i = 0; i < v.n; ++i) {
                dmeta->row0[i] = v.w.segs[(size_t) i].row0;
                dmeta->pos0[i] = (int32_t) v.reqs[i].pos;
            }
            dmeta->row0[v.n] = v.w.rows;
            const int dl = g_.draft.layers;
            auto* dkv = reinterpret_cast<bk::AttnSegKv*>(base_h + sh_->batch_dev_dkv_off);
            for (int i = 0; i < v.n; ++i) {
                const DraftState& ds = *static_cast<const Session*>(v.ss[i])->ds_;
                for (int l = 0; l < dl; ++l) {
                    bk::AttnSegKv& e = dkv[(size_t) i * (size_t) dl + (size_t) l];
                    e = {};
                    e.kc = ds.dk[(size_t) l];
                    e.vc = ds.dv[(size_t) l];
                }
            }
        }
        // Pack SegKv layer-major [layer][batch_dev_slots] for contiguous L1 locality across segments within each layer.
        auto* kv_h = reinterpret_cast<SegKv*>(base_h + sh_->batch_dev_kv_off);
        const size_t stride = (size_t) sh_->batch_dev_slots;
        for (int l = 0; l < g_.n_layers; ++l) {
            SegKv* row = kv_h + (size_t) l * stride;
            for (int i = 0; i < v.n; ++i) row[i] = static_cast<const Session*>(v.ss[i])->caches_[(size_t) l];
        }
        const size_t words = (size_t) sh_->R * (kTreeSlots + 1);
        auto* tables = sh_->tree_h + bslot * words;
        if (any_tree) {
            auto* depths = tables + (size_t) sh_->R * kTreeSlots;
            for (int i = 0; i < v.n; ++i) {
                const auto& slot = *static_cast<Session*>(v.ss[i]);
                const auto& seg = v.w.segs[(size_t) i];
                const int32_t start = (int32_t) v.reqs[i].pos;
                for (int t = 0; t < seg.rows; ++t) {
                    const int row = seg.row0 + t;
                    auto* tab = tables + (size_t) row * kTreeSlots;
                    depths[row] = batch_pos[row] - start;
                    tab[0] = slot.tree_segment_ ? start : INT32_MAX;
                    if (!slot.tree_segment_) continue;
                    const auto& tr = *slot.ds_->tree_h;
                    for (int u = t; u >= 0; u = tr.parent[u]) tab[1 + tr.depth[u]] = start + u;
                }
            }
        }
        const size_t copy_bytes = commit ? sh_->batch_dev_bytes : sh_->batch_dev_dmeta_off;
        if (cudaMemcpyAsync(sh_->batch_dev, base_h, copy_bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
            (any_tree && cudaMemcpyAsync(sh_->tree, tables, words * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) ||
            cudaEventRecord(sh_->batch_ev[bslot], stream_) != cudaSuccess) {
            // The copy can still own base_h even though the event was never recorded.
            (void) cudaGetLastError();
            sh_->batch_stage_broken = cudaStreamSynchronize(stream_) != cudaSuccess;
            err = "batch segment staging failed";
            return false;
        }
        ++sh_->batch_stage_n;
        key.push_back((uint64_t) rg_win);
        key.push_back((uint64_t) rg_glob);
        key.push_back((uint64_t) ngrp_win);
        key.push_back((uint64_t) ngrp_glob);
        key.push_back(batch_graph_flags(v, commit));
    }
    if (commit) {   // the drafter context's positions (batch_commit, in the graph)
        int32_t* h = ds_->cpos_h;
        for (int r = 0; r < v.w.rows; ++r) h[r * 3] = h[r * 3 + 1] = h[r * 3 + 2] = v.w.positions[(size_t) r];
        cudaMemcpyAsync(sh_->draft.cpos, h, (size_t) v.w.rows * 3 * 4, cudaMemcpyHostToDevice, stream_);
    }
    tree_view_ = any_tree ? &v : nullptr;
    together_ = false;
    return true;
}

// The driver's pick copy is complete. Paths increase strictly, so rewriting picks in place never
// clobbers a later node. Leave the borrowed logits in their original rows until the next generation.
bool Session::finish_trees(const model::BatchView& v) {
    for (int i = 0; i < v.n; ++i) {
        auto& slot = *static_cast<Session*>(v.ss[i]);
        const auto& seg = v.w.segs[(size_t) i];
        const auto& r = v.reqs[i];
        sh_->pending_sessions[sh_->pending_count++] = &slot;
        auto& p = slot.pending_;
        p.pos = r.pos;
        p.row0 = seg.row0;
        p.segment = i;
        p.rows = seg.rows;
        if (!slot.tree_segment_) {
            std::copy_n(r.tokens, seg.rows, p.tokens);
            continue;
        }
        const auto& tr = *slot.ds_->tree_h;
        auto* picks = together_ ? pick_h_ + seg.row0 : slot.pick_h_;
        int n = 0;
        for (int node = 0; node < seg.rows;) {
            slot.tree_path_[n] = (uint8_t) node;
            p.tokens[n] = tr.tokens[node];
            const int32_t pick = picks[node];
            picks[n++] = pick;
            int c = node + 1;
            while (c < seg.rows && (tr.parent[c] != node || tr.tokens[c] != pick)) ++c;
            node = c;
        }
        slot.has_tree_path_ = true;
        slot.head_rows_ = p.rows = n;
        *r.tree_accepted = n - 1;
        if (r.next_token) picks[seg.rows - 1] = picks[n - 1];
        if (r.logits)
            std::copy_n(slot.tree_logits_h_ + (size_t) slot.tree_path_[n - 1] * g_.n_vocab, g_.n_vocab, r.logits);
    }
    return true;
}

bool Session::can_batch_tree() const {
    return !m_.cut().split() && !m_.adapters() && !m_.kv_host_vmm() && !m_.pack().mx8 && !m_.pack().stq_trunk() &&
           (m_.kv_type() == KvType::I8 || m_.kv_type() == KvType::F16) && g_.n_layers <= kTreeLayers &&
           batch_dev_segs() && sh_->tree_h && max_window() == kRows && g_.draft.block == kRows && batch_rows() >= 2 * kRows;
}

void Session::discard_pending_tree() {
    if (!pending_.rows) return;
    pending_ = {};
    auto* first = sh_->pending_sessions;
    auto* end = first + sh_->pending_count;
    auto* last = std::remove(first, end, this);
    std::fill(last, end, nullptr);
    sh_->pending_count = (int) (last - first);
}

// The segment table and taps belong to one generation, even when the next user is a disjoint slot.
model::Result Session::flush_pending_tree_commit() const {
    if (sh_->batch_stage_broken) return {model::Status::Error, "museglimmer: batch scratch unavailable"};
    const int n = sh_->pending_count;
    if (!n) return {};
    model::ModelSession* sessions[kTreeBatchMaxSlots];
    int kept[kTreeBatchMaxSlots];
    for (int i = 0; i < n; ++i) {
        sessions[i] = sh_->pending_sessions[i];
        kept[i] = sh_->pending_sessions[i]->pending_.rows;
    }
    return sessions[0]->decode_kept(sessions, kept, n);
}

model::Result Session::acquire_scratch() {
    if (auto result = flush_pending_tree_commit(); !result.ok()) return result;
    if (sh_->commit_pending && cudaStreamWaitEvent(stream_, sh_->draft_done, 0) != cudaSuccess)
        return {model::Status::Error, "museglimmer: kept context dependency failed"};
    return {};
}

// Reuse the staged KV descriptors until the next verify. Compact all selected paths in one grid,
// then project only the kept taps. The positions travel with the gather, without a host upload.
model::Result Session::decode_kept(model::ModelSession* const* sessions, const int* kept, int n) {
    if (!sessions || !kept || n < 1 || sessions[0] != this || sh_->batch_stage_broken)
        return {model::Status::Error, "museglimmer: invalid kept batch"};
    if (!sh_->pending_count) {
        // Linear rounds can have more slots than a tree batch.
        if (n > m_.sessions()) return {model::Status::Error, "museglimmer: invalid linear batch"};
        return {};
    }
    if (n > kTreeBatchMaxSlots || n != sh_->pending_count || !can_batch_tree())
        return {model::Status::Error, "museglimmer: invalid tree batch"};
    TreeCompactBatch tc;
    tc.dev_kv = reinterpret_cast<const SegKv*>(static_cast<const uint8_t*>(sh_->batch_dev) + sh_->batch_dev_kv_off);
    tc.kv_stride = sh_->batch_dev_slots;
    tc.n_layers = g_.n_layers;
    for (int l = 0; l < tc.n_layers; ++l)
        tc.cell_bytes[l] = (int) kv_cell_bytes(m_.layer_kv_type(l), g_.n_kv, g_.hd);
    KeptRows gather;
    model::BatchWindow w;
    model::BatchSession* peers[kTreeBatchMaxSlots];
    for (int i = 0; i < n; ++i) {
        auto* slot = sh_->pending_sessions[i];
        if (!slot || sessions[i] != slot || std::find(sessions, sessions + i, sessions[i]) != sessions + i ||
            slot->sh_ != sh_ || slot->batch_logits_gen_ != sh_->blog_gen || !slot->ds_ ||
            kept[i] < 1 || kept[i] > slot->pending_.rows || w.rows + kept[i] > sh_->R)
            return {model::Status::Error, "museglimmer: invalid kept prefix"};
        peers[i] = slot;
        const auto& p = slot->pending_;
        const size_t need = slot->hist_.size() + kept[i];
        if (need > slot->hist_.capacity()) slot->hist_.reserve(std::max(need, 2 * slot->hist_.capacity()));
        w.segs.push_back({w.rows, kept[i], p.pos});
        for (int j = 0; j < kept[i]; ++j) {
            gather.row[w.rows] = p.row0 + (slot->has_tree_path_ ? slot->tree_path_[j] : j);
            gather.pos[w.rows++] = (int32_t) p.pos + j;
        }
        if (!slot->has_tree_path_ || slot->tree_path_[kept[i] - 1] == kept[i] - 1) continue;
        const int k = tc.n_slots++;
        tc.w0[k] = p.pos;
        tc.seg_idx[k] = p.segment;
        tc.len[k] = kept[i];
        std::copy_n(slot->tree_path_, kept[i], tc.path[k]);
    }
    const core::OnDevice on0(m_.device_of(0));
    if (cudaStreamWaitEvent(stream_, sh_->draft_done, 0) != cudaSuccess)
        return {model::Status::Error, "museglimmer: previous kept context dependency failed"};
    // Compaction overwrites source cells. Never replay it, even if a later launch or dependency fails.
    auto fail = [&]() -> model::Result {
        if (cudaStreamSynchronize(stream_) != cudaSuccess) sh_->batch_stage_broken = true;
        for (int i = 0; i < n; ++i) {
            auto& slot = *static_cast<Session*>(peers[i]);
            slot.pending_ = {};
            sh_->pending_sessions[i] = nullptr;
            slot.stale_ = true;
            slot.cells_valid_ = slot.head_rows_ = 0;
            slot.has_tree_path_ = false;
            slot.batch_logits_ = nullptr;
            slot.draft_reset(0);
        }
        sh_->pending_count = 0;
        return {model::Status::Error, "museglimmer: kept context submission failed"};
    };
    try {
        tree_compact_batch(tc, stream_);
        auto& d = sh_->draft;
        gather_f32_rows(d.dacc, d.dtmp, g_.n_embd, sh_->R, gather, w.rows, x_->io + x_->R, d.cpos, stream_);
        model::BatchView v{w, peers, nullptr, nullptr, n, stream_};
        batch_commit(v, d.dtmp);
        if (cudaGetLastError() != cudaSuccess || cudaEventRecord(sh_->draft_done, stream_) != cudaSuccess) return fail();
        sh_->commit_pending = true;
        for (int i = 1; i < n; ++i)
            if (cudaStreamWaitEvent(sh_->pending_sessions[i]->stream_, sh_->draft_done, 0) != cudaSuccess) return fail();
    } catch (...) {
        return fail();
    }
    for (int i = 0; i < n; ++i) {
        auto& slot = *sh_->pending_sessions[i];
        auto& p = slot.pending_;
        slot.hist_.resize((size_t) std::min<int64_t>(p.pos, (int64_t) slot.hist_.size()));
        slot.hist_.insert(slot.hist_.end(), p.tokens, p.tokens + kept[i]);
        slot.cells_valid_ = p.pos + kept[i];
        note_commit(*slot.ds_, p.pos, kept[i]);
        p = {};
        sh_->pending_sessions[i] = nullptr;
    }
    sh_->pending_count = 0;
    return {};
}

bool Session::batch_end(std::optional<cudaError_t> synced) {
    bool ok = synced == cudaSuccess;
    if (tree_view_) {
        const auto* v = tree_view_;
        tree_view_ = nullptr;
        return ok && !tree_copy_failed_ && finish_trees(*v);
    }
    if (pipe_active_) {
        pipe_active_ = false;
        active_blog_ = nullptr;
        if (sh_ && sh_->split && sh_->split->pipe_on) {
            SplitShared& sp = *sh_->split;
            SplitShared::PipeChain& pc = sp.pipe[pipe_chain_];
            bool drained = true;
            if (!ok) {
                {
                    const core::OnDevice on0(sp.cards[0].dev);
                    if (pc.stage0_done && cudaEventSynchronize(pc.stage0_done) != cudaSuccess) drained = false;
                }
                if (sp.cards.size() > 1 && sp.cards[1].stream) {
                    const core::OnDevice on1(sp.cards[1].dev);
                    if (cudaStreamSynchronize(sp.cards[1].stream) != cudaSuccess) drained = false;
                }
                {
                    const core::OnDevice on0(sp.cards[0].dev);
                    if (sp.head_stream && cudaStreamSynchronize(sp.head_stream) != cudaSuccess) drained = false;
                }
                (void) cudaGetLastError();
            }
            const core::OnDevice on0(sp.cards[0].dev);
            if (!drained || cudaEventRecord(pc.chain_free, sp.head_stream) != cudaSuccess) {
                sp.pipe_broken.store(true, std::memory_order_release);
                ok = false;
            }
        }
    }
    return ok;
}

bool Session::batch_forward(const model::BatchView& v, std::string& err) {
    mirrored_ = 0;
    view_ = &v;
    const int head = batch_has_head(v) ? v.w.rows : 0;
    bool ok = true;
    if (m_.cut().split()) ok = split_window(v.w.rows, head, sh_->blog, 0, err);
    else body(v.w.rows, head, sh_->blog, tree_view_ != nullptr);
    if (ok && !tree_view_ && ds_ && !no_context(v)) batch_commit(v);   // every segment's rows into its session's rings (batch_draft.cpp)
    view_ = nullptr;
    return ok;
}

void Session::batch_take(const model::BatchView& v, int i) {
    const core::OnDevice on0(m_.device_of(0));
    const model::DecodeRequest& r = v.reqs[i];
    const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
    Session* lead = static_cast<Session*>(v.ss[0]);
    const float* blog = lead->active_blog_ ? lead->active_blog_ : sh_->blog;
    const int h = v.head[i];
    const int64_t V = g_.n_vocab;
    has_tree_path_ = false;
    if (lead->tree_view_) {
        head_rows_ = h;
        batch_logits_ = h ? const_cast<float*>(blog) + (size_t) (sg.row0 + sg.rows - h) * V : nullptr;
        if (r.logits) {
            const auto e = tree_segment_
                ? cudaMemcpyAsync(tree_logits_h_, batch_logits_, (size_t) h * V * 4, cudaMemcpyDeviceToHost, v.stream)
                : cudaMemcpyAsync(r.logits, batch_logits_ + (size_t) (h - 1) * V, (size_t) V * 4, cudaMemcpyDeviceToHost, v.stream);
            if (e != cudaSuccess) lead->tree_copy_failed_ = true;
        }
        batch_logits_gen_ = sh_->blog_gen;
        return;
    }
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    hist_.insert(hist_.end(), r.tokens, r.tokens + r.n_tokens);
    cells_valid_ = r.pos + r.n_tokens;
    if (ds_) {
        if (no_context(v)) draft_reset(r.pos + r.n_tokens);   // a rewind can put these missing rows inside the old ring
        else note_commit(*ds_, r.pos, r.n_tokens);   // batch_commit wrote them
    }
    head_rows_ = h;
    if (h == 0) {
        batch_logits_ = nullptr;
        return;
    }
    const float* src = blog + (size_t) (sg.row0 + sg.rows - h) * V;
    if (!m_.cut().split()) {
        batch_logits_ = const_cast<float*>(src);
        batch_logits_gen_ = sh_->blog_gen;
        if (r.logits) cudaMemcpyAsync(r.logits, src + (size_t) (h - 1) * V, (size_t) V * 4, cudaMemcpyDeviceToHost, v.stream);
        return;
    }
    batch_logits_ = nullptr;
    cudaMemcpyAsync(logits_, src, (size_t) h * V * 4, cudaMemcpyDeviceToDevice, v.stream);
    if (r.logits) cudaMemcpyAsync(r.logits, logits_ + (size_t) (h - 1) * V, (size_t) V * 4, cudaMemcpyDeviceToHost, v.stream);
}

// Batched draw for a multi-slot window: all-greedy (one argmax launch) or all-sampled with top_k <= 64
// (one sample_rows_sorted launch over sh_->blog, matching per-slot sample_tokens bit-for-bit).
bool Session::batch_draw_together(const model::BatchView& v) {
    sh_->batch_draw_sampled = false;
    if (v.n < 2 || v.w.rows > kBatchRows) return false;
    bool all_greedy = true;
    for (int i = 0; i < v.n; ++i) {
        const auto& r = v.reqs[i];
        const auto* sp = r.sampling;
        if (v.head[i] != v.w.segs[(size_t) i].rows || (r.history && r.history_len > 0) ||
            static_cast<Session*>(v.ss[i])->draws_.bias())
            return false;
        if (sp && (!(sp->greedy || sp->temperature <= 0.f) || sp->allow_mask || sp->penalty_last_n > 0))
            all_greedy = false;
    }
    if (all_greedy) return true;
    for (int i = 0; i < v.n; ++i) {
        const auto& r = v.reqs[i];
        const auto& sg = v.w.segs[(size_t) i];
        const auto* sp = r.sampling;
        if (!sp || !bk::sampler_rows_batchable(*sp)) return false;
        for (int j = 0; j < sg.rows; ++j) {
            bk::SamplerParams rp = *sp;
            const auto& slot = *static_cast<Session*>(v.ss[i]);
            rp.counter = sp->counter + (uint64_t) (slot.tree_segment_ ? slot.ds_->tree_h->depth[j] : j);
            sh_->batch_row_p[sg.row0 + j] = rp;
        }
    }
    if (!bk::sample_rows_supported(sh_->batch_row_p, v.w.rows, g_.n_vocab, v.stream)) return false;
    sh_->batch_draw_sampled = true;
    return true;
}

bool Session::batch_draw_all(const model::BatchView& v, const int32_t** picks, std::string& err) {
    const core::OnDevice on0(m_.device_of(0));
    together_ = true;
    const float* blog = active_blog_ ? active_blog_ : sh_->blog;
    bk::SamplerParams greedy;
    greedy.greedy = true;
    greedy.temperature = 0.f;
    if (sh_->batch_draw_sampled) {
        bk::sample_rows_sorted(blog, v.w.rows, g_.n_vocab, nullptr, 0, sh_->batch_row_p, pick_, v.stream);
    } else {
        bk::sample_tokens(blog, v.w.rows, g_.n_vocab, nullptr, 0, greedy, pick_, v.stream);
    }
    if (cudaMemcpyAsync(pick_h_, pick_, (size_t) v.w.rows * 4, cudaMemcpyDeviceToHost, v.stream) != cudaSuccess) {
        err = "the batch pick failed";
        return false;
    }
    for (int i = 0; i < v.n; ++i) {
        auto& slot = *static_cast<Session*>(v.ss[i]);
        slot.history_len_ = 0;
        slot.sampling_ = v.reqs[i].sampling ? *v.reqs[i].sampling : greedy;
        slot.sampling_.logit_bias = nullptr;
        picks[i] = pick_h_ + v.w.segs[(size_t) i].row0;
    }
    return true;
}

model::Result Session::set_logit_bias(const float* bias) {
    std::string e;
    if (!draws_.set_bias(bias, stream_, e)) return {model::Status::Error, "museglimmer: " + e};
    return {};
}

model::Result Session::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    std::string e;
    if (!active_logits() || row < 0 || row >= head_rows_) return {model::Status::Error, "museglimmer: the row is not in the last window"};
    int32_t t = 0;
    int map[kRows];
    if (!draws_.redraw(head_rows(map), row, sampling_, allow_mask, bias, false, pick_, &t, e))
        return {model::Status::Error, "museglimmer: " + e};
    token = t;
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (!active_logits() || row0 < 0 || n < 1 || row0 > head_rows_ || n > head_rows_ - row0)
        return {model::Status::Error, "museglimmer: the session keeps the last window's logits only"};
    float* d_out = lp_ + bk::row_logprobs_scratch_floats(n, g_.n_vocab);
    int map[kRows];
    if (draws_.logprobs(head_rows(map), row0, n, picks, top, lp_, d_out, pick_, out) != core::HeadDraws::Logprobs::ok)
        return {model::Status::Error, "museglimmer: the log probabilities failed"};
    return {};
}

// the KV format and the weights' placement (a community row reads both)
std::string Session::info_words() const {
    return std::string("kv=") + kv_name(m_.kv_type()) + " gpu_weight_bytes=" + std::to_string(m_.weight_bytes()) +
           " host_weight_bytes=" + std::to_string(m_.host_selector_bytes()) +
           " host_embedding_bytes=" + std::to_string(m_.host_embedding_bytes()) + " " +
           program::spill_words({});
}

// The weights as the server's map: each layer's projection bytes, all on the one card.
bool Session::weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    const std::vector<uint64_t>& bytes = m_.layer_bytes();
    if (bytes.empty()) return false;
    total = 0;
    for (const uint64_t b : bytes) total += (int64_t) b;
    core::weight_map_build(bytes, std::vector<uint8_t>(bytes.size(), (uint8_t) core::ExpertHome::Vram), homes, routed);
    return true;
}

// SLEEP / WAKE: every weight stays on the card, so the session has nothing to lend: ok, no slots, SLEEP goes on to the
// driver.
model::Result Session::set_low_memory(bool, int64_t&) {
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the session stream failed"};
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    const float* lg = active_logits();
    if (!lg || row < 0 || row >= head_rows_) return {model::Status::Error, "museglimmer: no logits for that row"};
    if (batch_logits_ && has_tree_path_) row = tree_path_[row];
    if (core::device_copy(out, lg + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "museglimmer: copying the logits failed"};
    return {};
}

model::Result Session::set_history(const int32_t* tokens, int64_t n) {
    discard_pending_tree();
    keep_before(n);
    hist_.assign(tokens, tokens + n);
    return {};
}

}  // namespace basalt::models::museglimmer
