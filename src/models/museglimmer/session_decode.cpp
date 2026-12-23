// src/models/museglimmer/session_decode.cpp - a Muse Glimmer session's decode windows (its own and a batch's) and the sampling
// calls on a window's rows.
#include "models/museglimmer/session_internal.hpp"

namespace basalt::models::museglimmer {

model::Result Session::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens < 1) return {model::Status::Error, "museglimmer: an empty window"};
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "museglimmer: the window runs past the context"};
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) return b;
    if (model::Result t; tree_window(r, t)) return t;
    std::string err;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    const int cap = m_.verify_rows();
    for (int t0 = 0; t0 < r.n_tokens; t0 += cap) {
        const int n = std::min(cap, r.n_tokens - t0);
        const bool last = t0 + n == r.n_tokens;
        const bool want = r.row_tokens || (last && (r.next_token || r.logits));
        const int head = !want ? 0 : r.row_tokens ? n : 1;
        if (!forward(r.tokens + t0, n, r.pos + t0, head, err)) return {model::Status::Error, "museglimmer: " + err};
        draft_commit(x_->draft.dacc, n, r.pos + t0, stream_);
        for (int i = 0; i < n; ++i) hist_.push_back(r.tokens[t0 + i]);
        head_rows_ = head;
        if (!want) continue;
        const int32_t* p = draw(r, t0, head, err, stream_);
        if (!p || core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the pick failed"};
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
// out: the kept path is shorter, never wrong. A split's windows run on several cards, which hold no tree: they verify
// the path.
bool Session::tree_window(const model::DecodeRequest& r, model::Result& res) {
    if (!ds_ || !ds_->tree_ready) return false;
    ds_->tree_ready = false;
    const bk::DraftTree& tr = *ds_->tree_h;
    if (view_ || m_.cut().split() || !r.tree_accepted || !r.row_tokens || r.history_len > 0 || r.n_tokens < 2 || tr.n_nodes > kTreeNodes ||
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
    int32_t* depth = tree_h_ + (size_t) kRows * kTreeSlots;
    for (int t = 0; t < N; ++t) {
        depth[t] = dep[t];
        pos[t] = (int32_t) (r.pos + dep[t]);
        int32_t* row = tab + (size_t) t * kTreeSlots;
        row[0] = (int32_t) r.pos;
        for (int u = t; u >= 0; u = par[u]) row[1 + dep[u]] = (int32_t) (r.pos + u);
    }
    std::string err;
    if (!forward(tok, N, r.pos, N, err, pos, true)) {
        res = {model::Status::Error, "museglimmer: " + err};
        return true;
    }
    head_rows_ = N;
    const int32_t* p = draw(r, 0, N, err, stream_, x_->tree + (size_t) kRows * kTreeSlots);
    if (!p || core::window_sync::host_sync(stream_) != cudaSuccess) {
        res = {model::Status::Error, "museglimmer: the pick failed"};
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
        tc.n = g_.n_layers;
        for (int l = 0; l < g_.n_layers; ++l) {
            tc.c[l] = caches_[(size_t) l];
            tc.cell_bytes[l] = (int32_t) kv_cell_bytes(m_.layer_kv_type(l), g_.n_kv, g_.hd);
        }
        tc.w0 = r.pos;
        tree_compact(tc, stream_);
        float* dacc = x_->draft.dacc;
        for (int k = 1; k < L; ++k)
            if (tc.path[k] != k) {
                cudaMemcpyAsync(dacc + (size_t) k * E, dacc + (size_t) tc.path[k] * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
                cudaMemcpyAsync(logits_ + (size_t) k * V, logits_ + (size_t) tc.path[k] * V, (size_t) V * 4, cudaMemcpyDeviceToDevice,
                                stream_);
            }
    }
    draft_commit(x_->draft.dacc, L, r.pos, stream_);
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
    if (stale_) {
        err = stale().message;
        return false;
    }
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) {
        err = b.message;
        return false;
    }
    return true;
}

bool Session::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string&) {
    stage(v.w.tokens.data(), v.w.rows, 0, v.w.positions.data());
    const bool commit = ds_ && !no_context(v);
    key.push_back((uint64_t) commit);
    const int slot = (int) (sh_->kv_stage_n++ % kStage);
    core::window_sync::host_sync(sh_->kv_ev[slot]);
    if (sh_->kv_segs_h) {
        KvSegs* h = sh_->kv_segs_h + (size_t) slot * g_.n_layers;
        const bk::WindowSegs at = v.w.device_segs();
        for (int l = 0; l < g_.n_layers; ++l) {
            KvSegs& dst = h[l];
            dst = KvSegs{};
            dst.at = at;
            for (int i = 0; i < v.n; ++i) dst.c[i] = static_cast<const Session*>(v.ss[i])->caches_[(size_t) l];
        }
        const int n0 = m_.cut().end(0);
        cudaMemcpyAsync(sh_->kv_segs, h, (size_t) n0 * sizeof(KvSegs), cudaMemcpyHostToDevice, stream_);
    }
    if (commit) {   // the drafter context's positions and per-layer PrepSegs (batch_commit, in the graph)
        int32_t* h = ds_->cpos_h;
        for (int r = 0; r < v.w.rows; ++r) h[r * 3] = h[r * 3 + 1] = h[r * 3 + 2] = v.w.positions[(size_t) r];
        cudaMemcpyAsync(sh_->draft.cpos, h, (size_t) v.w.rows * 3 * 4, cudaMemcpyHostToDevice, stream_);
        if (sh_->pseg_h && sh_->draft.pseg) {
            const int dl = m_.drafter().g.layers;
            kernels::PrepSegs* ph = sh_->pseg_h + (size_t) slot * dl;
            for (int l = 0; l < dl; ++l) {
                kernels::PrepSegs& ps = ph[l];
                ps = kernels::PrepSegs{};
                ps.n = v.n;
                for (int i = 0; i < v.n; ++i) {
                    ps.row0[i] = v.w.segs[(size_t) i].row0;
                    ps.cell0[i] = x_->io + x_->R + ps.row0[i];
                    DraftState& ds = *static_cast<Session*>(v.ss[i])->ds_;
                    ps.kc[i] = ds.dk[(size_t) l];
                    ps.vc[i] = ds.dv[(size_t) l];
                }
                ps.row0[v.n] = v.w.rows;
            }
            cudaMemcpyAsync(sh_->draft.pseg, ph, (size_t) dl * sizeof(kernels::PrepSegs), cudaMemcpyHostToDevice, stream_);
        }
    }
    if (sh_->kv_segs_h) cudaEventRecord(sh_->kv_ev[slot], stream_);
    return true;
}

bool Session::batch_forward(const model::BatchView& v, std::string& err) {
    view_ = &v;
    bool ok = true;
    if (m_.cut().split()) ok = split_window(v.w.rows, v.w.rows, sh_->blog, 0, err);
    else body(v.w.rows, v.w.rows, sh_->blog);
    if (ok && ds_ && !no_context(v)) batch_commit(v);   // every segment's rows into its session's rings (batch_draft.cpp)
    view_ = nullptr;
    return ok;
}

void Session::batch_take(const model::BatchView& v, int i) {
    const model::DecodeRequest& r = v.reqs[i];
    const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
    const int h = v.head[i];
    const int64_t V = g_.n_vocab;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    hist_.insert(hist_.end(), r.tokens, r.tokens + r.n_tokens);
    if (ds_ && !no_context(v)) note_commit(*ds_, r.pos, r.n_tokens);   // batch_commit wrote them
    head_rows_ = h;
    if (h == 0) return;
    logits_src_ = sh_->blog + (size_t) (sg.row0 + sg.rows - h) * V;
    if (r.logits) cudaMemcpyAsync(r.logits, logits_src_ + (size_t) (h - 1) * V, (size_t) V * 4, cudaMemcpyDeviceToHost, v.stream);
}

// Batch all picks when possible: all-greedy (any segment width), homogeneous sampled (any top_k),
// or heterogeneous narrow sampled / mixed greedy+sampled (top_k <= 32).
bool Session::batch_draw_together(const model::BatchView& v) {
    sh_->draw_mode = Shared::BatchDraw::None;
    if (v.n < 2 || v.w.rows > kBatchRows) return false;
    bool all_greedy = true;
    for (int i = 0; i < v.n; ++i) {
        const auto& r = v.reqs[i];
        const auto* sp = r.sampling;
        const bool is_greedy = !sp || sp->greedy || sp->temperature <= 0.f;
        if (v.head[i] != v.w.segs[(size_t) i].rows || (r.history && r.history_len > 0) ||
            static_cast<Session*>(v.ss[i])->draws_.bias() ||
            (sp && (sp->allow_mask || sp->penalty_last_n > 0))) {
            all_greedy = false;
            break;
        }
        if (!is_greedy) all_greedy = false;
    }
    if (all_greedy) {
        sh_->draw_mode = Shared::BatchDraw::Greedy;
        return true;
    }
    const model::BatchWindow::Seg& s0 = v.w.segs[0];
    bk::SamplerParams* own = sh_->rows_p;
    bool same_sampled = true;
    bool any_greedy = false;
    for (int i = 0; i < v.n; ++i) {
        const auto& r = v.reqs[i];
        const auto& sg = v.w.segs[(size_t) i];
        if (v.head[i] != 1 || sg.rows != 1 || sg.row0 != s0.row0 + i || (r.history && r.history_len > 0)) return false;
        if (r.sampling) {
            own[i] = *r.sampling;
        } else {
            own[i] = bk::SamplerParams{};
            own[i].greedy = true;
            own[i].temperature = 0.f;
        }
        own[i].logit_bias = static_cast<Session*>(v.ss[i])->draws_.bias();
        if (own[i].greedy || own[i].temperature <= 0.f) any_greedy = true;
        if (!bk::sampler_rows_batchable(own[i]) || (i > 0 && !bk::sampler_rows_share(own[0], own[i]))) same_sampled = false;
    }
    if (same_sampled && sh_->draw_ids) {
        sh_->draw_mode = Shared::BatchDraw::Shared;
        return true;
    }
    if (bk::sample_rows_supported(own, v.n, (int) g_.n_vocab, v.stream)) {
        for (int i = 0; i < v.n; ++i)
            if ((own[i].greedy || own[i].temperature <= 0.f) && (own[i].logit_bias || own[i].allow_mask || own[i].penalty_last_n > 0))
                return false;
        (void) any_greedy;
        sh_->draw_mode = Shared::BatchDraw::Sorted;
        return true;
    }
    return false;
}

bool Session::batch_draw_all(const model::BatchView& v, const int32_t** picks, std::string& err) {
    const auto mode = sh_->draw_mode;
    sh_->draw_mode = Shared::BatchDraw::None;
    bk::SamplerParams greedy;
    greedy.greedy = true;
    greedy.temperature = 0.f;
    if (mode == Shared::BatchDraw::Greedy) {
        bk::sample_tokens(sh_->blog, v.w.rows, g_.n_vocab, nullptr, 0, greedy, pick_, v.stream);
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
    const bk::SamplerParams* own = sh_->rows_p;
    const int row0 = v.w.segs[0].row0;
    const float* logits0 = sh_->blog + (size_t) row0 * g_.n_vocab;
    if (mode == Shared::BatchDraw::Shared) {
        uint64_t* ids = sh_->draw_ids_h;
        for (int i = 0; i < v.n; ++i) {
            auto& slot = *static_cast<Session*>(v.ss[i]);
            ids[i] = own[i].seed;
            ids[kBatchRows + i] = own[i].counter;
            slot.history_len_ = 0;
            slot.sampling_ = own[i];
        }
        bk::SamplerParams shared = own[0];
        shared.row_seeds = sh_->draw_ids;
        shared.row_counters = sh_->draw_ids + kBatchRows;
        if (cudaMemcpyAsync(sh_->draw_ids, ids, (size_t) 2 * kBatchRows * sizeof(uint64_t), cudaMemcpyHostToDevice, v.stream) != cudaSuccess) {
            err = "the batch pick failed";
            return false;
        }
        bk::sample_tokens(logits0, v.n, g_.n_vocab, nullptr, 0, shared, pick_, v.stream);
    } else if (mode == Shared::BatchDraw::Sorted) {
        bk::sample_rows_sorted(logits0, v.n, (int) g_.n_vocab, nullptr, 0, own, pick_, v.stream);
        for (int i = 0; i < v.n; ++i) {
            auto& slot = *static_cast<Session*>(v.ss[i]);
            slot.history_len_ = 0;
            slot.sampling_ = own[i];
            if (own[i].greedy || own[i].temperature <= 0.f)
                bk::sample_tokens(logits0 + (size_t) i * g_.n_vocab, 1, g_.n_vocab, nullptr, 0, own[i], pick_ + i, v.stream);
        }
    } else {
        err = "unexpected batch draw mode";
        return false;
    }
    if (cudaMemcpyAsync(pick_h_, pick_, (size_t) v.n * 4, cudaMemcpyDeviceToHost, v.stream) != cudaSuccess) {
        err = "the batch pick failed";
        return false;
    }
    for (int i = 0; i < v.n; ++i) picks[i] = pick_h_ + i;
    return true;
}

model::Result Session::set_logit_bias(const float* bias) {
    std::string e;
    if (!draws_.set_bias(bias, stream_, e)) return {model::Status::Error, "museglimmer: " + e};
    return {};
}

model::Result Session::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    std::string e;
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "museglimmer: the row is not in the last window"};
    int32_t t = 0;
    if (!draws_.redraw(head_rows(), row, sampling_, allow_mask, bias, false, pick_, &t, e))
        return {model::Status::Error, "museglimmer: " + e};
    token = t;
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (row0 < 0 || n < 1 || row0 + n > head_rows_) return {model::Status::Error, "museglimmer: the session keeps the last window's logits only"};
    float* d_out = lp_ + bk::row_logprobs_scratch_floats(n, g_.n_vocab);
    if (draws_.logprobs(head_rows(), row0, n, picks, top, lp_, d_out, pick_, out) != core::HeadDraws::Logprobs::ok)
        return {model::Status::Error, "museglimmer: the log probabilities failed"};
    return {};
}

// the KV format and the weights' placement (a community row reads both): every weight on the card
std::string Session::info_words() const {
    return std::string("kv=") + kv_name(m_.kv_type()) + " gpu_weight_bytes=" + std::to_string(m_.weight_bytes()) + " host_weight_bytes=0 host_embedding_bytes=0 " +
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
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "museglimmer: no logits for that row"};
    if (core::device_copy(out, logits_src_ + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "museglimmer: copying the logits failed"};
    return {};
}

model::Result Session::set_history(const int32_t* tokens, int64_t n) {
    hist_.assign(tokens, tokens + n);
    return {};
}

}  // namespace basalt::models::museglimmer
