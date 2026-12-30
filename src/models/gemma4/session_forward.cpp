// src/models/gemma4/session_forward.cpp - a Gemma 4 session's forward: a call's staging, the window's graph, the layers'
// body, the drafter's chain and the draw.
#include "models/gemma4/session_internal.hpp"

#include "basalt/core/capture_or_direct.hpp"
#include "basalt/core/device_take.hpp"

namespace basalt::models::gemma4 {

// The full layers' launch bound: a power of two at least the keys of the call's last position.
int64_t Session::full_keys_of(int64_t last) {
    int64_t k = 1024;
    while (k < last + 1) k <<= 1;
    return k;
}

// A call's tokens and positions to the card (pos0.., or every row's own in `positions`); returns the full layers'
// launch bound.
int64_t Session::stage(const int32_t* tokens, int rows, int64_t pos0, const int32_t* positions) {
    const int slot = (int) (stage_n_++ % kStage);
    core::window_sync::host_sync(stage_ev_[slot]);
    const int R = x_->R;
    int32_t* io = io_h_ + (size_t) slot * 2 * kBatchRows;
    int64_t last = 0;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens[i];
        io[R + i] = positions ? positions[i] : (int32_t) (pos0 + i);
        last = std::max<int64_t>(last, io[R + i]);
    }
    cudaMemcpyAsync(x_->io, io, (size_t) 2 * R * 4, cudaMemcpyHostToDevice, stream_);
    cudaEventRecord(stage_ev_[slot], stream_);
    return full_keys_of(last);
}

bool Session::forward(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err) {
    if (m_.split()) {
        struct Reset {
            Session& s;
            ~Reset() { s.set_card(0); }
        } reset{*this};
        set_card(0);
        if (TierExperts* ex = m_.experts(0); ex && !ex->begin_window(main_stream_, err)) return false;
        {
            const core::OnDevice on(m_.card_device(1));
            if (TierExperts* ex = m_.experts(1); ex && !ex->begin_window(second_stream_, err)) {
                if (TierExperts* first = m_.experts(0)) first->abort_window();
                return false;
            }
        }
        const bool ok = launch_window(tokens, rows, pos0, head, err);
        bool good = ok;
        for (int c = 0; c < 2; ++c) {
            if (TierExperts* ex = m_.experts(c)) {
                const core::OnDevice on(m_.card_device(c));
                if (ok) {
                    ex->issue_copies();
                    ex->end_window(rows, c == 0 ? main_stream_ : second_stream_);
                } else ex->abort_window();
                if (ex->failed(err)) good = false;
            }
        }
        return good;
    }
    TierExperts* ex = m_.experts();
    if (ex && !ex->begin_window(stream_, err)) return false;
    const bool ok = launch_window(tokens, rows, pos0, head, err);
    if (ex) {
        ex->issue_copies();
        ex->end_window(rows, stream_);
    }
    return ok && (!ex || !ex->failed(err));
}

bool Session::launch_window(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err) {
    const int64_t keys = stage(tokens, rows, pos0, nullptr);
    lookups_ += (int64_t) rows * g_.n_used * g_.n_layers;
    if (m_.split()) return split_body(rows, head, keys, logits_, err);
    const uint64_t key = ((uint64_t) keys << 16) | ((uint64_t) head << 8) | (uint64_t) rows;
    auto it = graphs_.find(key);
    if (it != graphs_.end()) return it->second.launch(stream_, err) && check(err);
    if (direct_.insert(key).second || nocapture_.count(key) != 0) {   // a shape's first window runs direct, as does one without memory for its graph
        body(rows, head, keys, logits_, tap_);
        return check(err);
    }
    core::CapturedGraph gr;
    const core::CaptureRun ran = core::capture_or_direct(gr, stream_, [&] { body(rows, head, keys, logits_, tap_); },
                                                         [&](std::string& e) { return core::capture_dropped(stream_, e); }, err);
    if (ran == core::CaptureRun::Failed) return false;
    if (ran == core::CaptureRun::Captured) graphs_.emplace(key, std::move(gr));
    else nocapture_.insert(key), note_no_graph();
    return check(err);
}

bool Session::split_body(int rows, int head, int64_t keys, float* logits, std::string& err) {
    struct Reset {
        Session& s;
        ~Reset() { s.set_card(0); }
    } reset{*this};
    set_card(0);
    Shared& first = *sh_;
    const size_t residual = (size_t) rows * g_.n_embd * sizeof(float);
    const size_t act = (size_t) rows * g_.n_embd * sizeof(uint16_t);
    const size_t io = 2 * (size_t) first.R * sizeof(int32_t);
    uint8_t* h = (uint8_t*) m_.cut_stage();
    bool copied = true;
    const auto copy = [&](void* dst, const void* src, size_t n, cudaMemcpyKind kind) {
        if (copied) copied = cudaMemcpyAsync(dst, src, n, kind, stream_) == cudaSuccess;
    };
    const auto join = [&](const char* part) {
        if (cudaStreamSynchronize(stream_) == cudaSuccess && copied && check(err)) return true;
        if (err.empty()) err = std::string("the ") + part + " part's layer hand-off failed";
        return false;
    };
    body(rows, 0, keys, nullptr, nullptr, 0, m_.cut());
    copy(h, first.x, residual, cudaMemcpyDeviceToHost);
    copy(h + residual, first.act, act, cudaMemcpyDeviceToHost);
    copy(h + residual + act, first.io, io, cudaMemcpyDeviceToHost);
    if (!join("first")) return false;

    set_card(1);
    Shared& second = *split_sh_;
    copy(second.x, h, residual, cudaMemcpyHostToDevice);
    copy(second.act, h + residual, act, cudaMemcpyHostToDevice);
    copy(second.io, h + residual + act, io, cudaMemcpyHostToDevice);
    if (!copied) return join("second");
    body(rows, 0, keys, nullptr, nullptr, m_.cut(), g_.n_layers);
    if (view_) {
        for (int i = 0; i < view_->n; ++i) {
            Session* s = static_cast<Session*>(view_->ss[i]);
            const auto& sg = view_->w.segs[(size_t) i];
            if (s->tap_) copy(s->tap_, second.xn + (size_t) sg.row0 * g_.n_embd, (size_t) sg.rows * g_.n_embd * sizeof(float),
                              cudaMemcpyDeviceToDevice);
        }
    } else if (tap_) copy(tap_, second.xn, residual, cudaMemcpyDeviceToDevice);
    if (head > 0) copy(h, second.xn, residual, cudaMemcpyDeviceToHost);
    if (!join("second")) return false;
    if (head == 0) return true;

    set_card(0);
    copy(first.xn, h, residual, cudaMemcpyHostToDevice);
    if (!copied) return join("first");
    bk::PdlScope pdl(true, true);
    head_rows(rows, head, logits, nullptr);
    return check(err);
}

void Session::set_card(int card) {
    cudaSetDevice(m_.card_device(card));
    stream_ = card == 0 ? main_stream_ : second_stream_;
    x_ = card == 0 ? sh_.get() : split_sh_.get();
}

bool Session::check(std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("CUDA: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// The caches of layer l for the rows of the call: the batch window's segments, or this session's own.
KvSegs Session::kv_segs(int l) const {
    KvSegs s;
    if (!view_) {
        s.c[0] = caches_[(size_t) l];
        return s;
    }
    s.at = view_->w.device_segs();
    for (int i = 0; i < view_->n; ++i) s.c[i] = static_cast<const Session*>(view_->ss[i])->caches_[(size_t) l];
    return s;
}

// The attention of `rows` rows in groups of up to kRows (its split scratch holds kRows rows), each group's segments
// those of its rows: a row's arithmetic does not depend on the rows beside it.
void Session::attn_rows(const Attn& a, int64_t qd, int rows) {
    for (int r0 = 0; r0 < rows; r0 += kRows) {
        const int n = std::min(kRows, rows - r0);
        Attn g = a;
        g.q = a.q + (size_t) r0 * qd;
        g.pos = a.pos + r0;
        g.act = static_cast<uint16_t*>(a.act) + (size_t) r0 * qd;
        if (a.kv.at.n > 0) {   // the segments that hold rows r0 .. r0 + n - 1, their first rows from r0
            g.kv.at.n = 0;
            for (int k = 0; k < a.kv.at.n; ++k) {
                const int b = std::max(a.kv.at.row0[k], r0), e = std::min(a.kv.at.row0[k + 1], r0 + n);
                if (b >= e) continue;
                g.kv.c[g.kv.at.n] = a.kv.c[k];
                g.kv.at.row0[g.kv.at.n++] = b - r0;
            }
            g.kv.at.row0[g.kv.at.n] = n;
        }
        attn_decode(g, n, stream_);
    }
}

void Session::product(const Mat& m, float* y, int64_t ld_y, int rows) {
    wg::Call c;
    c.fmt = m.fmt;
    c.K = m.K;
    c.m[0] = {m.w, m.rows, m.scale, y, ld_y};
    c.n = 1;
    wg::gemm(c, x_->act, rows, x_->ws, stream_);
}

// The layers and the head over `rows` rows (tokens and positions staged): every row's final normed state into x.xn
// (and `tap`, when set: the drafter's input), the head over the last `head` rows into `logits` ([head][V], softcapped).
void Session::body(int rows, int head, int64_t full_keys, float* logits, float* tap, int l0, int l1) {
    Shared& x = *x_;
    const int E = g_.n_embd;
    const int64_t F = m_.n_ff_pad();
    const int32_t* tok = x.io;
    const int32_t* pos = x.io + x.R;
    bk::PdlScope pdl(true, true);
    if (l1 < 0) l1 = g_.n_layers;
    if (l0 == 0) {
        embed_rows(m_.embedding(), tok, rows, E, g_.embed_scale, x.x, stream_);
        wg::norm_pack(x.x, m_.layer(0).attn_norm, g_.rms_eps, E, rows, x.act, nullptr, stream_);
    }
    const int part = m_.card_of(l0);
    const MoeBranch& branch = moe_[part];
    TierExperts* ex = m_.experts(part);
    const bool off = ex && ex->off_card();
    for (int l = l0; l < l1; ++l) {   // a layer starts with its attention's input in x.act
        const LayerWeights& w = m_.layer(l);
        const LayerShape& s = w.sh;
        const int64_t qd = (int64_t) s.n_head * s.hd, kd = (int64_t) s.n_kv * s.hd;
        {
            wg::Call c;
            c.fmt = wg::Format::F8;
            c.K = E;
            c.m[0] = {w.q.w, w.q.rows, w.q.scale, x.q, qd};
            c.m[1] = {w.k.w, w.k.rows, w.k.scale, x.k, kd};
            c.n = 2;
            if (!s.one) {
                c.m[2] = {w.v.w, w.v.rows, w.v.scale, x.v, kd};
                c.n = 3;
            }
            wg::gemm(c, x.act, rows, x.ws, stream_);
        }
        Prep p;
        p.q = x.q, p.k = x.k, p.v = x.v, p.ldq = qd, p.ldk = kd, p.ldv = kd;
        p.pos = pos;
        p.q_norm = w.q_norm, p.k_norm = w.k_norm, p.rope = w.rope, p.eps = g_.rms_eps;
        p.sh = s;
        p.kv_type = m_.kv_type();
        p.q_out = x.qp;
        p.kv = kv_segs(l);
        attn_prep(p, rows, stream_);
        Attn a;
        a.q = x.qp, a.pos = pos, a.k_norm = w.k_norm, a.rope = w.rope, a.sh = s, a.kv_type = m_.kv_type();
        a.kv = p.kv;
        a.max_keys = s.window > 0 ? s.window : full_keys;
        a.scratch = x.attn_scr;
        a.act = x.act;
        attn_rows(a, qd, rows);
        product(w.o, x.tmp, E, rows);
        // the parallel dense MLP and routed MoE branches read x.x independently and join before ffn_end
        add_norm(x.x, x.tmp, w.post_attn, g_.rms_eps, rows, E, stream_);
        FfnEnd fe;
        fe.x = x.x, fe.mlp = x.mlp, fe.n_post = w.post_ffw, fe.scalar = w.scalar, fe.eps = g_.rms_eps;
        if (g_.moe()) {   // fork routed MoE onto branch.stream while stream_ runs the dense MLP concurrently
            cudaEventRecord(branch.fork, stream_);
            cudaStreamWaitEvent(branch.stream, branch.fork, 0);
            moe_inputs(x.x, w.pre_ffw2, g_.rms_eps, rows, E, x.xr, x.xq, branch.stream);
            bk::RouterArgs ra;
            ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = g_.n_used, ra.weight_scale = 1.f, ra.gate = bk::RouterGate::Softmax;
            bk::router(x.xr, w.router, nullptr, rows, ra, x.rlog, x.ids, x.rw, branch.stream);
            if (off) ex->ring(l, rows, x.xr, w.pre_ffw2, x.ids, branch.stream);
            bk::moe_plan(x.ids, rows, g_.n_used, g_.n_expert, ex->tab(l), x.ex_ptr, x.ex_start, x.ex_ng, x.ex_dst, x.ex_tok, branch.stream);
            bk::NativeExpertLayout L = bk::native_expert_layout(w.gu_type, w.d_type, E, g_.n_ff_exp);
            L.gelu = true;
            const int pairs = rows * g_.n_used;
            bk::native_expert_grouped(L, x.ex_ptr, x.ex_start, x.ex_ng, x.ex_dst, x.ex_tok, std::min(pairs, g_.n_expert), pairs,
                                      x.xq, x.ex_scr, x.ex_rows, branch.stream);
            if (off) ex->merge(l, rows, x.ids, x.ex_rows, branch.stream);
            cudaEventRecord(branch.join, branch.stream);
            fe.experts = x.ex_rows, fe.weights = x.rw, fe.k = g_.n_used, fe.n1 = w.post_ffw1, fe.n2 = w.post_ffw2;
        }
        wg::norm_pack(x.x, w.ffn_norm, g_.rms_eps, E, rows, x.act, nullptr, stream_);
        {
            wg::Call c;
            c.fmt = w.gate.fmt;
            c.K = E;
            c.m[0] = {w.gate.w, w.gate.rows, w.gate.scale, x.g, F};
            c.m[1] = {w.up.w, w.up.rows, w.up.scale, x.u, F};
            c.n = 2;
            wg::gemm(c, x.act, rows, x.ws, stream_);
        }
        gelu_pack(x.g, x.u, rows, g_.n_ff, F, F, x.act, stream_);
        product(w.down, x.mlp, E, rows);
        if (g_.moe()) cudaStreamWaitEvent(stream_, branch.join, 0);
        if (l + 1 < g_.n_layers) {   // the next layer's attention input, or the final norm
            fe.next_w = l + 1 == m_.cut() ? m_.cut_norm() : m_.layer(l + 1).attn_norm;
            fe.act = x.act;
        } else {
            fe.next_w = m_.output_norm(), fe.xn = x.xn;
        }
        ffn_end(fe, rows, E, stream_);
    }
    if (l1 == g_.n_layers) head_rows(rows, head, logits, tap);
}

void Session::head_rows(int rows, int head, float* logits, float* tap) {
    Shared& x = *x_;
    const int E = g_.n_embd;
    if (tap) cudaMemcpyAsync(tap, x.xn, (size_t) rows * E * 4, cudaMemcpyDeviceToDevice, stream_);
    if (head <= 0) return;
    wg::pack(x.xn + (size_t) (rows - head) * E, E, E, head, x.act, stream_);
    {
        const Mat& hm = m_.head();
        wg::Call c;
        c.fmt = wg::Format::F8;
        c.K = hm.K;
        c.m[0] = {hm.w, hm.rows, nullptr, logits, (int64_t) g_.n_vocab};
        c.m[0].row_scales = hm.scale;
        c.n = 1;
        wg::gemm(c, x.act, head, x.ws, stream_);
    }
    softcap(logits, (int64_t) head * g_.n_vocab, g_.softcap, stream_);
}

void Session::dproduct(const Mat& m, const float* x, int64_t ld_x, float* y, bool row_scales) {
    wg::pack(x, ld_x, m.K, 1, ds_.act, stream_);
    wg::Call c;
    c.fmt = wg::Format::F8;
    c.K = m.K;
    c.m[0] = {m.w, m.rows, row_scales ? nullptr : m.scale, y, m.rows};
    if (row_scales) c.m[0].row_scales = m.scale;
    c.n = 1;
    wg::gemm(c, ds_.act, 1, x_->ws, stream_);
}

// `n` drafts in a chain (launches only): each step embeds its token beside the state, runs the drafter's layers at the
// anchor's position over the model's caches, draws its pick greedily with its log probability, and hands its state on.
void Session::draft_chain(int n) {
    const DrafterWeights& dw = *m_.drafter();
    const int E = g_.n_embd, DE = dw.n_embd;
    const int32_t* pos = ds_.io;          // the anchor's position: the rotation
    const int32_t* seen = ds_.io + 1;     // the position before it: the keys' range
    bk::PdlScope pdl(true, true);
    bk::SamplerParams greedy;
    greedy.greedy = true;
    greedy.temperature = 0.f;
    for (int j = 0; j < n; ++j) {
        embed_rows(m_.embedding(m_.split() ? 1 : 0), ds_.io + 2 + j, 1, E, g_.embed_scale, ds_.in, stream_);
        dproduct(dw.pre, ds_.in, 2 * E, ds_.hs);
        for (const DrafterLayer& w : dw.layers) {
            const int64_t qd = (int64_t) w.sh.n_head * w.sh.hd;
            wg::norm_pack(ds_.hs, w.attn_norm, g_.rms_eps, DE, 1, ds_.act, nullptr, stream_);
            wg::Call c;
            c.fmt = wg::Format::F8;
            c.K = DE;
            c.m[0] = {w.q.w, w.q.rows, w.q.scale, ds_.q, qd};
            c.n = 1;
            wg::gemm(c, ds_.act, 1, x_->ws, stream_);
            Prep p;
            p.q = ds_.q, p.ldq = qd, p.pos = pos, p.q_norm = w.q_norm, p.rope = w.rope, p.eps = g_.rms_eps;
            p.sh = w.sh, p.kv_type = m_.kv_type(), p.q_out = ds_.qp, p.q_only = true;
            p.kv.c[0] = caches_[(size_t) w.source];
            attn_prep(p, 1, stream_);
            Attn a;
            a.q = ds_.qp, a.pos = seen, a.k_norm = m_.layer(w.source).k_norm, a.rope = w.rope, a.sh = w.sh;
            a.kv_type = m_.kv_type(), a.kv = p.kv, a.max_keys = w.sh.window > 0 ? w.sh.window : m_.context();
            a.scratch = ds_.attn_scr, a.out = ds_.att;
            attn_decode(a, 1, stream_);
            dproduct(w.o, ds_.att, qd, ds_.tmp);
            add_norm(ds_.hs, ds_.tmp, w.post_attn, g_.rms_eps, 1, DE, stream_);
            wg::norm_pack(ds_.hs, w.ffn_norm, g_.rms_eps, DE, 1, ds_.act, nullptr, stream_);
            wg::Call gu;
            gu.fmt = wg::Format::F8;
            gu.K = DE;
            gu.m[0] = {w.gate.w, w.gate.rows, w.gate.scale, ds_.gt, dw.n_ff_pad};
            gu.m[1] = {w.up.w, w.up.rows, w.up.scale, ds_.up, dw.n_ff_pad};
            gu.n = 2;
            wg::gemm(gu, ds_.act, 1, x_->ws, stream_);
            gelu_mul(ds_.gt, ds_.up, 1, (int) dw.n_ff_pad, dw.n_ff_pad, dw.n_ff_pad, ds_.h, stream_);
            dproduct(w.down, ds_.h, dw.n_ff_pad, ds_.mlp);
            FfnEnd fe;
            fe.x = ds_.hs, fe.mlp = ds_.mlp, fe.n_post = w.post_ffw, fe.scalar = w.scalar, fe.eps = g_.rms_eps;
            ffn_end(fe, 1, DE, stream_);
        }
        bk::rms_norm_rows(ds_.hs, dw.out_norm, 1, DE, g_.rms_eps, ds_.xn, stream_);
        dproduct(dw.head, ds_.xn, DE, ds_.logits, true);
        dproduct(dw.post, ds_.xn, DE, ds_.in + E);
        bk::sample_tokens(ds_.logits, 1, g_.n_vocab, nullptr, 0, greedy, ds_.io + 3 + j, stream_);
        bk::row_logprobs(ds_.logits, 1, g_.n_vocab, ds_.io + 3 + j, 0, ds_.lp + (size_t) j * bk::kLogprobStride, ds_.lp_scr, stream_);
    }
}

const int32_t* Session::draw(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t st) {
    if (m_.split()) set_card(0);
    bk::SamplerParams sp;
    if (r.sampling) sp = *r.sampling;
    else sp.greedy = true;
    if (!r.sampling) sp.temperature = 0.f;
    sp.counter += (uint64_t) t0;
    sp.logit_bias = draws_.bias();
    history_len_ = r.history != nullptr ? r.history_len : 0;
    if (history_len_ > 0) {
        const size_t n = (size_t) kRows * history_len_;
        if (d_hist_len_ < n) {
            bool ok = true;
            d_hist_ = (int32_t*) core::device_take(bufs_[0], n * 4, ok);
            if (!ok) {
                cudaGetLastError();
                err = "out of device memory for the sampling history";
                return nullptr;
            }
            d_hist_len_ = n;
        }
        cudaMemcpyAsync(d_hist_, r.history + (size_t) t0 * history_len_, (size_t) rows * history_len_ * 4, cudaMemcpyHostToDevice, st);
    }
    sampling_ = sp;
    bk::sample_tokens(logits_, rows, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_, st);
    if (const cudaError_t ce = cudaMemcpyAsync(pick_h_, pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, st);
        ce != cudaSuccess) {
        err = std::string("pick copy: ") + cudaGetErrorString(ce);
        return nullptr;
    }
    return pick_h_;
}

}  // namespace basalt::models::gemma4
