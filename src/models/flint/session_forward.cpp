// src/models/flint/session_forward.cpp - a Flint session's forward: a call's staging, the window's graph, the layers'
// body and the draw.
#include "models/flint/session_internal.hpp"

#include "basalt/core/capture_or_direct.hpp"
#include "basalt/core/device_take.hpp"

namespace basalt::models::flint {

void* Session::alloc(size_t bytes, bool& ok) { return core::device_take(bufs_, bytes, ok); }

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
    lookups_ += (int64_t) rows * g_.n_used * g_.moe_layers();
    const uint64_t key = ((uint64_t) keys << 16) | ((uint64_t) head << 8) | (uint64_t) rows;
    auto it = graphs_.find(key);
    if (it != graphs_.end()) return it->second.launch(stream_, err) && check(err);
    if (direct_.insert(key).second || nocapture_.count(key) != 0) {   // a shape's first window runs direct, as does one without memory for its graph
        body(rows, head, keys, logits_);
        return check(err);
    }
    core::CapturedGraph gr;
    const core::CaptureRun ran = core::capture_or_direct(gr, stream_, [&] { body(rows, head, keys, logits_); },
                                                         [&](std::string& e) { return core::capture_dropped(stream_, e); }, err);
    if (ran == core::CaptureRun::Failed) return false;
    if (ran == core::CaptureRun::Captured) graphs_.emplace(key, std::move(gr));
    else nocapture_.insert(key), note_no_graph();
    return check(err);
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

// The layers and the head over `rows` rows (tokens and positions staged), the head over the last `head` rows into `logits`
// ([head][V]).
void Session::body(int rows, int head, int64_t full_keys, float* logits) {
    Shared& x = *x_;
    const int E = g_.n_embd, L = g_.n_layers;
    const int64_t qd = (int64_t) g_.n_head * kHeadDim, kd = (int64_t) g_.n_kv * kHeadDim;
    const int32_t* pos = x.io + x.R;
    bk::PdlScope pdl(true, true);
    embed_rows(m_.embedding(), x.io, rows, E, x.x, stream_);
    wg::norm_pack(x.x, m_.layer(0).attn_norm, g_.rms_eps, E, rows, x.act, nullptr, stream_);
    for (int l = 0; l < L; ++l) {   // a layer starts with its attention's input in x.act
        const LayerWeights& w = m_.layer(l);
        const LayerShape& s = w.sh;
        products({{&w.q, x.q, qd}, {&w.k, x.k, kd}, {&w.v, x.v, kd}}, wg::Epilogue::Store, x.act, rows, x.ws, stream_);
        Prep p;
        p.q = x.q, p.k = x.k, p.v = x.v, p.pos = pos, p.q_norm = w.q_norm, p.k_norm = w.k_norm;
        p.rope = m_.rope(), p.eps = g_.rms_eps, p.sh = s, p.q_out = x.qp, p.kv = kv_segs(l);
        attn_prep(p, rows, stream_);
        Attn a;
        a.q = x.qp, a.pos = pos, a.sinks = w.sinks, a.sh = s, a.kv = p.kv;
        a.max_keys = s.window > 0 ? s.window : full_keys;
        a.scratch = x.attn_scr, a.act = x.act;
        attn_rows(a, qd, rows);
        products({{&w.o, x.x, E}}, wg::Epilogue::Add, x.act, rows, x.ws, stream_);
        if (!w.router) wg::norm_pack(x.x, w.ffn_norm, g_.rms_eps, E, rows, x.act, nullptr, stream_);
        if (w.router) {   // the routed experts run on moe_stream_ while stream_ adds the shared expert to x.x
            FfnInput f;
            f.x = x.x, f.w = w.ffn_norm, f.eps = g_.rms_eps, f.act = x.act, f.xn = x.xn, f.xh = x.xh;
            ffn_input(f, rows, E, stream_);
            const int i = l - g_.lead, pairs = rows * g_.n_used;
            cudaEventRecord(fork_ev_, stream_);
            cudaStreamWaitEvent(moe_stream_, fork_ev_, 0);
            bk::router(x.xn, w.router, nullptr, rows, router_args(g_), x.rlog, x.ids, x.rw, moe_stream_);
            TierExperts& ex = *m_.experts();
            const bool off = ex.off_card();
            if (off) ex.ring(i, rows, x.xn, x.ids, moe_stream_);
            bk::moe_plan(x.ids, rows, g_.n_used, g_.n_expert, ex.tab(i), x.ex_ptr, x.ex_start, x.ex_ng, x.ex_dst, x.ex_tok, moe_stream_);
            ExpertCall c;
            c.L = bk::native_expert_layout(w.gu_type, w.d_type, E, g_.n_ff_exp);
            c.ptr = x.ex_ptr, c.start = x.ex_start, c.n_groups = x.ex_ng, c.dst = x.ex_dst, c.tok = x.ex_tok;
            c.pairs = pairs, c.n_expert = g_.n_expert, c.x = x.xh, c.h = x.ex_h, c.out = x.ex_rows;
            flint::experts(c, moe_stream_);
            if (off) ex.merge(i, rows, x.ids, x.ex_rows, moe_stream_);
            cudaEventRecord(join_ev_, moe_stream_);
        }
        mlp(w, x.x, E, x.act, x.act2, rows, x.ws, stream_);
        const bool last = l + 1 == L;
        const float* next_w = last ? m_.output_norm() : m_.layer(l + 1).attn_norm;
        if (w.router) {
            cudaStreamWaitEvent(stream_, join_ev_, 0);
            MoeEnd e;
            e.x = x.x, e.experts = x.ex_rows, e.weights = x.rw, e.k = g_.n_used, e.eps = g_.rms_eps, e.next_w = next_w, e.act = x.act;
            moe_end(e, rows, E, stream_);
        } else {
            wg::norm_pack(x.x, next_w, g_.rms_eps, E, rows, x.act, nullptr, stream_);
        }
    }
    if (head > 0)
        products({{&m_.head(), logits, (int64_t) g_.n_vocab}}, wg::Epilogue::Store,
                 static_cast<const uint16_t*>(x.act) + (size_t) (rows - head) * E, head, x.ws, stream_);
}

const int32_t* Session::draw(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t st) {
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
            d_hist_ = (int32_t*) alloc(n * 4, ok);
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
    if (cudaMemcpyAsync(pick_h_, pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        err = "the pick failed";
        return nullptr;
    }
    return pick_h_;
}

}  // namespace basalt::models::flint
