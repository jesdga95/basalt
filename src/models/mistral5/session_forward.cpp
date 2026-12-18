// src/models/mistral5/session_forward.cpp - a Mistral 5 session's forward: a call's staging, the window's graph, the
// blocks' launches and the draw.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"

#include <cmath>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

// A call's tokens and positions to the shared forward scratch.
void Session::stage_shared(const int32_t* tokens, const int32_t* positions, int rows, int64_t pos0, cudaStream_t st) {
    Work& w = sh_->w;
    const int slot = (int) (sh_->stage_n++ % kStage);
    core::window_sync::host_sync(sh_->stage_ev[slot]);
    int32_t* io = sh_->io_h + (size_t) slot * 2 * (size_t) sh_->R;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens ? tokens[i] : 0;
        io[w.R + i] = positions ? positions[i] : (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(w.io, io, (size_t) 2 * (size_t) w.R * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(sh_->stage_ev[slot], st);
}

// One MTP history row's token and position to this session's own ds_.w (stream-isolated for parallel batch_reserve).
void Session::stage_mtp(const int32_t* tokens, int rows, int64_t pos0) {
    const int slot = (int) (stage_n_++ % kStage);
    core::window_sync::host_sync(stage_ev_[slot]);
    int32_t* io = mtp_io_h_ + (size_t) slot * 2;
    io[0] = (rows > 0 && tokens) ? tokens[0] : 0;
    io[1] = (int32_t) pos0;
    cudaMemcpyAsync(ds_.w.io, io, 2 * 4, cudaMemcpyHostToDevice, stream_);
    cudaEventRecord(stage_ev_[slot], stream_);
}

bool Session::check(std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("CUDA: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// A window of `rows` rows at pos0 (rows <= kRows): its graph by shape, launched once its staging is out. `embeds`
// (device rows) stand in for the tokens' embeddings, launched direct.
bool Session::forward(const int32_t* tokens, int rows, int64_t pos0, int head, const float* embeds, std::string& err) {
    TierExperts* ex = m_.experts();
    if (!ex->begin_window(stream_, err)) return false;
    Work& w = sh_->w;
    view_ = nullptr;
    stage_shared(tokens, nullptr, rows, pos0, stream_);
    const int64_t keys = keys_of(pos0 + rows - 1);
    lookups_ += (int64_t) rows * g_.n_used * g_.n_moe;
    bool ok = true;
    try {
        if (embeds) {
            replicate_streams(embeds, rows, g_.n_embd, w.streams, stream_);
            body(w, rows, head, keys, true, logits_);
        } else {
            const uint64_t key = ((uint64_t) keys << 16) | ((uint64_t) head << 8) | (uint64_t) rows;
            auto it = graphs_.find(key);
            if (it != graphs_.end()) {
                ok = it->second.launch(stream_, err);
            } else if (direct_.insert(key).second) {   // a shape's first window runs direct
                embed_streams(m_.embedding(), w.io, rows, g_.n_embd, w.streams, stream_);
                body(w, rows, head, keys, true, logits_);
            } else {
                core::CapturedGraph gr;
                ok = gr.begin(stream_, err);
                if (ok) {
                    embed_streams(m_.embedding(), w.io, rows, g_.n_embd, w.streams, stream_);
                    body(w, rows, head, keys, true, logits_);
                    ok = gr.end(stream_, err) && gr.launch(stream_, err);
                }
                if (ok) graphs_.emplace(key, std::move(gr));
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    ex->issue_copies();
    ex->end_window(rows, stream_);
    win_pos_ = pos0;
    win_rows_ = rows;
    win_tok_.assign(tokens ? tokens : nullptr, tokens ? tokens + rows : nullptr);
    if (!tokens) win_tok_.assign((size_t) rows, g_.img_token);
    return ok && check(err) && !ex->failed(err);
}

void Session::mx8(Work& w, const Mx8& m, const float* x, int rows, float* y, bool quantize) {
    if (is_prompt_work(w)) {   // a prompt chunk: the tensor cores
        sh_->prompt->mx8(m, x, rows, y, stream_);
        return;
    }
    if (quantize) bk::native_quantize_q8_1(x, w.xq, (int) m.K, rows, stream_);
    bk::native_mxfp8_mmvq(m.w, w.xq, y, (int) m.K, (int) m.rows, rows, stream_);
}

void Session::bf16(Work& w, const uint16_t* wt, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y) {
    if (is_prompt_work(w)) {
        sh_->prompt->bf16(wt, n_out, K, x, rows, y, ld_y, stream_);
        return;
    }
    bk::bf16_gemv_fp32_mmvf_multi(x, K, wt, y, ld_y, K, n_out, rows, stream_);
}

// The DeltaProduct of the rows' mixer inputs (w.xa) into w.upd. A window leaves the kept state as it is and records its
// rows; a prompt slice's rows are kept as they go.
void Session::gdp(Work& w, const BlockWeights& b, int rows, bool window) {
    const GdpShape& s = g_.gdp;
    const int E = g_.n_embd;
    const int64_t cc = s.conv_cols(), abw = (int64_t) s.heads * (1 + s.n), P = b.gdp.in.rows;
    const size_t sf = (size_t) s.heads * kGdpV * kGdpK;
    mx8(w, b.gdp.in, w.xa, rows, w.proj);
    if (window && view_) {
        bf16(w, b.gdp.ab.w, abw, E, w.xa, rows, w.ab, abw);
        for (int i = 0; i < view_->n; ++i) {
            auto* seg = static_cast<Session*>(view_->ss[i]);
            const model::BatchWindow::Seg& sg = view_->w.segs[(size_t) i];
            const int r0 = sg.row0, nr = sg.rows;
            float* st = seg->gs_ + (size_t) b.state * sf;
            float* cst = seg->gconv_ + (size_t) b.state * (s.conv - 1) * cc;
            float* in = seg->rec_in_ + (size_t) b.state * kRows * cc;
            float* conv = seg->rec_conv_ + (size_t) b.state * kRows * cc;
            float* ab = seg->rec_ab_ + (size_t) b.state * kRows * abw;
            cudaMemcpy2DAsync(in, (size_t) cc * 4, w.proj + (size_t) r0 * P, (size_t) P * 4, (size_t) cc * 4, (size_t) nr,
                              cudaMemcpyDeviceToDevice, stream_);
            cudaMemcpyAsync(ab, w.ab + (size_t) r0 * abw, (size_t) nr * abw * 4, cudaMemcpyDeviceToDevice, stream_);
            gdp_conv(in, cc, b.gdp.conv, cst, nr, s, conv, stream_);
            gdp_prep(conv, ab, abw, b.gdp.a_log, b.gdp.dt_bias, nr, s, stream_);
            gdp_scan(conv, ab, abw, st, seg->gs_win_ + (size_t) b.state * sf, nr, s, w.go + (size_t) r0 * s.out_cols(), stream_);
        }
    } else {
        float* ab = window ? rec_ab_ + (size_t) b.state * kRows * abw : w.ab;
        bf16(w, b.gdp.ab.w, abw, E, w.xa, rows, ab, abw);
        float* st = gs_ + (size_t) b.state * sf;
        float* cst = gconv_ + (size_t) b.state * (s.conv - 1) * cc;
        if (window) {
            float* in = rec_in_ + (size_t) b.state * kRows * cc;
            float* conv = rec_conv_ + (size_t) b.state * kRows * cc;
            cudaMemcpy2DAsync(in, (size_t) cc * 4, w.proj, (size_t) P * 4, (size_t) cc * 4, (size_t) rows, cudaMemcpyDeviceToDevice, stream_);
            gdp_conv(in, cc, b.gdp.conv, cst, rows, s, conv, stream_);
            gdp_prep(conv, ab, abw, b.gdp.a_log, b.gdp.dt_bias, rows, s, stream_);   // the records keep the prepared rows
            gdp_scan(conv, ab, abw, st, gs_win_ + (size_t) b.state * sf, rows, s, w.go, stream_);
        } else {
            gdp_conv(w.proj, P, b.gdp.conv, cst, rows, s, w.conv, stream_);
            gdp_conv_commit(w.proj, P, 0, cst, 1, rows, s, stream_);
            gdp_prep(w.conv, ab, abw, b.gdp.a_log, b.gdp.dt_bias, rows, s, stream_);
            gdp_scan(w.conv, ab, abw, st, st, rows, s, w.go, stream_);
        }
    }
    gdp_gate_norm(w.go, w.proj + cc, P, b.gdp.norm, g_.rms_eps, rows, s, w.gn, stream_);
    mx8(w, b.gdp.out, w.gn, rows, w.upd);
}

// The keys, values and indexer keys of the rows' attention inputs `x` into the cache; the indexer's query codes and head
// weights into w.qf and w.qw unless `keys_only`.
void Session::sdsa_keys(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                        bool keys_only) {
    const int E = g_.n_embd;
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows, kwr = s.idx_kw.rows;
    mx8(w, s.qkv, x, rows, w.proj);
    kv_store(w.proj + qd, w.proj + qd + g_.head_dim, ld, pos, rows, c, stream_);
    bf16(w, s.idx_kw.w, kwr, E, x, rows, w.kw, kwr);
    if (!keys_only) {
        bk::layernorm_rows(x, s.q_norm, s.q_norm_b, rows, E, g_.idx_eps, w.xln, stream_);
        mx8(w, s.idx_q, w.xln, rows, w.iq);
    }
    const float head_scale = 1.0f / (std::sqrt((float) g_.idx_dim) * std::sqrt((float) g_.idx_heads));
    idx_prepare(w.iq, w.kw, kwr, s.k_norm, s.k_norm_b, g_.idx_eps, pos, rows, keys_only ? 0 : g_.idx_heads, head_scale, c, w.qf,
                w.qw, stream_);
}

// The sparse attention of the rows' inputs `x` (positions `pos`, keys below `keys`) into `out`.
void Session::sdsa(Work& w, const SdsaWeights& s, int state, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                   int64_t keys, float* out) {
    const int E = g_.n_embd;
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows, kwr = s.idx_kw.rows;
    const int H = g_.idx_heads;
    const float scale = 1.0f / std::sqrt((float) g_.head_dim);
    if (view_ && state >= 0) {
        mx8(w, s.qkv, x, rows, w.proj);
        bf16(w, s.idx_kw.w, kwr, E, x, rows, w.kw, kwr);
        bk::layernorm_rows(x, s.q_norm, s.q_norm_b, rows, E, g_.idx_eps, w.xln, stream_);
        mx8(w, s.idx_q, w.xln, rows, w.iq);
        const float head_scale = 1.0f / (std::sqrt((float) g_.idx_dim) * std::sqrt((float) g_.idx_heads));
        for (int i = 0; i < view_->n; ++i) {
            auto* seg = static_cast<Session*>(view_->ss[i]);
            const model::BatchWindow::Seg& sg = view_->w.segs[(size_t) i];
            const int r0 = sg.row0, nr = sg.rows;
            const SdsaCache& sc = seg->caches_[(size_t) state];
            const int64_t skeys = seg->keys_of(view_->reqs[i].pos + nr - 1);
            kv_store(w.proj + (size_t) r0 * ld + qd, w.proj + (size_t) r0 * ld + qd + g_.head_dim, ld, pos + r0, nr, sc, stream_);
            idx_prepare(w.iq + (size_t) r0 * H * g_.idx_dim, w.kw + (size_t) r0 * kwr, kwr, s.k_norm, s.k_norm_b, g_.idx_eps,
                        pos + r0, nr, H, head_scale, sc, w.qf + (size_t) r0 * H * g_.idx_dim, w.qw + (size_t) r0 * H, stream_);
            idx_scores(w.qf + (size_t) r0 * H * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0, nr, H, g_.top_k, sc, skeys,
                       w.scores, skeys, stream_);
            idx_topk(w.scores, skeys, pos + r0, nr, g_.top_k, skeys, w.sel, stream_);
            sdsa_attend(w.proj + (size_t) r0 * ld, ld, pos + r0, w.sel, nr, g_.n_head, g_.top_k, scale, sc, skeys, w.attn_scr,
                        w.att + (size_t) r0 * qd, stream_);
        }
        mx8(w, s.out, w.att, rows, out);
        return;
    }
    sdsa_keys(w, s, c, x, rows, pos, false);
    const int pass = (int) std::max<int64_t>(1, std::min<int64_t>(w.pass, w.score_cap / std::max<int64_t>(keys, 1)));
    for (int r0 = 0; r0 < rows; r0 += pass) {   // the scores' scratch holds a pass
        const int n = std::min(pass, rows - r0);
        idx_scores(w.qf + (size_t) r0 * H * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0, n, H, g_.top_k, c, keys, w.scores, keys,
                   stream_);
        idx_topk(w.scores, keys, pos + r0, n, g_.top_k, keys, w.sel, stream_);
        sdsa_attend(w.proj + (size_t) r0 * ld, ld, pos + r0, w.sel, n, g_.n_head, g_.top_k, scale, c, keys, w.attn_scr,
                    w.att + (size_t) r0 * qd, stream_);
    }
    mx8(w, s.out, w.att, rows, out);
}

// The routed experts of the rows' inputs `x` (normed) into `out`: the router, the latent projection, the experts on the
// card from the tier's table (and those off it through the doorbell, `ring`), their weighted sum's norm and the projection
// back. moe_start up to the experts' launch (the CPU's begin at once), moe_finish from their merge: the block reads its
// experts' input before its mixer, so the mixer and the shared expert run while the CPU works.
void Session::moe(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring, float* out) {
    moe_start(w, mw, x, rows, ring);
    moe_finish(w, mw, rows, ring, out);
}

void Session::moe_start(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring) {
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
    bk::router_bf16(x, mw.router.w, mw.bias, rows, ra, w.rlog, w.ids, w.rw, stream_);
    bf16(w, mw.lat_down.w, LT, E, x, rows, w.lat, LT);
    if (is_prompt_work(w)) {   // a prompt chunk: every expert on the card or staged
        sh_->prompt->experts(mw.layer, w.lat, w.ids, rows, w.ex_rows, stream_);
    } else {
        decode_experts(w, mw, rows, ring);
    }
}

void Session::moe_finish(Work& w, const MoeWeights& mw, int rows, bool ring, float* out) {
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    if (!is_prompt_work(w) && ring && m_.experts()->off_card()) m_.experts()->merge(mw.layer, rows, w.ids, w.ex_rows, stream_);
    latent_combine(w.ex_rows, w.rw, rows, k, LT, mw.lat_norm, g_.rms_eps, w.latn, stream_);
    bf16(w, mw.lat_up.w, E, LT, w.latn, rows, out, E);
}

// A window's experts: the card's from the tier's table, those off it rung through the doorbell (merged by moe_finish).
void Session::decode_experts(Work& w, const MoeWeights& mw, int rows, bool ring) {
    const int LT = g_.n_latent, k = g_.n_used;
    bk::native_quantize_q8_1(w.lat, w.exq, LT, rows, stream_);
    TierExperts& ex = *m_.experts();
    const bool off = ex.off_card() && ring;
    if (off) ex.ring(mw.layer, rows, w.lat, w.ids, stream_);
    bk::moe_plan(w.ids, rows, k, g_.n_expert, ex.tab(mw.layer), w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, stream_);
    bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, LT, g_.n_ff_exp);
    bk::native_expert_gateless(L, g_.clamp);
    const int pairs = rows * k;
    bk::native_expert_grouped(L, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, std::min(pairs, g_.n_expert), pairs, w.exq,
                              w.ex_scr, w.ex_rows, stream_);
}

void Session::shared_expert(Work& w, const MoeWeights& mw, const float* x, int rows, float* out) {
    mx8(w, mw.sh_up, x, rows, w.ffh);
    relu2(w.ffh, w.ffh, (int64_t) rows * mw.sh_up.rows, g_.clamp, stream_);
    mx8(w, mw.sh_down, w.ffh, rows, out);
}

// The blocks and the head over `rows` rows (tokens and positions staged, the streams embedded): every row's final normed
// state into w.hn (and the session's tap with `window` when not batched), the head over the last `head` rows into `logits_dst`.
void Session::body(Work& w, int rows, int head, int64_t keys, bool window, float* logits_dst) {
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    const int32_t* pos = w.io + w.R;
    for (const BlockWeights& b : m_.blocks()) {
        if (b.b.kind == Kind::Mlp) {
            read_norm(w.streams, b.ffn.read, b.ffn_norm, eps, rows, E, w.xf, stream_);
            mx8(w, b.up, w.xf, rows, w.ffh);
            relu2(w.ffh, w.ffh, (int64_t) rows * b.up.rows, g_.clamp, stream_);
            mx8(w, b.down, w.ffh, rows, w.upd);
            write_streams(w.streams, w.upd, b.ffn.write, b.ffn.retain, g_.max_forget, rows, E, stream_);
            continue;
        }
        if (b.moe.layer >= 0) {
            read_norm(w.streams, b.moe.read, b.moe.norm, eps, rows, E, w.xr, stream_);
            moe_start(w, b.moe, w.xr, rows, true);
        }
        read_norm(w.streams, b.attn.read, b.attn_norm, eps, rows, E, w.xa, stream_);
        if (b.b.kind == Kind::Gdp) gdp(w, b, rows, window);
        else sdsa(w, b.sdsa, b.state, caches_[(size_t) b.state], w.xa, rows, pos, keys, w.upd);
        write_streams(w.streams, w.upd, b.attn.write, b.attn.retain, g_.max_forget, rows, E, stream_);
        if (b.moe.layer < 0) continue;
        read_norm(w.streams, b.ffn.read, b.ffn_norm, eps, rows, E, w.xf, stream_);
        shared_expert(w, b.moe, w.xf, rows, w.upd);
        moe_finish(w, b.moe, rows, true, w.routed);
        add(w.routed, w.upd, w.upd, (int64_t) rows * E, stream_);
        write_streams(w.streams, w.upd, b.ffn.write, b.ffn.retain, g_.max_forget, rows, E, stream_);
    }
    read_norm(w.streams, m_.readout(), m_.output_norm(), eps, rows, E, w.hn, stream_);
    if (window && !view_) cudaMemcpyAsync(tap_, w.hn, (size_t) rows * E * 4, cudaMemcpyDeviceToDevice, stream_);
    if (head > 0) mx8(w, m_.head(), w.hn + (size_t) (rows - head) * E, head, logits_dst);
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

}  // namespace basalt::models::mistral5
