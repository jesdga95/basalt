// src/models/mistral5/session_tp2_batch.cpp - a --gpu-mode tensor pair's batch windows (model/batch_driver.hpp) and its
// split head's logits read lazily (ensure_full_logits_tp2). A batch window runs the running slots' windows side by side
// through both cards' blocks: the products, the router, the experts and the exchanges once over every row; each
// segment's DeltaProduct recurrence, cache writes, indexer and attention on its own session's state with the kernels and
// arguments of its own window (segs_); the head once over every segment's head rows, each segment's rows then in its own
// session's buffers as its own window leaves them. It launches directly every window (batch_captured false) on the
// leader's scratch, the session window's (BatchScratch::solo, kSoloRows rows).
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/tp_allreduce.hpp"

#include <algorithm>
#include <cmath>
#include <chrono>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

namespace {

// A head row's keep mode (tp_head_push): 1 the greedy pick only, 0 every logit (a draw reads the whole row).
bool greedy_only(const model::DecodeRequest& r, bool has_bias) {
    const kernels::SamplerParams* s = r.sampling;
    const bool plain = !has_bias && (s == nullptr || (s->logit_bias == nullptr && s->allow_mask == nullptr && s->top_ids == nullptr &&
                                                      (s->penalty_last_n == 0 || (s->penalty_repeat == 1.0f && s->penalty_freq == 0.0f &&
                                                                                  s->penalty_present == 0.0f))));
    return plain && !r.logits && (r.history == nullptr || r.history_len == 0) &&
           (s == nullptr || ((s->greedy || s->temperature <= 0.0f) && s->think_temperature <= 0.0f));
}

// mx_vhead's logits are exact on every row a greedy pick or a list of at most kSamplerNarrowMax reads (decode_window's rule).
bool vhead_safe(const model::DecodeRequest& r, bool has_bias) {
    if (greedy_only(r, has_bias)) return true;
    const kernels::SamplerParams* s = r.sampling;
    if (s == nullptr || has_bias || r.logits || (r.history != nullptr && r.history_len > 0)) return false;
    const bool plain = s->logit_bias == nullptr && s->allow_mask == nullptr && s->top_ids == nullptr &&
                       (s->penalty_last_n == 0 || (s->penalty_repeat == 1.0f && s->penalty_freq == 0.0f && s->penalty_present == 0.0f));
    return plain && s->top_k > 0 && s->top_k <= bk::kSamplerNarrowMax;
}

}  // namespace

// A batch window's DeltaProduct on `rank`: the products over every row, each segment's recurrence on its own session's
// history, records and states with the kernels of its own window (its rows' decays to its records, its state after them
// to gs_win, as gdp_tp2's window).
void Session::gdp_segs_tp2(int rank, Work& w, const BlockWeights& b, int rows) {
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
    const GdpShape& s = g_.gdp;
    const int E = g_.n_embd;
    const int64_t cc = s.conv_cols(), abw = (int64_t) s.heads * (1 + s.n), P = b.gdp.in.rows;
    const size_t sf = (size_t) s.heads * kGdpV * kGdpK;
    bk::bf16_gemv_fp32_mmvf_multi(w.xa, E, b.gdp.ab.w, w.ab, abw, E, abw, rows, st);
    const int R = m_.verify_rows();   // a session's record stride
    for (const Seg& sg : segs_) {
        Session& t = *sg.s;
        const size_t rec = (size_t) b.state * R;
        float* sab = (rank == 0 ? t.rec_ab_ : t.r1_.rec_ab) + rec * abw;
        float* in = (rank == 0 ? t.rec_in_ : t.r1_.rec_in) + rec * cc;
        float* conv = (rank == 0 ? t.rec_conv_ : t.r1_.rec_conv) + rec * cc;
        const float* cst = (rank == 0 ? t.gconv_ : t.r1_.gconv) + (size_t) b.state * (s.conv - 1) * cc;
        const float* sst = (rank == 0 ? t.gs_ : t.r1_.gs) + (size_t) b.state * sf;
        float* swin = (rank == 0 ? t.gs_win_ : t.r1_.gs_win) + (size_t) b.state * sf;
        cudaMemcpyAsync(sab, w.ab + (size_t) sg.row0 * abw, (size_t) sg.rows * abw * 4, cudaMemcpyDeviceToDevice, st);
        gdp_conv_prep(w.proj + (size_t) sg.row0 * P, P, b.gdp.conv, cst, sg.rows, s, conv, in, sab, abw, b.gdp.a_log,
                      b.gdp.dt_bias, st);
        gdp_scan(conv, sab, abw, sst, swin, sg.rows, s, w.go + (size_t) sg.row0 * s.out_cols(), st);
    }
    gdp_gate_norm(w.go, w.proj + cc, P, b.gdp.norm, g_.rms_eps, rows, s, nullptr, w.xq, GdpCodes::Q8_1, st);
    mx8_tp2(b.gdp.out, w, w.xq, rows, w.upd, st);
}

// The head of a batch window on `rank`: every segment's rows' final states to its session's taps, the head rows' codes
// side by side, the split head once over all of them (two-stage with `use_vhead`), one finish (rank 0) and push (rank 1)
// for all of them into the leader's logits and picks with the window's keep mode (one exchange: the head's candidate
// ring holds kSlots exchanges and rank 1 does not wait for rank 0's reads), then each other segment's rows of both
// cards' halves, its logits and its picks to its own session (what its draw, its lazy re-gather and its log
// probabilities read). The leader is segment 0 at row 0: its rows are in its buffers already.
void Session::head_batch_tp2(int rank, Work& w, int rows, bool use_vhead) {
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
    const bk::TpSync& sync = m_.tp_dec(rank);
    const int E = g_.n_embd, V = g_.n_vocab, r0n = (int) m_.head(0).rows, r1n = (int) m_.head(1).rows;
    const size_t qrow = (size_t) (E / 32) * 36;   // a q8_1 row
    (void) rows;
    int H = 0;
    for (const Seg& sg : segs_) {
        Session& t = *sg.s;
        cudaMemcpyAsync(rank == 0 ? t.tap_ : t.r1_.tap, w.hn + (size_t) sg.row0 * E, (size_t) sg.rows * E * 4,
                        cudaMemcpyDeviceToDevice, st);
        if (sg.head > 0) {
            bk::native_quantize_q8_1(w.hn + (size_t) (sg.row0 + sg.rows - sg.head) * E, static_cast<uint8_t*>(w.xq) + (size_t) H * qrow,
                                     E, sg.head, st);
            H += sg.head;
        }
    }
    if (H == 0) return;
    float* y = rank == 0 ? r0_logits_ : r1_.logits;   // the leader's: [H][its card's head rows]
    const int n = rank == 0 ? r0n : r1n;
    if (use_vhead) {
        bk::mx_vhead_score(m_.vproxy(rank), w.xq, y, E, n, H, vhead_scr_[rank], st, nullptr, 0);
        bk::tp_allmax_f32(bk::mx_vhead_cutoffs(vhead_scr_[rank]), H, sync, st);
        bk::mx_vhead_rescore(m_.head(rank).w, w.xq, y, E, n, H, vhead_scr_[rank], st, nullptr, 0);
    } else {
        mx8_tp2(m_.head(rank), w, w.xq, H, y, st);
    }
    if (rank == 0) bk::tp_head_finish(logits_, pick_, nullptr, keep_d_[0], H, r0n, V, sync, st, true, y);
    else bk::tp_head_push(y, logits_, keep_d_[1], H, r0n, r1n, V, sync, st, true);
    int at = 0;
    for (const Seg& sg : segs_) {
        if (sg.head == 0) continue;
        Session& t = *sg.s;
        if (&t != this) {
            if (rank == 0) {
                cudaMemcpyAsync(t.r0_logits_, y + (size_t) at * r0n, (size_t) sg.head * r0n * 4, cudaMemcpyDeviceToDevice, st);
                if (sg.keep == 0)   // every logit gathered (a greedy head kept only the picks)
                    cudaMemcpyAsync(t.logits_, logits_ + (size_t) at * V, (size_t) sg.head * V * 4, cudaMemcpyDeviceToDevice, st);
                cudaMemcpyAsync(t.pick_, pick_ + at, (size_t) sg.head * 4, cudaMemcpyDeviceToDevice, st);
            } else {
                cudaMemcpyAsync(t.r1_.logits, y + (size_t) at * r1n, (size_t) sg.head * r1n * 4, cudaMemcpyDeviceToDevice, st);
            }
        }
        at += sg.head;
    }
}

// A batch window's keys on `rank`: each segment's rows' keys, values and indexer keys into its own session's cache of the
// layer (`c` is the leader's: its index), the indexer's query codes into the rows' own places.
void Session::sdsa_keys_segs_tp2(int rank, Work& w, const SdsaWeights& s, const SdsaCache& c, const int32_t* pos, int H,
                                 float head_scale) {
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows, kwr = s.idx_kw.rows;
    const size_t layer = (size_t) (&c - (rank == 0 ? caches_ : r1_.caches).data());
    for (const Seg& sg : segs_) {
        const SdsaCache& sc = (rank == 0 ? sg.s->caches_ : sg.s->r1_.caches)[layer];
        const size_t r0 = (size_t) sg.row0;
        kv_store(w.proj + r0 * ld + qd, w.proj + r0 * ld + qd + g_.head_dim, ld, pos + r0, sg.rows, sc, st);
        idx_prepare(w.iq + r0 * g_.idx_heads * g_.idx_dim, w.kw + r0 * kwr, kwr, s.k_norm, s.k_norm_b, g_.idx_eps, pos + r0,
                    sg.rows, H, head_scale, sc, w.qf + r0 * g_.idx_heads * g_.idx_dim, w.qw + r0 * g_.idx_heads, st);
    }
}

// A batch window's indexer and attention on `rank`: each segment's rows as its own window's (passes of its rows from its
// first, its own cache and keys' bound), then the output product over every row.
void Session::sdsa_attend_segs_tp2(int rank, Work& w, const SdsaWeights& s, const SdsaCache& c, const int32_t* pos, int rows,
                                   float* out) {
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
    const int64_t ld = s.qkv.rows;
    const size_t layer = (size_t) (&c - (rank == 0 ? caches_ : r1_.caches).data());
    const int H = g_.idx_heads;
    const float scale = 1.0f / std::sqrt((float) g_.head_dim);
    const size_t q8_row_bytes = (size_t) g_.n_head * (size_t) (g_.head_dim / 32) * 36;
    for (const Seg& sg : segs_) {
        const SdsaCache& sc = (rank == 0 ? sg.s->caches_ : sg.s->r1_.caches)[layer];
        const int64_t kb = sg.keys;
        const int pass = (int) std::max<int64_t>(1, std::min<int64_t>(w.pass, w.score_cap / std::max<int64_t>(kb, 1)));
        for (int r0 = sg.row0; r0 < sg.row0 + sg.rows; r0 += pass) {
            const int n = std::min(pass, sg.row0 + sg.rows - r0);
            idx_scores(w.qf + (size_t) r0 * H * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0, n, H, g_.top_k, sc, kb,
                       w.scores, kb, st);
            idx_topk(w.scores, kb, pos + r0, n, g_.top_k, kb, w.sel, w.top_scr, st);
            sdsa_attend_q8_1(w.proj + (size_t) r0 * ld, ld, pos + r0, w.sel, n, g_.n_head, g_.top_k, scale, sc,
                             kb, w.attn_scr, static_cast<uint8_t*>(w.xq) + (size_t) r0 * q8_row_bytes, st);
        }
    }
    mx8_tp2(s.out, w, w.xq, rows, out, st);
}

// The session's room for this window backed, nothing else changed: a later session's refusal leaves every session as
// it was (its last window open, its logits readable). The leader settles every session once all have their room
// (batch_stage_tp2).
bool Session::batch_reserve_tp2(const model::DecodeRequest& r, std::string& err) {
    if (stale_ && r.pos > 0) {
        err = "a failed read left the conversation's state unknown: start it over";
        return false;
    }
    bool refused = false;
    return ensure(r.pos + r.n_tokens, refused, err);
}

// On the leader: the segments, every row's token and position and every segment's keep mode to both cards.
bool Session::batch_stage_tp2(const model::BatchView& v, std::string& err) {
    for (const int32_t t : v.w.tokens)
        if (t < 0 || t >= g_.n_vocab) {
            err = "token " + std::to_string(t) + " is out of the vocabulary";
            return false;
        }
    if (v.w.rows > w_.R || v.w.rows > m_.batch_rows()) {
        err = "a batch window of " + std::to_string(v.w.rows) + " rows (at most " + std::to_string(m_.batch_rows()) + ")";
        return false;
    }
    // every session's last window settled at this one's position (its kept rows), as decode_window begins
    if (!prompt_end(err)) return false;
    for (int i = 0; i < v.n; ++i) {
        Session& t = *static_cast<Session*>(v.ss[i]);
        t.window_cold_ = false;
        t.capture_ms_ = 0.0;
        t.mtp_exact_ = -1;   // draft-in-verify runs in a session's own window only
        if (!t.settle(v.reqs[i].pos, err)) {
            t.stale_ = true;   // its state may be part way through the settle
            return false;
        }
        t.hist_.resize((size_t) std::min<int64_t>(v.reqs[i].pos, (int64_t) t.hist_.size()));
    }
    std::vector<Seg> segs;
    int heads = 0;
    bool greedy = true;   // the window's keep mode: the greedy picks only when every head row's request takes no more
    batch_vhead_ = m_.vproxy(0) && m_.vproxy(1) && vhead_scr_[0] && vhead_scr_[1];
    for (int i = 0; i < v.n; ++i) {
        Session* s = static_cast<Session*>(v.ss[i]);
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        Seg seg{s, sg.row0, sg.rows, sg.pos0, s->keys_of(sg.pos0 + sg.rows - 1)};
        seg.head = v.head[i];
        const bool bias = s->draws_.bias() != nullptr;
        if (seg.head > 0 && !greedy_only(v.reqs[i], bias)) greedy = false;
        if (seg.head > 0 && !vhead_safe(v.reqs[i], bias)) batch_vhead_ = false;
        heads += seg.head;
        segs.push_back(seg);
    }
    for (Seg& sg : segs) sg.keep = greedy ? 1 : 0;
    batch_vhead_ = batch_vhead_ && heads > 0 && bk::mx_vhead_supported(g_.n_embd, (int) m_.head(0).rows, heads) &&
                   bk::mx_vhead_supported(g_.n_embd, (int) m_.head(1).rows, heads);
    TpExpertStore* ex = m_.tp_experts();
    if (!ex->begin_window(stream_, r1_.stream, m_.tp_worker(), err)) return false;
    segs_ = std::move(segs);   // published once the window is sure to run (a solo call never sees a batch's segments)
    batch_slot_ = (int) (stage_n_ % kStage);
    if (stage_n_ >= (uint64_t) kStage)
        m_.tp_worker().run_pair([&] { core::window_sync::host_sync(stage_ev_[batch_slot_]); },
                                [&] { core::window_sync::host_sync(r1_.stage_ev[batch_slot_]); });
    ++stage_n_;
    int32_t* io = io_h_ + (size_t) batch_slot_ * 2 * w_.R;
    std::fill(io, io + 2 * w_.R, 0);
    std::copy(v.w.tokens.begin(), v.w.tokens.end(), io);
    std::copy(v.w.positions.begin(), v.w.positions.end(), io + w_.R);
    keep_h_[batch_slot_] = greedy ? 1 : 0;
    for (const Seg& sg : segs_) sg.s->stale_ = true;   // until the window is in (batch_end); every session's room is backed
    return true;
}

// What a batch window's kernels depend on beyond their arguments: its rows, its head mode, and each segment's rows, keys'
// bound and head rows (sorted: the order of the segments launches the same kernels). A shape first seen loads its kernels
// in a throwaway capture on both cards before it runs: a module loaded lazily while the other card spins in an exchange
// could stall the pair.
std::vector<int64_t> Session::batch_warm_key(int rows) const {
    std::vector<int64_t> k;
    for (const Seg& sg : segs_) k.push_back(((int64_t) sg.rows << 48) | ((int64_t) sg.head << 40) | sg.keys);
    std::sort(k.begin(), k.end());
    k.push_back(((int64_t) rows << 8) | ((int64_t) (segs_.empty() ? 0 : segs_[0].keep) << 1) | (int64_t) batch_vhead_);
    return k;
}

// On the leader: both cards' forwards of the batch, launched directly; then the experts' copies and the window's log.
bool Session::batch_forward_tp2(const model::BatchView& v, std::string& err) {
    const int rows = v.w.rows;
    const int64_t keys = segs_.empty() ? 1 : std::max_element(segs_.begin(), segs_.end(), [](const Seg& a, const Seg& b) {
                                                 return a.keys < b.keys;
                                             })->keys;
    if (std::vector<int64_t> wk = batch_warm_key(rows); !m_.batch(0).tp_warmed.count(wk)) {
        const auto cap_t0 = std::chrono::steady_clock::now();
        // every capture begun ends on its own thread, a failed one's graph dropped
        auto do_cap = [&](int rank, std::string& er) -> bool {
            const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
            Work& w = rank == 0 ? w_ : r1_.w;
            core::CapturedGraph gr;
            const bk::PdlScope pdl(true, true);
            if (!gr.begin(st, er)) return false;
            bool ok = true;
            try {
                embed_streams(m_.embedding(), w.io, rows, g_.n_embd, w.streams, st);
                body_tp2(rank, w, rows, 0, keys, true, -1, batch_vhead_);
            } catch (const std::exception& e) { er = e.what(); ok = false; }
            std::string end_err;
            if (!gr.end(st, end_err, core::CapturedGraph::Priority::Captured) && ok) er = end_err, ok = false;
            return ok;
        };
        bool c0 = false, c1 = false;
        std::string e0, e1;
        m_.tp_worker().run_pair([&] { c0 = do_cap(0, e0); }, [&] { c1 = do_cap(1, e1); });
        capture_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cap_t0).count();
        if (!c0 || !c1) {
            (void) cudaGetLastError();
            m_.tp_worker().run([] { (void) cudaGetLastError(); });
            err = "the batch window's kernels did not load: " + (!c0 ? e0 : e1);
            return false;
        }
        m_.batch(0).tp_warmed.insert(std::move(wk));
        window_cold_ = true;
    }
    for (const Seg& sg : segs_) sg.s->lookups_ += (int64_t) sg.rows * g_.n_used * g_.n_moe;
    bool ok0 = false, ok1 = false;
    std::string e0, e1;
    const int32_t* io = io_h_ + (size_t) batch_slot_ * 2 * w_.R;
    auto run_rank = [&](int rank, std::string& er) -> bool {
        const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
        Work& w = rank == 0 ? w_ : r1_.w;
        cudaMemcpyAsync(w.io, io, (size_t) 2 * w.R * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(keep_d_[rank], keep_h_ + batch_slot_, sizeof(int32_t), cudaMemcpyHostToDevice, st);
        cudaEventRecord(rank == 0 ? stage_ev_[batch_slot_] : r1_.stage_ev[batch_slot_], st);
        if (!m_.tp_gate().arrive(rank)) { er = "tensor-mode launch gate aborted"; return false; }
        try {
            const bk::PdlScope pdl(true, true);
            embed_streams(m_.embedding(), w.io, rows, g_.n_embd, w.streams, st);
            body_tp2(rank, w, rows, 0, keys, true, -1, batch_vhead_);
        } catch (const std::exception& e) { m_.tp_abort_all(); er = e.what(); return false; }
        if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
            m_.tp_abort_all();
            er = std::string("CUDA: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    };
    m_.tp_worker().run_pair([&] { ok0 = run_rank(0, e0); }, [&] { ok1 = run_rank(1, e1); });
    if (!ok0 || !ok1) {   // the pair recovered before any promotion copy waits on this window's events
        m_.tp_recover_or_exit(2000);
        err = !ok0 ? e0 : e1;
        return false;
    }
    TpExpertStore* ex = m_.tp_experts();
    ex->issue_copies(m_.tp_worker());
    const uint64_t log = ex->end_window_r0(rows, stream_);
    for (const Seg& sg : segs_) {
        Session& t = *sg.s;
        t.div_win_ = t.div_ready_ = false;
        t.head_full_ = sg.head == 0 || sg.keep == 0;
        t.head_exact_ = sg.head == 0 || !batch_vhead_;
        t.last_tp_greedy_ = sg.head > 0 && sg.keep == 1;
        t.win_pos_ = sg.pos, t.win_rows_ = sg.rows, t.win_row0_ = sg.row0, t.win_log_ = log;
    }
    return !ex->failed(err);
}

// Session i's rows back: its history and window tokens, its head rows, the logits a request asked for.
void Session::batch_take_tp2(const model::BatchView& v, int i) {
    const model::DecodeRequest& r = v.reqs[i];
    hist_.insert(hist_.end(), r.tokens, r.tokens + r.n_tokens);
    win_tok_.assign(r.tokens, r.tokens + r.n_tokens);
    head_rows_ = v.head[i];
    if (head_rows_ > 0 && r.logits &&   // its keep mode was 0 and the head exact (batch_stage_tp2): the whole row is in logits_
        cudaMemcpyAsync(r.logits, logits_ + (size_t) (head_rows_ - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4,
                        cudaMemcpyDeviceToHost, v.stream) != cudaSuccess)
        stale_ = true;   // the window is not taken whole: batch_end fails it (cudaGetLastError reports it)
}

// Session i's picks: the head's greedy picks (decode_window's bookkeeping for a later resample or log probability), or a
// draw of its own over the whole rows.
const int32_t* Session::batch_draw_tp2(const model::BatchView& v, int i, std::string& err) {
    const model::DecodeRequest& r = v.reqs[i];
    const int h = v.head[i];
    if (!last_tp_greedy_) return draw(r, 0, h, v.stream, err);
    bk::SamplerParams sp;
    if (r.sampling) sp = *r.sampling;
    else sp.greedy = true, sp.temperature = 0.f;
    sp.logit_bias = draws_.bias();
    sampling_ = sp;
    history_len_ = 0;
    if (cudaMemcpyAsync(pick_h_, pick_, (size_t) h * 4, cudaMemcpyDeviceToHost, v.stream) != cudaSuccess) {
        err = "the pick failed";
        return nullptr;
    }
    return pick_h_;
}

// The driver synced the first card's stream: the second card's too, and the pair's exchanges in time.
bool Session::batch_end_tp2(std::optional<cudaError_t> synced) {
    // an early exit (a draw failed) leaves the first card's stream unsynced: both drain before the window ends
    bool s0 = synced.has_value() ? *synced == cudaSuccess : false, s1 = false;
    if (!synced.has_value()) s0 = core::window_sync::host_sync(stream_) == cudaSuccess;
    m_.tp_worker().run([&] { s1 = core::window_sync::host_sync(r1_.stream) == cudaSuccess; });
    bool ok = synced.has_value() && s0 && s1;
    if (!s0 || !s1 || m_.tp_timed_out_any()) {
        m_.tp_recover_or_exit(2000);
        ok = false;
    }
    std::string err;
    if (ok && cudaGetLastError() != cudaSuccess) ok = false;
    if (ok && m_.tp_experts()->failed(err)) ok = false;
    for (const Seg& sg : segs_) {
        if (ok) sg.s->stale_ = false;
        else sg.s->head_rows_ = 0;   // a failed window's head rows (picks, logits) are not to be read
    }
    segs_.clear();
    return ok && s1;
}

// The rows each session kept, marked in its window's choice log at once (the next window's begin learns the log).
model::Result Session::decode_kept(model::ModelSession* const* sessions, const int* kept, int n) {
    if (!m_.tp2()) return {};
    for (int i = 0; i < n; ++i) {
        const Session* s = static_cast<const Session*>(sessions[i]);
        if (s->win_rows_ > 0 && kept[i] > 0)
            m_.tp_experts()->settle_rows(s->win_log_, s->win_row0_, std::min(kept[i], s->win_rows_));
    }
    return {};
}

// Lazily recompute exact full-vocab logits (if mx_vhead ran) or re-gather Rank 1's half (if keep_d=1).
bool Session::ensure_full_logits_tp2(std::string& err) {
    if ((head_full_ && head_exact_) || head_rows_ <= 0) return true;
    const int E = g_.n_embd, r0 = (int) m_.head(0).rows, r1 = (int) m_.head(1).rows, V = g_.n_vocab, T = head_rows_;
    const bool recompute = !head_exact_, hs = r0_logits_ != nullptr;
    if (win_rows_ < T) { err = "tensor-mode logit re-gather after settle"; return false; }
    const int row_off = win_rows_ - T;
    bool ok0 = false, ok1 = false;
    m_.tp_worker().run_pair(
        [&] {
            if (!m_.tp_gate().arrive(0)) return;
            if (recompute) {
                bk::native_quantize_q8_1(tap_ + (size_t) row_off * E, w_.xq, E, T, stream_);
                if (hs) bk::native_mxfp8_mmvq(m_.head(0).w, w_.xq, r0_logits_, E, r0, T, stream_);
                else bk::native_mxfp8_mmvq_strided(m_.head(0).w, w_.xq, logits_, E, r0, V, T, stream_);
            }
            bk::tp_wait_logits(m_.tp_dec(0), stream_, m_.tp_link() == bk::TpLink::Host ? r1_logits_dev0_ : nullptr,
                               logits_, T, r0, r1, hs);
            const size_t sb = 128 * 4;
            if (hs)
                cudaMemcpy2DAsync(logits_, 2 * sb, r0_logits_, sb, sb, (size_t) T * r0 / 128, cudaMemcpyDeviceToDevice,
                                  stream_);
            ok0 = cudaStreamSynchronize(stream_) == cudaSuccess;
        },
        [&] {
            if (!m_.tp_gate().arrive(1)) return;
            if (recompute) {
                bk::native_quantize_q8_1(r1_.tap + (size_t) row_off * E, r1_.w.xq, E, T, r1_.stream);
                bk::native_mxfp8_mmvq(m_.head(1).w, r1_.w.xq, r1_.logits, E, r1, T, r1_.stream);
            }
            const bool p2p = m_.tp_link() == bk::TpLink::P2P;
            float* peer_dst = p2p ? (hs ? logits_ : logits_ + r0) : r1_logits_dev1_;
            bk::tp_push_logits_f32(r1_.logits, peer_dst, T, r1, p2p ? V : r1, m_.tp_dec(1), r1_.stream, hs && p2p);
            ok1 = cudaStreamSynchronize(r1_.stream) == cudaSuccess;
        });
    if (!ok0 || !ok1 || m_.tp_timed_out_any()) {
        m_.tp_recover_or_exit(2000);
        err = "tensor-mode lazy logit re-gather failed";
        return false;
    }
    head_full_ = head_exact_ = true;
    return true;
}

}  // namespace basalt::models::mistral5
