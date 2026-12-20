// src/models/mistral5/session_forward.cpp - a Mistral 5 session's forward: a call's staging, the window's graph, the
// blocks' launches and the draw.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/split_run.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

// A call's tokens and positions (pos0..) to the card.
void Session::stage(Work& w, const int32_t* tokens, int rows, int64_t pos0) {
    const int slot = (int) (stage_n_++ % kStage);
    core::window_sync::host_sync(stage_ev_[slot]);
    int32_t* io = io_h_ + (size_t) slot * 2 * w.R;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens ? tokens[i] : 0;
        io[w.R + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(w.io, io, (size_t) 2 * w.R * 4, cudaMemcpyHostToDevice, stream_);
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

// A split window: each card's blocks on that card's stream and state, the residual streams handed on through mapped
// pinned memory between adjacent cards and back to card 0, which runs the final norm, tap and head. With --diag-gpu-same
// every range runs in turn on card 0's stream and Work without the flags. Direct launches only: no graph capture.
bool Session::split_forward(const int32_t* tokens, int rows, int64_t pos0, int head, const float* embeds, std::string& err) {
    SplitShared* sp = m_.split_shared();
    if (!sp) {
        err = "mistral5: the split's shared state is missing";
        return false;
    }
    const int n = m_.cards();
    const int E = g_.n_embd;
    const int64_t keys = keys_of(pos0 + rows - 1);
    lookups_ += (int64_t) rows * g_.n_used * g_.n_moe;
    const bool same = m_.split_same();
    const auto stream_c = [&](int c) -> cudaStream_t {
        return same ? sp->card(0).stream : sp->card(c).stream;
    };
    const auto close_begun = [&](int begun) {   // the windows begun on cards [0, begun) close again
        for (int c = begun - 1; c >= 0; --c) {
            const core::OnDevice on(m_.card_device(c));
            if (TierExperts* ex = m_.experts(c)) {
                ex->end_window(rows, stream_c(c));
                (void) cudaGetLastError();   // best-effort close: keep its error out of the caller's own check
            }
        }
    };
    for (int c = 0; c < n; ++c) {
        const core::OnDevice on(m_.card_device(c));
        TierExperts* ex = m_.experts(c);
        if (ex && !ex->begin_window(stream_c(c), err)) {
            close_begun(c);
            return false;
        }
    }
    if (same) {
        if (!sp->stage(0, tokens, rows, pos0, err)) {
            close_begun(n);
            return false;
        }
    } else {
        for (int c = 0; c < n; ++c)
            if (!sp->stage(c, tokens, rows, pos0, err)) {
                close_begun(n);   // every card's window began before any staging ran
                return false;
            }
    }
    bool ok = true;
    try {
        if (same) {
            SplitShared::Card& cd0 = sp->card(0);
            Work& w = cd0.work;
            const cudaStream_t st0 = cd0.stream;
            for (int c = 0; c < n; ++c) {
                const core::OnDevice on(m_.card_device(c));
                const bk::PdlScope pdl(true, true);
                if (c == 0) {
                    if (embeds) replicate_streams(embeds, rows, E, w.streams, st0);
                    else embed_streams(m_.embedding(), w.io, rows, E, w.streams, st0);
                }
                body_range(w, rows, 0, keys, true, m_.block_begin(c), m_.block_end(c), c, false);
            }
            {
                const core::OnDevice on(m_.card_device(0));
                const bk::PdlScope pdl(true, true);
                body_range(w, rows, head, keys, true, m_.block_end(0), m_.block_end(0), 0, true);
            }
        } else {
            const int64_t streams_n = (int64_t) rows * kStreams * E;
            for (int c = 0; c < n; ++c) {
                const core::OnDevice on(m_.card_device(c));
                SplitShared::Card& cd = sp->card(c);
                Work& w = cd.work;
                const cudaStream_t st = cd.stream;
                if (c > 0) {
                    if (const cudaError_t e = cudaStreamWaitEvent(st, sp->card(c - 1).done, 0); e != cudaSuccess)
                        throw std::runtime_error(std::string("mistral5: the split window's wait for card ") +
                                                 std::to_string(c - 1) + " failed: " + cudaGetErrorString(e));
                    bk::copy_from_mapped(w.streams, sp->hand_into(c).streams_dev, streams_n, st);
                    const bk::PdlScope pdl(true, true);
                    body_range(w, rows, 0, keys, true, m_.block_begin(c), m_.block_end(c), c, false);
                } else {
                    const bk::PdlScope pdl(true, true);
                    if (embeds) replicate_streams(embeds, rows, E, w.streams, st);
                    else embed_streams(m_.embedding(), w.io, rows, E, w.streams, st);
                    body_range(w, rows, 0, keys, true, m_.block_begin(c), m_.block_end(c), c, false);
                }
                const SplitShared::Hand& out = c + 1 < n ? sp->hand_into(c + 1) : sp->ret;
                bk::copy_from_mapped(out.streams_dev, w.streams, streams_n, st);
                if (const cudaError_t e = cudaEventRecord(cd.done, st); e != cudaSuccess)
                    throw std::runtime_error(std::string("mistral5: the split window's card ") + std::to_string(c) +
                                             " event failed: " + cudaGetErrorString(e));
            }
            {
                const core::OnDevice on(m_.card_device(0));
                SplitShared::Card& cd = sp->card(0);
                Work& w = cd.work;
                const cudaStream_t st = cd.stream;
                if (const cudaError_t e = cudaStreamWaitEvent(st, sp->card(n - 1).done, 0); e != cudaSuccess)
                    throw std::runtime_error(std::string("mistral5: the split window's return wait failed: ") +
                                             cudaGetErrorString(e));
                bk::copy_from_mapped(w.streams, sp->ret.streams_dev, streams_n, st);
                const bk::PdlScope pdl(true, true);
                body_range(w, rows, head, keys, true, m_.block_end(0), m_.block_end(0), 0, true);
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    for (int c = 0; c < n; ++c) {
        const core::OnDevice on(m_.card_device(c));
        TierExperts* ex = m_.experts(c);
        if (!ex) continue;
        ex->issue_copies();
        ex->end_window(rows, stream_c(c));
    }
    win_pos_ = pos0;
    win_rows_ = rows;
    win_row0_ = 0;
    win_tok_.assign(tokens ? tokens : nullptr, tokens ? tokens + rows : nullptr);
    if (!tokens) win_tok_.assign((size_t) rows, g_.img_token);
    if (!ok) return false;
    if (!check(err)) return false;
    for (int c = 0; c < n; ++c)
        if (TierExperts* ex = m_.experts(c))
            if (ex->failed(err)) return false;
    return true;
}

// A window of `rows` rows at pos0 (rows <= w_.R): its graph by shape, launched once its staging is out. `embeds`
// (device rows) stand in for the tokens' embeddings, launched direct.
bool Session::forward(const int32_t* tokens, int rows, int64_t pos0, int head, const float* embeds, std::string& err) {
    if (m_.split()) return split_forward(tokens, rows, pos0, head, embeds, err);
    TierExperts* ex = m_.experts();
    if (!ex->begin_window(stream_, err)) return false;
    if (!ex->launch_peers(rows, err)) {
        ex->end_window(rows, stream_);
        (void) cudaGetLastError();
        return false;
    }
    stage(w_, tokens, rows, pos0);
    const int64_t keys = keys_of(pos0 + rows - 1);
    lookups_ += (int64_t) rows * g_.n_used * g_.n_moe;
    bool ok = true;
    try {
        const bk::PdlScope pdl(true, true);   // the window's kernels launch in the shadow of the ones before them
        if (embeds) {
            replicate_streams(embeds, rows, g_.n_embd, w_.streams, stream_);
            body(w_, rows, head, keys, true);
        } else {
            const uint64_t key = ((uint64_t) keys << 16) | ((uint64_t) head << 8) | (uint64_t) rows;
            auto it = graphs_.find(key);
            if (it != graphs_.end()) {
                ok = it->second.launch(stream_, err);
            } else if (direct_.insert(key).second || nocapture_.count(key) != 0) {   // a shape's first window runs direct, as does one whose graph found no device memory
                embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                body(w_, rows, head, keys, true);
            } else {
                core::CapturedGraph gr;
                ok = gr.begin(stream_, err);
                if (ok) {
                    embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                    body(w_, rows, head, keys, true);
                    using Priority = core::CapturedGraph::Priority;
                    ok = gr.end(stream_, err, ex->peer() ? Priority::Launch : Priority::Captured) && gr.launch(stream_, err);
                }
                if (ok) {
                    graphs_.emplace(key, std::move(gr));
                } else if (gr.status() == cudaErrorMemoryAllocation) {   // the graph found no device memory and nothing ran: run the window direct
                    (void) cudaGetLastError();
                    err.clear();
                    graphs_.clear();
                    nocapture_.insert(key);
                    embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                    body(w_, rows, head, keys, true);
                    ok = true;
                }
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
    win_row0_ = 0;
    win_tok_.assign(tokens ? tokens : nullptr, tokens ? tokens + rows : nullptr);
    if (!tokens) win_tok_.assign((size_t) rows, g_.img_token);
    return ok && check(err) && !ex->failed(err);
}

void Session::mx8(Work& w, const Mx8& m, const float* x, int rows, float* y) {
    if (w.prompt_rows(rows)) {   // a prompt chunk: the tensor cores
        prompt_->mx8(m, x, rows, y, stream_);
        return;
    }
    if (x) bk::native_quantize_q8_1(x, w.xq, (int) m.K, rows, stream_);
    bk::native_mxfp8_mmvq(m.w, w.xq, y, (int) m.K, (int) m.rows, rows, stream_);
}

void Session::bf16(const Work& work, const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y) {
    if (work.prompt_rows(rows)) {
        prompt_->bf16(w, n_out, K, x, rows, y, ld_y, stream_);
        return;
    }
    bk::bf16_gemv_fp32_mmvf_multi(x, K, w, y, ld_y, K, n_out, rows, stream_);
}

// The DeltaProduct of the rows' mixer inputs (w.xa) into w.upd. A window leaves the kept state as it is and records its
// rows; a prompt slice's rows are kept as they go. A batch window's products run over every row, the recurrence over each
// segment's rows on its session's state and records.
void Session::gdp(Work& w, const BlockWeights& b, int rows, bool window, bool xq, int card) {
    const GdpShape& s = g_.gdp;
    const int E = g_.n_embd;
    const int64_t cc = s.conv_cols(), abw = (int64_t) s.heads * (1 + s.n), P = b.gdp.in.rows;
    const size_t sf = (size_t) s.heads * kGdpV * kGdpK;
    CardSession& cs = cards_[(size_t) card];
    const int local = gdp_state_index(card, b.state);
    const bool batch = !segs_.empty();
    const int stride = rows > kRows ? kSoloRows : kRows;
    float* ab = window && !batch ? cs.rec_ab_ + (size_t) local * stride * abw : w.ab;
    const int64_t lab = window ? abw : abw + (int64_t) s.heads * s.rec_n();   // a prompt slice's rows keep their inner products after the decays
    if (w.prompt_rows(rows)) {
        prompt_->gdp_input(b.gdp, reinterpret_cast<const uint16_t*>(w.xa), rows, w.proj, ab, lab, stream_);
    } else {
        mx8(w, b.gdp.in, xq ? nullptr : w.xa, rows, w.proj);
        bf16(w, b.gdp.ab.w, abw, E, w.xa, rows, ab, lab);
    }
    float* st = cs.gs_ + (size_t) local * sf;
    float* cst = cs.gconv_ + (size_t) local * (s.conv - 1) * cc;
    if (window) {
        if (batch) {   // every segment in one launch each, on its own session's history, records and states
            const GdpOff off{(int64_t) local * (s.conv - 1) * cc, (int64_t) local * kRows * cc, (int64_t) local * kRows * abw,
                             (int64_t) local * (int64_t) sf};
            const int nseg = (int) segs_.size();
            GdpSeg* segs = batch_piece(card).gseg;
            gdp_conv_prep_segs(w.proj, P, b.gdp.conv, rows, s, w.ab, abw, b.gdp.a_log, b.gdp.dt_bias, segs, nseg, off,
                               stream_);
            gdp_scan_segs(abw, s, w.go, segs, nseg, off, stream_);
        } else {
            float* in = cs.rec_in_ + (size_t) local * stride * cc;
            float* conv = cs.rec_conv_ + (size_t) local * stride * cc;
            // the records keep the inputs and the prepared rows
            gdp_conv_prep(w.proj, P, b.gdp.conv, cst, rows, s, conv, in, ab, abw, b.gdp.a_log, b.gdp.dt_bias, stream_);
            gdp_scan(conv, ab, abw, st, cs.gs_win_ + (size_t) local * sf, rows, s, w.go, stream_);
        }
    } else {
        gdp_conv_prompt(w.proj, P, b.gdp.conv, cst, rows, s, w.conv, ab, lab, b.gdp.a_log, b.gdp.dt_bias, stream_);
        gdp_gram(w.proj, P, ab, lab, rows, s, stream_);
        gdp_scan_prompt(w.proj, P, ab, lab, st, st, rows, s, w.go, stream_);
    }
    const bool chunk = w.prompt_rows(rows);
    gdp_gate_norm(w.go, w.proj + cc, P, b.gdp.norm, g_.rms_eps, rows, s, nullptr,
                  chunk ? prompt_->input_planes() : w.xq, chunk ? GdpCodes::MXFP8 : GdpCodes::Q8_1, stream_);
    mx8(w, b.gdp.out, nullptr, rows, w.upd);
}

const SdsaCache& Session::seg_cache(const Seg& sg, int state) const {
    return state == kMtpState ? sg.s->mtp_cache_ : sg.s->sdsa_cache(state);
}

// The keys, values and indexer keys of the rows' attention inputs `x` into the cache; the indexer's query codes and head
// weights into w.qf and w.qw unless `keys_only`. In a batch window (`state` the layer's cache index) each segment's rows go
// to its session's cache; the products run over every row.
void Session::sdsa_keys(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                        bool keys_only, bool xq, int state) {
    const int E = g_.n_embd;
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows, kwr = s.idx_kw.rows;
    const int H = keys_only ? 0 : g_.idx_heads;
    mx8(w, s.qkv, xq ? nullptr : x, rows, w.proj);
    bf16(w, s.idx_kw.w, kwr, E, x, rows, w.kw, kwr);
    if (!keys_only) {
        bk::layernorm_rows(x, s.q_norm, s.q_norm_b, rows, E, g_.idx_eps, w.xln, stream_);
        mx8(w, s.idx_q, w.xln, rows, w.iq);
    }
    const float head_scale = 1.0f / (std::sqrt((float) g_.idx_dim) * std::sqrt((float) g_.idx_heads));
    const auto keys_of_rows = [&](const SdsaCache& sc, int r0, int n) {
        kv_store(w.proj + (size_t) r0 * ld + qd, w.proj + (size_t) r0 * ld + qd + g_.head_dim, ld, pos + r0, n, sc, stream_);
        idx_prepare(w.iq + (size_t) r0 * g_.idx_heads * g_.idx_dim, w.kw + (size_t) r0 * kwr, kwr, s.k_norm, s.k_norm_b,
                    g_.idx_eps, pos + r0, n, H, head_scale, sc, w.qf + (size_t) r0 * g_.idx_heads * g_.idx_dim,
                    w.qw + (size_t) r0 * g_.idx_heads, stream_);
    };
    if (segs_.empty() || state == -1) keys_of_rows(c, 0, rows);
    else
        for (const Seg& sg : segs_) keys_of_rows(seg_cache(sg, state), sg.row0, sg.rows);
}

// The sparse attention of the rows' inputs `x` (positions `pos`, keys below `keys`) into `out`. In a batch window each
// segment's rows read its session's cache (layer `state`) up to its own keys' bound.
void Session::sdsa(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                   int64_t keys, float* out, bool xq, int state, int card) {
    sdsa_keys(w, s, c, x, rows, pos, false, xq, state);
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows;
    const int H = g_.idx_heads;
    const float scale = 1.0f / std::sqrt((float) g_.head_dim);
    const bool use_q8 = !w.prompt_rows(rows);
    const size_t q8_row_bytes = (size_t) g_.n_head * (size_t) (g_.head_dim / 32) * 36;
    const auto attend = [&](const SdsaCache& sc, int row0, int nrows, int64_t kb) {
        const int limit = (int) std::max<int64_t>(1, std::min<int64_t>(w.pass, w.score_cap / std::max<int64_t>(kb, 1)));
        const int pass = !use_q8 && nrows > limit ? sdsa_pass_rows(limit, stream_) : limit;
        for (int r0 = row0; r0 < row0 + nrows; r0 += pass) {   // the scores' scratch holds a pass
            const int n = std::min(pass, row0 + nrows - r0);
            idx_scores(w.qf + (size_t) r0 * H * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0, n, H, g_.top_k, sc, kb, w.scores,
                       kb, stream_);
            idx_topk(w.scores, kb, pos + r0, n, g_.top_k, kb, w.sel, w.top_scr, stream_);
            if (use_q8)
                sdsa_attend_q8_1(w.proj + (size_t) r0 * ld, ld, pos + r0, w.sel, n, g_.n_head, g_.top_k, scale, sc, kb,
                                 w.attn_scr, static_cast<uint8_t*>(w.xq) + (size_t) r0 * q8_row_bytes, stream_);
            else   // a prompt chunk: a block per row, no chunk scratch
                sdsa_attend_rows(w.proj + (size_t) r0 * ld, ld, pos + r0, w.sel, n, g_.n_head, g_.top_k, scale, sc,
                                 w.att + (size_t) r0 * qd, stream_);
        }
    };
    if (segs_.empty() || state == -1) {
        attend(c, 0, rows, keys);
    } else {
        // each segment's indexer picks into its rows of w.sel, then one attention over every row, each on its own
        // session's cache (the batch's row table): a row's chunks and merge are what its own window's are
        int64_t most = 1;
        for (const Seg& sg : segs_) {
            const SdsaCache& sc = seg_cache(sg, state);
            idx_scores(w.qf + (size_t) sg.row0 * H * g_.idx_dim, w.qw + (size_t) sg.row0 * H, pos + sg.row0, sg.rows, H, g_.top_k,
                       sc, sg.keys, w.scores, sg.keys, stream_);
            idx_topk(w.scores, sg.keys, pos + sg.row0, sg.rows, g_.top_k, sg.keys, w.sel + (size_t) sg.row0 * g_.top_k, w.top_scr,
                     stream_);
            most = std::max(most, sg.keys);
        }
        const SdsaCache& c0 = seg_cache(segs_[0], state);
        const BatchCard& bc = batch_piece(card);
        const int row_slot = state == kMtpState ? bc.row_kv_layers - 1 : sdsa_state_index(card, state);
        sdsa_attend_q8_1(w.proj, ld, pos, w.sel, rows, g_.n_head, g_.top_k, scale, c0, most, w.attn_scr, w.xq, stream_,
                         bc.row_kv + (size_t) row_slot * kBatchCap);
    }
    mx8(w, s.out, use_q8 ? nullptr : w.att, rows, out);
}

// The routed experts of the rows' inputs `x` (normed) into `out`: the router, the latent projection, the experts on the
// card from the tier's table (and those off it through the doorbell, `ring`), their weighted sum's norm and the projection
// back. moe_start up to the experts' launch (the CPU's begin at once), moe_finish from their merge: the block reads its
// experts' input before its mixer, so the mixer and the shared expert run while the CPU works.
void Session::moe(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring, float* out, int card) {
    moe_start(w, mw, x, rows, ring, card);
    moe_finish(w, mw, rows, ring, out, nullptr, card);
}

void Session::moe_start(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring, int card) {
    const int E = g_.n_embd, k = g_.n_used;
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
    if (w.prompt_rows(rows)) {   // a prompt chunk: the products on the tensor cores, every expert on the card or staged
        prompt_->route(x, rows, mw.router.w, mw.bias, ra, mw.lat_down.w, w.rlog, w.ids, w.rw, w.lat, stream_);
        prompt_->experts(mw.layer, w.lat, w.ids, rows, w.ex_rows, stream_);
    } else {
        const int32_t* ids = moe_route(w, mw, x, rows, ring, card);
        decode_own(w, mw, rows, card, ids);
    }
}

// `warm`: the next block's first matrix, pulled into L2 while the merge waits on the host.
void Session::moe_finish(Work& w, const MoeWeights& mw, int rows, bool ring, float* out, const Mx8* warm, int card) {
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    TierExperts* ex = m_.experts(card);
    if (!w.prompt_rows(rows) && ring && ex && ex->off_card())
        ex->merge(mw.layer, rows, w.ids, w.ex_rows, stream_, warm ? warm->w : nullptr,
                  warm ? (size_t) warm->rows * (size_t) (warm->K / 128) * 132 : 0);
    else if (!w.prompt_rows(rows) && ex && ex->off_card() && ex->peer())
        ex->merge_peer(mw.layer, rows, w.ids, w.ex_rows, stream_);
    latent_combine(w.ex_rows, w.rw, rows, k, LT, mw.lat_norm, g_.rms_eps, w.latn, stream_);
    bf16(w, mw.lat_up.w, E, LT, w.latn, rows, out, E);
}

// A window's routed experts: the router, the latent projection and what leaves the card (the doorbell), then the card's own
// experts from the tier's table. Those off the card are rung through the doorbell (merged by moe_finish); without `ring` (the
// drafter's: a draft only has to be likely, and the window verifies it) those in RAM add nothing and a second card's still come
// (its doorbell visit costs no CPU pool).
const int32_t* Session::moe_route(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring, int card) {
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
    TierExperts& ex = *m_.experts(card);
    const bool off = ex.off_card() && ring;
    int32_t* ids = off ? ex.choices(mw.layer, rows) : w.ids;
    bk::router_bf16(x, mw.router.w, mw.bias, rows, ra, w.rlog, ids, w.rw, stream_);
    bf16(w, mw.lat_down.w, LT, E, x, rows, w.lat, LT);
    if (ring) ex.peer_send(mw.layer, rows, w.lat, ids, stream_);   // the second card starts before the card's own experts
    if (off) ex.ring(mw.layer, rows, w.lat, stream_);
    else if (ex.off_card()) {   // the cards' alone: a second card's pairs through the doorbell, the RAM tier's left out
        cudaMemsetAsync(w.ex_rows, 0, (size_t) rows * k * LT * 4, stream_);
        if (ex.peer()) ex.ring_peer(mw.layer, rows, w.lat, ids, stream_);
    }
    return ids;
}

void Session::decode_own(Work& w, const MoeWeights& mw, int rows, int card, const int32_t* ids) {
    const int LT = g_.n_latent, k = g_.n_used;
    TierExperts& ex = *m_.experts(card);
    bk::native_quantize_q8_1(w.lat, w.exq, LT, rows, stream_);   // the card's own: after the doorbell, which the CPU waits on
    bk::moe_plan(ids, rows, k, g_.n_expert, ex.tab(mw.layer), w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, stream_);
    bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, LT, g_.n_ff_exp);
    bk::native_expert_gateless(L, g_.clamp);
    const int pairs = rows * k;
    bk::native_expert_grouped(L, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, std::min(pairs, g_.n_expert), pairs, w.exq,
                              w.ex_scr, w.ex_rows, stream_);
}

// A window's squared ReLU in place, its q8_1 codes in w.xq for the product after it.
void Session::glu(Work& w, float* h, int64_t n) {
    relu2_q8_1(h, h, w.xq, n, g_.clamp, stream_);
}

void Session::window_mlp(Work& w, const Mx8& up, const Mx8& down, int rows, bool xq) {
    mx8(w, up, xq ? nullptr : w.xf, rows, w.ffh);
    glu(w, w.ffh, (int64_t) rows * up.rows);
    mx8(w, down, nullptr, rows, w.upd);
}

// The blocks and the head over `rows` rows (tokens and positions staged, the streams embedded): every row's final normed
// state into the session's tap for a window or w.hn for a prompt, the head over the last `head` rows into the logits. A
// sublayer's write into the streams waits for the next reads, and goes with them in one stream_step; a window's reads
// for a product also leave their q8_1 codes in w.xq.
void Session::body(Work& w, int rows, int head, int64_t keys, bool window, int only_block) {
    if (only_block >= 0) {
        body_range(w, rows, head, keys, window, only_block, only_block + 1, card_of_block((size_t) only_block), false);
        return;
    }
    body_range(w, rows, head, keys, window, 0, (int) m_.blocks().size(), 0, true);
}

// Blocks [first_block, end_block) on card `card`: its weights, caches, state arrays, expert tier, stream and MoE fork
// events (swapped into the session for the launches, restored on every path). With `finish_head` card 0 commits the
// pending residual into the final norm, tap and head; without it the pending residual is committed to the streams and the
// range ends for the next card.
void Session::body_range(Work& w, int rows, int head, int64_t keys, bool window, int first_block, int end_block, int card,
                         bool finish_head) {
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    const bool split = m_.split();
    const cudaStream_t saved_stream = stream_, saved_side = side_;
    const cudaEvent_t saved_fork = fork_ev_, saved_join = join_ev_;
    if (split) {
        if (const SplitShared* sp = m_.split_shared()) {
            const SplitShared::Card& cd = sp->card(card);
            stream_ = m_.split_same() ? sp->card(0).stream : cd.stream;
            if (cd.side) side_ = cd.side;
            if (cd.fork_ev) fork_ev_ = cd.fork_ev;
            if (cd.join_ev) join_ev_ = cd.join_ev;
        }
    }
    const core::OnDevice on(m_.card_device(card));
    const auto restore = [&]() {
        stream_ = saved_stream;
        side_ = saved_side;
        fork_ev_ = saved_fork;
        join_ev_ = saved_join;
    };
    try {
        const int32_t* pos = w.io + w.R;
        void* xq = w.prompt_rows(rows) ? nullptr : w.xq;   // a window's, a batch window's too (w.xq holds its rows)
        const bool fork = !w.prompt_rows(rows);
        struct Write {
            const float *u = nullptr, *u2 = nullptr, *write = nullptr, *retain = nullptr;
        } pend;
        const auto step = [&](StreamRead a, StreamRead b, int n) {
            const StreamRead rd[2] = {a, b};
            stream_step(w.streams, pend.u, pend.u2, pend.write, pend.retain, g_.max_forget, rd, n, eps, rows, E, stream_);
            pend = {};
        };
        // Both dense and shared MLPs consume the read in its product's activation format.
        const auto ffn = [&](const BlockWeights& b, const Mx8& up, const Mx8& down) {
            if (xq) {
                step({b.ffn.read, b.ffn_norm, w.xf, xq}, {}, 1);
                window_mlp(w, up, down, rows, true);
            } else {
                step({b.ffn.read, b.ffn_norm, nullptr, nullptr, prompt_->input_planes()}, {}, 1);
                prompt_->mlp(up, down, rows, w.upd, stream_);
            }
        };
        const auto& blocks = m_.blocks();
        const size_t first = (size_t) first_block;
        const size_t end = (size_t) end_block;
        TierExperts* ex = m_.experts(card);
        for (size_t bi = first; bi < end; ++bi) {
            const BlockWeights& b = blocks[bi];
            if (b.b.kind == Kind::Mlp) {
                ffn(b, b.up, b.down);
                pend = {w.upd, nullptr, b.ffn.write, b.ffn.retain};
                continue;
            }
            // After sparse attention the card's experts can finish before the shared MLP. Collect
            // and project the routed rows on their own stream while the mixer writes its update.
            const bool overlap = fork && b.moe.layer >= 0 && b.b.kind == Kind::Sdsa && !(ex && ex->peer());
            const auto finish = [&] {
                Mx8 warm;
                if (bi + 1 < blocks.size()) {
                    const BlockWeights& next = blocks[bi + 1];
                    warm = next.b.kind == Kind::Gdp ? next.gdp.in : next.b.kind == Kind::Mlp ? next.up : next.sdsa.qkv;
                    if (overlap) warm.rows /= 4;   // leave bandwidth for the shared MLP
                }
                moe_finish(w, b.moe, rows, true, w.routed, &warm, card);
            };
            StreamRead attn{b.attn.read, b.attn_norm, w.xa, xq};
            if (!fork && b.b.kind == Kind::Gdp) {
                // Both projections read after the routed branch has used the prompt's own input planes.
                // The BF16 rows and the MXFP8 planes (33 bytes per 32 values) fit in the FP32 rows.
                attn.out = nullptr;
                attn.out_bf16 = reinterpret_cast<uint16_t*>(w.xa);
                attn.out_mx = attn.out_bf16 + (size_t) rows * E;
            }
            if (b.moe.layer >= 0) {
                step({b.moe.read, b.moe.norm, w.xr, nullptr}, attn, 2);
                if (fork) {   // the card's own experts beside the mixer
                    // The router, the latent projection and what leaves the card go first, on this stream: the mixer's first
                    // product fills every SM for a while, and a kernel forked behind it waits for that. The route ends with
                    // the doorbell when experts are off the card, otherwise with the latent projection, a
                    // kernel that calls pdl_wait before it reads or writes anything; the product's own pdl_wait therefore
                    // still covers everything before it
                    const int32_t* ids = moe_route(w, b.moe, w.xr, rows, true, card);
                    cudaEventRecord(fork_ev_, stream_);
                    cudaStreamWaitEvent(side_, fork_ev_, 0);
                    std::swap(stream_, side_);
                    {
                        const bk::PdlScope pdl(true, true);
                        decode_own(w, b.moe, rows, card, ids);
                        if (overlap) finish();
                    }
                    std::swap(stream_, side_);
                    cudaEventRecord(join_ev_, side_);
                } else {
                    moe(w, b.moe, w.xr, rows, true, w.routed, card);   // release the expert rows for the mixer
                }
            } else {
                step(attn, {}, 1);
            }
            if (b.b.kind == Kind::Gdp) gdp(w, b, rows, window, xq != nullptr, card);
            else {
                const int local = sdsa_state_index(card, b.state);
                sdsa(w, b.sdsa, card_state(card).caches_[(size_t) local], w.xa, rows, pos, keys, w.upd, xq != nullptr, b.state,
                      card);
            }
            pend = {w.upd, nullptr, b.attn.write, b.attn.retain};
            if (b.moe.layer < 0) continue;
            ffn(b, b.moe.sh_up, b.moe.sh_down);
            if (fork) {
                cudaStreamWaitEvent(stream_, join_ev_, 0);
                if (overlap) bk::pdl_state().plain = 1;   // the next residual reads both streams
                else finish();
            }
            pend = {w.upd, w.routed, b.ffn.write, b.ffn.retain};
        }
        if (!finish_head) {
            step({}, {}, 0);   // commit the pending residual before another card or chunk reads the streams
        } else {
            float* hn = window && segs_.empty() ? tap_ : w.hn;
            step({m_.readout(), m_.output_norm(), hn, nullptr}, {}, 1);
            if (!segs_.empty()) {   // a batch window: each segment's taps to its session, every row's logits to the shared rows
                for (const Seg& sg : segs_)
                    cudaMemcpyAsync(sg.s->tap_, w.hn + (size_t) sg.row0 * E, (size_t) sg.rows * E * 4, cudaMemcpyDeviceToDevice, stream_);
                if (head > 0) mx8(w, m_.head(), w.hn, rows, m_.batch().logits);
            } else if (head > 0) {
                mx8(w, m_.head(), hn + (size_t) (rows - head) * E, head, logits_);
            }
        }
    } catch (...) {
        restore();
        throw;
    }
    restore();
}

const int32_t* Session::draw(const model::DecodeRequest& r, int t0, int rows, cudaStream_t st, std::string& err) {
    bk::SamplerParams sp;
    if (r.sampling) sp = *r.sampling;
    else sp.greedy = true;
    if (!r.sampling) sp.temperature = 0.f;
    sp.counter += (uint64_t) t0;
    sp.logit_bias = draws_.bias();
    history_len_ = r.history != nullptr ? r.history_len : 0;
    if (history_len_ > 0) {
        const size_t n = (size_t) w_.R * history_len_;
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
        cudaMemcpyAsync(d_hist_, r.history + (size_t) t0 * history_len_, (size_t) rows * history_len_ * 4, cudaMemcpyHostToDevice,
                        st);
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
