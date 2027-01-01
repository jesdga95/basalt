// src/models/mistral5/session_split_forward.cpp - the split forward: one card's window across every card, and the
// card-0 recompute of the head's exact logits.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/sampler_compact.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/residency.hpp"
#include "models/mistral5/split_run.hpp"

#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <utility>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

// `warm`: the next block's first matrix, pulled into L2 while the merge waits on the host.
// R6a gate: may `moe_finish` run on the side stream beside a GDP block's mixer
// and shared MLP? `moe_finish` (all-on-card, non-prompt) reads/writes only
// w.ex_rows, w.rw, w.latn, w.routed and w.ad_zr, plus the lat_up/lat_norm
// weights. A GDP block on the main stream reads/writes w.xa, w.xq, w.proj,
// w.ab, w.go, w.upd, w.ad_z and its own weights, and the shared MLP reads/
// writes w.xf, w.xq, w.ffh, w.upd and w.ad_z. The two sides are safe exactly
// when those byte ranges are disjoint. `moe_start`/`decode_own` already run on
// the side stream before `moe_finish`, sequentially, so their buffers need no
// check; CardSession state (gs_/gconv_/rec_*) and BatchCard::gseg are separate
// allocations, never Work aliases. The prompt layout's `lay_work` overlays
// (share) are excluded by the `w.prompt` guard, as are off-card merges.
static bool ranges_overlap(const void* a, size_t a_bytes, const void* b, size_t b_bytes) {
    if (a_bytes == 0 || b_bytes == 0) return false;
    const uintptr_t a0 = (uintptr_t) a, a1 = a0 + a_bytes, b0 = (uintptr_t) b, b1 = b0 + b_bytes;
    return a0 < b1 && b0 < a1;
}

bool& Session::gdp_moe_overlap_disabled_for_test() {
    static bool disabled = false;
    return disabled;
}

bool Session::moe_finish_overlap_ok(const BlockWeights& b, const Work& w, int rows, const TierExperts* ex) const {
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    if (rows <= 0 || rows > kRows || w.prompt) return false;
    if (b.b.kind != Kind::Gdp || b.moe.layer < 0) return false;
    if (!ex || !ex->all_on_card()) return false;
    if (E <= 0 || LT <= 0 || k <= 0 || w.R <= 0) return false;
    if (!w.ex_rows || !w.rw || !w.latn || !w.routed || !w.xa || !w.xq || !w.proj || !w.ab || !w.go || !w.upd ||
        !w.xf || !w.ffh)
        return false;
    if (!b.gdp.in.w || !b.gdp.out.w || !b.gdp.ab.w || !b.gdp.conv || !b.gdp.a_log || !b.gdp.dt_bias || !b.gdp.norm ||
        !b.moe.lat_up.w || !b.moe.lat_norm || !b.moe.sh_up.w || !b.moe.sh_down.w || b.gdp.in.rows <= 0 ||
        b.gdp.in.K <= 0 || b.gdp.out.rows <= 0 || b.gdp.out.K <= 0 || b.gdp.ab.rows <= 0 || b.gdp.ab.K <= 0 ||
        b.moe.lat_up.rows <= 0 || b.moe.lat_up.K <= 0 || b.moe.sh_up.rows <= 0 || b.moe.sh_up.K <= 0 ||
        b.moe.sh_down.rows <= 0 || b.moe.sh_down.K <= 0)
        return false;
    const bool adapted_scratch = g_.adapter_rank > 0;
    if (adapted_scratch && (!w.ad_z || !w.ad_zr)) return false;
    const int64_t max_k = std::max<int64_t>({b.gdp.in.K, b.moe.sh_up.K, b.moe.sh_down.K, (int64_t) g_.gdp.out_cols()});
    if (max_k <= 0) return false;
    struct Range { const void* p; size_t bytes; };
    // Fixed-size stack arrays: this gate runs on every GDP+MoE block of every
    // non-captured decode step, so no heap allocation here. `finish` holds at
    // most 5 entries and `other` at most 20.
    Range finish[5];
    size_t finish_n = 0;
    finish[finish_n++] = {w.ex_rows, (size_t) rows * (size_t) k * (size_t) LT * 4};
    finish[finish_n++] = {w.rw, (size_t) rows * (size_t) k * 4};
    finish[finish_n++] = {w.latn, (size_t) rows * (size_t) LT * 4};
    finish[finish_n++] = {w.routed, (size_t) rows * (size_t) E * 4};
    if (adapted_scratch)
        finish[finish_n++] = {w.ad_zr, bk::adapter::scratch_floats(1, w.R, g_.adapter_rank) * 4};
    Range other[20];
    size_t other_n = 0;
    other[other_n++] = {w.xa, (size_t) rows * (size_t) E * 4};
    other[other_n++] = {w.xq, (size_t) rows * (size_t) (max_k / 32) * 36};
    other[other_n++] = {w.proj, (size_t) rows * (size_t) std::max<int64_t>(b.gdp.in.rows, (int64_t) g_.gdp.conv_cols()) * 4};
    other[other_n++] = {w.ab, (size_t) rows * (size_t) (g_.gdp.heads * (1 + g_.gdp.n)) * 4};
    other[other_n++] = {w.go, (size_t) rows * (size_t) g_.gdp.out_cols() * 4};
    other[other_n++] = {w.upd, (size_t) rows * (size_t) E * 4};
    other[other_n++] = {w.xf, (size_t) rows * (size_t) E * 4};
    other[other_n++] = {w.ffh, (size_t) rows * (size_t) (b.moe.sh_up.rows > 0 ? b.moe.sh_up.rows : g_.n_ff_exp) * 4};
    if (adapted_scratch)
        other[other_n++] = {w.ad_z, bk::adapter::scratch_floats(bk::adapter::kMaxDests, w.R, g_.adapter_rank) * 4};
    // `b.gdp.in`/`b.gdp.out` are Mx8 (type 46): rows * (K / 128) * 132 bytes,
    // not rows * K.
    other[other_n++] = {b.gdp.in.w, (size_t) b.gdp.in.rows * (size_t) (b.gdp.in.K / 128) * 132};
    other[other_n++] = {b.gdp.out.w, (size_t) b.gdp.out.rows * (size_t) (b.gdp.out.K / 128) * 132};
    other[other_n++] = {b.gdp.ab.w, (size_t) b.gdp.ab.rows * (size_t) b.gdp.ab.K * 2};
    other[other_n++] = {b.gdp.conv, (size_t) g_.gdp.conv_cols() * (size_t) g_.gdp.conv * 4};
    other[other_n++] = {b.gdp.a_log, (size_t) g_.gdp.heads * 4};
    other[other_n++] = {b.gdp.dt_bias, (size_t) g_.gdp.heads * 4};
    other[other_n++] = {b.gdp.norm, (size_t) g_.gdp.out_cols() * 4};
    // moe_finish's own weights, and the shared-MLP weights it runs beside.
    other[other_n++] = {b.moe.lat_up.w, (size_t) b.moe.lat_up.rows * (size_t) b.moe.lat_up.K * 2};
    other[other_n++] = {b.moe.lat_norm, (size_t) LT * 4};
    other[other_n++] = {b.moe.sh_up.w, (size_t) b.moe.sh_up.rows * (size_t) (b.moe.sh_up.K / 128) * 132};
    other[other_n++] = {b.moe.sh_down.w, (size_t) b.moe.sh_down.rows * (size_t) (b.moe.sh_down.K / 128) * 132};
    for (size_t i = 0; i < finish_n; ++i)
        for (size_t j = 0; j < other_n; ++j)
            if (ranges_overlap(finish[i].p, finish[i].bytes, other[j].p, other[j].bytes)) return false;
    return true;
}


bool Session::split_forward(const int32_t* tokens, int rows, int64_t pos0, int head, const float* embeds, std::string& err,
                            int vhead) {
    SplitShared* sp = m_.split_shared();
    adapted_ = adapter_ >= 0;   // the rows staged below carry this session's adapter index
    if (!sp) {
        err = "mistral5: the split's shared state is missing";
        return false;
    }
    const int n = m_.cards();
    const int E = g_.n_embd;
    const int64_t keys = keys_of(pos0 + rows - 1);
    if (!m_.vproxy() || !m_.vhead_scratch() || !bk::mx_vhead_supported(E, (int) g_.n_vocab, head)) vhead = 0;   // no proxy on card 0: the exact head
    const bool same = m_.split_same();
    const auto stream_c = [&](int c) -> cudaStream_t {
        return same ? sp->card(0).stream : sp->card(c).stream;
    };
    const auto abort_all = [&]() {
        for (int c = 0; c < n; ++c) {
            const core::OnDevice on(m_.card_device(c));
            if (TierExperts* ex = m_.experts(c)) ex->abort_window(err, stream_c(c));
            const SplitShared::Card& cd = sp->card(c);
            if (cd.side) (void) cudaStreamSynchronize(cd.side);
            (void) cudaStreamSynchronize(stream_c(c));
        }
    };
    const auto close_begun = [&](int begun) {   // the windows begun on cards [0, begun) close again, and the card at
                                                // `begun` (whose begin/stage failed) is drained too
        for (int c = begun - 1; c >= 0; --c) {
            const core::OnDevice on(m_.card_device(c));
            if (TierExperts* ex = m_.experts(c)) {
                ex->abort_window(stream_c(c));
                (void) cudaGetLastError();   // best-effort close: keep its error out of the caller's own check
            }
            const SplitShared::Card& cd = sp->card(c);
            if (cd.side) (void) cudaStreamSynchronize(cd.side);
            (void) cudaStreamSynchronize(stream_c(c));
        }
        if (begun < n) {   // drain the failing card's streams, though its window never began
            const core::OnDevice on(m_.card_device(begun));
            const SplitShared::Card& cd = sp->card(begun);
            if (cd.side) (void) cudaStreamSynchronize(cd.side);
            (void) cudaStreamSynchronize(stream_c(begun));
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
        if (!sp->stage(0, tokens, rows, pos0, err, adapter_)) {
            close_begun(n);
            return false;
        }
    } else {
        for (int c = 0; c < n; ++c)
            if (!sp->stage(c, tokens, rows, pos0, err, adapter_)) {
                close_begun(n);   // every card's window began before any staging ran
                return false;
            }
    }
    const auto run_body = [&](int c, Work& w, const cudaStream_t st, bool finish_head, int head_arg) {
        const bk::PdlScope pdl(true, true);
        if (c == 0 && !finish_head) {
            if (embeds) replicate_streams(embeds, rows, E, w.streams, st);
            else embed_streams(m_.embedding(), w.io, rows, E, w.streams, st);
        }
        body_range(w, rows, head_arg, keys, true, finish_head ? m_.block_end(0) : m_.block_begin(c),
                   finish_head ? m_.block_end(0) : m_.block_end(c), c, finish_head, finish_head ? vhead : 0);
    };
    bool ok = true;
    try {
        if (same) {
            SplitShared::Card& cd0 = sp->card(0);
            Work& w = cd0.work;
            const cudaStream_t st0 = cd0.stream;
            for (int c = 0; c < n; ++c) {
                const core::OnDevice on(m_.card_device(c));
                run_body(c, w, st0, false, 0);
            }
            {
                const core::OnDevice on(m_.card_device(0));
                run_body(0, w, st0, true, head);
            }
        } else {
            for (int c = 0; c < n; ++c) {
                const core::OnDevice on(m_.card_device(c));
                SplitShared::Card& cd = sp->card(c);
                Work& w = cd.work;
                const cudaStream_t st = cd.stream;
                if (c > 0 && !sp->recv_window_hop(c - 1, w.streams, rows, st, err))
                    throw std::runtime_error(err);
                run_body(c, w, st, false, 0);
                if (!sp->send_window_hop(c, w.streams, rows, st, err))
                    throw std::runtime_error(err);
            }
            {
                const core::OnDevice on(m_.card_device(0));
                SplitShared::Card& cd = sp->card(0);
                Work& w = cd.work;
                const cudaStream_t st = cd.stream;
                if (!sp->recv_window_hop(n - 1, w.streams, rows, st, err))
                    throw std::runtime_error(err);
                run_body(0, w, st, true, head);
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    bool bad = !ok;
    if (!bad) bad = !check(err);
    if (!bad) {
        for (int c = 0; c < n; ++c) {
            const core::OnDevice on(m_.card_device(c));
            if (TierExperts* ex = m_.experts(c)) {
                if (ex->failed(err)) {
                    bad = true;
                    break;
                }
            }
        }
    }
    if (bad) {
        abort_all();
        return false;
    }
    for (int c = 0; c < n; ++c) {
        const core::OnDevice on(m_.card_device(c));
        TierExperts* ex = m_.experts(c);
        if (!ex) continue;
        ex->issue_copies();
        ex->end_window(rows, stream_c(c));
    }
    if (!check(err)) {
        abort_all();
        return false;
    }
    for (int c = 0; c < n; ++c) {
        const core::OnDevice on(m_.card_device(c));
        if (TierExperts* ex = m_.experts(c)) {
            if (ex->failed(err)) {
                abort_all();
                return false;
            }
        }
    }
    win_pos_ = pos0;
    win_rows_ = rows;
    win_inplace_ = rows == 1;
    win_conv_inplace_ = false;
    head_exact_ = head == 0 || !vhead;
    win_row0_ = 0;
    win_tok_.assign(tokens ? tokens : nullptr, tokens ? tokens + rows : nullptr);
    if (!tokens) win_tok_.assign((size_t) rows, g_.img_token);
    return true;
}

bool Session::ensure_exact_logits_split(Work& w, const float* hn, int rows, int head_rows, cudaStream_t stream,
                                        std::string& err) {
    if (head_rows <= 0) return true;
    if (rows < head_rows) {
        err = "the window's states are gone";
        return false;
    }
    const core::OnDevice on(m_.card_device(0));   // card 0's device for the whole recompute
    const cudaStream_t saved = stream_;
    stream_ = stream;   // mx8 launches on the session's stream member: point it at card 0's stream for the scope
    bool ok = false;
    try {
        mx8(w, m_.head(), hn + (size_t) (rows - head_rows) * g_.n_embd, head_rows, logits_);
        ok = check(err);
    } catch (const std::exception& e) {
        err = e.what();
    }
    stream_ = saved;
    if (ok) ok = cudaStreamSynchronize(stream) == cudaSuccess;   // the same stream mx8 ran on
    if (!ok && err.empty()) err = "the head failed";
    return ok;
}


}  // namespace basalt::models::mistral5
