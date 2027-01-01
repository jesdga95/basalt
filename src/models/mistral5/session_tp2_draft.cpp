// src/models/mistral5/session_tp2_draft.cpp - TP=2 MTP history, 50/50 sharded draft head chain, background table
// preparation behind draft execution, and TP=2 low-memory sleep/wake for Mistral 5.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

bool Session::mtp_history_tp2(int rank, Work& w, int rows, const int32_t* staged_io, const float* h,
                              std::string& err, int mtp_slot, int state) {
    const MtpWeights& mt = *m_.mtp(rank);
    const int E = g_.n_embd;
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
    const SdsaCache& mc = rank == 0 ? mtp_cache_ : r1_.mtp_cache;
    if (staged_io != nullptr) {
        cudaMemcpyAsync(w.io, staged_io, (size_t) 2 * w.R * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        if (mtp_slot >= 0) cudaEventRecord(mtp_io_ev_[rank][mtp_slot], st);
    }
    embed_rows(m_.embedding(), w.io, rows, E, w.xr, st);
    mtp_concat(w.xr, h, mt.enorm, mt.hnorm, g_.rms_eps, rows, E, w.proj, st);
    bk::native_quantize_q8_1(w.proj, w.xq, (int) mt.eh.K, rows, st);
    bk::native_mxfp8_mmvq(mt.eh.w, w.xq, w.xf, (int) mt.eh.K, (int) mt.eh.rows, rows, st);
    bk::rms_norm_rows(w.xf, mt.attn_norm, rows, E, g_.rms_eps, w.xa, st);
    sdsa_keys_tp2(rank, w, mt.sdsa, mc, w.xa, rows, w.io + w.R, true, false, state);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("tensor-mode mtp_history rank ") + std::to_string(rank) + ": " + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

void Session::draft_chain_tp2(int rank, int n, int64_t keys) {
    const MtpWeights& mt = *m_.mtp(rank);
    Drafts& ds = rank == 0 ? ds_ : r1_.ds;
    Work& w = ds.w;
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream, side = rank == 0 ? side_ : r1_.side;
    const cudaEvent_t fork_ev = rank == 0 ? fork_ev_ : r1_.fork_ev, join_ev = rank == 0 ? join_ev_ : r1_.join_ev;
    const SdsaCache& mc = rank == 0 ? mtp_cache_ : r1_.mtp_cache;
    const bk::TpSync& sync = m_.tp_mtp(rank);
    TpExpertStore* tp_ex = m_.tp_experts();
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    const float eps = g_.rms_eps;
    const Mx8& head = m_.draft_head(rank);
    const size_t partial_off = (bk::mx_screen_scratch_bytes(head.rows) + 255) & ~(size_t) 255;
    auto* partial = reinterpret_cast<bk::MxScreenPartial*>(static_cast<uint8_t*>(ds.screen) + partial_off);

    for (int j = 0; j < n; ++j) {
        const int32_t* pos = ds.io + j;
        const int32_t* tok = ds.io + kMaxDrafts + j;
        embed_rows(m_.embedding(), tok, 1, E, w.xa, st);
        mtp_concat(w.xa, j == 0 ? ds.hin : w.hn, mt.enorm, mt.hnorm, eps, 1, E, ds.cat, st);
        bk::native_quantize_q8_1(ds.cat, w.xq, (int) mt.eh.K, 1, st);
        bk::native_mxfp8_mmvq(mt.eh.w, w.xq, ds.x, (int) mt.eh.K, (int) mt.eh.rows, 1, st);

        // the experts' and the mixer's norms of the one row (w.xa is free once mtp_concat has read it)
        bk::rms_norm_rows(ds.x, mt.moe.norm, 1, E, eps, w.xr, st);
        bk::rms_norm_rows(ds.x, mt.attn_norm, 1, E, eps, w.xa, st);
        bk::RouterArgs ra;
        ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale,
        ra.gate = bk::RouterGate::Sigmoid;
        bk::bf16_gemv_fp32_mmvf_pair(w.xr, E, mt.moe.router.w, w.rlog, g_.n_expert, g_.n_expert, mt.moe.lat_down.w,
                                     w.lat, LT, LT, E, 1, st);
        bk::router_select(w.rlog, mt.moe.bias, 1, ra, w.ids, w.rw, st);
        cudaEventRecord(fork_ev, st);
        cudaStreamWaitEvent(side, fork_ev, 0);
        {
            const bk::PdlScope pdl(true, true);
            moe_local_tp2(rank, w, mt.moe, 1, w.ids, side);
        }
        cudaEventRecord(join_ev, side);

        sdsa_tp2(rank, w, mt.sdsa, mc, w.xa, 1, pos, keys, w.upd, false, -1, &sync);
        cudaStreamWaitEvent(st, join_ev, 0);

        // Single-CTA fused all-reduce for sdsa.out (3072) and moe_latent (768).
        tp_mtp_sdsa_moe_ar(ds.x, w.upd, ds.res, w.ex_rows, w.rw, w.ids, tp_ex->own_mask(rank, mt.moe.layer), k, E, LT,
                           mt.moe.lat_norm, eps, w.latn, sync, st);

        bk::rms_norm_rows(ds.res, mt.ffn_norm, 1, E, eps, w.xf, st);
        shared_expert_tp2(rank, w, mt.moe, w.xf, 1, w.upd, false);
        const int half_lt = LT / 2;
        bk::bf16_gemv_fp32_mmvf_multi(w.latn + rank * half_lt, LT, mt.moe.lat_up.w, w.routed, E, half_lt, E, 1, st);
        // Fused all-reduce (sh_down + lat_up), residual add, RMSNorm, and Q8_1 quantization.
        tp_mtp_ffn_ar_norm(w.upd, w.routed, ds.res, mt.norm, eps, 1, E, w.hn, w.xq, sync, st);

        // Each card screens its half of the subset draft vocabulary, then reduces the 16-byte partial into identical
        // (token_id, prob) on both ranks.
        float* lp = ds.lp + (size_t) j * bk::kLogprobStride;
        bk::mx_screen_top1_partial(m_.head_screen(rank), head.w, w.xq, E, head.rows, m_.draft_map(rank), ds.screen,
                                   partial, st);
        tp_draft_screen_reduce(partial, ds.io + kMaxDrafts + 1 + j, rank == 0 ? lp : nullptr, sync, st);
    }
}

// Draft-in-verify: the verify window's rows through the MTP block in one step on the window's scratch after its head, row
// i from (tap[i], pick[i]) at the window's position i, keyed for `keys` like the window. Rank 0's picks go to rank 1
// first. A row attends only to itself and the rows before it, so the MTP cache's rows up to the accepted one match
// the history (equivalent up to batched vs single-row kernels and draft-vocabulary timing); the accepted row by exact
// match (tp_accept_row) leaves its state in ds.hin and its draft (token, probability) in div_d_.
void Session::draft_rows_tp2(int rank, int rows, int n, int64_t keys) {
    const MtpWeights& mt = *m_.mtp(rank);
    BatchScratch& b = m_.batch(rank);
    Work& w = b.w;
    const int S = m_.batch_rows();
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream, side = rank == 0 ? side_ : r1_.side;
    const cudaEvent_t fork_ev = rank == 0 ? fork_ev_ : r1_.fork_ev, join_ev = rank == 0 ? join_ev_ : r1_.join_ev;
    const SdsaCache& mc = rank == 0 ? mtp_cache_ : r1_.mtp_cache;
    const bk::TpSync& sync = m_.tp_mtp(rank);
    TpExpertStore* tp_ex = m_.tp_experts();
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    const float eps = g_.rms_eps;
    const Mx8& head = m_.draft_head(rank);
    const size_t partial_off = (bk::mx_screen_scratch_bytes_batch(head.rows, rows) + 255) & ~(size_t) 255;
    void* screen_scr = b.dr.screen;
    auto* partial = reinterpret_cast<bk::MxScreenPartial*>(static_cast<uint8_t*>(screen_scr) + partial_off);

    for (int j = 0; j < n; ++j) {
        const int32_t* pos = b.dr.io + (size_t) j * S;
        const int32_t* tok = b.dr.io + (size_t) (kMaxDrafts + j) * S;
        embed_rows(m_.embedding(), tok, rows, E, w.xa, st);
        mtp_concat(w.xa, j == 0 ? b.dr.hin : w.hn, mt.enorm, mt.hnorm, eps, rows, E, b.dr.cat, st);
        bk::native_quantize_q8_1(b.dr.cat, w.xq, (int) mt.eh.K, rows, st);
        bk::native_mxfp8_mmvq(mt.eh.w, w.xq, b.dr.x, (int) mt.eh.K, (int) mt.eh.rows, rows, st);

        bk::rms_norm_rows(b.dr.x, mt.moe.norm, rows, E, eps, w.xr, st);
        bk::rms_norm_rows(b.dr.x, mt.attn_norm, rows, E, eps, w.xa, st);
        bk::RouterArgs ra;
        ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale,
        ra.gate = bk::RouterGate::Sigmoid;
        bk::bf16_gemv_fp32_mmvf_pair(w.xr, E, mt.moe.router.w, w.rlog, g_.n_expert, g_.n_expert, mt.moe.lat_down.w,
                                     w.lat, LT, LT, E, rows, st);
        bk::router_select(w.rlog, mt.moe.bias, rows, ra, w.ids, w.rw, st);
        cudaEventRecord(fork_ev, st);
        cudaStreamWaitEvent(side, fork_ev, 0);
        {
            const bk::PdlScope pdl(true, true);
            moe_local_tp2(rank, w, mt.moe, rows, w.ids, side);
        }
        cudaEventRecord(join_ev, side);

        sdsa_tp2(rank, w, mt.sdsa, mc, w.xa, rows, pos, keys, w.upd, false, kMtpState, &sync);
        cudaStreamWaitEvent(st, join_ev, 0);

        tp_mtp_sdsa_moe_ar(b.dr.x, w.upd, b.dr.res, w.ex_rows, w.rw, w.ids, tp_ex->own_mask(rank, mt.moe.layer), k, E,
                           LT, mt.moe.lat_norm, eps, w.latn, sync, st, rows);

        bk::rms_norm_rows(b.dr.res, mt.ffn_norm, rows, E, eps, w.xf, st);
        shared_expert_tp2(rank, w, mt.moe, w.xf, rows, w.upd, false);
        const int half_lt = LT / 2;
        bk::bf16_gemv_fp32_mmvf_multi(w.latn + rank * half_lt, LT, mt.moe.lat_up.w, w.routed, E, half_lt, E, rows, st);
        tp_mtp_ffn_ar_norm(w.upd, w.routed, b.dr.res, mt.norm, eps, rows, E, w.hn, w.xq, sync, st);

        int32_t* out_ids = b.dr.io + (size_t) (kMaxDrafts + 1 + j) * S;
        float* out_lp = b.dr.lp + (size_t) j * S * bk::kLogprobStride;
        bk::mx_screen_top1_partial_batch(m_.head_screen(rank), head.w, w.xq, E, head.rows, rows, m_.draft_map(rank),
                                         screen_scr, partial, st);
        tp_draft_screen_reduce(partial, out_ids, rank == 0 ? out_lp : nullptr, sync, st, rows, bk::kLogprobStride);
    }
}

void Session::div_rows_tp2(int rank, Work& w, int rows, int64_t keys) {
    const MtpWeights& mt = *m_.mtp(rank);
    Drafts& ds = rank == 0 ? ds_ : r1_.ds;
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream, side = rank == 0 ? side_ : r1_.side;
    const cudaEvent_t fork_ev = rank == 0 ? fork_ev_ : r1_.fork_ev, join_ev = rank == 0 ? join_ev_ : r1_.join_ev;
    const SdsaCache& mc = rank == 0 ? mtp_cache_ : r1_.mtp_cache;
    const bk::TpSync& sync = m_.tp_dec(rank);   // the window's pair: its inbox holds rows x (E + LT)
    TpExpertStore* tp_ex = m_.tp_experts();
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    const float eps = g_.rms_eps;
    int32_t* pick = rank == 0 ? pick_ : r1_.pick;
    int32_t* out = div_d_[rank];
    float *x = w.streams, *res = w.streams + (size_t) w.R * E;   // the window's streams are spent after its head
    const Mx8& head = m_.draft_head(rank);
    const size_t partial_off = (bk::mx_screen_scratch_bytes(head.rows) + 255) & ~(size_t) 255;
    auto* partial = reinterpret_cast<bk::MxScreenPartial*>(static_cast<uint8_t*>(ds.screen) + partial_off);

    tp_broadcast_i32(pick, sync, st, rows);
    embed_rows(m_.embedding(), pick, rows, E, w.xa, st);
    mtp_concat(w.xa, rank == 0 ? tap_ : r1_.tap, mt.enorm, mt.hnorm, eps, rows, E, w.proj, st);
    bk::native_quantize_q8_1(w.proj, w.xq, (int) mt.eh.K, rows, st);
    bk::native_mxfp8_mmvq(mt.eh.w, w.xq, x, (int) mt.eh.K, (int) mt.eh.rows, rows, st);
    bk::rms_norm_rows(x, mt.moe.norm, rows, E, eps, w.xr, st);
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
    bk::bf16_gemv_fp32_mmvf_pair(w.xr, E, mt.moe.router.w, w.rlog, g_.n_expert, g_.n_expert, mt.moe.lat_down.w, w.lat,
                                 LT, LT, E, rows, st);
    bk::router_select(w.rlog, mt.moe.bias, rows, ra, w.ids, w.rw, st);
    cudaEventRecord(fork_ev, st);
    cudaStreamWaitEvent(side, fork_ev, 0);
    {
        const bk::PdlScope pdl(true, true);
        moe_local_tp2(rank, w, mt.moe, rows, w.ids, side);
    }
    cudaEventRecord(join_ev, side);
    bk::rms_norm_rows(x, mt.attn_norm, rows, E, eps, w.xa, st);
    sdsa_tp2(rank, w, mt.sdsa, mc, w.xa, rows, w.io + w.R, keys, w.upd, false, -1, &sync);
    cudaStreamWaitEvent(st, join_ev, 0);
    tp_mtp_sdsa_moe_ar(x, w.upd, res, w.ex_rows, w.rw, w.ids, tp_ex->own_mask(rank, mt.moe.layer), k, E, LT,
                       mt.moe.lat_norm, eps, w.latn, sync, st, rows);
    bk::rms_norm_rows(res, mt.ffn_norm, rows, E, eps, w.xf, st);
    shared_expert_tp2(rank, w, mt.moe, w.xf, rows, w.upd, false);
    const int half_lt = LT / 2;
    bk::bf16_gemv_fp32_mmvf_multi(w.latn + rank * half_lt, LT, mt.moe.lat_up.w, w.routed, E, half_lt, E, rows, st);
    tp_mtp_ffn_ar_norm(w.upd, w.routed, res, mt.norm, eps, rows, E, w.hn, nullptr, sync, st);

    tp_accept_row(pick, w.io, rows, w.hn, E, ds.hin, out, st);
    bk::native_quantize_q8_1(ds.hin, w.xq, E, 1, st);
    bk::mx_screen_top1_partial(m_.head_screen(rank), head.w, w.xq, E, head.rows, m_.draft_map(rank), ds.screen, partial,
                               st);
    tp_draft_screen_reduce(partial, out + 1, reinterpret_cast<float*>(out + 2), sync, st);
}

// Batch draft-in-verify: runs the MTP layer over all `rows` verify rows using shared BatchScratch buffers (leaving w.hn
// untouched for scatter_batch_tp2 by writing MTP output into w.streams + 2 * w.R * E), selects each segment's accepted
// row via tp_accept_row_segs into b.dr.hin[0..nseg-1], and screens all `nseg` draft heads in one batched call.
void Session::div_batch_tp2(int rank, Work& w, int rows, int64_t keys) {
    const MtpWeights& mt = *m_.mtp(rank);
    BatchScratch& b = m_.batch(rank);
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream, side = rank == 0 ? side_ : r1_.side;
    const cudaEvent_t fork_ev = rank == 0 ? fork_ev_ : r1_.fork_ev, join_ev = rank == 0 ? join_ev_ : r1_.join_ev;
    const SdsaCache& mc = rank == 0 ? mtp_cache_ : r1_.mtp_cache;
    const bk::TpSync& sync = m_.tp_dec(rank);
    TpExpertStore* tp_ex = m_.tp_experts();
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used, nseg = (int) segs_.size();
    const float eps = g_.rms_eps;
    int32_t* pick = b.picks;
    float* x = w.streams;
    float* res = w.streams + (size_t) w.R * E;
    float* mtp_hn = w.streams + (size_t) 2 * w.R * E;
    const Mx8& head = m_.draft_head(rank);
    const size_t partial_off = (bk::mx_screen_scratch_bytes_batch(head.rows, nseg) + 255) & ~(size_t) 255;
    auto* partial = reinterpret_cast<bk::MxScreenPartial*>(static_cast<uint8_t*>(b.dr.screen) + partial_off);

    tp_broadcast_i32(pick, sync, st, rows);
    embed_rows(m_.embedding(), pick, rows, E, w.xa, st);
    mtp_concat(w.xa, w.hn, mt.enorm, mt.hnorm, eps, rows, E, w.proj, st);
    bk::native_quantize_q8_1(w.proj, w.xq, (int) mt.eh.K, rows, st);
    bk::native_mxfp8_mmvq(mt.eh.w, w.xq, x, (int) mt.eh.K, (int) mt.eh.rows, rows, st);
    bk::rms_norm_rows(x, mt.moe.norm, rows, E, eps, w.xr, st);
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
    bk::bf16_gemv_fp32_mmvf_pair(w.xr, E, mt.moe.router.w, w.rlog, g_.n_expert, g_.n_expert, mt.moe.lat_down.w, w.lat,
                                 LT, LT, E, rows, st);
    bk::router_select(w.rlog, mt.moe.bias, rows, ra, w.ids, w.rw, st);
    cudaEventRecord(fork_ev, st);
    cudaStreamWaitEvent(side, fork_ev, 0);
    {
        const bk::PdlScope pdl(true, true);
        moe_local_tp2(rank, w, mt.moe, rows, w.ids, side);
    }
    cudaEventRecord(join_ev, side);
    bk::rms_norm_rows(x, mt.attn_norm, rows, E, eps, w.xa, st);
    sdsa_tp2(rank, w, mt.sdsa, mc, w.xa, rows, w.io + w.R, keys, w.upd, false, kMtpState, &sync);
    cudaStreamWaitEvent(st, join_ev, 0);
    tp_mtp_sdsa_moe_ar(x, w.upd, res, w.ex_rows, w.rw, w.ids, tp_ex->own_mask(rank, mt.moe.layer), k, E, LT,
                       mt.moe.lat_norm, eps, w.latn, sync, st, rows);
    bk::rms_norm_rows(res, mt.ffn_norm, rows, E, eps, w.xf, st);
    shared_expert_tp2(rank, w, mt.moe, w.xf, rows, w.upd, false);
    const int half_lt = LT / 2;
    bk::bf16_gemv_fp32_mmvf_multi(w.latn + rank * half_lt, LT, mt.moe.lat_up.w, w.routed, E, half_lt, E, rows, st);
    tp_mtp_ffn_ar_norm(w.upd, w.routed, res, mt.norm, eps, rows, E, mtp_hn, nullptr, sync, st);

    tp_accept_row_segs(pick, w.io, b.gseg, nseg, mtp_hn, E, b.dr.hin, b.tp_div_d, st);
    bk::native_quantize_q8_1(b.dr.hin, w.xq, E, nseg, st);
    bk::mx_screen_top1_partial_batch(m_.head_screen(rank), head.w, w.xq, E, head.rows, nseg, m_.draft_map(rank),
                                     b.dr.screen, partial, st);
    tp_draft_screen_reduce(partial, b.tp_div_d + kTpMaxSlots,
                           rank == 0 ? reinterpret_cast<float*>(b.tp_div_d + 2 * kTpMaxSlots) : nullptr, sync, st, nseg, 1);
}

bool Session::div_fits(int rows) const {
    const int64_t w = (int64_t) g_.n_embd + g_.n_latent;
    return m_.mtp(0) != nullptr && rows >= 1 && rows <= kMaxDrafts + 1 && w <= 4096 &&
           rows * w <= m_.tp_dec(0).max_f32_elems;
}

model::Result Session::draft_begin_tp2(int32_t anchor, int64_t pos, int n) {
    if (model::Result r = draft_ready(pos, n); !r.ok() || n == 0) { div_ready_ = false; return r; }
    // draft-in-verify: the window settled at pos made the first draft from the anchor's row (equivalent up to
    // draft-vocabulary timing; verify remains exact), so the chain runs n - 1 steps from pos; else n steps from pos - 1.
    // the cache then holds every position before pos for the next window, if its first token is the anchor.
    const bool dv = div_ready_ && head_rows_ > 0 && pos == div_pos_ && anchor == div_anchor_ && mtp_next_ == pos - 1;
    div_ready_ = false;
    mtp_exact_ = pos, mtp_anchor_ = anchor;
    const int steps = dv ? n - 1 : n;
    std::string err;
    for (int j = 0; j < kMaxDrafts; ++j) ds_.io_h[j] = (int32_t) (pos - (dv ? 0 : 1) + j);
    ds_.io_h[kMaxDrafts] = dv ? div_tok_ : anchor;
    if (dv) ds_.io_h[kMaxDrafts + 1] = div_tok_, ds_.lp_h[0] = div_prob_;
    // All dynamic spare rows live on Rank 1; draft_ctx_tp2 enqueues updates on stream_[1] before launch.
    m_.draft_ctx(nullptr, 0, anchor, stream_);

    const int64_t keys = keys_of(pos + n - 2);
    const uint64_t key = ((uint64_t) keys << 8) | (uint64_t) steps;
    enum class Mode { Replay, Direct, Capture };
    Mode mode = (ds_.graphs.count(key) && r1_.ds.graphs.count(key)) ? Mode::Replay
                : ds_nocapture_.count(key) != 0                     ? Mode::Direct
                                                                    : Mode::Capture;

    if (steps > 0 && mode == Mode::Capture) {
        const auto cap_t0 = std::chrono::steady_clock::now();
        if (ds_.graphs.size() >= 8) {
            bool pruned = false;
            for (auto it = ds_.graphs.begin(); it != ds_.graphs.end();)
                if ((it->first >> 8) != (uint64_t) keys) { it = ds_.graphs.erase(it); pruned = true; } else ++it;
            if (pruned)
                m_.tp_worker().run([&] {
                    for (auto it = r1_.ds.graphs.begin(); it != r1_.ds.graphs.end();)
                        if ((it->first >> 8) != (uint64_t) keys) it = r1_.ds.graphs.erase(it); else ++it;
                });
        }
        auto do_cap = [&](int rank, core::CapturedGraph& gr, std::string& er) -> bool {
            const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
            try {
                const bk::PdlScope pdl(true, true);
                if (!gr.begin(st, er)) return false;
                draft_chain_tp2(rank, steps, keys);
                return gr.end(st, er, core::CapturedGraph::Priority::Captured);
            } catch (const std::exception& e) { er = e.what(); return false; }
        };
        core::CapturedGraph gr0, gr1;
        bool cap0 = false, cap1 = false;
        std::string e0, e1;
        m_.tp_worker().run_pair([&] { cap0 = do_cap(0, gr0, e0); }, [&] { cap1 = do_cap(1, gr1, e1); });
        if ((!cap0 && gr0.status() == cudaErrorMemoryAllocation) || (!cap1 && gr1.status() == cudaErrorMemoryAllocation)) {
            (void) cudaGetLastError();
            m_.tp_worker().run([&] { (void) cudaGetLastError(); r1_.ds.graphs.clear(); r1_.graphs.clear(); });
            ds_.graphs.clear(); graphs_.clear(); graph_lru_.clear(); gr0 = {}; gr1 = {}; e0.clear(); e1.clear();
            m_.tp_worker().run_pair([&] { cap0 = do_cap(0, gr0, e0); }, [&] { cap1 = do_cap(1, gr1, e1); });
        }
        capture_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cap_t0).count();
        if (cap0 && cap1) {
            ds_.graphs.emplace(key, std::move(gr0)); r1_.ds.graphs.emplace(key, std::move(gr1));
            mode = Mode::Replay;
        } else if ((!cap0 && gr0.status() == cudaErrorMemoryAllocation) ||
                   (!cap1 && gr1.status() == cudaErrorMemoryAllocation)) {
            (void) cudaGetLastError(); m_.tp_worker().run([&] { (void) cudaGetLastError(); });
            ds_nocapture_.insert(key); mode = Mode::Direct;
        } else return {model::Status::Error, "mistral5: tensor-mode drafter capture: " + (!cap0 ? e0 : e1)};
    }
    if (steps > 0 && mode == Mode::Direct) window_cold_ = true;

    bool ok0 = false, ok1 = false;
    std::string e0, e1;
    auto run_rank = [&](int rank, std::string& er) -> bool {
        const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
        Drafts& ds = rank == 0 ? ds_ : r1_.ds;
        cudaMemcpyAsync(ds.io, ds_.io_h, (size_t) (kMaxDrafts + 1) * 4, cudaMemcpyHostToDevice, st);
        if (!dv) cudaMemcpyAsync(ds.hin, rank == 0 ? h_last_ : r1_.h_last, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, st);
        if (!m_.tp_gate().arrive(rank)) { er = "tensor-mode drafter gate aborted"; return false; }
        try {
            const bk::PdlScope pdl(true, true);
            if (mode == Mode::Replay) { if (!ds.graphs.at(key).launch(st, er)) { m_.tp_abort_all(); return false; } }
            else draft_chain_tp2(rank, steps, keys);
        } catch (const std::exception& e) { m_.tp_abort_all(); er = e.what(); return false; }
        if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
            m_.tp_abort_all();
            er = std::string("CUDA: ") + cudaGetErrorString(ce);
            return false;
        }
        if (const cudaError_t qe = cudaStreamQuery(st); qe != cudaSuccess && qe != cudaErrorNotReady) {
            m_.tp_abort_all();
            er = std::string("CUDA: ") + cudaGetErrorString(qe);
            return false;
        }
        return true;
    };
    if (steps > 0) m_.tp_worker().run_pair([&] { ok0 = run_rank(0, e0); }, [&] { ok1 = run_rank(1, e1); });
    if (steps > 0 && (!ok0 || !ok1)) {
        m_.tp_recover_or_exit(2000);
        return {model::Status::Error, "mistral5: tensor-mode drafter: " + (!ok0 ? e0 : e1)};
    }
    const int d0 = dv ? 1 : 0;   // the first draft's slot when draft-in-verify made it
    if (steps > 0) {
        cudaMemcpyAsync(ds_.io_h + kMaxDrafts + 1 + d0, ds_.io + kMaxDrafts + 1, (size_t) steps * 4, cudaMemcpyDeviceToHost,
                        stream_);
        cudaMemcpyAsync(ds_.lp_h + (size_t) d0 * bk::kLogprobStride, ds_.lp, (size_t) steps * bk::kLogprobStride * 4,
                        cudaMemcpyDeviceToHost, stream_);
    }
    ds_.pending = n;
    // Overlap main-layer expert table rebuild and copy-stream H2D behind the draft chain.
    if (!m_.tp_experts()->prepare_behind_draft(m_.tp_worker(), err)) {
        ds_.pending = 0;
        m_.tp_recover_or_exit(2000);
        return {model::Status::Error, "mistral5: " + err};
    }
    return {};
}

model::Result Session::draft_end_tp2(int32_t* ids, float* conf, int max_n, int& n) {
    n = 0;
    if (!m_.mtp(0)) return {model::Status::NotImplemented, "mistral5: drafting is off (--spec below 2)"};
    if (ds_.pending == 0) return {};
    bool s0 = false, s1 = false;
    m_.tp_worker().run_pair([&] { s0 = core::window_sync::host_sync(stream_) == cudaSuccess; },
                            [&] { s1 = core::window_sync::host_sync(r1_.stream) == cudaSuccess; });
    if (!s0 || !s1 || m_.tp_timed_out_any()) {
        ds_.pending = 0;
        m_.tp_recover_or_exit(2000);
        return {model::Status::Error, "mistral5: tensor-mode drafter failed"};
    }
    if (std::string err; m_.tp_experts()->failed(err)) { ds_.pending = 0; return {model::Status::Error, "mistral5: tensor-mode drafter: " + err}; }
    n = std::min(ds_.pending, max_n);
    for (int i = 0; i < n; ++i) ids[i] = ds_.io_h[kMaxDrafts + 1 + i], conf[i] = ds_.lp_h[(size_t) i * bk::kLogprobStride];
    ds_.pending = 0;
    return {};
}

model::Result Session::set_low_memory_tp2(bool low, int64_t& expert_slots) {
    std::string e;
    TpExpertStore* ex = m_.tp_experts();
    auto sync2 = [&] { m_.tp_worker().run_pair([&] { cudaStreamSynchronize(stream_); }, [&] { cudaStreamSynchronize(r1_.stream); }); };
    sync2();
    if (!prompt_end(e) || !ex->prompt_begin(stream_, r1_.stream, m_.tp_worker(), e)) return {model::Status::Error, "mistral5: " + e};
    sync2();
    if (low) ex->lend_all(m_.tp_worker());
    else { if (!ex->reclaim(m_.tp_worker(), e, true)) return {model::Status::Error, "mistral5: " + e}; ex->grow(m_.tp_worker()); }
    if (!ex->prompt_begin(stream_, r1_.stream, m_.tp_worker(), e)) return {model::Status::Error, "mistral5: " + e};
    sync2();
    expert_slots = ex->gpu_slots(-1);
    return {};
}

void Session::destroy_tp2() {
    if (stream_) cudaStreamSynchronize(stream_);
    if (m_.tp_worker().active()) {
        m_.tp_worker().run([this] {
            if (r1_.stream) cudaStreamSynchronize(r1_.stream);
            if (backed_ > 0) r1_.pk.trim(0, m_.kv_pool(1));
            for (cudaEvent_t& e : r1_.stage_ev)
                if (e) cudaEventDestroy(e);
            for (cudaEvent_t& e : mtp_io_ev_[1])
                if (e) cudaEventDestroy(e);
            r1_.graphs.clear();
            r1_.ds.graphs.clear();
            r1_.settle_graphs.clear();
            if (r1_.tail_buf) { cudaFree(r1_.tail_buf); r1_.tail_buf = nullptr; }
            for (void* p : r1_.bufs) cudaFree(p);
            r1_.bufs.clear();
        });
    }
    if (backed_ > 0) pk_.trim(0, m_.kv_pool(0));
    for (cudaEvent_t& e : stage_ev_)
        if (e) cudaEventDestroy(e);
    for (cudaEvent_t& e : mtp_io_ev_[0])
        if (e) cudaEventDestroy(e);
    graphs_.clear();
    graph_lru_.clear();
    ds_.graphs.clear();
    settle_graphs_.clear();
    if (tail_buf_) { cudaFree(tail_buf_); tail_buf_ = nullptr; }
    for (void* p : bufs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
}

// A 2-rank transaction with rollback on refusal/failure so both ranks always back identical positions.

void Session::kv_trim_tp2(int64_t positions) {
    positions = std::max<int64_t>(positions, 0);
    cells_valid_ = std::min(cells_valid_, positions);
    if (positions == 0 && tp_prompt_ && tp_prompt_->began()) {
        std::string perr;
        if (!tp_prompt_->end(perr))
            basalt::log::warn("basalt mistral5", "tensor-mode prompt close on trim failed: %s", perr.c_str());
    }
    if (positions >= backed_) return;
    // Synchronize both ranks before either trims, so Rank 1 cannot read shared host-VMM KV while Rank 0 unmaps it.
    m_.tp_worker().run_pair([&] { cudaStreamSynchronize(stream_); },
                            [&] { cudaStreamSynchronize(r1_.stream); });
    const uint64_t had0 = pk_.backing(), had1 = r1_.pk.backing();
    m_.tp_worker().run_pair([&] { pk_.trim(positions, m_.kv_pool(0)); },
                            [&] { r1_.pk.trim(positions, m_.kv_pool(1)); });
    if (positions > 0 && !clear_tail_tags())
        basalt::log::warn("basalt mistral5", "failed to clear host-VMM KV VRAM cache tags on tensor-mode trim");
    backed_ = positions;
    div_win_ = div_ready_ = false, mtp_exact_ = -1;
    if (positions == 0) {
        free_tail_tp2();
        stale_ = false;
        batch_logits_ = nullptr;
    }
    if ((pk_.backing() < had0 || r1_.pk.backing() < had1) && m_.tp_experts()) m_.tp_experts()->rearm_copies();
}


bool Session::ensure_full_logits_tp2(std::string& err) {
    if ((head_full_ && head_exact_) || head_rows_ <= 0) return true;
    const int E = g_.n_embd, r0 = (int) m_.head(0).rows, r1 = (int) m_.head(1).rows, V = g_.n_vocab, T = head_rows_;
    const bool recompute = !head_exact_, hs = r0_logits_ != nullptr;
    if (win_rows_ < T) { err = "tensor-mode logit re-gather after settle"; return false; }
    float* dst = active_logits();
    const int row_off = win_rows_ - T;
    bool ok0 = false, ok1 = false;
    m_.tp_worker().run_pair(
        [&] {
            if (!m_.tp_gate().arrive(0)) return;
            if (recompute) {
                bk::native_quantize_q8_1(tap_ + (size_t) row_off * E, w_.xq, E, T, stream_);
                if (hs) bk::native_mxfp8_mmvq(m_.head(0).w, w_.xq, r0_logits_, E, r0, T, stream_);
                else bk::native_mxfp8_mmvq_strided(m_.head(0).w, w_.xq, dst, E, r0, V, T, stream_);
            }
            bk::tp_wait_logits(m_.tp_dec(0), stream_);
            // striped (r0 == r1, V == 2 r0): row t's stripe b of rank k is at 256 (t r0 / 128 + b) + 128 k in dst
            const size_t sb = 128 * 4;
            if (m_.tp_link() == bk::TpLink::Host && hs)
                cudaMemcpy2DAsync(dst + 128, 2 * sb, r1_logits_dev0_, sb, sb, (size_t) T * r1 / 128,
                                  cudaMemcpyDeviceToDevice, stream_);
            else if (m_.tp_link() == bk::TpLink::Host)
                cudaMemcpy2DAsync(dst + r0, (size_t) V * 4, r1_logits_dev0_, (size_t) r1 * 4,
                                  (size_t) r1 * 4, (size_t) T, cudaMemcpyDeviceToDevice, stream_);
            if (hs)
                cudaMemcpy2DAsync(dst, 2 * sb, r0_logits_, sb, sb, (size_t) T * r0 / 128, cudaMemcpyDeviceToDevice,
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
            float* peer_dst = p2p ? (hs ? dst : dst + r0) : r1_logits_dev1_;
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
