// src/models/deepseek41/dspine2_run.cpp - the DSpine2 drafter at work: rows a window committed, the three stages over a
// block, the shortlist and the tail, and the calls of dspine2.hpp.
#include "models/deepseek41/dspine2_internal.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/deepseek41/kernels.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace basalt::models::deepseek41 {
using namespace dspine2_detail;

namespace {

/// Two equally shaped matrices times one q8_1 input.
void mmvq_pair(const W& a, const W& b, const void* xq, float* ya, float* yb, int in, int out, int cols, cudaStream_t s) {
    if (a.type == kMxfp8 && b.type == kMxfp8) {
        kernels::native_mxfp8_mmvq_pair(a.p, b.p, xq, ya, yb, in, out, cols, s);
        return;
    }
    kernels::native_mmvq(a.type, a.p, xq, ya, in, out, cols, s);
    kernels::native_mmvq(b.type, b.p, xq, yb, in, out, cols, s);
}
/// y = w . q8_1(x).
void mmvq_of(const W& w, const float* x, void* xq, float* y, int in, int out, int cols, cudaStream_t s) {
    kernels::native_quantize_q8_1(x, xq, in, cols, s);
    kernels::native_mmvq(w.type, w.p, xq, y, in, out, cols, s);
}

}  // namespace

void Dspine2Drafter::Impl::after(cudaStream_t from, cudaStream_t to, cudaEvent_t ev) {
    if (cudaEventRecord(ev, from) != cudaSuccess || cudaStreamWaitEvent(to, ev, 0) != cudaSuccess)
        throw std::runtime_error("cannot order two streams");
}

// ---- commit -----------------------------------------------------------------------------------------------------------

void Dspine2Drafter::Impl::commit(const Dspine2StepInput& c) {
    const auto from = static_cast<cudaStream_t>(c.ready_stream);
    if (from) after(from, st, ev_in);
    const size_t w = (size_t) c.window;
    for (int r = std::max(0, c.n_rows - kDspine2Win); r < c.n_rows; r += kCommitRows) {
        const int k = std::min(kCommitRows, c.n_rows - r);
        const float* h = c.d_hl40 + (size_t) r * kN;
        dspine2_aux_norm(c.d_aux + (size_t) r * kAuxLayers * kN, aux_norm, k, kEps, c_norm, st);
        mmvq_of(aux_down, c_norm, xq, c_a, kAuxLayers * kN, kAuxRank, k, st);
        rms_norm_rows(h, l40_norm, k, kN, kEps, c_norm, st);
        mmvq_of(aux_gate, c_norm, xq, c_g, kN, kAuxRank, k, st);
        dspine2_aux_act(c_a, c_g, aux_bias, k, kAuxRank, c_norm, st);
        mmvq_of(aux_up, c_norm, xq, c_up, kAuxRank, kN, k, st);
        dspine2_fuse(h, c_up, k, c_fused, r + k == c.n_rows ? prev + w * kN : nullptr, st);
        for (int l = 0; l < kStages; ++l) {
            const Stage& s = stage[l];
            rms_norm_rows(c_fused, s.swa_in_norm, k, kN, kEps, c_norm, st);
            mmvq_of(s.swa_wkv, c_norm, xq, kvraw, kN, kLatent, k, st);
            dspine2_own_rows(kvraw, s.swa_kv_norm, s.swa_gate, c.pos0 + r, k, kEps, rope,
                             own + (w * kStages + (size_t) l) * kDspine2Ring * kLatent, st);
        }
    }
    if (c.d_idx36) dspine2_union(c.d_idx36, c.d_idx32, unions + w * kDspine2Union, st);
    if (from) after(st, from, ev_in);   // the next window writes these arrays again
}

// ---- the stages -------------------------------------------------------------------------------------------------------

void Dspine2Drafter::Impl::run_entry(int S, int n) {
    dspine2_entry_norms(in.raw0, in.prev, in.valid, e_norm, h_norm, slot_e_norm, slot_h_norm, S, kEps, eh1, eh2, rms_raw, st);
    mmvq_of(eh_proj, eh1, xq, eh, 2 * kN, kN, S, st);
    dspine2_slot0(in.raw0, eh, entry_gate, in.valid, S, n, cur, rms_fused, st);
    const int m = n - 1;
    if (m > 0) {
        mmvq_of(slot_down, eh2, xq, down7, 2 * kN, kMaskSlots * kLatent, S, st);
        dspine2_slot_latents(down7, S, m, lat, st);
        kernels::native_quantize_q8_1(lat, xq, kLatent, S * m, st);
        if (slot_up.type == kMxfp8) {
            kernels::native_mxfp8_mmvq_grouped(slot_up.p, xq, ups, kLatent, kN, m, S, st);
        } else {
            const size_t row = kernels::native_q8_1_bytes(kLatent);
            for (int i = 0; i < S * m; ++i)
                kernels::native_mmvq(slot_up.type, (const uint8_t*) slot_up.p + (size_t) (i % m) * slot_up_bytes,
                                     (const uint8_t*) xq + (size_t) i * row, ups + (size_t) i * kN, kLatent, kN, 1, st);
        }
    }
    dspine2_slots(mask_emb, slot_embed, ups, rms_fused, rms_raw, S, n, cur, x, st);
}

void Dspine2Drafter::Impl::run_moe(int l, int rows) {
    const Stage& s = stage[l];
    const int pairs = rows * kUsed;
    kernels::native_quantize_q8_1(normed, sh_q1, kN, rows, st);
    after(st, br_st, ev_br[0]);
    dspine2_group(ids, rows, kUsed, s.experts, s.expert_stride, groups, st);
    kernels::native_expert_grouped(s.layout, groups.ptr, groups.start, groups.count, groups.dst, groups.tok,
                                   std::min(pairs, meta.experts), pairs, sh_q1, moe_scratch, moe_d, st);
    // the shared expert beside them
    mmvq_pair(s.sh_gate, s.sh_up, sh_q1, sh_g, sh_u, kN, kFF, rows, br_st);
    kernels::swiglu_clamped(sh_g, sh_u, kExpertClamp, sh_h, 1, (int64_t) rows * kFF, (int64_t) rows * kFF, br_st);
    mmvq_of(s.sh_down, sh_h, sh_q2, sh_out, kFF, kN, rows, br_st);
    after(br_st, st, ev_br[1]);
    dspark_moe_combine(moe_d, rw, sh_out, rows, kUsed, kN, ffn_sum, st);
}

void Dspine2Drafter::Impl::run_stage(int l, int S, int n) {
    const Stage& s = stage[l];
    const int rows = S * n;
    HcArgs hc;
    hc.n_embd = kN;
    float *before = coef_f[(l + 1) & 1], *ffn = coef_f[l & 1];
    after(st, br_st, ev_br[0]);
    hc_mixes(x, s.hc_attn_fn, s.hc_attn_scale, s.hc_attn_base, rows, hc, hc_ws, coef_a, br_st);
    if (l == 0) rms_norm_rows(cur, s.attn_norm, rows, kN, kEps, normed, st);
    else hc_pre_rms_norm(x, before, kHcCoef, s.attn_norm, rows, kN, kEps, nullptr, normed, st);
    kernels::native_quantize_q8_1(normed, xq, kN, rows, st);
    after(st, br_st, ev_br[0]);
    kernels::native_mmvq(s.wkv.type, s.wkv.p, xq, kvraw, kN, kLatent, rows, br_st);
    dspine2_block_keys(kvraw, s.kv_norm, in.pos, S, n, kEps, rope, comp_keys, br_st);
    q_path(xq, QPathWeights{s.wq_a.p, s.wq_a.type, s.q_norm, s.wq_b.p, s.wq_b.type, kEps}, rows, in.pos, rope, xq2, qr, q, st);
    after(br_st, st, ev_br[1]);
    for (int t = 0; t < rows; t += kAttnMaxTokens) {
        MqaArgs a;
        a.n_tokens = std::min(kAttnMaxTokens, rows - t);
        a.q = q + (size_t) t * kAttnHeads * kAttnHeadDim;
        a.win_type = a.comp_type = LatentType::F16;
        a.win_cap = slots_cap * kDspine2Win;
        a.win = win_keys + (size_t) l * (size_t) a.win_cap * kLatent;
        a.win_start = in.win_start + t;
        a.win_n = in.win_n + t;
        a.comp = comp_keys;
        a.sel = in.sel + (size_t) t * kDspine2Sel;
        a.n_sel = kDspine2Sel;
        a.comp_limit = in.limit + t;
        a.sinks = s.sinks;
        a.pos = in.pos + t;
        a.rope = rope;
        a.out = attn + (size_t) t * kAttnHeads * kAttnHeadDim;
        sparse_mqa(a, mws, st);
    }
    attn_out(attn, AttnOutWeights{s.wo_a.p, s.wo_a.type, s.wo_b.p, s.wo_b.type}, rows, xq, oa, attn_o, st);
    hc_post(attn_o, x, coef_a, kHcCoef, rows, kN, x2, st);

    after(st, br_st, ev_br[0]);
    hc_mixes(x2, s.hc_ffn_fn, s.hc_ffn_scale, s.hc_ffn_base, rows, hc, hc_ws, ffn, br_st);
    hc_pre_rms_norm(x2, coef_a, kHcCoef, s.ffn_norm, rows, kN, kEps, nullptr, normed, st);
    RouterArgs ra;
    ra.n_expert = meta.experts;
    ra.n_embd = kN;
    ra.k = kUsed;
    ra.weight_scale = kExpertWeightScale;
    router(normed, s.router, s.router_bias, rows, ra, rlogits, ids, rw, st);
    run_moe(l, rows);
    hc_post(ffn_sum, x2, ffn, kHcCoef, rows, kN, x, st);
}

void Dspine2Drafter::Impl::run_stages(int S, int n) {
    const int rows = S * n;
    run_entry(S, n);
    for (int l = 0; l < kStages; ++l) run_stage(l, S, n);
    hc_pre(x, coef_f[(kStages - 1) & 1], kHcCoef, rows, kN, hcout, st);
    rms_norm_rows(hcout, out_norm, rows, kN, kEps, h_base, st);
}

// ---- shortlist and tail -----------------------------------------------------------------------------------------------

void Dspine2Drafter::Impl::run_shortlist(int S, int n) {
    const int rows = S * n, V = src.n_vocab;
    const int type = shortlist.p ? shortlist.type : kBf16;
    const void* head = shortlist.p ? shortlist.p : src.head;
    kernels::native_quantize_q8_1(h_base, xq, kN, rows, st);
    for (int c = 0; c < rows; c += kDspine2ScoreCols) {
        const int cols = std::min(kDspine2ScoreCols, rows - c);
        kernels::native_mmvq(type, head, (const uint8_t*) xq + (size_t) c * kernels::native_q8_1_bytes(kN), logits, kN, V, cols, st);
        dspine2_topk(logits, V, cols, cand + (size_t) c * kDspine2CandCap, topk_ws, st);
    }
}

void Dspine2Drafter::Impl::run_tail(int S, int n) {
    const int rows = S * n;
    const Draws o(in.tok, S, rows);
    if (n > 1) {
        // the half of the tail's gate that needs no token, for every row at once
        rms_norm_rows(h_base, tail_h_norm, rows, kN, kBridgeEps, hn, st);
        kernels::native_quantize_q8_1(hn, xq, kN, rows, st);
        mmvq_pair(gate_h, up_h, xq, gh, uh, kN, kN, rows, st);
    }
    for (int j = 0; j < n; ++j) {
        const float* h = h_base;
        if (j > 0) {
            dspine2_tail_embed(tokens, src.n_vocab, in.tok, j, tail_e_norm, S, kBridgeEps, xq, st);
            mmvq_pair(gate_e, up_e, xq, ge, ue, kN, kN, S, st);
            dspine2_tail_act(gh, uh, n, j, ge, ue, S, xq, st);
            kernels::native_mmvq(tail_down.type, tail_down.p, xq, td, kN, kN, S, st);
            dspine2_tail_state(h_base, n, j, td, meta.tail_scale, S, h_tail, st);
            h = h_tail;
        }
        dspine2_cand_scores(src.head, src.head_type == kQ6k, cand, n, j, h, j > 0 ? 1 : n, 0, S, score, st);
        dspine2_pick(score, cand, n, j, draw, j, S, n, o.tok, o.q_ids, o.q_p, o.conf, st);
    }
    if (cudaMemcpyAsync(h_tok, in.tok, Draws::words((size_t) S, (size_t) rows) * sizeof(int32_t), cudaMemcpyDeviceToHost, st) !=
        cudaSuccess)
        throw std::runtime_error("cannot copy the drafts out");
}

// ---- blocks -----------------------------------------------------------------------------------------------------------

// Captures `body` into `exec` once, then launches the instance; without memory for the graph it runs as it is.
template <class F>
bool Dspine2Drafter::Impl::launch(cudaGraphExec_t& exec, F&& body, std::string& err) {
    if (!exec) {
        cudaGraph_t g = nullptr;
        cudaError_t e = cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed);
        if (e == cudaSuccess) {
            try {
                body();
            } catch (...) {
                if (cudaStreamEndCapture(st, &g) == cudaSuccess && g) cudaGraphDestroy(g);
                throw;
            }
            e = cudaStreamEndCapture(st, &g);
        }
        const bool captured = e == cudaSuccess;
        if (captured) e = cudaGraphInstantiateWithFlags(&exec, g, 0);
        if (g) cudaGraphDestroy(g);
        if (captured && e == cudaErrorMemoryAllocation) {
            (void) cudaGetLastError();
            exec = nullptr;
            body();
            return true;
        }
        if (e != cudaSuccess) {
            err = std::string("graph capture: ") + cudaGetErrorString(e);
            return false;
        }
    }
    if (cudaGraphLaunch(exec, st) == cudaSuccess) return true;
    err = "graph launch failed";
    return false;
}

bool Dspine2Drafter::Impl::start(const DsparkBatchItem* items, const Dspine2DraftContext* ctxs, int S, std::string& err) {
    if (live_slots) cudaStreamSynchronize(st);   // a block nobody took: its inputs are about to change
    live_slots = 0;
    int n = 1;
    for (int s = 0; s < S; ++s) n = std::max(n, std::min(items[s].n_out, meta.block));
    if (S > 1) n = std::max(n, kMinBlock);   // fewer graphs
    Dspine2KeySegs segs;
    for (int s = 0; s < S; ++s) {
        const DsparkBatchItem& it = items[s];
        const Dspine2DraftContext& c = ctxs[s];
        if (it.window < 0 || (size_t) it.window >= win.size() || it.pos < 0 || it.n_out < 1 || !c.win_ring[0] ||
            !c.win_ring[1] || !c.win_ring[2] || !c.glob_kv || c.win_cap < kDspine2Win) {
            err = "a window, position or cache is out of range";
            return false;
        }
        const WindowState& w = win[(size_t) it.window];
        const int64_t start = std::max<int64_t>(0, it.pos - kDspine2Win);
        Dspine2KeySeg& k = segs.s[s];
        for (int l = 0; l < kStages; ++l) k.win[l] = static_cast<const uint8_t*>(c.win_ring[l]);
        k.own = own + (size_t) it.window * kStages * kDspine2Ring * kLatent;
        k.glob = static_cast<const uint8_t*>(c.glob_kv);
        k.ids = it.pos > 0 && w.union_pos == it.pos - 1 ? unions + (size_t) it.window * kDspine2Union : nullptr;
        k.start = start;
        k.limit = std::min(it.pos, c.glob_cap);
        k.n = (int) (it.pos - start);
        k.win_cap = c.win_cap;
        w.own_mask(start, k.n, k.own_mask);
        h_meta[s] = {it.anchor, (int32_t) it.pos, k.n, it.window, it.pos > 0 && w.prev_pos == it.pos - 1 ? 1 : 0};
        if (!src.embedding_row(it.anchor, h_emb + (size_t) s * kN, err)) return false;
        live_drawn[s] = it.draw && it.draw->temperature > 0.0f;
        h_draw[s] = it.draw ? *it.draw : DsparkDrawMeta{};
        if (!live_drawn[s]) h_draw[s].temperature = 0.0f;
        h_draw[s].pos = it.pos;
        live[s] = it;
    }
    live_slots = S;
    live_rows = n;
    Graphs& g = graphs[S][n];
    cudaEventRecord(ev_t[0], st);
    // these hold the sessions' own pointers, so they are no part of a graph
    dspine2_inputs(h_meta_dev, h_emb_dev, prev, S, n, in, st);
    dspine2_win_keys(segs, S, slots_cap, win_keys, st);
    dspine2_glob_keys(segs, S, n, comp_keys, in.sel, st);
    if (cudaMemcpyAsync(draw, h_draw, (size_t) S * sizeof(DsparkDrawMeta), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        err = "cannot copy the draw's settings";
        return false;
    }
    if (!launch(g.stages, [&] { run_stages(S, n); }, err)) return false;
    cudaEventRecord(ev_t[1], st);
    if (!launch(g.shortlist, [&] { run_shortlist(S, n); }, err)) return false;
    cudaEventRecord(ev_t[2], st);
    if (!launch(g.tail, [&] { run_tail(S, n); }, err)) return false;
    cudaEventRecord(ev_t[3], st);
    return true;
}

bool Dspine2Drafter::Impl::finish(DsparkDraft* out, std::string& err) {
    const int S = live_slots, n = live_rows;
    live_slots = 0;
    if (S == 0) {
        err = "no block was started";
        return false;
    }
    if (const cudaError_t e = cudaStreamSynchronize(st); e != cudaSuccess) {
        err = cudaGetErrorString(e);
        return false;
    }
    float ms[3] = {};
    for (int i = 0; i < 3; ++i) cudaEventElapsedTime(&ms[i], ev_t[i], ev_t[i + 1]);
    ++blocks;
    ms_stages += ms[0];
    ms_shortlist += ms[1];
    ms_tail += ms[2];
    const Draws got(h_tok, S, S * n);
    for (int s = 0; s < S; ++s) {
        DsparkDraft& o = out[s];
        o.n = std::min(live[s].n_out, n);
        o.drawn = live_drawn[s];
        o.pos = live[s].pos;
        o.anchor = live[s].anchor;
        for (int j = 0; j < o.n; ++j) {
            const size_t row = (size_t) (s * n + j);
            o.token[j] = got.tok[s * kDspine2Tok + 1 + j];
            o.conf[j] = got.conf[row];
            if (!o.drawn) continue;
            std::memcpy(o.q_ids[j], got.q_ids + row * kDsparkQMax, sizeof(o.q_ids[j]));
            std::memcpy(o.q_p[j], got.q_p + row * kDsparkQMax, sizeof(o.q_p[j]));
        }
    }
    return true;
}

// ---- the calls --------------------------------------------------------------------------------------------------------

Dspine2Drafter::Dspine2Drafter(std::unique_ptr<Impl> i) : p_(std::move(i)) {}
Dspine2Drafter::~Dspine2Drafter() = default;

int Dspine2Drafter::open_window() { return (size_t) p_->opened < p_->win.size() ? p_->opened++ : -1; }

int Dspine2Drafter::feature_slot(int il) const {
    return il == 21 ? 0 : il >= 37 && il <= 39 ? il - 36 : -1;
}
int Dspine2Drafter::feature_floats() const { return kAuxLayers * kN; }
int Dspine2Drafter::max_block_drafts() const { return p_->meta.block; }
int Dspine2Drafter::device() const { return p_->device; }
uint64_t Dspine2Drafter::device_bytes() const { return p_->bytes_taken; }
int Dspine2Drafter::experts() const { return p_->meta.experts; }

bool Dspine2Drafter::commit_rows(const Dspine2StepInput& c, std::string& err) {
    Impl& d = *p_;
    if (c.n_rows <= 0) return true;
    if (c.window < 0 || (size_t) c.window >= d.win.size() || c.pos0 < 0 || !c.d_aux || !c.d_hl40 ||
        !c.d_idx32 != !c.d_idx36) {
        err = "dspine2 commit: bad input";
        return false;
    }
    core::OnDevice g(d.device);
    dspine2_detail::WindowState& w = d.win[(size_t) c.window];
    try {
        d.commit(c);
    } catch (const std::exception& e) {
        w.reset();   // some of its rows may be written
        err = std::string("dspine2 commit: ") + e.what();
        return false;
    }
    w.commit(c.pos0, c.n_rows, c.d_idx36 != nullptr);
    return true;
}

bool Dspine2Drafter::draft_begin(int w, int32_t anchor, int64_t pos, int n_out, const Dspine2DraftContext& ctx,
                                 std::string& err, const DsparkDrawMeta* draw) {
    DsparkBatchItem it;
    it.window = w;
    it.anchor = anchor;
    it.pos = pos;
    it.n_out = n_out;
    it.draw = draw;
    core::OnDevice g(p_->device);
    try {
        if (p_->start(&it, &ctx, 1, err)) return true;
    } catch (const std::exception& e) {
        err = e.what();
    }
    err = "dspine2 draft: " + err;
    return false;
}

bool Dspine2Drafter::draft_end(DsparkDraft& out, std::string& err) {
    core::OnDevice g(p_->device);
    if (p_->live_slots <= 1 && p_->finish(&out, err)) return true;
    err = "dspine2 draft: " + err;
    return false;
}

bool Dspine2Drafter::draft_batch(const DsparkBatchItem* items, const Dspine2DraftContext* ctxs, int count,
                                 DsparkDraft* out, std::string& err) {
    core::OnDevice g(p_->device);
    try {
        for (int i = 0; i < count; i += p_->slots_cap) {
            const int S = std::min(p_->slots_cap, count - i);
            if (!p_->start(items + i, ctxs + i, S, err) || !p_->finish(out + i, err)) {
                err = "dspine2 draft: " + err;
                return false;
            }
        }
    } catch (const std::exception& e) {
        err = std::string("dspine2 draft: ") + e.what();
        return false;
    }
    return true;
}

void Dspine2Drafter::forget_from(int w, int64_t pos) {
    if (w >= 0 && (size_t) w < p_->win.size()) p_->win[(size_t) w].forget_from(pos);
}
void Dspine2Drafter::reset(int w) {
    if (w >= 0 && (size_t) w < p_->win.size()) p_->win[(size_t) w].reset();
}

}  // namespace basalt::models::deepseek41
