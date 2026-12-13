#include "basalt/kernels/fp8_gemm.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/models/qwen4exp/kernels/loop_adaptive.hpp"
#include "basalt/models/qwen4exp/kernels/tp_allreduce.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include <algorithm>
#include <string>

namespace basalt::prefill {
using namespace detail;

// hc_read's weights: the norm weights (FP32) and the inject rows (BF16 [HC][D]), 16-byte aligned for its vector reads
static bool hc_read_ok(const core::WeightRef* wn, const core::WeightRef* wi, const std::string& name, std::string& err) {
    if (wi->kind == core::WeightKind::Bf16InF32 && wi->data != nullptr && wi->ne0 == D && wi->ne1 == HC &&
        ((uintptr_t) wi->data & 15) == 0 && ((uintptr_t) wn->data & 15) == 0)
        return true;
    err = "prefill: " + name + " (with its norm) is not a resident, aligned BF16 tensor of the hc inject shape";
    return false;
}

// a QSA layer's attention half reads only the FP16 rows when its five projections all run int8 (qsa.cpp's dense_proj)
static bool qsa_reads_fp16_only(const core::LayerView& v) {
    std::string e;
    for (const char* n : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "indexer.q_proj.weight", "indexer.k_proj.weight"}) {
        const core::WeightRef* w = need(v, n, e);
        if (w == nullptr || w->i8 == nullptr || w->ne0 != N) return false;
    }
    return true;
}

// The norm or attention epilogue already wrote the int8 plane. Finish every output
// slice before the next hc read reuses those bytes, so the whole chunk must fit.
bool Prefill::Run::Chunk::defer_output(const core::WeightRef* wo) {
    if (!m.tp_sync || !wo->i8 || wo->ne1 != N || wo->ne0 != ZV ||
        !basalt::kernels::tp_sliced_fits(*m.tp_sync, (int) T, (int) N) ||
        basalt::kernels::tp_sliced_count((int) T) < 2) return false;
    sliced_out = wo;
    return true;
}

bool Prefill::Run::Chunk::layer(size_t step) {
    step_i = step;
    cur = &steps[step];
    const int64_t l = cur->layer;
    const bool cache_1x = ss.loop != nullptr && ss.loop->config().cache_1x && m.state_img != nullptr;
    auto state_image = [&](bool capture, int which) -> bool {
        const size_t half = (size_t) (m.state_img_gdn + m.state_img_qsa);
        uint8_t* gdn = m.state_img + (size_t) which * half;
        uint8_t* qsa = gdn + m.state_img_gdn;
        const basalt::model::loop::Config& lc = ss.loop->config();
        std::string e;
        const bool ok = capture
                            ? basalt::kernels::loop_state_capture(ss, g, lc, ss.layer_lo, ss.layer_hi, p0, nullptr, 0, (int) T,
                                                                  m.T, gdn, qsa, m.cs, e)
                            : basalt::kernels::loop_state_restore(ss, g, lc, ss.layer_lo, ss.layer_hi, p0, nullptr, 0, (int) T,
                                                                  m.T, gdn, qsa, m.cs, e);
        if (!ok) err = e;
        return ok;
    };
    if (cache_1x && cur->state_save_pre && !state_image(true, 0)) return false;
    if (cache_1x && cur->state_restore_pre && !state_image(false, 0)) return false;
    bool lr = false;
    for (int target = 0; target < core::kLoopTargets; ++target)
        lr = lr || core::loop_lora(ss.loop, *cur, target) != nullptr;
    core::progress_beat();   // the serve watchdog: a prompt chunk of 8192 tokens is still moving
    if (owner.on_layer && LB == 0 && owner.next_ == nullptr) owner.on_layer(l, g.n_layers, T, p0);
    core::progress_at("reading the prompt (batched): layer", l, p0);   // a stall names layer and chunk
    if (!stage_history(l)) return false;
    const core::LayerView v(*m.wt, l);
    if (l == std::max<int64_t>(LB, 1)) {   // the PLE rows, read from layer 1 on
        if (!ple_land()) return false;
        if (ple_wait != nullptr) {   // their upload ran beside the layers before
            const cudaError_t status = cudaStreamWaitEvent(m.cs, ple_wait);
            if (status != cudaSuccess) {
                err = std::string("prefill: the PLE rows' upload wait failed: ") + cudaGetErrorString(status);
                return false;
            }
            ple_wait = nullptr;
        }
    }
    if (l == 1 && LB == 0 && ple_on) copy_ahead(1);
    // ---- the PLE block at layer 1, token by token (its conv reads the previous tokens' rows)
    if (!ple_layer(l)) return false;
    if (cur->save_anchor && !loop_keep(m.R_anchor)) return false;
    if (!loop_in()) return false;
    for (int half = 0; half < 2; ++half) {
        // ---- the hyper-connection read of this half
        const char* pre = half == 0 ? "hc_attn_" : "hc_ffn_";
        const std::string sn = std::string(pre) + "norm.weight", sd = std::string(pre) + "down.weight",
                          su = std::string(pre) + "up.weight", si = std::string(pre) + "inject.weight";
        const core::WeightRef *wn = need(v, sn.c_str(), err), *wd = need(v, sd.c_str(), err),
                              *wu = need(v, su.c_str(), err), *wi = need(v, si.c_str(), err);
        if (!wn || !wd || !wu || !wi) return false;
        if (!hc_read_ok(wn, wi, si, err)) return false;
        // the matrices are the pack's FP8 rows (hc_fp8), its int8 copies (dense_i8) or BF16 (a BF16 tensor, or its 8-bit
        // copy: hc8), whichever the pack holds
        const bool f8 = wd->fp8_scales != nullptr;
        const bool bf = !f8 && wd->i8 == nullptr;
        if (f8 != (wu->fp8_scales != nullptr) || (!f8 && bf != (wu->i8 == nullptr))) {
            err = "prefill: " + v.name(sd.c_str()) + " and " + v.name(su.c_str()) +
                  " are not both FP8 rows (hc_fp8), both int8 copies (dense_i8) or both BF16";
            return false;
        }
        // the hc read (hc_read): the row scales, this half's injection logits, and the normed rows' int8 (FP8) image for
        // the hc down product (BF16 matrices: their BF16 image)
        if (!normed) {
            if (f8)
                hc_read_f8(m.Rb, nullptr, m.inj, (const float*) wn->data, (const uint16_t*) wi->data, EPS, m.grs,
                           (uint8_t*) m.gemm.i8_plane(), i8::plane_scales(m.gemm.i8_plane(), T, D), T, m.cs);
            else if (bf)
                hc_read(m.Rb, nullptr, m.inj, (const float*) wn->data, (const uint16_t*) wi->data, EPS, m.grs, m.xn16,
                        nullptr, nullptr, T, m.cs);
            else
                hc_read(m.Rb, nullptr, m.inj, (const float*) wn->data, (const uint16_t*) wi->data, EPS, m.grs, nullptr,
                        (int8_t*) m.gemm.i8_plane(), i8::plane_scales(m.gemm.i8_plane(), T, D), T, m.cs);
        }
        normed = false;
        const bool ready = mixed_ready;   // the sliced all-reduce before this half ran its down product and up-mix
        mixed_ready = false;
        if (ready) {
        } else if (f8) {
            basalt::kernels::Fp8A8Gemm fg;
            fg.x = (const uint8_t*) m.gemm.i8_plane();
            fg.x_scales = i8::plane_scales(m.gemm.i8_plane(), T, D);
            fg.w = (const uint8_t*) wd->data;
            fg.w_scales = (const uint16_t*) wd->fp8_scales;
            fg.rows = (int) LR;
            fg.k = (int) D;
            fg.tokens = (int) T;
            basalt::kernels::fp8_a8_gemm_f32(fg, m.lo, m.cs);
        } else if (bf) {
            if (!bf16_proj(m.gemm, wd, m.xn16, m.lo, T, sd, err)) return false;
            gr_silu(m.lo, m.lo16, T, m.cs);
            if (wu->kind != core::WeightKind::Bf16InF32 || !wu->data || wu->ne1 != D || wu->ne0 != LR) {
                err = "prefill: " + su + " is not a resident BF16 tensor of the hc shape";
                return false;
            }
        } else {
            const Gemm::I8Out o{wd->i8, wd->i8_scales, LR, m.lo, 0};
            m.gemm.i8_multi(nullptr, 2, T, D, &o, 1);
        }
        // the attention half reads only the BF16 and FP16 images of the mixed rows; the block drafter's taps of layer
        // l - 1 are this layer's block input, so at their layer the fp32 rows too
        int tap = -1;
        for (size_t k = 0; half == 0 && k < owner.df_layers_.size() && owner.df_taps_ != nullptr; ++k)
            if (owner.df_layers_[k] + 1 == l && (!core::loop_runs(ss.loop, LB, LE) ||
                (step > 0 && steps[step - 1].layer == owner.df_layers_[k] && steps[step - 1].final))) tap = (int) k;
        // the FP32 rows: the taps and the looped adapter's LoRAs, and the BF16 path's FFN half; the int8 path's FFN half
        // reads mixed_h (m.mixed32())
        float* mixed32 = tap < 0 && !lr ? nullptr : m.mixed;
        m.mixed32_ok = mixed32 != nullptr;
        uint16_t* const mixed_bf = half == 0 && core::is_qsa_layer(g, l) && qsa_reads_fp16_only(v) ? nullptr : m.mixed_bf;
        if (ready) {
        } else if (bf)
            up_mix(m.gemm, (const uint16_t*) wu->data, m.lo16, m.gated, (const uint16_t*) m.Rb, m.grs,
                   (const float*) wn->data, mixed32, mixed_bf, m.mixed_h, T, m.cs);
        else if (f8)
            gr_up_mix_f8(m.lo, (uint8_t*) m.gemm.i8_plane(), i8::plane_scales(m.gemm.i8_plane(), T, LR),
                         (const uint8_t*) wu->data, (const uint16_t*) wu->fp8_scales, m.Rb, m.grs, (const float*) wn->data,
                         mixed32, mixed_bf, m.mixed_h, T, m.cs);
        else
            gr_up_mix_q(m.lo, (int8_t*) m.gemm.i8_plane(), i8::plane_scales(m.gemm.i8_plane(), T, LR),
                        (const int8_t*) wu->i8, (const float*) wu->i8_scales, m.Rb, m.grs, (const float*) wn->data,
                        mixed32, mixed_bf, m.mixed_h, T, m.cs);
        if (tap >= 0) {   // the chunk's last rows
            const int64_t nt = owner.dflash2_tap_rows(T);
            basalt::kernels::copy_2d_to_mapped(owner.df_taps_ + (size_t) tap * N, owner.df_ld_,
                                               m.mixed + (size_t) (T - nt) * N, N, nt, m.cs);
        }

        if (half == 0 && !core::is_qsa_layer(g, l)) {
            if (!gdn(v)) return false;
        } else if (half == 0) {
            if (!qsa(v)) return false;
        } else {
            if (!moe(l, v)) return false;
        }
        // ---- the hyper-connection write of this half; fused with the next half's read when nothing else touches R
        // in between (not the stage's last half, not before the PLE block of layer 1, not under a control vector, not
        // where the looped adapter keeps or rewrites R)
        const int64_t nl = half == 0 ? l : step + 1 < steps.size() ? steps[step + 1].layer : LE;
        const bool fuse = nl < LE && !(half == 1 && nl == 1 && ple_on) &&
                           !(half == 1 && basalt::kernels::cvec().covers(l)) && !(half == 1 && cur->materialize);
        // TP=2: each card holds its half of this half's output, an FP32 partial (tp_bo32, or the MoE half's combine
        // still to run, tp_comb); the sum of the two is rounded to BF16 once, the one card's rounding of the product
        const Impl::TpComb tcb = m.tp_comb;
        m.tp_comb = Impl::TpComb{};
        if (m.tp_sync != nullptr) {
            // The sum arrives in row slices, and the write (with the next half's read, and with FP8 hc matrices its
            // down product and up-mix too) runs on each slice as it lands, under the copies of the slices after it.
            // All of it is row by row, so the bits are the unsliced path's.
            const basalt::kernels::TpSync& ts = *m.tp_sync;
            const core::WeightRef *wnn = nullptr, *wdn = nullptr, *win = nullptr, *wun = nullptr;
            bool tail = false;              // the next half's down product and up-mix per slice too
            float* mixed32_n = nullptr;     // the next half's up-mix outputs, as that half picks them
            uint16_t* mixed_bf_n = nullptr;
            if (fuse) {
                const core::LayerView vn(*m.wt, nl);
                const char* pn = half == 0 ? "hc_ffn_" : "hc_attn_";
                const std::string nn = std::string(pn) + "norm.weight", nd = std::string(pn) + "down.weight",
                                  ni = std::string(pn) + "inject.weight", nu = std::string(pn) + "up.weight";
                wnn = need(vn, nn.c_str(), err);
                wdn = need(vn, nd.c_str(), err);
                win = need(vn, ni.c_str(), err);
                wun = need(vn, nu.c_str(), err);
                if (!wnn || !wdn || !win || !wun || !hc_read_ok(wnn, win, ni, err)) return false;
                // nothing runs between this half and the next one's down product: the next half of this layer, or
                // the next layer past its PLE stops (the layer head reads the PLE rows at layer max(LB, 1))
                tail = wdn->fp8_scales != nullptr && wun->fp8_scales != nullptr &&
                       (half == 0 || (nl > 1 && nl != std::max<int64_t>(LB, 1)));
                if (tail) {
                    const int next_half = half == 0 ? 1 : 0;
                    bool tapped = false;
                    for (size_t k = 0; next_half == 0 && k < owner.df_layers_.size() && owner.df_taps_ != nullptr; ++k)
                        if (owner.df_layers_[k] + 1 == nl) tapped = true;
                    mixed32_n = tapped ? m.mixed : nullptr;
                    mixed_bf_n = next_half == 0 && core::is_qsa_layer(g, nl) && qsa_reads_fp16_only(vn) ? nullptr : m.mixed_bf;
                }
            }
            uint8_t* const plane = (uint8_t*) m.gemm.i8_plane();
            float* const xs = i8::plane_scales(plane, T, D);
            float* const ls = i8::plane_scales(plane, T, LR);
            const int64_t cap = ts.sl_elems / N;   // rows per pass
            for (int64_t a = 0; a < T; a += cap) {
                const int rows = (int) std::min<int64_t>(cap, T - a);
                // Each output slice can start its peer copy as the next slice is computed.
                const auto produce = [&](int r0, int nr) {
                    const int64_t r = a + r0;
                    if (sliced_out) {
                        const i8::Segment seg{sliced_out->i8, N, m.tp_bo32 + r * N, N, (const float*) sliced_out->i8_scales};
                        i8::gemm_segmented(&seg, 1, ZV, plane + r * ZV, nr, i8::Epilogue::Store, m.cs,
                                           nullptr, 0, i8::plane_scales(plane, T, ZV) + r);
                        return;
                    }
                    tp_moe_combine32(tcb.Dm, tcb.Dm16, m.slot_dev + r * tcb.k, m.w + r * tcb.k, m.sg + r,
                                     m.tp_bo32 + r * N, nr, tcb.k, m.cs);
                };
                const basalt::kernels::TpSliced p = basalt::kernels::tp_sliced_begin(
                    m.tp_bo32 + a * N, m.bo + a * N, rows, (int) N, ts, m.cs,
                    (sliced_out || tcb.k > 0) ? std::function<void(int, int)>(produce) : std::function<void(int, int)>());
                for (int s = 0; s < p.slices; ++s) {
                    int r0 = 0, nr = 0;
                    basalt::kernels::tp_sliced_rows(p, s, r0, nr);
                    const int64_t r = a + r0;
                    const uint16_t* sum = basalt::kernels::tp_sliced_slice(p, s, ts, m.cs);
                    if (!fuse) {
                        gr_write(m.Rb + r * D, sum, m.inj + r * HC, nr, m.cs);
                        continue;
                    }
                    if (wdn->fp8_scales != nullptr)
                        hc_read_f8(m.Rb + r * D, sum, m.inj + r * HC, (const float*) wnn->data, (const uint16_t*) win->data,
                                   EPS, m.grs + r * HC, plane + r * D, xs + r, nr, m.cs);
                    else if (wdn->i8 == nullptr)
                        hc_read(m.Rb + r * D, sum, m.inj + r * HC, (const float*) wnn->data, (const uint16_t*) win->data,
                                EPS, m.grs + r * HC, m.xn16 + r * D, nullptr, nullptr, nr, m.cs);
                    else
                        hc_read(m.Rb + r * D, sum, m.inj + r * HC, (const float*) wnn->data, (const uint16_t*) win->data,
                                EPS, m.grs + r * HC, nullptr, (int8_t*) plane + r * D, xs + r, nr, m.cs);
                    if (!tail) continue;
                    // the next half's hc down product and up-mix over the slice's rows (the plane's rows at their
                    // places in a T-row plane: each slice's rows are read before the next slice writes any)
                    basalt::kernels::Fp8A8Gemm fg;
                    fg.x = plane + r * D;
                    fg.x_scales = xs + r;
                    fg.w = (const uint8_t*) wdn->data;
                    fg.w_scales = (const uint16_t*) wdn->fp8_scales;
                    fg.rows = (int) LR;
                    fg.k = (int) D;
                    fg.tokens = nr;
                    basalt::kernels::fp8_a8_gemm_f32(fg, m.lo + r * LR, m.cs);
                    gr_up_mix_f8(m.lo + r * LR, plane + r * LR, ls + r, (const uint8_t*) wun->data,
                                 (const uint16_t*) wun->fp8_scales, m.Rb + r * D, m.grs + r * HC, (const float*) wnn->data,
                                 mixed32_n ? mixed32_n + r * N : nullptr, mixed_bf_n ? mixed_bf_n + r * N : nullptr,
                                 m.mixed_h + r * N, nr, m.cs);
                }
                basalt::kernels::tp_sliced_end(p, ts, m.cs);
            }
            sliced_out = nullptr;
            normed = fuse;
            mixed_ready = tail;
            m.comb = HcCombine{};
            if (half == 1 && basalt::kernels::cvec().covers(l)) {   // --control-vector-scaled, over the FP32 rows
                r_widen(m.Rb, T * D, m.cs);
                basalt::kernels::cvec_apply(m.R, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
                r_narrow(m.Rb, T * D, m.cs);
            }
            continue;
        }
        if (fuse) {
            const core::LayerView vn(*m.wt, nl);
            const char* pn = half == 0 ? "hc_ffn_" : "hc_attn_";
            const std::string nn = std::string(pn) + "norm.weight", nd = std::string(pn) + "down.weight",
                              ni = std::string(pn) + "inject.weight";
            const core::WeightRef *wnn = need(vn, nn.c_str(), err), *wdn = need(vn, nd.c_str(), err),
                                  *win = need(vn, ni.c_str(), err);
            if (!wnn || !wdn || !win || !hc_read_ok(wnn, win, ni, err)) return false;
            if (wdn->fp8_scales != nullptr)
                hc_read_f8(m.Rb, m.bo, m.inj, (const float*) wnn->data, (const uint16_t*) win->data, EPS, m.grs,
                           (uint8_t*) m.gemm.i8_plane(), i8::plane_scales(m.gemm.i8_plane(), T, D), T, m.cs,
                           m.comb.Dm != nullptr ? &m.comb : nullptr);
            else if (wdn->i8 == nullptr)   // BF16 matrices: the BF16 image of the normed rows
                hc_read(m.Rb, m.bo, m.inj, (const float*) wnn->data, (const uint16_t*) win->data, EPS, m.grs, m.xn16,
                        nullptr, nullptr, T, m.cs, m.comb.Dm != nullptr ? &m.comb : nullptr);
            else
                hc_read(m.Rb, m.bo, m.inj, (const float*) wnn->data, (const uint16_t*) win->data, EPS, m.grs, nullptr,
                        (int8_t*) m.gemm.i8_plane(), i8::plane_scales(m.gemm.i8_plane(), T, D), T, m.cs,
                        m.comb.Dm != nullptr ? &m.comb : nullptr);
            normed = true;
        } else {
            if (m.comb.Dm != nullptr)
                moe_combine16(m.comb.Dm, m.comb.slot, m.comb.w, m.comb.shared, m.comb.sg, m.bo, T, m.comb.k, m.cs);
            gr_write(m.Rb, m.bo, m.inj, T, m.cs);
        }
        m.comb = HcCombine{};
        if (half == 1 && basalt::kernels::cvec().covers(l)) {   // --control-vector-scaled, over the FP32 rows
            r_widen(m.Rb, T * D, m.cs);
            basalt::kernels::cvec_apply(m.R, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
            r_narrow(m.Rb, T * D, m.cs);
        }
        if (half == 1 && cur->save_mprev && !loop_keep(m.R_mprev)) return false;
        if (half == 1 && cur->gate_save_p0) {
            basalt::kernels::loop_gate_syndrome(m.R, m.gate_syn, (int) T, (int) N, (int) HC, m.cs);
        }
        if (half == 1 && cur->gate_save_p1) {
            basalt::kernels::loop_gate_syndrome(m.R, m.gate_syn + T, (int) T, (int) N, (int) HC, m.cs);
        }
        if (half == 1 && cur->gate_select && ss.loop != nullptr) {
            const basalt::model::loop::Config& lc = ss.loop->config();
            r_widen(m.Rb, T * D, m.cs);
            basalt::kernels::loop_gate_select(m.R, m.gate_r0, m.gate_r1, m.gate_syn, lc.tau_p1, lc.tau_p2, (int) T,
                                              (int) D, lc.passes, m.cs);
            r_narrow(m.Rb, T * D, m.cs);
        }
    }
    if (cache_1x && cur->state_save_post && !state_image(true, 1)) return false;
    if (cache_1x && cur->state_restore_post && !state_image(false, 1)) return false;
    // the block drafter's tap of the last layer: the chunk's final hc read over its last rows (the mix entering the
    // final norm), what the drafter's context rows hold at their positions
    // (the model's last layer, not this stage's: a prompt split's first stage ends at LE < n_layers, #2082)
    if (owner.df_taps_ != nullptr)
        for (size_t k = 0; k < owner.df_layers_.size(); ++k)
            if ((int) k == last_layer_tap_slot(l, g.n_layers, owner.df_layers_)) {
                const int64_t nt = owner.dflash2_tap_rows(T);
                const core::WeightRef *hn = m.wt->find("output_hc_norm.weight"), *hd = m.wt->find("output_hc_down.weight"),
                                      *hu = m.wt->find("output_hc_up.weight");
                if (nt > 0 && hn && hd && hu) {
                    const int64_t off = (T - nt) * D;
                    uint16_t* rb = m.Rb + off;
                    const bool f8 = hd->fp8_scales != nullptr;
                    const bool bf = !f8 && hd->i8 == nullptr;
                    // a pack with int8 or FP8 layer hc but BF16 output_hc has no bf16 scratch (g.hc_bf16 is false)
                    if (bf && !output_hc_bf16_scratch(m.xn16, m.lo16, m.gated)) {
                        err = "prefill: the drafter's last-layer tap needs the BF16 hc scratch, which a pack with int8 or FP8 hc matrices and BF16 output_hc does not have";
                        return false;
                    }
                    // output_hc has no inject matrix; pass m.mixed_bf as a valid device dummy for w_inj (m.inj is dead)
                    if (f8)
                        hc_read_f8(rb, nullptr, m.inj, (const float*) hn->data, m.mixed_bf, EPS, m.grs,
                                   (uint8_t*) m.gemm.i8_plane(), i8::plane_scales(m.gemm.i8_plane(), nt, D), nt, m.cs);
                    else if (bf)
                        hc_read(rb, nullptr, m.inj, (const float*) hn->data, m.mixed_bf, EPS, m.grs, m.xn16,
                                nullptr, nullptr, nt, m.cs);
                    else
                        hc_read(rb, nullptr, m.inj, (const float*) hn->data, m.mixed_bf, EPS, m.grs, nullptr,
                                (int8_t*) m.gemm.i8_plane(), i8::plane_scales(m.gemm.i8_plane(), nt, D), nt, m.cs);
                    bool down_ok = true;
                    if (f8) {
                        basalt::kernels::Fp8A8Gemm fg;
                        fg.x = (const uint8_t*) m.gemm.i8_plane();
                        fg.x_scales = i8::plane_scales(m.gemm.i8_plane(), nt, D);
                        fg.w = (const uint8_t*) hd->data;
                        fg.w_scales = (const uint16_t*) hd->fp8_scales;
                        fg.rows = (int) LR;
                        fg.k = (int) D;
                        fg.tokens = (int) nt;
                        basalt::kernels::fp8_a8_gemm_f32(fg, m.lo, m.cs);
                    } else if (bf) {
                        down_ok = bf16_proj(m.gemm, hd, m.xn16, m.lo, nt, "output_hc_down.weight", err);
                        if (down_ok) gr_silu(m.lo, m.lo16, nt, m.cs);
                    } else {
                        const Gemm::I8Out o{hd->i8, hd->i8_scales, LR, m.lo, 0};
                        m.gemm.i8_multi(nullptr, 2, nt, D, &o, 1);
                    }
                    if (down_ok) {
                        float* mx = m.mixed + (T - nt) * N;
                        if (bf)
                            up_mix(m.gemm, (const uint16_t*) hu->data, m.lo16, m.gated, (const uint16_t*) rb, m.grs,
                                   (const float*) hn->data, mx, m.mixed_bf + (T - nt) * N, m.mixed_h + (T - nt) * N, nt, m.cs);
                        else if (f8)
                            gr_up_mix_f8(m.lo, (uint8_t*) m.gemm.i8_plane(), i8::plane_scales(m.gemm.i8_plane(), nt, LR),
                                         (const uint8_t*) hu->data, (const uint16_t*) hu->fp8_scales, rb, m.grs,
                                         (const float*) hn->data, mx, m.mixed_bf + (T - nt) * N, m.mixed_h + (T - nt) * N, nt, m.cs);
                        else
                            gr_up_mix_q(m.lo, (int8_t*) m.gemm.i8_plane(), i8::plane_scales(m.gemm.i8_plane(), nt, LR),
                                        (const int8_t*) hu->i8, (const float*) hu->i8_scales, rb, m.grs,
                                        (const float*) hn->data, mx, m.mixed_bf + (T - nt) * N, m.mixed_h + (T - nt) * N, nt, m.cs);
                        basalt::kernels::copy_2d_to_mapped(owner.df_taps_ + (size_t) k * N, owner.df_ld_, mx, N, nt, m.cs);
                    }
                }
                break;
            }
    return true;
}

}  // namespace basalt::prefill
