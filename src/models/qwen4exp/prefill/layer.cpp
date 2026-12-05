#include "basalt/kernels/fp8_gemm.hpp"
#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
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

// a QSA layer's attention half reads only the FP16 rows when its five projections all run int8 (qsa.cpp's i8_proj)
static bool qsa_reads_fp16_only(const core::LayerView& v) {
    std::string e;
    for (const char* n : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "indexer.q_proj.weight", "indexer.k_proj.weight"}) {
        const core::WeightRef* w = need(v, n, e);
        if (w == nullptr || w->i8 == nullptr || w->ne0 != N) return false;
    }
    return true;
}

bool Prefill::Run::Chunk::layer(size_t sidx) {
    const basalt::kernels::LoopStep& stp = loop_plan[sidx];
    const int64_t l = stp.layer;
    const int pass = stp.pass;
    core::progress_beat();   // the serve watchdog: a prompt chunk of 8192 tokens is still moving
    if (owner.on_layer && LB == 0 && owner.next_ == nullptr) owner.on_layer((int64_t) sidx, (int64_t) loop_plan.size(), T, p0);
    core::progress_at("reading the prompt (batched): layer", l, p0);   // a stall names layer and chunk
    const core::LayerView v(*m.wt, l);
    if (pass == 0 && l == std::max<int64_t>(LB, 1)) {   // the PLE rows, read from layer 1 on
        if (!ple_land()) return false;
        if (ple_wait != nullptr) {   // their upload ran beside the layers before
            if (cudaStreamWaitEvent(m.cs, ple_wait) != cudaSuccess) {
                err = "prefill: the PLE rows' upload wait failed";
                return false;
            }
            ple_wait = nullptr;
        }
    }
    if (pass == 0 && l == 1 && LB == 0 && ple_on) copy_ahead(1);
    // ---- the PLE block at layer 1 (pass 0 only), token by token (its conv reads the previous tokens' rows)
    if (pass == 0 && !ple_layer(l)) return false;
    if (stp.save_anchor_before || stp.run_workspace_entry || stp.run_cross_pass_mixer) {
        r_widen(m.Rb, T * D, m.cs);
        if (stp.save_anchor_before) {
            cudaMemcpyAsync(m.R_anchor, m.R, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToDevice, m.cs);
        }
        if (stp.run_workspace_entry) {
            basalt::kernels::loop_workspace_entry(m.R_anchor, m.R_mprev, m.R, pass - 1, (int) T, m.cs);
            normed = false;
        }
        if (stp.run_cross_pass_mixer) {
            basalt::kernels::loop_cross_pass_mixer(m.R, m.R_mprev, m.R, pass - 1, stp.core_step, (int) T, m.cs);
            normed = false;
        }
        r_narrow(m.Rb, T * D, m.cs);
    }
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
        if (f8) {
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
        // l - 1 are this layer's block input, so at their layer (or with a loop adapter) the fp32 rows too
        int tap = -1;
        const auto& la = basalt::kernels::loop_adapter();
        const bool tap_ok = !loop_on ||
                            ((l - 1 >= la.core_start && l - 1 < la.core_end - 1) ? (pass == la.num_passes - 1) : (pass == 0));
        for (size_t k = 0; half == 0 && tap_ok && k < owner.df_layers_.size() && owner.df_taps_ != nullptr; ++k)
            if (owner.df_layers_[k] + 1 == l) tap = (int) k;
        // the FP32 rows: the taps, the loop adapter's LoRA inputs, and the BF16 path's FFN half
        float* mixed32 = (tap >= 0 || loop_on) ? m.mixed : nullptr;
        m.mixed32_ok = mixed32 != nullptr;
        uint16_t* const mixed_bf = half == 0 && core::is_qsa_layer(g, l) && qsa_reads_fp16_only(v) ? nullptr : m.mixed_bf;
        if (bf)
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
            cudaMemcpy2DAsync(owner.df_taps_ + (size_t) tap * N, (size_t) owner.df_ld_ * sizeof(float),
                              m.mixed + (size_t) (T - nt) * N, (size_t) N * sizeof(float), (size_t) N * sizeof(float),
                              (size_t) nt, cudaMemcpyDeviceToDevice, m.cs);
        }

        if (half == 0 && !core::is_qsa_layer(g, l)) {
            if (!gdn(stp, v)) return false;
        } else if (half == 0) {
            if (!qsa(stp, v)) return false;
        } else {
            if (!moe(stp, v)) return false;
        }
        // ---- the hyper-connection write of this half; fused with the next half's read when nothing else touches R
        // in between (not the stage's last half, not before the PLE block of layer 1, not under a control vector,
        // not when loop materializes R)
        const bool has_next_step = sidx + 1 < loop_plan.size();
        const int64_t nl = half == 0 ? l : (has_next_step ? loop_plan[sidx + 1].layer : LE);
        const bool next_ple = half == 1 && has_next_step && loop_plan[sidx + 1].pass == 0 && nl == 1 && ple_on;
        const bool fuse = (half == 0 || has_next_step) && !next_ple &&
                          !(half == 1 && basalt::kernels::cvec().covers(l)) &&
                          !(half == 1 && stp.materialize_after);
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
        const bool do_cvec = half == 1 && basalt::kernels::cvec().covers(l);
        const bool do_loop_save = half == 1 && loop_on && (stp.save_anchor_after || stp.save_mprev_after);
        if (do_cvec || do_loop_save) {
            r_widen(m.Rb, T * D, m.cs);
            if (do_cvec) basalt::kernels::cvec_apply(m.R, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
            if (do_loop_save) {
                if (stp.save_anchor_after) {
                    cudaMemcpyAsync(m.R_anchor, m.R, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToDevice, m.cs);
                }
                if (stp.save_mprev_after) {
                    if (pass == 0 && basalt::kernels::loop_adapter().cd_omega != 0.0f) {
                        cudaMemcpyAsync(m.R_m0, m.R, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToDevice, m.cs);
                    }
                    if (pass == basalt::kernels::loop_adapter().num_passes - 1 &&
                        basalt::kernels::loop_adapter().cd_omega != 0.0f) {
                        basalt::kernels::loop_cd_hidden(m.R, m.R_m0, m.R, basalt::kernels::loop_adapter().cd_omega,
                                                        (int) T, m.cs);
                    }
                    cudaMemcpyAsync(m.R_mprev, m.R, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToDevice, m.cs);
                }
            }
            r_narrow(m.Rb, T * D, m.cs);
        }
    }
    return true;
}

}  // namespace basalt::prefill
