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

// a QSA layer's attention half reads only the FP16 rows when its five projections all run int8 (qsa.cpp's dense_proj)
static bool qsa_reads_fp16_only(const core::LayerView& v) {
    std::string e;
    for (const char* n : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "indexer.q_proj.weight", "indexer.k_proj.weight"}) {
        const core::WeightRef* w = need(v, n, e);
        if (w == nullptr || w->i8 == nullptr || w->ne0 != N) return false;
    }
    return true;
}

namespace detail {

bool run_output_hc_tap(const OutputHcTapArgs& a, std::string& err) {
    if (a.nt <= 0 || !a.hn || !a.hd || !a.hu) return true;
    if (!a.gemm || !a.rb || !a.grs || !a.mixed) {
        err = "prefill: output_hc tap has null scratch buffers";
        return false;
    }
    if (!a.hn->data || ((uintptr_t) a.hn->data & 15) != 0) {
        err = "prefill: output_hc_norm.weight is not a resident, aligned FP32 tensor";
        return false;
    }
    const bool f8 = a.hd->fp8_scales != nullptr;
    const bool bf = !f8 && a.hd->i8 == nullptr;
    if (f8 != (a.hu->fp8_scales != nullptr) || (!f8 && bf != (a.hu->i8 == nullptr))) {
        err = "prefill: output_hc_down.weight and output_hc_up.weight are not both FP8 rows (hc_fp8), both int8 copies "
              "(dense_i8) or both BF16";
        return false;
    }
    if (bf) {
        if (a.hu->kind != core::WeightKind::Bf16InF32 || !a.hu->data || a.hu->ne1 != D || a.hu->ne0 != LR) {
            err = "prefill: output_hc_up.weight is not a resident BF16 tensor of the hc shape";
            return false;
        }
        if (a.xn16 != nullptr && a.lo16 != nullptr && a.gated != nullptr && a.lo != nullptr) {
            hc_read(a.rb, nullptr, nullptr, (const float*) a.hn->data, nullptr, EPS, a.grs, a.xn16, nullptr, nullptr,
                    a.nt, a.stream);
            if (!bf16_proj(*a.gemm, a.hd, a.xn16, a.lo, a.nt, "output_hc_down.weight", err)) return false;
            gr_silu(a.lo, a.lo16, a.nt, a.stream);
            up_mix(*a.gemm, (const uint16_t*) a.hu->data, a.lo16, a.gated, (const uint16_t*) a.rb, a.grs,
                   (const float*) a.hn->data, a.mixed, a.mixed_bf, a.mixed_h, a.nt, a.stream);
        } else {
            // dense_i8 packs without hc_fp8 set g.hc_bf16 = false (so m.xn16/m.lo16/m.gated are null) while keeping
            // output_hc_{down,up} as BF16/hc8: carve temporary buffers from the idle scratch region.
            if (a.region == nullptr || a.region_bytes == 0) {
                err = "prefill: output_hc tap has no scratch region for BF16 matrices";
                return false;
            }
            auto bf_need = [](int64_t rows) -> uint64_t {
                Alloc sc;
                sc.count_only = true;
                bool ok = true;
                sc.take<float>((size_t) rows * LR, ok);
                sc.take<uint16_t>((size_t) rows * LR, ok);
                sc.take<float>((size_t) rows * D, ok);   // xn16 (2 B/elem) then gated (4 B/elem)
                return sc.used;
            };
            int64_t step = a.nt;
            if (bf_need(step) > a.region_bytes) {
                int64_t lo = 1, hi = a.nt - 1;
                step = 0;
                while (lo <= hi) {
                    const int64_t mid = lo + (hi - lo) / 2;
                    if (bf_need(mid) <= a.region_bytes) {
                        step = mid;
                        lo = mid + 1;
                    } else {
                        hi = mid - 1;
                    }
                }
                if (step <= 0) {
                    err = "prefill: output_hc tap scratch does not fit the region";
                    return false;
                }
            }
            for (int64_t r0 = 0; r0 < a.nt; r0 += step) {
                const int64_t nr = std::min(step, a.nt - r0);
                Alloc sc;
                sc.base = a.region;
                sc.cap = a.region_bytes;
                bool ok = true;
                float* lo_b = sc.take<float>((size_t) nr * LR, ok);
                uint16_t* lo16_b = sc.take<uint16_t>((size_t) nr * LR, ok);
                float* work_b = sc.take<float>((size_t) nr * D, ok);
                if (!ok) {
                    err = "prefill: output_hc tap scratch does not fit the region";
                    return false;
                }
                uint16_t* xn16_b = reinterpret_cast<uint16_t*>(work_b);
                uint16_t* rb_r = a.rb + r0 * D;
                hc_read(rb_r, nullptr, nullptr, (const float*) a.hn->data, nullptr, EPS, a.grs, xn16_b, nullptr, nullptr,
                        nr, a.stream);
                if (!bf16_proj(*a.gemm, a.hd, xn16_b, lo_b, nr, "output_hc_down.weight", err)) return false;
                gr_silu(lo_b, lo16_b, nr, a.stream);
                up_mix(*a.gemm, (const uint16_t*) a.hu->data, lo16_b, work_b, (const uint16_t*) rb_r, a.grs,
                       (const float*) a.hn->data, a.mixed + r0 * N, a.mixed_bf ? a.mixed_bf + r0 * N : nullptr,
                       a.mixed_h ? a.mixed_h + r0 * N : nullptr, nr, a.stream);
            }
        }
    } else if (!a.lo) {
        err = "prefill: output_hc tap has null bottleneck buffer";
        return false;
    } else if (f8) {
        hc_read_f8(a.rb, nullptr, nullptr, (const float*) a.hn->data, nullptr, EPS, a.grs,
                   (uint8_t*) a.gemm->i8_plane(), i8::plane_scales(a.gemm->i8_plane(), a.nt, D), a.nt, a.stream);
        basalt::kernels::Fp8A8Gemm fg;
        fg.x = (const uint8_t*) a.gemm->i8_plane();
        fg.x_scales = i8::plane_scales(a.gemm->i8_plane(), a.nt, D);
        fg.w = (const uint8_t*) a.hd->data;
        fg.w_scales = (const uint16_t*) a.hd->fp8_scales;
        fg.rows = (int) LR;
        fg.k = (int) D;
        fg.tokens = (int) a.nt;
        basalt::kernels::fp8_a8_gemm_f32(fg, a.lo, a.stream);
        gr_up_mix_f8(a.lo, (uint8_t*) a.gemm->i8_plane(), i8::plane_scales(a.gemm->i8_plane(), a.nt, LR),
                     (const uint8_t*) a.hu->data, (const uint16_t*) a.hu->fp8_scales, a.rb, a.grs,
                     (const float*) a.hn->data, a.mixed, a.mixed_bf, a.mixed_h, a.nt, a.stream);
    } else {
        hc_read(a.rb, nullptr, nullptr, (const float*) a.hn->data, nullptr, EPS, a.grs, nullptr,
                (int8_t*) a.gemm->i8_plane(), i8::plane_scales(a.gemm->i8_plane(), a.nt, D), a.nt, a.stream);
        const Gemm::I8Out o{a.hd->i8, a.hd->i8_scales, LR, a.lo, 0};
        a.gemm->i8_multi(nullptr, 2, a.nt, D, &o, 1);
        gr_up_mix_q(a.lo, (int8_t*) a.gemm->i8_plane(), i8::plane_scales(a.gemm->i8_plane(), a.nt, LR),
                    (const int8_t*) a.hu->i8, (const float*) a.hu->i8_scales, a.rb, a.grs,
                    (const float*) a.hn->data, a.mixed, a.mixed_bf, a.mixed_h, a.nt, a.stream);
    }
    if (a.df_tap_col != nullptr) {
        if (cudaMemcpy2DAsync(a.df_tap_col, (size_t) a.df_ld * sizeof(float), a.mixed,
                              (size_t) N * sizeof(float), (size_t) N * sizeof(float), (size_t) a.nt,
                              cudaMemcpyDeviceToDevice, (cudaStream_t) a.stream) != cudaSuccess) {
            err = "prefill: output_hc tap copy failed";
            return false;
        }
    }
    return true;
}

}  // namespace detail

bool Prefill::Run::Chunk::layer(int64_t l) {
    core::progress_beat();   // the serve watchdog: a prompt chunk of 8192 tokens is still moving
    if (owner.on_layer && LB == 0 && owner.next_ == nullptr) owner.on_layer(l, g.n_layers, T, p0);
    core::progress_at("reading the prompt (batched): layer", l, p0);   // a stall names layer and chunk
    const core::LayerView v(*m.wt, l);
    if (l == std::max<int64_t>(LB, 1)) {   // the PLE rows, read from layer 1 on
        if (!ple_land()) return false;
        if (ple_wait != nullptr) {   // their upload ran beside the layers before
            if (cudaStreamWaitEvent(m.cs, ple_wait) != cudaSuccess) {
                err = "prefill: the PLE rows' upload wait failed";
                return false;
            }
            ple_wait = nullptr;
        }
    }
    if (l == 1 && LB == 0 && ple_on) copy_ahead(1);
    // ---- the PLE block at layer 1, token by token (its conv reads the previous tokens' rows)
    if (!ple_layer(l)) return false;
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
        // l - 1 are this layer's block input, so at their layer the fp32 rows too
        int tap = -1;
        for (size_t k = 0; half == 0 && k < owner.df_layers_.size() && owner.df_taps_ != nullptr; ++k)
            if (owner.df_layers_[k] + 1 == l) tap = (int) k;
        // the FP32 rows: the taps, and the BF16 path's FFN half; the int8 path's FFN half reads mixed_h (m.mixed32())
        float* mixed32 = tap < 0 ? nullptr : m.mixed;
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
            if (!gdn(v)) return false;
        } else if (half == 0) {
            if (!qsa(v)) return false;
        } else {
            if (!moe(l, v)) return false;
        }
        // ---- the hyper-connection write of this half; fused with the next half's read when nothing else touches R
        // in between (not the stage's last half, not before the PLE block of layer 1, not under a control vector)
        const int64_t nl = half == 0 ? l : l + 1;
        const bool fuse = nl < LE && !(half == 1 && nl == 1 && ple_on) &&
                          !(half == 1 && basalt::kernels::cvec().covers(l));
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
    }
    // the block drafter's tap of the last layer: the chunk's final hc read over its last rows (the mix entering the
    // final norm), what the drafter's context rows hold at their positions
    if (owner.df_taps_ != nullptr) {
        const int k = last_layer_tap_slot(l, g.n_layers, owner.df_layers_);
        if (k >= 0) {
            const int64_t nt = owner.dflash2_tap_rows(T);
            if (nt > 0) {
                OutputHcTapArgs a;
                a.gemm = &m.gemm;
                a.hn = m.wt->find("output_hc_norm.weight");
                a.hd = m.wt->find("output_hc_down.weight");
                a.hu = m.wt->find("output_hc_up.weight");
                a.rb = m.Rb + (T - nt) * D;
                a.grs = m.grs;
                a.lo = m.lo;
                a.xn16 = m.xn16;
                a.lo16 = m.lo16;
                a.gated = m.gated;
                a.region = m.region;
                a.region_bytes = m.region_bytes;
                a.mixed = m.mixed + (T - nt) * N;
                a.mixed_bf = m.mixed_bf + (T - nt) * N;
                a.mixed_h = m.mixed_h + (T - nt) * N;
                a.df_tap_col = owner.df_taps_ + (size_t) k * N;
                a.df_ld = owner.df_ld_;
                a.nt = nt;
                a.stream = m.cs;
                if (!run_output_hc_tap(a, err)) return false;
            }
        }
    }
    return true;
}

}  // namespace basalt::prefill
