#include "basalt/kernels/fp8_gemm.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/dflash2_tap.hpp"
#include "basalt/models/qwen4exp/kernels/tp_allreduce.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/kernels/loop_adapter.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include <algorithm>
#include <atomic>
#include <cuda_runtime.h>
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

static int64_t hc_slice_tokens(int64_t D, int64_t LR, bool bf) {
    constexpr int64_t kMinSlice = 256, kMaxSlice = 3072;
    static std::atomic<int> l2_bytes[64];   // 0 = not asked yet, -1 = a discrete GPU or no answer
    int dev = 0;
    cudaGetDevice(&dev);
    int l2 = -1;
    if (dev >= 0 && dev < 64) {
        l2 = l2_bytes[dev].load(std::memory_order_relaxed);
        if (!l2) {
            int integrated = 0;
            cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev);
            if (integrated) cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev);
            if (l2 <= 0) l2 = -1;
            l2_bytes[dev].store(l2, std::memory_order_relaxed);
        }
    }
    // A discrete GPU takes the largest slice: small ones cost it more time than the DRAM traffic they save.
    if (l2 <= 0) return kMaxSlice;
    // Keep R, xq/xn16, lo, lq/lo16, and the hc_down/hc_up weights resident in L2 across
    // hc_read -> hc_down -> gr_up_mix so intermediates do not round-trip through DRAM.
    const int64_t bytes_per_tok = D * (bf ? 4 : 3) + LR * (bf ? 6 : 5);
    const int64_t weight_bytes = 2 * D * LR * (bf ? 2 : 1);
    int64_t target = ((int64_t) l2 * 17 / 20 - weight_bytes) / bytes_per_tok;
    target = (target / 128) * 128;   // align to gr_up_mix's 128-token tile
    if (target < kMinSlice) target = kMinSlice;
    if (target > kMaxSlice) target = kMaxSlice;
    return target;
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
        !basalt::kernels::tp_packed_fits(*m.tp_sync, (int) T, (int) N) ||
        basalt::kernels::tp_sliced_count((int) T) < 2) return false;
    sliced_out = wo;
    return true;
}

bool Prefill::Run::Chunk::layer(int64_t l) {
    core::progress_beat();   // the serve watchdog: a prompt chunk of 8192 tokens is still moving
    if (owner.on_layer && LB == 0 && owner.next_ == nullptr) owner.on_layer(l, g.n_layers, T, p0);
    core::progress_at("reading the prompt (batched): layer", l, p0);   // a stall names layer and chunk
    if (!stage_history(l)) return false;
    const core::LayerView v(*m.wt, l);
    if (l == std::max<int64_t>(c_lb, 1)) {   // the PLE rows, read from layer 1 on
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
    if (l == 1 && LB == 0 && ple_on && !copy_ahead(1)) return false;
    // ---- the PLE block at layer 1, token by token (its conv reads the previous tokens' rows)
    if (!ple_layer(l)) return false;
    const auto& la = basalt::kernels::loop_adapter();
    const bool looped = la.loaded();
    const basalt::kernels::LoopStep* lstep = looped ? &la.step(cur_step) : nullptr;
    if (looped && lstep->has_mixer) {
        const int mi = la.mixer_index(l);
        if (mi < 0) { err = "prefill: invalid loop mixer index"; return false; }
        const int64_t rk = la.rank();
        basalt::kernels::loop_mixer_prep_bf16(m.loop_mprev, la.d_mix_norm[(size_t) mi], m.loop_cat16, HC, N, T, EPS, m.cs);
        m.gemm.bf16(m.loop_cat16, la.d_mix_a[(size_t) mi], m.loop_mid, T, rk, D);
        basalt::kernels::loop_f32_to_bf16(m.loop_mid, m.loop_mid16, T * rk, m.cs);
        m.gemm.bf16(m.loop_mid16, la.d_mix_b[(size_t) mi], m.loop_delta, T, D, rk);
        r_widen(m.Rb, T * D, m.cs);
        basalt::kernels::loop_mixer_finish(m.R, m.loop_delta,
                                           la.d_mix_one_plus_dkappa_eff[(size_t) lstep->pass][(size_t) mi],
                                           la.d_mix_gamma_eff[(size_t) lstep->pass][(size_t) mi],
                                           m.R, HC, N, T, la.delta_rms_match(), EPS, m.cs);
        r_narrow(m.Rb, T * D, m.cs);
        normed = false;
    }
    const bool block_input = owner.df_taps_ != nullptr && !owner.df_hc_mean_;   // what the block drafter's taps read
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
        // the attention half reads only the BF16 and FP16 images of the mixed rows, and the block drafter's block-input
        // taps of layer l - 1 are this layer's BF16 image; where nothing else writes that image, the fp32 rows are rounded
        int tap = -1;
        for (size_t k = 0; half == 0 && k < owner.df_layers_.size() && block_input; ++k)
            if (owner.df_layers_[k] + 1 == l) tap = (int) k;
        uint16_t* const mixed_bf = half == 0 && core::is_qsa_layer(g, l) && qsa_reads_fp16_only(v) ? nullptr : m.mixed_bf;
        // the FP32 rows: such a tap, and the BF16 path's FFN half; the int8 path's FFN half reads mixed_h (m.mixed32())
        float* mixed32 = tap < 0 || mixed_bf != nullptr ? nullptr : m.mixed;
        m.mixed32_ok = mixed32 != nullptr;
        auto run_hc_sliced = [&](const core::WeightRef* r_wn, const core::WeightRef* r_wd, const core::WeightRef* r_wu,
                                 const core::WeightRef* r_wi, const std::string& r_sd, const std::string& r_su,
                                 bool r_write, const uint16_t* r_bo, const HcCombine& r_cb, float* r_m32,
                                 uint16_t* r_mbf, uint16_t* r_mh) -> bool {
            const bool rf8 = r_wd->fp8_scales != nullptr;
            const bool rbf = !rf8 && r_wd->i8 == nullptr;
            if (rf8 != (r_wu->fp8_scales != nullptr) || (!rf8 && rbf != (r_wu->i8 == nullptr))) {
                err = "prefill: " + r_sd + " and " + r_su +
                      " are not both FP8 rows (hc_fp8), both int8 copies (dense_i8) or both BF16";
                return false;
            }
            if (rbf && (r_wu->kind != core::WeightKind::Bf16InF32 || !r_wu->data || r_wu->ne1 != D || r_wu->ne0 != LR)) {
                err = "prefill: " + r_su + " is not a resident BF16 tensor of the hc shape";
                return false;
            }
            const int64_t step = hc_read_step(T, hc_slice_tokens(D, LR, rbf), rbf, r_write && r_cb.Dm != nullptr, LR, g.n_expert);
            uint8_t* const plane = (uint8_t*) m.gemm.i8_plane();
            for (int64_t r = 0; r < T; r += step) {
                int64_t nr = std::min<int64_t>(step, T - r);
                // Keep the BF16 path's final slice at or above kUpMixMinT when T itself is.
                if (rbf && r + nr < T && T - (r + nr) < kUpMixMinT) nr = T - r;
                HcCombine cb_sl;
                const HcCombine* cb_p = nullptr;
                if (r_write && r_cb.Dm != nullptr) {
                    cb_sl = {r_cb.Dm, r_cb.slot + r * r_cb.k, r_cb.w + r * r_cb.k, r_cb.shared + r * N, r_cb.sg + r, r_cb.k};
                    cb_p = &cb_sl;
                }
                const uint16_t* bo_p = r_write && !cb_p && r_bo != nullptr ? r_bo + r * N : nullptr;
                if (rf8)
                    hc_read_f8(m.Rb + r * D, bo_p, m.inj + r * HC, (const float*) r_wn->data, (const uint16_t*) r_wi->data,
                               EPS, m.grs, plane, i8::plane_scales(plane, nr, D), nr, m.cs, cb_p);
                else if (rbf)
                    hc_read(m.Rb + r * D, bo_p, m.inj + r * HC, (const float*) r_wn->data, (const uint16_t*) r_wi->data,
                            EPS, m.grs, m.xn16, nullptr, nullptr, nr, m.cs, cb_p);
                else
                    hc_read(m.Rb + r * D, bo_p, m.inj + r * HC, (const float*) r_wn->data, (const uint16_t*) r_wi->data,
                            EPS, m.grs, nullptr, (int8_t*) plane, i8::plane_scales(plane, nr, D), nr, m.cs, cb_p);
                if (rf8) {
                    basalt::kernels::Fp8A8Gemm fg;
                    fg.x = plane;
                    fg.x_scales = i8::plane_scales(plane, nr, D);
                    fg.w = (const uint8_t*) r_wd->data;
                    fg.w_scales = (const uint16_t*) r_wd->fp8_scales;
                    fg.rows = (int) LR;
                    fg.k = (int) D;
                    fg.tokens = (int) nr;
                    basalt::kernels::fp8_a8_gemm_f32(fg, m.lo, m.cs);
                    gr_up_mix_f8(m.lo, plane, i8::plane_scales(plane, nr, LR), (const uint8_t*) r_wu->data,
                                 (const uint16_t*) r_wu->fp8_scales, m.Rb + r * D, m.grs, (const float*) r_wn->data,
                                 r_m32 ? r_m32 + r * N : nullptr, r_mbf ? r_mbf + r * N : nullptr,
                                 r_mh ? r_mh + r * N : nullptr, nr, m.cs);
                } else if (rbf) {
                    if (!bf16_proj(m.gemm, r_wd, m.xn16, m.lo, nr, r_sd, err)) return false;
                    gr_silu(m.lo, m.lo16, nr, m.cs);
                    up_mix(m.gemm, (const uint16_t*) r_wu->data, m.lo16, m.gated, (const uint16_t*) (m.Rb + r * D), m.grs,
                           (const float*) r_wn->data, r_m32 ? r_m32 + r * N : nullptr, r_mbf ? r_mbf + r * N : nullptr,
                           r_mh ? r_mh + r * N : nullptr, nr, m.cs);
                } else {
                    const Gemm::I8Out o{r_wd->i8, r_wd->i8_scales, LR, m.lo, 0};
                    m.gemm.i8_multi(nullptr, 2, nr, D, &o, 1);
                    gr_up_mix_q(m.lo, (int8_t*) plane, i8::plane_scales(plane, nr, LR), (const int8_t*) r_wu->i8,
                                (const float*) r_wu->i8_scales, m.Rb + r * D, m.grs, (const float*) r_wn->data,
                                r_m32 ? r_m32 + r * N : nullptr, r_mbf ? r_mbf + r * N : nullptr,
                                r_mh ? r_mh + r * N : nullptr, nr, m.cs);
                }
                if (r + nr >= T) break;
            }
            return true;
        };
        const bool was_normed = normed;
        normed = false;
        const bool ready = mixed_ready;   // the sliced write-read before this half already ran its down product and up-mix
        mixed_ready = false;
        if (!ready) {
            if (!was_normed) {
                if (!run_hc_sliced(wn, wd, wu, wi, v.name(sd.c_str()), v.name(su.c_str()), false, nullptr, HcCombine{},
                                   mixed32, mixed_bf, m.mixed_h))
                    return false;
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
                gr_up_mix_f8(m.lo, (uint8_t*) m.gemm.i8_plane(), i8::plane_scales(m.gemm.i8_plane(), T, LR),
                             (const uint8_t*) wu->data, (const uint16_t*) wu->fp8_scales, m.Rb, m.grs,
                             (const float*) wn->data, mixed32, mixed_bf, m.mixed_h, T, m.cs);
            } else if (bf) {
                if (!bf16_proj(m.gemm, wd, m.xn16, m.lo, T, sd, err)) return false;
                gr_silu(m.lo, m.lo16, T, m.cs);
                if (wu->kind != core::WeightKind::Bf16InF32 || !wu->data || wu->ne1 != D || wu->ne0 != LR) {
                    err = "prefill: " + su + " is not a resident BF16 tensor of the hc shape";
                    return false;
                }
                up_mix(m.gemm, (const uint16_t*) wu->data, m.lo16, m.gated, (const uint16_t*) m.Rb, m.grs,
                       (const float*) wn->data, mixed32, mixed_bf, m.mixed_h, T, m.cs);
            } else {
                const Gemm::I8Out o{wd->i8, wd->i8_scales, LR, m.lo, 0};
                m.gemm.i8_multi(nullptr, 2, T, D, &o, 1);
                gr_up_mix_q(m.lo, (int8_t*) m.gemm.i8_plane(), i8::plane_scales(m.gemm.i8_plane(), T, LR),
                            (const int8_t*) wu->i8, (const float*) wu->i8_scales, m.Rb, m.grs, (const float*) wn->data,
                            mixed32, mixed_bf, m.mixed_h, T, m.cs);
            }
        }
        if (tap >= 0 && (!looped || lstep->is_final_pass)) {   // the chunk's last rows
            const int64_t nt = owner.dflash2_tap_rows(T);
            uint16_t* const out = owner.df_taps_ + (size_t) tap * N;
            if (mixed_bf != nullptr)
                basalt::kernels::copy_2d_bf16(out, owner.df_ld_, mixed_bf + (size_t) (T - nt) * N, N, nt, m.cs);
            else
                basalt::kernels::copy_2d_f32_to_bf16(out, owner.df_ld_, m.mixed + (size_t) (T - nt) * N, N, nt, m.cs);
        }

        if (half == 0 && !core::is_qsa_layer(g, l)) {
            if (!gdn(v)) return false;
        } else if (half == 0) {
            if (!qsa(v)) return false;
        } else {
            if (!moe(l, v)) return false;
        }
        // ---- the hyper-connection write of this half; fused with the next half's read when nothing else touches R
        // in between (not the stage's last half, not before the PLE block of layer 1, not under a steered layer)
        const int64_t nl = half == 0 ? l : l + 1;
        bool fuse = nl < c_le && !(half == 1 && nl == 1 && ple_on) &&
                    !(half == 1 && adapted(l, basalt::models::qwen4exp::Proj::Stream));
        if (looped && half == 1) {
            const bool next_mixer = (cur_step + 1 < la.n_steps()) && la.step(cur_step + 1).has_mixer;
            if (lstep->is_prelude_end || lstep->is_core_end || next_mixer) fuse = false;
        }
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
                       (half == 0 || (nl > 1 && nl != std::max<int64_t>(c_lb, 1)));
                if (tail) {
                    const int next_half = half == 0 ? 1 : 0;
                    bool tapped = false;
                    for (size_t k = 0; next_half == 0 && k < owner.df_layers_.size() && block_input; ++k)
                        if (owner.df_layers_[k] + 1 == nl) tapped = true;
                    mixed_bf_n = next_half == 0 && core::is_qsa_layer(g, nl) && qsa_reads_fp16_only(vn) ? nullptr : m.mixed_bf;
                    mixed32_n = tapped && mixed_bf_n == nullptr ? m.mixed : nullptr;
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
                const basalt::kernels::TpSliced p = basalt::kernels::tp_packed_begin(
                    m.tp_bo32 + a * N, m.bo + a * N, rows, (int) N, ts, m.cs,
                    (sliced_out || tcb.k > 0) ? std::function<void(int, int)>(produce) : std::function<void(int, int)>());
                for (int s = 0; s < p.slices; ++s) {
                    int r0 = 0, nr = 0;
                    basalt::kernels::tp_sliced_rows(p, s, r0, nr);
                    const int64_t r = a + r0;
                    const uint16_t* sum = basalt::kernels::tp_packed_slice(p, s, ts, m.cs);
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
                basalt::kernels::tp_packed_end(p, ts, m.cs);
            }
            sliced_out = nullptr;
            normed = fuse;
            mixed_ready = tail;
            m.comb = HcCombine{};
            continue;
        }
        if (fuse) {
            const core::LayerView vn(*m.wt, nl);
            const char* pn = half == 0 ? "hc_ffn_" : "hc_attn_";
            const std::string nn = std::string(pn) + "norm.weight", nd = std::string(pn) + "down.weight",
                              ni = std::string(pn) + "inject.weight", nu = std::string(pn) + "up.weight";
            const core::WeightRef *wnn = need(vn, nn.c_str(), err), *wdn = need(vn, nd.c_str(), err),
                                  *win = need(vn, ni.c_str(), err), *wun = need(vn, nu.c_str(), err);
            if (!wnn || !wdn || !win || !wun || !hc_read_ok(wnn, win, ni, err)) return false;
            const bool tail = half == 0 || (nl > 1 && nl != std::max<int64_t>(c_lb, 1));
            if (tail) {
                const int next_half = half == 0 ? 1 : 0;
                bool tapped = false;
                for (size_t k = 0; next_half == 0 && k < owner.df_layers_.size() && block_input; ++k)
                    if (owner.df_layers_[k] + 1 == nl) tapped = true;
                uint16_t* const mixed_bf_n =
                    next_half == 0 && core::is_qsa_layer(g, nl) && qsa_reads_fp16_only(vn) ? nullptr : m.mixed_bf;
                float* const mixed32_n = tapped && mixed_bf_n == nullptr ? m.mixed : nullptr;
                if (!run_hc_sliced(wnn, wdn, wun, win, vn.name(nd.c_str()), vn.name(nu.c_str()), true, m.bo, m.comb,
                                   mixed32_n, mixed_bf_n, m.mixed_h))
                    return false;
                normed = true;
                mixed_ready = true;
            } else {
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
            }
        } else {
            if (m.comb.Dm != nullptr)
                moe_combine16(m.comb.Dm, m.comb.slot, m.comb.w, m.comb.shared, m.comb.sg, m.bo, T, m.comb.k, m.cs);
            gr_write(m.Rb, m.bo, m.inj, T, m.cs);
        }
        m.comb = HcCombine{};
        if (half == 1) adapt_streams(l);
    }
    // the block drafter's hc_mean taps: the chunk's last rows, every write of layer l in their streams
    for (size_t k = 0; k < owner.df_layers_.size() && owner.df_taps_ != nullptr && owner.df_hc_mean_ && (!looped || lstep->is_final_pass); ++k)
        if (owner.df_layers_[k] == l) {
            const int64_t nt = owner.dflash2_tap_rows(T);
            basalt::kernels::dflash2_tap(m.Rb + (T - nt) * D, nt, (int) HC, (int) N, owner.df_taps_ + k * N, owner.df_ld_,
                                         m.cs);
        }
    // the block drafter's tap of the last layer: the chunk's final hc read over its last rows (the mix entering the
    // final norm), what the drafter's context rows hold at their positions
    // (the model's last layer, not this stage's: a prompt split's first stage ends at LE < n_layers, #2082)
    if (owner.df_taps_ != nullptr && (!looped || lstep->is_final_pass))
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
                        uint16_t* const mx = m.mixed_bf + (T - nt) * N;
                        if (bf)
                            up_mix(m.gemm, (const uint16_t*) hu->data, m.lo16, m.gated, (const uint16_t*) rb, m.grs,
                                   (const float*) hn->data, nullptr, mx, m.mixed_h + (T - nt) * N, nt, m.cs);
                        else if (f8)
                            gr_up_mix_f8(m.lo, (uint8_t*) m.gemm.i8_plane(), i8::plane_scales(m.gemm.i8_plane(), nt, LR),
                                         (const uint8_t*) hu->data, (const uint16_t*) hu->fp8_scales, rb, m.grs,
                                         (const float*) hn->data, nullptr, mx, m.mixed_h + (T - nt) * N, nt, m.cs);
                        else
                            gr_up_mix_q(m.lo, (int8_t*) m.gemm.i8_plane(), i8::plane_scales(m.gemm.i8_plane(), nt, LR),
                                        (const int8_t*) hu->i8, (const float*) hu->i8_scales, rb, m.grs,
                                        (const float*) hn->data, nullptr, mx, m.mixed_h + (T - nt) * N, nt, m.cs);
                        basalt::kernels::copy_2d_bf16(owner.df_taps_ + (size_t) k * N, owner.df_ld_, mx, N, nt, m.cs);
                    }
                }
                break;
            }
    return true;
}

}  // namespace basalt::prefill
