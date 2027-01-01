#include "common.hpp"
#include "gdn_fold.hpp"
#include "record.hpp"
#include "expert_plan.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

namespace basalt::core {
using namespace verify_detail;

bool Verifier::WindowRecorder::gdn(int64_t l, const LayerView& v, bool read_q8, bool gs_split) {
    using namespace basalt::kernels;
    const int n = T;
    const GdnGate gate_act = g.gdn_gate_silu ? GdnGate::Silu : GdnGate::Sigmoid;
    float* xm = v_.mixed_;
    // ======================= GDN =======================
    const WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                    *wout = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                    *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                    *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                    *wsa = need(v, "ssm_a", err);
    if (!wqkv || !wg || !wout || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
    // dense STQ-Trellis forms (meta.dense_stq): each projection dispatches on its own.  With any of them STQ the
    // fused and forked native paths below stay off - two STQ gemms must never run beside each other on the shared
    // decode scratch (v_.stq_sc_).
    const bool stq_qkv = wqkv->has_stq(), stq_g = wg->has_stq(), stq_out = wout->has_stq();
    const bool stq_any = stq_qkv || stq_g || stq_out;
    // the FP32 normed output the STQ out projection reads (each branch points the recurrence's ra.y at it)
    const float* out_y = v_.y_;
    auto out_proj = [&] {
        if (stq_out) {
            StqDenseMat m;
            if (!stq_mat_of(*wout, m)) { err = v.name("ssm_out.weight") + ": the dense STQ form is incomplete"; return false; }
            return stq_gemm_chunked(m, out_y, v_.bo_, ZV, N, n, v_.stq_sc_, cs, err);
        }
        dense_proj(4, wout->native_type, wout->native_data, v_.xq_, v_.bo_, (int) ZV, (int) N, n, cs);
        return true;
    };
    if ((!stq_qkv && !native_of(wqkv, v.name("attn_qkv.weight"), err)) ||
        (!stq_g && !native_of(wg, v.name("attn_gate.weight"), err)) ||
        (!stq_out && !native_of(wout, v.name("ssm_out.weight"), err)))
        return false;
    // one of this layer's GDN projections in dense STQ-Trellis form: it reads the FP32 input, in chunks of the
    // shared decode scratch's rows
    auto stq_proj = [&](const WeightRef* w, const char* what, const float* x, float* y, int64_t n_in, int64_t n_out) -> bool {
        StqDenseMat m;
        if (!stq_mat_of(*w, m)) { err = v.name(what) + ": the dense STQ form is incomplete"; return false; }
        return stq_gemm_chunked(m, x, y, n_in, n_out, n, v_.stq_sc_, cs, err);
    };
    const int64_t gi = cur->gdn_slot;
    const bool lr = has_lora();
    float* state = ss.gdn_state + (size_t) (gi - ss.gdn_ord0) * gdn_floats;
    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    float* qkv = v_.qkv_L_ + (size_t) gi * MT * C;
    float* hb = v_.h_L_ + (size_t) gi * MT * C;
    float* gate = v_.gate_L_ + (size_t) gi * MT * HV;
    float* beta = v_.beta_L_ + (size_t) gi * MT * HV;
    PdlScope ps(pdl);   // the layer's GDN kernels, after the hc read
    if (gs_split) {   // CUDA0's key heads in place (dec_gdn_rec's head map); the peer's arrive in the combine
        const GsLayer& GL = v_.gs_layers_[(size_t) (gi - gdn_first)];
        const int C0 = (int) (C / HK * v_.gs_nk0_), Z0 = (int) (ZV / HK * v_.gs_nk0_);
        kernels::dense_tc_pair(GL.tq, GL.wqkv0, v_.gs_qkv0_, C0, GL.tz, GL.wz0, v_.gs_z0_, Z0, v_.xq_, (int) N, n, cs);
        DecRecArgs ra;
        ra.state = state; ra.qkv = v_.gs_qkv0_; ra.conv_w = (const float*) wc->data; ra.x = xm;
        ra.w_alpha = (const uint16_t*) wa->data; ra.w_beta = (const uint16_t*) wb->data;
        ra.dt = (const float*) wdt->data; ra.ssm_a = (const float*) wsa->data; ra.z = v_.gs_z0_;
        ra.gamma = (const float*) wnm->data; ra.h = hb; ra.gate = gate; ra.beta = beta; ra.yq = v_.xq_;
        ra.C = (int) C; ra.n_embd = (int) N; ra.h_k = (int) HK; ra.h_v = (int) HV; ra.eps = EPS; ra.gate_act = gate_act;
        ra.k0 = 0; ra.nk = v_.gs_nk0_; ra.qkv_out = qkv;
        dec_gdn_rec(ra, n, cs);
        dense_proj(4, GL.to, GL.wo0, v_.xq_, v_.bo_, Z0, (int) N, n, cs);
        goto gdn_done;
    }
    using basalt::models::qwen4exp::Proj;
    if (!lr && (v_.batch_rec_ ? (!v_.loop_ && batch_gdn_in_place(N)) || adapted : touched_gdn(l))) {
        // the gates in one launch, qkv + z, the recurrence of each segment (a one-row segment writes its state back) and
        // the gated norm with the output's q8_1, then the out projection
        const bool pair_ok = !stq_any && kernels::dense_tc_pair_supported(wqkv->native_type, wg->native_type, (int) N) &&
                             ((uintptr_t) wqkv->native_data & 15) == 0 && ((uintptr_t) wg->native_data & 15) == 0;
        DecRecArgs ra;
        ra.state = state; ra.qkv = qkv; ra.conv_w = (const float*) wc->data; ra.x = xm;
        ra.w_alpha = (const uint16_t*) wa->data; ra.w_beta = (const uint16_t*) wb->data;
        ra.dt = (const float*) wdt->data; ra.ssm_a = (const float*) wsa->data; ra.z = v_.z_;
        ra.gamma = (const float*) wnm->data; ra.h = hb; ra.gate = gate; ra.beta = beta; ra.yq = v_.xq_;
        ra.C = (int) C; ra.n_embd = (int) N; ra.h_k = (int) HK; ra.h_v = (int) HV; ra.eps = EPS; ra.gate_act = gate_act;
        ra.o = v_.y_; ra.single_in_place = v_.batch_rec_ && (!v_.loop_ && batch_gdn_in_place(N));
        if (!read_q8) native_quantize_q8_1(xm, v_.xq_, (int) N, n, cs);
        if (touched(l, Proj::Alpha) || touched(l, Proj::Beta)) {   // the gates are made of the sums, so what they gain comes first
            cudaMemsetAsync(v_.ad_ab_, 0, (size_t) n * 2 * HV * sizeof(float), cs);
            PdlScope pa(pdl, true);
            adapt(l, {{Proj::Alpha, v_.ad_ab_, 2 * HV}, {Proj::Beta, v_.ad_ab_ + HV, 2 * HV}}, xm, N, kAdMain, cs);
            ra.ab_add = v_.ad_ab_;
        }
        if (touched(l, Proj::Out)) ra.y = v_.ad_y_;
        else if (stq_out) ra.y = v_.y_;   // the STQ out projection reads the FP32 normed output
        out_y = touched(l, Proj::Out) ? v_.ad_y_ : v_.y_;
        dec_gdn_gates(ra, n, v_.gab_, cs);
        if (pair_ok) {
            kernels::dense_tc_pair(wqkv->native_type, wqkv->native_data, qkv, (int) C, wg->native_type, wg->native_data,
                                   v_.z_, (int) ZV, v_.xq_, (int) N, n, cs);
        } else {
            if (stq_qkv) {
                if (!stq_proj(wqkv, "attn_qkv.weight", xm, qkv, N, C)) return false;
            } else {
                dense_proj(1, wqkv->native_type, wqkv->native_data, v_.xq_, qkv, (int) N, (int) C, n, cs);
            }
            if (stq_g) {
                if (!stq_proj(wg, "attn_gate.weight", xm, v_.z_, N, ZV)) return false;
            } else {
                dense_proj(2, wg->native_type, wg->native_data, v_.xq_, v_.z_, (int) N, (int) ZV, n, cs);
            }
        }
        adapt(l, {{Proj::Qkv, qkv, C}, {Proj::Z, v_.z_, ZV}}, xm, N, kAdMain, cs);
        if (v_.batch_rec_ && v_.fold_ != nullptr) v_.fold_record_layer(gi, ra, n, cs);
        else dec_gdn_rec_seg_split(ra, v_.segf_, (size_t) gi * gdn_floats, v_.batch_rec_ ? std::min(n, v_.segf_cap_) : 1,
                              v_.batch_rec_ ? std::min(n, v_.batch_seg_max_) : n, n, cs, nullptr, 0, 0, v_.gab_);
        if (!out_proj()) return false;
        adapt(l, {{Proj::Out, v_.bo_, N}}, v_.ad_y_, ZV, kAdMain, cs);
        return true;
    }
    // conv, gates, recurrence, gated norm and the output's q8_1 in dec_gdn_rec's one or two launches; at
    // 2/3 the z projection runs on the side stream beside the recurrence (gdn_window.hpp)
    {
    // a batch window may take the fused recurrence where the qkv and z projections are one pair launch.  It runs each
    // segment from its own state, and a segment holds at most kSegMaxT rows; a wider row count takes the whole window
    // it: the unfused chain rounds a row differently, and a slot's tokens would depend on how many rows the other slots
    // put in the window
    const bool pair_ok = !stq_any && kernels::dense_tc_pair_supported(wqkv->native_type, wg->native_type, (int) N) &&
                         ((uintptr_t) wqkv->native_data & 15) == 0 && ((uintptr_t) wg->native_data & 15) == 0;
    // With a LoRA on the GDN rows the multi-token GDN recorder is not wired, so a looping run
    // with LoRAs takes the single-token path (the adapter's own kernels carry its rows).
    const int gdnf = (!lr && (!v_.batch_rec_ || pair_ok) && dec_gdn_rec_supported((int) N)
                      && (v_.batch_rec_ || n <= kVerifySegMaxT)) ? dec_gdnf_mode() : 0;
    auto rec = [&](const DecRecArgs& ra) {
        if (v_.batch_rec_) dec_gdn_rec_seg(ra, v_.segb_, (size_t) gi * gdn_floats, n, std::min(n, v_.batch_seg_max_), cs);
        else dec_gdn_rec(ra, n, cs);
    };
    const bool gdnf_fork = !stq_any && gdnf >= 2 && v_.sh_cs_ != nullptr && v_.ev_fork_ != nullptr && v_.ev_join_ != nullptr;
    // the forked z joins back into the split kernel's sequence only; the dense path recomputes z on its own stream
    const bool gdnf_split = gdnf_fork && n <= kernels::kSegMaxT;
    auto gdnf_z_side = [&] {
        cudaEventRecord(v_.ev_fork_, cs);
        cudaStreamWaitEvent(v_.sh_cs_, v_.ev_fork_, 0);
        PdlScope pz(pdl, true);
        dense_proj(2, wg->native_type, wg->native_data, v_.xq_, v_.z_, (int) N, (int) ZV, n, v_.sh_cs_);
        cudaEventRecord(v_.ev_join_, v_.sh_cs_);
    };
    if (!read_q8) native_quantize_q8_1(xm, v_.xq_, (int) N, n, cs);
    // qkv and z in one dense_tc_pair launch for every window width, then the
    // one-launch recurrence with the gated norm
    if (gdnf && !pair_ok && !stq_any)
        note_fallback("GDN qkv + z without dense_tc_pair", wqkv->native_type,
                      wg->native_type);
    if (gdnf && pair_ok) {
        {
            PdlScope pp(pdl);   // after the hc read or the q8_1 kernel
            kernels::dense_tc_pair(wqkv->native_type, wqkv->native_data, qkv, (int) C,
                                   wg->native_type, wg->native_data, v_.z_, (int) ZV, v_.xq_, (int) N, n, cs);
        }
        for (int i = 2; i <= 5; ++i) stamp(l, i);
        DecRecArgs ra;
        ra.state = state; ra.qkv = qkv; ra.conv_w = (const float*) wc->data; ra.x = xm;
        ra.w_alpha = (const uint16_t*) wa->data; ra.w_beta = (const uint16_t*) wb->data;
        ra.dt = (const float*) wdt->data; ra.ssm_a = (const float*) wsa->data; ra.z = v_.z_;
        ra.gamma = (const float*) wnm->data; ra.h = hb; ra.gate = gate; ra.beta = beta; ra.yq = v_.xq_;
        ra.C = (int) C; ra.n_embd = (int) N; ra.h_k = (int) HK; ra.h_v = (int) HV; ra.eps = EPS; ra.gate_act = gate_act;
        ra.early_trigger = pdl;   // PDL2: the out projection stages its weights
        {
            PdlScope pr(pdl);
            rec(ra);
        }
        stamp(l, 6);
        if (!out_proj()) return false;
        goto gdn_done;
    }
    const bool pk_z = gdnf_fork && v_.sh_hi_ != nullptr && n <= 2;
    if (pk_z) {   // z at the greatest priority beside qkv, then the one-launch recurrence
        cudaEventRecord(v_.ev_fork_, cs);
        cudaStreamWaitEvent(v_.sh_hi_, v_.ev_fork_, 0);
        {
            PdlScope pz(pdl, true);
            dense_proj(2, wg->native_type, wg->native_data, v_.xq_, v_.z_, (int) N, (int) ZV, n, v_.sh_hi_);
        }
        cudaEventRecord(v_.ev_join_, v_.sh_hi_);
        dense_proj(1, wqkv->native_type, wqkv->native_data, v_.xq_, qkv, (int) N, (int) C, n, cs);
        stamp(l, 2);
        DecRecArgs ra;
        ra.state = state; ra.qkv = qkv; ra.conv_w = (const float*) wc->data; ra.x = xm;
        ra.w_alpha = (const uint16_t*) wa->data; ra.w_beta = (const uint16_t*) wb->data;
        ra.dt = (const float*) wdt->data; ra.ssm_a = (const float*) wsa->data; ra.z = v_.z_;
        ra.gamma = (const float*) wnm->data; ra.h = hb; ra.gate = gate; ra.beta = beta; ra.yq = v_.xq_;
        ra.C = (int) C; ra.n_embd = (int) N; ra.h_k = (int) HK; ra.h_v = (int) HV; ra.eps = EPS; ra.gate_act = gate_act;
        cudaStreamWaitEvent(cs, v_.ev_join_, 0);
        for (int i = 3; i <= 5; ++i) stamp(l, i);
        {
            PdlScope pr(pdl, true);   // after the join
            dec_gdn_rec(ra, n, cs);
        }
        stamp(l, 6);
        if (!out_proj()) return false;
        goto gdn_done;
    }
    if (gdnf_split && gdnf == 3) gdnf_z_side();   // its join is waited on only by the split path below
    if (stq_qkv) {
        if (!stq_proj(wqkv, "attn_qkv.weight", xm, qkv, N, C)) return false;
    } else {
        dense_proj(1, wqkv->native_type, wqkv->native_data, v_.xq_, qkv, (int) N, (int) C, n, cs);
    }
    if (!lora(kLoopQkv, xm, N, qkv, C)) return false;
    stamp(l, 2);
    if (gdnf) {
        DecRecArgs ra;
        ra.state = state; ra.qkv = qkv; ra.conv_w = (const float*) wc->data; ra.x = xm;
        ra.w_alpha = (const uint16_t*) wa->data; ra.w_beta = (const uint16_t*) wb->data;
        ra.dt = (const float*) wdt->data; ra.ssm_a = (const float*) wsa->data; ra.z = v_.z_;
        ra.gamma = (const float*) wnm->data; ra.h = hb; ra.gate = gate; ra.beta = beta; ra.yq = v_.xq_;
        ra.C = (int) C; ra.n_embd = (int) N; ra.h_k = (int) HK; ra.h_v = (int) HV; ra.eps = EPS; ra.gate_act = gate_act;
        ra.early_trigger = pdl;   // PDL2: the out projection stages its weights
        if (stq_out) ra.y = v_.y_;   // the STQ out projection reads the FP32 normed output
        if (gdnf_split) {   // the split kernel takes at most kSegMaxT rows
            if (gdnf == 2) gdnf_z_side();
            ra.o = v_.y_;
            dec_gdn_rec_split(ra, n, cs);
            for (int i = 3; i <= 5; ++i) stamp(l, i);
            cudaStreamWaitEvent(cs, v_.ev_join_, 0);
            PdlScope pn(pdl, true);   // the norm follows the join
            dec_gdn_rec_norm(ra, n, cs);
            stamp(l, 6);
            if (!out_proj()) return false;
        } else {
            if (stq_g) {
                if (!stq_proj(wg, "attn_gate.weight", xm, v_.z_, N, ZV)) return false;
            } else {
                dense_proj(2, wg->native_type, wg->native_data, v_.xq_, v_.z_, (int) N, (int) ZV, n, cs);
            }
            for (int i = 3; i <= 5; ++i) stamp(l, i);
            dec_gdn_rec(ra, n, cs);
            stamp(l, 6);
            if (!out_proj()) return false;
        }
        goto gdn_done;
    }
    }
    if (v_.batch_rec_) {   // each row from its segment's conv history, the slots read from the table
        gdn_conv_l2_seg(v_.segb_, (size_t) gi * gdn_floats + (size_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size,
                        qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, cs);
    } else
    gdn_conv_l2_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, cs, 0);
    stamp(l, 3);
    if (loop_lora(v_.lp_, *cur, kLoopA) || loop_lora(v_.lp_, *cur, kLoopB)) {   // the a/b LoRAs on the raw rows, before the gates
        bf16_gemv_fp32_mmvf_multi(xm, N, (const uint16_t*) wa->data, v_.ab_, 2 * HV, N, HV, n, cs);
        bf16_gemv_fp32_mmvf_multi(xm, N, (const uint16_t*) wb->data, v_.ab_ + HV, 2 * HV, N, HV, n, cs);
        if (!lora(kLoopA, xm, N, v_.ab_, 2 * HV)) return false;
        if (!lora(kLoopB, xm, N, v_.ab_ + HV, 2 * HV)) return false;
        gdn_gates(v_.ab_, (const float*) wdt->data, (const float*) wsa->data, gate, beta, n, cs, (int) HV);
    } else
    gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                 (const float*) wsa->data, gate, beta, (int) N, (int) HV,
                 n, cs, v_.batch_rec_ ? kernels::kGlueMaxT : kernels::kVerifySegMaxT);
    stamp(l, 4);
    if (stq_g) {
        if (!stq_proj(wg, "attn_gate.weight", xm, v_.z_, N, ZV)) return false;
    } else {
        dense_proj(2, wg->native_type, wg->native_data, v_.xq_, v_.z_, (int) N, (int) ZV, n, cs);
    }
    if (!lora(kLoopZ, xm, N, v_.z_, ZV)) return false;
    stamp(l, 5);
    // the recurrence from the untouched state over tokens [0, T); outputs only for this group's
    if (v_.batch_rec_) {   // each segment's recurrence from its own slot's state
        gdn_step_norm_seg(v_.segb_, (size_t) gi * gdn_floats, hb, (int) C, gate, beta, v_.z_, (const float*) wnm->data,
                          EPS, v_.y_, (int) HK, (int) HV, n, cs, g.gdn_gate_silu);
    } else
    gdn_step_norm_multi(state, hb, (int) C, gate, beta, v_.z_, (const float*) wnm->data, EPS, v_.y_, (int) HK,
                        (int) HV, T, nullptr, cs, 0, g.gdn_gate_silu);
    stamp(l, 6);
    if (!stq_out) native_quantize_q8_1(v_.y_, v_.xq_, (int) ZV, n, cs);
    if (!out_proj()) return false;
    if (!lora(kLoopOut, v_.y_, ZV, v_.bo_, N)) return false;
    gdn_done:;
    return true;
}

}  // namespace basalt::core
