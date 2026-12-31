// src/models/deepseek41/dspark_run.cpp - the drafter's body, head and batched stage passes.
#include "models/deepseek41/dspark_internal.hpp"
#include "basalt/kernels/pdl.hpp"

namespace basalt::models::deepseek41 {

// The block's stages: its inputs (the metadata and the anchor's row, read from the mapped staging by a kernel: copy
// nodes start a graph late; the mask rows), then every stage over all rows.
void DsparkDrafter::Impl::run_body() {
    const kernels::PdlScope pdl_body(true, true);
    dspark_block_inputs(h_meta_dev, kMetaUpload, h_emb_dev, x_mask, kN, kT, dmeta, x, cur, st);
    HcArgs hca;
    hca.n_embd = kN;
    hca.rms_eps = kEps;
    hca.hc_eps = 1e-6f;
    hca.sinkhorn_iters = 20;
    RouterArgs ra;
    ra.n_expert = kExperts;
    ra.n_embd = kN;
    ra.k = kUsed;
    ra.weight_scale = 1.5f;
    for (int l = 0; l < kStages; ++l) {
        const Stage& s = stage[l];
        after(st, br_st, ev_br[0]);
        {
            const kernels::PdlScope pdl_off(false);
            hc_mixes(x, s.hc_attn_fn, s.hc_attn_scale, s.hc_attn_base, kT, hca, hc_ws, coef_a, br_st);
        }
        if (l == 0) {
            rms_norm_rows(cur, s.attn_norm, kT, kN, kEps, normed, st);   // cur holds stream 0 of each input row
        } else {
            hc_pre_rms_norm(x, coef_f[(l - 1) & 1], kHcCoef, s.attn_norm, kT, kN, kEps, nullptr, normed, st);
        }
        kernels::native_quantize_q8_1(normed, xq, kN, kT, st);
        after(st, br_st, ev_br[0]);
        {
            const kernels::PdlScope pdl_br(true, true);
            kernels::native_mmvq(s.wkv.type, s.wkv.p, xq, kvraw, kN, kLatent, kT, br_st);
            dspark_kv_rope(kvraw, s.kv_norm, dpos, kT, kEps, freq, blockkv, nullptr, 0, br_st);
        }
        QPathWeights qw{s.wq_a.p, s.wq_a.type, s.q_norm, s.wq_b.p, s.wq_b.type, kEps};
        q_path(xq, qw, kT, dpos, rope, xq2, qr, q, st);
        after(br_st, st, ev_br[1]);
        MqaArgs a;
        a.n_tokens = kT;
        a.q = q;
        a.win = s.ring;
        a.win_type = LatentType::F16;
        a.win_cap = kWindowSlots;
        a.win_start = dstart;
        a.win_n = dn;
        a.comp = blockkv;
        a.comp_type = LatentType::F32;
        a.sel = dsel;
        a.n_sel = kT;
        a.comp_limit = dlim;
        a.sinks = s.sinks;
        a.pos = dpos;
        a.rope = rope;
        a.xq_out = xq;
        sparse_mqa(a, mws, st);
        AttnOutWeights ow{s.wo_a.p, s.wo_a.type, s.wo_b.p, s.wo_b.type};
        attn_out_q8(xq, ow, kT, xq, oa, attn_o, st);
        hc_post(attn_o, x, coef_a, kHcCoef, kT, kN, x2, st);

        after(st, br_st, ev_br[0]);
        {
            const kernels::PdlScope pdl_off(false);
            hc_mixes(x2, s.hc_ffn_fn, s.hc_ffn_scale, s.hc_ffn_base, kT, hca, hc_ws, coef_f[l & 1], br_st);
        }
        hc_pre_rms_norm(x2, coef_a, kHcCoef, s.ffn_norm, kT, kN, kEps, nullptr, normed, st);
        ra.n_expert = s.n_exp;
        router(normed, s.router, s.router_bias, kT, ra, rlogits, ids, rw, st);
        if (wanted != nullptr) {   // lab: LAB_DRAFT_COUNT
            kernels::f32_rows_dot(normed, s.router_all, all_logits, kT, kExperts, kN, st);
            kernels::route_wants(all_logits, s.bias_all, kernels::ResidentTabs{}, kT, kExperts, kUsed, all_ids, st);
            dspark_count(all_ids, kT * kUsed, wanted + l * kExperts, st);
        }
        kernels::native_quantize_q8_1(normed, sh_q1, kN, kT, st);   // the routed and the shared experts' input
        after(st, br_st, ev_br[0]);
        // the last stage's routed experts run for the rows the head reads only: its other rows feed nothing
        const int32_t* live = l == kStages - 1 ? dlive : nullptr;
        dspark_moe_group(ids, kT, kUsed, live, 0, moe_gws, st);
        dspark_moe_gate_up_grouped(s.gate_exps.p, s.up_exps.p, kN, kFF, sh_q1, moe_gws, kT * kUsed, 10.f, moe_hq, st);
        dspark_moe_down_grouped(s.down_exps.p, kFF, kN, moe_hq, moe_gws, kT * kUsed, live != nullptr, moe_d, st);
        {
            const kernels::PdlScope pdl_sh(true, true);
            if (s.sh_gate.type == 46 && s.sh_up.type == 46) {
                kernels::native_mxfp8_mmvq_pair(s.sh_gate.p, s.sh_up.p, sh_q1, sh_g, sh_u, kN, kFF, kT, br_st);
            } else {
                kernels::native_mmvq(s.sh_gate.type, s.sh_gate.p, sh_q1, sh_g, kN, kFF, kT, br_st);
                kernels::native_mmvq(s.sh_up.type, s.sh_up.p, sh_q1, sh_u, kN, kFF, kT, br_st);
            }
            kernels::swiglu_clamped_q8_1(sh_g, sh_u, 10.f, sh_q2, (int64_t) kT * kFF, br_st);
            kernels::native_mmvq(s.sh_down.type, s.sh_down.p, sh_q2, sh_out, kFF, kN, kT, br_st);
        }
        after(br_st, st, ev_br[1]);
        dspark_moe_combine(moe_d, rw, sh_out, kT, kUsed, kN, ffn_sum, st);
        hc_post(ffn_sum, x2, coef_f[l & 1], kHcCoef, kT, kN, x, st);
    }
    // collapse with the last FFN's pre-mix (no head mix), norm
    hc_pre_rms_norm(x, coef_f[(kStages - 1) & 1], kHcCoef, out_norm, kT, kN, kEps, hcout, normed, st);
}

// The main model's output matrix and the Markov chain over the first `n` rows (row i is biased by the token before
// it), their tokens and confidences (and proposal distributions when drawing stochastically) to the host.
bool DsparkDrafter::Impl::make_w2_bytes(std::string& err) {
    static const bool on = [] { const char* v = std::getenv("LAB_W2"); return v != nullptr && std::atoi(v) == 8; }();
    if (!on || w2_bytes != nullptr) return true;
    const size_t V = (size_t) main.geo().n_vocab;
    if (!alloc((void**) &w2_scale, V * 4) || !alloc((void**) &w2_bytes, V * kMarkovR)) {
        err = "dspark: no room for the Markov table as bytes (LAB_W2)";
        return false;
    }
    dspark_w2_bytes(w2, (int) V, w2_bytes, w2_scale, st);
    return true;
}

void DsparkDrafter::Impl::run_head(int n, bool draw_stochastic) {
    const size_t V = (size_t) main.geo().n_vocab;
    if (n > 0) {
        after(st, br_st, ev_br[0]);
        dspark_conf_h(conf_w, hcout, kT, n, kN, 1, kT, conf_hp, br_st);
        dspark_markov_stage_w1(w1, dtok, kT + 1, 0, 1, markov_ws, br_st);
    }
    {
        const kernels::PdlScope pdl_h(true, true);
        kernels::native_quantize_q8_1(normed, xq, kN, n, st);
        const void* vp = head_on_main ? main.vhead_proxy() : owned_vproxy;
        if (vp && vhead_ws && kernels::q6k_vhead_supported(kN, (int) V, n)) {
            kernels::q6k_vhead(vp, head.p, xq, logits, kN, (int) V, n, vhead_ws, st);
        } else {
            kernels::native_mmvq(head.type, head.p, xq, logits, kN, (int) V, n, st);
        }
    }
    if (n > 0) after(br_st, st, ev_br[1]);
    static const float least = [] { const char* v = std::getenv("LAB_CHAIN_LEAST"); return v != nullptr ? (float) std::atof(v) : 0.f; }();   // lab
    for (int i = 0; i < n; ++i) {
        const float* chp = conf_hp + (size_t) i * kMarkovR;
        if (w2_bytes != nullptr) {
            if (draw_stochastic && i > 0) dspark_markov_stage_w1(w1, dtok, kT + 1, i, 1, markov_ws, st);
            dspark_markov_bytes(!draw_stochastic && i + 1 < n ? w1 : nullptr, w2_bytes, w2_scale, logits + (size_t) i * V, conf_w + kN, chp, (int) V, dconf, i,
                                least, draw_stochastic ? col : nullptr, dtok + i + 1, dconf + i, markov_ws, st);
            if (draw_stochastic)
                dspark_sample_row(col, (int) V, d_draw_meta, i, dtok + i + 1, d_q_ids + (size_t) i * kDsparkQMax, d_q_p + (size_t) i * kDsparkQMax, sample_ws, st);
            continue;
        }
        if (draw_stochastic) {
            if (i > 0) dspark_markov_stage_w1(w1, dtok, kT + 1, i, 1, markov_ws, st);
            dspark_markov_bias_conf(w2, logits + (size_t) i * V, conf_w + kN, chp, (int) V, col,
                                    dconf + i, markov_ws, st);
            dspark_sample_row(col, (int) V, d_draw_meta, i, dtok + i + 1, d_q_ids + (size_t) i * kDsparkQMax,
                              d_q_p + (size_t) i * kDsparkQMax, sample_ws, st);
        } else {
            dspark_markov_step_greedy(i + 1 < n ? w1 : nullptr, w2, logits + (size_t) i * V, conf_w + kN, chp,
                                      (int) V, dtok + i + 1, dconf + i, markov_ws, st);
        }
    }
    cudaMemcpyAsync(h_out, dtok + 1, (size_t) n * 4, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(h_conf, dconf, (size_t) n * 4, cudaMemcpyDeviceToHost, st);
    if (draw_stochastic) {
        cudaMemcpyAsync(h_q_ids, d_q_ids, (size_t) n * kDsparkQMax * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(h_q_p, d_q_p, (size_t) n * kDsparkQMax * sizeof(float), cudaMemcpyDeviceToHost, st);
    }
}

// Batched stage pre-attention over `S * kT` rows (graph-capturable: independent of per-slot ring pointers).
void DsparkDrafter::Impl::run_stage_pre_attn_batch(int S, int l) {
    const int rows = S * kT;
    const Stage& s = stage[l];
    HcArgs hca;
    hca.n_embd = kN;
    hca.rms_eps = kEps;
    hca.hc_eps = 1e-6f;
    hca.sinkhorn_iters = 20;
    after(st, br_st, ev_br[0]);
    hc_mixes(x, s.hc_attn_fn, s.hc_attn_scale, s.hc_attn_base, rows, hca, hc_ws, coef_a, br_st);
    {
        const kernels::PdlScope pdl_pre(true, true);
        if (l == 0) {
            rms_norm_rows(cur, s.attn_norm, rows, kN, kEps, normed, st);
        } else {
            hc_pre_rms_norm(x, coef_f[(l - 1) & 1], kHcCoef, s.attn_norm, rows, kN, kEps, nullptr, normed, st);
        }
        kernels::native_quantize_q8_1(normed, xq, kN, rows, st);
        after(st, br_st, ev_br[0]);
        {
            const kernels::PdlScope pdl_br(true, true);
            kernels::native_mmvq(s.wkv.type, s.wkv.p, xq, kvraw, kN, kLatent, rows, br_st);
            dspark_kv_rope(kvraw, s.kv_norm, dpos_b, rows, kEps, freq, blockkv, nullptr, 0, br_st);
        }
        QPathWeights qw{s.wq_a.p, s.wq_a.type, s.q_norm, s.wq_b.p, s.wq_b.type, kEps};
        q_path(xq, qw, rows, dpos_b, rope, xq2, qr, q, st);
    }
    after(br_st, st, ev_br[1]);
}

// Batched stage post-attention + FFN over `S * kT` rows (graph-capturable).
void DsparkDrafter::Impl::run_stage_post_ffn_batch(int S, int l) {
    const int rows = S * kT;
    const Stage& s = stage[l];
    HcArgs hca;
    hca.n_embd = kN;
    hca.rms_eps = kEps;
    hca.hc_eps = 1e-6f;
    hca.sinkhorn_iters = 20;
    RouterArgs ra;
    ra.n_expert = s.n_exp;
    ra.n_embd = kN;
    ra.k = kUsed;
    ra.weight_scale = 1.5f;
    AttnOutWeights ow{s.wo_a.p, s.wo_a.type, s.wo_b.p, s.wo_b.type};
    const kernels::PdlScope pdl_post_attn(true, true);
    attn_out_q8(xq, ow, rows, xq, oa, attn_o, st);
    hc_post(attn_o, x, coef_a, kHcCoef, rows, kN, x2, st);

    after(st, br_st, ev_br[0]);
    {
        const kernels::PdlScope pdl_off(false);
        hc_mixes(x2, s.hc_ffn_fn, s.hc_ffn_scale, s.hc_ffn_base, rows, hca, hc_ws, coef_f[l & 1], br_st);
    }
    hc_pre_rms_norm(x2, coef_a, kHcCoef, s.ffn_norm, rows, kN, kEps, nullptr, normed, st);
    router(normed, s.router, s.router_bias, rows, ra, rlogits, ids, rw, st);
    kernels::native_quantize_q8_1(normed, sh_q1, kN, rows, st);
    after(st, br_st, ev_br[0]);
    const int32_t* live_ptr = l == kStages - 1 ? dlive_b : nullptr;
    const int live_stride = l == kStages - 1 ? kT : 0;
    dspark_moe_group(ids, rows, kUsed, live_ptr, live_stride, moe_gws, st);
    dspark_moe_gate_up_grouped(s.gate_exps.p, s.up_exps.p, kN, kFF, sh_q1, moe_gws, rows * kUsed, 10.f, moe_hq, st);
    dspark_moe_down_grouped(s.down_exps.p, kFF, kN, moe_hq, moe_gws, rows * kUsed, live_ptr != nullptr, moe_d, st);
    {
        const kernels::PdlScope pdl_sh(true, true);
        if (s.sh_gate.type == 46 && s.sh_up.type == 46) {
            kernels::native_mxfp8_mmvq_pair(s.sh_gate.p, s.sh_up.p, sh_q1, sh_g, sh_u, kN, kFF, rows, br_st);
        } else {
            kernels::native_mmvq(s.sh_gate.type, s.sh_gate.p, sh_q1, sh_g, kN, kFF, rows, br_st);
            kernels::native_mmvq(s.sh_up.type, s.sh_up.p, sh_q1, sh_u, kN, kFF, rows, br_st);
        }
        kernels::swiglu_clamped_q8_1(sh_g, sh_u, 10.f, sh_q2, (int64_t) rows * kFF, br_st);
        kernels::native_mmvq(s.sh_down.type, s.sh_down.p, sh_q2, sh_out, kFF, kN, rows, br_st);
    }
    after(br_st, st, ev_br[1]);
    dspark_moe_combine(moe_d, rw, sh_out, rows, kUsed, kN, ffn_sum, st);
    hc_post(ffn_sum, x2, coef_f[l & 1], kHcCoef, rows, kN, x, st);
}

// One of the four graph-captured body segments around the three per-stage ragged sparse_mqa_batch launches.
void DsparkDrafter::Impl::run_body_batch_seg(int S, int seg) {
    const int rows = S * kT;
    if (seg == 0) {
        dspark_block_inputs_batch(h_meta_b_dev, kMetaUpload, S, h_emb_b_dev, x_mask, kN, kT, dmeta_b, dpos_b,
                                  dsel_b, dlive_b, dtok_b, x, cur, st);
        run_stage_pre_attn_batch(S, 0);
    } else if (seg < kStages) {
        run_stage_post_ffn_batch(S, seg - 1);
        run_stage_pre_attn_batch(S, seg);
    } else {
        run_stage_post_ffn_batch(S, kStages - 1);
        hc_pre_rms_norm(x, coef_f[(kStages - 1) & 1], kHcCoef, out_norm, rows, kN, kEps, hcout, normed, st);
    }
}

// Ragged multi-window sparse MQA for stage `l` over `S` active windows without moving rings.
void DsparkDrafter::Impl::run_mqa_batch(int S, int l, const DsparkBatchItem* items) {
    MqaBatchArgs a;
    a.n_rows = S * kT;
    a.n_segs = S;
    a.pos_stride = kT;
    a.win_cap = kWindowSlots;
    a.win_type = LatentType::F16;
    a.comp_type = LatentType::F32;
    a.n_sel = kT;
    a.q = q;
    a.sel = dsel_b;
    a.sinks = stage[l].sinks;
    a.qpos = dpos_b;
    a.rope = rope;
    a.xq_out = xq;
    for (int s = 0; s < S; ++s) {
        a.seg[s].win = ring_of(items[s].window, l);
        a.seg[s].comp = blockkv + (size_t) s * kT * kLatent;
        a.seg[s].dpos = dmeta_b + (size_t) s * kMetaUpload;
        for (int t = 0; t < kT; ++t) {
            a.row_seg[s * kT + t] = (uint8_t) s;
            a.row_local[s * kT + t] = (uint8_t) t;
        }
    }
    sparse_mqa_batch(a, mws_rows, mws, st);
}

// Batched LM head + Markov chain + confidence + argmax/sample over `S` slots and `n` draft steps.
void DsparkDrafter::Impl::run_head_batch(int S, int n, bool draw_stochastic) {
    const size_t V = (size_t) main.geo().n_vocab;
    const int total_n = S * n;
    if (n > 0) {
        after(st, br_st, ev_br[0]);
        dspark_conf_h(conf_w, hcout, kT, n, kN, S, kT, conf_hp, br_st);
        dspark_markov_stage_w1(w1, dtok_b, kT + 1, 0, S, markov_ws, br_st);
    }
    {
        const kernels::PdlScope pdl_h(true, true);
        const float* head_in = normed;
        if (n < kT) {
            dspark_compact_rows(normed, S, kT, n, kN, cur, st);
            head_in = cur;
        }
        kernels::native_quantize_q8_1(head_in, xq, kN, total_n, st);
        const void* vp = head_on_main ? main.vhead_proxy() : owned_vproxy;
        if (vp && vhead_ws && kernels::q6k_vhead_supported(kN, (int) V, total_n)) {
            kernels::q6k_vhead(vp, head.p, xq, logits, kN, (int) V, total_n, vhead_ws, st);
        } else {
            kernels::native_mmvq(head.type, head.p, xq, logits, kN, (int) V, total_n, st);
        }
    }
    if (n > 0) after(br_st, st, ev_br[1]);
    for (int i = 0; i < n; ++i) {
        if (draw_stochastic) {
            if (i > 0) dspark_markov_stage_w1(w1, dtok_b, kT + 1, i, S, markov_ws, st);
            dspark_markov_bias_conf_batch(w2, logits, conf_w + kN, conf_hp, i, (int) V, S, n, kT,
                                          col, dconf, markov_ws, st);
            dspark_sample_batch(col, (int) V, d_draw_meta, i, S, dtok_b, kT + 1, n, d_q_ids, d_q_p, sample_ws, st);
        } else {
            dspark_markov_step_greedy_batch(i + 1 < n ? w1 : nullptr, w2, logits, conf_w + kN, conf_hp, dtok_b,
                                            kT + 1, i, (int) V, S, n, kT, dconf, markov_ws, st);
        }
    }
    cudaMemcpyAsync(h_out_b, dtok_b, (size_t) S * (kT + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(h_conf_b, dconf, (size_t) S * kT * sizeof(float), cudaMemcpyDeviceToHost, st);
    if (draw_stochastic) {
        cudaMemcpyAsync(h_q_ids_b, d_q_ids, (size_t) total_n * kDsparkQMax * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(h_q_p_b, d_q_p, (size_t) total_n * kDsparkQMax * sizeof(float), cudaMemcpyDeviceToHost, st);
    }
}

}  // namespace basalt::models::deepseek41
