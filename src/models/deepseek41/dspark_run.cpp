// src/models/deepseek41/dspark_run.cpp - the drafter's body, head and batched stage passes.
#include "models/deepseek41/dspark_internal.hpp"
#include "basalt/kernels/pdl.hpp"

#include <utility>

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
        if (s.router_all) {
            RouterArgs all = ra;
            all.n_expert = kExperts;
            router(normed, s.router_all, s.bias_all, kT, all, want_logits, want_ids, want_w, st);
            copy_words(want_ids, d_want + (size_t) l * batch_cap * kT * kUsed, kT * kUsed, st);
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

void DsparkDrafter::Impl::swap_note(int slots, const int* live_rows) {
    const size_t want_stride = (size_t) batch_cap * kT * kUsed;
    for (int l = 0; l < kStages; ++l) {
        for (float& v : want[l]) v *= kWantDecay;
        bool in[kExperts] = {};
        for (const int e : held[l]) in[e] = true;
        for (int s = 0; s < slots; ++s) {
            const int rows = l == kStages - 1 ? live_rows[s] : kT;   // the last stage's other rows feed nothing
            for (int i = 0; i < rows * kUsed; ++i) {
                const size_t at = (size_t) l * want_stride + (size_t) s * kT * kUsed + (size_t) i;
                if (const int e = h_want[at]; e >= 0 && e < kExperts) {
                    want[l][e] += 1.f;
                    ++wanted;
                    wanted_held += in[e];
                }
            }
        }
    }
}

void DsparkDrafter::Impl::swap_apply() {
    if (swap_stage < 0 || !swap_in.idle()) return;
    Stage& s = stage[swap_stage];
    const int l = swap_stage;
    swap_stage = -1;
    if (!swap_in.wait()) {
        basalt::log::warn("basalt deepseek41", "drafter: an expert's read failed; its experts stay as they are");
        swap_fd = -2;
        return;
    }
    (void) swap_in.order(st);
    void* to[3] = {s.gate_exps.p, s.up_exps.p, s.down_exps.p};
    for (int k = 0; k < 3; ++k)
        cudaMemcpyAsync((uint8_t*) to[k] + (size_t) swap_slot * piece_bytes[k], swap_in.data() + swap_to[k] + swap_skip[k], piece_bytes[k], cudaMemcpyDeviceToDevice, st);
    cudaMemcpyAsync(s.router + (size_t) swap_slot * kN, s.router_all + (size_t) swap_expert * kN, (size_t) kN * 4, cudaMemcpyDeviceToDevice, st);
    cudaMemcpyAsync(s.router_bias + swap_slot, s.bias_all + swap_expert, 4, cudaMemcpyDeviceToDevice, st);
    held[l][(size_t) swap_slot] = swap_expert;
    swap_moved = true;
    ++swaps;
}

// Once the block was launched. A block whose launch follows copies out of the landing place may still be reading it: the
// next read starts a block later (draft_end waits for the stream in between).
void DsparkDrafter::Impl::swap_start() {
    if (std::exchange(swap_moved, false) || swap_fd == -2 || swap_stage >= 0) return;
    if (swap_fd == -1) {
        std::string why;
        swap_fd = platform::open_fd_around_cache(pack_path);
        const uint64_t room = ((piece_bytes[0] + piece_bytes[1] + piece_bytes[2] + 3 * 8192) / (2u << 20) + 1) * (2u << 20);
        if (swap_fd < 0 || !swap_in.open(main.tiers().drive_map, pack_path, swap_fd, room, why)) {
            basalt::log::warn("basalt deepseek41", "drafter: its experts stay as they are: %s", why.c_str());
            swap_fd = -2;
            return;
        }
        basalt::log::info("basalt deepseek41", "drafter: its experts follow the text, read straight to the card");
    }
    float best = kSwapMargin;
    for (int l = 0; l < kStages; ++l) {
        bool in[kExperts] = {};
        for (const int e : held[l]) in[e] = true;
        int out = -1, slot = 0;
        for (int e = 0; e < kExperts; ++e) if (!in[e] && (out < 0 || want[l][e] > want[l][out])) out = e;
        for (int i = 1; i < (int) held[l].size(); ++i) if (want[l][held[l][(size_t) i]] < want[l][held[l][(size_t) slot]]) slot = i;
        if (out >= 0 && want[l][out] - want[l][held[l][(size_t) slot]] > best) {
            best = want[l][out] - want[l][held[l][(size_t) slot]];
            swap_stage = l;
            swap_slot = slot;
            swap_expert = out;
        }
    }
    if (swap_stage < 0) return;
    core::CardReads::Blob b[3];
    uint64_t at = 0;
    for (int k = 0; k < 3; ++k) {
        const uint64_t off = piece_at[swap_stage][k] + (uint64_t) swap_expert * piece_bytes[k];
        swap_skip[k] = off % 512;
        swap_to[k] = at;
        b[k] = {off - swap_skip[k], (swap_skip[k] + piece_bytes[k] + 511) / 512 * 512, at};
        at = (at + b[k].bytes + 4095) / 4096 * 4096;
    }
    swap_in.start(b, 3);
}

// The main model's output matrix and the Markov chain over the first `n` rows (row i is biased by the token before
// it), their tokens and confidences (and proposal distributions when drawing stochastically) to the host.
void DsparkDrafter::Impl::run_head(int n, bool draw_stochastic) {
    const size_t V = (size_t) main.geo().n_vocab;
    if (n > 0) {
        after(st, br_st, ev_br[0]);
        dspark_conf_h(conf_w, hcout, kT, n, kN, 1, kT, conf_hp, br_st);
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
    const int32_t* tok0 = dtok;   // [0] = anchor, [i + 1] = the token of row i
    for (int i = 0; i < n; ++i) {
        const float* chp = conf_hp + (size_t) i * kMarkovR;
        if (draw_stochastic) {
            dspark_markov_bias_conf(w1, w2, logits + (size_t) i * V, conf_w + kN, chp, tok0 + i, (int) V, col,
                                    dconf + i, st);
            dspark_sample_row(col, (int) V, d_draw_meta, i, dtok + i + 1, d_q_ids + (size_t) i * kDsparkQMax,
                              d_q_p + (size_t) i * kDsparkQMax, sample_ws, st);
        } else {
            dspark_markov_step_greedy(w1, w2, logits + (size_t) i * V, conf_w + kN, chp, tok0 + i, (int) V,
                                      dtok + i + 1, dconf + i, markov_ws, st);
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
    if (s.router_all) {   // every row, not just the slots the held experts serve: the swap bookkeeping follows the text
        RouterArgs all = ra;
        all.n_expert = kExperts;
        router(normed, s.router_all, s.bias_all, rows, all, want_logits, want_ids, want_w, st);
        copy_words(want_ids, d_want + (size_t) l * batch_cap * kT * kUsed, rows * kUsed, st);
    }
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
            dspark_markov_bias_conf_batch(w1, w2, logits, conf_w + kN, conf_hp, dtok_b, kT + 1, i, (int) V, S, n, kT,
                                          col, dconf, st);
            dspark_sample_batch(col, (int) V, d_draw_meta, i, S, dtok_b, kT + 1, n, d_q_ids, d_q_p, sample_ws, st);
        } else {
            dspark_markov_step_greedy_batch(w1, w2, logits, conf_w + kN, conf_hp, dtok_b, kT + 1, i, (int) V, S, n, kT,
                                            dconf, markov_ws, st);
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
