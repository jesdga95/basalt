// src/models/ernie55/dspark_draft.cpp - the DSpark drafter's draft passes: begin, end and the one-call draft.
#include "models/ernie55/dspark.hpp"
#include "models/ernie55/dspark_internal.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/log.hpp"
#include "basalt/models/ernie55/kernels.hpp"
#include "basalt/platform/clock.hpp"
#include "models/ernie55/model.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <string_view>
#include <vector>

namespace basalt::models::ernie55 {

bool ErnieDsparkDrafter::draft_begin(int w, int32_t anchor, int64_t pos, int n_out, void* caller_stream,
                                     std::string& err) {
    // one draft at a time: the markov chain's staging (h_tok, d_me, the argmax scratch) is single-tenant. A driver
    // that abandoned a round between begin and end gets that chain finished into a throwaway first — the drafts die
    // with the round nobody read, and the drafter recovers on its own.
    if (p_->pending_n_gen > 0) {
        DsparkDraft abandoned;
        if (!draft_end(abandoned, {}, err)) return false;
    }
    if (w < 0 || w >= (int) p_->windows.size()) {
        err = "ernie55 dspark: invalid window";
        return false;
    }
    core::OnDevice here(p_->device);

    // Order DSpark stream after caller_stream (e.g. inject_device)
    if (caller_stream && caller_stream != (void*) p_->stream) {
        if (!ck(cudaEventRecord(p_->sync_ev, (cudaStream_t) caller_stream), "record sync_ev", err) ||
            !ck(cudaStreamWaitEvent(p_->stream, p_->sync_ev, 0), "wait sync_ev", err))
            return false;
    }

    const auto t_start = std::chrono::steady_clock::now();
    // the block holds the drafts asked for, not the whole trained block: the rows past them change little in the
    // drafts and every row's experts are read from RAM
    const int n_gen = std::clamp(n_out, 1, p_->dp.block_size);
    const int B = n_gen;
    const int H = p_->g.n_embd;
    const auto& g = p_->g;
    const auto& win = p_->windows[(size_t) w];

    // Prepare block input tokens [anchor, noise, ..., noise] and positions [pos, pos+1, ..., pos+B-1]
    int32_t h_pos[kDsparkBlock];
    for (int r = 0; r < B; ++r) {
        const int32_t tok = (r == 0) ? anchor : p_->dp.noise_token_id;
        h_pos[r] = (int32_t) (pos + r);
        if (!p_->main->embedding_row(tok, p_->h_emb + (size_t) r * H)) {
            err = "ernie55 dspark: token id out of range";
            return false;
        }
    }
    cudaMemcpyAsync(p_->d_pos, h_pos, (size_t) B * sizeof(int32_t), cudaMemcpyHostToDevice, p_->stream);
    cudaMemcpyAsync(p_->d_x_in, p_->h_emb, (size_t) B * (size_t) H * sizeof(float), cudaMemcpyHostToDevice, p_->stream);
    broadcast_streams(p_->d_x_in, B, H, p_->d_res_a, p_->stream);

    float* res = p_->d_res_a;
    float* res_next = p_->d_res_b;
    const int64_t eff_pos0 = std::min(pos, win.ctx_end);

    for (int s = 0; s < p_->dp.n_stages; ++s) {
        // ---- Attention sublayer (SWA + bidirectional block) ----
        const DevTensor *hc_fn = p_->req(s, "hc_attn_fn.weight", err),
                        *hc_sc = p_->req(s, "hc_attn_scale.weight", err),
                        *hc_bs = p_->req(s, "hc_attn_base.weight", err),
                        *anorm = p_->req(s, "attn_norm.weight", err),
                        *qa = p_->req(s, "attn_q_a.weight", err),
                        *qan = p_->req(s, "attn_q_a_norm.weight", err),
                        *qb = p_->req(s, "attn_q_b.weight", err),
                        *wkv = p_->req(s, "attn_kv.weight", err),
                        *kvn = p_->req(s, "attn_kv_a_norm.weight", err),
                        *asink = p_->req(s, "attn_sinks.weight", err),
                        *vha_m = p_->req(s, "attn_vha_mix.weight", err),
                        *agate = p_->req(s, "attn_gate.weight", err),
                        *oa = p_->req(s, "attn_output_a.weight", err),
                        *ob = p_->req(s, "attn_output_b.weight", err);
        if (!hc_fn || !hc_sc || !hc_bs || !anorm || !qa || !qan || !qb || !wkv || !kvn || !asink || !vha_m || !agate ||
            !oa || !ob)
            return false;

        {   // the fused decode sequence, as the main model's windows run it (session_forward.cpp): one launch for the mixes,
            // the pre and the norm, and one for the q_a and kv_a products off the one quantization
            kernels::PdlScope pdl(true, true);   // ends before the stage's host syncs
            mhc_pre_norm(res, (const float*) hc_fn->ptr, (const float*) hc_sc->ptr, (const float*) hc_bs->ptr, B, H,
                         g.rms_eps, g.hc_eps, g.sinkhorn_iters, (const float*) anorm->ptr, g.rms_eps, p_->d_mhc_ws,
                         p_->d_mhc_cnt, p_->d_mhc_coef, p_->d_x_norm, p_->d_xq, p_->stream);
        {
            const Q8xMat pre[2] = {{qa->ptr, p_->d_xq, p_->d_qr, g.hca_q_lora},
                                   {wkv->ptr, p_->d_xq, p_->d_kv, g.hca_head_dim}};
            q8_mmvq(pre, 2, H, B, p_->stream);
        }
        rms_norm_q8(p_->d_qr, (const float*) qan->ptr, B, g.hca_q_lora, g.rms_eps, nullptr, p_->d_xq, p_->stream);
        {
            const Q8xMat qg[2] = {{qb->ptr, p_->d_xq, p_->d_q, g.hca_heads * g.hca_head_dim},
                                  {agate->ptr, p_->d_xq, p_->d_gate, g.hca_o_groups * g.hca_o_lora}};
            q8_mmvq(qg, 2, g.hca_q_lora, B, p_->stream);
        }
        hca_q_rope(p_->d_q, p_->d_pos, B, g.hca_heads, g.hca_head_dim, g.rms_eps, p_->rope, p_->stream);
        hca_kv_norm_rope(p_->d_kv, (const float*) kvn->ptr, p_->d_pos, B, g.hca_head_dim, g.rms_eps, p_->rope,
                         p_->d_kv, p_->stream);

        dspark_swa_block_attn(p_->d_q, win.ctx_ring[(size_t) s], p_->d_kv, (const float*) asink->ptr, eff_pos0,
                              win.ctx_start, B, g.hca_heads, g.hca_head_dim, p_->dp.window, kDsparkWinCap,
                              p_->d_attn_o, p_->stream);
        // the post, the split and the quantizations in one launch, the eight group products off one xq, the merge,
        // the gate and the quantization in one (as the main model's windows: session_forward.cpp's fused HCA path)
        const int hpg = g.hca_heads / g.hca_o_groups;
        const int gin = hpg * g.hca_head_dim;
        const int gout = g.hca_o_lora;
        const size_t oa_grp_bytes = (size_t) gout * (size_t) (gin / 32) * 34;
        const int G = g.hca_o_groups;
        const size_t col = kernels::native_q8_1_bytes(gin, 1);
        hca_post_rope_q8(p_->d_attn_o, (const float*) vha_m->ptr, p_->d_pos, B, g.hca_heads, g.hca_head_dim, hpg,
                         p_->rope, p_->d_xq, p_->stream);
        {
            Q8xMat og[kQ8xMats];
            for (int grp = 0; grp < G; ++grp)   // the products into d_q, free here
                og[grp] = {(uint8_t*) oa->ptr + (size_t) grp * oa_grp_bytes, (uint8_t*) p_->d_xq + (size_t) grp * B * col,
                           p_->d_q + (size_t) grp * B * gout, gout};
            q8_mmvq(og, G, gin, B, p_->stream);
        }
        merge_gate_q8(p_->d_q, p_->d_gate, B, G, gout, p_->d_xq, p_->stream);
        {
            const Q8xMat o{ob->ptr, p_->d_xq, p_->d_sub_out, H};
            q8_mmvq(&o, 1, g.hca_o_groups * g.hca_o_lora, B, p_->stream);
        }
        }   // the attention's PdlScope, ahead of any sync

        mhc_post(p_->d_sub_out, res, p_->d_mhc_coef, kHcCoef, B, H, res_next, p_->stream);
        std::swap(res, res_next);

        // ---- Latent MoE sublayer (final stage only needs the n_gen rows that reach the LM head!) ----
        const int Bm = (s == p_->dp.n_stages - 1) ? n_gen : B;
        const DevTensor *fh_fn = p_->req(s, "hc_ffn_fn.weight", err),
                        *fh_sc = p_->req(s, "hc_ffn_scale.weight", err),
                        *fh_bs = p_->req(s, "hc_ffn_base.weight", err),
                        *fnorm = p_->req(s, "ffn_norm.weight", err),
                        *rg = p_->req(s, "ffn_gate_inp.weight", err),
                        *rb = p_->req(s, "exp_probs_b.bias", err),
                        *rs = p_->req(s, "exp_probs_scale.weight", err),
                        *ld = p_->req(s, "ffn_routed_down.weight", err),
                        *ln = p_->req(s, "ffn_latent_norm.weight", err),
                        *lu = p_->req(s, "ffn_routed_up.weight", err),
                        *sg = p_->req(s, "ffn_gate_shexp.weight", err),
                        *su = p_->req(s, "ffn_up_shexp.weight", err),
                        *sd = p_->req(s, "ffn_down_shexp.weight", err);
        if (!fh_fn || !fh_sc || !fh_bs || !fnorm || !rg || !rb || !rs || !ld || !ln || !lu || !sg || !su || !sd)
            return false;

        {   // the same fused pre into the one quantization, then the router, then latent-down, the hint and the
            // shared expert's gate and up all reading it (nothing between them writes it)
            kernels::PdlScope pdl(true, true);   // ends before the stage's host syncs
            mhc_pre_norm(res, (const float*) fh_fn->ptr, (const float*) fh_sc->ptr, (const float*) fh_bs->ptr, Bm, H,
                         g.rms_eps, g.hc_eps, g.sinkhorn_iters, (const float*) fnorm->ptr, g.rms_eps, p_->d_mhc_ws,
                         p_->d_mhc_cnt, p_->d_mhc_coef, p_->d_x_norm, p_->d_xq, p_->stream);

        if (rg->type == kTypeBF16)
            kernels::bf16_gemv_fp32_mmvf_cols(p_->d_x_norm, (const uint16_t*) rg->ptr, p_->d_rlogits, H, 2 * g.n_expert, Bm,
                                              p_->stream);
        else
            p_->matmul_f32_on((const float*) rg->ptr, p_->d_x_norm, p_->d_rlogits, H, 2 * g.n_expert, Bm, p_->cublas);
        split_sigmoid_route(p_->d_rlogits, (const float*) rb->ptr, (const float*) rs->ptr, Bm, g.n_expert, kDraftTopK,
                            g.norm_topk_prob, p_->d_exp_ids, p_->d_exp_w, p_->stream);

        // The routed experts' inputs to the host first, then the next stage's hint, then the shared expert, which the
        // card runs while the host computes the routed experts
        {
            const Q8xMat l{ld->ptr, p_->d_xq, p_->d_x_lat, g.n_latent};
            q8_mmvq(&l, 1, H, Bm, p_->stream);
        }
        p_->begin_stage(Bm);
        kernels::pdl_state().plain = 1;
        if (s + 1 < p_->dp.n_stages && !p_->hint_stage(s, p_->d_x_norm, Bm, err)) return false;
        kernels::pdl_state().plain = 1;
        {
            const Q8xMat sh[2] = {{sg->ptr, p_->d_xq, p_->d_ff_g, g.n_ff_exp},
                                  {su->ptr, p_->d_xq, p_->d_ff_u, g.n_ff_exp}};
            q8_mmvq(sh, 2, H, Bm, p_->stream);
        }
        situ_glu_q8(p_->d_ff_g, p_->d_ff_u, Bm, g.n_ff_exp, g.gate_softcap, g.up_softcap, p_->d_xq, p_->stream);
        {
            const Q8xMat s_{sd->ptr, p_->d_xq, p_->d_sub_out, H};
            q8_mmvq(&s_, 1, g.n_ff_exp, Bm, p_->stream);
        }
        }   // the shared expert's PdlScope, ahead of the experts' host sync
        if (!p_->run_stage_experts(s, Bm, err)) return false;

        // the experts' weighted sum, the latent norm and its quantization in one launch, up reading it
        {
            kernels::PdlScope pdl2(true, true);
            rms_norm_q8(p_->d_exp_out, (const float*) ln->ptr, Bm, g.n_latent, g.rms_eps, nullptr, p_->d_xq, p_->stream,
                        p_->d_exp_w, kDraftTopK);
            {
                const Q8xMat u{lu->ptr, p_->d_xq, p_->d_routed_out, H};
                q8_mmvq(&u, 1, g.n_latent, Bm, p_->stream);
            }
            mhc_post(p_->d_sub_out, res, p_->d_mhc_coef, kHcCoef, Bm, H, res_next, p_->stream, p_->d_routed_out);
        }   // and the mhc_post's scope too
        std::swap(res, res_next);
    }

    // ---- Final contraction, the confidence's head side and the LM head; the markov chain follows in draft_end ----
    const DevTensor *hfn = p_->req("hc_head_fn.weight", err),
                    *hsc = p_->req("hc_head_scale.weight", err),
                    *hbs = p_->req("hc_head_base.weight", err),
                    *onorm = p_->req("output_norm.weight", err),
                    *conf_w = p_->req("conf_proj.weight", err);
    const DevTensor* head = p_->main->tensor("output.weight");
    if (!hfn || !hsc || !hbs || !onorm || !conf_w) return false;
    if (!head) {
        err = "ernie55 dspark: main model missing output.weight";
        return false;
    }

    mhc_contract(res, (const float*) hfn->ptr, (const float*) hsc->ptr, (const float*) hbs->ptr, n_gen, H, g.rms_eps,
                 g.hc_eps, p_->d_mhc_ws, p_->d_mhc_coef, p_->d_hcout, p_->stream);
    // each row's head side of its confidence, on its way to the host beside the LM head's matmul
    dspark_conf_h((const float*) conf_w->ptr, p_->d_hcout, n_gen, H, p_->d_conf_h, p_->stream);
    cudaMemcpyAsync(p_->h_conf_h, p_->d_conf_h, (size_t) n_gen * sizeof(float), cudaMemcpyDeviceToHost, p_->stream);
    cudaEventRecord(p_->conf_h_ev, p_->stream);

    if (head->type == kTypeQ8_0) {
        rms_norm_q8(p_->d_hcout, (const float*) onorm->ptr, n_gen, H, g.rms_eps, nullptr, p_->d_xq, p_->stream);
        const Q8xMat m{head->ptr, p_->d_xq, p_->d_base_logits, g.n_vocab};
        q8_mmvq(&m, 1, H, n_gen, p_->stream);
    } else {
        kernels::rms_norm_rows(p_->d_hcout, (const float*) onorm->ptr, n_gen, H, g.rms_eps, p_->d_hnorm, p_->stream);
        kernels::bf16_gemv_fp32_mmvf_cols(p_->d_hnorm, (const uint16_t*) head->ptr, p_->d_base_logits, H, g.n_vocab,
                                          n_gen, p_->stream);
    }

    // the chain waits for the host: the rows above are still running while the caller works
    p_->pending_n_gen = n_gen;
    p_->pending_w = w;
    p_->pending_anchor = anchor;
    p_->pending_t_start = t_start;
    return true;
}

bool ErnieDsparkDrafter::draft_end(DsparkDraft& out, const std::function<bool(const float*, int, int)>& need,
                                   std::string& err) {
    const int n_gen = p_->pending_n_gen;
    out.n = 0;
    if (n_gen <= 0) {
        err = "ernie55 dspark: draft_end without a pending draft_begin";
        return false;
    }
    p_->pending_n_gen = 0;
    p_->pending_w = -1;
    core::OnDevice here(p_->device);

    const auto& g = p_->g;
    const DevTensor *mw2 = p_->req("markov_w2.weight", err), *mmr = p_->main->tensor("output_multimax_ranges"),
                    *mmt = p_->main->tensor("output_multimax_ts");
    if (!mw2) return false;
    if (!mmr || !mmt) {
        err = "ernie55 dspark: main model missing multimax tensors";
        return false;
    }

    // ---- Autoregressive Markov chain + multimax: the confidences are the host's own ----
    const int rank = p_->dp.markov_rank;
    if (!ck(cudaEventSynchronize(p_->conf_h_ev), "conf_h sync", err)) return false;
    int32_t prev = p_->pending_anchor;
    for (int i = 0; i < n_gen; ++i) {
        if (prev < 0 || prev >= g.n_vocab) {
            err = "ernie55 dspark: markov prev token out of range";
            return false;
        }
        const uint16_t* w1_row = p_->markov_w1.data() + (size_t) prev * (size_t) rank;
        for (int j = 0; j < rank; ++j) p_->h_me[j] = kernels::f32_from_bf16(w1_row[j]);
        double tot = (double) p_->h_conf_h[i];
        for (int j = 0; j < rank; ++j) tot += (double) p_->h_conf_w_tail[j] * (double) p_->h_me[j];
        out.conf[i] = (float) (1.0 / (1.0 + std::exp(-tot)));
        if (need && !need(out.conf, i, n_gen)) break;   // no window would verify it: not even a launch

        cudaMemcpyAsync(p_->d_me, p_->h_me, (size_t) rank * sizeof(float), cudaMemcpyHostToDevice, p_->stream);
        if (mw2->type == kTypeQ8_0) {
            dspark_markov_q8_multimax_argmax(p_->d_base_logits + (size_t) i * g.n_vocab, mw2->ptr, p_->d_me,
                                             (const float*) mmr->ptr, (const float*) mmt->ptr, g.n_vocab, rank,
                                             p_->d_amax_v, p_->d_amax_i, p_->d_tok, p_->stream);
        } else {
            p_->matmul_q8_on(mw2, p_->d_me, p_->d_mbias, rank, g.n_vocab, 1, p_->stream);
            dspark_markov_multimax_argmax(p_->d_base_logits + (size_t) i * g.n_vocab, p_->d_mbias,
                                          (const float*) mmr->ptr, (const float*) mmt->ptr, g.n_vocab, p_->d_amax_v,
                                          p_->d_amax_i, p_->d_tok, p_->stream);
        }
        cudaMemcpyAsync(p_->h_tok, p_->d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, p_->stream);
        if (!ck(cudaStreamSynchronize(p_->stream), "markov step sync", err)) return false;

        out.token[i] = prev = *p_->h_tok;
        ++out.n;
    }
    if (auto& st = p_->main->shared_tier(); st.tier && st.tier->pool()) st.tier->pool()->warm_stop();   // the windows' pool
    ++p_->n_blocks;
    p_->total_draft_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - p_->pending_t_start).count();
    return true;
}

bool ErnieDsparkDrafter::draft(int w, int32_t anchor, int64_t pos, int n_out, void* caller_stream, DsparkDraft& out,
                               std::string& err) {
    return draft_begin(w, anchor, pos, n_out, caller_stream, err) && draft_end(out, {}, err);
}

}  // namespace basalt::models::ernie55
