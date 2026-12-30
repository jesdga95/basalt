// src/models/xing41/forward_mtp.cpp - Layer-45 MTP speculative drafter & exact KV/Indexer cache maintenance.
//
// Xing4.1-Flash's Layer 45 is a complete MLA-DSA + MoE transformer block with its own full Lightning Indexer
// and 256 routed experts (stored in the optional `mtp` section of the pack).
//
// Key zero-overhead insight:
//   For every verified token pair (h_main[p-1], token[p]), Layer 45's KV and Indexer K cache at cell `p-1`
//   depend ONLY on `eh_proj([enorm(emb[p]), hnorm(h_main[p-1])])` — never on earlier Layer-45 attention or MoE
//   outputs! Thus `mtp_update_cache` populates Layer 45's exact KV & Indexer caches during prefill and decode
//   without running attention or MoE (~8 ms for 8,192 prompt tokens, 0 extra prefill VRAM), while `draft_chain`
//   runs full Layer-45 MLA-DSA + MoE + shared_head_norm + shared lm_head for T=1 chained drafting (--spec 2..4).
#include "models/xing41/forward.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "models/xing41/cache.hpp"
#include "models/xing41/kernels/mla_dsa.hpp"
#include "models/xing41/model.hpp"
#include "models/xing41/session.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <string>

namespace basalt::models::xing41 {
namespace {

constexpr int kMtpKeep = kExpertRows;
constexpr int kMtpStripe = 64;
constexpr float kMtpChainMinConf = 0.02f;

bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("xing41 mtp: ") + what + " failed: " + cudaGetErrorString(e);
    return false;
}

}  // namespace

const float* XingForward::mtp_f32(const char* name, std::string& err) {
    const DevTensor* t = model_.tensor(name);
    if (!t || !t->ptr) {
        err = std::string("xing41 mtp: missing tensor ") + name;
        return nullptr;
    }
    if (t->type != 0) {
        err = std::string("xing41 mtp: tensor ") + name + " expected F32";
        return nullptr;
    }
    return static_cast<const float*>(t->ptr);
}

bool XingForward::init_mtp(std::string& err) {
    const int E = geo_.n_embd;
    const size_t emb_b = (size_t) kMtpStripe * (size_t) E * sizeof(float);
    const size_t cat_b = (size_t) kMtpStripe * 2u * (size_t) E * sizeof(float);
    const size_t cur_b = (size_t) kMtpStripe * (size_t) E * sizeof(float);
    const size_t log_b = (size_t) geo_.n_vocab * sizeof(float);
    const size_t pos_b = (size_t) kMtpStripe * sizeof(int32_t);
    const size_t xq_b = kernels::native_q8_1_bytes(E, 1);
    const size_t scr_b = std::max(kernels::native_expert_scratch_bytes(kMaxExpertsPerToken, geo_.n_ff_exp),
                                  model_.mtp_is_stq() ? kernels::exl3_expert_scratch_bytes(kMaxExpertsPerToken, E, geo_.n_ff_exp) : 0);
    const size_t exr_b = (size_t) kMaxExpertsPerToken * (size_t) E * sizeof(float);

    if (!ck(cudaMalloc(reinterpret_cast<void**>(&mtp_emb_), emb_b), "mtp_emb", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&mtp_cat_), cat_b), "mtp_cat", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&mtp_cur_), cur_b), "mtp_cur", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&mtp_logits_), log_b), "mtp_logits", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&mtp_pos_), pos_b), "mtp_pos", err) ||
        !ck(cudaMalloc(&mtp_x_q8_, xq_b), "mtp_x_q8", err) ||
        !ck(cudaMalloc(&mtp_ex_scr_, scr_b), "mtp_ex_scr", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&mtp_ex_rows_), exr_b), "mtp_ex_rows", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&mtp_pick_d_), sizeof(int32_t)), "mtp_pick_d", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&mtp_conf_d_), sizeof(float)), "mtp_conf_d", err) ||
        !ck(cudaHostAlloc(reinterpret_cast<void**>(&mtp_h_pos_), pos_b, cudaHostAllocDefault), "mtp_h_pos", err) ||
        !ck(cudaHostAlloc(reinterpret_cast<void**>(&mtp_pick_h_), sizeof(int32_t), cudaHostAllocDefault),
            "mtp_pick_h", err) ||
        !ck(cudaHostAlloc(reinterpret_cast<void**>(&mtp_conf_h_), sizeof(float), cudaHostAllocDefault),
            "mtp_conf_h", err)) {
        free_mtp();
        return false;
    }
    held_bytes_ += emb_b + cat_b + cur_b + log_b + pos_b + xq_b + scr_b + exr_b + 8u;
    mtp_ready_ = true;
    return true;
}

void XingForward::free_mtp() {
    mtp_ready_ = false;
    if (mtp_emb_) { cudaFree(mtp_emb_); mtp_emb_ = nullptr; }
    if (mtp_cat_) { cudaFree(mtp_cat_); mtp_cat_ = nullptr; }
    if (mtp_cur_) { cudaFree(mtp_cur_); mtp_cur_ = nullptr; }
    if (mtp_logits_) { cudaFree(mtp_logits_); mtp_logits_ = nullptr; }
    if (mtp_pos_) { cudaFree(mtp_pos_); mtp_pos_ = nullptr; }
    if (mtp_pick_d_) { cudaFree(mtp_pick_d_); mtp_pick_d_ = nullptr; }
    if (mtp_conf_d_) { cudaFree(mtp_conf_d_); mtp_conf_d_ = nullptr; }
    if (mtp_x_q8_) { cudaFree(mtp_x_q8_); mtp_x_q8_ = nullptr; }
    if (mtp_ex_scr_) { cudaFree(mtp_ex_scr_); mtp_ex_scr_ = nullptr; }
    if (mtp_ex_rows_) { cudaFree(mtp_ex_rows_); mtp_ex_rows_ = nullptr; }
    if (mtp_h_pos_) { cudaFreeHost(mtp_h_pos_); mtp_h_pos_ = nullptr; }
    if (mtp_pick_h_) { cudaFreeHost(mtp_pick_h_); mtp_pick_h_ = nullptr; }
    if (mtp_conf_h_) { cudaFreeHost(mtp_conf_h_); mtp_conf_h_ = nullptr; }
}

bool XingForward::mtp_kv_store_slice(const float* h_prev, const int32_t* next_tokens, int n, int64_t cache_pos0,
                                     std::string& err) {
    if (n <= 0) return true;
    const int E = geo_.n_embd;
    const int kv_lora = geo_.kv_lora;
    const int qk_nope = geo_.qk_nope;
    const int qk_rope = geo_.qk_rope;
    const int idim = geo_.idx_dim;
    const bool fp8 = active_caches_->fp8();
    cudaStream_t st = model_.stream(card_);

    const float* ew = mtp_f32("mtp.enorm.weight", err);
    const float* hw = mtp_f32("mtp.hnorm.weight", err);
    const float* aw = mtp_f32("mtp.attn_norm.weight", err);
    const float* kv_a_norm = mtp_f32("mtp.attn_kv_a_norm.weight", err);
    const float* kn_w = mtp_f32("mtp.indexer.k_norm.weight", err);
    const float* kn_b = mtp_f32("mtp.indexer.k_norm.bias", err);
    if (!ew || !hw || !aw || !kv_a_norm || !kn_w || !kn_b) return false;

    if (!ck(cudaEventSynchronize(emb_done_), "mtp emb sync", err) || !ensure_emb_host(n, err)) return false;
    for (int i = 0; i < n; ++i) mtp_h_pos_[i] = (int32_t) (cache_pos0 + i);
    if (!ck(cudaMemcpyAsync(mtp_pos_, mtp_h_pos_, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, st),
            "mtp pos upload", err) ||
        !embed(next_tokens, n, mtp_emb_, err) ||
        !ck(cudaEventRecord(emb_done_, st), "mtp emb record", err)) {
        return false;
    }

    // eh_proj([enorm(emb_next), hnorm(h_prev)]) -> mtp_cur_
    kernels::rms_norm_rows(mtp_emb_, ew, mtp_cur_, n, E, geo_.rms_eps, st);
    kernels::rms_norm_rows(h_prev, hw, s_.normed, n, E, geo_.rms_eps, st);
    if (!ck(cudaMemcpy2DAsync(mtp_cat_, 2u * (size_t) E * sizeof(float), mtp_cur_, (size_t) E * sizeof(float),
                              (size_t) E * sizeof(float), (size_t) n, cudaMemcpyDeviceToDevice, st),
            "mtp cat emb", err) ||
        !ck(cudaMemcpy2DAsync(mtp_cat_ + E, 2u * (size_t) E * sizeof(float), s_.normed, (size_t) E * sizeof(float),
                              (size_t) E * sizeof(float), (size_t) n, cudaMemcpyDeviceToDevice, st),
            "mtp cat h", err)) {
        return false;
    }
    if (!proj(model_.tensor("mtp.eh_proj.weight"), mtp_cat_, mtp_cur_, n, E, 2 * E, err)) return false;

    // Populate Layer-45 MLA KV cache + Lightning Indexer K cache at [cache_pos0 .. cache_pos0 + n - 1].
    kernels::rms_norm_rows(mtp_cur_, aw, s_.normed, n, E, geo_.rms_eps, st);
    const DevTensor* w_kva = model_.tensor("mtp.attn_kv_a_mqa.weight");
    if (!quantize_act(s_.normed, n, E, w_kva ? w_kva->type : -1, err)) return false;
    if (!proj(w_kva, s_.normed, s_.kv_a, n, kv_lora + qk_rope, E, err, /*q8_ready=*/true)) return false;
    if (!proj(model_.tensor("mtp.indexer.wk.weight"), s_.normed, s_.ik, n, idim, E, err, /*q8_ready=*/true))
        return false;

    uint8_t* mtp_kv = active_caches_->mtp_kv();
    uint8_t* mtp_idx = active_caches_->mtp_idx_k();
    // Pass 1 dummy head for Q RoPE while storing exact KV; pass 0 indexer heads (K-only) for Layer-45 indexer cache.
    dsa_qkv_rope_and_store(s_.q, s_.kv_a, kv_a_norm, mtp_pos_, n, 1, qk_nope, qk_rope, kv_lora, geo_.lora_rms_eps,
                           model_.rope_step_dev(card_), mtp_kv, fp8, st);
    dsa_indexer_prepare(nullptr, s_.ik, kn_w, kn_b, mtp_pos_, n, 0, idim, qk_rope, geo_.idx_ln_eps,
                        model_.rope_step_dev(card_), mtp_idx, fp8, st);
    return true;
}

bool XingForward::mtp_update_cache_from(const float* hidden_rows, const int32_t* tokens, int n_tokens, int64_t pos0,
                                        std::string& err) {
    if (!mtp_ready_ || !active_mtp_ || !active_mtp_->prev_h || n_tokens <= 0) return true;
    const int E = geo_.n_embd;
    cudaStream_t st = model_.stream(card_);
    if (pos0 == 0) active_mtp_->reset();

    // 1. Bridge cell `pos0 - 1` using saved h_main[pos0 - 1] and tokens[0].
    if (pos0 >= 1) {
        const int r = active_mtp_->keep_row(pos0 - 1);
        if (r >= 0) {
            if (!mtp_kv_store_slice(active_mtp_->prev_h + (size_t) r * (size_t) E, tokens, 1, pos0 - 1, err))
                return false;
        }
    }

    // 2. Interior pairs (hidden_rows[i], tokens[i + 1]) -> cache cells `pos0 + i`.
    if (n_tokens > 1) {
        const int step = std::max(1, std::min(std::max(cap_, kExpertRows), kMtpStripe));
        for (int i = 0; i < n_tokens - 1; i += step) {
            const int cnt = std::min(step, n_tokens - 1 - i);
            if (!mtp_kv_store_slice(hidden_rows + (size_t) i * (size_t) E, tokens + i + 1, cnt, pos0 + i, err))
                return false;
        }
    }

    // 3. Keep up to kMtpKeep trailing main-model hidden rows for draft_begin (covers 0..kMtpKeep-1 accepted drafts).
    const int keep = std::min(n_tokens, kMtpKeep);
    const float* tail = hidden_rows + (size_t) (n_tokens - keep) * (size_t) E;
    if (!ck(cudaMemcpyAsync(active_mtp_->prev_h, tail, (size_t) keep * (size_t) E * sizeof(float),
                            cudaMemcpyDeviceToDevice, st),
            "mtp keep hidden", err)) {
        return false;
    }
    active_mtp_->prev_pos0 = pos0 + (n_tokens - keep);
    active_mtp_->keep = keep;
    return true;
}

bool XingForward::mtp_step_one(int32_t tok, int64_t cache_pos, int32_t& out_id, float& out_conf, std::string& err) {
    const int E = geo_.n_embd;
    const int H = geo_.n_head;
    const int q_lora = geo_.q_lora;
    const int kv_lora = geo_.kv_lora;
    const int qk_nope = geo_.qk_nope;
    const int qk_rope = geo_.qk_rope;
    const int qk_hd = geo_.qk_head_dim();
    const int v_dim = geo_.v_dim;
    const int ih = geo_.idx_heads;
    const int idim = geo_.idx_dim;
    const int top_k = geo_.idx_top_k;
    const int K = geo_.n_used;
    const bool fp8 = active_caches_->fp8();
    cudaStream_t st = model_.stream(card_);

    const float* ew = mtp_f32("mtp.enorm.weight", err);
    const float* hw = mtp_f32("mtp.hnorm.weight", err);
    const float* aw = mtp_f32("mtp.attn_norm.weight", err);
    const float* fw = mtp_f32("mtp.ffn_norm.weight", err);
    const float* sw = mtp_f32("mtp.shared_head_norm.weight", err);
    const float* q_a_norm = mtp_f32("mtp.attn_q_a_norm.weight", err);
    const float* kv_a_norm = mtp_f32("mtp.attn_kv_a_norm.weight", err);
    const float* kn_w = mtp_f32("mtp.indexer.k_norm.weight", err);
    const float* kn_b = mtp_f32("mtp.indexer.k_norm.bias", err);
    const float* gate = mtp_f32("mtp.ffn_gate_inp.weight", err);
    const float* bias = mtp_f32("mtp.ffn_exp_probs_b", err);
    if (!ew || !hw || !aw || !fw || !sw || !q_a_norm || !kv_a_norm || !kn_w || !kn_b || !gate || !bias) return false;

    if (!ck(cudaEventSynchronize(emb_done_), "mtp step emb sync", err) || !ensure_emb_host(1, err)) return false;
    mtp_h_pos_[0] = (int32_t) cache_pos;
    if (!ck(cudaMemcpyAsync(mtp_pos_, mtp_h_pos_, sizeof(int32_t), cudaMemcpyHostToDevice, st), "mtp step pos", err) ||
        !embed(&tok, 1, mtp_emb_, err) ||
        !ck(cudaEventRecord(emb_done_, st), "mtp step emb record", err)) {
        return false;
    }

    // 1. Merge [enorm(emb), hnorm(h)] -> eh_proj -> mtp_cur_
    kernels::rms_norm_rows(mtp_emb_, ew, s_.sub_out, 1, E, geo_.rms_eps, st);
    kernels::rms_norm_rows(mtp_cur_, hw, s_.normed, 1, E, geo_.rms_eps, st);
    if (!ck(cudaMemcpyAsync(mtp_cat_, s_.sub_out, (size_t) E * sizeof(float), cudaMemcpyDeviceToDevice, st),
            "mtp step cat emb", err) ||
        !ck(cudaMemcpyAsync(mtp_cat_ + E, s_.normed, (size_t) E * sizeof(float), cudaMemcpyDeviceToDevice, st),
            "mtp step cat h", err)) {
        return false;
    }
    if (!proj(model_.tensor("mtp.eh_proj.weight"), mtp_cat_, mtp_cur_, 1, E, 2 * E, err)) return false;

    // 2. Layer-45 MLA + Full Lightning Indexer Attention (T = 1)
    const bool need_idx_q = (cache_pos + 1 > (int64_t) top_k);
    kernels::rms_norm_rows(mtp_cur_, aw, s_.normed, 1, E, geo_.rms_eps, st);
    const DevTensor* w_qa = model_.tensor("mtp.attn_q_a.weight");
    const DevTensor* w_kva = model_.tensor("mtp.attn_kv_a_mqa.weight");
    const DevTensor* w_ik = model_.tensor("mtp.indexer.wk.weight");
    if (!quantize_act(s_.normed, 1, E, w_qa ? w_qa->type : -1, err)) return false;
    if (dq8_ && q8x_mmvq_supported(E) && w_qa && w_kva && w_ik && w_qa->type == 8 && w_kva->type == 8 &&
        w_ik->type == 8) {
        const Q8xMat mats[3] = {
            {w_qa->ptr, dq8_, s_.q_a, q_lora},
            {w_kva->ptr, dq8_, s_.kv_a, kv_lora + qk_rope},
            {w_ik->ptr, dq8_, s_.ik, idim},
        };
        q8x_mmvq(mats, 3, E, 1, st);
    } else {
        if (!proj(w_qa, s_.normed, s_.q_a, 1, q_lora, E, err, /*q8_ready=*/true)) return false;
        if (!proj(w_kva, s_.normed, s_.kv_a, 1, kv_lora + qk_rope, E, err, /*q8_ready=*/true)) return false;
        if (!proj(w_ik, s_.normed, s_.ik, 1, idim, E, err, /*q8_ready=*/true)) return false;
    }
    if (need_idx_q && !proj(model_.tensor("mtp.indexer.weights_proj.weight"), s_.normed, s_.iw, 1, ih, E, err))
        return false;

    kernels::rms_norm_rows(s_.q_a, q_a_norm, s_.q_resid, 1, q_lora, geo_.lora_rms_eps, st);
    const DevTensor* w_qb = model_.tensor("mtp.attn_q_b.weight");
    if (need_idx_q && !quantize_act(s_.q_resid, 1, q_lora, w_qb ? w_qb->type : -1, err)) return false;
    if (!proj(w_qb, s_.q_resid, s_.q, 1, H * qk_hd, q_lora, err, need_idx_q)) return false;
    if (need_idx_q && !proj(model_.tensor("mtp.indexer.wq_b.weight"), s_.q_resid, s_.iq, 1, ih * idim, q_lora, err,
                            /*q8_ready=*/true))
        return false;

    uint8_t* mtp_kv = active_caches_->mtp_kv();
    uint8_t* mtp_idx = active_caches_->mtp_idx_k();
    dsa_qkv_rope_and_store(s_.q, s_.kv_a, kv_a_norm, mtp_pos_, 1, H, qk_nope, qk_rope, kv_lora, geo_.lora_rms_eps,
                           model_.rope_step_dev(card_), mtp_kv, fp8, st);
    dsa_indexer_prepare(need_idx_q ? s_.iq : nullptr, s_.ik, kn_w, kn_b, mtp_pos_, 1, need_idx_q ? ih : 0, idim,
                        qk_rope, geo_.idx_ln_eps, model_.rope_step_dev(card_), mtp_idx, fp8, st);

    const bool mtp_hv = model_.mtp_host_vmm();
    if (!need_idx_q) {
        dsa_indexer_select_cached(nullptr, 0, mtp_pos_, 1, top_k, s_.sel_idx, st);
    } else {
        const int stride = (int) std::max<int64_t>(cache_pos + 1, 1);
        if (!ensure_scores_buf(1, stride, err)) return false;
        const uint8_t* mtp_idx_read = mtp_idx;
        if (mtp_hv && idx_stage_ && (cache_pos + 1 <= idx_stage_rows_)) {
            dsa_stage_idx_k(mtp_idx, mtp_pos_, 1, (int) active_caches_->layout().idx_row_bytes(), idx_stage_rows_,
                            idx_stage_, st);
            mtp_idx_read = idx_stage_;
        }
        dsa_indexer_topk(s_.iq, s_.iw, mtp_idx_read, mtp_pos_, 1, ih, idim, top_k, fp8, idx_scores_, stride,
                         s_.sel_idx, st);
    }

    const DevTensor* kv_b = model_.tensor("mtp.attn_kv_b.weight");
    if (!kv_b || !kv_b->ptr) {
        err = "xing41 mtp: missing mtp.attn_kv_b.weight";
        return false;
    }
    const float attn_scale = yarn_attn_scale(qk_hd, geo_.yarn_factor, geo_.yarn_mscale_all_dim);
    mla_q_absorb_direct(kv_b->ptr, kv_b->type, s_.q, 1, H, qk_nope, qk_rope, v_dim, kv_lora, s_.q_lat, st);
    const int splits = mla_split_ws_ ? mla_max_splits_ : 0;
    const uint8_t* mtp_kv_read = mtp_kv;
    const int32_t* mtp_sel_read = s_.sel_idx;
    if (mtp_hv && kv_stage_ && kv_stage_sel_) {
        dsa_gather_kv_rows(mtp_kv, s_.sel_idx, 1, top_k, (int) active_caches_->layout().kv_row_bytes(), kv_stage_,
                           kv_stage_sel_, st);
        mtp_kv_read = kv_stage_;
        mtp_sel_read = kv_stage_sel_;
    }
    dsa_mla_attention_preabsorbed(s_.q_lat, s_.q, mtp_kv_read, mtp_sel_read, 1, H, qk_nope, top_k, attn_scale, fp8,
                                  s_.o_lat, st, mla_split_ws_, splits);
    mla_v_unabsorb_direct(kv_b->ptr, kv_b->type, s_.o_lat, 1, H, qk_nope, v_dim, kv_lora, s_.o_th, st);
    if (!proj(model_.tensor("mtp.attn_output.weight"), s_.o_th, s_.sub_out, 1, E, H * v_dim, err)) return false;
    kernels::add_inplace(mtp_cur_, s_.sub_out, (int64_t) E, st);

    // 3. Layer-45 MoE (T = 1, draft_tier_ layer 0 + shared expert)
    kernels::rms_norm_rows(mtp_cur_, fw, s_.normed, 1, E, geo_.rms_eps, st);
    kernels::RouterArgs ra;
    ra.n_expert = geo_.n_expert;
    ra.n_embd = E;
    ra.k = K;
    ra.weight_scale = geo_.routed_scale;
    ra.gate = kernels::RouterGate::Sigmoid;
    kernels::router(s_.normed, gate, bias, 1, ra, s_.rlogits, s_.rids, s_.rweights, st);

    if (!ensure_host_rows(1, err) ||
        !ck(cudaMemcpyAsync(h_ids_, s_.rids, (size_t) K * sizeof(int32_t), cudaMemcpyDeviceToHost, st),
            "mtp router ids", err) ||
        !ck(cudaMemcpyAsync(h_x_, s_.normed, (size_t) E * sizeof(float), cudaMemcpyDeviceToHost, st),
            "mtp router act", err) ||
        !ck(core::window_sync::host_sync(st), "mtp router sync", err)) {
        return false;
    }

    core::ExpertTier* dt = model_.draft_tier();
    dt->begin_token(1);
    dt->pump(0, 3);
    const int sh = geo_.n_shared * geo_.n_ff_exp;
    const DevTensor* w_shg = sh > 0 ? model_.tensor("mtp.ffn_gate_shexp.weight") : nullptr;
    const DevTensor* w_shu = sh > 0 ? model_.tensor("mtp.ffn_up_shexp.weight") : nullptr;
    const DevTensor* w_shd = sh > 0 ? model_.tensor("mtp.ffn_down_shexp.weight") : nullptr;
    const bool sh_all_stq = w_shg && w_shu && w_shd && w_shg->dense_stq && w_shu->dense_stq && w_shd->dense_stq;
    auto wants_q8 = [](const DevTensor* w) { return w && !w->dense_stq && w->type != 0 && w->type != 30; };
    const bool need_mtp_q8 = !model_.mtp_is_stq() || (sh > 0 && !sh_all_stq && (wants_q8(w_shg) || wants_q8(w_shu)));
    if (need_mtp_q8) kernels::native_quantize_q8_1(s_.normed, mtp_x_q8_, E, 1, st);

    int32_t uniq[kMaxExpertsPerToken];
    core::ExpertTier::Use use[kMaxExpertsPerToken];
    for (int k = 0; k < K; ++k) {
        uniq[k] = h_ids_[k];
        use[k] = core::ExpertTier::Use{};
        use[k].tok[0] = 0;
        use[k].row[0] = k;
        use[k].nt = 1;
    }

    core::ExpertTier::Lookup lk;
    if (!dt->lookup(0, uniq, K, lk, err)) return false;

    bool cpu = false;
    bool reading = false;
    for (int i = 0; i < K; ++i) {
        cpu = cpu || (!lk.dev[i] && !lk.reading[i] && !lk.dropped[i]);
        reading = reading || lk.reading[i];
    }
    if (cpu) dt->start_cpu_window(0, h_x_, lk, use, model_.mtp_host_rows());

    RowPtrs rp{};
    ExpertPlan held{};
    int ngh = 0, neh = 0;
    for (int k = 0; k < K; ++k) {
        rp.p[k] = lk.dev[k] ? (mtp_ex_rows_ + (size_t) k * (size_t) E)
                            : lk.dropped[k] ? dt->zero_row()
                                            : (model_.mtp_host_rows_dev() + (size_t) k * (size_t) E);
        if (lk.dev[k]) {
            held.ptr[ngh] = reinterpret_cast<unsigned long long>(lk.dev[k]);
            held.start[ngh] = neh;
            held.dst[neh] = k;
            held.tok[neh] = 0;
            ++neh;
            ++ngh;
        }
    }
    held.start[ngh] = neh;
    held.ng[0] = ngh;
    if (ngh) {
        if (model_.mtp_is_stq()) {
            run_stq_gpu_group(model_.pack().mtp.experts, uniq, lk, use, K, /*only_fetched=*/false, s_.normed,
                              plan_dev_[0], mtp_ex_scr_, mtp_ex_rows_, st);
        } else {
            put_words(&held, plan_dev_[0], kPlanWords, st);
            const auto* dp = static_cast<const ExpertPlan*>(plan_dev_[0]);
            kernels::native_expert_grouped(model_.mtp_expert_layout(), dp->ptr, dp->start, dp->ng, dp->dst, dp->tok,
                                           ngh, neh, mtp_x_q8_, mtp_ex_scr_, mtp_ex_rows_, st);
        }
    }

    // Overlap Layer-45 shared expert with CPU routed experts.
    if (sh > 0) {
        if (sh_all_stq) {
            if (!run_dense_stq_mlp(*w_shg, *w_shu, *w_shd, s_.normed, s_.sh_out, 1, sh, E, err)) return false;
        } else {
            if (q8x_mmvq_supported(E) && w_shg && w_shu && w_shg->type == 8 && w_shu->type == 8) {
                const Q8xMat mats[2] = {{w_shg->ptr, mtp_x_q8_, s_.ff_g, sh}, {w_shu->ptr, mtp_x_q8_, s_.ff_u, sh}};
                q8x_mmvq(mats, 2, E, 1, st);
            } else {
                const bool q8r = need_mtp_q8;
                const void* q8o = need_mtp_q8 ? mtp_x_q8_ : nullptr;
                if (!proj(w_shg, s_.normed, s_.ff_g, 1, sh, E, err, q8r, q8o) ||
                    !proj(w_shu, s_.normed, s_.ff_u, 1, sh, E, err, q8r, q8o)) {
                    return false;
                }
            }
            if (!swiglu_down(w_shd, 1, sh, s_.sh_out, err)) return false;
        }
    }

    core::JoinWord jw;
    if (cpu || reading) {
        jw.word = static_cast<uint32_t*>(h_join_);
        jw.value = ++join_seq_;
        jw.armed = true;
        kernels::wait_flag_ge(static_cast<const uint32_t*>(d_join_), jw.value, st);
    }
    weighted_sum_block(rp, s_.rweights, 1, K, E, s_.ffn_out, st);
    if (sh > 0) kernels::add_inplace(s_.ffn_out, s_.sh_out, (int64_t) E, st);
    kernels::add_inplace(mtp_cur_, s_.ffn_out, (int64_t) E, st);

    if (cpu) dt->finish_cpu();
    if (reading) {
        if (!dt->await_reads(err)) return false;
        dt->start_cpu_window(0, h_x_, lk, use, model_.mtp_host_rows(), /*reading=*/true);
        dt->finish_cpu();
    }
    jw.raise();
    if (cpu || reading) dt->promote(0, lk);
    dt->mark_gap(st);

    // 4. Shared output head: shared_head_norm -> output.weight -> GPU single-pass argmax + softmax confidence
    kernels::rms_norm_rows(mtp_cur_, sw, s_.normed, 1, E, geo_.rms_eps, st);
    if (!proj(model_.tensor("output.weight"), s_.normed, mtp_logits_, 1, geo_.n_vocab, E, err)) return false;
    argmax_softmax_top1(mtp_logits_, geo_.n_vocab, mtp_pick_d_, mtp_conf_d_, st);

    if (!ck(cudaMemcpyAsync(mtp_pick_h_, mtp_pick_d_, sizeof(int32_t), cudaMemcpyDeviceToHost, st),
            "mtp pick download", err) ||
        !ck(cudaMemcpyAsync(mtp_conf_h_, mtp_conf_d_, sizeof(float), cudaMemcpyDeviceToHost, st),
            "mtp conf download", err) ||
        !ck(core::window_sync::host_sync(st), "mtp pick sync", err)) {
        return false;
    }
    out_id = *mtp_pick_h_;
    out_conf = *mtp_conf_h_;
    return ck(cudaGetLastError(), "mtp step", err);
}

bool XingForward::draft_chain(XingSession& sess, int32_t anchor, int64_t pos, int max_steps, int32_t* out_ids,
                              float* out_conf, int& out_n, const std::function<bool(const float*, int, int)>& need,
                              std::string& err) {
    out_n = 0;
    bind_session(sess);
    if (!mtp_ready_ || !active_mtp_ || !active_mtp_->prev_h || max_steps <= 0 || pos < 1) return true;
    const int row = active_mtp_->keep_row(pos - 1);
    if (row < 0) return true;

    const core::OnDevice here(device_);
    if (!grow_scratch(1, err)) return false;

    const int E = geo_.n_embd;
    cudaStream_t st = model_.stream(card_);
    if (!ck(cudaMemcpyAsync(mtp_cur_, active_mtp_->prev_h + (size_t) row * (size_t) E, (size_t) E * sizeof(float),
                            cudaMemcpyDeviceToDevice, st),
            "mtp init hidden", err)) {
        return false;
    }

    int32_t cur_tok = anchor;
    for (int step = 0; step < max_steps; ++step) {
        if (step > 0 && need && !need(out_conf, step, max_steps)) break;
        const int64_t cache_pos = pos - 1 + step;
        if (cache_pos + 1 >= (int64_t) context_) break;
        int32_t id = -1;
        float conf = 0.0f;
        if (!mtp_step_one(cur_tok, cache_pos, id, conf, err)) return false;
        out_ids[out_n] = id;
        out_conf[out_n] = conf;
        ++out_n;
        cur_tok = id;
        if (conf < kMtpChainMinConf) break;
    }
    return true;
}

}  // namespace basalt::models::xing41
