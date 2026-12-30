// src/models/xing41/forward_attn.cpp - Xing4.1-Flash MLA + DSA + IndexShare attention sublayer.
#include "models/xing41/forward.hpp"

#include "basalt/kernels/dense_ops.hpp"
#include "models/xing41/cache.hpp"
#include "models/xing41/kernels/mla_dsa.hpp"
#include "models/xing41/model.hpp"
#include "models/xing41/session.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <string>

namespace basalt::models::xing41 {
namespace {

bool ck_blas(cublasStatus_t st, const char* what, std::string& err) {
    if (st == CUBLAS_STATUS_SUCCESS) return true;
    err = std::string("xing41 attention: ") + what + " failed (cublas status " + std::to_string((int) st) + ")";
    return false;
}

}  // namespace

bool XingForward::attention(int layer, const float* normed, int T, int64_t max_pos, std::string& err) {
    cudaStream_t st = session_.stream(card_);
    const int E = geo_.n_embd;
    const int H = geo_.n_head;
    const int q_lora = geo_.q_lora;
    const int kv_lora = geo_.kv_lora;
    const int qk_nope = geo_.qk_nope;
    const int qk_rope = geo_.qk_rope;
    const int qk_hd = geo_.qk_head_dim();
    const int v_dim = geo_.v_dim;
    const bool fp8 = session_.caches(card_).fp8();

    // 1. All projections reading `normed`: quantize once and reuse across q_a, kv_a, and (on full layers) indexer.wk.
    const bool full_idx = geo_.is_full_indexer(layer);
    const DevTensor* w_qa = model_.tensor(layer, "attn_q_a.weight");
    const int norm_wtype = w_qa ? w_qa->type : -1;
    if (!quantize_act(normed, T, E, norm_wtype, err)) return false;

    if (!proj(w_qa, normed, s_.q_a, T, q_lora, E, err, /*q8_ready=*/true)) return false;
    if (!proj(model_.tensor(layer, "attn_kv_a_mqa.weight"), normed, s_.kv_a, T, kv_lora + qk_rope, E, err,
              /*q8_ready=*/true))
        return false;
    if (full_idx) {
        if (!proj(model_.tensor(layer, "indexer.wk.weight"), normed, s_.ik, T, geo_.idx_dim, E, err,
                  /*q8_ready=*/true))
            return false;
        if (!proj(model_.tensor(layer, "indexer.weights_proj.weight"), normed, s_.iw, T, geo_.idx_heads, E, err))
            return false;
    }

    // 2. Q_a RMSNorm (eps = lora_rms_eps = 1e-6) -> Q_b (and on full layers, indexer.wq_b) sharing q_resid.
    const float* q_a_norm = f32_weight(layer, "attn_q_a_norm.weight", err);
    if (!q_a_norm) return false;
    kernels::rms_norm_rows(s_.q_a, q_a_norm, s_.q_resid, T, q_lora, geo_.lora_rms_eps, st);

    const DevTensor* w_qb = model_.tensor(layer, "attn_q_b.weight");
    const bool reuse_qres = full_idx;
    if (reuse_qres && !quantize_act(s_.q_resid, T, q_lora, w_qb ? w_qb->type : -1, err)) return false;

    if (!proj(w_qb, s_.q_resid, s_.q, T, H * qk_hd, q_lora, err, reuse_qres)) return false;

    // 3. Interleaved YaRN RoPE on Q_rot + RMSNorm(1e-6)/RoPE/store on KV_a -> MLA KV cache.
    const float* kv_a_norm = f32_weight(layer, "attn_kv_a_norm.weight", err);
    if (!kv_a_norm) return false;
    dsa_qkv_rope_and_store(s_.q, s_.kv_a, kv_a_norm, s_.pos, T, H, qk_nope, qk_rope, kv_lora, geo_.lora_rms_eps,
                           model_.rope_step_dev(card_), session_.caches(card_).kv(layer), fp8, st);

    // 4. Lightning Indexer (full layers) OR IndexShare reuse of s_.sel_idx (shared layers).
    if (full_idx) {
        const int ih = geo_.idx_heads;
        const int idim = geo_.idx_dim;
        const int slot = geo_.indexer_slot[(size_t) layer];
        if (slot < 0) {
            err = "xing41 attention: full indexer layer " + std::to_string(layer) + " has invalid cache slot";
            return false;
        }
        if (!proj(model_.tensor(layer, "indexer.wq_b.weight"), s_.q_resid, s_.iq, T, ih * idim, q_lora, err,
                  reuse_qres))
            return false;

        const float* kn_w = f32_weight(layer, "indexer.k_norm.weight", err);
        const float* kn_b = f32_weight(layer, "indexer.k_norm.bias", err);
        if (!kn_w || !kn_b) return false;

        uint8_t* idx_cache = session_.caches(card_).idx_k(slot);
        dsa_indexer_prepare(s_.iq, s_.ik, kn_w, kn_b, s_.pos, T, ih, idim, qk_rope, geo_.idx_ln_eps,
                            model_.rope_step_dev(card_), idx_cache, fp8, st);

        const int stride = (int) std::max<int64_t>(max_pos + 1, 1);
        const int slice = std::min(T, kIdxScoreRows);
        if (!ensure_scores_buf(slice, stride, err)) return false;
        for (int t0 = 0; t0 < T; t0 += kIdxScoreRows) {
            const int tw = std::min(kIdxScoreRows, T - t0);
            dsa_indexer_topk(s_.iq + (size_t) t0 * (size_t) ih * (size_t) idim,
                             s_.iw + (size_t) t0 * (size_t) ih, idx_cache, s_.pos + t0, tw, ih, idim,
                             geo_.idx_top_k, fp8, idx_scores_, stride,
                             s_.sel_idx + (size_t) t0 * (size_t) geo_.idx_top_k, st);
        }
    }

    // 5. Pre-absorbed Sparse MLA Attention.
    // Decode (T <= 8): zero-copy direct Q-absorb / V-unabsorb from packed kv_b + Split-K FlashDecoding.
    // Prefill (T > 8): FP16 unpack + cuBLAS Tensor-Core batched GEMM (FP16 inputs, FP32 accumulate/output).
    const DevTensor* kv_b = model_.tensor(layer, "attn_kv_b.weight");
    if (!kv_b || !kv_b->ptr) {
        err = "xing41 attention: missing blk." + std::to_string(layer) + ".attn_kv_b.weight";
        return false;
    }
    const float attn_scale = yarn_attn_scale(qk_hd, geo_.yarn_factor, geo_.yarn_mscale_all_dim);
    const bool direct_kvb = (T <= 8) && (kv_lora % 128 == 0) &&
                            (kv_b->type == 0 || kv_b->type == 8 || kv_b->type == 30);

    if (direct_kvb) {
        mla_q_absorb_direct(kv_b->ptr, kv_b->type, s_.q, T, H, qk_nope, qk_rope, v_dim, kv_lora, s_.q_lat, st);
        const int splits = (mla_split_ws_ && T <= 4) ? (mla_max_splits_ / T) : 0;
        dsa_mla_attention_preabsorbed(s_.q_lat, s_.q, session_.caches(card_).kv(layer), s_.sel_idx, T, H, qk_nope,
                                      geo_.idx_top_k, attn_scale, fp8, s_.o_lat, st, mla_split_ws_, splits);
        mla_v_unabsorb_direct(kv_b->ptr, kv_b->type, s_.o_lat, T, H, qk_nope, v_dim, kv_lora, s_.o_th, st);
    } else {
        if (!ensure_prefill_kvb(err)) return false;
        mla_unpack_kv_b_f16(kv_b->ptr, kv_b->type, H, qk_nope, v_dim, kv_lora, w_uk_f16_, w_uv_f16_, st);
        mla_pack_q_nope_f16(s_.q, T, H, qk_nope, qk_rope, s_.q_nope_ht_f16, st);

        const float alpha = 1.0f;
        const float beta = 0.0f;
        // q_lat[h, t, c] = sum_d q_nope_ht_f16[h, t, d] * W_UK_f16[h, d, c]
        if (!ck_blas(cublasGemmStridedBatchedEx(cublas_, CUBLAS_OP_N, CUBLAS_OP_N, kv_lora, T, qk_nope, &alpha,
                                                w_uk_f16_, CUDA_R_16F, kv_lora, (long long) qk_nope * kv_lora,
                                                s_.q_nope_ht_f16, CUDA_R_16F, qk_nope, (long long) T * qk_nope, &beta,
                                                s_.q_lat, CUDA_R_32F, kv_lora, (long long) T * kv_lora, H,
                                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                     "Q absorption FP16 GEMM", err))
            return false;

        dsa_mla_attention_preabsorbed(s_.q_lat, s_.q, session_.caches(card_).kv(layer), s_.sel_idx, T, H, qk_nope,
                                      geo_.idx_top_k, attn_scale, fp8, s_.o_lat, st);

        // Reuse s_.q_lat (dead after attention; 2x larger than FP16 o_lat) as FP16 staging for V unabsorption.
        uint16_t* o_lat_f16 = reinterpret_cast<uint16_t*>(s_.q_lat);
        f32_to_f16(s_.o_lat, o_lat_f16, (int64_t) H * T * kv_lora, st);

        // o_ht[h, t, v] = sum_c o_lat_f16[h, t, c] * W_UV_f16[h, v, c]
        if (!ck_blas(cublasGemmStridedBatchedEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, v_dim, T, kv_lora, &alpha,
                                                w_uv_f16_, CUDA_R_16F, kv_lora, (long long) v_dim * kv_lora, o_lat_f16,
                                                CUDA_R_16F, kv_lora, (long long) T * kv_lora, &beta, s_.o_ht,
                                                CUDA_R_32F, v_dim, (long long) T * v_dim, H, CUBLAS_COMPUTE_32F,
                                                CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                     "V unabsorption FP16 GEMM", err))
            return false;

        mla_transpose_o_f32(s_.o_ht, T, H, v_dim, s_.o_th, st);
    }
    return proj(model_.tensor(layer, "attn_output.weight"), s_.o_th, s_.sub_out, T, E, H * v_dim, err);
}

}  // namespace basalt::models::xing41
