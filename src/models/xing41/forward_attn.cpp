// src/models/xing41/forward_attn.cpp - Xing4.1-Flash MLA + DSA + IndexShare attention sublayer.
#include "models/xing41/forward.hpp"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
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

bool XingForward::attention(int layer, const float* normed, int T, int64_t pos0, std::string& err) {
    cudaStream_t st = model_.stream(card_);
    const int E = geo_.n_embd;
    const int H = geo_.n_head;
    const int q_lora = geo_.q_lora;
    const int kv_lora = geo_.kv_lora;
    const int qk_nope = geo_.qk_nope;
    const int qk_rope = geo_.qk_rope;
    const int qk_hd = geo_.qk_head_dim();
    const int v_dim = geo_.v_dim;
    const bool fp8 = active_caches_->fp8();
    const bool full_idx = geo_.is_full_indexer(layer);

    const DevTensor* w_qa = model_.tensor(layer, "attn_q_a.weight");
    const DevTensor* w_kva = model_.tensor(layer, "attn_kv_a_mqa.weight");
    const DevTensor* w_qb = model_.tensor(layer, "attn_q_b.weight");
    const DevTensor* w_out = model_.tensor(layer, "attn_output.weight");
    const DevTensor* kv_b = model_.tensor(layer, "attn_kv_b.weight");
    if (!kv_b || !kv_b->ptr) {
        err = "xing41 attention: missing blk." + std::to_string(layer) + ".attn_kv_b.weight";
        return false;
    }
    const float* q_a_norm = f32_weight(layer, "attn_q_a_norm.weight", err);
    const float* kv_a_norm = f32_weight(layer, "attn_kv_a_norm.weight", err);
    if (!q_a_norm || !kv_a_norm) return false;

    const DevTensor* w_ik = nullptr;
    const DevTensor* w_iw = nullptr;
    const DevTensor* w_iqb = nullptr;
    const float* kn_w = nullptr;
    const float* kn_b = nullptr;
    uint8_t* idx_cache = nullptr;
    if (full_idx) {
        const int slot = geo_.indexer_slot[(size_t) layer];
        if (slot < 0) {
            err = "xing41 attention: full indexer layer " + std::to_string(layer) + " has invalid cache slot";
            return false;
        }
        w_ik = model_.tensor(layer, "indexer.wk.weight");
        w_iw = model_.tensor(layer, "indexer.weights_proj.weight");
        w_iqb = model_.tensor(layer, "indexer.wq_b.weight");
        kn_w = f32_weight(layer, "indexer.k_norm.weight", err);
        kn_b = f32_weight(layer, "indexer.k_norm.bias", err);
        if (!kn_w || !kn_b) return false;
        idx_cache = active_caches_->idx_k(slot);
    }

    // Unpack kv_b to FP16 ONCE per layer across all kAttStripe stripes when running prefill (T > 8).
    const float attn_scale = yarn_attn_scale(qk_hd, geo_.yarn_factor, geo_.yarn_mscale_all_dim);
    const bool direct_kvb = (T <= kMmvqCols) && (kv_lora % 128 == 0) &&
                            (kv_b->type == 0 || kv_b->type == 8 || kv_b->type == 30);
    if (!direct_kvb) {
        if (!ensure_prefill_kvb(err)) return false;
        mla_unpack_kv_b_f16(kv_b->ptr, kv_b->type, H, qk_nope, v_dim, kv_lora, w_uk_f16_, w_uv_f16_, st);
    }

    // Host NUMA VMM is uncached in GPU L2: stage this layer's KV / indexer rows into VRAM once so
    // all 128 MLA heads and prefill stripes read from GDDR7 + L2 instead of multiplying PCIe traffic.
    const bool layer_hv = model_.layer_is_host_vmm(layer);
    const bool stage_prefill = layer_hv && !direct_kvb;
    const size_t kv_row_b = active_caches_->layout().kv_row_bytes();
    const size_t idx_row_b = active_caches_->layout().idx_row_bytes();
    uint8_t* host_kv = active_caches_->kv(layer);
    uint8_t* kv_store = host_kv;
    uint8_t* idx_store = idx_cache;
    if (stage_prefill) {
        if (!ensure_prefill_host_stage(pos0 + T, full_idx, err)) return false;
        kv_store = prefill_kv_stage_;
        if (pos0 > 0 && cudaMemcpyAsync(kv_store, host_kv, (size_t) pos0 * kv_row_b, cudaMemcpyDeviceToDevice, st) !=
                            cudaSuccess) {
            err = "xing41 attention: failed staging prior host KV rows";
            return false;
        }
        if (full_idx) {
            idx_store = prefill_idx_stage_;
            if (pos0 > 0 && cudaMemcpyAsync(idx_store, idx_cache, (size_t) pos0 * idx_row_b, cudaMemcpyDeviceToDevice,
                                            st) != cudaSuccess) {
                err = "xing41 attention: failed staging prior host indexer rows";
                return false;
            }
        }
    }

    const int norm_wtype = w_qa ? w_qa->type : -1;
    const int qb_wtype = w_qb ? w_qb->type : -1;
    const int ih = geo_.idx_heads;
    const int idim = geo_.idx_dim;
    const int top_k = geo_.idx_top_k;
    const float alpha = 1.0f;
    const float beta = 0.0f;

    for (int a0 = 0; a0 < T; a0 += kAttStripe) {
        const int A = std::min(kAttStripe, T - a0);
        const float* normed_s = normed + (size_t) a0 * (size_t) E;
        const int32_t* pos_s = s_.pos + a0;
        int32_t* sel_s = s_.sel_idx + (size_t) a0 * (size_t) top_k;
        float* sub_s = s_.sub_out + (size_t) a0 * (size_t) E;
        const int64_t stripe_len = pos0 + (int64_t) a0 + (int64_t) A;
        const bool need_idx_q = full_idx && (stripe_len > (int64_t) top_k);

        // 1. All projections reading `normed_s`: quantize once and fuse Q8_0 decode GEMVs via q8x_mmvq.
        if (!quantize_act(normed_s, A, E, norm_wtype, err)) return false;
        const bool fuse_q8x = (A <= kMmvqCols) && dq8_ && q8x_mmvq_supported(E) && w_qa && w_kva &&
                              w_qa->type == 8 && w_kva->type == 8 && (!full_idx || (w_ik && w_ik->type == 8));
        if (fuse_q8x) {
            Q8xMat mats[3];
            int nm = 0;
            mats[nm++] = {w_qa->ptr, dq8_, s_.q_a, q_lora};
            mats[nm++] = {w_kva->ptr, dq8_, s_.kv_a, kv_lora + qk_rope};
            if (full_idx) mats[nm++] = {w_ik->ptr, dq8_, s_.ik, idim};
            q8x_mmvq(mats, nm, E, A, st);
            if (need_idx_q && !proj(w_iw, normed_s, s_.iw, A, ih, E, err)) return false;
        } else {
            if (!proj(w_qa, normed_s, s_.q_a, A, q_lora, E, err, /*q8_ready=*/true)) return false;
            if (!proj(w_kva, normed_s, s_.kv_a, A, kv_lora + qk_rope, E, err, /*q8_ready=*/true)) return false;
            if (full_idx) {
                if (!proj(w_ik, normed_s, s_.ik, A, idim, E, err, /*q8_ready=*/true)) return false;
                if (need_idx_q && !proj(w_iw, normed_s, s_.iw, A, ih, E, err)) return false;
            }
        }

        // 2. Q_a RMSNorm (eps = lora_rms_eps = 1e-6) -> Q_b (and on full layers > top_k, indexer.wq_b) sharing q_resid.
        kernels::rms_norm_rows(s_.q_a, q_a_norm, s_.q_resid, A, q_lora, geo_.lora_rms_eps, st);
        if (need_idx_q && !quantize_act(s_.q_resid, A, q_lora, qb_wtype, err)) return false;
        if (!proj(w_qb, s_.q_resid, s_.q, A, H * qk_hd, q_lora, err, need_idx_q)) return false;

        // 3. Interleaved YaRN RoPE on Q_rot + RMSNorm(1e-6)/RoPE/store on KV_a -> MLA KV cache.
        dsa_qkv_rope_and_store(s_.q, s_.kv_a, kv_a_norm, pos_s, A, H, qk_nope, qk_rope, kv_lora, geo_.lora_rms_eps,
                               model_.rope_step_dev(card_), kv_store, fp8, st);
        if (stage_prefill) {
            const size_t off = (size_t) (pos0 + a0) * kv_row_b;
            if (cudaMemcpyAsync(host_kv + off, kv_store + off, (size_t) A * kv_row_b, cudaMemcpyDeviceToDevice, st) !=
                cudaSuccess) {
                err = "xing41 attention: failed persisting staged KV stripe to host VMM";
                return false;
            }
        }

        // 4. Lightning Indexer (full layers) OR IndexShare reuse of sel_s (shared layers).
        // When stripe_len <= top_k, always store indexer K rows (for future > top_k tokens) while skipping
        // unused w_iqb / w_iw / iq-prep / scoring kernels and filling exact causal 0..pos indices directly.
        if (full_idx) {
            if (need_idx_q) {
                if (!proj(w_iqb, s_.q_resid, s_.iq, A, ih * idim, q_lora, err, /*q8_ready=*/true)) return false;
            }
            dsa_indexer_prepare(need_idx_q ? s_.iq : nullptr, s_.ik, kn_w, kn_b, pos_s, A, need_idx_q ? ih : 0, idim,
                                qk_rope, geo_.idx_ln_eps, model_.rope_step_dev(card_), idx_store, fp8, st);
            if (stage_prefill) {
                const size_t off = (size_t) (pos0 + a0) * idx_row_b;
                if (cudaMemcpyAsync(idx_cache + off, idx_store + off, (size_t) A * idx_row_b, cudaMemcpyDeviceToDevice,
                                    st) != cudaSuccess) {
                    err = "xing41 attention: failed persisting staged indexer stripe to host VMM";
                    return false;
                }
            }
            if (!need_idx_q) {
                dsa_indexer_select_cached(nullptr, 0, pos_s, A, top_k, sel_s, st);
            } else {
                const uint8_t* idx_read = idx_store;
                if (!stage_prefill && layer_hv && idx_stage_ && (stripe_len <= idx_stage_rows_)) {
                    dsa_stage_idx_k(idx_cache, pos_s, A, (int) idx_row_b, idx_stage_rows_, idx_stage_, st);
                    idx_read = idx_stage_;
                }

                const int stride = (int) std::max<int64_t>(stripe_len, 1);
                const bool use_tc_idx = (A > kMmvqCols) && s_.idx_q_bf16 && s_.idx_k_bf16 && s_.idx_dots &&
                                        idim == 128 && ih <= 64;
                if (use_tc_idx) {
                    const int step = std::min(A, kIdxTcRows);
                    if (!ensure_scores_buf(step, stride, err)) return false;
                    kernels::f32_to_bf16_bulk(s_.iq, s_.idx_q_bf16, (int64_t) A * ih * idim, st);
                    for (int t0 = 0; t0 < A; t0 += step) {
                        const int tw = std::min(step, A - t0);
                        const int tw_len = (int) (pos0 + (int64_t) a0 + (int64_t) t0 + (int64_t) tw);
                        if (tw_len > top_k) {
                            const uint16_t* q_bf16 = s_.idx_q_bf16 + (size_t) t0 * (size_t) ih * (size_t) idim;
                            for (int k0 = 0; k0 < tw_len; k0 += kIdxKeyTile) {
                                const int kn = std::min(kIdxKeyTile, tw_len - k0);
                                dsa_dequant_idx_k_bf16(idx_read, k0, kn, idim, fp8, s_.idx_k_bf16, st);
                                if (!ck_blas(cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, kn, tw * ih, idim, &alpha,
                                                          s_.idx_k_bf16, CUDA_R_16BF, idim, q_bf16, CUDA_R_16BF, idim,
                                                          &beta, s_.idx_dots, CUDA_R_32F, kn, CUBLAS_COMPUTE_32F,
                                                          CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                                             "BF16 TC indexer GEMM", err))
                                    return false;
                                dsa_indexer_reduce_tile(s_.idx_dots, s_.iw + (size_t) t0 * (size_t) ih, pos_s + t0, tw,
                                                        ih, idim, top_k, k0, kn, idx_scores_, stride, st);
                            }
                        }
                        dsa_indexer_select_cached(idx_scores_, stride, pos_s + t0, tw, top_k,
                                                  sel_s + (size_t) t0 * (size_t) top_k, st);
                    }
                } else {
                    const int use_stride =
                        (A <= kMmvqCols && idx_graph_stride_ >= stride) ? idx_graph_stride_ : stride;
                    const int slice = std::min(A, kIdxScoreRows);
                    if (!ensure_scores_buf(slice, use_stride, err)) return false;
                    for (int t0 = 0; t0 < A; t0 += kIdxScoreRows) {
                        const int tw = std::min(kIdxScoreRows, A - t0);
                        dsa_indexer_topk(s_.iq + (size_t) t0 * (size_t) ih * (size_t) idim,
                                         s_.iw + (size_t) t0 * (size_t) ih, idx_read, pos_s + t0, tw, ih, idim, top_k,
                                         fp8, idx_scores_, use_stride, sel_s + (size_t) t0 * (size_t) top_k, st);
                    }
                }
            }
        }

        // 5. Pre-absorbed Sparse MLA Attention.
        if (direct_kvb) {
            mla_q_absorb_direct(kv_b->ptr, kv_b->type, s_.q, A, H, qk_nope, qk_rope, v_dim, kv_lora, s_.q_lat, st);
            const int splits = (mla_split_ws_ && A <= 4) ? (mla_max_splits_ / A) : 0;
            const uint8_t* kv_read = host_kv;
            const int32_t* sel_read = sel_s;
            if (layer_hv && kv_stage_ && kv_stage_sel_) {
                dsa_gather_kv_rows(host_kv, sel_s, A, top_k, (int) kv_row_b, kv_stage_, kv_stage_sel_, st);
                kv_read = kv_stage_;
                sel_read = kv_stage_sel_;
            }
            dsa_mla_attention_preabsorbed(s_.q_lat, s_.q, kv_read, sel_read, A, H, qk_nope, top_k,
                                          attn_scale, fp8, s_.o_lat, st, mla_split_ws_, splits);
            mla_v_unabsorb_direct(kv_b->ptr, kv_b->type, s_.o_lat, A, H, qk_nope, v_dim, kv_lora, s_.o_th, st);
        } else {
            mla_pack_q_nope_f16(s_.q, A, H, qk_nope, qk_rope, s_.q_nope_ht_f16, st);

            // q_lat[h, t, c] = sum_d q_nope_ht_f16[h, t, d] * W_UK_f16[h, d, c]
            if (!ck_blas(cublasGemmStridedBatchedEx(cublas_, CUBLAS_OP_N, CUBLAS_OP_N, kv_lora, A, qk_nope, &alpha,
                                                    w_uk_f16_, CUDA_R_16F, kv_lora, (long long) qk_nope * kv_lora,
                                                    s_.q_nope_ht_f16, CUDA_R_16F, qk_nope, (long long) A * qk_nope,
                                                    &beta, s_.q_lat, CUDA_R_32F, kv_lora, (long long) A * kv_lora, H,
                                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                         "Q absorption FP16 GEMM", err))
                return false;

            // Tensor-Core FP16 MMA pre-absorbed sparse MLA attention writes o_lat_f16 directly into s_.o_lat
            // (half its FP32 capacity) and avoids the scalar FP32 kernel + f32_to_f16 conversion on sm_80+.
            uint16_t* o_lat_f16 = reinterpret_cast<uint16_t*>(s_.o_lat);
            if (!dsa_mla_attention_preabsorbed_f16(s_.q_lat, s_.q, kv_store, sel_s, A, H,
                                                   qk_nope, top_k, attn_scale, fp8, o_lat_f16, st)) {
                dsa_mla_attention_preabsorbed(s_.q_lat, s_.q, kv_store, sel_s, A, H, qk_nope,
                                              top_k, attn_scale, fp8, s_.o_lat, st);
                o_lat_f16 = reinterpret_cast<uint16_t*>(s_.q_lat);
                f32_to_f16(s_.o_lat, o_lat_f16, (int64_t) H * A * kv_lora, st);
            }

            // o_ht[h, t, v] = sum_c o_lat_f16[h, t, c] * W_UV_f16[h, v, c]
            if (!ck_blas(cublasGemmStridedBatchedEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, v_dim, A, kv_lora, &alpha,
                                                    w_uv_f16_, CUDA_R_16F, kv_lora, (long long) v_dim * kv_lora,
                                                    o_lat_f16, CUDA_R_16F, kv_lora, (long long) A * kv_lora, &beta,
                                                    s_.o_ht, CUDA_R_32F, v_dim, (long long) A * v_dim, H,
                                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                         "V unabsorption FP16 GEMM", err))
                return false;

            mla_transpose_o_f32(s_.o_ht, A, H, v_dim, s_.o_th, st);
        }
        if (!proj(w_out, s_.o_th, sub_s, A, E, H * v_dim, err)) return false;
    }
    return true;
}

}  // namespace basalt::models::xing41
