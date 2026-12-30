// src/models/xing41/forward_batch.cpp - Xing4.1-Flash multi-slot continuous batching forward pass (<= kExpertRows).
#include "models/xing41/forward.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/stq_dense.hpp"
#include "models/xing41/cache.hpp"
#include "models/xing41/kernels/mla_dsa.hpp"
#include "models/xing41/model.hpp"
#include "models/xing41/session.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <string>

namespace basalt::models::xing41 {
namespace {

bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("xing41 batch: ") + what + " failed: " + cudaGetErrorString(e);
    return false;
}

kernels::StqDenseMat make_stq_mat(const DevTensor& w, int N, int K) {
    const auto* base = static_cast<const uint8_t*>(w.ptr);
    const size_t trellis_b = ((size_t) N * (size_t) K * (size_t) w.stq_rate_n) / 128u;
    const auto* suh = reinterpret_cast<const uint16_t*>(base + trellis_b);
    const auto* svh = suh + K;
    kernels::StqDenseMat m;
    m.trellis = base;
    m.suh = suh;
    m.svh = svh;
    m.rows = N;
    m.K = K;
    m.rate_n = w.stq_rate_n;
    m.window = w.stq_window;
    return m;
}

}  // namespace

bool XingForward::init_dense_stq_decode(std::string& err) {
    if (stq_dec_base_) return true;
    const Pack& p = model_.pack();
    if (!p.has_dense_stq) return true;
    // stq_dense_mlp requires sc.max_k >= 2 * gate.K (dual gate+up activation tiles).
    const int64_t mk = std::max<int64_t>({2 * p.dense_stq_max_k, p.dense_stq_max_ff, 128});
    const int64_t mo = std::max<int64_t>({p.dense_stq_max_out, p.dense_stq_max_ff, 128});
    const size_t bytes = kernels::stq_decode_scratch_bytes(kExpertRows, mk, mo);
    if (!ck(cudaMalloc(&stq_dec_base_, bytes), "dense STQ decode scratch", err)) return false;
    kernels::stq_decode_scratch_init(stq_dec_scr_, stq_dec_base_, kExpertRows, mk, mo);
    held_bytes_ += bytes;
    return true;
}

bool XingForward::ensure_dense_stq_prompt(int chunk, std::string& err) {
    if (stq_pmt_base_ && stq_pmt_rows_ >= chunk) return true;
    free_dense_stq_prompt_scratch();
    const Pack& p = model_.pack();
    const int64_t me = std::max<int64_t>(p.dense_stq_max_k, 128);
    const int64_t mf = std::max<int64_t>({p.dense_stq_max_ff, (int64_t) chunk, 128});
    const size_t bytes = kernels::stq_prompt_scratch_bytes(chunk, me, mf);
    if (!ck(cudaMalloc(&stq_pmt_base_, bytes), "dense STQ prompt scratch", err)) return false;
    kernels::stq_prompt_scratch_init(stq_pmt_scr_, stq_pmt_base_, chunk, me, mf);
    stq_pmt_bytes_ = bytes;
    stq_pmt_rows_ = chunk;
    return true;
}

void XingForward::free_dense_stq_prompt_scratch() {
    if (stq_pmt_base_) {
        cudaFree(stq_pmt_base_);
        stq_pmt_base_ = nullptr;
    }
    stq_pmt_scr_ = kernels::StqPromptScratch{};
    stq_pmt_bytes_ = 0;
    stq_pmt_rows_ = 0;
}

void XingForward::free_dense_stq_scratch() {
    free_dense_stq_prompt_scratch();
    if (stq_dec_base_) {
        cudaFree(stq_dec_base_);
        stq_dec_base_ = nullptr;
    }
    stq_dec_scr_ = kernels::StqDecodeScratch{};
}

bool XingForward::proj_dense_stq(const DevTensor& w, const float* x, float* y, int T, int N, int K, std::string& err) {
    cudaStream_t st = model_.stream(card_);
    const kernels::StqDenseMat m = make_stq_mat(w, N, K);
    if (T <= kMmvqCols) {
        if (!stq_dec_base_ && !init_dense_stq_decode(err)) return false;
        kernels::stq_dense_gemm(m, x, /*x_bf16=*/false, y, N, T, stq_dec_scr_, st);
        return true;
    }
    if (!ensure_dense_stq_prompt(std::min(T, kAttStripe), err)) return false;
    for (int t0 = 0; t0 < T; t0 += stq_pmt_rows_) {
        const int nt = std::min(stq_pmt_rows_, T - t0);
        kernels::stq_prompt_gemm(m, x + (size_t) t0 * (size_t) K, /*x_bf16=*/false, y + (size_t) t0 * (size_t) N, N,
                                 nt, stq_pmt_scr_, st);
    }
    return true;
}

bool XingForward::run_dense_stq_mlp(const DevTensor& wg, const DevTensor& wu, const DevTensor& wd, const float* x,
                                    float* y, int T, int ff_dim, int embd_dim, std::string& err) {
    cudaStream_t st = model_.stream(card_);
    const kernels::StqDenseMat mg = make_stq_mat(wg, ff_dim, embd_dim);
    const kernels::StqDenseMat mu = make_stq_mat(wu, ff_dim, embd_dim);
    const kernels::StqDenseMat md = make_stq_mat(wd, embd_dim, ff_dim);
    if (T <= kMmvqCols) {
        if (!stq_dec_base_ && !init_dense_stq_decode(err)) return false;
        kernels::stq_dense_mlp(mg, mu, md, x, /*x_bf16=*/false, y, embd_dim, T, stq_dec_scr_, st);
        return true;
    }
    if (!ensure_dense_stq_prompt(std::min(T, kAttStripe), err)) return false;
    for (int t0 = 0; t0 < T; t0 += stq_pmt_rows_) {
        const int nt = std::min(stq_pmt_rows_, T - t0);
        kernels::stq_prompt_mlp(mg, mu, md, x + (size_t) t0 * (size_t) embd_dim, /*x_bf16=*/false,
                                y + (size_t) t0 * (size_t) embd_dim, embd_dim, nt, stq_pmt_scr_, st);
    }
    return true;
}

void XingGraphCache::clear(int device) {
    bool any = false;
    const core::OnDevice here(device);
    for (cudaGraphExec_t& ex : layer) {
        if (ex) {
            cudaGraphExecDestroy(ex);
            ex = nullptr;
            any = true;
        }
    }
    for (cudaGraphExec_t& ex : head) {
        if (ex) {
            cudaGraphExecDestroy(ex);
            ex = nullptr;
            any = true;
        }
    }
    if (any) cudaDeviceGraphMemTrim(device);
}

bool XingForward::ensure_batch_logits(std::string& err) {
    if (batch_logits_) return true;
    const size_t bytes = (size_t) kExpertRows * (size_t) geo_.n_vocab * sizeof(float);
    if (!ck(cudaMalloc(reinterpret_cast<void**>(&batch_logits_), bytes), "batch logits", err)) return false;
    held_bytes_ += bytes;
    return true;
}

bool XingForward::ensure_scores_buf(int rows, int stride, std::string& err) {
    const size_t need = (size_t) rows * (size_t) stride;
    if (need <= idx_scores_floats_) return true;
    if (idx_scores_) {
        invalidate_graphs();
        cudaFree(idx_scores_);
        idx_scores_ = nullptr;
        idx_scores_floats_ = 0;
        idx_graph_stride_ = 0;
    }
    if (!ck(cudaMalloc(reinterpret_cast<void**>(&idx_scores_), need * sizeof(float)), "indexer scores", err))
        return false;
    idx_scores_floats_ = need;
    return true;
}

bool XingForward::init_host_vmm_stage(std::string& err) {
    bool need_kv = (card_ == model_.head_card() && model_.mtp_enabled() && model_.mtp_host_vmm());
    bool need_idx = need_kv;
    for (int l = l_begin_; l < l_end_; ++l) {
        if (model_.layer_is_host_vmm(l)) {
            need_kv = true;
            if (geo_.is_full_indexer(l)) need_idx = true;
        }
    }
    if (!need_kv) return true;

    const CacheLayout cl = CacheLayout::from_geo(geo_, model_.kv_fp8());
    const size_t kv_b = (size_t) kExpertRows * (size_t) geo_.idx_top_k * cl.kv_row_bytes();
    const size_t sel_b = (size_t) kExpertRows * (size_t) geo_.idx_top_k * sizeof(int32_t);
    if (!ck(cudaMalloc(reinterpret_cast<void**>(&kv_stage_), kv_b), "host VMM kv stage", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&kv_stage_sel_), sel_b), "host VMM kv sel stage", err)) {
        free_host_vmm_stage();
        return false;
    }
    held_bytes_ += kv_b + sel_b;

    if (need_idx) {
        idx_stage_rows_ = (int) std::min<uint64_t>(context_, 131072ull);
        const size_t idx_b = (size_t) idx_stage_rows_ * cl.idx_row_bytes();
        if (!ck(cudaMalloc(reinterpret_cast<void**>(&idx_stage_), idx_b), "host VMM idx stage", err)) {
            free_host_vmm_stage();
            return false;
        }
        held_bytes_ += idx_b;
    }
    return true;
}

void XingForward::free_host_vmm_stage() {
    free_prefill_host_stage();
    if (kv_stage_) { cudaFree(kv_stage_); kv_stage_ = nullptr; }
    if (kv_stage_sel_) { cudaFree(kv_stage_sel_); kv_stage_sel_ = nullptr; }
    if (idx_stage_) { cudaFree(idx_stage_); idx_stage_ = nullptr; }
    idx_stage_rows_ = 0;
}

bool XingForward::ensure_prefill_host_stage(int64_t total_len, bool need_idx, std::string& err) {
    const CacheLayout cl = CacheLayout::from_geo(geo_, model_.kv_fp8());
    const uint64_t kv_need = (uint64_t) std::max<int64_t>(total_len, 1) * (uint64_t) cl.kv_row_bytes();
    if (kv_need > prefill_kv_stage_bytes_) {
        if (prefill_kv_stage_) { cudaFree(prefill_kv_stage_); prefill_kv_stage_ = nullptr; prefill_kv_stage_bytes_ = 0; }
        if (!ck(cudaMalloc(reinterpret_cast<void**>(&prefill_kv_stage_), (size_t) kv_need), "prefill host kv stage", err))
            return false;
        prefill_kv_stage_bytes_ = kv_need;
    }
    if (need_idx) {
        const uint64_t idx_need = (uint64_t) std::max<int64_t>(total_len, 1) * (uint64_t) cl.idx_row_bytes();
        if (idx_need > prefill_idx_stage_bytes_) {
            if (prefill_idx_stage_) { cudaFree(prefill_idx_stage_); prefill_idx_stage_ = nullptr; prefill_idx_stage_bytes_ = 0; }
            if (!ck(cudaMalloc(reinterpret_cast<void**>(&prefill_idx_stage_), (size_t) idx_need), "prefill host idx stage", err))
                return false;
            prefill_idx_stage_bytes_ = idx_need;
        }
    }
    return true;
}

void XingForward::free_prefill_host_stage() {
    if (prefill_kv_stage_) { cudaFree(prefill_kv_stage_); prefill_kv_stage_ = nullptr; }
    prefill_kv_stage_bytes_ = 0;
    if (prefill_idx_stage_) { cudaFree(prefill_idx_stage_); prefill_idx_stage_ = nullptr; }
    prefill_idx_stage_bytes_ = 0;
}

bool XingForward::attention_batch(int layer, const float* normed, const BatchSeg* segs, int n_segs, int total_rows,
                                  std::string& err) {
    cudaStream_t st = model_.stream(card_);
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
    const bool fp8 = segs[0].caches->fp8();
    const bool full_idx = geo_.is_full_indexer(layer);

    const DevTensor* w_qa = model_.tensor(layer, "attn_q_a.weight");
    const DevTensor* w_kva = model_.tensor(layer, "attn_kv_a_mqa.weight");
    const DevTensor* w_qb = model_.tensor(layer, "attn_q_b.weight");
    const DevTensor* w_out = model_.tensor(layer, "attn_output.weight");
    const DevTensor* kv_b = model_.tensor(layer, "attn_kv_b.weight");
    if (!kv_b || !kv_b->ptr) {
        err = "xing41 batch attention: missing blk." + std::to_string(layer) + ".attn_kv_b.weight";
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
    int idx_slot = -1;
    if (full_idx) {
        idx_slot = geo_.indexer_slot[(size_t) layer];
        if (idx_slot < 0) {
            err = "xing41 batch attention: full indexer layer " + std::to_string(layer) + " has invalid cache slot";
            return false;
        }
        w_ik = model_.tensor(layer, "indexer.wk.weight");
        w_iw = model_.tensor(layer, "indexer.weights_proj.weight");
        w_iqb = model_.tensor(layer, "indexer.wq_b.weight");
        kn_w = f32_weight(layer, "indexer.k_norm.weight", err);
        kn_b = f32_weight(layer, "indexer.k_norm.bias", err);
        if (!kn_w || !kn_b) return false;
    }

    bool any_long_idx = false;
    if (full_idx) {
        for (int i = 0; i < n_segs; ++i) {
            if (segs[i].pos0 + segs[i].n_tokens > (int64_t) top_k) {
                any_long_idx = true;
                break;
            }
        }
    }
    const bool need_idx_q = full_idx && any_long_idx;

    // 1. Fused input projections across all slots' rows (read each weight once).
    const int norm_wtype = w_qa ? w_qa->type : -1;
    if (!quantize_act(normed, total_rows, E, norm_wtype, err)) return false;
    const bool fuse_q8x = dq8_ && q8x_mmvq_supported(E) && w_qa && w_kva && w_qa->type == 8 && w_kva->type == 8 &&
                          (!full_idx || (w_ik && w_ik->type == 8));
    if (fuse_q8x) {
        Q8xMat mats[3];
        int nm = 0;
        mats[nm++] = {w_qa->ptr, dq8_, s_.q_a, q_lora};
        mats[nm++] = {w_kva->ptr, dq8_, s_.kv_a, kv_lora + qk_rope};
        if (full_idx) mats[nm++] = {w_ik->ptr, dq8_, s_.ik, idim};
        q8x_mmvq(mats, nm, E, total_rows, st);
        if (need_idx_q && !proj(w_iw, normed, s_.iw, total_rows, ih, E, err)) return false;
    } else {
        if (!proj(w_qa, normed, s_.q_a, total_rows, q_lora, E, err, /*q8_ready=*/true)) return false;
        if (!proj(w_kva, normed, s_.kv_a, total_rows, kv_lora + qk_rope, E, err, /*q8_ready=*/true)) return false;
        if (full_idx) {
            if (!proj(w_ik, normed, s_.ik, total_rows, idim, E, err, /*q8_ready=*/true)) return false;
            if (need_idx_q && !proj(w_iw, normed, s_.iw, total_rows, ih, E, err)) return false;
        }
    }

    // 2. Fused Q_a RMSNorm -> Q_b (and indexer.wq_b on full layers when any slot exceeds top_k).
    kernels::rms_norm_rows(s_.q_a, q_a_norm, s_.q_resid, total_rows, q_lora, geo_.lora_rms_eps, st);
    const int qb_wtype = w_qb ? w_qb->type : -1;
    if (need_idx_q && !quantize_act(s_.q_resid, total_rows, q_lora, qb_wtype, err)) return false;
    if (!proj(w_qb, s_.q_resid, s_.q, total_rows, H * qk_hd, q_lora, err, need_idx_q)) return false;
    if (need_idx_q && !proj(w_iqb, s_.q_resid, s_.iq, total_rows, ih * idim, q_lora, err, /*q8_ready=*/true)) {
        return false;
    }

    // 3. Per-slot KV RoPE/store and (on full layers) Lightning Indexer prepare + causal top-k.
    if (need_idx_q) {
        int max_nt = 1;
        int64_t max_len = 1;
        for (int i = 0; i < n_segs; ++i) {
            max_nt = std::max(max_nt, segs[i].n_tokens);
            max_len = std::max<int64_t>(max_len, segs[i].pos0 + segs[i].n_tokens);
        }
        if (!ensure_scores_buf(max_nt, (int) max_len, err)) return false;
    }
    const bool layer_hv = model_.layer_is_host_vmm(layer);
    const int kv_row_b = (int) segs[0].caches->layout().kv_row_bytes();
    const int idx_row_b = (int) segs[0].caches->layout().idx_row_bytes();

    for (int i = 0; i < n_segs; ++i) {
        const int r0 = segs[i].row0;
        const int nt = segs[i].n_tokens;
        dsa_qkv_rope_and_store(s_.q + (size_t) r0 * (size_t) H * (size_t) qk_hd,
                               s_.kv_a + (size_t) r0 * (size_t) (kv_lora + qk_rope), kv_a_norm, s_.pos + r0, nt, H,
                               qk_nope, qk_rope, kv_lora, geo_.lora_rms_eps, model_.rope_step_dev(card_),
                               segs[i].caches->kv(layer), fp8, st);
        if (full_idx) {
            const bool seg_long = (segs[i].pos0 + nt > (int64_t) top_k);
            uint8_t* idx_cache = segs[i].caches->idx_k(idx_slot);
            dsa_indexer_prepare(seg_long ? (s_.iq + (size_t) r0 * (size_t) ih * (size_t) idim) : nullptr,
                                s_.ik + (size_t) r0 * (size_t) idim, kn_w, kn_b, s_.pos + r0, nt, seg_long ? ih : 0,
                                idim, qk_rope, geo_.idx_ln_eps, model_.rope_step_dev(card_), idx_cache, fp8, st);
            if (!seg_long) {
                dsa_indexer_select_cached(nullptr, 0, s_.pos + r0, nt, top_k,
                                          s_.sel_idx + (size_t) r0 * (size_t) top_k, st);
            } else {
                const uint8_t* idx_read = idx_cache;
                if (layer_hv && idx_stage_ && segs[i].pos0 + nt <= idx_stage_rows_) {
                    dsa_stage_idx_k(idx_cache, s_.pos + r0, nt, idx_row_b, idx_stage_rows_, idx_stage_, st);
                    idx_read = idx_stage_;
                }
                const int stride = (int) std::max<int64_t>(segs[i].pos0 + nt, 1);
                dsa_indexer_topk(s_.iq + (size_t) r0 * (size_t) ih * (size_t) idim, s_.iw + (size_t) r0 * (size_t) ih,
                                 idx_read, s_.pos + r0, nt, ih, idim, top_k, fp8, idx_scores_, stride,
                                 s_.sel_idx + (size_t) r0 * (size_t) top_k, st);
            }
        }
    }

    // 4. Fused Q-absorption -> per-slot strided sparse MLA attention -> fused V-unabsorption -> fused output proj.
    const float attn_scale = yarn_attn_scale(qk_hd, geo_.yarn_factor, geo_.yarn_mscale_all_dim);
    mla_q_absorb_direct(kv_b->ptr, kv_b->type, s_.q, total_rows, H, qk_nope, qk_rope, v_dim, kv_lora, s_.q_lat, st);
    for (int i = 0; i < n_segs; ++i) {
        const int r0 = segs[i].row0;
        const int nt = segs[i].n_tokens;
        const int splits = (mla_split_ws_ && nt <= 4) ? (mla_max_splits_ / nt) : 0;
        const uint8_t* kv_read = segs[i].caches->kv(layer);
        const int32_t* sel_read = s_.sel_idx + (size_t) r0 * (size_t) top_k;
        if (layer_hv && kv_stage_ && kv_stage_sel_) {
            dsa_gather_kv_rows(kv_read, sel_read, nt, top_k, kv_row_b, kv_stage_, kv_stage_sel_, st);
            kv_read = kv_stage_;
            sel_read = kv_stage_sel_;
        }
        dsa_mla_attention_preabsorbed(s_.q_lat + (size_t) r0 * (size_t) kv_lora,
                                      s_.q + (size_t) r0 * (size_t) H * (size_t) qk_hd, kv_read,
                                      sel_read, nt, H, qk_nope, top_k, attn_scale, fp8,
                                      s_.o_lat + (size_t) r0 * (size_t) kv_lora, st, mla_split_ws_, splits,
                                      /*lat_stride=*/total_rows);
    }
    mla_v_unabsorb_direct(kv_b->ptr, kv_b->type, s_.o_lat, total_rows, H, qk_nope, v_dim, kv_lora, s_.o_th, st);
    return proj(w_out, s_.o_th, s_.sub_out, total_rows, E, H * v_dim, err);
}

bool XingForward::run_batch_layer_range(const BatchSeg* segs, int n_segs, int total_rows, bool want_logits,
                                        std::string& err) {
    const int E = geo_.n_embd;
    cudaStream_t st = model_.stream(card_);
    last_capture_ms_ = 0.0;

    struct PendGuard {
        XingForward* self = nullptr;
        ~PendGuard() {
            if (self && self->pend_.active) {
                std::string ign;
                (void) self->finish_pending_moe(ign);
            }
        }
    } pguard{this};

    for (int l = l_begin_; l < l_end_; ++l) {
        const float* attn_norm = f32_weight(l, "attn_norm.weight", err);
        if (!attn_norm) return false;
        kernels::rms_norm_rows(s_.x, attn_norm, s_.normed, total_rows, E, geo_.rms_eps, st);

        if (!attention_batch(l, s_.normed, segs, n_segs, total_rows, err)) return false;
        kernels::add_inplace(s_.x, s_.sub_out, (int64_t) total_rows * E, st);

        const float* ffn_norm = f32_weight(l, "ffn_norm.weight", err);
        if (!ffn_norm) return false;
        kernels::rms_norm_rows(s_.x, ffn_norm, s_.normed, total_rows, E, geo_.rms_eps, st);

        if (!geo_.is_dense_mlp(l)) {
            const float* gate = f32_weight(l, "ffn_gate_inp.weight", err);
            const float* bias = f32_weight(l, "ffn_exp_probs_b", err);
            if (!gate || !bias) return false;
            kernels::RouterArgs ra;
            ra.n_expert = geo_.n_expert;
            ra.n_embd = E;
            ra.k = geo_.n_used;
            ra.weight_scale = geo_.routed_scale;
            ra.gate = kernels::RouterGate::Sigmoid;
            kernels::router(s_.normed, gate, bias, total_rows, ra, s_.rlogits, s_.rids, s_.rweights, st);
        }
        if (!mlp(l, s_.normed, total_rows, err)) return false;
        kernels::add_inplace(s_.x, s_.ffn_out, (int64_t) total_rows * E, st);
    }

    if (!finish_pending_moe(err)) return false;

    if (want_logits && card_ == model_.head_card()) {
        if (!ensure_batch_logits(err)) return false;
        const float* out_norm = f32_weight(-1, "output_norm.weight", err);
        if (!out_norm) return false;

        int out_rows = 0;
        int seg_off[kExpertRows]{};
        int seg_want[kExpertRows]{};
        for (int i = 0; i < n_segs; ++i) {
            const int w = std::clamp(segs[i].want_rows, 1, segs[i].n_tokens);
            seg_off[i] = out_rows;
            seg_want[i] = w;
            const float* src = s_.x + (size_t) (segs[i].row0 + segs[i].n_tokens - w) * (size_t) E;
            kernels::rms_norm_rows(src, out_norm, s_.normed + (size_t) out_rows * (size_t) E, w, E, geo_.rms_eps, st);
            out_rows += w;
        }
        if (!proj(model_.tensor("output.weight"), s_.normed, batch_logits_, out_rows, geo_.n_vocab, E, err)) {
            return false;
        }
        const size_t v_bytes = (size_t) geo_.n_vocab * sizeof(float);
        for (int i = 0; i < n_segs; ++i) {
            const int w = seg_want[i];
            const float* src = batch_logits_ + (size_t) seg_off[i] * (size_t) geo_.n_vocab;
            if (w > 1) {
                if (!segs[i].session->ensure_row_logits(err)) return false;
                if (!ck(cudaMemcpyAsync(segs[i].session->row_logits(), src, (size_t) w * v_bytes,
                                        cudaMemcpyDeviceToDevice, st),
                        "batch row logits copy", err))
                    return false;
            }
            const float* last_src = src + (size_t) (w - 1) * (size_t) geo_.n_vocab;
            if (!ck(cudaMemcpyAsync(segs[i].session->logits(), last_src, v_bytes, cudaMemcpyDeviceToDevice, st),
                    "batch last logits copy", err))
                return false;
            segs[i].session->set_last_logit_rows(w);
        }
    }

    if (card_ == model_.head_card() && mtp_ready_) {
        for (int i = 0; i < n_segs; ++i) {
            if (!segs[i].tokens || !segs[i].mtp) continue;
            active_session_ = segs[i].session;
            active_caches_ = segs[i].caches;
            active_mtp_ = segs[i].mtp;
            if (!mtp_update_cache_from(s_.x + (size_t) segs[i].row0 * (size_t) E, segs[i].tokens, segs[i].n_tokens,
                                       segs[i].pos0, err)) {
                return false;
            }
        }
    }

    return ck(cudaGetLastError(), "batch forward launch", err);
}

bool XingForward::run_batch(const BatchSeg* segs, int n_segs, int total_rows, bool want_logits, std::string& err) {
    const core::OnDevice here(device_);
    if (!ok_) {
        err = "xing41 batch: forward pass is not initialized";
        return false;
    }
    if (n_segs <= 0 || total_rows <= 0 || total_rows > kExpertRows) {
        err = "xing41 batch: invalid segment count or total_rows";
        return false;
    }
    if (!grow_scratch(total_rows, err)) return false;
    if (!ck(cudaEventSynchronize(emb_done_), "previous batch embedding sync", err)) return false;
    if (!ensure_emb_host(total_rows, err)) return false;

    int32_t all_toks[kExpertRows]{};
    for (int i = 0; i < n_segs; ++i) {
        if (segs[i].n_tokens <= 0 || segs[i].pos0 < 0 ||
            (uint64_t) (segs[i].pos0 + segs[i].n_tokens) > context_) {
            err = "xing41 batch: segment token range exceeds context";
            return false;
        }
        for (int t = 0; t < segs[i].n_tokens; ++t) {
            h_pos_[segs[i].row0 + t] = (int32_t) (segs[i].pos0 + t);
            all_toks[segs[i].row0 + t] = segs[i].tokens[t];
        }
    }
    cudaStream_t st = model_.stream(card_);
    if (!ck(cudaMemcpyAsync(s_.pos, h_pos_, (size_t) total_rows * sizeof(int32_t), cudaMemcpyHostToDevice, st),
            "batch pos upload", err))
        return false;
    if (!embed(all_toks, total_rows, s_.x, err)) return false;
    if (!ck(cudaEventRecord(emb_done_, st), "batch emb record", err)) return false;

    return run_batch_layer_range(segs, n_segs, total_rows, want_logits, err);
}

bool XingForward::prepare_split_batch_input(const BatchSeg* segs, int n_segs, int total_rows, std::string& err) {
    const core::OnDevice here(device_);
    if (!ok_) {
        err = "xing41 batch: split forward pass is not initialized";
        return false;
    }
    if (n_segs <= 0 || total_rows <= 0 || total_rows > kExpertRows) {
        err = "xing41 batch: invalid split batch size";
        return false;
    }
    if (!grow_scratch(total_rows, err)) return false;
    if (!ck(cudaEventSynchronize(emb_done_), "previous split batch pos sync", err)) return false;
    if (!ensure_emb_host(total_rows, err)) return false;

    for (int i = 0; i < n_segs; ++i) {
        if (segs[i].n_tokens <= 0 || segs[i].pos0 < 0 ||
            (uint64_t) (segs[i].pos0 + segs[i].n_tokens) > context_) {
            err = "xing41 batch: split segment token range exceeds context";
            return false;
        }
        for (int t = 0; t < segs[i].n_tokens; ++t) {
            h_pos_[segs[i].row0 + t] = (int32_t) (segs[i].pos0 + t);
        }
    }
    cudaStream_t st = model_.stream(card_);
    if (!ck(cudaMemcpyAsync(s_.pos, h_pos_, (size_t) total_rows * sizeof(int32_t), cudaMemcpyHostToDevice, st),
            "split batch pos upload", err))
        return false;
    return ck(cudaEventRecord(emb_done_, st), "split batch pos record", err);
}

bool XingForward::run_batch_from_hidden(const BatchSeg* segs, int n_segs, int total_rows, bool want_logits,
                                        std::string& err) {
    const core::OnDevice here(device_);
    return run_batch_layer_range(segs, n_segs, total_rows, want_logits, err);
}

}  // namespace basalt::models::xing41
