#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_two_pass.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include <cuda_fp16.h>
#include "basalt/prefill/i8_gemm.hpp"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <exception>
#include <string>

namespace basalt::prefill {
using namespace detail;

// Choose post-selection sparse staging vs overlapped full-history DMA for a streamed QSA layer.
// Full-history DMA runs on `history_copy` behind `gdn_ahead` intervening GDN layers, sharing the link with any
// non-resident expert transfers during those layers; sparse staging runs synchronously after top-k over the estimated
// unique pages. Pricing uses the fixed link and memory bandwidth figures so dispatch stays deterministic.
bool Prefill::Run::Chunk::use_sparse_history(const core::QsaState& st, int64_t gdn_ahead, int stage_mode) const {
    constexpr int64_t kSparseMinPast = 16384;
    constexpr int64_t kSparseMaxT = 16384;
    if (st.kv_mode != 1 || st.kv_disk != nullptr || st.kv_hybrid || p0 <= 0 || T <= 0) return false;
    const int fmt = core::qsa_kv_format(st);
    if (!basalt::kernels::kv_stage_selected_ready(fmt, s)) return false;
    const int64_t history_pages = (p0 + s.page_size - 1) / s.page_size;
    const uint64_t mask_bytes = (uint64_t) ((history_pages + 31) / 32) * sizeof(uint32_t);
    if (mask_bytes > m.attn_bytes) return false;
    if (stage_mode == 3) return true;
    if (stage_mode == 2) return false;
    if (p0 < kSparseMinPast || T > kSparseMaxT) return false;

    const double block_bytes = (double) basalt::kernels::kv_block_bytes(s, fmt);
    const double h2d_gbps = m.link_gbps > 0.0 ? m.link_gbps : 28.0;
    const double bw_gbps = m.card_bw_gbps > 0.0 ? std::clamp(m.card_bw_gbps, 200.0, 4000.0) : 1800.0;
    // Intervening GDN+MoE compute window vs PCIe H2D time already occupied by non-resident experts.
    constexpr double kGdnLayerWeightGb = 1.55;
    const double gdn_layer_ms = (kGdnLayerWeightGb / bw_gbps) * 1e3 + 0.0004 * (double) T * (1800.0 / bw_gbps);
    const double gdn_hide_ms = gdn_ahead > 0 ? (double) gdn_ahead * gdn_layer_ms : 0.0;
    double expert_pcie_ms = 0.0;
    if (gdn_ahead > 0 && m.src != nullptr && !g.dense() && g.n_expert > 0 && lay0.max_blob > 0) {
        const int64_t stage_layers = std::max<int64_t>(1, LE - LB);
        const int64_t total_exp = stage_layers * g.n_expert;
        const int64_t res_slots = m.cache != nullptr ? std::min<int64_t>(m.cache->slots(), total_exp) : 0;
        const double ram_frac = (double) (total_exp - res_slots) / (double) total_exp;
        if (ram_frac > 0.0) {
            const double active_frac = stream_all ? 1.0 : std::min(1.0, (double) (T * K) / (double) g.n_expert);
            const double expert_bytes = (double) gdn_ahead * active_frac * ram_frac * (double) g.n_expert * (double) lay0.max_blob;
            expert_pcie_ms = expert_bytes / (h2d_gbps * 1e6);
        }
    }
    // When RAM-streamed experts already saturate the H2D copy engine, async full DMA stalls behind queued expert
    // transfers; the SM sparse kernel bypasses the copy engine FIFO and skips unselected/resident pages.
    if (expert_pcie_ms > 0.0 && expert_pcie_ms >= gdn_hide_ms) return true;

    const double full_dma_ms = ((double) history_pages * block_bytes) / (h2d_gbps * 1e6);
    const double exposed_ov_ms = std::max(0.0, full_dma_ms - std::max(0.0, gdn_hide_ms - expert_pcie_ms));
    const int64_t est_unique = std::min<int64_t>(history_pages, 5000 + T * 22);
    const double sparse_ms = ((double) est_unique * block_bytes) / (0.85 * h2d_gbps * 1e6);
    return sparse_ms < exposed_ov_ms;
}

// Decide staging mode once per upcoming QSA layer and launch full-history H2D behind intervening GDN layers.
bool Prefill::Run::Chunk::stage_history(int64_t l) {
    if (grouped_stage_live || p0 == 0 || !m.history_copy || history_stage != HistoryStage::Undecided) return true;
    size_t next = step_i;
    while (next < steps.size() && steps[next].qsa_slot < 0) ++next;
    if (next == steps.size()) return true;
    const int64_t qsa_l = steps[next].layer;
    const auto& st = ss.qsa_states[steps[next].qsa_slot];
    if (st.kv_mode != 1 || st.kv_disk != nullptr) return true;
    const bool need_warm_seed = !st.kv_hybrid && c0 + T == run.n && st.map.ctl != nullptr &&
                                st.map.n_slots >= basalt::kernels::kKvStreamMinSlots && m.sel_scores != nullptr;
    if (skip_last_layer_tail(qsa_l) && !need_warm_seed) {
        history_stage = HistoryStage::InlineFull;
        return true;
    }
    static const int stage_mode = (int) basalt::core::exp_flag("kv_stage_mode", 0);
    if (stage_mode == 1) {
        history_stage = HistoryStage::InlineFull;
        return true;
    }
    int64_t gdn_ahead = (int64_t) (next - step_i);
    // The first chunk runs a device-wide checkpoint after layer LB, ending any concurrent copy overlap there.
    if (c0 == 0 && l == LB && gdn_ahead > 1) gdn_ahead = 1;
    if (use_sparse_history(st, gdn_ahead, stage_mode)) {
        history_stage = HistoryStage::Sparse;
        return true;
    }
    if (gdn_ahead == 0) {
        history_stage = HistoryStage::InlineFull;
        return true;
    }
    if (cudaEventRecord(m.stage_available, m.cs) != cudaSuccess ||
        cudaStreamWaitEvent(m.history_copy, m.stage_available, 0) != cudaSuccess) {
        err = "prefill: ordering the history copy";
        return false;
    }
    const int fmt = core::qsa_kv_format(st);
    const int64_t n_blocks = (p0 + s.page_size - 1) / s.page_size;
    if (!basalt::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table), st.host, fmt, n_blocks, s, m.history_copy)) {
        err = "prefill: queueing history copy";
        return false;
    }
    if (cudaEventRecord(m.history_done, m.history_copy) != cudaSuccess) {
        err = "prefill: recording the history copy";
        return false;
    }
    history_stage = HistoryStage::AsyncFull;
    m.history_busy = true;
    return true;
}

bool Prefill::Run::Chunk::qsa(const core::LayerView& v, bool kv_only) {
    // ======================= QSA =======================
    qsa_index = cur->qsa_slot;
    const core::QsaState& st = ss.qsa_states[qsa_index];
    const core::WeightRef *wq = need(v, "attn_q.weight", err), *wk = need(v, "attn_k.weight", err),
                          *wv = need(v, "attn_v.weight", err), *wo = need(v, "attn_output.weight", err),
                          *wik = need(v, "indexer.k_proj.weight", err),
                          *wiq = need(v, "indexer.q_proj.weight", err),
                          *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                          *wiqn = need(v, "indexer.q_norm.weight", err),
                          *wikn = need(v, "indexer.k_norm.weight", err);
    if (!wq || !wk || !wv || !wo || !wik || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
    const bool staged = st.kv_mode == 1;
    const bool disk_kv = staged && st.kv_disk != nullptr;
    const bool need_warm_seed = staged && !st.kv_hybrid && c0 + T == run.n && st.map.ctl != nullptr &&
                                st.map.n_slots >= basalt::kernels::kKvStreamMinSlots && m.sel_scores != nullptr;
    const bool need_select = !kv_only || need_warm_seed;
    using basalt::models::qwen4exp::Proj;
    const int64_t KVW = s.n_head_kv * s.head_dim;
    // the indexer's products read the int8 copies the first product's plane holds, are BF16 matrices of their own,
    // or hold the dense STQ-Trellis form (meta.dense_stq): the BF16 image's rows, their FP32 rows left as they are
    const bool idx_i8 = need_select ? (wiq->i8 != nullptr && wik->i8 != nullptr) : wik->i8 != nullptr;
    const bool idx_stq = need_select ? (wiq->has_stq() || wik->has_stq()) : wik->has_stq();
    auto indexer_bf16 = [&]() {
        if (!bf16_proj(m.gemm, wik, m.mixed_bf, m.idx_raw, T, v.name("indexer.k_proj.weight"), err)) return false;
        return !need_select || bf16_proj(m.gemm, wiq, m.mixed_bf, m.q_idx, T, v.name("indexer.q_proj.weight"), err);
    };
    auto indexer_i8 = [&](const uint16_t* x) {
        if (need_select)
            return dense_proj(m.gemm, false, v, x, T,
                              {{"indexer.q_proj.weight", wiq, m.q_idx}, {"indexer.k_proj.weight", wik, m.idx_raw}}, err);
        return dense_proj(m.gemm, false, v, x, T, {{"indexer.k_proj.weight", wik, m.idx_raw}}, err);
    };
    auto indexer_stq = [&]() {
        if (need_select)
            return dense_proj(m.gemm, false, v, m.mixed_h, T,
                              {{"indexer.q_proj.weight", wiq, m.q_idx}, {"indexer.k_proj.weight", wik, m.idx_raw}}, err,
                              i8::Epilogue::Store, &m, m.mixed_bf);
        return dense_proj(m.gemm, false, v, m.mixed_h, T, {{"indexer.k_proj.weight", wik, m.idx_raw}}, err,
                          i8::Epilogue::Store, &m, m.mixed_bf);
    };
    // the out-projection LoRA is applied in the staged branch below, so this line must not refuse kLoopO
    if (m.qsa_bf16) {
        if (m.qsa_staging) {
            // the products in FP32, the LoRAs after their projection, one narrowing; the attention's pointers
            // alias those FP32 rows, which the layout reserved for exactly this
            if (!dense_proj(m.gemm, g.native_dense, v, m.mixed_h, T, {{"attn_q.weight", wq, m.Qf}, {"attn_k.weight", wk, m.Kc},
                                                                      {"attn_v.weight", wv, m.Vc}}, err, i8::Epilogue::Store) ||
                !(idx_i8 ? dense_proj(m.gemm, false, v, g.native_dense ? m.mixed_h : nullptr, T, {{"indexer.q_proj.weight", wiq, m.q_idx},
                                                                 {"indexer.k_proj.weight", wik, m.idx_raw}}, err)
                         : indexer_bf16()))
                return false;
            if (!lora(core::kLoopQ, m.mixed, N, m.Qf, g.n_head * 2 * g.head_dim) ||
                !lora(core::kLoopK, m.mixed, N, m.Kc, g.n_head_kv * g.head_dim) ||
                !lora(core::kLoopV, m.mixed, N, m.Vc, g.n_head_kv * g.head_dim))
                return false;
            r_narrow((uint16_t*) m.Qf, T * 2 * ZV, m.cs);
            r_narrow((uint16_t*) m.Kc, T * 512, m.cs);
            r_narrow((uint16_t*) m.Vc, T * 512, m.cs);
        } else {
            // q_full, K and V leave the product as BF16 rows; the indexer's two products reuse the plane the first one
            // filled (a native first product fills none: they round the FP16 rows themselves) and stay FP32 (their rows
            // are small)
            if (kv_only) {
                if (!dense_proj(m.gemm, g.native_dense, v, m.mixed_h, T,
                                {{"attn_k.weight", wk, m.Kb}, {"attn_v.weight", wv, m.Vb}}, err, i8::Epilogue::StoreBF16,
                                &m, m.mixed_bf) ||
                    !(idx_stq ? indexer_stq()
                              : idx_i8 ? indexer_i8((g.native_dense || (wk->has_stq() && wv->has_stq())) ? m.mixed_h : nullptr)
                                       : indexer_bf16()))
                    return false;
                adapt(v.layer(), {{Proj::K, m.Kb, KVW}, {Proj::V, m.Vb, KVW}}, m.mixed_h);
            } else {
                if (!dense_proj(m.gemm, g.native_dense, v, m.mixed_h, T,
                                {{"attn_q.weight", wq, m.Qfb}, {"attn_k.weight", wk, m.Kb}, {"attn_v.weight", wv, m.Vb}}, err,
                                i8::Epilogue::StoreBF16, &m, m.mixed_bf) ||
                    !(idx_stq ? indexer_stq()
                              : idx_i8 ? indexer_i8((g.native_dense || (wq->has_stq() && wk->has_stq() && wv->has_stq())) ? m.mixed_h : nullptr)
                                       : indexer_bf16()))
                    return false;
                adapt(v.layer(), {{Proj::Q, m.Qfb, 2 * ZV}, {Proj::K, m.Kb, KVW}, {Proj::V, m.Vb, KVW}}, m.mixed_h);
            }
        }
        norm_rope(m.Kb, s.n_head_kv * 256, 256, m.Kb, s.n_head_kv * 256, 256, (const float*) wkn->data, T, s.n_head_kv, 256, EPS, p0,
                  basalt::kernels::rope_scaling(), m.cs);
    } else {
        if (kv_only) {
            if ((idx_i8 || idx_stq) && !g.native_dense) {
                if (need_select) {
                    if (!dense_proj(m.gemm, false, v, m.mixed_h, T,
                                    {{"attn_k.weight", wk, m.Kc}, {"attn_v.weight", wv, m.Vc},
                                     {"indexer.q_proj.weight", wiq, m.q_idx}, {"indexer.k_proj.weight", wik, m.idx_raw}}, err,
                                    i8::Epilogue::Store, &m, m.mixed_bf))
                        return false;
                } else if (!dense_proj(m.gemm, false, v, m.mixed_h, T,
                                       {{"attn_k.weight", wk, m.Kc}, {"attn_v.weight", wv, m.Vc},
                                        {"indexer.k_proj.weight", wik, m.idx_raw}}, err,
                                       i8::Epilogue::Store, &m, m.mixed_bf)) {
                    return false;
                }
            } else if (!dense_proj(m.gemm, g.native_dense, v, m.mixed_h, T,
                                   {{"attn_k.weight", wk, m.Kc}, {"attn_v.weight", wv, m.Vc}}, err,
                                   i8::Epilogue::Store, &m, m.mixed_bf) ||
                       !(idx_stq ? indexer_stq() : idx_i8 ? indexer_i8(m.mixed_h) : indexer_bf16())) {
                return false;
            }
            adapt(v.layer(), {{Proj::K, m.Kc, KVW}, {Proj::V, m.Vc, KVW}}, m.mixed_h, true);
        } else {
            if ((idx_i8 || idx_stq) && !g.native_dense) {
                if (!dense_proj(m.gemm, false, v, m.mixed_h, T,
                                {{"attn_q.weight", wq, m.Qf}, {"attn_k.weight", wk, m.Kc}, {"attn_v.weight", wv, m.Vc},
                                 {"indexer.q_proj.weight", wiq, m.q_idx}, {"indexer.k_proj.weight", wik, m.idx_raw}}, err,
                                i8::Epilogue::Store, &m, m.mixed_bf))
                    return false;
            } else if (!dense_proj(m.gemm, g.native_dense, v, m.mixed_h, T,
                                   {{"attn_q.weight", wq, m.Qf}, {"attn_k.weight", wk, m.Kc}, {"attn_v.weight", wv, m.Vc}}, err,
                                   i8::Epilogue::Store, &m, m.mixed_bf) ||
                       !(idx_stq ? indexer_stq() : idx_i8 ? indexer_i8(m.mixed_h) : indexer_bf16())) {
                return false;
            }
            adapt(v.layer(), {{Proj::Q, m.Qf, 2 * ZV}, {Proj::K, m.Kc, KVW}, {Proj::V, m.Vc, KVW}}, m.mixed_h, true);
        }
        if (!lora(core::kLoopK, m.mixed, N, m.Kc, g.n_head_kv * g.head_dim) ||
            !lora(core::kLoopV, m.mixed, N, m.Vc, g.n_head_kv * g.head_dim) ||
            !lora(core::kLoopQ, m.mixed, N, m.Qf, g.n_head * 2 * g.head_dim))
            return false;
        norm_rope(m.Kc, s.n_head_kv * 256, 256, m.Kc, s.n_head_kv * 256, 256, (const float*) wkn->data, T, s.n_head_kv, 256, EPS, p0,
                  basalt::kernels::rope_scaling(), m.cs);
    }
    // KV streaming: this layer's cells [0, p0) come in from the host copy (or disk backing) to the staging pool
    // (overlapped on history_copy during the preceding GDN layers or sparsely after selection on deep
    // continuations), and the chunk's cells go to the staging pool, VRAM resident slots, and either disk backing or
    // async bulk D2H to the host copy when page-aligned.
    const basalt::kernels::KvHostPools& stage_pool =
        (grouped_stages != nullptr && qsa_index >= grouped_qsa_base &&
         qsa_index < grouped_qsa_base + grouped_qsa_count)
            ? grouped_stages[qsa_index - grouped_qsa_base]
            : m.stage;
    const HistoryStage mode = history_stage;
    history_stage = HistoryStage::Undecided;
    const bool kv_only_no_hist = kv_only && !need_warm_seed;
    const bool sparse_history = !kv_only_no_hist && staged && !disk_kv && mode == HistoryStage::Sparse;
    // Disk backing: a chunk that is short against its history (at least 3 history blocks a token) reads only the
    // selected blocks, after the selection.  A longer one selects nearly every block, so it reads them all here, while
    // the GPU still projects the chunk.  The block the chunk starts inside is always read here: the append completes
    // it.  --exp kv_stage_mode=1 reads all.
    static const bool disk_full = basalt::core::exp_flag("kv_stage_mode", 0) == 1;
    const int64_t disk_blocks = disk_kv ? p0 / s.page_size : 0;
    const bool disk_selected = !kv_only_no_hist && !grouped_stage_live && disk_blocks >= 3 * T && !disk_full &&
                               (uint64_t) ((disk_blocks + 31) / 32) * sizeof(uint32_t) <= m.attn_bytes;
    if (staged && !grouped_stage_live && m.history_busy) {
        if (cudaStreamWaitEvent(m.cs, m.history_done, 0) != cudaSuccess) {
            err = "prefill: waiting for history stream";
            return false;
        }
        m.history_busy = false;
    }
    if (staged && !grouped_stage_live && mode != HistoryStage::AsyncFull && !sparse_history) {
        if (disk_kv) {
            const int64_t need_blocks = (p0 + s.page_size - 1) / s.page_size;
            const int64_t skip_blocks = (kv_only_no_hist || disk_selected) ? disk_blocks : 0;
            if ((!kv_only_no_hist || need_blocks > skip_blocks) &&
                !st.kv_disk->stage_to_device(st.kv_disk_layer, pools_of(stage_pool, m.ident_table),
                                             need_blocks, m.cs, err, skip_blocks))
                return false;
        } else if (p0 > 0 && !kv_only_no_hist) {
            if (!basalt::kernels::kv_stage_from_host(pools_of(stage_pool, m.ident_table), st.host,
                                                     core::qsa_kv_format(st),
                                                     (p0 + s.page_size - 1) / s.page_size, s, m.cs)) {
                err = "prefill: staging KV history";
                return false;
            }
        }
    }
    const bool bulk_d2h = staged && !disk_kv && m.history_copy != nullptr && !st.kv_hybrid &&
                          (p0 % s.page_size == 0) && ((p0 + T) % s.page_size == 0);
    const basalt::kernels::KvHostPools* host_w = (disk_kv || bulk_d2h) ? nullptr : &st.host;
    if (m.qsa_bf16) {   // the default int8 / FP16 KV or NVFP4
        if (st.kv_fp4)
            basalt::kernels::kv_append_fp4_bf16(st.k_q4, st.v_q4, st.page_table, p0, T, m.Kb, m.Vb, s, m.cs,
                                                host_w, staged ? &stage_pool : nullptr);
        else
            kv_append(m.Kb, m.Vb, T, p0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs,
                      host_w, staged ? &stage_pool : nullptr, (int) s.n_head_kv);
    } else if (st.kv_hybrid) {   // K8V4: K INT8 unrotated, V rotated Q4_0 (only V and the output rotate)
        basalt::kernels::fwht256_inplace_cuda(m.Vc, T * s.n_head_kv, m.cs);
        kv_append(m.Kc, m.Kc, T, p0, st.page_table, s.page_size, nullptr, nullptr,
                  st.k_q, st.k_q, st.k_scale, st.k_scale, m.cs, nullptr,   // mode 0: no host mirror
                  staged ? &stage_pool : nullptr, (int) s.n_head_kv);
        basalt::kernels::kv_append_q4(st.v_q4, st.v_q4, st.page_table, p0, T, m.Vc, m.Vc, s, m.cs,
                                      nullptr, staged ? &stage_pool : nullptr);
    } else {
        if (st.kv_rot) {   // rotated K and V (kv_q4.hpp), the queries below too, the output back
            basalt::kernels::fwht256_inplace_cuda(m.Kc, T * s.n_head_kv, m.cs);
            basalt::kernels::fwht256_inplace_cuda(m.Vc, T * s.n_head_kv, m.cs);
        }
        if (st.kv_k8v5)
            basalt::kernels::kv_append_k8v5(st.k_q80, st.v_q51, st.page_table, p0, T, m.Kc, m.Vc, s, m.cs,
                                            (disk_kv || bulk_d2h) ? nullptr : st.host.k_q80,
                                            (disk_kv || bulk_d2h) ? nullptr : st.host.v_q51,
                                            staged ? stage_pool.k_q80 : nullptr, staged ? stage_pool.v_q51 : nullptr);
        else if (st.kv_q4)
            basalt::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, p0, T, m.Kc, m.Vc, s, m.cs,
                                          host_w, staged ? &stage_pool : nullptr, st.kv_fp4);
        else
            kv_append(m.Kc, m.Vc, T, p0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs,
                      host_w, staged ? &stage_pool : nullptr, (int) s.n_head_kv);
    }
    if (disk_kv) {
        const int64_t b0 = p0 / s.page_size;
        const int64_t b_complete = (p0 + T) / s.page_size;
        if (grouped_stage_live) {
            if (b_complete > b0) {
                const basalt::kernels::QsaAttnPools full_stage = pools_of(stage_pool, m.ident_table);
                if (m.history_copy != nullptr && m.stage_append_done != nullptr && m.history_done != nullptr) {
                    if (!st.kv_disk->begin_flush_from_stage(st.kv_disk_layer, full_stage, b0, b_complete - b0, m.cs,
                                                            m.history_copy, m.stage_append_done, m.history_done, err))
                        return false;
                } else {
                    basalt::kernels::QsaAttnPools src = full_stage;
                    const int64_t row_off = b0 * s.n_head_kv * s.page_size;
                    if (st.kv_int8) {
                        src.k_q += row_off * s.head_dim;
                        src.v_q += row_off * s.head_dim;
                        src.k_scale += row_off * (s.head_dim / basalt::kernels::KV_Q8_GROUP);
                        src.v_scale += row_off * (s.head_dim / basalt::kernels::KV_Q8_GROUP);
                    } else {
                        src.k_pool += row_off * s.head_dim;
                        src.v_pool += row_off * s.head_dim;
                    }
                    if (!st.kv_disk->flush_from_stage(st.kv_disk_layer, src, b0, b_complete - b0, m.cs, err))
                        return false;
                }
            }
        } else {
            const int64_t prev_fl = st.kv_disk->flushed_blocks(st.kv_disk_layer);
            if (b0 < prev_fl)
                st.kv_disk->rewind_blocks(st.kv_disk_layer, b0);
            else if (b0 > prev_fl) {
                if (!st.kv_disk->flush_committed(st.kv_disk_layer, b0, err)) return false;
                basalt::kernels::kv_disk_idx_q8p_quantize_range(
                    st.idx_pooled, st.idx_pooled_stride, st.kv_disk->prefetch_dev(st.kv_disk_layer),
                    prev_fl, b0, m.cs);
            }
            if (b_complete > b0) {
                // flush the blocks this chunk completed, [b0, b_complete), from the stage
                basalt::kernels::QsaAttnPools src = pools_of(stage_pool, m.ident_table);
                const int64_t row_off = b0 * s.n_head_kv * s.page_size;
                if (st.kv_int8) {
                    src.k_q += row_off * s.head_dim;
                    src.v_q += row_off * s.head_dim;
                    src.k_scale += row_off * (s.head_dim / basalt::kernels::KV_Q8_GROUP);
                    src.v_scale += row_off * (s.head_dim / basalt::kernels::KV_Q8_GROUP);
                } else {
                    // unquantized FP16 KV: the staging pools are raw fp16, no scales
                    src.k_pool += row_off * s.head_dim;
                    src.v_pool += row_off * s.head_dim;
                }
                if (!st.kv_disk->flush_from_stage(st.kv_disk_layer, src, b0, b_complete - b0, m.cs, err)) return false;
            }
            if ((p0 + T) % s.page_size != 0) {
                if (!st.kv_disk->copy_tail_block_to_ring(st.kv_disk_layer, pools_of(stage_pool, m.ident_table), b_complete,
                                                         m.cs, err))
                    return false;
            }
        }
    } else if (bulk_d2h) {
        if (cudaEventRecord(m.stage_append_done, m.cs) != cudaSuccess ||
            cudaStreamWaitEvent(m.history_copy, m.stage_append_done, 0) != cudaSuccess) {
            err = "prefill: ordering host KV save";
            return false;
        }
        if (!basalt::kernels::kv_save_to_host(pools_of(stage_pool, m.ident_table), st.host, core::qsa_kv_format(st),
                                              p0 / s.page_size, (p0 + T) / s.page_size, s, m.history_copy)) {
            err = "prefill: queueing host KV save";
            return false;
        }
        if (cudaEventRecord(m.history_done, m.history_copy) != cudaSuccess) {
            err = "prefill: recording host KV save";
            return false;
        }
        m.history_busy = true;
    }
    // NVFP4 (kv_fp4 implies kv_rot) over the pools the gated kernel takes: the gated prompt attention rotates q
    // in its prologue and the output back in its epilogue and runs the gate itself, so q stays UNROTATED here.
    const bool fused = st.kv_fp4 && !st.kv_hybrid;
    if (!kv_only) {
        // q from q_full's q halves, normed and rotated
        if (m.qsa_bf16)
            norm_rope(m.Qfb, NH * 512, 512, m.qb, ZV, 256, (const float*) wqn->data, T, NH, 256, EPS, p0,
                      basalt::kernels::rope_scaling(), m.cs);
        else
            norm_rope(m.Qf, NH * 512, 512, m.q, ZV, 256, (const float*) wqn->data, T, NH, 256, EPS, p0,
                      basalt::kernels::rope_scaling(), m.cs);
        // nothing reads m.q between here and the attention calls below (m.q_idx is a separate buffer)
        if (st.kv_rot && !fused) basalt::kernels::fwht256_inplace_cuda(m.q, T * NH, m.cs);
    }
    if (need_select)
        norm_rope(m.q_idx, IDXQ, IDXD, m.q_idx, IDXQ, IDXD, (const float*) wiqn->data, T, 4, IDXD, EPS, p0,
                  basalt::kernels::rope_scaling(), m.cs);
    // the indexer appends, token by token; then scores + selection for many queries at once:
    // a query reads completed blocks (final once completed) and `dead` for its own tail block
    const basalt::kernels::QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_pooled_stride, st.idx_block_pos};
    // the chunk's appends in three launches instead of one per token (the same end state:
    // the queries below read it only after the whole chunk is appended).
    try {
        basalt::kernels::native_qsa_indexer_append_batch(m.idx_raw, T, p0, 0, (const float*) wikn->data,
                                                         EPS, ib, s, st.max_cells,
                                                         basalt::kernels::rope_scaling(), m.cs);
    } catch (const std::exception& e) {
        // which state this ran on, so a call that names the wrong one says so: the layer, its QSA ordinal, the
        // session's layer range and cells, and the state's own cells.
        err = std::string("prefill indexer: layer ") + std::to_string(v.layer()) + " (state " +
              std::to_string(qsa_index) + " of session [" + std::to_string(ss.layer_lo) + ", " +
              std::to_string(ss.layer_hi) + ") cells " + std::to_string(ss.max_cells) + ", states " +
              std::to_string(ss.qsa_ord0) + " +" + std::to_string(ss.qsa_alloc) + ", state cells " +
              std::to_string(st.max_cells) + "): " + e.what();
        return false;
    }
    if (st.kv_disk != nullptr && st.kv_disk_layer >= 0) {
        const int64_t b0 = p0 / s.idx_block;
        const int64_t b1 = (p0 + T) / s.idx_block;
        if (b1 > b0)
            basalt::kernels::kv_disk_idx_q8p_quantize_range(st.idx_pooled, st.idx_pooled_stride,
                                                            st.kv_disk->prefetch_dev(st.kv_disk_layer), b0, b1, m.cs);
    }
    if (!need_select) {
        ++qsa_index;
        return true;
    }
    // A call whose last query has two_pass::kMinBlocks blocks or more takes the two-pass scores (qsa_two_pass.hpp):
    // qsa_block_topk returns the cells it returns from the 3xTF32 row.  Its scratch is m.attn, which the attention below
    // writes and nothing reads before; the key norms are this layer's and chunk's (the appends above are complete).
    // --exp qsa_select_3x=1 scores every call in 3xTF32; --exp qsa_two_pass_check=1 compares each two-pass call with
    // the 3xTF32 scores and ids of the same queries (the counts are logged at the prompt's end).
    namespace tp = basalt::kernels::two_pass;
    static const bool tp_off = basalt::core::exp_flag("qsa_select_3x", 0) != 0;
    static const bool tp_check = !tp_off && basalt::core::exp_flag("qsa_two_pass_check", 0) != 0;
    const uint64_t tp_bytes = m.attn_bytes;
    const int64_t tp_nbid = (int64_t) m.steps_host[(size_t) ((T - 1) * basalt::kernels::kStepCount +
                                                             basalt::kernels::kStepNBid)];
    // the two-pass keys are prepared once, for a card where the BF16 scorer declines
    bool tp_ok = false, tp_tried = false;
    // The BF16 scorer's rows are as wide as the chunk's last query reaches, not as wide as the longest context the start
    // allows: the scores scratch (sel_batch rows of max_blocks) holds proportionally more queries a call, so a short
    // context scores and selects wide windows (full grids, few launches) where a long one keeps its rows.  Every
    // kernel takes the row stride as a parameter and writes only below the query's own block count: the ids do not change.
    int64_t sel_win = m.sel_batch, stream_win = m.sel_batch, sel_stride = m.max_blocks;
    const bool bf_ready = basalt::kernels::qsa_block_scores_bf16_ready(s);
    if (bf_ready) {
        static std::atomic<int> l2_bytes[64];
        int dev = 0;
        cudaGetDevice(&dev);
        int l2 = (dev >= 0 && dev < 64) ? l2_bytes[dev].load(std::memory_order_relaxed) : 0;
        if (l2 == 0 && dev >= 0 && dev < 64) {
            cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev);
            l2_bytes[dev].store(l2 > 0 ? l2 : -1, std::memory_order_relaxed);
        }
        const int64_t cols = std::min<int64_t>(m.max_blocks, (tp_nbid + 2 + 63) / 64 * 64);
        // Keep a materialized score window resident in L2 between scorer and top-k: cap at 24 MiB on large L2 cards
        // and 3/4 of smaller L2s, aligned to BF_QT = 128. Streaming selection does not materialize scores, so keep
        // its window at full 256-row slices (stream_win) instead of shrinking it with the L2 score cap.
        const int64_t l2_cap = l2 > 0 ? (int64_t) l2 * 3 / 4 : (24ll << 20);
        const int64_t budget = std::min<int64_t>(24ll << 20, l2_cap);
        const int64_t max_rows = std::min<int64_t>((m.sel_batch * m.max_blocks) / cols, 4096);
        const int64_t lo = std::min<int64_t>(128, max_rows);
        sel_win = std::clamp<int64_t>((budget / (cols * 4)) / 128 * 128, lo, max_rows);
        stream_win = max_rows >= 256 ? (max_rows / 256 * 256) : max_rows;
        sel_stride = cols;
    }
    const bool stream_ok = bf_ready && IDXQ == 512 && IDXD == 128 && !tp_check;
    for (int64_t t0 = 0; t0 < T;) {
        const int32_t* steps0 = m.steps_dev + t0 * basalt::kernels::kStepCount;
        if (stream_ok) {
            const int64_t snb = std::min<int64_t>(stream_win, T - t0);
            const int64_t sact = (int64_t) m.steps_host[(size_t) ((t0 + snb - 1) * basalt::kernels::kStepCount +
                                                                  basalt::kernels::kStepNBid)] + 1;
            if (sact > 16384 &&
                basalt::kernels::qsa_prompt_stream(st.idx_pooled, st.idx_pooled_stride, m.q_idx + t0 * IDXQ, steps0,
                                                    m.steps_host.data() + t0 * basalt::kernels::kStepCount, snb,
                                                    sel_stride, m.cap, s, m.sel_scores, m.sel_ids + t0 * m.cap,
                                                    m.attn, tp_bytes, m.cs)) {
                t0 += snb;
                continue;
            }
        }
        const int64_t nb = std::min<int64_t>(sel_win, T - t0);
        // the grid reaches the batch's last query's n_bid (they rise with the position)
        const int64_t active = (int64_t) m.steps_host[(size_t) ((t0 + nb - 1) * basalt::kernels::kStepCount +
                                                                basalt::kernels::kStepNBid)] + 1;
        // the scores in BF16 MMA (NInfer's indexer scorer); a card without tensor cores keeps the FP32 scorers
        const bool bf_call = basalt::kernels::qsa_block_scores_bf16(st.idx_pooled, st.idx_pooled_stride, st.idx_dead, m.q_idx + t0 * IDXQ,
                                                                    steps0, nb, sel_stride, s, m.sel_scores, m.cs,
                                                                    active);
        if (!bf_call && !tp_tried) {
            tp_tried = true;
            tp_ok = !tp_off && IDXD == 128 && tp_nbid + 1 >= tp::kMinBlocks &&
                    basalt::kernels::qsa_two_pass_keys(st.idx_pooled, st.idx_pooled_stride, tp_nbid, m.sel_batch, sel_stride, m.attn,
                                                       tp_bytes, m.cs);
        }
        const bool tp_call = !bf_call && tp_ok && active >= tp::kMinBlocks &&
                             basalt::kernels::qsa_block_scores_two_pass(st.idx_pooled, st.idx_pooled_stride, st.idx_dead, m.q_idx + t0 * IDXQ,
                                                                        steps0, nb, m.sel_batch, sel_stride, s,
                                                                        m.sel_scores, m.attn, tp_bytes, m.cs, active);
        // the scores on tensor cores (3xTF32: FP32-level, not bitwise)
        if (!bf_call && !tp_call && !basalt::kernels::qsa_block_scores_tc(st.idx_pooled, st.idx_pooled_stride, st.idx_dead, m.q_idx + t0 * IDXQ,
                                                                         steps0, nb, sel_stride, s, m.sel_scores,
                                                                         m.cs, active))
            basalt::kernels::qsa_block_scores(st.idx_pooled, st.idx_pooled_stride, st.idx_dead, m.q_idx + t0 * IDXQ, steps0, nb,
                                              sel_stride, s, m.sel_scores, m.cs, active);
        // the partitioned radix select (NInfer's) where m.attn is free (not the two-pass scores' scratch), at every
        // depth (the layout gives m.attn the room of its candidates); the same ids
        if (!(bf_call && basalt::kernels::qsa_block_topk_part(m.sel_scores, steps0, nb, sel_stride, m.cap, s,
                                                              m.sel_ids + t0 * m.cap, m.attn, tp_bytes, m.cs, active)))
            basalt::kernels::qsa_block_topk(m.sel_scores, steps0, nb, sel_stride, m.cap, s,
                                            m.sel_ids + t0 * m.cap, m.cs, active);
        if (tp_call && tp_check) {
            // this stage's own buffers, on its own card (a layer split runs one Prefill per card), freed with m.owned
            if (m.tp_ref_sc == nullptr) {
                float* sc = nullptr;
                int32_t* ids = nullptr;
                const bool ok =
                    cudaMalloc((void**) &sc, (size_t) m.sel_batch * (size_t) m.max_blocks * sizeof(float)) == cudaSuccess &&
                    cudaMalloc((void**) &ids, (size_t) m.sel_batch * (size_t) m.cap * sizeof(int32_t)) == cudaSuccess;
                if (sc) m.owned.push_back(sc);
                if (ids) m.owned.push_back(ids);
                if (!ok) {
                    err = "qsa_two_pass_check: no room for its buffers";
                    return false;
                }
                m.tp_ref_sc = sc;
                m.tp_ref_ids = ids;
            }
            float* const ref_sc = m.tp_ref_sc;
            int32_t* const ref_ids = m.tp_ref_ids;
            if (!basalt::kernels::qsa_block_scores_tc(st.idx_pooled, st.idx_pooled_stride, st.idx_dead, m.q_idx + t0 * IDXQ, steps0, nb,
                                                      m.max_blocks, s, ref_sc, m.cs, active)) {
                err = "qsa_two_pass_check: the tensor-core scorer did not run";
                return false;
            }
            basalt::kernels::qsa_block_topk(ref_sc, steps0, nb, m.max_blocks, m.cap, s, ref_ids, m.cs, active);
            if (!basalt::kernels::qsa_two_pass_check(m.sel_scores, m.sel_ids + t0 * m.cap, ref_sc, ref_ids, steps0, nb,
                                                     m.sel_batch, m.max_blocks, m.cap, m.attn, m.cs)) {
                static std::atomic<bool> said{false};
                if (!said.exchange(true))
                    basalt::log::warn("basalt prefill", "qsa_two_pass_check: %lld blocks are too many to check",
                                      (long long) m.max_blocks);
            }
        }
        t0 += nb;
    }
    // debugging aid: BASALT_QSA_DUMP=path appends each chunk's selection (qsa layer, p0, T, cap, then T x cap ids) for a
    // comparison against another implementation's selected cells
    if (const char* dump = std::getenv("BASALT_QSA_DUMP")) {
        std::vector<int32_t> ids((size_t) (T * m.cap));
        cudaStreamSynchronize((cudaStream_t) m.cs);
        if (cudaMemcpy(ids.data(), m.sel_ids, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess) {
            if (FILE* f = std::fopen(dump, "ab")) {
                const int64_t head[4] = {(int64_t) qsa_index, p0, (int64_t) T, (int64_t) m.cap};
                std::fwrite(head, sizeof head, 1, f);
                std::fwrite(ids.data(), sizeof(int32_t), ids.size(), f);
                std::fclose(f);
            }
        }
    }
    if (sparse_history) {
        // Resident slots stay coherent with `st.host` (paths that overwrite `host` directly reset `page_table`).
        const basalt::kernels::QsaAttnPools res_pools = core::qsa_attn_pools(st);
        if (!basalt::kernels::kv_stage_selected(pools_of(stage_pool, m.ident_table), st.host, core::qsa_kv_format(st), s,
                                                p0, T, m.cap, m.sel_ids, m.steps_dev,
                                                reinterpret_cast<uint32_t*>(m.attn), m.cs,
                                                res_pools.page_table != nullptr ? &res_pools : nullptr)) {
            err = "prefill: staging selected KV history";
            return false;
        }
    }
    if (disk_selected &&
        !st.kv_disk->stage_selected(st.kv_disk_layer, pools_of(stage_pool, m.ident_table), core::qsa_attn_pools(st),
                                    disk_blocks, T, m.cap, m.sel_ids, m.steps_dev, reinterpret_cast<uint32_t*>(m.attn),
                                    m.cs, err))
        return false;
    if (!kv_only) {
        basalt::kernels::QsaAttnPools pools = staged ? pools_of(stage_pool, m.ident_table)
                                                     : core::qsa_attn_pools(st);
        pools.kv_fp4 = st.kv_fp4;
        // the whole chunk on tensor cores, one block per (query, KV head), FP32-level
        // accuracy but not bitwise (qsa_prompt_attn.hpp). For a shape it does not take: the
        // decode kernel, 32 queries at a time (K8V4 runs the tensor kernel's mode 3: INT8 K,
        // V dequantized from its q4_0 blocks to fp16 at gather)
        // INT8 / FP16 KV without the rotation, and NVFP4 (fused, where q arrives unrotated): the gate runs in the
        // attention kernel's epilogue
        // 16 query heads (Qwen4-35B-A3B, Qwen4-MoE): the block-union kernel, its unions in m.attn (free on the gated path)
        // the union path's epilogue also writes the o-projection's int8 activations into the bound plane
        // under TP the plane is filled after the attention, each row scaled by the full row's amax (both ranks' heads)
        // a dense STQ-Trellis attn_output reads the attention's FP16 rows: no plane for the attention's epilogue to fill
        const bool stq_o = wo->has_stq();
        const bool tp_rows = m.tp_sync != nullptr && !g.native_dense;
        void* plane = !g.native_dense && !tp_rows && !stq_o ? m.gemm.i8_plane() : nullptr;
        if (m.qsa_bf16 && (!basalt::kernels::qsa_prompt_attn_union_bf16(
                                                   m.qb, pools, m.sel_ids, m.steps_dev, m.cap, s, m.Qfb, m.attn_h, T, m.attn,
                                                   tp_bytes, m.cs, (int8_t*) plane,
                                                   plane != nullptr ? i8::plane_scales(plane, T, ZV) : nullptr))) {
            err = "prefill: " + v.name("attn_output.weight") + ": the union attention did not run on the BF16 rows";
            return false;
        }
        const bool rows_i8 = (m.qsa_bf16 && plane != nullptr) || (!m.qsa_bf16 && !st.kv_rot && !st.kv_hybrid && plane != nullptr &&
                             basalt::kernels::qsa_prompt_attn_union(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s, nullptr,
                                                                    m.Qf, m.attn_h, T, m.attn, tp_bytes, m.cs,
                                                                    (int8_t*) plane, i8::plane_scales(plane, T, ZV)));
        const bool gated = m.qsa_bf16 || rows_i8 ||
                           (fused && basalt::kernels::qsa_prompt_attn_gated(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s,
                                                                            m.Qf, m.attn_h, T, m.cs)) ||
                           (!st.kv_rot && !st.kv_hybrid &&
                            (basalt::kernels::qsa_prompt_attn_union(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s, nullptr,
                                                                    m.Qf, m.attn_h, T, m.attn, tp_bytes, m.cs) ||
                             basalt::kernels::qsa_prompt_attn_gated(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s, m.Qf,
                                                                   m.attn_h, T, m.cs)));
        if (!gated) {
            if (fused) basalt::kernels::fwht256_inplace_cuda(m.q, T * NH, m.cs);   // the fallback kernels take rotated q
            if (!basalt::kernels::qsa_prompt_attn_batch(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s, m.attn, T, m.cs))
                for (int64_t t0 = 0; t0 < T; t0 += m.attn_batch) {
                    const int64_t nb = std::min(m.attn_batch, T - t0);
                    basalt::kernels::qsa_decode_attn_batch(m.q + t0 * ZV, pools, m.sel_ids + t0 * m.cap,
                                                           m.steps_dev + t0 * basalt::kernels::kStepCount, m.cap,
                                                           s, m.attn_scratch, m.attn + t0 * ZV, nb, m.cs);
                }
            if (st.kv_rot || st.kv_hybrid) basalt::kernels::fwht256_inplace_cuda(m.attn, T * NH, m.cs);
            gate_attn(m.attn, m.Qf, m.attn_h, T, m.cs, NH);
        }
        // the o-projection: from the plane the attention filled (rows_i8) or the TP rows filled, else from its FP16 rows
        if (tp_rows)
            tp_quant_rows_f16(m.attn_h, m.gemm.i8_plane(), T, ZV, m.tp_amax, m.tp_sync->rank, tp_amax_exchange,
                              (void*) m.tp_sync, m.cs);
        const bool from_plane = rows_i8 || tp_rows;
        if (m.qsa_o_staging) {
            // the rows and their input are FP32, the delta lands after the projection, and the rows are narrowed
            // once into the BF16 bo the hyper-connection reads
            // The rows are widened by a kernel, not by a host loop: `attn_h_f32` is device memory (`Alloc::take`
            // cudaMallocs the region), so walking T * ZV elements from the host would touch device memory that many
            // times, and the bits of a widened row must not depend on the chunk's width.
            if (!basalt::kernels::loop_f16_rows(m.attn_h, ZV, m.attn_h_f32, ZV, T, m.cs, err))
                return false;
            if (!dense_proj(m.gemm, g.native_dense, v, m.attn_h, T, {{"attn_output.weight", wo, m.bo_f32}}, err,
                            i8::Epilogue::Store))
                return false;
            // the product wrote `wo->ne1 = N` wide rows (DenseOut.ldy 0: the weight's row count,
            // common.hpp:85-91) and the hyper-connection reads `bo[t * N + d]` (kernels_body_hc.inc:608):
            // the delta, the narrowing and the copy carry the same N, not ZV, or the delta lands on the
            // token's rows at half the token index and the copy overruns the T * N `bo` (layout.cpp:455).
            if (!lora(core::kLoopO, m.attn_h_f32, ZV, m.bo_f32, N))
                return false;
            r_narrow((uint16_t*) m.bo_f32, T * N, m.cs);
            if (cudaMemcpyAsync(m.bo, m.bo_f32, (size_t) T * N * sizeof(uint16_t), cudaMemcpyDeviceToDevice, m.cs) != cudaSuccess)
                return false;
            if (cudaGetLastError() != cudaSuccess) return false;
        }
        if (!m.qsa_o_staging) {
            if (!(from_plane && defer_output(wo)) &&
                !dense_proj(m.gemm, g.native_dense, v, (from_plane && !stq_o) ? nullptr : m.attn_h, T,
                            {{"attn_output.weight", wo, out_rows()}}, err, out_epi(), &m, nullptr))
                return false;
            adapt(v.layer(), {{Proj::O, m.bo, N}}, m.attn_h);
        }
    }
    // Warm-seed the streamed layer's resident VRAM pool from the current stage pool on the prompt's final chunk so decode
    // starts with hot blocks already resident instead of hitting a cold-start NVMe/PCIe miss wave.
    if (need_warm_seed) {
        const int64_t total_blocks = (p0 + T + s.page_size - 1) / s.page_size;
        const bool stage_full = !sparse_history && !disk_selected;
        // Under sparse history with unaligned p0, the boundary block p0 / page_size only receives its historical
        // prefix cells if a cell < p0 was selected; exclude it so warm-seed never copies a half-staged block.
        const int64_t skip_block = (sparse_history && (p0 % s.page_size) != 0) ? (p0 / s.page_size) : -1;
        const int64_t b_append_lo = skip_block >= 0 ? (skip_block + 1) : (p0 / s.page_size);
        const uint64_t scratch_bytes = (uint64_t) m.sel_batch * (uint64_t) m.max_blocks * sizeof(float);
        if (!basalt::kernels::kv_stream_warm_seed(st.map, core::qsa_attn_pools(st), stage_pool, core::qsa_kv_format(st),
                                                  m.sel_ids, m.steps_dev, T, m.cap, b_append_lo, total_blocks,
                                                  skip_block, stage_full, s, reinterpret_cast<uint32_t*>(m.sel_scores),
                                                  scratch_bytes, m.cs)) {
            err = "prefill: warm-seeding streamed KV pool";
            return false;
        }
    }
    ++qsa_index;
    return true;
}

void log_two_pass_counts(cudaStream_t cs) {
    namespace tp = basalt::kernels::two_pass;
    unsigned long long c[tp::kStatCount] = {};
    if (!basalt::kernels::qsa_two_pass_stats(c, true, cs) || c[tp::kStCalls] == 0) return;
    const unsigned long long sparse = c[tp::kStQueries], kept = sparse - c[tp::kStFull];
    basalt::log::info("basalt prefill", "two-pass QSA select: %llu calls, %llu queries (%llu blocks) in single-pass TF32, "
                      "%llu blocks again in 3xTF32 (%.1f a query, max %llu), %llu queries flagged (%llu 16-query tiles "
                      "in full), %llu selecting every cell; candidates %.0f a query (max %llu)",
                      c[tp::kStCalls], sparse, c[tp::kStBlocks], c[tp::kStBand],
                      kept ? (double) c[tp::kStBand] / (double) kept : 0.0, c[tp::kStBandMax], c[tp::kStFull],
                      c[tp::kStFullTiles], c[tp::kStIdentity], kept ? (double) c[tp::kStCand] / (double) kept : 0.0,
                      c[tp::kStCandMax]);
    if (c[tp::kChkQueries] == 0) return;
    const uint32_t rb = (uint32_t) c[tp::kChkRatioMax];
    float ratio = 0.0f;
    std::memcpy(&ratio, &rb, 4);
    basalt::log::info("basalt prefill", "two-pass check: %llu queries, %llu with ids not the 3xTF32 scorer's (%llu ids); "
                      "scored again: %llu of %llu blocks not the 3xTF32 score bit for bit; kept: %llu of %llu "
                      "single-pass scores outside the bound, the largest |S1 - S3| / bound %.4g",
                      c[tp::kChkQueries], c[tp::kChkIdQueries], c[tp::kChkIdEntries], c[tp::kChkRescoredDiff],
                      c[tp::kChkRescored], c[tp::kChkKeptOut], c[tp::kChkKept], (double) ratio);
}

}  // namespace basalt::prefill
