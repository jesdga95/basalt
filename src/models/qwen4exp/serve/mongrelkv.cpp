// src/models/qwen4exp/serve/mongrelkv.cpp - Two-phase atomic MHSP v1/v2 hybrid state hydration
// for Qwen4 (GDN [NV,DV,DK]->[DK,NV,DV] + conv_state + QSA F16/INT8 KV + indexer + PLE + MTP rollback safety).
#include "engine.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/mongrelkv.hpp"
#include "basalt/core/mongrelkv_parallel.hpp"
#include "basalt/models/qwen4exp/decode/gdn_head_split.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/rope_scaling.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace basalt::models::qwen4exp::serve {
namespace {

using basalt::core::ConversationKv;
using basalt::core::ModelGeometry;
using basalt::core::QsaState;
using basalt::core::SessionState;
using basalt::core::StagedMhspLayer;
using basalt::core::StagedMhspPage;
using basalt::core::StagedMongrelKv;
using basalt::model::ModelSession;
using basalt::model::Result;
using basalt::model::Status;

uint64_t gdn_row_floats(const ModelGeometry& g) {
    return (uint64_t) g.ssm_state_size * (uint64_t) g.ssm_v_heads * (uint64_t) g.ssm_state_size +
           (uint64_t) g.ssm_conv_channels * (uint64_t) (g.ssm_d_conv - 1);
}

// Convert wire [n_pos, n_kv_heads, head_dim] (F16 or Q8_0) directly into QSA paged layout
// [page][kv_head][page_size][head_dim] for FP16 (zero FP32 roundtrip on F16->F16) or per-64 INT8.
bool pack_qsa_kv_paged_from_wire(const StagedMhspLayer& layer, uint8_t wire_kv_type, int64_t n_pos,
                                 const QsaState& st, const ModelGeometry& g, bool include_index,
                                 int64_t held_from, ConversationKv& out, std::string& err) {
    if (st.kv_disk != nullptr) {
        err = "mongrelkv: --kv-disk does not support MHSP state hydration";
        return false;
    }
    if (st.kv_q4 || st.kv_fp4 || st.kv_hybrid || st.kv_k8v5 || st.kv_rot) {
        err = "mongrelkv: Qwen4 MHSP hydration requires unrotated fp16 or int8 KV cache";
        return false;
    }
    const auto shapes = basalt::kernels::qsa_real_shapes();
    const int64_t page_size = shapes.page_size;
    const int64_t cells = ((n_pos + page_size - 1) / page_size) * page_size;
    const int64_t nh = g.n_head_kv;
    const int64_t hd = g.head_dim;

    out = {};
    out.format = basalt::core::qsa_kv_format(st);
    out.cells = cells;
    out.heads = nh;
    out.head_dim = hd;
    out.page_size = page_size;
    out.idx_dim = g.idx_key_dim;
    out.held_from = held_from;

    auto copy_vec = [](basalt::core::ConversationBuffer& dst, const void* src, size_t bytes) {
        dst.resize_for_overwrite(bytes);
        dst.visit(0, bytes, [&](uint8_t* p, size_t n, size_t at) {
            std::memcpy(p, static_cast<const uint8_t*>(src) + at, n);
            return true;
        });
    };

    const size_t total_elems = (size_t) cells * (size_t) nh * (size_t) hd;
    if (!st.kv_int8) {
        std::vector<uint8_t> k_buf(total_elems * sizeof(uint16_t));
        std::vector<uint8_t> v_buf(total_elems * sizeof(uint16_t));
        if (!basalt::core::mongrelkv_pack_qsa_kv_from_wire(
                layer.k_bytes.data(), layer.k_bytes.size(), layer.v_bytes.data(), layer.v_bytes.size(),
                wire_kv_type, /*dst_int8=*/false, n_pos, nh, hd, page_size, basalt::kernels::KV_Q8_GROUP,
                k_buf.data(), v_buf.data(), nullptr, nullptr, err)) {
            return false;
        }
        copy_vec(out.k, k_buf.data(), k_buf.size());
        copy_vec(out.v, v_buf.data(), v_buf.size());
    } else {
        if ((hd % basalt::kernels::KV_Q8_GROUP) != 0) {
            err = "mongrelkv: QSA head_dim not divisible by KV_Q8_GROUP";
            return false;
        }
        const int64_t ng = hd / basalt::kernels::KV_Q8_GROUP;
        const size_t scale_elems = (size_t) cells * (size_t) nh * (size_t) ng;
        std::vector<uint8_t> kq(total_elems), vq(total_elems);
        std::vector<uint16_t> ks(scale_elems), vs(scale_elems);
        if (!basalt::core::mongrelkv_pack_qsa_kv_from_wire(
                layer.k_bytes.data(), layer.k_bytes.size(), layer.v_bytes.data(), layer.v_bytes.size(),
                wire_kv_type, /*dst_int8=*/true, n_pos, nh, hd, page_size, basalt::kernels::KV_Q8_GROUP,
                kq.data(), vq.data(), ks.data(), vs.data(), err)) {
            return false;
        }
        copy_vec(out.k, kq.data(), kq.size());
        copy_vec(out.v, vq.data(), vq.size());
        copy_vec(out.k_scale, ks.data(), ks.size() * sizeof(uint16_t));
        copy_vec(out.v_scale, vs.data(), vs.size() * sizeof(uint16_t));
    }

    // Pooled indexer keys: completed blocks plus the moving spare row at index (n_pos / idx_block).
    const int64_t pooled_rows = include_index && n_pos > 0 ? (n_pos / shapes.idx_block + 1) : 0;
    out.pooled_rows = pooled_rows;
    if (pooled_rows > 0) {
        const size_t row_floats = (size_t) g.idx_key_dim;
        std::vector<float> pooled((size_t) pooled_rows * row_floats, 0.0f);
        const size_t avail_rows = layer.indexer_pooled_keys.size() / row_floats;
        const size_t copy_rows = std::min<size_t>(avail_rows, (size_t) pooled_rows);
        if (copy_rows > 0) {
            std::memcpy(pooled.data(), layer.indexer_pooled_keys.data(), copy_rows * row_floats * sizeof(float));
        }
        copy_vec(out.pooled, pooled.data(), pooled.size() * sizeof(float));
    }
    return true;
}

}  // namespace

Result Engine::slot_inject_mongrel_kv(int b, const StagedMongrelKv& staged,
                                      ModelSession::MongrelKvInjectResult& out) {
    out = {};
    if (staged.format != MK_FORMAT_MHSP) {
        return {Status::NotImplemented,
                "mongrelkv: qwen4exp supports MHSP v1/v2 hybrid pages only (MKKV/CHSP unsupported on qwen4exp)"};
    }
    if (dm_on) {
        return {Status::NotImplemented,
                "mongrelkv: MHSP injection is unsupported while the DMTP drafter is enabled"};
    }
    if (staged.pos_offset != 0) {
        return {Status::Error, "mongrelkv: MHSP pages require pos_offset == 0"};
    }
    const StagedMhspPage& page = staged.mhsp;
    if (page.envelope.version > MK_HYBRID_VERSION_V2) {
        return {Status::NotImplemented,
                "mongrelkv: qwen4exp supports MHSP v1/v2 pages only (MHSP v3 multimodal not yet supported)"};
    }
    const mk_mhsp_header_t& hdr = page.header;
    const int64_t n_pos = static_cast<int64_t>(page.envelope.n_pos);
    if (b < 0 || (size_t) b >= slot_cap.size() || n_pos <= 0 || n_pos > slot_cap[(size_t) b]) {
        return {Status::Error, "mongrelkv: MHSP n_pos exceeds Qwen4 slot context capacity"};
    }

    // Phase 1: Validate MHSP geometry strictly against the loaded Qwen4 ModelGeometry (zero GPU mutation on failure).
    const auto shapes = basalt::kernels::qsa_real_shapes();
    if ((int64_t) hdr.hidden != g.n_embd || (int64_t) hdr.n_layers != g.n_layers ||
        (int64_t) hdr.n_qsa != g.n_qsa_layers() || (int64_t) hdr.n_gdn != g.n_gdn_layers() ||
        (int64_t) hdr.n_kv_heads != g.n_head_kv || (int64_t) hdr.head_dim != g.head_dim ||
        (int64_t) hdr.idx_hd != g.idx_key_dim || (int64_t) hdr.idx_kpool != shapes.idx_block ||
        g.idx_block != shapes.idx_block || (int64_t) hdr.hc != g.hc ||
        (int64_t) hdr.gdn_nk != g.ssm_k_heads || (int64_t) hdr.gdn_nv != g.ssm_v_heads ||
        (int64_t) hdr.gdn_dk != g.ssm_state_size || (int64_t) hdr.gdn_dv != g.ssm_state_size ||
        (int64_t) hdr.gdn_dconv != g.ssm_d_conv || (int64_t) hdr.ple_conv_k != basalt::kernels::PLE_CONV_KERNEL ||
        (int64_t) hdr.ple_ngram != basalt::kernels::NGRAM_SIZE || (int64_t) hdr.ple_index != g.ple_layer ||
        (int64_t) hdr.vocab != n_vocab) {
        return {Status::Error, "mongrelkv: MHSP geometry mismatch with loaded Qwen4 model"};
    }

    // Collect ordered GDN, QSA, and optional MTP layer descriptors (wire-order independent).
    std::vector<const StagedMhspLayer*> gdn_layers;
    std::vector<const StagedMhspLayer*> qsa_layers;
    std::vector<bool> seen_lid((size_t) g.n_layers, false);
    const StagedMhspLayer* mtp_layer = nullptr;
    for (const StagedMhspLayer& lr : page.layers) {
        if (lr.row.layer_type == MK_MHSP_LAYER_TYPE_MTP) {
            if (mtp_layer != nullptr) {
                return {Status::Error, "mongrelkv: duplicate MHSP MTP layer row"};
            }
            mtp_layer = &lr;
            continue;
        }
        if ((int64_t) lr.row.layer_id >= g.n_layers || seen_lid[(size_t) lr.row.layer_id]) {
            return {Status::Error, "mongrelkv: MHSP layer_id out of range or duplicated"};
        }
        seen_lid[(size_t) lr.row.layer_id] = true;
        if (lr.row.layer_type == MK_MHSP_LAYER_TYPE_GDN) {
            if (basalt::core::is_qsa_layer(g, (int64_t) lr.row.layer_id)) {
                return {Status::Error, "mongrelkv: MHSP GDN row targets a QSA layer index"};
            }
            gdn_layers.push_back(&lr);
        } else if (lr.row.layer_type == MK_MHSP_LAYER_TYPE_QSA) {
            if (!basalt::core::is_qsa_layer(g, (int64_t) lr.row.layer_id)) {
                return {Status::Error, "mongrelkv: MHSP QSA row targets a non-QSA layer index"};
            }
            if ((int64_t) lr.row.pool_stride != shapes.idx_block ||
                (int64_t) lr.row.n_pool != (n_pos / shapes.idx_block)) {
                return {Status::Error, "mongrelkv: MHSP QSA pool_stride or n_pool mismatch with Basalt idx_block"};
            }
            qsa_layers.push_back(&lr);
        }
    }
    auto by_layer_id = [](const StagedMhspLayer* a, const StagedMhspLayer* b) {
        return a->row.layer_id < b->row.layer_id;
    };
    std::sort(gdn_layers.begin(), gdn_layers.end(), by_layer_id);
    std::sort(qsa_layers.begin(), qsa_layers.end(), by_layer_id);
    if ((int64_t) gdn_layers.size() != g.n_gdn_layers() || (int64_t) qsa_layers.size() != g.n_qsa_layers()) {
        return {Status::Error, "mongrelkv: MHSP layer counts do not match Qwen4 GDN/QSA counts"};
    }

    // Stage QSA ConversationKv buffers in stage/TP order matching slot_restore_cells(),
    // using direct wire -> paged packing (direct F16->F16 scatter, zero FP32 roundtrip) in parallel.
    struct QsaPackJob {
        const StagedMhspLayer* layer = nullptr;
        const QsaState* state = nullptr;
        const ModelGeometry* geo = nullptr;
        bool include_index = true;
        int64_t held_from = -1;
    };
    std::vector<QsaPackJob> qsa_jobs;
    std::string err;

    auto collect_qsa_range = [&](const SessionState& u) -> bool {
        for (int64_t j = 0; j < u.qsa_alloc; ++j) {
            const int64_t ord = u.qsa_ord0 + j;
            if (ord < 0 || (size_t) ord >= qsa_layers.size()) {
                err = "mongrelkv: QSA ordinal out of range";
                return false;
            }
            const StagedMhspLayer& ml = *qsa_layers[(size_t) ord];
            if ((ml.row.presence & MK_MHSP_PRESENCE_KV) == 0 ||
                (n_pos > 0 && (ml.row.presence & MK_MHSP_PRESENCE_INDEXER) == 0)) {
                err = "mongrelkv: MHSP QSA layer omits required KV or indexer state for n_pos > 0";
                return false;
            }
            qsa_jobs.push_back({&ml, &u.qsa_states[ord], &g, true, -1});
        }
        return true;
    };

    for (size_t k = 0; k <= stages.size(); ++k) {
        if (!collect_qsa_range(stage_state(k, b))) return {Status::Error, err};
    }
    if (tp.active && !collect_qsa_range(tp_slot_state(b))) return {Status::Error, err};

    if (draft_cells()) {
        if (!mtp_layer || (mtp_layer->row.presence & MK_MHSP_PRESENCE_KV) == 0) {
            return {Status::Error, "mongrelkv: MTP draft cells active but MHSP page omits MTP KV layer"};
        }
        const ModelGeometry& mg = mtp.geometry() != nullptr ? *mtp.geometry() : g;
        qsa_jobs.push_back({mtp_layer, &mtp.kv_state(), &mg, false, 0});
    }

    std::vector<ConversationKv> staged_kv(qsa_jobs.size());
    if (!basalt::core::mongrelkv_parallel_for(
            qsa_jobs.size(), 0u,
            [&](size_t idx, std::string& lerr) -> bool {
                const QsaPackJob& job = qsa_jobs[idx];
                return pack_qsa_kv_paged_from_wire(*job.layer, hdr.kv_type, n_pos, *job.state, *job.geo,
                                                   job.include_index, job.held_from, staged_kv[idx], lerr);
            },
            err)) {
        return {Status::Error, err};
    }

    // Stage GDN recurrent states ([NV_hf,DV,DK] -> [DK,NV_gguf,DV]) + conv_states ([dconv-1,C_hf] -> [C_gguf,dconv-1]),
    // sliced via Basalt's exact GdnHeadSlice / gdn_slice_state when tp.active.
    const size_t tp_size = tp.active ? 2u : 1u;
    const size_t nk_total = (size_t) g.ssm_k_heads;
    const size_t nv_total = (size_t) g.ssm_v_heads;
    const size_t dv = (size_t) g.ssm_state_size;
    const size_t dk = (size_t) g.ssm_state_size;
    const size_t dconv_m1 = (size_t) (g.ssm_d_conv - 1);
    const size_t gdn_floats = (size_t) gdn_row_floats(g);
    const size_t state_floats_full = dv * nv_total * dk;
    const size_t conv_floats_full = (size_t) g.ssm_conv_channels * dconv_m1;
    if (tp.active && ((nk_total % tp_size) != 0 || (nv_total % nk_total) != 0)) {
        return {Status::Error, "mongrelkv: Qwen4 GDN head counts indivisible for TP=2 sharding"};
    }

    struct StageGdnHost {
        std::vector<float> buf;
    };
    std::vector<StageGdnHost> stage_gdns(stages.size() + 1u + (tp.active ? 1u : 0u));

    auto stage_gdn_for = [&](const SessionState& u, size_t tp_rank, StageGdnHost& dst) -> bool {
        if (u.gdn_alloc <= 0) return true;
        const basalt::core::GdnHeadSlice sl{(int) nk_total, (int) nv_total, (int) dk,
                                            (int) (tp_rank * (nk_total / tp_size)), (int) (nk_total / tp_size)};
        const size_t row_f = tp.active ? basalt::core::gdn_slice_state_floats(sl, (int) dconv_m1) : gdn_floats;
        dst.buf.resize((size_t) u.gdn_alloc * row_f);
        return basalt::core::mongrelkv_parallel_for(
            (size_t) u.gdn_alloc, 0u,
            [&](size_t j, std::string& lerr) -> bool {
                const int64_t ord = u.gdn_ord0 + (int64_t) j;
                if (ord < 0 || (size_t) ord >= gdn_layers.size()) {
                    lerr = "mongrelkv: GDN ordinal out of range";
                    return false;
                }
                const StagedMhspLayer& ml = *gdn_layers[(size_t) ord];
                const bool has_gdn = (ml.row.presence & MK_MHSP_PRESENCE_GDN) != 0;
                const bool has_conv = (ml.row.presence & MK_MHSP_PRESENCE_CONV) != 0;
                if (n_pos > 0 && (!has_gdn || !has_conv)) {
                    lerr = "mongrelkv: MHSP GDN layer omits required recurrent or conv state for n_pos > 0";
                    return false;
                }
                float* out_row = dst.buf.data() + j * row_f;
                if (!tp.active) {
                    if (has_gdn) {
                        if (ml.gdn_state.size() != state_floats_full) {
                            lerr = "mongrelkv: MHSP GDN state element count mismatch";
                            return false;
                        }
                        if (!basalt::core::mongrelkv_mhsp_gdn_state_to_basalt(
                                ml.gdn_state.data(), nk_total, nv_total, dv, dk, out_row, lerr)) {
                            return false;
                        }
                    } else {
                        std::fill(out_row, out_row + state_floats_full, 0.0f);
                    }
                    if (has_conv) {
                        if (ml.gdn_conv_state.size() != conv_floats_full) {
                            lerr = "mongrelkv: MHSP GDN conv_state element count mismatch";
                            return false;
                        }
                        if (!basalt::core::mongrelkv_mhsp_gdn_conv_to_basalt(
                                ml.gdn_conv_state.data(), dconv_m1, nk_total, dk, nv_total, dv,
                                out_row + state_floats_full, lerr)) {
                            return false;
                        }
                    } else {
                        std::fill(out_row + state_floats_full, out_row + state_floats_full + conv_floats_full, 0.0f);
                    }
                    return true;
                }
                std::vector<float> full_row(state_floats_full + conv_floats_full, 0.0f);
                if (has_gdn) {
                    if (ml.gdn_state.size() != state_floats_full) {
                        lerr = "mongrelkv: MHSP GDN state element count mismatch";
                        return false;
                    }
                    if (!basalt::core::mongrelkv_mhsp_gdn_state_to_basalt(
                            ml.gdn_state.data(), nk_total, nv_total, dv, dk, full_row.data(), lerr)) {
                        return false;
                    }
                }
                if (has_conv) {
                    if (ml.gdn_conv_state.size() != conv_floats_full) {
                        lerr = "mongrelkv: MHSP GDN conv_state element count mismatch";
                        return false;
                    }
                    if (!basalt::core::mongrelkv_mhsp_gdn_conv_to_basalt(
                            ml.gdn_conv_state.data(), dconv_m1, nk_total, dk, nv_total, dv,
                            full_row.data() + state_floats_full, lerr)) {
                        return false;
                    }
                }
                basalt::core::gdn_slice_state(sl, (int) dconv_m1, full_row.data(), out_row);
                return true;
            },
            err);
    };

    for (size_t k = 0; k <= stages.size(); ++k) {
        if (!stage_gdn_for(stage_state(k, b), 0u, stage_gdns[k])) return {Status::Error, err};
    }
    if (tp.active && !stage_gdn_for(tp_slot_state(b), 1u, stage_gdns.back())) return {Status::Error, err};

    // Stage PLE conv history transposed into Basalt's row-fastest ple_hist[row + NG_HIST * channel].
    const size_t ple_rows = (size_t) basalt::kernels::NG_HIST;
    const size_t ple_ch = (size_t) basalt::kernels::ple_hc_dim();
    std::vector<float> staged_ple;
    if (!page.ple_conv.empty()) {
        if (page.ple_conv.size() != ple_rows * ple_ch) {
            return {Status::Error, "mongrelkv: MHSP ple_conv dimensions do not match Basalt PLE history"};
        }
        staged_ple.resize(ple_rows * ple_ch);
        if (!basalt::core::mongrelkv_mhsp_ple_conv_to_basalt(page.ple_conv.data(), ple_rows, ple_ch,
                                                             staged_ple.data(), err)) {
            return {Status::Error, err};
        }
    }

    int32_t ple_prev_new[2] = {-1, -1};
    if (!page.tok_hist.empty()) {
        if (page.tok_hist.size() >= 2u) {
            ple_prev_new[0] = page.tok_hist[page.tok_hist.size() - 2u];
            ple_prev_new[1] = page.tok_hist[page.tok_hist.size() - 1u];
        } else {
            ple_prev_new[1] = page.tok_hist[0];
        }
    }

    // Stage normalized/weighted/pos-0-rotated QSA idx_dead keys per QSA ordinal in Phase 1 (zero GPU mutation on error).
    const size_t idx_hd = (size_t) g.idx_key_dim;
    const float idx_mscale = static_cast<float>(basalt::kernels::rope_scaling().mscale());
    std::vector<std::vector<float>> staged_dead(qsa_layers.size());
    auto stage_dead_for = [&](const SessionState& u, const basalt::core::WeightTable& stage_wt, int dev) -> bool {
        const basalt::core::OnDevice on(dev);
        for (int64_t j = 0; j < u.qsa_alloc; ++j) {
            const int64_t ord = u.qsa_ord0 + j;
            if (!staged_dead[(size_t) ord].empty()) continue;
            const StagedMhspLayer& ml = *qsa_layers[(size_t) ord];
            std::vector<float> w_k_norm;
            if (n_pos < (int64_t) MK_MHSP_INDEXER_RING_ENTRIES) {
                const basalt::core::LayerView lv(stage_wt, (int64_t) ml.row.layer_id);
                const basalt::core::WeightRef* wikn = lv.get("indexer.k_norm.weight");
                if (!wikn || !wikn->data || wikn->bytes < idx_hd * sizeof(float)) {
                    err = "mongrelkv: missing indexer.k_norm.weight for QSA idx_dead computation";
                    return false;
                }
                w_k_norm.resize(idx_hd);
                if (basalt::core::device_copy(w_k_norm.data(), wikn->data, idx_hd * sizeof(float),
                                              cudaMemcpyDeviceToHost) != cudaSuccess) {
                    err = "mongrelkv: CUDA download of indexer.k_norm.weight failed";
                    return false;
                }
            }
            std::vector<float> dead(idx_hd, 0.0f);
            if (!basalt::core::mongrelkv_resolve_qsa_idx_dead(
                    n_pos, idx_hd, (size_t) g.n_rot, 1e-6f, idx_mscale,
                    ml.indexer_ring.data(), ml.indexer_ring.size(),
                    ml.indexer_pooled_keys.data(), ml.indexer_pooled_keys.size(),
                    w_k_norm.empty() ? nullptr : w_k_norm.data(), dead.data(), err)) {
                return false;
            }
            staged_dead[(size_t) ord] = std::move(dead);
        }
        return true;
    };
    for (size_t k = 0; k <= stages.size(); ++k) {
        const int dev = k == 0 ? 0 : stages[k - 1]->dev;
        const basalt::core::WeightTable& swt = k == 0 ? wt : stages[k - 1]->wt;
        if (!stage_dead_for(stage_state(k, b), swt, dev)) return {Status::Error, err};
    }
    if (tp.active && !stage_dead_for(tp_slot_state(b), tp.wt, tp.dev)) return {Status::Error, err};

    // Phase 2: Atomic GPU commit (QSA KV + pooled keys first via slot_restore_cells, then GDN/indexer/PLE).
    if (const Result rr = slot_restore_cells(b, staged_kv, n_pos); !rr.ok()) return rr;

    const int64_t idx_tail_rows = shapes.idx_block - 1;
    const int32_t block_pos_val = static_cast<int32_t>((n_pos / shapes.idx_block) * shapes.idx_block);

    auto commit_stage_state = [&](SessionState& u, int dev, const StageGdnHost& gdn_h) -> bool {
        const basalt::core::OnDevice on(dev);
        if (!gdn_h.buf.empty() && u.gdn_state != nullptr) {
            if (basalt::core::device_copy(u.gdn_state, gdn_h.buf.data(), gdn_h.buf.size() * sizeof(float),
                                          cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "mongrelkv: CUDA upload of GDN recurrent state failed";
                return false;
            }
        }
        if (!staged_ple.empty() && u.ple_hist != nullptr) {
            if (basalt::core::device_copy(u.ple_hist, staged_ple.data(), staged_ple.size() * sizeof(float),
                                          cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "mongrelkv: CUDA upload of PLE conv history failed";
                return false;
            }
        }
        std::memcpy(u.ple_prev, ple_prev_new, sizeof(ple_prev_new));
        u.ple_token = -1;

        for (int64_t j = 0; j < u.qsa_alloc; ++j) {
            const int64_t ord = u.qsa_ord0 + j;
            const QsaState& st = u.qsa_states[ord];
            const StagedMhspLayer& ml = *qsa_layers[(size_t) ord];
            const std::vector<float>& dead = staged_dead[(size_t) ord];
            std::vector<float> tail((size_t) idx_tail_rows * idx_hd, 0.0f);
            if ((ml.row.presence & MK_MHSP_PRESENCE_INDEXER) != 0 && ml.indexer_ring.size() >= idx_hd) {
                const int64_t rem = n_pos % shapes.idx_block;
                for (int64_t r = 0; r < rem && r < idx_tail_rows; ++r) {
                    const size_t ring_idx = (size_t) ((n_pos - rem + r) % (int64_t) MK_MHSP_INDEXER_RING_ENTRIES);
                    if ((ring_idx + 1u) * idx_hd <= ml.indexer_ring.size()) {
                        std::memcpy(tail.data() + (size_t) r * idx_hd,
                                    ml.indexer_ring.data() + ring_idx * idx_hd, idx_hd * sizeof(float));
                    }
                }
            }
            if ((st.idx_tail && basalt::core::device_copy(st.idx_tail, tail.data(), tail.size() * sizeof(float),
                                                          cudaMemcpyHostToDevice) != cudaSuccess) ||
                (st.idx_dead && basalt::core::device_copy(st.idx_dead, dead.data(), dead.size() * sizeof(float),
                                                          cudaMemcpyHostToDevice) != cudaSuccess) ||
                (st.idx_block_pos && basalt::core::device_copy(st.idx_block_pos, &block_pos_val, sizeof(int32_t),
                                                               cudaMemcpyHostToDevice) != cudaSuccess)) {
                err = "mongrelkv: CUDA upload of QSA indexer tail/dead state failed";
                return false;
            }
            if (st.idx_pooled && st.idx_pooled_stride > 0) {
                const size_t spare_row = (size_t) (n_pos / shapes.idx_block);
                if (basalt::core::device_copy(st.idx_pooled + spare_row * (size_t) st.idx_pooled_stride,
                                              dead.data(), dead.size() * sizeof(float),
                                              cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "mongrelkv: CUDA upload of QSA spare pooled indexer row failed";
                    return false;
                }
            }
        }
        return true;
    };

    for (size_t k = 0; k <= stages.size(); ++k) {
        const int dev = k == 0 ? 0 : stages[k - 1]->dev;
        if (!commit_stage_state(stage_state(k, b), dev, stage_gdns[k])) return {Status::Error, err};
    }
    if (tp.active && !commit_stage_state(tp_slot_state(b), tp.dev, stage_gdns.back())) return {Status::Error, err};

    if (!cards_idle("mongrelkv commit", err)) return {Status::Error, err};
    if (solo_b_ == b || (b == 0 && solo_b_ < 0)) clear_solo_proposal();
    if (df_on) dflash2.forget_before(b, 0);
    out.injected_tokens = n_pos;
    out.swa_sparse = false;
    return {};
}

}  // namespace basalt::models::qwen4exp::serve
