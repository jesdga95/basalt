// src/models/xing41/forward.cpp - Xing4.1-Flash forward lifecycle, scratch sizing, embeddings, projections, and main loop.
#include "models/xing41/forward.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/xing41/kernels/mla_dsa.hpp"
#include "models/xing41/model.hpp"
#include "models/xing41/prompt_moe.hpp"
#include "models/xing41/session.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>

namespace basalt::models::xing41 {
namespace {

constexpr int kF32 = 0;
constexpr int kQ8_0 = 8;
constexpr int kQ4_K = 12;
constexpr int kQ5_K = 13;
constexpr int kQ6_K = 14;
constexpr int kBF16 = 30;
constexpr size_t kQ8Slack = 256;
constexpr size_t kCublasWorkspace = 4ull << 20;

bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("xing41 forward: ") + what + " failed: " + cudaGetErrorString(e);
    return false;
}

uint64_t align256(uint64_t n) { return (n + 255ull) & ~255ull; }

struct ScratchPlan {
    uint64_t total = 0;
    uint64_t off_pos = 0, off_x = 0, off_normed = 0, off_ffn_out = 0;
    uint64_t off_q_a = 0, off_q_resid = 0, off_q = 0, off_kv_a = 0;
    uint64_t off_q_nope_ht = 0, off_q_lat = 0, off_o_lat = 0, off_o_ht = 0, off_o_th = 0;
    uint64_t off_iq = 0, off_ik = 0, off_iw = 0, off_sel_idx = 0;
    uint64_t off_idx_q_bf16 = 0, off_idx_k_bf16 = 0, off_idx_dots = 0;
    uint64_t off_ff_g = 0, off_ff_u = 0, off_ff_h = 0, off_sh_out = 0;
    uint64_t off_rlogits = 0, off_rids = 0, off_rweights = 0;
    bool has_tc_idx = false;
};

ScratchPlan plan_scratch(const Geometry& g, int T) {
    ScratchPlan p;
    auto take = [&](uint64_t bytes) {
        const uint64_t off = p.total;
        p.total = align256(p.total + std::max<uint64_t>(bytes, 16));
        return off;
    };
    const uint64_t t = (uint64_t) std::max(T, 1);
    const uint64_t a = (uint64_t) std::min(std::max(T, 1), kAttStripe);
    const uint64_t E = (uint64_t) g.n_embd;
    const uint64_t H = (uint64_t) g.n_head;
    const uint64_t max_ff = (uint64_t) std::max(g.n_ff, std::max(1, g.n_shared) * g.n_ff_exp);

    // Full-chunk buffers (live across attention / MoE / split handoff). sub_out aliases ffn_out.
    p.off_pos = take(t * sizeof(int32_t));
    p.off_x = take(t * E * sizeof(float));
    p.off_normed = take(t * E * sizeof(float));
    p.off_ffn_out = take(t * E * sizeof(float));
    p.off_sel_idx = take(t * (uint64_t) g.idx_top_k * sizeof(int32_t));
    p.off_rids = take(t * (uint64_t) g.n_used * sizeof(int32_t));
    p.off_rweights = take(t * (uint64_t) g.n_used * sizeof(float));

    // Striped A = min(T, kAttStripe) attention + dense/shared MLP buffers.
    p.off_q_a = take(a * (uint64_t) g.q_lora * sizeof(float));
    p.off_q_resid = take(a * (uint64_t) g.q_lora * sizeof(float));
    p.off_q = take(a * H * (uint64_t) g.qk_head_dim() * sizeof(float));
    p.off_kv_a = take(a * (uint64_t) (g.kv_lora + g.qk_rope) * sizeof(float));
    p.off_q_nope_ht = take(H * a * (uint64_t) g.qk_nope * sizeof(uint16_t));
    p.off_q_lat = take(H * a * (uint64_t) g.kv_lora * sizeof(float));
    p.off_o_lat = take(H * a * (uint64_t) g.kv_lora * sizeof(float));
    p.off_o_ht = take(H * a * (uint64_t) g.v_dim * sizeof(float));
    p.off_o_th = take(a * H * (uint64_t) g.v_dim * sizeof(float));
    p.off_iq = take(a * (uint64_t) g.idx_heads * (uint64_t) g.idx_dim * sizeof(float));
    p.off_ik = take(a * (uint64_t) g.idx_dim * sizeof(float));
    p.off_iw = take(a * (uint64_t) g.idx_heads * sizeof(float));
    if (T > kMmvqCols && g.idx_dim == 128 && g.idx_heads <= 64) {
        p.has_tc_idx = true;
        const uint64_t tc_rows = (uint64_t) std::min<uint64_t>(a, (uint64_t) kIdxTcRows);
        p.off_idx_q_bf16 = take(a * (uint64_t) g.idx_heads * (uint64_t) g.idx_dim * sizeof(uint16_t));
        p.off_idx_k_bf16 = take((uint64_t) kIdxKeyTile * (uint64_t) g.idx_dim * sizeof(uint16_t));
        p.off_idx_dots = take(tc_rows * (uint64_t) g.idx_heads * (uint64_t) kIdxKeyTile * sizeof(float));
    }

    p.off_ff_g = take(a * max_ff * sizeof(float));
    p.off_ff_u = take(a * max_ff * sizeof(float));
    p.off_ff_h = take(a * max_ff * sizeof(float));
    // sh_out is only needed in the decode path (T <= kExpertRows); prefill writes shared_experts directly to ffn_out.
    p.off_sh_out = take((uint64_t) std::min(std::max(T, 1), kExpertRows) * E * sizeof(float));
    p.off_rlogits = take(a * (uint64_t) g.n_expert * sizeof(float));
    return p;
}

int mla_splits_for_heads(int n_heads) {
    const int hb = std::max((n_heads + 7) / 8, 1);
    return std::clamp(64 / hb, 1, kMlaMaxSplits);
}

}  // namespace

uint64_t xing41_forward_footprint_bytes(const Geometry& g, const Pack& pack) {
    uint64_t bytes = kCublasWorkspace;
    const int splits = mla_splits_for_heads(g.n_head);
    if (splits > 1) bytes += dsa_mla_split_ws_floats(splits, g.n_head, 1) * sizeof(float);

    int kqmax = 0;
    for (const auto& [name, t] : pack.tensors) {
        if (name == "token_embd.weight") continue;
        if (t.type != kF32 && t.type != kBF16 && !t.dense_stq && !t.shape.empty()) {
            kqmax = std::max(kqmax, (int) t.shape[0]);
        }
    }
    if (pack.mtp.present) {
        for (const auto& [name, t] : pack.mtp.tensors) {
            if (t.type != kF32 && t.type != kBF16 && !t.dense_stq && !t.shape.empty()) {
                kqmax = std::max(kqmax, (int) t.shape[0]);
            }
        }
        bytes += 8ull << 20;  // Layer-45 MTP fixed scratch + multi-row logits
    }
    if (kqmax > 0) bytes += kernels::native_q8_1_bytes(kqmax, kMmvqCols) + kQ8Slack;
    if (pack.has_dense_stq) {
        const int64_t mk = std::max<int64_t>({2 * pack.dense_stq_max_k, pack.dense_stq_max_ff, 128});
        const int64_t mo = std::max<int64_t>({pack.dense_stq_max_out, pack.dense_stq_max_ff, 128});
        bytes += kernels::stq_decode_scratch_bytes(kExpertRows, mk, mo);
    }

    bool any_moe = false, any_stq = false;
    for (const ExpertLayer& e : pack.experts) {
        if (e.blob_bytes != 0) any_moe = true;
        if (is_stq_layer(e)) any_stq = true;
    }
    if (any_moe) {
        const size_t nat_scr = kernels::native_expert_scratch_bytes(kMaxSumRows, g.n_ff_exp);
        const size_t stq_scr = any_stq ? kernels::exl3_expert_scratch_bytes(kMaxSumRows, g.n_embd, g.n_ff_exp) : 0;
        bytes += kernels::native_q8_1_bytes(g.n_embd, kExpertRows);
        bytes += std::max(nat_scr, stq_scr);
        bytes += (uint64_t) kMaxSumRows * (uint64_t) g.n_embd * sizeof(float);
        bytes += 2 * std::max<size_t>(sizeof(ExpertPlan), (size_t) (9 * kMaxSumRows + 4) * 4u);
    }
    return bytes;
}

uint64_t xing41_window_bytes(const Pack& pack, uint64_t context, int tokens, bool peer_share) {
    const Geometry& g = pack.geo;
    const ScratchPlan p = plan_scratch(g, tokens);
    const int a = std::min(std::max(tokens, 1), kAttStripe);
    const int srows = (tokens > kMmvqCols) ? std::min(a, kIdxTcRows) : std::min(std::max(tokens, 1), kIdxScoreRows);
    const uint64_t scores = (uint64_t) srows * std::max<uint64_t>(context, 1) * sizeof(float);
    const int kmax = std::max({g.n_embd, g.n_ff, g.n_head * g.v_dim});
    const uint64_t mmq = (tokens > kMmvqCols) ? prefill::mmq::q8_bytes(a, kmax) : 0;
    const uint64_t kvb_f16 = (tokens > kMmvqCols)
                                 ? (uint64_t) g.n_head * (uint64_t) (g.qk_nope + g.v_dim) *
                                       (uint64_t) g.kv_lora * sizeof(uint16_t)
                                 : 0;
    const uint64_t pmoe = prompt_moe_window_bytes(pack, tokens, peer_share);
    uint64_t dstq = 0;
    if (pack.has_dense_stq && tokens > kMmvqCols) {
        const int64_t me = std::max<int64_t>(pack.dense_stq_max_k, 128);
        const int64_t mf = std::max<int64_t>({pack.dense_stq_max_ff, (int64_t) a, 128});
        dstq = kernels::stq_prompt_scratch_bytes(a, me, mf);
    }
    return p.total + scores + mmq + kvb_f16 + pmoe + dstq;
}

uint64_t XingForward::scratch_bytes() const {
    const uint64_t sc_b = idx_scores_ ? idx_scores_floats_ * sizeof(float) : 0;
    const uint64_t mmq_b =
        (mmq_cap_ > 0 && kqmax_ > 0)
            ? (prefill::mmq::q8_bytes(mmq_cap_, kqmax_) + (uint64_t) mmq_cap_ * sizeof(int32_t))
            : 0;
    return scratch_bytes_ + prefill_kvb_bytes_ + prefill_kv_stage_bytes_ + prefill_idx_stage_bytes_ + stq_pmt_bytes_ +
           sc_b + mmq_b + (prompt_moe_ ? prompt_moe_->holding_bytes() : 0);
}

void XingForward::bind_session(XingSession& sess) {
    active_session_ = &sess;
    active_caches_ = &sess.caches(card_);
    active_graphs_ = &sess.graphs(card_);
    active_mtp_ = &sess.mtp_state();
}

XingForward::XingForward(const XingModel& model, int card, std::string& err)
    : model_(model),
      geo_(model.geo()),
      context_(model.context()),
      card_(card),
      device_(model.card_device(card)),
      l_begin_(model.layer_begin(card)),
      l_end_(model.layer_end(card)) {
    const core::OnDevice here(device_);
    const int E = geo_.n_embd;
    if (E <= 0 || geo_.n_vocab <= 0 || geo_.n_layers <= 0 || geo_.idx_top_k <= 0) {
        err = "xing41 forward: invalid geometry";
        return;
    }
    if (geo_.kv_lora != 512 || geo_.qk_rope != 64 || geo_.n_head % 8 != 0) {
        err = "xing41 forward: kernels require kv_lora=512, qk_rope=64, and n_head % 8 == 0";
        return;
    }
    if (geo_.idx_dim != 128 || geo_.idx_heads <= 0 || geo_.idx_heads > 64) {
        err = "xing41 forward: indexer kernels require idx_dim=128 and 1 <= idx_heads <= 64";
        return;
    }
    if (E % 128 != 0 || geo_.n_used > kMaxExpertsPerToken) {
        err = "xing41 forward: router requires n_embd % 128 == 0 and expert_used_count <= 8";
        return;
    }

    // Validate every device tensor format on this card before running.
    constexpr std::string_view kKvbSuffix = ".attn_kv_b.weight";
    for (const auto& [name, t] : model_.dev_tensors()) {
        if (model_.split() && t.device != device_) continue;
        if (name.size() >= kKvbSuffix.size() &&
            name.compare(name.size() - kKvbSuffix.size(), kKvbSuffix.size(), kKvbSuffix) == 0) {
            if (t.type != kF32 && t.type != kQ8_0 && t.type != kBF16) {
                err = "xing41 forward: '" + name + "' requires F32, BF16, or Q8_0 (got " +
                      std::string(ggml_type_name(t.type)) + ")";
                return;
            }
        }
        if (t.type == kF32 || t.type == kBF16 || t.dense_stq) continue;
        if (!kernels::native_mmvq_supported(t.type)) {
            err = "xing41 forward: dense tensor '" + name + "' has unsupported type " + ggml_type_name(t.type);
            return;
        }
        if (t.shape.empty()) {
            err = "xing41 forward: dense tensor '" + name + "' has empty shape";
            return;
        }
        uint64_t out_rows = 1;
        for (size_t a = 1; a < t.shape.size(); ++a) out_rows *= t.shape[a];
        const size_t want = kernels::native_mmvq_weight_bytes(t.type, (int) t.shape[0], (int) out_rows);
        if (want != t.bytes) {
            err = "xing41 forward: dense tensor '" + name + "' bytes (" + std::to_string(t.bytes) +
                  ") != expected (" + std::to_string(want) + ")";
            return;
        }
        kqmax_ = std::max(kqmax_, (int) t.shape[0]);
    }

    if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) {
        err = "xing41 forward: cublasCreate failed";
        return;
    }
    cublasSetStream(cublas_, model_.stream(card_));
    if (!ck(cudaMalloc(&cublas_ws_, kCublasWorkspace), "cublas workspace", err)) return;
    cublasSetWorkspace(cublas_, cublas_ws_, kCublasWorkspace);
    held_bytes_ += kCublasWorkspace;

    mla_max_splits_ = mla_splits_for_heads(geo_.n_head);
    if (mla_max_splits_ > 1) {
        const size_t split_bytes = dsa_mla_split_ws_floats(mla_max_splits_, geo_.n_head, 1) * sizeof(float);
        if (!ck(cudaMalloc(reinterpret_cast<void**>(&mla_split_ws_), split_bytes), "MLA split workspace", err)) return;
        held_bytes_ += split_bytes;
    }

    if (!ck(cudaEventCreateWithFlags(&emb_done_, cudaEventDisableTiming), "embedding event", err) ||
        !ck(cudaHostAlloc(reinterpret_cast<void**>(&h_bounds_), 2 * sizeof(int32_t), cudaHostAllocDefault),
            "pinned mmq bounds", err))
        return;
    h_bounds_[0] = 0;
    h_bounds_[1] = 0;

    if (kqmax_ > 0) {
        const size_t qbytes = kernels::native_q8_1_bytes(kqmax_, kMmvqCols) + kQ8Slack;
        if (!ck(cudaMalloc(&dq8_, qbytes), "q8_1 activations", err) ||
            !ck(cudaMemset(dq8_, 0, qbytes), "q8_1 activations clear", err))
            return;
        held_bytes_ += qbytes;
        if (prefill::mmq::built()) {
            mmq_ = new prefill::mmq::Context();
        }
    }

    if (model_.pack().has_dense_stq && !init_dense_stq_decode(err)) return;

    if (model_.tier(card_)) {
        const size_t xq_b = kernels::native_q8_1_bytes(E, kExpertRows);
        const size_t scr_b = std::max(kernels::native_expert_scratch_bytes(kMaxSumRows, geo_.n_ff_exp),
                                      model_.has_stq_layers() ? kernels::exl3_expert_scratch_bytes(kMaxSumRows, E, geo_.n_ff_exp) : 0);
        const size_t rows_b = (size_t) kMaxSumRows * (size_t) E * sizeof(float);
        const size_t plan_b = std::max<size_t>(sizeof(ExpertPlan), (size_t) (9 * kMaxSumRows + 4) * 4u);
        if (!ck(cudaMalloc(&x_q8_, xq_b), "expert q8_1", err) ||
            !ck(cudaMalloc(&ex_scr_, scr_b), "expert scratch", err) ||
            !ck(cudaMalloc(reinterpret_cast<void**>(&ex_rows_), rows_b), "expert rows", err) ||
            !ck(cudaMalloc(&plan_dev_[0], plan_b), "expert plan 0", err) ||
            !ck(cudaMalloc(&plan_dev_[1], plan_b), "expert plan 1", err))
            return;
        held_bytes_ += xq_b + scr_b + rows_b + 2 * plan_b;
        if (!ck(cudaHostAlloc(&h_join_, 64, cudaHostAllocMapped | cudaHostAllocPortable), "join word", err) ||
            !ck(cudaHostGetDevicePointer(&d_join_, h_join_, 0), "join word map", err))
            return;
        std::memset(h_join_, 0, 64);
        if (prompt_moe_usable(model_.pack(), l_begin_, l_end_)) {
            auto pm = std::make_unique<PromptMoe>(model_, card_, model_.stream(card_));
            if (!pm->init(kWidePrefillChunk, cublas_, err)) return;
            prompt_moe_ = std::move(pm);
        }
    }

    if (card_ == model_.head_card() && model_.mtp_enabled() && model_.draft_tier()) {
        if (!init_mtp(err)) return;
    }
    if (!init_host_vmm_stage(err)) return;

    ok_ = true;
}

XingForward::~XingForward() {
    const core::OnDevice here(device_);
    std::string ign;
    (void) finish_pending_moe(ign);
    if (model_.stream(card_)) cudaStreamSynchronize(model_.stream(card_));
    free_host_vmm_stage();
    free_dense_stq_scratch();
    free_mtp();
    if (batch_logits_) cudaFree(batch_logits_);
    prompt_moe_.reset();
    free_scratch();
    if (dec_scratch_base_) {
        cudaFree(dec_scratch_base_);
        dec_scratch_base_ = nullptr;
    }
    if (idx_scores_) cudaFree(idx_scores_);
    if (h_ids_) cudaFreeHost(h_ids_);
    if (h_x_) cudaFreeHost(h_x_);
    if (h_pos_) cudaFreeHost(h_pos_);
    if (h_emb_) cudaFreeHost(h_emb_);
    if (h_bounds_) cudaFreeHost(h_bounds_);
    if (h_join_) cudaFreeHost(h_join_);
    if (plan_dev_[0]) cudaFree(plan_dev_[0]);
    if (plan_dev_[1]) cudaFree(plan_dev_[1]);
    if (ex_rows_) cudaFree(ex_rows_);
    if (ex_scr_) cudaFree(ex_scr_);
    if (x_q8_) cudaFree(x_q8_);
    for (void* p : mmq_pad_) {
        if (p) cudaFree(p);
    }
    if (mmq_xq_) cudaFree(mmq_xq_);
    if (mmq_ids_) cudaFree(mmq_ids_);
    if (mmq_bounds_) cudaFree(mmq_bounds_);
    delete mmq_;
    if (dq8_) cudaFree(dq8_);
    if (emb_done_) cudaEventDestroy(emb_done_);
    free_prefill_kvb();
    if (mla_split_ws_) cudaFree(mla_split_ws_);
    if (cublas_ws_) cudaFree(cublas_ws_);
    if (cublas_) cublasDestroy(cublas_);
}

bool XingForward::ensure_prefill_kvb(std::string& err) {
    if (w_uk_f16_ && w_uv_f16_) return true;
    const size_t uk_bytes = (size_t) geo_.n_head * (size_t) geo_.qk_nope * (size_t) geo_.kv_lora * sizeof(uint16_t);
    const size_t uv_bytes = (size_t) geo_.n_head * (size_t) geo_.v_dim * (size_t) geo_.kv_lora * sizeof(uint16_t);
    if (!ck(cudaMalloc(reinterpret_cast<void**>(&w_uk_f16_), uk_bytes), "W_UK f16 scratch", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&w_uv_f16_), uv_bytes), "W_UV f16 scratch", err)) {
        free_prefill_kvb();
        return false;
    }
    prefill_kvb_bytes_ = uk_bytes + uv_bytes;
    return true;
}

void XingForward::free_prefill_kvb() {
    if (w_uk_f16_) { cudaFree(w_uk_f16_); w_uk_f16_ = nullptr; }
    if (w_uv_f16_) { cudaFree(w_uv_f16_); w_uv_f16_ = nullptr; }
    prefill_kvb_bytes_ = 0;
}

bool XingForward::prepare_graph_scores(int T, int64_t max_pos, std::string& err) {
    const int need_len = (int) std::max<int64_t>(max_pos + 1, 1);
    if (idx_graph_stride_ >= need_len && idx_scores_floats_ >= (size_t) std::max(T, kExpertRows) * (size_t) idx_graph_stride_) {
        return true;
    }
    int stride = (int) std::min<uint64_t>(context_, 65536ull);
    if (stride < need_len) {
        stride = 4096;
        while (stride < need_len && stride < (int) context_) stride *= 2;
        stride = std::min(stride, (int) context_);
    }
    stride = std::max(stride, need_len);
    const size_t need_floats = (size_t) kExpertRows * (size_t) stride;
    if (need_floats > idx_scores_floats_) {
        if (!ensure_scores_buf(kExpertRows, stride, err)) return false;
    } else if (idx_graph_stride_ != stride) {
        invalidate_graphs();
    }
    idx_graph_stride_ = stride;
    return true;
}

void XingForward::free_scratch() {
    if (scratch_base_) {
        cudaFree(scratch_base_);
        scratch_base_ = nullptr;
    }
    prefill_s_ = Scratch{};
    s_ = dec_s_;
    scratch_bytes_ = 0;
    cap_ = 0;
}

bool XingForward::grow_scratch(int T, std::string& err) {
    auto bind_views = [](Scratch& dst, void* raw, const ScratchPlan& p) {
        uint8_t* base = static_cast<uint8_t*>(raw);
        auto at_f = [&](uint64_t off) { return reinterpret_cast<float*>(base + off); };
        auto at_i = [&](uint64_t off) { return reinterpret_cast<int32_t*>(base + off); };
        dst.pos = at_i(p.off_pos);
        dst.x = at_f(p.off_x);
        dst.normed = at_f(p.off_normed);
        dst.sub_out = at_f(p.off_ffn_out);
        dst.ffn_out = at_f(p.off_ffn_out);
        dst.q_a = at_f(p.off_q_a);
        dst.q_resid = at_f(p.off_q_resid);
        dst.q = at_f(p.off_q);
        dst.kv_a = at_f(p.off_kv_a);
        dst.q_nope_ht_f16 = reinterpret_cast<uint16_t*>(base + p.off_q_nope_ht);
        dst.q_lat = at_f(p.off_q_lat);
        dst.o_lat = at_f(p.off_o_lat);
        dst.o_ht = at_f(p.off_o_ht);
        dst.o_th = at_f(p.off_o_th);
        dst.iq = at_f(p.off_iq);
        dst.ik = at_f(p.off_ik);
        dst.iw = at_f(p.off_iw);
        dst.idx_q_bf16 = p.has_tc_idx ? reinterpret_cast<uint16_t*>(base + p.off_idx_q_bf16) : nullptr;
        dst.idx_k_bf16 = p.has_tc_idx ? reinterpret_cast<uint16_t*>(base + p.off_idx_k_bf16) : nullptr;
        dst.idx_dots = p.has_tc_idx ? at_f(p.off_idx_dots) : nullptr;
        dst.sel_idx = at_i(p.off_sel_idx);
        dst.ff_g = at_f(p.off_ff_g);
        dst.ff_u = at_f(p.off_ff_u);
        dst.ff_h = at_f(p.off_ff_h);
        dst.sh_out = at_f(p.off_sh_out);
        dst.rlogits = at_f(p.off_rlogits);
        dst.rids = at_i(p.off_rids);
        dst.rweights = at_f(p.off_rweights);
    };

    if (T <= kExpertRows) {
        if (!dec_scratch_base_) {
            const ScratchPlan p = plan_scratch(geo_, kExpertRows);
            if (!ck(cudaMalloc(&dec_scratch_base_, (size_t) p.total), "decode window scratch", err)) return false;
            bind_views(dec_s_, dec_scratch_base_, p);
            held_bytes_ += p.total;
        }
        s_ = dec_s_;
        return true;
    }

    if (T <= cap_ && scratch_base_) {
        s_ = prefill_s_;
        return true;
    }
    const ScratchPlan p = plan_scratch(geo_, T);
    free_scratch();
    if (!ck(cudaMalloc(&scratch_base_, (size_t) p.total), "window scratch", err)) return false;
    bind_views(prefill_s_, scratch_base_, p);
    s_ = prefill_s_;
    scratch_bytes_ = p.total;
    cap_ = T;
    return true;
}

void XingForward::release_wide_window() {
    const core::OnDevice here(device_);
    if (cap_ > kExpertRows || mmq_cap_ > 0 || w_uk_f16_ || w_uv_f16_ || prefill_kv_stage_ || prefill_idx_stage_ ||
        stq_pmt_base_ || (prompt_moe_ && prompt_moe_->holding_bytes() > 0)) {
        cudaStreamSynchronize(model_.stream(card_));
    }
    if (prompt_moe_) prompt_moe_->release_buffers();
    if (cap_ > kExpertRows) {
        free_scratch();
    }
    free_prefill_kvb();
    free_prefill_host_stage();
    free_dense_stq_prompt_scratch();
    if (idx_scores_ && idx_scores_floats_ > (size_t) kExpertRows * 65536u) {
        invalidate_graphs();
        cudaFree(idx_scores_);
        idx_scores_ = nullptr;
        idx_scores_floats_ = 0;
        idx_graph_stride_ = 0;
    }
    if (mmq_cap_ > 0) {
        if (mmq_xq_) { cudaFree(mmq_xq_); mmq_xq_ = nullptr; }
        if (mmq_ids_) { cudaFree(mmq_ids_); mmq_ids_ = nullptr; }
        mmq_cap_ = 0;
        mmq_ids_n_ = 0;
        mmq_xq_type_ = -1;
        mmq_xq_k_ = 0;
        mmq_xq_t_ = 0;
    }
}

bool XingForward::ensure_host_rows(int T, std::string& err) {
    if (T <= h_cap_) return true;
    if (h_ids_) { cudaFreeHost(h_ids_); h_ids_ = nullptr; }
    if (h_x_) { cudaFreeHost(h_x_); h_x_ = nullptr; }
    h_cap_ = 0;
    const size_t ids_b = (size_t) T * (size_t) geo_.n_used * sizeof(int32_t);
    const size_t x_b = (size_t) std::min(T, kExpertRows) * (size_t) geo_.n_embd * sizeof(float);
    if (!ck(cudaHostAlloc(reinterpret_cast<void**>(&h_ids_), ids_b, cudaHostAllocDefault), "pinned router ids", err) ||
        !ck(cudaHostAlloc(reinterpret_cast<void**>(&h_x_), x_b, cudaHostAllocDefault), "pinned router act", err))
        return false;
    h_cap_ = T;
    return true;
}

bool XingForward::ensure_emb_host(int T, std::string& err) {
    if (T <= h_emb_cap_) return true;
    if (h_pos_) { cudaFreeHost(h_pos_); h_pos_ = nullptr; }
    if (h_emb_) { cudaFreeHost(h_emb_); h_emb_ = nullptr; }
    h_emb_cap_ = 0;
    const size_t pos_b = (size_t) T * sizeof(int32_t);
    const size_t emb_b = (size_t) std::min(T, kAttStripe) * (size_t) geo_.n_embd * sizeof(float);
    if (!ck(cudaHostAlloc(reinterpret_cast<void**>(&h_pos_), pos_b, cudaHostAllocDefault), "pinned pos", err) ||
        !ck(cudaHostAlloc(reinterpret_cast<void**>(&h_emb_), emb_b, cudaHostAllocDefault), "pinned emb", err))
        return false;
    h_emb_cap_ = T;
    return true;
}

bool XingForward::grow_mmq(int rows, std::string& err) {
    if (rows <= mmq_cap_) return true;
    void* xq = nullptr;
    int32_t* ids = nullptr;
    if (!ck(cudaMalloc(&xq, prefill::mmq::q8_bytes(rows, kqmax_)), "mmq q8 activations", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&ids), (size_t) rows * sizeof(int32_t)), "mmq row ids", err)) {
        if (xq) cudaFree(xq);
        if (ids) cudaFree(ids);
        return false;
    }
    if (!mmq_bounds_ &&
        !ck(cudaMalloc(reinterpret_cast<void**>(&mmq_bounds_), 2 * sizeof(int32_t)), "mmq bounds", err)) {
        cudaFree(xq);
        cudaFree(ids);
        return false;
    }
    if (mmq_xq_) cudaFree(mmq_xq_);
    if (mmq_ids_) cudaFree(mmq_ids_);
    mmq_xq_ = xq;
    mmq_ids_ = ids;
    mmq_cap_ = rows;
    mmq_ids_n_ = 0;
    mmq_xq_type_ = -1;
    mmq_xq_k_ = 0;
    mmq_xq_t_ = 0;
    return true;
}

const void* XingForward::mmq_weight(const DevTensor& w, int K, std::string& err) {
    const size_t past = prefill::mmq::read_past_bytes(w.type, K);
    if (!past) return w.ptr;
    for (size_t i = 0; i < mmq_src_.size(); ++i) {
        if (mmq_src_[i] == w.ptr) return mmq_pad_[i];
    }
    void* pad = nullptr;
    if (!ck(cudaMalloc(&pad, (size_t) w.bytes + past), w.name.c_str(), err)) return nullptr;
    if (!ck(cudaMemcpy(pad, w.ptr, (size_t) w.bytes, cudaMemcpyDeviceToDevice), w.name.c_str(), err) ||
        !ck(cudaMemset(static_cast<uint8_t*>(pad) + w.bytes, 0, past), w.name.c_str(), err)) {
        cudaFree(pad);
        return nullptr;
    }
    mmq_src_.push_back(w.ptr);
    mmq_pad_.push_back(pad);
    held_bytes_ += w.bytes + past;
    return pad;
}

bool XingForward::proj_mmq(const DevTensor& w, const float* x, float* y, int T, int N, int K, std::string& err,
                           bool xq_ready) {
    namespace mmq = prefill::mmq;
    if (!grow_mmq(T, err)) return false;
    const void* wdev = mmq_weight(w, K, err);
    if (!wdev) return false;
    const int64_t tile = ((int64_t) w.type << 32) | (uint32_t) N;
    if (std::find(mmq_tiles_.begin(), mmq_tiles_.end(), tile) == mmq_tiles_.end()) {
        mmq::load(w.type, N);
        mmq_tiles_.push_back(tile);
    }
    if (mmq_ids_n_ != T) {
        if (mmq_ids_n_ != 0 && !ck(cudaStreamSynchronize(model_.stream(card_)), "mmq bounds sync", err)) return false;
        mmq::iota(mmq_ids_, T, model_.stream(card_));
        h_bounds_[0] = 0;
        h_bounds_[1] = T;
        if (!ck(cudaMemcpyAsync(mmq_bounds_, h_bounds_, 2 * sizeof(int32_t), cudaMemcpyHostToDevice,
                                model_.stream(card_)),
                "mmq bounds upload", err))
            return false;
        mmq_ids_n_ = T;
    }
    if (!xq_ready) {
        mmq::quantize(x, nullptr, mmq_xq_, w.type, K, K, T, model_.stream(card_));
        mmq_xq_type_ = w.type;
        mmq_xq_k_ = K;
        mmq_xq_t_ = T;
    }
    mmq::Product p;
    p.w = wdev;
    p.type = w.type;
    p.w_rows = N;
    p.w_cols = K;
    p.expert_bytes = mmq::matrix_bytes(w.type, N, K);
    p.n = 1;
    p.xq = mmq_xq_;
    p.bounds = mmq_bounds_;
    p.ids = mmq_ids_;
    p.total_rows = T;
    p.max_rows = T;
    p.dst = y;
    p.ld_dst = N;
    mmq_->run(p, model_.stream(card_));
    return true;
}

bool XingForward::quantize_act(const float* x, int T, int K, int w_type, std::string& err) {
    if (T <= kMmvqCols) {
        if (dq8_ && K <= kqmax_) kernels::native_quantize_q8_1(x, dq8_, K, T, model_.stream(card_));
        return true;
    }
    if (mmq_ && w_type >= 0 && prefill::mmq::supported(w_type)) {
        if (!grow_mmq(T, err)) return false;
        prefill::mmq::quantize(x, nullptr, mmq_xq_, w_type, K, K, T, model_.stream(card_));
        mmq_xq_type_ = w_type;
        mmq_xq_k_ = K;
        mmq_xq_t_ = T;
    }
    return true;
}

bool XingForward::proj(const DevTensor* w, const float* x, float* y, int T, int N, int K, std::string& err,
                       bool q8_ready, const void* q8_override) {
    if (!w || !w->ptr) {
        err = "xing41 forward: missing dense projection tensor";
        return false;
    }
    uint64_t out_rows = 1;
    for (size_t a = 1; a < w->shape.size(); ++a) out_rows *= w->shape[a];
    if (w->shape.empty() || w->shape[0] != (uint64_t) K || out_rows != (uint64_t) N) {
        err = "xing41 forward: shape mismatch on '" + w->name + "'";
        return false;
    }
    cudaStream_t st = model_.stream(card_);
    if (w->type == kF32) {
        if (K % 16 != 0) {
            err = "xing41 forward: F32 projection '" + w->name + "' K=" + std::to_string(K) + " not multiple of 16";
            return false;
        }
        kernels::f32_rows_dot(x, static_cast<const float*>(w->ptr), y, T, N, K, st);
        return true;
    }
    if (w->type == kBF16) {
        kernels::bf16_gemv_fp32_mmvf_multi(x, K, static_cast<const uint16_t*>(w->ptr), y, N, K, N, T, st);
        return true;
    }
    if (w->dense_stq) {
        return proj_dense_stq(*w, x, y, T, N, K, err);
    }
    if (!dq8_ && !q8_override) {
        err = "xing41 forward: missing q8_1 activation buffer for '" + w->name + "'";
        return false;
    }
    if (T <= kMmvqCols) {
        const void* q8 = q8_override ? q8_override : dq8_;
        if (!q8_ready && !q8_override) kernels::native_quantize_q8_1(x, dq8_, K, T, st);
        kernels::native_mmvq(w->type, w->ptr, q8, y, K, N, T, st);
        return true;
    }
    if (mmq_ && prefill::mmq::supported(w->type) && prefill::mmq::fits(w->type, N)) {
        const bool xq_ok = q8_ready && mmq_xq_type_ == w->type && mmq_xq_k_ == K && mmq_xq_t_ == T;
        return proj_mmq(*w, x, y, T, N, K, err, xq_ok);
    }
    // Fallback for small synthetic shapes where MMQ tile does not fit N: chunked MMVQ (8 cols at a time).
    for (int t0 = 0; t0 < T; t0 += kMmvqCols) {
        const int nt = std::min(kMmvqCols, T - t0);
        kernels::native_quantize_q8_1(x + (size_t) t0 * K, dq8_, K, nt, st);
        kernels::native_mmvq(w->type, w->ptr, dq8_, y + (size_t) t0 * N, K, N, nt, st);
    }
    return true;
}

const float* XingForward::f32_weight(int layer, const char* suffix, std::string& err) {
    const DevTensor* t = layer < 0 ? model_.tensor(suffix) : model_.tensor(layer, suffix);
    if (!t || !t->ptr) {
        err = "xing41 forward: missing tensor " +
              (layer < 0 ? std::string(suffix) : ("blk." + std::to_string(layer) + "." + suffix));
        return nullptr;
    }
    if (t->type != kF32) {
        err = "xing41 forward: tensor '" + t->name + "' expected F32, got " + ggml_type_name(t->type);
        return nullptr;
    }
    return static_cast<const float*>(t->ptr);
}

bool XingForward::embed(const int32_t* tokens, int T, float* out, std::string& err) {
    const int E = geo_.n_embd;
    const TensorRef* te = model_.pack().find("token_embd.weight");
    if (!te || te->shape.size() < 2 || (int) te->shape[0] != E) {
        err = "xing41 forward: missing or malformed token_embd.weight";
        return false;
    }
    int blck = 0;
    uint64_t row = 0;
    switch (te->type) {
        case kF32:  blck = 1;   row = 4ull * (uint64_t) E; break;
        case kBF16: blck = 1;   row = 2ull * (uint64_t) E; break;
        case kQ8_0: blck = 32;  row = (uint64_t) (E / 32) * 34ull; break;
        case kQ4_K: blck = 256; row = (uint64_t) (E / 256) * 144ull; break;
        case kQ5_K: blck = 256; row = (uint64_t) (E / 256) * 176ull; break;
        case kQ6_K: blck = 256; row = (uint64_t) (E / 256) * 210ull; break;
        default: break;
    }
    if (!row || (E % blck) != 0 || te->bytes < row * te->shape[1]) {
        err = "xing41 forward: unsupported token_embd.weight layout (" + std::string(ggml_type_name(te->type)) + ")";
        return false;
    }

    if (te->type != kF32 && h_raw_emb_.size() < (size_t) row) h_raw_emb_.resize((size_t) row);
    cudaStream_t st = model_.stream(card_);
    for (int t0 = 0; t0 < T; t0 += kAttStripe) {
        if (t0 > 0 && !ck(cudaStreamSynchronize(st), "embedding stripe sync", err)) return false;
        const int nt = std::min(kAttStripe, T - t0);
        for (int t = 0; t < nt; ++t) {
            const int32_t v = tokens[t0 + t];
            if (v < 0 || v >= geo_.n_vocab) {
                err = "xing41 forward: token id " + std::to_string(v) + " outside vocab [0, " +
                      std::to_string(geo_.n_vocab) + ")";
                return false;
            }
            float* dst = h_emb_ + (size_t) t * (size_t) E;
            void* raw = te->type == kF32 ? static_cast<void*>(dst) : static_cast<void*>(h_raw_emb_.data());
            if (!platform::pread_all(model_.read_fd(), raw, (size_t) row, te->offset + (uint64_t) v * row)) {
                err = "xing41 forward: failed reading token_embd row " + std::to_string(v);
                return false;
            }
            const uint8_t* p = h_raw_emb_.data();
            if (te->type == kBF16) {
                for (int i = 0; i < E; ++i) {
                    uint16_t u16 = 0;
                    std::memcpy(&u16, p + (size_t) i * 2, 2);
                    const uint32_t bits = static_cast<uint32_t>(u16) << 16;
                    std::memcpy(&dst[i], &bits, 4);
                }
            } else if (te->type == kQ8_0) {
                for (int b = 0; b < E / 32; ++b) dequantize_q8_0(p + b * 34, dst + b * 32);
            } else if (te->type == kQ4_K) {
                for (int b = 0; b < E / 256; ++b) dequantize_q4_K(p + b * 144, dst + b * 256);
            } else if (te->type == kQ5_K) {
                for (int b = 0; b < E / 256; ++b) dequantize_q5_K(p + b * 176, dst + b * 256);
            } else if (te->type == kQ6_K) {
                for (int b = 0; b < E / 256; ++b) dequantize_q6_K(p + b * 210, dst + b * 256);
            }
        }
        if (!ck(cudaMemcpyAsync(out + (size_t) t0 * (size_t) E, h_emb_, (size_t) nt * (size_t) E * sizeof(float),
                                cudaMemcpyHostToDevice, st),
                "embedding upload", err))
            return false;
    }
    return true;
}

bool XingForward::run_layer_range(const int32_t* tokens, int n_tokens, int64_t pos0, bool want_logits,
                                  std::string& err, int logit_rows) {
    const int E = geo_.n_embd;
    cudaStream_t st = model_.stream(card_);
    last_capture_ms_ = 0.0;
    const bool use_graph = graphs_on_ && active_graphs_ && n_tokens <= kExpertRows && (geo_.kv_lora % 128 == 0);
    if (use_graph) {
        if (!prepare_graph_scores(n_tokens, pos0 + n_tokens - 1, err)) return false;
        const bool cur_short = (pos0 + n_tokens <= (int64_t) geo_.idx_top_k);
        if (active_graphs_->gen != graph_gen_ || active_graphs_->short_ctx != cur_short) {
            active_graphs_->clear(device_);
            active_graphs_->gen = graph_gen_;
            active_graphs_->short_ctx = cur_short;
        }
        const size_t need_g = (size_t) geo_.n_layers * (size_t) kExpertRows;
        if (active_graphs_->layer.size() != need_g) active_graphs_->layer.assign(need_g, nullptr);
    }

    // RAII safety: always drain any pending CPU/Peer MoE join on error exits so GPU wait_flag_ge never hangs.
    struct PendGuard {
        XingForward* self = nullptr;
        ~PendGuard() {
            if (self && self->pend_.active) {
                std::string ign;
                (void) self->finish_pending_moe(ign);
            }
        }
    } pguard{this};

    auto run_graph_part = [&](cudaGraphExec_t& ex, auto&& body) -> bool {
        if (!use_graph) return body();
        if (ex) {
            return ck(core::window_sync::timed_graph_launch(ex, st), "decode graph launch", err);
        }
        // Drain any pending wait_flag_ge BEFORE first-time capture/instantiate (avoids CUDA driver lock inversion).
        if (!finish_pending_moe(err)) return false;
        const auto cap_t0 = std::chrono::steady_clock::now();
        if (!ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed), "graph begin capture", err)) return false;
        const kernels::PdlState prev_pdl = kernels::pdl_state();
        kernels::pdl_state().on = kernels::pdl_requested();
        kernels::pdl_state().plain = 1;
        const bool ok_body = body();
        kernels::pdl_state() = prev_pdl;
        cudaGraph_t g = nullptr;
        const cudaError_t ce_end = cudaStreamEndCapture(st, &g);
        if (!ok_body || ce_end != cudaSuccess) {
            if (g) cudaGraphDestroy(g);
            if (ok_body) err = std::string("xing41 graph capture: ") + cudaGetErrorString(ce_end);
            return false;
        }
        cudaGraphExec_t ne = nullptr;
        const cudaError_t ce_inst = cudaGraphInstantiateWithFlags(&ne, g, 0);
        cudaGraphDestroy(g);
        last_capture_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cap_t0).count();
        if (ce_inst != cudaSuccess) {
            if (ne) cudaGraphExecDestroy(ne);
            err = std::string("xing41 graph instantiate: ") + cudaGetErrorString(ce_inst);
            return false;
        }
        ex = ne;
        return ck(core::window_sync::timed_graph_launch(ex, st), "decode graph first launch", err);
    };

    cudaGraphExec_t dummy_gx = nullptr;
    const bool do_peer_prep = (n_tokens > kExpertRows && prompt_moe_ != nullptr);
    for (int l = l_begin_; l < l_end_; ++l) {
        if (do_peer_prep && model_.has_experts(l)) prompt_moe_->prepare_layer(l);
        const bool dense_l = geo_.is_dense_mlp(l);
        cudaGraphExec_t& gx =
            use_graph ? active_graphs_->layer[(size_t) l * (size_t) kExpertRows + (size_t) (n_tokens - 1)] : dummy_gx;
        const bool ok_l = run_graph_part(gx, [&]() -> bool {
            const float* attn_norm = f32_weight(l, "attn_norm.weight", err);
            if (!attn_norm) return false;
            kernels::rms_norm_rows(s_.x, attn_norm, s_.normed, n_tokens, E, geo_.rms_eps, st);

            if (!attention(l, s_.normed, n_tokens, pos0, err)) return false;
            kernels::add_inplace(s_.x, s_.sub_out, (int64_t) n_tokens * E, st);

            const float* ffn_norm = f32_weight(l, "ffn_norm.weight", err);
            if (!ffn_norm) return false;
            kernels::rms_norm_rows(s_.x, ffn_norm, s_.normed, n_tokens, E, geo_.rms_eps, st);

            if (dense_l) {
                if (!mlp(l, s_.normed, n_tokens, err)) return false;
                kernels::add_inplace(s_.x, s_.ffn_out, (int64_t) n_tokens * E, st);
            } else {
                const float* gate = f32_weight(l, "ffn_gate_inp.weight", err);
                const float* bias = f32_weight(l, "ffn_exp_probs_b", err);
                if (!gate || !bias) return false;
                kernels::RouterArgs ra;
                ra.n_expert = geo_.n_expert;
                ra.n_embd = E;
                ra.k = geo_.n_used;
                ra.weight_scale = geo_.routed_scale;
                ra.gate = kernels::RouterGate::Sigmoid;
                for (int a0 = 0; a0 < n_tokens; a0 += kAttStripe) {
                    const int A = std::min(kAttStripe, n_tokens - a0);
                    kernels::router(s_.normed + (size_t) a0 * (size_t) E, gate, bias, A, ra, s_.rlogits,
                                    s_.rids + (size_t) a0 * (size_t) geo_.n_used,
                                    s_.rweights + (size_t) a0 * (size_t) geo_.n_used, st);
                }
            }
            return true;
        });
        if (!ok_l) return false;

        if (!dense_l) {
            if (!mlp(l, s_.normed, n_tokens, err)) return false;
            kernels::add_inplace(s_.x, s_.ffn_out, (int64_t) n_tokens * E, st);
        }
    }

    if (!finish_pending_moe(err)) return false;

    if (want_logits && card_ == model_.head_card()) {
        const int lr = std::clamp(logit_rows, 1, std::min(n_tokens, kExpertRows));
        if (lr > 1 && !active_session_->ensure_row_logits(err)) return false;
        const bool head_graph = use_graph && (lr == n_tokens);
        auto run_head = [&]() -> bool {
            const float* out_norm = f32_weight(-1, "output_norm.weight", err);
            if (!out_norm) return false;
            const float* tail_x = s_.x + (size_t) (n_tokens - lr) * (size_t) E;
            kernels::rms_norm_rows(tail_x, out_norm, s_.normed, lr, E, geo_.rms_eps, st);
            if (lr == 1) {
                return proj(model_.tensor("output.weight"), s_.normed, active_session_->logits(), 1, geo_.n_vocab, E,
                            err);
            }
            return proj(model_.tensor("output.weight"), s_.normed, active_session_->row_logits(), lr, geo_.n_vocab, E,
                        err);
        };
        if (head_graph) {
            if (!run_graph_part(active_graphs_->head[lr - 1], run_head)) return false;
        } else {
            if (!run_head()) return false;
        }
        active_session_->set_last_logit_rows(lr);
    }

    if (card_ == model_.head_card() && mtp_ready_ && tokens) {
        if (!mtp_update_cache_from(s_.x, tokens, n_tokens, pos0, err)) return false;
    }

    return ck(cudaGetLastError(), "forward launch", err);
}

bool XingForward::run(XingSession& sess, const int32_t* tokens, int n_tokens, int64_t pos0, bool want_logits,
                      std::string& err, int logit_rows) {
    const core::OnDevice here(device_);
    if (!ok_) {
        err = "xing41 forward: pass is not initialized";
        return false;
    }
    if (n_tokens <= 0 || pos0 < 0 || (uint64_t) (pos0 + n_tokens) > context_) {
        err = "xing41 forward: token range exceeds session context";
        return false;
    }
    bind_session(sess);
    if (!grow_scratch(n_tokens, err)) return false;

    // Wait for any prior run's H2D pos/embedding upload before overwriting h_pos_ / h_emb_.
    if (!ck(cudaEventSynchronize(emb_done_), "previous embedding sync", err)) return false;
    if (!ensure_emb_host(n_tokens, err)) return false;

    for (int t = 0; t < n_tokens; ++t) h_pos_[t] = (int32_t) (pos0 + t);
    if (!ck(cudaMemcpyAsync(s_.pos, h_pos_, (size_t) n_tokens * sizeof(int32_t), cudaMemcpyHostToDevice,
                            model_.stream(card_)),
            "pos upload", err))
        return false;
    if (!embed(tokens, n_tokens, s_.x, err)) return false;
    if (!ck(cudaEventRecord(emb_done_, model_.stream(card_)), "embedding event record", err)) return false;

    return run_layer_range(tokens, n_tokens, pos0, want_logits, err, logit_rows);
}

bool XingForward::prepare_split_input(int n_tokens, int64_t pos0, std::string& err) {
    const core::OnDevice here(device_);
    if (!ok_) {
        err = "xing41 forward: split pass is not initialized";
        return false;
    }
    if (n_tokens <= 0 || pos0 < 0 || (uint64_t) (pos0 + n_tokens) > context_) {
        err = "xing41 forward: split token range exceeds session context";
        return false;
    }
    if (!grow_scratch(n_tokens, err)) return false;
    if (!ck(cudaEventSynchronize(emb_done_), "previous split pos sync", err)) return false;
    if (!ensure_emb_host(n_tokens, err)) return false;

    for (int t = 0; t < n_tokens; ++t) h_pos_[t] = (int32_t) (pos0 + t);
    if (!ck(cudaMemcpyAsync(s_.pos, h_pos_, (size_t) n_tokens * sizeof(int32_t), cudaMemcpyHostToDevice,
                            model_.stream(card_)),
            "split pos upload", err))
        return false;
    return ck(cudaEventRecord(emb_done_, model_.stream(card_)), "split pos event record", err);
}

bool XingForward::run_from_hidden(XingSession& sess, const int32_t* tokens, int n_tokens, int64_t pos0,
                                  bool want_logits, std::string& err, int logit_rows) {
    const core::OnDevice here(device_);
    bind_session(sess);
    return run_layer_range(tokens, n_tokens, pos0, want_logits, err, logit_rows);
}

}  // namespace basalt::models::xing41
