// src/models/xing41/forward.hpp - Xing4.1-Flash shared per-card forward pass (solo graphed + multi-slot batched).
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/stq_dense.hpp"
#include "models/xing41/kernels/mla_dsa.hpp"
#include "models/xing41/pack.hpp"

#include <cublas_v2.h>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::prefill::mmq {
class Context;
}

namespace basalt::models::xing41 {

class PromptMoe;
class XingCaches;
class XingModel;
class XingSession;
struct DevTensor;

inline constexpr int kMaxPrefillChunk = 8192;
// Larger prompt windows use spare memory only. Tier reservations stay at the normal chunk size.
inline constexpr int kWidePrefillChunk = 16384;
inline constexpr int kShortPrefillChunk = 256;
inline constexpr int kAttStripe = 256;
inline constexpr int kIdxScoreRows = 16;
inline constexpr int kIdxKeyTile = 512;
inline constexpr int kIdxTcRows = 32;
inline constexpr int kMmvqCols = 8;

/// Per-session captured decode CUDA graphs (isolated per slot so each slot binds its own KV / logits pointers).
struct XingGraphCache {
    std::vector<cudaGraphExec_t> layer;  // [n_layers * kExpertRows]
    cudaGraphExec_t head[kExpertRows]{};
    uint64_t gen = 0;
    bool short_ctx = true;               // true when captured for pos + T <= idx_top_k (skips indexer queries)

    void clear(int device);
};

/// Per-session Layer-45 MTP trailing main-model hidden state [kExpertRows, n_embd].
struct MtpSlotState {
    float* prev_h = nullptr;
    int64_t prev_pos0 = -1;
    int keep = 0;

    int keep_row(int64_t pos) const {
        if (keep <= 0 || pos < prev_pos0 || pos >= prev_pos0 + keep) return -1;
        return (int) (pos - prev_pos0);
    }
    void reset() {
        prev_pos0 = -1;
        keep = 0;
    }
};

/// One slot's contiguous segment inside a multi-slot `run_batch` decode window (sum of n_tokens <= kExpertRows).
struct BatchSeg {
    XingSession* session = nullptr;
    XingCaches* caches = nullptr;
    MtpSlotState* mtp = nullptr;
    const int32_t* tokens = nullptr;
    int row0 = 0;
    int n_tokens = 0;
    int64_t pos0 = 0;
    int want_rows = 1;
};

/// Fixed device bytes held by XingForward outside a per-window scratch allocation.
uint64_t xing41_forward_footprint_bytes(const Geometry& g, const Pack& pack);

/// Per-window scratch + releasable prefill staging bytes needed for `tokens` rows at `context`.
uint64_t xing41_window_bytes(const Pack& pack, uint64_t context, int tokens, bool peer_share = false);

class XingForward {
public:
    XingForward(const XingModel& model, int card, std::string& err);
    ~XingForward();

    XingForward(const XingForward&) = delete;
    XingForward& operator=(const XingForward&) = delete;

    /// Card 0 (or single GPU): embeds `tokens` and runs layers [0, l_end_) for `sess`.
    bool run(XingSession& sess, const int32_t* tokens, int n_tokens, int64_t pos0, bool want_logits, std::string& err,
             int logit_rows = 1);

    /// Card 1 (split mode): prepares scratch and uploads `pos` for `n_tokens` before receiving handoff into hidden/sel_idx.
    bool prepare_split_input(int n_tokens, int64_t pos0, std::string& err);

    /// Card 1 (split mode): runs layers [l_begin_, l_end_) for `sess` from already-populated `s_.x` (and `s_.sel_idx`).
    bool run_from_hidden(XingSession& sess, const int32_t* tokens, int n_tokens, int64_t pos0, bool want_logits,
                         std::string& err, int logit_rows = 1);

    /// Multi-slot continuous batching (total_rows <= kExpertRows): card 0 (or single GPU).
    bool run_batch(const BatchSeg* segs, int n_segs, int total_rows, bool want_logits, std::string& err);

    /// Multi-slot split card 1: prepares decode scratch and uploads per-segment positions before handoff.
    bool prepare_split_batch_input(const BatchSeg* segs, int n_segs, int total_rows, std::string& err);

    /// Multi-slot split card 1: runs layers [l_begin_, l_end_), head projection, and per-slot MTP cache updates.
    bool run_batch_from_hidden(const BatchSeg* segs, int n_segs, int total_rows, bool want_logits, std::string& err);

    /// Device buffers for cross-card split handoff.
    float* hidden_dev() const { return s_.x; }
    int32_t* sel_idx_dev() const { return s_.sel_idx; }

    /// Layer-45 MTP speculative drafter (active on head card when pack carries `mtp` section).
    bool mtp_ready() const { return mtp_ready_; }
    bool draft_chain(XingSession& sess, int32_t anchor, int64_t pos, int max_steps, int32_t* out_ids, float* out_conf,
                     int& out_n, const std::function<bool(const float*, int, int)>& need, std::string& err);

    /// Releases wide prompt scratch back down to decode size.
    void release_wide_window();

    int card() const { return card_; }
    int device() const { return device_; }
    int window_cap() const { return cap_; }
    uint64_t held_bytes() const { return held_bytes_; }
    uint64_t scratch_bytes() const;
    double last_capture_ms() const { return last_capture_ms_; }

private:
    struct Scratch {
        int32_t* pos = nullptr;
        float* x = nullptr;
        float* normed = nullptr;
        float* sub_out = nullptr;
        float* ffn_out = nullptr;

        // MLA + DSA
        float* q_a = nullptr;
        float* q_resid = nullptr;
        float* q = nullptr;
        float* kv_a = nullptr;
        uint16_t* q_nope_ht_f16 = nullptr;
        float* q_lat = nullptr;
        float* o_lat = nullptr;
        float* o_ht = nullptr;
        float* o_th = nullptr;
        float* iq = nullptr;
        float* ik = nullptr;
        float* iw = nullptr;
        uint16_t* idx_q_bf16 = nullptr;
        uint16_t* idx_k_bf16 = nullptr;
        float* idx_dots = nullptr;
        int32_t* sel_idx = nullptr;

        // Dense / Shared / Routed MLP
        float* ff_g = nullptr;
        float* ff_u = nullptr;
        float* ff_h = nullptr;
        float* sh_out = nullptr;
        float* rlogits = nullptr;
        int32_t* rids = nullptr;
        float* rweights = nullptr;
    };

    void bind_session(XingSession& sess);
    bool grow_scratch(int T, std::string& err);
    void free_scratch();
    bool ensure_prefill_kvb(std::string& err);
    void free_prefill_kvb();
    bool init_host_vmm_stage(std::string& err);
    void free_host_vmm_stage();
    bool ensure_prefill_host_stage(int64_t total_len, bool need_idx, std::string& err);
    void free_prefill_host_stage();
    bool ensure_scores_buf(int rows, int stride, std::string& err);
    bool ensure_host_rows(int T, std::string& err);
    bool ensure_emb_host(int T, std::string& err);
    bool ensure_batch_logits(std::string& err);
    bool grow_mmq(int rows, std::string& err);
    const void* mmq_weight(const DevTensor& w, int K, std::string& err);

    bool embed(const int32_t* tokens, int T, float* out, std::string& err);
    bool proj(const DevTensor* w, const float* x, float* y, int T, int N, int K, std::string& err,
              bool q8_ready = false, const void* q8_override = nullptr);
    bool proj_mmq(const DevTensor& w, const float* x, float* y, int T, int N, int K, std::string& err,
                  bool xq_ready = false);
    bool init_dense_stq_decode(std::string& err);
    bool ensure_dense_stq_prompt(int chunk, std::string& err);
    bool proj_dense_stq(const DevTensor& w, const float* x, float* y, int T, int N, int K, std::string& err);
    bool run_dense_stq_mlp(const DevTensor& wg, const DevTensor& wu, const DevTensor& wd, const float* x, float* y,
                           int T, int ff_dim, int embd_dim, std::string& err);
    void free_dense_stq_prompt_scratch();
    void free_dense_stq_scratch();
    bool quantize_act(const float* x, int T, int K, int w_type, std::string& err);
    const float* f32_weight(int layer, const char* suffix, std::string& err);

    bool attention(int layer, const float* normed, int T, int64_t pos0, std::string& err);
    bool attention_batch(int layer, const float* normed, const BatchSeg* segs, int n_segs, int total_rows,
                         std::string& err);
    bool mlp(int layer, const float* normed, int T, std::string& err);
    void run_stq_gpu_group(const ExpertLayer& el, const int32_t* uniq, const core::ExpertTier::Lookup& lk,
                           const core::ExpertTier::Use* use, int nu, bool only_fetched, const float* x_fp32,
                           void* dev_plan, void* ex_scr, float* ex_rows, cudaStream_t st);
    bool shared_experts(int layer, const float* normed, int T, float* out, std::string& err,
                        const void* q8_override = nullptr);
    bool swiglu_down(const DevTensor* w_d, int T, int ff_dim, float* out, std::string& err);
    bool run_layer_range(const int32_t* tokens, int n_tokens, int64_t pos0, bool want_logits, std::string& err,
                         int logit_rows = 1);
    bool run_batch_layer_range(const BatchSeg* segs, int n_segs, int total_rows, bool want_logits, std::string& err);
    bool finish_pending_moe(std::string& err);
    void invalidate_graphs() { ++graph_gen_; }
    bool prepare_graph_scores(int T, int64_t max_pos, std::string& err);

    // Layer-45 MTP drafter helpers (implemented in forward_mtp.cpp)
    bool init_mtp(std::string& err);
    void free_mtp();
    const float* mtp_f32(const char* name, std::string& err);
    bool mtp_kv_store_slice(const float* h_prev, const int32_t* next_tokens, int n, int64_t cache_pos0,
                            std::string& err);
    bool mtp_update_cache_from(const float* hidden_rows, const int32_t* tokens, int n_tokens, int64_t pos0,
                               std::string& err);
    bool mtp_step_one(int32_t tok, int64_t cache_pos, int32_t& out_id, float& out_conf, std::string& err);

    const XingModel& model_;
    const Geometry& geo_;
    uint64_t context_ = 0;
    int card_ = 0;
    int device_ = 0;
    int l_begin_ = 0;
    int l_end_ = 0;

    // Transient per-call session binding (never stored across calls)
    XingSession* active_session_ = nullptr;
    XingCaches* active_caches_ = nullptr;
    XingGraphCache* active_graphs_ = nullptr;
    MtpSlotState* active_mtp_ = nullptr;

    cublasHandle_t cublas_ = nullptr;
    void* cublas_ws_ = nullptr;

    // Prefill-only unpacked FP16 kv_b buffers (lazily allocated for T > 8, freed in release_wide_window).
    uint16_t* w_uk_f16_ = nullptr;
    uint16_t* w_uv_f16_ = nullptr;
    uint64_t prefill_kvb_bytes_ = 0;

    // VRAM staging buffers for host NUMA VMM KV / Indexer caches (allocated only when host VMM is active on this card).
    uint8_t* kv_stage_ = nullptr;
    int32_t* kv_stage_sel_ = nullptr;
    uint8_t* idx_stage_ = nullptr;
    int idx_stage_rows_ = 0;
    uint8_t* prefill_kv_stage_ = nullptr;
    uint64_t prefill_kv_stage_bytes_ = 0;
    uint8_t* prefill_idx_stage_ = nullptr;
    uint64_t prefill_idx_stage_bytes_ = 0;

    // Fixed low-T Split-K MLA FlashDecoding workspace (~1 MiB for 128 heads).
    float* mla_split_ws_ = nullptr;
    int mla_max_splits_ = 0;

    // Quantized projection activation buffer + MMQ context
    int kqmax_ = 0;
    void* dq8_ = nullptr;
    prefill::mmq::Context* mmq_ = nullptr;
    void* mmq_xq_ = nullptr;
    int32_t* mmq_ids_ = nullptr;
    int32_t* mmq_bounds_ = nullptr;
    int mmq_cap_ = 0;
    int mmq_ids_n_ = 0;
    int mmq_xq_type_ = -1;
    int mmq_xq_k_ = 0;
    int mmq_xq_t_ = 0;
    std::vector<int64_t> mmq_tiles_;
    std::vector<const void*> mmq_src_;
    std::vector<void*> mmq_pad_;

    // Dense STQ-PAIR1 (meta.dense_stq) scratch (zero allocation when !pack.has_dense_stq)
    void* stq_dec_base_ = nullptr;
    kernels::StqDecodeScratch stq_dec_scr_{};
    void* stq_pmt_base_ = nullptr;
    kernels::StqPromptScratch stq_pmt_scr_{};
    uint64_t stq_pmt_bytes_ = 0;
    int stq_pmt_rows_ = 0;

    // Routed expert block buffers (kExpertRows wide) + batched PromptMoe prefill path
    std::unique_ptr<PromptMoe> prompt_moe_;
    void* x_q8_ = nullptr;
    void* ex_scr_ = nullptr;
    float* ex_rows_ = nullptr;
    void* plan_dev_[2] = {nullptr, nullptr};
    void* h_join_ = nullptr;
    void* d_join_ = nullptr;
    uint32_t join_seq_ = 0;

    // Pinned/host staging for router IDs and activations
    int32_t* h_ids_ = nullptr;
    float* h_x_ = nullptr;
    int h_cap_ = 0;

    // Race-free pinned host staging for per-run positions, embeddings, and MMQ bounds
    cudaEvent_t emb_done_ = nullptr;
    int32_t* h_pos_ = nullptr;
    float* h_emb_ = nullptr;
    int h_emb_cap_ = 0;
    int32_t* h_bounds_ = nullptr;
    std::vector<uint8_t> h_raw_emb_;

    // Dynamic indexer score scratch
    float* idx_scores_ = nullptr;
    size_t idx_scores_floats_ = 0;
    int idx_graph_stride_ = 0;

    // Deferred CPU/Peer MoE join state (overlaps Layer l CPU/Peer finish with Layer l+1 Attention launch)
    struct PendingMoe {
        bool active = false;
        int tl = -1;
        core::ExpertTier* tier = nullptr;
        core::PeerExperts* peer = nullptr;
        bool cpu = false;
        bool reading = false;
        core::ExpertTier::Lookup lk{};
        core::ExpertTier::Use use[kMaxSumRows]{};
        core::JoinWord jw{};
    } pend_;

    // Decode CUDA graph epoch (per-session XingGraphCache invalidates whenever gen != graph_gen_)
    bool graphs_on_ = true;
    uint64_t graph_gen_ = 1;
    double last_capture_ms_ = 0.0;

    // Lazily allocated head scratch [kExpertRows, n_vocab] for multi-slot decode_batch
    float* batch_logits_ = nullptr;

    // Shared Layer-45 MTP drafter scratch on head card (per-slot prev_h lives in XingSession::mtp_state_)
    bool mtp_ready_ = false;
    float* mtp_emb_ = nullptr;
    float* mtp_cat_ = nullptr;
    float* mtp_cur_ = nullptr;
    float* mtp_logits_ = nullptr;
    int32_t* mtp_pos_ = nullptr;
    int32_t* mtp_h_pos_ = nullptr;
    int32_t* mtp_pick_d_ = nullptr;
    float* mtp_conf_d_ = nullptr;
    int32_t* mtp_pick_h_ = nullptr;
    float* mtp_conf_h_ = nullptr;
    void* mtp_x_q8_ = nullptr;
    void* mtp_ex_scr_ = nullptr;
    float* mtp_ex_rows_ = nullptr;

    // Per-window scratch: persistent decode scratch (T <= kExpertRows) keeps CUDA graph pointers stable across prompts;
    // wide prefill scratch (T > kExpertRows) is allocated lazily and freed on release_wide_window().
    Scratch s_{};
    Scratch dec_s_{};
    Scratch prefill_s_{};
    void* dec_scratch_base_ = nullptr;
    void* scratch_base_ = nullptr;
    uint64_t scratch_bytes_ = 0;
    int cap_ = 0;
    uint64_t held_bytes_ = 0;
    bool ok_ = false;
};

}  // namespace basalt::models::xing41
