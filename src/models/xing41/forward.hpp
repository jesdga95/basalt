// src/models/xing41/forward.hpp - Xing4.1-Flash single-stream forward pass (MLA + DSA + IndexShare + Dense/MoE).
#pragma once

#include "models/xing41/pack.hpp"

#include <cublas_v2.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::prefill::mmq {
class Context;
}

namespace basalt::models::xing41 {

class PromptMoe;
class XingModel;
class XingSession;
struct DevTensor;

inline constexpr int kMaxPrefillChunk = 8192;
inline constexpr int kShortPrefillChunk = 256;
inline constexpr int kAttStripe = 256;
inline constexpr int kIdxScoreRows = 16;
inline constexpr int kIdxKeyTile = 512;
inline constexpr int kIdxTcRows = 32;
inline constexpr int kMmvqCols = 8;

/// Fixed device bytes held by XingForward outside a per-window scratch allocation.
uint64_t xing41_forward_footprint_bytes(const Geometry& g, const Pack& pack);

/// Per-window scratch + releasable prefill staging bytes needed for `tokens` rows at `context`.
uint64_t xing41_window_bytes(const Pack& pack, uint64_t context, int tokens, bool peer_share = false);

class XingForward {
public:
    XingForward(XingSession& session, int card, std::string& err);
    ~XingForward();

    XingForward(const XingForward&) = delete;
    XingForward& operator=(const XingForward&) = delete;

    /// Card 0 (or single GPU): embeds `tokens` and runs layers [0, l_end_). Computes logits if head card & want_logits.
    bool run(const int32_t* tokens, int n_tokens, int64_t pos0, bool want_logits, std::string& err);

    /// Card 1 (split mode): prepares scratch and uploads `pos` for `n_tokens` before receiving handoff into hidden/sel_idx.
    bool prepare_split_input(int n_tokens, int64_t pos0, std::string& err);

    /// Card 1 (split mode): runs layers [l_begin_, l_end_) from already-populated `s_.x` (and `s_.sel_idx` if needed).
    bool run_from_hidden(int n_tokens, int64_t pos0, bool want_logits, std::string& err);

    /// Device buffers for cross-card split handoff.
    float* hidden_dev() const { return s_.x; }
    int32_t* sel_idx_dev() const { return s_.sel_idx; }

    /// Copies the last row's logits [n_vocab] from session.logits() to host `out`.
    bool copy_logits(float* out, std::string& err);

    /// Releases wide prompt scratch back down to decode size.
    void release_wide_window();

    int card() const { return card_; }
    int device() const { return device_; }
    int window_cap() const { return cap_; }
    uint64_t held_bytes() const { return held_bytes_; }
    uint64_t scratch_bytes() const;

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

    bool grow_scratch(int T, std::string& err);
    void free_scratch();
    bool ensure_prefill_kvb(std::string& err);
    void free_prefill_kvb();
    bool ensure_scores_buf(int rows, int stride, std::string& err);
    bool ensure_host_rows(int T, std::string& err);
    bool ensure_emb_host(int T, std::string& err);
    bool grow_mmq(int rows, std::string& err);
    const void* mmq_weight(const DevTensor& w, int K, std::string& err);

    bool embed(const int32_t* tokens, int T, float* out, std::string& err);
    bool proj(const DevTensor* w, const float* x, float* y, int T, int N, int K, std::string& err,
              bool q8_ready = false, const void* q8_override = nullptr);
    bool proj_mmq(const DevTensor& w, const float* x, float* y, int T, int N, int K, std::string& err,
                  bool xq_ready = false);
    bool quantize_act(const float* x, int T, int K, int w_type, std::string& err);
    const float* f32_weight(int layer, const char* suffix, std::string& err);

    bool attention(int layer, const float* normed, int T, int64_t pos0, std::string& err);
    bool mlp(int layer, const float* normed, int T, std::string& err);
    bool shared_experts(int layer, const float* normed, int T, float* out, std::string& err,
                        const void* q8_override = nullptr);
    bool swiglu_down(const DevTensor* w_d, int T, int ff_dim, float* out, std::string& err);
    bool run_layer_range(int n_tokens, int64_t pos0, bool want_logits, std::string& err);

    XingSession& session_;
    const XingModel& model_;
    const Geometry& geo_;
    int card_ = 0;
    int device_ = 0;
    int l_begin_ = 0;
    int l_end_ = 0;

    cublasHandle_t cublas_ = nullptr;
    void* cublas_ws_ = nullptr;

    // Prefill-only unpacked FP16 kv_b buffers (lazily allocated for T > 8, freed in release_wide_window).
    uint16_t* w_uk_f16_ = nullptr;
    uint16_t* w_uv_f16_ = nullptr;
    uint64_t prefill_kvb_bytes_ = 0;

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

    // Per-window scratch
    Scratch s_{};
    void* scratch_base_ = nullptr;
    uint64_t scratch_bytes_ = 0;
    int cap_ = 0;
    uint64_t held_bytes_ = 0;
    bool ok_ = false;
};

}  // namespace basalt::models::xing41
