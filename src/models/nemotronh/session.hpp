// src/models/nemotronh/session.hpp - one nemotronh conversation: the Mamba-2 states and conv histories, the attention
// layers' fp16 KV cache, the window scratch, and the forward pass a request runs through.
//
// A window is at most kMaxWindow tokens: the decode products (native_mmvq) take that many columns. A prompt is read in
// chunks of up to kPromptChunk tokens through the MMQ products, its experts grouped by expert (prompt_moe.hpp), and its
// last tokens, or the whole prompt where the pack's formats have no MMQ product, in windows of kMaxWindow. The Mamba-2 state and the conv history only move forward, so a read at position 0 starts them
// over: the engine keeps one session across conversations. The session keeps no checkpoints of them.
#pragma once

#include "basalt/kernels/sampler.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/nemotronh/pack.hpp"
#include "models/nemotronh/prompt_moe.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::nemotronh {

class NemotronModel;
struct DevTensor;

/// The widest window the pass runs, and the widest prompt chunk.
constexpr int kMaxWindow = 8;
constexpr int kPromptChunk = 512;
/// The fewest tokens a prompt chunk takes: below it the chunk's staging of nearly every expert costs more than windows.
constexpr int kPromptMin = 64;

/// One conversation's caches: every Mamba-2 layer's state and conv history, the attention layers' KV at `context` cells.
uint64_t state_bytes(const Geometry& g, uint64_t context);
/// The pass's scratch for a window of `T` tokens.
uint64_t window_scratch_bytes(const Geometry& g, int T);

class NemotronSession final : public model::ModelSession {
public:
    NemotronSession(NemotronModel& model, std::string& err);
    ~NemotronSession() override;
    NemotronSession(const NemotronSession&) = delete;
    NemotronSession& operator=(const NemotronSession&) = delete;

    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    void end_prompt() override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;

private:
    struct Scratch;
    /// The model over `T` tokens at positions pos .. pos + T - 1; the last `logit_rows` rows' logits land in `rows_`.
    bool run(const int32_t* tokens, int T, int64_t pos, int logit_rows, std::string& err);
    /// The model over a prompt chunk of `T` <= kPromptChunk tokens; the last row's logits land in `rows_`.
    bool run_prompt(const int32_t* tokens, int T, int64_t pos, std::string& err);
    /// The layers and the head of a pass whose embeddings are in cur_->x.
    bool layers(int T, int64_t pos, int logit_rows, std::string& err);
    bool alloc_scratch(Scratch& s, int T, std::string& err);
    bool open_prompt_path(std::string& err);
    /// y[T][N] = x[T][K] . w through the MMQ products (a prompt chunk).
    bool wide_proj(const DevTensor* w, const float* x, float* y, int T, int N, int K, std::string& err);
    const void* mmq_weight(const DevTensor& w, int K, std::string& err);
    bool moe_wide(int layer, const float* normed, float* out, int T, std::string& err);
    bool embed(const int32_t* tokens, int T, float* out, std::string& err);
    /// y[T][N] = x[T][K] . w, `w` the pack tensor [K] x N (GGUF order), packed; `q8_ready`: x is already in dq8_.
    bool proj(const DevTensor* w, const float* x, float* y, int T, int N, int K, std::string& err, bool q8_ready = false);
    bool mamba(int layer, int mi, const float* normed, float* out, int T, std::string& err);
    bool attention(int layer, int ai, const float* normed, float* out, int T, int64_t pos, std::string& err);
    bool mlp(int layer, const float* normed, float* out, int T, std::string& err);
    bool moe(int layer, const float* normed, float* out, int T, std::string& err);
    void reset_states();
    /// The CPU's share of the last decode MoE layer, left running while the host queued what follows: waited for, its
    /// word raised, its misses promoted.
    void finish_pending();
    const DevTensor* need(int layer, const char* suffix, std::string& err) const;

    NemotronModel& model_;
    const Geometry& g_;
    cudaStream_t stream_ = nullptr;
    // caches
    float* ssm_state_ = nullptr;     // [n_mamba][H][P][N]
    float* conv_hist_ = nullptr;     // [n_mamba][K-1][conv_dim]
    uint16_t* kv_k_ = nullptr;       // [n_attn][context][n_kv][hd] fp16
    uint16_t* kv_v_ = nullptr;
    uint64_t context_ = 0;
    std::vector<int> mamba_index_, attn_index_;   // per layer: its index among its kind, -1 otherwise
    // scratch
    std::unique_ptr<Scratch> s_;
    Scratch* cur_ = nullptr;         // the pass's buffers: s_, or the prompt chunk's
    bool wide_ = false;              // the pass is a prompt chunk: its products are MMQ
    // the prompt path (open when the pack's formats have MMQ products)
    std::unique_ptr<Scratch> ws_;
    std::unique_ptr<PromptMoe> pmoe_;
    std::unique_ptr<prefill::mmq::Context> mmq_;
    void* wxq_ = nullptr;            // a chunk's activations quantized for MMQ
    int32_t* wbounds_ = nullptr;     // {0, T}
    int32_t* wids_ = nullptr;        // the identity row map
    int32_t* h_wids_ = nullptr;      // pinned: a chunk's router picks
    int32_t wbounds_host_[2] = {0, 0};
    std::vector<int64_t> mmq_tiles_;
    std::vector<const void*> mmq_src_;
    std::vector<void*> mmq_pad_;
    void* dq8_ = nullptr;            // one q8_1 row per token, for the widest product input
    void* x_q8_ = nullptr;           // the experts' q8_1 activations
    void* ex_scr_ = nullptr;         // native_expert_grouped's scratch
    float* ex_rows_ = nullptr;       // the rows the card's experts write, [kMaxSumRows][width]
    void* plan_dev_[2] = {nullptr, nullptr};
    int32_t* h_ids_ = nullptr;       // pinned: the router's picks of a window
    float* h_x_ = nullptr;           // pinned: the experts' activations of a window
    void* h_join_ = nullptr;         // mapped: the word the sum waits on while the pool writes its rows
    void* d_join_ = nullptr;
    cudaEvent_t ids_ready_ = nullptr;   // a decode MoE layer's picks and latent rows are on the host
    struct PendingCpu {
        bool on = false;
        int layer = -1;
        core::ExpertTier::Lookup lk;
        core::JoinWord jw;
    };
    std::unique_ptr<PendingCpu> pend_;
    uint32_t join_seq_ = 0;
    // logits and sampling
    int n_vocab_ = 0;
    float* rows_ = nullptr;          // [kMaxWindow][n_vocab]: the last window's rows of logits
    int logit_rows_ = 0;
    int32_t* pick_ = nullptr;
    float* d_bias_ = nullptr;
    float* d_resample_bias_ = nullptr;
    uint32_t* d_mask_ = nullptr;
    float* lp_ = nullptr;            // row_logprobs' scratch, then its rows (allocated at the first request for them)
    int32_t* lp_pick_ = nullptr;
    std::vector<float> host_bias_;
    bool bias_on_ = false;
    uint64_t draws_ = 0;
    kernels::SamplerParams sampling_{};
    bool ran_ = false;
};

std::unique_ptr<model::ModelSession> make_session(NemotronModel& model, std::string& err);

}  // namespace basalt::models::nemotronh
