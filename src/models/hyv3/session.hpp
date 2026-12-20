// src/models/hyv3/session.hpp - one hyv3 conversation: the attention layers' fp16 KV cache, the window scratch, and the forward
// pass a request runs through.
//
// A window is at most kMaxWindow tokens: the decode products (native_mmvq) take that many columns. A prompt is read in windows
// of that size too.
#pragma once

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/core/expert_tier.hpp"
#include "models/hyv3/pack.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::hyv3 {

class Hyv3Model;
struct DevTensor;

/// The widest window the pass runs.
constexpr int kMaxWindow = 8;

/// One conversation's caches: the KV of every layer at `context` cells.
uint64_t state_bytes(const Geometry& g, uint64_t context);
/// The pass's scratch for a window of `T` tokens.
uint64_t window_scratch_bytes(const Geometry& g, int T);

class Hyv3Session final : public model::ModelSession {
public:
    Hyv3Session(Hyv3Model& model, std::string& err);
    ~Hyv3Session() override;
    Hyv3Session(const Hyv3Session&) = delete;
    Hyv3Session& operator=(const Hyv3Session&) = delete;

    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    void end_prompt() override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    int max_window() const override { return 1; }

private:
    struct Scratch;
    /// The model over `T` tokens at positions pos .. pos + T - 1; the last `logit_rows` rows' logits land in `rows_`.
    bool run(const int32_t* tokens, int T, int64_t pos, int logit_rows, std::string& err);
    /// The layers and the head of a pass whose embeddings are in s_->x.
    bool layers(int T, int64_t pos, int logit_rows, std::string& err);
    bool alloc_scratch(Scratch& s, int T, std::string& err);
    bool embed(const int32_t* tokens, int T, float* out, std::string& err);
    /// y[T][N] = x[T][K] . w, `w` the pack tensor [K] x N (GGUF order), packed; `q8_ready`: x is already in dq8_.
    bool proj(const DevTensor* w, const float* x, float* y, int T, int N, int K, std::string& err, bool q8_ready = false);
    bool attention(int layer, const float* normed, float* out, int T, int64_t pos, std::string& err);
    /// A gated MLP of the layer (the dense layer's, or the shared expert's): out = down(silu(gate x) * up x).
    bool swiglu_mlp(const DevTensor* gate, const DevTensor* up, const DevTensor* down, int ff, const float* normed, float* out, int T,
                    std::string& err);
    bool moe(int layer, const float* normed, float* out, int T, std::string& err);
    /// The CPU's share of the last decode MoE layer, left running while the host queued what follows: waited for, its
    /// word raised, its misses promoted.
    void finish_pending();
    const DevTensor* need(int layer, const char* suffix, std::string& err) const;

    Hyv3Model& model_;
    const Geometry& g_;
    cudaStream_t stream_ = nullptr;
    // caches
    uint16_t* kv_k_ = nullptr;       // [layer][context][n_kv][hd] fp16
    uint16_t* kv_v_ = nullptr;
    uint64_t context_ = 0;
    int32_t* d_pos_ = nullptr;       // [kMaxWindow][3]: a window's positions, one per rotary axis
    kernels::RopeSpec rope_;
    // scratch
    std::unique_ptr<Scratch> s_;
    void* dq8_ = nullptr;            // one q8_1 row per token, for the widest product input
    void* x_q8_ = nullptr;           // the experts' q8_1 activations
    void* ex_scr_ = nullptr;         // native_expert_grouped's scratch
    float* ex_rows_ = nullptr;       // the rows the card's experts write, [kMaxSumRows][width]
    void* plan_dev_[2] = {nullptr, nullptr};
    int32_t* h_ids_ = nullptr;       // pinned: the router's picks of a window
    float* h_x_ = nullptr;           // pinned: the experts' activations of a window
    void* h_join_ = nullptr;         // mapped: the word the sum waits on while the pool writes its rows
    void* d_join_ = nullptr;
    cudaEvent_t ids_ready_ = nullptr;   // a decode MoE layer's picks and rows are on the host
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

std::unique_ptr<model::ModelSession> make_session(Hyv3Model& model, std::string& err);

}  // namespace basalt::models::hyv3
