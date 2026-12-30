// src/models/xing41/session.hpp - single-slot Xing4.1-Flash ModelSession (1 GPU, peer GPUs, or 2-GPU layer split).
#pragma once

#include "basalt/kernels/sampler.hpp"
#include "basalt/model/adapter.hpp"
#include "models/xing41/cache.hpp"

#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::xing41 {

class XingModel;
class XingForward;

class XingSession final : public model::ModelSession {
public:
    XingSession(XingModel& model, uint64_t context, bool fp8, std::string& err);
    ~XingSession() override;

    XingSession(const XingSession&) = delete;
    XingSession& operator=(const XingSession&) = delete;

    const XingModel& model() const { return model_; }
    XingCaches& caches(int card = 0) { return caches_[card]; }
    int device(int card = 0) const { return card_dev_[card]; }
    cudaStream_t stream(int card = 0) const { return stream_[card]; }
    float* logits() { return logits_; }
    const float* logits() const { return logits_; }
    int n_vocab() const { return n_vocab_; }
    uint64_t context() const { return context_; }

    XingForward* forward(int card, std::string& err);

    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    int max_window() const override;
    int max_lookup_window() const override;
    bool copy_drafts() const override { return true; }
    double window_capture_ms() const override;
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;
    void end_prompt() override;
    void between_requests() override;
    void end_serving() override;

    ExpertCounts expert_counts() const override;
    std::vector<CardExperts> experts_by_card() const override;
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    std::string info_words() const override;

private:
    void save_profile(const char* why);
    int window_cap(int want_tokens);
    int window_cap_card(int card, int want_tokens);
    bool ensure_handoff_host(int tokens, std::string& err);
    bool run_piece(const int32_t* tokens, int piece, int64_t pos0, bool want_logits, std::string& err,
                   int logit_rows = 1);

    XingModel& model_;
    int cards_ = 1;
    int head_card_ = 0;
    int card_dev_[2] = {0, 0};
    cudaStream_t stream_[2] = {nullptr, nullptr};
    XingCaches caches_[2];
    uint64_t context_ = 0;
    int n_vocab_ = 0;
    float* logits_ = nullptr;
    int32_t* pick_ = nullptr;
    int32_t* h_pick_ = nullptr;
    float* d_bias_ = nullptr;
    float* d_resample_bias_ = nullptr;
    uint32_t* d_mask_ = nullptr;
    int32_t* d_history_ = nullptr;
    int d_history_cap_ = 0;
    int last_history_len_ = 0;
    bool bias_on_ = false;
    uint64_t draws_ = 0;
    kernels::SamplerParams sampling_{};
    std::unique_ptr<XingForward> forward_[2];
    std::string fwd_err_;
    bool lent_[2] = {false, false};

    // Cross-card activation + optional IndexShare handoff (split mode only)
    cudaEvent_t handoff_ev_ = nullptr;
    cudaEvent_t handoff_read_ev_ = nullptr;
    bool handoff_read_armed_ = false;
    float* h_handoff_x_ = nullptr;
    int32_t* h_handoff_sel_ = nullptr;
    int handoff_cap_ = 0;

    std::chrono::steady_clock::time_point profile_saved_at_ = std::chrono::steady_clock::now();
    int64_t saved_lookups_ = 0;

    // Layer-45 MTP draft request (armed by draft_begin, executed lazily with policy `need` in draft_end)
    int32_t draft_anchor_ = 0;
    int64_t draft_pos_ = -1;
    int draft_want_ = 0;
    bool draft_armed_ = false;
};

std::unique_ptr<model::ModelSession> make_session_impl(XingModel& model, uint64_t context, bool fp8, std::string& err);

}  // namespace basalt::models::xing41
