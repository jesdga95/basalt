// src/models/xing41/session.hpp - single-slot Xing4.1-Flash ModelSession.
#pragma once

#include "basalt/kernels/sampler.hpp"
#include "basalt/model/adapter.hpp"
#include "models/xing41/cache.hpp"

#include <cuda_runtime.h>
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
    XingCaches& caches() { return caches_; }
    int device() const { return device_; }
    cudaStream_t stream() const { return stream_; }
    float* logits() { return logits_; }
    const float* logits() const { return logits_; }
    int n_vocab() const { return n_vocab_; }
    uint64_t context() const { return context_; }

    XingForward* forward(std::string& err);

    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    int max_window() const override { return 1; }
    void end_prompt() override;

    ExpertCounts expert_counts() const override;
    std::vector<CardExperts> experts_by_card() const override;
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    std::string info_words() const override;

private:
    int window_cap();

    XingModel& model_;
    int device_ = 0;
    cudaStream_t stream_ = nullptr;
    XingCaches caches_;
    uint64_t context_ = 0;
    int n_vocab_ = 0;
    float* logits_ = nullptr;
    int32_t* pick_ = nullptr;
    float* d_bias_ = nullptr;
    float* d_resample_bias_ = nullptr;
    uint32_t* d_mask_ = nullptr;
    int32_t* d_history_ = nullptr;
    int d_history_cap_ = 0;
    int last_history_len_ = 0;
    std::vector<float> host_bias_;
    bool bias_on_ = false;
    uint64_t draws_ = 0;
    kernels::SamplerParams sampling_{};
    std::unique_ptr<XingForward> forward_;
    std::string fwd_err_;
    bool lent_ = false;
};

std::unique_ptr<model::ModelSession> make_session_impl(XingModel& model, uint64_t context, bool fp8, std::string& err);

}  // namespace basalt::models::xing41
