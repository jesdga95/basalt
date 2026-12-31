// src/models/xing41/session.hpp - multi-slot Xing4.1-Flash ModelSession (1 GPU, peer GPUs, or 2-GPU layer split).
#pragma once

#include "basalt/kernels/sampler.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/platform/clock.hpp"
#include "models/xing41/cache.hpp"
#include "models/xing41/forward.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::xing41 {

class XingModel;

class XingSession final : public model::ModelSession {
public:
    XingSession(XingModel& model, uint64_t context, bool fp8, std::string& err);
    ~XingSession() override;

    XingSession(const XingSession&) = delete;
    XingSession& operator=(const XingSession&) = delete;

    const XingModel& model() const { return model_; }
    XingCaches& caches(int card = 0) { return caches_[card]; }
    const XingCaches& caches(int card = 0) const { return caches_[card]; }
    XingGraphCache& graphs(int card = 0) { return graphs_[card]; }
    MtpSlotState& mtp_state() { return mtp_state_; }
    int device(int card = 0) const { return card_dev_[card]; }
    cudaStream_t stream(int card = 0) const;
    float* logits() { return logits_; }
    const float* logits() const { return logits_; }
    float* row_logits() { return row_logits_; }
    bool ensure_row_logits(std::string& err);
    int last_logit_rows() const { return last_logit_rows_; }
    void set_last_logit_rows(int rows) { last_logit_rows_ = rows; }
    int n_vocab() const { return n_vocab_; }
    uint64_t context() const { return context_; }

    XingForward* forward(int card, std::string& err);

    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result decode_batch(model::ModelSession* const* sessions, const model::DecodeRequest* reqs, int n) override;
    int batch_rows() const override { return kExpertRows; }
    bool slot_logit_bias() const override { return true; }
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
    size_t running_bytes() const override;
    model::Result running_state(int64_t pos, bool save, core::RunningState& state) override;
    model::Result running_restored(int64_t pos, const uint8_t* head) override;
    size_t cells_bytes(int64_t positions) const override;
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    void end_prompt() override;
    void between_requests() override;
    void end_serving() override;

    model::Result kv_back(int64_t positions) override;
    void kv_trim(int64_t positions) override;
    int kv_fits_after(int64_t positions, const ModelSession& freed) override;
    std::string kv_pool_line() const override;
    std::vector<CardKv> kv_by_card() const override;
    uint64_t kv_room_wanted(int64_t positions) override;
    void kv_room_take() override;

    ExpertCounts expert_counts() const override;
    std::vector<CardExperts> experts_by_card() const override;
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    std::string info_words() const override;

private:
    void save_profile(const char* why);
    int window_cap(int want_tokens);
    int window_cap_card(int card, int want_tokens);
    model::Result ensure_kv_backed(int64_t positions);
    model::Result launch_sample(const model::DecodeRequest& r, int rows);
    model::Result finish_sample(const model::DecodeRequest& r, int rows);
    bool run_piece(const int32_t* tokens, int piece, int64_t pos0, bool want_logits, std::string& err,
                   int logit_rows = 1);

    XingModel& model_;
    int cards_ = 1;
    int head_card_ = 0;
    int card_dev_[2] = {0, 0};
    XingCaches caches_[2];
    XingGraphCache graphs_[2];
    MtpSlotState mtp_state_;
    uint64_t context_ = 0;
    int n_vocab_ = 0;
    float* logits_ = nullptr;
    float* row_logits_ = nullptr;
    int last_logit_rows_ = 0;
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
