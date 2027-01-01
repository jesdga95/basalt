// src/models/glm5next/session.hpp - one glm5-next conversation's state: the three caches, a CUDA stream and the
// logits buffer, plus the per-batch forward scratch owned and sized here.
//
// The session does not yet run the forward pass (§5.2 fills decode_window/prefill_chunk in); this layer sizes and
// owns everything the forward needs so plan() can hand a ready session to the engine.
#pragma once

#include "basalt/model/adapter.hpp"
#include "models/glm5next/cache_buf.hpp"

#include <cuda_runtime.h>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::glm5next {

class GlmModel;
class GlmForward;

/// One conversation's state and the forward-pass scratch: the three caches plus a CUDA stream and the logits buffer.
/// The per-batch DSA/attention scratch is sized and owned by the forward pass this session builds on first use.
class GlmSession final : public model::ModelSession {
public:
    GlmSession(GlmModel& model, const CacheDims& dims, uint64_t context, int n_seq, std::string& err);
    ~GlmSession() override;

    GlmSession(const GlmSession&) = delete;
    GlmSession& operator=(const GlmSession&) = delete;

    const GlmModel& model() const { return model_; }
    GlmCaches& caches() { return caches_; }
    int device() const { return device_; }
    cudaStream_t stream() const { return stream_; }
    /// Device logits buffer (n_vocab floats), filled by the forward pass.
    float* logits() { return logits_; }
    const float* logits() const { return logits_; }
    int n_vocab() const { return n_vocab_; }
    uint64_t context() const { return context_; }
    int n_seq() const { return n_seq_; }
    /// The forward pass, built on first use. A pack it cannot run (quantized dense weights, a geometry the kernels
    /// refuse) says so here, once, so loading such a pack still works: the refusal is at the request, not the load.
    GlmForward* forward(std::string& err);
    /// A window of new tokens, greedy: the last row's logits and its argmax, or one pick per row when the engine asks
    /// for them - which is how it checks the rows of a drafted window.
    model::Result decode_window(const model::DecodeRequest& r) override;
    /// One row of the last window's head logits, for the ppl gate (decode_loop.hpp).
    model::Result copy_logits(int row, float* out) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    /// A chunk of a prompt. A read longer than the free device memory carries is run as several windows, the caches
    /// holding everything the next one needs; `rows_after` and `more` therefore ask for nothing here.
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    /// The request's per-token biases, added to the logits before the pick. The engine calls this on every request,
    /// with null when the request carries none, so the inherited refusal would stop every chat at its first token.
    model::Result set_logit_bias(const float* bias) override;
    /// Row `row` of the last window drawn again under optional packed bitmask `allow_mask` (`(n_vocab + 31) / 32` words;
    /// bit 0 bans) and optional per-token `bias` (`n_vocab` floats), put through the sampler the window itself ran.
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    /// Two rows when the pack's next-n block runs as a drafter: the token the model already picked beside the one the
    /// drafter guessed after it.
    int max_window() const override;
    /// The guess. The block runs here, on the hidden and the indexer's cells the last pass left behind; `draft_end`
    /// only hands the token and its chance back.
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;
    /// The prompt is read: its wide window goes back, and the expert tier opens again the card copies a prompt's window
    /// made it give up, so the turn's tokens find the card as full as the start planned it.
    void end_prompt() override;
    /// What the expert tier has served since the session opened: the serve reporting layer's source for the stats
    /// line's expert split and for the `DONE` line a client counts decode experts from (`tools/ppl_gate.py`). The
    /// inherited answer is zeros, which reads as a request that touched no experts.
    ExpertCounts expert_counts() const override;
    /// The experts each card holds now, for the console `stats` command's per-card lines: the main tier's arenas, the
    /// drafter's tier left out as it is in `expert_counts`.
    std::vector<CardExperts> experts_by_card() const override;
    /// Where each routed expert lives now, for that command's expert-map line.
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    /// The INFO line's words: the expert tiers' sizes, the cache format and the experts only the file holds. The
    /// drafter's tier counts here, unlike in `expert_counts`: a draft reads its experts from the file too.
    std::string info_words() const override;
    /// A conversation's state that is not indexed by position - the KDA recurrent state and conv windows, the indexer's
    /// pending window - for checkpoints and parked conversations; the positional part (latents, pooled keys) goes
    /// through the cells below.
    size_t running_bytes() const override;
    model::Result running_state(int64_t pos, bool save, core::RunningState& s) override;
    model::Result running_restored(int64_t pos, const uint8_t* head) override;
    size_t cells_bytes(int64_t positions) const override;
    bool copies_cells() const override { return true; }
    bool can_copy_cells_from(const model::ModelSession& from, int64_t positions) const override;
    model::Result copy_cells_from(model::ModelSession& from, int64_t positions) override;
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    int64_t disk_row_cells() const override;
    /// A read of a few thousand tokens streams every expert over the bus, as on deepseek41, so a conversation that long
    /// is worth keeping on disk.
    int64_t disk_min_tokens() const override { return 2048; }
    uint64_t adapter_id(const std::string& name, bool& known) const override;
    bool adapter_decode_only(uint64_t id) const override;
    void set_adapter(uint64_t id) override;
    int active_adapter() const { return adapter_; }

private:
    /// How many tokens a window can carry in the device memory free right now: the plan's chunk for that much memory,
    /// which is itself clamped to the context and to the plan's ceiling. `INT_MAX` when the free-memory query itself
    /// fails, which refuses nothing.
    int window_cap();
    /// Refused when a window of `n_tokens` cannot fit in the device memory free right now, with what would fit in the
    /// message. Ok otherwise, including when the free-memory query itself fails.
    model::Result check_fits(int n_tokens);
    /// A prompt of `total` tokens opens the prompt path's expert ring, the room for it and its chunk lent from the tier.
    void open_ring(GlmForward* f, int total);
    static constexpr int kRingTokens = 1024;   ///< the shortest prompt that reads its experts through the ring

    GlmModel& model_;
    int device_;
    cudaStream_t stream_;
    CacheDims dims_;
    GlmCaches caches_;
    uint64_t context_ = 0;
    int64_t cells_valid_ = 0;
    int n_seq_ = 0;
    int n_vocab_ = 0;
    float* logits_ = nullptr;
    float* lp_ = nullptr;   ///< device: row_logprobs' rows and scratch for kExpertRows, made with the session
    int32_t* pick_ = nullptr;     ///< device: kExpertRows tokens, the sampler chain's picks or row_logprobs'
    float* d_bias_ = nullptr;     ///< device: the request's [n_vocab] bias, added by the sampler
    float* d_resample_bias_ = nullptr;  ///< device: optional per-row [n_vocab] bias override for resample_row
    uint32_t* d_mask_ = nullptr;  ///< device: a grammar's packed allow bitmask, for one row drawn again
    std::vector<float> host_bias_;  ///< the same bias for the greedy argmax, which never enters a kernel
    bool bias_on_ = false;
    uint64_t draws_ = 0;          ///< absolute draw index, which Philox counts from
    kernels::SamplerParams sampling_{};   ///< what the last window sampled with, which a re-draw repeats
    std::unique_ptr<GlmForward> forward_;
    std::string fwd_err_;   ///< why the forward pass cannot run here, once it has said so
    int32_t draft_id_ = -1;   ///< the block's guess, between draft_begin and draft_end
    float draft_conf_ = 0.f;  ///< ... and its probability under the drafter's head
    bool draft_ready_ = false;
    bool lent_ = false;       ///< a window made the expert tier give up card copies, which end_prompt takes back
    int adapter_ = -1;        ///< active adapter index in model_.adapters() (-1: base model)
};

/// Factory mirroring ds41's `make_session_impl`: builds one ready session, or null with `err` set.
std::unique_ptr<model::ModelSession> make_session_impl(GlmModel& model, const CacheDims& dims,
                                                       uint64_t context, int n_seq, std::string& err);

}  // namespace basalt::models::glm5next
