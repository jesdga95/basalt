// src/models/dory2/session.hpp - one conversation of a Dory2Model.
//
// The GDP recurrence cannot be rewound: a read or a window starts at position 0 (a new conversation) or exactly where the
// running state stands, and any other start is an error. The engine moves the state back through checkpoints
// (running_state / running_restored); the K and V cells below it stay valid.
#pragma once

#include "models/dory2/model.hpp"

#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/batch_driver.hpp"

#include <limits>
#include <cuda_runtime.h>

#include <optional>
#include <string>

namespace basalt::models::dory2 {

/// Floats of the row_logprobs buffer for a window: the kernel's scratch, the kWindowRows rows, then their picks.
inline size_t logprobs_floats(int n_vocab) {
    return kernels::row_logprobs_scratch_floats(kWindowRows, n_vocab) + (size_t) kWindowRows * (kernels::kLogprobStride + 1);
}

class Dory2Session final : public model::BatchSession {
public:
    Dory2Session(Dory2Model& m, int index) : m_(m), cache_(m.cache(index)), stream_(m.stream()) {}
    ~Dory2Session() override;
    /// Allocates the output buffers (SessionBytes::output).
    model::Result open();

    /// The running state is unknown until a checkpoint is restored or a new conversation starts.
    void drop_state() { state_pos_ = -1, win_rows_ = 0, have_logits_ = false; }
    /// 1..kWindowRows rows. One row runs as a plain pass; more keep their GDP products until decode_kept or the next
    /// position settles the window.
    model::Result decode_window(const model::DecodeRequest& r) override;
    /// Commits the first kept rows of each session's pending window; the rest are dropped.
    model::Result decode_kept(model::ModelSession* const* sessions, const int* kept, int n) override;
    int batch_rows() const override { return m_.sessions() > 1 && m_.context() >= kMaxRows ? kBatchRows : 0; }
    /// Several chats at once run one row each: a further row costs about as much as another chat's.
    int round_rows(int slots) const override { return slots > 1 ? slots : kWindowRows; }
    int max_lookup_window() const override;
    bool copy_drafts() const override { return true; }
    /// The drafts a window may start: the drafter's count, plus the window's own row.
    int max_window() const override { return 1 + m_.loop_draft(); }
    /// Starts up to `n` drafts after `anchor` (the token at `pos`): the 1-loop chain on the main cache, one pass each.
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    /// The drafts draft_begin started, each one's chance; `need` (when set) decides how many are kept.
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;
    /// Test: every draft is the pick plus `skew`, so the full model rejects it.
    void diag_wrong_drafts(int skew) { draft_skew_ = skew; }
    /// In passes of at most kMaxRows rows, without a head; `stop` and `progress` at each pass's end.
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    /// Beside running chats a prompt goes in chunks of whole passes on the serving thread, a round of their windows between
    /// two of them (the passes share one scratch, so never beside a window); one under 2,048 tokens goes in one part, since
    /// many short prompts at once lose more to the rounds between them than a chat gains. Alone it reads in longer chunks.
    int prefill_window_rows() const override { return m_.sessions() > 1 ? kMaxRows : 0; }
    int prefill_alone_rows() const override { return m_.sessions() > 1 ? 8 * kMaxRows : 0; }
    int prefill_beside_rows() const override { return std::numeric_limits<int>::max(); }
    int64_t prefill_between_min_rows() const override { return 8 * kMaxRows; }
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    model::Result copy_logits(int row, float* out) override;
    /// Rows row0..row0+n of the last window: picks[t]'s log probability and the row's `top` likeliest tokens, kLogprobStride
    /// floats a row to the host `out` (basalt/kernels/logprobs.hpp).
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;

    /// The loops and the state's format: a conversation saved under others is not this model's.
    bool disk_identity_extra(std::string& out) const override;
    size_t running_bytes() const override;
    model::Result running_state(int64_t pos, bool save, core::RunningState& s) override;
    model::Result running_restored(int64_t pos, const uint8_t* head) override;
    size_t cells_bytes(int64_t positions) const override;
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;

protected:
    const char* batch_name() const override { return "dory2"; }
    int64_t batch_context() const override { return m_.context(); }
    model::BatchShared& batch_shared() override { return m_.batch(); }
    cudaStream_t batch_stream() const override { return stream_; }
    bool batch_reserve(const model::DecodeRequest& r, std::string& err) override;
    bool batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) override;
    bool batch_forward(const model::BatchView& v, std::string& err) override;
    void batch_take(const model::BatchView& v, int i) override;
    const int32_t* batch_draw(const model::BatchView& v, int i, std::string& err) override;
    bool batch_draw_together(const model::BatchView& v) override;
    bool batch_draw_all(const model::BatchView& v, const int32_t** picks, std::string& err) override;
    bool batch_end(std::optional<cudaError_t> synced) override;

private:
    /// Empty when `n` rows may run at `pos`.
    std::string refuse(int64_t pos, int n) const;
    /// The picks of `rows` rows of logits_ from `row` on by `sp`, with the window's history, into `out` (host).
    model::Result draw(const kernels::SamplerParams& sp, int row, int rows, int32_t* out);
    /// draw, queued: the picks are in `out` after the stream's sync.
    model::Result start_draw(const kernels::SamplerParams& sp, int row, int rows, int32_t* out);
    /// The request's sampler settings and token history, for its draws and resample_row.
    model::Result take_sampling(const model::DecodeRequest& r);
    /// Commits the pending window up to `pos` (1..its rows past its start); a start or its own end drops it.
    model::Result settle(int64_t pos);
    /// Pass `j` of the chain: the 1-loop model on the main cache's cells and the chain's copy of the state, at draft_pos_ + j.
    model::Result chain_pass(int j);

    Dory2Model& m_;
    Cache& cache_;
    cudaStream_t stream_ = nullptr;   ///< the model's
    float* logits_ = nullptr;       ///< [kWindowRows][n_vocab], the last window's
    float* lp_ = nullptr;           ///< row_logprobs' scratch, then its rows ([kWindowRows][kLogprobStride]) and picks
    float* bias_ = nullptr;         ///< [n_vocab], set_logit_bias's
    float* row_bias_ = nullptr;     ///< [n_vocab], resample_row's
    uint32_t* mask_ = nullptr;      ///< [(n_vocab + 31) / 32], resample_row's
    int32_t* pick_ = nullptr;       ///< [kWindowRows]
    int32_t* history_ = nullptr;    ///< [kWindowRows][history_len_]: the tokens each row's penalties count
    int history_cap_ = 0, history_len_ = 0;
    bool bias_on_ = false;
    bool have_logits_ = false;
    int last_rows_ = 0;             ///< rows of the last window (1 after a plain pass), whose logits_ are kept
    int win_rows_ = 0;              ///< rows of the pending window (0: none); its start is win_pos_
    int64_t win_pos_ = 0;
    int win_first_ = -1;            ///< the pending window's first row in its batch pass (-1: a pass of its own)
    std::string take_err_;          ///< batch_take's failure, reported by batch_draw
    kernels::SamplerParams sampling_;   ///< the last window's, for resample_row
    int64_t state_pos_ = 0;    ///< the tokens the running state has read; -1 after a failed pass or before a restore ends
    int64_t cells_valid_ = 0;  ///< K and V hold the positions below this
    float* draft_logits_ = nullptr;   ///< [n_vocab] the chain's last pass, when drafting
    int32_t* draft_pick_ = nullptr;   ///< the chain's last pick
    float* draft_prob_ = nullptr;     ///< the chain's last pick's probability
    int32_t draft_tok_ = 0;           ///< the token the next chain pass reads
    int64_t draft_pos_ = 0;           ///< the position of the chain's first pass
    int n_draft_ = 0;                 ///< drafts draft_begin started, for draft_end (0: none)
    int draft_skew_ = 0;              ///< test: added to every draft (diag_wrong_drafts)
};

}  // namespace basalt::models::dory2
