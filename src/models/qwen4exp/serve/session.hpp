// src/models/qwen4exp/serve/session.hpp - a Flash-Next slot as a session of the shared engine: its windows on the engine's
// verifier over the slot's own state, its cells and running state, its prompt reads and its drafts.
#pragma once

#include "engine.hpp"
#include "fixed_prefix.hpp"
#include "prompt_chunks.hpp"
#include "basalt/core/head_draws.hpp"
#include <limits>

namespace basalt::models::qwen4exp::serve {

class Session final : public basalt::model::BatchSession {
public:
    static constexpr int kBetweenRows = 8192;   ///< a read's chunk while other slots decode (prefill_window_rows)
    static constexpr int kBetweenRowsPeer = 4096;   ///< with a peer card (= Engine::kBesideChunkFloor)
    static constexpr int kBesideMinRows = 2048;   ///< beside the windows, the fewest rows of a longer read's chunk
    static constexpr int kBesideOnePartRows = 1024;   ///< beside the windows, a read shorter than this goes whole
    Session(Engine& e, int b);
    ~Session() override;
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    int slot() const { return b_; }

    basalt::model::Result decode_window(const basalt::model::DecodeRequest& r) override;
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest& r) override;
    void end_prompt() override;
    void admissions_follow(bool more) override { e_.keep_own_ = more; }
    int prefill_window_rows() const override;
    // alone, a read goes in parts of whole chunks, so that it can give way to a shorter request (BYIELD) between two
    int prefill_alone_rows() const override;
    // a short part's chunks run the experts below the streamed chunk's size, on another path with other bits
    int prefill_alone_min_rows() const override;
    int prefill_running_min_rows() const override;
    /// Beside the rounds while Engine::read_beside_ok holds (checked at every chunk), else between them.
    int prefill_beside_rows() const override;
    void prefill_from(int64_t pos, int64_t end, bool pictures) override;
    bool prefill_beside_paced() const override { return false; }
    void beside_service() override { e_.mail_.service(); }
    int64_t prefill_between_min_rows() const override;
    int64_t prefill_burst_rows() const override;
    int64_t prompt_checkpoint_rows() const override;
    std::optional<int64_t> fixed_prompt_prefix_cut(int64_t from, int64_t before) const override {
        if (!e_.tp.active || !e_.pf_parts.empty() || e_.o.prompt_cache_every != 0) return std::nullopt;
        return fixed_prefix_cut(from, before, e_.sp.chunk(), e_.tp.sp.chunk(), e_.o.short_read,
                                prefill_mixed_images());
    }
    bool shares_prompt_prefixes() const override;
    bool prefill_mixed_images() const override { return !e_.mrope_host.empty(); }
    int prefill_mixed_chunk_rows() const override { return (int) std::max<int64_t>(e_.o.prefill_chunk, 0); }
    basalt::model::Result prepare() override;
    void between_requests() override;
    int batch_rows() const override;
    int batch_capacity() const override;
    int round_rows(int slots) const override;
    int window_rows_class(int rows) const override;
    bool timed_windows() const override { return false; }
    bool measured_rounds() const override { return false; }   // one group a round (batch_groups): no split from measured times
    bool full_draft_windows(int) const override { return true; }
    std::pair<int, int> routed_experts() const override;
    basalt::model::Result round_begin(int running) override;
    basalt::model::Result decode_kept(basalt::model::ModelSession* const* sessions, const int* kept, int n) override;
    int max_window() const override;
    int max_lookup_window() const override;
    int solo_series_rows(const SeriesHistory& h) const override;
    int window_limit(int64_t pos) const override;
    bool skip_draft_for_series(int rows) const override;
    int prompt_fold_window() const override;
    bool fold_read_tail(const int32_t* tokens, int rows) override;
    int64_t prompt_fold_turn_limit() const override { return e_.o.short_read; }
    int own_window(const float* chance, int n) const override;
    bool copy_drafts() const override { return max_window() > 1; }   // a window of one row has nothing to copy
    // the model's PLE table: its lookup fills its window's whole room
    bool owns_side_table() const override { return true; }   // the PLE table: its lookup fills the window
    basalt::model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    void set_draft_launch_hook(const std::function<void()>* hook) override { e_.solo_hook_ = hook; }
    basalt::model::Result draft_batch(basalt::model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos,
                                      const int* n, int count) override;
    basalt::model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;
    basalt::model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    basalt::model::Result copy_logits(int row, float* out) override;
    basalt::model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    basalt::model::Result set_logit_bias(const float* bias) override;
    basalt::core::DecodeHostTiming::AdaptStats decode_adapt_stats() const override;
    uint64_t adapter_id(const std::string& name, bool& known) const override;
    bool adapter_decode_only(uint64_t id) const override;
    void set_adapter(uint64_t id) override;
    bool window_parts(basalt::core::WindowParts& p) const override { return e_.window_parts(p); }
    bool slot_logit_bias() const override { return true; }
    bool split_pipeline_overlap_check() const override;

    // the cells and the running state
    basalt::model::Result kv_back(int64_t positions) override;
    void kv_trim(int64_t positions) override;
    std::string kv_pool_line() const override;
    int kv_fits_after(int64_t positions, const ModelSession& freed) override;
    std::vector<CardKv> kv_by_card() const override;
    std::vector<CardKv> kv_unmapped_by_card() const override;
    uint64_t kv_room_wanted(int64_t positions) override;
    uint64_t prompt_room_wanted(int64_t tokens) override;
    uint64_t prompt_preempt_wanted(int64_t positions, int64_t prompt_tokens,
                                   const ModelSession* const* idle = nullptr, int n_idle = 0) override {
        return e_.slot_preempt_room_wanted(b_, positions, prompt_tokens, idle, n_idle);
    }
    void kv_room_take() override;
    int64_t kv_ceiling() override;
    std::string take_vram_line() override;
    size_t running_bytes() const override;
    size_t fixed_running_bytes() const override { return running_bytes(); }
    basalt::model::Result running_state(int64_t pos, bool save, basalt::core::RunningState& s) override;
    basalt::model::Result running_restored(int64_t pos, const uint8_t* head) override;
    basalt::model::Result running_restore_begin(int64_t pos) override;
    bool disk_identity_extra(std::string& out) const override;
    size_t cells_bytes(int64_t positions) const override;
    bool reuses_restored_cells() const override { return true; }
    size_t cells_capture_bytes(int64_t positions, const basalt::core::ConversationKvReuse* reuse) const override;
    basalt::model::Result save_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions) override;
    size_t park_cells_bytes(int64_t positions, size_t& full_segments) const override;
    std::vector<size_t> park_prefault_sizes(int64_t positions) const override;
    basalt::model::Result save_park_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions,
                                         basalt::core::ConversationSegmentPool* pool) override;
    basalt::model::Result save_reusing_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions,
                                              basalt::core::ConversationKvReuse& reuse, size_t* reused_bytes) override;
    basalt::model::Result restore_cells(const std::vector<basalt::core::ConversationKv>& kv, int64_t positions) override;
    bool copies_cells() const override;
    int64_t idle_copy_limit() const override;
    basalt::model::Result copy_idle_end(basalt::model::ModelSession& from, int64_t positions) override;
    bool can_copy_cells_from(const basalt::model::ModelSession& from, int64_t positions) const override;
    basalt::model::Result copy_cells_from(basalt::model::ModelSession& from, int64_t positions) override;
    bool streams_cells() const override;
    basalt::model::Result cells_source(std::vector<basalt::core::ConversationKvSource>& kv, int64_t positions) override;
    basalt::model::Result restore_cells_read(const std::vector<basalt::core::ConversationKv>& shapes,
                                             basalt::core::ConversationKvRead& kv, int64_t positions) override;
    int64_t disk_row_cells() const override { return basalt::kernels::qsa_real_shapes().idx_block; }
    basalt::model::Result set_history(const int32_t* tokens, int64_t n) override;

    // pictures
    bool reads_patches() const override;
    void images_begin(const std::vector<ImageKvHold>& holds) override;
    void images_expect(int count) override;
    basalt::model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                       basalt::model::ImageGrid& grid) override;
    int image_tokens(int w, int h) const override;
    basalt::model::Result encode_image_pair(const uint8_t* first_data, size_t first_bytes, const uint8_t* second_data,
                                            size_t second_bytes, basalt::model::ImageEncoding& first,
                                            basalt::model::ImageEncoding& second) override;
    bool pairs_images() const override {
        return e_.o.vision_in_engine && e_.tp.active && e_.aux_vis_enc != nullptr && e_.aux_vis_command;
    }
    basalt::model::Result encode_images(const std::vector<std::vector<uint8_t>>& files,
                                        const std::function<bool(size_t, basalt::model::ImageEncoding&&)>& done) override;
    bool batches_images() const override { return e_.o.vision_in_engine && !e_.tp.active; }
    basalt::model::Result encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) override;
    EncodeTurns encode_turns() const override {   // only measured on one card
        const bool one_card = !e_.multi_gpu && !e_.tp.active && !e_.peer.valid() && e_.xpeers.empty();
        return one_card ? EncodeTurns::BetweenImages : EncodeTurns::None;
    }
    void images_done() override;
    basalt::model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, basalt::model::ImageGrid grid,
                                             const basalt::model::PrefillCallbacks&) override;

    // the engine's facts
    basalt::model::Result set_low_memory(bool low, int64_t& expert_slots) override;
    basalt::model::Result set_vram_reserve(int64_t mib, int64_t& expert_slots) override;
    ExpertCounts expert_counts() const override;
    std::vector<CardExperts> experts_by_card() const override;
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    std::string info_words() const override;

    /// A new request in the slot: its drafter's length rule and draft share start over.
    void reset();

protected:
    const char* batch_name() const override { return "qwen4exp"; }
    int64_t batch_context() const override;
    basalt::model::BatchShared& batch_shared() override;
    cudaStream_t batch_stream() const override;
    bool batch_reserve(const basalt::model::DecodeRequest& r, std::string& err) override;
    bool batch_stage(const basalt::model::BatchView&, basalt::model::GraphLru<basalt::core::CapturedGraph>::Key&, std::string&) override {
        return true;
    }
    bool batch_forward(const basalt::model::BatchView& v, std::string& err) override;
    bool batch_captured() const override { return false; }
    void batch_take(const basalt::model::BatchView& v, int i) override;
    const int32_t* batch_draw(const basalt::model::BatchView& v, int i, std::string& err) override;
    // the 2-card split-pipeline hooks: the batch check's staged passes, and serve's two-group pipeline (chain B on, pipe_batch_on)
    bool batch_stage0_capable() const override;
    cudaStream_t batch_stream_stage0() const override;
    cudaStream_t batch_stream_stage1() const override;
    bool batch_reserve_stage0(const basalt::model::DecodeRequest& r, std::string& err) override;
    bool batch_reserve_stage1(const basalt::model::DecodeRequest& r, std::string& err) override;
    bool batch_forward_stage0(const basalt::model::BatchView& v, std::string& err) override;
    bool batch_forward_stage1(const basalt::model::BatchView& v, std::string& err) override;

private:
    friend class Engine;
    Engine& e_;
    const int b_;
    const bool integrated_;
    // the GDN fold's generation of the slot's state when this session took it (a zero at position 0 or a restore): a keep
    // names it, and the verifier refuses one whose slot changed hands since
    uint32_t gen_ = 0;
    void bind_gen();
    basalt::core::HeadDraws draws_;
    void* bias_buffer_ = nullptr;   // draws_ takes this slot's buffer on the head card at its first biased request
    basalt::kernels::SamplerParams sampling(const basalt::model::DecodeRequest& r) const {
        basalt::kernels::SamplerParams sp;
        if (r.sampling != nullptr) sp = *r.sampling;
        else sp.greedy = true;
        sp.logit_bias = draws_.bias();
        return sp;
    }
    int alone_rows_ = kAloneRows;  ///< the grid for this span while no other slot is running
    int64_t read_from_ = INT64_MAX;   ///< prefill_from (a picture before it keeps the read between the windows)
    bool read_pictures_ = false;      ///< prefill_from: the request brings pictures, which keep it there too
    /// Engine::read_beside_ok for this slot's read; else `why`.
    bool beside_ok(std::string& why) const;
    /// A chunk of this slot's read on the read's worker, beside the windows (Engine::slot_read_beside).
    basalt::model::Result prefill_beside(const basalt::model::PrefillRequest& r);
    // its segment of the last window: first row, rows, position, whether the drafts were its drafter's, the rows kept
    int r0_ = 0, rows_ = 0, kept_ = 0;
    int64_t pos0_ = 0;
    bool own_ = false;
    bool reading_win_ = false;   ///< the last batch window was a forced prompt-fold read (not speculative drafts)
    int chain_ = 0;   ///< the window chain (Engine::chain) its last batch window ran on: every hook after the window reads this one
    // the drafter's side: the draft-length rule, the share of drafts accepted and the windows since it last drafted (who
    // takes a draft chain when not every slot can), the drafts it made and their probabilities
    basalt::core::DraftCumAdapt cum_{e_.draft_table()};
    double acc_ = 0.6;
    int64_t since_draft_ = 0;
    int32_t dr_[basalt::spec::DraftPolicy::kMaxT] = {};
    float dp_[basalt::spec::DraftPolicy::kMaxT] = {};
    int n_dr_ = 0;
    int take_i_ = -1;   // the block drafter's drafts of this slot are still in the pass's pinned buffer (draft_end reads them)
    basalt::kernels::SamplerParams last_sp_{};
    int64_t drawn_pos_ = -1;
    int32_t drawn_anchor_ = -1;
    uint64_t take_gen_ = 0;
    bool drawn_pending_ = false, drawn_valid_ = false;
    int drawn_n_ = 0;
    int drawn_bank_ = 0;
    void clear_drawn() {
        take_i_ = -1;
        take_gen_ = 0;
        drawn_pending_ = drawn_valid_ = false;
        drawn_pos_ = drawn_anchor_ = -1;
        drawn_n_ = 0;
        drawn_bank_ = 0;
    }
    bool solo_now() const { return e_.solo() || solo_win_; }
    /// Every expert of every layer has a slot on the main card, which plans each window's experts on the device: the
    /// batch rounds can draft their slots in one pass.
    bool experts_all_resident() const;
    bool solo_win_ = false;   ///< the last window ran on the verifier's solo path
    float batch_scale_ = 1.0f;   ///< the factor on the slot's draft threshold in its last batch round
    int64_t prior_rounds_ = 0;   ///< adaptive rankings before this slot started decoding
    bool reading_ = false;   ///< a prompt read of this slot is open (its parts after the first, end_prompt)
};

}  // namespace basalt::models::qwen4exp::serve
