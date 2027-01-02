// src/models/museglimmer/session_internal.hpp - one conversation of Muse Glimmer: its caches (a window ring per sliding-window
// layer, a cell per position for each global layer) and the forward of a decode window, replayed from a CUDA graph per
// window shape.
//
// A row's result does not depend on the other rows of its call: the products take a fixed reduction order per row, the
// attention splits a row's keys by its own key count and the glue runs a block per row. The positions and tokens are read
// on the card, and a global layer's grid covers the whole context at every replay. A batch window
// (docs/architecture/batching.md) is the same forward over several sessions' rows, each segment's attention reading and
// writing its own session's caches.
#pragma once

#include "basalt/adapter/apply.hpp"
#include "basalt/core/cell_copy.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/expert_map.hpp"
#include "basalt/core/graph.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/log.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "basalt/program/expert_spill.hpp"
#include "basalt/vision/video.hpp"
#include "models/museglimmer/drafter.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/places.hpp"
#include "models/museglimmer/prompt.hpp"
#include "models/museglimmer/split_run.hpp"
#include "models/museglimmer/tensor.hpp"
#include <array>

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

namespace bk = basalt::kernels;
namespace wg = basalt::kernels::wgemm;

inline int64_t host_stage_bucket(int64_t cells, int64_t max_ctx) {
    constexpr int64_t kGran = 32768;
    const int64_t b = ((std::max<int64_t>(cells, 1) + kGran - 1) / kGran) * kGran;
    return std::min(b, max_ctx);
}

inline int64_t host_dma_prefix(int64_t min_pos) {
    constexpr int64_t kGran = 16384;
    return min_pos > 0 ? (min_pos / kGran) * kGran : 0;
}

constexpr int kStage = 4;   // pinned staging slots for a call's tokens and positions

inline bool batch_has_head(const model::BatchView& v) {
    return std::any_of(v.head, v.head + v.n, [](int h) { return h > 0; });
}

// Device-staged segments share a graph across slots, without the driver's per-segment head rows in its key.
inline uint64_t batch_graph_flags(const model::BatchView& v, bool commit) {
    return (uint64_t) commit | ((uint64_t) batch_has_head(v) << 1);
}

/// A video whose encode was stopped, for the call that goes on with it: its frames, or the read of them still under way.
struct HeldVideo {
    std::string path, err;
    basalt::vision::Video v;
    std::future<bool> reading;   // last: its end waits for the read, which writes the others
};

// The forward scratch every session of the model shares (one call at a time: each call syncs its stream before it
// returns, and a batch window syncs every session's stream before it starts) for R rows, and the batch windows' graphs.
// The main one holds a batch window's rows and the prompt path; `side` a decode window's, for a slot's short prompt chunk
// read beside the batch windows (on the reading thread). One session runs no batch window and reads nothing beside one:
// it has neither `side` nor the batch logits.
struct Shared {
    int R = kRows;
    float *x = nullptr, *tmp = nullptr, *mlp = nullptr, *xn = nullptr;   // [R][E]
    float *qg = nullptr, *qp = nullptr;                                  // [R][qgkv rows], [R][n_head hd]
    void* act = nullptr;                                                 // wgemm activations
    void* act_h = nullptr;                                               // the SwiGLU's bf16 rows for the down product
    float* mx_in = nullptr;                                              // an 8-bit pack's, for act_h: a product's bf16 rows widened [R][max(E, qd)]
    void* mx_q = nullptr;                                                // a product's input as Q8_1 blocks [R][max(E, qd, n_ff)]
    float* mx_gu = nullptr;                                              // the MLP's gate and up rows [2][R][n_ff]
    wg::Workspace ws;                                                    // the products' split-K sums
    StqDecodeScratch stq;                                                // dense STQ decode scratch (when pack.has_stq)
    float* attn_scr = nullptr;                                           // on one card also hraw and draft.battn (lay_shared)
    float* hraw = nullptr;                                               // raw head rows, reused by the drafter
    float* blog = nullptr;                                               // a batch's logits [R][V]
    uint64_t blog_gen = 0;                                               // incremented on each single-GPU batch_stage
    bool batch_draw_sampled = false;                                     // batch_draw_together selected sample_rows_sorted
    bk::SamplerParams batch_row_p[kBatchRows];                           // per-row params for batch_draw_all
    int32_t* io = nullptr;                                               // tokens [R], positions [R]; with adapters each row's [R]
    float* gu = nullptr;                                                 // with adapters: the MLP's gate and up rows [2][R][n_ff]
    float* ad_z = nullptr;                                               // and their steps' scratch
    int32_t* tree = nullptr;                                             // a tree window's key tables [kRows][kTreeSlots], then its rows' depths [kRows]
    void* batch_dev = nullptr;                                           // device-staged batch segment tables (WindowSegs, AttnGroupDev[8], SegKv[L][slots], draft meta/kv)
    void* batch_dev_h = nullptr;                                         // pinned host mirror for batch_dev (kStage ring slots)
    cudaEvent_t batch_ev[kStage] = {};                                   // completion events for batch_dev_h ring slots
    uint64_t batch_stage_n = 0;
    bool batch_stage_broken = false;  // no safe reuse if a failed submission could not be drained
    size_t batch_dev_bytes = 0;
    size_t batch_dev_grp_off = 0;
    size_t batch_dev_dmeta_off = 0;
    size_t batch_dev_dkv_off = 0;
    size_t batch_dev_kv_off = 0;
    int batch_dev_slots = 0;
    int batch_rg_win = 1;
    int batch_rg_glob = 1;
    int batch_ngrp_win = 1;
    int batch_ngrp_glob = 1;
    model::BatchShared batch;
    std::unique_ptr<HeldVideo> video;
    DraftScratch draft;                                                  // with a drafter (drafter.hpp)
    cudaEvent_t draft_done = nullptr;                                    // the last drafter pass on `draft`
    void *kv_k[2] = {}, *kv_v[2] = {};                                   // ping-pong decode staging for host-VMM global KV
    uint64_t kv_cap_bytes = 0;
    int kv_stage_slots = 0;
    bool kv_alias_prompt = false;
    size_t kv_alias_stride = 0;
    cudaStream_t kv_copy = nullptr;
    cudaEvent_t kv_copy_ready[2] = {};
    cudaEvent_t kv_copy_done[2] = {};
    PromptPath prompt;
    std::unique_ptr<Shared> side;
    std::unique_ptr<SplitShared> split;                                  // [split] the later cards' (split_run.hpp)
    std::unique_ptr<TensorShared> tensor;                                // [tensor] two-card exchange and rank 1 scratch (tensor.hpp)
    std::vector<void*> bufs;
    enum class Role { Main, Side, Later };   // the main window, its side prefill or a split's later card
    ~Shared();
    bool init(const MuseGlimmerModel& m, int rows, Role role, std::string& err);
};

// The second KV head of each shared layer lives on the opposite card. The original cache
// stays complete and is the only one saved or restored.
struct PeerHeads {
    struct Side {
        int device = -1;
        void* data = nullptr;
        unsigned* packet = nullptr;
        cudaEvent_t done[2] = {};
        ~Side();
    } side[2];
    std::vector<SegKv> mirror;
    void* host = nullptr;
    ~PeerHeads();
    bool init(const MuseGlimmerModel& m);
};

class Session final : public model::BatchSession {
public:
    explicit Session(MuseGlimmerModel& m) : m_(m), g_(m.geo()) {}
    // session.cpp
    ~Session() override;
    bool init(std::string& err);
    // session_decode.cpp
    model::Result decode_window(const model::DecodeRequest& r) override;
    /// The drafter's view of the target's states: tap j (0..kTaps-1) is the residual after layer kTapLayers[j], `rows`
    /// fp32 rows of n_embd at `x`, projected into the scratch's tap sum (drafter.cpp). A no-op without a drafter.
    void drafter_tap(int j, const float* x, int rows);
    void drafter_tap_into(int j, const float* x, int rows, void* act, float* dacc, float* tmp, const wg::Workspace& ws,
                          cudaStream_t st, const StqDecodeScratch* stq = nullptr);

    int batch_rows() const override { return sh_->R; }
    static constexpr int kOneRowSlots = 16;
    static constexpr int one_row_slots(bool piped) { return piped ? 2 * kOneRowSlots : kOneRowSlots; }
    static constexpr bool stage0_capable(int adapter, bool adapted, int cards, int dev0, int dev1, int sessions,
                                         bool pipe_on, bool pipe_broken) {
        return adapter < 0 && !adapted && cards == 2 && dev0 != dev1 && sessions > 1 && pipe_on && !pipe_broken;
    }
    static constexpr int kBlockStep = 2;
    // Keep an even block per slot, including the anchor, so a steady round takes one drafter pass.
    bool short_blocks(int slots) const {
        return slots >= kOneRowSlots && slots <= 24 && slots <= batch_rows() / kBlockStep &&
               !m_.multi_card() && !m_.adapters() && !m_.pack().mx8 && !m_.pack().has_stq &&
               !m_.kv_host_vmm() && m_.kv_type() == KvType::F16 && max_window() == kRows && g_.draft.block == kRows;
    }
    int one_row_slots() const { return one_row_slots(batch_stage0_capable()); }
    int round_rows(int slots) const override {
        if (short_blocks(slots)) {
            const int rows = batch_rows() / slots;
            return slots * (rows - rows % kBlockStep);
        }
        if (slots >= one_row_slots()) return slots;
        return batch_stage0_capable() ? 2 * batch_rows() : batch_rows();
    }
    // An anchor-only first round must still seed the next short blocks.
    bool no_context(const model::BatchView& v) const { return v.n >= one_row_slots() && v.w.rows == v.n && !short_blocks(v.n); }
    bool full_draft_windows(int slots) const override {
        if (short_blocks(slots)) return true;
        const int lim = batch_stage0_capable() ? 2 * kFullWindowSlots : kFullWindowSlots;
        return slots >= 2 && slots <= lim;
    }
    bool split_pipeline_worthwhile(int n_slots, int total_rows) const override {
        return total_rows > n_slots || total_rows > batch_rows() / 2;
    }
    static constexpr int kFullWindowSlots = 3;
    int packed_draft_rows(int slots) const override {
        if ((slots != 3 && slots != 4) || m_.cut().split() || m_.adapters() || m_.pack().mx8 || m_.pack().has_stq ||
            m_.kv_type() != KvType::N4 || max_window() != kRows || m_.flags().spec != kRows ||
            g_.draft.block != kRows || batch_rows() < 4 * kRows) return 0;
        return 2 * kRows / slots;
    }

protected:
    // the hooks of the shared driver (model/batch_driver.hpp)
    const char* batch_name() const override { return "museglimmer"; }
    int64_t batch_context() const override { return m_.context(); }
    model::BatchShared& batch_shared() override { return sh_->batch; }
    cudaStream_t batch_stream() const override { return stream_; }
    bool batch_reserve(const model::DecodeRequest& r, std::string& err) override;
    bool batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) override;
    bool batch_forward(const model::BatchView& v, std::string&) override;
    // a split runs its windows' graphs itself, one a card (split_window)
    bool batch_captured() const override { return !m_.multi_card(); }
    bool batch_dev_segs() const { return !m_.multi_card() && !m_.kv_host_vmm() && !adapted_ && sh_ && sh_->batch_dev != nullptr; }
    bool batch_key_per_seg() const override { return !batch_dev_segs(); }
    bool batch_key_sessions() const override { return !batch_dev_segs(); }
    bool batch_stage0_capable() const override {
        const bool two = m_.cut().cards() == 2;
        return stage0_capable(adapter_, adapted_, m_.cut().cards(), two ? m_.device_of(0) : 0,
                              two ? m_.device_of(1) : 0, m_.sessions(), sh_ && sh_->split && sh_->split->pipe_on,
                              sh_ && sh_->split && sh_->split->pipe_broken.load(std::memory_order_acquire));
    }
    bool split_pipeline_overlap_check() const override { return batch_stage0_capable(); }
    cudaStream_t batch_stream_stage0() const override { return sh_->split->stage0_stream; }
    cudaStream_t batch_stream_stage1() const override { return sh_->split->head_stream; }
    bool batch_reserve_stage0(const model::DecodeRequest& r, std::string& err) override;
    bool batch_reserve_stage1(const model::DecodeRequest&, std::string&) override;
    bool batch_forward_stage0(const model::BatchView& v, std::string& err) override;
    bool batch_forward_stage1(const model::BatchView& v, std::string& err) override;
    bool batch_end(std::optional<cudaError_t> synced) override;
    void batch_take(const model::BatchView& v, int i) override;
    bool batch_draw_together(const model::BatchView& v) override;
    bool batch_draw_all(const model::BatchView& v, const int32_t** picks, std::string& err) override;
    const int32_t* batch_draw(const model::BatchView& v, int i, std::string& err) override {
        const core::OnDevice on0(m_.device_of(0));
        return draw(v.reqs[i], 0, v.head[i], err, v.stream);
    }
public:
    // session_prompt.cpp
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    // [vision] a picture's rows: the encoder's region borrows the prompt path's buffers (and the room planned beside the
    // caches) while a request's pictures are read; images_done gives it back
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                               model::ImageGrid& grid) override;
    int image_tokens(int w, int h) const override {
        const vision::ImageEncoder& enc = m_.encoder();
        return enc.staged() ? vision::plan_image(w, h, enc.geometry().max_image_tokens).cells() : 0;
    }
    model::Result encode_images(const std::vector<std::vector<uint8_t>>& files,
                                const std::function<bool(size_t, model::ImageEncoding&&)>& done) override;
    bool batches_images() const override { return true; }
    EncodeTurns encode_turns() const override;
    void set_encode_turn(std::function<bool()> turn) override;
    void images_done() override;
    model::Result encode_video(const std::string& path, double fps, int max_frames, int from,
                               const std::function<VideoNext(const std::vector<float>& rows, int n)>& group, int& groups,
                               model::ImageGrid& grid, std::vector<double>& times) override;
    bool reads_video() const override { return m_.encoder().staged(); }
    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid grid,
                                     const model::PrefillCallbacks&) override;
    // session_decode.cpp
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    std::string info_words() const override;
    bool weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    model::Result set_low_memory(bool, int64_t&) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result set_history(const int32_t* tokens, int64_t n) override;
    int max_verify_window() const override { return kRows; }
    // a window's rows verify drafts once the model holds a drafter (--spec N: N rows a window, at most kRows)
    int max_window() const override { return m_.has_drafter() ? std::clamp(m_.flags().spec, 1, kRows) : 1; }
    int max_lookup_window() const override { return max_window() == kRows ? m_.verify_rows() : max_window(); }
    // A short series can displace a longer exact copy or a full block of neural drafts.
    bool full_series_only() const override { return m_.cut().split(); }
    bool draft_on_admission() const override { return alone() && ds_ && !m_.cut().split(); }
    bool skip_draft_for_series(int rows) const override {
        return (rows == 2 * kRows || rows == kLookupRows) && rows <= max_lookup_window();
    }
    int window_limit(int64_t pos) const override { return max_lookup_window() > kRows ? lookup_limit(pooled_, pos) : 0; }
    // prompt lookup and grammar drafts: any window's rows verify alike
    bool copy_drafts() const override { return max_window() > 1; }
    // drafter.cpp: the block drafter's drafts after `anchor`, the token at `pos`
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;
    // batch_draft.cpp: the blocks of several sessions of this model in passes through the shared scratch
    model::Result draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                              int count) override;

    // ---- conversations: the global layers' cells by position (save_cells / restore_cells), the window rings by checkpoint
    // (running_state). A checkpoint at `pos` holds a ring's cells of the window's positions before `pos`, the only ones a
    // row at `pos` or later reads; the ring holds them while the session has not run more than a chunk past `pos`.
    // session_state.cpp
    size_t running_bytes() const override;
    bool disk_identity_extra(std::string& out) const override;
    model::Result running_state(int64_t pos, bool save, core::RunningState& st) override;
    model::Result running_restored(int64_t pos, const uint8_t*) override;

    /// The parked cells' format (ConversationKv::format: 3 fp16, 1 E4M3, 4 scaled int8, 5 NVFP4) and a global layer's cell bytes
    int cell_format() const {
        const KvType t = m_.kv_type();
        return t == KvType::N4 ? 5 : t == KvType::I8 ? 4 : t == KvType::F8 ? 1 : 3;
    }
    size_t cell_bytes() const { return (size_t) kv_cell_bytes(layer_kv(m_.kv_type(), false), g_.n_kv, g_.hd); }
    size_t cells_bytes(int64_t positions) const override;
    bool copies_cells() const override { return !m_.tensor(); }   // a tensor pair has each cell in halves on two cards
    bool can_copy_cells_from(const model::ModelSession& from, int64_t positions) const override;
    model::Result copy_cells_from(model::ModelSession& from, int64_t positions) override;
    bool reuses_restored_cells() const override {
        return alone() && !m_.cut().split() && !m_.tensor() && m_.kv_type() == KvType::I8 &&
               m_.kv_host_vmm() && !m_.flags().kv_host_vmm_auto;
    }
    size_t cells_capture_bytes(int64_t positions, const core::ConversationKvReuse* reuse) const override;
    model::Result save_reusing_cells(std::vector<core::ConversationKv>& kv, int64_t positions,
                                     core::ConversationKvReuse& reuse, size_t* reused_bytes) override;
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    int64_t idle_copy_limit() const override { return m_.sessions() > 1 && !m_.tensor() ? kRows : 0; }   // (and prompt_fold_at)
    model::Result copy_idle_end(ModelSession& from, int64_t positions) override;
    model::Result kv_back(int64_t positions) override;
    void kv_trim(int64_t positions) override;
    std::string kv_pool_line() const override;
    int kv_fits_after(int64_t positions, const ModelSession& freed) override;
    // a split reads its prompts between the windows (its prompt chunks cross the cards on their streams)
    int prefill_window_rows() const override { return m_.multi_card() ? 0 : prompt_grid(m_.flags().prompt_cache_every, g_.chunk); }
    int64_t prompt_checkpoint_rows() const override { return m_.multi_card() ? 0 : m_.flags().prompt_cache_every; }
    int64_t text_turn_cut(int64_t pos) const override {
        return prompt_turn_cut(pos, prompt_grid(m_.pack(), m_.cut(), m_.flags().prompt_cache_every));
    }
    int prefill_beside_rows() const override { return 1; }
    // Fold short prompts staying inside a chunk's first kRows positions, matching prefill_chunk's decode-window cut.
    // In tensor mode they are read apart.
    int prompt_fold_window() const override { return m_.sessions() > 1 && !m_.tensor() ? kRows : 1; }
    int prompt_fold_rows() const override { return kRows; }
    bool prompt_fold_with_company() const override { return true; }
    int64_t prompt_fold_read_limit() const override { return kRows; }
    bool prompt_fold_headless() const override { return true; }
    bool prompt_fold_at(int64_t at, int64_t rows) const override {
        return prompt_fits_window(m_.pack(), m_.cut(), m_.flags().prompt_cache_every, at, rows);
    }
    bool prefill_pictures_as_text() const override { return !m_.multi_card(); }   // two cards read a picture as one block
    // an STQ chunk's layers compute long for their tokens while the windows wait on memory: small steps overlap the two
    int64_t beside_step_tokens() const override { return m_.pack().stq_trunk() ? 256 : model::kStepTokens; }
    uint64_t adapter_id(const std::string& name, bool& known) const override { return adapter::id_of(m_.adapters(), name, known); }
    bool adapter_decode_only(uint64_t id) const override { return adapter::decode_only_of(m_.adapters(), id); }
    void set_adapter(uint64_t id) override { adapter_ = m_.adapters() ? m_.adapters()->by_id(id) : adapter::Bank::kBase; }
    // the rings hold a checkpoint's cells while the session runs no more than a chunk past it (running_state)
    int64_t checkpoint_lag_rows() const override { return g_.chunk; }
    std::vector<CardKv> kv_by_card() const override;
    std::vector<CardKv> kv_unmapped_by_card() const override;

private:
    std::function<bool()> encode_turn_;   // set_encode_turn's, during an encode
    model::Result lend_encoder();   // session_prompt.cpp: the encoder's room from the prompt path's buffers
    model::Result encode_large_image_pair(const std::vector<uint8_t>& first_file, const std::vector<uint8_t>& second_file,
                                          int first_patches, int second_patches,
                                          model::ImageEncoding& first, model::ImageEncoding& second);
    void clear_graphs();
    void evict_graphs(uint64_t keep_bucket);
    static model::Result stale() {
        return {model::Status::Error, "museglimmer: a failed read left the conversation's state unknown: start it over or restore a checkpoint"};
    }
    // session_forward.cpp
    void* alloc(size_t bytes, bool& ok);
    void stage(const int32_t* tokens, int rows, int64_t pos0, const int32_t* positions, const model::BatchView* v = nullptr);
    /// The steps of the window's adapters at layer l, behind what read `act` (bf16 rows).
    void adapt(const Shared& x, int l, std::initializer_list<std::pair<At, float*>> to, int64_t ld, const void* act, int rows, cudaStream_t st);
    bool touched(int l, At at) const { return adapted_ && m_.adapters()->touches(place_of(l, at)); }
    /// `tree`: the rows' key tables staged in tree_h_ (a tree window's rows; positions then each row's own)
    bool forward(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err, const int32_t* positions = nullptr,
                 bool tree = false, int64_t remaining = 0);
    bool check(std::string& err);
    KvSegs kv_segs(int l) const;
    void attn_rows(const Attn& a, int64_t qd, int rows, cudaStream_t st);
    void product(const Shared& x, const Mat& m, float* y, int64_t ld_y, int rows, const void* act, cudaStream_t st);
    void mx8_mlp(const Shared& x, const LayerWeights& w, int rows, cudaStream_t st);
    void body(int rows, int head, float* logits, bool tree = false, int64_t dma_prefix = 0);
    // layers l0 .. l1 - 1 on the rows in x (x.act holds layer l0's attention input; after the last layer x.xn holds the
    // final norm's output, else x.act the next layer's attention input), on stream st
    void layers(Shared& x, int l0, int l1, int rows, cudaStream_t st, bool tree = false, int64_t dma_prefix = 0,
                SplitGraph* share = nullptr, const int32_t* pos_override = nullptr, float* dacc = nullptr,
                float* const* tap_out = nullptr, bool do_taps = true);
    // session_decode.cpp: a solo window over the drafter's tree (the request's leading tree nodes); false when the window
    // is not one (the caller runs it as a path)
    bool tree_window(const model::DecodeRequest& r, model::Result& res);
    float* active_logits() const {
        return batch_logits_ ? (batch_logits_gen_ == sh_->blog_gen ? batch_logits_ : nullptr) : logits_;
    }
    core::HeadRows head_rows() const { return {active_logits(), stream_, d_hist_, history_len_}; }
    // A window may return with its drafter commit still running when the model has one session: no other session's call
    // can touch the shared scratch, and the next call on this stream (the drafter's block) queues behind it. With more
    // sessions every call syncs its stream before it returns (Shared). The picks are read after their own sync.
    bool alone() const { return m_.sessions() == 1; }
    // `offsets`: each row's draw offset on the card (a tree window's depths), null: its row index
    const int32_t* draw(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t st,
                        const int32_t* offsets = nullptr);
    // drafter.cpp: n rows at pos (their tap sum `dacc`) into the drafter's rings; the rings' content set to start at pos
    void draft_commit(const float* dacc, int n, int64_t pos, cudaStream_t s);
    void draft_reset(int64_t pos);
    // A lone session's drafter passes replay from CUDA graphs: no other session's stream runs on the scratch they keep. A split's
    // passes are launched direct (its head's rows may lie in a plane of the prompt path), and so are tensor's (the other card
    // runs half of a block's MLPs and of its head on a stream of its own).
    bool graphs_drafts() const { return alone() && !m_.multi_card(); }
    // drafter.cpp: a pass of `rows` rows (`n` through the head) on the scratch `d` from `gr`; `body` launches it, its position
    // read on the card
    void run_solo(SoloGraph& gr, const DraftScratch& d, int rows, int n, const std::function<void()>& body);
    void drop_draft_graphs();
    // [split] split_forward.cpp: the session's part of the split, a window's graphs over the cards (`key`: the window's
    // shape, or the batch's composition from view_), a prompt chunk's or a picture's rows over the cards' prompt paths
    bool split_init(std::string& err);
    bool split_window(int rows, int head, float* logits, uint64_t shape, std::string& err, bool tree = false,
                      int64_t dma_prefix = 0, bool share = false);
    void split_card_body(int card, int rows, bool tree, int64_t dma_prefix, SplitGraph* share);
    void split_main_body(int rows, bool tree, int64_t dma_prefix, SplitGraph* share);
    // split_heads.cpp
    bool prepare_heads(int64_t pos);
    void capture_heads(SplitGraph& graph, const Attn& a, int layer, int rows, cudaStream_t stream);
    bool run_heads(const SplitGraph& graph, int card, std::string& err);
    std::unique_ptr<PeerHeads> heads_;
    bool tried_heads_ = false;
    int64_t mirrored_ = 0;   ///< [0, mirrored_) agrees with the ordinary cache
    void split_head_body(int rows, int head, float* logits);
    void split_prompt(const int32_t* tokens, const float* rows, int n, int64_t pos0, bool taps, bool kv_only,
                      bool staged = false, int next = 0, bool next_taps = false);
    bool split_sync() const;
    /// After a prompt error on two cards, in a split or in tensor mode: waits for both, or ends the engine.
    void drain_split_prompt_error(const char* reason) const;
    // [tensor] tensor_forward.cpp: two-card tensor parallelism
    bool tensor_init(std::string& err);
    bool tensor_sync() const;
    /// False once a card gave up waiting for the other one: read after a window's sync, whose rows are wrong then.
    bool cards_met() const;
    /// The window's sync, and whether its rows count.
    bool settled();
    KvSegs kv_segs_rank(int l, int rank) const;
    // a card's part of a window: its rows in, layer after layer, and the main card's head
    void tensor_begin(int rank, int rows);
    void tensor_layer(int l, int rank, int rows, bool tree);
    void tensor_head(int rows, int head, float* logits);
    void tensor_draft_head(const void* packed, int rows, float* logits, cudaStream_t s);
    bool tensor_window(int rows, int head, float* logits, uint64_t shape, std::string& err, bool tree = false);
    /// `drafted`, `kv_only`: as split_prompt takes them.
    void tensor_prompt(const int32_t* tokens, const float* rows, int n, int64_t pos0, int lane = 0, bool drafted = true,
                       bool kv_only = false);
    int tensor_read(const model::PrefillRequest& r, int t0);
    // batch_draft.cpp: draft_begin of ss[0..count) (sessions of this model), as passes of as many blocks as the main
    // scratch's rows hold
    model::Result draft_blocks(Session* const* ss, const int32_t* anchors, const int64_t* pos, const int* n, int count);
    // batch_draft.cpp: a lone session's block of B rows, its tree left in ds_->tree; and the stages of any pass on the main
    // scratch: the embedding and the layers, the head and the selector over normed rows, a single block's tree
    void draft_solo(int32_t anchor, int64_t pos, int B);
    void draft_layers(const int32_t* tok, const int32_t* bpos, const spec::dflash2::Seg* seg, int S, const int* r0, int R,
                      cudaStream_t s);
    void draft_head(const void* packed, int rows, cudaStream_t s);
    void draft_tree(DraftState& ds, const int32_t* tok, const int32_t* anchor, int B, cudaStream_t s);
    // batch_draft.cpp: a batch window's rows (their tap sums in the main scratch) into each segment's session's rings
    void batch_commit(const model::BatchView& v, float* dacc = nullptr, void* dact = nullptr, float* dk = nullptr,
                      float* dv = nullptr, int32_t* cpos = nullptr, const int32_t* io = nullptr,
                      const wg::Workspace* ws = nullptr, const StqDecodeScratch* stq = nullptr);

    MuseGlimmerModel& m_;
    const Geometry& g_;
    cudaStream_t stream_ = nullptr;
    std::vector<void*> bufs_;
    std::vector<void*> pinned_;
    std::vector<SegKv> caches_;              // [layer]
    std::vector<SegKv> tensor_caches_;       // [tensor] rank 1's [layer]
    std::vector<core::PooledKv> pooled_;     // per card: its global layers' cells and rings; the main card's the logits too
    std::shared_ptr<Shared> sh_;
    Shared* x_ = nullptr;                    // the scratch this session's forward runs on: sh_'s, or its side one
    std::map<uint64_t, core::CapturedGraph> graphs_;   // by window shape: tree, head rows, rows
    std::set<uint64_t> direct_;                        // the shapes whose first window has run
    std::set<uint64_t> nocapture_;                     // the shapes whose graph found no device memory: direct until the next request
    std::map<uint64_t, std::vector<SplitGraph>> split_graphs_;   // [split] by window shape, including the optional head
    std::map<uint64_t, std::vector<core::CapturedGraph>> tensor_graphs_;   // [tensor] by window shape, a graph a card
    const int32_t* staged_h_ = nullptr;                // the last stage's tokens and positions (pinned)
    const model::BatchView* view_ = nullptr;
    float* logits_ = nullptr;
    float* batch_logits_ = nullptr;
    uint64_t batch_logits_gen_ = 0;
    float* lp_ = nullptr;
    int32_t *pick_ = nullptr, *pick_h_ = nullptr, *io_h_ = nullptr;
    int32_t* tree_h_ = nullptr;   // pinned staging of a tree window's key tables and depths (Shared::tree's layout)
    cudaEvent_t stage_ev_[kStage] = {};
    cudaEvent_t pipe_ev_ = nullptr;
    int pipe_chain_ = 0;
    bool pipe_active_ = false;
    float* active_blog_ = nullptr;
    uint64_t stage_n_ = 0;
    // The server can return the buffers just restored by this session. A write, trim or
    // rewind invalidates everything from that position on, including speculative rows.
    uintptr_t restored_image_ = 0;
    int64_t restored_tokens_ = 0;
    void keep_before(int64_t pos) { restored_tokens_ = std::clamp(pos, int64_t{0}, restored_tokens_); }
    int64_t reusable_prefix(int64_t positions, const core::ConversationKvReuse& reuse) const;
    bool cells_plan(const Session& from, int64_t positions, core::CellCopyPlan& plan) const;
    model::Result copy_cells(const core::CellCopyPlan& plan, int64_t positions);
    model::Result save_global(std::vector<core::ConversationKv>& kv, int64_t positions,
                              core::ConversationKvReuse* reuse, size_t* reused_bytes);

    std::vector<int32_t> hist_;
    int64_t cells_valid_ = 0;                // completed contiguous cells; history alone does not establish them
    bool stale_ = false;
    core::HeadDraws draws_;                  // the request's bias and the requests on the last window's head rows
    int32_t* d_hist_ = nullptr;
    size_t d_hist_len_ = 0;
    int history_len_ = 0;
    int adapter_ = adapter::Bank::kBase;     // the conversation's (set_adapter)
    bool adapted_ = false;                   // the rows staged last have adapters
    bk::SamplerParams sampling_;
    int head_rows_ = 0;
    std::unique_ptr<DraftState> ds_;         // with a drafter: the rings and the last block's drafts
    SoloGraph block_graph_;                  // draft_solo's
    std::map<int, SoloGraph> commit_graphs_; // draft_commit's, by rows
};

}  // namespace basalt::models::museglimmer
