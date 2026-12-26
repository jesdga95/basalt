// src/models/hy4flash/session_internal.hpp - Session, one conversation of Hy4-flash: its latent caches, indexer rows and pooled keys, and the
// forward of a run of rows that every decode window (up to 8 rows) and every prompt chunk (up to kMaxChunk) goes through.
//
// Per layer: the Engram step (on its layers), the attention's hyper-connection pre-mix and norm, the absorbed MLA over the
// shared latent (a ring on the window layers, the indexer's selection on the others), the gate, the output projection and its
// post-norm, the stream expansion, and the same for the FFN: the dense MLP, or the latent MoE (router, routed_down, the experts
// the tier places in groups of up to 8 rows beside the shared expert, routed_up). A row's result does not depend on the other
// rows of its call: the dense products take 8 rows at most per launch with the single-row kernels' reduction order, the
// attention kernels take a block per row, and the experts are run per row.
#pragma once

#include "basalt/adapter/apply.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/core/device.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/tier_reports.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/core/file_reads.hpp"
#include "basalt/kernels/adapter.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/mhc.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/prefill/cpu_split.hpp"
#include "basalt/program/expert_spill.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/q8_gemm.hpp"
#include "basalt/log.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/models/hy4flash/kernels.hpp"
#include "models/hy4flash/context_policy.hpp"
#include "models/hy4flash/handoff.hpp"
#include "models/hy4flash/dfly.hpp"   // DFLY HOOK
#include "models/hy4flash/engram.hpp"
#include "models/hy4flash/model.hpp"
#include "models/hy4flash/places.hpp"
#include "models/hy4flash/session_bufs.hpp"
#include "models/hy4flash/stq_gemm_lt.hpp"
#include "models/hy4flash/stq_launches.hpp"
#include "models/hy4flash/stq_peer_prefill.hpp"
#include "models/hy4flash/vision_encoder.hpp"   // [vision]

#include <cuda_runtime.h>
#include <cublasLt.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <cstring>
#include <deque>
#include <memory>
#include <set>
#include <utility>
#include <string>
#include <thread>
#include <vector>
#include <condition_variable>
#include <mutex>

namespace basalt::models::hy4flash {

namespace bk = basalt::kernels;

class Session final : public model::BatchSession {
public:
    explicit Session(Hy4Model& m) : m_(m), g_(m.geo()) {}
    // session.cpp
    ~Session() override;
    bool init(std::string& err);
    bool init_card(int card, std::string& err);
    // session_bufs.cpp
    bool build_scratch(Scratch& sc, std::string& err);
    void adopt(Scratch& sc);
    bool make_bufs(Bufs& b, int R, std::string& err, uint64_t* count = nullptr);
    static bool vram_fits(uint64_t need, bool last_resort = false);
    void use(const Bufs& b);
    // session_prompt.cpp
    bool begin_prompt(int64_t pos, int total, std::string& err);
    bool open_prompt(int total, std::string& err, int forced_rows = 0, int max_rows = 0);
    bool open_prompt_both(int total, std::string& err);
    int prompt_opened_for_ = 0;   // the remaining-row hint big_ was opened for (0 when closed)
    void release_prompt();
    void release_prompt_card();
    void end_prompt() override;
    // The second card's STQ prefill workers (--gpu-mode peer, chunks of 64 rows or more): stq_peer_for(tl) is the
    // worker that computes tier layer tl's peer experts, or null without one; open_stq_peers opens them once the
    // prompt's buffers are open, close_stq_peers ends them before the buffers go.
    StqPeerPrefill* stq_peer_for(int tl) const;
    void open_stq_peers(int rows);
    void close_stq_peers();

    // The decode tier hits of the turn so far: the first kEarlyTokens tokens after a prompt and the rest, logged when the next
    // prompt starts (a turn that starts cold shows a low first share).
    static constexpr int kEarlyTokens = 32;
    int64_t turn_tokens_ = 0, turn_h0_ = 0, turn_l0_ = 0, early_h_ = 0, early_l_ = 0, late_h_ = 0, late_l_ = 0;
    // session_decode.cpp
    void turn_count(int n);
    void turn_report();

    // DFLY HOOK: --spec sets the window (DeepSeek's rule: 0 or 1 is plain decode), and the drafter's calls (dfly.hpp)
    int max_window() const override { return std::clamp(m_.spec(), 1, kMaxWindow); }
    bool copy_drafts() const override { return max_window() > 1; }
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;
    model::Result decode_window(const model::DecodeRequest& r) override;

    // ---- batch windows (docs/architecture/batching.md): several sessions' windows in one pass through the weights, on this
    // session's scratch and stream. Each conversation keeps its latent caches, rings, pooled keys, Engram history, drafter
    // context, logits and draws; the attention, the indexer and the Engram's lookups run per segment over its own state, the
    // rest over every row. The host places the experts between the layers' graphs, so the forward runs directly every window
    // (batch_captured false) and replays the card's graphs by row bucket. A window of more rows than a session's own runs on
    // the card's wide buffers, its experts asked of the tier once for all its rows.
    int batch_rows() const override { return m_.batch_rows(); }
    bool split_pipeline_draft_on_stage1() const override { return true; }
    uint64_t adapter_id(const std::string& name, bool& known) const override {
        return adapter::id_of(m_.adapters(), name, known);
    }
    bool adapter_decode_only(uint64_t id) const override { return adapter::decode_only_of(m_.adapters(), id); }
    void set_adapter(uint64_t id) override {
        adapter_ = m_.adapters() ? m_.adapters()->by_id(id) : adapter::Bank::kBase;
    }

protected:
    const char* batch_name() const override { return "hy4flash"; }
    int64_t batch_context() const override { return m_.context(); }
    model::BatchShared& batch_shared() override { return m_.batch_shared(); }
    // The batch's head rows, logits, picks and draws live on the head card (card 1 in a split): the driver syncs this
    // stream at the window's end and queues each session's take/draw on it, so it must be that card's stream, not the
    // leader's card-0 one.
    cudaStream_t batch_stream() const override { return split_ ? cs_[(size_t) m_.head_card()].stream : stream_; }
    bool batch_captured() const override { return false; }
    bool batch_ready() const override { return !rope_on_ && m_.diag_dump().empty(); }   // [vision] a picture's rotary table: in turn
    // session_batch.cpp
    bool batch_stage0_capable() const override;
    cudaStream_t batch_stream_stage0() const override { return split_ && card_ == 1 ? cs_[0].stream : stream_; }
    cudaStream_t batch_stream_stage1() const override {
        return split_ ? (card_ == m_.head_card() ? stream_ : cs_[(size_t) m_.head_card()].stream) : stream_;
    }
    bool batch_reserve(const model::DecodeRequest& r, std::string& err) override;
    bool batch_reserve_stage0(const model::DecodeRequest& r, std::string& err) override;
    bool batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key&, std::string& err) override;
    bool batch_forward(const model::BatchView& v, std::string& err) override;
    bool batch_forward_stage0(const model::BatchView& v, std::string& err) override;
    bool batch_forward_stage1(const model::BatchView& v, std::string& err) override;
    void batch_take(const model::BatchView& v, int i) override;
    const int32_t* batch_draw(const model::BatchView& v, int i, std::string& err) override;
    bool batch_end(std::optional<cudaError_t> synced) override;
public:
    // session_prompt.cpp
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) override;
    void images_done() override;
    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid grid,
                                     const model::PrefillCallbacks&) override;
    // session.cpp
    model::Result prepare() override;
    bool drafter_init(std::string& e);
    bool ensure_slot_active(std::string& err);
    void release_slot_state();
    void drop_solo_graphs();
    // This session's own windows replay graphs: it joins the few sessions that keep theirs, and the oldest of a full set
    // gives its graphs back.
    static constexpr size_t kSoloGraphOwners = 2;
    void own_solo_graphs();
    // session_state.cpp
    model::Result kv_back(int64_t positions) override;
    void kv_trim(int64_t positions) override;
    std::string kv_pool_line() const override;
    int kv_fits_after(int64_t positions, const ModelSession& freed) override;
    uint64_t kv_room_wanted(int64_t) override;
    void kv_room_take() override;
    // device bytes a sparse layer's pooled keys take a position (a key of idx_dim fp16 values per idx_pool positions)
    uint64_t pool_cell() const { return m_.pool_key_bytes(); }
    // the bytes of a sparse layer's pooled keys that `positions` positions back (the last, partial group's key past them is
    // never read: a group's key is written once its last position is)
    size_t pool_backed_bytes(int64_t positions) const { return (size_t) positions * (size_t) pool_cell(); }
    // store_card/load_card swap the active tier into cs_[card_]: the tier of the active card lives in tier_, the other
    // card's in cs_[other].tier. Never read cs_[card_].tier - it is empty while that card is current.
    core::ExpertTier* tier_of(int c) const {
        return (!split_ || c == card_) ? tier_.get() : cs_[(size_t) c].tier.get();
    }
    std::array<core::ExpertTier*, 2> tiers() const { return {tier_of(0), split_ ? tier_of(1) : nullptr}; }
    ExpertCounts expert_counts() const override;
    std::vector<CardExperts> experts_by_card() const override;
    double off_card_expert_share() const override;
    std::vector<CardKv> kv_by_card() const override;
    std::vector<CardKv> kv_unmapped_by_card() const override;
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    std::string info_words() const override;
    model::Result set_low_memory(bool low, int64_t& expert_slots) override;
    model::Result set_vram_reserve(int64_t mib, int64_t& expert_slots) override;

    // ---- conversations: the latent rows and pooled keys by position (save_cells / restore_cells), the rings by checkpoint
    // (running_state). A ring holds the last swa_ring() (window layers) or kRawRing (indexer rows) positions, so a checkpoint
    // at `pos` is intact while the session has not run more than kMaxRows rows past it.

    int cell_format() const { return static_cast<int>(m_.cache_format()); }
    size_t ring_bytes() const { return (size_t) m_.ring_bytes(); }
    size_t raw_bytes() const { return (size_t) m_.raw_bytes(); }
    size_t running_bytes() const override;
    int64_t checkpoint_lag_rows() const override { return kSwaStep; }
    model::Result running_state(int64_t pos, bool save, core::RunningState& st) override;
    model::Result running_restored(int64_t pos, const uint8_t*) override;
    size_t cells_bytes(int64_t positions) const override;
    bool copies_cells() const override { return true; }
    bool can_copy_cells_from(const model::ModelSession& from, int64_t positions) const override;
    model::Result copy_cells_from(model::ModelSession& from, int64_t positions) override;

    int64_t disk_row_cells() const override { return g_.idx_pool; }
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    // session_decode.cpp
    model::Result set_history(const int32_t* tokens, int64_t n) override;
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
private:
    friend struct Synthetic;
    // session_ops.cpp
    void* alloc(size_t bytes, bool& ok);
    bool adapts(int l, At at) const;
    void stage_batch_adapters(int R);
    void adapt(int l, std::initializer_list<std::pair<At, float*>> to, const float* x, int rows);
    void adapt_stream(int l, float* x, int rows);

    // a window layer's ring: its window and the rows a prompt step writes before they attend (kSwaStep: a slot's ring is its
    // largest piece of memory, and a decode window's rows or a batch segment's are fewer)
    int swa_ring() const { return g_.window + kSwaStep; }
    int max_cells(int l) const { return g_.swa[(size_t) l] ? g_.window : cells_stride_; }   // a row's cells in layer l
    bool f32() const { return m_.cache_f32(); }
    int elem() const { return f32() ? 4 : 2; }
    int sparse_row_bytes() const { return (int) m_.cache_row_bytes(); }
    void put_i32(int32_t* dst, const int32_t* src, size_t n);
    void put_f32(float* dst, const float* host_src, const float* dev_src, int64_t n);
    void q8_sc_reset();
    bool q8_ok(const DevTensor* w, int n_in, int n_out, int R) const;
    int q8_max_rows(int n_in) const;
    uint16_t* q8_sc_get(const DevTensor* w, int n_in, int n_out);
    void q8p_mmvq(const DevTensor* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols);
    static bool q8p_pair(const DevTensor* a, const DevTensor* b) {
        return a && b && a->q8_planes && b->q8_planes && a->q8_planes_base && a->q8_planes_base == b->q8_planes_base;
    }
    void q8p_mmvq_pair(const DevTensor* a, const DevTensor* b, const void* x_q8_1,
                       float* ya, int na, float* yb, int nb, int n_in, int ncols);
    void gemm(const DevTensor* w, const float* x, float* y, int n_in, int n_out, int R);
    void gemm_exl3(const DevTensor* w, const float* x, float* y, int n_in, int n_out, int R);   // a dense EXL3 (mul1) projection
    static constexpr int kExl3Q8Rows = 32;   // R at or above which a dense EXL3 projection takes the Q8 dequant + INT8 gemm path
    void heads_product(const DevTensor* w, const float* x, int x_head_stride, int x_tok_stride, int H, int rows, int k, int R, float* y);
    void gemm_mmq_q8(const DevTensor* w, const void* xq, float* y, int n_in, int n_out, int nb);
    void quant_n(int R);
    void gemm_n(const DevTensor* w, float* y, int n_out, int R);
    // A decode row's products (a session's window, or a batch window of any rows) take the single-row kernels' arithmetic; a
    // prompt chunk of more rows takes MMQ. The class, not the count, picks it: a row's bits are the same in any window.
    bool win(int R) const { return R <= kMaxWindow || !bsegs_.empty(); }
    const DevTensor* T(int l, const char* s) const { return m_.tensor(l, s); }
    const float* F(int l, const char* s) const { return (const float*) m_.tensor(l, s)->ptr; }
    MlaArgs mla_args(int heads, float base) const;

    // A batch window's segments while batch_forward runs (empty: the rows are this session's, at pos0..). The attention, the
    // indexer and the Engram run each segment over its own session's state; a row's position and history are its segment's.
    struct Seg {
        Session* s;
        int row0, rows;
        int64_t pos0;
        int head;
    };
    std::vector<Seg> bsegs_;
    std::vector<std::pair<Session*, int64_t>> batch_cells_;
    bool pipe_counted_ = false;
    bool wide_bufs_ = false;          // a batch window of more rows than a session's own runs on the cards' wide buffers
    float* bt_logits_ = nullptr;   // the logits the last head wrote (the head card's): a batch's sessions take their rows
    bool use_wide(int rows, std::string& err);
    bool make_wide(int card, std::string& err);
    template <class Fn>
    void each_seg(int64_t pos0, int R, Fn&& fn) {
        if (bsegs_.empty()) fn(Seg{this, 0, R, pos0, 0});
        else
            for (const Seg& sg : bsegs_) fn(sg);
    }
    // session_attention.cpp
    const Seg& seg_of(int t) const;
    int64_t row_pos(int64_t pos0, int t) const;
    const std::vector<int32_t>& row_hist(int t) const { return bsegs_.empty() ? hist_ : seg_of(t).s->hist_; }
    // session_attention.cpp
    uint8_t* ensure_kv_stage(size_t bytes);
    void release_kv_stage();
    bool attention(int l, int64_t pos0, int R, std::string& err, bool fuse_hc = false);

    // The attention of R rows in three phases: the query and key products (kQuery: no position in them), the cache rows, the
    // cells each row attends and the indexer (kCells: the positions), the attention over them and the output (kOutput: no
    // position). A decode window replays the first and last from graphs.
    static constexpr int kQuery = 1, kCells = 2, kOutput = 4, kAll = 7;
    static constexpr int kRaw = 8;   // with kOutput: leave the output projection un-normed in attn_raw_ (add_norm_hc_post norms it)
    static constexpr int kDevMeta = 16;   // with kCells on a sliding-window layer: the row spans from pos_d_ on the card (capturable)
    static constexpr int kAttend = 32;    // the attention over the cells alone (a batch runs it per segment, between its graphs)
    static constexpr int kTail = 64;      // with kOutput: the output alone, the attention over the cells already run
    bool attention_step(int l, int64_t pos0, int R, int step, std::string& err, int phases = kAll);

    // The indexer of sparse layer `l` for R rows at pos0..: the rows of the keys and the pooled keys of the groups they
    // complete; for the rows with more pools than it keeps, its selection into icells_.
    static constexpr int kIdxRows = 64;
    void indexer(int l, int64_t pos0, int R, bool selecting, const std::vector<int>& pools_of, std::string&);
    // session_engram.cpp
    bool engram(int l, int64_t pos0, int R, const int32_t* tokens, std::string& err);

    // Read one Engram layer ahead, so later lookups leave the first layer's reads at the front of the queue.
    struct Prefetch {
        std::vector<float> valid;
        std::vector<uint8_t> raw;    // the rows read here, in order
        std::vector<int> at;         // [row] its place in raw, or -1 - k for early_[k]
        ngram::PleReader::Ticket tk;
        bool issued = false, collected = false;
    };
    std::vector<Prefetch> pf_;
    int64_t pf_pos0_ = 0;
    int pf_R_ = 0;
    // Next prompt chunk's first Engram layer pre-issued while the current chunk finishes layers after its last Engram layer.
    Prefetch next_pf_;
    int64_t next_pf_pos0_ = 0;
    int next_pf_R_ = 0;
    int64_t next_chunk_pos0_ = 0;
    int next_chunk_R_ = 0;
    const int32_t* next_chunk_toks_ = nullptr;
    // Start the first Engram layer's reads as the drafter produces the anchor and each draft.
    // The verifier reuses a row only when the position, token and two preceding tokens match.
    struct EarlyRow {
        int64_t pos = 0;
        int32_t tok = 0, p1 = 0, p2 = 0;
        float valid = 1.f;
        std::vector<uint8_t> raw;    // [column][row bytes]
        ngram::PleReader::Ticket tk;
        bool collected = false;
    };
    std::vector<EarlyRow> early_;
    int64_t early_pos_ = -1;         // the window the drafter is making
    int32_t early_tok_[kMaxWindow] = {};

    // A prompt chunk of kRingRows rows or more routes to every expert of every layer, so the next layer's experts do not wait for
    // its router: all of a layer's experts are copied into one of two slots of the ring while the layer before it computes.
    static constexpr int kRingRows = 1024;
    static constexpr int kShortChunk = 1024;  // the largest chunk of a short prompt, which keeps the card's expert slots
    static constexpr int kRingMinExperts = 64;
    bool lent_ = false;                       // the open prompt lent the tier's slots
    uint8_t* ring_ = nullptr;
    int ring_cap_ = 0;                        // experts per ring slot (<= g_.n_expert)
    std::vector<int32_t> ring_pos_[2];        // [slot][expert] -> packed slot index in ring_, or -1
    cudaEvent_t ring_copied_[2] = {nullptr, nullptr}, ring_done_[2] = {nullptr, nullptr};
    int ring_layer_[2] = {-1, -1};
    bool ring_done_flag_[2] = {true, true};
    bool ring_ok_[2] = {false, false};
    std::thread ring_thr_;
    std::mutex ring_m_;
    std::condition_variable ring_cv_;
    std::deque<std::pair<int, int>> ring_q_;   // (tier layer, CUDA device)
    bool ring_stop_ = false, ring_busy_ = false;
    // session_ring.cpp
    bool layer_zero_copy(const ExpertLayer& el) const;
    bool all_layers_zero_copy() const;
    bool all_card_layers_exl3() const;
    size_t expert_past() const;
    size_t expert_ring_bytes(int cap) const { return 2 * (size_t) cap * stride_ + expert_past(); }
    size_t expert_ring_bytes() const { return expert_ring_bytes(g_.n_expert); }
    int ring_target_cap(int R) const;
    bool ring_open(int want_cap = 0, bool allow_shrink = false);
    void ring_worker(int dev);
    void ring_wait_idle();
    void ring_join();
    void ring_close();
    bool ring_copy(int tl);

    // Experts only the pack holds (a pack larger than RAM): read through core::FileReads into two pinned buffers of kStageExperts
    // blobs and copied to the card on `s`. One buffer fills while the other's copies run; a buffer is refilled once its copies
    // landed. Ring threads and the main thread take the buffers one at a time: file_mu_ is held while a batch is out (an STQ
    // layer's whole pack share, moe_prompt_stq). A file that refuses direct reads is read through its cache by FileReads
    // itself, so file_open fails only without the RAM or the thread, and the prompt with it.
    core::FileReads file_reads_;
    uint8_t* file_host_[2] = {};
    cudaEvent_t file_copied_[2][2] = {};   // [card][buffer]: an event may only be recorded on a stream of its own card
    int file_next_ = 0;
    std::mutex file_mu_;
    std::atomic<int64_t> n_stage_file_{0};
    std::atomic<double> t_file_ms_{0};   // the time the launches stood waiting for the reads, not the reads' own
    bool file_open(std::string& err);
    void file_close();
    int file_card() const;
    int file_buffer(int card, std::string& err);
    bool file_fence(int card, int h, cudaStream_t s, std::string& err);
    bool copy_from_file(int tl, const std::vector<std::pair<int, uint8_t*>>& to, cudaStream_t s, std::string& err);
    void ring_start(int tl, int R);
    bool ring_ready(int tl, int R);
    void ring_ahead(int l, int R);

    // A short chunk's experts the CPU computes: their jobs, (token, slot) pairs in row order, and the thread that runs them.
    static constexpr int kCpuRows = 8;          // a RAM expert with this few rows in a short chunk may go to the CPU
    static constexpr int kCpuMaxRows = 1024;    // the most rows the CPU takes of a layer
    // The split's prices (prefill::cpu_take): the CPU's expert-weight read rate per pool worker, and the share of its link's
    // rate at which the main card stages and runs RAM experts.
    static constexpr double kCpuWorkerBytesPerMs = 2.67e6, kCpuMsPerRow = 0.006, kCardLinkShare = 0.85;
    double link_bytes_ = -1;   // the main card's link (NVML), read once
    prefill::CpuBusRates cpu_rates();
    struct CpuShare {
        std::vector<kernels::cpu::ExpertJobMulti> jobs;
        std::vector<int32_t> pair, act_tokens;
        int64_t at = 0;
        double ms = 0;   // the thread's time
        std::thread th;
        void join() {
            if (th.joinable()) th.join();
        }
        ~CpuShare() { join(); }
    };
    float *cpu_rows_ = nullptr, *d_cpu_rows_ = nullptr, *cpu_x_ = nullptr;   // mapped/pinned: the CPU's output rows, a short chunk's latent rows
    uint8_t* cpu_act_ = nullptr;                                             // the latent rows quantised for the CPU's products
    bool plan_cpu(int tl, int R, const std::vector<int32_t>& by_off, const std::vector<int32_t>& by_pairs, std::vector<int>& used, CpuShare& s, std::string& err);
    prefill::PeerShare::Layer share_layer(int tl) const;
    // Of tier layer `tl`'s experts with rows[e] rows each, those the second card computes: its own, and the RAM ones (highest
    // ids first) its link and products price lower than the main card's (ExpertTier::peer_take).
    // In a ringed chunk of `tokens` rows the main card's link reads ahead while the layer's attention runs (kPreRouteCycles a token).
    static constexpr double kPreRouteCycles = 1.7e6;   // main card SM-cycles a row takes in a layer before its routing (measured)
    std::vector<uint8_t> away_of(int tl, const std::vector<int64_t>& rows, int tokens = 0) const;
    std::vector<uint8_t> plan_away(int tl, const std::vector<int32_t>& by_off) const;
    void prepare_away(int tl, int R);
    void stage_away(int tl);
    std::vector<std::vector<uint8_t>> away_;
    int64_t n_stage_dev_ = 0, n_stage_bus_ = 0, n_stage_peer_ = 0, n_cpu_exp_ = 0;   // a prompt's staged experts by source, its CPU experts
    std::atomic<double> t_cpu_run_ms_{0};
    double t_cpu_wait_ms_ = 0, t_peer_wait_ms_ = 0, t_gpu_wait_ms_ = 0;
    int64_t n_peer_rows_ = 0, n_cpu_rows_ = 0;   // a prompt's expert rows the second card and the CPU computed   // [tier layer] the experts the second card computes in this chunk (ringed)
    // session_engram.cpp
    void issue_engram_layer(size_t e);
    void prefetch_next_chunk_engram();
    void drain_next_engram();
    void prefetch_engram(int64_t pos0, int R);
    void drain_prefetch();
    void issue_early(int64_t pos, int32_t tok, int32_t p1, int32_t p2);
    void early_window(int32_t anchor, int64_t pos);
    void early_draft_row(int j, int32_t tok);
    void settle_early();
    bool engram_step(int l, int64_t pos0, int R, const int32_t* tokens, std::string& err, int off = 0);
    // session_moe.cpp
    bool ffn(int l, int R, std::string& err, bool fuse_tail = false);
    // What a card's expert tier leaves free beside its slots.
    static core::ExpertTier::Reserve tier_reserve() { return expert_tier_reserve(); }
    bool ensure_tier_staging(std::string& err);
    bool ensure_tier(std::string& err);
    bool moe(int l, int R, std::string& err, bool fuse_tail = false);
    bool warm_routes_ = false;
    std::vector<int> warm_ids_;
    bool warm_experts(int tl, int rows, std::string& err);
    // The host may still be reading this layer's hint as the card publishes the next.
    // Alternate the unused tail of the mapped id buffer and the two prompt events.
    static int hint_offset(int tl) {
        static_assert(kLookupK >= 3 * kSoloK);
        return (1 + (tl & 1)) * kSoloK;
    }
    cudaEvent_t hint_event(int tl) const { return (tl & 1) ? ids_done_ : ids_ev_; }
    void moe_router(int l, int R, int32_t* ids, float* weights, bool lossy);
    void moe_head(int l, int R, bool prompt);
    void moe_tail(int l, int R);

    // ---- CUDA graphs of a decode window's layers: the stretches with no position in them, captured once per layer and row
    // count and replayed (the launches of a token were ~2,200 one by one, and the host's launch rate set the pace).
    std::vector<cudaGraphExec_t> gx_;   // [(R - 1) * n_layers * 3 + l * 3 + part]: this session's own windows' (its caches)
    bool graphs_ = false;               // this run_rows replays them (a decode window, no dumps, no picture)
    template <class Fn>
    bool replay(int l, int R, int part, Fn&& body, std::string& err) {
        if (gx_.empty()) own_solo_graphs();
        return replay_in(gx_, kMaxWindow, l, R, part, body, err);
    }
    // a batch window's row count rounded up to its graphs' bucket: its own rows up to a session's window, then multiples of 8
    // (the rows past the window's run the graphs' row-wise kernels and are never read)
    static int bucket(int R) { return R <= kMaxWindow ? R : (R + kMaxWindow - 1) / kMaxWindow * kMaxWindow; }
    template <class Fn>
    bool replay_in(std::vector<cudaGraphExec_t>& set, int max_rows, int l, int R, int part, Fn&& body, std::string& err) {
        if (set.empty()) set.assign((size_t) max_rows * g_.n_layers * 3, nullptr);
        cudaGraphExec_t& ex = set[((size_t) (R - 1) * g_.n_layers + l) * 3 + part];
        if (!ex) {
            // instantiating can wait for the card, and any pending MoE group (CPU experts, peer, or file reads) leaves
            // the card spinning on its word: join it before capturing
            if (pend_.on && !join_moe(err)) return false;
            if (cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
                err = "cannot begin a graph capture";
                return false;
            }
            {
                bk::PdlScope pdl(true, /*first_plain=*/true);
                body();
            }
            cudaGraph_t g = nullptr;
            const cudaError_t ce = cudaStreamEndCapture(stream_, &g);
            const cudaError_t ci = ce == cudaSuccess ? cudaGraphInstantiateWithFlags(&ex, g, 0) : ce;
            if (g) cudaGraphDestroy(g);
            if (ci != cudaSuccess) {
                ex = nullptr;
                err = std::string("graph capture: ") + cudaGetErrorString(ci);
                return false;
            }
        }
        return core::window_sync::timed_graph_launch(ex, stream_) == cudaSuccess || (err = "a graph launch failed", false);
    }
    bool layer_replayed(int l, int64_t pos0, int R, const bk::HcPlainArgs& hc, std::string& err);
    bool layer_batched(int l, int64_t pos0, int R, const bk::HcPlainArgs& hc, std::string& err);
    bool fp4_bufs_fit(int R) const;
    bool layer_fp4_prompt(int l, int R) const;
    bool fp4_all_main(int l, int R) const;
    // session_moe_prompt.cpp
    void moe_prompt_fp4(int l, int tl, int R, const kernels::NativeExpertLayout& lay, const uint8_t* const* ptrs, bool ringed);
    bool moe_prompt(int l, int tl, int R, const kernels::NativeExpertLayout& lay, std::string& err);
    bool moe_prompt_stq(int l, int tl, int R, std::string& err);
    void publish(int g0, int G);
    bool await_ids(std::string& err);

    // While a layer's weighted sum waits for the CPU's and the second card's rows, the card's memory idles once its own experts
    // are done. Read the next layer's attention gate, query expansion and output weights into L2 in order of use, up to
    // kReadAheadBytes. The final layer reads the vocabulary head. The requests stop once the wait is over.
    static constexpr uint64_t kReadAheadBytes = 80ull << 20;
    void read_ahead(int l, uint32_t word, cudaStream_t st);
    bool moe_group(int l, int tl, const kernels::NativeExpertLayout& lay, int g0, int G, std::string& err);
    template <class Put>
    bool moe_rows(int l, int tl, const kernels::NativeExpertLayout& lay, int g0, int G, std::string& err);
    // Host room for a plan put_words copies into its launch's parameters (reused by the next plan).
    std::vector<uint64_t> put_room_;
    void* put_host(size_t bytes);
    std::vector<int16_t> slot_of_;   // [expert + 1] its place in the window's distinct experts while a group is planned, else -1
    void joiner_loop();
    bool join_moe(std::string& err);
    // session_run.cpp
    bool join_body(std::string& err);
    bool run_rows(const int32_t* tokens, int R, int64_t pos0, int head_rows, std::string& err);
    bool run_rows_impl(const int32_t* tokens, int R, int64_t pos0, int head_rows, std::string& err);
    bool run_body(const int32_t* tokens, int R, int64_t pos0, int head_rows, std::string& err);
    bool run_layers_range(const int32_t* tokens, int R, int64_t pos0, int l_lo, int l_hi, std::string& err);
    bool run_body_stage0(const int32_t* tokens, int R, int64_t pos0, std::string& err);
    bool run_body_stage1(const int32_t* tokens, int R, int64_t pos0, int head_rows, std::string& err);
    bool hand_off_out(int R, std::string& err);
    bool hand_off_in(int R, int64_t pos0, std::string& err);
    bool hand_off(int R, int64_t pos0, std::string& err);

    // Backs the conversation's memory on every card for `positions` positions from the card's KV pool: refused, with nothing
    // changed, when a pool is short (grow_failed_). When a card is full (the expert tier holding the rest), the tier gives
    // back its spare slots and the mapping is tried again, then lends all its slots and takes back what is left once the
    // caches have grown (as DeepSeek's caches do). A frozen tier keeps its slots: the card's room is refused instead (the
    // scheduler preempts or waits), so the placement stays the start's.
    bool grow_failed_ = false;         // the last ensure_positions found no room in a pool (a refusal: nothing was run past `backed_`)
    bool grow_host_pressure_ = false;  // ...specifically because host-VMM RAM was short (cannot be relieved by lending VRAM experts)
    bool ensure_positions(int64_t positions, std::string& err);
    void sync_rope(int64_t pos);
    int64_t text_rope(int64_t pos) const;
    void place_rope(int64_t pos0, int R);

    // diagnostic: a layer whose inner tensors are dumped (the first three)
    bool diag(int l) const { return !m_.diag_dump().empty() && l < 3; }
    // session_decode.cpp
    void diag_sync();
    void dump(const std::string& name, const float* d, int64_t n);
    core::HeadRows head_rows() const { return {logits_, stream_, d_hist_, history_len_}; }   // on the head card
    bool pick(const model::DecodeRequest& r, int t0, int rows, std::string& err);
    bool draw(const model::DecodeRequest& r, int t0, int rows, cudaStream_t st, std::string& err);

    Hy4Model& m_;
    const Geometry& g_;
    cudaStream_t stream_ = nullptr;
    cudaEvent_t ev_ = nullptr, eng_ev_ = nullptr;
    std::vector<void*> bufs_, pinned_;
    std::vector<void*>* alloc_to_ = &bufs_;   // where alloc keeps what it gives: the session's, or the shared scratch's while that is built
    std::vector<void*>* pin_to_ = &pinned_;
    std::shared_ptr<Scratch> sc_;
    float *X_ = nullptr, *Xn_ = nullptr, *coef_ = nullptr, *hcws_ = nullptr;
    float *e_ = nullptr, *cur_ = nullptr, *xn_ = nullptr, *attn_ = nullptr, *attn_raw_ = nullptr, *mlp_ = nullptr, *mlp2_ = nullptr, *fin_ = nullptr;
    float *qa_ = nullptr, *qan_ = nullptr, *q_ = nullptr, *kvraw_ = nullptr, *qabs_ = nullptr, *qcur_ = nullptr, *olat_ = nullptr, *vout_ = nullptr, *gate_ = nullptr;
    float *ik_ = nullptr, *ikn_ = nullptr, *ivt_ = nullptr, *igt_ = nullptr, *iq_ = nullptr, *iw_ = nullptr, *iscore_ = nullptr;
    int32_t *iidx_meta_ = nullptr, *icells_ = nullptr, *meta_d_ = nullptr, *meta_h_ = nullptr;
    int32_t* pos_d_ = nullptr;   // a decode window's first position on the card (swa_meta reads it)
    int32_t* pos_h_ = nullptr;   // its pinned host copy (a window ends synchronized, so the last copy has read it)
    void* attw_ = nullptr;   // the chunked attention's workspace
    void* exl3_scratch_ = nullptr;   // the dense EXL3 projections' transformed activations and inner products
    size_t exl3_scratch_bytes_ = 0;
    void* exl3_q8_ = nullptr;        // the dense EXL3 prompt path's dequantized Q8 planes (codes + fp16 scales)
    size_t exl3_q8_bytes_ = 0;
    int cells_stride_ = 0, rows_ = 0, arows_ = 0, steps_ = 0, max_heads_ = 0;
    static constexpr size_t kStageInts = (size_t) 4 << 20;   // the mapped staging of a prompt's small inputs
    int32_t *stage_h_ = nullptr, *stage_d_ = nullptr, *bounds_tab_ = nullptr;   // stage_*: the card's scratch's
    Bufs big_;   // a window's row buffers, and a prompt chunk's while one runs
    float *gu_ = nullptr, *h_ = nullptr, *rlog_ = nullptr, *rw_ = nullptr;
    int32_t* ids_ = nullptr;
    float *xlat_ = nullptr, *lat_out_ = nullptr, *moe_out_ = nullptr, *sh_ = nullptr, *logits_ = nullptr, *lp_ = nullptr, *erows_ = nullptr, *ekv_ = nullptr, *evalid_ = nullptr;
    int32_t* pick_ = nullptr;
    int32_t* pick_h_ = nullptr;   // pinned: a batch draw's picks, read after the batch's sync
    struct Stage {
        uint8_t* blobs = nullptr;
        int32_t *tok = nullptr, *bounds = nullptr;
        const void **w_gu = nullptr, **w_dn = nullptr;
        cudaEvent_t copied = nullptr, done = nullptr;
    } stage_[2];
    Stage stq_stage_[2];   // the prompt STQ path's blob staging: its own slots (copy_ and the ring's are not shared)
    cudaStream_t copy_ = nullptr, ids_st_ = nullptr;
    cudaEvent_t ids_ev_ = nullptr, ids_done_ = nullptr, h_done_[2] = {nullptr, nullptr};
    size_t stride_ = 0;
    uint64_t launch_ = 0;
    float* pair_rows_ = nullptr;
    int32_t *pair_map_ = nullptr, *pair_ident_ = nullptr;
    void *xq1_ = nullptr, *xq2_ = nullptr;
    basalt::prefill::mmq::Context mmq0_;   // the MMQ context bound to card 0 (the current one at construction)
    std::unique_ptr<basalt::prefill::mmq::Context> mmq1_;   // card 1's (split): bound to it at init
    basalt::prefill::mmq::Context* mmq_ = &mmq0_;
    std::set<std::pair<int, int>> loaded_;   // (type + 100 x card, rows) the MMQ tiles are loaded for: a tile must be
                                             // loaded in every card's context at least once
    bool big_bufs_ = false;   // the row buffers in use are big_'s (a prompt chunk), not the decode ones
    int tier_lo_c_ = 0, tier_n_c_ = 0;   // the current card's tier span: tl = l - tier_lo_c_, count tier_n_c_
    void *mmq_xq_ = nullptr, *xq_lat_ = nullptr, *xq_xn_ = nullptr;
    uint16_t* q8_sc_t_ = nullptr;
    size_t q8_sc_cap_ = 0, q8_act_bytes_ = 0;
    static constexpr int kQ8ScCache = 8;
    struct Q8ScEntry { const DevTensor* w = nullptr; uint16_t* sc_t = nullptr; };
    Q8ScEntry q8_sc_cache_[kQ8ScCache] = {};
    int q8_sc_n_ = 0;
    size_t q8_sc_at_ = 0;
    int xq_n_type_ = -1;
    bool xq_n_q8p_ = false;
    int32_t *hid_pin_ = nullptr;
    bool prompt_pinned_ = false;   // the pinned prompt staging is in use (every expert on the main card)
    int32_t *h_tok_[2] = {nullptr, nullptr}, *h_bnd_[2] = {nullptr, nullptr}, *h_map_[2] = {nullptr, nullptr};
    const void **h_w_gu_[2] = {nullptr, nullptr}, **h_w_dn_[2] = {nullptr, nullptr};
    size_t gu_bytes_ = 0, h_bytes_ = 0, pair_rows_bytes_ = 0;
    int32_t *fp4_bounds_ = nullptr, *fp4_tile_off_ = nullptr, *fp4_blk_off_ = nullptr;
    int32_t *fp4_tok_ = nullptr, *fp4_dst_ = nullptr, *fp4_exp_ = nullptr;
    void* fp4_sort_scr_ = nullptr;
    float *fp4_gsx_ = nullptr, *fp4_gsh_ = nullptr;
    unsigned long long *fp4_blobs_[2] = {nullptr, nullptr}, *h_fp4_blobs_[2] = {nullptr, nullptr};
    int32_t *mmq_ident_ = nullptr, *heads_ids_ = nullptr, *heads_bounds_ = nullptr;
    void* xq_n_ = nullptr;   // quant_n
    void *q8_ = nullptr, *ex_xq_ = nullptr, *ex_scr_ = nullptr, *ex_plan_ = nullptr, *ex_plan2_ = nullptr;
    float* ex_rows_ = nullptr;
    // the STQ / EXL3 prompt path (the card's scratch's, adopt): the FP16 dequant ring, the fused path, the gate/up
    // intermediate, and the stream and events that overlap them
    uint16_t *stq_dq_gu_[kStqDqSlots] = {}, *stq_dq_dn_[kStqDqSlots] = {};
    void *stq_gu_ = nullptr, *stq_fused_scr_ = nullptr;
    void* stq_pair1_scr_ = nullptr;
    int64_t stq_pair1_cap_rows_ = 0;
    int stq_pair1_max_group_ = 0;
    StqFusedPlan *stq_fused_plan_ = nullptr, *h_stq_fused_plan_ = nullptr;
    cudaStream_t stq_dq_stream_ = nullptr;
    cudaEvent_t stq_dq_done_[kStqDqSlots] = {}, stq_dq_free_[kStqDqSlots] = {};
    uint16_t* stq_x_f16_ = nullptr;   // the chunk's latent rows in FP16 (the prompt's buffers, adopt)
    uint8_t* stq_batch_blobs_[2] = {nullptr, nullptr};
    // the EXL3 routed-expert MXFP8 prompt batch (the card's scratch's, adopt): weight blocks, guard rows, activation
    // planes, and the small device tables with their pinned host twins
    void *stq_mx_w_ = nullptr, *stq_mx_gact_ = nullptr, *stq_mx_uact_ = nullptr, *stq_mx_hact_ = nullptr;
    float* stq_mx_z_ = nullptr;
    const unsigned long long* stq_mx_blobs_[bk::kStqMxSlots] = {};
    const int32_t *stq_mx_bounds_[bk::kStqMxSlots] = {}, *stq_mx_blkoff_[bk::kStqMxSlots] = {};
    unsigned long long* h_stq_mx_blobs_[bk::kStqMxSlots] = {};
    int32_t *h_stq_mx_bounds_[bk::kStqMxSlots] = {}, *h_stq_mx_blkoff_[bk::kStqMxSlots] = {};
    cudaEvent_t stq_mx_done_[bk::kStqMxSlots] = {};
    int stq_mx_slot_ = 0;
    int32_t* stq_tok_h_[2] = {nullptr, nullptr};   // the prompt's pinned staging of the launches' token rows (adopt)
    uint32_t* stq_v8_h_[2] = {nullptr, nullptr};   // the prompt's pinned staging of the v8 plans (adopt)
    int64_t stq_v8_max_rows_ = 0;   // the largest grouped batch whose scratch fits gu
    float *h_x_ = nullptr, *d_x_ = nullptr, *h_rows_ = nullptr, *d_rows_ = nullptr, *h_e_ = nullptr, *h_evalid_ = nullptr;
    float *d_e_ = nullptr, *d_evalid_ = nullptr;
    uint8_t *eraw_ = nullptr, *h_eraw_ = nullptr, *d_eraw_ = nullptr;
    const std::function<void(int)>* prefill_live_ = nullptr;
    int prefill_t0_ = 0, prefill_n_ = 0;
    std::vector<int32_t> hid_, by_off_, by_cur_, by_pairs_, map_h_, tok_buf_, bounds_buf_;
    const float** rowptr_d_ = nullptr;
    const float** h_rowptr_ = nullptr;
    WindowPlan* h_plan_ = nullptr;
    float* h_rw_ = nullptr;
    int32_t *h_ids_ = nullptr, *d_ids_ = nullptr;
    uint32_t *h_words_ = nullptr, *d_words_ = nullptr;   // the card's scratch's doorbell (Scratch::h_words)
    // the L2 read-ahead during a MoE layer's wait (read_ahead): its stream, the event it starts behind, the mark it stops at
    // (device: the last word the weighted sum's wait saw) and each layer's ranges
    cudaStream_t ra_st_ = nullptr;
    cublasLtHandle_t stq_lt_ = nullptr;   // the STQ prompt path's FP16 GEMMs (this card's, init_card)
    uint64_t stq_stage_seq_ = 0, stq_dq_seq_ = 0;   // the prompt STQ path's staging and dequant ring slots' sequence
    cudaEvent_t ra_ev_ = nullptr;
    uint32_t* ra_mark_ = nullptr;
    std::vector<L2Ranges> ra_;
    // the joiner thread (moe_group hands it a group's CPU and second-card share; join_moe waits for its result)
    bool use_joiner_ = true;
    bool use_graphs_ = true;
    int adapter_ = adapter::Bank::kBase;   ///< this conversation's adapter (set_adapter)
    bool adapted_ = false;                 ///< current forward has any active adapter row
    core::ExpertTier* lossy_ = nullptr;   ///< in a decode window with --route-tail-skip / --route-prior on: the tier
    std::thread joiner_;
    std::mutex jm_;
    std::condition_variable jcv_;
    bool jwork_ = false, jstop_ = false, jok_ = true;
    std::atomic<bool> jdone_{true};
    std::string jerr_;
    // the group whose CPU and second-card share is still running (join_moe ends it)
    struct Pending {
        bool on = false, cpu = false, reading = false, peer_raised = false, joiner = false;
        int tl = 0;
        uint32_t word = 0;
        core::PeerExperts* peer = nullptr;
        // the tier, the stream and the doorbell the layer ran on, as they were at the dispatch: the joiner runs the body while
        // this thread may already have swapped to the other card (set_card trades them), and `pend_card_` binds its device
        core::ExpertTier* tier = nullptr;
        cudaStream_t stream = nullptr;
        uint32_t* words = nullptr;
        core::ExpertTier::Lookup lk;
        int start[core::ExpertTier::kMaxK + 1];   // the group's distinct experts' entries (CSR): token tok[j], output row row[j]
        int tok[kLookupK], row[kLookupK];
        void reset() {
            on = cpu = reading = peer_raised = joiner = false;
            tl = 0;
            word = 0;
            peer = nullptr;
            tier = nullptr;
            stream = nullptr;
            words = nullptr;
            lk = core::ExpertTier::Lookup{};
        }
    } pend_;
    std::shared_ptr<core::ExpertTier> tier_;
    // the second card's STQ prefill workers (--gpu-mode peer), indexed by peer card (open_stq_peers)
    std::vector<std::unique_ptr<StqPeerPrefill>> stq_peers_;
    std::vector<uint8_t*> cache_;   // a sparse layer's rows in the --kv format, a window layer's fp16
    std::vector<float*> ival_, igate_;
    std::vector<uint16_t*> ipool_;   // fp16 pooled keys
    DflyHook dfly_;   // DFLY HOOK

    // ---- --gpu-mode split: two cards, the layers split at cut_ -----------------------------------------------
    // Card 0 runs the embedding, the vision and the layers [0, cut_), card 1 the layers [cut_, n_layers) with the output
    // head, the logits, the sampling and the drafter. One call's layers run in order, so a card is only ever the one the
    // host queues on: `card_` names it, and set_card trades every piece of card-bound state - the streams and events,
    // the forward scratch and the row buffers, the expert tier and its ring, the head products - and makes that card
    // current, so every launch runs on the device that owns the buffers it reads. Everything else is host state, or
    // per-layer state both cards index by the global layer.
    struct CardState {
        cudaStream_t stream = nullptr, copy = nullptr, ids_st = nullptr, ra_st = nullptr;
        cudaEvent_t ev = nullptr, eng_ev = nullptr, ra_ev = nullptr, ids_ev = nullptr, ids_done = nullptr, h_done[2] = {nullptr, nullptr};
        cublasLtHandle_t stq_lt = nullptr;   // the STQ prompt's FP16 GEMMs (made on this card)
        uint64_t stq_stage_seq = 0, stq_dq_seq = 0;   // the staging and dequant ring slots' sequence counters
        std::shared_ptr<Scratch> sc;
        std::shared_ptr<core::ExpertTier> tier;
        Stage stage[2];
        Stage stq_stage[2];   // the prompt STQ path's blob staging slots
        uint32_t* ra_mark = nullptr;
        int32_t* rope_dev = nullptr;   // [vision] the 3-D rotary table, per card
        float *fin = nullptr, *logits = nullptr, *lp = nullptr;   // the head card's window products
        int32_t *pick = nullptr, *pick_h = nullptr;
        float *h_x = nullptr, *h_rows = nullptr, *d_x = nullptr, *d_rows = nullptr;   // the tier's staging, per card
        int* d_hist = nullptr;                       // the sampler's history, on the head card
        size_t d_hist_len = 0;
        basalt::prefill::mmq::Context* mmq = nullptr;
        core::ExpertTier* lossy = nullptr;
        bool lent = false;
        int tier_lo = 0, tier_n = 0;   // the MoE layers this card's tier covers: its tl is the global l - tier_lo
        std::vector<std::vector<uint8_t>> away;   // the ring's away set, per tier layer
        Bufs big;   // this card's chunk buffers (both cards open the same row count, so the chunks run in lockstep)
        // the expert ring: its bytes, its two slots and what they are doing
        uint8_t* ring = nullptr;
        int ring_cap = 0;
        std::vector<int32_t> ring_pos[2];
        cudaEvent_t ring_copied[2] = {nullptr, nullptr}, ring_done[2] = {nullptr, nullptr};
        int ring_layer[2] = {-1, -1};
        bool ring_ok[2] = {false, false};
        uint8_t* kv_stage = nullptr;   // prompt-only VRAM staging for one sparse layer's host-VMM latent KV rows
        size_t kv_stage_cap = 0;
    };
    std::array<CardState, 2> cs_;
    int card_ = 0;        // the card the next launch is queued on (always 0 without a split)
    int cut_ = 0;         // the first layer card 1 runs (0 without a split)
    bool split_ = false;
    int pend_card_ = 0;   // the card the layer with a pending MoE ran on (its joiner binds to that device)

    // The X of the last layer card 0 ran, handed to card 1's first layer through pinned host memory (a GeForce pair has
    // no peer access): two slots, so the next chunk's copy-out needs no wait for this one's copy-in.
    Handoff hand_;
    // session.cpp
    void store_card(CardState& a);
    void load_card(CardState& b);
    void set_card(int to);
    // Runs one call on card `to` and restores the previous one when it ends (the entry points that touch the head card's
    // logits, sampler or drafter, and the per-layer loops over both cards' caches).
    struct ToCard {
        Session& s;
        int was;
        ToCard(Session& s, int to) : s(s), was(s.card_) { s.set_card(to); }
        ~ToCard() { s.set_card(was); }
    };
    bool active_state_ = false;            // the slot's drafter is made (its pooled memory backs with its first position)
    std::array<core::PooledKv, 2> pk_;     // each card's caches and slot state, backed from the card's KV pool
    int64_t backed_ = 0;   // positions every card's memory is backed for
    int64_t cells_valid_ = 0;
    std::vector<int32_t> hist_, picks_;
    core::HeadDraws draws_;                // the request's bias and the requests on the head rows, on the head card
    int* d_hist_ = nullptr;
    size_t d_hist_len_ = 0;
    int history_len_ = 0;
    bk::SamplerParams sampling_;
    // [vision]
    bool vis_shrunk_ = false;            // the image encoder took the slots beside the base arena
    bool vis_lent_ = false;              // ... and every slot the tier lends
    RopeTrack rope_;
    int32_t* rope_dev_ = nullptr;
    int64_t rope_uploaded_ = 0;
    int32_t* rope_pin_ = nullptr;   // the split: pinned staging of the rope table, so both cards' copies never wait on a busy stream
    size_t rope_pin_n_ = 0;         // ... its size in int32 entries (3 per position)
    bool rope_on_ = false;               // a picture has been fed: the kernels read the rotary table
    const float* emb_rows_ = nullptr;    // the embeddings of the rows being run, in place of the tokens'
    int32_t img_start_ = 0;              // the first position of the block being fed
    int img_nx_ = 1, img_j_ = 0;         // its columns (newline included) and the row of its first run row
    int last_rows_ = 0;
    // prompt timing (host wall time at the sync points): the work queued before a layer's MoE, the MoE itself, the Engram's reads
    double t_pre_ms_ = 0, t_moe_ms_ = 0, t_eng_ms_ = 0, t_build_ms_ = 0, t_issue_ms_ = 0, t_att_ms_ = 0, t_ffn_ms_ = 0;
    double t_eng_read_ms_ = 0, t_eng_norm_ms_ = 0;
    std::atomic<double> t_ring_ms_{0};
    static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
};

}  // namespace basalt::models::hy4flash
