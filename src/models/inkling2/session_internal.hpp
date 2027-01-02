// src/models/inkling2/session_internal.hpp - one conversation of Inkling 2: its caches (a window ring per sliding-window visit, a
// position per cell for the full-attention visits, the short convolutions' rings) and the forward of a decode window,
// replayed from a CUDA graph per window shape.
//
// A token visits 48 layer applications: the prelude (layers 0..5), the loop's core (6..17) three times, the coda
// (18..23). Each visit has its own caches. A layer's inputs are block-attention mixes of the finished blocks and the
// partial sum; in the loop's later passes they also take a message read from the previous pass through gated controllers.
// A row's result does not depend on the other rows of its call: the products take 8 rows at most per launch with the
// single-row reduction order, the attention and the glue run a block per row (or row and head), the experts per (row,
// slot) entry. The positions and tokens are read on the card, and the attention's launch bound (a power of two of keys)
// only sizes its grid. With a spill, the experts in RAM run on the CPU beside the card's (cpu_experts.hpp): the layers that
// have any are part of a window's shape, and the window's captured graph queues their CPU work too.
//
// The layer split (model.hpp card_of): the second card runs its layers' visits on its own scratch and streams, and a window
// crosses between the cards where walk.hpp's split_walk says, the row buffers the next card reads going through page-locked
// RAM (consumer cards have no peer access). The whole window, both cards' launches and the crossings, is one graph.
#pragma once

#include "basalt/core/cell_copy.hpp"
#include "basalt/platform/clock.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/graph.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/program/expert_spill.hpp"
#include "models/inkling2/caches.hpp"
#include "models/inkling2/cpu_experts.hpp"
#include "models/inkling2/dspark.hpp"   // DSPARK HOOK
#include "models/inkling2/expert_map.hpp"
#include "models/inkling2/fill_drain.hpp"
#include "models/inkling2/model.hpp"
#include "models/inkling2/plan_charge.hpp"
#include "models/inkling2/prompt.hpp"
#include "models/inkling2/walk.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::inkling2 {

class Session;

namespace session_detail {

namespace bk = basalt::kernels;

// A card with less L2 than this loses more to the guessed experts' prefetch (it evicts the core layers' attention and
// projection working set from L2) than the prefetch saves; such a card leaves the guess out.
constexpr int kGuessPrefetchMinL2 = 64 << 20;

inline bool guess_prefetch_fits(int device) {
    int l2 = 0;
    return cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device) == cudaSuccess && l2 >= kGuessPrefetchMinL2;
}

constexpr int kWindowRows = kDecodeRows; // rows of one conversation's window (also its ring margin and logits buffer)
constexpr int kMaxRows = kBatchRows;     // widest batched forward call across conversations
constexpr int kChunkRead = 16;           // a longer read runs on the prompt path, a shorter one as decode windows
// with experts in RAM, a read of up to this many tokens runs as decode windows: the prompt path's fixed cost (staging the
// spilled layers' experts on the card) is more than eight of them
constexpr int kSpillWindowRead = 64;
constexpr int kTypeBF16 = 30;
constexpr int kOutRows = 3072;           // the attention output's width (heads x head width)
constexpr int kStage = 64;               // windows whose tokens and positions are in flight from the pinned ring at once
constexpr int kSegWords = (sizeof(bk::WindowSegs) + 15) / 4;   // device WindowSegs words staged alongside tokens & positions

inline int call_rows_of(const InklingModel& m) { return plan_batch_rows(m.sessions()); }

// The forward scratch: the rows of one call through the layers and the head. Every session of the model runs on the same
// buffers (Shared below), one call at a time: each call syncs its stream before it returns, and a batch window syncs every
// session's stream before it starts.
struct Scratch {
    float* role_[kBufs] = {};
    float* emb_ = nullptr;
    float *mix_ = nullptr, *msg_ = nullptr, *ctrl_scr_ = nullptr, *nrm_ = nullptr, *y_ = nullptr;
    float *q_ = nullptr, *r_ = nullptr, *sink_ = nullptr, *o_ = nullptr, *resid_ = nullptr, *fin_ = nullptr;
    void* att_scr_ = nullptr;
    void* xq_[3] = {};                       // the products' q8_1 inputs of the hidden width
    float* deq_[3] = {};                     // the same inputs dequantized to fp32, for a BF16 trunk's projections
    void* xh_ = nullptr;                     // the MLP input as the experts' activation rows
    void* xo_ = nullptr;                     // the output projection's
    float *rlog_ = nullptr, *rw_ = nullptr;
    int32_t* ids_ = nullptr;
    unsigned long long* ex_ptr_ = nullptr;
    int32_t *ex_start_ = nullptr, *ex_ng_ = nullptr, *ex_dst_ = nullptr, *ex_tok_ = nullptr;
    void* ex_h_ = nullptr;                   // the down's input rows
    int32_t* ex_tk_ = nullptr;               // the experts' finish tickets
    float* ex_rows_ = nullptr;
    float* nrm1_ = nullptr;                     // [visit][kGuessRows][E] a guessed window's MLP inputs, a visit each
    int32_t* gs_ids_ = nullptr;                 // [visit][kGuessExperts] the guessed experts
    float *gs_log_ = nullptr, *gs_w_ = nullptr; // the guess's router scratch
    uint32_t* pf_sink_ = nullptr;               // the prefetch's keep-alive word
    uint32_t* fl_sink_ = nullptr;               // the projection fill's keep-alive word
    float* lp_ = nullptr;                       // the log probabilities' scratch
    float* blog_ = nullptr;                     // a batch window's logits, every row, before each session takes its own
    int32_t *io_d_ = nullptr, *tok_d_ = nullptr, *pos_d_ = nullptr;   // a call's tokens, positions, and segment table
    const bk::WindowSegs* at_d_ = nullptr;
    static constexpr int kGuessExperts = 8;     // the experts a window's guess requests a visit (rows x kGuessExperts / rows)
    static constexpr int kGuessRows = 2;        // the widest window guessed (wider ones keep the read-ahead)
    static constexpr int kOutFillRows = 3;      // the widest window whose output projection is filled ahead
};

// What the sessions of one model share: the forward scratch (with the layer split, the second card's too), the prompt path,
// the drafter's tap, the CPU experts and the batch windows' graphs. Made by the first session; the model keeps a weak
// reference (InklingModel::shared()).
struct Shared {
    Scratch x, x1;                          // the first card's scratch, the second card's (the layer split)
    int max_rows = kWindowRows;
    uint64_t logits_gen = 0;             // widest forward call this model's sessions run
    float* hand = nullptr;                  // the layer split: page-locked slots of a call's rows crossing between the cards,
    int hand_slots = 0, tap_slot0 = 0;      // the crossings' first, then one per drafter tap (fallback when peer is off)
    bool peer = false;                      // verified peer access between card 0 and card 1
    bool same_dev = false;                  // both cards of the split share one CUDA device
    std::unique_ptr<PromptRunner> prompt;   // PROMPT HOOK
    std::unique_ptr<CpuExperts> cpu;        // with a spill: the RAM experts' rows
    std::unique_ptr<DsparkBatch> ds_batch;  // DSPARK HOOK: multi-session batched commit & draft
    float* tap = nullptr;                   // DSPARK HOOK: the drafter's features of a call's rows (dspark_tap_bytes)
    model::BatchShared batch;
    std::vector<Session*> heat_sessions;    // with copies: the sessions whose kept rows rank them (a batch counts on its leader)
    int64_t kept_since_rebalance = 0;       // rows the slots' windows kept since the copies were last rebalanced (decode_kept)
    std::vector<std::pair<int, void*>> bufs;   // (device, allocation)
    // session.cpp
    ~Shared();
    bool init(InklingModel& m, cudaStream_t stream, int max_pulls, std::string& err);
    bool alloc_scratch(InklingModel& m, Scratch& x, int dev, bool first, std::string& err);
};

// One card's side of a session's forward: its streams and events and its running counts of the experts' lookups. The first
// card's are the session's own members (stream_, ...); the layer split's second card has its own.
struct Lane {
    int device = 0;
    const Scratch* x = nullptr;
    cudaStream_t stream = nullptr, ra_st = nullptr, pf_st = nullptr;
    cudaEvent_t ra_ev = nullptr, ra_join = nullptr, gs_ev = nullptr, pf_ev = nullptr, pf_join = nullptr;
    cudaEvent_t hand = nullptr;                 // behind the card's half of a crossing
    uint32_t* ex_tally = nullptr;               // [layer][expert] lookups of the card's layers
    unsigned long long* rec_blobs = nullptr;    // [visit][kAheadExperts] the experts each visit took in the last window
    int32_t* rec_n = nullptr;                   // [visit] how many
    bool ra_on = false, pf_on = false;
    bool guess_pf = false;                      // the card guesses the next visit's experts into L2 (guess_prefetch_fits)
    int32_t* win_ids = nullptr;                 // [visit][kMaxRows][n_used] the last window's routed ids (with copies)
    // the next visit's input projection into L2 while a visit's merge waits on the CPU pool: its stream, fork and join
    // events, and its grid (0: the card's L2 is too small for it beside the guessed experts)
    cudaStream_t fl_st = nullptr;
    cudaEvent_t fl_ev = nullptr, fl_join = nullptr;
    bool fl_on = false;
    bool fl_pending = false;   // a fill forked and its join not queued: a call's end waits for it (drain_fills)
    int fl_blocks = 0;
    int out_blocks = 0;   // the output projection fill's blocks (0: it does not fit)
};

}  // namespace session_detail
using namespace session_detail;

class Session final : public model::BatchSession, private Scratch {
public:
    explicit Session(InklingModel& m) : m_(m), g_(m.geo()) {}
    // session.cpp
    ~Session() override;
    bool init(std::string& err);
    model::Result prepare() override;
    // session_decode.cpp
    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result decode_kept(model::ModelSession* const* sessions, const int* kept, int n) override;
    int window_limit(int64_t pos) const override;

    // ---- batch windows (docs/architecture/batching.md): several sessions' windows in one pass through the weights, on this
    // session's scratch and stream. Each conversation keeps its caches and rings (the kernels take them per segment), its
    // drafter's context, its logits and its draws; a row gives the bits it gives in its own window.
    int batch_rows() const override { return sh_->max_rows; }

protected:
    // the hooks of the shared driver (model/batch_driver.hpp)
    const char* batch_name() const override { return "inkling2"; }
    int64_t batch_context() const override { return m_.context(); }
    model::BatchShared& batch_shared() override { return sh_->batch; }
    cudaStream_t batch_stream() const override { return stream_; }
    bool batch_ready() const override { return !m_.wedged(); }
    bool batch_key_per_seg() const override { return false; }
    bool batch_reserve(const model::DecodeRequest& r, std::string& err) override;
    bool batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) override;
    bool batch_end(std::optional<cudaError_t> synced) override;
    bool batch_forward(const model::BatchView& v, std::string&) override;
    void batch_take(const model::BatchView& v, int i) override;
    static bool greedy_window(const model::BatchView& v);
    const int32_t* batch_draw(const model::BatchView& v, int i, std::string& err) override;

public:
    // With several slots a prompt reads in pieces of the canonical grid (each ends at the next multiple of kPromptChunk of
    // the absolute position, in one call or one call a piece): a piece of more rows than window_read() runs the prompt path
    // in one chunk, a shorter one decode windows, so a prompt's rows take the same arithmetic alone or beside other
    // requests; no read widens its chunk. A prompt-path piece reads beside the windows (r.beside, on a worker thread): it
    // holds the placement only while it settles its caches, and stages the RAM experts from RAM, never from the card's
    // copies, which a window's grow may move meanwhile. A shorter piece (the windows' scratch) reads between rounds, and
    // under gpu-mode peer every piece does (its rows cross to the second card beside the windows' own). One session reads
    // a prompt as one call's chunks, widened when the copies make room.
    int prefill_window_rows() const override { return sh_->prompt && m_.cards() == 1 && m_.sessions() > 1 ? kPromptChunk : 0; }
    int prefill_beside_rows() const override { return m_.peer_device() < 0 ? window_read() + 1 : INT_MAX; }
    bool prefill_yieldable() const override { return sh_->prompt && m_.cards() == 1 && m_.peer_device() < 0; }
    // session_prompt.cpp
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    model::Result read_windows(const model::PrefillRequest& r, int t0, int n);
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) override;
    void images_done() override;
    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid,
                                     const model::PrefillCallbacks&) override;
    model::Result set_logit_bias(const float* bias) override;
    bool slot_logit_bias() const override { return true; }
    // session_decode.cpp
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    model::Result set_low_memory(bool low, int64_t& expert_slots) override;
    model::Result set_vram_reserve(int64_t mib, int64_t& expert_slots) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result set_history(const int32_t* tokens, int64_t n) override;

    // DSPARK HOOK: the drafter's windows (the anchor and up to seven drafts) and blocks
    int max_window() const override { return dspark_.on() ? std::clamp(m_.flags().spec, 1, kWindowRows) : 1; }
    bool window_cold() const override { return window_cold_; }
    double window_capture_ms() const override { return capture_ms_; }
    int prompt_fold_window() const override { return kWindowRows; }
    bool copy_drafts() const override { return max_window() > 1; }   // prompt lookup: any window's rows verify alike
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                              int count) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;
    size_t visit_row_bytes(bool ring) const;
    size_t row_bytes() const { return visit_row_bytes(false); }
    static model::Result stale() {
        return {model::Status::Error, "inkling2: a failed read left the conversation's state unknown: start it over or restore a checkpoint"};
    }
    uint64_t cell_bytes() const { return (uint64_t) kKvHeads * row_bytes(); }

    static model::Result wedged() { return {model::Status::Error, "inkling2: the model is wedged; restart the engine"}; }
    // session_state.cpp
    bool caches_usable();
    void count_backed();

    // The copies' placement changes at positions the token stream fixes (window_limit): a rebalance every kRebalanceRows
    // positions of a turn, the prompt loan kLoanLagRows positions after the turn's first window (its uploads overlap the
    // windows before).
    static constexpr int kRebalanceSwaps = 64;
    static constexpr int64_t kRebalanceRows = 256;
    static constexpr int64_t kLoanLagRows = 32;
    bool drop_stale_read_ahead(std::string& err);
    // A refused grow: request-local while the model goes on (no room even with every copy back), the end of the engine when
    // it stopped (a shortage of counted memory, an unconfirmed step).
    model::Result grow_failed(const std::string& err) const {
        return {m_.wedged() ? model::Status::Error : model::Status::Refused, "inkling2: " + err};
    }
    bool ensure_positions(int64_t positions, std::string& err);
    // The most rows a prompt read takes as decode windows (a longer one runs the prompt path).
    int window_read() const { return m_.has_spill() ? kSpillWindowRead : kChunkRead; }
    // The positions a grow maps at once: an allocation granule of a full visit's cache.
    int64_t kv_step() const { return std::max<int64_t>(1, (int64_t) (core::vmm::granularity() / cell_bytes())); }
    // The positions the caches stay backed for from start to end: one grow step (the pool counts one a slot).
    int64_t kv_floor() const { return std::min<int64_t>(kv_step(), m_.context()); }
    // The device bytes the pooled caches (the visits' and the drafter's) back now, on card `card` or on every card.
    uint64_t backing_on(int card) const {
        return (card == 0 ? dspark_.backing_bytes() : 0) + pooled_[card].backing();   // DSPARK HOOK
    }
    uint64_t backing_bytes() const { return backing_on(0) + (m_.cards() > 1 ? backing_on(1) : 0); }
    // The device bytes the caches map to back `positions` positions (ensure_positions), the allocation rounding included.
    // (the visits' caches for `positions`, the drafter's for `dpos`: its rings back the positions themselves)
    uint64_t grow_on(int card, int64_t positions, int64_t dpos) const {
        return (card == 0 ? dspark_.grow_bytes(positions, dpos) : 0) + pooled_[card].growth(positions);   // DSPARK HOOK
    }
    uint64_t grow_bytes(int64_t positions, int64_t dpos) const {
        return grow_on(0, positions, dpos) + (m_.cards() > 1 ? grow_on(1, positions, dpos) : 0);
    }
    bool trim_to(int64_t keep);
    void fold_rows(int rows, cudaStream_t st = nullptr, int row0 = 0);
    // A window no decode_kept settled: its rows before `next`, the position the session goes on from, were kept.
    void settle_window(int64_t next) {
        if (win_rows_ > 0) fold_rows((int) std::clamp<int64_t>(next - (win_pos_ + win_off_), 0, win_rows_));
    }
    bool feed_heat();
    // One session alone with its copies: they follow its lookups between windows too.
    bool rebalances() const { return m_.copies() && !m_.lent() && m_.promoted() > 0 && sh_.use_count() == 1; }
    int64_t next_rebalance_after(int64_t pos) const;
    void rebalance_copies(int64_t at, bool request);
    bool publish_loan(int64_t at) { return settle_hits() && m_.publish_loan(stream_, at); }
    bool recall_loan(int64_t at);
    Served served(int l, int e) const;
    bool settle_hits();
    // How the lookups fell between the card and RAM; `loan`: the card's that went to loaned copies.
    CardShare lookup_share(const std::vector<uint32_t>& t, uint64_t& loan) const {
        return hits_.read(t, g_.n_expert, [&](int l, int e) { return served(l, e); }, loan);
    }
    bool restart_positions(int64_t positions, int64_t at);
    size_t kv_bytes_of(const VisitCache& c) const { return (size_t) kKvHeads * (size_t) c.cap * visit_row_bytes(c.ring); }
    size_t conv_ring_bytes() const { return (size_t) kConvRing * (2 * kKvHeads * kHeadDim + 2 * (size_t) g_.n_embd) * 4; }
    size_t running_bytes() const override;
    int64_t checkpoint_lag_rows() const override { return kWindowRows; }
    bool disk_identity_extra(std::string& out) const override;
    model::Result running_state(int64_t pos, bool save, core::RunningState& st) override;
    model::Result running_restored(int64_t pos, const uint8_t* head) override;

    int cell_format() const { return m_.cache_nvfp4() ? 5 : m_.cache_int8() ? 4 : m_.cache_fp8() ? 1 : 3; }   // 3: fp16, 1: E4M3, 4: scaled INT8, 5: NVFP4
    size_t cells_bytes(int64_t positions) const override;
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    bool copies_cells() const override { return true; }
    bool can_copy_cells_from(const model::ModelSession& from, int64_t positions) const override;
    model::Result copy_cells_from(model::ModelSession& from, int64_t positions) override;

    std::vector<CardKv> kv_by_card() const override {   // the rings are in the pool
        std::vector<CardKv> out{{m_.card_device(0), backing_on(0)}};
        if (m_.cards() > 1) out.push_back({m_.card_device(1), backing_on(1)});
        return out;
    }
    std::vector<CardKv> kv_unmapped_by_card() const override {
        std::vector<CardKv> out;
        for (int c = 0; c < m_.cards(); ++c)
            if (const uint64_t held = m_.kv_pool(c).reservoir.free_bytes(); held > 0) out.push_back({m_.card_device(c), held});
        return out;
    }
    model::Result kv_back(int64_t positions) override;
    void kv_trim(int64_t positions) override {
        cells_valid_ = std::min(cells_valid_, std::max<int64_t>(positions, 0));
        if (positions < backed_) trim_to(kept_positions(positions, kv_step(), 0, m_.context()));
    }
    std::string kv_pool_line() const override;
    int kv_fits_after(int64_t positions, const ModelSession& freed) override;
    uint64_t kv_room_wanted(int64_t positions) override;
    void kv_room_take() override;
    ExpertCounts expert_counts() const override;
    std::vector<CardExperts> experts_by_card() const override;
    double off_card_expert_share() const override;
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    std::string info_words() const override;

private:
    bool cells_plan(const Session& from, int64_t positions, core::CellCopyPlan& plan) const;
    int64_t expert_pairs() const { return (int64_t) g_.n_layers * g_.n_expert; }
    // session_forward.cpp
    void* alloc(size_t bytes, bool& ok);
    bool refresh_tally() const;
    void run_layer(const Visit& v, const float* hid, const float* const* blocks, int n_blocks, const float* msgs, int rows,
                   int64_t full_keys, float* out, float* tap);

    float* buf(Buf b) const { return role_[(int) b]; }
    Segments segments(int slot, int card) const;
    bool forward(const int32_t* tokens, const float* emb, int rows, int64_t pos0, int head, std::string& err, bool graphed = true);
    int64_t full_keys_of(int64_t last, int rows) const;
    int64_t stage(const int32_t* tokens, const float* emb, int rows, int64_t pos0, const int32_t* positions,
                  const bk::WindowSegs* wsegs = nullptr);

    // The layers with experts on the CPU (bit l: layer l) for the next window: part of its shape.
    uint64_t cpu_layers() const { return sh_->cpu ? m_.cpu_layers() : 0; }
    bool layers(int rows, int head, int64_t full_keys, std::string& err, bool graphed = true);
    void body(int rows, int head, int64_t full_keys);

    // The bytes of a layer's input projection planes (codes, then scales).
    size_t proj_bytes() const { return (size_t) kProj * (size_t) (g_.n_embd / 32 * 34); }
    size_t out_bytes() const { return (size_t) g_.n_embd * (size_t) (kOutRows / 32 * 34); }
    bool drain_fills() noexcept;
    int fill_sms(int device, size_t bytes) const;
    static void join_sides(Lane& k);
    void cross(int from, const Segment& sg, int rows);
    void tap_across(int t, const float* rows_dev, int rows);
    void visits_and_head(int rows, int head, int64_t full_keys);
    bool admit(std::string& err);
    bool complete(cudaError_t synced);
    // An exit before that sync: the window stream is synchronized first.
    void release() {
        if (admitted_) complete(core::window_sync::host_sync(stream_));
    }
    model::Result end_call(const char* failed);
    // Gives admission up on every return of a call that took it, unless passed on.
    struct Admitted {
        Session& s;
        bool passed = false;
        ~Admitted() {
            if (!passed) s.release();
        }
    };
    bool check(std::string& err);
    // session_decode.cpp
    core::HeadRows head_rows() const { return {logits_, stream_, d_hist_, history_len_}; }
    bool pick(const model::DecodeRequest& r, int t0, int rows, std::string& err);
    const int32_t* draw(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t st);
    bool draw_setup(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t st);

    InklingModel& m_;
    const Geometry& g_;
    cudaStream_t stream_ = nullptr;
    std::vector<std::pair<int, void*>> bufs_;   // (device, allocation)
    std::vector<void*> pinned_;
    Lane lane_[2];                           // each card's side of the forward (the first card's: the members above)
    std::vector<Segment> segs_;              // the walk's runs of visits on each card (walk.hpp split_walk)
    std::vector<int> slot_card_;             // [cache slot] the card of its visits
    cudaEvent_t hand0_ = nullptr, io_ev0_ = nullptr, io_ev1_ = nullptr;   // the first card's crossing; the second card's positions
    std::vector<VisitCache> vc_;
    std::shared_ptr<Shared> sh_;             // the scratch, the prompt path and the batch graphs every session shares
    DsparkHook dspark_;                      // DSPARK HOOK
    Walk walk_;
    // a window's shape: the layers with experts on the CPU; rows, head rows and the full visits' launch bound
    using Shape = std::pair<uint64_t, uint64_t>;
    model::GraphLru<core::CapturedGraph, Shape> graphs_{kWindowGraphs};   // by window shape, the least recently run going first
    std::set<Shape> direct_;                           // the shapes whose first window has run
    std::set<Shape> graphless_;                        // the shapes whose graph found no device memory: always direct
    uint64_t cpu_ = 0;                                 // the window in flight's layers with experts on the CPU
    bool admitted_ = false;                            // holds admission to the CPU experts' windows (admit)
    bool window_cold_ = false;                         // the last window ran direct (window_cold)
    double capture_ms_ = 0.0;                          // host ms the last decode_window spent capturing graphs (window_capture_ms)
    bool fork_open_ = false;                           // a start whose finish has not queued its join
    const model::BatchView* view_ = nullptr;           // the batch window in flight, while batch_forward runs it
    float* logits_ = nullptr;                // slice in blog_ of the last window's head rows
    uint64_t logits_gen_ = 0;
    int arena_dev_[2] = {-1, -1};
    uint8_t* arena_ptr_[2] = {nullptr, nullptr};
    size_t arena_rem_[2] = {0, 0};
    uint32_t* ex_tally_ = nullptr;           // [layer][expert] the card's running count of each expert's lookups
    unsigned long long* rec_blobs_ = nullptr;   // [visit][kAheadExperts] the experts each visit took in the last window
    int32_t* rec_n_ = nullptr;                  // [visit] how many
    uint64_t seen_epoch_ = 0;                   // the model's placement epoch rec_blobs_ was written in
    cudaStream_t ra_st_ = nullptr;              // the side stream (the read-ahead, the guesses), its fork and join events
    cudaEvent_t ra_ev_ = nullptr, ra_join_ = nullptr, gs_ev_ = nullptr;   // gs_ev_: a guess is in
    cudaStream_t pf_st_ = nullptr;              // the guesses' prefetch stream, its fork and join events
    cudaEvent_t pf_ev_ = nullptr, pf_join_ = nullptr;
    cudaStream_t fl_st_ = nullptr;              // the projection fill's stream, its fork and join events
    cudaEvent_t fl_ev_ = nullptr, fl_join_ = nullptr;
    mutable std::vector<uint32_t> tally_h_;
    mutable std::vector<uint32_t> tally_tmp_;
    mutable bool tally_dirty_ = true;
    // the copies' ranking (with copies): the kept rows' lookups, the last window's routed ids by visit and its rows not
    // folded yet (from window position win_pos_ + win_off_), the counts and rows the model has not learned yet
    uint32_t* heat_tally_ = nullptr;
    int32_t* win_ids_ = nullptr;
    int32_t* visit_layer_ = nullptr;
    int64_t win_pos_ = 0;
    int win_off_ = 0, win_rows_ = 0;
    std::vector<uint32_t> heat_last_;
    int64_t heat_rows_ = 0;
    struct BatchSeg {
        Session* s;
        int row0, rows;
    };
    std::vector<BatchSeg> batch_segs_;          // a batch window's sessions and their rows, as its leader, until decode_kept
    int64_t next_rebalance_ = -1;               // the position of the next rebalance between windows (-1: before a request)
    SettledShare hits_;                         // the lookups by where they were served (settle_hits)
    ResidentExpertMap map_;
    int64_t lookups_ = 0;                    // decode's routed lookups so far
    // the full visits' caches on each card, backed for their first backed_ cells from the card's KV pool
    core::PooledKv pooled_[2];
    int64_t backed_ = 0;
    bool holding_ = false;        // the slot holds a conversation, counted in InklingModel::slots_holding
    uint64_t graph_room_ = 0;     // its window graphs' bytes counted in the room while it does (the slots past the first)
    int32_t *pick_ = nullptr, *pick_h_ = nullptr, *io_h_ = nullptr;
    int32_t *pick_all_ = nullptr, *pick_all_h_ = nullptr;   // a greedy batch window's picks of every row (the leader's)
    cudaEvent_t stage_ev_[kStage] = {};
    uint64_t stage_n_ = 0;
    std::vector<int32_t> picks_;
    std::vector<int32_t> hist_;
    int64_t cells_valid_ = 0;                // completed contiguous cells; history alone does not establish them
    std::vector<std::pair<Session*, int64_t>> batch_cells_;
    bool stale_ = false;   // a read failed past its start: only a new conversation (position 0) or a restored checkpoint goes on
    core::HeadDraws draws_;                  // the request's bias and the requests on the last window's head rows
    int32_t* d_hist_ = nullptr;
    size_t d_hist_len_ = 0;
    int history_len_ = 0;
    bk::SamplerParams sampling_;
    bool has_sampling_ = false;
    int head_rows_ = 0;
};

}  // namespace basalt::models::inkling2
