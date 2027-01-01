// src/models/mistral5/session_internal.hpp - one conversation of Mistral 5: its caches (each sparse attention layer's rows
// by position, the MTP block's), the DeltaProduct layers' states, and the forward of a decode window replayed from a CUDA
// graph per window shape.
//
// A row's result does not depend on the other rows of its call: the products take a fixed reduction order per column, the
// experts compute per (row, slot) entry, the recurrence runs the rows in order with the arithmetic of one row at a time,
// the attention splits a row's keys by its own key count and the glue runs a block per row. A window does not write the
// DeltaProduct states: it reads the kept state and leaves its own after its last row beside it, with its rows' inputs;
// the next call, whose position says how many rows were kept, moves the kept state on by those rows (settle).
#pragma once

#include "basalt/core/graph.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/kernels/window_segs.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/batch_driver.hpp"

struct HostKvCopyTestAccess;
struct SaveReusingCellsTestAccess;
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/adapter/apply.hpp"
#include "models/mistral5/draft_batch_collect.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/places.hpp"
#include <cuda_runtime.h>

#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace basalt::models::mistral5 {

constexpr int kStage = 4;   // pinned staging slots for a call's tokens and positions
constexpr int kHistoryRows = 40;   // the MTP rows of the slots of one draft_batch, at most, in one call (the matvec parity test's widest window)
/// The canonical prompt grid with other slots running (prefill_window_rows): a read's chunks end at multiples of it, the
/// prompt path's widest chunk (PromptPath::kMaxChunk), so a prompt's chunks are the same alone and beside other slots.
constexpr int kGridRows = 16384;
constexpr int kAdaptedRows = 1024;   // the rows of a prompt chunk whose MLP goes at a time when an adapter changes it

/// The forward's scratch for `R` rows (a decode window's, or a prompt slice's).
struct Work {
    int R = 0;
    bool prompt = false;
    // Only a prompt chunk owns the prompt products. Wide verification always uses decode kernels.
    bool prompt_rows(int rows) const { return prompt && rows > kRows; }
    float *streams = nullptr;                                   // [R][kStreams][E]
    float *xa = nullptr, *xr = nullptr, *xf = nullptr;          // the mixer's, the routed experts' and the shared expert's input
    float *upd = nullptr, *routed = nullptr, *hn = nullptr;     // [R][E]
    float *proj = nullptr;                                      // [R][max(gdp_in, attn_qkv) rows]
    float *conv = nullptr, *ab = nullptr;                       // a prompt slice's convolution and decay rows
    float* go = nullptr;                                        // [R][gdp out]
    float* gn = nullptr;                                        // [R][gdp out]: a tensor-mode prompt chunk's scratch
    float *xln = nullptr, *iq = nullptr, *kw = nullptr, *qf = nullptr, *qw = nullptr;
    float *att = nullptr, *ffh = nullptr;
    void* xq = nullptr;                                         // q8_1 rows of the widest product input
    void* xp = nullptr;                                         // xq repacked for a batch window's products (a batch window of more than kRows rows)
    float *rlog = nullptr, *rw = nullptr, *lat = nullptr, *latn = nullptr, *ex_rows = nullptr;
    int32_t* ids = nullptr;
    void* exq = nullptr;
    unsigned long long* ex_ptr = nullptr;
    int32_t *ex_start = nullptr, *ex_ng = nullptr, *ex_dst = nullptr, *ex_tok = nullptr;
    void* ex_scr = nullptr;
    float* scores = nullptr;                                    // score_cap floats: a pass's rows of scores
    int64_t score_cap = 0;
    int pass = 0;                                               // rows an attention pass takes at most
    int32_t* sel = nullptr;                                     // [pass][top_k]
    void* attn_scr = nullptr;
    void* top_scr = nullptr;
    int32_t* io = nullptr;                                      // tokens [R], positions [R]; with adapters each row's [R]
    float *ad_z = nullptr, *ad_zr = nullptr;                    // with adapters: their steps' scratch, the routed branch's apart
};

struct PromptBuffers;
/// Count a prompt chunk's scratch either disjoint for tier placement, or shared as allocated.
uint64_t prompt_work_bytes(const Geometry& g, int R, int64_t context, bool share);
bool work_layout(Work& w, const Geometry& g, int R, int64_t context, PromptBuffers& bufs);

/// The same layout for card `card`: the forward's scratch is the same on every card.
bool work_layout_for_card(Work& w, const Geometry& g, int card, int R, int64_t context, std::vector<void*>* bufs,
                          uint64_t* bytes);

/// The MTP block's chain: its scratch (one row), its inputs and its graphs by draft count.
struct Drafts {
    Work w;
    float* hin = nullptr;       // [E] the hidden state the first step reads
    float* cat = nullptr;       // [2E]
    float* x = nullptr;         // [E] the block's input after the projection
    float* res = nullptr;       // [E]
    float* logits = nullptr;    // [V]
    float *lp = nullptr, *lp_scr = nullptr;
    void* screen = nullptr;     // the head screen's scratch
    int32_t* io = nullptr;      // [0] the first step's position, [1] its token, [2..] each draft
    int32_t* io_h = nullptr;    // pinned
    float* lp_h = nullptr;      // pinned
    int32_t* q_ids = nullptr;   // drawn drafts (TP=2): [kMaxDrafts][4] proposal token ids per chain step
    float* q_p = nullptr;       // drawn drafts (TP=2): the matching proposal probabilities (−1/0 padding)
    TpDraftDrawParams* draw_params = nullptr;   // drawn drafts (TP=2): per-launch device parameters
    std::map<uint64_t, core::CapturedGraph> graphs;
    std::set<uint64_t> direct;
    int pending = 0;
};

/// One card's batch-window scratch: its batch Work, its row tables (the card's local sparse-attention caches and, on card
/// 0, the MTP block's when the model has MTP), its DeltaProduct segment table, and the pinned staging of its rows.
struct BatchCard {
    Work w;
    int device = 0;
    int row_kv_layers = 0;                 // the cache rows in row_kv (the card's sparse-attention caches, and card 0's MTP slot)
    uint8_t** row_kv = nullptr;      // device [row_kv_layers][kBatchCap]: each row's cache
    uint8_t** row_kv_h = nullptr;    // pinned [kStage][row_kv_layers]: its staging
    GdpSeg* gseg = nullptr;                // device [kWindowSegsMax]: the segments' DeltaProduct buffers
    GdpSeg* gseg_h = nullptr;              // pinned [kStage][kWindowSegsMax]
    uint8_t* seg_of = nullptr;            // device [kBatchCap]: each row's segment index
    uint8_t* seg_of_h = nullptr;          // pinned [kStage][kBatchCap]
    float** tap_row = nullptr;            // device [kBatchCap]: each row's session tap destination
    float** tap_row_h = nullptr;          // pinned [kStage][kBatchCap]
    int32_t* io_h = nullptr;               // pinned [kStage][3][w.R]
    cudaEvent_t stage_ev[kStage] = {};
    uint64_t stage_n = 0;
    std::vector<void*> bufs;
};

/// What every session's work shares (they run on one stream, one call at a time): a session window's scratch,
/// the drafter's chain scratch, the log probabilities' scratch; and the batch window's: per-card forward scratch and row
/// tables, the head's logits of every row, and the graphs by composition. Main-only items live on card 0.
class Session;
struct BatchScratch {
    Work solo;
    Drafts draft;                 // its scratch only: each session keeps its io, its picks' log probabilities and its graphs
    float* lp = nullptr;          // row_logprobs' scratch for a session window
    std::vector<BatchCard> cards; // [card]: each card's batch Work, row tables, segment table and staging
    float* logits = nullptr;      // [rows][V]
    /// The slots' drafts in one chain (draft_batch), a row a slot, on card 0's batch piece and the logits: each step's
    /// positions, tokens and picks [2 kMaxDrafts + 1][slots] (and their pinned staging), the first step's states, the
    /// block's rows, the picks' log probabilities [kMaxDrafts][slots][kLogprobStride].
    struct {
        int32_t *io = nullptr, *io_h = nullptr;
        float *hin = nullptr, *cat = nullptr, *x = nullptr, *res = nullptr, *lp = nullptr, *lp_scr = nullptr;
    } dr;
    /// The MTP caches' rows of the slots a draft_batch settles, gathered into one call: each slot's rows (their states
    /// copied into dr.cat in order, their tokens and positions here) wait for history_flush.
    struct History {
        struct Item {
            Session* s;
            int row0, rows;
        };
        bool on = false;
        int rows = 0, cap = 0;
        std::vector<int32_t> tok, pos;
        std::vector<Item> items;
    } hist;

    uint64_t* draw_ids = nullptr;         // device [2][kBatchCap]: each slot's draw seed, then its draw index (batch_draw_all)
    int32_t* picks = nullptr;             // device [kBatchCap]: the picks of that call
    int32_t* picks_h = nullptr;           // pinned [kBatchCap]
    kernels::SamplerParams rows_p[kBatchCap];   // the slots' settings batch_draw_together found for this window
    std::vector<void*> bufs;
    model::BatchShared shared;
    const Session* alone = nullptr;   // the slot whose round no other slot shares (Session::round_begin)
    BatchCard& card(int c) { return cards[(size_t) c]; }
    const BatchCard& card(int c) const { return cards[(size_t) c]; }
    ~BatchScratch();
};
/// The shared scratch, the batch window's of `rows` rows for `context` positions (rows 0: none).
/// Without `need_lp` / `need_draft_screen` / `need_draft_logits`, as batch_bytes.
bool batch_init(BatchScratch& b, const Geometry& g, int rows, int verify_rows, int64_t context, int slots, bool mtp, std::string& err,
                bool need_lp = true, bool need_draft_screen = true, bool need_draft_logits = true);
bool batch_init(BatchScratch& b, const Mistral5Model& m, int rows, int verify_rows, int64_t context, int slots, bool mtp,
                std::string& err);

/// One card's session state: its cells and fixed DeltaProduct arrays in its own KV pool, and its sparse-attention
/// caches by card-local layer index. Card 0 also holds the MTP block's cache (Session::mtp_cache_).
struct CardSession {
    core::PooledKv pk_;
    int64_t cs_card_ = 0;                // this card's cell stride
    uint8_t* cells_ = nullptr;           // its cells' range: position p's at cells_ + p * cs_card_ (null: no cells)
    std::vector<SdsaCache> caches_;      // [card-local sparse attention layer]
    float *gs_ = nullptr, *gs_win_ = nullptr, *gconv_ = nullptr;
    float *rec_in_ = nullptr, *rec_conv_ = nullptr, *rec_ab_ = nullptr;
    size_t gs_floats_ = 0;
    int card = 0, device = 0;
    int gdp_lo_ = 0, gdp_n_ = 0;
    int sdsa_lo_ = 0, sdsa_n_ = 0;
};

class Session;
struct TpPrompt;

/// --gpu-mode tensor: the pair's prompt path (prompt_tp2.cpp). Its buffers and staging are borrowed from the expert store's
/// copies on both cards while prompts are read and given back when the conversation decodes again (end).
class TpPromptPath {
public:
    static constexpr int kMaxChunk = 16384;
    static constexpr int kMinChunk = 512;
    static constexpr int kMaxPass = 64;
    static uint64_t host_bytes(int rows) { return (uint64_t) (2 * kMaxChunk + kMaxPass * 2 * rows) * 4; }

    explicit TpPromptPath(Mistral5Model& m);
    ~TpPromptPath();
    bool init(std::string& err);
    bool began() const { return began_; }
    /// The room back to the expert store (its copies refilled); before a window decodes.
    bool end(std::string& err);
    /// A pass of up to `rows` rows at pos0 (`rows` comes back as those taken); `windows` set when there is no room for the
    /// path's buffers and the rows should be read in decode windows.
    bool run_pass(Session& sess, const int32_t* tokens, int& rows, int64_t pos0, const std::function<bool()>& stop,
                  bool& windows, std::string& err);

private:
    bool begin(int rows, bool& windows, std::string& err);
    void destroy();

    Mistral5Model& m_;
    std::unique_ptr<TpPrompt> tp_;
    bool began_ = false;
    int rows_ = 0;           // the open buffers' rows
    int fit_ = kMaxChunk;    // the widest buffers the cards had room for in this read
};

class Session final : public model::BatchSession {
public:
    explicit Session(Mistral5Model& m) : m_(m), g_(m.tp2() ? m.local_geo() : m.geo()) {}
    ~Session() override;
    bool init(std::string& err);

    /// Test-only gate for the GDP+MoE `moe_finish` overlap (R6a): true only for a
    /// forked `Kind::Gdp` block with `b.moe.layer >= 0`, experts all on the card,
    /// `rows <= kRows`, no prompt rows, and every `moe_finish` buffer disjoint
    /// (by byte range) from every GDP/shared-MLP buffer and weight the block uses.
    /// `body_range` computes the actual overlap from this plus the fork guard.
    bool moe_finish_overlap_ok(const BlockWeights& b, const Work& w, int rows, const TierExperts* ex) const;
    /// Test-only hook: when true, `body_range` disables the GDP+MoE `moe_finish`
    /// overlap (the Sdsa overlap is unchanged), so a test can run a genuine
    /// non-overlapped/direct GDP+MoE baseline. Off by default; shipped
    /// behaviour is unchanged.
    static bool& gdp_moe_overlap_disabled_for_test();
    // session_decode.cpp
    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result set_history(const int32_t* tokens, int64_t n) override;
    model::Result set_low_memory(bool low, int64_t& expert_slots) override;
    model::Result set_vram_reserve(int64_t mib, int64_t& expert_slots) override;
    std::string info_words() const override;
    bool disk_identity_extra(std::string& out) const override;
    ExpertCounts expert_counts() const override;
    std::vector<CardExperts> experts_by_card() const override;
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    int max_window() const override { return m_.drafts() > 0 ? m_.drafts() + 1 : 1; }
    int max_verify_window() const override { return w_.R; }
    int max_lookup_window() const override {
        return m_.drafts() == kMaxDrafts || (m_.drafts() > 0 && !m_.tp2()) ? w_.R : max_window();
    }
    model::Result round_begin(int running) override {
        m_.batch().alone = running == 1 ? this : nullptr;
        return {};
    }
    int max_greedy_lookup_window() const override {
        // The verification work buffer already holds the wider window; only a greedy, unconstrained
        // lookup may use it in tensor mode below three drafts.
        return m_.tp2() && m_.slots() == 1 && m_.drafts() > 0 ? w_.R : max_lookup_window();
    }
    int window_limit(int64_t pos) const override {
        // The rows past the drafter's window are a lone slot's: slots that share a round share its rows.
        if (m_.slots() > 1 && m_.batch().alone != this) return max_window();
        // Use only already mapped KV pages for extra lookup rows, on either rank. Crossing a page
        // belongs to the normal reservation.
        const int ceiling = std::max(max_lookup_window(), max_greedy_lookup_window());
        if (ceiling <= max_window()) return 0;
        if (m_.tp2()) {
            const bool grow = card_state(0).pk_.growth(pos + w_.R) != 0 || r1_.pk.growth(pos + w_.R) != 0;
            return grow ? max_window() : 0;
        }
        for (int c = 0; c < cards(); ++c)
            if (card_state(c).pk_.growth(pos + w_.R) != 0) return max_window();
        return 0;
    }
    bool window_cold() const override { return window_cold_; }
    double window_capture_ms() const override { return capture_ms_; }
    double off_card_expert_share() const override;
    // a short prompt reads as windows of kRows rows beside other requests (the rows of a session window)
    int prompt_fold_window() const override { return kRows; }
    int prompt_fold_rows() const override { return kRows; }
    bool prompt_fold_with_company() const override { return true; }
    int64_t prompt_fold_read_limit() const override { return chunk_from(); }
    bool prompt_fold_headless() const override { return true; }
    void between_requests() override;
    void end_prompt() override;
    bool document_checkpoints() const override { return !m_.tp2() && m_.slots() == 1; }
    bool copy_drafts() const override { return true; }
    std::pair<int, int> routed_experts() const override { return {g_.n_expert, g_.n_used}; }
    // the rounds shaped by what they measured: a draft row runs where the round's cost model says it pays (the drafter's
    // history follows every kept row, drafted or not)
    bool measured_rounds() const override { return true; }
    bool batch_captured() const override;
    bool batch_key_per_seg() const override { return false; }
    bool batch_key_sessions() const override { return false; }
    uint64_t adapter_id(const std::string& name, bool& known) const override { return adapter::id_of(m_.adapters(), name, known); }
    bool adapter_decode_only(uint64_t id) const override { return adapter::decode_only_of(m_.adapters(), id); }
    void set_adapter(uint64_t id) override { adapter_ = m_.adapters() ? m_.adapters()->by_id(id) : adapter::Bank::kBase; }

    // session_state.cpp: the cells from the model's KV pool, the conversation's state for checkpoints and swaps
    model::Result kv_back(int64_t positions) override;
    uint64_t kv_room_wanted(int64_t positions) override;
    uint64_t prompt_room_wanted(int64_t tokens) override;
    uint64_t prompt_preempt_wanted(int64_t positions, int64_t prompt_tokens,
                                   const ModelSession* const* idle = nullptr, int n_idle = 0) override;
    void kv_trim(int64_t positions) override;
    bool idle_kept() const { return idle_kept_; }
    void clear_idle_kept() { idle_kept_ = false; }
    uint64_t idle_kept_pool_bytes() const { return idle_kept_ && !m_.split() && !cards_.empty() ? card_state(0).pk_.pool_held() : 0; }
    uint64_t release_idle_kv_locked();
    void kv_room_take() override;
    std::string kv_pool_line() const override;
    int kv_fits_after(int64_t positions, const ModelSession& freed) override;
    std::vector<CardKv> kv_by_card() const override;
    std::vector<CardKv> kv_unmapped_by_card() const override;
    size_t running_bytes() const override;
    model::Result running_state(int64_t pos, bool save, core::RunningState& st) override;
    model::Result running_restored(int64_t pos, const uint8_t* head) override;
    bool copies_cells() const override { return !m_.tp2() && kv_layers_.empty(); }
    bool can_copy_cells_from(const model::ModelSession& from, int64_t positions) const override;
    model::Result copy_cells_from(model::ModelSession& from, int64_t positions) override;
    size_t cells_bytes(int64_t positions) const override {
        if (!kv_layers_.empty()) {
            size_t row = (size_t) idx_cs_;
            for (int64_t c : kv_layer_cs_) row += (size_t) c;
            return (size_t) positions * row;
        }
        return (size_t) positions * (size_t) (cs_ + idx_cs_);
    }
    size_t cells_capture_bytes(int64_t positions, const core::ConversationKvReuse* reuse) const override;
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    bool reuses_restored_cells() const override { return true; }
    model::Result save_reusing_cells(std::vector<core::ConversationKv>& kv, int64_t positions,
                                     core::ConversationKvReuse& reuse, size_t* reused_bytes) override;
    std::vector<size_t> park_prefault_sizes(int64_t positions) const override;
    model::Result save_park_cells(std::vector<core::ConversationKv>& kv, int64_t positions,
                                  core::ConversationSegmentPool* pool) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    int batch_rows() const override { return m_.batch_rows(); }

    // session_mtp.cpp
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;
    /// The slots' drafts in one chain, a row a slot (the window kernels: each row's picks are its own chain's).
    model::Result draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                              int count) override;

    // session_prompt.cpp
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    /// With other slots: a read's chunks on the grid, each read on the serving thread between their rounds (never beside
    /// them: the prompt path lends the expert tier the windows read, and gives it back before the next round).
    int prefill_window_rows() const override { return m_.slots() > 1 ? kGridRows : 0; }
    /// With no slot decoding: up to a pass of grid chunks at once, so the experts off the card are copied in once for all of them.
    /// Every chunk still ends on the grid (prefill_chunk).
    int prefill_alone_rows() const override;
    /// A last piece that can ride in a pass comes in the call of the pass before it.
    int prefill_alone_min_rows() const override;
    int prefill_beside_rows() const override { return std::numeric_limits<int>::max(); }
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                               model::ImageGrid& grid) override;
    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid grid,
                                     const model::PrefillCallbacks&) override;
    bool prefill_image_groups() const override;
    model::Result prefill_image_group(const model::PrefillImageSpan* images, int n_images,
                                      const model::PrefillCallbacks& callbacks) override {
        return read_image_group(images, n_images, callbacks, nullptr);
    }
    model::Result prefill_image_text_pair(const model::PrefillImageSpan* images, const model::PrefillTextSpan& text,
                                          const model::PrefillCallbacks& callbacks) override {
        return read_image_group(images, 2, callbacks, &text);
    }

protected:
    // session_batch.cpp: the batch driver's hooks (model/batch_driver.hpp)
    const char* batch_name() const override { return "mistral5"; }
    int64_t batch_context() const override { return m_.context(); }
    model::BatchShared& batch_shared() override;
    cudaStream_t batch_stream() const override { return stream_; }
    bool batch_reserve(const model::DecodeRequest& r, std::string& err) override;
    bool batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) override;
    bool batch_forward(const model::BatchView& v, std::string& err) override;
    void batch_take(const model::BatchView& v, int i) override;
    const int32_t* batch_draw(const model::BatchView& v, int i, std::string& err) override;
    bool batch_draw_together(const model::BatchView& v) override;
    bool batch_draw_all(const model::BatchView& v, const int32_t** picks, std::string& err) override;
    bool batch_draw_rows(const model::BatchView& v);
    bool batch_end(std::optional<cudaError_t> synced) override;
    /// Serial split batch window: one card loop over each card's batch Work and stream, hops between the per-card ranges, card 0 finishing the head. Direct launches only.
    bool split_batch_forward_impl(const model::BatchView& v, std::string& err);

private:
    friend struct ::HostKvCopyTestAccess;
    friend struct ::SaveReusingCellsTestAccess;
    friend class PromptPath;
    friend class TpPromptPath;
    /// A batch window's segment: its session's rows [row0, row0 + rows) at pos, its keys' bound.
    /// sdsa's `state` for each segment's MTP cache (a batch of drafts); -1: the caller's cache `c` for every row.
    static constexpr int kMtpState = -2;
    struct Seg {
        Session* s;
        int row0, rows;
        int64_t pos, keys;
    };
    const SdsaCache& seg_cache(const Seg& sg, int state) const;
    void stage_row_kv(int slot, bool mtp, int card = 0);
    static model::Result stale() {
        return {model::Status::Error, "mistral5: a failed read left the conversation's state unknown: start it over"};
    }
    // session_state.cpp
    /// Evict captured graphs: the single-card window/draft maps by `keep_keys`
    /// bucket, and the per-card split decode/serial-batch caches (decode keeps
    /// the `{keep_keys}` bucket; serial-batch buckets are segment-key lists, so
    /// they drop on any eviction). Split caches are cleared only after
    /// `SplitShared::sync_all()`, and graph memory is trimmed on each device
    /// that lost graphs.
    bool evict_graphs(int64_t keep_keys = -1);
    // session.cpp
    // per-card state and its indexes (one card: identity, card 0)
    int cards() const { return m_.cards(); }
    cudaStream_t stream_of(int card) const;
    CardSession& card_state(int card) { return cards_[(size_t) card]; }
    const CardSession& card_state(int card) const { return cards_[(size_t) card]; }
    int card_of_block(size_t block) const { return m_.card_of_block(block); }
    int gdp_state_index(int card, int global) const { return global - m_.gdp_lo(card); }
    int sdsa_state_index(int card, int global) const { return global - m_.sdsa_lo(card); }
    int gdp_card_of_state(int global) const;
    int sdsa_card_of_state(int global) const;
    const SdsaCache& sdsa_cache(int global) const;

    BatchCard& batch_piece(int card) { return m_.batch().card(card); }
    const BatchCard& batch_piece(int card) const { return m_.batch().card(card); }
    void* alloc(size_t bytes, bool& ok);
    bool settle(int64_t pos, std::string& err);
    void running_view(core::RunningState& st) const;
    /// The cells of `positions` positions backed (and the state with the first): false with `err`, `refused` when the
    /// pool or the card is short (nothing changed).
    bool ensure(int64_t positions, bool& refused, std::string& err, bool* host_pressure = nullptr);
    model::Result ensured(int64_t positions);
    bool take_back(std::string& err);
    int64_t keys_of(int64_t last) const;
    // session_forward.cpp
    void stage(Work& w, const int32_t* tokens, int rows, int64_t pos0);
    /// `vhead`: the head in its two stages, exact only on the rows a greedy pick or a list of at most kSamplerNarrowMax reads
    /// (1), or those and every row within kVheadDepth of the best (2: min_p with no top_k).
    bool forward(const int32_t* tokens, int rows, int64_t pos0, int head, const float* embeds, std::string& err, int vhead = 0);
    /// The last window's logits exact on every row: the whole head again over the rows' states after a two-stage one.
    bool ensure_exact_logits(std::string& err);
    bool batch_logits_stale() const { return batch_logits_ != nullptr && batch_logits_gen_ != m_.batch_round_gen(); }
    float* active_logits() const {
        return (batch_logits_ != nullptr && batch_logits_gen_ == m_.batch_round_gen()) ? batch_logits_ : logits_;
    }
    /// The split exact-logit fallback: the whole head over `head_rows` rows of `hn` (rows of
    /// `hn` in total) with `w`'s q8_1 scratch on `stream` (card 0's Work and stream), into
    /// `logits_`. Callers pass card 0's actual Work: SplitShared's card-0 Work with `tap_` for
    /// decode, the active stage's BatchCard::w with its `w.hn` for batch.
    bool ensure_exact_logits_split(Work& w, const float* hn, int rows, int head_rows, cudaStream_t stream,
                                  std::string& err);
    bool split_forward(const int32_t* tokens, int rows, int64_t pos0, int head, const float* embeds, std::string& err,
                       int vhead = 0);
    bool check(std::string& err);
    /// An adapter of these rows changes `at` in the layer the body is in.
    bool touched(const Work& w, At at) const;
    /// The steps of the rows' adapters at the layer the body is in, behind what read `x`. `z`: w.ad_z, or w.ad_zr on the routed branch.
    void adapt(const Work& w, std::initializer_list<std::pair<At, float*>> to, int64_t ld, const float* x, int rows, float* z,
               adapter::Num x_num = adapter::Num::F32);
    /// A prompt chunk's MLP from w.xf with the steps on it, kAdaptedRows rows at a time.
    void adapted_mlp(Work& w, const Mx8& up, const Mx8& down, int rows);
    /// When x is null the previous kernel wrote the input codes to w.xq or the prompt's input planes.
    void mx8(Work& w, const Mx8& m, const float* x, int rows, float* y);
    /// y [rows][ld_y] = x [rows][K] . w^T, w BF16 [n_out][K]: a window's on the BF16 GEMV, a prompt chunk's on the tensor cores.
    void bf16(const Work& work, const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y);
    void body(Work& w, int rows, int head, int64_t keys, bool window,
              int only_block = -1, int vhead = 0, int64_t prompt_end = 0,
              const std::function<void(size_t)>& progress = {});
    void body_range(Work& w, int rows, int head, int64_t keys, bool window,
                    int first_block, int end_block, int card, bool finish_head,
                    int vhead = 0, int64_t prompt_end = 0,
                    const std::function<void(size_t)>& progress = {});
    // `xq`: the input's q8_1 codes are in w.xq already (a window's stream_step wrote them)
    void gdp(Work& w, const BlockWeights& b, int rows, bool window, bool xq, int card);
    void sdsa(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos, int64_t keys,
              float* out, bool xq = false, int state = -1, int card = 0,
              int64_t prompt_end = 0);
    void sdsa_keys(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                   bool keys_only, bool xq = false, int state = -1, int card = 0);
    void moe(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring, float* out, int card = 0);
    void experts_beside(Work& w, int rows);
    void moe_start(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring, int card = 0, bool beside = false);
    void moe_finish(Work& w, const MoeWeights& mw, int rows, bool ring, float* out, const Mx8* warm = nullptr,
                    int card = 0);
    const int32_t* moe_route(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring, int card = 0);
    void decode_own(Work& w, const MoeWeights& mw, int rows, int card, const int32_t* ids);
    int chunk_from() const;
    model::Result read_image_group(const model::PrefillImageSpan* images, int n_images,
                                   const model::PrefillCallbacks& callbacks, const model::PrefillTextSpan* text);
    /// Up to `rows` rows through the prompt path; `rows` comes back as those taken (the path's buffers may hold fewer).
    bool prefill_step(const int32_t* tokens, const float* embeds, int& rows, int64_t pos0, bool& windows, std::string& err,
                      const model::PrefillCallbacks& callbacks, int base,
                      const model::PrefillImageSpan* images = nullptr, int n_images = 0,
                      const model::PrefillTextSpan* text = nullptr, int64_t kv_end = 0);
    bool prefill_step_split(const int32_t* tokens, const float* embeds, int& rows, int64_t pos0, bool& windows,
                            std::string& err, const model::PrefillCallbacks& callbacks, int base);
    bool any_prompt_began() const;
    bool prompt_end(std::string& err, bool defer_peer = false);
    bool can_resize() const;
    bool sync_experts(std::string& err);
    void window_mlp(Work& w, const Mx8& up, const Mx8& down, int rows, bool xq = false);
    void glu(Work& w, float* h, int64_t n);
    const int32_t* draw(const model::DecodeRequest& r, int t0, int rows, cudaStream_t st, std::string& err,
                        bool* compact = nullptr);
    // session_mtp.cpp
    bool mtp_history(Work& w, int64_t pos0, int rows, const int32_t* next, const float* h, std::string& err);
    /// While a draft_batch settles its slots, a slot's history rows join the batch's one call (false: no room, run them now).
    bool history_queue(int64_t pos0, int rows, const int32_t* next, const float* h);
    bool history_flush(std::string& err);
    void draft_chain(int n, int64_t keys);
    /// The checks before a chain of `n` drafts at `pos` (its state settled to pos): the drafts it can make (0: none).
    model::Result draft_ready(int64_t pos, int& n);
    void draft_rows(int rows, int n, int64_t keys);

    // session_tp2.cpp: --gpu-mode tensor; the second card's own buffers, streams and state (the first card's are the
    // session's own members)
    struct TpRank1 {
        cudaStream_t stream = nullptr, side = nullptr;
        cudaEvent_t fork_ev = nullptr, join_ev = nullptr;
        cudaEvent_t stage_ev[kStage] = {};
        std::vector<void*> bufs;
        Work w;
        core::PooledKv pk;
        uint8_t* cells = nullptr;
        std::vector<SdsaCache> caches;
        SdsaCache mtp_cache;
        float *gs = nullptr, *gs_win = nullptr, *gconv = nullptr;
        float *rec_in = nullptr, *rec_conv = nullptr, *rec_ab = nullptr;
        float *logits = nullptr, *tap = nullptr, *h_last = nullptr;
        int32_t* pick = nullptr;
        Drafts ds;
        std::map<uint64_t, core::CapturedGraph> graphs;
        std::map<uint64_t, core::CapturedGraph> settle_graphs;
    };
    bool init_tp2(std::string& err);
    void destroy_tp2();
    bool ensure_tp2(int64_t positions, bool& refused, std::string& err);
    void kv_trim_tp2(int64_t positions);
    int64_t reusable_prefix(int64_t positions, const core::ConversationKvReuse& reuse) const;
    model::Result save_cells_from(std::vector<core::ConversationKv>& kv, int64_t positions, int64_t copy_from,
                                  core::ConversationSegmentPool* pool, size_t* reused_bytes);
    void keep_restored(int64_t pos) {
        if (pos < restored_tokens_) restored_tokens_ = std::max<int64_t>(0, pos);
        if (restored_tokens_ == 0) restored_image_ = 0;
    }
    bool settle_tp2(int64_t pos, std::string& err);
    bool mtp_history_tp2(int rank, Work& w, int rows, const int32_t* staged_io, const float* h, std::string& err,
                         int mtp_slot = -1);
    bool forward_tp2(const int32_t* tokens, int rows, int64_t pos0, int head, int keep_mode, std::string& err,
                     bool exact_logits = false, bool div = false, const float* embeds = nullptr);
    void body_tp2(int rank, Work& w, int rows, int head, int64_t keys, bool window, int only_block = -1,
                  bool use_vhead = false);
    void gdp_tp2(int rank, Work& w, const BlockWeights& b, int rows, bool window, bool xq);
    void sdsa_keys_tp2(int rank, Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows,
                       const int32_t* pos, bool keys_only, bool xq = false);
    void sdsa_tp2(int rank, Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows,
                  const int32_t* pos, int64_t keys, float* out, bool xq = false);
    void shared_expert_tp2(int rank, Work& w, const MoeWeights& mw, const float* x, int rows, float* out, bool xq);
    void moe_local_tp2(int rank, Work& w, const MoeWeights& mw, int rows, const int32_t* ids, cudaStream_t st);
    bool ensure_full_logits_tp2(std::string& err);
    model::Result draft_begin_tp2(int32_t anchor, int64_t pos, int n);
    model::Result draft_end_tp2(int32_t* ids, float* conf, int max_n, int& n);
    void draft_chain_tp2(int rank, int n, int64_t keys);
    // session_tp2_draft.cpp: draft-in-verify, the verify window's MTP rows in one batched step after its head
    void div_rows_tp2(int rank, Work& w, int rows, int64_t keys);
    bool div_fits(int rows) const;   // MTP on, and the rows' exchanges fit the window pair's inbox
    bool prefill_tp2(const model::PrefillRequest& r, std::string& err);
    model::Result set_low_memory_tp2(bool low, int64_t& expert_slots);

    Mistral5Model& m_;
    const Geometry& g_;
    TpRank1 r1_;
    int32_t* keep_d_[2] = {};                // device [1] per card: the head's keep mode (1 greedy, k > 1 top k, 0 all)
    int32_t* keep_h_ = nullptr;              // portable pinned [kStage]
    int32_t* mtp_io_h_ = nullptr;            // portable pinned [kStage][4 w_.R]: the MTP history's tokens and positions
    cudaEvent_t mtp_io_ev_[2][kStage] = {};  // a staging slot's copy done, before it is written again
    uint64_t mtp_stage_n_ = 0;
    float* r1_logits_host_ = nullptr;        // host link: mapped [w_.R][second card's head rows]
    float* r1_logits_dev0_ = nullptr;
    float* r1_logits_dev1_ = nullptr;
    float* r0_logits_ = nullptr;             // striped head: the first card's [w_.R][its head rows]
    bool head_full_ = true;                  // false after a greedy head kept the second card's half: gathered when read
    int adapter_ = adapter::Bank::kBase;     // the conversation's (set_adapter)
    bool adapted_ = false;                   // the rows staged last have adapters
    int adapt_card_ = 0;                     // the card body_range is running on (adapt's table device)
    int layer_ = -1;                         // with adapters: the layer the body is in, by its mixer
    bool head_exact_ = true;                 // false when mx_vhead ran: the exact head runs when the logits are read
    bool last_tp_greedy_ = false;            // the head's finish wrote the greedy picks into pick_
    void* vhead_scr_[2] = {};                // mx_vhead's scratch per card (zeroed once)
    std::unordered_set<uint32_t> tp_warmed_; // window shapes whose kernels a capture already loaded
    std::unordered_map<uint64_t, uint64_t> graph_lru_;
    uint64_t graph_use_ = 0;
    bool window_cold_ = false;               // the last decode_window ran uncaptured (window_cold)
    double capture_ms_ = 0.0;                // host ms the last round spent capturing graphs (window_capture_ms)
    std::set<uint64_t> ds_nocapture_;        // drafter shapes whose capture found no device memory
    std::map<uint64_t, core::CapturedGraph> settle_graphs_;
    std::set<uint64_t> settle_nocapture_;
    TpPromptPath* tp_prompt_ = nullptr;
    // Draft-in-verify (tensor mode, greedy windows): a verify window whose MTP cache holds every position before it runs
    // its rows' MTP step (tap[i], pick[i]) at its positions, so its settle needs no MTP history and the drafter's first
    // step for the accepted row (the first whose pick is not the next row's token) is already made.
    int64_t mtp_exact_ = -1;                 // one-shot, set by draft_begin_tp2: the next window at it with mtp_anchor_
    int32_t mtp_anchor_ = -1;                // first has the MTP row of the position before it in the cache
    bool div_win_ = false;                   // the last window ran its MTP rows; their picks:
    std::vector<int32_t> div_pick_;
    bool div_ready_ = false;                 // settled at div_pos_ with div_anchor_ the accepted row's pick: ds.hin holds
    int64_t div_pos_ = -1;                   // that row's MTP state and div_tok_ / div_prob_ its draft
    int32_t div_anchor_ = -1, div_a_ = -1, div_tok_ = -1;
    float div_prob_ = 0.f;
    int32_t* div_d_[2] = {};                 // device [4] per card: the accepted row, its draft, its probability (bits)
    int32_t* div_h_ = nullptr;               // pinned [4]: the first card's
    cudaStream_t stream_ = nullptr;
    // a window's routed experts run beside the block's mixer and shared expert: forked to side_ after the block's
    // reads, joined before their merge
    cudaStream_t side_ = nullptr;
    cudaEvent_t fork_ev_ = nullptr, join_ev_ = nullptr;
    std::vector<void*> bufs_;
    std::vector<void*> pinned_;
    Work w_;                                  // a window's (the shared BatchScratch::solo)
    std::vector<CardSession> cards_;          // [card]: its cells, caches and fixed state (card 0 also has the head)
    int64_t cs_ = 0;                          // the cell stride of the conversation image (every card's cells)
    int64_t backed_ = 0;                      // the positions backed
    SdsaCache mtp_cache_;                     // the MTP block's cache (card 0)
    int64_t cells_valid_ = 0;                 // positions with completed cells in VRAM
    uintptr_t restored_image_ = 0;            // kv.data() of the image last restored into this slot
    int64_t restored_tokens_ = 0;             // prefix still matching that restored image
    bool idle_kept_ = false;                  // kv_trim(0) kept fixed state and first cell granule mapped for reuse
    std::vector<uint8_t*> kv_layers_;         // per-layer contiguous KV ranges in host NUMA VMM
    std::vector<int64_t> kv_layer_cs_;        // per-layer KV row stride in bytes
    uint8_t* idx_cells_ = nullptr;            // the indexer keys' range in VRAM (host-VMM layout)
    int64_t idx_cs_ = 0;                      // the indexer keys' row stride
    std::map<uint64_t, core::CapturedGraph> graphs_;   // by window shape: keys' bound, head rows, rows
    std::set<uint64_t> direct_;
    std::set<uint64_t> nocapture_;   // shapes whose graph found no device memory: they run direct
    float* logits_ = nullptr;                // [w_.R][V]
    float* batch_logits_ = nullptr;          // points into batch().logits while batch_logits_gen_ matches the current round
    uint64_t batch_logits_gen_ = 0;
    float* lp_ = nullptr;
    float* tap_ = nullptr;                   // [w_.R][E] the last window's rows' final normed states
    float* h_last_ = nullptr;                // [E] the previous state, immediately before tap_
    int64_t win_pos_ = 0;                    // the last window's first position and rows (0 rows: settled)
    int win_rows_ = 0;
    bool win_inplace_ = false;   // the window's one row updated the kept states in place: settle has nothing to copy
    bool win_conv_inplace_ = false;   // a batch window's one row also advanced the convolution histories: settle has nothing to commit
    int win_row0_ = 0;                       // its first row in the window it shared with other sessions
    std::vector<int32_t> win_tok_;           // its tokens
    int64_t mtp_next_ = 0;                   // the MTP caches hold earlier positions, h_last_ holds this row
    Drafts ds_;
    int32_t *pick_ = nullptr, *pick_h_ = nullptr, *io_h_ = nullptr;
    cudaEvent_t stage_ev_[kStage] = {};
    uint64_t stage_n_ = 0;
    std::vector<int32_t> hist_;
    bool stale_ = false;
    const std::function<bool()>* stop_ = nullptr;   // the read in hand's stop test (prefill_chunk only)
    core::HeadDraws draws_;
    int32_t* d_hist_ = nullptr;
    size_t d_hist_len_ = 0;
    int history_len_ = 0;
    kernels::SamplerParams sampling_;
    // Drawn MTP drafts (TP=2): eligibility bundle computed at decode entry + the last chain's record.
    bool drawn_active_ = false;              // this request may draw its drafts (see decode_window)
    TpDraftDrawParams* draw_hp_ = nullptr;   // pinned staging for both ranks' draw_params copies
    uint64_t drawn_seed_ = 0;
    float drawn_temp_ = 0.0f;
    uint64_t launch_seq_ = 0;                // incremented per drawn-mode draft_begin (fresh Philox variates)
    bool rec_valid_ = false;                 // a completed chain's record awaits its verifying draw()
    bool rec_drawn_ = false;                 // that chain ran in drawn mode
    int64_t rec_pos_ = -1;                   // the window position it drafted for
    int32_t rec_anchor_ = 0;                 // the anchor token it started from
    int rec_drafts_ = 0;                     // drafts draft_end_tp2 returned for it
    int64_t pend_pos_ = -1;                  // the in-flight chain's stamp (published by draft_end_tp2)
    int32_t pend_anchor_ = 0;
    bool pend_drawn_ = false;
    int head_rows_ = 0;
    PromptPath* prompt_ = nullptr;
    std::vector<Seg> segs_;                  // the leader's, while a batch window is staged and run
    int64_t batch_keys_ = 0;                // greatest key bucket in the verification window
    bool any_head_ = false;
    int scan_fork_ = -1;
    bool join_pending_ = false;
};

}  // namespace basalt::models::mistral5
