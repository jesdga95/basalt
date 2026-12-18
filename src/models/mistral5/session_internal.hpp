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
#include "basalt/kernels/sampler.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "models/mistral5/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

constexpr int kStage = 4;   // pinned staging slots for a call's tokens and positions

/// The forward's scratch for `R` rows (a decode window's, or a prompt slice's).
struct Work {
    int R = 0;
    float *streams = nullptr;                                   // [R][kStreams][E]
    float *xa = nullptr, *xr = nullptr, *xf = nullptr;          // the mixer's, the routed experts' and the shared expert's input
    float *upd = nullptr, *routed = nullptr, *hn = nullptr;     // [R][E]
    float *proj = nullptr;                                      // [R][max(gdp_in, attn_qkv) rows]
    float *conv = nullptr, *ab = nullptr;                       // a prompt slice's convolution and decay rows
    float *go = nullptr, *gn = nullptr;                         // [R][gdp out]
    float *xln = nullptr, *iq = nullptr, *kw = nullptr, *qf = nullptr, *qw = nullptr;
    float *att = nullptr, *ffh = nullptr;
    void* xq = nullptr;                                         // q8_1 rows of the widest product input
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
    int32_t* io = nullptr;                                      // tokens [R], positions [R]
};

/// The forward's scratch of `R` rows for `context` positions: taken into `bufs`, or (bufs null) only counted into `bytes`.
bool work_layout(Work& w, const Geometry& g, int R, int64_t context, std::vector<void*>* bufs, uint64_t* bytes);

/// What a batch window of up to kBatchRows rows runs on, one for the model: windows run one at a time, so every session's
/// takes the same scratch and logits (a session's own hold only its caches and states).
struct BatchScratch {
    Work w;
    float* logits = nullptr;            // [kBatchRows][V]
    std::vector<void*> bufs;
    ~BatchScratch();
};
/// The device bytes of the batch window's scratch for `context` positions.
uint64_t batch_scratch_bytes(const Geometry& g, int64_t context);
/// Takes the batch window's scratch; false (and `err`) when the card cannot hold it.
bool batch_scratch_init(BatchScratch& b, const Geometry& g, int64_t context, std::string& err);

/// The MTP block's chain: its scratch (one row), its inputs and its graphs by draft count.
struct Drafts {
    Work w;
    float* hin = nullptr;       // [E] the hidden state the first step reads
    float* cat = nullptr;       // [2E]
    float* x = nullptr;         // [E] the block's input after the projection
    float* res = nullptr;       // [E]
    float* logits = nullptr;    // [V]
    float *lp = nullptr, *lp_scr = nullptr;
    int32_t* io = nullptr;      // [0] the first step's position, [1] its token, [2..] each draft
    int32_t* io_h = nullptr;    // pinned
    float* lp_h = nullptr;      // pinned
    std::map<int, core::CapturedGraph> graphs;
    std::set<int> direct;
    int pending = 0;
};

class Session final : public model::ModelSession {
public:
    explicit Session(Mistral5Model& m) : m_(m), g_(m.geo()) {}
    ~Session() override;
    bool init(std::string& err);

    // session_decode.cpp
    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result set_history(const int32_t* tokens, int64_t n) override;
    model::Result set_low_memory(bool low, int64_t& expert_slots) override;
    std::string info_words() const override;
    ExpertCounts expert_counts() const override;
    std::vector<CardExperts> experts_by_card() const override;
    int max_window() const override { return m_.drafts() > 0 ? m_.drafts() + 1 : 1; }
    int max_verify_window() const override { return kRows; }
    bool copy_drafts() const override { return true; }
    std::pair<int, int> routed_experts() const override { return {g_.n_used, g_.n_expert}; }

    // session_batch.cpp
    int batch_rows() const override { return m_.slots() > 1 ? kBatchRows : 0; }
    int round_rows(int slots) const override { return slots > 1 ? std::min(slots, kBatchRows) : kRows; }
    model::Result decode_batch(model::ModelSession* const* sessions, const model::DecodeRequest* reqs, int n) override;

    // session_mtp.cpp
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;

    // session_prompt.cpp
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                               model::ImageGrid& grid) override;
    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid grid) override;

private:
    friend class PromptPath;
    static model::Result stale() {
        return {model::Status::Error, "mistral5: a failed read left the conversation's state unknown: start it over"};
    }
    // session.cpp
    void* alloc(size_t bytes, bool& ok);
    bool work_init(Work& w, int R, std::string& err);
    bool settle(int64_t pos, std::string& err);
    int64_t keys_of(int64_t last) const;
    // session_forward.cpp
    void stage(Work& w, const int32_t* tokens, int rows, int64_t pos0);
    /// One row a slot: the tokens and positions of a batch window to the card.
    void stage_rows(Work& w, const int32_t* tokens, const int64_t* pos, int rows, Session* const* slots, int nseg = 0);
    bool prompt_window(const int32_t* tokens, int rows, int64_t pos0, std::string& err);
    /// The slot tables of the batch window being run, as a launch's arguments: row i is one segment, its slot's states and caches.
    GdpSlots batch_gdp(int state, int rows) const;
    SdsaRows batch_sdsa(int layer, int rows) const;
    bool forward(const int32_t* tokens, int rows, int64_t pos0, int head, const float* embeds, std::string& err);
    bool check(std::string& err);
    /// Rows past a window's: a prompt chunk's, on the tensor cores and the experts staged (a batch window's are decode rows).
    bool prompt_rows(int rows) const { return rows > (in_batch_ ? kBatchRows : kRows); }
    void mx8(Work& w, const Mx8& m, const float* x, int rows, float* y, bool quantize = true);
    /// y [rows][ld_y] = x [rows][K] . w^T, w BF16 [n_out][K]: a window's on the BF16 GEMV, a prompt chunk's on the tensor cores.
    void bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y);
    /// `slots` (null: this session's rows): the batch window's row i belongs to slots[i], whose caches and states it reads and
    /// writes: one row a slot, the DeltaProduct states moved on in place.
    void body(Work& w, int rows, int head, int64_t keys, bool window, Session* const* slots = nullptr);
    void gdp(Work& w, const BlockWeights& b, int rows, bool window, Session* const* slots = nullptr);
    void sdsa(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos, int64_t keys,
              float* out, Session* const* slots = nullptr, int layer = 0);
    void sdsa_keys(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                   bool keys_only, Session* const* slots = nullptr, int layer = 0);
    void moe(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring, float* out);
    void moe_start(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring);
    void moe_finish(Work& w, const MoeWeights& mw, int rows, bool ring, float* out);
    void decode_experts(Work& w, const MoeWeights& mw, int rows, bool ring);
    int chunk_from() const;
    /// Up to `rows` rows through the prompt path; `rows` comes back as those taken (the path's buffers may hold fewer).
    bool chunk(const int32_t* tokens, const float* embeds, int& rows, int64_t pos0, std::string& err);
    bool prompt_end(std::string& err);
    bool ensure_records(std::string& err);
    void shared_expert(Work& w, const MoeWeights& mw, const float* x, int rows, float* out);
    /// The picks of `rows` rows of the logits, on `on` (null: this session's stream).
    const int32_t* draw(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t on = nullptr);
    // session_mtp.cpp
    bool mtp_history(Work& w, int64_t pos0, int rows, const int32_t* next, const float* h, std::string& err);
    void draft_chain(int n);

    Mistral5Model& m_;
    const Geometry& g_;
    cudaStream_t stream_ = nullptr;
    std::vector<void*> bufs_;
    std::vector<void*> pinned_;
    Work w_;                                  // a window's
    std::vector<SdsaCache> caches_;           // [sparse attention layer]
    SdsaCache mtp_cache_;
    // the DeltaProduct states: kept ([layer][heads][V][K]), a window's after its last row, its convolution histories
    // ([layer][conv - 1][conv_cols]); a window's rows' inputs, convolutions and decays ([layer][kRows][...])
    float *gs_ = nullptr, *gs_win_ = nullptr, *gconv_ = nullptr;
    float *rec_in_ = nullptr, *rec_ab_ = nullptr;   // a multi-row window's records (null until the first one: lean_)
    bool lean_ = false, rec_ready_ = true;
    bool whole_ = false;   // the window being run is kept whole as it goes (no records)
    size_t gs_floats_ = 0;
    std::map<uint64_t, core::CapturedGraph> graphs_;   // by window shape: keys' bound, head rows, rows
    std::set<uint64_t> direct_;
    std::set<uint64_t> nocapture_;   // shapes whose graph did not fit in device memory: they run uncaptured
    std::map<std::vector<uint64_t>, core::CapturedGraph> batch_graphs_;   // by keys' bound and rows: the slots are in tables
    std::set<std::vector<uint64_t>> batch_direct_;
    std::set<std::vector<uint64_t>> batch_nocapture_;   // keys whose graph did not fit in device memory: they run uncaptured
    float* logits_ = nullptr;                // [kRows][V]
    float* lp_ = nullptr;
    float* tap_ = nullptr;                   // [kRows][E] the last window's rows' final normed states
    float* h_last_ = nullptr;                // [E] the state of the row before mtp_next_
    int64_t win_pos_ = 0;                    // the last window's first position and rows (0 rows: settled)
    int win_rows_ = 0;
    bool in_batch_ = false;                  // a batch window's body is running (or being captured)
    int seg_n_ = 0, seg_max_ = 0;            // a batch window of one multi-row segment (a prompt's rows): its segments and their most rows
    // A batch window's slot tables on the card (rewritten with its staging, so a graph holds for any set of slots): a segment a
    // row, each DeltaProduct layer's convolution state and state of each row, each sparse layer's cache of each row.
    struct BatchTabs {
        uint8_t* base = nullptr;
        Seg* segs = nullptr;
        float** gconv = nullptr;
        float** gstate = nullptr;
        SdsaCache* caches = nullptr;
        size_t bytes = 0;
    } btab_;
    uint8_t* btab_h_ = nullptr;              // pinned: the tables of each staging slot
    bool win_in_place_ = false;              // a batch window's row: the DeltaProduct states are already past it
    std::vector<int32_t> win_tok_;           // its tokens
    int64_t mtp_next_ = 0;                   // the MTP's caches hold the positions before it; h_last_ is the row before it
    Drafts ds_;
    int32_t *pick_ = nullptr, *pick_h_ = nullptr, *io_h_ = nullptr;
    cudaEvent_t stage_ev_[kStage] = {};
    uint64_t stage_n_ = 0;
    std::vector<int32_t> hist_;
    bool stale_ = false;
    core::HeadDraws draws_;
    int32_t* d_hist_ = nullptr;
    size_t d_hist_len_ = 0;
    int history_len_ = 0;
    kernels::SamplerParams sampling_;
    int head_rows_ = 0;
    int64_t lookups_ = 0;
    PromptPath* prompt_ = nullptr;
};

}  // namespace basalt::models::mistral5
