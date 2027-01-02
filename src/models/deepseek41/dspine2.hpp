// src/models/deepseek41/dspine2.hpp - the DSpine2 drafter (three hyper-connected stages over the target's own window and
// layer-20 caches, a shortlist of 1,024 tokens per slot and a one-hop tail) as the sessions drive it.
//
// The drafter runs on the card that holds the target's caches and output matrix.  Per session window it keeps the last
// fused hidden row, its own window latents and the selected layer-20 rows; the target's rings and cache are read in
// place.  A call sequence is commit_rows() for the rows a window kept, then draft_begin()/draft_end() or draft_batch().
// Rows whose own latents are unknown (a restored chat) are read from the target's ring alone.
//
// The model is Tencent's DSpine (Apache-2.0, https://github.com/Tencent/DSpine) without its two-hop token spine.
#pragma once

#include "basalt/models/deepseek41/attn_index.hpp"
#include "models/deepseek41/dspark.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace basalt::models::deepseek41 {

class DsModel;

struct Dspine2StepInput {
    int window = -1;
    int64_t pos0 = 0;                  ///< first committed position of this batch
    int n_rows = 0;                    ///< committed rows
    const float* d_aux = nullptr;      ///< device [n_rows][4][5120]: stream means before layers 21, 37, 38, 39
    const float* d_hl40 = nullptr;     ///< device [n_rows][5120]: the output matrix's input (after the final norm)
    const int32_t* d_idx32 = nullptr;  ///< device [512]: layer 32's rows for position pos0 + n_rows - 1; null: not known
    const int32_t* d_idx36 = nullptr;  ///< device [512]: layer 36's, given together with d_idx32
    void* ready_stream = nullptr;      ///< the stream that writes the arrays above; its later work waits until they are read
};

/// The target's caches; the last commit's ready_stream, or work that is done, wrote them.
struct Dspine2DraftContext {
    const void* win_ring[3] = {};      ///< the target's window rings of layers 37, 38, 39: [win_cap][528] FP8 rows
    int win_cap = kWindowSlots;
    const void* glob_kv = nullptr;     ///< the target's layer-20 cache: [glob_cap][288] FP4 rows, row = position
    int64_t glob_cap = 0;
};

class Dspine2Drafter {
public:
    struct Impl;
    explicit Dspine2Drafter(std::unique_ptr<Impl> i);
    ~Dspine2Drafter();

    /// Loads the pack's dspine2/gguf section onto `device` with the model's start (`main.planning()`), and the token table
    /// into pinned host memory, where the tail reads the rows of the tokens it draws. `windows`: the number of sessions.
    static std::unique_ptr<Dspine2Drafter> create(const DsModel& main, int device, int windows, std::string& err);

    int open_window();                             ///< the next free window, -1 when all are taken
    int feature_slot(int il) const;                ///< 0..3 for layers 21, 37, 38, 39, else -1
    int feature_floats() const;                    ///< floats of one row of d_aux
    int max_block_drafts() const;                  ///< 5..8
    int device() const;
    uint64_t device_bytes() const;
    int experts() const;                           ///< routed experts of each stage

    /// Takes the rows a window committed.  Rows come in order; a rewind is a forget_from() before the next commit.
    bool commit_rows(const Dspine2StepInput& in, std::string& err);
    /// Starts the block that proposes positions pos + 1 .. pos + n_out after `anchor` at `pos`.
    bool draft_begin(int w, int32_t anchor, int64_t pos, int n_out, const Dspine2DraftContext& ctx, std::string& err,
                     const DsparkDrawMeta* draw = nullptr);
    bool draft_end(DsparkDraft& out, std::string& err);
    bool draft_batch(const DsparkBatchItem* items, const Dspine2DraftContext* ctxs, int count, DsparkDraft* out,
                     std::string& err);

    void forget_from(int w, int64_t pos);          ///< drops what is known of positions >= pos
    void reset(int w);

private:
    std::unique_ptr<Impl> p_;
};

}  // namespace basalt::models::deepseek41
