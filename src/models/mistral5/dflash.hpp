// src/models/mistral5/dflash.hpp - Mistral 5's DFlash 2 block drafter (the pack's `dflash2` section, meta.dflash2:
// tools/convert/dflash2_attach.py), in place of the MTP block on one card or beside a peer.
//
// Its context is the target: for each readout sublayer, the normed mix of the streams that sublayer's mixer reads (the
// sublayer number one past the last is the final readout, the row the head reads), per row, side by side (the taps). They
// are projected (fc), normed (hidden_norm) and, per drafter layer, keyed (k, k_norm, RoPE) and valued (v) into the session's
// ring of that layer at the row's position. Only kept rows are committed.
// A draft: one block of `block` rows at positions pos .. pos + block - 1, the anchor (the token at pos) then the mask token,
// each the model's embedding row; the drafter's layers (spec/dflash2_block.hpp); rows 1 .. block - 1 normed (norm) and scored
// by the model's head; the selector's walk through each row's best candidates picks the drafts, each with its chance. The
// model checks every draft: drafts change only the speed.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/spec/dflash2_block.hpp"
#include "models/mistral5/pack.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

struct Mx8;

/// The drafter's shape, from meta.dflash2.
struct DflashGeometry {
    int layers = 0, block = 0, mask_id = 0, window = 0, n_head = 0, n_kv = 0, hd = 0, ff = 0, conv_group = 0;
    int rank = 0, top_k = 0;
    float theta = 0.f, eps = 1e-6f;
    std::vector<int> readouts;   ///< the sublayers it taps, in the fc's order; the pattern's length: the final readout

    /// The tap slot of the readout before sublayer `layer` (Block::layer), or -1.
    int tap_slot(int layer) const {
        const auto it = std::find(readouts.begin(), readouts.end(), layer);
        return it == readouts.end() ? -1 : (int) (it - readouts.begin());
    }
    /// A ring's cells: a window and room past it for a block and a verify window's rows.
    int64_t ring_cells() const { return (int64_t) window + 64; }
    /// One session's rings: fp16 keys and values of every layer.
    uint64_t ring_bytes() const { return (uint64_t) layers * 2 * ring_cells() * n_kv * hd * 2; }
};

/// The start runs the pack's block drafter: one card or beside a peer, drafting on. A tensor pair keeps the MTP block.
inline bool dflash_runs(const model::LoadRequest& req, bool pack_has_drafter) {
    return pack_has_drafter && req.spec >= 2 &&
           (req.gpus.cards.size() <= 1 || req.gpus.mode == program::GpuMode::Peer);
}

/// A projection as the window gemm reads it: BF16 rows, Q8 planes or NVFP4 planes (`scale` its fp32 multiplier).
struct DflashMat {
    const uint8_t* w = nullptr;
    const float* scale = nullptr;
    int64_t rows = 0, K = 0;
    kernels::wgemm::Format fmt = kernels::wgemm::Format::Bf16;
};
struct DflashLayer {
    DflashMat q, k, v, o, gate, up, down, conv_a, conv_f;
    spec::dflash2::LayerVecs vecs;
};
struct DflashWeights {
    DflashMat fc, sel_h;                               ///< [E][readouts E], [rank][E]
    const float *hidden_norm = nullptr, *norm = nullptr;
    const uint16_t *pred = nullptr, *succ = nullptr;   ///< BF16 [vocab][rank]
    std::vector<DflashLayer> layers;
};

/// What the drafter reads of the model it drafts for.
struct DflashTarget {
    const uint16_t* embedding = nullptr;   ///< BF16 [vocab][E], device-readable
    const Mx8* head = nullptr;             ///< the head that scores the candidates
    const int32_t* head_map = nullptr;     ///< a subset head's rows' tokens; null: row r is token r
    int n_vocab = 0;
};

/// One session's drafter: its rings, what they hold, and its last block's drafts.
struct DflashState {
    std::vector<uint16_t*> k, v;   ///< [layer] [cells][n_kv][hd], position p in cell p % cells
    int64_t from = 0;              ///< the lowest position the rings hold of this conversation
    int64_t end = 0;               ///< the position after the last committed row
    int pending = 0;               ///< drafts the last draft() started
    int slot = 0;                  ///< where take() finds them: a place of its own among the model's sessions (open)

    /// The conversation stands at `pos` and the rings hold none of it.
    void reset(int64_t pos) { from = end = pos, pending = 0; }
    /// The conversation goes on at `pos`: the rows past it are gone, and rings that end anywhere else start over there.
    void resume_at(int64_t pos) {
        if (end > pos && from < pos) end = pos;   // fewer rows stayed than were kept
        if (end != pos) reset(pos);               // rows ran that it was not given
    }
};

/// A session's rows in a commit of several: tap rows row0 .. row0 + rows - 1 at positions pos .. pos + rows - 1.
struct DflashCommit {
    DflashState* st = nullptr;
    int row0 = 0, rows = 0;
    int64_t pos = 0;
};
/// A session's block in a draft of several (draft()'s arguments).
struct DflashDraft {
    DflashState* st = nullptr;
    int32_t anchor = 0;
    int64_t pos = 0;
    int n = 0;
};

struct DflashScratch;

/// The drafter: its weights and scratch (the model's), working on its sessions' DflashStates. Every call queues its work on
/// the stream it is given. A session's cells and drafts are the same bits whichever sessions share its call.
class Dflash {
public:
    Dflash();
    ~Dflash();
    Dflash(const Dflash&) = delete;
    Dflash& operator=(const Dflash&) = delete;

    // dflash_load.cpp
    /// meta.dflash2 checked against the model's widths; false with `err` when the engine cannot run it.
    static bool parse(const core::Json& meta, const Geometry& g, uint64_t section_bytes, DflashGeometry& out, std::string& err);
    /// The device bytes of the weights.
    static uint64_t weight_bytes(const Pack& pack);
    /// Reads the section's weights to the current device.
    bool load(const Pack& pack, std::string& err);

    // dflash.cpp
    /// The device bytes of the scratch and the rings of `slots` sessions, for verify windows of `window_rows` rows (a batch
    /// window's, every slot's together). Needs a current CUDA device: the window gemm's workspace is planned for it.
    static uint64_t work_bytes(const DflashGeometry& d, const Geometry& g, int head_rows, int window_rows, int slots);
    /// Allocates the scratch and the slots' rings, after load and once the target's head is in place.
    bool init(const DflashTarget& target, const Geometry& g, int window_rows, int slots, std::string& err);
    /// Gives a session its rings and its place for drafts: the slots' in turn; a session past them gets rings of its own and
    /// shares a place.
    bool open(DflashState& st, std::string& err);

    const DflashGeometry& geo() const { return d_; }
    int drafts() const { return d_.block - 1; }
    /// The taps, bf16 [rows][readouts][E]: row r's of slot j at taps + r * tap_ld() + j * E.
    int64_t tap_ld() const { return (int64_t) d_.readouts.size() * E_; }
    uint16_t* window_taps() const { return window_taps_; }   ///< a verify window's rows; the address never changes
    uint16_t* prompt_taps() const { return prompt_taps_; }   ///< prompt_rows() rows: a read's latest
    int prompt_rows() const { return (int) d_.ring_cells(); }

    /// Tap rows taps[0 .. rows) become the context of positions pos .. pos + rows - 1. A gap or a step back before `end` is
    /// handled: the rings keep what still precedes `pos`.
    bool commit(DflashState& st, const uint16_t* taps, int rows, int64_t pos, cudaStream_t s, std::string& err);
    /// commit() for several sessions, each once, their products run together. The segments' tap rows may have others between.
    bool commit_batch(const DflashCommit* c, int count, const uint16_t* taps, cudaStream_t s, std::string& err);
    /// Starts a block after `anchor`, the token at `pos` == st.end; st.pending is its drafts, at most `n` (0: none).
    bool draft(DflashState& st, int32_t anchor, int64_t pos, int n, cudaStream_t s, std::string& err);
    /// draft() for several sessions, each once, their blocks run together. One that cannot start gets no drafts.
    bool draft_batch(const DflashDraft* d, int count, cudaStream_t s, std::string& err);
    /// The last block's drafts and chances, once the stream has been synchronized. They stay until the session's next block.
    void take(DflashState& st, int32_t* ids, float* conf, int max_n, int& n);

private:
    friend struct DflashTestAccess;   // the tests' view of the weights and the scratch
    DflashGeometry d_;
    DflashWeights w_;
    DflashTarget t_;
    int64_t E_ = 0;
    int slots_ = 1, opened_ = 0;
    uint8_t* rings_ = nullptr;   ///< the slots' rings, one after the other
    uint16_t *window_taps_ = nullptr, *prompt_taps_ = nullptr;
    std::unique_ptr<DflashScratch> s_;
    std::vector<void*> bufs_, pinned_;
};

}  // namespace basalt::models::mistral5
