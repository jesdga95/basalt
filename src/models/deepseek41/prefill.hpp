// src/models/deepseek41/prefill.hpp - batched prompt processing for DeepSeek-V4.1: a chunk of tokens per layer call.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::model { struct PrefillCallbacks; }

namespace basalt::models::deepseek41 {

class DsModel;
class LayerOps;

/// lab: one conversation's rows in a read that several share (Prefill::run_parts).
struct PrefillPart {
    LayerOps* ops[2] = {nullptr, nullptr};   ///< its layer ops by card (the same twice on one card)
    const int32_t* tokens = nullptr;
    int n = 0;
    int64_t pos0 = 0;
    std::vector<int32_t>* hist = nullptr;    ///< its token history, extended here
    bool left = false;                       ///< set by the read: some of its rows stopped short of the last layers (Prefill::left_rows)
    std::function<void(int layer, const float* x, int T, void* stream)> tap;    ///< as Prefill::layer_tap, for its own rows
    std::function<bool(int T, int64_t pos0, std::string& err)> done;            ///< as Prefill::chunk_done
};

class Prefill {
public:
    virtual ~Prefill() = default;
    /// Optional: queued at the start of each layer with its streams [T][4][n_embd], on the chunk's stream.
    std::function<void(int layer, const float* x, int T, void* stream)> layer_tap;
    /// Optional: a chunk of T tokens at pos0 has run; false with `err` fails the read.
    std::function<bool(int T, int64_t pos0, std::string& err)> chunk_done;
    /// Runs tokens[0..n) at positions pos0.. through the layers, chunk by chunk, leaving the layer state exactly as
    /// n single-token steps would for what any token from the read's stop on reads. `rows_after`: positions between these
    /// tokens and the stop (-1 unknown): rows further from it than the layers past the first ratio-1 layer can see stop at
    /// that layer's compressor. `hist` is the session's token history (extended here).
    virtual bool run(const int32_t* tokens, int n, int64_t pos0, int64_t rows_after, std::vector<int32_t>& hist,
                     std::string& err, const model::PrefillCallbacks& callbacks,
                     const int32_t* next_tokens = nullptr, int next_n = 0) = 0;
    /// lab: several conversations' tokens in the same chunks: an expert that more than one of them needs is read once. Of the conversation at the head of a chunk, the longest, the rows
    /// far from its end stop where they would in a read of its own; every other row runs through all layers.
    virtual bool run_parts(std::vector<PrefillPart>&, std::string&, const model::PrefillCallbacks&) { return false; }
    /// The last run left rows short of the last layers.
    virtual bool left_rows() const = 0;
    /// The same for n rows of input embeddings [n][n_embd] (an encoded picture) in place of token embeddings. The
    /// rows take the image router bias and no Engram; they enter `hist` as -1 (a dead id for the n-gram hash).
    virtual bool run_embeddings(const float* rows, int n, int64_t pos0, std::vector<int32_t>& hist, std::string& err,
                                const model::PrefillCallbacks& callbacks) = 0;
    /// Drains and discards any prefetched next-chunk Engram reads (e.g. on prompt end, rewind or history restore).
    virtual void cancel_ahead() {}
    /// Opens temporary split-mode PeerShare helpers borrowing the idle partner GPU when free VRAM permits. Safe to
    /// skip or fail softly: the run proceeds on a single card per half when VRAM is tight.
    virtual void open_split_shares(int total_tokens, bool allow_skip = true) {
        (void) total_tokens;
        (void) allow_skip;
    }
    /// Closes any temporary split-mode PeerShare helpers so decode keeps 100% of VRAM.
    virtual void close_split_shares() {}
    /// Best-effort allocation of second-chunk workspaces for dual-chunk layer-major prefill when free VRAM allows.
    virtual bool try_enable_dual(uint64_t after_bytes, uint64_t min_free_bytes) { (void) after_bytes; (void) min_free_bytes; return false; }
    /// Token capacity this workspace was allocated for.
    virtual int capacity() const = 0;
    /// Rebinds this workspace to another session's LayerOps and streams without reallocating device memory.
    virtual bool rebind(LayerOps* const ops[2], void* const stream[2], std::string& err) = 0;
    /// Detaches from the current session's LayerOps, streams, and callbacks while keeping device workspaces alive.
    virtual void detach() = 0;
};

/// lab: LAB_NARROW=1: the most rows of a chunk that go through the second card's layers when the rest stops at the layer where it begins (0: all of them, or there is no such card).
int narrow_rows(const DsModel& model);

/// `ops` and `stream` (a cudaStream_t) outlive the result.
std::unique_ptr<Prefill> make_prefill(DsModel& model, LayerOps& ops, void* stream, int max_chunk,
                                      std::string& err, bool peer_windows = false);

/// With gpu-mode split: the layers below `model.split_at()` run on `ops[0]` and `stream[0]`, the rest on `ops[1]` and
/// `stream[1]` (cudaStream_t); the chunks' state crosses the cut through the object's staging. They outlive the result.
std::unique_ptr<Prefill> make_prefill(DsModel& model, LayerOps* const ops[2], void* const stream[2], int max_chunk,
                                      std::string& err, bool wide = true);   // lab: wide: every row may go through all layers (no LAB_NARROW)

}  // namespace basalt::models::deepseek41
