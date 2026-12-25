// src/models/dory2/forward.hpp - the forward pass of one conversation's rows, decode windows and prompt chunks alike.
//
// Every product, norm and recurrence gives a row the same bits at any row count, so a token's logits do not depend on
// how its prompt was cut.
#pragma once

#include "models/dory2/weights.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::dory2 {

constexpr int kMaxRows = 256;   ///< rows one pass takes; wider products are slower a row
constexpr int kStage = 4;       ///< pinned staging slots for a call's tokens
constexpr int kWindowRows = 8;  ///< rows one decode window takes
constexpr int kBatchRows = 64;  ///< rows, and chats, one batch pass takes

constexpr int kDeferLanes = 4;  ///< from this many chats of one row on, a pass logs the GDP state's update every other token

struct DecodeGraphs;            ///< the captured one-row decode (forward.cpp)

/// One conversation's device state. K and V are [instance][context][n_kv_head][head_dim] fp16, each its own allocation.
struct Cache {
    float* gdp = nullptr;       ///< [instance] blocks of StateSize::gdp_floats
    uint16_t *k = nullptr, *v = nullptr;
    int64_t context = 0;
    float* log = nullptr;       ///< [instance] GDP updates of GdpShape::log_floats; null: the state is written every token
    bool pending = false;       ///< log holds the last token's update, which gdp does not have yet (Forward::flush)
    int loops = 0;
    int run_loops = 0;          ///< loops a pass runs (0: loops); the slots stay those of loops (a borrowed run)
    int cond_loops = 0;         ///< the loop rows a pass takes (0: run_loops); the output takes row(cond, cond - 1)
};

/// One chat's rows of a batch pass: rows first .. first + rows - 1 of the pass, at positions pos.. of its cache.
struct Lane {
    Cache* c = nullptr;
    int first = 0, rows = 0;
    int64_t pos = 0;
};

class Forward {
public:
    Forward(const Geometry& g, const Weights& w) : g_(g), w_(w) {}
    ~Forward();
    Forward(const Forward&) = delete;
    Forward& operator=(const Forward&) = delete;

    /// Device bytes of the scratch for `rows` rows over `context` cells.
    static uint64_t scratch_bytes(const Geometry& g, int rows, int64_t context, int keep_rows = kWindowRows);
    /// `keep_rows`: kWindowRows, or kBatchRows for a model that runs batch passes.
    bool allocate(int rows, int64_t context, std::string& err, int keep_rows = kWindowRows);

    /// Runs `rows` tokens at positions pos.. through the model, updating the cache. `logits` (device, n_vocab floats, may
    /// be null: no head) gets the last row's; `all_logits` asks for every row's instead, [rows][n_vocab].
    bool run(Cache& c, const int32_t* tokens, int rows, int64_t pos, float* logits, bool all_logits, cudaStream_t stream,
             std::string& err);

    /// run with all_logits over 1..kWindowRows rows, the recurrent state left as it was: the GDP products are kept for
    /// commit. A window that is not committed is dropped by the next run or window.
    bool window(Cache& c, const int32_t* tokens, int rows, int64_t pos, float* logits, cudaStream_t stream,
                std::string& err);
    /// Advances the cache's GDP state over the first `kept` rows (1..rows) of its pending window; then it has none.
    bool commit(Cache& c, int kept, cudaStream_t stream, std::string& err);

    /// A batch pass, in two calls: batch_stage uploads the rows' tokens and each lane's position and makes the lanes of
    /// several rows pending; batch launches the pass, nothing else, so a captured graph can replay it for the same lanes
    /// at other positions. `logits` gets every row's. A lane of one row advances its GDP state at once, a longer one at its
    /// commit. A lane at position 0 finds its GDP state zeroed by the caller.
    /// With kDeferLanes lanes or more, all of one row, the states of caches with a log are written every other token.
    /// batch_chunks: the staged pass's attention covers at most this many chunks of 32 cells (a power of two, 8 or more);
    /// the pass's launches depend on it, so a captured graph holds for one value.
    int batch_chunks() const { return live_chunks_; }
    bool batch_stage(const Lane* lanes, int n, const int32_t* tokens, cudaStream_t stream, std::string& err);
    bool batch(const Lane* lanes, int n, float* logits, cudaStream_t stream, std::string& err);
    /// commit for several lanes of the last batch pass in one go: lanes[i]'s first kept[i] rows (1..its rows).
    bool commit_lanes(const Lane* lanes, const int* kept, int n, cudaStream_t stream, std::string& err);

    /// Brings the cache's GDP state up to date (Cache::pending); every pass does so itself. Before any other read of Cache::gdp.
    bool flush(Cache& c, cudaStream_t stream, std::string& err);

    /// A one-row pass with logits runs as graphs split at its attention, which takes the position as an argument: the
    /// first pass of a key runs direct, the second captures, the later ones replay. Set false to run every pass direct.
    void set_capture(bool on);

private:
    bool stage(const int32_t* tokens, int rows, int32_t* tok, cudaStream_t stream, std::string& err);
    /// The pass behind run (win false) and window (win true).
    bool forward(Cache& c, const int32_t* tokens, int rows, int64_t pos, float* logits, bool all_logits, bool win,
                 cudaStream_t stream, std::string& err, const Lane* lanes = nullptr, int n_lanes = 0);

    const Geometry& g_;
    const Weights& w_;
    void* arena_ = nullptr;
    int rows_ = 0;
    int keep_rows_ = kWindowRows;                 ///< rows of the keep sections
    int64_t context_ = 0;
    bool capture_ = true;
    int win_rows_ = 0;                            ///< rows of the pending window (0: none)
    float* win_gdp_ = nullptr;                    ///< the window's cache and loops
    int win_loops_ = 0;
    int live_chunks_ = 0;                         ///< batch_chunks of the staged batch pass
    std::vector<Lane> pend_;                      ///< the last batch pass's lanes that wait for their commit
    int32_t* tok_h_ = nullptr;                    ///< pinned: kStage slots of kMaxRows ids
    cudaEvent_t tok_ev_[kStage] = {};             ///< each slot is free once its upload is done
    uint64_t stage_n_ = 0;
    std::vector<DecodeGraphs*> decode_;          ///< owned, one per cache (at most 2): freed by allocate and the destructor
};

}  // namespace basalt::models::dory2
