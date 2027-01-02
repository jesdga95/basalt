// src/models/museglimmer/tensor.hpp - two-card tensor parallelism (gpu-mode tensor) for Muse Glimmer: every layer's
// attention heads, KV heads and MLP projections are sharded across two cards, each card holding half the layer weights and
// half the KV cache. Decode windows run both cards' kernels in step with fused mapped-memory AllReduces; prompt chunks run both
// cards concurrently over sharded W4A4 projections and flash attention.
#pragma once

#include "basalt/model/batch_window.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/model/multi_gpu.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "models/museglimmer/pack.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

class MuseGlimmerModel;
class PromptPath;
struct Shared;

constexpr int kTensorCards = 2;

/// True when `g` divides evenly across two cards on NVFP4 tile boundaries.
bool tensor_fits(const Geometry& g, std::string& err);

/// Why `pack` cannot run on two cards at once, whatever they hold, or null: only NVFP4 products are divided, the drafter's too.
const char* tensor_refusal(const Pack& pack, bool kv_host_vmm);

/// The dry run of a tensor-parallel start (memory_plan.hpp).
void plan_tensor_memory(const model::MemoryAsk& ask, const Pack& pack, int64_t want, KvType kv, model::MemoryPlan& p);

/// A prompt chunk in flight: each card's prompt path and stream, and what orders the exchange of the partial sums. A card's
/// copy stream sends its packed rows into the other card's inbox, so the cards' streams are free for the other lane's chunk
/// while the rows cross. Without peer access the rows go out to the lane's own page-locked memory and in from there, a piece
/// apart: the driver stages its peer copies too, but queues every lane's in one line, so a second chunk's first copy would
/// wait for the first chunk's last one.
struct PromptLane {
    static constexpr int kParts = 4;                    ///< the MLP's rows cross in parts, each while the next one computes
    static constexpr int kPieces = 16;
    static constexpr size_t kPieceBytes = 4u << 20;     ///< (at least: a send has at most kPieces)
    static constexpr size_t kQueuedPieceBytes = 1u << 20;   ///< the same where the driver queues launches
    PromptPath* path[kTensorCards] = {};
    cudaStream_t stream[kTensorCards] = {};
    cudaStream_t copy[kTensorCards] = {};
    cudaEvent_t packed[kTensorCards] = {};              ///< the card's rows to send are ready and its inbox is free
    cudaEvent_t sent[kTensorCards][kParts] = {};        ///< the card's rows are on the other card
    cudaStream_t recv[kTensorCards] = {};               ///< without peer access: the copies in, on the receiving card
    void* stage[kTensorCards] = {};                     ///< and what the card sends, in page-locked memory
    cudaEvent_t left[kTensorCards][kParts][kPieces] = {};   ///< and piece i of it there
    std::vector<cudaEvent_t> read[kTensorCards];        ///< [layer] the chunk's attention has read the layer's cells
    cudaEvent_t committed = nullptr;                    ///< the chunk's rows are in the drafter's rings
};

/// The head's first rows, card 0's when both cards score the drafts (0: the geometry has no drafter or too small a head for
/// two): whole chunks of row_logprobs, somewhat more than half, for the other card's rows cross both ways.
int64_t draft_head_rows0(const Geometry& g);
/// Whether two cards run half of each of the drafter's MLPs: tensor mode, whose drafters are all NVFP4 (tensor_refusal), and a
/// width that divides on tile boundaries. The loader, its slab, the memory plan and the products' workspace ask here.
bool draft_mlp_shared(const Geometry& g);
/// Card 1's device bytes for its share of the drafts' head beside its rows: a pass's logits and their chunks' results.
uint64_t draft_head_bytes1(const Geometry& g, int rows);

/// The drafts' head on both cards (Session::tensor_draft_head): the block's rows go to card 1, each card runs its rows of the
/// head and takes their chunks' best (kernels::row_logprob_parts), and card 0 merges them.
struct DraftHead {
    cudaStream_t out = nullptr;                          ///< card 0's: the rows leave beside its own product
    cudaEvent_t packed = nullptr, left = nullptr;        ///< card 0: the rows are ready; they are in page-locked memory
    cudaEvent_t taken = nullptr, done = nullptr;         ///< card 1: it has read them; its results are in page-locked memory
    cudaEvent_t merged = nullptr;                        ///< card 0: those have been read
    uint16_t* rows_h = nullptr;                          ///< page-locked [R][n_embd]
    float* parts_h = nullptr;                            ///< page-locked [R][card 1's chunks]
    float *logits1 = nullptr, *parts1 = nullptr;         ///< card 1's
    float* parts = nullptr;                              ///< card 0's [R][every chunk]
};

/// What a tensor-parallel model's sessions share across the two cards: rank 1's stream and scratch, and the exchange buffers of
/// decode windows and prompt chunks. With peer access both ways each card's inbox (what
/// the other card sends it, and the flags it waits on) is in its own VRAM and the other card writes it; without, both
/// cards' inboxes are in one mapped page-locked slab.
struct TensorShared {
    int devs[kTensorCards] = {0, 0};
    cudaStream_t stream1 = nullptr;
    std::unique_ptr<Shared> sh1;
    void* host_slab = nullptr;               ///< the error word, and without peer access the inboxes
    void* inbox[kTensorCards] = {};          ///< with peer access: card r's inbox, in card r's VRAM
    uint32_t* err_host = nullptr;
    uint64_t* gen_dev[kTensorCards] = {};
    uint32_t* ready[kTensorCards] = {};      ///< a decode product's marks of its finished tiles (wgemm::Call::ready), in gen_dev's room
    uint32_t ready_seq[kTensorCards] = {};
    DraftHead head;                          ///< with a drafter
    double link_clocks = 0.0;                ///< clocks a byte takes over the slower card's link with both ways in use (peer access: 0)
    TpLink decode_link[kTensorCards];
    bool p2p = false;                        ///< the cards write each other's memory
    std::set<uint64_t> loaded;               ///< the sets of kernels the windows so far have put on the cards (tensor_window)
    /// Two chunks of a long read run at once: lane 0 on the sessions' own prompt paths and streams, lane 1 on these.
    PromptLane lanes[2];
    std::unique_ptr<PromptPath> ahead[kTensorCards];
    cudaStream_t ahead_stream[kTensorCards] = {};

    ~TensorShared();
    bool init(const MuseGlimmerModel& m, int rows, std::string& err);
    bool init_lanes(const MuseGlimmerModel& m, std::string& err);
    bool init_head(const MuseGlimmerModel& m, int rows, std::string& err);
    bool time_links(std::string& err);
    /// Queues `bytes` at `src` on card `r` to `dst` on the other card behind packed[0] and packed[1]; sent[r][part] follows
    /// them. `at`: where the part lies among what the card sends at once (page-locked memory holds it there).
    void send(PromptLane& a, int r, int part, void* dst, const void* src, size_t at, size_t bytes) const;
    /// Both cards' streams go on once a part is there and no longer read here.
    void arrive(PromptLane& a, int part) const;
    /// Card `r`'s stream goes on once its send of a part no longer reads its memory.
    void wait_left(PromptLane& a, int r, int part) const;
    bool sync() const;
};

}  // namespace basalt::models::museglimmer
