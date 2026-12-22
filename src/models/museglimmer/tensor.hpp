// src/models/museglimmer/tensor.hpp - two-card tensor parallelism (gpu-mode tensor) for Muse Glimmer: every layer's
// attention heads, KV heads and MLP projections are sharded across two cards, each card holding half the layer weights and
// half the KV cache. Decode windows run one CUDA graph per card with fused mapped-memory AllReduces; prompt chunks run both
// cards concurrently over sharded W4A4 projections and flash attention.
#pragma once

#include "basalt/core/graph.hpp"
#include "basalt/model/batch_window.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/model/multi_gpu.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "models/museglimmer/pack.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

class MuseGlimmerModel;
class PromptPath;
struct Shared;

constexpr int kTensorCards = 2;

/// True when `g` divides evenly across two cards on NVFP4 tile boundaries.
bool tensor_fits(const Geometry& g, std::string& err);

/// The dry run of a tensor-parallel start (memory_plan.hpp).
void plan_tensor_memory(const model::MemoryAsk& ask, const Pack& pack, int64_t want, KvType kv, model::MemoryPlan& p);

/// A prompt chunk in flight: each card's prompt path and stream, and what orders the exchange of the partial sums. A card's
/// copy stream sends its packed rows into the other card's inbox, so the cards' streams are free for the other lane's chunk
/// while the rows cross.
struct PromptLane {
    PromptPath* path[kTensorCards] = {};
    cudaStream_t stream[kTensorCards] = {};
    cudaStream_t copy[kTensorCards] = {};
    cudaEvent_t packed[kTensorCards] = {};              ///< the card's partial is packed and its inbox is free
    cudaEvent_t sent[kTensorCards] = {};                ///< the card's partial is in the other card's inbox
    std::vector<cudaEvent_t> read[kTensorCards];        ///< [layer] the chunk's attention has read the layer's cells
    cudaEvent_t embedded = nullptr;                     ///< the main card's embedded rows are ready to copy
    cudaEvent_t committed = nullptr;                    ///< the chunk's rows are in the drafter's rings
};

/// What a tensor-parallel model's sessions share across the two cards: rank 1's stream and scratch, the exchange buffers of
/// decode windows and prompt chunks, and the batch windows' graph LRU. With peer access both ways each card's inbox (what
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
    TpLink decode_link[kTensorCards];
    model::GraphLru<std::array<core::CapturedGraph, kTensorCards>> batch{128};
    /// Two chunks of a long read run at once: lane 0 on the sessions' own prompt paths and streams, lane 1 on these.
    PromptLane lanes[2];
    std::unique_ptr<PromptPath> ahead[kTensorCards];
    cudaStream_t ahead_stream[kTensorCards] = {};

    ~TensorShared();
    bool init(const MuseGlimmerModel& m, int rows, std::string& err);
    bool init_lanes(const MuseGlimmerModel& m, std::string& err);
    bool sync() const;
};

}  // namespace basalt::models::museglimmer
