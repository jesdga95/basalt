// src/models/nemotronh/prompt_moe.hpp - a prompt span's routed experts, one batch per expert.
//
// A decode window runs its experts through the tier's lookups, four tokens a block. A prompt is read a layer at a time over
// a whole span of tokens, and its (token, pick) pairs are grouped by expert: each expert of the layer is staged on the card
// once for the span - from its card slot, its pinned RAM place or the mapped file - and multiplied over all of its rows
// through the MMQ products (up, relu^2 with the NVFP4 scales, down). Each expert's rows are then added into their tokens'
// sums, the experts in order.
#pragma once

#include "basalt/prefill/moe_mmq.hpp"
#include "models/nemotronh/pack.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::nemotronh {

class NemotronModel;

/// Experts staged together for one launch of the products, and the staged sets in flight.
inline constexpr int kPromptStageExperts = 8;
inline constexpr int kPromptStages = 3;

/// Whether this build and pack can run prompt spans this way: the MMQ path is built and takes every expert format.
bool prompt_moe_usable(const Pack& p);

class PromptMoe final {
public:
    PromptMoe(const NemotronModel& model, cudaStream_t stream) : m_(model), stream_(stream) {}
    ~PromptMoe();
    PromptMoe(const PromptMoe&) = delete;
    PromptMoe& operator=(const PromptMoe&) = delete;

    /// The staging, the buffers for spans of up to `tokens` tokens, the copy stream, and the MMQ tiles readied.
    bool init(int tokens, std::string& err);
    int cap() const { return cap_; }

    /// out[t] = sum over k of w[t][k] * expert(ids[t][k])(x[t]) over T <= cap() tokens of layer `layer`: `x` [T][width]
    /// and `w` [T][n_used] on the device, `ids` [T][n_used] on the host, `out` [T][width] (written, not added to). Queued on
    /// the pass's stream.
    bool routed(int layer, int T, const float* x, const int32_t* ids, const float* w, float* out, std::string& err);

private:
    struct Stage {
        uint8_t* blobs = nullptr;    // kPromptStageExperts staged experts, stride_ apart, then a zeroed tail
        float* tails = nullptr;      // device: each staged expert's 16-byte NVFP4 scale tail
        int32_t* bounds = nullptr;   // device: the launch's row bounds
        int32_t* host = nullptr;     // pinned: the bounds as uploaded
        cudaEvent_t copied = nullptr, done = nullptr;
    };

    bool stage_expert(int layer, int e, Stage& s, int q, std::string& err);
    void products(int layer, int T, const Stage& s, int nb, int64_t pos, int64_t rows, int64_t max_rows);

    const NemotronModel& m_;
    cudaStream_t stream_ = nullptr;
    cudaStream_t copy_ = nullptr;
    cudaEvent_t host_done_ = nullptr;
    prefill::mmq::Context ctx_;
    Stage stage_[kPromptStages];
    uint64_t launch_ = 0;
    size_t stride_ = 0;
    int cap_ = 0;
    // the span's buffers
    float* rows_ = nullptr;      // [cap][width]: one launch's expert rows
    int32_t* tok_ = nullptr;     // [cap * n_used]: each row's token, rows grouped by expert
    int32_t* pair_ = nullptr;    // [cap * n_used]: each row's (token, pick), the index of its weight
    int32_t* ident_ = nullptr;   // the identity row map, cap + a tile
    float* u_ = nullptr;         // [cap][n_ff]: one launch's up rows
    float* h_ = nullptr;         // [cap][n_ff]
    void* xq_tok_ = nullptr;     // the span's activations quantized for the up product
    void* xq1_ = nullptr;        // one launch's activations
    void* xq2_ = nullptr;        // one launch's relu^2 rows quantized for the down product
    int32_t* tok_pin_ = nullptr;
    int32_t* pair_pin_ = nullptr;
    // the grouping of the last span
    std::vector<int32_t> start_, fill_, pairs_;
};

}  // namespace basalt::models::nemotronh
