// src/models/nemotronh/prompt_moe.hpp - a prompt chunk's routed experts, as one batch per expert.
//
// A decode window runs its experts through the tier's lookups, four tokens a block. A prompt chunk routes to nearly
// every expert of a layer many times over, so its (token, pick) pairs are grouped by expert: each expert's blob is staged
// on the card once - from its card slot, its pinned RAM place or the mapped file - and multiplied over all of its rows
// through the MMQ products (up, relu^2 with the NVFP4 scales, down). The rows land in one block and one kernel sums each
// token's picks in k order.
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

/// Whether this build and pack can run prompt chunks this way: the MMQ path is built and takes every expert format.
bool prompt_moe_usable(const Pack& p);

class PromptMoe final {
public:
    PromptMoe(const NemotronModel& model, cudaStream_t stream) : m_(model), stream_(stream) {}
    ~PromptMoe();
    PromptMoe(const PromptMoe&) = delete;
    PromptMoe& operator=(const PromptMoe&) = delete;

    /// The staging, the chunk buffers for up to `tokens` tokens, the copy stream, and the MMQ tiles readied.
    bool init(int tokens, std::string& err);
    int cap() const { return cap_; }

    /// out[t] = sum over k of w[t][k] * expert(ids[t][k])(x[t]) over T <= cap() tokens of layer `layer`: `x` [T][width]
    /// and `w` [T][n_used] on the device, `ids` [T][n_used] on the host, `out` [T][width]. Queued on the pass's stream.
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
    // the chunk's buffers
    float* rows_ = nullptr;      // [T * n_used][width]: every pair's expert row
    int32_t* map_ = nullptr;     // [T * n_used]: the row of each pair
    int32_t* ident_ = nullptr;   // the identity row map, T * n_used + a tile
    int32_t* tok_ = nullptr;     // [T * n_used]: each row's token
    float* u_ = nullptr;         // [T][n_ff]: one launch's up rows
    float* h_ = nullptr;         // [T][n_ff]
    void* xq_tok_ = nullptr;     // the chunk's activations quantized for the up product
    void* xq1_ = nullptr;        // one launch's activations
    void* xq2_ = nullptr;        // one launch's relu^2 rows quantized for the down product
    int32_t* tok_pin_ = nullptr;
    int32_t* map_pin_ = nullptr;
    // the grouping of the last chunk
    std::vector<int32_t> start_, fill_, pairs_;
};

}  // namespace basalt::models::nemotronh
