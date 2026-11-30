// src/models/glm5next/prompt_moe.hpp - a prompt chunk's routed experts, as one batch per expert.
//
// A decode window runs its experts through the tier's lookup, eight tokens a block: the card computes the experts it
// holds and the CPU pool the rest. A prompt chunk routes to nearly every expert of a layer many times over, so the
// chunk's (token, slot) pairs are grouped by expert instead, each expert's blob is staged on the main card once - from
// its card slot, its pinned RAM place or the mapped file - and multiplied over all of its rows through the MMQ products
// (gate/up, the clamped SwiGLU, down). With `--gpu-mode peer` the second card computes its own experts and a priced
// share of the RAM ones over its own link (prefill::PeerShare), beside the main card. Every row is a card row over a
// q8_1 activation, wherever the tier keeps the expert, and the weighted sum takes a token's picks in k order.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "basalt/prefill/moe_mmq.hpp"
#include "models/glm5next/pack.hpp"

namespace basalt::models::glm5next {

class GlmModel;

/// Experts staged together for one launch of the products, and the staged sets in flight.
inline constexpr int kPromptStageExperts = 8;
inline constexpr int kPromptStages = 3;

/// The bytes between two staged experts, the same for every layer: the largest blob rounded up to whole blocks of every
/// layer's formats and 16 bytes. The products find expert q at q times this stride counted in blocks of the matrix's
/// format, so a stride that is not a whole number of a layer's blocks reads that layer's later experts from the wrong
/// bytes.
uint64_t prompt_stage_stride(const Pack& p);

/// Whether this build and pack can run prompt chunks this way: the MMQ path is built and covers every layer's formats.
bool prompt_moe_usable(const Pack& p);

/// The device bytes the path keeps for the whole session (its staging), which the pass's footprint counts.
uint64_t prompt_moe_fixed_bytes(const Pack& p);

class PromptMoe final {
public:
    PromptMoe(const GlmModel& model, cudaStream_t stream) : m_(model), stream_(stream) {}
    ~PromptMoe();
    PromptMoe(const PromptMoe&) = delete;
    PromptMoe& operator=(const PromptMoe&) = delete;

    /// The staging buffers and the copy stream; the MMQ tiles readied on every card that runs them.
    bool init(std::string& err);

    /// The per-token buffers of a chunk of up to `tokens` tokens, each block handed to `alloc` (the pass's window
    /// scratch, so its plan bounds them and a resize frees them).
    template <class Alloc>
    bool size(int tokens, Alloc&& alloc) {
        const Need r = rows_for(tokens);
        cap_ = 0;
        if (!alloc((void**) &rows_, r.rows) || !alloc((void**) &map_, r.map) || !alloc((void**) &ident_, r.ident) ||
            !alloc((void**) &tok_, r.tok) || !alloc((void**) &gu_, r.gu) || !alloc((void**) &h_, r.h) ||
            !alloc(&xq1_, r.xq1) || !alloc(&xq2_, r.xq2))
            return false;
        prefill::mmq::iota(ident_, (int64_t) r.ident, stream_);
        cap_ = tokens;
        return true;
    }
    /// The window was freed: nothing of it may be used until the next `size`.
    void forget() { cap_ = 0; }
    int cap() const { return cap_; }

    /// out[t] = sum_k w[t][k] * expert(ids[t][k])(x[t]) over T <= cap() tokens of model layer `layer`: `x` and `w` on
    /// the device, `ids` on the host. Queued on the pass's stream.
    bool routed(int layer, int T, const float* x, const int32_t* ids, const float* w, float clamp, float* out,
                std::string& err);

private:
    /// The 4-byte units each per-token buffer takes for `tokens` tokens (prefill_plan.hpp bounds the same sum).
    struct Need {
        uint64_t rows, map, ident, tok, gu, h, xq1, xq2;
    };
    Need rows_for(int tokens) const;

    struct Stage {
        uint8_t* blobs = nullptr;    // kPromptStageExperts staged experts, stride_ apart, then a zeroed tail
        int32_t* bounds = nullptr;   // device: the launch's row bounds
        int32_t* host = nullptr;     // pinned: the bounds as uploaded
        cudaEvent_t copied = nullptr, done = nullptr;
    };

    const GlmModel& m_;
    cudaStream_t stream_ = nullptr;
    cudaStream_t copy_ = nullptr;
    prefill::mmq::Context ctx_;
    Stage stage_[kPromptStages];
    uint64_t launch_ = 0;
    size_t stride_ = 0;
    int cap_ = 0;
    // the window's blocks, owned by the pass's scratch
    float* rows_ = nullptr;     // [T * K][n_embd] every pair's expert row, main card's first, then the second card's
    int32_t* map_ = nullptr;    // [T * K] pair -> its row in rows_ (-1: a pick nothing computes)
    int32_t* ident_ = nullptr;  // [T * K + tile] the identity row map the products write through
    int32_t* tok_ = nullptr;    // [T * K] the token of every main-card row, launch after launch
    float* gu_ = nullptr;       // [T][2 n_ff] a launch's gate and up rows
    float* h_ = nullptr;        // [T][n_ff] its SwiGLU
    void* xq1_ = nullptr;       // a launch's activations in q8_1, for the gate/up product
    void* xq2_ = nullptr;       // ... and its SwiGLU, for the down product
    int32_t* tok_pin_ = nullptr;  // pinned [kMaxChunk * K]: the main card's row tokens of a layer, uploaded once
    int32_t* map_pin_ = nullptr;  // pinned [kMaxChunk * K]: the layer's pair -> row map
    std::vector<int32_t> start_, fill_, pairs_;   // the layer's pairs grouped by expert
    std::vector<std::vector<int32_t>> peer_tok_;  // the second card's experts' row tokens
};

}  // namespace basalt::models::glm5next
