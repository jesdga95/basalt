// src/models/flint/prompt.hpp - the prompt path of Flint: a read of more rows than a decode window runs in chunks of up to
// kChunk rows, each one forward over chunk-wide row buffers. The projections and the MLPs are the decode window's products
// over all the rows (bf16 rows against NVFP4 planes, products.hpp: the checkpoint's activations are 16-bit), the router's
// scores one fp32 product over the chunk, the experts products on the FP4 block-scaled tensor cores with each activation as
// two FP4 terms (about 8 bits), grouped by expert and read in place (prefill/moe_fp4.hpp), the attention flash style over the
// caches (attn_prompt). A chunk leaves the caches as decode windows of the same tokens would: a window layer's ring holds
// the window and a chunk, so the chunk's keys go straight to their cells.
#pragma once

#include "basalt/kernels/window_gemm.hpp"
#include "basalt/models/flint/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::flint {

class FlintModel;
struct Geometry;
struct LayerWeights;

/// The prompt path's buffers, shared by the model's sessions (one read at a time), and its chunk forward.
class PromptPath {
public:
    ~PromptPath();
    bool init(const FlintModel& m, std::string& err);
    /// Before a call's chunks, with experts: the experts' tables as the tier places them, the ones off the
    /// card in a staging that each layer's RAM experts are copied into while the layer before the one before it runs; `end`
    /// gives the staging back.
    bool begin(cudaStream_t st, std::string& err);
    void end();
    /// The device bytes init takes for a model of geometry `g`.
    static uint64_t bytes(const Geometry& g);
    /// One chunk: `rows` (at most kChunk) tokens at positions pos0.. through every layer, their keys and values written to
    /// `caches` ([layer]); no head. Queued on `st`; `tokens` are host memory, staged before the call returns. `paced`: decode
    /// windows run beside it (PrefillRequest::beside): its layers go out a slice at a time against the step budget
    /// (model/beside.hpp), at most two slices in flight.
    void chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced = false);
    /// The stream a chunk read beside decode windows runs on (the lowest priority: decode windows take the card first).
    cudaStream_t beside_stream() const { return beside_; }
private:
    // the tokens and their positions pos0.. to the card
    void stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st);
    struct Carve;
    void layout(Carve& c, const Geometry& g);
    // the routed experts of expert layer i over the normed rows xn_, on moe_: their choices, weights and outputs
    void experts(int i, const LayerWeights& w, int rows);
    // expert layer i's RAM experts into staging buffer i % 2, once the layer that read it last is done
    void issue(int i);

    const FlintModel* m_ = nullptr;
    void* base_ = nullptr;
    int32_t* io_h_ = nullptr;          // pinned: tokens [kChunk], positions [kChunk]
    cudaEvent_t staged_ = nullptr;     // the last chunk's staging read
    int32_t* io_ = nullptr;            // device: the same
    float *x_ = nullptr, *xn_ = nullptr;                                      // [C][E]
    float *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *qp_ = nullptr;
    void *act_ = nullptr, *act2_ = nullptr;                                   // bf16 rows: a product's, the MLP's inner ones
    kernels::wgemm::Workspace ws_;                                            // the products' split-K sums, kProductRows rows
    float *rlog_ = nullptr, *rw_ = nullptr;
    int32_t *ids_ = nullptr, *bounds_ = nullptr, *tok_ = nullptr, *dst_ = nullptr, *exp_ = nullptr;
    int32_t *tile_off_ = nullptr, *blk_off_ = nullptr;
    void* sort_scr_ = nullptr;
    void *a4x_ = nullptr, *a4h_ = nullptr;
    float *gsx_ = nullptr, *gsh_ = nullptr;
    float* h_ = nullptr;                                                      // the experts' H [C k][n_ff_exp]
    float* ex_ = nullptr;                                                     // the experts' outputs [C k][E]
    unsigned long long* tabs_ = nullptr;    // [layer][n_expert] each expert's blob for the products: its card slot or its staging
    // the staging of the experts off the card (begin .. end): two buffers of the most a layer has, a copy stream, and per
    // layer its RAM experts (staging index, host blob, bytes)
    struct Staged {
        int k;
        const uint8_t* host;
        uint64_t bytes;
    };
    std::vector<std::vector<Staged>> ram_;
    uint8_t* staging_ = nullptr;
    int stage_n_ = 0;                        // experts a buffer holds
    bool began_ = false;                     // begin ran (end gives the copies beside the homes back)
    bool lent_ = false;                      // begin lent expert-tier segments for staging
    cudaStream_t copy_ = nullptr;
    cudaEvent_t copied_[2] = {}, done_[2] = {};
    cudaEvent_t pace_[2] = {};           // a paced chunk's last two slices
    cudaStream_t beside_ = nullptr;
    cudaStream_t moe_ = nullptr;
    cudaEvent_t fork_ev_ = nullptr, join_ev_ = nullptr;
};

}  // namespace basalt::models::flint
