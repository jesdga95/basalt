// src/models/museglimmer/prompt.hpp - the prompt path of Muse Glimmer: a read of more rows than a decode window runs in
// chunks of up to kChunk rows, each one forward over chunk-wide row buffers. The products are W4A4 on the FP4
// block-scaled tensor cores (prefill/fp4_dense.hpp: the release's NVFP4 weights, the activations rounded to FP4 with a
// scale per token), the attention flash style over the caches (attn_prompt); the rest are the decode forward's kernels over
// all the rows. A chunk leaves the caches as decode windows of the same tokens would: a window layer's ring holds the
// window and a chunk, so the chunk's keys go straight to their cells.
#pragma once

#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

class MuseGlimmerModel;
struct Geometry;

/// The prompt path's buffers, shared by the model's sessions (one read at a time), and its chunk forward.
class PromptPath {
public:
    ~PromptPath();
    bool init(const MuseGlimmerModel& m, std::string& err);
    /// The device bytes init takes for a model of geometry `g`.
    static uint64_t bytes(const Geometry& g);
    /// One chunk: `rows` (at most kChunk) tokens at positions pos0.. through every layer, their keys and values written to
    /// `caches` ([layer]); no head. Queued on `st`; `tokens` are host memory, staged before the call returns. `paced`: decode
    /// windows run beside it (PrefillRequest::beside): its layers go out a slice at a time against the step budget
    /// (model/beside.hpp), at most two slices in flight.
    void chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced = false);
    /// The stream a chunk read beside decode windows runs on (the greatest priority: the windows take what it leaves).
    cudaStream_t beside_stream() const { return beside_; }
    /// The drafter's view of a chunk: tap j is the residual after layer kTapLayers[j] (Session::drafter_tap). A no-op until
    /// the model holds a drafter.
    void drafter_tap(int j, const float* x, int rows) { (void) j, (void) x, (void) rows; }

private:
    struct Carve;
    void layout(Carve& c, const Geometry& g);
    void chunk_a16(int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches, cudaStream_t st, bool paced);

    const MuseGlimmerModel* m_ = nullptr;
    void* base_ = nullptr;
    int32_t* io_h_ = nullptr;          // pinned: tokens [kChunk], positions [kChunk]
    cudaEvent_t staged_ = nullptr;     // the last chunk's staging read
    int32_t* io_ = nullptr;            // device: the same
    float *x_ = nullptr, *tmp_ = nullptr, *mlp_ = nullptr;     // [C][E]
    float *qg_ = nullptr, *qp_ = nullptr, *att_ = nullptr;      // [C][qgkv rows], [C][n_head hd] x 2
    float *g_ = nullptr, *u_ = nullptr;                         // [C][n_ff]
    void* a4_ = nullptr;                                        // FP4 activations
    float* gs_ = nullptr;                                       // and their token scales [C]
    void *act_ = nullptr, *act_h_ = nullptr;                    // A16: bf16 rows [C][max(E, qd)], [C][n_ff]
    float* wpart_ = nullptr;                                    // A16: the window products' workspace
    int32_t* wtick_ = nullptr;
    size_t wpart_n_ = 0, wtick_n_ = 0;
    cudaEvent_t pace_[2] = {};         // a paced chunk's last two slices
    cudaStream_t beside_ = nullptr;
};

}  // namespace basalt::models::museglimmer
