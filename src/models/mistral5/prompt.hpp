// src/models/mistral5/prompt.hpp - a Mistral 5 session's prompt path: a read of more rows than a window runs in chunks of
// up to kMaxChunk rows (fewer for a shorter read: the buffers are sized to it) over chunk-wide buffers (the DeltaProduct
// states kept as the rows go), the chunks of a pass block by block, so each layer's experts staged for one chunk serve
// them all. The MXFP8 products run on the FP8 block-scaled
// tensor cores (prefill/moe_mxfp8.hpp, through MMQ's Product), the BF16 ones on cuBLAS with the rows rounded to BF16,
// the routed experts' MXFP4 codes widened to E4M3 against MXFP8 rows on the same tensor cores (prefill/moe_mxfp8.hpp,
// W4A8), grouped by expert and read in place: the card's from the tier, the others copied from the RAM tier into a staging two layers ahead. The path's
// buffers and the staging are borrowed from the tier's copies while prompts are read (ExpertTier::lend) and given back
// when the conversation decodes again (end).
#pragma once

#include "models/mistral5/model.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace basalt::prefill::mmq {
class Context;
}

namespace basalt::models::mistral5 {

class Session;
struct Work;

class PromptPath {
public:
    static constexpr int kMaxChunk = 16384;
    static constexpr int kMinChunk = 512;

    PromptPath(Mistral5Model& m, Session& s);
    ~PromptPath();
    bool init(std::string& err);
    /// The device bytes it keeps for good (the rest is borrowed while prompts are read).
    static uint64_t bytes(const Geometry&, int64_t) { return 0; }

    /// Before a read of `rows` more rows: the tier lends the room, the buffers (for up to kMaxChunk of them) and the
    /// staging open and the experts' tables are written. Nothing when already begun with buffers that wide.
    bool begin(cudaStream_t st, int rows, std::string& err);
    /// The rows a chunk of the open buffers takes.
    int chunk_rows() const { return rows_; }
    /// A pass: up to pass_cap() chunks of chunk_rows() rows, each with its own streams and rows (use), run block by
    /// block, so every chunk of the pass reads each layer's staged experts and those off the card are copied in once a
    /// pass rather than once a chunk. 1 when no expert is off the card or there is no room beside the buffers.
    int pass_cap() const { return (int) pass_streams_.size(); }
    /// The work's streams and rows to chunk `s` of the pass.
    void use(int s);
    /// Keep each layer's staging after its experts run: every chunk of a pass but its last.
    void hold(bool h) { hold_ = h; }
    /// The room back to the tier (its copies refilled); before a window decodes.
    bool end(cudaStream_t st, std::string& err);
    bool began() const { return began_; }
    Work& work() { return *w_; }

    /// The chunk's tokens (null: picture rows) and positions pos0.. to the work's io.
    void stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st);
    /// The first two MoE layers' staging copies, at a chunk's start.
    void start(cudaStream_t st);
    /// y [rows][m.rows] = x [rows][m.K] . m^T on the FP8 tensor cores.
    void mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st);
    /// y [rows][ld_y] = x [rows][K] . w^T (w BF16 [n_out][K], K at most the model width) on the BF16 tensor cores.
    void bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y, cudaStream_t st);
    /// The routed experts of MoE layer `l`: latent rows `lat` [rows][n_latent], choices `ids` [rows][k] into `out`
    /// [rows * k][n_latent] (row r * k + slot); then the layer's staging is free for the layer two after it.
    void experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st);

private:
    void issue(int l);
    bool alloc_all(std::string& err);
    void free_all();
    uint64_t work_bytes(int R) const;

    Mistral5Model& m_;
    Session& s_;
    std::unique_ptr<Work> w_;
    std::unique_ptr<prefill::mmq::Context> mmq_;
    std::set<std::pair<int, int64_t>> loaded_;
    cudaStream_t copy_ = nullptr;
    cudaEvent_t copied_[2] = {}, done_[2] = {}, staged_ = nullptr;
    int32_t* io_h_ = nullptr;           // pinned [2][kMaxChunk]
    std::vector<void*> bufs_;
    bool began_ = false;
    int rows_ = 0;                      // the open buffers' rows
    int fit_ = kMaxChunk;               // the widest buffers the card had room for in this read
    // the buffers of the products
    int32_t *iota_ = nullptr, *bounds1_ = nullptr;   // 0.. rows_ * k; {0, rows}
    void* xq_ = nullptr;                             // q8_1 or MXFP8 planes of a product's input
    uint16_t* xb_ = nullptr;                         // a BF16 product's input rows
    void* blas_ = nullptr;                           // cublasHandle_t
    void* blas_ws_ = nullptr;
    void* sort_scr_ = nullptr;
    int32_t *bounds_ = nullptr, *tok_ = nullptr, *dst_ = nullptr, *exp_ = nullptr, *blk_ = nullptr;
    void *xq_lat_ = nullptr, *xq_h_ = nullptr;
    float* h_ = nullptr;                             // [rows_ * k][n_ff_exp]
    // the experts: [n_moe][n_expert] up and down matrix addresses; the staging of two layers' experts off the card
    const void** up_ptrs_ = nullptr;
    const void** dn_ptrs_ = nullptr;
    uint8_t* staging_ = nullptr;
    int stage_n_ = 0;
    struct Staged {
        int k;
        const uint8_t* host;
        uint64_t bytes;
    };
    std::vector<std::vector<Staged>> ram_;           // [moe layer] the experts copied in, by staging slot
    // the pass: each chunk's streams [rows_][kStreams][E] and rows [2][rows_] (chunk 0's are the work's own)
    static constexpr int kMaxPass = 64;
    static constexpr int kPassGoal = 65536;          // the rows a pass reaches for, at most
    std::vector<float*> pass_streams_;
    std::vector<int32_t*> pass_io_;
    bool hold_ = false;
};

}  // namespace basalt::models::mistral5
