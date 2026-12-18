// src/models/mistral5/prompt.hpp - a Mistral 5 session's prompt path: a read of more rows than a window runs in chunks of
// up to kMaxChunk rows (fewer for a shorter read: the buffers are sized to it), each one forward of the session's blocks
// over chunk-wide buffers (the DeltaProduct states kept as the rows go). The MXFP8 products run on the FP8 block-scaled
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
    static constexpr int kMaxPairTail = 4096;   ///< rows of a tail chunk that runs beside the last full chunk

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
    /// The room back to the tier (its copies refilled); before a window decodes.
    bool end(cudaStream_t st, std::string& err);
    bool began() const { return began_; }
    Work& work() { return *w_; }

    /// The chunk's tokens (null: picture rows) and positions pos0.. to the work's io.
    void stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st);
    /// The same for the tail chunk run beside the open one (open_tail), into its own work's io.
    void stage_tail(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st);
    /// The first two MoE layers' staging copies, at a chunk's start.
    void start(cudaStream_t st);
    /// y [rows][m.rows] = x [rows][m.K] . m^T on the FP8 tensor cores.
    void mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st);
    /// y [rows][ld_y] = x [rows][K] . w^T (w BF16 [n_out][K], K at most the model width) on the BF16 tensor cores.
    void bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y, cudaStream_t st);
    /// The routed experts of MoE layer `l`: latent rows `lat` [rows][n_latent], choices `ids` [rows][k] into `out`
    /// [rows * k][n_latent] (row r * k + slot); then the layer's staging is free for the layer two after it.
    void experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st);
    /// A second chunk of up to `rows` rows to run beside the open one, block by block: a work with the open one's scratch and
    /// its own streams and positions, so the staged experts of a layer serve both. False, and nothing held, where the
    /// card has no room for those or there is no staging.
    bool open_tail(int rows, std::string& err);
    Work& tail() { return *w2_; }
    /// While set, experts() leaves its layer's staging in place, for the chunk that runs next in the same block to give back.
    void keep(bool k) { keep_ = k; }

private:
    void issue(int l);
    bool alloc_all(std::string& err);
    void free_all();
    uint64_t work_bytes(int R) const;

    Mistral5Model& m_;
    Session& s_;
    std::unique_ptr<Work> w_, w2_;
    std::vector<void*> bufs2_;                  // the tail's own streams and positions
    float* tail_streams_ = nullptr;
    int32_t* tail_io_ = nullptr;
    int tail_rows_ = 0;
    bool keep_ = false;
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
};

}  // namespace basalt::models::mistral5
