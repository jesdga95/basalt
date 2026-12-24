// src/models/museglimmer/prompt.hpp - the prompt path of Muse Glimmer: a read of more rows than a decode window runs in
// chunks of up to kChunk rows, each one forward over chunk-wide row buffers. Every product is W4A4 on the FP4 block-scaled
// tensor cores (prefill/fp4_dense.hpp) against the release's NVFP4 weights: the attention's activations rounded to NVFP4
// with per-token scales, the MLP's with the release's static input scales as the release's recipe runs it (decode stays
// A16); the attention runs flash style over the caches (attn_prompt); the rest are the decode forward's kernels over all
// the rows. A chunk leaves the caches as decode windows of the same tokens would: a window layer's ring holds the
// window and a chunk, so the chunk's keys go straight to their cells. An 8-bit pack's products (Pack::mx8) are W8A8 on
// the FP8 block-scaled tensor cores (prefill/moe_mxfp8.hpp, a chunk's rows as one dense matrix's): every input rounded to
// MXFP8 per 32 values, the SwiGLU fused into the gate and up product.
#pragma once

#include "basalt/models/museglimmer/loop_hooks.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "basalt/models/museglimmer/stq_dense.hpp"
#include "models/museglimmer/split_blas.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <utility>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

class MuseGlimmerModel;
struct Geometry;
struct DraftState;
struct Mat;

// Rows of a looped visit's MLP staged at a time: gate and up as two FP32 products, their deltas, SwiGLU and down
// (design 3, checklist 5).  Each row's bits do not depend on the block (fp4_dense's products and quantize are per token).
constexpr int kLoopMlpRows = 256;

/// The prompt path's buffers, shared by the model's sessions (one read at a time), and its chunk forward.
class PromptPath {
public:
    ~PromptPath();
    bool init(const MuseGlimmerModel& m, std::string& err);
    /// The device bytes init takes for a model of geometry `g` (with `drafter` when the drafter runs, plus STQ prompt scratch
    /// when `has_stq`; with `mx8` an 8-bit pack's MXFP8 planes in place of the FP4 ones; with a loop adapter whose config is
    /// `lc` the loop buffers, sized for a widest rank `loop_rank`).
    static uint64_t bytes(const Geometry& g, bool drafter, bool has_stq = false, int64_t stage_cells = 0, bool mx8 = false,
                          const model::loop::Config& lc = {}, int loop_rank = 0);
    /// One chunk: `rows` (at most kChunk) tokens at positions pos0.. through every layer, their keys and values written to
    /// `caches` ([layer]); no head. Queued on `st`; `tokens` are host memory, staged before the call returns. `paced`: decode
    /// windows run beside it (PrefillRequest::beside): its layers go out a slice at a time against the step budget
    /// (model/beside.hpp), at most two slices in flight. `l1` (>= 0): only layers 0 .. l1 - 1 (a split's main card).
    void chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced = false,
               int l1 = -1);
    /// [vision] A picture's rows in place of embedded tokens: `rows` fp32 [n][n_embd] (host memory, staged before the call
    /// returns; the projector's rows enter the residual stream as they are) at positions pos0.., at most kChunk and not past
    /// the next multiple of kChunk, through every layer as chunk() runs them (`l1` >= 0: layers 0 .. l1 - 1).
    void picture(const float* rows, int n, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, int l1 = -1);
    /// The positions pos0 .. pos0 + rows - 1 on the card for forward() (staged before the call returns), queued on `st`.
    const int32_t* positions(int rows, int64_t pos0, cudaStream_t st);
    /// [vision] The buffers go back to the driver while a request's pictures are encoded (park) and come back after
    /// (unpark: false when the card no longer has their room). Nothing may run a chunk between the two.
    void park();
    bool unpark(std::string& err);
    /// The stream a chunk read beside decode windows runs on (the greatest priority: the windows take what it leaves).
    cudaStream_t beside_stream() const { return beside_; }
    /// The drafter's view of a chunk: tap j is the residual after layer kTapLayers[j] (Session::drafter_tap), through its
    /// block of fc into the chunk's tap sum (drafter.cpp). A no-op without a drafter.
    /// On a split's later card the tap's packed rows go to the main card's path (taps_to) and its block runs there, in j order.
    void drafter_tap(int j, const float* x, int rows, cudaStream_t st);
    /// [split] A later card's taps: into the main card's activation buffer on `main_st`.
    void taps_to(PromptPath* main, cudaStream_t main_st, bool defer) {
        main_ = main, main_st_ = main_st, defer_taps_ = defer;
    }
    /// [split] Keep this chunk's partial tap sum in tmp_ while the next starts a fresh sum in dacc_.
    void rotate_taps() { std::swap(tmp_, dacc_); }
    /// [split] On the main card after both forwards: finish the earlier sum without touching the later one.
    void finish_taps(const PromptPath& other, int dev, int rows, cudaStream_t st);
    /// The last chunk's rows (its tap sum) into a session's drafter rings at pos0 .. (drafter.cpp).
    void draft_commit(DraftState& ds, int rows, int64_t pos0, cudaStream_t st, bool earlier = false);
    /// Layers l0 .. l1 - 1 of a chunk of `rows` rows at positions `pos` (device, pos0..). l0 == 0: from the embedded rows
    /// in x_rows(); l0 > 0: the caller has written x_rows() (the residual) and a4_rows(), gs_rows() (layer l0's attention
    /// input). After it, x_rows() holds the residual and, l1 < n_layers, a4_rows(), gs_rows() layer l1's attention input
    /// (an STQ layer's and an 8-bit pack's: xn_rows(), the normed fp32 rows, in place of both).
    void forward(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches, cudaStream_t st,
                 bool paced);
    float* x_rows() const { return x_; }       ///< the residual rows [kChunk][E] (fp32)
    float* xn_rows() const { return tmp_; }    ///< the next STQ or 8-bit layer's normed input rows [kChunk][E] (fp32)
    void* a4_rows() const { return a4_; }      ///< a product's input rows as NVFP4 (fp4_dense::act_bytes(rows, cols))
    float* gs_rows() const { return gs_; }     ///< and their token scales [kChunk]

private:
    /// Project the packed rows in dact_ and add them to the tap sum, in layer order.
    void project_tap(int j, int rows, float* sum, cudaStream_t st);
    /// A looped visit's LoRA delta on `target` into y's rows (ldy apart) from x (ldx apart); a no-op without one.
    void loop_delta(const LoopStep& v, int target, const float* x, int64_t ldx, float* y, int64_t ldy, int rows,
                    cudaStream_t st);
    /// A chunk over the looped adapter's visit list (design 6.2): the prompt path's NVFP4 forward with the entry/mixer
    /// kernels before a visit, the LoRA deltas on the FP32 product rows, each visit's own KV slot and pass 0 once.
    void forward_loop(const model::loop::Adapter& lp, int l0, int l1, int rows, int64_t pos0, const int32_t* pos,
                      const std::vector<SegKv>& caches, cudaStream_t st, bool paced);
    void* saved_tap(int j) const;
    size_t stage_bytes_ = 0;
    struct Carve;
    void layout(Carve& c, const Geometry& g, bool drafter, bool has_stq = false, int64_t stage_cells = 0, bool mx8 = false,
                const model::loop::Config* lc = nullptr, int loop_rank = 0);
    /// [drafter] y [rows][ld] = act (bf16 [rows][w.K]) times w (NVFP4, its values written out as bf16), on the BF16 tensor
    /// cores.
    void product(const Mat& w, float* y, int64_t ld, const void* act, int rows, cudaStream_t st);

    const MuseGlimmerModel* m_ = nullptr;
    void* base_ = nullptr;
    int32_t* io_h_ = nullptr;          // pinned: tokens [kChunk], positions [kChunk]
    cudaEvent_t staged_ = nullptr;     // the last chunk's staging read
    int32_t* io_ = nullptr;            // device: the same
    float *x_ = nullptr, *tmp_ = nullptr, *mlp_ = nullptr;     // [C][E]
    float *qg_ = nullptr, *qp_ = nullptr, *att_ = nullptr;      // [C][qgkv rows], [C][n_head hd] x 2
    void* a4_ = nullptr;                                        // a product's FP4 input [C][max(n_embd, qd)]
    float* gs_ = nullptr;                                       // and its token scales [C]
    void* a4d_ = nullptr;                                       // the SwiGLU as the down product's FP4 input [C][n_ff]
    float* gsd_ = nullptr;                                      // and its token scales [C]
    void* mxa_ = nullptr;                                       // an 8-bit pack's, for the four above: a product's MXFP8 input [C][max(n_embd, qd)]
    uint16_t* h16_ = nullptr;                                   // the SwiGLU's fp16 rows [C][n_ff]
    void* mxh_ = nullptr;                                       // and those rows as the down product's MXFP8 input
    int32_t* plan_ = nullptr;                                   // the rows as one matrix: bounds {0, rows}, then its block offsets [2]
    int plan_rows_ = 0;                                         // the rows plan_ holds (0: not written since the carve)
    StqPromptScratch stq_;                                      // dense STQ prompt scratch (carved from base_ when has_stq)
    uint16_t* wb_ = nullptr;                                    // product's (the drafter's matrices)
    static constexpr size_t kBlasWorkspace = 32u << 20;
    void* blas_ = nullptr;                                      // cublasHandle_t
    std::unique_ptr<MainCardBlas> main_bits_;                   // [split] on a later card: the main card's algorithms
    PromptPath* main_ = nullptr;                                // [split] on a later card: the main card's path, its taps' home
    cudaStream_t main_st_ = nullptr;
    bool defer_taps_ = false;
    cudaEvent_t tap_sent_ = nullptr, tap_used_ = nullptr;       // a tap's rows on the main card, and taken there
    void* blas_ws_ = nullptr;
    float* zero_ = nullptr;                                     // the products' beta
    float* dacc_ = nullptr;                                     // with a drafter: the chunk's tap sum [C][E]
    void* dact_ = nullptr;                                      // and its bf16 rows [C][E] (a tap's, then the context's)
    int32_t* cpos_ = nullptr;                                   // and the rows' positions [C][3]
    int32_t* cpos_h_ = nullptr;                                 // (pinned staging)
    cudaEvent_t pace_[2] = {};         // a paced chunk's last two slices
    cudaStream_t beside_ = nullptr;
    // the looped adapter (null: the stock path): its visit list and the chunk's loop buffers
    const model::loop::Adapter* lp_ = nullptr;
    std::vector<LoopStep> steps_;
    float *R_anchor_ = nullptr, *R_mprev_ = nullptr;   // [C][E] FP32: R entering core_lb, and after core_le - 1
    float* lora_tmp_ = nullptr;                        // [C][max rank]
    basalt::kernels::LoopScratch loop_sc_;             // the shared loop kernels' row-driver scratch
    float *mlp_gate_ = nullptr, *mlp_up_ = nullptr, *mlp_h_ = nullptr;   // [kLoopMlpRows][F]
    void *mlp_act_ = nullptr, *mlp_actd_ = nullptr;    // the block's FP4 planes for gate/up and for down
    float *mlp_gs_ = nullptr, *mlp_gsd_ = nullptr;     // and their token scales [kLoopMlpRows]
};

}  // namespace basalt::models::museglimmer
