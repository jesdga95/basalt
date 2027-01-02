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

#include "basalt/kernels/stq_dense.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "models/museglimmer/split_blas.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

using basalt::kernels::StqPromptScratch;

class MuseGlimmerModel;
struct Geometry;
struct DraftState;
struct Mat;
struct StqMat;

/// The prompt path's buffers, shared by the model's sessions (one read at a time), and its chunk forward.
class PromptPath {
public:
    ~PromptPath();
    bool init(const MuseGlimmerModel& m, std::string& err);
    /// The device bytes init takes for a model of geometry `g` (with `drafter` when the drafter runs, plus STQ prompt scratch
    /// when `has_stq`; with `mx8` an 8-bit pack's MXFP8 planes in place of the FP4 ones; `split`: the layers are divided over cards).
    static uint64_t bytes(const Geometry& g, bool drafter, bool has_stq = false, int64_t stage_cells = 0, bool mx8 = false,
                          size_t min_stage_bytes = 0, bool split = false, bool has_stq_drafter = false,
                          bool drafter_blas = true);
    /// One chunk: `rows` (at most kChunk) tokens at positions pos0.. through every layer, their keys and values written to
    /// `caches` ([layer]); no head. Queued on `st`; `tokens` are host memory, staged before the call returns. `paced`: decode
    /// windows run beside it (PrefillRequest::beside): its layers go out a slice at a time against the step budget
    /// (model/beside.hpp), at most two slices in flight. `l1` (>= 0): only layers 0 .. l1 - 1 (a split's main card).
    /// `adapter`: the adapter its rows run with (an index into the model's bank, -1: none).
    /// `taps`: the drafter's taps of the chunk are taken (false: a chunk draft_commit will not follow).
    /// `kv_only`: as forward() takes it.
    /// `pics`: rows of the chunk that are a picture's, in place of their tokens' embeddings (as picture() takes them).
    struct PictureRows {
        int at, n;
        const float* rows;
    };
    void chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced = false,
               int l1 = -1, int adapter = -1, bool taps = true, bool kv_only = false, std::span<const PictureRows> pics = {});
    /// [vision] A picture's rows in place of embedded tokens: `rows` fp32 [n][n_embd] (host memory, staged before the call
    /// returns; the projector's rows enter the residual stream as they are) at positions pos0.., at most kChunk and not past
    /// the next multiple of it, through every layer as chunk() runs them (`l1` >= 0: layers 0 .. l1 - 1).
    void picture(const float* rows, int n, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, int l1 = -1,
                 int adapter = -1);
    /// The positions pos0 .. pos0 + rows - 1 on the card for forward() (staged before the call returns), queued on `st`.
    const int32_t* positions(int rows, int64_t pos0, cudaStream_t st);
    /// [vision] The overwriteable prefix of the idle prompt allocation. Only a larger picture needs park/unpark.
    std::span<uint8_t> vision_scratch() const;
    uint64_t vision_lend_bytes() const { return base_ ? base_bytes_ : 0; }
    void park();
    bool unpark(std::string& err);
    /// The stream a chunk read beside decode windows runs on (the lowest priority: decode windows take the card first).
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
    /// `taps`: the tap layers among them hand their rows to drafter_tap.
    /// `kv_only`: nothing reads the rows the model's last layer gives (a chunk with rows to follow before the read's
    /// stop: no head runs on it, and the rows after it read its keys and values alone). That layer, when it is among
    /// these and no tap taken here follows it, ends at its keys and values, and x_rows() is then not the residual.
    void forward(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches, cudaStream_t st,
                 bool paced, int adapter = -1, bool taps = true, bool kv_only = false);
    float* x_rows() const { return x_; }       ///< the residual rows [chunk][E] (fp32)
    float* xn_rows() const { return tmp_; }    ///< the next STQ or 8-bit layer's normed input rows [chunk][E] (fp32)
    void* a4_rows() const { return a4_; }      ///< a product's input rows as NVFP4 (fp4_dense::act_bytes(rows, cols))
    float* gs_rows() const { return gs_; }     ///< and their token scales [chunk]
    // [tensor] two-card sharded prompt chunk helpers (tensor_forward.cpp)
    const int32_t* tensor_embed(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st);
    const int32_t* tensor_picture(const float* rows, int n, int64_t pos0, cudaStream_t st);
    void tensor_attn_input(int l, int rank, int rows, cudaStream_t st);
    /// Layer l's attention up to its heads' rows as the output product takes them (NVFP4 codes, then the token scales), in
    /// outbox(true). The keys and values go to their cells after `before` (the chunk before has read the layer's cells);
    /// `read` is recorded once this chunk has.
    /// `kv_only`: the layer ends at its keys and values.
    void tensor_attn(int l, int rank, int rows, int64_t pos0, const int32_t* pos, const SegKv& cache, cudaEvent_t before,
                     cudaEvent_t read, bool kv_only, cudaStream_t st);
    /// Its MLP up to this card's partial sum, packed into outbox(false): of `rows` rows from row r0 on (a row's result does
    /// not depend on the others').
    void tensor_mlp(int l, int rank, int r0, int rows, cudaStream_t st);
    /// The sublayer's output into the residual, from this card's outbox and the other's rows in inbox: the attention's product
    /// over both cards' heads (each card runs all of it), then the MLP's two partial sums of rows r0 ...
    void tensor_attn_sum(int l, int rank, int rows, cudaStream_t st);
    void tensor_mlp_sum(int l, int rank, int r0, int rows, cudaStream_t st);
    /// What a card sends the other: the attention's rounded heads or the MLP's packed partial sums (tp_pack_rows10), in the
    /// projection output the sublayer leaves unused, and its bytes.
    uint8_t* outbox(bool attn) const { return reinterpret_cast<uint8_t*>(attn ? mlp_ : tmp_); }
    size_t outbox_bytes(bool attn, int rows) const;
    uint8_t* inbox(bool attn) const;
    void* stage_k() const { return base_ ? tmp_ : nullptr; }
    void* stage_v() const { return base_ ? mlp_ : nullptr; }
    size_t stage_bytes() const { return stage_bytes_; }
    /// Synchronize and release the lazy host-VMM raw prefix prefetch buffers.
    void free_kv_prefetch();

private:
    void check_stage(cudaError_t status, cudaStream_t st, const char* operation, bool reuse = false);
    const int32_t* stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st);
    /// Layer l's MLP of the rows in x_ into mlp_ with an adapter's steps on it, a slice of rows at a time.
    void adapted_mlp(int l, int rows, int adapter, cudaStream_t st);
    /// Project the rows in x_f32 (when non-null, FP32 directly for STQ) or packed in dact_ and add to the tap sum.
    void project_tap(int j, int rows, float* sum, cudaStream_t st, const float* x_f32 = nullptr);
    void* saved_tap(int j) const;
    size_t stage_bytes_ = 0;
    struct Carve;
    void layout(Carve& c, const Geometry& g, bool drafter, bool has_stq = false, int64_t stage_cells = 0, bool mx8 = false,
                size_t min_stage_bytes = 0, bool split = false, bool has_stq_drafter = false, bool drafter_blas = true);
    /// [drafter] y [rows][ld] = act (bf16 [rows][w.K]) times w (NVFP4, its values written out as bf16), on the BF16 tensor
    /// cores.
    void product(const Mat& w, float* y, int64_t ld, const void* act, int rows, cudaStream_t st);
    /// [drafter] y [rows][ld] = act ([rows][w.K], bf16 when x_bf16 else fp32) times w (STQ_PAIR1) using prompt STQ scratch.
    void stq_product(const StqMat& w, float* y, int64_t ld, const void* act, int rows, cudaStream_t st, bool x_bf16 = true);

    const MuseGlimmerModel* m_ = nullptr;
    void* base_ = nullptr;
    size_t base_bytes_ = 0;
    // Set when base_ is a reserved range backed by mapped pieces instead of one cudaMalloc block.
    struct Piece {
        uint64_t off = 0, bytes = 0;
        unsigned long long handle = 0;
    };
    static constexpr uint64_t kPieceBytes = uint64_t(64) << 20;
    std::vector<Piece> pieces_;
    uint64_t range_bytes_ = 0;
    bool map_pieces(size_t bytes);
    void free_base();
    int32_t* io_h_ = nullptr;          // pinned: tokens [chunk], positions [chunk]
    cudaEvent_t staged_ = nullptr;     // the last chunk's staging read
    int32_t* io_ = nullptr;            // device: the same
    float *x_ = nullptr, *tmp_ = nullptr, *mlp_ = nullptr;     // [C][E]
    float *qg_ = nullptr, *qp_ = nullptr, *att_ = nullptr;      // [C][qgkv rows], [C][n_head hd] x 2
    float* ad_z_ = nullptr;                                     // with adapters: their steps' scratch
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
    bool later_split_ = false;                                  // [split] on a later card (never projects drafter taps/context)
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
    cudaStream_t kv_copy_ = nullptr;   // async raw host-VMM prefix prefetch during prefill
    cudaEvent_t kv_ready_ = nullptr, kv_done_ = nullptr;
    uint8_t *kv_k_ = nullptr, *kv_v_ = nullptr;
    size_t kv_cap_ = 0;
};

}  // namespace basalt::models::museglimmer
