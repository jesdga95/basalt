// src/models/museglimmer/drafter.hpp - Muse Glimmer's DFlash 2 drafter (the pack's dflash.* tensors, Meta's assistant
// release: tools/convert/checkpoint_museglimmer_drafter.py) on the main card beside the model.
//
// Its context: the residual after each of the model's layers 1, 13, 25, 37 and 49 (the taps), per row, projected by that
// layer's block of the feature projection as the layer ends (fc.J, NVFP4) and summed, then normed (hidden_norm) and, per
// drafter layer, keyed (k, k_norm, RoPE) and valued (v) into the session's ring of that layer at the row's position. Every
// row a window or a prompt chunk reads is committed: a rejected draft's row sits at a position the next block writes
// before it attends.
// A draft: one block of `block` rows at positions pos .. pos + block - 1, the anchor (the token at pos) then the mask
// token, each the model's NVFP4 embedding row without the model's embedding norm (the drafter was trained on the plain
// rows); the five layers (spec/dflash2_block.hpp: the shared passes, the products here on the window gemm, NVFP4 as
// released and the convolutions' BF16 kernel projections); rows 1 .. block - 1 normed (norm) and scored by the model's
// head (its plain rows, before the multiplier and softcap, as the release scores candidates); the selector's walk through
// each row's best candidates picks the drafts, each with its chance. The model checks every draft: drafts change only the speed.
#pragma once

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "models/museglimmer/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

struct DraftLayer {
    Mat q, k, v, o, gate, up, down;                      ///< NVFP4 planes as released
    const uint16_t *conv_a = nullptr, *conv_f = nullptr;  ///< BF16 [4 E / group][E]: the convolutions' kernel projections
    const float *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    const float *base_a = nullptr, *base_f = nullptr;     ///< the convolutions' base kernels [2][2][E]
};

struct DraftWeights {
    DraftGeometry g;
    Mat fc[kTaps];                                        ///< tap j's block of the feature projection [E][E]
    const float *hidden_norm = nullptr, *norm = nullptr;
    const uint16_t* sel_h = nullptr;                      ///< BF16 [rank][E]
    const uint16_t *pred = nullptr, *succ = nullptr;      ///< BF16 [vocab][rank]
    std::vector<DraftLayer> layers;
    uint64_t bytes = 0;
};

/// A ring's cells: the window and a block past it (a block's own cells never cover a position the window still reads).
inline int64_t draft_ring_cells(const DraftGeometry& d) { return (int64_t) d.window + 64; }
/// One session's rings, in bytes (fp16 keys and values of every drafter layer).
inline uint64_t draft_ring_bytes(const DraftGeometry& d) {
    return (uint64_t) d.layers * 2 * draft_ring_cells(d) * d.n_kv * d.hd * 2;
}

/// The drafter's scratch beside a forward's (Shared's, R rows): the taps' sum and a block's buffers.
struct DraftScratch {
    float* dacc = nullptr;       ///< [R][E] the taps' projected sum of the window's rows
    float* dtmp = nullptr;       ///< [R][E] a tap's product before it is added
    void* dact = nullptr;        ///< bf16 rows [R][E] of a tap, then of the context's normed rows
    float *dk = nullptr, *dv = nullptr;   ///< [R][n_kv hd] the context's keys and values before their prep
    int32_t* cpos = nullptr;     ///< [R][3] the context rows' positions
    // a block (kRows rows)
    float *x = nullptr, *xn = nullptr, *dyn = nullptr, *bh = nullptr, *bq = nullptr, *bk = nullptr, *bv = nullptr;
    float *bqo = nullptr, *battn = nullptr, *bao = nullptr, *tmp = nullptr, *h = nullptr;
    void *act = nullptr, *act_h = nullptr;   ///< bf16 rows of the products' inputs [kRows][max(E, qd, ff)]
    float *hraw = nullptr, *hl = nullptr;    ///< the head's rows [kRows][vocab rows] and their logits [kRows][vocab]
    float *sel = nullptr, *lp = nullptr, *lp_scratch = nullptr;
    int32_t *tok = nullptr, *bpos = nullptr;
    int64_t att_cells = 0;
};

/// A session's drafter: its rings, what they hold, and its last block's drafts.
constexpr int kTreeNodes = 32;   ///< a draft tree's nodes at most (kernels::DraftTree)
constexpr int kTreeWide = 8;     ///< the nodes a tree window takes at least, when the tree has them

struct DraftState {
    std::vector<uint16_t*> dk, dv;   ///< [layer] fp16 [cells][n_kv][hd], position p in cell p % cells
    int64_t cells = 0;
    int64_t from = 0;                ///< the lowest position the rings hold for this conversation
    int64_t end = 0;                 ///< the position after the last committed row
    int32_t* anchor = nullptr;       ///< device: the block's anchor
    int32_t* ids = nullptr;          ///< device [kRows]: the drafts
    float* conf = nullptr;           ///< device [kRows]: their chances
    int32_t* ids_h = nullptr;        ///< pinned copies
    float* conf_h = nullptr;
    int32_t* tok_h = nullptr;        ///< pinned staging: a block's tokens [kRows], positions [kRows][3], a commit's positions
    int32_t* pos_h = nullptr;
    int32_t* cpos_h = nullptr;       ///< [kBatchRows][3]
    int pending = 0;                 ///< drafts the last draft_begin started
    /// The block's drafts as a best-first tree (kernels::candidate_tree over the same candidates, the anchor its root): a
    /// solo window verifies its first nodes in place of the path's drafts. Device, then its pinned copy.
    kernels::DraftTree* tree = nullptr;
    kernels::DraftTree* tree_h = nullptr;
    bool tree_ready = false;         ///< tree_h holds the last draft_begin's tree
    int tree_drafts = 0;             ///< the drafts that draft_begin offered (ids_h)
    cudaStream_t tree_stream = nullptr;   ///< the tree's walk beside the path's
    cudaEvent_t tree_go = nullptr, tree_done = nullptr;
    ~DraftState() {
        if (tree_go) cudaEventDestroy(tree_go);
        if (tree_done) cudaEventDestroy(tree_done);
        if (tree_stream) cudaStreamDestroy(tree_stream);
    }
};

/// The scratch for a forward of R rows, one allocation each through `a` (bytes -> pointer; a counting `a` sizes it).
template <class A>
void lay_draft(DraftScratch& s, const Geometry& g, int64_t R, A&& a) {
    const DraftGeometry& d = g.draft;
    const int64_t E = g.n_embd, B = kRows, qd = (int64_t) d.n_head * d.hd, kd = (int64_t) d.n_kv * d.hd;
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    auto i = [&](int64_t n) { return (int32_t*) a((size_t) n * 4); };
    s.dacc = f(R * E), s.dtmp = f(R * E);
    s.dact = a((size_t) R * E * 2);
    s.dk = f(R * kd), s.dv = f(R * kd);
    s.cpos = i(R * 3);
    s.x = f(B * E), s.xn = f(B * E), s.dyn = f(B * 4 * E / d.conv_group), s.bh = f(B * E);
    s.bq = f(B * qd), s.bk = f(B * kd), s.bv = f(B * kd), s.bqo = f(B * qd), s.bao = f(B * qd), s.tmp = f(B * E), s.h = f(B * d.n_ff);
    s.att_cells = draft_ring_cells(d);
    s.battn = f((int64_t) kernels::gqa_decode_scratch_floats(s.att_cells, (int) B, d.n_head, d.hd));
    s.act = a((size_t) B * std::max<int64_t>({E, qd, d.n_ff}) * 2);
    s.act_h = a((size_t) B * d.n_ff * 2);
    s.hraw = f(B * g.vocab_rows()), s.hl = f(B * g.n_vocab);
    s.sel = f(B * d.rank);
    s.lp = f(B * kernels::kLogprobStride);
    s.lp_scratch = f((int64_t) kernels::row_logprobs_scratch_floats(B, g.n_vocab));
    s.tok = i(B), s.bpos = i(B * 3);
}

}  // namespace basalt::models::museglimmer
