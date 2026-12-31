// src/models/museglimmer/drafter.hpp - Muse Glimmer's DFlash 2 drafter (the pack's dflash.* tensors, Meta's assistant
// release: tools/convert/checkpoint_museglimmer_drafter.py) on the main card beside the model.
//
// Its context: the residual after each of the model's layers 1, 13, 25, 37 and 49 (the taps), per row, projected by that
// layer's block of the feature projection as the layer ends (fc.J, NVFP4) and summed, then normed (hidden_norm) and, per
// drafter layer, keyed (k, k_norm, RoPE) and valued (v) into the session's ring of that layer at the row's position. Every
// row a window reads is committed (a rejected draft's row sits at a position the next block writes before it attends),
// and every prompt chunk but those no block can reach (draft_reaches, note_skip).
// A draft: one block of `block` rows at positions pos .. pos + block - 1, the anchor (the token at pos) then the mask
// token, each the model's NVFP4 embedding row without the model's embedding norm (the drafter was trained on the plain
// rows); the five layers (spec/dflash2_block.hpp: the shared passes, the products here on the window gemm, NVFP4 as
// released and the convolutions' BF16 kernel projections); rows 1 .. block - 1 normed (norm) and scored by the model's
// head (its plain rows, before the multiplier and softcap, as the release scores candidates); the selector's walk through
// each row's best candidates picks the drafts, each with its chance. The model checks every draft: drafts change only the speed.
#pragma once

#include "basalt/core/graph.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "basalt/spec/dflash2_block.hpp"
#include "models/museglimmer/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

struct DraftLayer {
    Mat q, k, v, o, gate, up, down;                      ///< NVFP4 planes as released
    StqMat stq_q, stq_k, stq_v, stq_o, stq_gate, stq_up, stq_down;   ///< non-null blob when STQ_PAIR1
    Mat gate1, up1, down1;                               ///< [tensor] card 1's halves of the MLP (gate, up and down are card 0's), else empty
    const uint16_t *conv_a = nullptr, *conv_f = nullptr;  ///< BF16 [4 E / group][E]: the convolutions' kernel projections
    StqMat stq_conv_a, stq_conv_f;                       ///< non-null blob when STQ_PAIR1
    const float *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    const float *base_a = nullptr, *base_f = nullptr;     ///< the convolutions' base kernels [2][2][E]
};

struct DraftWeights {
    DraftGeometry g;
    Mat fc[kTaps];                                        ///< tap j's block of the feature projection [E][E]
    StqMat stq_fc[kTaps];                                 ///< non-null blob when STQ_PAIR1
    const float *hidden_norm = nullptr, *norm = nullptr;
    const uint16_t* sel_h = nullptr;                      ///< BF16 [rank][E]
    StqMat stq_sel_h;                                     ///< non-null blob when STQ_PAIR1
    const uint16_t *pred = nullptr, *succ = nullptr;      ///< BF16 [vocab][rank]
    std::vector<DraftLayer> layers;
    uint64_t bytes = 0;
    bool has_stq = false;
    bool has_nvfp4 = false;
};

/// Keep a full target window past the visible context so rejected lookup rows cannot overwrite live keys.
inline int64_t draft_ring_cells(const DraftGeometry& d) { return (int64_t) d.window + kBatchRows; }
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
    float *x = nullptr, *xn = nullptr, *dyn = nullptr, *bq = nullptr, *bk = nullptr, *bv = nullptr;
    float *bqo = nullptr, *battn = nullptr, *tmp = nullptr;
    void *act = nullptr, *act_h = nullptr;   ///< bf16 inputs [B][max(E, qd)] and [B][ff]
    float *sel = nullptr, *lp = nullptr, *lp_scratch = nullptr;
    float* pairs = nullptr;                  ///< a block's selector dots of every candidate pair (candidate_path_pair_floats)
    int32_t *tok = nullptr, *bpos = nullptr;
    int64_t att_cells = 0;
};

/// A session's drafter: its rings, what they hold, and its last block's drafts.
constexpr int kTreeNodes = 32;   ///< a draft tree's nodes at most (kernels::DraftTree)
/// The tree's edge scores are the selector's terms over this temperature: its stated chances run high (an edge stated 0.6
/// is kept about a third of the time), so the softer scores spend the tree's nodes on alternatives near the root more and
/// on long paths less, which keeps more tokens a window. Only which drafts are verified changes.
constexpr float kTreeTemp = 1.0f / 0.6f;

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
    int32_t* blk = nullptr;          ///< device [4 kRows]: a lone session's block, its tokens [B], then its positions [B][3]
    int32_t* blk_h = nullptr;        ///< its pinned staging
    int pending = 0;                 ///< drafts the last draft_begin started
    /// The block's drafts as a best-first tree (kernels::candidate_tree over the same candidates, the anchor its root): a
    /// solo window's drafts are its first nodes (draft_end), verified as a tree (tree_window). Device, then its pinned copy.
    kernels::DraftTree* tree = nullptr;
    kernels::DraftTree* tree_h = nullptr;
    float* tree_scale = nullptr;     ///< device [2][kTreeNodes]: candidate_tree's unary and coupling scales by depth
    bool tree_ready = false;         ///< tree_h holds the last draft_begin's tree
    int tree_offered = 0;            ///< the nodes after the root that draft_end offered

    void clear_offer() {
        pending = 0;
        tree_ready = false;
        tree_offered = 0;
    }

    void rewind(int64_t pos) {
        end = std::min(end, pos);
        from = std::min(from, end);
        clear_offer();
    }
};

/// A lone session's drafter pass as a CUDA graph. The graph keeps the addresses and row counts it was captured with, so it is
/// good only while they are the pass's own; the positions are data on the card, which a commit or a rewind may move.
struct SoloGraph {
    core::CapturedGraph graph;
    bool warm = false;               ///< the first pass has run, direct: its kernels are loaded
    bool failed = false;             ///< the graph could not be captured or launched: the passes run direct
    std::vector<uint16_t*> dk, dv;   ///< the rings, the scratch and the rows (the pass's, its head's) of the graph
    const DraftScratch* sc = nullptr;
    int rp = 0, rn = 0;

    bool holds(const DraftState& ds, const DraftScratch* scratch, int rows, int n) const {
        return dk == ds.dk && dv == ds.dv && scratch == sc && rows == rp && n == rn;
    }
    void bind(const DraftState& ds, const DraftScratch* scratch, int rows, int n) {
        graph = core::CapturedGraph();
        warm = failed = false;
        dk = ds.dk, dv = ds.dv;
        sc = scratch, rp = rows, rn = n;
    }
};

/// Whether a block at `pos` may replay from a graph, over rings that hold the rows from `from` on: the graph's rows start where
/// the window does, so the rings must hold all of the window, or the whole text.
inline bool can_graph_draft(int64_t from, int64_t pos, int64_t window) { return from == 0 || from <= pos - window + 1; }

inline spec::dflash2::Shape draft_shape(const Geometry& g) {
    const DraftGeometry& d = g.draft;
    spec::dflash2::Shape sh;
    sh.H = g.n_embd;
    sh.n_head = d.n_head;
    sh.n_kv = d.n_kv;
    sh.head_dim = d.hd;
    sh.conv_group = d.conv_group;
    sh.ld_dyn = 4 * (int64_t) g.n_embd / d.conv_group;
    sh.window = d.window;
    sh.eps = d.eps;
    sh.rope = spec::dflash2::block_rope(d.hd, d.rope_base);
    return sh;
}

/// [tensor] The other card's half of a block's MLPs: its stream and scratch, and the link both cards' decode windows use.
struct DraftPeer {
    int device = 0;
    cudaStream_t s = nullptr;
    TpLink link[2];              ///< card 0's end, card 1's
    void *act = nullptr, *act_h = nullptr;
    float* y = nullptr;
    const kernels::wgemm::Workspace* ws = nullptr;
};

// The drafter's products on the window gemm (spec/dflash2_block.hpp's Ops): NVFP4 projections as released and BF16
// convolution projections, or opt-in STQ_PAIR1 projections through the shared dense STQ decode kernels.
struct DraftOps {
    const DraftWeights& w;
    const Geometry& g;
    void* abuf;                 // the products' bf16 rows
    float* xn;                  // the normed fp32 rows (the convolutions read them)
    const kernels::wgemm::Workspace& ws;
    cudaStream_t s;
    void* hbuf = nullptr;       // a block's pass: the SwiGLU's bf16 rows for the down product
    const StqDecodeScratch* stq = nullptr;   // dense STQ decode scratch (when the drafter holds STQ_PAIR1 tensors)
    const void* mlp_in = nullptr;            // deferred BF16 input for fused stq_dense_mlp (swiglu -> prod(Down))
    const DraftPeer* peer = nullptr;   // [tensor] runs half of every MLP

    spec::dflash2::LayerVecs layer(int l) const {
        const DraftLayer& L = w.layers[(size_t) l];
        return {L.attn_norm, L.ffn_norm, L.q_norm, L.k_norm, L.base_a, L.base_f};
    }
    int ff() const { return w.g.n_ff; }
    const void* norm(spec::dflash2::Kind, int, const float* x, const float* nw, int R) {
        kernels::wgemm::norm_pack(x, nw, w.g.eps, g.n_embd, R, abuf, xn, s);
        return abuf;
    }
    // Only the down projection asks for act(): its input is already packed by SwiGLU.
    const void* act(spec::dflash2::Kind, int, const float*, int, int) { return hbuf; }
    void* attn_act() { return abuf; }
    int64_t ld_dyn() const { return 4 * (int64_t) g.n_embd / w.g.conv_group; }
    const void* conv_act(spec::dflash2::Kind, int, const float* x, const float* dyn, const float* base, int R,
                         const kernels::WindowSegs* segs) {
        kernels::dyn_conv2_bf16(x, dyn, ld_dyn(), base, abuf, R, g.n_embd, w.g.conv_group, s, segs);
        return abuf;
    }
    static kernels::wgemm::Matrix mat(const Mat& m, float* y, int64_t ld) { return {m.w, m.rows, m.scale, y, ld}; }
    void run(kernels::wgemm::Call& c, const void* a, int R) { kernels::wgemm::gemm(c, a, R, ws, s); }
    void prod(spec::dflash2::Kind k, int l, const void* a, float* y, int R) {
        const DraftLayer& L = w.layers[(size_t) l];
        if (k == spec::dflash2::Kind::ConvA || k == spec::dflash2::Kind::ConvF) {
            const StqMat& sm = k == spec::dflash2::Kind::ConvA ? L.stq_conv_a : L.stq_conv_f;
            const int64_t dyn = ld_dyn();
            if (sm.blob) {
                stq_dense_gemm(dense_of(sm), a, true, y, dyn, R, *stq, s);
                return;
            }
            kernels::wgemm::Call c;
            c.fmt = kernels::wgemm::Format::Bf16;
            c.K = g.n_embd;
            c.m[0] = {(const uint8_t*) (k == spec::dflash2::Kind::ConvA ? L.conv_a : L.conv_f), dyn, nullptr, y, dyn};
            run(c, a, R);
            return;
        }
        if (k == spec::dflash2::Kind::Down && mlp_in && L.stq_gate.blob && L.stq_up.blob && L.stq_down.blob) {
            const void* x_in = mlp_in;
            mlp_in = nullptr;
            stq_dense_mlp(dense_of(L.stq_gate), dense_of(L.stq_up), dense_of(L.stq_down), x_in, true, y, L.stq_down.rows, R,
                          *stq, s);
            return;
        }
        const StqMat& sm = k == spec::dflash2::Kind::O ? L.stq_o : L.stq_down;
        if (sm.blob) {
            stq_dense_gemm(dense_of(sm), a, true, y, sm.rows, R, *stq, s);
            return;
        }
        const Mat& m = k == spec::dflash2::Kind::O ? L.o : L.down;
        kernels::wgemm::Call c;
        c.fmt = kernels::wgemm::Format::Nvfp4;
        c.K = m.K;
        c.m[0] = mat(m, y, m.rows);
        run(c, a, R);
        if (k == spec::dflash2::Kind::Down && L.down1.w) tp_partial_add(y, R, g.n_embd, peer->link[0], s);
    }
    // Card 1's half of layer l's MLP over the rows in `a`, its partial sum on the way back. Launched before card 0's half: a kernel
    // that waits for the other card then waits only for one already launched there.
    void peer_mlp(const DraftLayer& L, const void* a, int R) const {
        const int E = g.n_embd;
        tp_broadcast_send(nullptr, a, R, E, peer->link[0], s);
        const core::OnDevice on(peer->device);
        const kernels::PdlScope pdl(true, true);
        tp_broadcast_recv(nullptr, peer->act, R, E, peer->link[1], peer->s);
        kernels::wgemm::Call c;
        c.fmt = kernels::wgemm::Format::Nvfp4;
        c.K = E;
        c.m[0] = mat(L.gate1, nullptr, L.gate1.rows);
        c.m[1] = mat(L.up1, nullptr, L.up1.rows);
        c.n = 2;
        c.epi = kernels::wgemm::Epilogue::SwiGLU;
        c.act_out = peer->act_h;
        kernels::wgemm::gemm(c, peer->act, R, *peer->ws, peer->s);
        kernels::wgemm::Call d;
        d.fmt = kernels::wgemm::Format::Nvfp4;
        d.K = L.down1.K;
        d.m[0] = mat(L.down1, peer->y, E);
        kernels::wgemm::gemm(d, peer->act_h, R, *peer->ws, peer->s);
        tp_partial_send(peer->y, R, E, peer->link[1], peer->s);
    }
    void qkv(int l, const float*, const void* a, float* q, float* k, float* v, int R) {
        const DraftLayer& L = w.layers[(size_t) l];
        if (L.stq_q.blob || L.stq_k.blob || L.stq_v.blob) {
            kernels::wgemm::Call c;
            c.fmt = kernels::wgemm::Format::Nvfp4;
            c.K = g.n_embd;
            c.n = 0;
            const auto add_or_stq = [&](const Mat& nv, const StqMat& sm, float* out) {
                if (sm.blob) stq_dense_gemm(dense_of(sm), a, true, out, sm.rows, R, *stq, s);
                else c.m[c.n++] = mat(nv, out, nv.rows);
            };
            add_or_stq(L.q, L.stq_q, q);
            add_or_stq(L.k, L.stq_k, k);
            add_or_stq(L.v, L.stq_v, v);
            if (c.n > 0) run(c, a, R);
            return;
        }
        kernels::wgemm::Call c;
        c.fmt = kernels::wgemm::Format::Nvfp4;
        c.K = g.n_embd;
        c.m[0] = mat(L.q, q, L.q.rows);
        c.m[1] = mat(L.k, k, L.k.rows);
        c.m[2] = mat(L.v, v, L.v.rows);
        c.n = 3;
        run(c, a, R);
    }
    void swiglu(int l, const float*, const void* a, float*, int R) {
        const DraftLayer& L = w.layers[(size_t) l];
        if (L.stq_gate.blob && L.stq_up.blob) {
            if (L.stq_down.blob) {
                mlp_in = a;   // defer to prod(Kind::Down) so stq_dense_mlp fuses SwiGLU with down's input Hadamard in FP32
                return;
            }
            stq_dense_swiglu(dense_of(L.stq_gate), dense_of(L.stq_up), a, true, static_cast<uint16_t*>(hbuf), nullptr, R,
                             *stq, s);
            return;
        }
        if (L.down1.w) peer_mlp(L, a, R);
        kernels::wgemm::Call c;
        c.fmt = kernels::wgemm::Format::Nvfp4;
        c.K = g.n_embd;
        c.m[0] = mat(L.gate, nullptr, L.gate.rows);
        c.m[1] = mat(L.up, nullptr, L.up.rows);
        c.n = 2;
        c.epi = kernels::wgemm::Epilogue::SwiGLU;
        c.act_out = hbuf;
        run(c, a, R);
    }
    void kv(int l, const void* a, float* k, float* v, int n) {
        const DraftLayer& L = w.layers[(size_t) l];
        if (L.stq_k.blob || L.stq_v.blob) {
            kernels::wgemm::Call c;
            c.fmt = kernels::wgemm::Format::Nvfp4;
            c.K = g.n_embd;
            c.n = 0;
            if (L.stq_k.blob) stq_dense_gemm(dense_of(L.stq_k), a, true, k, L.stq_k.rows, n, *stq, s);
            else c.m[c.n++] = mat(L.k, k, L.k.rows);
            if (L.stq_v.blob) stq_dense_gemm(dense_of(L.stq_v), a, true, v, L.stq_v.rows, n, *stq, s);
            else c.m[c.n++] = mat(L.v, v, L.v.rows);
            if (c.n > 0) run(c, a, n);
            return;
        }
        kernels::wgemm::Call c;
        c.fmt = kernels::wgemm::Format::Nvfp4;
        c.K = g.n_embd;
        c.m[0] = mat(L.k, k, L.k.rows);
        c.m[1] = mat(L.v, v, L.v.rows);
        c.n = 2;
        run(c, a, n);
    }
};

// rows' positions pos .. pos + n - 1 as [n][3] (every axis the same) in `h`
inline void fill_positions(int32_t* h, int n, int64_t pos) {
    for (int t = 0; t < n; ++t) h[t * 3] = h[t * 3 + 1] = h[t * 3 + 2] = (int32_t) (pos + t);
}
// the same in pinned `h`, then on the device in `d`
inline void upload_positions(int32_t* h, int32_t* d, int n, int64_t pos, cudaStream_t s) {
    fill_positions(h, n, pos);
    cudaMemcpyAsync(d, h, (size_t) n * 3 * 4, cudaMemcpyHostToDevice, s);
}

inline void note_reset(DraftState& ds, int64_t pos) {
    ds.from = ds.end = pos;
    ds.clear_offer();
}

// Rows were written up to `to`, a draft block's own or rejected ones included. A row at p takes the cell of p - cells, so
// what they wrapped over is gone, after a rewind too.
inline void note_written(DraftState& ds, int64_t to) { ds.from = std::max(ds.from, to - ds.cells); }

inline void note_commit(DraftState& ds, int64_t pos, int n) {
    if (pos == 0 || pos > ds.end || pos < ds.from) ds.from = pos;
    note_written(ds, pos + n);
    ds.end = pos + n;
    ds.clear_offer();
}

// The conversation goes back to pos in place: the rows below it stay, unless none is left there.
inline void note_rewind(DraftState& ds, int64_t pos) {
    if (pos > ds.end) note_reset(ds, pos);
    else ds.rewind(pos);
}

// Whether a block can reach rows pos .. pos + n - 1 of a read that goes on to `stop` before anything drafts: a block
// reads the window below its anchor, so rows a ring's cells or more below the stop are out of every block's reach, and
// the rows read after them take their cells.
inline bool draft_reaches(const DraftState& ds, int64_t pos, int n, int64_t stop) { return pos + n + ds.cells > stop; }

// What the rings hold once rows pos .. pos + n - 1 have passed uncommitted: nothing below the row after them.
inline void note_skip(DraftState& ds, int64_t pos, int n) { ds.from = ds.end = pos + n; }

/// The floats of a block pass's attention scratch over B rows.
inline int64_t draft_attn_floats(const DraftGeometry& d, int64_t B) {
    return (int64_t) kernels::gqa_decode_scratch_floats(draft_ring_cells(d), (int) B, d.n_head, d.hd);
}

/// The scratch for a forward of R rows, one allocation each through `a` (bytes -> pointer; a counting `a` sizes it). The
/// blocks' attention takes `battn` when the caller has draft_attn_floats free for it.
template <class A>
void lay_draft(DraftScratch& s, const Geometry& g, int64_t R, int64_t B, A&& a, float* battn = nullptr) {
    const DraftGeometry& d = g.draft;
    // The taps consume R target rows. A pass through the drafter takes B rows, one block for a lone session.
    const int64_t E = g.n_embd, qd = (int64_t) d.n_head * d.hd, kd = (int64_t) d.n_kv * d.hd;
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    auto i = [&](int64_t n) { return (int32_t*) a((size_t) n * 4); };
    s.dacc = f(R * E), s.dtmp = f(R * E);
    s.dact = a((size_t) R * E * 2);
    s.dk = f(R * kd), s.dv = f(R * kd);
    s.cpos = i(R * 3);
    if (!B) return;   // side prefill only commits context rows
    s.x = f(B * E), s.xn = f(B * E), s.dyn = f(B * 4 * E / d.conv_group);
    s.bq = f(B * qd), s.bk = f(B * kd), s.bv = f(B * kd), s.bqo = f(B * qd), s.tmp = f(B * E);
    s.att_cells = draft_ring_cells(d);
    s.battn = battn ? battn : f(draft_attn_floats(d, B));
    s.act = a((size_t) B * std::max(E, qd) * 2);
    s.act_h = a((size_t) B * d.n_ff * 2);
    s.sel = f(B * d.rank);
    s.lp = f(kRows * kernels::kLogprobStride);
    s.lp_scratch = f((int64_t) kernels::row_logprobs_scratch_floats(kRows, g.n_vocab));
    s.pairs = f((int64_t) kernels::candidate_path_pair_floats((int) B, d.top_k));
    s.tok = i(B), s.bpos = i(B * 3);
}

}  // namespace basalt::models::museglimmer
