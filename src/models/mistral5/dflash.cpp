// src/models/mistral5/dflash.cpp - the block drafter's scratch, its context's commit and a block's drafts (dflash.hpp).
#include "models/mistral5/dflash.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "models/mistral5/kernels/dflash_ops.hpp"
#include "models/mistral5/model.hpp"

#include <exception>
#include <initializer_list>
#include <vector>

namespace basalt::models::mistral5 {

namespace bk = basalt::kernels;
namespace wg = basalt::kernels::wgemm;
namespace df = basalt::spec::dflash2;

/// The rows the scratch holds: a commit's piece, a pass of blocks, the drafts scored at a time, and the blocks of a pass.
struct DflashRows {
    int commit = 0, block = 0, head = 0, segs = 0;
};

/// The scratch: a commit's piece of rows and a pass of blocks' buffers, carved from one allocation (lay).
struct DflashScratch {
    // a commit's piece (rows.commit rows)
    float* commit_projection = nullptr;                       ///< [rows][E] the taps' projection
    void* commit_act = nullptr;                               ///< its normed rows, bf16
    float *commit_keys = nullptr, *commit_values = nullptr;   ///< [rows][n_kv hd] a layer's keys and values before their prep
    int32_t* commit_pos = nullptr;                            ///< [rows][3] the rows' positions
    // a pass of blocks (rows.block rows)
    float *x = nullptr, *xn = nullptr, *dyn = nullptr, *bq = nullptr, *bk = nullptr, *bv = nullptr;
    float *bqo = nullptr, *battn = nullptr, *tmp = nullptr;
    void *act = nullptr, *act_h = nullptr;      ///< bf16 inputs [rows][max(E, n_head hd)] and [rows][ff]
    float *gate = nullptr, *up = nullptr;       ///< [rows][ff] the MLP's two products in a format with no fused SwiGLU
    void* xq = nullptr;                         ///< rows.head drafts' normed rows as the head reads them (q8_1), its logits
    float *logits = nullptr, *sel = nullptr, *lp = nullptr, *lp_scratch = nullptr, *pairs = nullptr;
    int32_t *tok = nullptr, *bpos = nullptr;    ///< the blocks' tokens [rows] and positions [rows][3]
    int32_t* ids = nullptr;                     ///< [rows.segs][drafts] the drafts and their chances
    float* conf = nullptr;
    int32_t* ids_h = nullptr;                   ///< pinned [slots][drafts]: each session's copies
    float* conf_h = nullptr;
    // several slots' alone
    void* picked = nullptr;                     ///< the rows of a piece or a pass picked out of a wider window
    int32_t* masks = nullptr;                   ///< [rows.head] the mask token
    DflashRows rows;
    wg::Workspace ws;
    int64_t att_cells = 0;
    df::Shape shape;
};

namespace {

constexpr int kGroup = wg::kRows;   // a session's rows in a commit's piece, at most: below any ring's cells
constexpr int kHeadRows = 64;       // the drafts of several blocks scored at a time: their logits are most of the scratch

// One slot has room for a block and a group of its rows; several share a pass of at most a batch window's rows.
DflashRows rows_of(const DflashGeometry& d, int slots) {
    if (slots <= 1) return {kGroup, d.block, d.block - 1, 1};
    const int block = std::max(d.block, std::min(slots * d.block, kBatchCap));
    return {std::max(kGroup, block), block, std::min(slots * (d.block - 1), kHeadRows), std::min(slots, bk::kWindowSegsMax)};
}

// The window gemm's workspace for one group of rows over every product the drafter makes. A projection's format is the
// pack's, known once it is loaded, so each product counts in every format it may come in.
void workspace(const DflashGeometry& d, int64_t E, size_t& partial, size_t& tickets) {
    const int64_t qd = (int64_t) d.n_head * d.hd, kd = (int64_t) d.n_kv * d.hd;
    struct Product {
        int64_t K;
        int n;
        int64_t rows[wg::kMaxMatrices];
        bool mlp = false;   // gate and up
    };
    const Product all[] = {{(int64_t) d.readouts.size() * E, 1, {E}},   // fc
                           {E, 2, {kd, kd}},                           // the context's k and v
                           {E, 3, {qd, kd, kd}},
                           {qd, 1, {E}},
                           {E, 2, {d.ff, d.ff}, true},
                           {d.ff, 1, {E}},
                           {E, 1, {4 * E / d.conv_group}},             // a convolution's kernel projection
                           {E, 1, {d.rank}}};                          // the selector's
    partial = tickets = 0;
    for (const Product& p : all) {
        for (const wg::Format f : {wg::Format::Bf16, wg::Format::Q8, wg::Format::Nvfp4}) {
            wg::Call c;
            c.fmt = f, c.K = p.K, c.n = p.n;
            for (int i = 0; i < p.n; ++i) c.m[i].rows = p.rows[i];
            if (p.mlp && f == wg::Format::Nvfp4) c.epi = wg::Epilogue::SwiGLU;
            size_t pf = 0, t = 0;
            wg::workspace_need(c, pf, t);
            partial = std::max(partial, pf);
            tickets = std::max(tickets, t);
        }
    }
}

// a buffer's bytes in the arena: a kernel's vector loads start on 128 bytes
constexpr size_t pad(size_t bytes) { return (bytes + 127) / 128 * 128; }

// The scratch's buffers, each through `a` (bytes -> pointer; a counting `a` sizes the arena).
template <class A>
void lay(DflashScratch& s, const DflashGeometry& d, int64_t E, int64_t head_rows, int slots, A&& a) {
    s.rows = rows_of(d, slots);
    const int64_t B = s.rows.block, D = B - 1, C = s.rows.commit, H = s.rows.head;
    const int64_t qd = (int64_t) d.n_head * d.hd, kd = (int64_t) d.n_kv * d.hd;
    auto f = [&](int64_t n) { return static_cast<float*>(a((size_t) n * 4)); };
    auto i = [&](int64_t n) { return static_cast<int32_t*>(a((size_t) n * 4)); };
    s.commit_projection = f(C * E), s.commit_act = a((size_t) C * E * 2);
    s.commit_keys = f(C * kd), s.commit_values = f(C * kd);
    s.commit_pos = i(C * 3);
    s.x = f(B * E), s.xn = f(B * E), s.dyn = f(B * 4 * E / d.conv_group);
    s.bq = f(B * qd), s.bk = f(B * kd), s.bv = f(B * kd), s.bqo = f(B * qd), s.tmp = f(B * E);
    s.att_cells = d.ring_cells();
    s.battn = f((int64_t) bk::gqa_decode_scratch_floats(s.att_cells, (int) B, d.n_head, d.hd));
    s.act = a((size_t) B * std::max(E, qd) * 2), s.act_h = a((size_t) B * d.ff * 2);
    s.gate = f(B * d.ff), s.up = f(B * d.ff);
    s.xq = a(bk::native_q8_1_bytes((int) E, (int) H));
    s.logits = f(H * head_rows), s.sel = f(D * d.rank), s.lp = f(D * bk::kLogprobStride);
    s.lp_scratch = f((int64_t) bk::row_logprobs_scratch_floats((int) H, (int) head_rows));
    s.pairs = f((int64_t) bk::candidate_path_pair_floats(d.block - 1, d.top_k));
    s.tok = i(B), s.bpos = i(B * 3), s.ids = i((int64_t) s.rows.segs * (d.block - 1)), s.conf = f((int64_t) s.rows.segs * (d.block - 1));
    if (slots > 1) {
        s.picked = a((size_t) std::max(C * (int64_t) d.readouts.size() * E * 2, B * E * 4));
        s.masks = i(H);
    }
    workspace(d, E, s.ws.partial_floats, s.ws.tickets_n);
    const size_t groups = (size_t) ((C + kGroup - 1) / kGroup);   // each group of a product's rows has its own part
    s.ws.partial_floats *= groups, s.ws.tickets_n *= groups;
    s.ws.partial = f((int64_t) s.ws.partial_floats), s.ws.tickets = i((int64_t) s.ws.tickets_n);
}

uint64_t scratch_bytes(const DflashGeometry& d, int64_t E, int64_t head_rows, int slots) {
    DflashScratch s;
    uint64_t bytes = 0;
    lay(s, d, E, head_rows, slots, [&](size_t n) {
        bytes += pad(n);
        return (void*) nullptr;
    });
    return bytes;
}

// the taps of a verify window's rows, then of a read's latest rows
uint64_t tap_bytes(const DflashGeometry& d, int64_t E, int64_t window_rows) {
    return (uint64_t) (window_rows + d.ring_cells()) * d.readouts.size() * E * sizeof(uint16_t);
}

df::Shape shape_of(const DflashGeometry& d, int64_t E) {
    df::Shape sh;
    sh.H = (int) E;
    sh.n_head = d.n_head, sh.n_kv = d.n_kv, sh.head_dim = d.hd;
    sh.conv_group = d.conv_group;
    sh.ld_dyn = 4 * E / d.conv_group;
    sh.window = d.window;
    sh.eps = d.eps;
    sh.rope = df::block_rope(d.hd, d.theta);
    sh.causal = true;
    return sh;
}

// The drafter's products on the window gemm (spec/dflash2_block.hpp's Ops), each matrix in the format the pack has it in;
// the glue between them fused (FusedGlue).
struct Ops {
    const DflashWeights& w;
    const DflashGeometry& d;
    const DflashScratch& b;
    cudaStream_t s;

    struct Out {
        const DflashMat& m;
        float* y;
    };
    // y = W a for matrices of one format and width, in one launch
    void run(const void* a, int rows, std::initializer_list<Out> outs) {
        wg::Call c;
        c.fmt = outs.begin()->m.fmt, c.K = outs.begin()->m.K, c.n = 0;
        for (const Out& o : outs) c.m[c.n++] = {o.m.w, o.m.rows, o.m.scale, o.y, o.m.rows};
        wg::gemm(c, a, rows, b.ws, s);
    }
    const DflashLayer& at(int l) const { return w.layers[(size_t) l]; }

    df::LayerVecs layer(int l) const { return at(l).vecs; }
    int ff() const { return d.ff; }
    const void* norm(df::Kind, int, const float* x, const float* nw, int R) {
        wg::norm_pack(x, nw, d.eps, b.shape.H, R, b.act, b.xn, s);
        return b.act;
    }
    // only the down projection asks: its input is the MLP's rows, bf16 already
    const void* act(df::Kind, int, const float*, int, int) { return b.act_h; }
    void* attn_act() { return b.act; }
    const void* conv_act(df::Kind, int, const float* x, const float* dyn, const float* base, int R, const bk::WindowSegs* segs) {
        bk::dyn_conv2_bf16(x, dyn, b.shape.ld_dyn, base, b.act, R, b.shape.H, d.conv_group, s, segs);
        return b.act;
    }
    void prod(df::Kind k, int l, const void* a, float* y, int R) {
        const DflashLayer& L = at(l);
        run(a, R, {{k == df::Kind::ConvA ? L.conv_a : k == df::Kind::ConvF ? L.conv_f : k == df::Kind::O ? L.o : L.down, y}});
    }
    void qkv(int l, const float*, const void* a, float* q, float* k, float* v, int R) {
        run(a, R, {{at(l).q, q}, {at(l).k, k}, {at(l).v, v}});
    }
    void kv(int l, const void* a, float* k, float* v, int n) { run(a, n, {{at(l).k, k}, {at(l).v, v}}); }
    void swiglu(int l, const float*, const void* a, float*, int R) {
        const DflashMat &g = at(l).gate, &u = at(l).up;
        if (g.fmt != wg::Format::Nvfp4) {   // the window gemm fuses the pair for NVFP4 alone
            run(a, R, {{g, b.gate}, {u, b.up}});
            bk::swiglu_bf16(b.gate, b.up, b.act_h, R, d.ff, d.ff, s);
            return;
        }
        wg::Call c;
        c.fmt = g.fmt, c.K = g.K, c.n = 2;
        c.m[0] = {g.w, g.rows, g.scale, nullptr, g.rows};
        c.m[1] = {u.w, u.rows, u.scale, nullptr, u.rows};
        c.epi = wg::Epilogue::SwiGLU;
        c.act_out = b.act_h;
        wg::gemm(c, a, R, b.ws, s);
    }
};

// Rows of several sessions side by side: a commit's piece (Seg = DflashCommit) or a pass of blocks (DflashDraft).
template <class Seg>
struct Side {
    int n = 0;
    int r0[bk::kWindowSegsMax + 1] = {};
    Seg seg[bk::kWindowSegsMax];

    int rows() const { return r0[n]; }
    void add(const Seg& x, int rows) {
        seg[n] = x;
        r0[n + 1] = r0[n] + rows;
        ++n;
    }
};
using Piece = Side<DflashCommit>;
using Pass = Side<DflashDraft>;

template <class Seg>
RowRuns runs_of(const Side<Seg>& p) {
    RowRuns runs;
    runs.at.n = p.n;
    std::copy(p.r0, p.r0 + p.n + 1, runs.at.row0);
    for (int k = 0; k < p.n; ++k) runs.pos0[k] = p.seg[k].pos;
    return runs;
}

// A piece's tap rows without the rows between the segments: the taps themselves where there are none.
const uint16_t* piece_taps(const DflashScratch& b, const Piece& p, const uint16_t* taps, int64_t ld, cudaStream_t s) {
    RowList at;
    bool dense = true;
    for (int k = 0; k < p.n; ++k)
        for (int r = p.r0[k]; r < p.r0[k + 1]; ++r) {
            at.row[r] = p.seg[k].row0 + r - p.r0[k];
            dense = dense && at.row[r] == at.row[0] + r;
        }
    if (dense) return taps + (int64_t) at.row[0] * ld;
    gather_rows(b.picked, taps, at, p.rows(), ld * 2, s);
    return static_cast<const uint16_t*>(b.picked);
}

// A piece's tap rows into their sessions' rings: spec/dflash2_block.hpp's context_layers, each layer's product once over
// every session's rows.
void commit_piece(Ops& ops, const Piece& p, const uint16_t* taps) {
    const DflashScratch& b = ops.b;
    const df::Shape& sh = b.shape;
    const int n = p.rows(), kd = sh.n_kv * sh.head_dim;
    taps = piece_taps(b, p, taps, (int64_t) ops.d.readouts.size() * sh.H, ops.s);
    const bk::PdlScope pdl(true, true);
    ops.run(taps, n, {{ops.w.fc, b.commit_projection}});
    wg::norm_pack(b.commit_projection, ops.w.hidden_norm, ops.d.eps, sh.H, n, b.commit_act, nullptr, ops.s);
    dflash_rows(b.commit_pos, nullptr, runs_of(p), 0, ops.s);
    for (int l = 0; l < ops.d.layers; ++l) {
        ops.kv(l, b.commit_act, b.commit_keys, b.commit_values, n);
        for (int k = 0; k < p.n; ++k) {
            const DflashCommit& c = p.seg[k];
            const int64_t r = p.r0[k];
            bk::attn_qk_prepare(nullptr, b.commit_keys + r * kd, b.commit_values + r * kd, nullptr, ops.layer(l).k_norm, sh.eps, sh.rope,
                                b.commit_pos + r * 3, c.rows, 0, sh.n_kv, nullptr, c.st->k[(size_t) l], c.st->v[(size_t) l], c.pos,
                                ops.s, sh.head_dim, false, ops.d.ring_cells());
        }
    }
}

// The segments' rows in pieces the scratch holds, a session's in order and once a piece: two of its runs could meet in a
// ring's cells.
template <class F>
void each_piece(const DflashCommit* c, int count, const DflashRows& room, F&& run) {
    Piece p;
    const auto flush = [&] {
        if (p.n > 0) run(p);
        p.n = 0;
    };
    for (int i = 0; i < count; ++i)
        for (int off = 0; off < c[i].rows;) {
            if (p.rows() == room.commit || p.n == room.segs) flush();
            const int n = std::min({kGroup, room.commit - p.rows(), c[i].rows - off});
            p.add({c[i].st, c[i].row0 + off, n, c[i].pos + off}, n);
            off += n;
            if (off < c[i].rows) flush();
        }
    flush();
}

// The blocks from on[at] on that fit a pass, `at` past them.
Pass next_pass(const std::vector<DflashDraft>& on, size_t& at, const DflashRows& room) {
    Pass p;
    for (; at < on.size() && p.n < room.segs && p.rows() + on[at].n + 1 <= room.block; ++at) p.add(on[at], on[at].n + 1);
    return p;
}

// A pass's blocks through the layers, each its anchor and a mask token a draft: the last layer's rows in the scratch's x.
void block_rows(Ops& ops, const DflashTarget& t, const Pass& p) {
    const DflashScratch& b = ops.b;
    RowRuns runs = runs_of(p);
    df::Seg segs[bk::kWindowSegsMax];
    for (int k = 0; k < p.n; ++k) {
        const DflashDraft& x = p.seg[k];
        runs.first[k] = x.anchor;
        segs[k] = {x.st->k.data(), x.st->v.data(), x.pos, x.n + 1, ops.d.ring_cells(), x.st->from, nullptr};
    }
    dflash_rows(b.bpos, b.tok, runs, ops.d.mask_id, ops.s);
    embed_rows(t.embedding, b.tok, p.rows(), b.shape.H, b.x, ops.s);
    df::Scratch<float> sc;
    sc.x = b.x, sc.xn = b.xn, sc.dyn = b.dyn, sc.bq = b.bq, sc.bk = b.bk, sc.bv = b.bv, sc.bqo = b.bqo;
    sc.battn = b.battn, sc.tmp = b.tmp, sc.bpos = b.bpos;
    const bk::PdlScope pdl(true, true);
    df::block_layers(ops, ops.d.layers, b.shape, sc, segs, p.n, p.r0, p.rows(), b.att_cells, ops.s);
}

// The blocks' rows after their anchors, side by side.
const float* mask_rows(const DflashScratch& b, const Pass& p, cudaStream_t s) {
    const int64_t E = b.shape.H;
    if (p.n == 1) return b.x + E;
    RowList at;
    int n = 0;
    for (int k = 0; k < p.n; ++k)
        for (int r = p.r0[k] + 1; r < p.r0[k + 1]; ++r) at.row[n++] = r;
    gather_rows(b.picked, b.x, at, n, E * 4, s);
    return static_cast<const float*>(b.picked);
}

// The normed rows xn[r0 .. r0 + n) scored by the model's head: each row's best candidates in the scratch's lp.
void score_rows(Ops& ops, const DflashTarget& t, int r0, int n) {
    const DflashScratch& b = ops.b;
    const int E = b.shape.H, rows = (int) t.head->rows;
    float* const lp = b.lp + (size_t) r0 * bk::kLogprobStride;
    {
        const bk::PdlScope pdl(true, true);
        bk::native_quantize_q8_1(b.xn + (size_t) r0 * E, b.xq, E, n, ops.s);
        bk::native_mxfp8_mmvq(t.head->w, b.xq, b.logits, E, rows, n, ops.s);
    }
    bk::row_logprobs(b.logits, n, rows, b.masks ? b.masks : b.tok + 1, ops.d.top_k, lp, b.lp_scratch, ops.s);
    // a subset head's candidates are its rows: the selector's codebooks are the tokens'
    if (t.head_map) map_candidates(lp, bk::kLogprobStride, n, ops.d.top_k, t.head_map, ops.s);
}

// The selector's walk of a pass's blocks through their rows' candidates into the scratch's ids and conf, blocks of as many
// drafts in one launch (they are next to each other: draft_batch).
void walk_rows(Ops& ops, const Pass& p) {
    const DflashScratch& b = ops.b;
    const DflashGeometry& d = ops.d;
    const int out = d.block - 1;
    if (p.n == 1) {
        bk::candidate_path(b.lp, bk::kLogprobStride, d.top_k, b.sel, ops.w.pred, ops.w.succ, d.rank, b.tok, p.seg[0].n, b.ids, b.conf,
                           bk::CandidateDraw{}, ops.s, nullptr, nullptr, b.pairs);
        return;
    }
    for (int k = 0, end; k < p.n; k = end) {
        const int n = p.seg[k].n;
        for (end = k + 1; end < p.n && p.seg[end].n == n;) ++end;
        const size_t row = (size_t) (p.r0[k] - k);   // the drafts before this block's: every row but the anchors'
        bk::candidate_path_slots(b.lp + row * bk::kLogprobStride, bk::kLogprobStride, d.top_k, b.sel + row * d.rank, ops.w.pred,
                                 ops.w.succ, d.rank, b.tok + p.r0[k], n, b.ids + (size_t) k * out, b.conf + (size_t) k * out, end - k,
                                 (int64_t) n * bk::kLogprobStride, (int64_t) n * d.rank, n + 1, out, ops.s);
    }
}

// A pass's drafts, once its rows are through the layers, and their copies to their sessions' places.
void draft_rows(Ops& ops, const DflashTarget& t, const Pass& p) {
    const DflashScratch& b = ops.b;
    const int E = b.shape.H, n = p.rows() - p.n;
    const float* const x = mask_rows(b, p, ops.s);
    {
        const bk::PdlScope pdl(true, true);
        wg::norm_pack(x, ops.w.norm, ops.d.eps, E, n, b.act, b.xn, ops.s);
        ops.run(b.act, n, {{ops.w.sel_h, b.sel}});
    }
    for (int r = 0; r < n; r += b.rows.head) score_rows(ops, t, r, std::min(b.rows.head, n - r));
    walk_rows(ops, p);
    const size_t out = (size_t) ops.d.block - 1;
    for (int k = 0; k < p.n; ++k) {
        const size_t to = (size_t) p.seg[k].st->slot * out, from = (size_t) k * out, bytes = (size_t) p.seg[k].n * 4;
        cudaMemcpyAsync(b.ids_h + to, b.ids + from, bytes, cudaMemcpyDeviceToHost, ops.s);
        cudaMemcpyAsync(b.conf_h + to, b.conf + from, bytes, cudaMemcpyDeviceToHost, ops.s);
    }
}

// Runs `launches`; false with `err` when a kernel refused its arguments or a launch failed.
template <class F>
bool queued(F&& launches, std::string& err) {
    try {
        launches();
    } catch (const std::exception& e) {
        err = std::string("dflash2: ") + e.what();
        return false;
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        err = std::string("dflash2: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace

Dflash::Dflash() = default;
Dflash::~Dflash() {
    for (void* p : bufs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
}

uint64_t Dflash::work_bytes(const DflashGeometry& d, const Geometry& g, int head_rows, int window_rows, int slots) {
    return core::cuda_malloc_bytes(scratch_bytes(d, g.n_embd, head_rows, slots)) +
           core::cuda_malloc_bytes(tap_bytes(d, g.n_embd, window_rows)) + core::cuda_malloc_bytes((uint64_t) slots * d.ring_bytes());
}

bool Dflash::init(const DflashTarget& target, const Geometry& g, int window_rows, int slots, std::string& err) {
    t_ = target;
    slots_ = slots;
    s_ = std::make_unique<DflashScratch>();
    DflashScratch& s = *s_;
    const int64_t E = g.n_embd, rows = target.head->rows;
    const size_t places = (size_t) slots * drafts();
    bool ok = true;
    uint8_t* at = static_cast<uint8_t*>(core::device_take(bufs_, scratch_bytes(d_, E, rows, slots), ok));
    window_taps_ = static_cast<uint16_t*>(core::device_take(bufs_, tap_bytes(d_, E, window_rows), ok));
    rings_ = static_cast<uint8_t*>(core::device_take(bufs_, (size_t) slots * d_.ring_bytes(), ok));
    void* host = nullptr;
    if (!ok || cudaMallocHost(&host, 2 * places * 4) != cudaSuccess) {
        err = "dflash2: out of memory for the drafter's scratch and rings";
        return false;
    }
    pinned_.push_back(host);
    lay(s, d_, E, rows, slots, [&](size_t n) {
        void* const p = at;
        at += pad(n);
        return p;
    });
    s.ids_h = static_cast<int32_t*>(host);
    s.conf_h = static_cast<float*>(host) + places;
    s.shape = shape_of(d_, E);
    prompt_taps_ = window_taps_ + (int64_t) window_rows * tap_ld();
    // a product leaves its tickets at 0: they start there
    const std::vector<int32_t> masks((size_t) s.rows.head, d_.mask_id);
    if (cudaMemset(s.ws.tickets, 0, s.ws.tickets_n * sizeof(int32_t)) != cudaSuccess ||
        (s.masks && cudaMemcpy(s.masks, masks.data(), masks.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)) {
        err = "dflash2: the drafter's scratch could not be cleared";
        return false;
    }
    return true;
}

bool Dflash::open(DflashState& st, std::string& err) {
    bool ok = true;
    uint8_t* const own = opened_ < slots_ ? rings_ + (size_t) opened_ * d_.ring_bytes()
                                          : static_cast<uint8_t*>(core::device_take(bufs_, d_.ring_bytes(), ok));
    // a cell no row has written yet may sit in a chunk an attention reads: it is masked, and must hold numbers
    if (!ok || cudaMemset(own, 0, d_.ring_bytes()) != cudaSuccess) {
        err = "dflash2: out of memory for a session's rings";
        return false;
    }
    st.slot = opened_++ % slots_;
    uint16_t* const at = reinterpret_cast<uint16_t*>(own);
    const size_t ring = (size_t) d_.ring_cells() * d_.n_kv * d_.hd;
    st.k.assign((size_t) d_.layers, nullptr);
    st.v.assign((size_t) d_.layers, nullptr);
    for (int l = 0; l < d_.layers; ++l) {
        st.k[(size_t) l] = at + (size_t) (2 * l) * ring;
        st.v[(size_t) l] = at + (size_t) (2 * l + 1) * ring;
    }
    st.reset(0);
    return true;
}

bool Dflash::commit(DflashState& st, const uint16_t* taps, int rows, int64_t pos, cudaStream_t s, std::string& err) {
    const DflashCommit one{&st, 0, rows, pos};
    return commit_batch(&one, 1, taps, s, err);
}

bool Dflash::commit_batch(const DflashCommit* c, int count, const uint16_t* taps, cudaStream_t s, std::string& err) {
    Ops ops{w_, d_, *s_, s};
    const bool ok = queued([&] { each_piece(c, count, s_->rows, [&](const Piece& p) { commit_piece(ops, p, taps); }); }, err);
    for (int i = 0; i < count; ++i) {
        if (c[i].rows <= 0) continue;
        DflashState& st = *c[i].st;
        const int64_t pos = c[i].pos, end = pos + c[i].rows;
        // a gap, or a step back below what the rings hold: nothing before pos is theirs; a row at p took the cell of p - cells
        if (pos > st.end || pos < st.from) st.from = pos;
        st.from = std::max(st.from, end - d_.ring_cells());
        st.end = end;
    }
    return ok;
}

bool Dflash::draft(DflashState& st, int32_t anchor, int64_t pos, int n, cudaStream_t s, std::string& err) {
    const DflashDraft one{&st, anchor, pos, n};
    return draft_batch(&one, 1, s, err);
}

bool Dflash::draft_batch(const DflashDraft* d, int count, cudaStream_t s, std::string& err) {
    // The block is causal (its attention, its convolutions' second tap), so the rows after the last draft asked for change
    // none before them: they are not run.
    std::vector<DflashDraft> on;
    for (int i = 0; i < count; ++i) {
        DflashDraft x = d[i];
        x.st->pending = 0;
        x.n = std::min(x.n, drafts());
        if (x.n >= 1 && x.pos == x.st->end && x.st->from < x.pos) on.push_back(x);   // no block without the row before it in the rings
    }
    // blocks of as many drafts next to each other: the selector walks them in one launch
    std::stable_sort(on.begin(), on.end(), [](const DflashDraft& a, const DflashDraft& b) { return a.n > b.n; });
    Ops ops{w_, d_, *s_, s};
    const bool ok = queued(
        [&] {
            for (size_t at = 0; at < on.size();) {
                const Pass p = next_pass(on, at, s_->rows);
                block_rows(ops, t_, p);
                draft_rows(ops, t_, p);
            }
        },
        err);
    for (const DflashDraft& x : on) {
        x.st->from = std::max(x.st->from, x.pos + x.n + 1 - d_.ring_cells());   // the block's own keys took the cells a turn below them
        if (ok) x.st->pending = x.n;
    }
    return ok;
}

void Dflash::take(DflashState& st, int32_t* ids, float* conf, int max_n, int& n) {
    n = std::min(st.pending, max_n);
    const size_t at = (size_t) st.slot * drafts();
    std::copy_n(s_->ids_h + at, n, ids);
    std::copy_n(s_->conf_h + at, n, conf);
    st.pending = 0;
}

}  // namespace basalt::models::mistral5
