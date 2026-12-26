// src/models/dory2/forward.cpp - the forward pass: embed, input layers, the loops, the output layers and the head.
#include "models/dory2/forward.hpp"

#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "models/dory2/kernels/expand.hpp"
#include "models/dory2/kernels/gdp.hpp"
#include "models/dory2/kernels/kv_put.hpp"
#include "models/dory2/kernels/loop_ops.hpp"

#include "basalt/core/graph.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/pdl.hpp"

#include <algorithm>
#include <cstring>
#include <functional>
#include <optional>
#include <vector>

namespace basalt::models::dory2 {
namespace bk = basalt::kernels;
namespace {

constexpr uint64_t kAlign = 256;
constexpr int kFoldPromptRows = 64;   ///< gqa_fold_attn: from this many rows the prompt kernel
constexpr int kGgmlBf16Type = 30;   ///< the ggml type of BF16 rows (iq_embed_rows)

uint64_t up(uint64_t x) { return (x + kAlign - 1) / kAlign * kAlign; }

/// The arena: byte offsets of every buffer. scratch_bytes, allocate and run all take their sizes from here.
struct Carve {
    uint64_t tok = 0, ones = 0, h = 0, state = 0, loop_in = 0, x = 0, y = 0, lg = 0, d = 0, u = 0, mix = 0, scr = 0;
    uint64_t act = 0, part = 0, tick = 0, tick_bytes = 0;   ///< window GEMM: packed rows, split-K sums, tickets
    uint64_t part_floats = 0, tickets_n = 0;
    uint64_t keep = 0;   ///< window keep: per GDP instance of the default loops, keep_rows of [channels], of [m*hv] and of [hv] floats
    uint64_t total = 0;
};

/// The largest workspace of the products the geometry implies, in either format (the size must not depend on a pack).
void workspace_max(const Geometry& g, size_t& partial, size_t& tickets) {
    namespace wg = bk::wgemm;
    const GdpShape s = gdp_shape(g);
    const int64_t D = g.n_embd, vd = s.value_dim(), m = s.m, hv = s.hv, kd = s.key_dim();
    const int64_t qd = (int64_t) g.n_head * g.head_dim, kvd = (int64_t) g.n_kv_head * g.head_dim;
    const int64_t ff = g.n_ff, rank = g.adapter_rank;
    // (K, rows) of: GDP z v k q b a out; attention q k v out; MLP up down; adapters down up; state update; head
    const int64_t shapes[][2] = {{D, vd},  {D, m * vd}, {D, m * kd}, {D, kd},   {D, m * hv}, {D, hv},
                                 {vd, D},  {D, qd},     {D, kvd},    {D, kvd}, {qd, D},     {D, ff},
                                 {ff, D},  {D, rank},   {rank, D},   {D, D},   {D, g.n_vocab}};
    partial = tickets = 0;
    const auto need = [&](std::initializer_list<const int64_t*> mats) {   // one call of these (K, rows)
        for (const wg::Format f : {wg::Format::Nvfp4, wg::Format::Bf16, wg::Format::Mxfp8}) {
            wg::Call c;
            c.fmt = f;
            c.n = 0;
            for (const int64_t* sh : mats) {
                c.K = sh[0];
                c.m[c.n++].rows = sh[1];
            }
            size_t pf = 0, tn = 0;
            wg::workspace_need(c, pf, tn);
            partial = std::max(partial, pf);
            tickets = std::max(tickets, tn);
        }
    };
    for (const auto& sh : shapes) need({sh});
    // Pass::gemv_many: any two or three of the GDP's six products (0 to 5), or of q, k, v (7 to 9)
    for (const auto& [lo, hi] : {std::pair{0, 6}, std::pair{7, 10}})
        for (int i = lo; i < hi; ++i)
            for (int j = i + 1; j < hi; ++j) {
                need({shapes[i], shapes[j]});
                for (int k = j + 1; k < hi; ++k) need({shapes[i], shapes[j], shapes[k]});
            }
}

Carve carve(const Geometry& g, int rows, int64_t context, int keep_rows) {
    const GdpShape s = gdp_shape(g);
    const uint64_t R = (uint64_t) rows, D = (uint64_t) g.n_embd;
    const uint64_t vd = (uint64_t) s.value_dim(), ch = (uint64_t) s.channels();
    const uint64_t m = (uint64_t) s.m, hv = (uint64_t) s.hv;
    const uint64_t gdp_row = vd + m * hv + hv + 2 * ch + vd;   // z, b, a, mixed, fronts, o
    const uint64_t qd = (uint64_t) g.n_head * (uint64_t) g.head_dim;
    const uint64_t kvd = (uint64_t) g.n_kv_head * (uint64_t) g.head_dim;
    const uint64_t attn_row = 2 * qd + 2 * kvd;                 // q, k, v, attention out
    const uint64_t mlp_row = (uint64_t) g.n_ff;                 // hidden
    const uint64_t mix_row = std::max({gdp_row, attn_row, mlp_row});

    Carve c;
    uint64_t at = 0;
    auto take = [&at](uint64_t bytes) {
        const uint64_t o = at;
        at = up(at + bytes);
        return o;
    };
    c.tok = take(R * 4);
    c.ones = take(D * 4);
    c.h = take(R * D * 4);
    c.state = take(R * D * 4);
    c.loop_in = take(R * D * 4);
    c.x = take(R * D * 4);
    c.y = take(R * D * 4);
    c.lg = take(R * D * 4);
    c.d = take(R * (uint64_t) g.adapter_rank * 4);
    c.u = take(R * D * 4);
    c.mix = take(R * mix_row * 4);
    c.scr = take((uint64_t) bk::gqa_decode_scratch_floats(context, rows, g.n_head, g.head_dim) * 4);
    const uint64_t groups = (R + bk::wgemm::kRows - 1) / bk::wgemm::kRows;
    const uint64_t Kmax = std::max({D, vd, qd, (uint64_t) g.n_ff, (uint64_t) g.adapter_rank});
    size_t pf = 0, tn = 0;
    workspace_max(g, pf, tn);
    c.part_floats = groups * pf;
    c.tickets_n = groups * tn;
    c.act = take(groups * bk::wgemm::act_bytes((int64_t) Kmax));
    c.part = take(c.part_floats * sizeof(float));
    c.tick = take(c.tickets_n * sizeof(int32_t));
    c.tick_bytes = c.tickets_n * sizeof(int32_t);
    const uint64_t gdp_inst = (uint64_t) state_size(g, g.default_loops).gdp;
    c.keep = take(gdp_inst * (uint64_t) keep_rows * (ch + m * hv + hv) * sizeof(float));
    c.total = at;
    return c;
}

int count_kind(const Geometry& g, int a, int b, Kind kind) {
    int n = 0;
    for (int i = a; i < b; ++i) n += g.kinds[(size_t) i] == kind;
    return n;
}

/// The state index of layer l's instance at loop k (0-based; unused outside the recurrent block). Mirrors the order of
/// instances(): input layers, the recurrent layers of each loop, the output layers.
int state_index(const Geometry& g, int loops, int l, int k) {
    const Kind kind = g.kinds[(size_t) l];
    const int rec = g.n_in, out = g.n_in + g.n_rec;
    if (l < rec) return count_kind(g, 0, l, kind);
    if (l < out)
        return count_kind(g, 0, rec, kind) + k * count_kind(g, rec, out, kind) + count_kind(g, rec, l, kind);
    return count_kind(g, 0, rec, kind) + loops * count_kind(g, rec, out, kind) + count_kind(g, out, l, kind);
}

/// The per-instance cache blocks of one layer's instance.
struct Slot {
    float* gdp = nullptr;
    uint16_t *k = nullptr, *v = nullptr;
    int64_t at = 0;   ///< the instance's offset in its cache block: floats of gdp, or cells' halves of k and v
    int64_t log_at = 0;   ///< a GDP instance's offset in Cache::log
    float *km = nullptr, *kb = nullptr, *ka = nullptr;   ///< a window's keep sections of a GDP instance
};

/// One pass over the rows: the arena's pointers and the kernels' calls. Every step names itself in err on failure.
struct Pass {
    const Geometry& g;
    const Weights& w;
    cudaStream_t st;
    std::string& err;
    int rows = 0;         ///< rows this pass
    int R = 0;            ///< rows the arena holds: the mixer's sections are laid out for R
    int64_t ctx = 0;      ///< the cache's cells
    int64_t pos = 0;      ///< the first position of this pass
    bool window = false;  ///< a decode window: GDP products go to the keep sections, the state is left alone
    const Lane* lanes = nullptr;         ///< a batch pass: the chats' rows (null: one chat's)
    int n_lanes = 0;
    int live_chunks = 0;                 ///< the lanes' cells end before this many chunks (Forward::batch_chunks)
    const int32_t* lane_pos = nullptr;   ///< each lane's first position, on the device
    const int32_t* lane_pending = nullptr;   ///< each lane's Cache::pending before the pass, on the device; null: no pass over logs
    LoopShape ls;
    GdpShape gs;
    float *y = nullptr, *d = nullptr, *u = nullptr, *lg = nullptr, *ones = nullptr;
    float *z = nullptr, *b = nullptr, *a = nullptr, *mixed = nullptr, *fronts = nullptr, *o = nullptr;
    float *q = nullptr, *kf = nullptr, *vf = nullptr, *ao = nullptr, *hidden = nullptr, *scr = nullptr;
    const float* in = nullptr;   ///< the current input: fp32 rows, stride in_ld, K values each (for the bf16 fallback)
    int64_t in_ld = 0, in_k = 0;
    void* act = nullptr;         ///< the window GEMM's packed rows of the current input
    bk::wgemm::Workspace ws;
    /// Runs the attention of one instance in place of the pass (the decode's graph split); null: in place.
    std::function<bool(const Slot&)> split;

    Pass(const Geometry& geo, const Weights& weights, cudaStream_t s, std::string& e)
        : g(geo), w(weights), st(s), err(e), ls(loop_shape(geo)), gs(gdp_shape(geo)) {}

    bool check(const char* step) {
        const cudaError_t e = cudaGetLastError();
        if (e == cudaSuccess) return true;
        err = std::string(step) + ": " + cudaGetErrorString(e);
        return false;
    }
    bool done(bool ok, const char* step) {
        if (!ok) {
            err = std::string(step) + ": refused by the kernel";
            return false;
        }
        return check(step);
    }
    /// Makes x (rows of K values, stride ldx) the input of the products that follow; the packed rows are already in act.
    void bind(const float* x, int64_t ldx, int64_t K) {
        in = x;
        in_ld = ldx;
        in_k = K;
    }
    /// bind, and pack x into act.
    bool input(const float* x, int64_t ldx, int64_t K, const char* step) {
        bind(x, ldx, K);
        bk::wgemm::pack(x, ldx, K, rows, act, (void*) st);
        return check(step);
    }
    /// out = the matrix times the current input, one row per pass row.
    bool gemv(const Matrix& wt, float* out, int64_t ldy, int64_t n_out, const char* step) {
        if (!wt) {
            err = std::string(step) + ": weight missing";
            return false;
        }
        const int64_t K = in_k;
        if (wt.type == kTypeNvfp4Planes || wt.type == kTypeMxfp8Planes ||
            (wt.type == kTypeBf16 && K % bk::wgemm::k_chunk(bk::wgemm::Format::Bf16) == 0)) {
            bk::wgemm::Call c;
            c.fmt = wt.type == kTypeBf16 ? bk::wgemm::Format::Bf16
                    : wt.type == kTypeMxfp8Planes ? bk::wgemm::Format::Mxfp8
                                                  : bk::wgemm::Format::Nvfp4;
            c.K = K;
            c.n = 1;
            c.m[0] = {static_cast<const uint8_t*>(wt.w), n_out, wt.scale_dev, out, ldy};
            bk::wgemm::gemm(c, act, rows, ws, (void*) st);
            return check(step);
        }
        if (wt.type != kTypeBf16) {
            err = std::string(step) + ": matrix not converted";
            return false;
        }
        bk::bf16_gemv_fp32_mmvf_multi(in, in_ld, static_cast<const uint16_t*>(wt.w), out, ldy, K, n_out, rows, (void*) st);
        if (!check(step)) return false;
        if (wt.scale_dev) return done(scale_rows(out, ldy, n_out, rows, wt.scale_dev, st), step);
        return true;
    }

    struct Product {
        const Matrix& w;
        float* out;
        int64_t ldy, n_out;
        const char* step;
    };
    /// The products of one input: those of a format go out in calls of up to three matrices (fewer launches).
    /// workspace_max knows the sets.
    bool gemv_many(std::initializer_list<Product> ps) {
        namespace wg = bk::wgemm;
        for (const Product& p : ps)
            if (!p.w || (p.w.type != kTypeNvfp4Planes && p.w.type != kTypeMxfp8Planes && p.w.type != kTypeBf16))
                return gemv(p.w, p.out, p.ldy, p.n_out, p.step);   // missing or not converted: its error
        for (const auto& [type, fmt] : {std::pair{kTypeNvfp4Planes, wg::Format::Nvfp4}, std::pair{kTypeMxfp8Planes, wg::Format::Mxfp8},
                                        std::pair{kTypeBf16, wg::Format::Bf16}}) {
            const bool packed = type != kTypeBf16 || in_k % wg::k_chunk(wg::Format::Bf16) == 0;
            wg::Call c;
            c.fmt = fmt;
            c.K = in_k;
            c.n = 0;
            const auto flush = [&] {
                if (c.n > 0) wg::gemm(c, act, rows, ws, (void*) st);
                c.n = 0;
                return check("products");
            };
            for (const Product& p : ps) {
                if (p.w.type != type) continue;
                if (!packed) {
                    if (!gemv(p.w, p.out, p.ldy, p.n_out, p.step)) return false;
                    continue;
                }
                c.m[c.n++] = {static_cast<const uint8_t*>(p.w.w), p.n_out, p.w.scale_dev, p.out, p.ldy};
                if (c.n == wg::kMaxMatrices && !flush()) return false;
            }
            if (!flush()) return false;
        }
        return true;
    }

    /// One sublayer on x in place. row: the loop's conditioning (null for unconditioned), j the conditioned index.
    bool sublayer(const LayerWeights& L, Kind kind, float* x, int j, const float* row, const Slot& s) {
        const int D = g.n_embd, rank = g.adapter_rank;
        if (!L.norm) {
            err = "sublayer: norm weight missing";
            return false;
        }
        if (row) {
            bk::rms_norm_rows(x, L.norm, rows, D, g.eps, y, (void*) st);
            if (!check("rms_norm")) return false;
            // the conditioning kernels write the packed rows of their output into act
            cond_affine(y, row + ls.scale_off(j), row + ls.shift_off(j), rows, D, st, (uint16_t*) act);
            if (!check("cond_affine")) return false;
            bind(y, D, D);
            if (!gemv(L.adapter_down, d, rank, rank, "adapter down")) return false;
            mul_rows(d, row + ls.agate_off(j), rows, rank, st, (uint16_t*) act);
            if (!check("adapter gate")) return false;
            bind(d, rank, rank);
            if (!gemv(L.adapter_up, u, D, D, "adapter up")) return false;
            add_rows(y, u, y, rows, D, st, (uint16_t*) act);
            if (!check("adapter add")) return false;
        } else {
            bk::wgemm::norm_pack(x, L.norm, g.eps, D, rows, act, y, (void*) st);
            if (!check("norm_pack")) return false;
        }
        if (!mixer(L, kind, s)) return false;
        gated_add(x, y, row ? row + ls.gate_off(j) : nullptr, rows, D, st);
        return check("gated_add");
    }

    /// The attention of one instance: the new rows' k and v into the cache at pos, then the window over it into ao.
    bool attention(const Slot& s) {
        const int64_t kvd = (int64_t) g.n_kv_head * g.head_dim;
        bk::f32_to_f16_bulk(kf, s.k + pos * kvd, (int64_t) rows * kvd, (void*) st);
        if (!check("attn k fp16")) return false;
        bk::f32_to_f16_bulk(vf, s.v + pos * kvd, (int64_t) rows * kvd, (void*) st);
        if (!check("attn v fp16")) return false;
        if (g.head_dim == 128) {
            bk::gqa_fold_attn(q, g.n_head, g.n_kv_head, g.head_dim, (const uint16_t*) s.k, (const uint16_t*) s.v, pos, rows,
                              ctx, scr, ao, (void*) st, kFoldPromptRows);
            return check("attention");
        }
        // other head widths: the general window kernel, by the same merge rule
        bk::GqaWindowSeg seg;
        seg.k_cache = s.k;
        seg.v_cache = s.v;
        seg.pos0 = pos;
        seg.T = rows;
        seg.hi = pos + rows;
        seg.window = ctx;
        seg.cap = ctx;
        seg.causal = true;
        bk::gqa_window_attn_segs(q, g.n_head, g.n_kv_head, g.head_dim, &seg, 1, scr, ctx, ao, (void*) st, false, nullptr, true);
        return check("attention");
    }

    /// attention for a batch pass: each lane's rows into and over its own cache.
    bool attention_lanes(const Slot& s) {
        const int kvd = g.n_kv_head * g.head_dim;
        KvLanes kl;
        bk::GqaWindowSeg seg[kBatchRows];
        kl.n = n_lanes;
        for (int l = 0; l < n_lanes; ++l) {
            const Lane& n = lanes[l];
            kl.first[l] = n.first;
            kl.rows[l] = n.rows;
            kl.k[l] = n.c->k + s.at;
            kl.v[l] = n.c->v + s.at;
            seg[l].k_cache = kl.k[l];
            seg[l].v_cache = kl.v[l];
            seg[l].pos0 = n.pos;
            seg[l].T = n.rows;
            seg[l].hi = n.pos + n.rows;
            seg[l].window = ctx;
            seg[l].cap = ctx;
            seg[l].causal = true;
            seg[l].pos_dev = lane_pos + l;
        }
        kv_put_lanes(kf, vf, kvd, kl, lane_pos, st);
        if (!check("attn k v fp16")) return false;
        bk::gqa_window_attn_segs(q, g.n_head, g.n_kv_head, g.head_dim, seg, n_lanes, scr, ctx, ao, (void*) st, false,
                                 nullptr, true, live_chunks);
        return check("attention");
    }

    /// gdp_front and gdp_scan of a batch pass; a lane of one row stores its state.
    bool gdp_lanes(const LayerWeights& L, const Slot& s, const float* mx, const float* bb, const float* aa) {
        GdpLanes gl;
        gl.n = n_lanes;
        for (int l = 0; l < n_lanes; ++l) {
            gl.first[l] = lanes[l].first;
            gl.rows[l] = lanes[l].rows;
            gl.state[l] = lanes[l].c->gdp + s.at;
            if (lane_pending) gl.log[l] = lanes[l].c->log + s.log_at;
            if (lanes[l].rows == 1) gl.store |= 1ull << l;
        }
        const int64_t hist = gs.state_floats();
        if (!done(gdp_front_lanes(mx, L.conv, hist, gl, fronts, gs, st), "gdp_front")) return false;
        if (lane_pending) return done(gdp_scan_defer(gl, lane_pending, fronts, bb, aa, L.a_log, L.dt, o, gs, st), "gdp_scan");
        return done(gdp_scan_lanes(gl, fronts, bb, aa, L.a_log, L.dt, o, gs, st), "gdp_scan");
    }

    /// The mixer of one layer over y (rows of D), its result left in y.
    bool mixer(const LayerWeights& L, Kind kind, const Slot& s) {
        const int D = g.n_embd;
        const int64_t vd = gs.value_dim(), ch = gs.channels(), kd = gs.key_dim();
        const int64_t m = gs.m, hv = gs.hv;
        const int64_t qd = (int64_t) g.n_head * g.head_dim, kvd = (int64_t) g.n_kv_head * g.head_dim;
        const int64_t ff = g.n_ff;
        if (kind == Kind::Gdp) {
            if (!s.gdp) {
                err = "gdp: state missing";
                return false;
            }
            bind(y, D, D);
            // a window's products go straight to their keep sections; its front and scan leave the state alone
            float* mx = window ? s.km : mixed;
            float* bb = window ? s.kb : b;
            float* aa = window ? s.ka : a;
            if (!gemv_many({{L.z, z, vd, vd, "gdp z"},
                            {L.v, mx, ch, m * vd, "gdp v"},
                            {L.k, mx + m * vd, ch, m * kd, "gdp k"},
                            {L.q, mx + m * vd + m * kd, ch, kd, "gdp q"},
                            {L.b, bb, m * hv, m * hv, "gdp b"},
                            {L.a, aa, hv, hv, "gdp a"}}))
                return false;
            if (lanes) {
                if (!gdp_lanes(L, s, mx, bb, aa)) return false;
            } else {
                float* hist = s.gdp + gs.state_floats();
                if (!done(gdp_front(mx, L.conv, hist, fronts, rows, gs, st, !window), "gdp_front")) return false;
                if (!done(gdp_scan(s.gdp, fronts, bb, aa, L.a_log, L.dt, o, rows, gs, st, !window), "gdp_scan")) return false;
            }
            if (!done(gdp_close(o, z, L.gdp_norm, o, rows, g.eps, gs, st, (uint16_t*) act), "gdp_close")) return false;
            bind(o, vd, vd);
            return gemv(L.out, y, D, D, "gdp out");
        }
        if (kind == Kind::Attention) {
            if (!s.k || !s.v) {
                err = "attention: cache missing";
                return false;
            }
            bind(y, D, D);
            if (!gemv_many({{L.q, q, qd, qd, "attn q"}, {L.k, kf, kvd, kvd, "attn k"}, {L.v, vf, kvd, kvd, "attn v"}})) return false;
            if (!(split ? split(s) : lanes ? attention_lanes(s) : attention(s))) return false;
            if (!input(ao, qd, qd, "attn out input")) return false;
            return gemv(L.out, y, D, D, "attn out");
        }
        // MLP: down(relu(up(y))^2)
        bind(y, D, D);
        if (!gemv(L.up, hidden, ff, ff, "mlp up")) return false;
        relu_squared(hidden, rows, (int) ff, st, (uint16_t*) act);
        if (!check("relu_squared")) return false;
        bind(hidden, ff, ff);
        return gemv(L.down, y, D, D, "mlp down");
    }
};

}  // namespace

/// The captured one-row decode of one key. graphs[i] runs up to attention instance att[i]; the last one runs to the
/// head, so graphs.size() == att.size() + 1. stage: 0 nothing yet, 1 the first pass ran direct, 2 graphs recorded.
struct DecodeGraphs {
    int loops = 0, run = 0, cond = 0;
    float* logits = nullptr;
    float* gdp = nullptr;
    uint16_t *k = nullptr, *v = nullptr;
    cudaStream_t stream = nullptr;
    int stage = 0;
    std::vector<Slot> att;
    std::vector<basalt::core::CapturedGraph> graphs;
};

Forward::~Forward() {
    for (DecodeGraphs* d : decode_) delete d;
    if (arena_) cudaFree(arena_);
    if (tok_h_) cudaFreeHost(tok_h_);
    for (cudaEvent_t e : tok_ev_)
        if (e) cudaEventDestroy(e);
}

bool Forward::stage(const int32_t* tokens, int rows, int32_t* tok, cudaStream_t stream, std::string& err) {
    const int slot = (int) (stage_n_++ % kStage);
    basalt::core::window_sync::host_sync(tok_ev_[slot]);
    int32_t* h = tok_h_ + (size_t) slot * kMaxRows;
    std::memcpy(h, tokens, (size_t) rows * sizeof(int32_t));
    if (cudaMemcpyAsync(tok, h, (size_t) rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaEventRecord(tok_ev_[slot], stream) != cudaSuccess) {
        err = "run: uploading the token ids";
        return false;
    }
    return true;
}

uint64_t Forward::scratch_bytes(const Geometry& g, int rows, int64_t context, int keep_rows) {
    return carve(g, rows, context, keep_rows).total;
}

void Forward::set_capture(bool on) {
    capture_ = on;
    if (on) return;
    for (DecodeGraphs* d : decode_) delete d;   // the graphs of every cache go with it
    decode_.clear();
}

bool Forward::allocate(int rows, int64_t context, std::string& err, int keep_rows) {
    if (rows < 1 || rows > kMaxRows || context < 1) {
        err = "allocate: rows must be 1.." + std::to_string(kMaxRows) + " and the context positive";
        return false;
    }
    for (DecodeGraphs* d : decode_) delete d;
    decode_.clear();
    win_rows_ = 0;
    pend_.clear();
    if (arena_) {
        cudaFree(arena_);
        arena_ = nullptr;
        rows_ = 0;
    }
    if (!tok_h_) {
        cudaError_t t = cudaMallocHost((void**) &tok_h_, sizeof(int32_t) * kStage * kMaxRows);
        for (int i = 0; t == cudaSuccess && i < kStage; ++i) t = cudaEventCreateWithFlags(&tok_ev_[i], cudaEventDisableTiming);
        if (t != cudaSuccess) {
            err = std::string("allocate: the token staging: ") + cudaGetErrorString(t);
            return false;
        }
    }
    const Carve c = carve(g_, rows, context, keep_rows);
    cudaError_t e = cudaMalloc(&arena_, c.total);
    if (e != cudaSuccess) {
        arena_ = nullptr;
        err = "allocate: cudaMalloc of " + std::to_string(c.total) + " bytes: " + cudaGetErrorString(e);
        return false;
    }
    // The constant ones vector: cond_affine with it adds a bias. The tickets start at 0 and return to it after each product.
    const std::vector<float> ones((size_t) g_.n_embd, 1.0f);
    e = cudaMemcpy((char*) arena_ + c.ones, ones.data(), ones.size() * sizeof(float), cudaMemcpyHostToDevice);
    if (e == cudaSuccess && c.tick_bytes) e = cudaMemset((char*) arena_ + c.tick, 0, c.tick_bytes);
    if (e != cudaSuccess) {
        cudaFree(arena_);
        arena_ = nullptr;
        err = std::string("allocate: uploading the ones vector or zeroing the tickets: ") + cudaGetErrorString(e);
        return false;
    }
    rows_ = rows;
    keep_rows_ = keep_rows;
    context_ = context;
    return true;
}

bool Forward::run(Cache& c, const int32_t* tokens, int rows, int64_t pos, float* logits, bool all_logits,
                  cudaStream_t stream, std::string& err) {
    win_rows_ = 0;
    pend_.clear();
    return forward(c, tokens, rows, pos, logits, all_logits, false, stream, err);
}

bool Forward::window(Cache& c, const int32_t* tokens, int rows, int64_t pos, float* logits, cudaStream_t stream,
                     std::string& err) {
    if (rows < 1 || rows > kWindowRows || !logits) {
        err = "window: " + std::to_string(rows) + " rows, 1.." + std::to_string(kWindowRows) + ", and the logits";
        return false;
    }
    win_rows_ = 0;
    pend_.clear();
    if (!forward(c, tokens, rows, pos, logits, true, true, stream, err)) return false;
    win_rows_ = rows;
    win_gdp_ = c.gdp;
    win_loops_ = c.loops;
    return true;
}

// Whether a pass over these lanes logs its GDP updates: one row each, and every cache has a log.
static bool deferred(const Lane* lanes, int n) {
    return n >= kDeferLanes && std::all_of(lanes, lanes + n, [](const Lane& a) { return a.rows == 1 && a.c->log; });
}

bool Forward::flush(Cache& c, cudaStream_t stream, std::string& err) {
    if (!c.pending) return true;
    const GdpShape gs = gdp_shape(g_);
    const StateSize ss = state_size(g_, c.loops);
    for (int at = 0; at < ss.gdp; at += kGdpLanes) {   // the instances as lanes
        GdpLanes gl;
        gl.n = std::min(kGdpLanes, ss.gdp - at);
        for (int i = 0; i < gl.n; ++i) {
            gl.state[i] = c.gdp + (int64_t) (at + i) * (int64_t) ss.gdp_floats;
            gl.log[i] = c.log + (at + i) * gs.log_floats();
        }
        if (!gdp_flush(gl, gs, stream) || cudaPeekAtLastError() != cudaSuccess) {
            err = std::string("gdp_flush: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    c.pending = false;
    return true;
}

bool Forward::batch_stage(const Lane* lanes, int n, const int32_t* tokens, cudaStream_t stream, std::string& err) {
    if (!arena_ || rows_ < kMaxRows || keep_rows_ < kBatchRows) {
        err = "batch: allocate for batch passes first";
        return false;
    }
    if (n < 1 || n > kBatchRows || !tokens) {
        err = "batch: " + std::to_string(n) + " lanes, 1.." + std::to_string(kBatchRows) + ", and the tokens";
        return false;
    }
    int rows = 0;
    int64_t cells = 0;
    int32_t up[kMaxRows] = {};   // the tokens, from kBatchRows on each lane's position, from 2 * kBatchRows on its pending flag
    static_assert(kMaxRows >= 3 * kBatchRows);
    for (int l = 0; l < n; ++l) {
        const Lane& a = lanes[l];
        if (!a.c || a.rows < 1 || a.first != rows || rows + a.rows > kBatchRows || a.pos < 0 || a.pos + a.rows > context_ ||
            a.c->context != context_ || a.c->loops != lanes[0].c->loops || a.c->run_loops || a.c->cond_loops) {
            err = "batch: lane " + std::to_string(l) + " does not fit the pass";
            return false;
        }
        rows += a.rows;
        cells = std::max<int64_t>(cells, a.pos + a.rows);
        up[kBatchRows + l] = (int32_t) a.pos;
    }
    std::copy(tokens, tokens + rows, up);
    live_chunks_ = 8;
    while ((int64_t) live_chunks_ * 32 < cells) live_chunks_ *= 2;
    win_rows_ = 0;
    pend_.clear();
    for (int l = 0; l < n; ++l)
        if (lanes[l].rows > 1) pend_.push_back(lanes[l]);
    const bool defer = deferred(lanes, n);
    for (int l = 0; l < n; ++l) {
        if (defer) up[2 * kBatchRows + l] = lanes[l].c->pending;
        else if (!flush(*lanes[l].c, stream, err)) return false;
    }
    const Carve cv = carve(g_, rows_, context_, keep_rows_);
    if (!stage(up, kMaxRows, (int32_t*) ((char*) arena_ + cv.tok), stream, err)) return false;
    if (defer)
        for (int l = 0; l < n; ++l) lanes[l].c->pending = !lanes[l].c->pending;   // as the pass leaves it
    return true;
}

bool Forward::batch(const Lane* lanes, int n, float* logits, cudaStream_t stream, std::string& err) {
    if (n < 1 || n > kBatchRows || !logits) {
        err = "batch: " + std::to_string(n) + " lanes, 1.." + std::to_string(kBatchRows) + ", and the logits";
        return false;
    }
    const int rows = lanes[n - 1].first + lanes[n - 1].rows;
    const bool win = std::any_of(lanes, lanes + n, [](const Lane& a) { return a.rows > 1; });
    return forward(*lanes[0].c, nullptr, rows, lanes[0].pos, logits, true, win, stream, err, lanes, n);
}

bool Forward::commit_lanes(const Lane* lanes, const int* kept, int n, cudaStream_t stream, std::string& err) {
    if (n < 1) return true;
    GdpLanes gl;
    gl.n = n;
    for (int l = 0; l < n && n <= kGdpLanes; ++l) {
        const auto p = std::find_if(pend_.begin(), pend_.end(), [&](const Lane& a) {
            return a.c->gdp == lanes[l].c->gdp && a.first == lanes[l].first && a.rows == lanes[l].rows;
        });
        if (p == pend_.end() || kept[l] < 1 || kept[l] > lanes[l].rows) {
            err = "commit: lane " + std::to_string(l) + " has no such window pending";
            return false;
        }
        pend_.erase(p);
        gl.first[l] = lanes[l].first;
        gl.rows[l] = kept[l];
        gl.store |= 1ull << l;
    }
    if (n > kGdpLanes) {
        err = "commit: " + std::to_string(n) + " lanes";
        return false;
    }
    const Carve cv = carve(g_, rows_, context_, keep_rows_);
    char* base = (char*) arena_;
    const GdpShape gs = gdp_shape(g_);
    const int64_t vd = gs.value_dim(), ch = gs.channels(), m = gs.m, hv = gs.hv, R = rows_;
    const int64_t kstride = (int64_t) keep_rows_ * (ch + m * hv + hv);
    float* fronts = (float*) (base + cv.mix) + R * (vd + m * hv + hv + ch);   // the mixer's, which the pass left free
    float* o = fronts + R * ch;
    const int loops = lanes[0].c->loops;
    const uint64_t gfl = state_size(g_, loops).gdp_floats;
    Pass p(g_, w_, stream, err);
    for (int l = 0; l < g_.n_layers(); ++l) {
        if (g_.kinds[(size_t) l] != Kind::Gdp) continue;
        const bool rec = l >= g_.n_in && l < g_.n_in + g_.n_rec;
        const LayerWeights& L = w_.layers[(size_t) l];
        for (int k = 0; k < (rec ? loops : 1); ++k) {
            const int64_t idx = state_index(g_, loops, l, k);
            for (int i = 0; i < n; ++i) gl.state[i] = lanes[i].c->gdp + idx * (int64_t) gfl;
            const float* km = (const float*) (base + cv.keep) + idx * kstride;
            const float* kb = km + (int64_t) keep_rows_ * ch;
            const float* ka = kb + (int64_t) keep_rows_ * m * hv;
            if (!p.done(gdp_front_lanes(km, L.conv, gs.state_floats(), gl, fronts, gs, stream), "commit gdp_front") ||
                !p.done(gdp_scan_lanes(gl, fronts, kb, ka, L.a_log, L.dt, o, gs, stream), "commit gdp_scan"))
                return false;
        }
    }
    return true;
}

bool Forward::commit(Cache& c, int kept, cudaStream_t stream, std::string& err) {
    for (const Lane& a : pend_)
        if (win_rows_ == 0 && a.c->gdp == c.gdp) {
            const Lane one = a;
            return commit_lanes(&one, &kept, 1, stream, err);
        }
    if (win_rows_ == 0) {
        err = "commit: no window pending";
        return false;
    }
    if (c.gdp != win_gdp_ || c.loops != win_loops_ || c.context != context_) {
        err = "commit: the cache differs from the pending window's";
        return false;
    }
    if (kept < 1 || kept > win_rows_) {
        err = "commit: " + std::to_string(kept) + " rows of a " + std::to_string(win_rows_) + "-row window";
        return false;
    }
    const int R = rows_;
    const Carve cv = carve(g_, R, context_, keep_rows_);
    char* base = (char*) arena_;
    const GdpShape gs = gdp_shape(g_);
    const int64_t vd = gs.value_dim(), ch = gs.channels(), m = gs.m, hv = gs.hv;
    const int64_t kstride = (int64_t) keep_rows_ * (ch + m * hv + hv);
    const float* keep = (const float*) (base + cv.keep);
    // The scratch fronts and output: the mixer's, which the window left free.
    float* fronts = (float*) (base + cv.mix) + (int64_t) R * (vd + m * hv + hv + ch);
    float* o = fronts + (int64_t) R * ch;
    const uint64_t gfl = state_size(g_, c.loops).gdp_floats;
    Pass p(g_, w_, stream, err);
    win_rows_ = 0;
    for (int l = 0; l < g_.n_layers(); ++l) {
        if (g_.kinds[(size_t) l] != Kind::Gdp) continue;
        const bool rec = l >= g_.n_in && l < g_.n_in + g_.n_rec;
        const LayerWeights& L = w_.layers[(size_t) l];
        for (int k = 0; k < (rec ? c.loops : 1); ++k) {
            const int64_t idx = state_index(g_, c.loops, l, k);
            const float* km = keep + idx * kstride;
            float* state = c.gdp + idx * (int64_t) gfl;
            float* hist = state + gs.state_floats();
            if (!p.done(gdp_front(km, L.conv, hist, fronts, kept, gs, stream, true), "commit gdp_front"))
                return false;
            const float* kb = km + (int64_t) keep_rows_ * ch;
            const float* ka = kb + (int64_t) keep_rows_ * m * hv;
            if (!p.done(gdp_scan(state, fronts, kb, ka, L.a_log, L.dt, o, kept, gs, stream, true), "commit gdp_scan"))
                return false;
        }
    }
    return true;
}

bool Forward::forward(Cache& c, const int32_t* tokens, int rows, int64_t pos, float* logits, bool all_logits, bool win,
                      cudaStream_t stream, std::string& err, const Lane* lanes, int n_lanes) {
    if (!arena_) {
        err = "run: allocate first";
        return false;
    }
    if (rows < 1 || rows > rows_) {
        err = "run: " + std::to_string(rows) + " rows, the arena holds " + std::to_string(rows_);
        return false;
    }
    // (batch_stage has checked each lane's own rows)
    if ((!lanes && (pos < 0 || pos + rows > context_)) || c.context != context_) {
        err = "run: positions " + std::to_string(pos) + ".. outside the context " + std::to_string(context_);
        return false;
    }
    if (c.loops < 1 || c.loops > g_.default_loops) {
        err = "run: the cache has " + std::to_string(c.loops) + " loops, the model 1.." + std::to_string(g_.default_loops);
        return false;
    }
    const int lrun = c.run_loops ? c.run_loops : c.loops;
    const int lcond = c.cond_loops ? c.cond_loops : lrun;
    if (lrun < 1 || lrun > lcond || lcond > g_.default_loops || lrun > c.loops) {
        err = "run: " + std::to_string(lrun) + " loops over the rows of " + std::to_string(lcond) + " loops, the cache " +
              std::to_string(c.loops);
        return false;
    }
    if (win && lrun != c.loops) {
        err = "window: the cache runs " + std::to_string(lrun) + " of its " + std::to_string(c.loops) + " loops";
        return false;
    }
    if ((!tokens && !lanes) || !w_.embd || !w_.loop_table || !w_.alpha || !w_.state_update || !w_.state_update_bias ||
        !w_.out_norm || !w_.entry_norm || (logits && !w_.head)) {
        err = "run: a weight or the tokens is missing";
        return false;
    }
    if (!lanes) {
        if (pos == 0) c.pending = false;   // the state is zeroed below
        else if (!flush(c, stream, err)) return false;
    }
    const StateSize ss = state_size(g_, c.loops);
    if ((ss.gdp && !c.gdp) || (ss.attn && (!c.k || !c.v))) {
        err = "run: the cache is missing its blocks";
        return false;
    }

    const Carve cv = carve(g_, rows_, context_, keep_rows_);
    char* base = (char*) arena_;
    const int D = g_.n_embd, R = rows_;
    const int64_t vd = gdp_shape(g_).value_dim(), ch = gdp_shape(g_).channels();
    const GdpShape gs = gdp_shape(g_);
    const int64_t m = gs.m, hv = gs.hv;
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, kvd = (int64_t) g_.n_kv_head * g_.head_dim;

    Pass p(g_, w_, stream, err);
    p.rows = rows;
    p.R = R;
    p.ctx = context_;
    p.pos = pos;
    p.window = win;
    p.y = (float*) (base + cv.y);
    p.d = (float*) (base + cv.d);
    p.u = (float*) (base + cv.u);
    p.lg = (float*) (base + cv.lg);
    p.ones = (float*) (base + cv.ones);
    float* mix = (float*) (base + cv.mix);
    p.z = mix;
    p.b = p.z + (int64_t) R * vd;
    p.a = p.b + (int64_t) R * m * hv;
    p.mixed = p.a + (int64_t) R * hv;
    p.fronts = p.mixed + (int64_t) R * ch;
    p.o = p.fronts + (int64_t) R * ch;
    p.q = mix;
    p.kf = p.q + (int64_t) R * qd;
    p.vf = p.kf + (int64_t) R * kvd;
    p.ao = p.vf + (int64_t) R * kvd;
    p.hidden = mix;
    p.scr = (float*) (base + cv.scr);
    p.act = base + cv.act;
    p.ws.partial = (float*) (base + cv.part);
    p.ws.tickets = (int32_t*) (base + cv.tick);
    p.ws.partial_floats = cv.part_floats;
    p.ws.tickets_n = cv.tickets_n;

    float* keep = (float*) (base + cv.keep);
    const int64_t kstride = (int64_t) keep_rows_ * (ch + m * hv + hv);
    float* h = (float*) (base + cv.h);
    float* state = (float*) (base + cv.state);
    float* loop_in = (float*) (base + cv.loop_in);
    float* x = (float*) (base + cv.x);
    int32_t* tok = (int32_t*) (base + cv.tok);

    p.lanes = lanes;
    p.n_lanes = n_lanes;
    p.live_chunks = live_chunks_;
    p.lane_pos = tok + kBatchRows;   // batch_stage's
    p.lane_pending = lanes && deferred(lanes, n_lanes) ? tok + 2 * kBatchRows : nullptr;
    if (!lanes && !stage(tokens, rows, tok, stream, err)) return false;
    if (!lanes && pos == 0 && ss.gdp > 0) {
        if (cudaMemsetAsync(c.gdp, 0, ss.running_bytes(), stream) != cudaSuccess) {
            err = "run: zeroing the GDP state";
            return false;
        }
    }

    std::optional<bk::PdlScope> pdl;
    const auto body = [&]() -> bool {
        pdl.emplace(true, true);
        // Embed and the input layers.
        bk::iq_embed_rows(kGgmlBf16Type, w_.embd, (size_t) D * 2, tok, rows, D, h, (void*) stream);
        if (!p.check("embed")) return false;
        const int64_t gfl = (int64_t) ss.gdp_floats;
        auto slot = [&](int l, int k) {
            Slot s;
            const Kind kind = g_.kinds[(size_t) l];
            const int64_t idx = state_index(g_, c.loops, l, k);
            s.at = kind == Kind::Gdp ? idx * gfl : idx * c.context * kvd;
            if (kind == Kind::Gdp) s.gdp = c.gdp + s.at, s.log_at = idx * gs.log_floats();
            if (kind == Kind::Gdp && win) {
                s.km = keep + idx * kstride;
                s.kb = s.km + keep_rows_ * ch;
                s.ka = s.kb + keep_rows_ * m * hv;
            }
            if (kind == Kind::Attention) {
                s.k = c.k + s.at;
                s.v = c.v + s.at;
            }
            return s;
        };
        for (int l = 0; l < g_.n_in; ++l)
            if (!p.sublayer(w_.layers[(size_t) l], g_.kinds[(size_t) l], h, -1, nullptr, slot(l, 0))) return false;
        // The input block's output is both the input and the state.
        if (cudaMemcpyAsync(state, h, (size_t) rows * D * sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            err = "run: copying the input state";
            return false;
        }
        pdl.emplace(true, true);   // add_rows follows a copy

        const int loops = c.loops;
        for (int k = 0; k < lrun; ++k) {
            const float* row = w_.loop_table + (size_t) LoopShape::row(lcond, k) * p.ls.row_floats();
            add_rows(state, h, loop_in, rows, D, stream);
            if (!p.check("loop input")) return false;
            if (k == 0) {
                if (cudaMemcpyAsync(x, loop_in, (size_t) rows * D * sizeof(float), cudaMemcpyDeviceToDevice, stream) !=
                    cudaSuccess) {
                    err = "run: copying the loop input";
                    return false;
                }
            } else {
                bk::rms_norm_rows(loop_in, w_.entry_norm, rows, D, g_.eps, p.y, (void*) stream);
                if (!p.check("loop entry norm")) return false;
                loop_entry(p.y, h, row + p.ls.entry_scale_off(), row + p.ls.entry_shift_off(), row + p.ls.input_mix_off(), x,
                           rows, D, stream);
                if (!p.check("loop entry")) return false;
            }
            for (int l = g_.n_in; l < g_.n_in + g_.n_rec; ++l)
                if (!p.sublayer(w_.layers[(size_t) l], g_.kinds[(size_t) l], x, l - g_.n_in, row, slot(l, k))) return false;
            if (!p.input(loop_in, D, D, "state update input")) return false;
            if (!p.gemv(w_.state_update, p.lg, D, D, "state update")) return false;
            cond_affine(p.lg, p.ones, w_.state_update_bias, rows, D, stream);
            if (!p.check("state update bias")) return false;
            loop_exit(state, x, p.lg, w_.alpha, row + p.ls.exit_off(), rows, D, stream);
            if (!p.check("loop exit")) return false;
        }

        // The output block, on the state, with the last loop's conditioning.
        const float* row_out = w_.loop_table + (size_t) LoopShape::row(lcond, lcond - 1) * p.ls.row_floats();
        if (cudaMemcpyAsync(x, state, (size_t) rows * D * sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            err = "run: copying the state to the output block";
            return false;
        }
        for (int l = g_.n_in + g_.n_rec; l < g_.n_layers(); ++l)
            if (!p.sublayer(w_.layers[(size_t) l], g_.kinds[(size_t) l], x, l - g_.n_in, row_out, slot(l, loops - 1)))
                return false;

        // The head: the last row's logits, or every row's.
        bk::rms_norm_rows(x, w_.out_norm, rows, D, g_.eps, p.y, (void*) stream);
        if (!p.check("out norm")) return false;
        if (logits) {
            if (all_logits) {
                if (!p.input(p.y, D, D, "head input")) return false;
                if (!p.gemv(w_.head, logits, g_.n_vocab, g_.n_vocab, "head")) return false;
            } else {
                p.rows = 1;
                const bool ok = p.input(p.y + (int64_t) (rows - 1) * D, D, D, "head input") &&
                                p.gemv(w_.head, logits, g_.n_vocab, g_.n_vocab, "head");
                p.rows = rows;
                if (!ok) return false;
            }
        }
        return true;
    };
    const bool graphs = capture_ && rows == 1 && logits && !all_logits && !win;
    if (!graphs) return body();

    // One set of graphs per cache: a pass on the draft cache keeps the main cache's graphs.
    DecodeGraphs* dp = nullptr;
    for (DecodeGraphs* e : decode_)
        if (e->gdp == c.gdp) dp = e;
    if (!dp) {
        if (decode_.size() == 2) {
            delete decode_.front();
            decode_.erase(decode_.begin());
        }
        dp = new DecodeGraphs();
        decode_.push_back(dp);
    }
    DecodeGraphs& d = *dp;
    if (d.stage == 0 || d.loops != c.loops || d.run != lrun || d.cond != lcond || d.logits != logits || d.gdp != c.gdp ||
        d.k != c.k || d.v != c.v || d.stream != stream) {
        d = DecodeGraphs();   // a new key drops the graphs
        d.loops = c.loops, d.run = lrun, d.cond = lcond, d.logits = logits, d.gdp = c.gdp, d.k = c.k, d.v = c.v,
        d.stream = stream;
    }
    if (d.stage == 2) {   // replay: the graphs, with each attention run direct between them
        for (size_t i = 0; i <= d.att.size(); ++i) {
            if (!d.graphs[i].launch(stream, err) || !p.check("decode graph")) return false;
            if (i == d.att.size()) break;
            bk::PdlScope seg(true, true);
            if (!p.attention(d.att[i])) return false;
        }
        return true;
    }

    // The first pass runs direct and records the attention instances; the second captures the graphs between them.
    const bool capture = d.stage == 1;
    basalt::core::CapturedGraph cur;
    if (capture && !cur.begin(stream, err)) return false;
    p.split = [&](const Slot& s) {
        if (!capture) {
            d.att.push_back(s);
            return p.attention(s);
        }
        if (!cur.end(stream, err) || !cur.launch(stream, err)) return false;
        d.graphs.push_back(std::move(cur));
        cur = basalt::core::CapturedGraph();
        pdl.emplace(true, true);
        if (!p.attention(s)) return false;
        pdl.emplace(true, true);
        return cur.begin(stream, err);
    };
    const bool ok = body();
    if (!capture) {
        if (!ok) return false;
        d.stage = 1;
        return true;
    }
    if (!ok) {
        std::string ignore;
        cur.end(stream, ignore);   // leave the stream out of capture
        d.stage = 0;               // drop what was recorded
        return false;
    }
    d.stage = 0;   // until every graph is in
    if (!cur.end(stream, err) || !cur.launch(stream, err)) return false;
    d.graphs.push_back(std::move(cur));
    if (d.graphs.size() != d.att.size() + 1) {
        err = "run: the decode captured " + std::to_string(d.graphs.size()) + " graphs for " +
              std::to_string(d.att.size()) + " attention instances";
        return false;
    }
    d.stage = 2;
    return true;
}

}  // namespace basalt::models::dory2
