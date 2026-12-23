// src/models/mistral5/prompt_tp2_sp.hpp - sequence-parallel 3-stream residual for Mistral 5 TP=2 prefill (included
// only by prompt_tp2.cpp).
//
// Each rank keeps only its own rows of the residual streams (rank 0 rows [0, n0), rank 1 rows [n0, nr), bk::TpSpPlan).
// Every residual write is one exchange: both ranks produce their partial of every row (peer's slices first, so the
// Q8_0 reduce-scatter of those flies while the own slices are computed), each rank steps its own rows with its exact
// FP32 partial plus the peer's Q8_0 partial (one rounding), the step emits the next consumer's inputs for those rows (an
// MXFP8 plane, the BF16 rows the router and the small BF16 products read), the rank runs the router, gdp.ab or the
// indexer's products on its own rows, and the results are gathered into the peer's buffers at the same places.
// Planes are slice-compact (slice s's MXFP8 rows at sp_plane_off(plan, s)) and alternate between two buffers, so a
// gather never lands in the plane the current exchange's products read.
#pragma once

#include "models/mistral5/idx_share.hpp"
#include "models/mistral5/prompt_tp2_helpers.hpp"

#include <cmath>
#include <functional>
#include <chrono>
#include <stdexcept>
#include <vector>

namespace basalt::models::mistral5::tp_pf {

/// Copy each rank's head-sharded gdp.ab weights onto the peer rank's SP arena so sp_post computes both own and peer
/// heads from the hot local xb_slice without gathering BF16 attention inputs.
inline void sp_init_peer_ab(const Mistral5Model& m, TpRankPf& rk0, TpRankPf& rk1, int rows) {
    if (!rk0.sp_peer_ab || !rk1.sp_peer_ab) return;
    const Geometry& g = m.local_geo();
    const int64_t abw = (int64_t) g.gdp.heads * (1 + g.gdp.n);
    const int64_t lab = abw + (int64_t) g.gdp.heads * g.gdp.rec_n();
    const int64_t ab_elems = abw * g.n_embd;
    const size_t ab_bytes = (size_t) ab_elems * 2;
    const size_t send_bytes = (size_t) sp_stream_rows(rows) * (size_t) lab * 4;
    m.tp_worker().run_pair(
        [&] {
            for (const BlockWeights& b : m.blocks(1))
                if (b.b.kind == Kind::Gdp)
                    cudaMemcpyPeerAsync(rk0.sp_peer_ab + (size_t) b.state * (size_t) ab_elems, m.device(0),
                                        b.gdp.ab.w, m.device(1), ab_bytes, m.stream(0));
            cudaMemsetAsync(rk0.sp_ab_send, 0, send_bytes, m.stream(0));
        },
        [&] {
            for (const BlockWeights& b : m.blocks(0))
                if (b.b.kind == Kind::Gdp)
                    cudaMemcpyPeerAsync(rk1.sp_peer_ab + (size_t) b.state * (size_t) ab_elems, m.device(1),
                                        b.gdp.ab.w, m.device(0), ab_bytes, m.stream(1));
            cudaMemsetAsync(rk1.sp_ab_send, 0, send_bytes, m.stream(1));
        });
}

// Where the UE8M0 scales start in MXFP8 activation planes of rows x cols (after the E4M3 codes, 16-byte aligned).
inline size_t mx8_scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~(size_t) 15; }

inline size_t sp_plane_off(const bk::TpSpPlan& pl, int s) {
    size_t o = 0;
    for (int i = 0; i < s; ++i) o += align256(mx::act_bytes(pl.nr[i], pl.row_elems));
    return o;
}

inline int sp_slice_of(const bk::TpSpPlan& pl, int r0) {
    for (int s = 0; s < pl.slices; ++s)
        if (pl.r0[s] == r0) return s;
    throw std::runtime_error("mistral5 tensor-mode SP: produce rows off the plan");
}

/// What the step on a rank's own rows emits: the next block's attention (and router) inputs, or one read into an MXFP8
/// plane (a dense MLP block or the block's own shared expert), or the model's readout into w.hn.
struct SpNext {
    const BlockWeights* nb = nullptr;
    const float* logit = nullptr;
    const float* norm = nullptr;
    bool final = false;
    const Mx8* up = nullptr;     // with logit: the MLP (dense block or shared expert) that reads the plane
    const Mx8* down = nullptr;
    bool skip = false;           // a write-only exchange: nothing is read or gathered
    float* streams = nullptr;    // multi-pass: the reads come from another chunk's streams (same plan)
};

struct SpCtx {
    const Mistral5Model& m;
    TpRankPf& p;
    const TpRankPf& peer;
    int rank;
    cudaStream_t st;
    const bk::TpSync& sync;
    bk::TpSpPlan plan;
    int64_t kb;
    int64_t pos_end = 0;
    float* rgs;
    float* rgconv;
    const std::vector<SdsaCache>& caches;
    int cur = 0;   // the plane holding the current consumer's input
    bool hold_stage = false;     // multi-pass: a later chunk still runs this block's experts from the staging slot
    bool own_proj_done = false;  // the next GDP in-proj / SDSA qkv of own slices is already in w.proj
    bool own_upd_done = false;   // the next MLP's (or shared expert's) own slices are already in w.upd
    bk::TpSp deferred_op{};      // previous exchange closed at rendezvous 2; stream waits pipelined per peer slice
    uint32_t pending_mask = 0;   // bit s set for peer slice s not yet waited via tp_sp_wait_slice
    bool has_deferred = false;
    bool failed = false;         // the indexer exchange failed or the pair aborted: the block stops before its attention
    std::string err;
};

inline void sp_wait_slice(SpCtx& c, int s) {
    if (!c.has_deferred) return;
    const uint32_t bit = 1u << s;
    if (!(c.pending_mask & bit)) return;
    bk::tp_sp_wait_slice(c.deferred_op, s, c.sync, c.st);
    c.pending_mask &= ~bit;
}

inline void sp_finish_deferred(SpCtx& c, bool record_used) {
    if (!c.has_deferred) return;
    const int peer = 1 - c.rank;
    for (int s = c.deferred_op.plan.own_lo(peer); s < c.deferred_op.plan.own_hi(peer); ++s) sp_wait_slice(c, s);
    bk::tp_sp_finish_own(c.deferred_op, c.sync, c.st, record_used);
    c.has_deferred = false;
    c.pending_mask = 0;
}

inline void sp_flush_pending(SpCtx& c) { sp_finish_deferred(c, true); }

/// A rendezvous a peer does not reach within this long ends the prompt through the pair's abort: a phase mismatch or a
/// rank stuck elsewhere, never a normal wait (one group's selection takes milliseconds).
constexpr std::chrono::milliseconds kIdxMeetLimit{30000};
// The indexer exchange stops: the pair's abort wakes a peer waiting at a rendezvous, the block returns before its attention.
inline bool sp_idx_fail(SpCtx& c, const std::string& why) {
    c.failed = true;
    c.err = "tensor-mode prompt indexer exchange: " + why;
    bk::tp_sync_abort(c.sync);
    return false;
}

/// The pair's host rendezvous for the indexer's split (idx_pair_meet); false (c.failed) on an abort or a timeout.
inline bool sp_idx_meet(SpCtx& c) {
    switch (idx_pair_meet(*c.p.idx_met, *c.peer.idx_met, c.p.idx_meets,
                          reinterpret_cast<const volatile uint32_t*>(c.sync.h_abort), kIdxMeetLimit)) {
        case IdxMeet::Ok: return true;
        case IdxMeet::Aborted: return sp_idx_fail(c, "the pair aborted");
        case IdxMeet::TimedOut: return sp_idx_fail(c, "the other rank did not reach the rendezvous");
    }
    return false;
}

/// This rank's rows [lo, hi) of a group, selected into w.sel, into the same rows of the peer's w.sel once the peer's
/// attention of the group before has read them; then the stream waits for the peer's half. False (c.failed) when the pair
/// aborted or a call failed: the group's attention must not run.
inline bool sp_idx_share(SpCtx& c, int lo, int hi, int top_k) {
    if (!sp_idx_meet(c)) return false;   // the peer has queued its last idx_read record, and this rank its half
    const size_t off = (size_t) lo * top_k;
    cudaError_t ce = cudaStreamWaitEvent(c.st, c.peer.idx_read, 0);
    if (ce == cudaSuccess)
        ce = cudaMemcpyAsync(c.peer.w.sel + off, c.p.w.sel + off, (size_t) (hi - lo) * top_k * sizeof(int32_t),
                             cudaMemcpyDefault, c.st);
    if (ce == cudaSuccess) ce = cudaEventRecord(c.p.idx_sent, c.st);
    if (ce != cudaSuccess) return sp_idx_fail(c, cudaGetErrorString(ce));
    if (!sp_idx_meet(c)) return false;
    if ((ce = cudaStreamWaitEvent(c.st, c.peer.idx_sent, 0)) != cudaSuccess) return sp_idx_fail(c, cudaGetErrorString(ce));
    return true;
}

inline bool sp_own_row(const SpCtx& c, int r0) {
    return r0 >= c.plan.row0(c.rank) && r0 < c.plan.row0(c.rank) + c.plan.own_rows(c.rank);
}

inline uint8_t* sp_plane(const TpRankPf& p, int i, const bk::TpSpPlan& pl, int s) {
    return static_cast<uint8_t*>(p.sp_plane[i]) + sp_plane_off(pl, s);
}

inline int sp_reads(SpCtx& c, const SpNext& nx, int s, PfStreamRead (&rd)[2]) {
    Work& w = c.p.w;
    const int64_t E = c.m.local_geo().n_embd, r0 = c.plan.r0[s];
    if (nx.skip) return 0;
    if (nx.final) {
        rd[0] = {{c.m.readout(c.rank), c.m.output_norm(c.rank), w.hn + r0 * E, nullptr, nullptr, nullptr}, nullptr};
        return 1;
    }
    void* pl = sp_plane(c.p, c.cur ^ 1, c.plan, s);
    if (!nx.nb) {
        rd[0] = {{nx.logit, nx.norm, nullptr, nullptr, nullptr, nullptr}, pl};
        return 1;
    }
    const BlockWeights& nb = *nx.nb;
    const bool sdsa = nb.b.kind == Kind::Sdsa;
    // 1-slice scratch (w.xr/w.xa/p.xb/p.xb_slice): consumed immediately by sp_post on the same slice before the next.
    const PfStreamRead at{{nb.attn.read, nb.attn_norm, sdsa ? w.xa : nullptr, nullptr, nullptr, c.p.xb_slice}, pl};
    if (nb.moe.layer < 0) {
        rd[0] = at;
        return 1;
    }
    rd[0] = {{nb.moe.read, nb.moe.norm, w.xr, nullptr, nullptr, c.p.xb}, nullptr};
    rd[1] = at;
    return 2;
}

// After the step of own slice s: the products of the next block that only need its own rows, then the copies that
// gather everything the next consumer reads into the peer's buffers.
inline int sp_post(SpCtx& c, const SpNext& nx, int s, bk::TpSpCopy (&cp)[8]) {
    const Geometry& g = c.m.local_geo();
    TpRankPf& p = c.p;
    const TpRankPf& q = c.peer;
    Work& w = p.w;
    const cudaStream_t st = c.st;
    const int64_t E = g.n_embd, LT = g.n_latent, k = g.n_used, NE = g.n_expert, nr = c.plan.rows;
    const int64_t r0 = c.plan.r0[s];
    const int sn = c.plan.nr[s];
    int n = 0;
    auto add = [&](void* dst, const void* src, size_t bytes) { cp[n++] = {dst, src, bytes}; };
    if (nx.skip) return 0;
    if (nx.final) {
        add(q.w.hn + r0 * E, w.hn + r0 * E, (size_t) sn * E * 4);
        return n;
    }
    add(sp_plane(q, c.cur ^ 1, c.plan, s), sp_plane(p, c.cur ^ 1, c.plan, s), mx::act_bytes(sn, E));
    if (!nx.nb) return n;
    const BlockWeights& nb = *nx.nb;
    if (nb.b.kind == Kind::Gdp) {
        const int64_t abw = (int64_t) g.gdp.heads * (1 + g.gdp.n), lab = abw + (int64_t) g.gdp.heads * g.gdp.rec_n();
        const int64_t r_off = r0 - c.plan.row0(c.rank);
        const uint16_t* peer_ab = p.sp_peer_ab + (size_t) nb.state * (size_t) abw * (size_t) E;
        bf16_pf(p, nb.gdp.ab.w, abw, E, nullptr, sn, w.ab + r0 * lab, lab, st, 0, p.xb_slice);
        bf16_pf(p, peer_ab, abw, E, nullptr, sn, p.sp_ab_send + r_off * lab, lab, st, 0, p.xb_slice);
        add(q.w.ab + r0 * lab, p.sp_ab_send + r_off * lab, (size_t) sn * lab * 4);
    } else {
        const SdsaWeights& sw = nb.sdsa;
        const int64_t kwr = sw.idx_kw.rows, iqr = sw.idx_q.rows;
        if (iqr > (int64_t) g.idx_heads * g.idx_dim) throw std::runtime_error("mistral5 tensor-mode SP: idx_q rows");
        bf16_pf(p, sw.idx_kw.w, kwr, E, nullptr, sn, w.kw, kwr, st, 0, p.xb_slice);
        bk::layernorm_rows(w.xa, sw.q_norm, sw.q_norm_b, sn, E, g.idx_eps, w.xln, st);
        mx8_pf(p, sw.idx_q, w.xln, sn, p.sp_iq, st);
        const float hs = 1.0f / (std::sqrt((float) g.idx_dim) * std::sqrt((float) g.idx_heads));
        const size_t pack_b = (size_t) sp_idx_pack_bytes(g.idx_heads), p_off = (size_t) r0 * pack_b;
        idx_prepare_pack(p.sp_iq, w.kw, kwr, sw.k_norm, sw.k_norm_b, g.idx_eps, sn, g.idx_heads, hs,
                         p.sp_idx_pack + p_off, st);
        add(q.sp_idx_pack + p_off, p.sp_idx_pack + p_off, (size_t) sn * pack_b);
    }
    if (nb.moe.layer >= 0) {
        const bk::RouterArgs ra = router_args(g);
        route_pf(g, p, w.xr, sn, nb.moe.router.w, nb.moe.bias, ra, nb.moe.lat_down.w, w.rlog + r0 * NE,
                 w.ids + r0 * k, w.rw + r0 * k, w.lat + r0 * LT, st, p.xb);
        // The latent's MXFP8 rows go to their place in the full [nr] planes (codes, then scales at scale_off(nr)).
        uint8_t* scr = reinterpret_cast<uint8_t*>(p.xb_slice);
        mx::quantize_tokens(w.lat + r0 * LT, sn, LT, LT, scr, st);
        uint8_t* xl = static_cast<uint8_t*>(p.xq_lat);
        uint8_t* xl_q = static_cast<uint8_t*>(q.xq_lat);
        const size_t c_off = (size_t) r0 * LT, s_off = mx8_scale_off(nr, LT) + (size_t) r0 * (LT / 32);
        cudaMemcpyAsync(xl + c_off, scr, (size_t) sn * LT, cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(xl + s_off, scr + mx8_scale_off(sn, LT), (size_t) sn * (LT / 32), cudaMemcpyDeviceToDevice,
                        st);
        add(xl_q + c_off, xl + c_off, (size_t) sn * LT);
        add(xl_q + s_off, xl + s_off, (size_t) sn * (LT / 32));
        add(q.w.ids + r0 * k, w.ids + r0 * k, (size_t) sn * k * 4);
        add(q.w.rw + r0 * k, w.rw + r0 * k, (size_t) sn * k * 4);
    }
    return n;
}

// After every own slice's push is queued (sl_push streams them to the peer): the next consumer's products that only
// need own rows, so cs computes instead of idling in tp_sp_end. They write w.upd / w.proj, which no push of this
// exchange touches (the peer gathers into planes, ab, kw, iq, latent, ids, rw, hn); w.upd's own rows were consumed by
// the steps and its peer rows packed at begin, and route_pf's w.rlog (in w.proj) is dead after the posts. An expert
// block's experts keep their H planes in dead_pool (sp_run_block), so its in-proj / qkv here survives them.
inline void sp_pre_next(SpCtx& c, const SpNext& nx) {
    if (nx.skip || nx.final) return;
    TpRankPf& p = c.p;
    Work& w = p.w;
    const Geometry& g = c.m.local_geo();
    const int64_t E = g.n_embd;
    const bool is_gdp = nx.nb && nx.nb->b.kind == Kind::Gdp;
    const bool is_sdsa = nx.nb && nx.nb->b.kind == Kind::Sdsa;
    if (!is_gdp && !is_sdsa && !nx.up) return;
    for (int s = c.plan.own_lo(c.rank); s < c.plan.own_hi(c.rank); ++s) {
        const int64_t r0 = c.plan.r0[s];
        const void* act = sp_plane(p, c.cur ^ 1, c.plan, s);
        if (nx.up) {
            mlp_pf_act(c.m, p, *nx.up, *nx.down, act, c.plan.nr[s], w.upd + r0 * E, c.st);
        } else if (is_gdp) {
            const int64_t cc = g.gdp.conv_cols(), oc = g.gdp.out_cols();
            gdp_in_pf_act(p, nx.nb->gdp.in, cc, oc, act, c.plan.nr[s], w.proj + r0 * cc, w.routed + r0 * oc, c.st);
        } else {
            // SDSA qkv (no wider than E) lands in w.routed so w.proj stays free for routed experts' xq_h at block start.
            const Mx8& qkv = nx.nb->sdsa.qkv;
            float* qkv_dst = qkv.rows <= E ? w.routed : w.proj;
            mx8_pf_act(p, qkv, act, c.plan.nr[s], qkv_dst + r0 * qkv.rows, c.st);
        }
    }
    if (nx.up) c.own_upd_done = true;
    else c.own_proj_done = true;
}

// One residual write (in, in2 = this rank's partial of every row; port = the block's write/retain), or with in null a
// gather of the first block's inputs. nx.streams (multi-pass): the write steps this chunk's streams and the reads come
// from the next chunk's; nx.skip: the write only. With `defer_in`, `produce` waits per peer slice on the prior
// deferred exchange before reading its gathered plane and before `tp_sp_begin` repacks `my_send`.
template <class Produce, class Between>
void sp_exchange(SpCtx& c, const float* in, const float* in2, const Ports* port, const SpNext& nx, Produce&& produce,
                 Between&& between, bool defer_in = false) {
    if (!defer_in || !in || (c.has_deferred && c.deferred_op.plan.rows != c.plan.rows)) sp_flush_pending(c);
    const Geometry& g = c.m.local_geo();
    const int64_t E = g.n_embd;
    const bk::TpSp op = bk::tp_sp_begin(c.plan, in, in2, c.sync, c.st, std::function<void(int, int)>(produce));
    sp_finish_deferred(c, false);
    between();
    const int row0 = c.plan.row0(c.rank);
    const bool split = nx.streams != nullptr;
    for (int s = c.plan.own_lo(c.rank); s < c.plan.own_hi(c.rank); ++s) {
        const int64_t r0 = c.plan.r0[s];
        const uint8_t *qc = nullptr, *qs = nullptr;
        bk::tp_sp_peer_partial(op, s, c.sync, c.st, qc, qs);
        PfStreamRead rd[2];
        const int n_rd = sp_reads(c, nx, s, rd);
        const size_t st_off = (size_t) (r0 - row0) * kStreams * E;
        if (in || !split)
            stream_step_sp_pf(c.p.w.streams + st_off, in ? in + r0 * E : nullptr, in2 ? in2 + r0 * E : nullptr, qc,
                              qs, in ? port->write : nullptr, in ? port->retain : nullptr, g.max_forget, rd,
                              split ? 0 : n_rd, g.rms_eps, c.plan.nr[s], (int) E, c.st);
        if (split && n_rd > 0)
            stream_step_sp_pf(nx.streams + st_off, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, g.max_forget,
                              rd, n_rd, g.rms_eps, c.plan.nr[s], (int) E, c.st);
        bk::TpSpCopy cp[8];
        const int n_cp = sp_post(c, nx, s, cp);
        bk::tp_sp_push(op, s, cp, n_cp, c.sync, c.st);
    }
    if (!nx.final && !nx.skip) {
        if (bk::tp_sp_defer_end(op, c.sync)) {
            c.deferred_op = op;
            c.has_deferred = true;
            c.pending_mask = 0;
            const int peer = 1 - c.rank;
            for (int s = c.plan.own_lo(peer); s < c.plan.own_hi(peer); ++s) c.pending_mask |= (1u << s);
        }
        sp_pre_next(c, nx);
        c.cur ^= 1;
    } else {
        sp_pre_next(c, nx);
        bk::tp_sp_end(op, c.sync, c.st);
    }
}

inline SpNext sp_next_of(const std::vector<BlockWeights>& blocks, int bi) {
    SpNext n;
    if (bi >= (int) blocks.size()) {
        n.final = true;
    } else if (blocks[(size_t) bi].b.kind == Kind::Mlp) {
        n.logit = blocks[(size_t) bi].ffn.read;
        n.norm = blocks[(size_t) bi].ffn_norm;
        n.up = &blocks[(size_t) bi].up;
        n.down = &blocks[(size_t) bi].down;
    } else {
        n.nb = &blocks[(size_t) bi];
    }
    return n;
}

/// One block of the current chunk; `next` is what its last residual write emits (sp_run_blocks).
inline void sp_run_block(SpCtx& c, const std::vector<BlockWeights>& blocks, int bi, const SpNext& next) {
    const Mistral5Model& m = c.m;
    TpRankPf& p = c.p;
    Work& w = p.w;
    const cudaStream_t st = c.st;
    const bk::TpSync& sync = c.sync;
    const Geometry& g = m.local_geo();
    const int E = g.n_embd, LT = g.n_latent, k = g.n_used, NE = g.n_expert, nr = c.plan.rows;
    const float eps = g.rms_eps;
    const BlockWeights& b = blocks[(size_t) bi];
    auto plane_in = [&](int r0) -> const void* { return sp_plane(p, c.cur, c.plan, sp_slice_of(c.plan, r0)); };
    // Every slice's in-proj, but own slices sp_pre_next already computed; peer slices wait one slice at a time so
    // slice 0 starts as soon as peer's first push lands while slices 1..3 are still transferring.
    auto each_slice = [&](const std::function<void(int, int, const void*)>& fn) {
        const bool own_done = c.own_proj_done;
        c.own_proj_done = false;
        for (int s = 0; s < c.plan.slices; ++s) {
            if (own_done && c.plan.owner(s) == c.rank) continue;
            sp_wait_slice(c, s);
            fn(c.plan.r0[s], c.plan.nr[s], sp_plane(p, c.cur, c.plan, s));
        }
    };
    const bool upd_done = c.own_upd_done;
    c.own_upd_done = false;

    if (b.b.kind == Kind::Mlp) {
        sp_exchange(c, w.upd, nullptr, &b.ffn, next,
                    [&](int r0, int sn) {
                        if (upd_done && sp_own_row(c, r0)) return;
                        sp_wait_slice(c, sp_slice_of(c.plan, r0));
                        mlp_pf_act(m, p, b.up, b.down, plane_in(r0), sn, w.upd + (size_t) r0 * E, st);
                    },
                    [] {}, true);
        return;
    }

    const bool has_moe = b.moe.layer >= 0;
    const bool defer_gdp_moe = has_moe && b.b.kind == Kind::Gdp;
    const bool lat_bf16 = has_moe && bk::tp_sliced_bf16_fits(sync, nr, LT);
    const bool colmajor_dn = m.tp_experts() && m.tp_experts()->sparse_down();
    bk::TpSlicedF32 lat_sl{};
    bk::TpSlicedBf16 lat_sl_bf16{};
    auto start_lat_ar = [&] {
        auto noop = [](int, int) {};
        if (lat_bf16) lat_sl_bf16 = bk::tp_sliced_begin_bf16(w.lat, nr, LT, sync, st, noop);
        else lat_sl = bk::tp_sliced_begin_f32(w.lat, w.latn, nr, LT, sync, st, noop);
    };
    auto experts = [&](cudaStream_t es) {
        const int l = b.moe.layer;
        if (p.staging) cudaStreamWaitEvent(es, p.copied[l & 1], 0);
        // p.eb.xq_h = w.proj (dead after gdp_conv or sdsa_attend_rows); fused weighted scatter-add directly into w.lat.
        expert_products(g, p.eb, reinterpret_cast<const unsigned long long*>(p.up_ptrs + (size_t) l * NE),
                        reinterpret_cast<const unsigned long long*>(p.dn_ptrs + (size_t) l * NE), p.xq_lat, nr,
                        p.ids_mine, nr, (int64_t) nr * k, w.lat, es, colmajor_dn, false, w.rw);
        if (p.staging && !c.hold_stage) {
            cudaEventRecord(p.done[l & 1], es);
            if (l + 2 < g.n_moe) issue_rank_pf(m, p, l + 2);
        }
    };
    const int half_lt = LT / 2;
    auto finish_lat = [&] {
        if (!has_moe) return;
        if (lat_bf16) {
            uint16_t* lat_out16 = reinterpret_cast<uint16_t*>(w.latn);
            for (int sl = 0; sl < lat_sl_bf16.slices; ++sl) {
                int r0 = 0, sn = 0;
                bk::tp_sliced_bf16_rows(lat_sl_bf16, sl, r0, sn);
                const uint16_t *lo = nullptr, *hi = nullptr;
                bk::tp_sliced_slice_bf16(lat_sl_bf16, sl, sync, st, lo, hi);
                rms_norm_bf16_halves_kshard(lo, hi, b.moe.lat_norm, sn, LT, c.rank, eps,
                                            lat_out16 + (size_t) r0 * half_lt, st);
            }
            bk::tp_sliced_end_bf16(lat_sl_bf16, sync, st);
        } else {
            for (int sl = 0; sl < lat_sl.slices; ++sl) (void) bk::tp_sliced_slice_f32(lat_sl, sl, sync, st);
            bk::tp_sliced_end_f32(lat_sl, sync, st);
            bk::rms_norm_rows(w.latn, b.moe.lat_norm, nr, LT, eps, w.latn, st);
        }
    };
    auto run_lat_up = [&] {
        if (!has_moe) return;
        if (lat_bf16)
            gemm_xb_pf(p, b.moe.lat_up.w, E, half_lt, nr, w.routed, E, false, st,
                       reinterpret_cast<const uint16_t*>(w.latn));
        else
            bf16_pf(p, b.moe.lat_up.w, E, half_lt, w.latn + c.rank * half_lt, nr, w.routed, E, st, LT);
    };
    // An expert block's attention write emits the shared expert's input (and computes its own rows once the pushes are
    // queued); the experts' write emits the next block's.
    const SpNext attn_next = has_moe ? SpNext{nullptr, b.ffn.read, b.ffn_norm, false, &b.moe.sh_up, &b.moe.sh_down} : next;
    const int32_t* pos = w.io + w.R;

    if (b.b.kind == Kind::Gdp) {
        const GdpShape& gs = g.gdp;
        const int64_t cc = gs.conv_cols(), oc = gs.out_cols(), abw = (int64_t) gs.heads * (1 + gs.n);
        const int64_t lab = abw + (int64_t) gs.heads * gs.rec_n();
        const size_t sf = (size_t) gs.heads * kGdpV * kGdpK;
        each_slice([&](int r0, int sn, const void* act) {
            gdp_in_pf_act(p, b.gdp.in, cc, oc, act, sn, w.proj + (size_t) r0 * cc, w.routed + (size_t) r0 * oc, st);
        });
        sp_flush_pending(c);
        if (has_moe) split_peer_ids(w.ids, p.pf_mask + (size_t) b.moe.layer * NE, p.ids_skip, p.ids_mine, nr * k, st);
        float* st_ptr = c.rgs + (size_t) b.state * sf;
        float* cst = c.rgconv + (size_t) b.state * (gs.conv - 1) * cc;
        gdp_conv_prep_gram_prompt(w.proj, cc, b.gdp.conv, cst, nr, gs, w.conv, nullptr, w.ab, lab, b.gdp.a_log,
                                  b.gdp.dt_bias, st);
        gdp_conv_commit(w.proj, cc, 0, cst, 1, nr, gs, st);
        const size_t gn_bytes =
            (size_t) w.R * (size_t) std::max<int64_t>(gs.out_cols(), (int64_t) g.idx_heads * g.idx_dim) * 4;
        const int64_t out_k = b.gdp.out.K;
        auto gdp_out = [&](int r0, int sn) {
            gdp_gate_norm_mxfp8(w.go + (size_t) r0 * out_k, w.routed + (size_t) r0 * oc, oc, b.gdp.norm, eps, sn, gs,
                                p.xq, st);
            mx8_pf_act(p, b.gdp.out, p.xq, sn, w.upd + (size_t) r0 * E, st);
        };
        if (defer_gdp_moe) {
            // Routed experts on p.moe_st beside gdp_scan_tc_tp2; w.proj holds xq_h (conv is done, gate is in w.routed)
            // and W_down scatters directly into w.lat, freeing ~500 MiB/card vs dead_pool aliases.
            cudaEventRecord(p.fork_ev, st);
            cudaStreamWaitEvent(p.moe_st, p.fork_ev, 0);
            experts(p.moe_st);
            cudaEventRecord(p.moe_done, p.moe_st);
            gdp_scan_tc_tp2(w.conv, w.ab, lab, st_ptr, st_ptr, nr, gs, w.go, st, w.gn, gn_bytes);
            cudaStreamWaitEvent(st, p.moe_done, 0);
            start_lat_ar();
            // gdp.out of every slice hides the latent all-reduce and finishes reading w.routed before run_lat_up writes it.
            for (int s = 0; s < c.plan.slices; ++s) gdp_out(c.plan.r0[s], c.plan.nr[s]);
        } else {
            gdp_scan_tc_tp2(w.conv, w.ab, lab, st_ptr, st_ptr, nr, gs, w.go, st, w.gn, gn_bytes);
        }
        finish_lat();
        sp_exchange(c, w.upd, nullptr, &b.attn, attn_next,
                    [&](int r0, int sn) {
                        if (!defer_gdp_moe) gdp_out(r0, sn);
                    },
                    run_lat_up);
    } else {
        const SdsaWeights& sw = b.sdsa;
        const SdsaCache& sc = c.caches[(size_t) b.state];
        const int64_t qd = (int64_t) g.n_head * g.head_dim, ld = sw.qkv.rows;
        const int H = g.idx_heads;
        const bool qkv_in_routed = ld <= E;
        float* qkv_buf = qkv_in_routed ? w.routed : w.proj;
        if (has_moe && qkv_in_routed) {
            // Start routed experts + latent AR before sdsa.qkv so staging slot `l & 1` frees immediately for
            // `issue_rank_pf(l + 2)` on H2D-bound single-chunk prefill and latent AR hides behind qkv + attention.
            sp_flush_pending(c);
            split_peer_ids(w.ids, p.pf_mask + (size_t) b.moe.layer * NE, p.ids_skip, p.ids_mine, nr * k, st);
            experts(st);
            start_lat_ar();
            each_slice([&](int r0, int sn, const void* act) { mx8_pf_act(p, sw.qkv, act, sn, qkv_buf + (size_t) r0 * ld, st); });
        } else {
            each_slice([&](int r0, int sn, const void* act) { mx8_pf_act(p, sw.qkv, act, sn, qkv_buf + (size_t) r0 * ld, st); });
            sp_flush_pending(c);
            if (has_moe) split_peer_ids(w.ids, p.pf_mask + (size_t) b.moe.layer * NE, p.ids_skip, p.ids_mine, nr * k, st);
        }
        kv_store(qkv_buf + qd, qkv_buf + qd + g.head_dim, ld, pos, nr, sc, st);
        idx_prepare_unpack(p.sp_idx_pack, pos, nr, H, sc, w.qf, w.qw, st);
        uint32_t* k_panels = nullptr;
        float* q_panels = nullptr;
        prepare_tp_idx_panels(g, w, sc, c.pos_end, w.qf, nr, H, p.sp_idx_pack,
                              (size_t) w.R * (size_t) sp_idx_pack_bytes(H), k_panels, q_panels, st);
        const float scale = 1.0f / std::sqrt((float) g.head_dim);
        // One group plan for both ranks (the smaller of their cards' passes): the indexer split's halves meet.
        const int attn_pass = nr > w.pass ? idx_share_group_rows(sdsa_pass_rows(w.pass, st, g.n_head, sc.fmt, true),
                                                                 sdsa_pass_rows(w.pass, c.peer.moe_st, g.n_head, sc.fmt, true))
                                          : w.pass;
        const int pass = (int) std::max<int64_t>(1, std::min<int64_t>(attn_pass, w.score_cap / std::max<int64_t>(c.kb, 1)));
        for (int g0 = 0; g0 < nr; g0 += attn_pass) {
            const int gn = std::min(attn_pass, nr - g0);
            // Eight heads over enough keys: each rank selects half the group's rows and sends them to the other.
            const bool share = H == 8 && gn >= 64 && c.pos_end - nr + g0 + 1 >= kIdxShareMinKeys;
            const IdxShareRows own = share ? idx_share_rows(gn, c.rank) : IdxShareRows{0, gn};
            const int lo = own.lo, hi = own.hi;
            for (int o = lo; o < hi; o += pass) {
                const int nn = std::min(pass, hi - o);
                select_idx_subrange(g, w, sc, q_panels, k_panels, pos, g0 + o, nn, H, c.pos_end, nr, c.kb,
                                    w.sel + (size_t) o * g.top_k, st);
            }
            if (share && !sp_idx_share(c, lo, hi, g.top_k)) return;   // sp_run_blocks reports c.err
            sdsa_attend_rows(qkv_buf + (size_t) g0 * ld, ld, pos + g0, w.sel, gn, g.n_head, g.top_k, scale, sc,
                             w.att + (size_t) g0 * qd, st);
            if (const cudaError_t ce = cudaEventRecord(p.idx_read, st); ce != cudaSuccess) {
                (void) sp_idx_fail(c, cudaGetErrorString(ce));   // the peer would wait on the record before
                return;
            }
        }
        auto sdsa_out = [&](int r0, int sn) { mx8_pf(p, sw.out, w.att + (size_t) r0 * qd, sn, w.upd + (size_t) r0 * E, st); };
        const bool deferred_sdsa_moe = has_moe && !qkv_in_routed;
        if (deferred_sdsa_moe) {
            experts(st);
            start_lat_ar();
            for (int s = 0; s < c.plan.slices; ++s) sdsa_out(c.plan.r0[s], c.plan.nr[s]);
        }
        finish_lat();
        sp_exchange(c, w.upd, nullptr, &b.attn, attn_next,
                    [&](int r0, int sn) {
                        if (!deferred_sdsa_moe) sdsa_out(r0, sn);
                    },
                    run_lat_up);
    }
    if (!has_moe) return;
    // The attention exchange's sp_pre_next computed the shared expert's own rows.
    const bool sh_done = c.own_upd_done;
    c.own_upd_done = false;
    sp_exchange(c, w.upd, w.routed, &b.ffn, next,
                [&](int r0, int sn) {
                    if (sh_done && sp_own_row(c, r0)) return;
                    sp_wait_slice(c, sp_slice_of(c.plan, r0));
                    mlp_pf_act(m, p, b.moe.sh_up, b.moe.sh_down, plane_in(r0), sn, w.upd + (size_t) r0 * E, st);
                },
                [] {}, true);
}

/// Makes chunk `s` of the pass current: its streams, ids/positions, plan, key bound and causal end position.
inline void sp_use_chunk(SpCtx& c, int s, const std::vector<bk::TpSpPlan>& plans, const std::vector<int64_t>& kbs,
                         const std::vector<int64_t>& pos_ends) {
    c.p.w.streams = static_cast<float*>(c.p.pass_streams[(size_t) s]);
    c.p.w.io = c.p.pass_io[(size_t) s];
    c.plan = plans[(size_t) s];
    c.kb = kbs[(size_t) s];
    c.pos_end = pos_ends[(size_t) s];
}

/// All blocks of the pass's S chunks on the sequence-parallel residual (each chunk's streams hold this rank's own rows,
/// embedded), block-major like the replicated path so GDP state and the SDSA caches advance in token order. A write
/// emits the next (block, chunk)'s inputs from that chunk's streams when the two chunks share a plan; else it only
/// writes and a gather-only exchange reads the next chunk. With S == 1 the last write gathers w.hn on both ranks; with
/// S > 1 sp_readout does, per chunk.
inline bool sp_run_blocks(SpCtx& c, const std::vector<BlockWeights>& blocks, int pf_start_bi,
                          const std::vector<bk::TpSpPlan>& plans, const std::vector<int64_t>& kbs,
                          const std::vector<int64_t>& pos_ends, const std::function<bool()>& sync_stop,
                          std::string& er) {
    const int S = (int) plans.size(), nb = (int) blocks.size();
    auto noop = [](int, int) {};
    sp_use_chunk(c, 0, plans, kbs, pos_ends);
    sp_exchange(c, nullptr, nullptr, nullptr, sp_next_of(blocks, 0), noop, [] {});
    for (int bi = 0; bi < nb; ++bi) {
        if (sync_stop()) {
            sp_flush_pending(c);
            er = "cancelled";
            return false;
        }
        if (pf_start_bi > 0 && bi == pf_start_bi) start_rank_pf(c.m, c.p, c.st);
        for (int s = 0; s < S; ++s) {
            sp_use_chunk(c, s, plans, kbs, pos_ends);
            c.hold_stage = s + 1 < S;
            const int next_s = s + 1 < S ? s + 1 : 0, next_bi = s + 1 < S ? bi : bi + 1;
            SpNext nx;
            if (S == 1) {
                nx = sp_next_of(blocks, bi + 1);
            } else if (next_bi < nb && plans[(size_t) next_s].rows == plans[(size_t) s].rows) {
                nx = sp_next_of(blocks, next_bi);
                nx.streams = static_cast<float*>(c.p.pass_streams[(size_t) next_s]);
            } else {
                nx.skip = true;
            }
            sp_run_block(c, blocks, bi, nx);
            if (c.failed) {
                er = c.err;
                return false;
            }
            if (nx.skip && next_bi < nb) {
                sp_use_chunk(c, next_s, plans, kbs, pos_ends);
                sp_exchange(c, nullptr, nullptr, nullptr, sp_next_of(blocks, next_bi), noop, [] {});
            }
        }
    }
    sp_flush_pending(c);
    c.hold_stage = false;
    return true;
}

/// Multi-pass: the model's readout of chunk `s` into w.hn, gathered on both ranks.
inline void sp_readout(SpCtx& c, int s, const std::vector<bk::TpSpPlan>& plans, const std::vector<int64_t>& kbs,
                       const std::vector<int64_t>& pos_ends) {
    sp_use_chunk(c, s, plans, kbs, pos_ends);
    SpNext fin;
    fin.final = true;
    sp_exchange(c, nullptr, nullptr, nullptr, fin, [](int, int) {}, [] {});
}

/// Plans every chunk of a pass of S chunks of R rows (the last one shorter): a chunk under 256 rows ends a multi-chunk
/// pass early (the caller runs it in a later pass); false when the pass cannot run sequence-parallel at all.
inline bool sp_plan_pass(const bk::TpSync& sync, int R, int E, int max_slice_rows, int& S, int& rows,
                         std::vector<bk::TpSpPlan>& plans) {
    while (S > 1 && rows - (S - 1) * R < 256) {
        --S;
        rows = S * R;
    }
    plans.assign((size_t) S, bk::TpSpPlan{});
    for (int s = 0; s < S; ++s) {
        const int n = std::min(R, rows - s * R);
        if (n < 256 || !bk::tp_sp_plan(sync, n, E, max_slice_rows, plans[(size_t) s])) {
            if (S == 1) return false;
            S = 1;
            rows = std::min(rows, R);
            return sp_plan_pass(sync, R, E, max_slice_rows, S, rows, plans);
        }
    }
    return true;
}

}  // namespace basalt::models::mistral5::tp_pf
