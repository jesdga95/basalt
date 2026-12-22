// src/models/mistral5/session_tp2.cpp - a session on a --gpu-mode tensor pair: its state on both cards, the cells' growth,
// settling a window's kept rows, and the decode window (both cards' graphs, the split head gathered when read).
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>
#include <utility>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

namespace {

struct TpOwn {
    float *gs = nullptr, *gs_win = nullptr, *gconv = nullptr, *rec_in = nullptr, *rec_conv = nullptr, *rec_ab = nullptr;
    float *tap = nullptr, *h_last = nullptr;
    int32_t* pick = nullptr;
};

struct TpBump {
    uint8_t* base = nullptr;
    uint64_t at = 0;
    void* operator()(size_t bytes) {
        alignas(16) static uint8_t mark[16];
        void* p = base ? (void*) (base + at) : (void*) mark;
        at += (std::max<size_t>(bytes, 16) + 255) & ~(size_t) 255;
        return p;
    }
};

// A card's fixed region for windows of `rows` rows.
template <class A>
void lay_tp_own(TpOwn& o, const Geometry& g, int rows, A&& a) {
    const int64_t E = g.n_embd, cc = g.gdp.conv_cols(), ab = (int64_t) g.gdp.heads * (1 + g.gdp.n);
    const int ng = g.gdp_layers();
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    const int64_t sf = (int64_t) g.gdp.heads * kGdpV * kGdpK;
    o.gs = f(ng * sf), o.gs_win = f(ng * sf), o.gconv = f((int64_t) ng * (g.gdp.conv - 1) * cc);
    o.rec_in = f((int64_t) ng * rows * cc), o.rec_conv = f((int64_t) ng * rows * cc), o.rec_ab = f((int64_t) ng * rows * ab);
    o.tap = f(rows * E), o.h_last = f(E);
    o.pick = (int32_t*) a((size_t) (2 * rows + 8) * 4);
}

template <class A>
void lay_tp_draft_own(Drafts& d, A&& a) {
    d.lp = (float*) a((size_t) kMaxDrafts * bk::kLogprobStride * 4);
    d.io = (int32_t*) a((2 * kMaxDrafts + 1) * 4);
}

uint64_t tp_fixed_bytes(const Geometry& g, bool mtp, int rows) {
    TpBump b;
    TpOwn o;
    lay_tp_own(o, g, rows, b);
    if (mtp) {
        Drafts d;
        lay_tp_draft_own(d, b);
    }
    return b.at;
}

void mx8_tp2(const Mx8& m, const Work& w, const void* xq, int rows, float* y, cudaStream_t st) {
    if (rows == 32 && bk::native_mxfp8_full32(m.w, xq, y, (int) m.K, (int) m.rows, m.paired, w.scores,
                                              (size_t) w.score_cap * sizeof(float), st))
        return;
    if (m.paired && rows > 32) throw std::runtime_error("mistral5: paired mx8_tp2 exceeds 32 rows");
    if (m.paired) bk::native_mxfp8_paired_mmvq(m.w, xq, y, (int) m.K, rows, st);
    else bk::native_mxfp8_mmvq(m.w, xq, y, (int) m.K, (int) m.rows, rows, st);
}

// The up projection and its clamped ReLU^2 as q8_1 (the next product's input): one fused launch into w.ffh (up to 16
// rows, whole q8_1 blocks), else mx8_tp2 into w.ffh and relu2_q8_1 into w.xq. Returns the codes.
const void* up_relu2_q8(const Mx8& m, const Work& w, int rows, float cap, cudaStream_t st) {
    if (rows >= 1 && rows <= bk::kMxEpiMaxCols && m.rows % 32 == 0 && m.K % 128 == 0) {
        bk::native_mxfp8_mmvq_relu2_q8_1(m.w, w.xq, w.ffh, (int) m.K, (int) m.rows, rows, cap, st);
        return w.ffh;
    }
    mx8_tp2(m, w, w.xq, rows, w.ffh, st);
    relu2_q8_1(w.ffh, nullptr, w.xq, (int64_t) rows * m.rows, cap, st);
    return w.xq;
}

}  // namespace

uint64_t tp_slot_bytes(const Geometry& local, bool mtp, int rows) { return tp_fixed_bytes(local, mtp, rows); }

bool Session::init_tp2(std::string& err) {
    stream_ = m_.stream(0), side_ = m_.side(0), fork_ev_ = m_.fork_ev(0), join_ev_ = m_.join_ev(0);
    r1_.stream = m_.stream(1), r1_.side = m_.side(1), r1_.fork_ev = m_.fork_ev(1), r1_.join_ev = m_.join_ev(1);
    w_ = m_.batch(0).solo, r1_.w = m_.batch(1).solo;
    const bool mtp = m_.mtp(0) != nullptr;
    const int R = w_.R;   // the verification window's rows (both cards' scratch have as many)
    const uint64_t fixed_b = tp_fixed_bytes(g_, mtp, R);
    gs_floats_ = (size_t) g_.gdp_layers() * g_.gdp.heads * kGdpV * kGdpK;
    lp_ = m_.batch(0).lp;

    auto init_kv_fixed = [&](int rank, core::PooledKv& pk, int64_t& cs, uint8_t*& cells, std::vector<SdsaCache>& caches,
                             SdsaCache& mtp_cache, Drafts& ds, float*& gs, float*& gs_win, float*& gconv, float*& rec_in,
                             float*& rec_conv, float*& rec_ab, float*& tap, float*& h_last, int32_t*& pick,
                             cudaEvent_t (&sev)[kStage], std::vector<void*>& bufs, std::string& er) -> bool {
        for (cudaEvent_t& e : sev)
            if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) { er = "cannot create stage event"; return false; }
        if (!init_cells_rank(rank, pk, cs, cells, caches, mtp_cache, mtp, bufs, er)) return false;
        uint8_t* fixed = (uint8_t*) pk.add_fixed(fixed_b, er);
        if (!fixed) return false;
        TpBump b{fixed, 0};
        TpOwn o;
        lay_tp_own(o, g_, R, b);
        if (mtp) {
            const Drafts& d = m_.batch(rank).draft;
            ds.w = d.w, ds.hin = d.hin, ds.cat = d.cat, ds.x = d.x, ds.res = d.res, ds.logits = d.logits,
            ds.lp_scr = d.lp_scr, ds.screen = d.screen;
            lay_tp_draft_own(ds, b);
        }
        gs = o.gs, gs_win = o.gs_win, gconv = o.gconv, rec_in = o.rec_in, rec_conv = o.rec_conv, rec_ab = o.rec_ab;
        tap = o.tap, h_last = o.h_last, pick = o.pick;
        return true;
    };

    // Rank 0 logits_ via cudaMalloc (not VMM PooledKv) so Rank 1 P2P writes into logits_ + r0 succeed.
    if (!init_kv_fixed(0, pk_, cs_, cells_, caches_, mtp_cache_, ds_, gs_, gs_win_, gconv_, rec_in_, rec_conv_, rec_ab_,
                       tap_, h_last_, pick_, stage_ev_, bufs_, err))
        return false;
    bool ok0 = true;
    const size_t vhs = (m_.vproxy(0) && m_.vproxy(1)) ? bk::mx_vhead_scratch_bytes() : 0;
    logits_ = (float*) alloc((size_t) R * (size_t) g_.n_vocab * sizeof(float), ok0);
    if (bk::tp_head_striped(g_.n_vocab)) r0_logits_ = (float*) alloc((size_t) R * (size_t) m_.head(0).rows * 4, ok0);
    keep_d_[0] = (int32_t*) alloc(sizeof(int32_t), ok0);
    div_d_[0] = (int32_t*) alloc(4 * sizeof(int32_t), ok0);
    if (vhs > 0) {
        vhead_scr_[0] = alloc(vhs, ok0);
        ok0 = ok0 && cudaMemset(vhead_scr_[0], 0, vhs) == cudaSuccess;
    }
    for (int s = 0; s < kStage; ++s)
        ok0 = ok0 && cudaEventCreateWithFlags(&mtp_io_ev_[0][s], cudaEventDisableTiming) == cudaSuccess;
    if (!ok0) { cudaGetLastError(); err = "out of VRAM for Rank 0 tensor-mode logits"; return false; }

    bool ok1 = true;
    std::string e1;
    m_.tp_worker().run([&] {
        int64_t cs1 = 0;
        ok1 = init_kv_fixed(1, r1_.pk, cs1, r1_.cells, r1_.caches, r1_.mtp_cache, r1_.ds, r1_.gs, r1_.gs_win, r1_.gconv,
                            r1_.rec_in, r1_.rec_conv, r1_.rec_ab, r1_.tap, r1_.h_last, r1_.pick, r1_.stage_ev, r1_.bufs, e1);
        if (!ok1) return;
        bool mem_ok = true;
        r1_.logits = (float*) core::device_take(r1_.bufs, (size_t) R * (size_t) m_.head(1).rows * sizeof(float), mem_ok);
        keep_d_[1] = (int32_t*) core::device_take(r1_.bufs, sizeof(int32_t), mem_ok);
        div_d_[1] = (int32_t*) core::device_take(r1_.bufs, 4 * sizeof(int32_t), mem_ok);
        if (vhs > 0) {
            vhead_scr_[1] = core::device_take(r1_.bufs, vhs, mem_ok);
            mem_ok = mem_ok && cudaMemset(vhead_scr_[1], 0, vhs) == cudaSuccess;
        }
        for (int s = 0; s < kStage; ++s)
            mem_ok = mem_ok && cudaEventCreateWithFlags(&mtp_io_ev_[1][s], cudaEventDisableTiming) == cudaSuccess;
        if (!mem_ok) { cudaGetLastError(); e1 = "out of VRAM for Rank 1 tensor-mode logits"; ok1 = false; }
    });
    if (!ok1) { err = e1; return false; }

    // All shared host staging buffers use cudaHostAllocPortable.
    void* h = nullptr;
    if (cudaHostAlloc(&h, (size_t) (kStage * 2 * R + R + kStage + kStage * 4 * R + 4) * 4, cudaHostAllocPortable) != cudaSuccess) {
        err = "cannot pin tensor-mode portable staging";
        return false;
    }
    pinned_.push_back(h);
    io_h_ = (int32_t*) h;
    pick_h_ = io_h_ + (size_t) kStage * 2 * R;
    static_assert(kStage <= 4, "keep_h_ staging slots");
    keep_h_ = pick_h_ + R;
    mtp_io_h_ = keep_h_ + kStage;
    div_h_ = mtp_io_h_ + (size_t) kStage * 4 * R;
    *keep_h_ = 0;

    if (mtp) {
        if (cudaHostAlloc(&h, 64 * 4 + (size_t) kMaxDrafts * bk::kLogprobStride * 4, cudaHostAllocPortable) != cudaSuccess) {
            err = "cannot pin tensor-mode portable drafter staging";
            return false;
        }
        pinned_.push_back(h);
        ds_.io_h = (int32_t*) h;
        ds_.lp_h = (float*) h + 64;
    }

    if (m_.tp_link() == bk::TpLink::Host) {
        const size_t bytes = (size_t) R * (size_t) m_.head(1).rows * sizeof(float);
        if (cudaHostAlloc((void**) &r1_logits_host_, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &r1_logits_dev0_, r1_logits_host_, 0) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot allocate mapped host logits staging for TpLink::Host";
            return false;
        }
        pinned_.push_back(r1_logits_host_);
        bool dp1_ok = false;
        m_.tp_worker().run([&] { dp1_ok = cudaHostGetDevicePointer((void**) &r1_logits_dev1_, r1_logits_host_, 0) == cudaSuccess; });
        if (!dp1_ok) { err = "cannot get Rank 1 device pointer for host logits staging"; return false; }
    }

    draws_.init(g_.n_vocab, [this](size_t bytes) { bool k = true; return alloc(bytes, k); });
    tp_prompt_ = &m_.tp_prompt();
    bool s0 = false, s1 = false;
    m_.tp_worker().run_pair([&] { s0 = core::window_sync::host_sync(stream_) == cudaSuccess; },
                            [&] { s1 = core::window_sync::host_sync(r1_.stream) == cudaSuccess; });
    if (!s0 || !s1) {
        err = "tensor-mode session setup sync failed";
        return false;
    }
    return true;
}

void Session::destroy_tp2() {
    if (stream_) cudaStreamSynchronize(stream_);
    if (m_.tp_worker().active()) {
        m_.tp_worker().run([this] {
            if (r1_.stream) cudaStreamSynchronize(r1_.stream);
            if (backed_ > 0) r1_.pk.trim(0, m_.kv_pool(1));
            for (cudaEvent_t& e : r1_.stage_ev)
                if (e) cudaEventDestroy(e);
            for (cudaEvent_t& e : mtp_io_ev_[1])
                if (e) cudaEventDestroy(e);
            r1_.graphs.clear();
            r1_.ds.graphs.clear();
            r1_.settle_graphs.clear();
            for (void* p : r1_.bufs) cudaFree(p);
            r1_.bufs.clear();
        });
    }
    if (backed_ > 0) pk_.trim(0, m_.kv_pool(0));
    trim_tail(0);
    for (cudaEvent_t& e : stage_ev_)
        if (e) cudaEventDestroy(e);
    for (cudaEvent_t& e : mtp_io_ev_[0])
        if (e) cudaEventDestroy(e);
    graphs_.clear();
    graph_lru_.clear();
    ds_.graphs.clear();
    settle_graphs_.clear();
    for (void* p : bufs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
}

// A 2-rank transaction with rollback on refusal/failure so both ranks always back identical positions.
bool Session::ensure_tp2(int64_t positions, bool& refused, std::string& err) {
    refused = false;
    if (positions <= backed_) return true;
    if (positions > m_.context()) {
        err = "position " + std::to_string(positions - 1) + " is past the context of " + std::to_string(m_.context());
        return false;
    }
    for (int r = 0; r < 2; ++r) {
        core::SharedKvPool& pool = m_.kv_pool(r);
        const std::lock_guard<std::mutex> lk(pool.mu);
        const uint64_t need = (r == 0 ? pk_ : r1_.pk).growth(positions);
        if (need > pool.pool.free()) {
            refused = true;
            err = "tensor-mode KV pool has no room for " + std::to_string(positions) + " positions on rank " + std::to_string(r);
            return false;
        }
    }
    TpExpertStore* const ex = m_.tp_experts();
    const uint64_t floor = ex->free_floor();
    bool lent = false;
    for (int attempt = 0;; ++attempt) {
        bool ok0 = false, ok1 = false, short0 = false, short1 = false;
        std::string e0, e1;
        m_.tp_worker().run_pair(
            [&] { ok0 = pk_.back(positions, m_.kv_pool(0), stream_, short0, e0, floor); },
            [&] { ok1 = r1_.pk.back(positions, m_.kv_pool(1), r1_.stream, short1, e1, floor); });
        if (ok0 && ok1) break;
        // Roll back whichever rank succeeded before retrying or refusing.
        if (ok0) pk_.trim(backed_, m_.kv_pool(0));
        if (ok1) m_.tp_worker().run([&] { r1_.pk.trim(backed_, m_.kv_pool(1)); });
        if (!pk_.usable() || !r1_.pk.usable()) {
            err = "tensor-mode caches cannot grow to " + std::to_string(positions) + ": " + (!ok0 ? e0 : e1);
            return false;
        }
        if (ex->frozen() || attempt == 3) {
            if (lent) {
                std::string re;
                (void) ex->reclaim(m_.tp_worker(), re, true);
                (void) ex->prompt_begin(stream_, r1_.stream, m_.tp_worker(), re);
            }
            refused = true;
            err = "tensor-mode caches cannot grow to " + std::to_string(positions) + ": " + (!ok0 ? e0 : e1);
            return false;
        }
        if (!prompt_end(err)) return false;
        m_.tp_worker().run_pair([&] { cudaStreamSynchronize(stream_); }, [&] { cudaStreamSynchronize(r1_.stream); });
        // Borrow only the minimal growth bytes first (with lent=true so reclaim restores); fall back to lend_all.
        if (attempt == 0 && ex->lend(pk_.growth(positions), r1_.pk.growth(positions), m_.tp_worker())) {
            lent = true;
        } else {
            if (lent) {
                std::string re;
                (void) ex->reclaim(m_.tp_worker(), re, false);
            }
            ex->lend_all(m_.tp_worker());
            lent = true;
            attempt = 2;
        }
        if (!ex->prompt_begin(stream_, r1_.stream, m_.tp_worker(), err)) return false;
        m_.tp_worker().run_pair([&] { cudaStreamSynchronize(stream_); }, [&] { cudaStreamSynchronize(r1_.stream); });
    }
    if (page_bytes_ && !grow_tail(positions, err)) {
        m_.tp_worker().run_pair([&] { cudaStreamSynchronize(stream_); }, [&] { cudaStreamSynchronize(r1_.stream); });
        trim_tail(backed_);
        pk_.trim(backed_, m_.kv_pool(0));
        m_.tp_worker().run([&] { r1_.pk.trim(backed_, m_.kv_pool(1)); });
        if (lent) {
            std::string re;
            (void) ex->reclaim(m_.tp_worker(), re, true);
            (void) ex->prompt_begin(stream_, r1_.stream, m_.tp_worker(), re);
            m_.tp_worker().run_pair([&] { cudaStreamSynchronize(stream_); }, [&] { cudaStreamSynchronize(r1_.stream); });
        }
        return false;
    }
    backed_ = positions;
    if (lent) {
        std::string re;
        if (!ex->reclaim(m_.tp_worker(), re, true))
            basalt::log::warn("basalt mistral5", "tensor-mode expert reclaim kept partial copies: %s", re.c_str());
        if (!ex->prompt_begin(stream_, r1_.stream, m_.tp_worker(), err)) return false;
        m_.tp_worker().run_pair([&] { cudaStreamSynchronize(stream_); }, [&] { cudaStreamSynchronize(r1_.stream); });
    }
    return true;
}

void Session::kv_trim_tp2(int64_t positions) {
    positions = std::max<int64_t>(positions, 0);
    cells_valid_ = std::min(cells_valid_, positions);
    if (positions >= backed_) return;
    m_.tp_worker().run_pair(
        [&] { cudaStreamSynchronize(stream_); pk_.trim(positions, m_.kv_pool(0)); clear_tail_tags(0, stream_, true); },
        [&] { cudaStreamSynchronize(r1_.stream); r1_.pk.trim(positions, m_.kv_pool(1)); clear_tail_tags(1, r1_.stream, true); });
    trim_tail(positions);
    backed_ = positions;
    div_win_ = div_ready_ = false, mtp_exact_ = -1;
    if (positions == 0) stale_ = false;
}
bool Session::settle_tp2(int64_t pos, std::string& err) {
    if (pos == 0) {
        win_rows_ = 0; mtp_next_ = 0; div_win_ = div_ready_ = false, mtp_exact_ = -1;
        const size_t conv_b = (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4;
        m_.tp_worker().run_pair(
            [&] { cudaMemsetAsync(gs_, 0, gs_floats_ * 4, stream_); cudaMemsetAsync(gconv_, 0, conv_b, stream_); },
            [&] { cudaMemsetAsync(r1_.gs, 0, gs_floats_ * 4, r1_.stream); cudaMemsetAsync(r1_.gconv, 0, conv_b, r1_.stream); });
        return true;
    }
    if (win_rows_ == 0) {
        if (pos != win_pos_) {
            err = "position " + std::to_string((long long) pos) + " is not where the conversation stands (" +
                  std::to_string((long long) win_pos_) + ")";
            return false;
        }
        return true;
    }
    const int64_t kept = pos - win_pos_;
    if (kept < 1 || kept > win_rows_) {
        err = "position " + std::to_string((long long) pos) + " is not reachable from the last window";
        return false;
    }
    const int n = (int) kept;
    const bool full_win = (n == win_rows_);
    div_ready_ = false;
    m_.tp_experts()->settle_rows(win_row0_, n);
    const GdpShape& gs = g_.gdp;
    const int E = g_.n_embd;
    const int64_t cc = gs.conv_cols(), abw = (int64_t) gs.heads * (1 + gs.n);
    const size_t sf = (size_t) gs.heads * kGdpV * kGdpK;
    const int64_t from = std::max(mtp_next_, win_pos_ - 1), to = win_pos_ + n - 1;
    // draft-in-verify: the window's MTP rows are in the cache for the kept rows when every kept row but the last picked
    // the next row's token (then the MTP history is done; the last row's pick must be the next anchor, draft_begin_tp2)
    bool div_ok = div_win_ && m_.mtp(0) && (int) div_pick_.size() >= n;
    for (int i = 0; div_ok && i + 1 < n; ++i) div_ok = div_pick_[(size_t) i] == win_tok_[(size_t) i + 1];
    div_win_ = false;
    const int m = (m_.mtp(0) && from < to && !div_ok) ? (int) (to - from) : 0;
    const bool starts_hlast = (m > 0 && from == win_pos_ - 1);

    // Stage all m MTP history rows (h_last + tap[0..m-2]) into one slot so mtp_history_tp2 reads MTP weights once.
    int mslot = -1;
    int32_t* mtp_io = nullptr;
    if (m > 0) {
        mslot = (int) (mtp_stage_n_ % kStage);
        if (mtp_stage_n_ >= (uint64_t) kStage) {
            m_.tp_worker().run_pair([&] { core::window_sync::host_sync(mtp_io_ev_[0][mslot]); },
                                    [&] { core::window_sync::host_sync(mtp_io_ev_[1][mslot]); });
        }
        ++mtp_stage_n_;
        mtp_io = mtp_io_h_ + (size_t) mslot * 4 * w_.R;
        if (starts_hlast) {
            for (int i = 0; i < m; ++i) {
                mtp_io[i] = win_tok_[(size_t) i];
                mtp_io[w_.R + i] = (int32_t) (from + i);
            }
        } else {
            const int64_t off = from - win_pos_;
            for (int i = 0; i < m; ++i) {
                mtp_io[i] = win_tok_[(size_t) (off + 1 + i)];
                mtp_io[w_.R + i] = (int32_t) (from + i);
            }
        }
    }

    auto emit_body = [&](int rank, std::string& er) -> bool {
        const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
        float* rgs = rank == 0 ? gs_ : r1_.gs;
        float* rgs_win = rank == 0 ? gs_win_ : r1_.gs_win;
        float* rgconv = rank == 0 ? gconv_ : r1_.gconv;
        float* rrec_in = rank == 0 ? rec_in_ : r1_.rec_in;
        float* rrec_conv = rank == 0 ? rec_conv_ : r1_.rec_conv;
        float* rrec_ab = rank == 0 ? rec_ab_ : r1_.rec_ab;
        float* rtap = rank == 0 ? tap_ : r1_.tap;
        float* rh_last = rank == 0 ? h_last_ : r1_.h_last;
        Work& rw = rank == 0 ? w_ : r1_.w;
        if (full_win) {
            cudaMemcpyAsync(rgs, rgs_win, gs_floats_ * 4, cudaMemcpyDeviceToDevice, st);
        } else {
            gdp_scan_layers(rrec_conv, (int64_t) rw.R * cc, rrec_ab, (int64_t) rw.R * abw, abw, rgs, (int64_t) sf,
                            g_.gdp_layers(), n, gs, st);
        }
        gdp_conv_commit(rrec_in, cc, (int64_t) rw.R * cc, rgconv, g_.gdp_layers(), n, gs, st);
        if (m_.mtp(rank)) {
            if (m > 0) {
                if (starts_hlast) {
                    cudaMemcpyAsync(rw.hn, rh_last, (size_t) E * 4, cudaMemcpyDeviceToDevice, st);
                    if (m > 1) cudaMemcpyAsync(rw.hn + E, rtap, (size_t) (m - 1) * E * 4, cudaMemcpyDeviceToDevice, st);
                    if (!mtp_history_tp2(rank, rw, m, nullptr, rw.hn, er, -1)) return false;
                } else {
                    const float* h = rtap + (size_t) (from - win_pos_) * E;
                    if (!mtp_history_tp2(rank, rw, m, nullptr, h, er, -1)) return false;
                }
            }
            cudaMemcpyAsync(rh_last, rtap + (size_t) (n - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, st);
        }
        return true;
    };

    // Capture settle graphs when m == 0 or starts_hlast (no dependence on keys, pos, or tokens).
    const bool can_cap = (m == 0 || starts_hlast);
    const uint64_t skey = ((uint64_t) n << 8) | ((uint64_t) m << 1) | (uint64_t) (full_win ? 1 : 0);
    enum class SMode { Replay, Direct, Capture };
    SMode smode = !can_cap                                                        ? SMode::Direct
                  : (settle_graphs_.count(skey) && r1_.settle_graphs.count(skey)) ? SMode::Replay
                  : settle_nocapture_.count(skey) != 0                            ? SMode::Direct
                                                                                  : SMode::Capture;
    if (smode == SMode::Capture) {
        const auto cap_t0 = std::chrono::steady_clock::now();
        auto do_cap = [&](int rank, core::CapturedGraph& gr, std::string& er) -> bool {
            const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
            try {
                const bk::PdlScope pdl(true, true);
                if (!gr.begin(st, er)) return false;
                if (!emit_body(rank, er)) { std::string ig; (void) gr.end(st, ig); return false; }
                return gr.end(st, er);
            } catch (const std::exception& e) { er = e.what(); return false; }
        };
        core::CapturedGraph gr0, gr1;
        bool cap0 = false, cap1 = false;
        std::string e0, e1;
        m_.tp_worker().run_pair([&] { cap0 = do_cap(0, gr0, e0); }, [&] { cap1 = do_cap(1, gr1, e1); });
        capture_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cap_t0).count();
        if (cap0 && cap1) {
            settle_graphs_.emplace(skey, std::move(gr0));
            r1_.settle_graphs.emplace(skey, std::move(gr1));
            smode = SMode::Replay;
        } else {
            (void) cudaGetLastError();
            m_.tp_worker().run([&] { (void) cudaGetLastError(); });
            settle_nocapture_.insert(skey);
            smode = SMode::Direct;
        }
    }

    auto run_settle = [&](int rank, std::string& er) -> bool {
        const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
        Work& rw = rank == 0 ? w_ : r1_.w;
        if (m > 0) {
            cudaMemcpyAsync(rw.io, mtp_io, (size_t) 2 * rw.R * sizeof(int32_t), cudaMemcpyHostToDevice, st);
            cudaEventRecord(mtp_io_ev_[rank][mslot], st);
        }
        const bk::PdlScope pdl(true, true);
        if (smode == SMode::Replay) {
            auto& smap = rank == 0 ? settle_graphs_ : r1_.settle_graphs;
            return smap.at(skey).launch(st, er);
        }
        return emit_body(rank, er);
    };
    bool ok0 = false, ok1 = false;
    std::string e0, e1;
    m_.tp_worker().run_pair([&] { ok0 = run_settle(0, e0); }, [&] { ok1 = run_settle(1, e1); });
    if (!ok0 || !ok1) {
        err = !ok0 ? e0 : e1;
        return false;
    }
    if (m_.mtp(0)) mtp_next_ = to;
    if (div_ok && n - 1 == div_a_) div_ready_ = true, div_pos_ = pos, div_anchor_ = div_pick_[(size_t) n - 1];
    win_pos_ = pos;
    win_rows_ = 0;
    return true;
}

void Session::gdp_tp2(int rank, Work& w, const BlockWeights& b, int rows, bool window, bool xq) {
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
    const GdpShape& s = g_.gdp;
    const int E = g_.n_embd;
    const int64_t cc = s.conv_cols(), abw = (int64_t) s.heads * (1 + s.n), P = b.gdp.in.rows;
    const size_t sf = (size_t) s.heads * kGdpV * kGdpK;
    if (!xq) bk::native_quantize_q8_1(w.xa, w.xq, (int) b.gdp.in.K, rows, st);
    mx8_tp2(b.gdp.in, w, w.xq, rows, w.proj, st);
    const bool batch = !segs_.empty();
    float* rrec_ab = rank == 0 ? rec_ab_ : r1_.rec_ab;
    float* ab = (window && !batch) ? rrec_ab + (size_t) b.state * w.R * abw : w.ab;
    const int64_t lab = window ? abw : abw + (int64_t) s.heads * s.rec_n();
    bk::bf16_gemv_fp32_mmvf_multi(w.xa, E, b.gdp.ab.w, ab, lab, E, abw, rows, st);
    float* rgs = rank == 0 ? gs_ : r1_.gs;
    float* rgs_win = rank == 0 ? gs_win_ : r1_.gs_win;
    float* rgconv = rank == 0 ? gconv_ : r1_.gconv;
    float* st_ptr = rgs + (size_t) b.state * sf;
    float* cst = rgconv + (size_t) b.state * (s.conv - 1) * cc;
    if (window) {
        if (batch) {
            const GdpOff off{(int64_t) b.state * (s.conv - 1) * cc, (int64_t) b.state * w_.R * cc,
                             (int64_t) b.state * w_.R * abw, (int64_t) b.state * (int64_t) sf};
            const int nseg = (int) segs_.size();
            gdp_conv_prep_segs(w.proj, P, b.gdp.conv, rows, s, w.ab, abw, b.gdp.a_log, b.gdp.dt_bias,
                               m_.batch(rank).gseg, nseg, off, st);
            gdp_scan_segs(abw, s, w.go, m_.batch(rank).gseg, nseg, off, st);
        } else {
            float* in = (rank == 0 ? rec_in_ : r1_.rec_in) + (size_t) b.state * w.R * cc;
            float* conv = (rank == 0 ? rec_conv_ : r1_.rec_conv) + (size_t) b.state * w.R * cc;
            gdp_conv_prep(w.proj, P, b.gdp.conv, cst, rows, s, conv, in, ab, abw, b.gdp.a_log, b.gdp.dt_bias, st);
            gdp_scan(conv, ab, abw, st_ptr, rgs_win + (size_t) b.state * sf, rows, s, w.go, st);
        }
    } else {
        gdp_conv_prep(w.proj, P, b.gdp.conv, cst, rows, s, w.conv, nullptr, ab, lab, b.gdp.a_log, b.gdp.dt_bias, st);
        gdp_conv_commit(w.proj, P, 0, cst, 1, rows, s, st);
        gdp_gram(w.conv, cc, ab, lab, rows, s, st);
        gdp_scan_prompt(w.conv, cc, ab, lab, st_ptr, st_ptr, rows, s, w.go, st);
    }
    gdp_gate_norm(w.go, w.proj + cc, P, b.gdp.norm, g_.rms_eps, rows, s, nullptr, w.xq, GdpCodes::Q8_1, st);
    mx8_tp2(b.gdp.out, w, w.xq, rows, w.upd, st);
}

const SdsaCache& Session::seg_cache_tp2(int rank, const Seg& sg, int state) const {
    if (rank == 0) return state == kMtpState ? sg.s->mtp_cache_ : sg.s->caches_[(size_t) state];
    return state == kMtpState ? sg.s->r1_.mtp_cache : sg.s->r1_.caches[(size_t) state];
}

void Session::sdsa_keys_tp2(int rank, Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows,
                            const int32_t* pos, bool keys_only, bool xq, int state) {
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
    const int E = g_.n_embd;
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows, kwr = s.idx_kw.rows;
    const int H = keys_only ? 0 : g_.idx_heads;
    if (!xq) bk::native_quantize_q8_1(x, w.xq, (int) s.qkv.K, rows, st);
    mx8_tp2(s.qkv, w, w.xq, rows, w.proj, st);
    bk::bf16_gemv_fp32_mmvf_multi(x, E, s.idx_kw.w, w.kw, kwr, E, kwr, rows, st);
    if (!keys_only) {
        bk::layernorm_rows(x, s.q_norm, s.q_norm_b, rows, E, g_.idx_eps, w.xln, st);
        bk::native_quantize_q8_1(w.xln, w.xq, (int) s.idx_q.K, rows, st);
        mx8_tp2(s.idx_q, w, w.xq, rows, w.iq, st);
    }
    const float head_scale = 1.0f / (std::sqrt((float) g_.idx_dim) * std::sqrt((float) g_.idx_heads));
    auto keys_of_rows = [&](const SdsaCache& sc, int r0, int n) {
        kv_store(w.proj + (size_t) r0 * ld + qd, w.proj + (size_t) r0 * ld + qd + g_.head_dim, ld, pos + r0, n, sc, st);
        idx_prepare(w.iq + (size_t) r0 * g_.idx_heads * g_.idx_dim, w.kw + (size_t) r0 * kwr, kwr, s.k_norm, s.k_norm_b,
                    g_.idx_eps, pos + r0, n, H, head_scale, sc, w.qf + (size_t) r0 * g_.idx_heads * g_.idx_dim,
                    w.qw + (size_t) r0 * g_.idx_heads, st);
    };
    if (segs_.empty() || state == -1) keys_of_rows(c, 0, rows);
    else
        for (const Seg& sg : segs_) keys_of_rows(seg_cache_tp2(rank, sg, state), sg.row0, sg.rows);
}

void Session::sdsa_tp2(int rank, Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows,
                       const int32_t* pos, int64_t keys, float* out, bool xq, int state, const bk::TpSync* barrier) {
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
    sdsa_keys_tp2(rank, w, s, c, x, rows, pos, false, xq, state);
    const int64_t ld = s.qkv.rows;
    const int H = g_.idx_heads;
    const float scale = 1.0f / std::sqrt((float) g_.head_dim);
    const size_t q8_row_bytes = (size_t) g_.n_head * (size_t) (g_.head_dim / 32) * 36;
    if (segs_.empty() || state == -1) {
        const int pass = (int) std::max<int64_t>(1, std::min<int64_t>(w.pass, w.score_cap / std::max<int64_t>(keys, 1)));
        for (int r0 = 0; r0 < rows; r0 += pass) {
            const int n = std::min(pass, rows - r0);
            idx_scores(w.qf + (size_t) r0 * H * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0, n, H, g_.top_k, c, keys,
                       w.scores, keys, st);
            idx_topk(w.scores, keys, pos + r0, n, g_.top_k, keys, w.sel, w.top_scr, st);
            if (r0 == 0 && c.pages && keys > c.resident && barrier) tp_barrier(*barrier, st);
            sdsa_attend_q8_1(w.proj + (size_t) r0 * ld, ld, pos + r0, w.sel, n, g_.n_head, g_.top_k, scale, c, keys,
                             w.attn_scr, static_cast<uint8_t*>(w.xq) + (size_t) r0 * q8_row_bytes, st);
        }
    } else {
        int64_t most = 1;
        bool any_paged = false;
        for (const Seg& sg : segs_) {
            const SdsaCache& sc = seg_cache_tp2(rank, sg, state);
            any_paged = any_paged || (sc.pages && sg.keys > sc.resident);
            idx_scores(w.qf + (size_t) sg.row0 * H * g_.idx_dim, w.qw + (size_t) sg.row0 * H, pos + sg.row0, sg.rows, H, g_.top_k,
                       sc, sg.keys, w.scores, sg.keys, st);
            idx_topk(w.scores, sg.keys, pos + sg.row0, sg.rows, g_.top_k, sg.keys, w.sel + (size_t) sg.row0 * g_.top_k, w.top_scr,
                     st);
            most = std::max(most, sg.keys);
        }
        if (any_paged && barrier) tp_barrier(*barrier, st);
        if (any_paged) {
            for (const Seg& sg : segs_) {
                const SdsaCache& sc = seg_cache_tp2(rank, sg, state);
                sdsa_attend_q8_1(w.proj + (size_t) sg.row0 * ld, ld, pos + sg.row0, w.sel + (size_t) sg.row0 * g_.top_k,
                                 sg.rows, g_.n_head, g_.top_k, scale, sc, sg.keys, w.attn_scr,
                                 static_cast<uint8_t*>(w.xq) + (size_t) sg.row0 * q8_row_bytes, st);
            }
        } else {
            const SdsaCache& c0 = seg_cache_tp2(rank, segs_[0], state);
            sdsa_attend_q8_1(w.proj, ld, pos, w.sel, rows, g_.n_head, g_.top_k, scale, c0, most, w.attn_scr, w.xq, st,
                             m_.batch(rank).row_kv + (size_t) (state == kMtpState ? g_.sdsa_layers() : state) * kBatchCap);
        }
    }
    mx8_tp2(s.out, w, w.xq, rows, out, st);
}

void Session::shared_expert_tp2(int rank, Work& w, const MoeWeights& mw, const float* x, int rows, float* out, bool xq) {
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
    if (!xq) bk::native_quantize_q8_1(x, w.xq, (int) mw.sh_up.K, rows, st);
    const void* hq = up_relu2_q8(mw.sh_up, w, rows, g_.clamp, st);
    mx8_tp2(mw.sh_down, w, hq, rows, out, st);
}

void Session::moe_local_tp2(int rank, Work& w, const MoeWeights& mw, int rows, cudaStream_t st) {
    const int LT = g_.n_latent, k = g_.n_used;
    TpExpertStore& ex = *m_.tp_experts();
    if (rows <= kSoloRows && k == 10 && g_.n_expert == 512 && LT == 768) {   // moe_plan_q8 takes 1..32 rows
        moe_plan_q8(w.ids, rows, ex.tab(rank, mw.layer), w.lat, w.exq, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst,
                    w.ex_tok, st);
    } else {
        bk::native_quantize_q8_1(w.lat, w.exq, LT, rows, st);
        bk::moe_plan(w.ids, rows, k, g_.n_expert, ex.tab(rank, mw.layer), w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst,
                     w.ex_tok, st);
    }
    bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, LT, g_.n_ff_exp);
    bk::native_expert_gateless(L, g_.clamp);
    L.colmajor_down = ex.sparse_down();
    const int pairs = rows * k;
    bk::native_expert_grouped(L, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, std::min(pairs, g_.n_expert), pairs,
                              w.exq, w.ex_scr, w.ex_rows, st);
}

void Session::body_tp2(int rank, Work& w, int rows, int head, int64_t keys, bool window, int only_block,
                       bool use_vhead) {
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
    const cudaStream_t side = rank == 0 ? side_ : r1_.side;
    const cudaEvent_t fork_ev = rank == 0 ? fork_ev_ : r1_.fork_ev;
    const cudaEvent_t join_ev = rank == 0 ? join_ev_ : r1_.join_ev;
    const auto& caches = rank == 0 ? caches_ : r1_.caches;
    const bk::TpSync& sync = m_.tp_dec(rank);
    TpExpertStore* tp_ex = m_.tp_experts();
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used, V = g_.n_vocab;
    const float eps = g_.rms_eps;
    const int32_t* pos = w.io + w.R;

    const auto& blocks = m_.blocks(rank);
    const size_t first = only_block < 0 ? 0 : (size_t) only_block;
    const size_t end = only_block < 0 ? blocks.size() : first + 1;
    auto block_reads = [&](size_t idx, StreamRead (&rd)[2]) -> int {
        if (only_block >= 0 && idx >= end) return 0;
        if (idx >= blocks.size()) {
            rd[0] = {m_.readout(rank), m_.output_norm(rank), w.hn, nullptr};
            return 1;
        }
        const BlockWeights& nb = blocks[idx];
        if (nb.b.kind == Kind::Mlp) { rd[0] = {nb.ffn.read, nb.ffn_norm, w.xf, w.xq}; return 1; }
        if (nb.moe.layer >= 0) {
            rd[0] = {nb.moe.read, nb.moe.norm, w.xr, nullptr};
            rd[1] = {nb.attn.read, nb.attn_norm, w.xa, w.xq};
            return 2;
        }
        rd[0] = {nb.attn.read, nb.attn_norm, w.xa, w.xq};
        return 1;
    };
    {
        StreamRead rd[2];
        const int nr = block_reads(first, rd);
        if (nr > 0) stream_step(w.streams, nullptr, nullptr, nullptr, nullptr, g_.max_forget, rd, nr, eps, rows, E, st);
    }

    for (size_t bi = first; bi < end; ++bi) {
        const BlockWeights& b = blocks[bi];
        if (b.b.kind == Kind::Mlp) {
            const void* hq = up_relu2_q8(b.up, w, rows, g_.clamp, st);
            mx8_tp2(b.down, w, hq, rows, w.upd, st);
            StreamRead nrd[2];
            const int nn = block_reads(bi + 1, nrd);
            tp_ar_stream_step(w.streams, w.upd, nullptr, b.ffn.write, b.ffn.retain, g_.max_forget, nrd, nn, eps, rows,
                              E, sync, st);
            continue;
        }
        if (b.moe.layer >= 0) {
            bk::RouterArgs ra;
            ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale,
            ra.gate = bk::RouterGate::Sigmoid;
            const auto xr_bits = reinterpret_cast<uintptr_t>(w.xr);
            if ((rows == 16 || rows == 32) && k == 10 && LT == 768 && E == 3072 && g_.n_expert == 512 &&
                !(xr_bits & 7u) && !(reinterpret_cast<uintptr_t>(b.moe.lat_down.w) & 3u)) {
                // Wide windows: mmvf_multi(router) + fused router_select_latent matches mmvf_pair bits so 16/32-row
                // verify stays bit-exact with 1-row decode while fusing top-10 selection with lat_down.
                bk::bf16_gemv_fp32_mmvf_multi(w.xr, E, b.moe.router.w, w.rlog, g_.n_expert, E, g_.n_expert, rows, st);
                bk::router_select_latent(w.rlog, b.moe.bias, rows, ra.weight_scale, w.ids, w.rw, w.xr, b.moe.lat_down.w,
                                         w.lat, st);
            } else {
                // Fused x-stationary router + lat_down in one launch (reads w.xr once, removes fork/join overhead).
                bk::bf16_gemv_fp32_mmvf_pair(w.xr, E, b.moe.router.w, w.rlog, g_.n_expert, g_.n_expert, b.moe.lat_down.w,
                                             w.lat, LT, LT, E, rows, st);
                bk::router_select(w.rlog, b.moe.bias, rows, ra, w.ids, w.rw, st);
            }
            cudaEventRecord(fork_ev, st);
            cudaStreamWaitEvent(side, fork_ev, 0);
            if (rank == 0 && tp_ex->off_card()) {
                tp_ex->ring_r0(b.moe.layer, rows, w.lat, w.ids, side);
                tp_ex->log_ids_r0(b.moe.layer, rows, w.ids, side);
            }
            {
                const bk::PdlScope pdl(true, true);
                moe_local_tp2(rank, w, b.moe, rows, side);
            }
            // Record done_ev on side stream right after moe_local (before latent AR / lat_up, which do not read expert slots).
            if (tp_ex->off_card()) tp_ex->mark_done(rank, b.moe.layer, side);
            // Fused CPU doorbell wait + host-row merge + latent combine + P2P all-reduce + RMSNorm -> w.latn [rows][LT],
            // then K-split lat_up -> w.routed: all on `side` over dedicated `tp_lat` sync, overlapped with
            // gdp/sdsa + attn AR + sh_up + sh_down on `st`. Keep lat_up (and sh_up below) non-PDL after the two
            // concurrent spinning AR kernels so neither can fill all SMs with pdl_wait() blocks while the other spins.
            {
                const bk::PdlScope pdl(false);
                const auto db = (rank == 0 && tp_ex->off_card()) ? tp_ex->doorbell_r0() : TpExpertStore::DoorbellR0{};
                const int half_lt = LT / 2;
                tp_latent_merge_allreduce_norm(w.ex_rows, w.rw, w.ids, tp_ex->own_mask(rank, b.moe.layer), rows, k, LT,
                                               b.moe.lat_norm, eps, w.latn,
                                               db.bell ? tp_ex->ring_tab_r0(b.moe.layer) : nullptr, db.host_rows,
                                               db.bell, db.seq, m_.tp_lat(rank), side);
                bk::bf16_gemv_fp32_mmvf_multi(w.latn + rank * half_lt, LT, b.moe.lat_up.w, w.routed, E, half_lt, E,
                                              rows, side);
            }
            cudaEventRecord(join_ev, side);
        }

        if (b.b.kind == Kind::Gdp) gdp_tp2(rank, w, b, rows, window, true);
        else sdsa_tp2(rank, w, b.sdsa, caches[(size_t) b.state], w.xa, rows, pos, keys, w.upd, true, b.state, &sync);

        if (b.moe.layer < 0) {
            StreamRead nrd[2];
            const int nn = block_reads(bi + 1, nrd);
            tp_ar_stream_step(w.streams, w.upd, nullptr, b.attn.write, b.attn.retain, g_.max_forget, nrd, nn, eps, rows,
                              E, sync, st);
            continue;
        }
        const StreamRead ffn_rd{b.ffn.read, b.ffn_norm, w.xf, w.xq};
        tp_ar_stream_step(w.streams, w.upd, nullptr, b.attn.write, b.attn.retain, g_.max_forget, &ffn_rd, 1, eps, rows,
                          E, sync, st);
        {
            const bk::PdlScope sh_pdl(true, true);
            shared_expert_tp2(rank, w, b.moe, w.xf, rows, w.upd, true);
        }
        cudaStreamWaitEvent(st, join_ev, 0);
        StreamRead nrd[2];
        const int nn = block_reads(bi + 1, nrd);
        tp_ar_stream_step(w.streams, w.upd, w.routed, b.ffn.write, b.ffn.retain, g_.max_forget, nrd, nn, eps, rows, E,
                          sync, st);
    }

    if (only_block >= 0) return;
    if (!segs_.empty()) {
        for (const Seg& sg : segs_) {
            float* dst_tap = rank == 0 ? sg.s->tap_ : sg.s->r1_.tap;
            cudaMemcpyAsync(dst_tap, w.hn + (size_t) sg.row0 * E, (size_t) sg.rows * E * 4, cudaMemcpyDeviceToDevice, st);
        }
        if (head > 0) {
            BatchScratch& b0 = m_.batch(0);
            BatchScratch& b1 = m_.batch(1);
            const int r0 = (int) m_.head(0).rows;
            const int r1 = (int) m_.head(1).rows;
            const bool hs = b0.r0_logits != nullptr;
            bk::native_quantize_q8_1(w.hn, w.xq, E, rows, st);
            if (rank == 0) {
                if (hs) mx8_tp2(m_.head(0), w, w.xq, rows, b0.r0_logits, st);
                else bk::native_mxfp8_mmvq_strided(m_.head(0).w, w.xq, b0.logits, E, r0, V, rows, st);
            } else {
                mx8_tp2(m_.head(1), w, w.xq, rows, b1.logits, st);
            }
            for (int row0 = 0; row0 < rows; row0 += bk::TpSync::kHeadMaxT) {
                const int n = std::min(bk::TpSync::kHeadMaxT, rows - row0);
                if (rank == 0) {
                    bk::tp_head_finish(b0.logits + (size_t) row0 * V, pick_,
                                       b0.r1_logits_dev0 ? b0.r1_logits_dev0 + (size_t) row0 * r1 : nullptr,
                                       b0.keep0_d, n, r0, V, sync, st, hs,
                                       hs ? b0.r0_logits + (size_t) row0 * r0 : nullptr);
                } else {
                    float* peer_dst = m_.tp_link() == bk::TpLink::P2P
                                          ? (hs ? b0.logits + (size_t) row0 * V : b0.logits + (size_t) row0 * V + r0)
                                          : b0.r1_logits_dev1 + (size_t) row0 * r1;
                    const int ld_dst = m_.tp_link() == bk::TpLink::P2P ? V : r1;
                    bk::tp_head_push(b1.logits + (size_t) row0 * r1, peer_dst, b1.keep0_d, n, r0, r1, ld_dst, sync, st, hs);
                }
            }
        }
        return;
    }
    float* rtap = rank == 0 ? tap_ : r1_.tap;
    if (window) cudaMemcpyAsync(rtap, w.hn, (size_t) rows * E * 4, cudaMemcpyDeviceToDevice, st);
    if (head > 0) {
        const float* hx = w.hn + (size_t) (rows - head) * E;
        const int r0 = (int) m_.head(0).rows;
        const int r1 = (int) m_.head(1).rows;
        bk::native_quantize_q8_1(hx, w.xq, E, head, st);
        // use_vhead holds on both ranks or neither (forward_tp2), so both run the all-max's epoch. Each shard's cutoff
        // bounds the whole vocabulary's 64th approximate logit: the larger one spares GPU 1's lower-logit half most of
        // its rescoring and still rescores every row the whole head's top 64 can come from.
        static_assert(bk::kMxVheadMaxCols <= bk::kTpAllmaxMax, "a verify head's cutoffs fit one all-max");
        auto vhead = [&](float* y, int n, int64_t ld) {
            bk::mx_vhead_score(m_.vproxy(rank), w.xq, y, E, n, head, vhead_scr_[rank], st, nullptr, ld);
            bk::tp_allmax_f32(bk::mx_vhead_cutoffs(vhead_scr_[rank]), head, sync, st);
            bk::mx_vhead_rescore(m_.head(rank).w, w.xq, y, E, n, head, vhead_scr_[rank], st, nullptr, ld);
        };
        // striped (r0_logits_): rank 0's rows go to its own buffer, and the finish puts them at their ids in logits_
        const bool hs = r0_logits_ != nullptr;
        if (rank == 0) {
            if (use_vhead) vhead(hs ? r0_logits_ : logits_, r0, hs ? 0 : V);
            else if (hs) mx8_tp2(m_.head(0), w, w.xq, head, r0_logits_, st);
            else bk::native_mxfp8_mmvq_strided(m_.head(0).w, w.xq, logits_, E, r0, V, head, st);
            bk::tp_head_finish(logits_, pick_, r1_logits_dev0_, keep_d_[0], head, r0, V, sync, st, hs, r0_logits_);
        } else {
            if (use_vhead) vhead(r1_.logits, r1, 0);
            else mx8_tp2(m_.head(1), w, w.xq, head, r1_.logits, st);
            float* peer_dst = m_.tp_link() == bk::TpLink::P2P ? (hs ? logits_ : logits_ + r0) : r1_logits_dev1_;
            const int ld_dst = m_.tp_link() == bk::TpLink::P2P ? V : r1;
            bk::tp_head_push(r1_.logits, peer_dst, keep_d_[1], head, r0, r1, ld_dst, sync, st, hs);
        }
    }
}

bool Session::forward_tp2(const int32_t* tokens, int rows, int64_t pos0, int head, int keep_mode, std::string& err,
                          bool exact_logits, bool div, const float* embeds) {
    TpExpertStore* ex = m_.tp_experts();
    div_win_ = div_ready_ = false;
    div = div && head == rows && div_fits(rows);
    if (!ex->begin_window(stream_, r1_.stream, m_.tp_worker(), err)) return false;

    const int slot = (int) (stage_n_ % kStage);
    if (stage_n_ >= (uint64_t) kStage) {
        m_.tp_worker().run_pair([&] { core::window_sync::host_sync(stage_ev_[slot]); },
                                [&] { core::window_sync::host_sync(r1_.stage_ev[slot]); });
    }
    ++stage_n_;
    int32_t* io_slot = io_h_ + (size_t) slot * 2 * w_.R;
    for (int i = 0; i < rows; ++i) {
        io_slot[i] = tokens ? tokens[i] : 0;
        io_slot[w_.R + i] = (int32_t) (pos0 + i);
    }
    keep_h_[slot] = keep_mode;

    const int64_t keys = keys_of(pos0 + rows - 1);
    lookups_ += (int64_t) rows * g_.n_used * g_.n_moe;
    // both ranks or neither: the split head's all-max is an epoch of the pair's ring
    const bool use_vhead = head > 0 && !exact_logits && m_.vproxy(0) && m_.vproxy(1) && vhead_scr_[0] &&
                           vhead_scr_[1] && bk::mx_vhead_supported(g_.n_embd, (int) m_.head(0).rows, head) &&
                           bk::mx_vhead_supported(g_.n_embd, (int) m_.head(1).rows, head);
    const uint64_t key = ((uint64_t) keys << 17) | ((uint64_t) (div ? 1 : 0) << 16) |
                         ((uint64_t) (use_vhead ? 1 : 0) << 15) | ((uint64_t) head << 8) | (uint64_t) rows;

    // Eagerly capture each distinct kernel-instantiation shape (rows, head, vhead, div, and SDSA key-regime switches)
    // once so CUDA lazy module loading completes inside cudaStreamBeginCapture before any spinning TP=2 all-reduce runs;
    // once that exact shape has been captured, skip capturing one-off intermediate suffix lengths and head == 0 tails.
    const uint32_t warm_key = (uint32_t) (key & 0x1FFFFu) |
                              ((uint32_t) (keys > g_.top_k) << 17) |
                              ((uint32_t) (keys >= 16384) << 18) |
                              ((uint32_t) (keys >= 65536) << 19) |
                              ((uint32_t) ((int64_t) rows * keys * 4 > (32ll << 20)) << 20) |
                              ((uint32_t) (keys > m_.resident()) << 21);
    const bool skip_first = tp_warmed_.count(warm_key) != 0 && (head == 0 || (rows > m_.drafts() + 1 && rows < w_.R));
    enum class Mode { Replay, Direct, Capture };
    Mode mode = embeds ? Mode::Direct : Mode::Capture;
    if (!embeds && graphs_.count(key) && r1_.graphs.count(key)) {
        mode = Mode::Replay;
        graph_lru_[key] = ++graph_use_;
    } else if (!embeds && (nocapture_.count(key) != 0 || (skip_first && direct_.insert(key).second))) {
        mode = Mode::Direct;
    }

    // Keep VRAM bounded: prune graphs from older keys buckets, cap per-bucket cache via LRU, and retry once on OOM.
    constexpr size_t kMaxTpGraphs = 16;
    if (mode == Mode::Capture) {
        const auto cap_t0 = std::chrono::steady_clock::now();
        if (graphs_.size() >= 8) {
            bool pruned = false;
            for (auto it = graphs_.begin(); it != graphs_.end();)
                if ((it->first >> 17) != (uint64_t) keys) {
                    graph_lru_.erase(it->first);
                    it = graphs_.erase(it);
                    pruned = true;
                } else ++it;
            if (pruned)
                m_.tp_worker().run([&] {
                    for (auto it = r1_.graphs.begin(); it != r1_.graphs.end();)
                        if ((it->first >> 17) != (uint64_t) keys) it = r1_.graphs.erase(it); else ++it;
                });
        }
        if (graphs_.size() >= kMaxTpGraphs) {
            std::vector<uint64_t> evict;
            while (graphs_.size() >= kMaxTpGraphs) {
                auto best = graphs_.begin();
                uint64_t best_use = graph_lru_.count(best->first) ? graph_lru_[best->first] : 0;
                for (auto it = std::next(best); it != graphs_.end(); ++it) {
                    const uint64_t u = graph_lru_.count(it->first) ? graph_lru_[it->first] : 0;
                    if (u < best_use) { best = it; best_use = u; }
                }
                evict.push_back(best->first);
                graph_lru_.erase(best->first);
                graphs_.erase(best);
            }
            m_.tp_worker().run([&] { for (uint64_t k_ev : evict) r1_.graphs.erase(k_ev); });
        }
        auto try_cap = [&](core::CapturedGraph& gr0, core::CapturedGraph& gr1, bool& cap0, bool& cap1, std::string& e0,
                           std::string& e1) {
            auto do_cap = [&](int rank, core::CapturedGraph& gr, std::string& er) -> bool {
                const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
                Work& w = rank == 0 ? w_ : r1_.w;
                try {
                    const bk::PdlScope pdl(true, true);
                    if (!gr.begin(st, er)) return false;
                    embed_streams(m_.embedding(), w.io, rows, g_.n_embd, w.streams, st);
                    body_tp2(rank, w, rows, head, keys, true, -1, use_vhead);
                    if (div) div_rows_tp2(rank, w, rows, keys);
                    return gr.end(st, er, core::CapturedGraph::Priority::Captured);
                } catch (const std::exception& e) { er = e.what(); return false; }
            };
            m_.tp_worker().run_pair([&] { cap0 = do_cap(0, gr0, e0); }, [&] { cap1 = do_cap(1, gr1, e1); });
        };
        core::CapturedGraph gr0, gr1;
        bool cap0 = false, cap1 = false;
        std::string e0, e1;
        try_cap(gr0, gr1, cap0, cap1, e0, e1);
        const auto is_oom = [&] {
            return (!cap0 && gr0.status() == cudaErrorMemoryAllocation) || (!cap1 && gr1.status() == cudaErrorMemoryAllocation);
        };
        if (!(cap0 && cap1) && is_oom() && !graphs_.empty()) {
            (void) cudaGetLastError();
            m_.tp_worker().run([&] { (void) cudaGetLastError(); r1_.graphs.clear(); });
            graphs_.clear();
            graph_lru_.clear();
            gr0 = {}; gr1 = {}; e0.clear(); e1.clear();
            try_cap(gr0, gr1, cap0, cap1, e0, e1);
        }
        capture_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cap_t0).count();
        if (cap0 && cap1) {
            tp_warmed_.insert(warm_key);
            graphs_.emplace(key, std::move(gr0));
            r1_.graphs.emplace(key, std::move(gr1));
            graph_lru_[key] = ++graph_use_;
            mode = Mode::Replay;
        } else if (is_oom()) {
            (void) cudaGetLastError();
            m_.tp_worker().run([&] { (void) cudaGetLastError(); r1_.graphs.clear(); });
            graphs_.clear();
            graph_lru_.clear();
            nocapture_.insert(key);
            mode = Mode::Direct;
        } else { err = !cap0 ? e0 : e1; return false; }
    }
    if (mode == Mode::Direct) window_cold_ = true;

    bool ok0 = false, ok1 = false;
    std::string e0, e1;
    auto run_rank = [&](int rank, std::string& er) -> bool {
        const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
        Work& w = rank == 0 ? w_ : r1_.w;
        cudaEvent_t& sev = rank == 0 ? stage_ev_[slot] : r1_.stage_ev[slot];
        cudaMemcpyAsync(w.io, io_slot, (size_t) 2 * w.R * 4, cudaMemcpyHostToDevice, st);
        if (head > 0) cudaMemcpyAsync(keep_d_[rank], keep_h_ + slot, sizeof(int32_t), cudaMemcpyHostToDevice, st);
        cudaEventRecord(sev, st);
        if (!m_.tp_gate().arrive(rank)) { er = "tensor-mode launch gate aborted"; return false; }
        try {
            const bk::PdlScope pdl(true, true);
            if (mode == Mode::Replay) {
                auto& gmap = rank == 0 ? graphs_ : r1_.graphs;
                if (!gmap.at(key).launch(st, er)) { m_.tp_abort_all(); return false; }
            } else {
                if (embeds) {
                    cudaMemcpyAsync(w.hn, embeds, (size_t) rows * g_.n_embd * 4, cudaMemcpyHostToDevice, st);
                    replicate_streams(w.hn, rows, g_.n_embd, w.streams, st);
                } else embed_streams(m_.embedding(), w.io, rows, g_.n_embd, w.streams, st);
                body_tp2(rank, w, rows, head, keys, true, -1, use_vhead);
                if (div) div_rows_tp2(rank, w, rows, keys);
            }
        } catch (const std::exception& e) { m_.tp_abort_all(); er = e.what(); return false; }
        if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
            m_.tp_abort_all();
            er = std::string("CUDA: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    };
    m_.tp_worker().run_pair([&] { ok0 = run_rank(0, e0); }, [&] { ok1 = run_rank(1, e1); });
    // Both ranks have launched before issue_copies binds rank 1 copy stream waits to done_ev[1][l].
    ex->issue_copies(m_.tp_worker());
    ex->end_window_r0(rows, stream_);
    if (!ok0 || !ok1) {
        m_.tp_recover_or_exit(2000);
        err = !ok0 ? e0 : e1;
        return false;
    }

    head_full_ = (head == 0 || keep_mode == 0);
    head_exact_ = (head == 0 || !use_vhead);
    last_tp_greedy_ = (head > 0 && keep_mode == 1);
    win_pos_ = pos0, win_rows_ = rows, win_row0_ = 0;
    win_tok_.assign(tokens ? tokens : nullptr, tokens ? tokens + rows : nullptr);
    if (!tokens) win_tok_.assign((size_t) rows, g_.img_token);
    return !ex->failed(err);
}

}  // namespace basalt::models::mistral5
