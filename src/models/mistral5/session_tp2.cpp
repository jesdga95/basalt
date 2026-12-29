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
#include "basalt/platform/clock.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

namespace {

std::vector<uint64_t> tp_cell_sizes(const Geometry& g, KvFmt kv, bool mtp) {
    std::vector<uint64_t> per;
    for (int i = 0; i < g.sdsa_layers(); ++i) per.insert(per.end(), {(uint64_t) kv_row_bytes(kv), (uint64_t) kIdxRowBytes});
    if (mtp) per.insert(per.end(), {(uint64_t) kv_row_bytes(KvFmt::Bf16), (uint64_t) kIdxRowBytes});
    return per;
}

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

}  // namespace

void mx8_tp2(const Mx8& m, const Work& w, const void* xq, int rows, float* y, cudaStream_t st) {
    if (rows == 32 && bk::native_mxfp8_full32(m.w, xq, y, (int) m.K, (int) m.rows, m.paired, w.scores,
                                              (size_t) w.score_cap * sizeof(float), st))
        return;
    if (m.paired && rows > 32) throw std::runtime_error("mistral5: paired mx8_tp2 exceeds 32 rows");
    if (m.paired) bk::native_mxfp8_paired_mmvq(m.w, xq, y, (int) m.K, rows, st);
    else bk::native_mxfp8_mmvq(m.w, xq, y, (int) m.K, (int) m.rows, rows, st);
}

namespace {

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
    const auto sizes = tp_cell_sizes(g_, m_.kv_fmt(), mtp);
    const int R = w_.R;   // the verification window's rows (both cards' scratch have as many)
    const uint64_t fixed_b = tp_fixed_bytes(g_, mtp, R);
    gs_floats_ = (size_t) g_.gdp_layers() * g_.gdp.heads * kGdpV * kGdpK;
    lp_ = m_.batch(0).lp;

    auto init_kv_fixed = [&](int rank, core::PooledKv& pk, int64_t& cs, uint8_t*& cells, int64_t& idx_cs,
                             uint8_t*& idx_cells, std::vector<uint8_t*>& kv_layers, std::vector<int64_t>& kv_layer_cs,
                             std::vector<SdsaCache>& caches, SdsaCache& mtp_cache, Drafts& ds, float*& gs, float*& gs_win,
                             float*& gconv, float*& rec_in, float*& rec_conv, float*& rec_ab, float*& tap, float*& h_last,
                             int32_t*& pick, cudaEvent_t (&sev)[kStage], std::string& er) -> bool {
        for (cudaEvent_t& e : sev)
            if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) { er = "cannot create stage event"; return false; }
        if (m_.kv_host_vmm()) {
            const int n_kv = g_.sdsa_layers() + (mtp ? 1 : 0);
            std::vector<uint64_t> idx_per((size_t) n_kv, (uint64_t) kIdxRowBytes);
            kv_layers.clear();
            kv_layer_cs.clear();
            kv_layers.reserve((size_t) n_kv);
            kv_layer_cs.reserve((size_t) n_kv);
            if (rank == 0) {
                // Map the shared host-VMM KV ranges only into the pair's two GPUs (and host).
                const std::vector<int> host_devs = {m_.device(0), m_.device(1)};
                for (int i = 0; i < n_kv; ++i) {
                    const KvFmt fmt = (mtp && i == g_.sdsa_layers()) ? KvFmt::Bf16 : m_.kv_fmt();
                    const uint64_t row_b = (uint64_t) kv_row_bytes(fmt);
                    uint8_t* p = (uint8_t*) pk.add(row_b, m_.context(), er, /*host_vmm=*/true, /*all_devices=*/true,
                                                   &host_devs);
                    if (!p) return false;
                    kv_layers.push_back(p);
                    kv_layer_cs.push_back((int64_t) row_b);
                }
            } else {
                // Rank 1 aliases Rank 0's immutable host-VMM pointers; r1_.pk owns only Rank 1's VRAM idx_cells and fixed state.
                kv_layers = kv_layers_;
                kv_layer_cs = kv_layer_cs_;
            }
            std::vector<void*> idx_at;
            idx_cs = pk.add_cells(idx_per, m_.context(), idx_at, er, /*host_vmm=*/false);
            if (idx_cs == 0) return false;
            cs = kv_layer_cs[0];
            cells = kv_layers[0];
            idx_cells = (uint8_t*) *std::min_element(idx_at.begin(), idx_at.end());
            const size_t tag_bytes = kv_tail_tag_bytes();
            size_t data_bytes = 0;
            for (int i = 0; i < n_kv; ++i) {
                const KvFmt fmt = (mtp && i == g_.sdsa_layers()) ? KvFmt::Bf16 : m_.kv_fmt();
                data_bytes += kv_tail_data_bytes(fmt);
            }
            const size_t all_tag_bytes = (size_t) n_kv * tag_bytes;
            tail_data_bytes_ = data_bytes;
            tail_bytes_ = data_bytes + all_tag_bytes;
            // Allocate per-slot 4-way VRAM tail caches lazily in ensure_tail_tp2 so idle slots leave VRAM for experts.
            caches.assign((size_t) g_.sdsa_layers(), SdsaCache{});
            for (size_t i = 0; i < caches.size(); ++i)
                caches[i] = SdsaCache{kv_layers[i], (uint8_t*) idx_at[i], m_.kv_fmt(), kv_layer_cs[i], idx_cs, nullptr, nullptr};
            if (mtp)
                mtp_cache = SdsaCache{kv_layers[caches.size()], (uint8_t*) idx_at[caches.size()],
                                      KvFmt::Bf16, kv_layer_cs[caches.size()], idx_cs, nullptr, nullptr};
        } else {
            std::vector<void*> at;
            cs = pk.add_cells(sizes, m_.context(), at, er);
            if (cs == 0) return false;
            cells = (uint8_t*) *std::min_element(at.begin(), at.end());
            idx_cs = 0;
            idx_cells = nullptr;
            kv_layers.clear();
            kv_layer_cs.clear();
            caches.assign((size_t) g_.sdsa_layers(), SdsaCache{});
            for (size_t i = 0; i < caches.size(); ++i) caches[i] = SdsaCache{(uint8_t*) at[2 * i], (uint8_t*) at[2 * i + 1], m_.kv_fmt(), cs};
            if (mtp) mtp_cache = SdsaCache{(uint8_t*) at[2 * caches.size()], (uint8_t*) at[2 * caches.size() + 1], KvFmt::Bf16, cs};
        }
        uint8_t* fixed = (uint8_t*) pk.add_fixed(fixed_b, er);
        if (!fixed) return false;
        TpBump b{fixed, 0};
        TpOwn o;
        lay_tp_own(o, g_, R, b);
        if (mtp) {
            const Drafts& d = m_.batch(rank).draft;
            ds.w = d.w, ds.hin = d.hin, ds.cat = d.cat, ds.x = d.x, ds.res = d.res, ds.logits = d.logits,
            ds.lp_scr = d.lp_scr, ds.screen = d.screen;
            // The batched screen also accommodates the single-row partial used by the fallback.
            if (m_.batch(rank).dr.screen) ds.screen = m_.batch(rank).dr.screen;
            lay_tp_draft_own(ds, b);
        }
        gs = o.gs, gs_win = o.gs_win, gconv = o.gconv, rec_in = o.rec_in, rec_conv = o.rec_conv, rec_ab = o.rec_ab;
        tap = o.tap, h_last = o.h_last, pick = o.pick;
        return true;
    };

    // Rank 0 logits_ via cudaMalloc (not VMM PooledKv) so Rank 1 P2P writes into logits_ + r0 succeed.
    if (!init_kv_fixed(0, pk_, cs_, cells_, idx_cs_, idx_cells_, kv_layers_, kv_layer_cs_, caches_, mtp_cache_, ds_,
                       gs_, gs_win_, gconv_, rec_in_, rec_conv_, rec_ab_, tap_, h_last_, pick_, stage_ev_, err))
        return false;
    bool ok0 = true;
    const bool shared_buf = m_.batch_rows() > 0;
    const size_t vhs = (!shared_buf && m_.vproxy(0) && m_.vproxy(1)) ? bk::mx_vhead_scratch_bytes() : 0;
    logits_ = shared_buf ? m_.batch(0).logits : (float*) alloc((size_t) R * (size_t) g_.n_vocab * sizeof(float), ok0);
    if (shared_buf) r0_logits_ = m_.batch(0).r0_logits;
    else if (bk::tp_head_striped(g_.n_vocab)) r0_logits_ = (float*) alloc((size_t) R * (size_t) m_.head(0).rows * 4, ok0);
    keep_d_[0] = (int32_t*) alloc(sizeof(int32_t), ok0);
    div_d_[0] = (int32_t*) alloc(4 * sizeof(int32_t), ok0);
    if (shared_buf) {
        vhead_scr_[0] = m_.batch(0).tp_vhead_scr;
    } else if (vhs > 0) {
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
        ok1 = init_kv_fixed(1, r1_.pk, cs1, r1_.cells, r1_.idx_cs, r1_.idx_cells, r1_.kv_layers, r1_.kv_layer_cs,
                            r1_.caches, r1_.mtp_cache, r1_.ds, r1_.gs, r1_.gs_win, r1_.gconv, r1_.rec_in, r1_.rec_conv,
                            r1_.rec_ab, r1_.tap, r1_.h_last, r1_.pick, r1_.stage_ev, e1);
        if (!ok1) return;
        bool mem_ok = true;
        r1_.logits = shared_buf ? m_.batch(1).r0_logits
                                : (float*) core::device_take(r1_.bufs, (size_t) R * (size_t) m_.head(1).rows * sizeof(float), mem_ok);
        keep_d_[1] = (int32_t*) core::device_take(r1_.bufs, sizeof(int32_t), mem_ok);
        div_d_[1] = (int32_t*) core::device_take(r1_.bufs, 4 * sizeof(int32_t), mem_ok);
        if (shared_buf) {
            vhead_scr_[1] = m_.batch(1).tp_vhead_scr;
        } else if (vhs > 0) {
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
    bool lent = false, rel_dc = false;
    for (int attempt = 0;; ++attempt) {
        bool ok0 = false, ok1 = false, short0 = false, short1 = false;
        std::string e0, e1;
        m_.tp_worker().run_pair([&] { ok0 = pk_.back(positions, m_.kv_pool(0), stream_, short0, e0, floor); },
                                [&] { ok1 = r1_.pk.back(positions, m_.kv_pool(1), r1_.stream, short1, e1, floor); });
        if (ok0 && ok1) break;
        if (ok0) pk_.trim(backed_, m_.kv_pool(0));
        if (ok1) m_.tp_worker().run([&] { r1_.pk.trim(backed_, m_.kv_pool(1)); });
        if (!pk_.usable() || !r1_.pk.usable()) { err = "tensor-mode caches cannot grow to " + std::to_string(positions) + ": " + (!ok0 ? e0 : e1); return false; }
        if (!rel_dc && ex->copy_bytes() > 0) {
            if (!prompt_end(err) || !ex->release_copies(stream_, r1_.stream, m_.tp_worker(), err)) return false;
            rel_dc = true; --attempt; continue;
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
    backed_ = positions;
    if (!ensure_tail_tp2(lent, err)) return false;
    if (lent) {
        std::string re;
        if (!ex->reclaim(m_.tp_worker(), re, true))
            basalt::log::warn("basalt mistral5", "tensor-mode expert reclaim kept partial copies: %s", re.c_str());
        if (!ex->prompt_begin(stream_, r1_.stream, m_.tp_worker(), err)) return false;
        m_.tp_worker().run_pair([&] { cudaStreamSynchronize(stream_); }, [&] { cudaStreamSynchronize(r1_.stream); });
    }
    return true;
}


bool Session::ensure_tail_tp2(bool& lent, std::string& err) {
    if (!m_.kv_host_vmm() || tail_buf_ != nullptr || tail_bytes_ == 0) return true;
    TpExpertStore* const ex = m_.tp_experts();
    const uint64_t floor = ex->free_floor();
    size_t free0 = 0, tot0 = 0, free1 = 0, tot1 = 0;
    bool q0 = false, q1 = false;
    m_.tp_worker().run_pair([&] { q0 = cudaMemGetInfo(&free0, &tot0) == cudaSuccess; },
                            [&] { q1 = cudaMemGetInfo(&free1, &tot1) == cudaSuccess; });
    if (!q0 || !q1) {
        (void) cudaGetLastError();
        return true;
    }
    if (free0 < floor + tail_bytes_ || free1 < floor + tail_bytes_) {
        if (ex->copy_bytes() > 0) {
            if (!lent && !prompt_end(err)) return false;
            if (!ex->release_copies(stream_, r1_.stream, m_.tp_worker(), err)) return false;
            m_.tp_worker().run_pair([&] { q0 = cudaMemGetInfo(&free0, &tot0) == cudaSuccess; }, [&] { q1 = cudaMemGetInfo(&free1, &tot1) == cudaSuccess; });
            if (!q0 || !q1) { (void) cudaGetLastError(); return true; }
        }
        if (free0 < floor + tail_bytes_ || free1 < floor + tail_bytes_) {
            if (ex->frozen()) return true;
            if (!lent) {
                if (!prompt_end(err)) return false;
                m_.tp_worker().run_pair([&] { cudaStreamSynchronize(stream_); }, [&] { cudaStreamSynchronize(r1_.stream); });
            }
            if (ex->lend(tail_bytes_, tail_bytes_, m_.tp_worker())) {
                lent = true;
                if (!ex->prompt_begin(stream_, r1_.stream, m_.tp_worker(), err)) return false;
                m_.tp_worker().run_pair([&] { cudaStreamSynchronize(stream_); }, [&] { cudaStreamSynchronize(r1_.stream); });
            }
            m_.tp_worker().run_pair([&] { q0 = cudaMemGetInfo(&free0, &tot0) == cudaSuccess; }, [&] { q1 = cudaMemGetInfo(&free1, &tot1) == cudaSuccess; });
            if (!q0 || !q1 || free0 < floor + tail_bytes_ || free1 < floor + tail_bytes_) {
                basalt::log::warn("basalt mistral5", "tensor-mode slot skipping lazy host-VMM KV tail cache (%zu MiB/card; %zu/%zu MiB free)", tail_bytes_ >> 20, free0 >> 20, free1 >> 20);
                return true;
            }
        }
    }
    m_.tp_worker().run_pair([&] { cudaStreamSynchronize(stream_); }, [&] { cudaStreamSynchronize(r1_.stream); });
    const size_t tag_bytes = kv_tail_tag_bytes();
    const size_t all_tag_bytes = tail_bytes_ - tail_data_bytes_;
    uint8_t* p0 = nullptr;
    uint8_t* p1 = nullptr;
    bool ok0 = false, ok1 = false;
    m_.tp_worker().run_pair(
        [&] {
            ok0 = cudaMalloc(&p0, tail_bytes_) == cudaSuccess &&
                  cudaMemsetAsync(p0 + tail_data_bytes_, 0xff, all_tag_bytes, stream_) == cudaSuccess &&
                  cudaStreamSynchronize(stream_) == cudaSuccess;
        },
        [&] {
            ok1 = cudaMalloc(&p1, tail_bytes_) == cudaSuccess &&
                  cudaMemsetAsync(p1 + tail_data_bytes_, 0xff, all_tag_bytes, r1_.stream) == cudaSuccess &&
                  cudaStreamSynchronize(r1_.stream) == cudaSuccess;
        });
    if (!ok0 || !ok1) {
        (void) cudaGetLastError();
        if (p0) cudaFree(p0);
        if (p1) m_.tp_worker().run([&] { (void) cudaGetLastError(); cudaFree(p1); });
        basalt::log::warn("basalt mistral5", "tensor-mode lazy host-VMM KV tail cache alloc (%zu MiB/card) failed; reading uncached",
                          tail_bytes_ >> 20);
        return true;
    }
    tail_buf_ = p0;
    r1_.tail_buf = p1;
    auto attach = [&](uint8_t* base, std::vector<SdsaCache>& caches, SdsaCache& mtp_cache) {
        size_t data_off = 0;
        for (size_t i = 0; i < caches.size(); ++i) {
            caches[i].tail_data = base + data_off;
            caches[i].tail_tags = reinterpret_cast<int32_t*>(base + tail_data_bytes_ + i * tag_bytes);
            data_off += kv_tail_data_bytes(m_.kv_fmt());
        }
        if (mtp_cache.kv) {
            mtp_cache.tail_data = base + data_off;
            mtp_cache.tail_tags = reinterpret_cast<int32_t*>(base + tail_data_bytes_ + caches.size() * tag_bytes);
        }
    };
    attach(tail_buf_, caches_, mtp_cache_);
    attach(r1_.tail_buf, r1_.caches, r1_.mtp_cache);
    // Solo graphs (forward, draft, settle) bake tail_data/tail_tags; batch graphs read staged tables and stay valid.
    graphs_.clear();
    graph_lru_.clear();
    ds_.graphs.clear();
    settle_graphs_.clear();
    m_.tp_worker().run([&] { r1_.graphs.clear(); r1_.ds.graphs.clear(); r1_.settle_graphs.clear(); });
    return true;
}

void Session::free_tail_tp2() {
    if (!tail_buf_ && !r1_.tail_buf) return;
    auto detach = [](std::vector<SdsaCache>& caches, SdsaCache& mtp_cache) {
        for (SdsaCache& c : caches) { c.tail_data = nullptr; c.tail_tags = nullptr; }
        mtp_cache.tail_data = nullptr;
        mtp_cache.tail_tags = nullptr;
    };
    if (m_.tp_worker().active() && r1_.tail_buf) {
        m_.tp_worker().run_pair(
            [this] { if (stream_) cudaStreamSynchronize(stream_); },
            [this] {
                if (r1_.stream) cudaStreamSynchronize(r1_.stream);
                cudaFree(r1_.tail_buf);
                r1_.tail_buf = nullptr;
                r1_.graphs.clear();
                r1_.ds.graphs.clear();
                r1_.settle_graphs.clear();
            });
    } else if (stream_) {
        cudaStreamSynchronize(stream_);
    }
    if (tail_buf_) { cudaFree(tail_buf_); tail_buf_ = nullptr; }
    detach(caches_, mtp_cache_);
    detach(r1_.caches, r1_.mtp_cache);
    graphs_.clear(); graph_lru_.clear(); ds_.graphs.clear(); settle_graphs_.clear();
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
                               m_.batch(rank).gseg, nseg, off, st, m_.batch(rank).seg_of);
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
    const bool write_kv = !m_.kv_host_vmm() || rank == 0;
    const bool tail = m_.kv_host_vmm();
    if (segs_.empty() || state == -1) {
        kv_store(w.proj + qd, w.proj + qd + g_.head_dim, ld, pos, rows, c, st, write_kv);
        idx_prepare(w.iq, w.kw, kwr, s.k_norm, s.k_norm_b, g_.idx_eps, pos, rows, H, head_scale, c, w.qf, w.qw, st);
    } else {
        const BatchScratch& br = m_.batch(rank);
        const size_t tab_off = (size_t) (state == kMtpState ? g_.sdsa_layers() : state) * kBatchCap;
        kv_store(w.proj + qd, w.proj + qd + g_.head_dim, ld, pos, rows, c, st, write_kv,
                 br.row_kv + tab_off, tail ? br.row_tail_tags + tab_off : nullptr);
        idx_prepare(w.iq, w.kw, kwr, s.k_norm, s.k_norm_b, g_.idx_eps, pos, rows, H, head_scale, c, w.qf, w.qw, st,
                    br.row_idx + tab_off);
    }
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
            if (r0 == 0 && m_.kv_host_vmm() && barrier) tp_barrier(*barrier, st);
            sdsa_attend_q8_1(w.proj + (size_t) r0 * ld, ld, pos + r0, w.sel, n, g_.n_head, g_.top_k, scale, c, keys,
                             w.attn_scr, static_cast<uint8_t*>(w.xq) + (size_t) r0 * q8_row_bytes, st);
        }
    } else if (batch_n_sseg_ > 0 && (int64_t) rows * keys <= w.score_cap) {
        const BatchScratch& br = m_.batch(rank);
        const int tab_l = state == kMtpState ? g_.sdsa_layers() : state;
        const size_t tab_off = (size_t) tab_l * kBatchCap;
        const size_t sseg_off = (size_t) tab_l * bk::kWindowSegsMax;
        const bool tail = m_.kv_host_vmm();
        idx_scores_segs_d(w.qf, w.qw, pos, br.sseg + sseg_off, batch_n_sseg_, H, g_.top_k, idx_stride(c), keys,
                          w.scores, keys, st);
        idx_topk(w.scores, keys, pos, rows, g_.top_k, keys, w.sel, w.top_scr, st);
        if (tail && barrier) tp_barrier(*barrier, st);
        sdsa_attend_q8_1(w.proj, ld, pos, w.sel, rows, g_.n_head, g_.top_k, scale, c, keys, w.attn_scr, w.xq, st,
                         br.row_kv + tab_off, tail ? br.row_tail_data + tab_off : nullptr,
                         tail ? br.row_tail_tags + tab_off : nullptr);
    } else {
        int64_t most = 1;
        for (const Seg& sg : segs_) {
            const SdsaCache& sc = seg_cache_tp2(rank, sg, state);
            const int pass = (int) std::max<int64_t>(1, std::min<int64_t>(w.pass, w.score_cap / std::max<int64_t>(sg.keys, 1)));
            for (int r0 = 0; r0 < sg.rows; r0 += pass) {
                const int n = std::min(pass, sg.rows - r0);
                idx_scores(w.qf + (size_t) (sg.row0 + r0) * H * g_.idx_dim, w.qw + (size_t) (sg.row0 + r0) * H,
                           pos + sg.row0 + r0, n, H, g_.top_k, sc, sg.keys, w.scores, sg.keys, st);
                idx_topk(w.scores, sg.keys, pos + sg.row0 + r0, n, g_.top_k, sg.keys,
                         w.sel + (size_t) (sg.row0 + r0) * g_.top_k, w.top_scr, st);
            }
            most = std::max(most, sg.keys);
        }
        if (m_.kv_host_vmm() && barrier) tp_barrier(*barrier, st);
        const SdsaCache& c0 = seg_cache_tp2(rank, segs_[0], state);
        const BatchScratch& br = m_.batch(rank);
        const size_t tab_off = (size_t) (state == kMtpState ? g_.sdsa_layers() : state) * kBatchCap;
        const bool tail = m_.kv_host_vmm();
        sdsa_attend_q8_1(w.proj, ld, pos, w.sel, rows, g_.n_head, g_.top_k, scale, c0, most, w.attn_scr, w.xq, st,
                         br.row_kv + tab_off, tail ? br.row_tail_data + tab_off : nullptr,
                         tail ? br.row_tail_tags + tab_off : nullptr);
    }
    mx8_tp2(s.out, w, w.xq, rows, out, st);
}

void Session::shared_expert_tp2(int rank, Work& w, const MoeWeights& mw, const float* x, int rows, float* out, bool xq) {
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
    if (!xq) bk::native_quantize_q8_1(x, w.xq, (int) mw.sh_up.K, rows, st);
    const void* hq = up_relu2_q8(mw.sh_up, w, rows, g_.clamp, st);
    mx8_tp2(mw.sh_down, w, hq, rows, out, st);
}

void Session::moe_local_tp2(int rank, Work& w, const MoeWeights& mw, int rows, const int32_t* ids, cudaStream_t st) {
    const int LT = g_.n_latent, k = g_.n_used;
    TpExpertStore& ex = *m_.tp_experts();
    if (rows <= kSoloRows && k == 10 && g_.n_expert == 512 && LT == 768) {   // moe_plan_q8 takes 1..32 rows
        moe_plan_q8(ids, rows, ex.tab(rank, mw.layer), w.lat, w.exq, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst,
                    w.ex_tok, st);
    } else {
        bk::native_quantize_q8_1(w.lat, w.exq, LT, rows, st);
        bk::moe_plan(ids, rows, k, g_.n_expert, ex.tab(rank, mw.layer), w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst,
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
                       int vhead_mode) {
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
            // With experts off the cards, rank 0's router writes the choice log itself: a copy on `side` would queue behind the
            // mixer's projection on `st` and hold back the card's own experts.
            int32_t* ids = rank == 0 && tp_ex->off_card() ? tp_ex->choices_r0(b.moe.layer) : w.ids;
            const auto xr_bits = reinterpret_cast<uintptr_t>(w.xr);
            if ((rows == 16 || rows == 32) && k == 10 && LT == 768 && E == 3072 && g_.n_expert == 512 &&
                !(xr_bits & 7u) && !(reinterpret_cast<uintptr_t>(b.moe.lat_down.w) & 3u)) {
                // Wide windows: mmvf_multi(router) + fused router_select_latent matches mmvf_pair bits so 16/32-row
                // verify stays bit-exact with 1-row decode while fusing top-10 selection with lat_down.
                bk::bf16_gemv_fp32_mmvf_multi(w.xr, E, b.moe.router.w, w.rlog, g_.n_expert, E, g_.n_expert, rows, st);
                bk::router_select_latent(w.rlog, b.moe.bias, rows, ra.weight_scale, ids, w.rw, w.xr, b.moe.lat_down.w,
                                         w.lat, st);
            } else {
                // Fused x-stationary router + lat_down in one launch (reads w.xr once, removes fork/join overhead).
                bk::bf16_gemv_fp32_mmvf_pair(w.xr, E, b.moe.router.w, w.rlog, g_.n_expert, g_.n_expert, b.moe.lat_down.w,
                                             w.lat, LT, LT, E, rows, st);
                bk::router_select(w.rlog, b.moe.bias, rows, ra, ids, w.rw, st);
            }
            cudaEventRecord(fork_ev, st);
            cudaStreamWaitEvent(side, fork_ev, 0);
            if (rank == 0 && tp_ex->off_card())
                tp_ex->ring_r0(b.moe.layer, rows, w.lat, ids, side);
            {
                const bk::PdlScope pdl(true, true);
                moe_local_tp2(rank, w, b.moe, rows, ids, side);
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
                tp_latent_merge_allreduce_norm(w.ex_rows, w.rw, ids, tp_ex->own_mask(rank, b.moe.layer), rows, k, LT,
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
        head_batch_tp2(rank, w, rows, batch_vhead_mode_);
        return;
    }
    float* rtap = rank == 0 ? tap_ : r1_.tap;
    if (window) cudaMemcpyAsync(rtap, w.hn, (size_t) rows * E * 4, cudaMemcpyDeviceToDevice, st);
    if (head > 0) {
        const float* hx = w.hn + (size_t) (rows - head) * E;
        const int r0 = (int) m_.head(0).rows;
        const int r1 = (int) m_.head(1).rows;
        bk::native_quantize_q8_1(hx, w.xq, E, head, st);
        // vhead_mode > 0 holds on both ranks or neither (forward_tp2), so both run the all-max's epoch. Each shard's cutoff
        // bounds the whole vocabulary's 64th approximate logit (plus kVheadDepth when vhead_mode == 2 for min_p): the
        // larger one spares GPU 1's lower-logit half most of its rescoring while keeping every qualifying row exact.
        static_assert(bk::kMxVheadMaxCols <= bk::kTpAllmaxMax, "a verify head's cutoffs fit one all-max");
        const float vdepth = vhead_mode > 1 ? kVheadDepth : 0.0f;
        auto vhead = [&](float* y, int n, int64_t ld) {
            bk::mx_vhead_score(m_.vproxy(rank), w.xq, y, E, n, head, vhead_scr_[rank], st, nullptr, ld, vdepth);
            bk::tp_allmax_f32(bk::mx_vhead_cutoffs(vhead_scr_[rank]), head, sync, st);
            bk::mx_vhead_rescore(m_.head(rank).w, w.xq, y, E, n, head, vhead_scr_[rank], st, nullptr, ld);
        };
        // striped (r0_logits_): rank 0's rows go to its own buffer, and the finish puts them at their ids in logits_
        const bool hs = r0_logits_ != nullptr;
        if (rank == 0) {
            if (vhead_mode > 0) vhead(hs ? r0_logits_ : logits_, r0, hs ? 0 : V);
            else if (hs) mx8_tp2(m_.head(0), w, w.xq, head, r0_logits_, st);
            else bk::native_mxfp8_mmvq_strided(m_.head(0).w, w.xq, logits_, E, r0, V, head, st);
            bk::tp_head_finish(logits_, pick_, r1_logits_dev0_, keep_d_[0], head, r0, V, sync, st, hs, r0_logits_);
        } else {
            if (vhead_mode > 0) vhead(r1_.logits, r1, 0);
            else mx8_tp2(m_.head(1), w, w.xq, head, r1_.logits, st);
            float* peer_dst = m_.tp_link() == bk::TpLink::P2P ? (hs ? logits_ : logits_ + r0) : r1_logits_dev1_;
            const int ld_dst = m_.tp_link() == bk::TpLink::P2P ? V : r1;
            bk::tp_head_push(r1_.logits, peer_dst, keep_d_[1], head, r0, r1, ld_dst, sync, st, hs);
        }
    }
}

bool Session::forward_tp2(const int32_t* tokens, int rows, int64_t pos0, int head, int keep_mode, std::string& err,
                          bool exact_logits, bool div, const float* embeds, int vhead_mode) {
    batch_logits_ = nullptr;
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
    // both ranks or neither: the split head's all-max is an epoch of the pair's ring
    const int vh = (head > 0 && !exact_logits && vhead_mode > 0 && m_.vproxy(0) && m_.vproxy(1) && vhead_scr_[0] &&
                    vhead_scr_[1] && bk::mx_vhead_supported(g_.n_embd, (int) m_.head(0).rows, head) &&
                    bk::mx_vhead_supported(g_.n_embd, (int) m_.head(1).rows, head))
                       ? vhead_mode
                       : 0;
    const uint64_t key = ((uint64_t) keys << 18) | ((uint64_t) (div ? 1 : 0) << 17) |
                         ((uint64_t) vh << 15) | ((uint64_t) head << 8) | (uint64_t) rows;

    // Eagerly capture each distinct kernel-instantiation shape (rows, head, vhead, div, and SDSA key-regime switches)
    // once so CUDA lazy module loading completes inside cudaStreamBeginCapture before any spinning TP=2 all-reduce runs;
    // once that exact shape has been captured, skip capturing one-off intermediate suffix lengths and head == 0 tails.
    const uint32_t warm_key = (uint32_t) (key & 0x3FFFFu) |
                              ((uint32_t) (keys > g_.top_k) << 18) |
                              ((uint32_t) (keys >= 16384) << 19) |
                              ((uint32_t) (keys >= 65536) << 20) |
                              ((uint32_t) ((int64_t) rows * keys * 4 > (32ll << 20)) << 21);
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
                if ((it->first >> 18) != (uint64_t) keys) {
                    graph_lru_.erase(it->first);
                    it = graphs_.erase(it);
                    pruned = true;
                } else ++it;
            if (pruned)
                m_.tp_worker().run([&] {
                    for (auto it = r1_.graphs.begin(); it != r1_.graphs.end();)
                        if ((it->first >> 18) != (uint64_t) keys) it = r1_.graphs.erase(it); else ++it;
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
                    body_tp2(rank, w, rows, head, keys, true, -1, vh);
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
                body_tp2(rank, w, rows, head, keys, true, -1, vh);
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
    if (!ok0 || !ok1) {
        m_.tp_recover_or_exit(2000);
        err = !ok0 ? e0 : e1;
        return false;
    }
    // Both ranks have launched before issue_copies binds rank 1 copy stream waits to done_ev[1][l].
    ex->issue_copies(m_.tp_worker());
    ex->end_window_r0(rows, stream_);

    head_full_ = (head == 0 || keep_mode == 0);
    head_exact_ = (head == 0 || vh == 0);
    last_tp_greedy_ = (head > 0 && keep_mode == 1);
    win_pos_ = pos0, win_rows_ = rows, win_inplace_ = false, win_conv_inplace_ = false, win_row0_ = 0,
    win_seq_ = ex->last_window_seq();
    win_tok_.assign(tokens ? tokens : nullptr, tokens ? tokens + rows : nullptr);
    if (!tokens) win_tok_.assign((size_t) rows, g_.img_token);
    return !ex->failed(err);
}
}  // namespace basalt::models::mistral5
