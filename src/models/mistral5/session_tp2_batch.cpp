// src/models/mistral5/session_tp2_batch.cpp - tensor-mode batch windows (model/batch_driver.hpp) and lazy full-logit
// re-gather (ensure_full_logits_tp2). Reuses the leader's kSoloRows scratch (BatchScratch::solo), fused segmented GDP
// and SDSA (with paged tail-cache coherence), two-stage mx_vhead (including kVheadDepth for min_p), and one head
// exchange for all segments' head rows.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/tp_allreduce.hpp"
#include "models/mistral5/tp_experts.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

namespace {

bool no_req_modifiers(const model::DecodeRequest& r, bool has_bias) {
    const bk::SamplerParams* s = r.sampling;
    return !has_bias &&
           (s == nullptr ||
            (s->logit_bias == nullptr && s->allow_mask == nullptr && s->top_ids == nullptr &&
             (s->penalty_last_n == 0 ||
              (s->penalty_repeat == 1.0f && s->penalty_freq == 0.0f && s->penalty_present == 0.0f))));
}

bool greedy_only(const model::DecodeRequest& r, bool has_bias) {
    const bk::SamplerParams* s = r.sampling;
    return no_req_modifiers(r, has_bias) && !r.logits && (r.history == nullptr || r.history_len == 0) &&
           (s == nullptr || ((s->greedy || s->temperature <= 0.0f) && s->think_temperature <= 0.0f));
}

bool vhead_topk_safe(const model::DecodeRequest& r, bool has_bias) {
    if (greedy_only(r, has_bias)) return true;
    const bk::SamplerParams* s = r.sampling;
    return no_req_modifiers(r, has_bias) && !r.logits && (r.history == nullptr || r.history_len == 0) &&
           s != nullptr && s->top_k > 0 && s->top_k <= bk::kSamplerNarrowMax;
}

bool vhead_depth_safe(const model::DecodeRequest& r, bool has_bias) {
    const bk::SamplerParams* s = r.sampling;
    return no_req_modifiers(r, has_bias) && !r.logits && s != nullptr && s->top_k <= 0 &&
           s->top_p == 1.0f && s->min_keep <= 1 && s->min_p <= 1.0f &&
           s->min_p >= std::exp(-kVheadDepth) && s->tfs_z <= 0.0f &&
           (s->typical_p <= 0.0f || s->typical_p >= 1.0f) && s->top_a <= 0.0f &&
           s->xtc_prob <= 0.0f && s->smooth_factor <= 0.0f && s->dyna_low == s->dyna_high;
}

}  // namespace

// Run the vocab-sharded head once over the concatenated head rows into BatchScratch's shared buffers (two-stage
// mx_vhead when vhead_mode > 0) and exchange with one finish/push. Every pointer belongs to BatchScratch (using
// tp_head_idx to gather mixed-head rows into dead w.xf), so body+head is composition-agnostic for dual-GPU graphs.
void Session::head_batch_tp2(int rank, Work& w, int rows, int vhead_mode) {
    const int H = batch_heads_;
    if (H == 0) return;
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
    const bk::TpSync& sync = m_.tp_dec(rank);
    const int E = g_.n_embd, V = g_.n_vocab, r0n = (int) m_.head(0).rows, r1n = (int) m_.head(1).rows;
    BatchScratch& b0 = m_.batch(0);
    BatchScratch& br = m_.batch(rank);
    if (batch_all_head_) {
        bk::native_quantize_q8_1(w.hn, w.xq, E, rows, st);
    } else {
        gather_rows_f32(w.hn, br.tp_head_idx, H, E, w.xf, st);
        bk::native_quantize_q8_1(w.xf, w.xq, E, H, st);
    }
    float* y = br.r0_logits;
    const int n = rank == 0 ? r0n : r1n;
    if (vhead_mode > 0) {
        const float vdepth = vhead_mode > 1 ? kVheadDepth : 0.0f;
        bk::mx_vhead_score(m_.vproxy(rank), w.xq, y, E, n, H, br.tp_vhead_scr, st, nullptr, 0, vdepth);
        bk::tp_allmax_f32(bk::mx_vhead_cutoffs(br.tp_vhead_scr), H, sync, st);
        bk::mx_vhead_rescore(m_.head(rank).w, w.xq, y, E, n, H, br.tp_vhead_scr, st, nullptr, 0);
    } else {
        mx8_tp2(m_.head(rank), w, w.xq, H, y, st);
    }
    if (rank == 0) bk::tp_head_finish(b0.logits, b0.picks, nullptr, b0.tp_keep_d, H, r0n, V, sync, st, true, y);
    else bk::tp_head_push(y, b0.logits, br.tp_keep_d, H, r0n, r1n, V, sync, st, true);
}

// Scatter per-segment hidden states (tap) and head outputs from BatchScratch to each session outside the graph.
void Session::scatter_batch_tp2(int rank, const Work& w, int vhead_mode) {
    (void) vhead_mode;
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
    const int E = g_.n_embd;
    BatchScratch& b0 = m_.batch(0);
    BatchScratch& br = m_.batch(rank);
    int at = 0;
    for (size_t i = 0; i < segs_.size(); ++i) {
        const Seg& sg = segs_[i];
        Session& t = *sg.s;
        cudaMemcpyAsync(rank == 0 ? t.tap_ : t.r1_.tap, w.hn + (size_t) sg.row0 * E, (size_t) sg.rows * E * 4,
                        cudaMemcpyDeviceToDevice, st);
        if (batch_div_)
            cudaMemcpyAsync(rank == 0 ? t.ds_.hin : t.r1_.ds.hin, br.dr.hin + (size_t) i * E, (size_t) E * 4,
                            cudaMemcpyDeviceToDevice, st);
        if (sg.head == 0) continue;
        if (rank == 0)
            cudaMemcpyAsync(t.pick_, b0.picks + at, (size_t) sg.head * 4, cudaMemcpyDeviceToDevice, st);
        at += sg.head;
    }
    if (batch_div_ && rank == 0)
        cudaMemcpyAsync(b0.tp_div_h, b0.tp_div_d, (size_t) 3 * kTpMaxSlots * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
}

bool Session::batch_reserve_tp2(const model::DecodeRequest& r, std::string& err) {
    if (stale_ && r.pos > 0) {
        err = "a failed read left the conversation's state unknown: start it over";
        return false;
    }
    bool refused = false;
    return ensure(r.pos + r.n_tokens, refused, err);
}

// Settle multiple TP=2 sessions in one dual-GPU dispatch, fusing their MTP history rows so mt.eh / mt.sdsa.qkv /
// mt.sdsa.idx_kw are read once from VRAM instead of once per slot. Each row's bits match settle_tp2.
bool Session::settle_batch_tp2(Session* const* peers, const int64_t* pos, int count, std::string& err) {
    if (count <= 0) return true;
    if (count == 1) return peers[0]->settle_tp2(pos[0], err);
    struct Plan {
        Session* s;
        int64_t pos, from, to;
        int n, m;
        bool full_win, div_ok, starts_hlast;
    };
    std::vector<Plan> plans;
    plans.reserve((size_t) count);
    int m_total = 0;
    for (int i = 0; i < count; ++i) {
        Session& s = *peers[i];
        if (pos[i] == 0) {
            if (!s.settle_tp2(0, err)) return false;
            continue;
        }
        if (s.win_rows_ == 0) {
            if (pos[i] != s.win_pos_) {
                err = "position " + std::to_string((long long) pos[i]) + " is not where the conversation stands (" +
                      std::to_string((long long) s.win_pos_) + ")";
                return false;
            }
            continue;
        }
        const int64_t kept = pos[i] - s.win_pos_;
        if (kept < 1 || kept > s.win_rows_) {
            err = "position " + std::to_string((long long) pos[i]) + " is not reachable from the last window";
            return false;
        }
        const int n = (int) kept;
        const int64_t from = std::max(s.mtp_next_, s.win_pos_ - 1), to = s.win_pos_ + n - 1;
        bool div_ok = s.div_win_ && m_.mtp(0) && (int) s.div_pick_.size() >= n;
        for (int j = 0; div_ok && j + 1 < n; ++j) div_ok = s.div_pick_[(size_t) j] == s.win_tok_[(size_t) j + 1];
        const int m = (m_.mtp(0) && from < to && !div_ok) ? (int) (to - from) : 0;
        plans.push_back({&s, pos[i], from, to, n, m, n == s.win_rows_, div_ok, m > 0 && from == s.win_pos_ - 1});
        m_total += m;
    }
    if (plans.empty()) return true;
    // Cap batched MTP rows at < 32 so mx8_tp2 never takes the 32-row full32 path vs single-session mmvq bits.
    if (plans.size() == 1 || m_total >= 32 || m_total > w_.R || m_total > kBatchCap) {
        for (const Plan& pl : plans)
            if (!pl.s->settle_tp2(pl.pos, err)) return false;
        return true;
    }
    for (const Plan& pl : plans) {
        pl.s->div_ready_ = false;
        pl.s->div_win_ = false;
        m_.tp_experts()->settle_rows(pl.s->win_log_, pl.s->win_row0_, pl.n);
    }

    const GdpShape& gs = g_.gdp;
    const int E = g_.n_embd, L = g_.sdsa_layers() + 1;
    const int64_t cc = gs.conv_cols(), abw = (int64_t) gs.heads * (1 + gs.n);
    const size_t sf = (size_t) gs.heads * kGdpV * kGdpK;
    BatchScratch& b0 = m_.batch(0);
    BatchScratch& b1 = m_.batch(1);
    int mslot = -1, aslot = -1;
    int32_t* mtp_io = nullptr;
    if (m_total > 0) {
        mslot = (int) (mtp_stage_n_ % kStage);
        aslot = (int) (b0.stage_n++ % kStage);
        mtp_io = mtp_io_h_ + (size_t) mslot * 4 * w_.R;
    }
    const bool sync_m = m_total > 0 && mtp_stage_n_ >= (uint64_t) kStage;
    if (m_total > 0) ++mtp_stage_n_;

    // Build contiguous MTP tokens/positions once on host; sync staging events inside the single run_pair below.
    if (m_total > 0) {
        if (sync_m) {
            m_.tp_worker().run_pair(
                [&] { core::window_sync::host_sync(mtp_io_ev_[0][mslot]); core::window_sync::host_sync(b0.stage_ev[aslot]); },
                [&] { core::window_sync::host_sync(mtp_io_ev_[1][mslot]); core::window_sync::host_sync(b1.stage_ev[aslot]); });
        } else {
            m_.tp_worker().run_pair([&] { core::window_sync::host_sync(b0.stage_ev[aslot]); },
                                    [&] { core::window_sync::host_sync(b1.stage_ev[aslot]); });
        }
        int at = 0;
        for (const Plan& pl : plans) {
            if (pl.m == 0) continue;
            if (pl.starts_hlast) {
                for (int i = 0; i < pl.m; ++i) {
                    mtp_io[at + i] = pl.s->win_tok_[(size_t) i];
                    mtp_io[w_.R + at + i] = (int32_t) (pl.from + i);
                }
            } else {
                const int64_t off = pl.from - pl.s->win_pos_;
                for (int i = 0; i < pl.m; ++i) {
                    mtp_io[at + i] = pl.s->win_tok_[(size_t) (off + 1 + i)];
                    mtp_io[w_.R + at + i] = (int32_t) (pl.from + i);
                }
            }
            at += pl.m;
        }
        segs_.assign(1, Seg{plans[0].s, 0, m_total, 0, 1});
    }

    auto run_rank = [&](int rank, std::string& er) -> bool {
        const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
        Work& rw = rank == 0 ? w_ : r1_.w;
        BatchScratch& br = rank == 0 ? b0 : b1;
        const bk::PdlScope pdl(true, true);
        for (const Plan& pl : plans) {
            Session& s = *pl.s;
            float* rgs = rank == 0 ? s.gs_ : s.r1_.gs;
            float* rgs_win = rank == 0 ? s.gs_win_ : s.r1_.gs_win;
            float* rgconv = rank == 0 ? s.gconv_ : s.r1_.gconv;
            float* rrec_in = rank == 0 ? s.rec_in_ : s.r1_.rec_in;
            float* rrec_conv = rank == 0 ? s.rec_conv_ : s.r1_.rec_conv;
            float* rrec_ab = rank == 0 ? s.rec_ab_ : s.r1_.rec_ab;
            if (pl.full_win) cudaMemcpyAsync(rgs, rgs_win, s.gs_floats_ * 4, cudaMemcpyDeviceToDevice, st);
            else gdp_scan_layers(rrec_conv, (int64_t) rw.R * cc, rrec_ab, (int64_t) rw.R * abw, abw, rgs, (int64_t) sf,
                                 g_.gdp_layers(), pl.n, gs, st);
            gdp_conv_commit(rrec_in, cc, (int64_t) rw.R * cc, rgconv, g_.gdp_layers(), pl.n, gs, st);
        }
        if (m_total > 0) {
            KvRows* h = br.row_kv_h + (size_t) aslot * L * kBatchCap + (size_t) (L - 1) * kBatchCap;
            int at = 0;
            for (const Plan& pl : plans) {
                if (pl.m == 0) continue;
                Session& s = *pl.s;
                const KvRows kr = (rank == 0 ? s.mtp_cache_ : s.r1_.mtp_cache).rows();
                for (int i = 0; i < pl.m; ++i) h[at + i] = kr;
                const float* rh_last = rank == 0 ? s.h_last_ : s.r1_.h_last;
                const float* rtap = rank == 0 ? s.tap_ : s.r1_.tap;
                if (pl.starts_hlast) {
                    cudaMemcpyAsync(rw.hn + (size_t) at * E, rh_last, (size_t) E * 4, cudaMemcpyDeviceToDevice, st);
                    if (pl.m > 1)
                        cudaMemcpyAsync(rw.hn + (size_t) (at + 1) * E, rtap, (size_t) (pl.m - 1) * E * 4,
                                        cudaMemcpyDeviceToDevice, st);
                } else {
                    cudaMemcpyAsync(rw.hn + (size_t) at * E, rtap + (size_t) (pl.from - s.win_pos_) * E,
                                    (size_t) pl.m * E * 4, cudaMemcpyDeviceToDevice, st);
                }
                at += pl.m;
            }
            cudaMemcpyAsync(br.row_kv + (size_t) (L - 1) * kBatchCap, h, (size_t) m_total * sizeof(KvRows),
                            cudaMemcpyHostToDevice, st);
            cudaEventRecord(br.stage_ev[aslot], st);
            cudaMemcpyAsync(rw.io, mtp_io, (size_t) 2 * rw.R * sizeof(int32_t), cudaMemcpyHostToDevice, st);
            cudaEventRecord(mtp_io_ev_[rank][mslot], st);
            if (!mtp_history_tp2(rank, rw, m_total, nullptr, rw.hn, er, -1, kMtpState)) return false;
        }
        if (m_.mtp(rank)) {
            for (const Plan& pl : plans) {
                Session& s = *pl.s;
                float* rh_last = rank == 0 ? s.h_last_ : s.r1_.h_last;
                const float* rtap = rank == 0 ? s.tap_ : s.r1_.tap;
                cudaMemcpyAsync(rh_last, rtap + (size_t) (pl.n - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, st);
            }
        }
        if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
            er = std::string("tensor-mode batch settle rank ") + std::to_string(rank) + ": " + cudaGetErrorString(ce);
            return false;
        }
        return true;
    };
    bool ok0 = false, ok1 = false;
    std::string e0, e1;
    m_.tp_worker().run_pair([&] { ok0 = run_rank(0, e0); }, [&] { ok1 = run_rank(1, e1); });
    segs_.clear();
    if (!ok0 || !ok1) {
        err = !ok0 ? e0 : e1;
        return false;
    }
    for (const Plan& pl : plans) {
        Session& s = *pl.s;
        if (m_.mtp(0)) s.mtp_next_ = pl.to;
        if (pl.div_ok && pl.n - 1 == s.div_a_)
            s.div_ready_ = true, s.div_pos_ = pl.pos, s.div_anchor_ = s.div_pick_[(size_t) pl.n - 1];
        s.win_pos_ = pl.pos;
        s.win_rows_ = 0;
    }
    return true;
}

bool Session::batch_stage_tp2(const model::BatchView& v, std::string& err) {
    for (const int32_t t : v.w.tokens)
        if (t < 0 || t >= g_.n_vocab) {
            err = "token " + std::to_string(t) + " is out of the vocabulary";
            return false;
        }
    if (v.w.rows > w_.R || v.w.rows > m_.batch_rows()) {
        err = "a batch window of " + std::to_string(v.w.rows) + " rows (at most " + std::to_string(m_.batch_rows()) + ")";
        return false;
    }
    if (!prompt_end(err)) return false;
    std::vector<int64_t> saved_exact((size_t) v.n, -1);
    std::vector<int32_t> saved_anchor((size_t) v.n, -1);
    std::vector<Session*> sp((size_t) v.n);
    std::vector<int64_t> spos((size_t) v.n);
    for (int i = 0; i < v.n; ++i) {
        Session& t = *static_cast<Session*>(v.ss[i]);
        t.window_cold_ = false;
        t.capture_ms_ = 0.0;
        saved_exact[(size_t) i] = t.mtp_exact_;
        saved_anchor[(size_t) i] = t.mtp_anchor_;
        t.mtp_exact_ = -1;
        t.cells_valid_ = std::min(t.cells_valid_, v.reqs[i].pos);
        sp[(size_t) i] = &t;
        spos[(size_t) i] = v.reqs[i].pos;
    }
    if (!settle_batch_tp2(sp.data(), spos.data(), v.n, err)) {
        for (Session* s : sp) s->stale_ = true;
        return false;
    }
    for (int i = 0; i < v.n; ++i)
        sp[(size_t) i]->hist_.resize((size_t) std::min<int64_t>(v.reqs[i].pos, (int64_t) sp[(size_t) i]->hist_.size()));
    std::vector<Seg> segs;
    int heads = 0;
    bool all_greedy = true, all_topk = true, all_depth = true;
    bool all_head = true, no_head = true;
    int max_topk = 0;
    bool any_paged = false;
    int64_t most_keys = 1;
    for (int i = 0; i < v.n; ++i) {
        Session* s = static_cast<Session*>(v.ss[i]);
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        const int64_t keys = s->keys_of(sg.pos0 + sg.rows - 1);
        most_keys = std::max(most_keys, keys);
        Seg seg{s, sg.row0, sg.rows, sg.pos0, keys, v.head[i], 0};
        if (s->caches_[0].pages && keys > s->caches_[0].resident) any_paged = true;
        all_head = all_head && seg.head == seg.rows;
        no_head = no_head && seg.head == 0;
        if (seg.head > 0) {
            const bool bias = s->draws_.bias() != nullptr;
            const bool g = greedy_only(v.reqs[i], bias);
            const bool tk = vhead_topk_safe(v.reqs[i], bias);
            const bool dp = vhead_depth_safe(v.reqs[i], bias);
            all_greedy = all_greedy && g;
            all_topk = all_topk && tk;
            all_depth = all_depth && (tk || dp);
            if (!g && tk && v.reqs[i].sampling != nullptr) max_topk = std::max(max_topk, v.reqs[i].sampling->top_k);
        }
        heads += seg.head;
        segs.push_back(seg);
    }
    const int keep_mode = (heads == 0 || all_greedy) ? 1 : (all_topk ? std::max(2, max_topk) : 0);
    for (Seg& sg : segs) sg.keep = keep_mode;
    const bool vhead_ok = heads > 0 && m_.vproxy(0) && m_.vproxy(1) && vhead_scr_[0] && vhead_scr_[1] &&
                          bk::mx_vhead_supported(g_.n_embd, (int) m_.head(0).rows, heads) &&
                          bk::mx_vhead_supported(g_.n_embd, (int) m_.head(1).rows, heads);
    batch_vhead_mode_ = !vhead_ok ? 0 : all_topk ? 1 : all_depth ? 2 : 0;
    batch_any_paged_ = any_paged;
    batch_all_head_ = all_head && heads > 0;
    batch_no_head_ = no_head;
    batch_heads_ = heads;
    batch_n_sseg_ = 0;
    for (const Seg& sg : segs) batch_n_sseg_ += (sg.rows + 3) / 4;
    if (batch_n_sseg_ > bk::kWindowSegsMax) batch_n_sseg_ = 0;
    // Gate batch draft-in-verify on two physical invariants: VRAM-resident MTP KV (avoiding BF16 PCIe amplification on
    // rejected rows) and total verify rows <= 2x solo window width (where running MTP over all rows beats a separate step).
    const int div_row_cap = 2 * (m_.drafts() + 1);
    bool can_div = keep_mode == 1 && batch_all_head_ && !any_paged && m_.mtp(0) != nullptr && m_.draft_map(0) &&
                   m_.draft_map(1) && v.w.rows <= div_row_cap && batch_n_sseg_ > 0 &&
                   (int64_t) v.w.rows * most_keys <= w_.score_cap && v.w.rows <= w_.R &&
                   (int64_t) v.w.rows * (g_.n_embd + g_.n_latent) <= m_.tp_dec(0).max_f32_elems;
    for (int i = 0; can_div && i < v.n; ++i) {
        const Session& t = *segs[(size_t) i].s;
        can_div = v.reqs[i].tokens != nullptr && saved_exact[(size_t) i] == v.reqs[i].pos &&
                  saved_anchor[(size_t) i] == v.reqs[i].tokens[0] && t.mtp_next_ == v.reqs[i].pos - 1;
    }
    batch_div_ = can_div;

    TpExpertStore* ex = m_.tp_experts();
    if (!ex->begin_window(stream_, r1_.stream, m_.tp_worker(), err)) return false;
    segs_ = std::move(segs);

    batch_slot_ = (int) (stage_n_ % kStage);
    const bool sync_io = stage_n_ >= (uint64_t) kStage;
    ++stage_n_;
    BatchScratch& b0 = m_.batch(0);
    BatchScratch& b1 = m_.batch(1);
    const int aslot = (int) (b0.stage_n++ % kStage);
    auto stage_aux = [&](int rank, BatchScratch& br, cudaStream_t st) {
        if (sync_io) core::window_sync::host_sync(rank == 0 ? stage_ev_[batch_slot_] : r1_.stage_ev[batch_slot_]);
        core::window_sync::host_sync(br.stage_ev[aslot]);
        const int L = g_.sdsa_layers() + 1;
        const int n_layers = batch_div_ ? L : (L - 1);
        KvRows* h = br.row_kv_h + (size_t) aslot * L * kBatchCap;
        SdsaSeg* sh = br.sseg_h + (size_t) aslot * L * bk::kWindowSegsMax;
        for (int l = 0; l < n_layers; ++l) {
            int si = 0;
            for (const Seg& sg : segs_) {
                const SdsaCache& sc = (l + 1 == L)
                                          ? (rank == 0 ? sg.s->mtp_cache_ : sg.s->r1_.mtp_cache)
                                          : (rank == 0 ? sg.s->caches_[(size_t) l] : sg.s->r1_.caches[(size_t) l]);
                const KvRows kr = sc.rows();
                for (int r = sg.row0; r < sg.row0 + sg.rows; ++r) h[(size_t) l * kBatchCap + r] = kr;
                for (int off = 0; off < sg.rows && si < bk::kWindowSegsMax; off += 4)
                    sh[(size_t) l * bk::kWindowSegsMax + si++] = SdsaSeg{sc.idx, sg.row0 + off, std::min(4, sg.rows - off)};
            }
        }
        cudaMemcpyAsync(br.row_kv, h, (size_t) n_layers * kBatchCap * sizeof(KvRows), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(br.sseg, sh, (size_t) n_layers * bk::kWindowSegsMax * sizeof(SdsaSeg), cudaMemcpyHostToDevice, st);
        GdpSeg* gs = br.gseg_h + (size_t) aslot * bk::kWindowSegsMax;
        for (size_t i = 0; i < segs_.size(); ++i) {
            const Session& t = *segs_[i].s;
            if (rank == 0) gs[i] = GdpSeg{t.gconv_, t.rec_in_, t.rec_conv_, t.rec_ab_, t.gs_, t.gs_win_, segs_[i].row0, segs_[i].rows};
            else gs[i] = GdpSeg{t.r1_.gconv, t.r1_.rec_in, t.r1_.rec_conv, t.r1_.rec_ab, t.r1_.gs, t.r1_.gs_win, segs_[i].row0, segs_[i].rows};
        }
        cudaMemcpyAsync(br.gseg, gs, segs_.size() * sizeof(GdpSeg), cudaMemcpyHostToDevice, st);
        if (batch_heads_ > 0 && !batch_all_head_) {
            int32_t* hi = br.tp_head_idx_h + (size_t) aslot * kBatchCap;
            int at = 0;
            for (const Seg& sg : segs_)
                for (int k = 0; k < sg.head; ++k) hi[at++] = sg.row0 + sg.rows - sg.head + k;
            cudaMemcpyAsync(br.tp_head_idx, hi, (size_t) batch_heads_ * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        }
        cudaEventRecord(br.stage_ev[aslot], st);
    };
    bool ok0 = false, ok1 = false;
    m_.tp_worker().run_pair(
        [&] { stage_aux(0, b0, stream_); ok0 = cudaGetLastError() == cudaSuccess; },
        [&] { stage_aux(1, b1, r1_.stream); ok1 = cudaGetLastError() == cudaSuccess; });
    if (!ok0 || !ok1) {
        segs_.clear();
        batch_div_ = false;
        err = "tensor-mode batch auxiliary stage failed";
        return false;
    }
    int32_t* io = io_h_ + (size_t) batch_slot_ * 2 * w_.R;
    std::fill(io, io + 2 * w_.R, 0);
    std::copy(v.w.tokens.begin(), v.w.tokens.end(), io);
    std::copy(v.w.positions.begin(), v.w.positions.end(), io + w_.R);
    keep_h_[batch_slot_] = keep_mode;
    for (const Seg& sg : segs_) sg.s->stale_ = true;
    return true;
}

std::vector<int64_t> Session::batch_warm_key(int rows) const {
    const int64_t keys = segs_.empty()
                             ? 1
                             : std::max_element(segs_.begin(), segs_.end(),
                                                [](const Seg& a, const Seg& b) { return a.keys < b.keys; })
                                   ->keys;
    const uint64_t regime = ((uint64_t) (keys > g_.top_k) << 0) | ((uint64_t) (keys >= 16384) << 1) |
                            ((uint64_t) (keys >= 65536) << 2) | ((uint64_t) ((int64_t) rows * keys * 4 > (32ll << 20)) << 3) |
                            ((uint64_t) batch_any_paged_ << 4);
    return {(int64_t) rows, (int64_t) batch_vhead_mode_, (int64_t) (batch_no_head_ ? 0 : batch_all_head_ ? 2 : 1),
            (int64_t) regime};
}

bool Session::batch_forward_tp2(const model::BatchView& v, std::string& err) {
    const int rows = v.w.rows;
    const int nseg = (int) segs_.size();
    const int64_t keys = segs_.empty()
                             ? 1
                             : std::max_element(segs_.begin(), segs_.end(),
                                                [](const Seg& a, const Seg& b) { return a.keys < b.keys; })
                                   ->keys;
    // Composition-agnostic dual-GPU CUDA graphs: every kernel inside embed+body+head reads per-segment/per-row state
    // through staged device tables (gseg, row_kv, sseg, tp_head_idx), so all-head, no-head, and mixed-head (folded
    // prompt + decoding slots) batches share graphs keyed only on (keys, div, any_paged, heads, vhead, n_sseg, nseg, rows).
    const bool can_cap = batch_n_sseg_ > 0 && (int64_t) rows * keys <= w_.score_cap && rows <= 32 && nseg <= 8 &&
                         batch_n_sseg_ <= 32 && batch_heads_ <= 31;
    const uint64_t bkey = can_cap
                              ? (((uint64_t) keys << 25) | ((uint64_t) (batch_div_ ? 1 : 0) << 24) |
                                 ((uint64_t) (batch_any_paged_ ? 1 : 0) << 23) |
                                 ((uint64_t) batch_heads_ << 18) | ((uint64_t) batch_vhead_mode_ << 16) |
                                 ((uint64_t) batch_n_sseg_ << 10) | ((uint64_t) nseg << 6) | (uint64_t) rows)
                              : 0;
    BatchScratch& b0 = m_.batch(0);
    BatchScratch& b1 = m_.batch(1);
    enum class Mode { Replay, Direct, Capture };
    Mode mode = Mode::Direct;
    if (can_cap) {
        if (b0.tp_batch_graphs.count(bkey) && b1.tp_batch_graphs.count(bkey)) {
            mode = Mode::Replay;
            b0.tp_batch_lru[bkey] = ++b0.tp_batch_use;
        } else if (b0.tp_batch_nocapture.count(bkey) == 0) {
            mode = Mode::Capture;
        }
    }

    constexpr size_t kMaxTpBatchGraphs = 32;
    if (mode == Mode::Capture) {
        const auto cap_t0 = std::chrono::steady_clock::now();
        if (b0.tp_batch_graphs.size() >= 12) {
            bool pruned = false;
            for (auto it = b0.tp_batch_graphs.begin(); it != b0.tp_batch_graphs.end();)
                if ((it->first >> 25) != (uint64_t) keys) {
                    b0.tp_batch_lru.erase(it->first);
                    it = b0.tp_batch_graphs.erase(it);
                    pruned = true;
                } else ++it;
            if (pruned)
                m_.tp_worker().run([&] {
                    for (auto it = b1.tp_batch_graphs.begin(); it != b1.tp_batch_graphs.end();)
                        if ((it->first >> 25) != (uint64_t) keys) it = b1.tp_batch_graphs.erase(it); else ++it;
                });
        }
        if (b0.tp_batch_graphs.size() >= kMaxTpBatchGraphs) {
            std::vector<uint64_t> evict;
            while (b0.tp_batch_graphs.size() >= kMaxTpBatchGraphs) {
                auto best = b0.tp_batch_graphs.begin();
                uint64_t best_use = b0.tp_batch_lru.count(best->first) ? b0.tp_batch_lru[best->first] : 0;
                for (auto it = std::next(best); it != b0.tp_batch_graphs.end(); ++it) {
                    const uint64_t u = b0.tp_batch_lru.count(it->first) ? b0.tp_batch_lru[it->first] : 0;
                    if (u < best_use) { best = it; best_use = u; }
                }
                evict.push_back(best->first);
                b0.tp_batch_lru.erase(best->first);
                b0.tp_batch_graphs.erase(best);
            }
            m_.tp_worker().run([&] { for (uint64_t k_ev : evict) b1.tp_batch_graphs.erase(k_ev); });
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
                    body_tp2(rank, w, rows, 0, keys, true, -1, batch_vhead_mode_);
                    if (batch_div_) div_batch_tp2(rank, w, rows, keys);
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
            return (!cap0 && gr0.status() == cudaErrorMemoryAllocation) ||
                   (!cap1 && gr1.status() == cudaErrorMemoryAllocation);
        };
        if (!(cap0 && cap1) && is_oom() && (!b0.tp_batch_graphs.empty() || !graphs_.empty())) {
            (void) cudaGetLastError();
            m_.tp_worker().run([&] { (void) cudaGetLastError(); b1.tp_batch_graphs.clear(); r1_.graphs.clear(); });
            b0.tp_batch_graphs.clear();
            b0.tp_batch_lru.clear();
            graphs_.clear();
            graph_lru_.clear();
            gr0 = {}; gr1 = {}; e0.clear(); e1.clear();
            try_cap(gr0, gr1, cap0, cap1, e0, e1);
        }
        capture_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cap_t0).count();
        if (cap0 && cap1) {
            b0.tp_batch_graphs.emplace(bkey, std::move(gr0));
            b1.tp_batch_graphs.emplace(bkey, std::move(gr1));
            b0.tp_batch_lru[bkey] = ++b0.tp_batch_use;
            mode = Mode::Replay;
        } else if (is_oom()) {
            (void) cudaGetLastError();
            m_.tp_worker().run([&] { (void) cudaGetLastError(); b1.tp_batch_graphs.clear(); });
            b0.tp_batch_graphs.clear();
            b0.tp_batch_lru.clear();
            b0.tp_batch_nocapture.insert(bkey);
            mode = Mode::Direct;
        } else {
            err = "the batch window's graph capture failed: " + (!cap0 ? e0 : e1);
            return false;
        }
    } else if (mode == Mode::Direct) {
        if (std::vector<int64_t> wk = batch_warm_key(rows); !m_.batch(0).tp_warmed.count(wk)) {
            const auto cap_t0 = std::chrono::steady_clock::now();
            auto do_cap = [&](int rank, std::string& er) -> bool {
                const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
                Work& w = rank == 0 ? w_ : r1_.w;
                core::CapturedGraph gr;
                const bk::PdlScope pdl(true, true);
                if (!gr.begin(st, er)) return false;
                bool ok = true;
                try {
                    embed_streams(m_.embedding(), w.io, rows, g_.n_embd, w.streams, st);
                    body_tp2(rank, w, rows, 0, keys, true, -1, batch_vhead_mode_);
                    if (batch_div_) div_batch_tp2(rank, w, rows, keys);
                } catch (const std::exception& e) {
                    er = e.what();
                    ok = false;
                }
                std::string end_err;
                if (!gr.end(st, end_err, core::CapturedGraph::Priority::Captured) && ok) er = end_err, ok = false;
                return ok;
            };
            bool c0 = false, c1 = false;
            std::string e0, e1;
            m_.tp_worker().run_pair([&] { c0 = do_cap(0, e0); }, [&] { c1 = do_cap(1, e1); });
            capture_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cap_t0).count();
            if (!c0 || !c1) {
                (void) cudaGetLastError();
                m_.tp_worker().run([] { (void) cudaGetLastError(); });
                err = "the batch window's kernels did not load: " + (!c0 ? e0 : e1);
                return false;
            }
            m_.batch(0).tp_warmed.insert(std::move(wk));
        }
        window_cold_ = true;
    }

    for (const Seg& sg : segs_) sg.s->lookups_ += (int64_t) sg.rows * g_.n_used * g_.n_moe;
    bool ok0 = false, ok1 = false;
    std::string e0, e1;
    const int32_t* io = io_h_ + (size_t) batch_slot_ * 2 * w_.R;
    auto run_rank = [&](int rank, std::string& er) -> bool {
        const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
        Work& w = rank == 0 ? w_ : r1_.w;
        BatchScratch& br = rank == 0 ? b0 : b1;
        cudaMemcpyAsync(w.io, io, (size_t) 2 * w.R * 4, cudaMemcpyHostToDevice, st);
        if (!batch_no_head_) cudaMemcpyAsync(br.tp_keep_d, keep_h_ + batch_slot_, sizeof(int32_t), cudaMemcpyHostToDevice, st);
        cudaEventRecord(rank == 0 ? stage_ev_[batch_slot_] : r1_.stage_ev[batch_slot_], st);
        if (!m_.tp_gate().arrive(rank)) { er = "tensor-mode launch gate aborted"; return false; }
        try {
            const bk::PdlScope pdl(true, true);
            if (mode == Mode::Replay) {
                if (!br.tp_batch_graphs.at(bkey).launch(st, er)) { m_.tp_abort_all(); return false; }
            } else {
                embed_streams(m_.embedding(), w.io, rows, g_.n_embd, w.streams, st);
                body_tp2(rank, w, rows, 0, keys, true, -1, batch_vhead_mode_);
                if (batch_div_) div_batch_tp2(rank, w, rows, keys);
            }
            scatter_batch_tp2(rank, w, batch_vhead_mode_);
        } catch (const std::exception& e) {
            m_.tp_abort_all();
            er = e.what();
            return false;
        }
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
    TpExpertStore* ex = m_.tp_experts();
    ex->issue_copies(m_.tp_worker());
    const uint64_t log = ex->end_window_r0(rows, stream_);
    int head_at = 0;
    for (const Seg& sg : segs_) {
        Session& t = *sg.s;
        t.div_win_ = t.div_ready_ = false;
        t.head_full_ = sg.head == 0 || sg.keep == 0;
        t.head_exact_ = sg.head == 0 || (batch_vhead_mode_ == 0 && sg.keep == 0);
        t.last_tp_greedy_ = sg.head > 0 && sg.keep == 1;
        if (sg.head > 0) {
            t.logits_ = b0.logits + (size_t) head_at * g_.n_vocab;
            head_at += sg.head;
        }
        t.win_pos_ = sg.pos, t.win_rows_ = sg.rows, t.win_row0_ = sg.row0, t.win_log_ = log;
    }
    return !ex->failed(err);
}

void Session::batch_take_tp2(const model::BatchView& v, int i) {
    const model::DecodeRequest& r = v.reqs[i];
    hist_.insert(hist_.end(), r.tokens, r.tokens + r.n_tokens);
    win_tok_.assign(r.tokens, r.tokens + r.n_tokens);
    head_rows_ = v.head[i];
    if (head_rows_ > 0 && r.logits &&
        cudaMemcpyAsync(r.logits, logits_ + (size_t) (head_rows_ - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4,
                        cudaMemcpyDeviceToHost, v.stream) != cudaSuccess)
        stale_ = true;
}

const int32_t* Session::batch_draw_tp2(const model::BatchView& v, int i, std::string& err) {
    const model::DecodeRequest& r = v.reqs[i];
    const int h = v.head[i];
    if (!last_tp_greedy_) return draw(r, 0, h, v.stream, err);
    bk::SamplerParams sp;
    if (r.sampling) sp = *r.sampling;
    else sp.greedy = true, sp.temperature = 0.f;
    sp.logit_bias = draws_.bias();
    sampling_ = sp;
    history_len_ = 0;
    if (cudaMemcpyAsync(pick_h_, pick_, (size_t) h * 4, cudaMemcpyDeviceToHost, v.stream) != cudaSuccess) {
        err = "the pick failed";
        return nullptr;
    }
    return pick_h_;
}

bool Session::batch_end_tp2(std::optional<cudaError_t> synced) {
    bool s0 = synced.has_value() ? *synced == cudaSuccess : false, s1 = false;
    if (!synced.has_value()) s0 = core::window_sync::host_sync(stream_) == cudaSuccess;
    m_.tp_worker().run([&] { s1 = core::window_sync::host_sync(r1_.stream) == cudaSuccess; });
    bool ok = synced.has_value() && s0 && s1;
    if (!s0 || !s1 || m_.tp_timed_out_any()) {
        m_.tp_recover_or_exit(2000);
        ok = false;
    }
    std::string err;
    if (ok && cudaGetLastError() != cudaSuccess) ok = false;
    if (ok && m_.tp_experts()->failed(err)) ok = false;
    for (size_t i = 0; i < segs_.size(); ++i) {
        const Seg& sg = segs_[i];
        if (ok) {
            sg.s->stale_ = false;
            sg.s->cells_valid_ = sg.pos + sg.rows;
            if (batch_div_) {
                BatchScratch& b0 = m_.batch(0);
                sg.s->div_win_ = true;
                sg.s->div_pick_.assign(sg.s->pick_h_, sg.s->pick_h_ + sg.rows);
                sg.s->div_a_ = b0.tp_div_h[i];
                sg.s->div_tok_ = b0.tp_div_h[kTpMaxSlots + i];
                std::memcpy(&sg.s->div_prob_, b0.tp_div_h + 2 * kTpMaxSlots + i, sizeof(float));
            }
        } else {
            sg.s->head_rows_ = 0;
        }
    }
    segs_.clear();
    any_head_ = false;
    batch_div_ = false;
    return ok && s1;
}

model::Result Session::decode_single_batch_tp2(const model::DecodeRequest& r) {
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "mistral5: the window runs past the context"};
    if (model::Result b = ensured(r.pos + r.n_tokens); !b.ok()) return b;
    model::BatchWindow w;
    std::string err;
    if (!w.build(&r, 1, m_.batch_rows(), m_.context(), err)) return {model::Status::Error, "mistral5: " + err};
    const int head = r.row_tokens ? r.n_tokens : (r.next_token || r.logits) ? 1 : 0;
    model::BatchSession* self = this;
    const model::BatchView v{w, &self, &r, &head, 1, stream_};
    if (!batch_stage_tp2(v, err)) return {model::Status::Error, "mistral5: " + err};
    bool open = true;
    struct End {
        Session& s;
        bool& open;
        ~End() {
            if (open) s.batch_end_tp2(std::nullopt);
        }
    } end{*this, open};
    if (!batch_forward_tp2(v, err)) return {model::Status::Error, "mistral5: " + err};
    batch_take_tp2(v, 0);
    const int32_t* picks = head > 0 ? batch_draw_tp2(v, 0, err) : nullptr;
    if (head > 0 && picks == nullptr) return {model::Status::Error, "mistral5: " + err};
    const cudaError_t synced = core::window_sync::host_sync(stream_);
    open = false;
    if (!batch_end_tp2(synced) || synced != cudaSuccess)
        return {model::Status::Error, "mistral5: the tensor pair's window failed"};
    if (head > 0) {
        if (r.row_tokens) std::copy(picks, picks + head, r.row_tokens);
        if (r.next_token) *r.next_token = picks[head - 1];
    }
    return {};
}

model::Result Session::decode_kept(model::ModelSession* const* sessions, const int* kept, int n) {
    if (!m_.tp2()) return {};
    for (int i = 0; i < n; ++i) {
        const Session* s = static_cast<const Session*>(sessions[i]);
        if (s->win_rows_ > 0 && kept[i] > 0)
            m_.tp_experts()->settle_rows(s->win_log_, s->win_row0_, std::min(kept[i], s->win_rows_));
    }
    return {};
}

}  // namespace basalt::models::mistral5
