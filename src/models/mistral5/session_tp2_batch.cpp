// src/models/mistral5/session_tp2_batch.cpp - tensor-mode batch windows (model/batch_driver.hpp). Reuses the leader's
// BatchScratch with fused device-table GDP and SDSA (preserving #4094 host-VMM write_kv/barrier and #5084 4-way VRAM
// tail-cache coherence), two-stage mx_vhead (including kVheadDepth for min_p), draft-in-verify (div_batch_tp2), batched
// MTP settle, and composition-agnostic dual-GPU CUDA graphs.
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
#include <cstring>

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
    const bool hs = b0.r0_logits != nullptr;
    float* y = br.r0_logits;
    const int n = rank == 0 ? r0n : r1n;
    const bool use_strided = rank == 0 && !hs;
    if (vhead_mode > 0) {
        const float vdepth = vhead_mode > 1 ? kVheadDepth : 0.0f;
        float* dst = use_strided ? b0.logits : y;
        const int64_t ld = use_strided ? V : 0;
        bk::mx_vhead_score(m_.vproxy(rank), w.xq, dst, E, n, H, br.tp_vhead_scr, st, nullptr, ld, vdepth);
        bk::tp_allmax_f32(bk::mx_vhead_cutoffs(br.tp_vhead_scr), H, sync, st);
        bk::mx_vhead_rescore(m_.head(rank).w, w.xq, dst, E, n, H, br.tp_vhead_scr, st, nullptr, ld);
    } else if (use_strided) {
        bk::native_mxfp8_mmvq_strided(m_.head(0).w, w.xq, b0.logits, E, r0n, V, H, st);
    } else {
        mx8_tp2(m_.head(rank), w, w.xq, H, y, st);
    }
    if (rank == 0) {
        bk::tp_head_finish(b0.logits, b0.picks, b0.r1_logits_dev0, b0.tp_keep_d, H, r0n, V, sync, st, hs, hs ? y : nullptr);
    } else {
        float* peer_dst = m_.tp_link() == bk::TpLink::P2P ? (hs ? b0.logits : b0.logits + r0n) : b0.r1_logits_dev1;
        const int ld_dst = m_.tp_link() == bk::TpLink::P2P ? V : r1n;
        bk::tp_head_push(y, peer_dst, br.tp_keep_d, H, r0n, r1n, ld_dst, sync, st, hs);
    }
}

// Scatter per-segment hidden states (tap) and head outputs from BatchScratch to each session outside the graph.
void Session::scatter_batch_tp2(int rank, const Work& w, int vhead_mode) {
    (void) vhead_mode;
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
    const int E = g_.n_embd;
    BatchScratch& b0 = m_.batch(0);
    BatchScratch& br = m_.batch(rank);
    const int rows = segs_.empty() ? 0 : segs_.back().row0 + segs_.back().rows;
    if (rows > 0) copy_rows_to_ptrs(w.hn, br.tap_row, rows, E, st);
    int at = 0;
    for (size_t i = 0; i < segs_.size(); ++i) {
        const Seg& sg = segs_[i];
        Session& t = *sg.s;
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
        m_.tp_experts()->settle_rows(pl.s->win_row0_, pl.n, pl.s->win_seq_);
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

    const bool tail = m_.kv_host_vmm();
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
            if (pl.full_win && !s.win_inplace_) cudaMemcpyAsync(rgs, rgs_win, s.gs_floats_ * 4, cudaMemcpyDeviceToDevice, st);
            else if (!pl.full_win) gdp_scan_layers(rrec_conv, (int64_t) rw.R * cc, rrec_ab, (int64_t) rw.R * abw, abw, rgs, (int64_t) sf,
                                                   g_.gdp_layers(), pl.n, gs, st);
            if (!s.win_conv_inplace_)
                gdp_conv_commit(rrec_in, cc, (int64_t) rw.R * cc, rgconv, g_.gdp_layers(), pl.n, gs, st);
        }
        if (m_total > 0) {
            const size_t slot_off = (size_t) aslot * L * kBatchCap;
            const size_t mtp_off = (size_t) (L - 1) * kBatchCap;
            const uint8_t** h_kv = br.row_kv_h + slot_off + mtp_off;
            const uint8_t** h_idx = br.row_idx_h + slot_off + mtp_off;
            int32_t** h_tt = tail ? br.row_tail_tags_h + slot_off + mtp_off : nullptr;
            int at = 0;
            for (const Plan& pl : plans) {
                if (pl.m == 0) continue;
                Session& s = *pl.s;
                const SdsaCache& mc = rank == 0 ? s.mtp_cache_ : s.r1_.mtp_cache;
                for (int i = 0; i < pl.m; ++i) {
                    h_kv[at + i] = mc.kv;
                    h_idx[at + i] = mc.idx;
                    if (tail) h_tt[at + i] = mc.tail_tags;
                }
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
            const size_t bytes = (size_t) m_total * sizeof(void*);
            cudaMemcpyAsync(br.row_kv + mtp_off, h_kv, bytes, cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(br.row_idx + mtp_off, h_idx, bytes, cudaMemcpyHostToDevice, st);
            if (tail) cudaMemcpyAsync(br.row_tail_tags + mtp_off, h_tt, bytes, cudaMemcpyHostToDevice, st);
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
        s.win_inplace_ = false;
        s.win_conv_inplace_ = false;
    }
    return true;
}

bool Session::batch_stage_tp2(const model::BatchView& v, std::string& err) {
    m_.bump_batch_round_gen();
    for (const int32_t t : v.w.tokens)
        if (t < 0 || t >= g_.n_vocab) {
            err = "token " + std::to_string(t) + " is out of the vocabulary";
            return false;
        }
    if (v.w.rows > m_.batch(0).w.R || v.w.rows > m_.batch_rows()) {
        err = "a batch window of " + std::to_string(v.w.rows) + " rows (at most " + std::to_string(m_.batch_rows()) + ")";
        return false;
    }
    for (int i = 0; i < v.n; ++i)
        if (v.w.segs[(size_t) i].rows > w_.R) {
            err = "a batch segment exceeds its slot record width";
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
    bool all_head = true, no_head = true, mix_full_fold = true;
    int max_topk = 0;
    const bool any_paged = m_.kv_host_vmm();
    int64_t most_keys = 1;
    for (int i = 0; i < v.n; ++i) {
        Session* s = static_cast<Session*>(v.ss[i]);
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        const int64_t keys = s->keys_of(sg.pos0 + sg.rows - 1);
        most_keys = std::max(most_keys, keys);
        Seg seg{s, sg.row0, sg.rows, sg.pos0, keys, v.head[i], 0};
        all_head = all_head && seg.head == seg.rows;
        no_head = no_head && seg.head == 0;
        if (seg.head == 0 && seg.rows != kRows) mix_full_fold = false;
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
    const bool vhead_ok = heads > 0 && m_.vproxy(0) && m_.vproxy(1) && m_.batch(0).tp_vhead_scr && m_.batch(1).tp_vhead_scr &&
                          bk::mx_vhead_supported(g_.n_embd, (int) m_.head(0).rows, heads) &&
                          bk::mx_vhead_supported(g_.n_embd, (int) m_.head(1).rows, heads);
    batch_vhead_mode_ = !vhead_ok ? 0 : all_topk ? 1 : all_depth ? 2 : 0;
    batch_any_paged_ = any_paged;
    batch_all_head_ = all_head && heads > 0;
    batch_no_head_ = no_head;
    batch_mix_full_fold_ = mix_full_fold;
    batch_heads_ = heads;
    batch_n_sseg_ = 0;
    for (const Seg& sg : segs) batch_n_sseg_ += (sg.rows + 3) / 4;
    if (batch_n_sseg_ > bk::kWindowSegsMax) batch_n_sseg_ = 0;
    // Gate batch draft-in-verify on VRAM-resident MTP KV (avoiding BF16 PCIe amplification on rejected rows) and
    // total verify rows <= 2x solo window width (where running MTP over all rows beats a separate step).
    const int div_row_cap = 2 * (m_.drafts() + 1);
    const Work& bw = m_.batch(0).w;
    bool can_div = keep_mode == 1 && batch_all_head_ && !any_paged && m_.mtp(0) != nullptr && m_.draft_map(0) &&
                   m_.draft_map(1) && v.n <= kTpMaxSlots && v.w.rows <= div_row_cap && batch_n_sseg_ > 0 &&
                   (int64_t) v.w.rows * most_keys <= bw.score_cap && v.w.rows <= bw.R &&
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
        const bool tail = m_.kv_host_vmm();
        const size_t slot_off = (size_t) aslot * L * kBatchCap;
        const uint8_t** h_kv = br.row_kv_h + slot_off;
        const uint8_t** h_idx = br.row_idx_h + slot_off;
        const uint8_t** h_td = tail ? br.row_tail_data_h + slot_off : nullptr;
        int32_t** h_tt = tail ? br.row_tail_tags_h + slot_off : nullptr;
        SdsaSeg* sh = br.sseg_h + (size_t) aslot * L * bk::kWindowSegsMax;
        for (int l = 0; l < n_layers; ++l) {
            int si = 0;
            for (const Seg& sg : segs_) {
                const SdsaCache& sc = (l + 1 == L)
                                          ? (rank == 0 ? sg.s->mtp_cache_ : sg.s->r1_.mtp_cache)
                                          : (rank == 0 ? sg.s->caches_[(size_t) l] : sg.s->r1_.caches[(size_t) l]);
                for (int r = sg.row0; r < sg.row0 + sg.rows; ++r) {
                    const size_t idx = (size_t) l * kBatchCap + r;
                    h_kv[idx] = sc.kv;
                    h_idx[idx] = sc.idx;
                    if (tail) { h_td[idx] = sc.tail_data; h_tt[idx] = sc.tail_tags; }
                }
                for (int off = 0; off < sg.rows && si < bk::kWindowSegsMax; off += 4)
                    sh[(size_t) l * bk::kWindowSegsMax + si++] = SdsaSeg{sc.idx, sg.row0 + off, std::min(4, sg.rows - off)};
            }
        }
        const size_t tab_bytes = (size_t) n_layers * kBatchCap * sizeof(void*);
        cudaMemcpyAsync(br.row_kv, h_kv, tab_bytes, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(br.row_idx, h_idx, tab_bytes, cudaMemcpyHostToDevice, st);
        if (tail) {
            cudaMemcpyAsync(br.row_tail_data, h_td, tab_bytes, cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(br.row_tail_tags, h_tt, tab_bytes, cudaMemcpyHostToDevice, st);
        }
        cudaMemcpyAsync(br.sseg, sh, (size_t) n_layers * bk::kWindowSegsMax * sizeof(SdsaSeg), cudaMemcpyHostToDevice, st);
        GdpSeg* gs = br.gseg_h + (size_t) aslot * bk::kWindowSegsMax;
        uint8_t* seg_of = br.seg_of_h + (size_t) aslot * kBatchCap;
        float** tap_row = br.tap_row_h + (size_t) aslot * kBatchCap;
        int end = 0;
        for (size_t i = 0; i < segs_.size(); ++i) {
            const Session& t = *segs_[i].s;
            if (rank == 0)
                gs[i] = GdpSeg{t.gconv_, t.rec_in_, t.rec_conv_, t.rec_ab_, t.gs_,
                               segs_[i].rows == 1 ? t.gs_ : t.gs_win_, segs_[i].row0, segs_[i].rows};
            else
                gs[i] = GdpSeg{t.r1_.gconv, t.r1_.rec_in, t.r1_.rec_conv, t.r1_.rec_ab, t.r1_.gs,
                               segs_[i].rows == 1 ? t.r1_.gs : t.r1_.gs_win, segs_[i].row0, segs_[i].rows};
            float* rtap = rank == 0 ? t.tap_ : t.r1_.tap;
            for (int r = 0; r < segs_[i].rows; ++r) {
                const int wr = segs_[i].row0 + r;
                seg_of[wr] = (uint8_t) i;
                tap_row[wr] = rtap + (size_t) r * g_.n_embd;
            }
            end = std::max(end, segs_[i].row0 + segs_[i].rows);
        }
        cudaMemcpyAsync(br.gseg, gs, segs_.size() * sizeof(GdpSeg), cudaMemcpyHostToDevice, st);
        if (end > 0) {
            cudaMemcpyAsync(br.seg_of, seg_of, (size_t) end, cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(br.tap_row, tap_row, (size_t) end * sizeof(float*), cudaMemcpyHostToDevice, st);
        }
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
        batch_n_sseg_ = 0;
        err = "tensor-mode batch auxiliary stage failed";
        return false;
    }
    int32_t* io = io_h_ + (size_t) batch_slot_ * 2 * w_.R;
    std::fill(io, io + 2 * w_.R, 0);
    std::copy(v.w.tokens.begin(), v.w.tokens.end(), io);
    std::copy(v.w.positions.begin(), v.w.positions.end(), io + w_.R);
    keep_h_[batch_slot_] = keep_mode;
    for (const Seg& sg : segs_) {
        sg.s->stale_ = true;
        sg.s->batch_take_failed_ = false;
    }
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
    BatchScratch& b0 = m_.batch(0);
    BatchScratch& b1 = m_.batch(1);
    const bool can_cap = (batch_all_head_ || batch_no_head_ || batch_mix_full_fold_) && batch_n_sseg_ > 0 &&
                         (int64_t) rows * keys <= b0.w.score_cap && rows <= 32 && nseg <= 8 &&
                         batch_n_sseg_ <= 32 && batch_heads_ <= 31;
    const uint64_t bkey = can_cap
                              ? (((uint64_t) keys << 25) | ((uint64_t) (batch_div_ ? 1 : 0) << 24) |
                                 ((uint64_t) (batch_any_paged_ ? 1 : 0) << 23) |
                                 ((uint64_t) batch_heads_ << 18) | ((uint64_t) batch_vhead_mode_ << 16) |
                                 ((uint64_t) batch_n_sseg_ << 10) | ((uint64_t) nseg << 6) | (uint64_t) rows)
                              : 0;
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

    constexpr size_t kMaxTpBatchGraphs = 64;
    if (mode == Mode::Capture) {
        const auto cap_t0 = std::chrono::steady_clock::now();
        if (b0.tp_batch_graphs.size() >= kMaxTpBatchGraphs) {
            std::vector<uint64_t> evict;
            while (b0.tp_batch_graphs.size() >= kMaxTpBatchGraphs) {
                auto best = b0.tp_batch_graphs.begin();
                bool best_stale = (best->first >> 25) != (uint64_t) keys;
                uint64_t best_use = b0.tp_batch_lru.count(best->first) ? b0.tp_batch_lru[best->first] : 0;
                for (auto it = std::next(best); it != b0.tp_batch_graphs.end(); ++it) {
                    const bool stale = (it->first >> 25) != (uint64_t) keys;
                    const uint64_t u = b0.tp_batch_lru.count(it->first) ? b0.tp_batch_lru[it->first] : 0;
                    if (stale != best_stale ? stale : u < best_use) { best = it; best_stale = stale; best_use = u; }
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
                Work& w = rank == 0 ? b0.w : b1.w;
                try {
                    const bk::PdlScope pdl(true, true);
                    if (!gr.begin(st, er)) return false;
                    embed_streams(m_.embedding(), w.io, rows, g_.n_embd, w.streams, st);
                    body_tp2(rank, w, rows, 0, keys, true, -1, false);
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
        if (std::vector<int64_t> wk = batch_warm_key(rows); !b0.tp_warmed.count(wk)) {
            const auto cap_t0 = std::chrono::steady_clock::now();
            auto do_cap = [&](int rank, std::string& er) -> bool {
                const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
                Work& w = rank == 0 ? b0.w : b1.w;
                core::CapturedGraph gr;
                const bk::PdlScope pdl(true, true);
                if (!gr.begin(st, er)) return false;
                bool ok = true;
                try {
                    embed_streams(m_.embedding(), w.io, rows, g_.n_embd, w.streams, st);
                    body_tp2(rank, w, rows, 0, keys, true, -1, false);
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
            b0.tp_warmed.insert(std::move(wk));
        }
        window_cold_ = true;
    }

    bool ok0 = false, ok1 = false;
    std::string e0, e1;
    const int32_t* io = io_h_ + (size_t) batch_slot_ * 2 * w_.R;
    auto run_rank = [&](int rank, std::string& er) -> bool {
        const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
        Work& w = rank == 0 ? b0.w : b1.w;
        BatchScratch& br = rank == 0 ? b0 : b1;
        cudaMemcpyAsync(w.io, io, (size_t) 2 * w_.R * 4, cudaMemcpyHostToDevice, st);
        if (!batch_no_head_) cudaMemcpyAsync(br.tp_keep_d, keep_h_ + batch_slot_, sizeof(int32_t), cudaMemcpyHostToDevice, st);
        cudaEventRecord(rank == 0 ? stage_ev_[batch_slot_] : r1_.stage_ev[batch_slot_], st);
        if (!m_.tp_gate().arrive(rank)) { er = "tensor-mode launch gate aborted"; return false; }
        try {
            const bk::PdlScope pdl(true, true);
            if (mode == Mode::Replay) {
                if (!br.tp_batch_graphs.at(bkey).launch(st, er)) { m_.tp_abort_all(); return false; }
            } else {
                embed_streams(m_.embedding(), w.io, rows, g_.n_embd, w.streams, st);
                body_tp2(rank, w, rows, 0, keys, true, -1, false);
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
        if (const cudaError_t qe = cudaStreamQuery(st); qe != cudaSuccess && qe != cudaErrorNotReady) {
            m_.tp_abort_all();
            er = std::string("CUDA: ") + cudaGetErrorString(qe);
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
    ex->end_window_r0(rows, stream_);
    const uint64_t seq = ex->last_window_seq();
    const uint64_t gen = m_.batch_round_gen();
    int head_at = 0;
    for (const Seg& sg : segs_) {
        Session& t = *sg.s;
        t.div_win_ = t.div_ready_ = false;
        t.head_full_ = sg.head == 0 || sg.keep == 0;
        t.head_exact_ = sg.head == 0 || (batch_vhead_mode_ == 0 && sg.keep == 0);
        t.last_tp_greedy_ = sg.head > 0 && sg.keep == 1;
        t.batch_logits_ = nullptr;
        if (sg.head > 0) {
            t.batch_logits_ = b0.logits + (size_t) head_at * g_.n_vocab;
            t.batch_logits_gen_ = gen;
            head_at += sg.head;
        }
        t.win_pos_ = sg.pos, t.win_rows_ = sg.rows, t.win_inplace_ = sg.rows == 1, t.win_conv_inplace_ = sg.rows == 1,
        t.win_row0_ = sg.row0, t.win_seq_ = seq;
    }
    return !ex->failed(err);
}

void Session::batch_take_tp2(const model::BatchView& v, int i) {
    const model::DecodeRequest& r = v.reqs[i];
    hist_.insert(hist_.end(), r.tokens, r.tokens + r.n_tokens);
    win_tok_.assign(r.tokens, r.tokens + r.n_tokens);
    head_rows_ = v.head[i];
    if (head_rows_ > 0 && r.logits &&
        cudaMemcpyAsync(r.logits, active_logits() + (size_t) (head_rows_ - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4,
                        cudaMemcpyDeviceToHost, v.stream) != cudaSuccess) {
        stale_ = true;
        batch_take_failed_ = true;
    }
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
        if (ok && !sg.s->batch_take_failed_) {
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
    batch_n_sseg_ = 0;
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

void Session::sdsa_select_tp2(int rank, Work& w, const SdsaCache& c, const float* q, int64_t ld, const int32_t* pos,
                              int rows, int64_t keys, int state, const bk::TpSync* barrier) {
    const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
    const int H = g_.idx_heads, TK = g_.top_k;
    const float scale = 1.0f / std::sqrt((float) g_.head_dim);
    const size_t q8_row_bytes = (size_t) g_.n_head * (size_t) (g_.head_dim / 32) * 36;
    const int sh = m_.idx_sharded() ? rank : -1;
    const int64_t local_ld = idx_local_len(keys, sh >= 0 ? 0 : -1);
    auto run_select = [&](const float* scores, int64_t sld, const int32_t* p, int n, int64_t gkeys, int32_t* sel) {
        if (sh >= 0) {
            auto* cand = reinterpret_cast<uint64_t*>(w.top_scr);
            void* tscr = static_cast<uint8_t*>(w.top_scr) + idx_local_cand_bytes(n, TK);
            idx_topk_local_cand(scores, sld, p, n, TK, gkeys, sh, cand, tscr, st);
            tp_idx_topk_merge(cand, p, n, TK, sel, *barrier, st);
        } else {
            idx_topk(scores, sld, p, n, TK, gkeys, sel, w.top_scr, st);
        }
    };
    if (segs_.empty() || state == -1) {
        const int pass =
            (int) std::max<int64_t>(1, std::min<int64_t>(w.pass, w.score_cap / std::max<int64_t>(local_ld, 1)));
        for (int r0 = 0; r0 < rows; r0 += pass) {
            const int n = std::min(pass, rows - r0);
            idx_scores(w.qf + (size_t) r0 * H * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0, n, H, TK, c, keys,
                       w.scores, local_ld, st, sh);
            run_select(w.scores, local_ld, pos + r0, n, keys, w.sel);
            if (r0 == 0 && sh < 0 && m_.kv_host_vmm() && barrier) tp_barrier(*barrier, st);
            sdsa_attend_q8_1(q + (size_t) r0 * ld, ld, pos + r0, w.sel, n, g_.n_head, TK, scale, c, keys, w.attn_scr,
                             static_cast<uint8_t*>(w.xq) + (size_t) r0 * q8_row_bytes, st);
        }
        return;
    }
    const BatchScratch& br = m_.batch(rank);
    const int tab_l = state == kMtpState ? g_.sdsa_layers() : state;
    const size_t tab_off = (size_t) tab_l * kBatchCap;
    const bool tail = m_.kv_host_vmm();
    if (batch_n_sseg_ > 0 && (int64_t) rows * local_ld <= w.score_cap) {
        const size_t sseg_off = (size_t) tab_l * bk::kWindowSegsMax;
        idx_scores_segs_d(w.qf, w.qw, pos, br.sseg + sseg_off, batch_n_sseg_, H, TK, idx_stride(c), keys, w.scores,
                          local_ld, st, sh);
        run_select(w.scores, local_ld, pos, rows, keys, w.sel);
        if (sh < 0 && tail && barrier) tp_barrier(*barrier, st);
        sdsa_attend_q8_1(q, ld, pos, w.sel, rows, g_.n_head, TK, scale, c, keys, w.attn_scr, w.xq, st,
                         br.row_kv + tab_off, tail ? br.row_tail_data + tab_off : nullptr,
                         tail ? br.row_tail_tags + tab_off : nullptr);
        return;
    }
    int64_t most = 1;
    for (const Seg& sg : segs_) {
        const SdsaCache& sc = seg_cache_tp2(rank, sg, state);
        const int64_t sg_ld = idx_local_len(sg.keys, sh >= 0 ? 0 : -1);
        const int pass =
            (int) std::max<int64_t>(1, std::min<int64_t>(w.pass, w.score_cap / std::max<int64_t>(sg_ld, 1)));
        for (int r0 = 0; r0 < sg.rows; r0 += pass) {
            const int n = std::min(pass, sg.rows - r0);
            idx_scores(w.qf + (size_t) (sg.row0 + r0) * H * g_.idx_dim, w.qw + (size_t) (sg.row0 + r0) * H,
                       pos + sg.row0 + r0, n, H, TK, sc, sg.keys, w.scores, sg_ld, st, sh);
            run_select(w.scores, sg_ld, pos + sg.row0 + r0, n, sg.keys, w.sel + (size_t) (sg.row0 + r0) * TK);
        }
        most = std::max(most, sg.keys);
    }
    if (sh < 0 && tail && barrier) tp_barrier(*barrier, st);
    const SdsaCache& c0 = seg_cache_tp2(rank, segs_[0], state);
    sdsa_attend_q8_1(q, ld, pos, w.sel, rows, g_.n_head, TK, scale, c0, most, w.attn_scr, w.xq, st,
                     br.row_kv + tab_off, tail ? br.row_tail_data + tab_off : nullptr,
                     tail ? br.row_tail_tags + tab_off : nullptr);
}

}  // namespace basalt::models::mistral5
