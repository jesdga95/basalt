// src/models/mistral5/session_mtp.cpp - the MTP block: its caches over the conversation's rows (each position's entry
// reads the next token's embedding and the model's final state there) and its chain of drafts after an anchor.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/capture_or_direct.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "models/mistral5/draft_batch_collect.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/residency.hpp"

#include <algorithm>
#include <cmath>
#include <utility>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

// The MTP caches of positions pos0 .. pos0 + rows: row i reads the embedding of next[i] and the final state h[i].
bool Session::mtp_history(Work& w, int64_t pos0, int rows, const int32_t* next, const float* h, std::string& err) {
    const MtpWeights& mt = *m_.mtp();
    const int E = g_.n_embd;
    const bool chunk = &w != &w_;
    for (int r0 = 0; r0 < rows; r0 += w.R) {
        const int n = std::min(w.R, rows - r0);
        if (chunk) prompt_->stage(next + r0, n, pos0 + r0, stream_);
        else stage(w, next + r0, n, pos0 + r0);
        embed_rows(m_.embedding(), w.io, n, E, w.xr, stream_);
        mtp_concat(w.xr, h + (size_t) r0 * E, mt.enorm, mt.hnorm, g_.rms_eps, n, E, w.proj, stream_);   // proj: 2 E a row and more
        mx8(w, mt.eh, w.proj, n, w.xf);
        bk::rms_norm_rows(w.xf, mt.attn_norm, n, E, g_.rms_eps, w.xa, stream_);
        sdsa_keys(w, mt.sdsa, mtp_cache_, w.xa, n, w.io + w.R, true);
    }
    return check(err);
}

// A draft_batch settles its slots one after the other: each slot's MTP rows join one call instead of a call of their own
// (about ten small kernels each). The rows' states are copied now, before the slot's last-state copy overwrites h_last_.
bool Session::history_queue(int64_t pos0, int rows, const int32_t* next, const float* h) {
    BatchScratch& b = m_.batch();
    BatchScratch::History& q = b.hist;
    if (!q.on || q.rows + rows > q.cap || (int) q.items.size() >= bk::kWindowSegsMax) return false;
    const size_t E = (size_t) g_.n_embd;
    float* dst = b.dr.cat + (size_t) q.rows * E;
    cudaMemcpyAsync(dst, h, (size_t) rows * E * 4, cudaMemcpyDeviceToDevice, stream_);
    for (int i = 0; i < rows; ++i) {
        q.tok.push_back(next[i]);
        q.pos.push_back((int32_t) (pos0 + i));
    }
    q.items.push_back({this, q.rows, rows});
    q.rows += rows;
    return true;
}

// The queued slots' MTP cache rows in one pass over every row, each segment's keys to its own session's cache (the rows
// are what mtp_history makes of them alone, row by row).
bool Session::history_flush(std::string& err) {
    BatchScratch& b = m_.batch();
    BatchScratch::History& q = b.hist;
    if (q.items.empty()) return true;
    const MtpWeights& mt = *m_.mtp();
    Work& w = b.w;
    const int E = g_.n_embd, rows = q.rows;
    const int slot = (int) (b.stage_n++ % kStage);
    core::window_sync::host_sync(b.stage_ev[slot]);
    int32_t* io = b.io_h + batch_io_slot_offset(slot, w.R);
    std::fill(io, io + (size_t) kHistoryIoPlanes * w.R, 0);
    std::copy(q.tok.begin(), q.tok.end(), io);
    std::copy(q.pos.begin(), q.pos.end(), io + w.R);
    cudaMemcpyAsync(w.io, io, (size_t) kHistoryIoPlanes * w.R * 4, cudaMemcpyHostToDevice, stream_);
    segs_.clear();
    for (const BatchScratch::History::Item& it : q.items) segs_.push_back({it.s, it.row0, it.rows, (int64_t) q.pos[(size_t) it.row0], 1});
    stage_row_kv(slot, true);   // the MTP block's row table for these rows: each row's own session's cache
    cudaEventRecord(b.stage_ev[slot], stream_);
    try {
        embed_rows(m_.embedding(), w.io, rows, E, w.xr, stream_);
        mtp_concat(w.xr, b.dr.cat, mt.enorm, mt.hnorm, g_.rms_eps, rows, E, w.proj, stream_);
        mx8(w, mt.eh, w.proj, rows, w.xf);
        bk::rms_norm_rows(w.xf, mt.attn_norm, rows, E, g_.rms_eps, w.xa, stream_);
        sdsa_keys(w, mt.sdsa, mtp_cache_, w.xa, rows, w.io + w.R, true, false, kMtpState);
    } catch (const std::exception& e) {
        segs_.clear();
        err = e.what();
        return false;
    }
    segs_.clear();
    q.items.clear(), q.tok.clear(), q.pos.clear();
    q.rows = 0;
    return check(err);
}

// The chain of `n` drafts of `rows` slots, a row each (the segments segs_ name, launches only), on the batch window's scratch:
// draft_chain's steps on the window kernels, each slot's attention on its own MTP cache.
void Session::draft_rows(int rows, int n, int64_t keys) {
    const MtpWeights& mt = *m_.mtp();
    BatchScratch& b = m_.batch();
    Work& w = b.w;
    const int E = g_.n_embd, S = m_.batch_rows();
    const float eps = g_.rms_eps;
    bk::SamplerParams greedy;
    greedy.greedy = true;
    greedy.temperature = 0.f;
    for (int j = 0; j < n; ++j) {
        const int32_t* pos = b.dr.io + (size_t) j * S;
        const int32_t* tok = b.dr.io + (size_t) (kMaxDrafts + j) * S;
        int32_t* pick = b.dr.io + (size_t) (kMaxDrafts + 1 + j) * S;
        embed_rows(m_.embedding(), tok, rows, E, w.xa, stream_);
        mtp_concat(w.xa, j == 0 ? b.dr.hin : w.hn, mt.enorm, mt.hnorm, eps, rows, E, b.dr.cat, stream_);
        mx8(w, mt.eh, b.dr.cat, rows, b.dr.x);
        bk::rms_norm_rows(b.dr.x, mt.moe.norm, rows, E, eps, w.xr, stream_);
        // the routed experts read the block's input before its mixer: with a peer card the route goes first on this
        // stream and the card's own experts run beside the mixer and the shared expert on the side stream (hiding the
        // peer wait), merged after them; on one card there is no peer wait to hide
        const bool fork = m_.experts()->off_card() && m_.experts()->peer();
        if (fork) {
            const int32_t* ids = moe_route(w, mt.moe, w.xr, rows, false);
            cudaEventRecord(fork_ev_, stream_);
            cudaStreamWaitEvent(side_, fork_ev_, 0);
            std::swap(stream_, side_);
            {
                const bk::PdlScope pdl(true, true);
                decode_own(w, mt.moe, rows, ids);
            }
            std::swap(stream_, side_);
            cudaEventRecord(join_ev_, side_);
        }
        bk::rms_norm_rows(b.dr.x, mt.attn_norm, rows, E, eps, w.xa, stream_);
        sdsa(w, mt.sdsa, mtp_cache_, w.xa, rows, pos, keys, w.upd, false, kMtpState);
        bk::add_rms_norm(b.dr.x, w.upd, nullptr, mt.ffn_norm, rows, E, eps, b.dr.res, w.xf, stream_);
        window_mlp(w, mt.moe.sh_up, mt.moe.sh_down, rows);
        if (fork) {
            cudaStreamWaitEvent(stream_, join_ev_, 0);
            moe_finish(w, mt.moe, rows, false, w.routed);
        } else {
            moe(w, mt.moe, w.xr, rows, false, w.routed);
        }
        bk::add_rms_norm(w.routed, w.upd, b.dr.res, mt.norm, rows, E, eps, nullptr, w.hn, stream_);
        const Mx8& head = m_.draft_head();
        mx8(w, head, w.hn, rows, b.logits);
        float* lp = b.dr.lp + (size_t) j * S * bk::kLogprobStride;   // a subset's probabilities side by side
        if (m_.draft_map() && bk::sample_greedy_top_prob(b.logits, rows, (int) head.rows, m_.draft_map(), pick, lp, stream_))
            continue;
        if (m_.draft_map()) {
            // the fused pick cannot run on this device: its three steps unfused, as qwen4exp's slots do
            bk::sample_tokens(b.logits, rows, (int) head.rows, nullptr, 0, greedy, pick, stream_);
            bk::row_top_prob(b.logits, rows, (int) head.rows, pick, lp, stream_);
            bk::map_ids(pick, m_.draft_map(), rows, stream_);
            continue;
        }
        bk::sample_tokens(b.logits, rows, (int) head.rows, nullptr, 0, greedy, pick, stream_);
        bk::row_logprobs(b.logits, rows, (int) head.rows, pick, 0, lp, b.dr.lp_scr, stream_);
    }
}

model::Result Session::draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                                   int count) {
    if (m_.tp2()) {
        // Mixed per-slot draft counts use the individual path; a shared chain runs the maximum count for every row.
        bool uniform = true;
        int first_n = -1;
        for (int i = 0; i < count; ++i) {
            const int k = std::min({n[i], m_.drafts(), kMaxDrafts});
            if (i == 0) first_n = k;
            else if (k != first_n) { uniform = false; break; }
        }
        if (count <= 1 || !uniform || !m_.mtp(0) || m_.batch_rows() < count || count > kTpMaxSlots || !m_.draft_map(0) || !m_.draft_map(1)) {
            for (int i = 0; i < count; ++i) {
                Session* s = static_cast<Session*>(peers[i]);
                if (model::Result r = s->draft_begin_tp2(anchors[i], pos[i], n[i]); !r.ok()) return r;
                if (s->ds_.pending > 0 && i + 1 < count) {
                    bool s0 = false, s1 = false;
                    m_.tp_worker().run_pair([&] { s0 = core::window_sync::host_sync(s->stream_) == cudaSuccess; },
                                            [&] { s1 = core::window_sync::host_sync(s->r1_.stream) == cudaSuccess; });
                    if (!s0 || !s1 || m_.tp_timed_out_any()) {
                        s->ds_.pending = 0;
                        m_.tp_recover_or_exit(2000);
                        return {model::Status::Error, "mistral5: tensor-mode drafter failed"};
                    }
                }
            }
            return {};
        }
        BatchScratch& b0 = m_.batch(0);
        BatchScratch& b1 = m_.batch(1);
        const int S = m_.batch_rows();
        // Pre-settle all valid peers in one batched dispatch so their MTP history rows read mt.eh/sdsa.qkv once.
        {
            std::string serr;
            if (!prompt_end(serr)) return {model::Status::Error, "mistral5: " + serr};
            std::vector<Session*> sp;
            std::vector<int64_t> spos;
            for (int i = 0; i < count; ++i) {
                Session* s = static_cast<Session*>(peers[i]);
                const int k = std::min({n[i], m_.drafts(), kMaxDrafts});
                if (k >= 1 && pos[i] >= 1 && pos[i] + k <= m_.context() && !s->stale_ && s->win_rows_ > 0 &&
                    pos[i] > s->win_pos_ && pos[i] - s->win_pos_ <= s->win_rows_ && s->ensured(pos[i] + k).ok())
                    sp.push_back(s), spos.push_back(pos[i]);
            }
            if (sp.size() > 1 && !settle_batch_tp2(sp.data(), spos.data(), (int) sp.size(), serr))
                return {model::Status::Error, "mistral5: " + serr};
        }
        std::vector<Session*> on;
        std::vector<int> at, ks;
        int most = 0;
        bool all_dv = true, any_dv = false;
        for (int i = 0; i < count; ++i) {
            Session* s = static_cast<Session*>(peers[i]);
            int k = n[i];
            if (model::Result r = s->draft_ready(pos[i], k); !r.ok()) return r;
            if (k == 0) { s->div_ready_ = false; continue; }
            const bool dv = s->div_ready_ && s->head_rows_ > 0 && pos[i] == s->div_pos_ &&
                            anchors[i] == s->div_anchor_ && s->mtp_next_ == pos[i] - 1;
            all_dv = all_dv && dv;
            any_dv = any_dv || dv;
            on.push_back(s), at.push_back(i), ks.push_back(k);
            most = std::max(most, k);
        }
        // Check draft-in-verify eligibility after settling, so mixed batches keep precomputed step-0 drafts.
        if (any_dv && !all_dv) {
            for (size_t r = 0; r < on.size(); ++r) {
                const int i = at[r];
                Session* s = on[r];
                if (model::Result res = s->draft_begin_tp2(anchors[i], pos[i], n[i]); !res.ok()) return res;
                if (s->ds_.pending > 0 && r + 1 < on.size()) {
                    bool s0 = false, s1 = false;
                    m_.tp_worker().run_pair([&] { s0 = core::window_sync::host_sync(s->stream_) == cudaSuccess; },
                                            [&] { s1 = core::window_sync::host_sync(s->r1_.stream) == cudaSuccess; });
                    if (!s0 || !s1 || m_.tp_timed_out_any()) {
                        s->ds_.pending = 0;
                        m_.tp_recover_or_exit(2000);
                        return {model::Status::Error, "mistral5: tensor-mode drafter failed"};
                    }
                }
            }
            return {};
        }
        const bool dv_mode = all_dv && !on.empty();
        for (size_t r = 0; r < on.size(); ++r) {
            const int i = at[r];
            Session* s = on[r];
            s->div_ready_ = false;
            s->mtp_exact_ = pos[i], s->mtp_anchor_ = anchors[i];
            m_.draft_ctx(nullptr, 0, anchors[i], stream_);
            s->ds_.pending = ks[r];
            if (dv_mode) { s->ds_.io_h[kMaxDrafts + 1] = s->div_tok_; s->ds_.lp_h[0] = s->div_prob_; }
        }
        for (size_t r = 0; r < on.size();) {
            const int i = at[r];
            if (on[r]->ds_.pending == most || (pos[i] + most <= m_.context() && on[r]->ensured(pos[i] + most).ok())) {
                ++r;
                continue;
            }
            on[r]->ds_.pending = 0;
            on.erase(on.begin() + (std::ptrdiff_t) r), at.erase(at.begin() + (std::ptrdiff_t) r);
        }
        if (on.empty()) return {};
        const int rows = (int) on.size();
        const int steps = dv_mode ? most - 1 : most;
        int64_t most_keys = 1;
        segs_.clear();
        for (size_t r = 0; r < on.size(); ++r) {
            const int i = at[r];
            const int64_t sg_keys = on[r]->keys_of(pos[i] + most - 2);
            most_keys = std::max(most_keys, sg_keys);
            segs_.push_back({on[r], (int) r, 1, pos[i], sg_keys});
        }
        batch_n_sseg_ = rows <= bk::kWindowSegsMax ? rows : 0;
        const bool any_paged = m_.kv_host_vmm();
        const bool can_cap = steps > 0 && batch_n_sseg_ > 0 && rows <= kTpMaxSlots &&
                             (int64_t) rows * most_keys <= b0.w.score_cap;
        const uint64_t dkey = ((uint64_t) most_keys << 12) | ((uint64_t) (any_paged ? 1 : 0) << 11) |
                              ((uint64_t) steps << 5) | (uint64_t) rows;
        enum class DMode { Replay, Direct, Capture };
        DMode dmode = !can_cap ? DMode::Direct
                      : (b0.tp_draft_graphs.count(dkey) && b1.tp_draft_graphs.count(dkey)) ? DMode::Replay
                      : b0.tp_draft_nocapture.count(dkey) != 0 ? DMode::Direct
                                                               : DMode::Capture;
        if (dmode == DMode::Capture) {
            if (b0.tp_draft_graphs.size() >= 32) {
                bool pruned = false;
                for (auto it = b0.tp_draft_graphs.begin(); it != b0.tp_draft_graphs.end();)
                    if ((it->first >> 12) != (uint64_t) most_keys) { it = b0.tp_draft_graphs.erase(it); pruned = true; }
                    else ++it;
                if (pruned)
                    m_.tp_worker().run([&] {
                        for (auto it = b1.tp_draft_graphs.begin(); it != b1.tp_draft_graphs.end();)
                            if ((it->first >> 12) != (uint64_t) most_keys) it = b1.tp_draft_graphs.erase(it); else ++it;
                    });
            }
            if (b0.tp_draft_graphs.size() >= 32) {
                b0.tp_draft_graphs.clear();
                m_.tp_worker().run([&] { b1.tp_draft_graphs.clear(); });
            }
            auto do_cap = [&](int rank, core::CapturedGraph& gr, std::string& er) -> bool {
                const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
                try {
                    const bk::PdlScope pdl(true, true);
                    if (!gr.begin(st, er)) return false;
                    draft_rows_tp2(rank, rows, steps, most_keys);
                    return gr.end(st, er, core::CapturedGraph::Priority::Captured);
                } catch (const std::exception& e) { er = e.what(); return false; }
            };
            core::CapturedGraph gr0, gr1;
            bool cap0 = false, cap1 = false;
            std::string ce0, ce1;
            m_.tp_worker().run_pair([&] { cap0 = do_cap(0, gr0, ce0); }, [&] { cap1 = do_cap(1, gr1, ce1); });
            const auto is_oom = [&] {
                return (!cap0 && gr0.status() == cudaErrorMemoryAllocation) ||
                       (!cap1 && gr1.status() == cudaErrorMemoryAllocation);
            };
            if (!(cap0 && cap1) && is_oom() && !b0.tp_draft_graphs.empty()) {
                (void) cudaGetLastError();
                m_.tp_worker().run([&] { (void) cudaGetLastError(); b1.tp_draft_graphs.clear(); });
                b0.tp_draft_graphs.clear();
                gr0 = {}; gr1 = {}; ce0.clear(); ce1.clear();
                m_.tp_worker().run_pair([&] { cap0 = do_cap(0, gr0, ce0); }, [&] { cap1 = do_cap(1, gr1, ce1); });
            }
            if (cap0 && cap1) {
                b0.tp_draft_graphs.emplace(dkey, std::move(gr0));
                b1.tp_draft_graphs.emplace(dkey, std::move(gr1));
                dmode = DMode::Replay;
            } else if (is_oom()) {
                (void) cudaGetLastError();
                m_.tp_worker().run([&] { (void) cudaGetLastError(); b1.tp_draft_graphs.clear(); });
                b0.tp_draft_graphs.clear();
                b0.tp_draft_nocapture.insert(dkey);
                dmode = DMode::Direct;
            } else {
                segs_.clear();
                batch_n_sseg_ = 0;
                for (Session* s : on) s->ds_.pending = 0;
                return {model::Status::Error, "mistral5: tensor-mode batch drafter capture: " + (!cap0 ? ce0 : ce1)};
            }
        }
        bool ok0 = true, ok1 = true;
        std::string e0, e1;
        if (steps > 0) {
            const int slot = (int) (b0.stage_n++ % kStage);
            m_.tp_worker().run_pair([&] { core::window_sync::host_sync(b0.stage_ev[slot]); },
                                    [&] { core::window_sync::host_sync(b1.stage_ev[slot]); });
            auto stage_and_run = [&](int rank, BatchScratch& br, cudaStream_t st, std::string& er) -> bool {
                for (size_t r = 0; r < on.size(); ++r) {
                    const int i = at[r];
                    for (int j = 0; j < kMaxDrafts; ++j)
                        br.dr.io_h[(size_t) j * S + r] = (int32_t) (pos[i] - (dv_mode ? 0 : 1) + j);
                    br.dr.io_h[(size_t) kMaxDrafts * S + r] = dv_mode ? on[r]->div_tok_ : anchors[i];
                    const float* hsrc = rank == 0 ? (dv_mode ? on[r]->ds_.hin : on[r]->h_last_)
                                                  : (dv_mode ? on[r]->r1_.ds.hin : on[r]->r1_.h_last);
                    cudaMemcpyAsync(br.dr.hin + r * (size_t) g_.n_embd, hsrc, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, st);
                }
                cudaMemcpyAsync(br.dr.io, br.dr.io_h, (size_t) (kMaxDrafts + 1) * S * 4, cudaMemcpyHostToDevice, st);
                const int L = g_.sdsa_layers() + 1;
                const bool tail = m_.kv_host_vmm();
                const size_t slot_off = (size_t) slot * L * kBatchCap;
                const size_t mtp_off = (size_t) (L - 1) * kBatchCap;
                const size_t sseg_off = (size_t) (L - 1) * bk::kWindowSegsMax;
                const uint8_t** h = br.row_kv_h + slot_off;
                const uint8_t** h_idx = br.row_idx_h + slot_off;
                const uint8_t** td_h = tail ? br.row_tail_data_h + slot_off : nullptr;
                int32_t** tt_h = tail ? br.row_tail_tags_h + slot_off : nullptr;
                SdsaSeg* sh = br.sseg_h + (size_t) slot * L * bk::kWindowSegsMax + sseg_off;
                for (size_t r = 0; r < segs_.size(); ++r) {
                    const Seg& sg = segs_[r];
                    const SdsaCache& mc = rank == 0 ? sg.s->mtp_cache_ : sg.s->r1_.mtp_cache;
                    h[mtp_off + sg.row0] = mc.kv;
                    h_idx[mtp_off + sg.row0] = mc.idx;
                    if (tail) { td_h[mtp_off + sg.row0] = mc.tail_data; tt_h[mtp_off + sg.row0] = mc.tail_tags; }
                    if (batch_n_sseg_ > 0) sh[r] = SdsaSeg{mc.idx, sg.row0, 1};
                }
                const size_t bytes = (size_t) kBatchCap * sizeof(void*);
                cudaMemcpyAsync(br.row_kv + mtp_off, h + mtp_off, bytes, cudaMemcpyHostToDevice, st);
                cudaMemcpyAsync(br.row_idx + mtp_off, h_idx + mtp_off, bytes, cudaMemcpyHostToDevice, st);
                if (tail) {
                    cudaMemcpyAsync(br.row_tail_data + mtp_off, td_h + mtp_off, bytes, cudaMemcpyHostToDevice, st);
                    cudaMemcpyAsync(br.row_tail_tags + mtp_off, tt_h + mtp_off, bytes, cudaMemcpyHostToDevice, st);
                }
                if (batch_n_sseg_ > 0)
                    cudaMemcpyAsync(br.sseg + sseg_off, sh, (size_t) batch_n_sseg_ * sizeof(SdsaSeg), cudaMemcpyHostToDevice, st);
                cudaEventRecord(br.stage_ev[slot], st);
                if (!m_.tp_gate().arrive(rank)) { er = "tensor-mode batch drafter gate aborted"; return false; }
                try {
                    const bk::PdlScope pdl(true, true);
                    if (dmode == DMode::Replay) {
                        if (!br.tp_draft_graphs.at(dkey).launch(st, er)) { m_.tp_abort_all(); return false; }
                    } else {
                        draft_rows_tp2(rank, rows, steps, most_keys);
                    }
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
            m_.tp_worker().run_pair([&] { ok0 = stage_and_run(0, b0, stream_, e0); },
                                    [&] { ok1 = stage_and_run(1, b1, r1_.stream, e1); });
        }
        segs_.clear();
        batch_n_sseg_ = 0;
        if (!ok0 || !ok1) {
            for (Session* s : on) s->ds_.pending = 0;
            m_.tp_recover_or_exit(2000);
            return {model::Status::Error, "mistral5: tensor-mode batch drafter: " + (!ok0 ? e0 : e1)};
        }
        if (steps > 0) {
            for (int r = 0; r < rows; ++r) {
                Drafts& d = on[(size_t) r]->ds_;
                const int got = std::min(d.pending - (dv_mode ? 1 : 0), steps);
                if (got <= 0) continue;
                cudaMemcpy2DAsync(d.io_h + kMaxDrafts + 1 + (dv_mode ? 1 : 0), 4,
                                  b0.dr.io + (size_t) (kMaxDrafts + 1) * S + r, (size_t) S * 4, 4,
                                  (size_t) got, cudaMemcpyDeviceToHost, stream_);
                cudaMemcpy2DAsync(d.lp_h + (dv_mode ? bk::kLogprobStride : 0), bk::kLogprobStride * 4,
                                  b0.dr.lp + (size_t) r * bk::kLogprobStride,
                                  (size_t) S * bk::kLogprobStride * 4, bk::kLogprobStride * 4, (size_t) got,
                                  cudaMemcpyDeviceToHost, stream_);
            }
        }
        std::string perr;
        if (!m_.tp_experts()->prepare_behind_draft(m_.tp_worker(), perr)) {
            for (Session* s : on) s->ds_.pending = 0;
            m_.tp_recover_or_exit(2000);
            return {model::Status::Error, "mistral5: " + perr};
        }
        return {};
    }
    if (count <= 1 || !m_.mtp() || m_.batch_rows() < count) return model::ModelSession::draft_batch(peers, anchors, pos, n, count);
    BatchScratch& b = m_.batch();
    const int S = m_.batch_rows();
    std::vector<Session*> on;
    std::vector<int> at;   // the peers' indices
    int most = 0;
    {
        // the slots' settles queue their MTP rows (history_queue); they run as one call once every slot is settled
        struct Collect {
            BatchScratch::History& q;
            Collect(BatchScratch::History& h, int cap) : q(h) {
                q.on = true, q.cap = cap;
                q.items.clear(), q.tok.clear(), q.pos.clear();
                q.rows = 0;
            }
            ~Collect() {
                q.on = false;
                q.items.clear(), q.tok.clear(), q.pos.clear();
                q.rows = 0;
            }
        } collect(b.hist, std::min(kHistoryRows, b.w.R));
        const model::Result r = collect_draft_batch<model::Result>(
            count,
            [&](int i) -> model::Result {
                Session* s = static_cast<Session*>(peers[i]);
                int k = n[i];
                if (model::Result dr = s->draft_ready(pos[i], k); !dr.ok()) return dr;
                if (k == 0) return {};
                m_.draft_ctx(nullptr, 0, anchors[i], stream_);
                on.push_back(s), at.push_back(i);
                s->ds_.pending = k;
                most = std::max(most, k);
                return {};
            },
            [&](std::string& herr) {
                b.hist.on = false;
                return history_flush(herr);   // the settled slots' rows, also when a later slot failed
            },
            [&] {
                for (Session* s : on) s->ds_.pending = 0;
                on.clear(), at.clear();
            },
            [](const std::string& herr) {
                return model::Result{model::Status::Error, "mistral5: the drafter: " + herr};
            });
        if (!r.ok()) return r;
    }
    // a row of fewer drafts runs the chain's later steps too, its keys at positions its cells must back
    for (size_t r = 0; r < on.size();) {
        const int i = at[r];
        if (on[r]->ds_.pending == most || (pos[i] + most <= m_.context() && on[r]->ensured(pos[i] + most).ok())) {
            ++r;
            continue;
        }
        on[r]->ds_.pending = 0;
        on.erase(on.begin() + (std::ptrdiff_t) r), at.erase(at.begin() + (std::ptrdiff_t) r);
    }
    int64_t most_keys = 1;
    for (size_t r = 0; r < on.size(); ++r) {
        const int i = at[r];
        for (int j = 0; j < kMaxDrafts; ++j) b.dr.io_h[(size_t) j * S + r] = (int32_t) (pos[i] - 1 + j);
        b.dr.io_h[(size_t) kMaxDrafts * S + r] = anchors[i];
        cudaMemcpyAsync(b.dr.hin + r * (size_t) g_.n_embd, on[r]->h_last_, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
        const int64_t sg_keys = on[r]->keys_of(pos[i] + most - 2);
        most_keys = std::max(most_keys, sg_keys);
        segs_.push_back({on[r], (int) r, 1, pos[i], sg_keys});
    }
    if (on.empty()) return {};
    const int rows = (int) on.size();
    std::string err;
    const auto fail = [&](const std::string& e) {
        segs_.clear();
        for (Session* s : on) s->ds_.pending = 0;
        return model::Result{model::Status::Error, "mistral5: the drafter: " + e};
    };
    cudaMemcpyAsync(b.dr.io, b.dr.io_h, (size_t) (kMaxDrafts + 1) * S * 4, cudaMemcpyHostToDevice, stream_);
    const int slot = (int) (b.stage_n++ % kStage);   // the MTP caches' row table, staged as a window's
    core::window_sync::host_sync(b.stage_ev[slot]);
    stage_row_kv(slot, true);
    cudaEventRecord(b.stage_ev[slot], stream_);
    if (!m_.experts()->begin_window(stream_, err, true)) return fail(err);
    try {
        const bk::PdlScope pdl(true, true);
        m_.bump_batch_round_gen();
        draft_rows(rows, most, most_keys);
    } catch (const std::exception& e) {
        return fail(e.what());
    }
    segs_.clear();
    for (int r = 0; r < rows; ++r) {   // each slot's picks and their log probabilities, read by its draft_end
        Drafts& d = on[(size_t) r]->ds_;
        cudaMemcpy2DAsync(d.io_h + kMaxDrafts + 1, 4, b.dr.io + (size_t) (kMaxDrafts + 1) * S + r, (size_t) S * 4, 4,
                          (size_t) d.pending, cudaMemcpyDeviceToHost, stream_);
        cudaMemcpy2DAsync(d.lp_h, bk::kLogprobStride * 4, b.dr.lp + (size_t) r * (m_.draft_map() ? 1 : bk::kLogprobStride),
                          (size_t) S * bk::kLogprobStride * 4, bk::kLogprobStride * 4, (size_t) d.pending, cudaMemcpyDeviceToHost,
                          stream_);
    }
    return {};
}

// `n` drafts in a chain (launches only): step j at position io[j] embeds token io[kMaxDrafts + j] beside the state (the
// model's at the anchor's row before for the first step, the block's own after), runs the block and draws its pick
// greedily with its log probability.
void Session::draft_chain(int n, int64_t keys) {
    const MtpWeights& mt = *m_.mtp();
    Work& w = ds_.w;
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    for (int j = 0; j < n; ++j) {
        const int32_t* pos = ds_.io + j;
        const int32_t* tok = ds_.io + kMaxDrafts + j;
        embed_rows(m_.embedding(), tok, 1, E, w.xa, stream_);
        mtp_concat(w.xa, j == 0 ? ds_.hin : w.hn, mt.enorm, mt.hnorm, eps, 1, E, ds_.cat, stream_);
        mx8(w, mt.eh, ds_.cat, 1, ds_.x);
        bk::rms_norm_rows(ds_.x, mt.moe.norm, 1, E, eps, w.xr, stream_);
        // the routed experts read the block's input before its mixer: they run on the side stream beside the attention and
        // the shared expert (as a window's blocks)
        const bool ring = j == 0 && m_.experts()->draft_ram_step0();
        cudaEventRecord(fork_ev_, stream_);
        cudaStreamWaitEvent(side_, fork_ev_, 0);
        std::swap(stream_, side_);
        moe_start(w, mt.moe, w.xr, 1, ring);   // wait for RAM experts only on the first draft step
        std::swap(stream_, side_);
        cudaEventRecord(join_ev_, side_);
        bk::rms_norm_rows(ds_.x, mt.attn_norm, 1, E, eps, w.xa, stream_);
        sdsa(w, mt.sdsa, mtp_cache_, w.xa, 1, pos, keys, w.upd);
        bk::add_rms_norm(ds_.x, w.upd, nullptr, mt.ffn_norm, 1, E, eps, ds_.res, w.xf, stream_);
        window_mlp(w, mt.moe.sh_up, mt.moe.sh_down, 1);
        cudaStreamWaitEvent(stream_, join_ev_, 0);
        moe_finish(w, mt.moe, 1, ring, w.routed);
        bk::add_rms_norm(w.routed, w.upd, ds_.res, mt.norm, 1, E, eps, nullptr, w.hn, stream_);
        // the draft head through its 2-bit copy: the pick (its token through the draft map), its probability with the
        // map (as sample_greedy_top_prob leaves it), else its log probability (as row_logprobs)
        const Mx8& head = m_.draft_head();
        float* lp = ds_.lp + (size_t) j * bk::kLogprobStride;
        bk::native_quantize_q8_1(w.hn, w.xq, E, 1, stream_);
        bk::mx_screen_top1(m_.head_screen(), head.w, w.xq, E, head.rows, m_.draft_map(), ds_.screen, ds_.io + kMaxDrafts + 1 + j,
                           m_.draft_map() ? lp : nullptr, m_.draft_map() ? nullptr : lp, stream_);
    }
}

model::Result Session::draft_ready(int64_t pos, int& n) {
    ds_.pending = 0;
    if (!m_.mtp()) return {model::Status::NotImplemented, "mistral5: drafting is off (--spec below 2)"};
    n = std::min({n, m_.drafts(), kMaxDrafts});
    if (n < 1 || pos < 1 || pos + n > m_.context() || !ensured(pos + n).ok()) {   // unbacked: no drafts
        n = 0;
        return {};
    }
    std::string err;
    if (!prompt_end(err, /*defer_peer=*/true)) return {model::Status::Error, "mistral5: " + err};
    if (stale_ || !settle(pos, err) || mtp_next_ != pos - 1) n = 0;   // the next window reports what is wrong; no state for
    return {};                                                        // the row before the anchor
}

model::Result Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    if (m_.tp2()) return draft_begin_tp2(anchor, pos, n);
    if (model::Result r = draft_ready(pos, n); !r.ok() || n == 0) return r;
    std::string err;
    for (int j = 0; j < kMaxDrafts; ++j) ds_.io_h[j] = (int32_t) (pos - 1 + j);
    ds_.io_h[kMaxDrafts] = anchor;
    m_.draft_ctx(nullptr, 0, anchor, stream_);
    cudaMemcpyAsync(ds_.io, ds_.io_h, (size_t) (kMaxDrafts + 1) * 4, cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(ds_.hin, h_last_, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
    if (!m_.experts()->begin_window(stream_, err, true)) return {model::Status::Error, "mistral5: the drafter: " + err};
    const int64_t keys = keys_of(pos + n - 2);
    const uint64_t key = draft_graph_key(keys, n, m_.experts()->draft_ram_step0(), m_.experts()->off_card());
    try {
        const bk::PdlScope pdl(true, true);
        auto it = ds_.graphs.find(key);
        if (it != ds_.graphs.end()) {
            if (!it->second.launch(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
        } else if (ds_.direct.insert(key).second || ds_nocapture_.count(key) != 0) {
            draft_chain(n, keys);
        } else {
            bool stale_bucket = false;
            for (const auto& kv : ds_.graphs)
                if (draft_graph_keys(kv.first) != keys) { stale_bucket = true; break; }
            if (stale_bucket) {
                if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the drafter failed"};
                evict_graphs(keys);
            }
            core::CapturedGraph gr;
            const core::CaptureRun ran = core::capture_or_direct(gr, stream_, [&] { draft_chain(n, keys); },
                                                                 [&](std::string& e) { return core::capture_dropped(stream_, e); }, err);
            if (ran == core::CaptureRun::Failed) return {model::Status::Error, "mistral5: the drafter: " + err};
            if (ran == core::CaptureRun::Captured) ds_.graphs.emplace(key, std::move(gr));
            else ds_nocapture_.insert(key);
        }
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("mistral5: the drafter: ") + e.what()};
    }
    cudaMemcpyAsync(ds_.io_h + kMaxDrafts + 1, ds_.io + kMaxDrafts + 1, (size_t) n * 4, cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(ds_.lp_h, ds_.lp, (size_t) n * bk::kLogprobStride * 4, cudaMemcpyDeviceToHost, stream_);
    ds_.pending = n;
    return {};
}

model::Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    if (m_.tp2()) return draft_end_tp2(ids, conf, max_n, n);
    n = 0;
    if (!m_.mtp()) return {model::Status::NotImplemented, "mistral5: drafting is off (--spec below 2)"};
    if (ds_.pending == 0) return {};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the drafter failed"};
    std::string err;
    if (m_.experts()->failed(err)) return {model::Status::Error, "mistral5: the drafter: " + err};
    n = std::min(ds_.pending, max_n);
    for (int i = 0; i < n; ++i) {
        ids[i] = ds_.io_h[kMaxDrafts + 1 + i];
        const float v = ds_.lp_h[(size_t) i * bk::kLogprobStride];
        conf[i] = m_.draft_map() ? v : std::exp(v);   // a subset's probability, else a log probability
    }
    ds_.pending = 0;
    return {};
}

}  // namespace basalt::models::mistral5
