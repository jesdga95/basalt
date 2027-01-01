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
        sdsa_keys(w, mt.sdsa, mtp_cache_, w.xa, n, w.io + w.R, true, false, -1, true);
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
        shared_expert(w, mt.moe, w.xf, rows, w.upd);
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
                if (!m_.draft_ctx(nullptr, 0, anchors[i], stream_))
                    return {model::Status::Error, "mistral5: the draft vocabulary update failed"};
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
    if (!m_.experts()->begin_draft(stream_, err)) return fail(err);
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
        cudaMemcpy2DAsync(d.lp_h, 4, b.dr.lp + (size_t) r * (m_.draft_map() ? 1 : bk::kLogprobStride),
                          (size_t) S * bk::kLogprobStride * 4, 4, (size_t) d.pending, cudaMemcpyDeviceToHost,
                          stream_);
    }
    return {};
}

// `n` drafts in a chain (launches only): step j at position io[j] embeds token io[kMaxDrafts + j] beside the state (the
// model's at the anchor's row before for the first step, the block's own after), runs the block and draws its pick
// greedily with its log probability.
void Session::draft_chain(int n, int64_t keys, int first) {
    // The session owns both buffers and pins the host buffer. Positions and
    // the anchor change in the input buffer. Only the keyed width affects sizes.
    if (!first) cudaMemcpyAsync(ds_.io, ds_.io_h, (size_t) (kMaxDrafts + 1) * 4, cudaMemcpyHostToDevice, stream_);
    const MtpWeights& mt = *m_.mtp();
    Work& w = ds_.w;
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    for (int j = first; j < n; ++j) {
        const int32_t* pos = ds_.io + j;
        const int32_t* tok = ds_.io + kMaxDrafts + j;
        embed_rows(m_.embedding(), tok, 1, E, w.xa, stream_);
        mtp_concat(w.xa, j == 0 ? h_last_ : w.hn, mt.enorm, mt.hnorm, eps, 1, E, ds_.cat, stream_);
        mx8(w, mt.eh, ds_.cat, 1, ds_.x);
        bk::rms_norm_pair(ds_.x, mt.moe.norm, mt.attn_norm, E, eps, w.xr, w.xa, stream_);
        // the routed experts read the block's input before its mixer: they run on the side stream beside the attention and
        // the shared expert (as a window's blocks)
        const bool ring = j == 0 && m_.experts()->draft_ram_step0();
        const int32_t* ids = ring ? moe_route(w, mt.moe, w.xr, 1, true) : nullptr;
        cudaEventRecord(fork_ev_, stream_);
        cudaStreamWaitEvent(side_, fork_ev_, 0);
        const bool overlap = !ring && !m_.experts()->peer() && m_.slots() == 1;
        {
            struct SwapStreams {
                cudaStream_t &a, &b;
                ~SwapStreams() { std::swap(a, b); }
            } restore{stream_, side_};
            std::swap(stream_, side_);
            const bk::PdlScope pdl(true, true);
            if (ring) decode_own(w, mt.moe, 1, ids);
            else moe_start(w, mt.moe, w.xr, 1, false);
            // The latent sum and output projection depend only on the routed branch.
            if (overlap) moe_finish(w, mt.moe, 1, false, w.routed);
        }
        cudaEventRecord(join_ev_, side_);
        sdsa(w, mt.sdsa, mtp_cache_, w.xa, 1, pos, keys, w.upd);
        bk::rms_norm_sum(ds_.x, w.upd, nullptr, mt.ffn_norm, E, eps, ds_.res, w.xf, stream_);
        shared_expert(w, mt.moe, w.xf, 1, w.upd);
        cudaStreamWaitEvent(stream_, join_ev_, 0);
        bk::pdl_state().plain = 1;  // the first consumer must wait on both branches
        if (!overlap) moe_finish(w, mt.moe, 1, ring, w.routed);
        bk::rms_norm_sum(w.routed, w.upd, ds_.res, mt.norm, E, eps, nullptr, w.hn, stream_);
        // the draft head through its 2-bit copy: the pick (its token through the draft map), its probability with the
        // map (as sample_greedy_top_prob leaves it), else its log probability (as row_logprobs)
        const Mx8& head = m_.draft_head();
        float* lp = ds_.lp + j;
        bk::native_quantize_q8_1(w.hn, w.xq, E, 1, stream_);
        auto* lists = reinterpret_cast<bk::MxScreenRows*>(ds_.io + Drafts::kLists);
        bk::mx_screen_top1(m_.head_screen(), head.w, w.xq, E, head.rows, m_.draft_map(), ds_.screen, ds_.io + kMaxDrafts + 1 + j,
                           m_.draft_map() ? lp : nullptr, m_.draft_map() ? nullptr : lp, stream_, ds_.collect ? lists + j : nullptr);
    }
    const size_t bytes = ds_.collect ? 2 * kMaxDrafts * 4 + n * sizeof(bk::MxScreenRows) : (kMaxDrafts + n) * 4;
    cudaMemcpyAsync(ds_.io_h + Drafts::kPicks, ds_.io + Drafts::kPicks, bytes,
                    cudaMemcpyDeviceToHost, stream_);
}

model::Result Session::draft_ready(int64_t pos, int& n) {
    ds_.cached_anchor.clear();
    ds_.offered = 0;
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
    const bool probe = std::exchange(ds_.probe, false);
    if (model::Result r = draft_ready(pos, n); !r.ok() || n == 0) return r;
    std::string err;
    for (int j = 0; j < kMaxDrafts; ++j) ds_.io_h[j] = (int32_t) (pos - 1 + j);
    ds_.io_h[kMaxDrafts] = anchor;
    if (!m_.draft_ctx(nullptr, 0, anchor, stream_))
        return {model::Status::Error, "mistral5: the draft vocabulary update failed"};
    if (!m_.experts()->begin_draft(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
    const int64_t keys = keys_of(pos + n - 2);
    const bool split = probe && n >= 2 && n <= 3 && m_.slots() == 1 && m_.batch_rows() == 0 &&
                       m_.draft_map() && !m_.experts()->peer();
    if (model::Result r = draft_pass(0, split ? 1 : n, keys); !r.ok()) return r;
    ds_.continuation_keys = split ? keys : 0;
    if (!m_.experts()->prepare_target(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
    ds_.pending = n;
    return {};
}

// The first pick and optional suffix reuse the same DS scratch. Their
// graph keys include the original key bound, end step and entry step.
// No new position, anchor, cache settlement or tier advance for a suffix.
model::Result Session::draft_pass(int first, int n, int64_t keys) {
    std::string err;
    static_assert(kMaxDrafts < 16);
    const bool ram = first == 0 && m_.experts()->draft_ram_step0();
    const uint64_t key = draft_graph_key(keys, ds_.collect, first, n, ram, m_.experts()->off_card());
    try {
        const bk::PdlScope pdl(true, true);
        auto it = ds_.graphs.find(key);
        if (it != ds_.graphs.end()) {
            if (!it->second.launch(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
        } else if (ds_.direct.insert(key).second || ds_nocapture_.count(key) != 0) {
            draft_chain(n, keys, first);
        } else {
            bool stale_bucket = false;
            for (const auto& kv : ds_.graphs)
                if (draft_graph_keys(kv.first) != keys) { stale_bucket = true; break; }
            if (stale_bucket) {
                if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the drafter failed"};
                evict_graphs(keys);
            }
            core::CapturedGraph gr;
            const core::CaptureRun ran = core::capture_or_direct(gr, stream_, [&] { draft_chain(n, keys, first); },
                                                                 [&](std::string& e) { return core::capture_dropped(stream_, e); }, err);
            if (ran == core::CaptureRun::Failed) return {model::Status::Error, "mistral5: the drafter: " + err};
            if (ran == core::CaptureRun::Captured) ds_.graphs.emplace(key, std::move(gr));
            else ds_nocapture_.insert(key);
        }
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("mistral5: the drafter: ") + e.what()};
    }
    return {};
}

model::Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) {
    if (m_.tp2()) return draft_end_tp2(ids, conf, max_n, n);
    n = 0;
    if (!m_.mtp()) return {model::Status::NotImplemented, "mistral5: drafting is off (--spec below 2)"};
    if (ds_.pending == 0) return {};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the drafter failed"};
    std::string err;
    if (m_.experts()->failed(err)) return {model::Status::Error, "mistral5: the drafter: " + err};
    n = std::min(ds_.pending, max_n);
    const int64_t keys = std::exchange(ds_.continuation_keys, int64_t{0});
    if (keys && n > 1) {
        // This path has a subset map. lp_h[0] is a probability. Stop the
        // proposal chain, never the target draw or its acceptance test.
        const float p = ds_.lp_h[0];
        if ((p >= 0.f && p < 0.5f) || (need && !need(&p, 0, n))) {
            n = 1;
        } else {
            // Preserve the first pass's key bound and position staging. Later
            // proposals cost a complete draft step even when never verified.
            for (int step = 1; step < n; ++step) {
                if (model::Result r = draft_pass(step, step + 1, keys); !r.ok()) return r;
                if (cudaStreamSynchronize(stream_) != cudaSuccess)
                    return {model::Status::Error, "mistral5: the draft continuation failed"};
                if (m_.experts()->failed(err)) return {model::Status::Error, "mistral5: " + err};
                if (step == 1 && n == 3 && p * ds_.lp_h[1] < 0.60f) n = 2;
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        ids[i] = ds_.io_h[kMaxDrafts + 1 + i];
        const float v = ds_.lp_h[i];
        conf[i] = m_.draft_map() ? v : std::exp(v);   // a subset's probability, else a log probability
    }
    ds_.offered = ds_.collect ? n : 0;
    // In a solo chain the D2H tail starts after the pinned positions and
    // anchor. Publish only after every pass has synchronized successfully.
    if (n > 0 && m_.slots() == 1 && !m_.batch_rows() && !m_.experts()->peer() && g_.n_embd == 3072)
        ds_.cached_anchor = {int64_t(ds_.io_h[0]) + 1, ds_.io_h[kMaxDrafts]};
    ds_.pending = 0;
    return {};
}

}  // namespace basalt::models::mistral5
