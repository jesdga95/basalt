// src/models/mistral5/session_mtp.cpp - the MTP block: its caches over the conversation's rows (each position's entry
// reads the next token's embedding and the model's final state there) and its chain of drafts after an anchor.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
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
        bk::rms_norm_rows(b.dr.x, mt.attn_norm, rows, E, eps, w.xa, stream_);
        sdsa(w, mt.sdsa, mtp_cache_, w.xa, rows, pos, keys, w.upd, false, kMtpState);
        bk::add_rms_norm(b.dr.x, w.upd, nullptr, mt.ffn_norm, rows, E, eps, b.dr.res, w.xf, stream_);
        window_mlp(w, mt.moe.sh_up, mt.moe.sh_down, rows);
        moe(w, mt.moe, w.xr, rows, false, w.routed);
        bk::add_rms_norm(w.routed, w.upd, b.dr.res, mt.norm, rows, E, eps, nullptr, w.hn, stream_);
        const Mx8& head = m_.draft_head();
        mx8(w, head, w.hn, rows, b.logits);
        float* lp = b.dr.lp + (size_t) j * S * bk::kLogprobStride;   // a subset's probabilities side by side
        if (m_.draft_map() && bk::sample_greedy_top_prob(b.logits, rows, (int) head.rows, m_.draft_map(), pick, lp, stream_))
            continue;
        if (m_.draft_map()) throw std::runtime_error("the draft head's pick needs thread-block clusters");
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
    for (int i = 0; i < count; ++i) {
        Session* s = static_cast<Session*>(peers[i]);
        int k = n[i];
        if (model::Result r = s->draft_ready(pos[i], k); !r.ok()) return r;
        if (k == 0) continue;
        m_.draft_ctx(nullptr, 0, anchors[i], stream_);
        s->ds_.pending = k;
        s->ds_.launched = k;
        on.push_back(s), at.push_back(i);
        most = std::max(most, k);
    }
    // a row of fewer drafts runs the chain's later steps too, its keys at positions its cells must back
    for (size_t r = 0; r < on.size();) {
        const int i = at[r];
        if (on[r]->ds_.pending == most || (pos[i] + most <= m_.context() && on[r]->ensured(pos[i] + most).ok())) {
            ++r;
            continue;
        }
        on[r]->ds_.pending = 0;
        on[r]->ds_.launched = 0;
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
        for (Session* s : on) {
            s->ds_.pending = 0;
            s->ds_.launched = 0;
        }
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

// Draft steps [j0, j1) in a chain (launches only): step j at position io[j] embeds token io[kMaxDrafts + j] beside the state
// (the model's at the anchor's row before for the first step, the block's own after), runs the block and draws its pick
// greedily with its log probability.
void Session::draft_chain(int j0, int j1, int64_t keys) {
    const MtpWeights& mt = *m_.mtp();
    Work& w = ds_.w;
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    for (int j = j0; j < j1; ++j) {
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

bool Session::run_draft_steps(int j0, int j1, int64_t keys, std::string& err) {
    static_assert(kMaxDrafts < 16, "draft graph key packs step bounds into 4-bit fields");
    const uint64_t key = draft_graph_key(keys, (j0 << 4) | j1, m_.experts()->draft_ram_step0());
    try {
        const bk::PdlScope pdl(true, true);
        auto it = ds_.graphs.find(key);
        if (it != ds_.graphs.end()) {
            if (!it->second.launch(stream_, err)) return false;
        } else if (ds_.direct.insert(key).second || ds_.nocapture.count(key) != 0) {
            draft_chain(j0, j1, keys);
        } else {
            bool stale_bucket = false;
            for (const auto& kv : ds_.graphs)
                if (draft_graph_keys(kv.first) != keys) { stale_bucket = true; break; }
            if (stale_bucket && cudaStreamSynchronize(stream_) == cudaSuccess) evict_graphs(keys);
            core::CapturedGraph gr;
            bool ok = gr.begin(stream_, err);
            if (ok) {
                draft_chain(j0, j1, keys);
                using Priority = core::CapturedGraph::Priority;
                const Priority prio = m_.experts()->peer() ? Priority::Launch : Priority::Captured;
                ok = gr.end(stream_, err, prio) && gr.launch(stream_, err);
            }
            if (ok) {
                ds_.graphs.emplace(key, std::move(gr));
            } else if (gr.status() == cudaErrorMemoryAllocation) {
                (void) cudaGetLastError();
                err.clear();
                ds_.graphs.clear();
                ds_.nocapture.insert(key);
                draft_chain(j0, j1, keys);
            } else {
                return false;
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    const int cnt = j1 - j0;
    if (cudaMemcpyAsync(ds_.io_h + kMaxDrafts + 1 + j0, ds_.io + kMaxDrafts + 1 + j0, (size_t) cnt * 4,
                        cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaMemcpyAsync(ds_.lp_h + (size_t) j0 * bk::kLogprobStride, ds_.lp + (size_t) j0 * bk::kLogprobStride,
                        (size_t) cnt * bk::kLogprobStride * 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess) {
        err = "reading the draft results failed";
        return false;
    }
    return true;
}

model::Result Session::draft_ready(int64_t pos, int& n) {
    ds_.pending = 0;
    ds_.launched = 0;
    if (!m_.mtp()) return {model::Status::NotImplemented, "mistral5: drafting is off (--spec below 2)"};
    n = std::min({n, m_.drafts(), kMaxDrafts});
    if (n < 1 || pos < 1 || pos + n > m_.context() || !ensured(pos + n).ok()) {   // unbacked: no drafts
        n = 0;
        return {};
    }
    std::string err;
    if (!prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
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
    // Start with the first draft so draft_end can skip later steps when DraftNeed says they cannot pay.
    if (!run_draft_steps(0, 1, keys, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
    ds_.pending = n;
    ds_.launched = 1;
    ds_.keys = keys;
    return {};
}

model::Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) {
    if (m_.tp2()) return draft_end_tp2(ids, conf, max_n, n);
    n = 0;
    if (!m_.mtp()) return {model::Status::NotImplemented, "mistral5: drafting is off (--spec below 2)"};
    if (ds_.pending == 0) return {};
    const int pend = ds_.pending;
    const int target = std::min(pend, max_n);
    int launched = ds_.launched;
    ds_.pending = 0;
    ds_.launched = 0;
    const auto sync_step = [&]() -> model::Result {
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the drafter failed"};
        std::string err;
        if (m_.experts()->failed(err)) return {model::Status::Error, "mistral5: the drafter: " + err};
        return {};
    };
    const auto read_range = [&](int j0, int j1) {
        for (int i = j0; i < j1; ++i) {
            ids[i] = ds_.io_h[kMaxDrafts + 1 + i];
            const float v = ds_.lp_h[(size_t) i * bk::kLogprobStride];
            conf[i] = m_.draft_map() ? v : std::exp(v);   // a subset's probability, else a log probability
        }
    };
    if (target <= 0) return sync_step();
    if (launched < target && !need) {
        std::string err;
        if (!run_draft_steps(launched, target, ds_.keys, err))
            return {model::Status::Error, "mistral5: the drafter: " + err};
        launched = target;
    }
    if (model::Result r = sync_step(); !r.ok()) return r;
    int got = std::min(launched, target);
    read_range(0, got);
    while (got < target && need) {
        float probe[kMaxDrafts];
        for (int i = 0; i < got; ++i) probe[i] = conf[i];
        probe[got] = kUnknownChance;
        if (!need(probe, got, target)) break;
        std::string err;
        if (!run_draft_steps(got, got + 1, ds_.keys, err))
            return {model::Status::Error, "mistral5: the drafter: " + err};
        if (model::Result r = sync_step(); !r.ok()) return r;
        read_range(got, got + 1);
        ++got;
    }
    n = got;
    return {};
}

}  // namespace basalt::models::mistral5
