// src/models/mistral5/session_tp2_forward.cpp - a tensor-pair session's decode window forward: graph capture/replay,
// launch gating, and the lazy exact-logit re-gather after a split head.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/tp_allreduce.hpp"

#include <chrono>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

bool Session::forward_tp2(const int32_t* tokens, int rows, int64_t pos0, int head, int keep_mode, std::string& err,
                          bool exact_logits, bool div) {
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
                              ((uint32_t) ((int64_t) rows * keys * 4 > (32ll << 20)) << 20);
    const bool skip_first = tp_warmed_.count(warm_key) != 0 && (head == 0 || (rows > m_.drafts() + 1 && rows < w_.R));
    enum class Mode { Replay, Direct, Capture };
    Mode mode = Mode::Capture;
    if (graphs_.count(key) && r1_.graphs.count(key)) {
        mode = Mode::Replay;
        graph_lru_[key] = ++graph_use_;
    } else if (nocapture_.count(key) != 0 || (skip_first && direct_.insert(key).second)) {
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
                embed_streams(m_.embedding(), w.io, rows, g_.n_embd, w.streams, st);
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

// Lazily recompute exact full-vocab logits (if mx_vhead ran) or re-gather Rank 1's half (if keep_d=1).
bool Session::ensure_full_logits_tp2(std::string& err) {
    if ((head_full_ && head_exact_) || head_rows_ <= 0) return true;
    const int E = g_.n_embd, r0 = (int) m_.head(0).rows, r1 = (int) m_.head(1).rows, V = g_.n_vocab, T = head_rows_;
    const bool recompute = !head_exact_, hs = r0_logits_ != nullptr;
    if (win_rows_ < T) { err = "tensor-mode logit re-gather after settle"; return false; }
    const int row_off = win_rows_ - T;
    bool ok0 = false, ok1 = false;
    m_.tp_worker().run_pair(
        [&] {
            if (!m_.tp_gate().arrive(0)) return;
            if (recompute) {
                bk::native_quantize_q8_1(tap_ + (size_t) row_off * E, w_.xq, E, T, stream_);
                if (hs) bk::native_mxfp8_mmvq(m_.head(0).w, w_.xq, r0_logits_, E, r0, T, stream_);
                else bk::native_mxfp8_mmvq_strided(m_.head(0).w, w_.xq, logits_, E, r0, V, T, stream_);
            }
            bk::tp_wait_logits(m_.tp_dec(0), stream_);
            // striped (r0 == r1, V == 2 r0): row t's stripe b of rank k is at 256 (t r0 / 128 + b) + 128 k in logits_
            const size_t sb = 128 * 4;
            if (m_.tp_link() == bk::TpLink::Host && hs)
                cudaMemcpy2DAsync(logits_ + 128, 2 * sb, r1_logits_dev0_, sb, sb, (size_t) T * r1 / 128,
                                  cudaMemcpyDeviceToDevice, stream_);
            else if (m_.tp_link() == bk::TpLink::Host)
                cudaMemcpy2DAsync(logits_ + r0, (size_t) V * 4, r1_logits_dev0_, (size_t) r1 * 4,
                                  (size_t) r1 * 4, (size_t) T, cudaMemcpyDeviceToDevice, stream_);
            if (hs)
                cudaMemcpy2DAsync(logits_, 2 * sb, r0_logits_, sb, sb, (size_t) T * r0 / 128, cudaMemcpyDeviceToDevice,
                                  stream_);
            ok0 = cudaStreamSynchronize(stream_) == cudaSuccess;
        },
        [&] {
            if (!m_.tp_gate().arrive(1)) return;
            if (recompute) {
                bk::native_quantize_q8_1(r1_.tap + (size_t) row_off * E, r1_.w.xq, E, T, r1_.stream);
                bk::native_mxfp8_mmvq(m_.head(1).w, r1_.w.xq, r1_.logits, E, r1, T, r1_.stream);
            }
            const bool p2p = m_.tp_link() == bk::TpLink::P2P;
            float* peer_dst = p2p ? (hs ? logits_ : logits_ + r0) : r1_logits_dev1_;
            bk::tp_push_logits_f32(r1_.logits, peer_dst, T, r1, p2p ? V : r1, m_.tp_dec(1), r1_.stream, hs && p2p);
            ok1 = cudaStreamSynchronize(r1_.stream) == cudaSuccess;
        });
    if (!ok0 || !ok1 || m_.tp_timed_out_any()) {
        m_.tp_recover_or_exit(2000);
        err = "tensor-mode lazy logit re-gather failed";
        return false;
    }
    head_full_ = head_exact_ = true;
    return true;
}

}  // namespace basalt::models::mistral5
