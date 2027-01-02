// src/model/batch_driver.cpp - decode_batch for any model (batch_driver.hpp).
#include "basalt/model/batch_driver.hpp"
#include "basalt/model/mixed_batch.hpp"

namespace basalt::model {

Result BatchSession::decode_batch(ModelSession* const* peers, const DecodeRequest* reqs, int n) {
    if (n <= 0 || peers == nullptr || reqs == nullptr || peers[0] == nullptr)
        return {Status::Error, "invalid batch inputs"};
    if (n == 1) return peers[0]->decode_window(reqs[0]);
    const std::string who = batch_name();
    std::vector<BatchSession*> ss;
    for (int i = 0; i < n; ++i) {
        BatchSession* s = dynamic_cast<BatchSession*>(peers[i]);
        if (s == nullptr || &s->batch_shared() != &batch_shared() || std::find(ss.begin(), ss.end(), s) != ss.end())
            return {Status::Error, who + ": a batch of sessions that are not distinct sessions of this model"};
        ss.push_back(s);
    }
    if (ss[0] != this) return {Status::Error, who + ": a batch runs on its first session"};
    if (std::any_of(ss.begin(), ss.end(), [](const BatchSession* s) { return !s->batch_ready(); })) {
        if (std::all_of(ss.begin(), ss.end(), [](const BatchSession* s) {
                return s->batch_ready() || s->isolate_unready();
            })) {
            return decode_mixed(peers, reqs, n, [&](int i) { return ss[(size_t) i]->batch_ready(); });
        }
        for (int i = 0; i < n; ++i)
            if (Result r = peers[i]->decode_window(reqs[i]); !r.ok()) return r;
        return {};
    }
    BatchWindow w;
    std::string err;
    if (!w.build(reqs, n, batch_capacity(), batch_context(), err)) return {Status::Error, who + ": " + err};
    const cudaStream_t st = batch_stream();
    // every session readies first (what each queues on its own stream runs side by side), then the shared scratch and
    // the caches are the leader's stream's: whatever another session queued has run
    for (int i = 0; i < n; ++i)
        if (!ss[(size_t) i]->batch_reserve(reqs[i], err)) return {Status::Refused, who + ": " + err};
    for (int i = 1; i < n; ++i) {
        const cudaStream_t si = ss[(size_t) i]->batch_stream();
        if (si == st) continue;
        core::window_clock::Timer t(core::window_clock::Part::gpu_wait);   // one per sync, not the loop
        if (cudaStreamSynchronize(si) != cudaSuccess) return {Status::Error, who + ": a session's stream failed"};
    }
    std::vector<int> head((size_t) n, 0);
    for (int i = 0; i < n; ++i) {
        const DecodeRequest& r = reqs[i];
        head[(size_t) i] = r.row_tokens ? r.n_tokens : (r.next_token || r.logits) ? 1 : 0;
    }
    const BatchView v{w, ss.data(), reqs, head.data(), n, st};
    GraphLru<core::CapturedGraph>::Key key;
    if (!batch_stage(v, key, err)) return {Status::Error, who + ": " + err};
    struct End {   // every exit after the stage ends the window (batch_end): an early one here, the last after its sync
        BatchSession& s;
        bool open = true;
        ~End() {
            if (open) s.batch_end(std::nullopt);
        }
    } end{*this};
    if (batch_key_per_seg()) {
        for (int i = 0; i < n; ++i)
            key.insert(key.end(), {(uint64_t) (uintptr_t) ss[(size_t) i], (uint64_t) w.segs[(size_t) i].rows, (uint64_t) head[(size_t) i]});
    } else {
        if (batch_key_sessions())
            for (int i = 0; i < n; ++i) key.push_back((uint64_t) (uintptr_t) ss[(size_t) i]);
        key.push_back((uint64_t) w.rows);
    }
    BatchShared& sh = batch_shared();
    if (!batch_captured()) {
        if (!batch_forward(v, err)) {
            {
                core::window_clock::Timer t(core::window_clock::Part::gpu_wait);   // the drain only
                cudaStreamSynchronize(st);
            }
            return {Status::Error, who + ": " + err};
        }
    } else if (core::CapturedGraph* g = sh.graphs.find(key)) {
        if (!g->launch(st, err)) return {Status::Error, who + ": " + err};
    } else if (uint8_t* seen = sh.seen.find(key); seen == nullptr) {
        sh.seen.insert(std::move(key), uint8_t(BatchShared::kSeenOnce));
        if (!batch_forward(v, err)) return {Status::Error, who + ": " + err};
    } else if (*seen == BatchShared::kGraphless || batch_capture_held().load(std::memory_order_relaxed)) {
        if (!batch_forward(v, err)) return {Status::Error, who + ": " + err};
    } else {
        // a composition's first window runs as launched, then is captured for the next ones: the graph is built while
        // the card runs the window
        if (!batch_forward(v, err)) return {Status::Error, who + ": " + err};
        core::CapturedGraph fresh;
        if (!fresh.begin(st, err)) return {Status::Error, who + ": " + err};
        const auto drop = [&] {   // the stream leaves the capture before the window's end syncs it
            cudaGraph_t dropped = nullptr;
            cudaStreamEndCapture(st, &dropped);
            if (dropped) cudaGraphDestroy(dropped);
            cudaGetLastError();
        };
        bool ok = false;
        try {
            ok = batch_forward(v, err);
        } catch (...) {
            drop();
            throw;
        }
        if (!ok) {
            drop();
            return {Status::Error, who + ": " + err};
        }
        if (!fresh.end(st, err)) {
            // the graph's own device memory is what the card is short of: this window ran direct above and the
            // composition keeps running without a graph; any other failure fails the window
            if (fresh.status() != cudaErrorMemoryAllocation) return {Status::Error, who + ": " + err};
            (void) cudaGetLastError();
            err.clear();
            if (!sh.graph_short_noted) {
                sh.graph_short_noted = true;
                basalt::log::warn("basalt batch", "%s: a window's graph found no device memory: windows of its composition run without one",
                                  who.c_str());
            }
            *seen = BatchShared::kGraphless;
        } else {
            sh.graphs.insert(std::move(key), std::move(fresh));
        }
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return {Status::Error, who + ": CUDA: " + cudaGetErrorString(e)};
    // each session its rows back, then its draws, all queued; one sync, then the picks
    std::vector<const int32_t*> picks((size_t) n, nullptr);
    const bool together = batch_draw_together(v);
    for (int i = 0; i < n; ++i) {
        ss[(size_t) i]->batch_take(v, i);
        if (!together && head[(size_t) i] > 0 && (picks[(size_t) i] = ss[(size_t) i]->batch_draw(v, i, err)) == nullptr)
            return {Status::Error, who + ": " + err};
    }
    if (together && !batch_draw_all(v, picks.data(), err)) return {Status::Error, who + ": " + err};
    cudaError_t synced = cudaSuccess;
    {
        core::window_clock::Timer t(core::window_clock::Part::gpu_wait);   // the window's one sync
        synced = cudaStreamSynchronize(st);
    }
    end.open = false;
    if (!batch_end(synced) || synced != cudaSuccess)
        return {Status::Error, who + (synced == cudaSuccess ? ": the window was stopped" : ": the batch window failed")};
    for (int i = 0; i < n; ++i) {
        const DecodeRequest& r = reqs[i];
        const int h = head[(size_t) i];
        if (h == 0) continue;
        if (r.row_tokens) std::copy(picks[(size_t) i], picks[(size_t) i] + h, r.row_tokens);
        if (r.next_token) *r.next_token = picks[(size_t) i][h - 1];
    }
    return {};
}

Result BatchSession::decode_batch_stage0(ModelSession* const* peers, const DecodeRequest* reqs, int n) {
    if (n < 1) return {Status::Error, std::string(batch_name()) + ": empty split pipeline batch"};
    const std::string who = batch_name();
    if (!batch_stage0_capable() || batch_captured()) return {Status::NotImplemented, who + ": split pipeline not supported"};
    std::vector<BatchSession*> ss;
    ss.reserve((size_t) n);
    for (int i = 0; i < n; ++i) {
        BatchSession* s = dynamic_cast<BatchSession*>(peers[i]);
        if (s == nullptr || &s->batch_shared() != &batch_shared() || std::find(ss.begin(), ss.end(), s) != ss.end())
            return {Status::Error, who + ": a batch of sessions that are not distinct sessions of this model"};
        ss.push_back(s);
    }
    if (ss[0] != this) return {Status::Error, who + ": a batch runs on its first session"};
    if (std::any_of(ss.begin(), ss.end(), [](const BatchSession* s) { return !s->batch_ready(); }))
        return {Status::NotImplemented, who + ": session not ready for split pipeline"};
    BatchWindow w;
    std::string err;
    if (!w.build(reqs, n, batch_capacity(), batch_context(), err)) return {Status::Error, who + ": " + err};
    for (int i = 0; i < n; ++i)
        if (!ss[(size_t) i]->batch_reserve_stage0(reqs[i], err)) return {Status::Refused, who + ": " + err};
    const cudaStream_t st0 = batch_stream_stage0();
    for (int i = 1; i < n; ++i) {
        const cudaStream_t s = ss[(size_t) i]->batch_stream_stage0();
        if (s == st0) continue;
        bool seen = false;
        for (int j = 1; j < i && !seen; ++j) seen = ss[(size_t) j]->batch_stream_stage0() == s;
        if (!seen && cudaStreamSynchronize(s) != cudaSuccess)
            return {Status::Error, who + ": a session's stream failed"};
    }
    std::vector<int> head((size_t) n, 0);
    for (int i = 0; i < n; ++i) {
        const DecodeRequest& r = reqs[i];
        head[(size_t) i] = r.row_tokens ? r.n_tokens : (r.next_token || r.logits) ? 1 : 0;
    }
    const BatchView v0{w, ss.data(), reqs, head.data(), n, st0};
    GraphLru<core::CapturedGraph>::Key key;
    if (!batch_stage(v0, key, err)) return {Status::Error, who + ": " + err};
    if (!batch_forward_stage0(v0, err)) {
        cudaStreamSynchronize(st0);
        return {Status::Error, who + ": " + err};
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return {Status::Error, who + ": CUDA: " + cudaGetErrorString(e)};
    split_stage_.w = std::move(w);
    split_stage_.ss = std::move(ss);
    split_stage_.head = std::move(head);
    split_stage_.active = true;
    return {};
}

Result BatchSession::decode_batch_stage1(ModelSession* const* peers, const DecodeRequest* reqs, int n) {
    const std::string who = batch_name();
    if (!split_stage_.active || (int) split_stage_.ss.size() != n)
        return {Status::Error, who + ": stage 1 called without a matching stage 0"};
    for (int i = 0; i < n; ++i)
        if (split_stage_.ss[(size_t) i] != peers[i])
            return {Status::Error, who + ": stage 1 sessions do not match stage 0"};
    split_stage_.active = false;
    std::string err;
    const cudaStream_t st1 = batch_stream_stage1();
    struct End {
        BatchSession& s;
        bool open = true;
        ~End() {
            if (open) s.batch_end(std::nullopt);
        }
    } end{*this};
    for (int i = 0; i < n; ++i)
        if (!split_stage_.ss[(size_t) i]->batch_reserve_stage1(reqs[i], err)) return {Status::Refused, who + ": " + err};
    for (int i = 1; i < n; ++i) {
        const cudaStream_t s = split_stage_.ss[(size_t) i]->batch_stream_stage1();
        if (s == st1) continue;
        bool seen = false;
        for (int j = 1; j < i && !seen; ++j) seen = split_stage_.ss[(size_t) j]->batch_stream_stage1() == s;
        if (!seen && cudaStreamSynchronize(s) != cudaSuccess)
            return {Status::Error, who + ": a session's stage-1 stream failed"};
    }
    const BatchView v1{split_stage_.w, split_stage_.ss.data(), reqs, split_stage_.head.data(), n, st1};
    if (!batch_forward_stage1(v1, err)) {
        cudaStreamSynchronize(st1);
        return {Status::Error, who + ": " + err};
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return {Status::Error, who + ": CUDA: " + cudaGetErrorString(e)};
    std::vector<const int32_t*> picks((size_t) n, nullptr);
    const bool together = batch_draw_together(v1);
    for (int i = 0; i < n; ++i) {
        split_stage_.ss[(size_t) i]->batch_take(v1, i);
        if (!together && split_stage_.head[(size_t) i] > 0 &&
            (picks[(size_t) i] = split_stage_.ss[(size_t) i]->batch_draw(v1, i, err)) == nullptr)
            return {Status::Error, who + ": " + err};
    }
    if (together && !batch_draw_all(v1, picks.data(), err)) return {Status::Error, who + ": " + err};
    const cudaError_t synced = cudaStreamSynchronize(st1);
    end.open = false;
    if (!batch_end(synced) || synced != cudaSuccess)
        return {Status::Error, who + (synced == cudaSuccess ? ": the window was stopped" : ": the batch window failed")};
    for (int i = 0; i < n; ++i) {
        const DecodeRequest& r = reqs[i];
        const int h = split_stage_.head[(size_t) i];
        if (h == 0) continue;
        if (r.row_tokens) std::copy(picks[(size_t) i], picks[(size_t) i] + h, r.row_tokens);
        if (r.next_token) *r.next_token = picks[(size_t) i][h - 1];
    }
    return {};
}

}  // namespace basalt::model
