#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/loop_adapter.hpp"
#include "basalt/platform/system.hpp"
#include <algorithm>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::publish_route(int64_t layer) {
    if (!route_snapshot.counts) return true;
    const size_t stride = (size_t) g.n_expert, offset = (size_t) layer * stride;
    if (cudaMemcpyAsync(route_snapshot.counts + offset, m.hist + offset, stride * sizeof(uint32_t),
                        cudaMemcpyDeviceToHost, cs) != cudaSuccess) {
        err = "prefill: could not read routing counts";
        return false;
    }
    if (cudaEventRecord(route_snapshot.ready[(size_t) layer], cs) != cudaSuccess) {
        cudaStreamSynchronize(cs);  // the copy still owns the host row until it finishes
        err = "prefill: could not record routing readiness";
        return false;
    }
    route_snapshot.recorded.store(layer, std::memory_order_release);
    return true;
}

namespace {
bool checked(cudaError_t status, const char* operation, std::string& error) {
    if (status == cudaSuccess) return true;
    error = std::string("prefill: expert ") + operation + ": " + cudaGetErrorString(status);
    return false;
}
}  // namespace

bool Prefill::Run::Chunk::wait_copy(int sl, cudaStream_t stream) {
    return checked(cudaStreamWaitEvent(stream, m.copied[sl], 0), "copy wait", err);
}

bool Prefill::Run::Chunk::record_used(int sl, cudaStream_t stream) {
    return checked(cudaEventRecord(m.used[sl], stream), "slot release", err);
}

bool Prefill::Run::Chunk::stage(int sl, const StreamEntry& en, size_t bytes, bool skip, std::string& error) {
    if (m.stage_live[sl] &&
        !checked(cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0), "slot wait", error)) return false;
    if (!skip) {
        uint8_t* dst = m.stage_dev[sl];
        if (en.pdev) {
            if (peer_async) m.peer_stage.copy(dst, en.pdev, bytes, m.copy);
            else if (!checked(cudaMemcpyPeerAsync(dst, m.device, en.pdev, remote_device, bytes, m.copy),
                              "peer copy", error)) return false;
        } else {
            const uint8_t* src = en.job < 0 ? en.blob : m.stager->wait(en.job);
            if (!checked(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, m.copy), "upload", error)) return false;
            if (en.job >= 0 && !checked(m.stager->issued_one(en.job, m.copy), "host buffer release", error)) return false;
        }
    }
    // Even a skipped copy must preserve the ring dependency.
    if (!checked(cudaEventRecord(m.copied[sl], m.copy), "copy event", error)) return false;
    m.stage_live[sl] = true;
    return true;
}

bool Prefill::Run::Chunk::start_stream() {
    // Measured on a Windows 11 WDDM box (RTX 5060 Ti 16 GB on PCIe 3.0, CUDA 13.3): every per-layer
    // host readback of the routing counts costs ~32 ms regardless of the stream it rides on - D2H alone
    // with no events (6808 ms), events removed or not, on the compute stream or a side stream waiting
    // only the routing mark (6827 ms). 48 layers = ~1.5 s per chunk: prefill 5131 ms -> 6816 ms, and
    // the copies the snapshot saves cannot repay that. The same driver model batches submissions
    // wherever the platform layer reports that device memory pages out to system memory (Windows
    // and WSL2), so a readback in the middle of a working queue serializes it there and the
    // snapshot stays off until a cheaper host view of routing exists; elsewhere the flag is false
    // and the snapshot path runs unchanged.
    const bool readbacks_stall = basalt::platform::gpu_memory_pages();
    if (!basalt::kernels::loop_adapter().loaded() && stream_all && first_stage && single_chunk && LB == 0 &&
        LE == g.n_layers && !ppc && m.hist_on && !readbacks_stall) {
        const size_t bytes = (size_t) g.n_layers * g.n_expert * sizeof(uint32_t);
        route_snapshot.stream = cs;
        uint32_t* counts = nullptr;
        if (cudaMallocHost((void**) &counts, bytes) == cudaSuccess) {
            route_snapshot.ready.resize((size_t) g.n_layers, nullptr);
            bool ready = true;
            for (cudaEvent_t& event : route_snapshot.ready) {
                if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess) {
                    ready = false;
                    break;
                }
            }
            // A missing hint leaves the original streaming path available.
            if (ready) route_snapshot.counts = counts;
            else cudaFreeHost(counts);
        }
    }
    if (stream_all) {
        const auto& la = basalt::kernels::loop_adapter();
        const int64_t n_seq_steps = la.loaded() ? la.n_steps() : g.n_layers;
        seq_start.assign((size_t) n_seq_steps + 1, 0);
        if (m.tp_sync != nullptr) return true;   // tensor mode: every expert half stays in VRAM
        std::vector<Stager::Job> js;
        const int64_t step_lo = la.loaded() ? 0 : c_lb;
        const int64_t step_hi = la.loaded() ? n_seq_steps : c_le;
        for (int64_t step = step_lo; step < step_hi; ++step) {
            const int64_t l = la.loaded() ? la.step(step).phys_layer : step;
            seq_start[(size_t) step] = seq.size();
            for (int32_t e = 0; e < m.g->n_expert; ++e) {
                if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                if (ppc && ppc->peer && ppc->peer->has(l, e)) continue;   // multi-GPU: computed on (or read from) the peer
                int job = -1;
                const uint8_t* b = nullptr;
                if (m.ring_peer && m.ring_peer->exclusive() && m.ring_peer->has(l, e)) {   // no host copy: from the peer
                    seq.push_back({(int32_t) l, e, nullptr, -1, m.ring_peer->slot_ptr(l, e)});
                    continue;
                }
                if (const uint8_t* rp = remote_blob(l, e)) {   // no pinned host copy: from the other card's cache
                    seq.push_back({(int32_t) l, e, nullptr, -1, rp});
                    continue;
                }
                {
                    b = m.src->blob(l, e);
                    if (!b) { err = "prefill: expert source has no blob"; return false; }
                    if (!m.src->pinned(l, e)) {
                        job = (int) js.size();
                        js.push_back(make_job(*m.src, l, e, b, (size_t) lay0.blob_size(l, e)));
                    }
                }
                seq.push_back({(int32_t) l, e, b, job, nullptr});
            }
        }
        for (int64_t step = step_hi; step <= n_seq_steps; ++step) {
            seq_start[(size_t) step] = seq.size();
        }
        m.stager->start(std::move(js));
    }
    chunk_stager_done.st = stream_all ? m.stager.get() : nullptr;
    peer_async = remote_device >= 0 && m.peer_stage.setup(remote_device, (size_t) MAXBLOB());
    if (threaded_issue) {
        issuer = std::thread([this] {
            const core::OnDevice od(m.device);
            PinnedCopyDecision pinned_copy;
            std::string issue_error;
            const auto flush_copy = [&] {
                const cudaError_t e = cudaStreamQuery(m.copy);
                if (e == cudaErrorNotReady || checked(e, "stream query", issue_error)) return true;
                copies.fail(issue_error);
                return false;
            };
            for (size_t idx = 0; idx < seq.size(); ++idx) {
                if (idx >= a_consumed.load(std::memory_order_acquire) + (size_t) m.ring) {
                    if (!flush_copy()) return;
                    while (idx >= a_consumed.load(std::memory_order_acquire) + (size_t) m.ring) {
                        if (a_stop.load(std::memory_order_acquire)) return;
                        std::this_thread::yield();
                    }
                }
                const StreamEntry& en = seq[idx];
                const int sl = (int) (idx % (size_t) m.ring);
                const auto th = Clock::now();
                const bool skip = pinned_copy.skip(en, route_snapshot.counts != nullptr, m.stage_live[sl],
                    [&] { return cudaEventQuery(m.used[m.used_of[sl]]) == cudaSuccess; },
                    [&] { return route_snapshot.recorded.load(std::memory_order_acquire); },
                    [&](int32_t layer) -> const uint32_t* {
                        if (cudaEventQuery(route_snapshot.ready[(size_t) layer]) != cudaSuccess) return nullptr;
                        return route_snapshot.counts + (size_t) layer * g.n_expert;
                    });
                const size_t bytes = (size_t) lay0.blob_size(en.l, en.e);
                if (!stage(sl, en, bytes, skip, issue_error)) {
                    copies.fail(issue_error);
                    return;
                }
                if (!skip && en.job < 0) ++iss_dma;
                // Flush the copy stream periodically so queued copies and their events reach the compute stream.
                if (((idx & 15) == 15 || idx + 1 == seq.size() || en.job >= 0) && !flush_copy()) return;
                iss_ms += ms_since(th);
                if (!skip) ++iss_streamed;
                copies.publish(idx + 1);
            }
        });
    }
    return true;
}

}  // namespace basalt::prefill
