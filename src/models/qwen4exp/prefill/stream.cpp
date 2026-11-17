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
    if (stream_all && first_stage && single_chunk && LB == 0 && LE == g.n_layers && !ppc && m.hist_on
        && !readbacks_stall) {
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
        seq_start.assign((size_t) g.n_layers + 1, 0);
        if (m.tp_sync != nullptr) return true;   // tensor mode: every expert half stays in VRAM
        std::vector<Stager::Job> js;
        for (int64_t l = LB; l < LE; ++l) {
            seq_start[(size_t) l] = seq.size();
            for (int32_t e = 0; e < m.g->n_expert; ++e) {
                if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                if (ppc && ppc->peer && ppc->peer->has(l, e)) continue;   // multi-GPU: computed on (or read from) the peer
                int job = -1;
                const uint8_t* b = nullptr;
                if (core::PeerExperts* t = m.ring_tier(l, e)) {   // no host copy: from the tier card holding it
                    seq.push_back({(int32_t) l, e, nullptr, -1, t->slot_ptr(l, e), t->device()});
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
        for (int64_t l = LE; l <= g.n_layers; ++l) {
            seq_start[(size_t) l] = seq.size();
        }
        m.stager->start(std::move(js));
    }
    chunk_stager_done.st = stream_all ? m.stager.get() : nullptr;
    peer_async = remote_device >= 0 && m.peer_stage.setup(remote_device, (size_t) MAXBLOB());
    for (size_t i = 0; i < m.ring_more.size(); ++i) {
        if (m.more_stage.size() <= i) m.more_stage.push_back(std::make_unique<PeerStage>());
        m.more_stage[i]->setup(m.ring_more[i]->device(), (size_t) MAXBLOB());   // not set up: a direct copy between the cards
    }
    if (threaded_issue) {
        issuer = std::thread([this] {
            const core::OnDevice od(m.device);
            PinnedCopyDecision pinned_copy;
            for (size_t idx = 0; idx < seq.size(); ++idx) {
                if (idx >= a_consumed.load(std::memory_order_acquire) + (size_t) m.ring) {
                    (void) cudaStreamQuery(m.copy);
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
                if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0);
                if (!skip) {
                    if (en.pdev != nullptr) {
                        m.card_copy(m.stage_dev[sl], en.pdev, en.card >= 0 ? en.card : remote_device, bytes, peer_async);
                        ++iss_dma;
                    } else if (en.job < 0) {
                        cudaMemcpyAsync(m.stage_dev[sl], en.blob, bytes, cudaMemcpyHostToDevice, m.copy);
                        ++iss_dma;
                    } else {
                        const uint8_t* hb = m.stager->wait(en.job);
                        cudaMemcpyAsync(m.stage_dev[sl], hb, bytes, cudaMemcpyHostToDevice, m.copy);
                        m.stager->issued_one(en.job, m.copy);
                    }
                }
                // Preserve the ring dependency even when routing proves the copy is unnecessary.
                cudaEventRecord(m.copied[sl], m.copy);
                // Flush the copy stream periodically so queued copies and their events reach the compute stream.
                if ((idx & 15) == 15 || idx + 1 == seq.size() || en.job >= 0) (void) cudaStreamQuery(m.copy);
                m.stage_live[sl] = true;
                iss_ms += ms_since(th);
                if (!skip) ++iss_streamed;
                a_issued.store(idx + 1, std::memory_order_release);
            }
        });
    }
    return true;
}

}  // namespace basalt::prefill
