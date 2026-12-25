// src/models/mistral5/split_prototype.cpp - scratch GPU prototype for split transport rings and async staging.
#include "models/mistral5/split_prototype.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "models/mistral5/split_run.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::models::mistral5::split_prototype {
namespace {

cudaError_t observed_stream_synchronize(cudaStream_t stream, int dev, int slice, int slot,
                                        TransportRingObserver* observer) {
    if (observer) observer->record(TransportRingEventKind::kStreamSynchronize, slice, slot, dev);
    return cudaStreamSynchronize(stream);
}

struct RingResources {
    int src_dev = 0;
    int dst_dev = 0;
    SplitHop hop{};
    cudaStream_t src_stream = nullptr;
    cudaStream_t dst_stream = nullptr;
    float* d_in_all = nullptr;
    float* d_out_all = nullptr;
    float* d_ref_dst = nullptr;
    TransportRingObserver* observer = nullptr;
    bool src_drained = false;
    bool dst_drained = false;

    ~RingResources() {
        // Drain both source and destination streams before destroying any shared events or buffers.
        if (src_stream && !src_drained) {
            const core::OnDevice on(src_dev);
            (void) observed_stream_synchronize(src_stream, src_dev, -1, -1, observer);
        }
        if (dst_stream && !dst_drained) {
            const core::OnDevice on(dst_dev);
            (void) observed_stream_synchronize(dst_stream, dst_dev, -1, -1, observer);
        }
        {
            const core::OnDevice on(src_dev);
            for (int i = 0; i < 2; ++i) {
                if (hop.ready[i]) (void) cudaEventDestroy(hop.ready[i]);
                if (hop.src_dev[i]) (void) cudaFree(hop.src_dev[i]);
                if (hop.pinned[i]) (void) cudaFreeHost(hop.pinned[i]);
            }
            if (d_in_all) (void) cudaFree(d_in_all);
            if (src_stream) (void) cudaStreamDestroy(src_stream);
        }
        {
            const core::OnDevice on(dst_dev);
            for (int i = 0; i < 2; ++i) {
                if (hop.consumed[i]) (void) cudaEventDestroy(hop.consumed[i]);
                if (hop.dst_dev[i]) (void) cudaFree(hop.dst_dev[i]);
            }
            if (d_out_all) (void) cudaFree(d_out_all);
            if (d_ref_dst) (void) cudaFree(d_ref_dst);
            if (dst_stream) (void) cudaStreamDestroy(dst_stream);
        }
        (void) cudaGetLastError();
    }
};

bool check_cuda(cudaError_t ce, const char* what, std::string& err) {
    if (ce == cudaSuccess) return true;
    (void) cudaGetLastError();
    err = std::string("transport_ring_probe: ") + what + ": " + cudaGetErrorString(ce);
    return false;
}

}  // namespace

bool transport_ring_probe(int src_dev, int dst_dev, int rows, int n_embd, bool peer, std::string& err) {
    return transport_ring_probe(src_dev, dst_dev, rows, n_embd, peer, err, nullptr);
}

bool transport_ring_probe(int src_dev, int dst_dev, int rows, int n_embd, bool peer, std::string& err,
                          TransportRingObserver* observer) {
    err.clear();
    if (observer) *observer = TransportRingObserver{};
    if (src_dev < 0 || dst_dev < 0 || rows <= 0 || n_embd <= 0) {
        err = "transport_ring_probe: invalid device or shape arguments";
        return false;
    }
    const int64_t elems = (int64_t) rows * (int64_t) kStreams * (int64_t) n_embd;
    if ((elems & 3) != 0) {
        err = "transport_ring_probe: element count must be a multiple of 4";
        return false;
    }
    if (peer && src_dev != dst_dev && !core::can_access_peer(src_dev, dst_dev)) {
        err = "transport_ring_probe: verified peer access unavailable between devices";
        return false;
    }

    constexpr int kSlices = 6;
    const uint64_t bytes = split_handoff_streams_bytes(rows, n_embd);
    const size_t total_elems = (size_t) kSlices * (size_t) elems;
    const size_t total_bytes = (size_t) kSlices * (size_t) bytes;

    std::vector<float> h_in(total_elems);
    for (int s = 0; s < kSlices; ++s) {
        const size_t base = (size_t) s * (size_t) elems;
        for (size_t i = 0; i < (size_t) elems; ++i) {
            const uint32_t v = (uint32_t) ((i + 1u) * 2654435761u ^ ((uint32_t) (s + 1) * 0x9e3779b9u) ^
                                           ((uint32_t) rows * 131u));
            h_in[base + i] = (float) ((int32_t) (v & 0xffffu) - 32768) * 0.0078125f;
        }
    }

    RingResources res;
    res.src_dev = src_dev;
    res.dst_dev = dst_dev;
    res.hop.transport = peer ? SplitHopTransport::kPeer : SplitHopTransport::kAsyncMapped;
    res.hop.bytes = bytes;
    res.hop.slot = 0;
    res.observer = observer;

    {
        const core::OnDevice on(src_dev);
        if (!check_cuda(cudaStreamCreateWithFlags(&res.src_stream, cudaStreamNonBlocking), "src stream", err)) return false;
        if (!check_cuda(cudaMalloc(&res.d_in_all, total_bytes), "malloc d_in_all", err)) return false;
        if (!check_cuda(cudaMemcpyAsync(res.d_in_all, h_in.data(), total_bytes, cudaMemcpyHostToDevice, res.src_stream), "upload d_in_all", err)) {
            return false;
        }
        for (int i = 0; i < 2; ++i) {
            if (!check_cuda(cudaMalloc(&res.hop.src_dev[i], (size_t) bytes), "malloc src_dev", err)) return false;
            if (!check_cuda(cudaEventCreateWithFlags(&res.hop.ready[i], cudaEventDisableTiming), "create ready", err)) {
                return false;
            }
            if (!peer) {
                if (!check_cuda(cudaHostAlloc((void**) &res.hop.pinned[i], (size_t) bytes, cudaHostAllocPortable),
                                "alloc pinned", err)) {
                    return false;
                }
            }
        }
    }

    {
        const core::OnDevice on(dst_dev);
        if (!check_cuda(cudaStreamCreateWithFlags(&res.dst_stream, cudaStreamNonBlocking), "dst stream", err)) return false;
        if (!check_cuda(cudaMalloc(&res.d_out_all, total_bytes), "malloc d_out_all", err)) return false;
        if (!check_cuda(cudaMemsetAsync(res.d_out_all, 0x5a, total_bytes, res.dst_stream), "memset d_out_all", err)) return false;
        if (!check_cuda(cudaMalloc(&res.d_ref_dst, (size_t) bytes), "malloc d_ref_dst", err)) return false;
        for (int i = 0; i < 2; ++i) {
            if (!check_cuda(cudaMalloc(&res.hop.dst_dev[i], (size_t) bytes), "malloc dst_dev", err)) return false;
            if (!check_cuda(cudaEventCreateWithFlags(&res.hop.consumed[i], cudaEventDisableTiming), "create consumed", err)) {
                return false;
            }
        }
    }

    const int syncs_before_loop = observer ? observer->total_stream_syncs : 0;
    // Slice loop: strictly asynchronous event-ordered 2-slot ring with zero cudaStreamSynchronize calls.
    for (int s = 0; s < kSlices; ++s) {
        const int slot = res.hop.slot & 1;
        const float* slice_in = res.d_in_all + (size_t) s * (size_t) elems;
        float* slice_out = res.d_out_all + (size_t) s * (size_t) elems;

        {
            const core::OnDevice on(src_dev);
            if (s >= 2) {
                if (!check_cuda(cudaStreamWaitEvent(res.src_stream, res.hop.consumed[slot], 0),
                                "src wait consumed", err)) {
                    return false;
                }
                if (observer) {
                    observer->record(TransportRingEventKind::kSourceWaitConsumed, s, slot, src_dev);
                    observer->record(TransportRingEventKind::kSlotReuse, s, slot, src_dev);
                }
            }
            if (!check_cuda(cudaMemcpyAsync(res.hop.src_dev[slot], slice_in, (size_t) bytes,
                                            cudaMemcpyDeviceToDevice, res.src_stream),
                            "stage slice into src_dev", err)) {
                return false;
            }
            if (peer) {
                basalt::kernels::copy_peer(res.hop.dst_dev[slot], res.hop.src_dev[slot], elems, (void*) res.src_stream);
                if (!check_cuda(cudaGetLastError(), "copy_peer", err)) return false;
            } else {
                if (!check_cuda(cudaMemcpyAsync(res.hop.pinned[slot], res.hop.src_dev[slot], (size_t) bytes,
                                                cudaMemcpyDeviceToHost, res.src_stream),
                                "async D2H", err)) {
                    return false;
                }
            }
            if (observer) observer->record(TransportRingEventKind::kSourceCopy, s, slot, src_dev);
            if (!check_cuda(cudaEventRecord(res.hop.ready[slot], res.src_stream), "record ready", err)) return false;
            if (observer) observer->record(TransportRingEventKind::kReadyRecord, s, slot, src_dev);
        }

        {
            const core::OnDevice on(dst_dev);
            if (!check_cuda(cudaStreamWaitEvent(res.dst_stream, res.hop.ready[slot], 0), "dst wait ready", err)) {
                return false;
            }
            if (observer) observer->record(TransportRingEventKind::kDestWaitReady, s, slot, dst_dev);
            if (!peer) {
                if (!check_cuda(cudaMemcpyAsync(res.hop.dst_dev[slot], res.hop.pinned[slot], (size_t) bytes,
                                                cudaMemcpyHostToDevice, res.dst_stream),
                                "async H2D", err)) {
                    return false;
                }
                if (observer) observer->record(TransportRingEventKind::kDestCopy, s, slot, dst_dev);
            }
            if (!check_cuda(cudaMemcpyAsync(slice_out, res.hop.dst_dev[slot], (size_t) bytes,
                                            cudaMemcpyDeviceToDevice, res.dst_stream),
                            "capture slice_out", err)) {
                return false;
            }
            if (!check_cuda(cudaEventRecord(res.hop.consumed[slot], res.dst_stream), "record consumed", err)) {
                return false;
            }
            if (observer) observer->record(TransportRingEventKind::kConsumedRecord, s, slot, dst_dev);
        }

        res.hop.slot = (res.hop.slot + 1) & 1;
    }

    const int syncs_after_loop = observer ? observer->total_stream_syncs : 0;

    // Drain streams after the slice loop.
    {
        const core::OnDevice on(src_dev);
        if (!check_cuda(observed_stream_synchronize(res.src_stream, src_dev, -1, -1, observer),
                        "drain src_stream", err)) {
            return false;
        }
        res.src_drained = true;
    }
    {
        const core::OnDevice on(dst_dev);
        if (!check_cuda(observed_stream_synchronize(res.dst_stream, dst_dev, -1, -1, observer),
                        "drain dst_stream", err)) {
            return false;
        }
        res.dst_drained = true;
    }
    const int syncs_after_drain = observer ? observer->total_stream_syncs : 0;

    std::vector<float> h_got(total_elems, 0.0f);
    {
        const core::OnDevice on(dst_dev);
        if (!check_cuda(cudaMemcpy(h_got.data(), res.d_out_all, total_bytes, cudaMemcpyDeviceToHost),
                        "download d_out_all", err)) {
            return false;
        }
    }

    // Synchronous reference transfer for bitwise comparison.
    std::vector<float> h_ref(total_elems, 0.0f);
    std::vector<float> h_tmp((size_t) elems, 0.0f);
    for (int s = 0; s < kSlices; ++s) {
        const float* slice_in = res.d_in_all + (size_t) s * (size_t) elems;
        if (peer && src_dev != dst_dev) {
            if (!check_cuda(cudaMemcpyPeer(res.d_ref_dst, dst_dev, slice_in, src_dev, (size_t) bytes),
                            "sync ref peer copy", err)) {
                return false;
            }
        } else {
            {
                const core::OnDevice on(src_dev);
                if (!check_cuda(cudaMemcpy(h_tmp.data(), slice_in, (size_t) bytes, cudaMemcpyDeviceToHost),
                                "sync ref d2h", err)) {
                    return false;
                }
            }
            {
                const core::OnDevice on(dst_dev);
                if (!check_cuda(cudaMemcpy(res.d_ref_dst, h_tmp.data(), (size_t) bytes, cudaMemcpyHostToDevice),
                                "sync ref h2d", err)) {
                    return false;
                }
            }
        }
        {
            const core::OnDevice on(dst_dev);
            if (!check_cuda(cudaMemcpy(h_ref.data() + (size_t) s * (size_t) elems, res.d_ref_dst, (size_t) bytes,
                                       cudaMemcpyDeviceToHost),
                            "sync ref download", err)) {
                return false;
            }
        }
    }

    const bool bitwise_match = std::memcmp(h_got.data(), h_ref.data(), total_bytes) == 0;
    if (observer) {
        observer->slices_run = kSlices;
        observer->slice_loop_stream_syncs = syncs_after_loop - syncs_before_loop;
        observer->drain_stream_syncs = syncs_after_drain - syncs_after_loop;
        observer->bitwise_match = bitwise_match;
    }
    if (!bitwise_match) {
        err = "transport_ring_probe: bitwise mismatch against synchronous reference";
        return false;
    }
    return true;
}
GraphCaptureObserver& graph_capture_observer_for_test() {
    static GraphCaptureObserver observer;
    return observer;
}

void graph_capture_observe_begin() {
    auto& observer = graph_capture_observer_for_test();
    observer.capturing = true;
    ++observer.captures_started;
}

void graph_capture_observe_end() {
    auto& observer = graph_capture_observer_for_test();
    observer.capturing = false;
    ++observer.captures_completed;
}
}  // namespace basalt::models::mistral5::split_prototype
