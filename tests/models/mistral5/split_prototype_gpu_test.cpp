// tests/models/mistral5/split_prototype_gpu_test.cpp - GPU prototype tests for Mistral 5 split optimizations.
// Needs two sm_120 GPUs; exits 77 without them.
#include "basalt/core/card_link.hpp"
#include "models/mistral5/split_prototype.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using basalt::models::mistral5::split_prototype::TransportRingEvent;
using basalt::models::mistral5::split_prototype::TransportRingEventKind;
using basalt::models::mistral5::split_prototype::TransportRingObserver;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
    if (!ok) ++failures;
}

std::vector<int> sm120_devices() {
    std::vector<int> out;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return out;
    int prev = 0;
    cudaGetDevice(&prev);
    for (int d = 0; d < n; ++d) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) continue;
        if (prop.major != 12) continue;
        cudaSetDevice(d);
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b >= (2ull << 30)) out.push_back(d);
    }
    cudaSetDevice(prev);
    return out;
}

int find_event(const std::vector<TransportRingEvent>& events, TransportRingEventKind kind, int slice, int slot) {
    for (size_t i = 0; i < events.size(); ++i) {
        if (events[i].kind == kind && events[i].slice == slice && events[i].slot == slot) return (int) i;
    }
    return -1;
}

bool verify_ring_order(const TransportRingObserver& obs, bool peer, std::string& why) {
    if (obs.slices_run < 4) {
        why = "expected at least 4 slices to exercise 2-slot reuse, got " + std::to_string(obs.slices_run);
        return false;
    }
    if (obs.slice_loop_stream_syncs != 0) {
        why = "unexpected cudaStreamSynchronize inside slice loop: " + std::to_string(obs.slice_loop_stream_syncs);
        return false;
    }
    if (obs.drain_stream_syncs != 2) {
        why = "expected 2 drain cudaStreamSynchronize calls, got " + std::to_string(obs.drain_stream_syncs);
        return false;
    }
    if (obs.total_stream_syncs != obs.slice_loop_stream_syncs + obs.drain_stream_syncs) {
        why = "stream sync count mismatch: total=" + std::to_string(obs.total_stream_syncs) +
              " loop=" + std::to_string(obs.slice_loop_stream_syncs) +
              " drain=" + std::to_string(obs.drain_stream_syncs);
        return false;
    }
    int last_consumed = -1;
    for (int s = 0; s < obs.slices_run; ++s) {
        const int slot = s % 2;
        const int src_copy = find_event(obs.events, TransportRingEventKind::kSourceCopy, s, slot);
        const int ready = find_event(obs.events, TransportRingEventKind::kReadyRecord, s, slot);
        const int dst_wait = find_event(obs.events, TransportRingEventKind::kDestWaitReady, s, slot);
        const int consumed = find_event(obs.events, TransportRingEventKind::kConsumedRecord, s, slot);
        if (src_copy < 0 || ready < 0 || dst_wait < 0 || consumed < 0) {
            why = "missing ring event on slice " + std::to_string(s);
            return false;
        }
        if (!(src_copy < ready && ready < dst_wait && dst_wait < consumed)) {
            why = "out-of-order events on slice " + std::to_string(s);
            return false;
        }
        if (!peer) {
            const int dst_copy = find_event(obs.events, TransportRingEventKind::kDestCopy, s, slot);
            if (!(dst_wait < dst_copy && dst_copy < consumed)) {
                why = "mapped destination H2D copy not ordered between wait(ready) and record(consumed) on slice " +
                      std::to_string(s);
                return false;
            }
        }
        if (s >= 2) {
            const int prev_consumed = find_event(obs.events, TransportRingEventKind::kConsumedRecord, s - 2, slot);
            const int wait_consumed = find_event(obs.events, TransportRingEventKind::kSourceWaitConsumed, s, slot);
            const int reuse = find_event(obs.events, TransportRingEventKind::kSlotReuse, s, slot);
            if (prev_consumed < 0 || wait_consumed < 0 || reuse < 0) {
                why = "missing reuse/backpressure event on slice " + std::to_string(s);
                return false;
            }
            if (!(prev_consumed < wait_consumed && wait_consumed < reuse && reuse < src_copy)) {
                why = "slot reuse not gated by prior consumed event on slice " + std::to_string(s);
                return false;
            }
        }
        if (s == obs.slices_run - 1) last_consumed = consumed;
    }
    int loop_sync_events = 0;
    int drain_sync_events = 0;
    for (size_t i = 0; i < obs.events.size(); ++i) {
        if (obs.events[i].kind != TransportRingEventKind::kStreamSynchronize) continue;
        if ((int) i <= last_consumed || obs.events[i].slice >= 0) {
            ++loop_sync_events;
        } else {
            ++drain_sync_events;
        }
    }
    if (loop_sync_events != 0) {
        why = "recorded kStreamSynchronize inside slice loop: " + std::to_string(loop_sync_events);
        return false;
    }
    if (drain_sync_events != 2) {
        why = "expected 2 kStreamSynchronize events during drain, got " + std::to_string(drain_sync_events);
        return false;
    }
    return true;
}

void test_transport_ring_probe(const std::vector<int>& devs) {
    constexpr int kEmbd = 5120;
    int src_dev = devs[0];
    int dst_dev = devs[1];
    bool peer_ok = false;
    for (size_t i = 0; i < devs.size() && !peer_ok; ++i) {
        for (size_t j = 0; j < devs.size() && !peer_ok; ++j) {
            if (i == j) continue;
            if (basalt::core::can_access_peer(devs[i], devs[j])) {
                src_dev = devs[i];
                dst_dev = devs[j];
                peer_ok = true;
            }
        }
    }
    const int row_cases[] = {16, 352};
    for (int rows : row_cases) {
        const std::string tag = "transport_ring_probe mapped rows=" + std::to_string(rows) + " (" +
                                std::to_string(src_dev) + "->" + std::to_string(dst_dev) + ")";
        std::string err;
        TransportRingObserver obs;
        const bool ok = basalt::models::mistral5::split_prototype::transport_ring_probe(
            src_dev, dst_dev, rows, kEmbd, false, err, &obs);
        check(ok && err.empty(), tag + " runs cleanly" + (err.empty() ? "" : " (" + err + ")"));
        check(obs.bitwise_match, tag + " bitwise parity vs synchronous reference");
        std::string order_why;
        const bool ordered = verify_ring_order(obs, false, order_why);
        check(ordered, tag + " event ordering, zero slice-loop sync, and drain syncs" +
                           (order_why.empty() ? "" : " (" + order_why + ")"));
    }

    if (peer_ok) {
        for (int rows : row_cases) {
            const std::string tag = "transport_ring_probe peer rows=" + std::to_string(rows) + " (" +
                                    std::to_string(src_dev) + "->" + std::to_string(dst_dev) + ")";
            std::string err;
            TransportRingObserver obs;
            const bool ok = basalt::models::mistral5::split_prototype::transport_ring_probe(
                src_dev, dst_dev, rows, kEmbd, true, err, &obs);
            check(ok && err.empty(), tag + " runs cleanly" + (err.empty() ? "" : " (" + err + ")"));
            check(obs.bitwise_match, tag + " bitwise parity vs synchronous reference");
            std::string order_why;
            const bool ordered = verify_ring_order(obs, true, order_why);
            check(ordered, tag + " event ordering, zero slice-loop sync, and drain syncs" +
                               (order_why.empty() ? "" : " (" + order_why + ")"));
        }
    } else {
        for (int rows : row_cases) {
            std::printf("skip transport_ring_probe peer parity rows=%d (%d->%d): unverified — no verified cross-GPU P2P pair\n",
                        rows, src_dev, dst_dev);
        }
        std::string reject_err;
        const bool rejected = !basalt::models::mistral5::split_prototype::transport_ring_probe(
            src_dev, dst_dev, 16, kEmbd, true, reject_err);
        check(rejected && !reject_err.empty(),
              "transport_ring_probe rejects unverified cross-GPU peer mode");
    }

    // Exercise the 6-argument public prototype signature directly (cross-GPU mapped).
    std::string err;
    const bool direct_ok = basalt::models::mistral5::split_prototype::transport_ring_probe(
        src_dev, dst_dev, 16, kEmbd, false, err);
    check(direct_ok && err.empty(),
          std::string("transport_ring_probe 6-arg signature (mapped ") + std::to_string(src_dev) + "->" +
              std::to_string(dst_dev) + ")" + (err.empty() ? "" : " (" + err + ")"));
}

}  // namespace

int main() {
    const std::vector<int> devs = sm120_devices();
    if (devs.size() < 2) {
        std::printf("skip mistral5_split_prototype_gpu_test: need 2 sm_120 GPUs, found %zu\n", devs.size());
        return 77;
    }
    test_transport_ring_probe(devs);
    std::printf("\nmistral5_split_prototype_gpu_test: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
