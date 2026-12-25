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
    for (const auto& ev : obs.events) {
        if (ev.kind == TransportRingEventKind::kStreamSynchronize) {
            why = "recorded kStreamSynchronize inside slice loop";
            return false;
        }
    }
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
    const bool mode_cases[] = {false, true};

    for (bool peer : mode_cases) {
        const int eff_dst = (peer && !peer_ok) ? src_dev : dst_dev;
        if (peer && !peer_ok) {
            std::printf("note transport_ring_probe peer mode: no verified cross-GPU P2P; exercising same-device %d->%d\n",
                        src_dev, eff_dst);
        }
        for (int rows : row_cases) {
            const std::string tag = std::string("transport_ring_probe ") + (peer ? "peer" : "mapped") +
                                    " rows=" + std::to_string(rows) + " (" + std::to_string(src_dev) + "->" +
                                    std::to_string(eff_dst) + ")";
            std::string err;
            TransportRingObserver obs;
            const bool ok = basalt::models::mistral5::split_prototype::transport_ring_probe(
                src_dev, eff_dst, rows, kEmbd, peer, err, &obs);
            check(ok && err.empty(), tag + " runs cleanly" + (err.empty() ? "" : " (" + err + ")"));
            check(obs.bitwise_match, tag + " bitwise parity vs synchronous reference");
            std::string order_why;
            const bool ordered = verify_ring_order(obs, peer, order_why);
            check(ordered, tag + " event ordering & zero slice-loop sync" +
                               (order_why.empty() ? "" : " (" + order_why + ")"));
        }
    }

    // Exercise the 6-argument public prototype signature directly.
    std::string err;
    const int sig_dst = peer_ok ? dst_dev : src_dev;
    const bool direct_ok = basalt::models::mistral5::split_prototype::transport_ring_probe(
        src_dev, sig_dst, 16, kEmbd, true, err);
    check(direct_ok && err.empty(),
          std::string("transport_ring_probe 6-arg signature") + (err.empty() ? "" : " (" + err + ")"));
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
