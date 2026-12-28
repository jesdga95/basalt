// src/models/inkling2/kernels/kernels_parity_cpu_abort.cpp - the kernels parity test's checks of the doorbell's
// abort with a host thread serving it, and the timing of the hand-off from graphs of visits with no CPU expert
// work.
#include "kernels_parity_common.hpp"

#include "basalt/core/device_copy.hpp"
#include "../cpu_expert_drain.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/expert_rows.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/platform/clock.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

using namespace basalt::models::inkling2;
namespace bk = basalt::kernels;

namespace inkling2_kernels_parity_detail {

// The bell aborted (what cpu_experts.cpp does for an engine that ends): a merge waiting for a visit nobody serves runs out
// within a bounded time with nothing taken, and the visits queued behind it, or after an abort, publish no payload or bell
// and take nothing; an abort after a served window changes nothing already taken.
void test_cpu_abort() {
    const int K = 8, NE = 128, L = 3, rows = 2, pairs = rows * K, visits = 3;
    CpuBell *bell = nullptr, *bell_d = nullptr;
    float *x_m = nullptr, *x_md = nullptr, *out_m = nullptr, *out_md = nullptr;
    int32_t *ids_m = nullptr, *ids_md = nullptr;
    cudaHostAlloc((void**) &bell, sizeof(CpuBell), cudaHostAllocMapped);
    cudaHostAlloc((void**) &x_m, (size_t) kDecodeRows * E * 4, cudaHostAllocMapped);
    cudaHostAlloc((void**) &ids_m, (size_t) kDecodeRows * K * 4, cudaHostAllocMapped);
    cudaHostAlloc((void**) &out_m, (size_t) kDecodeRows * K * E * 4, cudaHostAllocMapped);
    cudaHostGetDevicePointer((void**) &bell_d, bell, 0);
    cudaHostGetDevicePointer((void**) &x_md, x_m, 0);
    cudaHostGetDevicePointer((void**) &ids_md, ids_m, 0);
    cudaHostGetDevicePointer((void**) &out_md, out_m, 0);
    std::vector<int32_t> ids((size_t) pairs);
    for (int p = 0; p < pairs; ++p) ids[(size_t) p] = (p % K * 7 + p / K) % NE;
    std::vector<unsigned long long> tab(NE);
    for (int e = 0; e < NE; ++e) tab[(size_t) e] = e % 2;   // the even experts are off the card
    const std::vector<float> x = randn((size_t) rows * E), before((size_t) pairs * E, -17.f);
    int32_t* di = dev(ids);
    unsigned long long* dt = dev(tab);
    float *dx = dev(x), *dy = dev(before);
    uint32_t* tally = zeros<uint32_t>(NE);
    uint32_t* seq = nullptr;
    cudaMalloc(&seq, 2 * sizeof(*seq));
    cudaStream_t st;
    cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    struct LateCompletion {
        CpuBell* bell;
        std::atomic<uint32_t> ticket{0};
        void publish() const {
            std::atomic_ref<uint32_t>(bell->done).store(ticket.load(std::memory_order_acquire), std::memory_order_release);
        }
    } late{bell};
    auto capture = [&](int n, cudaGraph_t& graph, cudaGraphExec_t& exec, LateCompletion* completion = nullptr) {
        cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
        for (int v = 0; v < n; ++v) {
            moe_cpu_rows(dx, rows, L, x_md, bell_d, seq, st);
            moe_cpu_ring(di, rows, K, dt, L, ids_md, bell_d, seq, st);
            if (completion)
                cudaLaunchHostFunc(st, +[](void* p) { static_cast<LateCompletion*>(p)->publish(); }, completion);
            moe_cpu_merge(di, rows, K, dt, out_md, dy, tally, st, bell_d, seq);
        }
        cudaStreamEndCapture(st, &graph);
        cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    };
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    capture(visits, graph, exec);
    auto poison_payload = [&] {
        std::memset(x_m, 0xff, (size_t) kDecodeRows * E * 4);
        std::memset(ids_m, 0xff, (size_t) kDecodeRows * K * 4);
    };
    auto payload_untouched = [&] {
        const auto* bytes = reinterpret_cast<const unsigned char*>(x_m);
        return std::all_of(bytes, bytes + (size_t) kDecodeRows * E * sizeof(*x_m),
                           [](unsigned char v) { return v == 0xff; }) &&
               std::all_of(ids_m, ids_m + kDecodeRows * K, [](int32_t v) { return v == -1; });
    };
    auto reset = [&] {
        *bell = CpuBell{};
        poison_payload();
        std::memset(out_m, 0xff, (size_t) kDecodeRows * K * E * 4);
        cudaMemcpyAsync(dy, before.data(), before.size() * 4, cudaMemcpyHostToDevice, st);
        cudaMemsetAsync(tally, 0, NE * 4, st);
        cudaMemsetAsync(seq, 0, 2 * sizeof(*seq), st);
    };
    auto require_drain = [&](const char* where) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        do {
            const cudaError_t status = cudaStreamQuery(st);
            if (status == cudaSuccess) return;
            if (status != cudaErrorNotReady) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        } while (std::chrono::steady_clock::now() < deadline);
        std::printf("moe_cpu_ring + merge: abort FAIL (%s did not drain)\n", where);
        std::fflush(stdout);
        std::_Exit(1);
    };
    auto abort_bell = [&] { std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release); };
    auto wait_for_ring = [&] {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
        do {
            if (std::atomic_ref<uint32_t>(bell->ring).load(std::memory_order_acquire)) return true;
            std::this_thread::yield();
        } while (std::chrono::steady_clock::now() < deadline);
        return false;
    };
    auto untouched = [&] {
        const std::vector<float> y = host(dy, (size_t) pairs * E);
        const std::vector<uint32_t> counts = host(tally, NE);
        bool same = std::all_of(counts.begin(), counts.end(), [](uint32_t c) { return c == 0; });
        for (float v : y) same = same && v == -17.f;
        return same;
    };
    bool ok = true;
    // 1. no one serves the bell: the first visit's merge waits; the abort ends it and the visits behind it
    reset();
    cudaGraphLaunch(exec, st);
    ok &= wait_for_ring() && cudaStreamQuery(st) == cudaErrorNotReady;
    abort_bell();
    require_drain("unanswered visit");
    ok &= untouched();
    ok &= bell->ring != 0 && bell->ticket == 1 && bell->done == 0;   // the first visit's bell, never taken
    ok &= host(seq, 1)[0] == visits;
    // 2. aborted before queueing: no payload or bell; every merge leaves when it polls abort
    reset();
    abort_bell();
    cudaGraphLaunch(exec, st);
    require_drain("pre-aborted visits");
    ok &= untouched() && payload_untouched() && bell->ring == 0 && bell->rows == 0 && bell->ticket == 0 && bell->done == 0;
    ok &= host(seq, 1)[0] == visits;
    // 3. a served window, then the abort: what was taken stays, the next window takes nothing
    reset();
    BellServer sv;
    sv.bell = bell;
    sv.x_m = x_m;
    sv.ids_m = ids_m;
    sv.out = out_m;
    sv.tab = tab.data();
    sv.k = K;
    sv.replay.store(1);
    sv.start();
    cudaGraphLaunch(exec, st);
    require_drain("served visits");
    const std::vector<uint32_t> served = host(tally, NE);
    uint32_t total = 0;
    for (uint32_t c : served) total += c;
    int off = 0;
    for (int p = 0; p < pairs; ++p) off += !tab[(size_t) ids[(size_t) p]];
    ok &= total == (uint32_t) off * visits && sv.rings.load() == visits;
    abort_bell();
    const int rung = sv.rings.load();
    cudaGraphLaunch(exec, st);
    require_drain("visits queued after a served graph");
    sv.end();
    ok &= sv.rings.load() == rung && host(tally, NE) == served;
    ok &= bell->ring == 0 && bell->ticket == visits && bell->done == visits && host(seq, 1)[0] == 2 * visits;
    std::printf("%-34s %s\n", "moe_cpu_ring + merge: abort", ok ? "ok" : "FAIL");
    failures += !ok;

    cudaGraph_t single_graph, ordered_graph;
    cudaGraphExec_t single_exec, ordered_exec;
    capture(1, single_graph, single_exec);
    capture(1, ordered_graph, ordered_exec, &late);
    enum class Publication { before_launch, delayed, after_ring };
    bool late_ok = true;
    for (Publication when : {Publication::before_launch, Publication::delayed, Publication::after_ring}) {
        reset();
        cudaGraphLaunch(single_exec, st);
        const bool rang = wait_for_ring();
        const uint32_t t_a = rang ? std::atomic_ref<uint32_t>(bell->ticket).load(std::memory_order_relaxed) : 0;
        if (rang) std::atomic_ref<uint32_t>(bell->ring).store(0, std::memory_order_relaxed);
        abort_bell();
        require_drain("claimed visit A");
        late_ok &= rang && t_a == 1 && untouched() && bell->done == 0 && host(seq, 1)[0] == t_a;
        if (!rang) continue;

        poison_payload();
        late.ticket.store(t_a, std::memory_order_release);
        std::fill_n(out_m, (size_t) pairs * E, 11.f);   // A's completed rows
        if (when == Publication::before_launch) late.publish();
        // The host node in ordered_exec publishes after B's ring and before its first merge poll.
        cudaGraphLaunch(when == Publication::after_ring ? ordered_exec : single_exec, st);
        std::thread writer;
        if (when == Publication::delayed) {
            const auto publish_at = std::chrono::steady_clock::now() + std::chrono::microseconds(200);
            writer = std::thread([&] {
                std::this_thread::sleep_until(publish_at);
                late.publish();
            });
            writer.join();
        }
        require_drain("visit B after late completion");
        late_ok &= untouched() && payload_untouched() && bell->ring == 0 && bell->ticket == t_a;
        late_ok &= bell->done == t_a && host(seq, 1)[0] == t_a + 1;
    }
    std::printf("%-34s %s\n", "moe_cpu_ring + merge: late done", late_ok ? "ok" : "FAIL");
    failures += !late_ok;

    // The abort through the admission gate CpuExperts keeps: a drain in its wait while a call holds admission behind a
    // merge waiting for an unserved visit returns only after the bell's release lets the call sync and leave (a drain
    // that returned earlier would report the call in flight), the call's results are discarded, and no call enters after
    // the close; a call still in flight at the bound, one whose sync failed, or one that left a fork unjoined leaves
    // completion unconfirmed.
    auto& unconfirmed = basalt::core::gpu_left_running();
    const bool previous = unconfirmed.exchange(false);
    bool gate_ok = true;
    {
        WindowGate gate;
        reset();
        cudaStreamSynchronize(st);   // the reset is queued on st
        gate_ok &= gate.enter();
        cudaGraphLaunch(exec, st);
        gate_ok &= wait_for_ring();
        bool kept = true;
        std::thread call([&] {
            const cudaError_t synced = cudaStreamSynchronize(st);   // the merge waits until the bell is aborted
            kept = gate.leave(synced, true);
        });
        std::atomic<bool> drained{false};
        std::thread drain([&] {
            gate.close();
            gate.drain(5000);
            drained.store(true);
        });
        while (!gate.draining()) std::this_thread::yield();
        const bool waited = !drained.load();   // the call cannot leave before the release below
        abort_bell();
        drain.join();
        call.join();
        gate_ok &= waited && !kept && !gate.enter() && !unconfirmed.exchange(false);
    }
    {
        WindowGate gate;
        gate_ok &= gate.enter();
        gate.close();
        gate.drain(20);
        gate_ok &= unconfirmed.exchange(false);
        gate.leave(cudaSuccess, true);
    }
    {
        WindowGate gate;
        gate_ok &= gate.enter();
        gate.close();
        gate.leave(cudaErrorLaunchFailure, true);
        gate.drain(20);
        gate_ok &= unconfirmed.exchange(false);
    }
    {
        WindowGate gate;
        gate_ok &= gate.enter();
        gate.close();
        gate.leave(cudaSuccess, false);
        gate.drain(20);
        gate_ok &= unconfirmed.exchange(false);
    }
    unconfirmed.store(previous);
    std::printf("%-34s %s\n", "CPU abort gate: calls in flight", gate_ok ? "ok" : "FAIL");
    failures += !gate_ok;
    cudaGraphExecDestroy(ordered_exec);
    cudaGraphDestroy(ordered_graph);
    cudaGraphExecDestroy(single_exec);
    cudaGraphDestroy(single_graph);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(st);
    for (void* q : {(void*) di, (void*) dt, (void*) dx, (void*) dy, (void*) tally}) cudaFree(q);
    cudaFree(seq);
    cudaFreeHost(bell);
    cudaFreeHost(x_m);
    cudaFreeHost(ids_m);
    cudaFreeHost(out_m);
}

// Hand-off time from graphs of visits with no CPU expert work: copies plus a host callback versus the doorbell,
// and doorbell-only timings for visits with no RAM pairs or several RAM pairs.
void time_cpu_handoff() {
    const int K = 8, NE = 128, V = 48, R = 1, wide_rows = 3;
    std::vector<int32_t> ids(wide_rows * K);
    for (int p = 0; p < wide_rows * K; ++p) ids[(size_t) p] = (p % K) * 9;
    ids.back() = NE - 1;
    std::vector<unsigned long long> tab(NE, 1), all(NE, 1);
    tab[(size_t) ids[3]] = 0;
    auto wide_tab = tab;
    wide_tab[(size_t) ids.back()] = 0;   // one RAM choice per row and one more in the last row
    int32_t* di = dev(ids);
    unsigned long long *dt = dev(tab), *da = dev(all), *dw = dev(wide_tab);
    auto x = randn(E);
    x.resize((size_t) wide_rows * E);
    for (int r = 1; r < wide_rows; ++r) std::copy_n(x.data(), E, x.data() + (size_t) r * E);
    float *dx = dev(x), *dy = zeros<float>((size_t) wide_rows * K * E);
    CpuBell *bell = nullptr, *bell_d = nullptr;
    float *x_m = nullptr, *x_md = nullptr, *out_m = nullptr, *out_md = nullptr, *x_h = nullptr;
    int32_t *ids_m = nullptr, *ids_md = nullptr, *ids_h = nullptr;
    cudaHostAlloc((void**) &bell, sizeof(CpuBell), cudaHostAllocMapped);
    cudaHostAlloc((void**) &x_m, (size_t) wide_rows * E * 4, cudaHostAllocMapped);
    cudaHostAlloc((void**) &ids_m, (size_t) wide_rows * K * 4, cudaHostAllocMapped);
    cudaHostAlloc((void**) &out_m, (size_t) wide_rows * K * E * 4, cudaHostAllocMapped);
    cudaMallocHost((void**) &x_h, (size_t) E * 4);
    cudaMallocHost((void**) &ids_h, (size_t) K * 4);
    cudaHostGetDevicePointer((void**) &bell_d, bell, 0);
    cudaHostGetDevicePointer((void**) &x_md, x_m, 0);
    cudaHostGetDevicePointer((void**) &ids_md, ids_m, 0);
    cudaHostGetDevicePointer((void**) &out_md, out_m, 0);
    *bell = CpuBell{};
    std::memset(out_m, 0, (size_t) wide_rows * K * E * 4);
    cudaStream_t st, side;
    cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking);
    uint32_t* seq = nullptr;
    cudaMalloc(&seq, 2 * sizeof(*seq));
    cudaMemsetAsync(seq, 0, 2 * sizeof(*seq), side);
    cudaStreamSynchronize(side);
    cudaEvent_t ready, done;
    cudaEventCreateWithFlags(&ready, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&done, cudaEventDisableTiming);
    auto noop = [](void*) {};
    auto graph_us = [&](const std::function<void()>& visit) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
        for (int v = 0; v < V; ++v) visit();
        cudaStreamEndCapture(st, &graph);
        cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        const double us = time_us([&] { cudaGraphLaunch(exec, st); }, 40) / V;
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        return us;
    };
    const double copies = graph_us([&] {
        cudaEventRecord(ready, st);
        cudaStreamWaitEvent(side, ready, 0);
        cudaMemcpyAsync(x_h, dx, (size_t) R * E * 4, cudaMemcpyDeviceToHost, side);
        cudaMemcpyAsync(ids_h, di, (size_t) R * K * 4, cudaMemcpyDeviceToHost, side);
        cudaLaunchHostFunc(side, +noop, nullptr);
        cudaEventRecord(done, side);
        cudaStreamWaitEvent(st, done, 0);
        moe_cpu_merge(di, R, K, dt, out_md, dy, nullptr, st);
    });
    BellServer sv;
    sv.bell = bell;
    sv.x_m = x_m;
    sv.ids_m = ids_m;
    sv.out = out_m;
    sv.tab = all.data();   // no rows to make: the bell's round trip alone
    sv.k = K;
    sv.start();
    auto bell_visit = [&](const unsigned long long* t, int rows) {
        cudaEventRecord(ready, st);
        cudaStreamWaitEvent(side, ready, 0);
        moe_cpu_rows(dx, rows, 5, x_md, bell_d, seq, side);
        moe_cpu_ring(di, rows, K, t, 5, ids_md, bell_d, seq, side);
        cudaEventRecord(done, side);
        cudaStreamWaitEvent(st, done, 0);
        moe_cpu_merge(di, rows, K, t, out_md, dy, nullptr, st, bell_d, seq);
    };
    const double rung = graph_us([&] { bell_visit(dt, R); });
    const double quiet = graph_us([&] { bell_visit(da, R); });
    const double wide = graph_us([&] { bell_visit(dw, wide_rows); });
    sv.end();
    std::printf("  hand-off a visit (1 row, 1 pair off the card, no CPU work): copies + host function %.1f us, doorbell %.1f us, "
                "doorbell with no pair off the card %.1f us\n", copies, rung, quiet);
    std::printf("  hand-off a visit (3 rows, 4 pairs off the card, no CPU work): doorbell %.1f us\n", wide);
    cudaFree(seq);
    cudaEventDestroy(ready);
    cudaEventDestroy(done);
    cudaStreamDestroy(st);
    cudaStreamDestroy(side);
    for (void* q : {(void*) bell, (void*) x_m, (void*) ids_m, (void*) out_m, (void*) x_h, (void*) ids_h}) cudaFreeHost(q);
    for (void* q : {(void*) di, (void*) dt, (void*) da, (void*) dw, (void*) dx, (void*) dy}) cudaFree(q);
}

}  // namespace inkling2_kernels_parity_detail
