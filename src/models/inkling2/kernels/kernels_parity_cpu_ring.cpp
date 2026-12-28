// src/models/inkling2/kernels/kernels_parity_cpu_ring.cpp - the kernels parity test's checks of the CPU experts'
// rows: the merge into the experts' output, the ring and merge graph with a delayed host, and the reuse of the
// rows buffer between visits.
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

// The CPU experts' rows into the experts' output (moe_cpu_merge): from mapped host memory a host function filled, in a
// captured graph replayed twice; the pairs whose expert is in RAM (0 in the table) take their rows and their lookups, the
// card's pairs keep theirs. Every expert on the card, none, and every other one, for 1 to 8 rows.
void test_cpu_merge() {
    struct Fill {
        float* data = nullptr;
        size_t n = 0;
        const float* src = nullptr;
        int replay = 0;
        static void CUDART_CB run(void* p) {
            const Fill& f = *static_cast<const Fill*>(p);
            for (size_t i = 0; i < f.n; ++i) f.data[i] = f.src[i] + (float) f.replay * 0.125f;
        }
    };
    const int K = 8, NE = 128;
    bool ok = true;
    for (int rows = 1; rows <= kDecodeRows; ++rows)
        for (int mode : {0, 1, 2}) {
            const int pairs = rows * K;
            std::vector<int32_t> ids((size_t) pairs);
            for (int p = 0; p < pairs; ++p) ids[(size_t) p] = (p % K * 7 + p / K) % NE;
            std::vector<unsigned long long> tab(NE);
            for (int e = 0; e < NE; ++e) tab[(size_t) e] = mode == 0 ? 1 : mode == 1 ? 0 : e % 2;
            const std::vector<float> before((size_t) pairs * E, -17.f), src = randn((size_t) pairs * E);
            int32_t* di = dev(ids);
            unsigned long long* dt = dev(tab);
            float* dy = dev(before);
            uint32_t* tally = zeros<uint32_t>(NE);
            Fill fill;
            fill.n = (size_t) pairs * E;
            fill.src = src.data();
            float* mapped = nullptr;
            cudaHostAlloc((void**) &fill.data, fill.n * 4, cudaHostAllocMapped);
            cudaHostGetDevicePointer((void**) &mapped, fill.data, 0);
            cudaStream_t st;
            cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
            cudaGraph_t graph;
            cudaGraphExec_t exec;
            cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
            cudaLaunchHostFunc(st, Fill::run, &fill);
            moe_cpu_merge(di, rows, K, dt, mapped, dy, tally, st);
            cudaStreamEndCapture(st, &graph);
            cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
            for (int replay = 1; replay <= 2; ++replay) {
                fill.replay = replay;
                cudaGraphLaunch(exec, st);
                ok &= cudaStreamSynchronize(st) == cudaSuccess;
                const std::vector<float> y = host(dy, (size_t) pairs * E);
                const std::vector<uint32_t> counts = host(tally, NE);
                std::vector<uint32_t> want(NE, 0);
                for (int p = 0; p < pairs; ++p) {
                    const bool ram = !tab[(size_t) ids[(size_t) p]];
                    if (ram) want[(size_t) ids[(size_t) p]] += replay;
                    for (int c = 0; c < E; ++c) {
                        const size_t i = (size_t) p * E + c;
                        const float ref = ram ? src[i] + (float) replay * 0.125f : -17.f;
                        ok &= std::memcmp(&y[i], &ref, 4) == 0;
                    }
                }
                ok &= counts == want;
            }
            if (mode == 1 && rows == kDecodeRows)
                std::printf("  %.1f us a call (%d rows from mapped memory)\n",
                            time_us([&] { moe_cpu_merge(di, rows, K, dt, mapped, dy, nullptr, nullptr); }), rows);
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
            cudaStreamDestroy(st);
            cudaFreeHost(fill.data);
        }
    std::printf("%-34s %s\n", "moe_cpu_merge: graph, mapped rows", ok ? "ok" : "FAIL");
    failures += !ok;
}

// Replay a ring/merge graph with a delayed host. Only RAM visits advance the ticket and publish their choices and
// RAM rows. The merge takes the host's rows only for the matching ticket in each replay.
void test_cpu_ring() {
    const int K = 8, NE = 128, L = 37;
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
    uint32_t* seq = nullptr;
    cudaMalloc(&seq, 2 * sizeof(*seq));
    bool ok = true;
    for (int rows = 1; rows <= kDecodeRows; ++rows)
        for (int mode : {0, 1, 2, 3}) {
            const int pairs = rows * K;
            std::vector<int32_t> ids((size_t) pairs);
            for (int p = 0; p < pairs; ++p) ids[(size_t) p] = (p % K * 7 + p / K) % NE;
            std::vector<unsigned long long> tab(NE);
            for (int e = 0; e < NE; ++e) tab[(size_t) e] = mode == 0 ? 1 : mode == 1 ? 0 : mode == 2 ? e % 2 : 1;
            if (mode == 3) tab[(size_t) ids[(size_t) pairs - 5]] = 0;
            const std::vector<float> x = randn((size_t) rows * E), before((size_t) pairs * E, -17.f);
            int32_t* di = dev(ids);
            unsigned long long* dt = dev(tab);
            float *dx = dev(x), *dy = dev(before);
            uint32_t* tally = zeros<uint32_t>(NE);
            auto poison = [&] {
                std::memset(x_m, 0xff, (size_t) kDecodeRows * E * 4);
                std::memset(ids_m, 0xff, (size_t) kDecodeRows * K * 4);
                std::memset(out_m, 0xff, (size_t) kDecodeRows * K * E * 4);
            };
            *bell = CpuBell{};
            bell->done = UINT32_MAX;   // a stale completion, not a ticket of any replay below
            BellServer sv;
            sv.bell = bell;
            sv.x_m = x_m;
            sv.ids_m = ids_m;
            sv.out = out_m;
            sv.tab = tab.data();
            sv.k = K;
            sv.delay_us = 200;
            sv.start();
            cudaStream_t st;
            cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
            cudaMemsetAsync(seq, 0, 2 * sizeof(*seq), st);
            cudaGraph_t graph;
            cudaGraphExec_t exec;
            cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
            moe_cpu_rows(dx, rows, L, x_md, bell_d, seq, st);
            moe_cpu_ring(di, rows, K, dt, L, ids_md, bell_d, seq, st);
            moe_cpu_merge(di, rows, K, dt, out_md, dy, tally, st, bell_d, seq);
            cudaStreamEndCapture(st, &graph);
            cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
            std::vector<uint32_t> want(NE, 0);
            int served = 0, last_rows = 0;
            for (int replay = 1; replay <= 4; ++replay) {
                // a different input every replay: fresh activations and choices (the same experts off the card, a rotated
                // pairing), the mapped buffers and the output poisoned first, so a stale payload or a stale row shows
                std::vector<int32_t> gids((size_t) pairs);
                for (int p = 0; p < pairs; ++p) gids[(size_t) p] = (ids[(size_t) p] + 5 * (replay - 1) * (p % 3)) % NE;
                const std::vector<float> gx = randn((size_t) rows * E);
                uint32_t grows = 0;
                for (int p = 0; p < pairs; ++p)
                    if (!tab[(size_t) gids[(size_t) p]]) grows |= 1u << (p / K);
                basalt::core::device_copy(di, gids.data(), gids.size() * 4, cudaMemcpyHostToDevice);
                basalt::core::device_copy(dx, gx.data(), gx.size() * 4, cudaMemcpyHostToDevice);
                basalt::core::device_copy(dy, before.data(), before.size() * 4, cudaMemcpyHostToDevice);
                poison();
                sv.replay.store(replay);
                cudaGraphLaunch(exec, st);
                ok &= cudaStreamSynchronize(st) == cudaSuccess;
                require_ack(bell, sv, "a replay");   // published, and read and handed back by the host
                if (grows) {
                    ++served;
                    last_rows = rows;
                }
                ok &= sv.rings.load() == served;
                const std::vector<float> y = host(dy, (size_t) pairs * E);
                const std::vector<uint32_t> counts = host(tally, NE);
                for (int p = 0; p < pairs; ++p) {
                    const int e = gids[(size_t) p];
                    const bool ram = !tab[(size_t) e];
                    if (ram) ++want[(size_t) e];
                    for (int c = 0; c < E; ++c) {
                        const float ref = ram ? gx[(size_t) (p / K) * E + c] * 0.5f + (float) e + (float) replay : -17.f;
                        ok &= std::memcmp(&y[(size_t) p * E + c], &ref, 4) == 0;
                    }
                }
                ok &= counts == want;
                for (int r = 0; r < kDecodeRows; ++r)   // the payload is this replay's, every row and the choices, bit for bit
                    for (int c = 0; c < E; ++c) {
                        const float got = x_m[(size_t) r * E + c];
                        uint32_t bits;
                        std::memcpy(&bits, &got, 4);
                        ok &= r < rows ? std::memcmp(&got, &gx[(size_t) r * E + c], 4) == 0 : bits == 0xffffffffu;
                    }
                ok &= std::atomic_ref<uint32_t>(bell->rows_shape).load(std::memory_order_relaxed) ==
                      (1u | (uint32_t) L << 8 | (uint32_t) rows << 16);   // this visit's shape
                for (int p = 0; p < kDecodeRows * K; ++p) ok &= ids_m[p] == (grows && p < pairs ? gids[(size_t) p] : -1);

                // The merge without a bell takes the same completed host rows without the hand-off.
                cudaMemcpyAsync(dy, before.data(), before.size() * sizeof(float), cudaMemcpyHostToDevice, st);
                moe_cpu_merge(di, rows, K, dt, out_md, dy, nullptr, st);
                ok &= cudaStreamSynchronize(st) == cudaSuccess;
                const auto direct = host(dy, y.size());
                ok &= std::memcmp(direct.data(), y.data(), y.size() * sizeof(float)) == 0;

                if (replay == 4 && rows > 1) {
                    // Replay the same inputs one row at a time, independent of their position in the window.
                    for (int r = 0; r < rows; ++r) {
                        constexpr size_t row_values = (size_t) K * E;
                        poison();
                        cudaMemcpyAsync(dy, before.data(), row_values * sizeof(float), cudaMemcpyHostToDevice, st);
                        moe_cpu_rows(dx + (size_t) r * E, 1, L, x_md, bell_d, seq, st);
                        moe_cpu_ring(di + r * K, 1, K, dt, L, ids_md, bell_d, seq, st);
                        moe_cpu_merge(di + r * K, 1, K, dt, out_md, dy, nullptr, st, bell_d, seq);
                        ok &= cudaStreamSynchronize(st) == cudaSuccess;
                        require_ack(bell, sv, "a one-row visit");   // before the next row's poison
                        const auto single = host(dy, row_values);
                        ok &= std::memcmp(single.data(), y.data() + (size_t) r * row_values, row_values * sizeof(float)) == 0;
                        if (grows >> r & 1) {
                            ++served;
                            last_rows = 1;
                        }
                    }
                }
            }
            if (rows == 1 && mode == 0)
                std::printf("  moe_cpu_rows %.1f us a call (1 row, the host acknowledging each)\n",
                            time_us([&] { moe_cpu_rows(dx, 1, L, x_md, bell_d, seq, nullptr); }));
            require_ack(bell, sv, "the timing calls");
            sv.end();
            const uint32_t expected = (uint32_t) served;
            ok &= bell->ring == 0 && bell->ticket == expected && bell->abort == 0;
            ok &= bell->done == (served ? expected : UINT32_MAX) && host(seq, 1)[0] == expected;
            ok &= sv.rings.load() == served && sv.reread.load() == 0;   // every ring found its rows already read
            if (served) ok &= sv.layer == L && sv.rows == last_rows;
            if (rows == 1 && mode != 2) {
                std::printf("  moe_cpu_ring %.1f us a call (1 row, %s)\n",
                            time_us([&] { moe_cpu_ring(di, 1, K, dt, L, ids_md, bell_d, seq, nullptr); }),
                            mode == 0 ? "every expert on the card: no bell" : mode == 1 ? "every pair off the card" : "one pair off the card");
                bell->ring = 0;
            }
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
            cudaStreamDestroy(st);
            for (void* q : {(void*) di, (void*) dt, (void*) dx, (void*) dy, (void*) tally}) cudaFree(q);
        }
    std::printf("%-34s %s\n", "moe_cpu_ring + merge: doorbell", ok ? "ok" : "FAIL");
    failures += !ok;
    cudaFree(seq);
    cudaFreeHost(bell);
    cudaFreeHost(x_m);
    cudaFreeHost(ids_m);
    cudaFreeHost(out_m);
}

// The rows buffer's hand-back: a slow early consumer (each publication read 300 us after it is seen), visits of the same
// layer and width in a row, the first with every expert on the card (published, no ring, a merge that does not wait),
// the second with pairs off the card, distinct rows each visit and replay. Every publication the host read must be
// exactly the rows its visit sent (none overwritten while read), the ring's visit must use its own rows without a second
// read, and an abort between a publication and its ring raises no ring and takes nothing.
void test_cpu_rows_reuse() {
    const int K = 8, NE = 128, L = 11, rows = 2, pairs = rows * K;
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
    std::vector<unsigned long long> tab(NE);
    for (int e = 0; e < NE; ++e) tab[(size_t) e] = e % 2;   // the even experts are off the card
    std::vector<int32_t> ids_a((size_t) pairs), ids_b((size_t) pairs);
    for (int p = 0; p < pairs; ++p) {
        ids_a[(size_t) p] = 2 * ((p * 5) % 64) + 1;   // all on the card
        ids_b[(size_t) p] = (p % K * 7 + p / K) % NE;
    }
    int32_t *da = dev(ids_a), *db = dev(ids_b);
    unsigned long long* dt = dev(tab);
    float *xa = dev(randn((size_t) rows * E)), *xb = dev(randn((size_t) rows * E));
    const std::vector<float> before((size_t) pairs * E, -17.f);
    float *ya = dev(before), *yb = dev(before);
    uint32_t* seq = nullptr;
    cudaMalloc(&seq, 2 * sizeof(*seq));
    cudaStream_t st;
    cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    *bell = CpuBell{};
    cudaMemsetAsync(seq, 0, 2 * sizeof(*seq), st);
    BellServer sv;
    sv.bell = bell;
    sv.x_m = x_m;
    sv.ids_m = ids_m;
    sv.out = out_m;
    sv.tab = tab.data();
    sv.k = K;
    sv.early_us = 300;
    sv.start();
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
    moe_cpu_rows(xa, rows, L, x_md, bell_d, seq, st);
    moe_cpu_ring(da, rows, K, dt, L, ids_md, bell_d, seq, st);
    moe_cpu_merge(da, rows, K, dt, out_md, ya, nullptr, st, bell_d, seq);
    moe_cpu_rows(xb, rows, L, x_md, bell_d, seq, st);
    moe_cpu_ring(db, rows, K, dt, L, ids_md, bell_d, seq, st);
    moe_cpu_merge(db, rows, K, dt, out_md, yb, nullptr, st, bell_d, seq);
    cudaStreamEndCapture(st, &graph);
    cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    bool ok = true;
    std::vector<std::vector<float>> sent;   // by publication number - 1
    for (int replay = 1; replay <= 6; ++replay) {
        const std::vector<float> ga = randn((size_t) rows * E), gb = randn((size_t) rows * E);
        basalt::core::device_copy(xa, ga.data(), ga.size() * 4, cudaMemcpyHostToDevice);
        basalt::core::device_copy(xb, gb.data(), gb.size() * 4, cudaMemcpyHostToDevice);
        basalt::core::device_copy(yb, before.data(), before.size() * 4, cudaMemcpyHostToDevice);
        sent.push_back(ga);
        sent.push_back(gb);
        sv.replay.store(replay);
        cudaGraphLaunch(exec, st);
        ok &= cudaStreamSynchronize(st) == cudaSuccess;
        const std::vector<float> y = host(yb, (size_t) pairs * E);
        for (int p = 0; p < pairs; ++p) {
            const int e = ids_b[(size_t) p];
            for (int c = 0; c < E; ++c) {
                const float ref = !tab[(size_t) e] ? gb[(size_t) (p / K) * E + c] * 0.5f + (float) e + (float) replay : -17.f;
                ok &= std::memcmp(&y[(size_t) p * E + c], &ref, 4) == 0;
            }
        }
    }
    // the host reads the second visit's rows only once, when published: the ring finds them read
    ok &= sv.rings.load() == 6 && sv.reread.load() == 0;
    {
        std::lock_guard<std::mutex> lk(sv.mu);
        ok &= sv.copies.size() == sent.size();   // every publication read, none skipped
        for (const auto& [n, got] : sv.copies)
            ok &= n >= 1 && n <= sent.size() && std::memcmp(got.data(), sent[n - 1].data(), got.size() * 4) == 0;
        ok &= sv.copies.count((uint32_t) sent.size()) == 1;   // the last publication, a ringing visit's, was read
    }
    // an abort between the second visit's publication and its ring: no ring, nothing taken
    {
        struct Abort {
            CpuBell* bell;
            static void fire(void* p) {
                std::atomic_ref<uint32_t>(static_cast<Abort*>(p)->bell->abort).store(1, std::memory_order_release);
            }
        } ab{bell};
        basalt::core::device_copy(yb, before.data(), before.size() * 4, cudaMemcpyHostToDevice);
        const int rung = sv.rings.load();
        const uint32_t ticket = bell->ticket;
        moe_cpu_rows(xb, rows, L, x_md, bell_d, seq, st);
        cudaLaunchHostFunc(st, &Abort::fire, &ab);
        moe_cpu_ring(db, rows, K, dt, L, ids_md, bell_d, seq, st);
        moe_cpu_merge(db, rows, K, dt, out_md, yb, nullptr, st, bell_d, seq);
        ok &= cudaStreamSynchronize(st) == cudaSuccess;
        const std::vector<float> y = host(yb, (size_t) pairs * E);
        ok &= std::all_of(y.begin(), y.end(), [](float v) { return v == -17.f; });
        ok &= sv.rings.load() == rung && bell->ring == 0 && bell->ticket == ticket && bell->rows == (uint32_t) sent.size() + 1;
    }
    sv.end();
    // nobody acknowledges: the second publication waits for the first's acknowledgement until an abort from outside the
    // stream ends the wait; it then copies and publishes nothing
    {
        *bell = CpuBell{};
        cudaMemsetAsync(seq, 0, 2 * sizeof(*seq), st);
        const std::vector<float> g1 = randn((size_t) rows * E);
        basalt::core::device_copy(xa, g1.data(), g1.size() * 4, cudaMemcpyHostToDevice);
        moe_cpu_rows(xa, rows, L, x_md, bell_d, seq, st);
        moe_cpu_rows(xb, rows, L, x_md, bell_d, seq, st);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        ok &= cudaStreamQuery(st) == cudaErrorNotReady;   // the second is waiting
        std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        cudaError_t q = cudaErrorNotReady;
        while ((q = cudaStreamQuery(st)) == cudaErrorNotReady && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (q != cudaSuccess) {   // the device may still write the shared buffers: neither read nor freed
            std::printf("moe_cpu_rows: buffer hand-back FAIL (an aborted wait did not drain)\n");
            std::fflush(stdout);
            std::_Exit(1);
        }
        ok &= bell->rows == 1 && bell->rows_ack == 0;
        ok &= std::memcmp(x_m, g1.data(), g1.size() * 4) == 0;   // the first visit's rows, not overwritten
    }
    std::printf("%-34s %s\n", "moe_cpu_rows: buffer hand-back", ok ? "ok" : "FAIL");
    failures += !ok;
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(st);
    cudaFree(seq);
    for (void* q : {(void*) da, (void*) db, (void*) dt, (void*) xa, (void*) xb, (void*) ya, (void*) yb}) cudaFree(q);
    for (void* q : {(void*) bell, (void*) x_m, (void*) ids_m, (void*) out_m}) cudaFreeHost(q);
}

}  // namespace inkling2_kernels_parity_detail
