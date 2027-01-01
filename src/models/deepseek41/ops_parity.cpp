// src/models/deepseek41/ops_parity.cpp - the layer loop's copy kernels across the bus: copy_rows (the routed experts'
// rows to mapped host memory and back) and copy_words (their ids), against the source bytes, with nothing written past
// the end, at the decode geometry (5120-wide rows, windows of 1 to 8 rows, 6 ids per row) and short counts. Prints
// microbench lines.
#include "models/deepseek41/kernels/test_util.hpp"
#include "models/deepseek41/ops.hpp"
#include "basalt/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::models::deepseek41;
using dstest::check;
using dstest::Dev;

namespace {

constexpr int kN = 5120, kMaxT = 8, kMaxWords = 64;

template <class T>
T* mapped(size_t n, T** dev) {
    T* h = nullptr;
    check(cudaHostAlloc((void**) &h, n * sizeof(T), cudaHostAllocPortable | cudaHostAllocMapped), "cudaHostAlloc");
    check(cudaHostGetDevicePointer((void**) dev, h, 0), "cudaHostGetDevicePointer");
    return h;
}

}  // namespace

int main() {
    dstest::Verdict v;
    cudaStream_t st;
    check(cudaStreamCreate(&st), "stream");
    float* dxh = nullptr;
    float* xh = mapped<float>((size_t) kMaxT * kN, &dxh);
    int32_t* dwh = nullptr;
    int32_t* wh = mapped<int32_t>(kMaxWords, &dwh);

    for (int T : {1, 2, 3, 5, 8}) {
        const std::vector<float> x = dstest::randn((size_t) T * kN, 7 + T);
        Dev<float> dx(x), back((size_t) kMaxT * kN);
        std::fill(xh, xh + (size_t) kMaxT * kN, -1.f);
        copy_rows(dx.p, dxh, T * kN, st);
        check(cudaStreamSynchronize(st), "sync");
        const bool same = std::memcmp(xh, x.data(), x.size() * sizeof(float)) == 0;
        const bool tail = std::all_of(xh + (size_t) T * kN, xh + (size_t) kMaxT * kN, [](float f) { return f == -1.f; });
        check(cudaMemsetAsync(back.p, 0, back.n * sizeof(float), st), "memset");
        copy_rows(dxh, back.p, T * kN, st);
        const std::vector<float> b = back.down();
        const bool same_back = std::memcmp(b.data(), x.data(), x.size() * sizeof(float)) == 0;
        std::printf("copy_rows T=%d: to host %s, past the end %s, back %s\n", T, same ? "same" : "DIFFER",
                    tail ? "untouched" : "WRITTEN", same_back ? "same" : "DIFFER");
        v.expect(same && tail && same_back, "copy_rows moves the rows' bytes and nothing else");
    }

    // stage_rows_q8_1: single-pass host staging + Q8_1 quantization, bitwise identical to copy_rows + quantize_q8_1_rows
    // across all decode window widths (1..8) and independent of window width / token position.
    {
        const size_t q8_row_bytes = (size_t) (kN / 32) * 36;
        const std::vector<float> x_all = dstest::randn((size_t) kMaxT * kN, 17);
        Dev<float> dx_all(x_all);
        Dev<uint8_t> q8_ref_all((size_t) kMaxT * q8_row_bytes);
        basalt::kernels::quantize_q8_1_rows(dx_all.p, kMaxT, kN, q8_ref_all.p, st);
        check(cudaStreamSynchronize(st), "q8 ref sync");
        const std::vector<uint8_t> q8_ref = q8_ref_all.down();

        Dev<uint8_t> q8_got((size_t) kMaxT * q8_row_bytes);
        for (int T : {1, 2, 3, 4, 5, 6, 7, 8}) {
            std::fill(xh, xh + (size_t) kMaxT * kN, -1.f);
            check(cudaMemsetAsync(q8_got.p, 0x5a, q8_got.n, st), "q8 poison");
            stage_rows_q8_1(dx_all.p, dxh, q8_got.p, T, kN, st);
            check(cudaStreamSynchronize(st), "stage_rows_q8_1 sync");
            const bool host_same = std::memcmp(xh, x_all.data(), (size_t) T * kN * sizeof(float)) == 0;
            const bool host_tail =
                std::all_of(xh + (size_t) T * kN, xh + (size_t) kMaxT * kN, [](float f) { return f == -1.f; });
            const std::vector<uint8_t> qb = q8_got.down();
            const size_t nbytes = (size_t) T * q8_row_bytes;
            const bool q8_same = std::memcmp(qb.data(), q8_ref.data(), nbytes) == 0;
            const bool q8_tail = std::all_of(qb.begin() + (ptrdiff_t) nbytes, qb.end(),
                                             [](uint8_t b) { return b == 0x5a; });
            std::printf("stage_rows_q8_1 T=%d: host %s, q8_1 %s, tail %s\n", T, host_same ? "bitwise" : "DIFFER",
                        q8_same ? "bitwise" : "DIFFER", (host_tail && q8_tail) ? "untouched" : "WRITTEN");
            v.expect(host_same && host_tail && q8_same && q8_tail,
                     "stage_rows_q8_1 matches copy_rows + quantize_q8_1_rows bitwise");
        }
        // position independence: row 5 alone matches row 5 of T=8 bitwise
        std::fill(xh, xh + (size_t) kN, -1.f);
        check(cudaMemsetAsync(q8_got.p, 0x5a, q8_row_bytes, st), "q8 poison pos");
        stage_rows_q8_1(dx_all.p + (size_t) 5 * kN, dxh, q8_got.p, 1, kN, st);
        check(cudaStreamSynchronize(st), "stage_rows_q8_1 pos sync");
        const std::vector<uint8_t> qp = q8_got.down();
        const bool pos_ok = std::memcmp(xh, x_all.data() + (size_t) 5 * kN, (size_t) kN * sizeof(float)) == 0 &&
                            std::memcmp(qp.data(), q8_ref.data() + (size_t) 5 * q8_row_bytes, q8_row_bytes) == 0;
        std::printf("stage_rows_q8_1 position independence: %s\n", pos_ok ? "bitwise" : "DIFFER");
        v.expect(pos_ok, "stage_rows_q8_1 independent of token position");
    }

    // D2H staging via cudaMemcpyAsync (used on STQ packs): bitwise identical to source across decode widths,
    // position-independent, and identical when replayed from a captured CUDA graph on a forked non-blocking stream.
    {
        const std::vector<float> x_all = dstest::randn((size_t) kMaxT * kN, 23);
        Dev<float> dx_all(x_all);
        cudaStream_t row_st = nullptr;
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        check(cudaStreamCreateWithFlags(&row_st, cudaStreamNonBlocking), "row_st");
        check(cudaEventCreateWithFlags(&ev0, cudaEventDisableTiming), "ev0");
        check(cudaEventCreateWithFlags(&ev1, cudaEventDisableTiming), "ev1");
        for (int T : {1, 2, 3, 4, 5, 6, 7, 8}) {
            const size_t bytes = (size_t) T * kN * sizeof(float);
            std::fill(xh, xh + (size_t) kMaxT * kN, -1.f);
            check(cudaEventRecord(ev0, st), "ev0 rec");
            check(cudaStreamWaitEvent(row_st, ev0, 0), "row wait");
            check(cudaMemcpyAsync(xh, dx_all.p, bytes, cudaMemcpyDeviceToHost, row_st), "stage d2h");
            check(cudaEventRecord(ev1, row_st), "ev1 rec");
            check(cudaStreamWaitEvent(st, ev1, 0), "st wait");
            check(cudaStreamSynchronize(st), "stage d2h sync");
            const bool same = std::memcmp(xh, x_all.data(), bytes) == 0;
            const bool tail = std::all_of(xh + (size_t) T * kN, xh + (size_t) kMaxT * kN, [](float f) { return f == -1.f; });

            std::fill(xh, xh + (size_t) kMaxT * kN, -2.f);
            cudaGraph_t g = nullptr;
            cudaGraphExec_t exec = nullptr;
            check(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed), "d2h cap begin");
            check(cudaEventRecord(ev0, st), "cap ev0");
            check(cudaStreamWaitEvent(row_st, ev0, 0), "cap row wait");
            check(cudaMemcpyAsync(xh, dx_all.p, bytes, cudaMemcpyDeviceToHost, row_st), "cap d2h");
            check(cudaEventRecord(ev1, row_st), "cap ev1");
            check(cudaStreamWaitEvent(st, ev1, 0), "cap st wait");
            check(cudaStreamEndCapture(st, &g), "d2h cap end");
            check(cudaGraphInstantiateWithFlags(&exec, g, 0), "d2h graph inst");
            cudaGraphDestroy(g);
            check(cudaGraphLaunch(exec, st), "d2h graph launch");
            check(cudaStreamSynchronize(st), "d2h graph sync");
            cudaGraphExecDestroy(exec);
            const bool g_same = std::memcmp(xh, x_all.data(), bytes) == 0;
            const bool g_tail =
                std::all_of(xh + (size_t) T * kN, xh + (size_t) kMaxT * kN, [](float f) { return f == -2.f; });
            std::printf("stage_rows_d2h T=%d: eager %s, graph %s, tail %s\n", T, same ? "bitwise" : "DIFFER",
                        g_same ? "bitwise" : "DIFFER", (tail && g_tail) ? "untouched" : "WRITTEN");
            v.expect(same && tail && g_same && g_tail, "stage_rows_d2h matches source bitwise (eager and graph)");
        }
        std::fill(xh, xh + (size_t) kN, -1.f);
        check(cudaMemcpyAsync(xh, dx_all.p + (size_t) 5 * kN, (size_t) kN * sizeof(float), cudaMemcpyDeviceToHost, row_st),
              "stage d2h pos");
        check(cudaStreamSynchronize(row_st), "stage d2h pos sync");
        const bool pos_ok = std::memcmp(xh, x_all.data() + (size_t) 5 * kN, (size_t) kN * sizeof(float)) == 0;
        std::printf("stage_rows_d2h position independence: %s\n", pos_ok ? "bitwise" : "DIFFER");
        v.expect(pos_ok, "stage_rows_d2h independent of token position");
        const std::vector<float> x_alt = dstest::randn((size_t) kMaxT * kN, 41);
        Dev<float> dx_alt(x_alt), dx_dyn((size_t) kMaxT * kN);
        std::fill(xh, xh + (size_t) kMaxT * kN, -3.f);
        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        const size_t full_bytes = (size_t) kMaxT * kN * sizeof(float);
        check(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed), "d2h order begin");
        check(cudaMemcpyAsync(dx_dyn.p, dx_alt.p, full_bytes, cudaMemcpyDeviceToDevice, st), "d2h order write");
        check(cudaEventRecord(ev0, st), "d2h order ev0");
        check(cudaStreamWaitEvent(row_st, ev0, 0), "d2h order wait");
        check(cudaMemcpyAsync(xh, dx_dyn.p, full_bytes, cudaMemcpyDeviceToHost, row_st), "d2h order read");
        check(cudaEventRecord(ev1, row_st), "d2h order ev1");
        check(cudaStreamWaitEvent(st, ev1, 0), "d2h order join");
        check(cudaStreamEndCapture(st, &g), "d2h order end");
        check(cudaGraphInstantiateWithFlags(&exec, g, 0), "d2h order inst");
        cudaGraphDestroy(g);
        check(cudaMemsetAsync(dx_dyn.p, 0, full_bytes, st), "d2h order clear");
        check(cudaGraphLaunch(exec, st), "d2h order launch");
        check(cudaStreamSynchronize(st), "d2h order sync");
        cudaGraphExecDestroy(exec);
        const bool order_ok = std::memcmp(xh, x_alt.data(), full_bytes) == 0;
        std::printf("stage_rows_d2h graph fork-join order: %s\n", order_ok ? "bitwise" : "DIFFER");
        v.expect(order_ok, "stage_rows_d2h graph fork-join orders D2H after producer write");
        cudaEventDestroy(ev1);
        cudaEventDestroy(ev0);
        cudaStreamDestroy(row_st);
    }

    std::mt19937 g(11);
    for (int n : {1, 3, 5, 6, 18, 30, 48}) {
        std::vector<int32_t> w((size_t) n);
        for (int32_t& e : w) e = (int32_t) (g() & 0x7fffffff);
        Dev<int32_t> dw(w), back(kMaxWords);
        std::fill(wh, wh + kMaxWords, -1);
        copy_words(dw.p, dwh, n, st);
        check(cudaStreamSynchronize(st), "sync");
        const bool same = std::memcmp(wh, w.data(), w.size() * sizeof(int32_t)) == 0;
        const bool tail = std::all_of(wh + n, wh + kMaxWords, [](int32_t e) { return e == -1; });
        check(cudaMemsetAsync(back.p, 0, back.n * sizeof(int32_t), st), "memset");
        copy_words(dwh, back.p, n, st);
        const std::vector<int32_t> b = back.down();
        const bool same_back = std::memcmp(b.data(), w.data(), w.size() * sizeof(int32_t)) == 0 &&
                               std::all_of(b.begin() + n, b.end(), [](int32_t e) { return e == 0; });
        std::printf("copy_words %3d: to host %s, past the end %s, back %s\n", n, same ? "same" : "DIFFER",
                    tail ? "untouched" : "WRITTEN", same_back ? "same" : "DIFFER");
        v.expect(same && tail && same_back, "copy_words moves the words and nothing else");
    }

    for (int N : {2304, kN}) {
        for (int T : {1, 2, 3, 6, 8, 16, 124, 512}) {
            const std::vector<float> x = dstest::randn((size_t) T * N, 31 + T + N);
            Dev<float> dx(x), dst((size_t) (T + 1) * 4 * N);
            check(cudaMemsetAsync(dst.p, 0, dst.n * sizeof(float), st), "memset");
            broadcast_streams(dx.p, dst.p, T, N, st);
            check(cudaStreamSynchronize(st), "sync");
            const std::vector<float> got = dst.down();
            bool same = true;
            for (int t = 0; t < T && same; ++t)
                for (int s = 0; s < 4 && same; ++s)
                    same = std::memcmp(got.data() + ((size_t) t * 4 + s) * N, x.data() + (size_t) t * N,
                                       (size_t) N * sizeof(float)) == 0;
            const bool tail = std::all_of(got.begin() + (ptrdiff_t) ((size_t) T * 4 * N), got.end(),
                                          [](float f) { return f == 0.f; });
            std::printf("broadcast_streams N=%d T=%2d: %s, past the end %s\n", N, T, same ? "same" : "DIFFER",
                        tail ? "untouched" : "WRITTEN");
            v.expect(same && tail, "broadcast_streams replicates each row into four streams and nothing else");
        }
    }

    // put_words across all three size tiers (<= 256, <= 1024, > 1024) and multi-chunk wide upload.
    for (int nw : {1, 32, 134, 256, 257, 600, 1024, 1025, 2000, 3500}) {
        std::vector<int32_t> src((size_t) nw);
        for (int32_t& e : src) e = (int32_t) (g() & 0x7fffffff);
        const int cap = nw + 64;
        Dev<int32_t> dst((size_t) cap);
        std::vector<int32_t> init((size_t) cap, -7);
        check(cudaMemcpyAsync(dst.p, init.data(), (size_t) cap * sizeof(int32_t), cudaMemcpyHostToDevice, st), "init");
        put_words(src.data(), dst.p, nw, st);
        check(cudaStreamSynchronize(st), "sync");
        const std::vector<int32_t> got = dst.down();
        const bool same = std::memcmp(got.data(), src.data(), (size_t) nw * sizeof(int32_t)) == 0;
        const bool tail = std::all_of(got.begin() + nw, got.end(), [](int32_t e) { return e == -7; });
        std::printf("put_words %4d: %s, past the end %s\n", nw, same ? "same" : "DIFFER",
                    tail ? "untouched" : "WRITTEN");
        v.expect(same && tail, "put_words lands all words and nothing past the end");
    }

    // argmax_rows across solo and multi-batch row counts against sequential argmax_index and fp64 CPU reference,
    // including lowest-index tie-breaking and repeated calls reusing the workspace.
    {
        constexpr int kV = 129280;
        Dev<uint8_t> am_ws(argmax_workspace_bytes());
        check(cudaMemsetAsync(am_ws.p, 0, am_ws.n, st), "zero am_ws");
        for (int R : {1, 2, 6, 8, 12}) {
            std::vector<float> logits = dstest::randn((size_t) R * kV, 73 + R);
            // Plant explicit ties (lowest index must win) and an all-neg-inf row (index 0).
            if (R >= 2) {
                logits[1234] = 99.5f;
                logits[kV - 17] = 99.5f;
                logits[(size_t) kV + 50000] = 42.0f;
                logits[(size_t) kV + 50001] = 42.0f;
            }
            if (R >= 6) {
                for (int j = 0; j < kV; ++j) logits[(size_t) 5 * kV + j] = -INFINITY;
            }
            std::vector<int32_t> cpu_ref((size_t) R, 0);
            for (int r = 0; r < R; ++r) {
                double bv = -INFINITY;
                int bi = 0;
                bool any = false;
                for (int j = 0; j < kV; ++j) {
                    const double val = (double) logits[(size_t) r * kV + j];
                    if (val > bv) {
                        bv = val;
                        bi = j;
                        any = true;
                    }
                }
                cpu_ref[(size_t) r] = any ? bi : 0;
            }
            Dev<float> dl(logits);
            Dev<int32_t> out_seq((size_t) R), out_bat((size_t) R);
            for (int r = 0; r < R; ++r) argmax_index(dl.p + (size_t) r * kV, kV, out_seq.p + r, am_ws.p, st);
            // Run twice to exercise workspace done-counter wrap-around across calls.
            argmax_rows(dl.p, R, kV, out_bat.p, am_ws.p, st);
            argmax_rows(dl.p, R, kV, out_bat.p, am_ws.p, st);
            check(cudaStreamSynchronize(st), "argmax sync");
            const std::vector<int32_t> seq = out_seq.down(), bat = out_bat.down();
            const bool ok_seq = (bat == seq), ok_cpu = (bat == cpu_ref);
            std::printf("argmax_rows R=%2d V=%d: vs seq %s, vs cpu %s\n", R, kV, ok_seq ? "exact" : "DIFFER",
                        ok_cpu ? "exact" : "DIFFER");
            v.expect(ok_seq && ok_cpu, "argmax_rows matches argmax_index and CPU reference exactly");
        }
        Dev<float> dl_b((size_t) 8 * kV);
        Dev<int32_t> out_b(8);
        for (int R : {6, 8}) {
            char name[64];
            std::snprintf(name, sizeof name, "argmax_rows R=%d V=%d", R, kV);
            dstest::bench_line(name, dstest::bench_stream_us([&](void* s) { argmax_rows(dl_b.p, R, kV, out_b.p, am_ws.p, s); }),
                               (double) R * kV * 4);
        }
    }

    Dev<int32_t> pw_dst(3072);
    std::vector<int32_t> pw_src(3072, 1);
    for (int nw : {134, 600, 1932}) {
        char name[64];
        std::snprintf(name, sizeof name, "put_words %d words", nw);
        dstest::bench_line(name, dstest::bench_stream_us([&](void* s) { put_words(pw_src.data(), pw_dst.p, nw, s); }),
                           (double) nw * 4);
    }

    Dev<float> dx((size_t) kMaxT * kN);
    Dev<uint8_t> dq8((size_t) kMaxT * (kN / 32) * 36);
    for (int T : {1, 4, 6, 8}) {
        const double bytes = (double) T * kN * 4.0;
        char name[64];
        std::snprintf(name, sizeof name, "copy_rows T=%d to host", T);
        dstest::bench_line(name, dstest::bench_stream_us([&](void* s) { copy_rows(dx.p, dxh, T * kN, s); }), bytes);
        std::snprintf(name, sizeof name, "stage_rows_d2h T=%d to host", T);
        dstest::bench_line(name, dstest::bench_stream_us([&](void* s) {
                               cudaMemcpyAsync(xh, dx.p, (size_t) T * kN * sizeof(float), cudaMemcpyDeviceToHost,
                                               (cudaStream_t) s);
                           }),
                           bytes);
    }
    for (int T : {1, 4, 6, 8}) {
        const double bytes = (double) T * kN * 8.0 + (double) T * (kN / 32) * 36.0;
        char name[64];
        std::snprintf(name, sizeof name, "stage_rows unfused T=%d", T);
        dstest::bench_line(name, dstest::bench_stream_us([&](void* s) {
                               copy_rows(dx.p, dxh, T * kN, s);
                               basalt::kernels::quantize_q8_1_rows(dx.p, T, kN, dq8.p, s);
                           }),
                           bytes);
        std::snprintf(name, sizeof name, "stage_rows_q8_1 T=%d", T);
        dstest::bench_line(name, dstest::bench_stream_us([&](void* s) {
                               stage_rows_q8_1(dx.p, dxh, dq8.p, T, kN, s);
                           }),
                           bytes);
    }
    Dev<int32_t> dw(kMaxWords);
    dstest::bench_line("copy_words 18 to host", dstest::bench_stream_us([&](void* s) { copy_words(dw.p, dwh, 18, s); }),
                       18.0 * 4);
    Dev<float> bdst((size_t) 16 * 4 * kN);
    for (int N : {2304, kN}) {
        for (int T : {1, 6, 8}) {
            char name[64];
            std::snprintf(name, sizeof name, "broadcast_streams N=%d T=%d", N, T);
            dstest::bench_line(name, dstest::bench_stream_us([&](void* s) { broadcast_streams(dx.p, bdst.p, T, N, s); }),
                               5.0 * (double) T * N * 4);
        }
    }
    cudaFreeHost(xh);
    cudaFreeHost(wh);
    cudaStreamDestroy(st);
    std::printf(v.failures ? "FAILED\n" : "PASS\n");
    return v.failures ? 1 : 0;
}
