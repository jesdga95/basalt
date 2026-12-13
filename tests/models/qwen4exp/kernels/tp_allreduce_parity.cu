// tests/models/qwen4exp/kernels/tp_allreduce_parity.cu - tensor mode's two-card all-reduces against the CPU.
//
//     build/tp_allreduce_parity [--bench]
//
// Over every link the pair has (host memory always, P2P when CUDA reports peer access both ways):
// - tp_allreduce_f32 (decode): rows of 2,048 at T 1, 2, 3, 9, 16, 17, 64 and past the inbox (pieces).  Each rank's
//   output must equal rank 0's partial plus rank 1's in float (one rounding) bit for bit, on both ranks.
// - the sliced prompt all-reduce (tp_sliced_*): 300 to 9,000 rows of 2,048, with and without a per-slice producer.
//   Each rank's BF16 rows must equal the BF16 rounding of that float sum bit for bit, on both ranks, at every row
//   count and slice count (so a row's bits do not depend on the call's rows or its place in them).
// - stress: 2,000 back-to-back all-reduces of mixed sizes with random spin delays on either rank before each one,
//   decode and prompt calls interleaved.
// - abort and reset: the host raises the abort word while rank 0 waits alone in a decode all-reduce, and while its
//   host thread waits alone in a sliced one; a decode all-reduce rank 1 never joins times out on its own.  Each time
//   the pair reports the failure, tp_sync_recover resets it, and 100 all-reduces of mixed sizes are correct after.
// The two links must give the same bits (both are checked against the same reference).
//
// --bench: per link, µs per decode all-reduce at T 1 and 9 (graph replays) and GB/s of the sliced all-reduce at 8,192
// rows (each rank's bytes on the link).
#include "basalt/models/qwen4exp/kernels/tp_allreduce.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace basalt::kernels;

namespace {

constexpr int N = 2048;

#define CK(x)                                                                                    \
    do {                                                                                         \
        const cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) {                                                                 \
            std::printf("CUDA %s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

uint16_t bf16_rn(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40u);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// partials with a wide spread of magnitudes and signs, so the sums exercise rounding (and some cancel exactly)
std::vector<float> partial(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> ex(-12, 6);
    std::vector<float> v(n);
    for (auto& x : v) x = std::ldexp(nd(rng), ex(rng));
    return v;
}

__global__ void spin_kernel(long long cycles) {
    const long long t0 = clock64();
    while (clock64() - t0 < cycles) {
    }
}

struct Pair {
    TpSync dec[2];
    TpSync pf[2];
    TpLink link;
    cudaStream_t s[2] = {nullptr, nullptr};
    int max_rows = 9000;
    bool open(TpLink l, std::string& err) {
        link = l;
        if (!tp_sync_alloc(dec, 0, 1, 64 * N, 0, l, err)) return false;
        if (!tp_sync_alloc(pf, 0, 1, 1 << 20, (int64_t) max_rows * N, l, err)) return false;
        for (int r = 0; r < 2; ++r) {
            CK(cudaSetDevice(r));
            CK(cudaStreamCreateWithFlags(&s[r], cudaStreamNonBlocking));
        }
        return true;
    }
    void close() {
        tp_sync_free(dec);
        tp_sync_free(pf);
        for (int r = 0; r < 2; ++r) {
            CK(cudaSetDevice(r));
            CK(cudaStreamDestroy(s[r]));
        }
    }
};

struct Dev {
    float* in = nullptr;
    float* out = nullptr;
    uint16_t* out16 = nullptr;
    size_t cap = 0;
    void ensure(int r, size_t n) {
        if (n <= cap) return;
        CK(cudaSetDevice(r));
        if (in) CK(cudaFree(in));
        if (out) CK(cudaFree(out));
        if (out16) CK(cudaFree(out16));
        CK(cudaMalloc(&in, n * 4));
        CK(cudaMalloc(&out, n * 4));
        CK(cudaMalloc(&out16, n * 2));
        cap = n;
    }
    void release(int r) {
        CK(cudaSetDevice(r));
        if (in) CK(cudaFree(in));
        if (out) CK(cudaFree(out));
        if (out16) CK(cudaFree(out16));
        *this = Dev{};
    }
};

int fails = 0;

void fail(const char* what, const char* link, long long a, long long b) {
    if (++fails <= 20) std::printf("  FAIL %s (%s) %lld %lld\n", what, link, a, b);
}

// both ranks' threads run `body(r)`; the decode kernels spin on the other rank, the sliced calls rendezvous on the host
template <typename F>
void both(F&& body) {
    std::thread t1([&] { CK(cudaSetDevice(1)); body(1); });
    CK(cudaSetDevice(0));
    body(0);
    t1.join();
}

void check_f32(Pair& p, Dev d[2], int rows, uint32_t seed, long long delay0 = 0, long long delay1 = 0) {
    const size_t n = (size_t) rows * N;
    std::vector<float> h[2] = {partial(n, seed), partial(n, seed + 1)};
    for (int r = 0; r < 2; ++r) {
        d[r].ensure(r, n);
        CK(cudaSetDevice(r));
        CK(cudaMemcpy(d[r].in, h[r].data(), n * 4, cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());   // a copy from pageable memory may return before it lands; the kernels run on
                                       // a non-blocking stream
    }
    both([&](int r) {
        const long long dl = r == 0 ? delay0 : delay1;
        if (dl > 0) spin_kernel<<<1, 1, 0, p.s[r]>>>(dl);
        tp_allreduce_f32(d[r].in, d[r].out, (int) n, p.dec[r], p.s[r]);
        CK(cudaStreamSynchronize(p.s[r]));
    });
    std::vector<float> o[2] = {std::vector<float>(n), std::vector<float>(n)};
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(r));
        CK(cudaMemcpy(o[r].data(), d[r].out, n * 4, cudaMemcpyDeviceToHost));
    }
    size_t bad = 0, diff = 0;
    for (size_t i = 0; i < n; ++i) {
        const float want = h[0][i] + h[1][i];
        if (std::memcmp(&o[0][i], &want, 4) != 0) ++bad;
        if (std::memcmp(&o[0][i], &o[1][i], 4) != 0) ++diff;
    }
    if (bad) fail("f32 sum != p0 + p1", tp_link_name(p.link), rows, (long long) bad);
    if (diff) fail("f32 rank 0 != rank 1", tp_link_name(p.link), rows, (long long) diff);
}

void check_sliced(Pair& p, Dev d[2], int rows, bool produce, uint32_t seed, std::vector<uint16_t>* keep = nullptr,
                  long long delay0 = 0, long long delay1 = 0) {
    const size_t n = (size_t) rows * N;
    std::vector<float> h[2] = {partial(n, seed), partial(n, seed + 1)};
    for (int r = 0; r < 2; ++r) {
        d[r].ensure(r, n);
        CK(cudaSetDevice(r));
        CK(cudaMemset(d[r].out16, 0xff, n * 2));
        if (!produce) CK(cudaMemcpy(d[r].in, h[r].data(), n * 4, cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());
    }
    both([&](int r) {
        const long long dl = r == 0 ? delay0 : delay1;
        if (dl > 0) spin_kernel<<<1, 1, 0, p.s[r]>>>(dl);
        const auto prod = [&](int r0, int nr) {
            CK(cudaMemcpyAsync(d[r].in + (size_t) r0 * N, h[r].data() + (size_t) r0 * N, (size_t) nr * N * 4,
                               cudaMemcpyHostToDevice, p.s[r]));
        };
        const TpSliced t = produce ? tp_sliced_begin(d[r].in, d[r].out16, rows, N, p.pf[r], p.s[r], prod)
                                   : tp_sliced_begin(d[r].in, d[r].out16, rows, N, p.pf[r], p.s[r]);
        for (int sl = 0; sl < t.slices; ++sl) tp_sliced_slice(t, sl, p.pf[r], p.s[r]);
        tp_sliced_end(t, p.pf[r], p.s[r]);
        CK(cudaStreamSynchronize(p.s[r]));
    });
    std::vector<uint16_t> o[2] = {std::vector<uint16_t>(n), std::vector<uint16_t>(n)};
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(r));
        CK(cudaMemcpy(o[r].data(), d[r].out16, n * 2, cudaMemcpyDeviceToHost));
    }
    size_t bad = 0, diff = 0, first = n;
    for (size_t i = 0; i < n; ++i) {
        if (o[0][i] != bf16_rn(h[0][i] + h[1][i])) {
            ++bad;
            if (first == n) first = i;
        }
        if (o[0][i] != o[1][i]) ++diff;
    }
    if (bad) fail(produce ? "sliced (producer) sum != bf16(p0 + p1)" : "sliced sum != bf16(p0 + p1)",
                  tp_link_name(p.link), rows, (long long) first);
    if (diff) fail("sliced rank 0 != rank 1", tp_link_name(p.link), rows, (long long) diff);
    if (keep) *keep = o[0];
}

void run_link(TpLink link, bool bench) {
    Pair p;
    std::string err;
    if (!p.open(link, err)) {
        std::printf("FAIL open %s: %s\n", tp_link_name(link), err.c_str());
        ++fails;
        return;
    }
    Dev d[2];
    const int f0 = fails;
    for (int rows : {1, 2, 3, 9, 16, 17, 64, 65, 200})   // 65 and 200 rows: past the 64-row inbox, in pieces
        check_f32(p, d, rows, 100u + (uint32_t) rows);
    for (int rows : {300, 3800, 4096, 4097, 5000, 8192, 9000})
        for (bool prod : {false, true}) check_sliced(p, d, rows, prod, 7000u + (uint32_t) rows);
    std::printf("%s: parity %s\n", tp_link_name(link), fails == f0 ? "ok" : "FAILED");
    // stress: mixed sizes, random delays on either rank, decode and prompt calls interleaved
    const int f1 = fails;
    std::mt19937 rng(9);
    for (int i = 0; i < 2000 && fails - f1 < 5; ++i) {
        const long long dl = (long long) (rng() % 4) * 20000;
        const bool on0 = rng() & 1;
        if (rng() % 8 == 0) {
            const int rows = 257 + (int) (rng() % 8000);
            check_sliced(p, d, rows, rng() & 1, (uint32_t) i, nullptr, on0 ? dl : 0, on0 ? 0 : dl);
        } else {
            const int rows = 1 + (int) (rng() % 128);
            check_f32(p, d, rows, (uint32_t) i, on0 ? dl : 0, on0 ? 0 : dl);
        }
    }
    std::printf("%s: stress %s\n", tp_link_name(link), fails == f1 ? "ok" : "FAILED");
    const int f2 = fails;
    for (int mode = 0; mode < 3; ++mode) {   // 0: host abort (decode), 1: host abort (sliced), 2: decode timeout
        d[0].ensure(0, (size_t) 64 * N);
        CK(cudaSetDevice(0));
        const auto t0 = std::chrono::steady_clock::now();
        std::thread raiser;
        if (mode < 2) raiser = std::thread([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            tp_sync_abort(p.dec[0]);
            tp_sync_abort(p.pf[0]);
        });
        if (mode == 1) {
            const TpSliced t = tp_sliced_begin(d[0].in, d[0].out16, 300, N, p.pf[0], p.s[0]);
            if (t.live) fail("sliced begin alone did not see the abort", tp_link_name(link), 0, 0);
        } else {
            tp_allreduce_f32(d[0].in, d[0].out, 9 * N, p.dec[0], p.s[0]);
        }
        CK(cudaStreamSynchronize(p.s[0]));
        if (raiser.joinable()) raiser.join();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        TpSync* pair = mode == 1 ? p.pf : p.dec;
        if (!tp_sync_timed_out(pair[0]) || !tp_sync_timed_out(pair[1])) fail("the failure is not reported", tp_link_name(link), mode, 0);
        std::string e;
        if (!tp_sync_recover(p.dec, 5000, e) || !tp_sync_recover(p.pf, 5000, e)) {
            fail("recover", tp_link_name(link), mode, 0);
            std::printf("    %s\n", e.c_str());
        }
        if (tp_sync_timed_out(pair[0])) fail("still failed after recover", tp_link_name(link), mode, 0);
        std::printf("%s: %s ended after %.0f ms, reset\n", tp_link_name(link),
                    mode == 0 ? "host abort (decode)" : mode == 1 ? "host abort (sliced)" : "lone decode all-reduce", ms);
        for (int i = 0; i < 100; ++i) {
            if (i % 10 == 0) check_sliced(p, d, 257 + i * 80, i & 1, 900u + (uint32_t) i);
            else check_f32(p, d, 1 + i % 64, 500u + (uint32_t) i);
        }
    }
    std::printf("%s: abort and reset %s\n", tp_link_name(link), fails == f2 ? "ok" : "FAILED");
    if (bench) {
        for (int rows : {1, 9}) {
            const int n = rows * N;
            for (int r = 0; r < 2; ++r) d[r].ensure(r, (size_t) n);
            cudaGraphExec_t ge[2] = {nullptr, nullptr};
            for (int r = 0; r < 2; ++r) {
                CK(cudaSetDevice(r));
                cudaGraph_t g;
                CK(cudaStreamBeginCapture(p.s[r], cudaStreamCaptureModeThreadLocal));
                for (int k = 0; k < 100; ++k) tp_allreduce_f32(d[r].in, d[r].out, n, p.dec[r], p.s[r]);
                CK(cudaStreamEndCapture(p.s[r], &g));
                CK(cudaGraphInstantiate(&ge[r], g, 0));
                CK(cudaGraphDestroy(g));
            }
            double best = 1e30;
            for (int rep = 0; rep < 5; ++rep) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < 2; ++r) {
                    CK(cudaSetDevice(r));
                    CK(cudaGraphLaunch(ge[r], p.s[r]));
                }
                for (int r = 0; r < 2; ++r) {
                    CK(cudaSetDevice(r));
                    CK(cudaStreamSynchronize(p.s[r]));
                }
                best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 100);
            }
            for (int r = 0; r < 2; ++r) {
                CK(cudaSetDevice(r));
                CK(cudaGraphExecDestroy(ge[r]));
            }
            std::printf("%s: bench decode all-reduce T=%d: %.2f us\n", tp_link_name(link), rows, best);
        }
        const int rows = 8192;
        double best = 1e30;
        for (int rep = 0; rep < 5; ++rep) {
            for (int r = 0; r < 2; ++r) d[r].ensure(r, (size_t) rows * N);
            std::atomic<double> us{0};
            both([&](int r) {
                CK(cudaStreamSynchronize(p.s[r]));
                const auto a = std::chrono::steady_clock::now();
                const TpSliced t = tp_sliced_begin(d[r].in, d[r].out16, rows, N, p.pf[r], p.s[r]);
                for (int sl = 0; sl < t.slices; ++sl) tp_sliced_slice(t, sl, p.pf[r], p.s[r]);
                tp_sliced_end(t, p.pf[r], p.s[r]);
                CK(cudaStreamSynchronize(p.s[r]));
                if (r == 0) us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count();
            });
            best = std::min(best, us.load());
        }
        const double bytes = (double) rows * N * 3.0;   // each rank: half the FP32 partial out, half the BF16 sums out
        std::printf("%s: bench sliced all-reduce %d rows: %.0f us, %.1f GB/s each way\n", tp_link_name(link), rows,
                    best, bytes / best / 1e3);
    }
    for (int r = 0; r < 2; ++r) d[r].release(r);
    p.close();
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) {
        std::printf("tp_allreduce_parity: needs two CUDA devices; skipped\n");
        return 77;
    }
    std::string err;
    TpLink l;
    run_link(TpLink::Host, bench);
    if (tp_link_choose(0, 1, "p2p", l, err)) run_link(TpLink::P2P, bench);
    else std::printf("p2p: not available (%s)\n", err.c_str());
    std::printf("tp_allreduce_parity: %s\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
