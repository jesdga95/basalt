// tests/vision/gemm_cpu_test.cpp - correctness, edge-case, invariance, and optional --bench tests for vision CPU GEMM.
#include "cpu_pool.hpp"
#include "gemm_cpu.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace basalt::vision;

namespace {

inline uint32_t f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

inline float bits_f32(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float bf16_round_ref(float f) {
    uint32_t u = f32_bits(f);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    return bits_f32(u);
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = f32_bits(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t b) { return bits_f32(static_cast<uint32_t>(b) << 16); }

// Exact 8-lane FMA + (lo+hi) + movehl + scalar tail order matching gemm_cpu.cpp and gemm_cpu_neon.cpp.
void ref_gemm_8lane(const float* X, const float* W, float* Y, int M, int N, int K) {
    for (int m = 0; m < M; ++m) {
        const float* xr = X + static_cast<size_t>(m) * K;
        for (int n = 0; n < N; ++n) {
            const float* wr = W + static_cast<size_t>(n) * K;
            float acc[8] = {};
            int k = 0;
            for (; k + 8 <= K; k += 8)
                for (int b = 0; b < 8; ++b) acc[b] = std::fmaf(xr[k + b], wr[k + b], acc[b]);
            const float a0 = acc[0] + acc[4];
            const float a1 = acc[1] + acc[5];
            const float a2 = acc[2] + acc[6];
            const float a3 = acc[3] + acc[7];
            float s = (a0 + a2) + (a1 + a3);
            for (int kk = k; kk < K; ++kk) s += xr[kk] * wr[kk];
            Y[static_cast<size_t>(m) * N + n] = s;
        }
    }
}

void ref_gemm_f64(const float* X, const float* W, std::vector<double>& Y, int M, int N, int K) {
    Y.resize(static_cast<size_t>(M) * N);
    for (int m = 0; m < M; ++m) {
        const float* xr = X + static_cast<size_t>(m) * K;
        for (int n = 0; n < N; ++n) {
            const float* wr = W + static_cast<size_t>(n) * K;
            double s = 0.0;
            for (int k = 0; k < K; ++k) s += static_cast<double>(xr[k]) * static_cast<double>(wr[k]);
            Y[static_cast<size_t>(m) * N + n] = s;
        }
    }
}

struct Rng {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>(s >> 32);
    }
    float uniform() { return static_cast<float>(static_cast<int32_t>(next()) >> 8) * (1.0f / 8388608.0f); }
};

size_t count_bit_diffs(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return a.size() + b.size() + 1;
    size_t diffs = 0;
    for (size_t i = 0; i < a.size(); ++i)
        if (f32_bits(a[i]) != f32_bits(b[i])) ++diffs;
    return diffs;
}

double rel_rms(const std::vector<float>& got, const std::vector<double>& ref) {
    double d2 = 0.0, r2 = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        d2 += d * d;
        r2 += ref[i] * ref[i];
    }
    return std::sqrt(d2 / std::max(r2, 1e-30));
}

int run_bench(int threads) {
    struct Shape {
        const char* name;
        int M, N, K, th;
        bool bf16;
        bool round_x;
        int iters;
        int reps;
    };
    const Shape shapes[] = {
        {"QKV bf16 (rx=1)", 576, 3456, 1152, threads, true, true, 7, 1},
        {"QKV bf16 (rx=0)", 576, 3456, 1152, threads, true, false, 7, 1},
        {"FFN_up bf16", 576, 4304, 1152, threads, true, true, 7, 1},
        {"FFN_dn bf16", 576, 1152, 4304, threads, true, true, 7, 1},
        {"Merger bf16", 144, 4608, 4608, threads, true, true, 7, 1},
        {"Patch f32", 576, 1152, 768, threads, false, false, 9, 2},
        {"Attn QK f32 (T=1)", 64, 576, 72, 1, false, false, 9, 50},
        {"Attn PV f32 (T=1)", 64, 72, 576, 1, false, false, 9, 100},
    };
    std::printf("vision gemm_cpu benchmark (threads=%d, cpu_has_bf16=%d)\n", threads, cpu_has_bf16() ? 1 : 0);
    Rng rng{0x123456789abcdef0ull};
    volatile float sink = 0.0f;
    for (const Shape& s : shapes) {
        std::vector<float> X(static_cast<size_t>(s.M) * s.K);
        std::vector<float> Y(static_cast<size_t>(s.M) * s.N);
        for (float& v : X) v = rng.uniform();
        std::vector<uint16_t> Wb;
        std::vector<float> Wf;
        if (s.bf16) {
            Wb.resize(static_cast<size_t>(s.N) * s.K);
            for (uint16_t& v : Wb) v = f32_to_bf16(rng.uniform());
        } else {
            Wf.resize(static_cast<size_t>(s.N) * s.K);
            for (float& v : Wf) v = rng.uniform();
        }
        auto invoke = [&]() {
            if (s.bf16) gemm_bf16w(X.data(), Wb.data(), Y.data(), s.M, s.N, s.K, s.th, s.round_x);
            else gemm_f32w(X.data(), Wf.data(), Y.data(), s.M, s.N, s.K, s.th);
            sink = Y[0];
        };
        invoke();  // warmup
        std::vector<double> ms(static_cast<size_t>(s.iters));
        for (int i = 0; i < s.iters; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < s.reps; ++r) invoke();
            const auto t1 = std::chrono::steady_clock::now();
            ms[static_cast<size_t>(i)] =
                std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(s.reps);
        }
        std::sort(ms.begin(), ms.end());
        const double med = ms[ms.size() / 2];
        const double gflops = 2.0 * s.M * s.N * s.K / (med * 1e6);
        std::printf("  %-18s (%4d x %4d x %4d, T=%d): med %8.3f ms  (%6.2f GFLOP/s)\n", s.name, s.M, s.N, s.K, s.th,
                    med, gflops);
    }
    (void) sink;
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--bench") {
        const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
        const int threads = argc >= 3 ? std::max(1, std::atoi(argv[2])) : hw;
        return run_bench(threads);
    }

    int failures = 0;
    const bool has_bf16 = cpu_has_bf16();
    Rng rng{0x9e3779b97f4a7c15ull};

    // 1. Edge guards: K == 0 must zero-fill Y; M <= 0, N <= 0, K < 0 must leave Y untouched.
    {
        std::vector<float> y(12, 123.0f);
        const float x_dummy[1] = {1.0f};
        const uint16_t wb_dummy[1] = {0x3f80u};
        const float wf_dummy[1] = {1.0f};
        gemm_bf16w(x_dummy, wb_dummy, y.data(), 3, 4, 0, 2, true);
        for (float v : y)
            if (f32_bits(v) != 0u) {
                std::fprintf(stderr, "FAIL gemm_bf16w K=0 did not zero-fill\n");
                ++failures;
                break;
            }
        std::fill(y.begin(), y.end(), 123.0f);
        gemm_f32w(x_dummy, wf_dummy, y.data(), 3, 4, 0, 2);
        for (float v : y)
            if (f32_bits(v) != 0u) {
                std::fprintf(stderr, "FAIL gemm_f32w K=0 did not zero-fill\n");
                ++failures;
                break;
            }
        std::fill(y.begin(), y.end(), 77.0f);
        gemm_bf16w(x_dummy, wb_dummy, y.data(), 0, 4, 8, 2, true);
        gemm_bf16w(x_dummy, wb_dummy, y.data(), 3, 0, 8, 2, false);
        gemm_bf16w(x_dummy, wb_dummy, y.data(), 3, 4, -1, 2, true);
        gemm_f32w(x_dummy, wf_dummy, y.data(), 0, 4, 8, 2);
        gemm_f32w(x_dummy, wf_dummy, y.data(), 3, 0, 8, 2);
        gemm_f32w(x_dummy, wf_dummy, y.data(), 3, 4, -1, 2);
        for (float v : y)
            if (v != 77.0f) {
                std::fprintf(stderr, "FAIL non-positive dimensions modified Y\n");
                ++failures;
                break;
            }
    }

    // 2. BF16 round-to-nearest-even bit-pattern check (including ties and negative values).
    if (!has_bf16) {
        const uint32_t patterns[] = {
            0x00000000u, 0x80000000u, 0x3f800000u, 0x3f807fffu, 0x3f808000u, 0x3f808001u,
            0x3f817fffu, 0x3f818000u, 0x3f818001u, 0xbf807fffu, 0xbf808000u, 0xbf808001u,
            0xbf818000u, 0x00008000u, 0x00018000u, 0x80018000u, 0x42c88000u, 0xc2c98000u,
            0x3effffffu, 0x3f7fffffu,
        };
        const int M = static_cast<int>(sizeof(patterns) / sizeof(patterns[0]));
        std::vector<float> X(static_cast<size_t>(M));
        for (int i = 0; i < M; ++i) X[static_cast<size_t>(i)] = bits_f32(patterns[i]);
        const uint16_t W1[1] = {0x3f80u};  // 1.0 in bf16
        std::vector<float> Y(static_cast<size_t>(M));
        gemm_bf16w(X.data(), W1, Y.data(), M, 1, 1, 1, true);
        for (int i = 0; i < M; ++i) {
            const float want = 0.0f + bf16_round_ref(X[static_cast<size_t>(i)]);
            if (f32_bits(Y[static_cast<size_t>(i)]) != f32_bits(want)) {
                std::fprintf(stderr, "FAIL bf16 RNE pattern[%d] 0x%08x: got 0x%08x want 0x%08x\n", i, patterns[i],
                             f32_bits(Y[static_cast<size_t>(i)]), f32_bits(want));
                ++failures;
            }
        }
    }

    // 3. Comprehensive shape matrix covering tile/panel/M-strip remainders, by_m path, and parallel round_x.
    struct Case {
        int M, N, K, threads;
    };
    const Case cases[] = {
        {1, 1, 1, 1},
        {2, 3, 7, 1},
        {3, 4, 8, 1},
        {4, 5, 9, 2},
        {5, 7, 15, 2},
        {7, 13, 23, 3},
        {47, 31, 17, 2},
        {48, 32, 64, 2},
        {49, 33, 72, 4},
        {97, 67, 131, 4},
        {193, 3, 37, 4},   // narrow N, tall M -> exercises by_m dispatch (odd K)
        {193, 3, 40, 4},   // narrow N, tall M -> exercises by_m dispatch (K%8==0, 0-bit exact)
        {193, 7, 41, 4},   // ntiles = 2 < threads = 4 -> exercises by_m dispatch
        {257, 13, 263, 4}, // M * K = 67591 >= 65536 -> exercises multi-threaded round_bf16_range (odd K)
        {257, 13, 264, 4}, // M * K = 67848 >= 65536 -> exercises multi-threaded round_bf16_range (K%8==0, 0-bit exact)
    };

    for (const Case& c : cases) {
        std::vector<float> X(static_cast<size_t>(c.M) * c.K);
        std::vector<float> Xr(static_cast<size_t>(c.M) * c.K);
        std::vector<uint16_t> Wb(static_cast<size_t>(c.N) * c.K);
        std::vector<float> Wbf(static_cast<size_t>(c.N) * c.K);
        std::vector<float> Wf(static_cast<size_t>(c.N) * c.K);
        for (size_t i = 0; i < X.size(); ++i) {
            X[i] = rng.uniform();
            Xr[i] = bf16_round_ref(X[i]);
        }
        for (size_t i = 0; i < Wb.size(); ++i) {
            Wf[i] = rng.uniform();
            Wb[i] = f32_to_bf16(Wf[i]);
            Wbf[i] = bf16_to_f32(Wb[i]);
        }

        std::vector<float> y_got(static_cast<size_t>(c.M) * c.N);
        std::vector<float> y_t1(static_cast<size_t>(c.M) * c.N);
        std::vector<float> y_ref(static_cast<size_t>(c.M) * c.N);
        std::vector<double> y_f64;

        auto check_accuracy = [&](const char* label, const float* x_ref, const float* w_ref, bool exact_ok) {
            if (exact_ok && (c.K % 8 == 0)) {
                ref_gemm_8lane(x_ref, w_ref, y_ref.data(), c.M, c.N, c.K);
                if (const size_t d = count_bit_diffs(y_got, y_ref); d != 0) {
                    std::fprintf(stderr, "FAIL %s %dx%dx%d T=%d: %zu bit diffs vs 8-lane ref\n", label, c.M, c.N, c.K,
                                 c.threads, d);
                    ++failures;
                }
            } else {
                ref_gemm_f64(x_ref, w_ref, y_f64, c.M, c.N, c.K);
                const double tol = exact_ok ? 1e-5 : 1e-4;
                const double err = rel_rms(y_got, y_f64);
                if (err > tol) {
                    std::fprintf(stderr, "FAIL %s %dx%dx%d T=%d: rel_rms=%.3e > %.1e\n", label, c.M, c.N, c.K,
                                 c.threads, err, tol);
                    ++failures;
                }
            }
            if (const size_t d = count_bit_diffs(y_got, y_t1); d != 0) {
                std::fprintf(stderr, "FAIL %s %dx%dx%d T=%d vs T=1: %zu bit diffs\n", label, c.M, c.N, c.K, c.threads,
                             d);
                ++failures;
            }
        };

        // 3a. gemm_f32w: bit-exact when K%8==0, tight fp64 otherwise, always thread-invariant.
        gemm_f32w(X.data(), Wf.data(), y_got.data(), c.M, c.N, c.K, c.threads);
        gemm_f32w(X.data(), Wf.data(), y_t1.data(), c.M, c.N, c.K, 1);
        check_accuracy("gemm_f32w", X.data(), Wf.data(), true);

        // 3b. gemm_bf16w (round_x = false): always takes AVX2/NEON fp32 path.
        gemm_bf16w(X.data(), Wb.data(), y_got.data(), c.M, c.N, c.K, c.threads, false);
        gemm_bf16w(X.data(), Wb.data(), y_t1.data(), c.M, c.N, c.K, 1, false);
        check_accuracy("gemm_bf16w(rx=0)", X.data(), Wbf.data(), true);

        // 3c. gemm_bf16w (round_x = true): bit-exact when !has_bf16 and K%8==0; tight fp64 on AVX-512 BF16.
        gemm_bf16w(X.data(), Wb.data(), y_got.data(), c.M, c.N, c.K, c.threads, true);
        gemm_bf16w(X.data(), Wb.data(), y_t1.data(), c.M, c.N, c.K, 1, true);
        check_accuracy("gemm_bf16w(rx=1)", Xr.data(), Wbf.data(), !has_bf16);
    }

    // 4. Row-order and batch-vs-single-row invariance (bitwise exact across all tile/strip remainders).
    {
        const int M = 53, N = 37, K = 75;
        std::vector<float> X(static_cast<size_t>(M) * K), X_rev(static_cast<size_t>(M) * K);
        std::vector<uint16_t> Wb(static_cast<size_t>(N) * K);
        std::vector<float> Wf(static_cast<size_t>(N) * K);
        for (float& v : X) v = rng.uniform();
        for (int m = 0; m < M; ++m)
            std::copy_n(X.data() + static_cast<size_t>(M - 1 - m) * K, K, X_rev.data() + static_cast<size_t>(m) * K);
        for (size_t i = 0; i < Wf.size(); ++i) {
            Wf[i] = rng.uniform();
            Wb[i] = f32_to_bf16(Wf[i]);
        }

        auto check_inv = [&](const char* label, auto fn) {
            std::vector<float> y_full(static_cast<size_t>(M) * N);
            std::vector<float> y_rev(static_cast<size_t>(M) * N);
            fn(X.data(), y_full.data(), M);
            fn(X_rev.data(), y_rev.data(), M);
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    const float a = y_full[static_cast<size_t>(m) * N + n];
                    const float b = y_rev[static_cast<size_t>(M - 1 - m) * N + n];
                    if (f32_bits(a) != f32_bits(b)) {
                        std::fprintf(stderr, "FAIL %s row-order invariance at (%d,%d)\n", label, m, n);
                        ++failures;
                        return;
                    }
                }
            }
            std::vector<float> y_one(static_cast<size_t>(N));
            for (int row : {0, 1, 2, 47, 48, 49, M - 1}) {
                fn(X.data() + static_cast<size_t>(row) * K, y_one.data(), 1);
                for (int n = 0; n < N; ++n) {
                    const float a = y_full[static_cast<size_t>(row) * N + n];
                    if (f32_bits(a) != f32_bits(y_one[static_cast<size_t>(n)])) {
                        std::fprintf(stderr, "FAIL %s M=1 invariance at row %d col %d\n", label, row, n);
                        ++failures;
                        return;
                    }
                }
            }
        };

        check_inv("gemm_f32w", [&](const float* x, float* y, int m) { gemm_f32w(x, Wf.data(), y, m, N, K, 4); });
        check_inv("gemm_bf16w(rx=0)",
                  [&](const float* x, float* y, int m) { gemm_bf16w(x, Wb.data(), y, m, N, K, 4, false); });
        check_inv("gemm_bf16w(rx=1)",
                  [&](const float* x, float* y, int m) { gemm_bf16w(x, Wb.data(), y, m, N, K, 4, true); });
    }

    // 5. Thread-count sweep (1, 2, 4, 8, 16) across non-multiple shapes, exercising pool growth and shrinking.
    {
        struct SweepShape {
            int M, N, K;
        };
        const SweepShape shapes[] = {
            {7, 13, 19},
            {53, 67, 72},
            {193, 9, 40},
            {261, 17, 256},
            {95, 131, 137},
        };
        const int thread_counts[] = {1, 2, 4, 8, 16, 4, 16, 2};
        for (const SweepShape& s : shapes) {
            std::vector<float> X(static_cast<size_t>(s.M) * s.K);
            std::vector<float> Wf(static_cast<size_t>(s.N) * s.K);
            std::vector<uint16_t> Wb(static_cast<size_t>(s.N) * s.K);
            for (float& v : X) v = rng.uniform();
            for (size_t i = 0; i < Wf.size(); ++i) {
                Wf[i] = rng.uniform();
                Wb[i] = f32_to_bf16(Wf[i]);
            }
            const size_t y_size = static_cast<size_t>(s.M) * s.N;
            std::vector<float> y_f32_ref(y_size), y_b0_ref(y_size), y_b1_ref(y_size), y_got(y_size);
            gemm_f32w(X.data(), Wf.data(), y_f32_ref.data(), s.M, s.N, s.K, 1);
            gemm_bf16w(X.data(), Wb.data(), y_b0_ref.data(), s.M, s.N, s.K, 1, false);
            gemm_bf16w(X.data(), Wb.data(), y_b1_ref.data(), s.M, s.N, s.K, 1, true);
            for (int th : thread_counts) {
                gemm_f32w(X.data(), Wf.data(), y_got.data(), s.M, s.N, s.K, th);
                if (const size_t d = count_bit_diffs(y_got, y_f32_ref); d != 0) {
                    std::fprintf(stderr, "FAIL sweep gemm_f32w %dx%dx%d T=%d: %zu bit diffs\n", s.M, s.N, s.K, th, d);
                    ++failures;
                }
                gemm_bf16w(X.data(), Wb.data(), y_got.data(), s.M, s.N, s.K, th, false);
                if (const size_t d = count_bit_diffs(y_got, y_b0_ref); d != 0) {
                    std::fprintf(stderr, "FAIL sweep gemm_bf16w(rx=0) %dx%dx%d T=%d: %zu bit diffs\n", s.M, s.N, s.K, th, d);
                    ++failures;
                }
                gemm_bf16w(X.data(), Wb.data(), y_got.data(), s.M, s.N, s.K, th, true);
                if (const size_t d = count_bit_diffs(y_got, y_b1_ref); d != 0) {
                    std::fprintf(stderr, "FAIL sweep gemm_bf16w(rx=1) %dx%dx%d T=%d: %zu bit diffs\n", s.M, s.N, s.K, th, d);
                    ++failures;
                }
            }
        }
    }

    // 6. Nested vision_parallel_for calling multi-threaded GEMMs from inside pool workers (re-entrancy safety).
    {
        const int M = 29, N = 35, K = 64, outer = 8;
        std::vector<float> X(static_cast<size_t>(M) * K);
        std::vector<float> Wf(static_cast<size_t>(N) * K);
        std::vector<uint16_t> Wb(static_cast<size_t>(N) * K);
        for (float& v : X) v = rng.uniform();
        for (size_t i = 0; i < Wf.size(); ++i) {
            Wf[i] = rng.uniform();
            Wb[i] = f32_to_bf16(Wf[i]);
        }
        const size_t y_size = static_cast<size_t>(M) * N;
        std::vector<float> y_f32_ref(y_size), y_b0_ref(y_size), y_b1_ref(y_size);
        gemm_f32w(X.data(), Wf.data(), y_f32_ref.data(), M, N, K, 1);
        gemm_bf16w(X.data(), Wb.data(), y_b0_ref.data(), M, N, K, 1, false);
        gemm_bf16w(X.data(), Wb.data(), y_b1_ref.data(), M, N, K, 1, true);

        std::atomic<int> nested_bad{0};
        vision_parallel_for(outer, 4, [&](int lo, int hi) {
            std::vector<float> y(y_size);
            for (int u = lo; u < hi; ++u) {
                gemm_f32w(X.data(), Wf.data(), y.data(), M, N, K, 4);
                if (count_bit_diffs(y, y_f32_ref) != 0) ++nested_bad;
                gemm_bf16w(X.data(), Wb.data(), y.data(), M, N, K, 4, false);
                if (count_bit_diffs(y, y_b0_ref) != 0) ++nested_bad;
                gemm_bf16w(X.data(), Wb.data(), y.data(), M, N, K, 4, true);
                if (count_bit_diffs(y, y_b1_ref) != 0) ++nested_bad;
            }
        });
        if (nested_bad.load() != 0) {
            std::fprintf(stderr, "FAIL nested vision_parallel_for GEMM: %d mismatches\n", nested_bad.load());
            ++failures;
        }
    }

    // 7. Concurrent callers executing multi-threaded GEMMs simultaneously (contention + thread_local scratch isolation).
    {
        const int M = 67, N = 53, K = 128;
        std::vector<float> X(static_cast<size_t>(M) * K);
        std::vector<float> Wf(static_cast<size_t>(N) * K);
        std::vector<uint16_t> Wb(static_cast<size_t>(N) * K);
        for (float& v : X) v = rng.uniform();
        for (size_t i = 0; i < Wf.size(); ++i) {
            Wf[i] = rng.uniform();
            Wb[i] = f32_to_bf16(Wf[i]);
        }
        const size_t y_size = static_cast<size_t>(M) * N;
        std::vector<float> y_f32_ref(y_size), y_b0_ref(y_size), y_b1_ref(y_size);
        gemm_f32w(X.data(), Wf.data(), y_f32_ref.data(), M, N, K, 1);
        gemm_bf16w(X.data(), Wb.data(), y_b0_ref.data(), M, N, K, 1, false);
        gemm_bf16w(X.data(), Wb.data(), y_b1_ref.data(), M, N, K, 1, true);

        std::atomic<int> conc_bad{0};
        std::vector<std::thread> callers;
        for (int c = 0; c < 4; ++c) {
            callers.emplace_back([&, c] {
                std::vector<float> y(y_size);
                const int th = (c % 2 == 0) ? 8 : 4;
                for (int rep = 0; rep < 6; ++rep) {
                    gemm_f32w(X.data(), Wf.data(), y.data(), M, N, K, th);
                    if (count_bit_diffs(y, y_f32_ref) != 0) ++conc_bad;
                    gemm_bf16w(X.data(), Wb.data(), y.data(), M, N, K, th, false);
                    if (count_bit_diffs(y, y_b0_ref) != 0) ++conc_bad;
                    gemm_bf16w(X.data(), Wb.data(), y.data(), M, N, K, th, true);
                    if (count_bit_diffs(y, y_b1_ref) != 0) ++conc_bad;
                }
            });
        }
        for (auto& t : callers) t.join();
        if (conc_bad.load() != 0) {
            std::fprintf(stderr, "FAIL concurrent GEMM calls: %d mismatches\n", conc_bad.load());
            ++failures;
        }
    }

    // 8. Pool idle-to-CV sleep then wakeup, and exception safety (pool stays usable after a throwing shard).
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        std::vector<int> seen(64, 0);
        vision_parallel_for(64, 8, [&](int lo, int hi) {
            for (int i = lo; i < hi; ++i) seen[static_cast<size_t>(i)] = i + 1;
        });
        for (int i = 0; i < 64; ++i) {
            if (seen[static_cast<size_t>(i)] != i + 1) {
                std::fprintf(stderr, "FAIL pool CV wakeup at index %d\n", i);
                ++failures;
                break;
            }
        }
        bool caught = false;
        try {
            vision_parallel_for(16, 4, [&](int lo, int hi) {
                if (lo <= 8 && 8 < hi) throw std::runtime_error("shard fault");
            });
        } catch (const std::runtime_error&) {
            caught = true;
        }
        if (!caught) {
            std::fprintf(stderr, "FAIL pool did not propagate shard exception\n");
            ++failures;
        }
        std::fill(seen.begin(), seen.end(), 0);
        vision_parallel_for(64, 8, [&](int lo, int hi) {
            for (int i = lo; i < hi; ++i) seen[static_cast<size_t>(i)] = i + 2;
        });
        for (int i = 0; i < 64; ++i) {
            if (seen[static_cast<size_t>(i)] != i + 2) {
                std::fprintf(stderr, "FAIL pool unusable after shard exception at index %d\n", i);
                ++failures;
                break;
            }
        }
    }

    if (failures == 0) std::printf("vision_gemm_cpu_test: PASS (cpu_has_bf16=%d)\n", has_bf16 ? 1 : 0);
    return failures ? 1 : 0;
}
