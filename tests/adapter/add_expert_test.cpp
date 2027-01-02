// tests/adapter/add_expert_test.cpp - bit-exact parity and microbenchmark for CPU adapter::add_expert().
#include "basalt/adapter/adapter.hpp"
#include "basalt/artifact/dequant.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace ad = basalt::adapter;

size_t unit_bytes(ad::Num t) {
    return t == ad::Num::F32 ? 4 : 2;
}

uint16_t float_to_fp16(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
}

uint16_t float_to_bf16(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, 4);
    const uint32_t round = 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + round) >> 16);
}

// Exact pre-optimization scalar baseline from src/adapter/adapter.cpp.
void add_expert_baseline(const ad::Factors& f, const ad::Place& p, int expert, const float* h, float* y) {
    const size_t in = static_cast<size_t>(p.in);
    const size_t out = static_cast<size_t>(p.out);
    const size_t R = static_cast<size_t>(f.rank);
    const size_t unit = unit_bytes(f.type);
    const auto widened = [&](const std::vector<uint8_t>& m, size_t row, size_t n, float* v) {
        const uint8_t* at = m.data() + (static_cast<size_t>(expert) * R + row) * n * unit;
        if (f.type == ad::Num::F32) {
            std::memcpy(v, at, n * 4);
            return;
        }
        for (size_t i = 0; i < n; ++i) {
            uint16_t u = 0;
            std::memcpy(&u, at + i * 2, 2);
            if (f.type == ad::Num::F16) {
                v[i] = basalt::fp16_to_fp32(u);
                continue;
            }
            const uint32_t w = static_cast<uint32_t>(u) << 16;
            std::memcpy(v + i, &w, 4);
        }
    };
    thread_local std::vector<float> row;
    row.resize(std::max(in, out));
    for (size_t r = 0; r < R; ++r) {
        widened(f.a, r, in, row.data());
        float lane[16] = {};
        float z = 0.0f;
        for (size_t i = 0; i < in; ++i) lane[i % 16] += row[i] * h[i];
        for (const float l : lane) z += l;
        z *= f.scale;
        widened(f.b, r, out, row.data());
        for (size_t j = 0; j < out; ++j) y[j] += z * row[j];
    }
}

void fill_random_bytes(std::vector<uint8_t>& dst, size_t count, ad::Num type, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    dst.resize(count * unit_bytes(type));
    for (size_t i = 0; i < count; ++i) {
        const float v = dist(rng);
        if (type == ad::Num::F32) {
            std::memcpy(dst.data() + i * 4, &v, 4);
        } else if (type == ad::Num::F16) {
            const uint16_t u = float_to_fp16(v);
            std::memcpy(dst.data() + i * 2, &u, 2);
        } else {
            const uint16_t u = float_to_bf16(v);
            std::memcpy(dst.data() + i * 2, &u, 2);
        }
    }
}

bool bits_equal(const std::vector<float>& a, const std::vector<float>& b, size_t& first_bad) {
    if (a.size() != b.size()) {
        first_bad = 0;
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) {
            first_bad = i;
            return false;
        }
    }
    return true;
}

const char* type_name(ad::Num t) {
    if (t == ad::Num::F16) return "F16";
    if (t == ad::Num::BF16) return "BF16";
    return "F32";
}

int g_fails = 0;

void check(bool ok, const std::string& msg) {
    if (!ok) {
        std::printf("  FAIL: %s\n", msg.c_str());
        ++g_fails;
    }
}

void test_case(int in, int out, int rank, int experts, int expert, ad::Num type, float scale, std::mt19937& rng) {
    ad::Place p;
    p.in = in;
    p.out = out;
    p.experts = experts;

    ad::Factors f;
    f.rank = rank;
    f.scale = scale;
    f.type = type;

    const size_t n_a = static_cast<size_t>(experts) * static_cast<size_t>(rank) * static_cast<size_t>(in);
    const size_t n_b = static_cast<size_t>(experts) * static_cast<size_t>(rank) * static_cast<size_t>(out);
    fill_random_bytes(f.a, n_a, type, rng);
    fill_random_bytes(f.b, n_b, type, rng);

    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> h(static_cast<size_t>(in));
    std::vector<float> y_ref(static_cast<size_t>(out));
    for (float& v : h) v = dist(rng);
    for (float& v : y_ref) v = dist(rng);
    std::vector<float> y_got = y_ref;

    add_expert_baseline(f, p, expert, h.data(), y_ref.data());
    ad::add_expert(f, p, expert, h.data(), y_got.data());

    size_t bad = 0;
    const bool eq = bits_equal(y_ref, y_got, bad);
    if (!eq) {
        std::printf("  mismatch at j=%zu: ref=%.9g got=%.9g\n", bad, y_ref[bad], y_got[bad]);
    }
    check(eq, std::string(type_name(type)) + " in=" + std::to_string(in) + " out=" + std::to_string(out) +
                  " R=" + std::to_string(rank) + " e=" + std::to_string(expert));
}

void test_fp16_special_values() {
    // Exhaustively cover +/-0, all positive & negative subnormals (0x0001..0x03FF, 0x8001..0x83FF),
    // smallest normals (0x0400, 0x8400), unit values, and max finite FP16 (0x7BFF, 0xFBFF).
    std::vector<uint16_t> specials;
    specials.push_back(0x0000u);  // +0.0
    specials.push_back(0x8000u);  // -0.0
    for (uint16_t u = 0x0001u; u <= 0x03FFu; ++u) specials.push_back(u);
    for (uint16_t u = 0x8001u; u <= 0x83FFu; ++u) specials.push_back(u);
    specials.push_back(0x0400u);  // smallest +normal
    specials.push_back(0x8400u);  // smallest -normal
    specials.push_back(0x3C00u);  // +1.0
    specials.push_back(0xBC00u);  // -1.0
    specials.push_back(0x7BFFu);  // +65504.0
    specials.push_back(0xFBFFu);  // -65504.0

    const int n = static_cast<int>(specials.size());  // 2054 (odd-ish tail mod 16 = 6)
    const int R = 5;
    ad::Place p;
    p.in = n;
    p.out = n;
    p.experts = 1;

    ad::Factors f;
    f.rank = R;
    f.scale = 1.0f / 65536.0f;
    f.type = ad::Num::F16;
    f.a.resize(static_cast<size_t>(R) * static_cast<size_t>(n) * 2);
    f.b.resize(static_cast<size_t>(R) * static_cast<size_t>(n) * 2);
    for (int r = 0; r < R; ++r) {
        for (int i = 0; i < n; ++i) {
            const uint16_t u = specials[static_cast<size_t>((i + r * 37) % n)];
            const size_t off = (static_cast<size_t>(r) * static_cast<size_t>(n) + static_cast<size_t>(i)) * 2;
            std::memcpy(f.a.data() + off, &u, 2);
            std::memcpy(f.b.data() + off, &u, 2);
        }
    }

    std::vector<float> h(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) h[static_cast<size_t>(i)] = (i % 2 == 0 ? 1.0f : -0.5f) * 1e-3f;
    std::vector<float> y_ref(static_cast<size_t>(n), 0.25f);
    std::vector<float> y_got = y_ref;

    add_expert_baseline(f, p, 0, h.data(), y_ref.data());
    ad::add_expert(f, p, 0, h.data(), y_got.data());

    size_t bad = 0;
    check(bits_equal(y_ref, y_got, bad), "FP16 zero/subnormal/large special values bit-exact parity");

    // FP16 +/-Inf propagation (0x7C00, 0xFC00) with finite non-zero h and scale=1.0
    {
        ad::Place pi;
        pi.in = 19;
        pi.out = 19;
        pi.experts = 1;
        ad::Factors fi;
        fi.rank = 2;
        fi.scale = 1.0f;
        fi.type = ad::Num::F16;
        fi.a.resize(static_cast<size_t>(fi.rank) * static_cast<size_t>(pi.in) * 2);
        fi.b.resize(static_cast<size_t>(fi.rank) * static_cast<size_t>(pi.out) * 2);
        for (int r = 0; r < fi.rank; ++r) {
            const uint16_t inf_u = (r == 0) ? 0x7C00u : 0xFC00u;
            const uint16_t one_u = 0x3C00u;
            for (int i = 0; i < pi.in; ++i) {
                const uint16_t ua = (i == 7) ? inf_u : one_u;
                const uint16_t ub = (i == 13) ? inf_u : one_u;
                const size_t off = (static_cast<size_t>(r) * static_cast<size_t>(pi.in) + static_cast<size_t>(i)) * 2;
                std::memcpy(fi.a.data() + off, &ua, 2);
                std::memcpy(fi.b.data() + off, &ub, 2);
            }
        }
        std::vector<float> hi(static_cast<size_t>(pi.in), 1.0f);
        std::vector<float> yi_ref(static_cast<size_t>(pi.out), 0.5f);
        std::vector<float> yi_got = yi_ref;
        add_expert_baseline(fi, pi, 0, hi.data(), yi_ref.data());
        ad::add_expert(fi, pi, 0, hi.data(), yi_got.data());
        size_t bad_inf = 0;
        check(bits_equal(yi_ref, yi_got, bad_inf), "FP16 +/-Inf bit-exact parity");
    }
}

void test_determinism_and_concurrency() {
    std::mt19937 rng(20270102u);
    ad::Place p;
    p.in = 2048;
    p.out = 7168;
    p.experts = 2;

    ad::Factors f;
    f.rank = 64;
    f.scale = 0.25f;
    f.type = ad::Num::F16;
    fill_random_bytes(f.a, static_cast<size_t>(p.experts) * static_cast<size_t>(f.rank) * static_cast<size_t>(p.in), f.type, rng);
    fill_random_bytes(f.b, static_cast<size_t>(p.experts) * static_cast<size_t>(f.rank) * static_cast<size_t>(p.out), f.type, rng);

    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> h(static_cast<size_t>(p.in));
    std::vector<float> y0(static_cast<size_t>(p.out));
    for (float& v : h) v = dist(rng);
    for (float& v : y0) v = dist(rng);

    std::vector<float> y_ref = y0;
    add_expert_baseline(f, p, 1, h.data(), y_ref.data());

    // Repeated calls must be 100% bit-identical to baseline and to each other (--reproducible).
    for (int rep = 0; rep < 8; ++rep) {
        std::vector<float> y_got = y0;
        ad::add_expert(f, p, 1, h.data(), y_got.data());
        size_t bad = 0;
        check(bits_equal(y_ref, y_got, bad), "reproducible run " + std::to_string(rep));
    }

    // Concurrent callers from multiple threads must all produce bit-exact results with no races.
    constexpr int kCallers = 4;
    std::vector<std::vector<float>> ys(kCallers, y0);
    std::vector<std::thread> threads;
    for (int t = 0; t < kCallers; ++t) {
        threads.emplace_back([&, t] {
            for (int iter = 0; iter < 4; ++iter) {
                ys[static_cast<size_t>(t)] = y0;
                ad::add_expert(f, p, 1, h.data(), ys[static_cast<size_t>(t)].data());
            }
        });
    }
    for (auto& th : threads) th.join();
    for (int t = 0; t < kCallers; ++t) {
        size_t bad = 0;
        check(bits_equal(y_ref, ys[static_cast<size_t>(t)], bad), "concurrent caller " + std::to_string(t));
    }
}

void run_bench() {
    struct Shape {
        const char* label;
        int in;
        int out;
        int rank;
        ad::Num type;
    };
    const Shape shapes[] = {
        {"MoE-16 F16  (1536x5120 R=16)", 1536, 5120, 16, ad::Num::F16},
        {"MoE-32 F16  (2048x7168 R=32)", 2048, 7168, 32, ad::Num::F16},
        {"MoE-64 F16  (2048x7168 R=64)", 2048, 7168, 64, ad::Num::F16},
        {"MoE-32 BF16 (2048x7168 R=32)", 2048, 7168, 32, ad::Num::BF16},
        {"MoE-32 F32  (2048x7168 R=32)", 2048, 7168, 32, ad::Num::F32},
    };

    std::mt19937 rng(42u);
    std::printf("\nadapter::add_expert() microbenchmark:\n");
    std::printf("%-30s %12s %12s %10s\n", "Shape", "Scalar (us)", "SIMD (us)", "Speedup");
    for (const Shape& s : shapes) {
        ad::Place p;
        p.in = s.in;
        p.out = s.out;
        p.experts = 1;
        ad::Factors f;
        f.rank = s.rank;
        f.scale = 0.5f;
        f.type = s.type;
        fill_random_bytes(f.a, static_cast<size_t>(s.rank) * static_cast<size_t>(s.in), s.type, rng);
        fill_random_bytes(f.b, static_cast<size_t>(s.rank) * static_cast<size_t>(s.out), s.type, rng);

        std::vector<float> h(static_cast<size_t>(s.in), 0.1f);
        std::vector<float> y_base(static_cast<size_t>(s.out), 0.0f);
        std::vector<float> y_fast(static_cast<size_t>(s.out), 0.0f);

        // Warmup
        for (int w = 0; w < 5; ++w) {
            add_expert_baseline(f, p, 0, h.data(), y_base.data());
            ad::add_expert(f, p, 0, h.data(), y_fast.data());
        }

        const int base_iters = 30;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < base_iters; ++i) {
            add_expert_baseline(f, p, 0, h.data(), y_base.data());
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double base_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / base_iters;

        const int fast_iters = 400;
        const auto t2 = std::chrono::steady_clock::now();
        for (int i = 0; i < fast_iters; ++i) {
            ad::add_expert(f, p, 0, h.data(), y_fast.data());
        }
        const auto t3 = std::chrono::steady_clock::now();
        const double fast_us = std::chrono::duration<double, std::micro>(t3 - t2).count() / fast_iters;

        std::printf("%-30s %12.2f %12.2f %9.2fx\n", s.label, base_us, fast_us, base_us / fast_us);
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }

    std::printf("adapter_add_expert_test\n");
    std::mt19937 rng(12345u);

    const std::pair<int, int> dims[] = {
        {1, 1}, {3, 5}, {7, 13}, {15, 17}, {16, 16}, {31, 33}, {63, 65}, {127, 255}, {513, 1025},
    };
    const int ranks[] = {0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 32, 64};
    const ad::Num types[] = {ad::Num::F16, ad::Num::BF16, ad::Num::F32};

    for (const ad::Num t : types) {
        for (const auto& [in, out] : dims) {
            for (const int r : ranks) {
                test_case(in, out, r, 1, 0, t, 0.75f, rng);
            }
        }
        // Multiple experts + odd dims + negative scale
        test_case(259, 519, 19, 3, 2, t, -1.25f, rng);
        // scale == 0.0f
        test_case(65, 131, 8, 1, 0, t, 0.0f, rng);
        // Large MoE shape (triggers multi-threaded path)
        test_case(2048, 7168, 32, 2, 1, t, 0.5f, rng);
        // Rank > kMaxRank (heap fallback for z[])
        test_case(37, 73, ad::kMaxRank + 4, 1, 0, t, 0.125f, rng);
    }

    // Defensive negative/zero parameter guards must return without touching y.
    {
        ad::Place p;
        p.in = 16;
        p.out = 16;
        p.experts = 1;
        ad::Factors f;
        f.rank = 4;
        f.type = ad::Num::F16;
        float y[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        ad::add_expert(f, p, -1, nullptr, y);
        f.rank = -1;
        ad::add_expert(f, p, 0, nullptr, y);
        f.rank = 4;
        p.in = -1;
        ad::add_expert(f, p, 0, nullptr, y);
        p.in = 16;
        p.out = -1;
        ad::add_expert(f, p, 0, nullptr, y);
        check(y[0] == 1.0f && y[1] == 2.0f && y[2] == 3.0f && y[3] == 4.0f, "negative guard no-op");
    }

    test_fp16_special_values();
    test_determinism_and_concurrency();

    if (do_bench) run_bench();

    if (g_fails > 0) {
        std::printf("FAILED: %d check(s) failed\n", g_fails);
        return 1;
    }
    std::printf("PASS: all bit-exact parity, special-value, determinism, and concurrency checks passed\n");
    return 0;
}
