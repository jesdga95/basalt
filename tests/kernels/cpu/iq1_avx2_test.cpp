// tests/kernels/cpu/iq1_avx2_test.cpp - bit-exact parity and microbenchmark for AVX2, AVX2+BMI2 and AVX-VNNI
// multi-token IQ1_S (19) and IQ1_M (29) expert rows against ggml-cpu's single-token vec_dot.
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/iq1_avx2.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"
#include "basalt/platform/clock.hpp"

#include "basalt/ggml/ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace basalt::kernels::cpu;

std::vector<uint8_t> fill_iq1_rows(ggml_type type, int rows, int cols, uint64_t seed) {
    const size_t rb = ggml_row_size(type, cols);
    const size_t bs = ggml_type_size(type);
    std::vector<uint8_t> buf((size_t) rows * rb);
    std::mt19937_64 rng(seed);
    size_t i = 0;
    for (; i + 8 <= buf.size(); i += 8) {
        const uint64_t v = rng();
        std::memcpy(buf.data() + i, &v, 8);
    }
    if (i < buf.size()) {
        const uint64_t v = rng();
        std::memcpy(buf.data() + i, &v, buf.size() - i);
    }
    // Set finite non-denormal signed FP16 superblock scales.
    for (int r = 0; r < rows; ++r) {
        uint8_t* rp = buf.data() + (size_t) r * rb;
        for (size_t b = 0; b + bs <= rb; b += bs) {
            const uint16_t sign = (uint16_t) ((rng() & 1) ? 0x8000u : 0x0000u);
            const uint16_t d = (uint16_t) (sign | 0x2800u | (rp[b] & 0xffu));
            if (type == GGML_TYPE_IQ1_S) {
                std::memcpy(rp + b, &d, 2);
            } else {
                // IQ1_M packs the 16-bit fp16 scale in the top 4 bits of each of the 4 scale words (bytes 48..55).
                uint16_t sc[4];
                std::memcpy(sc, rp + b + 48, 8);
                sc[0] = (uint16_t) ((sc[0] & 0x0fff) | ((d & 0x000f) << 12));
                sc[1] = (uint16_t) ((sc[1] & 0x0fff) | ((d & 0x00f0) << 8));
                sc[2] = (uint16_t) ((sc[2] & 0x0fff) | ((d & 0x0f00) << 4));
                sc[3] = (uint16_t) ((sc[3] & 0x0fff) | (d & 0xf000));
                std::memcpy(rp + b + 48, sc, 8);
            }
        }
    }
    return buf;
}

std::vector<std::vector<uint8_t>> quantize_q8k(int nt, int cols, uint32_t seed) {
    const auto* at = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    const size_t ab = ggml_row_size(GGML_TYPE_Q8_K, cols);
    std::vector<std::vector<uint8_t>> acts((size_t) nt, std::vector<uint8_t>(ab));
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> tmp((size_t) cols);
    for (int t = 0; t < nt; ++t) {
        for (float& v : tmp) v = nd(rng);
        at->from_float(tmp.data(), acts[(size_t) t].data(), cols);
    }
    return acts;
}

std::vector<float> dequant_q8k(const uint8_t* act, int cols) {
    std::vector<float> out((size_t) cols);
    const size_t bs = ggml_type_size(GGML_TYPE_Q8_K);
    for (int b = 0; b < cols / 256; ++b) {
        const uint8_t* p = act + (size_t) b * bs;
        float d;
        std::memcpy(&d, p, 4);
        const int8_t* qs = (const int8_t*) (p + 4);
        for (int j = 0; j < 256; ++j) out[(size_t) b * 256 + (size_t) j] = d * (float) qs[j];
    }
    return out;
}

using Iq1RowsFn = void (*)(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int);

int test_rows(const char* tag, Iq1RowsFn fn, ggml_type type, int rows, int cols, uint64_t seed,
              Iq1RowsFn base = nullptr) {
    const auto* tc = ggml_get_type_traits_cpu(type);
    const auto* qt = ggml_get_type_traits(type);
    const size_t rb = ggml_row_size(type, cols);
    const auto w = fill_iq1_rows(type, rows, cols, seed);
    constexpr int kMaxNt = 13;
    const auto acts = quantize_q8k(kMaxNt, cols, (uint32_t) seed + 100);
    const void* ap[kMaxNt];
    for (int t = 0; t < kMaxNt; ++t) ap[t] = acts[(size_t) t].data();

    std::vector<float> ref((size_t) kMaxNt * rows);
    for (int t = 0; t < kMaxNt; ++t)
        for (int r = 0; r < rows; ++r)
            tc->vec_dot(cols, &ref[(size_t) t * rows + r], 0, w.data() + (size_t) r * rb, 0, ap[t], 0, 1);

    int failures = 0;
    constexpr float kSentinel = -7654.25f;
    for (int nt : {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13}) {
        std::vector<float> got((size_t) kMaxNt * rows, kSentinel);
        float* op[kMaxNt];
        for (int t = 0; t < kMaxNt; ++t) op[t] = got.data() + (size_t) t * rows;
        const int r0 = 3, r1 = rows - 4;
        fn((int) type, w.data(), rb, cols, ap, nt, op, r0, r1);
        if (base) {
            std::vector<float> expected((size_t) kMaxNt * rows, kSentinel);
            float* expected_op[kMaxNt];
            for (int t = 0; t < kMaxNt; ++t) expected_op[t] = expected.data() + (size_t) t * rows;
            base((int) type, w.data(), rb, cols, ap, nt, expected_op, r0, r1);
            if (std::memcmp(got.data(), expected.data(), got.size() * sizeof(float)) != 0) {
                std::printf("FAIL %s[%s] rows=%d cols=%d nt=%d: differs from base\n", ggml_type_name(type), tag, rows,
                            cols, nt);
                ++failures;
            }
        }
        size_t diff = 0;
        for (int t = 0; t < kMaxNt; ++t) {
            for (int r = 0; r < rows; ++r) {
                const size_t idx = (size_t) t * rows + r;
                const float want = (t < nt && r >= r0 && r < r1) ? ref[idx] : kSentinel;
                if (std::memcmp(&got[idx], &want, sizeof(float)) != 0) ++diff;
            }
        }
        if (diff != 0) {
            std::printf("FAIL %s[%s] rows=%d cols=%d nt=%d: %zu diffs\n", ggml_type_name(type), tag, rows, cols, nt,
                        diff);
            ++failures;
        }
    }

    // Empty row-range no-op check (r0 >= r1).
    {
        std::vector<float> got((size_t) 4 * rows, kSentinel);
        float* op[4];
        for (int t = 0; t < 4; ++t) op[t] = got.data() + (size_t) t * rows;
        fn((int) type, w.data(), rb, cols, ap, 4, op, 5, 5);
        fn((int) type, w.data(), rb, cols, ap, 4, op, 7, 5);
        for (float v : got) {
            if (std::memcmp(&v, &kSentinel, sizeof(float)) != 0) {
                std::printf("FAIL %s[%s] empty range overwrote sentinel\n", ggml_type_name(type), tag);
                ++failures;
                break;
            }
        }
    }

    // Double-precision reference check against kernel output (dequantize weights and activations, accumulate in double).
    double max_abs = 0.0, max_rel = 0.0;
    {
        std::vector<float> got((size_t) 4 * rows);
        float* op[4];
        for (int t = 0; t < 4; ++t) op[t] = got.data() + (size_t) t * rows;
        fn((int) type, w.data(), rb, cols, ap, 4, op, 0, rows);
        std::vector<float> wf((size_t) cols);
        const auto a0 = dequant_q8k(acts[0].data(), cols);
        for (int r = 0; r < rows; ++r) {
            qt->to_float(w.data() + (size_t) r * rb, wf.data(), cols);
            double acc = 0.0;
            for (int c = 0; c < cols; ++c) acc += (double) wf[(size_t) c] * (double) a0[(size_t) c];
            const double err = std::fabs((double) got[(size_t) r] - acc);
            const double rel = err / std::max(1.0, std::fabs(acc));
            if (err > max_abs) max_abs = err;
            if (rel > max_rel) max_rel = rel;
        }
        if (max_rel > 1e-4) {
            std::printf("FAIL %s[%s] double ref cols=%d: max_abs=%.3e max_rel=%.3e\n", ggml_type_name(type), tag, cols,
                        max_abs, max_rel);
            ++failures;
        }
    }

    // Token-position invariance: reversing token order yields identical bits per token.
    {
        constexpr int kPermNt = 6;
        const void* rev_ap[kPermNt];
        for (int t = 0; t < kPermNt; ++t) rev_ap[t] = ap[kPermNt - 1 - t];
        std::vector<float> got((size_t) kPermNt * rows);
        float* op[kPermNt];
        for (int t = 0; t < kPermNt; ++t) op[t] = got.data() + (size_t) t * rows;
        fn((int) type, w.data(), rb, cols, rev_ap, kPermNt, op, 0, rows);
        size_t pos_diff = 0;
        for (int t = 0; t < kPermNt; ++t) {
            const int src_t = kPermNt - 1 - t;
            pos_diff += std::memcmp(op[t], ref.data() + (size_t) src_t * rows, (size_t) rows * sizeof(float)) != 0;
        }
        if (pos_diff != 0) {
            std::printf("FAIL %s[%s] position invariance cols=%d: %zu token diffs\n", ggml_type_name(type), tag, cols,
                        pos_diff);
            ++failures;
        }
    }

    if (cols == 2304) {
        std::printf("  %-6s [%-4s] cols=%d: bit-exact vs ggml (0 diffs, width+position invariant); vs double ref "
                    "max_abs=%.3e max_rel=%.3e\n",
                    ggml_type_name(type), tag, cols, max_abs, max_rel);
    }
    return failures;
}

int test_native_dispatch(ggml_type gu_type, ggml_type up_type, ggml_type d_type, int n_embd, int n_ff,
                         const SwiGlu& glu, uint64_t seed) {
    NativeFmt f{};
    std::string err;
    if (!native_fmt((int) gu_type, (int) d_type, n_embd, n_ff, f, err, glu.limit, (int) up_type)) {
        std::printf("FAIL native_fmt %s/%s/%s: %s\n", ggml_type_name(gu_type), ggml_type_name(up_type),
                    ggml_type_name(d_type), err.c_str());
        return 1;
    }
    f.gate_softcap = glu.gate_softcap;
    f.up_softcap = glu.up_softcap;
    f.gelu = glu.gelu;

    const auto wg = fill_iq1_rows(gu_type, n_ff, n_embd, seed);
    const auto wu = fill_iq1_rows(up_type, n_ff, n_embd, seed + 1);
    const auto wd = fill_iq1_rows(d_type, n_embd, n_ff, seed + 2);
    std::vector<uint8_t> blob(f.bytes, 0);
    std::memcpy(blob.data(), wg.data(), wg.size());
    std::memcpy(blob.data() + f.up_off, wu.data(), wu.size());
    std::memcpy(blob.data() + f.down_off, wd.data(), wd.size());

    const auto* tg = ggml_get_type_traits_cpu(gu_type);
    const auto* tu = ggml_get_type_traits_cpu(up_type);
    const auto* td = ggml_get_type_traits_cpu(d_type);

    constexpr int kNT = 6;
    const auto acts = quantize_q8k(kNT, n_embd, (uint32_t) seed + 10);
    const auto hqs = quantize_q8k(kNT, n_ff, (uint32_t) seed + 20);
    const void* ap[kNT];
    const void* hp[kNT];
    for (int t = 0; t < kNT; ++t) {
        ap[t] = acts[(size_t) t].data();
        hp[t] = hqs[(size_t) t].data();
    }

    std::vector<float> ref_ff((size_t) kNT * n_ff), ref_out((size_t) kNT * n_embd);
    for (int t = 0; t < kNT; ++t) {
        for (int r = 0; r < n_ff; ++r) {
            float g = 0.f, u = 0.f;
            tg->vec_dot(n_embd, &g, 0, blob.data() + (size_t) r * f.gu_row, 0, ap[t], 0, 1);
            tu->vec_dot(n_embd, &u, 0, blob.data() + f.up_off + (size_t) r * f.up_row, 0, ap[t], 0, 1);
            ref_ff[(size_t) t * n_ff + r] = swiglu(glu, g, u);
        }
        for (int r = 0; r < n_embd; ++r)
            td->vec_dot(n_ff, &ref_out[(size_t) t * n_embd + r], 0, blob.data() + f.down_off + (size_t) r * f.d_row, 0,
                        hp[t], 0, 1);
    }

    int failures = 0;
    for (int nt : {1, 2, 3, 4, 6}) {
        std::vector<float> got_ff((size_t) nt * n_ff), got_out((size_t) nt * n_embd);
        float* ffp[kNT];
        float* outp[kNT];
        for (int t = 0; t < nt; ++t) {
            ffp[t] = got_ff.data() + (size_t) t * n_ff;
            outp[t] = got_out.data() + (size_t) t * n_embd;
        }
        native_gu_rows(f, blob.data(), ap, nt, ffp, 0, n_ff);
        native_down_rows(f, blob.data(), hp, nt, outp, 0, n_embd);
        for (int t = 0; t < nt; ++t) {
            if (std::memcmp(ffp[t], ref_ff.data() + (size_t) t * n_ff, (size_t) n_ff * sizeof(float)) != 0) {
                std::printf("FAIL native_gu_rows %s/%s nt=%d t=%d\n", ggml_type_name(gu_type), ggml_type_name(up_type),
                            nt, t);
                ++failures;
            }
            if (std::memcmp(outp[t], ref_out.data() + (size_t) t * n_embd, (size_t) n_embd * sizeof(float)) != 0) {
                std::printf("FAIL native_down_rows %s nt=%d t=%d\n", ggml_type_name(d_type), nt, t);
                ++failures;
            }
        }
    }
    return failures;
}

void run_bench() {
    const bool vnni = cpu_avxvnni_ok();
    const int rows = 1024;
    const int cols = 5120;
    std::printf("\n=== AVX2 / AVX-VNNI Multi-Token IQ1_S / IQ1_M Microbench (rows=%d, cols=%d, 1 thread, median of 5) ===\n",
                rows, cols);
    const bool vnni_i8 = vnni && cpu_avxvnni_int8_ok();
    if (vnni_i8) {
        std::printf("%-8s %4s %10s %10s %10s %10s %10s %9s\n", "Format", "nt", "ggml_us", "avx_vnni", "vnni_int8",
                    "i8_GB/s", "vs_ggml", "vs_vnni");
    } else if (vnni) {
        std::printf("%-8s %4s %10s %10s %10s %10s %9s %9s\n", "Format", "nt", "ggml_us", "avx2_base", "avx_vnni",
                    "vnni_GB/s", "vs_ggml", "vs_base");
    } else {
        std::printf("%-8s %4s %10s %10s %10s %8s\n", "Format", "nt", "ggml_us", "avx2_base", "base_GB/s", "vs_ggml");
    }
    for (ggml_type type : {GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M}) {
        const auto* tc = ggml_get_type_traits_cpu(type);
        const size_t rb = ggml_row_size(type, cols);
        const double weight_bytes = (double) rows * (double) rb;
        const auto w = fill_iq1_rows(type, rows, cols, 9000 + (uint64_t) type);
        const auto acts = quantize_q8k(8, cols, 9500 + (uint32_t) type);
        const void* ap[8];
        for (int t = 0; t < 8; ++t) ap[t] = acts[(size_t) t].data();
        std::vector<float> out((size_t) 8 * rows);
        float* op[8];
        for (int t = 0; t < 8; ++t) op[t] = out.data() + (size_t) t * rows;

        for (int nt : {1, 2, 3, 4, 6, 8}) {
            const int reps = nt <= 2 ? 8 : 4;
            iq1_256_rows_base((int) type, w.data(), rb, cols, ap, nt, op, 0, rows);
            if (vnni) iq1_256_rows_vnni((int) type, w.data(), rb, cols, ap, nt, op, 0, rows);
            if (vnni_i8) iq1_256_rows_vnni_int8((int) type, w.data(), rb, cols, ap, nt, op, 0, rows);
            std::vector<double> g_us, b_us, v_us, i8_us;
            for (int trial = 0; trial < 5; ++trial) {
                auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < reps; ++it)
                    for (int r = 0; r < rows; ++r) {
                        const uint8_t* wr = w.data() + (size_t) r * rb;
                        for (int t = 0; t < nt; ++t) tc->vec_dot(cols, op[t] + r, 0, wr, 0, ap[t], 0, 1);
                    }
                auto t1 = std::chrono::steady_clock::now();
                for (int it = 0; it < reps; ++it)
                    iq1_256_rows_base((int) type, w.data(), rb, cols, ap, nt, op, 0, rows);
                auto t2 = std::chrono::steady_clock::now();
                g_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / reps);
                b_us.push_back(std::chrono::duration<double, std::micro>(t2 - t1).count() / reps);
                if (vnni) {
                    auto t3 = std::chrono::steady_clock::now();
                    for (int it = 0; it < reps; ++it)
                        iq1_256_rows_vnni((int) type, w.data(), rb, cols, ap, nt, op, 0, rows);
                    auto t4 = std::chrono::steady_clock::now();
                    v_us.push_back(std::chrono::duration<double, std::micro>(t4 - t3).count() / reps);
                }
                if (vnni_i8) {
                    auto t5 = std::chrono::steady_clock::now();
                    for (int it = 0; it < reps; ++it)
                        iq1_256_rows_vnni_int8((int) type, w.data(), rb, cols, ap, nt, op, 0, rows);
                    auto t6 = std::chrono::steady_clock::now();
                    i8_us.push_back(std::chrono::duration<double, std::micro>(t6 - t5).count() / reps);
                }
            }
            std::sort(g_us.begin(), g_us.end());
            std::sort(b_us.begin(), b_us.end());
            if (vnni_i8) {
                std::sort(v_us.begin(), v_us.end());
                std::sort(i8_us.begin(), i8_us.end());
                const double gbs = weight_bytes / (i8_us[2] * 1e3);
                std::printf("%-8s %4d %10.1f %10.1f %10.1f %10.2f %9.2fx %8.2fx\n", ggml_type_name(type), nt, g_us[2],
                            v_us[2], i8_us[2], gbs, g_us[2] / i8_us[2], v_us[2] / i8_us[2]);
            } else if (vnni) {
                std::sort(v_us.begin(), v_us.end());
                const double gbs = weight_bytes / (v_us[2] * 1e3);
                std::printf("%-8s %4d %10.1f %10.1f %10.1f %10.2f %8.2fx %8.2fx\n", ggml_type_name(type), nt, g_us[2],
                            b_us[2], v_us[2], gbs, g_us[2] / v_us[2], b_us[2] / v_us[2]);
            } else {
                const double gbs = weight_bytes / (b_us[2] * 1e3);
                std::printf("%-8s %4d %10.1f %10.1f %10.2f %7.2fx\n", ggml_type_name(type), nt, g_us[2], b_us[2], gbs,
                            g_us[2] / b_us[2]);
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    using namespace basalt::kernels::cpu;
    if (!cpu_avx2_ok()) {
        std::printf("iq1_avx2_test: AVX2 not present, skipped\n");
        return 77;
    }
    const bool vnni = cpu_avxvnni_ok();
    const bool vnni_i8 = vnni && cpu_avxvnni_int8_ok();
    const bool bmi2 = cpu_bmi2_fast_ok();
    std::printf("iq1_avx2_test: %s, AVX-VNNI %s, AVX-VNNI-INT8 %s, fast BMI2 %s\n", cpu_name().c_str(),
                vnni ? "yes" : "no", vnni_i8 ? "yes" : "no", bmi2 ? "yes" : "no");
    int failures = 0;
    for (ggml_type t : {GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M}) {
        failures += test_rows("base", iq1_256_rows_base, t, 37, 256, 100 + (uint64_t) t);
        failures += test_rows("base", iq1_256_rows_base, t, 29, 2304, 200 + (uint64_t) t);
        if (bmi2) {
            failures += test_rows("bmi2", iq1_256_rows_bmi2, t, 37, 256, 100 + (uint64_t) t, iq1_256_rows_base);
            failures += test_rows("bmi2", iq1_256_rows_bmi2, t, 29, 2304, 200 + (uint64_t) t, iq1_256_rows_base);
        }
        if (vnni) {
            failures += test_rows("vnni", iq1_256_rows_vnni, t, 37, 256, 100 + (uint64_t) t);
            failures += test_rows("vnni", iq1_256_rows_vnni, t, 29, 2304, 200 + (uint64_t) t);
        }
        if (vnni_i8) {
            failures += test_rows("vnni_i8", iq1_256_rows_vnni_int8, t, 37, 256, 100 + (uint64_t) t, iq1_256_rows_base);
            failures += test_rows("vnni_i8", iq1_256_rows_vnni_int8, t, 29, 2304, 200 + (uint64_t) t, iq1_256_rows_base);
        }
        failures += test_rows("disp", iq1_256_rows, t, 29, 2304, 250 + (uint64_t) t);
    }
    const SwiGlu glus[] = {
        {},
        {7.f, 0.f, 0.f, false},
        {0.f, 20.f, 20.f, false},
        {0.f, 0.f, 0.f, true},
    };
    failures += test_native_dispatch(GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_S, 512, 256, glus[1], 301);
    failures += test_native_dispatch(GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_S, 512, 256, glus[3], 305);
    failures += test_native_dispatch(GGML_TYPE_IQ1_M, GGML_TYPE_IQ1_M, GGML_TYPE_IQ1_M, 512, 256, glus[0], 302);
    failures += test_native_dispatch(GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ1_S, 512, 256, glus[2], 303);
    failures += test_native_dispatch(GGML_TYPE_IQ1_M, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, 512, 256, glus[3], 304);
    failures += test_native_dispatch(GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XXS, 512, 256, glus[0], 306);
    failures += test_native_dispatch(GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_S, 512, 256, glus[1], 307);
    failures += test_native_dispatch(GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XS, 512, 256, glus[0], 308);
    failures += test_native_dispatch(GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_S, 512, 256, glus[2], 309);

    std::printf("iq1_avx2_test: %d failures\n", failures);
    if (failures != 0) return 1;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--bench") == 0) run_bench();
    return 0;
}
