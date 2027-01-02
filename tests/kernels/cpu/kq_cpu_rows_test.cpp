// tests/kernels/cpu/kq_cpu_rows_test.cpp - bit-exact parity and microbenchmark for AVX2 / AVX-VNNI / AVX-512
// multi-token K-quant (Q2_K..Q6_K), IQ4_XS, Q5_0, Q5_1, and Q8_0 expert row kernels against ggml-cpu's single-token vec_dot.
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/kq_avx2.hpp"
#include "basalt/kernels/cpu/kq_avx512.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"
#include "basalt/platform/clock.hpp"

#include "basalt/ggml/ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace basalt::kernels::cpu;

using KqRowsFn = void (*)(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int);
using KqGuFn = void (*)(int, const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int);

std::vector<uint8_t> quantize_rows(ggml_type type, int rows, int cols, uint32_t seed) {
    const auto* qt = ggml_get_type_traits(type);
    const size_t rb = ggml_row_size(type, cols);
    std::vector<uint8_t> buf((size_t) rows * rb);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 0.5f);
    if (qt->from_float_ref == nullptr) {   // IQ4_XS has no reference quantizer here: random codes and scales, a small valid fp16 d
        for (uint8_t& b : buf) b = (uint8_t) (rng() >> 24);
        for (size_t b = 0; b < buf.size(); b += ggml_type_size(type)) {
            const uint16_t d = (uint16_t) (0x1400u + (rng() & 0xffu));
            std::memcpy(&buf[b], &d, 2);
        }
        return buf;
    }
    std::vector<float> tmp((size_t) cols);
    for (int r = 0; r < rows; ++r) {
        for (float& v : tmp) v = nd(rng);
        qt->from_float_ref(tmp.data(), buf.data() + (size_t) r * rb, cols);
    }
    return buf;
}

std::vector<std::vector<uint8_t>> quantize_acts(ggml_type act_type, int nt, int cols, uint32_t seed) {
    const auto* at = ggml_get_type_traits_cpu(act_type);
    const size_t ab = ggml_row_size(act_type, cols);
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

std::vector<float> dequant_act(ggml_type act_type, const uint8_t* act, int cols) {
    std::vector<float> out((size_t) cols);
    if (act_type == GGML_TYPE_Q8_0) {
        ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(act, out.data(), cols);
        return out;
    }
    if (act_type == GGML_TYPE_Q8_K) {
        // block_q8_K: float d (4 B), int8_t qs[256], int16_t bsums[16] -> 292 B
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
    // block_q8_1: half d (2 B), half s (2 B), int8_t qs[32] -> 36 B; dequant via Q8_0 (same layout without s)
    const size_t bs = ggml_type_size(GGML_TYPE_Q8_1);
    const size_t bs0 = ggml_type_size(GGML_TYPE_Q8_0);
    std::vector<uint8_t> tmp((size_t) (cols / 32) * bs0);
    for (int b = 0; b < cols / 32; ++b) {
        const uint8_t* p = act + (size_t) b * bs;
        uint8_t* q = tmp.data() + (size_t) b * bs0;
        std::memcpy(q, p, 2);
        std::memcpy(q + 2, p + 4, 32);
    }
    ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(tmp.data(), out.data(), cols);
    return out;
}

int test_rows_type(const char* tag, KqRowsFn fn, ggml_type type, int rows, int cols, uint32_t seed) {
    const auto* tc = ggml_get_type_traits_cpu(type);
    const auto* qt = ggml_get_type_traits(type);
    const size_t rb = ggml_row_size(type, cols);
    const auto w = quantize_rows(type, rows, cols, seed);
    constexpr int kMaxNt = 13;
    const auto acts = quantize_acts(tc->vec_dot_type, kMaxNt, cols, seed + 100);
    const void* ap[kMaxNt];
    for (int t = 0; t < kMaxNt; ++t) ap[t] = acts[(size_t) t].data();

    std::vector<float> ref((size_t) kMaxNt * rows);
    for (int t = 0; t < kMaxNt; ++t) {
        for (int r = 0; r < rows; ++r) {
            tc->vec_dot(cols, &ref[(size_t) t * rows + r], 0, w.data() + (size_t) r * rb, 0, ap[t], 0, 1);
        }
    }

    int failures = 0;
    constexpr float kSentinel = -9876.5f;
    const int nts[] = {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13};
    for (int nt : nts) {
        std::vector<float> got((size_t) kMaxNt * rows, kSentinel);
        float* op[kMaxNt];
        for (int t = 0; t < kMaxNt; ++t) op[t] = got.data() + (size_t) t * rows;
        // Odd span (rows=37 -> 31 rows) and even span (rows=29 -> 22 rows) exercise both R=2 pairs and odd tails.
        const int r0 = rows > 10 ? 3 : 0;
        const int r1 = rows > 10 ? (rows == 37 ? rows - 3 : rows - 4) : rows;
        fn((int) type, w.data(), rb, cols, ap, nt, op, r0, r1);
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

    // Small row-span check (r1 - r0 < 8) to cover the unpacked activation path alongside the packed path.
    for (int nt : {1, 2, 5, 8}) {
        std::vector<float> got((size_t) nt * rows, kSentinel);
        float* op[8];
        for (int t = 0; t < nt; ++t) op[t] = got.data() + (size_t) t * rows;
        const int r0 = 1, r1 = 4;
        fn((int) type, w.data(), rb, cols, ap, nt, op, r0, r1);
        size_t diff = 0;
        for (int t = 0; t < nt; ++t) {
            for (int r = 0; r < rows; ++r) {
                const size_t idx = (size_t) t * rows + r;
                const float want = (r >= r0 && r < r1) ? ref[idx] : kSentinel;
                if (std::memcmp(&got[idx], &want, sizeof(float)) != 0) ++diff;
            }
        }
        if (diff != 0) {
            std::printf("FAIL %s[%s] small span cols=%d nt=%d: %zu diffs\n", ggml_type_name(type), tag, cols, nt, diff);
            ++failures;
        }
    }

    // Double-precision reference check against kernel output (dequantize weights and activations, accumulate in double).
    // For Q5_1, block_q8_1 carries the pre-quantization block sum `s` for the `m` term, so its double reference
    // differs from pure quantized-activation `y_d * y_q` by activation quantization error (~1e-2).
    double max_abs = 0.0, max_rel = 0.0;
    {
        std::vector<float> got((size_t) 4 * rows);
        float* op[4];
        for (int t = 0; t < 4; ++t) op[t] = got.data() + (size_t) t * rows;
        fn((int) type, w.data(), rb, cols, ap, 4, op, 0, rows);
        std::vector<float> wf((size_t) cols);
        const auto a0 = dequant_act(tc->vec_dot_type, acts[0].data(), cols);
        for (int r = 0; r < rows; ++r) {
            qt->to_float(w.data() + (size_t) r * rb, wf.data(), cols);
            double acc = 0.0;
            for (int c = 0; c < cols; ++c) acc += (double) wf[(size_t) c] * (double) a0[(size_t) c];
            const double err = std::fabs((double) got[(size_t) r] - acc);
            const double rel = err / std::max(1.0, std::fabs(acc));
            if (err > max_abs) max_abs = err;
            if (rel > max_rel) max_rel = rel;
        }
        const double rel_tol = (type == GGML_TYPE_Q5_1) ? 5e-2 : 1e-4;
        if (max_rel > rel_tol) {
            std::printf("FAIL %s[%s] double ref cols=%d: max_abs=%.3e max_rel=%.3e\n", ggml_type_name(type), tag, cols,
                        max_abs, max_rel);
            ++failures;
        }
    }

    // Token-position invariance: reversing token order in the window yields identical bits per token.
    {
        constexpr int kPermNt = 8;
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

// All-zero or all-one Q3_K codes give -4 and +3. Exercise both signs of the four-byte dot
// and the signed scale (-32 / +31), including y = -128 where masked negation would wrap.
int test_q3_k_extremes(const char* tag, KqRowsFn fn) {
    constexpr int cols = 256, rows = 9;
    const size_t rb = ggml_row_size(GGML_TYPE_Q3_K, cols);
    std::vector<uint8_t> w(rows * rb, 0);
    const uint16_t one_h = 0x3c00u;
    for (int r = 0; r < rows; ++r) {
        uint8_t* row = w.data() + r * rb;
        // block_q3_K: hmask[32], qs[64], scales[12], d (2)
        std::memset(row, r & 1 ? 0xff : 0x00, 96);          // hmask + qs: all-1 -> q=7 (+3), all-0 -> q=0 (-4)
        std::memset(row + 96, r & 2 ? 0xff : 0x00, 12);     // scales: all-1 -> 63-32=+31, all-0 -> 0-32=-32
        std::memcpy(row + 108, &one_h, sizeof(one_h));
    }
    std::vector<uint8_t> act[2];
    const void* ap[8];
    float out[8][rows] = {};
    float* op[8];
    for (int t = 0; t < 2; ++t) {
        const int a = t ? 127 : -128;
        const float one = 1.f;
        act[t].resize(ggml_row_size(GGML_TYPE_Q8_K, cols));
        std::memcpy(act[t].data(), &one, sizeof(one));
        std::memset(act[t].data() + 4, a, cols);
        const int16_t sum = (int16_t) (16 * a);
        for (int j = 0; j < 16; ++j) std::memcpy(act[t].data() + 4 + cols + 2 * j, &sum, sizeof(sum));
    }
    for (int t = 0; t < 8; ++t) {
        ap[t] = act[t & 1].data();
        op[t] = out[t];
    }
    for (int span : {5, rows}) {
        for (int nt : {1, 2, 4, 8}) {
            std::memset(out, 0, sizeof(out));
            fn(GGML_TYPE_Q3_K, w.data(), rb, cols, ap, nt, op, 0, span);
            for (int t = 0; t < nt; ++t)
                for (int r = 0; r < span; ++r) {
                    const float want = (float) (cols * (r & 1 ? 3 : -4) * (r & 2 ? 31 : -32) * ((t & 1) ? 127 : -128));
                    if (out[t][r] != want) {
                        std::printf("FAIL q3_K[%s] span=%d nt=%d row=%d got %g expected %g\n", tag, span, nt, r,
                                    out[t][r], want);
                        return 1;
                    }
                }
        }
    }
    return 0;
}

// All-zero or all-one Q6_K codes give -32 and +31. Exercise both signs of the four-byte dot
// and the signed scale, including the largest possible positive partial sum, 4 * 32 * 128.
int test_q6_k_extremes(const char* tag, KqRowsFn fn) {
    constexpr int cols = 256, rows = 8;
    const size_t rb = ggml_row_size(GGML_TYPE_Q6_K, cols);
    std::vector<uint8_t> w(rows * rb);
    const uint16_t one_h = 0x3c00u;
    for (int r = 0; r < rows; ++r) {
        uint8_t* row = w.data() + r * rb;
        std::memset(row, r & 1 ? 255 : 0, 192);
        std::memset(row + 192, r & 2 ? 127 : 128, 16);
        std::memcpy(row + 208, &one_h, sizeof(one_h));
    }
    std::vector<uint8_t> act[2];
    const void* ap[8];
    float out[8][rows] = {};
    float* op[8];
    for (int t = 0; t < 2; ++t) {
        const int a = t ? 127 : -128;
        const float one = 1.f;
        act[t].resize(ggml_row_size(GGML_TYPE_Q8_K, cols));
        std::memcpy(act[t].data(), &one, sizeof(one));
        std::memset(act[t].data() + 4, a, cols);
        const int16_t sum = (int16_t) (16 * a);
        for (int j = 0; j < 16; ++j) std::memcpy(act[t].data() + 4 + cols + 2 * j, &sum, sizeof(sum));
    }
    for (int t = 0; t < 8; ++t) {
        ap[t] = act[t & 1].data();
        op[t] = out[t];
    }
    for (int span : {4, rows}) {
        for (int nt : {1, 2, 8}) {
            std::memset(out, 0, sizeof(out));
            fn(GGML_TYPE_Q6_K, w.data(), rb, cols, ap, nt, op, 0, span);
            for (int t = 0; t < nt; ++t)
                for (int r = 0; r < span; ++r) {
                    const float want = (float) (cols * (r & 1 ? 31 : -32) * (r & 2 ? 127 : -128) * ((t & 1) ? 127 : -128));
                    if (out[t][r] != want) {
                        std::printf("FAIL q6_K[%s] span=%d nt=%d row=%d got %g expected %g\n", tag, span, nt, r, out[t][r],
                                    want);
                        return 1;
                    }
                }
        }
    }
    return 0;
}

// Extreme int8 saturation boundary check: Q8_0 with -128 weights and -128/+127 activations.
// Note: when BOTH operands are -128, AVX2 vpsignb(-128, -128) wraps to -128 (producing -16384), whereas
// AVX-VNNI-INT8 vpdpbssd computes exact signed (-128)*(-128) = +16384. For quantized activations in [-127, 127],
// all rungs are bit-exact against ggml.
int test_q8_0_extremes(const char* tag, KqRowsFn fn, bool exact_i8 = false) {
    const auto* tc = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    const int cols = 256, rows = 5, nt = 4;
    const size_t rb = ggml_row_size(GGML_TYPE_Q8_0, cols);
    const size_t bs = ggml_type_size(GGML_TYPE_Q8_0);
    std::vector<uint8_t> w((size_t) rows * rb, 0);
    std::vector<std::vector<uint8_t>> acts((size_t) nt, std::vector<uint8_t>(rb, 0));
    const uint16_t one_h = 0x3c00u;   // fp16 1.0
    const int8_t patterns[4] = {-128, 127, -127, 0};
    const int8_t patterns_act[4] = {-127, 127, -1, 0};
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < cols / 32; ++b) {
            uint8_t* p = w.data() + (size_t) r * rb + (size_t) b * bs;
            std::memcpy(p, &one_h, 2);
            std::memset(p + 2, (uint8_t) patterns[(r + b) & 3], 32);
        }
    }
    auto run_case = [&](const int8_t act_pat[4], bool use_exact_ref, const char* label) -> int {
        for (int t = 0; t < nt; ++t) {
            for (int b = 0; b < cols / 32; ++b) {
                uint8_t* p = acts[(size_t) t].data() + (size_t) b * bs;
                std::memcpy(p, &one_h, 2);
                for (int j = 0; j < 32; ++j) p[2 + j] = (uint8_t) act_pat[(t + b + j) & 3];
            }
        }
        const void* ap[4] = {acts[0].data(), acts[1].data(), acts[2].data(), acts[3].data()};
        std::vector<float> ref((size_t) nt * rows), got((size_t) nt * rows);
        float* op[4];
        for (int t = 0; t < nt; ++t) {
            op[t] = got.data() + (size_t) t * rows;
            for (int r = 0; r < rows; ++r) {
                if (!use_exact_ref) {
                    tc->vec_dot(cols, &ref[(size_t) t * rows + r], 0, w.data() + (size_t) r * rb, 0, ap[t], 0, 1);
                } else {
                    float acc = 0.0f;
                    for (int b = 0; b < cols / 32; ++b) {
                        const int8_t* wx = (const int8_t*) (w.data() + (size_t) r * rb + (size_t) b * bs + 2);
                        const int8_t* wy = (const int8_t*) (acts[(size_t) t].data() + (size_t) b * bs + 2);
                        int32_t s = 0;
                        for (int j = 0; j < 32; ++j) s += (int32_t) wx[j] * (int32_t) wy[j];
                        acc += (float) s;
                    }
                    ref[(size_t) t * rows + r] = acc;
                }
            }
        }
        fn((int) GGML_TYPE_Q8_0, w.data(), rb, cols, ap, nt, op, 0, rows);
        if (std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)) != 0) {
            std::printf("FAIL q8_0[%s] extreme int8 boundary mismatch (%s)\n", tag, label);
            return 1;
        }
        std::printf("  q8_0   [%-9s] extremes (%s): PASS\n", tag, label);
        return 0;
    };
    if (!exact_i8) return run_case(patterns, false, "ggml");
    return run_case(patterns_act, false, "act[-127..127]") + run_case(patterns, true, "exact-128x-128");
}

// Every code and scale bit set, clear or random, against saturating activations: the widest sums each format can reach.
int test_kq512_extremes(ggml_type type) {
    const auto* tc = ggml_get_type_traits_cpu(type);
    const int cols = 512, rows = 9, nt = 4;
    const size_t rb = ggml_row_size(type, cols), bs = ggml_type_size(type);
    const size_t d_at = type == GGML_TYPE_Q2_K ? bs - 4 : (type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K) ? bs - 2 : 0;
    const bool has_dmin = type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K;
    std::mt19937 rng(77 + (uint32_t) type);
    std::vector<uint8_t> w((size_t) rows * rb);
    for (int r = 0; r < rows; ++r)
        for (size_t i = 0; i < rb; ++i) w[(size_t) r * rb + i] = r % 3 == 0 ? 0xff : r % 3 == 1 ? 0 : (uint8_t) (rng() >> 24);
    const uint16_t d = 0x2e66u, dmin = 0x2a00u;
    for (size_t b = 0; b < w.size(); b += bs) {
        std::memcpy(&w[b + d_at], &d, 2);
        if (has_dmin) std::memcpy(&w[b + d_at + 2], &dmin, 2);
    }
    std::vector<std::vector<uint8_t>> acts((size_t) nt, std::vector<uint8_t>(ggml_row_size(GGML_TYPE_Q8_K, cols)));
    std::vector<float> x((size_t) cols);
    const void* ap[4];
    for (int t = 0; t < nt; ++t) {
        for (int c = 0; c < cols; ++c) x[(size_t) c] = t == 0 ? 1.f : t == 1 ? -1.f : t == 2 ? (c & 1 ? 1.f : -1.f) : ((rng() & 1) ? 1.f : -1.f);
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x.data(), acts[(size_t) t].data(), cols);
        ap[t] = acts[(size_t) t].data();
    }
    std::vector<float> ref((size_t) nt * rows), got((size_t) nt * rows);
    float* op[4];
    for (int t = 0; t < nt; ++t) {
        op[t] = got.data() + (size_t) t * rows;
        for (int r = 0; r < rows; ++r)
            tc->vec_dot(cols, &ref[(size_t) t * rows + r], 0, w.data() + (size_t) r * rb, 0, ap[t], 0, 1);
    }
    kq512_rows((int) type, w.data(), rb, cols, ap, nt, op, 0, rows);
    if (std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)) != 0) {
        std::printf("FAIL %s[avx512] extreme code mismatch\n", ggml_type_name(type));
        return 1;
    }
    return 0;
}

int test_kq256_gu(const char* tag, KqGuFn fn, ggml_type type, int rows, int cols, uint32_t seed) {
    const auto* tc = ggml_get_type_traits_cpu(type);
    const size_t rb = ggml_row_size(type, cols);
    const auto wg = quantize_rows(type, rows, cols, seed);
    const auto wu = quantize_rows(type, rows, cols, seed + 17);
    std::vector<uint8_t> blob(wg.size() + wu.size());
    std::memcpy(blob.data(), wg.data(), wg.size());
    std::memcpy(blob.data() + wg.size(), wu.data(), wu.size());

    constexpr int kMaxNt = 10;
    const auto acts = quantize_acts(tc->vec_dot_type, kMaxNt, cols, seed + 200);
    const void* ap[kMaxNt];
    for (int t = 0; t < kMaxNt; ++t) ap[t] = acts[(size_t) t].data();

    std::vector<float> ref((size_t) kMaxNt * rows);
    for (int t = 0; t < kMaxNt; ++t) {
        for (int r = 0; r < rows; ++r) {
            float g = 0.f, u = 0.f;
            tc->vec_dot(cols, &g, 0, blob.data() + (size_t) r * rb, 0, ap[t], 0, 1);
            tc->vec_dot(cols, &u, 0, blob.data() + wg.size() + (size_t) r * rb, 0, ap[t], 0, 1);
            ref[(size_t) t * rows + r] = (g / (1.f + std::exp(-g))) * u;
        }
    }

    int failures = 0;
    constexpr float kSentinel = -4321.25f;
    for (int nt : {0, 1, 2, 4, 5, 7, 8, 10}) {
        std::vector<float> got((size_t) kMaxNt * rows, kSentinel);
        float* op[kMaxNt];
        for (int t = 0; t < kMaxNt; ++t) op[t] = got.data() + (size_t) t * rows;
        const int r0 = 2, r1 = rows - 3;
        fn((int) type, blob.data(), rb, wg.size(), cols, ap, nt, op, r0, r1);
        size_t diff = 0;
        for (int t = 0; t < kMaxNt; ++t) {
            for (int r = 0; r < rows; ++r) {
                const size_t idx = (size_t) t * rows + r;
                const float want = (t < nt && r >= r0 && r < r1) ? ref[idx] : kSentinel;
                if (std::memcmp(&got[idx], &want, sizeof(float)) != 0) ++diff;
            }
        }
        if (diff != 0) {
            std::printf("FAIL kq256_gu_rows[%s] %s rows=%d cols=%d nt=%d: %zu diffs\n", tag, ggml_type_name(type), rows,
                        cols, nt, diff);
            ++failures;
        }
    }
    return failures;
}

int test_native_dispatch(ggml_type gu_type, ggml_type up_type, ggml_type d_type, int n_embd, int n_ff,
                         const SwiGlu& glu, uint32_t seed) {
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

    const auto wg = quantize_rows(gu_type, n_ff, n_embd, seed);
    const auto wu = quantize_rows(up_type, n_ff, n_embd, seed + 1);
    const auto wd = quantize_rows(d_type, n_embd, n_ff, seed + 2);
    std::vector<uint8_t> blob(f.bytes, 0);
    std::memcpy(blob.data(), wg.data(), wg.size());
    std::memcpy(blob.data() + f.up_off, wu.data(), wu.size());
    std::memcpy(blob.data() + f.down_off, wd.data(), wd.size());
    const bool has_nvfp4 = gu_type == GGML_TYPE_NVFP4 || up_type == GGML_TYPE_NVFP4 || d_type == GGML_TYPE_NVFP4;
    if (has_nvfp4 && f.tail < 12) {
        std::printf("FAIL native_fmt %s/%s/%s expected NVFP4 scale tail >= 12, got %zu\n", ggml_type_name(gu_type),
                    ggml_type_name(up_type), ggml_type_name(d_type), f.tail);
        return 1;
    }
    const float sg = 2.25f, su = 0.75f, sd = 1.75f;
    if (f.tail >= 12) {
        std::memcpy(blob.data() + f.bytes - f.tail, &sg, 4);
        std::memcpy(blob.data() + f.bytes - f.tail + 4, &su, 4);
        std::memcpy(blob.data() + f.bytes - f.tail + 8, &sd, 4);
    }

    const auto* tg = ggml_get_type_traits_cpu(gu_type);
    const auto* tu = ggml_get_type_traits_cpu(up_type);
    const auto* td = ggml_get_type_traits_cpu(d_type);

    constexpr int kNT = 8;
    const auto acts = quantize_acts((ggml_type) f.gu_act, kNT, n_embd, seed + 10);
    const auto hqs = quantize_acts((ggml_type) f.d_act, kNT, n_ff, seed + 20);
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
            if (gu_type == GGML_TYPE_NVFP4) g *= sg;
            if (up_type == GGML_TYPE_NVFP4) u *= su;
            ref_ff[(size_t) t * n_ff + r] = swiglu(glu, g, u);
        }
        for (int r = 0; r < n_embd; ++r) {
            float d = 0.f;
            td->vec_dot(n_ff, &d, 0, blob.data() + f.down_off + (size_t) r * f.d_row, 0, hp[t], 0, 1);
            if (d_type == GGML_TYPE_NVFP4) d *= sd;
            ref_out[(size_t) t * n_embd + r] = d;
        }
    }

    const auto match_vec = [](const float* got, const float* ref, int n, bool exact) -> bool {
        if (exact) return std::memcmp(got, ref, (size_t) n * sizeof(float)) == 0;
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(got[i]) || std::fabs(got[i] - ref[i]) > 1e-4f * (1.f + std::fabs(ref[i]))) return false;
        }
        return true;
    };
    const bool gu_exact = gu_type != GGML_TYPE_NVFP4 && up_type != GGML_TYPE_NVFP4;
    const bool d_exact = d_type != GGML_TYPE_NVFP4;
    int failures = 0;
    for (int nt : {1, 2, 3, 4, 5, 6, 7, 8}) {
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
            if (!match_vec(ffp[t], ref_ff.data() + (size_t) t * n_ff, n_ff, gu_exact)) {
                std::printf("FAIL native_gu_rows %s/%s nt=%d t=%d\n", ggml_type_name(gu_type), ggml_type_name(up_type),
                            nt, t);
                ++failures;
            }
            if (!match_vec(outp[t], ref_out.data() + (size_t) t * n_embd, n_embd, d_exact)) {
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
    std::printf("\n=== AVX2 / AVX-VNNI Multi-Token K-Quant / Q5_0 / Q5_1 / Q8_0 Microbench (rows=%d, cols=%d, 1 thread, median of 5) ===\n",
                rows, cols);
    if (vnni) {
        std::printf("%-8s %4s %10s %10s %10s %10s %9s %9s\n", "Format", "nt", "ggml_us", "avx2_base", "avx_vnni",
                    "vnni_GB/s", "vs_ggml", "vs_base");
    } else {
        std::printf("%-8s %4s %10s %10s %10s %8s\n", "Format", "nt", "ggml_us", "avx2_base", "base_GB/s", "vs_ggml");
    }
    const ggml_type types[] = {GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
                               GGML_TYPE_Q6_K, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0};
    for (ggml_type type : types) {
        const auto* tc = ggml_get_type_traits_cpu(type);
        const size_t rb = ggml_row_size(type, cols);
        const double weight_bytes = (double) rows * (double) rb;
        const auto w = quantize_rows(type, rows, cols, 1000 + (uint32_t) type);
        const auto acts = quantize_acts(tc->vec_dot_type, 8, cols, 2000 + (uint32_t) type);
        const void* ap[8];
        for (int t = 0; t < 8; ++t) ap[t] = acts[(size_t) t].data();
        std::vector<float> out((size_t) 8 * rows);
        float* op[8];
        for (int t = 0; t < 8; ++t) op[t] = out.data() + (size_t) t * rows;

        for (int nt : {1, 2, 3, 4, 5, 6, 7, 8}) {
            const int reps = nt <= 2 ? 8 : 4;
            kq256_rows_base((int) type, w.data(), rb, cols, ap, nt, op, 0, rows);
            if (vnni) kq256_rows_vnni((int) type, w.data(), rb, cols, ap, nt, op, 0, rows);
            std::vector<double> g_us, b_us, v_us;
            for (int trial = 0; trial < 5; ++trial) {
                auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < reps; ++it) {
                    for (int r = 0; r < rows; ++r) {
                        const uint8_t* wr = w.data() + (size_t) r * rb;
                        for (int t = 0; t < nt; ++t) tc->vec_dot(cols, op[t] + r, 0, wr, 0, ap[t], 0, 1);
                    }
                }
                auto t1 = std::chrono::steady_clock::now();
                for (int it = 0; it < reps; ++it) {
                    kq256_rows_base((int) type, w.data(), rb, cols, ap, nt, op, 0, rows);
                }
                auto t2 = std::chrono::steady_clock::now();
                g_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / reps);
                b_us.push_back(std::chrono::duration<double, std::micro>(t2 - t1).count() / reps);
                if (vnni) {
                    auto t3 = std::chrono::steady_clock::now();
                    for (int it = 0; it < reps; ++it) {
                        kq256_rows_vnni((int) type, w.data(), rb, cols, ap, nt, op, 0, rows);
                    }
                    auto t4 = std::chrono::steady_clock::now();
                    v_us.push_back(std::chrono::duration<double, std::micro>(t4 - t3).count() / reps);
                }
            }
            std::sort(g_us.begin(), g_us.end());
            std::sort(b_us.begin(), b_us.end());
            if (vnni) {
                std::sort(v_us.begin(), v_us.end());
                const double gbs = weight_bytes / (v_us[2] * 1e3);
                std::printf("%-8s %4d %10.1f %10.1f %10.1f %10.2f %8.2fx %8.2fx\n", ggml_type_name(type), nt, g_us[2],
                            b_us[2], v_us[2], gbs, g_us[2] / v_us[2], b_us[2] / v_us[2]);
            } else {
                const double gbs = weight_bytes / (b_us[2] * 1e3);
                std::printf("%-8s %4d %10.1f %10.1f %10.2f %7.2fx\n", ggml_type_name(type), nt, g_us[2], b_us[2], gbs,
                            g_us[2] / b_us[2]);
            }
            if (vnni && cpu_avxvnni_int8_ok() &&
                (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q3_K)) {
                std::vector<double> vi8_us;
                for (int trial = 0; trial < 5; ++trial) {
                    auto t0 = std::chrono::steady_clock::now();
                    for (int it = 0; it < reps; ++it)
                        kq256_rows_vnni_int8((int) type, w.data(), rb, cols, ap, nt, op, 0, rows);
                    auto t1 = std::chrono::steady_clock::now();
                    vi8_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / reps);
                }
                std::sort(vi8_us.begin(), vi8_us.end());
                const double gbs8 = weight_bytes / (vi8_us[2] * 1e3);
                const double ref_us = vnni ? v_us[2] : b_us[2];
                std::printf("  -> %-5s vnni_int8 nt=%d: %.1f us (%.2f GB/s, %.2fx vs %s)\n", ggml_type_name(type), nt,
                            vi8_us[2], gbs8, ref_us / vi8_us[2], vnni ? "vnni" : "base");
            }
        }
    }
}

// The AVX-512 rows against what an AVX-512 CPU ran before them: the ggml dot at one token and for IQ4_XS, else the
// AVX2 / AVX-VNNI rows this CPU dispatches to.  `rows` x `cols` stays in L2.
void run_bench_512() {
    const int rows = 64, cols = 2560;
    std::printf("\n=== AVX-512 rows (rows=%d, cols=%d, in cache, 1 thread, best of 400) ===\n", rows, cols);
    std::printf("%-8s %3s %9s %9s %9s %11s %8s %9s\n", "Format", "nt", "ggml_us", "avx2_us", "avx512_us", "avx512_GB/s", "vs_ggml",
                "vs_avx2");
    for (ggml_type type : {GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS}) {
        const auto* tc = ggml_get_type_traits_cpu(type);
        const size_t rb = ggml_row_size(type, cols);
        const auto w = quantize_rows(type, rows, cols, 1000 + (uint32_t) type);
        const auto acts = quantize_acts(tc->vec_dot_type, 8, cols, 2000 + (uint32_t) type);
        const void* ap[8];
        float* op[8];
        std::vector<float> out((size_t) 8 * rows);
        for (int t = 0; t < 8; ++t) {
            ap[t] = acts[(size_t) t].data();
            op[t] = out.data() + (size_t) t * rows;
        }
        const auto best_us = [](auto&& fn) {
            double best = 1e30;
            for (int i = 0; i < 400; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                fn();
                best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            }
            return best;
        };
        for (int nt : {1, 2, 3, 4, 8}) {
            const double g = best_us([&] {
                for (int r = 0; r < rows; ++r)
                    for (int t = 0; t < nt; ++t) tc->vec_dot(cols, op[t] + r, 0, w.data() + (size_t) r * rb, 0, ap[t], 0, 1);
            });
            const double a = kq256_supported((int) type)
                                 ? best_us([&] { kq256_rows((int) type, w.data(), rb, cols, ap, nt, op, 0, rows); }) : 0.0;
            const double z = best_us([&] { kq512_rows((int) type, w.data(), rb, cols, ap, nt, op, 0, rows); });
            std::printf("%-8s %3d %9.2f ", ggml_type_name(type), nt, g);
            if (a > 0.0) std::printf("%9.2f", a);
            else std::printf("%9s", "-");
            std::printf(" %9.2f %11.2f %7.2fx", z, (double) rows * (double) rb / (z * 1e3), g / z);
            if (a > 0.0) std::printf(" %8.2fx\n", a / z);
            else std::printf(" %9s\n", "-");
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    using namespace basalt::kernels::cpu;
    if (!cpu_avx2_ok()) {
        std::printf("kq_cpu_rows_test: AVX2 not present, skipped\n");
        return 77;
    }
    const bool vnni = cpu_avxvnni_ok(), vnni8 = vnni && cpu_avxvnni_int8_ok(), avx512 = cpu_avx512_ok();
    std::printf("kq_cpu_rows_test: %s, AVX-VNNI %s, AVX-VNNI-INT8 %s, AVX-512 %s\n", cpu_name().c_str(),
                vnni ? "yes" : "no", vnni8 ? "yes" : "no", avx512 ? "yes" : "no (its rows not checked)");
    std::printf("  direct functions: kq256_rows_base, kq256_gu_rows_base%s%s%s\n",
                vnni ? ", kq256_rows_vnni, kq256_gu_rows_vnni" : "",
                vnni8 ? ", kq256_rows_vnni_int8 (Q8_0/Q5_0/Q6_K), kq256_gu_rows_vnni_int8 (Q8_0/Q5_0/Q6_K)" : "",
                avx512 ? ", kq512_rows" : "");
    std::printf("  dispatched kq256_rows/kq256_gu_rows: Q8_0/Q5_0/multi-token Q6_K -> %s, remaining K-quants -> %s\n",
                vnni8 ? "vnni_int8" : (vnni ? "vnni" : "base"),
                vnni ? "vnni" : "base");

    int failures = 0;
    const ggml_type types[] = {GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
                               GGML_TYPE_Q6_K, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0};
    for (ggml_type t : types) {
        if (!kq256_supported((int) t)) {
            std::printf("FAIL kq256_supported(%s) == false\n", ggml_type_name(t));
            ++failures;
        }
        failures += test_rows_type("base", kq256_rows_base, t, 37, 256, 10 + (uint32_t) t);
        failures += test_rows_type("base", kq256_rows_base, t, 29, 2304, 50 + (uint32_t) t);
        if (vnni) {
            failures += test_rows_type("vnni", kq256_rows_vnni, t, 37, 256, 10 + (uint32_t) t);
            failures += test_rows_type("vnni", kq256_rows_vnni, t, 29, 2304, 50 + (uint32_t) t);
        }
        if (vnni8 && (t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q5_0 || t == GGML_TYPE_Q6_K || t == GGML_TYPE_Q3_K)) {
            failures += test_rows_type("vnni_int8", kq256_rows_vnni_int8, t, 37, 256, 10 + (uint32_t) t);
            failures += test_rows_type("vnni_int8", kq256_rows_vnni_int8, t, 29, 2304, 50 + (uint32_t) t);
        }
        if (vnni8 && (t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q5_0)) {
            failures += test_rows_type("vnni_int8", kq256_rows_vnni_int8, t, 17, 64, 60 + (uint32_t) t);
            failures += test_rows_type("vnni_int8", kq256_rows_vnni_int8, t, 19, 640, 65 + (uint32_t) t);
        }
        failures += test_rows_type("disp", kq256_rows, t, 29, 2304, 70 + (uint32_t) t);
    }

    // the AVX-512 rows, on the CPUs that have them
    const ggml_type types512[] = {GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS};
    for (ggml_type t : types512) {
        if (!avx512) break;
        if (!kq512_supported((int) t)) {
            std::printf("FAIL kq512_supported(%s) == false\n", ggml_type_name(t));
            ++failures;
        }
        failures += test_rows_type("avx512", kq512_rows, t, 37, 256, 10 + (uint32_t) t);
        failures += test_rows_type("avx512", kq512_rows, t, 29, 2304, 50 + (uint32_t) t);
        failures += test_kq512_extremes(t);
    }

    failures += test_q3_k_extremes("base", kq256_rows_base);
    if (vnni) failures += test_q3_k_extremes("vnni", kq256_rows_vnni);
    if (vnni8) failures += test_q3_k_extremes("vnni_int8", kq256_rows_vnni_int8);
    failures += test_q3_k_extremes("disp", kq256_rows);
    if (avx512) failures += test_q3_k_extremes("avx512", kq512_rows);

    failures += test_q6_k_extremes("base", kq256_rows_base);
    if (vnni) failures += test_q6_k_extremes("vnni", kq256_rows_vnni);
    if (vnni8) failures += test_q6_k_extremes("vnni_int8", kq256_rows_vnni_int8);
    failures += test_q6_k_extremes("disp", kq256_rows);
    if (avx512) failures += test_q6_k_extremes("avx512", kq512_rows);
    for (int cols : {4096, 4352}) {  // nb=16 (16*8=128 exact cap) and nb=17 (17*8=136 fallback)
        failures += test_rows_type("base", kq256_rows_base, GGML_TYPE_Q6_K, 29, cols, 90 + (uint32_t) cols);
        if (vnni) failures += test_rows_type("vnni", kq256_rows_vnni, GGML_TYPE_Q6_K, 29, cols, 90 + (uint32_t) cols);
        failures += test_rows_type("disp", kq256_rows, GGML_TYPE_Q6_K, 29, cols, 90 + (uint32_t) cols);
    }

    failures += test_q8_0_extremes("base", kq256_rows_base);
    if (vnni) failures += test_q8_0_extremes("vnni", kq256_rows_vnni);
    if (vnni8) failures += test_q8_0_extremes("vnni_int8", kq256_rows_vnni_int8, true);
    failures += test_q8_0_extremes("disp", kq256_rows, vnni8);

    // Plain kq256_gu_rows check on all 8 uniform formats across base, vnni, vnni_int8, and dispatched paths
    for (ggml_type t : types) {
        failures += test_kq256_gu("base", kq256_gu_rows_base, t, 25, 512, 300 + (uint32_t) t);
        if (vnni) failures += test_kq256_gu("vnni", kq256_gu_rows_vnni, t, 25, 512, 300 + (uint32_t) t);
        if (vnni8 && (t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q5_0 || t == GGML_TYPE_Q6_K || t == GGML_TYPE_Q3_K))
            failures += test_kq256_gu("vnni_int8", kq256_gu_rows_vnni_int8, t, 25, 512, 300 + (uint32_t) t);
        failures += test_kq256_gu("disp", kq256_gu_rows, t, 25, 512, 350 + (uint32_t) t);
    }

    // End-to-end native_gu_rows / native_down_rows dispatch parity across all 4 SwiGLU/GELU variants and mixed pairs
    const SwiGlu glus[] = {
        {},
        {7.f, 0.f, 0.f, false},
        {0.f, 20.f, 20.f, false},
        {0.f, 0.f, 0.f, true},
    };
    for (int gi = 0; gi < 4; ++gi) {
        failures += test_native_dispatch(GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, 512, 256, glus[gi], 400 + (uint32_t) gi);
        failures += test_native_dispatch(GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q5_K, 512, 256, glus[gi], 410 + (uint32_t) gi);
        failures += test_native_dispatch(GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, 512, 256, glus[gi], 420 + (uint32_t) gi);
        failures += test_native_dispatch(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 512, 256, glus[gi], 430 + (uint32_t) gi);
        failures += test_native_dispatch(GGML_TYPE_Q5_0, GGML_TYPE_Q5_0, GGML_TYPE_Q5_0, 512, 256, glus[gi], 440 + (uint32_t) gi);
        failures += test_native_dispatch(GGML_TYPE_Q5_1, GGML_TYPE_Q5_1, GGML_TYPE_Q5_1, 512, 256, glus[gi], 450 + (uint32_t) gi);
        failures += test_native_dispatch(GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, GGML_TYPE_Q8_0, 512, 256, glus[gi], 460 + (uint32_t) gi);
        failures += test_native_dispatch(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_NVFP4, 512, 256, glus[gi], 470 + (uint32_t) gi);
        if (!avx512) continue;   // IQ4_XS on AVX2 CPUs is iq_avx2_test's
        failures += test_native_dispatch(GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_XS, 512, 256, glus[gi], 480 + (uint32_t) gi);
        failures += test_native_dispatch(GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, 512, 256, glus[gi], 490 + (uint32_t) gi);
    }

    std::printf("kq_cpu_rows_test: %d failures\n", failures);
    if (failures != 0) return 1;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) run_bench();
        if (std::strcmp(argv[i], "--bench-avx512") == 0 && avx512) run_bench_512();
    }
    return 0;
}
