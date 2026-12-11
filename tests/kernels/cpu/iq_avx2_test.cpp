// tests/kernels/cpu/iq_avx2_test.cpp - the AVX2 i-quant and Q2_0 rows: the `madd`+`add` build against the AVX-VNNI build,
// and both against a plain double-precision reference.
//
//     build/iq_avx2_test [--bench]
//
// The two builds must agree to the bit (the VNNI instructions are the same arithmetic in one step): gate/up rows of
// IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S and IQ4_XS, the plain dot rows, and the IQ4_NL and Q2_0 down rows, on random
// weights and activations with the model's row geometry, 1 to 8 tokens, plus weights and activations pinned to their
// extreme codes.  The down rows must also not depend on the number of tokens in a call or on the row range.
// IQ3_S, IQ3_XXS and IQ2_S also run with their grid rows gathered (iq256_gu_rows_mode 1), on both builds, bitwise
// against mode 0.
// The reference dequantizes the weights and the activation and sums in double; its error is reported (the float order of
// the kernels differs from it by rounding only). On a CPU without AVX-VNNI the base build is checked against the
// reference alone. Every build's gate/up and dot rows must also hash to the values frozen from the kernels (the decode
// may change, the bits may not), on a fixture made from the raw generator output only, so it is the same on every
// standard library. The AVX-512 quantizer must match to the bit and its Q2_0 rows to rounding, where the CPU has them. A token's rows must not depend on how many tokens share the call. `--print` prints the hashes,
// `--bench` one row range per format on each build.
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/iq_avx2.hpp"
#include "basalt/kernels/cpu/iq_avx512.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace cpu = basalt::kernels::cpu;

namespace {

constexpr int H = cpu::H, FF = cpu::FF, MAXT = cpu::MAXT;

// Random bytes with a valid small fp16 scale at the start of each block; mode 1 pins every code to its extreme.
void fill(std::vector<uint8_t>& v, int type, uint64_t seed, int mode) {
    std::mt19937_64 rng(seed);
    for (size_t i = 0; i + 8 <= v.size(); i += 8) {
        const uint64_t x = mode == 1 ? ~0ull : rng();
        std::memcpy(v.data() + i, &x, 8);
    }
    const size_t bs = ggml_type_size((ggml_type) type);
    for (size_t b = 0; b + bs <= v.size(); b += bs) {
        const uint16_t d = (uint16_t) (0x2800 + (v[b] & 0xff));
        std::memcpy(&v[b], &d, 2);
    }
}

struct Stats {
    double max_abs = 0, max_rel = 0;
    void add(double got, double want) {
        const double a = std::fabs(got - want);
        max_abs = std::max(max_abs, a);
        max_rel = std::max(max_rel, a / std::max(1e-3, std::fabs(want)));
    }
};

// block_q8_K: float d, int8 qs[256], int16 bsums[16]
void dequant_q8_K(const uint8_t* p, float* y, int n) {
    for (int b = 0; b < n / 256; ++b, p += 292) {
        float d;
        std::memcpy(&d, p, 4);
        for (int i = 0; i < 256; ++i) *y++ = d * (float) (int8_t) p[4 + i];
    }
}

// FNV-1a over every output word of every mode, token count and kernel, in the order frozen_rows() computes them
struct Frozen {
    int type;
    uint64_t hash;
};
constexpr Frozen kFrozen[] = {
    {16, 0x5aa6c46c476d9374ull}, {17, 0xe26b83c9c9f6e0beull}, {18, 0x8556519b365713e7ull},
    {21, 0x055866d379808976ull}, {22, 0x0dcbe782e8793820ull}, {23, 0xdb60269c60d1f256ull},
};
constexpr uint64_t kFrozenAlt[] = {
    0xa65fee8082879c41ull, 0x43a3ea42817d6f1eull, 0xeab1bc49e11e13abull,
    0x7cdeeb74013926b6ull, 0x494f6b6e8bd06e40ull, 0xdb60269c60d1f256ull,
};

void fnv(uint64_t& h, const float* p, size_t n) {
    const auto* b = (const unsigned char*) p;
    for (size_t i = 0; i < 4 * n; ++i) h = (h ^ b[i]) * 1099511628211ull;
}

using GuFn = void (*)(int, const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int);
using DotFn = void (*)(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int);

// One build's rows against the frozen hashes: mode 0 random codes, 1 every code bit set, 2 random codes with saturating
// activations, 3 every code bit clear; 1 to MAXT tokens over all FF rows. Returns the number of failures.
int frozen_rows(const char* build, GuFn gu, DotFn dot, bool print) {
    int bad = 0;
    for (const Frozen& fz : kFrozen) {
        const int type = fz.type;
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt(type, 20, H, FF, f, err)) { std::printf("native_fmt(%d): %s\n", type, err.c_str()); return 1; }
        uint64_t h = 1469598103934665603ull;
        size_t tok_diff = 0;
        std::mt19937 rng(11 + (unsigned) type);
        for (int mode = 0; mode < 4; ++mode) {
            std::vector<uint8_t> blob(2 * f.up_off);
            std::mt19937_64 wr(300 + (uint64_t) type * 7 + (uint64_t) mode);
            for (size_t i = 0; i + 8 <= blob.size(); i += 8) {
                const uint64_t x = mode == 1 ? ~0ull : mode == 3 ? 0ull : wr();
                std::memcpy(blob.data() + i, &x, 8);
            }
            const size_t bs = ggml_type_size((ggml_type) type);
            for (size_t b = 0; b + bs <= blob.size(); b += bs) {
                const uint16_t d = (uint16_t) (0x2800 + (wr() & 0xff));
                std::memcpy(&blob[b], &d, 2);
            }
            std::vector<std::vector<uint8_t>> act(MAXT, std::vector<uint8_t>(cpu::kNativeActBytes));
            std::vector<float> x(H);
            for (int t = 0; t < MAXT; ++t) {
                for (auto& v : x) v = mode == 2 ? ((rng() & 1) ? 1.f : -1.f) : (float) ((int) (rng() % 2001) - 1000) / 400.f;
                cpu::native_quant_act(f, x.data(), act[(size_t) t].data());
            }
            std::vector<std::vector<float>> one_ff(MAXT, std::vector<float>(FF)), one_d(MAXT, std::vector<float>(FF));
            for (int t = 0; t < MAXT; ++t) {
                const void* a1[1] = {act[(size_t) t].data()};
                float* f1[1] = {one_ff[(size_t) t].data()};
                float* d1[1] = {one_d[(size_t) t].data()};
                gu(type, blob.data(), f.gu_row, f.up_off, H, a1, 1, f1, 0, FF);
                dot(type, blob.data(), f.gu_row, H, a1, 1, d1, 0, FF);
            }
            for (int nt = 1; nt <= MAXT; ++nt) {
                const void* ap[MAXT];
                std::vector<std::vector<float>> ff(nt, std::vector<float>(FF)), dd(nt, std::vector<float>(FF));
                float *fp[MAXT], *dp[MAXT];
                for (int t = 0; t < nt; ++t) {
                    ap[t] = act[(size_t) t].data();
                    fp[t] = ff[(size_t) t].data();
                    dp[t] = dd[(size_t) t].data();
                }
                gu(type, blob.data(), f.gu_row, f.up_off, H, ap, nt, fp, 0, FF);
                dot(type, blob.data(), f.gu_row, H, ap, nt, dp, 0, FF);
                for (int t = 0; t < nt; ++t) {
                    fnv(h, fp[t], FF);
                    fnv(h, dp[t], FF);
                    tok_diff += (size_t) (std::memcmp(fp[t], one_ff[(size_t) t].data(), FF * 4) != 0) +
                                (size_t) (std::memcmp(dp[t], one_d[(size_t) t].data(), FF * 4) != 0);
                }
            }
        }
        const bool ok = h == fz.hash || h == kFrozenAlt[&fz - kFrozen];
        std::printf("  type %2d %s rows: hash %016llx %s, token-count dependence %zu\n", type, build, (unsigned long long) h,
                    ok ? "(frozen)" : "(DIFFERS from the frozen hash)", tok_diff);
        if (print) std::printf("    {%d, 0x%016llxull},\n", type, (unsigned long long) h);
        bad += !ok;
        bad += tok_diff != 0;
    }
    return bad;
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Q8_1 FP16 clamping (scale and sum stay in [-65504, 65504], qs clamped to [-127, 127], NaN preserved) across
// quantize_row_q8_1_ref and the AVX2/AVX-512 ggml quantizers, plus a Q5_1 dot with m = 0 (no 0 * inf = NaN).
int check_q8_1_finite(bool avx512) {
    int bad = 0;
    struct Impl {
        const char* name;
        ggml_from_float_t fn;
    };
    const auto* tr_ref = ggml_get_type_traits(GGML_TYPE_Q8_1);
    const auto* tr_avx2 = ggml_get_type_traits_cpu_avx2(GGML_TYPE_Q8_1);
    const auto* tr_avx512 = avx512 ? ggml_get_type_traits_cpu_avx512(GGML_TYPE_Q8_1) : nullptr;
    const auto* q51_avx2 = ggml_get_type_traits_cpu_avx2(GGML_TYPE_Q5_1);
    std::vector<Impl> impls = {{"ref", tr_ref->from_float_ref}, {"avx2", tr_avx2->from_float}};
    if (tr_avx512 != nullptr) impls.push_back({"avx512", tr_avx512->from_float});

    auto read_q81 = [](const uint8_t* blk, uint16_t& d_bits, uint16_t& s_bits) {
        std::memcpy(&d_bits, blk, 2);
        std::memcpy(&s_bits, blk + 2, 2);
    };

    // (1) Sum overflow with finite scale: x[0] = +-66000, and all-3000 / all-(-3000)
    for (const Impl& im : impls) {
        for (int c = 0; c < 4; ++c) {
            float x[32] = {};
            const float want_s = (c & 1) ? -65504.0f : 65504.0f;
            if (c < 2) x[0] = (c == 0) ? 66000.0f : -66000.0f;
            else for (float& v : x) v = (c == 2) ? 3000.0f : -3000.0f;
            uint8_t blk[36];
            std::memset(blk, 0xA5, sizeof blk);
            im.fn(x, blk, 32);
            uint16_t db = 0, sb = 0;
            read_q81(blk, db, sb);
            const float d = ggml_fp16_to_fp32(db), s = ggml_fp16_to_fp32(sb);
            if (!std::isfinite(d) || s != want_s) {
                std::printf("Q8_1 %s sum-overflow case %d: d=%g s=%g want_s=%g\n", im.name, c, d, s, want_s);
                ++bad;
            }
            // Q5_1 block with m = 0 must not turn into 0 * inf = NaN
            uint8_t w51[24] = {};
            const uint16_t one_h = ggml_fp32_to_fp16(1.0f);
            std::memcpy(w51, &one_h, 2);
            float dot = 0.0f;
            q51_avx2->vec_dot(32, &dot, 0, w51, 0, blk, 0, 1);
            if (!std::isfinite(dot)) {
                std::printf("Q8_1 %s Q5_1 dot (m=0) case %d produced non-finite %g\n", im.name, c, dot);
                ++bad;
            }
        }
        // (2) Scale overflow (amax > 65504 * 127) and +-inf: d clamped to 65504, qs clamped to [-127, 127] with sign
        for (int c = 0; c < 3; ++c) {
            float x[32] = {};
            const float big = c == 0 ? 1.0e7f : c == 1 ? 1.0e20f : std::numeric_limits<float>::infinity();
            x[0] = big;
            x[1] = -big;
            x[2] = 65504.0f;
            uint8_t blk[36];
            std::memset(blk, 0xA5, sizeof blk);
            im.fn(x, blk, 32);
            uint16_t db = 0, sb = 0;
            read_q81(blk, db, sb);
            const float d = ggml_fp16_to_fp32(db), s = ggml_fp16_to_fp32(sb);
            const int q0 = (int) (int8_t) blk[4], q1 = (int) (int8_t) blk[5], q2 = (int) (int8_t) blk[6];
            if (d != 65504.0f || !std::isfinite(s) || std::fabs(s) > 65504.0f || q0 != 127 || q1 != -127 || q2 != 1) {
                std::printf("Q8_1 %s scale-overflow case %d: d=%g s=%g q=(%d,%d,%d)\n", im.name, c, d, s, q0, q1, q2);
                ++bad;
            }
        }
        // (3) Tiny subnormal: finite zero scale and sum
        {
            float x[32] = {};
            x[0] = 1.0e-40f;
            uint8_t blk[36];
            std::memset(blk, 0xA5, sizeof blk);
            im.fn(x, blk, 32);
            uint16_t db = 0, sb = 0;
            read_q81(blk, db, sb);
            if (ggml_fp16_to_fp32(db) != 0.0f || ggml_fp16_to_fp32(sb) != 0.0f) {
                std::printf("Q8_1 %s subnormal: d=%g s=%g\n", im.name, ggml_fp16_to_fp32(db), ggml_fp16_to_fp32(sb));
                ++bad;
            }
        }
        // (4) NaN in any lane must stay NaN (not dropped by vmaxps / MAX)
        for (int lane : {0, 1, 7, 8, 15, 16, 24, 31}) {
            for (float fill_v : {0.0f, 1.0f}) {
                float x[32];
                for (float& v : x) v = fill_v;
                x[lane] = std::numeric_limits<float>::quiet_NaN();
                uint8_t blk[36];
                std::memset(blk, 0xA5, sizeof blk);
                im.fn(x, blk, 32);
                uint16_t db = 0, sb = 0;
                read_q81(blk, db, sb);
                if (!std::isnan(ggml_fp16_to_fp32(db)) || !std::isnan(ggml_fp16_to_fp32(sb))) {
                    std::printf("Q8_1 %s NaN lane %d (fill %g): d=%g s=%g\n", im.name, lane, fill_v,
                                ggml_fp16_to_fp32(db), ggml_fp16_to_fp32(sb));
                    ++bad;
                }
            }
        }
    }
    std::printf("  Q8_1 finite/NaN checks (%zu backends): %d failures\n", impls.size(), bad);
    return bad;
}

// Q8_K zero-block bsums initialization (quantize_row_q8_K_ref) and NaN propagation (ref, AVX2, AVX-512).
int check_q8_k_edge(bool avx512) {
    int bad = 0;
    struct Impl {
        const char* name;
        ggml_from_float_t fn;
    };
    const auto* tr_ref = ggml_get_type_traits(GGML_TYPE_Q8_K);
    std::vector<Impl> impls = {{"ref", tr_ref->from_float_ref}, {"avx2", cpu::quantize_q8_K_avx2}};
    if (avx512) impls.push_back({"avx512", cpu::quantize_q8_K_avx512});

    for (const Impl& im : impls) {
        // (1) All-zero block must zero d, qs, AND bsums (no uninitialized bytes)
        float zeros[256] = {};
        uint8_t blk[292];
        std::memset(blk, 0xA5, sizeof blk);
        im.fn(zeros, blk, 256);
        uint8_t expected_zero[292] = {};
        if (std::memcmp(blk, expected_zero, sizeof blk) != 0) {
            std::printf("Q8_K %s all-zero block left non-zero bytes (bsums UB)\n", im.name);
            ++bad;
        }
        // (2) NaN in any lane must produce d = NaN (not -0.0f or finite) and zeroed qs/bsums
        for (int lane : {0, 1, 7, 8, 15, 16, 31, 127, 128, 254, 255}) {
            for (float fill_v : {0.0f, 1.0f, std::numeric_limits<float>::infinity()}) {
                float x[256];
                for (float& v : x) v = fill_v;
                x[lane] = std::numeric_limits<float>::quiet_NaN();
                std::memset(blk, 0xA5, sizeof blk);
                im.fn(x, blk, 256);
                float d = 0.0f;
                std::memcpy(&d, blk, 4);
                bool tail_zero = true;
                for (size_t i = 4; i < sizeof blk; ++i) tail_zero &= blk[i] == 0;
                if (!std::isnan(d) || !tail_zero) {
                    std::printf("Q8_K %s NaN lane %d (fill %g): d=%g tail_zero=%d\n", im.name, lane, fill_v, d, (int) tail_zero);
                    ++bad;
                }
            }
        }
    }
    // (3) Bitwise parity between ref and AVX2 (and AVX-512) on mixed finite + zero blocks without masking bsums
    std::mt19937 rng(707);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(H);
    for (int i = 0; i < H; ++i) x[(size_t) i] = (i / 256) % 2 == 0 ? 0.0f : nd(rng);
    const size_t rb = ggml_row_size(GGML_TYPE_Q8_K, H);
    std::vector<uint8_t> ref_b(rb, 0xA5), got_b(rb, 0xA5);
    tr_ref->from_float_ref(x.data(), ref_b.data(), H);
    for (size_t k = 1; k < impls.size(); ++k) {
        std::fill(got_b.begin(), got_b.end(), (uint8_t) 0xA5);
        impls[k].fn(x.data(), got_b.data(), H);
        if (std::memcmp(ref_b.data(), got_b.data(), rb) != 0) {
            std::printf("Q8_K %s differs from ref on mixed finite/zero blocks\n", impls[k].name);
            ++bad;
        }
    }
    std::printf("  Q8_K zero-bsums/NaN checks (%zu backends): %d failures\n", impls.size(), bad);
    return bad;
}

// Multi-token bounds: nt <= 0 must be a clean no-op (nullptr arrays), and nt > 8 (9, 13) must process every token
// bitwise identically to nt = 1 without overflowing stack arrays or dropping tokens 8..nt-1.
int check_multitoken_bounds(bool vnni, bool avx512) {
    int bad = 0;
    constexpr int kBigT = 13;
    constexpr int kRows = 16;
    std::mt19937 rng(913);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // (1) IQ2/3/4_XS gate/up and dot rows (AVX2 base/vnni, plus AVX-512 if present)
    for (int type : {16, 17, 18, 21, 22, 23}) {
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt(type, 20, H, FF, f, err)) return 1;
        std::vector<uint8_t> blob(2 * f.up_off);
        fill(blob, type, 400 + (uint64_t) type, 0);
        // nt <= 0 with nullptr pointers
        for (int nt : {0, -1}) {
            cpu::iq256_gu_rows_base(type, blob.data(), f.gu_row, f.up_off, H, nullptr, nt, nullptr, 0, kRows);
            cpu::iq256_rows_base(type, blob.data(), f.gu_row, H, nullptr, nt, nullptr, 0, kRows);
            if (vnni) {
                cpu::iq256_gu_rows_vnni(type, blob.data(), f.gu_row, f.up_off, H, nullptr, nt, nullptr, 0, kRows);
                cpu::iq256_rows_vnni(type, blob.data(), f.gu_row, H, nullptr, nt, nullptr, 0, kRows);
            }
            if (avx512 && cpu::iq512_supported(type)) {
                cpu::iq512_gu_rows(type, blob.data(), f.gu_row, f.up_off, H, nullptr, nt, nullptr, 0, kRows);
                cpu::iq512_rows(type, blob.data(), f.gu_row, H, nullptr, nt, nullptr, 0, kRows);
            }
        }
        std::vector<std::vector<uint8_t>> act(kBigT, std::vector<uint8_t>(cpu::kNativeActBytes));
        std::vector<float> x(H);
        const void* ap[kBigT];
        for (int t = 0; t < kBigT; ++t) {
            for (float& v : x) v = nd(rng);
            cpu::native_quant_act(f, x.data(), act[(size_t) t].data());
            ap[t] = act[(size_t) t].data();
        }
        auto check_pair = [&](const char* tag, GuFn gu, DotFn dot) {
            std::vector<std::vector<float>> ref_gu(kBigT, std::vector<float>(kRows)), ref_dot(kBigT, std::vector<float>(kRows));
            for (int t = 0; t < kBigT; ++t) {
                float* fg[1] = {ref_gu[(size_t) t].data()};
                float* fd[1] = {ref_dot[(size_t) t].data()};
                gu(type, blob.data(), f.gu_row, f.up_off, H, ap + t, 1, fg, 0, kRows);
                dot(type, blob.data(), f.gu_row, H, ap + t, 1, fd, 0, kRows);
            }
            for (int nt : {9, 13}) {
                std::vector<std::vector<float>> g(nt, std::vector<float>(kRows, -123.0f));
                std::vector<std::vector<float>> d(nt, std::vector<float>(kRows, -123.0f));
                float *gp[kBigT], *dp[kBigT];
                for (int t = 0; t < nt; ++t) { gp[t] = g[(size_t) t].data(); dp[t] = d[(size_t) t].data(); }
                gu(type, blob.data(), f.gu_row, f.up_off, H, ap, nt, gp, 0, kRows);
                dot(type, blob.data(), f.gu_row, H, ap, nt, dp, 0, kRows);
                for (int t = 0; t < nt; ++t) {
                    if (std::memcmp(gp[t], ref_gu[(size_t) t].data(), kRows * 4) != 0 ||
                        std::memcmp(dp[t], ref_dot[(size_t) t].data(), kRows * 4) != 0) {
                        std::printf("MISMATCH %s type %d nt %d token %d\n", tag, type, nt, t);
                        ++bad;
                    }
                }
            }
        };
        check_pair("avx2-base", cpu::iq256_gu_rows_base, cpu::iq256_rows_base);
        if (vnni) check_pair("avx2-vnni", cpu::iq256_gu_rows_vnni, cpu::iq256_rows_vnni);
        if (avx512 && cpu::iq512_supported(type)) check_pair("avx512", cpu::iq512_gu_rows, cpu::iq512_rows);
    }

    // (2) IQ4_NL down rows (nt = 0, -1, 9, 13: must not overflow stack y[8] for nt > 8)
    {
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt(22, 20, H, FF, f, err)) return 1;
        std::vector<uint8_t> blob(f.d_row * (size_t) kRows);
        fill(blob, 20, 950, 0);
        for (int nt : {0, -1}) {
            cpu::iq4nl256_down_rows_base(blob.data(), f.d_row, FF, nullptr, nt, nullptr, 0, kRows);
            if (vnni) cpu::iq4nl256_down_rows_vnni(blob.data(), f.d_row, FF, nullptr, nt, nullptr, 0, kRows);
        }
        std::vector<std::vector<uint8_t>> hq(kBigT, std::vector<uint8_t>(cpu::kNativeHBytes));
        std::vector<float> h(FF);
        const void* hp[kBigT];
        for (int t = 0; t < kBigT; ++t) {
            for (float& v : h) v = nd(rng);
            cpu::native_quant_h(f, h.data(), hq[(size_t) t].data());
            hp[t] = hq[(size_t) t].data();
        }
        for (int v = 0; v < (vnni ? 2 : 1); ++v) {
            auto fn = v ? cpu::iq4nl256_down_rows_vnni : cpu::iq4nl256_down_rows_base;
            std::vector<std::vector<float>> ref(kBigT, std::vector<float>(kRows));
            for (int t = 0; t < kBigT; ++t) {
                float* rp[1] = {ref[(size_t) t].data()};
                fn(blob.data(), f.d_row, FF, hp + t, 1, rp, 0, kRows);
            }
            for (int nt : {9, 13}) {
                std::vector<std::vector<float>> got(nt, std::vector<float>(kRows, -123.0f));
                float* gp[kBigT];
                for (int t = 0; t < nt; ++t) gp[t] = got[(size_t) t].data();
                fn(blob.data(), f.d_row, FF, hp, nt, gp, 0, kRows);
                for (int t = 0; t < nt; ++t) {
                    if (std::memcmp(gp[t], ref[(size_t) t].data(), kRows * 4) != 0) {
                        std::printf("MISMATCH IQ4_NL down %s nt %d token %d\n", v ? "vnni" : "base", nt, t);
                        ++bad;
                    }
                }
            }
        }
    }

    // (3) Q2_0 GGUF multi-token down rows (AVX-512 expert.cpp when available, plus AVX2 base/vnni)
    {
        constexpr int NB = FF / 64;
        constexpr size_t ROW = (size_t) NB * 18;
        std::vector<uint8_t> blob(ROW * (size_t) kRows);
        std::mt19937_64 wr(2500);
        for (auto& b : blob) b = (uint8_t) wr();
        for (size_t b = 0; b + 18 <= blob.size(); b += 18) {
            const uint16_t d = (uint16_t) (0x2800 + (blob[b] & 0xff));
            std::memcpy(&blob[b], &d, 2);
        }
        for (int nt : {0, -1}) {
            cpu::q2_0_gguf_rows_multi_avx2_base(blob.data(), ROW, NB, nullptr, nt, nullptr, 0, kRows);
            if (vnni) cpu::q2_0_gguf_rows_multi_avx2_vnni(blob.data(), ROW, NB, nullptr, nt, nullptr, 0, kRows);
            if (avx512) cpu::q2_0_gguf_rows_multi(blob.data(), ROW, NB, nullptr, nt, nullptr, 0, kRows);
        }
        std::vector<cpu::ActQ> a(kBigT);
        std::vector<float> h(FF);
        const cpu::ActQ* ap[kBigT];
        for (int t = 0; t < kBigT; ++t) {
            for (float& v : h) v = nd(rng);
            cpu::act_quant_q8_1_avx2(h.data(), FF, a[(size_t) t]);
            ap[t] = &a[(size_t) t];
        }
        auto check_q2 = [&](const char* tag,
                            void (*fn)(const uint8_t*, size_t, int, const cpu::ActQ* const*, int, float* const*, int, int)) {
            std::vector<std::vector<float>> ref(kBigT, std::vector<float>(kRows));
            for (int t = 0; t < kBigT; ++t) {
                float* rp[1] = {ref[(size_t) t].data()};
                fn(blob.data(), ROW, NB, ap + t, 1, rp, 0, kRows);
            }
            for (int nt : {9, 13}) {
                std::vector<std::vector<float>> got(nt, std::vector<float>(kRows, -123.0f));
                float* gp[kBigT];
                for (int t = 0; t < nt; ++t) gp[t] = got[(size_t) t].data();
                fn(blob.data(), ROW, NB, ap, nt, gp, 0, kRows);
                for (int t = 0; t < nt; ++t) {
                    if (std::memcmp(gp[t], ref[(size_t) t].data(), kRows * 4) != 0) {
                        std::printf("MISMATCH Q2_0 %s nt %d token %d\n", tag, nt, t);
                        ++bad;
                    }
                }
            }
        };
        check_q2("avx2-base", cpu::q2_0_gguf_rows_multi_avx2_base);
        if (vnni) check_q2("avx2-vnni", cpu::q2_0_gguf_rows_multi_avx2_vnni);
        if (avx512) check_q2("avx512", cpu::q2_0_gguf_rows_multi);
    }

    std::printf("  multi-token bounds (nt <= 0 and nt = 9, 13): %d failures\n", bad);
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    bool print = false, bench = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        print |= a == "--print";
        bench |= a == "--bench";
    }
    if (!cpu::cpu_avx2_ok()) {
        std::printf("iq_avx2_test SKIPPED: this CPU lacks AVX2\n");
        return 0;
    }
    const bool vnni = cpu::cpu_avxvnni_ok();
    const bool avx512 = cpu::cpu_avx512_ok();
    std::printf("iq_avx2_test: %s, AVX-VNNI %s\n", cpu::cpu_name().c_str(), vnni ? "yes" : "no (base build only)");
    int bad = 0, compared = 0;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);

    // ---- gate/up and plain dot rows against the frozen hashes
    bad += frozen_rows("base", cpu::iq256_gu_rows_base, cpu::iq256_rows_base, print);
    if (vnni) bad += frozen_rows("vnni", cpu::iq256_gu_rows_vnni, cpu::iq256_rows_vnni, false);

    // ---- gate/up and plain dot rows (Q8_K activations)
    for (int type : {16, 17, 18, 21, 22, 23}) {
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt(type, 20, H, FF, f, err)) { std::printf("native_fmt(%d): %s\n", type, err.c_str()); return 1; }
        const ggml_type_traits* tr = ggml_get_type_traits((ggml_type) type);
        Stats st_base, st_vnni;
        for (int mode = 0; mode < 3; ++mode) {   // random, extreme codes, random weights with saturating activations
            std::vector<uint8_t> blob(2 * f.up_off);
            fill(blob, type, 100 + (uint64_t) type * 7 + (uint64_t) mode, mode == 1 ? 1 : 0);
            std::vector<std::vector<uint8_t>> act(MAXT, std::vector<uint8_t>(cpu::kNativeActBytes));
            std::vector<std::vector<float>> actf(MAXT, std::vector<float>(H));
            std::vector<float> x(H);
            for (int t = 0; t < MAXT; ++t) {
                for (auto& v : x) v = (mode == 2 ? (rng() & 1 ? 1.f : -1.f) : nd(rng));
                cpu::native_quant_act(f, x.data(), act[(size_t) t].data());
                dequant_q8_K(act[(size_t) t].data(), actf[(size_t) t].data(), H);
            }
            for (int nt = 1; nt <= MAXT; ++nt) {
                const void* ap[MAXT];
                for (int t = 0; t < nt; ++t) ap[t] = act[(size_t) t].data();
                std::vector<std::vector<float>> ff_b(nt, std::vector<float>(FF)), ff_v(nt, std::vector<float>(FF)),
                    d_b(nt, std::vector<float>(FF)), d_v(nt, std::vector<float>(FF));
                float *fb[MAXT], *fv[MAXT], *db[MAXT], *dv[MAXT];
                for (int t = 0; t < nt; ++t) { fb[t] = ff_b[(size_t) t].data(); fv[t] = ff_v[(size_t) t].data(); db[t] = d_b[(size_t) t].data(); dv[t] = d_v[(size_t) t].data(); }
                cpu::iq256_gu_rows_base(type, blob.data(), f.gu_row, f.up_off, H, ap, nt, fb, 0, FF);
                cpu::iq256_rows_base(type, blob.data(), f.gu_row, H, ap, nt, db, 0, FF);
                if (vnni) {
                    cpu::iq256_gu_rows_vnni(type, blob.data(), f.gu_row, f.up_off, H, ap, nt, fv, 0, FF);
                    cpu::iq256_rows_vnni(type, blob.data(), f.gu_row, H, ap, nt, dv, 0, FF);
                    for (int t = 0; t < nt; ++t) {
                        ++compared;
                        if (std::memcmp(fb[t], fv[t], FF * 4) || std::memcmp(db[t], dv[t], FF * 4)) {
                            std::printf("MISMATCH type %d nt %d mode %d token %d\n", type, nt, mode, t);
                            ++bad;
                        }
                    }
                }
                if (type == 18 || type == 21 || type == 22) {   // the gathering kernels against the half-at-a-time decode
                    std::vector<std::vector<float>> g0(nt, std::vector<float>(FF)), gm(nt, std::vector<float>(FF)),
                        o0(nt, std::vector<float>(FF)), om(nt, std::vector<float>(FF));
                    float *g0p[MAXT], *gmp[MAXT], *o0p[MAXT], *omp[MAXT];
                    for (int t = 0; t < nt; ++t) {
                        g0p[t] = g0[(size_t) t].data(); gmp[t] = gm[(size_t) t].data();
                        o0p[t] = o0[(size_t) t].data(); omp[t] = om[(size_t) t].data();
                    }
                    cpu::iq256_gu_rows_mode_base(0, type, blob.data(), f.gu_row, f.up_off, H, ap, nt, g0p, 0, FF);
                    cpu::iq256_rows_mode_base(0, type, blob.data(), f.gu_row, H, ap, nt, o0p, 0, FF);
                    for (int v = 0; v < (vnni ? 2 : 1); ++v) {
                        (v ? cpu::iq256_gu_rows_mode_vnni : cpu::iq256_gu_rows_mode_base)(1, type, blob.data(), f.gu_row,
                                                                                        f.up_off, H, ap, nt, gmp, 0, FF);
                        (v ? cpu::iq256_rows_mode_vnni : cpu::iq256_rows_mode_base)(1, type, blob.data(), f.gu_row, H, ap,
                                                                                  nt, omp, 0, FF);
                        for (int t = 0; t < nt; ++t) {
                            ++compared;
                            if (std::memcmp(g0p[t], gmp[t], FF * 4) || std::memcmp(o0p[t], omp[t], FF * 4)) {
                                std::printf("MISMATCH type %d nt %d mode %d token %d: gathered rows (%s) against mode 0\n",
                                            type, nt, mode, t, v ? "vnni" : "base");
                                ++bad;
                            }
                        }
                    }
                }
                // reference on a few rows of the dot output
                std::vector<float> wrow(H);
                for (int r : {0, 1, 97, FF - 1}) {
                    tr->to_float(blob.data() + (size_t) r * f.gu_row, wrow.data(), H);
                    for (int t = 0; t < nt; ++t) {
                        double want = 0;
                        for (int i = 0; i < H; ++i) want += (double) wrow[(size_t) i] * (double) actf[(size_t) t][(size_t) i];
                        st_base.add(db[t][r], want);
                        if (vnni) st_vnni.add(dv[t][r], want);
                    }
                }
            }
        }
        std::printf("  type %2d rows: vs double reference: max abs %.3g rel %.3g (base)%s\n", type, st_base.max_abs, st_base.max_rel,
                    vnni ? (std::string("; vnni ") + std::to_string(st_vnni.max_abs) + " / " + std::to_string(st_vnni.max_rel)).c_str() : "");
        if (st_base.max_rel > 1e-3) { std::printf("REFERENCE ERROR too large for type %d\n", type); ++bad; }
    }

    // ---- IQ4_NL down rows (Q8_0 activations)
    {
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt(22, 20, H, FF, f, err)) return 1;
        const ggml_type_traits* tr = ggml_get_type_traits(GGML_TYPE_IQ4_NL);
        const ggml_type_traits* ta = ggml_get_type_traits(GGML_TYPE_Q8_0);
        Stats st;
        for (int mode = 0; mode < 3; ++mode) {
            std::vector<uint8_t> blob(f.d_row * (size_t) H);
            fill(blob, 20, 900 + (uint64_t) mode, mode == 1 ? 1 : 0);
            if (mode == 1)   // nibbles 0x0 and 0xF: the most negative and positive table values
                for (size_t b = 0; b + 18 <= blob.size(); b += 18)
                    for (int i = 2; i < 18; ++i) blob[b + (size_t) i] = (i & 1) ? 0x0F : 0xF0;
            std::vector<std::vector<uint8_t>> hq(MAXT, std::vector<uint8_t>(cpu::kNativeHBytes));
            std::vector<std::vector<float>> hf(MAXT, std::vector<float>(FF));
            std::vector<float> h(FF);
            for (int t = 0; t < MAXT; ++t) {
                for (auto& v : h) v = mode == 2 ? (rng() & 1 ? 1.f : -1.f) : nd(rng);
                cpu::native_quant_h(f, h.data(), hq[(size_t) t].data());
                ta->to_float(hq[(size_t) t].data(), hf[(size_t) t].data(), FF);
            }
            for (int nt = 1; nt <= MAXT; ++nt) {
                const void* hp[MAXT];
                for (int t = 0; t < nt; ++t) hp[t] = hq[(size_t) t].data();
                std::vector<std::vector<float>> ob(nt, std::vector<float>(H)), ov(nt, std::vector<float>(H));
                float *pb[MAXT], *pv[MAXT];
                for (int t = 0; t < nt; ++t) { pb[t] = ob[(size_t) t].data(); pv[t] = ov[(size_t) t].data(); }
                cpu::iq4nl256_down_rows_base(blob.data(), f.d_row, FF, hp, nt, pb, 0, H);
                if (vnni) {
                    cpu::iq4nl256_down_rows_vnni(blob.data(), f.d_row, FF, hp, nt, pv, 0, H);
                    for (int t = 0; t < nt; ++t) {
                        ++compared;
                        if (std::memcmp(pb[t], pv[t], H * 4)) { std::printf("MISMATCH IQ4_NL down nt %d mode %d token %d\n", nt, mode, t); ++bad; }
                    }
                }
                // width invariance: each token alone gives the bits it gets in the group; row ranges of any length
                // and start give the bits of the full range
                for (int v = 0; v < (vnni ? 2 : 1); ++v) {
                    auto fn = v ? cpu::iq4nl256_down_rows_vnni : cpu::iq4nl256_down_rows_base;
                    float* const* full = v ? pv : pb;
                    std::vector<float> one(H, 0.f);
                    for (int t = 0; t < nt; ++t) {
                        float* op[1] = {one.data()};
                        fn(blob.data(), f.d_row, FF, hp + t, 1, op, 0, H);
                        ++compared;
                        if (std::memcmp(op[0], full[t], H * 4)) { std::printf("MISMATCH IQ4_NL down %s token %d alone vs nt %d\n", v ? "vnni" : "base", t, nt); ++bad; }
                    }
                    std::vector<std::vector<float>> part(nt, std::vector<float>(H, 0.f));
                    float* pp[MAXT];
                    for (int t = 0; t < nt; ++t) pp[t] = part[(size_t) t].data();
                    for (int r = 0; r < H;) {   // ranges of 1..13 rows: every pass width and remainder
                        const int r1 = std::min(H, r + 1 + (r * 7 + nt) % 13);
                        fn(blob.data(), f.d_row, FF, hp, nt, pp, r, r1);
                        r = r1;
                    }
                    for (int t = 0; t < nt; ++t) {
                        ++compared;
                        if (std::memcmp(pp[t], full[t], H * 4)) { std::printf("MISMATCH IQ4_NL down %s row ranges nt %d token %d\n", v ? "vnni" : "base", nt, t); ++bad; }
                    }
                }
                std::vector<float> wrow(FF);
                for (int r : {0, 5, 1234, H - 1}) {
                    tr->to_float(blob.data() + (size_t) r * f.d_row, wrow.data(), FF);
                    for (int t = 0; t < nt; ++t) {
                        double want = 0;
                        for (int i = 0; i < FF; ++i) want += (double) wrow[(size_t) i] * (double) hf[(size_t) t][(size_t) i];
                        st.add(pb[t][r], want);
                    }
                }
            }
        }
        std::printf("  IQ4_NL down rows: vs double reference: max abs %.3g rel %.3g\n", st.max_abs, st.max_rel);
        if (st.max_rel > 1e-3) { std::printf("REFERENCE ERROR too large for IQ4_NL down\n"); ++bad; }
    }
    // ---- IQ4_NL down rows, the extreme grid: weight nibbles and activation codes pinned to their largest magnitudes, so
    // the four-wise sums the VNNI build takes in one step are the ones a saturating pair sum would clip first.  Codes
    // -127..127 (what the Q8_0 quantizer writes in a scaled block) give the same bits in both builds; -128 is exact in
    // the VNNI build (checked against the double reference) and wraps in the madd build's sign step, as in ggml's dot.
    if (vnni) {
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt(22, 20, H, FF, f, err)) return 1;
        const ggml_type_traits* tr = ggml_get_type_traits(GGML_TYPE_IQ4_NL);
        const ggml_type_traits* ta = ggml_get_type_traits(GGML_TYPE_Q8_0);
        int grid_bad = 0, grid_n = 0;
        double worst128 = 0;
        for (int wmode = 0; wmode < 5; ++wmode) {        // random, all nibbles 0, 15, and both mixed
            std::vector<uint8_t> blob(f.d_row * (size_t) H);
            fill(blob, 20, 1700 + (uint64_t) wmode, 0);
            if (wmode > 0) {
                const uint8_t pat = wmode == 1 ? 0x00 : wmode == 2 ? 0xFF : wmode == 3 ? 0x0F : 0xF0;
                for (size_t b = 0; b + 18 <= blob.size(); b += 18)
                    for (int i = 2; i < 18; ++i) blob[b + (size_t) i] = pat;
            }
            for (int amode = 0; amode < 6; ++amode) {    // random, all 127, all -127, random 127 / -127, all -128, random 127 / -128
                std::vector<std::vector<uint8_t>> hq(MAXT, std::vector<uint8_t>(cpu::kNativeHBytes, 0));
                for (int t = 0; t < MAXT; ++t)
                    for (int b = 0; b < FF / 32; ++b) {   // block_q8_0: fp16 scale, 32 int8 codes
                        uint8_t* blk = hq[(size_t) t].data() + (size_t) b * 34;
                        const uint16_t d = (uint16_t) (0x2800 + t);
                        std::memcpy(blk, &d, 2);
                        for (int i = 0; i < 32; ++i) {
                            int8_t q = 0;
                            switch (amode) {
                                case 0: q = (int8_t) ((int) (rng() % 255) - 127); break;
                                case 1: q = 127; break;
                                case 2: q = -127; break;
                                case 3: q = (rng() & 1) ? 127 : -127; break;
                                case 4: q = -128; break;
                                default: q = (rng() & 1) ? 127 : -128; break;
                            }
                            blk[2 + i] = (uint8_t) q;
                        }
                    }
                for (int nt = 1; nt <= MAXT; ++nt) {
                    const void* hp[MAXT];
                    for (int t = 0; t < nt; ++t) hp[t] = hq[(size_t) t].data();
                    for (auto range : {std::pair<int, int>{0, H}, {1, 200}, {2047, H}}) {
                        std::vector<std::vector<float>> ob(nt, std::vector<float>(H, 0.f)), ov(nt, std::vector<float>(H, 0.f));
                        float *pb[MAXT], *pv[MAXT];
                        for (int t = 0; t < nt; ++t) { pb[t] = ob[(size_t) t].data(); pv[t] = ov[(size_t) t].data(); }
                        cpu::iq4nl256_down_rows_base(blob.data(), f.d_row, FF, hp, nt, pb, range.first, range.second);
                        cpu::iq4nl256_down_rows_vnni(blob.data(), f.d_row, FF, hp, nt, pv, range.first, range.second);
                        if (amode < 4) {
                            for (int t = 0; t < nt; ++t) {
                                ++grid_n;
                                if (std::memcmp(pb[t], pv[t], H * 4)) { ++grid_bad; std::printf("MISMATCH IQ4_NL extreme grid w %d a %d nt %d\n", wmode, amode, nt); }
                            }
                            continue;
                        }
                        // -128: the VNNI rows against the double reference, relative to the sum of the terms' magnitudes
                        std::vector<float> wrow(FF), hf(FF);
                        for (int r : {range.first, (range.first + range.second) / 2, range.second - 1}) {
                            tr->to_float(blob.data() + (size_t) r * f.d_row, wrow.data(), FF);
                            for (int t = 0; t < nt; ++t) {
                                ta->to_float(hq[(size_t) t].data(), hf.data(), FF);
                                double want = 0, mag = 0;
                                for (int i = 0; i < FF; ++i) {
                                    want += (double) wrow[(size_t) i] * (double) hf[(size_t) i];
                                    mag += std::fabs((double) wrow[(size_t) i] * (double) hf[(size_t) i]);
                                }
                                const double e = std::fabs((double) pv[t][r] - want) / std::max(mag, 1e-30);
                                worst128 = std::max(worst128, e);
                                ++grid_n;
                                if (e > 1e-5) { ++grid_bad; std::printf("REFERENCE ERROR IQ4_NL -128 codes w %d a %d nt %d row %d: %.3g\n", wmode, amode, nt, r, e); }
                            }
                        }
                    }
                }
            }
        }
        std::printf("  IQ4_NL down, extreme weights x extreme activations: %d comparisons, %d mismatches; -128 codes (vnni) vs "
                    "double reference: worst %.3g of the terms' magnitude\n", grid_n, grid_bad, worst128);
        compared += grid_n;
        bad += grid_bad;
    }
    // ---- the down activation's Q8_0 codes: the quantizer writes -128 only in a block whose fp16 scale is 0 (a block too
    // small for 127 / amax to be finite), where every product is multiplied by that 0: the builds' different -128
    // products cannot reach an output bit.  Magnitudes at, just under and far from powers of two, both signs at amax.
    {
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt(22, 20, H, FF, f, err)) return 1;
        int codes128 = 0, scaled128 = 0;
        std::vector<float> h(FF);
        std::vector<uint8_t> hq(cpu::kNativeHBytes);
        for (int mode = 0; mode < 9; ++mode)
            for (int rep = 0; rep < 64; ++rep) {
                const float scale = mode == 0 ? 1.f : mode == 1 ? std::nextafter(2.f, 0.f) : mode == 2 ? 3e38f
                                  : mode == 3 ? 1e-30f : mode == 4 ? 1e-40f : mode == 5 ? std::ldexp(1.f, -149 + 4 * rep)
                                  : mode == 6 ? 65504.f : mode == 7 ? 1e-7f : std::nextafter(std::ldexp(1.f, rep - 32), 0.f);
                for (int i = 0; i < FF; ++i) {
                    const int k = (int) (rng() % 4);
                    h[(size_t) i] = scale * (k == 0 ? 1.f : k == 1 ? -1.f : (float) ((int) (rng() % 2001) - 1000) / 1000.f);
                }
                cpu::native_quant_h(f, h.data(), hq.data());
                for (int b = 0; b < FF / 32; ++b) {
                    const uint8_t* blk = hq.data() + (size_t) b * 34;
                    uint16_t d;
                    std::memcpy(&d, blk, 2);
                    for (int i = 0; i < 32; ++i)
                        if ((int8_t) blk[2 + i] == -128) {
                            ++codes128;
                            if ((d & 0x7fff) != 0) ++scaled128;
                        }
                }
            }
        std::printf("  Q8_0 down activations: %d codes -128, %d of them in a block with a nonzero scale\n", codes128, scaled128);
        if (scaled128 != 0) { std::printf("QUANTIZER wrote -128 in a block with a nonzero scale\n"); ++bad; }
    }
    std::printf("iq_avx2_test: %d base/vnni and gathered-row comparisons, %d failures\n", compared, bad);

    // ---- Q2_0 activation quantizer (act_quant_q8_1_avx2) against scalar rule across edge values
    {
        auto act_quant_scalar = [](const float* x, int n, cpu::ActQ& a) {
            a.nchunks = n / cpu::QKA;
            for (int k = 0; k < a.nchunks; ++k) {
                const float* xb = x + k * cpu::QKA;
                float amax = 0.f;
                for (int j = 0; j < cpu::QKA; ++j) amax = std::fmax(amax, std::fabs(xb[j]));
                const float s = amax > 0.f ? amax / 127.f : 0.f;
                const float inv = s > 0.f ? 1.f / s : 0.f;
                int32_t sum = 0;
                int8_t* q = a.q + k * cpu::QKA;
                for (int j = 0; j < cpu::QKA; ++j) {
                    const float t = xb[j] * inv;
                    const float r = t + (t >= 0.f ? 0.5f : -0.5f);
                    int v = (int) r;
                    v = v < -127 ? -127 : (v > 127 ? 127 : v);
                    q[j] = (int8_t) v;
                    sum += v;
                }
                a.scale[k] = s;
                a.sum[k] = sum;
                a.hx[k] = s * (float) sum;
            }
        };
        int quant_diffs = 0;
        std::vector<float> edge(cpu::kActMaxWidth, 0.f);
        // Chunk 0: +0.0f; Chunk 1: -0.0f
        for (int j = 0; j < 32; ++j) edge[(size_t) (32 + j)] = -0.0f;
        // Chunk 2: +/-127 extremes mixed with +/-0.0f
        edge[64 + 0] = 1.f;
        edge[64 + 1] = -0.0f;
        edge[64 + 15] = -1.f;
        edge[64 + 31] = 1.f;
        // Chunk 3: distinct lane ramp to verify every byte lane of SIMD pack
        for (int j = 0; j < 32; ++j) edge[(size_t) (96 + j)] = (float) (j - 16);
        // Chunk 4: exact half-way ties with max 127.f (round half away from zero, not half-to-even)
        for (int j = 0; j < 31; ++j) edge[(size_t) (128 + j)] = (j % 2 ? 1.f : -1.f) * ((float) j + 0.5f);
        edge[128 + 31] = 127.f;
        // Chunk 5: full signed span across [-127, 127]
        for (int j = 0; j < 32; ++j) edge[(size_t) (160 + j)] = (float) (-127 + j * 8);
        edge[160 + 31] = 127.f;
        // Chunk 6: subnormals whose scale amax/127 underflows to 0.f
        for (int j = 0; j < 32; ++j) edge[(size_t) (192 + j)] = (j % 2 ? 1e-42f : -1e-42f);
        // Chunk 7: subnormal nonzero scale with finite reciprocal
        for (int j = 0; j < 32; ++j) edge[(size_t) (224 + j)] = (float) (j - 16) * 1e-36f;
        // Chunk 8: large finite magnitudes
        for (int j = 0; j < 32; ++j) edge[(size_t) (256 + j)] = (float) (j - 16) * 1e30f;
        for (int j = 288; j < cpu::kActMaxWidth; ++j) edge[(size_t) j] = nd(rng);

        cpu::ActQ got{}, want{};
        std::memset(&got, 0xA5, sizeof(got));
        std::memset(&want, 0x5A, sizeof(want));
        cpu::act_quant_q8_1_avx2(edge.data(), cpu::kActMaxWidth, got);
        act_quant_scalar(edge.data(), cpu::kActMaxWidth, want);
        ++compared;
        const size_t nc = (size_t) want.nchunks;
        if (got.nchunks != want.nchunks || std::memcmp(got.q, want.q, cpu::kActMaxWidth) != 0 ||
            std::memcmp(got.scale, want.scale, nc * sizeof(float)) != 0 ||
            std::memcmp(got.sum, want.sum, nc * sizeof(int32_t)) != 0 ||
            std::memcmp(got.hx, want.hx, nc * sizeof(float)) != 0) {
            std::printf("MISMATCH act_quant_q8_1_avx2 vs scalar on edge cases\n");
            ++quant_diffs;
            ++bad;
        }
        // Non-finite inputs (NaN / +-Inf): packed bytes must still clamp strictly inside [-127, 127] and match sum.
        std::vector<float> nf(96, 0.f);
        for (int j = 0; j < 32; ++j) nf[(size_t) j] = (float) (j - 16);
        nf[3] = std::numeric_limits<float>::quiet_NaN();
        nf[32 + 5] = std::numeric_limits<float>::infinity();
        nf[32 + 19] = -std::numeric_limits<float>::infinity();
        nf[64 + 7] = std::numeric_limits<float>::quiet_NaN();
        nf[64 + 28] = std::numeric_limits<float>::infinity();
        cpu::ActQ qnf{};
        cpu::act_quant_q8_1_avx2(nf.data(), (int) nf.size(), qnf);
        ++compared;
        for (int c = 0; c < qnf.nchunks; ++c) {
            int32_t s = 0;
            for (int j = 0; j < cpu::QKA; ++j) {
                const int8_t v = qnf.q[c * cpu::QKA + j];
                if (v < -127 || v > 127) {
                    std::printf("OUT-OF-RANGE act_quant_q8_1_avx2 non-finite chunk %d lane %d: %d\n", c, j, (int) v);
                    ++quant_diffs;
                    ++bad;
                }
                s += v;
            }
            if (s != qnf.sum[c]) {
                std::printf("MISMATCH act_quant_q8_1_avx2 non-finite sum chunk %d: got %d want %d\n", c, qnf.sum[c], s);
                ++quant_diffs;
                ++bad;
            }
        }
        std::printf("  act_quant_q8_1_avx2 vs scalar (edge values, %d chunks): %d bit-diffs\n", got.nchunks, quant_diffs);
    }

    // ---- Q2_0 down rows (the pool's ActQ activations): 64-value blocks of 18 bytes, value i in byte i/4 bits 2*(i%4)
    {
        constexpr int NB = FF / 64;
        constexpr size_t ROW = (size_t) NB * 18;
        constexpr int kQ2MaxNT = MAXT + 1;   // nt = 1..9 (single-pass 1..8 plus chunked 8+1)
        Stats st, st512;
        int q2_512_diff = 0;
        int q2_bit_diffs = 0;
        for (int mode = 0; mode < 3; ++mode) {   // random, all codes 3, random codes with activations at +-127
            std::vector<uint8_t> blob(ROW * (size_t) H);
            std::mt19937_64 wr(2300 + (uint64_t) mode);
            for (auto& b : blob) b = mode == 1 ? 0xFF : (uint8_t) wr();
            for (size_t b = 0; b + 18 <= blob.size(); b += 18) {
                const uint16_t d = (uint16_t) (0x2800 + (blob[b] & 0xff));
                std::memcpy(&blob[b], &d, 2);
            }
            std::vector<cpu::ActQ> a(kQ2MaxNT);
            std::vector<float> h(FF);
            for (int t = 0; t < kQ2MaxNT; ++t) {
                for (auto& v : h) v = mode == 2 ? (rng() & 1 ? 1.f : -1.f) : nd(rng);
                cpu::act_quant_q8_1_avx2(h.data(), FF, a[(size_t) t]);
                if (avx512) {   // the AVX-512 quantizer is the same rule
                    cpu::ActQ a512;
                    cpu::act_quant_q8_1(h.data(), FF, a512);
                    ++compared;
                    const cpu::ActQ& a2 = a[(size_t) t];
                    bool same = a512.nchunks == a2.nchunks && !std::memcmp(a512.q, a2.q, FF);
                    for (int c = 0; same && c < a2.nchunks; ++c)
                        same = !std::memcmp(&a512.scale[c], &a2.scale[c], 4) && a512.sum[c] == a2.sum[c] &&
                               !std::memcmp(&a512.hx[c], &a2.hx[c], 4);
                    if (!same) {
                        std::printf("MISMATCH act_quant avx512 mode %d token %d\n", mode, t);
                        ++bad;
                    }
                }
            }
            const cpu::ActQ* ap[kQ2MaxNT];
            for (int t = 0; t < kQ2MaxNT; ++t) ap[t] = &a[(size_t) t];
            for (int nt = 1; nt <= kQ2MaxNT; ++nt) {
                std::vector<std::vector<float>> ob(nt, std::vector<float>(H)), ov(nt, std::vector<float>(H)),
                    od(nt, std::vector<float>(H));
                float *pb[kQ2MaxNT], *pv[kQ2MaxNT], *pd[kQ2MaxNT];
                for (int t = 0; t < nt; ++t) {
                    pb[t] = ob[(size_t) t].data();
                    pv[t] = ov[(size_t) t].data();
                    pd[t] = od[(size_t) t].data();
                }
                cpu::q2_0_gguf_rows_multi_avx2_base(blob.data(), ROW, NB, ap, nt, pb, 0, H);
                cpu::q2_0_gguf_rows_multi_avx2(blob.data(), ROW, NB, ap, nt, pd, 0, H);
                for (int t = 0; t < nt; ++t) {
                    ++compared;
                    if (std::memcmp(pb[t], pd[t], H * 4)) {
                        std::printf("MISMATCH Q2_0 down dispatch nt %d mode %d token %d\n", nt, mode, t);
                        ++q2_bit_diffs;
                        ++bad;
                    }
                }
                if (avx512) {   // the AVX-512 rows give the same bits
                    std::vector<std::vector<float>> oa(nt, std::vector<float>(H));
                    float* pa[kQ2MaxNT];
                    for (int t = 0; t < nt; ++t) pa[t] = oa[(size_t) t].data();
                    cpu::q2_0_gguf_rows_multi(blob.data(), ROW, NB, ap, nt, pa, 0, H);
                    for (int t = 0; t < nt; ++t) {
                        ++compared;
                        if (std::memcmp(pa[t], pb[t], H * 4)) ++q2_512_diff;
                        for (int r = 0; r < H; ++r) st512.add(pa[t][r], pb[t][r]);
                    }
                }
                if (vnni) {
                    cpu::q2_0_gguf_rows_multi_avx2_vnni(blob.data(), ROW, NB, ap, nt, pv, 0, H);
                    for (int t = 0; t < nt; ++t) {
                        ++compared;
                        if (std::memcmp(pb[t], pv[t], H * 4)) {
                            std::printf("MISMATCH Q2_0 down nt %d mode %d token %d\n", nt, mode, t);
                            ++q2_bit_diffs;
                            ++bad;
                        }
                    }
                }
                for (int v = 0; v < (vnni ? 2 : 1); ++v) {
                    auto fn = v ? cpu::q2_0_gguf_rows_multi_avx2_vnni : cpu::q2_0_gguf_rows_multi_avx2_base;
                    float* const* full = v ? pv : pb;
                    std::vector<float> one(H, 0.f);
                    for (int t = 0; t < nt; ++t) {
                        float* op[1] = {one.data()};
                        fn(blob.data(), ROW, NB, ap + t, 1, op, 0, H);
                        ++compared;
                        if (std::memcmp(op[0], full[t], H * 4)) {
                            std::printf("MISMATCH Q2_0 down %s token %d alone vs nt %d\n", v ? "vnni" : "base", t, nt);
                            ++q2_bit_diffs;
                            ++bad;
                        }
                    }
                    std::vector<std::vector<float>> part(nt, std::vector<float>(H, 0.f));
                    float* pp[kQ2MaxNT];
                    for (int t = 0; t < nt; ++t) pp[t] = part[(size_t) t].data();
                    for (int r = 0; r < H;) {
                        const int r1 = std::min(H, r + 1 + (r * 7 + nt) % 13);
                        fn(blob.data(), ROW, NB, ap, nt, pp, r, r1);
                        r = r1;
                    }
                    for (int t = 0; t < nt; ++t) {
                        ++compared;
                        if (std::memcmp(pp[t], full[t], H * 4)) {
                            std::printf("MISMATCH Q2_0 down %s row ranges nt %d token %d\n", v ? "vnni" : "base", nt, t);
                            ++q2_bit_diffs;
                            ++bad;
                        }
                    }
                    // Empty row range and zero-block edge cases
                    std::vector<std::vector<float>> sentinel(nt, std::vector<float>(4, -77.f));
                    float* sp[kQ2MaxNT];
                    for (int t = 0; t < nt; ++t) sp[t] = sentinel[(size_t) t].data();
                    fn(blob.data(), ROW, NB, ap, nt, sp, 2, 2);
                    for (int t = 0; t < nt; ++t)
                        for (int r = 0; r < 4; ++r)
                            if (sp[t][r] != -77.f) { ++q2_bit_diffs; ++bad; }
                    fn(blob.data(), ROW, 0, ap, nt, sp, 0, 4);
                    for (int t = 0; t < nt; ++t)
                        for (int r = 0; r < 4; ++r)
                            if (sp[t][r] != 0.f) { ++q2_bit_diffs; ++bad; }
                }
                for (int r : {0, 5, 1234, H - 1}) {   // (code - 1) * d_w * q * scale, in double
                    const uint8_t* row = blob.data() + (size_t) r * ROW;
                    for (int t = 0; t < nt; ++t) {
                        double want = 0;
                        for (int b = 0; b < NB; ++b) {
                            uint16_t dh;
                            std::memcpy(&dh, row + b * 18, 2);
                            const double dw = ggml_fp16_to_fp32(dh);
                            for (int i = 0; i < 64; ++i) {
                                const int code = (row[b * 18 + 2 + i / 4] >> (2 * (i % 4))) & 3;
                                want += dw * (code - 1) * (double) a[(size_t) t].q[b * 64 + i] * (double) a[(size_t) t].scale[(b * 64 + i) / 32];
                            }
                        }
                        st.add(pb[t][r], want);
                    }
                }
            }
        }
        std::printf("  Q2_0 down rows (nt=1..%d, base/vnni/dispatch): %d bit-diffs, vs double reference: max abs %.3g rel %.3g\n",
                    kQ2MaxNT, q2_bit_diffs, st.max_abs, st.max_rel);
        if (st.max_rel > 1e-3) { std::printf("REFERENCE ERROR too large for Q2_0 down\n"); ++bad; }
        if (avx512) {
            std::printf("  Q2_0 down rows: avx512 vs avx2: %d tokens differ, max abs %.3g rel %.3g\n", q2_512_diff, st512.max_abs, st512.max_rel);
            if (st512.max_rel > 1e-3) { std::printf("AVX-512 Q2_0 down rows too far from AVX2\n"); ++bad; }
        }
    }
    // Q8_K hidden activation quantization (`native_quant_h`) and exact multi-token IQ down rows (`iq_exact_256_rows`
    // and `native_down_rows`) against ggml's scalar quantizer and single-token vec_dot, bit for bit.
    {
        constexpr int kRows = 256, kCols = 2304;
        const auto* qa = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
        std::vector<float> h(kCols);
        std::vector<uint8_t> hgot(cpu::kNativeHBytes), href(cpu::kNativeHBytes);
        cpu::NativeFmt qf{};
        std::string qerr;
        if (!cpu::native_fmt(16, 16, kRows, kCols, qf, qerr)) {
            std::printf("native_fmt(16, 16): %s\n", qerr.c_str());
            return 1;
        }
        size_t qdiff = 0;
        for (int trial = 0; trial < 16; ++trial) {
            for (auto& v : h) v = trial == 0 ? 0.f : nd(rng);
            cpu::native_quant_h(qf, h.data(), hgot.data());
            qa->from_float(h.data(), href.data(), kCols);
            qdiff += std::memcmp(hgot.data(), href.data(), qf.h_bytes) != 0;
        }
        if (qdiff) { std::printf("FAIL: native_quant_h Q8_K differs from ggml ref (%zu trials)\n", qdiff); ++bad; }

        for (int type : {16, 17, 18, 21, 22, 23}) {
            cpu::NativeFmt f{};
            std::string err;
            if (!cpu::native_fmt(type, type, kRows, kCols, f, err)) {
                std::printf("native_fmt(%d, %d): %s\n", type, type, err.c_str());
                return 1;
            }
            std::vector<uint8_t> blob(f.bytes);
            fill(blob, type, 700 + (uint64_t) type, 0);
            std::vector<std::vector<uint8_t>> hq(MAXT, std::vector<uint8_t>(cpu::kNativeHBytes));
            const void* hp[MAXT];
            for (int t = 0; t < MAXT; ++t) {
                for (auto& v : h) v = nd(rng);
                cpu::native_quant_h(f, h.data(), hq[(size_t) t].data());
                hp[t] = hq[(size_t) t].data();
            }
            const auto* tc = ggml_get_type_traits_cpu((ggml_type) type);
            std::vector<std::vector<float>> ref(MAXT, std::vector<float>(kRows));
            for (int t = 0; t < MAXT; ++t)
                for (int r = 0; r < kRows; ++r)
                    tc->vec_dot(kCols, &ref[(size_t) t][(size_t) r], 0,
                                blob.data() + f.down_off + (size_t) r * f.d_row, 0, hp[t], 0, 1);

            size_t exact_diff = 0;
            constexpr float kGuard = -777.f;
            constexpr int r0 = 7, r1 = kRows - 11;
            for (int nt = 1; nt <= MAXT; ++nt) {
                std::vector<std::vector<float>> out(nt, std::vector<float>(kRows, kGuard));
                float* op[MAXT];
                for (int t = 0; t < nt; ++t) op[t] = out[(size_t) t].data();
                for (int v = 0; v < (vnni ? 2 : 1); ++v) {
                    auto fn = v ? cpu::iq_exact_256_rows_vnni : cpu::iq_exact_256_rows_base;
                    for (int t = 0; t < nt; ++t) std::fill(out[(size_t) t].begin(), out[(size_t) t].end(), kGuard);
                    fn(type, blob.data() + f.down_off, f.d_row, kCols, hp, nt, op, r0, r1);
                    for (int t = 0; t < nt; ++t)
                        for (int r = 0; r < kRows; ++r) {
                            const float want = (r >= r0 && r < r1) ? ref[(size_t) t][(size_t) r] : kGuard;
                            exact_diff += std::memcmp(&out[(size_t) t][(size_t) r], &want, 4) != 0;
                        }
                    ++compared;
                }
                for (int t = 0; t < nt; ++t) std::fill(out[(size_t) t].begin(), out[(size_t) t].end(), kGuard);
                cpu::native_down_rows(f, blob.data(), hp, nt, op, r0, r1);
                for (int t = 0; t < nt; ++t)
                    for (int r = 0; r < kRows; ++r) {
                        const float want = (r >= r0 && r < r1) ? ref[(size_t) t][(size_t) r] : kGuard;
                        exact_diff += std::memcmp(&out[(size_t) t][(size_t) r], &want, 4) != 0;
                    }
            }
            if (exact_diff) {
                std::printf("FAIL: type %d exact down rows differ from ggml (%zu values)\n", type, exact_diff);
                ++bad;
            }
        }
        std::printf("  exact IQ down rows & Q8_K quant_h (cols=%d): %s\n", kCols, bad ? "FAIL" : "bit-exact ok");
    }
    // Exact multi-token AVX2 IQ gate/up dispatch (limit, softcap, GELU; uniform & mixed) + multi-chunk nt/edge checks.
    {
        constexpr int kCols = 512, kRows = 256, kMaxNt = 13;
        std::vector<std::vector<uint8_t>> acts(kMaxNt, std::vector<uint8_t>(cpu::kNativeActBytes));
        std::vector<std::vector<float>> actf(kMaxNt, std::vector<float>(kCols));
        const void* ap[kMaxNt];
        for (int t = 0; t < kMaxNt; ++t) {
            std::vector<float> x(kCols);
            for (auto& v : x) v = nd(rng);
            cpu::quantize_q8_K_avx2(x.data(), acts[(size_t) t].data(), kCols);
            dequant_q8_K(acts[(size_t) t].data(), actf[(size_t) t].data(), kCols);
            ap[t] = acts[(size_t) t].data();
        }
        const auto run_pair = [&](int gu_type, int up_type) {
            cpu::NativeFmt base_f{};
            std::string err;
            if (!cpu::native_fmt(gu_type, gu_type, kCols, kRows, base_f, err, 0.f, up_type)) {
                std::printf("native_fmt(%d, %d): %s\n", gu_type, up_type, err.c_str());
                ++bad;
                return;
            }
            std::vector<uint8_t> blob(base_f.bytes);
            fill(blob, gu_type, 900 + (uint64_t) gu_type * 31 + (uint64_t) up_type, 0);
            if (up_type != gu_type) {
                std::vector<uint8_t> up_blob(base_f.up_row * (size_t) kRows);
                fill(up_blob, up_type, 1300 + (uint64_t) up_type, 0);
                std::memcpy(blob.data() + base_f.up_off, up_blob.data(), up_blob.size());
            }
            const auto* tg = ggml_get_type_traits_cpu((ggml_type) gu_type);
            const auto* tu = ggml_get_type_traits_cpu((ggml_type) up_type);
            const auto* tr = ggml_get_type_traits((ggml_type) gu_type);
            std::vector<std::vector<float>> g_ref(kMaxNt, std::vector<float>(kRows)),
                u_ref(kMaxNt, std::vector<float>(kRows));
            for (int t = 0; t < kMaxNt; ++t)
                for (int r = 0; r < kRows; ++r) {
                    tg->vec_dot(kCols, &g_ref[(size_t) t][(size_t) r], 0, blob.data() + (size_t) r * base_f.gu_row, 0,
                                ap[t], 0, 1);
                    tu->vec_dot(kCols, &u_ref[(size_t) t][(size_t) r], 0,
                                blob.data() + base_f.up_off + (size_t) r * base_f.up_row, 0, ap[t], 0, 1);
                }

            constexpr float kGuard = -777.f;
            constexpr int r0 = 5, r1 = kRows - 7;
            if (gu_type == up_type) {
                Stats st;
                std::vector<float> wrow(kCols);
                for (int nt : {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13}) {
                    std::vector<std::vector<float>> out(kMaxNt, std::vector<float>(kRows, kGuard));
                    float* op[kMaxNt];
                    for (int t = 0; t < kMaxNt; ++t) op[t] = out[(size_t) t].data();
                    for (int v = 0; v < (vnni ? 2 : 1); ++v) {
                        auto fn = v ? cpu::iq_exact_256_rows_vnni : cpu::iq_exact_256_rows_base;
                        for (int t = 0; t < kMaxNt; ++t)
                            std::fill(out[(size_t) t].begin(), out[(size_t) t].end(), kGuard);
                        fn(gu_type, blob.data(), base_f.gu_row, kCols, ap, nt, op, r0, r1);
                        size_t diff = 0;
                        for (int t = 0; t < kMaxNt; ++t)
                            for (int r = 0; r < kRows; ++r) {
                                const float want = (t < nt && r >= r0 && r < r1) ? g_ref[(size_t) t][(size_t) r] : kGuard;
                                diff += std::memcmp(&out[(size_t) t][(size_t) r], &want, 4) != 0;
                            }
                        ++compared;
                        if (diff) {
                            std::printf("FAIL: iq_exact_256_rows(%d) %s nt=%d differs (%zu)\n", gu_type,
                                        v ? "vnni" : "base", nt, diff);
                            ++bad;
                        }
                        if (nt == 6 && v == 0) {
                            for (int r : {r0, r0 + 17, r1 - 1}) {
                                tr->to_float(blob.data() + (size_t) r * base_f.gu_row, wrow.data(), kCols);
                                for (int t = 0; t < nt; ++t) {
                                    double want = 0;
                                    for (int i = 0; i < kCols; ++i)
                                        want += (double) wrow[(size_t) i] * (double) actf[(size_t) t][(size_t) i];
                                    st.add(out[(size_t) t][(size_t) r], want);
                                }
                            }
                        }
                    }
                    if (nt >= 2 && nt <= 8) {
                        const void* rap[kMaxNt];
                        for (int t = 0; t < nt; ++t) rap[t] = ap[nt - 1 - t];
                        for (int t = 0; t < nt; ++t)
                            std::fill(out[(size_t) t].begin(), out[(size_t) t].end(), kGuard);
                        cpu::iq_exact_256_rows(gu_type, blob.data(), base_f.gu_row, kCols, rap, nt, op, r0, r1);
                        size_t pos_diff = 0;
                        for (int t = 0; t < nt; ++t)
                            for (int r = r0; r < r1; ++r)
                                pos_diff += std::memcmp(&out[(size_t) t][(size_t) r],
                                                        &g_ref[(size_t) (nt - 1 - t)][(size_t) r], 4) != 0;
                        ++compared;
                        if (pos_diff) {
                            std::printf("FAIL: iq_exact_256_rows(%d) position invariance nt=%d (%zu)\n", gu_type, nt,
                                        pos_diff);
                            ++bad;
                        }
                    }
                }
                // Empty row-range no-op (r0 >= r1).
                std::vector<std::vector<float>> out_empty(4, std::vector<float>(kRows, kGuard));
                float* op_e[4];
                for (int t = 0; t < 4; ++t) op_e[t] = out_empty[(size_t) t].data();
                cpu::iq_exact_256_rows(gu_type, blob.data(), base_f.gu_row, kCols, ap, 4, op_e, 10, 10);
                cpu::iq_exact_256_rows(gu_type, blob.data(), base_f.gu_row, kCols, ap, 4, op_e, 12, 10);
                for (int t = 0; t < 4; ++t)
                    for (float v : out_empty[(size_t) t])
                        if (std::memcmp(&v, &kGuard, 4) != 0) {
                            std::printf("FAIL: iq_exact_256_rows(%d) empty range wrote sentinel\n", gu_type);
                            ++bad;
                            break;
                        }
                std::printf("  exact IQ256 type %2d vs double ref: max abs %.3g rel %.3g\n", gu_type, st.max_abs,
                            st.max_rel);
                if (st.max_rel > 1e-4) {
                    std::printf("FAIL: exact IQ256 type %d double ref rel %.3g > 1e-4\n", gu_type, st.max_rel);
                    ++bad;
                }
            }

            struct ModeCfg {
                const char* name;
                float limit;
                float gcap;
                float ucap;
                bool gelu;
            };
            const ModeCfg cfgs[] = {
                {"limit=7", 7.f, 0.f, 0.f, false},
                {"softcap", 0.f, 20.f, 30.f, false},
                {"gelu", 0.f, 0.f, 0.f, true},
            };
            for (const ModeCfg& cfg : cfgs) {
                cpu::NativeFmt f = base_f;
                f.swiglu_limit = cfg.limit;
                f.gate_softcap = cfg.gcap;
                f.up_softcap = cfg.ucap;
                f.gelu = cfg.gelu;
                const cpu::SwiGlu glu{f.swiglu_limit, f.gate_softcap, f.up_softcap, f.gelu};
                for (int nt : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13}) {
                    std::vector<std::vector<float>> out(kMaxNt, std::vector<float>(kRows, kGuard));
                    float* op[kMaxNt];
                    for (int t = 0; t < kMaxNt; ++t) op[t] = out[(size_t) t].data();
                    cpu::native_gu_rows(f, blob.data(), ap, nt, op, r0, r1);
                    size_t diff = 0;
                    for (int t = 0; t < kMaxNt; ++t)
                        for (int r = 0; r < kRows; ++r) {
                            const float want = (t < nt && r >= r0 && r < r1)
                                                   ? cpu::swiglu(glu, g_ref[(size_t) t][(size_t) r],
                                                                 u_ref[(size_t) t][(size_t) r])
                                                   : kGuard;
                            diff += std::memcmp(&out[(size_t) t][(size_t) r], &want, 4) != 0;
                        }
                    ++compared;
                    if (diff) {
                        std::printf("FAIL: native_gu_rows(%d,%d) %s nt=%d differs (%zu)\n", gu_type, up_type,
                                    cfg.name, nt, diff);
                        ++bad;
                    }
                }
            }
        };
        for (int type : {16, 17, 18, 21, 22, 23}) run_pair(type, type);
        run_pair(16, 17);
        run_pair(18, 21);
        run_pair(22, 23);
        std::printf("  exact IQ256 gate/up (limit=7, softcap, gelu; uniform & mixed): %s\n", bad ? "FAIL" : "bit-exact ok");
    }
    bad += check_q8_1_finite(avx512);
    bad += check_q8_k_edge(avx512);
    bad += check_multitoken_bounds(vnni, avx512);
    std::printf("iq_avx2_test: %d base/vnni and gathered-row comparisons, %d failures\n", compared, bad);

    if (bench) {   // 200 gate/up rows (the pool's task) per call, the arena far larger than the caches
        for (int type : {22, 18, 21}) {
            cpu::NativeFmt f;
            std::string err;
            cpu::native_fmt(type, 20, H, FF, f, err);
            std::vector<uint8_t> blob(2 * f.up_off);
            fill(blob, type, 5, 0);
            std::vector<uint8_t> act(cpu::kNativeActBytes);
            std::vector<float> x(H);
            for (auto& v : x) v = nd(rng);
            cpu::native_quant_act(f, x.data(), act.data());
            for (int nt : {1, 2, 4}) {
                const void* ap[MAXT];
                for (int t = 0; t < nt; ++t) ap[t] = act.data();
                std::vector<std::vector<float>> ff(nt, std::vector<float>(FF));
                float* fp[MAXT];
                for (int t = 0; t < nt; ++t) fp[t] = ff[(size_t) t].data();
                for (int v = 0; v < (vnni ? 2 : 1); ++v)
                    for (int m = 0; m <= 1; ++m) {
                        auto fn = v ? cpu::iq256_gu_rows_mode_vnni : cpu::iq256_gu_rows_mode_base;
                        const int reps = 400;
                        const double t0 = now_ms();
                        for (int r = 0; r < reps; ++r) fn(m, type, blob.data(), f.gu_row, f.up_off, H, ap, nt, fp, 0, 200);
                        const double ms = now_ms() - t0;
                        std::printf("  type %2d nt %d %s mode %d: %.2f GB/s (in cache, one thread)\n", type, nt,
                                    v ? "vnni" : "base", m, (double) reps * 400.0 * (double) f.gu_row / (ms * 1e6));
                    }
            }
        }
    }
    if (bench) {   // one expert's down rows (2560) per call, one thread, the expert in cache
        cpu::NativeFmt f;
        std::string err;
        cpu::native_fmt(22, 20, H, FF, f, err);
        std::vector<uint8_t> blob(f.d_row * (size_t) H), q2blob((size_t) FF / 64 * 18 * H);
        fill(blob, 20, 6, 0);
        std::mt19937_64 wr(7);
        for (auto& b : q2blob) b = (uint8_t) wr();
        for (size_t b = 0; b + 18 <= q2blob.size(); b += 18) { const uint16_t d = 0x2800; std::memcpy(&q2blob[b], &d, 2); }
        std::vector<uint8_t> hq(cpu::kNativeHBytes);
        cpu::ActQ a;
        std::vector<float> h(FF);
        for (auto& v : h) v = nd(rng);
        cpu::native_quant_h(f, h.data(), hq.data());
        cpu::act_quant_q8_1_avx2(h.data(), FF, a);
        for (int nt : {1, 2, 4}) {
            const void* hp[MAXT];
            const cpu::ActQ* ap[MAXT];
            for (int t = 0; t < nt; ++t) { hp[t] = hq.data(); ap[t] = &a; }
            std::vector<std::vector<float>> o(nt, std::vector<float>(H));
            float* op[MAXT];
            for (int t = 0; t < nt; ++t) op[t] = o[(size_t) t].data();
            for (int v = 0; v < (vnni ? 2 : 1); ++v) {
                auto fi = v ? cpu::iq4nl256_down_rows_vnni : cpu::iq4nl256_down_rows_base;
                auto fq = v ? cpu::q2_0_gguf_rows_multi_avx2_vnni : cpu::q2_0_gguf_rows_multi_avx2_base;
                const int reps = 200;
                for (int r = 0; r < 5; ++r) fi(blob.data(), f.d_row, FF, hp, nt, op, 0, H);
                double t0 = now_ms();
                for (int r = 0; r < reps; ++r) fi(blob.data(), f.d_row, FF, hp, nt, op, 0, H);
                const double ui = (now_ms() - t0) * 1e3 / reps;
                for (int r = 0; r < 5; ++r) fq(q2blob.data(), (size_t) FF / 64 * 18, FF / 64, ap, nt, op, 0, H);
                t0 = now_ms();
                for (int r = 0; r < reps; ++r) fq(q2blob.data(), (size_t) FF / 64 * 18, FF / 64, ap, nt, op, 0, H);
                const double uq = (now_ms() - t0) * 1e3 / reps;
                std::printf("  down nt %d %s: IQ4_NL %.1f us (%.2f GB/s), Q2_0 %.1f us (%.2f GB/s) per expert (in cache, one thread)\n",
                            nt, v ? "vnni" : "base", ui, (double) blob.size() / ui / 1e3, uq, (double) q2blob.size() / uq / 1e3);
            }
        }
        // exact AVX2/VNNI IQ down rows & Q8_K quant_h (5120x2304, DeepSeek-V4.1-Flash expert down shape)
        constexpr int kBenchRows = 5120, kBenchCols = 2304;
        const ggml_type_traits_cpu* tq8k = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
        std::vector<float> hq_src(kBenchCols);
        for (auto& v : hq_src) v = nd(rng);
        std::vector<uint8_t> q8_buf(cpu::kNativeHBytes);
        for (int r = 0; r < 50; ++r) tq8k->from_float(hq_src.data(), q8_buf.data(), kBenchCols);
        double t0 = now_ms();
        for (int r = 0; r < 5000; ++r) tq8k->from_float(hq_src.data(), q8_buf.data(), kBenchCols);
        const double q_ggml_us = (now_ms() - t0) * 1e3 / 5000.0;
        for (int r = 0; r < 50; ++r) cpu::quantize_q8_K_avx2(hq_src.data(), q8_buf.data(), kBenchCols);
        t0 = now_ms();
        for (int r = 0; r < 5000; ++r) cpu::quantize_q8_K_avx2(hq_src.data(), q8_buf.data(), kBenchCols);
        const double q_avx2_us = (now_ms() - t0) * 1e3 / 5000.0;
        std::printf("  bench quant_h Q8_K (cols=%d): ggml %.2f us, avx2 %.2f us (%.2fx)\n", kBenchCols, q_ggml_us,
                    q_avx2_us, q_ggml_us / q_avx2_us);
        for (int type : {16, 17, 18, 21, 22, 23}) {
            cpu::NativeFmt df;
            if (!cpu::native_fmt(16, type, kBenchRows, kBenchCols, df, err)) continue;
            const ggml_type_traits_cpu* tr = ggml_get_type_traits_cpu((ggml_type) type);
            std::vector<uint8_t> dblob((size_t) kBenchRows * df.d_row);
            fill(dblob, type, 1700 + (uint64_t) type, 0);
            std::vector<std::vector<uint8_t>> acts(6, std::vector<uint8_t>(cpu::kNativeHBytes));
            for (int t = 0; t < 6; ++t) cpu::quantize_q8_K_avx2(hq_src.data(), acts[(size_t) t].data(), kBenchCols);
            for (int nt : {2, 4, 6}) {
                const void* hp2[6];
                std::vector<std::vector<float>> out2(nt, std::vector<float>(kBenchRows));
                float* op2[6];
                for (int t = 0; t < nt; ++t) { hp2[t] = acts[(size_t) t].data(); op2[t] = out2[(size_t) t].data(); }
                const int reps = 20;
                t0 = now_ms();
                for (int r = 0; r < reps; ++r)
                    for (int row = 0; row < kBenchRows; ++row) {
                        const uint8_t* dr = dblob.data() + (size_t) row * df.d_row;
                        for (int t = 0; t < nt; ++t) tr->vec_dot(kBenchCols, &op2[t][row], 0, dr, 0, hp2[t], 0, 1);
                    }
                const double ggml_us = (now_ms() - t0) * 1e3 / reps;
                for (int v = 0; v < (vnni ? 2 : 1); ++v) {
                    auto fn = v ? cpu::iq_exact_256_rows_vnni : cpu::iq_exact_256_rows_base;
                    fn(type, dblob.data(), df.d_row, kBenchCols, hp2, nt, op2, 0, kBenchRows);
                    t0 = now_ms();
                    for (int r = 0; r < reps; ++r) fn(type, dblob.data(), df.d_row, kBenchCols, hp2, nt, op2, 0, kBenchRows);
                    const double us = (now_ms() - t0) * 1e3 / reps;
                    std::printf("  bench down type %2d (%dx%d) nt=%d %s: ggml %7.1f us, exact %7.1f us (%.2fx, %.2f GB/s)\n",
                                type, kBenchRows, kBenchCols, nt, v ? "vnni" : "base", ggml_us, us, ggml_us / us,
                                (double) dblob.size() / us / 1e3);
                }
            }
        }
        // Exact AVX2 IQ gate/up benchmark (2304x5120, limit=7.0, single thread)
        constexpr int kGuCols = 5120, kGuRows = 2304;
        std::vector<float> gx(kGuCols);
        for (auto& v : gx) v = nd(rng);
        std::vector<std::vector<uint8_t>> gacts(MAXT, std::vector<uint8_t>(cpu::kNativeActBytes));
        const void* gap[MAXT];
        for (int t = 0; t < MAXT; ++t) {
            cpu::quantize_q8_K_avx2(gx.data(), gacts[(size_t) t].data(), kGuCols);
            gap[t] = gacts[(size_t) t].data();
        }
        const cpu::SwiGlu glu7{7.f, 0.f, 0.f, false};
        for (int type : {16, 17, 18, 21, 22, 23}) {
            cpu::NativeFmt gf{};
            if (!cpu::native_fmt(type, type, kGuCols, kGuRows, gf, err, 7.f)) continue;
            const auto* tr = ggml_get_type_traits_cpu((ggml_type) type);
            std::vector<uint8_t> gblob(2 * gf.up_off);
            fill(gblob, type, 2100 + (uint64_t) type, 0);
            for (int nt : {1, 2, 4, 6, 8}) {
                std::vector<std::vector<float>> out(nt, std::vector<float>(kGuRows));
                float* op[MAXT];
                for (int t = 0; t < nt; ++t) op[t] = out[(size_t) t].data();
                const int reps = 5;
                auto run_ggml = [&] {
                    for (int row = 0; row < kGuRows; ++row) {
                        const uint8_t* gr = gblob.data() + (size_t) row * gf.gu_row;
                        const uint8_t* ur = gblob.data() + gf.up_off + (size_t) row * gf.up_row;
                        for (int t = 0; t < nt; ++t) {
                            float g = 0.f, u = 0.f;
                            tr->vec_dot(kGuCols, &g, 0, gr, 0, gap[t], 0, 1);
                            tr->vec_dot(kGuCols, &u, 0, ur, 0, gap[t], 0, 1);
                            op[t][row] = cpu::swiglu(glu7, g, u);
                        }
                    }
                };
                run_ggml();
                double t0 = now_ms();
                for (int r = 0; r < reps; ++r) run_ggml();
                const double ggml_us = (now_ms() - t0) * 1e3 / reps;
                cpu::native_gu_rows(gf, gblob.data(), gap, nt, op, 0, kGuRows);
                t0 = now_ms();
                for (int r = 0; r < reps; ++r) cpu::native_gu_rows(gf, gblob.data(), gap, nt, op, 0, kGuRows);
                const double fast_us = (now_ms() - t0) * 1e3 / reps;
                std::printf("  bench exact gu type %2d (%dx%d limit=7) nt=%d: ggml %8.1f us, native %8.1f us (%.2fx, %.2f GB/s)\n",
                            type, kGuRows, kGuCols, nt, ggml_us, fast_us, ggml_us / fast_us,
                            (double) gblob.size() / fast_us / 1e3);
            }
        }
    }
    return bad == 0 ? 0 : 1;
}
