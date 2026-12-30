// tests/kernels/stq_pair1_parity.cpp - the STQ-Trellis (PAIR1) codec and rows: the shipped fixture tiles at every even
// rate (Sushi's exl3_pair1_tiles.safetensors, decoded checksums), exhaustive codebook overflow-bound check across all
// 25 W16 and 11 W18 rates, SIMD ISA parity (AVX2 / AVX2-VNNI / AVX-512 / NEON bit-exact with scalar),
// the expert against a double-precision reference, every token position of every group size, and no access outside the
// buffers (guard pages).
//
//     build/stq_pair1_parity [--bench | --bench-w18]
#include "exl3_reference.hpp"
#include "stq_pair1_fixtures.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "../platform/guard_pages.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cpu = basalt::kernels::cpu;
namespace k = basalt::kernels;
using namespace exl3_reference;

namespace {

constexpr double kRelTol = 1e-3;
constexpr double kRowTol = 1e-2;
constexpr cpu::Exl3Isa kIsas[] = {cpu::Exl3Isa::scalar, cpu::Exl3Isa::avx2, cpu::Exl3Isa::avx512, cpu::Exl3Isa::neon};

using namespace stq_pair1_fixtures;

struct Err {
    double max_abs = 0, rel = 0, row = 0;
};
Err err_of(const std::vector<float>& a, const std::vector<double>& b, size_t row_len = H) {
    Err e;
    double n = 0, d = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = std::fabs((double) a[i] - b[i]);
        if (x > e.max_abs) e.max_abs = x;
        n += x;
        d += std::fabs(b[i]);
    }
    e.rel = n / (d + 1e-30);
    for (size_t t0 = 0; t0 < a.size(); t0 += row_len) {
        double mean = 0;
        for (size_t i = t0; i < t0 + row_len; ++i) mean += std::fabs(b[i]) / (double) row_len;
        for (size_t i = t0; i < t0 + row_len; ++i) {
            const double r = std::fabs((double) a[i] - b[i]) / std::fmax(std::fabs(b[i]), mean + 1e-30);
            if (r > e.row) e.row = r;
        }
    }
    return e;
}

// the PAIR1 expert on `nt` tokens of x, gate/up rows in `parts` ranges and down rows in parts + 1
void cpu_expert(const cpu::NativeFmt& f, cpu::Exl3Isa isa, const uint8_t* blob, const float* x, int nt, int parts,
                std::vector<float>& out) {
    std::vector<std::vector<float>> ff((size_t) nt, std::vector<float>((size_t) FF));
    const float* xp[cpu::kExl3MaxTokens];
    const float* hp[cpu::kExl3MaxTokens];
    float* fp[cpu::kExl3MaxTokens];
    float* op[cpu::kExl3MaxTokens];
    out.assign((size_t) nt * H, 0.f);
    for (int t = 0; t < nt; ++t) {
        xp[t] = x + (size_t) t * H;
        fp[t] = ff[(size_t) t].data();
        hp[t] = fp[t];
        op[t] = out.data() + (size_t) t * H;
    }
    for (int p = 0; p < parts; ++p) cpu::stq_gu_rows(isa, f, blob, xp, nt, fp, FF * p / parts, FF * (p + 1) / parts);
    for (int p = 0; p <= parts; ++p) cpu::stq_down_rows(isa, f, blob, hp, nt, op, H * p / (parts + 1), H * (p + 1) / (parts + 1));
}

// the fixture tiles at rates 44 .. 64 decoded with the 18-bit window, checksummed
int fixture_w18_checks() {
    int failures = 0;
    size_t at = 0;
    for (const Rate& r : kPairRates) {
        if (r.n < 44) {
            at += (size_t) 3 * r.n;
            continue;
        }
        uint32_t sum = 0;
        for (int t = 0; t < 3; ++t) {
            std::vector<uint8_t> tile((size_t) 2 * r.n);
            for (int i = 0; i < r.n; ++i) {
                const uint16_t w = kPairTiles[at + (size_t) t * r.n + i];
                std::memcpy(tile.data() + 2 * i, &w, 2);
            }
            float wv[256];
            const cpu::StqPair& p = cpu::stq_pair_row(r.n);
            uint32_t cw[128];
            cpu::stq_tile_codewords(tile.data(), r.n, cpu::kStqPairW18Window, cw);
            for (int j = 0; j < 128; ++j) {
                uint16_t w0, w1;
                cpu::stq_decode_pair(cw[j], p, w0, w1);
                const int in = 2 * ((j / 4) % 4) + 8 * (j % 2), out = j / 16 + 8 * ((j % 4) / 2);
                wv[16 * in + out] = k::f32_from_f16(w0);
                wv[16 * (in + 1) + out] = k::f32_from_f16(w1);
            }
            for (int i = 0; i < 256; ++i) sum += (uint32_t) (i + 1) * k::f16_from_f32(wv[i]);
        }
        uint32_t want = 0;
        for (const Rate& w : kPairW18Rates)
            if (w.n == r.n) want = w.sum;
        if (sum != want) {
            std::printf("  fixture W18 n %d: checksum %08x, expected %08x\n", r.n, sum, want);
            ++failures;
        }
        at += (size_t) 3 * r.n;
    }
    std::printf("fixture tiles at rates 44..64 with the W18 window: %s\n", failures ? "DIFFER" : "equal");
    return failures;
}

// the PAIR1 type/window helpers and the W16/W18 id tables
int type_window_checks() {
    int failures = 0;
    auto expect = [&](bool cond, const char* what) {
        if (!cond) {
            std::printf("  type/window: %s\n", what);
            ++failures;
        }
    };
    for (int n = cpu::kStqPairMinN; n <= cpu::kStqPairMaxN; n += 2) {
        const int t = pair_type_of(n, 16);
        expect(cpu::stq_pair_supported(t), "W16 id not supported");
        expect(cpu::stq_pair_n(t) == n, "W16 n mismatch");
        expect(cpu::stq_pair_window(t) == 16, "W16 window mismatch");
        expect(!cpu::stq_pair_is_w18(t), "W16 flagged as W18");
    }
    expect(cpu::stq_pair_n(213) == 16 && cpu::stq_pair_n(214) == 18 && cpu::stq_pair_n(215) == 20 &&
               cpu::stq_pair_n(216) == 22 && cpu::stq_pair_type_from_n(16) == 213 &&
               cpu::stq_pair_type_from_n(22) == 216 && cpu::stq_pair_type_from_n(24) == 192 &&
               cpu::stq_pair_type_from_n(64) == 212 && cpu::stq_pair_type_from_n(17) == 0 &&
               cpu::stq_pair_type_from_n(66) == 0 && cpu::stq_pair_supported(213) &&
               cpu::stq_pair_supported(214) && cpu::stq_pair_supported(215) && cpu::stq_pair_supported(216),
           "sub-24 type/n mapping");
    for (int n = 44; n <= 64; n += 2) {
        const int t = pair_type_of(n, 18);
        expect(cpu::stq_pair_supported(t), "W18 id not supported");
        expect(cpu::stq_pair_n(t) == n, "W18 n mismatch");
        expect(cpu::stq_pair_window(t) == 18, "W18 window mismatch");
        expect(cpu::stq_pair_is_w18(t), "W18 not flagged as W18");
        expect(cpu::stq_pair_matrix_bytes(t, H, FF) == cpu::stq_pair_matrix_bytes(pair_type_of(n, 16), H, FF),
               "W18 and W16 trellis bytes differ");
    }
    expect(!cpu::stq_pair_supported(191) && !cpu::stq_pair_supported(228) && !cpu::stq_pair_supported(0),
           "out-of-range ids accepted");
    expect(cpu::stq_pair_n(191) == 0 && cpu::stq_pair_n(228) == 0 && cpu::stq_pair_window(191) == 0 &&
               cpu::stq_pair_window(228) == 0 && !cpu::stq_pair_is_w18(191) && !cpu::stq_pair_is_w18(228),
           "out-of-range id helpers not zero");
    int rates = 0;
    for (int t = 0; t < 256; ++t)
        if (cpu::exl3_supported(t) || cpu::stq_pair_supported(t)) ++rates;
    expect(rates == cpu::kExl3MaxRateBuckets, "v8 bucket count must cover every supported type");
    // W16 ids are 192..216, W18 ids are 217..227, no overlap
    expect(cpu::stq_pair_window(212) == 16 && cpu::stq_pair_window(213) == 16 &&
               cpu::stq_pair_window(216) == 16 && cpu::stq_pair_window(217) == 18,
           "type id boundary 212/213/216/217");
    // a mixed W16 gate/up with a W18 down (and the reverse) is a valid native_fmt layer
    cpu::NativeFmt f;
    std::string err;
    const int gu16 = pair_type_of(46, 16), d18 = pair_type_of(48, 18);
    expect(cpu::native_fmt(gu16, d18, H, FF, f, err) && f.gu_type == gu16 && f.d_type == d18,
           "native_fmt refused W16 gate/up + W18 down");
    expect(cpu::native_fmt(pair_type_of(48, 18), pair_type_of(44, 16), H, FF, f, err),
           "native_fmt refused W18 gate/up + W16 down");
    std::printf("PAIR1 type/window helpers (W16 192..216, W18 217..227, mixed native_fmt): %s\n",
                failures ? "FAIL" : "ok");
    return failures;
}

// the fixture tiles decoded, checksummed
int fixture_checks() {
    int failures = 0;
    size_t at = 0;
    for (const Rate& r : kPairRates) {
        const size_t words = (size_t) 3 * r.n;
        std::vector<uint8_t> tile((size_t) 2 * r.n);
        uint32_t sum = 0;
        for (int t = 0; t < 3; ++t) {
            for (int i = 0; i < r.n; ++i) {
                const uint16_t w = kPairTiles[at + (size_t) t * r.n + i];
                std::memcpy(tile.data() + 2 * i, &w, 2);
            }
            float wv[256];
            const cpu::StqPair& p = cpu::stq_pair_row(r.n);
            uint16_t cw[128];
            cpu::stq_tile_codewords(tile.data(), r.n, cw);
            for (int j = 0; j < 128; ++j) {
                uint16_t w0, w1;
                cpu::stq_decode_pair(cw[j], p, w0, w1);
                const int in = 2 * ((j / 4) % 4) + 8 * (j % 2), out = j / 16 + 8 * ((j % 4) / 2);
                wv[16 * in + out] = k::f32_from_f16(w0);
                wv[16 * (in + 1) + out] = k::f32_from_f16(w1);
            }
            for (int i = 0; i < 256; ++i) sum += (uint32_t) (i + 1) * k::f16_from_f32(wv[i]);
        }
        if (sum != r.sum) {
            std::printf("  fixture n %d: checksum %08x, expected %08x\n", r.n, sum, r.sum);
            ++failures;
        }
        at += words;
    }
    std::printf("fixture tiles at 21 even rates (Sushi's exl3_pair1_tiles): %s\n", failures ? "DIFFER" : "equal");
    return failures;
}

// the dequantizer against the fixture's row-major weights (the same decode, through stq_dequant_inner)
int dequant_checks() {
    int failures = 0;
    size_t at = 0;
    for (const Rate& r : kPairRates) {
        std::vector<uint8_t> w((size_t) 2 * r.n);   // one 16 x 16 tile
        for (int i = 0; i < r.n; ++i) {
            const uint16_t v = kPairTiles[at + i];
            std::memcpy(w.data() + 2 * i, &v, 2);
        }
        std::vector<float> inner((size_t) 16 * 16);
        cpu::stq_dequant_inner(cpu::stq_pair_type_from_n(r.n), w.data(), 16, 16, inner.data());
        // the reference: each pair's two fp16 weights at (in, out) and (in + 1, out), out-major
        uint16_t cw[128];
        cpu::stq_tile_codewords(w.data(), r.n, cw);
        const cpu::StqPair& p = cpu::stq_pair_row(r.n);
        for (int j = 0; j < 128; ++j) {
            uint16_t w0, w1;
            cpu::stq_decode_pair(cw[j], p, w0, w1);
            const int in = 2 * ((j / 4) % 4) + 8 * (j % 2), out = j / 16 + 8 * ((j % 4) / 2);
            if (k::f16_from_f32(inner[(size_t) out * 16 + in]) != w0 ||
                k::f16_from_f32(inner[(size_t) out * 16 + in + 1]) != w1) {
                std::printf("  dequant n %d pair %d: DIFFER\n", r.n, j);
                ++failures;
            }
        }
        at += (size_t) 3 * r.n;
    }
    std::printf("stq_dequant_inner at 21 even rates: %s\n", failures ? "DIFFER" : "equal");
    return failures;
}

// the W18 dequantizer against the 18-bit reference decode of the fixture tiles (rates 44..64)
int dequant_w18_checks() {
    int failures = 0;
    size_t at = 0;
    for (const Rate& r : kPairRates) {
        if (r.n < 44) {
            at += (size_t) 3 * r.n;
            continue;
        }
        std::vector<uint8_t> w((size_t) 2 * r.n);
        for (int i = 0; i < r.n; ++i) {
            const uint16_t v = kPairTiles[at + i];
            std::memcpy(w.data() + 2 * i, &v, 2);
        }
        const int type = pair_type_of(r.n, 18);
        std::vector<float> inner((size_t) 16 * 16);
        cpu::stq_dequant_inner(type, w.data(), 16, 16, inner.data());
        uint32_t cw[128];
        cpu::stq_tile_codewords(w.data(), r.n, cpu::kStqPairW18Window, cw);
        const cpu::StqPair& p = cpu::stq_pair_row(r.n);
        for (int j = 0; j < 128; ++j) {
            uint16_t w0, w1;
            cpu::stq_decode_pair(cw[j], p, w0, w1);
            const int in = 2 * ((j / 4) % 4) + 8 * (j % 2), out = j / 16 + 8 * ((j % 4) / 2);
            if (k::f16_from_f32(inner[(size_t) out * 16 + in]) != w0 ||
                k::f16_from_f32(inner[(size_t) out * 16 + in + 1]) != w1) {
                std::printf("  dequant W18 n %d pair %d: DIFFER\n", r.n, j);
                ++failures;
            }
        }
        at += (size_t) 3 * r.n;
    }
    std::printf("stq_dequant_inner W18 at rates 44..64: %s\n", failures ? "DIFFER" : "equal");
    return failures;
}

// Sub-24 rates have no shipped fixture tiles: a deterministic synthetic tile through the type id (213..216) must
// decode exactly as the manual pair decode of stq_pair_row(n).
int sub24_dequant_checks() {
    int failures = 0;
    for (const int n : {16, 18, 20, 22}) {
        std::vector<uint8_t> w((size_t) 2 * n);
        uint32_t s = 0x9e3779b9u ^ (uint32_t) n;
        for (uint8_t& b : w) { s = s * 1664525u + 1013904223u; b = (uint8_t) (s >> 24); }
        std::vector<float> inner((size_t) 16 * 16);
        cpu::stq_dequant_inner(cpu::stq_pair_type_from_n(n), w.data(), 16, 16, inner.data());
        uint16_t cw[128];
        cpu::stq_tile_codewords(w.data(), n, cw);
        const cpu::StqPair& p = cpu::stq_pair_row(n);
        for (int j = 0; j < 128; ++j) {
            uint16_t w0, w1;
            cpu::stq_decode_pair(cw[j], p, w0, w1);
            const int in = 2 * ((j / 4) % 4) + 8 * (j % 2), out = j / 16 + 8 * ((j % 4) / 2);
            if (k::f16_from_f32(inner[(size_t) out * 16 + in]) != w0 ||
                k::f16_from_f32(inner[(size_t) out * 16 + in + 1]) != w1) {
                std::printf("  sub24 dequant n %d pair %d: DIFFER\n", n, j);
                ++failures;
            }
        }
        if (cpu::stq_pair_row(n).mult != 0x58F41BF3u || cpu::stq_pair_row(n).rot != 3u ||
            cpu::stq_pair_row(n).mask0 != 0x8ED78C13u || cpu::stq_pair_row(n).mask1 != 0x8EEE8C03u) {
            std::printf("  sub24 n %d: codebook row does not reuse the n24/n26 row\n", n);
            ++failures;
        }
    }
    std::printf("stq_dequant_inner at sub-24 rates 16,18,20,22 (types 213..216): %s\n", failures ? "DIFFER" : "equal");
    return failures;
}

// the refusals native_fmt makes for PAIR1 types
int fmt_checks() {
    int failures = 0;
    cpu::NativeFmt f;
    std::string err;
    const int t = cpu::kStqPairTypeBase + 20;   // n = 64
    auto refuses = [&](const char* what, bool refused) {
        if (!refused) { std::printf("  native_fmt accepted %s\n", what); ++failures; }
    };
    const bool clamp_ok = cpu::native_fmt(t, t, H, FF, f, err, 10.f) && f.swiglu_limit == 10.f;
    if (!clamp_ok) { std::printf("  native_fmt refused SwiGLU limit: %s\n", err.c_str()); ++failures; }
    // DeepSeek-V4.1 geometry (5120 x 2304) with clamped SwiGLU must be accepted
    const bool ds_ok = cpu::native_fmt(t, t, 5120, 2304, f, err, 10.f) && f.swiglu_limit == 10.f &&
                       f.act_bytes == 5120 * 4 && f.h_bytes == 2304 * 4;
    if (!ds_ok) { std::printf("  native_fmt refused 5120x2304 clamped PAIR1: %s\n", err.c_str()); ++failures; }
    refuses("mixed gate/up types", !cpu::native_fmt(t, t, H, FF, f, err, 0.f, t + 1));
    refuses("a PAIR1 gate with a ggml down", !cpu::native_fmt(t, 8, H, FF, f, err));
    refuses("a PAIR1 gate with an EXL3 down", !cpu::native_fmt(t, cpu::kExl3TypeBase + 4, H, FF, f, err));
    refuses("a width that is not whole blocks", !cpu::native_fmt(t, t, H + 64, FF, f, err));
    refuses("a zero n_ff", !cpu::native_fmt(t, t, H, 0, f, err));
    refuses("a negative n_embd", !cpu::native_fmt(t, t, -128, FF, f, err));
    refuses("an odd rate type", !cpu::stq_pair_supported(cpu::kStqPairTypeBase - 1) &&
                                    !cpu::stq_pair_supported(cpu::kStqPairW18TypeBase + 11) &&
                                    cpu::stq_pair_supported(cpu::kStqPairExtTypeBase) && cpu::stq_pair_supported(t));
    // 192..212 keep their n >= 24 meaning; 213..216 are appended for n = 16, 18, 20, 22.
    const bool map_ok = cpu::stq_pair_n(192) == 24 && cpu::stq_pair_n(212) == 64 && cpu::stq_pair_n(213) == 16 &&
                        cpu::stq_pair_n(214) == 18 && cpu::stq_pair_n(215) == 20 && cpu::stq_pair_n(216) == 22 &&
                        cpu::stq_pair_type_from_n(16) == 213 && cpu::stq_pair_type_from_n(22) == 216 &&
                        cpu::stq_pair_type_from_n(24) == 192 && cpu::stq_pair_type_from_n(64) == 212 &&
                        cpu::stq_pair_type_from_n(17) == 0 && cpu::stq_pair_type_from_n(66) == 0 &&
                        cpu::stq_pair_supported(213) && cpu::stq_pair_supported(214) && cpu::stq_pair_supported(215) &&
                        cpu::stq_pair_supported(216);
    if (!map_ok) { std::printf("  PAIR1 type<->n mapping for 192..212 / 213..216: FAIL\n"); ++failures; }
    // Hand-computed: 5120 * 2304 * n / 128 (n16: *1/8, n18: *9/64, n20: *5/32, n22: *11/64).
    const bool bytes_ok = cpu::stq_pair_matrix_bytes(213, 5120, 2304) == (size_t) 1474560 &&
                          cpu::stq_pair_matrix_bytes(214, 5120, 2304) == (size_t) 1658880 &&
                          cpu::stq_pair_matrix_bytes(215, 5120, 2304) == (size_t) 1843200 &&
                          cpu::stq_pair_matrix_bytes(216, 5120, 2304) == (size_t) 2027520;
    if (!bytes_ok) { std::printf("  PAIR1 sub-24 matrix_bytes literals at 5120x2304: FAIL\n"); ++failures; }
    const bool ok = cpu::native_fmt(t, t, H, FF, f, err) && f.gu_act == cpu::kNativeActF32 && f.d_act == cpu::kNativeActF32 &&
                    f.act_bytes == 4 * (size_t) H && f.h_bytes == 4 * (size_t) FF &&
                    f.gu_row == cpu::stq_pair_matrix_bytes(t, H, 1) && f.d_row == cpu::stq_pair_matrix_bytes(t, FF, 1) &&
                    cpu::stq_pair_matrix_bytes(cpu::kStqPairTypeBase + (40 - 24) / 2, 5120, 2304) ==
                        (size_t) 72 * 320 * 2 * 40 * 2;
    if (!ok) { std::printf("  native_fmt of a PAIR1 layer: %s\n", err.c_str()); ++failures; }
    std::printf("native_fmt PAIR1 refusals and the F32 activation form: %s\n", failures ? "FAIL" : "ok");
    return failures;
}

// the whole expert: every ISA bit for bit the scalar one, against a double reference, and every token position
int parity(int n, int window = 16) {
    const int type = pair_type_of(n, window);
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(type, type, H, FF, f, err)) {
        std::printf("n %d w%d: %s\n", n, window, err.c_str());
        return 1;
    }
    int failures = 0;
    std::mt19937 rng(200 + (unsigned) n + (window == 18 ? 1000u : 0u));
    std::vector<uint8_t> blob(f.bytes);
    random_blob(f, blob.data(), rng);
    std::vector<float> x;
    inputs(x, NT, rng);

    // the double reference: the pair-major inner matrices, then the same Hadamard transforms as EXL3
    std::vector<float> g((size_t) H * FF), u((size_t) H * FF), d((size_t) H * FF);
    cpu::stq_dequant_inner(f.gu_type, blob.data(), H, FF, g.data());
    cpu::stq_dequant_inner(f.gu_type, blob.data() + f.up_off, H, FF, u.data());
    cpu::stq_dequant_inner(f.d_type, blob.data() + f.down_off, FF, H, d.data());
    const uint8_t* v = blob.data() + f.bytes - f.tail;
    std::vector<double> want((size_t) NT * H);
    for (int t = 0; t < NT; ++t) {
        std::vector<double> xd(x.begin() + (size_t) t * H, x.begin() + (size_t) (t + 1) * H), gg((size_t) FF),
            uu((size_t) FF), hh((size_t) FF);
        matrix_d(g, v, v + 2 * H, H, FF, xd.data(), gg.data());
        matrix_d(u, v + 2 * (H + FF), v + 2 * (2 * H + FF), H, FF, xd.data(), uu.data());
        for (int r = 0; r < FF; ++r) hh[(size_t) r] = gg[(size_t) r] / (1.0 + std::exp(-gg[(size_t) r])) * uu[(size_t) r];
        matrix_d(d, v + 4 * (H + FF), v + 4 * (H + FF) + 2 * FF, FF, H, hh.data(), want.data() + (size_t) t * H);
    }

    std::vector<float> sc, got;
    cpu_expert(f, cpu::Exl3Isa::scalar, blob.data(), x.data(), NT, 1, sc);
    auto same = [&](const std::string& what, const std::vector<float>& a, const float* b) {
        if (std::memcmp(a.data(), b, a.size() * sizeof(float)) != 0) {
            std::printf("  n %d w%d %s: DIFFER\n", n, window, what.c_str());
            ++failures;
        }
    };
    std::vector<float> pool;
    inputs(pool, cpu::kExl3MaxTokens, rng);
    std::memcpy(pool.data(), x.data(), (size_t) H * sizeof(float));
    for (const cpu::Exl3Isa isa : kIsas) {
        const std::string name = cpu::exl3_isa_name(isa);
        if (!cpu::exl3_isa_ok(isa)) { std::printf("n %d w%d %-6s not on this CPU\n", n, window, name.c_str()); continue; }
        cpu_expert(f, isa, blob.data(), x.data(), NT, 1, got);
        const Err e = err_of(got, want);
        const bool ok = e.rel < kRelTol && e.row < kRowTol;
        std::printf("n %-2d w%d %-6s vs double reference: max abs %.3e rel %.3e worst row %.3e %s\n", n, window,
                    name.c_str(), e.max_abs, e.rel, e.row, ok ? "ok" : "FAIL");
        failures += !ok;
        // Scalar, AVX2, AVX2-VNNI, and AVX-512 all use the same q15 stq_prep and 4-quarter integer accumulation,
        // so every ISA must be bit-exact with scalar.
        same(name + " vs scalar", got, sc.data());
        std::vector<float> got_ranges;
        cpu_expert(f, isa, blob.data(), x.data(), NT, 4, got_ranges);
        same(name + " in row ranges vs whole", got_ranges, got.data());
        std::vector<float> alone;
        cpu_expert(f, isa, blob.data(), pool.data(), 1, 1, alone);
        // a token's row in every group size, at the group's first, middle and last place
        for (int nt = 1; nt <= cpu::kExl3MaxTokens; ++nt)
            for (int p = 0; p < nt; ++p) {
                if (p != 0 && p != nt / 2 && p != nt - 1) continue;
                std::vector<float> grp((size_t) nt * H);
                for (int t = 0; t < nt; ++t)
                    std::memcpy(grp.data() + (size_t) t * H, pool.data() + (size_t) (t == p ? 0 : (t < p ? t + 1 : t)) * H,
                                (size_t) H * sizeof(float));
                cpu_expert(f, isa, blob.data(), grp.data(), nt, 1, got);
                if (std::memcmp(got.data() + (size_t) p * H, alone.data(), (size_t) H * sizeof(float)) != 0) {
                    std::printf("  n %d w%d %s token alone vs at %d of %d: DIFFER\n", n, window, name.c_str(), p, nt);
                    ++failures;
                }
            }
    }
    // NT = 1..8: every group width is bit-exact with the scalar kernel at the same width
    for (const cpu::Exl3Isa isa : kIsas) {
        if (!cpu::exl3_isa_ok(isa)) continue;
        for (int nt = 1; nt <= cpu::kExl3MaxTokens; ++nt) {
            std::vector<float> a, b;
            cpu_expert(f, cpu::Exl3Isa::scalar, blob.data(), pool.data(), nt, 1, a);
            cpu_expert(f, isa, blob.data(), pool.data(), nt, 1, b);
            if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) {
                std::printf("  n %d w%d %s NT=%d: DIFFER\n", n, window, cpu::exl3_isa_name(isa), nt);
                ++failures;
            }
        }
    }
    return failures;
}

// One expert of arbitrary PAIR1 (gu_type, d_type) — including mixed W16/W18 windows: scalar against the double
// reference, every CPU ISA bit-exact with scalar, and gate/up/down row ranges bit-exact with the whole pass.
int type_pair_parity(int gu_type, int d_type, unsigned seed, const std::string& label) {
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(gu_type, d_type, H, FF, f, err)) {
        std::printf("%s: %s\n", label.c_str(), err.c_str());
        return 1;
    }
    int failures = 0;
    std::mt19937 rng(seed);
    std::vector<uint8_t> blob(f.bytes);
    random_blob(f, blob.data(), rng);
    std::vector<float> x;
    inputs(x, NT, rng);

    std::vector<float> g((size_t) H * FF), u((size_t) H * FF), d((size_t) H * FF);
    cpu::stq_dequant_inner(f.gu_type, blob.data(), H, FF, g.data());
    cpu::stq_dequant_inner(f.gu_type, blob.data() + f.up_off, H, FF, u.data());
    cpu::stq_dequant_inner(f.d_type, blob.data() + f.down_off, FF, H, d.data());
    const uint8_t* v = blob.data() + f.bytes - f.tail;
    std::vector<double> want((size_t) NT * H);
    for (int t = 0; t < NT; ++t) {
        std::vector<double> xd(x.begin() + (size_t) t * H, x.begin() + (size_t) (t + 1) * H), gg((size_t) FF),
            uu((size_t) FF), hh((size_t) FF);
        matrix_d(g, v, v + 2 * H, H, FF, xd.data(), gg.data());
        matrix_d(u, v + 2 * (H + FF), v + 2 * (2 * H + FF), H, FF, xd.data(), uu.data());
        for (int r = 0; r < FF; ++r) hh[(size_t) r] = gg[(size_t) r] / (1.0 + std::exp(-gg[(size_t) r])) * uu[(size_t) r];
        matrix_d(d, v + 4 * (H + FF), v + 4 * (H + FF) + 2 * FF, FF, H, hh.data(), want.data() + (size_t) t * H);
    }
    std::vector<float> sc, got;
    cpu_expert(f, cpu::Exl3Isa::scalar, blob.data(), x.data(), NT, 1, sc);
    const Err e = err_of(sc, want);
    const bool ok = e.rel < kRelTol && e.row < kRowTol;
    if (!ok) {
        std::printf("  %s scalar vs double reference: rel %.3e worst %.3e FAIL\n", label.c_str(), e.rel, e.row);
        ++failures;
    }
    for (const cpu::Exl3Isa isa : kIsas) {
        if (!cpu::exl3_isa_ok(isa)) continue;
        cpu_expert(f, isa, blob.data(), x.data(), NT, 1, got);
        if (std::memcmp(got.data(), sc.data(), got.size() * sizeof(float)) != 0) {
            std::printf("  %s %s vs scalar: DIFFER\n", label.c_str(), cpu::exl3_isa_name(isa));
            ++failures;
        }
        std::vector<float> got_ranges;
        cpu_expert(f, isa, blob.data(), x.data(), NT, 4, got_ranges);
        if (std::memcmp(got_ranges.data(), got.data(), got.size() * sizeof(float)) != 0) {
            std::printf("  %s %s row ranges vs whole: DIFFER\n", label.c_str(), cpu::exl3_isa_name(isa));
            ++failures;
        }
    }
    std::printf("%-38s scalar vs double: rel %.3e worst %.3e %s, ISAs bit-exact %s\n", label.c_str(), e.rel, e.row,
                ok ? "ok" : "FAIL", failures ? "FAIL" : "ok");
    return failures;
}

int mixed_parity() {
    int failures = 0;
    failures += type_pair_parity(pair_type_of(46, 16), pair_type_of(48, 18), 5001u, "mixed W16 gu n46 + W18 d n48");
    failures += type_pair_parity(pair_type_of(48, 18), pair_type_of(46, 16), 5002u, "mixed W18 gu n48 + W16 d n46");
    failures += type_pair_parity(pair_type_of(50, 18), pair_type_of(44, 16), 5003u, "mixed W18 gu n50 + W16 d n44");
    failures += type_pair_parity(pair_type_of(44, 18), pair_type_of(64, 18), 5004u, "W18 gu n44 + W18 d n64");
    return failures;
}

#include "stq_pair1_cpu_checks.inc"

}  // namespace

// Median of `runs` timings (µs) of one call, after a warm-up call.
template <typename Fn>
static double median_us(Fn&& fn, int runs = 15) {
    fn();
    std::vector<double> us;
    us.reserve((size_t) runs);
    for (int i = 0; i < runs; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(us.begin(), us.end());
    return us[us.size() / 2];
}

// stq_rows over the DeepSeek-V4.1 geometry (5120 x 2304) at n = 28, 16 experts, NT = 1..8: the spill gate for the
// NT >= 5 quarter split. Off the normal test path.
static int bench_stq_rows() {
    constexpr int BH = 5120, BF = 2304, kExperts = 16, kN = 28;
    const int type = cpu::kStqPairTypeBase + (kN - 24) / 2;
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(type, type, BH, BF, f, err)) {
        std::printf("bench: %s\n", err.c_str());
        return 1;
    }
    std::mt19937 rng(7);
    std::vector<uint8_t> w((size_t) f.bytes * kExperts);
    const int dims[6] = {BH, BF, BH, BF, BF, BH};
    for (int e = 0; e < kExperts; ++e) {
        uint8_t* blob = w.data() + (size_t) f.bytes * e;
        for (size_t i = 0; i < f.bytes - f.tail; ++i) blob[i] = (uint8_t) rng();
        uint8_t* v = blob + f.bytes - f.tail;
        for (int m = 0; m < 6; ++m)
            for (int i = 0; i < dims[m]; ++i, v += 2)
                put_f16(v, ((rng() & 1) ? -1.f : 1.f) * (m % 2 ? 1.0f : 0.01f));
    }
    std::vector<float> x((size_t) cpu::kExl3MaxTokens * BH);
    std::uniform_real_distribution<float> ux(-1.f, 1.f);
    for (float& v : x) v = ux(rng);
    std::printf("bench stq_rows n=%d (%dx%d), %d experts, median of 15 runs\n", kN, BH, BF, kExperts);
    for (const int nt : {1, 2, 3, 4, 5, 6, 7, 8}) {
        std::vector<std::vector<float>> ff((size_t) nt, std::vector<float>((size_t) BF));
        std::vector<float> out((size_t) nt * BH);
        const float* xp[cpu::kExl3MaxTokens];
        float* fp[cpu::kExl3MaxTokens];
        float* op[cpu::kExl3MaxTokens];
        for (int t = 0; t < nt; ++t) {
            xp[t] = x.data() + (size_t) t * BH;
            fp[t] = ff[(size_t) t].data();
            op[t] = out.data() + (size_t) t * BH;
        }
        for (const cpu::Exl3Isa isa : kIsas) {
            if (!cpu::exl3_isa_ok(isa) || (nt > 1 && isa == cpu::Exl3Isa::scalar)) continue;
            const double us = median_us([&] {
                for (int e = 0; e < kExperts; ++e) {
                    const uint8_t* blob = w.data() + (size_t) f.bytes * e;
                    cpu::stq_gu_rows(isa, f, blob, xp, nt, fp, 0, BF);
                    cpu::stq_down_rows(isa, f, blob, fp, nt, op, 0, BH);
                }
            });
            const double per = us / kExperts;
            std::printf("  nt=%d %-6s: %.1f us per expert, %.2f GB/s of weights\n", nt, cpu::exl3_isa_name(isa), per,
                        (double) f.bytes / (per * 1e3));
        }
    }
    return 0;
}

// W16 vs W18 PAIR1 rows throughput on the DeepSeek-V4.1 matrix shape (5120 x 2304, n = 48, 56, 64), NT = 1 and 4:
// median of 15 runs per (window, ISA), GB/s of trellis bytes.
static int bench_stq_w16_w18() {
    constexpr int BH = 5120, BF = 2304, kNT = 4;
    std::mt19937 rng(19);
    std::uniform_real_distribution<float> ux(-1.f, 1.f);
    std::vector<float> x((size_t) kNT * BH);
    for (float& v : x) v = ux(rng);
    std::vector<uint8_t> suh((size_t) 2 * BH);
    for (int i = 0; i < BH; ++i) put_f16(suh.data() + 2 * i, ((i % 5) - 2) * 0.01f);
    std::vector<cpu::Exl3Act> acts((size_t) kNT);
    const cpu::Exl3Act* ap[kNT];
    for (int t = 0; t < kNT; ++t) {
        cpu::stq_prep(cpu::Exl3Isa::scalar, x.data() + (size_t) t * BH, suh.data(), BH, acts[(size_t) t]);
        ap[t] = &acts[(size_t) t];
    }
    std::printf("bench PAIR1 rows W16 vs W18 (%dx%d, median of 15 runs, GB/s of trellis weights)\n", BH, BF);
    for (const int n : {48, 56, 64}) {
        const int t16 = pair_type_of(n, 16), t18 = pair_type_of(n, 18);
        std::vector<uint8_t> w16(cpu::stq_pair_matrix_bytes(t16, BH, BF));
        std::vector<uint8_t> w18(cpu::stq_pair_matrix_bytes(t18, BH, BF));
        for (uint8_t& b : w16) b = (uint8_t) rng();
        for (uint8_t& b : w18) b = (uint8_t) rng();
        const double bytes = (double) w16.size();
        for (const int nt : {1, 4}) {
            std::vector<float> out((size_t) nt * BF);
            float* op[cpu::kExl3MaxTokens];
            for (int t = 0; t < nt; ++t) op[t] = out.data() + (size_t) t * BF;
            for (const cpu::Exl3Isa isa : kIsas) {
                if (!cpu::exl3_isa_ok(isa)) continue;
                const double us16 = median_us([&] { cpu::stq_rows(isa, t16, w16.data(), BH, ap, nt, op, 0, BF); });
                const double us18 = median_us([&] { cpu::stq_rows(isa, t18, w18.data(), BH, ap, nt, op, 0, BF); });
                std::printf("  n=%d nt=%d %-6s: W16 %6.1f us (%5.2f GB/s)  W18 %6.1f us (%5.2f GB/s)  W18/W16 %.2fx\n",
                            n, nt, cpu::exl3_isa_name(isa), us16, bytes / (us16 * 1e3), us18,
                            bytes / (us18 * 1e3), us18 / us16);
            }
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--bench") return bench_stq_rows();
    if (argc > 1 && std::string(argv[1]) == "--bench-w18") return bench_stq_w16_w18();
    int failures = fixture_checks() + fixture_w18_checks() + type_window_checks() + dequant_checks() +
                   sub24_dequant_checks() + dequant_w18_checks() + fmt_checks() + clamp_checks() +
                   softcap_checks() + vnni_bit_exact_check() + simd_direct_check() + guard_check() + codebook_bound_check() +
                   codebook_bound_w18_check() + mixed_parity();
    for (int n = cpu::kStqPairMinN; n <= cpu::kStqPairMaxN; n += 2) failures += parity(n);
    for (int n = cpu::kStqPairW18MinN; n <= cpu::kStqPairW18MaxN; n += 2) failures += parity(n, cpu::kStqPairW18Window);
    std::printf("stq_pair1_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
