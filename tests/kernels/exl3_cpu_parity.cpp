// tests/kernels/exl3_cpu_parity.cpp - the EXL3 experts' CPU rows (exl3_cpu.hpp), every ISA this CPU has.
//
//     build/exl3_cpu_parity            random blobs at the model's geometry, every bitrate
//     build/exl3_cpu_parity --bench    one expert per ISA: us per call and GB/s of weights
//
// (a) the trellis decoder, the mul1 codebook and the tile order against checksums computed by tools/convert/exl3.py.
// (b) the reference: exl3_dequant_inner (the fp16 codebook values), the transforms and a SwiGLU expert in double.
// (c) each ISA's expert (scalar, AVX2) within a tolerance of (b) (int16 activations, the codebook before its
// fp16 rounding), every ISA bit for bit equal to the scalar one, row ranges against the whole, and a token's output
// independent of its group's width and of its position in it, all bit for bit; the pool's entry points
// (native_quant_act / native_gu_rows / native_quant_h / native_down_rows) take the same path.
// Bitrates 1 .. 8 in half-bit steps, 1.5 / 2.5 / 3.5 included, at 2560 x 640.
// (d) tiny blocks: a zero block, a 2^-115 block and an all-subnormal token are exact zeros on every ISA (finite
// outputs, the block's activation sum equal to its int16 values' sum); a group wider than kExl3MaxTokens through the
// pool's entry points; native_fmt's refusals.
// (e) the per-row bound catches one wrong row; every q at +-32767 and tiles at both byte-sum extremes, one and two tokens.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "exl3_reference.hpp"

#include <algorithm>
#include <climits>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <random>
#include <string>
#include <vector>

namespace cpu = basalt::kernels::cpu;
namespace k = basalt::kernels;
using namespace exl3_reference;

namespace {
constexpr double kRelTol = 1e-3;
constexpr double kRowTol = 1e-2;   // per output row, against the mean magnitude of its token's output where smaller
constexpr cpu::Exl3Isa kIsas[] = {cpu::Exl3Isa::scalar, cpu::Exl3Isa::avx2, cpu::Exl3Isa::avx512, cpu::Exl3Isa::neon};
constexpr int kNIsa = 4;  // Arrays below are indexed by Exl3Isa values.

struct Err { double max_abs = 0, rel = 0, row = 0; };
// a holds whole tokens of `row_len` outputs; row is the worst |a - b| / max(|b|, the token's mean |b|) of any output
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

// the CPU expert on `nt` tokens of x, gate/up rows in `parts` ranges and down rows in parts + 1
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
    for (int p = 0; p < parts; ++p) cpu::exl3_gu_rows(isa, f, blob, xp, nt, fp, FF * p / parts, FF * (p + 1) / parts);
    for (int p = 0; p <= parts; ++p)
        cpu::exl3_down_rows(isa, f, blob, hp, nt, op, H * p / (parts + 1), H * (p + 1) / (parts + 1));
}

int decoder_checks() {
    int failures = 0;
    static const struct { int k2; uint32_t sum; } want[] = {
        {2, 0x43dfa62bu}, {3, 0x4034d888u}, {4, 0x4292e875u}, {5, 0x4321551bu}, {6, 0x44099f02u}, {7, 0x43b817d5u},
        {8, 0x429e5cc4u}, {10, 0x429c8297u}, {12, 0x441e955fu}, {14, 0x4707120eu}, {16, 0x43903d80u}};
    for (const auto& w : want) {
        uint8_t tile[256];
        for (int i = 0; i < 16 * w.k2; ++i) tile[i] = (uint8_t) (((i * 37 + 11) & 0xff) ^ (((i * i) >> 3) & 0xff));
        uint16_t st[256];
        cpu::exl3_tile_states(tile, w.k2, st);
        uint32_t sum = 0;
        for (int t = 0; t < 256; ++t) sum += (uint32_t) (t + 1) * st[t];
        if (sum != w.sum) {
            std::printf("  states at %s bpw: checksum %08x, expected %08x\n", bpw(w.k2).c_str(), sum, w.sum);
            ++failures;
        }
    }
    uint32_t sum = 0;
    for (uint32_t s = 0; s < 65536; ++s) sum += (s + 1) * k::f16_from_f32(cpu::exl3_mul1_value(s));
    if (sum != 0x9f37aa70u) { std::printf("  mul1 codebook: checksum %08x, expected 9f37aa70\n", sum); ++failures; }
    uint32_t psum = 0;
    for (int t = 0; t < 256; ++t) psum += (uint32_t) (t + 1) * cpu::kExl3Perm[t];
    if (psum != 4338624u) { std::printf("  tile permutation: checksum %u\n", psum); ++failures; }
    std::printf("decoder vs tools/convert/exl3.py (11 bitrates, the codebook, the tile order): %s\n",
                failures ? "DIFFER" : "equal");
    return failures;
}

int parity(int k2) {
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(cpu::kExl3TypeBase + k2, cpu::kExl3TypeBase + k2, H, FF, f, err)) {
        std::printf("%s bpw: %s\n", bpw(k2).c_str(), err.c_str());
        return 1;
    }
    int failures = 0;
    std::mt19937 rng(100 + (unsigned) k2);
    std::vector<uint8_t> blob(f.bytes);
    random_blob(f, blob.data(), rng);
    std::vector<float> x;
    inputs(x, NT, rng);
    Ref ref;
    ref.decode(f, blob.data());
    std::vector<double> want((size_t) NT * H);
    for (int t = 0; t < NT; ++t) ref.run(f, blob.data(), x.data() + (size_t) t * H, want.data() + (size_t) t * H);
    std::vector<float> sc, got;
    cpu_expert(f, cpu::Exl3Isa::scalar, blob.data(), x.data(), NT, 1, sc);
    auto same = [&](const std::string& what, const std::vector<float>& a, const float* b) {
        if (std::memcmp(a.data(), b, a.size() * sizeof(float)) != 0) {
            std::printf("  %s bpw %s: DIFFER\n", bpw(k2).c_str(), what.c_str());
            ++failures;
        }
    };
    // a pool of the largest group's tokens; token 0 of `x` leads it
    std::vector<float> pool;
    inputs(pool, cpu::kExl3MaxTokens, rng);
    std::memcpy(pool.data(), x.data(), (size_t) H * sizeof(float));
    std::vector<float> alone;
    cpu_expert(f, cpu::Exl3Isa::scalar, blob.data(), pool.data(), 1, 1, alone);
    for (const cpu::Exl3Isa isa : kIsas) {
        const std::string n = cpu::exl3_isa_name(isa);
        if (!cpu::exl3_isa_ok(isa)) { std::printf("%s bpw %-6s not on this CPU\n", bpw(k2).c_str(), n.c_str()); continue; }
        cpu_expert(f, isa, blob.data(), x.data(), NT, 1, got);
        const Err e = err_of(got, want);
        const bool ok = e.rel < kRelTol && e.row < kRowTol;
        std::printf("%s bpw %-6s vs double reference: max abs %.3e rel %.3e worst row %.3e %s\n", bpw(k2).c_str(), n.c_str(),
                    e.max_abs, e.rel, e.row, ok ? "ok" : "FAIL");
        failures += !ok;
        same(n + " vs scalar", got, sc.data());
        cpu_expert(f, isa, blob.data(), x.data(), NT, 4, got);
        same(n + " in row ranges vs whole", got, sc.data());
        // token 0 in a group of every width at every position, the others random
        for (int nt = 1; nt <= cpu::kExl3MaxTokens; ++nt)
            for (int p = 0; p < nt; ++p) {
                std::vector<float> grp((size_t) nt * H);
                for (int t = 0; t < nt; ++t)
                    std::memcpy(grp.data() + (size_t) t * H, pool.data() + (size_t) (t == p ? 0 : (t < p ? t + 1 : t)) * H,
                                (size_t) H * sizeof(float));
                cpu_expert(f, isa, blob.data(), grp.data(), nt, 1, got);
                if (std::memcmp(got.data() + (size_t) p * H, alone.data(), (size_t) H * sizeof(float)) != 0) {
                    std::printf("  %s bpw %s token alone vs at %d of %d: DIFFER\n", bpw(k2).c_str(), n.c_str(), p, nt);
                    ++failures;
                }
            }
    }
    // the pool's entry points take the same path
    {
        std::vector<std::vector<uint8_t>> act(NT, std::vector<uint8_t>(std::max(cpu::kNativeActBytes, f.act_bytes))),
            hq(NT, std::vector<uint8_t>(cpu::kNativeHBytes));
        std::vector<std::vector<float>> ff(NT, std::vector<float>((size_t) FF));
        const void* a[NT];
        const void* hp[NT];
        float* fp[NT];
        float* op[NT];
        got.assign((size_t) NT * H, 0.f);
        for (int t = 0; t < NT; ++t) {
            cpu::native_quant_act(f, x.data() + (size_t) t * H, act[(size_t) t].data());
            a[t] = act[(size_t) t].data();
            fp[t] = ff[(size_t) t].data();
            op[t] = got.data() + (size_t) t * H;
        }
        cpu::native_gu_rows(f, blob.data(), a, NT, fp, 0, FF);
        for (int t = 0; t < NT; ++t) { cpu::native_quant_h(f, fp[t], hq[(size_t) t].data()); hp[t] = hq[(size_t) t].data(); }
        cpu::native_down_rows(f, blob.data(), hp, NT, op, 0, H);
        cpu::Exl3Isa top = cpu::exl3_isa();
        std::vector<float> want_pool;
        cpu_expert(f, top, blob.data(), x.data(), NT, 1, want_pool);
        same("native_gu_rows / native_down_rows vs the kernels", got, want_pool.data());
    }
    return failures;
}

// Blocks below 2^-100 after the transform are exact zeros, alike on every ISA: d = 0, q = 0, off finite, and each
// block's qs the sum of its int16 values (the AVX2 kernel takes 510 qs off sums of the stored int16).
int tiny_block_checks() {
    int failures = 0;
    constexpr int n = 1024;   // 8 blocks
    std::vector<uint8_t> one((size_t) 2 * n);
    for (int i = 0; i < n; ++i) put_f16(one.data() + 2 * i, 1.f);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) n);
    const float scale[8] = {0.f, 0x1p-115f, 1e-40f, 1.f, 0x1p-99f, 0x1p-106f, 3e-38f, 0.f};
    for (int i = 0; i < n; ++i) x[(size_t) i] = scale[i / 128] * nd(rng);
    x[128 * 7 + 5] = 0x1p-115f;   // one tiny value in a zero block
    static cpu::Exl3Act ref, a;
    cpu::exl3_prep(cpu::Exl3Isa::scalar, x.data(), one.data(), n, ref);
    for (const cpu::Exl3Isa isa : kIsas) {
        if (!cpu::exl3_isa_ok(isa)) continue;
        std::memset(&a, 0x55, sizeof a);
        cpu::exl3_prep(isa, x.data(), one.data(), n, a);
        bool ok = std::isfinite(a.off);
        for (int b = 0; b < 8; ++b) {
            int32_t s = 0;
            bool zero = true;
            for (int kt = 8 * b; kt < 8 * b + 8; ++kt)
                for (int j = 0; j < 32; ++j) {
                    s += a.qp[kt][j];
                    zero &= a.qp[kt][j] == 0;
                }
            const bool live = b == 3 || b == 4;
            ok &= std::isfinite(a.d[b]) && 2 * a.qs[b] == s && (live ? a.d[b] > 0.f && !zero : a.d[b] == 0.f && zero);
        }
        ok &= std::memcmp(a.qp, ref.qp, sizeof(int16_t) * 32 * (n / 16)) == 0 &&
              std::memcmp(a.d, ref.d, sizeof(float) * (n / 128)) == 0 &&
              std::memcmp(a.qs, ref.qs, sizeof(int32_t) * (n / 128)) == 0 && std::memcmp(&a.off, &ref.off, 4) == 0;
        if (!ok) {
            std::printf("  tiny blocks %s: wrong activation\n", cpu::exl3_isa_name(isa));
            ++failures;
        }
    }
    std::printf("tiny blocks: exact zeros in every ISA's activation: %s\n", failures ? "FAIL" : "ok");
    // whole experts: a token with a zero block, one with a ~2^-115 block after the suh multiply, one of ~2^-120 values
    // (32767 / max|xr| overflows while d does not underflow) and an all-subnormal one
    const int k2 = 7;
    cpu::NativeFmt f;
    std::string err;
    cpu::native_fmt(cpu::kExl3TypeBase + k2, cpu::kExl3TypeBase + k2, H, FF, f, err);
    std::vector<uint8_t> blob(f.bytes);
    random_blob(f, blob.data(), rng);
    std::vector<float> xe;
    inputs(xe, 4, rng);
    for (int i = 0; i < 128; ++i) xe[(size_t) 256 + i] = 0.f;
    for (int i = 0; i < 128; ++i) xe[(size_t) H + 384 + i] = 0x1p-108f * nd(rng);
    for (int i = 0; i < H; ++i) xe[(size_t) 2 * H + i] = 0x1p-113f * nd(rng);
    for (int i = 0; i < H; ++i) xe[(size_t) 3 * H + i] = 1e-39f * nd(rng);
    Ref ref_e;
    ref_e.decode(f, blob.data());
    std::vector<double> want((size_t) 4 * H);
    for (int t = 0; t < 4; ++t) ref_e.run(f, blob.data(), xe.data() + (size_t) t * H, want.data() + (size_t) t * H);
    // the tiny block computes as zeros, so token 1 is bit for bit itself with the block zeroed; tokens 2 and 3 are zero
    std::vector<float> xz(xe.begin() + H, xe.begin() + 2 * H), sc, got, z;
    for (int i = 0; i < 128; ++i) xz[(size_t) 384 + i] = 0.f;
    cpu_expert(f, cpu::Exl3Isa::scalar, blob.data(), xe.data(), 4, 1, sc);
    for (const cpu::Exl3Isa isa : kIsas) {
        if (!cpu::exl3_isa_ok(isa)) continue;
        cpu_expert(f, isa, blob.data(), xe.data(), 4, 1, got);
        cpu_expert(f, isa, blob.data(), xz.data(), 1, 1, z);
        bool finite = true, zero = true;
        for (const float v : got) finite &= std::isfinite(v);
        for (int i = 2 * H; i < 4 * H; ++i) zero &= got[(size_t) i] == 0.f;
        // the gate rows themselves (the SwiGLU product would underflow to zero anyway)
        static cpu::Exl3Act ga;
        std::vector<float> gr((size_t) FF);
        const cpu::Exl3Act* gp[1] = {&ga};
        float* grp[1] = {gr.data()};
        for (int t = 2; t < 4; ++t) {
            cpu::exl3_prep(isa, xe.data() + (size_t) t * H, blob.data() + f.bytes - f.tail, H, ga);
            cpu::exl3_rows(isa, f.gu_type, blob.data(), H, gp, 1, grp, 0, FF);
            for (const float v : gr) zero &= v == 0.f;
        }
        const Err e = err_of(got, want);
        const bool ok = finite && zero && e.rel < kRelTol && e.row < kRowTol &&
                        std::memcmp(got.data(), sc.data(), got.size() * sizeof(float)) == 0 &&
                        std::memcmp(got.data() + H, z.data(), (size_t) H * sizeof(float)) == 0;
        std::printf("tiny blocks %-6s expert vs double reference: max abs %.3e rel %.3e worst row %.3e%s %s\n",
                    cpu::exl3_isa_name(isa), e.max_abs, e.rel, e.row, finite ? "" : " (not finite)", ok ? "ok" : "FAIL");
        failures += !ok;
    }
    return failures;
}

// More tokens than one kernel call takes, through the pool's entry points: each token's output as it is alone.
int wide_group_checks() {
    constexpr int nt = cpu::kExl3MaxTokens + 3;
    cpu::NativeFmt f;
    std::string err;
    cpu::native_fmt(cpu::kExl3TypeBase + 6, cpu::kExl3TypeBase + 7, H, FF, f, err);
    std::mt19937 rng(11);
    std::vector<uint8_t> blob(f.bytes);
    random_blob(f, blob.data(), rng);
    std::vector<float> x, ff((size_t) nt * FF), got((size_t) nt * H), alone;
    inputs(x, nt, rng);
    const size_t stride = std::max(cpu::kNativeActBytes, f.act_bytes);   // EXL3 activations are floats: wider than the quantized ones
    std::vector<uint8_t> act((size_t) nt * stride), hq((size_t) nt * cpu::kNativeHBytes);
    const void* a[nt];
    const void* hp[nt];
    float* fp[nt];
    float* op[nt];
    for (int t = 0; t < nt; ++t) {
        cpu::native_quant_act(f, x.data() + (size_t) t * H, act.data() + (size_t) t * stride);
        a[t] = act.data() + (size_t) t * stride;
        fp[t] = ff.data() + (size_t) t * FF;
        op[t] = got.data() + (size_t) t * H;
    }
    cpu::native_gu_rows(f, blob.data(), a, nt, fp, 0, FF);
    for (int t = 0; t < nt; ++t) {
        cpu::native_quant_h(f, fp[t], hq.data() + (size_t) t * cpu::kNativeHBytes);
        hp[t] = hq.data() + (size_t) t * cpu::kNativeHBytes;
    }
    cpu::native_down_rows(f, blob.data(), hp, nt, op, 0, H);
    int failures = 0;
    for (int t = 0; t < nt; ++t) {
        cpu_expert(f, cpu::exl3_isa(), blob.data(), x.data() + (size_t) t * H, 1, 1, alone);
        failures += std::memcmp(alone.data(), got.data() + (size_t) t * H, (size_t) H * sizeof(float)) != 0;
    }
    std::printf("%d tokens through native_gu_rows / native_down_rows vs each alone: %s\n", nt, failures ? "DIFFER" : "equal");
    return failures;
}

// the refusals native_fmt makes
int fmt_checks() {
    int failures = 0;
    cpu::NativeFmt f;
    std::string err;
    const int t = cpu::kExl3TypeBase + 7;
    auto refuses = [&](const char* what, bool refused) {
        if (!refused) { std::printf("  native_fmt accepted %s\n", what); ++failures; }
    };
    const bool clamp_ok = cpu::native_fmt(t, t, H, FF, f, err, 7.f) && f.swiglu_limit == 7.f;
    if (!clamp_ok) { std::printf("  native_fmt refused SwiGLU limit: %s\n", err.c_str()); ++failures; }
    refuses("mixed gate/up types", !cpu::native_fmt(t, t, H, FF, f, err, 0.f, t + 2));
    refuses("an EXL3 gate with a ggml down", !cpu::native_fmt(t, 8, H, FF, f, err));
    refuses("a width that is not whole blocks", !cpu::native_fmt(t, t, H + 64, FF, f, err));
    refuses("a zero n_ff", !cpu::native_fmt(t, t, H, 0, f, err));
    refuses("a negative n_embd", !cpu::native_fmt(t, t, -128, FF, f, err));
    refuses("a type id at the int limits", !cpu::exl3_supported(INT_MIN) && !cpu::exl3_supported(INT_MAX) && cpu::exl3_supported(t));
    const int over = cpu::kExl3MaxN + 128;
    const bool wide = !cpu::native_fmt(t, t, over, FF, f, err);
    refuses("inputs past kExl3MaxN", wide && err.find(std::to_string(cpu::kExl3MaxN)) != std::string::npos);
    refuses("inputs past kExl3MaxN (as not whole blocks)", wide && err.find("128-value") == std::string::npos);
    const bool ok = cpu::native_fmt(t, t, H, FF, f, err) && f.gu_act == cpu::kNativeActF32 && f.d_act == cpu::kNativeActF32 &&
                    f.act_bytes == 4 * (size_t) H && f.h_bytes == 4 * (size_t) FF;
    if (!ok) { std::printf("  native_fmt of an EXL3 layer: %s\n", err.c_str()); ++failures; }
    std::printf("native_fmt refusals and the F32 activation form: %s\n", failures ? "FAIL" : "ok");
    return failures;
}

// A single wrong row must fail the per-row bound that the aggregate ratio would pass.
int row_bound_check() {
    std::vector<double> want((size_t) 2 * H);
    std::mt19937 rng(5);
    std::normal_distribution<double> nd(0.0, 1.0);
    for (auto& v : want) v = nd(rng);
    std::vector<float> got(want.begin(), want.end());
    got[(size_t) H + 1000] += (float) (4 * kRowTol);   // 4 x the bound, against a mean magnitude near 0.8
    const Err e = err_of(got, want);
    const bool ok = e.rel < kRelTol && e.row > kRowTol;
    std::printf("one wrong row: aggregate rel %.3e (under %.0e), worst row %.3e (over %.0e): %s\n", e.rel, kRelTol, e.row,
                kRowTol, ok ? "caught" : "NOT CAUGHT");
    return !ok;
}

// Every q = +-32767 (a delta at the first index of each block transforms to equal values, so |qs| is at its
// maximum) against tiles of one byte at both extremes of the byte sum, and a mix of the two: every ISA bit for bit
// the scalar one at one and two tokens, and within kExtremeTol of double.  The second token is the first negated.
int extreme_checks() {
    constexpr int n_in = 512, n_out = 32;
    constexpr double kExtremeTol = 2e-3;
    int cmin = 0, cmax = 0, smin = 1 << 30, smax = -1;
    for (int c = 0; c < 256; ++c) {
        const int b = cpu::exl3_bytesum((uint32_t) c * 0x0101u);
        if (b < smin) { smin = b; cmin = c; }
        if (b > smax) { smax = b; cmax = c; }
    }
    int failures = 0;
    double worst = 0;
    std::vector<uint8_t> one((size_t) 2 * n_in);
    for (int i = 0; i < n_in; ++i) put_f16(one.data() + 2 * i, 1.f);
    std::vector<float> x[2];
    for (int t = 0; t < 2; ++t) {
        x[t].assign(n_in, 0.f);
        for (int b = 0; b < n_in / 128; ++b) x[t][(size_t) 128 * b] = (t ? -1.f : 1.f) * (float) (b + 1);
    }
    static cpu::Exl3Act act[kNIsa][2];   // [isa][token]
    for (const int k2 : {8, 16}) {
        const int type = cpu::kExl3TypeBase + k2;
        std::vector<uint8_t> w(cpu::exl3_matrix_bytes(type, n_in, n_out));
        std::vector<float> inner((size_t) n_out * n_in);
        const size_t tile = (size_t) 16 * k2;
        for (int fill = 0; fill < 3; ++fill) {   // all byte sum 0, all maximal, the first band maximal and the rest mixed
            for (size_t i = 0; i < w.size(); ++i) {
                const size_t t = i / tile, band = t / (n_in / 16);
                w[i] = (uint8_t) (fill == 0 ? cmin : fill == 1 ? cmax : band == 0 ? cmax : (t & 1) ? cmax : cmin);
            }
            cpu::exl3_dequant_inner(type, w.data(), n_in, n_out, inner.data());
            float res[kNIsa][2][2][n_out] = {};   // [isa][nt - 1][token]
            bool have[kNIsa] = {};
            for (const cpu::Exl3Isa isa : kIsas) {
                const int i = (int) isa;
                if (!cpu::exl3_isa_ok(isa)) continue;
                have[i] = true;
                for (int t = 0; t < 2; ++t) {
                    cpu::exl3_prep(isa, x[t].data(), one.data(), n_in, act[i][t]);
                    for (int b = 0; b < n_in / 128; ++b)
                        if (act[i][t].qs[b] != (t ? -1 : 1) * 128 * 32767) {
                            std::printf("  extreme %s k2 %d: block %d qs %d, not +-128 * 32767\n", cpu::exl3_isa_name(isa), k2,
                                        b, act[i][t].qs[b]);
                            ++failures;
                        }
                    if (std::memcmp(&act[i][t], &act[0][t], sizeof(cpu::Exl3Act)) != 0) {
                        std::printf("  extreme %s k2 %d: activation differs from the scalar one\n", cpu::exl3_isa_name(isa), k2);
                        ++failures;
                    }
                }
                for (int nt = 1; nt <= 2; ++nt) {
                    const cpu::Exl3Act* ap[2] = {&act[i][0], &act[i][1]};
                    float* op[2] = {res[i][nt - 1][0], res[i][nt - 1][1]};
                    cpu::exl3_rows(isa, type, w.data(), n_in, ap, nt, op, 0, n_out);
                }
                if (isa == cpu::Exl3Isa::avx2) {
                    // Explicitly verify both rows_avx2_base and rows_avx2_vnni (when available) at +-32767 for nt=1..8.
                    const cpu::Exl3Act* ap8[cpu::kExl3MaxTokens];
                    for (int t = 0; t < cpu::kExl3MaxTokens; ++t) ap8[t] = &act[i][t & 1];
                    for (int nt = 1; nt <= cpu::kExl3MaxTokens; ++nt) {
                        float r_base[cpu::kExl3MaxTokens][n_out] = {};
                        float r_vnni[cpu::kExl3MaxTokens][n_out] = {};
                        float* p_base[cpu::kExl3MaxTokens];
                        float* p_vnni[cpu::kExl3MaxTokens];
                        for (int t = 0; t < nt; ++t) {
                            p_base[t] = r_base[t];
                            p_vnni[t] = r_vnni[t];
                        }
                        cpu::exl3_detail::rows_avx2_base(k2, w.data(), n_in, ap8, nt, p_base, 0, n_out);
                        for (int t = 0; t < nt; ++t)
                            if (std::memcmp(r_base[t], res[0][1][t & 1], sizeof r_base[t]) != 0) {
                                std::printf("  extreme rows_avx2_base k2 %d fill %d nt %d t %d: DIFFERS from scalar\n", k2, fill,
                                            nt, t);
                                ++failures;
                            }
                        if (cpu::cpu_avxvnni_ok()) {
                            cpu::exl3_detail::rows_avx2_vnni(k2, w.data(), n_in, ap8, nt, p_vnni, 0, n_out);
                            for (int t = 0; t < nt; ++t)
                                if (std::memcmp(r_vnni[t], res[0][1][t & 1], sizeof r_vnni[t]) != 0) {
                                    std::printf("  extreme rows_avx2_vnni k2 %d fill %d nt %d t %d: DIFFERS from scalar\n", k2,
                                                fill, nt, t);
                                    ++failures;
                                }
                        }
                    }
                }
                if (i && (std::memcmp(res[i], res[0], sizeof res[0]) != 0)) {
                    std::printf("  extreme %s k2 %d fill %d: DIFFERS from scalar\n", cpu::exl3_isa_name(isa), k2, fill);
                    ++failures;
                }
                if (std::memcmp(res[i][0][0], res[i][1][0], sizeof res[i][0][0]) != 0) {
                    std::printf("  extreme %s k2 %d fill %d: token 0 differs between 1 and 2 tokens\n",
                                cpu::exl3_isa_name(isa), k2, fill);
                    ++failures;
                }
            }
            for (int t = 0; t < 2; ++t)
                for (int r = 0; r < n_out; ++r) {
                    double sum = 0;
                    for (int k = 0; k < n_in; ++k)
                        sum += (double) inner[(size_t) r * n_in + k] * (t ? -1 : 1) * (k / 128 + 1) / std::sqrt(128.0);
                    for (int i = 0; i < kNIsa; ++i)
                        if (have[i]) {
                            const double e = std::fabs(sum - res[i][1][t][r]) / (std::fabs(sum) + 1e-30);
                            if (e > worst) worst = e;
                            failures += e > kExtremeTol;
                        }
                }
        }
    }
    std::printf("extreme q (+-32767) and byte sums (%d, %d) at 1 and 2 tokens: worst rel vs double %.3e: %s\n", smin, smax,
                worst, failures ? "FAIL" : "ok");
    return failures;
}

// Explicit bit-exact parity of both rows_avx2_base and rows_avx2_vnni (when supported) against scalar across all 11
// bitrates, nt = 1..8, both gate/up and down shapes, row sub-ranges, and wide n_in > 4096 (tiled qd fallback).
int avx2_backend_checks() {
    if (!cpu::cpu_avx2_ok()) return 0;
    int failures = 0;
    const bool has_vnni = cpu::cpu_avxvnni_ok();
    std::mt19937 rng(777);
    constexpr int kMaxT = cpu::kExl3MaxTokens;

    auto check_shape = [&](int k2, int n_in, int n_out, int r0, int r1, bool all_nt) {
        const int type = cpu::kExl3TypeBase + k2;
        std::vector<uint8_t> w(cpu::exl3_matrix_bytes(type, n_in, n_out));
        for (uint8_t& b : w) b = (uint8_t) (rng() & 0xffu);
        std::vector<uint8_t> suh((size_t) 2 * n_in);
        std::uniform_real_distribution<float> su(0.004f, 0.02f);
        for (int i = 0; i < n_in; ++i) put_f16(suh.data() + 2 * i, ((rng() & 1) ? -1.f : 1.f) * su(rng));
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) kMaxT * n_in);
        for (float& v : x) v = nd(rng);

        std::vector<cpu::Exl3Act> acts((size_t) kMaxT);
        const cpu::Exl3Act* ap[kMaxT];
        for (int t = 0; t < kMaxT; ++t) {
            cpu::exl3_prep(cpu::Exl3Isa::avx2, x.data() + (size_t) t * n_in, suh.data(), n_in, acts[(size_t) t]);
            ap[t] = &acts[(size_t) t];
        }
        const int nt_max = all_nt ? kMaxT : 2;
        for (int nt = 1; nt <= nt_max; ++nt) {
            std::vector<float> o_sc((size_t) nt * n_out, 0.f);
            std::vector<float> o_base((size_t) nt * n_out, 0.f);
            std::vector<float> o_vnni((size_t) nt * n_out, 0.f);
            float* p_sc[kMaxT];
            float* p_base[kMaxT];
            float* p_vnni[kMaxT];
            for (int t = 0; t < nt; ++t) {
                p_sc[t] = o_sc.data() + (size_t) t * n_out;
                p_base[t] = o_base.data() + (size_t) t * n_out;
                p_vnni[t] = o_vnni.data() + (size_t) t * n_out;
            }
            cpu::exl3_rows(cpu::Exl3Isa::scalar, type, w.data(), n_in, ap, nt, p_sc, r0, r1);
            cpu::exl3_detail::rows_avx2_base(k2, w.data(), n_in, ap, nt, p_base, r0, r1);
            if (std::memcmp(o_sc.data(), o_base.data(), o_sc.size() * sizeof(float)) != 0) {
                std::printf("  rows_avx2_base vs scalar: DIFFER (k2=%d n_in=%d n_out=%d [%d,%d) nt=%d)\n", k2, n_in, n_out, r0,
                            r1, nt);
                ++failures;
            }
            if (has_vnni) {
                cpu::exl3_detail::rows_avx2_vnni(k2, w.data(), n_in, ap, nt, p_vnni, r0, r1);
                if (std::memcmp(o_sc.data(), o_vnni.data(), o_sc.size() * sizeof(float)) != 0) {
                    std::printf("  rows_avx2_vnni vs scalar: DIFFER (k2=%d n_in=%d n_out=%d [%d,%d) nt=%d)\n", k2, n_in, n_out,
                                r0, r1, nt);
                    ++failures;
                }
            }
        }
    };

    // Every bitrate x every nt=1..8 on compact gate/up-like geometry with non-multiple-of-8 band count (11 bands = 176 rows).
    for (const int k2 : kRates) check_shape(k2, 384, 176, 16, 160, true);
    // Representative SH={4,2,1} bitrates at wide n_in = 4224 (33 blocks > 32, exercises tiled qd path) and down shape.
    for (const int k2 : {3, 7, 14}) {
        check_shape(k2, 4224, 176, 0, 176, false);
        check_shape(k2, FF, 256, 0, 256, true);
    }
    std::printf("rows_avx2_base%s vs scalar (11 bitrates, nt=1..8, wide/tiled): %s\n",
                has_vnni ? " + rows_avx2_vnni" : "", failures ? "FAIL" : "BIT-EXACT ok");
    return failures;
}

void bench(int k2, cpu::Exl3Isa isa, int nt) {
    constexpr int ne = 24;
    cpu::NativeFmt f;
    std::string err;
    cpu::native_fmt(cpu::kExl3TypeBase + k2, cpu::kExl3TypeBase + k2, H, FF, f, err);
    std::vector<uint8_t> w(f.bytes * ne);
    std::mt19937 rng(1);
    for (int e = 0; e < ne; ++e) random_blob(f, w.data() + f.bytes * e, rng);
    std::vector<float> x, out;
    inputs(x, nt, rng);
    const int it = isa == cpu::Exl3Isa::scalar ? 1 : 4;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < it; ++i)
        for (int e = 0; e < ne; ++e) cpu_expert(f, isa, w.data() + f.bytes * e, x.data(), nt, 1, out);
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (it * ne);
    std::printf("bench %s bpw %-6s %d token%s: %.1f us per expert, %.2f GB/s of weights, %.2f G weights/s per token\n",
                bpw(k2).c_str(), cpu::exl3_isa_name(isa), nt, nt > 1 ? "s" : " ", us, (double) f.bytes / (us * 1e3),
                3.0 * H * FF * nt / (us * 1e3));
}

}  // namespace

// Gateless squared-ReLU EXL3 (Mistral 5): 768 x 4096, cap = 16.0f, k2 in {6, 7, 8}, inputs scaled so u spans < 0 and > 16.0.
// Checks FP64 accuracy, bit-exactness across scalar/avx2/avx512, row-range slicing, and nt = 1..11 (crossing kExl3MaxTokens).
int gateless_relu2_checks() {
    constexpr int kG = 768, kF = 4096;
    constexpr float kCap = 16.0f;
    int failures = 0;
    std::mt19937 rng(0x51a700u);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> su(0.02f, 0.08f), sv(0.8f, 2.0f);
    constexpr int kMaxNt = 11;
    std::vector<float> x((size_t) kMaxNt * kG);
    for (float& v : x) v = nd(rng) * 3.0f;
    for (const int k2 : {6, 7, 8}) {
        const int type = cpu::kExl3TypeBase + k2;
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt(type, type, kG, kF, f, err)) {
            std::printf("  gateless %s bpw: native_fmt failed: %s\n", bpw(k2).c_str(), err.c_str());
            return 1;
        }
        cpu::native_fmt_gateless(f, kCap);
        std::vector<uint8_t> blob(f.bytes, 0);
        const size_t tr = f.bytes - f.tail;
        for (size_t i = 0; i < tr; ++i) blob[i] = (uint8_t) rng();
        uint8_t* vec = blob.data() + tr;
        // Blob tail layout: [suh_up (kG) | svh_up (kF) | zeros (2*(kG+kF)) | suh_down (kF) | svh_down (kG)]
        for (int i = 0; i < kG; ++i) put_f16(vec + 2 * i, ((rng() & 1) ? -1.f : 1.f) * su(rng));
        for (int i = 0; i < kF; ++i) put_f16(vec + 2 * (kG + i), ((rng() & 1) ? -1.f : 1.f) * sv(rng));
        uint8_t* vd = vec + 4 * (kG + kF);
        for (int i = 0; i < kF; ++i) put_f16(vd + 2 * i, ((rng() & 1) ? -1.f : 1.f) * su(rng));
        for (int i = 0; i < kG; ++i) put_f16(vd + 2 * (kF + i), ((rng() & 1) ? -1.f : 1.f) * sv(rng));

        // Double reference over first 3 tokens (fast enough while verifying < 0 and > kCap coverage).
        std::vector<float> u_in((size_t) kF * kG), d_in((size_t) kG * kF);
        cpu::exl3_dequant_inner(type, blob.data() + f.up_off, kG, kF, u_in.data());
        cpu::exl3_dequant_inner(type, blob.data() + f.down_off, kF, kG, d_in.data());
        int n_neg = 0, n_sat = 0;
        std::vector<double> ref_h(3 * (size_t) kF), ref_y(3 * (size_t) kG);
        for (int t = 0; t < 3; ++t) {
            std::vector<double> xd(x.begin() + (size_t) t * kG, x.begin() + (size_t) (t + 1) * kG), uu((size_t) kF);
            matrix_d(u_in, vec, vec + 2 * kG, kG, kF, xd.data(), uu.data());
            for (int r = 0; r < kF; ++r) {
                if (uu[(size_t) r] < 0.0) ++n_neg;
                if (uu[(size_t) r] > (double) kCap) ++n_sat;
                const double v = std::max((double) kCap * std::tanh(uu[(size_t) r] / (double) kCap), 0.0);
                ref_h[(size_t) t * kF + r] = v * v;
            }
            matrix_d(d_in, vd, vd + 2 * kF, kF, kG, ref_h.data() + (size_t) t * kF, ref_y.data() + (size_t) t * kG);
        }
        if (n_neg == 0 || n_sat == 0) {
            std::printf("  gateless %s bpw: test input did not span < 0 and > %.1f (neg=%d sat=%d)\n",
                        bpw(k2).c_str(), kCap, n_neg, n_sat);
            ++failures;
        }

        // Scalar whole-range reference for nt = 1..11, plus sliced row ranges.
        std::vector<std::vector<float>> sc_ff(kMaxNt, std::vector<float>(kF));
        std::vector<std::vector<float>> sc_out(kMaxNt, std::vector<float>(kG));
        const float* xp[kMaxNt];
        float* ffp[kMaxNt];
        const float* hp[kMaxNt];
        float* op[kMaxNt];
        for (int t = 0; t < kMaxNt; ++t) {
            xp[t] = x.data() + (size_t) t * kG;
            ffp[t] = sc_ff[(size_t) t].data();
            hp[t] = sc_ff[(size_t) t].data();
            op[t] = sc_out[(size_t) t].data();
        }
        cpu::exl3_u_rows_relu2(cpu::Exl3Isa::scalar, f, blob.data(), xp, kMaxNt, ffp, 0, kF);
        cpu::exl3_down_rows(cpu::Exl3Isa::scalar, f, blob.data(), hp, kMaxNt, op, 0, kG);

        // Compare first 3 tokens against FP64 reference.
        std::vector<float> flat_y(3 * (size_t) kG);
        for (int t = 0; t < 3; ++t) std::memcpy(flat_y.data() + (size_t) t * kG, sc_out[(size_t) t].data(), (size_t) kG * 4);
        const Err e = err_of(flat_y, ref_y, kG);
        if (e.rel > kRelTol || e.row > kRowTol) {
            std::printf("  gateless %s bpw scalar vs double: rel %.3e row %.3e FAIL\n", bpw(k2).c_str(), e.rel, e.row);
            ++failures;
        }

        // Bit-exact across all available ISAs, row slices, and nt = 1..11.
        for (const cpu::Exl3Isa isa : kIsas) {
            if (!cpu::exl3_isa_ok(isa)) continue;
            for (const int nt : {1, 2, 5, 8, 9, 11}) {
                std::vector<std::vector<float>> g_ff((size_t) nt, std::vector<float>(kF));
                std::vector<std::vector<float>> g_out((size_t) nt, std::vector<float>(kG));
                float* gfp[kMaxNt];
                const float* ghp[kMaxNt];
                float* gop[kMaxNt];
                for (int t = 0; t < nt; ++t) {
                    gfp[t] = g_ff[(size_t) t].data();
                    ghp[t] = g_ff[(size_t) t].data();
                    gop[t] = g_out[(size_t) t].data();
                }
                for (int p = 0; p < 4; ++p)
                    cpu::exl3_u_rows_relu2(isa, f, blob.data(), xp, nt, gfp, kF * p / 4, kF * (p + 1) / 4);
                for (int p = 0; p < 3; ++p)
                    cpu::exl3_down_rows(isa, f, blob.data(), ghp, nt, gop, kG * p / 3, kG * (p + 1) / 3);
                for (int t = 0; t < nt; ++t) {
                    if (std::memcmp(g_ff[(size_t) t].data(), sc_ff[(size_t) t].data(), (size_t) kF * 4) != 0 ||
                        std::memcmp(g_out[(size_t) t].data(), sc_out[(size_t) t].data(), (size_t) kG * 4) != 0) {
                        std::printf("  gateless %s bpw %s nt=%d t=%d DIFFERS from scalar\n",
                                    bpw(k2).c_str(), cpu::exl3_isa_name(isa), nt, t);
                        ++failures;
                        break;
                    }
                }
            }
        }
        std::printf("gateless %s bpw (768x4096 cap=%.1f, neg=%d sat=%d): scalar vs double rel %.3e row %.3e %s\n",
                    bpw(k2).c_str(), kCap, n_neg, n_sat, e.rel, e.row, failures ? "FAIL" : "ok");
    }
    return failures;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        for (const int k2 : {3, 6, 7, 8})
            for (const cpu::Exl3Isa isa : kIsas)
                if (cpu::exl3_isa_ok(isa))
                    for (const int nt : {1, 2, 3, 4}) bench(k2, isa, nt);
        return 0;
    }
    int failures = decoder_checks() + row_bound_check() + extreme_checks() + avx2_backend_checks() + fmt_checks() +
                   tiny_block_checks() + wide_group_checks() + gateless_relu2_checks();
    for (const int k2 : kRates) failures += parity(k2);
    std::printf("exl3_cpu_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
