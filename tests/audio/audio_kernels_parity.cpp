// tests/audio/audio_kernels_parity.cpp - the audio encoder's kernels against CPU references in double at the Gemma 4 E4B
// tower's sizes (1,024 wide, 8 heads of 128, FFN 4,096, a 30 s chunk of 2,999 mel frames and 750 rows) with every clamp
// firing; a row's output bitwise the same in a shorter clip; and a microbench line per kernel.
#include "audio_kernels.cuh"

#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::audio;

namespace {

constexpr int kE = 1024, kF = 4096, kOut = 1536, kHeads = 8, kHead = 128, kContext = 13, kConv = 5, kMel = 128;
constexpr int kFrames = 2999, kRows = 750;
constexpr int kShortRows = 137, kShortFrames = 4 * kShortRows;   // a shorter clip: the same leading rows
constexpr float kEps = 1e-6f, kSoftcap = 50.f, kScale = 0.5f;
constexpr double kF32Tol = 1e-4, kBf16Tol = 5e-3;
constexpr double kBf16Same = 0.99;   // the share of bf16 outputs that are the reference rounded: a slightly wrong constant moves it

int failures = 0;

float to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    std::memcpy(&x, &u, 4);
    return x;
}

// the largest error seen, absolute and relative to 1 + |want|
struct Err {
    double abs = 0, rel = 0;
    size_t n = 0, same = 0;   // values seen, and those equal to the reference rounded to bf16
    void add(double want, double got) {
        const double d = std::fabs(want - got);
        abs = std::max(abs, d);
        rel = std::max(rel, d / (1 + std::fabs(want)));
        ++n;
        same += to_bf16((float) want) == (float) got;
    }
};

void report(const char* what, const Err& e, double tol, bool prefix) {
    const bool bf16 = tol == kBf16Tol;
    const double same = (double) e.same / (double) e.n;
    const bool ok = e.rel <= tol && prefix && (!bf16 || same >= kBf16Same);
    std::printf("%-34s %s (max abs %.2e, rel %.2e, shorter clip %s", what, ok ? "ok" : "FAIL", e.abs, e.rel,
                prefix ? "bitwise the same" : "DIFFERS");
    if (bf16) std::printf(", %.3f%% the rounded reference", 100 * same);
    std::printf(")\n");
    if (!ok) ++failures;
}

std::vector<float> randv(size_t n, std::mt19937& rng, float scale = 1.f, float mean = 0.f) {
    std::normal_distribution<float> d(mean, scale);
    std::vector<float> v(n);
    for (float& x : v) x = d(rng);
    return v;
}

template <class X>
X* dev(const std::vector<X>& h) {
    X* p = nullptr;
    cudaMalloc(&p, h.size() * sizeof(X));
    cudaMemcpy(p, h.data(), h.size() * sizeof(X), cudaMemcpyHostToDevice);
    return p;
}

template <class X>
X* room(size_t n) {
    X* p = nullptr;
    cudaMalloc(&p, n * sizeof(X));
    cudaMemset(p, 0, n * sizeof(X));
    return p;
}

std::vector<float> host(const float* d, size_t n) {
    std::vector<float> h(n);
    cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost);
    return h;
}

std::vector<float> host(const __nv_bfloat16* d, size_t n) {
    std::vector<uint16_t> b(n);
    cudaMemcpy(b.data(), d, n * 2, cudaMemcpyDeviceToHost);
    std::vector<float> h(n);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t u = (uint32_t) b[i] << 16;
        std::memcpy(&h[i], &u, 4);
    }
    return h;
}

bool same_prefix(const std::vector<float>& full, const std::vector<float>& part) {
    return std::memcmp(full.data(), part.data(), part.size() * 4) == 0;
}

void release(std::initializer_list<void*> ps) {
    for (void* p : ps) cudaFree(p);
}

double clampd(double x, ClampRange c) { return std::min((double) c.hi, std::max((double) c.lo, x)); }

double silu(double x) { return x / (1 + std::exp(-x)); }

// 1 / rms of `n` values spaced `step` apart
double inv_rms(const double* v, int n) {
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += v[i] * v[i];
    return 1 / std::sqrt(ss / n + kEps);
}

template <class Fn>
double time_us(Fn&& f) {
    for (int i = 0; i < 5; ++i) f();
    cudaDeviceSynchronize();
    constexpr int iters = 100;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) f();
    cudaDeviceSynchronize();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
}

void bench(const char* what, double us, double bytes) {
    std::printf("  bench %-36s %9.1f us/call  %6.0f GB/s\n", what, us, bytes / us / 1e3);
}

// one output pixel of the first 3x3 stride-2 convolution: 128 channels, layer norm, ReLU
void conv0_pixel(const std::vector<float>& mel, const std::vector<float>& w, const std::vector<float>& nw, int frames, int ot,
                 int of, double* y) {
    double mean = 0;
    for (int c = 0; c < 128; ++c) {
        double s = 0;
        for (int kt = 0; kt < 3; ++kt)
            for (int kf = 0; kf < 3; ++kf) {
                const int it = ot * 2 + kt - 1, i = of * 2 + kf - 1;
                if (it >= 0 && it < frames && i >= 0 && i < kMel) s += (double) mel[(size_t) it * kMel + i] * w[c * 9 + kt * 3 + kf];
            }
        y[c] = s;
        mean += s / 128;
    }
    for (int c = 0; c < 128; ++c) y[c] -= mean;
    const double inv = inv_rms(y, 128);
    for (int c = 0; c < 128; ++c) y[c] = std::max(0.0, y[c] * inv * nw[c]);
}

void check_conv0(std::mt19937& rng) {
    const int f1 = (kFrames + 1) / 2, f1s = (kShortFrames + 1) / 2;
    const auto mel = randv((size_t) kFrames * kMel, rng), w = randv(128 * 9, rng, 0.3f), nw = randv(128, rng, 0.2f, 1.f);
    float *dm = dev(mel), *dw = dev(w), *dn = dev(nw);
    float* out = room<float>((size_t) f1 * 64 * 128);
    launch_sscp_conv0(dm, dw, dn, out, kShortFrames, f1s, kEps, nullptr);
    const auto part = host(out, (size_t) f1s * 64 * 128);
    launch_sscp_conv0(dm, dw, dn, out, kFrames, f1, kEps, nullptr);
    const auto got = host(out, (size_t) f1 * 64 * 128);
    Err e;
    double y[128];
    for (int ot = 0; ot < f1; ++ot)
        for (int of = 0; of < 64; ++of) {
            conv0_pixel(mel, w, nw, kFrames, ot, of, y);
            for (int c = 0; c < 128; ++c) e.add(y[c], got[((size_t) ot * 64 + of) * 128 + c]);
        }
    report("subsampling conv 0", e, kF32Tol, same_prefix(got, part));
    bench("subsampling conv 0 (2999 frames)", time_us([&] { launch_sscp_conv0(dm, dw, dn, out, kFrames, f1, kEps, nullptr); }),
          (double) kFrames * kMel * 4 + (double) f1 * 64 * 128 * 4);
    release({dm, dw, dn, out});
}

// one output pixel of the second convolution: 32 channels over 128, layer norm, ReLU
void conv1_pixel(const std::vector<float>& in, const std::vector<float>& w, const std::vector<float>& nw, int f1, int ot, int of,
                 double* y) {
    double mean = 0;
    for (int c = 0; c < 32; ++c) {
        double s = 0;
        for (int kt = 0; kt < 3; ++kt)
            for (int kf = 0; kf < 3; ++kf) {
                const int it = ot * 2 + kt - 1, i = of * 2 + kf - 1;
                if (it < 0 || it >= f1 || i < 0 || i >= 64) continue;
                const float* src = in.data() + ((size_t) it * 64 + i) * 128;
                const float* wc = w.data() + (size_t) c * 128 * 9 + kt * 3 + kf;
                for (int ci = 0; ci < 128; ++ci) s += (double) src[ci] * wc[ci * 9];
            }
        y[c] = s;
        mean += s / 32;
    }
    for (int c = 0; c < 32; ++c) y[c] -= mean;
    const double inv = inv_rms(y, 32);
    for (int c = 0; c < 32; ++c) y[c] = std::max(0.0, y[c] * inv * nw[c]);
}

void check_conv1(std::mt19937& rng) {
    const int f1 = (kFrames + 1) / 2, f1s = 2 * kShortRows;
    const auto in = randv((size_t) f1 * 64 * 128, rng, 0.5f), w = randv(32 * 128 * 9, rng, 0.03f), nw = randv(32, rng, 0.2f, 1.f);
    std::vector<float> by_tap(w.size());   // the kernel's [tap][input][output]; the reference reads [output][input][tap]
    for (int c = 0; c < 32; ++c)
        for (int ci = 0; ci < 128; ++ci)
            for (int k = 0; k < 9; ++k) by_tap[((size_t) k * 128 + ci) * 32 + c] = w[((size_t) c * 128 + ci) * 9 + k];
    float *di = dev(in), *dw = dev(by_tap), *dn = dev(nw);
    __nv_bfloat16* out = room<__nv_bfloat16>((size_t) kRows * kE);
    launch_sscp_conv1(di, dw, dn, out, f1s, kShortRows, kEps, nullptr);
    const auto part = host(out, (size_t) kShortRows * kE);
    launch_sscp_conv1(di, dw, dn, out, f1, kRows, kEps, nullptr);
    const auto got = host(out, (size_t) kRows * kE);
    Err e;
    double y[32];
    for (int ot = 0; ot < kRows; ++ot)
        for (int of = 0; of < 32; ++of) {
            conv1_pixel(in, w, nw, f1, ot, of, y);
            for (int c = 0; c < 32; ++c) e.add(y[c], got[((size_t) ot * 32 + of) * 32 + c]);
        }
    report("subsampling conv 1", e, kBf16Tol, same_prefix(got, part));
    bench("subsampling conv 1 (750 rows)", time_us([&] { launch_sscp_conv1(di, dw, dn, out, f1, kRows, kEps, nullptr); }),
          (double) f1 * 64 * 128 * 4 + (double) kRows * kE * 2);
    release({di, dw, dn, out});
}

// The kernels that work row by row. `launch(rows)` runs one over the first `rows` rows into `out` (which `reset` restores
// first, for the ones that add into it); `want(row, y)` is the reference's row of `width` values.
template <class Out, class Launch, class Want, class Reset>
void check_rows(const char* what, Out* out, int width, double tol, double bytes, Launch launch, Want want, Reset reset) {
    reset();
    launch(kShortRows);
    const auto part = host(out, (size_t) kShortRows * width);
    reset();
    launch(kRows);
    const auto got = host(out, (size_t) kRows * width);
    Err e;
    std::vector<double> y((size_t) width);
    for (int t = 0; t < kRows; ++t) {
        want(t, y.data());
        for (int c = 0; c < width; ++c) e.add(y[c], got[(size_t) t * width + c]);
    }
    report(what, e, tol, same_prefix(got, part));
    bench(what, time_us([&] { launch(kRows); }), bytes);
}

void check_norms(std::mt19937& rng) {
    const auto x = randv((size_t) kRows * kE, rng), w = randv(kE, rng, 0.2f, 1.f);
    const ClampRange cl{-0.9f, 1.1f};
    float *dx = dev(x), *dw = dev(w), *inplace = room<float>(x.size());
    __nv_bfloat16* y16 = room<__nv_bfloat16>(x.size());
    const auto normed = [&](int t, double* y) {
        for (int c = 0; c < kE; ++c) y[c] = x[(size_t) t * kE + c];
        const double inv = inv_rms(y, kE);
        for (int c = 0; c < kE; ++c) y[c] = y[c] * inv * w[c];
    };
    const double n = (double) x.size();
    check_rows("rms norm, clamp, bf16", y16, kE, kBf16Tol, n * 6,
               [&](int rows) { launch_audio_rmsnorm_bf16(dx, dw, y16, rows, kEps, cl, nullptr); },
               [&](int t, double* y) {
                   normed(t, y);
                   for (int c = 0; c < kE; ++c) y[c] = clampd(y[c], cl);
               },
               [] {});
    check_rows("rms norm in place", inplace, kE, kF32Tol, n * 8,
               [&](int rows) { launch_audio_rmsnorm_inplace(inplace, dw, rows, kEps, nullptr); }, normed,
               [&] { cudaMemcpy(inplace, dx, x.size() * 4, cudaMemcpyDeviceToDevice); });
    check_rows("to bf16", y16, kE, kBf16Tol, n * 6,
               [&](int rows) { launch_audio_to_bf16(dx, y16, (size_t) rows * kE, nullptr); },
               [&](int t, double* y) {
                   for (int c = 0; c < kE; ++c) y[c] = x[(size_t) t * kE + c];
               },
               [] {});
    release({dx, dw, inplace, y16});
}

void check_residuals(std::mt19937& rng) {
    const auto x = randv((size_t) kRows * kE, rng), g = randv((size_t) kRows * kE, rng), w = randv(kE, rng, 0.2f, 1.f);
    const ClampRange cl{-1.5f, 1.2f};
    float *dx = dev(x), *dg = dev(g), *dw = dev(w), *out = room<float>(x.size());
    const auto reset = [&] { cudaMemcpy(out, dx, x.size() * 4, cudaMemcpyDeviceToDevice); };
    const double n = (double) x.size();
    check_rows("norm and residual", out, kE, kF32Tol, n * 12,
               [&](int rows) { launch_audio_norm_res(out, dg, dw, rows, kEps, kScale, cl, nullptr); },
               [&](int t, double* y) {
                   for (int c = 0; c < kE; ++c) y[c] = clampd(g[(size_t) t * kE + c], cl);
                   const double inv = inv_rms(y, kE);
                   for (int c = 0; c < kE; ++c) y[c] = x[(size_t) t * kE + c] + y[c] * inv * kScale * w[c];
               },
               reset);
    check_rows("clamp and add", out, kE, kF32Tol, n * 12,
               [&](int rows) { launch_audio_clamp_add(out, dg, (size_t) rows * kE, cl, nullptr); },
               [&](int t, double* y) {
                   for (int c = 0; c < kE; ++c) y[c] = x[(size_t) t * kE + c] + clampd(g[(size_t) t * kE + c], cl);
               },
               reset);
    release({dx, dg, dw, out});
}

void check_gates(std::mt19937& rng) {
    const auto g = randv((size_t) kRows * kF, rng, 2.f);
    const ClampRange in{-2.f, 2.5f}, out_cl{-0.2f, 1.5f};
    float* dg = dev(g);
    __nv_bfloat16* y16 = room<__nv_bfloat16>(g.size());
    float* y32 = room<float>((size_t) kRows * kE);
    check_rows("clamp, SiLU, clamp", y16, kF, kBf16Tol, (double) g.size() * 6,
               [&](int rows) { launch_audio_silu_clamp(dg, y16, (size_t) rows * kF, in, out_cl, nullptr); },
               [&](int t, double* y) {
                   for (int c = 0; c < kF; ++c) y[c] = clampd(silu(clampd(g[(size_t) t * kF + c], in)), out_cl);
               },
               [] {});
    check_rows("gated linear unit", y32, kE, kF32Tol, (double) kRows * kE * 12,
               [&](int rows) { launch_audio_glu(dg, y32, rows, kE, in, nullptr); },
               [&](int t, double* y) {
                   const float* r = g.data() + (size_t) t * 2 * kE;
                   for (int c = 0; c < kE; ++c) y[c] = clampd(r[c], in) / (1 + std::exp(-clampd(r[kE + c], in)));
               },
               [] {});
    release({dg, y16, y32});
}

void check_dwconv(std::mt19937& rng) {
    const auto x = randv((size_t) kRows * kE, rng), w = randv((size_t) kE * kConv, rng, 0.5f), nw = randv(kE, rng, 0.2f, 1.f);
    const ClampRange cl{-0.2f, 0.8f};
    float *dx = dev(x), *dw = dev(w), *dn = dev(nw);
    __nv_bfloat16* out = room<__nv_bfloat16>(x.size());
    check_rows("causal depthwise conv, norm, SiLU", out, kE, kBf16Tol, (double) x.size() * 6,
               [&](int rows) { launch_audio_dwconv_norm_silu(dx, dw, dn, out, rows, kConv, kEps, cl, nullptr); },
               [&](int t, double* y) {
                   for (int c = 0; c < kE; ++c) {
                       double s = 0;
                       for (int j = 0; j < kConv; ++j) {
                           const int src = t - (kConv - 1) + j;
                           if (src >= 0) s += (double) x[(size_t) src * kE + c] * w[(size_t) c * kConv + j];
                       }
                       y[c] = s;
                   }
                   const double inv = inv_rms(y, kE);
                   for (int c = 0; c < kE; ++c) y[c] = clampd(silu(y[c] * inv * nw[c]), cl);
               },
               [] {});
    release({dx, dw, dn, out});
}

void check_embed_norm(std::mt19937& rng) {
    const auto g = randv((size_t) kRows * kOut, rng), b = randv(kOut, rng, 0.5f);
    float *dg = dev(g), *db = dev(b);
    __nv_bfloat16* out = room<__nv_bfloat16>(g.size());
    check_rows("bias and rms norm (1536 wide)", out, kOut, kBf16Tol, (double) g.size() * 6,
               [&](int rows) { launch_audio_bias_rmsnorm_1536(dg, db, out, rows, kEps, nullptr); },
               [&](int t, double* y) {
                   for (int c = 0; c < kOut; ++c) y[c] = (double) g[(size_t) t * kOut + c] + b[c];
                   const double inv = inv_rms(y, kOut);
                   for (int c = 0; c < kOut; ++c) y[c] *= inv;
               },
               [] {});
    release({dg, db, out});
}

// The sliding-window attention: a row reads itself and the context - 2 rows before it, each key and value clamped, the
// relative position's row added to the key, the scores capped by softcap * tanh.
struct AttnCase {
    std::vector<float> qkv, rel, pds;
    ClampRange q{-1.5f, 1.6f}, k{-1.7f, 1.4f}, v{-1.2f, 1.3f}, o{-0.6f, 0.7f};

    void row(int t, int h, double* y) const {
        const double q_scale = 1 / (std::sqrt((double) kHead) * std::log(2.0)), k_scale = std::log(1 + std::exp(1.0)) / std::log(2.0);
        const float* qr = qkv.data() + (size_t) t * 3 * kE + h * kHead;
        const int first = std::max(0, t - (kContext - 2));
        std::vector<double> s;
        double top = -1e300;
        for (int j = first; j <= t; ++j) {
            const float* kr = qkv.data() + (size_t) j * 3 * kE + kE + h * kHead;
            const float* rr = rel.data() + (size_t) (kContext - 1 - (t - j)) * kE + h * kHead;
            double d = 0;
            for (int i = 0; i < kHead; ++i) d += clampd(qr[i], q) * q_scale * pds[i] * (clampd(kr[i], k) * k_scale + rr[i]);
            s.push_back(kSoftcap * std::tanh(d / kSoftcap));
            top = std::max(top, s.back());
        }
        double sum = 0;
        for (double& x : s) sum += (x = std::exp(x - top));
        for (int i = 0; i < kHead; ++i) {
            double a = 0;
            for (int j = first; j <= t; ++j) a += s[(size_t) (j - first)] * clampd(qkv[(size_t) j * 3 * kE + 2 * kE + h * kHead + i], v);
            y[i] = clampd(a / sum, o);
        }
    }
};

void check_attention(std::mt19937& rng) {
    AttnCase c;
    c.qkv = randv((size_t) kRows * 3 * kE, rng);
    c.rel = randv((size_t) kContext * kE, rng, 0.5f);
    c.pds = randv(kHead, rng, 0.1f, 1.f);
    float *dq = dev(c.qkv), *dr = dev(c.rel), *dp = dev(c.pds);
    __nv_bfloat16* out = room<__nv_bfloat16>((size_t) kRows * kE);
    check_rows("sliding-window attention", out, kE, kBf16Tol, (double) kRows * (3 * kE * 4 + kE * 2),
               [&](int rows) {
                   launch_audio_local_attn(dq, dr, dp, out, rows, kContext, kSoftcap, c.q, c.k, c.v, c.o, nullptr);
               },
               [&](int t, double* y) {
                   for (int h = 0; h < kHeads; ++h) c.row(t, h, y + (size_t) h * kHead);
               },
               [] {});
    release({dq, dr, dp, out});
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no CUDA device\n");
        return 77;
    }
    std::mt19937 rng(7);
    check_conv0(rng);
    check_conv1(rng);
    check_norms(rng);
    check_residuals(rng);
    check_gates(rng);
    check_dwconv(rng);
    check_embed_norm(rng);
    check_attention(rng);
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
