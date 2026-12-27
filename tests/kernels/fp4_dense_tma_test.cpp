// tests/kernels/fp4_dense_tma_test.cpp - the TMA dense W4A4 product (prefill::fp4_dense) against a double-precision
// reference over the same quantized codes and scales: the plain product, the Add epilogue and the SwiGLU product; a
// token's row is the same bits at 1, 1000 and 1100 tokens, and the rereading quantizers' at 256 and 2000.  --bench:
// TFLOP/s at the Qwen3.8-27B MLP shapes against the cp.async path of prefill::fp4::run.  Exit 77 without a GPU.
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/moe_fp4.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace fd = basalt::prefill::fp4_dense;
namespace fp4 = basalt::prefill::fp4;
namespace np = basalt::kernels::nvfp4p;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fp4_dense_tma_test: CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

constexpr double kE2m1[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
double code_value(int c) { return (c & 8 ? -1.0 : 1.0) * kE2m1[c & 7]; }
double ue4m3(int b) {
    const int e = (b >> 3) & 15, m = b & 7;
    if (e == 15 && m == 7) return 0;
    return e == 0 ? std::ldexp(m / 8.0, -6) : std::ldexp(1.0 + m / 8.0, e - 7);
}

struct Planes {
    std::vector<uint8_t> bytes;
    std::vector<float> dec;   // the decoded values [rows][K]
};
Planes make_planes(int64_t rows, int64_t K, std::mt19937& rng) {
    Planes p;
    p.bytes.assign(np::bytes(rows, K), 0);
    p.dec.resize((size_t) rows * K);
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t g = 0; g < K / 16; ++g) {
            const int sb = (5 << 3 | (rng() & 7)) + 8 * (int) (rng() % 5);   // exponents 5 .. 9
            p.bytes[np::scale_offset(rows, K) + np::scale_index(r, g, K)] = (uint8_t) sb;
            for (int j = 0; j < 16; ++j) {
                const int c = (int) (rng() & 15);
                const int64_t k = g * 16 + j;
                uint8_t& b = p.bytes[(size_t) r * (K / 2) + k / 2];
                b |= (uint8_t) (c << (4 * (k & 1)));
                p.dec[(size_t) r * K + k] = (float) (code_value(c) * ue4m3(sb));
            }
        }
    return p;
}

// the activations as the quantizer wrote them: decoded values (without the token scale) from the planes
std::vector<float> decode_act(const std::vector<uint8_t>& act, int64_t T, int64_t K) {
    std::vector<float> x((size_t) T * K);
    const uint8_t* scales = act.data() + (size_t) T * (K / 2);
    for (int64_t t = 0; t < T; ++t)
        for (int64_t k = 0; k < K; ++k) {
            const int b = act[(size_t) t * (K / 2) + k / 2], c = (k & 1) ? b >> 4 : b & 15, g = (int) (k / 16);
            const int64_t tile = (t / 256) * (K / 256) + g / 16;
            const int sb = scales[tile * 4096 + (t % 256) * 16 + g % 16];
            x[(size_t) t * K + k] = (float) (code_value(c) * ue4m3(sb));
        }
    return x;
}

template <class T> T* dev_copy(const std::vector<T>& v) {
    T* d = nullptr;
    ck(cudaMalloc(&d, v.size() * sizeof(T)), "cudaMalloc");
    ck(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    return d;
}
// BF16 bits to float (exact)
std::vector<float> from_bf16(const std::vector<uint16_t>& h) {
    std::vector<float> f(h.size());
    for (size_t i = 0; i < h.size(); ++i) {
        const uint32_t u = (uint32_t) h[i] << 16;
        std::memcpy(&f[i], &u, 4);
    }
    return f;
}

template <class T> std::vector<T> host_copy(const T* d, size_t n) {
    std::vector<T> v(n);
    ck(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
    return v;
}

struct Ref {
    std::vector<double> sum, abs;   // [T][rows]
};
Ref reference(const std::vector<float>& w, const std::vector<float>& x, int64_t rows, int64_t K, int64_t T) {
    Ref r;
    r.sum.resize((size_t) T * rows);
    r.abs.resize((size_t) T * rows);
    for (int64_t t = 0; t < T; ++t)
        for (int64_t i = 0; i < rows; ++i) {
            double s = 0, a = 0;
            const float* wr = &w[(size_t) i * K];
            const float* xr = &x[(size_t) t * K];
            for (int64_t k = 0; k < K; ++k) {
                const double v = (double) wr[k] * xr[k];
                s += v;
                a += std::fabs(v);
            }
            r.sum[(size_t) t * rows + i] = s;
            r.abs[(size_t) t * rows + i] = a;
        }
    return r;
}

// A partial final scale tile, a padded BF16 stride and more than one group of
// 16-value blocks per thread. Compare the entire activation, including padding.
bool amax_strided() {
    constexpr int rows = 33, cols = 17408, ld = cols + 4;
    std::mt19937 rng(71);
    std::vector<uint16_t> x((size_t) rows * ld, 0);
    for (int r = 1; r < rows; ++r)
        for (int i = 0; i < cols; ++i) {
            const auto bits = rng();
            x[r * ld + i] = (uint16_t) ((0x3a00 + (bits & 0x7ff)) | (bits & 0x8000));
        }
    const auto xf = from_bf16(x);
    std::vector<float> mx(rows, 0.0f);
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < cols; ++i) mx[r] = std::max(mx[r], std::fabs(xf[r * ld + i]));
    auto* bf = dev_copy(x);
    auto* fp = dev_copy(xf);
    auto* dm = dev_copy(mx);
    const size_t bytes = fd::act_bytes(rows, cols);
    auto* a = dev_copy(std::vector<uint8_t>(bytes, 0xaa));
    auto* b = dev_copy(std::vector<uint8_t>(bytes, 0x55));
    auto* ga = dev_copy(std::vector<float>(rows, -1.0f));
    auto* gb = dev_copy(std::vector<float>(rows, -2.0f));
    fd::quantize(fp, rows, cols, ld, a, ga, nullptr);
    fd::quantize_amax(bf, dm, rows, cols, ld, b, gb, nullptr);
    ck(cudaDeviceSynchronize(), "sync strided quantize_amax");
    const bool same = host_copy(a, bytes) == host_copy(b, bytes) && host_copy(ga, rows) == host_copy(gb, rows);
    cudaFree(bf);
    cudaFree(fp);
    cudaFree(dm);
    cudaFree(a);
    cudaFree(b);
    cudaFree(ga);
    cudaFree(gb);
    std::printf("fp4 dense strided amax: %s\n", same ? "bitwise" : "DIFFER");
    return same;
}

// The quantizers that read a row more than once, at a chunk larger than an integrated GPU's L2 (they may launch it in another
// shape there): the codes, scales, token scales and normed rows are those of the same rows in 256-row chunks, bit for bit,
// and the token scales and decoded rows are a double-precision reference's within the FP4 grid.
bool large_chunk() {
    constexpr int64_t T = 2000, K = 6656, S = 256;   // the last scale tile is partial
    constexpr double kTop = 6.0 * 448.0;
    constexpr float eps = 1e-6f, fixed = 0.004f;
    std::mt19937 rng(29);
    std::normal_distribution<float> nd;
    std::vector<float> x((size_t) T * K), w((size_t) K);
    for (size_t i = 0; i < x.size(); ++i) x[i] = nd(rng) * (1.0f + (float) (i / K % 7));
    for (auto& v : w) v = 1.0f + 0.1f * nd(rng);
    float *dx = dev_copy(x), *dw = dev_copy(w), *df = dev_copy(std::vector<float>(4, fixed));
    const size_t bytes = fd::act_bytes(T, K), codes = (size_t) T * (K / 2), tile = (size_t) (K / 256) * 4096;
    auto* act = dev_copy(std::vector<uint8_t>(bytes, 0xaa));
    auto* part = dev_copy(std::vector<uint8_t>(fd::act_bytes(S, K), 0x55));
    auto* gs = dev_copy(std::vector<float>((size_t) T, -1.0f));
    auto* xn = dev_copy(std::vector<float>((size_t) T * K, 0.0f));
    auto* xp = dev_copy(std::vector<float>((size_t) S * K, 0.0f));
    bool ok = true;
    const char* names[] = {"quantize", "rms_norm_quantize", "rms_norm_quantize with normed rows", "rms_norm_quantize_static"};
    for (int kind = 0; kind < 4; ++kind) {
        const auto run = [&](const float* in, int64_t n, void* a, float* g, float* normed) {
            if (kind == 0) fd::quantize(in, n, K, K, a, g, nullptr);
            else if (kind == 3) fd::rms_norm_quantize_static(in, dw, eps, n, K, df, a, g, nullptr);
            else fd::rms_norm_quantize(in, dw, eps, n, K, a, g, kind == 2 ? normed : nullptr, nullptr);
        };
        run(dx, T, act, gs, xn);
        ck(cudaDeviceSynchronize(), "sync large chunk");
        const auto a = host_copy((const uint8_t*) act, bytes);
        const auto g = host_copy(gs, T);
        const auto n = kind == 2 ? host_copy(xn, (size_t) T * K) : std::vector<float>();
        bool same = true;
        for (int64_t t = 0; t < T; t += S) {
            const int64_t m = std::min(S, T - t);
            run(dx + t * K, m, part, gs, xp);
            ck(cudaDeviceSynchronize(), "sync small chunk");
            const auto b = host_copy((const uint8_t*) part, fd::act_bytes(m, K));
            const auto h = host_copy(gs, m);
            same &= std::memcmp(&a[(size_t) t * (K / 2)], b.data(), (size_t) m * (K / 2)) == 0;
            same &= std::memcmp(&a[codes + (size_t) (t / S) * tile], &b[(size_t) m * (K / 2)], tile) == 0;
            same &= std::memcmp(&g[(size_t) t], h.data(), (size_t) m * 4) == 0;
            if (kind == 2) {
                const auto q = host_copy(xp, (size_t) m * K);
                same &= std::memcmp(&n[(size_t) t * K], q.data(), (size_t) m * K * 4) == 0;
            }
        }
        // the double reference: a token scale's relative error, a normed row's, and a decoded value's distance in token maxima
        const auto d = decode_act(a, T, K);
        double eg = 0, en = 0, eq = 0;
        for (int64_t t = 0; t < T; ++t) {
            const float* r = &x[(size_t) t * K];
            double ss = 0, amax = 0;
            for (int64_t k = 0; k < K; ++k) ss += (double) r[k] * r[k];
            const double inv = kind == 0 ? 1.0 : 1.0 / std::sqrt(ss / K + eps);
            const auto ref = [&](int64_t k) { return kind == 0 ? (double) r[k] : r[k] * inv * w[(size_t) k]; };
            for (int64_t k = 0; k < K; ++k) amax = std::max(amax, std::fabs(ref(k)));
            const double want = kind == 3 ? fixed : amax / kTop;
            eg = std::max(eg, std::fabs(g[(size_t) t] - want) / want);
            for (int64_t k = 0; k < K; ++k) {
                const size_t i = (size_t) t * K + k;
                eq = std::max(eq, std::fabs(ref(k) - (double) g[(size_t) t] * d[i]) / amax);
                if (kind == 2) en = std::max(en, std::fabs(n[i] - ref(k)) / amax);
            }
        }
        const bool good = same && eg < 1e-6 && en < 1e-6 && eq < 0.25;   // false for a NaN too
        std::printf("fp4 dense %s [%lld x %lld]: %s 256-row chunks'; token scale rel err %.3g, normed row %.3g, decoded %.3g of amax%s\n",
                    names[kind], (long long) T, (long long) K, same ? "bitwise" : "DIFFERS from", eg, en, eq, good ? "" : "  FAIL");
        ok &= good;
    }
    for (void* p : {(void*) dx, (void*) dw, (void*) df, (void*) act, (void*) part, (void*) gs, (void*) xn, (void*) xp}) cudaFree(p);
    return ok;
}

static uint64_t fnv64(const void* data, size_t n) {
    uint64_t h = 14695981039346656037ull;
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

// Platform-stable deterministic float generator (identical across libc++/libstdc++/MSVC) for frozen baseline hashes.
static float det_f32(uint32_t& st) {
    st ^= st << 13;
    st ^= st >> 17;
    st ^= st << 5;
    return (float) ((int32_t) (st >> 8) - (1 << 23)) * (1.0f / (float) (1 << 22));
}

// Parity of single-pass quantize across dispatched widths (K=2048, 5120, 12288) against quantize_amax on exact BF16 rows,
// frozen baseline quantize_kernel<false> hashes, CPU NVFP4 decode reference, and chunk/position invariance, plus fused
// add_norm_rms_quantize[_static] at K=5120 and K=8192 against double-precision CPU reference, frozen baseline residual
// hashes, separate rms_norm_quantize[_static], w_next=nullptr, and aligned/unaligned chunk starts.
bool quantize_1pass_and_fused_add_norm() {
    bool ok = true;
    // 1. Single-pass quantize vs quantize_amax, frozen baseline quantize_kernel<false> hashes, CPU decode check & pos-invariance.
    struct QCase { int64_t K; uint64_t want; };
    const QCase q_cases[] = {
        {2048, 0x5ed3137e01e7d4fbull},
        {5120, 0xaee4997ccb068350ull},
        {12288, 0xef6647e88edebbe4ull},
    };
    for (const auto& qc : q_cases) {
        const int64_t K = qc.K;
        const uint64_t want_q_hash = qc.want;
        constexpr int64_t T = 300, S = 256;
        const int64_t ld = K + 4;
        std::mt19937 rng((unsigned) (103 + K));
        std::vector<uint16_t> xbf((size_t) T * ld, 0);
        for (int64_t r = 1; r < T; ++r)   // keep row 0 all zeros to exercise g == 0
            for (int64_t k = 0; k < K; ++k) {
                const uint32_t bits = rng();
                xbf[(size_t) r * ld + k] = (uint16_t) ((0x3a00 + (bits & 0x7ff)) | (bits & 0x8000));
            }
        const auto xf = from_bf16(xbf);
        std::vector<float> mx((size_t) T, 0.0f);
        for (int64_t r = 0; r < T; ++r)
            for (int64_t k = 0; k < K; ++k) mx[(size_t) r] = std::max(mx[(size_t) r], std::fabs(xf[(size_t) r * ld + k]));
        auto* dbf = dev_copy(xbf);
        auto* dfp = dev_copy(xf);
        auto* dmx = dev_copy(mx);
        const size_t bytes = fd::act_bytes(T, K);
        auto* a1 = dev_copy(std::vector<uint8_t>(bytes, 0xaa));
        auto* a2 = dev_copy(std::vector<uint8_t>(bytes, 0x55));
        auto* g1 = dev_copy(std::vector<float>((size_t) T, -1.0f));
        auto* g2 = dev_copy(std::vector<float>((size_t) T, -2.0f));
        fd::quantize(dfp, T, K, ld, a1, g1, nullptr);
        fd::quantize_amax(dbf, dmx, T, K, ld, a2, g2, nullptr);
        ck(cudaDeviceSynchronize(), "sync quantize_1pass");
        const auto ha1 = host_copy(a1, bytes);
        const auto hg1 = host_copy(g1, T);
        const bool same = (ha1 == host_copy(a2, bytes)) && (hg1 == host_copy(g2, T));

        // General FP32 inputs (platform-stable deterministic values + zero row) vs CPU reference, frozen baseline hash & pos-inv
        uint32_t st = (uint32_t) (0x9e3779b9u ^ (uint32_t) K);
        std::vector<float> xg((size_t) T * K, 0.0f);
        for (int64_t r = 1; r < T; ++r)
            for (int64_t k = 0; k < K; ++k) xg[(size_t) r * K + k] = det_f32(st) * (0.25f + (float) (r % 9));
        auto* dxg = dev_copy(xg);
        auto* ag = dev_copy(std::vector<uint8_t>(bytes, 0xaa));
        auto* gg = dev_copy(std::vector<float>((size_t) T, -1.0f));
        auto* ap = dev_copy(std::vector<uint8_t>(fd::act_bytes(S, K), 0x33));
        auto* gp = dev_copy(std::vector<float>((size_t) S, -3.0f));
        fd::quantize(dxg, T, K, K, ag, gg, nullptr);
        ck(cudaDeviceSynchronize(), "sync quantize_1pass_fp32");
        const auto hag = host_copy(ag, bytes);
        const auto hgg = host_copy(gg, T);
        const auto hdec = decode_act(hag, T, K);
        double gs_abs = 0.0, gs_rel = 0.0, dec_abs = 0.0, dec_rel = 0.0;
        for (int64_t r = 0; r < T; ++r) {
            double amax = 0.0;
            for (int64_t k = 0; k < K; ++k) amax = std::max(amax, std::fabs((double) xg[(size_t) r * K + k]));
            const double want = amax / (6.0 * 448.0);
            const double ga = std::fabs((double) hgg[(size_t) r] - want);
            gs_abs = std::max(gs_abs, ga);
            if (want > 0.0) gs_rel = std::max(gs_rel, ga / want);
            else if (hgg[(size_t) r] != 0.0f) gs_rel = 1.0;
            for (int64_t k = 0; k < K; ++k) {
                const double dv = (double) hdec[(size_t) r * K + k] * (double) hgg[(size_t) r];
                const double da = std::fabs(dv - (double) xg[(size_t) r * K + k]);
                dec_abs = std::max(dec_abs, da);
                if (amax > 0.0) dec_rel = std::max(dec_rel, da / amax);
            }
        }
        bool inv_q = true;
        const size_t qcodes = (size_t) T * (K / 2), qtile = (size_t) (K / 256) * 4096;
        for (const int64_t start : {int64_t{0}, int64_t{17}, int64_t{129}, int64_t{256}}) {
            const int64_t m = std::min(S, T - start);
            fd::quantize(dxg + start * K, m, K, K, ap, gp, nullptr);
            ck(cudaDeviceSynchronize(), "sync quantize_1pass_part");
            const auto pa = host_copy(ap, fd::act_bytes(m, K));
            const auto pg = host_copy(gp, m);
            inv_q &= std::memcmp(&hag[(size_t) start * (K / 2)], pa.data(), (size_t) m * (K / 2)) == 0;
            inv_q &= std::memcmp(&hgg[(size_t) start], pg.data(), (size_t) m * sizeof(float)) == 0;
            if (start % S == 0) inv_q &= std::memcmp(&hag[qcodes + (size_t) (start / S) * qtile], &pa[(size_t) m * (K / 2)], qtile) == 0;
        }
        const uint64_t h_fp32 = fnv64(hag.data(), hag.size()) ^ fnv64(hgg.data(), hgg.size() * sizeof(float));
        const bool hash_ok = (h_fp32 == want_q_hash);
        const bool qok = same && inv_q && hash_ok && gs_rel < 1e-6 && dec_rel < 0.25;
        std::printf("fp4 dense quantize_1pass [%lld x %lld]: %s quantize_amax, gs abs %.3g rel %.3g, dec abs %.3g rel %.3g, pos-inv %s, base-hash %s (%016llx)%s\n",
                    (long long) T, (long long) K, same ? "bitwise" : "DIFFERS from", gs_abs, gs_rel, dec_abs, dec_rel,
                    inv_q ? "bitwise" : "DIFF", hash_ok ? "exact" : "DIFF", (unsigned long long) h_fp32, qok ? "" : "  FAIL");
        ok &= qok;
        for (void* p : {(void*) dbf, (void*) dfp, (void*) dmx, (void*) a1, (void*) a2, (void*) g1, (void*) g2,
                        (void*) dxg, (void*) ag, (void*) gg, (void*) ap, (void*) gp}) cudaFree(p);
    }
    // 2. Fused add_norm_rms_quantize_static (T=256) and add_norm_rms_quantize (T=1024) at K=5120 and K=8192.
    struct FuseCase { int64_t K; uint64_t hash_static, hash_dynamic; };
    const FuseCase f_cases[] = {
        {5120, 0xe790b661643e03fbull, 0x472404229c81e6e6ull},
        {8192, 0xdc60292a9b2bba0dull, 0x050a57976e96f48cull},
    };
    for (const auto& fc : f_cases) {
        const int64_t K = fc.K;
        constexpr int64_t T = 513, S = 256;
        constexpr float eps_post = 1e-6f, eps_next = 1e-6f, fixed = 0.004f;
        uint32_t st = (uint32_t) (0x85ebca6bu ^ (uint32_t) K);
        std::vector<float> x0((size_t) T * K), y((size_t) T * K), wp((size_t) K), wn((size_t) K);
        for (size_t i = 0; i < x0.size(); ++i) {
            x0[i] = det_f32(st) * (1.0f + (float) (i / K % 5));
            y[i] = det_f32(st) * (0.5f + (float) (i / K % 3));
        }
        for (int64_t k = 0; k < K; ++k) {
            wp[(size_t) k] = 1.0f + 0.1f * det_f32(st);
            wn[(size_t) k] = 1.0f + 0.1f * det_f32(st);
        }
        std::fill(y.begin(), y.begin() + K, 0.0f);
        float *dy = dev_copy(y), *dwp = dev_copy(wp), *dwn = dev_copy(wn);
        float* df = dev_copy(std::vector<float>(4, fixed));
        const size_t bytes = fd::act_bytes(T, K), codes = (size_t) T * (K / 2), tile = (size_t) (K / 256) * 4096;
        float *dx = nullptr, *dx_part = nullptr;
        ck(cudaMalloc(&dx, (size_t) T * K * sizeof(float)), "malloc dx");
        ck(cudaMalloc(&dx_part, (size_t) S * K * sizeof(float)), "malloc dx_part");
        auto* af = dev_copy(std::vector<uint8_t>(bytes, 0xaa));
        auto* ar = dev_copy(std::vector<uint8_t>(bytes, 0x55));
        auto* ap = dev_copy(std::vector<uint8_t>(fd::act_bytes(S, K), 0x33));
        auto* gf = dev_copy(std::vector<float>((size_t) T, -1.0f));
        auto* gr = dev_copy(std::vector<float>((size_t) T, -2.0f));
        auto* gp = dev_copy(std::vector<float>((size_t) S, -3.0f));

        for (int is_static : {1, 0}) {
            ck(cudaMemcpy(dx, x0.data(), (size_t) T * K * sizeof(float), cudaMemcpyHostToDevice), "copy x0");
            ck(cudaMemset(af, 0xaa, bytes), "memset af");
            ck(cudaMemset(ar, 0x55, bytes), "memset ar");
            if (is_static) {
                fd::add_norm_rms_quantize_static(dx, dy, dwp, eps_post, dwn, eps_next, T, K, df, af, gf, nullptr);
                fd::rms_norm_quantize_static(dx, dwn, eps_next, T, K, df, ar, gr, nullptr);
            } else {
                fd::add_norm_rms_quantize(dx, dy, dwp, eps_post, dwn, eps_next, T, K, af, gf, nullptr);
                fd::rms_norm_quantize(dx, dwn, eps_next, T, K, ar, gr, nullptr, nullptr);
            }
            ck(cudaDeviceSynchronize(), "sync add_norm_rms_quantize");
            const auto hx = host_copy(dx, (size_t) T * K);
            const auto haf = host_copy(af, bytes), har = host_copy(ar, bytes);
            const auto hgf = host_copy(gf, T), hgr = host_copy(gr, T);
            const bool quant_same = (haf == har) && (hgf == hgr);

            // Double-precision check on updated residual x_new (both max abs and max rel error)
            double max_x_abs = 0.0, max_x_rel = 0.0;
            for (int64_t t = 0; t < T; ++t) {
                double ss = 0.0, scale = 1e-6;
                for (int64_t k = 0; k < K; ++k) {
                    const double yv = y[(size_t) t * K + k];
                    ss += yv * yv;
                    scale = std::max(scale, std::fabs((double) x0[(size_t) t * K + k]));
                }
                const double inv = 1.0 / std::sqrt(ss / K + eps_post);
                for (int64_t k = 0; k < K; ++k) {
                    const double want = (double) x0[(size_t) t * K + k] + (double) y[(size_t) t * K + k] * inv * (double) wp[(size_t) k];
                    scale = std::max(scale, std::fabs(want));
                    const double diff = std::fabs((double) hx[(size_t) t * K + k] - want);
                    max_x_abs = std::max(max_x_abs, diff);
                    max_x_rel = std::max(max_x_rel, diff / scale);
                }
            }
            // Position invariance across both aligned (0, 256, 512) and unaligned (17, 129, 257) starts!
            bool inv_same = true;
            for (const int64_t start : {int64_t{0}, int64_t{17}, int64_t{129}, int64_t{256}, int64_t{257}, int64_t{512}}) {
                const int64_t m = std::min(S, T - start);
                ck(cudaMemcpy(dx_part, x0.data() + (size_t) start * K, (size_t) m * K * sizeof(float), cudaMemcpyHostToDevice), "copy x_part");
                if (is_static) fd::add_norm_rms_quantize_static(dx_part, dy + start * K, dwp, eps_post, dwn, eps_next, m, K, df, ap, gp, nullptr);
                else fd::add_norm_rms_quantize(dx_part, dy + start * K, dwp, eps_post, dwn, eps_next, m, K, ap, gp, nullptr);
                ck(cudaDeviceSynchronize(), "sync part");
                const auto px = host_copy(dx_part, (size_t) m * K);
                const auto pa = host_copy(ap, fd::act_bytes(m, K));
                const auto pg = host_copy(gp, m);
                inv_same &= std::memcmp(&hx[(size_t) start * K], px.data(), (size_t) m * K * sizeof(float)) == 0;
                inv_same &= std::memcmp(&haf[(size_t) start * (K / 2)], pa.data(), (size_t) m * (K / 2)) == 0;
                inv_same &= std::memcmp(&hgf[(size_t) start], pg.data(), (size_t) m * sizeof(float)) == 0;
                if (start % S == 0) inv_same &= std::memcmp(&haf[codes + (size_t) (start / S) * tile], &pa[(size_t) m * (K / 2)], tile) == 0;
            }
            // Last-layer mode (w_next == nullptr): dynamic path writes x only; static path rejects null w_next.
            bool last_same = true;
            const char* last_label = "n/a";
            if (!is_static) {
                ck(cudaMemcpy(dx_part, x0.data(), (size_t) S * K * sizeof(float), cudaMemcpyHostToDevice), "copy x_last");
                fd::add_norm_rms_quantize(dx_part, dy, dwp, eps_post, nullptr, eps_next, S, K, nullptr, nullptr, nullptr);
                ck(cudaDeviceSynchronize(), "sync last");
                const auto last_x = host_copy(dx_part, (size_t) S * K);
                last_same = std::memcmp(hx.data(), last_x.data(), (size_t) S * K * sizeof(float)) == 0;
                last_label = last_same ? "bitwise" : "DIFF";
            } else {
                bool threw = false;
                try {
                    fd::add_norm_rms_quantize_static(dx_part, dy, dwp, eps_post, nullptr, eps_next, S, K, df, ap, gp, nullptr);
                } catch (const std::invalid_argument&) {
                    threw = true;
                }
                last_same = threw;
                last_label = threw ? "n/a (throws)" : "ACCEPTED (FAIL)";
            }
            const uint64_t h_x = fnv64(hx.data(), hx.size() * sizeof(float));
            const uint64_t want_x = is_static ? fc.hash_static : fc.hash_dynamic;
            const bool hash_ok = (h_x == want_x);
            const bool good = quant_same && inv_same && last_same && hash_ok && max_x_rel < 1e-5;
            std::printf("fp4 dense add_norm_rms_quantize%s [K=%lld]: quant %s, pos-inv %s, w_next=null %s, x abs %.3g rel %.3g, base-hash %s (%016llx)%s\n",
                        is_static ? "_static" : "", (long long) K, quant_same ? "bitwise" : "DIFF",
                        inv_same ? "bitwise" : "DIFF", last_label, max_x_abs, max_x_rel,
                        hash_ok ? "exact" : "DIFF", (unsigned long long) h_x, good ? "" : "  FAIL");
            ok &= good;
        }
        for (void* p : {(void*) dy, (void*) dwp, (void*) dwn, (void*) df, (void*) dx, (void*) dx_part, (void*) af, (void*) ar, (void*) ap, (void*) gf, (void*) gr, (void*) gp})
            cudaFree(p);
    }
    return ok;
}

int bench(bool cold);
int bench_museglimmer();

}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0)
        return bench(argc > 2 && std::strcmp(argv[2], "--cold") == 0);
    if (argc > 1 && std::strcmp(argv[1], "--bench-museglimmer") == 0) return bench_museglimmer();

    if (!amax_strided() || !large_chunk() || !quantize_1pass_and_fused_add_norm()) return 1;
    const int64_t R = 512, K = 1280, T = 1100, T2 = 1000;   // R a multiple of 256: the SwiGLU output is quantized again
    std::mt19937 rng(11);
    const Planes wg = make_planes(R, K, rng), wu = make_planes(R, K, rng);
    std::normal_distribution<float> nd;
    std::vector<float> x((size_t) T * K);
    for (size_t i = 0; i < x.size(); ++i) x[i] = nd(rng) * (1.0f + (float) (i / K % 7));
    for (int64_t k = 0; k < K; k += 16) x[5 * K + k] *= 50.0f;   // outliers inside a token
    const float sg = 0.37f, su = 1.9f;
    const float scales[2] = {sg, su};

    uint8_t *dwg = dev_copy(wg.bytes), *dwu = dev_copy(wu.bytes);
    float* dx = dev_copy(x);
    float* dsc = dev_copy(std::vector<float>(scales, scales + 2));
    void* act;
    float *gs, *y, *y2, *y1;
    uint16_t* yh;
    ck(cudaMalloc(&act, fd::act_bytes(T, K)), "malloc act");
    ck(cudaMalloc(&gs, T * 4), "malloc gs");
    ck(cudaMalloc(&y, (size_t) T * R * 4), "malloc y");
    ck(cudaMalloc(&y2, (size_t) T * R * 4), "malloc y2");
    ck(cudaMalloc(&y1, (size_t) R * 4), "malloc y1");
    ck(cudaMalloc(&yh, (size_t) T * R * 2), "malloc yh");

    fd::quantize(dx, T, K, K, act, gs, nullptr);
    fd::product(dwg, dsc, R, K, act, gs, T, y, R, false, nullptr);
    fd::swiglu(dwg, dwu, dsc, dsc + 1, R, K, act, gs, T, yh, R, nullptr);
    // the Add epilogue on top of the plain product's output
    std::vector<float> res((size_t) T * R);
    for (size_t i = 0; i < res.size(); ++i) res[i] = nd(rng);
    float* dres = dev_copy(res);
    fd::product(dwg, dsc, R, K, act, gs, T, dres, R, true, nullptr);
    // fewer tokens, each token quantized again, from the same buffers
    fd::quantize(dx, T2, K, K, act, gs, nullptr);
    fd::product(dwg, dsc, R, K, act, gs, T2, y2, R, false, nullptr);
    fd::quantize(dx, 1, K, K, act, gs, nullptr);
    fd::product(dwg, dsc, R, K, act, gs, 1, y1, R, false, nullptr);
    const bool launch_err = cudaDeviceSynchronize() != cudaSuccess;

    fd::quantize(dx, T, K, K, act, gs, nullptr);
    ck(cudaDeviceSynchronize(), "sync quantize");
    const auto actb = host_copy((const uint8_t*) act, fd::act_bytes(T, K));
    const auto gsh = host_copy(gs, T);
    const auto xd = decode_act(actb, T, K);
    const Ref rg = reference(wg.dec, xd, R, K, T), ru = reference(wu.dec, xd, R, K, T);
    const auto hy = host_copy(y, (size_t) T * R), hy2 = host_copy(y2, (size_t) T2 * R), hy1 = host_copy(y1, R);
    const auto hh = from_bf16(host_copy(yh, (size_t) T * R));
    const auto hres = host_copy(dres, (size_t) T * R);

    double worst_plain = 0, worst_add = 0, worst_sw = 0, worst_q = 0;
    bool all_finite = true;
    for (int64_t t = 0; t < T; ++t) {
        all_finite &= std::isfinite(gsh[(size_t) t]);
        for (int64_t i = 0; i < R; ++i) {
            const size_t o = (size_t) t * R + i;
            all_finite &= std::isfinite(hy[o]) && std::isfinite(hres[o]) && std::isfinite(hh[o]);
            const double g = (double) gsh[t] * sg, u = (double) gsh[t] * su;
            const double den = (double) gsh[t] * sg * rg.abs[o] + 1e-30;
            const double ep = std::fabs(hy[o] - g * rg.sum[o]) / den;
            const double ea = std::fabs(hres[o] - (res[o] + g * rg.sum[o])) / den;
            const double gv = g * rg.sum[o], uv = u * ru.sum[o];
            const double ref = gv / (1.0 + std::exp(-gv)) * uv;
            const double gb = g * rg.abs[o], ub = u * ru.abs[o];
            // the bounds of the products' rounding, plus BF16's half step of the output
            const double tol = 1.1 * gb * std::fabs(uv) + std::fabs(gv / (1.0 + std::exp(-gv))) * ub + std::fabs(ref) / 256.0 + 1e-30;
            const double es = std::fabs(hh[o] - ref) / tol;
            all_finite &= std::isfinite(ep) && std::isfinite(ea) && std::isfinite(es);
            if (std::isfinite(ep)) worst_plain = std::max(worst_plain, ep);
            if (std::isfinite(ea)) worst_add = std::max(worst_add, ea);
            if (std::isfinite(es)) worst_sw = std::max(worst_sw, es);
        }
    }
    // the quantizer: each token's scale is amax / (6 * 448) and the decoded row is within the FP4 grid's reach of x
    for (int64_t t = 0; t < T; ++t) {
        double amax = 0, err = 0;
        for (int64_t k = 0; k < K; ++k) {
            const float xdv = xd[(size_t) t * K + k];
            all_finite &= std::isfinite(xdv);
            amax = std::max(amax, (double) std::fabs(x[(size_t) t * K + k]));
            err = std::max(err, std::fabs(x[(size_t) t * K + k] - (double) gsh[t] * xdv));
        }
        const double eq1 = std::fabs(gsh[t] - amax / (6.0 * 448.0)) / (amax / (6.0 * 448.0));
        const double eq2 = err / amax / 0.25;
        all_finite &= std::isfinite(eq1) && std::isfinite(eq2);
        if (std::isfinite(eq1)) worst_q = std::max(worst_q, eq1);
        if (std::isfinite(eq2)) worst_q = std::max(worst_q, eq2);   // half a step of 2 .. 3 spacing near the top, with the scale's rounding
    }
    // the norm in the quantizer: its codes and token scales are quantize()'s of its own normed rows
    bool norm_same = false;
    {
        std::vector<float> nw(K);
        for (auto& v : nw) v = 1.0f + 0.1f * nd(rng);
        float* dnw = dev_copy(nw);
        float *dxn, *gs2;
        void* act2;
        ck(cudaMalloc(&dxn, (size_t) T * K * 4), "malloc dxn");
        ck(cudaMalloc(&gs2, T * 4), "malloc gs2");
        ck(cudaMalloc(&act2, fd::act_bytes(T, K)), "malloc act2");
        fd::rms_norm_quantize(dx, dnw, 1e-6f, T, K, act, gs, dxn, nullptr);
        fd::quantize(dxn, T, K, K, act2, gs2, nullptr);
        ck(cudaDeviceSynchronize(), "sync norm_quantize");
        const auto gs_h = host_copy(gs, T), gs2_h = host_copy(gs2, T);
        bool gs_fin = true;
        for (float v : gs_h) gs_fin &= std::isfinite(v);
        norm_same = gs_fin && host_copy((const uint8_t*) act, fd::act_bytes(T, K)) == host_copy((const uint8_t*) act2, fd::act_bytes(T, K)) &&
                    gs_h == gs2_h;
        std::printf("fp4 dense rms_norm_quantize: codes and scales %s\n", norm_same ? "bitwise quantize's of its normed rows" : "DIFFER");
    }
    // SwiGLU's per-token amax: quantize_amax of its output gives quantize's codes and scales, reading the rows once
    bool amax_same = false;
    {
        float *hmax, *gs3, *gs4;
        void *a3, *a4;
        ck(cudaMalloc(&hmax, T * 4), "malloc hmax");
        ck(cudaMalloc(&gs3, T * 4), "malloc gs3");
        ck(cudaMalloc(&gs4, T * 4), "malloc gs4");
        ck(cudaMalloc(&a3, fd::act_bytes(T, R)), "malloc a3");
        ck(cudaMalloc(&a4, fd::act_bytes(T, R)), "malloc a4");
        fd::quantize(dx, T, K, K, act, gs, nullptr);
        fd::swiglu(dwg, dwu, dsc, dsc + 1, R, K, act, gs, T, yh, R, nullptr, hmax);
        ck(cudaDeviceSynchronize(), "sync swiglu amax");
        float* yf = dev_copy(from_bf16(host_copy(yh, (size_t) T * R)));   // the same values as FP32 rows
        fd::quantize(yf, T, R, R, a3, gs3, nullptr);
        fd::quantize_amax(yh, hmax, T, R, R, a4, gs4, nullptr);
        ck(cudaDeviceSynchronize(), "sync quantize_amax");
        const auto gs3_h = host_copy(gs3, T), gs4_h = host_copy(gs4, T);
        bool gs3_fin = true;
        for (float v : gs3_h) gs3_fin &= std::isfinite(v);
        amax_same = gs3_fin && host_copy((const uint8_t*) a3, fd::act_bytes(T, R)) == host_copy((const uint8_t*) a4, fd::act_bytes(T, R)) &&
                    gs3_h == gs4_h;
        std::printf("fp4 dense swiglu amax + quantize_amax: %s\n", amax_same ? "bitwise quantize's" : "DIFFER");
    }
    // swiglu_f32: swiglu's values unrounded, so rounded to BF16 they are swiglu's rows bitwise
    bool f32_same = false, q_same = false;
    std::vector<uint16_t> full_gate;
    {
        float* yf;
        ck(cudaMalloc(&yf, (size_t) T * R * 4), "malloc yf");
        fd::swiglu(dwg, dwu, dsc, dsc + 1, R, K, act, gs, T, yh, R, nullptr);
        fd::swiglu_f32(dwg, dwu, dsc, dsc + 1, R, K, act, gs, T, yf, R, nullptr);
        ck(cudaDeviceSynchronize(), "sync swiglu_f32");
        const auto hf = host_copy(yf, (size_t) T * R);
        full_gate = host_copy(yh, (size_t) T * R);
        const auto& hh = full_gate;
        f32_same = true;
        for (size_t i = 0; i < hf.size() && f32_same; ++i) {
            uint32_t b;
            std::memcpy(&b, &hf[i], 4);
            f32_same = (uint16_t) ((b + 0x7fffu + ((b >> 16) & 1u)) >> 16) == hh[i];
        }
        std::printf("fp4 dense swiglu_f32: %s\n", f32_same ? "swiglu's values, bitwise once rounded" : "DIFFER");
        // swiglu_quantize_static: quantize_static's codes, scales and token scales of swiglu_f32's rows, the largest
        // values past the static scale's range (saturating)
        float amax = 0.0f;
        for (float v : hf) amax = std::max(amax, std::fabs(v));
        float* in_scale = dev_copy(std::vector<float>{0.7f * amax / (6.0f * 448.0f)});
        float *gs5, *gs6;
        void *a5, *a6;
        ck(cudaMalloc(&gs5, T * 4), "malloc gs5");
        ck(cudaMalloc(&gs6, T * 4), "malloc gs6");
        ck(cudaMalloc(&a5, fd::act_bytes(T, R)), "malloc a5");
        ck(cudaMalloc(&a6, fd::act_bytes(T, R)), "malloc a6");
        ck(cudaMemset(a6, 0xff, fd::act_bytes(T, R)), "memset a6");
        fd::quantize_static(yf, T, R, R, in_scale, a5, gs5, nullptr);
        fd::swiglu_quantize_static(dwg, dwu, dsc, dsc + 1, R, K, act, gs, T, in_scale, a6, gs6, nullptr);
        ck(cudaDeviceSynchronize(), "sync swiglu_quantize_static");
        q_same = host_copy((const uint8_t*) a5, fd::act_bytes(T, R)) == host_copy((const uint8_t*) a6, fd::act_bytes(T, R)) &&
                 host_copy(gs5, T) == host_copy(gs6, T);
        fd::product_bf16(dwg, dsc, R, K, act, gs, T, yh, R, nullptr);
        const auto bf = host_copy(yh, (size_t) T * R);
        fd::product_add_bf16(dwg, dsc, R, K, act, gs, T, yh, R, nullptr);
        const auto bf_add = host_copy(yh, (size_t) T * R);
        // Cross the short tile boundary. Compare against the long call's prefix, including
        // the packed scale padding that a short SwiGLU must overwrite.
        for (int n : {1, 31, 32, 33, 64, 127, 128, 129}) {
            fd::quantize(dx, n, K, K, act, gs, nullptr);
            const size_t count = (size_t) n * R;
            fd::product_bf16(dwg, dsc, R, K, act, gs, n, yh, R, nullptr);
            const auto short_bf = host_copy(yh, count);
            fd::product_add_bf16(dwg, dsc, R, K, act, gs, n, yh, R, nullptr);
            const auto short_add = host_copy(yh, count);
            ck(cudaMemcpy(dres, res.data(), count * sizeof(float), cudaMemcpyHostToDevice), "short residual");
            fd::product(dwg, dsc, R, K, act, gs, n, dres, R, true, nullptr);
            fd::product(dwg, dsc, R, K, act, gs, n, y2, R, false, nullptr);
            fd::swiglu_f32(dwg, dwu, dsc, dsc + 1, R, K, act, gs, n, y, R, nullptr);
            fd::swiglu(dwg, dwu, dsc, dsc + 1, R, K, act, gs, n, yh, R, nullptr);
            const size_t bytes = fd::act_bytes(n, R);
            ck(cudaMemset(a6, 0xff, bytes), "short scale sentinel");
            fd::quantize_static(yf, n, R, R, in_scale, a5, gs5, nullptr);
            fd::swiglu_quantize_static(dwg, dwu, dsc, dsc + 1, R, K, act, gs, n, in_scale, a6, gs6, nullptr);
            ck(cudaDeviceSynchronize(), "sync short tile");
            if (std::memcmp(short_bf.data(), bf.data(), count * sizeof(uint16_t)) != 0 ||
                std::memcmp(short_add.data(), bf_add.data(), count * sizeof(uint16_t)) != 0 ||
                std::memcmp(host_copy(dres, count).data(), hres.data(), count * sizeof(float)) != 0 ||
                std::memcmp(host_copy(y, count).data(), hf.data(), count * sizeof(float)) != 0 ||
                std::memcmp(host_copy(y2, count).data(), hy.data(), count * sizeof(float)) != 0 ||
                std::memcmp(host_copy(yh, count).data(), hh.data(), count * sizeof(uint16_t)) != 0 ||
                host_copy((const uint8_t*) a5, bytes) != host_copy((const uint8_t*) a6, bytes) ||
                host_copy(gs5, n) != host_copy(gs6, n)) {
                std::printf("fp4 dense short tile: DIFFER at %d tokens\n", n);
                return 1;
            }
        }
        std::printf("fp4 dense swiglu_quantize_static: %s\n", q_same ? "bitwise quantize_static's of swiglu_f32" : "DIFFER");
    }
    // Exercise every number of live 16-token fragments in a warp. Moving a row into a
    // different fragment or warp must preserve both its plain and its gated product.
    for (int n : {1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 255, 256, 257}) {
        const int start = 513 - n;
        fd::quantize(dx + start * K, n, K, K, act, gs, nullptr);
        fd::product(dwg, dsc, R, K, act, gs, n, y2, R, false, nullptr);
        fd::swiglu(dwg, dwu, dsc, dsc + 1, R, K, act, gs, n, yh, R, nullptr);
        const auto plain = host_copy(y2, (size_t) n * R);
        const auto gate = host_copy(yh, (size_t) n * R);
        if (std::memcmp(hy.data() + start * R, plain.data(), plain.size() * sizeof(float)) ||
            std::memcmp(full_gate.data() + start * R, gate.data(), gate.size() * sizeof(uint16_t))) {
            std::printf("fp4 dense: row differs after moving %d tokens to a new tile\n", n);
            return 1;
        }
    }
    const bool same = std::memcmp(hy.data(), hy2.data(), (size_t) T2 * R * 4) == 0;
    const bool same1 = std::memcmp(hy.data(), hy1.data(), (size_t) R * 4) == 0;
    const bool cuda_ok = cudaGetLastError() == cudaSuccess;
    const bool ok = !launch_err && cuda_ok && all_finite && worst_plain < 1e-5 && worst_add < 1e-5 && worst_sw < 1.0 && worst_q < 1.0 && same && same1 && norm_same && amax_same && f32_same && q_same;
    std::printf("fp4 dense tma [%lld x %lld] x %lld tokens: plain max err %.3g, add %.3g, swiglu %.3g (x sum|wx|), quantizer %.3g; "
                "rows bitwise at 1, 1000, 1100 tokens: %s%s\n",
                (long long) R, (long long) K, (long long) T, worst_plain, worst_add, worst_sw, worst_q,
                same && same1 ? "yes" : "NO", ok ? "" : "  FAIL");
    return ok ? 0 : 1;
}

namespace {

uint64_t xs = 88172645463325252ull;
uint8_t rnd() {
    xs ^= xs << 13; xs ^= xs >> 7; xs ^= xs << 17;
    return (uint8_t) (xs >> 24);
}

template <class F> float time_ms(F&& f, int iters = 20, void* flush = nullptr, size_t flush_bytes = 0) {
    for (int i = 0; i < 3; ++i) f();
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaDeviceSynchronize();
    float ms = 0.0f;
    if (!flush || flush_bytes == 0) {
        cudaEventRecord(a);
        for (int i = 0; i < iters; ++i) f();
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        cudaEventElapsedTime(&ms, a, b);
    } else {
        for (int i = 0; i < iters; ++i) {
            cudaMemset(flush, i & 255, flush_bytes);
            cudaEventRecord(a);
            f();
            cudaEventRecord(b);
            cudaEventSynchronize(b);
            float rep = 0.0f;
            cudaEventElapsedTime(&rep, a, b);
            ms += rep;
        }
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms / iters;
}

std::vector<uint8_t> bench_planes(int64_t rows, int64_t K) {
    std::vector<uint8_t> w(np::bytes(rows, K));
    const size_t so = np::scale_offset(rows, K);
    for (size_t i = 0; i < so; ++i) w[i] = rnd();
    for (size_t i = so; i < w.size(); ++i) w[i] = (uint8_t) (0x30 + (rnd() & 15));
    return w;
}

int bench(bool cold) {
    void* flush = nullptr;
    const size_t flush_bytes = cold ? (160ull << 20) : 0;
    if (flush_bytes) cudaMalloc(&flush, flush_bytes);
    auto tms = [&](auto&& f) { return time_ms(f, 20, flush, flush_bytes); };
    const int64_t gate_rows = 17408, down_rows = 5120, K1 = 5120, K2 = 17408;
    const auto bg = bench_planes(gate_rows, K1), bu = bench_planes(gate_rows, K1), bd = bench_planes(down_rows, K2);
    uint8_t *wg = dev_copy(bg), *wu = dev_copy(bu), *wd = dev_copy(bd);
    uint8_t *cg, *cu, *cd;   // the same matrices as ggml blocks for the cp.async path
    cudaMalloc(&cg, bg.size());
    cudaMalloc(&cu, bg.size());
    cudaMalloc(&cd, bd.size());
    np::to_blocks(wg, gate_rows, K1, cg, nullptr);
    np::to_blocks(wu, gate_rows, K1, cu, nullptr);
    np::to_blocks(wd, down_rows, K2, cd, nullptr);
    const float sc[4] = {0.7f, 1.3f, 1.0f, 0.0f};
    float* dsc = dev_copy(std::vector<float>(sc, sc + 4));
    std::mt19937 rng(3);
    std::normal_distribution<float> nd;
    int rc = 0;
    for (const int64_t T : {32, 64, 128, 256, 2048, 4096}) {
        std::vector<float> x1((size_t) T * K1), x2((size_t) T * K2);
        for (auto& v : x1) v = nd(rng);
        for (auto& v : x2) v = nd(rng);
        float *dx1 = dev_copy(x1), *dx2 = dev_copy(x2), *gs, *out, *out2;
        void *act1, *act2, *a4a, *a4b;
        int32_t *bounds, *toff;
        cudaMalloc(&act1, fd::act_bytes(T, K1));
        cudaMalloc(&act2, fd::act_bytes(T, K2));
        cudaMalloc(&a4a, fp4::a4_bytes(T, K1, 1));
        cudaMalloc(&a4b, fp4::a4_bytes(T, K2, 1));
        cudaMalloc(&gs, fp4::scale_count(T, 1) * 4);
        cudaMalloc(&out, (size_t) T * gate_rows * 4);
        cudaMalloc(&out2, (size_t) T * gate_rows * 4);
        cudaMalloc(&bounds, 8);
        cudaMalloc(&toff, 4 * (fp4::kMaxExperts + 1));
        const int32_t b[2] = {0, (int32_t) T};
        cudaMemcpy(bounds, b, 8, cudaMemcpyHostToDevice);
        fp4::plan(bounds, 1, toff, nullptr);

        const double flop_gu = 2.0 * T * (2 * gate_rows) * K1, flop_d = 2.0 * T * down_rows * K2;
        // the expert path's plain products (gate and up as two of them)
        auto old_product = [&](const uint8_t* w, const uint8_t* up, int64_t rows, int64_t K, void* a4, float* dst) {
            for (const uint8_t* m : {w, up}) {
                if (!m) continue;
                fp4::Product p;
                p.blob[0] = m;
                p.w_rows = rows;
                p.w_cols = K;
                p.n = 1;
                p.a4 = a4;
                p.gs = gs;
                p.bounds = bounds;
                p.tile_off = toff;
                p.dst = dst;
                p.ld_dst = rows;
                p.max_rows = T;
                fp4::run(p, nullptr);
            }
        };
        const float q1 = tms([&] { fd::quantize(dx1, T, K1, K1, act1, gs, nullptr); });
        const float q2 = tms([&] { fd::quantize(dx2, T, K2, K2, act2, gs, nullptr); });
        std::vector<float> wb((size_t) K1, 1.0f);
        float *dwp = dev_copy(wb), *dwn = dev_copy(wb), *dfx = dev_copy(std::vector<float>(4, 0.004f));
        float *dx1_mut = dev_copy(x1), *dy1 = dev_copy(x1);
        const float fq_st = tms([&] { fd::add_norm_rms_quantize_static(dx1_mut, dy1, dwp, 1e-6f, dwn, 1e-6f, T, K1, dfx, act1, gs, nullptr); });
        const float fq_dy = tms([&] { fd::add_norm_rms_quantize(dx1_mut, dy1, dwp, 1e-6f, dwn, 1e-6f, T, K1, act1, gs, nullptr); });
        const float an_only = tms([&] { fd::add_norm_rms_quantize(dx1_mut, dy1, dwp, 1e-6f, nullptr, 1e-6f, T, K1, nullptr, nullptr, nullptr); });
        const float rq_st = tms([&] { fd::rms_norm_quantize_static(dx1, dwn, 1e-6f, T, K1, dfx, act1, gs, nullptr); });
        const float rq_dy = tms([&] { fd::rms_norm_quantize(dx1, dwn, 1e-6f, T, K1, act1, gs, nullptr, nullptr); });
        cudaFree(dwp); cudaFree(dwn); cudaFree(dfx); cudaFree(dx1_mut); cudaFree(dy1);
        fd::quantize(dx1, T, K1, K1, act1, gs, nullptr);
        const float n_gu = tms([&] { fd::swiglu(wg, wu, dsc, dsc + 1, gate_rows, K1, act1, gs, T, (uint16_t*) out, gate_rows, nullptr); });
        fd::quantize(dx2, T, K2, K2, act2, gs, nullptr);
        const float n_d = tms([&] { fd::product(wd, dsc + 2, down_rows, K2, act2, gs, T, out2, down_rows, false, nullptr); });
        const float n_da = tms([&] { fd::product(wd, dsc + 2, down_rows, K2, act2, gs, T, out2, down_rows, true, nullptr); });
        fp4::quantize(dx1, nullptr, bounds, toff, 1, a4a, gs, K1, K1, T, nullptr);
        const float o_gu = tms([&] { old_product(cg, cu, gate_rows, K1, a4a, out); });
        fp4::quantize(dx2, nullptr, bounds, toff, 1, a4b, gs, K2, K2, T, nullptr);
        const float o_d = tms([&] { old_product(cd, nullptr, down_rows, K2, a4b, out2); });
        const float oq1 = tms([&] { fp4::quantize(dx1, nullptr, bounds, toff, 1, a4a, gs, K1, K1, T, nullptr); });
        const float oq2 = tms([&] { fp4::quantize(dx2, nullptr, bounds, toff, 1, a4b, gs, K2, K2, T, nullptr); });
        const auto tf = [](double flop, float ms) { return flop / (ms * 1e-3) / 1e12; };
        const char* mode = cold ? "cold" : "hot";
        std::printf("T=%lld (%s) gate+up swiglu [34816 x 5120]: tma %.3f ms (%.0f TFLOP/s)  cp.async %.3f ms (%.0f)\n", (long long) T, mode, n_gu,
                    tf(flop_gu, n_gu), o_gu, tf(flop_gu, o_gu));
        std::printf("T=%lld (%s) down [5120 x 17408]:           tma %.3f ms (%.0f TFLOP/s)  add %.3f ms (%.0f)  cp.async %.3f ms (%.0f)\n",
                    (long long) T, mode, n_d, tf(flop_d, n_d), n_da, tf(flop_d, n_da), o_d, tf(flop_d, o_d));
        const auto gbs = [](double bytes, float ms) { return bytes / (ms * 1e-3) / 1e9; };
        const double b_q1 = (double) T * K1 * 4.0 + (double) fd::act_bytes(T, K1) + (double) T * 4.0;
        const double b_q2 = (double) T * K2 * 4.0 + (double) fd::act_bytes(T, K2) + (double) T * 4.0;
        const double b_fq = (double) T * K1 * 12.0 + (double) fd::act_bytes(T, K1) + (double) T * 4.0;
        std::printf("T=%lld (%s) quantize K=5120: %.1f us (%.0f GB/s, cp.async %.1f us)  K=17408: %.1f us (%.0f GB/s, cp.async %.1f us)\n",
                    (long long) T, mode, q1 * 1e3f, gbs(b_q1, q1), oq1 * 1e3f, q2 * 1e3f, gbs(b_q2, q2), oq2 * 1e3f);
        std::printf("T=%lld (%s) add_norm_rms_quantize K=5120: static %.1f us (%.0f GB/s vs add_norm(null)+rq %.1f us)  dynamic %.1f us (%.0f GB/s vs add_norm(null)+rq %.1f us)\n",
                    (long long) T, mode, fq_st * 1e3f, gbs(b_fq, fq_st), (an_only + rq_st) * 1e3f,
                    fq_dy * 1e3f, gbs(b_fq, fq_dy), (an_only + rq_dy) * 1e3f);
        if (cudaGetLastError() != cudaSuccess) rc = 1;
        for (void* p : {(void*) dx1, (void*) dx2, act1, act2, a4a, a4b, (void*) gs, (void*) out, (void*) out2, (void*) bounds, (void*) toff})
            cudaFree(p);
    }
    // Width sweep across shared fp4_dense::quantize caller shapes (2048..12288 single-pass range + 512/16384 fallback)
    for (const int64_t K : {int64_t{512}, int64_t{2048}, int64_t{3072}, int64_t{4096}, int64_t{5120}, int64_t{8192}, int64_t{12288}, int64_t{16384}}) {
        constexpr int64_t T = 2048;
        std::vector<float> xw((size_t) T * K, 0.5f);
        float* dxw = dev_copy(xw);
        float* gsw = nullptr;
        void* actw = nullptr;
        cudaMalloc(&actw, fd::act_bytes(T, K));
        cudaMalloc(&gsw, (size_t) T * 4);
        const float qw = tms([&] { fd::quantize(dxw, T, K, K, actw, gsw, nullptr); });
        const double bw = (double) T * K * 4.0 + (double) fd::act_bytes(T, K) + (double) T * 4.0;
        std::printf("T=2048 (%s) quantize K=%-5lld: %6.1f us (%5.0f GB/s)\n", cold ? "cold" : "hot", (long long) K, qw * 1e3f,
                    bw / (qw * 1e-3) / 1e9);
        cudaFree(dxw); cudaFree(actw); cudaFree(gsw);
    }
    if (flush) cudaFree(flush);
    return rc;
}

// Muse Glimmer 1.5 prompt-chunk shapes (52 layers, 6656 wide, 32 heads, ff 19968), one 4096-token chunk:
// the attention projections and the MLP as prompt.cpp's nvfp4 path runs them.
int bench_museglimmer() {
    constexpr int64_t T = 4096, E = 6656, F = 19968, QD = 4096, QG = 8704;
    std::mt19937 rng(3);
    std::normal_distribution<float> nd;
    const auto tms = [&](auto&& f) { return time_ms(f, 20); };
    const auto tf = [](double flop, float ms) { return flop / (ms * 1e-3) / 1e12; };
    const float* sc = dev_copy(std::vector<float>{0.7f, 1.3f, 1.0f, 0.004f});
    const float* norm_w = dev_copy(std::vector<float>((size_t) E, 1.0f));
    std::vector<float> xh((size_t) T * E), yh((size_t) T * E), oh((size_t) T * QD);
    for (auto& v : xh) v = nd(rng);
    for (auto& v : yh) v = nd(rng);
    for (auto& v : oh) v = nd(rng);
    float *dx = dev_copy(xh), *dy = dev_copy(yh), *doh = dev_copy(oh);
    uint8_t *wq = dev_copy(bench_planes(QG, E)), *wo = dev_copy(bench_planes(E, QD));
    uint8_t *wg = dev_copy(bench_planes(F, E)), *wu = dev_copy(bench_planes(F, E)), *wd = dev_copy(bench_planes(E, F));
    void *act = dev_copy(std::vector<uint8_t>(fd::act_bytes(T, E), 0x55));
    void *act_o = dev_copy(std::vector<uint8_t>(fd::act_bytes(T, QD), 0x55));
    void *a4d = dev_copy(std::vector<uint8_t>(fd::act_bytes(T, F), 0x55));
    float *gs = dev_copy(std::vector<float>((size_t) T, 1.0f));
    float *gs_o = dev_copy(std::vector<float>((size_t) T, 1.0f));
    float *gsd = dev_copy(std::vector<float>((size_t) T, 1.0f));
    float *dst = dev_copy(std::vector<float>((size_t) T * QG, 0.0f));
    float *dst_o = dev_copy(std::vector<float>((size_t) T * E, 0.0f));
    const float q_attn = tms([&] { fd::rms_norm_quantize(dx, norm_w, 1e-5f, T, E, act, gs, nullptr, nullptr); });
    const float q_attn_st = tms([&] { fd::rms_norm_quantize_static(dx, norm_w, 1e-5f, T, E, sc + 3, act, gs, nullptr); });
    const float p_qgkv = tms([&] { fd::product(wq, sc, QG, E, act, gs, T, dst, QG, false, nullptr); });
    const float q_o = tms([&] { fd::quantize(doh, T, QD, QD, act_o, gs_o, nullptr); });
    const float p_o = tms([&] { fd::product(wo, sc + 1, E, QD, act_o, gs_o, T, dst_o, E, false, nullptr); });
    const float q_mlp = tms([&] { fd::add_norm_rms_quantize_static(dx, dy, norm_w, 1e-8f, norm_w, 1e-5f, T, E, sc + 3, act, gs, nullptr); });
    const float p_gu = tms([&] { fd::swiglu_quantize_static(wg, wu, sc, sc + 1, F, E, act, gs, T, sc + 3, a4d, gsd, nullptr); });
    const float p_down = tms([&] { fd::product(wd, sc + 2, E, F, a4d, gsd, T, dst_o, E, false, nullptr); });
    const double f_qgkv = 2.0 * T * QG * E, f_o = 2.0 * T * E * QD, f_gu = 2.0 * T * 2 * F * E, f_down = 2.0 * T * E * F;
    std::printf("museglimmer T=%lld attn quantize (dynamic): %.1f us (static: %.1f us)\n", (long long) T, q_attn * 1e3f, q_attn_st * 1e3f);
    std::printf("museglimmer T=%lld qgkv [%lld x %lld]: %.3f ms (%.0f TFLOP/s)\n", (long long) T, (long long) QG, (long long) E, p_qgkv,
                tf(f_qgkv, p_qgkv));
    std::printf("museglimmer T=%lld o quantize: %.1f us  o [%lld x %lld]: %.3f ms (%.0f TFLOP/s)\n", (long long) T, q_o * 1e3f,
                (long long) E, (long long) QD, p_o, tf(f_o, p_o));
    std::printf("museglimmer T=%lld mlp quantize: %.1f us\n", (long long) T, q_mlp * 1e3f);
    std::printf("museglimmer T=%lld gate+up swiglu [%lld x %lld]: %.3f ms (%.0f TFLOP/s)\n", (long long) T, (long long) F,
                (long long) E, p_gu, tf(f_gu, p_gu));
    std::printf("museglimmer T=%lld down [%lld x %lld]: %.3f ms (%.0f TFLOP/s)\n", (long long) T, (long long) E, (long long) F,
                p_down, tf(f_down, p_down));
    const float layer_ms = q_attn + p_qgkv + q_o + p_o + q_mlp + p_gu + p_down;
    std::printf("museglimmer layer total: %.3f ms -> %.0f tok/s of GEMMs alone\n", layer_ms, T / (layer_ms * 52.0 / 1000.0));
    if (cudaGetLastError() != cudaSuccess) return 1;
    return 0;
}

}  // namespace
