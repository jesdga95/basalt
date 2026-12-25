// tests/kernels/bf16_chunk_test.cpp - the prompt chunk's BF16 entry points (the BF16 residual stream and activations)
// give, bitwise, what the FP32 kernels give on the same values widened, rounded once to BF16 where the output is BF16:
// fp8 rms_norm_quantize and the StoreBf16 / AddBf16 epilogues, fp4_dense rms_norm_quantize, product_bf16 and
// product_add_bf16, gdn_gating_proj, attn_qk_prepare_bf16, attn_gate_e4m3 and attn_gate_bf16.  A BF16 output's row amax
// is the largest |value| as stored.  gdn_recurrence_bf16 (E4M3 and BF16 out) rounds its conv output to BF16, so it is
// checked close to the FP32 path, its history bitwise.
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/fp8_gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;
namespace fp8 = basalt::prefill::fp8;
namespace fd = basalt::prefill::fp4_dense;

namespace {
std::mt19937 rng(5);
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "bf16_chunk_test: CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
template <class T> T* dev(const std::vector<T>& v) {
    T* d = nullptr;
    ck(cudaMalloc(&d, v.size() * sizeof(T)), "cudaMalloc");
    ck(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    return d;
}
template <class T> T* dev_n(size_t n) {
    T* d = nullptr;
    ck(cudaMalloc(&d, n * sizeof(T)), "cudaMalloc");
    ck(cudaMemset(d, 0, n * sizeof(T)), "cudaMemset");
    return d;
}
std::vector<uint8_t> host(const void* d, size_t n) {
    ck(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    std::vector<uint8_t> h(n);
    ck(cudaMemcpy(h.data(), d, n, cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
    return h;
}
uint16_t to_bf(float f) {   // round to nearest even
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fff + ((u >> 16) & 1);
    return (uint16_t) (u >> 16);
}
float from_bf(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
// n random BF16 values (sd) and the same values as FP32
void pair(size_t n, float sd, std::vector<uint16_t>& b, std::vector<float>& f, float mean = 0.0f) {
    std::normal_distribution<float> nd(mean, sd);
    b.resize(n);
    f.resize(n);
    for (size_t i = 0; i < n; ++i) {
        b[i] = to_bf(nd(rng));
        f[i] = from_bf(b[i]);
    }
}
// FP32 rows rounded to BF16 on the host (the reference for a BF16 output)
std::vector<uint8_t> round_rows(const std::vector<uint8_t>& f32) {
    std::vector<uint8_t> out(f32.size() / 2);
    for (size_t i = 0; i < f32.size() / 4; ++i) {
        float v;
        std::memcpy(&v, &f32[4 * i], 4);
        const uint16_t b = to_bf(v);
        std::memcpy(&out[2 * i], &b, 2);
    }
    return out;
}
// each row's largest |value| of BF16 rows (rows x cols), as FP32 bytes
std::vector<uint8_t> row_amax(const std::vector<uint8_t>& b16, int64_t rows, int64_t cols) {
    std::vector<uint8_t> out((size_t) rows * 4);
    for (int64_t r = 0; r < rows; ++r) {
        float m = 0.0f;
        for (int64_t c = 0; c < cols; ++c) {
            uint16_t b;
            std::memcpy(&b, &b16[2 * (size_t) (r * cols + c)], 2);
            m = std::max(m, std::fabs(from_bf(b)));
        }
        std::memcpy(&out[4 * (size_t) r], &m, 4);
    }
    return out;
}
bool all_finite_f32(const std::vector<uint8_t>& b) {
    for (size_t i = 0; i + 4 <= b.size(); i += 4) {
        float v;
        std::memcpy(&v, &b[i], 4);
        if (!std::isfinite(v)) return false;
    }
    return true;
}
bool all_finite_bf16(const std::vector<uint8_t>& b) {
    for (size_t i = 0; i + 2 <= b.size(); i += 2) {
        uint16_t u;
        std::memcpy(&u, &b[i], 2);
        if (!std::isfinite(from_bf(u))) return false;
    }
    return true;
}
// FP32 arrays within tol of each other, relative to the larger one's largest |value|
bool close(const char* what, const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, float tol) {
    float m = 0.0f, d = 0.0f;
    for (size_t i = 0; i + 4 <= a.size() && i + 4 <= b.size(); i += 4) {
        float x, y;
        std::memcpy(&x, &a[i], 4);
        std::memcpy(&y, &b[i], 4);
        m = std::max({m, std::fabs(x), std::fabs(y)});
        d = std::max(d, std::fabs(x - y));
    }
    const bool ok = a.size() == b.size() && d <= tol * m;
    std::printf("%s: %s (max diff %.3g of %.3g)\n", what, ok ? "close" : "DIFFER", d, m);
    return ok;
}
bool report(const char* what, bool same) {
    std::printf("%s: %s\n", what, same ? "bitwise" : "DIFFER");
    return same;
}
// One GDN chunk (or, with `first` > 0, two consecutive ones) of 16 key heads and the first `hv` of 32 value heads.
struct GdnChunk {
    static constexpr int64_t S = 128, HV = 32, C = 2 * 16 * S + HV * S, VD = HV * S;
    int64_t T;
    std::vector<uint16_t> qkv, z;
    std::vector<float> qkv_f, z_f, conv, hist, state, gate, beta, gamma;
    struct Out {
        std::vector<uint8_t> state, hist, rows;
        bool operator==(const Out&) const = default;
    };

    explicit GdnChunk(int64_t tokens) : T(tokens), conv((size_t) C * 4), hist((size_t) C * 3), state((size_t) S * VD), gate((size_t) T * HV),
                                        beta((size_t) T * HV), gamma((size_t) S) {
        pair((size_t) T * C, 0.5f, qkv, qkv_f);
        pair((size_t) T * VD, 1.0f, z, z_f);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        for (auto& v : conv) v = 0.3f * nd(rng);
        for (auto& v : hist) v = 0.3f * nd(rng);
        for (auto& v : state) v = 0.05f * nd(rng);
        for (auto& v : gamma) v = 1.0f + 0.1f * nd(rng);
        for (size_t i = 0; i < gate.size(); ++i) { gate[i] = -0.5f * u(rng); beta[i] = u(rng); }
    }
    /// The first `keep` of every `wide` elements.
    template <class V> static std::vector<V> cut(const std::vector<V>& v, int64_t wide, int64_t keep) {
        std::vector<V> r;
        for (size_t i = 0; i < v.size(); i += (size_t) wide) r.insert(r.end(), v.begin() + (ptrdiff_t) i, v.begin() + (ptrdiff_t) i + keep);
        return r;
    }
    Out run(int hv, bool bf16, int64_t first = 0) const {
        const int64_t c = 2 * 16 * S + hv * S, vd = hv * S;
        std::vector<void*> held;
        auto up = [&](const auto& v) { auto* d = dev(v); held.push_back(d); return d; };
        auto* st = up(cut(state, VD, vd));
        auto* hi = up(cut(hist, C * 3, c * 3));
        auto* cw = up(cut(conv, C * 4, c * 4));
        auto *ga = up(cut(gate, HV, hv)), *be = up(cut(beta, HV, hv)), *gm = up(gamma);
        auto *q = up(cut(qkv, C, c)), *zb = up(cut(z, VD, vd));
        auto *qf = up(cut(qkv_f, C, c)), *zf = up(cut(z_f, VD, vd));
        auto* y = up(std::vector<float>((size_t) (T * vd)));
        auto* rows_f = up(std::vector<float>((size_t) (T * vd)));
        auto* rows_b = up(std::vector<uint16_t>((size_t) (T * vd)));
        auto* work = up(std::vector<uint8_t>(k::gdn_work_bytes(T, hv, 16)));
        for (int64_t t = 0, n = first > 0 ? first : T; t < T; t += n, n = T - t) {
            if (bf16)
                k::gdn_recurrence_bf16(st, hi, q + t * c, cw, ga + t * hv, be + t * hv, zb + t * vd, gm, 1e-6f, work, y, n, nullptr,
                                       k::GdnGate::Silu, nullptr, nullptr, rows_b + t * vd, nullptr, hv, 16);
            else
                k::gdn_recurrence(st, hi, qf + t * c, cw, ga + t * hv, be + t * hv, zf + t * vd, gm, 1e-6f, work, y, nullptr, n, nullptr,
                                  k::GdnGate::Silu, rows_f + t * vd, nullptr, nullptr, hv, 16);
        }
        Out o{host(st, (size_t) (S * vd) * 4), host(hi, (size_t) c * 12),
              bf16 ? host(rows_b, (size_t) (T * vd) * 2) : host(rows_f, (size_t) (T * vd) * 4)};
        for (void* p : held) cudaFree(p);
        return o;
    }
};
// 16 value heads on 16 key heads: each value head runs alone, so the chunk is the first half of the 32-head one's
bool gdn_16_value_heads() {
    constexpr int64_t S = GdnChunk::S, VD = GdnChunk::VD;
    bool ok = true;
    for (const int64_t T : {1, 15, 16, 17, 33, 300, 4096}) {
        const GdnChunk g(T);
        for (const bool bf16 : {false, true}) {
            const GdnChunk::Out wide = g.run(32, bf16), narrow = g.run(16, bf16);
            const int64_t elem = bf16 ? 2 : 4;
            const bool finite = all_finite_f32(narrow.state) && (bf16 ? all_finite_bf16(narrow.rows) : all_finite_f32(narrow.rows));
            char name[96];
            std::snprintf(name, sizeof name, "GDN of 16 value heads, %s, T=%lld: the first half of 32", bf16 ? "BF16" : "FP32", (long long) T);
            ok &= report(name, finite && narrow.state == GdnChunk::cut(wide.state, VD * 4, 16 * S * 4) &&
                                   narrow.hist == GdnChunk::cut(wide.hist, (int64_t) wide.hist.size(), (int64_t) narrow.hist.size()) &&
                                   narrow.rows == GdnChunk::cut(wide.rows, VD * elem, 16 * S * elem));
            if (T == 300) ok &= report("GDN of 16 value heads: 160 + 140 tokens as one chunk", g.run(16, bf16, 160) == narrow);
        }
    }
    return ok;
}
void bench_gdn() {
    const int64_t S = GdnChunk::S, T = 4096;
    for (const int hv : {16, 32}) {
        const int64_t c = 2 * 16 * S + hv * S, vd = hv * S;
        auto *q = dev_n<uint16_t>((size_t) (T * c)), *z = dev_n<uint16_t>((size_t) (T * vd)), *rows = dev_n<uint16_t>((size_t) (T * vd));
        auto *st = dev_n<float>((size_t) (S * vd)), *hi = dev_n<float>((size_t) c * 3), *cw = dev_n<float>((size_t) c * 4);
        auto *ga = dev_n<float>((size_t) (T * hv)), *be = dev_n<float>((size_t) (T * hv)), *gm = dev_n<float>((size_t) S);
        auto* y = dev_n<float>((size_t) (T * vd));
        auto* work = dev_n<uint8_t>(k::gdn_work_bytes(T, hv, 16));
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "event");
        ck(cudaEventCreate(&e1), "event");
        std::vector<float> ms;
        for (int i = 0; i < 60; ++i) {
            ck(cudaEventRecord(e0), "event");
            k::gdn_recurrence_bf16(st, hi, q, cw, ga, be, z, gm, 1e-6f, work, y, T, nullptr, k::GdnGate::Silu, nullptr, nullptr, rows, nullptr, hv, 16);
            ck(cudaEventRecord(e1), "event");
            ck(cudaEventSynchronize(e1), "event");
            float t = 0.0f;
            ck(cudaEventElapsedTime(&t, e0, e1), "event");
            if (i >= 10) ms.push_back(t);
        }
        std::sort(ms.begin(), ms.end());
        const double us = 1e3 * ms[ms.size() / 2], bytes = (double) T * (2 * c + 2 * vd + 2 * vd) + 2.0 * S * vd * 4;
        std::printf("gdn_recurrence_bf16 HV=%d T=%lld: %.1f us, %.1f effective GB/s\n", hv, (long long) T, us, bytes / us * 1e-3);
        for (void* p : std::initializer_list<void*>{q, z, rows, st, hi, cw, ga, be, gm, y, work}) cudaFree(p);
    }
}
}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;
    bool ok = true;
    // the head counts with kernels; any other pair is refused, never run as another geometry
    const struct { int k_heads, v_heads; bool supported; } pairs[] = {{16, 48, true}, {16, 32, true}, {16, 16, true},
                                                                      {8, 16, true}, {8, 32, false}, {8, 48, false}, {16, 24, false}};
    for (const auto& c : pairs) {
        const bool right = k::gdn_prompt_supported(128, c.k_heads, c.v_heads, 4) == c.supported;
        std::printf("gdn_prompt_supported of %d key and %d value heads: %s\n", c.k_heads, c.v_heads, right ? "ok" : "WRONG");
        ok &= right;
    }
    const bool grows = k::gdn_work_bytes(300, 16, 16) > k::gdn_work_bytes(300, 16, 8);
    std::printf("gdn_work_bytes with twice the key heads: %s\n", grows ? "larger" : "WRONG");
    ok &= grows;
    const int64_t T = 300, H = 5120;
    std::vector<uint16_t> xb;
    std::vector<float> xf;
    pair((size_t) T * H, 1.0f, xb, xf);
    uint16_t* dxb = dev(xb);
    float* dxf = dev(xf);
    std::vector<uint16_t> nwb;
    std::vector<float> nw;
    pair(H, 0.1f, nwb, nw, 1.0f);
    float* dnw = dev(nw);

    {   // FP8: norm + quantize, then the segmented product's Store and Add epilogues
        void *a1 = dev_n<uint8_t>(fp8::act_bytes(T, H)), *a2 = dev_n<uint8_t>(fp8::act_bytes(T, H));
        float* xn1 = dev_n<float>((size_t) T * H);
        uint16_t* xn2 = dev_n<uint16_t>((size_t) T * H);
        fp8::rms_norm_quantize(dxf, dnw, 1e-6f, T, H, a1, xn1, nullptr);
        fp8::rms_norm_quantize(dxb, dnw, 1e-6f, T, H, a2, xn2, nullptr);
        ok &= report("fp8 rms_norm_quantize of BF16 rows (codes, scales)",
                     host(a1, fp8::act_bytes(T, H)) == host(a2, fp8::act_bytes(T, H)));
        const auto xn1h = host(xn1, (size_t) T * H * 4), xn2h = host(xn2, (size_t) T * H * 2);
        ok &= report("fp8 rms_norm_quantize BF16 normed rows",
                     all_finite_f32(xn1h) && all_finite_bf16(xn2h) && round_rows(xn1h) == xn2h);
        const int64_t R = 512;
        std::vector<uint8_t> w((size_t) R * H);
        for (auto& c : w) { c = (uint8_t) rng(); if ((c & 0x7f) == 0x7f) c = 0x31; }
        uint8_t* dw = dev(w);
        const float sc = 0.02f;
        float* dsc = dev(std::vector<float>{sc});
        float* y1 = dev_n<float>((size_t) T * R);
        uint16_t* y2 = dev_n<uint16_t>((size_t) T * R);
        fp8::gemm(dw, R, H, dsc, a1, T, y1, R, fp8::Epilogue::Store, nullptr);
        fp8::gemm(dw, R, H, dsc, a1, T, y2, R, fp8::Epilogue::StoreBf16, nullptr);
        const auto y1h = host(y1, (size_t) T * R * 4), y2h = host(y2, (size_t) T * R * 2);
        ok &= report("fp8 StoreBf16", all_finite_f32(y1h) && all_finite_bf16(y2h) && round_rows(y1h) == y2h);
        std::vector<uint16_t> rb;
        std::vector<float> rf;
        pair((size_t) T * R, 1.0f, rb, rf);
        float* r1 = dev(rf);
        uint16_t* r2 = dev(rb);
        fp8::gemm(dw, R, H, dsc, a1, T, r1, R, fp8::Epilogue::Add, nullptr);
        fp8::gemm(dw, R, H, dsc, a1, T, r2, R, fp8::Epilogue::AddBf16, nullptr);
        const auto r1h = host(r1, (size_t) T * R * 4), r2h = host(r2, (size_t) T * R * 2);
        ok &= report("fp8 AddBf16", all_finite_f32(r1h) && all_finite_bf16(r2h) && round_rows(r1h) == r2h);
    }
    {   // FP4: norm + quantize, then the down product's Add into a BF16 residual
        void *a1 = dev_n<uint8_t>(fd::act_bytes(T, H)), *a2 = dev_n<uint8_t>(fd::act_bytes(T, H));
        float *g1 = dev_n<float>(T), *g2 = dev_n<float>(T);
        float* xn1 = dev_n<float>((size_t) T * H);
        uint16_t* xn2 = dev_n<uint16_t>((size_t) T * H);
        fd::rms_norm_quantize(dxf, dnw, 1e-6f, T, H, a1, g1, xn1, nullptr);
        fd::rms_norm_quantize(dxb, dnw, 1e-6f, T, H, a2, g2, xn2, nullptr);
        const auto g1h = host(g1, T * 4);
        ok &= report("fp4 rms_norm_quantize of BF16 rows",
                     all_finite_f32(g1h) && host(a1, fd::act_bytes(T, H)) == host(a2, fd::act_bytes(T, H)) && g1h == host(g2, T * 4));
        const auto xn1h = host(xn1, (size_t) T * H * 4), xn2h = host(xn2, (size_t) T * H * 2);
        ok &= report("fp4 rms_norm_quantize BF16 normed rows",
                     all_finite_f32(xn1h) && all_finite_bf16(xn2h) && round_rows(xn1h) == xn2h);
        const int64_t R = 512;
        std::vector<uint8_t> w((size_t) R * H / 64 * 36);
        for (size_t i = 0; i < (size_t) R * H / 2; ++i) w[i] = (uint8_t) rng();
        for (size_t i = (size_t) R * H / 2; i < w.size(); ++i) w[i] = (uint8_t) (0x28 + rng() % 16);   // UE4M3 ~0.06 .. 0.12
        uint8_t* dw = dev(w);
        float* dsc = dev(std::vector<float>{0.5f});
        std::vector<uint16_t> rb;
        std::vector<float> rf;
        pair((size_t) T * R, 1.0f, rb, rf);
        float* r1 = dev(rf);
        uint16_t* r2 = dev(rb);
        fd::product(dw, dsc, R, H, a1, g1, T, r1, R, true, nullptr);
        fd::product_add_bf16(dw, dsc, R, H, a1, g1, T, r2, R, nullptr);
        const auto r1h = host(r1, (size_t) T * R * 4), r2h = host(r2, (size_t) T * R * 2);
        ok &= report("fp4 product_add_bf16", all_finite_f32(r1h) && all_finite_bf16(r2h) && round_rows(r1h) == r2h);
        float* y1 = dev_n<float>((size_t) T * R);
        uint16_t* y2 = dev_n<uint16_t>((size_t) T * R);
        fd::product(dw, dsc, R, H, a1, g1, T, y1, R, false, nullptr);
        fd::product_bf16(dw, dsc, R, H, a1, g1, T, y2, R, nullptr);
        const auto y1h = host(y1, (size_t) T * R * 4), y2h = host(y2, (size_t) T * R * 2);
        ok &= report("fp4 product_bf16", all_finite_f32(y1h) && all_finite_bf16(y2h) && round_rows(y1h) == y2h);
    }
    // GDN: the gating projection, the conv and the recurrence on BF16 rows
    ok &= gdn_16_value_heads();
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) bench_gdn();
    for (const int HV : {48, 32, 16}) {
        const int64_t S = 128, C = 2 * 16 * S + HV * S, VD = HV * S;
        std::vector<uint16_t> wab;
        std::vector<float> wabf;
        pair((size_t) 2 * HV * H, 0.02f, wab, wabf);
        uint16_t* dwab = dev(wab);
        std::vector<float> dt(HV, 0.1f), sa(HV, -0.5f);
        float *ddt = dev(dt), *dsa = dev(sa);
        float *ga1 = dev_n<float>((size_t) T * HV), *be1 = dev_n<float>((size_t) T * HV);
        float *ga2 = dev_n<float>((size_t) T * HV), *be2 = dev_n<float>((size_t) T * HV);
        k::gdn_gating_proj(dxf, dwab, ddt, dsa, ga1, be1, T, HV, H, nullptr);
        k::gdn_gating_proj(dxb, dwab, ddt, dsa, ga2, be2, T, HV, H, nullptr);
        const auto ga1h = host(ga1, T * HV * 4), be1h = host(be1, T * HV * 4);
        ok &= report("gdn_gating_proj of BF16 rows",
                     all_finite_f32(ga1h) && all_finite_f32(be1h) && ga1h == host(ga2, T * HV * 4) && be1h == host(be2, T * HV * 4));
        std::vector<uint16_t> qb;
        std::vector<float> qf;
        pair((size_t) T * C, 0.5f, qb, qf);
        std::vector<float> cw((size_t) C * 4), hist((size_t) C * 3);
        std::normal_distribution<float> nd(0.0f, 0.3f);
        for (auto& v : cw) v = nd(rng);
        for (auto& v : hist) v = nd(rng);
        float *dcw = dev(cw);
        // the recurrence (with its conv): the FP32 path on the BF16 qkv rows widened, the BF16 path on the rows.  The BF16
        // path rounds the conv output to BF16 where the FP32 path keeps it, so the two agree closely, not bitwise; the
        // history after the chunk is its last three inputs, bitwise.
        std::vector<uint16_t> zb;
        std::vector<float> zf;
        pair((size_t) T * VD, 1.0f, zb, zf);
        std::vector<float> gate((size_t) T * HV), beta((size_t) T * HV), st0((size_t) S * HV * S);
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        for (size_t i = 0; i < gate.size(); ++i) { gate[i] = -0.5f * u(rng); beta[i] = u(rng); }
        std::normal_distribution<float> ns(0.0f, 0.05f);
        for (auto& v : st0) v = ns(rng);
        float *s1 = dev(st0), *s2 = dev(st0), *dg = dev(gate), *db = dev(beta), *gm = dev(std::vector<float>(S, 1.0f));
        float *h1 = dev(hist), *h2 = dev(hist);
        float* y = dev_n<float>((size_t) T * VD);
        void* work = dev_n<uint8_t>(k::gdn_work_bytes(T, HV));
        void *e1 = dev_n<uint8_t>(fp8::act_bytes(T, VD)), *e2 = dev_n<uint8_t>(fp8::act_bytes(T, VD));
        const float* q1 = dev(qf);
        const uint16_t* q2 = dev(qb);
        k::gdn_recurrence(s1, h1, q1, dcw, dg, db, dev(zf), gm, 1e-6f, work, y, nullptr, T, nullptr, k::GdnGate::Silu, nullptr,
                          (uint8_t*) e1, fp8::act_scales(e1, T, VD), HV);
        k::gdn_recurrence_bf16(s2, h2, q2, dcw, dg, db, dev(zb), gm, 1e-6f, work, y, T, nullptr, k::GdnGate::Silu, (uint8_t*) e2,
                               fp8::act_scales(e2, T, VD), nullptr, nullptr, HV);
        const auto s1h = host(s1, st0.size() * 4), h1h = host(h1, C * 12);
        ok &= report("gdn_recurrence_bf16 history", all_finite_f32(h1h) && h1h == host(h2, C * 12));
        ok &= close("gdn_recurrence_bf16 (E4M3 out) state", s1h, host(s2, st0.size() * 4), 2e-2f) && all_finite_f32(s1h);
        ok &= close("gdn_recurrence_bf16 (E4M3 out) scales", host(fp8::act_scales(e1, T, VD), T * 4),
                    host(fp8::act_scales(e2, T, VD), T * 4), 2e-2f);
        float *s3 = dev(st0), *s4 = dev(st0), *h3 = dev(hist), *h4 = dev(hist);
        float* yn1 = dev_n<float>((size_t) T * VD);
        uint16_t* yn2 = dev_n<uint16_t>((size_t) T * VD);
        float* ymax = dev_n<float>(T);
        k::gdn_recurrence(s3, h3, q1, dcw, dg, db, dev(zf), gm, 1e-6f, work, y, nullptr, T, nullptr, k::GdnGate::Silu, yn1,
                          nullptr, nullptr, HV);
        k::gdn_recurrence_bf16(s4, h4, q2, dcw, dg, db, dev(zb), gm, 1e-6f, work, y, T, nullptr, k::GdnGate::Silu, nullptr, nullptr,
                               yn2, ymax, HV);
        const auto yn1h = host(yn1, (size_t) T * VD * 4), yn2h = host(yn2, (size_t) T * VD * 2);
        ok &= report("gdn_recurrence_bf16 (BF16 out) row amax as stored",
                     all_finite_f32(yn1h) && all_finite_bf16(yn2h) && row_amax(yn2h, T, VD) == host(ymax, T * 4));
        // The native product receives the rounded BF16 rows as saturated FP16, with no rowmax.
        // Compare the whole chunk and its prefix with a conversion of the original norm's output.
        const uint16_t* z2 = dev(zb);
        auto* yh = dev_n<uint16_t>((size_t) T * VD);
        std::vector<uint16_t> expected((size_t) T * VD);
        for (size_t i = 0; i < expected.size(); ++i) {
            uint16_t b;
            std::memcpy(&b, yn2h.data() + 2 * i, 2);
            const double v = from_bf(b);
            const __half h = __double2half(std::min(65504., std::max(-65504., v)));
            std::memcpy(&expected[i], &h, 2);
        }
        for (int64_t rows : {T, T - 7}) {
            k::gdn_recurrence_bf16(dev(st0), dev(hist), q2, dcw, dg, db, z2, gm, 1e-6f, work, y, rows, nullptr,
                                   k::GdnGate::Silu, nullptr, nullptr, nullptr, nullptr, (int) HV, 16, nullptr, nullptr, yh);
            const auto got = host(yh, (size_t) rows * VD * 2);
            ok &= report("gdn_recurrence_bf16 (BF16 rounded to FP16)",
                         std::memcmp(got.data(), expected.data(), got.size()) == 0);
        }
        std::vector<uint8_t> yn2w(yn1h.size());
        for (size_t i = 0; i < yn2h.size() / 2; ++i) {
            uint16_t bb;
            std::memcpy(&bb, &yn2h[2 * i], 2);
            const float f = from_bf(bb);
            std::memcpy(&yn2w[4 * i], &f, 4);
        }
        ok &= close("gdn_recurrence_bf16 (BF16 out) rows", yn1h, yn2w, 3e-2f);
    }
    {   // attention: q/k norm + rope into the int8 cache from BF16 q_full / k / v, and the gate to E4M3
        const int NH = 24, NKV = 4, HD = 256;
        std::vector<uint16_t> qb, kb, vb;
        std::vector<float> qf, kf, vf;
        pair((size_t) T * NH * 2 * HD, 1.0f, qb, qf);
        pair((size_t) T * NKV * HD, 1.0f, kb, kf);
        pair((size_t) T * NKV * HD, 1.0f, vb, vf);
        std::vector<float> qn(HD, 1.0f), kn(HD, 1.0f);
        float *dqn = dev(qn), *dkn = dev(kn);
        k::RopeSpec rope;
        rope.rot = 64;
        rope.theta = 1e7f;
        std::vector<int32_t> pos((size_t) T * 3);
        for (int64_t t = 0; t < T; ++t) pos[t * 3] = pos[t * 3 + 1] = pos[t * 3 + 2] = (int32_t) (100 + t);
        int32_t* dpos = dev(pos);
        const int64_t cells = 512;
        k::KvInt8 c1, c2;
        for (k::KvInt8* c : {&c1, &c2}) {
            c->k = dev_n<int8_t>((size_t) cells * NKV * HD);
            c->v = dev_n<int8_t>((size_t) cells * NKV * HD);
            c->ks = dev_n<uint16_t>((size_t) cells * NKV * HD / 64);
            c->vs = dev_n<uint16_t>((size_t) cells * NKV * HD / 64);
        }
        float* q1 = dev_n<float>((size_t) T * NH * HD);
        uint16_t* q2 = dev_n<uint16_t>((size_t) T * NH * HD);
        k::attn_qk_prepare(dev(qf), dev(kf), dev(vf), dqn, dkn, 1e-6f, rope, dpos, T, NH, NKV, q1, nullptr, nullptr, 100, nullptr,
                           256, true, 0, nullptr, c1);
        k::attn_qk_prepare_bf16(dev(qb), dev(kb), dev(vb), dqn, dkn, 1e-6f, rope, dpos, T, NH, NKV, q2, 100, nullptr, c2, nullptr,
                                nullptr);
        const size_t cb = (size_t) cells * NKV * HD;
        const auto q1h = host(q1, (size_t) T * NH * HD * 4), q2h = host(q2, (size_t) T * NH * HD * 2);
        ok &= report("attn_qk_prepare_bf16 (q rounded once, int8 K/V and scales)",
                     all_finite_f32(q1h) && all_finite_bf16(q2h) && round_rows(q1h) == q2h && host(c1.k, cb) == host(c2.k, cb) &&
                         host(c1.v, cb) == host(c2.v, cb) && host(c1.ks, cb / 32) == host(c2.ks, cb / 32) &&
                         host(c1.vs, cb / 32) == host(c2.vs, cb / 32));
        // the prompt attention over the cache just written, from the BF16 queries widened and as BF16
        {
            std::vector<float> qw((size_t) T * NH * HD);
            for (size_t i = 0; i < qw.size(); ++i) { uint16_t b; std::memcpy(&b, &q2h[2 * i], 2); qw[i] = from_bf(b); }
            const size_t sf = k::gqa_prompt_split_floats(T, NH, 3);
            float* scr = dev_n<float>(sf);
            float* o1 = dev_n<float>((size_t) T * NH * HD);
            uint16_t* o2 = dev_n<uint16_t>((size_t) T * NH * HD);
            k::gqa_prompt_attn(dev(qw), nullptr, nullptr, NH, NKV, 100, T, o1, nullptr, c2, scr, sf);
            k::gqa_prompt_attn_bf16(q2, NH, NKV, 100, T, o2, nullptr, c2, scr, sf);
            const auto o1h = host(o1, (size_t) T * NH * HD * 4), o2h = host(o2, (size_t) T * NH * HD * 2);
            ok &= report("gqa_prompt_attn_bf16", all_finite_f32(o1h) && all_finite_bf16(o2h) && round_rows(o1h) == o2h);
        }
        std::vector<uint16_t> ab;
        std::vector<float> at;
        pair((size_t) T * NH * HD, 1.0f, ab, at);
        float* dat = dev(at);
        void *e1 = dev_n<uint8_t>(fp8::act_bytes(T, NH * HD)), *e2 = dev_n<uint8_t>(fp8::act_bytes(T, NH * HD));
        void* e3 = dev_n<uint8_t>(fp8::act_bytes(T, NH * HD));
        k::attn_gate_e4m3(dat, dev(qf), T, NH, (uint8_t*) e1, fp8::act_scales(e1, T, NH * HD), nullptr);
        k::attn_gate_e4m3(dat, dev(qb), T, NH, (uint8_t*) e2, fp8::act_scales(e2, T, NH * HD), nullptr);
        k::attn_gate_e4m3(dev(ab), dev(qb), T, NH, (uint8_t*) e3, fp8::act_scales(e3, T, NH * HD), nullptr);
        ok &= report("attn_gate_e4m3 of BF16 q_full and BF16 rows", host(e1, fp8::act_bytes(T, NH * HD)) == host(e2, fp8::act_bytes(T, NH * HD)) &&
                                                                     host(e1, fp8::act_bytes(T, NH * HD)) == host(e3, fp8::act_bytes(T, NH * HD)));
        const int64_t AQ = (int64_t) NH * HD;
        float* g1 = dev_n<float>((size_t) T * AQ);
        uint16_t *g2 = dev_n<uint16_t>((size_t) T * AQ), *g3 = dev_n<uint16_t>((size_t) T * AQ);
        float *m2 = dev_n<float>(T), *m3 = dev_n<float>(T);
        k::attn_gate(dat, dev(qf), g1, T, NH, nullptr);
        k::attn_gate_bf16(dat, dev(qb), T, NH, g2, m2, nullptr);
        k::attn_gate_bf16(dev(ab), dev(qb), T, NH, g3, m3, nullptr);
        const auto g1h = host(g1, (size_t) T * AQ * 4);
        const auto g1r = round_rows(g1h);
        ok &= report("attn_gate_bf16 of FP32 and BF16 rows (row amax)",
                     all_finite_f32(g1h) && all_finite_bf16(g1r) && g1r == host(g2, (size_t) T * AQ * 2) &&
                         g1r == host(g3, (size_t) T * AQ * 2) && row_amax(g1r, T, AQ) == host(m2, T * 4) &&
                         row_amax(g1r, T, AQ) == host(m3, T * 4));
    }
    ck(cudaGetLastError(), "final");
    std::printf("%s\n", ok ? "bf16 chunk entry points ok" : "FAIL");
    return ok ? 0 : 1;
}
