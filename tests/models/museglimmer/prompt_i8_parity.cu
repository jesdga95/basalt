// tests/models/museglimmer/prompt_i8_parity.cu - a prompt chunk's int8 rows (prompt_i8.hpp) against double references: a weight
// matrix's codes and row scales, the gated rows, and the whole product next to the NVFP4 one it stands in for.  A row gets the
// same bits alone, and a token the same bits at every chunk width.  --bench: us per call at a chunk's shapes, and the bytes or
// products over that time.  Exit 77 without a GPU.
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/models/museglimmer/prompt_i8.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/i8_gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace mg = basalt::models::museglimmer;
namespace pl = basalt::kernels::nvfp4p;
namespace i8 = basalt::prefill::i8;
namespace fp4d = basalt::prefill::fp4_dense;

namespace {

int fails = 0;
void check(bool ok, const char* what, int64_t rows, int64_t K) {
    if (ok) return;
    std::printf("FAIL: %s (%lld x %lld)\n", what, (long long) rows, (long long) K);
    ++fails;
}
void ck(cudaError_t e) {
    if (e == cudaSuccess) return;
    std::printf("cuda: %s\n", cudaGetErrorString(e));
    std::exit(1);
}

template <class T>
struct Dev {
    T* p = nullptr;
    size_t n;
    explicit Dev(size_t count) : n(count) { ck(cudaMalloc(&p, n * sizeof(T))); }
    explicit Dev(const std::vector<T>& h) : Dev(h.size()) { ck(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
    Dev(const Dev&) = delete;
    ~Dev() { cudaFree(p); }
    std::vector<T> host() const {
        std::vector<T> h(n);
        ck(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
};

double ue4m3(uint8_t c) {
    const int e = c >> 3, m = c & 7;
    return e ? std::ldexp(1.0 + m / 8.0, e - 7) : std::ldexp(m / 8.0, -6);
}
double e2m1(unsigned c) {
    constexpr double mag[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    return c & 8 ? -mag[c & 7] : mag[c & 7];
}

// Random planes: every code, scales over a few powers of two with a zero, a smallest and a largest one; row 3 is all zeros.
std::vector<uint8_t> random_planes(int64_t rows, int64_t K, std::mt19937& g) {
    std::vector<uint8_t> w(pl::bytes(rows, K));
    for (size_t i = 0; i < pl::scale_offset(rows, K); ++i) w[i] = (uint8_t) g();
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t k = 0; k < K / 16; ++k) {
            const unsigned x = g();
            w[pl::scale_offset(rows, K) + pl::scale_index(r, k, K)] =
                r == 3 || x % 97 == 0 ? 0 : x % 101 == 0 ? 1 : r == 5 && k == 7 ? 0x7e : (uint8_t) (0x30 + (x >> 8) % 24);
        }
    return w;
}
std::vector<double> values(const std::vector<uint8_t>& w, int64_t rows, int64_t K) {
    std::vector<double> v((size_t) (rows * K));
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t k = 0; k < K; ++k) {
            const uint8_t b = w[(size_t) (r * K / 2 + k / 2)];
            v[(size_t) (r * K + k)] = e2m1((k & 1) ? b >> 4 : b & 15) * ue4m3(w[pl::scale_offset(rows, K) + pl::scale_index(r, k / 16, K)]);
        }
    return v;
}

// Codes and scales of rows `v` times `mul`: the scale is the largest magnitude / 127, a code the nearest one.
void check_rows(const std::vector<double>& v, double mul, const int8_t* codes, const float* scales, int64_t rows, int64_t K, const char* what) {
    double worst = 0, scale_err = 0;
    for (int64_t r = 0; r < rows; ++r) {
        double m = 0;
        for (int64_t k = 0; k < K; ++k) m = std::max(m, std::fabs(v[(size_t) (r * K + k)]));
        const double s = m * mul / 127;
        check(std::isfinite(scales[r]), "finite row scales", rows, K);
        scale_err = std::max(scale_err, s > 0 ? std::fabs(scales[r] - s) / s : std::fabs((double) scales[r]));
        for (int64_t k = 0; k < K; ++k) {
            const double q = s > 0 ? v[(size_t) (r * K + k)] * mul / s : 0;
            worst = std::max(worst, std::fabs(codes[r * K + k] - q));
        }
    }
    std::printf("%-14s %6lld x %5lld  largest code error %.6f of a step, scale rel error %.1e\n", what, (long long) rows, (long long) K, worst, scale_err);
    check(worst <= 0.5 + 2e-4, what, rows, K);
    check(scale_err <= 1e-6, "row scales", rows, K);
}

struct Err { double rms, max; };
Err error(const std::vector<float>& y, const std::vector<double>& ref) {
    double e = 0, r = 0, m = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = y[i] - ref[i];
        e += d * d, r += ref[i] * ref[i], m = std::max(m, std::fabs(d));
    }
    const double rms = std::sqrt(r / (double) ref.size());
    return {std::sqrt(e / (double) ref.size()) / rms, m / rms};
}

void weights_and_product(int64_t rows, int64_t K, int T, std::mt19937& g) {
    const std::vector<uint8_t> w = random_planes(rows, K, g);
    const std::vector<double> v = values(w, rows, K);
    const float ts = 0.0123f;
    Dev<uint8_t> dw(w);
    Dev<float> dts(std::vector<float>{ts}), scales((size_t) rows);
    Dev<int8_t> codes((size_t) (rows * K));
    mg::planes_to_i8(dw.p, dts.p, rows, K, codes.p, scales.p, nullptr);
    const std::vector<int8_t> hc = codes.host();
    const std::vector<float> hs = scales.host();
    check_rows(v, ts, hc.data(), hs.data(), rows, K, "weights");

    std::normal_distribution<float> n;
    std::vector<float> x((size_t) (T * K));
    for (int t = 0; t < T; ++t)
        for (int64_t k = 0; k < K; ++k) x[(size_t) (t * K + k)] = n(g) * (float) (1 + t % 5);
    std::vector<double> ref((size_t) (T * rows));
    for (int t = 0; t < T; ++t)
        for (int64_t r = 0; r < rows; ++r) {
            double s = 0;
            for (int64_t k = 0; k < K; ++k) s += v[(size_t) (r * K + k)] * x[(size_t) (t * K + k)];
            ref[(size_t) (t * rows + r)] = s * ts;
        }
    Dev<float> dx(x);
    const auto product = [&](int t0, int count) {
        Dev<uint8_t> act(i8::plane_bytes(count, K));
        Dev<float> y((size_t) (count * rows));
        i8::quantize(dx.p + t0 * K, i8::In::F32, count, K, K, act.p, nullptr);
        const i8::Segment s{codes.p, rows, y.p, rows, scales.p};
        i8::gemm_segmented(&s, 1, K, act.p, count, i8::Epilogue::Store, nullptr);
        return y.host();
    };
    const std::vector<float> y = product(0, T);
    for (const auto& [t0, count] : {std::pair{0, 1}, {T - 1, 1}, {3, 8}, {5, T - 5}})
        check(std::memcmp(product(t0, count).data(), y.data() + t0 * rows, (size_t) (count * rows) * 4) == 0,
              "a token's bits at another chunk width", rows, K);

    Dev<uint8_t> a4(fp4d::act_bytes(T, K));
    Dev<float> gs((size_t) T), y4((size_t) (T * rows));
    fp4d::quantize(dx.p, T, K, K, a4.p, gs.p, nullptr);
    fp4d::product(dw.p, dts.p, rows, K, a4.p, gs.p, T, y4.p, rows, false, nullptr);
    const Err e8 = error(y, ref), e4 = error(y4.host(), ref);
    std::printf("%-14s %6lld x %5lld  error / rms of the exact product: int8 rms %.2e max %.2e, NVFP4 rms %.2e max %.2e\n", "product",
                (long long) rows, (long long) K, e8.rms, e8.max, e4.rms, e4.max);
    check(e8.rms < e4.rms, "the int8 product is no further from the exact one than the NVFP4 product", rows, K);
}

// The product over a whole matrix of the model's shape, at rows spread over it (the last one with them), against double and against
// the NVFP4 product it stands in for: the largest absolute error, and the largest relative one where the reference is at least a
// tenth of its rms (near zero a relative error says nothing).
void whole_matrix(int64_t rows, int64_t K, int T, std::mt19937& g) {
    const std::vector<uint8_t> w = random_planes(rows, K, g);
    const float ts = 0.0123f;
    Dev<uint8_t> dw(w);
    Dev<float> dts(std::vector<float>{ts}), scales((size_t) rows);
    Dev<int8_t> codes((size_t) (rows * K));
    mg::planes_to_i8(dw.p, dts.p, rows, K, codes.p, scales.p, nullptr);
    std::normal_distribution<float> n;
    std::vector<float> x((size_t) (T * K));
    for (float& v : x) v = n(g);
    Dev<float> dx(x), y8((size_t) (T * rows)), y4((size_t) (T * rows)), gs((size_t) T);
    Dev<uint8_t> act(i8::plane_bytes(T, K)), a4(fp4d::act_bytes(T, K));
    i8::quantize(dx.p, i8::In::F32, T, K, K, act.p, nullptr);
    const i8::Segment s{codes.p, rows, y8.p, rows, scales.p};
    i8::gemm_segmented(&s, 1, K, act.p, T, i8::Epilogue::Store, nullptr);
    fp4d::quantize(dx.p, T, K, K, a4.p, gs.p, nullptr);
    fp4d::product(dw.p, dts.p, rows, K, a4.p, gs.p, T, y4.p, rows, false, nullptr);
    const std::vector<float> h8 = y8.host(), h4 = y4.host();
    std::vector<double> ref, v((size_t) K);
    std::vector<float> s8, s4;
    for (int64_t i = 0, r = 0; r < rows; r = ++i * 61 < rows - 1 ? i * 61 : r < rows - 1 ? rows - 1 : rows) {
        for (int64_t k = 0; k < K; ++k) {
            const uint8_t b = w[(size_t) (r * K / 2 + k / 2)];
            v[(size_t) k] = e2m1((k & 1) ? b >> 4 : b & 15) * ue4m3(w[pl::scale_offset(rows, K) + pl::scale_index(r, k / 16, K)]);
        }
        for (int t = 0; t < T; ++t) {
            double d = 0;
            for (int64_t k = 0; k < K; ++k) d += v[(size_t) k] * x[(size_t) (t * K + k)];
            ref.push_back(d * ts), s8.push_back(h8[(size_t) (t * rows + r)]), s4.push_back(h4[(size_t) (t * rows + r)]);
        }
    }
    const auto maxima = [](const std::vector<float>& a, const auto& b, const char* what) {
        double q = 0, abs = 0, rel = 0;
        for (const auto e : b) q += (double) e * e;
        const double floor = 0.1 * std::sqrt(q / (double) b.size());
        for (size_t i = 0; i < b.size(); ++i) {
            const double d = std::fabs((double) a[i] - b[i]);
            abs = std::max(abs, d);
            if (std::fabs((double) b[i]) >= floor) rel = std::max(rel, d / std::fabs((double) b[i]));
        }
        std::printf("    %-28s max abs %.3e, max rel %.3e\n", what, abs, rel);
    };
    const Err e8 = error(s8, ref), e4 = error(s4, ref);
    std::printf("%-14s %6lld x %5lld  %zu values: int8 rms %.2e, NVFP4 rms %.2e of the exact product's\n", "whole matrix", (long long) rows,
                (long long) K, ref.size(), e8.rms, e4.rms);
    maxima(s8, ref, "int8 against double"), maxima(s4, ref, "NVFP4 against double"), maxima(s8, s4, "int8 against NVFP4");
    check(e8.rms < e4.rms, "the int8 product over a whole matrix is no further from the exact one", rows, K);
    check(e8.rms < 0.02, "the int8 product over a whole matrix within its rounding", rows, K);
}

// The bits of a chunk wide enough for the product's other tile, against narrower chunks of the same tokens.
void widths(int64_t rows, int64_t K, int T, std::mt19937& g) {
    Dev<uint8_t> w(random_planes(rows, K, g));
    Dev<float> ts(std::vector<float>{0.01f}), scales((size_t) rows);
    Dev<int8_t> codes((size_t) (rows * K));
    mg::planes_to_i8(w.p, ts.p, rows, K, codes.p, scales.p, nullptr);
    std::normal_distribution<float> n;
    std::vector<float> x((size_t) (T * K));
    for (float& v : x) v = n(g);
    Dev<float> dx(x);
    const i8::Segment probe{codes.p, rows, nullptr, rows, scales.p};
    const int wide = i8::route(&probe, 1, K, T, i8::Epilogue::Store, 0).bt, narrow = i8::route(&probe, 1, K, 40, i8::Epilogue::Store, 0).bt;
    const auto product = [&](int t0, int count) {
        Dev<uint8_t> act(i8::plane_bytes(count, K));
        Dev<float> y((size_t) count * rows);
        i8::quantize(dx.p + t0 * K, i8::In::F32, count, K, K, act.p, nullptr);
        const i8::Segment s{codes.p, rows, y.p, rows, scales.p};
        i8::gemm_segmented(&s, 1, K, act.p, count, i8::Epilogue::Store, nullptr);
        return y.host();
    };
    const std::vector<float> y = product(0, T);
    for (const auto& [t0, count] : {std::pair{0, 40}, {T - 17, 17}, {101, 300}, {T / 2, 3}})
        check(std::memcmp(product(t0, count).data(), y.data() + (size_t) t0 * rows, (size_t) count * rows * 4) == 0, "a token's bits in a full chunk", rows, K);
    std::printf("%-14s %6lld x %5lld  %d tokens in tiles of %d, 40 in tiles of %d\n", "widths", (long long) rows, (long long) K, T, wide, narrow);
}

void gated(int64_t rows, int64_t width, std::mt19937& g) {
    std::normal_distribution<float> n;
    std::vector<uint16_t> a((size_t) (rows * width)), b(a.size());
    std::vector<double> v(a.size());
    const auto bf16 = [](float f, uint16_t& out) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        u &= 0xffff0000u, out = (uint16_t) (u >> 16);
        std::memcpy(&f, &u, 4);
        return (double) f;
    };
    for (size_t i = 0; i < a.size(); ++i) {
        const bool zero = (int64_t) i / width == 1;   // row 1: all zeros
        const double x = bf16(n(g) * 4, a[i]), u = bf16(zero ? 0.f : n(g), b[i]);
        v[i] = x / (1 + std::exp(-x)) * u;
    }
    Dev<uint16_t> da(a), db(b);
    Dev<uint8_t> plane(i8::plane_bytes(rows, width)), one(i8::plane_bytes(1, width));
    mg::swiglu_i8(da.p, db.p, plane.p, rows, width, nullptr);
    const std::vector<uint8_t> h = plane.host();
    const size_t at = (size_t) ((uint8_t*) i8::plane_scales(plane.p, rows, width) - plane.p);
    std::vector<float> s((size_t) rows);
    std::memcpy(s.data(), h.data() + at, s.size() * 4);
    check_rows(v, 1, (const int8_t*) h.data(), s.data(), rows, width, "gated rows");
    const int64_t r = rows - 1;
    mg::swiglu_i8(da.p + r * width, db.p + r * width, one.p, 1, width, nullptr);
    const std::vector<uint8_t> o = one.host();
    const size_t at1 = (size_t) ((uint8_t*) i8::plane_scales(one.p, 1, width) - one.p);
    check(std::memcmp(o.data(), h.data() + r * width, (size_t) width) == 0 && std::memcmp(o.data() + at1, &s[(size_t) r], 4) == 0,
          "a gated row's bits alone", rows, width);
}

template <class F>
double us(F&& f) {
    for (int i = 0; i < 3; ++i) f();
    ck(cudaDeviceSynchronize());
    const auto t = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) f();
    ck(cudaDeviceSynchronize());
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / 20;
}

void bench(int64_t rows, int64_t K, int T) {
    std::mt19937 g(7);
    Dev<uint8_t> w(random_planes(rows, K, g)), act(i8::plane_bytes(T, K)), a4(fp4d::act_bytes(T, K));
    Dev<float> ts(std::vector<float>{0.01f}), scales((size_t) rows), y((size_t) (T * rows)), gs((size_t) T), x((size_t) (T * K));
    Dev<int8_t> codes((size_t) (rows * K));
    ck(cudaMemset(x.p, 0x3c, x.n * 4));
    i8::quantize(x.p, i8::In::F32, T, K, K, act.p, nullptr);
    fp4d::quantize(x.p, T, K, K, a4.p, gs.p, nullptr);
    const double c = us([&] { mg::planes_to_i8(w.p, ts.p, rows, K, codes.p, scales.p, nullptr); });
    const i8::Segment s{codes.p, rows, y.p, rows, scales.p};
    const double p = us([&] { i8::gemm_segmented(&s, 1, K, act.p, T, i8::Epilogue::Store, nullptr); });
    const double q = us([&] { fp4d::product(w.p, ts.p, rows, K, a4.p, gs.p, T, y.p, rows, false, nullptr); });
    const double flop = 2.0 * (double) rows * (double) K * T;
    std::printf("%6lld x %5lld, %d tokens: int8 rows %.0f us (%.0f GB/s), product %.0f us (%.0f TOP/s); NVFP4 product %.0f us (%.0f TOP/s)\n",
                (long long) rows, (long long) K, T, c, (double) rows * (double) K * 1.5625 / c / 1e3, p, flop / p / 1e6, q, flop / q / 1e6);
}

}  // namespace

int main(int argc, char** argv) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        for (const int T : {512, 2048}) bench(19968, 6656, T), bench(6656, 19968, T);
        const int64_t F = 19968, T = 2048;
        Dev<uint16_t> a((size_t) (T * F)), b((size_t) (T * F));
        Dev<uint8_t> out(i8::plane_bytes(T, F));
        ck(cudaMemset(a.p, 0x3c, a.n * 2)), ck(cudaMemset(b.p, 0x3c, b.n * 2));
        const double t = us([&] { mg::swiglu_i8(a.p, b.p, out.p, T, F, nullptr); });
        std::printf("gated rows %lld x %lld: %.0f us (%.0f GB/s)\n", (long long) T, (long long) F, t, (double) (T * F) * 5 / t / 1e3);
        return 0;
    }
    std::mt19937 g(1);
    weights_and_product(128, 256, 40, g);
    weights_and_product(256, 6656, 70, g);
    weights_and_product(256, 19968, 70, g);
    whole_matrix(8704, 6656, 40, g);
    whole_matrix(19968, 6656, 40, g);
    whole_matrix(6656, 19968, 40, g);
    widths(8704, 6656, 2048, g);
    widths(6656, 19968, 2048, g);
    gated(5, 256, g), gated(64, 19968, g);
    std::printf(fails ? "%d FAILED\n" : "all passed\n", fails);
    return fails != 0;
}
