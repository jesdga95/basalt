// src/models/gemma4/kernels/kernels_parity_prompt.hpp - the Gemma 4 kernels parity test's checks of the prompt chunk's
// fused paths: the full layers' attention in passes over planes of derived keys (AttnPrompt::planes) and gelu_quantize,
// each bitwise the kernels it replaces, within the formats' error of the plain reference in double, and the same for a
// row wherever a call places it; and their microbench lines (--bench). Included by kernels_parity.cpp alone.
#pragma once

#include "kernels_parity_common.hpp"

#include "basalt/models/gemma4/kernels.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/fp8_gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace gemma4_kernels_parity_detail {

using namespace basalt::models::gemma4;

// The largest absolute error, and the largest relative to the biggest reference value of its row. A value that is not
// finite counts as an infinite error.
struct RowError {
    double abs = 0, rel = 0;
    template <class W, class G>
    void add(const W* want, const G* got, size_t n) {
        double top = 0, worst = 0;
        for (size_t i = 0; i < n; ++i) {
            const double d = std::fabs((double) want[i] - (double) got[i]);
            worst = std::isfinite(d) ? std::max(worst, d) : std::numeric_limits<double>::infinity();
            top = std::max(top, std::fabs((double) want[i]));
            if (!std::isfinite(worst)) break;
        }
        abs = std::max(abs, worst);
        if (worst > 0) rel = std::max(rel, top > 0 ? worst / top : std::numeric_limits<double>::infinity());
    }
};

inline void report(bool ok, const char* what, const RowError& e) {
    std::printf("  %-66s %s (max abs %.6g, max rel %.6g)\n", what, ok ? "ok" : "FAIL", e.abs, e.rel);
    if (!ok) ++failures;
}

template <class T>
bool bits_equal(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

// Rows of `width` floats that must be the same bits, with the errors between them.
inline void report_same(const char* what, const std::vector<float>& want, const std::vector<float>& got, size_t width) {
    RowError e;
    for (size_t i = 0; i + width <= want.size() && i + width <= got.size(); i += width) e.add(&want[i], &got[i], width);
    report(bits_equal(want, got), what, e);
}

// n values that repeat every 65,537 random ones (a prime, so rows of any width differ), each through `to`.
template <class F>
auto patterned(size_t n, std::mt19937& rng, float scale, F&& to) {
    constexpr size_t kPeriod = 65537;
    const std::vector<float> base = randv(kPeriod, rng, scale);
    std::vector<decltype(to(0.f))> v(n);
    for (size_t i = 0; i < std::min(n, kPeriod); ++i) v[i] = to(base[i]);
    for (size_t i = kPeriod; i < n; ++i) v[i] = v[i - kPeriod];
    return v;
}
inline std::vector<float> patterned(size_t n, std::mt19937& rng, float scale) {
    return patterned(n, rng, scale, [](float x) { return x; });
}

inline uint8_t e4m3_code(float v) { return (uint8_t) __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3); }
inline double e4m3_value(uint8_t code) { return (double) __half2float(__half(__nv_cvt_fp8_to_halfraw(code, __NV_E4M3))); }

// Microseconds a call of f takes on the card: `iters` calls back to back between two events.
template <class F>
double event_us(int iters, F&& f) {
    cudaEvent_t a = nullptr, b = nullptr;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    for (int i = 0; i < 3; ++i) f();
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i) f();
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return (double) ms * 1e3 / iters;
}

// ---- the full layers' attention in passes over planes

// A full layer whose keys are its values over an E4M3 cache of random cells, and `rows` prompt rows after `past` positions.
// `gap` (a multiple of 16): the bytes of other layers' cells between one position's cell and the next, as the KV pool lays
// a session's caches (SegKv::cs), random too, so a read at the wrong step shows; 0: cells end to end.
struct FullLayer {
    LayerShape sh;
    int past, rows;
    size_t cell, row;             // bytes from one cell to the next; values of an output row
    std::vector<uint8_t> cells;
    std::vector<float> q, kn;
    AttnPrompt ap;                // the call that derives each block's tiles
    float* out = nullptr;
    std::vector<void*> owned;

    static constexpr double kBase = 1e6;

    FullLayer(const LayerShape& shape, int past_, int rows_, std::mt19937& rng, int gap = 0)
        : sh(shape), past(past_), rows(rows_), cell((size_t) shape.n_kv * shape.hd + gap), row((size_t) shape.n_head * shape.hd) {
        const int hd = sh.hd, N = keys();
        cells = patterned((size_t) N * cell, rng, 1.f, e4m3_code);
        q = patterned((size_t) rows * row, rng, 0.2f);
        kn = randv((size_t) hd, rng, 0.3f);
        for (float& x : kn) x += 1.f;
        std::vector<float> lo(rope_lo_floats(hd)), hi(rope_hi_floats(hd, N));
        rope_tables(hd, sh.rot, kBase, N, lo.data(), hi.data());
        cudaMalloc(&out, q.size() * sizeof(float));
        owned.push_back(out);
        ap.q = keep(dev(q)), ap.pos0 = past, ap.k_norm = keep(dev(kn)), ap.rope = {keep(dev(lo)), keep(dev(hi))};
        ap.sh = sh, ap.kv_type = KvType::F8, ap.kv.k = keep(dev(cells)), ap.kv.cap = N, ap.out = out;
        if (gap > 0) ap.kv.cs = ap.kv.vcs = (int64_t) cell;
    }
    ~FullLayer() {
        for (void* p : owned) cudaFree(p);
    }
    FullLayer(const FullLayer&) = delete;
    FullLayer& operator=(const FullLayer&) = delete;

    int keys() const { return past + rows; }
    template <class T>
    T* keep(T* p) {
        owned.push_back(p);
        return p;
    }

    // Every row's output under the call `p`, in calls of `width` rows; the output starts as NaN bytes.
    std::vector<float> run(AttnPrompt p, int width) const {
        cudaMemset(out, 0xff, q.size() * sizeof(float));
        for (int r = 0; r < rows; r += width) {
            p.q = ap.q + (size_t) r * row, p.pos0 = ap.pos0 + r, p.out = out + (size_t) r * row;
            attn_prompt(p, std::min(width, rows - r), nullptr);
        }
        return host(out, q.size());
    }
};

// The path the passes replace: the keys and values of the whole context as fp16, derived once, then read in place.
struct WholeContext {
    void *k16 = nullptr, *v16 = nullptr;
    AttnPrompt p;
    explicit WholeContext(const FullLayer& f) : p(f.ap) {
        const size_t bytes = (size_t) f.keys() * f.sh.n_kv * f.sh.hd * sizeof(uint16_t);
        cudaMalloc(&k16, bytes);
        cudaMalloc(&v16, bytes);
        p.sh.one = false, p.kv_type = KvType::F16;
        p.kv = SegKv{};
        p.kv.k = k16, p.kv.v = v16, p.kv.cap = f.keys();
    }
    ~WholeContext() {
        cudaFree(k16);
        cudaFree(v16);
    }
    WholeContext(const WholeContext&) = delete;
    WholeContext& operator=(const WholeContext&) = delete;
    void derive(const FullLayer& f) const { derive_keys(f.ap.kv, f.ap.k_norm, f.ap.rope, f.sh, KvType::F8, f.keys(), k16, v16, nullptr); }
};

// The outputs of some rows in double: V the cells' values, K = rope(V * k_norm), the softmax of q . K over the row's keys.
inline RowError against_double(const FullLayer& f, const std::vector<float>& got, const std::vector<int>& check) {
    const int hd = f.sh.hd, H = hd / 2, nk = f.sh.n_kv, G = f.sh.n_head / nk, N = f.keys();
    std::vector<double> K((size_t) N * nk * hd), V(K.size());
    for (int p = 0; p < N; ++p)
        for (int h = 0; h < nk; ++h) {
            const uint8_t* c = f.cells.data() + (size_t) p * f.cell + (size_t) h * hd;
            double* v = &V[((size_t) p * nk + h) * hd];
            double* k = &K[((size_t) p * nk + h) * hd];
            for (int i = 0; i < hd; ++i) v[i] = e4m3_value(c[i]);
            for (int i = 0; i < H; ++i) {
                const double x = v[i] * f.kn[(size_t) i], y = v[i + H] * f.kn[(size_t) (i + H)];
                const double a = i < f.sh.rot ? p * std::pow(FullLayer::kBase, -2.0 * i / hd) : 0.0;
                k[i] = x * std::cos(a) - y * std::sin(a);
                k[i + H] = y * std::cos(a) + x * std::sin(a);
            }
        }
    RowError e;
    std::vector<double> s((size_t) N), o((size_t) hd);
    for (const int r : check)
        for (int hq = 0; hq < f.sh.n_head; ++hq) {
            const size_t at = (size_t) r * f.row + (size_t) hq * hd;
            const int last = f.past + r, h = hq / G;
            double top = -std::numeric_limits<double>::infinity(), sum = 0;
            for (int j = 0; j <= last; ++j) {
                const double* k = &K[((size_t) j * nk + h) * hd];
                double d = 0;
                for (int i = 0; i < hd; ++i) d += (double) f.q[at + i] * k[i];
                s[(size_t) j] = d;
                top = std::max(top, d);
            }
            std::fill(o.begin(), o.end(), 0.0);
            for (int j = 0; j <= last; ++j) {
                const double w = std::exp(s[(size_t) j] - top);
                const double* v = &V[((size_t) j * nk + h) * hd];
                sum += w;
                for (int i = 0; i < hd; ++i) o[(size_t) i] += w * v[i];
            }
            for (double& x : o) x /= sum;
            e.add(o.data(), &got[at], (size_t) hd);
        }
    return e;
}

// The passes against the two paths beside them and the reference; planes that hold every key, a third of them, four tiles
// and one; the rows in calls of other widths, so at other places of a call; and nothing written past the planes, which
// start as NaN bytes, so a pass that reads what the pass before did not leave shows.
inline void planes_check(const char* name, const LayerShape& sh, int past, int rows, std::mt19937& rng, int gap = 0) {
    std::printf("%s\n", name);
    const FullLayer f(sh, past, rows, rng, gap);
    const int N = f.keys();
    const size_t head = (size_t) sh.hd;
    const WholeContext whole(f);
    whole.derive(f);
    const std::vector<float> want = f.run(whole.p, rows);
    constexpr size_t kGuard = 4096;
    const int64_t all = (int64_t) (N + 15) / 16 * 16;
    bool kept = true;
    const auto passes = [&](int64_t keys, int width, bool span) {
        const size_t bytes = key_plane_bytes(sh, rows, keys);
        uint8_t* planes = nullptr;
        cudaMalloc(&planes, bytes + kGuard);
        cudaMemset(planes, 0xff, bytes + kGuard);
        AttnPrompt p = f.ap;
        p.planes = planes, p.plane_bytes = bytes, p.span = span;
        std::vector<float> got = f.run(p, width);
        const std::vector<uint8_t> after = host(planes, bytes + kGuard);
        const auto end = after.begin() + (std::ptrdiff_t) bytes;
        const auto untouched = [](uint8_t b) { return b == 0xff; };
        kept = kept && std::all_of(end, after.end(), untouched) && !std::all_of(after.begin(), end, untouched);
        cudaFree(planes);
        return got;
    };
    const std::vector<float> one = passes(all, rows, false);
    const RowError ref = against_double(f, one, {0, 1, std::min(17, rows - 1), rows / 2, rows - 1});
    report(ref.abs < 2e-2, "planes vs the reference in double", ref);   // q, K and the probabilities rounded to fp16
    report_same("planes vs the keys of the whole context derived once", want, one, head);
    report_same("planes vs each block's own tiles", f.run(f.ap, rows), one, head);
    report_same("planes, a third of the keys a pass", want, passes((int64_t) (N / 3 + 15) / 16 * 16, rows, false), head);
    report_same("planes, 64 keys a pass", want, passes(64, rows, false), head);
    report_same("planes, 16 keys a pass", want, passes(16, rows, false), head);
    report_same("planes, the rows read as a picture's (causal all the same)", want, passes(64, rows, true), head);
    report_same("planes, the rows in calls of 1", want, passes(all, 1, false), head);
    report_same("planes, the rows in calls of 37, several passes each", want, passes(64, 37, false), head);
    expect(kept, "  the planes written, and nothing past them", 0.0);
}

// The bytes the prompt path lends the planes of the 31B: its two key and value projections, the MLP's gate and up rows and
// the FP8 activations of a 2,048-row chunk (PromptPath::layout).
inline size_t lent_plane_bytes() {
    constexpr size_t C = 2048, kd = 16 * 256, F = 21504;
    return 2 * C * (kd + F) * sizeof(float) + basalt::prefill::fp8::act_bytes((int64_t) C, (int64_t) F);
}

inline void planes_bench(const LayerShape& sh, int past, int rows, std::mt19937& rng) {
    const FullLayer f(sh, past, rows, rng);
    double keys = 0;
    for (int r = 0; r < rows; ++r) keys += past + r + 1;
    const double flop = keys * sh.n_head * sh.hd * 4;   // a product and a sum for the score, and for the output
    const auto line = [&](const char* what, double us) {
        std::printf("bench attn_prompt %dx%d, %d kv, fp8 cache, %d rows after %d, %s: %.1f us/call, %.2f TFLOP moved, %.2f TFLOP/s\n",
                    sh.n_head, sh.hd, sh.n_kv, rows, past, what, us, flop / 1e12, flop / us / 1e6);
    };
    constexpr int kIters = 10;
    {
        const WholeContext w(f);
        line("whole context derived (before)", event_us(kIters, [&] {
                 w.derive(f);
                 attn_prompt(w.p, rows, nullptr);
             }));
    }
    AttnPrompt p = f.ap;
    p.plane_bytes = lent_plane_bytes();
    cudaMalloc(&p.planes, p.plane_bytes);
    line("passes over planes (after)", event_us(kIters, [&] { attn_prompt(p, rows, nullptr); }));
    cudaFree(p.planes);
}

// ---- gelu_quantize

// An activation as a down product reads it: the bytes (and a guard after them), and with FP4 the token scales.
struct Act {
    int rows = 0, cols = 0;
    bool fp4 = false;
    std::vector<uint8_t> bytes;
    std::vector<float> gs;

    size_t code_bytes() const { return fp4 ? (size_t) cols / 2 : (size_t) cols; }
    // the scale of values 16 b .. 16 b + 15 of row r (FP4), the row's scale (FP8)
    size_t scale_at(int r, int b) const {
        if (!fp4) return (((size_t) rows * cols + 15) & ~(size_t) 15) + (size_t) r * sizeof(float);
        return (size_t) rows * code_bytes() + ((size_t) (r / 256) * (cols / 256) + b / 16) * 4096 + (size_t) (r % 256) * 16 + (b & 15);
    }
    float row_scale(int r) const {
        if (fp4) return gs[(size_t) r];
        float s;
        std::memcpy(&s, &bytes[scale_at(r, 0)], sizeof s);
        return s;
    }
    // All that row r's product depends on, end to end.
    std::vector<uint8_t> row(int r) const {
        const auto from = bytes.begin() + (std::ptrdiff_t) ((size_t) r * code_bytes());
        std::vector<uint8_t> v(from, from + (std::ptrdiff_t) code_bytes());
        if (fp4)
            for (int b = 0; b < cols / 16; ++b) v.push_back(bytes[scale_at(r, b)]);
        const float s = row_scale(r);
        const size_t at = v.size();
        v.resize(at + sizeof s);
        std::memcpy(&v[at], &s, sizeof s);
        return v;
    }
    // Row r's values as the product reads them.
    std::vector<double> values(int r) const {
        static constexpr double kMag[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
        const double s = row_scale(r);
        std::vector<double> v((size_t) cols);
        for (int i = 0; i < cols; ++i) {
            const uint8_t c = bytes[(size_t) r * code_bytes() + (size_t) (fp4 ? i / 2 : i)];
            if (fp4) {
                const int e = (c >> (4 * (i & 1))) & 15;
                v[(size_t) i] = (e & 8 ? -kMag[e & 7] : kMag[e & 7]) * e4m3_value(bytes[scale_at(r, i / 16)]) * s;
            } else {
                v[(size_t) i] = e4m3_value(c) * s;
            }
        }
        return v;
    }
};

// Rows of g and u as an activation: by gelu_quantize, or by the two kernels it replaces. The buffers start as NaN bytes.
inline Act quantize_rows(bool fused, const float* g, const float* u, int rows, int n, int ld, bool fp4) {
    namespace fp4d = basalt::prefill::fp4_dense;
    namespace fp8 = basalt::prefill::fp8;
    constexpr size_t kGuard = 4096;
    Act a;
    a.rows = rows, a.cols = ld, a.fp4 = fp4;
    const size_t bytes = (fp4 ? fp4d::act_bytes(rows, ld) : fp8::act_bytes(rows, ld)) + kGuard;
    uint8_t* act = nullptr;
    float* gs = nullptr;
    cudaMalloc(&act, bytes);
    cudaMalloc(&gs, (size_t) rows * sizeof(float));
    cudaMemset(act, 0xff, bytes);
    cudaMemset(gs, 0xff, (size_t) rows * sizeof(float));
    if (fused) {
        gelu_quantize(g, u, rows, n, ld, act, fp4 ? gs : nullptr, nullptr);
    } else {
        float* x = nullptr;
        cudaMalloc(&x, (size_t) rows * ld * sizeof(float));
        gelu_mul(g, u, rows, n, ld, ld, x, nullptr);
        if (fp4) fp4d::quantize(x, rows, ld, ld, act, gs, nullptr);
        else fp8::quantize(x, rows, ld, ld, act, nullptr);
        cudaDeviceSynchronize();
        cudaFree(x);
    }
    a.bytes = host(act, bytes);
    a.gs = host(gs, (size_t) rows);
    cudaFree(act);
    cudaFree(gs);
    return a;
}

// gelu_quantize's bytes, scales, padding and guard against the two kernels', with the errors between the values they hold.
inline Act same_as_two_kernels(const char* what, const float* g, const float* u, int rows, int n, int ld, bool fp4) {
    const Act two = quantize_rows(false, g, u, rows, n, ld, fp4);
    Act one = quantize_rows(true, g, u, rows, n, ld, fp4);
    RowError e;
    for (int r = 0; r < rows; ++r) e.add(two.values(r).data(), one.values(r).data(), (size_t) ld);
    report(bits_equal(two.bytes, one.bytes) && bits_equal(two.gs, one.gs), what, e);
    return one;
}

// Random rows, among them a row of zeros (its products keep the up row's signs) and a row whose one large product pushes
// the others' scales down, and the padding columns: against the two kernels, the products in double, and the same rows in
// calls of other widths (so at other places of a call and of a token tile).
inline void gelu_quantize_check(int rows, int n, int ld, bool fp4, std::mt19937& rng) {
    std::printf("gelu_quantize %s, %d rows of %d (%d padding)\n", fp4 ? "FP4" : "FP8", rows, ld, ld - n);
    const size_t K = (size_t) ld, N = (size_t) rows * K;
    std::vector<float> g = patterned(N, rng, 2.f), u = patterned(N, rng, 1.f);
    std::fill(g.begin(), g.begin() + ld, 0.f);
    if (rows > 1) g[K + 7] = 300.f, u[K + 7] = 50.f;
    float *dg = dev(g), *du = dev(u);
    const Act one = same_as_two_kernels("vs gelu_mul, then the prefill library's quantize", dg, du, rows, n, ld, fp4);
    RowError e;
    std::vector<double> want(K);
    for (int r = 0; r < rows; ++r) {
        for (size_t i = 0; i < K; ++i) {
            const double a = g[(size_t) r * K + i];
            want[i] = i < (size_t) n ? 0.5 * a * (1 + std::tanh(0.7978845608028654 * (a + 0.044715 * a * a * a))) * u[(size_t) r * K + i] : 0;
        }
        e.add(want.data(), one.values(r).data(), K);
    }
    // half the widest step of the format at the row's largest value: E2M1's 4 to 6, E4M3's 416 to 448
    report(e.rel < (fp4 ? 1.0 / 6 : 16.0 / 448) * 1.0001, "vs the products in double", e);
    bool same = true;
    for (const int width : {1, 7, 258}) {
        if (width >= rows) continue;
        for (int r0 = 0; r0 < rows; r0 += width) {
            const int c = std::min(width, rows - r0);
            const Act part = quantize_rows(true, dg + (size_t) r0 * K, du + (size_t) r0 * K, c, n, ld, fp4);
            for (int r = 0; r < c; ++r) same = same && part.row(r) == one.row(r0 + r);
        }
    }
    expect(same, "  the rows in calls of 1, 7 and 258: bitwise the same", 0.0);
    cudaFree(dg);
    cudaFree(du);
}

// Every tie between two neighbouring codes and the floats on either side of it, both signs. A gate of 16 is past tanh's last
// step, so its GELU is 16 and the product 16 u, exact; and the largest product makes every scale exactly 1: 448 the FP8
// row's, 2,688 = 6 x 448 the FP4 token's, a 6 in each later block that block's. The FP4 rows end in one with a NaN product.
inline void gelu_quantize_ties(bool fp4) {
    const int ld = 2304, rows = fp4 ? 2 : 1;
    const size_t K = (size_t) ld;
    std::vector<float> edges;
    const auto around = [&](double a, double b) {
        const float tie = (float) ((a + b) * 0.5);
        for (const float v : {tie, std::nextafter(tie, 0.f), std::nextafter(tie, 1e9f)}) {
            edges.push_back(v);
            edges.push_back(-v);
        }
    };
    if (fp4) {
        const double mag[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
        for (int c = 0; c < 7; ++c) around(mag[c], mag[c + 1]);
    } else {
        for (int c = 0; c < 0x7e; ++c) around(e4m3_value((uint8_t) c), e4m3_value((uint8_t) (c + 1)));   // 0x7e is 448, 0x7f a NaN
    }
    std::vector<float> made(K, 0.f);
    made[0] = fp4 ? 2688.f : 448.f;
    size_t at = 0;
    for (size_t i = 16; i < K; ++i) made[i] = fp4 && i % 16 == 0 ? 6.f : edges[at++ % edges.size()];
    const std::vector<float> g(K * (size_t) rows, 16.f);
    std::vector<float> u(g.size());
    for (size_t i = 0; i < u.size(); ++i) u[i] = made[i % K] / 16.f;
    if (fp4) u[K + 83] = std::numeric_limits<float>::quiet_NaN();
    float *dg = dev(g), *du = dev(u), *dx = nullptr;
    cudaMalloc(&dx, g.size() * sizeof(float));
    gelu_mul(dg, du, rows, ld, ld, ld, dx, nullptr);
    expect(bits_equal(made, host(dx, K)), "gelu_quantize ties: the products as laid", 0.0);
    same_as_two_kernels(fp4 ? "FP4: every tie and its neighbours, a NaN" : "FP8: every tie and its neighbours", dg, du, rows, ld, ld, fp4);
    for (float* p : {dg, du, dx}) cudaFree(p);
}

inline void gelu_quantize_checks(std::mt19937& rng) {
    for (const bool fp4 : {true, false}) {
        gelu_quantize_check(259, 21504, 21504, fp4, rng);   // the 31B's width, a second token tile
        gelu_quantize_check(5, 15300, 15360, fp4, rng);     // the 12B's, with padding columns
        gelu_quantize_check(3, 2112, 2304, fp4, rng);       // threads with nothing to do
        gelu_quantize_ties(fp4);
    }
    expect(gelu_quantize_fits(21504, true) && gelu_quantize_fits(15360, false) && !gelu_quantize_fits(2176, false),
           "gelu_quantize: the widths the prompt path gives it", 0.0);
}

// A 2,048-row chunk of a dense MLP: the two kernels, then the one. The bytes are what each must move: the two read g, u
// and twice the fp32 rows they write (a row's maximum, then its codes); the one reads g and u.
inline void gelu_quantize_bench(int ld, bool fp4, std::mt19937& rng) {
    namespace fp4d = basalt::prefill::fp4_dense;
    namespace fp8 = basalt::prefill::fp8;
    const int rows = 2048;
    const size_t N = (size_t) rows * ld;
    const size_t act_bytes = fp4 ? fp4d::act_bytes(rows, ld) : fp8::act_bytes(rows, ld);
    float *g = dev(patterned(N, rng, 2.f)), *u = dev(patterned(N, rng, 1.f)), *x = nullptr, *gs = nullptr;
    uint8_t* act = nullptr;
    cudaMalloc(&x, N * sizeof(float));
    cudaMalloc(&act, act_bytes);
    cudaMalloc(&gs, (size_t) rows * sizeof(float));
    constexpr int kIters = 50;
    const double before = event_us(kIters, [&] {
        gelu_mul(g, u, rows, ld, ld, ld, x, nullptr);
        if (fp4) fp4d::quantize(x, rows, ld, ld, act, gs, nullptr);
        else fp8::quantize(x, rows, ld, ld, act, nullptr);
    });
    const double after = event_us(kIters, [&] { gelu_quantize(g, u, rows, ld, ld, act, fp4 ? gs : nullptr, nullptr); });
    const double row_bytes = (double) N * sizeof(float);
    const auto line = [&](const char* what, double us, double bytes) {
        std::printf("bench %s, %d rows of %d, %s: %.1f us/call, %.1f MB moved, %.0f GB/s\n", fp4 ? "FP4" : "FP8", rows, ld, what, us,
                    bytes / 1e6, bytes / us / 1e3);
    };
    line("gelu_mul + quantize (before)", before, 5 * row_bytes + (double) act_bytes);
    line("gelu_quantize (after)", after, 2 * row_bytes + (double) act_bytes);
    for (void* p : {(void*) g, (void*) u, (void*) x, (void*) act, (void*) gs}) cudaFree(p);
}

// The microbench lines of the prompt chunk's fused paths, each beside the path it replaces.
inline void prompt_fused_bench(std::mt19937& rng) {
    const LayerShape full{32, 4, 512, 64, 0, true};   // the 31B's full layer
    planes_bench(full, 2048, 2048, rng);
    planes_bench(full, 14336, 2048, rng);
    planes_bench(full, 63488, 2048, rng);             // more keys than a pass holds
    for (const int ld : {21504, 15360})
        for (const bool fp4 : {true, false}) gelu_quantize_bench(ld, fp4, rng);
}

}  // namespace gemma4_kernels_parity_detail
