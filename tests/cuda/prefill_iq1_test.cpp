// prefill_iq1_test - the prompt path's own products for IQ1_S and IQ1_M experts (moe_iq1.hpp) at DeepSeek-V4.1-Flash's
// geometry, gate and up 4608 x 5120 and down 5120 x 2304, on random blocks with sane scales and random activations with a
// few large values. Launches of one to 32 experts, each expert with no rows, one, a few, counts around the ends of a tile
// (8 rows) and of a span (64), hundreds, and random skewed mixes. Checked for every launch:
//   - against exact products: the weights as ggml's to_float gives them (exact in fp32 for these formats) times the rounded
//     activations the kernels read, summed in double precision;
//   - against MMQ, the kernels these replace, on the same launch (its own distance from the exact products is printed too);
//   - a row (an expert and a token) has the same bits in every launch, wherever it stands and whatever is beside it;
//   - every value of a row is written, and nothing beside the rows.
// Both paths are also compared with the unrounded activations' products, and an expert's whole chain (gate and up, clamped
// SwiGLU, down) with the same in double precision.
// --bench (in place of the checks): microseconds an expert of both paths by rows an expert, with the bytes and products they
// come to a second, and a layer's launches under a prompt's skewed routing. The weights are read from the card's memory.
// Exit 77 without a CUDA device.
#include "basalt/prefill/moe_iq1.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include "basalt/ggml/ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
namespace mmq = basalt::prefill::mmq;
namespace iq1 = basalt::prefill::iq1;

constexpr int H = 5120, FF = 2304, N = iq1::kMaxExperts;
constexpr int T = 48;            // distinct activation rows
constexpr float kLimit = 10.0f;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
// cudaMemcpy may return before the last of a pageable buffer is on the device, and a non-blocking stream does not wait
void upload(void* dst, const void* src, size_t bytes) {
    ck(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), "upload");
    ck(cudaDeviceSynchronize(), "upload");
}

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n) { ck(cudaMalloc(&p, std::max<size_t>(n, 16)), "cudaMalloc"); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    template <typename V> V* as() const { return (V*) p; }
    template <typename V> void up(const std::vector<V>& h) { upload(p, h.data(), h.size() * sizeof(V)); }
    template <typename V> std::vector<V> down(size_t n) const {
        std::vector<V> h(n);
        ck(cudaMemcpy(h.data(), p, n * sizeof(V), cudaMemcpyDeviceToHost), "download");
        return h;
    }
};

template <typename F> void parallel(int n, F f) {
    const int nt = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t)
        th.emplace_back([&, t] { for (int i = t; i < n; i += nt) f(i); });
    for (auto& x : th) x.join();
}

// `n` matrices of a type, on the host and on the device: apart from each other, in reverse, and every second one 8 bytes
// off a 16-byte boundary, as the experts of a layer with two formats are staged.
struct Weights {
    ggml_type t;
    int64_t rows, cols;
    size_t bytes, row, slot;
    std::vector<uint8_t> h;
    Dev dev, ptrs;
    Weights(ggml_type t, int64_t rows, int64_t cols, int n, std::mt19937& rng)
        : t(t), rows(rows), cols(cols), bytes(mmq::matrix_bytes((int) t, rows, cols)), row(ggml_row_size(t, cols)),
          slot((bytes + 255) / 256 * 256 + 8), h(bytes * (size_t) n), dev(slot * (size_t) n),
          ptrs((size_t) n * sizeof(void*)) {
        for (size_t i = 0; i < h.size(); i += 4) {
            const uint32_t v = (uint32_t) rng();
            std::memcpy(&h[i], &v, std::min<size_t>(4, h.size() - i));
        }
        std::uniform_real_distribution<float> scale(0.002f, 0.008f);
        const size_t bs = ggml_type_size(t);
        for (size_t b = 0; b < h.size(); b += bs) {
            const ggml_fp16_t d = ggml_fp32_to_fp16(scale(rng));
            if (t == GGML_TYPE_IQ1_S) {
                std::memcpy(&h[b], &d, 2);
                continue;
            }
            for (int i = 0; i < 4; ++i) {   // IQ1_M: in the top nibbles of the block's last four words
                uint8_t& top = h[b + bs - 7 + 2 * (size_t) i];
                top = (uint8_t) ((top & 0x0F) | ((d >> (4 * i)) & 15) << 4);
            }
        }
        std::vector<const uint8_t*> p((size_t) n);
        for (int e = 0; e < n; ++e) {
            p[(size_t) e] = dev.as<uint8_t>() + slot * (size_t) (n - 1 - e);
            upload((void*) p[(size_t) e], &h[bytes * (size_t) e], bytes);
        }
        ptrs.up(p);
    }
    void dequantize(int e, int64_t r, float* out) const {
        ggml_get_type_traits(t)->to_float(&h[bytes * (size_t) e + (size_t) r * row], out, cols);
    }
};

// `rows` rows of normal values with a few large ones
std::vector<float> activations(int64_t rows, int64_t cols, std::mt19937& rng) {
    std::vector<float> x((size_t) (rows * cols));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : x) v = nd(rng);
    for (int64_t i = 0; i < rows; ++i) x[(size_t) (rng() % x.size())] *= 50.0f;
    return x;
}

template <typename V> double dot(const float* a, const V* b, int64_t n) {
    double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int64_t i = 0; i < n; i += 4) {
        s0 += (double) a[i] * b[i];
        s1 += (double) a[i + 1] * b[i + 1];
        s2 += (double) a[i + 2] * b[i + 2];
        s3 += (double) a[i + 3] * b[i + 3];
    }
    return (s0 + s1) + (s2 + s3);
}

struct Err {
    double abs = 0, rel = 0;   // the largest difference, and the largest in units of its row's RMS
    double num = 0, den = 0;   // the squares' sums, of the differences and of the reference
    double rms() const { return std::sqrt(num / std::max(den, 1e-300)); }
};

// A launch's rows by expert: how many, and the token of each.
struct Launch {
    std::vector<int32_t> bounds{0}, tok;
    int32_t most = 0;
    int n() const { return (int) bounds.size() - 1; }
    int rows() const { return bounds.back(); }
};
Launch make_launch(const std::vector<int>& counts, std::mt19937& rng, int tokens) {
    Launch l;
    for (int c : counts) {
        for (int i = 0; i < c; ++i) l.tok.push_back((int32_t) (rng() % (uint32_t) tokens));
        l.bounds.push_back((int32_t) l.tok.size());
        l.most = std::max(l.most, (int32_t) c);
    }
    return l;
}

mmq::Product product(const Weights& w, const Launch& l, const void* xq, const int32_t* bounds, const int32_t* ident,
                     float* dst, int64_t ld) {
    mmq::Product p;
    p.w_ptrs = w.ptrs.as<const void*>();
    p.type = (int) w.t;
    p.w_rows = w.rows;
    p.w_cols = w.cols;
    p.expert_bytes = w.bytes;
    p.n = l.n();
    p.xq = xq;
    p.bounds = bounds;
    p.ids = ident;
    p.total_rows = l.rows();
    p.max_rows = l.most;
    p.dst = dst;
    p.ld_dst = ld;
    return p;
}

bool matrix(ggml_type t, int64_t w_rows, int64_t w_cols, cudaStream_t s, mmq::Context& old_ctx, iq1::Context& ctx) {
    std::mt19937 rng(100 + (unsigned) t + (unsigned) w_cols);
    const Weights w(t, w_rows, w_cols, N, rng);
    const std::vector<float> x = activations(T, w_cols, rng);
    Dev dx(x.size() * 4), xq(mmq::q8_bytes(T, w_cols)), xq_old(mmq::q8_bytes(T, w_cols));
    dx.up(x);
    mmq::quantize(dx.as<float>(), nullptr, xq.p, iq1::kRowsType, w_cols, w_cols, T, s);
    mmq::quantize(dx.as<float>(), nullptr, xq_old.p, (int) t, w_cols, w_cols, T, s);
    ck(cudaStreamSynchronize(s), "quantize");

    // the rounded activations: blocks of 128 values of a row, four fp32 scales first, block column by block column
    std::vector<double> y(x.size());
    const std::vector<uint8_t> q = xq.down<uint8_t>(mmq::q8_bytes(T, w_cols));
    for (int r = 0; r < T; ++r)
        for (int64_t c = 0; c < w_cols; ++c) {
            const uint8_t* b = &q[(size_t) (c / 128 * T + r) * 144];
            float d;
            std::memcpy(&d, b + c % 128 / 32 * 4, 4);
            y[(size_t) (r * w_cols + c)] = (double) d * (int8_t) b[16 + c % 128];
        }
    // products of every expert and token: exact ones of the rounded activations, and those of the activations as they were
    std::vector<double> exact((size_t) (N * T) * (size_t) w_rows), plain(exact.size());
    parallel((int) (N * w_rows), [&](int i) {
        thread_local std::vector<float> wr;
        wr.resize((size_t) w_cols);
        const int e = (int) (i / w_rows);
        const int64_t o = i % w_rows;
        w.dequantize(e, o, wr.data());
        for (int r = 0; r < T; ++r) {
            const size_t at = (size_t) (e * T + r) * (size_t) w_rows + (size_t) o;
            exact[at] = dot(wr.data(), &y[(size_t) (r * w_cols)], w_cols);
            plain[at] = dot(wr.data(), &x[(size_t) (r * w_cols)], w_cols);
        }
    });

    std::vector<std::vector<int>> cases;
    for (int c : {1, 2, 7, 8, 9, 16, 17, 25, 33, 41, 50, 57, 63, 64, 65, 72, 73, 100, 128, 129, 200, 257, 700})
        cases.push_back({c});
    cases.push_back({0, 3, 0, 8, 65, 0, 1, 130});
    cases.push_back({64, 64, 64});
    cases.push_back({0, 0, 0, 5});
    cases.push_back({9, 0, 0, 0});
    cases.push_back(std::vector<int>(N, 1));
    cases.push_back(std::vector<int>(N, 8));
    std::lognormal_distribution<double> skewed(2.2, 1.4);
    for (int k = 0; k < 12; ++k) {
        std::vector<int> c((size_t) (k < 6 ? N : 1 + (int) (rng() % N)));
        for (int& v : c) v = rng() % 6 == 0 ? 0 : std::min(400, (int) skewed(rng));
        c[rng() % c.size()] += 1;
        cases.push_back(c);
    }
    int max_rows = 0;
    for (const auto& c : cases) max_rows = std::max(max_rows, std::accumulate(c.begin(), c.end(), 0));
    const int64_t ld = w_rows + 24;
    Dev dst((size_t) (max_rows + 1) * (size_t) ld * 4), ids((size_t) max_rows * 4), bounds((N + 1) * 4),
        ident((size_t) max_rows * 4), tiles(iq1::tile_bytes(max_rows, N, w_cols)), rows_old(mmq::q8_bytes(max_rows, w_cols));
    mmq::iota(ident.as<int32_t>(), max_rows, s);

    std::vector<uint64_t> seen((size_t) (N * T), 0);   // [expert][token] the hash of the row's bits
    Err now, old, both, now_plain, old_plain;
    int64_t rows = 0;
    bool same = true, clean = true;
    for (const auto& c : cases) {
        const Launch l = make_launch(c, rng, T);
        ids.up(l.tok);
        bounds.up(l.bounds);
        const size_t floats = (size_t) (l.rows() + 1) * (size_t) ld;
        ck(cudaMemsetAsync(dst.p, 0xFF, floats * 4, s), "clear");   // every float a NaN that nothing computes
        ctx.gather(xq.p, T, ids.as<int32_t>(), bounds.as<int32_t>(), l.n(), l.rows(), w_cols, tiles.p, s);
        ctx.run(product(w, l, tiles.p, bounds.as<int32_t>(), nullptr, dst.as<float>(), ld), s);
        ck(cudaStreamSynchronize(s), "launch");
        const std::vector<float> a = dst.down<float>(floats);
        mmq::gather_q8(xq_old.p, T, ids.as<int32_t>(), rows_old.p, l.rows(), w_cols, s);
        old_ctx.run(product(w, l, rows_old.p, bounds.as<int32_t>(), ident.as<int32_t>(), dst.as<float>(), ld), s);
        ck(cudaStreamSynchronize(s), "MMQ launch");
        const std::vector<float> b = dst.down<float>(floats);
        rows += l.rows();
        for (int e = 0; e < l.n(); ++e)
            for (int32_t r = l.bounds[(size_t) e]; r < l.bounds[(size_t) e + 1]; ++r) {
                const size_t pair = (size_t) (e * T + l.tok[(size_t) r]);
                const float *va = &a[(size_t) r * (size_t) ld], *vb = &b[(size_t) r * (size_t) ld];
                const double *re = &exact[pair * (size_t) w_rows], *rp = &plain[pair * (size_t) w_rows];
                double sq = 0;
                for (int64_t o = 0; o < w_rows; ++o) sq += re[o] * re[o];
                const double rms = std::sqrt(sq / (double) w_rows);
                auto add = [&](Err& err, double v, double ref) {
                    const double d = std::fabs(v - ref);
                    err.abs = std::max(err.abs, d);
                    err.rel = std::max(err.rel, d / rms);
                    err.num += d * d;
                    err.den += ref * ref;
                };
                uint64_t hash = 1469598103934665603ull;
                for (int64_t o = 0; o < w_rows; ++o) {
                    add(now, va[o], re[o]);
                    add(old, vb[o], re[o]);
                    add(both, va[o], vb[o]);
                    add(now_plain, va[o], rp[o]);
                    add(old_plain, vb[o], rp[o]);
                    clean = clean && std::isfinite(va[o]);
                    uint32_t bits;
                    std::memcpy(&bits, va + o, 4);
                    hash = (hash ^ bits) * 1099511628211ull;
                }
                same = same && (seen[pair] == 0 || seen[pair] == hash);
                seen[pair] = hash;
            }
        for (size_t i = 0; i < floats; ++i)
            if ((int64_t) (i % (size_t) ld) >= w_rows || i >= (size_t) l.rows() * (size_t) ld) {
                uint32_t bits;
                std::memcpy(&bits, &a[i], 4);
                clean = clean && bits == 0xFFFFFFFFu;
            }
    }
    const bool ok = same && clean && now.rms() < 5e-7 && now.rel < 5e-6 && both.rms() < 1e-3 &&
                    now_plain.rms() < 1.001 * old_plain.rms();
    std::printf("%s %lld x %lld, %zu launches, %lld rows\n"
                "  against exact products: max abs %.2e, max of a row's RMS %.2e, relative RMS %.2e (MMQ %.2e, %.2e, %.2e)\n"
                "  against MMQ: max abs %.2e, max of a row's RMS %.2e, relative RMS %.2e\n"
                "  against the activations before their rounding: relative RMS %.4e (MMQ %.4e)\n"
                "  a row's bits in every launch: %s; values missing or beside the rows: %s  %s\n",
                ggml_type_name(t), (long long) w_rows, (long long) w_cols, cases.size(), (long long) rows, now.abs, now.rel,
                now.rms(), old.abs, old.rel, old.rms(), both.abs, both.rel, both.rms(), now_plain.rms(), old_plain.rms(),
                same ? "the same" : "DIFFER", clean ? "none" : "SOME", ok ? "ok" : "FAIL");
    return ok;
}

// The buffers of a launch's chain, and the chain on either path as DeepSeek's prompt path runs it.
struct Chain {
    cudaStream_t s;
    mmq::Context& old_ctx;
    iq1::Context& ctx;
    Dev x_old, x_new, x1, x2, gu, ident;
    Chain(int tokens, int rows, int n, cudaStream_t s, mmq::Context& old_ctx, iq1::Context& ctx)
        : s(s), old_ctx(old_ctx), ctx(ctx), x_old(mmq::q8_bytes(tokens, H)), x_new(mmq::q8_bytes(tokens, H)),
          x1(std::max(mmq::q8_bytes(rows, H), iq1::tile_bytes(rows, n, H))), x2(mmq::q8_bytes(rows, FF)),
          gu((size_t) rows * 2 * FF * 4), ident((size_t) rows * 4) {
        mmq::iota(ident.as<int32_t>(), rows, s);
    }
    void quantize(const float* x, int tokens, ggml_type gu_type) {
        mmq::quantize(x, nullptr, x_old.p, (int) gu_type, H, H, tokens, s);
        mmq::quantize(x, nullptr, x_new.p, iq1::kRowsType, H, H, tokens, s);
    }
    void run(bool tiles, int tokens, const Weights& g, const Weights& d, const Launch& l, const int32_t* tok,
             const int32_t* bounds, const void* const* g_ptrs, const void* const* d_ptrs, float* out) {
        const int64_t rows = l.rows();
        if (tiles) ctx.gather(x_new.p, tokens, tok, bounds, l.n(), rows, H, x1.p, s);
        else mmq::gather_q8(x_old.p, tokens, tok, x1.p, rows, H, s);
        mmq::Product p = product(g, l, x1.p, bounds, ident.as<int32_t>(), gu.as<float>(), 2 * FF);
        p.w_ptrs = g_ptrs;
        if (tiles) ctx.run(p, s);
        else old_ctx.run(p, s);
        mmq::swiglu_clamped_quantize(gu.as<float>(), nullptr, x2.p, tiles ? iq1::kRowsType : (int) d.t, rows, FF, kLimit, s);
        if (tiles) ctx.gather(x2.p, rows, ident.as<int32_t>(), bounds, l.n(), rows, FF, x1.p, s);
        p = product(d, l, tiles ? x1.p : x2.p, bounds, ident.as<int32_t>(), out, H);
        p.w_ptrs = d_ptrs;
        if (tiles) ctx.run(p, s);
        else old_ctx.run(p, s);
    }
};

// whole experts: both paths against double precision
bool chain(ggml_type gt, ggml_type dt, cudaStream_t s, mmq::Context& old_ctx, iq1::Context& ctx) {
    std::mt19937 rng(7);
    const Weights g(gt, 2 * FF, H, 4, rng), d(dt, H, FF, 4, rng);
    const std::vector<float> x = activations(16, H, rng);
    const Launch l = make_launch({5, 0, 12, 1}, rng, 16);
    const int rows = l.rows();
    Dev dx(x.size() * 4), tok((size_t) rows * 4), bounds(5 * 4), out((size_t) rows * H * 4);
    dx.up(x);
    tok.up(l.tok);
    bounds.up(l.bounds);
    Chain c(16, rows, 4, s, old_ctx, ctx);
    c.quantize(dx.as<float>(), 16, gt);
    std::vector<float> v[2];
    for (int k = 0; k < 2; ++k) {
        c.run(k == 1, 16, g, d, l, tok.as<int32_t>(), bounds.as<int32_t>(), g.ptrs.as<const void*>(), d.ptrs.as<const void*>(),
              out.as<float>());
        ck(cudaStreamSynchronize(s), "chain");
        v[k] = out.down<float>((size_t) rows * H);
    }
    std::vector<double> num(2, 0.0);
    double den = 0;
    for (int e = 0; e < 4; ++e) {
        const int r0 = l.bounds[(size_t) e], nr = l.bounds[(size_t) e + 1] - r0;
        if (nr == 0) continue;
        std::vector<double> gu((size_t) nr * 2 * FF), h((size_t) nr * FF), ref((size_t) nr * H);
        parallel(2 * FF, [&](int o) {
            std::vector<float> wr(H);
            g.dequantize(e, o, wr.data());
            for (int r = 0; r < nr; ++r)
                gu[(size_t) r * 2 * FF + (size_t) o] = dot(wr.data(), &x[(size_t) l.tok[(size_t) (r0 + r)] * H], H);
        });
        for (int r = 0; r < nr; ++r)
            for (int k = 0; k < FF; ++k) {
                const double gv = std::min(gu[(size_t) r * 2 * FF + (size_t) k], (double) kLimit);
                const double uv = std::clamp(gu[(size_t) r * 2 * FF + (size_t) (FF + k)], -(double) kLimit, (double) kLimit);
                h[(size_t) r * FF + (size_t) k] = gv / (1.0 + std::exp(-gv)) * uv;
            }
        parallel(H, [&](int o) {
            std::vector<float> wr(FF);
            d.dequantize(e, o, wr.data());
            for (int r = 0; r < nr; ++r) {
                double a = 0;
                for (int k = 0; k < FF; ++k) a += (double) wr[(size_t) k] * h[(size_t) r * FF + (size_t) k];
                ref[(size_t) r * H + (size_t) o] = a;
            }
        });
        for (size_t i = 0; i < ref.size(); ++i) {
            for (int k = 0; k < 2; ++k) num[(size_t) k] += std::pow(v[k][(size_t) r0 * H + i] - ref[i], 2);
            den += ref[i] * ref[i];
        }
    }
    const double old_rms = std::sqrt(num[0] / den), rms = std::sqrt(num[1] / den);
    const bool ok = rms < 2.5e-2 && rms < 1.05 * old_rms;
    std::printf("whole experts, %s gate and up, %s down, against double precision without rounded activations: relative RMS "
                "%.3e (MMQ %.3e)  %s\n", ggml_type_name(gt), ggml_type_name(dt), rms, old_rms, ok ? "ok" : "FAIL");
    return ok;
}

// The median of five rounds of `reps` calls, after rounds for the card's clock to rise.
double time_us(cudaStream_t s, int reps, const std::function<void()>& f) {
    using Clock = std::chrono::steady_clock;
    auto round = [&] {
        const auto t0 = Clock::now();
        for (int i = 0; i < reps; ++i) f();
        ck(cudaStreamSynchronize(s), "launches");
        return std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / reps;
    };
    for (const auto t0 = Clock::now(); Clock::now() - t0 < std::chrono::milliseconds(200);) round();
    std::vector<double> us(5);
    for (double& v : us) v = round();
    std::sort(us.begin(), us.end());
    return us[2];
}

void bench(ggml_type t, cudaStream_t s, mmq::Context& old_ctx, iq1::Context& ctx) {
    constexpr int kMost = 16384, kTokens = 8192, kDistinct = 64;   // 64 experts' weights are many times the card's cache
    std::mt19937 rng(5);
    const Weights g(t, 2 * FF, H, kDistinct, rng), d(t, H, FF, kDistinct, rng);
    const std::vector<float> x = activations(1024, H, rng);
    Dev dx((size_t) kTokens * H * 4), out((size_t) kMost * H * 4), tok((size_t) kTokens * 6 * 4), bounds(4096 * 4),
        ptrs(2 * 512 * sizeof(void*));
    for (int i = 0; i < kTokens / 1024; ++i) upload(dx.as<float>() + (size_t) i * 1024 * H, x.data(), x.size() * 4);
    Chain c(kTokens, kMost, N, s, old_ctx, ctx);
    c.quantize(dx.as<float>(), kTokens, t);
    std::vector<const void*> pg = g.ptrs.down<const void*>(kDistinct), pd = d.ptrs.down<const void*>(kDistinct), all(1024);
    for (size_t e = 0; e < 512; ++e) all[e] = pg[e % kDistinct], all[512 + e] = pd[e % kDistinct];
    ptrs.up(all);
    const void* const* gp = ptrs.as<const void*>();
    const void* const* dp = gp + 512;

    std::printf("%s, launches of 32 experts (fewer from 1024 rows an expert on): us an expert, gate and up + down; GB/s of "
                "weights, and tera products a second\n"
                " rows an expert           MMQ                                  tiles\n", ggml_type_name(t));
    for (int r : {1, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512, 1024, 4096}) {
        const int n = std::min(N, kMost / r);
        const Launch l = make_launch(std::vector<int>((size_t) n, r), rng, kTokens);
        bounds.up(l.bounds);
        tok.up(l.tok);
        double us[2][2];
        for (int k = 0; k < 2; ++k)
            for (int down = 0; down < 2; ++down) {
                const Weights& w = down ? d : g;
                // the rows of the down product need no SwiGLU here: any will do
                const int32_t *tk = tok.as<int32_t>(), *bn = bounds.as<int32_t>();
                if (k) ctx.gather(c.x_new.p, kTokens, tk, bn, n, l.rows(), w.cols, c.x1.p, s);
                else mmq::gather_q8(c.x_old.p, kTokens, tk, c.x1.p, l.rows(), w.cols, s);
                mmq::Product p = product(w, l, c.x1.p, bn, c.ident.as<int32_t>(), (down ? out : c.gu).as<float>(), w.rows);
                int turn = 0;   // the experts' two halves in turn: every launch reads its weights from the card's memory
                us[k][down] = time_us(s, 8, [&] {
                    p.w_ptrs = (down ? dp : gp) + 32 * (turn++ & 1);
                    if (k) ctx.run(p, s);
                    else old_ctx.run(p, s);
                }) / n;
            }
        const double mb = (double) (g.bytes + d.bytes), ops = 3.0 * H * FF * r;
        const double all_us[2] = {us[0][0] + us[0][1], us[1][0] + us[1][1]};
        std::printf("%14d  %7.1f + %6.1f  %6.1f GB/s %6.1f T/s  %7.1f + %6.1f  %6.1f GB/s %6.1f T/s   %.2f times\n", r,
                    us[0][0], us[0][1], mb / all_us[0] * 1e-3, ops / all_us[0] * 1e-6, us[1][0], us[1][1],
                    mb / all_us[1] * 1e-3, ops / all_us[1] * 1e-6, all_us[0] / all_us[1]);
    }

    // a layer of a chunk: six of 384 experts a token, a few of them used far more often than most, in launches of 32
    // experts in the order of their numbers and of at most 16384 rows
    std::printf("%s, a layer's launches with their gathers and SwiGLU, 6 of 384 experts a token, skewed routing: ms\n",
                ggml_type_name(t));
    for (int tokens : {64, 256, 1024, 2048, 4096, 8192}) {
        std::vector<double> weight(384);
        std::lognormal_distribution<double> use(0.0, 1.65);
        for (double& v : weight) v = use(rng);
        std::discrete_distribution<int> pick(weight.begin(), weight.end());
        std::vector<std::vector<int32_t>> by(384);
        for (int i = 0; i < tokens; ++i) {
            std::vector<int> took;
            while (took.size() < 6) {
                const int e = pick(rng);
                if (std::find(took.begin(), took.end(), e) == took.end()) took.push_back(e), by[(size_t) e].push_back(i);
            }
        }
        std::vector<Launch> ls;
        std::vector<int32_t> toks, bnds;
        int used = 0, most = 0;
        for (size_t e = 0; e < 384;) {
            Launch l;
            while (e < 384 && l.n() < N && l.rows() + (int) by[e].size() <= kMost) {
                if (!by[e].empty()) {
                    l.tok.insert(l.tok.end(), by[e].begin(), by[e].end());
                    l.bounds.push_back((int32_t) l.tok.size());
                    l.most = std::max(l.most, (int32_t) by[e].size());
                    ++used;
                }
                ++e;
            }
            if (l.n() == 0) continue;
            most = std::max(most, l.most);
            toks.insert(toks.end(), l.tok.begin(), l.tok.end());
            bnds.insert(bnds.end(), l.bounds.begin(), l.bounds.end());
            ls.push_back(std::move(l));
        }
        tok.up(toks);
        bounds.up(bnds);
        double us[2];
        for (int k = 0; k < 2; ++k)
            us[k] = time_us(s, 3, [&] {
                size_t at = 0, bat = 0, e = 0;
                for (const Launch& l : ls) {
                    c.run(k == 1, kTokens, g, d, l, tok.as<int32_t>() + at, bounds.as<int32_t>() + bat, gp + e, dp + e,
                          out.as<float>());
                    at += l.tok.size(), bat += l.bounds.size(), e += (size_t) l.n();
                }
            });
        std::printf("%6d tokens, %3d experts used, the busiest %4d rows: MMQ %7.2f, tiles %7.2f, %.2f times\n", tokens, used,
                    most, us[0] * 1e-3, us[1] * 1e-3, us[0] / us[1]);
    }
}

}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    try {
        cudaStream_t s;
        ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
        bool ok = true;
        {
            mmq::Context old_ctx;
            iq1::Context ctx;
            for (ggml_type t : {GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M}) {
                mmq::load((int) t, 2 * FF, true);
                mmq::load((int) t, H, true);
                if (argc > 1 && !std::strcmp(argv[1], "--bench")) {
                    bench(t, s, old_ctx, ctx);
                    continue;
                }
                ok = iq1::fits((int) t, 2 * FF, H) && iq1::fits((int) t, H, FF) && !iq1::fits((int) t, 2 * FF, 768) && ok;
                ok = matrix(t, 2 * FF, H, s, old_ctx, ctx) && ok;
                ok = matrix(t, H, FF, s, old_ctx, ctx) && ok;
            }
            if (argc < 2) {
                ok = !iq1::fits(GGML_TYPE_IQ2_XXS, 2 * FF, H) && ok;
                ok = chain(GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, s, old_ctx, ctx) && ok;
                ok = chain(GGML_TYPE_IQ1_M, GGML_TYPE_IQ1_S, s, old_ctx, ctx) && ok;
            }
        }
        cudaStreamDestroy(s);
        std::printf("%s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "prefill_iq1_test: %s\n", ex.what());
        return 1;
    }
}
