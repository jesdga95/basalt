// src/models/mistral5/prompt_experts_parity.cpp - the prompt's expert products run in slices of the experts against one call
// over all of them, bit for bit: random MXFP4 experts of the model's matrix shape, random routes (some pairs left out).
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "kernels/cpu/sectors/async.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

namespace {
using namespace basalt::models::mistral5;
namespace mx = basalt::prefill::mxfp8;

#define CHECK(x) \
    do { \
        if ((x) != cudaSuccess) return std::fprintf(stderr, "%s:%d cuda: %s\n", __FILE__, __LINE__, #x), 1; \
    } while (0)

double e4m3(uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    const double v = e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + m * 0.125, e - 7);
    return (c & 0x80) ? -v : v;
}
double ue8m0(uint8_t s) { return std::ldexp(1.0, (int) s - 127); }
// The dot product of one row of MXFP8 activations (codes, a scale per 32) with one row of block_mxfp4 weights (a scale
// byte then 16 bytes of E2M1 pairs for each 32 values, low nibbles the first 16); *mag the sum of the terms' magnitudes.
double dot_mxfp4(const uint8_t* codes, const uint8_t* scales, const uint8_t* w, int cols, double* mag) {
    static const double e2m1[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    double sum = 0.0;
    *mag = 0.0;
    for (int b = 0; b < cols / 32; ++b, w += 17) {
        const double s = ue8m0(scales[b]) * ue8m0(w[0]);
        for (int k = 0; k < 32; ++k) {
            const unsigned n = k < 16 ? w[1 + k] & 15u : (unsigned) w[1 + k - 16] >> 4;
            const double v = s * e4m3(codes[b * 32 + k]) * ((n & 8u) ? -e2m1[n & 7u] : e2m1[n & 7u]);
            sum += v, *mag += std::fabs(v);
        }
    }
    return sum;
}

template <class T>
T* alloc(size_t n) {
    T* p = nullptr;
    if (cudaMalloc((void**) &p, n * sizeof(T) + 4096) != cudaSuccess) throw std::runtime_error("out of device memory");
    cudaMemset(p, 0, n * sizeof(T) + 4096);
    return p;
}
}  // namespace

int main() {
    Geometry g{};
    g.n_expert = 96, g.n_used = 10, g.n_latent = 768, g.n_ff_exp = 4096, g.clamp = 7.0f;
    const int NE = g.n_expert, K = g.n_used, LT = g.n_latent, F = g.n_ff_exp, R = 700, P = R * K;
    std::mt19937 rng(5);

    // block_mxfp4: a UE8M0 scale then 16 bytes of E2M1 pairs for each 32 values; up [F][LT] and down [LT][F] alike in size
    const size_t mat = (size_t) F * (LT / 32) * 17, stride = 2 * mat;
    std::vector<uint8_t> host((size_t) NE * stride);
    for (size_t i = 0; i < host.size(); ++i) host[i] = i % 17 == 0 ? (uint8_t) (121 + rng() % 4) : (uint8_t) rng();
    uint8_t* blobs = alloc<uint8_t>(host.size());
    CHECK(cudaMemcpy(blobs, host.data(), host.size(), cudaMemcpyHostToDevice));
    std::vector<unsigned long long> up(NE), dn(NE);
    for (int e = 0; e < NE; ++e) up[e] = (unsigned long long) (blobs + e * stride), dn[e] = up[e] + mat;
    auto* d_up = alloc<unsigned long long>(NE);
    auto* d_dn = alloc<unsigned long long>(NE);
    CHECK(cudaMemcpy(d_up, up.data(), NE * 8, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_dn, dn.data(), NE * 8, cudaMemcpyHostToDevice));

    // experts 40..47 get no row (a slice with nothing to do); one pair in 50 is left out
    std::vector<int32_t> ids(P);
    for (int r = 0; r < R; ++r)
        for (int k = 0; k < K; ++k) {
            int e;
            bool again;
            do {
                e = (int) (rng() % (uint32_t) NE);
                again = e >= 40 && e < 48;
                for (int j = 0; j < k; ++j) again = again || ids[r * K + j] == e;
            } while (again);
            ids[r * K + k] = e;
        }
    for (int i = 0; i < P; i += 50) ids[i] = -1;
    std::vector<float> lat((size_t) R * LT);
    for (float& v : lat) v = ((int) (rng() % 4001u) - 2000) / 997.0f;   // from the raw draws: the same on every standard library

    auto* d_ids = alloc<int32_t>(P);
    auto* d_lat = alloc<float>(lat.size());
    CHECK(cudaMemcpy(d_ids, ids.data(), (size_t) P * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_lat, lat.data(), lat.size() * 4, cudaMemcpyHostToDevice));
    ExpertBufs b;
    b.sort_scr = alloc<uint8_t>(basalt::kernels::moe_sort_scratch(P, NE));
    b.bounds = alloc<int32_t>(NE + 1), b.blk = alloc<int32_t>(NE + 1);
    b.tok = alloc<int32_t>(P), b.dst = alloc<int32_t>(P);
    b.xq_h = alloc<uint8_t>(mx::act_bytes(P, F));
    void* xq = alloc<uint8_t>(mx::act_bytes(R, LT));
    mx::quantize_tokens(d_lat, R, LT, LT, xq, nullptr);

    const size_t n_out = (size_t) P * LT;
    auto* d_out = alloc<float>(n_out);
    bool colmajor = false, sectors = false;   // how the products read the down weights: the tier's stored layouts
    const auto run = [&](const std::vector<int>& cuts, std::vector<float>& out) {
        if (cudaMemset(d_out, 0, n_out * 4) != cudaSuccess) return false;
        // junk in everything a run writes before it reads, so a slice that skips a write cannot pass on the last run's data
        for (const auto& [p, bytes] : {std::pair<void*, size_t>{b.sort_scr, basalt::kernels::moe_sort_scratch(P, NE)},
                                       {b.bounds, (size_t) (NE + 1) * 4}, {b.blk, (size_t) (NE + 1) * 4}, {b.tok, (size_t) P * 4},
                                       {b.dst, (size_t) P * 4}, {b.xq_h, mx::act_bytes(P, F)}})
            if (cudaMemset(p, 0xA5, bytes) != cudaSuccess) return false;
        for (size_t i = 0; i + 1 < cuts.size(); ++i)
            expert_products(g, b, d_up, d_dn, xq, R, d_ids, R, P, d_out, nullptr, colmajor, sectors, nullptr, cuts[i], cuts[i + 1]);
        out.resize(n_out);
        return cudaMemcpy(out.data(), d_out, n_out * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
    };
    std::vector<float> whole, sliced;
    if (!run({0, NE}, whole)) return std::fprintf(stderr, "the whole product failed: %s\n", cudaGetErrorString(cudaGetLastError())), 1;
    size_t nonzero = 0;
    for (float v : whole) {
        if (!std::isfinite(v)) return std::fprintf(stderr, "FAIL the whole product wrote a value that is not finite\n"), 1;
        nonzero += v != 0.0f;
    }
    if (nonzero < n_out / 2) return std::fprintf(stderr, "FAIL the whole product wrote only %zu of %zu values\n", nonzero, n_out), 1;
    int failed = 0;
    // Against double precision, on every 67th sorted pair of the run just done: the hidden values the up product left in
    // MXFP8 against clamp(x)^2 of the exact dot products, and the output against exact sums over those hidden codes.
    {
        std::vector<int32_t> at((size_t) NE + 1), tok((size_t) P), dst((size_t) P);
        std::vector<uint8_t> a(mx::act_bytes(R, LT)), h(mx::act_bytes(P, F));
        CHECK(cudaMemcpy(at.data(), b.bounds, at.size() * 4, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(tok.data(), b.tok, (size_t) P * 4, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(dst.data(), b.dst, (size_t) P * 4, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(a.data(), xq, a.size(), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(h.data(), b.xq_h, h.size(), cudaMemcpyDeviceToHost));
        const size_t a_scales = ((size_t) R * LT + 15) & ~(size_t) 15, h_scales = ((size_t) P * F + 15) & ~(size_t) 15;
        double h_abs = 0.0, h_rel = 0.0, o_abs = 0.0, o_rel = 0.0, o_val = 0.0;
        int checked = 0;
        for (int e = 0; e < NE; ++e)
            for (int i = at[e]; i < at[e + 1]; ++i) {
                if (i % 67 != 0) continue;
                ++checked;
                const uint8_t* wu = host.data() + (size_t) e * stride;
                const uint8_t* wd = wu + mat;
                const uint8_t* hc = h.data() + (size_t) i * F;
                const uint8_t* hs = h.data() + h_scales + (size_t) i * (F / 32);
                double mag = 0.0, block[32];
                for (int j = 0; j < F; j += 32) {
                    double amax = 0.0;
                    for (int k = 0; k < 32; ++k) {
                        const double x = dot_mxfp4(a.data() + (size_t) tok[i] * LT, a.data() + a_scales + (size_t) tok[i] * (LT / 32),
                                                   wu + (size_t) (j + k) * (LT / 32) * 17, LT, &mag);
                        const double c = std::max((double) g.clamp * std::tanh(x / g.clamp), 0.0);
                        block[k] = c * c, amax = std::max(amax, block[k]);
                    }
                    for (int k = 0; k < 32; ++k) {
                        const double got = e4m3(hc[j + k]) * ue8m0(hs[j / 32]);
                        const double err = std::fabs(got - block[k]);
                        h_abs = std::max(h_abs, err);
                        // of its block's largest: what the scale fits; a block of zeros has to come out as zeros
                        h_rel = std::max(h_rel, amax > 0.0 ? err / amax : err > 0.0 ? INFINITY : 0.0);
                    }
                }
                for (int r = 0; r < LT; ++r) {
                    const double want = dot_mxfp4(hc, hs, wd + (size_t) r * (F / 32) * 17, F, &mag);
                    const double err = std::fabs(whole[(size_t) dst[i] * LT + r] - want);
                    o_abs = std::max(o_abs, err);
                    o_rel = std::max(o_rel, mag > 0.0 ? err / mag : err > 0.0 ? INFINITY : 0.0);
                    if (want != 0.0) o_val = std::max(o_val, err / std::fabs(want));   // reported only: sums cancel
                }
            }
        // E4M3 rounds to 3 mantissa bits, so a hidden value is within 1/16 of its block's largest; the output is a float32
        // sum of exact terms, or below sm_100 of FP16 sums over 32 terms each
        constexpr double kOutTol = BASALT_CUDA_CC >= 100 ? 1e-5 : 1.5e-4;
        const bool ok = checked > 20 && h_rel <= 1.0 / 16 && o_rel <= kOutTol;
        std::printf("against double precision, %d pairs: hidden max abs %.3g, rel to block max %.3g; output max abs %.3g, "
                    "rel to the terms' magnitude %.3g, rel to the value %.3g: %s\n", checked, h_abs, h_rel, o_abs, o_rel, o_val, ok ? "OK" : "FAIL");
        failed += !ok;
    }
    // the whole-layer product's bits against those it was frozen at (FNV-1a); the
    // kernel is checked against double precision by moe_mxfp8_test, and every run below is checked against this one
    const auto frozen = [&](const char* what, uint64_t want) {
#if BASALT_CUDA_CC < 100
        uint64_t hash = 1469598103934665603ull;
        for (size_t i = 0; i < n_out * 4; ++i) hash = (hash ^ reinterpret_cast<const uint8_t*>(whole.data())[i]) * 1099511628211ull;
        std::printf("frozen hash, %s, %016llx: %s\n", what, (unsigned long long) hash, hash == want ? "identical" : "FAIL differs");
        failed += hash != want;
#endif
    };
    frozen("routes as drawn", 0xd51aa06086524600ull);
    // a row's bits do not depend on where it stands or on how many rows are beside it
    for (const auto& [first, n] : {std::pair<int, int>{0, 100}, {333, 200}, {699, 1}}) {
        void* xq_n = alloc<uint8_t>(mx::act_bytes(n, LT));
        mx::quantize_tokens(d_lat + (size_t) first * LT, n, LT, LT, xq_n, nullptr);
        if (cudaMemset(d_out, 0, n_out * 4) != cudaSuccess) return 1;
        expert_products(g, b, d_up, d_dn, xq_n, n, d_ids + (size_t) first * K, n, n * K, d_out, nullptr);
        sliced.resize((size_t) n * K * LT);
        CHECK(cudaMemcpy(sliced.data(), d_out, sliced.size() * 4, cudaMemcpyDeviceToHost));
        const bool same = std::memcmp(whole.data() + (size_t) first * K * LT, sliced.data(), sliced.size() * 4) == 0;
        std::printf("rows %d..%d alone: %s\n", first, first + n - 1, same ? "identical" : "FAIL differs");
        failed += !same;
        cudaFree(xq_n);
    }
    // The hidden rows counted from each range's first pair, in the front of a buffer too small for all the pairs (a pass of
    // several chunks): the caller sorts, reads the bounds back and cuts the experts into ranges whose pairs fit, and nothing
    // is written past the pairs given.
    std::vector<int32_t> bounds((size_t) NE + 1);
    const auto ranged = [&](int cap, const char* what) {
        const size_t given = mx::act_bytes(cap, F), held = mx::act_bytes(P, F);
        if (cudaMemset(d_out, 0, n_out * 4) != cudaSuccess || cudaMemset(b.xq_h, 0xA5, held) != cudaSuccess) return false;
        basalt::kernels::moe_sort(d_ids, R, K, NE, b.sort_scr, b.bounds, b.tok, b.dst, nullptr, nullptr);
        if (cudaMemcpy(bounds.data(), b.bounds, bounds.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        int ranges = 0;
        for (int e0 = 0, e1 = 0; e0 < NE; e0 = e1) {
            while (e1 < NE && bounds[(size_t) e1 + 1] - bounds[(size_t) e0] <= cap) ++e1;
            if (e1 == e0) return std::fprintf(stderr, "FAIL expert %d alone does not fit %d pairs\n", e0, cap), false;
            if (bounds[(size_t) e1] == bounds[(size_t) e0]) continue;
            expert_products(g, b, d_up, d_dn, xq, R, d_ids, R, cap, d_out, nullptr, colmajor, sectors, nullptr, e0, e1, true);
            ++ranges;
        }
        sliced.resize(n_out);
        std::vector<uint8_t> past(held - given);
        if (cudaMemcpy(sliced.data(), d_out, n_out * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(past.data(), (const uint8_t*) b.xq_h + given, past.size(), cudaMemcpyDeviceToHost) != cudaSuccess)
            return false;
        const bool same = std::memcmp(whole.data(), sliced.data(), n_out * 4) == 0;
        const bool inside = std::all_of(past.begin(), past.end(), [](uint8_t v) { return v == 0xA5; });
        std::printf("%s, %d ranges of at most %d pairs: %s\n", what, ranges, cap,
                    !inside ? "FAIL wrote past the pairs given" : same ? "identical" : "FAIL differs");
        failed += !same || !inside;
        return true;
    };
    const std::vector<int32_t> drawn = ids;
    for (const bool popular : {false, true}) {
        if (popular) {   // one expert chosen by every row, which alone fills a buffer of R pairs
            for (int r = 0; r < R; ++r) {
                bool has = false;
                for (int k = 0; k < K; ++k) has = has || ids[r * K + k] == 5;
                if (!has) ids[r * K] = 5;
            }
            CHECK(cudaMemcpy(d_ids, ids.data(), (size_t) P * 4, cudaMemcpyHostToDevice));
            if (!run({0, NE}, whole)) return std::fprintf(stderr, "the whole product failed\n"), 1;
            frozen("one expert in every row", 0xf033897657c28aecull);
        }
        for (const int cap : {R, 2 * R, P / 3}) {   // R: one expert's pairs at most
            if (!ranged(cap, popular ? "one expert in every row" : "routes as drawn")) return std::fprintf(stderr, "a ranged product failed\n"), 1;
            if (popular && bounds[6] - bounds[5] != R) return std::fprintf(stderr, "FAIL expert 5 has not every row\n"), 1;
        }
    }
    ids = drawn;
    CHECK(cudaMemcpy(d_ids, ids.data(), (size_t) P * 4, cudaMemcpyHostToDevice));
    for (const bool skewed : {false, true}) {
        if (skewed) {   // experts 5 and 70 on every row: many blocks of rows an expert, in two different slices
            for (int r = 0; r < R; ++r)
                for (int k = 0; k < K; ++k) {
                    int32_t& e = ids[r * K + k];
                    if (k < 2) e = k ? 70 : 5;
                    else if (e == 5 || e == 70) e = -1;
                }
            CHECK(cudaMemcpy(d_ids, ids.data(), (size_t) P * 4, cudaMemcpyHostToDevice));
        }
        std::vector<float> by_rows;   // the first layout's rows: the others hold the same weights
        for (const char* layout : {"rows", "columns", "sectors"}) {
            colmajor = !std::strcmp(layout, "columns"), sectors = !std::strcmp(layout, "sectors");
            // the down weights as the tier stores them in this layout: read as anything else, codes would pass for scales
            std::vector<uint8_t> stored = host;
            if (colmajor)
                for (int e = 0; e < NE; ++e) basalt::kernels::cpu::mxfp4_permute_down_colmajor(stored.data() + e * stride + mat, LT, F);
            CHECK(cudaMemcpy(blobs, stored.data(), stored.size(), cudaMemcpyHostToDevice));
            if (sectors) {
                std::vector<uint8_t*> planes(NE);
                for (int e = 0; e < NE; ++e) planes[e] = blobs + e * stride + mat;
                bool valid = false;
                if (!basalt::kernels::resident_mxfp4(planes.data(), NE, false, valid) || !valid)
                    return std::fprintf(stderr, "FAIL the down weights did not go into sectors\n"), 1;
            }
            if (!run({0, NE}, whole))
                return std::fprintf(stderr, "the whole product failed: %s\n", cudaGetErrorString(cudaGetLastError())), 1;
            size_t nonzero = 0;
            for (float v : whole) {
                if (!std::isfinite(v)) return std::fprintf(stderr, "FAIL the whole product wrote a value that is not finite\n"), 1;
                nonzero += v != 0.0f;
            }
            if (nonzero < n_out / 2)
                return std::fprintf(stderr, "FAIL the whole product wrote only %zu of %zu values\n", nonzero, n_out), 1;
            if (by_rows.empty()) by_rows = whole;
            const bool alike = std::memcmp(by_rows.data(), whole.data(), n_out * 4) == 0;
            std::printf("%s routes, down %s, against rows: %s\n", skewed ? "skewed" : "even", layout, alike ? "identical" : "FAIL differs");
            failed += !alike;
            if (!ranged(2 * R, layout)) return std::fprintf(stderr, "a ranged product failed\n"), 1;
            for (const std::vector<int>& cuts :
                 {std::vector<int>{0, 64, NE}, {0, 1, 2, 9, 40, 48, 95, NE}, {0, 17, 34, 51, 68, 85, NE}}) {
                if (!run(cuts, sliced)) return std::fprintf(stderr, "a sliced product failed\n"), 1;
                const bool same = std::memcmp(whole.data(), sliced.data(), n_out * 4) == 0;
                std::printf("%s routes, down %s, %zu slices: %s\n", skewed ? "skewed" : "even", layout, cuts.size() - 1,
                            same ? "identical" : "FAIL differs");
                failed += !same;
            }
        }
    }
    return failed ? 1 : 0;
}
