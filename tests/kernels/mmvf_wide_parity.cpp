// tests/kernels/mmvf_wide_parity.cpp - the wide-window BF16 products of a Mistral 5 batch window (the latent down and up
// projections, the DeltaProduct decays and betas, the indexer keys' weights, and the router's gate) over every tile choice,
// bitwise against the single-row kernel (the router: its row-at-a-time kernel, a token at a time), for the window widths a
// batch window reaches; with --bench the time per call of each choice, cold weights.
//   mmvf_wide_parity [--bench]
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
uint16_t f2bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return uint16_t(u >> 16);
}
std::vector<float> down(const float* d, size_t n) {
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<float> h(n);
    ck(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost), "down");
    return h;
}
size_t ndiff(const std::vector<float>& a, const std::vector<float>& b, size_t n) {
    size_t c = 0;
    for (size_t i = 0; i < n; ++i) c += std::memcmp(&a[i], &b[i], 4) != 0;
    return c;
}

struct Shape {
    const char* name;
    int n_in, n_out;
    int per_window;   // calls a 64-row window makes
};
constexpr int kMaxTok = 128;
const Shape kShapes[] = {{"lat_down", 3072, 768, 28}, {"lat_up", 768, 3072, 28}, {"gdp_ab", 3072, 96, 32}, {"idx_kw", 3072, 144, 8}};
const int kToks[] = {9, 12, 16, 17, 24, 31, 32, 33, 40, 48, 56, 63, 64, 65, 100, 128};
const int kRbs[] = {-1, 0, 8, 16, 32};
const int kBlocks[] = {0, -1, 8, 16, 32, 64, 128};

std::vector<uint16_t> bf16_weights(size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 0.05f);
    std::vector<uint16_t> w(n);
    for (auto& v : w) v = f2bf16(nd(rng));
    return w;
}
std::vector<float> acts(size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(n);
    for (auto& v : x) v = nd(rng);
    return x;
}

// microsecond per call over `calls` launches that walk `copies` copies of the weights (more bytes than the L2 holds)
template <typename F>
double time_us(F launch, int copies) {
    k::PdlScope pdl(true, false);
    for (int i = 0; i < 3; ++i) launch(i % copies);
    ck(cudaDeviceSynchronize(), "warm");
    double best = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
        cudaEvent_t a, b;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        const int calls = copies * 2;
        cudaEventRecord(a);
        for (int i = 0; i < calls; ++i) launch(i % copies);
        cudaEventRecord(b);
        ck(cudaEventSynchronize(b), "time");
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        best = std::min(best, (double) ms * 1e3 / calls);
        cudaEventDestroy(a);
        cudaEventDestroy(b);
    }
    return best;
}
}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    int bad = 0;
    float* dx = nullptr;
    // ---- the GEMV shapes
    for (const Shape& s : kShapes) {
        const auto w = bf16_weights((size_t) s.n_out * s.n_in, 11);
        const auto x = acts((size_t) kMaxTok * s.n_in, 12);
        uint16_t* dw = dalloc<uint16_t>(w.size());
        dx = dalloc<float>(x.size());
        float *dy = dalloc<float>((size_t) kMaxTok * (s.n_out + 32)), *dref = dalloc<float>((size_t) kMaxTok * s.n_out);
        ck(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "up w");
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "up x");
        for (int t = 0; t < kMaxTok; ++t)
            k::bf16_gemv_fp32_mmvf(dx + (size_t) t * s.n_in, dw, dref + (size_t) t * s.n_out, s.n_in, s.n_out, nullptr);
        const auto ref = down(dref, (size_t) kMaxTok * s.n_out);
        size_t checks = 0, diffs = 0;
        for (const int n_tok : kToks)
            for (const int rb : kRbs) {
                ck(cudaMemset(dy, 0, (size_t) kMaxTok * s.n_out * 4), "clr");
                k::bf16_gemv_fp32_mmvf_multi_rb(dx, s.n_in, dw, dy, s.n_out, s.n_in, s.n_out, n_tok, rb, nullptr);
                const auto got = down(dy, (size_t) kMaxTok * s.n_out);
                const size_t d = ndiff(got, ref, (size_t) n_tok * s.n_out);
                // the rows past the window stay untouched (zero)
                size_t over = 0;
                for (size_t i = (size_t) n_tok * s.n_out; i < got.size(); ++i) over += got[i] != 0.f;
                checks += (size_t) n_tok * s.n_out;
                diffs += d + over;
                if (d || over) {
                    std::printf("FAIL %s n_tok %d rb %d: %zu outputs differ, %zu written past the window\n", s.name, n_tok, rb, d, over);
                    ++bad;
                }
            }
        // an output row stride wider than the output (a prompt slice's call): the gaps between rows and the rows past the window stay untouched
        size_t scheck = 0, sdiff = 0;
        for (const int pad : {7, 32})
            for (const int n_tok : kToks)
                for (const int rb : kRbs) {
                    const int64_t ldy = s.n_out + pad;
                    const size_t total = (size_t) kMaxTok * (size_t) ldy;
                    ck(cudaMemset(dy, 0, total * 4), "clr");
                    k::bf16_gemv_fp32_mmvf_multi_rb(dx, s.n_in, dw, dy, ldy, s.n_in, s.n_out, n_tok, rb, nullptr);
                    const auto got = down(dy, total);
                    size_t d = 0;
                    for (size_t i = 0; i < total; ++i) {
                        const size_t t = i / (size_t) ldy, c = i % (size_t) ldy;
                        const bool in = t < (size_t) n_tok && c < (size_t) s.n_out;
                        d += in ? std::memcmp(&got[i], &ref[t * (size_t) s.n_out + c], 4) != 0 : got[i] != 0.f;
                    }
                    scheck += (size_t) n_tok * s.n_out;
                    sdiff += d;
                    if (d) {
                        std::printf("FAIL %s strided n_tok %d rb %d stride %lld: %zu outputs differ or land outside the window\n", s.name, n_tok, rb,
                                    (long long) ldy, d);
                        ++bad;
                    }
                }
        std::printf("%-8s %4d x %-4d: %zu outputs with an output row stride of n_out + 7 and n_out + 32, %zu differ or land outside the window\n",
                    s.name, s.n_out, s.n_in, scheck, sdiff);
        std::printf("%-8s %4d x %-4d: %zu outputs over %zu windows x %zu tile choices, %zu differ from the single-row kernel\n", s.name,
                    s.n_out, s.n_in, checks, sizeof(kToks) / sizeof(int), sizeof(kRbs) / sizeof(int), diffs);
        cudaFree(dw);
        cudaFree(dx);
        cudaFree(dy);
        cudaFree(dref);
    }
    // ---- the router's BF16 gate, 512 experts x 3072 and x 5120
    for (const int E : {3072, 5120}) {
        constexpr int NE = 512;
        k::RouterArgs a;
        a.n_expert = NE;
        a.n_embd = E;
        a.k = 10;
        const auto w = bf16_weights((size_t) NE * E, 21);
        const auto x = acts((size_t) kMaxTok * E, 22);
        uint16_t* dw = dalloc<uint16_t>(w.size());
        dx = dalloc<float>(x.size());
        float *dl = dalloc<float>((size_t) kMaxTok * NE), *dref = dalloc<float>((size_t) kMaxTok * NE);
        ck(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "up w");
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "up x");
        for (int t = 0; t < kMaxTok; ++t) k::router_logits_bf16(dx + (size_t) t * E, dw, 1, a, dref + (size_t) t * NE, nullptr);
        const auto ref = down(dref, (size_t) kMaxTok * NE);
        size_t checks = 0, diffs = 0;
        for (const int n_tok : kToks)
            for (const int blocks : kBlocks) {
                ck(cudaMemset(dl, 0, (size_t) kMaxTok * NE * 4), "clr");
                k::router_logits_bf16_blocks(dx, dw, n_tok, a, dl, blocks, nullptr);
                const auto got = down(dl, (size_t) kMaxTok * NE);
                const size_t d = ndiff(got, ref, (size_t) n_tok * NE);
                checks += (size_t) n_tok * NE;
                diffs += d;
                if (d) {
                    std::printf("FAIL router n_tok %d blocks %d: %zu logits differ\n", n_tok, blocks, d);
                    ++bad;
                }
            }
        std::printf("router   %4d x %-4d: %zu logits over %zu windows x %zu block counts, %zu differ from the row-at-a-time kernel\n", NE, E,
                    checks, sizeof(kToks) / sizeof(int), sizeof(kBlocks) / sizeof(int), diffs);
        cudaFree(dw);
        cudaFree(dx);
        cudaFree(dl);
        cudaFree(dref);
    }
    if (bad) {
        std::printf("mmvf_wide_parity: %d FAILED\n", bad);
        return 1;
    }
    if (bench) {
        // cold weights: copies of each matrix walk more than the L2's bytes
        std::printf("\ntime per call in us, weights cold (PDL scope), the tile choices of each product at each window width\n");
        double saved_ms = 0, saved32_ms = 0;
        for (int which = 0; which < 5; ++which) {
            const bool router = which == 4;
            const Shape s = router ? Shape{"router", 3072, 512, 28} : kShapes[which];
            const size_t wbytes = (size_t) s.n_out * s.n_in * 2;
            const int copies = (int) std::max<size_t>(8, ((size_t) 200 << 20) / wbytes);
            std::vector<uint16_t*> dws;
            const auto w = bf16_weights((size_t) s.n_out * s.n_in, 31);
            for (int c = 0; c < copies; ++c) {
                dws.push_back(dalloc<uint16_t>(w.size()));
                ck(cudaMemcpy(dws.back(), w.data(), wbytes, cudaMemcpyHostToDevice), "up w");
            }
            const auto x = acts((size_t) kMaxTok * s.n_in, 32);
            float* bx = dalloc<float>(x.size());
            ck(cudaMemcpy(bx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "up x");
            float* by = dalloc<float>((size_t) kMaxTok * std::max(s.n_out, 512));
            k::RouterArgs a;
            a.n_expert = 512;
            a.n_embd = 3072;
            a.k = 10;
            for (const int m : {9, 12, 16, 17, 24, 32, 48, 64}) {
                double base = 0, best = 1e30, shipped = 0;
                int best_v = 0;
                std::printf("%-8s %4d x %-4d M=%2d:", s.name, s.n_out, s.n_in, m);
                const std::vector<int>& vs = router ? std::vector<int>(std::begin(kBlocks), std::end(kBlocks)) : std::vector<int>(std::begin(kRbs), std::end(kRbs));
                for (const int v : vs) {
                    const double us = time_us(
                        [&](int c) {
                            if (router) k::router_logits_bf16_blocks(bx, dws[c], m, a, by, v, nullptr);
                            else k::bf16_gemv_fp32_mmvf_multi_rb(bx, s.n_in, dws[c], by, s.n_out, s.n_in, s.n_out, m, v, nullptr);
                        },
                        copies);
                    const char* label = router ? (v == 0 ? "default" : v < 0 ? "row" : "xreg") : (v == -1 ? "auto" : v == 0 ? "tiled" : "xs");
                    std::printf("  %s%s%s %.1f", label, (router ? v > 0 : v > 0) ? std::to_string(v).c_str() : "", "", us);
                    // the old choice: the router's row-at-a-time kernel (the 8-block register-cached one from 64 tokens), the tiled GEMV
                    if (router ? v == (m >= 64 ? 8 : -1) : v == 0) base = us;
                    if (router ? v == 0 : v == -1) shipped = us;
                    if (us < best) best = us, best_v = v;
                }
                std::printf("   | old %.1f shipped %.1f (%+.0f%%) best %.1f (%+.0f%%, choice %d)\n", base, shipped, 100.0 * (shipped / base - 1.0), best,
                            100.0 * (best / base - 1.0), best_v);
                if (m == 64) saved_ms += (base - shipped) * s.per_window / 1e3;
                if (m == 32) saved32_ms += (base - shipped) * s.per_window / 1e3;
            }
            for (auto p : dws) cudaFree(p);
            cudaFree(bx);
            cudaFree(by);
        }
        std::printf("\nsaved per window with the shipped choices: %.3f ms at 64 rows, %.3f ms at 32 rows (calls per window: lat_down 28, "
                    "lat_up 28, gdp_ab 32, idx_kw 8, router 28)\n", saved_ms, saved32_ms);
    }
    std::printf("mmvf_wide_parity: all passed\n");
    return 0;
}
