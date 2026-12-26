// tests/kernels/mmvf_multi_parity.cpp - the multi-token BF16 MMVF launches (one weight, and two weights as a
// pair) against one single-row bf16_gemv_fp32_mmvf call per output row and token, bitwise, over the window widths a batch
// window reaches; the widest windows' time per launch is printed.
//   mmvf_multi_parity [iters]
#include "basalt/core/pinned.hpp"
#include "basalt/kernels/bf16_gemv.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
uint16_t f2bf16(float f) { uint32_t u; std::memcpy(&u, &f, 4); return uint16_t(u >> 16); }
template <typename T> std::vector<T> down(const T* d, size_t n) {
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}
size_t ndiff(const std::vector<float>& a, const std::vector<float>& b) {
    size_t c = 0;
    for (size_t i = 0; i < a.size(); ++i) c += std::memcmp(&a[i], &b[i], 4) != 0;
    return c;
}
}  // namespace

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 50;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int max_tok = 256;
    int bad = 0;
    for (const int n_in : {2048, 4096, 512, 3072, 768, 64, 128, 192, 256, 320, 384, 448, 5632, 1536}) {
        const bool latent = n_in == 3072 || n_in == 768;
        // Mistral 5 Flash's: the latent down projection, the decay and indexer key rows from the 5632-wide residual,
        // and the latent up projection
        const bool flash = n_in == 5632 || n_in == 1536;
        std::vector<int> outputs = {32, 128, 257, 512, 2048};
        if (latent) outputs = {3072 * 768 / n_in};
        if (flash) outputs = n_in == 5632 ? std::vector<int>{1536, 160, 144} : std::vector<int>{5632};
        if (n_in < 512) outputs = {257};   // cover every block size, also across an unaligned pair
        for (const int n_out : outputs) {
            std::mt19937 samples(31);
            auto sample = [&] { return ((int) (samples() >> 8) - 8388608) / 8388608.f; };
            std::vector<uint16_t> w((size_t) n_out * n_in);
            for (auto& v : w) v = f2bf16(latent ? sample() / 32.f : nd(rng) * 0.05f);
            std::vector<float> x((size_t) max_tok * n_in);
            for (auto& v : x) v = latent ? sample() : nd(rng);
            uint16_t* dw = dalloc<uint16_t>(w.size());
            float* dx = dalloc<float>(x.size());
            float *dy = dalloc<float>((size_t) max_tok * n_out), *dref = dalloc<float>((size_t) max_tok * n_out);
            ck(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "up w");
            ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "up x");
            for (int t = 0; t < max_tok; ++t) k::bf16_gemv_fp32_mmvf(dx + (size_t) t * n_in, dw, dref + (size_t) t * n_out, n_in, n_out, nullptr);
            const std::vector<float> ref = down(dref, (size_t) max_tok * n_out);
            if (latent) {   // Decay and indexer widths, an odd last row, and non-contiguous tokens.
                for (int rows : {95, 96, 144, n_out}) {
                    const int stride = rows + 1;
                    for (int nt : {2, 3, 4}) {
                        std::vector<float> want((size_t) nt * stride);
                        for (int t = 0; t < nt; ++t)
                            std::copy_n(ref.data() + (size_t) (2 * t + 1) * n_out, rows, want.data() + (size_t) t * stride);
                        ck(cudaMemset(dy, 0, want.size() * sizeof(float)), "clear padded output");
                        k::bf16_gemv_fp32_mmvf_multi(dx + n_in, 2 * n_in, dw, dy, stride, n_in, rows, nt, nullptr);
                        if (ndiff(down(dy, want.size()), want)) {
                            std::printf("strided MMVF %d x %d T%d differs\n", n_in, rows, nt);
                            ++bad;
                        }
                    }
                }
            }
            for (const int n_tok : {1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 31, 32, 33, 64, 100, 240, 256}) {
                ck(cudaMemset(dy, 0, (size_t) max_tok * n_out * 4), "clr");
                k::bf16_gemv_fp32_mmvf_multi(dx, n_in, dw, dy, n_out, n_in, n_out, n_tok, nullptr);
                std::vector<float> got = down(dy, (size_t) max_tok * n_out);
                std::vector<float> want(ref.begin(), ref.begin() + (size_t) n_tok * n_out);
                got.resize(want.size());
                const size_t d = ndiff(got, want);
                if ((latent || flash) && n_tok == 4) {
                    double max_abs = 0., max_rel = 0.;
                    for (int t = 0; t < n_tok; ++t) {
                        for (int r = 0; r < n_out; ++r) {
                            double sum = 0.;
                            for (int i = 0; i < n_in; ++i) {
                                const uint32_t u = (uint32_t) w[(size_t) r * n_in + i] << 16;
                                float weight;
                                std::memcpy(&weight, &u, 4);
                                sum += (double) weight * x[t * n_in + i];
                            }
                            const double err = std::abs(sum - got[t * n_out + r]);
                            max_abs = std::max(max_abs, err);
                            if (sum != 0.) max_rel = std::max(max_rel, err / std::abs(sum));
                        }
                    }
                    const uint64_t h = basalt::core::fnv1a64(reinterpret_cast<const uint8_t*>(got.data()), n_tok * n_out * 4);
                    std::printf("MMVF %d x %d vs FP64: max abs %.3e relative %.3e hash %016llx\n", n_in, n_out, max_abs, max_rel,
                                (unsigned long long) h);
                    const uint64_t expected = n_in == 3072 ? 0x94d6b4fb9ec54bb3ull : 0x21aa44d4ae545ab8ull;
                    if (max_abs > (flash ? 1.e-4 : 1.e-5) || (latent && h != expected)) ++bad;
                }
                if (d) { std::printf("multi n_in %d n_out %d n_tok %d: %zu outputs differ\n", n_in, n_out, n_tok, d); ++bad; }
                if (n_out >= 2) {   // the same weight as two halves of a pair (plus 256+1 and unaligned 127+130 on 257)
                    std::vector<int> splits = {n_out / 2};
                    if (n_out == 257) { splits.push_back(256); splits.push_back(127); }
                    for (const int n0 : splits) {
                        const int n1 = n_out - n0;
                        float *y0 = dalloc<float>((size_t) max_tok * n0), *y1 = dalloc<float>((size_t) max_tok * n1);
                        k::bf16_gemv_fp32_mmvf_pair(dx, n_in, dw, y0, n0, n0, dw + (size_t) n0 * n_in, y1, n1, n1, n_in, n_tok, nullptr);
                        const std::vector<float> g0 = down(y0, (size_t) n_tok * n0), g1 = down(y1, (size_t) n_tok * n1);
                        size_t dp = 0;
                        for (int t = 0; t < n_tok; ++t) {
                            dp += std::memcmp(&g0[(size_t) t * n0], &ref[(size_t) t * n_out], (size_t) n0 * 4) != 0;
                            dp += std::memcmp(&g1[(size_t) t * n1], &ref[(size_t) t * n_out + n0], (size_t) n1 * 4) != 0;
                        }
                        if (dp) { std::printf("pair n_in %d n0 %d n1 %d n_tok %d: %zu rows differ\n", n_in, n0, n1, n_tok, dp); ++bad; }
                        cudaFree(y0); cudaFree(y1);
                    }
                }
            }
            if (latent || (n_in == 2048 && (n_out == 128 || n_out == 257 || n_out == 512))) {
                cudaEvent_t a, b;
                cudaEventCreate(&a); cudaEventCreate(&b);
                const auto timings = latent ? std::vector<int>{2, 4, 8, 16, 32, 64} : std::vector<int>{64, 110, 240};
                for (const int n_tok : timings) {
                    cudaEventRecord(a);
                    for (int i = 0; i < iters; ++i) k::bf16_gemv_fp32_mmvf_multi(dx, n_in, dw, dy, n_out, n_in, n_out, n_tok, nullptr);
                    cudaEventRecord(b);
                    cudaEventSynchronize(b);
                    float ms = 0;
                    cudaEventElapsedTime(&ms, a, b);
                    std::printf("multi n_in %d n_out %d n_tok %d: %.3f us %.1f GB/s\n", n_in, n_out, n_tok, 1000.0 * ms / iters,
                                (2.0 * n_in * n_out + 4.0 * n_tok * (n_in + n_out)) * iters / (ms * 1.e6));
                    if (n_out == 257) {
                        const int n0 = 256, n1 = 1;
                        float *y0 = dalloc<float>((size_t) max_tok * n0), *y1 = dalloc<float>((size_t) max_tok * n1);
                        cudaEventRecord(a);
                        for (int i = 0; i < iters; ++i)
                            k::bf16_gemv_fp32_mmvf_pair(dx, n_in, dw, y0, n0, n0, dw + (size_t) n0 * n_in, y1, n1, n1, n_in, n_tok, nullptr);
                        cudaEventRecord(b);
                        cudaEventSynchronize(b);
                        cudaEventElapsedTime(&ms, a, b);
                        std::printf("pair  n_in %d n0 256 n1 1 n_tok %d: %.1f us\n", n_in, n_tok, 1000.0 * ms / iters);
                        cudaFree(y0); cudaFree(y1);
                    }
                }
                cudaEventDestroy(a);
                cudaEventDestroy(b);
            }
            if (flash) {   // L2 cold: a decode window's projection reads weights no earlier launch left in L2
                const size_t fb = (size_t) 256 << 20;
                uint8_t* flush = dalloc<uint8_t>(fb);
                cudaEvent_t a, b;
                cudaEventCreate(&a); cudaEventCreate(&b);
                const std::vector<int> cold_tok = n_in == 5632 ? std::vector<int>{1, 2, 3, 4, 5, 6, 8, 9, 16}
                                                               : std::vector<int>{1, 2, 3, 4, 5, 8, 9, 16, 32};
                for (const int n_tok : cold_tok) {
                    std::vector<float> t;
                    for (int i = 0; i < 17; ++i) {
                        ck(cudaMemset(flush, i, fb), "flush");
                        cudaEventRecord(a);
                        k::bf16_gemv_fp32_mmvf_multi(dx, n_in, dw, dy, n_out, n_in, n_out, n_tok, nullptr);
                        cudaEventRecord(b);
                        cudaEventSynchronize(b);
                        float ms = 0;
                        cudaEventElapsedTime(&ms, a, b);
                        if (i >= 2) t.push_back(1000.0 * ms);
                    }
                    std::sort(t.begin(), t.end());
                    const double us = t[t.size() / 2];
                    std::printf("cold multi n_in %d n_out %d n_tok %d: %.2f us %.1f GB/s of weights\n", n_in, n_out, n_tok, us,
                                2.0 * n_in * n_out / (us * 1.e3));
                }
                cudaEventDestroy(a);
                cudaEventDestroy(b);
                cudaFree(flush);
            }
            cudaFree(dw); cudaFree(dx); cudaFree(dy); cudaFree(dref);
        }
    }
    std::printf(bad ? "FAILED\n" : "PASSED\n");
    return bad ? 1 : 0;
}
