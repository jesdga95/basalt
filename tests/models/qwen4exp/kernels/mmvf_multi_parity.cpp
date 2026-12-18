// tests/models/qwen4exp/kernels/mmvf_multi_parity.cpp - the multi-token BF16 MMVF launches (one weight, and two weights as a
// pair) against one single-row bf16_gemv_fp32_mmvf call per output row and token, bitwise, over the window widths a batch
// window reaches; the widest windows' time per launch is printed.
//   mmvf_multi_parity [iters]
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
    for (const int n_in : {2048, 4096, 512, 3072, 768}) {
        for (const int n_out : {1, 3, 5, 32, 96, 97, 128, 144, 257, 512, 768, 2048, 3072}) {
            std::vector<uint16_t> w((size_t) n_out * n_in);
            for (auto& v : w) v = f2bf16(nd(rng) * 0.05f);
            std::vector<float> x((size_t) max_tok * n_in);
            for (auto& v : x) v = nd(rng);
            uint16_t* dw = dalloc<uint16_t>(w.size());
            float* dx = dalloc<float>(x.size());
            float *dy = dalloc<float>((size_t) max_tok * n_out), *dref = dalloc<float>((size_t) max_tok * n_out);
            ck(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "up w");
            ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "up x");
            for (int t = 0; t < max_tok; ++t) k::bf16_gemv_fp32_mmvf(dx + (size_t) t * n_in, dw, dref + (size_t) t * n_out, n_in, n_out, nullptr);
            const std::vector<float> ref = down(dref, (size_t) max_tok * n_out);
            for (const int n_tok : {1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 31, 32, 33, 64, 100, 240, 256}) {
                ck(cudaMemset(dy, 0, (size_t) max_tok * n_out * 4), "clr");
                k::bf16_gemv_fp32_mmvf_multi(dx, n_in, dw, dy, n_out, n_in, n_out, n_tok, nullptr);
                std::vector<float> got = down(dy, (size_t) max_tok * n_out);
                std::vector<float> want(ref.begin(), ref.begin() + (size_t) n_tok * n_out);
                got.resize(want.size());
                const size_t d = ndiff(got, want);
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
            if (n_in == 3072 || n_in == 768) {   // the single-row kernel's own error against a double-precision sum (the multi launches equal it bit for bit)
                const std::vector<float> r16(ref.begin(), ref.begin() + (size_t) 16 * n_out);
                double worst = 0, big = 0;
                for (int t = 0; t < 16; ++t)
                    for (int o = 0; o < n_out; ++o) {
                        double d = 0;
                        for (int i = 0; i < n_in; ++i) {
                            uint32_t u = (uint32_t) w[(size_t) o * n_in + i] << 16;
                            float wf; std::memcpy(&wf, &u, 4);
                            d += (double) wf * (double) x[(size_t) t * n_in + i];
                        }
                        worst = std::max(worst, std::fabs(d - (double) r16[(size_t) t * n_out + o]));
                        big = std::max(big, std::fabs(d));
                    }
                std::printf("vs double n_in %d n_out %d (16 tokens): max abs diff %.3g, max |y| %.3g\n", n_in, n_out, worst, big);
            }
            if ((n_in == 2048 && (n_out == 128 || n_out == 257 || n_out == 512)) || (n_in == 3072 && (n_out == 96 || n_out == 144 || n_out == 768)) || (n_in == 768 && (n_out == 96 || n_out == 3072))) {
                cudaEvent_t a, b;
                cudaEventCreate(&a); cudaEventCreate(&b);
                for (const int n_tok : {9, 12, 16, 32, 64, 110, 240}) {
                    cudaEventRecord(a);
                    for (int i = 0; i < iters; ++i) k::bf16_gemv_fp32_mmvf_multi(dx, n_in, dw, dy, n_out, n_in, n_out, n_tok, nullptr);
                    cudaEventRecord(b);
                    cudaEventSynchronize(b);
                    float ms = 0;
                    cudaEventElapsedTime(&ms, a, b);
                    std::printf("multi n_in %d n_out %d n_tok %d: %.1f us\n", n_in, n_out, n_tok, 1000.0 * ms / iters);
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
            }
            cudaFree(dw); cudaFree(dx); cudaFree(dy); cudaFree(dref);
        }
    }
    std::printf(bad ? "FAILED\n" : "PASSED\n");
    return bad ? 1 : 0;
}
