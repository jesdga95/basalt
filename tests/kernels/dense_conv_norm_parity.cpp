// tests/kernels/dense_conv_norm_parity.cpp - dyn_conv2_add_norm_pack (basalt/kernels/dense_ops.hpp) bit for bit against
// dyn_conv2_add, rms_norm_rows and to_bf16 one after the other, over segments, block lengths, the first normed row and three
// widths; then the time of both.  Exit 77 without a GPU.
#include "basalt/kernels/dense_ops.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

std::mt19937 rng(11);
std::normal_distribution<float> nd(0.f, 1.f);
cudaStream_t S;
int fails = 0;

template <class T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    cudaMalloc(&d, h.size() * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaStreamSynchronize(S);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
std::vector<float> randn(size_t n, float sd = 1.f) {
    std::vector<float> v(n);
    for (auto& x : v) x = sd * nd(rng);
    return v;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) return 77;
    cudaStreamCreate(&S);
    {   // dyn_conv2_add_norm_pack: bitwise vs dyn_conv2_add + rms_norm_rows + to_bf16 across segments, row0, and widths
        int bad = 0, cases = 0;
        for (const int Hc : {2048, 5120, 9216})
            for (const int ns : {1, 4, 8})
                for (const int Bc : {2, 8, 16})
                    for (const int r0 : {0, 1}) {
                        if (Hc > 2048 && (ns != 4 || Bc != 8)) continue;
                        const int Gc = 16, grp = Hc / Gc, LD = 4 * grp, Tc = ns * Bc, Tn = Tc - r0;
                        if (Tn <= 0) continue;
                        auto x = randn((size_t) Tc * Hc), d = randn((size_t) Tc * LD, 0.3f), b = randn(2 * (size_t) Hc, 0.5f);
                        auto r = randn((size_t) Tc * Hc), w = randn((size_t) Hc, 0.2f);
                        for (auto& v : w) v += 1.0f;
                        basalt::kernels::WindowSegs sg; sg.n = ns;
                        for (int i = 0; i <= ns; ++i) sg.row0[i] = i * Bc;
                        float *dx = up(x), *dd = up(d), *db = up(b), *dw = up(w), *dr0 = up(r), *dr1 = up(r), *dxn0 = nullptr, *dxn1 = nullptr;
                        uint16_t *do0 = nullptr, *do1 = nullptr;
                        cudaMalloc(&dxn0, (size_t) Tn * Hc * 4); cudaMalloc(&dxn1, (size_t) Tn * Hc * 4);
                        cudaMalloc(&do0, (size_t) Tn * Hc * 2);  cudaMalloc(&do1, (size_t) Tn * Hc * 2);
                        basalt::kernels::dyn_conv2_add(dx, dd + 2 * grp, LD, db, dr0, Tc, Hc, Gc, S, &sg);
                        basalt::kernels::rms_norm_rows(dr0 + (size_t) r0 * Hc, dw, dxn0, Tn, Hc, 1e-6f, S);
                        basalt::kernels::to_bf16(dxn0, do0, (int64_t) Tn * Hc, S);
                        basalt::kernels::dyn_conv2_add_norm_pack(dx, dd + 2 * grp, LD, db, dr1, dw, 1e-6f, do1, dxn1, Tc, Hc, Gc, r0, S, &sg);
                        auto hr0 = down(dr0, r.size()), hr1 = down(dr1, r.size());
                        auto hn0 = down(dxn0, (size_t) Tn * Hc), hn1 = down(dxn1, (size_t) Tn * Hc);
                        auto ho0 = down(do0, (size_t) Tn * Hc), ho1 = down(do1, (size_t) Tn * Hc);
                        const bool eq = std::memcmp(hr0.data(), hr1.data(), r.size() * 4) == 0 &&
                                        std::memcmp(hn0.data(), hn1.data(), hn0.size() * 4) == 0 &&
                                        std::memcmp(ho0.data(), ho1.data(), ho0.size() * 2) == 0;
                        if (!eq) { std::printf("FAIL dyn_conv2_add_norm_pack H=%d ns=%d B=%d r0=%d\n", Hc, ns, Bc, r0); ++bad; }
                        ++cases;
                        cudaFree(dx); cudaFree(dd); cudaFree(db); cudaFree(dw); cudaFree(dr0); cudaFree(dr1);
                        cudaFree(dxn0); cudaFree(dxn1); cudaFree(do0); cudaFree(do1);
                    }
        std::printf("dyn_conv2_add_norm_pack bitwise cases differing: %d of %d\n", bad, cases);
        if (bad) ++fails;
        for (const int Tc : {8, 320}) {   // microbench at solo (T=8) and batch (T=320) shapes
            const int Hc = 2048, Gc = 16, grp = Hc / Gc, LD = 4 * grp;
            auto x = randn((size_t) Tc * Hc), d = randn((size_t) Tc * LD, 0.3f), b = randn(2 * (size_t) Hc, 0.5f);
            auto r = randn((size_t) Tc * Hc), w = randn((size_t) Hc, 0.2f);
            float *dx = up(x), *dd = up(d), *db = up(b), *dw = up(w), *dr = up(r), *dxn = nullptr;
            uint16_t* do16 = nullptr;
            cudaMalloc(&dxn, (size_t) Tc * Hc * 4); cudaMalloc(&do16, (size_t) Tc * Hc * 2);
            basalt::kernels::WindowSegs sg; sg.n = 1; sg.row0[1] = Tc;
            cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
            for (int pass = 0; pass < 2; ++pass) {
                for (int i = -5; i < 200; ++i) {
                    if (i == 0) cudaEventRecord(e0, S);
                    if (pass == 0) {
                        basalt::kernels::dyn_conv2_add(dx, dd + 2 * grp, LD, db, dr, Tc, Hc, Gc, S, &sg);
                        basalt::kernels::rms_norm_rows(dr, dw, dxn, Tc, Hc, 1e-6f, S);
                        basalt::kernels::to_bf16(dxn, do16, (int64_t) Tc * Hc, S);
                    } else {
                        basalt::kernels::dyn_conv2_add_norm_pack(dx, dd + 2 * grp, LD, db, dr, dw, 1e-6f, do16, dxn, Tc, Hc, Gc, 0, S, &sg);
                    }
                }
                cudaEventRecord(e1, S); cudaEventSynchronize(e1);
                float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
                std::printf("  bench T=%d %s: %.2f us\n", Tc, pass ? "dyn_conv2_add_norm_pack" : "dyn_conv2_add+rms+bf16", 1e3 * ms / 200);
            }
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            cudaFree(dx); cudaFree(dd); cudaFree(db); cudaFree(dw); cudaFree(dr); cudaFree(dxn); cudaFree(do16);
        }
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        std::printf("cuda: %s\n", cudaGetErrorString(e));
        ++fails;
    }
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
