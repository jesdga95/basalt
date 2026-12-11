// tests/models/nemotronh/kernels/bench.cpp - the nemotronh kernels' own cost: microseconds per call and the GB/s over
// the bytes each call must move, at Nemotron 3 Super's geometry, decode-sized (one token) and window-sized (eight).
// Not a correctness test - nemotronh_ops_parity is that.
#include "models/nemotronh/kernels/ops.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

namespace {

float* d_alloc(size_t bytes) {
    void* p = nullptr;
    const cudaError_t err = cudaMalloc(&p, bytes);
    if (err != cudaSuccess) {
        std::printf("FAIL: cudaMalloc %zu bytes: %s\n", bytes, cudaGetErrorString(err));
        std::exit(1);
    }
    return (float*) p;
}

/// `f` once to warm the path, then `iters` times between two events: the µs one call costs. A device error is
/// sticky and poisons everything after it, so a run that hits one stops where it is rather than print numbers
/// that are not measurements.
double microseconds_per_call(const std::function<void()>& f, int iters) {
    f();
    const cudaError_t warm = cudaDeviceSynchronize();
    if (warm != cudaSuccess) {
        std::printf("FAIL: the warm call runs: %s\n", cudaGetErrorString(warm));
        std::exit(1);
    }
    cudaEvent_t a = nullptr, b = nullptr;
    cudaError_t ev = cudaEventCreate(&a);
    if (ev == cudaSuccess) ev = cudaEventCreate(&b);
    if (ev != cudaSuccess) {
        std::printf("FAIL: events: %s\n", cudaGetErrorString(ev));
        std::exit(1);
    }
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i) f();
    cudaEventRecord(b);
    const cudaError_t done = cudaEventSynchronize(b);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    if (done != cudaSuccess) {
        std::printf("FAIL: the timed calls run: %s\n", cudaGetErrorString(done));
        std::exit(1);
    }
    return (double) ms * 1000.0 / (double) iters;
}

void report(const char* name, const char* shape, double us, double bytes) {
    std::printf("%-16s %-22s %8.1f us/call  %7.1f GB/s  (%.2f MiB moved)\n", name, shape, us,
                bytes / (us * 1000.0), bytes / (1024.0 * 1024.0));
}

}  // namespace

int main() {
    // the engine kernels are built for the engine's own architecture: take the first card that runs them, and skip
    // where there is none rather than fail a build that has no such card attached
    int n_gpus = 0;
    if (cudaGetDeviceCount(&n_gpus) != cudaSuccess) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    bool have = false;
    for (int d = 0; d < n_gpus; ++d) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) continue;
        if (prop.major == 12 && cudaSetDevice(d) == cudaSuccess) {
            have = true;
            break;
        }
    }
    if (!have) {
        std::printf("SKIP: no device the engine kernels are built for\n");
        return 77;
    }

    namespace n = basalt::models::nemotronh;
    // Nemotron 3 Super: Mamba-2 128 heads x 64 x state 128 in 8 groups, conv 4 over 10240 channels, attention 32 heads
    // over 2 KV heads of 128, MoE top-22 on a 1024-wide latent
    constexpr int H = 128, P = 64, G = 8, N = 128, I = H * P, CD = I + 2 * G * N, K = 4, R = 2 * I + 2 * G * N + H;
    constexpr int NH = 32, NKV = 2, HD = 128, W = 1024, TOPK = 22;
    constexpr int kIters = 200;
    for (int T : {1, 8}) {
        char shape[48];
        float* zx = d_alloc((size_t) T * R * 4);
        float* xbc = d_alloc((size_t) T * CD * 4);
        float* hist = d_alloc((size_t) (K - 1) * CD * 4);
        float* cw = d_alloc((size_t) CD * K * 4);
        float* cb = d_alloc((size_t) CD * 4);
        float* state = d_alloc((size_t) H * P * N * 4);
        float* y = d_alloc((size_t) T * I * 4);
        float* yn = d_alloc((size_t) T * I * 4);
        float* hv = d_alloc((size_t) H * 4 * 3);
        float* nw = d_alloc((size_t) I * 4);
        cudaMemset(zx, 0, (size_t) T * R * 4);
        cudaMemset(hv, 0, (size_t) H * 12);
        cudaMemset(state, 0, (size_t) H * P * N * 4);
        std::snprintf(shape, sizeof shape, "%d tok x 10240, k 4", T);
        double us = microseconds_per_call([&] { n::mamba_conv(zx + I, R, cw, cb, hist, xbc, T, CD, K, 0); }, kIters);
        report("mamba_conv", shape, us, ((double) T * CD * 2 + (double) CD * (K + 1) + (double) (K - 1) * CD) * 4.0);
        us = microseconds_per_call([&] { n::conv_hist_update(hist, zx + I, R, T, CD, K, 0); }, kIters);
        report("conv_hist", shape, us, ((double) (K - 1) * CD * 2 + (double) T * CD) * 4.0);
        std::snprintf(shape, sizeof shape, "%d tok, 128 x 64 x 128", T);
        us = microseconds_per_call([&] { n::ssd_scan(xbc, zx + I + CD, R, hv, hv + H, hv + 2 * H, state, y, T, H, P, G, N, 0); }, kIters);
        report("ssd_scan", shape, us, ((double) H * P * N * 2 + (double) T * (CD + I + H)) * 4.0);
        std::snprintf(shape, sizeof shape, "%d tok x 8192, 8 groups", T);
        us = microseconds_per_call([&] { n::gated_group_norm(y, zx, R, nw, yn, T, I, G, 1e-5f, 0); }, kIters);
        report("gated_norm", shape, us, ((double) T * I * 3 + I) * 4.0);
        for (float* p : {zx, xbc, hist, cw, cb, state, y, yn, hv, nw}) cudaFree(p);
    }
    for (int ctx : {4096, 65536}) {
        for (int T : {1, 8}) {
            char shape[48];
            uint16_t *kc, *vc;
            cudaMalloc((void**) &kc, (size_t) ctx * NKV * HD * 2);
            cudaMalloc((void**) &vc, (size_t) ctx * NKV * HD * 2);
            cudaMemset(kc, 0, (size_t) ctx * NKV * HD * 2);
            cudaMemset(vc, 0, (size_t) ctx * NKV * HD * 2);
            float* q = d_alloc((size_t) T * NH * HD * 4);
            float* o = d_alloc((size_t) T * NH * HD * 4);
            cudaMemset(q, 0, (size_t) T * NH * HD * 4);
            const int64_t pos0 = ctx - T;
            std::snprintf(shape, sizeof shape, "%d tok, %dk cells", T, ctx / 1024);
            const double us = microseconds_per_call([&] { n::attn128(q, kc, vc, o, pos0, T, NH, NKV, 0); }, ctx > 8192 ? 20 : kIters);
            report("attn128", shape, us, (double) ctx * NKV * HD * 2 * 2 + (double) T * NH * HD * 8);
            cudaFree(kc); cudaFree(vc); cudaFree(q); cudaFree(o);
        }
    }
    {
        const int nt = n::kBlockTokens;
        n::RowPtrs rows{};
        std::vector<float*> hs((size_t) nt * TOPK);
        for (size_t e = 0; e < hs.size(); ++e) {
            hs[e] = d_alloc((size_t) W * 4);
            cudaMemset(hs[e], 0, (size_t) W * 4);
            rows.p[e] = hs[e];
        }
        float* w = d_alloc((size_t) nt * TOPK * 4);
        float* out = d_alloc((size_t) nt * W * 4);
        const double us = microseconds_per_call([&] { n::weighted_sum_block(rows, w, nt, TOPK, W, out, 0); }, kIters);
        report("weighted_sum", "4 tok x 22 experts x 1024", us, ((double) nt * TOPK * W + nt * TOPK + (double) nt * W) * 4.0);
        float* x = d_alloc((size_t) 8 * 5376 * 4);
        const double us2 = microseconds_per_call([&] { n::relu2(x, (int64_t) 8 * 5376, 0); }, kIters);
        report("relu2", "8 tok x 5376", us2, 2.0 * 8 * 5376 * 4.0);
        for (float* p : hs) cudaFree(p);
        cudaFree(w); cudaFree(out); cudaFree(x);
    }
    {
        // a prompt span's relu^2 rows over 8 experts' launch, and one expert's rows into the span's sums
        const int T = 512, P = T * TOPK, F = 2688;
        float* u = d_alloc((size_t) T * F * 4);
        float* h = d_alloc((size_t) T * F * 4);
        float* tails = d_alloc(16 * 8);
        int32_t* bounds = nullptr;
        cudaMalloc((void**) &bounds, 9 * 4);
        int32_t bh[9];
        for (int q = 0; q <= 8; ++q) bh[q] = q * T / 8;
        cudaMemcpy(bounds, bh, sizeof bh, cudaMemcpyHostToDevice);
        cudaMemset(u, 0, (size_t) T * F * 4);
        cudaMemset(tails, 0, 16 * 8);
        double us = microseconds_per_call([&] { n::relu2_rows(u, h, T, F, tails, bounds, 8, 0); }, kIters);
        report("relu2_rows", "512 rows x 2688, 8 experts", us, 2.0 * T * F * 4.0);
        // one expert's rows of a 16384-token span (about 700) into the span's sums
        const int R = 704, ST = 16384;
        float* rows = d_alloc((size_t) R * W * 4);
        float* w = d_alloc((size_t) P * 4);
        float* out = d_alloc((size_t) ST * W * 4);
        int32_t *tok = nullptr, *pair = nullptr;
        cudaMalloc((void**) &tok, (size_t) R * 4);
        cudaMalloc((void**) &pair, (size_t) R * 4);
        std::vector<int32_t> th((size_t) R);
        for (int i = 0; i < R; ++i) th[(size_t) i] = i * 23;   // spread over the span, all different
        cudaMemcpy(tok, th.data(), (size_t) R * 4, cudaMemcpyHostToDevice);
        cudaMemset(pair, 0, (size_t) R * 4);
        cudaMemset(rows, 0, (size_t) R * W * 4);
        cudaMemset(w, 0, (size_t) P * 4);
        cudaMemset(out, 0, (size_t) ST * W * 4);
        us = microseconds_per_call([&] { n::scatter_rows_add(rows, tok, pair, w, R, W, out, 0); }, kIters);
        report("scatter_rows", "704 rows x 1024", us, 3.0 * R * W * 4.0);
        cudaFree(tok);
        cudaFree(pair);
        for (float* p : {u, h, tails, rows, w, out}) cudaFree(p);
        cudaFree(bounds);
    }
    return 0;
}
