// src/models/mistral5/kernels/prompt_peer_parity.cpp - GPU parity of the prompt pass's second-card kernels
// (prompt_split, prompt_partial, prompt_place in basalt/models/mistral5/kernels.hpp) at the model's routing geometry
// (512 experts, 10 slots, 768 latent values): against FP64 host references, a row's bits the same alone as in a chunk,
// and the latent sum after prompt_place against the sum of every pair; one microbench line each at a 16,384-row chunk.
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {
using namespace basalt::models::mistral5;

constexpr int NE = 512, K = 10, W = 768;
int g_fail = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++g_fail;
    }
}

template <class T>
T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    cudaMalloc(&p, std::max<size_t>(h.size() * sizeof(T), 16));
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T>
std::vector<T> host(const T* p, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

struct Case {
    int rows;
    std::vector<int32_t> ids;   // [rows][K]: distinct experts a row, some rows with no pair on the second card
    std::vector<float> rw, e;
    std::vector<uint8_t> map;
};

Case make(int rows, unsigned seed) {
    std::mt19937 g(seed);
    Case c{rows, std::vector<int32_t>((size_t) rows * K), std::vector<float>((size_t) rows * K),
           std::vector<float>((size_t) rows * K * W), std::vector<uint8_t>(NE)};
    for (int e = 0; e < NE; ++e) c.map[e] = (g() % 10) < 6;   // about 60% on the second card
    std::vector<int> all(NE);
    for (int e = 0; e < NE; ++e) all[e] = e;
    std::uniform_real_distribution<float> w(0.01f, 1.f), x(-4.f, 4.f);
    for (int r = 0; r < rows; ++r) {
        std::shuffle(all.begin(), all.end(), g);
        int j = 0;
        for (int e : all) {   // every 7th row only main-card experts
            if (r % 7 == 3 && c.map[e]) continue;
            c.ids[(size_t) r * K + j] = e;
            c.rw[(size_t) r * K + j] = (g() & 1) ? w(g) : -w(g);
            if (++j == K) break;
        }
    }
    for (float& v : c.e) v = x(g);
    return c;
}

void test(int rows) {
    const Case c = make(rows, 1234u + rows);
    const size_t P = (size_t) rows * K;
    int32_t *d_ids = dev(c.ids), *d_mine = dev(std::vector<int32_t>(P)), *d_theirs = dev(std::vector<int32_t>(P));
    uint8_t* d_map = dev(c.map);
    float *d_rw = dev(c.rw), *d_e = dev(c.e), *d_part = dev(std::vector<float>((size_t) rows * W));
    // split: exact
    prompt_split(d_ids, (int) P, d_map, d_mine, d_theirs, nullptr);
    const std::vector<int32_t> mine = host(d_mine, P), theirs = host(d_theirs, P);
    bool split_ok = true;
    for (size_t i = 0; i < P; ++i) {
        const bool p = c.map[c.ids[i]];
        split_ok &= mine[i] == (p ? -1 : c.ids[i]) && theirs[i] == (p ? c.ids[i] : -1);
    }
    expect(split_ok, "prompt_split");
    // partial: against FP64, and a row alone the same bits as in the chunk
    prompt_partial(d_e, d_theirs, d_rw, rows, K, W, d_part, nullptr);
    const std::vector<float> part = host(d_part, (size_t) rows * W);
    double max_abs = 0, max_rel = 0;
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < W; ++i) {
            double ref = 0, mag = 0;
            for (int j = 0; j < K; ++j)
                if (theirs[(size_t) r * K + j] >= 0) {
                    const double t = (double) c.rw[(size_t) r * K + j] * c.e[((size_t) r * K + j) * W + i];
                    ref += t, mag += std::fabs(t);
                }
            const double d = std::fabs(part[(size_t) r * W + i] - ref);
            max_abs = std::max(max_abs, d);
            if (mag > 0) max_rel = std::max(max_rel, d / mag);
        }
    expect(max_rel < 2.0 * K * 6e-8, "prompt_partial vs FP64 (error over the terms' magnitudes)");
    bool alone_ok = true;
    for (int r : {0, rows / 2, rows - 1}) {
        float* one = nullptr;
        cudaMalloc(&one, (size_t) W * 4);
        prompt_partial(d_e + (size_t) r * K * W, d_theirs + (size_t) r * K, d_rw + (size_t) r * K, 1, K, W, one, nullptr);
        const std::vector<float> h = host(one, W);
        for (int i = 0; i < W; ++i) alone_ok &= h[i] == part[(size_t) r * W + i];
        cudaFree(one);
    }
    expect(alone_ok, "prompt_partial row alone bitwise");
    // place: the weighted slot sum after it, against the FP64 sum over every pair
    prompt_place(d_e, d_ids, d_map, d_rw, d_part, rows, K, W, nullptr);
    const std::vector<float> placed = host(d_e, (size_t) rows * K * W);
    double s_abs = 0, s_rel = 0;
    bool untouched = true;
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < W; ++i) {
            double ref = 0, got = 0, mag = 0;
            for (int j = 0; j < K; ++j) {
                const size_t q = (size_t) r * K + j;
                ref += (double) c.rw[q] * c.e[q * W + i];
                mag += std::fabs((double) c.rw[q] * c.e[q * W + i]);
                got += (double) c.rw[q] * placed[q * W + i];
                if (!c.map[c.ids[q]]) untouched &= placed[q * W + i] == c.e[q * W + i];
            }
            const double d = std::fabs(got - ref);
            s_abs = std::max(s_abs, d);
            s_rel = std::max(s_rel, d / mag);
        }
    expect(untouched, "prompt_place leaves the main card's pairs");
    expect(s_rel < 4.0 * K * 6e-8, "prompt_place latent sum vs FP64 (error over the terms' magnitudes)");
    std::printf("rows %5d: partial vs FP64 max abs %.3g, over the terms' magnitudes %.3g; slot sum after place vs FP64 max abs %.3g, %.3g\n", rows,
                max_abs, max_rel, s_abs, s_rel);
    for (void* p : {(void*) d_ids, (void*) d_mine, (void*) d_theirs, (void*) d_map, (void*) d_rw, (void*) d_e, (void*) d_part})
        cudaFree(p);
}

void bench() {
    const int rows = 16384;
    const Case c = make(rows, 99u);
    const size_t P = (size_t) rows * K;
    int32_t *d_ids = dev(c.ids), *d_mine = dev(std::vector<int32_t>(P)), *d_theirs = dev(std::vector<int32_t>(P));
    uint8_t* d_map = dev(c.map);
    float *d_rw = dev(c.rw), *d_e = dev(c.e), *d_part = dev(std::vector<float>((size_t) rows * W));
    prompt_split(d_ids, (int) P, d_map, d_mine, d_theirs, nullptr);
    const auto time = [&](const char* name, double bytes, auto&& f) {
        f();
        cudaDeviceSynchronize();
        const int n = 20;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) f();
        cudaDeviceSynchronize();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n;
        std::printf("bench %-14s %8.1f us  %7.1f GB/s (%.0f MB moved)\n", name, us, bytes / us / 1e3, bytes / 1e6);
    };
    const std::vector<int32_t> theirs = host(d_theirs, P);
    double pairs = 0;
    for (int32_t v : theirs) pairs += v >= 0;
    time("prompt_split", (double) P * 9 + NE, [&] { prompt_split(d_ids, (int) P, d_map, d_mine, d_theirs, nullptr); });
    time("prompt_partial", pairs * W * 4 + (double) rows * W * 4 + P * 8,
         [&] { prompt_partial(d_e, d_theirs, d_rw, rows, K, W, d_part, nullptr); });
    time("prompt_place", pairs * W * 4 + (double) rows * W * 4 + P * 8,
         [&] { prompt_place(d_e, d_ids, d_map, d_rw, d_part, rows, K, W, nullptr); });
    for (void* p : {(void*) d_ids, (void*) d_mine, (void*) d_theirs, (void*) d_map, (void*) d_rw, (void*) d_e, (void*) d_part})
        cudaFree(p);
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU\n");
        return 77;
    }
    for (int rows : {1, 63, 64, 65, 1000, 4096, 4097}) test(rows);
    bench();
    if (cudaGetLastError() != cudaSuccess) ++g_fail;
    std::printf(g_fail ? "%d failed\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
