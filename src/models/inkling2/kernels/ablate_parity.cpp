// src/models/inkling2/kernels/ablate_parity.cpp - the visit/stream_moe projection against a float64 CPU reference.
// Also checks row-position independence, the drafter's tap, and reports us/call and the bytes moved.
#include "basalt/core/device_copy.hpp"
#include "basalt/models/inkling2/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink = basalt::models::inkling2;

namespace {

bool cuda_ok(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::fprintf(stderr, "ablate_parity: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

std::vector<float> random_unit(std::mt19937_64& rng, int n) {
    std::normal_distribution<double> gauss(0.0, 1.0);
    std::vector<double> d((size_t) n);
    double norm2 = 0.0;
    for (double& v : d) { v = gauss(rng); norm2 += v * v; }
    const double norm = std::sqrt(norm2);
    std::vector<float> out((size_t) n);
    for (int i = 0; i < n; ++i) out[(size_t) i] = (float) (d[(size_t) i] / norm);
    return out;
}

std::vector<float> reference(const float* y, const std::vector<float>& dir, int P, int K, int E,
                             float scale, int visit) {
    std::vector<double> v((size_t) E);
    std::vector<float> out(y, y + E);
    for (int k = 0; k < K; ++k) {
        double dot = 0.0;
        for (int d = 0; d < E; ++d) {
            v[(size_t) d] = dir[((size_t) visit * K + k) * E + d];
            dot += (double) out[d] * v[(size_t) d];
        }
        const double c = (double) scale * dot;
        for (int d = 0; d < E; ++d) out[(size_t) d] = (float) ((double) out[(size_t) d] - c * v[(size_t) d]);
    }
    return out;
}

bool compare(const std::vector<float>& got, const std::vector<float>& ref, double& max_abs, double& max_rel) {
    if (got.size() != ref.size()) return false;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = std::fabs((double) got[i] - (double) ref[i]);
        max_abs = std::max(max_abs, d);
        max_rel = std::max(max_rel, d / std::max(1e-6, std::fabs((double) ref[i])));
    }
    return true;
}

bool run() {
    constexpr int P = 48, K = 2, E = ink::kWidth;
    constexpr float scale = 0.7f;
    std::mt19937_64 rng(20261129);
    std::vector<float> dir((size_t) P * K * E, 0.f);
    for (int p = 21; p <= 39; ++p)
        for (int k = 0; k < K; ++k) {
            const std::vector<float> v = random_unit(rng, E);
            std::copy(v.begin(), v.end(), dir.begin() + ((size_t) p * K + k) * E);
        }
    std::vector<float> host((size_t) 8 * E);
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    for (float& x : host) x = uni(rng);

    float *d_dir = nullptr, *d_y = nullptr, *d_tap = nullptr;
    bool ok = cuda_ok(cudaMalloc((void**) &d_dir, dir.size() * 4), "dir") &&
              cuda_ok(cudaMalloc((void**) &d_y, host.size() * 4), "y") &&
              cuda_ok(cudaMalloc((void**) &d_tap, host.size() * 4), "tap") &&
              cuda_ok(cudaMemcpy(d_dir, dir.data(), dir.size() * 4, cudaMemcpyHostToDevice), "dir copy") &&
              cuda_ok(cudaMemcpy(d_y, host.data(), host.size() * 4, cudaMemcpyHostToDevice), "y copy");
    if (!ok) return false;

    ink::AblateApply a;
    a.dir = d_dir;
    a.out = d_y;
    a.tap = d_tap;
    a.k = K;
    a.scale = scale;
    double max_abs = 0.0, max_rel = 0.0;
    const int visits[] = {0, 20, 21, 30, 39, 40, 47};
    for (int visit : visits) {
        a.visit = visit;
        ok = ok && cuda_ok(cudaMemcpy(d_y, host.data(), host.size() * 4, cudaMemcpyHostToDevice), "y reset");
        if (!ok) break;
        ink::ablate_apply(a, 8, nullptr);
        std::vector<float> got((size_t) 8 * E), tap((size_t) 8 * E);
        ok = cuda_ok(cudaMemcpy(got.data(), d_y, got.size() * 4, cudaMemcpyDeviceToHost), "y read") &&
             cuda_ok(cudaMemcpy(tap.data(), d_tap, tap.size() * 4, cudaMemcpyDeviceToHost), "tap read");
        if (!ok) break;
        bool tap_same = true;
        for (size_t i = 0; i < got.size(); ++i) tap_same = tap_same && tap[i] == got[i];
        std::printf("ablate: visit=%2d steered=%d tap_bitwise=%s\n", visit, visit >= 21 && visit <= 39,
                    tap_same ? "yes" : "FAIL");
        ok = ok && tap_same;
        for (int r = 0; r < 8; ++r) {
            const std::vector<float> want = visit >= 21 && visit <= 39
                                                ? reference(host.data() + (size_t) r * E, dir, P, K, E, scale, visit)
                                                : std::vector<float>(host.begin() + (size_t) r * E,
                                                                     host.begin() + (size_t) (r + 1) * E);
            std::vector<float> row(got.begin() + (size_t) r * E, got.begin() + (size_t) (r + 1) * E);
            ok = compare(row, want, max_abs, max_rel) && ok;
        }
    }
    std::printf("ablate parity: max abs %.3e, max rel %.3e (float64 reference, %d rows, K=%d, E=%d)\n",
                max_abs, max_rel, 8, K, E);

    // A row must give the same bits alone, at any position of a window and with any window width.
    a.visit = 30;
    ok = ok && cuda_ok(cudaMemcpy(d_y, host.data(), host.size() * 4, cudaMemcpyHostToDevice), "y reset");
    if (!ok) return false;
    ink::ablate_apply(a, 8, nullptr);
    std::vector<float> window((size_t) 8 * E);
    ok = cuda_ok(cudaMemcpy(window.data(), d_y, window.size() * 4, cudaMemcpyDeviceToHost), "window read");
    if (!ok) return false;
    bool position_same = true;
    for (int r = 0; r < 8; ++r) {
        const std::vector<float> want(window.begin() + (size_t) r * E, window.begin() + (size_t) (r + 1) * E);
        for (const int rows : {1, 3, 8}) {
            ok = ok && cuda_ok(cudaMemcpy(d_y, host.data() + (size_t) r * E, E * 4, cudaMemcpyHostToDevice), "solo copy");
            ink::ablate_apply(a, rows, nullptr);
            std::vector<float> one((size_t) rows * E);
            ok = ok && cuda_ok(cudaMemcpy(one.data(), d_y, one.size() * 4, cudaMemcpyDeviceToHost), "solo read");
            position_same = position_same && std::equal(want.begin(), want.end(), one.begin());
        }
    }
    std::printf("ablate batch: row bits independent of position and window width: %s\n", position_same ? "yes" : "FAIL");
    ok = ok && position_same;

    // A call moves two K direction rows, one stream row read and one stream row write per row (plus the tap's write).
    for (const int rows : {1, 8}) {
        constexpr int reps = 200;
        cudaEvent_t t0{}, t1{};
        if (!cuda_ok(cudaEventCreate(&t0), "event") || !cuda_ok(cudaEventCreate(&t1), "event")) return false;
        ink::ablate_apply(a, rows, nullptr);
        cudaEventRecord(t0);
        for (int i = 0; i < reps; ++i) ink::ablate_apply(a, rows, nullptr);
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, t0, t1);
        const double bytes = (double) rows * reps * (2 * K + 3) * E * 4;
        std::printf("ablate bench: rows=%d %.2f us/call, %.1f GB/s (dir read, stream read/write, tap write)\n",
                    rows, (double) ms * 1000.0 / reps, bytes / ((double) ms * 1e-3) / 1e9);
        cudaEventDestroy(t0);
        cudaEventDestroy(t1);
    }
    cudaFree(d_dir);
    cudaFree(d_y);
    cudaFree(d_tap);
    return ok && max_abs < 2e-5;
}

}  // namespace

int main() {
    try {
        return run() ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ablate_parity: %s\n", e.what());
        return 1;
    }
}
