// src/models/qwen4exp/kernels/refusal_parity.cpp - the refusal-direction bank kernel (refusal.cu) against a float64 CPU
// reference.  Random unit directions at the real geometry (n_embd 2560, hc 4, 47 steered layers), with and without the
// pending FFN write folded in.  A row must give the same bits alone, at any position of a window and with any window width.
// Reports us/call and the bytes moved.
#include "basalt/models/qwen4exp/kernels/refusal.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int64_t N = 2560;      // the pack's n_embd
constexpr int64_t HC = 4;        // the pack's hyper-connection streams
constexpr int64_t LAYERS = 48;   // the pack's layers; layer 0 has no direction, layers 1..47 do

bool cuda_ok(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::fprintf(stderr, "refusal_parity: %s: %s\n", what, cudaGetErrorString(e));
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

bool compare(const std::vector<float>& got, const std::vector<float>& ref, double& max_abs, double& max_rel) {
    if (got.size() != ref.size()) return false;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = std::fabs((double) got[i] - (double) ref[i]);
        max_abs = std::max(max_abs, d);
        max_rel = std::max(max_rel, d / std::max(1e-6, std::fabs((double) ref[i])));
    }
    return true;
}

// one (token, stream) pair's projection, as the CPU reference reads it
void reference_row(const float* r, const float* v, const float* bo, const float* inj, int t, int c,
                   bool write, std::vector<double>& out) {
    out.assign((size_t) N, 0.0);
    double dot = 0.0;
    for (int64_t d = 0; d < N; ++d) {
        double xv = r[t * (HC * N) + c * N + d];
        if (write) {
            const double w = 2.0 * (1.0 / (1.0 + std::exp(-inj[t * HC + c] / (double) HC)));
            xv = bo[t * N + d] * w + xv;
        }
        out[(size_t) d] = xv;
        dot += xv * (double) v[d];
    }
    for (int64_t d = 0; d < N; ++d) out[(size_t) d] -= dot * (double) v[d];
}

bool run() {
    std::mt19937_64 rng(20261202);
    std::uniform_real_distribution<float> uni(-1.f, 1.f);

    // a unit direction per steered layer, with a few zero rows (unsteered)
    std::vector<float> dir((size_t) LAYERS * N, 0.0f);
    std::vector<float> s((size_t) LAYERS, 0.0f);
    for (int64_t l = 1; l < LAYERS; ++l) {
        if (l == 5 || l == 47) continue;   // zero rows stay unsteered
        const std::vector<float> v = random_unit(rng, N);
        std::copy(v.begin(), v.end(), dir.begin() + (size_t) l * N);
        s[(size_t) l] = 1.0f;
    }

    // host buffers: 8 tokens of HC streams, plus the pending FFN write's bo and inj
    constexpr int T = 8;
    std::vector<float> host((size_t) T * HC * N);
    for (float& x : host) x = uni(rng);
    std::vector<float> bo((size_t) T * N);
    for (float& x : bo) x = uni(rng);
    std::vector<float> inj((size_t) T * HC);
    for (float& x : inj) x = uni(rng);

    float *d_r = nullptr, *d_bo = nullptr, *d_inj = nullptr;
    bool ok = cuda_ok(cudaMalloc((void**) &d_r, host.size() * 4), "r") &&
              cuda_ok(cudaMalloc((void**) &d_bo, bo.size() * 4), "bo") &&
              cuda_ok(cudaMalloc((void**) &d_inj, inj.size() * 4), "inj") &&
              cuda_ok(cudaMemcpy(d_r, host.data(), host.size() * 4, cudaMemcpyHostToDevice), "r copy") &&
              cuda_ok(cudaMemcpy(d_bo, bo.data(), bo.size() * 4, cudaMemcpyHostToDevice), "bo copy") &&
              cuda_ok(cudaMemcpy(d_inj, inj.data(), inj.size() * 4, cudaMemcpyHostToDevice), "inj copy");
    if (!ok) return false;

    std::string err;
    ok = ok && basalt::kernels::refusal_upload(dir, s, LAYERS, N, HC, err);
    if (!ok) {
        std::fprintf(stderr, "refusal_parity: upload: %s\n", err.c_str());
        return false;
    }

    double max_abs = 0.0, max_rel = 0.0;
    const int64_t steered_layers[] = {1, 5, 20, 47};   // 5 and 47 are zero rows: nothing to project
    for (const int64_t layer : steered_layers) {
        // no write: the stream is already the layer's output
        ok = cuda_ok(cudaMemcpy(d_r, host.data(), host.size() * 4, cudaMemcpyHostToDevice), "r reset");
        if (!ok) break;
        basalt::kernels::refusal_apply(d_r, layer, T, HC * N, nullptr, 0, nullptr, 0, false, nullptr);
        std::vector<float> got((size_t) T * HC * N);
        ok = cuda_ok(cudaMemcpy(got.data(), d_r, got.size() * 4, cudaMemcpyDeviceToHost), "r read");
        if (!ok) break;
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < HC; ++c) {
                std::vector<double> want((size_t) N);
                if (s[(size_t) layer] != 0.0f) reference_row(host.data(), dir.data() + (size_t) layer * N, nullptr, nullptr, t, c, false, want);
                else for (int64_t d = 0; d < N; ++d) want[(size_t) d] = host[t * (HC * N) + c * N + d];
                std::vector<float> got_row(got.begin() + (size_t) t * (HC * N) + (size_t) c * N,
                                          got.begin() + (size_t) t * (HC * N) + (size_t) (c + 1) * N);
                std::vector<float> want_row((size_t) N);
                for (int64_t d = 0; d < N; ++d) want_row[(size_t) d] = (float) want[(size_t) d];
                ok = compare(got_row, want_row, max_abs, max_rel) && ok;
            }
        }
        // the pending write folded in
        ok = cuda_ok(cudaMemcpy(d_r, host.data(), host.size() * 4, cudaMemcpyHostToDevice), "r reset");
        if (!ok) break;
        basalt::kernels::refusal_apply(d_r, layer, T, HC * N, d_bo, N, d_inj, HC, true, nullptr);
        ok = cuda_ok(cudaMemcpy(got.data(), d_r, got.size() * 4, cudaMemcpyDeviceToHost), "r read");
        if (!ok) break;
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < HC; ++c) {
                std::vector<double> want((size_t) N);
                if (s[(size_t) layer] != 0.0f) reference_row(host.data(), dir.data() + (size_t) layer * N, bo.data(), inj.data(), t, c, true, want);
                else for (int64_t d = 0; d < N; ++d) {
                    const double w = 2.0 * (1.0 / (1.0 + std::exp(-inj[t * HC + c] / (double) HC)));
                    want[(size_t) d] = bo[t * N + d] * w + host[t * (HC * N) + c * N + d];
                }
                std::vector<float> got_row(got.begin() + (size_t) t * (HC * N) + (size_t) c * N,
                                          got.begin() + (size_t) t * (HC * N) + (size_t) (c + 1) * N);
                std::vector<float> want_row((size_t) N);
                for (int64_t d = 0; d < N; ++d) want_row[(size_t) d] = (float) want[(size_t) d];
                ok = compare(got_row, want_row, max_abs, max_rel) && ok;
            }
        }
        std::printf("refusal parity: layer=%2lld steered=%d (no write and folded write)\n",
                    (long long) layer, s[(size_t) layer] != 0.0f ? 1 : 0);
    }
    std::printf("refusal parity: max abs %.3e, max rel %.3e (float64 reference, %d tokens, HC=%d, N=%d)\n",
                max_abs, max_rel, (int) T, (int) HC, (int) N);

    // A row must give the same bits alone, at any position of a window and with any window width.
    const int64_t test_layer = 1;
    ok = cuda_ok(cudaMemcpy(d_r, host.data(), host.size() * 4, cudaMemcpyHostToDevice), "r reset");
    if (!ok) return false;
    basalt::kernels::refusal_apply(d_r, test_layer, T, HC * N, nullptr, 0, nullptr, 0, false, nullptr);
    std::vector<float> window((size_t) T * HC * N);
    ok = cuda_ok(cudaMemcpy(window.data(), d_r, window.size() * 4, cudaMemcpyDeviceToHost), "window read");
    if (!ok) return false;
    // the same row, alone
    std::vector<float> solo((size_t) T * HC * N);
    for (int t = 0; t < T; ++t) {
        ok = cuda_ok(cudaMemcpy(d_r, host.data() + (size_t) t * (HC * N), (size_t) HC * N * 4,
                               cudaMemcpyHostToDevice), "solo copy");
        if (!ok) return false;
        basalt::kernels::refusal_apply(d_r, test_layer, 1, HC * N, nullptr, 0, nullptr, 0, false, nullptr);
        ok = cuda_ok(cudaMemcpy(solo.data() + (size_t) t * (HC * N), d_r, (size_t) HC * N * 4, cudaMemcpyDeviceToHost), "solo read");
        if (!ok) return false;
    }
    bool position_same = true;
    for (int t = 0; t < T; ++t)
        position_same = position_same && std::equal(window.begin() + (size_t) t * (HC * N),
                                                      window.begin() + (size_t) (t + 1) * (HC * N),
                                                      solo.begin() + (size_t) t * (HC * N));
    // the same rows in a window of 3: each row's bits match the solo row
    std::vector<float> three((size_t) 3 * HC * N);
    std::copy(host.begin(), host.begin() + (size_t) 3 * HC * N, three.begin());
    ok = cuda_ok(cudaMemcpy(d_r, three.data(), three.size() * 4, cudaMemcpyHostToDevice), "three copy");
    if (!ok) return false;
    basalt::kernels::refusal_apply(d_r, test_layer, 3, HC * N, nullptr, 0, nullptr, 0, false, nullptr);
    std::vector<float> got3((size_t) 3 * HC * N);
    ok = cuda_ok(cudaMemcpy(got3.data(), d_r, got3.size() * 4, cudaMemcpyDeviceToHost), "three read");
    if (!ok) return false;
    for (int t = 0; t < 3; ++t)
        position_same = position_same && std::equal(window.begin() + (size_t) t * (HC * N),
                                                      window.begin() + (size_t) (t + 1) * (HC * N),
                                                      got3.begin() + (size_t) t * (HC * N));
    std::printf("refusal batch: row bits independent of position and window width: %s\n",
                position_same ? "yes" : "FAIL");
    ok = ok && position_same;

    // A call moves one direction row read, one R read and one R write per (token, stream).
    for (const int rows : {1, 8}) {
        constexpr int reps = 200;
        cudaEvent_t t0{}, t1{};
        if (!cuda_ok(cudaEventCreate(&t0), "event") || !cuda_ok(cudaEventCreate(&t1), "event")) return false;
        basalt::kernels::refusal_apply(d_r, test_layer, rows, HC * N, nullptr, 0, nullptr, 0, false, nullptr);
        cudaEventRecord(t0);
        for (int i = 0; i < reps; ++i) basalt::kernels::refusal_apply(d_r, test_layer, rows, HC * N, nullptr, 0, nullptr, 0, false, nullptr);
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, t0, t1);
        const double bytes = (double) rows * reps * (1 * N + 2 * HC * N) * 4;
        std::printf("refusal bench: tokens=%d %.2f us/call, %.1f GB/s (dir read, R read/write)\n",
                    rows, (double) ms * 1000.0 / reps, bytes / ((double) ms * 1e-3) / 1e9);
        cudaEventDestroy(t0);
        cudaEventDestroy(t1);
    }

    cudaFree(d_r);
    cudaFree(d_bo);
    cudaFree(d_inj);
    return ok && max_abs < 2e-5;
}

}  // namespace

int main() {
    try {
        return run() ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "refusal_parity: %s\n", e.what());
        return 1;
    }
}
