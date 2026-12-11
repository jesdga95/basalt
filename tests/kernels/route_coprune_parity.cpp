// tests/kernels/route_coprune_parity.cpp - GPU route_coprune against the plain FP32 and FP64 CPU references.
//
//     build/route_coprune_parity [--bench]
//
// Random windows of 2..8 tokens across MoE geometries (512 top-10, 256 top-8, 384 top-6, 512 top-16), sorted and
// shuffled weights, exact ties, and pre-dropped (-1) entries.  Checks exact ID/counter parity against route_coprune_cpu
// and reports max absolute and relative weight error against both the FP32 and double-precision CPU references.
#include "basalt/kernels/route_lossy.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

using namespace basalt::kernels;

namespace {

constexpr int kMaxT = 8;
struct Geometry {
    int experts, top;
};
constexpr Geometry kGeometries[] = {{512, 10}, {256, 8}, {384, 6}, {512, 16}};

// Independent double-precision reference (threshold boundary matches FP32 reference; weight math in FP64).
void route_coprune_fp64(const std::vector<int32_t>& ids_in, const std::vector<float>& w_in, int k, int k_min,
                        float w_min, std::vector<int32_t>& ids_out, std::vector<double>& w_out, bool& near_tie) {
    const int n = (int) ids_in.size();
    ids_out = ids_in;
    w_out.assign((size_t) n, 0.0);
    std::vector<double> tok_sum((size_t) n, 0.0), wn((size_t) n, 0.0);
    std::vector<uint8_t> core((size_t) n, 0), keep((size_t) n, 0);
    near_tie = false;

    for (int base = 0; base < n; base += k) {
        double s = 0.0;
        for (int j = 0; j < k; ++j)
            if (ids_in[base + j] >= 0) s += (double) w_in[base + j];
        for (int j = 0; j < k; ++j) {
            const int i = base + j;
            tok_sum[i] = s;
            if (ids_in[i] < 0) continue;
            int rank = 0;
            for (int r = 0; r < k; ++r) {
                const int q = base + r;
                if (ids_in[q] < 0) continue;
                if (w_in[q] > w_in[i] || (w_in[q] == w_in[i] && q < i)) ++rank;
            }
            core[i] = rank < k_min ? 1 : 0;
            wn[i] = s > 0.0 ? ((double) w_in[i] / s) : 0.0;
        }
    }
    for (int i = 0; i < n; ++i) {
        if (ids_in[i] < 0) continue;
        if (core[i]) {
            keep[i] = 1;
            continue;
        }
        int cf = 0;
        double util = 0.0;
        for (int j = 0; j < n; ++j) {
            if (ids_in[j] == ids_in[i]) {
                cf += core[j];
                util += wn[j];
            }
        }
        if (cf == 0 && std::fabs(util - (double) w_min) < 1e-5) near_tie = true;
        keep[i] = (cf >= 1 || util >= (double) w_min) ? 1 : 0;
    }
    for (int base = 0; base < n; base += k) {
        bool any_drop = false;
        double ks = 0.0;
        for (int j = 0; j < k; ++j) {
            const int i = base + j;
            if (ids_in[i] < 0) continue;
            if (keep[i]) ks += (double) w_in[i];
            else any_drop = true;
        }
        for (int j = 0; j < k; ++j) {
            const int i = base + j;
            if (ids_in[i] < 0) continue;
            if (!keep[i]) {
                ids_out[i] = -1;
                w_out[i] = 0.0;
            } else if (any_drop) {
                w_out[i] = ks > 0.0 ? ((double) w_in[i] * (tok_sum[i] / ks)) : 0.0;
            } else {
                w_out[i] = (double) w_in[i];
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        cudaGetLastError();
        std::printf("route_coprune_parity: no CUDA device, skipped\n");
        return 77;
    }

    std::mt19937 rng(20261211);
    int32_t* d_ids = nullptr;
    float* d_w = nullptr;
    unsigned long long* d_cnt = nullptr;
    cudaMalloc(&d_ids, kRouteCoPruneMax * sizeof(int32_t));
    cudaMalloc(&d_w, kRouteCoPruneMax * sizeof(float));
    cudaMalloc(&d_cnt, 4 * sizeof(unsigned long long));

    long bad = 0, dropped = 0, total = 0, raw_u = 0, kept_u = 0, fp64_ties = 0;
    double max_abs_f32 = 0.0, max_rel_f32 = 0.0, max_abs_f64 = 0.0, max_rel_f64 = 0.0;

    for (int it = 0; it < 6000; ++it) {
        const Geometry& g = kGeometries[it % 4];
        const int nt = 2 + (int) (rng() % (kMaxT - 1));
        const int n = nt * g.top;
        const int k_min = 1 + (int) (rng() % (g.top - 1));
        const float w_min = 0.08f + 0.02f * (float) (rng() % 12);
        const int pool = g.top + 3 + (int) (rng() % 56);

        std::vector<int32_t> ids(n);
        std::vector<float> w(n);
        for (int t = 0; t < nt; ++t) {
            std::vector<int32_t> q(pool);
            for (int j = 0; j < pool; ++j) q[j] = (int32_t) ((j * 13 + t * 3) % g.experts);
            std::shuffle(q.begin(), q.end(), rng);
            std::vector<float> ww(g.top);
            float sum = 0.0f;
            for (auto& x : ww) {
                x = 0.01f + (float) (rng() % 1000) / 1000.0f;
                sum += x;
            }
            for (auto& x : ww) x /= sum;
            if (it % 2 == 0) std::sort(ww.begin(), ww.end(), std::greater<float>());
            if (it % 7 == 0 && g.top >= 5) ww[3] = ww[4];
            for (int j = 0; j < g.top; ++j) {
                ids[t * g.top + j] = q[j];
                w[t * g.top + j] = ww[j];
            }
            if (it % 11 == 0) {   // exercise composition with pre-dropped -1 entries
                ids[t * g.top + g.top - 1] = -1;
                w[t * g.top + g.top - 1] = 0.0f;
            }
        }

        std::vector<int32_t> want_ids = ids;
        std::vector<float> want_w = w;
        unsigned long long want_c[4] = {};
        route_coprune_cpu(want_ids.data(), want_w.data(), n, g.top, k_min, w_min, want_c);

        std::vector<int32_t> ref64_ids;
        std::vector<double> ref64_w;
        bool near_tie = false;
        route_coprune_fp64(ids, w, g.top, k_min, w_min, ref64_ids, ref64_w, near_tie);

        cudaMemcpy(d_ids, ids.data(), (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, w.data(), (size_t) n * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemset(d_cnt, 0, 4 * sizeof(unsigned long long));
        route_coprune(d_ids, d_w, n, g.top, k_min, w_min, d_cnt, nullptr);

        std::vector<int32_t> got_ids(n);
        std::vector<float> got_w(n);
        unsigned long long got_c[4] = {};
        cudaMemcpy(got_ids.data(), d_ids, (size_t) n * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(got_w.data(), d_w, (size_t) n * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(got_c, d_cnt, sizeof got_c, cudaMemcpyDeviceToHost);

        for (int i = 0; i < n; ++i) {
            const double ae32 = std::fabs((double) got_w[i] - (double) want_w[i]);
            const double re32 = want_w[i] != 0.0f ? ae32 / std::fabs((double) want_w[i]) : ae32;
            if (ae32 > max_abs_f32) max_abs_f32 = ae32;
            if (re32 > max_rel_f32) max_rel_f32 = re32;
            if (got_ids[i] != want_ids[i] || ae32 > 1e-6) ++bad;
            if (!near_tie) {
                const double ae64 = std::fabs((double) got_w[i] - ref64_w[i]);
                const double re64 = ref64_w[i] != 0.0 ? ae64 / std::fabs(ref64_w[i]) : ae64;
                if (ae64 > max_abs_f64) max_abs_f64 = ae64;
                if (re64 > max_rel_f64) max_rel_f64 = re64;
                if (got_ids[i] != ref64_ids[i] || ae64 > 1e-5) ++bad;
            }
        }
        if (near_tie) ++fp64_ties;
        for (int q = 0; q < 4; ++q) bad += got_c[q] != want_c[q];
        total += (long) want_c[0];
        dropped += (long) want_c[1];
        raw_u += (long) want_c[2];
        kept_u += (long) want_c[3];
    }

    std::printf("route_coprune_parity: %ld/%ld entries dropped, distinct %ld -> %ld (-%.1f%%), "
                "vs fp32 max_abs=%.3e max_rel=%.3e, vs fp64 max_abs=%.3e max_rel=%.3e (%ld near-ties), %ld mismatches\n",
                dropped, total, raw_u, kept_u, raw_u > 0 ? 100.0 * (double) (raw_u - kept_u) / (double) raw_u : 0.0,
                max_abs_f32, max_rel_f32, max_abs_f64, max_rel_f64, fp64_ties, bad);

    if (bench) {
        cudaStream_t s = nullptr;
        cudaStreamCreate(&s);
        cudaEvent_t a = nullptr, b = nullptr;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        constexpr int kRuns = 2000;
        for (int kTop : {10, 16}) {
            const int n = kMaxT * kTop;
            std::vector<int32_t> ids(n);
            std::vector<float> w(n, 1.0f / (float) kTop);
            for (int i = 0; i < n; ++i) ids[i] = (int32_t) (rng() % 512);
            cudaMemcpy(d_ids, ids.data(), (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_w, w.data(), (size_t) n * sizeof(float), cudaMemcpyHostToDevice);
            for (int i = 0; i < 100; ++i) route_coprune(d_ids, d_w, n, kTop, 4, 0.16f, d_cnt, s);
            cudaStreamSynchronize(s);
            cudaEventRecord(a, s);
            for (int i = 0; i < kRuns; ++i) route_coprune(d_ids, d_w, n, kTop, 4, 0.16f, d_cnt, s);
            cudaEventRecord(b, s);
            cudaEventSynchronize(b);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, a, b);
            std::printf("route_coprune_parity: bench %d-token window, top %d: %.2f us per launch\n",
                        kMaxT, kTop, 1000.0 * (double) ms / kRuns);
        }
        cudaEventDestroy(a);
        cudaEventDestroy(b);
        cudaStreamDestroy(s);
    }

    cudaFree(d_ids);
    cudaFree(d_w);
    cudaFree(d_cnt);
    return bad == 0 && dropped > 0 ? 0 : 1;
}
