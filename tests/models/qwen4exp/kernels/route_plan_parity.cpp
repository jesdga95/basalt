// tests/models/qwen4exp/kernels/route_plan_parity.cpp - native_router_plan against native_router_multi + resident_plan.
//
//     build/route_plan_parity
//
// Random logits for windows of 1..kVerifyMaxT tokens (at most kRoutePlanMax entries) at 256 experts top 8 and 512 top 10, every expert resident in a
// random slot (and one window in five with an expert missing): the ids, the weights, the plan and the error word must
// equal the two-launch path's bit for bit.
#include "basalt/models/qwen4exp/kernels/native_router.hpp"
#include "basalt/models/qwen4exp/kernels/router_top10.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace basalt::kernels;

int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        cudaGetLastError();
        std::printf("route_plan_parity: no CUDA device, skipped\n");
        return 77;
    }
    constexpr int MAXT = kVerifyMaxT, MAXE = 512, MAXK = 16;
    const long long capx = (long long) MAXT * MAXK;
    const size_t plan_words = (size_t) (((4 + (capx + 1) + 2 * capx) + 1) & ~1ll) + 4 * capx + 8;
    std::mt19937 rng(20261204);
    cudaStream_t s;
    cudaStreamCreate(&s);
    float *d_l, *d_w0, *d_w1;
    int32_t *d_i0, *d_i1, *d_p0, *d_p1, *d_res;
    uint32_t *d_e0, *d_e1;
    cudaMalloc(&d_l, MAXT * MAXE * 4);
    cudaMalloc(&d_w0, MAXT * MAXK * 4);
    cudaMalloc(&d_w1, MAXT * MAXK * 4);
    cudaMalloc(&d_i0, MAXT * MAXK * 4);
    cudaMalloc(&d_i1, MAXT * MAXK * 4);
    cudaMalloc(&d_p0, plan_words * 4);
    cudaMalloc(&d_p1, plan_words * 4);
    cudaMalloc(&d_res, MAXE * 4);
    cudaMalloc(&d_e0, 4);
    cudaMalloc(&d_e1, 4);
    const uint8_t* base = (const uint8_t*) (uintptr_t) 0x10000000ull;
    long bad = 0, windows = 0;
    for (int it = 0; it < 2000; ++it) {
        const bool big = it % 2 == 1;
        const int NE = big ? 512 : 256, K = big ? 10 : 8;
        // the router's plan is one block's: a window of n_tok rows carries n_tok * K entries, at most kRoutePlanMax, so the
        // widest window at K = 10 is shorter than at K = 8
        const int nt = 1 + (int) (rng() % std::min(MAXT, kRoutePlanMax / K));
        std::vector<float> lg((size_t) nt * NE);
        std::normal_distribution<float> nrm(0.0f, 2.0f);
        for (auto& x : lg) x = nrm(rng);
        std::vector<int32_t> res(NE);
        std::iota(res.begin(), res.end(), 0);
        std::shuffle(res.begin(), res.end(), rng);
        if (it % 5 == 0) res[rng() % NE] = -1;
        cudaMemcpy(d_l, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_res, res.data(), NE * 4, cudaMemcpyHostToDevice);
        cudaMemset(d_p0, 0x5a, plan_words * 4);
        cudaMemset(d_p1, 0x5a, plan_words * 4);
        cudaMemset(d_e0, 0, 4);
        cudaMemset(d_e1, 0, 4);
        native_router_multi(d_l, d_i0, d_w0, nt, NE, K, s, true);
        resident_plan(d_i0, nt * K, K, d_res, NE, base, nullptr, 4096, d_p0, capx, nullptr, 0, s, d_e0);
        ResidentPlanArgs pa;
        pa.res = d_res; pa.n_expert = NE; pa.cache_base = base; pa.blob = 4096; pa.plan = d_p1; pa.capx = capx;
        pa.plan_err = d_e1;
        native_router_plan(d_l, d_i1, d_w1, nt, NE, K, true, pa, s);
        if (cudaStreamSynchronize(s) != cudaSuccess) { std::printf("route_plan_parity: CUDA error\n"); return 1; }
        std::vector<int32_t> i0(nt * K), i1(nt * K), p0(plan_words), p1(plan_words);
        std::vector<float> w0(nt * K), w1(nt * K);
        uint32_t e0 = 0, e1 = 0;
        cudaMemcpy(i0.data(), d_i0, nt * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(i1.data(), d_i1, nt * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(w0.data(), d_w0, nt * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(w1.data(), d_w1, nt * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(p0.data(), d_p0, plan_words * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(p1.data(), d_p1, plan_words * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(&e0, d_e0, 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(&e1, d_e1, 4, cudaMemcpyDeviceToHost);
        ++windows;
        bad += i0 != i1 || std::memcmp(w0.data(), w1.data(), w0.size() * 4) != 0 || p0 != p1 || e0 != e1;
    }
    std::printf("route_plan_parity: %ld windows, %ld mismatches\n", windows, bad);

    // Phase 3: variable top-k (1..16) + Watch Your Norms Eq. 4 (k_norm) parity against CPU double reference and router_top10
    float* d_wt = nullptr;
    int32_t* d_it = nullptr;
    cudaMalloc(&d_wt, MAXT * MAXK * 4);
    cudaMalloc(&d_it, MAXT * MAXK * 4);
    long var_windows = 0, var_bad = 0;
    double max_err_native = 0.0, max_err_top10 = 0.0;
    const int k_list[] = {1, 4, 6, 8, 10, 12, 16};
    for (int ci = 0; ci < 2; ++ci) {
        const int NE = ci == 0 ? 256 : 512;
        const int k_train = ci == 0 ? 8 : 10;
        for (int K : k_list) {
            for (int k_norm : {0, k_train}) {
                for (bool norm : {true, false}) {
                    for (int rep = 0; rep < 6; ++rep) {
                        const int nt = (rep == 0) ? 1 : 1 + (int) (rng() % std::min(MAXT, kRoutePlanMax / K));
                        std::vector<float> lg((size_t) nt * NE);
                        std::normal_distribution<float> nrm(0.0f, 2.0f);
                        for (auto& x : lg) x = nrm(rng);
                        std::vector<int32_t> res(NE);
                        std::iota(res.begin(), res.end(), 0);
                        std::shuffle(res.begin(), res.end(), rng);
                        if (rep % 3 == 0) res[rng() % NE] = -1;
                        cudaMemcpy(d_l, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice);
                        cudaMemcpy(d_res, res.data(), NE * 4, cudaMemcpyHostToDevice);
                        cudaMemset(d_p0, 0x5a, plan_words * 4);
                        cudaMemset(d_p1, 0x5a, plan_words * 4);
                        cudaMemset(d_e0, 0, 4);
                        cudaMemset(d_e1, 0, 4);
                        native_router_multi(d_l, d_i0, d_w0, nt, NE, K, s, norm, k_norm);
                        resident_plan(d_i0, nt * K, K, d_res, NE, base, nullptr, 4096, d_p0, capx, nullptr, 0, s, d_e0);
                        ResidentPlanArgs pa;
                        pa.res = d_res; pa.n_expert = NE; pa.cache_base = base; pa.blob = 4096; pa.plan = d_p1; pa.capx = capx;
                        pa.plan_err = d_e1;
                        native_router_plan(d_l, d_i1, d_w1, nt, NE, K, norm, pa, s, k_norm);
                        router_top10(d_l, nt, NE, K, d_it, d_wt, s, norm, k_norm);
                        if (cudaStreamSynchronize(s) != cudaSuccess) { std::printf("route_plan_parity(var): CUDA error\n"); return 1; }
                        std::vector<int32_t> i0(nt * K), i1(nt * K), it(nt * K), p0(plan_words), p1(plan_words);
                        std::vector<float> w0(nt * K), w1(nt * K), wt(nt * K);
                        uint32_t e0 = 0, e1 = 0;
                        cudaMemcpy(i0.data(), d_i0, nt * K * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(i1.data(), d_i1, nt * K * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(it.data(), d_it, nt * K * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(w0.data(), d_w0, nt * K * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(w1.data(), d_w1, nt * K * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(wt.data(), d_wt, nt * K * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(p0.data(), d_p0, plan_words * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(p1.data(), d_p1, plan_words * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(&e0, d_e0, 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(&e1, d_e1, 4, cudaMemcpyDeviceToHost);
                        bool ok = (i0 == i1) && (std::memcmp(w0.data(), w1.data(), w0.size() * 4) == 0) && (p0 == p1) && (e0 == e1) && (i0 == it);
                        const int kd = (k_norm > 0 && k_norm <= NE) ? k_norm : K;
                        for (int t = 0; t < nt; ++t) {
                            const float* row = lg.data() + (size_t) t * NE;
                            double mx = -1e300;
                            for (int e = 0; e < NE; ++e) mx = std::max(mx, (double) row[e]);
                            std::vector<double> pr(NE);
                            double sum_all = 0.0;
                            for (int e = 0; e < NE; ++e) { pr[e] = std::exp((double) row[e] - mx); sum_all += pr[e]; }
                            for (int e = 0; e < NE; ++e) pr[e] /= sum_all;
                            std::vector<int> ord(NE);
                            std::iota(ord.begin(), ord.end(), 0);
                            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
                                return row[a] != row[b] ? row[a] > row[b] : a < b;
                            });
                            double denom = 0.0;
                            for (int j = 0; j < kd; ++j) denom += pr[ord[j]];
                            const double inv = norm ? 1.0 / std::max(denom, 6.103515625e-5) : 1.0;
                            double wsum = 0.0;
                            for (int j = 0; j < K; ++j) {
                                const double ref = pr[ord[j]] * inv;
                                const double en = std::fabs((double) w0[t * K + j] - ref);
                                const double et = std::fabs((double) wt[t * K + j] - ref);
                                max_err_native = std::max(max_err_native, en);
                                max_err_top10 = std::max(max_err_top10, et);
                                if (i0[t * K + j] != ord[j] || en > 1e-5 || et > 1e-5) ok = false;
                                wsum += w0[t * K + j];
                            }
                            if (norm && k_norm == k_train && K > k_train && wsum <= 1.0 + 1e-6) ok = false;
                            if (norm && k_norm == k_train && K < k_train && wsum >= 1.0 - 1e-6) ok = false;
                        }
                        ++var_windows;
                        if (!ok) {
                            ++var_bad;
                            if (var_bad <= 5)
                                std::printf("  FAIL NE=%d K=%d k_norm=%d norm=%d nt=%d\n", NE, K, k_norm, (int) norm, nt);
                        }
                    }
                }
            }
        }
    }
    cudaFree(d_wt);
    cudaFree(d_it);
    std::printf("route_plan_parity(var+Eq4): %ld windows, %ld mismatches (max_err native=%.2e top10=%.2e)\n",
                var_windows, var_bad, max_err_native, max_err_top10);
    return (bad == 0 && var_bad == 0) ? 0 : 1;
}
