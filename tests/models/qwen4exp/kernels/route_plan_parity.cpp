// tests/models/qwen4exp/kernels/route_plan_parity.cpp - native_router_plan and native_router_pair_plan_2048 parity.
//
//     build/route_plan_parity [--bench]
//
// Checks native_router_plan (including route_plan_med) against native_router_multi + resident_plan, and checks
// native_router_pair_plan_2048 bit-for-bit against bf16_gemv_fp32_mmvf_pair + native_router_multi + resident_plan
// (plus an FP64 CPU reference, norm=true/false, ties, negative logits, NaN handling, missing experts, and
// batch-width/position invariance).
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/expert_rows.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/kernels/native_router.hpp"
#include "basalt/models/qwen4exp/kernels/shared_expert.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace basalt::kernels;

namespace {

void check_pair_cpu_fp64(const std::vector<float>& x, const std::vector<uint16_t>& wr, const std::vector<uint16_t>& wsh,
                         int nt, int n_in, int ne, const std::vector<float>& lg, const std::vector<float>& shg,
                         double& max_abs, double& max_rel) {
    double max_ref = 0.0;
    for (int t = 0; t < nt; ++t) {
        for (int r = 0; r < ne; ++r) {
            double acc = 0.0;
            for (int c = 0; c < n_in; ++c)
                acc += (double) x[(size_t) t * n_in + c] * (double) f32_from_bf16(wr[(size_t) r * n_in + c]);
            const double d = std::fabs((double) lg[(size_t) t * ne + r] - acc);
            if (std::fabs(acc) > max_ref) max_ref = std::fabs(acc);
            if (d > max_abs) max_abs = d;
        }
        double acc = 0.0;
        for (int c = 0; c < n_in; ++c)
            acc += (double) x[(size_t) t * n_in + c] * (double) f32_from_bf16(wsh[(size_t) c]);
        const double d = std::fabs((double) shg[(size_t) t] - acc);
        if (std::fabs(acc) > max_ref) max_ref = std::fabs(acc);
        if (d > max_abs) max_abs = d;
    }
    max_rel = std::max(max_rel, max_abs / std::max(1.0, max_ref));
}

void bench_pair_plan(cudaStream_t s, float* d_x, uint16_t* d_wr, uint16_t* d_wsh, float* d_l0, float* d_l1,
                     float* d_g0, float* d_g1, int32_t* d_i0, int32_t* d_i1, float* d_w0, float* d_w1,
                     int32_t* d_p0, int32_t* d_p1, int32_t* d_res, uint32_t* d_e0, uint32_t* d_e1,
                     uint32_t* d_done, const uint8_t* base, long long capx) {
    constexpr int N_IN = 2048, NE = 256, K = 8, NT = 8, ITERS = 2000;
    const double bytes = (double) (NE + 1) * N_IN * 2.0 + (double) NT * N_IN * 4.0;
    ResidentPlanArgs pa0{}, pa1{};
    pa0.res = d_res; pa0.n_expert = NE; pa0.cache_base = base; pa0.blob = 4096; pa0.plan = d_p0; pa0.capx = capx;
    pa0.plan_err = d_e0;
    pa1 = pa0; pa1.plan = d_p1; pa1.plan_err = d_e1;
    for (int i = 0; i < 100; ++i) {
        bf16_gemv_fp32_mmvf_pair(d_x, N_IN, d_wr, d_l0, NE, NE, d_wsh, d_g0, 1, 1, N_IN, NT, s);
        native_router_plan(d_l0, d_i0, d_w0, NT, NE, K, true, pa0, s);
        native_router_pair_plan_2048(d_x, N_IN, d_wr, d_l1, d_wsh, d_g1, d_i1, d_w1, NT, true, pa1, d_done, s);
    }
    cudaStreamSynchronize(s);
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    float ms_sep = 0.0f, ms_fused = 0.0f;
    cudaEventRecord(a, s);
    for (int i = 0; i < ITERS; ++i) {
        bf16_gemv_fp32_mmvf_pair(d_x, N_IN, d_wr, d_l0, NE, NE, d_wsh, d_g0, 1, 1, N_IN, NT, s);
        native_router_plan(d_l0, d_i0, d_w0, NT, NE, K, true, pa0, s);
    }
    cudaEventRecord(b, s);
    cudaEventSynchronize(b);
    cudaEventElapsedTime(&ms_sep, a, b);
    cudaEventRecord(a, s);
    for (int i = 0; i < ITERS; ++i)
        native_router_pair_plan_2048(d_x, N_IN, d_wr, d_l1, d_wsh, d_g1, d_i1, d_w1, NT, true, pa1, d_done, s);
    cudaEventRecord(b, s);
    cudaEventSynchronize(b);
    cudaEventElapsedTime(&ms_fused, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    const double us_sep = ms_sep * 1000.0 / ITERS;
    const double us_fused = ms_fused * 1000.0 / ITERS;
    std::printf("bench (T=%d, N=%d, NE=%d, K=%d): pair+route_plan %.3f us (%.1f GB/s), fused %.3f us (%.1f GB/s)\n",
                NT, N_IN, NE, K, us_sep, bytes / (us_sep * 1e3), us_fused, bytes / (us_fused * 1e3));
}

void bench_pair_dm(cudaStream_t s, float* d_x, uint16_t* d_wr, uint16_t* d_wsh, float* d_l0, float* d_l1,
                   float* d_g0, float* d_g1, int32_t* d_i0, int32_t* d_i1, float* d_w0, float* d_w1,
                   DmPlan* d_dm0, DmPlan* d_dm1, int32_t* d_res, uint16_t* d_xh, uint32_t* d_done,
                   const uint8_t* base) {
    constexpr int N_IN = 2048, NE = 256, K = 8, ITERS = 2000;
    for (int nt : {1, 4, 8}) {
        const double bytes = (double) (NE + 1) * N_IN * 2.0 + (double) nt * N_IN * 4.0 +
                             (nt > 1 ? (double) nt * N_IN * 2.0 : 0.0);
        DmRouteArgs ra{};
        ra.ids = d_i0; ra.x = d_x; ra.n_tok = nt; ra.k = K; ra.n_embd = N_IN; ra.n_expert = NE;
        ra.res0 = d_res; ra.cache_base = base; ra.blob = 4096; ra.plan = d_dm0; ra.mode = 1;
        ResidentPlanArgs pa{};
        pa.res = d_res; pa.n_expert = NE; pa.cache_base = base; pa.blob = 4096; pa.dm_plan = d_dm1;
        pa.sh_sigmoid = true;
        if (nt > 1) pa.xh = d_xh;
        for (int i = 0; i < 100; ++i) {
            bf16_gemv_fp32_mmvf_pair(d_x, N_IN, d_wr, d_l0, NE, NE, d_wsh, d_g0, 1, 1, N_IN, nt, s);
            native_router_multi(d_l0, d_i0, d_w0, nt, NE, K, s, true);
            dec_moe_route(ra, s);
            native_router_pair_plan_2048(d_x, N_IN, d_wr, d_l1, d_wsh, d_g1, d_i1, d_w1, nt, true, pa, d_done, s);
        }
        cudaStreamSynchronize(s);
        cudaEvent_t a, b;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        float ms_sep = 0.0f, ms_fused = 0.0f;
        cudaEventRecord(a, s);
        for (int i = 0; i < ITERS; ++i) {
            bf16_gemv_fp32_mmvf_pair(d_x, N_IN, d_wr, d_l0, NE, NE, d_wsh, d_g0, 1, 1, N_IN, nt, s);
            native_router_multi(d_l0, d_i0, d_w0, nt, NE, K, s, true);
            dec_moe_route(ra, s);
        }
        cudaEventRecord(b, s);
        cudaEventSynchronize(b);
        cudaEventElapsedTime(&ms_sep, a, b);
        cudaEventRecord(a, s);
        for (int i = 0; i < ITERS; ++i)
            native_router_pair_plan_2048(d_x, N_IN, d_wr, d_l1, d_wsh, d_g1, d_i1, d_w1, nt, true, pa, d_done, s);
        cudaEventRecord(b, s);
        cudaEventSynchronize(b);
        cudaEventElapsedTime(&ms_fused, a, b);
        cudaEventDestroy(a);
        cudaEventDestroy(b);
        const double us_sep = ms_sep * 1000.0 / ITERS;
        const double us_fused = ms_fused * 1000.0 / ITERS;
        std::printf("bench dm (T=%d, N=%d, NE=%d, K=%d): pair+route+dm_mode1 %.3f us (%.1f GB/s), fused %.3f us (%.1f GB/s)\n",
                    nt, N_IN, NE, K, us_sep, bytes / (us_sep * 1e3), us_fused, bytes / (us_fused * 1e3));
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") do_bench = true;
        else { std::fprintf(stderr, "usage: route_plan_parity [--bench]\n"); return 2; }
    }
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        cudaGetLastError();
        std::printf("route_plan_parity: no CUDA device, skipped\n");
        return 77;
    }
    constexpr int MAXT = kVerifyMaxT, MAXE = 512, MAXK = 10;
    const long long capx = (long long) MAXT * MAXK;
    const size_t plan_words = (size_t) (((4 + (capx + 1) + 2 * capx) + 1) & ~1ll) + 4 * capx + 8;
    std::mt19937 rng(20261204);
    cudaStream_t s;
    cudaStreamCreate(&s);
    float *d_l, *d_l2, *d_w0, *d_w1, *d_x, *d_g0, *d_g1;
    uint16_t *d_wr, *d_wsh;
    int32_t *d_i0, *d_i1, *d_p0, *d_p1, *d_res;
    uint32_t *d_e0, *d_e1, *d_done;
    cudaMalloc(&d_l, MAXT * MAXE * 4);
    cudaMalloc(&d_l2, MAXT * MAXE * 4);
    cudaMalloc(&d_w0, MAXT * MAXK * 4);
    cudaMalloc(&d_w1, MAXT * MAXK * 4);
    cudaMalloc(&d_i0, MAXT * MAXK * 4);
    cudaMalloc(&d_i1, MAXT * MAXK * 4);
    cudaMalloc(&d_p0, plan_words * 4);
    cudaMalloc(&d_p1, plan_words * 4);
    cudaMalloc(&d_res, MAXE * 4);
    cudaMalloc(&d_e0, 4);
    cudaMalloc(&d_e1, 4);
    cudaMalloc(&d_done, 4);
    cudaMemset(d_done, 0, 4);
    constexpr int N_IN = 2048, NE2 = 256, K2 = 8;
    cudaMalloc(&d_x, 8 * N_IN * 4);
    cudaMalloc(&d_wr, NE2 * N_IN * 2);
    cudaMalloc(&d_wsh, N_IN * 2);
    cudaMalloc(&d_g0, 8 * 4);
    cudaMalloc(&d_g1, 8 * 4);
    const uint8_t* base = (const uint8_t*) (uintptr_t) 0x10000000ull;
    long bad = 0, windows = 0;

    auto check_route_plan = [&](int NE, int K, int nt, bool norm, const std::vector<float>& lg,
                                const std::vector<int32_t>& res) {
        cudaMemcpy(d_l, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_res, res.data(), NE * 4, cudaMemcpyHostToDevice);
        cudaMemset(d_p0, 0x5a, plan_words * 4);
        cudaMemset(d_p1, 0x5a, plan_words * 4);
        cudaMemset(d_e0, 0, 4);
        cudaMemset(d_e1, 0, 4);
        native_router_multi(d_l, d_i0, d_w0, nt, NE, K, s, norm);
        resident_plan(d_i0, nt * K, K, d_res, NE, base, nullptr, 4096, d_p0, capx, nullptr, 0, s, d_e0);
        ResidentPlanArgs pa;
        pa.res = d_res; pa.n_expert = NE; pa.cache_base = base; pa.blob = 4096; pa.plan = d_p1; pa.capx = capx;
        pa.plan_err = d_e1;
        native_router_plan(d_l, d_i1, d_w1, nt, NE, K, norm, pa, s);
        if (cudaStreamSynchronize(s) != cudaSuccess) { std::printf("route_plan_parity: CUDA error\n"); std::exit(1); }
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
    };

    for (int it = 0; it < 2000; ++it) {
        const bool big = it % 2 == 1;
        const int NE = big ? 512 : 256, K = big ? 10 : 8;
        const int nt = 1 + (int) (rng() % std::min(MAXT, kRoutePlanMax / K));
        std::vector<float> lg((size_t) nt * NE);
        std::normal_distribution<float> nrm(0.0f, 2.0f);
        for (auto& x : lg) x = nrm(rng);
        std::vector<int32_t> res(NE);
        std::iota(res.begin(), res.end(), 0);
        std::shuffle(res.begin(), res.end(), rng);
        if (it % 5 == 0) res[rng() % NE] = -1;
        check_route_plan(NE, K, nt, true, lg, res);
    }

    // Explicit route_plan_med cases: both norm settings, ties, negative logits, and NaN handling.
    for (const auto& cfg : {std::make_pair(256, 8), std::make_pair(512, 10)}) {
        const int NE = cfg.first, K = cfg.second;
        const int nt_lo = K == 8 ? 5 : 4;
        const int nt_hi = 64 / K;
        std::vector<int32_t> res(NE);
        std::iota(res.begin(), res.end(), 0);
        std::shuffle(res.begin(), res.end(), rng);
        for (int nt = nt_lo; nt <= nt_hi; ++nt) {
            for (bool norm : {true, false}) {
                std::vector<float> lg((size_t) nt * NE, -5.0f);
                for (int t = 0; t < nt; ++t) {
                    if (t % 3 == 0) {
                        std::fill(lg.begin() + (size_t) t * NE, lg.begin() + (size_t) (t + 1) * NE, -3.5f);
                    } else if (t % 3 == 1) {
                        std::normal_distribution<float> neg(-10.0f, 2.0f);
                        for (int e = 0; e < NE; ++e) lg[(size_t) t * NE + e] = neg(rng);
                    } else {
                        std::normal_distribution<float> nrm(0.0f, 2.0f);
                        for (int e = 0; e < NE; ++e) lg[(size_t) t * NE + e] = nrm(rng);
                        lg[(size_t) t * NE + (t * 7) % NE] = std::numeric_limits<float>::quiet_NaN();
                    }
                }
                check_route_plan(NE, K, nt, norm, lg, res);
            }
        }
    }

    // Fused router_pair_plan_2048 bit-identical parity + FP64 CPU reference + invariance checks.
    std::vector<uint16_t> wr((size_t) NE2 * N_IN), wsh(N_IN);
    std::normal_distribution<float> wn(0.0f, 0.05f), xn(0.0f, 1.0f);
    for (auto& v : wr) v = bf16_from_f32(wn(rng));
    for (auto& v : wsh) v = bf16_from_f32(wn(rng));
    // Force exact ties between several router rows.
    for (int r = 10; r < 18; ++r)
        std::copy_n(wr.begin() + 9 * N_IN, N_IN, wr.begin() + (size_t) r * N_IN);
    cudaMemcpy(d_wr, wr.data(), wr.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wsh, wsh.data(), wsh.size() * 2, cudaMemcpyHostToDevice);

    uint16_t* d_xh = nullptr;
    if (cudaMalloc(&d_xh, 8 * N_IN * sizeof(uint16_t)) != cudaSuccess) return 1;
    long pair_bad = 0, pair_windows = 0;
    double max_abs = 0.0, max_rel = 0.0;
    std::vector<float> x8((size_t) 8 * N_IN);
    for (auto& v : x8) v = xn(rng);
    // Token 6 negative-heavy; token 7 includes a NaN input to exercise NaN handling.
    for (int c = 0; c < N_IN; ++c) x8[(size_t) 6 * N_IN + c] = -std::fabs(xn(rng)) - 0.5f;
    x8[(size_t) 7 * N_IN + 17] = std::numeric_limits<float>::quiet_NaN();

    std::vector<int32_t> saved_ids_t0;
    std::vector<float> saved_w_t0;
    std::vector<float> saved_g_t0;
    for (int nt = 1; nt <= 8; ++nt) {
        for (bool norm : {true, false}) {
            for (int miss = 0; miss < 2; ++miss) {
                std::vector<int32_t> res(NE2);
                std::iota(res.begin(), res.end(), 0);
                std::shuffle(res.begin(), res.end(), rng);
                if (miss) res[rng() % NE2] = -1;
                cudaMemcpy(d_x, x8.data(), (size_t) nt * N_IN * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_res, res.data(), NE2 * 4, cudaMemcpyHostToDevice);
                cudaMemset(d_l, 0x5a, (size_t) nt * NE2 * 4);
                cudaMemset(d_l2, 0x5a, (size_t) nt * NE2 * 4);
                cudaMemset(d_g0, 0x5a, (size_t) nt * 4);
                cudaMemset(d_g1, 0x5a, (size_t) nt * 4);
                cudaMemset(d_p0, 0x5a, plan_words * 4);
                cudaMemset(d_p1, 0x5a, plan_words * 4);
                cudaMemset(d_e0, 0, 4);
                cudaMemset(d_e1, 0, 4);
                cudaMemset(d_done, 0, 4);

                bf16_gemv_fp32_mmvf_pair(d_x, N_IN, d_wr, d_l, NE2, NE2, d_wsh, d_g0, 1, 1, N_IN, nt, s);
                native_router_multi(d_l, d_i0, d_w0, nt, NE2, K2, s, norm);
                resident_plan(d_i0, nt * K2, K2, d_res, NE2, base, nullptr, 4096, d_p0, capx, nullptr, 0, s, d_e0);

                ResidentPlanArgs pa;
                pa.res = d_res; pa.n_expert = NE2; pa.cache_base = base; pa.blob = 4096; pa.plan = d_p1; pa.capx = capx;
                pa.plan_err = d_e1;
                if (norm) {
                    pa.xh = d_xh;
                    cudaMemset(d_xh, 0, (size_t) nt * N_IN * sizeof(uint16_t));
                }
                native_router_pair_plan_2048(d_x, N_IN, d_wr, d_l2, d_wsh, d_g1, d_i1, d_w1, nt, norm, pa, d_done, s);
                if (cudaStreamSynchronize(s) != cudaSuccess) { std::printf("route_plan_parity: pair CUDA error\n"); return 1; }

                std::vector<float> l0((size_t) nt * NE2), l1((size_t) nt * NE2), g0(nt), g1(nt);
                std::vector<float> w0((size_t) nt * K2), w1((size_t) nt * K2);
                std::vector<int32_t> i0((size_t) nt * K2), i1((size_t) nt * K2), p0(plan_words), p1(plan_words);
                uint32_t e0 = 0, e1 = 0, done = 99;
                cudaMemcpy(l0.data(), d_l, l0.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(l1.data(), d_l2, l1.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(g0.data(), d_g0, g0.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(g1.data(), d_g1, g1.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(i0.data(), d_i0, i0.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(i1.data(), d_i1, i1.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(w0.data(), d_w0, w0.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(w1.data(), d_w1, w1.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(p0.data(), d_p0, plan_words * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(p1.data(), d_p1, plan_words * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(&e0, d_e0, 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(&e1, d_e1, 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(&done, d_done, 4, cudaMemcpyDeviceToHost);

                const bool ok = std::memcmp(l0.data(), l1.data(), l0.size() * 4) == 0 &&
                                std::memcmp(g0.data(), g1.data(), g0.size() * 4) == 0 &&
                                i0 == i1 &&
                                std::memcmp(w0.data(), w1.data(), w0.size() * 4) == 0 &&
                                p0 == p1 && e0 == e1 && done == 0u;
                if (pa.xh) {
                    std::vector<uint16_t> xh((size_t) nt * N_IN);
                    cudaMemcpy(xh.data(), d_xh, xh.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
                    for (int i = 0; i < nt * N_IN; ++i) {
                        const uint16_t v = xh[xt::xh_pos(i)];
                        if (std::isnan(x8[i]) ? !std::isnan(f32_from_f16(v)) : v != f16_from_f32(x8[i]))
                            ++pair_bad;
                    }
                }
                ++pair_windows;
                if (!ok) ++pair_bad;

                // Batch-width invariance on token 0 (norm=true, no missing expert).
                if (norm && !miss) {
                    if (nt == 1) {
                        saved_ids_t0.assign(i1.begin(), i1.begin() + K2);
                        saved_w_t0.assign(w1.begin(), w1.begin() + K2);
                        saved_g_t0 = {g1[0]};
                    } else if (std::memcmp(saved_ids_t0.data(), i1.data(), K2 * 4) != 0 ||
                               std::memcmp(saved_w_t0.data(), w1.data(), K2 * 4) != 0 ||
                               std::memcmp(saved_g_t0.data(), g1.data(), 4) != 0) {
                        ++pair_bad;
                    }
                    if (nt == 6) {
                        check_pair_cpu_fp64(x8, wr, wsh, nt, N_IN, NE2, l1, g1, max_abs, max_rel);
                        if (!(max_abs < 1e-5 && max_rel < 1e-5)) ++pair_bad;
                    }
                }
            }
        }
    }

    // Position invariance: place token 0's vector at position 5 inside an 8-token window.
    {
        std::vector<float> xs = x8;
        std::copy_n(x8.begin(), N_IN, xs.begin() + (size_t) 5 * N_IN);
        std::vector<int32_t> res(NE2);
        std::iota(res.begin(), res.end(), 0);
        cudaMemcpy(d_x, xs.data(), xs.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_res, res.data(), NE2 * 4, cudaMemcpyHostToDevice);
        cudaMemset(d_done, 0, 4);
        ResidentPlanArgs pa;
        pa.res = d_res; pa.n_expert = NE2; pa.cache_base = base; pa.blob = 4096; pa.plan = d_p1; pa.capx = capx;
        pa.plan_err = d_e1;
        native_router_pair_plan_2048(d_x, N_IN, d_wr, d_l2, d_wsh, d_g1, d_i1, d_w1, 8, true, pa, d_done, s);
        cudaStreamSynchronize(s);
        std::vector<int32_t> i1(8 * K2);
        std::vector<float> w1(8 * K2), g1(8);
        cudaMemcpy(i1.data(), d_i1, i1.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(w1.data(), d_w1, w1.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(g1.data(), d_g1, g1.size() * 4, cudaMemcpyDeviceToHost);
        if (std::memcmp(saved_ids_t0.data(), i1.data() + 5 * K2, K2 * 4) != 0 ||
            std::memcmp(saved_w_t0.data(), w1.data() + 5 * K2, K2 * 4) != 0 ||
            std::memcmp(saved_g_t0.data(), g1.data() + 5, 4) != 0)
            ++pair_bad;
    }

    // GPU0 / GPU0+peer dm_plan + sh_sigmoid parity against bf16_gemv_fp32_mmvf_pair + native_router_multi + dec_moe_route(mode=1).
    DmPlan *d_dm0 = nullptr, *d_dm1 = nullptr;
    unsigned long long* d_soff = nullptr;
    float* d_ones = nullptr;
    int32_t* d_res1_buf = nullptr;
    if (cudaMalloc(&d_dm0, sizeof(DmPlan)) != cudaSuccess || cudaMalloc(&d_dm1, sizeof(DmPlan)) != cudaSuccess ||
        cudaMalloc(&d_soff, NE2 * sizeof(unsigned long long)) != cudaSuccess ||
        cudaMalloc(&d_ones, 8 * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_res1_buf, NE2 * sizeof(int32_t)) != cudaSuccess) {
        cudaFree(d_res1_buf);
        cudaFree(d_ones);
        cudaFree(d_soff);
        cudaFree(d_dm1);
        cudaFree(d_dm0);
        return 1;
    }
    std::vector<unsigned long long> soff(NE2);
    for (int i = 0; i < NE2; ++i) soff[i] = (unsigned long long) i * 7168ull + 512ull;
    cudaMemcpy(d_soff, soff.data(), NE2 * sizeof(unsigned long long), cudaMemcpyHostToDevice);
    long dm_bad = 0, dm_windows = 0;
    std::vector<int32_t> saved_dm_ids_t0;
    std::vector<float> saved_dm_w_t0, saved_dm_g_t0;
    std::vector<int32_t> saved_peer_kind_t0;
    std::vector<int32_t> peer_inv_res0(NE2, -1), peer_inv_res1(NE2, -1);
    for (int i = 0; i < NE2; ++i) {
        if (i % 3 == 0) peer_inv_res0[i] = i;
        else if (i % 3 == 1) peer_inv_res1[i] = i;
    }
    for (int nt = 1; nt <= 8; ++nt) {
        for (bool norm : {true, false}) {
            // 0: all-hit, 1: ~65% hit, 2: all-miss, 3: ~65% hit + slot_off,
            // 4: ~65% GPU0 + peer + CPU, 5: ~65% GPU0 + peer + slot_off,
            // 6: 0% GPU0 / 100% peer, 7: 0% GPU0 / 50% peer + 50% CPU
            for (int mode = 0; mode < 8; ++mode) {
                std::vector<int32_t> res(NE2, -1);
                std::vector<int32_t> res1(NE2, -1);
                const bool use_peer = mode >= 4;
                if (mode != 2) {
                    std::vector<int32_t> slots(NE2);
                    std::iota(slots.begin(), slots.end(), 0);
                    std::shuffle(slots.begin(), slots.end(), rng);
                    const int keep = mode == 0 ? NE2 : (mode >= 6 ? 0 : (NE2 * 65) / 100);
                    for (int i = 0; i < keep; ++i) res[slots[i]] = i;
                    if (use_peer) {
                        const int p_end = (mode == 5 || mode == 6) ? NE2 : (mode == 7 ? NE2 / 2 : (NE2 * 90) / 100);
                        for (int i = keep; i < p_end; ++i) res1[slots[i]] = i - keep;
                        // Also mirror some GPU0 experts on peer (must still classify as kind=0).
                        for (int i = 0; i < keep / 2; ++i) res1[slots[i]] = 1000 + i;
                    }
                }
                const unsigned long long* so = (mode == 3 || mode == 5) ? d_soff : nullptr;
                const int32_t* d_res1 = nullptr;
                if (use_peer) {
                    if (cudaMemcpy(d_res1_buf, res1.data(), NE2 * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
                        ++dm_bad;
                        break;
                    }
                    d_res1 = d_res1_buf;
                }
                cudaMemcpy(d_x, x8.data(), (size_t) nt * N_IN * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_res, res.data(), NE2 * 4, cudaMemcpyHostToDevice);
                cudaMemset(d_l, 0x5a, (size_t) nt * NE2 * 4);
                cudaMemset(d_l2, 0x5a, (size_t) nt * NE2 * 4);
                cudaMemset(d_g0, 0x5a, (size_t) nt * 4);
                cudaMemset(d_g1, 0x5a, (size_t) nt * 4);
                cudaMemset(d_dm0, 0x5a, sizeof(DmPlan));
                cudaMemset(d_dm1, 0x5a, sizeof(DmPlan));
                cudaMemset(d_done, 0, 4);

                bf16_gemv_fp32_mmvf_pair(d_x, N_IN, d_wr, d_l, NE2, NE2, d_wsh, d_g0, 1, 1, N_IN, nt, s);
                native_router_multi(d_l, d_i0, d_w0, nt, NE2, K2, s, norm);
                DmRouteArgs ra{};
                ra.ids = d_i0; ra.x = d_x; ra.n_tok = nt; ra.k = K2; ra.n_embd = N_IN; ra.n_expert = NE2;
                ra.res0 = d_res; ra.res1 = d_res1; ra.cache_base = base; ra.slot_off = so; ra.blob = 4096; ra.plan = d_dm0; ra.mode = 1;
                dec_moe_route(ra, s);
                std::vector<float> ones((size_t) nt, 1.0f);
                cudaMemcpy(d_ones, ones.data(), (size_t) nt * sizeof(float), cudaMemcpyHostToDevice);
                shared_expert_apply_gate(d_x, nullptr, d_g0, d_ones, 1, nt, s, nullptr);

                ResidentPlanArgs pa{};
                pa.res = d_res; pa.res1 = d_res1; pa.n_expert = NE2; pa.cache_base = base; pa.slot_off = so; pa.blob = 4096;
                pa.dm_plan = d_dm1;
                pa.sh_sigmoid = true;
                if (nt > 1) {
                    pa.xh = d_xh;
                    cudaMemset(d_xh, 0, (size_t) nt * N_IN * sizeof(uint16_t));
                }
                native_router_pair_plan_2048(d_x, N_IN, d_wr, d_l2, d_wsh, d_g1, d_i1, d_w1, nt, norm, pa, d_done, s);
                if (cudaStreamSynchronize(s) != cudaSuccess) {
                    std::printf("route_plan_parity: dm pair CUDA error\n");
                    cudaFree(d_res1_buf);
                    cudaFree(d_ones);
                    cudaFree(d_soff);
                    cudaFree(d_dm1);
                    cudaFree(d_dm0);
                    cudaFree(d_xh);
                    return 1;
                }

                std::vector<float> l0((size_t) nt * NE2), l1((size_t) nt * NE2), g0(nt), g1(nt);
                std::vector<float> w0((size_t) nt * K2), w1((size_t) nt * K2);
                std::vector<int32_t> i0((size_t) nt * K2), i1((size_t) nt * K2);
                DmPlan dm0{}, dm1{};
                uint32_t done = 99;
                cudaMemcpy(l0.data(), d_l, l0.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(l1.data(), d_l2, l1.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(g0.data(), d_ones, g0.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(g1.data(), d_g1, g1.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(i0.data(), d_i0, i0.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(i1.data(), d_i1, i1.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(w0.data(), d_w0, w0.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(w1.data(), d_w1, w1.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(&dm0, d_dm0, sizeof(DmPlan), cudaMemcpyDeviceToHost);
                cudaMemcpy(&dm1, d_dm1, sizeof(DmPlan), cudaMemcpyDeviceToHost);
                cudaMemcpy(&done, d_done, 4, cudaMemcpyDeviceToHost);

                const int ng = dm0.counts[0], ne = dm0.counts[1], nent = nt * K2;
                const bool peer_only_ok = mode != 6 || (ng == 0 && ne == 0 && dm1.counts[2] == nent && dm1.counts[3] == 0);
                const bool plan_ok =
                    peer_only_ok &&
                    std::memcmp(dm0.counts, dm1.counts, 4 * sizeof(int32_t)) == 0 &&
                    std::memcmp(dm0.start, dm1.start, (size_t) (ng + 1) * sizeof(int32_t)) == 0 &&
                    (ng == 0 || std::memcmp(dm0.ptr, dm1.ptr, (size_t) ng * sizeof(unsigned long long)) == 0) &&
                    (ne == 0 || (std::memcmp(dm0.dst, dm1.dst, (size_t) ne * sizeof(int32_t)) == 0 &&
                                 std::memcmp(dm0.tok, dm1.tok, (size_t) ne * sizeof(int32_t)) == 0)) &&
                    std::memcmp(dm0.kind, dm1.kind, (size_t) nent * sizeof(int32_t)) == 0;
                const bool ok = std::memcmp(l0.data(), l1.data(), l0.size() * 4) == 0 &&
                                std::memcmp(g0.data(), g1.data(), g0.size() * 4) == 0 &&
                                i0 == i1 &&
                                std::memcmp(w0.data(), w1.data(), w0.size() * 4) == 0 &&
                                plan_ok && done == 0u;
                if (pa.xh) {
                    std::vector<uint16_t> xh((size_t) nt * N_IN);
                    cudaMemcpy(xh.data(), d_xh, xh.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
                    for (int i = 0; i < nt * N_IN; ++i) {
                        const uint16_t v = xh[xt::xh_pos(i)];
                        if (std::isnan(x8[i]) ? !std::isnan(f32_from_f16(v)) : v != f16_from_f32(x8[i]))
                            ++dm_bad;
                    }
                }
                ++dm_windows;
                if (!ok) ++dm_bad;

                if (norm && mode == 1) {
                    if (nt == 1) {
                        saved_dm_ids_t0.assign(i1.begin(), i1.begin() + K2);
                        saved_dm_w_t0.assign(w1.begin(), w1.begin() + K2);
                        saved_dm_g_t0 = {g1[0]};
                    } else if (std::memcmp(saved_dm_ids_t0.data(), i1.data(), K2 * 4) != 0 ||
                               std::memcmp(saved_dm_w_t0.data(), w1.data(), K2 * 4) != 0 ||
                               std::memcmp(saved_dm_g_t0.data(), g1.data(), 4) != 0) {
                        ++dm_bad;
                    }
                }
            }
        }
    }
    // Width and position invariance for dm_plan + sh_sigmoid with GPU0 + peer + CPU residency.
    {
        cudaMemcpy(d_res, peer_inv_res0.data(), NE2 * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_res1_buf, peer_inv_res1.data(), NE2 * sizeof(int32_t), cudaMemcpyHostToDevice);
        for (int nt : {1, 4, 8}) {
            cudaMemcpy(d_x, x8.data(), (size_t) nt * N_IN * 4, cudaMemcpyHostToDevice);
            cudaMemset(d_done, 0, 4);
            ResidentPlanArgs pa{};
            pa.res = d_res; pa.res1 = d_res1_buf; pa.n_expert = NE2; pa.cache_base = base; pa.blob = 4096;
            pa.dm_plan = d_dm1; pa.sh_sigmoid = true;
            native_router_pair_plan_2048(d_x, N_IN, d_wr, d_l2, d_wsh, d_g1, d_i1, d_w1, nt, true, pa, d_done, s);
            cudaStreamSynchronize(s);
            std::vector<int32_t> i1((size_t) nt * K2);
            std::vector<float> w1((size_t) nt * K2), g1(nt);
            DmPlan dm1{};
            cudaMemcpy(i1.data(), d_i1, i1.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(w1.data(), d_w1, w1.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(g1.data(), d_g1, g1.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(&dm1, d_dm1, sizeof(DmPlan), cudaMemcpyDeviceToHost);
            if (nt == 1) {
                saved_peer_kind_t0.assign(dm1.kind, dm1.kind + K2);
            } else if (std::memcmp(saved_peer_kind_t0.data(), dm1.kind, K2 * sizeof(int32_t)) != 0) {
                ++dm_bad;
            }
            if (std::memcmp(saved_dm_ids_t0.data(), i1.data(), K2 * 4) != 0 ||
                std::memcmp(saved_dm_w_t0.data(), w1.data(), K2 * 4) != 0 ||
                std::memcmp(saved_dm_g_t0.data(), g1.data(), 4) != 0)
                ++dm_bad;
        }
        std::vector<float> xs = x8;
        std::copy_n(x8.begin(), N_IN, xs.begin() + (size_t) 5 * N_IN);
        cudaMemcpy(d_x, xs.data(), xs.size() * 4, cudaMemcpyHostToDevice);
        cudaMemset(d_done, 0, 4);
        ResidentPlanArgs pa{};
        pa.res = d_res; pa.res1 = d_res1_buf; pa.n_expert = NE2; pa.cache_base = base; pa.blob = 4096;
        pa.dm_plan = d_dm1; pa.sh_sigmoid = true;
        native_router_pair_plan_2048(d_x, N_IN, d_wr, d_l2, d_wsh, d_g1, d_i1, d_w1, 8, true, pa, d_done, s);
        cudaStreamSynchronize(s);
        std::vector<int32_t> i1(8 * K2);
        std::vector<float> w1(8 * K2), g1(8);
        DmPlan dm1{};
        cudaMemcpy(i1.data(), d_i1, i1.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(w1.data(), d_w1, w1.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(g1.data(), d_g1, g1.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(&dm1, d_dm1, sizeof(DmPlan), cudaMemcpyDeviceToHost);
        if (std::memcmp(saved_dm_ids_t0.data(), i1.data() + 5 * K2, K2 * 4) != 0 ||
            std::memcmp(saved_dm_w_t0.data(), w1.data() + 5 * K2, K2 * 4) != 0 ||
            std::memcmp(saved_dm_g_t0.data(), g1.data() + 5, 4) != 0 ||
            std::memcmp(saved_peer_kind_t0.data(), dm1.kind + 5 * K2, K2 * sizeof(int32_t)) != 0)
            ++dm_bad;
    }

    std::printf("route_plan_parity: %ld plan windows (%ld mismatches), %ld pair_plan windows (%ld mismatches), "
                "%ld dm_plan windows (%ld mismatches), cpu fp64 max_abs %.3e max_rel %.3e\n",
                windows, bad, pair_windows, pair_bad, dm_windows, dm_bad, max_abs, max_rel);
    if (do_bench && bad == 0 && pair_bad == 0 && dm_bad == 0) {
        std::vector<int32_t> res(NE2);
        std::iota(res.begin(), res.end(), 0);
        cudaMemcpy(d_x, x8.data(), x8.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_res, res.data(), NE2 * 4, cudaMemcpyHostToDevice);
        cudaMemset(d_done, 0, 4);
        bench_pair_plan(s, d_x, d_wr, d_wsh, d_l, d_l2, d_g0, d_g1, d_i0, d_i1, d_w0, d_w1, d_p0, d_p1, d_res, d_e0,
                        d_e1, d_done, base, capx);
        for (int i = 0; i < NE2; ++i) res[i] = (i % 3 != 0) ? i : -1;
        cudaMemcpy(d_res, res.data(), NE2 * 4, cudaMemcpyHostToDevice);
        cudaMemset(d_done, 0, 4);
        bench_pair_dm(s, d_x, d_wr, d_wsh, d_l, d_l2, d_g0, d_g1, d_i0, d_i1, d_w0, d_w1, d_dm0, d_dm1, d_res, d_xh,
                      d_done, base);
    }
    cudaFree(d_res1_buf);
    cudaFree(d_ones);
    cudaFree(d_soff);
    cudaFree(d_dm1);
    cudaFree(d_dm0);
    cudaFree(d_xh);
    return (bad == 0 && pair_bad == 0 && dm_bad == 0) ? 0 : 1;
}
