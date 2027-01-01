// tests/kernels/route_tail_skip_parity.cpp - GPU route_tail_skip against CPU reference (RAM-only & SSD-aware).
//
//     build/route_tail_skip_parity [--bench]
#include <cstddef>

#include "basalt/kernels/route_lossy.hpp"

#include <cuda_runtime.h>

#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace basalt::kernels;

namespace {
constexpr int kMaxExperts = 512, kMaxT = 8;
struct Geometry { int experts, top; };
constexpr Geometry kGeometries[] = {{512, 10}, {384, 6}, {512, 16}};

int weight_rank(const std::vector<float>& w, int i, int top) {
    const int base = i - i % top;
    int r = 0;
    for (int j = 0; j < top; ++j) r += w[base + j] > w[i] || (w[base + j] == w[i] && base + j < i);
    return r;
}

void gen_window(std::mt19937& rng, int it, int kExperts, int kTop, int nt, std::vector<int32_t>& ids, std::vector<float>& w) {
    const int pool = kTop + 2 + (int) (rng() % 60);
    ids.resize((size_t) nt * kTop);
    w.resize((size_t) nt * kTop);
    for (int t = 0; t < nt; ++t) {
        std::vector<int32_t> q(pool);
        for (int j = 0; j < pool; ++j) q[j] = (int32_t) (j * 13 % kExperts);
        std::shuffle(q.begin(), q.end(), rng);
        std::vector<float> ww(kTop);
        for (auto& x : ww) x = 0.01f + (float) (rng() % 1000) / 1000.0f;
        if (it % 2 == 0) std::sort(ww.begin(), ww.end(), std::greater<float>());
        if (it % 7 == 0) ww[3] = ww[4];
        for (int j = 0; j < kTop; ++j) { ids[t * kTop + j] = q[j]; w[t * kTop + j] = ww[j]; }
    }
}

void cpu_reference(const std::vector<int32_t>& ids, const std::vector<float>& w,
                   const std::vector<std::vector<int32_t>>& tab, int kTop, int R, float file_frac,
                   std::vector<int32_t>& want, std::vector<float>& wantw, long& want_miss, long& want_drop) {
    const int n = (int) ids.size();
    want = ids; wantw = w; want_miss = 0; want_drop = 0;
    float ram_cap = 0.0f, static_single = 0.0f, static_budget = 0.0f, ssd_scale = 0.0f;
    if (file_frac > 0.0f) route_ssd_tail_params(R, kTop, file_frac, ram_cap, static_single, static_budget, ssd_scale);
    std::vector<uint8_t> tier(n, 0), tail(n, 0);
    std::vector<int> rk(n, 0);
    for (int i = 0; i < n; ++i) {
        const int e = ids[i];
        bool is_held = false, on_file = false;
        for (const auto& t : tab) { is_held |= t[e] >= 0; on_file |= t[e] == ResidentTabs::kInFile; }
        rk[i] = weight_rank(w, i, kTop);
        if (!is_held) tier[i] = on_file ? 2 : 1;
        if (!(ssd_scale > 0.0f)) tail[i] = rk[i] >= R ? 1 : 0;
    }
    if (ssd_scale > 0.0f) {
        for (int base = 0; base + kTop <= n; base += kTop) {
            float wsum = 0.0f;
            if (!route_token_weight_sum(w.data(), base, kTop, n, wsum)) continue;
            float wtail2 = 0.0f, wr = 0.0f;
            for (int j = 0; j < kTop; ++j) {
                const float wj = w[base + j];
                if (rk[base + j] >= R) wtail2 = std::fmaf(wj, wj, wtail2);
                if (rk[base + j] == R) wr = wj;
            }
            const float ssd_budget = static_budget * wsum, file_single = static_single * wsum;
            const float ssd_budget2 = ssd_scale * wtail2, ssd_single2 = ssd_scale * (wr * wr);
            for (int j = 0; j < kTop; ++j) {
                const int i = base + j;
                const float wi = w[i];
                if (tier[i] != 2 || rk[i] == 0 || !(wi <= file_single && wi * wi <= ssd_single2)) continue;
                float cum = wi, cum2 = wi * wi;
                for (int q = 0; q < kTop; ++q) {
                    const int idx = base + q;
                    if (idx != i && tier[idx] == 2 && (w[idx] < wi || (w[idx] == wi && idx > i))) {
                        cum += w[idx]; cum2 = std::fmaf(w[idx], w[idx], cum2);
                    }
                }
                if (cum <= ssd_budget && cum2 <= ssd_budget2) tail[i] = 1;
            }
            for (int j = 0; j < kTop; ++j) {
                const int i = base + j;
                const float wi = w[i];
                if (tier[i] != 1 || rk[i] < R || !(wi <= ram_cap * wsum)) continue;
                float ssd_u = 0.0f, ssd_u2 = 0.0f, cum = wi, cum2 = wi * wi;
                for (int q = 0; q < kTop; ++q) {
                    const int idx = base + q;
                    const float wq = w[idx];
                    if (tier[idx] == 2 && tail[idx] != 0) { ssd_u += wq; ssd_u2 = std::fmaf(wq, wq, ssd_u2); }
                    else if (idx != i && tier[idx] == 1 && (wq < wi || (wq == wi && idx > i))) {
                        cum += wq; cum2 = std::fmaf(wq, wq, cum2);
                    }
                }
                if (!(ssd_u > 0.0f) || (ssd_u + cum <= ssd_budget && ssd_u2 + cum2 <= wtail2)) tail[i] = 1;
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        if (tier[i] == 0) continue;
        ++want_miss;
        bool keep = false;
        for (int j = 0; j < n && !keep; ++j) keep = ids[j] == ids[i] && !tail[j];
        if (!keep) { want[i] = -1; wantw[i] = 0.0f; ++want_drop; }
    }
}
}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        cudaGetLastError();
        std::printf("route_tail_skip_parity: no CUDA device, skipped\n");
        return 77;
    }
    std::mt19937 rng(20261030);
    int32_t *d_ids = nullptr, *d_tab[ResidentTabs::kMax] = {};
    float* d_w = nullptr;
    unsigned long long* d_cnt = nullptr;
    cudaMalloc(&d_ids, kRouteTailSkipMax * 4);
    cudaMalloc(&d_w, kRouteTailSkipMax * 4);
    cudaMalloc(&d_cnt, 3 * 8);
    for (auto& t : d_tab) cudaMalloc(&t, kMaxExperts * 4);

    auto run_random = [&](bool ssd, long& out_bad) {
        long bad = 0, dropped = 0, total = 0, missed = 0;
        for (int it = 0; it < 6000; ++it) {
            const int kExperts = kGeometries[it % 3].experts, kTop = kGeometries[it % 3].top;
            const int nt = 1 + (int) (rng() % kMaxT), n = nt * kTop, R = 1 + (int) (rng() % (kTop - 1));
            const int ntab = 1 + (int) (rng() % ResidentTabs::kMax);
            const float file_frac = ssd ? 0.05f + 0.90f * (float) (rng() % 100) / 100.0f : 0.0f;
            std::vector<std::vector<int32_t>> tab(ntab, std::vector<int32_t>(kExperts));
            for (auto& t : tab)
                for (int e = 0; e < kExperts; ++e) {
                    const uint32_t r = rng() % ((ssd ? 4 : 3) + ntab);
                    t[e] = r == 0 ? e : (ssd && r == 1 ? ResidentTabs::kInFile : -1);
                }
            std::vector<int32_t> ids, want, gi(n);
            std::vector<float> w, wantw, gw(n);
            gen_window(rng, it, kExperts, kTop, nt, ids, w);
            long want_miss = 0, want_drop = 0;
            cpu_reference(ids, w, tab, kTop, R, file_frac, want, wantw, want_miss, want_drop);
            ResidentTabs held;
            for (int q = 0; q < ntab; ++q) {
                cudaMemcpy(d_tab[q], tab[q].data(), kExperts * 4, cudaMemcpyHostToDevice);
                held.add(d_tab[q]);
            }
            cudaMemcpy(d_ids, ids.data(), n * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_w, w.data(), n * 4, cudaMemcpyHostToDevice);
            cudaMemset(d_cnt, 0, 3 * 8);
            if (ssd) route_tail_skip(d_ids, d_w, held, n, kTop, R, kExperts, d_cnt, nullptr, file_frac);
            else route_tail_skip(d_ids, d_w, held, n, kTop, R, kExperts, d_cnt, nullptr);
            unsigned long long c[3] = {};
            cudaMemcpy(gi.data(), d_ids, n * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(gw.data(), d_w, n * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(c, d_cnt, sizeof c, cudaMemcpyDeviceToHost);
            for (int i = 0; i < n; ++i) bad += gi[i] != want[i] || std::memcmp(&gw[i], &wantw[i], 4) != 0;
            bad += (long) c[0] != n || (long) c[1] != want_miss || (long) c[2] != want_drop;
            total += n; missed += want_miss; dropped += want_drop;
        }
        std::printf("route_tail_skip%s_parity: %ld of %ld entries dropped (%ld held by no GPU), %ld mismatches\n",
                    ssd ? "_ssd" : "", dropped, total, missed, bad);
        out_bad += bad;
    };

    long bad = 0;
    run_random(false, bad);
    run_random(true, bad);

    // Deterministic 80.6% SSD offload GPU check (R=4, k=6, ssd_scale=1.403): cross-token rank-0 rescue + RAM backoff.
    {
        constexpr int kTop = 6, kE = 384;
        std::vector<int32_t> t0(kE, ResidentTabs::kInFile);
        for (int e = 0; e < 12; ++e) t0[e] = e;
        for (int e = 12; e < 84; ++e) t0[e] = -1;
        cudaMemcpy(d_tab[0], t0.data(), kE * 4, cudaMemcpyHostToDevice);
        ResidentTabs held; held.add(d_tab[0]);
        std::vector<int32_t> ids2 = {200, 201, 202, 203, 204, 205, 204, 210, 211, 212, 213, 214, 15, 220, 16, 17, 18, 20}, gi2(18);
        std::vector<float> w2 = {0.50f, 0.20f, 0.12f, 0.08f, 0.06f, 0.04f,
                                 0.50f, 0.17f, 0.12f, 0.10f, 0.06f, 0.05f,
                                 0.48f, 0.08f, 0.16f, 0.14f, 0.08f, 0.06f};
        cudaMemcpy(d_ids, ids2.data(), 18 * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, w2.data(), 18 * 4, cudaMemcpyHostToDevice);
        cudaMemset(d_cnt, 0, 3 * 8);
        route_tail_skip(d_ids, d_w, held, 18, kTop, 4, kE, d_cnt, nullptr, 0.806f);
        cudaMemcpy(gi2.data(), d_ids, 18 * 4, cudaMemcpyDeviceToHost);
        bad += gi2[0] != 200 || gi2[1] != 201 || gi2[2] != 202 || gi2[3] != 203 || gi2[4] != 204 || gi2[5] != -1;
        bad += gi2[6] != 204 || gi2[7] != 210 || gi2[8] != 211 || gi2[9] != 212 || gi2[10] != -1 || gi2[11] != -1;
        bad += gi2[12] != 15 || gi2[13] != -1 || gi2[14] != 16 || gi2[15] != 17 || gi2[16] != 18 || gi2[17] != 20;
    }

    // Deterministic 4-GPU check: GPU hit in t1 overrides kInFile in t0; kInFile in t2/t3 detected and dropped.
    {
        constexpr int kTop = 6, kE = 384;
        std::vector<int32_t> t0(kE, -1), t1(kE, -1), t2(kE, -1), t3(kE, -1);
        t0[50] = ResidentTabs::kInFile; t1[50] = 7; t2[60] = ResidentTabs::kInFile; t3[61] = ResidentTabs::kInFile;
        ResidentTabs held;
        const std::vector<int32_t>* tabs[4] = {&t0, &t1, &t2, &t3};
        for (int q = 0; q < 4; ++q) { cudaMemcpy(d_tab[q], tabs[q]->data(), kE * 4, cudaMemcpyHostToDevice); held.add(d_tab[q]); }
        std::vector<int32_t> ids3 = {10, 50, 60, 61, 11, 12}, gi3(6);
        std::vector<float> w3 = {0.50f, 0.05f, 0.05f, 0.05f, 0.20f, 0.15f};
        cudaMemcpy(d_ids, ids3.data(), 6 * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, w3.data(), 6 * 4, cudaMemcpyHostToDevice);
        cudaMemset(d_cnt, 0, 3 * 8);
        route_tail_skip(d_ids, d_w, held, 6, kTop, 4, kE, d_cnt, nullptr, 0.80f);
        cudaMemcpy(gi3.data(), d_ids, 6 * 4, cudaMemcpyDeviceToHost);
        bad += gi3[0] != 10 || gi3[1] != 50 || gi3[2] != -1 || gi3[3] != -1 || gi3[4] != 11 || gi3[5] != 12;
    }

    if (bench) {
        ResidentTabs held;
        for (auto* t : d_tab) held.add(t);
        constexpr int kTop = 16, kRuns = 2000;
        std::vector<int32_t> ids(kMaxT * kTop);
        std::vector<float> w(kMaxT * kTop, 0.1f);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (rng() % kMaxExperts);
        cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
        cudaStream_t s; cudaStreamCreate(&s);
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        for (const float ff : {0.0f, 0.5f}) {
            for (int i = 0; i < 100; ++i) route_tail_skip(d_ids, d_w, held, kMaxT * kTop, kTop, 7, kMaxExperts, d_cnt, s, ff);
            cudaStreamSynchronize(s);
            cudaEventRecord(a, s);
            for (int i = 0; i < kRuns; ++i) route_tail_skip(d_ids, d_w, held, kMaxT * kTop, kTop, 7, kMaxExperts, d_cnt, s, ff);
            cudaEventRecord(b, s);
            cudaEventSynchronize(b);
            float ms = 0; cudaEventElapsedTime(&ms, a, b);
            std::printf("route_tail_skip_parity: bench %d-token window, top 16, 4 tables (%s): %.2f us per launch\n",
                        kMaxT, ff > 0.0f ? "SSD" : "RAM", 1000.0 * ms / kRuns);
        }
        cudaEventDestroy(a); cudaEventDestroy(b); cudaStreamDestroy(s);
    }
    for (auto* t : d_tab) cudaFree(t);
    cudaFree(d_ids); cudaFree(d_w); cudaFree(d_cnt);
    return bad ? 1 : 0;
}
