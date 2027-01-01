// src/models/hy4flash/kernels/kernels_parity_indexer.cpp - the Hy4-flash kernels parity test's indexer checks: the
// scores and the selection against the CPU, the selection at long range, and the indexer batch's microbench.
#include "kernels_parity_common.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/models/hy4flash/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::models::hy4flash;

namespace hy4flash_kernels_parity_detail {

// A tiny score change at the cutoff can swap four attention cells. Compare the actual
// selected cells as well as scores when the same queries run alone and in a verify window.
static void test_indexer_windows(const IndexerArgs& a, const uint16_t* keys) {
    constexpr int N = 256, K = 511, longest = 14163;
    const int stride = ((longest + N - 1) / a.pool + 3) & ~3;
    const int cols = a.heads * a.dim, cells = (K + 1) * a.pool;
    const auto saved = rng;
    for (int start : {4108, longest}) {
        // Seeds whose scores have a close pair at the last selected pool.
        rng.seed(start == longest ? 23 : 9);
        float *q = dev(randn(N * cols)), *w = dev(randn(N * a.heads, 0.05f)), *scores = devf(N * stride);
        rng = saved;
        int32_t* picks = dev(std::vector<int32_t>(N * cells));
        std::vector<int32_t> meta;
        for (int pos = start; pos < start + N; ++pos)
            meta.insert(meta.end(), {pos / a.pool, pos - pos % a.pool, pos % a.pool + 1});
        int32_t* dm = dev(meta);
        std::vector<float> single;
        std::vector<int32_t> selected;
        for (int width = 1; width <= kMaxWindow; ++width) {
            // A skipped row must not inherit a previous window's correct result.
            cudaMemset(scores, 0xff, N * stride * sizeof(float));
            cudaMemset(picks, 0xff, N * cells * sizeof(int32_t));
            for (int i = 0; i < N; i += width) {
                const int n = std::min(width, N - i), pools = meta[3 * (i + n - 1)];
                idx_scores_rows(q + i * cols, w + i * a.heads, keys, dm + i * 3, pools, n, a,
                                scores + i * stride, stride, nullptr);
                idx_select_rows(scores + i * stride, stride, dm + i * 3, n, K, a.pool, picks + i * cells, cells, nullptr);
            }
            if (width == 1) {
                single = host(scores, N * stride);
                selected = host(picks, N * cells);
                continue;
            }
            const auto batch = host(scores, N * stride);
            const auto actual = host(picks, N * cells);
            int drift = 0, swaps = 0;
            for (int i = 0; i < N; ++i) {
                drift += std::memcmp(&single[i * stride], &batch[i * stride], meta[3 * i] * sizeof(float)) != 0;
                const int count = K * a.pool + meta[3 * i + 2];
                swaps += std::memcmp(&selected[i * cells], &actual[i * cells], count * sizeof(int32_t)) != 0;
            }
            std::printf("idx window pos=%d width=%d rows=%d score drift=%d cell changes=%d\n", start, width, N, drift, swaps);
            failures += drift || swaps;
        }
        cudaFree(dm);
        cudaFree(q);
        cudaFree(w);
        cudaFree(scores);
        cudaFree(picks);
    }
}

void test_indexer() {
    IndexerArgs a;
    const int D = a.dim, P = a.pool, RING = 16;
    // pooling of 3 groups out of a ring (the groups start at 1228, a multiple of 4)
    std::vector<float> vals = randn((size_t) RING * D), gates = randn((size_t) RING * D), ape = randn((size_t) P * D, 0.3f), nw = randn(D, 0.2f);
    for (auto& v : nw) v += 1.f;
    const int first = 1228, G = 3, NP = 5000;
    float *dv = dev(vals), *dg = dev(gates), *da = dev(ape), *dn = dev(nw);
    uint16_t* dp = nullptr;
    cudaMalloc(&dp, (size_t) (first / P + G) * D * 2);
    idx_pool(dv, dg, da, dn, a, RING, first, G, dp, nullptr);
    std::vector<uint16_t> gh = host(dp + (size_t) (first / P) * D, (size_t) G * D);
    std::vector<float> got(gh.size());
    for (size_t i = 0; i < gh.size(); ++i) got[i] = h2f(gh[i]);
    std::vector<double> ref((size_t) G * D);
    for (int g = 0; g < G; ++g) {
        const int p0 = first + g * P;
        std::vector<double> row(D);
        for (int d = 0; d < D; ++d) {
            double mx = -1e30, s = 0, acc = 0;
            for (int j = 0; j < P; ++j) mx = std::max(mx, (double) gates[(size_t) ((p0 + j) % RING) * D + d] + ape[(size_t) j * D + d]);
            for (int j = 0; j < P; ++j) s += std::exp(gates[(size_t) ((p0 + j) % RING) * D + d] + ape[(size_t) j * D + d] - mx);
            for (int j = 0; j < P; ++j)
                acc += std::exp(gates[(size_t) ((p0 + j) % RING) * D + d] + ape[(size_t) j * D + d] - mx) / s * vals[(size_t) ((p0 + j) % RING) * D + d];
            row[d] = acc;
        }
        double ss = 0;
        for (double v : row) ss += v * v;
        for (int d = 0; d < D; ++d) row[d] = row[d] / std::sqrt(ss / D + a.eps) * nw[d];
        for (int d = 0; d < D; ++d) ref[(size_t) g * D + d] = row[d];
        for (int i = 0; i < a.rope / 2; ++i) {
            const double th = p0 * std::pow((double) a.rope_base, -2.0 * i / a.rope);
            const double x0 = row[D - a.rope + 2 * i], x1 = row[D - a.rope + 2 * i + 1];
            ref[(size_t) g * D + D - a.rope + 2 * i] = x0 * std::cos(th) - x1 * std::sin(th);
            ref[(size_t) g * D + D - a.rope + 2 * i + 1] = x0 * std::sin(th) + x1 * std::cos(th);
        }
    }
    report("idx_pool (3 groups, ring, fp16)", got, ref, 2e-3);   // the keys are rounded to fp16
    // the query rotation of 2 rows
    std::vector<float> qq = randn((size_t) 2 * a.heads * D);
    float* dqq = dev(qq);
    idx_rope_heads(dqq, a, 700, 2, nullptr);
    std::vector<float> qg = host(dqq, qq.size());
    std::vector<double> qr(qq.begin(), qq.end());
    for (int t = 0; t < 2; ++t)
        for (int h = 0; h < a.heads; ++h)
            for (int i = 0; i < a.rope / 2; ++i) {
                const double th = (700 + t) * std::pow((double) a.rope_base, -2.0 * i / a.rope);
                const size_t o = ((size_t) t * a.heads + h) * D + D - a.rope + 2 * i;
                qr[o] = qq[o] * std::cos(th) - qq[o + 1] * std::sin(th);
                qr[o + 1] = qq[o] * std::sin(th) + qq[o + 1] * std::cos(th);
            }
    report("idx_rope_heads (2 rows)", qg, qr, 2e-5);
    // scores and selection over many pools, with ties
    const int K = 511;
    std::vector<float> q = randn((size_t) a.heads * D), w = randn(a.heads, 0.05f), pooled = randn((size_t) NP * D);
    std::vector<uint16_t> ph(pooled.size());
    for (size_t i = 0; i < pooled.size(); ++i) {
        ph[i] = f2h(pooled[i]);
        pooled[i] = h2f(ph[i]);   // the reference reads what the kernel reads
    }
    float *dq = dev(q), *dw = dev(w), *dsc = devf(NP);
    uint16_t* dpool = dev(ph);
    test_indexer_windows(a, dpool);
    idx_scores(dq, dw, dpool, NP, a, dsc, nullptr);
    std::vector<float> sc = host(dsc, NP);
    std::vector<double> rsc(NP);
    for (int p = 0; p < NP; ++p) {
        double t = 0;
        for (int h = 0; h < a.heads; ++h) {
            double d = 0;
            for (int i = 0; i < D; ++i) d += (double) q[(size_t) h * D + i] * pooled[(size_t) p * D + i];
            t += w[h] * std::max(d, 0.0);
        }
        rsc[p] = t;
    }
    report("idx_scores", sc, rsc, 1e-5);
    // Every decode window, then the tiled prompt kernel beyond them. The last of several rows ends in a partial tile.
    for (int rows = 1; rows <= kMaxWindow + 1; ++rows) {
        int pc[kMaxWindow + 1];
        for (int r = 0; r < rows; ++r) pc[r] = r > 0 && r == rows - 1 ? 100 : NP - r * 17;
        std::vector<float> q3, w3;
        std::vector<int32_t> meta3;
        for (int r = 0; r < rows; ++r) {
            q3.insert(q3.end(), q.begin(), q.end());
            w3.insert(w3.end(), w.begin(), w.end());
            meta3.insert(meta3.end(), {pc[r], pc[r] * a.pool, 1});
        }
        float *dq3 = dev(q3), *dw3 = dev(w3), *dsc3 = devf((size_t) rows * NP);
        int32_t* dm3 = dev(meta3);
        idx_scores_rows(dq3, dw3, dpool, dm3, NP, rows, a, dsc3, NP, nullptr);
        std::vector<float> s3 = host(dsc3, (size_t) rows * NP);
        std::vector<float> g3;
        std::vector<double> r3;
        for (int r = 0; r < rows; ++r)
            for (int p = 0; p < pc[r]; ++p) {
                g3.push_back(s3[(size_t) r * NP + p]);
                r3.push_back(rsc[p]);
            }
        char label[64];
        std::snprintf(label, sizeof label, "idx_scores_rows, %s of %d", rows > kMaxWindow ? "tiles" : "window", rows);
        report(label, g3, r3, 1e-5);
        cudaFree(dq3);
        cudaFree(dw3);
        cudaFree(dsc3);
        cudaFree(dm3);
    }
    for (int ties = 0; ties < 2; ++ties) {
        std::vector<float> s2 = sc;
        if (ties)   // many equal scores around the cut
            for (int p = 0; p < NP; ++p) s2[p] = std::floor(s2[p] * 4.f) / 4.f;
        float* ds2 = dev(s2);
        const int tail0 = NP * P, tail_n = 3;
        int32_t* dc = nullptr;
        cudaMalloc(&dc, (size_t) (K * P + tail_n) * 4);
        idx_select(ds2, NP, K, P, tail0, tail_n, dc, nullptr);
        std::vector<int32_t> cells = host(dc, (size_t) K * P + tail_n);
        std::vector<int> order(NP);
        for (int i = 0; i < NP; ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return s2[x] > s2[y]; });
        std::vector<int> pick(order.begin(), order.begin() + K);
        std::sort(pick.begin(), pick.end());
        bool ok = true;
        for (int i = 0; i < K && ok; ++i)
            for (int j = 0; j < P; ++j) ok = ok && cells[(size_t) i * P + j] == pick[i] * P + j;
        for (int j = 0; j < tail_n; ++j) ok = ok && cells[(size_t) K * P + j] == tail0 + j;
        std::printf("%-30s %s\n", ties ? "idx_select (ties)" : "idx_select", ok ? "equal" : "FAIL");
        failures += !ok;
    }
}

// The selection at long range: 262,144 pools (a 1M context), random scores and runs of ties around the cut, by one row and by
// rows of different pool counts, against a stable sort.
// Microbench of a prompt's indexer batch at long range: 64 rows against 131,072 pools (the middle of a 1M prompt), the
// tensor-core scores and the selection.
void bench_indexer_batch() {
    IndexerArgs a;
    const int rows = 64, NP = 131072, K = 511, P = 4, cs = K * P + 8;
    std::vector<float> q = randn((size_t) rows * a.heads * a.dim, 0.1f), w = randn((size_t) rows * a.heads);
    std::vector<float> kf = randn((size_t) NP * a.dim);
    std::vector<uint16_t> keys((size_t) NP * a.dim);
    for (size_t i = 0; i < keys.size(); ++i) keys[i] = f2h(kf[i]);
    std::vector<int32_t> meta;
    for (int r = 0; r < rows; ++r) meta.insert(meta.end(), {NP - r, (NP - r) * P, 1});
    float *dq = dev(q), *dw = dev(w), *ds = devf((size_t) rows * NP);
    uint16_t* dk = dev(keys);
    int32_t *dm = dev(meta), *dc = nullptr;
    cudaMalloc(&dc, (size_t) rows * cs * 4);
    cudaStream_t st;
    cudaStreamCreate(&st);
    cudaEvent_t e0, e1, e2;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventCreate(&e2);
    idx_scores_rows(dq, dw, dk, dm, NP, rows, a, ds, NP, st);
    idx_select_rows(ds, NP, dm, rows, K, P, dc, cs, st);
    cudaEventRecord(e0, st);
    for (int it = 0; it < 10; ++it) idx_scores_rows(dq, dw, dk, dm, NP, rows, a, ds, NP, st);
    cudaEventRecord(e1, st);
    for (int it = 0; it < 10; ++it) idx_select_rows(ds, NP, dm, rows, K, P, dc, cs, st);
    cudaEventRecord(e2, st);
    cudaEventSynchronize(e2);
    float m1 = 0.f, m2 = 0.f;
    cudaEventElapsedTime(&m1, e0, e1);
    cudaEventElapsedTime(&m2, e1, e2);
    const double flop = 2.0 * 2.0 * rows * a.heads * (double) NP * a.dim;   // q in two fp16 halves
    std::printf("%-30s scores %.0f us (%.1f TFLOP/s), select %.0f us, per 64 rows x 131072 pools\n", "indexer batch microbench",
                m1 * 100.f, flop / (m1 / 10.0 * 1e-3) / 1e12, m2 * 100.f);
    cudaFree(dq);
    cudaFree(dw);
    cudaFree(ds);
    cudaFree(dk);
    cudaFree(dm);
    cudaFree(dc);
    cudaStreamDestroy(st);
}

void test_select_long() {
    const int NP = 262144, K = 511, P = 4, tail_n = 2;
    std::vector<int> counts = {NP, NP - 77, 3000, 513};
    for (int ties = 0; ties < 3; ++ties) {
        std::vector<float> s = randn((size_t) NP);
        if (ties == 1)
            for (auto& v : s) v = std::floor(v * 64.f) / 64.f;   // many equal scores around the cut
        if (ties == 2)
            for (int p = 0; p < NP; ++p) s[(size_t) p] = (p % 7 == 0) ? 1.f : -std::fabs(s[(size_t) p]);   // more ties than K at the top
        const int rows = (int) counts.size(), cs = K * P + 8;
        std::vector<float> sr((size_t) rows * NP);
        std::vector<int32_t> meta;
        for (int r = 0; r < rows; ++r) {
            std::copy(s.begin(), s.begin() + counts[(size_t) r], sr.begin() + (size_t) r * NP);
            meta.insert(meta.end(), {counts[(size_t) r], counts[(size_t) r] * P, tail_n});
        }
        float* ds = dev(sr);
        int32_t *dm = dev(meta), *dc = nullptr;
        cudaMalloc(&dc, (size_t) rows * cs * 4);
        idx_select_rows(ds, NP, dm, rows, K, P, dc, cs, nullptr);
        std::vector<int32_t> got = host(dc, (size_t) rows * cs);
        int32_t* d1 = nullptr;
        cudaMalloc(&d1, (size_t) cs * 4);
        idx_select(ds, NP, K, P, NP * P, tail_n, d1, nullptr);
        std::vector<int32_t> one = host(d1, (size_t) cs);
        if (ties == 0) {   // microbench: one row of 262,144 pools, and a decode window of 8 rows
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            float ms1 = 0.f, ms8 = 0.f;
            std::vector<int32_t> m8;
            for (int r = 0; r < 8; ++r) m8.insert(m8.end(), {NP, NP * P, tail_n});
            int32_t* dm8 = dev(m8);
            float* ds8 = devf((size_t) 8 * NP);
            for (int r = 0; r < 8; ++r) basalt::core::device_copy(ds8 + (size_t) r * NP, ds, (size_t) NP * 4, cudaMemcpyDeviceToDevice);
            int32_t* dc8 = nullptr;
            cudaMalloc(&dc8, (size_t) 8 * cs * 4);
            idx_select(ds, NP, K, P, NP * P, tail_n, d1, nullptr);
            cudaEventRecord(e0);
            for (int it = 0; it < 20; ++it) idx_select_rows(ds8, NP, dm8, 1, K, P, dc8, cs, 0);
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            cudaEventElapsedTime(&ms1, e0, e1);
            cudaEventRecord(e0);
            for (int it = 0; it < 20; ++it) idx_select_rows(ds8, NP, dm8, 8, K, P, dc8, cs, 0);
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            cudaEventElapsedTime(&ms8, e0, e1);
            std::printf("%-30s %.1f us per row alone, %.1f us per window of 8 rows\n", "  microbench", ms1 * 1000.f / 20.f, ms8 * 1000.f / 20.f);
            cudaFree(dm8); cudaFree(ds8); cudaFree(dc8);
        }
        bool ok = true;
        for (int r = 0; r < rows; ++r) {
            const int n = counts[(size_t) r];
            std::vector<int> order(n);
            for (int i = 0; i < n; ++i) order[(size_t) i] = i;
            std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return s[(size_t) x] > s[(size_t) y]; });
            std::vector<int> pick(order.begin(), order.begin() + K);
            std::sort(pick.begin(), pick.end());
            for (int i = 0; i < K; ++i)
                for (int j = 0; j < P; ++j) {
                    ok = ok && got[(size_t) r * cs + i * P + j] == pick[(size_t) i] * P + j;
                    if (r == 0) ok = ok && one[(size_t) i * P + j] == pick[(size_t) i] * P + j;
                }
            for (int j = 0; j < tail_n; ++j) ok = ok && got[(size_t) r * cs + K * P + j] == n * P + j;
        }
        std::printf("%-30s %s\n", ties == 0 ? "idx_select 262144 pools" : ties == 1 ? "  ties near the cut" : "  more ties than k", ok ? "equal" : "FAIL");
        failures += !ok;
        cudaFree(ds); cudaFree(dm); cudaFree(dc); cudaFree(d1);
    }
}

// The selection where the top bin with the k-th score holds more pools than the candidate buffer: rows of one repeated score
// and rows of distinct scores, which have a single pool at the cut. The block scans of this path share their warp sums, and a
// race between them depends on the warps' timing, so the same rows are launched many times, each time into cleared cells.
void test_select_crowded_bin() {
    const int rows = 512, NP = 16384, K = 511, P = 4, tail_n = 2, launches = 200;
    const int cs = NP * P + 8;                // a wrong slot stays within its own row
    const int seen = K * P + tail_n + 1;      // a row's cells, and the one behind them that stays clear
    std::vector<float> s((size_t) rows * NP);
    std::vector<int32_t> meta, ref((size_t) rows * seen, -1);
    std::mt19937 gen(5);   // its own, so the tests after this one keep their inputs
    std::uniform_real_distribution<float> in_bin(1.f, 1.2f);
    for (int r = 0; r < rows; ++r) {
        float* row = s.data() + (size_t) r * NP;
        for (int p = 0; p < NP; ++p) row[p] = r % 2 ? in_bin(gen) : 1.f;
        meta.insert(meta.end(), {NP, NP * P, tail_n});
        std::vector<int> pick(NP);
        for (int p = 0; p < NP; ++p) pick[(size_t) p] = p;
        std::stable_sort(pick.begin(), pick.end(), [&](int x, int y) { return row[x] > row[y]; });
        std::sort(pick.begin(), pick.begin() + K);
        int32_t* want = ref.data() + (size_t) r * seen;
        for (int i = 0; i < K * P; ++i) want[i] = pick[(size_t) (i / P)] * P + i % P;
        for (int j = 0; j < tail_n; ++j) want[K * P + j] = NP * P + j;
    }
    float* ds = dev(s);
    int32_t *dm = dev(meta), *dc = nullptr;
    cudaMalloc(&dc, (size_t) rows * cs * 4);
    std::vector<int32_t> got(ref.size());
    int wrong = 0;
    for (int it = 0; it < launches; ++it) {
        cudaMemset(dc, 0xff, (size_t) rows * cs * 4);
        idx_select_rows(ds, NP, dm, rows, K, P, dc, cs, nullptr);
        cudaMemcpy2D(got.data(), (size_t) seen * 4, dc, (size_t) cs * 4, (size_t) seen * 4, rows, cudaMemcpyDeviceToHost);
        wrong += got != ref;
    }
    cudaStream_t st;   // the microbench: launches back to back
    cudaStreamCreate(&st);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0, st);
    for (int it = 0; it < launches; ++it) idx_select_rows(ds, NP, dm, rows, K, P, dc, cs, st);
    cudaEventRecord(e1, st);
    cudaEventSynchronize(e1);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, e0, e1);
    std::printf("%-30s %d of %d launches differ, %.1f us per %d rows x %d pools  %s\n", "idx_select crowded top bin", wrong, launches,
                ms * 1000.f / launches, rows, NP, wrong ? "FAIL" : "equal");
    failures += wrong > 0;
    cudaFree(ds); cudaFree(dm); cudaFree(dc);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaStreamDestroy(st);
}

}  // namespace hy4flash_kernels_parity_detail
