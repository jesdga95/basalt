// tests/models/qwen4exp/kernels/qsa_scores_parity.cpp - the decode indexer (block scores, then the cluster top-k): the scores bitwise against
// the per-block reference kernel and within double-precision error of a CPU reference, at the real indexer geometry (tails
// with and without cells, solo and segmented windows). A row must score the same at every window width. Selection
// must match the reference top-k on continuous, tied and equal scores. The last section prints
// a microbench line per kernel with the keys warm in L2 and flushed from it.
//   qsa_scores_parity [iters]
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
template <typename T> void up(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up"); }
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}
const k::QsaShapes S_ = k::qsa_real_shapes();
const int IQ = (int) S_.idx_n_head, ID = (int) S_.idx_dim, R = (int) S_.idx_block;
int g_fail = 0;
const int64_t MAXB = 32769;   // 131,076 cells

double time_us(cudaStream_t st, int iters, char* flush, size_t flush_n, const std::function<void()>& call) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    double tot = 0;
    for (int it = 0; it < iters; ++it) {
        if (flush) ck(cudaMemsetAsync(flush, it, flush_n, st), "flush");
        cudaEventRecord(e0, st);
        call();
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        tot += ms;
    }
    return tot / iters * 1000.0;
}

// The prompt scorer rounds its operands to BF16. Random multiples of 1/32 keep all products and
// sums exact, so a misplaced score or a changed head sum cannot hide behind an error tolerance.
void prompt_scores(cudaStream_t st) {
    if (!k::qsa_block_scores_bf16_ready(S_)) return;
    constexpr int rows = 37, cols = 8195;
    std::mt19937 rng(21);
    auto fill = [&](std::vector<float>& x) {
        for (auto& v : x) v = ((int) (rng() % 63) - 31) / 32.f;
    };
    std::vector<float> keys(cols * ID), q(rows * IQ * ID), dead(ID);
    fill(keys);
    fill(q);
    fill(dead);
    std::vector<int32_t> steps(rows * k::kStepCount);
    const int lengths[] = {0, 1, 31, 32, 33, 63, 64, 65, 4097, 8193};
    for (int r = 0; r < rows; ++r) {
        const int n = lengths[r % 10];
        steps[r * k::kStepCount + k::kStepNBid] = n;
        steps[r * k::kStepCount + k::kStepNKv] = n * R;
    }
    auto* dk = dalloc<float>(keys.size());
    auto* dq = dalloc<float>(q.size());
    auto* dd = dalloc<float>(dead.size());
    auto* ds = dalloc<int32_t>(steps.size());
    auto* out = dalloc<float>(rows * cols);
    up(dk, keys);
    up(dq, q);
    up(dd, dead);
    up(ds, steps);
    auto run = [&](int first, int count) {
        ck(cudaMemsetAsync(out, 0xff, count * cols * sizeof(float), st), "clear");
        if (!k::qsa_block_scores_bf16(dk, ID, dd, dq + first * IQ * ID, ds + first * k::kStepCount, count,
                                      cols, S_, out, st, cols)) ++g_fail;
        ck(cudaStreamSynchronize(st), "prompt scores");
        return down(out, count * cols);
    };
    const auto batch = run(0, rows);
    double abs_err = 0, rel_err = 0;
    int diff = 0;
    for (int r = 0; r < rows; ++r) {
        const auto single = run(r, 1);
        const float* row = batch.data() + r * cols;
        diff += std::memcmp(single.data(), row, cols * sizeof(float)) != 0;
        const int n = steps[r * k::kStepCount + k::kStepNBid];
        for (int b = 0; b <= n; ++b) {
            const float* key = b == n ? dead.data() : keys.data() + b * ID;
            double ref = 0;
            for (int h = 0; h < IQ; ++h) {
                double dot = 0;
                for (int i = 0; i < ID; ++i) dot += (double) key[i] * q[(r * IQ + h) * ID + i];
                ref += std::max(0., dot);
            }
            const double e = std::abs(row[b] - ref);
            abs_err = std::max(abs_err, e);
            rel_err = std::max(rel_err, e / std::max(1e-12, ref));
            if (row[b] != ref) ++g_fail;
        }
        for (int b = n + 1; b < cols; ++b) if (!std::isnan(row[b])) ++g_fail;
    }
    if (diff) ++g_fail;
    std::printf("prompt scores: CPU max abs %.3g rel %.3g, %d rows differ by position or width\n", abs_err, rel_err, diff);
    for (void* p : {(void*) dk, (void*) dq, (void*) dd, (void*) ds, (void*) out}) ck(cudaFree(p), "free");
}

}  // namespace

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 200;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> pooled((size_t) MAXB * ID), dead(ID);
    for (auto& x : pooled) x = nd(rng);
    for (auto& x : dead) x = nd(rng);
    float *d_pooled = dalloc<float>(pooled.size()), *d_dead = dalloc<float>(dead.size());
    up(d_pooled, pooled);
    up(d_dead, dead);
    constexpr int solo_rows = 2 * k::kVerifySegMaxT;
    const int64_t stride = 132096 / R + 1;
    float* d_q = dalloc<float>((size_t) solo_rows * IQ * ID);
    int32_t* d_steps = dalloc<int32_t>(solo_rows * k::kStepCount);
    float *d_a = dalloc<float>((size_t) solo_rows * stride), *d_b = dalloc<float>((size_t) solo_rows * stride);
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");

    prompt_scores(st);
    struct Case { const char* label; int nq; std::vector<int> nbid; std::vector<int> nkv; };
    std::vector<Case> cases = {
        {"1 row, 12.5k blocks, tail", 1, {12500}, {50003}},
        {"3 rows, tail and none", 3, {12500, 12501, 12501}, {50003, 50004, 50006}},
        {"8 rows, mixed lengths", 8, {16000, 100, 31, 32, 33, 8000, 12500, 1}, {64001, 401, 126, 129, 134, 32002, 50000, 4}},
        {"2 rows, n_bid 0 and 1", 2, {0, 1}, {1, 5}},
        {"5 rows, 63..65 blocks", 5, {63, 64, 65, 95, 96}, {253, 257, 261, 383, 386}},
        {"5 rows at 131K", 5, {32763, 32764, 32764, 32765, 32766}, {131055, 131057, 131058, 131063, 131066}},
        {"6 rows at 131K, tails", 6, {32760, 32761, 32762, 32763, 32764, 32765}, {131040, 131045, 131050, 131053, 131059, 131063}},
        {"7 rows at 131K and short", 7, {32766, 32766, 1000, 32767, 0, 32767, 32768}, {131064, 131065, 4001, 131068, 2, 131071, 131072}},
        {"8 rows at 131K", 8, {32761, 32762, 32763, 32764, 32765, 32766, 32767, 32768}, {131044, 131049, 131053, 131058, 131061, 131066, 131070, 131072}},
    };
    // Span the change from selecting every key to ranking blocks, including partial final blocks.
    for (int rows : {int(k::kVerifySegMaxT), solo_rows}) {
        Case& wide = cases.emplace_back(Case{"wide, selection threshold", rows, {}, {}});
        for (int i = 0; i < rows; ++i) {
            const int cells = (int) S_.idx_top_k - rows / 2 + i;
            wide.nkv.push_back(cells);
            wide.nbid.push_back(cells / R);
        }
    }
    for (const Case& c : cases) {
        std::vector<float> q((size_t) c.nq * IQ * ID);
        for (auto& x : q) x = nd(rng);
        std::vector<int32_t> steps((size_t) c.nq * k::kStepCount, 0);
        for (int i = 0; i < c.nq; ++i) {
            steps[i * k::kStepCount + k::kStepNKv] = c.nkv[i];
            steps[i * k::kStepCount + k::kStepNBid] = c.nbid[i];
            steps[i * k::kStepCount + k::kStepWidth] = c.nq >= k::kVerifySegMaxT ? (int) k::qsa_selection_width(c.nkv[i], S_) : 1;
        }
        up(d_q, q);
        up(d_steps, steps);
        const int64_t active = *std::max_element(c.nbid.begin(), c.nbid.end()) + 1;
        ck(cudaMemset(d_a, 0, (size_t) c.nq * MAXB * 4), "z");
        ck(cudaMemset(d_b, 0, (size_t) c.nq * MAXB * 4), "z");
        k::qsa_block_scores(d_pooled, (int64_t) ID, d_dead, d_q, d_steps, c.nq, MAXB, S_, d_a, st, -1, true);        // the decode entry
        k::qsa_block_scores(d_pooled, (int64_t) ID, d_dead, d_q, d_steps, c.nq, MAXB, S_, d_b, st, active, false);   // the reference kernel
        ck(cudaStreamSynchronize(st), "sync");
        const auto got = down(d_a, (size_t) c.nq * MAXB), ref = down(d_b, (size_t) c.nq * MAXB);
        const bool same = std::memcmp(got.data(), ref.data(), got.size() * 4) == 0;
        // CPU reference in double over the blocks each query reaches
        double max_abs = 0, max_rel = 0;
        for (int i = 0; i < c.nq; ++i)
            for (int b = 0; b <= c.nbid[i]; ++b) {
                const float* key = b == c.nbid[i] ? dead.data() : pooled.data() + (size_t) b * ID;
                double sc = 0;
                for (int h = 0; h < IQ; ++h) {
                    double d = 0;
                    for (int j = 0; j < ID; ++j) d += (double) key[j] * q[((size_t) i * IQ + h) * ID + j];
                    sc += d > 0 ? d : 0;
                }
                if (b == c.nbid[i] && c.nkv[i] % R != 0) sc += 1e9;
                const double g = got[(size_t) i * MAXB + b];
                max_abs = std::max(max_abs, std::fabs(g - sc));
                max_rel = std::max(max_rel, std::fabs(g - sc) / std::max(1.0, std::fabs(sc)));
            }
        const bool ok = same && max_rel < 1e-5;
        g_fail += !ok;
        std::printf("%-30s decode vs reference: %s; vs CPU double: max |d| %.3g, max rel %.3g  %s\n", c.label,
                    same ? "bitwise" : "DIFFERS", max_abs, max_rel, ok ? "ok" : "FAIL");
    }

    {   // width invariance: a query's scores at every solo verifier width are its scores alone (the window kernels differ by
        // width), at the session stride (10 layers' rows interleaved) and 129K cells
        const int L = 10, nq = solo_rows;
        const int64_t ps = (int64_t) ID * L, mb = stride;
        std::vector<float> kh((size_t) mb * ps);
        for (auto& x : kh) x = nd(rng);
        float* d_k = dalloc<float>(kh.size());
        up(d_k, kh);
        std::vector<float> q((size_t) nq * IQ * ID);
        for (auto& x : q) x = nd(rng);
        up(d_q, q);
        std::vector<int32_t> steps((size_t) nq * k::kStepCount, 0);
        for (int i = 0; i < nq; ++i) {
            const int64_t nkv = 132096 - nq + 1 + i;
            steps[i * k::kStepCount + k::kStepNKv] = (int32_t) nkv;
            steps[i * k::kStepCount + k::kStepNBid] = (int32_t) (nkv / R);
            steps[i * k::kStepCount + k::kStepWidth] = 1;
        }
        up(d_steps, steps);
        int bad = 0;
        for (int w = 1; w <= nq; ++w) {
            ck(cudaMemset(d_a, 0, (size_t) w * mb * 4), "z");
            k::qsa_block_scores(d_k, ps, d_dead, d_q, d_steps, w, mb, S_, d_a, st, -1, true);
            ck(cudaStreamSynchronize(st), "sync");
            const auto got = down(d_a, (size_t) w * mb);
            if (w == nq) {   // and the reference kernel at this stride
                ck(cudaMemset(d_b, 0, (size_t) w * mb * 4), "z");
                k::qsa_block_scores(d_k, ps, d_dead, d_q, d_steps, w, mb, S_, d_b, st, mb, false);
                ck(cudaStreamSynchronize(st), "sync");
                const auto ref = down(d_b, (size_t) w * mb);
                bad += std::memcmp(got.data(), ref.data(), got.size() * 4) != 0;
            }
            for (int i = 0; i < w; ++i) {
                ck(cudaMemset(d_b, 0, (size_t) mb * 4), "z");
                k::qsa_block_scores(d_k, ps, d_dead, d_q + (size_t) i * IQ * ID, d_steps + i * k::kStepCount, 1, mb, S_, d_b, st, -1, true);
                ck(cudaStreamSynchronize(st), "sync");
                const auto one = down(d_b, (size_t) mb);
                bad += std::memcmp(got.data() + (size_t) i * mb, one.data(), (size_t) mb * 4) != 0;
            }
        }
        g_fail += bad != 0;
        std::printf("%-30s every row of windows 1..%d vs the row alone and the reference: %s  %s\n", "width invariance, 129K", nq, bad ? "DIFFERS" : "bitwise",
                    bad ? "FAIL" : "ok");
        ck(cudaFree(d_k), "free");
    }

    {   // the segment entry: rows on two slots with different keys and lengths, against the reference kernel per slot
        const int nq = 6;
        std::vector<float> pooled2((size_t) MAXB * ID), dead2(ID);
        for (auto& x : pooled2) x = nd(rng);
        for (auto& x : dead2) x = nd(rng);
        float *d_p2 = dalloc<float>(pooled2.size()), *d_dd2 = dalloc<float>(dead2.size());
        up(d_p2, pooled2);
        up(d_dd2, dead2);
        k::QsaSegSlot slots[2];
        slots[0].pooled = d_pooled; slots[0].dead = d_dead; slots[0].pooled_stride = (int32_t) ID;
        slots[1].pooled = d_p2; slots[1].dead = d_dd2; slots[1].pooled_stride = (int32_t) ID;
        k::QsaSegSlot* d_slots = dalloc<k::QsaSegSlot>(2);
        ck(cudaMemcpy(d_slots, slots, sizeof slots, cudaMemcpyHostToDevice), "slots");
        std::vector<k::QsaSeg> rows(16);
        for (int i = 0; i < 16; ++i) { rows[i].slot = i < 3 ? 0 : 1; rows[i].first = 0; rows[i].len = 16; }
        k::QsaSeg* d_rows = dalloc<k::QsaSeg>(16);
        up(d_rows, rows);
        k::QsaSegTable tab;
        tab.slots = d_slots; tab.rows = d_rows; tab.segs = d_rows; tab.n_rows = 16; tab.n_seg = 2;
        const int nkv[nq] = {50003, 50004, 50005, 31001, 31002, 31003};
        std::vector<int32_t> steps((size_t) nq * k::kStepCount, 0);
        for (int i = 0; i < nq; ++i) {
            steps[i * k::kStepCount + k::kStepNKv] = nkv[i];
            steps[i * k::kStepCount + k::kStepNBid] = nkv[i] / R;
            steps[i * k::kStepCount + k::kStepWidth] = 1;
        }
        std::vector<float> qq((size_t) nq * IQ * ID);
        for (auto& x : qq) x = nd(rng);
        up(d_q, qq);
        up(d_steps, steps);
        ck(cudaMemset(d_a, 0, (size_t) nq * MAXB * 4), "z");
        k::qsa_block_scores_seg(tab, d_q, d_steps, nq, MAXB, S_, d_a, st, true);
        ck(cudaStreamSynchronize(st), "sync");
        const auto got = down(d_a, (size_t) nq * MAXB);
        bool same = true;
        for (int i = 0; i < nq; ++i) {   // one reference call per row: its slot's keys, its own count
            ck(cudaMemset(d_b, 0, (size_t) MAXB * 4), "z");
            k::qsa_block_scores(slots[rows[i].slot].pooled, (int64_t) ID, slots[rows[i].slot].dead, d_q + (size_t) i * IQ * ID,
                                d_steps + i * k::kStepCount, 1, MAXB, S_, d_b, st, nkv[i] / R + 1, false);
            ck(cudaStreamSynchronize(st), "sync");
            const auto ref = down(d_b, (size_t) MAXB);
            same = same && std::memcmp(got.data() + (size_t) i * MAXB, ref.data(), (size_t) MAXB * 4) == 0;
        }
        g_fail += !same;
        std::printf("%-30s segment vs reference: %s  %s\n", "6 rows on 2 slots", same ? "bitwise" : "DIFFERS", same ? "ok" : "FAIL");
        {
            const size_t flush_n = 256u << 20;
            char* flush = dalloc<char>(flush_n);
            for (int cold = 0; cold < 2; ++cold) {
                const double us = time_us(st, iters, cold ? flush : nullptr, flush_n,
                                          [&] { k::qsa_block_scores_seg(tab, d_q, d_steps, nq, MAXB, S_, d_a, st, true); });
                std::printf("bench segment scores keys %-5s: %7.2f us/call\n", cold ? "cold" : "warm", us);
            }
            for (int64_t ctx : {40960, 131072}) {   // the same 6 rows on 2 slots at the serving depths
                for (int i = 0; i < nq; ++i) {
                    const int64_t n = ctx - 1 - i % 3;
                    steps[i * k::kStepCount + k::kStepNKv] = (int32_t) n;
                    steps[i * k::kStepCount + k::kStepNBid] = (int32_t) (n / R);
                    steps[i * k::kStepCount + k::kStepWidth] = (int) k::qsa_selection_width(n, S_);
                }
                up(d_steps, steps);
                for (int cold = 0; cold < 2; ++cold) {
                    const double us = time_us(st, iters, cold ? flush : nullptr, flush_n,
                                              [&] { k::qsa_block_scores_seg(tab, d_q, d_steps, nq, MAXB, S_, d_a, st, true); });
                    std::printf("bench segment scores 6 rows on 2 slots, %6lld cells, keys %-5s: %7.2f us/call\n",
                                (long long) ctx, cold ? "cold" : "warm", us);
                }
            }
            ck(cudaFree(flush), "free");
        }
        ck(cudaFree(d_p2), "free");
        ck(cudaFree(d_dd2), "free");
        ck(cudaFree(d_slots), "free");
        ck(cudaFree(d_rows), "free");
    }

    {   // segment edge cases: width invariance across 1..8 rows/slot (NQ=4 and NQ=8), non-contiguous repeated slots,
        // slot < 0 holes, exact-capacity pooled buffers (no spare rows past n_bid), null pooled when n_bid == 0,
        // nq > kQsaSegMaxRows chunking, max_blocks == 0, and all-identity skip_identity
        const int L = 10;
        const int64_t ps = (int64_t) ID * L, mb_s = 1025;
        std::vector<float> p0((size_t) mb_s * ps), p1((size_t) mb_s * ps), dd0(ID), dd1(ID);
        for (auto& x : p0) x = nd(rng);
        for (auto& x : p1) x = nd(rng);
        for (auto& x : dd0) x = nd(rng);
        for (auto& x : dd1) x = nd(rng);
        float *d_p0 = dalloc<float>(p0.size()), *d_p1 = dalloc<float>(p1.size());
        float *d_dd0 = dalloc<float>(ID), *d_dd1 = dalloc<float>(ID);
        up(d_p0, p0); up(d_p1, p1); up(d_dd0, dd0); up(d_dd1, dd1);
        k::QsaSegSlot sl_h[2];
        sl_h[0].pooled = d_p0; sl_h[0].dead = d_dd0; sl_h[0].pooled_stride = (int32_t) ps;
        sl_h[1].pooled = d_p1; sl_h[1].dead = d_dd1; sl_h[1].pooled_stride = (int32_t) ps;
        k::QsaSegSlot* d_sl = dalloc<k::QsaSegSlot>(2);
        ck(cudaMemcpy(d_sl, sl_h, sizeof sl_h, cudaMemcpyHostToDevice), "slots");

        // (a) 1..8 rows/slot width invariance + CPU double parity at interleaved stride (exercises NQ=4 and NQ=8)
        int bad_w = 0;
        double seg_abs = 0, seg_rel = 0;
        const int nq8 = 16;
        std::vector<float> q16((size_t) nq8 * IQ * ID);
        for (auto& x : q16) x = nd(rng);
        up(d_q, q16);
        std::vector<int32_t> st16((size_t) nq8 * k::kStepCount, 0);
        for (int i = 0; i < nq8; ++i) {
            const int nkv = (i < 8 ? 4088 : 3060) + (i % 8);
            st16[i * k::kStepCount + k::kStepNKv] = nkv;
            st16[i * k::kStepCount + k::kStepNBid] = nkv / R;
            st16[i * k::kStepCount + k::kStepWidth] = 1;
        }
        up(d_steps, st16);
        k::QsaSeg* d_r16 = dalloc<k::QsaSeg>(nq8);
        std::vector<k::QsaSeg> r16(nq8);
        for (int w : {1, 2, 4, 5, 7, 8}) {
            const int tot = 2 * w;
            for (int i = 0; i < tot; ++i) r16[i] = {i < w ? 0 : 1, 0, tot, 0};
            up(d_r16, r16);
            k::QsaSegTable tab{d_sl, d_r16, d_r16, tot, 2};
            ck(cudaMemset(d_a, 0, (size_t) tot * mb_s * 4), "z");
            k::qsa_block_scores_seg(tab, d_q, d_steps, tot, mb_s, S_, d_a, st, true);
            ck(cudaStreamSynchronize(st), "sync");
            const auto got = down(d_a, (size_t) tot * mb_s);
            for (int i = 0; i < tot; ++i) {
                const int sidx = r16[i].slot;
                const int nkv = st16[i * k::kStepCount + k::kStepNKv];
                const int nbid = st16[i * k::kStepCount + k::kStepNBid];
                ck(cudaMemset(d_b, 0, (size_t) mb_s * 4), "z");
                k::qsa_block_scores(sl_h[sidx].pooled, ps, sl_h[sidx].dead, d_q + (size_t) i * IQ * ID,
                                    d_steps + i * k::kStepCount, 1, mb_s, S_, d_b, st, nbid + 1, false);
                ck(cudaStreamSynchronize(st), "sync");
                const auto ref = down(d_b, (size_t) mb_s);
                bad_w += std::memcmp(got.data() + (size_t) i * mb_s, ref.data(), (size_t) mb_s * 4) != 0;
                if (w == 8) {
                    const auto& ph = sidx == 0 ? p0 : p1;
                    const auto& dh = sidx == 0 ? dd0 : dd1;
                    for (int b = 0; b <= nbid; ++b) {
                        const float* key = b == nbid ? dh.data() : ph.data() + (size_t) b * ps;
                        double sc = 0;
                        for (int h = 0; h < IQ; ++h) {
                            double d = 0;
                            for (int j = 0; j < ID; ++j) d += (double) key[j] * q16[((size_t) i * IQ + h) * ID + j];
                            sc += d > 0 ? d : 0;
                        }
                        if (b == nbid && nkv % R != 0) sc += 1e9;
                        const double g = got[(size_t) i * mb_s + b];
                        seg_abs = std::max(seg_abs, std::fabs(g - sc));
                        seg_rel = std::max(seg_rel, std::fabs(g - sc) / std::max(1.0, std::fabs(sc)));
                    }
                }
            }
        }
        const bool ok_w = bad_w == 0 && seg_rel < 1e-5;
        g_fail += !ok_w;
        std::printf("%-30s seg 1..8/slot vs ref: %s; vs CPU double: max |d| %.3g, max rel %.3g  %s\n",
                    "seg width invariance 1..8", bad_w ? "DIFFERS" : "bitwise", seg_abs, seg_rel, ok_w ? "ok" : "FAIL");

        // (b) non-contiguous repeated slots, slot < 0 holes, negative n_bid (solo & mixed), n_bid >= max_blocks,
        // all-id, and max_blocks == 0
        const int nq_e = 9;
        const int slot_pat[nq_e] = {0, 0, -1, 1, 0, 1, -1, 0, 0};
        const int nkv_pat[nq_e] = {4001, 4004, 0, 10, 4100, 2, 0, 10, 4099};
        const int nb_pat[nq_e] = {1000, 1001, -1, -1, 1025, 0, -1, -1, 1024};
        std::vector<k::QsaSeg> re(nq_e);
        std::vector<int32_t> ste((size_t) nq_e * k::kStepCount, 0);
        for (int i = 0; i < nq_e; ++i) {
            re[i] = {slot_pat[i], 0, nq_e, 0};
            ste[i * k::kStepCount + k::kStepNKv] = nkv_pat[i];
            ste[i * k::kStepCount + k::kStepNBid] = nb_pat[i];
            ste[i * k::kStepCount + k::kStepWidth] = 1;
        }
        up(d_r16, re);
        up(d_steps, ste);
        const uint32_t sentinel_bits = 0x3fc00000u;   // 1.5f
        std::vector<float> fill_e((size_t) nq_e * mb_s, 1.5f);
        up(d_a, fill_e);
        k::QsaSegTable tabe{d_sl, d_r16, d_r16, nq_e, 2};
        k::qsa_block_scores_seg(tabe, d_q, d_steps, nq_e, mb_s, S_, d_a, st, true);
        ck(cudaStreamSynchronize(st), "sync");
        const auto gote = down(d_a, (size_t) nq_e * mb_s);
        int bad_e = 0;
        for (int i = 0; i < nq_e; ++i) {
            if (slot_pat[i] < 0 || nb_pat[i] < 0) {
                for (int64_t b = 0; b < mb_s; ++b) {
                    uint32_t bits = 0;
                    std::memcpy(&bits, &gote[(size_t) i * mb_s + b], 4);
                    bad_e += bits != sentinel_bits;
                }
            } else {
                const int lim = std::min<int>(nb_pat[i], (int) mb_s - 1);
                up(d_b, std::vector<float>((size_t) mb_s, 1.5f));
                k::qsa_block_scores(sl_h[slot_pat[i]].pooled, ps, sl_h[slot_pat[i]].dead, d_q + (size_t) i * IQ * ID,
                                    d_steps + i * k::kStepCount, 1, mb_s, S_, d_b, st, lim + 1, false);
                ck(cudaStreamSynchronize(st), "sync");
                const auto ref = down(d_b, (size_t) mb_s);
                bad_e += std::memcmp(gote.data() + (size_t) i * mb_s, ref.data(), (size_t) (lim + 1) * 4) != 0;
            }
        }
        // all-identity skip_identity + max_blocks == 0 leave sentinel untouched
        for (int i = 0; i < nq_e; ++i) ste[i * k::kStepCount + k::kStepWidth] = std::max(1, nkv_pat[i]);
        up(d_steps, ste);
        up(d_a, fill_e);
        k::qsa_block_scores_seg(tabe, d_q, d_steps, nq_e, mb_s, S_, d_a, st, true);
        k::qsa_block_scores_seg(tabe, d_q, d_steps, nq_e, 0, S_, d_a, st, false);
        ck(cudaStreamSynchronize(st), "sync");
        const auto got_id = down(d_a, (size_t) nq_e * mb_s);
        for (float v : got_id) {
            uint32_t bits = 0;
            std::memcpy(&bits, &v, 4);
            bad_e += bits != sentinel_bits;
        }
        g_fail += bad_e != 0;
        std::printf("%-30s repeat slots, holes, clip, id, mb=0: %s  %s\n", "seg edge cases",
                    bad_e ? "DIFFERS" : "bitwise", bad_e ? "FAIL" : "ok");

        // (c) exact-capacity pool (no spare rows past n_bid) and null pool when n_bid == 0
        const int64_t exact_nb = 1024;
        float* d_exact = nullptr;
        ck(cudaMalloc(&d_exact, (size_t) exact_nb * ID * sizeof(float)), "malloc exact");
        std::vector<float> hexact((size_t) exact_nb * ID);
        for (auto& x : hexact) x = nd(rng);
        up(d_exact, hexact);
        k::QsaSegSlot sl_ex[2];
        sl_ex[0].pooled = d_exact; sl_ex[0].dead = d_dd0; sl_ex[0].pooled_stride = (int32_t) ID;
        sl_ex[1].pooled = nullptr; sl_ex[1].dead = d_dd1; sl_ex[1].pooled_stride = (int32_t) ID;
        k::QsaSegSlot* d_slex = dalloc<k::QsaSegSlot>(2);
        ck(cudaMemcpy(d_slex, sl_ex, sizeof sl_ex, cudaMemcpyHostToDevice), "slex");
        std::vector<k::QsaSeg> rex = {{0, 0, 2, 0}, {1, 0, 2, 0}};
        up(d_r16, rex);
        std::vector<int32_t> stex(2 * k::kStepCount, 0);
        stex[k::kStepNKv] = (int32_t) (exact_nb * R + 1);
        stex[k::kStepNBid] = (int32_t) exact_nb;
        stex[k::kStepWidth] = 1;
        stex[k::kStepCount + k::kStepNKv] = 2;
        stex[k::kStepCount + k::kStepNBid] = 0;
        stex[k::kStepCount + k::kStepWidth] = 1;
        up(d_steps, stex);
        ck(cudaMemset(d_a, 0, (size_t) 2 * mb_s * 4), "z");
        k::QsaSegTable tabex{d_slex, d_r16, d_r16, 2, 2};
        k::qsa_block_scores_seg(tabex, d_q, d_steps, 2, mb_s, S_, d_a, st, true);
        ck(cudaStreamSynchronize(st), "sync");
        const auto gotex = down(d_a, (size_t) 2 * mb_s);
        int bad_ex = 0;
        double ex_rel = 0;
        for (int i = 0; i < 2; ++i) {
            const int nbid = stex[i * k::kStepCount + k::kStepNBid];
            const int nkv = stex[i * k::kStepCount + k::kStepNKv];
            for (int b = 0; b <= nbid; ++b) {
                const float* key = b == nbid ? (i == 0 ? dd0.data() : dd1.data()) : hexact.data() + (size_t) b * ID;
                double sc = 0;
                for (int h = 0; h < IQ; ++h) {
                    double d = 0;
                    for (int j = 0; j < ID; ++j) d += (double) key[j] * q16[((size_t) i * IQ + h) * ID + j];
                    sc += d > 0 ? d : 0;
                }
                if (b == nbid && nkv % R != 0) sc += 1e9;
                const double g = gotex[(size_t) i * mb_s + b];
                const double rel = std::fabs(g - sc) / std::max(1.0, std::fabs(sc));
                ex_rel = std::max(ex_rel, rel);
                bad_ex += rel >= 1e-5;
            }
        }
        g_fail += bad_ex != 0;
        std::printf("%-30s exact pool_rows=n_bid & null n_bid=0: max rel %.3g  %s\n", "seg exact-capacity pool",
                    ex_rel, bad_ex ? "FAIL" : "ok");

        // (d) chunking past kQsaSegMaxRows (260 rows across 2 slots)
        const int nq_big = k::kQsaSegMaxRows + 4;
        const int64_t mb_big = 257;
        std::vector<float> qbig((size_t) nq_big * IQ * ID);
        for (auto& x : qbig) x = nd(rng);
        float* d_qbig = dalloc<float>(qbig.size());
        up(d_qbig, qbig);
        std::vector<int32_t> stbig((size_t) nq_big * k::kStepCount, 0);
        std::vector<k::QsaSeg> rbig(nq_big);
        for (int i = 0; i < nq_big; ++i) {
            const int sidx = (i / 3) & 1;
            const int nkv = 400 + (i % 150) * 4 + (i & 3);
            rbig[i] = {sidx, 0, nq_big, 0};
            stbig[i * k::kStepCount + k::kStepNKv] = nkv;
            stbig[i * k::kStepCount + k::kStepNBid] = nkv / R;
            stbig[i * k::kStepCount + k::kStepWidth] = 1;
        }
        int32_t* d_stbig = dalloc<int32_t>(stbig.size());
        k::QsaSeg* d_rbig = dalloc<k::QsaSeg>(nq_big);
        float* d_obig = dalloc<float>((size_t) nq_big * mb_big);
        up(d_stbig, stbig); up(d_rbig, rbig);
        k::QsaSegTable tabbig{d_sl, d_rbig, d_rbig, nq_big, 2};
        k::qsa_block_scores_seg(tabbig, d_qbig, d_stbig, nq_big, mb_big, S_, d_obig, st, true);
        ck(cudaStreamSynchronize(st), "sync");
        const auto gotbig = down(d_obig, (size_t) nq_big * mb_big);
        int bad_big = 0;
        for (int i : {0, 1, 254, 255, 256, 257, 258, 259}) {
            const int sidx = rbig[i].slot;
            const int nbid = stbig[i * k::kStepCount + k::kStepNBid];
            ck(cudaMemset(d_b, 0, (size_t) mb_big * 4), "z");
            k::qsa_block_scores(sl_h[sidx].pooled, ps, sl_h[sidx].dead, d_qbig + (size_t) i * IQ * ID,
                                d_stbig + i * k::kStepCount, 1, mb_big, S_, d_b, st, nbid + 1, false);
            ck(cudaStreamSynchronize(st), "sync");
            const auto ref = down(d_b, (size_t) mb_big);
            bad_big += std::memcmp(gotbig.data() + (size_t) i * mb_big, ref.data(), (size_t) mb_big * 4) != 0;
        }
        g_fail += bad_big != 0;
        std::printf("%-30s %d rows (> %d) chunked vs ref: %s  %s\n", "seg chunking > kQsaSegMaxRows", nq_big,
                    k::kQsaSegMaxRows, bad_big ? "DIFFERS" : "bitwise", bad_big ? "FAIL" : "ok");

        ck(cudaFree(d_exact), "free"); ck(cudaFree(d_slex), "free");
        ck(cudaFree(d_qbig), "free"); ck(cudaFree(d_stbig), "free");
        ck(cudaFree(d_rbig), "free"); ck(cudaFree(d_obig), "free");
        ck(cudaFree(d_r16), "free"); ck(cudaFree(d_sl), "free");
        ck(cudaFree(d_p0), "free"); ck(cudaFree(d_p1), "free");
        ck(cudaFree(d_dd0), "free"); ck(cudaFree(d_dd1), "free");
    }

    {   // multi-slot deep-context microbench at the session stride (10 layers interleaved): 4 slots x 3 rows @ 120K
        // and 2 slots x 8 rows @ 131K, keys warm and flushed
        const int L = 10, NS = 4;
        const int64_t ps = (int64_t) ID * L, mb = 131072 / R + 1;
        float *d_kp[NS], *d_dp[NS];
        k::QsaSegSlot sl_h[NS];
        for (int s = 0; s < NS; ++s) {
            d_kp[s] = dalloc<float>((size_t) mb * ps);
            d_dp[s] = dalloc<float>(ID);
            sl_h[s].pooled = d_kp[s];
            sl_h[s].dead = d_dp[s];
            sl_h[s].pooled_stride = (int32_t) ps;
        }
        k::QsaSegSlot* d_sl = dalloc<k::QsaSegSlot>(NS);
        ck(cudaMemcpy(d_sl, sl_h, sizeof sl_h, cudaMemcpyHostToDevice), "slots");
        k::QsaSeg* d_rm = dalloc<k::QsaSeg>(16);
        const size_t flush_n = 256u << 20;
        char* flush = dalloc<char>(flush_n);
        struct SegBench { int nslots, per; int64_t ctx; };
        for (const SegBench& sb : {SegBench{4, 3, 120000}, SegBench{2, 8, 131072}}) {
            const int nq_b = sb.nslots * sb.per;
            std::vector<k::QsaSeg> rm(nq_b);
            std::vector<int32_t> stm((size_t) nq_b * k::kStepCount, 0);
            for (int s = 0; s < sb.nslots; ++s)
                for (int r = 0; r < sb.per; ++r) {
                    const int i = s * sb.per + r;
                    const int64_t nkv = sb.ctx - sb.per + r;
                    rm[i] = {s, 0, nq_b, 0};
                    stm[i * k::kStepCount + k::kStepNKv] = (int32_t) nkv;
                    stm[i * k::kStepCount + k::kStepNBid] = (int32_t) (nkv / R);
                    stm[i * k::kStepCount + k::kStepWidth] = (int) k::qsa_selection_width(nkv, S_);
                }
            up(d_rm, rm); up(d_steps, stm);
            k::QsaSegTable tabm{d_sl, d_rm, d_rm, nq_b, sb.nslots};
            const double bytes = (double) sb.nslots * (double) (sb.ctx / R) * ID * 4;
            for (int cold = 0; cold < 2; ++cold) {
                const double us = time_us(st, iters, cold ? flush : nullptr, flush_n,
                                          [&] { k::qsa_block_scores_seg(tabm, d_q, d_steps, nq_b, mb, S_, d_a, st, true); });
                std::printf("bench segment scores %dx%d rows (%2d rows), %6lld cells, keys %-5s: %7.2f us/call, keys %.1f MB = %.0f GB/s\n",
                            sb.nslots, sb.per, nq_b, (long long) sb.ctx, cold ? "cold" : "warm", us, bytes / 1e6, bytes / us / 1e3);
            }
        }
        ck(cudaFree(flush), "free"); ck(cudaFree(d_rm), "free"); ck(cudaFree(d_sl), "free");
        for (int s = 0; s < NS; ++s) { ck(cudaFree(d_kp[s]), "free"); ck(cudaFree(d_dp[s]), "free"); }
    }

    {   // the cluster top-k against the reference top-k
        const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, S_);
        int64_t same_n = 0, total = 0;
        float* d_sc = dalloc<float>((size_t) 16 * MAXB);
        int32_t* d_st = dalloc<int32_t>(16 * k::kStepCount);
        int32_t *d_ids = dalloc<int32_t>((size_t) 16 * cap), *d_ref = dalloc<int32_t>((size_t) 16 * cap);
        for (int64_t ctx : {2100, 2500, 9001, 33000, 50003, 65002})
            for (int nq : {1, 3, 8, 16})
                for (int pat = 0; pat < 3; ++pat) {
                    std::vector<int32_t> steps((size_t) nq * k::kStepCount, 0);
                    std::vector<float> sc((size_t) nq * MAXB);
                    for (int i = 0; i < nq; ++i) {
                        const int64_t n_kv = ctx - i * 3;
                        steps[i * k::kStepCount + k::kStepNKv] = (int) n_kv;
                        steps[i * k::kStepCount + k::kStepNBid] = (int) (n_kv / R);
                        steps[i * k::kStepCount + k::kStepWidth] = (int) k::qsa_selection_width(n_kv, S_);
                        for (int64_t b = 0; b < MAXB; ++b) {
                            float v = std::fabs(nd(rng)) * 40.0f + 3.0f;
                            if (pat == 1) v = std::floor(v * 0.25f) * 4.0f;   // many ties at the threshold
                            if (pat == 2) v = 17.0f;                          // all equal
                            sc[(size_t) i * MAXB + b] = v;
                        }
                        if (n_kv % R != 0) sc[(size_t) i * MAXB + n_kv / R] += 1e9f;
                    }
                    up(d_sc, sc);
                    up(d_st, steps);
                    ck(cudaMemset(d_ids, 0xff, (size_t) nq * cap * 4), "m");
                    ck(cudaMemset(d_ref, 0xff, (size_t) nq * cap * 4), "m");
                    k::qsa_block_topk(d_sc, d_st, nq, MAXB, cap, S_, d_ids, st);
                    k::qsa_block_topk_ref(d_sc, d_st, nq, MAXB, cap, S_, d_ref, st);
                    ck(cudaStreamSynchronize(st), "sync");
                    const auto h = down(d_ids, (size_t) nq * cap), r = down(d_ref, (size_t) nq * cap);
                    for (int i = 0; i < nq; ++i) {
                        const int w = steps[i * k::kStepCount + k::kStepWidth];
                        ++total;
                        same_n += std::equal(h.begin() + (size_t) i * cap, h.begin() + (size_t) i * cap + w, r.begin() + (size_t) i * cap);
                    }
                }
        g_fail += same_n != total;
        std::printf("top-k vs reference: identical selections %lld / %lld (6 contexts x 4 widths x continuous, tied, equal)  %s\n",
                    (long long) same_n, (long long) total, same_n == total ? "ok" : "FAIL");
    }

    {   // microbench: 3 rows at 50k context, keys warm and flushed
        std::vector<float> q((size_t) 3 * IQ * ID);
        for (auto& x : q) x = nd(rng);
        std::vector<int32_t> steps(3 * k::kStepCount, 0);
        for (int i = 0; i < 3; ++i) {
            steps[i * k::kStepCount + k::kStepNKv] = 50003 + i;
            steps[i * k::kStepCount + k::kStepNBid] = (50003 + i) / R;
            steps[i * k::kStepCount + k::kStepWidth] = (int) k::qsa_selection_width(50003 + i, S_);
        }
        up(d_q, q);
        up(d_steps, steps);
        const size_t flush_n = 256u << 20;
        char* flush = dalloc<char>(flush_n);
        const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, S_);
        int32_t* d_ids = dalloc<int32_t>((size_t) 3 * cap);
        const double bytes = 12501.0 * ID * 4;
        for (int cold = 0; cold < 2; ++cold) {
            const double us = time_us(st, iters, cold ? flush : nullptr, flush_n,
                                      [&] { k::qsa_block_scores(d_pooled, (int64_t) ID, d_dead, d_q, d_steps, 3, MAXB, S_, d_a, st, -1, true); });
            std::printf("bench scores keys %-5s: %7.2f us/call, keys %.1f MB = %.0f GB/s\n", cold ? "cold" : "warm", us, bytes / 1e6, bytes / us / 1e3);
        }
        const double empty = [&] {
            std::vector<int32_t> id(3 * k::kStepCount, 0);
            for (int i = 0; i < 3; ++i) { id[i * k::kStepCount + k::kStepNKv] = 10; id[i * k::kStepCount + k::kStepWidth] = 10; }
            up(d_steps, id);
            return time_us(st, iters, nullptr, 0, [&] { k::qsa_block_scores(d_pooled, (int64_t) ID, d_dead, d_q, d_steps, 3, MAXB, S_, d_a, st, -1, true); });
        }();
        std::printf("bench floor (empty launch, event timing): %.2f us\n", empty);
        up(d_steps, steps);
        k::qsa_block_scores(d_pooled, (int64_t) ID, d_dead, d_q, d_steps, 3, MAXB, S_, d_a, st, -1, true);
        for (int nq : {1, 3}) {
            const double us = time_us(st, iters, nullptr, 0, [&] { k::qsa_block_topk(d_a, d_steps, nq, MAXB, cap, S_, d_ids, st); });
            std::printf("bench top-k nq=%d: %7.2f us/call\n", nq, us);
        }
    }
    {   // Microbench with 1M reserved cells and only the live keys at the session stride (10 layers interleaved).
        const int L = 10;
        const int64_t ps = (int64_t) ID * L, mb = 1048576 / R + 1;
        std::vector<float> kh((size_t) (228352 / R + 1) * ps);
        for (auto& x : kh) x = nd(rng);
        float* d_k = dalloc<float>(kh.size());
        up(d_k, kh);
        float* d_s = dalloc<float>((size_t) solo_rows * mb);
        std::vector<float> q((size_t) solo_rows * IQ * ID);
        for (auto& x : q) x = nd(rng);
        up(d_q, q);
        const size_t flush_n = 256u << 20;
        char* flush = dalloc<char>(flush_n);
        for (int64_t ctx : {4096, 66560, 132096, 228352})
        for (int nq : {1, 2, 3, 4, 5, 6, 7, 8, 16, int(k::kVerifySegMaxT), solo_rows}) {
            std::vector<int32_t> steps((size_t) nq * k::kStepCount, 0);
            for (int i = 0; i < nq; ++i) {
                const int64_t nkv = ctx - nq + i + 1;
                steps[i * k::kStepCount + k::kStepNKv] = (int32_t) nkv;
                steps[i * k::kStepCount + k::kStepNBid] = (int32_t) (nkv / R);
                steps[i * k::kStepCount + k::kStepWidth] = (int) k::qsa_selection_width(nkv, S_);
            }
            up(d_steps, steps);
            const double bytes = (double) (ctx / R) * ID * 4;
            for (int cold = 0; cold < 2; ++cold) {
                const double us = time_us(st, iters, cold ? flush : nullptr, flush_n,
                                          [&] { k::qsa_block_scores(d_k, ps, d_dead, d_q, d_steps, nq, mb, S_, d_s, st, -1, true); });
                std::printf("bench scores %d rows, %6lld cells, keys %-5s: %7.2f us/call, keys %.1f MB = %.0f GB/s\n", nq,
                            (long long) ctx, cold ? "cold" : "warm", us, bytes / 1e6, bytes / us / 1e3);
            }
        }
    }
    std::printf("qsa_scores_parity: %s\n", g_fail ? "FAIL" : "OK");
    return g_fail ? 1 : 0;
}
