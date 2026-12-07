// tests/models/qwen4exp/kernels/qsa_scores_parity.cpp - the decode indexer (block scores, then the cluster top-k): the scores bitwise against
// the per-block reference kernel and within double-precision error of a CPU reference, at the real indexer geometry (tails
// with and without cells, windows of 1..8 rows), for the single-sequence and the segment entry points; a row's scores the
// same in every window width; the selection identical to the reference top-k on continuous, tied and equal scores; then
// a microbench line per kernel with the keys warm in L2 and flushed from it.
//   qsa_scores_parity [iters]
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "nvfp4_oracle.hpp"   // the host E4M3 codec: e4m3_magnitude_code is kv4_e4m3_code's arithmetic (checked against the codebook search by kv_nvfp4_parity)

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
    float* d_q = dalloc<float>((size_t) 16 * IQ * ID);
    int32_t* d_steps = dalloc<int32_t>(16 * k::kStepCount);
    float *d_a = dalloc<float>((size_t) 16 * MAXB), *d_b = dalloc<float>((size_t) 16 * MAXB);
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");

    struct Case { const char* label; int nq; std::vector<int> nbid; std::vector<int> nkv; };
    const std::vector<Case> cases = {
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
    for (const Case& c : cases) {
        std::vector<float> q((size_t) c.nq * IQ * ID);
        for (auto& x : q) x = nd(rng);
        std::vector<int32_t> steps((size_t) c.nq * k::kStepCount, 0);
        for (int i = 0; i < c.nq; ++i) {
            steps[i * k::kStepCount + k::kStepNKv] = c.nkv[i];
            steps[i * k::kStepCount + k::kStepNBid] = c.nbid[i];
            steps[i * k::kStepCount + k::kStepWidth] = 1;   // not the identity: scores are written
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

    {   // width invariance: a query's scores in a window of 1..8 rows are its scores alone (the window kernels differ by
        // width), at the session stride (10 layers' rows interleaved) and 129K cells
        const int L = 10, nq = 8;
        const int64_t ps = (int64_t) ID * L, mb = 132096 / R + 1;
        std::vector<float> kh((size_t) mb * ps);
        for (auto& x : kh) x = nd(rng);
        float* d_k = dalloc<float>(kh.size());
        up(d_k, kh);
        std::vector<float> q((size_t) nq * IQ * ID);
        for (auto& x : q) x = nd(rng);
        up(d_q, q);
        std::vector<int32_t> steps((size_t) nq * k::kStepCount, 0);
        for (int i = 0; i < nq; ++i) {
            const int64_t nkv = 132096 - 7 + i;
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
        std::printf("%-30s every row of windows 1..8 vs the row alone and the reference: %s  %s\n", "width invariance, 129K", bad ? "DIFFERS" : "bitwise",
                    bad ? "FAIL" : "ok");
        ck(cudaFree(d_k), "free");
    }

    {   // --indexer-fp8: the pooled keys as plain E4M3 codes (kv4_e4m3_code, SATFINITE +-448 - not the NVFP4
        // per-16-scale format; one byte per pooled value, no scale).  The FP8 readers decode first
        // (qsa_pooled_row4<true>: kv4_e4m3_value per byte) and the arithmetic is untouched - so against an FP32
        // pool holding the decoded values both template instantiations must come out bit for bit the same, the
        // decode entry (rg kernel <NQ, true>) and the generic kernel (<true>) alike, and within the same double
        // bound of a CPU reference over the decoded values.  The tail `dead` key stays FP32 throughout.
        std::vector<uint8_t> pooled8((size_t) MAXB * ID);
        std::vector<float> recoded((size_t) MAXB * ID);
        for (size_t i = 0; i < pooled.size(); ++i) {
            const uint32_t cd = nvfp4::e4m3_magnitude_code(pooled[i]) | (std::signbit(pooled[i]) ? 0x80u : 0u);
            pooled8[i] = (uint8_t) cd;
            recoded[i] = (float) nvfp4::e4m3_value(cd);   // exact, and what the intrinsic decodes the byte back to
        }
        uint8_t* d_pooled8 = dalloc<uint8_t>(pooled8.size());
        float* d_recoded = dalloc<float>(recoded.size());
        float* d_c = dalloc<float>((size_t) 16 * MAXB);
        up(d_pooled8, pooled8);
        up(d_recoded, recoded);
        for (const Case& c : cases) {
            std::vector<float> q((size_t) c.nq * IQ * ID);
            for (auto& x : q) x = nd(rng);
            std::vector<int32_t> steps((size_t) c.nq * k::kStepCount, 0);
            for (int i = 0; i < c.nq; ++i) {
                steps[i * k::kStepCount + k::kStepNKv] = c.nkv[i];
                steps[i * k::kStepCount + k::kStepNBid] = c.nbid[i];
                steps[i * k::kStepCount + k::kStepWidth] = 1;
            }
            up(d_q, q);
            up(d_steps, steps);
            const int64_t active = *std::max_element(c.nbid.begin(), c.nbid.end()) + 1;
            ck(cudaMemset(d_a, 0, (size_t) c.nq * MAXB * 4), "z");
            ck(cudaMemset(d_b, 0, (size_t) c.nq * MAXB * 4), "z");
            ck(cudaMemset(d_c, 0, (size_t) c.nq * MAXB * 4), "z");
            k::qsa_block_scores(d_pooled, (int64_t) ID, d_dead, d_q, d_steps, c.nq, MAXB, S_, d_a, st, -1, true,
                                d_pooled8);   // the decode entry's FP8 instantiation (block_scores_rg_kernel<NQ, true>)
            k::qsa_block_scores(d_pooled, (int64_t) ID, d_dead, d_q, d_steps, c.nq, MAXB, S_, d_b, st, active, false,
                                d_pooled8);   // the generic kernel's FP8 instantiation
            k::qsa_block_scores(d_recoded, (int64_t) ID, d_dead, d_q, d_steps, c.nq, MAXB, S_, d_c, st, active, false);
            ck(cudaStreamSynchronize(st), "sync");
            const auto fp8_rg = down(d_a, (size_t) c.nq * MAXB), fp8 = down(d_b, (size_t) c.nq * MAXB),
                       fp32 = down(d_c, (size_t) c.nq * MAXB);
            const bool rg_same = std::memcmp(fp8_rg.data(), fp8.data(), fp8.size() * 4) == 0;
            const bool fp32_same = std::memcmp(fp8.data(), fp32.data(), fp32.size() * 4) == 0;
            double max_abs = 0, max_rel = 0;
            for (int i = 0; i < c.nq; ++i)
                for (int b = 0; b <= c.nbid[i]; ++b) {
                    const float* key = b == c.nbid[i] ? dead.data() : recoded.data() + (size_t) b * ID;
                    double sc = 0;
                    for (int h = 0; h < IQ; ++h) {
                        double d = 0;
                        for (int j = 0; j < ID; ++j) d += (double) key[j] * q[((size_t) i * IQ + h) * ID + j];
                        sc += d > 0 ? d : 0;
                    }
                    if (b == c.nbid[i] && c.nkv[i] % R != 0) sc += 1e9;
                    const double got = fp8[(size_t) i * MAXB + b];
                    max_abs = std::max(max_abs, std::fabs(got - sc));
                    max_rel = std::max(max_rel, std::fabs(got - sc) / std::max(1.0, std::fabs(sc)));
                }
            const bool ok = rg_same && fp32_same && max_rel < 1e-5;
            g_fail += !ok;
            std::printf("%-30s fp8 keys: decode entry vs generic %s, FP8 vs FP32 reader on the decoded values %s; "
                        "vs CPU double over the decoded rows: max |d| %.3g, max rel %.3g  %s\n", c.label,
                        rg_same ? "bitwise" : "DIFFERS", fp32_same ? "bitwise" : "DIFFERS", max_abs, max_rel,
                        ok ? "ok" : "FAIL");
        }
        cudaFree(d_c);
        cudaFree(d_pooled8);
        cudaFree(d_recoded);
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
        {   // the seg kernel's FP8 instantiation: the two slots' pooled keys as E4M3 codes, bitwise the per-row
            // FP8 reference kernel on each row's slot's codes
            std::vector<uint8_t> p8((size_t) MAXB * ID), p8_2((size_t) MAXB * ID);
            for (size_t i = 0; i < pooled.size(); ++i)
                p8[i] = (uint8_t) (nvfp4::e4m3_magnitude_code(pooled[i]) | (std::signbit(pooled[i]) ? 0x80u : 0u));
            for (size_t i = 0; i < pooled2.size(); ++i)
                p8_2[i] = (uint8_t) (nvfp4::e4m3_magnitude_code(pooled2[i]) | (std::signbit(pooled2[i]) ? 0x80u : 0u));
            uint8_t *d_p8 = dalloc<uint8_t>(p8.size()), *d_p8_2 = dalloc<uint8_t>(p8_2.size());
            up(d_p8, p8);
            up(d_p8_2, p8_2);
            slots[0].pooled_fp8 = d_p8;
            slots[1].pooled_fp8 = d_p8_2;
            ck(cudaMemcpy(d_slots, slots, sizeof slots, cudaMemcpyHostToDevice), "slots fp8");
            ck(cudaMemset(d_a, 0, (size_t) nq * MAXB * 4), "z");
            k::qsa_block_scores_seg(tab, d_q, d_steps, nq, MAXB, S_, d_a, st, true, d_p8);   // non-null: <true>
            ck(cudaStreamSynchronize(st), "sync");
            const auto got8 = down(d_a, (size_t) nq * MAXB);
            bool same8 = true;
            for (int i = 0; i < nq; ++i) {   // one FP8 reference call per row: its slot's codes, its own count
                ck(cudaMemset(d_b, 0, (size_t) MAXB * 4), "z");
                k::qsa_block_scores(slots[rows[i].slot].pooled, (int64_t) ID, slots[rows[i].slot].dead,
                                    d_q + (size_t) i * IQ * ID, d_steps + i * k::kStepCount, 1, MAXB, S_, d_b, st,
                                    nkv[i] / R + 1, false, slots[rows[i].slot].pooled_fp8);
                ck(cudaStreamSynchronize(st), "sync");
                const auto ref8 = down(d_b, (size_t) MAXB);
                same8 = same8 && std::memcmp(got8.data() + (size_t) i * MAXB, ref8.data(), (size_t) MAXB * 4) == 0;
            }
            g_fail += !same8;
            std::printf("%-30s segment fp8 vs reference: %s  %s\n", "6 rows on 2 slots",
                        same8 ? "bitwise" : "DIFFERS", same8 ? "ok" : "FAIL");
            slots[0].pooled_fp8 = nullptr;   // the bench below scores the FP32 rows again
            slots[1].pooled_fp8 = nullptr;
            ck(cudaMemcpy(d_slots, slots, sizeof slots, cudaMemcpyHostToDevice), "slots fp8 restore");
            cudaFree(d_p8);
            cudaFree(d_p8_2);
        }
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
        }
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
    {   // microbench at the serving depths: windows of 1 to 8 rows, the keys of 65K, 129K and 223K contexts at the session
        // stride (10 layers' rows interleaved), warm and flushed
        const int L = 10;
        const int64_t ps = (int64_t) ID * L, mb = 228352 / R + 1;
        std::vector<float> kh((size_t) mb * ps);
        for (auto& x : kh) x = nd(rng);
        float* d_k = dalloc<float>(kh.size());
        up(d_k, kh);
        float* d_s = dalloc<float>((size_t) 8 * mb);
        std::vector<float> q((size_t) 8 * IQ * ID);
        for (auto& x : q) x = nd(rng);
        up(d_q, q);
        const size_t flush_n = 256u << 20;
        char* flush = dalloc<char>(flush_n);
        for (int64_t ctx : {66560, 132096, 228352})
        for (int nq = 1; nq <= 8; ++nq) {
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
