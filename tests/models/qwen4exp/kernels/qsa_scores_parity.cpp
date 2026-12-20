// tests/models/qwen4exp/kernels/qsa_scores_parity.cpp - the decode indexer (block scores, then the cluster top-k): the scores bitwise against
// the per-block reference kernel and within double-precision error of a CPU reference, at the real indexer geometry (tails
// with and without cells, windows of 1..8 rows), for the single-sequence and the segment entry points; a row's scores the
// same in every window width; the selection identical to the reference top-k on continuous, tied and equal scores; then
// a microbench line per kernel with the keys warm in L2 and flushed from it.
//   qsa_scores_parity [iters]
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"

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

uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        if ((u & 0x007fffffu) != 0u) return (uint16_t) ((u >> 16) | 0x0040u);
        return (uint16_t) (u >> 16);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t) (u >> 16);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float x = 0.0f;
    std::memcpy(&x, &u, 4);
    return x;
}

uint64_t fnv1a_bytes(uint64_t h, const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t) p[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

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

    {   // pre-converted BF16 pooled keys + cp.async scorer: bitwise vs qsa_block_scores_bf16, independent CPU BF16-rn
        // reference, partial-CTA conversion + canary, guard refusals, interleaved session stride, and width invariance
        uint16_t* d_pbf = dalloc<uint16_t>((size_t) MAXB * ID);
        const bool conv_ok = k::qsa_pooled_to_bf16(d_pooled, (int64_t) ID, MAXB - 1, S_, d_pbf, st);
        g_fail += !conv_ok;
        uint64_t fnv_pre = 14695981039346656037ULL;
        uint64_t fnv_ref = 14695981039346656037ULL;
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
            const bool ok_pre = k::qsa_block_scores_bf16_pre(d_pbf, d_dead, d_q, d_steps, c.nq, MAXB, S_, d_a, st, active - 1);
            const bool ok_bf = k::qsa_block_scores_bf16(d_pooled, (int64_t) ID, d_dead, d_q, d_steps, c.nq, MAXB, S_, d_b, st, active);
            ck(cudaStreamSynchronize(st), "sync");
            const auto got = down(d_a, (size_t) c.nq * MAXB), ref = down(d_b, (size_t) c.nq * MAXB);
            const bool same = ok_pre && ok_bf && std::memcmp(got.data(), ref.data(), got.size() * 4) == 0;
            double max_abs = 0.0, max_rel = 0.0;
            double max_abs_bf16 = 0.0, max_rel_bf16 = 0.0;
            for (int i = 0; i < c.nq; ++i)
                for (int b = 0; b <= c.nbid[i]; ++b) {
                    const bool tail = b == c.nbid[i];
                    const float* key = tail ? dead.data() : pooled.data() + (size_t) b * ID;
                    double sc = 0.0, sc_bf16 = 0.0;
                    for (int h = 0; h < IQ; ++h) {
                        double d = 0.0, d_bf16 = 0.0;
                        for (int j = 0; j < ID; ++j) {
                            const float kv = key[j];
                            const float qv = q[((size_t) i * IQ + h) * ID + j];
                            d += (double) kv * (double) qv;
                            if (tail)
                                d_bf16 += (double) kv * (double) qv;
                            else
                                d_bf16 += (double) bf16_to_f32(f32_to_bf16_rn(kv)) * (double) bf16_to_f32(f32_to_bf16_rn(qv));
                        }
                        sc += d > 0.0 ? d : 0.0;
                        sc_bf16 += d_bf16 > 0.0 ? d_bf16 : 0.0;
                    }
                    if (tail && c.nkv[i] % R != 0) {
                        sc += 1e9;
                        sc_bf16 += 1e9;
                    }
                    const float gf = got[(size_t) i * MAXB + b];
                    const float rf = ref[(size_t) i * MAXB + b];
                    fnv_pre = fnv1a_bytes(fnv_pre, &gf, sizeof(gf));
                    fnv_ref = fnv1a_bytes(fnv_ref, &rf, sizeof(rf));
                    const double g = gf;
                    max_abs = std::max(max_abs, std::fabs(g - sc));
                    max_rel = std::max(max_rel, std::fabs(g - sc) / std::max(1.0, std::fabs(sc)));
                    max_abs_bf16 = std::max(max_abs_bf16, std::fabs(g - sc_bf16));
                    max_rel_bf16 = std::max(max_rel_bf16, std::fabs(g - sc_bf16) / std::max(1.0, std::fabs(sc_bf16)));
                }
            const bool ok = same && max_rel < 0.25 && max_rel_bf16 < 1e-4;
            g_fail += !ok;
            std::printf("%-30s bf16_pre vs bf16: %s; vs CPU bf16-rn: max |d| %.3g, max rel %.3g; vs double: max |d| %.3g, max rel %.3g  %s\n",
                        c.label, same ? "bitwise" : "DIFFERS", max_abs_bf16, max_rel_bf16, max_abs, max_rel, ok ? "ok" : "FAIL");
        }
        constexpr uint64_t kExpectedScoresFnv1a = 0xdb6499c2c0efb002ULL;
        const bool hash_ok = fnv_pre == fnv_ref && fnv_pre == kExpectedScoresFnv1a;
        g_fail += !hash_ok;
        std::printf("%-30s bf16_pre 9-case FNV-1a hash: 0x%016llx (ref 0x%016llx, expected 0x%016llx)  %s\n",
                    "bf16_pre hash", (unsigned long long) fnv_pre, (unsigned long long) fnv_ref,
                    (unsigned long long) kExpectedScoresFnv1a, hash_ok ? "ok" : "FAIL");
        // partial-CTA qsa_pooled_to_bf16 with non-multiple-of-8 block counts + canary past n_blocks * ID + exact CPU RNE check
        bool partial_ok = true;
        constexpr uint16_t kCanary = 0x5aa5u;
        for (int64_t nb : {19, 33}) {
            const size_t n_conv = (size_t) nb * ID;
            const size_t n_tot = (size_t) (nb + 2) * ID;
            std::vector<uint16_t> init(n_tot, kCanary);
            up(d_pbf, init);
            partial_ok = partial_ok && k::qsa_pooled_to_bf16(d_pooled, (int64_t) ID, nb, S_, d_pbf, st);
            ck(cudaStreamSynchronize(st), "sync");
            const auto out_bf = down(d_pbf, n_tot);
            for (size_t j = 0; j < n_conv && partial_ok; ++j)
                partial_ok = out_bf[j] == f32_to_bf16_rn(pooled[j]);
            for (size_t j = n_conv; j < n_tot && partial_ok; ++j)
                partial_ok = out_bf[j] == kCanary;
        }
        g_fail += !partial_ok;
        std::printf("%-30s pooled_to_bf16 partial-CTA (19, 33) + canary + CPU RNE: %s  %s\n", "partial-CTA bf16",
                    partial_ok ? "bitwise" : "FAIL", partial_ok ? "ok" : "FAIL");
        // misaligned/null pointer and invalid-stride refusals + active_blocks == 0 tail-only case
        const bool bad_guard =
            k::qsa_pooled_to_bf16(d_pooled + 1, (int64_t) ID, 16, S_, d_pbf, st) ||
            k::qsa_pooled_to_bf16(d_pooled, (int64_t) ID - 4, 16, S_, d_pbf, st) ||
            k::qsa_pooled_to_bf16(d_pooled, (int64_t) ID + 2, 16, S_, d_pbf, st) ||
            k::qsa_pooled_to_bf16(d_pooled, (int64_t) ID, 16, S_, d_pbf + 1, st) ||
            k::qsa_pooled_to_bf16(nullptr, (int64_t) ID, 16, S_, d_pbf, st) ||
            k::qsa_pooled_to_bf16(d_pooled, (int64_t) ID, 16, S_, nullptr, st) ||
            k::qsa_block_scores_bf16_pre(d_pbf + 1, d_dead, d_q, d_steps, 1, MAXB, S_, d_a, st, 16) ||
            k::qsa_block_scores_bf16_pre(d_pbf, d_dead + 1, d_q, d_steps, 1, MAXB, S_, d_a, st, 16) ||
            k::qsa_block_scores_bf16_pre(d_pbf, d_dead, d_q + 1, d_steps, 1, MAXB, S_, d_a, st, 16) ||
            k::qsa_block_scores_bf16_pre(d_pbf, d_dead, d_q, d_steps + 1, 1, MAXB, S_, d_a, st, 16) ||
            k::qsa_block_scores_bf16_pre(d_pbf, d_dead, d_q, d_steps, 1, MAXB, S_, d_a + 1, st, 16) ||
            k::qsa_block_scores_bf16_pre(nullptr, d_dead, d_q, d_steps, 1, MAXB, S_, d_a, st, 16) ||
            k::qsa_block_scores_bf16_pre(d_pbf, nullptr, d_q, d_steps, 1, MAXB, S_, d_a, st, 16) ||
            k::qsa_block_scores_bf16_pre(d_pbf, d_dead, nullptr, d_steps, 1, MAXB, S_, d_a, st, 16) ||
            k::qsa_block_scores_bf16_pre(d_pbf, d_dead, d_q, nullptr, 1, MAXB, S_, d_a, st, 16) ||
            k::qsa_block_scores_bf16_pre(d_pbf, d_dead, d_q, d_steps, 1, MAXB, S_, nullptr, st, 16);
        std::vector<int32_t> zst(k::kStepCount, 0);
        zst[k::kStepNKv] = 3; zst[k::kStepNBid] = 0; zst[k::kStepWidth] = 3;
        up(d_steps, zst);
        ck(cudaMemset(d_a, 0, (size_t) MAXB * 4), "z");
        ck(cudaMemset(d_b, 0, (size_t) MAXB * 4), "z");
        const bool z_pre = k::qsa_block_scores_bf16_pre(d_pbf, d_dead, d_q, d_steps, 1, MAXB, S_, d_a, st, 0);
        const bool z_bf = k::qsa_block_scores_bf16(d_pooled, (int64_t) ID, d_dead, d_q, d_steps, 1, MAXB, S_, d_b, st, 1);
        ck(cudaStreamSynchronize(st), "sync");
        const auto zg = down(d_a, (size_t) MAXB), zr = down(d_b, (size_t) MAXB);
        const bool guard_ok = !bad_guard && z_pre && z_bf && std::memcmp(zg.data(), zr.data(), zg.size() * 4) == 0;
        g_fail += !guard_ok;
        std::printf("%-30s bf16_pre guards (align/null/stride, active=0): %s  %s\n", "edge cases",
                    guard_ok ? "pass" : "FAIL", guard_ok ? "ok" : "FAIL");
        // multi-tile prompt batch at interleaved session stride (10 layers) + row width invariance across 1..65 rows
        const int L = 10, NQ = 65;
        const int64_t ps = (int64_t) ID * L, mb = 16384 + 2;
        std::vector<float> kh((size_t) mb * ps), qb((size_t) NQ * IQ * ID);
        for (auto& x : kh) x = nd(rng);
        for (auto& x : qb) x = nd(rng);
        float* d_k = dalloc<float>(kh.size());
        float* d_qb = dalloc<float>(qb.size());
        int32_t* d_sb = dalloc<int32_t>((size_t) NQ * k::kStepCount);
        float *d_sa = dalloc<float>((size_t) NQ * mb), *d_sr = dalloc<float>((size_t) NQ * mb);
        up(d_k, kh);
        up(d_qb, qb);
        std::vector<int32_t> stb((size_t) NQ * k::kStepCount, 0);
        for (int i = 0; i < NQ; ++i) {
            const int64_t nkv = 65536 - NQ + 1 + i;
            stb[(size_t) i * k::kStepCount + k::kStepNKv] = (int32_t) nkv;
            stb[(size_t) i * k::kStepCount + k::kStepNBid] = (int32_t) (nkv / R);
            stb[(size_t) i * k::kStepCount + k::kStepWidth] = 1;
        }
        up(d_sb, stb);
        const int64_t top_nbid = stb[(size_t) (NQ - 1) * k::kStepCount + k::kStepNBid];
        const bool conv_s = k::qsa_pooled_to_bf16(d_k, ps, top_nbid, S_, d_pbf, st);
        int bad = !conv_s;
        for (int w : {1, 31, 32, 33, 64, 65}) {
            const int64_t act = stb[(size_t) (w - 1) * k::kStepCount + k::kStepNBid];
            ck(cudaMemset(d_sa, 0, (size_t) w * mb * 4), "z");
            ck(cudaMemset(d_sr, 0, (size_t) w * mb * 4), "z");
            bad += !k::qsa_block_scores_bf16_pre(d_pbf, d_dead, d_qb, d_sb, w, mb, S_, d_sa, st, act);
            bad += !k::qsa_block_scores_bf16(d_k, ps, d_dead, d_qb, d_sb, w, mb, S_, d_sr, st, act + 1);
            ck(cudaStreamSynchronize(st), "sync");
            const auto g = down(d_sa, (size_t) w * mb), r = down(d_sr, (size_t) w * mb);
            bad += std::memcmp(g.data(), r.data(), g.size() * 4) != 0;
            if (w == NQ) {
                for (int i : {0, 1, 31, 32, 63, 64}) {
                    ck(cudaMemset(d_sr, 0, (size_t) mb * 4), "z");
                    bad += !k::qsa_block_scores_bf16_pre(d_pbf, d_dead, d_qb + (size_t) i * IQ * ID,
                                                         d_sb + i * k::kStepCount, 1, mb, S_, d_sr, st,
                                                         stb[(size_t) i * k::kStepCount + k::kStepNBid]);
                    ck(cudaStreamSynchronize(st), "sync");
                    const auto one = down(d_sr, (size_t) mb);
                    bad += std::memcmp(g.data() + (size_t) i * mb, one.data(), (size_t) mb * 4) != 0;
                }
            }
        }
        g_fail += bad != 0;
        std::printf("%-30s bf16_pre multi-tile/strided & width invariance (1..65): %s  %s\n", "prompt bf16_pre",
                    bad ? "DIFFERS" : "bitwise", bad ? "FAIL" : "ok");
        ck(cudaFree(d_k), "free");
        ck(cudaFree(d_qb), "free");
        ck(cudaFree(d_sb), "free");
        ck(cudaFree(d_sa), "free");
        ck(cudaFree(d_sr), "free");
        ck(cudaFree(d_pbf), "free");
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
        // prompt BF16 scorer microbench at interleaved session stride: bf16 vs pooled_to_bf16 + bf16_pre
        const int64_t pn = 256;
        float* d_pq = dalloc<float>((size_t) pn * IQ * ID);
        int32_t* d_pst = dalloc<int32_t>((size_t) pn * k::kStepCount);
        float* d_psc = dalloc<float>((size_t) pn * mb);
        uint16_t* d_pbf = dalloc<uint16_t>((size_t) mb * ID);
        std::vector<float> pq((size_t) pn * IQ * ID);
        for (auto& x : pq) x = nd(rng);
        up(d_pq, pq);
        for (int64_t ctx : {65536, 131072}) {
            const int64_t nbid = ctx / R;
            std::vector<int32_t> pst((size_t) pn * k::kStepCount, 0);
            for (int64_t i = 0; i < pn; ++i) {
                const int64_t nkv = ctx - pn + 1 + i;
                pst[(size_t) i * k::kStepCount + k::kStepNKv] = (int32_t) nkv;
                pst[(size_t) i * k::kStepCount + k::kStepNBid] = (int32_t) (nkv / R);
                pst[(size_t) i * k::kStepCount + k::kStepWidth] = (int) k::qsa_selection_width(nkv, S_);
            }
            up(d_pst, pst);
            k::qsa_pooled_to_bf16(d_k, ps, nbid, S_, d_pbf, st);
            ck(cudaStreamSynchronize(st), "sync");
            const double flops = 2.0 * (double) pn * IQ * (double) nbid * ID;
            const double conv_bytes = (double) nbid * ID * (4.0 + 2.0);
            for (int cold = 0; cold < 2; ++cold) {
                const double us_bf = time_us(st, iters, cold ? flush : nullptr, flush_n, [&] {
                    k::qsa_block_scores_bf16(d_k, ps, d_dead, d_pq, d_pst, pn, mb, S_, d_psc, st, nbid + 1);
                });
                const double us_conv = time_us(st, iters, cold ? flush : nullptr, flush_n, [&] {
                    k::qsa_pooled_to_bf16(d_k, ps, nbid, S_, d_pbf, st);
                });
                const double us_pre = time_us(st, iters, cold ? flush : nullptr, flush_n, [&] {
                    k::qsa_block_scores_bf16_pre(d_pbf, d_dead, d_pq, d_pst, pn, mb, S_, d_psc, st, nbid);
                });
                const double us_tot = time_us(st, iters, cold ? flush : nullptr, flush_n, [&] {
                    k::qsa_pooled_to_bf16(d_k, ps, nbid, S_, d_pbf, st);
                    k::qsa_block_scores_bf16_pre(d_pbf, d_dead, d_pq, d_pst, pn, mb, S_, d_psc, st, nbid);
                });
                std::printf("bench prompt bf16     %3lld rows, %6lld cells, keys %-5s: %7.2f us/call, %.1f TFLOP/s\n",
                            (long long) pn, (long long) ctx, cold ? "cold" : "warm", us_bf, flops / us_bf / 1e6);
                std::printf("bench pooled_to_bf16           %6lld cells, keys %-5s: %7.2f us/call, %.0f GB/s\n",
                            (long long) ctx, cold ? "cold" : "warm", us_conv, conv_bytes / us_conv / 1e3);
                std::printf("bench prompt bf16_pre %3lld rows, %6lld cells, keys %-5s: %7.2f us/call, %.1f TFLOP/s (%.2fx scorer, %.2fx total @ %.2f us)\n",
                            (long long) pn, (long long) ctx, cold ? "cold" : "warm", us_pre, flops / us_pre / 1e6,
                            us_bf / us_pre, us_bf / us_tot, us_tot);
            }
        }
        ck(cudaFree(d_pq), "free");
        ck(cudaFree(d_pst), "free");
        ck(cudaFree(d_psc), "free");
        ck(cudaFree(d_pbf), "free");
    }
    std::printf("qsa_scores_parity: %s\n", g_fail ? "FAIL" : "OK");
    return g_fail ? 1 : 0;
}
