// tests/models/qwen4exp/kernels/qsa_scores_parity.cpp - the decode indexer (block scores, then the cluster top-k): the scores bitwise against
// the per-block reference kernel and within double-precision error of a CPU reference, at the real indexer geometry (tails
// with and without cells, windows of 1..8 rows), for the single-sequence and the segment entry points; a row's scores the
// same in every window width; the fp8 keys (--indexer-fp8) bitwise the fp32 readers over the same decoded rows, for the
// decode entries and the prompt path's own prefill scorers (bf16, two-pass, tensor core); the selection identical to the
// reference top-k on continuous, tied and equal scores; then a microbench line per kernel with the keys warm in L2 and
// flushed from it.
//   qsa_scores_parity [iters]
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "nvfp4_oracle.hpp"   // the host E4M3 codec: e4m3_magnitude_code is kv4_e4m3_code's arithmetic (checked against the codebook search by kv_nvfp4_parity)
#include "basalt/models/qwen4exp/kernels/qsa_two_pass.hpp"   // the two-pass counters (kStatCount, kSt*) the routing check below reads
#include "basalt/kernels/bf16_bits.hpp"   // bf16_from_f32 / f32_from_bf16: the bf16 reader's own operand rounding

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

    {   // the other score readers over the same codes: the BF16 MMA scorer, the TC 3xTF32 scorer, the
        // two-pass scores' selection against the 3xTF32 row, and the 256-wide warp scorer.  These had no
        // fp8 coverage (the audit's gap): the bf16 reader rounds the decoded row and the query to bf16 and
        // accumulates in fp32, so it is exact only against a CPU reference over the bf16 operands (its
        // distance to the fp32 reader is the operand rounding, ~2^-8 relative - bounded loosely); the
        // 3xTF32 reader claims FP32-level accuracy, the existing double bound; the wide reader is the warp
        // arithmetic at another geometry, the same bound.  Three magnitudes: unit-RMS-like keys, keys in
        // E4M3's subnormal range (all |k| < 2^-6) and a mix of the two - the subnormal codes must decode
        // exactly and score as their decoded values everywhere.
        const int nq_cap = 16;
        auto codes_of = [](const std::vector<float>& x) {
            std::vector<uint8_t> c(x.size());
            for (size_t i = 0; i < x.size(); ++i)
                c[i] = (uint8_t) (nvfp4::e4m3_magnitude_code(x[i]) | (std::signbit(x[i]) ? 0x80u : 0u));
            return c;
        };
        auto decoded_of = [](const std::vector<uint8_t>& c) {
            std::vector<float> x(c.size());
            for (size_t i = 0; i < c.size(); ++i) x[i] = nvfp4::e4m3_value(c[i]);
            return x;
        };
        const float scales[3] = {1.0f, 0x1p-7f, 0x1p-5f};   // normal, subnormal (|k| < 2^-6), mixed
        const char* scale_names[3] = {"unit", "sub", "mix"};
        struct Reader { const char* name; bool ran; };
        Reader readers[3] = {{"bf16", false}, {"3xtf32", false}, {"wide", false}};
        for (int sc_i = 0; sc_i < 3; ++sc_i) {
            std::vector<float> pooled_s(pooled.size());
            for (size_t i = 0; i < pooled.size(); ++i) pooled_s[i] = pooled[i] * scales[sc_i];
            const auto codes = codes_of(pooled_s);
            const auto recoded = decoded_of(codes);
            uint8_t* d_pc = dalloc<uint8_t>(codes.size());
            float* d_pr = dalloc<float>(recoded.size());
            up(d_pc, codes);
            up(d_pr, recoded);
            for (const Case& c : cases) {
                std::vector<float> q((size_t) c.nq * IQ * ID);
                for (auto& x : q) x = nd(rng);
                std::vector<int32_t> steps((size_t) c.nq * k::kStepCount, 0);
                for (int i = 0; i < c.nq; ++i) {
                    steps[i * k::kStepCount + k::kStepNKv] = c.nkv[i];
                    steps[i * k::kStepCount + k::kStepNBid] = c.nbid[i];
                    steps[i * k::kStepCount + k::kStepWidth] = (int) k::qsa_selection_width(c.nkv[i], S_);
                }
                up(d_q, q);
                up(d_steps, steps);
                const int64_t active = *std::max_element(c.nbid.begin(), c.nbid.end()) + 1;
                float* d_fp8 = dalloc<float>((size_t) c.nq * MAXB);      // the reader under test
                float* d_f32 = dalloc<float>((size_t) c.nq * MAXB);      // the fp32 reader on the decoded rows
                float* d_tc = dalloc<float>((size_t) c.nq * MAXB);       // the 3xTF32 reader (the two-pass reference row)
                k::qsa_block_scores(d_pr, (int64_t) ID, d_dead, d_q, d_steps, c.nq, MAXB, S_, d_f32, st, active, false);
                const bool bf_ok = k::qsa_block_scores_bf16_ready(S_) &&
                                   k::qsa_block_scores_bf16(d_pr, (int64_t) ID, d_dead, d_q, d_steps, c.nq, MAXB, S_,
                                                            d_fp8, st, active, d_pc);
                if (sc_i == 0) readers[0].ran = readers[0].ran || bf_ok;
                bool tc_ok = false;
                if (ID == 128)
                    tc_ok = k::qsa_block_scores_tc(d_pr, (int64_t) ID, d_dead, d_q, d_steps, c.nq, MAXB, S_, d_tc,
                                                   st, active, d_pc);
                if (sc_i == 0) readers[1].ran = readers[1].ran || tc_ok;
                ck(cudaStreamSynchronize(st), "sync");
                const auto bf = down(d_fp8, (size_t) c.nq * MAXB), f32 = down(d_f32, (size_t) c.nq * MAXB),
                           tc = down(d_tc, (size_t) c.nq * MAXB);
                // the CPU references, in double: the bf16 reader's own operands (keys and queries rounded
                // to bf16), and the decoded rows the fp32-level readers must score as written
                std::vector<float> qb(q);
                for (auto& x : qb) x = k::f32_from_bf16(k::bf16_from_f32(x));
                double bf_dev = 0, bf_far = 0, tc_dev = 0;
                for (int i = 0; i < c.nq; ++i)
                    for (int b = 0; b <= c.nbid[i]; ++b) {
                        const bool tail = b == c.nbid[i];
                        const float* key = tail ? dead.data() : recoded.data() + (size_t) b * ID;
                        double sc = 0, scb = 0;
                        for (int h = 0; h < IQ; ++h) {
                            double d = 0, db = 0;
                            for (int j = 0; j < ID; ++j) {
                                const float kv = key[j];
                                d += (double) kv * q[((size_t) i * IQ + h) * ID + j];
                                db += (double) (tail ? kv : k::f32_from_bf16(k::bf16_from_f32(kv))) *
                                      (double) qb[((size_t) i * IQ + h) * ID + j];
                            }
                            sc += d > 0 ? d : 0;
                            scb += db > 0 ? db : 0;
                        }
                        if (tail && c.nkv[i] % R != 0) sc += 1e9;
                        const double denom = std::max(1.0, std::fabs(sc));
                        if (bf_ok && !tail) {
                            bf_dev = std::max(bf_dev, std::fabs((double) bf[(size_t) i * MAXB + b] - scb) / denom);
                            bf_far = std::max(bf_far, std::fabs((double) bf[(size_t) i * MAXB + b] - sc) / denom);
                        }
                        if (tc_ok)
                            tc_dev = std::max(tc_dev, std::fabs((double) tc[(size_t) i * MAXB + b] - sc) / denom);
                    }
                // the bf16 reader's tail block is the fp32 warp kernel's arithmetic: bitwise the fp32
                // reader's tail on the same rows
                bool bf_tail = true;
                if (bf_ok)
                    for (int i = 0; i < c.nq; ++i)
                        bf_tail = bf_tail && std::memcmp(bf.data() + (size_t) i * MAXB + c.nbid[i],
                                                         f32.data() + (size_t) i * MAXB + c.nbid[i], 4) == 0;
                // the fence on the fp32 reference is loose on purpose: a head whose dot sits near zero flips
                // to the other relu side under the operand rounding and moves the score by a whole head's
                // dot, so a percent-level fence would assert luck, not arithmetic
                const bool bf_pass = !bf_ok || (bf_dev < 2e-4 && bf_far < 0.15 && bf_tail);
                const bool tc_pass = !tc_ok || tc_dev < 5e-5;
                g_fail += !bf_pass + !tc_pass;
                std::printf("%-30s keys %-4s: bf16 vs cpu(bf16 operands) %.3g, vs cpu(fp32) %.3g, tail %s; "
                            "3xtf32 vs cpu %.3g  %s\n", c.label, scale_names[sc_i], bf_dev, bf_far,
                            bf_tail ? "bitwise" : "DIFFERS", tc_dev,
                            bf_pass && tc_pass ? "ok" : "FAIL");
                // the two-pass scores: the selection they give qsa_block_topk must be the 3xTF32 row's
                if (tc_ok && active >= k::two_pass::kMinBlocks) {
                    static char* d_scratch = nullptr;
                    static uint64_t scratch_bytes = 0;
                    if (d_scratch == nullptr) {
                        scratch_bytes = k::qsa_two_pass_scratch_bytes(nq_cap, MAXB);
                        d_scratch = dalloc<char>(scratch_bytes);
                    }
                    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, S_);
                    float* d_tp = dalloc<float>((size_t) c.nq * MAXB);
                    int32_t *d_ids_tp = dalloc<int32_t>((size_t) c.nq * cap), *d_ids_tc = dalloc<int32_t>((size_t) c.nq * cap);
                    const bool keys_ok = k::qsa_two_pass_keys(d_pr, (int64_t) ID, active - 1, nq_cap, MAXB, d_scratch,
                                                              scratch_bytes, st, d_pc);
                    const bool tp_ok = keys_ok &&
                                       k::qsa_block_scores_two_pass(d_pr, (int64_t) ID, d_dead, d_q, d_steps, c.nq,
                                                                    nq_cap, MAXB, S_, d_tp, d_scratch,
                                                                    scratch_bytes, st, active, d_pc);
                    if (tp_ok) {
                        k::qsa_block_topk((const float*) d_tp, d_steps, c.nq, MAXB, cap, S_, d_ids_tp, st);
                        k::qsa_block_topk(d_tc, d_steps, c.nq, MAXB, cap, S_, d_ids_tc, st);
                        ck(cudaStreamSynchronize(st), "sync");
                        const auto ids_tp = down(d_ids_tp, (size_t) c.nq * cap), ids_tc = down(d_ids_tc, (size_t) c.nq * cap);
                        long long same = 0, tot = 0;
                        for (int i = 0; i < c.nq; ++i) {
                            const int w = steps[(size_t) i * k::kStepCount + k::kStepWidth];
                            ++tot;
                            same += std::equal(ids_tp.begin() + (size_t) i * cap, ids_tp.begin() + (size_t) i * cap + w,
                                               ids_tc.begin() + (size_t) i * cap);
                        }
                        g_fail += same != tot;
                        std::printf("%-30s keys %-4s: two-pass selection %lld / %lld rows the 3xtf32 row's  %s\n",
                                    c.label, scale_names[sc_i], same, tot, same == tot ? "ok" : "FAIL");
                    } else {
                        g_fail += 1;
                        std::printf("%-30s keys %-4s: two-pass declined to run  FAIL\n", c.label, scale_names[sc_i]);
                    }
                    cudaFree(d_tp);
                    cudaFree(d_ids_tp);
                    cudaFree(d_ids_tc);
                }
                cudaFree(d_fp8);
                cudaFree(d_f32);
                cudaFree(d_tc);
            }
            cudaFree(d_pc);
            cudaFree(d_pr);
        }
        // the 256-wide warp scorer (Qwen4-MoE's geometry): the same scores at idx_dim 256, fp8 rows and fp32
        // rows, vs the CPU double over the decoded rows
        {
            k::QsaShapes sw = S_;
            sw.idx_dim = 256;
            const int W = 256;
            const int64_t mbw = 8192;   // blocks: the wide kernel is per-(query, block); 8k blocks keep this quick
            std::vector<float> pooled_w((size_t) mbw * W), dead_w(W);
            for (auto& x : pooled_w) x = nd(rng) * 0x1p-5f;   // the mixed magnitude: normals and subnormals
            for (auto& x : dead_w) x = nd(rng);
            const auto codes_w = codes_of(pooled_w);
            const auto recoded_w = decoded_of(codes_w);
            float* d_pw = dalloc<float>(pooled_w.size());
            float* d_rw = dalloc<float>(recoded_w.size());
            uint8_t* d_cw = dalloc<uint8_t>(codes_w.size());
            float* d_dw = dalloc<float>(dead_w.size());
            up(d_pw, pooled_w);
            up(d_rw, recoded_w);
            up(d_cw, codes_w);
            up(d_dw, dead_w);
            for (int fp8_rows = 0; fp8_rows < 2; ++fp8_rows) {
                const int nq = 3;
                std::vector<float> qw((size_t) nq * 4 * W);
                for (auto& x : qw) x = nd(rng);
                std::vector<int32_t> steps((size_t) nq * k::kStepCount, 0);
                const int nkv[3] = {32701, 32702, 32705};
                for (int i = 0; i < nq; ++i) {
                    steps[i * k::kStepCount + k::kStepNKv] = nkv[i];
                    steps[i * k::kStepCount + k::kStepNBid] = nkv[i] / R;
                    steps[i * k::kStepCount + k::kStepWidth] = (int) k::qsa_selection_width(nkv[i], sw);
                }
                float* d_qw = dalloc<float>(qw.size());
                up(d_qw, qw);   // the wide reader reads 4 * 256 floats a row: its own buffer, not d_q
                up(d_steps, steps);
                float* d_out = dalloc<float>((size_t) nq * mbw);
                k::qsa_block_scores_wide(fp8_rows ? (const float*) d_cw : d_pw, (int64_t) W, d_dw, d_qw, d_steps,
                                         nq, mbw, sw, d_out, st, nkv[nq - 1] / R + 1, fp8_rows ? d_cw : nullptr);
                ck(cudaStreamSynchronize(st), "sync");
                const auto got = down(d_out, (size_t) nq * mbw);
                double dev = 0;
                const auto& keys = fp8_rows ? recoded_w : pooled_w;   // what the reader's rows actually hold
                for (int i = 0; i < nq; ++i)
                    for (int b = 0; b <= nkv[i] / R; ++b) {
                        const float* key = b == nkv[i] / R ? dead_w.data() : keys.data() + (size_t) b * W;
                        double sc = 0;
                        for (int h = 0; h < 4; ++h) {
                            double d = 0;
                            for (int j = 0; j < W; ++j) d += (double) key[j] * qw[((size_t) i * 4 + h) * W + j];
                            sc += d > 0 ? d : 0;
                        }
                        if (b == nkv[i] / R && nkv[i] % R != 0) sc += 1e9;
                        dev = std::max(dev, std::fabs((double) got[(size_t) i * mbw + b] - sc) /
                                                std::max(1.0, std::fabs(sc)));
                    }
                readers[2].ran = true;
                g_fail += dev >= 1e-5;
                std::printf("%-30s wide %-4s rows vs cpu double: %.3g  %s\n", "3 rows at 32k blocks",
                            fp8_rows ? "fp8" : "fp32", dev, dev < 1e-5 ? "ok" : "FAIL");
                cudaFree(d_out);
                cudaFree(d_qw);
            }
            cudaFree(d_pw);
            cudaFree(d_rw);
            cudaFree(d_cw);
            cudaFree(d_dw);
        }
        for (const Reader& r : readers) {
            if (!r.ran) std::printf("%-30s reader did not run on this card  %s\n", r.name, "SKIP");
        }
    }

    {   // the prefill side of --indexer-fp8: the prompt scorer's own fp8 readers. prefill/qsa.cpp scores each
        // chunk with qsa_block_scores_bf16 (block_scores_bf16_kernel<true>), falls back to
        // qsa_block_scores_two_pass (tp_keys_kernel<true>, tp_score1_kernel<true>, tp_rescore_kernel<true>,
        // tp_full_kernel<true>; tp_band_kernel reads no keys) and then qsa_block_scores_tc
        // (block_scores_tc_kernel<true>); only a card without tensor cores reaches qsa_block_scores's
        // generic <true>, which the decode block above already covers. Every reader decodes the codes first
        // (qsa_pooled_row4<true>) and runs its own arithmetic unchanged, so each prefill instantiation must
        // come out bitwise its FP32 instantiation over the same decoded rows - also through a session
        // group's interleaved rows (pooled_stride = idx_dim * layers, the state's row every `layers`-th
        // row), whose byte pitch the single-state stride never exercises. No CPU double bound here: the
        // bf16/tf32 rows are deliberately coarser than the reference kernel's; the contract is
        // decode-then-identical-arithmetic, bitwise.
        std::vector<uint8_t> codes((size_t) MAXB * ID);
        std::vector<float> decoded((size_t) MAXB * ID);
        for (size_t i = 0; i < codes.size(); ++i) {
            const uint32_t cd = nvfp4::e4m3_magnitude_code(pooled[i]) | (std::signbit(pooled[i]) ? 0x80u : 0u);
            codes[i] = (uint8_t) cd;
            decoded[i] = (float) nvfp4::e4m3_value(cd);   // exact, and what the intrinsic decodes the byte back to
        }
        uint8_t* d_codes = dalloc<uint8_t>(codes.size());
        float* d_dec = dalloc<float>(decoded.size());
        float *d_pf8 = dalloc<float>((size_t) 16 * MAXB), *d_pf32 = dalloc<float>((size_t) 16 * MAXB);
        // the tc pair's own rows: the calls run unordered on one stream, so a bf16 call into the same rows
        // would overwrite the tc bytes before their compare reads them
        float *d_tc8 = dalloc<float>((size_t) 16 * MAXB), *d_tc32 = dalloc<float>((size_t) 16 * MAXB);
        up(d_codes, codes);
        up(d_dec, decoded);
        for (const Case* c : {&cases[1], &cases[4], &cases[7]}) {
            std::vector<float> q((size_t) c->nq * IQ * ID);
            for (auto& x : q) x = nd(rng);
            std::vector<int32_t> steps((size_t) c->nq * k::kStepCount, 0);
            for (int i = 0; i < c->nq; ++i) {
                steps[i * k::kStepCount + k::kStepNKv] = c->nkv[i];
                steps[i * k::kStepCount + k::kStepNBid] = c->nbid[i];
                steps[i * k::kStepCount + k::kStepWidth] = 1;
            }
            up(d_q, q);
            up(d_steps, steps);
            const int64_t active = *std::max_element(c->nbid.begin(), c->nbid.end()) + 1;
            ck(cudaMemset(d_pf8, 0, (size_t) c->nq * MAXB * 4), "z");
            ck(cudaMemset(d_pf32, 0, (size_t) c->nq * MAXB * 4), "z");
            ck(cudaMemset(d_tc8, 0, (size_t) c->nq * MAXB * 4), "z");
            ck(cudaMemset(d_tc32, 0, (size_t) c->nq * MAXB * 4), "z");
            const bool tc8 = k::qsa_block_scores_tc(d_dec, (int64_t) ID, d_dead, d_q, d_steps, c->nq, MAXB, S_, d_tc8,
                                                    st, active, d_codes);
            const bool tc32 = k::qsa_block_scores_tc(d_dec, (int64_t) ID, d_dead, d_q, d_steps, c->nq, MAXB, S_, d_tc32,
                                                     st, active, nullptr);
            const bool bf8 = k::qsa_block_scores_bf16(d_dec, (int64_t) ID, d_dead, d_q, d_steps, c->nq, MAXB, S_, d_pf8,
                                                      st, active, d_codes);
            const bool bf32 = k::qsa_block_scores_bf16(d_dec, (int64_t) ID, d_dead, d_q, d_steps, c->nq, MAXB, S_, d_pf32,
                                                       st, active, nullptr);
            ck(cudaStreamSynchronize(st), "sync");
            const auto tc_got8 = down(d_tc8, (size_t) c->nq * MAXB), tc_got32 = down(d_tc32, (size_t) c->nq * MAXB);
            const auto got8 = down(d_pf8, (size_t) c->nq * MAXB), got32 = down(d_pf32, (size_t) c->nq * MAXB);
            const bool tc = tc8 && tc32 && std::memcmp(tc_got8.data(), tc_got32.data(), tc_got8.size() * 4) == 0;
            const bool bf = bf8 && bf32 && std::memcmp(got8.data(), got32.data(), got8.size() * 4) == 0;
            const bool ok = tc && bf;
            g_fail += !ok;
            std::printf("%-30s prefill fp8 readers: tc %s, bf16 %s (bitwise the fp32 readers over the decoded rows)  %s\n",
                        c->label, tc ? "bitwise" : "DIFFERS", bf ? "bitwise" : "DIFFERS", ok ? "ok" : "FAIL");
        }
        {   // a session group's interleaved rows and the two-pass scorer: two states' rows interleaved at
            // pooled_stride 2 * idx_dim, the calls reading the first state's rows (the tenant's base at offset
            // 0 - the neighbour rows between its own are never touched), and the two-pass pair
            // (qsa_two_pass_keys then qsa_block_scores_two_pass) over those rows
            const int64_t stride2 = 2 * (int64_t) ID, rows2 = 256;
            std::vector<uint8_t> codes2((size_t) rows2 * (size_t) stride2);
            std::vector<float> decoded2((size_t) rows2 * (size_t) stride2);
            for (int64_t r = 0; r < rows2; ++r)
                for (int64_t d = 0; d < ID; ++d) {
                    const float v = pooled[(size_t) ((r % 64) * ID + d)];
                    const uint32_t cd = nvfp4::e4m3_magnitude_code(v) | (std::signbit(v) ? 0x80u : 0u);
                    codes2[(size_t) (r * stride2 + d)] = (uint8_t) cd;
                    decoded2[(size_t) (r * stride2 + d)] = (float) nvfp4::e4m3_value(cd);
                }
            uint8_t* d_codes2 = dalloc<uint8_t>(codes2.size());
            float* d_dec2 = dalloc<float>(decoded2.size());
            up(d_codes2, codes2);
            up(d_dec2, decoded2);
            const Case* c = &cases[4];   // 5 rows, nbid 63..96: the rows fit the interleaved pool's pitch
            std::vector<float> q((size_t) c->nq * IQ * ID);
            for (auto& x : q) x = nd(rng);
            std::vector<int32_t> steps((size_t) c->nq * k::kStepCount, 0);
            for (int i = 0; i < c->nq; ++i) {
                steps[i * k::kStepCount + k::kStepNKv] = c->nkv[i];
                steps[i * k::kStepCount + k::kStepNBid] = c->nbid[i];
                steps[i * k::kStepCount + k::kStepWidth] = 1;
            }
            up(d_q, q);
            up(d_steps, steps);
            const int64_t active = *std::max_element(c->nbid.begin(), c->nbid.end()) + 1;
            ck(cudaMemset(d_pf8, 0, (size_t) c->nq * MAXB * 4), "z");
            ck(cudaMemset(d_pf32, 0, (size_t) c->nq * MAXB * 4), "z");
            ck(cudaMemset(d_tc8, 0, (size_t) c->nq * MAXB * 4), "z");
            ck(cudaMemset(d_tc32, 0, (size_t) c->nq * MAXB * 4), "z");
            const bool tc8 = k::qsa_block_scores_tc(d_dec2, stride2, d_dead, d_q, d_steps, c->nq, MAXB, S_, d_tc8,
                                                    st, active, d_codes2);
            const bool tc32 = k::qsa_block_scores_tc(d_dec2, stride2, d_dead, d_q, d_steps, c->nq, MAXB, S_, d_tc32,
                                                     st, active, nullptr);
            const bool bf8 = k::qsa_block_scores_bf16(d_dec2, stride2, d_dead, d_q, d_steps, c->nq, MAXB, S_, d_pf8,
                                                      st, active, d_codes2);
            const bool bf32 = k::qsa_block_scores_bf16(d_dec2, stride2, d_dead, d_q, d_steps, c->nq, MAXB, S_, d_pf32,
                                                       st, active, nullptr);
            ck(cudaStreamSynchronize(st), "sync");
            const auto tc_got8 = down(d_tc8, (size_t) c->nq * MAXB), tc_got32 = down(d_tc32, (size_t) c->nq * MAXB);
            const auto got8 = down(d_pf8, (size_t) c->nq * MAXB), got32 = down(d_pf32, (size_t) c->nq * MAXB);
            const bool inter = tc8 && tc32 && bf8 && bf32 &&
                               std::memcmp(tc_got8.data(), tc_got32.data(), tc_got8.size() * 4) == 0 &&
                               std::memcmp(got8.data(), got32.data(), got8.size() * 4) == 0;
            const uint64_t tp_bytes = k::qsa_two_pass_scratch_bytes(8, 128);
            uint8_t *d_tp8 = dalloc<uint8_t>(tp_bytes), *d_tp32 = dalloc<uint8_t>(tp_bytes);
            float *d_t8 = dalloc<float>((size_t) 8 * 128), *d_t32 = dalloc<float>((size_t) 8 * 128);
            ck(cudaMemset(d_t8, 0, (size_t) 8 * 128 * 4), "z");
            ck(cudaMemset(d_t32, 0, (size_t) 8 * 128 * 4), "z");
            // A count with a live tail routes nothing: the tail's +1e9 score is the cut-off and no bounded
            // block's interval reaches it, so the band lists no block for the re-score and its element-wise
            // key reader (qsa_pooled_val, the only reader left to the re-score stage) never runs. These counts
            // keep no tail cells, so the cut-off sits at an ordinary block and the band lists the blocks around
            // it (asserted through the counters below: no identity, no full tile, blocks scored again). The
            // key norms those bounds are made of come off the same codes (tp_keys_stage's row4 read): a wrong
            // norm moves the band's window and flips which blocks the re-score rewrites with 3xTF32 bytes,
            // which the row compare here sees. The regime is synthetic - the engine gates the pair on
            // two_pass::kMinBlocks blocks and a width below the real selection's - the reader parity is what
            // carries.
            for (int i = 0; i < c->nq; ++i) {
                steps[i * k::kStepCount + k::kStepNKv] = c->nbid[i] * R;   // the tail keeps no cells
                steps[i * k::kStepCount + k::kStepNBid] = c->nbid[i];
                steps[i * k::kStepCount + k::kStepWidth] = 1;
            }
            up(d_steps, steps);
            unsigned long long tp_stat[k::two_pass::kStatCount] = {};
            k::qsa_two_pass_stats(tp_stat, true, st);   // zero the counters: they cover this pair only
            const bool k8 = k::qsa_two_pass_keys((const float*) d_codes2, stride2, active, 8, 128, d_tp8, tp_bytes, st,
                                                 d_codes2);
            const bool s8 = k::qsa_block_scores_two_pass((const float*) d_codes2, stride2, d_dead, d_q, d_steps, c->nq, 8,
                                                         128, S_, d_t8, d_tp8, tp_bytes, st, active, d_codes2);
            ck(cudaStreamSynchronize(st), "sync");
            const bool k32 = k::qsa_two_pass_keys(d_dec2, stride2, active, 8, 128, d_tp32, tp_bytes, st, nullptr);
            const bool s32 = k::qsa_block_scores_two_pass(d_dec2, stride2, d_dead, d_q, d_steps, c->nq, 8, 128, S_, d_t32,
                                                          d_tp32, tp_bytes, st, active, nullptr);
            ck(cudaStreamSynchronize(st), "sync");
            const auto tp8 = down(d_t8, (size_t) c->nq * 128), tp32 = down(d_t32, (size_t) c->nq * 128);
            const bool routed = k::qsa_two_pass_stats(tp_stat, false, st) &&
                                tp_stat[k::two_pass::kStCalls] == 2 &&
                                tp_stat[k::two_pass::kStQueries] == 2u * (unsigned) c->nq &&
                                tp_stat[k::two_pass::kStIdentity] == 0 && tp_stat[k::two_pass::kStFull] == 0 &&
                                tp_stat[k::two_pass::kStBand] > 0;
            const bool tp = k8 && s8 && k32 && s32 && routed &&
                            std::memcmp(tp8.data(), tp32.data(), tp8.size() * 4) == 0;
            const bool ok = inter && tp;
            g_fail += !ok;
            std::printf("%-30s prefill fp8 readers, interleaved stride: tc and bf16 %s; two-pass %s  %s\n", c->label,
                        inter ? "bitwise" : "DIFFERS", tp ? "bitwise" : "DIFFERS", ok ? "ok" : "FAIL");
            cudaFree(d_codes2);
            cudaFree(d_dec2);
            cudaFree(d_tp8);
            cudaFree(d_tp32);
            cudaFree(d_t8);
            cudaFree(d_t32);
        }
        cudaFree(d_codes);
        cudaFree(d_dec);
        cudaFree(d_pf8);
        cudaFree(d_pf32);
        cudaFree(d_tc8);
        cudaFree(d_tc32);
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
