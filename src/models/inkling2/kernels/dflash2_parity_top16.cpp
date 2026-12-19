// src/models/inkling2/kernels/dflash2_parity_top16.cpp - the DFlash 2 parity test's top16 checks on a Q8 head in
// planes: the rescore against the CPU, the shortlist, and the selection's cutoffs.
#include "dflash2_parity_common.hpp"

#include "basalt/models/inkling2/dflash2_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace basalt::models::inkling2;

namespace {

// A Q8 head in planes (int8 codes [V][E], then fp16 scales [V][NB]) and R draft rows in Q8_1, for the rescore tests.
struct Q81h {
    __half d, s;
    int8_t q[32];
};
static_assert(sizeof(Q81h) == 36, "block_q8_1");
struct RescoreHead {
    int V = 0;
    std::vector<uint8_t> planes;
    std::vector<float> scale;   // the fp16 scales' values
    std::vector<Q81h> hq;
    size_t code_b() const { return (size_t) V * E; }
};

RescoreHead make_rescore_head(int V, int R) {
    constexpr int NB = E / 32;
    RescoreHead h;
    h.V = V;
    h.planes.resize(h.code_b() + (size_t) V * NB * 2);
    uint64_t st = 0x9e3779b97f4a7c15ull;
    for (size_t i = 0; i < h.code_b(); i += 8) {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        std::memcpy(&h.planes[i], &st, 8);
    }
    h.scale.resize((size_t) V * NB);
    for (size_t i = 0; i < h.scale.size(); ++i) {
        const __half s = __float2half(0.001f + 0.0005f * (float) ((i * 2654435761u) % 7));
        h.scale[i] = __half2float(s);
        std::memcpy(&h.planes[h.code_b() + 2 * i], &s, 2);
    }
    h.hq.resize((size_t) R * NB);
    const auto x = randn((size_t) R * E, 1.f);
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < NB; ++b) {
            float amax = 0;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[(size_t) r * E + b * 32 + j]));
            Q81h& o = h.hq[(size_t) r * NB + b];
            const float d = amax / 127.f;
            o.d = __float2half(d);
            o.s = __float2half(0.f);
            for (int j = 0; j < 32; ++j) o.q[j] = (int8_t) std::lrint(d > 0 ? x[(size_t) r * E + b * 32 + j] / d : 0.f);
        }
    return h;
}

// Head row `to` a copy of row `from` (codes and scales).
void copy_head_row(RescoreHead& h, int from, int to) {
    constexpr int NB = E / 32;
    std::memcpy(&h.planes[(size_t) to * E], &h.planes[(size_t) from * E], E);
    std::memcpy(&h.planes[h.code_b() + (size_t) to * NB * 2], &h.planes[h.code_b() + (size_t) from * NB * 2], NB * 2);
    std::memcpy(&h.scale[(size_t) to * NB], &h.scale[(size_t) from * NB], NB * 4);
}

// Head row `id` aligned with draft row r's codes: its rescore far above any random row's.
void strong_head_row(RescoreHead& h, int r, int id) {
    constexpr int NB = E / 32;
    for (int b = 0; b < NB; ++b)
        for (int j = 0; j < 32; ++j) {
            const int8_t q = h.hq[(size_t) r * NB + b].q[j];
            h.planes[(size_t) id * E + b * 32 + j] = (uint8_t) (int8_t) (q > 0 ? 100 : q < 0 ? -100 : 0);
        }
}

// Packed Q8_0 blocks ({fp16 scale, 32 codes} a block) of the same head.
std::vector<uint8_t> packed_q8_0(const RescoreHead& h) {
    constexpr int NB = E / 32;
    std::vector<uint8_t> o((size_t) h.V * NB * 34);
    for (size_t v = 0; v < (size_t) h.V; ++v)
        for (int b = 0; b < NB; ++b) {
            uint8_t* blk = &o[(v * NB + b) * 34];
            std::memcpy(blk, &h.planes[h.code_b() + (v * NB + b) * 2], 2);
            std::memcpy(blk + 2, &h.planes[v * E + b * 32], 32);
        }
    return o;
}

double rescore_ref(const RescoreHead& h, int r, int id) {
    constexpr int NB = E / 32;
    double acc = 0;
    for (int b = 0; b < NB; ++b) {
        const Q81h& q = h.hq[(size_t) r * NB + b];
        int sumi = 0;
        for (int j = 0; j < 32; ++j) sumi += (int) (int8_t) h.planes[(size_t) id * E + b * 32 + j] * q.q[j];
        acc += (double) h.scale[(size_t) id * NB + b] * (double) __half2float(q.d) * sumi;
    }
    return acc;
}

// The chunks' candidates of a row in stage-1 order: each 4,096-column chunk's best min(16, its columns) by logit, then
// lower id; NaN logits never elected.
std::vector<int> unary_order(const float* lr, int V) {
    const auto better = [&](int a, int b) { return lr[a] > lr[b] || (lr[a] == lr[b] && a < b); };
    std::vector<int> uni;
    for (int c0 = 0; c0 < V; c0 += 4096) {
        std::vector<int> ids;
        for (int i = c0; i < std::min(V, c0 + 4096); ++i)
            if (!std::isnan(lr[i])) ids.push_back(i);
        const size_t k = std::min<size_t>(kDf2TopK, ids.size());
        std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), better);
        uni.insert(uni.end(), ids.begin(), ids.begin() + k);
    }
    std::sort(uni.begin(), uni.end(), better);
    return uni;
}

// CPU top16 of draft row r: the best 64 by stage-1 logit, ordered by double rescore, then lower id.
std::vector<std::pair<double, int>> top16_ref(const RescoreHead& h, const float* lr, int r) {
    auto uni = unary_order(lr, h.V);
    uni.resize(std::min<size_t>(uni.size(), kDf2Rescore));
    std::vector<std::pair<double, int>> rs;
    for (int id : uni) rs.push_back({rescore_ref(h, r, id), id});
    std::sort(rs.begin(), rs.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    return rs;
}

// Every row's 16 kept ids exactly the CPU's, in order, and their values near the double rescore; a row with fewer than 16
// candidates pads with empty slots (id 0x7fffffff, logit -inf).
void check_top16_exact(const char* what, const RescoreHead& h, const std::vector<float>& logits, int R,
                       const std::vector<int32_t>& cand) {
    bool ids_ok = true;
    std::vector<float> got;
    std::vector<double> ref;
    for (int r = 0; r < R; ++r) {
        const auto rs = top16_ref(h, &logits[(size_t) r * h.V], r);
        for (int k = 0; k < kDf2TopK; ++k) {
            float gv;
            std::memcpy(&gv, &cand[(size_t) r * 32 + 16 + k], 4);
            if (k >= (int) rs.size()) {
                if (cand[(size_t) r * 32 + k] != 0x7fffffff || !(std::isinf(gv) && gv < 0)) ids_ok = false;
            } else if (cand[(size_t) r * 32 + k] != rs[(size_t) k].second) ids_ok = false;
            else {
                got.push_back(gv);
                ref.push_back(rs[(size_t) k].first);
            }
        }
    }
    std::printf("  %-44s %s\n", what, ids_ok ? "exact PASS" : "FAIL");
    if (!ids_ok) ++failures;
    check_close((std::string(what) + ": values").c_str(), got, ref, 1e-5);
}

}  // namespace

namespace inkling2_dflash2_parity_detail {

// The production top16: candidates rescored on a 200,064-row Q8 head in planes. Against the CPU: the 16 kept ids exactly
// the CPU's (the best 64 of the chunks' Top-16 by stage-1 logit, ordered by double rescore), their values and the tail
// LSE in double. Bits: a row's output the same at 1, 3 and 7 rows a call, and the outputs' hash (old and new builds must
// print the same). `bench`: us a call at 1, 3 and 7 rows, the head's rows out of L2 and the logits in it, as the head gemm
// leaves them.
void test_top16_rescore(bool bench) {
    constexpr int V = kVocab, NB = E / 32, R = kDf2Drafts;
    const float cap = 30.0f;
    const RescoreHead h = make_rescore_head(V, R);
    auto logits_h = randn((size_t) R * V, 3.0f);
    logits_h[(size_t) V + 4096 * 3 + 7] = logits_h[(size_t) V + 4096 * 9 + 1] = 13.5f;   // a tie across chunks

    uint8_t* planes_d = dev(h.planes);
    Q81h* hq_d = dev(h.hq);
    float* logits_d = dev(logits_h);
    uint8_t* scr_d = zeros<uint8_t>(dflash2_top16_scratch_bytes(R, V));
    int32_t* cand_d = zeros<int32_t>((size_t) R * 2 * kDf2TopK);
    float* tail_d = zeros<float>((size_t) R * 2);
    const auto run = [&](int rows, int r0) {
        dflash2_top16(logits_d + (size_t) r0 * V, planes_d, true, hq_d + (size_t) r0 * NB, rows, V, V, cap, scr_d,
                      cand_d + (size_t) r0 * 2 * kDf2TopK, tail_d + (size_t) r0 * 2, nullptr);
    };
    run(R, 0);
    const auto cand_h = host(cand_d, (size_t) R * 2 * kDf2TopK);
    const auto tail_h = host(tail_d, (size_t) R * 2);
    check_top16_exact("top16 rescore: kept ids", h, logits_h, R, cand_h);

    std::vector<float> got_tail;
    std::vector<double> ref_tail;
    for (int r = 0; r < R; ++r) {
        const float* lr = &logits_h[(size_t) r * V];
        double m_all = -INFINITY;
        for (int i = 0; i < V; ++i) m_all = std::max(m_all, cap * std::tanh((double) lr[i] / cap));
        double l_all = 0;
        for (int i = 0; i < V; ++i) l_all += std::exp(cap * std::tanh((double) lr[i] / cap) - m_all);
        bool ids_in = true;
        for (int k = 0; k < kDf2TopK; ++k) {
            const int32_t id = cand_h[(size_t) r * 32 + k];
            if (id < 0 || id >= V) ids_in = false;
            else l_all -= std::exp(cap * std::tanh((double) lr[id] / cap) - m_all);
        }
        if (!ids_in) {
            std::printf("  top16 rescore: row %d kept an id out of the vocabulary FAIL\n", r);
            ++failures;
            continue;
        }
        got_tail.push_back(tail_h[2 * r]);
        ref_tail.push_back(m_all);
        got_tail.push_back(tail_h[2 * r + 1]);
        ref_tail.push_back(l_all);
    }
    check_close("top16 rescore: tail LSE vs double", got_tail, ref_tail, 1e-2);

    bool rows_ok = true;
    for (const int n : {1, 3}) {
        cudaMemset(cand_d, 0, (size_t) R * 2 * kDf2TopK * 4);
        cudaMemset(tail_d, 0, (size_t) R * 2 * 4);
        for (int r0 = 0; r0 + n <= R; r0 += n) run(n, r0);
        const size_t done = (size_t) (R / n) * n;
        rows_ok = rows_ok && host(cand_d, done * 2 * kDf2TopK) == std::vector<int32_t>(cand_h.begin(), cand_h.begin() + done * 32) &&
                  host(tail_d, done * 2) == std::vector<float>(tail_h.begin(), tail_h.begin() + done * 2);
    }
    std::printf("  %-44s %s\n", "top16 rescore: rows at 1 / 3 / 7 a call", rows_ok ? "bitwise PASS" : "FAIL");
    if (!rows_ok) ++failures;
    unsigned long long hash = 1469598103934665603ull;
    for (const int32_t v : cand_h) hash = (hash ^ (uint32_t) v) * 1099511628211ull;
    for (const float v : tail_h) {
        uint32_t u;
        std::memcpy(&u, &v, 4);
        hash = (hash ^ u) * 1099511628211ull;
    }
    std::printf("  top16 rescore hash: %016llx\n", hash);

    if (bench) {
        // 192 MiB written before each call, then the logits read back into L2
        uint8_t* flush = zeros<uint8_t>((size_t) 192 << 20);
        float* warm = zeros<float>((size_t) R * V);
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        for (const int n : {1, 3, 7}) {
            for (const bool rescored : {false, true}) {
                double us = 0;
                const int iters = 20;
                for (int i = 0; i < iters + 2; ++i) {
                    cudaMemsetAsync(flush, i & 0xff, (size_t) 192 << 20);
                    cudaMemcpyAsync(warm, logits_d, (size_t) n * V * 4, cudaMemcpyDeviceToDevice);
                    cudaEventRecord(e0);
                    dflash2_top16(logits_d, rescored ? planes_d : nullptr, true, hq_d, n, V, V, cap, scr_d, cand_d, tail_d,
                                  nullptr);
                    cudaEventRecord(e1);
                    cudaEventSynchronize(e1);
                    float ms = 0;
                    cudaEventElapsedTime(&ms, e0, e1);
                    if (i >= 2) us += 1e3 * ms;
                }
                std::printf("  bench top16 %s %d rows x %d: %.1f us (head cold, logits in L2)\n", rescored ? "Q8-rescored" : "unrescored", n, V,
                            us / iters);
            }
        }
        cudaFree(flush);
        cudaFree(warm);
    }
    cudaFree(planes_d); cudaFree(hq_d); cudaFree(logits_d); cudaFree(scr_d); cudaFree(cand_d); cudaFree(tail_d);
}

// The --draft-vocab shortlist: the head scores K columns, column c token map[c] (a scattered permutation of K of the
// 200,064 ids). Against the CPU: stage 1's per-chunk best over the K columns, mapped to ids, the best 64 by (logit, id)
// rescored on the whole Q8 head; the 16 kept ids exactly, their values, and the tail LSE over the shortlist's columns.
void test_top16_shortlist(bool bench) {
    constexpr int V = kVocab, R = 3, K = 3 * 4096 + 1000, LD = (K + 127) / 128 * 128;
    const float cap = 30.0f;
    const RescoreHead h = make_rescore_head(V, R);
    std::vector<int32_t> map(V);
    for (int i = 0; i < V; ++i) map[(size_t) i] = i;
    uint64_t st = 0x2545f4914f6cdd1dull;
    for (int i = V - 1; i > 0; --i) {   // Fisher-Yates, the first K kept
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        std::swap(map[(size_t) i], map[(size_t) (st % (uint64_t) (i + 1))]);
    }
    map.resize(K);
    // the head product's stride: whole 128-row tiles, the padding columns far above any real logit (top16 must not read them)
    auto logits_h = randn((size_t) R * LD, 3.0f);
    for (int r = 0; r < R; ++r)
        for (int c = K; c < LD; ++c) logits_h[(size_t) r * LD + c] = 1e30f;
    logits_h[(size_t) LD + 4096 + 5] = logits_h[(size_t) LD + 2 * 4096 + 9] = 12.5f;   // a logit tie across chunks

    uint8_t* planes_d = dev(h.planes);
    Q81h* hq_d = dev(h.hq);
    float* logits_d = dev(logits_h);
    int32_t* map_d = dev(map);
    uint8_t* scr_d = zeros<uint8_t>(dflash2_top16_scratch_bytes(R, K));
    int32_t* cand_d = zeros<int32_t>((size_t) R * 2 * kDf2TopK);
    float* tail_d = zeros<float>((size_t) R * 2);
    dflash2_top16(logits_d, planes_d, true, hq_d, R, V, LD, cap, scr_d, cand_d, tail_d, nullptr, map_d, K);
    const auto cand = host(cand_d, (size_t) R * 2 * kDf2TopK);
    const auto tail = host(tail_d, (size_t) R * 2);

    bool ids_ok = true;
    std::vector<float> got, got_tail;
    std::vector<double> ref, ref_tail;
    for (int r = 0; r < R; ++r) {
        const float* lr = &logits_h[(size_t) r * LD];
        auto cols = unary_order(lr, K);   // stage 1 over the shortlist's columns
        std::vector<std::pair<float, int>> by_id;
        for (int c : cols) by_id.push_back({lr[c], map[(size_t) c]});
        std::sort(by_id.begin(), by_id.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        by_id.resize(std::min<size_t>(by_id.size(), kDf2Rescore));
        std::vector<std::pair<double, int>> rs;
        for (const auto& p : by_id) rs.push_back({rescore_ref(h, r, p.second), p.second});
        std::sort(rs.begin(), rs.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        double m_all = -INFINITY, l_all = 0;
        for (int c = 0; c < K; ++c) m_all = std::max(m_all, cap * std::tanh((double) lr[c] / cap));
        for (int c = 0; c < K; ++c) l_all += std::exp(cap * std::tanh((double) lr[c] / cap) - m_all);
        for (int k = 0; k < kDf2TopK; ++k) {
            const int32_t id = cand[(size_t) r * 32 + k];
            float gv;
            std::memcpy(&gv, &cand[(size_t) r * 32 + 16 + k], 4);
            if (id != rs[(size_t) k].second) ids_ok = false;
            got.push_back(gv);
            ref.push_back(rs[(size_t) k].first);
            for (const auto& p : by_id)
                if (p.second == id) l_all -= std::exp(cap * std::tanh((double) p.first / cap) - m_all);
        }
        got_tail.push_back(tail[2 * r]);
        ref_tail.push_back(m_all);
        got_tail.push_back(tail[2 * r + 1]);
        ref_tail.push_back(l_all);
    }
    std::printf("  %-44s %s\n", "top16 shortlist: kept ids", ids_ok ? "exact PASS" : "FAIL");
    if (!ids_ok) ++failures;
    check_close("top16 shortlist: values", got, ref, 1e-5);
    check_close("top16 shortlist: tail LSE vs double", got_tail, ref_tail, 1e-2);
    if (bench) {   // us a call at 7 draft rows: a 32,768-token shortlist against the whole vocabulary, head rows out of L2
        constexpr int D = kDf2Drafts, KS = 32768;
        std::vector<int32_t> map32(map.begin(), map.end());
        for (int i = (int) map32.size(); i < KS; ++i) map32.push_back((int32_t) ((size_t) i * 6151 % V));
        std::vector<char> used((size_t) V, 0);
        map32.clear();
        for (int i = 0; (int) map32.size() < KS; ++i)
            if (!used[(size_t) (i * 6151 % V)]) {
                used[(size_t) (i * 6151 % V)] = 1;
                map32.push_back(i * 6151 % V);
            }
        auto lg = randn((size_t) D * V, 3.0f);
        auto hq7 = make_rescore_head(1, D).hq;
        float* lg_d = dev(lg);
        int32_t* m32_d = dev(map32);
        Q81h* hq7_d = dev(hq7);
        uint8_t* scr7 = zeros<uint8_t>(dflash2_top16_scratch_bytes(D, V));
        int32_t* c7 = zeros<int32_t>((size_t) D * 2 * kDf2TopK);
        float* t7 = zeros<float>((size_t) D * 2);
        uint8_t* flush = zeros<uint8_t>((size_t) 192 << 20);
        cudaStream_t st = nullptr;
        cudaStreamCreate(&st);
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        for (const bool shortlist : {false, true}) {
            const int iters = 20;
            double us = 0;
            for (int i = 0; i < iters + 2; ++i) {
                cudaMemsetAsync(flush, i & 0xff, (size_t) 192 << 20, st);   // head rows and logits out of L2
                cudaEventRecord(e0, st);
                dflash2_top16(lg_d, planes_d, true, hq7_d, D, V, shortlist ? KS : V, cap, scr7, c7, t7, st,
                              shortlist ? m32_d : nullptr, KS);
                cudaEventRecord(e1, st);
                cudaEventSynchronize(e1);
                float ms = 0;
                cudaEventElapsedTime(&ms, e0, e1);
                if (i >= 2) us += 1e3 * ms;
            }
            std::printf("  bench top16 %d rows x %d columns%s: %.1f us (after a 192 MiB flush)\n", D, shortlist ? KS : V,
                        shortlist ? " (shortlist)" : "", us / iters);
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaStreamDestroy(st);
        cudaFree(lg_d); cudaFree(m32_d); cudaFree(hq7_d); cudaFree(scr7); cudaFree(c7); cudaFree(t7); cudaFree(flush);
    }
    cudaFree(planes_d); cudaFree(hq_d); cudaFree(logits_d); cudaFree(map_d); cudaFree(scr_d); cudaFree(cand_d); cudaFree(tail_d);
}

// The selection's cutoffs, exact against the CPU. A 200,064-row head: in row 0 the 64th and 65th candidates tie on their
// logit and their head rows are equal and far above the rest (only the lower id is rescored, and kept first), and the 16th
// and 17th kept tie on their rescore (the lower id kept); row 1 has -inf logits. A 12,298-row head (a last chunk of 10
// columns, so 6 empty slots among the 64; one chunk -inf but for 3 columns), in planes and as packed Q8_0 blocks. NaN
// logits on that head: a third of row 0's, and all but 10 of row 1's (its last 6 kept slots empty).
void test_top16_cutoffs() {
    const float cap = 30.0f;
    const auto run = [&](const RescoreHead& h, const void* head_d, bool planes, const std::vector<float>& logits, int R) {
        float* logits_d = dev(logits);
        Q81h* hq_d = dev(h.hq);
        uint8_t* scr_d = zeros<uint8_t>(dflash2_top16_scratch_bytes(R, h.V));
        int32_t* cand_d = zeros<int32_t>((size_t) R * 2 * kDf2TopK);
        float* tail_d = zeros<float>((size_t) R * 2);
        dflash2_top16(logits_d, head_d, planes, hq_d, R, h.V, h.V, cap, scr_d, cand_d, tail_d, nullptr);
        auto cand = host(cand_d, (size_t) R * 2 * kDf2TopK);
        cudaFree(logits_d); cudaFree(hq_d); cudaFree(scr_d); cudaFree(cand_d); cudaFree(tail_d);
        return cand;
    };
    {
        constexpr int V = kVocab, R = 3;
        RescoreHead h = make_rescore_head(V, R);
        auto logits = randn((size_t) R * V, 3.0f);
        const auto u = unary_order(logits.data(), V);
        const int a = u[kDf2Rescore - 1], b = u[kDf2Rescore];
        logits[(size_t) b] = logits[(size_t) a];
        strong_head_row(h, 0, a);
        copy_head_row(h, a, b);
        const auto rs = top16_ref(h, logits.data(), 0);
        copy_head_row(h, rs[kDf2TopK - 1].second, rs[kDf2TopK].second);
        const auto tie = top16_ref(h, logits.data(), 0);
        const bool fixed = tie[0].second == std::min(a, b) && tie[kDf2TopK - 1].first == tie[kDf2TopK].first;
        for (int i = 0; i < 200; ++i) logits[(size_t) V + (size_t) i * 997] = -INFINITY;
        uint8_t* planes_d = dev(h.planes);
        const auto cand = run(h, planes_d, true, logits, R);
        cudaFree(planes_d);
        std::printf("  %-44s %s\n", "top16 cutoffs: the fixture's ties in place", fixed ? "PASS" : "FAIL");
        if (!fixed) ++failures;
        check_top16_exact("top16 cutoffs: ties at ranks 64 and 16", h, logits, R, cand);
    }
    {
        constexpr int V = 3 * 4096 + 10, R = 2;
        const RescoreHead h = make_rescore_head(V, R);
        auto logits = randn((size_t) R * V, 3.0f);
        for (int i = 4096; i < 2 * 4096; ++i)
            if (i % 1000 != 7) logits[(size_t) i] = -INFINITY;
        uint8_t* planes_d = dev(h.planes);
        uint8_t* q80_d = dev(packed_q8_0(h));
        const auto cp = run(h, planes_d, true, logits, R);
        const auto c0 = run(h, q80_d, false, logits, R);
        cudaFree(planes_d);
        cudaFree(q80_d);
        check_top16_exact("top16 short chunk + -inf, planes", h, logits, R, cp);
        check_top16_exact("top16 short chunk + -inf, Q8_0 blocks", h, logits, R, c0);
    }
    {
        constexpr int V = 3 * 4096 + 10, R = 2;
        const RescoreHead h = make_rescore_head(V, R);
        auto logits = randn((size_t) R * V, 3.0f);
        for (int i = 0; i < V; ++i) {
            if (i % 3 == 0) logits[(size_t) i] = std::nanf("");
            if (i % 1229 != 11) logits[(size_t) V + i] = std::nanf("");
        }
        uint8_t* planes_d = dev(h.planes);
        uint8_t* q80_d = dev(packed_q8_0(h));
        const auto cp = run(h, planes_d, true, logits, R);
        const auto c0 = run(h, q80_d, false, logits, R);
        cudaFree(planes_d);
        cudaFree(q80_d);
        check_top16_exact("top16 NaN logits, 10 left in a row, planes", h, logits, R, cp);
        check_top16_exact("top16 NaN logits, 10 left in a row, Q8_0", h, logits, R, c0);
    }
}

}  // namespace inkling2_dflash2_parity_detail
