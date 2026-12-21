// src/models/mistral5/kernels/sdsa_parity.cpp - full-envelope parity and batched microbenches for Mistral 5 sparse MQA
// attention (chunked decode, whole-row prompt, fused Q8_1 merge, row_kv tables), decode indexer scores, and 3-pass
// radix top-k.
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace basalt::models::mistral5;

int g_fail = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    }
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("CUDA ERROR (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

std::vector<float> rnd(size_t n, float lo, float hi, unsigned seed) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = d(g);
    return v;
}

template <class T>
T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    ck(cudaMalloc(&p, std::max<size_t>(h.size() * sizeof(T), 16)), "cudaMalloc");
    if (!h.empty()) ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    return p;
}

template <class T>
T* zeros(size_t n) {
    T* p = nullptr;
    const size_t bytes = std::max<size_t>(n * sizeof(T), 16);
    ck(cudaMalloc(&p, bytes), "cudaMalloc zeros");
    ck(cudaMemset(p, 0, bytes), "cudaMemset");
    return p;
}

template <class T>
std::vector<T> host(const T* p, size_t n) {
    std::vector<T> h(n);
    if (n > 0) ck(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
    return h;
}

uint32_t host_order_key(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

float host_e4m3(uint8_t c) {
    const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    const double v = e == 0 ? m / 8.0 * std::ldexp(1.0, -6) : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
    return (float) (s ? -v : v);
}

float host_bf16(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f = 0.f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::vector<int32_t> cpu_topk_ref(const float* scores, int64_t n, int top_k) {
    std::vector<std::pair<uint32_t, int32_t>> items((size_t) n);
    for (int64_t i = 0; i < n; ++i) items[(size_t) i] = {host_order_key(scores[i]), (int32_t) i};
    auto cmp = [](const std::pair<uint32_t, int32_t>& a, const std::pair<uint32_t, int32_t>& b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    };
    std::nth_element(items.begin(), items.begin() + top_k, items.end(), cmp);
    std::vector<int32_t> out((size_t) top_k);
    for (int i = 0; i < top_k; ++i) out[(size_t) i] = items[(size_t) i].second;
    std::sort(out.begin(), out.end());
    return out;
}

void test_idx_scores_parity(cudaStream_t st) {
    constexpr int kH = 4, kTop = 2048;
    const int64_t n_keys = 4096;
    const int n_wide = 32;
    auto q_raw = rnd((size_t) n_wide * kH * kIdxDim, -2.f, 2.f, 101);
    auto kw_raw = rnd((size_t) n_keys * (kIdxDim + kH), -2.f, 2.f, 102);
    auto kn = rnd(kIdxDim, 0.5f, 1.5f, 103);
    auto kb = rnd(kIdxDim, -0.2f, 0.2f, 104);
    std::vector<int32_t> kpos((size_t) n_keys);
    std::iota(kpos.begin(), kpos.end(), 0);

    SdsaCache cache{};
    cache.fmt = KvFmt::Fp8;
    cache.idx = zeros<uint8_t>((size_t) n_keys * kIdxRowBytes);
    const int64_t strided_cs = 720;
    SdsaCache strided{};
    strided.fmt = KvFmt::Fp8;
    strided.cs = strided_cs;
    strided.idx = zeros<uint8_t>((size_t) n_keys * strided_cs);

    float* d_kw = dev(kw_raw);
    float* d_kn = dev(kn);
    float* d_kb = dev(kb);
    int32_t* d_kpos = dev(kpos);
    float* d_q = dev(q_raw);
    float* d_qf = zeros<float>((size_t) n_wide * kH * kIdxDim);
    float* d_qw = zeros<float>((size_t) n_wide * kH);
    idx_prepare(nullptr, d_kw, kIdxDim + kH, d_kn, d_kb, 1e-6f, d_kpos, (int) n_keys, 0, 0.04419417f, cache, nullptr,
                nullptr, st);
    idx_prepare(nullptr, d_kw, kIdxDim + kH, d_kn, d_kb, 1e-6f, d_kpos, (int) n_keys, 0, 0.04419417f, strided, nullptr,
                nullptr, st);

    std::vector<int32_t> qpos((size_t) n_wide);
    for (int r = 0; r < n_wide; ++r) qpos[(size_t) r] = r == 0 ? 3500 : (r == 2 ? 1500 : 2100 + r * 60);
    int32_t* d_qpos = dev(qpos);
    idx_prepare(d_q, d_kw, kIdxDim + kH, d_kn, d_kb, 1e-6f, d_qpos, n_wide, kH, 0.04419417f, cache, d_qf, d_qw, st);
    idx_prepare(d_q, d_kw, kIdxDim + kH, d_kn, d_kb, 1e-6f, d_qpos, n_wide, kH, 0.04419417f, strided, d_qf, d_qw, st);

    float* d_sc_wide = zeros<float>((size_t) n_wide * n_keys);
    float* d_sc_dec = zeros<float>((size_t) n_wide * n_keys);
    idx_scores(d_qf, d_qw, d_qpos, n_wide, kH, kTop, cache, n_keys, d_sc_wide, n_keys, st);
    ck(cudaStreamSynchronize(st), "idx_scores wide");
    const auto h_wide = host(d_sc_wide, (size_t) n_wide * n_keys);

    // Check decode rows = 1, 4, 5, 8, 16 on both packed and strided caches are bit-exact against wide.
    for (int sc_mode = 0; sc_mode < 2; ++sc_mode) {
        const SdsaCache& c_use = sc_mode == 0 ? cache : strided;
        for (int nr : {1, 4, 5, 8, 16}) {
            ck(cudaMemsetAsync(d_sc_dec, 0, (size_t) n_wide * n_keys * sizeof(float), st), "memset sc_dec");
            idx_scores(d_qf, d_qw, d_qpos, nr, kH, kTop, c_use, n_keys, d_sc_dec, n_keys, st);
            ck(cudaStreamSynchronize(st), "idx_scores dec");
            const auto h_dec = host(d_sc_dec, (size_t) nr * n_keys);
            bool bit_eq = true;
            for (int r = 0; r < nr; ++r) {
                if (qpos[(size_t) r] + 1 <= kTop) continue;
                for (int64_t k = 0; k <= qpos[(size_t) r]; ++k) {
                    if (h_dec[(size_t) r * n_keys + k] != h_wide[(size_t) r * n_keys + k]) bit_eq = false;
                }
            }
            char msg[128];
            std::snprintf(msg, sizeof(msg), "idx_scores decode (rows=%d, strided=%d) bit-exact vs wide", nr, sc_mode);
            expect(bit_eq, msg);
        }
    }

    // One FP32 query row holds up to four E4M3 fragments. Include an unscored row and odd key counts.
    float* fragments = zeros<float>(kH * kIdxDim);
    for (int nr = 1; nr <= 4; ++nr) {
        ck(cudaMemsetAsync(d_sc_dec, 0, (size_t) nr * n_keys * sizeof(float), st), "clear fragment scores");
        idx_prepare(d_q, d_kw, kIdxDim + kH, d_kn, d_kb, 1e-6f, d_qpos, nr, kH, 0.04419417f, strided, fragments, d_qw,
                    st, true);
        idx_scores(fragments, d_qw, d_qpos, nr, kH, kTop, strided, n_keys, d_sc_dec, n_keys, st, true);
        ck(cudaStreamSynchronize(st), "idx_scores fragments");
        const auto got = host(d_sc_dec, (size_t) nr * n_keys);
        expect(!std::memcmp(got.data(), h_wide.data(), got.size() * sizeof(float)), "index fragments match wide scores");
    }
    cudaFree(fragments);

    // Verify row 0 against FP64 CPU reference.
    const auto h_idx = host(cache.idx, (size_t) n_keys * kIdxRowBytes);
    const auto h_qf = host(d_qf, (size_t) kH * kIdxDim);
    const auto h_qw = host(d_qw, (size_t) kH);
    double max_abs = 0.0, max_rel = 0.0;
    for (int64_t k = 0; k <= qpos[0]; ++k) {
        const uint8_t* row = h_idx.data() + (size_t) k * kIdxRowBytes;
        float ks = 0.f;
        std::memcpy(&ks, row + kIdxDim, 4);
        double acc = 0.0;
        for (int h = 0; h < kH; ++h) {
            double dot = 0.0;
            for (int d = 0; d < kIdxDim; ++d) dot += (double) h_qf[(size_t) h * kIdxDim + d] * (double) host_e4m3(row[d]);
            acc += (double) h_qw[(size_t) h] * std::max(dot, 0.0);
        }
        const double ref = acc * (double) ks;
        const double err = std::fabs((double) h_wide[(size_t) k] - ref);
        max_abs = std::max(max_abs, err);
        max_rel = std::max(max_rel, err / (std::fabs(ref) + 1e-3));
    }
    std::printf("idx_scores fp64 parity: max_abs=%.3e max_rel=%.3e\n", max_abs, max_rel);
    expect(max_rel < 1e-4, "idx_scores vs fp64 reference");

    for (void* p : {(void*) cache.idx, (void*) strided.idx, (void*) d_kw, (void*) d_kn, (void*) d_kb, (void*) d_kpos,
                    (void*) d_q, (void*) d_qf, (void*) d_qw, (void*) d_qpos, (void*) d_sc_wide, (void*) d_sc_dec})
        cudaFree(p);
}

uint64_t fnv64(const float* v, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, v + i, 4);
        for (int b = 0; b < 4; ++b) h = (h ^ ((u >> (8 * b)) & 0xFFu)) * 1099511628211ull;
    }
    return h;
}

// Scores over deep caches (up to 500000 positions, packed and pooled-stride rows), 1 to 16 rows: every row's scores are
// hashed so two builds can be compared (the IDXHASH lines), the pooled layout must equal the packed one, a decode-sized
// call must equal the wide call's rows, and sampled keys are checked against an FP64 reference.
void test_idx_scores_depth(cudaStream_t st, bool bench) {
    constexpr int kH = 4, kMaxRows = 16;
    constexpr int64_t kMaxDepth = 500000, kPooled = 720;
    struct Case {
        int64_t depth;
        int top_k;
    };
    const Case cases[] = {{1024, 512}, {2300, 2048}, {150000, 2048}, {300000, 2048}, {500000, 2048}};
    std::mt19937 g(701);
    std::vector<uint8_t> packed((size_t) kMaxDepth * kIdxRowBytes), pooled((size_t) kMaxDepth * kPooled, 0);
    for (int64_t k = 0; k < kMaxDepth; ++k) {
        uint8_t* row = packed.data() + (size_t) k * kIdxRowBytes;
        for (int d = 0; d < kIdxDim; ++d) {
            uint8_t c = (uint8_t) g();
            if ((c & 0x7F) == 0x7F) c ^= 1;  // not the NaN codes
            row[d] = c;
        }
        const float s = std::ldexp(1.0f, (int) (g() % 8) - 4);
        std::memcpy(row + kIdxDim, &s, 4);
        std::memcpy(pooled.data() + (size_t) k * kPooled, row, kIdxRowBytes);
    }
    SdsaCache c_packed{}, c_pooled{};
    c_packed.fmt = c_pooled.fmt = KvFmt::Fp8;
    c_pooled.cs = kPooled;
    c_packed.idx = dev(packed);
    c_pooled.idx = dev(pooled);
    std::vector<float> qf_h((size_t) kMaxRows * kH * kIdxDim);
    for (float& x : qf_h) {
        uint8_t c = (uint8_t) g();
        if ((c & 0x7F) == 0x7F) c ^= 1;
        x = host_e4m3(c);
    }
    float* d_qf = dev(qf_h);
    float* d_qw = dev(rnd((size_t) kMaxRows * kH, 0.1f, 1.f, 702));
    const auto qw_h = host(d_qw, (size_t) kMaxRows * kH);
    float* d_sc = zeros<float>((size_t) kMaxRows * kMaxDepth);
    constexpr size_t kFlushBytes = size_t(256) << 20;
    void* d_flush = zeros<uint8_t>(kFlushBytes);
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    ck(cudaEventCreate(&ev0), "ev0");
    ck(cudaEventCreate(&ev1), "ev1");

    for (const Case& cs_case : cases) {
        const int64_t depth = cs_case.depth;
        std::vector<uint64_t> wide_row_hash;
        for (int rows : {16, 1, 2, 3, 4, 8}) {
            std::vector<int32_t> pos_h((size_t) rows);
            for (int r = 0; r < rows; ++r) pos_h[(size_t) r] = (int32_t) (depth - 1 - 37 * r);
            int32_t* d_pos = dev(pos_h);
            uint64_t total = 0;
            for (int mode = 0; mode < 2; ++mode) {
                const SdsaCache& c = mode == 0 ? c_packed : c_pooled;
                ck(cudaMemsetAsync(d_sc, 0, (size_t) rows * depth * sizeof(float), st), "memset scores");
                idx_scores(d_qf, d_qw, d_pos, rows, kH, cs_case.top_k, c, depth, d_sc, depth, st);
                ck(cudaStreamSynchronize(st), "idx_scores depth");
                const auto h = host(d_sc, (size_t) rows * depth);
                char msg[160];
                if (mode == 0) {
                    std::vector<uint64_t> row_hash;
                    for (int r = 0; r < rows; ++r) row_hash.push_back(fnv64(h.data() + (size_t) r * depth, (size_t) depth));
                    total = fnv64(h.data(), h.size());
                    if (rows == 16) wide_row_hash = row_hash;
                    bool same_as_wide = true;
                    for (int r = 0; r < rows; ++r) same_as_wide = same_as_wide && row_hash[(size_t) r] == wide_row_hash[(size_t) r];
                    std::snprintf(msg, sizeof(msg), "idx_scores depth=%lld rows=%d rows equal the 16-row call's", (long long) depth, rows);
                    expect(same_as_wide, msg);
                    if (rows == 16) {  // sampled keys of row 0 against FP64
                        double max_rel = 0.0;
                        const int64_t n0 = pos_h[0] + 1;
                        for (int64_t k = 0; k < n0; k += (k < 300 || k + 300 > n0) ? 1 : 4099) {
                            const uint8_t* row = packed.data() + (size_t) k * kIdxRowBytes;
                            float ks = 0.f;
                            std::memcpy(&ks, row + kIdxDim, 4);
                            double acc = 0.0, mag = 0.0;
                            for (int hh = 0; hh < kH; ++hh) {
                                double dot = 0.0, dmag = 0.0;
                                for (int d = 0; d < kIdxDim; ++d) {
                                    const double t = (double) qf_h[(size_t) hh * kIdxDim + d] * (double) host_e4m3(row[d]);
                                    dot += t;
                                    dmag += std::fabs(t);
                                }
                                acc += (double) qw_h[(size_t) hh] * std::max(dot, 0.0);
                                mag += (double) qw_h[(size_t) hh] * dmag;
                            }
                            const double ref = acc * (double) ks;
                            // the error is bounded by the rounding of a 128-term sum: relative to the terms' magnitude
                            max_rel = std::max(max_rel, std::fabs((double) h[(size_t) k] - ref) / (mag * (double) ks + 1e-30));
                        }
                        std::snprintf(msg, sizeof(msg), "idx_scores depth=%lld vs fp64 (max_rel=%.2e)", (long long) depth, max_rel);
                        expect(max_rel < 1e-5, msg);
                    }
                } else {
                    std::snprintf(msg, sizeof(msg), "idx_scores depth=%lld rows=%d pooled rows equal packed rows", (long long) depth, rows);
                    expect(fnv64(h.data(), h.size()) == total, msg);
                }
                if (bench && rows != 2 && rows != 3 && rows != 8 && depth >= 150000) {
                    // each call on a cold L2, as in decode where a layer's cache was last read a layer-set ago
                    const int iters = 30;
                    std::vector<float> t_us;
                    for (int i = 0; i < iters + 3; ++i) {
                        ck(cudaMemsetAsync(d_flush, i, kFlushBytes, st), "flush");
                        ck(cudaEventRecord(ev0, st), "ev0");
                        idx_scores(d_qf, d_qw, d_pos, rows, kH, cs_case.top_k, c, depth, d_sc, depth, st);
                        ck(cudaEventRecord(ev1, st), "ev1");
                        ck(cudaEventSynchronize(ev1), "sync");
                        float ms = 0.f;
                        ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
                        if (i >= 3) t_us.push_back(ms * 1000.f);
                    }
                    std::sort(t_us.begin(), t_us.end());
                    const double us = t_us[t_us.size() / 2];
                    const double bytes = (double) depth * kIdxRowBytes + (double) rows * depth * 4;
                    std::printf("BENCH idx_scores cold depth=%-6lld rows=%-2d %-6s %8.2f us median of %d  (%7.1f GB/s)\n", (long long) depth,
                                rows, mode == 0 ? "packed" : "pooled", us, iters, bytes / (us * 1e3));
                }
            }
            std::printf("IDXHASH depth=%lld top_k=%d rows=%d %016llx\n", (long long) depth, cs_case.top_k, rows,
                        (unsigned long long) total);
            cudaFree(d_pos);
        }
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    for (void* p : {(void*) c_packed.idx, (void*) c_pooled.idx, (void*) d_qf, (void*) d_qw, (void*) d_sc, d_flush}) cudaFree(p);
}

void test_idx_topk_parity(cudaStream_t st) {
    struct Case {
        const char* label;
        int rows;
        int top_k;
        int64_t max_keys;
        int64_t n_keys;
        int mode;   // 0=random, 1=all_zeros, 2=huge_boundary_tie, 3=neg_and_signed_zero
        int align_off;
        bool null_scratch;
    };
    const Case cases[] = {
        {"random_2049", 1, 2048, 4096, 2049, 0, 0, false},
        {"random_4096_r4", 4, 2048, 4096, 4096, 0, 0, false},
        {"random_unaligned1", 1, 2048, 4096, 4093, 0, 1, false},
        {"random_unaligned3", 1, 2048, 4096, 4091, 0, 3, false},
        {"random_65536_r4_2stage", 4, 2048, 65536, 65536, 0, 0, false},
        {"random_65536_null_scratch", 1, 2048, 65536, 65536, 0, 0, true},
        {"random_partial_last_chunk", 1, 2048, 65536, 33268, 0, 0, false},
        {"random_131072_r1_2stage", 1, 2048, 131072, 131072, 0, 0, false},
        {"random_32768_topk10000", 1, 10000, 32768, 32768, 0, 0, false},
        {"all_zeros_fallback_1stage", 1, 2048, 8192, 8192, 1, 0, false},
        {"all_zeros_fallback_2stage", 1, 2048, 65536, 65536, 1, 0, false},
        {"huge_boundary_tie_1stage", 1, 2048, 8192, 8192, 2, 0, false},
        {"huge_boundary_tie_2stage", 1, 2048, 65536, 65536, 2, 0, false},
        {"neg_and_signed_zero", 2, 2048, 8192, 6000, 3, 0, false},
        {"random_150000_r1", 1, 2048, 150000, 150000, 0, 0, false},
        {"random_300000_r4", 4, 2048, 300000, 300000, 0, 0, false},
        {"random_500000_r1", 1, 2048, 500000, 500000, 0, 0, false},
        {"random_500000_r4", 4, 2048, 500000, 500000, 0, 0, false},
        {"boundary_tie_500000_r1", 1, 2048, 500000, 500000, 2, 0, false},
        {"boundary_tie_300000_r4", 4, 2048, 300000, 300000, 2, 0, false},
        {"all_zeros_500000_r1", 1, 2048, 500000, 500000, 1, 0, false},
        {"signed_zero_500000_r1", 1, 2048, 500000, 499001, 3, 0, false},
        {"tail_one_key_65537_r1", 1, 2048, 65537, 65537, 0, 0, false},
        {"tail_one_key_ties_65537_r1", 1, 2048, 65537, 65537, 2, 0, false},
        {"tail_partial_82000_ties_r1", 1, 2048, 82000, 82000, 2, 0, false},
        {"random_200000_r2", 2, 2048, 200000, 200000, 0, 0, false},
        {"random_200000_topk3000_r1", 1, 3000, 200000, 200000, 0, 0, false},
    };
    for (const Case& c : cases) {
        const int64_t ld = c.max_keys + 4;
        std::vector<float> h_sc((size_t) c.rows * ld + 4, 0.f);
        std::mt19937 rng(200 + c.mode * 17 + (unsigned) c.n_keys + (unsigned) c.top_k);
        std::uniform_real_distribution<float> dist(-10.f, 10.f);
        std::vector<int32_t> pos((size_t) c.rows, (int32_t) (c.n_keys - 1));
        for (int r = 0; r < c.rows; ++r) {
            float* row = h_sc.data() + (size_t) r * ld + c.align_off;
            if (c.mode == 0) {
                for (int64_t i = 0; i < c.n_keys; ++i) row[i] = dist(rng);
            } else if (c.mode == 1) {
                std::fill(row, row + c.n_keys, 0.f);
            } else if (c.mode == 2) {
                for (int64_t i = 0; i < c.n_keys; ++i) row[i] = -1.f;
                for (int i = 0; i < 600; ++i) row[(i * 13) % c.n_keys] = 5.f;
                for (int i = 0; i < 4000; ++i) row[(i * 7 + 3) % c.n_keys] = std::max(row[(i * 7 + 3) % c.n_keys], 2.f);
            } else {
                for (int64_t i = 0; i < c.n_keys; ++i) {
                    const int m = (int) (rng() % 5);
                    row[i] = m == 0 ? -0.0f : m == 1 ? +0.0f : dist(rng);
                }
            }
        }
        float* d_sc = dev(h_sc);
        int32_t* d_pos = dev(pos);
        int32_t* d_sel = zeros<int32_t>((size_t) c.rows * c.top_k);
        const size_t scr_b = std::max<size_t>(idx_topk_scratch_bytes(c.rows, c.top_k, c.max_keys), 256);
        void* d_scr = c.null_scratch ? nullptr : zeros<uint8_t>(scr_b);

        idx_topk(d_sc + c.align_off, ld, d_pos, c.rows, c.top_k, c.max_keys, d_sel, d_scr, st);
        ck(cudaStreamSynchronize(st), "idx_topk");
        const auto got = host(d_sel, (size_t) c.rows * c.top_k);

        bool ok = true;
        for (int r = 0; r < c.rows; ++r) {
            const auto ref = cpu_topk_ref(h_sc.data() + (size_t) r * ld + c.align_off, c.n_keys, c.top_k);
            for (int i = 0; i < c.top_k; ++i) {
                if (got[(size_t) r * c.top_k + i] != ref[(size_t) i]) {
                    ok = false;
                    break;
                }
            }
        }
        char msg[128];
        std::snprintf(msg, sizeof(msg), "idx_topk exact match (%s)", c.label);
        expect(ok, msg);
        std::printf("TOPKHASH %-26s %016llx\n", c.label,
                    (unsigned long long) fnv64(reinterpret_cast<const float*>(got.data()), got.size()));

        cudaFree(d_sc);
        cudaFree(d_pos);
        cudaFree(d_sel);
        if (d_scr) cudaFree(d_scr);
    }
}

// Rows of different depths in one call (each row's chunks used differ), random and with only 40 distinct values (a tie
// at the boundary of the selection hundreds of keys deep), all against the CPU selection.
void test_idx_topk_mixed_depth(cudaStream_t st) {
    constexpr int kRows = 4, kTop = 2048;
    constexpr int64_t kMaxKeys = 500000;
    const int32_t pos_h[kRows] = {499999, 262143, 70000, 9000};
    for (int mode = 0; mode < 2; ++mode) {
        std::mt19937 rng(900 + mode);
        std::uniform_real_distribution<float> dist(-10.f, 10.f);
        std::vector<float> h_sc((size_t) kRows * kMaxKeys, 0.f);
        for (float& x : h_sc) x = mode == 0 ? dist(rng) : (float) (rng() % 40);
        float* d_sc = dev(h_sc);
        int32_t* d_pos = dev(std::vector<int32_t>(pos_h, pos_h + kRows));
        int32_t* d_sel = zeros<int32_t>((size_t) kRows * kTop);
        void* d_scr = zeros<uint8_t>(std::max<size_t>(idx_topk_scratch_bytes(kRows, kTop, kMaxKeys), 256));
        idx_topk(d_sc, kMaxKeys, d_pos, kRows, kTop, kMaxKeys, d_sel, d_scr, st);
        ck(cudaStreamSynchronize(st), "idx_topk mixed");
        const auto got = host(d_sel, (size_t) kRows * kTop);
        bool ok = true;
        for (int r = 0; r < kRows; ++r) {
            const auto ref = cpu_topk_ref(h_sc.data() + (size_t) r * kMaxKeys, (int64_t) pos_h[r] + 1, kTop);
            for (int i = 0; i < kTop; ++i) ok = ok && got[(size_t) r * kTop + i] == ref[(size_t) i];
        }
        char msg[128];
        std::snprintf(msg, sizeof(msg), "idx_topk exact match (mixed depths, %s)", mode == 0 ? "random" : "40 values");
        expect(ok, msg);
        std::printf("TOPKHASH mixed_depths_%-14s %016llx\n", mode == 0 ? "random" : "ties",
                    (unsigned long long) fnv64(reinterpret_cast<const float*>(got.data()), got.size()));
        for (void* q : {(void*) d_sc, (void*) d_pos, (void*) d_sel, d_scr}) cudaFree(q);
    }
}

// Compare the fused screen with the original pair of launches. A one-hot
// query per head also gives an independent exact CPU score for each key.
void test_idx_panel_select(cudaStream_t st, bool bench) {
    constexpr int rows = 32, heads = 4, k = 2048, ld = 1 << 20;
    int device = 0, sms = 0;
    ck(cudaGetDevice(&device), "device");
    ck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "SM count");
    if (sms / rows != 5) {
        std::printf("idx_panel_select: requires five chunks per row, skipping\n");
        return;
    }
    auto* keys = zeros<uint32_t>(size_t(ld) * kIdxRowBytes / 4);
    auto* queries = zeros<float>(rows * kIdxDim);
    auto* scores = zeros<float>(size_t(rows) * ld);
    auto* sel = zeros<int32_t>(rows * k);
    const size_t scratch_bytes = idx_topk_scratch_bytes(rows, k, ld);
    auto* scratch = zeros<uint8_t>(scratch_bytes);
    std::vector<float> q(rows * heads * kIdxDim);
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < heads; ++h) q[(r * heads + h) * kIdxDim + 32 * h] = 1.f;
    auto* d_q = dev(q);
    std::mt19937 rng(749);
    for (int live : {ld / 2 + 1, ld}) {
        const bool edge = live != ld;
        std::vector<uint8_t> raw(size_t(live) * kIdxRowBytes);
        std::vector<float> w(rows * heads);
        std::vector<int32_t> pos(rows);
        std::iota(pos.begin(), pos.end(), live - rows);
        for (int i = 0; i < live; ++i) {
            auto* p = raw.data() + size_t(i) * kIdxRowBytes;
            for (int h = 0; h < heads; ++h) p[h * 32] = uint8_t(32 + rng() % 64);
            const float scale = 1.f;
            std::memcpy(p + kIdxDim, &scale, sizeof(scale));
            if (edge) {
                p[0] = 0;
                p[32] = (i / 128) % 16 == 0 ? 0x38 : 0;   // concentrate winners in one stripe
            }
        }
        if (edge) {
            // Give the sample one high score per group, but fewer than k across the whole row.
            for (unsigned j = 0; j < 1024; ++j) {
                const unsigned tick = j * 64 + ((j * 2654435761u + 980026789u) >> 26);
                const auto band = (uint64_t(tick) * ((live - 31) / 8)) >> 16;
                raw[band * 8 * kIdxRowBytes] = 0x38;
            }
        }
        for (int r = 0; r < rows; ++r) {
            for (int h = 0; h < heads; ++h) {
                // Interleave short lists, overflowing stripes and exact ties in the same retry mask.
                w[r * heads + h] = edge ? float(r % 3 < 2 && r % 3 == h) : float(1 << ((h + r) % 4));
            }
        }
        SdsaCache cache{};
        cache.idx = dev(raw);
        auto* d_pos = dev(pos);
        auto* d_w = dev(w);
        idx_panels(cache, live, d_q, rows, keys, queries, st);
        auto dense = [&] {
            idx_panel_scores(queries, d_w, d_pos, rows, k, keys, live, scores, ld, st);
            idx_topk(scores, ld, d_pos, rows, k, live, sel, scratch, st);
        };
        auto screen = [&] {
            expect(idx_panel_select(queries, d_w, d_pos, keys, live, scores, ld, sel, scratch, st), "screen selected");
        };
        expect(!idx_panel_select(queries, d_w, d_pos, keys, ld / 2, scores, ld, sel, scratch, st), "short screen refused");
        expect(!idx_panel_select(queries, d_w, d_pos, keys, live, scores, ld, sel, nullptr, st), "missing scratch refused");
        dense();
        ck(cudaStreamSynchronize(st), "dense panel");
        const auto baseline = host(sel, rows * k);
        ck(cudaMemsetAsync(sel, 0xff, rows * k * sizeof(*sel), st), "clear panel selection");
        ck(cudaMemsetAsync(scores, 0xff, size_t(rows) * ld * sizeof(*scores), st), "clear panel scores");
        ck(cudaMemsetAsync(scratch, 0xff, scratch_bytes, st), "clear panel scratch");
        screen();
        ck(cudaStreamSynchronize(st), "screened panel");
        const auto got = host(sel, rows * k);
        expect(got == baseline, "screened panel matches all dense selections");
        // The retry mask follows five candidate lists and counts per query.
        const size_t mask_at = rows * 5 * (k * sizeof(uint64_t) + sizeof(int));
        const auto retry = host(reinterpret_cast<uint32_t*>(scratch + mask_at), 1)[0];
        if (edge) expect((retry & 7u) == 3u, "short and overflowing rows retry, tied row fits");
        else expect(retry != UINT32_MAX, "screening completes without a full fallback");
        for (int r : {0, 1, 2, 31}) {
            std::vector<float> ref(pos[r] + 1);
            for (int i = 0; i <= pos[r]; ++i) {
                double dot = 0;
                for (int h = 0; h < heads; ++h)
                    dot += double(w[r * heads + h]) * host_e4m3(raw[size_t(i) * kIdxRowBytes + 32 * h]);
                ref[i] = float(dot);
            }
            const auto ids = cpu_topk_ref(ref.data(), pos[r] + 1, k);
            expect(std::equal(ids.begin(), ids.end(), got.begin() + r * k), "screened panel matches CPU selection");
        }
        std::printf("TOPKHASH panel_%d %016llx\n", live,
                    (unsigned long long) fnv64(reinterpret_cast<const float*>(got.data()), got.size()));
        if (bench && !edge) {
            cudaEvent_t start, end;
            ck(cudaEventCreate(&start), "panel start");
            ck(cudaEventCreate(&end), "panel end");
            for (bool filtered : {false, true, true, false}) {
                ck(cudaEventRecord(start, st), "panel start");
                for (int i = 0; i < 100; ++i) filtered ? screen() : dense();
                ck(cudaEventRecord(end, st), "panel end");
                ck(cudaEventSynchronize(end), "panel sync");
                float ms = 0;
                ck(cudaEventElapsedTime(&ms, start, end), "panel elapsed");
                std::printf("BENCH idx_panel %-6s %.2f us/call (%.1f GB/s key input)\n", filtered ? "screen" : "dense",
                            ms * 10, double(live) * kIdxRowBytes / (ms * 1e4));
            }
            cudaEventDestroy(start);
            cudaEventDestroy(end);
        }
        if (!edge) {
            // Replay the first query by itself and as the last row of a panel ending at the same key.
            const int end = pos.front() + 1;
            idx_scores(d_q, d_w, d_pos, 1, heads, k, cache, end, scores, ld, st);
            idx_topk(scores, ld, d_pos, 1, k, end, sel, scratch, st);
            ck(cudaStreamSynchronize(st), "single query");
            const auto single = host(sel, k);
            expect(std::equal(single.begin(), single.end(), got.begin()), "panel matches a single query");
            std::iota(pos.begin(), pos.end(), end - rows);
            ck(cudaMemcpyAsync(d_pos, pos.data(), rows * sizeof(*d_pos), cudaMemcpyHostToDevice, st), "shift panel");
            ck(cudaMemcpyAsync(d_w + (rows - 1) * heads, d_w, heads * sizeof(*d_w), cudaMemcpyDeviceToDevice, st), "move weights");
            expect(idx_panel_select(queries, d_w, d_pos, keys, end, scores, ld, sel, scratch, st), "shifted panel selected");
            ck(cudaStreamSynchronize(st), "shifted panel");
            expect(host(sel + (rows - 1) * k, k) == single, "selection independent of panel position");
        }
        cudaFree(d_pos);
        cudaFree(d_w);
        cudaFree(cache.idx);
    }
    for (void* p : {(void*) keys, (void*) queries, (void*) scores, (void*) sel, (void*) scratch, (void*) d_q}) cudaFree(p);
}

// The select over deep score rows (the chunk and merge launches together), scores as a score call leaves them.
void bench_idx_topk_depth(cudaStream_t st) {
    constexpr int kTop = 2048, kMaxRows = 4;
    constexpr int64_t kMaxDepth = 500000;
    float* d_sc = dev(rnd((size_t) kMaxRows * kMaxDepth, -10.f, 10.f, 801));
    int32_t* d_sel = zeros<int32_t>((size_t) kMaxRows * kTop);
    void* d_scr = zeros<uint8_t>(std::max<size_t>(idx_topk_scratch_bytes(kMaxRows, kTop, kMaxDepth), 256));
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    ck(cudaEventCreate(&ev0), "ev0");
    ck(cudaEventCreate(&ev1), "ev1");
    for (int64_t depth : {150000, 300000, 500000}) {
        for (int rows : {1, 4}) {
            std::vector<int32_t> pos_h((size_t) rows, (int32_t) (depth - 1));
            int32_t* d_pos = dev(pos_h);
            std::vector<float> t_us;
            for (int i = 0; i < 33; ++i) {
                ck(cudaEventRecord(ev0, st), "ev0");
                idx_topk(d_sc, kMaxDepth, d_pos, rows, kTop, depth, d_sel, d_scr, st);
                ck(cudaEventRecord(ev1, st), "ev1");
                ck(cudaEventSynchronize(ev1), "sync");
                float ms = 0.f;
                ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
                if (i >= 3) t_us.push_back(ms * 1000.f);
            }
            std::sort(t_us.begin(), t_us.end());
            std::printf("BENCH idx_topk depth=%-6lld rows=%d  %8.2f us median of 30\n", (long long) depth, rows,
                        t_us[t_us.size() / 2]);
            cudaFree(d_pos);
        }
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    for (void* p : {(void*) d_sc, (void*) d_sel, d_scr}) cudaFree(p);
}

void test_attend_and_q8_parity(cudaStream_t st) {
    constexpr int kHeads = 16, kTop = 2048;
    const int64_t n_keys = 4096;
    const float scale = 1.0f / std::sqrt((float) kSdsaHeadDim);
    const int64_t ld_q = (int64_t) kHeads * kSdsaHeadDim + 2 * kSdsaHeadDim;

    auto k_in = rnd((size_t) n_keys * kSdsaHeadDim, -3.f, 3.f, 301);
    auto v_in = rnd((size_t) n_keys * kSdsaHeadDim, -3.f, 3.f, 302);
    auto k_in2 = rnd((size_t) n_keys * kSdsaHeadDim, -2.f, 2.f, 305);
    auto v_in2 = rnd((size_t) n_keys * kSdsaHeadDim, -2.f, 2.f, 306);
    auto q_in = rnd((size_t) 16 * ld_q, -1.5f, 1.5f, 303);
    std::vector<int32_t> all_pos((size_t) n_keys);
    std::iota(all_pos.begin(), all_pos.end(), 0);

    std::vector<int32_t> sel_h((size_t) 16 * kTop);
    for (int r = 0; r < 16; ++r) {
        for (int i = 0; i < kTop; ++i) sel_h[(size_t) r * kTop + i] = (int32_t) ((i * 2 + r) % n_keys);
    }
    const std::vector<int32_t> qpos_h = {0, 31, 128, 2500, 127, 2047, 3999, 512, 3500, 64, 2048, 4095, 15, 1999, 3000, 2049};

    float* d_k = dev(k_in);
    float* d_v = dev(v_in);
    float* d_k2 = dev(k_in2);
    float* d_v2 = dev(v_in2);
    float* d_q = dev(q_in);
    int32_t* d_all_pos = dev(all_pos);
    int32_t* d_qpos = dev(qpos_h);
    int32_t* d_sel = dev(sel_h);
    void* d_scr = zeros<uint8_t>(attn_scratch_bytes(16, kHeads, kTop, n_keys));
    float* d_out = zeros<float>((size_t) 16 * kHeads * kSdsaHeadDim);
    float* d_out_rows = zeros<float>((size_t) 16 * kHeads * kSdsaHeadDim);
    float* d_out1 = zeros<float>((size_t) kHeads * kSdsaHeadDim);
    const size_t q8_bytes = basalt::kernels::native_q8_1_bytes(kHeads * kSdsaHeadDim, 16);
    void* d_q8_fused = zeros<uint8_t>(q8_bytes);
    void* d_q8_ref = zeros<uint8_t>(q8_bytes);

    for (KvFmt fmt : {KvFmt::Fp8, KvFmt::Int8, KvFmt::Bf16}) {
        SdsaCache cache{};
        cache.fmt = fmt;
        cache.kv = zeros<uint8_t>((size_t) n_keys * kv_row_bytes(fmt));
        kv_store(d_k, d_v, kSdsaHeadDim, d_all_pos, (int) n_keys, cache, st);

        for (int rows : {1, 4, 16}) {
            ck(cudaMemsetAsync(d_out, 0, (size_t) rows * kHeads * kSdsaHeadDim * sizeof(float), st), "zero out");
            ck(cudaMemsetAsync(d_q8_fused, 0, basalt::kernels::native_q8_1_bytes(kHeads * kSdsaHeadDim, rows), st), "zero q8f");
            ck(cudaMemsetAsync(d_q8_ref, 0, basalt::kernels::native_q8_1_bytes(kHeads * kSdsaHeadDim, rows), st), "zero q8r");
            sdsa_attend(d_q, ld_q, d_qpos, d_sel, rows, kHeads, kTop, scale, cache, n_keys, d_scr, d_out, st);
            sdsa_attend_q8_1(d_q, ld_q, d_qpos, d_sel, rows, kHeads, kTop, scale, cache, n_keys, d_scr, d_q8_fused, st);
            basalt::kernels::native_quantize_q8_1(d_out, d_q8_ref, kHeads * kSdsaHeadDim, rows, st);
            ck(cudaStreamSynchronize(st), "attend q8 parity");

            const size_t nb = basalt::kernels::native_q8_1_bytes(kHeads * kSdsaHeadDim, rows);
            const auto bf = host(static_cast<const uint8_t*>(d_q8_fused), nb);
            const auto br = host(static_cast<const uint8_t*>(d_q8_ref), nb);
            char msg[128];
            std::snprintf(msg, sizeof(msg), "sdsa_attend_q8_1 bit-exact vs sdsa_attend+quant (fmt=%d, rows=%d)", (int) fmt, rows);
            expect(bf == br, msg);
        }

        // Row-independence: row 3 (sparse 2048 keys) alone vs inside 16-row call
        sdsa_attend(d_q + 3 * ld_q, ld_q, d_qpos + 3, d_sel + 3 * kTop, 1, kHeads, kTop, scale, cache, n_keys, d_scr, d_out1, st);
        ck(cudaStreamSynchronize(st), "row independence");
        const auto h16 = host(d_out, (size_t) 16 * kHeads * kSdsaHeadDim);
        const auto h1 = host(d_out1, (size_t) kHeads * kSdsaHeadDim);
        bool row_indep = true;
        for (size_t i = 0; i < h1.size(); ++i)
            if (h1[i] != h16[(size_t) 3 * kHeads * kSdsaHeadDim + i]) row_indep = false;
        expect(row_indep, "sdsa_attend row-independent (rows=1 bit-exact vs rows=16)");

        if (fmt == KvFmt::Int8) {
            // Cross the score buffer boundary with a short tail. Each block must read its own query and choices.
            constexpr int limit = 1024, rows = limit + 1, width = kHeads * kSdsaHeadDim;
            const int pass = sdsa_pass_rows(limit, st);
            expect(pass > 0 && pass <= limit, "sdsa_pass_rows: within the score buffer");
            std::vector<int32_t> sel((size_t) rows * kTop);
            for (int r = 0; r < rows; ++r)
                for (int j = 0; j < kTop; ++j) sel[(size_t) r * kTop + j] = 2 * j + ((r + j) & 1);
            auto* ids = dev(sel);
            auto* pos = dev(std::vector<int32_t>(rows, (int32_t) n_keys - 1));
            auto* query = dev(rnd((size_t) rows * ld_q, -1.5f, 1.5f, 311));
            auto* dst = zeros<float>((size_t) rows * width);
            const auto run = [&](int count) {
                ck(cudaMemsetAsync(dst, 0, (size_t) rows * width * sizeof(float), st), "clear prompt rows");
                for (int r = 0; r < rows; r += count)
                    sdsa_attend_rows(query + r * ld_q, ld_q, pos + r, ids + r * kTop, std::min(count, rows - r), kHeads,
                                     kTop, scale, cache, dst + r * width, st);
                ck(cudaStreamSynchronize(st), "split prompt rows");
                return host(dst, (size_t) rows * width);
            };
            const auto ref = run(limit);
            if (pass > 0) {
                const auto got = run(pass);
                expect(std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)) == 0, "prompt row passes: same bits");
            }
            cudaFree(ids), cudaFree(pos), cudaFree(query), cudaFree(dst);
        }

        // Whole-row prompt kernel sdsa_attend_rows vs chunked sdsa_attend (exact when nk <= 64, BF16 p-scale tolerance
        // across multi-chunk nk > 64) and FP64 reference.
        ck(cudaMemsetAsync(d_out_rows, 0, (size_t) 16 * kHeads * kSdsaHeadDim * sizeof(float), st), "zero out_rows");
        sdsa_attend_rows(d_q, ld_q, d_qpos, d_sel, 16, kHeads, kTop, scale, cache, d_out_rows, st);
        ck(cudaStreamSynchronize(st), "attend_rows parity");
        const auto hrows = host(d_out_rows, (size_t) 16 * kHeads * kSdsaHeadDim);
        bool single_chunk_exact = true;
        double multi_chunk_diff = 0.0;
        for (int r = 0; r < 16; ++r) {
            const int nk_r = std::min(qpos_h[(size_t) r] + 1, kTop);
            for (int i = 0; i < kHeads * kSdsaHeadDim; ++i) {
                const size_t idx_i = (size_t) r * kHeads * kSdsaHeadDim + i;
                if (nk_r <= 64) {
                    if (hrows[idx_i] != h16[idx_i]) single_chunk_exact = false;
                } else {
                    multi_chunk_diff = std::max(multi_chunk_diff, std::fabs((double) hrows[idx_i] - (double) h16[idx_i]));
                }
            }
        }
        char rmsg[128];
        std::snprintf(rmsg, sizeof(rmsg), "sdsa_attend_rows single-chunk exact & multi-chunk close (fmt=%d)", (int) fmt);
        expect(single_chunk_exact && multi_chunk_diff < 5e-3, rmsg);

        // Multi-slot row_kv pointer table with distinct pooled-stride caches (cs != 0) on sdsa_attend_q8_1.
        {
            const int64_t cs = (int64_t) kv_row_bytes(fmt) + 192;
            SdsaCache c_a{}, c_b{};
            c_a.fmt = fmt; c_a.cs = cs; c_a.kv = zeros<uint8_t>((size_t) n_keys * cs);
            c_b.fmt = fmt; c_b.cs = cs; c_b.kv = zeros<uint8_t>((size_t) n_keys * cs);
            kv_store(d_k, d_v, kSdsaHeadDim, d_all_pos, (int) n_keys, c_a, st);
            kv_store(d_k2, d_v2, kSdsaHeadDim, d_all_pos, (int) n_keys, c_b, st);

            const uint8_t* h_tab[4] = {c_a.kv, c_b.kv, c_a.kv, c_b.kv};
            const uint8_t** d_tab = nullptr;
            ck(cudaMalloc((void**) &d_tab, sizeof(h_tab)), "malloc tab");
            ck(cudaMemcpyAsync(d_tab, h_tab, sizeof(h_tab), cudaMemcpyHostToDevice, st), "cpy tab");
            SdsaCache none = c_a;
            none.kv = nullptr;
            const size_t nb4 = basalt::kernels::native_q8_1_bytes(kHeads * kSdsaHeadDim, 4);
            const size_t row_q8_b = basalt::kernels::native_q8_1_bytes(kHeads * kSdsaHeadDim, 1);
            ck(cudaMemsetAsync(d_q8_fused, 0, nb4, st), "zero q8 tab");
            sdsa_attend_q8_1(d_q, ld_q, d_qpos, d_sel, 4, kHeads, kTop, scale, none, n_keys, d_scr, d_q8_fused, st, d_tab);

            for (int r = 0; r < 4; ++r) {
                const SdsaCache& cr = (r & 1) ? c_b : c_a;
                sdsa_attend(d_q + (size_t) r * ld_q, ld_q, d_qpos + r, d_sel + (size_t) r * kTop, 1, kHeads, kTop, scale, cr,
                            n_keys, d_scr, d_out1, st);
                basalt::kernels::native_quantize_q8_1(d_out1, static_cast<uint8_t*>(d_q8_ref) + (size_t) r * row_q8_b,
                                                      kHeads * kSdsaHeadDim, 1, st);
            }
            ck(cudaStreamSynchronize(st), "row_kv q8 parity");
            const auto b_tab = host(static_cast<const uint8_t*>(d_q8_fused), nb4);
            const auto b_ref = host(static_cast<const uint8_t*>(d_q8_ref), nb4);
            std::snprintf(rmsg, sizeof(rmsg), "sdsa_attend_q8_1 row_kv multi-cache strided bit-exact (fmt=%d)", (int) fmt);
            expect(b_tab == b_ref, rmsg);

            // Also test 4-byte-only stride fallback (not 16-byte aligned).
            const int64_t cs4 = (int64_t) kv_row_bytes(fmt) + 4;
            SdsaCache c_u4{};
            c_u4.fmt = fmt; c_u4.cs = cs4; c_u4.kv = zeros<uint8_t>((size_t) n_keys * cs4);
            kv_store(d_k, d_v, kSdsaHeadDim, d_all_pos, (int) n_keys, c_u4, st);
            sdsa_attend(d_q + 3 * ld_q, ld_q, d_qpos + 3, d_sel + 3 * kTop, 1, kHeads, kTop, scale, c_u4, n_keys, d_scr,
                        d_out1, st);
            ck(cudaStreamSynchronize(st), "unaligned cs4 parity");
            std::snprintf(rmsg, sizeof(rmsg), "sdsa_attend 4B-strided fallback bit-exact (fmt=%d)", (int) fmt);
            expect(host(d_out1, (size_t) kHeads * kSdsaHeadDim) == h1, rmsg);

            cudaFree(d_tab);
            cudaFree(c_a.kv);
            cudaFree(c_b.kv);
            cudaFree(c_u4.kv);
        }

        // FP64 CPU reference on row 3 (sparse top_k=2048) against stored cache rows.
        const auto h_kv = host(cache.kv, (size_t) n_keys * kv_row_bytes(fmt));
        const size_t rb = kv_row_bytes(fmt);
        auto decode_vec = [&](int64_t key, int part, double out_v[kSdsaHeadDim]) {
            const uint8_t* row = h_kv.data() + (size_t) key * rb;
            if (fmt == KvFmt::Bf16) {
                const uint16_t* bp = reinterpret_cast<const uint16_t*>(row) + part * kSdsaHeadDim;
                for (int d = 0; d < kSdsaHeadDim; ++d) out_v[d] = (double) host_bf16(bp[d]);
            } else {
                const float* sc = reinterpret_cast<const float*>(row + 2 * kSdsaHeadDim);
                for (int d = 0; d < kSdsaHeadDim; ++d) {
                    const uint8_t c = row[part * kSdsaHeadDim + d];
                    const double raw = fmt == KvFmt::Fp8 ? (double) host_e4m3(c) : (double) (int8_t) c;
                    out_v[d] = raw * (double) sc[part * 2 + (d >= 128 ? 1 : 0)];
                }
            }
        };
        double max_abs = 0.0, max_rel = 0.0, max_abs_rows = 0.0;
        for (int h = 0; h < kHeads; ++h) {
            std::vector<double> scores((size_t) kTop);
            double mx = -1e300;
            for (int ki = 0; ki < kTop; ++ki) {
                double kv_k[kSdsaHeadDim];
                decode_vec(sel_h[(size_t) 3 * kTop + ki], 0, kv_k);
                double dot = 0.0;
                for (int d = 0; d < kSdsaHeadDim; ++d)
                    dot += (double) q_in[(size_t) 3 * ld_q + h * kSdsaHeadDim + d] * kv_k[d];
                scores[(size_t) ki] = dot * (double) scale;
                mx = std::max(mx, scores[(size_t) ki]);
            }
            double sum = 0.0;
            double acc[kSdsaHeadDim] = {};
            for (int ki = 0; ki < kTop; ++ki) {
                const double w = std::exp(scores[(size_t) ki] - mx);
                sum += w;
                double kv_v[kSdsaHeadDim];
                decode_vec(sel_h[(size_t) 3 * kTop + ki], 1, kv_v);
                for (int d = 0; d < kSdsaHeadDim; ++d) acc[d] += w * kv_v[d];
            }
            double norm_max = 0.0;
            for (int d = 0; d < kSdsaHeadDim; ++d) norm_max = std::max(norm_max, std::fabs(acc[d] / sum));
            for (int d = 0; d < kSdsaHeadDim; ++d) {
                const double ref = acc[d] / sum;
                const double got = (double) h1[(size_t) h * kSdsaHeadDim + d];
                const double got_r = (double) hrows[((size_t) 3 * kHeads + h) * kSdsaHeadDim + d];
                const double err = std::fabs(got - ref);
                max_abs = std::max(max_abs, err);
                max_rel = std::max(max_rel, err / (norm_max + 1e-2));
                max_abs_rows = std::max(max_abs_rows, std::fabs(got_r - ref));
            }
        }
        std::printf("sdsa_attend fp64 parity (fmt=%d, nk=2048): max_abs=%.3e max_rel=%.3e rows_max_abs=%.3e\n", (int) fmt,
                    max_abs, max_rel, max_abs_rows);
        expect(max_abs < 5e-3 && max_rel < 1e-2 && max_abs_rows < 5e-3, "sdsa_attend vs fp64 reference");
        cudaFree(cache.kv);
    }

    for (void* p : {(void*) d_k, (void*) d_v, (void*) d_k2, (void*) d_v2, (void*) d_q, (void*) d_all_pos, (void*) d_qpos,
                    (void*) d_sel, d_scr, (void*) d_out, (void*) d_out_rows, (void*) d_out1, d_q8_fused, d_q8_ref})
        cudaFree(p);
}

void run_microbenches(cudaStream_t st) {
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    ck(cudaEventCreate(&ev0), "ev0");
    ck(cudaEventCreate(&ev1), "ev1");

    auto bench = [&](const char* name, int iters, double bytes, auto fn) {
        for (int i = 0; i < 10; ++i) fn();
        ck(cudaStreamSynchronize(st), "warm");
        ck(cudaEventRecord(ev0, st), "ev0");
        for (int i = 0; i < iters; ++i) fn();
        ck(cudaEventRecord(ev1, st), "ev1");
        ck(cudaEventSynchronize(ev1), "sync");
        float ms = 0.f;
        ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
        const double us = (double) ms * 1000.0 / iters;
        const double gbps = bytes / (us * 1e3);
        std::printf("BENCH %-44s %7.2f us/call  (%7.1f GB/s)\n", name, us, gbps);
    };

    constexpr int kHeads = 16, kTop = 2048, kIdxH = 4;
    const int64_t n_keys = 65536;
    const float scale = 1.0f / std::sqrt((float) kSdsaHeadDim);
    const int64_t ld_q = (int64_t) kHeads * kSdsaHeadDim + 2 * kSdsaHeadDim;

    SdsaCache cache{};
    cache.fmt = KvFmt::Fp8;
    cache.kv = zeros<uint8_t>((size_t) n_keys * kv_row_bytes(KvFmt::Fp8));
    cache.idx = zeros<uint8_t>((size_t) n_keys * kIdxRowBytes);
    float* d_q = dev(rnd((size_t) 128 * ld_q, -1.f, 1.f, 401));
    float* d_qf = dev(rnd((size_t) 16 * kIdxH * kIdxDim, -1.f, 1.f, 402));
    float* d_qw = dev(rnd((size_t) 16 * kIdxH, 0.1f, 1.f, 403));
    float* d_sc = dev(rnd((size_t) 4 * n_keys, -10.f, 10.f, 404));
    std::vector<int32_t> pos_h(128, (int32_t) (n_keys - 1));
    int32_t* d_pos = dev(pos_h);
    std::vector<int32_t> sel_h((size_t) 128 * kTop);
    for (int r = 0; r < 128; ++r)
        for (int i = 0; i < kTop; ++i) sel_h[(size_t) r * kTop + i] = (int32_t) ((i * 29 + r * 7) % n_keys);
    int32_t* d_sel = dev(sel_h);
    void* d_top_scr = zeros<uint8_t>(std::max<size_t>(idx_topk_scratch_bytes(4, kTop, n_keys), 256));
    void* d_att_scr = zeros<uint8_t>(attn_scratch_bytes(128, kHeads, kTop, n_keys));
    float* d_out = zeros<float>((size_t) 128 * kHeads * kSdsaHeadDim);
    void* d_q8 = zeros<uint8_t>(basalt::kernels::native_q8_1_bytes(kHeads * kSdsaHeadDim, 16));

    bench("idx_scores rows=4 keys=8192", 100, 8192.0 * kIdxRowBytes + 4.0 * 8192 * 4,
          [&] { idx_scores(d_qf, d_qw, d_pos, 4, kIdxH, kTop, cache, 8192, d_sc, n_keys, st); });
    bench("idx_scores rows=4 keys=65536", 100, 65536.0 * kIdxRowBytes + 4.0 * 65536 * 4,
          [&] { idx_scores(d_qf, d_qw, d_pos, 4, kIdxH, kTop, cache, 65536, d_sc, n_keys, st); });
    std::vector<int32_t> pos8k(4, 8191);
    int32_t* d_pos8k = dev(pos8k);
    bench("idx_topk rows=4 keys=8192", 100, 4.0 * 8192 * 4 * 2,
          [&] { idx_topk(d_sc, n_keys, d_pos8k, 4, kTop, 8192, d_sel, d_top_scr, st); });
    bench("idx_topk rows=4 keys=65536", 100, 4.0 * 65536 * 4 * 2,
          [&] { idx_topk(d_sc, n_keys, d_pos, 4, kTop, 65536, d_sel, d_top_scr, st); });
    bench("sdsa_attend_q8_1 rows=1 nk=2048 fp8", 100, 2048.0 * kv_row_bytes(KvFmt::Fp8),
          [&] { sdsa_attend_q8_1(d_q, ld_q, d_pos, d_sel, 1, kHeads, kTop, scale, cache, n_keys, d_att_scr, d_q8, st); });
    bench("sdsa_attend_q8_1 rows=4 nk=2048 fp8", 100, 4.0 * 2048.0 * kv_row_bytes(KvFmt::Fp8),
          [&] { sdsa_attend_q8_1(d_q, ld_q, d_pos, d_sel, 4, kHeads, kTop, scale, cache, n_keys, d_att_scr, d_q8, st); });
    bench("sdsa_attend rows=128 nk=2048 fp8", 50, 128.0 * 2048.0 * kv_row_bytes(KvFmt::Fp8),
          [&] { sdsa_attend(d_q, ld_q, d_pos, d_sel, 128, kHeads, kTop, scale, cache, n_keys, d_att_scr, d_out, st); });
    bench("sdsa_attend_rows rows=128 nk=2048 fp8", 50, 128.0 * 2048.0 * kv_row_bytes(KvFmt::Fp8),
          [&] { sdsa_attend_rows(d_q, ld_q, d_pos, d_sel, 128, kHeads, kTop, scale, cache, d_out, st); });

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    for (void* p : {(void*) cache.kv, (void*) cache.idx, (void*) d_q, (void*) d_qf, (void*) d_qw, (void*) d_sc,
                    (void*) d_pos, (void*) d_pos8k, (void*) d_sel, d_top_scr, d_att_scr, (void*) d_out, d_q8})
        cudaFree(p);
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "cudaStreamCreate");
    test_idx_scores_parity(st);
    test_idx_scores_depth(st, do_bench);
    test_idx_topk_parity(st);
    test_idx_topk_mixed_depth(st);
    test_idx_panel_select(st, do_bench);
    test_attend_and_q8_parity(st);
    if (do_bench) {
        run_microbenches(st);
        bench_idx_topk_depth(st);
    }
    ck(cudaStreamDestroy(st), "cudaStreamDestroy");

    if (g_fail > 0) {
        std::printf("mistral5_sdsa_parity: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("mistral5_sdsa_parity: all passed\n");
    return 0;
}
