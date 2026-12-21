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

void expect(bool ok, const char* what) { if (!ok) { std::printf("FAIL: %s\n", what); ++g_fail; } }
void ck(cudaError_t e, const char* what) { if (e != cudaSuccess) { std::printf("CUDA ERROR (%s): %s\n", what, cudaGetErrorString(e)); std::exit(1); } }
std::vector<float> rnd(size_t n, float lo, float hi, unsigned seed) {
    std::mt19937 g(seed); std::uniform_real_distribution<float> d(lo, hi); std::vector<float> v(n);
    for (float& x : v) x = d(g);
    return v;
}
template <class T> T* dev(const std::vector<T>& h) {
    T* p = nullptr; ck(cudaMalloc(&p, std::max<size_t>(h.size() * sizeof(T), 16)), "cudaMalloc");
    if (!h.empty()) ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    return p;
}
template <class T> T* zeros(size_t n) {
    T* p = nullptr; const size_t bytes = std::max<size_t>(n * sizeof(T), 16);
    ck(cudaMalloc(&p, bytes), "cudaMalloc zeros"); ck(cudaMemset(p, 0, bytes), "cudaMemset"); return p;
}
template <class T> std::vector<T> host(const T* p, size_t n) {
    std::vector<T> h(n); if (n > 0) ck(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
    return h;
}
uint32_t host_order_key(float f) { uint32_t u = 0; std::memcpy(&u, &f, 4); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
float host_e4m3(uint8_t c) {
    const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    const double v = e == 0 ? m / 8.0 * std::ldexp(1.0, -6) : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
    return (float) (s ? -v : v);
}
float host_bf16(uint16_t b) { const uint32_t u = (uint32_t) b << 16; float f = 0.f; std::memcpy(&f, &u, 4); return f; }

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

void test_idx_scores_wide(cudaStream_t st, bool bench) {
    constexpr int kH = 4, kTop = 2048, kMaxRows = 1024;
    constexpr int64_t kMaxDepth = 131072, kPooled = 720;
    struct Case { int rows; int64_t depth, ld; };
    const Case cases[] = {{33, 5000, 5000}, {100, 30001, 30001}, {128, 131072, 131072}, {1024, 16384, 16384},
                          {512, 2500, 2501}, {200, 40000, 40000}, {1024, 65536, 65537}, {40, 2100, 2100}};
    std::mt19937 g(811);
    std::vector<uint8_t> packed((size_t) kMaxDepth * kIdxRowBytes), pooled((size_t) kMaxDepth * kPooled, 0);
    for (int64_t k = 0; k < kMaxDepth; ++k) {
        uint8_t* row = packed.data() + (size_t) k * kIdxRowBytes;
        for (int d = 0; d < kIdxDim; ++d) { uint8_t c = (uint8_t) g(); row[d] = (c & 0x7F) == 0x7F ? c ^ 1 : c; }
        const float s = std::ldexp(1.0f, (int) (g() % 8) - 4);
        std::memcpy(row + kIdxDim, &s, 4);
        std::memcpy(pooled.data() + (size_t) k * kPooled, row, kIdxRowBytes);
    }
    SdsaCache cp{}, cl{}; cp.fmt = cl.fmt = KvFmt::Fp8; cl.cs = kPooled; cp.idx = dev(packed); cl.idx = dev(pooled);
    std::vector<float> qf_h((size_t) kMaxRows * kH * kIdxDim);
    for (float& x : qf_h) { uint8_t c = (uint8_t) g(); x = host_e4m3((c & 0x7F) == 0x7F ? c ^ 1 : c); }
    float *d_qf = dev(qf_h), *d_qw = dev(rnd((size_t) kMaxRows * kH, 0.1f, 1.f, 812));
    const auto qw_h = host(d_qw, (size_t) kMaxRows * kH);
    float* d_sc = zeros<float>((size_t) kMaxRows * 65537);
    cudaEvent_t ev0 = nullptr, ev1 = nullptr; ck(cudaEventCreate(&ev0), "ev0"); ck(cudaEventCreate(&ev1), "ev1");
    for (const Case& cs : cases) {
        std::vector<int32_t> pos_h((size_t) cs.rows); double pairs = 0.0;
        for (int r = 0; r < cs.rows; ++r) {
            pos_h[(size_t) r] = (int32_t) (cs.depth - cs.rows + r);
            if ((int64_t) pos_h[(size_t) r] + 1 > kTop) pairs += (double) pos_h[(size_t) r] + 1;
        }
        int32_t* d_pos = dev(pos_h); uint64_t total = 0;
        // modes: whole, pooled cache, split in two, split in calls of <= 32 MiB of scores (cached stores: the same bits as
        // the whole call's evict-first stores when it is larger)
        for (int mode = 0; mode < 4; ++mode) {
            const SdsaCache& c = mode == 1 ? cl : cp;
            ck(cudaMemsetAsync(d_sc, 0, (size_t) cs.rows * cs.ld * sizeof(float), st), "memset scores");
            const int sp = mode < 2 ? cs.rows : mode == 2 ? cs.rows / 2 + 5 : (int) std::max<int64_t>(1, (32ll << 20) / (cs.ld * 4));
            for (int r0 = 0; r0 < cs.rows; r0 += sp)
                idx_scores(d_qf + (size_t) r0 * kH * kIdxDim, d_qw + (size_t) r0 * kH, d_pos + r0, std::min(sp, cs.rows - r0),
                           kH, kTop, c, cs.depth, d_sc + (size_t) r0 * cs.ld, cs.ld, st);
            ck(cudaStreamSynchronize(st), "idx_scores wide");
            const auto h = host(d_sc, (size_t) cs.rows * cs.ld); char msg[180];
            if (mode == 0) {
                total = fnv64(h.data(), h.size()); double max_rel = 0.0; bool bounds_ok = true;
                for (int r : {0, cs.rows / 3, cs.rows / 2, cs.rows - 1}) {
                    const int64_t n = (int64_t) pos_h[(size_t) r] + 1; if (n <= kTop) continue;
                    for (int64_t k = 0; k < n; k += (k < 200 || k + 200 > n) ? 1 : 1009) {
                        const uint8_t* row = packed.data() + (size_t) k * kIdxRowBytes;
                        float ks = 0.f; std::memcpy(&ks, row + kIdxDim, 4); double acc = 0.0, mag = 0.0;
                        for (int hh = 0; hh < kH; ++hh) {
                            double dot = 0.0, dmag = 0.0;
                            for (int d = 0; d < kIdxDim; ++d) {
                                const double t = (double) qf_h[((size_t) r * kH + hh) * kIdxDim + d] * (double) host_e4m3(row[d]);
                                dot += t; dmag += std::fabs(t);
                            }
                            acc += (double) qw_h[(size_t) r * kH + hh] * std::max(dot, 0.0);
                            mag += (double) qw_h[(size_t) r * kH + hh] * dmag;
                        }
                        max_rel = std::max(max_rel, std::fabs((double) h[(size_t) r * cs.ld + k] - acc * ks) / (mag * ks + 1e-30));
                    }
                    for (int64_t k = n; k < cs.ld; ++k) if (h[(size_t) r * cs.ld + k] != 0.0f) bounds_ok = false;
                }
                for (int r = 0; r < cs.rows; ++r)
                    if ((int64_t) pos_h[(size_t) r] + 1 <= kTop)
                        for (int64_t k = 0; k < cs.ld; ++k) if (h[(size_t) r * cs.ld + k] != 0.0f) bounds_ok = false;
                std::snprintf(msg, sizeof(msg), "idx_scores wide r=%d d=%lld ld=%lld (max_rel=%.2e)", cs.rows, (long long) cs.depth, (long long) cs.ld, max_rel);
                expect(max_rel < 1e-5 && bounds_ok, msg);
            } else {
                std::snprintf(msg, sizeof(msg), "idx_scores wide r=%d d=%lld %s match", cs.rows, (long long) cs.depth, mode == 1 ? "pooled" : mode == 2 ? "split2" : "split <= 32 MiB");
                expect(fnv64(h.data(), h.size()) == total, msg);
            }
        }
        if (bench && ((cs.rows == 128 && cs.depth == 131072) || (cs.rows == 1024 && cs.depth == 65536))) {
            std::vector<float> tus;
            for (int i = 0; i < 23; ++i) {
                ck(cudaEventRecord(ev0, st), "ev0"); idx_scores(d_qf, d_qw, d_pos, cs.rows, kH, kTop, cp, cs.depth, d_sc, cs.ld, st);
                ck(cudaEventRecord(ev1, st), "ev1"); ck(cudaEventSynchronize(ev1), "sync");
                float ms = 0.f; ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
                if (i >= 3) tus.push_back(ms * 1000.f);
            }
            std::sort(tus.begin(), tus.end()); const double us = tus[tus.size() / 2];
            std::printf("BENCH idx_scores wide r=%-4d k=%-6lld %8.1f us (%5.1f TFLOPS)\n", cs.rows, (long long) cs.depth, us, pairs * kH * kIdxDim * 2.0 / (us * 1e6));
        }
        cudaFree(d_pos);
    }
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    for (void* p : {(void*) cp.idx, (void*) cl.idx, (void*) d_qf, (void*) d_qw, (void*) d_sc}) cudaFree(p);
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
        {"random_2049", 1, 2048, 4096, 2049, 0, 0, false}, {"random_4096_r4", 4, 2048, 4096, 4096, 0, 0, false},
        {"random_unaligned1", 1, 2048, 4096, 4093, 0, 1, false}, {"random_unaligned3", 1, 2048, 4096, 4091, 0, 3, false},
        {"random_65536_r4_2stage", 4, 2048, 65536, 65536, 0, 0, false}, {"random_65536_null_scratch", 1, 2048, 65536, 65536, 0, 0, true},
        {"random_partial_last_chunk", 1, 2048, 65536, 33268, 0, 0, false}, {"random_131072_r1_2stage", 1, 2048, 131072, 131072, 0, 0, false},
        {"random_32768_topk10000", 1, 10000, 32768, 32768, 0, 0, false}, {"all_zeros_fallback_1stage", 1, 2048, 8192, 8192, 1, 0, false},
        {"all_zeros_fallback_2stage", 1, 2048, 65536, 65536, 1, 0, false}, {"huge_boundary_tie_1stage", 1, 2048, 8192, 8192, 2, 0, false},
        {"huge_boundary_tie_2stage", 1, 2048, 65536, 65536, 2, 0, false}, {"neg_and_signed_zero", 2, 2048, 8192, 6000, 3, 0, false},
        {"random_150000_r1", 1, 2048, 150000, 150000, 0, 0, false}, {"random_300000_r4", 4, 2048, 300000, 300000, 0, 0, false},
        {"random_500000_r1", 1, 2048, 500000, 500000, 0, 0, false}, {"random_500000_r4", 4, 2048, 500000, 500000, 0, 0, false},
        {"boundary_tie_500000_r1", 1, 2048, 500000, 500000, 2, 0, false}, {"boundary_tie_300000_r4", 4, 2048, 300000, 300000, 2, 0, false},
        {"all_zeros_500000_r1", 1, 2048, 500000, 500000, 1, 0, false}, {"signed_zero_500000_r1", 1, 2048, 500000, 499001, 3, 0, false},
        {"tail_one_key_65537_r1", 1, 2048, 65537, 65537, 0, 0, false}, {"tail_one_key_ties_65537_r1", 1, 2048, 65537, 65537, 2, 0, false},
        {"tail_partial_82000_ties_r1", 1, 2048, 82000, 82000, 2, 0, false}, {"random_200000_r2", 2, 2048, 200000, 200000, 0, 0, false},
        {"random_200000_topk3000_r1", 1, 3000, 200000, 200000, 0, 0, false},
        {"two_random_r128_20000", 128, 2048, 20000, 20000, 0, 0, false}, {"two_random_r128_70000", 128, 2048, 70000, 70000, 0, 0, false},
        {"two_unaligned3_r128_30000", 128, 2048, 30000, 29997, 0, 3, false}, {"two_boundary_tie_r128_70000", 128, 2048, 70000, 70000, 2, 0, false},
        {"two_bin_5800_ties_r128", 128, 2048, 70000, 70000, 4, 0, false}, {"two_bin_6250_ties_fallback", 128, 2048, 70000, 70000, 5, 0, false},
        {"two_bin_5000_distinct_r128", 128, 2048, 70000, 70000, 6, 0, false}, {"two_bin_7000_distinct_fallbk", 128, 2048, 70000, 70000, 7, 0, false},
        {"two_bin_5000_above300_r128", 128, 2048, 70000, 70000, 8, 0, false}, {"two_all_zeros_r128", 128, 2048, 70000, 70000, 1, 0, false},
        {"two_neg_signed_zero_r128", 128, 2048, 30000, 30000, 3, 0, false}, {"two_topk3000_r128", 128, 3000, 70000, 70000, 0, 0, false},
        {"two_topk5000_fallback_r128", 128, 5000, 70000, 70000, 0, 0, false}, {"two_n_8500_r128", 128, 2048, 9000, 8500, 0, 0, false},
        {"two_whole_tiles_r128", 128, 2048, 12288, 12288, 9, 0, false}, {"two_tiles_and_four_r128", 128, 2048, 12292, 8196, 9, 0, false},
        {"two_exponential_r128_70000", 128, 2048, 70000, 70000, 9, 0, false}, {"two_exponential_unaligned3", 128, 2048, 30000, 29997, 9, 3, false},
        {"two_exponential_topk3000_r128", 128, 3000, 70000, 70000, 9, 0, false}, {"two_exponential_r128_150000", 128, 2048, 150000, 150000, 9, 0, false},
        {"chunk_random_r32_150000", 32, 2048, 150000, 150000, 0, 0, false}, {"chunk_exponential_r32_150000", 32, 2048, 150000, 150000, 9, 0, false},
        {"chunk_boundary_tie_r32_150000", 32, 2048, 150000, 150000, 2, 0, false}, {"chunk_all_zeros_r32_150000", 32, 2048, 150000, 150000, 1, 0, false},
        {"chunk_bin_5800_ties_r32", 32, 2048, 150000, 150000, 4, 0, false}, {"chunk_bin_6250_ties_r32", 32, 2048, 150000, 150000, 5, 0, false},
        {"chunk_exponential_partial_r32", 32, 2048, 150000, 90001, 9, 0, false}, {"chunk_exponential_unaligned3", 32, 2048, 150000, 149997, 9, 3, false},
        {"chunk_exponential_topk3000_r32", 32, 3000, 150000, 150000, 9, 0, false}, {"chunk_exponential_r16_400000", 16, 2048, 400000, 400000, 9, 0, false},
        {"chunk_boundary_tie_r16_400000", 16, 2048, 400000, 400000, 2, 0, false},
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
            } else if (c.mode == 2 || c.mode == 4 || c.mode == 5) {
                const int members = c.mode == 2 ? 4000 : (c.mode == 4 ? 5800 : 6300);
                for (int64_t i = 0; i < c.n_keys; ++i) row[i] = -1.f;
                for (int i = 0; i < 600; ++i) row[(i * 13) % c.n_keys] = 5.f;
                for (int i = 0; i < members; ++i) row[(i * 7 + 3) % c.n_keys] = std::max(row[(i * 7 + 3) % c.n_keys], 2.f);
            } else if (c.mode >= 6 && c.mode <= 8) {
                const int every = c.mode == 7 ? 10 : 14;
                for (int64_t i = 0; i < c.n_keys; ++i)
                    row[i] = rng() % every == 0 ? 2.0f + 0.4f * (float) (rng() & 0xFFFF) / 65536.f : -1.f;
                if (c.mode == 8) for (int i = 0; i < 300; ++i) row[rng() % c.n_keys] = 8.0f + (float) (rng() & 0xFFFF) / 65536.f;
            } else if (c.mode == 9) {
                std::exponential_distribution<float> expo(1.0f);
                for (int64_t i = 0; i < c.n_keys; ++i) row[i] = expo(rng);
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
            for (int i = 0; i < c.top_k; ++i) if (got[(size_t) r * c.top_k + i] != ref[(size_t) i]) { ok = false; break; }
        }
        char msg[128]; std::snprintf(msg, sizeof(msg), "idx_topk exact match (%s)", c.label); expect(ok, msg);
        std::printf("TOPKHASH %-26s %016llx\n", c.label, (unsigned long long) fnv64(reinterpret_cast<const float*>(got.data()), got.size()));
        cudaFree(d_sc); cudaFree(d_pos); cudaFree(d_sel); if (d_scr) cudaFree(d_scr);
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

// The select over deep score rows (the chunk and merge launches together), scores as a score call leaves them.
void bench_idx_topk_depth(cudaStream_t st) {
    constexpr int kTop = 2048, kMaxRows = 4; constexpr int64_t kMaxDepth = 500000;
    float* d_sc = dev(rnd((size_t) kMaxRows * kMaxDepth, -10.f, 10.f, 801));
    int32_t* d_sel = zeros<int32_t>((size_t) kMaxRows * kTop);
    void* d_scr = zeros<uint8_t>(std::max<size_t>(idx_topk_scratch_bytes(kMaxRows, kTop, kMaxDepth), 256));
    cudaEvent_t ev0 = nullptr, ev1 = nullptr; ck(cudaEventCreate(&ev0), "ev0"); ck(cudaEventCreate(&ev1), "ev1");
    for (int64_t depth : {150000, 300000, 500000}) for (int rows : {1, 4}) {
        int32_t* d_pos = dev(std::vector<int32_t>((size_t) rows, (int32_t) (depth - 1)));
        std::vector<float> t_us;
        for (int i = 0; i < 33; ++i) {
            ck(cudaEventRecord(ev0, st), "ev0"); idx_topk(d_sc, kMaxDepth, d_pos, rows, kTop, depth, d_sel, d_scr, st);
            ck(cudaEventRecord(ev1, st), "ev1"); ck(cudaEventSynchronize(ev1), "sync");
            float ms = 0.f; ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
            if (i >= 3) t_us.push_back(ms * 1000.f);
        }
        std::sort(t_us.begin(), t_us.end());
        std::printf("BENCH idx_topk depth=%-6lld rows=%d  %8.2f us median of 30\n", (long long) depth, rows, t_us[t_us.size() / 2]);
        cudaFree(d_pos);
    }
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    for (void* p : {(void*) d_sc, (void*) d_sel, d_scr}) cudaFree(p);
}

// Give the prefix exactly its strided rows. Separate mapped allocations catch reads across a page.
struct SplitCache {
    SdsaCache c{};
    std::vector<uint8_t*> pages;
    SplitCache(KvFmt fmt, int prefix, int64_t keys) {
        const size_t rb = kv_row_bytes(fmt);
        c.fmt = fmt;
        c.cs = (int64_t) rb + 192;
        c.resident = prefix;
        c.kv = zeros<uint8_t>((size_t) prefix * c.cs);
        std::vector<uint8_t*> table;
        for (int64_t i = prefix; i < keys; i += kKvPage) {
            uint8_t *page = nullptr, *mapped = nullptr;
            ck(cudaHostAlloc((void**) &page, kKvPage * rb, cudaHostAllocMapped), "mapped KV");
            ck(cudaHostGetDevicePointer((void**) &mapped, page, 0), "mapped KV pointer");
            std::memset(page, 0, kKvPage * rb);
            pages.push_back(page);
            table.push_back(mapped);
        }
        c.pages = dev(table);
    }
    ~SplitCache() {
        cudaFree(c.kv);
        cudaFree(c.pages);
        cudaFree(c.staged);
        for (auto* p : pages) cudaFreeHost(p);
    }
};

void test_attend_and_q8_parity(cudaStream_t st) {
    constexpr int kHeads = 16, kTop = 2048;
    const int64_t n_keys = 4096;
    const float scale = 1.0f / std::sqrt((float) kSdsaHeadDim);
    const int64_t ld_q = (int64_t) kHeads * kSdsaHeadDim + 2 * kSdsaHeadDim;

    std::vector<float> k_in = rnd((size_t) n_keys * kSdsaHeadDim, -3.f, 3.f, 301), v_in = rnd((size_t) n_keys * kSdsaHeadDim, -3.f, 3.f, 302);
    auto k_in2 = rnd((size_t) n_keys * kSdsaHeadDim, -2.f, 2.f, 305), v_in2 = rnd((size_t) n_keys * kSdsaHeadDim, -2.f, 2.f, 306);
    auto q_in = rnd((size_t) 16 * ld_q, -1.5f, 1.5f, 303);
    std::vector<int32_t> all_pos((size_t) n_keys), sel_h((size_t) 16 * kTop); std::iota(all_pos.begin(), all_pos.end(), 0);
    for (int r = 0; r < 16; ++r) for (int i = 0; i < kTop; ++i) sel_h[(size_t) r * kTop + i] = (int32_t) ((i * 2 + r) % n_keys);
    const std::vector<int32_t> qpos_h = {0, 31, 128, 2500, 127, 2047, 3999, 512, 3500, 129, 2048, 4095, 2175, 2176, 3000, 2049};
    float *d_k = dev(k_in), *d_v = dev(v_in), *d_k2 = dev(k_in2), *d_v2 = dev(v_in2), *d_q = dev(q_in);
    int32_t *d_all_pos = dev(all_pos), *d_qpos = dev(qpos_h), *d_sel = dev(sel_h);
    void* d_scr = zeros<uint8_t>(attn_scratch_bytes(16, kHeads, kTop, n_keys));
    float *d_out = zeros<float>((size_t) 16 * kHeads * kSdsaHeadDim), *d_out_rows = zeros<float>((size_t) 16 * kHeads * kSdsaHeadDim);
    float* d_out1 = zeros<float>((size_t) kHeads * kSdsaHeadDim);
    const size_t q8_bytes = basalt::kernels::native_q8_1_bytes(kHeads * kSdsaHeadDim, 16);
    void *d_q8_fused = zeros<uint8_t>(q8_bytes), *d_q8_ref = zeros<uint8_t>(q8_bytes);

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

        // Whole-row prompt kernel sdsa_attend_rows vs chunked sdsa_attend (exact when nk <= 64) and FP64 reference
        // on all multi-chunk rows (nk > 64) — strictly tighter than comparing TC against BF16 sdsa_attend.
        ck(cudaMemsetAsync(d_out_rows, 0, (size_t) 16 * kHeads * kSdsaHeadDim * sizeof(float), st), "zero out_rows");
        sdsa_attend_rows(d_q, ld_q, d_qpos, d_sel, 16, kHeads, kTop, scale, cache, d_out_rows, st);
        ck(cudaStreamSynchronize(st), "attend_rows parity");
        const auto hrows = host(d_out_rows, (size_t) 16 * kHeads * kSdsaHeadDim);
        bool single_chunk_exact = true;
        for (int r = 0; r < 16; ++r) {
            if (std::min(qpos_h[(size_t) r] + 1, kTop) > 64) continue;
            for (int i = 0; i < kHeads * kSdsaHeadDim; ++i)
                if (hrows[(size_t) r * kHeads * kSdsaHeadDim + i] != h16[(size_t) r * kHeads * kSdsaHeadDim + i])
                    single_chunk_exact = false;
        }
        char rmsg[160];
        std::snprintf(rmsg, sizeof(rmsg), "sdsa_attend_rows single-chunk exact (fmt=%d)", (int) fmt);
        expect(single_chunk_exact, rmsg);

        // Multi-slot row_kv pointer table with distinct pooled-stride caches (cs != 0) on sdsa_attend_q8_1.
        {
            const int64_t cs = (int64_t) kv_row_bytes(fmt) + 192;
            SdsaCache c_a{}, c_b{};
            c_a.fmt = fmt; c_a.cs = cs; c_a.kv = zeros<uint8_t>((size_t) n_keys * cs);
            c_b.fmt = fmt; c_b.cs = cs; c_b.kv = zeros<uint8_t>((size_t) n_keys * cs);
            kv_store(d_k, d_v, kSdsaHeadDim, d_all_pos, (int) n_keys, c_a, st);
            kv_store(d_k2, d_v2, kSdsaHeadDim, d_all_pos, (int) n_keys, c_b, st);

            const KvRows h_tab[4] = {c_a.rows(), c_b.rows(), c_a.rows(), c_b.rows()};
            KvRows* d_tab = nullptr;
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

            SplitCache a(fmt, 128, n_keys), b(fmt, 128, n_keys);
            kv_store(d_k, d_v, kSdsaHeadDim, d_all_pos, (int) n_keys, a.c, st);
            kv_store(d_k2, d_v2, kSdsaHeadDim, d_all_pos, (int) n_keys, b.c, st);
            const KvRows split_tab[] = {a.c.rows(), b.c.rows(), a.c.rows(), b.c.rows()};
            ck(cudaMemcpyAsync(d_tab, split_tab, sizeof(split_tab), cudaMemcpyHostToDevice, st), "split row table");
            ck(cudaMemsetAsync(d_q8_fused, 0, nb4, st), "clear split output");
            sdsa_attend_q8_1(d_q, ld_q, d_qpos, d_sel, 4, kHeads, kTop, scale, a.c, n_keys, d_scr, d_q8_fused, st, d_tab);
            ck(cudaStreamSynchronize(st), "split table");
            expect(host(static_cast<const uint8_t*>(d_q8_fused), nb4) == b_ref, "mapped multi-slot q8 bits");

            const size_t bytes = kv_row_bytes(fmt);
            const auto packed = host(cache.kv, (size_t) n_keys * bytes);
            const auto prefix = host(a.c.kv, (size_t) a.c.resident * a.c.cs);
            bool same = true;
            for (int i = 0; i < n_keys; ++i) {
                const int j = i - a.c.resident;
                const auto* p = j < 0 ? prefix.data() + i * a.c.cs : a.pages[j / kKvPage] + (j % kKvPage) * bytes;
                if (std::memcmp(p, packed.data() + i * bytes, bytes)) same = false;
            }
            expect(same, "strided prefix and mapped K/V bytes");
            for (bool stage : {false, true}) {
                if (stage) a.c.staged = dev(std::vector<uint8_t>(packed.begin() + a.c.resident * bytes, packed.end()));
                sdsa_attend(d_q, ld_q, d_qpos, d_sel, 16, kHeads, kTop, scale, a.c, n_keys, d_scr, d_out, st);
                sdsa_attend_rows(d_q, ld_q, d_qpos, d_sel, 16, kHeads, kTop, scale, a.c, d_out_rows, st);
                ck(cudaStreamSynchronize(st), "split attention");
                const auto out = host(d_out, h16.size()), prompt = host(d_out_rows, hrows.size());
                expect(std::memcmp(out.data(), h16.data(), h16.size() * sizeof(float)) == 0 &&
                       std::memcmp(prompt.data(), hrows.data(), hrows.size() * sizeof(float)) == 0,
                       stage ? "staged attention bits" : "mapped attention bits");
            }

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
        // Check ALL multi-chunk rows (nk > 64) against FP64 for sdsa_attend_rows (strictly < 5e-3)
        // and row 3 (nk = 2048) against FP64 for both sdsa_attend and sdsa_attend_rows.
        double max_abs = 0.0, max_rel = 0.0, max_abs_rows = 0.0, max_abs_mc = 0.0, mc_bf16_diff = 0.0;
        for (int r = 0; r < 16; ++r) {
            const int nk_r = std::min(qpos_h[(size_t) r] + 1, kTop);
            if (nk_r <= 64) continue;
            for (int h = 0; h < kHeads; ++h) {
                std::vector<double> scores((size_t) nk_r);
                double mx = -1e300, sum = 0.0, acc[kSdsaHeadDim] = {};
                for (int ki = 0; ki < nk_r; ++ki) {
                    const int64_t key = qpos_h[(size_t) r] + 1 > kTop ? sel_h[(size_t) r * kTop + ki] : ki;
                    double kv_k[kSdsaHeadDim]; decode_vec(key, 0, kv_k);
                    double dot = 0.0;
                    for (int d = 0; d < kSdsaHeadDim; ++d) dot += (double) q_in[(size_t) r * ld_q + h * kSdsaHeadDim + d] * kv_k[d];
                    scores[(size_t) ki] = dot * (double) scale; mx = std::max(mx, scores[(size_t) ki]);
                }
                for (int ki = 0; ki < nk_r; ++ki) {
                    const int64_t key = qpos_h[(size_t) r] + 1 > kTop ? sel_h[(size_t) r * kTop + ki] : ki;
                    const double w = std::exp(scores[(size_t) ki] - mx); sum += w;
                    double kv_v[kSdsaHeadDim]; decode_vec(key, 1, kv_v);
                    for (int d = 0; d < kSdsaHeadDim; ++d) acc[d] += w * kv_v[d];
                }
                double norm_max = 0.0;
                for (int d = 0; d < kSdsaHeadDim; ++d) norm_max = std::max(norm_max, std::fabs(acc[d] / sum));
                for (int d = 0; d < kSdsaHeadDim; ++d) {
                    const double ref = acc[d] / sum; const size_t ii = ((size_t) r * kHeads + h) * kSdsaHeadDim + d;
                    const double er = std::fabs((double) hrows[ii] - ref);
                    max_abs_mc = std::max(max_abs_mc, er);
                    mc_bf16_diff = std::max(mc_bf16_diff, std::fabs((double) hrows[ii] - (double) h16[ii]));
                    if (r == 3) {
                        const double err = std::fabs((double) h1[(size_t) h * kSdsaHeadDim + d] - ref);
                        max_abs = std::max(max_abs, err); max_rel = std::max(max_rel, err / (norm_max + 1e-2));
                        max_abs_rows = std::max(max_abs_rows, er);
                    }
                }
            }
        }
        std::printf("sdsa_attend fp64 parity (fmt=%d, nk=2048): max_abs=%.3e max_rel=%.3e rows_max_abs=%.3e mc_rows_max_abs=%.3e mc_bf16_diff=%.3e\n",
                    (int) fmt, max_abs, max_rel, max_abs_rows, max_abs_mc, mc_bf16_diff);
        expect(max_abs < 5e-3 && max_rel < 1e-2 && max_abs_rows < 5e-3 && (fmt == KvFmt::Bf16 ? mc_bf16_diff : max_abs_mc) < 5e-3, "sdsa_attend vs fp64 reference");
        cudaFree(cache.kv);
    }

    for (void* p : {(void*) d_k, (void*) d_v, (void*) d_k2, (void*) d_v2, (void*) d_q, (void*) d_all_pos, (void*) d_qpos,
                    (void*) d_sel, d_scr, (void*) d_out, (void*) d_out_rows, (void*) d_out1, d_q8_fused, d_q8_ref})
        cudaFree(p);
}

// TP=2 8-head specialization parity: sdsa_attend and sdsa_attend_rows at heads=8 vs FP64 CPU ref
// and bit-exact vs heads=16 padded with 8 zero heads (across Fp8, Int8, Bf16).
void test_attend_h8_parity(cudaStream_t st) {
    constexpr int kH8 = 8, kH16 = 16, kTop = 2048, kRows = 4;
    const int64_t n_keys = 3072;
    const float scale = 1.0f / std::sqrt((float) kSdsaHeadDim);
    const auto k_in = rnd((size_t) n_keys * kSdsaHeadDim, -1.f, 1.f, 901);
    const auto v_in = rnd((size_t) n_keys * kSdsaHeadDim, -1.f, 1.f, 902);
    const auto q8_raw = rnd((size_t) kRows * kH8 * kSdsaHeadDim, -1.f, 1.f, 903);
    std::vector<float> q16_in((size_t) kRows * kH16 * kSdsaHeadDim, 0.f);
    for (int r = 0; r < kRows; ++r)
        std::memcpy(&q16_in[(size_t) r * kH16 * kSdsaHeadDim], &q8_raw[(size_t) r * kH8 * kSdsaHeadDim],
                    (size_t) kH8 * kSdsaHeadDim * sizeof(float));
    std::vector<int32_t> all_pos((size_t) n_keys), qpos = {127, 511, 2047, 3071};
    std::iota(all_pos.begin(), all_pos.end(), 0);
    std::vector<int32_t> sel_h((size_t) kRows * kTop);
    for (int r = 0; r < kRows; ++r)
        for (int i = 0; i < kTop; ++i) sel_h[(size_t) r * kTop + i] = (int32_t) ((i * 3 + r * 5) % (qpos[r] + 1));
    float *dk = dev(k_in), *dv = dev(v_in), *dq8 = dev(q8_raw), *dq16 = dev(q16_in);
    int32_t *d_all = dev(all_pos), *d_qpos = dev(qpos), *d_sel = dev(sel_h);
    float *o8 = zeros<float>((size_t) kRows * kH8 * kSdsaHeadDim), *o16 = zeros<float>((size_t) kRows * kH16 * kSdsaHeadDim);
    float *or8 = zeros<float>((size_t) kRows * kH8 * kSdsaHeadDim), *or16 = zeros<float>((size_t) kRows * kH16 * kSdsaHeadDim);
    void* scr = zeros<uint8_t>(std::max(attn_scratch_bytes(kRows, kH8, kTop, n_keys), attn_scratch_bytes(kRows, kH16, kTop, n_keys)));
    for (KvFmt fmt : {KvFmt::Fp8, KvFmt::Int8, KvFmt::Bf16}) {
        SdsaCache c{}; c.fmt = fmt; c.kv = zeros<uint8_t>((size_t) n_keys * kv_row_bytes(fmt));
        kv_store(dk, dv, kSdsaHeadDim, d_all, (int) n_keys, c, st);
        sdsa_attend(dq8, kH8 * kSdsaHeadDim, d_qpos, d_sel, kRows, kH8, kTop, scale, c, n_keys, scr, o8, st);
        sdsa_attend(dq16, kH16 * kSdsaHeadDim, d_qpos, d_sel, kRows, kH16, kTop, scale, c, n_keys, scr, o16, st);
        sdsa_attend_rows(dq8, kH8 * kSdsaHeadDim, d_qpos, d_sel, kRows, kH8, kTop, scale, c, or8, st);
        sdsa_attend_rows(dq16, kH16 * kSdsaHeadDim, d_qpos, d_sel, kRows, kH16, kTop, scale, c, or16, st);
        ck(cudaStreamSynchronize(st), "h8 attend");
        const auto h8 = host(o8, (size_t) kRows * kH8 * kSdsaHeadDim), h16 = host(o16, (size_t) kRows * kH16 * kSdsaHeadDim);
        const auto hr8 = host(or8, (size_t) kRows * kH8 * kSdsaHeadDim), hr16 = host(or16, (size_t) kRows * kH16 * kSdsaHeadDim);
        bool exact_a = true, exact_r = true;
        for (int r = 0; r < kRows; ++r)
            for (int i = 0; i < kH8 * kSdsaHeadDim; ++i) {
                if (std::memcmp(&h8[(size_t) r * kH8 * kSdsaHeadDim + i], &h16[(size_t) r * kH16 * kSdsaHeadDim + i], 4) != 0) exact_a = false;
                if (std::memcmp(&hr8[(size_t) r * kH8 * kSdsaHeadDim + i], &hr16[(size_t) r * kH16 * kSdsaHeadDim + i], 4) != 0) exact_r = false;
            }
        const auto hkv = host(c.kv, (size_t) n_keys * kv_row_bytes(fmt));
        const size_t rb = kv_row_bytes(fmt);
        auto dec = [&](int64_t key, int part, double out_v[kSdsaHeadDim]) {
            const uint8_t* row = hkv.data() + (size_t) key * rb;
            if (fmt == KvFmt::Bf16) {
                const uint16_t* bp = reinterpret_cast<const uint16_t*>(row) + part * kSdsaHeadDim;
                for (int d = 0; d < kSdsaHeadDim; ++d) out_v[d] = (double) host_bf16(bp[d]);
            } else {
                const float* sc = reinterpret_cast<const float*>(row + 2 * kSdsaHeadDim);
                for (int d = 0; d < kSdsaHeadDim; ++d) {
                    const uint8_t cd = row[part * kSdsaHeadDim + d];
                    out_v[d] = (fmt == KvFmt::Fp8 ? (double) host_e4m3(cd) : (double) (int8_t) cd) * (double) sc[part * 2 + (d >= 128)];
                }
            }
        };
        double max_abs = 0.0, max_abs_r = 0.0;
        for (int h = 0; h < kH8; ++h) {
            std::vector<double> scores((size_t) kTop);
            double mx = -1e300, sum = 0.0, acc[kSdsaHeadDim] = {};
            for (int ki = 0; ki < kTop; ++ki) {
                double kk[kSdsaHeadDim]; dec(sel_h[(size_t) 3 * kTop + ki], 0, kk);
                double dot = 0.0;
                for (int d = 0; d < kSdsaHeadDim; ++d) dot += (double) q8_raw[((size_t) 3 * kH8 + h) * kSdsaHeadDim + d] * kk[d];
                scores[(size_t) ki] = dot * scale; mx = std::max(mx, scores[(size_t) ki]);
            }
            for (int ki = 0; ki < kTop; ++ki) {
                const double w = std::exp(scores[(size_t) ki] - mx); sum += w;
                double vv[kSdsaHeadDim]; dec(sel_h[(size_t) 3 * kTop + ki], 1, vv);
                for (int d = 0; d < kSdsaHeadDim; ++d) acc[d] += w * vv[d];
            }
            for (int d = 0; d < kSdsaHeadDim; ++d) {
                const double ref = acc[d] / sum;
                max_abs = std::max(max_abs, std::fabs((double) h8[((size_t) 3 * kH8 + h) * kSdsaHeadDim + d] - ref));
                max_abs_r = std::max(max_abs_r, std::fabs((double) hr8[((size_t) 3 * kH8 + h) * kSdsaHeadDim + d] - ref));
            }
        }
        char msg[160];
        std::snprintf(msg, sizeof(msg), "sdsa_attend h8 vs h16-pad bit-exact & fp64 (fmt=%d max=%.2e rows=%.2e)", (int) fmt, max_abs, max_abs_r);
        expect(exact_a && exact_r && max_abs < 5e-3 && max_abs_r < 5e-3, msg);
        cudaFree(c.kv);
    }
    for (void* p : {(void*) dk, (void*) dv, (void*) dq8, (void*) dq16, (void*) d_all, (void*) d_qpos, (void*) d_sel,
                    (void*) o8, (void*) o16, (void*) or8, (void*) or16, scr}) cudaFree(p);
}

void run_microbenches(cudaStream_t st) {
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    ck(cudaEventCreate(&ev0), "ev0");
    ck(cudaEventCreate(&ev1), "ev1");

    auto bench = [&](const char* name, int iters, double bytes, auto fn) {
        for (int i = 0; i < 10; ++i) fn();
        ck(cudaStreamSynchronize(st), "warm"); ck(cudaEventRecord(ev0, st), "ev0");
        for (int i = 0; i < iters; ++i) fn();
        ck(cudaEventRecord(ev1, st), "ev1"); ck(cudaEventSynchronize(ev1), "sync");
        float ms = 0.f; ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
        const double us = (double) ms * 1000.0 / iters;
        std::printf("BENCH %-44s %7.2f us/call  (%7.1f GB/s)\n", name, us, bytes / (us * 1e3));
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
    std::vector<int32_t> pos_h(128, (int32_t) (n_keys - 1)), sel_h((size_t) 128 * kTop);
    int32_t* d_pos = dev(pos_h);
    for (int r = 0; r < 128; ++r) for (int i = 0; i < kTop; ++i) sel_h[(size_t) r * kTop + i] = (int32_t) ((i * 29 + r * 7) % n_keys);
    int32_t* d_sel = dev(sel_h);
    void *d_top_scr = zeros<uint8_t>(std::max<size_t>(idx_topk_scratch_bytes(4, kTop, n_keys), 256)), *d_att_scr = zeros<uint8_t>(attn_scratch_bytes(128, kHeads, kTop, n_keys));
    float* d_out = zeros<float>((size_t) 128 * kHeads * kSdsaHeadDim);
    void* d_q8 = zeros<uint8_t>(basalt::kernels::native_q8_1_bytes(kHeads * kSdsaHeadDim, 16));

    bench("idx_scores rows=4 keys=8192", 100, 8192.0 * kIdxRowBytes + 4.0 * 8192 * 4, [&] { idx_scores(d_qf, d_qw, d_pos, 4, kIdxH, kTop, cache, 8192, d_sc, n_keys, st); });
    bench("idx_scores rows=4 keys=65536", 100, 65536.0 * kIdxRowBytes + 4.0 * 65536 * 4, [&] { idx_scores(d_qf, d_qw, d_pos, 4, kIdxH, kTop, cache, 65536, d_sc, n_keys, st); });
    int32_t* d_pos8k = dev(std::vector<int32_t>(4, 8191));
    bench("idx_topk rows=4 keys=8192", 100, 4.0 * 8192 * 4 * 2, [&] { idx_topk(d_sc, n_keys, d_pos8k, 4, kTop, 8192, d_sel, d_top_scr, st); });
    bench("idx_topk rows=4 keys=65536", 100, 4.0 * 65536 * 4 * 2, [&] { idx_topk(d_sc, n_keys, d_pos, 4, kTop, 65536, d_sel, d_top_scr, st); });
    bench("sdsa_attend_q8_1 rows=1 nk=2048 fp8", 100, 2048.0 * kv_row_bytes(KvFmt::Fp8), [&] { sdsa_attend_q8_1(d_q, ld_q, d_pos, d_sel, 1, kHeads, kTop, scale, cache, n_keys, d_att_scr, d_q8, st); });
    bench("sdsa_attend_q8_1 rows=4 nk=2048 fp8", 100, 4.0 * 2048.0 * kv_row_bytes(KvFmt::Fp8), [&] { sdsa_attend_q8_1(d_q, ld_q, d_pos, d_sel, 4, kHeads, kTop, scale, cache, n_keys, d_att_scr, d_q8, st); });
    bench("sdsa_attend rows=128 nk=2048 fp8", 50, 128.0 * 2048.0 * kv_row_bytes(KvFmt::Fp8), [&] { sdsa_attend(d_q, ld_q, d_pos, d_sel, 128, kHeads, kTop, scale, cache, n_keys, d_att_scr, d_out, st); });
    bench("sdsa_attend_rows rows=128 nk=2048 fp8", 50, 128.0 * 2048.0 * kv_row_bytes(KvFmt::Fp8), [&] { sdsa_attend_rows(d_q, ld_q, d_pos, d_sel, 128, kHeads, kTop, scale, cache, d_out, st); });

    // Like the resident measurement above, this reuses the same selected keys (hot cache, logical bytes).
    SplitCache split(KvFmt::Fp8, 8192, n_keys);
    bench("mapped sdsa_attend_q8_1 rows=1 nk=2048 fp8", 100, 2048.0 * kv_row_bytes(KvFmt::Fp8),
          [&] { sdsa_attend_q8_1(d_q, ld_q, d_pos, d_sel, 1, kHeads, kTop, scale, split.c, n_keys, d_att_scr, d_q8, st); });

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    for (void* p : {(void*) cache.kv, (void*) cache.idx, (void*) d_q, (void*) d_qf, (void*) d_qw, (void*) d_sc,
                    (void*) d_pos, (void*) d_pos8k, (void*) d_sel, d_top_scr, d_att_scr, (void*) d_out, d_q8})
        cudaFree(p);
}

void test_attend_stress(cudaStream_t st) {
    constexpr int kTop = 2048, kRows = 8; const int64_t n_keys = 4096;
    const float scale = 1.0f / std::sqrt((float) kSdsaHeadDim);
    std::mt19937 rng(1201); std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> k_in((size_t) n_keys * kSdsaHeadDim), v_in((size_t) n_keys * kSdsaHeadDim);
    for (int64_t k = 0; k < n_keys; ++k) {
        const float ks = (k % 97 == 0) ? 15.f : ((k % 31 == 0) ? 0.02f : 1.f);
        const float vs = (k % 64 == 7) ? 40.f : ((k % 17 == 0) ? 0.0f : ((k % 29 == 0) ? 0.05f : 1.f));
        for (int d = 0; d < kSdsaHeadDim; ++d) {
            k_in[(size_t) k * kSdsaHeadDim + d] = nd(rng) * ks * (d == 13 ? 8.f : 1.f);
            v_in[(size_t) k * kSdsaHeadDim + d] = nd(rng) * vs * (d == 201 ? 6.f : 1.f);
        }
    }
    std::vector<float> q_in((size_t) kRows * 16 * kSdsaHeadDim, 0.f);
    for (int r = 0; r < kRows; ++r) for (int h = 0; h < 16; ++h)
        if (!(r == 2 && h == 3)) for (int d = 0; d < kSdsaHeadDim; ++d)
            q_in[((size_t) r * 16 + h) * kSdsaHeadDim + d] = (r == 5 ? 0.001f : (r == 6 ? 3.f : 1.f)) * nd(rng);
    std::vector<int32_t> all_pos((size_t) n_keys), qpos = {127, 256, 2047, 4095, 65, 3000, 1024, 2048}, sel_h((size_t) kRows * kTop);
    std::iota(all_pos.begin(), all_pos.end(), 0);
    for (int r = 0; r < kRows; ++r) for (int i = 0; i < kTop; ++i) sel_h[(size_t) r * kTop + i] = (int32_t) ((i * 2 + r) % (qpos[(size_t) r] + 1));
    float *dk = dev(k_in), *dv = dev(v_in), *dq = dev(q_in), *dout = zeros<float>((size_t) kRows * 16 * kSdsaHeadDim);
    float *dbf = zeros<float>((size_t) kRows * 16 * kSdsaHeadDim);
    void* scr = zeros<uint8_t>(attn_scratch_bytes(kRows, 16, kTop, n_keys));
    int32_t *d_all = dev(all_pos), *d_qpos = dev(qpos), *d_sel = dev(sel_h);
    for (KvFmt fmt : {KvFmt::Int8, KvFmt::Fp8}) {
        SdsaCache c{}; c.fmt = fmt; c.kv = zeros<uint8_t>((size_t) n_keys * kv_row_bytes(fmt));
        kv_store(dk, dv, kSdsaHeadDim, d_all, (int) n_keys, c, st);
        const auto hkv = host(c.kv, (size_t) n_keys * kv_row_bytes(fmt)); const size_t rb = kv_row_bytes(fmt);
        auto dec = [&](int64_t key, int part, double out_v[kSdsaHeadDim]) {
            const uint8_t* row = hkv.data() + (size_t) key * rb; const float* sc = reinterpret_cast<const float*>(row + 2 * kSdsaHeadDim);
            for (int d = 0; d < kSdsaHeadDim; ++d)
                out_v[d] = (fmt == KvFmt::Fp8 ? (double) host_e4m3(row[part * kSdsaHeadDim + d]) : (double) (int8_t) row[part * kSdsaHeadDim + d]) * (double) sc[part * 2 + (d >= 128)];
        };
        for (int H : {8, 16}) {
            sdsa_attend_rows(dq, (int64_t) H * kSdsaHeadDim, d_qpos, d_sel, kRows, H, kTop, scale, c, dout, st);
            sdsa_attend(dq, (int64_t) H * kSdsaHeadDim, d_qpos, d_sel, kRows, H, kTop, scale, c, n_keys, scr, dbf, st);
            ck(cudaStreamSynchronize(st), "stress rows");
            const auto hr = host(dout, (size_t) kRows * H * kSdsaHeadDim), hbf = host(dbf, (size_t) kRows * H * kSdsaHeadDim);
            double max_rel = 0.0, max_abs = 0.0, bf_rel = 0.0;
            for (int r : {0, 2, 3, 5, 6}) {
                const int nk = std::min(qpos[(size_t) r] + 1, kTop);
                for (int h = 0; h < H; ++h) {
                    std::vector<double> sv((size_t) nk); double mx = -1e300, sum = 0.0, acc[kSdsaHeadDim] = {};
                    for (int ki = 0; ki < nk; ++ki) {
                        const int64_t k = qpos[(size_t) r] + 1 > kTop ? sel_h[(size_t) r * kTop + ki] : ki;
                        double kk[kSdsaHeadDim]; dec(k, 0, kk); double dot = 0.0;
                        for (int d = 0; d < kSdsaHeadDim; ++d) dot += (double) q_in[((size_t) r * H + h) * kSdsaHeadDim + d] * kk[d];
                        sv[(size_t) ki] = dot * scale; mx = std::max(mx, sv[(size_t) ki]);
                    }
                    for (int ki = 0; ki < nk; ++ki) {
                        const int64_t k = qpos[(size_t) r] + 1 > kTop ? sel_h[(size_t) r * kTop + ki] : ki;
                        const double w = std::exp(sv[(size_t) ki] - mx); sum += w; double vv[kSdsaHeadDim]; dec(k, 1, vv);
                        for (int d = 0; d < kSdsaHeadDim; ++d) acc[d] += w * vv[d];
                    }
                    double nrm = 0.0; for (int d = 0; d < kSdsaHeadDim; ++d) nrm = std::max(nrm, std::fabs(acc[d] / sum));
                    for (int d = 0; d < kSdsaHeadDim; ++d) {
                        const double ref = acc[d] / sum; const size_t ii = ((size_t) r * H + h) * kSdsaHeadDim + d;
                        const double err = std::fabs((double) hr[ii] - ref);
                        max_abs = std::max(max_abs, err); max_rel = std::max(max_rel, err / (nrm + 1e-3));
                        bf_rel = std::max(bf_rel, std::fabs((double) hbf[ii] - ref) / (nrm + 1e-3));
                    }
                }
            }
            char msg[180];
            std::snprintf(msg, sizeof(msg), "sdsa_attend_rows stress (fmt=%d H=%d max_abs=%.2e max_rel=%.2e bf16_rel=%.2e)",
                          (int) fmt, H, max_abs, max_rel, bf_rel);
            std::printf("%s\n", msg);
            expect(fmt == KvFmt::Int8 ? (max_rel < 5e-3) : (max_rel <= bf_rel && max_rel < 3e-2), msg);
        }
        cudaFree(c.kv);
    }
    for (void* p : {(void*) dk, (void*) dv, (void*) dq, (void*) d_all, (void*) d_qpos, (void*) d_sel, (void*) dout, (void*) dbf, scr}) cudaFree(p);
}

#include "sdsa_parity_panels.inc"
}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false, topk_only = false, wide_only = false, bench_rows = false, panels_only = false, panels_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
        if (std::strcmp(argv[i], "--bench-rows") == 0) bench_rows = true;
        if (std::strcmp(argv[i], "--topk") == 0) topk_only = true;
        if (std::strcmp(argv[i], "--wide") == 0) wide_only = true;
        if (std::strcmp(argv[i], "--panels") == 0) panels_only = true;
        if (std::strcmp(argv[i], "--panels-bench") == 0) panels_bench = true;
    }
    cudaStream_t st = nullptr; ck(cudaStreamCreate(&st), "cudaStreamCreate");
    if (bench_rows) bench_rows_tc(st);
    else if (panels_only) { test_idx_panels_parity(st); bench_idx_panels(st); }
    else if (panels_bench) bench_idx_panels(st);
    else if (wide_only) test_idx_scores_wide(st, do_bench);
    else if (topk_only) { test_idx_topk_parity(st); test_idx_topk_mixed_depth(st); if (do_bench) bench_idx_topk_depth(st); }
    else {
        test_idx_scores_parity(st); test_idx_scores_depth(st, do_bench); test_idx_scores_wide(st, do_bench);
        test_idx_panels_parity(st); test_idx_topk_parity(st); test_idx_topk_mixed_depth(st);
        test_attend_and_q8_parity(st); test_attend_h8_parity(st); test_attend_stress(st);
        if (do_bench) { run_microbenches(st); bench_idx_topk_depth(st); bench_idx_panels(st); }
    }
    ck(cudaStreamDestroy(st), "cudaStreamDestroy");
    if (g_fail > 0) { std::printf("mistral5_sdsa_parity: %d FAILED\n", g_fail); return 1; }
    std::printf("mistral5_sdsa_parity: all passed\n");
    return 0;
}
