// src/models/mistral5/kernels/prefill_tp2_ops_test.cpp - unit tests for TP=2 prefill kernels:
//   Test 1: gdp_scan_prompt_tp2 vs gdp_scan_prompt (N=4..1, heads in {12, 8} to verify per-(device, N, BlkWarps)
//           smem opt-in tracking), rows in {1, 17, 129, 256}, in-place state & separate state_out, out == nullptr and
//           non-null -> bit-exact (0 byte diffs / 0.0 max abs diff).
//   Test 2: 2-GPU P2P tp_sliced_{begin,slice,end}_fp8 + stream_step_fp8_halves (width 3072) +
//           rms_norm_fp8_halves_kshard (width 3072 and 768) at ragged rows in {129, 2047, 14856, 16383} ->
//           ranks bit-identical (0 byte diffs) and cosine >= 0.999 vs FP64 CPU reference.
// Exit 77 if no CUDA device (Test 2 skips gracefully if < 2 P2P GPUs).
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "prefill_tp2_ops.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace m5 = basalt::models::mistral5;
namespace bk = basalt::kernels;

namespace {

#define CK(x)                                                                                                    \
    do {                                                                                                         \
        const cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                                 \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));              \
            std::exit(1);                                                                                        \
        }                                                                                                        \
    } while (0)

int g_pass = 0, g_fail = 0;

void expect(bool ok, const char* fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", buf);
    (ok ? g_pass : g_fail)++;
}

struct Rng {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    float uni(float lo, float hi) { return lo + (hi - lo) * (float) ((next() >> 40) * (1.0 / 16777216.0)); }
};

template <class T>
struct DBuf {
    int dev = 0;
    T* p = nullptr;
    size_t n = 0;
    DBuf(int d, size_t count) : dev(d), n(count) {
        CK(cudaSetDevice(d));
        CK(cudaMalloc(&p, std::max<size_t>(count, 1) * sizeof(T)));
        CK(cudaMemset(p, 0, std::max<size_t>(count, 1) * sizeof(T)));
    }
    ~DBuf() {
        if (p) {
            cudaSetDevice(dev);
            cudaFree(p);
        }
    }
    DBuf(const DBuf&) = delete;
    DBuf& operator=(const DBuf&) = delete;
    void up(const std::vector<T>& v) {
        CK(cudaSetDevice(dev));
        CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> down(size_t count = 0) const {
        const size_t k = count ? count : n;
        std::vector<T> v(k);
        CK(cudaSetDevice(dev));
        CK(cudaMemcpy(v.data(), p, k * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

double bf16_to_d(uint16_t u) {
    const uint32_t w = (uint32_t) u << 16;
    float f;
    std::memcpy(&f, &w, 4);
    return (double) f;
}

double cosine_sim(const double* a, const double* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

size_t byte_diffs(const void* a, const void* b, size_t bytes) {
    const auto* pa = static_cast<const uint8_t*>(a);
    const auto* pb = static_cast<const uint8_t*>(b);
    size_t d = 0;
    for (size_t i = 0; i < bytes; ++i) d += (pa[i] != pb[i]);
    return d;
}

inline size_t mxfp8_scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~(size_t) 15; }

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, (double) std::fabs(a[i] - b[i]));
    return m;
}

// ---- Test 1: gdp_scan_prompt_tp2 vs gdp_scan_prompt -----------------------------------------------------------------
void test_gdp_scan_prompt_tp2() {
    CK(cudaSetDevice(0));
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    Rng rng{0x123456789abcdef0ull};
    // Descending N and heads verify dynamic shared-memory opt-in is cached per (device, N, BlkWarps).
    for (int n : {4, 3, 2, 1}) {
        for (int heads : {12, 8}) {
            m5::GdpShape s{};
            s.heads = heads;
            s.n = n;
            const int64_t ld_ab = (int64_t) heads * (1 + n + s.rec_n());
            const size_t st_sz = (size_t) heads * m5::kGdpV * m5::kGdpK;
            for (int rows : {1, 17, 129, 256}) {
                const size_t conv_sz = (size_t) rows * s.conv_cols();
                const size_t ab_sz = (size_t) rows * ld_ab;
                const size_t out_sz = (size_t) rows * s.out_cols();
                std::vector<float> h_conv(conv_sz), h_ab(ab_sz, 0.f), h_state(st_sz), h_alog(heads), h_dt(heads);
                for (float& v : h_conv) v = rng.uni(-0.8f, 0.8f);
                for (int r = 0; r < rows; ++r) {
                    for (int h = 0; h < heads; ++h) h_ab[(size_t) r * ld_ab + h] = rng.uni(-1.5f, 1.5f);
                    for (int j = 0; j < heads * n; ++j) h_ab[(size_t) r * ld_ab + heads + j] = rng.uni(-1.0f, 1.0f);
                }
                for (float& v : h_state) v = rng.uni(-0.2f, 0.2f);
                for (int h = 0; h < heads; ++h) {
                    h_alog[h] = rng.uni(-2.0f, 0.5f);
                    h_dt[h] = rng.uni(-0.5f, 0.5f);
                }
                DBuf<float> d_conv(0, conv_sz), d_ab(0, ab_sz), d_alog(0, heads), d_dt(0, heads);
                DBuf<float> d_st0(0, st_sz), d_st_ref(0, st_sz), d_st_tp2(0, st_sz);
                DBuf<float> d_out_ref(0, out_sz), d_out_tp2(0, out_sz);
                d_conv.up(h_conv);
                d_ab.up(h_ab);
                d_alog.up(h_alog);
                d_dt.up(h_dt);
                d_st0.up(h_state);
                m5::gdp_prep(d_conv.p, d_ab.p, ld_ab, d_alog.p, d_dt.p, rows, s, st);
                m5::gdp_gram(d_conv.p, s.conv_cols(), d_ab.p, ld_ab, rows, s, st);
                for (int inplace : {0, 1}) {
                    for (int null_out : {0, 1}) {
                        float* ref_in = inplace ? d_st_ref.p : d_st0.p;
                        float* tp2_in = inplace ? d_st_tp2.p : d_st0.p;
                        if (inplace) {
                            CK(cudaMemcpyAsync(d_st_ref.p, d_st0.p, st_sz * 4, cudaMemcpyDeviceToDevice, st));
                            CK(cudaMemcpyAsync(d_st_tp2.p, d_st0.p, st_sz * 4, cudaMemcpyDeviceToDevice, st));
                        }
                        float* ref_o = null_out ? nullptr : d_out_ref.p;
                        float* tp2_o = null_out ? nullptr : d_out_tp2.p;
                        m5::gdp_scan_prompt(d_conv.p, s.conv_cols(), d_ab.p, ld_ab, ref_in, d_st_ref.p, rows, s, ref_o, st);
                        m5::gdp_scan_prompt_tp2(d_conv.p, d_ab.p, ld_ab, tp2_in, d_st_tp2.p, rows, s, tp2_o, st);
                        CK(cudaStreamSynchronize(st));
                        const auto sr = d_st_ref.down(), st2 = d_st_tp2.down();
                        const size_t sd = byte_diffs(sr.data(), st2.data(), st_sz * 4);
                        const double sm = max_abs_diff(sr, st2);
                        size_t od = 0;
                        double om = 0.0;
                        if (!null_out) {
                            const auto oor = d_out_ref.down(), oot = d_out_tp2.down();
                            od = byte_diffs(oor.data(), oot.data(), out_sz * 4);
                            om = max_abs_diff(oor, oot);
                        }
                        const bool ok = sd == 0 && od == 0 && sm == 0.0 && om == 0.0;
                        if (!ok || (rows == 129 && inplace == 1 && null_out == 0))
                            expect(ok, "gdp_scan_prompt_tp2 N=%d H=%d R=%d inplace=%d null_out=%d (st_diff=%zu/%g out_diff=%zu/%g)",
                                   n, heads, rows, inplace, null_out, sd, sm, od, om);
                        else
                            ++g_pass;
                    }
                }
            }
        }
    }
    CK(cudaStreamDestroy(st));
}

// ---- Test 2: 2-GPU P2P tp_sliced_*_fp8 + stream_step_fp8_halves + rms_norm_fp8_halves_kshard ------------------------
void test_tp_sliced_fp8_halves() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 2) {
        std::printf("SKIP test_tp_sliced_fp8_halves: fewer than 2 CUDA devices\n");
        return;
    }
    int can01 = 0, can10 = 0;
    CK(cudaDeviceCanAccessPeer(&can01, 0, 1));
    CK(cudaDeviceCanAccessPeer(&can10, 1, 0));
    if (!can01 || !can10) {
        std::printf("SKIP test_tp_sliced_fp8_halves: P2P not available between GPU 0 and GPU 1\n");
        return;
    }
    constexpr int64_t kMaxRows = 16383, kMaxW = 3072;
    bk::TpSync sync[2];
    std::string err;
    if (!bk::tp_sync_alloc(sync, 0, 1, 0, kMaxRows * kMaxW, bk::TpLink::P2P, err, /*sliced_f32=*/true)) {
        std::fprintf(stderr, "tp_sync_alloc: %s\n", err.c_str());
        std::exit(1);
    }
    cudaStream_t st[2] = {};
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(r));
        CK(cudaStreamCreateWithFlags(&st[r], cudaStreamNonBlocking));
    }
    Rng rng{0xfedcba9876543210ull};
    constexpr float kEps = 1e-5f, kMaxForget = 0.25f;

    // Generate shared weights/streams once up to max size.
    std::vector<float> h_write(m5::kStreams, 0.f), h_retain(m5::kStreams, 0.f), h_logit(m5::kStreams, 0.f);
    for (int s = 0; s < m5::kStreams; ++s) {
        h_write[s] = rng.uni(-0.5f, 0.5f);
        h_retain[s] = rng.uni(-1.0f, 1.0f);
        h_logit[s] = rng.uni(-0.5f, 0.5f);
    }
    std::vector<float> h_norm(kMaxW), h_streams0((size_t) kMaxRows * m5::kStreams * kMaxW);
    std::vector<float> h_in0((size_t) kMaxRows * kMaxW), h_in1((size_t) kMaxRows * kMaxW);
    for (float& v : h_norm) v = rng.uni(0.5f, 1.5f);
    for (float& v : h_streams0) v = rng.uni(-1.0f, 1.0f);
    for (float& v : h_in0) v = rng.uni(-1.5f, 1.5f);
    for (float& v : h_in1) v = rng.uni(-1.5f, 1.5f);

    std::unique_ptr<DBuf<float>> d_in[2], d_streams[2], d_norm[2], d_write[2], d_retain[2], d_logit[2], d_read[2];
    std::unique_ptr<DBuf<uint16_t>> d_read_bf16[2], d_rms_out[2], d_rms_check[2];
    for (int r = 0; r < 2; ++r) {
        d_in[r] = std::make_unique<DBuf<float>>(r, (size_t) kMaxRows * kMaxW);
        d_streams[r] = std::make_unique<DBuf<float>>(r, (size_t) kMaxRows * m5::kStreams * kMaxW);
        d_norm[r] = std::make_unique<DBuf<float>>(r, kMaxW);
        d_write[r] = std::make_unique<DBuf<float>>(r, m5::kStreams);
        d_retain[r] = std::make_unique<DBuf<float>>(r, m5::kStreams);
        d_logit[r] = std::make_unique<DBuf<float>>(r, m5::kStreams);
        d_read[r] = std::make_unique<DBuf<float>>(r, (size_t) kMaxRows * kMaxW);
        d_read_bf16[r] = std::make_unique<DBuf<uint16_t>>(r, (size_t) kMaxRows * kMaxW);
        d_rms_out[r] = std::make_unique<DBuf<uint16_t>>(r, (size_t) kMaxRows * (kMaxW / 2));
        d_rms_check[r] = std::make_unique<DBuf<uint16_t>>(r, (size_t) kMaxRows * (kMaxW / 2));
        d_in[r]->up(r == 0 ? h_in0 : h_in1);
        d_norm[r]->up(h_norm);
        d_write[r]->up(h_write);
        d_retain[r]->up(h_retain);
        d_logit[r]->up(h_logit);
    }

    auto sigmoid_d = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
    for (int rows : {129, 2047, 14856, 16383}) {
        // --- 2A: tp_sliced_fp8 + stream_step_fp8_halves at width = 3072 ---
        const int W = 3072;
        for (int r = 0; r < 2; ++r) {
            CK(cudaSetDevice(r));
            CK(cudaMemcpyAsync(d_streams[r]->p, h_streams0.data(), (size_t) rows * m5::kStreams * W * 4,
                               cudaMemcpyHostToDevice, st[r]));
            CK(cudaStreamSynchronize(st[r]));
        }
        auto run_step = [&](int r) {
            CK(cudaSetDevice(r));
            bk::TpSlicedFp8 sl = bk::tp_sliced_begin_fp8(d_in[r]->p, rows, W, sync[r], st[r]);
            for (int s = 0; s < sl.slices; ++s) {
                int r0 = 0, nr = 0;
                bk::tp_sliced_fp8_rows(sl, s, r0, nr);
                const uint8_t *lc = nullptr, *ls = nullptr, *hc = nullptr, *hs = nullptr;
                bk::tp_sliced_slice_fp8(sl, s, sync[r], st[r], lc, ls, hc, hs);
                m5::StreamRead rd{d_logit[r]->p, d_norm[r]->p, d_read[r]->p + (size_t) r0 * W, nullptr, nullptr,
                                  d_read_bf16[r]->p + (size_t) r0 * W};
                m5::stream_step_fp8_halves(d_streams[r]->p + (size_t) r0 * m5::kStreams * W, lc, ls, hc, hs,
                                           d_write[r]->p, d_retain[r]->p, kMaxForget, &rd, 1, kEps, nr, W, st[r]);
            }
            bk::tp_sliced_end_fp8(sl, sync[r], st[r]);
            CK(cudaStreamSynchronize(st[r]));
        };
        std::thread t0(run_step, 0), t1(run_step, 1);
        t0.join();
        t1.join();
        const auto s0 = d_streams[0]->down((size_t) rows * m5::kStreams * W);
        const auto s1 = d_streams[1]->down((size_t) rows * m5::kStreams * W);
        const auto o0 = d_read[0]->down((size_t) rows * W);
        const auto o1 = d_read[1]->down((size_t) rows * W);
        const auto b0 = d_read_bf16[0]->down((size_t) rows * W);
        const auto b1 = d_read_bf16[1]->down((size_t) rows * W);
        const size_t ds = byte_diffs(s0.data(), s1.data(), s0.size() * 4);
        const size_t do_ = byte_diffs(o0.data(), o1.data(), o0.size() * 4);
        const size_t db = byte_diffs(b0.data(), b1.data(), b0.size() * 2);
        // Sample rows against FP64 CPU reference
        std::vector<double> ref_v, got_v;
        std::vector<double> s_new(m5::kStreams * W), mix(W);
        for (int row : {0, rows / 3, rows / 2, rows - 1}) {
            for (int c = 0; c < W; ++c) {
                const double upd = (double) h_in0[(size_t) row * W + c] + (double) h_in1[(size_t) row * W + c];
                double m = 0.0;
                for (int s = 0; s < m5::kStreams; ++s) {
                    const double old = h_streams0[((size_t) row * m5::kStreams + s) * W + c];
                    const double nv = old * (1.0 - kMaxForget * sigmoid_d(-(double) h_retain[s])) +
                                      2.0 * sigmoid_d((double) h_write[s]) * upd;
                    s_new[(size_t) s * W + c] = nv;
                    m += sigmoid_d((double) h_logit[s]) * nv;
                }
                mix[c] = m;
            }
            double ss = 0.0;
            for (int c = 0; c < W; ++c) ss += mix[c] * mix[c];
            const double inv = 1.0 / std::sqrt(ss / W + kEps);
            for (int c = 0; c < W; ++c) {
                ref_v.push_back(mix[c] * inv * (double) h_norm[c]);
                got_v.push_back((double) o0[(size_t) row * W + c]);
            }
        }
        const double cos_s = cosine_sim(ref_v.data(), got_v.data(), ref_v.size());
        expect(ds == 0 && do_ == 0 && db == 0 && cos_s >= 0.9999,
               "tp_sliced_fp8 + stream_step_fp8_halves R=%d W=%d (diffs=%zu/%zu/%zu cos=%.6f)", rows, W, ds, do_, db,
               cos_s);

        // --- 2B: tp_sliced_fp8 + rms_norm_fp8_halves_kshard at width = 3072 and 768 ---
        for (int rw : {3072, 768}) {
            auto run_rms = [&](int r) {
                CK(cudaSetDevice(r));
                bk::TpSlicedFp8 sl = bk::tp_sliced_begin_fp8(d_in[r]->p, rows, rw, sync[r], st[r]);
                for (int s = 0; s < sl.slices; ++s) {
                    int r0 = 0, nr = 0;
                    bk::tp_sliced_fp8_rows(sl, s, r0, nr);
                    const uint8_t *lc = nullptr, *ls = nullptr, *hc = nullptr, *hs = nullptr;
                    bk::tp_sliced_slice_fp8(sl, s, sync[r], st[r], lc, ls, hc, hs);
                    m5::rms_norm_fp8_halves_kshard(lc, ls, hc, hs, d_norm[r]->p, nr, rw, r, kEps,
                                                   d_rms_out[r]->p + (size_t) r0 * (rw / 2), st[r]);
                    // Also compute peer's shard id locally so we can verify bit-identity across ranks.
                    m5::rms_norm_fp8_halves_kshard(lc, ls, hc, hs, d_norm[r]->p, nr, rw, r ^ 1, kEps,
                                                   d_rms_check[r]->p + (size_t) r0 * (rw / 2), st[r]);
                }
                bk::tp_sliced_end_fp8(sl, sync[r], st[r]);
                CK(cudaStreamSynchronize(st[r]));
            };
            std::thread rt0(run_rms, 0), rt1(run_rms, 1);
            rt0.join();
            rt1.join();
            const size_t hcnt = (size_t) rows * (rw / 2);
            const auto r0_lo = d_rms_out[0]->down(hcnt), r1_hi = d_rms_out[1]->down(hcnt);
            const auto r0_hi_chk = d_rms_check[0]->down(hcnt), r1_lo_chk = d_rms_check[1]->down(hcnt);
            const size_t d_lo = byte_diffs(r0_lo.data(), r1_lo_chk.data(), hcnt * 2);
            const size_t d_hi = byte_diffs(r1_hi.data(), r0_hi_chk.data(), hcnt * 2);
            std::vector<double> rref, rgot;
            for (int row : {0, rows / 3, rows / 2, rows - 1}) {
                double ss = 0.0;
                for (int c = 0; c < rw; ++c) {
                    const double v = (double) h_in0[(size_t) row * rw + c] + (double) h_in1[(size_t) row * rw + c];
                    ss += v * v;
                }
                const double inv = 1.0 / std::sqrt(ss / rw + kEps);
                for (int c = 0; c < rw; ++c) {
                    const double v = (double) h_in0[(size_t) row * rw + c] + (double) h_in1[(size_t) row * rw + c];
                    rref.push_back(v * inv * (double) h_norm[c]);
                    const uint16_t got_u =
                        c < rw / 2 ? r0_lo[(size_t) row * (rw / 2) + c] : r1_hi[(size_t) row * (rw / 2) + (c - rw / 2)];
                    rgot.push_back(bf16_to_d(got_u));
                }
            }
            const double cos_r = cosine_sim(rref.data(), rgot.data(), rref.size());
            expect(d_lo == 0 && d_hi == 0 && cos_r >= 0.999,
                   "tp_sliced_fp8 + rms_norm_fp8_halves_kshard R=%d W=%d (diffs=%zu/%zu cos=%.6f)", rows, rw, d_lo,
                   d_hi, cos_r);
        }
    }

    for (int r = 0; r < 2; ++r) {
        d_in[r].reset();
        d_streams[r].reset();
        d_norm[r].reset();
        d_write[r].reset();
        d_retain[r].reset();
        d_logit[r].reset();
        d_read[r].reset();
        d_read_bf16[r].reset();
        d_rms_out[r].reset();
        d_rms_check[r].reset();
        CK(cudaSetDevice(r));
        CK(cudaStreamDestroy(st[r]));
    }
    bk::tp_sync_free(sync);
}

}  // namespace

// ---- Test 3: gdp_conv_prep_gram_prompt parity & microbench ----------------------------------------------------------
void test_gdp_conv_prep_gram_prompt() {
    CK(cudaSetDevice(0));
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    Rng rng{0xabcdef0123456789ull};
    // 20 heads: a card's half of the 40-head release, which floors the log decay (wider gates so the floor is reached)
    for (int heads : {8, 12, 20}) {
        m5::GdpShape s{};
        s.heads = heads;
        s.n = 3;
        s.conv = 4;
        const bool floored = heads == 20;
        if (floored) s.decay_lower_bound = -20.0f;
        const int cols = s.conv_cols();
        const int64_t ld = cols + 768; // ld > conv_cols, 16B aligned
        const int64_t ld_ab = (int64_t) heads * (1 + s.n + s.rec_n());
        std::vector<float> h_w((size_t) cols * 4), h_st((size_t) 3 * cols), h_alog(heads), h_dt(heads);
        for (float& v : h_w) v = rng.uni(-0.5f, 0.5f);
        for (float& v : h_st) v = rng.uni(-0.5f, 0.5f);
        for (int h = 0; h < heads; ++h) {
            h_alog[h] = rng.uni(-2.0f, floored ? 3.0f : 0.3f);
            h_dt[h] = rng.uni(-0.5f, floored ? 2.0f : 0.5f);
        }
        DBuf<float> d_w(0, h_w.size()), d_st(0, h_st.size()), d_alog(0, heads), d_dt(0, heads);
        d_w.up(h_w);
        d_st.up(h_st);
        d_alog.up(h_alog);
        d_dt.up(h_dt);
        for (int rows : {1, 7, 16, 127, 256, 1024, 4096}) {
            std::vector<float> h_proj((size_t) rows * ld), h_ab((size_t) rows * ld_ab, 0.f);
            for (float& v : h_proj) v = rng.uni(-0.8f, 0.8f);
            for (int r = 0; r < rows; ++r) {
                for (int h = 0; h < heads; ++h) h_ab[(size_t) r * ld_ab + h] = rng.uni(-1.5f, floored ? 6.0f : 1.5f);
                for (int j = 0; j < heads * 3; ++j) h_ab[(size_t) r * ld_ab + heads + j] = rng.uni(-1.0f, 1.0f);
            }
            DBuf<float> d_proj(0, h_proj.size()), d_out_r(0, (size_t) rows * cols), d_out_f(0, (size_t) rows * cols);
            DBuf<float> d_inc_r(0, (size_t) rows * cols), d_inc_f(0, (size_t) rows * cols);
            DBuf<float> d_ab_r(0, h_ab.size()), d_ab_f(0, h_ab.size());
            d_proj.up(h_proj);
            for (int use_inc : {0, 1}) {
                d_ab_r.up(h_ab);
                d_ab_f.up(h_ab);
                float* inc_r = use_inc ? d_inc_r.p : nullptr;
                float* inc_f = use_inc ? d_inc_f.p : nullptr;
                m5::gdp_conv_prep(d_proj.p, ld, d_w.p, d_st.p, rows, s, d_out_r.p, inc_r, d_ab_r.p, ld_ab, d_alog.p,
                                  d_dt.p, st);
                m5::gdp_gram(d_out_r.p, s.conv_cols(), d_ab_r.p, ld_ab, rows, s, st);
                m5::gdp_conv_prep_gram_prompt(d_proj.p, ld, d_w.p, d_st.p, rows, s, d_out_f.p, inc_f, d_ab_f.p, ld_ab,
                                              d_alog.p, d_dt.p, st);
                CK(cudaStreamSynchronize(st));
                const double do_ = max_abs_diff(d_out_r.down(), d_out_f.down());
                const double da = max_abs_diff(d_ab_r.down(), d_ab_f.down());
                const double di = use_inc ? max_abs_diff(d_inc_r.down(), d_inc_f.down()) : 0.0;
                const bool ok = do_ < 1e-5 && da < 1e-5 && di < 1e-5;
                if (!ok || (heads != 8 && (rows == 16 || rows == 4096) && use_inc == 1))
                    expect(ok, "gdp_conv_prep_gram_prompt H=%d floor %g R=%d inc=%d (out=%.2e ab=%.2e inc=%.2e)", heads,
                           (double) s.decay_lower_bound, rows, use_inc, do_, da, di);
                else
                    ++g_pass;
            }
        }
    }
    // Microbench at rows=16384, heads=12, n=3, ld=9216
    {
        m5::GdpShape s{12, 3, 4};
        const int rows = 16384, cols = s.conv_cols();
        const int64_t ld = 9216, ld_ab = (int64_t) s.heads * (1 + s.n + s.rec_n());
        DBuf<float> d_proj(0, (size_t) rows * ld), d_w(0, (size_t) cols * 4), d_st(0, (size_t) 3 * cols);
        DBuf<float> d_out(0, (size_t) rows * cols), d_inc(0, (size_t) rows * cols), d_ab(0, (size_t) rows * ld_ab);
        DBuf<float> d_alog(0, s.heads), d_dt(0, s.heads);
        auto bench = [&](auto fn, int iters) {
            for (int i = 0; i < 5; ++i) fn();
            CK(cudaStreamSynchronize(st));
            cudaEvent_t e0, e1;
            CK(cudaEventCreate(&e0));
            CK(cudaEventCreate(&e1));
            CK(cudaEventRecord(e0, st));
            for (int i = 0; i < iters; ++i) fn();
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            float ms = 0.f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            CK(cudaEventDestroy(e0));
            CK(cudaEventDestroy(e1));
            return ms / iters;
        };
        const float ms_ref = bench([&] {
            m5::gdp_conv_prep(d_proj.p, ld, d_w.p, d_st.p, rows, s, d_out.p, d_inc.p, d_ab.p, ld_ab, d_alog.p, d_dt.p, st);
            m5::gdp_gram(d_out.p, s.conv_cols(), d_ab.p, ld_ab, rows, s, st);
        }, 20);
        const float ms_fus = bench([&] {
            m5::gdp_conv_prep_gram_prompt(d_proj.p, ld, d_w.p, d_st.p, rows, s, d_out.p, d_inc.p, d_ab.p, ld_ab,
                                          d_alog.p, d_dt.p, st);
        }, 20);
        std::printf("BENCH gdp_conv_prep_gram_prompt (R=16384 H=12 N=3 ld=9216): ref=%.3f ms fused=%.3f ms (%.2fx, %.1f vs %.1f ms/32L)\n",
                    ms_ref, ms_fus, ms_ref / ms_fus, ms_ref * 32.f, ms_fus * 32.f);
    }
    CK(cudaStreamDestroy(st));
}

// ---- Test 4: gdp_gate_norm_mxfp8 bit-exact parity & microbench ------------------------------------------------------
void test_gdp_gate_norm_mxfp8() {
    CK(cudaSetDevice(0));
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    Rng rng{0x0f1e2d3c4b5a6978ull};
    for (int heads : {8, 12, 24}) {
        m5::GdpShape s{heads, 3, 4};
        const int64_t cols = (int64_t) heads * m5::kGdpV;
        const int64_t ld = 9216;
        std::vector<float> h_w(cols);
        for (float& v : h_w) v = rng.uni(0.2f, 2.0f);
        DBuf<float> d_w(0, cols);
        d_w.up(h_w);
        for (int rows : {1, 17, 256, 4096}) {
            std::vector<float> h_x((size_t) rows * cols), h_g((size_t) rows * ld);
            for (float& v : h_x) v = rng.uni(-3.0f, 3.0f);
            for (float& v : h_g) v = rng.uni(-4.0f, 4.0f);
            const size_t act_b = basalt::prefill::mxfp8::act_bytes(rows, cols);
            DBuf<float> d_x(0, h_x.size()), d_g(0, h_g.size()), d_y(0, (size_t) rows * cols);
            DBuf<uint8_t> d_act_r(0, act_b), d_act_f(0, act_b);
            d_x.up(h_x);
            d_g.up(h_g);
            m5::gdp_gate_norm(d_x.p, d_g.p, ld, d_w.p, 1e-5f, rows, s, d_y.p, d_act_r.p, m5::GdpCodes::MXFP8, st);
            basalt::prefill::mxfp8::quantize_tokens(d_y.p, rows, cols, cols, d_act_r.p, st);
            m5::gdp_gate_norm_mxfp8(d_x.p, d_g.p, ld, d_w.p, 1e-5f, rows, s, d_act_f.p, st);
            CK(cudaStreamSynchronize(st));
            const auto ar = d_act_r.down(), af = d_act_f.down();
            const size_t sc_off = mxfp8_scale_off(rows, cols);
            const size_t cd_diff = byte_diffs(ar.data(), af.data(), (size_t) rows * cols);
            const size_t sc_diff = byte_diffs(ar.data() + sc_off, af.data() + sc_off, (size_t) rows * (cols / 32));
            expect(cd_diff == 0 && sc_diff == 0,
                   "gdp_gate_norm_mxfp8 H=%d R=%d (code_diff=%zu scale_diff=%zu)", heads, rows, cd_diff, sc_diff);
        }
    }
    // Microbench at rows=16384, heads=12, ld=9216
    {
        m5::GdpShape s{12, 3, 4};
        const int rows = 16384;
        const int64_t cols = (int64_t) s.heads * m5::kGdpV, ld = 9216;
        const size_t act_b = basalt::prefill::mxfp8::act_bytes(rows, cols);
        DBuf<float> d_x(0, (size_t) rows * cols), d_g(0, (size_t) rows * ld), d_w(0, cols), d_y(0, (size_t) rows * cols);
        DBuf<uint8_t> d_act(0, act_b);
        auto bench = [&](auto fn, int iters) {
            for (int i = 0; i < 5; ++i) fn();
            CK(cudaStreamSynchronize(st));
            cudaEvent_t e0, e1;
            CK(cudaEventCreate(&e0));
            CK(cudaEventCreate(&e1));
            CK(cudaEventRecord(e0, st));
            for (int i = 0; i < iters; ++i) fn();
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            float ms = 0.f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            CK(cudaEventDestroy(e0));
            CK(cudaEventDestroy(e1));
            return ms / iters;
        };
        const float ms_ref = bench([&] {
            m5::gdp_gate_norm(d_x.p, d_g.p, ld, d_w.p, 1e-5f, rows, s, d_y.p, d_act.p, m5::GdpCodes::MXFP8, st);
            basalt::prefill::mxfp8::quantize_tokens(d_y.p, rows, cols, cols, d_act.p, st);
        }, 30);
        const float ms_fus = bench([&] {
            m5::gdp_gate_norm_mxfp8(d_x.p, d_g.p, ld, d_w.p, 1e-5f, rows, s, d_act.p, st);
        }, 30);
        std::printf("BENCH gdp_gate_norm_mxfp8 (R=16384 H=12 ld=9216): ref=%.3f ms fused=%.3f ms (%.2fx, %.1f vs %.1f ms/32L)\n",
                    ms_ref, ms_fus, ms_ref / ms_fus, ms_ref * 32.f, ms_fus * 32.f);
    }
    CK(cudaStreamDestroy(st));
}

// ---- Test 5: gdp_scan_tc_tp2 parity, stability & microbench ---------------------------------------------------------
void test_gdp_scan_tc_tp2() {
    CK(cudaSetDevice(0));
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    Rng rng{0x55aa33cc996611eeull};
    auto check_rel = [](const std::vector<float>& ref, const std::vector<float>& got, double& cos_o, double& rel_o) {
        double dot = 0.0, nr = 0.0, ng = 0.0, max_e = 0.0, max_r = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double a = ref[i], b = got[i];
            dot += a * b;
            nr += a * a;
            ng += b * b;
            max_e = std::max(max_e, std::fabs(a - b));
            max_r = std::max(max_r, std::fabs(a));
        }
        cos_o = (nr == 0.0 && ng == 0.0) ? 1.0 : (nr == 0.0 || ng == 0.0 ? 0.0 : dot / (std::sqrt(nr) * std::sqrt(ng)));
        rel_o = max_r > 0.0 ? max_e / max_r : max_e;
    };
    auto any_nonfinite = [](const std::vector<float>& v) {
        for (float x : v)
            if (!std::isfinite(x)) return true;
        return false;
    };
    auto make_inputs = [&](int heads, int rows, float g_lo, float g_hi, std::vector<float>& h_conv,
                           std::vector<float>& h_ab, std::vector<float>& h_st, int64_t ld_ab) {
        m5::GdpShape s{heads, 3, 4};
        const int qc = s.q_cols(), kc = s.k_cols(), cols = s.conv_cols();
        h_conv.assign((size_t) rows * cols, 0.f);
        h_ab.assign((size_t) rows * ld_ab, 0.f);
        h_st.assign((size_t) heads * m5::kGdpV * m5::kGdpK, 0.f);
        auto norm_vec = [&](float* p) {
            float ss = 0.f;
            for (int c = 0; c < m5::kGdpK; ++c) { p[c] = rng.uni(-1.f, 1.f); ss += p[c] * p[c]; }
            const float inv = 1.0f / std::sqrt(ss + 1e-6f);
            for (int c = 0; c < m5::kGdpK; ++c) p[c] *= inv;
        };
        for (int r = 0; r < rows; ++r) {
            float* cr = h_conv.data() + (size_t) r * cols;
            for (int h = 0; h < heads; ++h) {
                norm_vec(cr + (size_t) h * m5::kGdpK);
                for (int j = 0; j < 3; ++j) {
                    norm_vec(cr + qc + ((size_t) h * 3 + j) * m5::kGdpK);
                    for (int v = 0; v < m5::kGdpV; ++v)
                        cr[qc + kc + ((size_t) h * 3 + j) * m5::kGdpV + v] = rng.uni(-0.5f, 0.5f);
                }
                h_ab[(size_t) r * ld_ab + h] = rng.uni(g_lo, g_hi);
                for (int j = 0; j < 3; ++j) h_ab[(size_t) r * ld_ab + heads + h * 3 + j] = rng.uni(0.05f, 0.5f);
            }
        }
        for (float& v : h_st) v = rng.uni(-0.1f, 0.1f);
    };
    for (int heads : {8, 12, 20}) {   // 20: a card's half of the 40-head release
        m5::GdpShape s{heads, 3, 4};
        const int64_t ld_ab = (int64_t) heads * (1 + 3 + s.rec_n());
        const size_t st_sz = (size_t) heads * m5::kGdpV * m5::kGdpK;
        for (int rows : {1, 15, 16, 17, 64, 100, 1024, 4096, 16384}) {
            if ((heads != 12 && rows == 16384) || (heads == 20 && rows == 4096)) continue;
            std::vector<float> h_conv, h_ab, h_st;
            make_inputs(heads, rows, 0.85f, 0.999f, h_conv, h_ab, h_st, ld_ab);
            const size_t out_sz = (size_t) rows * s.out_cols();
            DBuf<float> d_conv(0, h_conv.size()), d_ab(0, h_ab.size()), d_st0(0, st_sz);
            DBuf<float> d_sr(0, st_sz), d_st(0, st_sz), d_or(0, out_sz), d_ot(0, out_sz);
            d_conv.up(h_conv);
            d_ab.up(h_ab);
            d_st0.up(h_st);
            DBuf<uint8_t> d_scr(0, 64ull << 20);
            m5::gdp_gram(d_conv.p, s.conv_cols(), d_ab.p, ld_ab, rows, s, st);
            m5::gdp_scan_prompt_tp2(d_conv.p, d_ab.p, ld_ab, d_st0.p, d_sr.p, rows, s, d_or.p, st);
            m5::gdp_scan_tc_tp2(d_conv.p, d_ab.p, ld_ab, d_st0.p, d_st.p, rows, s, d_ot.p, st, d_scr.p, 64ull << 20);
            CK(cudaStreamSynchronize(st));
            const auto sr = d_sr.down(), stc = d_st.down(), oor = d_or.down(), oot = d_ot.down();
            if (rows == 17 || rows == 100) {   // fallback and tensor-core scans
                CK(cudaMemsetAsync(d_or.p, 0xff, out_sz * sizeof(float), st));
                m5::gdp_scan_tc_tp2(d_conv.p, d_ab.p, ld_ab, d_st0.p, d_st0.p, rows, s, d_or.p, st, d_scr.p, 64ull << 20);
                CK(cudaStreamSynchronize(st));
                const auto state = d_st0.down(), out = d_or.down();
                expect(std::memcmp(state.data(), stc.data(), st_sz * sizeof(float)) == 0 &&
                           std::memcmp(out.data(), oot.data(), out_sz * sizeof(float)) == 0,
                       "gdp_scan_tc_tp2 in-place state and output H=%d R=%d", heads, rows);
            }
            double scos = 0, srel = 0, ocos = 0, orel = 0;
            check_rel(sr, stc, scos, srel);
            check_rel(oor, oot, ocos, orel);
            const bool ok = !any_nonfinite(stc) && !any_nonfinite(oot) && scos >= 0.9999 && ocos >= 0.9999 &&
                            srel <= 5e-3 && orel <= 5e-3;
            expect(ok, "gdp_scan_tc_tp2 H=%d R=%d (out cos=%.6f rel=%.2e st cos=%.6f rel=%.2e)", heads, rows, ocos,
                   orel, scos, srel);
            if ((heads == 12 && rows == 100) || (heads == 20 && rows == 1024)) {   // direct CPU FP64 reference check
                std::vector<double> cs(h_st.begin(), h_st.end()), co(out_sz, 0.0);
                const int qc = s.q_cols(), kc = s.k_cols(), cols = s.conv_cols(), K = m5::kGdpK, V = m5::kGdpV;
                const double qsc = 1.0 / std::sqrt((double) K);
                for (int r = 0; r < rows; ++r) {
                    const float* cr = h_conv.data() + (size_t) r * cols;
                    for (int h = 0; h < heads; ++h) {
                        double* sh = cs.data() + (size_t) h * V * K;
                        const double g = h_ab[(size_t) r * ld_ab + h];
                        for (int i = 0; i < V * K; ++i) sh[i] *= g;
                        for (int j = 0; j < 3; ++j) {
                            const double b = h_ab[(size_t) r * ld_ab + heads + h * 3 + j];
                            const float *kj = cr + qc + ((size_t) h * 3 + j) * K, *vj = cr + qc + kc + ((size_t) h * 3 + j) * V;
                            for (int v = 0; v < V; ++v) {
                                double d = 0.0; for (int c = 0; c < K; ++c) d += sh[v * K + c] * (double) kj[c];
                                const double u = b * ((double) vj[v] - d);
                                for (int c = 0; c < K; ++c) sh[v * K + c] += u * (double) kj[c];
                            }
                        }
                        const float* qh = cr + (size_t) h * K;
                        for (int v = 0; v < V; ++v) {
                            double d = 0.0; for (int c = 0; c < K; ++c) d += sh[v * K + c] * (double) qh[c];
                            co[(size_t) r * s.out_cols() + (size_t) h * V + v] = d * qsc;
                        }
                    }
                }
                std::vector<float> fcs(cs.begin(), cs.end()), fco(co.begin(), co.end());
                double c_sc = 0, c_sr = 0, c_oc = 0, c_or = 0;
                check_rel(fcs, stc, c_sc, c_sr); check_rel(fco, oot, c_oc, c_or);
                expect(c_sc >= 0.9999 && c_oc >= 0.9999 && c_sr <= 5e-3 && c_or <= 5e-3,
                       "gdp_scan_tc_tp2 vs CPU FP64 H=%d R=%d (out cos=%.6f rel=%.2e st cos=%.6f rel=%.2e)", heads,
                       rows, c_oc, c_or, c_sc, c_sr);
            }
        }
        // In-place state_out == state, out == nullptr, and extreme small-decay stability (g_t = 0.01)
        if (heads == 12) {
            const int rows = 257;
            std::vector<float> h_conv, h_ab, h_st;
            make_inputs(heads, rows, 0.01f, 0.01f, h_conv, h_ab, h_st, ld_ab);
            DBuf<float> d_conv(0, h_conv.size()), d_ab(0, h_ab.size()), d_sr(0, st_sz), d_st(0, st_sz);
            d_conv.up(h_conv);
            d_ab.up(h_ab);
            d_sr.up(h_st);
            d_st.up(h_st);
            DBuf<uint8_t> d_scr(0, 64ull << 20);
            m5::gdp_gram(d_conv.p, s.conv_cols(), d_ab.p, ld_ab, rows, s, st);
            m5::gdp_scan_prompt_tp2(d_conv.p, d_ab.p, ld_ab, d_sr.p, d_sr.p, rows, s, nullptr, st);
            m5::gdp_scan_tc_tp2(d_conv.p, d_ab.p, ld_ab, d_st.p, d_st.p, rows, s, nullptr, st, d_scr.p, 64ull << 20);
            CK(cudaStreamSynchronize(st));
            const auto sr = d_sr.down(), stc = d_st.down();
            double scos = 0, srel = 0;
            check_rel(sr, stc, scos, srel);
            expect(!any_nonfinite(stc) && scos >= 0.9999 && srel <= 5e-3,
                   "gdp_scan_tc_tp2 extreme_decay=0.01 inplace null_out (st cos=%.6f rel=%.2e)", scos, srel);

            // Correlated keys + high beta + subnormal decay + caller-owned 64 MiB stripped scratch (R=16384 in-place)
            const int rows16 = 16384;
            make_inputs(heads, rows16, 0.95f, 0.999f, h_conv, h_ab, h_st, ld_ab);
            const int qc = heads * m5::kGdpK, kc = heads * 3 * m5::kGdpK;
            const int cols = qc + kc + heads * 3 * m5::kGdpV;
            for (int r = 0; r < rows16; ++r) {
                for (int h = 0; h < heads; ++h) {
                    if (r % 37 == 5) h_ab[(size_t) r * ld_ab + h] = 1e-42f; // subnormal positive decay
                    for (int j = 0; j < 3; ++j) {
                        h_ab[(size_t) r * ld_ab + heads + h * 3 + j] = 0.92f;
                        float* kdst = h_conv.data() + (size_t) r * cols + qc + ((size_t) h * 3 + j) * m5::kGdpK;
                        float ss = 0.f;
                        for (int c = 0; c < m5::kGdpK; ++c) {
                            kdst[c] = (c == (h % 8) ? 0.9f : 0.05f * kdst[c]);
                            ss += kdst[c] * kdst[c];
                        }
                        const float inv = 1.0f / std::sqrt(ss);
                        for (int c = 0; c < m5::kGdpK; ++c) kdst[c] *= inv;
                    }
                }
            }
            DBuf<float> d_c16(0, h_conv.size()), d_a16(0, h_ab.size());
            DBuf<float> d_or16(0, (size_t) rows16 * s.out_cols()), d_ot16(0, (size_t) rows16 * s.out_cols());
            d_c16.up(h_conv); d_a16.up(h_ab); d_sr.up(h_st); d_st.up(h_st);
            m5::gdp_gram(d_c16.p, s.conv_cols(), d_a16.p, ld_ab, rows16, s, st);
            m5::gdp_scan_prompt_tp2(d_c16.p, d_a16.p, ld_ab, d_sr.p, d_sr.p, rows16, s, d_or16.p, st);
            m5::gdp_scan_tc_tp2(d_c16.p, d_a16.p, ld_ab, d_st.p, d_st.p, rows16, s, d_ot16.p, st, d_scr.p, 64ull << 20);
            CK(cudaStreamSynchronize(st));
            const auto or16 = d_or16.down(), ot16 = d_ot16.down(), sr16 = d_sr.down(), st16 = d_st.down();
            double ocos16 = 0, orel16 = 0, scos16 = 0, srel16 = 0;
            check_rel(or16, ot16, ocos16, orel16);
            check_rel(sr16, st16, scos16, srel16);
            expect(!any_nonfinite(ot16) && !any_nonfinite(st16) && ocos16 >= 0.999 && scos16 >= 0.999,
                   "gdp_scan_tc_tp2 correlated+subnormal+64MiB_strip R=16384 (out cos=%.6f rel=%.2e st cos=%.6f rel=%.2e)",
                   ocos16, orel16, scos16, srel16);
        }
    }
    // Microbench at rows=16384, heads=12, n=3
    {
        m5::GdpShape s{12, 3, 4};
        const int rows = 16384;
        const int64_t ld_ab = (int64_t) s.heads * (1 + 3 + s.rec_n());
        const size_t st_sz = (size_t) s.heads * m5::kGdpV * m5::kGdpK;
        std::vector<float> h_conv, h_ab, h_st;
        make_inputs(s.heads, rows, 0.85f, 0.999f, h_conv, h_ab, h_st, ld_ab);
        DBuf<float> d_conv(0, h_conv.size()), d_ab(0, h_ab.size()), d_st0(0, st_sz), d_st(0, st_sz);
        DBuf<float> d_out(0, (size_t) rows * s.out_cols());
        d_conv.up(h_conv);
        d_ab.up(h_ab);
        d_st0.up(h_st);
        m5::gdp_gram(d_conv.p, s.conv_cols(), d_ab.p, ld_ab, rows, s, st);
        auto bench = [&](auto fn, int iters) {
            for (int i = 0; i < 3; ++i) fn();
            CK(cudaStreamSynchronize(st));
            cudaEvent_t e0, e1;
            CK(cudaEventCreate(&e0));
            CK(cudaEventCreate(&e1));
            CK(cudaEventRecord(e0, st));
            for (int i = 0; i < iters; ++i) fn();
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            float ms = 0.f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            CK(cudaEventDestroy(e0));
            CK(cudaEventDestroy(e1));
            return ms / iters;
        };
        const float ms_ref = bench([&] {
            m5::gdp_scan_prompt_tp2(d_conv.p, d_ab.p, ld_ab, d_st0.p, d_st.p, rows, s, d_out.p, st);
        }, 15);
        DBuf<uint8_t> d_scr_b(0, 256ull << 20);
        const float ms_tc = bench([&] {
            m5::gdp_scan_tc_tp2(d_conv.p, d_ab.p, ld_ab, d_st0.p, d_st.p, rows, s, d_out.p, st, d_scr_b.p, 256ull << 20);
        }, 15);
        std::printf("BENCH gdp_scan_tc_tp2 (R=16384 H=12 N=3): ref=%.3f ms tc=%.3f ms (%.2fx, %.1f vs %.1f ms/32L)\n",
                    ms_ref, ms_tc, ms_ref / ms_tc, ms_ref * 32.f, ms_tc * 32.f);
    }
    CK(cudaStreamDestroy(st));
}

// ---- Test 6: fused out_mxfp8, BF16 streams (1-step + 40-step), & moe_sort parity/microbench -------------------------
void test_pf_turbo_and_moe_sort() {
    CK(cudaSetDevice(0));
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    Rng rng{0x2468ace013579bdfull};
    auto bench = [&](auto fn, int iters) {
        for (int i = 0; i < 5; ++i) fn();
        CK(cudaStreamSynchronize(st));
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        CK(cudaEventRecord(e0, st));
        for (int i = 0; i < iters; ++i) fn();
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float ms = 0.f;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        CK(cudaEventDestroy(e0));
        CK(cudaEventDestroy(e1));
        return ms / iters;
    };
    auto make_fp8_halves = [&](int rows, int W, std::vector<uint8_t>& lc, std::vector<uint8_t>& ls,
                               std::vector<uint8_t>& hc, std::vector<uint8_t>& hs) {
        const int h = W / 2, hs_n = h / 32;
        lc.resize((size_t) rows * h);
        hc.resize((size_t) rows * h);
        ls.resize((size_t) rows * hs_n * 2);
        hs.resize((size_t) rows * hs_n * 2);
        for (auto& v : lc) v = (uint8_t) ((int8_t) ((int) (rng.next() % 255u) - 127));
        for (auto& v : hc) v = (uint8_t) ((int8_t) ((int) (rng.next() % 255u) - 127));
        auto* ls16 = reinterpret_cast<uint16_t*>(ls.data());
        auto* hs16 = reinterpret_cast<uint16_t*>(hs.data());
        for (size_t i = 0; i < (size_t) rows * hs_n; ++i) {
            ls16[i] = __bfloat16_as_ushort(__float2bfloat16_rn(rng.uni(0.002f, 0.02f)));
            hs16[i] = __bfloat16_as_ushort(__float2bfloat16_rn(rng.uni(0.002f, 0.02f)));
        }
    };
    constexpr int W = 3072, kWide = 5632;   // kWide: the 5632-wide release's rows (the rows kernels' 6 values a thread)
    constexpr float kEps = 1e-5f, kMaxForget = 0.25f;
    std::vector<float> h_w(m5::kStreams), h_ret(m5::kStreams), h_log(m5::kStreams), h_norm(kWide);
    for (int s = 0; s < m5::kStreams; ++s) {
        h_w[s] = rng.uni(-0.5f, 0.5f);
        h_ret[s] = rng.uni(-1.0f, 1.0f);
        h_log[s] = rng.uni(-0.5f, 0.5f);
    }
    for (float& v : h_norm) v = rng.uni(0.5f, 1.5f);
    DBuf<float> d_w(0, m5::kStreams), d_ret(0, m5::kStreams), d_log(0, m5::kStreams), d_norm(0, kWide);
    d_w.up(h_w); d_ret.up(h_ret); d_log.up(h_log); d_norm.up(h_norm);

    // 6A: FP32 step_fp8_rows_v4 (rows kernel when wide) with out_mxfp8 vs stream_step_fp8_halves + quantize_tokens (0
    // byte diffs, the streams the same bits)
    for (const int Wr : {W, kWide})
    for (int rows : {1, 17, 2048, 4096}) {
        const int W = Wr;
        const size_t st_n = (size_t) rows * m5::kStreams * W;
        const size_t act_b = basalt::prefill::mxfp8::act_bytes(rows, W);
        const size_t sc_off = mxfp8_scale_off(rows, W);
        std::vector<float> h_s(st_n);
        for (float& v : h_s) v = rng.uni(-1.0f, 1.0f);
        std::vector<uint8_t> lc, ls, hc, hs;
        make_fp8_halves(rows, W, lc, ls, hc, hs);
        DBuf<float> ds_ref(0, st_n), ds_fus(0, st_n), dy_ref(0, (size_t) rows * W);
        DBuf<uint8_t> dlc(0, lc.size()), dls(0, ls.size()), dhc(0, hc.size()), dhs(0, hs.size());
        DBuf<uint8_t> d_ar(0, act_b), d_af(0, act_b);
        ds_ref.up(h_s); ds_fus.up(h_s); dlc.up(lc); dls.up(ls); dhc.up(hc); dhs.up(hs);
        m5::StreamRead rd{d_log.p, d_norm.p, dy_ref.p, nullptr, nullptr, nullptr};
        m5::stream_step_fp8_halves(ds_ref.p, dlc.p, dls.p, dhc.p, dhs.p, d_w.p, d_ret.p, kMaxForget, &rd, 1, kEps,
                                   rows, W, st);
        basalt::prefill::mxfp8::quantize_tokens(dy_ref.p, rows, W, W, d_ar.p, st);
        DBuf<float> dy_pf(0, (size_t) rows * W);
        m5::PfStreamRead prd{{d_log.p, d_norm.p, dy_pf.p, nullptr, nullptr, nullptr}, d_af.p};
        m5::stream_step_fp8_halves_pf(ds_fus.p, dlc.p, dls.p, dhc.p, dhs.p, d_w.p, d_ret.p, kMaxForget, &prd, 1, kEps,
                                      rows, W, st);
        CK(cudaStreamSynchronize(st));
        const bool same_streams = ds_ref.down() == ds_fus.down();
        const auto ar = d_ar.down(), af = d_af.down();
        const size_t cd = byte_diffs(ar.data(), af.data(), (size_t) rows * W);
        const size_t sd = byte_diffs(ar.data() + sc_off, af.data() + sc_off, (size_t) rows * (W / 32));
        if (cd != 0 || sd != 0) {
            const auto yr = dy_ref.down(), yp = dy_pf.down();
            const size_t yd = byte_diffs(yr.data(), yp.data(), yr.size() * 4);
            std::printf("  DIAG R=%d: y_byte_diffs=%zu\n", rows, yd);
            for (size_t idx = 0; idx < yr.size(); ++idx) {
                if (std::memcmp(&yr[idx], &yp[idx], 4) != 0) {
                    std::printf("  DIAG y[%zu] ref=%.9g pf=%.9g diff=%.3e\n", idx, yr[idx], yp[idx], yr[idx] - yp[idx]);
                    break;
                }
            }
            for (size_t idx = 0; idx < (size_t) rows * W; ++idx) {
                if (ar[idx] != af[idx]) {
                    std::printf("  DIAG code[%zu] ref=%02x pf=%02x yr=%.9g yp=%.9g\n", idx, ar[idx], af[idx], yr[idx], yp[idx]);
                    break;
                }
            }
        }
        expect(cd == 0 && sd == 0 && same_streams, "step_fp8_rows_v4 out_mxfp8 R=%d W=%d (code_diff=%zu scale_diff=%zu, "
               "streams the same %d)", rows, W, cd, sd, (int) same_streams);
    }

    // 6B: Microbench FP32 step + quantize_tokens vs fused out_mxfp8
    for (int rows : {2048, 16384}) {
        const size_t st_n = (size_t) rows * m5::kStreams * W;
        const size_t act_b = basalt::prefill::mxfp8::act_bytes(rows, W);
        const int h = W / 2, hs_n = h / 32;
        DBuf<float> ds_f32(0, st_n), dy(0, (size_t) rows * W);
        DBuf<uint8_t> dlc(0, (size_t) rows * h), dls(0, (size_t) rows * hs_n * 2);
        DBuf<uint8_t> dhc(0, (size_t) rows * h), dhs(0, (size_t) rows * hs_n * 2), d_act(0, act_b);
        m5::StreamRead r_f32{d_log.p, d_norm.p, dy.p, nullptr, nullptr, nullptr};
        m5::PfStreamRead r_pf{{d_log.p, d_norm.p, nullptr, nullptr, nullptr, nullptr}, d_act.p};
        const float ms_ref = bench([&] {
            m5::stream_step_fp8_halves(ds_f32.p, dlc.p, dls.p, dhc.p, dhs.p, d_w.p, d_ret.p, kMaxForget, &r_f32, 1,
                                       kEps, rows, W, st);
            basalt::prefill::mxfp8::quantize_tokens(dy.p, rows, W, W, d_act.p, st);
        }, 20);
        const float ms_pf = bench([&] {
            m5::stream_step_fp8_halves_pf(ds_f32.p, dlc.p, dls.p, dhc.p, dhs.p, d_w.p, d_ret.p, kMaxForget,
                                          &r_pf, 1, kEps, rows, W, st);
        }, 20);
        std::printf("BENCH step_fp8+mxfp8 (R=%d W=%d): f32+q=%.3f ms f32_fused=%.3f ms (%.2fx)\n", rows, W, ms_ref,
                    ms_pf, ms_ref / ms_pf);
    }

    // 6D: moe_sort exact stable parity + microbench at R=16384, k=10, n_expert=512
    {
        constexpr int R = 16384, K = 10, NE = 512, P = R * K;
        std::vector<int32_t> h_ids(P), ref_bounds(NE + 1, 0), ref_tok, ref_dst, ref_exp;
        for (int i = 0; i < P; ++i) h_ids[i] = (i % 5 == 0) ? -1 : (int32_t) (rng.next() % NE);
        std::vector<int> cnt(NE, 0);
        for (int id : h_ids) if (id >= 0) ++cnt[id];
        for (int e = 0; e < NE; ++e) ref_bounds[e + 1] = ref_bounds[e] + cnt[e];
        const int valid = ref_bounds[NE];
        ref_tok.resize(valid); ref_dst.resize(valid); ref_exp.resize(valid);
        std::vector<int> cur(ref_bounds.begin(), ref_bounds.begin() + NE);
        for (int i = 0; i < P; ++i) if (h_ids[i] >= 0) { const int at = cur[h_ids[i]]++; ref_tok[at] = i / K; ref_dst[at] = i; ref_exp[at] = h_ids[i]; }
        DBuf<int32_t> d_ids(0, P), d_bounds(0, NE + 1), d_tok(0, P), d_dst(0, P), d_exp(0, P);
        DBuf<uint8_t> d_scr(0, bk::moe_sort_scratch(P, NE));
        d_ids.up(h_ids);
        bk::moe_sort(d_ids.p, R, K, NE, d_scr.p, d_bounds.p, d_tok.p, d_dst.p, d_exp.p, st);
        CK(cudaStreamSynchronize(st));
        const auto gb = d_bounds.down(), gt = d_tok.down(valid), gd = d_dst.down(valid), ge = d_exp.down(valid);
        expect(gb == ref_bounds && gt == ref_tok && gd == ref_dst && ge == ref_exp,
               "moe_sort exact stable R=%d K=%d NE=%d (valid=%d)", R, K, NE, valid);
        const float ms = bench([&] { bk::moe_sort(d_ids.p, R, K, NE, d_scr.p, d_bounds.p, d_tok.p, d_dst.p, d_exp.p, st); }, 50);
        std::printf("BENCH moe_sort (R=%d K=%d NE=%d): %.3f ms (%.1f us)\n", R, K, NE, ms, ms * 1000.f);
    }
    // 6E: sdsa_pass_rows split-pass bit-exactness (both H=16 coupled and H=8 decoupled wave trimming)
    {
        constexpr int kLimit = 2048, kR = kLimit + 1, kKeys = 4096, kTop = 2048;
        const float scale = 1.0f / std::sqrt((float) m5::kSdsaHeadDim);
        std::vector<float> hkv((size_t) kKeys * m5::kSdsaHeadDim);
        for (float& v : hkv) v = rng.uni(-2.f, 2.f);
        std::vector<int32_t> hpos_all(kKeys), hpos_q(kR, kKeys - 1), hsel((size_t) kR * kTop);
        for (int i = 0; i < kKeys; ++i) hpos_all[i] = i;
        for (int r = 0; r < kR; ++r)
            for (int j = 0; j < kTop; ++j) hsel[(size_t) r * kTop + j] = 2 * j + ((r + j) & 1);
        DBuf<float> dkv_in(0, hkv.size()); dkv_in.up(hkv);
        DBuf<int32_t> dpos_all(0, kKeys), dpos_q(0, kR), dsel(0, hsel.size());
        dpos_all.up(hpos_all); dpos_q.up(hpos_q); dsel.up(hsel);
        DBuf<uint8_t> dcache(0, (size_t) kKeys * m5::kv_row_bytes(m5::KvFmt::Int8));
        m5::SdsaCache sc{dcache.p, nullptr, m5::KvFmt::Int8, 0};
        m5::kv_store(dkv_in.p, dkv_in.p, m5::kSdsaHeadDim, dpos_all.p, kKeys, sc, st);
        for (int H : {8, 16}) {
            const int pass = m5::sdsa_pass_rows(kLimit, st, H, m5::KvFmt::Int8, H == 8);
            expect(pass > 0 && pass <= kLimit, "sdsa_pass_rows(H=%d) in (0, %d] (got %d)", H, kLimit, pass);
            const int64_t width = (int64_t) H * m5::kSdsaHeadDim, ld_q = width + 2 * m5::kSdsaHeadDim;
            std::vector<float> hq((size_t) kR * ld_q);
            for (float& v : hq) v = rng.uni(-1.5f, 1.5f);
            DBuf<float> dq(0, hq.size()), dst(0, (size_t) kR * width); dq.up(hq);
            auto run = [&](int step) {
                CK(cudaMemsetAsync(dst.p, 0, (size_t) kR * width * 4, st));
                for (int r = 0; r < kR; r += step)
                    m5::sdsa_attend_rows(dq.p + r * ld_q, ld_q, dpos_q.p + r, dsel.p + (size_t) r * kTop,
                                         std::min(step, kR - r), H, kTop, scale, sc, dst.p + (size_t) r * width, st);
                CK(cudaStreamSynchronize(st));
                return dst.down();
            };
            const auto ref = run(kLimit), got = run(pass);
            expect(std::memcmp(got.data(), ref.data(), ref.size() * 4) == 0, "sdsa_pass_rows split bit-exact (H=%d)", H);
        }
    }
    CK(cudaStreamDestroy(st));
}

#include "prefill_tp2_ops_test_sp.inc"

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) { std::printf("SKIP mistral5_prefill_tp2_ops_test: no CUDA device\n"); return 77; }
    test_gdp_scan_prompt_tp2(); test_tp_sliced_fp8_halves(); test_gdp_conv_prep_gram_prompt();
    test_gdp_gate_norm_mxfp8(); test_gdp_scan_tc_tp2(); test_pf_turbo_and_moe_sort(); test_stream_step_sp_pf(); test_sp_exchange();
    test_sp_multipass(); test_idx_prepare_pack_unpack(); test_sp_deferred();
    std::printf("mistral5_prefill_tp2_ops_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail > 0 ? 1 : (ndev < 2 ? 77 : 0);
}
