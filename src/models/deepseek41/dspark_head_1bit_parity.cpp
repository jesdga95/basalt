// src/models/deepseek41/dspark_head_1bit_parity.cpp - GPU parity and microbench for the 1-bit RMS-scaled DSpark head,
// Q8_0 Markov screening, exact BF16 candidate rescoring, and greedy/stochastic candidate draw.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "models/deepseek41/dspark_head_1bit.hpp"
#include "models/deepseek41/dspark_kernels.hpp"
#include "models/deepseek41/kernels/test_util.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace basalt::models::deepseek41;
using dstest::check;
using dstest::Dev;

namespace {

int g_failures = 0;

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

float fp16_to_f32(uint16_t h) {
    const uint32_t e = (h >> 10) & 31u, m = h & 1023u, sign = (uint32_t) (h >> 15) << 31;
    uint32_t bits = sign;
    if (e) bits |= ((e + 112u) << 23) | (m << 13);
    else if (m) {
        int k = 0;
        uint32_t mm = m;
        while (!(mm & 1024u)) { mm <<= 1; ++k; }
        bits |= ((uint32_t) (113 - k) << 23) | ((mm & 1023u) << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

std::vector<float> dequant_q8_1(const std::vector<uint8_t>& q, size_t n) {
    std::vector<float> out(n);
    for (size_t b = 0; b < n / 32; ++b) {
        const uint8_t* blk = &q[b * 36];
        const float d = fp16_to_f32((uint16_t) (blk[0] | (blk[1] << 8)));
        for (int i = 0; i < 32; ++i) out[b * 32 + i] = d * (float) (int8_t) blk[4 + i];
    }
    return out;
}

std::vector<float> dequant_q8_0(const std::vector<uint8_t>& q, size_t n) {
    std::vector<float> out(n);
    for (size_t b = 0; b < n / 32; ++b) {
        const uint8_t* blk = &q[b * 34];
        const float d = fp16_to_f32((uint16_t) (blk[0] | (blk[1] << 8)));
        for (int i = 0; i < 32; ++i) out[b * 32 + i] = d * (float) (int8_t) blk[2 + i];
    }
    return out;
}

uint64_t fnv1a_f32(const float* p, size_t n) {
    const auto* b = reinterpret_cast<const uint8_t*>(p);
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n * sizeof(float); ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

struct ErrDetail {
    double rms_rel = 0.0;
    double max_abs = 0.0;
    double max_rel = 0.0;
};

ErrDetail compare_fp64(const std::vector<float>& got, const std::vector<double>& ref, double floor_den) {
    double se = 0.0, sr = 0.0;
    ErrDetail e;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = std::fabs((double) got[i] - ref[i]);
        se += d * d;
        sr += ref[i] * ref[i];
        if (d > e.max_abs) e.max_abs = d;
        const double r = d / std::max(std::fabs(ref[i]), floor_den);
        if (r > e.max_rel) e.max_rel = r;
    }
    e.rms_rel = std::sqrt(se / std::max(sr, 1e-30));
    return e;
}

float host_philox_draft(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = (uint64_t) 0x9E3779B9u * c0;
        const uint64_t p1 = (uint64_t) 0xBB67AE85u * c2;
        const uint32_t n0 = (uint32_t) (p1 >> 32) ^ c1 ^ (uint32_t) r;
        const uint32_t n1 = (uint32_t) p1;
        const uint32_t n2 = (uint32_t) (p0 >> 32) ^ c3 ^ 1u;
        const uint32_t n3 = (uint32_t) p0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
    }
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}

struct RefDraw {
    int32_t pick = 0;
    std::vector<int32_t> q_ids;
    std::vector<float> q_p;
};

RefDraw cpu_sample_ref(const std::vector<double>& row, const DsparkDrawMeta& m, int step_i) {
    const int V = (int) row.size();
    int k = (m.top_k > 0 && m.top_k < kDsparkQMax) ? (int) m.top_k : kDsparkQMax;
    if (k > V) k = V;
    if (k < 1) k = 1;
    std::vector<std::pair<float, int32_t>> items;
    items.reserve((size_t) V);
    for (int v = 0; v < V; ++v) {
        const float fv = (float) row[(size_t) v];
        if (fv > -std::numeric_limits<float>::infinity()) items.push_back({fv, v});
    }
    auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    };
    const int n_valid = std::min(k, (int) items.size());
    if (n_valid > 0) std::partial_sort(items.begin(), items.begin() + n_valid, items.end(), cmp);
    RefDraw out;
    out.q_ids.assign(kDsparkQMax, -1);
    out.q_p.assign(kDsparkQMax, 0.0f);
    if (n_valid == 0) {
        out.pick = 0;
        out.q_ids[0] = 0;
        out.q_p[0] = 1.0f;
        return out;
    }
    if (!(m.temperature > 0.0f)) {
        out.pick = items[0].second;
        out.q_ids[0] = items[0].second;
        out.q_p[0] = 1.0f;
        return out;
    }
    int n_keep = n_valid;
    const float mx = items[0].first;
    if (m.top_p < 1.0f && n_keep > 1) {
        std::vector<double> ex((size_t) n_keep);
        double sum = 0.0;
        for (int i = 0; i < n_keep; ++i) {
            ex[(size_t) i] = std::exp((double) items[(size_t) i].first - (double) mx);
            sum += ex[(size_t) i];
        }
        int cut = n_keep;
        double cum = 0.0;
        for (int i = 0; i < n_keep; ++i) {
            cum += ex[(size_t) i] / sum;
            if (cum >= (double) m.top_p) { cut = i + 1; break; }
        }
        const int mk = m.min_keep > 1 ? (int) m.min_keep : 1;
        if (cut < mk) cut = std::min(mk, n_keep);
        if (cut < n_keep) n_keep = cut;
    }
    if (m.min_p > 0.0f && n_keep > 1) {
        const float thresh = mx + std::log(m.min_p);
        for (int i = 1; i < n_keep; ++i) {
            if (items[(size_t) i].first < thresh) { n_keep = i; break; }
        }
    }
    const float inv_t = 1.0f / m.temperature;
    std::vector<float> sc((size_t) n_keep);
    for (int i = 0; i < n_keep; ++i) sc[(size_t) i] = inv_t != 1.0f ? items[(size_t) i].first * inv_t : items[(size_t) i].first;
    const float smx = sc[0];
    std::vector<double> ex((size_t) n_keep);
    double sum = 0.0;
    for (int i = 0; i < n_keep; ++i) {
        ex[(size_t) i] = std::exp((double) sc[(size_t) i] - (double) smx);
        sum += ex[(size_t) i];
    }
    for (int i = 0; i < n_keep; ++i) {
        ex[(size_t) i] = sum > 0.0 ? ex[(size_t) i] / sum : (i == 0 ? 1.0 : 0.0);
        out.q_ids[(size_t) i] = items[(size_t) i].second;
        out.q_p[(size_t) i] = (float) ex[(size_t) i];
    }
    const float u = host_philox_draft(m.seed, (uint64_t) (m.pos + 1 + step_i));
    double cum = 0.0;
    int pi = n_keep - 1;
    for (int i = 0; i < n_keep; ++i) {
        cum += ex[(size_t) i];
        if ((double) u < cum) { pi = i; break; }
    }
    out.pick = items[(size_t) pi].second;
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    bool run_bench = true;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--no-bench") == 0) run_bench = false;

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    cudaStream_t qs = nullptr;
    check(cudaStreamCreate(&qs), "stream");

    constexpr int kN = kDsparkHead1BitNIn;  // 5120
    constexpr int kV = 1024;
    constexpr int kMR = 256;

    // ---- 1. 1-bit proxy pack & score vs FP64 CPU reference across ncols in {1..8, 9, 16, 20, 40}
    std::vector<uint16_t> h_w((size_t) kV * kN);
    for (uint16_t& v : h_w) v = f32_to_bf16(0.04f * nd(rng));
    std::vector<float> h_x((size_t) kDsparkHead1BitMaxCols * kN);
    for (float& v : h_x) v = nd(rng);

    Dev<uint16_t> d_w(h_w);
    Dev<uint8_t> d_proxy(dspark_head_1bit_bytes(kN, kV));
    Dev<float> d_x(h_x), d_y((size_t) kDsparkHead1BitMaxCols * kV);
    check(cudaMemset(d_y.p, 0, d_y.n * sizeof(float)), "zero d_y");
    Dev<uint8_t> d_xq(basalt::kernels::native_q8_1_bytes(kN, kDsparkHead1BitMaxCols));

    dspark_head_1bit_pack(d_w.p, kN, kV, d_proxy.p, qs);
    basalt::kernels::native_quantize_q8_1(d_x.p, d_xq.p, kN, kDsparkHead1BitMaxCols, qs);
    check(cudaStreamSynchronize(qs), "pack+q8");

    const std::vector<float> x_dq = dequant_q8_1(d_xq.down(), h_x.size());
    std::vector<double> row_rms(kV, 0.0);
    std::vector<int8_t> w_sign((size_t) kV * kN);
    for (int r = 0; r < kV; ++r) {
        double sq = 0.0;
        for (int j = 0; j < kN; ++j) {
            const uint16_t b = h_w[(size_t) r * kN + j];
            const double f = bf16_to_f32(b);
            sq += f * f;
            w_sign[(size_t) r * kN + j] = (b & 0x8000u) ? -1 : 1;
        }
        row_rms[(size_t) r] = std::sqrt(sq / (double) kN);
    }

    // Reference solo hashes per column (width invariance check)
    std::vector<uint64_t> solo_hash(kDsparkHead1BitMaxCols, 0);
    for (int c = 0; c < kDsparkHead1BitMaxCols; ++c) {
        dspark_head_1bit_score(d_proxy.p, d_xq.p + (size_t) c * basalt::kernels::native_q8_1_bytes(kN, 1), d_y.p, kN,
                               kV, 1, qs);
        check(cudaStreamSynchronize(qs), "score solo");
        const auto got = d_y.down();
        solo_hash[(size_t) c] = fnv1a_f32(got.data(), kV);
    }

    for (int nc : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 20, 40}) {
        check(cudaMemsetAsync(d_y.p, 0, (size_t) nc * kV * sizeof(float), qs), "zero y");
        dspark_head_1bit_score(d_proxy.p, d_xq.p, d_y.p, kN, kV, nc, qs);
        check(cudaStreamSynchronize(qs), "score nc");
        const auto got_all = d_y.down();
        std::vector<float> got(got_all.begin(), got_all.begin() + (size_t) nc * kV);
        std::vector<double> ref((size_t) nc * kV, 0.0);
        for (int c = 0; c < nc; ++c) {
            for (int r = 0; r < kV; ++r) {
                double s = 0.0;
                for (int j = 0; j < kN; ++j)
                    s += (double) w_sign[(size_t) r * kN + j] * (double) x_dq[(size_t) c * kN + j];
                ref[(size_t) c * kV + r] = row_rms[(size_t) r] * s;
            }
        }
        const ErrDetail e = compare_fp64(got, ref, 1e-2);
        bool width_bit = true;
        for (int c = 0; c < nc; ++c) width_bit = width_bit && fnv1a_f32(got.data() + (size_t) c * kV, kV) == solo_hash[(size_t) c];
        const bool ok = e.rms_rel < 2e-5 && e.max_rel < 1e-3 && width_bit;
        if (!ok) ++g_failures;
        std::printf("1bit_score nc=%2d   rms_rel %.2e max_abs %.2e max_rel(floor=1e-2) %.2e width=%s fnv=%016llx  %s\n",
                    nc, e.rms_rel, e.max_abs, e.max_rel, width_bit ? "bit" : "DIFF",
                    (unsigned long long) fnv1a_f32(got.data(), (size_t) nc * kV), ok ? "ok" : "FAIL");
    }

    // ---- 2. Mapped host w1 gather + conf + Q8_0 Markov + exact BF16 rescore (greedy, stochastic, radix cap, CUDA graph)
    constexpr int kS = 4;
    constexpr int kSteps = 2;
    std::vector<uint16_t> h_w1((size_t) kV * kMR), h_w2((size_t) kV * kMR);
    for (uint16_t& v : h_w1) v = f32_to_bf16(0.5f * nd(rng));
    for (uint16_t& v : h_w2) v = f32_to_bf16(0.15f * nd(rng));
    std::vector<uint8_t> h_w2_q8((size_t) basalt::core::conv_out_bytes(basalt::core::Conv::Bf16ToQ8_0, h_w2.size() * 2));
    basalt::core::quantize_bf16_q8_0(h_w2.data(), h_w2.size(), h_w2_q8.data());
    const std::vector<float> w2_dq = dequant_q8_0(h_w2_q8, h_w2.size());

    // Allocate pinned mapped host w1 (same path as production DSparkDrafter)
    uint16_t *h_w1_pin = nullptr, *d_w1_mapped = nullptr;
    check(cudaHostAlloc((void**) &h_w1_pin, h_w1.size() * 2, cudaHostAllocPortable | cudaHostAllocMapped), "pin w1");
    check(cudaHostGetDevicePointer((void**) &d_w1_mapped, h_w1_pin, 0), "devptr w1");
    std::memcpy(h_w1_pin, h_w1.data(), h_w1.size() * 2);

    std::vector<float> h_cw(kN + kMR), h_hcout((size_t) kS * 5 * kN);
    for (float& v : h_cw) v = 0.03f * nd(rng);
    for (float& v : h_hcout) v = nd(rng);
    std::vector<int32_t> h_tok((size_t) kS * 6, 0);
    for (int s = 0; s < kS; ++s) h_tok[(size_t) s * 6] = 7 + s * 19;

    Dev<uint8_t> d_w2q(h_w2_q8);
    Dev<float> d_cw(h_cw), d_hc(h_hcout), d_chp((size_t) kS * 5 * kMR), d_conf((size_t) kS * 5);
    Dev<float> d_w1_f32((size_t) kS * kMR), d_col((size_t) kS * kV);
    check(cudaMemset(d_conf.p, 0, d_conf.n * sizeof(float)), "zero conf");
    check(cudaMemset(d_col.p, 0, d_col.n * sizeof(float)), "zero col");
    Dev<uint8_t> d_w1_q8(dspark_markov_w1_q8_bytes(kS));
    Dev<uint8_t> d_sws(dspark_head_screen_workspace_bytes()), d_mws(dspark_markov_workspace_bytes());
    check(cudaMemset(d_sws.p, 0, d_sws.n), "zero sws");
    check(cudaMemset(d_mws.p, 0, d_mws.n), "zero mws");

    // 2a. Verify gather_conf (w1_f32 bitwise, dconf vs FP64) + Q8_0 full-vocab Markov (greedy & bias)
    {
        Dev<int32_t> d_tok(h_tok);
        dspark_conf_h(d_cw.p, d_hc.p, 5, kSteps, kN, kS, 5, d_chp.p, qs);
        dspark_markov_gather_conf(d_w1_mapped, d_cw.p + kN, d_chp.p, d_tok.p, 6, 0, kS, 5, d_w1_f32.p, d_w1_q8.p,
                                  d_conf.p, qs);
        check(cudaStreamSynchronize(qs), "gather_conf");
        const auto got_w1 = d_w1_f32.down();
        const auto got_cf = d_conf.down();
        bool gok = true;
        for (int s = 0; s < kS; ++s) {
            const int prev = h_tok[(size_t) s * 6];
            double cs = 0.0;
            for (int j = 0; j < kN; ++j) cs += (double) h_cw[j] * (double) h_hcout[(size_t) s * 5 * kN + j];
            for (int r = 0; r < kMR; ++r) {
                const float ref_v = bf16_to_f32(h_w1[(size_t) prev * kMR + r]);
                if (std::memcmp(&got_w1[(size_t) s * kMR + r], &ref_v, 4) != 0) gok = false;
                cs += (double) h_cw[kN + r] * (double) ref_v;
            }
            const double ref_cf = 1.0 / (1.0 + std::exp(-cs));
            if (std::fabs((double) got_cf[(size_t) s * 5] - ref_cf) > 1e-5) gok = false;
        }
        std::printf("%-20s %s\n", "gather_conf mapped", gok ? "ok" : "FAIL");
        if (!gok) ++g_failures;

        // Q8_0 full-vocab bias & greedy (non-BF16 fallback path), including exact ties & odd vocab 1003
        const std::vector<float> w1_q8_dq = dequant_q8_1(d_w1_q8.down(), (size_t) kS * kMR);
        std::vector<float> h_log((size_t) kS * kSteps * kV);
        for (float& v : h_log) v = nd(rng);
        for (int idx : {11, 259, 777, 1002}) h_log[(size_t) 2 * kSteps * kV + idx] = 120.0f;  // ties on slot 2
        Dev<float> d_log(h_log);
        for (int tv : {kV, 1003, 3}) {
            Dev<int32_t> d_t1(h_tok), d_t4(h_tok);
            dspark_markov_bias_q8_0(d_w2q.p, d_w1_q8.p, d_log.p, tv, kS, kSteps, 0, d_col.p, qs);
            dspark_markov_step_greedy_q8_0(d_w2q.p, d_w1_q8.p, d_log.p, d_t4.p, 6, 0, tv, kS, kSteps, d_mws.p, qs);
            dspark_markov_step_greedy_q8_0(d_w2q.p, d_w1_q8.p, d_log.p, d_t1.p, 6, 0, tv, 1, kSteps, d_mws.p, qs);
            check(cudaStreamSynchronize(qs), "q80 fallback");
            const auto got_c = d_col.down();
            const auto got_t4 = d_t4.down();
            const auto got_t1 = d_t1.down();
            bool qok = got_t1[1] == got_t4[1];
            double max_e = 0.0;
            for (int s = 0; s < kS; ++s) {
                int best_i = 0;
                float best_v = -std::numeric_limits<float>::infinity();
                for (int v = 0; v < tv; ++v) {
                    double dot = h_log[(size_t) s * kSteps * tv + v];
                    for (int r = 0; r < kMR; ++r)
                        dot += (double) w2_dq[(size_t) v * kMR + r] * (double) w1_q8_dq[(size_t) s * kMR + r];
                    const float gv = got_c[(size_t) s * tv + v];
                    max_e = std::max(max_e, std::fabs((double) gv - dot));
                    if (gv > best_v || (gv == best_v && v < best_i)) { best_v = gv; best_i = v; }
                }
                if (got_t4[(size_t) s * 6 + 1] != best_i) qok = false;
            }
            qok = qok && max_e < 1e-4;
            if (!qok) ++g_failures;
            std::printf("q80_markov V=%-4d    max_abs %.2e  %s\n", tv, max_e, qok ? "ok" : "FAIL");
        }
    }

    // ---- 3. Full end-to-end 1-bit -> screen -> exact BF16 rescore + pick (greedy, stochastic, radix cap, CUDA graph)
    // Plant strong signal rows so true exact top-1 / top-64 is unambiguous and also exercise radix cap (> 256 / > 512)
    {
        // Build peaked W (strong alignment on known tokens) + flat logits test (exercises radix select > 256 & > 512)
        std::vector<uint16_t> w_sig = h_w;
        // Make row 137 aligned with x[0], row 512 aligned with x[1], row 888 aligned with x[2], row 42 aligned with x[3]
        const int planted[4] = {137, 512, 888, 42};
        for (int s = 0; s < 4; ++s) {
            for (int j = 0; j < kN; ++j)
                w_sig[(size_t) planted[s] * kN + j] = f32_to_bf16(0.08f * h_x[(size_t) (s * kSteps) * kN + j]);
        }
        Dev<uint16_t> d_wsig(w_sig);
        dspark_head_1bit_pack(d_wsig.p, kN, kV, d_proxy.p, qs);

        // Compute exact FP64 reference total scores for step 0 across S=4 slots
        std::vector<std::vector<double>> exact_scores(kS, std::vector<double>(kV, 0.0));
        for (int s = 0; s < kS; ++s) {
            const int prev = h_tok[(size_t) s * 6];
            for (int v = 0; v < kV; ++v) {
                double dot = 0.0;
                for (int j = 0; j < kN; ++j)
                    dot += (double) bf16_to_f32(w_sig[(size_t) v * kN + j]) *
                           (double) x_dq[(size_t) (s * kSteps) * kN + j];
                for (int r = 0; r < kMR; ++r)
                    dot += (double) w2_dq[(size_t) v * kMR + r] * (double) bf16_to_f32(h_w1[(size_t) prev * kMR + r]);
                exact_scores[(size_t) s][(size_t) v] = dot;
            }
        }

        // Capture full greedy pipeline into CUDA graph and replay twice
        Dev<int32_t> d_tok_g(h_tok);
        cudaGraph_t gg = nullptr;
        cudaGraphExec_t gge = nullptr;
        check(cudaStreamBeginCapture(qs, cudaStreamCaptureModeThreadLocal), "greedy cap begin");
        dspark_head_1bit_score(d_proxy.p, d_xq.p, d_y.p, kN, kV, kS * kSteps, qs);
        dspark_markov_gather_conf(d_w1_mapped, d_cw.p + kN, d_chp.p, d_tok_g.p, 6, 0, kS, 5, d_w1_f32.p, d_w1_q8.p,
                                  d_conf.p, qs);
        dspark_markov_screen_q8_0(d_w2q.p, d_w1_q8.p, d_y.p, kV, kS, kSteps, 0, false, d_col.p, d_sws.p, qs);
        dspark_head_rescore_pick(d_wsig.p, d_xq.p, d_w2q.p, d_w1_f32.p, d_col.p, kN, kV, kS, kSteps, 0, false, nullptr,
                                 d_tok_g.p, 6, kSteps, nullptr, nullptr, d_sws.p, qs);
        check(cudaStreamEndCapture(qs, &gg), "greedy cap end");
        check(cudaGraphInstantiateWithFlags(&gge, gg, 0), "greedy inst");
        cudaGraphDestroy(gg);
        bool greedy_ok = true;
        for (int rep = 0; rep < 3; ++rep) {
            check(cudaGraphLaunch(gge, qs), "greedy launch");
            check(cudaStreamSynchronize(qs), "greedy sync");
            const auto gt = d_tok_g.down();
            for (int s = 0; s < kS; ++s) {
                int be = 0;
                double bv = -1e30;
                for (int v = 0; v < kV; ++v)
                    if (exact_scores[(size_t) s][(size_t) v] > bv) { bv = exact_scores[(size_t) s][(size_t) v]; be = v; }
                if (gt[(size_t) s * 6 + 1] != be) greedy_ok = false;
            }
        }
        cudaGraphExecDestroy(gge);
        std::printf("%-20s %s\n", "e2e greedy + graph", greedy_ok ? "ok" : "FAIL");
        if (!greedy_ok) ++g_failures;

        // Capture full mixed-slot stochastic pipeline into CUDA graph (slot 1 greedy temp=0, slots 0/2/3 stochastic)
        // Use small V=512 so 100% of rows are rescored and exact CPU Philox reference matches bit-for-bit!
        constexpr int kVS = 512;
        Dev<uint16_t> d_ws_small(std::vector<uint16_t>(w_sig.begin(), w_sig.begin() + (size_t) kVS * kN));
        Dev<uint8_t> d_proxy_s(dspark_head_1bit_bytes(kN, kVS));
        dspark_head_1bit_pack(d_ws_small.p, kN, kVS, d_proxy_s.p, qs);
        std::vector<DsparkDrawMeta> h_meta = {
            {100, 42ull, 64, 1, 0.7f, 0.95f, 0.05f},
            {200, 99ull, 1, 1, 0.0f, 1.0f, 0.0f},
            {300, 777ull, 16, 2, 1.1f, 0.85f, 0.02f},
            {400, 1234ull, 32, 1, 0.9f, 1.0f, 0.0f},
        };
        Dev<DsparkDrawMeta> d_meta(h_meta);
        Dev<int32_t> d_tok_s(h_tok), d_qids((size_t) kS * kSteps * kDsparkQMax);
        Dev<float> d_qp((size_t) kS * kSteps * kDsparkQMax);
        check(cudaMemset(d_qids.p, 0, d_qids.n * sizeof(int32_t)), "zero qids");
        check(cudaMemset(d_qp.p, 0, d_qp.n * sizeof(float)), "zero qp");
        cudaGraph_t sg = nullptr;
        cudaGraphExec_t sge = nullptr;
        check(cudaStreamBeginCapture(qs, cudaStreamCaptureModeThreadLocal), "stoch cap begin");
        dspark_head_1bit_score(d_proxy_s.p, d_xq.p, d_y.p, kN, kVS, kS * kSteps, qs);
        dspark_markov_gather_conf(d_w1_mapped, d_cw.p + kN, d_chp.p, d_tok_s.p, 6, 0, kS, 5, d_w1_f32.p, d_w1_q8.p,
                                  d_conf.p, qs);
        dspark_markov_screen_q8_0(d_w2q.p, d_w1_q8.p, d_y.p, kVS, kS, kSteps, 0, true, d_col.p, d_sws.p, qs);
        dspark_head_rescore_pick(d_ws_small.p, d_xq.p, d_w2q.p, d_w1_f32.p, d_col.p, kN, kVS, kS, kSteps, 0, true,
                                 d_meta.p, d_tok_s.p, 6, kSteps, d_qids.p, d_qp.p, d_sws.p, qs);
        check(cudaStreamEndCapture(qs, &sg), "stoch cap end");
        check(cudaGraphInstantiateWithFlags(&sge, sg, 0), "stoch inst");
        cudaGraphDestroy(sg);
        bool stoch_ok = true;
        for (int rep = 0; rep < 3; ++rep) {
            for (int s = 0; s < kS; ++s) h_meta[(size_t) s].seed = 42ull + (uint64_t) rep * 1000ull + (uint64_t) s;
            check(basalt::core::device_copy(d_meta.p, h_meta.data(), h_meta.size() * sizeof(DsparkDrawMeta),
                                            cudaMemcpyHostToDevice),
                  "meta h2d");
            check(cudaGraphLaunch(sge, qs), "stoch launch");
            check(cudaStreamSynchronize(qs), "stoch sync");
            const auto st = d_tok_s.down();
            const auto sqi = d_qids.down();
            const auto sqp = d_qp.down();
            for (int s = 0; s < kS; ++s) {
                std::vector<double> row_sub(exact_scores[(size_t) s].begin(), exact_scores[(size_t) s].begin() + kVS);
                const RefDraw ref = cpu_sample_ref(row_sub, h_meta[(size_t) s], 0);
                if (st[(size_t) s * 6 + 1] != ref.pick) stoch_ok = false;
                double psum = 0.0;
                for (int i = 0; i < kDsparkQMax; ++i) {
                    const size_t off = ((size_t) s * kSteps) * kDsparkQMax + (size_t) i;
                    if (sqi[off] != ref.q_ids[(size_t) i]) stoch_ok = false;
                    if (std::fabs(sqp[off] - ref.q_p[(size_t) i]) > 1e-4f) stoch_ok = false;
                    psum += sqp[off];
                }
                if (std::fabs(psum - 1.0) > 1e-4) stoch_ok = false;
            }
        }
        cudaGraphExecDestroy(sge);
        std::printf("%-20s %s\n", "e2e stoch + graph", stoch_ok ? "ok" : "FAIL");
        if (!stoch_ok) ++g_failures;

        // 3c. Exercise radix-select overflow cap (> 256 greedy, > 512 stoch, > 4096 full-scan fallback) + all -inf
        {
            std::vector<float> flat((size_t) kV, 1.0f);
            Dev<float> d_flat(flat);
            std::vector<uint8_t> z_w2(h_w2_q8.size(), 0);
            Dev<uint8_t> d_zw2(z_w2);
            Dev<int32_t> d_tf(h_tok);
            dspark_markov_screen_q8_0(d_zw2.p, d_w1_q8.p, d_flat.p, kV, 1, 1, 0, false, d_col.p, d_sws.p, qs);
            dspark_head_rescore_pick(d_wsig.p, d_xq.p, d_zw2.p, d_w1_f32.p, d_col.p, kN, kV, 1, 1, 0, false, nullptr,
                                     d_tf.p, 6, 1, nullptr, nullptr, d_sws.p, qs);
            // Stoch radix cap (> 512, within raw candidate pool)
            dspark_markov_screen_q8_0(d_zw2.p, d_w1_q8.p, d_flat.p, kV, 1, 1, 0, true, d_col.p, d_sws.p, qs);
            dspark_head_rescore_pick(d_wsig.p, d_xq.p, d_zw2.p, d_w1_f32.p, d_col.p, kN, kV, 1, 1, 0, true, d_meta.p,
                                     d_tf.p, 6, 1, d_qids.p, d_qp.p, d_sws.p, qs);
            // Full-scan radix fallback (> 4096 passing candidates) with a unique winner at id 4999
            constexpr int kBigV = 5000;
            std::vector<float> big_flat((size_t) kBigV, 1.0f);
            big_flat[kBigV - 1] = 1.05f;
            std::vector<uint16_t> big_w((size_t) kBigV * kN, 0);
            for (int j = 0; j < kN; ++j) big_w[(size_t) (kBigV - 1) * kN + j] = f32_to_bf16(h_x[j]);
            std::vector<uint8_t> big_zw2((size_t) kBigV * (kMR / 32) * 34, 0);
            Dev<float> d_bflat(big_flat), d_bcol((size_t) kBigV);
            Dev<uint16_t> d_bw(big_w);
            Dev<uint8_t> d_bzw2(big_zw2);
            dspark_markov_screen_q8_0(d_bzw2.p, d_w1_q8.p, d_bflat.p, kBigV, 1, 1, 0, false, d_bcol.p, d_sws.p, qs);
            dspark_head_rescore_pick(d_bw.p, d_xq.p, d_bzw2.p, d_w1_f32.p, d_bcol.p, kN, kBigV, 1, 1, 0, false, nullptr,
                                     d_tf.p, 6, 1, nullptr, nullptr, d_sws.p, qs);
            check(cudaStreamSynchronize(qs), "radix big");
            const int big_pick = d_tf.down()[1];
            // All -inf edge case
            std::vector<float> ninf(kV, -std::numeric_limits<float>::infinity());
            Dev<float> d_ninf(ninf);
            dspark_markov_screen_q8_0(d_zw2.p, d_w1_q8.p, d_ninf.p, kV, 1, 1, 0, true, d_col.p, d_sws.p, qs);
            dspark_head_rescore_pick(d_wsig.p, d_xq.p, d_zw2.p, d_w1_f32.p, d_col.p, kN, kV, 1, 1, 0, true, d_meta.p,
                                     d_tf.p, 6, 1, d_qids.p, d_qp.p, d_sws.p, qs);
            check(cudaStreamSynchronize(qs), "radix+ninf");
            const auto tf = d_tf.down();
            const bool rok = (big_pick == kBigV - 1) && tf[1] >= 0 && tf[1] < kV;
            std::printf("%-20s %s\n", "radix cap + ninf", rok ? "ok" : "FAIL");
            if (!rok) ++g_failures;
        }
    }

    // ---- 4. Cold-weight production-geometry microbench (V=129280, N=5120)
    if (run_bench) {
        constexpr int kFullV = 129280;
        std::vector<uint16_t> fw((size_t) kFullV * kN);
        // Fast deterministic non-degenerate weights (realistic spread + peaked top candidates)
        uint32_t st_w = 0x12345678u;
        for (size_t i = 0; i < fw.size(); ++i) {
            st_w = st_w * 1664525u + 1013904223u;
            const float f = ((float) (int32_t) (st_w >> 16) - 32768.0f) * (0.04f / 32768.0f);
            fw[i] = f32_to_bf16(f);
        }
        for (int s = 0; s < 5; ++s) {
            const int hot = 100 + s * 997;
            for (int j = 0; j < kN; ++j) fw[(size_t) hot * kN + j] = f32_to_bf16(0.08f * h_x[(size_t) s * kN + j]);
        }
        std::vector<uint16_t> fw2((size_t) kFullV * kMR);
        for (size_t i = 0; i < fw2.size(); ++i) {
            st_w = st_w * 1664525u + 1013904223u;
            const float f = ((float) (int32_t) (st_w >> 16) - 32768.0f) * (0.12f / 32768.0f);
            fw2[i] = f32_to_bf16(f);
        }
        std::vector<uint8_t> fw2_q8((size_t) basalt::core::conv_out_bytes(basalt::core::Conv::Bf16ToQ8_0, fw2.size() * 2));
        basalt::core::quantize_bf16_q8_0(fw2.data(), fw2.size(), fw2_q8.data());
        uint16_t *fw1_pin = nullptr, *dfw1_mapped = nullptr;
        check(cudaHostAlloc((void**) &fw1_pin, fw2.size() * 2, cudaHostAllocPortable | cudaHostAllocMapped), "pin fw1");
        check(cudaHostGetDevicePointer((void**) &dfw1_mapped, fw1_pin, 0), "devptr fw1");
        std::memcpy(fw1_pin, fw2.data(), fw2.size() * 2);

        Dev<uint16_t> dfw(fw), dfw2(fw2);
        Dev<uint8_t> dfw2q(fw2_q8), dfp(dspark_head_1bit_bytes(kN, kFullV));
        Dev<float> dfy((size_t) kDsparkHead1BitMaxCols * kFullV), dfcol((size_t) kDsparkMaxBatchSlots * kFullV);
        Dev<int32_t> dftok(std::vector<int32_t>(kDsparkMaxBatchSlots * 6, 5));
        dspark_head_1bit_pack(dfw.p, kN, kFullV, dfp.p, qs);

        // Read-only L2 flush buffer (128 MiB)
        constexpr size_t kFlushBytes = 128ull << 20;
        Dev<uint8_t> d_flush(kFlushBytes);
        check(cudaMemset(d_flush.p, 1, kFlushBytes), "flush init");
        check(cudaStreamSynchronize(qs), "bench setup");

        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);

        // Warm clocks
        for (int i = 0; i < 10; ++i) dspark_head_1bit_score(dfp.p, d_xq.p, dfy.p, kN, kFullV, 5, qs);
        check(cudaStreamSynchronize(qs), "warm");

        for (int nc : {1, 5, 8, 20, 40}) {
            double tot_ms = 0.0;
            constexpr int kReps = 30;
            for (int r = 0; r < kReps; ++r) {
                // Evict L2 via a full read of dfw (1.32 GiB >> L2) via native_mmvq or cudaMemset? Use 1-col BF16 score!
                basalt::kernels::native_mmvq(30, dfw.p, d_xq.p, dfy.p, kN, kFullV, 1, qs);
                cudaEventRecord(e0, qs);
                dspark_head_1bit_score(dfp.p, d_xq.p, dfy.p, kN, kFullV, nc, qs);
                cudaEventRecord(e1, qs);
                check(cudaEventSynchronize(e1), "bench 1bit");
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, e0, e1);
                tot_ms += ms;
            }
            const double us = 1000.0 * tot_ms / kReps;
            const double bytes = (double) dspark_head_1bit_bytes(kN, kFullV) + (double) nc * kFullV * sizeof(float);
            std::printf("bench: 1bit_score V=%d nc=%2d  %6.1f us (%.0f GB/s)\n", kFullV, nc, us,
                        bytes / (us * 1e-6) / 1e9);
        }

        // Full 5-step solo DSpark head: baseline BF16 vs new 1-bit + Q8_0 Markov + BF16 rescore
        double base_ms = 0.0, new_ms = 0.0;
        constexpr int kHReps = 25;
        for (int r = 0; r < kHReps; ++r) {
            cudaEventRecord(e0, qs);
            basalt::kernels::native_mmvq(30, dfw.p, d_xq.p, dfy.p, kN, kFullV, 5, qs);
            for (int i = 0; i < 5; ++i)
                dspark_markov_step_greedy(dfw1_mapped, dfw2.p, dfy.p + (size_t) i * kFullV, d_cw.p + kN,
                                          d_chp.p + (size_t) i * kMR, dftok.p + i, kFullV, dftok.p + i + 1,
                                          d_conf.p + i, d_mws.p, qs);
            cudaEventRecord(e1, qs);
            check(cudaEventSynchronize(e1), "bench base");
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            base_ms += ms;

            cudaEventRecord(e0, qs);
            dspark_head_1bit_score(dfp.p, d_xq.p, dfy.p, kN, kFullV, 5, qs);
            for (int i = 0; i < 5; ++i) {
                dspark_markov_gather_conf(dfw1_mapped, d_cw.p + kN, d_chp.p, dftok.p, 6, i, 1, 5, d_w1_f32.p,
                                          d_w1_q8.p, d_conf.p, qs);
                dspark_markov_screen_q8_0(dfw2q.p, d_w1_q8.p, dfy.p, kFullV, 1, 5, i, false, dfcol.p, d_sws.p, qs);
                dspark_head_rescore_pick(dfw.p, d_xq.p, dfw2q.p, d_w1_f32.p, dfcol.p, kN, kFullV, 1, 5, i, false,
                                         nullptr, dftok.p, 6, 5, nullptr, nullptr, d_sws.p, qs);
            }
            cudaEventRecord(e1, qs);
            check(cudaEventSynchronize(e1), "bench new");
            cudaEventElapsedTime(&ms, e0, e1);
            new_ms += ms;
        }
        const double base_us = 1000.0 * base_ms / kHReps, new_us = 1000.0 * new_ms / kHReps;
        std::printf("bench: 5-step solo head  baseline %.1f us -> 1bit+q80 %.1f us (%.2fx, -%.1f us)\n",
                    base_us, new_us, base_us / new_us, base_us - new_us);
        cudaFreeHost(fw1_pin);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }

    cudaFreeHost(h_w1_pin);
    cudaStreamDestroy(qs);
    std::printf(g_failures ? "FAILED (%d)\n" : "PASSED\n", g_failures);
    return g_failures ? 1 : 0;
}
