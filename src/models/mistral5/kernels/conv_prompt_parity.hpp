// src/models/mistral5/kernels/conv_prompt_parity.hpp - in-place convolution and the following strided scan.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"
#include "kernel_test.hpp"

namespace basalt::models::mistral5::kernel_test {

inline bool test_conv_prompt() {
    bool ok = true;
    for (int taps = 2; taps <= 9; ++taps) {
        GdpShape s;
        s.conv = taps;
        const int sizes[] = {17, 31, 600, 32, 33, 95, 128, 257};
        const int r = sizes[taps - 2], c = s.conv_cols(), p = c + s.out_cols(), n = taps - 1;
        const int a = s.heads * (1 + s.n + s.rec_n());
        const auto x = seeded_uniform((size_t) r * p, -1, 1, 71), h = seeded_uniform((size_t) n * c, -1, 1, 72);
        const auto weights = seeded_uniform((size_t) c * taps, -0.5f, 0.5f, 73), ab = seeded_uniform((size_t) r * a, -2, 2, 74);
        auto* w = dev(weights);
        auto* al = dev(seeded_uniform(s.heads, -1, 1, 75));
        auto* dt = dev(seeded_uniform(s.heads, -1, 1, 76));
        float *proj = dev(x), *state = dev(h), *hist = zeros<float>(s.history_floats(r));
        float *ref = zeros<float>((size_t) r * c), *ar = dev(ab), *at = dev(ab);
        gdp_conv(proj, p, w, state, r, s, ref, nullptr, nullptr);
        gdp_prep(ref, ar, a, al, dt, r, s, nullptr);
        auto prep = [&] { gdp_conv_prompt(proj, p, w, state, r, s, hist, at, a, al, dt, nullptr); };
        prep();
        const auto y = host(proj, x.size()), cv = host(ref, (size_t) r * c), tail = host(state, h.size());
        for (int i = 0; i < r; ++i) {
            ok &= std::memcmp(y.data() + i * p, cv.data() + i * c, c * sizeof(float)) == 0;
            ok &= std::memcmp(y.data() + i * p + c, x.data() + i * p + c, (p - c) * sizeof(float)) == 0;
        }
        for (int i = 0; i < n; ++i)
            ok &= std::memcmp(tail.data() + i * c, x.data() + (r - n + i) * p, c * sizeof(float)) == 0;
        const auto prepared = host(at, ab.size());
        ok &= host(ar, ab.size()) == prepared;
        if (taps == 4) {
            // Frozen from the contiguous prompt kernel, before the inner products fill the records.
            ok &= fnv1a64(cv.data(), cv.size() * sizeof(float)) == 0x2449f7ec1c0500b6ull;
            ok &= fnv1a64(prepared.data(), prepared.size() * sizeof(float)) == 0x5e548009239e2cdbull;
        }
        gdp_gram(ref, c, ar, a, r, s, nullptr);
        gdp_gram(proj, p, at, a, r, s, nullptr);
        ok &= host(ar, ab.size()) == host(at, ab.size());
        const size_t sn = (size_t) s.out_cols() * kGdpK, rn = (size_t) r * s.out_cols();
        float *sr = zeros<float>(sn), *st = zeros<float>(sn), *yr = zeros<float>(rn), *yt = zeros<float>(rn);
        gdp_scan_prompt(ref, c, ar, a, sr, sr, r, s, yr, nullptr);
        gdp_scan_prompt(proj, p, at, a, st, st, r, s, yt, nullptr);
        ok &= host(sr, sn) == host(st, sn) && host(yr, rn) == host(yt, rn);
        // Split away from a tile boundary and carry the raw convolution history across calls.
        const int cut = r / 2 + (r % 64 == 0);
        float *split = dev(x), *past = dev(h), *records = dev(ab);
        gdp_conv_prompt(split, p, w, past, cut, s, hist, records, a, al, dt, nullptr);
        gdp_conv_prompt(split + cut * p, p, w, past, r - cut, s, hist, records + cut * a, a, al, dt, nullptr);
        const auto chunked = host(split, y.size());
        ok &= std::memcmp(chunked.data(), y.data(), y.size() * sizeof(float)) == 0 && host(past, h.size()) == tail;
        gdp_gram(split, p, records, a, r, s, nullptr);
        ok &= host(records, ab.size()) == host(at, ab.size());
        cudaFree(split), cudaFree(past), cudaFree(records);
        if (taps == 4) {
            std::vector<double> expected(cv.size());
            for (int i = 0; i < r; ++i) {
                for (int j = 0; j < c; ++j) {
                    double sum = 0;
                    for (int t = 0; t < taps; ++t) {
                        const int src = i - n + t;
                        sum += (double) weights[j * taps + t] * (src < 0 ? h[(n + src) * c + j] : x[src * p + j]);
                    }
                    expected[i * c + j] = sum * sig(sum);
                }
                for (int j = 0; j < s.q_cols() + s.k_cols(); j += kGdpK) {
                    double* v = expected.data() + i * c + j;
                    double ss = 1e-6;
                    for (int t = 0; t < kGdpK; ++t) ss += v[t] * v[t];
                    for (int t = 0; t < kGdpK; ++t) v[t] /= std::sqrt(ss);
                }
            }
            report_error("prompt convolution", cv, expected);
            ok &= rel_err(cv, expected, 1e-2) < 1e-5;
            const double us = time_us(prep);
            const double bytes = 2.0 * r * c * sizeof(float);
            std::printf("bench gdp_conv_prompt %d rows x %d: %.2f us, %.0f effective GB/s\n", r, c, us, bytes / (us * 1000.0));
        }
        for (float* d : {w, al, dt, proj, state, hist, ref, ar, at, sr, st, yr, yt}) cudaFree(d);
    }
    // H=24, N=3, strided ld=18432 FP32-conv direct-ab tensor-core WY scan with 62.3 MiB (128-chunk) strip scratch.
    {
        GdpShape s;
        s.heads = 24, s.n = 3, s.conv = 4;
        const int64_t ld = 18432, lab = s.heads * (1 + s.n + s.rec_n());
        const int c = s.conv_cols(), oc = s.out_cols();
        const size_t sn = (size_t) oc * kGdpK;
        const size_t scr_b = gdp_scan_tc_prompt_strip_bytes(s, 128);
        ok &= scr_b == (size_t) 128 * 24 * 21264;
        void* scr = zeros<uint8_t>(scr_b);
        auto check_metrics = [](const std::vector<float>& ref, const std::vector<float>& got, double& cos, double& rel,
                                double& max_abs, int& bad) {
            double dot = 0, rr = 0, gg = 0, ee = 0;
            max_abs = 0, bad = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                if (!std::isfinite(got[i])) ++bad;
                const double a = ref[i], b = got[i], d = a - b;
                dot += a * b;
                rr += a * a;
                gg += b * b;
                ee += d * d;
                if (std::fabs(d) > max_abs) max_abs = std::fabs(d);
            }
            cos = (rr > 0 && gg > 0) ? dot / std::sqrt(rr * gg) : 0.0;
            rel = (rr > 0) ? std::sqrt(ee / rr) : std::sqrt(ee);
        };
        const int row_cases[] = {64, 2049, 2111, 16384};
        for (int r : row_cases) {
            std::vector<float> proj_h((size_t) r * ld, 0.f);
            const auto vals = seeded_uniform((size_t) r * c, -0.5f, 0.5f, 131 + r);
            const int qk = s.q_cols() + s.k_cols();
            for (int i = 0; i < r; ++i) {
                float* dst = proj_h.data() + (size_t) i * ld;
                std::memcpy(dst, vals.data() + (size_t) i * c, (size_t) c * sizeof(float));
                for (int j = 0; j < qk; j += kGdpK) {
                    float* v = dst + j;
                    float ss = 1e-6f;
                    for (int t = 0; t < kGdpK; ++t) ss += v[t] * v[t];
                    const float inv = 1.0f / std::sqrt(ss);
                    for (int t = 0; t < kGdpK; ++t) v[t] *= inv;
                }
            }
            auto ab_h = seeded_uniform((size_t) r * lab, 0.05f, 0.95f, 231 + r);
            auto ab_poison = ab_h;
            for (int i = 0; i < r; ++i) {
                for (int h = 0; h < s.heads; ++h) {
                    const size_t base = (size_t) i * lab;
                    ab_h[base + h] = 0.75f + 0.2f * ab_h[base + h];
                    ab_poison[base + h] = ab_h[base + h];
                    for (int j = 0; j < s.n; ++j)
                        ab_poison[base + s.heads + h * s.n + j] = ab_h[base + s.heads + h * s.n + j];
                }
                for (int k = s.heads * (1 + s.n); k < lab; ++k)
                    ab_poison[(size_t) i * lab + k] = std::numeric_limits<float>::quiet_NaN();
            }
            const auto st0_h = seeded_uniform(sn, -0.2f, 0.2f, 331 + r);
            float* d_proj = dev(proj_h);
            float* d_ab = dev(ab_h);
            float* d_abp = dev(ab_poison);
            float *d_sr = dev(st0_h), *d_st = dev(st0_h);
            const size_t rn = (size_t) r * oc;
            float *d_yr = zeros<float>(rn), *d_yt = zeros<float>(rn);
            if (r == 64) {
                GdpShape bad_n = s;
                bad_n.n = 2;
                ok &= !gdp_scan_tc_prompt_usable(d_proj, ld, d_abp, lab, d_st, d_st, 63, s, d_yt, scr, scr_b);
                ok &= !gdp_scan_tc_prompt_usable(d_proj, ld, d_abp, lab, d_st, d_st, r, s, d_yt, scr,
                                                 gdp_scan_tc_prompt_strip_bytes(s, 7));
                ok &= !gdp_scan_tc_prompt_usable(d_proj, ld, d_abp, lab, d_st, d_st, r, s, (const float*) scr, scr, scr_b);
                ok &= !gdp_scan_tc_prompt_usable(d_proj + 1, ld, d_abp, lab, d_st, d_st, r, s, d_yt, scr, scr_b);
                ok &= !gdp_scan_tc_prompt_usable(d_proj, ld + 2, d_abp, lab, d_st, d_st, r, s, d_yt, scr, scr_b);
                ok &= !gdp_scan_tc_prompt_usable(d_proj, c - 4, d_abp, lab, d_st, d_st, r, s, d_yt, scr, scr_b);
                ok &= !gdp_scan_tc_prompt_usable(d_proj, ld, d_abp, lab, d_st, d_st, r, s, d_proj, scr, scr_b);
                ok &= !gdp_scan_tc_prompt_usable(d_proj, ld, d_abp, lab, d_st, d_st, r, bad_n, d_yt, scr, scr_b);
            }
            gdp_gram(d_proj, ld, d_ab, lab, r, s, nullptr);
            gdp_scan_prompt(d_proj, ld, d_ab, lab, d_sr, d_sr, r, s, d_yr, nullptr);
            const bool ran = gdp_scan_tc_prompt(d_proj, ld, d_abp, lab, d_st, d_st, r, s, d_yt, nullptr, scr, scr_b);
            ok &= ran;
            if (ran) {
                const auto yr = host(d_yr, rn), yt = host(d_yt, rn), sr = host(d_sr, sn), st = host(d_st, sn);
                double ocos = 0, orel = 0, omax = 0, scos = 0, srel = 0, smax = 0;
                int obad = 0, sbad = 0;
                check_metrics(yr, yt, ocos, orel, omax, obad);
                check_metrics(sr, st, scos, srel, smax, sbad);
                std::printf("gdp_scan_tc_prompt H=24 ld=18432 R=%d (out cos=%.6f rel=%.2e max=%.2e bad=%d; st cos=%.6f rel=%.2e max=%.2e bad=%d)\n",
                            r, ocos, orel, omax, obad, scos, srel, smax, sbad);
                ok &= obad == 0 && sbad == 0 && ocos >= 0.9999 && orel <= 5e-3 && scos >= 0.9999 && srel <= 5e-3;
                if (r == 16384) {
                    const double ref_us = time_us([&] {
                        gdp_gram(d_proj, ld, d_ab, lab, r, s, nullptr);
                        gdp_scan_prompt(d_proj, ld, d_ab, lab, d_sr, d_sr, r, s, d_yr, nullptr);
                    }, 3);
                    const double tc_us = time_us([&] {
                        gdp_scan_tc_prompt(d_proj, ld, d_abp, lab, d_st, d_st, r, s, d_yt, nullptr, scr, scr_b);
                    }, 3);
                    std::printf("bench gdp_scan_tc_prompt R=16384 H=24 ld=18432 (62.3 MiB strip): gram+scan=%.3f ms tc=%.3f ms (%.2fx, %.1f vs %.1f ms/32L)\n",
                                ref_us / 1000.0, tc_us / 1000.0, ref_us / tc_us, 32.0 * ref_us / 1000.0,
                                32.0 * tc_us / 1000.0);
                }
            }
            for (float* d : {d_proj, d_ab, d_abp, d_sr, d_st, d_yr, d_yt}) cudaFree(d);
        }
        cudaFree(scr);
    }
    return ok;
}

}  // namespace basalt::models::mistral5::kernel_test
