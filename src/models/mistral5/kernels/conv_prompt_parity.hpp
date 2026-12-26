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
        // the recurrence split at that row, as a checkpoint inside a pass splits it: the same outputs and end state, bit for bit
        float *sc = zeros<float>(sn), *yc = zeros<float>(rn);
        if (cut > 0) gdp_scan_prompt(proj, p, at, a, sc, sc, cut, s, yc, nullptr);
        gdp_scan_prompt(proj + (size_t) cut * p, p, at + (size_t) cut * a, a, sc, sc, r - cut, s, yc + (size_t) cut * s.out_cols(), nullptr);
        ok &= host(sc, sn) == host(st, sn) && host(yc, rn) == host(yt, rn);
        cudaFree(sc), cudaFree(yc);
        float *split = dev(x), *past = dev(h), *records = dev(ab);
        float* mark = dev(h);   // the history at the cut from the raw inputs, as a checkpoint inside a prompt pass takes it
        gdp_conv_commit(split, p, 0, mark, 1, cut, s, nullptr);
        gdp_conv_prompt(split, p, w, past, cut, s, hist, records, a, al, dt, nullptr);
        ok &= host(mark, h.size()) == host(past, h.size());
        gdp_conv_prompt(split + cut * p, p, w, past, r - cut, s, hist, records + cut * a, a, al, dt, nullptr);
        const auto chunked = host(split, y.size());
        ok &= std::memcmp(chunked.data(), y.data(), y.size() * sizeof(float)) == 0 && host(past, h.size()) == tail;
        gdp_gram(split, p, records, a, r, s, nullptr);
        ok &= host(records, ab.size()) == host(at, ab.size());
        cudaFree(split), cudaFree(past), cudaFree(records), cudaFree(mark);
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
    return ok;
}

}  // namespace basalt::models::mistral5::kernel_test
