// src/models/mistral5/kernels/conv_prompt_parity.hpp - in-place convolution and the following strided scan.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"
#include "kernel_test.hpp"

#include <limits>
#include <thread>

namespace basalt::models::mistral5::kernel_test {

struct ScanMetrics {
    double cos = 0.0;
    double l2_rel = 0.0;
    double max_abs = 0.0;
    double max_rel_floor = 0.0;
    double max_rel_gt1e3 = 0.0;
    size_t n_gt1e3 = 0;
    int bad = 0;
};

template <class RefT>
inline ScanMetrics compute_scan_metrics(const std::vector<RefT>& ref, const std::vector<float>& got,
                                        double floor = 1e-2, double rel_min = 1e-3) {
    ScanMetrics m;
    if (ref.size() != got.size()) {
        m.bad = 1;
        return m;
    }
    double dot = 0.0, rr = 0.0, gg = 0.0, ee = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = (double) ref[i], b = (double) got[i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            ++m.bad;
            continue;
        }
        const double d = std::fabs(a - b);
        dot += a * b;
        rr += a * a;
        gg += b * b;
        ee += d * d;
        if (d > m.max_abs) m.max_abs = d;
        const double rf = d / (std::fabs(a) + floor);
        if (rf > m.max_rel_floor) m.max_rel_floor = rf;
        if (std::fabs(a) > rel_min) {
            const double rg = d / std::fabs(a);
            if (rg > m.max_rel_gt1e3) m.max_rel_gt1e3 = rg;
            ++m.n_gt1e3;
        }
    }
    m.cos = (rr > 0.0 && gg > 0.0) ? dot / std::sqrt(rr * gg) : ((rr == 0.0 && gg == 0.0) ? 1.0 : 0.0);
    m.l2_rel = (rr > 0.0) ? std::sqrt(ee / rr) : std::sqrt(ee);
    return m;
}

inline void print_scan_pair(const char* label, int rows, const ScanMetrics& om, const ScanMetrics& sm) {
    std::printf("%s R=%d: out(cos=%.6f l2_rel=%.2e max_abs=%.2e rel_f1e-2=%.2e rel_gt1e-3=%.2e[n=%zu] bad=%d) "
                "st(cos=%.6f l2_rel=%.2e max_abs=%.2e rel_f1e-2=%.2e rel_gt1e-3=%.2e[n=%zu] bad=%d)\n",
                label, rows,
                om.cos, om.l2_rel, om.max_abs, om.max_rel_floor, om.max_rel_gt1e3, om.n_gt1e3, om.bad,
                sm.cos, sm.l2_rel, sm.max_abs, sm.max_rel_floor, sm.max_rel_gt1e3, sm.n_gt1e3, sm.bad);
}

// Double-precision CPU reference for already-normalized q/k and prepared (decay, beta) rows.
inline void gdp_scan_fp64_ref(const std::vector<float>& proj, int64_t ld, const std::vector<float>& ab, int64_t ld_ab,
                              const std::vector<float>& st0, int rows, const GdpShape& s, std::vector<double>& out_d,
                              std::vector<double>& st_d) {
    const int H = s.heads, N = s.n;
    const int qc = H * kGdpK, kc = H * N * kGdpK, oc = H * kGdpV;
    const size_t head_s = (size_t) kGdpV * kGdpK;
    out_d.assign((size_t) rows * oc, 0.0);
    st_d.assign((size_t) H * head_s, 0.0);
    const double qscale = 1.0 / std::sqrt((double) kGdpK);

    auto run_head = [&](int h) {
        std::vector<double> S(head_s);
        const size_t s_off = (size_t) h * head_s;
        for (size_t i = 0; i < head_s; ++i) S[i] = (double) st0[s_off + i];

        for (int r = 0; r < rows; ++r) {
            const float* pr = proj.data() + (size_t) r * (size_t) ld;
            const float* abr = ab.data() + (size_t) r * (size_t) ld_ab;
            const double decay = (double) abr[h];
            for (size_t i = 0; i < head_s; ++i) S[i] *= decay;
            for (int j = 0; j < N; ++j) {
                const double beta = (double) abr[H + h * N + j];
                const float* kr = pr + qc + ((size_t) h * N + j) * kGdpK;
                const float* vr = pr + qc + kc + ((size_t) h * N + j) * kGdpV;
                for (int v = 0; v < kGdpV; ++v) {
                    double* sr = S.data() + (size_t) v * kGdpK;
                    double sk = 0.0;
                    for (int i = 0; i < kGdpK; ++i) sk += sr[i] * (double) kr[i];
                    const double d = beta * ((double) vr[v] - sk);
                    for (int i = 0; i < kGdpK; ++i) sr[i] += d * (double) kr[i];
                }
            }
            const float* qr = pr + (size_t) h * kGdpK;
            double* orow = out_d.data() + ((size_t) r * H + h) * kGdpV;
            for (int v = 0; v < kGdpV; ++v) {
                const double* sr = S.data() + (size_t) v * kGdpK;
                double o = 0.0;
                for (int i = 0; i < kGdpK; ++i) o += sr[i] * (double) qr[i];
                orow[v] = o * qscale;
            }
        }
        for (size_t i = 0; i < head_s; ++i) st_d[s_off + i] = S[i];
    };

    const unsigned hw = std::thread::hardware_concurrency();
    const int n_thr = (rows <= 128) ? 1 : std::min(H, std::min(8, std::max(1, (int) hw)));
    if (n_thr <= 1) {
        for (int h = 0; h < H; ++h) run_head(h);
        return;
    }
    std::vector<std::thread> ths;
    ths.reserve((size_t) n_thr);
    for (int ti = 0; ti < n_thr; ++ti) {
        ths.emplace_back([&, ti] {
            for (int h = ti; h < H; h += n_thr) run_head(h);
        });
    }
    for (std::thread& th : ths) th.join();
}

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
    // H=24, N=3, strided ld=18432 FP32-conv direct-ab tensor-core WY scan with 62.3 MiB (128-chunk) strip scratch.
    {
        int tc_dev = 0, tc_major = 0;
        cudaGetDevice(&tc_dev);
        cudaDeviceGetAttribute(&tc_major, cudaDevAttrComputeCapabilityMajor, tc_dev);
        if (tc_major < 8) {
            std::printf("gdp_scan_tc_prompt: skipped (requires sm_80+)\n");
        } else {
        GdpShape s;
        s.heads = 24, s.n = 3, s.conv = 4;
        const int64_t ld = 18432, lab = s.heads * (1 + s.n + s.rec_n());
        const int c = s.conv_cols(), oc = s.out_cols();
        const size_t sn = (size_t) oc * kGdpK;
        const size_t scr_b = gdp_scan_tc_prompt_strip_bytes(s, 128);
        ok &= scr_b == (size_t) 128 * 24 * 21264;
        void* scr = zeros<uint8_t>(scr_b);
        auto make_tc_inputs = [&](int r, unsigned seed_base, std::vector<float>& proj_h, std::vector<float>& ab_h,
                                  std::vector<float>& ab_poison, std::vector<float>& st0_h) {
            proj_h.assign((size_t) r * ld, 0.f);
            const auto vals = seeded_uniform((size_t) r * c, -0.5f, 0.5f, seed_base + (unsigned) r);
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
            ab_h = seeded_uniform((size_t) r * lab, 0.05f, 0.95f, seed_base + 100u + (unsigned) r);
            ab_poison = ab_h;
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
            st0_h = seeded_uniform(sn, -0.2f, 0.2f, seed_base + 200u + (unsigned) r);
        };
        auto check_tc_gate = [](const ScanMetrics& om, const ScanMetrics& sm) {
            return om.bad == 0 && sm.bad == 0 && om.cos >= 0.9999 && om.l2_rel <= 5e-3 && sm.cos >= 0.9999 &&
                   sm.l2_rel <= 5e-3;
        };
        const auto equal_f32 = [](const std::vector<float>& a, const std::vector<float>& b) {
            return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
        };
        std::vector<float> saved_r64_proj, saved_r64_ab, saved_r64_abp, saved_r64_st0, saved_r64_yt;
        const int row_cases[] = {64, 2049, 2111, 16384};
        for (int r : row_cases) {
            std::vector<float> proj_h, ab_h, ab_poison, st0_h;
            make_tc_inputs(r, 131u, proj_h, ab_h, ab_poison, st0_h);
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
                std::vector<double> out_d, st_d;
                gdp_scan_fp64_ref(proj_h, ld, ab_h, lab, st0_h, r, s, out_d, st_d);
                const auto om_fp32 = compute_scan_metrics(yr, yt);
                const auto sm_fp32 = compute_scan_metrics(sr, st);
                const auto om_fp64 = compute_scan_metrics(out_d, yt);
                const auto sm_fp64 = compute_scan_metrics(st_d, st);
                const auto r32_om = compute_scan_metrics(out_d, yr);
                const auto r32_sm = compute_scan_metrics(st_d, sr);
                print_scan_pair("gdp_scan_tc_prompt H=24 ld=18432 vs FP32_GPU", r, om_fp32, sm_fp32);
                print_scan_pair("gdp_scan_tc_prompt H=24 ld=18432 vs FP64_CPU", r, om_fp64, sm_fp64);
                print_scan_pair("gdp_scan_fp32_gpu  H=24 ld=18432 vs FP64_CPU", r, r32_om, r32_sm);
                ok &= check_tc_gate(om_fp32, sm_fp32) && check_tc_gate(om_fp64, sm_fp64);
                ok &= r32_om.bad == 0 && r32_sm.bad == 0 && r32_om.l2_rel <= 1e-4 && r32_sm.l2_rel <= 1e-4;
                if (r == 64) {
                    saved_r64_proj = proj_h;
                    saved_r64_ab = ab_h;
                    saved_r64_abp = ab_poison;
                    saved_r64_st0 = st0_h;
                    saved_r64_yt = yt;
                }
                // Strip-scratch invariance across 128-, 16-, and 8-chunk scratch sizes.
                if (r == 2049 || r == 2111) {
                    for (int chunks : {16, 8}) {
                        const size_t sb = gdp_scan_tc_prompt_strip_bytes(s, chunks);
                        float* d_si = dev(st0_h);
                        float* d_yi = zeros<float>(rn);
                        const bool ir = gdp_scan_tc_prompt(d_proj, ld, d_abp, lab, d_si, d_si, r, s, d_yi, nullptr, scr, sb);
                        const bool eq = ir && equal_f32(yt, host(d_yi, rn)) && equal_f32(st, host(d_si, sn));
                        std::printf("gdp_scan_tc_prompt strip_inv R=%d chunks=128->%d: %s\n", r, chunks, eq ? "bitwise_ok" : "DIFFER");
                        ok &= eq;
                        cudaFree(d_si), cudaFree(d_yi);
                    }
                }
                if (r == 2049) {
                    // Chunk-boundary split: 16-aligned cut=1024 must be bitwise equal; cut=1025 measures rounding shift.
                    for (int cut : {1024, 1025}) {
                        float* d_si = dev(st0_h);
                        float* d_yi = zeros<float>(rn);
                        const bool r0_ok = gdp_scan_tc_prompt(d_proj, ld, d_abp, lab, d_si, d_si, cut, s, d_yi, nullptr, scr, scr_b);
                        const bool r1_ok = gdp_scan_tc_prompt(d_proj + (size_t) cut * ld, ld, d_abp + (size_t) cut * lab,
                                                              lab, d_si, d_si, r - cut, s, d_yi + (size_t) cut * oc,
                                                              nullptr, scr, scr_b);
                        const auto yi = host(d_yi, rn), si = host(d_si, sn);
                        if (cut == 1024) {
                            const bool eq = r0_ok && r1_ok && equal_f32(yt, yi) && equal_f32(st, si);
                            std::printf("gdp_scan_tc_prompt split_inv R=%d cut=%d: %s\n", r, cut, eq ? "bitwise_ok" : "DIFFER");
                            ok &= eq;
                        } else {
                            const auto dom = compute_scan_metrics(yt, yi);
                            const auto dsm = compute_scan_metrics(st, si);
                            const auto fom = compute_scan_metrics(out_d, yi);
                            const auto fsm = compute_scan_metrics(st_d, si);
                            print_scan_pair("gdp_scan_tc_prompt split_delta cut=1025 vs single", r, dom, dsm);
                            print_scan_pair("gdp_scan_tc_prompt split_delta cut=1025 vs FP64_CPU", r, fom, fsm);
                            const bool split_ok = dom.bad == 0 && dsm.bad == 0 && dom.cos >= 0.9998 &&
                                                  dom.l2_rel <= 1e-2 && dsm.cos >= 0.9998 && dsm.l2_rel <= 1e-2;
                            ok &= r0_ok && r1_ok && split_ok && check_tc_gate(fom, fsm);
                        }
                        cudaFree(d_si), cudaFree(d_yi);
                    }
                    // Non-zero row-offset r0=7 inside guard-filled buffers.
                    {
                        constexpr int r0_off = 7, tail_pad = 4;
                        const int rp = r + r0_off + tail_pad;
                        const size_t p_sz = (size_t) rp * ld, a_sz = (size_t) rp * lab, o_sz = (size_t) rp * oc;
                        float *d_pp = nullptr, *d_ap = nullptr, *d_op = nullptr, *d_so = dev(st0_h);
                        cudaMalloc(&d_pp, p_sz * sizeof(float));
                        cudaMalloc(&d_ap, a_sz * sizeof(float));
                        cudaMalloc(&d_op, o_sz * sizeof(float));
                        cudaMemset(d_pp, 0xff, p_sz * sizeof(float));
                        cudaMemset(d_ap, 0xff, a_sz * sizeof(float));
                        cudaMemset(d_op, 0xff, o_sz * sizeof(float));
                        cudaMemcpy(d_pp + (size_t) r0_off * ld, proj_h.data(), proj_h.size() * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_ap + (size_t) r0_off * lab, ab_poison.data(), ab_poison.size() * sizeof(float), cudaMemcpyHostToDevice);
                        const bool orun = gdp_scan_tc_prompt(d_pp + (size_t) r0_off * ld, ld, d_ap + (size_t) r0_off * lab,
                                                             lab, d_so, d_so, r, s, d_op + (size_t) r0_off * oc,
                                                             nullptr, scr, scr_b);
                        const auto op_h = host(d_op, o_sz);
                        std::vector<float> op_mid(op_h.begin() + (size_t) r0_off * oc,
                                                  op_h.begin() + (size_t) (r0_off + r) * oc);
                        bool guard_ok = true;
                        for (size_t i = 0; i < (size_t) r0_off * oc; ++i) {
                            uint32_t u = 0;
                            std::memcpy(&u, &op_h[i], 4);
                            guard_ok &= (u == 0xffffffffu);
                        }
                        for (size_t i = (size_t) (r0_off + r) * oc; i < o_sz; ++i) {
                            uint32_t u = 0;
                            std::memcpy(&u, &op_h[i], 4);
                            guard_ok &= (u == 0xffffffffu);
                        }
                        const bool eq = orun && guard_ok && equal_f32(yt, op_mid) && equal_f32(st, host(d_so, sn));
                        std::printf("gdp_scan_tc_prompt offset_inv R=%d r0=%d: %s\n", r, r0_off, eq ? "bitwise_ok" : "DIFFER");
                        ok &= eq;
                        cudaFree(d_pp), cudaFree(d_ap), cudaFree(d_op), cudaFree(d_so);
                    }
                    // Separate state/state_out vs in-place, and out == nullptr state match.
                    {
                        float* d_sin = dev(st0_h);
                        float* d_sout = zeros<float>(sn);
                        float* d_ysep = zeros<float>(rn);
                        const bool srun = gdp_scan_tc_prompt(d_proj, ld, d_abp, lab, d_sin, d_sout, r, s, d_ysep, nullptr, scr, scr_b);
                        const bool seq = srun && equal_f32(st0_h, host(d_sin, sn)) && equal_f32(st, host(d_sout, sn)) &&
                                         equal_f32(yt, host(d_ysep, rn));
                        std::printf("gdp_scan_tc_prompt sep_state_inv R=%d: %s\n", r, seq ? "bitwise_ok" : "DIFFER");
                        ok &= seq;
                        cudaMemcpy(d_sout, st0_h.data(), sn * sizeof(float), cudaMemcpyHostToDevice);
                        const bool nrun = gdp_scan_tc_prompt(d_proj, ld, d_abp, lab, d_sout, d_sout, r, s, nullptr, nullptr, scr, scr_b);
                        const bool neq = nrun && equal_f32(st, host(d_sout, sn));
                        std::printf("gdp_scan_tc_prompt null_out_inv R=%d: %s\n", r, neq ? "bitwise_ok" : "DIFFER");
                        ok &= neq;
                        cudaFree(d_sin), cudaFree(d_sout), cudaFree(d_ysep);
                    }
                }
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
        // Extra strip-scratch invariance case R=2064 (exercises trailing-strip avoidance at 128/16/8 chunks).
        {
            constexpr int r = 2064;
            std::vector<float> proj_h, ab_h, ab_poison, st0_h;
            make_tc_inputs(r, 513u, proj_h, ab_h, ab_poison, st0_h);
            float* d_proj = dev(proj_h);
            float* d_abp = dev(ab_poison);
            const size_t rn = (size_t) r * oc;
            float* d_st0 = dev(st0_h);
            float* d_y0 = zeros<float>(rn);
            const bool r0_ok = gdp_scan_tc_prompt(d_proj, ld, d_abp, lab, d_st0, d_st0, r, s, d_y0, nullptr, scr, scr_b);
            const auto y0 = host(d_y0, rn), s0 = host(d_st0, sn);
            ok &= r0_ok;
            for (int chunks : {16, 8}) {
                const size_t sb = gdp_scan_tc_prompt_strip_bytes(s, chunks);
                float* d_si = dev(st0_h);
                float* d_yi = zeros<float>(rn);
                const bool ir = gdp_scan_tc_prompt(d_proj, ld, d_abp, lab, d_si, d_si, r, s, d_yi, nullptr, scr, sb);
                const bool eq = r0_ok && ir && equal_f32(y0, host(d_yi, rn)) && equal_f32(s0, host(d_si, sn));
                std::printf("gdp_scan_tc_prompt strip_inv R=%d chunks=128->%d: %s\n", r, chunks, eq ? "bitwise_ok" : "DIFFER");
                ok &= eq;
                cudaFree(d_si), cudaFree(d_yi);
            }
            cudaFree(d_proj), cudaFree(d_abp), cudaFree(d_st0), cudaFree(d_y0);
        }
        // Prefix invariance: R=64 matches the first 64 rows of R=128 (identical 16-row chunks).
        if (!saved_r64_proj.empty()) {
            constexpr int r128 = 128;
            std::vector<float> proj_h, ab_h, ab_poison, st0_h;
            make_tc_inputs(r128, 701u, proj_h, ab_h, ab_poison, st0_h);
            std::memcpy(proj_h.data(), saved_r64_proj.data(), saved_r64_proj.size() * sizeof(float));
            std::memcpy(ab_poison.data(), saved_r64_abp.data(), saved_r64_abp.size() * sizeof(float));
            st0_h = saved_r64_st0;
            float* d_proj = dev(proj_h);
            float* d_abp = dev(ab_poison);
            float* d_st = dev(st0_h);
            float* d_y = zeros<float>((size_t) r128 * oc);
            const bool ran = gdp_scan_tc_prompt(d_proj, ld, d_abp, lab, d_st, d_st, r128, s, d_y, nullptr, scr, scr_b);
            const auto y128 = host(d_y, (size_t) r128 * oc);
            std::vector<float> prefix(y128.begin(), y128.begin() + (size_t) 64 * oc);
            const bool eq = ran && equal_f32(saved_r64_yt, prefix);
            std::printf("gdp_scan_tc_prompt prefix_inv R=64_vs_128[0..63]: %s\n", eq ? "bitwise_ok" : "DIFFER");
            ok &= eq;
            cudaFree(d_proj), cudaFree(d_abp), cudaFree(d_st), cudaFree(d_y);
        }
        // Zero-decay edge case: g=0.0f on row 15 (chunk end) and row 37 (mid-chunk) inside R=64.
        if (!saved_r64_proj.empty()) {
            constexpr int r = 64;
            auto ab_z = saved_r64_ab;
            auto abp_z = saved_r64_abp;
            for (int row_z : {15, 37}) {
                for (int h = 0; h < s.heads; ++h) {
                    ab_z[(size_t) row_z * lab + h] = 0.0f;
                    abp_z[(size_t) row_z * lab + h] = 0.0f;
                }
            }
            float* d_proj = dev(saved_r64_proj);
            float* d_ab = dev(ab_z);
            float* d_abp = dev(abp_z);
            float *d_sr = dev(saved_r64_st0), *d_st = dev(saved_r64_st0);
            const size_t rn = (size_t) r * oc;
            float *d_yr = zeros<float>(rn), *d_yt = zeros<float>(rn);
            gdp_gram(d_proj, ld, d_ab, lab, r, s, nullptr);
            gdp_scan_prompt(d_proj, ld, d_ab, lab, d_sr, d_sr, r, s, d_yr, nullptr);
            const bool ran = gdp_scan_tc_prompt(d_proj, ld, d_abp, lab, d_st, d_st, r, s, d_yt, nullptr, scr, scr_b);
            ok &= ran;
            if (ran) {
                const auto yr = host(d_yr, rn), yt = host(d_yt, rn), sr = host(d_sr, sn), st = host(d_st, sn);
                std::vector<double> out_d, st_d;
                gdp_scan_fp64_ref(saved_r64_proj, ld, ab_z, lab, saved_r64_st0, r, s, out_d, st_d);
                const auto om_fp32 = compute_scan_metrics(yr, yt);
                const auto sm_fp32 = compute_scan_metrics(sr, st);
                const auto om_fp64 = compute_scan_metrics(out_d, yt);
                const auto sm_fp64 = compute_scan_metrics(st_d, st);
                const auto r32_om = compute_scan_metrics(out_d, yr);
                const auto r32_sm = compute_scan_metrics(st_d, sr);
                print_scan_pair("gdp_scan_tc_prompt zero_decay(15,37) vs FP32_GPU", r, om_fp32, sm_fp32);
                print_scan_pair("gdp_scan_tc_prompt zero_decay(15,37) vs FP64_CPU", r, om_fp64, sm_fp64);
                print_scan_pair("gdp_scan_fp32_gpu  zero_decay(15,37) vs FP64_CPU", r, r32_om, r32_sm);
                ok &= check_tc_gate(om_fp32, sm_fp32) && check_tc_gate(om_fp64, sm_fp64);
                ok &= r32_om.bad == 0 && r32_sm.bad == 0 && r32_om.l2_rel <= 1e-4 && r32_sm.l2_rel <= 1e-4;
            }
            for (float* d : {d_proj, d_ab, d_abp, d_sr, d_st, d_yr, d_yt}) cudaFree(d);
        }
        cudaFree(scr);
        }
    }
    return ok;
}

}  // namespace basalt::models::mistral5::kernel_test
