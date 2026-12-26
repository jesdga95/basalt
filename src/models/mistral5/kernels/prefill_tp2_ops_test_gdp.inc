// src/models/mistral5/kernels/prefill_tp2_ops_test_gdp.inc - chunk-16 BF16 tensor-core WY DeltaProduct scan
// tests (TP2 and single-GPU strided H=24 / VTile=32), included only by prefill_tp2_ops_test.cpp.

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
    for (int heads : {8, 12}) {
        m5::GdpShape s{heads, 3, 4};
        const int64_t ld_ab = (int64_t) heads * (1 + 3 + s.rec_n());
        const size_t st_sz = (size_t) heads * m5::kGdpV * m5::kGdpK;
        for (int rows : {1, 15, 16, 17, 64, 100, 1024, 4096, 16384}) {
            if (heads == 8 && rows == 16384) continue;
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
            if (heads == 12 && rows == 100) {   // direct CPU FP64 reference check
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
                       "gdp_scan_tc_tp2 vs CPU FP64 H=12 R=100 (out cos=%.6f rel=%.2e st cos=%.6f rel=%.2e)",
                       c_oc, c_or, c_sc, c_sr);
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
    // Single-GPU strided H=24 ld=18432 parity (V16 <-> V32 alternation, tails 63/64/65/1073/1088, 33 MiB gap) + bench
    {
        m5::GdpShape s{24, 3, 4};
        const int64_t cc = s.conv_cols(), ld = cc + s.out_cols();   // 18432
        const int64_t ld_ab = (int64_t) s.heads * (1 + 3 + s.rec_n());
        const size_t st_sz = (size_t) s.heads * m5::kGdpV * m5::kGdpK;
        const size_t scr33 = 33ull << 20;
        DBuf<uint8_t> d_scr(0, scr33);
        const int test_rows[] = {63, 64, 65, 1073, 1088};
        const int vt_seq[] = {16, 32, 16, 32, 16};
        for (int ti = 0; ti < 5; ++ti) {
            const int rows = test_rows[ti];
            const int vt = vt_seq[ti];
            std::vector<float> h_c_compact, h_ab, h_st;
            make_inputs(s.heads, rows, 0.85f, 0.999f, h_c_compact, h_ab, h_st, ld_ab);
            std::vector<float> h_proj((size_t) rows * ld, -7.25f);
            for (int r = 0; r < rows; ++r)
                std::memcpy(&h_proj[(size_t) r * ld], &h_c_compact[(size_t) r * cc], (size_t) cc * sizeof(float));
            DBuf<float> d_proj(0, h_proj.size()), d_ab_r(0, h_ab.size()), d_ab_t(0, h_ab.size());
            DBuf<float> d_st0(0, st_sz), d_sr(0, st_sz), d_st(0, st_sz);
            DBuf<float> d_or(0, (size_t) rows * s.out_cols()), d_ot(0, (size_t) rows * s.out_cols());
            d_proj.up(h_proj); d_ab_r.up(h_ab); d_ab_t.up(h_ab); d_st0.up(h_st);
            m5::gdp_gram(d_proj.p, ld, d_ab_r.p, ld_ab, rows, s, st);
            m5::gdp_scan_prompt(d_proj.p, ld, d_ab_r.p, ld_ab, d_st0.p, d_sr.p, rows, s, d_or.p, st);
            // Alternate small scratch (4 chunks) and 33 MiB scratch, raw ab (ab_packed_rec=false)
            const size_t use_scr = (rows == 1088) ? (size_t) s.heads * 21264u * 67u : (rows == 1073 ? (size_t) s.heads * 21264u * 5u : scr33);
            m5::gdp_scan_tc(d_proj.p, ld, d_ab_t.p, ld_ab, d_st0.p, d_st.p, rows, s, d_ot.p, st, d_scr.p, use_scr, false, vt);
            CK(cudaStreamSynchronize(st));
            double ocos = 0, orel = 0, scos = 0, srel = 0;
            check_rel(d_or.down(), d_ot.down(), ocos, orel);
            check_rel(d_sr.down(), d_st.down(), scos, srel);
            const bool ok = (rows < 64) ? (orel == 0.0 && srel == 0.0)
                                        : (ocos > 0.9999 && orel < 1.5e-2 && scos > 0.9999 && srel < 1.5e-2);
            expect(ok, "gdp_scan_tc solo H=24 ld=18432 R=%d VTile=%d (out cos=%.6f rel=%.2e st cos=%.6f rel=%.2e)",
                   rows, vt, ocos, orel, scos, srel);
        }
        // Microbench at R=8192, H=24, ld=18432 with 33 MiB gap scratch
        const int rows = 8192;
        std::vector<float> h_c_compact, h_ab, h_st;
        make_inputs(s.heads, rows, 0.85f, 0.999f, h_c_compact, h_ab, h_st, ld_ab);
        std::vector<float> h_proj((size_t) rows * ld, 0.f);
        for (int r = 0; r < rows; ++r)
            std::memcpy(&h_proj[(size_t) r * ld], &h_c_compact[(size_t) r * cc], (size_t) cc * sizeof(float));
        DBuf<float> d_proj(0, h_proj.size()), d_ab(0, h_ab.size()), d_st0(0, st_sz), d_st(0, st_sz);
        DBuf<float> d_out(0, (size_t) rows * s.out_cols());
        d_proj.up(h_proj); d_ab.up(h_ab); d_st0.up(h_st);
        auto bench = [&](auto fn, int iters) {
            for (int i = 0; i < 3; ++i) fn();
            CK(cudaStreamSynchronize(st));
            cudaEvent_t e0, e1;
            CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            CK(cudaEventRecord(e0, st));
            for (int i = 0; i < iters; ++i) fn();
            CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1));
            float ms = 0.f; CK(cudaEventElapsedTime(&ms, e0, e1));
            CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
            return ms / iters;
        };
        const float ms_gram_scan = bench([&] {
            m5::gdp_gram(d_proj.p, ld, d_ab.p, ld_ab, rows, s, st);
            m5::gdp_scan_prompt(d_proj.p, ld, d_ab.p, ld_ab, d_st0.p, d_st.p, rows, s, d_out.p, st);
        }, 10);
        const float ms_v16 = bench([&] {
            m5::gdp_scan_tc(d_proj.p, ld, d_ab.p, ld_ab, d_st0.p, d_st.p, rows, s, d_out.p, st, d_scr.p, scr33, false, 16);
        }, 10);
        const float ms_v32 = bench([&] {
            m5::gdp_scan_tc(d_proj.p, ld, d_ab.p, ld_ab, d_st0.p, d_st.p, rows, s, d_out.p, st, d_scr.p, scr33, false, 32);
        }, 10);
        std::printf("BENCH gdp_scan_tc solo (R=8192 H=24 ld=18432 scr=33MiB): gram+fp32=%.3f ms tc_v16=%.3f ms (%.2fx) tc_v32=%.3f ms (%.2fx)\n",
                    ms_gram_scan, ms_v16, ms_gram_scan / ms_v16, ms_v32, ms_gram_scan / ms_v32);
    }
    CK(cudaStreamDestroy(st));
}
