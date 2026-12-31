// src/models/mistral5/kernels/tp_ops_test_d3.inc - tp_ops_test.cpp's checks of the up projection with its clamped
// ReLU^2 q8_1 epilogue (native_mxfp8_mmvq_relu2_q8_1) against native_mxfp8_mmvq + relu2_q8_1: the same q8_1 bytes. With
// `--bench-ar` runs a graph of kD3Calls of each, separate and fused. Included by tp_ops_test.cpp inside
// its anonymous namespace.

// MXFP8 rows: 4 UE8M0 scales (2^-9 .. 2^-6) then 128 E4M3 codes (no NaN) a 128 values.
std::vector<uint8_t> mx_rows(Rng& g, int rows, int n_in) {
    std::vector<uint8_t> w((size_t) rows * (n_in / 128) * 132);
    for (size_t b = 0; b < w.size(); b += 132) {
        for (int i = 0; i < 4; ++i) w[b + i] = (uint8_t) (118 + g.below(4));
        for (int i = 4; i < 132; ++i) {
            uint8_t c = (uint8_t) g.below(256);
            if ((c & 0x7f) == 0x7f) c ^= 1;
            w[b + i] = c;
        }
    }
    return w;
}

// q8_1 activations of `cols` random rows of n_in, quantized on the card into dq.
void q8_rows(Rng& g, int dev, int n_in, int cols, DBuf<uint8_t>& dq, cudaStream_t st) {
    std::vector<float> x((size_t) cols * n_in);
    for (float& v : x) v = g.uni(-1.f, 1.f);
    DBuf<float> dx(dev, x.size());
    dx.up(x);
    CK(cudaSetDevice(dev));
    bk::native_quantize_q8_1(dx.p, dq.p, n_in, cols, st);
    CK(cudaStreamSynchronize(st));
}

void test_mx_relu2_fused(cudaStream_t st) {
    Rng g{0xd3e1u};
    constexpr float cap = 30.f;
    for (int n_in : {3072, 1024})
        for (int n_out : {2048, 6144}) {
            if (n_in == 1024 && n_out == 6144) continue;
            DBuf<uint8_t> dw(0, (size_t) n_out * (n_in / 128) * 132);
            dw.up(mx_rows(g, n_out, n_in));
            for (int nc : {1, 2, 4, 8, 9, 16}) {
                const size_t qb = (size_t) nc * n_out / 32 * 36;
                DBuf<uint8_t> dx(0, (size_t) nc * n_in / 32 * 36), q0(0, qb), q1(0, qb);
                DBuf<float> dy(0, (size_t) nc * n_out);
                q8_rows(g, 0, n_in, nc, dx, st);
                bk::native_mxfp8_mmvq(dw.p, dx.p, dy.p, n_in, n_out, nc, st);
                m5::relu2_q8_1(dy.p, nullptr, q0.p, (int64_t) nc * n_out, cap, st);
                bk::native_mxfp8_mmvq_relu2_q8_1(dw.p, dx.p, q1.p, n_in, n_out, nc, cap, st);
                CK(cudaStreamSynchronize(st));
                const auto a = q0.down(), b = q1.down();
                const auto y = dy.down();
                int diff = 0, pos = 0, clamp = 0;
                for (size_t i = 0; i < a.size(); ++i) diff += a[i] != b[i];
                for (float v : y) pos += v > 0.f, clamp += v > cap;
                expect(diff == 0 && pos > 0 && clamp > 0,
                       "mxfp8_mmvq_relu2_q8_1 n_in=%d n_out=%d ncols=%d cap=%.0f: %d of %zu bytes differ from mmvq + "
                       "relu2_q8_1 (%d outputs > 0, %d > cap)", n_in, n_out, nc, cap, diff, a.size(), pos, clamp);
            }
        }
}

constexpr int kD3Calls = 100;

// us a call of a graph of kD3Calls on st0, best of 5.
double d3_time(cudaStream_t st0, const std::function<void(cudaStream_t)>& f) {
    cudaEvent_t e0, e1;
    CK(cudaSetDevice(0));
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    double best = 1e30;
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ex = nullptr;
    CK(cudaStreamBeginCapture(st0, cudaStreamCaptureModeThreadLocal));
    for (int c = 0; c < kD3Calls; ++c) f(st0);
    CK(cudaStreamEndCapture(st0, &g));
    CK(cudaGraphInstantiate(&ex, g, 0));
    CK(cudaGraphLaunch(ex, st0));
    for (int it = 0; it < 5; ++it) {
        CK(cudaEventRecord(e0, st0));
        CK(cudaGraphLaunch(ex, st0));
        CK(cudaEventRecord(e1, st0));
        CK(cudaStreamSynchronize(st0));
        float ms = 0.f;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        best = std::min(best, (double) ms * 1000.0 / kD3Calls);
    }
    CK(cudaGraphExecDestroy(ex));
    CK(cudaGraphDestroy(g));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    return best;
}

void test_moe_plan_q8(cudaStream_t st) {
    Rng g{0x91a8u};
    constexpr int kExp = 512, kTop = 10, kLat = 768;
    std::vector<unsigned long long> tab(kExp, 0);
    for (int e = 0; e < kExp; ++e)
        if (g.below(100) < 75) tab[e] = 0x10000000ULL + (unsigned long long) e * 4096ULL;
    DBuf<unsigned long long> d_tab(0, kExp), d_tab_zero(0, kExp);
    d_tab.up(tab);
    d_tab_zero.up(std::vector<unsigned long long>(kExp, 0));
    for (int rows : {1, 2, 4, 6, 7, 9, 12, 16, 17, 24, 32}) {
        const int pairs = rows * kTop;
        const size_t qbytes = (size_t) rows * (kLat / 32) * 36;
        std::vector<int32_t> ids(pairs);
        for (int i = 0; i < pairs; ++i) ids[i] = (int32_t) g.below(rows <= 4 ? 20 : kExp);
        std::vector<float> lat((size_t) rows * kLat);
        for (float& v : lat) v = g.uni(-4.f, 4.f);
        DBuf<int32_t> d_ids(0, pairs);
        DBuf<float> d_lat(0, lat.size());
        d_ids.up(ids);
        d_lat.up(lat);
        for (int all_off = 0; all_off <= (rows == 4 || rows == 32 ? 1 : 0); ++all_off) {
            const auto& dt = all_off ? d_tab_zero : d_tab;
            DBuf<uint8_t> q0(0, qbytes), q1(0, qbytes);
            DBuf<unsigned long long> ptr0(0, pairs), ptr1(0, pairs);
            DBuf<int32_t> st0(0, pairs + 2), st1(0, pairs + 2), ng0(0, 1), ng1(0, 1), dst0(0, pairs), dst1(0, pairs),
                tok0(0, pairs), tok1(0, pairs);
            DBuf<uint32_t> tal0(0, kExp), tal1(0, kExp);
            tal0.up(std::vector<uint32_t>(kExp, 0u));
            tal1.up(std::vector<uint32_t>(kExp, 0u));
            CK(cudaSetDevice(0));
            bk::native_quantize_q8_1(d_lat.p, q0.p, kLat, rows, st);
            bk::moe_plan(d_ids.p, rows, kTop, kExp, dt.p, ptr0.p, st0.p, ng0.p, dst0.p, tok0.p, st, tal0.p);
            m5::moe_plan_q8(d_ids.p, rows, dt.p, d_lat.p, q1.p, ptr1.p, st1.p, ng1.p, dst1.p, tok1.p, st, tal1.p);
            CK(cudaStreamSynchronize(st));
            const auto hq0 = q0.down(), hq1 = q1.down();
            const int hng0 = ng0.down()[0], hng1 = ng1.down()[0];
            const auto hst0 = st0.down(), hst1 = st1.down();
            const auto hptr0 = ptr0.down(), hptr1 = ptr1.down();
            const auto hdst0 = dst0.down(), hdst1 = dst1.down();
            const auto htok0 = tok0.down(), htok1 = tok1.down();
            const auto htal0 = tal0.down(), htal1 = tal1.down();
            int qd = 0, pd = 0, sd = 0, dd = 0, td = 0, tald = 0;
            for (size_t i = 0; i < hq0.size(); ++i) qd += hq0[i] != hq1[i];
            for (int i = 0; i < kExp; ++i) tald += htal0[(size_t) i] != htal1[(size_t) i];
            if (hng0 == hng1) {
                for (int i = 0; i < hng0; ++i) pd += hptr0[i] != hptr1[i];
                for (int i = 0; i <= hng0 + 1; ++i) sd += hst0[i] != hst1[i];
                const int n = hst0[hng0];
                for (int i = 0; i < n; ++i) dd += hdst0[i] != hdst1[i], td += htok0[i] != htok1[i];
            }
            expect(qd == 0 && hng0 == hng1 && pd == 0 && sd == 0 && dd == 0 && td == 0 && tald == 0,
                   "moe_plan_q8 rows=%d all_off=%d: q_diff=%d ng=%d/%d ptr=%d start=%d dst=%d tok=%d tally=%d",
                   rows, all_off, qd, hng0, hng1, pd, sd, dd, td, tald);
        }
    }
    // Invalid IDs (-1) alongside resident expert 0 in both narrow (rows=4) and wide (rows=7) kernels: checked
    // against a safe CPU reference without invoking bk::moe_plan on negative indices.
    auto tab0 = tab;
    tab0[0] = 0x10000000ULL;
    d_tab.up(tab0);
    for (int rows : {4, 7}) {
        const int pairs = rows * kTop;
        std::vector<int32_t> ids(pairs, 0);
        for (int i = 0; i < pairs; ++i) ids[i] = (i % 7 == 0) ? -1 : (i % 5 == 0 ? 0 : (int32_t) g.below(32));
        DBuf<int32_t> d_ids(0, pairs), st1(0, pairs + 2), ng1(0, 1), dst1(0, pairs), tok1(0, pairs);
        DBuf<float> d_lat(0, (size_t) rows * kLat);
        DBuf<uint8_t> q1(0, (size_t) rows * (kLat / 32) * 36);
        DBuf<unsigned long long> ptr1(0, pairs);
        DBuf<uint32_t> tal1(0, kExp);
        tal1.up(std::vector<uint32_t>(kExp, 0u));
        d_ids.up(ids);
        d_lat.up(std::vector<float>((size_t) rows * kLat, 0.f));
        CK(cudaSetDevice(0));
        // Capture once and replay 3 times to confirm CUDA graph safety and exact cumulative tallying.
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t ex = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        m5::moe_plan_q8(d_ids.p, rows, d_tab.p, d_lat.p, q1.p, ptr1.p, st1.p, ng1.p, dst1.p, tok1.p, st, tal1.p);
        CK(cudaStreamEndCapture(st, &gr));
        CK(cudaGraphInstantiateWithFlags(&ex, gr, 0));
        CK(cudaGraphDestroy(gr));
        for (int rep = 0; rep < 3; ++rep) CK(cudaGraphLaunch(ex, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaGraphExecDestroy(ex));
        std::vector<std::vector<int>> by_exp(kExp);
        for (int i = 0; i < pairs; ++i)
            if (ids[i] >= 0 && ids[i] < kExp && tab0[(size_t) ids[i]] != 0) by_exp[(size_t) ids[i]].push_back(i);
        std::vector<unsigned long long> exp_ptr;
        std::vector<int32_t> exp_st, exp_dst, exp_tok;
        for (int e = 0; e < kExp; ++e) {
            if (by_exp[(size_t) e].empty()) continue;
            exp_ptr.push_back(tab0[(size_t) e]);
            exp_st.push_back((int32_t) exp_dst.size());
            for (int idx : by_exp[(size_t) e]) { exp_dst.push_back(idx); exp_tok.push_back(idx / kTop); }
        }
        exp_st.push_back((int32_t) exp_dst.size());
        exp_st.push_back((int32_t) exp_dst.size());
        const int hng = ng1.down()[0];
        const auto hptr = ptr1.down();
        const auto hst = st1.down(), hdst = dst1.down(), htok = tok1.down();
        const auto htal = tal1.down();
        int bad = hng != (int) exp_ptr.size();
        for (size_t i = 0; !bad && i < exp_ptr.size(); ++i) bad += hptr[i] != exp_ptr[i];
        for (size_t i = 0; !bad && i < exp_st.size(); ++i) bad += hst[i] != exp_st[i];
        for (size_t i = 0; !bad && i < exp_dst.size(); ++i) bad += hdst[i] != exp_dst[i] || htok[i] != exp_tok[i];
        for (int e = 0; !bad && e < kExp; ++e) bad += htal[(size_t) e] != (uint32_t) (3 * by_exp[(size_t) e].size());
        expect(bad == 0, "moe_plan_q8 invalid-id+graph-tally rows=%d: bad=%d ng=%d/%zu", rows, bad, hng, exp_ptr.size());
    }
}

void test_mx_pair_and_full32(cudaStream_t st) {
    Rng g{0xfa32u};
    // 1. Paired MXFP8 down (K=2048/4096/6144/12288, M=3072) with ~80% zero ReLU^2 activations + dense + NaN rejection.
    for (int K : {2048, 4096, 6144, 12288}) {
        const size_t wbytes = 3072ull * (size_t) (K / 128) * 132;
        const auto hw = mx_rows(g, 3072, K);
        DBuf<uint8_t> dw_orig(0, wbytes), dw_pair(0, wbytes), scr(0, wbytes + 64);
        dw_orig.up(hw);
        dw_pair.up(hw);
        bool packed = false;
        CK(cudaSetDevice(0));
        const bool ok_pack = bk::native_mxfp8_pairs(dw_pair.p, K, scr.p, scr.n, packed);
        expect(ok_pack && packed, "native_mxfp8_pairs K=%d packed=%d", K, (int) packed);
        for (int nc : {1, 2, 4, 8, 16, 32}) {
            std::vector<float> hx((size_t) nc * K, 0.f);
            for (size_t i = 0; i < hx.size(); ++i)
                if (nc == 2 || g.below(100) < 20) hx[i] = g.uni(0.f, 4.f);   // nc=2 dense, others 80% zero
            DBuf<float> dx(0, hx.size()), dy0(0, (size_t) nc * 3072), dy1(0, (size_t) nc * 3072);
            DBuf<uint8_t> dq(0, (size_t) nc * (K / 32) * 36);
            dx.up(hx);
            bk::native_quantize_q8_1(dx.p, dq.p, K, nc, st);
            bk::native_mxfp8_mmvq(dw_orig.p, dq.p, dy0.p, K, 3072, nc, st);
            bk::native_mxfp8_paired_mmvq(dw_pair.p, dq.p, dy1.p, K, nc, st);
            CK(cudaStreamSynchronize(st));
            const auto a = dy0.down(), b = dy1.down();
            int diff = 0;
            for (size_t i = 0; i < a.size(); ++i) diff += std::memcmp(&a[i], &b[i], 4) != 0;
            expect(diff == 0, "native_mxfp8_paired_mmvq K=%d nc=%d: %d of %zu floats differ", K, nc, diff, a.size());
            if (nc == 32) {
                DBuf<float> dy2(0, (size_t) 32 * 3072);
                const bool ok_p = bk::native_mxfp8_full32(dw_pair.p, dq.p, dy2.p, K, 3072, true, scr.p, scr.n, st);
                CK(cudaStreamSynchronize(st));
                const auto c = dy2.down();
                int df = 0;
                for (size_t i = 0; i < a.size(); ++i) df += std::memcmp(&a[i], &c[i], 4) != 0;
                expect(ok_p && df == 0, "native_mxfp8_full32 paired K=%d: ok=%d %d diffs", K, (int) ok_p, df);
            }
        }
        if (K == 2048) {
            auto bad = hw;
            bad[4 + 7] = 0x7fu;   // E4M3 NaN must cause packed=false and leave weights untouched
            DBuf<uint8_t> dbad(0, wbytes);
            dbad.up(bad);
            bool pbad = true;
            expect(bk::native_mxfp8_pairs(dbad.p, K, scr.p, scr.n, pbad) && !pbad && dbad.down() == bad,
                   "native_mxfp8_pairs NaN rejection");
        }
    }
    // 2. Unpaired native_mxfp8_full32 across TP=2 decode shapes at ncols=32.
    struct Shape32 { int K, M; };
    for (Shape32 sh : {Shape32{3072, 2048}, Shape32{3072, 9216}, Shape32{1536, 3072}, Shape32{2048, 3072}, Shape32{6144, 3072}}) {
        DBuf<uint8_t> dw(0, (size_t) sh.M * (sh.K / 128) * 132), dq(0, (size_t) 32 * (sh.K / 32) * 36),
            scr(0, (size_t) sh.K * 36 + 256);
        DBuf<float> dy0(0, (size_t) 32 * sh.M), dy1(0, (size_t) 32 * sh.M);
        dw.up(mx_rows(g, sh.M, sh.K));
        q8_rows(g, 0, sh.K, 32, dq, st);
        bk::native_mxfp8_mmvq(dw.p, dq.p, dy0.p, sh.K, sh.M, 32, st);
        const bool ok = bk::native_mxfp8_full32(dw.p, dq.p, dy1.p, sh.K, sh.M, false, scr.p, scr.n, st);
        CK(cudaStreamSynchronize(st));
        const auto a = dy0.down(), b = dy1.down();
        int diff = 0;
        for (size_t i = 0; i < a.size(); ++i) diff += std::memcmp(&a[i], &b[i], 4) != 0;
        expect(ok && diff == 0, "native_mxfp8_full32 K=%d M=%d: ok=%d %d diffs", sh.K, sh.M, (int) ok, diff);
    }
}

void bench_d3(cudaStream_t st0) {
    Rng g{0xbd3u};
    std::printf("bench relu2 (us a call, a graph of %d, best of 5): mmvq + relu2_q8_1 | fused\n", kD3Calls);
    for (int n_out : {2048, 6144}) {
        DBuf<uint8_t> dw(0, (size_t) n_out * 24 * 132), dx(0, (size_t) 16 * 3072 / 32 * 36), q(0, (size_t) 16 * n_out / 32 * 36);
        DBuf<float> dy(0, (size_t) 16 * n_out);
        dw.up(mx_rows(g, n_out, 3072));
        q8_rows(g, 0, 3072, 16, dx, st0);
        for (int nc : {1, 5, 9}) {
            const double a = d3_time(st0, [&](cudaStream_t st) {
                bk::native_mxfp8_mmvq(dw.p, dx.p, dy.p, 3072, n_out, nc, st);
                m5::relu2_q8_1(dy.p, nullptr, q.p, (int64_t) nc * n_out, 30.f, st);
            });
            const double b = d3_time(st0, [&](cudaStream_t st) {
                bk::native_mxfp8_mmvq_relu2_q8_1(dw.p, dx.p, q.p, 3072, n_out, nc, 30.f, st);
            });
            std::printf("  n_out %4d ncols %2d: %7.2f | %7.2f  (%.3fx)\n", n_out, nc, a, b, b / a);
        }
    }
    std::printf("bench moe_plan_q8 (us a call, graph of %d): separate | fused | fused+tally\n", kD3Calls);
    std::vector<unsigned long long> tab(512, 0);
    for (int e = 0; e < 512; ++e) if (e < 384) tab[e] = 0x10000000ULL + (unsigned long long) e * 4096ULL;
    DBuf<unsigned long long> d_tab(0, 512), ptr(0, 320);
    d_tab.up(tab);
    DBuf<int32_t> ids(0, 320), start(0, 322), ng(0, 1), dst(0, 320), tok(0, 320);
    DBuf<uint32_t> tally(0, 512);
    tally.up(std::vector<uint32_t>(512, 0u));
    DBuf<float> lat(0, 32 * 768);
    DBuf<uint8_t> q8(0, 32 * 24 * 36);
    std::vector<int32_t> hids(320);
    for (int i = 0; i < 320; ++i) hids[i] = (int32_t) g.below(512);
    ids.up(hids);
    for (int rows : {1, 4, 8, 16, 32}) {
        const double a = d3_time(st0, [&](cudaStream_t st) {
            bk::native_quantize_q8_1(lat.p, q8.p, 768, rows, st);
            bk::moe_plan(ids.p, rows, 10, 512, d_tab.p, ptr.p, start.p, ng.p, dst.p, tok.p, st);
        });
        const double b = d3_time(st0, [&](cudaStream_t st) {
            m5::moe_plan_q8(ids.p, rows, d_tab.p, lat.p, q8.p, ptr.p, start.p, ng.p, dst.p, tok.p, st);
        });
        const double c = d3_time(st0, [&](cudaStream_t st) {
            m5::moe_plan_q8(ids.p, rows, d_tab.p, lat.p, q8.p, ptr.p, start.p, ng.p, dst.p, tok.p, st, tally.p);
        });
        std::printf("  rows %2d: %6.2f | %6.2f | %6.2f  (%.3fx)\n", rows, a, b, c, c / b);
    }
    std::printf("bench pair_down 80%% zero (us a call, graph of %d): dense | paired\n", kD3Calls);
    for (int K : {2048, 6144}) {
        const size_t wbytes = 3072ull * (size_t) (K / 128) * 132;
        const auto hw = mx_rows(g, 3072, K);
        DBuf<uint8_t> dw0(0, wbytes), dw1(0, wbytes), scr(0, wbytes + 64), dq(0, (size_t) 32 * (K / 32) * 36);
        DBuf<float> dx(0, (size_t) 32 * K), dy(0, (size_t) 32 * 3072);
        dw0.up(hw);
        dw1.up(hw);
        bool packed = false;
        (void) bk::native_mxfp8_pairs(dw1.p, K, scr.p, scr.n, packed);
        std::vector<float> hx((size_t) 32 * K, 0.f);
        for (size_t i = 0; i < hx.size(); ++i) if (g.below(100) < 20) hx[i] = g.uni(0.f, 4.f);
        dx.up(hx);
        bk::native_quantize_q8_1(dx.p, dq.p, K, 32, st0);
        CK(cudaStreamSynchronize(st0));
        for (int nc : {1, 2, 4, 32}) {
            const double a = d3_time(st0, [&](cudaStream_t st) {
                bk::native_mxfp8_mmvq(dw0.p, dq.p, dy.p, K, 3072, nc, st);
            });
            const double b = d3_time(st0, [&](cudaStream_t st) {
                if (nc == 32) bk::native_mxfp8_full32(dw1.p, dq.p, dy.p, K, 3072, true, scr.p, scr.n, st);
                else bk::native_mxfp8_paired_mmvq(dw1.p, dq.p, dy.p, K, nc, st);
            });
            std::printf("  K %4d nc %2d: %6.2f | %6.2f  (%.3fx)\n", K, nc, a, b, b / a);
        }
    }
    std::printf("bench full32 unpaired (us a call, graph of %d): mmvq | full32\n", kD3Calls);
    for (auto sh : {std::pair{3072, 9216}, std::pair{3072, 2560}, std::pair{3072, 2048}, std::pair{3072, 6144},
                    std::pair{1536, 3072}, std::pair{2048, 3072}, std::pair{6144, 3072}}) {
        DBuf<uint8_t> dw(0, (size_t) sh.second * (sh.first / 128) * 132), dq(0, (size_t) 32 * (sh.first / 32) * 36),
            scr(0, (size_t) sh.first * 36 + 256);
        DBuf<float> dy(0, (size_t) 32 * sh.second);
        dw.up(mx_rows(g, sh.second, sh.first));
        q8_rows(g, 0, sh.first, 32, dq, st0);
        const double a = d3_time(st0, [&](cudaStream_t st) {
            bk::native_mxfp8_mmvq(dw.p, dq.p, dy.p, sh.first, sh.second, 32, st);
        });
        const double b = d3_time(st0, [&](cudaStream_t st) {
            (void) bk::native_mxfp8_full32(dw.p, dq.p, dy.p, sh.first, sh.second, false, scr.p, scr.n, st);
        });
        std::printf("  %4d x %4d: %6.2f | %6.2f  (%.3fx)\n", sh.first, sh.second, a, b, b / a);
    }
}

// The MoE block's router and latent projection (3072 x 512 BF16 gate, 768 x 3072 BF16 lat_down, sigmoid top-10) three
// ways over the decode windows router_select_latent takes:
//   A: bf16_gemv_fp32_mmvf_pair (router + lat_down) + router_select        (body_tp2 before)
//   B: router_logits_3072 (1-4 rows) / router_logits_bf16 + router_select_latent   (body_tp2 now, the 1-GPU order)
//   C: bf16_gemv_fp32_mmvf_multi (router) + router_select_latent           (A's bits, the choice fused with lat_down)
// C must give A's logits, ids, weights and latent bit for bit; B the logits, ids and weights of router_logits_bf16 (and
// of the FP32-gate router_logits) + router_select, and A's latent.
struct RouterLatent {
    static constexpr int kE = 512, kD = 3072, kL = 768, kK = 10, kMaxRows = 32;
    DBuf<uint16_t> gate{0, (size_t) kE * kD}, lat{0, (size_t) kL * kD};
    DBuf<float> gate_f{0, (size_t) kE * kD}, bias{0, kE}, x{0, (size_t) kMaxRows * kD};
    bk::RouterArgs ra{kE, kD, kK, 2.5f, bk::RouterGate::Sigmoid, 0.f, {}};
    explicit RouterLatent(Rng& g) {
        std::vector<uint16_t> gb((size_t) kE * kD), lb((size_t) kL * kD);
        for (auto& v : gb) v = bf16_rne(g.uni(-0.05f, 0.05f));
        for (int e : {5, 120}) std::memcpy(&gb[(size_t) (e + 200) * kD], &gb[(size_t) e * kD], kD * 2);   // logit ties
        for (auto& v : lb) v = bf16_rne(g.uni(-0.03f, 0.03f));
        std::vector<float> gf(gb.size()), hb(kE), hx((size_t) kMaxRows * kD);
        for (size_t i = 0; i < gb.size(); ++i) { const uint32_t u = (uint32_t) gb[i] << 16; std::memcpy(&gf[i], &u, 4); }
        for (int e = 0; e < kE; ++e) hb[e] = g.uni(-0.02f, 0.02f);
        for (int e : {5, 120}) hb[e] = hb[e + 200] = 0.5f;   // the biased ties inside the top 10
        for (float& v : hx) v = g.uni(-1.f, 1.f);
        gate.up(gb); lat.up(lb); gate_f.up(gf); bias.up(hb); x.up(hx);
    }
    void a(int rows, float* rlog, int32_t* ids, float* rw, float* y, cudaStream_t st) const {
        bk::bf16_gemv_fp32_mmvf_pair(x.p, kD, gate.p, rlog, kE, kE, lat.p, y, kL, kL, kD, rows, st);
        bk::router_select(rlog, bias.p, rows, ra, ids, rw, st);
    }
    void b(int rows, float* rlog, int32_t* ids, float* rw, float* y, cudaStream_t st) const {
        if (rows <= 4) bk::router_logits_3072(x.p, gate.p, rows, rlog, st);
        else bk::router_logits_bf16(x.p, gate.p, rows, ra, rlog, st);
        bk::router_select_latent(rlog, bias.p, rows, ra.weight_scale, ids, rw, x.p, lat.p, y, st);
    }
    void c(int rows, float* rlog, int32_t* ids, float* rw, float* y, cudaStream_t st) const {
        bk::bf16_gemv_fp32_mmvf_multi(x.p, kD, gate.p, rlog, kE, kD, kE, rows, st);
        bk::router_select_latent(rlog, bias.p, rows, ra.weight_scale, ids, rw, x.p, lat.p, y, st);
    }
};

struct RouteOut {
    DBuf<float> rlog{0, (size_t) RouterLatent::kMaxRows * RouterLatent::kE},
        rw{0, (size_t) RouterLatent::kMaxRows * RouterLatent::kK}, y{0, (size_t) RouterLatent::kMaxRows * RouterLatent::kL};
    DBuf<int32_t> ids{0, (size_t) RouterLatent::kMaxRows * RouterLatent::kK};
    void poison(cudaStream_t st) {   // every output must be written
        CK(cudaMemsetAsync(rlog.p, 0xff, rlog.n * 4, st));
        CK(cudaMemsetAsync(rw.p, 0xff, rw.n * 4, st));
        CK(cudaMemsetAsync(y.p, 0xff, y.n * 4, st));
        CK(cudaMemsetAsync(ids.p, 0xff, ids.n * 4, st));
    }
};

template <class T>
int diff_words(const DBuf<T>& p, const DBuf<T>& q, size_t n) {
    const auto a = p.down(n), b = q.down(n);
    int d = 0;
    for (size_t i = 0; i < n; ++i) d += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
    return d;
}

void test_router_latent(cudaStream_t st) {
    using RL = RouterLatent;
    Rng g{0x3072a1u};
    const RL rl(g);
    RouteOut oa, ob, oc, oref;
    DBuf<float> rlog_f(0, (size_t) RL::kMaxRows * RL::kE);
    CK(cudaSetDevice(0));
    for (int rows : {1, 2, 3, 4, 6, 8, 12, 16, 32}) {
        expect(bk::router_select_latent_rows(rows), "router_select_latent_rows(%d)", rows);
        for (RouteOut* o : {&oa, &ob, &oc, &oref}) o->poison(st);
        rl.a(rows, oa.rlog.p, oa.ids.p, oa.rw.p, oa.y.p, st);
        rl.b(rows, ob.rlog.p, ob.ids.p, ob.rw.p, ob.y.p, st);
        rl.c(rows, oc.rlog.p, oc.ids.p, oc.rw.p, oc.y.p, st);
        bk::router_logits_bf16(rl.x.p, rl.gate.p, rows, rl.ra, oref.rlog.p, st);
        bk::router_select(oref.rlog.p, rl.bias.p, rows, rl.ra, oref.ids.p, oref.rw.p, st);
        bk::router_logits(rl.x.p, rl.gate_f.p, rows, rl.ra, rlog_f.p, st);
        CK(cudaStreamSynchronize(st));
        const size_t nl = (size_t) rows * RL::kE, nk = (size_t) rows * RL::kK, ny = (size_t) rows * RL::kL;
        const int cl = diff_words(oc.rlog, oa.rlog, nl), ci = diff_words(oc.ids, oa.ids, nk),
                  cw = diff_words(oc.rw, oa.rw, nk), cy = diff_words(oc.y, oa.y, ny);
        expect(cl == 0 && ci == 0 && cw == 0 && cy == 0,
               "router C (mmvf_multi + router_select_latent) rows=%d vs A (mmvf_pair + router_select): %d logits, %d ids, "
               "%d weights, %d latent differ", rows, cl, ci, cw, cy);
        const int bl = diff_words(ob.rlog, oref.rlog, nl), bi = diff_words(ob.ids, oref.ids, nk),
                  bw = diff_words(ob.rw, oref.rw, nk), by = diff_words(ob.y, oa.y, ny), bf = diff_words(ob.rlog, rlog_f, nl);
        expect(bl == 0 && bi == 0 && bw == 0 && by == 0 && bf == 0,
               "router B (%s + router_select_latent) rows=%d vs router_logits_bf16 + router_select: %d logits (%d vs the "
               "FP32 gate), %d ids, %d weights differ; latent vs A: %d differ", rows <= 4 ? "router_logits_3072" :
               "router_logits_bf16", rows, bl, bf, bi, bw, by);
        // B against A: the logits' order differs (router vs mmvf columns), so this is information, not a check
        const int al = diff_words(ob.rlog, oa.rlog, nl), ai = diff_words(ob.ids, oa.ids, nk), aw = diff_words(ob.rw, oa.rw, nk);
        std::printf("INFO router B vs A rows=%d: %d of %zu logits, %d of %zu ids, %d weights differ in bits\n", rows, al, nl,
                    ai, nk, aw);
    }
}

void bench_router_latent(cudaStream_t st0) {
    using RL = RouterLatent;
    Rng g{0xb3072u};
    const RL rl(g);
    RouteOut o;
    std::printf("bench router + lat_down (us a call, a graph of %d, best of 5): A mmvf_pair + select | B router_3072 + "
                "select_latent | C mmvf_multi + select_latent\n", kD3Calls);
    for (int rows : {1, 2, 3, 4, 6, 8, 12, 16, 32}) {
        const double a = d3_time(st0, [&](cudaStream_t st) { rl.a(rows, o.rlog.p, o.ids.p, o.rw.p, o.y.p, st); });
        const double b = d3_time(st0, [&](cudaStream_t st) { rl.b(rows, o.rlog.p, o.ids.p, o.rw.p, o.y.p, st); });
        const double c = d3_time(st0, [&](cudaStream_t st) { rl.c(rows, o.rlog.p, o.ids.p, o.rw.p, o.y.p, st); });
        std::printf("  rows %2d: A %6.2f | B %6.2f (%.3fx) | C %6.2f (%.3fx)\n", rows, a, b, b / a, c, c / a);
    }
}
