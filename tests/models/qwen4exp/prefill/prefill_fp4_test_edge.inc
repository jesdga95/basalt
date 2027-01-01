// tests/models/qwen4exp/prefill/prefill_fp4_test_edge.inc - edge_activations() extracted from prefill_fp4_test.cpp.

// Edge activations through the quantizer and the gate/up product (the A4 reference in double), and the whole group path
// on those without the 1e30 tokens (SwiGLU of a 1e30 gate and up overflows by itself).
bool edge_activations(const std::vector<std::vector<uint8_t>>& host, const std::vector<const uint8_t*>& blob,
                      cudaStream_t s) {
    constexpr int R = 8;   // tokens: 0 zero, 1 zero sub-blocks between non-zero, 2 first half zero, 3 x 1e-30, 4 x 1e30,
                           // 5 one 1e30 sub-block in a 1e-30 token, 6 normal, 7 a lone 1e-30 value in a zero token
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) R * N);
    for (float& v : x) v = nd(rng);
    for (int c = 0; c < N; ++c) {
        float* t0 = x.data();
        float* t1 = x.data() + (size_t) N;
        float* t2 = x.data() + (size_t) 2 * N;
        float* t3 = x.data() + (size_t) 3 * N;
        float* t4 = x.data() + (size_t) 4 * N;
        float* t5 = x.data() + (size_t) 5 * N;
        float* t7 = x.data() + (size_t) 7 * N;
        t0[c] = 0.0f;
        if ((c / 16) % 2 == 1) t1[c] = 0.0f;
        if (c < N / 2) t2[c] = 0.0f;
        t3[c] *= 1e-30f;
        t4[c] *= 1e30f;
        t5[c] *= (c / 16 == 7) ? 1e30f : 1e-30f;
        t7[c] = c == 1234 ? 1e-30f : 0.0f;
    }
    Dev x_dev((size_t) R * N * 4);
    ck(cudaMemcpyAsync(x_dev.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice, s), "x");
    const int32_t bounds[2] = {0, R};
    Dev bd(8);
    ck(cudaMemcpyAsync(bd.p, bounds, 8, cudaMemcpyHostToDevice, s), "bounds");
    F4 f(R, 1);
    fp4::plan(bd.as<int32_t>(), 1, f.tox.as<int32_t>(), s);
    fp4::quantize(x_dev.as<float>(), nullptr, bd.as<int32_t>(), f.tox.as<int32_t>(), 1, f.a4x.p, f.gsx.as<float>(), N, N, R, s);
    Dev gu((size_t) R * 1280 * 4);
    ck(cudaMemsetAsync(gu.p, 0xff, gu.bytes, s), "clr");
    fp4::Product p;
    p.blob[0] = blob[0];
    p.w_off = 0; p.w_rows = 1280; p.w_cols = N; p.n = 1;
    p.a4 = f.a4x.p; p.gs = f.gsx.as<float>(); p.bounds = bd.as<int32_t>(); p.tile_off = f.tox.as<int32_t>();
    p.dst = gu.as<float>(); p.ld_dst = 1280; p.max_rows = R;
    fp4::run(p, s);
    ck(cudaStreamSynchronize(s), "sync edge");
    const std::vector<float> y = download(gu, (size_t) R * 1280);
    std::vector<float> w((size_t) 2 * FF * N);
    const auto* tr = ggml_get_type_traits(GGML_TYPE_NVFP4);
    for (int r = 0; r < 2 * FF; ++r) tr->to_float(host[0].data() + (size_t) r * GU_ROW, w.data() + (size_t) r * N, N);
    bool ok = true;
    std::vector<float> x4(N);
    for (int t = 0; t < R; ++t) {
        a4_round(x.data() + (size_t) t * N, x4.data(), N);
        double e2 = 0, r2 = 0;
        bool finite = true, zero = true;
        for (int o = 0; o < 1280; ++o) {
            double ref = 0;
            for (int c = 0; c < N; ++c) ref += (double) w[(size_t) o * N + c] * x4[(size_t) c];
            const float v = y[(size_t) t * 1280 + o];
            finite &= std::isfinite(v);
            zero &= v == 0.0f;
            e2 += ((double) v - ref) * ((double) v - ref);
            r2 += ref * ref;
        }
        const double rel = r2 > 0 ? std::sqrt(e2 / r2) : (e2 > 0 ? 1e30 : 0.0);
        // a token whose A4 reference is exactly zero must give exactly zero
        const bool ref_zero = r2 == 0;
        const bool good = finite && rel <= 1e-4 && (!ref_zero || zero);
        std::printf("  edge token %d: gate/up vs A4 reference rel rms %.3e, finite %s%s -> %s\n", t, rel, finite ? "yes" : "NO",
                    ref_zero ? ", reference exactly zero" : "", good ? "ok" : "FAIL");
        ok &= good;
    }
    // the whole path on the tokens without the huge values
    {
        const int keep[6] = {0, 1, 2, 3, 6, 7};
        constexpr int RK = 6;
        std::vector<float> xk((size_t) RK * N);
        for (int i = 0; i < RK; ++i) std::memcpy(xk.data() + (size_t) i * N, x.data() + (size_t) keep[i] * N, N * 4);
        Dev xk_dev(xk.size() * 4);
        ck(cudaMemcpyAsync(xk_dev.p, xk.data(), xk.size() * 4, cudaMemcpyHostToDevice, s), "x");
        Layer L;
        L.T = RK;
        L.E = 1;
        L.cnt = {RK};
        L.off = {0, RK};
        L.src.resize(RK);
        for (int i = 0; i < RK; ++i) L.src[(size_t) i] = i;
        L.order = {0};
        L.bh = {0, RK, 0, RK};
        // rows = T * K in the helpers: this layer has RK rows, so describe it with K = 1 rows by hand
        Dev src_dev((size_t) RK * 4), bdev(L.bh.size() * 4), dm((size_t) RK * N * 4);
        ck(cudaMemcpyAsync(src_dev.p, L.src.data(), RK * 4, cudaMemcpyHostToDevice, s), "src");
        ck(cudaMemcpyAsync(bdev.p, L.bh.data(), L.bh.size() * 4, cudaMemcpyHostToDevice, s), "bounds");
        F4 fk(RK, 1);
        fp4::quantize_tokens(xk_dev.as<float>(), RK, N, N, fk.a4x.p, fk.gsx.as<float>(), s);
        F4Run r(RK);
        ck(cudaMemsetAsync(dm.p, 0xff, dm.bytes, s), "clr");
        fp4::Group g;
        g.n_embd = N; g.ff = FF;
        g.n = 1;
        g.blob[0] = blob[0];
        g.bounds_host = L.bh.data();
        g.bounds_dev = bdev.as<int32_t>();
        g.ids = src_dev.as<int32_t>(); g.a4x = fk.a4x.p; g.gsx = fk.gsx.as<float>(); g.tokens = RK;
        g.down_off = DOWN_OFF; g.tail_off = TAIL_OFF;
        g.h = r.h.as<float>(); g.dm = dm.as<float>();
        g.a4h = r.a4h.p; g.gsh = r.gsh.as<float>(); g.toh = r.th.as<int32_t>(); g.rel = g.toh + (GROUP + 1);
        fp4::run_group(g, 1 << 20, s);
        ck(cudaStreamSynchronize(s), "sync edge path");
        const std::vector<float> o = download(dm, (size_t) RK * N);
        for (int i = 0; i < RK; ++i) {
            bool finite = true, zero = true;
            double mx = 0;
            for (int c = 0; c < N; ++c) {
                const float v = o[(size_t) i * N + c];
                finite &= std::isfinite(v);
                zero &= v == 0.0f;
                mx = std::max(mx, (double) std::fabs(v));
            }
            const bool must_zero = keep[i] == 0;   // the all-zero token
            const bool good = finite && (!must_zero || zero) && (keep[i] != 3 || mx < 1e-20);
            std::printf("  edge token %d through the whole path: finite %s, max |out| %.3e%s -> %s\n", keep[i],
                        finite ? "yes" : "NO", mx, must_zero ? " (must be exactly 0)" : "", good ? "ok" : "FAIL");
            ok &= good;
        }
    }
    return ok;
}

