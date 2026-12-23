// src/models/mistral5/kernels/prefill_tp2_ops_test_turbo.inc - fused out_mxfp8, BF16 stream and moe_sort tests
// (included only by prefill_tp2_ops_test.cpp).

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

    // 6C: stream_step_pf (FP32 update, and reads alone) and stream_step_bf16_halves_pf against streams.cu's stream_step
    // on the same values: the streams the same bits, the reads within FP32 rounding of the norm's sum
    for (const int Wr : {W, kWide})
    for (int rows : {1, 17, 300}) {
        const int Wd = Wr, h = Wd / 2;
        const size_t st_n = (size_t) rows * m5::kStreams * Wd, nu = (size_t) rows * Wd;
        std::vector<float> h_s(st_n), h_u(nu);
        for (float& v : h_s) v = rng.uni(-1.0f, 1.0f);
        std::vector<uint16_t> h_lo((size_t) rows * h), h_hi((size_t) rows * h);
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < Wd; ++c) {
                const uint16_t b = __bfloat16_as_ushort(__float2bfloat16_rn(rng.uni(-1.0f, 1.0f)));
                (c < h ? h_lo[(size_t) r * h + c] : h_hi[(size_t) r * h + c - h]) = b;
                const uint32_t bits = (uint32_t) b << 16;
                std::memcpy(&h_u[(size_t) r * Wd + c], &bits, 4);
            }
        DBuf<float> ds_ref(0, st_n), ds_pf(0, st_n), du(0, nu), dy_ref(0, nu), dy_pf(0, nu);
        DBuf<uint16_t> dlo(0, h_lo.size()), dhi(0, h_hi.size());
        du.up(h_u); dlo.up(h_lo); dhi.up(h_hi);
        m5::StreamRead rd{d_log.p, d_norm.p, dy_ref.p, nullptr, nullptr, nullptr};
        const m5::PfStreamRead prd{{d_log.p, d_norm.p, dy_pf.p, nullptr, nullptr, nullptr}, nullptr};
        for (int kind = 0; kind < 3; ++kind) {   // 0: FP32 update, 1: the read alone, 2: BF16 halves
            ds_ref.up(h_s); ds_pf.up(h_s);
            m5::stream_step(ds_ref.p, kind == 1 ? nullptr : du.p, nullptr, kind == 1 ? nullptr : d_w.p,
                            kind == 1 ? nullptr : d_ret.p, kMaxForget, &rd, 1, kEps, rows, Wd, st);
            if (kind == 2)
                m5::stream_step_bf16_halves_pf(ds_pf.p, dlo.p, dhi.p, d_w.p, d_ret.p, kMaxForget, &prd, 1, kEps, rows, Wd,
                                               st);
            else
                m5::stream_step_pf(ds_pf.p, kind == 1 ? nullptr : du.p, nullptr, kind == 1 ? nullptr : d_w.p,
                                   kind == 1 ? nullptr : d_ret.p, kMaxForget, &prd, 1, kEps, rows, Wd, st);
            CK(cudaStreamSynchronize(st));
            const bool same = ds_ref.down() == ds_pf.down();
            const double md = max_abs_diff(dy_ref.down(), dy_pf.down());
            expect(same && md < 1e-5, "stream_step_pf %s R=%d W=%d vs stream_step: streams the same %d, read max diff %.2e",
                   kind == 0 ? "f32" : kind == 1 ? "read" : "bf16 halves", rows, Wd, (int) same, md);
        }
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
