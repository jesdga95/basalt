// Optional --bench comparison using the parity test's geometry and device buffers.
void run_bench() {
    const int n_embd = 5120, n_ff = 2304, E = 384, k = 8;
    const int ts[] = {512, 2048, 8192};
    const std::pair<int, int> fmts[] = {
        {GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_S},     {GGML_TYPE_IQ1_S, GGML_TYPE_Q2_K},
        {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XXS}, {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_XXS},
        {GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XS},   {GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_S},
        {GGML_TYPE_Q2_K, GGML_TYPE_Q2_K},       {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_XXS},
        {GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_S},     {GGML_TYPE_IQ2_XXS, GGML_TYPE_MXFP4},
        {GGML_TYPE_IQ2_XS, GGML_TYPE_MXFP4},    {GGML_TYPE_IQ2_S, GGML_TYPE_MXFP4},
        {GGML_TYPE_IQ3_XXS, GGML_TYPE_MXFP4},
    };
    const int max_T = 8192;
    const int64_t max_pairs = (int64_t) max_T * k;

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> hx((size_t) max_T * n_embd);
    for (float& v : hx) v = nd(rng);
    std::vector<int32_t> h_ids((size_t) max_pairs);
    for (int t = 0; t < max_T; ++t) {
        const int base = (t * 29) % E;
        for (int s = 0; s < k; ++s) h_ids[(size_t) t * k + s] = (base + s * 47) % E;
    }

    DevBuf d_x(hx.size() * 4), d_ids(h_ids.size() * 4);
    ck(cudaMemcpy(d_x.p, hx.data(), d_x.bytes, cudaMemcpyHostToDevice), "bench x");
    ck(cudaMemcpy(d_ids.p, h_ids.data(), d_ids.bytes, cudaMemcpyHostToDevice), "bench ids");

    cudaEvent_t ev0, ev1;
    ck(cudaEventCreate(&ev0), "ev0");
    ck(cudaEventCreate(&ev1), "ev1");
    mmq::Context ctx;

    std::printf("\n=== moe_iq vs moe_mmq ABBA bench (E=%d, k=%d, n_embd=%d, n_ff=%d) ===\n", E, k, n_embd, n_ff);
    std::printf("  FLOPs = 6 * T * k * n_embd * n_ff; Bytes = active_E * blob_bytes + act(T,n_embd) + 2*act(T*k,n_ff) + 4*T*k*n_embd\n");
    std::printf("%-16s %5s | %8s %8s %7s %7s | %8s %8s %7s | %7s\n", "format", "T", "iq_B1 us", "iq_B2 us", "GB/s",
                "TFLOP/s", "mmq_A1", "mmq_A2", "TFLOP/s", "speedup");

    for (const auto& [gu_t, d_t] : fmts) {
        const iq::Geom g = make_geom(gu_t, d_t, n_embd, n_ff, 7.0f);
        const size_t bb = blob_bytes(g);
        const size_t stride = (bb + 255) & ~size_t(255);
        DevBuf d_blobs((size_t) E * stride);
        // Fill one template blob on host and replicate across E experts to keep setup fast.
        std::vector<uint8_t> one(stride, 0);
        fill_blob(g, one.data(), rng);
        for (int e = 0; e < E; ++e)
            ck(cudaMemcpy(d_blobs.as<uint8_t>() + (size_t) e * stride, one.data(), stride, cudaMemcpyHostToDevice),
               "bench blob");

        std::vector<const void*> h_ptrs((size_t) E, nullptr);
        std::vector<const void*> h_wgu((size_t) E), h_wdn((size_t) E);
        for (int e = 0; e < E; ++e) {
            const uint8_t* ptr = d_blobs.as<uint8_t>() + (size_t) e * stride;
            h_ptrs[(size_t) e] = ptr;
            h_wgu[(size_t) e] = ptr;
            h_wdn[(size_t) e] = ptr + g.down_off;
        }
        DevBuf d_ptrs((size_t) E * sizeof(const void*));
        DevBuf d_wgu((size_t) E * sizeof(void*)), d_wdn((size_t) E * sizeof(void*));
        ck(cudaMemcpy(d_ptrs.p, h_ptrs.data(), d_ptrs.bytes, cudaMemcpyHostToDevice), "bench ptrs");
        ck(cudaMemcpy(d_wgu.p, h_wgu.data(), d_wgu.bytes, cudaMemcpyHostToDevice), "bench wgu");
        ck(cudaMemcpy(d_wdn.p, h_wdn.data(), d_wdn.bytes, cudaMemcpyHostToDevice), "bench wdn");

        DevBuf d_xa(iq::act_bytes(max_T, n_embd)), d_scr(iq::group_bytes(max_pairs, E));
        DevBuf d_slot((size_t) max_pairs * 4), d_src((size_t) max_pairs * 4);
        DevBuf d_ha(iq::act_bytes(max_pairs, n_ff)), d_dm((size_t) max_pairs * n_embd * 4);

        const int64_t mmq_chunk = 16384;
        DevBuf dm_xq_tok(mmq::q8_bytes(max_T, n_embd)), dm_xq1(mmq::q8_bytes(mmq_chunk, n_embd));
        DevBuf dm_xq2(mmq::q8_bytes(mmq_chunk, n_ff)), dm_gu((size_t) mmq_chunk * 2 * n_ff * 4);
        DevBuf dm_id((size_t) max_pairs * 4);
        mmq::iota(dm_id.as<int32_t>(), max_pairs, nullptr);
        mmq::load(gu_t, 2 * n_ff);
        mmq::load(d_t, n_embd);

        for (int T : ts) {
            const int64_t np = (int64_t) T * k;
            const int iters = (T >= 4096) ? 10 : 20;

            auto run_iq = [&]() {
                iq::quantize_act(d_x.as<float>(), T, n_embd, d_xa.p, nullptr);
                iq::group(d_ids.as<int32_t>(), np, k, E, d_ptrs.as<const void*>(), d_scr.p, d_slot.as<int32_t>(),
                          d_src.as<int32_t>(), nullptr, nullptr);
                iq::run(g, E, np, d_ptrs.as<const void*>(), d_scr.p, d_xa.p, d_src.as<int32_t>(), d_ha.p,
                               d_dm.as<float>(), nullptr, nullptr);
            };
            auto time_us = [&](auto&& fn, const char* tag) {
                fn();
                ck(cudaDeviceSynchronize(), tag);
                ck(cudaEventRecord(ev0), "ev0");
                for (int it = 0; it < iters; ++it) fn();
                ck(cudaEventRecord(ev1), "ev1");
                ck(cudaEventSynchronize(ev1), tag);
                float ms = 0.0f;
                ck(cudaEventElapsedTime(&ms, ev0, ev1), tag);
                return (double) ms * 1000.0 / iters;
            };

            // Build host-grouped bounds/tok for MMQ (in 32-expert launches matching prefill_ffn).
            std::vector<std::vector<int32_t>> by((size_t) E);
            for (int64_t i = 0; i < np; ++i) by[(size_t) h_ids[(size_t) i]].push_back((int32_t) (i / k));
            std::vector<int32_t> all_tok;
            all_tok.reserve((size_t) np);
            struct Batch {
                int e0, nb;
                int64_t pos, rows, max_r;
                size_t bnd_off;
            };
            std::vector<Batch> batches;
            std::vector<int32_t> all_bnd;
            int64_t pos = 0;
            for (int e0 = 0; e0 < E;) {
                int nb = 0;
                int64_t rows = 0, max_r = 0;
                const size_t bo = all_bnd.size();
                all_bnd.push_back(0);
                while (e0 + nb < E && nb < 32) {
                    const int64_t c = (int64_t) by[(size_t) (e0 + nb)].size();
                    if (nb > 0 && rows + c > mmq_chunk) break;
                    for (int32_t tk : by[(size_t) (e0 + nb)]) all_tok.push_back(tk);
                    rows += c;
                    max_r = std::max(max_r, c);
                    all_bnd.push_back((int32_t) rows);
                    ++nb;
                }
                if (rows > 0) batches.push_back({e0, nb, pos, rows, max_r, bo});
                pos += rows;
                e0 += nb;
            }
            DevBuf dm_tok(all_tok.size() * 4), dm_bnd(all_bnd.size() * 4);
            ck(cudaMemcpy(dm_tok.p, all_tok.data(), dm_tok.bytes, cudaMemcpyHostToDevice), "mmq btok");
            ck(cudaMemcpy(dm_bnd.p, all_bnd.data(), dm_bnd.bytes, cudaMemcpyHostToDevice), "mmq bbnd");

            auto run_mmq = [&]() {
                mmq::quantize(d_x.as<float>(), nullptr, dm_xq_tok.p, gu_t, n_embd, n_embd, T, nullptr);
                for (const Batch& b : batches) {
                    mmq::gather_q8(dm_xq_tok.p, T, dm_tok.as<int32_t>() + b.pos, dm_xq1.p, b.rows, n_embd, nullptr);
                    mmq::Product pgu;
                    pgu.w_ptrs = d_wgu.as<const void*>() + b.e0;
                    pgu.type = gu_t;
                    pgu.w_rows = 2 * n_ff;
                    pgu.w_cols = n_embd;
                    pgu.n = b.nb;
                    pgu.xq = dm_xq1.p;
                    pgu.bounds = dm_bnd.as<int32_t>() + b.bnd_off;
                    pgu.ids = dm_id.as<int32_t>();
                    pgu.total_rows = b.rows;
                    pgu.max_rows = b.max_r;
                    pgu.dst = dm_gu.as<float>();
                    pgu.ld_dst = 2 * n_ff;
                    ctx.run(pgu, nullptr);
                    mmq::swiglu_clamped_quantize(dm_gu.as<float>(), nullptr, dm_xq2.p, d_t, b.rows, n_ff, 7.0f,
                                                 nullptr);
                    mmq::Product pdn;
                    pdn.w_ptrs = d_wdn.as<const void*>() + b.e0;
                    pdn.type = d_t;
                    pdn.w_rows = n_embd;
                    pdn.w_cols = n_ff;
                    pdn.n = b.nb;
                    pdn.xq = dm_xq2.p;
                    pdn.bounds = dm_bnd.as<int32_t>() + b.bnd_off;
                    pdn.ids = dm_id.as<int32_t>() + b.pos;
                    pdn.total_rows = b.rows;
                    pdn.max_rows = b.max_r;
                    pdn.dst = d_dm.as<float>();
                    pdn.ld_dst = n_embd;
                    ctx.run(pdn, nullptr);
                }
            };
            const double a1 = time_us(run_mmq, "mmq A1");
            const double b1 = time_us(run_iq, "iq B1");
            const double b2 = time_us(run_iq, "iq B2");
            const double a2 = time_us(run_mmq, "mmq A2");
            const double us_mmq = 0.5 * (a1 + a2), us_iq = 0.5 * (b1 + b2);
            int active_e = 0;
            for (int e = 0; e < E; ++e) active_e += !by[(size_t) e].empty();
            const double flops = 6.0 * (double) np * (double) n_embd * (double) n_ff;
            const double bytes = (double) active_e * (double) bb + (double) iq::act_bytes(T, n_embd) +
                                 2.0 * (double) iq::act_bytes(np, n_ff) + (double) np * (double) n_embd * 4.0;
            char label[32];
            std::snprintf(label, sizeof(label), "%s/%s", type_name(gu_t), type_name(d_t));
            std::printf("%-16s %5d | %8.1f %8.1f %7.1f %7.1f | %8.1f %8.1f %7.1f | %6.2fx\n", label, T, b1, b2,
                        bytes / (us_iq * 1e3), flops / (us_iq * 1e6), a1, a2, flops / (us_mmq * 1e6), us_mmq / us_iq);
        }
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
}
