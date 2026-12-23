// The attention at kHeads query heads (16 Nano, 32 Flash: two tiles of 16).
void test_attend_and_q8_parity(cudaStream_t st, int kHeads = 16) {
    constexpr int kTop = 2048;
    std::printf("sdsa_attend parity: %d heads\n", kHeads);
    const int64_t n_keys = 4096;
    const float scale = 1.0f / std::sqrt((float) kSdsaHeadDim);
    const int64_t ld_q = (int64_t) kHeads * kSdsaHeadDim + 2 * kSdsaHeadDim;

    std::vector<float> k_in = rnd((size_t) n_keys * kSdsaHeadDim, -3.f, 3.f, 301), v_in = rnd((size_t) n_keys * kSdsaHeadDim, -3.f, 3.f, 302);
    auto k_in2 = rnd((size_t) n_keys * kSdsaHeadDim, -2.f, 2.f, 305), v_in2 = rnd((size_t) n_keys * kSdsaHeadDim, -2.f, 2.f, 306);
    auto q_in = rnd((size_t) 16 * ld_q, -1.5f, 1.5f, 303);
    std::vector<int32_t> all_pos((size_t) n_keys), sel_h((size_t) 16 * kTop); std::iota(all_pos.begin(), all_pos.end(), 0);
    for (int r = 0; r < 16; ++r) for (int i = 0; i < kTop; ++i) sel_h[(size_t) r * kTop + i] = (int32_t) ((i * 2 + r) % n_keys);
    const std::vector<int32_t> qpos_h = {0, 31, 128, 2500, 127, 2047, 3999, 512, 3500, 64, 2048, 4095, 15, 1999, 3000, 2049};
    float *d_k = dev(k_in), *d_v = dev(v_in), *d_k2 = dev(k_in2), *d_v2 = dev(v_in2), *d_q = dev(q_in);
    int32_t *d_all_pos = dev(all_pos), *d_qpos = dev(qpos_h), *d_sel = dev(sel_h);
    void* d_scr = zeros<uint8_t>(attn_scratch_bytes(16, kHeads, kTop, n_keys));
    float *d_out = zeros<float>((size_t) 16 * kHeads * kSdsaHeadDim), *d_out_rows = zeros<float>((size_t) 16 * kHeads * kSdsaHeadDim);
    float* d_out1 = zeros<float>((size_t) kHeads * kSdsaHeadDim);
    const size_t q8_bytes = basalt::kernels::native_q8_1_bytes(kHeads * kSdsaHeadDim, 16);
    void *d_q8_fused = zeros<uint8_t>(q8_bytes), *d_q8_ref = zeros<uint8_t>(q8_bytes);

    for (KvFmt fmt : {KvFmt::Fp8, KvFmt::Int8, KvFmt::Bf16}) {
        SdsaCache cache{};
        cache.fmt = fmt;
        cache.kv = zeros<uint8_t>((size_t) n_keys * kv_row_bytes(fmt));
        kv_store(d_k, d_v, kSdsaHeadDim, d_all_pos, (int) n_keys, cache, st);

        for (int rows : {1, 4, 16}) {
            ck(cudaMemsetAsync(d_out, 0, (size_t) rows * kHeads * kSdsaHeadDim * sizeof(float), st), "zero out");
            ck(cudaMemsetAsync(d_q8_fused, 0, basalt::kernels::native_q8_1_bytes(kHeads * kSdsaHeadDim, rows), st), "zero q8f");
            ck(cudaMemsetAsync(d_q8_ref, 0, basalt::kernels::native_q8_1_bytes(kHeads * kSdsaHeadDim, rows), st), "zero q8r");
            sdsa_attend(d_q, ld_q, d_qpos, d_sel, rows, kHeads, kTop, scale, cache, n_keys, d_scr, d_out, st);
            sdsa_attend_q8_1(d_q, ld_q, d_qpos, d_sel, rows, kHeads, kTop, scale, cache, n_keys, d_scr, d_q8_fused, st);
            basalt::kernels::native_quantize_q8_1(d_out, d_q8_ref, kHeads * kSdsaHeadDim, rows, st);
            ck(cudaStreamSynchronize(st), "attend q8 parity");

            const size_t nb = basalt::kernels::native_q8_1_bytes(kHeads * kSdsaHeadDim, rows);
            const auto bf = host(static_cast<const uint8_t*>(d_q8_fused), nb);
            const auto br = host(static_cast<const uint8_t*>(d_q8_ref), nb);
            char msg[128];
            std::snprintf(msg, sizeof(msg), "sdsa_attend_q8_1 bit-exact vs sdsa_attend+quant (fmt=%d, rows=%d)", (int) fmt, rows);
            expect(bf == br, msg);
        }

        // Row-independence: row 3 (sparse 2048 keys) alone vs inside 16-row call
        sdsa_attend(d_q + 3 * ld_q, ld_q, d_qpos + 3, d_sel + 3 * kTop, 1, kHeads, kTop, scale, cache, n_keys, d_scr, d_out1, st);
        ck(cudaStreamSynchronize(st), "row independence");
        const auto h16 = host(d_out, (size_t) 16 * kHeads * kSdsaHeadDim);
        const auto h1 = host(d_out1, (size_t) kHeads * kSdsaHeadDim);
        bool row_indep = true;
        for (size_t i = 0; i < h1.size(); ++i)
            if (h1[i] != h16[(size_t) 3 * kHeads * kSdsaHeadDim + i]) row_indep = false;
        expect(row_indep, "sdsa_attend row-independent (rows=1 bit-exact vs rows=16)");

        if (fmt == KvFmt::Int8) {
            // Cross the score buffer boundary with a short tail. Each block must read its own query and choices.
            constexpr int limit = 1024, rows = limit + 1;
            const int width = kHeads * kSdsaHeadDim;
            const int pass = sdsa_pass_rows(limit, st, kHeads);
            expect(pass > 0 && pass <= limit, "sdsa_pass_rows: within the score buffer");
            std::vector<int32_t> sel((size_t) rows * kTop);
            for (int r = 0; r < rows; ++r)
                for (int j = 0; j < kTop; ++j) sel[(size_t) r * kTop + j] = 2 * j + ((r + j) & 1);
            auto* ids = dev(sel);
            auto* pos = dev(std::vector<int32_t>(rows, (int32_t) n_keys - 1));
            auto* query = dev(rnd((size_t) rows * ld_q, -1.5f, 1.5f, 311));
            auto* dst = zeros<float>((size_t) rows * width);
            const auto run = [&](int count) {
                ck(cudaMemsetAsync(dst, 0, (size_t) rows * width * sizeof(float), st), "clear prompt rows");
                for (int r = 0; r < rows; r += count)
                    sdsa_attend_rows(query + r * ld_q, ld_q, pos + r, ids + r * kTop, std::min(count, rows - r), kHeads,
                                     kTop, scale, cache, dst + r * width, st);
                ck(cudaStreamSynchronize(st), "split prompt rows");
                return host(dst, (size_t) rows * width);
            };
            const auto ref = run(limit);
            if (pass > 0) {
                const auto got = run(pass);
                expect(std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)) == 0, "prompt row passes: same bits");
            }
            cudaFree(ids), cudaFree(pos), cudaFree(query), cudaFree(dst);
        }

        // Whole-row prompt kernel sdsa_attend_rows vs chunked sdsa_attend (exact when nk <= 64) and FP64 reference
        // on all multi-chunk rows (nk > 64) — strictly tighter than comparing TC against BF16 sdsa_attend.
        ck(cudaMemsetAsync(d_out_rows, 0, (size_t) 16 * kHeads * kSdsaHeadDim * sizeof(float), st), "zero out_rows");
        sdsa_attend_rows(d_q, ld_q, d_qpos, d_sel, 16, kHeads, kTop, scale, cache, d_out_rows, st);
        ck(cudaStreamSynchronize(st), "attend_rows parity");
        const auto hrows = host(d_out_rows, (size_t) 16 * kHeads * kSdsaHeadDim);
        bool single_chunk_exact = true;
        for (int r = 0; r < 16; ++r) {
            if (std::min(qpos_h[(size_t) r] + 1, kTop) > 64) continue;
            for (int i = 0; i < kHeads * kSdsaHeadDim; ++i)
                if (hrows[(size_t) r * kHeads * kSdsaHeadDim + i] != h16[(size_t) r * kHeads * kSdsaHeadDim + i])
                    single_chunk_exact = false;
        }
        char rmsg[160];
        std::snprintf(rmsg, sizeof(rmsg), "sdsa_attend_rows single-chunk exact (fmt=%d)", (int) fmt);
        expect(single_chunk_exact, rmsg);

        // Multi-slot row_kv pointer table with distinct pooled-stride caches (cs != 0) on sdsa_attend_q8_1.
        {
            const int64_t cs = (int64_t) kv_row_bytes(fmt) + 192;
            SdsaCache c_a{}, c_b{};
            c_a.fmt = fmt; c_a.cs = cs; c_a.kv = zeros<uint8_t>((size_t) n_keys * cs);
            c_b.fmt = fmt; c_b.cs = cs; c_b.kv = zeros<uint8_t>((size_t) n_keys * cs);
            kv_store(d_k, d_v, kSdsaHeadDim, d_all_pos, (int) n_keys, c_a, st);
            kv_store(d_k2, d_v2, kSdsaHeadDim, d_all_pos, (int) n_keys, c_b, st);

            const uint8_t* h_tab[4] = {c_a.kv, c_b.kv, c_a.kv, c_b.kv};
            const uint8_t** d_tab = nullptr;
            ck(cudaMalloc((void**) &d_tab, sizeof(h_tab)), "malloc tab");
            ck(cudaMemcpyAsync(d_tab, h_tab, sizeof(h_tab), cudaMemcpyHostToDevice, st), "cpy tab");
            SdsaCache none = c_a;
            none.kv = nullptr;
            const size_t nb4 = basalt::kernels::native_q8_1_bytes(kHeads * kSdsaHeadDim, 4);
            const size_t row_q8_b = basalt::kernels::native_q8_1_bytes(kHeads * kSdsaHeadDim, 1);
            ck(cudaMemsetAsync(d_q8_fused, 0, nb4, st), "zero q8 tab");
            sdsa_attend_q8_1(d_q, ld_q, d_qpos, d_sel, 4, kHeads, kTop, scale, none, n_keys, d_scr, d_q8_fused, st, d_tab);

            for (int r = 0; r < 4; ++r) {
                const SdsaCache& cr = (r & 1) ? c_b : c_a;
                sdsa_attend(d_q + (size_t) r * ld_q, ld_q, d_qpos + r, d_sel + (size_t) r * kTop, 1, kHeads, kTop, scale, cr,
                            n_keys, d_scr, d_out1, st);
                basalt::kernels::native_quantize_q8_1(d_out1, static_cast<uint8_t*>(d_q8_ref) + (size_t) r * row_q8_b,
                                                      kHeads * kSdsaHeadDim, 1, st);
            }
            ck(cudaStreamSynchronize(st), "row_kv q8 parity");
            const auto b_tab = host(static_cast<const uint8_t*>(d_q8_fused), nb4);
            const auto b_ref = host(static_cast<const uint8_t*>(d_q8_ref), nb4);
            std::snprintf(rmsg, sizeof(rmsg), "sdsa_attend_q8_1 row_kv multi-cache strided bit-exact (fmt=%d)", (int) fmt);
            expect(b_tab == b_ref, rmsg);

            // Also test 4-byte-only stride fallback (not 16-byte aligned).
            const int64_t cs4 = (int64_t) kv_row_bytes(fmt) + 4;
            SdsaCache c_u4{};
            c_u4.fmt = fmt; c_u4.cs = cs4; c_u4.kv = zeros<uint8_t>((size_t) n_keys * cs4);
            kv_store(d_k, d_v, kSdsaHeadDim, d_all_pos, (int) n_keys, c_u4, st);
            sdsa_attend(d_q + 3 * ld_q, ld_q, d_qpos + 3, d_sel + 3 * kTop, 1, kHeads, kTop, scale, c_u4, n_keys, d_scr,
                        d_out1, st);
            ck(cudaStreamSynchronize(st), "unaligned cs4 parity");
            std::snprintf(rmsg, sizeof(rmsg), "sdsa_attend 4B-strided fallback bit-exact (fmt=%d)", (int) fmt);
            expect(host(d_out1, (size_t) kHeads * kSdsaHeadDim) == h1, rmsg);

            cudaFree(d_tab);
            cudaFree(c_a.kv);
            cudaFree(c_b.kv);
            cudaFree(c_u4.kv);
        }

        // FP64 CPU reference on row 3 (sparse top_k=2048) against stored cache rows.
        const auto h_kv = host(cache.kv, (size_t) n_keys * kv_row_bytes(fmt));
        const size_t rb = kv_row_bytes(fmt);
        auto decode_vec = [&](int64_t key, int part, double out_v[kSdsaHeadDim]) {
            const uint8_t* row = h_kv.data() + (size_t) key * rb;
            if (fmt == KvFmt::Bf16) {
                const uint16_t* bp = reinterpret_cast<const uint16_t*>(row) + part * kSdsaHeadDim;
                for (int d = 0; d < kSdsaHeadDim; ++d) out_v[d] = (double) host_bf16(bp[d]);
            } else {
                float sc[4];
                std::memcpy(sc, row + 2 * kSdsaHeadDim, sizeof(sc));
                for (int d = 0; d < kSdsaHeadDim; ++d) {
                    const uint8_t c = row[part * kSdsaHeadDim + d];
                    const double raw = fmt == KvFmt::Fp8 ? (double) host_e4m3(c) : (double) (int8_t) c;
                    out_v[d] = raw * (double) sc[part * 2 + (d >= 128 ? 1 : 0)];
                }
            }
        };
        // Check ALL multi-chunk rows (nk > 64) against FP64 for sdsa_attend_rows (strictly < 5e-3)
        // and row 3 (nk = 2048) against FP64 for both sdsa_attend and sdsa_attend_rows.
        double max_abs = 0.0, max_rel = 0.0, max_abs_rows = 0.0, max_abs_mc = 0.0, mc_bf16_diff = 0.0;
        for (int r = 0; r < 16; ++r) {
            const int nk_r = std::min(qpos_h[(size_t) r] + 1, kTop);
            if (nk_r <= 64) continue;
            for (int h = 0; h < kHeads; ++h) {
                std::vector<double> scores((size_t) nk_r);
                double mx = -1e300, sum = 0.0, acc[kSdsaHeadDim] = {};
                for (int ki = 0; ki < nk_r; ++ki) {
                    const int64_t key = qpos_h[(size_t) r] + 1 > kTop ? sel_h[(size_t) r * kTop + ki] : ki;
                    double kv_k[kSdsaHeadDim]; decode_vec(key, 0, kv_k);
                    double dot = 0.0;
                    for (int d = 0; d < kSdsaHeadDim; ++d) dot += (double) q_in[(size_t) r * ld_q + h * kSdsaHeadDim + d] * kv_k[d];
                    scores[(size_t) ki] = dot * (double) scale; mx = std::max(mx, scores[(size_t) ki]);
                }
                for (int ki = 0; ki < nk_r; ++ki) {
                    const int64_t key = qpos_h[(size_t) r] + 1 > kTop ? sel_h[(size_t) r * kTop + ki] : ki;
                    const double w = std::exp(scores[(size_t) ki] - mx); sum += w;
                    double kv_v[kSdsaHeadDim]; decode_vec(key, 1, kv_v);
                    for (int d = 0; d < kSdsaHeadDim; ++d) acc[d] += w * kv_v[d];
                }
                double norm_max = 0.0;
                for (int d = 0; d < kSdsaHeadDim; ++d) norm_max = std::max(norm_max, std::fabs(acc[d] / sum));
                for (int d = 0; d < kSdsaHeadDim; ++d) {
                    const double ref = acc[d] / sum; const size_t ii = ((size_t) r * kHeads + h) * kSdsaHeadDim + d;
                    const double er = std::fabs((double) hrows[ii] - ref);
                    max_abs_mc = std::max(max_abs_mc, er);
                    mc_bf16_diff = std::max(mc_bf16_diff, std::fabs((double) hrows[ii] - (double) h16[ii]));
                    if (r == 3) {
                        const double err = std::fabs((double) h1[(size_t) h * kSdsaHeadDim + d] - ref);
                        max_abs = std::max(max_abs, err); max_rel = std::max(max_rel, err / (norm_max + 1e-2));
                        max_abs_rows = std::max(max_abs_rows, er);
                    }
                }
            }
        }
        std::printf("sdsa_attend fp64 parity (fmt=%d, nk=2048): max_abs=%.3e max_rel=%.3e rows_max_abs=%.3e mc_rows_max_abs=%.3e mc_bf16_diff=%.3e\n",
                    (int) fmt, max_abs, max_rel, max_abs_rows, max_abs_mc, mc_bf16_diff);
        expect(max_abs < 5e-3 && max_rel < 1e-2 && max_abs_rows < 5e-3 && (fmt == KvFmt::Bf16 ? mc_bf16_diff : max_abs_mc) < 5e-3, "sdsa_attend vs fp64 reference");
        cudaFree(cache.kv);
    }

    for (void* p : {(void*) d_k, (void*) d_v, (void*) d_k2, (void*) d_v2, (void*) d_q, (void*) d_all_pos, (void*) d_qpos,
                    (void*) d_sel, d_scr, (void*) d_out, (void*) d_out_rows, (void*) d_out1, d_q8_fused, d_q8_ref})
        cudaFree(p);
}

// TP=2 8-head specialization parity: sdsa_attend and sdsa_attend_rows at heads=8 vs FP64 CPU ref
// and bit-exact vs heads=16 padded with 8 zero heads (across Fp8, Int8, Bf16).
void test_attend_h8_parity(cudaStream_t st) {
    constexpr int kH8 = 8, kH16 = 16, kTop = 2048, kRows = 4;
    const int64_t n_keys = 3072;
    const float scale = 1.0f / std::sqrt((float) kSdsaHeadDim);
    const auto k_in = rnd((size_t) n_keys * kSdsaHeadDim, -1.f, 1.f, 901);
    const auto v_in = rnd((size_t) n_keys * kSdsaHeadDim, -1.f, 1.f, 902);
    const auto q8_raw = rnd((size_t) kRows * kH8 * kSdsaHeadDim, -1.f, 1.f, 903);
    std::vector<float> q16_in((size_t) kRows * kH16 * kSdsaHeadDim, 0.f);
    for (int r = 0; r < kRows; ++r)
        std::memcpy(&q16_in[(size_t) r * kH16 * kSdsaHeadDim], &q8_raw[(size_t) r * kH8 * kSdsaHeadDim],
                    (size_t) kH8 * kSdsaHeadDim * sizeof(float));
    std::vector<int32_t> all_pos((size_t) n_keys), qpos = {127, 511, 2047, 3071};
    std::iota(all_pos.begin(), all_pos.end(), 0);
    std::vector<int32_t> sel_h((size_t) kRows * kTop);
    for (int r = 0; r < kRows; ++r)
        for (int i = 0; i < kTop; ++i) sel_h[(size_t) r * kTop + i] = (int32_t) ((i * 3 + r * 5) % (qpos[r] + 1));
    float *dk = dev(k_in), *dv = dev(v_in), *dq8 = dev(q8_raw), *dq16 = dev(q16_in);
    int32_t *d_all = dev(all_pos), *d_qpos = dev(qpos), *d_sel = dev(sel_h);
    float *o8 = zeros<float>((size_t) kRows * kH8 * kSdsaHeadDim), *o16 = zeros<float>((size_t) kRows * kH16 * kSdsaHeadDim);
    float *or8 = zeros<float>((size_t) kRows * kH8 * kSdsaHeadDim), *or16 = zeros<float>((size_t) kRows * kH16 * kSdsaHeadDim);
    void* scr = zeros<uint8_t>(std::max(attn_scratch_bytes(kRows, kH8, kTop, n_keys), attn_scratch_bytes(kRows, kH16, kTop, n_keys)));
    for (KvFmt fmt : {KvFmt::Fp8, KvFmt::Int8, KvFmt::Bf16}) {
        SdsaCache c{}; c.fmt = fmt; c.kv = zeros<uint8_t>((size_t) n_keys * kv_row_bytes(fmt));
        kv_store(dk, dv, kSdsaHeadDim, d_all, (int) n_keys, c, st);
        sdsa_attend(dq8, kH8 * kSdsaHeadDim, d_qpos, d_sel, kRows, kH8, kTop, scale, c, n_keys, scr, o8, st);
        sdsa_attend(dq16, kH16 * kSdsaHeadDim, d_qpos, d_sel, kRows, kH16, kTop, scale, c, n_keys, scr, o16, st);
        sdsa_attend_rows(dq8, kH8 * kSdsaHeadDim, d_qpos, d_sel, kRows, kH8, kTop, scale, c, or8, st);
        sdsa_attend_rows(dq16, kH16 * kSdsaHeadDim, d_qpos, d_sel, kRows, kH16, kTop, scale, c, or16, st);
        ck(cudaStreamSynchronize(st), "h8 attend");
        const auto h8 = host(o8, (size_t) kRows * kH8 * kSdsaHeadDim), h16 = host(o16, (size_t) kRows * kH16 * kSdsaHeadDim);
        const auto hr8 = host(or8, (size_t) kRows * kH8 * kSdsaHeadDim), hr16 = host(or16, (size_t) kRows * kH16 * kSdsaHeadDim);
        bool exact_a = true, exact_r = true;
        for (int r = 0; r < kRows; ++r)
            for (int i = 0; i < kH8 * kSdsaHeadDim; ++i) {
                if (std::memcmp(&h8[(size_t) r * kH8 * kSdsaHeadDim + i], &h16[(size_t) r * kH16 * kSdsaHeadDim + i], 4) != 0) exact_a = false;
                if (std::memcmp(&hr8[(size_t) r * kH8 * kSdsaHeadDim + i], &hr16[(size_t) r * kH16 * kSdsaHeadDim + i], 4) != 0) exact_r = false;
            }
        const auto hkv = host(c.kv, (size_t) n_keys * kv_row_bytes(fmt));
        const size_t rb = kv_row_bytes(fmt);
        auto dec = [&](int64_t key, int part, double out_v[kSdsaHeadDim]) {
            const uint8_t* row = hkv.data() + (size_t) key * rb;
            if (fmt == KvFmt::Bf16) {
                const uint16_t* bp = reinterpret_cast<const uint16_t*>(row) + part * kSdsaHeadDim;
                for (int d = 0; d < kSdsaHeadDim; ++d) out_v[d] = (double) host_bf16(bp[d]);
            } else {
                float sc[4];
                std::memcpy(sc, row + 2 * kSdsaHeadDim, sizeof(sc));
                for (int d = 0; d < kSdsaHeadDim; ++d) {
                    const uint8_t cd = row[part * kSdsaHeadDim + d];
                    out_v[d] = (fmt == KvFmt::Fp8 ? (double) host_e4m3(cd) : (double) (int8_t) cd) * (double) sc[part * 2 + (d >= 128)];
                }
            }
        };
        double max_abs = 0.0, max_abs_r = 0.0;
        for (int h = 0; h < kH8; ++h) {
            std::vector<double> scores((size_t) kTop);
            double mx = -1e300, sum = 0.0, acc[kSdsaHeadDim] = {};
            for (int ki = 0; ki < kTop; ++ki) {
                double kk[kSdsaHeadDim]; dec(sel_h[(size_t) 3 * kTop + ki], 0, kk);
                double dot = 0.0;
                for (int d = 0; d < kSdsaHeadDim; ++d) dot += (double) q8_raw[((size_t) 3 * kH8 + h) * kSdsaHeadDim + d] * kk[d];
                scores[(size_t) ki] = dot * scale; mx = std::max(mx, scores[(size_t) ki]);
            }
            for (int ki = 0; ki < kTop; ++ki) {
                const double w = std::exp(scores[(size_t) ki] - mx); sum += w;
                double vv[kSdsaHeadDim]; dec(sel_h[(size_t) 3 * kTop + ki], 1, vv);
                for (int d = 0; d < kSdsaHeadDim; ++d) acc[d] += w * vv[d];
            }
            for (int d = 0; d < kSdsaHeadDim; ++d) {
                const double ref = acc[d] / sum;
                max_abs = std::max(max_abs, std::fabs((double) h8[((size_t) 3 * kH8 + h) * kSdsaHeadDim + d] - ref));
                max_abs_r = std::max(max_abs_r, std::fabs((double) hr8[((size_t) 3 * kH8 + h) * kSdsaHeadDim + d] - ref));
            }
        }
        char msg[160];
        std::snprintf(msg, sizeof(msg), "sdsa_attend h8 vs h16-pad bit-exact & fp64 (fmt=%d max=%.2e rows=%.2e)", (int) fmt, max_abs, max_abs_r);
        expect(exact_a && exact_r && max_abs < 5e-3 && max_abs_r < 5e-3, msg);
        cudaFree(c.kv);
    }
    for (void* p : {(void*) dk, (void*) dv, (void*) dq8, (void*) dq16, (void*) d_all, (void*) d_qpos, (void*) d_sel,
                    (void*) o8, (void*) o16, (void*) or8, (void*) or16, scr}) cudaFree(p);
}

// A row's heads attend in tiles of kSdsaHeadTile, a block each: 32 heads give the bits of two calls of 16 heads on the
// halves of the query rows, for the chunked kernels (and their q8_1 output), the prompt rows' kernels (the tensor-core
// one past a chunk's keys, the small one within it) and every cache format.
void test_attend_head_tiles(cudaStream_t st) {
    constexpr int kH = 2 * kSdsaHeadTile, kHalf = kSdsaHeadTile, kTop = 2048, kRows = 16, D = kSdsaHeadDim;
    const int64_t n_keys = 4096, ld_q = (int64_t) kH * D + 2 * D;
    const float scale = 1.0f / std::sqrt((float) D);
    const auto k_in = rnd((size_t) n_keys * D, -3.f, 3.f, 1201), v_in = rnd((size_t) n_keys * D, -3.f, 3.f, 1202);
    const auto q_in = rnd((size_t) kRows * ld_q, -1.5f, 1.5f, 1203);
    std::vector<int32_t> all_pos((size_t) n_keys), sel_h((size_t) kRows * kTop);
    std::iota(all_pos.begin(), all_pos.end(), 0);
    for (int r = 0; r < kRows; ++r)
        for (int i = 0; i < kTop; ++i) sel_h[(size_t) r * kTop + i] = (int32_t) ((i * 2 + r) % n_keys);
    const std::vector<int32_t> qpos_h = {0, 31, 128, 2500, 127, 2047, 3999, 512, 3500, 64, 2048, 4095, 15, 1999, 3000, 2049};
    float *d_k = dev(k_in), *d_v = dev(v_in), *d_q = dev(q_in);
    int32_t *d_all = dev(all_pos), *d_qpos = dev(qpos_h), *d_sel = dev(sel_h);
    void* scr = zeros<uint8_t>(attn_scratch_bytes(kRows, kH, kTop, n_keys));
    float *o32 = zeros<float>((size_t) kRows * kH * D), *oa = zeros<float>((size_t) kRows * kHalf * D),
          *ob = zeros<float>((size_t) kRows * kHalf * D);
    const size_t q8b = basalt::kernels::native_q8_1_bytes(kH * D, kRows);
    void *q8_fused = zeros<uint8_t>(q8b), *q8_ref = zeros<uint8_t>(q8b);
    // out [rows][32][D] against the halves [rows][16][D]
    const auto halves_match = [&](const char* what, KvFmt fmt) {
        ck(cudaStreamSynchronize(st), what);
        const auto h = host(o32, (size_t) kRows * kH * D), a = host(oa, (size_t) kRows * kHalf * D), b = host(ob, (size_t) kRows * kHalf * D);
        bool same = true;
        for (int r = 0; r < kRows; ++r)
            for (int i = 0; i < kHalf * D; ++i) {
                same = same && std::memcmp(&h[(size_t) r * kH * D + i], &a[(size_t) r * kHalf * D + i], 4) == 0;
                same = same && std::memcmp(&h[(size_t) r * kH * D + kHalf * D + i], &b[(size_t) r * kHalf * D + i], 4) == 0;
            }
        char msg[160];
        std::snprintf(msg, sizeof(msg), "%s: 32 heads are the bits of two calls of 16 (fmt=%d)", what, (int) fmt);
        expect(same, msg);
    };
    for (KvFmt fmt : {KvFmt::Fp8, KvFmt::Int8, KvFmt::Bf16}) {
        SdsaCache c{};
        c.fmt = fmt;
        c.kv = zeros<uint8_t>((size_t) n_keys * kv_row_bytes(fmt));
        kv_store(d_k, d_v, D, d_all, (int) n_keys, c, st);
        sdsa_attend(d_q, ld_q, d_qpos, d_sel, kRows, kH, kTop, scale, c, n_keys, scr, o32, st);
        sdsa_attend(d_q, ld_q, d_qpos, d_sel, kRows, kHalf, kTop, scale, c, n_keys, scr, oa, st);
        sdsa_attend(d_q + kHalf * D, ld_q, d_qpos, d_sel, kRows, kHalf, kTop, scale, c, n_keys, scr, ob, st);
        halves_match("sdsa_attend", fmt);
        sdsa_attend(d_q, ld_q, d_qpos, d_sel, kRows, kH, kTop, scale, c, n_keys, scr, o32, st);
        sdsa_attend_q8_1(d_q, ld_q, d_qpos, d_sel, kRows, kH, kTop, scale, c, n_keys, scr, q8_fused, st);
        basalt::kernels::native_quantize_q8_1(o32, q8_ref, kH * D, kRows, st);
        ck(cudaStreamSynchronize(st), "q8 tiles");
        char msg[160];
        std::snprintf(msg, sizeof(msg), "sdsa_attend_q8_1 at 32 heads: native_quantize_q8_1's bits (fmt=%d)", (int) fmt);
        expect(host(static_cast<const uint8_t*>(q8_fused), q8b) == host(static_cast<const uint8_t*>(q8_ref), q8b), msg);
        sdsa_attend_rows(d_q, ld_q, d_qpos, d_sel, kRows, kH, kTop, scale, c, o32, st);
        sdsa_attend_rows(d_q, ld_q, d_qpos, d_sel, kRows, kHalf, kTop, scale, c, oa, st);
        sdsa_attend_rows(d_q + kHalf * D, ld_q, d_qpos, d_sel, kRows, kHalf, kTop, scale, c, ob, st);
        halves_match("sdsa_attend_rows", fmt);
        cudaFree(c.kv);
    }
    for (void* p : {(void*) d_k, (void*) d_v, (void*) d_q, (void*) d_all, (void*) d_qpos, (void*) d_sel, scr, (void*) o32,
                    (void*) oa, (void*) ob, q8_fused, q8_ref})
        cudaFree(p);
}
