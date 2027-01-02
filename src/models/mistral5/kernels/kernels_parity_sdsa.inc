// ---- 3. the sparse MQA ------------------------------------------------------------------------------------------------
// The value of element i of part (0 key, 1 value) of a host copy of a cache row.
double kv_host(const uint8_t* row, int part, int i, KvFmt f) {
    float s;
    std::memcpy(&s, row + 2 * kSdsaHeadDim + 4 * (part * 2 + (i >> 7)), 4);
    const uint8_t c = row[part * 256 + i];
    return (f == KvFmt::Fp8 ? e4m3(c) : (float) (int8_t) c) * (double) s;
}

#include "idx_batch_parity.inc"
#include "sdsa_store_parity.inc"

void test_sdsa(KvFmt fmt) {
    test_store_batch(fmt);
    const char* tag = fmt == KvFmt::Fp8 ? "fp8" : "int8";
    const int P = 300, heads = 16, D = kSdsaHeadDim, topk = 64, R = 6;
    const int64_t ld = 2 * D + 32;
    auto kv = rnd((size_t) P * ld, -3, 3, 41);
    std::vector<int32_t> pos(P);
    std::iota(pos.begin(), pos.end(), 0);
    SdsaCache c;
    c.fmt = fmt;
    c.kv = zeros<uint8_t>((size_t) P * kv_row_bytes(fmt));
    c.idx = zeros<uint8_t>((size_t) P * kIdxRowBytes);
    float* d_kv = dev(kv);
    int32_t* d_pos = dev(pos);
    kv_store(d_kv, d_kv + D, ld, d_pos, P, c, nullptr);
    const auto rows = host(c.kv, (size_t) P * kv_row_bytes(fmt));
    double qerr = 0;
    for (int p = 0; p < P; ++p)
        for (int part = 0; part < 2; ++part)
            for (int i = 0; i < D; ++i) {
                const double ref = kv[(size_t) p * ld + part * D + i];
                qerr = std::max(qerr, std::fabs(kv_host(rows.data() + (size_t) p * kv_row_bytes(fmt), part, i, fmt) - ref));
            }
    std::printf("kv_store %s: max |stored - value| %.4f\n", tag, qerr);
    expect(qerr < (fmt == KvFmt::Fp8 ? 0.26 : 0.013), "kv_store rounding");

    // rows at the last positions, a selection of every other key for the rows past top_k
    std::vector<int32_t> qpos = {3, 63, 64, 150, 298, 299};
    auto q = rnd((size_t) R * heads * D, -1, 1, 42);
    std::vector<int32_t> sel((size_t) R * topk, 0);
    for (int r = 0; r < R; ++r)
        for (int j = 0; j < topk; ++j) sel[(size_t) r * topk + j] = std::min(j * 2, qpos[r]);
    float* d_q = dev(q);
    int32_t *d_qp = dev(qpos), *d_sel = dev(sel);
    const float scale = 1.0f / 16.0f;
    constexpr int64_t score_cap = (int64_t) R * P;
    void* scr = zeros<uint8_t>(std::max(score_cap * sizeof(float), attn_scratch_bytes(R, heads, topk, P)));
    float* d_o = zeros<float>((size_t) R * heads * D);
    sdsa_attend(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, c, P, scr, d_o, nullptr);
    const auto o = host(d_o, (size_t) R * heads * D);
    std::vector<double> oref(o.size());
    for (int r = 0; r < R; ++r) {
        std::vector<int> keys;
        if (qpos[r] + 1 > topk) keys.assign(sel.begin() + (size_t) r * topk, sel.begin() + (size_t) (r + 1) * topk);
        else for (int k = 0; k <= qpos[r]; ++k) keys.push_back(k);
        for (int h = 0; h < heads; ++h) {
            std::vector<double> sc(keys.size());
            double mx = -1e300;
            for (size_t j = 0; j < keys.size(); ++j) {
                const uint8_t* row = rows.data() + (size_t) keys[j] * kv_row_bytes(fmt);
                double d = 0;
                for (int i = 0; i < D; ++i) d += bf16_round(q[((size_t) r * heads + h) * D + i]) * kv_host(row, 0, i, fmt);
                sc[j] = d * scale;
                mx = std::max(mx, sc[j]);
            }
            double sum = 0;
            for (double& v : sc) sum += (v = std::exp(v - mx));
            for (int i = 0; i < D; ++i) {
                double a = 0;
                for (size_t j = 0; j < keys.size(); ++j)
                    a += sc[j] * kv_host(rows.data() + (size_t) keys[j] * kv_row_bytes(fmt), 1, i, fmt);
                oref[((size_t) r * heads + h) * D + i] = a / sum;
            }
        }
    }
    // the query rounds to BF16 and each probability x value scale to BF16: a few parts in a thousand of the values' scale
    const double aerr = rel_err(o, oref, 1.0);
    std::printf("sdsa_attend %s: max rel err %.2e\n", tag, aerr);
    // each row alone: the same bits
    bool same = true;
    for (int r = 0; r < R; ++r) {
        sdsa_attend(d_q + (size_t) r * heads * D, (int64_t) heads * D, d_qp + r, d_sel + (size_t) r * topk, 1, heads, topk,
                    scale, c, P, scr, d_o, nullptr);
        const auto one = host(d_o, (size_t) heads * D);
        same = same && std::equal(one.begin(), one.end(), o.begin() + (size_t) r * heads * D);
    }
    expect(same, "sdsa_attend row alone is bitwise the window");
    // a prompt chunk's rows: one block a row over all its keys, against the same reference and the chunked kernel
    {
        float* d_o2 = zeros<float>((size_t) R * heads * D);
        sdsa_attend_rows(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, c, d_o2, nullptr);
        const auto o2 = host(d_o2, (size_t) R * heads * D);
        const double rerr = rel_err(o2, oref, 1.0);
        std::vector<double> ow(o.begin(), o.end());
        const double werr = rel_err(o2, ow, 1.0);
        std::printf("sdsa_attend_rows %s: max rel err %.2e, against the chunked kernel %.2e\n", tag, rerr, werr);
        expect(rerr <= aerr * 1.05 + 1e-6 && werr < 1e-5, "sdsa_attend_rows");
    }

    // the indexer: keys and queries prepared, scores against FP64 over the stored codes, the top-k of those scores
    if (fmt == KvFmt::Fp8) {
        const int ih = 4, itop = 32;
        auto kw = rnd((size_t) P * (kIdxDim + ih), -2, 2, 43), kn = rnd(kIdxDim, 0.5f, 1.5f, 44), kb = rnd(kIdxDim, -0.1f, 0.1f, 45);
        auto iq = rnd((size_t) P * ih * kIdxDim, -2, 2, 46);
        float *d_kw = dev(kw), *d_kn = dev(kn), *d_kb = dev(kb), *d_iq = dev(iq);
        float *d_qf = zeros<float>((size_t) P * ih * kIdxDim), *d_qw = zeros<float>((size_t) P * ih);
        idx_prepare(d_iq, d_kw, kIdxDim + ih, d_kn, d_kb, 1e-6f, d_pos, P, ih, 0.125f, c, d_qf, d_qw, nullptr);
        const auto irow = host(c.idx, (size_t) P * kIdxRowBytes);
        const auto qf = host(d_qf, (size_t) P * ih * kIdxDim), qw = host(d_qw, (size_t) P * ih);
        const int64_t lds = P;
        float* d_sc = zeros<float>((size_t) P * lds);
        idx_scores(d_qf, d_qw, d_pos, P, ih, itop, c, P, d_sc, lds, nullptr);
        const auto sc = host(d_sc, (size_t) P * lds);
        std::vector<double> sref, sgot;
        for (int r = itop; r < P; r += 17)
            for (int k = 0; k <= r; ++k) {
                const uint8_t* row = irow.data() + (size_t) k * kIdxRowBytes;
                float ks;
                std::memcpy(&ks, row + kIdxDim, 4);
                double s = 0;
                for (int h = 0; h < ih; ++h) {
                    double d = 0;
                    for (int i = 0; i < kIdxDim; ++i) d += (double) qf[((size_t) r * ih + h) * kIdxDim + i] * e4m3(row[i]);
                    s += qw[(size_t) r * ih + h] * std::max(d, 0.0) * ks;
                }
                sref.push_back(s);
                sgot.push_back(sc[(size_t) r * lds + k]);
            }
        expect(rel_err(std::vector<float>(sgot.begin(), sgot.end()), sref, 1e-1) < 1e-4, "idx_scores");
        {   // a row alone: the same bits
            float* d_one = zeros<float>((size_t) lds);
            bool same_s = true;
            for (int r = itop; r < P; r += 37) {
                idx_scores(d_qf + (size_t) r * ih * kIdxDim, d_qw + (size_t) r * ih, d_pos + r, 1, ih, itop, c, P, d_one, lds, nullptr);
                const auto one = host(d_one, (size_t) r + 1);
                same_s = same_s && std::equal(one.begin(), one.end(), sc.begin() + (size_t) r * lds);
            }
            expect(same_s, "idx_scores row alone is bitwise the window");
            cudaFree(d_one);
        }
        int32_t* d_isel = zeros<int32_t>((size_t) P * itop);
        idx_topk(d_sc, lds, d_pos, P, itop, P, d_isel, nullptr, nullptr);
        const auto isel = host(d_isel, (size_t) P * itop);
        bool ok = true;
        for (int r = itop; r < P; ++r) {   // the larger score first, the lower position on a tie, in position order
            std::vector<int> k(r + 1);
            std::iota(k.begin(), k.end(), 0);
            std::stable_sort(k.begin(), k.end(), [&](int a, int b) { return sc[(size_t) r * lds + a] > sc[(size_t) r * lds + b]; });
            k.resize(itop);
            std::sort(k.begin(), k.end());
            ok = ok && std::equal(k.begin(), k.end(), isel.begin() + (size_t) r * itop);
        }
        expect(ok, "idx_topk");
        {   // the caches in one range, a position's cells side by side (SdsaCache::cs): the same bits as packed rows
            const int64_t kvb = ((int64_t) kv_row_bytes(fmt) + 15) / 16 * 16, cs = kvb + ((int64_t) kIdxRowBytes + 15) / 16 * 16 + 48;
            uint8_t* range = zeros<uint8_t>((size_t) P * cs);
            SdsaCache c2;
            c2.fmt = fmt, c2.kv = range, c2.idx = range + kvb, c2.cs = cs;
            kv_store(d_kv, d_kv + D, ld, d_pos, P, c2, nullptr);
            idx_prepare(d_iq, d_kw, kIdxDim + ih, d_kn, d_kb, 1e-6f, d_pos, P, ih, 0.125f, c2, d_qf, d_qw, nullptr);
            float *d_o3 = zeros<float>((size_t) R * heads * D), *d_o4 = zeros<float>((size_t) R * heads * D);
            float* d_sc2 = zeros<float>((size_t) P * lds);
            sdsa_attend(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, c2, P, scr, d_o3, nullptr);
            sdsa_attend_rows(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, c2, d_o4, nullptr);
            idx_scores(d_qf, d_qw, d_pos, P, ih, itop, c2, P, d_sc2, lds, nullptr);
            sdsa_attend(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, c, P, scr, d_o, nullptr);   // packed again
            const auto o3 = host(d_o3, (size_t) R * heads * D), o4 = host(d_o4, (size_t) R * heads * D), op = host(d_o, (size_t) R * heads * D);
            float* d_o5 = zeros<float>((size_t) R * heads * D);
            sdsa_attend_rows(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, c, d_o5, nullptr);
            const auto o5 = host(d_o5, (size_t) R * heads * D), sc2 = host(d_sc2, (size_t) P * lds);
            // a launch's rows from a table of caches (as a batch's conversations): each row the same bits
            const uint8_t* tab_h[64];
            for (int r = 0; r < R; ++r) tab_h[r] = c2.kv;
            const uint8_t** tab = nullptr;
            cudaMalloc((void**) &tab, sizeof(void*) * (size_t) R);
            cudaMemcpy(tab, tab_h, sizeof(void*) * (size_t) R, cudaMemcpyHostToDevice);
            float* d_o6 = zeros<float>((size_t) R * heads * D);
            SdsaCache none = c2;
            none.kv = nullptr;
            sdsa_attend(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, none, P, scr, d_o6, nullptr, tab);
            const bool rows_same = host(d_o6, (size_t) R * heads * D) == o3;
            std::printf("sdsa_attend with a row table: %s\n", rows_same ? "the same bits" : "DIFFER");
            expect(rows_same, "sdsa_attend row table");
            // Prepared random queries and both cache layouts. Check the selected rows through final attention,
            // not just as a set: every split must reproduce the corresponding independent attention's bits.
            const IdxSeg segs[] = {{&c, 0, 1, 64}, {&c2, 1, 2, 128}, {&c, 3, 3, P}};
            int32_t* picks = zeros<int32_t>((size_t) R * topk);
            int32_t* alone = zeros<int32_t>((size_t) R * topk);
            for (const IdxSeg& sg : segs) {
                const int b = sg.row0;
                idx_scores(d_qf + b * ih * kIdxDim, d_qw + b * ih, d_qp + b, sg.rows, ih, topk, *sg.cache,
                           sg.keys, d_sc, P, nullptr);
                idx_topk(d_sc, P, d_qp + b, sg.rows, topk, sg.keys, alone + b * topk, nullptr, nullptr);
                sdsa_attend(d_q + b * heads * D, heads * D, d_qp + b, alone + b * topk, sg.rows, heads, topk,
                            scale, *sg.cache, sg.keys, scr, d_o + b * heads * D, nullptr);
            }
            // Selection finishes reading the score tile before row-table attention reuses it for partials.
            {
                const basalt::kernels::PdlScope pdl(true, true);
                idx_select_segs(d_qf, d_qw, d_qp, segs, 3, ih, topk, static_cast<float*>(scr), score_cap,
                                picks, nullptr, nullptr);
                sdsa_attend(d_q, heads * D, d_qp, picks, R, heads, topk, scale, none, P, scr, d_o6, nullptr, tab);
            }
            expect(host(picks, R * topk) == host(alone, R * topk), "segmented indexer selected positions");
            const auto split = host(d_o, (size_t) R * heads * D), joined = host(d_o6, (size_t) R * heads * D);
            expect(std::memcmp(split.data(), joined.data(), split.size() * sizeof(float)) == 0, "segmented attention bits");
            cudaFree(picks); cudaFree(alone);
            for (void* q : {(void*) tab, (void*) d_o6}) cudaFree(q);
            const bool same = o3 == op && o4 == o5 && sc2 == sc;
            std::printf("sdsa cells %lld bytes apart in one range: %s\n", (long long) cs, same ? "the same bits" : "DIFFER");
            expect(same, "sdsa caches in one range");
            for (void* q : {(void*) range, (void*) d_o3, (void*) d_o4, (void*) d_o5, (void*) d_sc2}) cudaFree(q);
        }
        // microbench: 2,048 rows at the end of 16,384 keys
        const int64_t BK = 16384;
        const int BR = 2048;
        SdsaCache bc;
        bc.kv = zeros<uint8_t>((size_t) BK * kv_row_bytes(KvFmt::Fp8));
        bc.idx = zeros<uint8_t>((size_t) BK * kIdxRowBytes);
        std::vector<int32_t> bp(BR);
        for (int r = 0; r < BR; ++r) bp[r] = (int32_t) (BK - BR + r);
        int32_t* d_bp = dev(bp);
        float *b_qf = dev(rnd((size_t) BR * ih * kIdxDim, -1, 1, 47)), *b_qw = dev(rnd((size_t) BR * ih, 0, 1, 48));
        float* b_sc = zeros<float>((size_t) BR * BK);
        int32_t* b_sel = zeros<int32_t>((size_t) BR * 2048);
        float *b_q = dev(rnd((size_t) BR * heads * D, -1, 1, 49)), *b_o = zeros<float>((size_t) BR * heads * D);
        void* b_scr = zeros<uint8_t>(attn_scratch_bytes(BR, heads, 2048, BK));
        std::printf("bench idx_scores 2048 rows x 16384 keys: %.0f us\n",
                    time_us([&] { idx_scores(b_qf, b_qw, d_bp, BR, ih, 2048, bc, BK, b_sc, BK, nullptr); }, 3));
        std::printf("bench idx_topk 2048 rows x 16384 keys: %.0f us\n",
                    time_us([&] { idx_topk(b_sc, BK, d_bp, BR, 2048, BK, b_sel, nullptr, nullptr); }, 3));
        std::printf("bench sdsa_attend 2048 rows x 2048 keys x 16 heads: %.0f us\n",
                    time_us([&] { sdsa_attend(b_q, (int64_t) heads * D, d_bp, b_sel, BR, heads, 2048, scale, bc, BK, b_scr, b_o, nullptr); }, 3));
        for (const int dk : {1024, 2048}) {   // a decode window's row: the last position, its dk chosen keys
            std::printf("bench sdsa_attend 1 row x %d keys x 16 heads: %.1f us\n", dk,
                        time_us([&] { sdsa_attend(b_q, (int64_t) heads * D, d_bp + BR - 1, b_sel, 1, heads, dk, scale, bc, BK, b_scr,
                                                  b_o, nullptr); }, 200));
        }
        std::printf("bench sdsa_attend_rows 2048 rows x 2048 keys x 16 heads: %.0f us\n",
                    time_us([&] { sdsa_attend_rows(b_q, (int64_t) heads * D, d_bp, b_sel, BR, heads, 2048, scale, bc, b_o, nullptr); }, 3));
        {   // a decode window at a long context: its rows are the last positions of 131,072 keys
            const int64_t LK = 131072;
            const int jh = 4;
            SdsaCache lc;
            lc.kv = zeros<uint8_t>((size_t) LK * kv_row_bytes(KvFmt::Fp8));
            lc.idx = zeros<uint8_t>((size_t) LK * kIdxRowBytes);
            for (const int LR : {1, 6, 16}) {
                std::vector<int32_t> lp(LR), ls((size_t) LR * 2048);
                for (int r = 0; r < LR; ++r) lp[r] = (int32_t) (LK - LR + r);
                for (int r = 0; r < LR; ++r)
                    for (int j = 0; j < 2048; ++j) ls[(size_t) r * 2048 + j] = (int32_t) (j * (LK / 2048));
                int32_t *d_lp = dev(lp), *d_ls = dev(ls);
                float *l_qf = dev(rnd((size_t) LR * jh * kIdxDim, -1, 1, 51)), *l_qw = dev(rnd((size_t) LR * jh, 0, 1, 52));
                float* l_sc = dev(rnd((size_t) LR * LK, -1, 1, 53));
                int32_t* l_sel = zeros<int32_t>((size_t) LR * 2048);
                float *l_q = dev(rnd((size_t) LR * heads * D, -1, 1, 54)), *l_o = zeros<float>((size_t) LR * heads * D);
                void* l_scr = zeros<uint8_t>(attn_scratch_bytes(LR, heads, 2048, LK));
                void* l_top = zeros<uint8_t>(idx_topk_scratch_bytes(LR, 2048, LK));
                std::printf("bench decode %2d rows x 131072 keys: idx_scores %.0f us, idx_topk %.0f us, sdsa_attend %.0f us\n", LR,
                            time_us([&] { idx_scores(l_qf, l_qw, d_lp, LR, jh, 2048, lc, LK, l_sc, LK, nullptr); }, 10),
                            time_us([&] { idx_topk(l_sc, LK, d_lp, LR, 2048, LK, l_sel, l_top, nullptr); }, 10),
                            time_us([&] { sdsa_attend(l_q, (int64_t) heads * D, d_lp, d_ls, LR, heads, 2048, scale, lc, LK, l_scr, l_o, nullptr); }, 10));
                for (void* p : {(void*) d_lp, (void*) d_ls, (void*) l_qf, (void*) l_qw, (void*) l_sc, (void*) l_sel, (void*) l_q, (void*) l_o, l_scr, l_top})
                    cudaFree(p);
            }
            cudaFree(lc.kv);
            cudaFree(lc.idx);
        }
        for (void* p : {(void*) d_kw, (void*) d_kn, (void*) d_kb, (void*) d_iq, (void*) d_qf, (void*) d_qw, (void*) d_sc,
                        (void*) d_isel, (void*) bc.kv, (void*) bc.idx, (void*) d_bp, (void*) b_qf, (void*) b_qw,
                        (void*) b_sc, (void*) b_sel, (void*) b_q, (void*) b_o, b_scr})
            cudaFree(p);
    }
    for (void* p : {(void*) c.kv, (void*) c.idx, (void*) d_kv, (void*) d_pos, (void*) d_q, (void*) d_qp, (void*) d_sel, scr,
                    (void*) d_o})
        cudaFree(p);
}
