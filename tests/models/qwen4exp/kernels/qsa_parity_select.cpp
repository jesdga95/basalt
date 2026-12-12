#include "qsa_parity.hpp"

namespace qsa_parity_test {

void qsa_select_checks(QsaCtx& c) {
    auto& dense = c.dense;
    auto& bench = c.bench;
    auto& S = c.S;
    auto& NH = c.NH;
    auto& NKV = c.NKV;
    auto& HD = c.HD;
    auto& IDXN = c.IDXN;
    auto& IDXD = c.IDXD;
    auto& R = c.R;
    auto& TOPK = c.TOPK;
    auto& MAXC = c.MAXC;
    auto& EPS = c.EPS;
    auto& rng = c.rng;
    auto& gauss = c.gauss;
    auto& SEL_T = c.SEL_T;
    auto& dw_kn = c.dw_kn;
    auto& dcos = c.dcos;
    auto& dsin = c.dsin;
    auto& q_idx = c.q_idx;
    auto rnd = [&](double s) { return (float) (gauss(rng) * s); };

    // ================= 6. the whole layer at n_kv = 2100, so the selection is genuinely sparse =============
    int64_t width = 0;
    {
        const int64_t T = SEL_T;
        width = basalt::kernels::qsa_selection_width(T, S);
        std::vector<float> pk((size_t) T * NKV * HD), pv((size_t) T * NKV * HD), praw((size_t) T * IDXD);
        std::vector<std::vector<double>> k16((size_t) T), v16((size_t) T);
        RefCache pc;
        std::vector<float> q((size_t) NH * HD);
        for (auto& x : q) x = rnd(1.0);
        for (int64_t t = 0; t < T; ++t) {
            std::vector<double> kk((size_t) (NKV * HD)), vv((size_t) (NKV * HD)), rr((size_t) IDXD);
            for (int64_t i = 0; i < NKV * HD; ++i) {
                kk[(size_t) i] = gauss(rng);
                vv[(size_t) i] = gauss(rng);
                pk[(size_t) t * NKV * HD + i] = (float) kk[(size_t) i];
                pv[(size_t) t * NKV * HD + i] = (float) vv[(size_t) i];
            }
            for (int64_t d = 0; d < IDXD; ++d) {
                rr[(size_t) d] = gauss(rng);
                praw[(size_t) t * IDXD + d] = (float) rr[(size_t) d];
            }
            for (int64_t i = 0; i < NKV * HD; ++i) {
                kk[(size_t) i] = (double) pk[(size_t) t * NKV * HD + i];       // the f32 the device got
                vv[(size_t) i] = (double) pv[(size_t) t * NKV * HD + i];
            }
            for (int64_t d = 0; d < IDXD; ++d) rr[(size_t) d] = (double) praw[(size_t) t * IDXD + d];
            pc.append(kk, vv, rr, (double) t);
            k16[(size_t) t].resize((size_t) (NKV * HD));
            v16[(size_t) t].resize((size_t) (NKV * HD));
            for (int64_t i = 0; i < NKV * HD; ++i) {
                k16[(size_t) t][(size_t) i] = (double) f32_from_f16(f16_from_f32(pk[(size_t) t * NKV * HD + i]));
                v16[(size_t) t][(size_t) i] = (double) f32_from_f16(f16_from_f32(pv[(size_t) t * NKV * HD + i]));
            }
        }
        const int64_t p_nbid = T / R;                // 525 complete blocks; the spare key sits at row 525
        const int64_t page_size = 64, n_pages = (T + page_size - 1) / page_size;
        basalt::kernels::QsaShapes Sp = S;           // the granule lives in the shapes: see section 1
        Sp.page_size = page_size;
        std::vector<int32_t> table((size_t) n_pages);
        for (int64_t i = 0; i < n_pages; ++i) table[(size_t) i] = (int32_t) (n_pages - 1 - i);   // REVERSED

        Dev<int32_t> dtab;
        dtab.put(table);
        Dev<float> dpk_all, dpv_all;
        dpk_all.put(pk);
        dpv_all.put(pv);
        Dev<uint16_t> dpk((size_t) n_pages * NKV * page_size * HD), dpv((size_t) n_pages * NKV * page_size * HD);
        for (int64_t t = 0; t < T; ++t)
            basalt::kernels::kv_append(dpk.p, dpv.p, dtab.p, t, dpk_all.p + (size_t) t * NKV * HD,
                                       dpv_all.p + (size_t) t * NKV * HD, Sp, nullptr);

        const size_t ppooled_n = (size_t) (p_nbid + 1) * IDXD;
        Dev<float> dpp((size_t) ppooled_n), dpdead((size_t) IDXD), dptail((size_t) (R - 1) * IDXD);
        Dev<int32_t> dblockpos2(1);
        Dev<int32_t> dpos2(1);
        Dev<float> draw((size_t) IDXD);
        basalt::kernels::QsaIndexerBuffers bufs{dptail.p, dpdead.p, dpp.p, basalt::kernels::qsa_real_shapes().idx_dim, dblockpos2.p};
        for (int64_t t = 0; t < T; ++t) {
            check(cudaMemcpy(draw.p, &praw[(size_t) t * IDXD], (size_t) IDXD * 4, cudaMemcpyHostToDevice), "raw");
            const int32_t tpos = (int32_t) t;
            check(cudaMemcpy(dpos2.p, &tpos, 4, cudaMemcpyHostToDevice), "pos2");
            basalt::kernels::indexer_key_append(draw.p, dpos2.p, 0, dw_kn.p, EPS, bufs, S, dcos.p, dsin.p,
                                                nullptr);
        }
        Dev<float> dqidx, dsc;
        dqidx.put(q_idx);
        dsc.alloc((size_t) T);
        basalt::kernels::qsa_index(dpp.p, p_nbid, dqidx.p, nullptr, S, T, dsc.p, nullptr);

        Dev<int32_t> dsel((size_t) T);
        basalt::kernels::topk_512(dsc.p, T, S, T, dsel.p, nullptr);
        const std::vector<int32_t> sel_sparse = dsel.get((size_t) width);
        const std::vector<float> pool32 = dpp.get(ppooled_n);
        const std::vector<double> pool64 = as_d(pool32);
        const std::vector<double> q_idx64 = as_d(q_idx);
        const std::vector<double> sc_want =
            ref_indexer_scores(pool64, p_nbid, q_idx64, IDXN, IDXD, {}, T, Alt{});
        const std::vector<int32_t> sel_want = ref_select(sc_want, T, TOPK, false);
        require("the selected set matches the reference (2100 cells, width 2051)", sel_sparse == sel_want,
                std::to_string(width) + " ids");

        // HOW CLOSE IS THE CUT?  `indexer_ids` is an EXACT capture key, so a boundary gap of a few fp32 ulp
        // would make it sensitive to the accumulation order.  The gap is measured in ulp of the cut score.
        {
            std::vector<char> issel((size_t) T, 0);
            for (int32_t id : sel_sparse) issel[(size_t) id] = 1;
            double lo = 1e300, hi = -1e300;
            for (int32_t id : sel_sparse) lo = std::min(lo, sc_want[(size_t) id]);
            for (int64_t j = 0; j < T; ++j) if (!issel[(size_t) j]) hi = std::max(hi, sc_want[(size_t) j]);
            if (lo == hi) {
                // The cut sits inside a group of cells that all score exactly the same - here 0.0, a relu
                // signal with all four head dots negative - so nothing but the ascending-index rule decides
                // which of them survive.  A gap metric is undefined there; the tie is the finding.
                int64_t tied_in = 0, tied_out = 0;
                for (int32_t id : sel_sparse) if (sc_want[(size_t) id] == lo) ++tied_in;
                for (int64_t j = 0; j < T; ++j) if (!issel[(size_t) j] && sc_want[(size_t) j] == lo) ++tied_out;
                std::printf("  %-48s      THE CUT IS A TIE at %.6f: %lld selected, %lld rejected\n",
                            "the cut", lo, (long long) tied_in, (long long) tied_out);
                require("  ...and the kernel picks the same ones as the reference", sel_sparse == sel_want);
            } else {
                report("the selection boundary gap, in fp32 ulp of the cut",
                       (lo - hi) / (std::fabs(lo) * 1.2e-7), "gap/ulp");
                std::printf("  %-48s      last selected %.6f, first rejected %.6f\n", "the cut", lo, hi);
            }
        }

        // the pipeline.  `--qsa-dense` swaps the SELECTION for every cell and keeps everything else; the sparse
        // selection above is still compared against the reference either way.
        std::vector<int32_t> sel = sel_sparse;
        if (dense) {
            sel.resize((size_t) T);
            for (int64_t j = 0; j < T; ++j) sel[(size_t) j] = (int32_t) j;
        }
        Dev<int32_t> dsel2;
        dsel2.put(sel);
        const int64_t nsel = (int64_t) sel.size();
        Dev<uint16_t> dks((size_t) nsel * NKV * HD), dvs((size_t) nsel * NKV * HD);
        basalt::kernels::kv_gather(dpk.p, dpv.p, dtab.p, dsel2.p, nsel, Sp, dks.p, dvs.p, nullptr);
        Dev<float> dqq, dattn((size_t) NH * HD), dwt((size_t) NH * nsel);
        dqq.put(q);
        basalt::kernels::qsa_attend(dqq.p, dks.p, dvs.p, nsel, S, dattn.p, dwt.p, nullptr);
        const std::vector<double> attn = as_d(dattn.get((size_t) NH * HD));
        const std::vector<double> wts = as_d(dwt.get((size_t) NH * nsel));

        const std::vector<double> q64 = as_d(q);
        const std::vector<double> attn_f64 = ref_attend(q64, NH, NKV, HD, sel, pc.k, pc.v, Alt{}, nullptr);
        const std::vector<double> attn_f16 = ref_attend(q64, NH, NKV, HD, sel, k16, v16, Alt{}, nullptr);
        double num = 0, den = 0;
        for (size_t i = 0; i < attn.size(); ++i) {
            num += std::fabs(attn[i] - attn_f16[i]);
            den += std::fabs(attn_f16[i]);
        }
        report("qsa_attend vs the reference on the SAME fp16 cache", num / den, "rel");
        {   // the SCALE trap, on data whose softmax is not saturated
            Alt a; a.apply_scale = false;
            const std::vector<double> alt = ref_attend(q64, NH, NKV, HD, sel, k16, v16, a, nullptr);
            double n2 = 0, d2 = 0;
            for (size_t i = 0; i < alt.size(); ++i) {
                n2 += std::fabs(alt[i] - attn_f16[i]);
                d2 += std::fabs(attn_f16[i]);
            }
            verdict("omitting 1/sqrt(head_dim) is observable (random fixture)", n2 / d2 > 0.05, pct(n2 / d2));
        }
        if (!(num / den <= 1e-5)) { std::printf("    *** over 1e-5 ***\n"); ++g_bad; }
        const double fp16_cost = rel_l1(attn_f64, attn_f16);
        report("the fp16 KV cache's OWN cost (f32 keys vs fp16 keys)", fp16_cost, "rel");
        if (!(fp16_cost <= 1e-3)) {
            std::printf("    *** the phase's 1e-3 for FP16 paths is exceeded by the CACHE ***\n");
            ++g_bad;
        }
        {
            std::vector<double> w_ref;
            ref_attend(q64, NH, NKV, HD, sel, k16, v16, Alt{}, &w_ref);
            double wn = 0, wd = 0;
            for (int64_t j = 0; j < nsel; ++j) {
                wn += std::fabs(wts[(size_t) j] - w_ref[(size_t) j]);
                wd += std::fabs(w_ref[(size_t) j]);
            }
            report("the returned weights vs the reference (head 0)", wn / wd, "rel");
        }

        // the gate
        std::vector<float> q_full((size_t) (NH * 2 * HD));
        for (auto& x : q_full) x = rnd(2.0);
        Dev<float> dqf, dattnf;
        dqf.put(q_full);
        dattnf.put(as_f(attn));
        Dev<uint16_t> dgate((size_t) NH * HD);
        basalt::kernels::qsa_gate_apply(dattnf.p, dqf.p, S, dgate.p, nullptr);
        const std::vector<uint16_t> gate16 = dgate.get((size_t) NH * HD);
        const std::vector<double> qf64 = as_d(q_full);
        const std::vector<double> gwant = ref_gate(attn, qf64, NH, HD, Alt{});
        double gnum = 0, gden = 0;
        int gbits = 0;
        for (size_t i = 0; i < gwant.size(); ++i) {
            gnum += std::fabs((double) f32_from_f16(gate16[i]) - gwant[i]);
            gden += std::fabs(gwant[i]);
            if (gate16[i] != f16_from_f32((float) gwant[i])) ++gbits;
        }
        report("qsa_gate_apply vs the double reference", gnum / gden, "rel (f16 out quant ~2.4e-4)");
        if (!(gnum / gden <= 1e-3)) { std::printf("    *** over 1e-3 ***\n"); ++g_bad; }
        std::printf("  %-48s      %d of %lld (CUDA's double exp vs libm's, in the last bits)\n",
                    "fp16 gate bits differing from the reference", gbits, (long long) gwant.size());

        auto sep_gate = [&](const std::string& name, const Alt& a) {
            const std::vector<double> alt = ref_gate(attn, qf64, NH, HD, a);
            double n2 = 0, d2 = 0;
            for (size_t i = 0; i < alt.size(); ++i) {
                n2 += std::fabs(alt[i] - gwant[i]);
                d2 += std::fabs(gwant[i]);
            }
            verdict(name, n2 / d2 > 0.05, pct(n2 / d2));
        };
        Alt a10; a10.gate_second_half = false;
        sep_gate("the gate from the FIRST half is observable", a10);
        Alt a11; a11.gate_sigmoid = false;
        sep_gate("silu instead of sigmoid on the QSA gate is observable", a11);

        // DENSE vs SPARSE.  Below the bound the width IS n_kv, so the two paths must agree EXACTLY (the
        // isolation property); above it they must differ, or the switch is a no-op.
        require("below the bound, dense and sparse are the SAME selection",
                ref_select(sc_want, 2000, TOPK, false) == ref_select(sc_want, 2000, TOPK, true));
        {
            // BOTH SIDES COMPUTED HERE, from their own id lists and independently of `--qsa-dense`.  The first
            // version compared against the pipeline's `attn`, which in dense mode IS the dense attention - so the
            // switch silently turned the check into a comparison of a thing with itself and reported 0.00%.
            const std::vector<int32_t> dense_all = ref_select(sc_want, T, TOPK, true);
            auto attend_ids = [&](const std::vector<int32_t>& ids) {
                Dev<int32_t> did;
                did.put(ids);
                Dev<uint16_t> dk2((size_t) ids.size() * NKV * HD), dv2((size_t) ids.size() * NKV * HD);
                basalt::kernels::kv_gather(dpk.p, dpv.p, dtab.p, did.p, (int64_t) ids.size(), Sp, dk2.p, dv2.p,
                                           nullptr);
                Dev<float> da((size_t) NH * HD);
                basalt::kernels::qsa_attend(dqq.p, dk2.p, dv2.p, (int64_t) ids.size(), S, da.p, nullptr, nullptr);
                return as_d(da.get((size_t) NH * HD));
            };
            const std::vector<double> dense_attn = attend_ids(dense_all);
            const std::vector<double> sparse_attn = attend_ids(sel_sparse);
            double dn = 0, dd = 0;
            for (size_t i = 0; i < sparse_attn.size(); ++i) {
                dn += std::fabs(dense_attn[i] - sparse_attn[i]);
                dd += std::fabs(sparse_attn[i]);
            }
            verdict("dense differs from sparse at n_kv = 2100 (> 2051)", dn / dd > 0.05, pct(dn / dd));
        }
    }

    // ================= 7. the empty selection =================
    {
        Dev<float> dq((size_t) NH * HD), dattn((size_t) NH * HD);
        dq.put(std::vector<float>((size_t) NH * HD, 1.0f));
        dattn.put(std::vector<float>((size_t) NH * HD, 7.0f));
        basalt::kernels::qsa_attend(dq.p, nullptr, nullptr, 0, S, dattn.p, nullptr, nullptr);
        const std::vector<float> got = dattn.get((size_t) NH * HD);
        bool allz = true;
        for (float x : got) if (x != 0.0f) allz = false;
        require("an EMPTY selection gives a zero attention, not a NaN", allz, "all 6144 elements zero");
    }

    // ================= 8. --bench: what one QSA layer costs at 32K of context =================
    if (bench) {
        const int64_t T = MAXC;                      // 32,768 cells = 32K of context
        const int64_t nbid = T / R;
        const int64_t ps = S.page_size, n_pages = (T + ps - 1) / ps;
        const int64_t w = basalt::kernels::qsa_selection_width(T, S);
        std::printf("\n  --bench at n_kv = %lld, page_size %lld, selection width %lld\n", (long long) T,
                    (long long) ps, (long long) w);
        std::vector<int32_t> table((size_t) n_pages);
        for (int64_t i = 0; i < n_pages; ++i) table[(size_t) i] = (int32_t) i;
        Dev<int32_t> dtab;
        dtab.put(table);
        Dev<uint16_t> dpk((size_t) n_pages * NKV * ps * HD), dpv((size_t) n_pages * NKV * ps * HD);
        std::vector<float> kz((size_t) NKV * HD), vz((size_t) NKV * HD);
        for (auto& x : kz) x = rnd(1.0);
        for (auto& x : vz) x = rnd(1.0);
        Dev<float> dkz, dvz;
        dkz.put(kz);
        dvz.put(vz);
        basalt::kernels::kv_append(dpk.p, dpv.p, dtab.p, 0, dkz.p, dvz.p, S, nullptr);

        const size_t ppooled_n = (size_t) (nbid + 1) * IDXD;
        Dev<float> dpp((size_t) ppooled_n), dsc((size_t) T);
        std::vector<float> pz(ppooled_n), sz((size_t) T);
        for (auto& x : pz) x = rnd(0.1f);
        for (auto& x : sz) x = std::fabs(rnd(1.0f));
        dpp.put(pz);
        dsc.put(sz);
        Dev<float> dqidx;
        dqidx.put(q_idx);
        Dev<int32_t> dsel((size_t) w);
        Dev<uint16_t> dks((size_t) w * NKV * HD), dvs((size_t) w * NKV * HD);
        Dev<float> dq((size_t) NH * HD), dattn((size_t) NH * HD), dwt((size_t) NH * w);
        std::vector<float> qv((size_t) NH * HD);
        for (auto& x : qv) x = rnd(1.0);
        dq.put(qv);

        auto timeit = [&](const std::string& name, int reps, const std::function<void()>& fn) {
            cudaEvent_t a, b;
            cudaEventCreate(&a);
            cudaEventCreate(&b);
            fn();
            cudaDeviceSynchronize();
            cudaEventRecord(a);
            for (int i = 0; i < reps; ++i) fn();
            cudaEventRecord(b);
            cudaEventSynchronize(b);
            float ms = 0;
            cudaEventElapsedTime(&ms, a, b);
            std::printf("  %-48s %8.1f us\n", name.c_str(), ms * 1000.0f / (float) reps);
            cudaEventDestroy(a);
            cudaEventDestroy(b);
        };
        const int reps = 20;
        timeit("qsa_index  (8193 pooled rows x 4 heads)", reps,
               [&] { basalt::kernels::qsa_index(dpp.p, nbid, dqidx.p, nullptr, S, T, dsc.p, nullptr); });
        timeit("topk_512   (32768 cells)", reps,
               [&] { basalt::kernels::topk_512(dsc.p, T, S, w, dsel.p, nullptr); });
        basalt::kernels::topk_512(dsc.p, T, S, w, dsel.p, nullptr);
        timeit("kv_gather  (2051 ids through the page table)", reps,
               [&] { basalt::kernels::kv_gather(dpk.p, dpv.p, dtab.p, dsel.p, w, S, dks.p, dvs.p, nullptr); });
        timeit("qsa_attend (2051 selected, 24 heads)", reps,
               [&] { basalt::kernels::qsa_attend(dq.p, dks.p, dvs.p, w, S, dattn.p, dwt.p, nullptr); });
        timeit("kv_append  (one cell, 2 heads x 256)", 200,
               [&] { basalt::kernels::kv_append(dpk.p, dpv.p, dtab.p, 0, dkz.p, dvz.p, S, nullptr); });
        timeit("ONE QSA LAYER (index+topk+gather+attend)", reps, [&] {
            basalt::kernels::qsa_index(dpp.p, nbid, dqidx.p, nullptr, S, T, dsc.p, nullptr);
            basalt::kernels::topk_512(dsc.p, T, S, w, dsel.p, nullptr);
            basalt::kernels::kv_gather(dpk.p, dpv.p, dtab.p, dsel.p, w, S, dks.p, dvs.p, nullptr);
            basalt::kernels::qsa_attend(dq.p, dks.p, dvs.p, w, S, dattn.p, dwt.p, nullptr);
        });
    }
}

}  // namespace qsa_parity_test
