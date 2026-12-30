static void check_candidate_paths() {
    {   // candidate_path against the same walk on the CPU
        const int V = 4096, R = 256, K = 64, P = 7;
        std::vector<uint16_t> pred((size_t) V * R), succ((size_t) V * R);
        for (auto& v : pred) v = bf(0.3f * nd(rng));
        for (auto& v : succ) v = bf(0.3f * nd(rng));
        auto h = randn((size_t) P * R, 0.3f);
        std::vector<float> lp((size_t) P * basalt::kernels::kLogprobStride, 0.f);
        for (int p = 0; p < P; ++p)
            for (int k = 0; k < K; ++k) {
                int32_t id = (int32_t) (rng() % V);
                std::memcpy(&lp[(size_t) p * basalt::kernels::kLogprobStride + 2 + 2 * k], &id, 4);
                lp[(size_t) p * basalt::kernels::kLogprobStride + 3 + 2 * k] = -0.3f * k + 0.1f * nd(rng);
            }
        const int32_t anchor = 17;
        float *dlp = up(lp), *dh = up(h), *dconf = nullptr;
        uint16_t *dp = up(pred), *ds = up(succ);
        int32_t *da = up(std::vector<int32_t>{anchor}), *dids = nullptr;
        cudaMalloc(&dids, P * 4);
        cudaMalloc(&dconf, P * 4);
        basalt::kernels::candidate_path(dlp, basalt::kernels::kLogprobStride, K, dh, dp, ds, R, da, P, dids, dconf, {}, S);
        auto ids = down(dids, P);
        auto conf = down(dconf, P);
        int32_t prev = anchor;
        int differ = 0;
        std::vector<float> gc;
        std::vector<double> wc;
        for (int p = 0; p < P; ++p) {
            double best = -1e300, z = 0;
            int bk = 0;
            std::vector<double> sc(K);
            for (int k = 0; k < K; ++k) {
                int32_t c;
                std::memcpy(&c, &lp[(size_t) p * basalt::kernels::kLogprobStride + 2 + 2 * k], 4);
                double d = 0;
                for (int r = 0; r < R; ++r) d += (double) fb(pred[(size_t) prev * R + r]) * h[(size_t) p * R + r] * fb(succ[(size_t) c * R + r]);
                sc[(size_t) k] = lp[(size_t) p * basalt::kernels::kLogprobStride + 3 + 2 * k] + d;
                if (sc[(size_t) k] > best) { best = sc[(size_t) k]; bk = k; }
            }
            for (double v : sc) z += std::exp(v - best);
            std::memcpy(&prev, &lp[(size_t) p * basalt::kernels::kLogprobStride + 2 + 2 * bk], 4);
            differ += prev != ids[(size_t) p];
            prev = ids[(size_t) p];   // follow the GPU's path so one tie does not cascade
            gc.push_back(conf[(size_t) p]);
            wc.push_back(1.0 / z);
        }
        std::printf("candidate_path          picks differing from the CPU walk: %d of %d\n", differ, P);
        if (differ) ++fails;
        report("candidate_path conf", gc, wc, 1e-4);
        // the walk over precomputed pair scores against the walk alone: ids, conf and the draw's q bit for bit, argmax
        // and sampled, at both candidate counts, with missing candidates and a row of none
        {
            float* dpairs = nullptr;
            cudaMalloc(&dpairs, basalt::kernels::candidate_path_pair_floats(P, K) * 4);
            int32_t* dq_ids = nullptr;
            float* dq_p = nullptr;
            cudaMalloc(&dq_ids, (size_t) P * K * 4);
            cudaMalloc(&dq_p, (size_t) P * K * 4);
            int bad = 0, cases = 0;
            for (int top : {K, 16})
                for (int holes = 0; holes < 2; ++holes)
                    for (float temp : {0.0f, 0.8f}) {
                        std::vector<float> lp2 = lp;
                        if (holes) {   // a few missing candidates, row 3 without any
                            const int32_t none = -1;
                            for (int p = 0; p < P; ++p)
                                for (int k = 0; k < top; ++k)
                                    if (p == 3 || (k * 7 + p) % 5 == 0)
                                        std::memcpy(&lp2[(size_t) p * basalt::kernels::kLogprobStride + 2 + 2 * k], &none, 4);
                        }
                        float* dlp2 = up(lp2);
                        basalt::kernels::CandidateDraw dr;
                        dr.temperature = temp;
                        dr.seed = 1234;
                        dr.pos0 = 99;
                        dr.q_ids = dq_ids;
                        dr.q_p = dq_p;
                        using Alternate = basalt::kernels::CandidateDraw::Alternate;
                        Alternate* alt = nullptr;
                        cudaMalloc(&alt, P * sizeof(Alternate));
                        dr.alternate = alt;
                        std::vector<Alternate> choice[2];
                        std::vector<int32_t> ri[2], rq[2];
                        std::vector<float> rc[2], rp[2];
                        for (int f = 0; f < 2; ++f) {
                            cudaMemset(dids, 0xff, P * 4);
                            cudaMemset(dconf, 0xff, P * 4);
                            cudaMemset(dq_ids, 0xff, (size_t) P * K * 4);
                            cudaMemset(dq_p, 0xff, (size_t) P * K * 4);
                            basalt::kernels::candidate_path(dlp2, basalt::kernels::kLogprobStride, top, dh, dp, ds, R, da, P,
                                                            dids, dconf, dr, S, nullptr, nullptr, f ? dpairs : nullptr);
                            choice[f] = down(alt, P);
                            ri[f] = down(dids, P);
                            rc[f] = down(dconf, P);
                            rq[f] = down(dq_ids, (size_t) P * top);
                            rp[f] = down(dq_p, (size_t) P * top);
                        }
                        cudaFree(alt);
                        for (int p = 0; p < P; ++p) {
                            const auto a = choice[0][p], b = choice[1][p];
                            if (a.id != b.id || a.ratio != b.ratio || !(a.ratio >= 0.f && a.ratio <= 1.f) ||
                                ((a.id < 0) != (holes && p == 3))) ++bad;
                        }
                        const bool d = ri[0] != ri[1] || std::memcmp(rc[0].data(), rc[1].data(), P * 4) != 0 ||
                                       rq[0] != rq[1] || std::memcmp(rp[0].data(), rp[1].data(), rp[0].size() * 4) != 0;
                        if (d) std::printf("candidate_path pairs    top %d holes %d temperature %.1f: FAIL\n", top, holes, temp);
                        bad += d;
                        ++cases;
                        cudaFree(dlp2);
                    }
            std::printf("candidate_path pairs    cases differing from the walk alone: %d of %d\n", bad, cases);
            if (bad) ++fails;
            {   // more positions than a grid's height: with a pair buffer it takes the walk alone, the same picks
                const int LP = 65536, LT = 1, LR = 32;
                std::vector<float> lpl((size_t) LP * basalt::kernels::kLogprobStride, 0.f);
                for (int p = 0; p < LP; ++p) {
                    const int32_t id = (int32_t) (rng() % V);
                    std::memcpy(&lpl[(size_t) p * basalt::kernels::kLogprobStride + 2], &id, 4);
                    lpl[(size_t) p * basalt::kernels::kLogprobStride + 3] = 0.1f * nd(rng);
                }
                auto hl = randn((size_t) LP * LR, 0.3f);
                float *dlpl = up(lpl), *dhl = up(hl), *dcl = nullptr, *dpl = nullptr;
                int32_t* dil = nullptr;
                cudaMalloc(&dcl, (size_t) LP * 4);
                cudaMalloc(&dil, (size_t) LP * 4);
                cudaMalloc(&dpl, basalt::kernels::candidate_path_pair_floats(LP, LT) * 4);
                std::vector<int32_t> li[2];
                for (int f = 0; f < 2; ++f) {
                    cudaMemset(dil, 0xff, (size_t) LP * 4);
                    basalt::kernels::candidate_path(dlpl, basalt::kernels::kLogprobStride, LT, dhl, dp, ds, LR, da, LP, dil,
                                                    dcl, {}, S, nullptr, nullptr, f ? dpl : nullptr);
                    li[f] = down(dil, LP);
                }
                const bool d = cudaGetLastError() != cudaSuccess || li[0] != li[1];
                std::printf("candidate_path pairs    %d positions (past the grid height): %s\n", LP, d ? "FAIL" : "same picks");
                if (d) ++fails;
                cudaFree(dlpl);
                cudaFree(dhl);
                cudaFree(dcl);
                cudaFree(dil);
                cudaFree(dpl);
            }
            cudaFree(dq_ids);
            cudaFree(dq_p);
            cudaFree(dpairs);
        }
        {   // shortlisted codebooks (SelectorRows): the listed tokens' rows on the device, the whole tables in mapped host
            // memory for the others (a third of the vocabulary here, among the candidates and as the anchor).  Ids, conf and
            // the draw's q bit for bit as the whole tables, through the walk alone, the pairs and the slots launch
            std::vector<int32_t> listed, col((size_t) V, -1);
            for (int v = 0; v < V; ++v)
                if (v % 3 != 1) listed.push_back(v);
            std::vector<uint16_t> lpred(listed.size() * R), lsucc(listed.size() * R);
            for (size_t i = 0; i < listed.size(); ++i) {
                col[(size_t) listed[i]] = (int32_t) i;
                std::memcpy(&lpred[i * R], &pred[(size_t) listed[i] * R], (size_t) R * 2);
                std::memcpy(&lsucc[i * R], &succ[(size_t) listed[i] * R], (size_t) R * 2);
            }
            uint16_t *hpa = nullptr, *hsa = nullptr, *vpa = nullptr, *vsa = nullptr;
            cudaHostAlloc((void**) &hpa, pred.size() * 2, cudaHostAllocMapped);
            cudaHostAlloc((void**) &hsa, succ.size() * 2, cudaHostAllocMapped);
            std::memcpy(hpa, pred.data(), pred.size() * 2);
            std::memcpy(hsa, succ.data(), succ.size() * 2);
            cudaHostGetDevicePointer((void**) &vpa, hpa, 0);
            cudaHostGetDevicePointer((void**) &vsa, hsa, 0);
            uint16_t *dlpred = up(lpred), *dlsucc = up(lsucc);
            int32_t* dcol = up(col);
            const basalt::kernels::SelectorRows sel{dcol, vpa, vsa};
            float* dpairs = nullptr;
            cudaMalloc(&dpairs, basalt::kernels::candidate_path_pair_floats(P, K) * 4);
            int32_t *dq_ids = nullptr, *dan = up(std::vector<int32_t>{17, 16}), *dsi = nullptr;   // a listed and an unlisted anchor
            float *dq_p = nullptr, *dsc = nullptr;
            cudaMalloc(&dq_ids, (size_t) P * K * 4);
            cudaMalloc(&dq_p, (size_t) P * K * 4);
            cudaMalloc(&dsi, (size_t) 2 * P * 4);
            cudaMalloc(&dsc, (size_t) 2 * P * 4);
            int unlisted = 0;
            for (int p = 0; p < P; ++p)
                for (int k = 0; k < K; ++k) {
                    int32_t c;
                    std::memcpy(&c, &lp[(size_t) p * basalt::kernels::kLogprobStride + 2 + 2 * k], 4);
                    unlisted += col[(size_t) c] < 0;
                }
            int bad = 0, cases = 0;
            for (int a = 0; a < 2; ++a)
                for (int top : {K, 16})
                    for (float temp : {0.0f, 0.8f})
                        for (int f = 0; f < 2; ++f) {
                            basalt::kernels::CandidateDraw dr;
                            dr.temperature = temp;
                            dr.seed = 77;
                            dr.pos0 = 5;
                            dr.q_ids = dq_ids;
                            dr.q_p = dq_p;
                            std::vector<int32_t> ri[2], rq[2];
                            std::vector<float> rc[2], rp[2];
                            for (int sl = 0; sl < 2; ++sl) {
                                cudaMemset(dids, 0xff, P * 4);
                                cudaMemset(dconf, 0xff, P * 4);
                                cudaMemset(dq_ids, 0xff, (size_t) P * K * 4);
                                cudaMemset(dq_p, 0xff, (size_t) P * K * 4);
                                basalt::kernels::candidate_path(dlp, basalt::kernels::kLogprobStride, top, dh, sl ? dlpred : dp,
                                                                sl ? dlsucc : ds, R, dan + a, P, dids, dconf, dr, S, nullptr,
                                                                nullptr, f ? dpairs : nullptr,
                                                                sl ? sel : basalt::kernels::SelectorRows{});
                                ri[sl] = down(dids, P);
                                rc[sl] = down(dconf, P);
                                rq[sl] = down(dq_ids, (size_t) P * top);
                                rp[sl] = down(dq_p, (size_t) P * top);
                            }
                            const bool d = cudaGetLastError() != cudaSuccess || ri[0] != ri[1] ||
                                           std::memcmp(rc[0].data(), rc[1].data(), P * 4) != 0 || rq[0] != rq[1] ||
                                           std::memcmp(rp[0].data(), rp[1].data(), rp[0].size() * 4) != 0;
                            if (d)
                                std::printf("candidate_path shortlist anchor %d top %d temperature %.1f %s: FAIL\n", a ? 16 : 17,
                                            top, temp, f ? "pairs" : "walk");
                            bad += d;
                            ++cases;
                        }
            {   // the slots launch: both anchors at once
                std::vector<int32_t> si[2];
                std::vector<float> sc[2];
                for (int sl = 0; sl < 2; ++sl) {
                    cudaMemset(dsi, 0xff, (size_t) 2 * P * 4);
                    cudaMemset(dsc, 0xff, (size_t) 2 * P * 4);
                    basalt::kernels::candidate_path_slots(dlp, basalt::kernels::kLogprobStride, K, dh, sl ? dlpred : dp,
                                                          sl ? dlsucc : ds, R, dan, P, dsi, dsc, 2, 0, 0, 1, P, S,
                                                          sl ? sel : basalt::kernels::SelectorRows{});
                    si[sl] = down(dsi, (size_t) 2 * P);
                    sc[sl] = down(dsc, (size_t) 2 * P);
                }
                const bool d = cudaGetLastError() != cudaSuccess || si[0] != si[1] ||
                               std::memcmp(sc[0].data(), sc[1].data(), sc[0].size() * 4) != 0;
                if (d) std::printf("candidate_path_slots shortlist: FAIL\n");
                bad += d;
                ++cases;
            }
            {   // The slots walk and the solo paired walk must record the same proposal distribution.
                using basalt::kernels::CandidateDraw;
                std::vector<float> scale(P, .6f);
                for (int j = 1; j < P; j += 2) scale[j] = 1.f;
                float* dc = up(scale);
                const size_t bank = (size_t) P * K;
                int32_t* qi = nullptr;
                float* qp = nullptr;
                cudaMalloc(&qi, 2 * bank * sizeof(int32_t));
                cudaMalloc(&qp, 2 * bank * sizeof(float));
                std::vector<CandidateDraw> draws{{0.f, 3, 15, qi, qp}, {.8f, 4, 27, qi + bank, qp + bank}};
                auto* dd = up(draws);
                basalt::kernels::candidate_path_slots(dlp, basalt::kernels::kLogprobStride, K, dh, dlpred, dlsucc, R, dan,
                                                      P, dsi, dsc, 2, 0, 0, 1, P, S, sel, dd, dc);
                for (int a = 0; a < 2; ++a) {
                    auto draw = draws[a];
                    draw.q_ids = dq_ids;
                    draw.q_p = dq_p;
                    basalt::kernels::candidate_path(dlp, basalt::kernels::kLogprobStride, K, dh, dp, ds, R, dan + a,
                                                    P, dids, dconf, draw, S, nullptr, dc, dpairs);
                    const auto c0 = down(dconf, P), c1 = down(dsc + a * P, P);
                    const auto p0 = down(dq_p, bank), p1 = down(qp + a * bank, bank);
                    const bool d = down(dids, P) != down(dsi + a * P, P) ||
                                   down(dq_ids, bank) != down(qi + a * bank, bank) ||
                                   std::memcmp(c0.data(), c1.data(), P * sizeof(float)) != 0 ||
                                   std::memcmp(p0.data(), p1.data(), bank * sizeof(float)) != 0 ||
                                   cudaGetLastError() != cudaSuccess;
                    if (d) std::printf("candidate_path_slots scaled draws slot %d: FAIL\n", a);
                    bad += d;
                    ++cases;
                }
                cudaFree(dd);
                cudaFree(qp);
                cudaFree(qi);
                cudaFree(dc);
            }
            std::printf("candidate_path shortlist cases differing from the whole tables: %d of %d (%d of %d candidates "
                        "unlisted)\n", bad, cases, unlisted, P * K);
            if (bad || unlisted == 0 || unlisted == P * K) ++fails;
            cudaFree(dlpred);
            cudaFree(dlsucc);
            cudaFree(dcol);
            cudaFree(dpairs);
            cudaFree(dq_ids);
            cudaFree(dq_p);
            cudaFree(dan);
            cudaFree(dsi);
            cudaFree(dsc);
            cudaFreeHost(hpa);
            cudaFreeHost(hsa);
        }
        {   // microbench at the DFlash 2 selector's shape: a full-vocabulary codebook, 16 candidates, 7 positions; 64
            // candidate sets in turn, so most codebook rows come from DRAM
            const int BV = 248320, BK = 16, NS = 64;
            uint16_t *bp = nullptr, *bs = nullptr;
            float *blp = nullptr, *bpairs = nullptr;
            cudaMalloc(&bp, (size_t) BV * R * 2);
            cudaMalloc(&bs, (size_t) BV * R * 2);
            cudaMemset(bp, 0x3c, (size_t) BV * R * 2);
            cudaMemset(bs, 0x3c, (size_t) BV * R * 2);
            std::vector<float> lps((size_t) NS * P * basalt::kernels::kLogprobStride, 0.f);
            for (int q = 0; q < NS * P; ++q)
                for (int k = 0; k < BK; ++k) {
                    const int32_t id = (int32_t) (rng() % BV);
                    std::memcpy(&lps[(size_t) q * basalt::kernels::kLogprobStride + 2 + 2 * k], &id, 4);
                    lps[(size_t) q * basalt::kernels::kLogprobStride + 3 + 2 * k] = -0.3f * k + 0.1f * nd(rng);
                }
            blp = up(lps);
            cudaMalloc(&bpairs, basalt::kernels::candidate_path_pair_floats(P, BK) * 4);
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            for (int f = 0; f < 2; ++f) {
                const int iters = 640;
                for (int it = -NS; it < iters; ++it) {
                    if (it == 0) cudaEventRecord(e0, S);
                    basalt::kernels::candidate_path(blp + (size_t) ((it + NS) % NS) * P * basalt::kernels::kLogprobStride,
                                                    basalt::kernels::kLogprobStride, BK, dh, bp, bs, R, da, P, dids, dconf, {},
                                                    S, nullptr, nullptr, f ? bpairs : nullptr);
                }
                cudaEventRecord(e1, S);
                cudaEventSynchronize(e1);
                float ms = 0;
                cudaEventElapsedTime(&ms, e0, e1);
                std::printf("  bench candidate_path K=%d R=%d P=%d vocab %d %s: %.2f us per call\n", BK, R, P, BV,
                            f ? "pairs + walk" : "walk alone", 1e3 * ms / iters);
            }
            {   // the shortlist at that shape: a sixth of the vocabulary listed, the candidates listed and every eighth
                // set's anchor not (its predecessor rows from mapped host memory)
                std::vector<int32_t> col((size_t) BV, -1);
                int64_t nl = 0;
                for (int v = 0; v < BV; v += 6) col[(size_t) v] = (int32_t) nl++;
                for (int q = 0; q < NS * P; ++q)
                    for (int k = 0; k < BK; ++k) {
                        const int32_t id = (int32_t) (rng() % (BV / 6)) * 6;
                        std::memcpy(&lps[(size_t) q * basalt::kernels::kLogprobStride + 2 + 2 * k], &id, 4);
                    }
                cudaMemcpy(blp, lps.data(), lps.size() * 4, cudaMemcpyHostToDevice);
                uint16_t *lp_ = nullptr, *ls_ = nullptr, *hpa = nullptr, *hsa = nullptr, *vpa = nullptr, *vsa = nullptr;
                cudaMalloc(&lp_, (size_t) nl * R * 2);
                cudaMalloc(&ls_, (size_t) nl * R * 2);
                cudaMemset(lp_, 0x3c, (size_t) nl * R * 2);
                cudaMemset(ls_, 0x3c, (size_t) nl * R * 2);
                cudaHostAlloc((void**) &hpa, (size_t) BV * R * 2, cudaHostAllocMapped);
                cudaHostAlloc((void**) &hsa, (size_t) BV * R * 2, cudaHostAllocMapped);
                std::memset(hpa, 0x3c, (size_t) BV * R * 2);
                std::memset(hsa, 0x3c, (size_t) BV * R * 2);
                cudaHostGetDevicePointer((void**) &vpa, hpa, 0);
                cudaHostGetDevicePointer((void**) &vsa, hsa, 0);
                int32_t *dcol = up(col), *anc = nullptr;
                std::vector<int32_t> av(NS);
                for (int q = 0; q < NS; ++q) av[(size_t) q] = q % 8 == 0 ? 6 * (int32_t) (rng() % (BV / 6)) + 1 : 6 * q;
                anc = up(av);
                const basalt::kernels::SelectorRows sel{dcol, vpa, vsa};
                for (int c = 0; c < 4; ++c) {   // the whole tables, then the shortlist; the walk alone, then the pairs
                    const int iters = 640;
                    const bool sl = c >= 2, f = c % 2;
                    for (int it = -NS; it < iters; ++it) {
                        if (it == 0) cudaEventRecord(e0, S);
                        const int q = (it + NS) % NS;
                        basalt::kernels::candidate_path(blp + (size_t) q * P * basalt::kernels::kLogprobStride,
                                                        basalt::kernels::kLogprobStride, BK, dh, sl ? lp_ : bp, sl ? ls_ : bs, R,
                                                        anc + q, P, dids, dconf, {}, S, nullptr, nullptr, f ? bpairs : nullptr,
                                                        sl ? sel : basalt::kernels::SelectorRows{});
                    }
                    cudaEventRecord(e1, S);
                    cudaEventSynchronize(e1);
                    float ms = 0;
                    cudaEventElapsedTime(&ms, e0, e1);
                    std::printf("  bench candidate_path listed candidates, an eighth of the anchors unlisted, %s %s: %.2f us "
                                "per call\n", sl ? "shortlist" : "whole tables", f ? "pairs + walk" : "walk alone",
                                1e3 * ms / iters);
                }
                cudaFree(lp_);
                cudaFree(ls_);
                cudaFree(dcol);
                cudaFree(anc);
                cudaFreeHost(hpa);
                cudaFreeHost(hsa);
            }
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
            cudaFree(bp);
            cudaFree(bs);
            cudaFree(blp);
            cudaFree(bpairs);
        }
        // Best-first tree versus a double-precision CPU queue, including parent/depth/visibility metadata.
        using basalt::kernels::DraftTree;
        DraftTree* dtree = nullptr;
        cudaMalloc(&dtree, sizeof(DraftTree));
        basalt::kernels::candidate_tree(dlp, basalt::kernels::kLogprobStride, K, dh, dp, ds, R, da, P, 32, dtree, S);
        const auto tree = down(dtree, 1)[0];
        struct Edge { double score; int parent, token; };
        std::vector<Edge> queue;
        std::vector<int> tokens{anchor}, parents{-1}, depths{0};
        std::vector<uint32_t> masks{1};
        auto expand = [&](int parent, double base) {
            const int p = depths[parent];
            if (p >= P) return;
            std::vector<double> scores(K);
            double mx = -INFINITY;
            for (int k = 0; k < K; ++k) {
                int32_t token;
                std::memcpy(&token, &lp[(size_t) p * basalt::kernels::kLogprobStride + 2 + 2 * k], 4);
                double dot = 0;
                for (int r = 0; r < R; ++r)
                    dot += (double) fb(pred[(size_t) tokens[parent] * R + r]) * h[(size_t) p * R + r] * fb(succ[(size_t) token * R + r]);
                scores[k] = dot + lp[(size_t) p * basalt::kernels::kLogprobStride + 3 + 2 * k];
                mx = std::max(mx, scores[k]);
            }
            double sum = 0;
            for (double score : scores) sum += std::exp(score - mx);
            const double lse = mx + std::log(sum);
            for (int k = 0; k < K; ++k) {
                int32_t token;
                std::memcpy(&token, &lp[(size_t) p * basalt::kernels::kLogprobStride + 2 + 2 * k], 4);
                queue.push_back({base + scores[k] - lse, parent, token});
            }
        };
        expand(0, 0);
        for (int i = 1; i < 32; ++i) {
            const auto best = std::max_element(queue.begin(), queue.end(), [](const Edge& a, const Edge& b) { return a.score < b.score; });
            const Edge edge = *best;
            queue.erase(best);
            tokens.push_back(edge.token);
            parents.push_back(edge.parent);
            depths.push_back(depths[edge.parent] + 1);
            masks.push_back(masks[edge.parent] | (1u << i));
            expand(i, edge.score);
        }
        int tree_diff = tree.n_nodes != 32;
        for (int i = 0; i < 32; ++i)
            tree_diff += tree.tokens[i] != tokens[i] || tree.parent[i] != parents[i] || tree.depth[i] != depths[i] || tree.mask[i] != masks[i];
        std::printf("candidate_tree          nodes differing from CPU best-first: %d\n", tree_diff);
        if (tree_diff) ++fails;
        cudaEvent_t begin, end;
        cudaEventCreate(&begin); cudaEventCreate(&end);
        for (int nodes : {16, 32}) {
            cudaEventRecord(begin, S);
            for (int repeat = 0; repeat < 100; ++repeat)
                basalt::kernels::candidate_tree(dlp, basalt::kernels::kLogprobStride, K, dh, dp, ds, R, da, P, nodes, dtree, S);
            cudaEventRecord(end, S);
            cudaEventSynchronize(end);
            float ms;
            cudaEventElapsedTime(&ms, begin, end);
            int expanded = 0;
            for (int i = 0; i + 1 < nodes; ++i) expanded += depths[i] < P;
            std::printf("  bench candidate_tree nodes=%d K=64 R=256 cache-warm: %.1f us, %.1f effective GB/s\n",
                        nodes, ms * 10.0, expanded * R * (6.0 + 2.0 * K) / (ms * 10.0) / 1e3);
        }
        cudaEventDestroy(begin); cudaEventDestroy(end);
        std::fill(lp.begin(), lp.end(), 0.0f);
        for (int p = 0; p < P; ++p)
            for (int k = 0; k < K; ++k)
                std::memcpy(&lp[(size_t) p * basalt::kernels::kLogprobStride + 2 + 2 * k], &k, sizeof(k));
        cudaMemcpyAsync(dlp, lp.data(), lp.size() * sizeof(float), cudaMemcpyHostToDevice, S);
        cudaMemsetAsync(dh, 0, h.size() * sizeof(float), S);
        basalt::kernels::candidate_tree(dlp, basalt::kernels::kLogprobStride, K, dh, dp, ds, R, da, P, 32, dtree, S);
        const auto tied = down(dtree, 1)[0];
        int tie_diff = tied.n_nodes != 32;
        for (int i = 1; i < 32; ++i)
            tie_diff += tied.tokens[i] != i - 1 || tied.parent[i] != 0 || tied.depth[i] != 1 || tied.mask[i] != (1u | (1u << i));
        std::printf("candidate_tree          stable tied frontier differences: %d\n", tie_diff);
        if (tie_diff) ++fails;
        // the tree from every pair's dots at once (the pairs scratch) against the tree alone, bit for bit: the tied rows
        // above, then random rows at several candidate counts, depths, node counts and depth scales, with missing
        // candidates and a missing anchor
        {
            const auto same_tree = [&](int top, int depth, int nodes, const float* us, const float* cs, const int32_t* anc) {
                float* dpairs = nullptr;
                cudaMalloc(&dpairs, basalt::kernels::candidate_path_pair_floats(depth, top) * 4);
                DraftTree t[2];
                for (int f = 0; f < 2; ++f) {
                    cudaMemset(dtree, 0xff, sizeof(DraftTree));
                    basalt::kernels::candidate_tree(dlp, basalt::kernels::kLogprobStride, top, dh, dp, ds, R, anc, depth, nodes,
                                                    dtree, S, us, cs, f ? dpairs : nullptr);
                    t[f] = down(dtree, 1)[0];
                }
                cudaFree(dpairs);
                return std::memcmp(&t[0], &t[1], sizeof(DraftTree)) == 0;
            };
            int bad = !same_tree(K, P, 32, nullptr, nullptr, da), cases = 1;
            // A tie across the warp boundary: candidate 31 in lane 31 beats candidate 32 in lane 0.
            const int32_t missing = -1;
            for (int k = 0; k < 31; ++k) std::memcpy(&lp[2 + 2 * k], &missing, sizeof(missing));
            cudaMemcpyAsync(dlp, lp.data(), lp.size() * sizeof(float), cudaMemcpyHostToDevice, S);
            bad += !same_tree(33, 1, 5, nullptr, nullptr, da);
            ++cases;
            int32_t* dnone = up(std::vector<int32_t>{-1});
            // Cover both the short block and the full 15 positions of a Glimmer tree.
            constexpr int tree_depth = 15;
            lp.resize((size_t) tree_depth * basalt::kernels::kLogprobStride);
            h.resize((size_t) tree_depth * R);
            cudaFree(dlp);
            cudaFree(dh);
            dlp = up(lp);
            dh = up(h);
            for (int top : {8, 16, 64})
                for (int holes = 0; holes < 2; ++holes) {
                    for (int p = 0; p < tree_depth; ++p)
                        for (int k = 0; k < K; ++k) {
                            int32_t id = holes && (p == 2 || (k * 7 + p) % 5 == 0) ? -1 : (int32_t) (rng() % V);
                            std::memcpy(&lp[(size_t) p * basalt::kernels::kLogprobStride + 2 + 2 * k], &id, 4);
                            lp[(size_t) p * basalt::kernels::kLogprobStride + 3 + 2 * k] = -0.3f * k + 0.1f * nd(rng);
                        }
                    if (holes) lp[(size_t) 1 * basalt::kernels::kLogprobStride + 3] = lp[(size_t) 1 * basalt::kernels::kLogprobStride + 5];
                    cudaMemcpyAsync(dlp, lp.data(), lp.size() * sizeof(float), cudaMemcpyHostToDevice, S);
                    auto hr = randn(h.size(), 0.3f);
                    cudaMemcpyAsync(dh, hr.data(), hr.size() * sizeof(float), cudaMemcpyHostToDevice, S);
                    std::vector<float> u(tree_depth), c(tree_depth);
                    for (int p = 0; p < tree_depth; ++p) u[p] = 0.5f + 0.25f * p, c[p] = 1.5f - 0.125f * p;
                    float *du = up(u), *dc = up(c);
                    for (int depth : {1, 3, P, tree_depth})
                        for (int nodes : {2, 5, 16, 32})
                            for (int sc = 0; sc < 2; ++sc)
                                for (int an = 0; an < 2; ++an) {
                                    const bool d = !same_tree(top, depth, nodes, sc ? du : nullptr, sc ? dc : nullptr, an ? dnone : da);
                                    if (d) std::printf("candidate_tree pairs    top %d holes %d depth %d nodes %d scales %d anchor %d: FAIL\n",
                                                       top, holes, depth, nodes, sc, an ? -1 : anchor);
                                    bad += d;
                                    ++cases;
                                }
                    cudaFree(du);
                    cudaFree(dc);
                }
            cudaFree(dnone);
            std::printf("candidate_tree pairs    trees differing from the tree alone: %d of %d\n", bad, cases);
            if (bad) ++fails;
            cudaEvent_t b0, b1;
            cudaEventCreate(&b0); cudaEventCreate(&b1);
            float* bpairs = nullptr;
            cudaMalloc(&bpairs, basalt::kernels::candidate_path_pair_floats(P, K) * 4);
            for (int top : {16, 64})
                for (int nodes : {16, 32})
                    for (int f = 0; f < 2; ++f) {
                        cudaEventRecord(b0, S);
                        for (int repeat = 0; repeat < 100; ++repeat)
                            basalt::kernels::candidate_tree(dlp, basalt::kernels::kLogprobStride, top, dh, dp, ds, R, da, P, nodes,
                                                            dtree, S, nullptr, nullptr, f ? bpairs : nullptr);
                        cudaEventRecord(b1, S);
                        cudaEventSynchronize(b1);
                        float ms;
                        cudaEventElapsedTime(&ms, b0, b1);
                        std::printf("  bench candidate_tree top %d nodes %d %s: %.1f us\n", top, nodes, f ? "pairs" : "alone", ms * 10.0);
                    }
            cudaFree(bpairs);
            cudaEventDestroy(b0); cudaEventDestroy(b1);
        }
        cudaFree(dtree);
        cudaFree(dlp);
        cudaFree(dh);
    }
}
