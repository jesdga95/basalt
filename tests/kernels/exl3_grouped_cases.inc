// Multi-rate v8 bundled dispatch (`exl3_expert_grouped_v8`): mixed PAIR1 experts spanning KIND=1 (N<=42) and
// KIND=2 (N>=44), distinct (gu_type, d_type) pairs, and both NARROW (nc<=4) and wide (nc=6) entry counts
// must match separate `exl3_expert_grouped` calls bit-for-bit.
int pair_v8_grouped_check(cudaStream_t s) {
    constexpr int kMixed = 8, kG = kMixed + cpu::kStqPairRateCount, kT = 6;
    constexpr int kGuN[kMixed] = {24, 26, 40, 42, 44, 50, 56, 64};
    constexpr int kDnN[kMixed] = {26, 24, 42, 40, 56, 44, 64, 50};   // mixed KIND=1/KIND=2 and cross-paired gu/down rates
    // g0..3 W16 low rates and g4..7 W18 high rates: a mixed W16/W18 batch in one v8 launch
    constexpr int kGuW[kMixed] = {16, 16, 16, 16, 18, 18, 18, 18};
    constexpr int kDnW[kMixed] = {16, 16, 16, 16, 18, 18, 18, 18};
    constexpr float kLim = 10.0f;
    std::mt19937 rng(777);
    std::vector<float> x;
    inputs(x, kT, rng);
    const size_t vec_bytes = cpu::exl3_vec_bytes(H, FF);

    std::vector<cpu::NativeFmt> fmts(kG);
    std::vector<k::NativeExpertLayout> lays(kG);
    std::vector<std::vector<uint8_t>> h_blobs(kG);
    std::vector<uint8_t*> d_blobs(kG, nullptr);
    for (int g = 0; g < kG; ++g) {
        if (g < kMixed) {
            if (!fmt_pair_of_w(kGuN[g], kGuW[g], fmts[g], kDnN[g], kDnW[g])) return 1;
        } else {
            // Exercise all 36 PAIR1 buckets in one batch, including equal rates with different windows.
            const int t = cpu::kStqPairTypeBase + g - kMixed;
            if (!fmt_pair_of_w(cpu::stq_pair_n(t), cpu::stq_pair_window(t), fmts[g])) return 1;
        }
        lays[g] = k::exl3_expert_layout(fmts[g].gu_type, fmts[g].d_type, H, FF);
        h_blobs[g].resize(fmts[g].bytes);
        random_blob(fmts[g], h_blobs[g].data(), rng);
        CK(cudaMalloc(&d_blobs[g], fmts[g].bytes));
        CK(cudaMemcpy(d_blobs[g], h_blobs[g].data(), fmts[g].bytes, cudaMemcpyHostToDevice));
    }
    // Mix nc = 1, 2, 3, 4 (NARROW) and nc = 5, 6 (wide) across KIND=1 (g=0..3) and KIND=2 (g=4..7)
    std::vector<std::vector<int>> g_toks = {
        {0, 2}, {1}, {0, 1, 2, 3, 4, 5}, {2, 4, 5},
        {0, 1, 2, 3, 4}, {3, 5}, {0, 1, 2, 3}, {4}
    };
    g_toks.resize(kG, {0});
    int kE = 0;
    for (const auto& v : g_toks) kE += (int) v.size();
    std::vector<unsigned long long> ptr(kG);
    std::vector<int32_t> start(kG + 1), dst(kE), tok(kE);
    std::vector<uint32_t> vec_off(kG), dn_off(kG);
    int ne = 0;
    for (int g = 0; g < kG; ++g) {
        ptr[g] = (unsigned long long) d_blobs[g];
        start[g] = ne;
        vec_off[g] = (uint32_t) (lays[g].bytes - vec_bytes);
        dn_off[g] = (uint32_t) lays[g].down_off;
        for (int t : g_toks[g]) {
            dst[ne] = kE - 1 - ne;   // reversed dst rows to verify ent_dst indexing
            tok[ne] = t;
            ++ne;
        }
    }
    start[kG] = ne;

    // Reference: separate `exl3_expert_grouped` call per expert
    float *d_x = nullptr, *d_out_ref = nullptr, *d_out_v8 = nullptr;
    void* d_scr = nullptr;
    CK(cudaMalloc(&d_x, (size_t) kT * H * 4));
    CK(cudaMalloc(&d_out_ref, (size_t) kE * H * 4));
    CK(cudaMalloc(&d_out_v8, (size_t) kE * H * 4));
    CK(cudaMalloc(&d_scr, k::exl3_expert_scratch_bytes(kE, H, FF)));
    CK(cudaMemcpy(d_x, x.data(), (size_t) kT * H * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(d_out_ref, 0, (size_t) kE * H * 4));
    CK(cudaMemset(d_out_v8, 0, (size_t) kE * H * 4));

    unsigned long long* d_ptr = nullptr;
    int32_t *d_start = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr, *d_gui = nullptr, *d_di = nullptr;
    uint32_t *d_vo = nullptr, *d_do = nullptr;
    CK(cudaMalloc(&d_ptr, kG * sizeof(unsigned long long)));
    CK(cudaMalloc(&d_start, (kG + 1) * 4));
    CK(cudaMalloc(&d_ng, 4));
    CK(cudaMalloc(&d_dst, kE * 4));
    CK(cudaMalloc(&d_tok, kE * 4));
    CK(cudaMalloc(&d_vo, kG * 4));
    CK(cudaMalloc(&d_do, kG * 4));
    CK(cudaMalloc(&d_gui, kG * 4));
    CK(cudaMalloc(&d_di, kG * 4));

    std::vector<float> h_hid_ref((size_t) kE * FF);
    for (int g = 0; g < kG; ++g) {
        const int cnt = start[g + 1] - start[g];
        const int32_t st1[2] = {0, cnt}, ng1 = 1;
        CK(cudaMemcpy(d_ptr, &ptr[g], sizeof(unsigned long long), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_start, st1, 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ng, &ng1, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_dst, dst.data() + start[g], (size_t) cnt * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tok, tok.data() + start[g], (size_t) cnt * 4, cudaMemcpyHostToDevice));
        k::exl3_expert_grouped(lays[g], d_ptr, d_start, d_ng, d_dst, d_tok, 1, cnt, d_x, d_scr, d_out_ref, s, 1, kLim);
        const float* d_hid = k::exl3_expert_hidden(lays[g], d_ptr, d_start, d_ng, cnt, d_scr, s, kLim);
        CK(cudaMemcpyAsync(h_hid_ref.data() + (size_t) start[g] * FF, d_hid, (size_t) cnt * FF * 4,
                           cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
    }

    // Bundled v8 dispatch: group by gu_type and d_type separately
    std::vector<int32_t> gu_idx, d_idx;
    std::vector<k::Exl3RateBucket> gu_b, d_b;
    bool gdone[kG] = {}, ddone[kG] = {};
    for (int g0 = 0; g0 < kG; ++g0) {
        if (!gdone[g0]) {
            const int off = (int) gu_idx.size();
            for (int g = g0; g < kG; ++g)
                if (!gdone[g] && fmts[g].gu_type == fmts[g0].gu_type) { gdone[g] = true; gu_idx.push_back(g); }
            gu_b.push_back({fmts[g0].gu_type, off, (int) gu_idx.size() - off, lays[g0].up_off});
        }
        if (!ddone[g0]) {
            const int off = (int) d_idx.size();
            for (int g = g0; g < kG; ++g)
                if (!ddone[g] && fmts[g].d_type == fmts[g0].d_type) { ddone[g] = true; d_idx.push_back(g); }
            d_b.push_back({fmts[g0].d_type, off, (int) d_idx.size() - off, 0});
        }
    }
    if (gu_b.size() != cpu::kStqPairRateCount || d_b.size() != cpu::kStqPairRateCount) return 1;
    const int32_t ng_all = kG;
    CK(cudaMemcpy(d_ptr, ptr.data(), kG * sizeof(unsigned long long), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_start, start.data(), (kG + 1) * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ng, &ng_all, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dst, dst.data(), kE * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, tok.data(), kE * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vo, vec_off.data(), kG * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_do, dn_off.data(), kG * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gui, gu_idx.data(), kG * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_di, d_idx.data(), kG * 4, cudaMemcpyHostToDevice));

    k::exl3_expert_grouped_v8(H, FF, d_ptr, d_start, d_ng, d_dst, d_tok, d_vo, d_do, d_gui, gu_b.data(), (int) gu_b.size(),
                              d_di, d_b.data(), (int) d_b.size(), kE, d_x, d_scr, d_out_v8, s, kLim);
    const float* d_hid_v8 = k::exl3_expert_hidden_v8(H, FF, d_ptr, d_start, d_ng, d_vo, kE, d_scr, s, kLim);

    std::vector<float> h_ref((size_t) kE * H), h_v8((size_t) kE * H), h_hid_v8((size_t) kE * FF);
    CK(cudaMemcpyAsync(h_ref.data(), d_out_ref, h_ref.size() * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaMemcpyAsync(h_v8.data(), d_out_v8, h_v8.size() * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaMemcpyAsync(h_hid_v8.data(), d_hid_v8, h_hid_v8.size() * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));

    const bool exact = std::memcmp(h_ref.data(), h_v8.data(), h_ref.size() * 4) == 0;
    const bool exact_hid_v8 = std::memcmp(h_hid_ref.data(), h_hid_v8.data(), h_hid_ref.size() * 4) == 0;
    // Also verify original-basis hidden h against double-precision CPU reference on group 0's entries.
    bool ok_hid_cpu = true;
    {
        Ref ref;
        ref.decode(fmts[0], h_blobs[0].data());
        const uint8_t* v = h_blobs[0].data() + fmts[0].bytes - fmts[0].tail;
        for (int e = start[0]; e < start[1]; ++e) {
            const float* xt = x.data() + (size_t) tok[e] * H;
            std::vector<double> xd(xt, xt + H), gg((size_t) FF), uu((size_t) FF), hh((size_t) FF);
            matrix_d(ref.g, v, v + 2 * H, H, FF, xd.data(), gg.data());
            matrix_d(ref.u, v + 2 * (H + FF), v + 2 * (2 * H + FF), H, FF, xd.data(), uu.data());
            for (int r = 0; r < FF; ++r) {
                const double gv = std::min(gg[(size_t) r], (double) kLim);
                const double uv = std::max(std::min(uu[(size_t) r], (double) kLim), -(double) kLim);
                hh[(size_t) r] = gv / (1.0 + std::exp(-gv)) * uv;
            }
            std::vector<float> got_h(h_hid_ref.begin() + (size_t) e * FF, h_hid_ref.begin() + (size_t) (e + 1) * FF);
            ok_hid_cpu = ok_hid_cpu && err_ok(err_of(got_h, hh));
        }
    }
    std::printf("PAIR1 v8 bundled multi-rate (%d groups, %zu gu / %zu down buckets) vs separate: %s (hidden v8 %s, cpu %s)\n",
                kG, gu_b.size(), d_b.size(), exact ? "BIT-EXACT ok" : "DIFFER FAIL",
                exact_hid_v8 ? "BIT-EXACT ok" : "DIFFER FAIL", ok_hid_cpu ? "ok" : "FAIL");

    // Band-pair cp.async (>= 512 blocks) and small-grid rows fallback (< 512 blocks on BOTH gu & down):
    // covers all 25 W16 PAIR1 rates (static + dynamic, KIND=1/2), nc=1..10 (NARROW/WIDE/multi-chunk), and NWARP=4/5/8,
    // plus mixed W16/W18 and all-W18 batches that stay on the optimized band-pair W18 path.
    bool exact_bp = true;
    const int cases[6][4] = {{H, FF, 25, 0}, {1024, 384, 25, 0}, {H, FF, 4, 0}, {1024, 384, 4, 0},
                             {H, FF, 25, 1}, {H, FF, 25, 2}};
    constexpr int kNR = (cpu::kStqPairMaxN - cpu::kStqPairMinN) / 2 + 1;
    constexpr int kNR18 = (cpu::kStqPairW18MaxN - cpu::kStqPairW18MinN) / 2 + 1;
    constexpr int kSmGu[4] = {24, 40, 48, 64}, kSmDn[4] = {64, 48, 40, 24}, kSmCnt[4] = {3, 6, 8, 9};
    for (int ci = 0; ci < 6; ++ci) {
        const int gH = cases[ci][0], gFF = cases[ci][1], kBGN = cases[ci][2];
        const int wmode = cases[ci][3];   // 0 W16, 1 mixed W16/W18 per rate, 2 all W18
        const bool mix_w18 = wmode == 1;
        const bool all_w18 = wmode == 2;
        std::vector<k::NativeExpertLayout> blays(kBGN);
        std::vector<uint8_t*> bblobs(kBGN, nullptr);
        std::vector<unsigned long long> bptr(kBGN);
        std::vector<int32_t> bstart(kBGN + 1), bdst, btok, bgui(kBGN), bdi(kBGN), bgu_t(kBGN), bd_t(kBGN);
        std::vector<uint32_t> bvo(kBGN), bdo(kBGN);
        std::vector<k::Exl3RateBucket> bgub, bdb;
        const size_t bvec = cpu::exl3_vec_bytes(gH, gFF);
        int bne = 0;
        for (int g = 0; g < kBGN; ++g) {
            cpu::NativeFmt bf;
            const int gn = kBGN == 4 ? kSmGu[g]
                                     : (all_w18 ? cpu::kStqPairW18MinN + 2 * (g % kNR18)
                                                : cpu::kStqPairMinN + 2 * (g % kNR));
            const int dn = kBGN == 4 ? kSmDn[g]
                                     : (all_w18 ? cpu::kStqPairW18MinN + 2 * ((g + 5) % kNR18)
                                                : cpu::kStqPairMinN + 2 * ((g + 5) % kNR));
            const int gw = all_w18 ? 18 : (mix_w18 ? (gn >= 48 ? 18 : 16) : 16);
            const int dw = all_w18 ? 18 : (mix_w18 ? (dn >= 48 ? 18 : 16) : 16);
            if (!fmt_pair_of_w(gn, gw, bf, dn, dw)) return 1;
            blays[g] = k::exl3_expert_layout(bf.gu_type, bf.d_type, gH, gFF);
            bgu_t[g] = bf.gu_type; bd_t[g] = bf.d_type;
            std::vector<uint8_t> hb(blays[g].bytes);
            const size_t tr = blays[g].bytes - bvec;
            for (size_t i = 0; i < tr; ++i) hb[i] = (uint8_t) rng();
            uint8_t* vp = hb.data() + tr;
            const int vn[6] = {gH, gFF, gH, gFF, gFF, gH};
            std::uniform_real_distribution<float> su(0.004f, 0.02f), sv(0.6f, 1.6f);
            for (int m = 0; m < 6; ++m)
                for (int i = 0; i < vn[m]; ++i, vp += 2)
                    put_f16(vp, ((rng() & 1) ? -1.f : 1.f) * (m % 2 ? sv(rng) : su(rng)));
            CK(cudaMalloc(&bblobs[g], blays[g].bytes));
            CK(cudaMemcpy(bblobs[g], hb.data(), blays[g].bytes, cudaMemcpyHostToDevice));
            bptr[g] = (unsigned long long) bblobs[g]; bstart[g] = bne;
            bvo[g] = (uint32_t) (blays[g].bytes - bvec); bdo[g] = (uint32_t) blays[g].down_off;
            const int cnt = kBGN == 4 ? kSmCnt[g] : (g == 0 ? 8 : g == 2 ? 6 : g == 7 ? 5 : g == 10 ? 7 : g == 13 ? 9 : g == 14 ? 10 : (1 + (g % 4)));
            for (int j = 0; j < cnt; ++j) { bdst.push_back(bne); btok.push_back(j % kT); ++bne; }
        }
        bstart[kBGN] = bne;
        std::vector<bool> bdg(kBGN, false), bdd(kBGN, false);
        for (int g0 = 0, gp = 0, dp = 0; g0 < kBGN; ++g0) {
            if (!bdg[g0]) {
                const int off = gp;
                for (int g = g0; g < kBGN; ++g) if (!bdg[g] && bgu_t[g] == bgu_t[g0]) { bdg[g] = true; bgui[gp++] = g; }
                bgub.push_back({bgu_t[g0], off, gp - off, blays[g0].up_off});
            }
            if (!bdd[g0]) {
                const int off = dp;
                for (int g = g0; g < kBGN; ++g) if (!bdd[g] && bd_t[g] == bd_t[g0]) { bdd[g] = true; bdi[dp++] = g; }
                bdb.push_back({bd_t[g0], off, dp - off, 0});
            }
        }
        float *bd_x = nullptr, *bd_ref = nullptr, *bd_v8 = nullptr; void* bd_scr = nullptr; unsigned long long* bd_ptr = nullptr;
        int32_t *bd_st = nullptr, *bd_ng = nullptr, *bd_dst = nullptr, *bd_tok = nullptr, *bd_gui = nullptr, *bd_di = nullptr;
        uint32_t *bd_vo = nullptr, *bd_do = nullptr;
        CK(cudaMalloc(&bd_x, (size_t) kT * gH * 4)); CK(cudaMalloc(&bd_ref, (size_t) bne * gH * 4));
        CK(cudaMalloc(&bd_v8, (size_t) bne * gH * 4)); CK(cudaMalloc(&bd_scr, k::exl3_expert_scratch_bytes(bne, gH, gFF)));
        CK(cudaMalloc(&bd_ptr, (size_t) kBGN * sizeof(unsigned long long))); CK(cudaMalloc(&bd_st, (size_t) (kBGN + 1) * 4));
        CK(cudaMalloc(&bd_ng, 4)); CK(cudaMalloc(&bd_dst, (size_t) bne * 4)); CK(cudaMalloc(&bd_tok, (size_t) bne * 4));
        CK(cudaMalloc(&bd_vo, (size_t) kBGN * 4)); CK(cudaMalloc(&bd_do, (size_t) kBGN * 4));
        CK(cudaMalloc(&bd_gui, (size_t) kBGN * 4)); CK(cudaMalloc(&bd_di, (size_t) kBGN * 4));
        std::vector<float> bx((size_t) kT * gH), hbr((size_t) bne * gH), hbv((size_t) bne * gH);
        for (float& v : bx) v = std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
        CK(cudaMemcpy(bd_x, bx.data(), bx.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(bd_ref, 0, hbr.size() * 4)); CK(cudaMemset(bd_v8, 0, hbv.size() * 4));
        for (int g = 0; g < kBGN; ++g) {
            const int cnt = bstart[g + 1] - bstart[g];
            const int32_t st1[2] = {0, cnt}, ng1 = 1;
            CK(cudaMemcpy(bd_ptr, &bptr[g], sizeof(unsigned long long), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(bd_st, st1, 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(bd_ng, &ng1, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(bd_dst, bdst.data() + bstart[g], (size_t) cnt * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(bd_tok, btok.data() + bstart[g], (size_t) cnt * 4, cudaMemcpyHostToDevice));
            k::exl3_expert_grouped(blays[g], bd_ptr, bd_st, bd_ng, bd_dst, bd_tok, 1, cnt, bd_x, bd_scr, bd_ref, s, 1, kLim);
        }
        const int32_t bng = kBGN;
        auto h2d = [](void* d, const void* h, size_t n) { CK(cudaMemcpy(d, h, n, cudaMemcpyHostToDevice)); };
        h2d(bd_ptr, bptr.data(), (size_t) kBGN * sizeof(unsigned long long)); h2d(bd_st, bstart.data(), (size_t) (kBGN + 1) * 4);
        h2d(bd_ng, &bng, 4); h2d(bd_dst, bdst.data(), (size_t) bne * 4); h2d(bd_tok, btok.data(), (size_t) bne * 4);
        h2d(bd_vo, bvo.data(), (size_t) kBGN * 4); h2d(bd_do, bdo.data(), (size_t) kBGN * 4);
        h2d(bd_gui, bgui.data(), (size_t) kBGN * 4); h2d(bd_di, bdi.data(), (size_t) kBGN * 4);
        k::exl3_expert_grouped_v8(gH, gFF, bd_ptr, bd_st, bd_ng, bd_dst, bd_tok, bd_vo, bd_do, bd_gui, bgub.data(),
                                  (int) bgub.size(), bd_di, bdb.data(), (int) bdb.size(), bne, bd_x, bd_scr, bd_v8, s, kLim);
        CK(cudaMemcpyAsync(hbr.data(), bd_ref, hbr.size() * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(hbv.data(), bd_v8, hbv.size() * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        const bool ok_b = std::memcmp(hbr.data(), hbv.data(), hbr.size() * 4) == 0;
        exact_bp = exact_bp && ok_b;
        std::printf("PAIR1 v8 %s (%dx%d, %d grp, gu %d / dn %d blks, %zu/%zu bkt) vs separate: %s\n",
                    all_w18 ? "all-W18 band-pair"
                            : (mix_w18 ? "mixed W16/W18 band-pair" : (kBGN == 4 ? "rows fallback" : "band-pair cp.async")),
                    gH, gFF, kBGN, 2 * (gFF / 32) * kBGN, (gH / 32) * kBGN, bgub.size(), bdb.size(),
                    ok_b ? "BIT-EXACT ok" : "DIFFER FAIL");
        for (auto* p : bblobs) cudaFree(p);
        cudaFree(bd_x); cudaFree(bd_ref); cudaFree(bd_v8); cudaFree(bd_scr); cudaFree(bd_ptr); cudaFree(bd_st);
        cudaFree(bd_ng); cudaFree(bd_dst); cudaFree(bd_tok); cudaFree(bd_vo); cudaFree(bd_do); cudaFree(bd_gui); cudaFree(bd_di);
    }

    // Device-planned v8 dispatch (`exl3_expert_grouped_v8_dev`): CUDA-graph-compatible, zero host buckets
    std::vector<k::Exl3ExpertDesc> h_descs(kG);
    for (int g = 0; g < kG; ++g)
        h_descs[g] = k::exl3_expert_desc_pair1(fmts[g].gu_type, fmts[g].d_type, H, FF);
    std::vector<int32_t> h_eids(kE, 0);
    for (int g = 0; g < kG; ++g)
        for (int e = start[g]; e < start[g + 1]; ++e) h_eids[dst[e]] = g;
    k::Exl3ExpertDesc* d_descs = nullptr;
    int32_t* d_eids = nullptr;
    float* d_out_dev = nullptr;
    CK(cudaMalloc(&d_descs, (size_t) kG * sizeof(k::Exl3ExpertDesc)));
    CK(cudaMalloc(&d_eids, (size_t) kE * 4));
    CK(cudaMalloc(&d_out_dev, (size_t) kE * H * 4));
    CK(cudaMemcpy(d_descs, h_descs.data(), (size_t) kG * sizeof(k::Exl3ExpertDesc), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_eids, h_eids.data(), (size_t) kE * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(d_out_dev, 0, (size_t) kE * H * 4));
    {
        k::PdlScope pdl(true);
        k::exl3_expert_grouped_v8_dev(H, FF, d_descs, d_eids, d_ptr, d_start, d_ng, d_dst, d_tok, kG, kE, d_x, d_scr,
                                      d_out_dev, s, 0, kLim);
    }
    const float* d_hid_dev = k::exl3_expert_hidden_v8_dev(H, FF, d_descs, d_eids, d_ptr, d_start, d_ng, d_dst, kE,
                                                          d_scr, s, kLim);
    std::vector<float> h_dev((size_t) kE * H), h_hid_dev((size_t) kE * FF);
    CK(cudaMemcpyAsync(h_dev.data(), d_out_dev, h_dev.size() * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaMemcpyAsync(h_hid_dev.data(), d_hid_dev, h_hid_dev.size() * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    const bool exact_dev = std::memcmp(h_ref.data(), h_dev.data(), h_ref.size() * 4) == 0;
    const bool exact_hid_dev = std::memcmp(h_hid_ref.data(), h_hid_dev.data(), h_hid_ref.size() * 4) == 0;
    std::printf("PAIR1 v8 device-planned multi-rate (%d groups) vs separate: %s (hidden %s)\n",
                kG, exact_dev ? "BIT-EXACT ok" : "DIFFER FAIL", exact_hid_dev ? "BIT-EXACT ok" : "DIFFER FAIL");
    cudaFree(d_descs); cudaFree(d_eids); cudaFree(d_out_dev);

    for (auto* p : d_blobs) cudaFree(p);
    cudaFree(d_x); cudaFree(d_out_ref); cudaFree(d_out_v8); cudaFree(d_scr);
    cudaFree(d_ptr); cudaFree(d_start); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok);
    cudaFree(d_vo); cudaFree(d_do); cudaFree(d_gui); cudaFree(d_di);
    return (exact && exact_bp && exact_dev && exact_hid_v8 && ok_hid_cpu && exact_hid_dev) ? 0 : 1;
}
