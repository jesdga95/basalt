static bool check_wide_hc8(bool bench_wide, cudaStream_t s, cudaEvent_t e0, cudaEvent_t e1,
                     void* devict, size_t evict_bytes, int& failures) {
    constexpr int HC = 4, NE = 512, KT = 10;
    // Wide-window hc8 identity (T = 9..256 vs T = 1, bitwise): both 2048/256 (A3B) and 2560/320 (Flash-Next, with and
    // without router, gate_sh, xq, xq_sh).
    {
        constexpr int WM = 256;
        const int widths[] = {2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 96, 128, 129, 192, 224, 255, 256};
        struct WideShape { int n, lr; bool can_router; const char* tag; };
        const WideShape shapes[] = {{2048, 256, false, "a3b"}, {2560, 320, true, "flash"}};
        int wbad = 0;
        for (const WideShape& sh : shapes) {
            const int wn_embd = sh.n, wD = wn_embd * HC, wLR = sh.lr;
            std::mt19937 wrng(77u + (unsigned) wn_embd);
            std::normal_distribution<float> wnd(0.f, 1.f);
            std::vector<float> hR((size_t) WM * wD), hbo((size_t) WM * wn_embd), hinj((size_t) WM * HC), hwn(wD);
            for (auto& v : hR) v = wnd(wrng);
            for (auto& v : hbo) v = 0.5f * wnd(wrng);
            for (auto& v : hinj) v = wnd(wrng);
            for (auto& v : hwn) v = 1.0f + 0.3f * wnd(wrng);
            std::vector<uint16_t> hwd((size_t) wLR * wD), hwu((size_t) wD * wLR), hwi((size_t) HC * wD),
                                  hwr((size_t) NE * wn_embd), hwgi(wn_embd);
            for (auto& v : hwd) v = bf16(0.02f * wnd(wrng));
            for (auto& v : hwu) v = bf16(0.05f * wnd(wrng));
            for (auto& v : hwi) v = bf16(0.02f * wnd(wrng));
            for (auto& v : hwr) v = bf16(0.05f * wnd(wrng));
            for (auto& v : hwgi) v = bf16(0.05f * wnd(wrng));
            uint16_t *gd = nullptr, *gu = nullptr, *gi = nullptr, *gr = nullptr, *ggi = nullptr;
            float *gR = nullptr, *gbo = nullptr, *ginj = nullptr, *gwn = nullptr, *gxn = nullptr,
                  *glo = nullptr, *grs = nullptr, *gio = nullptr, *gmix = nullptr, *glg = nullptr,
                  *gw = nullptr, *ggsh = nullptr;
            int32_t* gids = nullptr;
            void *gxq = nullptr, *gxqs = nullptr;
            const size_t qb = K::native_q8_1_bytes(wn_embd, WM);
            cudaMalloc((void**) &gd, hwd.size() * 2); cudaMalloc((void**) &gu, hwu.size() * 2);
            cudaMalloc((void**) &gi, hwi.size() * 2); cudaMalloc((void**) &gr, hwr.size() * 2);
            cudaMalloc((void**) &ggi, hwgi.size() * 2);
            cudaMalloc((void**) &gR, hR.size() * 4); cudaMalloc((void**) &gbo, hbo.size() * 4);
            cudaMalloc((void**) &ginj, hinj.size() * 4); cudaMalloc((void**) &gwn, hwn.size() * 4);
            cudaMalloc((void**) &gxn, hR.size() * 4); cudaMalloc((void**) &glo, (size_t) WM * wLR * 4);
            cudaMalloc((void**) &grs, (size_t) WM * HC * 4); cudaMalloc((void**) &gio, (size_t) WM * HC * 4);
            cudaMalloc((void**) &gmix, (size_t) WM * wn_embd * 4); cudaMalloc((void**) &glg, (size_t) WM * NE * 4);
            cudaMalloc((void**) &gw, (size_t) WM * KT * 4); cudaMalloc((void**) &gids, (size_t) WM * KT * 4);
            cudaMalloc((void**) &ggsh, (size_t) WM * 4); cudaMalloc(&gxq, qb); cudaMalloc(&gxqs, qb);
            cudaMemcpy(gd, hwd.data(), hwd.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(gu, hwu.data(), hwu.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(gi, hwi.data(), hwi.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(gr, hwr.data(), hwr.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(ggi, hwgi.data(), hwgi.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(gbo, hbo.data(), hbo.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(ginj, hinj.data(), hinj.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(gwn, hwn.data(), hwn.size() * 4, cudaMemcpyHostToDevice);
            K::hc8_prepare(gd, wLR, wD); K::hc8_prepare(gu, wD, wLR); K::hc8_prepare(gi, HC, wD);
            struct Cfg { bool apply, inject, router; };
            std::vector<Cfg> cfgs = {{false, true, false}, {true, true, false}, {true, false, false}};
            if (sh.can_router) cfgs.push_back({true, true, true});
            for (const Cfg& cfg : cfgs) {
                auto make_args = [&](int T, int off) {
                    K::HcFusedArgs a;
                    a.T = T; a.n_embd = wn_embd;
                    a.R = gR + (size_t) off * wD; a.R_out = gR + (size_t) off * wD;
                    a.apply = cfg.apply; a.bo_prev = gbo + (size_t) off * wn_embd; a.inj_prev = ginj + (size_t) off * HC;
                    a.w_norm = gwn; a.w_down = gd; a.w_up = gu; a.w_inject = cfg.inject ? gi : nullptr;
                    a.lo = glo + (size_t) off * wLR; a.rs = grs + (size_t) off * HC;
                    a.inject_out = gio + (size_t) off * HC; a.mixed = gmix + (size_t) off * wn_embd;
                    a.xn = gxn + (size_t) off * wD;
                    a.xq = (char*) gxq + (size_t) off * (wn_embd / 32) * 36;
                    if (cfg.router) {
                        a.w_router = gr; a.logits = glg + (size_t) off * NE;
                        a.ids = gids + (size_t) off * KT; a.weights = gw + (size_t) off * KT;
                        a.w_gate_sh = ggi; a.gate_sh = ggsh + off;
                        a.xq_sh = (char*) gxqs + (size_t) off * (wn_embd / 32) * 36;
                    }
                    return a;
                };
                // Reference: each token alone (T = 1, tile path)
                cudaMemcpy(gR, hR.data(), hR.size() * 4, cudaMemcpyHostToDevice);
                cudaMemset(glo, 0xee, (size_t) WM * wLR * 4); cudaMemset(grs, 0xee, (size_t) WM * HC * 4);
                cudaMemset(gio, 0xee, (size_t) WM * HC * 4); cudaMemset(gmix, 0xee, (size_t) WM * wn_embd * 4);
                cudaMemset(gxq, 0xee, qb); cudaMemset(gxqs, 0xee, qb);
                cudaMemset(glg, 0xee, (size_t) WM * NE * 4); cudaMemset(gids, 0xee, (size_t) WM * KT * 4);
                cudaMemset(gw, 0xee, (size_t) WM * KT * 4); cudaMemset(ggsh, 0xee, (size_t) WM * 4);
                {
                    K::PdlScope ps(true);
                    for (int t = 0; t < WM; ++t) K::hc_fused_read(make_args(1, t), s);
                }
                cudaStreamSynchronize(s);
                std::vector<float> rR(hR.size()), rlo((size_t) WM * wLR), rrs((size_t) WM * HC), rio((size_t) WM * HC),
                                   rmix((size_t) WM * wn_embd), rlg((size_t) WM * NE), rw((size_t) WM * KT), rgsh(WM);
                std::vector<int32_t> rids((size_t) WM * KT);
                std::vector<uint8_t> rxq(qb), rxqs(qb);
                cudaMemcpy(rR.data(), gR, rR.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(rlo.data(), glo, rlo.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(rrs.data(), grs, rrs.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(rio.data(), gio, rio.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(rmix.data(), gmix, rmix.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(rxq.data(), gxq, qb, cudaMemcpyDeviceToHost);
                if (cfg.router) {
                    cudaMemcpy(rlg.data(), glg, rlg.size() * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(rids.data(), gids, rids.size() * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(rw.data(), gw, rw.size() * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(rgsh.data(), ggsh, rgsh.size() * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(rxqs.data(), gxqs, qb, cudaMemcpyDeviceToHost);
                }
                std::vector<float> tR(hR.size()), tlo(rlo.size()), trs(rrs.size()), tio(rio.size()),
                                   tmix(rmix.size()), tlg(rlg.size()), tw(rw.size()), tgsh(WM);
                std::vector<int32_t> tids(rids.size());
                std::vector<uint8_t> txq(qb), txqs(qb);
                int cbad = 0;
                for (int W : widths) {
                    cudaMemcpy(gR, hR.data(), (size_t) W * wD * 4, cudaMemcpyHostToDevice);
                    cudaMemset(glo, 0xee, (size_t) W * wLR * 4); cudaMemset(grs, 0xee, (size_t) W * HC * 4);
                    cudaMemset(gio, 0xee, (size_t) W * HC * 4); cudaMemset(gmix, 0xee, (size_t) W * wn_embd * 4);
                    cudaMemset(gxq, 0xee, (size_t) W * (wn_embd / 32) * 36);
                    if (cfg.router) {
                        cudaMemset(glg, 0xee, (size_t) W * NE * 4); cudaMemset(gids, 0xee, (size_t) W * KT * 4);
                        cudaMemset(gw, 0xee, (size_t) W * KT * 4); cudaMemset(ggsh, 0xee, (size_t) W * 4);
                        cudaMemset(gxqs, 0xee, (size_t) W * (wn_embd / 32) * 36);
                    }
                    {
                        K::PdlScope ps(true);
                        // Without the residual update, replay a short prefix before the
                        // full read to force queue and Q8 counter reuse across widths.
                        if (!cfg.apply && !cfg.router && W > 1) {
                            for (int rep = 0; rep < 16; ++rep)
                                K::hc_fused_read(make_args(1 + rep % (W - 1), 0), s);
                            cudaMemsetAsync(gxq, 0xee, (size_t) W * (wn_embd / 32) * 36, s);
                        }
                        K::hc_fused_read(make_args(W, 0), s);
                    }
                    if (cudaStreamSynchronize(s) != cudaSuccess) {
                        std::printf("wide hc8 %s T=%d failed: %s\n", sh.tag, W, cudaGetErrorString(cudaGetLastError()));
                        return false;
                    }
                    cudaMemcpy(tR.data(), gR, (size_t) W * wD * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(tlo.data(), glo, (size_t) W * wLR * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(trs.data(), grs, (size_t) W * HC * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(tio.data(), gio, (size_t) W * HC * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(tmix.data(), gmix, (size_t) W * wn_embd * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(txq.data(), gxq, (size_t) W * (wn_embd / 32) * 36, cudaMemcpyDeviceToHost);
                    bool diff = std::memcmp(tR.data(), rR.data(), (size_t) W * wD * 4) != 0 ||
                                std::memcmp(tlo.data(), rlo.data(), (size_t) W * wLR * 4) != 0 ||
                                std::memcmp(trs.data(), rrs.data(), (size_t) W * HC * 4) != 0 ||
                                (cfg.inject && std::memcmp(tio.data(), rio.data(), (size_t) W * HC * 4) != 0) ||
                                std::memcmp(tmix.data(), rmix.data(), (size_t) W * wn_embd * 4) != 0 ||
                                std::memcmp(txq.data(), rxq.data(), (size_t) W * (wn_embd / 32) * 36) != 0;
                    if (cfg.router) {
                        cudaMemcpy(tlg.data(), glg, (size_t) W * NE * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(tids.data(), gids, (size_t) W * KT * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(tw.data(), gw, (size_t) W * KT * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(tgsh.data(), ggsh, (size_t) W * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(txqs.data(), gxqs, (size_t) W * (wn_embd / 32) * 36, cudaMemcpyDeviceToHost);
                        diff = diff || std::memcmp(tlg.data(), rlg.data(), (size_t) W * NE * 4) != 0 ||
                               std::memcmp(tids.data(), rids.data(), (size_t) W * KT * 4) != 0 ||
                               std::memcmp(tw.data(), rw.data(), (size_t) W * KT * 4) != 0 ||
                               std::memcmp(tgsh.data(), rgsh.data(), (size_t) W * 4) != 0 ||
                               std::memcmp(txqs.data(), rxqs.data(), (size_t) W * (wn_embd / 32) * 36) != 0;
                    }
                    if (diff) {
                        std::printf("wide hc8 %s apply=%d inject=%d router=%d T=%d DIFFERS (R=%d lo=%d rs=%d io=%d mix=%d xq=%d)\n",
                                    sh.tag, cfg.apply, cfg.inject, cfg.router, W,
                                    std::memcmp(tR.data(), rR.data(), (size_t) W * wD * 4) != 0,
                                    std::memcmp(tlo.data(), rlo.data(), (size_t) W * wLR * 4) != 0,
                                    std::memcmp(trs.data(), rrs.data(), (size_t) W * HC * 4) != 0,
                                    cfg.inject && std::memcmp(tio.data(), rio.data(), (size_t) W * HC * 4) != 0,
                                    std::memcmp(tmix.data(), rmix.data(), (size_t) W * wn_embd * 4) != 0,
                                    std::memcmp(txq.data(), rxq.data(), (size_t) W * (wn_embd / 32) * 36) != 0);
                        ++cbad;
                    }
                }
                wbad += cbad;
            }
            if (bench_wide) {
                for (int W : {16, 32, 64, 128, 224}) {
                    K::HcFusedArgs a;
                    a.T = W; a.n_embd = wn_embd; a.R = gR; a.R_out = gR; a.apply = true; a.bo_prev = gbo; a.inj_prev = ginj;
                    a.w_norm = gwn; a.w_down = gd; a.w_up = gu; a.w_inject = gi;
                    a.lo = glo; a.rs = grs; a.inject_out = gio; a.mixed = gmix; a.xn = gxn; a.xq = gxq;
                    const int reps = 30;
                    double tot = 0;
                    for (int i = 0; i < reps; ++i) {
                        cudaMemsetAsync(devict, i & 0xff, evict_bytes, s);
                        cudaMemcpyAsync(gR, hR.data(), (size_t) W * wD * 4, cudaMemcpyHostToDevice, s);
                        cudaEventRecord(e0, s);
                        { K::PdlScope ps(true); K::hc_fused_read(a, s); }
                        cudaEventRecord(e1, s);
                        cudaEventSynchronize(e1);
                        float ms = 0;
                        cudaEventElapsedTime(&ms, e0, e1);
                        tot += ms;
                    }
                    std::printf("wide hc8 bench %-5s T=%3d cold: %6.1f us\n", sh.tag, W, 1e3 * tot / reps);
                }
            }
            for (void* p : {(void*) gd, (void*) gu, (void*) gi, (void*) gr, (void*) ggi, (void*) gR, (void*) gbo,
                            (void*) ginj, (void*) gwn, (void*) gxn, (void*) glo, (void*) grs, (void*) gio, (void*) gmix,
                            (void*) glg, (void*) gw, (void*) gids, (void*) ggsh, gxq, gxqs})
                cudaFree(p);
        }
        std::printf("hc_fused_parity: wide hc8 (a3b + flash, T=2..256 vs T=1): %d differing cases (must be 0)\n", wbad);
        failures += wbad ? 1 : 0;
    }
    return true;
}
