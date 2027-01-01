// tests/prefill/peer_share_parity_mx8.inc - MXFP8 zero-copy PeerShare parity and timing check (included by
// tests/prefill/peer_share_parity.cu).

int run_mx8_peer_test(bool expect_p2p_off) {
    if (!basalt::prefill::mxfp8_peer::supported(1, 2048, 512)) {
        std::printf("mx8 peer tile: not supported on device 1, skipped\n");
        return -1;
    }
    int fail = 0;
    std::mt19937 mrng(46);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    constexpr int MN = 2048, MFF = 512, ME = 48, MT = 4096, MK = 2;
    const auto Lnat = basalt::kernels::native_expert_layout(GGML_TYPE_MXFP8, GGML_TYPE_MXFP8, MN, MFF);
    auto e4m3_val = [](unsigned c) -> double {
        const double s = (c & 0x80) ? -1.0 : 1.0;
        const unsigned e = (c >> 3) & 15, m = c & 7;
        return s * (e == 0 ? m / 8.0 * std::ldexp(1.0, -6) : (1.0 + m / 8.0) * std::ldexp(1.0, (int) e - 7));
    };
    auto mx8_at = [&](const uint8_t* mat, int cols, int r, int c) -> double {
        const uint8_t* blk = mat + ((size_t) r * (cols / 128) + c / 128) * 132;
        return e4m3_val(blk[4 + c % 128]) * std::ldexp(1.0, (int) blk[(c % 128) / 32] - 127);
    };
    std::vector<std::vector<uint8_t>> mblobs(ME, std::vector<uint8_t>(Lnat.bytes));
    for (int e = 0; e < ME; ++e) {
        for (size_t b = 0; b < Lnat.bytes / 132; ++b) {
            uint8_t* blk = &mblobs[(size_t) e][b * 132];
            for (int s = 0; s < 4; ++s) blk[s] = (uint8_t) (116 + mrng() % 4);
            for (int i = 4; i < 132; ++i) blk[i] = (uint8_t) ((mrng() % 0x7F) | (mrng() & 0x80));
        }
    }
    std::vector<float> mx((size_t) MT * MN), mw((size_t) MT * MK);
    for (float& v : mx) {
        float f = nd(mrng);
        uint32_t u;
        std::memcpy(&u, &f, 4);
        u &= 0xffff0000u;
        std::memcpy(&v, &u, 4);
    }
    for (float& v : mw) v = 0.25f + 0.5f * ((float) (mrng() & 255) / 255.0f);
    std::vector<std::vector<int32_t>> mtok(ME), mpair(ME);
    for (int t = 0; t < MT; ++t) {
        const int e0 = (int) (mrng() % ME);
        const int e1 = (e0 + 1 + (int) (mrng() % (ME - 1))) % ME;
        mtok[(size_t) e0].push_back(t); mpair[(size_t) e0].push_back(t * MK + 0);
        mtok[(size_t) e1].push_back(t); mpair[(size_t) e1].push_back(t * MK + 1);
    }
    std::vector<uint8_t*> dblobs(ME, nullptr);
    {
        const basalt::core::OnDevice op(1);
        for (int e = 0; e < ME; ++e) {
            ck(cudaMalloc(&dblobs[(size_t) e], Lnat.bytes), "mx8 blob");
            ck(cudaMemcpy(dblobs[(size_t) e], mblobs[(size_t) e].data(), Lnat.bytes, cudaMemcpyHostToDevice), "mx8 blob h2d");
        }
    }
    ck(cudaSetDevice(0), "mx8 dev0");
    float *dmx = nullptr, *dmw = nullptr, *dmdst = nullptr, *dmacc = nullptr;
    ck(cudaMalloc(&dmx, mx.size() * 4), "dmx");
    ck(cudaMalloc(&dmw, mw.size() * 4), "dmw");
    ck(cudaMalloc(&dmdst, (size_t) MT * MK * MN * 4), "dmdst");
    ck(cudaMalloc(&dmacc, (size_t) MT * MN * 4), "dmacc");
    ck(cudaMemcpy(dmx, mx.data(), mx.size() * 4, cudaMemcpyHostToDevice), "dmx h2d");
    ck(cudaMemcpy(dmw, mw.data(), mw.size() * 4, cudaMemcpyHostToDevice), "dmw h2d");
    basalt::prefill::PeerShare::Dims md;
    md.n_embd = MN; md.n_ff = MFF;
    md.max_tokens = MT; md.max_rows = (int64_t) MT * MK;
    md.n_expert = ME; md.launch_experts = 16; md.launch_rows = 2048;
    md.bufs = 2; md.stage_bufs = 2; md.group_bytes = 256;
    md.reduce_tokens = MT;
    md.custom_products = true;
    md.act_row_bytes = basalt::prefill::mxfp8_peer::row_bytes(MN);
    md.act_bytes = (size_t) MT * md.act_row_bytes;
    basalt::prefill::PeerShare msh;
    std::string merr;
    if (!msh.open(0, 1, md, merr)) throw std::runtime_error("mx8 PeerShare open: " + merr);
    if (expect_p2p_off && msh.p2p_active()) ++fail;
    basalt::prefill::PeerShare::Layer mL;
    mL.zero_copy = true;
    mL.up_at = Lnat.up_off; mL.down_off = Lnat.down_off;
    mL.prep_act = [](const float* x_in, int rows, void* dst_xh, void* s_in) {
        basalt::prefill::mxfp8_peer::pack_xh_bf16(x_in, rows, MN, (uint16_t*) dst_xh, s_in);
    };
    mL.custom_products = [Lnat](const basalt::prefill::PeerShare::Launch& lv, void* s_in) -> bool {
        return basalt::prefill::mxfp8_peer::products(
            Lnat, lv.n, (const unsigned long long*) lv.w_ptrs, lv.bounds, lv.ident + lv.n, lv.ident, lv.tok,
            (int) lv.rows, (int) lv.max_rows, (const uint16_t*) lv.act, (uint16_t*) lv.scratch, lv.out, s_in);
    };
    std::vector<basalt::prefill::PeerShare::Expert> mex;
    for (int e = 0; e < ME; ++e) {
        basalt::prefill::PeerShare::Expert exi;
        exi.blob = dblobs[(size_t) e];
        exi.on_peer = true;
        exi.tok = mtok[(size_t) e].data();
        exi.pair = mpair[(size_t) e].data();
        exi.n = (int) mtok[(size_t) e].size();
        exi.group = (e % 16 == 0);
        mex.push_back(exi);
    }
    cudaStream_t mst = nullptr;
    ck(cudaStreamCreate(&mst), "mst");
    // Hook mismatch and unsupported-geometry guards must fail cleanly without launching.
    {
        basalt::prefill::PeerShare::Layer badL = mL;
        badL.custom_products = nullptr;
        std::string berr;
        if (msh.run(badL, dmx, MT, mex, dmdst, mst, berr, nullptr)) ++fail;
        badL = mL;
        badL.prep_act = nullptr;
        if (msh.run(badL, dmx, MT, mex, dmdst, mst, berr, nullptr)) ++fail;
        const auto Lbad = basalt::kernels::native_expert_layout(GGML_TYPE_MXFP8, GGML_TYPE_MXFP8, 1024, 256);
        if (basalt::prefill::mxfp8_peer::products(Lbad, 1, nullptr, nullptr, nullptr, nullptr, nullptr, 1, 1,
                                                  nullptr, nullptr, nullptr, mst))
            ++fail;
        badL = mL;
        badL.custom_products = [](const basalt::prefill::PeerShare::Launch&, void*) -> bool { return false; };
        if (msh.run(badL, dmx, MT, mex, dmdst, mst, berr, nullptr) && msh.join(mst, berr)) ++fail;
    }
    if (!msh.run(mL, dmx, MT, mex, dmdst, mst, merr, nullptr) || !msh.join(mst, merr))
        throw std::runtime_error("mx8 PeerShare raw: " + merr);
    basalt::prefill::PeerShare::Reduce mred{dmw, (int64_t) MT * MK, dmacc, false};
    if (!msh.run(mL, dmx, MT, mex, dmdst, mst, merr, &mred) || !msh.join(mst, merr) || !mred.active)
        throw std::runtime_error("mx8 PeerShare red: " + merr);
    ck(cudaStreamSynchronize(mst), "mx8 sync");
    std::vector<float> hraw((size_t) MT * MK * MN), hacc((size_t) MT * MN);
    ck(cudaMemcpy(hraw.data(), dmdst, hraw.size() * 4, cudaMemcpyDeviceToHost), "hraw");
    ck(cudaMemcpy(hacc.data(), dmacc, hacc.size() * 4, cudaMemcpyDeviceToHost), "hacc");

    // Compare against: (a) decode moe_tile.cu MXFP8 tile (same-card bitwise + cross-card error),
    // (b) main-card mxfp8::run (FP8 act), (c) CPU FP64.
    long same_arch_bitwise = 0, decode_bitwise = 0, decode_total = 0;
    double dec_max_abs = 0.0, dec_max_rel = 0.0;
    double main_max_abs = 0.0, main_max_rel = 0.0;
    double fp64_max_abs = 0.0, fp64_max_rel = 0.0;
    if (!expect_p2p_off) {
        // Upload all ME blobs contiguously on device 0 for moe_tile.cu and mxfp8::run reference passes.
        uint8_t* d0_blobs = nullptr;
        ck(cudaMalloc(&d0_blobs, (size_t) ME * Lnat.bytes), "d0_blobs");
        std::vector<unsigned long long> h0_ptrs(ME);
        for (int e = 0; e < ME; ++e) {
            uint8_t* dst_e = d0_blobs + (size_t) e * Lnat.bytes;
            ck(cudaMemcpy(dst_e, mblobs[(size_t) e].data(), Lnat.bytes, cudaMemcpyHostToDevice), "d0_blob");
            h0_ptrs[(size_t) e] = (unsigned long long) dst_e;
        }
        std::vector<int32_t> h0_bounds{0}, h0_tok, h0_ident;
        for (int e = 0; e < ME; ++e) {
            for (int32_t t : mtok[(size_t) e]) {
                h0_ident.push_back((int32_t) h0_tok.size());
                h0_tok.push_back(t);
            }
            h0_bounds.push_back((int32_t) h0_tok.size());
        }
        const int R0 = (int) h0_tok.size();
        unsigned long long* d0_ptr = nullptr;
        int32_t *d0_start = nullptr, *d0_ng = nullptr, *d0_dst = nullptr, *d0_tok = nullptr, *d0_blk = nullptr;
        uint16_t *d0_xh = nullptr, *d0_h = nullptr;
        float *d0_y_dec = nullptr, *d0_y_same = nullptr, *d0_y_pf = nullptr;
        void *d0_act = nullptr, *d0_sw = nullptr;
        ck(cudaMalloc(&d0_ptr, (size_t) ME * sizeof(unsigned long long)), "d0_ptr");
        ck(cudaMalloc(&d0_start, (size_t) (ME + 1) * 4), "d0_start");
        ck(cudaMalloc(&d0_ng, 4), "d0_ng");
        ck(cudaMalloc(&d0_dst, (size_t) R0 * 4), "d0_dst");
        ck(cudaMalloc(&d0_tok, (size_t) R0 * 4), "d0_tok");
        ck(cudaMalloc(&d0_blk, (size_t) (ME + 1) * 4), "d0_blk");
        ck(cudaMalloc(&d0_xh, (size_t) MT * MN * sizeof(uint16_t)), "d0_xh");
        ck(cudaMalloc(&d0_h, (size_t) R0 * MFF * sizeof(uint16_t)), "d0_h");
        ck(cudaMalloc(&d0_y_dec, (size_t) R0 * MN * 4), "d0_y_dec");
        ck(cudaMalloc(&d0_y_same, (size_t) R0 * MN * 4), "d0_y_same");
        ck(cudaMalloc(&d0_y_pf, (size_t) R0 * MN * 4), "d0_y_pf");
        ck(cudaMalloc(&d0_act, basalt::prefill::mxfp8::act_bytes(MT, MN)), "d0_act");
        ck(cudaMalloc(&d0_sw, basalt::prefill::mxfp8::act_bytes(R0, MFF)), "d0_sw");
        ck(cudaMemcpy(d0_ptr, h0_ptrs.data(), (size_t) ME * sizeof(unsigned long long), cudaMemcpyHostToDevice), "p");
        ck(cudaMemcpy(d0_start, h0_bounds.data(), (size_t) (ME + 1) * 4, cudaMemcpyHostToDevice), "st");
        const int ng_val = ME;
        ck(cudaMemcpy(d0_ng, &ng_val, 4, cudaMemcpyHostToDevice), "ng");
        ck(cudaMemcpy(d0_dst, h0_ident.data(), (size_t) R0 * 4, cudaMemcpyHostToDevice), "dst");
        ck(cudaMemcpy(d0_tok, h0_tok.data(), (size_t) R0 * 4, cudaMemcpyHostToDevice), "tok");

        // (a) Decode MXFP8 tile on device 0 (batched <= 2048 pairs per call) + mxfp8_peer::products on device 0.
        basalt::kernels::moe::Experts dec_ex{d0_blobs, Lnat.bytes, ME, MN, MFF, GGML_TYPE_MXFP8};
        for (int e0 = 0; e0 < ME;) {
            int e1 = e0, bpairs = 0, bmax = 0;
            while (e1 < ME && bpairs + (int) mtok[(size_t) e1].size() <= 2048) {
                const int cnt = (int) mtok[(size_t) e1].size();
                bpairs += cnt;
                bmax = std::max(bmax, cnt);
                ++e1;
            }
            const int bng = e1 - e0;
            const int row_base = h0_bounds[(size_t) e0];
            std::vector<int32_t> bbnd((size_t) (bng + 1));
            for (int j = 0; j <= bng; ++j) bbnd[(size_t) j] = h0_bounds[(size_t) (e0 + j)] - row_base;
            ck(cudaMemcpy(d0_start, bbnd.data(), (size_t) (bng + 1) * 4, cudaMemcpyHostToDevice), "bst");
            ck(cudaMemcpy(d0_ng, &bng, 4, cudaMemcpyHostToDevice), "bng");
            basalt::kernels::moe::TilePlan tp{d0_ptr + e0, d0_start, d0_ng, d0_dst, d0_tok + row_base, bpairs, false, bmax};
            basalt::kernels::moe::gate_up_tile(dec_ex, tp, dmx, MT, d0_xh, d0_h, mst);
            basalt::kernels::moe::down_tile(dec_ex, tp, d0_h, d0_y_dec + (size_t) row_base * MN, mst);
            basalt::prefill::mxfp8_peer::pack_xh_bf16(dmx, MT, MN, d0_xh, mst);
            basalt::prefill::mxfp8_peer::products(
                Lnat, bng, d0_ptr + e0, d0_start, d0_ng, d0_dst, d0_tok + row_base, bpairs, bmax, d0_xh, d0_h,
                d0_y_same + (size_t) row_base * MN, mst);
            ck(cudaStreamSynchronize(mst), "dec batch sync");
            e0 = e1;
        }
        ck(cudaMemcpy(d0_start, h0_bounds.data(), (size_t) (ME + 1) * 4, cudaMemcpyHostToDevice), "st restore");
        ck(cudaMemcpy(d0_ng, &ng_val, 4, cudaMemcpyHostToDevice), "ng restore");

        // (b) Main-card FP8-activation MXFP8 prefill kernel (what peer experts would otherwise run on main GPU).
        basalt::prefill::mxfp8::quantize_tokens(dmx, MT, MN, MN, d0_act, mst);
        basalt::prefill::mxfp8::plan_blocks(d0_start, ME, d0_blk, mst);
        basalt::prefill::mxfp8::Product gu{};
        gu.blobs = d0_ptr; gu.w_rows = 2 * MFF; gu.w_cols = MN; gu.n = ME;
        gu.act = d0_act; gu.act_rows = MT; gu.bounds = d0_start; gu.blk_off = d0_blk;
        gu.blocks = basalt::prefill::mxfp8::max_blocks(R0, ME); gu.ids = d0_tok;
        gu.swiglu = true; gu.swiglu_act = d0_sw; gu.swiglu_rows = R0;
        basalt::prefill::mxfp8::run(gu, mst);
        basalt::prefill::mxfp8::Product dn{};
        dn.blobs = d0_ptr; dn.w_off = Lnat.down_off; dn.w_rows = MN; dn.w_cols = MFF; dn.n = ME;
        dn.act = d0_sw; dn.act_rows = R0; dn.bounds = d0_start; dn.blk_off = d0_blk;
        dn.blocks = basalt::prefill::mxfp8::max_blocks(R0, ME); dn.dst = d0_y_pf; dn.ld_dst = MN;
        basalt::prefill::mxfp8::run(dn, mst);
        ck(cudaStreamSynchronize(mst), "ref sync");

        std::vector<float> hdec((size_t) R0 * MN), hsame((size_t) R0 * MN), hpf((size_t) R0 * MN);
        ck(cudaMemcpy(hdec.data(), d0_y_dec, hdec.size() * 4, cudaMemcpyDeviceToHost), "hdec");
        ck(cudaMemcpy(hsame.data(), d0_y_same, hsame.size() * 4, cudaMemcpyDeviceToHost), "hsame");
        ck(cudaMemcpy(hpf.data(), d0_y_pf, hpf.size() * 4, cudaMemcpyDeviceToHost), "hpf");
        decode_total = R0;
        for (int r = 0; r < R0; ++r) {
            if (std::memcmp(hsame.data() + (size_t) r * MN, hdec.data() + (size_t) r * MN, (size_t) MN * 4) == 0)
                ++same_arch_bitwise;
            if (std::memcmp(hraw.data() + (size_t) r * MN, hdec.data() + (size_t) r * MN, (size_t) MN * 4) == 0)
                ++decode_bitwise;
            double dec_nrm = 0.0, dec_dabs = 0.0;
            double nrm = 0.0, dabs = 0.0;
            for (int c = 0; c < MN; ++c) {
                const double dv = hdec[(size_t) r * MN + c];
                dec_nrm = std::max(dec_nrm, std::fabs(dv));
                dec_dabs = std::max(dec_dabs, std::fabs((double) hraw[(size_t) r * MN + c] - dv));
                const double ref = hpf[(size_t) r * MN + c];
                nrm = std::max(nrm, std::fabs(ref));
                dabs = std::max(dabs, std::fabs((double) hraw[(size_t) r * MN + c] - ref));
            }
            dec_max_abs = std::max(dec_max_abs, dec_dabs);
            dec_max_rel = std::max(dec_max_rel, dec_dabs / std::max(dec_nrm, 1e-30));
            main_max_abs = std::max(main_max_abs, dabs);
            main_max_rel = std::max(main_max_rel, dabs / std::max(nrm, 1e-30));
        }
        if (same_arch_bitwise != decode_total || dec_max_rel > 5e-3 || main_max_rel > 0.15) ++fail;
        cudaFree(d0_sw); cudaFree(d0_act); cudaFree(d0_y_pf); cudaFree(d0_y_same); cudaFree(d0_y_dec);
        cudaFree(d0_h); cudaFree(d0_xh); cudaFree(d0_blk); cudaFree(d0_tok);
        cudaFree(d0_dst); cudaFree(d0_ng); cudaFree(d0_start); cudaFree(d0_ptr); cudaFree(d0_blobs);
    }

    size_t row_off = 0;
    std::vector<double> ref_acc((size_t) MT * MN, 0.0);
    for (int e = 0; e < ME; ++e) {
        for (size_t j = 0; j < mtok[(size_t) e].size(); ++j, ++row_off) {
            const int t = mtok[(size_t) e][j], p = mpair[(size_t) e][j];
            const float wv = mw[(size_t) p];
            for (int c = 0; c < MN; ++c)
                ref_acc[(size_t) t * MN + c] += (double) wv * (double) hraw[row_off * MN + c];
            if (e % 4 == 0 && j < 2) {
                const uint8_t* b = mblobs[(size_t) e].data();
                const float* xr = mx.data() + (size_t) t * MN;
                std::vector<float> hh(MFF);
                for (int k = 0; k < MFF; ++k) {
                    double gv = 0, uv = 0;
                    for (int c = 0; c < MN; ++c) {
                        gv += mx8_at(b, MN, k, c) * xr[c];
                        uv += mx8_at(b + Lnat.up_off, MN, k, c) * xr[c];
                    }
                    const float hv = (float) (gv / (1.0 + std::exp(-gv)) * uv);
                    uint32_t u;
                    std::memcpy(&u, &hv, 4);
                    const uint32_t r = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
                    std::memcpy(&hh[(size_t) k], &r, 4);
                }
                double nrm = 0, dm = 0;
                for (int r = 0; r < MN; ++r) {
                    double s = 0;
                    for (int k = 0; k < MFF; ++k) s += mx8_at(b + Lnat.down_off, MFF, r, k) * hh[(size_t) k];
                    nrm = std::max(nrm, std::fabs(s));
                    dm = std::max(dm, std::fabs(s - (double) hraw[row_off * MN + r]));
                }
                fp64_max_abs = std::max(fp64_max_abs, dm);
                fp64_max_rel = std::max(fp64_max_rel, dm / std::max(nrm, 1e-30));
            }
        }
    }
    double red_worst = 0.0, red_nrm = 0.0;
    for (size_t i = 0; i < hacc.size(); ++i) {
        red_nrm = std::max(red_nrm, std::fabs(ref_acc[i]));
        red_worst = std::max(red_worst, std::fabs(ref_acc[i] - (double) hacc[i]));
    }
    const double red_rel = red_worst / std::max(red_nrm, 1e-30);

    // Tier invariance (MxNarrow=12, MxSmall=64, MxMid=256, MxWide=768), token-position invariance, split-launch,
    // empty experts (e.n == 0 with pairs < n_groups), and reduce_primary=true + custom_products=true.
    bool inv_ok = true;
    {
        // Reference: token 0 alone on expert 0 (MxNarrow, 1 row).
        std::vector<int32_t> t1{0}, p1{0};
        std::vector<basalt::prefill::PeerShare::Expert> ex1(1);
        ex1[0] = {dblobs[0], true, t1.data(), p1.data(), 1, true};
        if (!msh.run(mL, dmx, 1, ex1, dmdst, mst, merr, nullptr) || !msh.join(mst, merr))
            throw std::runtime_error("mx8 inv solo: " + merr);
        ck(cudaStreamSynchronize(mst), "inv solo");
        std::vector<float> ref_row(MN);
        ck(cudaMemcpy(ref_row.data(), dmdst, (size_t) MN * 4, cudaMemcpyDeviceToHost), "ref_row");

        // Check across all 4 tile shapes (pairs = 12, 64, 256, 768) and with token 0 placed at position 5.
        for (int n_rows : {12, 64, 256, 768}) {
            std::vector<int32_t> tv(n_rows), pv(n_rows);
            for (int i = 0; i < n_rows; ++i) { tv[(size_t) i] = (i == 5) ? 0 : (1 + (i % (MT - 1))); pv[(size_t) i] = i; }
            std::vector<basalt::prefill::PeerShare::Expert> exv(1);
            exv[0] = {dblobs[0], true, tv.data(), pv.data(), n_rows, true};
            if (!msh.run(mL, dmx, MT, exv, dmdst, mst, merr, nullptr) || !msh.join(mst, merr))
                throw std::runtime_error("mx8 inv tier: " + merr);
            ck(cudaStreamSynchronize(mst), "inv tier");
            std::vector<float> got(MN);
            ck(cudaMemcpy(got.data(), dmdst + (size_t) 5 * MN, (size_t) MN * 4, cudaMemcpyDeviceToHost), "inv got");
            if (std::memcmp(got.data(), ref_row.data(), (size_t) MN * 4) != 0) inv_ok = false;
        }
        // Empty experts: counts [0, 0, 0, 2] -> n_groups=4, pairs=2 < n_groups (one_tile must not drop group 3).
        {
            std::vector<int32_t> te{0, 1}, pe{0, 1};
            std::vector<basalt::prefill::PeerShare::Expert> exe(4);
            for (int g = 0; g < 3; ++g) exe[(size_t) g] = {dblobs[(size_t) (g + 1)], true, nullptr, nullptr, 0, g == 0};
            exe[3] = {dblobs[0], true, te.data(), pe.data(), 2, false};
            cudaMemsetAsync(dmdst, 0, (size_t) 2 * MN * 4, mst);
            if (!msh.run(mL, dmx, 2, exe, dmdst, mst, merr, nullptr) || !msh.join(mst, merr))
                throw std::runtime_error("mx8 empty expert: " + merr);
            ck(cudaStreamSynchronize(mst), "mx8 empty sync");
            std::vector<float> got(MN);
            ck(cudaMemcpy(got.data(), dmdst, (size_t) MN * 4, cudaMemcpyDeviceToHost), "empty got");
            if (std::memcmp(got.data(), ref_row.data(), (size_t) MN * 4) != 0) inv_ok = false;
        }
        // Split across launches (launch_rows=256 with 600-row expert) + reduce_primary=true + custom_products=true,
        // exercising both raw (!use_reduce) and dynamic reduced (&mred -> ensure_reduce + ensure_extra_stage) paths.
        {
            basalt::prefill::PeerShare::Dims ds = md;
            ds.launch_rows = 256;
            ds.reduce_tokens = 0;
            ds.reduce_primary = true;
            basalt::prefill::PeerShare ssh;
            if (!ssh.open(0, 1, ds, merr)) throw std::runtime_error("mx8 split open: " + merr);
            std::vector<int32_t> ts(600), ps(600);
            for (int i = 0; i < 600; ++i) { ts[(size_t) i] = (i == 300) ? 0 : (1 + (i % (MT - 1))); ps[(size_t) i] = i; }
            std::vector<basalt::prefill::PeerShare::Expert> exs(1);
            exs[0] = {dblobs[0], true, ts.data(), ps.data(), 600, true};
            if (!ssh.run(mL, dmx, MT, exs, dmdst, mst, merr, nullptr) || !ssh.join(mst, merr))
                throw std::runtime_error("mx8 split run: " + merr);
            ck(cudaStreamSynchronize(mst), "mx8 split sync");
            std::vector<float> got(MN);
            ck(cudaMemcpy(got.data(), dmdst + (size_t) 300 * MN, (size_t) MN * 4, cudaMemcpyDeviceToHost), "split got");
            if (std::memcmp(got.data(), ref_row.data(), (size_t) MN * 4) != 0) inv_ok = false;

            // Dynamic reduction path on reduce_primary=true + custom_products=true.
            float* dmacc_rp = nullptr;
            ck(cudaMalloc(&dmacc_rp, (size_t) MT * MN * 4), "dmacc_rp");
            basalt::prefill::PeerShare::Reduce rred{dmw, (int64_t) MT * MK, dmacc_rp, false};
            if (!ssh.run(mL, dmx, MT, mex, dmdst, mst, merr, &rred) || !ssh.join(mst, merr) || !rred.active)
                throw std::runtime_error("mx8 split red: " + merr);
            ck(cudaStreamSynchronize(mst), "mx8 split red sync");
            std::vector<float> hacc_rp((size_t) MT * MN);
            ck(cudaMemcpy(hacc_rp.data(), dmacc_rp, hacc_rp.size() * 4, cudaMemcpyDeviceToHost), "hacc_rp");
            if (std::memcmp(hacc_rp.data(), hacc.data(), hacc.size() * 4) != 0) inv_ok = false;
            cudaFree(dmacc_rp);
        }
        // Ungranted VMM destination + w_main test (mirrors ExpertCache lent slots with owner-only VMM access).
        if (basalt::core::vmm::supported()) {
            const uint64_t gran = basalt::core::vmm::granularity();
            auto round_up = [gran](uint64_t b) { return ((b + gran - 1) / gran) * gran; };
            const uint64_t dst_b = round_up((uint64_t) MT * MK * MN * 4);
            const uint64_t acc_b = round_up((uint64_t) MT * MN * 4);
            const uint64_t w_b = round_up((uint64_t) MT * MK * 4);
            uint8_t* va_dst = basalt::core::vmm::reserve(dst_b);
            uint8_t* va_acc = basalt::core::vmm::reserve(acc_b);
            uint8_t* va_w = basalt::core::vmm::reserve(w_b);
            const unsigned long long h_dst = va_dst ? basalt::core::vmm::map(va_dst, dst_b) : 0;
            const unsigned long long h_acc = va_acc ? basalt::core::vmm::map(va_acc, acc_b) : 0;
            const unsigned long long h_w = va_w ? basalt::core::vmm::map(va_w, w_b) : 0;
            if (!h_dst || !h_acc || !h_w) throw std::runtime_error("mx8 vmm test alloc failed");
            ck(cudaMemcpy(va_w, mw.data(), mw.size() * 4, cudaMemcpyHostToDevice), "vmm w h2d");
            if (!msh.run(mL, dmx, MT, mex, reinterpret_cast<float*>(va_dst), mst, merr, nullptr) || !msh.join(mst, merr))
                throw std::runtime_error("mx8 vmm raw: " + merr);
            basalt::prefill::PeerShare::Reduce vred{reinterpret_cast<const float*>(va_w), (int64_t) MT * MK,
                                                    reinterpret_cast<float*>(va_acc), false};
            if (!msh.run(mL, dmx, MT, mex, reinterpret_cast<float*>(va_dst), mst, merr, &vred) ||
                !msh.join(mst, merr) || !vred.active)
                throw std::runtime_error("mx8 vmm red: " + merr);
            ck(cudaStreamSynchronize(mst), "mx8 vmm sync");
            std::vector<float> hvraw(hraw.size()), hvacc(hacc.size());
            ck(cudaMemcpy(hvraw.data(), va_dst, hvraw.size() * 4, cudaMemcpyDeviceToHost), "hvraw");
            ck(cudaMemcpy(hvacc.data(), va_acc, hvacc.size() * 4, cudaMemcpyDeviceToHost), "hvacc");
            if (std::memcmp(hvraw.data(), hraw.data(), hraw.size() * 4) != 0 ||
                std::memcmp(hvacc.data(), hacc.data(), hacc.size() * 4) != 0)
                inv_ok = false;
            const auto tv0 = std::chrono::steady_clock::now();
            for (int it = 0; it < 5; ++it) {
                if (!msh.run(mL, dmx, MT, mex, reinterpret_cast<float*>(va_dst), mst, merr, &vred) || !msh.join(mst, merr))
                    throw std::runtime_error("mx8 vmm bench: " + merr);
            }
            ck(cudaStreamSynchronize(mst), "mx8 vmm bench sync");
            const double vmm_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tv0).count() / 5.0;
            std::printf("mx8 peer tile [%s] VMM dst+w (owner-only): bitwise_ok=%d red %.0f us\n",
                        expect_p2p_off ? "fallback" : "main", (int) inv_ok, vmm_us);
            basalt::core::vmm::unmap(va_w, w_b, h_w); basalt::core::vmm::release_range(va_w, w_b);
            basalt::core::vmm::unmap(va_acc, acc_b, h_acc); basalt::core::vmm::release_range(va_acc, acc_b);
            basalt::core::vmm::unmap(va_dst, dst_b, h_dst); basalt::core::vmm::release_range(va_dst, dst_b);
        }
    }
    if (!inv_ok) ++fail;

    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 5; ++it) {
        if (!msh.run(mL, dmx, MT, mex, dmdst, mst, merr, &mred) || !msh.join(mst, merr))
            throw std::runtime_error("mx8 bench red: " + merr);
    }
    ck(cudaStreamSynchronize(mst), "mx8 bench red sync");
    const double red_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 5.0;
    const auto t1 = std::chrono::steady_clock::now();
    for (int it = 0; it < 5; ++it) {
        if (!msh.run(mL, dmx, MT, mex, dmdst, mst, merr, nullptr) || !msh.join(mst, merr))
            throw std::runtime_error("mx8 bench raw: " + merr);
    }
    ck(cudaStreamSynchronize(mst), "mx8 bench raw sync");
    const double raw_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / 5.0;
    const double mx8_flops = 2.0 * (double) (MT * MK) * 3.0 * MN * MFF;
    const double mx8_bytes = (double) ME * (double) Lnat.bytes + (double) MT * md.act_row_bytes + (double) MT * MN * 4.0;
    std::printf("mx8 peer tile [%s] (T=%d, E=%d, rows=%d, p2p=%d): same_arch %ld/%ld bitwise, "
                "cross_arch_decode %ld/%ld bitwise (abs=%.3e rel=%.3e), "
                "vs main_mxfp8 abs=%.3e rel=%.3e, vs FP64 abs=%.3e rel=%.3e, red_rel=%.3e, inv=%d | "
                "red %.0f us (%.1f TF/s, %.1f GB/s), raw %.0f us (%.1f TF/s)\n",
                expect_p2p_off ? "fallback" : "main", MT, ME, MT * MK, (int) msh.p2p_active(),
                same_arch_bitwise, decode_total, decode_bitwise, decode_total, dec_max_abs, dec_max_rel,
                main_max_abs, main_max_rel, fp64_max_abs, fp64_max_rel, red_rel, (int) inv_ok, red_us,
                mx8_flops / (red_us * 1e-6) / 1e12, mx8_bytes / (red_us * 1e-6) / 1e9,
                raw_us, mx8_flops / (raw_us * 1e-6) / 1e12);
    if (fp64_max_rel > 5e-3 || red_rel > 1e-5) ++fail;
    cudaStreamDestroy(mst);
    cudaFree(dmx); cudaFree(dmw); cudaFree(dmdst); cudaFree(dmacc);
    const basalt::core::OnDevice op(1);
    for (uint8_t* p : dblobs) cudaFree(p);
    return fail;
}
