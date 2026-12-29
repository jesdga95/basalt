// Included inside anonymous namespace in src/models/mistral5/kernels/tp_ops_test.cpp.
// Tests TP=2 even/odd sharded indexer storage, scoring (decode, wide, segs_d, panels), candidate top-k,
// tp_idx_topk_merge (both P2P and Host links, odd/even lengths, adversarial ties, graph capture + replay).

void test_idx_sharded(Ranks& rk) {
    constexpr int kH = 4, kD = m5::kIdxDim, kK = 2048;
    constexpr int kMaxPos = 262144;
    constexpr int kMaxKeys = kMaxPos + 1;
    const std::string tag = bk::tp_link_name(rk.link);
    Rng rng{0xB2B2B2B212345678ull ^ (uint64_t) (rk.link == bk::TpLink::Host ? 99 : 0)};

    // Build synthetic 1-layer indexer weights and inputs for kMaxKeys positions on host, then run idx_prepare
    // unsharded (GPU 0) vs sharded (GPU 0 even, GPU 1 odd).
    constexpr int kLdKw = kD + kH;
    std::vector<float> h_kn(kD), h_kb(kD);
    for (int i = 0; i < kD; ++i) { h_kn[i] = rng.uni(0.5f, 1.5f); h_kb[i] = rng.uni(-0.2f, 0.2f); }
    // Deterministic compact raw key buffer in idx format (128 E4M3 codes + 1 FP32 scale = 132 B, stride 144 B).
    const size_t cs = m5::kIdxRowBytes;
    std::vector<uint8_t> h_idx_full((size_t) kMaxKeys * cs, 0);
    std::vector<uint8_t> h_idx_s0((size_t) m5::idx_local_len(kMaxKeys, 0) * cs, 0);
    std::vector<uint8_t> h_idx_s1((size_t) m5::idx_local_len(kMaxKeys, 1) * cs, 0);
    for (int p = 0; p < kMaxKeys; ++p) {
        uint8_t* dst = h_idx_full.data() + (size_t) p * cs;
        for (int c = 0; c < kD; ++c) dst[c] = (uint8_t) ((rng.next() & 0x77u) | ((rng.next() & 1u) << 7));
        const float sc = rng.uni(0.01f, 0.5f);
        std::memcpy(dst + kD, &sc, sizeof(float));
        uint8_t* sd = ((p & 1) ? h_idx_s1.data() : h_idx_s0.data()) + (size_t) (p >> 1) * cs;
        std::memcpy(sd, dst, cs);
    }

    // Also test idx_prepare directly for 128 mixed even/odd positions (unsharded vs sharded).
    {
        constexpr int R = 128;
        std::vector<float> h_q((size_t) R * kH * kD), h_kw((size_t) R * kLdKw);
        std::vector<int32_t> h_pos(R);
        for (float& v : h_q) v = rng.uni(-1.f, 1.f);
        for (float& v : h_kw) v = rng.uni(-1.f, 1.f);
        for (int r = 0; r < R; ++r) h_pos[r] = r * 3 + (r & 1);
        DBuf<float> d_q0(0, h_q.size()), d_kw0(0, h_kw.size()), d_kn0(0, kD), d_kb0(0, kD);
        DBuf<float> d_q1(1, h_q.size()), d_kw1(1, h_kw.size()), d_kn1(1, kD), d_kb1(1, kD);
        DBuf<int32_t> d_p0(0, R), d_p1(1, R);
        DBuf<uint8_t> d_full(0, 512 * cs), d_s0(0, 256 * cs), d_s1(1, 256 * cs);
        DBuf<float> qf_ref(0, (size_t) R * kH * kD), qw_ref(0, (size_t) R * kH);
        DBuf<float> qf0(0, (size_t) R * kH * kD), qw0(0, (size_t) R * kH);
        DBuf<float> qf1(1, (size_t) R * kH * kD), qw1(1, (size_t) R * kH);
        d_q0.up(h_q); d_kw0.up(h_kw); d_kn0.up(h_kn); d_kb0.up(h_kb); d_p0.up(h_pos);
        d_q1.up(h_q); d_kw1.up(h_kw); d_kn1.up(h_kn); d_kb1.up(h_kb); d_p1.up(h_pos);
        const m5::SdsaCache sc_ref{nullptr, d_full.p, m5::KvFmt::Fp8, 0, (int64_t) cs};
        const m5::SdsaCache sc0{nullptr, d_s0.p, m5::KvFmt::Fp8, 0, (int64_t) cs};
        const m5::SdsaCache sc1{nullptr, d_s1.p, m5::KvFmt::Fp8, 0, (int64_t) cs};
        CK(cudaSetDevice(0));
        m5::idx_prepare(d_q0.p, d_kw0.p, kLdKw, d_kn0.p, d_kb0.p, 1e-5f, d_p0.p, R, kH, 0.05f, sc_ref, qf_ref.p, qw_ref.p, rk.st[0]);
        m5::idx_prepare(d_q0.p, d_kw0.p, kLdKw, d_kn0.p, d_kb0.p, 1e-5f, d_p0.p, R, kH, 0.05f, sc0, qf0.p, qw0.p, rk.st[0], nullptr, 0);
        CK(cudaSetDevice(1));
        m5::idx_prepare(d_q1.p, d_kw1.p, kLdKw, d_kn1.p, d_kb1.p, 1e-5f, d_p1.p, R, kH, 0.05f, sc1, qf1.p, qw1.p, rk.st[1], nullptr, 1);
        rk.sync_all();
        const auto ref = d_full.down(512 * cs), s0 = d_s0.down(256 * cs), s1 = d_s1.down(256 * cs);
        bool prep_ok = same_bits(qf_ref.down(qf_ref.n), qf0.down(qf0.n)) && same_bits(qf_ref.down(qf_ref.n), qf1.down(qf1.n)) &&
                       same_bits(qw_ref.down(qw_ref.n), qw0.down(qw0.n)) && same_bits(qw_ref.down(qw_ref.n), qw1.down(qw1.n));
        for (int r = 0; r < R && prep_ok; ++r) {
            const int p = h_pos[r];
            const auto& shard = (p & 1) ? s1 : s0;
            prep_ok = std::memcmp(ref.data() + (size_t) p * cs, shard.data() + (size_t) (p >> 1) * cs, cs) == 0;
        }
        expect(prep_ok, "idx_prepare sharded (%s): bit-exact K/qf/qw across 128 mixed even/odd rows", tag.c_str());
    }

    // Upload full and sharded indexer caches for end-to-end score + top-k + merge parity.
    DBuf<uint8_t> d_idx_full(0, h_idx_full.size());
    DBuf<uint8_t> d_idx_s0(0, h_idx_s0.size());
    DBuf<uint8_t> d_idx_s1(1, h_idx_s1.size());
    d_idx_full.up(h_idx_full);
    d_idx_s0.up(h_idx_s0);
    d_idx_s1.up(h_idx_s1);
    const m5::SdsaCache sc_full{nullptr, d_idx_full.p, m5::KvFmt::Fp8, 0, (int64_t) cs};
    const m5::SdsaCache sc0{nullptr, d_idx_s0.p, m5::KvFmt::Fp8, 0, (int64_t) cs};
    const m5::SdsaCache sc1{nullptr, d_idx_s1.p, m5::KvFmt::Fp8, 0, (int64_t) cs};

    constexpr int kMaxRows = 128;
    std::vector<float> h_qf((size_t) kMaxRows * kH * kD), h_qw((size_t) kMaxRows * kH);
    for (float& v : h_qf) v = rng.uni(-2.f, 2.f);
    for (float& v : h_qw) v = rng.uni(-0.5f, 1.5f);
    DBuf<float> d_qf0(0, h_qf.size()), d_qw0(0, h_qw.size()), d_qf1(1, h_qf.size()), d_qw1(1, h_qw.size());
    d_qf0.up(h_qf); d_qw0.up(h_qw); d_qf1.up(h_qf); d_qw1.up(h_qw);

    const size_t cand_b = m5::idx_local_cand_bytes(kMaxRows, kK);
    const size_t scr_b = std::max<size_t>(m5::idx_topk_scratch_bytes(kMaxRows, kK, kMaxKeys), 256);
    DBuf<uint8_t> d_scr_ref(0, scr_b), d_scr0(0, cand_b + scr_b), d_scr1(1, cand_b + scr_b);
    DBuf<int32_t> d_pos0(0, kMaxRows), d_pos1(1, kMaxRows);
    DBuf<int32_t> d_sel_ref(0, (size_t) kMaxRows * kK), d_sel0(0, (size_t) kMaxRows * kK), d_sel1(1, (size_t) kMaxRows * kK);

    // Helper comparing sharded (decode/wide/panel) vs unsharded on a batch of positions.
    auto check_case = [&](const char* label, const std::vector<int32_t>& positions, bool use_panels) {
        const int rows = (int) positions.size();
        int64_t max_keys = 0;
        for (int32_t p : positions) max_keys = std::max<int64_t>(max_keys, (int64_t) p + 1);
        const int64_t local_ld = m5::idx_local_len(max_keys, 0);
        const int64_t sc_ref_floats = (int64_t) rows * max_keys;
        const int64_t sc_loc_floats = (int64_t) rows * local_ld;
        DBuf<float> d_sc_ref(0, (size_t) std::max<int64_t>(sc_ref_floats, 1));
        DBuf<float> d_sc0(0, (size_t) std::max<int64_t>(sc_loc_floats, 1));
        DBuf<float> d_sc1(1, (size_t) std::max<int64_t>(sc_loc_floats, 1));
        d_pos0.up(positions);
        d_pos1.up(positions);
        CK(cudaSetDevice(0));
        CK(cudaMemsetAsync(d_sel_ref.p, 0x77, (size_t) rows * kK * 4, rk.st[0]));
        CK(cudaMemsetAsync(d_sel0.p, 0x77, (size_t) rows * kK * 4, rk.st[0]));
        m5::idx_scores(d_qf0.p, d_qw0.p, d_pos0.p, rows, kH, kK, sc_full, max_keys, d_sc_ref.p, max_keys, rk.st[0]);
        m5::idx_topk(d_sc_ref.p, max_keys, d_pos0.p, rows, kK, max_keys, d_sel_ref.p, d_scr_ref.p, rk.st[0]);
        CK(cudaSetDevice(1));
        CK(cudaMemsetAsync(d_sel1.p, 0x77, (size_t) rows * kK * 4, rk.st[1]));

        std::thread t0([&] {
            CK(cudaSetDevice(0));
            if (use_panels && rows % 32 == 0 && max_keys > kK) {
                DBuf<uint32_t> kp(0, m5::idx_panel_key_bytes((int) m5::idx_local_len(max_keys, 0)) / 4 + 4);
                DBuf<float> qp(0, m5::idx_panel_query_bytes(rows) / 4 + 4);
                m5::idx_panels(sc0, (int) m5::idx_local_len(max_keys, 0), d_qf0.p, rows, kp.p, qp.p, rk.st[0]);
                m5::idx_panel_scores(qp.p, d_qw0.p, d_pos0.p, rows, kK, kp.p, (int) max_keys, d_sc0.p, local_ld, rk.st[0], 0);
                CK(cudaStreamSynchronize(rk.st[0]));
            } else {
                m5::idx_scores(d_qf0.p, d_qw0.p, d_pos0.p, rows, kH, kK, sc0, max_keys, d_sc0.p, local_ld, rk.st[0], 0);
            }
            auto* cand = reinterpret_cast<uint64_t*>(d_scr0.p);
            m5::idx_topk_local_cand(d_sc0.p, local_ld, d_pos0.p, rows, kK, max_keys, 0, cand, d_scr0.p + cand_b, rk.st[0]);
            m5::tp_idx_topk_merge(cand, d_pos0.p, rows, kK, d_sel0.p, rk.sync[0], rk.st[0]);
            CK(cudaStreamSynchronize(rk.st[0]));
        });
        std::thread t1([&] {
            CK(cudaSetDevice(1));
            if (use_panels && rows % 32 == 0 && max_keys > kK) {
                DBuf<uint32_t> kp(1, m5::idx_panel_key_bytes((int) m5::idx_local_len(max_keys, 1)) / 4 + 4);
                DBuf<float> qp(1, m5::idx_panel_query_bytes(rows) / 4 + 4);
                m5::idx_panels(sc1, (int) m5::idx_local_len(max_keys, 1), d_qf1.p, rows, kp.p, qp.p, rk.st[1]);
                m5::idx_panel_scores(qp.p, d_qw1.p, d_pos1.p, rows, kK, kp.p, (int) max_keys, d_sc1.p, local_ld, rk.st[1], 1);
                CK(cudaStreamSynchronize(rk.st[1]));
            } else {
                m5::idx_scores(d_qf1.p, d_qw1.p, d_pos1.p, rows, kH, kK, sc1, max_keys, d_sc1.p, local_ld, rk.st[1], 1);
            }
            auto* cand = reinterpret_cast<uint64_t*>(d_scr1.p);
            m5::idx_topk_local_cand(d_sc1.p, local_ld, d_pos1.p, rows, kK, max_keys, 1, cand, d_scr1.p + cand_b, rk.st[1]);
            m5::tp_idx_topk_merge(cand, d_pos1.p, rows, kK, d_sel1.p, rk.sync[1], rk.st[1]);
            CK(cudaStreamSynchronize(rk.st[1]));
        });
        t0.join();
        t1.join();
        rk.sync_all();
        const auto ref = d_sel_ref.down((size_t) rows * kK);
        const auto s0 = d_sel0.down((size_t) rows * kK);
        const auto s1 = d_sel1.down((size_t) rows * kK);
        bool ok = s0 == s1;
        for (int r = 0; r < rows && ok; ++r) {
            if (positions[r] + 1 <= kK) continue;   // skipped on both paths
            ok = std::equal(ref.begin() + (size_t) r * kK, ref.begin() + (size_t) (r + 1) * kK,
                            s0.begin() + (size_t) r * kK);
        }
        expect(ok, "idx_sharded %s (%s): bit-exact vs unsharded, R0==R1", label, tag.c_str());
    };

    // Boundary positions across every top-k kernel path (reg8k, two_sweep, row_cut, chunked/grouped).
    const int kPosList[] = {0, 1, 2047, 2048, 2049, 4095, 8192, 16384, 32768, 65536, 131072, 262144};
    for (int p : kPosList) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "r=1 pos=%d", p);
        check_case(buf, {p}, false);
    }
    check_case("r=4 mixed", {100, 2047, 2048, 2049}, false);
    check_case("r=8 mixed", {0, 2047, 2048, 2049, 4095, 4096, 8193, 32768}, false);
    check_case("r=16 pos=65536", std::vector<int32_t>(16, 65536), false);
    check_case("r=32 pos=32768 panels", std::vector<int32_t>(32, 32768), true);
    check_case("r=128 pos=16384", std::vector<int32_t>(128, 16384), false);
    check_case("r=128 pos=16384 panels", std::vector<int32_t>(128, 16384), true);

    // Multi-segment device table (idx_scores_segs_d) sharded parity.
    {
        constexpr int R = 12, kPos = 32768, kKeys = kPos + 1;
        const int64_t lld = m5::idx_local_len(kKeys, 0);
        std::vector<int32_t> pos(R, kPos);
        pos[0] = 2047; pos[1] = 2048; pos[2] = 2049; pos[3] = 4095;
        d_pos0.up(pos); d_pos1.up(pos);
        const m5::SdsaSeg h_s0[3] = {{d_idx_s0.p, 0, 4}, {d_idx_s0.p, 4, 4}, {d_idx_s0.p, 8, 4}};
        const m5::SdsaSeg h_s1[3] = {{d_idx_s1.p, 0, 4}, {d_idx_s1.p, 4, 4}, {d_idx_s1.p, 8, 4}};
        DBuf<m5::SdsaSeg> ds0(0, 3), ds1(1, 3);
        ds0.up(std::vector<m5::SdsaSeg>(h_s0, h_s0 + 3));
        ds1.up(std::vector<m5::SdsaSeg>(h_s1, h_s1 + 3));
        DBuf<float> d_sc_ref(0, (size_t) R * kKeys), d_sc0(0, (size_t) R * lld), d_sc1(1, (size_t) R * lld);
        CK(cudaSetDevice(0));
        m5::idx_scores(d_qf0.p, d_qw0.p, d_pos0.p, R, kH, kK, sc_full, kKeys, d_sc_ref.p, kKeys, rk.st[0]);
        m5::idx_topk(d_sc_ref.p, kKeys, d_pos0.p, R, kK, kKeys, d_sel_ref.p, d_scr_ref.p, rk.st[0]);
        std::thread t0([&] {
            CK(cudaSetDevice(0));
            m5::idx_scores_segs_d(d_qf0.p, d_qw0.p, d_pos0.p, ds0.p, 3, kH, kK, (int64_t) cs, kKeys, d_sc0.p, lld, rk.st[0], 0);
            auto* cand = reinterpret_cast<uint64_t*>(d_scr0.p);
            m5::idx_topk_local_cand(d_sc0.p, lld, d_pos0.p, R, kK, kKeys, 0, cand, d_scr0.p + cand_b, rk.st[0]);
            m5::tp_idx_topk_merge(cand, d_pos0.p, R, kK, d_sel0.p, rk.sync[0], rk.st[0]);
            CK(cudaStreamSynchronize(rk.st[0]));
        });
        std::thread t1([&] {
            CK(cudaSetDevice(1));
            m5::idx_scores_segs_d(d_qf1.p, d_qw1.p, d_pos1.p, ds1.p, 3, kH, kK, (int64_t) cs, kKeys, d_sc1.p, lld, rk.st[1], 1);
            auto* cand = reinterpret_cast<uint64_t*>(d_scr1.p);
            m5::idx_topk_local_cand(d_sc1.p, lld, d_pos1.p, R, kK, kKeys, 1, cand, d_scr1.p + cand_b, rk.st[1]);
            m5::tp_idx_topk_merge(cand, d_pos1.p, R, kK, d_sel1.p, rk.sync[1], rk.st[1]);
            CK(cudaStreamSynchronize(rk.st[1]));
        });
        t0.join(); t1.join();
        rk.sync_all();
        const auto ref = d_sel_ref.down((size_t) R * kK), s0 = d_sel0.down((size_t) R * kK), s1 = d_sel1.down((size_t) R * kK);
        bool ok = s0 == s1;
        for (int r = 0; r < R && ok; ++r)
            if (pos[r] + 1 > kK)
                ok = std::equal(ref.begin() + (size_t) r * kK, ref.begin() + (size_t) (r + 1) * kK, s0.begin() + (size_t) r * kK);
        expect(ok, "idx_sharded segs_d r=12 (%s): bit-exact vs unsharded, R0==R1", tag.c_str());
    }

    // Adversarial 1000-way tie-breaking across even/odd positions, including -0/+0/NaN, across reg8k, two_sweep, row_cut.
    for (int keys : {4097, 16385, 80001}) {
        const int64_t lld = m5::idx_local_len(keys, 0);
        std::vector<float> full(keys), s0_h(m5::idx_local_len(keys, 0)), s1_h(m5::idx_local_len(keys, 1));
        for (int i = 0; i < keys; ++i) {
            float v = 1.0f;   // 1000+ way tie at boundary
            if (i % 37 == 0 && i < keys / 2) v = 2.0f;
            else if (i % 13 == 0) v = -0.0f;
            else if (i % 29 == 0) v = std::numeric_limits<float>::quiet_NaN();
            else if (i % 19 == 0) v = 0.0f;
            else if (i % 11 == 0) v = -1.0f;
            full[i] = v;
            if (i & 1) s1_h[i >> 1] = v;
            else s0_h[i >> 1] = v;
        }
        DBuf<float> df(0, keys), d0(0, lld), d1(1, lld);
        df.up(full); d0.up(s0_h); d1.up(s1_h);
        const std::vector<int32_t> pos = {keys - 1};
        d_pos0.up(pos); d_pos1.up(pos);
        CK(cudaSetDevice(0));
        m5::idx_topk(df.p, keys, d_pos0.p, 1, kK, keys, d_sel_ref.p, d_scr_ref.p, rk.st[0]);
        std::thread t0([&] {
            CK(cudaSetDevice(0));
            auto* cand = reinterpret_cast<uint64_t*>(d_scr0.p);
            m5::idx_topk_local_cand(d0.p, lld, d_pos0.p, 1, kK, keys, 0, cand, d_scr0.p + cand_b, rk.st[0]);
            m5::tp_idx_topk_merge(cand, d_pos0.p, 1, kK, d_sel0.p, rk.sync[0], rk.st[0]);
            CK(cudaStreamSynchronize(rk.st[0]));
        });
        std::thread t1([&] {
            CK(cudaSetDevice(1));
            auto* cand = reinterpret_cast<uint64_t*>(d_scr1.p);
            m5::idx_topk_local_cand(d1.p, lld, d_pos1.p, 1, kK, keys, 1, cand, d_scr1.p + cand_b, rk.st[1]);
            m5::tp_idx_topk_merge(cand, d_pos1.p, 1, kK, d_sel1.p, rk.sync[1], rk.st[1]);
            CK(cudaStreamSynchronize(rk.st[1]));
        });
        t0.join(); t1.join();
        rk.sync_all();
        const auto ref = d_sel_ref.down(kK), r0 = d_sel0.down(kK), r1 = d_sel1.down(kK);
        expect(ref == r0 && r0 == r1, "idx_sharded adversarial ties keys=%d (%s): bit-exact vs unsharded, R0==R1",
               keys, tag.c_str());
    }

    // CUDA graph capture + 10x replay crossing pos < 2048 <-> >= 2048 (and odd <-> even).
    {
        constexpr int kCapKeys = 4096;
        const int64_t lld = m5::idx_local_len(kCapKeys, 0);
        DBuf<float> d_sc0(0, (size_t) lld), d_sc1(1, (size_t) lld), d_sc_ref(0, (size_t) kCapKeys);
        cudaGraph_t g0 = nullptr, g1 = nullptr;
        cudaGraphExec_t e0 = nullptr, e1 = nullptr;
        auto cap = [&](int r, cudaGraph_t& gr, cudaGraphExec_t& ex) {
            CK(cudaSetDevice(r));
            auto& sc = r == 0 ? sc0 : sc1;
            auto& dqf = r == 0 ? d_qf0 : d_qf1;
            auto& dqw = r == 0 ? d_qw0 : d_qw1;
            auto& dpos = r == 0 ? d_pos0 : d_pos1;
            auto& dsc = r == 0 ? d_sc0 : d_sc1;
            auto& dscr = r == 0 ? d_scr0 : d_scr1;
            auto& dsel = r == 0 ? d_sel0 : d_sel1;
            CK(cudaStreamBeginCapture(rk.st[r], cudaStreamCaptureModeThreadLocal));
            m5::idx_scores(dqf.p, dqw.p, dpos.p, 1, kH, kK, sc, kCapKeys, dsc.p, lld, rk.st[r], r);
            auto* cand = reinterpret_cast<uint64_t*>(dscr.p);
            m5::idx_topk_local_cand(dsc.p, lld, dpos.p, 1, kK, kCapKeys, r, cand, dscr.p + cand_b, rk.st[r]);
            m5::tp_idx_topk_merge(cand, dpos.p, 1, kK, dsel.p, rk.sync[r], rk.st[r]);
            CK(cudaStreamEndCapture(rk.st[r], &gr));
            CK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
        };
        cap(0, g0, e0);
        cap(1, g1, e1);
        const int seq[10] = {500, 2047, 2048, 2049, 1024, 4095, 2046, 3001, 2048, 4094};
        bool ok = true;
        for (int iter = 0; iter < 10 && ok; ++iter) {
            const int p = seq[iter];
            d_pos0.up({p});
            d_pos1.up({p});
            CK(cudaSetDevice(0));
            CK(cudaMemsetAsync(d_sel0.p, 0x55, kK * 4, rk.st[0]));
            CK(cudaSetDevice(1));
            CK(cudaMemsetAsync(d_sel1.p, 0x55, kK * 4, rk.st[1]));
            rk.sync_all();
            std::thread t0([&] { CK(cudaSetDevice(0)); CK(cudaGraphLaunch(e0, rk.st[0])); CK(cudaStreamSynchronize(rk.st[0])); });
            std::thread t1([&] { CK(cudaSetDevice(1)); CK(cudaGraphLaunch(e1, rk.st[1])); CK(cudaStreamSynchronize(rk.st[1])); });
            t0.join(); t1.join();
            const auto r0 = d_sel0.down(kK), r1 = d_sel1.down(kK);
            if (r0 != r1) { ok = false; break; }
            if (p + 1 > kK) {
                CK(cudaSetDevice(0));
                m5::idx_scores(d_qf0.p, d_qw0.p, d_pos0.p, 1, kH, kK, sc_full, kCapKeys, d_sc_ref.p, kCapKeys, rk.st[0]);
                m5::idx_topk(d_sc_ref.p, kCapKeys, d_pos0.p, 1, kK, kCapKeys, d_sel_ref.p, d_scr_ref.p, rk.st[0]);
                CK(cudaStreamSynchronize(rk.st[0]));
                ok = r0 == d_sel_ref.down(kK);
            }
        }
        CK(cudaSetDevice(0)); cudaGraphExecDestroy(e0); cudaGraphDestroy(g0);
        CK(cudaSetDevice(1)); cudaGraphExecDestroy(e1); cudaGraphDestroy(g1);
        expect(ok, "idx_sharded graph 10x replay crossing 2048 (%s): bit-exact vs unsharded, R0==R1", tag.c_str());
    }
}
