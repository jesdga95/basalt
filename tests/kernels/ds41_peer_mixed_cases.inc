void stq_v8_mixed(const float* h_x, float* h_rows, cudaStream_t s) {
    namespace kc = basalt::kernels::cpu;
    cudaDeviceProp p0{}, p1{};
    ck(cudaGetDeviceProperties(&p0, 0), "stq dev0 prop");
    ck(cudaGetDeviceProperties(&p1, 1), "stq dev1 prop");
    const bool same_arch = p0.major == p1.major && p0.minor == p1.minor;
    // Tensor-core HMMA.16816.F32 accumulation rounding can differ by a few FP32 ULPs across GPU architectures;
    // keep bitwise equality when both cards share an architecture and bound relative error across heterogeneous cards.
    constexpr double kHeteroMaxRel = 1e-5;
    auto rows_match = [&](const float* got, const float* ref, double& max_abs, double& max_rel) -> bool {
        if (same_arch) return !std::memcmp(got, ref, (size_t) H * sizeof(float));
        double r_abs = 0.0, r_ref = 0.0;
        for (int i = 0; i < H; ++i) {
            if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) return false;
            r_abs = std::max(r_abs, (double) std::fabs(got[i] - ref[i]));
            r_ref = std::max(r_ref, (double) std::fabs(ref[i]));
        }
        const double r_rel = r_abs / std::max(r_ref, 1e-30);
        max_abs = std::max(max_abs, r_abs);
        max_rel = std::max(max_rel, r_rel);
        return r_rel <= kHeteroMaxRel;
    };
    constexpr int kP15 = kc::kStqPairTypeBase + 0;    // n=24 (1.50 bpw)
    constexpr int kP175 = kc::kStqPairTypeBase + 2;   // n=28 (1.75 bpw)
    constexpr int kP20 = kc::kStqPairTypeBase + 4;    // n=32 (2.00 bpw)
    constexpr int kP25 = kc::kStqPairTypeBase + 8;    // n=40 (2.50 bpw)
    constexpr int kP30 = kc::kStqPairTypeBase + 12;   // n=48 (3.00 bpw)
    const std::vector<int> gu_types = {kP15, kP175, kP175, kP20, kP20, kP25, kP25, kP30};
    const std::vector<int> d_types = {kP15, kP15, kP20, kP175, kP20, kP20, kP30, kP25};
    std::mt19937 rng(9123);
    std::uniform_int_distribution<int> byte(0, 255);
    const size_t vec_bytes = kc::exl3_vec_bytes(H, FF);

    std::vector<std::vector<uint8_t>> blob(NB);
    std::vector<kg::NativeExpertLayout> lay(NB);
    std::vector<int64_t> slot_sizes(NB);
    size_t max_bytes = 0;
    for (int b = 0; b < NB; ++b) {
        lay[(size_t) b] = kg::exl3_expert_layout(gu_types[(size_t) b], d_types[(size_t) b], H, FF);
        const size_t sz = lay[(size_t) b].bytes;
        slot_sizes[(size_t) b] = (int64_t) sz;
        max_bytes = std::max(max_bytes, sz);
        blob[(size_t) b].resize(sz);
        for (size_t i = 0; i < sz - vec_bytes; ++i) blob[(size_t) b][i] = (uint8_t) byte(rng);
        // finite fp16 scale vectors (suh/svh) at the tail of the blob
        uint16_t* vec = (uint16_t*) (blob[(size_t) b].data() + sz - vec_bytes);
        const size_t n_vec = vec_bytes / 2;
        for (size_t i = 0; i < n_vec; ++i) {
            uint16_t h = f16_bits(0.05f, rng);
            if (byte(rng) & 1) h |= 0x8000u;
            vec[i] = h;
        }
    }

    // Main card reference via exl3_expert_grouped_v8
    const size_t slot = (max_bytes + 255) & ~(size_t) 255;
    auto* blobs = dalloc<uint8_t>(slot * NB);
    for (int b = 0; b < NB; ++b)
        ck(cudaMemcpy(blobs + slot * (size_t) b, blob[(size_t) b].data(), lay[(size_t) b].bytes, cudaMemcpyHostToDevice), "stq blob");
    auto* dx = dalloc<float>(H);
    ck(cudaMemcpy(dx, h_x, H * sizeof(float), cudaMemcpyHostToDevice), "stq x");
    std::vector<unsigned long long> gptr(NB);
    std::vector<int32_t> start(NB + 1), dst(NB), tk(NB, 0), gu_idx(NB), d_idx(NB);
    std::vector<uint32_t> vec_off(NB), dn_off(NB);
    for (int b = 0; b < NB; ++b) {
        gptr[(size_t) b] = (unsigned long long) (blobs + slot * (size_t) b);
        start[(size_t) b] = b;
        dst[(size_t) b] = b;
        vec_off[(size_t) b] = (uint32_t) (lay[(size_t) b].bytes - vec_bytes);
        dn_off[(size_t) b] = (uint32_t) lay[(size_t) b].down_off;
    }
    start[NB] = NB;
    kg::Exl3RateBucket gu_b[16], d_b[16];
    int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
    bool gdone[NB] = {}, ddone[NB] = {};
    for (int g0 = 0; g0 < NB; ++g0) {
        if (!gdone[g0]) {
            const int t = gu_types[(size_t) g0], off = gpos;
            for (int g = g0; g < NB; ++g)
                if (!gdone[g] && gu_types[(size_t) g] == t) { gdone[g] = true; gu_idx[(size_t) gpos++] = g; }
            gu_b[n_gu++] = {t, off, gpos - off, lay[(size_t) g0].up_off};
        }
        if (!ddone[g0]) {
            const int t = d_types[(size_t) g0], off = dpos;
            for (int g = g0; g < NB; ++g)
                if (!ddone[g] && d_types[(size_t) g] == t) { ddone[g] = true; d_idx[(size_t) dpos++] = g; }
            d_b[n_d++] = {t, off, dpos - off, 0};
        }
    }
    auto* dptr = dalloc<unsigned long long>(NB);
    auto* dstart = dalloc<int32_t>(NB + 1);
    auto* dng = dalloc<int32_t>(1);
    auto* ddst = dalloc<int32_t>(NB);
    auto* dtok = dalloc<int32_t>(NB);
    auto* dvec = dalloc<uint32_t>(NB);
    auto* ddn = dalloc<uint32_t>(NB);
    auto* dgui = dalloc<int32_t>(NB);
    auto* ddi = dalloc<int32_t>(NB);
    const int32_t ng = NB;
    ck(cudaMemcpy(dptr, gptr.data(), NB * 8, cudaMemcpyHostToDevice), "stq ptr");
    ck(cudaMemcpy(dstart, start.data(), (NB + 1) * 4, cudaMemcpyHostToDevice), "stq start");
    ck(cudaMemcpy(dng, &ng, 4, cudaMemcpyHostToDevice), "stq ng");
    ck(cudaMemcpy(ddst, dst.data(), NB * 4, cudaMemcpyHostToDevice), "stq dst");
    ck(cudaMemcpy(dtok, tk.data(), NB * 4, cudaMemcpyHostToDevice), "stq tok");
    ck(cudaMemcpy(dvec, vec_off.data(), NB * 4, cudaMemcpyHostToDevice), "stq vec");
    ck(cudaMemcpy(ddn, dn_off.data(), NB * 4, cudaMemcpyHostToDevice), "stq dn");
    ck(cudaMemcpy(dgui, gu_idx.data(), NB * 4, cudaMemcpyHostToDevice), "stq gui");
    ck(cudaMemcpy(ddi, d_idx.data(), NB * 4, cudaMemcpyHostToDevice), "stq di");
    auto* scr = dalloc<uint8_t>(kg::exl3_expert_scratch_bytes(NB, H, FF));
    auto* dout = dalloc<float>((size_t) NB * H);
    kg::exl3_expert_grouped_v8(H, FF, dptr, dstart, dng, ddst, dtok, dvec, ddn, dgui, gu_b, n_gu, ddi, d_b, n_d,
                               NB, dx, scr, dout, s, kLimit);
    ck(cudaStreamSynchronize(s), "stq main");
    std::vector<float> main_rows((size_t) NB * H);
    ck(cudaMemcpy(main_rows.data(), dout, main_rows.size() * sizeof(float), cudaMemcpyDeviceToHost), "stq rows");

    // Second card: PeerExperts with per-expert mixed STQ rates
    basalt::core::PeerExperts peer;
    std::string err;
    if (!peer.open_plain(1, 1, NB, H, FF, h_rows, err)) {
        std::printf("FAIL: stq open: %s\n", err.c_str());
        ++g_fail;
        return;
    }
    if (!peer.set_stq_layer(0, gu_types, d_types, err)) {
        std::printf("FAIL: set_stq_layer: %s\n", err.c_str());
        ++g_fail;
        return;
    }
    if (!peer.open_slots(slot_sizes, err) || !peer.open_scratch(4, max_bytes, err)) {
        std::printf("FAIL: stq slots: %s\n", err.c_str());
        ++g_fail;
        return;
    }
    uint8_t* pinned = nullptr;
    ck(cudaHostAlloc((void**) &pinned, slot * NB, cudaHostAllocPortable), "stq pinned");
    for (int b = 0; b < NB; ++b) {
        std::memcpy(pinned + slot * (size_t) b, blob[(size_t) b].data(), lay[(size_t) b].bytes);
        peer.admit(0, b, b);
        check(cudaMemcpy(peer.slot_ptr(b), pinned + slot * (size_t) b, lay[(size_t) b].bytes, cudaMemcpyHostToDevice) == cudaSuccess,
              "stq fill");
    }
    kg::NativeExpertLayout Lp{};
    Lp.swiglu_limit = kLimit;

    // 1. Shares of 1..6 mixed-rate experts landing in non-sequential rows
    bool same = true;
    double abs1 = 0.0, rel1 = 0.0;
    for (int n = 1; n <= 6; ++n) {
        int32_t ids[8] = {}, kind[8] = {};
        for (int i = 0; i < n; ++i) {
            ids[n - 1 - i] = (i * 3) % NB;
            kind[n - 1 - i] = 2;
        }
        std::memset(h_rows, 0, (size_t) n * H * sizeof(float));
        if (!peer.arm(Lp, h_x, 1, n, n, err) || !peer.raise(0, ids, kind, err) || !peer.finish(nullptr, err)) {
            std::printf("FAIL: stq share: %s\n", err.c_str());
            ++g_fail;
            return;
        }
        for (int i = 0; i < n; ++i)
            same = same && rows_match(h_rows + (size_t) (n - 1 - i) * H,
                                      main_rows.data() + (size_t) ((i * 3) % NB) * H, abs1, rel1);
    }
    check(same, "STQ v8 second card rows differ from main card");
    if (same_arch)
        std::printf("STQ-v8 /mixed   second card vs main card, shares of 1..6: %s\n", same ? "bitwise same" : "DIFFER");
    else
        std::printf("STQ-v8 /mixed   second card vs main card, shares of 1..6: %s (max abs %.3g, max rel %.3g, sm_%d%d vs sm_%d%d)\n",
                    same ? "ok" : "DIFFER", abs1, rel1, p0.major, p0.minor, p1.major, p1.minor);

    // 2. Multi-token window + empty share + resident & fetched + fetched-only
    {
        constexpr int kTok = 3, kK = 2;
        struct Round {
            int32_t ids[kTok * kK], kind[kTok * kK];
            std::vector<int> fetch;
            std::vector<int> active_rows;
        };
        const Round rounds[] = {
            {{5, 1, 0, 7, 5, 2}, {3, 2, 0, 0, 3, 2}, {5}, {0, 1, 4, 5}},
            {{6, 3, 0, 7, 4, 2}, {3, 2, 0, 0, 3, 3}, {2, 6, 4}, {0, 1, 4, 5}},
            {{7, 0, 1, 2, 7, 3}, {3, 0, 0, 0, 3, 3}, {7, 3}, {0, 4, 5}},   // fetched-only (groups == 0)
        };
        bool ok = true;
        double abs2 = 0.0, rel2 = 0.0;
        for (const Round& rd : rounds) {
            for (int i = 0; i < kTok * kK * H; ++i) h_rows[i] = -1.0f;
            ok = ok && peer.arm(Lp, h_x, kTok, kK, 2, err);
            for (int e : rd.fetch)
                ok = ok && peer.fetch(e, pinned + slot * (size_t) e, lay[(size_t) e].bytes) != nullptr;
            ok = ok && peer.raise(0, rd.ids, rd.kind, err) && peer.run_fetched(err) && peer.finish(nullptr, err);
            for (int r = 0; r < kTok * kK; ++r) {
                const bool act = std::find(rd.active_rows.begin(), rd.active_rows.end(), r) != rd.active_rows.end();
                if (act)
                    ok = ok && rows_match(h_rows + (size_t) r * H, main_rows.data() + (size_t) rd.ids[r] * H, abs2, rel2);
                else
                    for (int i = 0; i < H; ++i) ok = ok && h_rows[(size_t) r * H + (size_t) i] == -1.0f;
            }
        }
        // Empty share leaves rows untouched
        for (int i = 0; i < kTok * kK * H; ++i) h_rows[i] = -1.0f;
        const int32_t ids0[kTok * kK] = {0, 1, 2, 3, 4, 5};
        ok = ok && peer.arm(Lp, h_x, kTok, kK, 2, err) && peer.raise(0, ids0, nullptr, err) && peer.finish(nullptr, err);
        for (int i = 0; i < kTok * kK * H; ++i) ok = ok && h_rows[i] == -1.0f;
        check(ok, "STQ v8 window / fetched / empty share");
        if (same_arch)
            std::printf("STQ-v8 /mixed   window + resident & fetched + fetched-only + empty: %s\n",
                        ok ? "bitwise same" : (err.empty() ? "WRONG" : err.c_str()));
        else
            std::printf("STQ-v8 /mixed   window + resident & fetched + fetched-only + empty: %s (max abs %.3g, max rel %.3g)\n",
                        ok ? "ok" : (err.empty() ? "WRONG" : err.c_str()), abs2, rel2);
    }

    // 3. Direct P2P output scatter + signal on mixed-rate STQ v8 (held, fetched-only, empty-with-signal)
    {
        auto* p2p_rows = dalloc<float>((size_t) 8 * H);
        auto* p2p_join = dalloc<uint32_t>(16);
        ck(cudaMemset(p2p_rows, 0, (size_t) 8 * H * sizeof(float)), "stq p2p rows init");
        ck(cudaMemset(p2p_join, 0, 16 * sizeof(uint32_t)), "stq p2p join init");
        if (peer.enable_p2p_output(0, p2p_rows, p2p_join)) {
            constexpr int kTok = 3, kK = 2;
            uint32_t seq = 0;
            bool ok = true;
            double abs3 = 0.0, rel3 = 0.0;
            std::vector<float> got((size_t) kTok * kK * H);
            struct Round {
                int32_t ids[kTok * kK], kind[kTok * kK];
                std::vector<int> fetch;
                std::vector<int> active;
            };
            const Round rounds[] = {
                {{5, 1, 0, 7, 5, 2}, {3, 2, 0, 0, 3, 2}, {5}, {0, 1, 4, 5}},
                {{7, 0, 1, 2, 7, 3}, {3, 0, 0, 0, 3, 3}, {7, 3}, {0, 4, 5}},
            };
            for (const Round& rd : rounds) {
                std::vector<float> sent((size_t) kTok * kK * H, -4.0f);
                ck(cudaMemcpy(p2p_rows, sent.data(), sent.size() * sizeof(float), cudaMemcpyHostToDevice), "stq p2p sent");
                const uint32_t sv = ++seq;
                ok = ok && peer.arm(Lp, h_x, kTok, kK, 2, err);
                for (int e : rd.fetch)
                    ok = ok && peer.fetch(e, pinned + slot * (size_t) e, lay[(size_t) e].bytes) != nullptr;
                ok = ok && peer.raise(0, rd.ids, rd.kind, err, sv) && peer.run_fetched(err);
                kg::wait_word(p2p_join, sv, s);
                ck(cudaMemcpyAsync(got.data(), p2p_rows, (size_t) kTok * kK * H * sizeof(float), cudaMemcpyDeviceToHost, s), "stq p2p read");
                ck(cudaStreamSynchronize(s), "stq p2p sync");
                ok = ok && peer.finish(nullptr, err);
                for (int r = 0; r < kTok * kK; ++r) {
                    const bool act = std::find(rd.active.begin(), rd.active.end(), r) != rd.active.end();
                    if (act)
                        ok = ok && rows_match(got.data() + (size_t) r * H, main_rows.data() + (size_t) rd.ids[r] * H, abs3, rel3);
                    else
                        for (int i = 0; i < H; ++i) ok = ok && got[(size_t) r * H + (size_t) i] == -4.0f;
                }
            }
            // Empty STQ share with nonzero signal_val still signals without deadlocking.
            const int32_t ids0[kTok * kK] = {0, 1, 2, 3, 4, 5};
            const uint32_t sv = ++seq;
            ok = ok && peer.arm(Lp, h_x, kTok, kK, 2, err) && peer.raise(0, ids0, nullptr, err, sv);
            kg::wait_word(p2p_join, sv, s);
            ck(cudaStreamSynchronize(s), "stq p2p empty sync");
            ok = ok && peer.finish(nullptr, err);
            check(ok, "STQ v8 direct P2P scatter + signal");
            if (same_arch)
                std::printf("STQ-v8 /mixed   direct P2P scatter + signal: %s\n",
                            ok ? "bitwise same" : (err.empty() ? "WRONG" : err.c_str()));
            else
                std::printf("STQ-v8 /mixed   direct P2P scatter + signal: %s (max abs %.3g, max rel %.3g)\n",
                            ok ? "ok" : (err.empty() ? "WRONG" : err.c_str()), abs3, rel3);
        }
        peer.close();
        cudaFree(p2p_rows);
        cudaFree(p2p_join);
    }

    cudaFreeHost(pinned);
    for (void* p : {(void*) blobs, (void*) dx, (void*) dptr, (void*) dstart, (void*) dng, (void*) ddst, (void*) dtok,
                    (void*) dvec, (void*) ddn, (void*) dgui, (void*) ddi, (void*) scr, (void*) dout})
        cudaFree(p);
}
