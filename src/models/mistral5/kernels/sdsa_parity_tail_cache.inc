// src/models/mistral5/kernels/sdsa_parity_tail_cache.inc - tests for the 4-way set-associative streamed KV tail cache.
// Included inside sdsa_parity.cpp's anonymous namespace.

static int host_kv_tail_set(int key) {
    return (int) (((uint32_t) key * 2654435761u) & (uint32_t) (kKvTailSets - 1));
}

void test_tail_cache_4way(cudaStream_t st) {
    static_assert(kKvTailSets == 4096 && kKvTailWays == 4 && kKvTailSlots == 16384);
    static_assert(kKvTailTagInts == kKvTailSlots + kKvTailSets);
    static_assert(kv_tail_cache_bytes(8, KvFmt::Fp8, true) ==
                  8ull * ((16384ull * 528ull + 255ull) & ~255ull) +
                      ((16384ull * 1024ull + 255ull) & ~255ull) +
                      9ull * ((20480ull * 4ull + 255ull) & ~255ull));

    constexpr int kHeads = 16, kTop = 64, kResident = 128;
    constexpr int kKeys = kResident + 17 + 4 * kKvTailSets + 1;
    const float scale = 1.0f / std::sqrt((float) kSdsaHeadDim);
    const int64_t ld_q = (int64_t) kHeads * kSdsaHeadDim;

    // Five distinct tail keys that all hash to the same set (offset by multiples of kKvTailSets).
    const int k[5] = {
        kResident + 17,
        kResident + 17 + kKvTailSets,
        kResident + 17 + 2 * kKvTailSets,
        kResident + 17 + 3 * kKvTailSets,
        kResident + 17 + 4 * kKvTailSets,
    };
    const int set = host_kv_tail_set(k[0]);
    const int base = set * kKvTailWays;
    for (int i = 1; i < 5; ++i) expect(host_kv_tail_set(k[i]) == set, "tail cache: test keys collide on same set");

    auto q_in = rnd((size_t) 4 * ld_q, -1.0f, 1.0f, 901);
    auto k_rows = rnd(6 * kSdsaHeadDim, -2.0f, 2.0f, 902);
    auto v_rows = rnd(6 * kSdsaHeadDim, -2.0f, 2.0f, 903);
    float* d_q = dev(q_in);
    float* d_k = dev(k_rows);
    float* d_v = dev(v_rows);
    int32_t* d_pos_all = dev(std::vector<int32_t>{k[0], k[1], k[2], k[3], k[4]});
    int32_t* d_qpos = dev(std::vector<int32_t>(4, kKeys - 1));
    void* d_scr = zeros<uint8_t>(attn_scratch_bytes(4, kHeads, kTop, kKeys));
    float* d_out = zeros<float>((size_t) 4 * ld_q);
    float* d_ref = zeros<float>((size_t) 4 * ld_q);

    auto page_ptr = [&](SplitCache& sc, int key, size_t rb) -> uint8_t* {
        const int p = key - kResident;
        return sc.pages[(size_t) (p / kKvPage)] + (size_t) (p % kKvPage) * rb;
    };
    auto reset_tags = [&](int32_t* d_tags) {
        ck(cudaMemsetAsync(d_tags, 0xff, (size_t) kKvTailTagInts * sizeof(int32_t), st), "reset tail tags");
    };
    auto count_key = [](const std::vector<int32_t>& tags, int b, int key) {
        int c = 0;
        for (int w = 0; w < kKvTailWays; ++w) c += tags[(size_t) (b + w)] == key;
        return c;
    };
    auto make_sel = [&](std::initializer_list<int> keys, int rows) {
        std::vector<int32_t> s((size_t) rows * kTop, 0);
        for (int r = 0; r < rows; ++r) {
            int j = 0;
            for (int key : keys) s[(size_t) r * kTop + j++] = key;
        }
        return s;
    };

    for (KvFmt fmt : {KvFmt::Fp8, KvFmt::Bf16}) {
        const size_t rb = kv_row_bytes(fmt);
        SplitCache sc(fmt, kResident, kKeys);
        sc.c.write_tail = true;
        sc.c.tail_data = zeros<uint8_t>((size_t) kKvTailSlots * rb);
        sc.c.tail_tags = zeros<int32_t>((size_t) kKvTailTagInts);
        reset_tags(sc.c.tail_tags);

        kv_store(d_k, d_v, kSdsaHeadDim, d_pos_all, 5, sc.c, st);
        ck(cudaStreamSynchronize(st), "tail cache kv_store");
        std::vector<std::vector<uint8_t>> orig(5, std::vector<uint8_t>(rb));
        for (int i = 0; i < 5; ++i) std::memcpy(orig[(size_t) i].data(), page_ptr(sc, k[i], rb), rb);

        auto ref_cache = sc.c;
        ref_cache.tail_data = nullptr;
        ref_cache.tail_tags = nullptr;

        // 1. Four distinct colliding keys all hit in the same 4-way set with zero evictions.
        {
            const auto sel4 = make_sel({k[0], k[1], k[2], k[3]}, 1);
            int32_t* d_sel = dev(sel4);
            sdsa_attend(d_q, ld_q, d_qpos, d_sel, 1, kHeads, kTop, scale, ref_cache, kKeys, d_scr, d_ref, st);
            // Non-blocking per-set CAS defers contending same-set fills to the next step; 4 steps guarantee all 4 fill.
            for (int pass = 0; pass < 4; ++pass)
                sdsa_attend(d_q, ld_q, d_qpos, d_sel, 1, kHeads, kTop, scale, sc.c, kKeys, d_scr, d_out, st);
            ck(cudaStreamSynchronize(st), "tail cache 4-way fill");

            const auto tags = host(sc.c.tail_tags, (size_t) kKvTailTagInts);
            const auto data = host(sc.c.tail_data + (size_t) base * rb, (size_t) kKvTailWays * rb);
            const uint32_t state = (uint32_t) tags[(size_t) (kKvTailSlots + set)];
            expect((state & 1u) == 1u, "tail cache: set state released after 4-way fill");
            expect(((state >> 1) & 3u) == 3u, "tail cache: RR victim advanced 4 times from 3 back to 3");
            bool all_ok = true;
            for (int i = 0; i < 4; ++i) all_ok = all_ok && count_key(tags, base, k[i]) == 1;
            for (int w = 0; w < kKvTailWays; ++w) {
                const int32_t tag = tags[(size_t) (base + w)];
                int idx = -1;
                for (int i = 0; i < 4; ++i)
                    if (k[i] == tag) idx = i;
                if (idx < 0 || std::memcmp(data.data() + (size_t) w * rb, orig[(size_t) idx].data(), rb) != 0)
                    all_ok = false;
            }
            expect(all_ok, "tail cache: 4 colliding keys occupy all 4 ways with exact row bytes");

            // Corrupt mapped pages for k[0..3]; a second attend must still match ref bit-for-bit via tail_row_ptr hits.
            for (int i = 0; i < 4; ++i) std::memset(page_ptr(sc, k[i], rb), 0x55, rb);
            sdsa_attend(d_q, ld_q, d_qpos, d_sel, 1, kHeads, kTop, scale, sc.c, kKeys, d_scr, d_out, st);
            ck(cudaStreamSynchronize(st), "tail cache 4-way hit check");
            expect(host(d_out, (size_t) ld_q) == host(d_ref, (size_t) ld_q),
                   "tail cache: 4 colliding keys hit via int4 tag load without reading mapped pages");
            for (int i = 0; i < 4; ++i) std::memcpy(page_ptr(sc, k[i], rb), orig[(size_t) i].data(), rb);
            cudaFree(d_sel);
        }

        // 2. Duplicate keys across 4 verify rows never insert duplicate ways in the same set.
        {
            reset_tags(sc.c.tail_tags);
            std::vector<int32_t> sel_dup((size_t) 4 * kTop, 0);
            for (int r = 0; r < 4; ++r)
                for (int j = 0; j < 16; ++j) sel_dup[(size_t) r * kTop + j] = k[0];
            int32_t* d_sel = dev(sel_dup);
            sdsa_attend(d_q, ld_q, d_qpos, d_sel, 4, kHeads, kTop, scale, sc.c, kKeys, d_scr, d_out, st);
            ck(cudaStreamSynchronize(st), "tail cache dup check");
            const auto tags = host(sc.c.tail_tags, (size_t) kKvTailTagInts);
            expect(count_key(tags, base, k[0]) == 1 && count_key(tags, base, -1) == 3,
                   "tail cache: duplicate key across 4 rows occupies exactly 1 way");
            expect(((uint32_t) tags[(size_t) (kKvTailSlots + set)] & 1u) == 1u,
                   "tail cache: set state released after duplicate-key fill");
            cudaFree(d_sel);
        }

        // 3. Fifth colliding key on a full set evicts 1 way cleanly without corrupting the other 3 ways.
        {
            reset_tags(sc.c.tail_tags);
            const auto sel4 = make_sel({k[0], k[1], k[2], k[3]}, 1);
            const auto sel5 = make_sel({k[4]}, 1);
            int32_t* d_sel4 = dev(sel4);
            int32_t* d_sel5 = dev(sel5);
            // Repeat fill until all 4 ways hold k[0..3] (non-blocking CAS may defer a contending key to the next step).
            for (int pass = 0; pass < 4; ++pass)
                sdsa_attend(d_q, ld_q, d_qpos, d_sel4, 1, kHeads, kTop, scale, sc.c, kKeys, d_scr, d_out, st);
            ck(cudaStreamSynchronize(st), "tail cache prefill 4");
            const auto tags_before = host(sc.c.tail_tags, (size_t) kKvTailTagInts);
            const auto data_before = host(sc.c.tail_data + (size_t) base * rb, (size_t) kKvTailWays * rb);
            const int victim = (int) (((uint32_t) tags_before[(size_t) (kKvTailSlots + set)] >> 1) & 3u);

            sdsa_attend(d_q, ld_q, d_qpos, d_sel5, 1, kHeads, kTop, scale, sc.c, kKeys, d_scr, d_out, st);
            ck(cudaStreamSynchronize(st), "tail cache evict 5th");
            const auto tags_after = host(sc.c.tail_tags, (size_t) kKvTailTagInts);
            const auto data_after = host(sc.c.tail_data + (size_t) base * rb, (size_t) kKvTailWays * rb);
            expect(tags_after[(size_t) (base + victim)] == k[4], "tail cache: 5th key replaces RR victim way");
            expect(std::memcmp(data_after.data() + (size_t) victim * rb, orig[4].data(), rb) == 0,
                   "tail cache: 5th key row bytes match mapped page");
            bool others_ok = true;
            for (int w = 0; w < kKvTailWays; ++w) {
                if (w == victim) continue;
                if (tags_after[(size_t) (base + w)] != tags_before[(size_t) (base + w)] ||
                    std::memcmp(data_after.data() + (size_t) w * rb, data_before.data() + (size_t) w * rb, rb) != 0)
                    others_ok = false;
            }
            expect(others_ok, "tail cache: eviction leaves the other 3 ways intact");
            expect(((uint32_t) tags_after[(size_t) (kKvTailSlots + set)] & 1u) == 1u,
                   "tail cache: set state released after eviction");
            cudaFree(d_sel4);
            cudaFree(d_sel5);
        }

        // 4. Overwrite via kv_store invalidates only the matching way in the set, leaving the other 3 untouched.
        {
            reset_tags(sc.c.tail_tags);
            const auto sel4 = make_sel({k[0], k[1], k[2], k[3]}, 1);
            int32_t* d_sel4 = dev(sel4);
            for (int pass = 0; pass < 4; ++pass)
                sdsa_attend(d_q, ld_q, d_qpos, d_sel4, 1, kHeads, kTop, scale, sc.c, kKeys, d_scr, d_out, st);
            ck(cudaStreamSynchronize(st), "tail cache prefill before store");
            const auto tags_before = host(sc.c.tail_tags, (size_t) kKvTailTagInts);
            const auto data_before = host(sc.c.tail_data + (size_t) base * rb, (size_t) kKvTailWays * rb);
            int way_k1 = -1;
            for (int w = 0; w < kKvTailWays; ++w)
                if (tags_before[(size_t) (base + w)] == k[1]) way_k1 = w;
            expect(way_k1 >= 0, "tail cache: k[1] cached before overwrite");

            // Overwrite k[1] with row 5 values.
            kv_store(d_k + 5 * kSdsaHeadDim, d_v + 5 * kSdsaHeadDim, kSdsaHeadDim, d_pos_all + 1, 1, sc.c, st);
            ck(cudaStreamSynchronize(st), "tail cache overwrite k[1]");
            const auto tags_inv = host(sc.c.tail_tags, (size_t) kKvTailTagInts);
            const auto data_inv = host(sc.c.tail_data + (size_t) base * rb, (size_t) kKvTailWays * rb);
            bool inv_ok = way_k1 >= 0 && tags_inv[(size_t) (base + way_k1)] == -1;
            for (int w = 0; w < kKvTailWays; ++w) {
                if (w == way_k1) continue;
                if (tags_inv[(size_t) (base + w)] != tags_before[(size_t) (base + w)] ||
                    std::memcmp(data_inv.data() + (size_t) w * rb, data_before.data() + (size_t) w * rb, rb) != 0)
                    inv_ok = false;
            }
            expect(inv_ok, "tail cache: kv_store invalidates only the matching way");

            // Attending again must refill k[1] into the invalidated way and match the updated mapped page bit-for-bit.
            sdsa_attend(d_q, ld_q, d_qpos, d_sel4, 1, kHeads, kTop, scale, ref_cache, kKeys, d_scr, d_ref, st);
            sdsa_attend(d_q, ld_q, d_qpos, d_sel4, 1, kHeads, kTop, scale, sc.c, kKeys, d_scr, d_out, st);
            ck(cudaStreamSynchronize(st), "tail cache post-overwrite attend");
            expect(host(d_out, (size_t) ld_q) == host(d_ref, (size_t) ld_q),
                   "tail cache: post-overwrite attend reads updated k[1]");
            const auto tags_refill = host(sc.c.tail_tags, (size_t) kKvTailTagInts);
            const auto data_refill = host(sc.c.tail_data + (size_t) base * rb, (size_t) kKvTailWays * rb);
            expect(way_k1 >= 0 && tags_refill[(size_t) (base + way_k1)] == k[1] &&
                       std::memcmp(data_refill.data() + (size_t) way_k1 * rb, page_ptr(sc, k[1], rb), rb) == 0,
                   "tail cache: invalidated way refilled cleanly with updated bytes");
            cudaFree(d_sel4);
        }

        cudaFree(sc.c.tail_data);
        cudaFree(sc.c.tail_tags);
    }

    for (void* p : {(void*) d_q, (void*) d_k, (void*) d_v, (void*) d_pos_all, (void*) d_qpos, d_scr, (void*) d_out,
                    (void*) d_ref})
        cudaFree(p);
}

void test_idx_scores_segs_parity(cudaStream_t st) {
    constexpr int kH = 4, kTop = 2048, kN = 7;
    const int64_t n_keys = 4096;
    auto kw0 = rnd((size_t) n_keys * (kIdxDim + kH), -2.f, 2.f, 701);
    auto kw1 = rnd((size_t) n_keys * (kIdxDim + kH), -2.f, 2.f, 702);
    auto q_raw = rnd((size_t) kN * kH * kIdxDim, -2.f, 2.f, 703);
    auto kw_q = rnd((size_t) kN * (kIdxDim + kH), -2.f, 2.f, 704);
    auto kn = rnd(kIdxDim, 0.5f, 1.5f, 705);
    auto kb = rnd(kIdxDim, -0.2f, 0.2f, 706);
    std::vector<int32_t> kpos((size_t) n_keys);
    std::iota(kpos.begin(), kpos.end(), 0);
    // Seg 0: rows 0..4 (splits into 4+1 SdsaSegs); Seg 1: rows 5..6 (one 2-row SdsaSeg). Include <=kTop row.
    const std::vector<int32_t> qpos = {3500, 3501, 1500, 3503, 3504, 2900, 2901};

    float* d_kw0 = dev(kw0); float* d_kw1 = dev(kw1);
    float* d_q = dev(q_raw); float* d_kwq = dev(kw_q);
    float* d_kn = dev(kn); float* d_kb = dev(kb);
    int32_t* d_kpos = dev(kpos); int32_t* d_qpos = dev(qpos);
    float* d_qf_ref = zeros<float>((size_t) kN * kH * kIdxDim);
    float* d_qw_ref = zeros<float>((size_t) kN * kH);
    float* d_qf_bat = zeros<float>((size_t) kN * kH * kIdxDim);
    float* d_qw_bat = zeros<float>((size_t) kN * kH);
    float* d_sc_ref = zeros<float>((size_t) kN * n_keys);
    float* d_sc_bat = zeros<float>((size_t) kN * n_keys);

    for (int64_t cs : {int64_t(0), int64_t(720)}) {
        const size_t stride = (size_t) (cs ? cs : kIdxRowBytes);
        SdsaCache r0{}, r1{}, b0{}, b1{};
        for (SdsaCache* c : {&r0, &r1, &b0, &b1}) {
            c->fmt = KvFmt::Fp8; c->cs = cs; c->idx = zeros<uint8_t>((size_t) n_keys * stride);
        }
        idx_prepare(nullptr, d_kw0, kIdxDim + kH, d_kn, d_kb, 1e-6f, d_kpos, (int) n_keys, 0, 0.04419417f, r0, nullptr, nullptr, st);
        idx_prepare(nullptr, d_kw1, kIdxDim + kH, d_kn, d_kb, 1e-6f, d_kpos, (int) n_keys, 0, 0.04419417f, r1, nullptr, nullptr, st);
        idx_prepare(nullptr, d_kw0, kIdxDim + kH, d_kn, d_kb, 1e-6f, d_kpos, (int) n_keys, 0, 0.04419417f, b0, nullptr, nullptr, st);
        idx_prepare(nullptr, d_kw1, kIdxDim + kH, d_kn, d_kb, 1e-6f, d_kpos, (int) n_keys, 0, 0.04419417f, b1, nullptr, nullptr, st);

        // Reference: separate per-segment idx_prepare + idx_scores.
        idx_prepare(d_q, d_kwq, kIdxDim + kH, d_kn, d_kb, 1e-6f, d_qpos, 5, kH, 0.04419417f, r0, d_qf_ref, d_qw_ref, st);
        idx_prepare(d_q + 5 * kH * kIdxDim, d_kwq + 5 * (kIdxDim + kH), kIdxDim + kH, d_kn, d_kb, 1e-6f, d_qpos + 5, 2,
                    kH, 0.04419417f, r1, d_qf_ref + 5 * kH * kIdxDim, d_qw_ref + 5 * kH, st);

        // Fused: single idx_prepare(row_kv) + single idx_scores_segs.
        std::vector<KvRows> rkv(kN);
        for (int r = 0; r < 5; ++r) rkv[(size_t) r] = b0.rows();
        for (int r = 5; r < kN; ++r) rkv[(size_t) r] = b1.rows();
        KvRows* d_rkv = dev(rkv);
        idx_prepare(d_q, d_kwq, kIdxDim + kH, d_kn, d_kb, 1e-6f, d_qpos, kN, kH, 0.04419417f, b0, d_qf_bat, d_qw_bat, st, d_rkv);

        ck(cudaMemsetAsync(d_sc_ref, 0, (size_t) kN * n_keys * sizeof(float), st), "memset sc_ref");
        ck(cudaMemsetAsync(d_sc_bat, 0, (size_t) kN * n_keys * sizeof(float), st), "memset sc_bat");
        idx_scores(d_qf_ref, d_qw_ref, d_qpos, 5, kH, kTop, r0, n_keys, d_sc_ref, n_keys, st);
        idx_scores(d_qf_ref + 5 * kH * kIdxDim, d_qw_ref + 5 * kH, d_qpos + 5, 2, kH, kTop, r1, n_keys,
                   d_sc_ref + 5 * n_keys, n_keys, st);
        const std::vector<SdsaSeg> segs = {{b0.idx, 0, 4}, {b0.idx, 4, 1}, {b1.idx, 5, 2}};
        SdsaSeg* d_segs = dev(segs);
        idx_scores_segs(d_qf_bat, d_qw_bat, d_qpos, d_segs, (int) segs.size(), kH, kTop, b0, n_keys, d_sc_bat, n_keys, st);
        ck(cudaStreamSynchronize(st), "idx_scores_segs sync");

        const auto h_ref = host(d_sc_ref, (size_t) kN * n_keys);
        const auto h_bat = host(d_sc_bat, (size_t) kN * n_keys);
        bool sc_eq = true;
        for (int r = 0; r < kN; ++r) {
            if (qpos[(size_t) r] + 1 <= kTop) continue;
            for (int64_t k = 0; k <= qpos[(size_t) r]; ++k)
                if (h_bat[(size_t) r * n_keys + k] != h_ref[(size_t) r * n_keys + k]) sc_eq = false;
        }
        char msg[128];
        std::snprintf(msg, sizeof(msg), "idx_prepare(row_kv) + idx_scores_segs (cs=%lld) bit-exact", (long long) cs);
        expect(host(b0.idx, (size_t) n_keys * stride) == host(r0.idx, (size_t) n_keys * stride) &&
                   host(b1.idx, (size_t) n_keys * stride) == host(r1.idx, (size_t) n_keys * stride) &&
                   host(d_qf_bat, (size_t) kN * kH * kIdxDim) == host(d_qf_ref, (size_t) kN * kH * kIdxDim) &&
                   host(d_qw_bat, (size_t) kN * kH) == host(d_qw_ref, (size_t) kN * kH) && sc_eq,
               msg);

        cudaFree(d_rkv); cudaFree(d_segs);
        for (SdsaCache* c : {&r0, &r1, &b0, &b1}) cudaFree(c->idx);
    }

    for (void* p : {(void*) d_kw0, (void*) d_kw1, (void*) d_q, (void*) d_kwq, (void*) d_kn, (void*) d_kb,
                    (void*) d_kpos, (void*) d_qpos, (void*) d_qf_ref, (void*) d_qw_ref, (void*) d_qf_bat,
                    (void*) d_qw_bat, (void*) d_sc_ref, (void*) d_sc_bat})
        cudaFree(p);
}
