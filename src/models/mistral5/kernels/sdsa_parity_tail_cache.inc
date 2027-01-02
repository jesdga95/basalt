// src/models/mistral5/kernels/sdsa_parity_tail_cache.inc - tests for the 4-way set-associative host-VMM KV VRAM cache.
// Included inside sdsa_parity.cpp's anonymous namespace.

static int host_kv_tail_set(int key) {
    return (int) ((((uint32_t) key * 2654435761u) >> 20) & (uint32_t) (kKvTailSets - 1));
}

void test_tail_cache_4way(cudaStream_t st, int heads) {
    static_assert(kKvTailSets == 4096 && kKvTailWays == 4 && kKvTailSlots == 16384);
    static_assert(kKvTailTagInts == kKvTailSlots + kKvTailSets);
    static_assert(kv_tail_data_bytes(KvFmt::Fp8) == ((16384ull * 528ull + 255ull) & ~255ull));
    static_assert(kv_tail_data_bytes(KvFmt::Nvfp4) == 16384ull * 288ull);
    static_assert(kv_tail_data_bytes(KvFmt::Bf16) == ((16384ull * 1024ull + 255ull) & ~255ull));
    static_assert(kv_tail_tag_bytes() == ((20480ull * 4ull + 255ull) & ~255ull));
    static_assert(8ull * kv_tail_layer_bytes(KvFmt::Fp8) + kv_tail_layer_bytes(KvFmt::Bf16) ==
                  8ull * (kv_tail_data_bytes(KvFmt::Fp8) + kv_tail_tag_bytes()) +
                      (kv_tail_data_bytes(KvFmt::Bf16) + kv_tail_tag_bytes()));
    static_assert((int32_t) ((1 << 20) - 1) >= 0 && (int32_t) ((1 << 20) + kKvTailSets - 1) >= 0);

    const int kHeads = heads;
    constexpr int kTop = 64;
    const float scale = 1.0f / std::sqrt((float) kSdsaHeadDim);
    const int64_t ld_q = (int64_t) kHeads * kSdsaHeadDim;

    // Verify Fibonacci shift spreads stride-4096 keys across distinct sets, then find 5 distinct colliding keys.
    expect(host_kv_tail_set(17) != host_kv_tail_set(17 + kKvTailSets) ||
               host_kv_tail_set(17) != host_kv_tail_set(17 + 2 * kKvTailSets),
           "tail cache: Fibonacci shift spreads stride-4096 keys");
    std::vector<std::vector<int>> buckets((size_t) kKvTailSets);
    int k[5] = {};
    int set = -1;
    for (int cand = 1; set < 0 && cand <= 6 * kKvTailSets; ++cand) {
        const int s = host_kv_tail_set(cand);
        if (s == host_kv_tail_set(0)) continue;
        auto& b = buckets[(size_t) s];
        b.push_back(cand);
        if (b.size() == 5) {
            set = s;
            for (int i = 0; i < 5; ++i) k[i] = b[(size_t) i];
        }
    }
    expect(set >= 0 && set != host_kv_tail_set(0), "tail cache: found 5 distinct colliding keys distinct from key 0");
    for (int i = 1; i < 5; ++i) expect(host_kv_tail_set(k[i]) == set, "tail cache: test keys collide on same set");
    const int kKeys = std::max(21, k[4] + 1);
    const int base = set * kKvTailWays;
    expect(host_kv_tail_set((1 << 20) - 1) >= 0 && host_kv_tail_set((1 << 20) - 1) < kKvTailSets &&
               host_kv_tail_set((1 << 20) + 4096) >= 0 && host_kv_tail_set((1 << 20) + 4096) < kKvTailSets,
           "tail cache: 1M+ keys hash cleanly into [0, kKvTailSets)");

    auto q_in = rnd((size_t) 4 * ld_q, -1.0f, 1.0f, 901);
    auto k_rows = rnd(20 * kSdsaHeadDim, -2.0f, 2.0f, 902);
    auto v_rows = rnd(20 * kSdsaHeadDim, -2.0f, 2.0f, 903);
    float* d_q = dev(q_in);
    float* d_k = dev(k_rows);
    float* d_v = dev(v_rows);
    int32_t* d_pos_all = dev(std::vector<int32_t>{k[0], k[1], k[2], k[3], k[4]});
    std::vector<int32_t> seq_pos(20);
    std::iota(seq_pos.begin(), seq_pos.end(), 0);
    int32_t* d_pos_seq = dev(seq_pos);
    int32_t* d_qpos = dev(std::vector<int32_t>(4, kKeys - 1));
    int32_t* d_qpos_short = dev(std::vector<int32_t>(4, 19));
    int32_t* d_sel_poison = dev(std::vector<int32_t>((size_t) 4 * kTop, -999));
    void* d_scr = zeros<uint8_t>(attn_scratch_bytes(4, kHeads, kTop, kKeys));
    float* d_out = zeros<float>((size_t) 4 * ld_q);
    float* d_ref = zeros<float>((size_t) 4 * ld_q);

    auto reset_tags = [&](int32_t* d_tags) {
        ck(cudaMemsetAsync(d_tags, 0xff, (size_t) kKvTailTagInts * sizeof(int32_t), st), "reset tail tags");
    };
    auto count_key = [](const std::vector<int32_t>& tags, int b, int key) {
        int c = 0;
        for (int w = 0; w < kKvTailWays; ++w) c += tags[(size_t) (b + w)] == key;
        return c;
    };
    auto make_sel = [&](const std::vector<int>& keys, int rows) {
        std::vector<int32_t> s((size_t) rows * kTop, 0);
        for (int r = 0; r < rows; ++r) {
            int j = 0;
            for (int key : keys) s[(size_t) r * kTop + j++] = key;
        }
        return s;
    };

    for (KvFmt fmt : {KvFmt::Fp8, KvFmt::Int8, KvFmt::Bf16, KvFmt::Nvfp4}) {
        const size_t rb = kv_row_bytes(fmt);
        uint8_t* d_kv = zeros<uint8_t>((size_t) kKeys * rb);
        SdsaCache c{};
        c.kv = d_kv;
        c.fmt = fmt;
        c.cs = (int64_t) rb;
        c.tail_data = zeros<uint8_t>((size_t) kKvTailSlots * rb);
        c.tail_tags = zeros<int32_t>((size_t) kKvTailTagInts);
        reset_tags(c.tail_tags);

        kv_store(d_k, d_v, kSdsaHeadDim, d_pos_all, 5, c, st);
        ck(cudaStreamSynchronize(st), "tail cache kv_store");
        std::vector<std::vector<uint8_t>> orig(5, std::vector<uint8_t>(rb));
        for (int i = 0; i < 5; ++i)
            ck(cudaMemcpy(orig[(size_t) i].data(), d_kv + (size_t) k[i] * rb, rb, cudaMemcpyDeviceToHost), "save kv row");

        SdsaCache ref_c = c;
        ref_c.tail_data = nullptr;
        ref_c.tail_tags = nullptr;

        // 1. Four distinct colliding keys all hit in the same 4-way set with zero evictions (n > top_k).
        {
            const auto sel4 = make_sel({k[0], k[1], k[2], k[3]}, 1);
            int32_t* d_sel = dev(sel4);
            sdsa_attend(d_q, ld_q, d_qpos, d_sel, 1, kHeads, kTop, scale, ref_c, kKeys, d_scr, d_ref, st);
            for (int pass = 0; pass < 4; ++pass)
                sdsa_attend(d_q, ld_q, d_qpos, d_sel, 1, kHeads, kTop, scale, c, kKeys, d_scr, d_out, st);
            ck(cudaStreamSynchronize(st), "tail cache 4-way fill");

            const auto tags = host(c.tail_tags, (size_t) kKvTailTagInts);
            const auto data = host(c.tail_data + (size_t) base * rb, (size_t) kKvTailWays * rb);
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

            // Corrupt backing rows for k[0..3]; a second attend must still match ref bit-for-bit via tail_row_ptr hits.
            for (int i = 0; i < 4; ++i)
                ck(cudaMemsetAsync(d_kv + (size_t) k[i] * rb, 0x55, rb, st), "corrupt kv row");
            sdsa_attend(d_q, ld_q, d_qpos, d_sel, 1, kHeads, kTop, scale, c, kKeys, d_scr, d_out, st);
            ck(cudaStreamSynchronize(st), "tail cache 4-way hit check");
            expect(host(d_out, (size_t) ld_q) == host(d_ref, (size_t) ld_q),
                   "tail cache: 4 colliding keys hit via int4 tag load without reading backing KV");
            for (int i = 0; i < 4; ++i)
                ck(cudaMemcpyAsync(d_kv + (size_t) k[i] * rb, orig[(size_t) i].data(), rb, cudaMemcpyHostToDevice, st), "restore kv row");
            ck(cudaStreamSynchronize(st), "restore sync");
            cudaFree(d_sel);
        }

        // 2. Duplicate keys across 4 verify rows never insert duplicate ways in the same set.
        {
            reset_tags(c.tail_tags);
            std::vector<int32_t> sel_dup((size_t) 4 * kTop, 0);
            for (int r = 0; r < 4; ++r)
                for (int j = 0; j < 16; ++j) sel_dup[(size_t) r * kTop + j] = k[0];
            int32_t* d_sel = dev(sel_dup);
            sdsa_attend(d_q, ld_q, d_qpos, d_sel, 4, kHeads, kTop, scale, c, kKeys, d_scr, d_out, st);
            ck(cudaStreamSynchronize(st), "tail cache dup check");
            const auto tags = host(c.tail_tags, (size_t) kKvTailTagInts);
            expect(count_key(tags, base, k[0]) == 1 && count_key(tags, base, -1) == 3,
                   "tail cache: duplicate key across 4 rows occupies exactly 1 way");
            expect(((uint32_t) tags[(size_t) (kKvTailSlots + set)] & 1u) == 1u,
                   "tail cache: set state released after duplicate-key fill");
            cudaFree(d_sel);
        }

        // 3. Fifth colliding key on a full set evicts 1 way cleanly without corrupting the other 3 ways.
        {
            reset_tags(c.tail_tags);
            const auto sel4 = make_sel({k[0], k[1], k[2], k[3]}, 1);
            const auto sel5 = make_sel({k[4]}, 1);
            int32_t* d_sel4 = dev(sel4);
            int32_t* d_sel5 = dev(sel5);
            for (int pass = 0; pass < 4; ++pass)
                sdsa_attend(d_q, ld_q, d_qpos, d_sel4, 1, kHeads, kTop, scale, c, kKeys, d_scr, d_out, st);
            ck(cudaStreamSynchronize(st), "tail cache prefill 4");
            const auto tags_before = host(c.tail_tags, (size_t) kKvTailTagInts);
            const auto data_before = host(c.tail_data + (size_t) base * rb, (size_t) kKvTailWays * rb);
            const int victim = (int) (((uint32_t) tags_before[(size_t) (kKvTailSlots + set)] >> 1) & 3u);

            sdsa_attend(d_q, ld_q, d_qpos, d_sel5, 1, kHeads, kTop, scale, c, kKeys, d_scr, d_out, st);
            ck(cudaStreamSynchronize(st), "tail cache evict 5th");
            const auto tags_after = host(c.tail_tags, (size_t) kKvTailTagInts);
            const auto data_after = host(c.tail_data + (size_t) base * rb, (size_t) kKvTailWays * rb);
            expect(tags_after[(size_t) (base + victim)] == k[4], "tail cache: 5th key replaces RR victim way");
            expect((((uint32_t) tags_after[(size_t) (kKvTailSlots + set)] >> 1) & 3u) == (uint32_t) ((victim + 1) & 3),
                   "tail cache: RR victim advances after eviction");
            expect(std::memcmp(data_after.data() + (size_t) victim * rb, orig[4].data(), rb) == 0,
                   "tail cache: 5th key row bytes match backing KV");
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
            reset_tags(c.tail_tags);
            const auto sel4 = make_sel({k[0], k[1], k[2], k[3]}, 1);
            int32_t* d_sel4 = dev(sel4);
            for (int pass = 0; pass < 4; ++pass)
                sdsa_attend(d_q, ld_q, d_qpos, d_sel4, 1, kHeads, kTop, scale, c, kKeys, d_scr, d_out, st);
            ck(cudaStreamSynchronize(st), "tail cache prefill before store");
            const auto tags_before = host(c.tail_tags, (size_t) kKvTailTagInts);
            const auto data_before = host(c.tail_data + (size_t) base * rb, (size_t) kKvTailWays * rb);
            int way_k1 = -1;
            for (int w = 0; w < kKvTailWays; ++w)
                if (tags_before[(size_t) (base + w)] == k[1]) way_k1 = w;
            expect(way_k1 >= 0, "tail cache: k[1] cached before overwrite");

            kv_store(d_k + 5 * kSdsaHeadDim, d_v + 5 * kSdsaHeadDim, kSdsaHeadDim, d_pos_all + 1, 1, c, st);
            ck(cudaStreamSynchronize(st), "tail cache overwrite k[1]");
            const auto tags_inv = host(c.tail_tags, (size_t) kKvTailTagInts);
            const auto data_inv = host(c.tail_data + (size_t) base * rb, (size_t) kKvTailWays * rb);
            bool inv_ok = way_k1 >= 0 && tags_inv[(size_t) (base + way_k1)] == -1;
            for (int w = 0; w < kKvTailWays; ++w) {
                if (w == way_k1) continue;
                if (tags_inv[(size_t) (base + w)] != tags_before[(size_t) (base + w)] ||
                    std::memcmp(data_inv.data() + (size_t) w * rb, data_before.data() + (size_t) w * rb, rb) != 0)
                    inv_ok = false;
            }
            expect(inv_ok, "tail cache: kv_store invalidates only the matching way");

            sdsa_attend(d_q, ld_q, d_qpos, d_sel4, 1, kHeads, kTop, scale, ref_c, kKeys, d_scr, d_ref, st);
            sdsa_attend(d_q, ld_q, d_qpos, d_sel4, 1, kHeads, kTop, scale, c, kKeys, d_scr, d_out, st);
            ck(cudaStreamSynchronize(st), "tail cache post-overwrite attend");
            expect(host(d_out, (size_t) ld_q) == host(d_ref, (size_t) ld_q),
                   "tail cache: post-overwrite attend reads updated k[1]");
            std::vector<uint8_t> updated_k1(rb);
            ck(cudaMemcpy(updated_k1.data(), d_kv + (size_t) k[1] * rb, rb, cudaMemcpyDeviceToHost), "read updated k[1]");
            const auto tags_refill = host(c.tail_tags, (size_t) kKvTailTagInts);
            const auto data_refill = host(c.tail_data + (size_t) base * rb, (size_t) kKvTailWays * rb);
            expect(way_k1 >= 0 && tags_refill[(size_t) (base + way_k1)] == k[1] &&
                       std::memcmp(data_refill.data() + (size_t) way_k1 * rb, updated_k1.data(), rb) == 0,
                   "tail cache: invalidated way refilled cleanly with updated bytes");
            cudaFree(d_sel4);
        }

        // 5. Short context (n <= top_k) ignores sel, caches rows 0..n-1, and matches ref bit-for-bit even after backing corruption.
        {
            reset_tags(c.tail_tags);
            kv_store(d_k, d_v, kSdsaHeadDim, d_pos_seq, 20, c, st);
            sdsa_attend(d_q, ld_q, d_qpos_short, d_sel_poison, 4, kHeads, kTop, scale, ref_c, 20, d_scr, d_ref, st);
            for (int pass = 0; pass < 4; ++pass)
                sdsa_attend(d_q, ld_q, d_qpos_short, d_sel_poison, 4, kHeads, kTop, scale, c, 20, d_scr, d_out, st);
            ck(cudaStreamSynchronize(st), "tail cache n<=top_k fill");
            expect(host(d_out, (size_t) 4 * ld_q) == host(d_ref, (size_t) 4 * ld_q),
                   "tail cache: n <= top_k matches uncached reference bit-for-bit");

            ck(cudaMemsetAsync(d_kv, 0x55, (size_t) 20 * rb, st), "corrupt short backing kv");
            sdsa_attend(d_q, ld_q, d_qpos_short, d_sel_poison, 4, kHeads, kTop, scale, c, 20, d_scr, d_out, st);
            ck(cudaStreamSynchronize(st), "tail cache n<=top_k hit check");
            expect(host(d_out, (size_t) 4 * ld_q) == host(d_ref, (size_t) 4 * ld_q),
                   "tail cache: n <= top_k hits cached rows without reading backing KV");
        }

        // 6. Batched row_kv + per-row tail tables: mixed long (n > top_k), short (n <= top_k), and null-tail row.
        {
            uint8_t* d_kv_b = zeros<uint8_t>((size_t) 24 * rb);
            uint8_t* d_td_b = zeros<uint8_t>((size_t) kKvTailSlots * rb);
            int32_t* d_tt_b = zeros<int32_t>((size_t) kKvTailTagInts);
            reset_tags(c.tail_tags);
            reset_tags(d_tt_b);
            SdsaCache cb{};
            cb.kv = d_kv_b;
            cb.fmt = fmt;
            cb.cs = (int64_t) rb;
            cb.tail_data = d_td_b;
            cb.tail_tags = d_tt_b;
            kv_store(d_k, d_v, kSdsaHeadDim, d_pos_all, 5, c, st);
            kv_store(d_k, d_v, kSdsaHeadDim, d_pos_seq, 20, cb, st);

            // Rows 0..1 use session A (long, n > top_k), row 2 uses session B (short, n <= top_k), row 3 uses session B with null tail.
            int32_t* d_pos_mix = dev(std::vector<int32_t>{kKeys - 1, kKeys - 1, 19, 19});
            std::vector<int32_t> sel_mix((size_t) 4 * kTop, -999);
            for (int r = 0; r < 2; ++r) {
                sel_mix[(size_t) r * kTop + 0] = k[0];
                sel_mix[(size_t) r * kTop + 1] = k[1];
                sel_mix[(size_t) r * kTop + 2] = k[2];
                sel_mix[(size_t) r * kTop + 3] = k[3];
                for (int j = 4; j < kTop; ++j) sel_mix[(size_t) r * kTop + j] = k[0];
            }
            int32_t* d_sel_mix = dev(sel_mix);
            const uint8_t* h_rkv[4] = {d_kv, d_kv, d_kv_b, d_kv_b};
            const uint8_t* h_rtd[4] = {c.tail_data, c.tail_data, d_td_b, nullptr};
            int32_t* h_rtt[4] = {c.tail_tags, c.tail_tags, d_tt_b, nullptr};
            const uint8_t** d_rkv = dev(std::vector<const uint8_t*>(h_rkv, h_rkv + 4));
            const uint8_t** d_rtd = dev(std::vector<const uint8_t*>(h_rtd, h_rtd + 4));
            int32_t** d_rtt = dev(std::vector<int32_t*>(h_rtt, h_rtt + 4));

            sdsa_attend(d_q, ld_q, d_pos_mix, d_sel_mix, 4, kHeads, kTop, scale, ref_c, kKeys, d_scr, d_ref, st, d_rkv);
            for (int pass = 0; pass < 4; ++pass)
                sdsa_attend(d_q, ld_q, d_pos_mix, d_sel_mix, 4, kHeads, kTop, scale, c, kKeys, d_scr, d_out, st, d_rkv,
                            d_rtd, d_rtt);
            ck(cudaStreamSynchronize(st), "tail cache batched fill");
            expect(host(d_out, (size_t) 4 * ld_q) == host(d_ref, (size_t) 4 * ld_q),
                   "tail cache: batched mixed row_kv + row_tail matches uncached reference bit-for-bit");

            // Corrupt backing rows of session A (k[0..3]) and verify rows 0..1 still hit via session A's cache.
            for (int i = 0; i < 4; ++i)
                ck(cudaMemsetAsync(d_kv + (size_t) k[i] * rb, 0x55, rb, st), "corrupt session A kv");
            sdsa_attend(d_q, ld_q, d_pos_mix, d_sel_mix, 4, kHeads, kTop, scale, c, kKeys, d_scr, d_out, st, d_rkv,
                        d_rtd, d_rtt);
            ck(cudaStreamSynchronize(st), "tail cache batched hit check");
            expect(host(d_out, (size_t) 4 * ld_q) == host(d_ref, (size_t) 4 * ld_q),
                   "tail cache: batched rows hit per-row caches without reading corrupted backing KV");

            for (void* p : {(void*) d_kv_b, (void*) d_td_b, (void*) d_tt_b, (void*) d_pos_mix, (void*) d_sel_mix,
                            (void*) d_rkv, (void*) d_rtd, (void*) d_rtt})
                cudaFree(p);
        }

        // 7. sdsa_store_batch invalidates only the matching per-row tail way across sessions (and handles null entries).
        {
            constexpr int kIdxH = 4, kIdxK = kIdxDim + kIdxH, kStoreLd = 2 * kSdsaHeadDim;
            constexpr int kKeyB = 7;
            const int set_b = host_kv_tail_set(kKeyB);
            const int base_b = set_b * kKvTailWays;

            uint8_t* d_kv_b = zeros<uint8_t>((size_t) 24 * rb);
            uint8_t* d_kv_c = zeros<uint8_t>((size_t) kKeys * rb);
            uint8_t* d_td_b = zeros<uint8_t>((size_t) kKvTailSlots * rb);
            int32_t* d_tt_b = zeros<int32_t>((size_t) kKvTailTagInts);
            uint8_t* d_td_c = zeros<uint8_t>((size_t) kKvTailSlots * rb);
            int32_t* d_tt_c = zeros<int32_t>((size_t) kKvTailTagInts);
            uint8_t* d_idx_a = zeros<uint8_t>((size_t) kKeys * kIdxRowBytes);
            uint8_t* d_idx_b = zeros<uint8_t>((size_t) 24 * kIdxRowBytes);
            uint8_t* d_idx_c = zeros<uint8_t>((size_t) kKeys * kIdxRowBytes);
            reset_tags(c.tail_tags);
            reset_tags(d_tt_b);
            reset_tags(d_tt_c);

            SdsaCache cb{d_kv_b, d_idx_b, fmt, (int64_t) rb, kIdxRowBytes, d_td_b, d_tt_b};
            SdsaCache cc{d_kv_c, d_idx_c, fmt, (int64_t) rb, kIdxRowBytes, d_td_c, d_tt_c};
            kv_store(d_k, d_v, kSdsaHeadDim, d_pos_all, 5, c, st);
            kv_store(d_k, d_v, kSdsaHeadDim, d_pos_seq, 20, cb, st);
            kv_store(d_k, d_v, kSdsaHeadDim, d_pos_all, 5, cc, st);

            // Populate caches for A (k[0..3]), B (0..19), and C (k[0..3]) via batched sdsa_attend.
            int32_t* d_pos_att = dev(std::vector<int32_t>{kKeys - 1, 19, kKeys - 1});
            std::vector<int32_t> sel_att((size_t) 3 * kTop, -999);
            for (int r : {0, 2}) {
                sel_att[(size_t) r * kTop + 0] = k[0];
                sel_att[(size_t) r * kTop + 1] = k[1];
                sel_att[(size_t) r * kTop + 2] = k[2];
                sel_att[(size_t) r * kTop + 3] = k[3];
                for (int j = 4; j < kTop; ++j) sel_att[(size_t) r * kTop + j] = k[0];
            }
            int32_t* d_sel_att = dev(sel_att);
            const uint8_t* h_akv[3] = {d_kv, d_kv_b, d_kv_c};
            const uint8_t* h_atd[3] = {c.tail_data, d_td_b, d_td_c};
            int32_t* h_att[3] = {c.tail_tags, d_tt_b, d_tt_c};
            const uint8_t** d_akv = dev(std::vector<const uint8_t*>(h_akv, h_akv + 3));
            const uint8_t** d_atd = dev(std::vector<const uint8_t*>(h_atd, h_atd + 3));
            int32_t** d_att = dev(std::vector<int32_t*>(h_att, h_att + 3));
            for (int pass = 0; pass < 4; ++pass)
                sdsa_attend(d_q, ld_q, d_pos_att, d_sel_att, 3, kHeads, kTop, scale, c, kKeys, d_scr, d_out, st, d_akv,
                            d_atd, d_att);
            ck(cudaStreamSynchronize(st), "tail cache store_batch prefill");

            const auto ta_before = host(c.tail_tags, (size_t) kKvTailTagInts);
            const auto da_before = host(c.tail_data + (size_t) base * rb, (size_t) kKvTailWays * rb);
            const auto tb_before = host(d_tt_b, (size_t) kKvTailTagInts);
            const auto tc_before = host(d_tt_c, (size_t) kKvTailTagInts);
            int way_a0 = -1, way_a1 = -1, way_b = -1, way_c = -1;
            for (int w = 0; w < kKvTailWays; ++w) {
                if (ta_before[(size_t) (base + w)] == k[0]) way_a0 = w;
                if (ta_before[(size_t) (base + w)] == k[1]) way_a1 = w;
                if (tb_before[(size_t) (base_b + w)] == kKeyB) way_b = w;
                if (tc_before[(size_t) (base + w)] == k[2]) way_c = w;
            }
            expect(way_a0 >= 0 && way_a1 >= 0 && way_b >= 0 && way_c >= 0,
                   "tail cache: store_batch keys cached before overwrite");

            std::vector<uint8_t> old_a0(rb), old_a1(rb), old_b(rb);
            ck(cudaMemcpy(old_a0.data(), d_kv + (size_t) k[0] * rb, rb, cudaMemcpyDeviceToHost), "save old A@k[0]");
            ck(cudaMemcpy(old_a1.data(), d_kv + (size_t) k[1] * rb, rb, cudaMemcpyDeviceToHost), "save old A@k[1]");
            ck(cudaMemcpy(old_b.data(), d_kv_b + (size_t) kKeyB * rb, rb, cudaMemcpyDeviceToHost), "save old B@kKeyB");

            // Overwrite colliding A@k[0] and A@k[1] (same session & set), B@7, and C@k[2] (null tail tags) in one call.
            float* d_new_kv = dev(rnd((size_t) 4 * kStoreLd, -2.5f, 2.5f, 955));
            float* d_iq = dev(rnd((size_t) 4 * kIdxH * kIdxDim, -1.0f, 1.0f, 956));
            float* d_kw = dev(rnd((size_t) 4 * kIdxK, -1.0f, 1.0f, 957));
            float* d_kn = dev(rnd(kIdxDim, 0.5f, 1.5f, 958));
            float* d_kb = dev(rnd(kIdxDim, -0.1f, 0.1f, 959));
            float* d_qf = zeros<float>((size_t) 4 * kIdxH * kIdxDim);
            float* d_qw = zeros<float>((size_t) 4 * kIdxH);
            int32_t* d_pos_st = dev(std::vector<int32_t>{k[0], k[1], kKeyB, k[2]});
            uint8_t* h_skv[4] = {d_kv, d_kv, d_kv_b, d_kv_c};
            uint8_t* h_sidx[4] = {d_idx_a, d_idx_a, d_idx_b, d_idx_c};
            int32_t* h_stt[4] = {c.tail_tags, c.tail_tags, d_tt_b, nullptr};
            uint8_t** d_skv = dev(std::vector<uint8_t*>(h_skv, h_skv + 4));
            uint8_t** d_sidx = dev(std::vector<uint8_t*>(h_sidx, h_sidx + 4));
            int32_t** d_stt = dev(std::vector<int32_t*>(h_stt, h_stt + 4));
            SdsaCache st_layout{nullptr, nullptr, fmt, (int64_t) rb, kIdxRowBytes};

            sdsa_store_batch(d_new_kv, kStoreLd, d_iq, d_kw, kIdxK, d_kn, d_kb, 1e-6f, d_pos_st, 4, kIdxH, 0.125f,
                             st_layout, d_skv, d_sidx, d_qf, d_qw, st, d_stt);
            ck(cudaStreamSynchronize(st), "tail cache sdsa_store_batch overwrite");

            std::vector<uint8_t> new_a0(rb), new_a1(rb), new_b(rb);
            ck(cudaMemcpy(new_a0.data(), d_kv + (size_t) k[0] * rb, rb, cudaMemcpyDeviceToHost), "read new A@k[0]");
            ck(cudaMemcpy(new_a1.data(), d_kv + (size_t) k[1] * rb, rb, cudaMemcpyDeviceToHost), "read new A@k[1]");
            ck(cudaMemcpy(new_b.data(), d_kv_b + (size_t) kKeyB * rb, rb, cudaMemcpyDeviceToHost), "read new B@kKeyB");
            expect(new_a0 != old_a0 && new_a1 != old_a1 && new_b != old_b,
                   "tail cache: sdsa_store_batch updated backing KV rows");

            const auto ta_after = host(c.tail_tags, (size_t) kKvTailTagInts);
            const auto da_after = host(c.tail_data + (size_t) base * rb, (size_t) kKvTailWays * rb);
            const auto tb_after = host(d_tt_b, (size_t) kKvTailTagInts);
            const auto tc_after = host(d_tt_c, (size_t) kKvTailTagInts);
            bool a_inv_ok = way_a0 >= 0 && way_a1 >= 0 && ta_after[(size_t) (base + way_a0)] == -1 &&
                            ta_after[(size_t) (base + way_a1)] == -1;
            for (int w = 0; w < kKvTailWays; ++w) {
                if (w == way_a0 || w == way_a1) continue;
                if (ta_after[(size_t) (base + w)] != ta_before[(size_t) (base + w)] ||
                    std::memcmp(da_after.data() + (size_t) w * rb, da_before.data() + (size_t) w * rb, rb) != 0)
                    a_inv_ok = false;
            }
            expect(a_inv_ok, "tail cache: sdsa_store_batch invalidates colliding ways in session A without disturbing others");
            expect(way_b >= 0 && tb_after[(size_t) (base_b + way_b)] == -1,
                   "tail cache: sdsa_store_batch invalidates overwritten key in session B");
            expect(way_c >= 0 && tc_after[(size_t) (base + way_c)] == k[2],
                   "tail cache: sdsa_store_batch leaves session C tag intact when row_tail_tags entry is null");

            // Post-overwrite batched attend for A and B must match uncached reference bit-for-bit (and differ from pre-store).
            std::vector<float> pre_out = host(d_out, (size_t) 2 * ld_q);
            sdsa_attend(d_q, ld_q, d_pos_att, d_sel_att, 2, kHeads, kTop, scale, ref_c, kKeys, d_scr, d_ref, st, d_akv);
            sdsa_attend(d_q, ld_q, d_pos_att, d_sel_att, 2, kHeads, kTop, scale, c, kKeys, d_scr, d_out, st, d_akv,
                        d_atd, d_att);
            ck(cudaStreamSynchronize(st), "tail cache store_batch post-attend");
            const auto post_out = host(d_out, (size_t) 2 * ld_q);
            expect(post_out == host(d_ref, (size_t) 2 * ld_q) && post_out != pre_out,
                   "tail cache: batched attend reads updated KV rows after sdsa_store_batch");

            for (void* p : {(void*) d_kv_b, (void*) d_kv_c, (void*) d_td_b, (void*) d_tt_b, (void*) d_td_c,
                            (void*) d_tt_c, (void*) d_idx_a, (void*) d_idx_b, (void*) d_idx_c, (void*) d_pos_att,
                            (void*) d_sel_att, (void*) d_akv, (void*) d_atd, (void*) d_att, (void*) d_new_kv,
                            (void*) d_iq, (void*) d_kw, (void*) d_kn, (void*) d_kb, (void*) d_qf, (void*) d_qw,
                            (void*) d_pos_st, (void*) d_skv, (void*) d_sidx, (void*) d_stt})
                cudaFree(p);
        }

        cudaFree(c.tail_data);
        cudaFree(c.tail_tags);
        cudaFree(d_kv);
    }

    for (void* p : {(void*) d_q, (void*) d_k, (void*) d_v, (void*) d_pos_all, (void*) d_pos_seq, (void*) d_qpos,
                    (void*) d_qpos_short, (void*) d_sel_poison, d_scr, (void*) d_out, (void*) d_ref})
        cudaFree(p);
}
