// The batch windows' form, kv_stream_resolve_seg (INT8). NS slots decode their own sequences, the last one resident
// (a null map, which the resolve skips); each streamed slot has its own map, pool and host copy, and a twin map and
// pool that the solo kv_stream_resolve drives over that slot's rows alone. A window is a random set of slots in
// shuffled order, 1-4 rows each, with unused table entries. After its one segment resolve:
//   1. the segment attention over the streamed slots is BITWISE what it is over the resident pools;
//   2. each segment's rows are BITWISE what the solo path gives that slot's rows alone (kv_stream_resolve and
//      qsa_dec_attn on its twin), so a row does not depend on the window's other segments, its width or the slot's
//      place in it, and every slot's lookups equal its twin's. (Which pool page a missed block lands in follows the
//      order the resolve's threads find the misses, so two maps are compared by what they serve, not page by page.)
//   3. on the CPU: every block a segment selected is resident and its page holds the host copy's bytes, and every
//      map inverts itself;
//   4. no overflow, a slot's resolve calls equal the windows it was in, and the pools evict.
// --bench: the segment resolve against one solo resolve per slot, in steady state and cold (every block missing).
bool run_segments(bool bench, int fmt) {
    const int NS = 4, RESIDENT = NS - 1;
    const char* fname = fmt == k::kKvQ4 ? "nvfp4" : "int8";
    const int mode = fmt == k::kKvQ4 ? 6 : 1;   // the segment attention's K/V mode code
    k::QsaShapes s = k::qsa_real_shapes();
    const int64_t N = 24000, n_blocks = (N + 3) / 4, n_slots = 8 * 516 + 700;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s), MAXR = k::kQsaSegMaxRows;
    const int64_t H = s.n_head_kv, D = s.head_dim, NH = s.n_head;
    const size_t codes = (size_t) (H * s.page_size * D), scales = (size_t) (H * s.page_size * (D / k::KV_Q8_GROUP) * 2);
    const size_t q4_len = (size_t) (H * s.page_size) * k::kv_q4_bytes_per_head((int) s.head_dim);
    const int NR = fmt == k::kKvQ4 ? 2 : 4;   // the pool arrays of the format
    const size_t run_len[4] = {fmt == k::kKvQ4 ? q4_len : codes, fmt == k::kKvQ4 ? q4_len : codes, scales, scales};
    auto arrays = [&](const k::KvHostPools& p) {   // the format's arrays, in run_len's order
        return fmt == k::kKvQ4 ? std::array<const void*, 4>{p.k_q4, p.v_q4, nullptr, nullptr}
                               : std::array<const void*, 4>{p.k_q, p.v_q, p.k_scale, p.v_scale};
    };
    std::mt19937 rng(91);
    std::normal_distribution<float> nd(0.f, 1.f);

    int32_t* ident = dalloc<int32_t>(n_blocks);
    {
        std::vector<int32_t> t(n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) t[i] = (int32_t) i;
        ck(cudaMemcpy(ident, t.data(), n_blocks * 4, cudaMemcpyHostToDevice), "ident");
    }
    auto new_map = [&] {
        k::KvStreamMap m;
        m.page_table = dalloc<int32_t>(n_blocks);
        m.slot_block = dalloc<int32_t>(n_slots); m.slot_stamp = dalloc<int32_t>(n_slots); m.slot_ref = dalloc<int32_t>(n_slots);
        m.miss_block = dalloc<int32_t>(n_slots); m.miss_slot = dalloc<int32_t>(n_slots);
        m.ctl = dalloc<int32_t>(k::kKvCtlInts);
        m.n_blocks = n_blocks; m.n_slots = n_slots;
        k::kv_stream_reset(m, nullptr);
        return m;
    };
    auto seg_slot = [](const Pools& p, int32_t* table) {
        k::QsaSegSlot e;
        e.k_q = p.p.k_q; e.v_q = p.p.v_q; e.k_scale = p.p.k_scale; e.v_scale = p.p.v_scale; e.page_table = table;
        e.k_q4 = p.p.k_q4; e.v_q4 = p.p.v_q4; e.kv_fp4 = p.p.k_q4 != nullptr;
        return e;
    };
    std::vector<Pools> ref(NS), pool(NS), twin(NS), host(NS);
    std::vector<k::KvStreamMap> maps(NS), tmaps(NS);
    std::vector<k::QsaSegSlot> h_str(NS), h_res(NS);   // the streamed table and the all-resident one
    for (int i = 0; i < NS; ++i) {
        ref[i].alloc(n_blocks, s, fmt, false);
        h_res[i] = seg_slot(ref[i], ident);
        if (i == RESIDENT) { h_str[i] = h_res[i]; continue; }
        pool[i].alloc(n_slots, s, fmt, false);
        twin[i].alloc(n_slots, s, fmt, false);
        host[i].alloc(n_blocks, s, fmt, true);
        maps[i] = new_map();
        tmaps[i] = new_map();
        h_str[i] = seg_slot(pool[i], maps[i].page_table);
        h_str[i].host = host[i].p;
        h_str[i].map = maps[i];
    }
    std::vector<std::array<const uint8_t*, 4>> hh(NS);   // the host copies' arrays, read by the CPU
    for (int i = 0; i < NS; ++i)
        if (i != RESIDENT) {
            const auto ar = arrays(host[i].p);
            for (int r = 0; r < NR; ++r) hh[i][r] = host_of(ar[r]);
        }
    k::QsaSegSlot* d_str = dalloc<k::QsaSegSlot>(NS);
    k::QsaSegSlot* d_res = dalloc<k::QsaSegSlot>(NS);
    ck(cudaMemcpy(d_str, h_str.data(), NS * sizeof(k::QsaSegSlot), cudaMemcpyHostToDevice), "slots");
    ck(cudaMemcpy(d_res, h_res.data(), NS * sizeof(k::QsaSegSlot), cudaMemcpyHostToDevice), "slots");
    k::QsaSeg* d_rows = dalloc<k::QsaSeg>(MAXR);
    k::QsaSeg* d_segs = dalloc<k::QsaSeg>(MAXR);

    float* kc = dalloc<float>(H * D);
    float* vc = dalloc<float>(H * D);
    int32_t* step = dalloc<int32_t>(k::kStepCount);
    int32_t* steps = dalloc<int32_t>(MAXR * k::kStepCount);
    int32_t* ids = dalloc<int32_t>(MAXR * cap);
    float* q = dalloc<float>(MAXR * NH * D);
    const uint64_t scr = k::qsa_decode_attn_scratch_floats(cap, s);
    float* scratch = dalloc<float>(MAXR * scr);
    float* out_ref = dalloc<float>(MAXR * NH * D);
    float* out_str = dalloc<float>(MAXR * NH * D);
    std::vector<float> hk(H * D), hv(H * D), hq(MAXR * NH * D), a((size_t) MAXR * NH * D), b2((size_t) MAXR * NH * D);
    std::vector<int32_t> pt(n_blocks), sb(n_slots);
    std::vector<std::vector<uint8_t>> dl(4);
    for (int i = 0; i < NR; ++i) dl[i].resize((size_t) n_slots * run_len[i]);
    std::vector<int> windows_in(NS, 0);
    std::vector<k::QsaSeg> segs, rows;
    std::vector<int32_t> hids, hst;
    int R = 0, nseg = 0;
    // a window at `pos`: a random set of slots in shuffled order, each 1-4 rows at its last positions; unused entries -1
    auto make_window = [&](int64_t pos, int want, int len_fixed) {
        std::vector<int> order(NS);
        for (int i = 0; i < NS; ++i) order[i] = i;
        std::shuffle(order.begin(), order.end(), rng);
        nseg = want;
        segs.assign((size_t) MAXR, k::QsaSeg{-1, 0, 0, 0});
        rows.assign((size_t) MAXR, k::QsaSeg{-1, 0, 0, 0});
        hids.assign((size_t) MAXR * cap, 0);
        hst.assign((size_t) MAXR * 4, 0);
        R = 0;
        for (int j = 0; j < nseg; ++j) {
            const int len = len_fixed > 0 ? len_fixed : 1 + (int) (rng() % 4);
            segs[j] = {order[j], R, len, 0};
            for (int t = 0; t < len; ++t) {
                rows[R + t] = segs[j];
                const int64_t p = std::max<int64_t>(0, pos - (len - 1 - t)), n_kv = p + 1;
                const int64_t width = std::min<int64_t>(n_kv, cap);
                const std::vector<int32_t> sel = selection(n_kv, width, rng);
                std::copy(sel.begin(), sel.end(), hids.begin() + (size_t) (R + t) * cap);
                int32_t* st = hst.data() + (R + t) * 4;
                st[0] = (int32_t) p; st[1] = (int32_t) n_kv; st[2] = (int32_t) (n_kv / 4); st[3] = (int32_t) width;
            }
            R += len;
        }
        for (auto& x : hq) x = nd(rng);
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");
        ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "q");
        ck(cudaMemcpy(d_rows, rows.data(), rows.size() * sizeof(k::QsaSeg), cudaMemcpyHostToDevice), "rows");
        ck(cudaMemcpy(d_segs, segs.data(), segs.size() * sizeof(k::QsaSeg), cudaMemcpyHostToDevice), "segs");
    };
    auto table = [&](const k::QsaSegSlot* d) {   // as many entries as rows, as the engine stages them
        k::QsaSegTable t;
        t.slots = d; t.rows = d_rows; t.segs = d_segs; t.n_rows = R; t.n_seg = R;
        return t;
    };
    auto solo = [&](int j) {   // segment j through the current kernel, on its slot's twin
        const k::QsaSeg& g = segs[(size_t) j];
        if (g.slot == RESIDENT) return;
        k::kv_stream_resolve(tmaps[g.slot], twin[g.slot].attn(tmaps[g.slot].page_table), host[g.slot].p, fmt,
                             ids + (size_t) g.first * cap, steps + (size_t) g.first * 4, g.len, cap, s, nullptr);
    };
    auto solo_attn = [&](int j, float* out) {   // segment j's rows through the solo attention, its slot's twin alone
        const k::QsaSeg& g = segs[(size_t) j];
        const size_t f = (size_t) g.first;
        const k::QsaAttnPools pl = g.slot == RESIDENT ? ref[g.slot].attn(ident) : twin[g.slot].attn(tmaps[g.slot].page_table);
        k::qsa_dec_attn(q + f * NH * D, pl, ids + f * cap, steps + f * 4, cap, s, scratch + f * scr, out + f * NH * D,
                        g.len, nullptr);
    };
    float* out_solo = dalloc<float>(MAXR * NH * D);
    std::vector<float> c3((size_t) MAXR * NH * D);

    int windows = 0, bad = 0;
    int64_t checked_blocks = 0;
    for (int64_t pos = 0; pos < N; ++pos) {
        for (int i = 0; i < NS; ++i) {   // every slot advances one cell, its own values
            for (auto& x : hk) x = nd(rng) * ((pos % 17 == i) ? 30.f : 1.f);
            for (auto& x : hv) x = nd(rng);
            const int32_t st[4] = {(int32_t) pos, (int32_t) (pos + 1), (int32_t) ((pos + 1) / 4), 0};
            ck(cudaMemcpy(kc, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice), "k");
            ck(cudaMemcpy(vc, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice), "v");
            ck(cudaMemcpy(step, st, sizeof(st), cudaMemcpyHostToDevice), "step");
            append(ref[i], ident, step, kc, vc, s, fmt, nullptr);
            if (i == RESIDENT) continue;
            append(pool[i], maps[i].page_table, step, kc, vc, s, fmt, &host[i].p);
            append(twin[i], tmaps[i].page_table, step, kc, vc, s, fmt, nullptr);
        }
        if (pos % 131 != 130 && pos != N - 1) continue;
        make_window(pos, 1 + (int) (rng() % NS), 0);
        for (int j = 0; j < nseg; ++j) ++windows_in[segs[(size_t) j].slot];
        k::kv_stream_resolve_seg(table(d_str), ids, steps, cap, s, nullptr);
        for (int j = 0; j < nseg; ++j) solo(j);
        k::qsa_dec_attn_seg(q, table(d_res), mode, ids, steps, cap, s, scratch, out_ref, R, nullptr);
        k::qsa_dec_attn_seg(q, table(d_str), mode, ids, steps, cap, s, scratch, out_str, R, nullptr);
        for (int j = 0; j < nseg; ++j) solo_attn(j, out_solo);
        ck(cudaDeviceSynchronize(), "window");
        // 1. the attention against the resident pools'
        ck(cudaMemcpy(a.data(), out_ref, (size_t) R * NH * D * 4, cudaMemcpyDeviceToHost), "a");
        ck(cudaMemcpy(b2.data(), out_str, (size_t) R * NH * D * 4, cudaMemcpyDeviceToHost), "b");
        ck(cudaMemcpy(c3.data(), out_solo, (size_t) R * NH * D * 4, cudaMemcpyDeviceToHost), "c");
        if (std::memcmp(a.data(), b2.data(), (size_t) R * NH * D * 4) != 0)
            if (bad++ < 5) std::fprintf(stderr, "  segments pos %lld (%d segments, %d rows): streamed attention differs\n",
                                        (long long) pos, nseg, R);
        // 2. and against the solo path's, each segment on its own
        if (std::memcmp(c3.data(), b2.data(), (size_t) R * NH * D * 4) != 0)
            if (bad++ < 5) std::fprintf(stderr, "  segments pos %lld (%d segments, %d rows): differs from the solo path\n",
                                        (long long) pos, nseg, R);
        for (int j = 0; j < nseg; ++j) {
            const int i = segs[(size_t) j].slot;
            if (i == RESIDENT) continue;
            const k::KvStreamMap& m = maps[i];
            {
                int32_t ctl[k::kKvCtlInts];
                ck(cudaMemcpy(ctl, m.ctl, sizeof(ctl), cudaMemcpyDeviceToHost), "ctl");
                if (ctl[10] != 0 || ctl[12] != 0)
                    if (bad++ < 5) std::fprintf(stderr, "  segments pos %lld slot %d: resolve left ctl[10]=%d ctl[12]=%d\n", (long long) pos, i, ctl[10], ctl[12]);
            }
            // 3. on the CPU: the selected blocks resident with the host copy's bytes, and the map inverts itself
            ck(cudaMemcpy(pt.data(), m.page_table, n_blocks * 4, cudaMemcpyDeviceToHost), "pt");
            ck(cudaMemcpy(sb.data(), m.slot_block, n_slots * 4, cudaMemcpyDeviceToHost), "sb");
            const auto pa = arrays(pool[i].p);
            for (int r = 0; r < NR; ++r) ck(cudaMemcpy(dl[r].data(), pa[r], dl[r].size(), cudaMemcpyDeviceToHost), "pool");
            std::set<int32_t> blocks;
            const k::QsaSeg& g = segs[(size_t) j];
            for (int t = g.first; t < g.first + g.len; ++t)
                for (int32_t c = 0; c < hst[(size_t) t * 4 + 3]; ++c) blocks.insert(hids[(size_t) t * cap + c] / (int32_t) s.page_size);
            for (int32_t bk : blocks) {
                const int32_t pg = pt[(size_t) bk];
                bool ok = pg >= 0 && pg < n_slots;
                for (int r = 0; ok && r < NR; ++r)
                    ok = std::memcmp(dl[r].data() + (size_t) pg * run_len[r], hh[i][r] + (size_t) bk * run_len[r],
                                     run_len[r]) == 0;
                if (!ok) {
                    if (bad++ < 5) std::fprintf(stderr, "  segments pos %lld slot %d: block %d not resident as its host copy\n",
                                                (long long) pos, i, bk);
                    break;
                }
            }
            checked_blocks += (int64_t) blocks.size();
            for (int64_t bk = 0; bk < n_blocks; ++bk)
                if (pt[bk] < -1 || pt[bk] >= n_slots || (pt[bk] >= 0 && sb[pt[bk]] != bk)) {
                    if (bad++ < 5) std::fprintf(stderr, "  slot %d: map broken at block %lld\n", i, (long long) bk);
                    break;
                }
            for (int64_t sl = 0; sl < n_slots; ++sl)
                if (sb[sl] >= 0 && pt[sb[sl]] != sl) {
                    if (bad++ < 5) std::fprintf(stderr, "  slot %d: pool page %lld not in the table\n", i, (long long) sl);
                    break;
                }
        }
        ++windows;
    }
    // 4. the counters, and the lookups against the twin's (the same selections walked)
    for (int i = 0; i < NS; ++i) {
        if (i == RESIDENT) continue;
        const k::KvStreamCounters c = k::kv_stream_counters(maps[i]), tc = k::kv_stream_counters(tmaps[i]);
        std::printf("  segments %s, slot %d: %llu calls in %d windows, %llu block lookups (solo %llu), %llu misses "
                    "(%.1f%% hit; solo %llu), overflow %d\n", fname, i, (unsigned long long) c.calls, windows_in[i],
                    (unsigned long long) c.lookups, (unsigned long long) tc.lookups, (unsigned long long) c.misses,
                    c.lookups ? 100.0 * (double) (c.lookups - c.misses) / (double) c.lookups : 0.0,
                    (unsigned long long) tc.misses, (int) c.overflow);
        if (c.overflow || c.calls != (uint64_t) windows_in[i] || c.misses == 0 || c.misses >= c.lookups ||
            c.lookups != tc.lookups || tc.calls != c.calls)
            ++bad;
    }
    std::printf("  segments %s: %d windows, the attention bitwise the resident pools' and the solo path's, %lld "
                "selected blocks byte-equal to their host copies; %d failures\n", fname, windows, (long long) checked_blocks, bad);

    if (bench && bad == 0) {   // every streamed slot in one window, 4 rows each, at the sequence's end
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "event");
        ck(cudaEventCreate(&e1), "event");
        constexpr int kIters = 50;
        const uint64_t blk = k::kv_block_bytes(s, fmt);
        for (const bool cold : {false, true}) {
            double us_seg = 0, us_solo = 0;
            uint64_t misses = 0;
            for (int it = 0; it < kIters; ++it) {
                make_window(N - 1, NS, 4);
                for (int pass = 0; pass < 2; ++pass) {   // 0: the segment resolve, 1: one solo resolve per slot
                    if (cold)
                        for (int i = 0; i < NS; ++i)
                            if (i != RESIDENT) k::kv_stream_reset(pass == 0 ? maps[i] : tmaps[i], nullptr);
                    uint64_t before = 0;
                    for (int i = 0; i < NS; ++i)
                        if (i != RESIDENT) before += k::kv_stream_counters(pass == 0 ? maps[i] : tmaps[i]).misses;
                    ck(cudaEventRecord(e0, nullptr), "record");
                    if (pass == 0) k::kv_stream_resolve_seg(table(d_str), ids, steps, cap, s, nullptr);
                    else for (int j = 0; j < nseg; ++j) solo(j);
                    ck(cudaEventRecord(e1, nullptr), "record");
                    ck(cudaEventSynchronize(e1), "sync");
                    float ms = 0;
                    ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                    (pass == 0 ? us_seg : us_solo) += ms * 1000.0 / kIters;
                    uint64_t after = 0;
                    for (int i = 0; i < NS; ++i)
                        if (i != RESIDENT) after += k::kv_stream_counters(pass == 0 ? maps[i] : tmaps[i]).misses;
                    if (pass == 0) misses += after - before;
                }
            }
            const double mb = (double) misses / kIters * (double) blk / 1e6;
            std::printf("bench segments %s (%d streamed slots x 4 rows, %lld-cell selections): one segment resolve "
                        "%.1f us (%.2f MB of misses per call: %.1f GB/s) | one solo resolve per slot %.1f us\n",
                        cold ? "cold, every block missing" : "steady", NS - 1, (long long) cap, us_seg, mb,
                        us_seg > 0 ? mb / 1e3 / (us_seg * 1e-6) : 0.0, us_solo);
        }
    }
    return bad == 0;
}
