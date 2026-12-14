// tests/core/conversation_snapshot_ssd.cpp - elastic backing and the KV-SSD-tier source/restore cases.
#include "conversation_snapshot_test.hpp"

void elastic_backing() {
    KvArena arena;
    std::string err;
    constexpr int64_t kMiB = 1 << 20;
    if (!arena.open({(uint64_t) kMiB}, 24, 4, err)) {
        std::printf("elastic backing: skipped (%s)\n", err.c_str());
        return;
    }
    check(arena.map(4, err) && arena.cells() >= 4 && arena.cells() < 65,"back a short prefix");
    Fixture f(kKvInt8,0);
    f.fill(13);
    cuda_check(cudaDeviceSynchronize());
    ConversationKv image;
    check(conversation_kv_save(image,f.state,f.g,65,true,err),"snapshot a long conversation");
    f.state.kv_arena=&arena;
    check(!conversation_kv_restore(image,f.state,f.g,65,true,err) && err.find("backed")!=std::string::npos,
          "restore past the backed cells is refused");
    ConversationKv again;
    check(!conversation_kv_save(again,f.state,f.g,65,true,err),"save past the backed cells is refused");
    check(arena.map(65,err) && conversation_kv_restore(image,f.state,f.g,65,true,err),"restore once the cells are backed");
    check(conversation_kv_restore(image,f.state,f.g,3,true,err)==false,"a shorter extent than the image is incompatible");
    f.state.kv_arena=nullptr;
}

// A streamed session backed by the KV SSD tier (kv_mode 1, INT8 or NVFP4): its authoritative K/V is the pinned
// write-ring + RAM L2 + NVMe, not the VRAM staging slots. Read as a source, every part gives what a save copies --
// committed blocks from RAM/SSD, the uncommitted trailing block from the write-ring -- for an aligned and a
// non-aligned extent alike. This is the regression for conversation_kv_source ignoring st.ssd_tier.
void ssd_tier_source(bool fp4) {
    const auto s = qsa_real_shapes();
    const int64_t page = s.page_size;                       // 4 cells per block
    // 24 blocks = 96 cells with only 4 RAM L2 slots: forces blocks 0..15 onto NVMe SSD, 16..19 in RAM L2,
    // and 20..23 in the 4-block write-ring (real multi-tier + concurrent NVMe IoRing reads).
    const int64_t n_blocks = 24, n_pages = n_blocks;
    const int64_t max_cells = n_pages * page;
    // A small ring (4 blocks) so the uncommitted tail is forced to come from the write-ring rather than RAM/SSD --
    // the path conversation_kv_source must now read through the tier.
    const int64_t ring_blocks = 4;
    const KvSsdLayout layout = fp4 ? KvSsdLayout::fp4() : KvSsdLayout::int8();
    const size_t half = layout.half_bytes;                  // 2048 INT8 / 1152 NVFP4

    ModelGeometry g;
    QsaState st{};
    // kv_mode 1 (streamed) with a tier is the only configuration valid() accepts for an SSD session, and it must be
    // INT8 or NVFP4 -- the two block formats the tier moves.
    st.kv_mode = 1;
    st.kv_int8 = !fp4;
    st.kv_q4 = fp4;
    st.kv_fp4 = fp4;
    st.n_pages = n_pages;
    st.n_slots = 4;
    st.max_cells = max_cells;
    st.idx_pooled_rows = max_cells / s.idx_block + 2;
    st.idx_pooled_stride = g.idx_key_dim;

    // The state's own buffers: VRAM staging slots (what pools() names) plus the pinned host ring and the map. The
    // staging slots are sized n_slots (the resident window), the host ring max_cells (the whole extent) -- the same
    // split qsa_state_init makes, so valid()/backed() and the readers see a coherent state.
    const size_t rows = (size_t) max_cells * g.n_head_kv;
    const size_t per = fp4 ? (size_t) kv_q4_bytes_per_head((int) g.head_dim) : (size_t) g.head_dim;
    std::vector<void*> device, host_mem;
    auto alloc = [&](auto& p, size_t n, bool pinned = false) {
        if (!n) return;
        void* raw = nullptr;
        if (pinned) {
            cuda_check(cudaHostAlloc(&raw, n, cudaHostAllocMapped));
            host_mem.push_back(raw);
            void* mapped = nullptr;
            cuda_check(cudaHostGetDevicePointer(&mapped, raw, 0));
            p = static_cast<std::remove_reference_t<decltype(p)>>(mapped);
        } else {
            cuda_check(cudaMalloc(&raw, n));
            device.push_back(raw);
            p = static_cast<std::remove_reference_t<decltype(p)>>(raw);
        }
    };
    if (fp4) {
        alloc(st.k_q4, (size_t) st.n_slots * page * g.n_head_kv * per);
        alloc(st.v_q4, (size_t) st.n_slots * page * g.n_head_kv * per);
        alloc(st.host.k_q4, rows * per, true);
        alloc(st.host.v_q4, rows * per, true);
    } else {
        alloc(st.k_q, (size_t) st.n_slots * page * g.n_head_kv * per);
        alloc(st.v_q, (size_t) st.n_slots * page * g.n_head_kv * per);
        alloc(st.k_scale, (size_t) st.n_slots * page * g.n_head_kv * (g.head_dim / 64) * 2);
        alloc(st.v_scale, (size_t) st.n_slots * page * g.n_head_kv * (g.head_dim / 64) * 2);
        alloc(st.host.k_q, rows * per, true);
        alloc(st.host.v_q, rows * per, true);
        alloc(st.host.k_scale, rows * (g.head_dim / 64) * 2, true);
        alloc(st.host.v_scale, rows * (g.head_dim / 64) * 2, true);
    }
    alloc(st.idx_pooled, (size_t) st.idx_pooled_rows * g.idx_key_dim * 4);
    alloc(st.page_table, (size_t) n_pages * 4);
    auto& m = st.map;
    m.page_table = st.page_table;
    m.n_blocks = n_pages;
    m.n_slots = st.n_slots;
    alloc(m.slot_block, (size_t) st.n_slots * 4);
    alloc(m.slot_stamp, (size_t) st.n_slots * 4);
    alloc(m.slot_ref, (size_t) st.n_slots * 4);
    alloc(m.miss_block, (size_t) st.n_slots * 4);
    alloc(m.miss_slot, (size_t) st.n_slots * 4);
    alloc(m.ctl, (size_t) kKvCtlInts * 4);

    // The tier: a real one (its SSD file is a temp file that deletes itself on close, as in kv_ssd_tier_parity),
    // with a pinned write-ring attached. The ring's host buffers are plain vectors: the tier only memcpy's through
    // them on the host here, no GPU ever reads this ring in this test.
    KvSsdTier tier;
    std::string err;
    if (!tier.init("", n_blocks, /*n_ram_slots=*/4, /*max_miss=*/4, layout, &err)) {
        std::fprintf(stderr, "FAIL: ssd_tier_source: tier init: %s\n", err.c_str());
        std::exit(1);
    }
    // The write-ring's host buffers: the tier flushes committed blocks out of them and reads the tail back from them.
    std::vector<uint8_t> ring_k((size_t) ring_blocks * half), ring_v((size_t) ring_blocks * half);
    std::vector<uint16_t> ring_ks((size_t) ring_blocks * 32), ring_vs((size_t) ring_blocks * 32);
    KvHostPools ring{};
    ring.ring_blocks = ring_blocks;
    tier.attach_write_ring(ring, ring_k.data(), ring_v.data(), fp4 ? nullptr : ring_ks.data(),
                           fp4 ? nullptr : ring_vs.data());

    // Reference K/V: deterministic bytes per block, written through the write-ring and flushed (the decode commit).
    std::vector<uint8_t> ref_k((size_t) n_blocks * half), ref_v((size_t) n_blocks * half);
    std::vector<uint16_t> ref_ks((size_t) n_blocks * 32), ref_vs((size_t) n_blocks * 32);
    uint32_t x = 0x9e3779b9u;
    for (size_t i = 0; i < ref_k.size(); ++i) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        ref_k[i] = (uint8_t) x;
        ref_v[i] = (uint8_t) (x >> 8);
    }
    for (size_t i = 0; i < ref_ks.size(); ++i) {
        ref_ks[i] = (uint16_t) (0x2100 + (i & 0x3FF));
        ref_vs[i] = (uint16_t) (0x2200 + ((i * 7) & 0x3FF));
    }
    // Commit the first `committed` blocks in steps of at most the ring's capacity (a step that wrapped would
    // overwrite ring slots the next flush still had to read); the rest stay in the ring as the uncommitted tail,
    // at most ring_blocks of them so the tail never wraps over itself.
    const int64_t committed = n_blocks - ring_blocks;   // 8: the tail is exactly ring_blocks
    const int64_t step = std::min<int64_t>(ring_blocks, committed);
    for (int64_t b0 = 0; b0 < committed; b0 += step) {
        const int64_t b1 = std::min<int64_t>(committed, b0 + step);
        for (int64_t b = b0; b < b1; ++b)
            if (!tier.write_ring_put_block_host(b, ref_k.data() + (size_t) b * half, ref_v.data() + (size_t) b * half,
                                                fp4 ? nullptr : ref_ks.data() + (size_t) b * 32,
                                                fp4 ? nullptr : ref_vs.data() + (size_t) b * 32)) {
                std::fprintf(stderr, "FAIL: ssd_tier_source: write-ring put at %lld\n", (long long) b);
                std::exit(1);
            }
        if (!tier.flush_committed(b1, /*cache_in_ram=*/true, /*force=*/true)) {
            std::fprintf(stderr, "FAIL: ssd_tier_source: flush to %lld\n", (long long) b1);
            std::exit(1);
        }
    }
    for (int64_t b = committed; b < n_blocks; ++b)   // the tail: in the ring, never flushed
        if (!tier.write_ring_put_block_host(b, ref_k.data() + (size_t) b * half, ref_v.data() + (size_t) b * half,
                                            fp4 ? nullptr : ref_ks.data() + (size_t) b * 32,
                                            fp4 ? nullptr : ref_vs.data() + (size_t) b * 32)) {
            std::fprintf(stderr, "FAIL: ssd_tier_source: tail put at %lld\n", (long long) b);
            std::exit(1);
        }
    st.ssd_tier = &tier;

    // The pooled indexer keys: the state's own buffer, read by part 4 as elsewhere. Filled with distinct bytes so a
    // source that wrongly routed part 4 through the tier (or left it unread) would mismatch the save.
    std::vector<uint8_t> pooled((size_t) st.idx_pooled_rows * g.idx_key_dim * 4);
    for (size_t i = 0; i < pooled.size(); ++i) pooled[i] = (uint8_t) (i * 13 + 5);
    cuda_check(cudaMemcpy(st.idx_pooled, pooled.data(), pooled.size(), cudaMemcpyHostToDevice));

    std::string serr;
    // An aligned extent (12 blocks = 48 cells) and a non-aligned one (9 blocks + 2 cells = 38 cells): the non-aligned
    // case is the subtle one, because the image's last block is partial and the source closure must map its bytes to
    // the same block range conversation_kv_save reads.
    for (int64_t upto : {max_cells, 19 * page + 2}) {
        const int64_t cells = ((upto + page - 1) / page) * page;
        ConversationKv image;
        // The snapshot contract: the caller synchronizes the device before saving/restoring. Same here.
        cuda_check(cudaDeviceSynchronize());
        check(conversation_kv_save(image, st, g, upto, true, serr), "save a tier session");
        check(image.cells == cells, "the image holds the whole extent");
        ConversationKvSource src;
        check(conversation_kv_source(src, st, g, upto, true, serr), "read a tier session as a source");
        // The source must describe the same block-aligned extent the save produced, or the store would write a
        // differently-sized image than the one it checksums.
        check(src.cells == cells && src.page_size == page, "the source describes the same extent");
        const ConversationBuffer* want[5] = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
        for (size_t i = 0; i < 5; ++i) {
            std::vector<uint8_t> got(src.parts[i].size), expected(want[i]->size());
            bool ok = got.size() == expected.size() && want[i]->read(expected.data(), 0, expected.size());
            // Streamed in chunks that straddle block boundaries (65543 is prime, so no chunk aligns with a 2048/1152
            // B block), as a disk write buffer would -- this is what exercises the closure's byte->block mapping.
            for (uint64_t o = 0, chunk = 65543; ok && o < got.size(); o += chunk)
                ok = src.parts[i].read(o, got.data() + o, std::min<uint64_t>(chunk, got.size() - o));
            // The regression itself: a source that read the VRAM staging slots (the old bug) would differ from the
            // save everywhere outside the resident window.
            check(ok && got == expected, fp4 ? "nvfp4: a source gives what a save copies" : "int8: a source gives what a save copies");
        }
        // A reader may ask for a range that starts MID-BLOCK (a straddling chunk): the tier's per-part read must
        // return the same bytes the block-aligned read would, and the closure's offset-within-first-block copy must
        // line up. Offsets are chosen so each part's start lands mid-block (2048/1152-B codes, 64-B scales).
        {
            std::vector<uint8_t> got(5000);
            bool ok = true;
            for (size_t i = 0; i < 4 && ok; ++i) {
                if (!src.parts[i].size) continue;
                std::vector<uint8_t> expected(want[i]->size());
                if (!want[i]->read(expected.data(), 0, expected.size())) { ok = false; break; }
                const uint64_t off = 1000 + i * 777;   // 1000, 1777, 2554, 3331 -- none block-aligned
                if (off + got.size() > src.parts[i].size) continue;
                ok = src.parts[i].read(off, got.data(), got.size());
                for (uint64_t j = 0; j < got.size() && ok; ++j)
                    ok = got[j] == expected[off + j];
            }
            check(ok, fp4 ? "nvfp4: a mid-block source offset reads the right bytes"
                          : "int8: a mid-block source offset reads the right bytes");
        }
        // A1 regression: the conversation stream reads a source's parts from several threads at once. Three threads
        // each build their OWN source of the same tier state and read all five parts concurrently, in the same
        // straddling chunks. The tier's store is not thread-safe -- its IoRing path builds SQEs into one shared ring
        // and pops CQEs, its IOCP fallback writes shared OVERLAPPED/OVERLAPPED_ENTRY vectors -- so
        // conversation_kv_source must serialize the four part-readers through ONE mutex per tier. Without it,
        // concurrent readers interleave SQEs, pop each other's CQEs or resize a vector under another's feet:
        // garbage block bytes or a crash. Each thread reports through its own error string (a shared one would be a
        // race on the failure path only, but a race is what this test is about).
        {
            std::vector<std::vector<uint8_t>> expected(5);
            for (size_t i = 0; i < 5; ++i) {
                expected[i].resize(want[i]->size());
                check(want[i]->read(expected[i].data(), 0, expected[i].size()), "re-read the image for the concurrent phase");
            }
            std::atomic<bool> bad{false};
            std::vector<std::thread> threads;
            for (int th = 0; th < 3; ++th)
                threads.emplace_back([&] {
                    std::string e;
                    ConversationKvSource s;
                    if (!conversation_kv_source(s, st, g, upto, true, e)) { bad = true; return; }
                    for (size_t i = 0; i < 5 && !bad.load(); ++i) {
                        std::vector<uint8_t> got(s.parts[i].size);
                        bool ok = got.size() == expected[i].size();
                        for (uint64_t o = 0, chunk = 65543; ok && o < got.size(); o += chunk)
                            ok = s.parts[i].read(o, got.data() + o, std::min<uint64_t>(chunk, got.size() - o));
                        if (!ok || got != expected[i]) bad = true;
                    }
                });
            for (std::thread& th : threads) th.join();
            check(!bad.load(), fp4 ? "nvfp4: concurrent sources give what a save copies"
                                   : "int8: concurrent sources give what a save copies");
        }
    }

    tier.shutdown();
    st.ssd_tier = nullptr;
    for (void* p : device) cudaFree(p);
    for (void* p : host_mem) cudaFreeHost(p);
}

// A disk restore of several layers at once into an SSD-tier session must land the K/V in the tier itself:
// the multi-target conversation_kv_restore used to write every part into the host buffers pools() names,
// leaving the tier holding the previous conversation's blocks -- the next resolve then served stale K/V.
void ssd_tier_multi_restore(bool fp4) {
    const auto s = qsa_real_shapes();
    const int64_t page = s.page_size;                       // 4 cells per block
    const int64_t n_blocks = 12, n_pages = n_blocks;
    const int64_t max_cells = n_pages * page;
    const int64_t ring_blocks = 4;
    const KvSsdLayout layout = fp4 ? KvSsdLayout::fp4() : KvSsdLayout::int8();
    const size_t half = layout.half_bytes;

    ModelGeometry g;
    QsaState st{};
    st.kv_mode = 1;
    st.kv_int8 = !fp4;
    st.kv_q4 = fp4;
    st.kv_fp4 = fp4;
    st.n_pages = n_pages;
    st.n_slots = 4;
    st.max_cells = max_cells;
    st.idx_pooled_rows = max_cells / s.idx_block + 2;
    st.idx_pooled_stride = g.idx_key_dim;

    const size_t rows = (size_t) max_cells * g.n_head_kv;
    const size_t per = fp4 ? (size_t) kv_q4_bytes_per_head((int) g.head_dim) : (size_t) g.head_dim;
    std::vector<void*> device, host_mem;
    auto alloc = [&](auto& p, size_t n, bool pinned = false) {
        if (!n) return;
        void* raw = nullptr;
        if (pinned) {
            cuda_check(cudaHostAlloc(&raw, n, cudaHostAllocMapped));
            host_mem.push_back(raw);
            void* mapped = nullptr;
            cuda_check(cudaHostGetDevicePointer(&mapped, raw, 0));
            p = static_cast<std::remove_reference_t<decltype(p)>>(mapped);
        } else {
            cuda_check(cudaMalloc(&raw, n));
            device.push_back(raw);
            p = static_cast<std::remove_reference_t<decltype(p)>>(raw);
        }
    };
    if (fp4) {
        alloc(st.k_q4, (size_t) st.n_slots * page * g.n_head_kv * per);
        alloc(st.v_q4, (size_t) st.n_slots * page * g.n_head_kv * per);
        alloc(st.host.k_q4, rows * per, true);
        alloc(st.host.v_q4, rows * per, true);
    } else {
        alloc(st.k_q, (size_t) st.n_slots * page * g.n_head_kv * per);
        alloc(st.v_q, (size_t) st.n_slots * page * g.n_head_kv * per);
        alloc(st.k_scale, (size_t) st.n_slots * page * g.n_head_kv * (g.head_dim / 64) * 2);
        alloc(st.v_scale, (size_t) st.n_slots * page * g.n_head_kv * (g.head_dim / 64) * 2);
        alloc(st.host.k_q, rows * per, true);
        alloc(st.host.v_q, rows * per, true);
        alloc(st.host.k_scale, rows * (g.head_dim / 64) * 2, true);
        alloc(st.host.v_scale, rows * (g.head_dim / 64) * 2, true);
    }
    alloc(st.idx_pooled, (size_t) st.idx_pooled_rows * g.idx_key_dim * 4);
    alloc(st.page_table, (size_t) n_pages * 4);
    auto& m = st.map;
    m.page_table = st.page_table;
    m.n_blocks = n_pages;
    m.n_slots = st.n_slots;
    alloc(m.slot_block, (size_t) st.n_slots * 4);
    alloc(m.slot_stamp, (size_t) st.n_slots * 4);
    alloc(m.slot_ref, (size_t) st.n_slots * 4);
    alloc(m.miss_block, (size_t) st.n_slots * 4);
    alloc(m.miss_slot, (size_t) st.n_slots * 4);
    alloc(m.ctl, (size_t) kKvCtlInts * 4);

    KvSsdTier tier;
    std::string err;
    if (!tier.init("", n_blocks, /*n_ram_slots=*/4, /*max_miss=*/4, layout, &err)) {
        std::fprintf(stderr, "FAIL: ssd_tier_multi_restore: tier init: %s\n", err.c_str());
        std::exit(1);
    }
    std::vector<uint8_t> ring_k((size_t) ring_blocks * half), ring_v((size_t) ring_blocks * half);
    std::vector<uint16_t> ring_ks((size_t) ring_blocks * 32), ring_vs((size_t) ring_blocks * 32);
    KvHostPools ring{};
    ring.ring_blocks = ring_blocks;
    tier.attach_write_ring(ring, ring_k.data(), ring_v.data(), fp4 ? nullptr : ring_ks.data(),
                           fp4 ? nullptr : ring_vs.data());
    st.ssd_tier = &tier;

    // Commit `count` blocks of given K/V/scales through the write ring, in steps the ring can hold.
    const auto commit = [&](const std::vector<uint8_t>& k, const std::vector<uint8_t>& v,
                            const std::vector<uint16_t>& ks, const std::vector<uint16_t>& vs,
                            int64_t count) {
        for (int64_t b0 = 0; b0 < count; b0 += ring_blocks) {
            const int64_t b1 = std::min<int64_t>(count, b0 + ring_blocks);
            for (int64_t b = b0; b < b1; ++b)
                if (!tier.write_ring_put_block_host(b, k.data() + (size_t) b * half,
                                                    v.data() + (size_t) b * half,
                                                    fp4 ? nullptr : ks.data() + (size_t) b * 32,
                                                    fp4 ? nullptr : vs.data() + (size_t) b * 32)) return false;
            if (!tier.flush_committed(b1, /*cache_in_ram=*/true, /*force=*/true)) return false;
        }
        return true;
    };
    const auto make = [&](uint32_t seed, std::vector<uint8_t>& k, std::vector<uint8_t>& v,
                          std::vector<uint16_t>& ks, std::vector<uint16_t>& vs) {
        k.resize((size_t) n_blocks * half);
        v.resize((size_t) n_blocks * half);
        ks.resize((size_t) n_blocks * 32);
        vs.resize((size_t) n_blocks * 32);
        uint32_t x = seed;
        for (size_t i = 0; i < k.size(); ++i) {
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            k[i] = (uint8_t) x;
            v[i] = (uint8_t) (x >> 8);
        }
        for (size_t i = 0; i < ks.size(); ++i) {
            ks[i] = (uint16_t) (0x3100 + seed + (i & 0x3FF));
            vs[i] = (uint16_t) (0x4100 + seed + ((i * 7) & 0x3FF));
        }
    };

    std::string serr;
    // A non-aligned extent: the trailing block must travel through the write ring on the restore side.
    const int64_t upto = 9 * page + 2;

    // Conversation A goes into the tier and is saved -- the save is tier-aware, so the image holds A's
    // block-format bytes, exactly what a disk snapshot of a live tier session looks like.
    std::vector<uint8_t> a_k, a_v;
    std::vector<uint16_t> a_ks, a_vs;
    make(0x9e3779b9u, a_k, a_v, a_ks, a_vs);
    check(commit(a_k, a_v, a_ks, a_vs, n_blocks), "commit conversation A into the tier");
    ConversationKv image_a;
    check(conversation_kv_save(image_a, st, g, upto, true, serr), "save conversation A");

    // Conversation B overwrites the tier -- what the previous conversation of a live session looks like
    // when a disk restore of A arrives. reset() inside the restore must drop B entirely, not merge with it.
    // Reset before committing B: flush_committed returns without writing anything while the target is
    // <= committed_blocks, and after A every target (12) is already committed -- B would never replace
    // A in the RAM cache, and the parity check below would then pass against a tier-blind restore too.
    tier.reset();
    std::vector<uint8_t> b_k, b_v;
    std::vector<uint16_t> b_ks, b_vs;
    make(0x85ebca6bu, b_k, b_v, b_ks, b_vs);
    check(commit(b_k, b_v, b_ks, b_vs, n_blocks), "overwrite the tier with conversation B");

    // The precondition of the whole test: the tier must now really hold B, or the parity check below
    // cannot tell a fixed restore from a tier-blind one.
    ConversationKv image_b;
    check(conversation_kv_save(image_b, st, g, upto, true, serr), "save conversation B to prove the overwrite");
    std::vector<uint8_t> got_b(image_b.k.size());
    bool b_ok = !got_b.empty() && got_b.size() <= b_k.size() && image_b.k.read(got_b.data(), 0, got_b.size());
    for (size_t i = 0; b_ok && i < got_b.size(); ++i) b_ok = got_b[i] == b_k[i];
    check(b_ok, "the tier holds B after the overwrite");

    // The multi-target restore of A's image into the same session -- the path a disk restore of a
    // single-card --kv-ssd server takes (restore_cells_read -> slot_restore_cells_read).
    // The reader holds a reference to the image vector (as ImageKvRead does elsewhere in this file), so the
    // vector must outlive the reader: a braced temporary here would dangle and make layers() read garbage.
    const std::vector<ConversationKv> images{image_a};
    ImageKvRead reader(images);
    std::vector<ConversationKvTarget> targets{{&st, true}};
    cuda_check(cudaDeviceSynchronize());
    // A restore can fail at any step; print which one before exiting so the next failure names itself.
    if (!conversation_kv_restore(reader, targets, g, upto, serr)) {
        std::fprintf(stderr, "restore reason: %s\n", serr.c_str());
        check(false, "restore A over B through the disk reader");
    }

    // The regression itself: the authoritative store must now give A back, block for block, tail included.
    // A tier-blind restore would leave B's bytes there and mismatch every part but the pooled one.
    ConversationKvSource src;
    if (!conversation_kv_source(src, st, g, upto, true, serr)) {
        std::fprintf(stderr, "source reason: %s\n", serr.c_str());
        check(false, "read the restored session back");
    }
    const ConversationBuffer* want[5] = {&image_a.k, &image_a.v, &image_a.k_scale, &image_a.v_scale,
                                         &image_a.pooled};
    for (size_t i = 0; i < 5; ++i) {
        std::vector<uint8_t> got(src.parts[i].size), expected(want[i]->size());
        bool ok = got.size() == expected.size() && want[i]->read(expected.data(), 0, expected.size());
        for (uint64_t o = 0, chunk = 65543; ok && o < got.size(); o += chunk)
            ok = src.parts[i].read(o, got.data() + o, std::min<uint64_t>(chunk, got.size() - o));
        check(ok && got == expected,
              fp4 ? "nvfp4: a multi-target restore lands in the tier" : "int8: a multi-target restore lands in the tier");
    }

    tier.shutdown();
    st.ssd_tier = nullptr;
    for (void* p : device) cudaFree(p);
    for (void* p : host_mem) cudaFreeHost(p);
}


