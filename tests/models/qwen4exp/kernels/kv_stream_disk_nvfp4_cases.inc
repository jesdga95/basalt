// tests/models/qwen4exp/kernels/kv_stream_disk_nvfp4_cases.inc - NVFP4 disk KV parity cases included by
// kv_stream_disk_parity.cpp (kept in its own file to stay inside the source line limit).
#include "basalt/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "basalt/models/qwen4exp/kernels/rope_scaling.hpp"


// ---- NVFP4 disk KV (--kv-disk with --kv nvfp4): decode, prefill, ring wrap and fused append cases -----------

struct Nvfp4Pools {
    k::KvHostPools dev{};
    uint8_t* h_k4 = nullptr;
    uint8_t* h_v4 = nullptr;
    bool is_host = false;
    int64_t half_bytes = 0;

    void alloc(int64_t blocks, const k::QsaShapes& s, bool host, int64_t ring_blocks = 0) {
        is_host = host;
        const int64_t per_block = (int64_t) s.n_head_kv * s.page_size * (int64_t) k::kv_q4_bytes_per_head((int) s.head_dim);
        half_bytes = blocks * per_block;
        if (host) {
            halloc_pair<uint8_t>((size_t) half_bytes, &h_k4, &dev.k_q4);
            halloc_pair<uint8_t>((size_t) half_bytes, &h_v4, &dev.v_q4);
            dev.ring_blocks = ring_blocks;
        } else {
            dev.k_q4 = dalloc<uint8_t>((size_t) half_bytes);
            dev.v_q4 = dalloc<uint8_t>((size_t) half_bytes);
        }
    }

    void free_all() {
        if (is_host) {
            if (h_k4) cudaFreeHost(h_k4);
            if (h_v4) cudaFreeHost(h_v4);
        } else {
            if (dev.k_q4) cudaFree(dev.k_q4);
            if (dev.v_q4) cudaFree(dev.v_q4);
        }
        dev = k::KvHostPools{};
        h_k4 = h_v4 = nullptr;
    }

    k::QsaAttnPools attn(const int32_t* table) const {
        k::QsaAttnPools a{};
        a.k_q4 = dev.k_q4;
        a.v_q4 = dev.v_q4;
        a.kv_fp4 = true;
        a.page_table = table;
        return a;
    }
};

// Decode parity over 3 layers: ring wrap, VRAM eviction, disk reload, and NVFP4 attention through the streaming slots.
int test_nvfp4_decode_parity(const std::string& dir) {
    k::wait_abort_clear();
    const k::QsaShapes s = k::qsa_real_shapes();
    constexpr int L = 3;
    const int64_t N = 12000, n_blocks = (N + 3) / 4, n_slots = 2048, ring_blocks = 512;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s), NQ = 3;
    const int64_t H = s.n_head_kv, D = s.head_dim, NH = s.n_head;
    std::mt19937 rng(2024);
    std::normal_distribution<float> nd(0.f, 1.f);

    Nvfp4Pools ref[L], slots[L], ring[L];
    for (int l = 0; l < L; ++l) {
        ref[l].alloc(n_blocks, s, false);
        slots[l].alloc(n_slots, s, false);
        ring[l].alloc(ring_blocks, s, true, ring_blocks);
    }
    int32_t* ident = dalloc<int32_t>((size_t) n_blocks);
    {
        std::vector<int32_t> t((size_t) n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) t[(size_t) i] = (int32_t) i;
        ck(cudaMemcpy(ident, t.data(), t.size() * 4, cudaMemcpyHostToDevice), "ident");
    }
    k::KvStreamMap maps[L];
    for (int l = 0; l < L; ++l) maps[l] = alloc_map(n_blocks, n_slots);

    k::KvDiskBacking disk;
    std::string err;
    const int64_t staging = k::kKvDiskMaxWindowBlocks;
    int bad = 0;
    if (!disk.init(dir, L, n_blocks, s, err, ring_blocks, staging, k::kKvQ4)) {
        std::fprintf(stderr, "nvfp4 disk init failed: %s\n", err.c_str());
        return 1;
    }
    for (int l = 0; l < L; ++l) {
        if (!disk.register_layer(l, reinterpret_cast<int8_t*>(ring[l].h_k4), reinterpret_cast<int8_t*>(ring[l].h_v4),
                                 nullptr, nullptr, err)) {
            std::fprintf(stderr, "nvfp4 register_layer(%d) failed: %s\n", l, err.c_str());
            return 1;
        }
    }
    // The plan matches what the store allocates, and NVFP4 has neither scale staging nor scale tables.
    const k::KvDiskBytes plan = k::kv_disk_bytes(s, L, n_blocks, staging, k::kKvQ4);
    const k::KvDiskBytes actual = disk.actual_bytes();
    if (actual.pinned != plan.pinned || actual.pageable != plan.pageable || actual.vram != plan.vram) {
        std::fprintf(stderr, "nvfp4 kv_disk_bytes mismatch: plan=(%llu,%llu,%llu) actual=(%llu,%llu,%llu)\n",
                     (unsigned long long) plan.pinned, (unsigned long long) plan.pageable,
                     (unsigned long long) plan.vram, (unsigned long long) actual.pinned,
                     (unsigned long long) actual.pageable, (unsigned long long) actual.vram);
        ++bad;
    }
    if (plan.pageable != (uint64_t) k::kKvDiskFlushBatchBlocks * (uint64_t) k::kKvDiskPageBytes) {
        std::fprintf(stderr, "nvfp4 pageable %llu B is not the flush buffer alone\n", (unsigned long long) plan.pageable);
        ++bad;
    }

    float* kc = dalloc<float>((size_t) (H * D));
    float* vc = dalloc<float>((size_t) (H * D));
    int32_t* step = dalloc<int32_t>(k::kStepCount);
    int32_t* steps = dalloc<int32_t>((size_t) (NQ * k::kStepCount));
    int32_t* ids = dalloc<int32_t>((size_t) (NQ * cap));
    float* q = dalloc<float>((size_t) (NQ * NH * D));
    const uint64_t scr = k::qsa_decode_attn_scratch_floats(cap, s);
    float* scratch = dalloc<float>((size_t) (NQ * scr));
    float* out_ref = dalloc<float>((size_t) (NQ * NH * D));
    float* out_str = dalloc<float>((size_t) (NQ * NH * D));
    std::vector<float> hk((size_t) (H * D)), hv((size_t) (H * D)), hq((size_t) (NQ * NH * D));
    std::vector<float> a((size_t) (NQ * NH * D)), b2((size_t) (NQ * NH * D));

    int batches = 0;
    for (int64_t pos = 0; pos < N; ++pos) {
        const int32_t st[4] = {(int32_t) pos, (int32_t) (pos + 1), (int32_t) ((pos + 1) / 4), 0};
        ck(cudaMemcpy(step, st, sizeof(st), cudaMemcpyHostToDevice), "step");
        for (int l = 0; l < L; ++l) {
            for (float& x : hk) x = nd(rng) * ((pos % 13 == 0) ? 20.f : 1.f);
            for (float& x : hv) x = nd(rng);
            ck(cudaMemcpy(kc, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice), "k");
            ck(cudaMemcpy(vc, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice), "v");
            k::kv_append_q4_step(ref[l].dev.k_q4, ref[l].dev.v_q4, ident, step, kc, vc, s, nullptr, nullptr, true);
            k::kv_append_q4_step(slots[l].dev.k_q4, slots[l].dev.v_q4, maps[l].page_table, step, kc, vc, s, nullptr,
                                 &ring[l].dev, true);
            const int64_t complete = (pos + 1) / 4;
            if (complete - disk.flushed_blocks(l) >= 64) {
                ck(cudaDeviceSynchronize(), "pre-flush sync");
                if (!disk.flush_committed(l, complete, err)) {
                    std::fprintf(stderr, "nvfp4 flush_committed(%d) failed: %s\n", l, err.c_str());
                    ++bad;
                    break;
                }
            }
        }
        if (bad) break;
        if (pos % 149 != 148 && pos != N - 1) continue;

        const int n_q = 1 + (int) (rng() % NQ);
        std::vector<int32_t> hids((size_t) NQ * (size_t) cap, 0), hst((size_t) NQ * 4, 0);
        for (int t = 0; t < n_q; ++t) {
            const int64_t p = std::max<int64_t>(0, pos - (n_q - 1 - t)), n_kv = p + 1;
            const int64_t width = std::min<int64_t>(n_kv, cap);
            const std::vector<int32_t> sel = selection(n_kv, width, rng);
            std::copy(sel.begin(), sel.end(), hids.begin() + (size_t) t * (size_t) cap);
            hst[(size_t) (t * 4 + 0)] = (int32_t) p;
            hst[(size_t) (t * 4 + 1)] = (int32_t) n_kv;
            hst[(size_t) (t * 4 + 2)] = (int32_t) (n_kv / 4);
            hst[(size_t) (t * 4 + 3)] = (int32_t) width;
        }
        for (float& x : hq) x = nd(rng);
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");
        ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "q");
        for (int l = 0; l < L; ++l) {
            k::qsa_decode_attn_batch(q, ref[l].attn(ident), ids, steps, cap, s, scratch, out_ref, n_q, nullptr);
            k::kv_stream_resolve_disk(maps[l], slots[l].attn(maps[l].page_table), ring[l].dev,
                                      disk.dev_for_layer(l), l, ids, steps, n_q, cap, s, nullptr);
            k::qsa_decode_attn_batch(q, slots[l].attn(maps[l].page_table), ids, steps, cap, s, scratch, out_str, n_q,
                                     nullptr);
            ck(cudaDeviceSynchronize(), "batch sync");
            if (disk.has_error() || k::wait_abort_code() != 0) {
                std::fprintf(stderr, "nvfp4 disk error at pos %lld layer %d: %s (abort=%s)\n", (long long) pos, l,
                             disk.last_error().c_str(), k::wait_abort_text(k::wait_abort_code()).c_str());
                bad++;
                break;
            }
            ck(cudaMemcpy(a.data(), out_ref, a.size() * 4, cudaMemcpyDeviceToHost), "a");
            ck(cudaMemcpy(b2.data(), out_str, b2.size() * 4, cudaMemcpyDeviceToHost), "b2");
            if (std::memcmp(a.data(), b2.data(), a.size() * 4) != 0) {
                if (bad++ < 5)
                    std::fprintf(stderr, "  nvfp4 decode parity mismatch at pos %lld layer %d (n_q=%d)\n", (long long) pos,
                                 l, n_q);
            }
        }
        if (bad) break;
        ++batches;
    }

    const k::KvDiskCounters dc = disk.counters();
    std::printf("  nvfp4 decode parity (%d layers): %d batches, disk_reads=%llu disk_writes=%llu, failures=%d\n", L,
                batches, (unsigned long long) dc.disk_reads, (unsigned long long) dc.disk_writes, bad);
    if (batches == 0 || dc.disk_reads == 0 || dc.disk_writes == 0) {
        std::fprintf(stderr, "  nvfp4 decode parity never exercised the disk store\n");
        ++bad;
    }

    disk.release();
    for (int l = 0; l < L; ++l) {
        free_map(maps[l]);
        ref[l].free_all();
        slots[l].free_all();
        ring[l].free_all();
    }
    cudaFree(ident);
    cudaFree(kc);
    cudaFree(vc);
    cudaFree(step);
    cudaFree(steps);
    cudaFree(ids);
    cudaFree(q);
    cudaFree(scratch);
    cudaFree(out_ref);
    cudaFree(out_str);
    return bad;
}

// NVFP4 prefill staging, partial-tail rewind, prefix reuse across a rewrite, and the selected-block staging path.
int test_nvfp4_prefill_and_prefix_reuse(const std::string& dir) {
    k::wait_abort_clear();
    const k::QsaShapes s = k::qsa_real_shapes();
    constexpr int L = 2;
    const int64_t n_blocks = 1024, n_slots = 1024, ring_blocks = 256, staging = 256;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const int64_t H = s.n_head_kv, D = s.head_dim;
    const int64_t q4_row = (int64_t) k::kv_q4_bytes_per_head((int) s.head_dim);
    const int64_t half = (int64_t) s.n_head_kv * s.page_size * q4_row;   // 1152 B per K (or V) half of a block
    const int64_t cells = n_blocks * 4;
    const int64_t half_elements = cells * H * D;
    std::mt19937 rng(31);
    std::normal_distribution<float> nd(0.f, 1.f);

    Nvfp4Pools ref[L], chk[L], ring[L];
    for (int l = 0; l < L; ++l) {
        ref[l].alloc(n_blocks, s, false);
        chk[l].alloc(n_blocks, s, false);
        ring[l].alloc(ring_blocks, s, true, ring_blocks);
    }
    int32_t* ident = dalloc<int32_t>((size_t) n_blocks);
    {
        std::vector<int32_t> t((size_t) n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) t[(size_t) i] = (int32_t) i;
        ck(cudaMemcpy(ident, t.data(), t.size() * 4, cudaMemcpyHostToDevice), "ident");
    }

    k::KvDiskBacking disk;
    std::string err;
    int bad = 0;
    if (!disk.init(dir, L, n_blocks, s, err, ring_blocks, staging, k::kKvQ4)) {
        std::fprintf(stderr, "nvfp4 prefill disk init failed: %s\n", err.c_str());
        return 1;
    }
    for (int l = 0; l < L; ++l) {
        if (!disk.register_layer(l, reinterpret_cast<int8_t*>(ring[l].h_k4), reinterpret_cast<int8_t*>(ring[l].h_v4),
                                 nullptr, nullptr, err)) {
            std::fprintf(stderr, "nvfp4 prefill register_layer(%d) failed: %s\n", l, err.c_str());
            return 1;
        }
    }

    // Fill each layer's prompt pool through the batch NVFP4 append (identity layout, as the prefill stage is).
    std::vector<float> hkv((size_t) half_elements);
    float* dk = dalloc<float>((size_t) half_elements);
    float* dv = dalloc<float>((size_t) half_elements);
    auto append_range = [&](int l, int64_t pos0, int64_t T) {
        for (float& x : hkv) x = nd(rng);
        ck(cudaMemcpy(dk, hkv.data(), hkv.size() * 4, cudaMemcpyHostToDevice), "dk");
        for (float& x : hkv) x = nd(rng);
        ck(cudaMemcpy(dv, hkv.data(), hkv.size() * 4, cudaMemcpyHostToDevice), "dv");
        k::kv_append_q4(ref[l].dev.k_q4, ref[l].dev.v_q4, ident, pos0, T, dk, dv, s, nullptr, nullptr, nullptr, true);
        ck(cudaDeviceSynchronize(), "nvfp4 append sync");
    };
    for (int l = 0; l < L; ++l) append_range(l, 0, cells);
    std::vector<std::vector<uint8_t>> want(2 * L);
    auto pull = [&](int l, Nvfp4Pools& p, std::vector<std::vector<uint8_t>>& out) {
        if (out.size() < (size_t) (2 * L)) out.resize((size_t) (2 * L));
        for (int half_i = 0; half_i < 2; ++half_i) {
            std::vector<uint8_t>& dst = out[(size_t) (l * 2 + half_i)];
            dst.resize((size_t) p.half_bytes);
            ck(cudaMemcpy(dst.data(), half_i == 0 ? p.dev.k_q4 : p.dev.v_q4, dst.size(), cudaMemcpyDeviceToHost),
               "pull nvfp4 pool");
        }
    };

    // 1. flush_from_stage -> stage_to_device roundtrip, byte for byte, on both layers.
    for (int l = 0; l < L; ++l) {
        pull(l, ref[l], want);
        if (!disk.flush_from_stage(l, ref[l].attn(ident), 0, n_blocks, nullptr, err)) {
            std::fprintf(stderr, "nvfp4 flush_from_stage(%d) failed: %s\n", l, err.c_str());
            ++bad;
        }
        if (!disk.stage_to_device(l, chk[l].attn(ident), n_blocks, nullptr, err)) {
            std::fprintf(stderr, "nvfp4 stage_to_device(%d) failed: %s\n", l, err.c_str());
            ++bad;
        }
        std::vector<std::vector<uint8_t>> got;
        pull(l, chk[l], got);
        for (int half_i = 0; half_i < 2; ++half_i)
            if (got[(size_t) (l * 2 + half_i)] != want[(size_t) (l * 2 + half_i)]) {
                std::fprintf(stderr, "  nvfp4 stage roundtrip mismatch on layer %d half %d\n", l, half_i);
                ++bad;
            }
    }
    if (disk.flushed_blocks(0) != n_blocks) {
        std::fprintf(stderr, "  nvfp4 flush_from_stage left flushed_blocks %lld, want %lld\n",
                     (long long) disk.flushed_blocks(0), (long long) n_blocks);
        ++bad;
    }

    // A window at the flushed boundary has no work. If the first layer is already at a
    // shorter prefix, the other layer can still need its tail read from disk.
    {
        const auto before = disk.counters();
        bool rewound = true;
        if (!disk.prepare_decode_pos(n_blocks * s.page_size, s.page_size, rewound, err) || rewound ||
            disk.counters().disk_reads != before.disk_reads || disk.flushed_blocks(0) != n_blocks ||
            disk.flushed_blocks(1) != n_blocks) {
            std::fprintf(stderr, "  nvfp4 forward window changed the prefix: %s\n", err.c_str());
            ++bad;
        }
        disk.rewind_blocks(0, n_blocks - 1);
        const int64_t pos = (n_blocks - 1) * s.page_size + 1;
        if (!disk.prepare_decode_pos(pos, s.page_size, rewound, err) || !rewound ||
            disk.counters().disk_reads != before.disk_reads + 1 || disk.flushed_blocks(0) != n_blocks - 1 ||
            disk.flushed_blocks(1) != n_blocks - 1) {
            std::fprintf(stderr, "  nvfp4 missed a rewind on the second layer: %s\n", err.c_str());
            ++bad;
        }
    }

    // 2. Partial tail block: prepare_decode_pos rewinds it to the ring, read back from the disk page.
    {
        const int64_t pos = (n_blocks - 2) * 4 + 2;   // inside block n_blocks - 2
        bool rewound = false;
        if (!disk.prepare_decode_pos(pos, s.page_size, rewound, err)) {
            std::fprintf(stderr, "nvfp4 prepare_decode_pos failed: %s\n", err.c_str());
            ++bad;
        }
        if (!rewound || disk.flushed_blocks(0) != n_blocks - 2 || disk.flushed_blocks(L - 1) != n_blocks - 2) {
            std::fprintf(stderr, "  nvfp4 prepare_decode_pos rewound=%d flushed=%lld/%lld\n", (int) rewound,
                         (long long) disk.flushed_blocks(0), (long long) disk.flushed_blocks(L - 1));
            ++bad;
        }
        const int64_t slot = k::kv_disk_ring_slot(n_blocks - 2, ring_blocks);
        for (int l = 0; l < L; ++l) {
            std::vector<uint8_t> rk((size_t) half), rv((size_t) half);
            std::memcpy(rk.data(), ring[l].h_k4 + (size_t) slot * (size_t) half, (size_t) half);
            std::memcpy(rv.data(), ring[l].h_v4 + (size_t) slot * (size_t) half, (size_t) half);
            const std::vector<uint8_t>& wk = want[(size_t) (l * 2)];
            const std::vector<uint8_t>& wv = want[(size_t) (l * 2 + 1)];
            if (std::memcmp(rk.data(), wk.data() + (size_t) (n_blocks - 2) * (size_t) half, (size_t) half) != 0 ||
                std::memcmp(rv.data(), wv.data() + (size_t) (n_blocks - 2) * (size_t) half, (size_t) half) != 0) {
                std::fprintf(stderr, "  nvfp4 partial tail block was not reloaded into the ring (layer %d)\n", l);
                ++bad;
            }
        }
    }

    // 3. Prefix reuse: rewrite blocks [b0, n_blocks) (a changed prompt tail), rewind the flushed count as the
    //    prefill path does, flush the new blocks from the stage, and read the whole history back.
    const int64_t b0 = n_blocks / 2;
    for (int l = 0; l < L; ++l) append_range(l, b0 * 4, cells - b0 * 4);
    for (int l = 0; l < L; ++l) {
        k::QsaAttnPools src = ref[l].attn(ident);
        src.k_q4 += b0 * half;
        src.v_q4 += b0 * half;
        if (b0 < disk.flushed_blocks(l)) disk.rewind_blocks(l, b0);
        if (!disk.flush_from_stage(l, src, b0, n_blocks - b0, nullptr, err)) {
            std::fprintf(stderr, "nvfp4 prefix-reuse flush_from_stage(%d) failed: %s\n", l, err.c_str());
            ++bad;
            continue;
        }
        ck(cudaMemset(chk[l].dev.k_q4, 0x5A, (size_t) chk[l].half_bytes), "chk sentinel k");
        ck(cudaMemset(chk[l].dev.v_q4, 0x5A, (size_t) chk[l].half_bytes), "chk sentinel v");
        if (!disk.stage_to_device(l, chk[l].attn(ident), n_blocks, nullptr, err)) {
            std::fprintf(stderr, "nvfp4 prefix-reuse stage_to_device(%d) failed: %s\n", l, err.c_str());
            ++bad;
            continue;
        }
        pull(l, chk[l], want);
        std::vector<std::vector<uint8_t>> expected;
        pull(l, ref[l], expected);
        for (int half_i = 0; half_i < 2; ++half_i)
            if (want[(size_t) (l * 2 + half_i)] != expected[(size_t) (l * 2 + half_i)]) {
                std::fprintf(stderr, "  nvfp4 prefix-reuse history mismatch on layer %d half %d\n", l, half_i);
                ++bad;
            }
        if (disk.flushed_blocks(l) != n_blocks) {
            std::fprintf(stderr, "  nvfp4 prefix-reuse flushed=%lld want %lld (layer %d)\n",
                         (long long) disk.flushed_blocks(l), (long long) n_blocks, l);
            ++bad;
        }
    }

    // 4. stage_selected over the NVFP4 staging path, with and without a resident slot pool.
    {
        Nvfp4Pools slots, stage;
        slots.alloc(n_slots, s, false);
        stage.alloc(n_blocks, s, false);
        k::KvStreamMap m = alloc_map(n_blocks, n_slots);
        std::vector<int32_t> hids((size_t) cap, -1), hst(k::kStepCount, 0);
        const std::vector<int32_t> sel = selection(cells, cap - 3, rng);
        std::copy(sel.begin(), sel.end(), hids.begin());
        hst[k::kStepWidth] = (int32_t) sel.size();
        int32_t* ids = dalloc<int32_t>((size_t) cap);
        int32_t* steps = dalloc<int32_t>(k::kStepCount);
        uint32_t* mask = dalloc<uint32_t>((size_t) ((n_blocks + 31) / 32));
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");
        std::set<int32_t> selected;
        for (int32_t c : sel) selected.insert(c / 4);
        // resident pool: every block of layer 0, identity table (copied through the disk staging path)
        if (!disk.stage_to_device(0, slots.attn(ident), n_blocks, nullptr, err)) {
            std::fprintf(stderr, "nvfp4 resident fill failed: %s\n", err.c_str());
            ++bad;
        }
        pull(0, ref[0], want);
        for (int with_resident = 0; with_resident < 2; ++with_resident) {
            ck(cudaMemset(stage.dev.k_q4, 0x5A, (size_t) stage.half_bytes), "stage sentinel k");
            ck(cudaMemset(stage.dev.v_q4, 0x5A, (size_t) stage.half_bytes), "stage sentinel v");
            disk.reset_counters();
            if (!disk.stage_selected(0, stage.attn(ident), slots.attn(with_resident ? ident : nullptr), n_blocks, 1, cap,
                                     ids, steps, mask, nullptr, err)) {
                std::fprintf(stderr, "nvfp4 stage_selected failed: %s\n", err.c_str());
                ++bad;
                continue;
            }
            std::vector<uint8_t> gotk((size_t) stage.half_bytes), gotv((size_t) stage.half_bytes);
            ck(cudaMemcpy(gotk.data(), stage.dev.k_q4, gotk.size(), cudaMemcpyDeviceToHost), "stage k");
            ck(cudaMemcpy(gotv.data(), stage.dev.v_q4, gotv.size(), cudaMemcpyDeviceToHost), "stage v");
            // Blocks that must land in the stage: the selected ones, plus - when they come from disk - the short
            // gaps the read batches bridge between them (kv_disk's gap bridging). A resident block needs no read.
            std::set<int32_t> filled;
            if (with_resident) {
                filled = selected;
            } else {
                int32_t last = -1;
                for (int32_t b : selected) {
                    if (last >= 0 && b - last - 1 <= k::kKvDiskMaxGapBlocks)
                        for (int32_t g = last + 1; g < b; ++g) filled.insert(g);
                    filled.insert(b);
                    last = b;
                }
            }
            size_t wrong = 0, touched = 0;
            for (int64_t b = 0; b < n_blocks; ++b) {
                const uint8_t* gk = gotk.data() + (size_t) b * (size_t) half;
                const uint8_t* gv = gotv.data() + (size_t) b * (size_t) half;
                if (filled.count((int32_t) b)) {
                    wrong += std::memcmp(gk, want[0].data() + (size_t) b * (size_t) half, (size_t) half) != 0;
                    wrong += std::memcmp(gv, want[1].data() + (size_t) b * (size_t) half, (size_t) half) != 0;
                } else {
                    touched += std::any_of(gk, gk + half, [](uint8_t v) { return v != 0x5A; });
                    touched += std::any_of(gv, gv + half, [](uint8_t v) { return v != 0x5A; });
                }
            }
            const uint64_t reads = disk.counters().disk_reads;
            std::printf("  nvfp4 stage_selected (%zu blocks, resident %s): disk_reads=%llu wrong=%zu touched=%zu\n",
                        selected.size(), with_resident ? "used" : "off", (unsigned long long) reads, wrong, touched);
            if (wrong != 0 || touched != 0) ++bad;
            if (with_resident && reads != 0) ++bad;   // every selected block came from the resident slots
            if (!with_resident && (reads == 0 || reads > filled.size())) ++bad;   // and from disk when no slot holds it
        }
        free_map(m);
        cudaFree(ids);
        cudaFree(steps);
        cudaFree(mask);
        slots.free_all();
        stage.free_all();
    }

    disk.release();
    cudaFree(ident);
    cudaFree(dk);
    cudaFree(dv);
    for (int l = 0; l < L; ++l) {
        ref[l].free_all();
        chk[l].free_all();
        ring[l].free_all();
    }
    return bad;
}

// The live prompt path's NVFP4 disk tier: blocks written by flush_from_stage (from the staging pool), the partial
// tail block in the ring, then decode resolves that read those blocks back from disk into the VRAM slots.
int test_nvfp4_prompt_then_decode_parity(const std::string& dir) {
    k::wait_abort_clear();
    const k::QsaShapes s = k::qsa_real_shapes();
    constexpr int L = 2;
    const int64_t cells = 2046, n_blocks = 540, n_slots = 2048, ring_blocks = 256, staging = 2056;
    const int64_t b_complete = cells / 4;                 // 511 complete blocks, the tail block is partial
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s), NQ = 2;
    const int64_t H = s.n_head_kv, D = s.head_dim, NH = s.n_head;
    const int64_t q4_row = (int64_t) k::kv_q4_bytes_per_head((int) s.head_dim);
    const int64_t half = (int64_t) s.n_head_kv * s.page_size * q4_row;
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.f, 1.f);

    Nvfp4Pools ref[L], slots[L], ring[L];
    for (int l = 0; l < L; ++l) {
        ref[l].alloc(n_blocks, s, false);
        slots[l].alloc(n_slots, s, false);
        ring[l].alloc(ring_blocks, s, true, ring_blocks);
    }
    int32_t* ident = dalloc<int32_t>((size_t) n_blocks);
    {
        std::vector<int32_t> t((size_t) n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) t[(size_t) i] = (int32_t) i;
        ck(cudaMemcpy(ident, t.data(), t.size() * 4, cudaMemcpyHostToDevice), "ident");
    }
    k::KvStreamMap maps[L];
    for (int l = 0; l < L; ++l) maps[l] = alloc_map(n_blocks, n_slots);

    k::KvDiskBacking disk;
    std::string err;
    int bad = 0;
    if (!disk.init(dir, L, n_blocks, s, err, ring_blocks, staging, k::kKvQ4)) {
        std::fprintf(stderr, "nvfp4 prompt disk init failed: %s\n", err.c_str());
        return 1;
    }
    for (int l = 0; l < L; ++l)
        if (!disk.register_layer(l, reinterpret_cast<int8_t*>(ring[l].h_k4), reinterpret_cast<int8_t*>(ring[l].h_v4),
                                 nullptr, nullptr, err)) {
            std::fprintf(stderr, "nvfp4 prompt register_layer(%d) failed: %s\n", l, err.c_str());
            return 1;
        }

    // the prompt: cells [0, cells) appended into each layer's pool (identity layout, as the prefill stage is)
    std::vector<float> hkv((size_t) (cells * H * D));
    float* dk = dalloc<float>((size_t) (cells * H * D));
    float* dv = dalloc<float>((size_t) (cells * H * D));
    for (int l = 0; l < L; ++l) {
        for (float& x : hkv) x = nd(rng);
        ck(cudaMemcpy(dk, hkv.data(), hkv.size() * 4, cudaMemcpyHostToDevice), "dk");
        for (float& x : hkv) x = nd(rng);
        ck(cudaMemcpy(dv, hkv.data(), hkv.size() * 4, cudaMemcpyHostToDevice), "dv");
        k::kv_append_q4(ref[l].dev.k_q4, ref[l].dev.v_q4, ident, 0, cells, dk, dv, s, nullptr, nullptr, nullptr, true);
        ck(cudaDeviceSynchronize(), "prompt append sync");
        if (!disk.flush_from_stage(l, ref[l].attn(ident), 0, b_complete, nullptr, err)) {
            std::fprintf(stderr, "nvfp4 prompt flush_from_stage(%d) failed: %s\n", l, err.c_str());
            ++bad;
        }
        if (!disk.copy_tail_block_to_ring(l, ref[l].attn(ident), b_complete, nullptr, err)) {
            std::fprintf(stderr, "nvfp4 prompt copy_tail_block_to_ring(%d) failed: %s\n", l, err.c_str());
            ++bad;
        }
    }
    // the disk holds [0, b_complete); blocks before the tail must round-trip byte for byte
    for (int l = 0; l < L; ++l) {
        std::vector<uint8_t> got((size_t) ref[l].half_bytes);
        ck(cudaMemcpy(got.data(), ref[l].dev.k_q4, got.size(), cudaMemcpyDeviceToHost), "want k");
        Nvfp4Pools tmp;
        tmp.alloc(n_blocks, s, false);
        if (!disk.stage_to_device(l, tmp.attn(ident), b_complete, nullptr, err)) {
            std::fprintf(stderr, "nvfp4 prompt stage_to_device(%d) failed: %s\n", l, err.c_str());
            ++bad;
        }
        std::vector<uint8_t> got2((size_t) ref[l].half_bytes);
        ck(cudaMemcpy(got2.data(), tmp.dev.k_q4, got2.size(), cudaMemcpyDeviceToHost), "got k");
        for (int64_t b = 0; b < b_complete; ++b)
            if (std::memcmp(got.data() + (size_t) b * (size_t) half, got2.data() + (size_t) b * (size_t) half,
                            (size_t) half) != 0) {
                if (bad++ < 5) std::fprintf(stderr, "  nvfp4 prompt: disk block %lld differs\n", (long long) b);
            }
        tmp.free_all();
    }

    // decode: positions cells, cells + 1, ... appended to ref (no host) and to slots + ring; resolve through disk.
    float* kc = dalloc<float>((size_t) (H * D));
    float* vc = dalloc<float>((size_t) (H * D));
    int32_t* step = dalloc<int32_t>(k::kStepCount);
    int32_t* steps = dalloc<int32_t>((size_t) (NQ * k::kStepCount));
    int32_t* ids = dalloc<int32_t>((size_t) (NQ * cap));
    float* q = dalloc<float>((size_t) (NQ * NH * D));
    const uint64_t scr = k::qsa_decode_attn_scratch_floats(cap, s);
    float* scratch = dalloc<float>((size_t) (NQ * scr));
    float* out_ref = dalloc<float>((size_t) (NQ * NH * D));
    float* out_str = dalloc<float>((size_t) (NQ * NH * D));
    std::vector<float> hk((size_t) (H * D)), hv((size_t) (H * D)), hq((size_t) (NQ * NH * D));
    std::vector<float> a((size_t) (NQ * NH * D)), b2((size_t) (NQ * NH * D));
    std::vector<uint8_t> slot_bytes((size_t) slots[0].half_bytes), ref_bytes((size_t) ref[0].half_bytes);

    const int64_t N = 40;
    int batches = 0;
    for (int64_t pos = cells; pos < cells + N; ++pos) {
        if (pos % 7 == 0 || pos == cells) {
            bool rewound = false;
            if (!disk.prepare_decode_pos(pos, s.page_size, rewound, err)) {
                std::fprintf(stderr, "nvfp4 prompt prepare_decode_pos failed: %s\n", err.c_str());
                ++bad;
            }
            if (rewound) for (int l = 0; l < L; ++l) k::kv_stream_reset(maps[l], nullptr);
        }
        const int32_t st[4] = {(int32_t) pos, (int32_t) (pos + 1), (int32_t) ((pos + 1) / 4), 0};
        ck(cudaMemcpy(step, st, sizeof(st), cudaMemcpyHostToDevice), "step");
        for (int l = 0; l < L; ++l) {
            for (float& x : hk) x = nd(rng);
            for (float& x : hv) x = nd(rng);
            ck(cudaMemcpy(kc, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice), "k");
            ck(cudaMemcpy(vc, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice), "v");
            k::kv_append_q4_step(ref[l].dev.k_q4, ref[l].dev.v_q4, ident, step, kc, vc, s, nullptr, nullptr, true);
            k::kv_append_q4_step(slots[l].dev.k_q4, slots[l].dev.v_q4, maps[l].page_table, step, kc, vc, s, nullptr,
                                 &ring[l].dev, true);
        }
        if (pos % 5 != 0) continue;
        const int n_q = 1 + (int) (rng() % NQ);
        std::vector<int32_t> hids((size_t) NQ * (size_t) cap, 0), hst((size_t) NQ * 4, 0);
        for (int t = 0; t < n_q; ++t) {
            const int64_t p = pos - (n_q - 1 - t), n_kv = p + 1;
            const int64_t width = std::min<int64_t>(n_kv, cap);
            const std::vector<int32_t> sel = selection(n_kv, width, rng);
            std::copy(sel.begin(), sel.end(), hids.begin() + (size_t) t * (size_t) cap);
            hst[(size_t) (t * 4 + 0)] = (int32_t) p;
            hst[(size_t) (t * 4 + 1)] = (int32_t) n_kv;
            hst[(size_t) (t * 4 + 2)] = (int32_t) (n_kv / 4);
            hst[(size_t) (t * 4 + 3)] = (int32_t) width;
        }
        for (float& x : hq) x = nd(rng);
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");
        ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "q");
        for (int l = 0; l < L; ++l) {
            k::qsa_decode_attn_batch(q, ref[l].attn(ident), ids, steps, cap, s, scratch, out_ref, n_q, nullptr);
            k::kv_stream_resolve_disk(maps[l], slots[l].attn(maps[l].page_table), ring[l].dev,
                                      disk.dev_for_layer(l), l, ids, steps, n_q, cap, s, nullptr);
            k::qsa_decode_attn_batch(q, slots[l].attn(maps[l].page_table), ids, steps, cap, s, scratch, out_str, n_q,
                                     nullptr);
            ck(cudaDeviceSynchronize(), "decode sync");
            if (disk.has_error() || k::wait_abort_code() != 0) {
                const k::KvStreamCounters cs = k::kv_stream_counters(maps[l]);
                std::fprintf(stderr, "nvfp4 prompt disk error at pos %lld layer %d: has_err=%d abort=%s (%llu) "
                             "overflow=%d misses=%llu lookups=%llu err='%s'\n", (long long) pos, l,
                             (int) disk.has_error(), k::wait_abort_text(k::wait_abort_code()).c_str(),
                             (unsigned long long) k::wait_abort_code(), (int) cs.overflow,
                             (unsigned long long) cs.misses, (unsigned long long) cs.lookups,
                             disk.last_error().c_str());
                ++bad;
                break;
            }
            ck(cudaMemcpy(a.data(), out_ref, a.size() * 4, cudaMemcpyDeviceToHost), "a");
            ck(cudaMemcpy(b2.data(), out_str, b2.size() * 4, cudaMemcpyDeviceToHost), "b2");
            if (std::memcmp(a.data(), b2.data(), a.size() * 4) != 0) {
                if (bad++ < 3) std::fprintf(stderr, "  nvfp4 prompt decode mismatch at pos %lld layer %d\n",
                                            (long long) pos, l);
            }
            // the resolved slot bytes against the reference block bytes
            std::vector<int32_t> pt((size_t) n_blocks);
            ck(cudaMemcpy(pt.data(), maps[l].page_table, pt.size() * 4, cudaMemcpyDeviceToHost), "pt");
            ck(cudaMemcpy(slot_bytes.data(), slots[l].dev.k_q4, slot_bytes.size(), cudaMemcpyDeviceToHost), "slot k");
            ck(cudaMemcpy(ref_bytes.data(), ref[l].dev.k_q4, ref_bytes.size(), cudaMemcpyDeviceToHost), "ref k");
            for (int64_t b = 0; b < n_blocks; ++b) {
                const int32_t sl = pt[(size_t) b];
                if (sl < 0) continue;
                if (std::memcmp(slot_bytes.data() + (size_t) sl * (size_t) half,
                                ref_bytes.data() + (size_t) b * (size_t) half, (size_t) half) != 0) {
                    if (bad++ < 5)
                        std::fprintf(stderr, "  nvfp4 prompt: slot block mismatch: block %lld slot %d layer %d\n",
                                     (long long) b, sl, l);
                    break;
                }
            }
        }
        if (bad) break;
        ++batches;
    }
    std::printf("  nvfp4 prompt-then-decode (%d layers, %lld prompt cells): %d batches, failures=%d\n", L,
                (long long) cells, batches, bad);

    disk.release();
    for (int l = 0; l < L; ++l) {
        free_map(maps[l]);
        ref[l].free_all();
        slots[l].free_all();
        ring[l].free_all();
    }
    cudaFree(ident);
    cudaFree(dk);
    cudaFree(dv);
    cudaFree(kc);
    cudaFree(vc);
    cudaFree(step);
    cudaFree(steps);
    cudaFree(ids);
    cudaFree(q);
    cudaFree(scratch);
    cudaFree(out_ref);
    cudaFree(out_str);
    return bad;
}


// The fused NVFP4 decode append (`qsa_dec_kv_post`) on a disk tier's host ring: the cell goes to ring block
// `block % ring_blocks`, never to the identity block, and never outside the ring's allocation.
int test_nvfp4_fused_post_ring() {
    const k::QsaShapes s = k::qsa_real_shapes();
    constexpr int64_t ring_blocks = 16, max_blocks = 200;
    const int64_t H = s.n_head_kv, D = s.head_dim;
    const int64_t q4_row = (int64_t) k::kv_q4_bytes_per_head((int) s.head_dim);
    const int64_t half = H * s.page_size * q4_row;          // bytes per K (or V) block
    const int64_t ring_half = ring_blocks * half;
    const size_t guard = 4096;
    std::mt19937 rng(808);
    std::normal_distribution<float> nd(0.f, 1.f);

    // guard-padded mapped host arrays: [guard][blocks][guard]
    auto alloc = [&](size_t payload, uint8_t** h_out, uint8_t** d_out) {
        uint8_t* h = nullptr; uint8_t* d = nullptr;
        ck(cudaHostAlloc((void**) &h, payload + 2 * guard, cudaHostAllocMapped | cudaHostAllocPortable), "ring alloc");
        std::memset(h, 0xA5, payload + 2 * guard);
        ck(cudaHostGetDevicePointer((void**) &d, h, 0), "ring devptr");
        *h_out = h; *d_out = d;
    };
    auto payload_at = [&](uint8_t* base) { return base + guard; };
    uint8_t *hk = nullptr, *dk = nullptr, *hv = nullptr, *dv = nullptr;
    alloc((size_t) ring_half, &hk, &dk);
    alloc((size_t) ring_half, &hv, &dv);
    k::KvHostPools host;
    host.k_q4 = payload_at(dk);
    host.v_q4 = payload_at(dv);
    host.ring_blocks = ring_blocks;

    // reference: the same cell through the per-token append kernel on a linear (non-ring) host copy
    uint8_t *rk = nullptr, *rdk = nullptr, *rv = nullptr, *rdv = nullptr;
    alloc((size_t) max_blocks * (size_t) half, &rk, &rdk);
    alloc((size_t) max_blocks * (size_t) half, &rv, &rdv);
    k::KvHostPools ref_host;
    ref_host.k_q4 = payload_at(rdk);
    ref_host.v_q4 = payload_at(rdv);
    ref_host.ring_blocks = 0;

    int32_t* neg = dalloc<int32_t>((size_t) max_blocks);
    {
        std::vector<int32_t> t((size_t) max_blocks, -1);   // nothing resident: the host copy is the only destination
        ck(cudaMemcpy(neg, t.data(), t.size() * 4, cudaMemcpyHostToDevice), "neg table");
    }
    uint8_t* dummy_k = dalloc<uint8_t>((size_t) max_blocks * (size_t) half);
    uint8_t* dummy_v = dalloc<uint8_t>((size_t) max_blocks * (size_t) half);
    float* knorm = dalloc<float>((size_t) D);
    float* kcur = dalloc<float>((size_t) (H * D));
    float* vcur = dalloc<float>((size_t) (H * D));
    int32_t* pos_k = dalloc<int32_t>((size_t) H);
    int32_t* steps = dalloc<int32_t>(k::kStepCount);
    std::vector<float> hkf((size_t) (H * D)), hvf((size_t) (H * D)), hn((size_t) D, 1.0f);
    ck(cudaMemcpy(knorm, hn.data(), hn.size() * 4, cudaMemcpyHostToDevice), "knorm");

    int bad = 0;
    const int64_t probe_blocks[] = {3, 19, 130, 131};
    for (int64_t blk : probe_blocks) {
        const int64_t pos = blk * s.page_size + 2;
        for (float& x : hkf) x = nd(rng);
        for (float& x : hvf) x = nd(rng);
        ck(cudaMemcpy(kcur, hkf.data(), hkf.size() * 4, cudaMemcpyHostToDevice), "kcur");
        ck(cudaMemcpy(vcur, hvf.data(), hvf.size() * 4, cudaMemcpyHostToDevice), "vcur");
        std::vector<int32_t> hpv((size_t) H, (int32_t) pos);
        ck(cudaMemcpy(pos_k, hpv.data(), hpv.size() * 4, cudaMemcpyHostToDevice), "pos_k");
        const int32_t st[4] = {(int32_t) pos, (int32_t) (pos + 1), (int32_t) (pos / s.page_size), 0};
        ck(cudaMemcpy(steps, st, sizeof(st), cudaMemcpyHostToDevice), "steps");

        // the fused decode append (K norm + RoPE + FWHT + pack, V FWHT + pack, one launch)
        k::QsaDecKvPost a;
        a.kcur = kcur; a.vcur = vcur; a.pos_k = pos_k; a.k_norm = knorm; a.steps = steps;
        a.k_q4 = dummy_k; a.v_q4 = dummy_v; a.kv_fp4 = true;
        a.page_table = neg;
        a.host = host;
        a.part = 1;   // the K/V rows only: this probe has no indexer buffers
        k::qsa_dec_kv_post(a, 1, s, k::rope_scaling(), nullptr);
        ck(cudaDeviceSynchronize(), "fused post sync");

        // the reference: the same launch into a linear (non-ring) host copy, where the cell lands at block `blk`
        k::QsaDecKvPost r = a;
        r.host = ref_host;
        ck(cudaMemcpy(kcur, hkf.data(), hkf.size() * 4, cudaMemcpyHostToDevice), "kcur ref");
        ck(cudaMemcpy(vcur, hvf.data(), hvf.size() * 4, cudaMemcpyHostToDevice), "vcur ref");
        k::qsa_dec_kv_post(r, 1, s, k::rope_scaling(), nullptr);
        ck(cudaDeviceSynchronize(), "ref post sync");

        const int64_t slot = k::kv_disk_ring_slot(blk, ring_blocks);
        std::vector<uint8_t> got_k((size_t) half), got_v((size_t) half), ref_k((size_t) half), ref_v((size_t) half);
        ck(cudaMemcpy(got_k.data(), payload_at(dk) + (size_t) slot * (size_t) half, (size_t) half,
                      cudaMemcpyDeviceToHost), "got k");
        ck(cudaMemcpy(got_v.data(), payload_at(dv) + (size_t) slot * (size_t) half, (size_t) half,
                      cudaMemcpyDeviceToHost), "got v");
        ck(cudaMemcpy(ref_k.data(), payload_at(rdk) + (size_t) blk * (size_t) half, (size_t) half,
                      cudaMemcpyDeviceToHost), "ref k");
        ck(cudaMemcpy(ref_v.data(), payload_at(rdv) + (size_t) blk * (size_t) half, (size_t) half,
                      cudaMemcpyDeviceToHost), "ref v");
        if (got_k != ref_k || got_v != ref_v) {
            std::fprintf(stderr, "  nvfp4 fused post: block %lld (ring slot %lld) does not hold the appended row\n",
                         (long long) blk, (long long) slot);
            ++bad;
        }
        // the guard regions must stay untouched (the ring is the whole host allocation a disk tier gives a layer)
        std::vector<uint8_t> g1(guard), g2(guard);
        ck(cudaMemcpy(g1.data(), hk, guard, cudaMemcpyDeviceToHost), "guard lo");
        ck(cudaMemcpy(g2.data(), hk + guard + ring_half, guard, cudaMemcpyDeviceToHost), "guard hi");
        for (uint8_t v : g1) bad += v != 0xA5;
        for (uint8_t v : g2) bad += v != 0xA5;
    }
    std::printf("  nvfp4 fused decode append on a %lld-block host ring: failures=%d\n", (long long) ring_blocks, bad);
    cudaFreeHost(hk); cudaFreeHost(hv); cudaFreeHost(rk); cudaFreeHost(rv);
    cudaFree(neg); cudaFree(dummy_k); cudaFree(dummy_v); cudaFree(knorm); cudaFree(kcur); cudaFree(vcur);
    cudaFree(pos_k); cudaFree(steps);
    return bad;
}
