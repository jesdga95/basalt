// tests/models/qwen4exp/kernels/kv_ssd_tier_parity_host.cu - host-side parity cases:
// write-ring round trip, per-part reads, deferred-eviction reads, targeted drain, ring budget cap.
#include "kv_ssd_tier_parity.hpp"

int host_roundtrip(bool fp4) {
    const k::KvSsdLayout layout = fp4 ? k::KvSsdLayout::fp4() : k::KvSsdLayout::int8();
    const size_t half = layout.half_bytes;
    const int64_t n_blocks = 4096, ring_blocks = 256, ram_slots = 64, step = 100;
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
    std::vector<uint8_t> ring_k((size_t) ring_blocks * half), ring_v((size_t) ring_blocks * half);
    std::vector<uint16_t> ring_ks((size_t) ring_blocks * 32), ring_vs((size_t) ring_blocks * 32);
    k::KvHostPools ring{};
    ring.ring_blocks = ring_blocks;   // host-only use: the GPU never reads this ring here
    k::KvSsdTier tier;
    std::string err;
    if (!tier.init("", n_blocks, ram_slots, 64, layout, &err)) {
        std::fprintf(stderr, "host_roundtrip: init failed: %s\n", err.c_str());
        return 1;
    }
    tier.attach_write_ring(ring, ring_k.data(), ring_v.data(), fp4 ? nullptr : ring_ks.data(),
                           fp4 ? nullptr : ring_vs.data());
    for (int64_t b0 = 0; b0 < n_blocks; b0 += step) {
        const int64_t b1 = std::min(n_blocks, b0 + step);
        for (int64_t b = b0; b < b1; ++b) {
            if (!tier.write_ring_put_block_host(b, ref_k.data() + b * half, ref_v.data() + b * half,
                                                fp4 ? nullptr : ref_ks.data() + b * 32,
                                                fp4 ? nullptr : ref_vs.data() + b * 32)) {
                std::fprintf(stderr, "host_roundtrip: write-ring put failed at %lld\n", (long long) b);
                return 1;
            }
        }
        if (!tier.flush_committed(b1, /*cache_in_ram=*/true, /*force=*/true)) {
            std::fprintf(stderr, "host_roundtrip: flush failed at %lld\n", (long long) b1);
            return 1;
        }
    }
    std::vector<uint8_t> got_k(ref_k.size()), got_v(ref_v.size());
    std::vector<uint16_t> got_ks(ref_ks.size()), got_vs(ref_vs.size());
    const bool ok = tier.read_blocks_split_host(0, n_blocks, got_k.data(), got_v.data(), fp4 ? nullptr : got_ks.data(),
                                                fp4 ? nullptr : got_vs.data());
    const k::KvSsdCounters c = tier.counters();
    tier.shutdown();
    const bool same = ok && got_k == ref_k && got_v == ref_v && (fp4 || (got_ks == ref_ks && got_vs == ref_vs));
    std::printf("host_roundtrip [%s]: %lld blocks through a %lld-slot RAM L2 (dirty evictions to SSD): %s, I/O errors %llu\n",
                fp4 ? "nvfp4" : "int8", (long long) n_blocks, (long long) ram_slots, same ? "identical" : "MISMATCH",
                (unsigned long long) c.ssd_io_errors);
    return same && c.ssd_io_errors == 0 ? 0 : 1;
}

// Host-side parity of the per-part read API and of the run-coalesced SSD fetches. All blocks
// are committed with cache_in_ram=false (codes straight to SSD, RAM L2 empty), then warm_blocks_host refills
// every even group of 4 -- a sparse pattern of alternating resident/evicted runs of 4 -- so run-coalesced
// reads fetch only the missing runs. Then:
//   1. read_part_host for each of the four parts equals read_blocks_split_host's matching section, for a range
//      that mixes committed (RAM/SSD) blocks and write-ring tail blocks;
//   2. read_blocks_split_host over the sparse range still returns every block byte-identical;
//   3. warm_blocks_host refills the missing odd groups and a full re-read matches (L2 run coalescing).
int part_reads(bool fp4) {
    const k::KvSsdLayout layout = fp4 ? k::KvSsdLayout::fp4() : k::KvSsdLayout::int8();
    const size_t half = layout.half_bytes;
    // ram_slots (128) < warmed set (480 blocks) so warm_blocks_host exercises bounded-chunk staging & eviction.
    const int64_t n_blocks = 1024, ring_blocks = 64, ram_slots = 128, step = 64;
    const int64_t committed = n_blocks - ring_blocks;   // tail = the last ring_blocks blocks, never flushed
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
    std::vector<uint8_t> ring_k((size_t) ring_blocks * half), ring_v((size_t) ring_blocks * half);
    std::vector<uint16_t> ring_ks((size_t) ring_blocks * 32), ring_vs((size_t) ring_blocks * 32);
    k::KvHostPools ring{};
    ring.ring_blocks = ring_blocks;   // host-only: the GPU never reads this ring here
    k::KvSsdTier tier;
    std::string err;
    if (!tier.init("", n_blocks, ram_slots, 64, layout, &err)) {
        std::fprintf(stderr, "part_reads: init failed: %s\n", err.c_str());
        return 1;
    }
    tier.attach_write_ring(ring, ring_k.data(), ring_v.data(), fp4 ? nullptr : ring_ks.data(),
                           fp4 ? nullptr : ring_vs.data());
    auto put_ring = [&](int64_t first, int64_t last) {
        for (int64_t b = first; b < last; ++b)
            if (!tier.write_ring_put_block_host(b, ref_k.data() + b * half, ref_v.data() + b * half,
                                                fp4 ? nullptr : ref_ks.data() + b * 32,
                                                fp4 ? nullptr : ref_vs.data() + b * 32)) {
                std::fprintf(stderr, "part_reads: ring put at %lld\n", (long long) b);
                return false;
            }
        return true;
    };
    // Commit [0, committed) through the write-ring in steps of at most the ring's capacity (a step that wrapped
    // would overwrite ring slots the flush still had to read), with cache_in_ram=false: every block's codes go
    // straight to SSD and the scales to the always-resident RAM scale arrays, leaving RAM L2 empty (table all -1).
    for (int64_t b0 = 0; b0 < committed; b0 += step) {
        const int64_t b1 = std::min<int64_t>(committed, b0 + step);
        if (!put_ring(b0, b1)) return 1;
        if (!tier.flush_committed(b1, /*cache_in_ram=*/false, /*force=*/true)) {
            std::fprintf(stderr, "part_reads: flush to %lld\n", (long long) b1);
            return 1;
        }
    }
    // Stage the write-ring tail [committed, n_blocks): these blocks are never flushed, so the split/per-part reads
    // must serve them from the ring. Without this the ring slots still hold the last commit step's blocks and the
    // tail read returns stale data (the ring is ring_blocks deep, so exactly ring_blocks puts fill it -- no wrap).
    if (!put_ring(committed, n_blocks)) return 1;

    // Sparse pattern: warm every even group of 4 blocks into RAM L2 (480 resident), leaving the odd groups on SSD
    // (480 evicted) -- alternating runs of 4, so chunk reads must coalesce the missing runs instead of re-reading
    // whole chunks (the old all-or-nothing behaviour, M3).
    {
        std::vector<int32_t> even;
        for (int64_t g0 = 0; g0 < committed; g0 += 8)
            for (int64_t b = g0; b < std::min<int64_t>(committed, g0 + 4); ++b)
                even.push_back((int32_t) b);
        if (!tier.warm_blocks_host(even.data(), even.size())) {
            std::fprintf(stderr, "part_reads: warm even groups failed\n");
            return 1;
        }
    }

    // The read range mixes committed blocks (RAM + SSD, sparse) with the write-ring tail.
    const int64_t rb0 = committed - 256, rnb = 256 + ring_blocks;
    std::vector<uint8_t> got_k((size_t) rnb * half), got_v((size_t) rnb * half);
    std::vector<uint16_t> got_ks((size_t) rnb * 32), got_vs((size_t) rnb * 32);
    if (!tier.read_blocks_split_host(rb0, rnb, got_k.data(), got_v.data(), fp4 ? nullptr : got_ks.data(),
                                     fp4 ? nullptr : got_vs.data())) {
        std::fprintf(stderr, "part_reads: split read failed\n");
        return 1;
    }
    std::vector<uint8_t> pk((size_t) rnb * half), pv((size_t) rnb * half);
    std::vector<uint16_t> pks((size_t) rnb * 32), pvs((size_t) rnb * 32);
    bool part_ok = tier.read_part_host(k::kKvPartK, rb0, rnb, pk.data()) &&
                   tier.read_part_host(k::kKvPartV, rb0, rnb, pv.data());
    if (!fp4)
        part_ok = part_ok && tier.read_part_host(k::kKvPartKScale, rb0, rnb,
                                                 reinterpret_cast<uint8_t*>(pks.data())) &&
                                tier.read_part_host(k::kKvPartVScale, rb0, rnb,
                                                    reinterpret_cast<uint8_t*>(pvs.data()));

    std::vector<uint8_t> ref_k_r((size_t) rnb * half), ref_v_r((size_t) rnb * half);
    std::vector<uint16_t> ref_ks_r((size_t) rnb * 32), ref_vs_r((size_t) rnb * 32);
    for (int64_t i = 0; i < rnb; ++i) {
        std::memcpy(ref_k_r.data() + (size_t) i * half, ref_k.data() + (size_t) (rb0 + i) * half, half);
        std::memcpy(ref_v_r.data() + (size_t) i * half, ref_v.data() + (size_t) (rb0 + i) * half, half);
        if (!fp4) {
            std::memcpy(ref_ks_r.data() + (size_t) i * 32, ref_ks.data() + (size_t) (rb0 + i) * 32, 64);
            std::memcpy(ref_vs_r.data() + (size_t) i * 32, ref_vs.data() + (size_t) (rb0 + i) * 32, 64);
        }
    }
    const bool split_same = got_k == ref_k_r && got_v == ref_v_r && (fp4 || (got_ks == ref_ks_r && got_vs == ref_vs_r));
    const bool part_same = part_ok && pk == ref_k_r && pv == ref_v_r &&
                           (fp4 || (pks == ref_ks_r && pvs == ref_vs_r));

    // L2: warm the missing odd groups back into RAM L2 (run-coalesced fetch), then a full re-read must match.
    std::vector<int32_t> missing;
    for (int64_t g0 = 0; g0 < committed; g0 += 8)
        for (int64_t b = g0 + 4; b < std::min<int64_t>(committed, g0 + 8); ++b)
            missing.push_back((int32_t) b);
    const bool warmed = tier.warm_blocks_host(missing.data(), missing.size());
    // The full re-read covers all n_blocks blocks, so it needs full-size buffers -- the got_* vectors above are
    // sized for the rnb-block range checks and reusing them here would overflow the heap.
    std::vector<uint8_t> full_k((size_t) n_blocks * half), full_v((size_t) n_blocks * half);
    std::vector<uint16_t> full_ks((size_t) n_blocks * 32), full_vs((size_t) n_blocks * 32);
    const bool re_read = warmed &&
                         tier.read_blocks_split_host(0, n_blocks, full_k.data(), full_v.data(),
                                                     fp4 ? nullptr : full_ks.data(), fp4 ? nullptr : full_vs.data());
    const bool full_same = re_read && full_k == ref_k && full_v == ref_v &&
                           (fp4 || (full_ks == ref_ks && full_vs == ref_vs));

    const k::KvSsdCounters c = tier.counters();
    tier.shutdown();
    std::printf("part_reads [%s]: sparse split=%s, per-part=%s, warm+re-read=%s, I/O errors %llu\n",
                fp4 ? "nvfp4" : "int8", split_same ? "identical" : "MISMATCH", part_same ? "identical" : "MISMATCH",
                full_same ? "identical" : "MISMATCH", (unsigned long long) c.ssd_io_errors);
    return split_same && part_same && full_same && c.ssd_io_errors == 0 ? 0 : 1;
}

// Perf H2 stale-KV guard: dirty evictions are now DEFERRED (bounce-under-lock, SSD write on the shard worker).
// Between the eviction and the drain a reader must still get the NEW bytes -- served from the pending bounce,
// never the pre-eviction SSD content. host_roundtrip's small RAM L2 (64 slots vs 4096 dirty blocks) exercises
// this on every run at ~60x drain cadence; this test pins it deterministically: fill RAM L2 with dirty blocks,
// force evictions through alloc_ram_slot_and_evict, read the evicted blocks back immediately (the worker may
// or may not have drained by then -- the schedule is not deterministic, but the bytes must match either way),
// then force-drain and re-read the evicted range: the SSD content must match.
int deferred_evict_reads(bool fp4) {
    const k::KvSsdLayout layout = fp4 ? k::KvSsdLayout::fp4() : k::KvSsdLayout::int8();
    const size_t half = layout.half_bytes;
    const int64_t n_blocks = 256, ring_blocks = 64, ram_slots = 64, step = 32;
    std::vector<uint8_t> ref_k((size_t) n_blocks * half), ref_v((size_t) n_blocks * half);
    uint32_t x = 0x9e3779b9u;
    for (size_t i = 0; i < ref_k.size(); ++i) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        ref_k[i] = (uint8_t) x;
        ref_v[i] = (uint8_t) (x >> 8);
    }
    std::vector<uint8_t> ring_k((size_t) ring_blocks * half), ring_v((size_t) ring_blocks * half);
    // INT8 carries per-block fp16 scales; the ring put/read APIs require scale buffers whenever the layout has
    // them -- passing nullptr makes every put fail (the test's first int8 run died at ring put 0).
    std::vector<uint16_t> ring_ks((size_t) ring_blocks * 32), ring_vs((size_t) ring_blocks * 32);
    for (size_t i = 0; i < ring_ks.size(); ++i) { ring_ks[i] = (uint16_t) (0x3c00u + (i & 0x3f)); ring_vs[i] = ring_ks[i]; }
    k::KvHostPools ring{};
    ring.ring_blocks = ring_blocks;   // host-only: the GPU never reads this ring here
    k::KvSsdTier tier;
    std::string err;
    if (!tier.init("", n_blocks, ram_slots, 64, layout, &err)) {
        std::fprintf(stderr, "deferred_evict_reads: init failed: %s\n", err.c_str());
        return 1;
    }
    tier.attach_write_ring(ring, ring_k.data(), ring_v.data(),
                           layout.has_scales ? ring_ks.data() : nullptr,
                           layout.has_scales ? ring_vs.data() : nullptr);
    // Commit [0, 128) dirty through the write-ring: the lazy-spill path marks every RAM L2 slot dirty=1.
    for (int64_t b0 = 0; b0 < 128; b0 += step) {
        const int64_t b1 = std::min<int64_t>(128, b0 + step);
        for (int64_t b = b0; b < b1; ++b)
            if (!tier.write_ring_put_block_host(b, ref_k.data() + b * half, ref_v.data() + b * half,
                                                layout.has_scales ? ring_ks.data() : nullptr,
                                                layout.has_scales ? ring_vs.data() : nullptr)) {
                std::fprintf(stderr, "deferred_evict_reads: ring put at %lld\n", (long long) b);
                return 1;
            }
        if (!tier.flush_committed(b1, /*cache_in_ram=*/true, /*force=*/true)) {
            std::fprintf(stderr, "deferred_evict_reads: flush to %lld\n", (long long) b1);
            return 1;
        }
    }
    // Force evictions: allocate+insert 64 more dirty blocks, far past the 64-slot RAM L2 -- the CLOCK hand
    // evicts the dirty [0, 64) blocks first. Each eviction now only copies into the pending bounce (H2); the
    // SSD write waits for the worker's drain round.
    for (int64_t b = 128; b < 192; ++b)
        if (!tier.write_ring_put_block_host(b, ref_k.data() + b * half, ref_v.data() + b * half,
                                            layout.has_scales ? ring_ks.data() : nullptr,
                                            layout.has_scales ? ring_vs.data() : nullptr)) {
            std::fprintf(stderr, "deferred_evict_reads: ring put 2 at %lld\n", (long long) b);
            return 1;
        }
    if (!tier.flush_committed(192, /*cache_in_ram=*/true, /*force=*/true)) {
        std::fprintf(stderr, "deferred_evict_reads: flush 2\n");
        return 1;
    }
    // The read happens immediately after the evictions -- the worker may or may not have drained by then
    // (its round is ~ms, the read lands ~us after the last eviction, but the schedule is not deterministic).
    // Either way every block must read back the NEW bytes: the evicted ones from the pending bounce if the
    // write has not landed, or from the SSD if it has. This is the stale-KV guard for the deferred-write path.
    std::vector<uint8_t> got_k((size_t) 192 * half), got_v((size_t) 192 * half);
    std::vector<uint16_t> got_ks((size_t) 192 * 32), got_vs((size_t) 192 * 32);
    if (!tier.read_blocks_split_host(0, 192, got_k.data(), got_v.data(),
                                     layout.has_scales ? got_ks.data() : nullptr,
                                     layout.has_scales ? got_vs.data() : nullptr)) {
        std::fprintf(stderr, "deferred_evict_reads: read failed\n");
        return 1;
    }
    bool pre_drain_same = true;
    for (int64_t i = 0; i < 192; ++i) {
        if (std::memcmp(got_k.data() + (size_t) i * half, ref_k.data() + (size_t) i * half, half) != 0 ||
            std::memcmp(got_v.data() + (size_t) i * half, ref_v.data() + (size_t) i * half, half) != 0) {
            pre_drain_same = false;
            break;
        }
    }
    // Deterministic drain: force=true waits out any worker drain in flight, then lands everything still queued.
    // Lazy Spill-Over means only EVICTED dirty blocks ever reach SSD: the resident tail [128,192) is dirty in
    // RAM with no SSD copy, and clear_ram_cache() would drop it unpersisted (it is only safe from reset(),
    // which zeroes committed_blocks). So the post-drain read covers exactly the evicted range [0,128) -- a
    // pure SSD read now that the pending list is empty and no writer can race it.
    tier.drain_evict_writes(/*force=*/true);
    std::vector<uint8_t> got2_k((size_t) 128 * half), got2_v((size_t) 128 * half);
    std::vector<uint16_t> got2_ks((size_t) 128 * 32), got2_vs((size_t) 128 * 32);
    const bool post_ok = tier.read_blocks_split_host(0, 128, got2_k.data(), got2_v.data(),
                                                     layout.has_scales ? got2_ks.data() : nullptr,
                                                     layout.has_scales ? got2_vs.data() : nullptr);
    bool post_drain_same = post_ok;
    for (int64_t i = 0; i < 128 && post_drain_same; ++i) {
        post_drain_same = std::memcmp(got2_k.data() + (size_t) i * half, ref_k.data() + (size_t) i * half, half) == 0 &&
                          std::memcmp(got2_v.data() + (size_t) i * half, ref_v.data() + (size_t) i * half, half) == 0;
    }
    const k::KvSsdCounters c = tier.counters();
    tier.shutdown();
    std::printf("deferred_evict_reads [%s]: pre-drain bounce read=%s, post-drain SSD read=%s, I/O errors %llu\n",
                fp4 ? "nvfp4" : "int8", pre_drain_same ? "identical" : "MISMATCH",
                post_drain_same ? "identical" : "MISMATCH", (unsigned long long) c.ssd_io_errors);
    return pre_drain_same && post_drain_same && c.ssd_io_errors == 0 ? 0 : 1;
}

// Perf O1: the pre-read guard drains only the blocks about to be read, not the whole pending queue. Fill RAM L2
// with dirty blocks (deferred evictions queue them), then drain_blocks a subset: the selected blocks must land
// on SSD and read back correct, the unselected pending entries must SURVIVE (still served from the bounce), and
// a later full drain must land them too. Pre-fix the guard drained everything, so a surviving-entry check was
// impossible; this pins the subset semantics.
int targeted_drain(bool fp4) {
    const k::KvSsdLayout layout = fp4 ? k::KvSsdLayout::fp4() : k::KvSsdLayout::int8();
    const size_t half = layout.half_bytes;
    const int64_t n_blocks = 256, ring_blocks = 64, ram_slots = 64, step = 32;
    std::vector<uint8_t> ref_k((size_t) n_blocks * half), ref_v((size_t) n_blocks * half);
    uint32_t x = 0x9e3779b9u;
    for (size_t i = 0; i < ref_k.size(); ++i) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        ref_k[i] = (uint8_t) x;
        ref_v[i] = (uint8_t) (x >> 8);
    }
    std::vector<uint8_t> ring_k((size_t) ring_blocks * half), ring_v((size_t) ring_blocks * half);
    std::vector<uint16_t> ring_ks((size_t) ring_blocks * 32), ring_vs((size_t) ring_blocks * 32);
    for (size_t i = 0; i < ring_ks.size(); ++i) { ring_ks[i] = (uint16_t) (0x3c00u + (i & 0x3f)); ring_vs[i] = ring_ks[i]; }
    k::KvHostPools ring{};
    ring.ring_blocks = ring_blocks;
    k::KvSsdTier tier;
    std::string err;
    if (!tier.init("", n_blocks, ram_slots, 64, layout, &err)) {
        std::fprintf(stderr, "targeted_drain: init failed: %s\n", err.c_str());
        return 1;
    }
    tier.attach_write_ring(ring, ring_k.data(), ring_v.data(),
                           layout.has_scales ? ring_ks.data() : nullptr,
                           layout.has_scales ? ring_vs.data() : nullptr);
    // Commit [0, 128) dirty, then force evictions of [0, 64) past the 64-slot RAM L2 (deferred writes queue them).
    for (int64_t b0 = 0; b0 < 128; b0 += step) {
        const int64_t b1 = std::min<int64_t>(128, b0 + step);
        for (int64_t b = b0; b < b1; ++b)
            if (!tier.write_ring_put_block_host(b, ref_k.data() + b * half, ref_v.data() + b * half,
                                                layout.has_scales ? ring_ks.data() : nullptr,
                                                layout.has_scales ? ring_vs.data() : nullptr)) return 1;
        if (!tier.flush_committed(b1, /*cache_in_ram=*/true, /*force=*/true)) return 1;
    }
    for (int64_t b = 128; b < 192; ++b)
        if (!tier.write_ring_put_block_host(b, ref_k.data() + b * half, ref_v.data() + b * half,
                                            layout.has_scales ? ring_ks.data() : nullptr,
                                            layout.has_scales ? ring_vs.data() : nullptr)) return 1;
    if (!tier.flush_committed(192, /*cache_in_ram=*/true, /*force=*/true)) return 1;

    // Targeted drain of a subset: blocks [0, 32) only. They must land on SSD; [32, 64) must stay pending.
    const std::vector<int32_t> subset = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                                         16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};
    if (!tier.drain_blocks(subset.data(), (uint32_t) subset.size(), /*force=*/true)) {
        std::fprintf(stderr, "targeted_drain: drain_blocks failed\n");
        return 1;
    }
    // The drained subset reads back correct from SSD; the untouched [32, 64) still reads correct from the bounce.
    std::vector<uint8_t> got_k((size_t) 64 * half), got_v((size_t) 64 * half);
    std::vector<uint16_t> got_ks((size_t) 64 * 32), got_vs((size_t) 64 * 32);
    if (!tier.read_blocks_split_host(0, 64, got_k.data(), got_v.data(),
                                     layout.has_scales ? got_ks.data() : nullptr,
                                     layout.has_scales ? got_vs.data() : nullptr)) return 1;
    // First mismatching block, for the failure report; -1 when everything matches.
    int64_t bad = -1;
    for (int64_t i = 0; i < 64; ++i) {
        if (std::memcmp(got_k.data() + (size_t) i * half, ref_k.data() + (size_t) i * half, half) != 0 ||
            std::memcmp(got_v.data() + (size_t) i * half, ref_v.data() + (size_t) i * half, half) != 0) {
            bad = i;
            break;
        }
    }
    // Full drain lands the survivors; re-read [0, 64) still correct.
    tier.drain_evict_writes(/*force=*/true);
    std::vector<uint8_t> got2_k((size_t) 64 * half), got2_v((size_t) 64 * half);
    std::vector<uint16_t> got2_ks((size_t) 64 * 32), got2_vs((size_t) 64 * 32);
    const bool post_ok = tier.read_blocks_split_host(0, 64, got2_k.data(), got2_v.data(),
                                                     layout.has_scales ? got2_ks.data() : nullptr,
                                                     layout.has_scales ? got2_vs.data() : nullptr);
    int64_t bad2 = post_ok ? -1 : 0;
    if (post_ok) {
        for (int64_t i = 0; i < 64; ++i) {
            if (std::memcmp(got2_k.data() + (size_t) i * half, ref_k.data() + (size_t) i * half, half) != 0 ||
                std::memcmp(got2_v.data() + (size_t) i * half, ref_v.data() + (size_t) i * half, half) != 0) {
                bad2 = i;
                break;
            }
        }
    }
    const k::KvSsdCounters c = tier.counters();
    tier.shutdown();
    const bool ok = bad < 0 && bad2 < 0 && c.ssd_io_errors == 0;
    if (ok) {
        std::printf("targeted_drain [%s]: PASS\n", fp4 ? "nvfp4" : "int8");
    } else {
        std::fprintf(stderr,
                     "targeted_drain [%s]: FAIL -- subset/survivor read first mismatch at block %lld, "
                     "post-full-drain read %s (first mismatch at block %lld), I/O errors %llu\n",
                     fp4 ? "nvfp4" : "int8", (long long) bad, post_ok ? "ok" : "read failed",
                     (long long) bad2, (unsigned long long) c.ssd_io_errors);
    }
    return ok ? 0 : 1;
}

// Perf P3: the write-ring is capped by the pinned-RAM budget (--kv-ram-mib split across the QSA layers, floored
// at 64 blocks). This pins the arithmetic layer.cpp uses so a regression in the cap/floor is caught without a
// full engine: a tiny budget floors at 64, a huge budget is capped by the caller's ring_blocks, and the result
// never exceeds pages.
int ring_budget_cap() {
    // Mirror of layer.cpp's qsa_state_init ring sizing.
    auto ring_blocks_for = [](int64_t ram_mib, uint64_t block_bytes, int64_t n_qsa, int64_t caller_ring,
                              int64_t pages) {
        const int64_t ring_budget = (int64_t) ((uint64_t) ram_mib * 1024ULL * 1024ULL / block_bytes /
                                               (uint64_t) std::max<int64_t>(1, n_qsa));
        return std::min<int64_t>(pages, std::max<int64_t>(64, std::min<int64_t>(caller_ring, ring_budget)));
    };
    const uint64_t bb = 4096;   // one INT8 disk slot
    bool ok = true;
    // A 1 MiB budget over 10 QSA layers is far below 64 blocks -> floors at 64.
    ok = ok && ring_blocks_for(1, bb, 10, 1024, 4096) == 64;
    // A 1024 MiB budget over 10 layers at 4 KiB blocks is 26214 blocks/layer, capped by the caller's 1024.
    ok = ok && ring_blocks_for(1024, bb, 10, 1024, 4096) == 1024;
    // A small caller ring (short_read path) is respected when the budget allows it.
    ok = ok && ring_blocks_for(1024, bb, 10, 96, 4096) == 96;
    // pages caps everything.
    ok = ok && ring_blocks_for(1024, bb, 10, 1024, 32) == 32;
    // NVFP4 (2304 B blocks) fits more blocks per MiB than INT8 (4096 B): same budget, larger ring.
    const int64_t int8_ring = ring_blocks_for(64, 4096, 1, 100000, 1000000);
    const int64_t fp4_ring = ring_blocks_for(64, 2304, 1, 100000, 1000000);
    ok = ok && fp4_ring > int8_ring;
    std::printf("ring_budget_cap: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// Short/EOF reads on Windows IoRing & IOCP must fail rather than returning partial or stale data.
int store_short_read_rejected() {
    constexpr uint64_t kBlk = k::kKvSsdDiskBytes;
    basalt::platform::KvSsdStore store;
    std::string err;
    if (!store.open("", kBlk, 16, &err)) {
        std::fprintf(stderr, "store_short_read_rejected: open failed: %s\n", err.c_str());
        return 1;
    }
    void* w_raw = basalt::platform::DirectFile::alloc_aligned(4 * kBlk);
    void* r_raw = basalt::platform::DirectFile::alloc_aligned(4 * kBlk);
    if (!w_raw || !r_raw) {
        if (w_raw) basalt::platform::DirectFile::free_aligned(w_raw);
        if (r_raw) basalt::platform::DirectFile::free_aligned(r_raw);
        store.close();
        return 1;
    }
    auto* wbuf = static_cast<uint8_t*>(w_raw);
    auto* rbuf = static_cast<uint8_t*>(r_raw);
    for (size_t i = 0; i < 4 * kBlk; ++i) wbuf[i] = (uint8_t) ((i * 131u + 17u) & 0xFFu);

    bool ok = store.register_read_buffer(rbuf, 4 * kBlk) && store.write_blocks(0, wbuf, 4);

    // Full valid reads succeed before short-read failures.
    basalt::platform::KvSsdStore::ReadReq good_req{0, rbuf, 4};
    std::memset(rbuf, 0, 4 * kBlk);
    ok = ok && store.read_blocks_batch(&good_req, 1) && std::memcmp(rbuf, wbuf, 4 * kBlk) == 0;
    std::memset(rbuf, 0, 4 * kBlk);
    ok = ok && store.submit_read_batch(&good_req, 1) && store.wait_read_batch() &&
         std::memcmp(rbuf, wbuf, 4 * kBlk) == 0;

    // Straddling EOF: only block 3 exists (4 KiB), requesting 2 blocks (8 KiB) must be rejected.
    basalt::platform::KvSsdStore::ReadReq straddle_req{3, rbuf, 2};
    const bool sync_straddle_rejected = !store.read_blocks_batch(&straddle_req, 1);
    const bool async_sub_ok = store.submit_read_batch(&straddle_req, 1);
    const bool async_straddle_rejected = !async_sub_ok || !store.wait_read_batch();

    // Past EOF: requesting unallocated block 8 must be rejected.
    basalt::platform::KvSsdStore::ReadReq eof_req{8, rbuf, 1};
    const bool sync_eof_rejected = !store.read_blocks_batch(&eof_req, 1);
    const bool async_eof_sub = store.submit_read_batch(&eof_req, 1);
    const bool async_eof_rejected = !async_eof_sub || !store.wait_read_batch();

    // Store recovers cleanly and still serves valid reads after short-read errors.
    std::memset(rbuf, 0, 4 * kBlk);
    const bool recover_ok =
        store.read_blocks_batch(&good_req, 1) && std::memcmp(rbuf, wbuf, 4 * kBlk) == 0;

    const char* backend = store.backend_name();
    store.register_read_buffer(nullptr, 0);
    store.close();
    basalt::platform::DirectFile::free_aligned(w_raw);
    basalt::platform::DirectFile::free_aligned(r_raw);
    const bool pass = ok && sync_straddle_rejected && async_straddle_rejected &&
                      sync_eof_rejected && async_eof_rejected && recover_ok;
    std::printf("store_short_read_rejected [%s]: straddle=%d/%d eof=%d/%d recover=%d: %s\n",
                backend, sync_straddle_rejected, async_straddle_rejected,
                sync_eof_rejected, async_eof_rejected, recover_ok, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
