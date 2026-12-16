// tests/models/qwen4exp/kernels/kv_ssd_tier_parity_state.cu - state cases: RAM L2 CLOCK ref bits,
// flush scratch growth, reset-vs-in-flight-drain exclusion, non-aligned rewind, read-failure abort paths.
#include "kv_ssd_tier_parity.hpp"

int ram_ref_bits_case(bool fp4, bool use_shared_ram) {
    const k::KvSsdLayout layout = fp4 ? k::KvSsdLayout::fp4() : k::KvSsdLayout::int8();
    const size_t half = layout.half_bytes;
    // n_vram must be >= kKvStreamMinSlots (1024) or the resolve kernel exits. Only 64 blocks are resolved,
    // so the VRAM slots are just staging; the point is that they land in RAM L2 and the kernel marks ref bits.
    const int64_t n_blocks = 512, n_vram = 1024, ram_slots = 128;
    std::vector<uint8_t> ref_k((size_t) n_blocks * half), ref_v((size_t) n_blocks * half);
    uint32_t x = 0x9e3779b9u;
    for (size_t i = 0; i < ref_k.size(); ++i) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        ref_k[i] = (uint8_t) x;
        ref_v[i] = (uint8_t) (x >> 8);
    }
    std::vector<uint16_t> ref_ks((size_t) n_blocks * 32), ref_vs((size_t) n_blocks * 32);
    for (size_t i = 0; i < ref_ks.size(); ++i) {
        ref_ks[i] = (uint16_t) (0x2100 + (i & 0x3FF));
        ref_vs[i] = (uint16_t) (0x2200 + ((i * 7) & 0x3FF));
    }
    k::KvSsdTier tier;
    std::string err;
    if (!tier.init("", n_blocks, ram_slots, n_vram, layout, &err, use_shared_ram)) {
        std::fprintf(stderr, "ram_ref_bits: init failed: %s\n", err.c_str());
        return 1;
    }
    // Attach a write ring so write_ring_put_block_host / flush_committed have somewhere to read from.
    const int64_t ring_blocks = 64;
    std::vector<uint8_t> ring_k((size_t) ring_blocks * half), ring_v((size_t) ring_blocks * half);
    std::vector<uint16_t> ring_ks((size_t) ring_blocks * 32), ring_vs((size_t) ring_blocks * 32);
    k::KvHostPools ring{};
    ring.ring_blocks = ring_blocks;
    tier.attach_write_ring(ring, ring_k.data(), ring_v.data(),
                           fp4 ? nullptr : ring_ks.data(), fp4 ? nullptr : ring_vs.data());
    uint8_t* refs = const_cast<uint8_t*>(tier.dev().ram_slot_ref);
    const int64_t actual_slots = tier.dev().n_ram_slots;
    if (!refs || actual_slots <= 0) {
        std::fprintf(stderr, "ram_ref_bits: dev().ram_slot_ref is null\n");
        return 1;
    }
    // Commit only the 64 target blocks dirty into RAM L2 (no SSD write).
    const int64_t n_target = 64;
    for (int64_t b = 0; b < n_target; ++b)
        if (!tier.write_ring_put_block_host(b, ref_k.data() + b * half, ref_v.data() + b * half,
                                            fp4 ? nullptr : ref_ks.data() + b * 32,
                                            fp4 ? nullptr : ref_vs.data() + b * 32) ||
            !tier.flush_committed(b + 1, /*cache_in_ram=*/true, /*force=*/true)) {
            std::fprintf(stderr, "ram_ref_bits: put/flush at %lld\n", (long long) b);
            return 1;
        }
    std::vector<uint8_t> host_refs((size_t) actual_slots, 0);
    ck(cudaMemset(refs, 0, (size_t) actual_slots), "clear refs");
    ck(cudaMemcpy(host_refs.data(), refs, (size_t) actual_slots, cudaMemcpyDeviceToHost), "copy refs before");
    size_t bits_before = 0;
    for (int64_t i = 0; i < actual_slots; ++i) bits_before += host_refs[(size_t) i] != 0 ? 1 : 0;
    // One resolve step over the 64 committed blocks: every selection is a RAM L2 hit.
    const int64_t cap = n_target * 4;   // 64 blocks x 4 tokens/block
    std::vector<int32_t> ids;
    ids.reserve((size_t) cap);
    for (int64_t b = 0; b < n_target; ++b)
        for (int i = 0; i < 4; ++i) ids.push_back((int32_t) (b * 4 + i));
    const k::QsaShapes s = k::qsa_real_shapes();
    cudaStream_t stream = nullptr;
    ck(cudaStreamCreate(&stream), "streamCreate");
    k::QsaAttnPools pools{};
    int8_t* vk = dalloc<int8_t>((size_t) n_vram * half);
    int8_t* vv = dalloc<int8_t>((size_t) n_vram * half);
    if (fp4) {
        pools.k_q4 = reinterpret_cast<uint8_t*>(vk);
        pools.v_q4 = reinterpret_cast<uint8_t*>(vv);
        pools.kv_fp4 = true;
    } else {
        pools.k_q = vk;
        pools.v_q = vv;
        pools.k_scale = dalloc<uint16_t>((size_t) n_vram * 32);
        pools.v_scale = dalloc<uint16_t>((size_t) n_vram * 32);
    }
    k::KvStreamMap map{};
    map.n_blocks = n_blocks;
    map.n_slots = n_vram;
    map.page_table = dalloc<int32_t>((size_t) n_blocks);
    map.slot_block = dalloc<int32_t>((size_t) n_vram);
    map.slot_stamp = dalloc<int32_t>((size_t) n_vram);
    map.slot_ref = dalloc<int32_t>((size_t) n_vram);
    map.ctl = dalloc<int32_t>(k::kKvCtlInts);
    map.miss_block = dalloc<int32_t>((size_t) n_vram);
    map.miss_slot = dalloc<int32_t>((size_t) n_vram);
    pools.page_table = map.page_table;
    k::kv_stream_reset(map, stream);
    ck(cudaStreamSynchronize(stream), "reset sync");
    int32_t h_steps[k::kStepCount]{};
    h_steps[k::kStepWidth] = (int32_t) ids.size();
    int32_t* d_ids = dalloc<int32_t>((size_t) ids.size());
    int32_t* d_steps = dalloc<int32_t>(k::kStepCount);
    ck(cudaMemcpy(d_ids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "ids");
    ck(cudaMemcpy(d_steps, h_steps, sizeof(h_steps), cudaMemcpyHostToDevice), "steps");
    // The resolve kernel marks the ref bits of every RAM L2 hit.
    k::kv_ssd_resolve(map, pools, tier.dev(), d_ids, d_steps, 1, cap, s, stream);
    ck(cudaStreamSynchronize(stream), "resolve sync");
    ck(cudaMemcpy(host_refs.data(), refs, (size_t) actual_slots, cudaMemcpyDeviceToHost), "copy refs after");
    size_t set_bits = 0;
    for (int64_t i = 0; i < actual_slots; ++i) set_bits += host_refs[(size_t) i] != 0 ? 1 : 0;
    // After clear_ram_cache the bits must be zero again.
    tier.clear_ram_cache();
    ck(cudaMemcpy(host_refs.data(), refs, (size_t) actual_slots, cudaMemcpyDeviceToHost), "copy refs cleared");
    size_t cleared = 0;
    for (int64_t i = 0; i < actual_slots; ++i) cleared += host_refs[(size_t) i] != 0 ? 1 : 0;
    tier.shutdown();
    cudaStreamDestroy(stream);
    const bool ok = bits_before == 0 && set_bits == (size_t) n_target && cleared == 0;
    std::printf("ram_ref_bits [%s, %s]: before=%zu (exp 0), after=%zu (exp %lld), cleared=%zu (exp 0): %s\n",
                fp4 ? "nvfp4" : "int8", use_shared_ram ? "shared" : "private",
                bits_before, set_bits, (long long) n_target, cleared, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int ram_ref_bits(bool fp4) {
    return (ram_ref_bits_case(fp4, false) == 0 && ram_ref_bits_case(fp4, true) == 0) ? 0 : 1;
}

// Perf M2 pin: flush_committed_from's bulk SSD write now uses a per-tier grow-on-demand scratch (h_flush_scratch_)
// instead of a per-call buffer. Committing in growing steps (16, then 64, then 256 blocks) forces the scratch to
// grow across flushes; every committed block must still read back byte-identical -- a scratch that was not
// regrown (or a stale memset left out) would show up as wrong bytes or wrong padding.
// Also pins the thread_local read scratch (fetch_committed_range / warm bounce) by interleaving reads of
// different sizes between the flushes.
int flush_growth(bool fp4) {
    const k::KvSsdLayout layout = fp4 ? k::KvSsdLayout::fp4() : k::KvSsdLayout::int8();
    const size_t half = layout.half_bytes;
    const int64_t n_blocks = 512, ring_blocks = 64;
    std::vector<uint8_t> ref_k((size_t) n_blocks * half), ref_v((size_t) n_blocks * half);
    uint32_t x = 0x9e3779b9u;
    for (size_t i = 0; i < ref_k.size(); ++i) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        ref_k[i] = (uint8_t) x;
        ref_v[i] = (uint8_t) (x >> 8);
    }
    std::vector<uint16_t> ref_ks((size_t) n_blocks * 32), ref_vs((size_t) n_blocks * 32);
    for (size_t i = 0; i < ref_ks.size(); ++i) {
        ref_ks[i] = (uint16_t) (0x2100 + (i & 0x3FF));
        ref_vs[i] = (uint16_t) (0x2200 + ((i * 7) & 0x3FF));
    }
    std::vector<uint8_t> ring_k((size_t) ring_blocks * half), ring_v((size_t) ring_blocks * half);
    std::vector<uint16_t> ring_ks((size_t) ring_blocks * 32), ring_vs((size_t) ring_blocks * 32);
    k::KvHostPools ring{};
    ring.ring_blocks = ring_blocks;
    k::KvSsdTier tier;
    std::string err;
    if (!tier.init("", n_blocks, 64, 64, layout, &err)) {
        std::fprintf(stderr, "flush_growth: init failed: %s\n", err.c_str());
        return 1;
    }
    tier.attach_write_ring(ring, ring_k.data(), ring_v.data(), fp4 ? nullptr : ring_ks.data(),
                           fp4 ? nullptr : ring_vs.data());
    auto put_ring = [&](int64_t first, int64_t last) {
        for (int64_t b = first; b < last; ++b)
            if (!tier.write_ring_put_block_host(b, ref_k.data() + b * half, ref_v.data() + b * half,
                                                fp4 ? nullptr : ref_ks.data() + b * 32,
                                                fp4 ? nullptr : ref_vs.data() + b * 32)) {
                std::fprintf(stderr, "flush_growth: ring put at %lld\n", (long long) b);
                return false;
            }
        return true;
    };
    // Growing flush steps: 16 blocks (scratch grows to 64 KiB), then 48 more (to 256 KiB), then 192 more
    // (to 1 MiB) -- each flush reuses and regrows the member scratch. cache_in_ram=false: codes go straight to
    // SSD, so the read-back is a pure SSD path exercising the thread_local read scratch too.
    const int64_t steps[] = {16, 64, 256};
    int64_t done = 0;
    for (const int64_t target : steps) {
        const int64_t n = target - done;
        for (int64_t b0 = done; b0 < target; b0 += ring_blocks) {
            const int64_t b1 = std::min<int64_t>(target, b0 + ring_blocks);
            if (!put_ring(b0, b1)) return 1;
            if (!tier.flush_committed(b1, /*cache_in_ram=*/false, /*force=*/true)) {
                std::fprintf(stderr, "flush_growth: flush to %lld\n", (long long) b1);
                return 1;
            }
        }
        // Interleaved read between flushes: the thread_local read scratch must serve it without confusing the
        // next flush's member scratch.
        std::vector<uint8_t> rk((size_t) n * half), rv((size_t) n * half);
        std::vector<uint16_t> rks((size_t) n * 32), rvs((size_t) n * 32);
        if (!tier.read_blocks_split_host(done, n, rk.data(), rv.data(),
                                         fp4 ? nullptr : rks.data(), fp4 ? nullptr : rvs.data())) {
            std::fprintf(stderr, "flush_growth: interleaved read failed\n");
            return 1;
        }
        done = target;
    }
    // Full read-back of everything committed.
    std::vector<uint8_t> got_k((size_t) done * half), got_v((size_t) done * half);
    std::vector<uint16_t> got_ks((size_t) done * 32), got_vs((size_t) done * 32);
    const bool ok = tier.read_blocks_split_host(0, done, got_k.data(), got_v.data(),
                                                fp4 ? nullptr : got_ks.data(),
                                                fp4 ? nullptr : got_vs.data());
    const k::KvSsdCounters c = tier.counters();
    tier.shutdown();
    // Compare only the first `done` committed blocks (ref_k/ref_v span all n_blocks=512, got_* only `done`).
    const bool same = ok
        && std::equal(got_k.begin(), got_k.end(), ref_k.begin())
        && std::equal(got_v.begin(), got_v.end(), ref_v.begin())
        && (fp4 || (std::equal(got_ks.begin(), got_ks.end(), ref_ks.begin())
                    && std::equal(got_vs.begin(), got_vs.end(), ref_vs.begin())));
    std::printf("flush_growth [%s]: growing flushes 16/64/256 + interleaved reads: %s, I/O errors %llu\n",
                fp4 ? "nvfp4" : "int8", same ? "identical" : "MISMATCH", (unsigned long long) c.ssd_io_errors);
    return same && c.ssd_io_errors == 0 ? 0 : 1;
}

// Stale-KV exclusion test: reset() on conversation switch must serialize against any in-flight eviction drain
// so the outgoing conversation's bytes cannot land on SSD after the pending list is cleared and after the new
// conversation's bulk put writes the same block IDs. Holding drain_busy_ across reset()'s drain + clear forces
// any in-flight write to finish before the clear and before any subsequent restore writes. The test-only
// drain_pre_io_hook_ blocks the worker's drain mid-batch to make the race window deterministic; reset() must
// wait for the hook to clear, and the subsequent bulk put reads back the new bytes everywhere.
int reset_vs_inflight_drain(bool fp4) {
    const k::KvSsdLayout layout = fp4 ? k::KvSsdLayout::fp4() : k::KvSsdLayout::int8();
    const size_t half = layout.half_bytes;
    const int64_t n_blocks = 256, ring_blocks = 64, ram_slots = 64, step = 32;
    std::vector<uint8_t> old_k((size_t) n_blocks * half), old_v((size_t) n_blocks * half);
    std::vector<uint8_t> new_k((size_t) n_blocks * half), new_v((size_t) n_blocks * half);
    uint32_t x = 0x9e3779b9u;
    for (size_t i = 0; i < old_k.size(); ++i) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        old_k[i] = (uint8_t) x;
        old_v[i] = (uint8_t) (x >> 8);
    }
    x = 0xd1b54a32u;   // a DIFFERENT conversation's bytes for the same block ids
    for (size_t i = 0; i < new_k.size(); ++i) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        new_k[i] = (uint8_t) x;
        new_v[i] = (uint8_t) (x >> 8);
    }
    std::vector<uint8_t> ring_k((size_t) ring_blocks * half), ring_v((size_t) ring_blocks * half);
    std::vector<uint16_t> ring_ks((size_t) ring_blocks * 32), ring_vs((size_t) ring_blocks * 32);
    for (size_t i = 0; i < ring_ks.size(); ++i) { ring_ks[i] = (uint16_t) (0x3c00u + (i & 0x3f)); ring_vs[i] = ring_ks[i]; }
    k::KvHostPools ring{};
    ring.ring_blocks = ring_blocks;   // host-only: no GPU resolve runs in this case
    k::KvSsdTier tier;
    std::string err;
    if (!tier.init("", n_blocks, ram_slots, 64, layout, &err)) {
        std::fprintf(stderr, "reset_vs_inflight_drain: init failed: %s\n", err.c_str());
        return 1;
    }
    tier.attach_write_ring(ring, ring_k.data(), ring_v.data(),
                           layout.has_scales ? ring_ks.data() : nullptr,
                           layout.has_scales ? ring_vs.data() : nullptr);
    // Install the pre-I/O hook BEFORE the overflowing flush so the background worker cannot race past the hook.
    std::mutex m;
    std::condition_variable cv;
    bool io_started = false, release = false;
    tier.set_drain_pre_io_hook([&] {
        std::unique_lock<std::mutex> lk(m);
        io_started = true;
        cv.notify_all();
        cv.wait(lk, [&] { return release; });
    });
    // Dirty-commit [0,128) through the write ring, then force-evict [128,192): the 64-slot RAM L2 overflows and
    // the CLOCK hand evicts the dirty [0,64) blocks -- each eviction queues a pending write (deferred, H2).
    for (int64_t b0 = 0; b0 < 128; b0 += step) {
        const int64_t b1 = std::min<int64_t>(128, b0 + step);
        for (int64_t b = b0; b < b1; ++b)
            if (!tier.write_ring_put_block_host(b, old_k.data() + b * half, old_v.data() + b * half,
                                                layout.has_scales ? ring_ks.data() : nullptr,
                                                layout.has_scales ? ring_vs.data() : nullptr)) {
                std::fprintf(stderr, "reset_vs_inflight_drain: ring put at %lld\n", (long long) b);
                return 1;
            }
        if (!tier.flush_committed(b1, /*cache_in_ram=*/true, /*force=*/true)) {
            std::fprintf(stderr, "reset_vs_inflight_drain: flush to %lld\n", (long long) b1);
            return 1;
        }
    }
    for (int64_t b = 128; b < 192; ++b)
        if (!tier.write_ring_put_block_host(b, old_k.data() + b * half, old_v.data() + b * half,
                                            layout.has_scales ? ring_ks.data() : nullptr,
                                            layout.has_scales ? ring_vs.data() : nullptr)) {
            std::fprintf(stderr, "reset_vs_inflight_drain: ring put 2 at %lld\n", (long long) b);
            return 1;
        }
    if (!tier.flush_committed(192, /*cache_in_ram=*/true, /*force=*/true)) {
        std::fprintf(stderr, "reset_vs_inflight_drain: flush 2\n");
        return 1;
    }
    {
        std::unique_lock<std::mutex> lk(m);
        if (!cv.wait_for(lk, std::chrono::seconds(5), [&] { return io_started; })) {
            std::fprintf(stderr, "reset_vs_inflight_drain: the worker drain never reached the pre-I/O hook\n");
            return 1;
        }
    }
    // reset() must BLOCK on drain_busy_ while the drain is in flight: it drains + clears under one hold.
    // Without the fix reset() returned immediately (the gen guard skips only removal, never the write) and this
    // check fails -- the stale-KV window the fix closes.
    std::atomic<bool> reset_done{false};
    std::thread resetter([&] { tier.reset(); reset_done.store(true); });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const bool blocked = !reset_done.load();
    {
        std::lock_guard<std::mutex> lk(m);
        release = true;
        cv.notify_all();
    }
    resetter.join();
    if (!blocked) {
        std::fprintf(stderr, "reset_vs_inflight_drain [%s]: reset() returned while a drain was in flight -- the exclusion hold is missing\n",
                     fp4 ? "nvfp4" : "int8");
        return 1;
    }
    // The restore-shaped write: NEW bytes for the same block ids (what conversation_kv_restore does after reset).
    // The old drain's bytes landed BEFORE the clear (reset drained under the hold), so nothing can overwrite these.
    // put_blocks_bulk_host -> write_blocks demands a 4 KiB-aligned src (direct I/O), so the packed buffer is
    // alloc_aligned, exactly like the real restore path (conversation_snapshot.cpp).
    uint8_t* packed = static_cast<uint8_t*>(basalt::platform::DirectFile::alloc_aligned((size_t) 128 * k::kKvSsdDiskBytes));
    if (!packed) {
        std::fprintf(stderr, "reset_vs_inflight_drain: aligned alloc failed\n");
        return 1;
    }
    std::memset(packed, 0, (size_t) 128 * k::kKvSsdDiskBytes);
    for (int64_t i = 0; i < 128; ++i) {
        uint8_t* p = packed + (size_t) i * k::kKvSsdDiskBytes;
        std::memcpy(p, new_k.data() + (size_t) i * half, half);
        std::memcpy(p + half, new_v.data() + (size_t) i * half, half);
    }
    std::vector<uint16_t> nks((size_t) 128 * 32), nvs((size_t) 128 * 32);
    for (size_t i = 0; i < nks.size(); ++i) { nks[i] = (uint16_t) (0x3c00u + (i & 0x3f)); nvs[i] = nks[i]; }
    const bool put_ok = tier.put_blocks_bulk_host(0, 128, packed,
                                                  layout.has_scales ? nks.data() : nullptr,
                                                  layout.has_scales ? nvs.data() : nullptr);
    basalt::platform::DirectFile::free_aligned(packed);
    if (!put_ok) {
        std::fprintf(stderr, "reset_vs_inflight_drain: bulk put failed\n");
        return 1;
    }
    // Read back: every block must carry the NEW bytes. A stale drain landing old bytes after the put (the
    // pre-fix window, when reset did not exclude) would mismatch here.
    std::vector<uint8_t> got_k((size_t) 128 * half), got_v((size_t) 128 * half);
    std::vector<uint16_t> got_ks((size_t) 128 * 32), got_vs((size_t) 128 * 32);
    const bool ok_read = tier.read_blocks_split_host(0, 128, got_k.data(), got_v.data(),
                                                     layout.has_scales ? got_ks.data() : nullptr,
                                                     layout.has_scales ? got_vs.data() : nullptr);
    bool same = ok_read;
    for (int64_t i = 0; i < 128 && same; ++i) {
        same = std::memcmp(got_k.data() + (size_t) i * half, new_k.data() + (size_t) i * half, half) == 0 &&
               std::memcmp(got_v.data() + (size_t) i * half, new_v.data() + (size_t) i * half, half) == 0;
    }
    tier.set_drain_pre_io_hook(nullptr);
    tier.drain_evict_writes(/*force=*/true);
    const k::KvSsdCounters c = tier.counters();
    tier.shutdown();
    std::printf("reset_vs_inflight_drain [%s]: reset blocked during in-flight drain=%s, post-restore read=%s, I/O errors %llu\n",
                fp4 ? "nvfp4" : "int8", blocked ? "yes" : "NO", same ? "identical" : "MISMATCH",
                (unsigned long long) c.ssd_io_errors);
    return blocked && same && c.ssd_io_errors == 0 ? 0 : 1;
}

int rewind_partial_tail(bool fp4) {
    const k::KvSsdLayout layout = fp4 ? k::KvSsdLayout::fp4() : k::KvSsdLayout::int8();
    const size_t half = layout.half_bytes;
    const int64_t n_blocks = 128, ring_blocks = 16, ram_slots = 32, step = 16;
    std::vector<uint8_t> pat_a_k((size_t) n_blocks * half), pat_a_v((size_t) n_blocks * half);
    std::vector<uint8_t> pat_b_k((size_t) n_blocks * half), pat_b_v((size_t) n_blocks * half);
    std::vector<uint16_t> pat_a_ks((size_t) n_blocks * 32), pat_a_vs((size_t) n_blocks * 32);
    std::vector<uint16_t> pat_b_ks((size_t) n_blocks * 32), pat_b_vs((size_t) n_blocks * 32);
    uint32_t xa = 0x9e3779b9u, xb = 0x85ebca6bu;
    for (size_t i = 0; i < pat_a_k.size(); ++i) {
        xa ^= xa << 13; xa ^= xa >> 17; xa ^= xa << 5;
        pat_a_k[i] = (uint8_t) xa;
        pat_a_v[i] = (uint8_t) (xa >> 8);
        xb ^= xb << 13; xb ^= xb >> 17; xb ^= xb << 5;
        pat_b_k[i] = (uint8_t) xb;
        pat_b_v[i] = (uint8_t) (xb >> 8);
    }
    for (size_t i = 0; i < pat_a_ks.size(); ++i) {
        pat_a_ks[i] = (uint16_t) (0x2100 + (i & 0x3FF));
        pat_a_vs[i] = (uint16_t) (0x2200 + ((i * 7) & 0x3FF));
        pat_b_ks[i] = (uint16_t) (0x3100 + (i & 0x3FF));
        pat_b_vs[i] = (uint16_t) (0x3200 + ((i * 5) & 0x3FF));
    }
    std::vector<uint8_t> ring_k((size_t) ring_blocks * half), ring_v((size_t) ring_blocks * half);
    std::vector<uint16_t> ring_ks((size_t) ring_blocks * 32), ring_vs((size_t) ring_blocks * 32);
    k::KvHostPools ring{};
    ring.ring_blocks = ring_blocks;
    k::KvSsdTier tier;
    std::string err;
    if (!tier.init("", n_blocks, ram_slots, 64, layout, &err)) {
        std::fprintf(stderr, "rewind_partial_tail: init failed: %s\n", err.c_str());
        return 1;
    }
    tier.attach_write_ring(ring, ring_k.data(), ring_v.data(),
                           layout.has_scales ? ring_ks.data() : nullptr,
                           layout.has_scales ? ring_vs.data() : nullptr);
    for (int64_t b0 = 0; b0 < n_blocks; b0 += step) {
        const int64_t b1 = std::min<int64_t>(n_blocks, b0 + step);
        for (int64_t b = b0; b < b1; ++b)
            if (!tier.write_ring_put_block_host(b, pat_a_k.data() + (size_t) b * half,
                                                pat_a_v.data() + (size_t) b * half,
                                                layout.has_scales ? pat_a_ks.data() + (size_t) b * 32 : nullptr,
                                                layout.has_scales ? pat_a_vs.data() + (size_t) b * 32 : nullptr))
                return 1;
        if (!tier.flush_committed(b1, /*cache_in_ram=*/true, /*force=*/true)) return 1;
    }
    // Rewind to block 10 cell 2 (non-aligned tail; block 10's write-ring slot had wrapped to 122).
    if (!tier.rewind(10 * 4 + 2, 4) || tier.committed_blocks() != 10) {
        std::fprintf(stderr, "rewind_partial_tail: rewind failed (committed=%lld)\n",
                     (long long) tier.committed_blocks());
        return 1;
    }
    // Reading [0, 11) right after rewind must return exact pattern A (blocks 0..9 from SSD/RAM, block 10 from ring).
    std::vector<uint8_t> chk_k((size_t) 11 * half), chk_v((size_t) 11 * half);
    std::vector<uint16_t> chk_ks((size_t) 11 * 32), chk_vs((size_t) 11 * 32);
    if (!tier.read_blocks_split_host(0, 11, chk_k.data(), chk_v.data(),
                                     layout.has_scales ? chk_ks.data() : nullptr,
                                     layout.has_scales ? chk_vs.data() : nullptr) ||
        std::memcmp(chk_k.data(), pat_a_k.data(), (size_t) 11 * half) != 0 ||
        std::memcmp(chk_v.data(), pat_a_v.data(), (size_t) 11 * half) != 0 ||
        (layout.has_scales && (std::memcmp(chk_ks.data(), pat_a_ks.data(), (size_t) 11 * 64) != 0 ||
                               std::memcmp(chk_vs.data(), pat_a_vs.data(), (size_t) 11 * 64) != 0))) {
        std::fprintf(stderr, "rewind_partial_tail [%s]: post-rewind read mismatch\n", fp4 ? "nvfp4" : "int8");
        return 1;
    }
    // Continue from block 10: leave reloaded block 10 in write-ring, put pattern B in [11, 48), and commit cleanly.
    auto put_b = [&](int64_t lo, int64_t hi) {
        for (int64_t b = lo; b < hi; ++b)
            if (!tier.write_ring_put_block_host(b, pat_b_k.data() + (size_t) b * half,
                                                pat_b_v.data() + (size_t) b * half,
                                                layout.has_scales ? pat_b_ks.data() + (size_t) b * 32 : nullptr,
                                                layout.has_scales ? pat_b_vs.data() + (size_t) b * 32 : nullptr))
                return false;
        return tier.flush_committed(hi, /*cache_in_ram=*/true, /*force=*/true);
    };
    if (!put_b(11, 16) || !put_b(16, 32) || !put_b(32, 48)) {
        std::fprintf(stderr, "rewind_partial_tail: post-rewind put/flush failed\n");
        return 1;
    }
    std::vector<uint8_t> got_k((size_t) 48 * half), got_v((size_t) 48 * half);
    std::vector<uint16_t> got_ks((size_t) 48 * 32), got_vs((size_t) 48 * 32);
    const bool ok_read = tier.read_blocks_split_host(0, 48, got_k.data(), got_v.data(),
                                                     layout.has_scales ? got_ks.data() : nullptr,
                                                     layout.has_scales ? got_vs.data() : nullptr);
    bool same = ok_read &&
                std::memcmp(got_k.data(), pat_a_k.data(), (size_t) 11 * half) == 0 &&
                std::memcmp(got_v.data(), pat_a_v.data(), (size_t) 11 * half) == 0 &&
                std::memcmp(got_k.data() + (size_t) 11 * half, pat_b_k.data() + (size_t) 11 * half, (size_t) 37 * half) == 0 &&
                std::memcmp(got_v.data() + (size_t) 11 * half, pat_b_v.data() + (size_t) 11 * half, (size_t) 37 * half) == 0;
    if (same && layout.has_scales) {
        same = std::memcmp(got_ks.data(), pat_a_ks.data(), (size_t) 11 * 64) == 0 &&
               std::memcmp(got_vs.data(), pat_a_vs.data(), (size_t) 11 * 64) == 0 &&
               std::memcmp(got_ks.data() + (size_t) 11 * 32, pat_b_ks.data() + (size_t) 11 * 32, (size_t) 37 * 64) == 0 &&
               std::memcmp(got_vs.data() + (size_t) 11 * 32, pat_b_vs.data() + (size_t) 11 * 32, (size_t) 37 * 64) == 0;
    }
    const k::KvSsdCounters c = tier.counters();
    tier.shutdown();
    std::printf("rewind_partial_tail [%s]: blocks 0..10 pattern A + 11..47 pattern B = %s, I/O errors %llu\n",
                fp4 ? "nvfp4" : "int8", same ? "PASS" : "FAIL", (unsigned long long) c.ssd_io_errors);
    return same && c.ssd_io_errors == 0 ? 0 : 1;
}

// Read-failure abort cases share this fixture: a tier with blocks [0, n_committed) on SSD (codes only, RAM L2
// empty), a full VRAM/RAM device setup, and helpers to run one resolve window and read back a block's VRAM slot.
namespace {

struct FailReadFixture {
    k::KvSsdLayout layout;
    size_t half = 0;
    int64_t n_blocks = 512, n_vram = 1024, n_committed = 320;
    std::vector<uint8_t> ref_k, ref_v;
    std::vector<uint16_t> ref_ks, ref_vs;
    std::vector<uint8_t> ring_k, ring_v;
    std::vector<uint16_t> ring_ks, ring_vs;
    k::KvHostPools ring{};
    k::KvSsdTier tier;
    k::QsaAttnPools pools{};
    k::KvStreamMap map{};
    int8_t* vk = nullptr;
    int8_t* vv = nullptr;
    uint16_t* vks = nullptr;
    uint16_t* vvs = nullptr;
    cudaStream_t stream = nullptr;
    int32_t* d_ids = nullptr;
    int32_t* d_steps = nullptr;

    void init_ref(int64_t nb, bool fp4, uint32_t x = 0x9e3779b9u) {
        n_blocks = nb;
        layout = fp4 ? k::KvSsdLayout::fp4() : k::KvSsdLayout::int8();
        half = layout.half_bytes;
        ref_k.assign((size_t) n_blocks * half, 0);
        ref_v.assign((size_t) n_blocks * half, 0);
        for (size_t i = 0; i < ref_k.size(); ++i) {
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            ref_k[i] = (uint8_t) (x | 1u);
            ref_v[i] = (uint8_t) ((x >> 8) | 1u);
        }
        ref_ks.assign((size_t) n_blocks * 32, 0);
        ref_vs.assign((size_t) n_blocks * 32, 0);
        for (size_t i = 0; i < ref_ks.size(); ++i) {
            ref_ks[i] = (uint16_t) (0x2100 + (i & 0x3FF));
            ref_vs[i] = (uint16_t) (0x2200 + ((i * 7) & 0x3FF));
        }
    }

    void alloc_vram(bool fp4) {
        ck(cudaStreamCreate(&stream), "streamCreate");
        vk = dalloc<int8_t>((size_t) n_vram * half);
        vv = dalloc<int8_t>((size_t) n_vram * half);
        if (fp4) {
            pools.k_q4 = reinterpret_cast<uint8_t*>(vk);
            pools.v_q4 = reinterpret_cast<uint8_t*>(vv);
            pools.kv_fp4 = true;
        } else {
            pools.k_q = vk; pools.v_q = vv;
            vks = dalloc<uint16_t>((size_t) n_vram * 32);
            vvs = dalloc<uint16_t>((size_t) n_vram * 32);
            pools.k_scale = vks; pools.v_scale = vvs;
        }
        map.n_blocks = n_blocks; map.n_slots = n_vram;
        map.page_table = dalloc<int32_t>((size_t) n_blocks);
        map.slot_block = dalloc<int32_t>((size_t) n_vram);
        map.slot_stamp = dalloc<int32_t>((size_t) n_vram);
        map.slot_ref = dalloc<int32_t>((size_t) n_vram);
        map.ctl = dalloc<int32_t>(k::kKvCtlInts);
        map.miss_block = dalloc<int32_t>((size_t) n_vram);
        map.miss_slot = dalloc<int32_t>((size_t) n_vram);
        pools.page_table = map.page_table;
        k::kv_stream_reset(map, stream);
        ck(cudaStreamSynchronize(stream), "reset sync");
        d_steps = dalloc<int32_t>(k::kStepCount);
    }

    bool setup(bool fp4) {
        init_ref(512, fp4);
        ring_k.assign((size_t) 64 * half, 0);
        ring_v.assign((size_t) 64 * half, 0);
        ring_ks.assign((size_t) 64 * 32, 0);
        ring_vs.assign((size_t) 64 * 32, 0);
        ring.ring_blocks = 64;
        std::string err;
        if (!tier.init("", n_blocks, 128, 64, layout, &err, /*use_shared_ram=*/false)) return false;
        tier.attach_write_ring(ring, ring_k.data(), ring_v.data(),
                               layout.has_scales ? ring_ks.data() : nullptr,
                               layout.has_scales ? ring_vs.data() : nullptr);
        // Commit [0, n_committed) straight to SSD in ring-capacity steps; RAM L2 stays empty so every resolve
        // miss below is an SSD read.
        for (int64_t b0 = 0; b0 < n_committed; b0 += 64) {
            const int64_t b1 = std::min<int64_t>(n_committed, b0 + 64);
            for (int64_t b = b0; b < b1; ++b)
                if (!tier.write_ring_put_block_host(b, ref_k.data() + (size_t) b * half,
                                                    ref_v.data() + (size_t) b * half,
                                                    layout.has_scales ? ref_ks.data() + (size_t) b * 32 : nullptr,
                                                    layout.has_scales ? ref_vs.data() + (size_t) b * 32 : nullptr))
                    return false;
            if (!tier.flush_committed(b1, /*cache_in_ram=*/false, /*force=*/true)) return false;
        }
        alloc_vram(fp4);
        return true;
    }

    // One resolve window over blocks [first, first+n): 4 tokens per block.
    bool resolve(int64_t first, int64_t n) {
        std::vector<int32_t> ids;
        ids.reserve((size_t) n * 4);
        for (int64_t b = first; b < first + n; ++b)
            for (int i = 0; i < 4; ++i) ids.push_back((int32_t) (b * 4 + i));
        int32_t h_steps[k::kStepCount]{};
        h_steps[k::kStepWidth] = (int32_t) ids.size();
        if (d_ids) cudaFree(d_ids);
        d_ids = dalloc<int32_t>(ids.size());
        ck(cudaMemcpy(d_ids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(d_steps, h_steps, sizeof(h_steps), cudaMemcpyHostToDevice), "steps");
        const k::QsaShapes s = k::qsa_real_shapes();
        k::kv_ssd_resolve(map, pools, tier.dev(), d_ids, d_steps, 1, ids.size(), s, stream);
        ck(cudaStreamSynchronize(stream), "resolve sync");
        return true;
    }

    // The VRAM slot block `b` is mapped to after the last resolve, and its K/V codes (half each).
    bool slot_of(int64_t b, std::vector<uint8_t>& k_out, std::vector<uint8_t>& v_out) {
        int32_t vsl = -1;
        ck(cudaMemcpy(&vsl, map.page_table + b, sizeof(vsl), cudaMemcpyDeviceToHost), "page_table");
        if (vsl < 0) return false;
        k_out.assign(half, 0);
        v_out.assign(half, 0);
        const uint8_t* kb = layout.has_scales ? reinterpret_cast<const uint8_t*>(pools.k_q)
                                              : pools.k_q4;
        const uint8_t* vb = layout.has_scales ? reinterpret_cast<const uint8_t*>(pools.v_q)
                                              : pools.v_q4;
        ck(cudaMemcpy(k_out.data(), kb + (size_t) vsl * half, half, cudaMemcpyDeviceToHost), "k slot");
        ck(cudaMemcpy(v_out.data(), vb + (size_t) vsl * half, half, cudaMemcpyDeviceToHost), "v slot");
        return true;
    }

    // Checks every block in [first, first+n) is mapped in VRAM and zeroed.
    bool range_zeroed(int64_t first, int64_t n) {
        std::vector<uint8_t> k_out, v_out;
        for (int64_t b = first; b < first + n; ++b) {
            if (!slot_of(b, k_out, v_out)) return false;
            for (uint8_t byte : k_out) if (byte != 0) return false;
            for (uint8_t byte : v_out) if (byte != 0) return false;
        }
        return true;
    }

    // Checks every block in [first, first+n) is mapped in VRAM and matches ref_k/ref_v (+ scales for INT8).
    bool range_matches(int64_t first, int64_t n) {
        std::vector<uint8_t> k_out, v_out;
        std::vector<uint16_t> ks_out(layout.has_scales ? 32 : 0), vs_out(layout.has_scales ? 32 : 0);
        for (int64_t b = first; b < first + n; ++b) {
            if (!slot_of(b, k_out, v_out)) return false;
            if (std::memcmp(k_out.data(), ref_k.data() + (size_t) b * half, half) != 0 ||
                std::memcmp(v_out.data(), ref_v.data() + (size_t) b * half, half) != 0)
                return false;
            if (layout.has_scales) {
                int32_t vsl = -1;
                ck(cudaMemcpy(&vsl, map.page_table + b, sizeof(vsl), cudaMemcpyDeviceToHost), "page_table scale");
                if (vsl < 0) return false;
                ck(cudaMemcpy(ks_out.data(), pools.k_scale + (size_t) vsl * 32, k::kKvSsdScaleBytes,
                              cudaMemcpyDeviceToHost), "k scale");
                ck(cudaMemcpy(vs_out.data(), pools.v_scale + (size_t) vsl * 32, k::kKvSsdScaleBytes,
                              cudaMemcpyDeviceToHost), "v scale");
                if (std::memcmp(ks_out.data(), ref_ks.data() + (size_t) b * 32, k::kKvSsdScaleBytes) != 0 ||
                    std::memcmp(vs_out.data(), ref_vs.data() + (size_t) b * 32, k::kKvSsdScaleBytes) != 0)
                    return false;
            }
        }
        return true;
    }

    void teardown() {
        tier.shutdown();
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        if (d_ids) { cudaFree(d_ids); d_ids = nullptr; }
        if (d_steps) { cudaFree(d_steps); d_steps = nullptr; }
        if (vk) { cudaFree(vk); vk = nullptr; }
        if (vv) { cudaFree(vv); vv = nullptr; }
        if (vks) { cudaFree(vks); vks = nullptr; }
        if (vvs) { cudaFree(vvs); vvs = nullptr; }
        pools.k_scale = pools.v_scale = nullptr;
        if (map.page_table) { cudaFree(map.page_table); map.page_table = nullptr; }
        if (map.slot_block) { cudaFree(map.slot_block); map.slot_block = nullptr; }
        if (map.slot_stamp) { cudaFree(map.slot_stamp); map.slot_stamp = nullptr; }
        if (map.slot_ref) { cudaFree(map.slot_ref); map.slot_ref = nullptr; }
        if (map.ctl) { cudaFree(map.ctl); map.ctl = nullptr; }
        if (map.miss_block) { cudaFree(map.miss_block); map.miss_block = nullptr; }
        if (map.miss_slot) { cudaFree(map.miss_slot); map.miss_slot = nullptr; }
    }
};

}  // namespace

// The read-failure recovery path must never leave the previous read's staging bytes in VRAM: after a forced
// read failure, all missed blocks' VRAM slots are zeroed, and a SECOND failed read (a new seq, with the test
// seam still armed) is submitted and fails again without promoting zeroed bytes into RAM L2.
int failed_read_zeroes_staging(bool fp4) {
    FailReadFixture f;
    if (!f.setup(fp4)) {
        std::fprintf(stderr, "failed_read_zeroes_staging: setup failed\n");
        return 1;
    }
    // Phase 1: a successful SSD read dirties staging with blocks [64, 128)'s bytes.
    if (!f.resolve(64, 64)) { f.teardown(); return 1; }
    // Phase 2: force the next read to fail over blocks [128, 192).
    const uint64_t calls0 = f.tier.counters().ssd_calls;
    f.tier.set_read_fail_test(true);
    if (!f.resolve(128, 64)) { f.teardown(); return 1; }
    const bool zeroed = f.range_zeroed(128, 64);
    const bool err1 = f.tier.counters().ssd_io_errors == 1 && f.tier.counters().ssd_calls == calls0 + 1;
    // Phase 3: with the seam still armed, a NEW read over [192, 256) must be submitted and fail again.
    if (!f.resolve(192, 64)) { f.teardown(); return 1; }
    const bool zeroed2 = f.range_zeroed(192, 64);
    const bool err2 = f.tier.counters().ssd_io_errors == 2 && f.tier.counters().ssd_calls == calls0 + 2;
    f.tier.set_read_fail_test(false);
    f.teardown();
    const bool ok = zeroed && err1 && zeroed2 && err2;
    std::printf("failed_read_zeroes_staging [%s]: zeroed=%d/%d, errors=%d/%d: %s\n", fp4 ? "nvfp4" : "int8",
                zeroed, zeroed2, err1, err2, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// Regression for stale/racy abort: after a failed read, the VERY NEXT back-to-back window's read must wait
// cleanly on SSD and deliver exact reference bytes (not zeroed/stale staging), and a subsequent re-resolve of
// the failed blocks must hit SSD and succeed (proving failed reads never promoted zeros into RAM L2).
int failed_read_then_success(bool fp4) {
    FailReadFixture f;
    if (!f.setup(fp4)) {
        std::fprintf(stderr, "failed_read_then_success: setup failed\n");
        return 1;
    }
    if (!f.resolve(64, 64)) { f.teardown(); return 1; }
    f.tier.set_read_fail_test(true);
    if (!f.resolve(128, 64)) { f.teardown(); return 1; }
    const bool fail_zeroed = f.range_zeroed(128, 64);
    f.tier.set_read_fail_test(false);
    // Back-to-back window [192, 256): GPU rings immediately; wait kernel must not skip on a stale flag.
    if (!f.resolve(192, 64)) { f.teardown(); return 1; }
    const bool next_ok = f.range_matches(192, 64);
    // Re-resolving [128, 192) after resetting VRAM must now read SSD and recover exact bytes (no RAM poisoning).
    k::kv_stream_reset(f.map, f.stream);
    ck(cudaStreamSynchronize(f.stream), "reset sync 2");
    if (!f.resolve(128, 64)) { f.teardown(); return 1; }
    const bool retry_ok = f.range_matches(128, 64);
    const bool err1 = f.tier.counters().ssd_io_errors == 1;
    f.teardown();
    const bool ok = fail_zeroed && next_ok && retry_ok && err1;
    std::printf("failed_read_then_success [%s]: fail_zeroed=%d, next=%d, retry=%d, err=%d: %s\n",
                fp4 ? "nvfp4" : "int8", fail_zeroed, next_ok, retry_ok, err1, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// Rewind after a read failure must leave committed reads on SSD (< keep_blocks) healthy on the next window.
int rewind_clears_abort(bool fp4) {
    FailReadFixture f;
    if (!f.setup(fp4)) {
        std::fprintf(stderr, "rewind_clears_abort: setup failed\n");
        return 1;
    }
    if (!f.resolve(64, 64)) { f.teardown(); return 1; }
    f.tier.set_read_fail_test(true);
    if (!f.resolve(128, 64)) { f.teardown(); return 1; }
    f.tier.set_read_fail_test(false);
    // Rewind to block 200 (committed_blocks = 200), then re-resolve [128, 192) which is strictly < 200.
    if (!f.tier.rewind(200 * 4, 4)) { f.teardown(); return 1; }
    k::kv_stream_reset(f.map, f.stream);
    ck(cudaStreamSynchronize(f.stream), "reset sync");
    const uint64_t calls_before = f.tier.counters().ssd_calls;
    if (!f.resolve(128, 64)) { f.teardown(); return 1; }
    const bool same = f.range_matches(128, 64);
    const bool ssd_hit = f.tier.counters().ssd_calls > calls_before;
    const bool err1 = f.tier.counters().ssd_io_errors == 1;
    f.teardown();
    const bool ok = same && ssd_hit && err1;
    std::printf("rewind_clears_abort [%s]: bytes=%d, ssd_hit=%d, errors=%d: %s\n", fp4 ? "nvfp4" : "int8",
                same, ssd_hit, err1, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// Regression for shared-pool INT8 flush_committed(cache_in_ram=true): all blocks [old_c, target) must receive
// their K/V scales, not just block `old_c` before break.
int shared_flush_int8_scales() {
    FailReadFixture f;
    f.init_ref(64, /*fp4=*/false, 0x51a7c301u);
    std::string err;
    if (!f.tier.init("", f.n_blocks, 32, 64, f.layout, &err, /*use_shared_ram=*/true, /*shared_total_slots=*/64)) {
        std::fprintf(stderr, "shared_flush_int8_scales init failed: %s\n", err.c_str());
        return 1;
    }
    k::KvHostPools ring_dev{};
    k::KvSsdHostRing ring_host{};
    void* ring_base = nullptr;
    if (!k::kv_ssd_ring_alloc(f.n_blocks, f.layout, ring_dev, ring_host, ring_base)) {
        f.tier.shutdown();
        return 1;
    }
    f.tier.attach_write_ring(ring_dev, ring_host.k, ring_host.v, ring_host.k_scale, ring_host.v_scale);
    for (int64_t b = 0; b < 32; ++b) {
        std::memcpy(ring_host.k + (size_t) b * f.half, f.ref_k.data() + (size_t) b * f.half, f.half);
        std::memcpy(ring_host.v + (size_t) b * f.half, f.ref_v.data() + (size_t) b * f.half, f.half);
        std::memcpy(ring_host.k_scale + (size_t) b * 32, f.ref_ks.data() + (size_t) b * 32, k::kKvSsdScaleBytes);
        std::memcpy(ring_host.v_scale + (size_t) b * 32, f.ref_vs.data() + (size_t) b * 32, k::kKvSsdScaleBytes);
    }
    const bool flushed = f.tier.flush_committed(32, /*cache_in_ram=*/true, /*force=*/true);

    std::vector<uint8_t> got_k(32 * f.half), got_v(32 * f.half);
    std::vector<uint16_t> got_ks(32 * 32), got_vs(32 * 32);
    const bool host_ok = flushed &&
        f.tier.read_blocks_split_host(0, 32, got_k.data(), got_v.data(), got_ks.data(), got_vs.data()) &&
        std::memcmp(got_k.data(), f.ref_k.data(), 32 * f.half) == 0 &&
        std::memcmp(got_v.data(), f.ref_v.data(), 32 * f.half) == 0 &&
        std::memcmp(got_ks.data(), f.ref_ks.data(), 32 * 32 * sizeof(uint16_t)) == 0 &&
        std::memcmp(got_vs.data(), f.ref_vs.data(), 32 * 32 * sizeof(uint16_t)) == 0;

    f.alloc_vram(/*fp4=*/false);
    const bool gpu_ok = host_ok && f.resolve(0, 32) && f.range_matches(0, 32);
    f.teardown();
    k::kv_ssd_ring_free(ring_base);
    std::printf("shared_flush_int8_scales: host=%d gpu=%d: %s\n", host_ok, gpu_ok,
                (host_ok && gpu_ok) ? "PASS" : "FAIL");
    return (host_ok && gpu_ok) ? 0 : 1;
}

// Stress atomic RAM L2 locking (private ram_l2_mu_ and shared KvSsdSharedRamPool::mu_):
// runs GPU kv_ssd_resolve + worker poll_promote + host warm_blocks_host + dirty flush_committed +
// synchronized host readers concurrently under heavy CLOCK eviction pressure.
int ram_pool_concurrency(bool fp4, bool shared) {
    FailReadFixture f;
    f.n_committed = 128;
    f.init_ref(256, fp4, shared ? 0x13579bdfu : 0x2468ace0u);
    std::string err;
    const int64_t ram_slots = 16;
    const int64_t shared_total = shared ? 24 : 0;
    if (!f.tier.init("", f.n_blocks, ram_slots, 64, f.layout, &err, shared, shared_total)) {
        std::fprintf(stderr, "ram_pool_concurrency init failed: %s\n", err.c_str());
        return 1;
    }
    k::KvHostPools ring0_dev{};
    k::KvSsdHostRing ring0_host{};
    void* ring0_base = nullptr;
    if (!k::kv_ssd_ring_alloc(f.n_blocks, f.layout, ring0_dev, ring0_host, ring0_base)) {
        f.teardown();
        return 1;
    }
    f.tier.attach_write_ring(ring0_dev, ring0_host.k, ring0_host.v, ring0_host.k_scale, ring0_host.v_scale);
    for (int64_t b = 0; b < 128; ++b) {
        f.tier.write_ring_put_block_host(b, f.ref_k.data() + (size_t) b * f.half, f.ref_v.data() + (size_t) b * f.half,
                                         f.layout.has_scales ? f.ref_ks.data() + (size_t) b * 32 : nullptr,
                                         f.layout.has_scales ? f.ref_vs.data() + (size_t) b * 32 : nullptr);
    }
    if (!f.tier.flush_committed(128, /*cache_in_ram=*/false, /*force=*/true)) {
        k::kv_ssd_ring_free(ring0_base);
        f.teardown();
        return 1;
    }

    // Optional peer tier sharing the pool to overflow the 1024-slot minimum KvSsdSharedRamPool continuously.
    constexpr int64_t kPeerBlocks = 2048;
    k::KvSsdTier peer;
    k::KvHostPools peer_ring_dev{};
    std::vector<uint8_t> prk, prv;
    std::vector<uint16_t> prks, prvs;
    if (shared) {
        if (!peer.init("", kPeerBlocks, ram_slots, 64, f.layout, &err, true, shared_total)) {
            k::kv_ssd_ring_free(ring0_base);
            f.teardown();
            return 1;
        }
        prk.assign(64 * f.half, 0); prv.assign(64 * f.half, 0);
        if (f.layout.has_scales) { prks.assign(64 * 32, 0); prvs.assign(64 * 32, 0); }
        peer_ring_dev.ring_blocks = 64;
        peer.attach_write_ring(peer_ring_dev, prk.data(), prv.data(),
                               f.layout.has_scales ? prks.data() : nullptr,
                               f.layout.has_scales ? prvs.data() : nullptr);
        std::vector<uint8_t> pk(f.half, 0x5Au), pv(f.half, 0xA5u);
        std::vector<uint16_t> pks(f.layout.has_scales ? 32 : 0, 0x3C00u),
                              pvs(f.layout.has_scales ? 32 : 0, 0x3800u);
        for (int64_t b0 = 0; b0 < kPeerBlocks; b0 += 64) {
            for (int64_t b = b0; b < b0 + 64; ++b) {
                peer.write_ring_put_block_host(b, pk.data(), pv.data(),
                                               f.layout.has_scales ? pks.data() : nullptr,
                                               f.layout.has_scales ? pvs.data() : nullptr);
            }
            if (!peer.flush_committed(b0 + 64, /*cache_in_ram=*/false, /*force=*/true)) {
                peer.shutdown();
                k::kv_ssd_ring_free(ring0_base);
                f.teardown();
                return 1;
            }
        }
    }
    f.alloc_vram(fp4);

    std::atomic<bool> stop{false};
    std::atomic<int> failures{0};
    std::thread reader_warmer([&] {
        std::vector<int32_t> warm(24);
        std::vector<uint8_t> rk(24 * f.half), rv(24 * f.half), part_buf(24 * f.half);
        std::vector<uint16_t> rks(24 * 32), rvs(24 * 32);
        int iter = 0;
        while (!stop.load(std::memory_order_acquire)) {
            const int64_t base = (iter * 13) % (128 - 24);
            for (int i = 0; i < 24; ++i) warm[(size_t) i] = (int32_t) (base + i);
            if (!f.tier.warm_blocks_host(warm.data(), warm.size())) { failures.fetch_add(1); break; }
            if (!f.tier.read_blocks_split_host(base, 24, rk.data(), rv.data(),
                                                f.layout.has_scales ? rks.data() : nullptr,
                                                f.layout.has_scales ? rvs.data() : nullptr) ||
                std::memcmp(rk.data(), f.ref_k.data() + (size_t) base * f.half, 24 * f.half) != 0 ||
                std::memcmp(rv.data(), f.ref_v.data() + (size_t) base * f.half, 24 * f.half) != 0) {
                failures.fetch_add(1);
                break;
            }
            if (!f.tier.read_part_host(k::kKvPartV, base, 24, part_buf.data()) ||
                std::memcmp(part_buf.data(), f.ref_v.data() + (size_t) base * f.half, 24 * f.half) != 0) {
                failures.fetch_add(1);
                break;
            }
            ++iter;
        }
    });
    std::thread flusher([&] {
        for (int64_t b0 = 128; b0 < 256; b0 += 16) {
            for (int64_t b = b0; b < b0 + 16; ++b) {
                f.tier.write_ring_put_block_host(
                    b, f.ref_k.data() + (size_t) b * f.half, f.ref_v.data() + (size_t) b * f.half,
                    f.layout.has_scales ? f.ref_ks.data() + (size_t) b * 32 : nullptr,
                    f.layout.has_scales ? f.ref_vs.data() + (size_t) b * 32 : nullptr);
            }
            if (!f.tier.flush_committed(b0 + 16, /*cache_in_ram=*/true, /*force=*/true)) {
                failures.fetch_add(1);
                break;
            }
            std::this_thread::yield();
        }
        int piter = 0;
        std::vector<int32_t> pwarm(256);
        while (shared && !stop.load(std::memory_order_acquire)) {
            const int32_t pbase = (int32_t) ((piter * 256) % kPeerBlocks);
            for (int i = 0; i < 256; ++i) pwarm[(size_t) i] = pbase + i;
            if (!peer.warm_blocks_host(pwarm.data(), pwarm.size())) { failures.fetch_add(1); break; }
            ++piter;
        }
    });

    for (int w = 0; w < 40 && failures.load() == 0; ++w) {
        const int64_t first = (w * 11) % (128 - 32);
        k::kv_stream_reset(f.map, f.stream);
        ck(cudaStreamSynchronize(f.stream), "conc reset");
        if (!f.resolve(first, 32) || !f.range_matches(first, 32)) {
            failures.fetch_add(1);
            break;
        }
    }
    stop.store(true, std::memory_order_release);
    reader_warmer.join();
    flusher.join();

    // Verify dirty-evicted blocks [128, 256) landed cleanly (host + cold SSD resolve after RAM L2 clear).
    std::vector<uint8_t> gk(128 * f.half), gv(128 * f.half);
    std::vector<uint16_t> gks(128 * 32), gvs(128 * 32);
    const bool post_host_ok = failures.load() == 0 &&
        f.tier.read_blocks_split_host(128, 128, gk.data(), gv.data(),
                                      f.layout.has_scales ? gks.data() : nullptr,
                                      f.layout.has_scales ? gvs.data() : nullptr) &&
        std::memcmp(gk.data(), f.ref_k.data() + 128 * f.half, 128 * f.half) == 0 &&
        std::memcmp(gv.data(), f.ref_v.data() + 128 * f.half, 128 * f.half) == 0 &&
        (!f.layout.has_scales ||
         (std::memcmp(gks.data(), f.ref_ks.data() + 128 * 32, 128 * 32 * sizeof(uint16_t)) == 0 &&
          std::memcmp(gvs.data(), f.ref_vs.data() + 128 * 32, 128 * 32 * sizeof(uint16_t)) == 0));

    // Flush any still-resident dirty [128, 256) slots out of RAM L2 via normal CLOCK eviction (pigeonhole:
    // warming >= pool capacity of disjoint clean blocks displaces all tier0 dirty blocks), drain to SSD,
    // then clear RAM L2 so the final resolves must read all 128 blocks cold from SSD.
    bool evicted_ok = post_host_ok;
    if (shared) {
        std::vector<int32_t> ev(kPeerBlocks);
        std::iota(ev.begin(), ev.end(), 0);
        evicted_ok = evicted_ok && peer.warm_blocks_host(ev.data(), ev.size());
    } else {
        std::vector<int32_t> ev(64);
        std::iota(ev.begin(), ev.end(), 0);
        evicted_ok = evicted_ok && f.tier.warm_blocks_host(ev.data(), ev.size());
    }
    f.tier.drain_evict_writes(/*force=*/true);
    f.tier.clear_ram_cache();
    k::kv_stream_reset(f.map, f.stream);
    ck(cudaStreamSynchronize(f.stream), "conc cold reset");
    const bool post_ssd_ok = evicted_ok &&
        f.resolve(128, 64) && f.range_matches(128, 64) &&
        f.resolve(192, 64) && f.range_matches(192, 64) &&
        f.tier.counters().ssd_io_errors == 0 && (!shared || peer.counters().ssd_io_errors == 0);

    if (shared) peer.shutdown();
    f.teardown();
    k::kv_ssd_ring_free(ring0_base);
    std::printf("ram_pool_concurrency [%s/%s]: failures=%d host=%d ssd=%d: %s\n",
                fp4 ? "nvfp4" : "int8", shared ? "shared" : "private",
                failures.load(), post_host_ok, post_ssd_ok, post_ssd_ok ? "PASS" : "FAIL");
    return post_ssd_ok ? 0 : 1;
}

