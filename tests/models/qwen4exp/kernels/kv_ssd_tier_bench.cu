// tests/models/qwen4exp/kernels/kv_ssd_tier_bench.cu - microbench for the 3-tier KV resolve and drain paths:
// us per call and achieved GB/s against the bytes each composition must move.
//
// The resolve kernels are declared in kv_ssd_tier_kernels.cuh, which a test cannot include, so this drives the
// public entry points (kv_ssd_resolve / kv_ssd_resolve_seg) exactly as the engine does and times the whole
// five-launch sequence. Each is run under three miss compositions -- VRAM-only (the Zero-PCIe fast path), all
// RAM L2 hits, all SSD misses -- because the bytes moved differ by an order of magnitude between them and a
// single number would mean nothing.
#include "kv_ssd_tier_parity.hpp"

#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"

namespace {

// One timed repetition of a call. The median of `batches` batches of `iters` launches, not one average: a single
// average over 50 launches let one slow batch dominate and the same binary swung 40-140% between runs.
template <typename F>
double time_us(F&& f, int iters, int batches, cudaStream_t s, cudaEvent_t e0, cudaEvent_t e1) {
    for (int i = 0; i < 3; ++i) f();                     // warm: first launch pays the module load
    std::vector<double> per;
    per.reserve((size_t) batches);
    for (int b = 0; b < batches; ++b) {
        ck(cudaEventRecord(e0, s), "event0");
        for (int i = 0; i < iters; ++i) f();
        ck(cudaEventRecord(e1, s), "event1");
        ck(cudaEventSynchronize(e1), "bench");
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        per.push_back(1e3 * ms / iters);
    }
    std::sort(per.begin(), per.end());
    return per[per.size() / 2];
}

// The bytes one resolve call must move for `n_miss` blocks of this layout: K+V codes into VRAM, plus the
// INT8 scales, plus (SSD misses) the staging read the worker filled.
inline double bytes_moved(const k::KvSsdTierDev& t, int64_t n_miss, bool from_ssd) {
    const double codes = 2.0 * n_miss * t.half_bytes;
    const double scales = t.has_scales ? 2.0 * n_miss * k::kKvSsdScaleBytes : 0.0;
    return codes + scales + (from_ssd ? n_miss * k::kKvSsdDiskBytes : 0.0);
}

void report(const char* what, const char* fmt, double us, double bytes) {
    std::printf("bench: %s %s: %.1f us, %.1f GB/s\n", what, fmt, us, bytes / us / 1e3);
}

// Builds a tier, a streamed map and the VRAM pools for one layout, then times the three compositions.
int bench_layout(bool fp4) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const k::KvSsdLayout layout = fp4 ? k::KvSsdLayout::fp4() : k::KvSsdLayout::int8();
    const size_t half = layout.half_bytes;
    const char* fmt = fp4 ? "nvfp4" : "int8";

    // n_vram must be >= kKvStreamMinSlots (1024) or the resolve kernel exits. 512 blocks are selected per call.
    const int64_t n_blocks = 4096, n_vram = 1024, n_ram = 512, pick = 512;
    // The drain cases put `pick` blocks through the write-ring, so the ring must hold at least that many.
    const int64_t ring_blocks = pick;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);

    uint8_t* packed = static_cast<uint8_t*>(basalt::platform::DirectFile::alloc_aligned((size_t) n_blocks * k::kKvSsdDiskBytes));
    if (!packed) { std::fprintf(stderr, "bench: packed alloc failed\n"); return 1; }
    std::memset(packed, 0, (size_t) n_blocks * k::kKvSsdDiskBytes);
    std::vector<uint16_t> ksc((size_t) n_blocks * 32), vsc((size_t) n_blocks * 32);
    for (int64_t b = 0; b < n_blocks; ++b) {
        std::memcpy(packed + (size_t) b * k::kKvSsdDiskBytes, packed + (size_t) b * k::kKvSsdDiskBytes, half);
        for (int i = 0; i < 32; ++i) {
            ksc[(size_t) b * 32 + i] = (uint16_t) (0x2100 + ((b + i) & 0x3FF));
            vsc[(size_t) b * 32 + i] = (uint16_t) (0x2200 + ((b * 3 + i) & 0x3FF));
        }
    }

    k::KvSsdTier tier;
    std::string err;
    if (!tier.init("", n_blocks, n_ram, n_vram, layout, &err)) {
        std::fprintf(stderr, "bench: tier init failed: %s\n", err.c_str());
        return 1;
    }
    if (!tier.put_blocks_bulk_host(0, n_blocks, packed, fp4 ? nullptr : ksc.data(), fp4 ? nullptr : vsc.data())) {
        std::fprintf(stderr, "bench: bulk put failed\n");
        return 1;
    }
    // The write-ring the drain cases need: a pinned ring of `ring_blocks` blocks, attached as the engine does.
    k::KvHostPools ring_dev{};
    k::KvSsdHostRing ring_host{};
    void* ring_base = nullptr;
    if (!k::kv_ssd_ring_alloc(ring_blocks, layout, ring_dev, ring_host, ring_base)) {
        std::fprintf(stderr, "bench: write-ring alloc failed\n");
        return 1;
    }
    tier.attach_write_ring(ring_dev, ring_host.k, ring_host.v, fp4 ? nullptr : ring_host.k_scale,
                           fp4 ? nullptr : ring_host.v_scale);

    k::QsaAttnPools pools{};
    int8_t* vk = dalloc<int8_t>((size_t) n_vram * half);
    int8_t* vv = dalloc<int8_t>((size_t) n_vram * half);
    if (fp4) { pools.k_q4 = reinterpret_cast<uint8_t*>(vk); pools.v_q4 = reinterpret_cast<uint8_t*>(vv); pools.kv_fp4 = true; }
    else {
        pools.k_q = vk; pools.v_q = vv;
        pools.k_scale = dalloc<uint16_t>((size_t) n_vram * 32);
        pools.v_scale = dalloc<uint16_t>((size_t) n_vram * 32);
    }

    k::KvStreamMap map{};
    map.n_blocks = n_blocks; map.n_slots = n_vram;
    map.page_table = dalloc<int32_t>((size_t) n_blocks);
    map.slot_block = dalloc<int32_t>((size_t) n_vram);
    map.slot_stamp = dalloc<int32_t>((size_t) n_vram);
    map.slot_ref = dalloc<int32_t>((size_t) n_vram);
    map.ctl = dalloc<int32_t>(k::kKvCtlInts);
    map.miss_block = dalloc<int32_t>((size_t) n_vram);
    map.miss_slot = dalloc<int32_t>((size_t) n_vram);
    pools.page_table = map.page_table;

    cudaStream_t stream = nullptr;
    ck(cudaStreamCreate(&stream), "stream");
    k::kv_stream_reset(map, stream);
    ck(cudaStreamSynchronize(stream), "reset");

    int32_t* d_ids = dalloc<int32_t>((size_t) cap);
    int32_t* d_steps = dalloc<int32_t>(k::kStepCount);
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "e0"); ck(cudaEventCreate(&e1), "e1");

    std::mt19937 rng(20261213);
    const int iters = 50;
    const int batches = 7;   // median of seven batches of 50 launches

    // Composition 1: VRAM-only. Resolve once to make the picked blocks resident, then re-resolve the same ids:
    // every lookup hits, dev_ctl[2] stays 0 and the Zero-PCIe path skips the promote wait and its fences.
    std::vector<int32_t> ids = make_selection(n_blocks, pick, 0, 1024, 1.0, rng);
    ck(cudaMemcpy(d_ids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "ids");
    int32_t h_steps[k::kStepCount]{};
    h_steps[k::kStepWidth] = (int32_t) ids.size();
    ck(cudaMemcpy(d_steps, h_steps, sizeof(h_steps), cudaMemcpyHostToDevice), "steps");
    k::kv_ssd_resolve(map, pools, tier.dev(), d_ids, d_steps, 1, cap, s, stream);
    ck(cudaStreamSynchronize(stream), "warm resolve");
    double us = time_us([&] { k::kv_ssd_resolve(map, pools, tier.dev(), d_ids, d_steps, 1, cap, s, stream); },
                        iters, batches, stream, e0, e1);
    report("kv_ssd_resolve", fmt, us, 0.0);   // no misses: nothing to move but the CLOCK sweep

    // Composition 2: all RAM L2 hits. Evict the VRAM residency but keep every block in RAM L2. The warm-up
    // reads into real buffers: read_blocks_split_host writes all four sections, and a null destination is only
    // safe because nothing dereferences it before the copy.
    k::kv_stream_reset(map, stream);
    ck(cudaStreamSynchronize(stream), "reset2");
    tier.clear_ram_cache();
    std::vector<uint8_t> warm_k((size_t) 64 * half), warm_v((size_t) 64 * half);
    std::vector<uint16_t> warm_ks((size_t) 64 * 32), warm_vs((size_t) 64 * 32);
    for (int64_t b = 0; b < n_blocks; b += 64)
        tier.read_blocks_split_host(b, 64, warm_k.data(), warm_v.data(),
                                    fp4 ? nullptr : warm_ks.data(), fp4 ? nullptr : warm_vs.data());
    us = time_us([&] { k::kv_ssd_resolve(map, pools, tier.dev(), d_ids, d_steps, 1, cap, s, stream); },
                 iters, batches, stream, e0, e1);
    report("kv_ssd_resolve RAM L2", fmt, us, bytes_moved(tier.dev(), pick, false));

    // Composition 3: all SSD misses. RAM L2 empty, so every miss goes to the worker and the staging copy.
    k::kv_stream_reset(map, stream);
    ck(cudaStreamSynchronize(stream), "reset3");
    tier.clear_ram_cache();
    us = time_us([&] { k::kv_ssd_resolve(map, pools, tier.dev(), d_ids, d_steps, 1, cap, s, stream); },
                 iters, batches, stream, e0, e1);
    report("kv_ssd_resolve SSD", fmt, us, bytes_moved(tier.dev(), pick, true));

    // The drain path: queue `pick` dirty RAM L2 slots, then time the whole-queue drain and the targeted one.
    std::vector<uint8_t> bk(half), bv(half);
    std::vector<uint16_t> bks(32), bvs(32);
    for (int64_t b = 0; b < pick; ++b) {
        if (!tier.write_ring_put_block_host(b, bk.data(), bv.data(),
                                            fp4 ? nullptr : bks.data(), fp4 ? nullptr : bvs.data()) ||
            !tier.flush_committed(b + 1, /*cache_in_ram=*/true, /*force=*/true)) {
            std::fprintf(stderr, "bench: drain setup failed at %lld\n", (long long) b);
            return 1;
        }
    }
    // The queue holds at most n_ram slots, so the first drain writes those and the rest stay pending; time the
    // drain that actually has work, then the targeted one over a subset of what is left.
    const auto t0 = Clock::now();
    tier.drain_evict_writes(/*force=*/true);
    const double full_us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
    report("drain_evict_writes", fmt, full_us, (double) pick * k::kKvSsdDiskBytes);

    // The requested blocks are the ones the last resolve claimed, read back from the map's device array. A host
    // vector of the same ids would be equivalent but would not exercise the path the engine uses.
    std::vector<int32_t> want((size_t) pick);
    ck(cudaMemcpy(want.data(), map.miss_block, (size_t) pick * sizeof(int32_t), cudaMemcpyDeviceToHost), "miss_block");
    const auto t1 = Clock::now();
    tier.drain_blocks(want.data(), (uint32_t) pick, /*force=*/true);
    const double sub_us = std::chrono::duration<double, std::micro>(Clock::now() - t1).count();
    report("drain_blocks", fmt, sub_us, (double) pick * k::kKvSsdDiskBytes);

    // The multi-slot path: one segment table whose n_seg segments each resolve into their own slot's map, as
    // --serve with max-running >= 1 does. The copy grid scales as clamp(96/nseg, 16, 96), so n_seg is the lever.
    for (const int nseg : {1, 6}) {
        std::vector<k::QsaSegSlot> slots((size_t) nseg);
        std::vector<k::KvStreamMap> maps((size_t) nseg);
        std::vector<int8_t*> seg_k((size_t) nseg), seg_v((size_t) nseg);
        for (int j = 0; j < nseg; ++j) {
            k::QsaSegSlot& e = slots[(size_t) j];
            seg_k[(size_t) j] = dalloc<int8_t>((size_t) n_vram * half);
            seg_v[(size_t) j] = dalloc<int8_t>((size_t) n_vram * half);
            if (fp4) { e.k_q4 = reinterpret_cast<uint8_t*>(seg_k[(size_t) j]); e.v_q4 = reinterpret_cast<uint8_t*>(seg_v[(size_t) j]); e.kv_fp4 = true; }
            else {
                e.k_q = seg_k[(size_t) j]; e.v_q = seg_v[(size_t) j];
                e.k_scale = dalloc<uint16_t>((size_t) n_vram * 32);
                e.v_scale = dalloc<uint16_t>((size_t) n_vram * 32);
            }
            k::KvStreamMap& m = maps[(size_t) j];
            m.n_blocks = n_blocks; m.n_slots = n_vram;
            m.page_table = dalloc<int32_t>((size_t) n_blocks);
            m.slot_block = dalloc<int32_t>((size_t) n_vram);
            m.slot_stamp = dalloc<int32_t>((size_t) n_vram);
            m.slot_ref = dalloc<int32_t>((size_t) n_vram);
            m.ctl = dalloc<int32_t>(k::kKvCtlInts);
            m.miss_block = dalloc<int32_t>((size_t) n_vram);
            m.miss_slot = dalloc<int32_t>((size_t) n_vram);
            e.map = m;
            e.page_table = m.page_table;
            e.ssd_tier = tier.dev();
        }
        // Every segment resolves the same ids into its own map; the tier is shared, as it is per QSA layer.
        std::vector<k::QsaSeg> segs((size_t) nseg);
        std::vector<int32_t> all_ids((size_t) nseg * ids.size());
        std::vector<int32_t> all_steps((size_t) nseg * k::kStepCount);
        for (int j = 0; j < nseg; ++j) {
            segs[(size_t) j] = k::QsaSeg{j, (int32_t) ((size_t) j * ids.size()), (int32_t) ids.size(), 0};
            std::copy(ids.begin(), ids.end(), all_ids.begin() + (size_t) j * ids.size());
            std::copy(h_steps, h_steps + k::kStepCount, all_steps.begin() + (size_t) j * k::kStepCount);
        }
        k::QsaSegSlot* d_slots = nullptr;
        ck(cudaMalloc((void**) &d_slots, (size_t) nseg * sizeof(k::QsaSegSlot)), "d_slots");
        ck(cudaMemcpy(d_slots, slots.data(), (size_t) nseg * sizeof(k::QsaSegSlot), cudaMemcpyHostToDevice), "slots");
        k::QsaSeg* d_segs = dalloc<k::QsaSeg>((size_t) nseg);
        ck(cudaMemcpy(d_segs, segs.data(), (size_t) nseg * sizeof(k::QsaSeg), cudaMemcpyHostToDevice), "segs");
        int32_t* d_sids = dalloc<int32_t>(all_ids.size());
        ck(cudaMemcpy(d_sids, all_ids.data(), all_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "sids");
        int32_t* d_ssteps = dalloc<int32_t>(all_steps.size());
        ck(cudaMemcpy(d_ssteps, all_steps.data(), all_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "ssteps");
        for (int j = 0; j < nseg; ++j) { k::kv_stream_reset(maps[(size_t) j], stream); }
        ck(cudaStreamSynchronize(stream), "seg reset");
        const k::QsaSegTable tab{d_slots, d_segs, d_segs, (int) ((size_t) nseg * ids.size()), nseg};
        // No warm-up here: twenty untimed launches did not move the 1624 us nvfp4 n_seg=1 figure (it reproduced
        // at 1620.8, 1623.2, 1624.1 and 1624.2), so the cost is in the configuration, not the first call.
        us = time_us([&] { k::kv_ssd_resolve_seg(tab, d_sids, d_ssteps, cap, s, stream); },
                     iters, batches, stream, e0, e1);
        // The label names n_seg: both lines otherwise print identically and the order is the only clue.
        std::printf("bench: kv_ssd_resolve_seg %s n_seg=%d: %.1f us, %.1f GB/s\n", fmt, nseg, us,
                    (double) nseg * bytes_moved(tier.dev(), pick, false) / us / 1e3);
        cudaFree(d_slots);
    }

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaStreamDestroy(stream);
    tier.shutdown();
    k::kv_ssd_ring_free(ring_base);
    basalt::platform::DirectFile::free_aligned(packed);
    return 0;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("No CUDA device; skipping.\n");
        return 77;
    }
    int rc = 0;
    for (const bool fp4 : {false, true}) rc |= bench_layout(fp4);
    return rc;
}