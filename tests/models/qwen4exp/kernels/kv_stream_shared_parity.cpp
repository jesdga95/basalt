// tests/models/qwen4exp/kernels/kv_stream_shared_parity.cpp - GPU parity tests for cross-slot shared VRAM KV pool
// (RAM-streamed & disk-backed INT8/FP16/NVFP4: hot-slot protection, single-slot eviction, solo cross-slot eviction,
// padded segments, and multi-slot rewind/reset isolation).
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream_shared.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "kv_disk_test_util.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {

int g_fail = 0;

void expect(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++g_fail; }
}

void fill_owner_pool(kvtest::Pools& hp, int owner, int64_t n_blocks, const k::QsaShapes& s, int fmt) {
    const size_t elems = (size_t) s.n_head_kv * (size_t) s.page_size * (size_t) s.head_dim;
    const size_t scales = elems / (size_t) k::KV_Q8_GROUP;
    for (int64_t b = 0; b < n_blocks; ++b) {
        const uint32_t seed = (uint32_t) (owner * 100003 + b * 97 + 17);
        if (fmt == k::kKvQ4) {
            const size_t bytes = hp.block_plane_bytes(s);
            for (size_t i = 0; i < bytes; ++i) {
                hp.h_kq[(size_t) b * bytes + i] = (int8_t) ((seed + i * 7) & 255);
                hp.h_vq[(size_t) b * bytes + i] = (int8_t) ((seed + i * 13 + 31) & 255);
            }
        } else if (fmt == k::kKvInt8) {
            for (size_t i = 0; i < elems; ++i) {
                hp.h_kq[(size_t) b * elems + i] = (int8_t) (((seed + i * 7) & 0x7f) - 64);
                hp.h_vq[(size_t) b * elems + i] = (int8_t) (((seed + i * 13 + 31) & 0x7f) - 64);
            }
            for (size_t i = 0; i < scales; ++i) {
                hp.h_ks[(size_t) b * scales + i] = (uint16_t) (0x3800u | ((seed + i) & 0x03ffu));
                hp.h_vs[(size_t) b * scales + i] = (uint16_t) (0x3c00u | ((seed + i * 3) & 0x03ffu));
            }
        } else {
            for (size_t i = 0; i < elems; ++i) {
                hp.h_kp[(size_t) b * elems + i] = (uint16_t) ((seed + i * 5) & 0x7bffu);
                hp.h_vp[(size_t) b * elems + i] = (uint16_t) ((seed + i * 11 + 19) & 0x7bffu);
            }
        }
    }
}

bool verify_block_in_vram(const kvtest::Pools& vram, int32_t phys_slot, const kvtest::Pools& ref, int64_t blk,
                          const k::QsaShapes& s, int fmt) {
    const size_t elems = (size_t) s.n_head_kv * (size_t) s.page_size * (size_t) s.head_dim;
    const size_t scales = elems / (size_t) k::KV_Q8_GROUP;
    auto eq = [](const void* d, const void* h, size_t n, const char* w) {
        std::vector<uint8_t> buf(n);
        kvtest::ck(cudaMemcpy(buf.data(), d, n, cudaMemcpyDeviceToHost), w);
        return std::memcmp(buf.data(), h, n) == 0;
    };
    if (fmt == k::kKvQ4) {
        const size_t bytes = ref.block_plane_bytes(s);
        return eq(vram.k_bytes() + (size_t) phys_slot * bytes, ref.h_kq + (size_t) blk * bytes, bytes, "k_q4") &&
               eq(vram.v_bytes() + (size_t) phys_slot * bytes, ref.h_vq + (size_t) blk * bytes, bytes, "v_q4");
    }
    if (fmt == k::kKvInt8) {
        return eq(vram.dev.k_q + (size_t) phys_slot * elems, ref.h_kq + (size_t) blk * elems, elems, "k_q") &&
               eq(vram.dev.v_q + (size_t) phys_slot * elems, ref.h_vq + (size_t) blk * elems, elems, "v_q") &&
               eq(vram.dev.k_scale + (size_t) phys_slot * scales, ref.h_ks + (size_t) blk * scales, scales * 2, "k_s") &&
               eq(vram.dev.v_scale + (size_t) phys_slot * scales, ref.h_vs + (size_t) blk * scales, scales * 2, "v_s");
    }
    return eq(vram.dev.k_pool + (size_t) phys_slot * elems, ref.h_kp + (size_t) blk * elems, elems * 2, "k_p") &&
           eq(vram.dev.v_pool + (size_t) phys_slot * elems, ref.h_vp + (size_t) blk * elems, elems * 2, "v_p");
}

struct SharedEnv {
    k::QsaShapes s;
    int fmt = k::kKvInt8, owners = 0;
    int64_t blocks = 0, phys_slots = 0, cap = 0;
    kvtest::Pools vram;
    k::KvSharedMap m{};
    std::vector<int32_t*> d_pts;
    k::QsaSegSlot* d_slots = nullptr;
    k::QsaSeg* d_segs = nullptr;
    int32_t* d_ids = nullptr;
    int32_t* d_steps = nullptr;
    std::vector<int32_t> h_ids, h_steps;

    SharedEnv(const k::QsaShapes& sh, int f, int n_own, int64_t n_blk, int64_t n_sl, int64_t c, int rows,
              const std::vector<kvtest::Pools>& backing, const std::vector<k::QsaSeg>& segs)
        : s(sh), fmt(f), owners(n_own), blocks(n_blk), phys_slots(n_sl), cap(c),
          d_pts((size_t) n_own, nullptr), h_ids((size_t) rows * (size_t) c, 0),
          h_steps((size_t) rows * k::kStepCount, 0) {
        vram.alloc(phys_slots, s, false, 0, fmt);
        m.n_blocks = blocks; m.n_slots = phys_slots; m.n_owners = owners;
        m.page_tables = kvtest::dalloc<int32_t*>((size_t) owners);
        m.slot_owner = kvtest::dalloc<int32_t>((size_t) phys_slots);
        m.slot_block = kvtest::dalloc<int32_t>((size_t) phys_slots);
        m.slot_stamp = kvtest::dalloc<int32_t>((size_t) phys_slots);
        m.slot_ref = kvtest::dalloc<int32_t>((size_t) phys_slots);
        m.miss_owner = kvtest::dalloc<int32_t>((size_t) phys_slots);
        m.miss_block = kvtest::dalloc<int32_t>((size_t) phys_slots);
        m.miss_slot = kvtest::dalloc<int32_t>((size_t) phys_slots);
        m.ctl = kvtest::dalloc<int32_t>((size_t) k::kKvCtlInts);
        std::vector<k::QsaSegSlot> h_slots((size_t) owners);
        for (int o = 0; o < owners; ++o) {
            d_pts[(size_t) o] = kvtest::dalloc<int32_t>((size_t) blocks);
            expect(k::kv_shared_bind_owner(m, o, d_pts[(size_t) o]), "bind owner");
            k::QsaSegSlot& sl = h_slots[(size_t) o];
            sl.k_pool = vram.dev.k_pool; sl.v_pool = vram.dev.v_pool;
            sl.k_q4 = vram.dev.k_q4; sl.v_q4 = vram.dev.v_q4;
            sl.kv_fp4 = fmt == k::kKvQ4;
            sl.k_q = vram.dev.k_q; sl.v_q = vram.dev.v_q;
            sl.k_scale = vram.dev.k_scale; sl.v_scale = vram.dev.v_scale;
            sl.page_table = d_pts[(size_t) o];
            sl.host = backing[(size_t) o].dev;
        }
        expect(k::kv_shared_reset_all(m, nullptr), "reset all");
        kvtest::ck(cudaDeviceSynchronize(), "sync reset");
        d_slots = kvtest::dalloc<k::QsaSegSlot>((size_t) owners);
        kvtest::ck(cudaMemcpy(d_slots, h_slots.data(), (size_t) owners * sizeof(k::QsaSegSlot), cudaMemcpyHostToDevice), "slots");
        d_segs = kvtest::dalloc<k::QsaSeg>(segs.size());
        kvtest::ck(cudaMemcpy(d_segs, segs.data(), segs.size() * sizeof(k::QsaSeg), cudaMemcpyHostToDevice), "segs");
        d_ids = kvtest::dalloc<int32_t>(h_ids.size());
        d_steps = kvtest::dalloc<int32_t>(h_steps.size());
    }
    ~SharedEnv() {
        for (void* p : {(void*) d_slots, (void*) d_segs, (void*) d_ids, (void*) d_steps,
                        (void*) m.page_tables, (void*) m.slot_owner, (void*) m.slot_block, (void*) m.slot_stamp,
                        (void*) m.slot_ref, (void*) m.miss_owner, (void*) m.miss_block, (void*) m.miss_slot,
                        (void*) m.ctl})
            if (p != nullptr) cudaFree(p);
        for (int32_t* p : d_pts) if (p != nullptr) cudaFree(p);
        vram.free_all();
    }
    void set_blocks(int r, const std::vector<int64_t>& blks) {
        h_steps[(size_t) r * k::kStepCount + k::kStepWidth] = (int32_t) (blks.size() * (size_t) s.page_size);
        for (size_t i = 0; i < blks.size(); ++i)
            for (int64_t c = 0; c < s.page_size; ++c)
                h_ids[(size_t) r * (size_t) cap + i * (size_t) s.page_size + (size_t) c] = (int32_t) (blks[i] * s.page_size + c);
    }
    void set_range(int r, int64_t b0, int64_t nb) {
        std::vector<int64_t> blks((size_t) nb);
        for (int64_t i = 0; i < nb; ++i) blks[(size_t) i] = b0 + i;
        set_blocks(r, blks);
    }
    void upload_rows(int n_rows) const {
        kvtest::ck(cudaMemcpy(d_ids, h_ids.data(), (size_t) n_rows * (size_t) cap * sizeof(int32_t), cudaMemcpyHostToDevice), "ids");
        kvtest::ck(cudaMemcpy(d_steps, h_steps.data(), (size_t) n_rows * k::kStepCount * sizeof(int32_t), cudaMemcpyHostToDevice), "steps");
    }
    std::vector<int32_t> read_pt(int o) const {
        std::vector<int32_t> pt((size_t) blocks);
        kvtest::ck(cudaMemcpy(pt.data(), d_pts[(size_t) o], (size_t) blocks * sizeof(int32_t), cudaMemcpyDeviceToHost), "pt");
        return pt;
    }
    bool check_invariants() const {
        std::vector<int32_t> so((size_t) phys_slots), sb((size_t) phys_slots);
        kvtest::ck(cudaMemcpy(so.data(), m.slot_owner, (size_t) phys_slots * 4, cudaMemcpyDeviceToHost), "so");
        kvtest::ck(cudaMemcpy(sb.data(), m.slot_block, (size_t) phys_slots * 4, cudaMemcpyDeviceToHost), "sb");
        std::vector<std::vector<int32_t>> pts((size_t) owners);
        for (int o = 0; o < owners; ++o) pts[(size_t) o] = read_pt(o);
        for (int64_t j = 0; j < phys_slots; ++j) {
            if (so[(size_t) j] >= 0) {
                const int o = so[(size_t) j], b = sb[(size_t) j];
                if (o >= owners || b < 0 || b >= blocks || pts[(size_t) o][(size_t) b] != (int32_t) j) return false;
            }
        }
        for (int o = 0; o < owners; ++o)
            for (int64_t b = 0; b < blocks; ++b) {
                const int32_t sl = pts[(size_t) o][(size_t) b];
                if (sl != -1 && (sl < 0 || sl >= phys_slots || so[(size_t) sl] != o || sb[(size_t) sl] != (int32_t) b))
                    return false;
            }
        return true;
    }
};

void test_ram_shared(int fmt, const char* label) {
    const k::QsaShapes s = k::qsa_real_shapes();
    constexpr int kOwners = 4;
    constexpr int64_t kBlocks = 1536, kPhysSlots = 1024, kCap = 2048;
    std::vector<kvtest::Pools> hosts(kOwners);
    for (int o = 0; o < kOwners; ++o) { hosts[(size_t) o].alloc(kBlocks, s, true, 0, fmt); fill_owner_pool(hosts[(size_t) o], o, kBlocks, s, fmt); }

    // 1. Asymmetric resolve: owner 0 takes 768 blocks (75% of shared pool!), owners 1..3 take 64 each, +2 padded segs.
    std::vector<k::QsaSeg> segs = {{0, 0, 2, 0}, {1, 2, 1, 0}, {2, 3, 1, 0}, {3, 4, 1, 0}, {-1, 0, 0, 0}, {-1, 0, 0, 0}};
    SharedEnv env(s, fmt, kOwners, kBlocks, kPhysSlots, kCap, 5, hosts, segs);
    env.set_range(0, 0, 384); env.set_range(1, 384, 384);
    env.set_range(2, 0, 64); env.set_range(3, 100, 64); env.set_range(4, 200, 64);
    env.upload_rows(5);

    const k::QsaSegTable tab{env.d_slots, nullptr, env.d_segs, 5, (int) segs.size()};
    k::kv_stream_resolve_shared_seg(env.m, tab, env.d_ids, env.d_steps, kCap, s, nullptr);
    kvtest::ck(cudaDeviceSynchronize(), "resolve 1");
    expect(env.check_invariants(), "invariants after initial asymmetric batch resolve");
    const k::KvStreamCounters c1 = k::kv_shared_counters(env.m);
    expect(!c1.overflow && c1.misses == 960, "initial misses == 960 without overflow");

    k::kv_stream_resolve_shared_seg(env.m, tab, env.d_ids, env.d_steps, kCap, s, nullptr);
    kvtest::ck(cudaDeviceSynchronize(), "resolve 2");
    expect(k::kv_shared_counters(env.m).misses == 960, "repeat batch resolve has 0 misses");

    for (int o = 0; o < kOwners; ++o) {
        const auto pt = env.read_pt(o);
        const int64_t b0 = o == 2 ? 100 : (o == 3 ? 200 : 0), nb = o == 0 ? 768 : 64;
        for (int64_t b = b0; b < b0 + nb; b += 17)
            expect(pt[(size_t) b] >= 0 && verify_block_in_vram(env.vram, pt[(size_t) b], hosts[(size_t) o], b, s, fmt),
                   "bitwise block match after batch resolve");
    }

    // 2. Single-slot eviction of owner 1 -> owner 1 cleared, owner 0 keeps all 768 pages hot.
    expect(k::kv_shared_evict_slot(env.m, 1, nullptr), "evict slot 1");
    kvtest::ck(cudaDeviceSynchronize(), "sync evict 1");
    expect(env.check_invariants(), "invariants after evict slot 1");
    const auto pt0 = env.read_pt(0), pt1 = env.read_pt(1);
    int res0 = 0, res1 = 0;
    for (int32_t v : pt0) res0 += (v >= 0);
    for (int32_t v : pt1) res1 += (v >= 0);
    expect(res1 == 0 && res0 == 768, "evict slot 1 clears only slot 1 while keeping slot 0's 768 pages hot");

    // 3. Cross-slot eviction via solo resolve on owner 2 (500 new blocks forces eviction of owner 0's cold pages).
    env.set_range(0, 400, 500);
    env.upload_rows(1);
    k::kv_stream_resolve_shared_solo(env.m, 2, env.vram.attn(env.d_pts[2]), hosts[2].dev, fmt, env.d_ids, env.d_steps, 1, kCap, s, nullptr);
    kvtest::ck(cudaDeviceSynchronize(), "sync solo cross-slot evict");
    expect(env.check_invariants(), "invariants after solo cross-slot eviction");
    const auto pt2 = env.read_pt(2);
    for (int64_t b = 400; b < 900; b += 19)
        expect(pt2[(size_t) b] >= 0 && verify_block_in_vram(env.vram, pt2[(size_t) b], hosts[2], b, s, fmt),
               "solo cross-slot resolved blocks bitwise identical");

    for (auto& h : hosts) h.free_all();
    std::printf("kv_stream_shared_parity: RAM %s OK\n", label);
}

void copy_block_to_ring(kvtest::Pools& ring, int64_t rslot, const kvtest::Pools& truth, int64_t blk,
                        const k::QsaShapes& s, int fmt) {
    const size_t elems = (size_t) s.n_head_kv * (size_t) s.page_size * (size_t) s.head_dim;
    const size_t scales = elems / (size_t) k::KV_Q8_GROUP;
    if (fmt == k::kKvQ4) {
        const size_t bytes = truth.block_plane_bytes(s);
        std::memcpy(ring.h_kq + (size_t) rslot * bytes, truth.h_kq + (size_t) blk * bytes, bytes);
        std::memcpy(ring.h_vq + (size_t) rslot * bytes, truth.h_vq + (size_t) blk * bytes, bytes);
    } else if (fmt == k::kKvInt8) {
        std::memcpy(ring.h_kq + (size_t) rslot * elems, truth.h_kq + (size_t) blk * elems, elems);
        std::memcpy(ring.h_vq + (size_t) rslot * elems, truth.h_vq + (size_t) blk * elems, elems);
        std::memcpy(ring.h_ks + (size_t) rslot * scales, truth.h_ks + (size_t) blk * scales, scales * 2);
        std::memcpy(ring.h_vs + (size_t) rslot * scales, truth.h_vs + (size_t) blk * scales, scales * 2);
    } else {
        std::memcpy(ring.h_kp + (size_t) rslot * elems, truth.h_kp + (size_t) blk * elems, elems * 2);
        std::memcpy(ring.h_vp + (size_t) rslot * elems, truth.h_vp + (size_t) blk * elems, elems * 2);
    }
}

void test_disk_shared(int fmt, const char* label) {
    const k::QsaShapes s = k::qsa_real_shapes();
    constexpr int kOwners = 4, kQsaLayers = 2, test_layer = 1;
    constexpr int64_t kBlocks = 256, kRingBlocks = 64, kPhysSlots = 1024, kCap = 2048;

    const std::string dir = (std::filesystem::temp_directory_path() / ("basalt_kv_shared_disk_" + std::string(label))).string();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    k::KvDiskBacking disk;
    std::string err;
    expect(disk.init(dir, kQsaLayers, kBlocks, s, err, kRingBlocks, 1024, fmt, kOwners), "disk.init multi-slot");
    const k::KvDiskBytes planned = k::kv_disk_bytes(s, kQsaLayers, kBlocks, 1024, fmt, kOwners);
    const k::KvDiskBytes actual = disk.actual_bytes();
    expect(planned.pinned == actual.pinned && planned.vram == actual.vram, "multi-slot kv_disk_bytes matches actual");

    std::vector<kvtest::Pools> truth(kOwners), rings(kOwners), rings_l0(kOwners);
    const int64_t flushed[kOwners] = {192, 128, 0, 160}, valid[kOwners] = {212, 144, 36, 160};
    auto reg_ring = [&](int sid, kvtest::Pools& r, const char* w) {
        expect(r.register_layer(disk, sid, err), w);
    };
    for (int o = 0; o < kOwners; ++o) {
        truth[(size_t) o].alloc(kBlocks, s, true, 0, fmt);
        fill_owner_pool(truth[(size_t) o], o + 10, kBlocks, s, fmt);
        rings_l0[(size_t) o].alloc(kRingBlocks, s, true, kRingBlocks, fmt);
        rings[(size_t) o].alloc(kRingBlocks, s, true, kRingBlocks, fmt);
        const int s0 = o * kQsaLayers, s1 = s0 + test_layer;
        reg_ring(s0, rings_l0[(size_t) o], "reg l0");
        reg_ring(s1, rings[(size_t) o], "reg l1");
        for (int64_t w = 0; w < flushed[o];) {
            const int64_t batch = std::min<int64_t>(kRingBlocks, flushed[o] - w);
            for (int64_t i = 0; i < batch; ++i) copy_block_to_ring(rings[(size_t) o], (w + i) % kRingBlocks, truth[(size_t) o], w + i, s, fmt);
            w += batch;
            expect(disk.flush_committed(s1, w, err), "flush_committed");
        }
        for (int64_t blk = flushed[o]; blk < valid[o]; ++blk)
            copy_block_to_ring(rings[(size_t) o], blk % kRingBlocks, truth[(size_t) o], blk, s, fmt);
    }

    std::vector<k::QsaSeg> segs = {{0, 0, 1, 0}, {1, 1, 1, 0}, {2, 2, 1, 0}, {3, 3, 1, 0}, {-1, 0, 0, 0}};
    SharedEnv env(s, fmt, kOwners, kBlocks, kPhysSlots, kCap, 4, rings, segs);
    std::vector<std::vector<int64_t>> sel(4);
    for (int64_t b = 0; b < 40; ++b) sel[0].push_back(b);
    for (int64_t b = 192; b < 212; ++b) sel[0].push_back(b);
    for (int64_t b = 5; b < 120; b += 3) sel[1].push_back(b);
    for (int64_t b = 128; b < 144; ++b) sel[1].push_back(b);
    for (int64_t b = 0; b < 36; ++b) sel[2].push_back(b);
    for (int64_t b = 10; b < 90; ++b) sel[3].push_back(b);
    for (int o = 0; o < 4; ++o) env.set_blocks(o, sel[(size_t) o]);
    env.upload_rows(4);

    const k::QsaSegTable tab{env.d_slots, nullptr, env.d_segs, 4, (int) segs.size()};
    k::kv_stream_resolve_shared_disk_seg(env.m, tab, disk.dev_for_batch(test_layer), test_layer, env.d_ids, env.d_steps, kCap, s, nullptr);
    kvtest::ck(cudaDeviceSynchronize(), "disk batch resolve");
    expect(!disk.has_error() && env.check_invariants(), "disk batch resolve clean & invariants hold");
    for (int o = 0; o < kOwners; ++o) {
        const auto pt = env.read_pt(o);
        for (int64_t b : sel[(size_t) o])
            expect(pt[(size_t) b] >= 0 && verify_block_in_vram(env.vram, pt[(size_t) b], truth[(size_t) o], b, s, fmt),
                   "multi-slot disk+ring resolved block bitwise identical");
    }

    // Slot 1 has nothing flushed on layer 0. Only its second layer needs a read on rewind.
    // The target ring cell has already wrapped, so a stale cell cannot pass the byte check.
    constexpr int64_t tail = 50;
    auto matches_ring = [&](int owner, int64_t block) {
        const auto& r = rings[(size_t) owner];
        const auto& ref = truth[(size_t) owner];
        const size_t slot = (size_t) (block % kRingBlocks), src = (size_t) block;
        const size_t bytes = r.block_plane_bytes(s), scales = r.block_scale_elems(s);
        return std::memcmp(r.h_k_bytes() + slot * bytes, ref.h_k_bytes() + src * bytes, bytes) == 0 &&
               std::memcmp(r.h_v_bytes() + slot * bytes, ref.h_v_bytes() + src * bytes, bytes) == 0 &&
               (!scales || (std::memcmp(r.h_ks + slot * scales, ref.h_ks + src * scales, scales * sizeof(uint16_t)) == 0 &&
                            std::memcmp(r.h_vs + slot * scales, ref.h_vs + src * scales, scales * sizeof(uint16_t)) == 0));
    };
    bool rewound = true;
    const auto reads = disk.counters().disk_reads;
    expect(disk.prepare_slot_decode_pos(1, flushed[1] * s.page_size, s.page_size, rewound, err) && !rewound,
           "slot 1 at its exact boundary needs no rewind");
    expect(disk.counters().disk_reads == reads && matches_ring(1, tail + kRingBlocks),
           "forward window leaves the wrapped ring cell alone");
    expect(disk.prepare_slot_decode_pos(1, tail * s.page_size + 2, s.page_size, rewound, err) && rewound, "rewind slot 1");
    expect(disk.flushed_blocks(kQsaLayers) == 0 && disk.flushed_blocks(kQsaLayers + test_layer) == tail,
           "only slot 1 layer 1 rewound");
    expect(disk.counters().disk_reads == reads + 1 && matches_ring(1, tail), "restored one exact partial page");
    expect(matches_ring(0, tail + 2 * kRingBlocks), "slot 0 kept its own page at the same ring index");
    expect(disk.flushed_blocks(0 * kQsaLayers + test_layer) == 192 && disk.flushed_blocks(3 * kQsaLayers + test_layer) == 160,
           "rewind slot 1 leaves slots 0 and 3 intact");
    disk.reset_slot(2);
    expect(disk.flushed_blocks(0 * kQsaLayers + test_layer) == 192, "reset_slot(2) leaves slot 0 intact");

    env.set_range(0, 100, 50);
    env.upload_rows(1);
    const int s3 = 3 * kQsaLayers + test_layer;
    k::kv_stream_resolve_shared_disk_solo(env.m, 3, env.vram.attn(env.d_pts[3]), rings[3].dev, disk.dev_for_layer(s3), s3,
                                          env.d_ids, env.d_steps, 1, kCap, s, nullptr);
    kvtest::ck(cudaDeviceSynchronize(), "solo disk resolve");
    expect(!disk.has_error() && env.check_invariants(), "solo disk resolve clean & invariants hold");
    const auto pt3 = env.read_pt(3);
    for (int64_t b = 100; b < 150; ++b)
        expect(pt3[(size_t) b] >= 0 && verify_block_in_vram(env.vram, pt3[(size_t) b], truth[3], b, s, fmt),
               "solo disk resolved block bitwise identical");

    disk.release();
    std::filesystem::remove_all(dir, ec);
    for (auto& h : truth) h.free_all();
    for (auto& h : rings) h.free_all();
    for (auto& h : rings_l0) h.free_all();
    std::printf("kv_stream_shared_parity: Disk %s OK\n", label);
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("kv_stream_shared_parity: no CUDA device, skipping\n");
        return 77;
    }
    test_ram_shared(k::kKvInt8, "int8");
    test_ram_shared(k::kKvF16, "fp16");
    test_disk_shared(k::kKvInt8, "int8");
    test_disk_shared(k::kKvF16, "fp16");
    test_ram_shared(k::kKvQ4, "nvfp4");
    test_disk_shared(k::kKvQ4, "nvfp4");
    if (g_fail != 0) { std::fprintf(stderr, "kv_stream_shared_parity: %d failure(s)\n", g_fail); return 1; }
    std::printf("kv_stream_shared_parity: ALL PASS\n");
    return 0;
}
