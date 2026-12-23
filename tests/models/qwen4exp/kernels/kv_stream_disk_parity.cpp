// tests/models/qwen4exp/kernels/kv_stream_disk_parity.cpp - disk-backed INT8 KV streaming parity & failure tests (GPU).
//
// Compares disk-backed INT8 streaming (kv_stream_resolve_disk + KvDiskBacking) against a fully resident INT8 pool:
//   1. Sequential decode past ring wrap & VRAM eviction, attending 1..8 queries per batch: bitwise equal attention output,
//      map inversion invariants, zero overflow, non-zero disk reads & writes, un-flushed tail served from host ring.
//   2. Full verification window (n_q = 8 queries selecting >4096 distinct blocks) packed via flush_from_stage:
//      no dropped blocks, bitwise equal attention output, unpack roundtrip parity.
//   3. Prompt staging of the selected blocks: they equal the pool byte for byte, only the ones that are not resident and
//      the short gaps between them are read, the rest of the stage stays untouched, and a failed read is reported.
//   4. Failed disk read / out-of-range read error handling: latches error, sets wait_abort + doorbell->failed, and never
//      overwrites VRAM slots with zeroed/stale data.
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace k = basalt::kernels;

namespace {

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_stream_disk_parity: %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "cudaMalloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "cudaMemset");
    return p;
}

template <typename T>
void halloc_pair(size_t n, T** out_h, T** out_d) {
    void* h = nullptr;
    void* d = nullptr;
    ck(cudaHostAlloc(&h, n * sizeof(T) + 64, cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc");
    std::memset(h, 0, n * sizeof(T) + 64);
    ck(cudaHostGetDevicePointer(&d, h, 0), "cudaHostGetDevicePointer");
    *out_h = static_cast<T*>(h);
    *out_d = static_cast<T*>(d);
}

struct Int8Pools {
    k::KvHostPools dev{};
    int8_t* h_kq = nullptr;
    int8_t* h_vq = nullptr;
    uint16_t* h_ks = nullptr;
    uint16_t* h_vs = nullptr;
    bool is_host = false;

    void alloc(int64_t pages, const k::QsaShapes& s, bool host, int64_t ring_blocks = 0) {
        is_host = host;
        const size_t rows = (size_t) pages * (size_t) s.n_head_kv * (size_t) s.page_size;
        const size_t scale_elems = rows * (size_t) (s.head_dim / k::KV_Q8_GROUP);
        if (host) {
            halloc_pair<int8_t>(rows * (size_t) s.head_dim, &h_kq, &dev.k_q);
            halloc_pair<int8_t>(rows * (size_t) s.head_dim, &h_vq, &dev.v_q);
            halloc_pair<uint16_t>(scale_elems, &h_ks, &dev.k_scale);
            halloc_pair<uint16_t>(scale_elems, &h_vs, &dev.v_scale);
            dev.ring_blocks = ring_blocks;
        } else {
            dev.k_q = dalloc<int8_t>(rows * (size_t) s.head_dim);
            dev.v_q = dalloc<int8_t>(rows * (size_t) s.head_dim);
            dev.k_scale = dalloc<uint16_t>(scale_elems);
            dev.v_scale = dalloc<uint16_t>(scale_elems);
        }
    }

    void free_all() {
        if (is_host) {
            if (h_kq) cudaFreeHost(h_kq);
            if (h_vq) cudaFreeHost(h_vq);
            if (h_ks) cudaFreeHost(h_ks);
            if (h_vs) cudaFreeHost(h_vs);
        } else {
            if (dev.k_q) cudaFree(dev.k_q);
            if (dev.v_q) cudaFree(dev.v_q);
            if (dev.k_scale) cudaFree(dev.k_scale);
            if (dev.v_scale) cudaFree(dev.v_scale);
        }
        dev = k::KvHostPools{};
        h_kq = h_vq = nullptr;
        h_ks = h_vs = nullptr;
    }

    k::QsaAttnPools attn(const int32_t* table) const {
        k::QsaAttnPools a{};
        a.k_q = dev.k_q;
        a.v_q = dev.v_q;
        a.k_scale = dev.k_scale;
        a.v_scale = dev.v_scale;
        a.page_table = table;
        return a;
    }
};

k::KvStreamMap alloc_map(int64_t n_blocks, int64_t n_slots) {
    k::KvStreamMap m{};
    m.page_table = dalloc<int32_t>((size_t) n_blocks);
    m.slot_block = dalloc<int32_t>((size_t) n_slots);
    m.slot_stamp = dalloc<int32_t>((size_t) n_slots);
    m.slot_ref = dalloc<int32_t>((size_t) n_slots);
    m.miss_block = dalloc<int32_t>((size_t) n_slots);
    m.miss_slot = dalloc<int32_t>((size_t) n_slots);
    m.ctl = dalloc<int32_t>(k::kKvCtlInts);
    m.n_blocks = n_blocks;
    m.n_slots = n_slots;
    k::kv_stream_reset(m, nullptr);
    return m;
}

void free_map(k::KvStreamMap& m) {
    cudaFree(m.page_table);
    cudaFree(m.slot_block);
    cudaFree(m.slot_stamp);
    cudaFree(m.slot_ref);
    cudaFree(m.miss_block);
    cudaFree(m.miss_slot);
    cudaFree(m.ctl);
    m = k::KvStreamMap{};
}

std::vector<int32_t> selection(int64_t n_kv, int64_t width, std::mt19937& rng) {
    std::vector<int32_t> ids;
    if (n_kv <= width) {
        for (int64_t c = 0; c < n_kv; ++c) ids.push_back((int32_t) c);
        return ids;
    }
    const int64_t n_bid = n_kv / 4, tail = n_kv - n_bid * 4;
    std::set<int64_t> blocks;
    const int64_t want_full = (width - tail) / 4, part = (width - tail) % 4;
    std::uniform_int_distribution<int64_t> any(0, n_bid - 1), recent(std::max<int64_t>(0, n_bid - 2048), n_bid - 1);
    while ((int64_t) blocks.size() < want_full + (part ? 1 : 0)) blocks.insert(rng() % 2 ? recent(rng) : any(rng));
    int64_t partial_block = part ? *std::next(blocks.begin(), (long) (rng() % blocks.size())) : -1;
    for (int64_t b : blocks) {
        const int64_t take = b == partial_block ? part : 4;
        for (int64_t i = 0; i < take; ++i) ids.push_back((int32_t) (b * 4 + i));
    }
    for (int64_t c = n_bid * 4; c < n_kv; ++c) ids.push_back((int32_t) c);
    std::sort(ids.begin(), ids.end());
    return ids;
}

int test_decode_parity(const std::string& dir) {
    k::wait_abort_clear();
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t N = 28000, n_blocks = (N + 3) / 4, n_slots = 4608, ring_blocks = 512;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s), NQ = 8;
    const int64_t H = s.n_head_kv, D = s.head_dim, NH = s.n_head;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);

    Int8Pools ref, slots, host_ring;
    ref.alloc(n_blocks, s, false);
    slots.alloc(n_slots, s, false);
    host_ring.alloc(ring_blocks, s, true, ring_blocks);

    int32_t* ident = dalloc<int32_t>((size_t) n_blocks);
    {
        std::vector<int32_t> t((size_t) n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) t[(size_t) i] = (int32_t) i;
        ck(cudaMemcpy(ident, t.data(), (size_t) n_blocks * 4, cudaMemcpyHostToDevice), "ident");
    }
    k::KvStreamMap m = alloc_map(n_blocks, n_slots);

    k::KvDiskBacking disk;
    std::string err;
    if (!disk.init(dir, 1, n_blocks, s, err, ring_blocks, k::kKvDiskMaxWindowBlocks) ||
        !disk.register_layer(0, host_ring.h_kq, host_ring.h_vq, host_ring.h_ks, host_ring.h_vs, err)) {
        std::fprintf(stderr, "disk init/register failed: %s\n", err.c_str());
        return 1;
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
    std::vector<int32_t> pt((size_t) n_blocks), sb((size_t) n_slots);

    int batches = 0, bad = 0;
    for (int64_t pos = 0; pos < N; ++pos) {
        for (float& x : hk) x = nd(rng) * ((pos % 17 == 0) ? 25.f : 1.f);
        for (float& x : hv) x = nd(rng);
        const int32_t st[4] = {(int32_t) pos, (int32_t) (pos + 1), (int32_t) ((pos + 1) / 4), 0};
        ck(cudaMemcpy(kc, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice), "k");
        ck(cudaMemcpy(vc, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice), "v");
        ck(cudaMemcpy(step, st, sizeof(st), cudaMemcpyHostToDevice), "step");
        k::kv_append_q8_step(ref.dev.k_q, ref.dev.v_q, ref.dev.k_scale, ref.dev.v_scale, ident, step, kc, vc, s, nullptr,
                             nullptr);
        k::kv_append_q8_step(slots.dev.k_q, slots.dev.v_q, slots.dev.k_scale, slots.dev.v_scale, m.page_table, step, kc,
                             vc, s, nullptr, &host_ring.dev);

        // Flush completed blocks periodically while leaving the active tail + recent blocks in the RAM ring.
        const int64_t complete_blocks = (pos + 1) / 4;
        if (complete_blocks - disk.flushed_blocks(0) >= 64) {
            ck(cudaDeviceSynchronize(), "pre-flush sync");
            if (!disk.flush_committed(0, complete_blocks, err)) {
                std::fprintf(stderr, "flush_committed failed: %s\n", err.c_str());
                ++bad;
                break;
            }
        }

        if (pos % 131 != 130 && pos != N - 1) continue;

        const int n_q = 1 + (int) (rng() % NQ);
        std::vector<int32_t> hids((size_t) NQ * (size_t) cap, 0), hst((size_t) NQ * 4, 0);
        for (int t = 0; t < n_q; ++t) {
            const int64_t p = std::max<int64_t>(0, pos - (n_q - 1 - t)), n_kv = p + 1;
            const int64_t width = std::min<int64_t>(n_kv, cap);
            const std::vector<int32_t> sel = selection(n_kv, width, rng);
            std::copy(sel.begin(), sel.end(), hids.begin() + (size_t) t * (size_t) cap);
            hst[t * 4 + 0] = (int32_t) p;
            hst[t * 4 + 1] = (int32_t) n_kv;
            hst[t * 4 + 2] = (int32_t) (n_kv / 4);
            hst[t * 4 + 3] = (int32_t) width;
        }
        for (float& x : hq) x = nd(rng);
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");
        ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "q");

        k::qsa_decode_attn_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, out_ref, n_q, nullptr);
        k::kv_stream_resolve_disk(m, slots.attn(m.page_table), host_ring.dev, disk.dev_for_layer(0), 0, ids, steps,
                                  n_q, cap, s, nullptr);
        k::qsa_decode_attn_batch(q, slots.attn(m.page_table), ids, steps, cap, s, scratch, out_str, n_q, nullptr);
        ck(cudaDeviceSynchronize(), "batch sync");

        if (disk.has_error() || k::wait_abort_code() != 0) {
            std::fprintf(stderr, "unexpected disk error at pos %lld: %s (abort=%s)\n", (long long) pos,
                         disk.last_error().c_str(), k::wait_abort_text(k::wait_abort_code()).c_str());
            ++bad;
            break;
        }

        ck(cudaMemcpy(a.data(), out_ref, (size_t) n_q * (size_t) (NH * D) * 4, cudaMemcpyDeviceToHost), "a");
        ck(cudaMemcpy(b2.data(), out_str, (size_t) n_q * (size_t) (NH * D) * 4, cudaMemcpyDeviceToHost), "b2");
        if (std::memcmp(a.data(), b2.data(), (size_t) n_q * (size_t) (NH * D) * 4) != 0) {
            if (bad++ < 5) std::fprintf(stderr, "  decode parity mismatch at pos %lld (n_q=%d)\n", (long long) pos, n_q);
        }

        ck(cudaMemcpy(pt.data(), m.page_table, (size_t) n_blocks * 4, cudaMemcpyDeviceToHost), "pt");
        ck(cudaMemcpy(sb.data(), m.slot_block, (size_t) n_slots * 4, cudaMemcpyDeviceToHost), "sb");
        for (int64_t bk = 0; bk < n_blocks; ++bk) {
            if (pt[(size_t) bk] < -1 || pt[(size_t) bk] >= n_slots ||
                (pt[(size_t) bk] >= 0 && sb[(size_t) pt[(size_t) bk]] != bk)) {
                if (bad++ < 5) std::fprintf(stderr, "  map broken at block %lld\n", (long long) bk);
                break;
            }
        }
        ++batches;
    }

    const k::KvStreamCounters sc = k::kv_stream_counters(m);
    const k::KvDiskCounters dc = disk.counters();
    std::printf("  decode parity: %d batches, lookups=%llu misses=%llu, disk_reads=%llu disk_writes=%llu, "
                "bypasses_cache=%d, failures=%d\n",
                batches, (unsigned long long) sc.lookups, (unsigned long long) sc.misses,
                (unsigned long long) dc.disk_reads, (unsigned long long) dc.disk_writes, (int) disk.bypasses_cache(),
                bad);
    if (sc.overflow || sc.misses == 0 || dc.disk_reads == 0 || dc.disk_writes == 0) ++bad;

    disk.release();
    free_map(m);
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
    ref.free_all();
    slots.free_all();
    host_ring.free_all();
    return bad;
}

int test_verify_window_and_stage(const std::string& dir) {
    k::wait_abort_clear();
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t n_blocks = 8192, n_slots = 4608, ring_blocks = 256;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s), NQ = 8;
    const int64_t NH = s.n_head, D = s.head_dim;

    Int8Pools ref, slots, unpack_chk, host_ring;
    ref.alloc(n_blocks, s, false);
    slots.alloc(n_slots, s, false);
    unpack_chk.alloc(256, s, false);
    host_ring.alloc(ring_blocks, s, true, ring_blocks);

    // Fill `ref` with deterministic distinct block patterns so every block corruption or drop is immediately visible.
    const size_t code_bytes = (size_t) n_blocks * (size_t) s.n_head_kv * (size_t) s.page_size * (size_t) D;
    const size_t scale_elems = (size_t) n_blocks * (size_t) s.n_head_kv * (size_t) s.page_size * (size_t) (D / k::KV_Q8_GROUP);
    std::vector<int8_t> hk(code_bytes), hv(code_bytes);
    std::vector<uint16_t> hks(scale_elems), hvs(scale_elems);
    for (int64_t b = 0; b < n_blocks; ++b) {
        const size_t boff = (size_t) b * 2048;
        for (size_t i = 0; i < 2048; ++i) {
            hk[boff + i] = (int8_t) (((b * 7 + (int64_t) i) % 120) - 60);
            hv[boff + i] = (int8_t) (((b * 11 + (int64_t) i * 3) % 120) - 60);
        }
        const size_t soff = (size_t) b * 32;
        for (size_t i = 0; i < 32; ++i) {
            hks[soff + i] = 0x3C00;   // 1.0 in fp16
            hvs[soff + i] = 0x3800;   // 0.5 in fp16
        }
    }
    ck(cudaMemcpy(ref.dev.k_q, hk.data(), code_bytes, cudaMemcpyHostToDevice), "ref k");
    ck(cudaMemcpy(ref.dev.v_q, hv.data(), code_bytes, cudaMemcpyHostToDevice), "ref v");
    ck(cudaMemcpy(ref.dev.k_scale, hks.data(), scale_elems * 2, cudaMemcpyHostToDevice), "ref ks");
    ck(cudaMemcpy(ref.dev.v_scale, hvs.data(), scale_elems * 2, cudaMemcpyHostToDevice), "ref vs");

    k::KvDiskBacking disk;
    std::string err;
    if (!disk.init(dir, 1, n_blocks, s, err, ring_blocks, k::kKvDiskMaxWindowBlocks) ||
        !disk.register_layer(0, host_ring.h_kq, host_ring.h_vq, host_ring.h_ks, host_ring.h_vs, err)) {
        std::fprintf(stderr, "verify disk init failed: %s\n", err.c_str());
        return 1;
    }

    int32_t* ident = dalloc<int32_t>((size_t) n_blocks);
    {
        std::vector<int32_t> t((size_t) n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) t[(size_t) i] = (int32_t) i;
        ck(cudaMemcpy(ident, t.data(), (size_t) n_blocks * 4, cudaMemcpyHostToDevice), "ident");
    }
    if (!disk.flush_from_stage(0, ref.attn(ident), 0, n_blocks, nullptr, err)) {
        std::fprintf(stderr, "flush_from_stage failed: %s\n", err.c_str());
        return 1;
    }

    // Verify unpack roundtrip from ref -> stage -> unpack_chk matches ref[0..256) byte-for-byte.
    k::kv_disk_pack_from_stage(ref.attn(ident), 0, 256, disk.dev_for_layer(0), nullptr);
    k::kv_disk_unpack_to_stage(unpack_chk.attn(ident), 0, 256, disk.dev_for_layer(0), nullptr);
    ck(cudaDeviceSynchronize(), "unpack sync");
    std::vector<int8_t> uk(256 * 2048);
    ck(cudaMemcpy(uk.data(), unpack_chk.dev.k_q, uk.size(), cudaMemcpyDeviceToHost), "unpack cmp");
    int bad = 0;
    if (std::memcmp(uk.data(), hk.data(), uk.size()) != 0) {
        std::fprintf(stderr, "  pack/unpack stage mismatch\n");
        ++bad;
    }

    // Build an 8-query verify window whose queries select >= 4096 DISTINCT blocks across [0, n_blocks).
    k::KvStreamMap m = alloc_map(n_blocks, n_slots);
    std::vector<int32_t> hids((size_t) NQ * (size_t) cap, 0), hst((size_t) NQ * 4, 0);
    std::set<int32_t> distinct_blocks;
    for (int t = 0; t < NQ; ++t) {
        const int64_t b_start = (int64_t) t * 512;
        int64_t idx = 0;
        for (int64_t b = 0; b < 512 && idx + 4 <= cap; ++b) {
            const int32_t bid = (int32_t) (b_start + b);
            distinct_blocks.insert(bid);
            for (int c = 0; c < 4; ++c) hids[(size_t) t * (size_t) cap + (size_t) idx++] = bid * 4 + c;
        }
        // Append up to 3 trailing cells from the next distinct block (total <= 513 blocks/query, ~4104 total).
        const int32_t extra_b = (int32_t) (4096 + t);
        distinct_blocks.insert(extra_b);
        for (int c = 0; c < 3 && idx < cap; ++c) hids[(size_t) t * (size_t) cap + (size_t) idx++] = extra_b * 4 + c;
        const int32_t p = extra_b * 4 + 2;
        hst[t * 4 + 0] = p;
        hst[t * 4 + 1] = p + 1;
        hst[t * 4 + 2] = (p + 1) / 4;
        hst[t * 4 + 3] = (int32_t) idx;
    }

    int32_t* ids = dalloc<int32_t>(hids.size());
    int32_t* steps = dalloc<int32_t>(hst.size());
    float* q = dalloc<float>((size_t) (NQ * NH * D));
    const uint64_t scr = k::qsa_decode_attn_scratch_floats(cap, s);
    float* scratch = dalloc<float>((size_t) (NQ * scr));
    float* out_ref = dalloc<float>((size_t) (NQ * NH * D));
    float* out_str = dalloc<float>((size_t) (NQ * NH * D));
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hq((size_t) (NQ * NH * D)), a((size_t) (NQ * NH * D)), b2((size_t) (NQ * NH * D));
    for (float& x : hq) x = nd(rng);
    ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
    ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");
    ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "q");

    k::qsa_decode_attn_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, out_ref, NQ, nullptr);
    k::kv_stream_resolve_disk(m, slots.attn(m.page_table), host_ring.dev, disk.dev_for_layer(0), 0, ids, steps, NQ,
                              cap, s, nullptr);
    k::qsa_decode_attn_batch(q, slots.attn(m.page_table), ids, steps, cap, s, scratch, out_str, NQ, nullptr);
    ck(cudaDeviceSynchronize(), "verify window sync");

    ck(cudaMemcpy(a.data(), out_ref, a.size() * 4, cudaMemcpyDeviceToHost), "a");
    ck(cudaMemcpy(b2.data(), out_str, b2.size() * 4, cudaMemcpyDeviceToHost), "b2");
    if (std::memcmp(a.data(), b2.data(), a.size() * 4) != 0) {
        std::fprintf(stderr, "  8-query 4104-block window attention DIFFERS!\n");
        ++bad;
    }

    const k::KvStreamCounters sc = k::kv_stream_counters(m);
    const k::KvDiskCounters dc = disk.counters();
    std::printf("  verify window (8q, %zu distinct blocks): misses=%llu disk_reads=%llu overflow=%d\n",
                distinct_blocks.size(), (unsigned long long) sc.misses, (unsigned long long) dc.disk_reads,
                (int) sc.overflow);
    if (sc.overflow || dc.disk_reads != distinct_blocks.size() || disk.has_error() || k::wait_abort_code() != 0) ++bad;

    disk.release();
    free_map(m);
    cudaFree(ident);
    cudaFree(ids);
    cudaFree(steps);
    cudaFree(q);
    cudaFree(scratch);
    cudaFree(out_ref);
    cudaFree(out_str);
    ref.free_all();
    slots.free_all();
    unpack_chk.free_all();
    host_ring.free_all();
    return bad;
}

int test_stage_selected(const std::string& dir) {
    k::wait_abort_clear();
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t n_blocks = 4099, past_blocks = 4001, n_slots = 1024, ring_blocks = 64, staging = 1024, rows = 24;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const size_t code = 2048, scale = 64;   // bytes of one block's K (or V) codes and scales
    std::mt19937 rng(7);

    Int8Pools ref, slots, stage, host_ring;
    ref.alloc(n_blocks, s, false);
    slots.alloc(n_slots, s, false);
    stage.alloc(n_blocks, s, false);
    host_ring.alloc(ring_blocks, s, true, ring_blocks);
    std::vector<std::vector<uint8_t>> want(4);
    void* const ref_planes[4] = {ref.dev.k_q, ref.dev.v_q, ref.dev.k_scale, ref.dev.v_scale};
    void* const stage_planes[4] = {stage.dev.k_q, stage.dev.v_q, stage.dev.k_scale, stage.dev.v_scale};
    const size_t len[4] = {code, code, scale, scale};
    for (int a = 0; a < 4; ++a) {
        want[a].resize((size_t) n_blocks * len[a]);
        for (uint8_t& b : want[a]) b = (uint8_t) rng();
        ck(cudaMemcpy(ref_planes[a], want[a].data(), want[a].size(), cudaMemcpyHostToDevice), "ref plane");
    }

    k::KvDiskBacking disk;
    std::string err;
    int32_t* ident = dalloc<int32_t>((size_t) n_blocks);
    std::vector<int32_t> t((size_t) n_blocks);
    for (int64_t i = 0; i < n_blocks; ++i) t[(size_t) i] = (int32_t) i;
    ck(cudaMemcpy(ident, t.data(), t.size() * 4, cudaMemcpyHostToDevice), "ident");
    if (!disk.init(dir, 1, n_blocks, s, err, ring_blocks, staging) ||
        !disk.register_layer(0, host_ring.h_kq, host_ring.h_vq, host_ring.h_ks, host_ring.h_vs, err) ||
        !disk.flush_from_stage(0, ref.attn(ident), 0, n_blocks, nullptr, err)) {
        std::fprintf(stderr, "stage_selected setup failed: %s\n", err.c_str());
        return 1;
    }

    // each row selects from its own context length, the longest past the staged range
    std::vector<int32_t> hids((size_t) (rows * cap), -1), hst((size_t) (rows * k::kStepCount), 0);
    std::set<int32_t> selected;
    for (int64_t r = 0; r < rows; ++r) {
        const std::vector<int32_t> sel = selection(r + 1 == rows ? n_blocks * 4 : 9000 + r * 300, cap - 3, rng);
        std::copy(sel.begin(), sel.end(), hids.begin() + r * cap);
        hst[(size_t) (r * k::kStepCount + k::kStepWidth)] = (int32_t) sel.size();
        for (int32_t c : sel)
            if (c / 4 < past_blocks) selected.insert(c / 4);
    }
    int32_t* ids = dalloc<int32_t>(hids.size());
    int32_t* steps = dalloc<int32_t>(hst.size());
    uint32_t* mask = dalloc<uint32_t>((size_t) ((past_blocks + 31) / 32));
    ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
    ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");

    // the first row's blocks become resident
    k::KvStreamMap m = alloc_map(n_blocks, n_slots);
    k::kv_stream_resolve_disk(m, slots.attn(m.page_table), host_ring.dev, disk.dev_for_layer(0), 0, ids, steps, 1, cap, s,
                              nullptr);
    ck(cudaDeviceSynchronize(), "resident sync");
    std::vector<int32_t> table((size_t) n_blocks);
    ck(cudaMemcpy(table.data(), m.page_table, table.size() * 4, cudaMemcpyDeviceToHost), "table");
    size_t resident = 0;
    for (int32_t b : selected) resident += table[(size_t) b] >= 0;

    int bad = 0;
    auto run = [&](bool with_resident) {
        // what has to come from disk: the selected blocks that are not resident, and the short gaps between them
        std::set<int32_t> from_disk;
        int32_t last = -1;
        for (int32_t b : selected) {
            if (with_resident && table[(size_t) b] >= 0) continue;
            if (last >= 0 && b - last - 1 <= k::kKvDiskMaxGapBlocks)
                for (int32_t g = last + 1; g < b; ++g) from_disk.insert(g);
            from_disk.insert(b);
            last = b;
        }
        const size_t want_reads = from_disk.size();
        for (int a = 0; a < 4; ++a) ck(cudaMemset(stage_planes[a], 0x5A, want[a].size()), "stage sentinel");
        disk.reset_counters();
        if (!disk.stage_selected(0, stage.attn(ident), slots.attn(with_resident ? m.page_table : nullptr), past_blocks,
                                 rows, cap, ids, steps, mask, nullptr, err)) {
            std::fprintf(stderr, "  stage_selected failed: %s\n", err.c_str());
            ++bad;
            return;
        }
        size_t wrong = 0, touched = 0;
        for (int a = 0; a < 4; ++a) {
            std::vector<uint8_t> got(want[a].size());
            ck(cudaMemcpy(got.data(), stage_planes[a], got.size(), cudaMemcpyDeviceToHost), "stage read");
            for (int64_t b = 0; b < n_blocks; ++b) {
                const uint8_t* g = got.data() + (size_t) b * len[a];
                if (selected.count((int32_t) b) || from_disk.count((int32_t) b)) wrong += std::memcmp(g, want[a].data() + (size_t) b * len[a], len[a]) != 0;
                else touched += std::any_of(g, g + len[a], [](uint8_t v) { return v != 0x5A; });
            }
        }
        const uint64_t reads = disk.counters().disk_reads;
        std::printf("  stage selected (%zu of %lld blocks, resident %s): disk_reads=%llu (want %zu) wrong=%zu touched=%zu\n",
                    selected.size(), (long long) past_blocks, with_resident ? "used" : "off", (unsigned long long) reads,
                    want_reads, wrong, touched);
        if (wrong != 0 || touched != 0 || reads != want_reads) ++bad;
    };
    if (resident == 0 || selected.size() <= (size_t) staging || selected.size() == (size_t) past_blocks) ++bad;
    run(false);
    run(true);

    // more blocks than are on disk, then a read past the end of the file
    if (disk.stage_selected(0, stage.attn(ident), slots.attn(nullptr), n_blocks + 1, rows, cap, ids, steps, mask, nullptr, err))
        ++bad;
    if (!disk.truncate_backing_for_test(4096, err)) ++bad;
    err.clear();
    const bool failed = !disk.stage_selected(0, stage.attn(ident), slots.attn(nullptr), past_blocks, rows, cap, ids, steps,
                                             mask, nullptr, err);
    std::printf("  stage selected, truncated file: %s (%s)\n", failed ? "reported" : "NOT REPORTED", err.c_str());
    if (!failed || err.empty() || !disk.has_error()) ++bad;
    // the failure stays: a selection that needs no disk read is refused too
    const std::vector<int32_t> all_resident((size_t) n_blocks, 0);
    ck(cudaMemcpy(m.page_table, all_resident.data(), all_resident.size() * 4, cudaMemcpyHostToDevice), "table");
    if (disk.stage_selected(0, stage.attn(ident), slots.attn(m.page_table), past_blocks, rows, cap, ids, steps, mask, nullptr,
                            err)) {
        std::fprintf(stderr, "  stage_selected ran after a failed request\n");
        ++bad;
    }

    disk.release();
    free_map(m);
    for (void* p : {(void*) ident, (void*) ids, (void*) steps, (void*) mask}) cudaFree(p);
    ref.free_all();
    slots.free_all();
    stage.free_all();
    host_ring.free_all();
    return bad;
}

int test_scratch_file_safety(const std::string& dir) {
    const k::QsaShapes s = k::qsa_real_shapes();
    std::string err;
    int bad = 0;

    // 1. Collision: pre-create the exact path KvDiskBacking::init will construct; init must fail without
    //    overwriting or deleting the existing file.
    {
        k::KvDiskBacking d;
        char name_buf[128];
        std::snprintf(name_buf, sizeof(name_buf), "kv_disk_%lld_%llx.bin",
                      (long long) basalt::platform::process_id(),
                      (unsigned long long) reinterpret_cast<uintptr_t>(&d));
        const std::string collide_path = dir + "/" + name_buf;
        basalt::platform::remove_file(collide_path);

        void* raw = basalt::platform::DirectFile::alloc_aligned(k::kKvDiskPageBytes);
        std::memset(raw, 0xA5, k::kKvDiskPageBytes);
        basalt::platform::DirectFile pre;
        if (!pre.create_rw(collide_path, err, 1) || !pre.write_all(0, raw, k::kKvDiskPageBytes, err)) {
            std::fprintf(stderr, "collision pre-create failed: %s\n", err.c_str());
            basalt::platform::DirectFile::free_aligned(raw);
            return 1;
        }
        pre.close();

        err.clear();
        const bool ok = d.init(dir, 1, 16, s, err, 8, 8);
        std::memset(raw, 0, k::kKvDiskPageBytes);
        basalt::platform::DirectFile chk;
        const bool survived = chk.open(collide_path, err, 1) && chk.read_all(0, raw, k::kKvDiskPageBytes, err);
        bool intact = survived;
        for (size_t i = 0; intact && i < k::kKvDiskPageBytes; ++i)
            intact = static_cast<uint8_t*>(raw)[i] == 0xA5;
        chk.close();
        basalt::platform::DirectFile::free_aligned(raw);
        basalt::platform::remove_file(collide_path);

        std::printf("  scratch collision: init_failed=%d survived=%d intact=%d\n", (int) !ok, (int) survived, (int) intact);
        if (ok || !intact) bad = 1;
    }

    // 2. Post-create allocation failure: init creates the exclusive file, fails cudaHostAlloc, and leaves no file.
    {
        k::KvDiskBacking d;
        char name_buf[128];
        std::snprintf(name_buf, sizeof(name_buf), "kv_disk_%lld_%llx.bin",
                      (long long) basalt::platform::process_id(),
                      (unsigned long long) reinterpret_cast<uintptr_t>(&d));
        const std::string fail_path = dir + "/" + name_buf;
        basalt::platform::remove_file(fail_path);

        err.clear();
        const bool ok = d.init(dir, 1, 16, s, err, 8, 1ll << 40);
        (void) cudaGetLastError();   // clear the intentional cudaHostAlloc OOM before subsequent GPU tests
        bool gone = false;
        for (int i = 0; i < 50 && !gone; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            basalt::platform::DirectFile probe;
            gone = !probe.open(fail_path, err, 1);
        }
        basalt::platform::remove_file(fail_path);

        std::printf("  scratch failed-init cleanup: init_failed=%d gone=%d\n", (int) !ok, (int) gone);
        if (ok || !gone) bad = 1;
    }

    // 3. Replacement file survives release: on POSIX (where exclusive create unlinks on open), create a new
    //    marker file at the vacated path while the backing store is still open and confirm release() leaves it
    //    intact. On Windows (FILE_FLAG_DELETE_ON_CLOSE), confirm the open entry is removed on release().
    {
        k::KvDiskBacking d;
        err.clear();
        if (!d.init(dir, 1, 16, s, err, 8, 8)) {
            std::fprintf(stderr, "replacement test init failed: %s\n", err.c_str());
            return 1;
        }
        const std::string saved_path = d.file_path();
        const size_t slash = saved_path.find_last_of("/\\");
        const std::string saved_name = slash == std::string::npos ? saved_path : saved_path.substr(slash + 1);
        auto in_dir = [&]() {
            std::vector<basalt::platform::DirFile> files;
            basalt::platform::list_files(dir, files);
            for (const auto& f : files)
                if (f.name == saved_name) return true;
            return false;
        };

        if (!in_dir()) {
            void* raw = basalt::platform::DirectFile::alloc_aligned(k::kKvDiskPageBytes);
            std::memset(raw, 0xC3, k::kKvDiskPageBytes);
            basalt::platform::DirectFile marker;
            const bool created = marker.create_rw(saved_path, err, 1) &&
                                 marker.write_all(0, raw, k::kKvDiskPageBytes, err);
            marker.close();
            d.release();

            std::memset(raw, 0, k::kKvDiskPageBytes);
            basalt::platform::DirectFile chk;
            const bool survived = created && chk.open(saved_path, err, 1) &&
                                  chk.read_all(0, raw, k::kKvDiskPageBytes, err);
            bool intact = survived;
            for (size_t i = 0; intact && i < k::kKvDiskPageBytes; ++i)
                intact = static_cast<uint8_t*>(raw)[i] == 0xC3;
            chk.close();
            basalt::platform::DirectFile::free_aligned(raw);
            basalt::platform::remove_file(saved_path);

            std::printf("  scratch replacement survives release (unlinked on open): created=%d survived=%d intact=%d\n",
                        (int) created, (int) survived, (int) intact);
            if (!intact) bad = 1;
        } else {
            d.release();
            bool gone = false;
            for (int i = 0; i < 50 && !gone; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                gone = !in_dir();
            }
            std::printf("  scratch release removes delete-on-close file: gone=%d\n", (int) gone);
            if (!gone) bad = 1;
        }
    }
    return bad;
}

int test_failed_read_aborts(const std::string& dir) {
    k::wait_abort_clear();
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t n_blocks = 2048, n_slots = 1024, ring_blocks = 64;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);

    Int8Pools stage, slots, host_ring;
    stage.alloc(4, s, false);
    slots.alloc(n_slots, s, false);
    host_ring.alloc(ring_blocks, s, true, ring_blocks);

    // Fill slots K codes with 0x5A sentinel so we verify failed disk reads never leave zeroed data over sentinel or continue.
    ck(cudaMemset(slots.dev.k_q, 0x5A, (size_t) n_slots * 2048), "sentinel");

    k::KvDiskBacking disk;
    std::string err;
    if (!disk.init(dir, 1, n_blocks, s, err, ring_blocks, 1024) ||
        !disk.register_layer(0, host_ring.h_kq, host_ring.h_vq, host_ring.h_ks, host_ring.h_vs, err)) {
        std::fprintf(stderr, "fail test init failed: %s\n", err.c_str());
        return 1;
    }

    const k::KvDiskBytes plan = k::kv_disk_bytes(s, 1, n_blocks, 1024);
    const k::KvDiskBytes actual = disk.actual_bytes();
    if (actual.pinned != plan.pinned || actual.pageable != plan.pageable || actual.vram != plan.vram) {
        std::fprintf(stderr, "kv_disk_bytes mismatch: plan=(%llu,%llu,%llu) actual=(%llu,%llu,%llu)\n",
                     (unsigned long long) plan.pinned, (unsigned long long) plan.pageable,
                     (unsigned long long) plan.vram, (unsigned long long) actual.pinned,
                     (unsigned long long) actual.pageable, (unsigned long long) actual.vram);
        return 1;
    }

    int32_t* ident = dalloc<int32_t>(4);
    const int32_t id_h[4] = {0, 1, 2, 3};
    ck(cudaMemcpy(ident, id_h, sizeof(id_h), cudaMemcpyHostToDevice), "id");
    // Flush blocks [0, 4) honestly, then truncate the open backing handle below block 1's offset.
    // flushed_blocks remains 4 on both host and GPU, so blocks 1..3 pass the range check and their real
    // DirectFile reads fail short at EOF.
    if (!disk.flush_from_stage(0, stage.attn(ident), 0, 4, nullptr, err)) {
        std::fprintf(stderr, "fail test flush failed: %s\n", err.c_str());
        return 1;
    }
    if (!disk.truncate_backing_for_test(4096, err)) {
        std::fprintf(stderr, "fail test truncate failed: %s\n", err.c_str());
        return 1;
    }

    k::KvStreamMap m = alloc_map(n_blocks, n_slots);
    std::vector<int32_t> hids((size_t) cap, 0);
    for (int i = 0; i < 16; ++i) hids[(size_t) i] = i;   // cells 0..15 -> flushed blocks 0..3 (1..3 are past truncated EOF)
    const int32_t hst[4] = {15, 16, 4, 16};
    int32_t* ids = dalloc<int32_t>((size_t) cap);
    int32_t* steps = dalloc<int32_t>(4);
    ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
    ck(cudaMemcpy(steps, hst, sizeof(hst), cudaMemcpyHostToDevice), "steps");

    k::kv_stream_resolve_disk(m, slots.attn(m.page_table), host_ring.dev, disk.dev_for_layer(0), 0, ids, steps, 1, cap, s, nullptr);
    ck(cudaDeviceSynchronize(), "fail resolve sync");

    const std::string last_err = disk.last_error();
    const bool short_read = last_err.find("short or failed disk read") != std::string::npos;
    const bool no_reads_counted = disk.counters().disk_reads == 0;
    const bool detected = disk.has_error() && k::wait_abort_code() != 0 && short_read && no_reads_counted;
    std::vector<uint8_t> check_slots((size_t) n_slots * 2048);
    ck(cudaMemcpy(check_slots.data(), slots.dev.k_q, check_slots.size(), cudaMemcpyDeviceToHost), "check sentinel");
    bool untouched = true;
    for (uint8_t b : check_slots) {
        if (b != 0x5A) {
            untouched = false;
            break;
        }
    }
    std::printf("  failed read detection: has_error=%d abort_word=%s short_read=%d reads=%llu sentinel_untouched=%d (%s)\n",
                (int) disk.has_error(), k::wait_abort_code() ? "set" : "clear", (int) short_read,
                (unsigned long long) disk.counters().disk_reads, (int) untouched, last_err.c_str());

    int bad = (detected && untouched) ? 0 : 1;
    k::wait_abort_clear();
    disk.release();
    free_map(m);
    cudaFree(ident);
    cudaFree(ids);
    cudaFree(steps);
    stage.free_all();
    slots.free_all();
    host_ring.free_all();
    return bad;
}

int test_failed_mixed_ring_and_disk_reuse(const std::string& dir) {
    k::wait_abort_clear();
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t n_blocks = 256, disk_blocks = 128, ring_blocks = 256, n_slots = 1024, staging_blocks = 1024;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const int64_t half_codes = s.n_head_kv * s.page_size * s.head_dim;           // 2048
    const int64_t half_scales = s.n_head_kv * s.page_size * (s.head_dim / 64);   // 32

    Int8Pools stage, slots, host_ring;
    stage.alloc(disk_blocks, s, false);
    slots.alloc(n_slots, s, false);
    host_ring.alloc(ring_blocks, s, true, ring_blocks);

    std::vector<int8_t> hk((size_t) (n_blocks * half_codes)), hv((size_t) (n_blocks * half_codes));
    std::vector<uint16_t> hks((size_t) (n_blocks * half_scales)), hvs((size_t) (n_blocks * half_scales));
    for (int64_t b = 0; b < n_blocks; ++b) {
        for (int64_t i = 0; i < half_codes; ++i) {
            int8_t kc = (int8_t) (((b * 13 + i * 5) % 241) - 120);
            int8_t vc = (int8_t) (((b * 17 + i * 3 + 7) % 241) - 120);
            if ((uint8_t) kc == 0x5Au) kc = 0x5B;
            if ((uint8_t) vc == 0x5Au) vc = 0x5B;
            hk[(size_t) (b * half_codes + i)] = kc;
            hv[(size_t) (b * half_codes + i)] = vc;
        }
        for (int64_t i = 0; i < half_scales; ++i) {
            hks[(size_t) (b * half_scales + i)] = (uint16_t) (0x3800u + ((b * 7 + i) & 0x03FFu));
            hvs[(size_t) (b * half_scales + i)] = (uint16_t) (0x3400u + ((b * 11 + i * 3) & 0x03FFu));
        }
    }
    ck(cudaMemcpy(stage.dev.k_q, hk.data(), (size_t) (disk_blocks * half_codes), cudaMemcpyHostToDevice), "mix st k");
    ck(cudaMemcpy(stage.dev.v_q, hv.data(), (size_t) (disk_blocks * half_codes), cudaMemcpyHostToDevice), "mix st v");
    ck(cudaMemcpy(stage.dev.k_scale, hks.data(), (size_t) (disk_blocks * half_scales * 2), cudaMemcpyHostToDevice), "mix st ks");
    ck(cudaMemcpy(stage.dev.v_scale, hvs.data(), (size_t) (disk_blocks * half_scales * 2), cudaMemcpyHostToDevice), "mix st vs");
    for (int64_t b = disk_blocks; b < n_blocks; ++b) {
        std::memcpy(host_ring.h_kq + (size_t) (b * half_codes), hk.data() + (size_t) (b * half_codes), (size_t) half_codes);
        std::memcpy(host_ring.h_vq + (size_t) (b * half_codes), hv.data() + (size_t) (b * half_codes), (size_t) half_codes);
        std::memcpy(host_ring.h_ks + (size_t) (b * half_scales), hks.data() + (size_t) (b * half_scales), (size_t) (half_scales * 2));
        std::memcpy(host_ring.h_vs + (size_t) (b * half_scales), hvs.data() + (size_t) (b * half_scales), (size_t) (half_scales * 2));
    }

    int32_t* ident = dalloc<int32_t>((size_t) disk_blocks);
    std::vector<int32_t> idh((size_t) disk_blocks);
    for (int64_t i = 0; i < disk_blocks; ++i) idh[(size_t) i] = (int32_t) i;
    ck(cudaMemcpy(ident, idh.data(), idh.size() * 4, cudaMemcpyHostToDevice), "mix ident");

    // 64 disk misses [0, 64) + 128 ring hits [128, 256) (> 96 CTAs so every block enters the ring-copy loop).
    std::vector<int32_t> hids((size_t) cap, 0);
    int64_t n_sel = 0;
    for (int64_t b = 0; b < 64; ++b)
        for (int c = 0; c < 4; ++c) hids[(size_t) n_sel++] = (int32_t) (b * 4 + c);
    for (int64_t b = disk_blocks; b < n_blocks; ++b)
        for (int c = 0; c < 4; ++c) hids[(size_t) n_sel++] = (int32_t) (b * 4 + c);
    const int32_t hst[4] = {(int32_t) (255 * 4 + 3), (int32_t) (256 * 4), (int32_t) n_blocks, (int32_t) n_sel};

    int32_t *ids = dalloc<int32_t>((size_t) cap), *steps = dalloc<int32_t>(4);
    ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "mix ids");
    ck(cudaMemcpy(steps, hst, sizeof(hst), cudaMemcpyHostToDevice), "mix steps");

    k::KvDiskBacking disk;
    std::string err;
    if (!disk.init(dir, 1, n_blocks, s, err, ring_blocks, staging_blocks) ||
        !disk.register_layer(0, host_ring.h_kq, host_ring.h_vq, host_ring.h_ks, host_ring.h_vs, err)) {
        std::fprintf(stderr, "  mixed fail test init failed: %s\n", err.c_str());
        return 1;
    }

    k::KvStreamMap m = alloc_map(n_blocks, n_slots);
    std::vector<int32_t> pt((size_t) n_blocks);
    std::vector<int8_t> sk((size_t) (n_slots * half_codes)), sv((size_t) (n_slots * half_codes));
    std::vector<uint16_t> sks((size_t) (n_slots * half_scales)), svs((size_t) (n_slots * half_scales));

    auto pull_slots = [&]() {
        ck(cudaMemcpy(pt.data(), m.page_table, pt.size() * 4, cudaMemcpyDeviceToHost), "mix pt");
        ck(cudaMemcpy(sk.data(), slots.dev.k_q, sk.size(), cudaMemcpyDeviceToHost), "mix sk");
        ck(cudaMemcpy(sv.data(), slots.dev.v_q, sv.size(), cudaMemcpyDeviceToHost), "mix sv");
        ck(cudaMemcpy(sks.data(), slots.dev.k_scale, sks.size() * 2, cudaMemcpyDeviceToHost), "mix sks");
        ck(cudaMemcpy(svs.data(), slots.dev.v_scale, svs.size() * 2, cudaMemcpyDeviceToHost), "mix svs");
    };
    auto check_slot_exact = [&](int64_t b) -> bool {
        const int32_t sl = pt[(size_t) b];
        if (sl < 0 || sl >= n_slots) return false;
        return std::memcmp(sk.data() + (size_t) sl * (size_t) half_codes, hk.data() + (size_t) b * (size_t) half_codes, (size_t) half_codes) == 0 &&
               std::memcmp(sv.data() + (size_t) sl * (size_t) half_codes, hv.data() + (size_t) b * (size_t) half_codes, (size_t) half_codes) == 0 &&
               std::memcmp(sks.data() + (size_t) sl * (size_t) half_scales, hks.data() + (size_t) b * (size_t) half_scales, (size_t) half_scales * 2) == 0 &&
               std::memcmp(svs.data() + (size_t) sl * (size_t) half_scales, hvs.data() + (size_t) b * (size_t) half_scales, (size_t) half_scales * 2) == 0;
    };
    auto check_slot_sentinel = [&](int64_t b) -> bool {
        const int32_t sl = pt[(size_t) b];
        if (sl < 0 || sl >= n_slots) return false;
        const uint8_t* p = reinterpret_cast<const uint8_t*>(sk.data() + (size_t) sl * (size_t) half_codes);
        for (int64_t i = 0; i < half_codes; ++i)
            if (p[i] != 0x5Au) return false;
        return true;
    };

    int bad = 0;
    for (int cycle = 0; cycle < 5 && bad == 0; ++cycle) {
        // 1. Injected mixed failure: 128 ring hits + 64 failing disk misses.
        k::wait_abort_clear();
        disk.reset_state();
        disk.reset_counters();
        k::kv_stream_reset(m, nullptr);
        ck(cudaMemset(slots.dev.k_q, 0x5A, sk.size()), "mix sentinel 1");
        if (!disk.flush_from_stage(0, stage.attn(ident), 0, disk_blocks, nullptr, err) ||
            !disk.truncate_backing_for_test(4096, err)) {
            std::fprintf(stderr, "  mixed cycle %d flush/truncate failed: %s\n", cycle, err.c_str());
            bad = 1;
            break;
        }
        disk.reset_counters();
        k::kv_stream_resolve_disk(m, slots.attn(m.page_table), host_ring.dev, disk.dev_for_layer(0), 0, ids, steps, 1, cap, s, nullptr);
        ck(cudaDeviceSynchronize(), "mix fail sync");
        pull_slots();
        const bool short_read = disk.last_error().find("short or failed disk read") != std::string::npos;
        bool step1_ok = disk.has_error() && k::wait_abort_code() != 0 && short_read && disk.counters().disk_reads == 0;
        for (int64_t b = 0; b < 64 && step1_ok; ++b) step1_ok = check_slot_sentinel(b);
        for (int64_t b = disk_blocks; b < n_blocks && step1_ok; ++b) step1_ok = check_slot_exact(b);
        if (!step1_ok) {
            std::fprintf(stderr, "  mixed cycle %d step 1 (injected failure) FAILED (err=%d abort=%d short=%d reads=%llu)\n",
                         cycle, (int) disk.has_error(), (int) (k::wait_abort_code() != 0), (int) short_read,
                         (unsigned long long) disk.counters().disk_reads);
            bad = 1;
            break;
        }

        // 2. Latched-error abort (prep_failed == 1): neither ring nor staging copied.
        k::wait_abort_clear();
        k::kv_stream_reset(m, nullptr);
        ck(cudaMemset(slots.dev.k_q, 0x5A, sk.size()), "mix sentinel 2");
        k::kv_stream_resolve_disk(m, slots.attn(m.page_table), host_ring.dev, disk.dev_for_layer(0), 0, ids, steps, 1, cap, s, nullptr);
        ck(cudaDeviceSynchronize(), "mix latched sync");
        ck(cudaMemcpy(sk.data(), slots.dev.k_q, sk.size(), cudaMemcpyDeviceToHost), "mix sk 2");
        bool step2_ok = disk.has_error() && k::wait_abort_code() != 0;
        for (int8_t v : sk) {
            if ((uint8_t) v != 0x5Au) {
                step2_ok = false;
                break;
            }
        }
        if (!step2_ok) {
            std::fprintf(stderr, "  mixed cycle %d step 2 (latched abort) FAILED\n", cycle);
            bad = 1;
            break;
        }

        // 3. Clean reuse after abort.
        k::wait_abort_clear();
        disk.reset_state();
        disk.reset_counters();
        k::kv_stream_reset(m, nullptr);
        ck(cudaMemset(slots.dev.k_q, 0x5A, sk.size()), "mix sentinel 3");
        bool step3_ok = !disk.has_error() && disk.last_error().empty() && disk.flushed_blocks(0) == 0 &&
                        k::wait_abort_code() == 0;
        if (step3_ok && !disk.flush_from_stage(0, stage.attn(ident), 0, disk_blocks, nullptr, err)) {
            std::fprintf(stderr, "  mixed cycle %d re-flush failed: %s\n", cycle, err.c_str());
            step3_ok = false;
        }
        if (step3_ok) {
            k::kv_stream_resolve_disk(m, slots.attn(m.page_table), host_ring.dev, disk.dev_for_layer(0), 0, ids, steps, 1, cap, s, nullptr);
            ck(cudaDeviceSynchronize(), "mix reuse sync");
            pull_slots();
            step3_ok = !disk.has_error() && k::wait_abort_code() == 0 && disk.counters().disk_reads == 64;
            for (int64_t b = 0; b < 64 && step3_ok; ++b) step3_ok = check_slot_exact(b);
            for (int64_t b = disk_blocks; b < n_blocks && step3_ok; ++b) step3_ok = check_slot_exact(b);
        }
        if (!step3_ok) {
            std::fprintf(stderr, "  mixed cycle %d step 3 (clean reuse) FAILED (err=%d abort=%d reads=%llu)\n",
                         cycle, (int) disk.has_error(), (int) (k::wait_abort_code() != 0),
                         (unsigned long long) disk.counters().disk_reads);
            bad = 1;
            break;
        }
    }
    std::printf("  mixed ring+disk failure/abort/reuse (5 cycles): %s\n", bad == 0 ? "PASS" : "FAIL");

    k::wait_abort_clear();
    disk.release();
    free_map(m);
    cudaFree(ident);
    cudaFree(ids);
    cudaFree(steps);
    stage.free_all();
    slots.free_all();
    host_ring.free_all();
    return bad;
}

}  // namespace

int main() {
    k::wait_abort_clear();
    const std::string dir = basalt::platform::temp_dir() + "/basalt_kv_disk_parity";
    basalt::platform::make_dirs(dir);

    int bad = 0;
    std::printf("kv_stream_disk_parity:\n");
    bad += test_decode_parity(dir);
    bad += test_verify_window_and_stage(dir);
    bad += test_stage_selected(dir);
    bad += test_scratch_file_safety(dir);
    bad += test_failed_read_aborts(dir);
    bad += test_failed_mixed_ring_and_disk_reuse(dir);
    std::printf("%s\n", bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 1;
}
