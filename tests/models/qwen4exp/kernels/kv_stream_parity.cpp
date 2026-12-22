// tests/models/qwen4exp/kernels/kv_stream_parity.cpp - KV streaming (kv_stream.hpp) against a fully resident pool (GPU, no model).
//
// Decodes a synthetic sequence twice: into a fully resident pool with the identity page table, and into a streamed
// layer (host copy + a small VRAM slot pool that must evict constantly). Every few cells a batch of 1-8 queries
// with selections shaped like the indexer's (whole 4-cell blocks, a partial threshold block, the tail block, half of
// them recent) is attended in both; `kv_stream_resolve` runs before the streamed attention. Checks:
//   1. the attention outputs are BITWISE equal (the streamed readers see exactly the resident values);
//   2. the residency map is consistent after every call (slot_block and page_table invert each other);
//   3. no call overflowed, and the hit/miss counters add up;
//   4. a ring (the MTP drafter's layout) restored from the host copy reads the same values as the resident pool;
//   5. that ring saved back (kv_ring_save) over a second host copy gives the first's bytes.
// INT8, FP16 and NVFP4 pools. Then the batch windows' form, kv_stream_resolve_seg (run_segments).
//
//     build/kv_stream_parity [--bench]
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <vector>

namespace k = basalt::kernels;

namespace {
int g_fail = 0;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset");
    return p;
}
template <typename T> T* halloc(size_t n) {   // pinned, mapped; returns the device pointer
    void* h = nullptr;
    void* d = nullptr;
    ck(cudaHostAlloc(&h, n * sizeof(T) + 64, cudaHostAllocMapped), "hostalloc");
    std::memset(h, 0, n * sizeof(T) + 64);
    ck(cudaHostGetDevicePointer(&d, h, 0), "devptr");
    return (T*) d;
}

struct Pools {   // one K/V pool set of `pages` pages
    k::KvHostPools p;   // reused as a plain pointer bundle
    void alloc(int64_t pages, const k::QsaShapes& s, int fmt, bool host) {
        const size_t rows = (size_t) pages * s.n_head_kv * s.page_size;
        if (fmt == k::kKvK8V5) {
            p.k_q80 = host ? halloc<uint8_t>(rows * k::kv_k8v5_key_bytes_per_head((int) s.head_dim))
                           : dalloc<uint8_t>(rows * k::kv_k8v5_key_bytes_per_head((int) s.head_dim));
            p.v_q51 = host ? halloc<uint8_t>(rows * k::kv_k8v5_value_bytes_per_head((int) s.head_dim))
                           : dalloc<uint8_t>(rows * k::kv_k8v5_value_bytes_per_head((int) s.head_dim));
        } else if (fmt == k::kKvQ4) {
            const size_t b = rows * k::kv_q4_bytes_per_head((int) s.head_dim);
            p.k_q4 = host ? halloc<uint8_t>(b) : dalloc<uint8_t>(b);
            p.v_q4 = host ? halloc<uint8_t>(b) : dalloc<uint8_t>(b);
        } else if (fmt == k::kKvInt8) {
            p.k_q = host ? halloc<int8_t>(rows * s.head_dim) : dalloc<int8_t>(rows * s.head_dim);
            p.v_q = host ? halloc<int8_t>(rows * s.head_dim) : dalloc<int8_t>(rows * s.head_dim);
            p.k_scale = host ? halloc<uint16_t>(rows * 4) : dalloc<uint16_t>(rows * 4);
            p.v_scale = host ? halloc<uint16_t>(rows * 4) : dalloc<uint16_t>(rows * 4);
        } else {
            p.k_pool = host ? halloc<uint16_t>(rows * s.head_dim) : dalloc<uint16_t>(rows * s.head_dim);
            p.v_pool = host ? halloc<uint16_t>(rows * s.head_dim) : dalloc<uint16_t>(rows * s.head_dim);
        }
    }
    k::QsaAttnPools attn(const int32_t* table) const {
        k::QsaAttnPools a;
        a.k_pool = p.k_pool; a.v_pool = p.v_pool; a.k_q = p.k_q; a.v_q = p.v_q; a.k_scale = p.k_scale;
        a.v_scale = p.v_scale; a.k_q4 = p.k_q4; a.v_q4 = p.v_q4; a.k_q80 = p.k_q80; a.v_q51 = p.v_q51;
        a.page_table = table;
        a.kv_fp4 = p.k_q4 != nullptr;   // the packed pool holds NVFP4 blocks
        return a;
    }
    void release(bool host) {
        auto drop = [&](void* ptr) {
            if (!ptr) return;
            if (host) {
                cudaPointerAttributes a{};
                if (cudaPointerGetAttributes(&a, ptr) == cudaSuccess && a.hostPointer) cudaFreeHost(a.hostPointer);
            } else {
                cudaFree(ptr);
            }
        };
        drop(p.k_pool); drop(p.v_pool); drop(p.k_q); drop(p.v_q); drop(p.k_scale); drop(p.v_scale);
        drop(p.k_q4); drop(p.v_q4); drop(p.k_q80); drop(p.v_q51);
        p = k::KvHostPools{};
    }
};

void append(const Pools& pl, const int32_t* table, const int32_t* step, const float* kc, const float* vc,
            const k::QsaShapes& s, int fmt, const k::KvHostPools* host) {
    if (fmt == k::kKvQ4) k::kv_append_q4_step(pl.p.k_q4, pl.p.v_q4, table, step, kc, vc, s, nullptr, host, true);
    else if (fmt == k::kKvInt8) k::kv_append_q8_step(pl.p.k_q, pl.p.v_q, pl.p.k_scale, pl.p.v_scale, table, step, kc, vc, s, nullptr, host);
    else k::kv_append_step(pl.p.k_pool, pl.p.v_pool, table, step, kc, vc, s, nullptr, host);
}

// A selection like qsa_block_topk's: ascending cells, whole blocks, the tail block's cells, and one partial block.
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

const uint8_t* host_of(const void* dev) {   // a mapped host pool's host address
    cudaPointerAttributes a{};
    ck(cudaPointerGetAttributes(&a, dev), "pointer attributes");
    if (a.hostPointer == nullptr) { std::fprintf(stderr, "no host address\n"); std::exit(2); }
    return (const uint8_t*) a.hostPointer;
}

struct HostArray { const uint8_t* x; const uint8_t* y; size_t len; };   // an array of two host copies, bytes per block
std::vector<HostArray> host_arrays(const Pools& x, const Pools& y, int fmt, const k::QsaShapes& s) {
    const size_t rows = (size_t) (s.n_head_kv * s.page_size);
    if (fmt == k::kKvQ4) {
        const size_t n = rows * k::kv_q4_bytes_per_head((int) s.head_dim);
        return {{host_of(x.p.k_q4), host_of(y.p.k_q4), n}, {host_of(x.p.v_q4), host_of(y.p.v_q4), n}};
    }
    if (fmt == k::kKvInt8) {
        const size_t c = rows * (size_t) s.head_dim, sc = rows * (size_t) (s.head_dim / k::KV_Q8_GROUP) * 2;
        return {{host_of(x.p.k_q), host_of(y.p.k_q), c}, {host_of(x.p.v_q), host_of(y.p.v_q), c},
                {host_of(x.p.k_scale), host_of(y.p.k_scale), sc}, {host_of(x.p.v_scale), host_of(y.p.v_scale), sc}};
    }
    const size_t n = rows * (size_t) s.head_dim * 2;
    return {{host_of(x.p.k_pool), host_of(y.p.k_pool), n}, {host_of(x.p.v_pool), host_of(y.p.v_pool), n}};
}

bool run(int fmt) {
    const char* name = fmt == k::kKvQ4 ? "nvfp4" : fmt == k::kKvInt8 ? "int8" : "fp16";
    k::QsaShapes s = k::qsa_real_shapes();
    const int64_t N = 40000, n_blocks = (N + 3) / 4, n_slots = 8 * 516 + 700;   // must evict: slots < blocks
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s), NQ = 8;
    const int64_t H = s.n_head_kv, D = s.head_dim, NH = s.n_head;
    std::mt19937 rng(7 + 4 * fmt);
    std::normal_distribution<float> nd(0.f, 1.f);

    Pools ref, slots, host;
    ref.alloc(n_blocks, s, fmt, false);
    slots.alloc(n_slots, s, fmt, false);
    host.alloc(n_blocks, s, fmt, true);
    int32_t* ident = dalloc<int32_t>(n_blocks);
    {
        std::vector<int32_t> t(n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) t[i] = (int32_t) i;
        ck(cudaMemcpy(ident, t.data(), n_blocks * 4, cudaMemcpyHostToDevice), "ident");
    }
    k::KvStreamMap m;
    m.page_table = dalloc<int32_t>(n_blocks);
    m.slot_block = dalloc<int32_t>(n_slots); m.slot_stamp = dalloc<int32_t>(n_slots); m.slot_ref = dalloc<int32_t>(n_slots);
    m.miss_block = dalloc<int32_t>(n_slots); m.miss_slot = dalloc<int32_t>(n_slots);
    m.ctl = dalloc<int32_t>(k::kKvCtlInts);
    m.n_blocks = n_blocks; m.n_slots = n_slots;
    k::kv_stream_reset(m, nullptr);

    float* kc = dalloc<float>(H * D);
    float* vc = dalloc<float>(H * D);
    int32_t* step = dalloc<int32_t>(k::kStepCount);
    int32_t* steps = dalloc<int32_t>(NQ * k::kStepCount);
    int32_t* ids = dalloc<int32_t>(NQ * cap);
    float* q = dalloc<float>(NQ * NH * D);
    const uint64_t scr = k::qsa_decode_attn_scratch_floats(cap, s);
    float* scratch = dalloc<float>(NQ * scr);
    float* out_ref = dalloc<float>(NQ * NH * D);
    float* out_str = dalloc<float>(NQ * NH * D);
    std::vector<float> hk(H * D), hv(H * D), hq(NQ * NH * D), a((size_t) NQ * NH * D), b2((size_t) NQ * NH * D);
    std::vector<int32_t> pt(n_blocks), sb(n_slots);

    int batches = 0, bad = 0;
    for (int64_t pos = 0; pos < N; ++pos) {
        for (auto& x : hk) x = nd(rng) * ((pos % 17 == 0) ? 30.f : 1.f);
        for (auto& x : hv) x = nd(rng);
        const int32_t st[4] = {(int32_t) pos, (int32_t) (pos + 1), (int32_t) ((pos + 1) / 4), 0};
        ck(cudaMemcpy(kc, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice), "k");
        ck(cudaMemcpy(vc, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice), "v");
        ck(cudaMemcpy(step, st, sizeof(st), cudaMemcpyHostToDevice), "step");
        append(ref, ident, step, kc, vc, s, fmt, nullptr);
        append(slots, m.page_table, step, kc, vc, s, fmt, &host.p);
        if (pos % 131 != 130 && pos != N - 1) continue;
        // a batch: n_q queries at the last n_q positions (as a verify window), each with its own selection
        const int n_q = 1 + (int) (rng() % NQ);
        std::vector<int32_t> hids((size_t) NQ * cap, 0), hst(NQ * 4, 0);
        for (int t = 0; t < n_q; ++t) {
            const int64_t p = std::max<int64_t>(0, pos - (n_q - 1 - t)), n_kv = p + 1;
            const int64_t width = std::min<int64_t>(n_kv, cap);
            const std::vector<int32_t> sel = selection(n_kv, width, rng);
            if ((int64_t) sel.size() != width) { std::fprintf(stderr, "selection size %zu != %lld\n", sel.size(), (long long) width); return false; }
            std::copy(sel.begin(), sel.end(), hids.begin() + (size_t) t * cap);
            hst[t * 4 + 0] = (int32_t) p; hst[t * 4 + 1] = (int32_t) n_kv; hst[t * 4 + 2] = (int32_t) (n_kv / 4);
            hst[t * 4 + 3] = (int32_t) width;
        }
        for (auto& x : hq) x = nd(rng);
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");
        ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "q");
        k::qsa_decode_attn_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, out_ref, n_q, nullptr);
        k::kv_stream_resolve(m, slots.attn(m.page_table), host.p, fmt, ids, steps, n_q, cap, s, nullptr);
        k::qsa_decode_attn_batch(q, slots.attn(m.page_table), ids, steps, cap, s, scratch, out_str, n_q, nullptr);
        ck(cudaDeviceSynchronize(), "batch");
        ck(cudaMemcpy(a.data(), out_ref, (size_t) n_q * NH * D * 4, cudaMemcpyDeviceToHost), "a");
        ck(cudaMemcpy(b2.data(), out_str, (size_t) n_q * NH * D * 4, cudaMemcpyDeviceToHost), "b");
        if (std::memcmp(a.data(), b2.data(), (size_t) n_q * NH * D * 4) != 0) {
            if (bad++ < 5) std::fprintf(stderr, "  %s pos %lld n_q %d: streamed attention differs\n", name, (long long) pos, n_q);
        }
        // the resolve leaves its miss count and arrival count at zero for the next call
        {
            int32_t ctl[k::kKvCtlInts];
            ck(cudaMemcpy(ctl, m.ctl, sizeof(ctl), cudaMemcpyDeviceToHost), "ctl");
            if (ctl[10] != 0 || ctl[12] != 0)
                if (bad++ < 5) std::fprintf(stderr, "  %s pos %lld: resolve left ctl[10]=%d ctl[12]=%d\n", name, (long long) pos, ctl[10], ctl[12]);
        }
        // the map inverts itself
        ck(cudaMemcpy(pt.data(), m.page_table, n_blocks * 4, cudaMemcpyDeviceToHost), "pt");
        ck(cudaMemcpy(sb.data(), m.slot_block, n_slots * 4, cudaMemcpyDeviceToHost), "sb");
        for (int64_t bk = 0; bk < n_blocks; ++bk) {
            if (pt[bk] < -1 || pt[bk] >= n_slots || (pt[bk] >= 0 && sb[pt[bk]] != bk)) {
                if (bad++ < 5) std::fprintf(stderr, "  map broken at block %lld (table %d)\n", (long long) bk, pt[bk]);
                break;
            }
        }
        for (int64_t sl = 0; sl < n_slots; ++sl)
            if (sb[sl] >= 0 && pt[sb[sl]] != sl) { if (bad++ < 5) std::fprintf(stderr, "  slot %lld not in the table\n", (long long) sl); break; }
        ++batches;
    }
    const k::KvStreamCounters c = k::kv_stream_counters(m);
    std::printf("  %s: %d batches, %llu block lookups, %llu misses (%.1f%% hit), overflow %d, %d failures\n",
                name, batches, (unsigned long long) c.lookups, (unsigned long long) c.misses,
                c.lookups ? 100.0 * (double) (c.lookups - c.misses) / (double) c.lookups : 0.0, (int) c.overflow, bad);
    if (c.overflow || c.calls != (uint64_t) batches || c.misses == 0 || c.misses >= c.lookups) ++bad;

    // All query blocks race for one cold page, then hit it on every replay.
    k::kv_stream_reset(m, nullptr);
    ck(cudaMemset(ids, 0, NQ * cap * sizeof(*ids)), "shared page");
    std::vector<int32_t> one(NQ * k::kStepCount);
    for (int t = 0; t < NQ; ++t) one[t * k::kStepCount + k::kStepWidth] = 1;
    ck(cudaMemcpy(steps, one.data(), one.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "shared steps");
    constexpr int repeats = 16;
    for (int i = 0; i < repeats; ++i)
        k::kv_stream_resolve(m, slots.attn(m.page_table), host.p, fmt, ids, steps, NQ, cap, s, nullptr);
    ck(cudaDeviceSynchronize(), "shared resolve");
    const auto shared = k::kv_stream_counters(m);
    int32_t slot = -1, stamp = 0, ref_bit = 0;
    ck(cudaMemcpy(&slot, m.page_table, sizeof(slot), cudaMemcpyDeviceToHost), "shared slot");
    if (slot >= 0 && slot < n_slots) {
        ck(cudaMemcpy(&stamp, m.slot_stamp + slot, sizeof(stamp), cudaMemcpyDeviceToHost), "shared stamp");
        ck(cudaMemcpy(&ref_bit, m.slot_ref + slot, sizeof(ref_bit), cudaMemcpyDeviceToHost), "shared ref");
    }
    if (shared.misses != 1 || shared.lookups != repeats * NQ || shared.calls != repeats || shared.overflow ||
        stamp != repeats || ref_bit != 1) {
        std::fprintf(stderr, "%s: shared page claim or hit state differs\n", name);
        ++bad;
    }

    // 4. a ring over the same host copy: blocks [b1 - R, b1) restored, read through `b % R`
    {
        const int64_t R = 1500, b1 = n_blocks, b0 = b1 - R;
        Pools ring;
        ring.alloc(R, s, fmt, false);
        int32_t* rt = dalloc<int32_t>(n_blocks);
        k::kv_ring_table(rt, n_blocks, R, nullptr);
        k::kv_ring_restore(ring.attn(rt), host.p, fmt, b0, b1, R, s, nullptr);
        const int64_t width = cap;
        std::vector<int32_t> hids((size_t) cap), hst = {(int32_t) (N - 1), (int32_t) N, (int32_t) (N / 4), (int32_t) width};
        for (int64_t i = 0; i < width; ++i) hids[i] = (int32_t) (N - width + i);   // the window's last cells
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), 16, cudaMemcpyHostToDevice), "steps");
        k::qsa_decode_attn_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, out_ref, 1, nullptr);
        k::qsa_decode_attn_batch(q, ring.attn(rt), ids, steps, cap, s, scratch, out_str, 1, nullptr);
        ck(cudaDeviceSynchronize(), "ring");
        ck(cudaMemcpy(a.data(), out_ref, (size_t) NH * D * 4, cudaMemcpyDeviceToHost), "a");
        ck(cudaMemcpy(b2.data(), out_str, (size_t) NH * D * 4, cudaMemcpyDeviceToHost), "b");
        const bool ok = std::memcmp(a.data(), b2.data(), (size_t) NH * D * 4) == 0;
        std::printf("  %s ring restore: %s\n", name, ok ? "identical" : "DIFFERS");
        if (!ok) ++bad;
        // 5. the ring saved back over a second host copy: blocks [b0, b1) byte-equal to the first's (on the CPU)
        Pools back;
        back.alloc(n_blocks, s, fmt, true);
        k::kv_ring_save(ring.attn(rt), back.p, fmt, b0, b1, R, s, nullptr);
        ck(cudaDeviceSynchronize(), "ring save");
        bool same = true;
        for (const auto& [x, y, len] : host_arrays(host, back, fmt, s))
            same = same && std::memcmp(x + (size_t) b0 * len, y + (size_t) b0 * len, (size_t) (b1 - b0) * len) == 0;
        std::printf("  %s ring save: %s\n", name, same ? "identical" : "DIFFERS");
        if (!same) ++bad;
    }
    return bad == 0;
}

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

// Prefill staging helpers: kv_save_to_host (bulk async D2H) and kv_stage_selected (sparse continuation staging with
// partial-page cell preservation and VRAM-resident D2D bypass) across all 4 formats and 1/2 KV heads (TP=2 & solo).
bool run_prefill_staging(bool bench) {
    const k::QsaShapes base_s = k::qsa_real_shapes();
    k::QsaShapes s = base_s;
    const int fmts[4] = {k::kKvInt8, k::kKvF16, k::kKvQ4, k::kKvK8V5};
    const char* fnames[4] = {"int8", "fp16", "nvfp4", "k8v5"};
    int bad = 0;
    k::QsaShapes bad_s = s; bad_s.page_size = 0;
    if (k::kv_stage_selected_ready(-1, s) || k::kv_stage_selected_ready(99, s) || k::kv_stage_selected_ready(k::kKvInt8, bad_s) ||
        k::kv_stage_selected(k::QsaAttnPools{}, k::KvHostPools{}, k::kKvInt8, bad_s, 0, 1, 1, nullptr, nullptr, nullptr, nullptr))
        { std::fprintf(stderr, "  prefill_staging: accepted invalid format/shape\n"); ++bad; }
    struct PlaneInfo { void* ptr; size_t page_bytes; };
    auto planes_of = [&](const Pools& pl, int fmt) -> std::vector<PlaneInfo> {
        const size_t rows = (size_t) (s.n_head_kv * s.page_size);
        if (fmt == k::kKvK8V5) return {{pl.p.k_q80, rows * k::kv_k8v5_key_bytes_per_head((int) s.head_dim)}, {pl.p.v_q51, rows * k::kv_k8v5_value_bytes_per_head((int) s.head_dim)}};
        if (fmt == k::kKvQ4) { const size_t n = rows * k::kv_q4_bytes_per_head((int) s.head_dim); return {{pl.p.k_q4, n}, {pl.p.v_q4, n}}; }
        if (fmt == k::kKvInt8) { const size_t c = rows * (size_t) s.head_dim, sc = rows * (size_t) (s.head_dim / k::KV_Q8_GROUP) * 2; return {{pl.p.k_q, c}, {pl.p.v_q, c}, {pl.p.k_scale, sc}, {pl.p.v_scale, sc}}; }
        const size_t n = rows * (size_t) s.head_dim * 2;
        return {{pl.p.k_pool, n}, {pl.p.v_pool, n}};
    };
    auto fill_rng = [](std::vector<uint8_t>& buf, std::mt19937& rng) {
        for (size_t i = 0; i < buf.size(); i += 4) { const uint32_t v = rng(); std::memcpy(buf.data() + i, &v, std::min<size_t>(4, buf.size() - i)); }
    };
    auto read_dev = [](const void* ptr, size_t n) { std::vector<uint8_t> out(n); ck(cudaMemcpy(out.data(), ptr, n, cudaMemcpyDeviceToHost), "rd"); return out; };
    cudaStream_t compute_s = nullptr, history_s = nullptr;
    cudaEvent_t ev_avail = nullptr, ev_app = nullptr, ev_hist_done = nullptr;
    ck(cudaStreamCreateWithFlags(&compute_s, cudaStreamNonBlocking), "cs"); ck(cudaStreamCreateWithFlags(&history_s, cudaStreamNonBlocking), "hs");
    for (cudaEvent_t* ep : {&ev_avail, &ev_app, &ev_hist_done}) ck(cudaEventCreateWithFlags(ep, cudaEventDisableTiming), "ev");
    for (const int64_t kv_heads : {int64_t{2}, int64_t{1}}) {
        s = base_s; s.n_head_kv = kv_heads; s.n_head = 8 * kv_heads;
    for (int fi = 0; fi < 4; ++fi) {
        const int fmt = fmts[fi]; if (!k::kv_stage_selected_ready(fmt, s)) { ++bad; continue; }
        const int bad0 = bad; constexpr int64_t kPages = 2048, kB0 = 257, kB1 = 1539;
        Pools stage, host, res; stage.alloc(kPages, s, fmt, false); host.alloc(kPages, s, fmt, true); res.alloc(kPages / 2, s, fmt, false);
        const auto sp = planes_of(stage, fmt), hp = planes_of(host, fmt), rp = planes_of(res, fmt);
        std::mt19937 rng(1337u + 17u * (unsigned) fi);
        std::vector<std::vector<uint8_t>> src_bytes(sp.size());
        for (size_t a = 0; a < sp.size(); ++a) {
            src_bytes[a].resize((size_t) kPages * sp[a].page_bytes); fill_rng(src_bytes[a], rng);
            ck(cudaMemcpy(sp[a].ptr, src_bytes[a].data(), src_bytes[a].size(), cudaMemcpyHostToDevice), "stage fill");
            std::memset((void*) host_of(hp[a].ptr), 0xA5, src_bytes[a].size());
        }
        int32_t* ident = dalloc<int32_t>(kPages);
        { std::vector<int32_t> h_id((size_t) kPages); for (int64_t p = 0; p < kPages; ++p) h_id[(size_t) p] = (int32_t) p;
          ck(cudaMemcpy(ident, h_id.data(), h_id.size() * 4, cudaMemcpyHostToDevice), "ident"); }
        // 1. kv_save_to_host subrange [kB0, kB1) parity with unique PRNG bytes per page.
        ck(cudaDeviceSynchronize(), "setup");
        if (!k::kv_save_to_host(stage.attn(ident), host.p, fmt, kB0, kB1, s, history_s)) ++bad;
        ck(cudaStreamSynchronize(history_s), "save_to_host sync");
        for (size_t a = 0; a < sp.size(); ++a) {
            const uint8_t* h = host_of(hp[a].ptr); const size_t pb = sp[a].page_bytes;
            for (int64_t p = 0; p < kPages; ++p)
                for (size_t j = 0; j < pb; ++j)
                    if (h[(size_t) p * pb + j] != (p >= kB0 && p < kB1 ? src_bytes[a][(size_t) p * pb + j] : (uint8_t) 0xA5)) {
                        std::fprintf(stderr, "  save_to_host %s plane %zu page %lld mismatch\n", fnames[fi], a, (long long) p);
                        ++bad; p = kPages; break;
                    }
        }
        // 2. kv_stage_selected: PRNG pages, shuffled resident slots, cap=2051 exclusive tail cols, rem 0..3, D2D canary.
        const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
        constexpr int64_t kRows = 16;
        int32_t *ids_d = dalloc<int32_t>((size_t) (kRows * cap)), *steps_d = dalloc<int32_t>((size_t) (kRows * k::kStepCount));
        uint32_t* mask_d = dalloc<uint32_t>((size_t) ((kPages + 31) / 32));
        if (kv_heads == 2 && fi == 0) {
            auto rej = [&](const int32_t* id, const int32_t* st, uint32_t* mk) {
                return k::kv_stage_selected(stage.attn(ident), host.p, fmt, s, 16, 1, 4, id, st, mk, compute_s);
            };
            if (rej(nullptr, steps_d, mask_d) || rej(ids_d, nullptr, mask_d) || rej(ids_d, steps_d, nullptr) ||
                rej(reinterpret_cast<const int32_t*>((uintptr_t) ids_d + 1), steps_d, mask_d) ||
                rej(ids_d, reinterpret_cast<const int32_t*>((uintptr_t) steps_d + 1), mask_d) ||
                rej(ids_d, steps_d, reinterpret_cast<uint32_t*>((uintptr_t) mask_d + 1)) || cudaGetLastError() != cudaSuccess)
                { std::fprintf(stderr, "  prefill_staging: accepted null/misaligned ids/steps/mask\n"); ++bad; }
        }
        int32_t* res_pt_d = dalloc<int32_t>(kPages);
        std::vector<int32_t> res_pt((size_t) kPages, -1), perm((size_t) kPages), slots((size_t) (kPages / 2));
        for (int64_t i = 0; i < kPages; ++i) perm[(size_t) i] = (int32_t) i;
        for (int64_t i = 0; i < kPages / 2; ++i) slots[(size_t) i] = (int32_t) i;
        std::shuffle(perm.begin(), perm.end(), rng); std::shuffle(slots.begin(), slots.end(), rng);
        for (int64_t i = 0; i < kPages / 2; ++i) res_pt[(size_t) perm[(size_t) i]] = slots[(size_t) i];
        ck(cudaMemcpy(res_pt_d, res_pt.data(), (size_t) kPages * 4, cudaMemcpyHostToDevice), "res_pt");

        for (const int rem : {0, 1, 2, 3}) {
            const int64_t past = 4096 + rem, hist_pages = (past + s.page_size - 1) / s.page_size;
            for (int mode = 0; mode < 3; ++mode) {   // 0: host only, 1: resident D2D, 2: resident D2D canary (^0x3C)
                const bool with_res = mode > 0, canary = mode == 2;
                for (size_t a = 0; a < sp.size(); ++a) {
                    const size_t pb = sp[a].page_bytes, total = (size_t) kPages * pb;
                    std::memcpy(const_cast<uint8_t*>(host_of(hp[a].ptr)), src_bytes[a].data(), total);
                    std::vector<uint8_t> rbuf((size_t) (kPages / 2) * pb), st_init(total, 0x5A);
                    for (int64_t p = 0; p < kPages; ++p)
                        if (res_pt[(size_t) p] >= 0) {
                            const size_t sl = (size_t) res_pt[(size_t) p];
                            for (size_t j = 0; j < pb; ++j)
                                rbuf[sl * pb + j] = (uint8_t) (src_bytes[a][(size_t) p * pb + j] ^ (canary ? 0x3Cu : 0u));
                        }
                    ck(cudaMemcpy(rp[a].ptr, rbuf.data(), rbuf.size(), cudaMemcpyHostToDevice), "res fill");
                    if (rem > 0) {
                        const size_t cb = pb / (size_t) (s.n_head_kv * s.page_size), pbase = (size_t) (hist_pages - 1) * pb;
                        for (int64_t h_i = 0; h_i < s.n_head_kv; ++h_i)
                            for (int64_t c_i = rem; c_i < s.page_size; ++c_i)
                                std::memset(st_init.data() + pbase + (size_t) (h_i * s.page_size + c_i) * cb, 0xC3, cb);
                    }
                    ck(cudaMemcpy(sp[a].ptr, st_init.data(), total, cudaMemcpyHostToDevice), "stage init");
                }
                std::vector<int32_t> h_ids((size_t) (kRows * cap), -1), h_steps((size_t) (kRows * k::kStepCount), 0);
                std::vector<uint8_t> want_page((size_t) hist_pages, 0);
                const int64_t widths[10] = {0, 31, 32, 33, 255, 256, 257, 2048, cap, 128}, tail_pg[3] = {1017, 1019, 1021};
                for (int64_t r = 0; r < kRows; ++r) {
                    const int64_t w = r < 10 ? widths[r] : 160;
                    if (w == 0) continue;
                    if (r == 8 && cap >= 2051) {
                        h_steps[(size_t) (r * k::kStepCount + k::kStepWidth)] = (int32_t) cap;
                        for (int64_t c = 0; c < 2048; ++c) { h_ids[(size_t) (r * cap + c)] = (int32_t) c; want_page[(size_t) (c / s.page_size)] = 1; }
                        for (int64_t ki = 0; ki < 3 && 2048 + ki < cap; ++ki) {
                            h_ids[(size_t) (r * cap + 2048 + ki)] = (int32_t) (tail_pg[ki] * s.page_size + (ki % s.page_size));
                            want_page[(size_t) tail_pg[ki]] = 1;
                        }
                        continue;
                    }
                    auto sel = selection(past - 48, std::min<int64_t>(cap, w), rng);
                    if (r == 1 && rem > 0) {
                        sel.push_back((int32_t) (past - 1)); sel.push_back((int32_t) past);
                        std::sort(sel.begin(), sel.end()); sel.erase(std::unique(sel.begin(), sel.end()), sel.end());
                        if ((int64_t) sel.size() > cap) sel.resize((size_t) cap);
                    }
                    sel.erase(std::remove_if(sel.begin(), sel.end(), [&](int32_t cell) {
                        const int64_t pg = cell / s.page_size;
                        return pg == tail_pg[0] || pg == tail_pg[1] || pg == tail_pg[2];
                    }), sel.end());
                    h_steps[(size_t) (r * k::kStepCount + k::kStepWidth)] = (int32_t) sel.size();
                    for (size_t j = 0; j < sel.size(); ++j) {
                        h_ids[(size_t) (r * cap) + j] = sel[j];
                        if (sel[j] >= 0 && sel[j] < past) want_page[(size_t) (sel[j] / s.page_size)] = 1;
                    }
                }
                ck(cudaMemcpy(ids_d, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice), "ids");
                ck(cudaMemcpy(steps_d, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice), "steps");
                ck(cudaDeviceSynchronize(), "setup");
                const k::QsaAttnPools res_pools = res.attn(res_pt_d);
                if (!k::kv_stage_selected(stage.attn(ident), host.p, fmt, s, past, kRows, cap, ids_d, steps_d, mask_d,
                                          compute_s, with_res ? &res_pools : nullptr)) ++bad;
                ck(cudaStreamSynchronize(compute_s), "stage_selected sync");
                for (size_t a = 0; a < sp.size(); ++a) {
                    const size_t pb = sp[a].page_bytes, cb = pb / (size_t) (s.n_head_kv * s.page_size);
                    const auto got = read_dev(sp[a].ptr, (size_t) kPages * pb);
                    for (int64_t p = 0; p < kPages; ++p) {
                        const bool sel_p = p < hist_pages && want_page[(size_t) p] != 0;
                        const bool is_part = (rem > 0 && p == hist_pages - 1), use_c = canary && res_pt[(size_t) p] >= 0;
                        for (int64_t h_i = 0; h_i < s.n_head_kv; ++h_i)
                            for (int64_t c_i = 0; c_i < s.page_size; ++c_i) {
                                const size_t off = (size_t) p * pb + (size_t) (h_i * s.page_size + c_i) * cb;
                                const bool keep_new = is_part && c_i >= rem;
                                for (size_t j = 0; j < cb; ++j)
                                    if (got[off + j] != (keep_new ? (uint8_t) 0xC3 : !sel_p ? (uint8_t) 0x5A
                                                         : (uint8_t) (src_bytes[a][off + j] ^ (use_c ? 0x3Cu : 0u)))) {
                                        std::fprintf(stderr, "  stage_selected %s rem=%d mode=%d plane=%zu p=%lld mismatch\n",
                                                     fnames[fi], rem, mode, a, (long long) p);
                                        ++bad; p = kPages; h_i = s.n_head_kv; c_i = s.page_size; break;
                                    }
                            }
                    }
                }
            }
        }
        // 2b. Single-row selection (rows == 1) with exclusive tail columns 2048..2050.
        {
            const int64_t past = 4096, hist_pages = past / s.page_size;
            for (size_t a = 0; a < sp.size(); ++a) ck(cudaMemset(sp[a].ptr, 0x5A, (size_t) kPages * sp[a].page_bytes), "1r");
            std::vector<int32_t> h_ids((size_t) cap, -1), h_steps((size_t) k::kStepCount, 0);
            std::vector<uint8_t> wp((size_t) hist_pages, 0);
            h_steps[k::kStepWidth] = (int32_t) cap;
            for (int64_t c = 0; c < cap; ++c) { h_ids[(size_t) c] = (int32_t) (c < 2048 ? c % 128 : 4000 + (c - 2048) * 8); wp[(size_t) (h_ids[(size_t) c] / s.page_size)] = 1; }
            ck(cudaMemcpy(ids_d, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice), "1r");
            ck(cudaMemcpy(steps_d, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice), "1r");
            ck(cudaDeviceSynchronize(), "1r setup");
            if (!k::kv_stage_selected(stage.attn(ident), host.p, fmt, s, past, 1, cap, ids_d, steps_d, mask_d, compute_s, nullptr)) ++bad;
            ck(cudaStreamSynchronize(compute_s), "1r sync");
            for (size_t a = 0; a < sp.size(); ++a) {
                const size_t pb = sp[a].page_bytes; const auto got = read_dev(sp[a].ptr, (size_t) kPages * pb);
                for (int64_t p = 0; p < kPages; ++p)
                    for (size_t j = 0; j < pb; ++j)
                        if (got[(size_t) p * pb + j] != (p < hist_pages && wp[(size_t) p] ? src_bytes[a][(size_t) p * pb + j] : (uint8_t) 0x5A)) { ++bad; p = kPages; break; }
            }
        }
        // 3. Two-stream full -> sparse -> full transitions + real kv_stream_resolve + distinct appends + resident updates.
        {
            constexpr int64_t kSeqPages = 1536, kSlots = k::kKvStreamMinSlots, kPast = 4096, kAppT = 256;
            const int64_t b0 = kPast / s.page_size, b1 = (kPast + kAppT) / s.page_size, b2 = (kPast + 2 * kAppT) / s.page_size;
            Pools href, hnew, sref, snew, rref, rnew;
            href.alloc(kSeqPages, s, fmt, true); hnew.alloc(kSeqPages, s, fmt, true);
            sref.alloc(kSeqPages, s, fmt, false); snew.alloc(kSeqPages, s, fmt, false);
            rref.alloc(kSlots, s, fmt, false); rnew.alloc(kSlots, s, fmt, false);
            const auto hrp = planes_of(href, fmt), hnp = planes_of(hnew, fmt), srp = planes_of(sref, fmt),
                       snp = planes_of(snew, fmt), rrp = planes_of(rref, fmt), rnp = planes_of(rnew, fmt);
            for (size_t a = 0; a < hrp.size(); ++a) {
                std::vector<uint8_t> init_b((size_t) kSeqPages * hrp[a].page_bytes); fill_rng(init_b, rng);
                std::memcpy(const_cast<uint8_t*>(host_of(hrp[a].ptr)), init_b.data(), init_b.size());
                std::memcpy(const_cast<uint8_t*>(host_of(hnp[a].ptr)), init_b.data(), init_b.size());
            }
            k::KvStreamMap smap{dalloc<int32_t>(kSeqPages), dalloc<int32_t>(kSlots), dalloc<int32_t>(kSlots), dalloc<int32_t>(kSlots),
                                dalloc<int32_t>(k::kKvCtlInts), dalloc<int32_t>(kSlots), dalloc<int32_t>(kSlots), kSeqPages, kSlots};
            ck(cudaDeviceSynchronize(), "smap setup");
            k::kv_stream_reset(smap, compute_s);
            auto upload_sel = [&](int64_t n_kv, int64_t w, int64_t past_lim, std::vector<uint8_t>* want_out, bool pin_app) {
                std::vector<int32_t> qi((size_t) (4 * cap), -1), qs((size_t) (4 * k::kStepCount), 0);
                for (int q = 0; q < 4; ++q) {
                    auto sel = selection(n_kv, w, rng);
                    if (pin_app && q == 0) {
                        for (int64_t p = b0; p < b2 && (int64_t) sel.size() < cap; p += 2) sel.push_back((int32_t) (p * s.page_size));
                        std::sort(sel.begin(), sel.end()); sel.erase(std::unique(sel.begin(), sel.end()), sel.end());
                    }
                    qs[(size_t) (q * k::kStepCount + k::kStepWidth)] = (int32_t) sel.size();
                    for (size_t j = 0; j < sel.size(); ++j) {
                        qi[(size_t) (q * cap) + j] = sel[j];
                        if (want_out && sel[j] >= 0 && sel[j] < past_lim) (*want_out)[(size_t) (sel[j] / s.page_size)] = 1;
                    }
                }
                ck(cudaMemcpyAsync(ids_d, qi.data(), qi.size() * 4, cudaMemcpyHostToDevice, compute_s), "qi");
                ck(cudaMemcpyAsync(steps_d, qs.data(), qs.size() * 4, cudaMemcpyHostToDevice, compute_s), "qs");
            };
            // Resolve across [0, b2) so appended pages in [b0, b2) are resident in smap before appending.
            for (int call = 0; call < 2; ++call) { upload_sel(kPast + 2 * kAppT, 1024, kPast, nullptr, true); k::kv_stream_resolve(smap, rnew.attn(smap.page_table), hnew.p, fmt, ids_d, steps_d, 4, cap, s, compute_s); }
            ck(cudaStreamSynchronize(compute_s), "resolve");
            std::vector<int32_t> h_smap_pt((size_t) kSeqPages);
            ck(cudaMemcpy(h_smap_pt.data(), smap.page_table, (size_t) kSeqPages * 4, cudaMemcpyDeviceToHost), "smap pt");
            for (size_t a = 0; a < rrp.size(); ++a) ck(cudaMemcpy(rrp[a].ptr, rnp[a].ptr, (size_t) kSlots * rrp[a].page_bytes, cudaMemcpyDeviceToDevice), "clone");

            const size_t kv_n = (size_t) kAppT * (size_t) s.n_head_kv * (size_t) s.head_dim;
            std::vector<float> h_kf(2 * kv_n), h_vf(2 * kv_n); std::vector<uint16_t> h_kb(2 * kv_n), h_vb(2 * kv_n);
            std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
            for (size_t i = 0; i < 2 * kv_n; ++i) {
                h_kf[i] = dist(rng); h_vf[i] = dist(rng);
                uint32_t bk = 0, bv = 0; std::memcpy(&bk, &h_kf[i], 4); std::memcpy(&bv, &h_vf[i], 4);
                h_kb[i] = (uint16_t) (bk >> 16); h_vb[i] = (uint16_t) (bv >> 16);
            }
            float *d_kf = dalloc<float>(2 * kv_n), *d_vf = dalloc<float>(2 * kv_n);
            uint16_t *d_kb = dalloc<uint16_t>(2 * kv_n), *d_vb = dalloc<uint16_t>(2 * kv_n);
            ck(cudaMemcpy(d_kf, h_kf.data(), 2 * kv_n * 4, cudaMemcpyHostToDevice), "kf"); ck(cudaMemcpy(d_vf, h_vf.data(), 2 * kv_n * 4, cudaMemcpyHostToDevice), "vf");
            ck(cudaMemcpy(d_kb, h_kb.data(), 2 * kv_n * 2, cudaMemcpyHostToDevice), "kb"); ck(cudaMemcpy(d_vb, h_vb.data(), 2 * kv_n * 2, cudaMemcpyHostToDevice), "vb");
            ck(cudaDeviceSynchronize(), "app setup");
            auto do_append = [&](const Pools& rp_t, const Pools& st_t, const Pools* hw_t, int64_t pos, size_t slice, bool bf16, cudaStream_t st) {
                const k::KvHostPools* hp_w = hw_t ? &hw_t->p : nullptr;
                const size_t off = slice * kv_n;
                if (fmt == k::kKvQ4) {
                    if (bf16) k::kv_append_fp4_bf16(rp_t.p.k_q4, rp_t.p.v_q4, smap.page_table, pos, kAppT, d_kb + off, d_vb + off, s, st, hp_w, &st_t.p);
                    else k::kv_append_q4(rp_t.p.k_q4, rp_t.p.v_q4, smap.page_table, pos, kAppT, d_kf + off, d_vf + off, s, st, hp_w, &st_t.p, true);
                } else if (fmt == k::kKvK8V5) {
                    k::kv_append_k8v5(rp_t.p.k_q80, rp_t.p.v_q51, smap.page_table, pos, kAppT, d_kf + off, d_vf + off, s, st,
                                      hp_w ? hp_w->k_q80 : nullptr, hp_w ? hp_w->v_q51 : nullptr, st_t.p.k_q80, st_t.p.v_q51);
                } else {
                    const auto st_p = planes_of(st_t, fmt), rp_p = planes_of(rp_t, fmt);
                    const int64_t pb0 = pos / s.page_size, pb1 = (pos + kAppT) / s.page_size;
                    for (size_t a = 0; a < st_p.size(); ++a) {
                        const size_t pb = st_p[a].page_bytes, src_pg = 37u + slice * 100u;
                        ck(cudaMemcpyAsync((uint8_t*) st_p[a].ptr + (size_t) pb0 * pb, host_of(hrp[a].ptr) + src_pg * pb,
                                           (size_t) (pb1 - pb0) * pb, cudaMemcpyHostToDevice, st), "synth");
                        for (int64_t p = pb0; p < pb1; ++p)
                            if (h_smap_pt[(size_t) p] >= 0)
                                ck(cudaMemcpyAsync((uint8_t*) rp_p[a].ptr + (size_t) h_smap_pt[(size_t) p] * pb,
                                                   (const uint8_t*) st_p[a].ptr + (size_t) p * pb, pb, cudaMemcpyDeviceToDevice, st), "synth r");
                        if (hw_t) ck(cudaMemcpyAsync(const_cast<uint8_t*>(host_of(planes_of(*hw_t, fmt)[a].ptr)) + (size_t) pb0 * pb,
                                                     (const uint8_t*) st_p[a].ptr + (size_t) pb0 * pb,
                                                     (size_t) (pb1 - pb0) * pb, cudaMemcpyDeviceToHost, st), "synth h");
                    }
                }
            };
            auto async_save = [&](int64_t sb0, int64_t sb1) {
                ck(cudaEventRecord(ev_app, compute_s), "ev"); ck(cudaStreamWaitEvent(history_s, ev_app, 0), "wait");
                if (!k::kv_save_to_host(snew.attn(ident), hnew.p, fmt, sb0, sb1, s, history_s)) ++bad;
                ck(cudaEventRecord(ev_hist_done, history_s), "ev");
            };
            auto async_stage = [&](int64_t nb) {
                ck(cudaEventRecord(ev_avail, compute_s), "ev"); ck(cudaStreamWaitEvent(history_s, ev_avail, 0), "wait");
                if (!k::kv_stage_from_host(snew.attn(ident), hnew.p, fmt, nb, s, history_s)) ++bad;
                ck(cudaEventRecord(ev_hist_done, history_s), "ev"); ck(cudaStreamWaitEvent(compute_s, ev_hist_done, 0), "wait");
            };

            if (!k::kv_stage_from_host(sref.attn(ident), href.p, fmt, b0, s, compute_s)) ++bad;
            do_append(rref, sref, &href, kPast, 0, true, compute_s);
            do_append(rref, sref, &href, kPast + kAppT, 1, true, compute_s);
            ck(cudaStreamSynchronize(compute_s), "ref sync");

            // Step A: overlapped full H2D [0, b0) -> stage-only append slice 0 at [b0, b1) -> async bulk D2H [b0, b1)
            async_stage(b0); do_append(rnew, snew, nullptr, kPast, 0, true, compute_s); async_save(b0, b1);
            // Step B: sparse transition at past=kPast+kAppT (waits on shared ev_hist_done, appends slice 1 at [b1, b2), D2H, sparse stage < b1)
            ck(cudaStreamWaitEvent(compute_s, ev_hist_done, 0), "wait");
            for (size_t a = 0; a < snp.size(); ++a) ck(cudaMemsetAsync(snp[a].ptr, 0x33, (size_t) b1 * snp[a].page_bytes, compute_s), "clr");
            do_append(rnew, snew, nullptr, kPast + kAppT, 1, true, compute_s); async_save(b1, b2);
            std::vector<uint8_t> sp_want((size_t) b1, 0);
            upload_sel(kPast + 2 * kAppT, 512, kPast + kAppT, &sp_want, true);
            const k::QsaAttnPools rnew_p = rnew.attn(smap.page_table);
            if (!k::kv_stage_selected(snew.attn(ident), hnew.p, fmt, s, kPast + kAppT, 4, cap, ids_d, steps_d, mask_d, compute_s, &rnew_p)) ++bad;
            ck(cudaStreamSynchronize(compute_s), "sync sparse");
            for (size_t a = 0; a < snp.size(); ++a) {
                const size_t pb = snp[a].page_bytes;
                const auto g_ref = read_dev(srp[a].ptr, (size_t) b2 * pb), g_new = read_dev(snp[a].ptr, (size_t) b2 * pb);
                for (size_t p = 0; p < (size_t) b2; ++p)
                    if ((p >= (size_t) b1 || sp_want[p]) && std::memcmp(g_ref.data() + p * pb, g_new.data() + p * pb, pb) != 0) {
                        std::fprintf(stderr, "  two_stream sparse %s plane %zu page %zu mismatch\n", fnames[fi], a, p);
                        ++bad; break;
                    }
            }
            // Step C: full overlapped H2D [0, b2) on history_s (FIFO after Step B D2H), verifying host, stage, resident.
            async_stage(b2);
            ck(cudaStreamSynchronize(compute_s), "sync c"); ck(cudaStreamSynchronize(history_s), "sync h");
            for (size_t a = 0; a < hrp.size(); ++a) {
                const size_t pb = hrp[a].page_bytes;
                if (std::memcmp(host_of(hrp[a].ptr), host_of(hnp[a].ptr), (size_t) b2 * pb) != 0 ||
                    read_dev(srp[a].ptr, (size_t) b2 * pb) != read_dev(snp[a].ptr, (size_t) b2 * pb) ||
                    read_dev(rrp[a].ptr, (size_t) kSlots * pb) != read_dev(rnp[a].ptr, (size_t) kSlots * pb)) {
                    std::fprintf(stderr, "  two_stream final %s plane %zu mismatch\n", fnames[fi], a);
                    ++bad;
                }
            }
            if (fmt == k::kKvQ4) {   // also verify FP32 kv_append_q4 bulk D2H + resident parity with distinct slice 0 at [b1, b2)
                do_append(rref, sref, &href, kPast + kAppT, 0, false, compute_s);
                do_append(rnew, snew, nullptr, kPast + kAppT, 0, false, compute_s); async_save(b1, b2);
                ck(cudaStreamSynchronize(compute_s), "sync"); ck(cudaStreamSynchronize(history_s), "sync");
                for (size_t a = 0; a < hrp.size(); ++a)
                    if (std::memcmp(host_of(hrp[a].ptr), host_of(hnp[a].ptr), (size_t) b2 * hrp[a].page_bytes) != 0 ||
                        read_dev(rrp[a].ptr, (size_t) kSlots * hrp[a].page_bytes) != read_dev(rnp[a].ptr, (size_t) kSlots * hrp[a].page_bytes)) ++bad;
            }
            for (void* p : {(void*) d_kf, (void*) d_vf, (void*) d_kb, (void*) d_vb, (void*) smap.page_table, (void*) smap.slot_block,
                            (void*) smap.slot_stamp, (void*) smap.slot_ref, (void*) smap.ctl, (void*) smap.miss_block, (void*) smap.miss_slot}) cudaFree(p);
            href.release(true); hnew.release(true); sref.release(false); snew.release(false); rref.release(false); rnew.release(false);
        }
        cudaFree(ident); cudaFree(ids_d); cudaFree(steps_d); cudaFree(mask_d); cudaFree(res_pt_d);
        stage.release(false); host.release(true); res.release(false);
        std::printf("  prefill_staging %s h=%lld: save_to_host + stage_selected (PRNG, rem 0..3, cap=%lld, D2D canary, two-stream) %s\n",
                    fnames[fi], (long long) kv_heads, (long long) cap, bad == bad0 ? "ok" : "FAIL");
    }
    }
    s = base_s;

    for (cudaEvent_t ev : {ev_avail, ev_app, ev_hist_done}) ck(cudaEventDestroy(ev), "destroy ev");
    ck(cudaStreamDestroy(compute_s), "destroy cs"); ck(cudaStreamDestroy(history_s), "destroy hs");
    if (bench && bad == 0) {
        cudaEvent_t e0, e1; ck(cudaEventCreate(&e0), "e0"); ck(cudaEventCreate(&e1), "e1");
        auto time_ms = [&](auto&& fn_call) {
            fn_call(); ck(cudaDeviceSynchronize(), "warm"); ck(cudaEventRecord(e0, nullptr), "e0");
            for (int it = 0; it < 10; ++it) fn_call();
            ck(cudaEventRecord(e1, nullptr), "e1"); ck(cudaEventSynchronize(e1), "sync");
            float ms = 0; ck(cudaEventElapsedTime(&ms, e0, e1), "el"); return ms / 10.0f;
        };
        const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
        for (const int fmt : {k::kKvInt8, k::kKvQ4}) {
            const char* fn = fmt == k::kKvQ4 ? "nvfp4" : "int8";
            const double bb = (double) k::kv_block_bytes(s, fmt);
            for (const int64_t past : {int64_t{131072}, int64_t{450000}}) {
                const int64_t pages = (past + s.page_size - 1) / s.page_size, n_slots = 6144;
                Pools stage, host, res; stage.alloc(pages, s, fmt, false); host.alloc(pages, s, fmt, true); res.alloc(n_slots, s, fmt, false);
                int32_t *ident = dalloc<int32_t>(pages), *res_pt_d = dalloc<int32_t>(pages);
                uint32_t* mask_d = dalloc<uint32_t>((size_t) ((pages + 31) / 32));
                std::vector<int32_t> res_pt((size_t) pages, -1);
                for (int64_t p = 0; p < n_slots && p < pages; ++p) res_pt[(size_t) (pages - 1 - p)] = (int32_t) p;
                ck(cudaMemcpy(res_pt_d, res_pt.data(), (size_t) pages * 4, cudaMemcpyHostToDevice), "pt");
                const k::QsaAttnPools res_pools = res.attn(res_pt_d);
                const float ms_full = time_ms([&] { if (!k::kv_stage_from_host(stage.attn(ident), host.p, fmt, pages, s, nullptr)) ++bad; });
                const float ms_save = time_ms([&] { if (!k::kv_save_to_host(stage.attn(ident), host.p, fmt, 0, 2048, s, nullptr)) ++bad; });
                const double full_mb = (double) pages * bb / 1e6, save_mb = 2048.0 * bb / 1e6;
                std::printf("bench prefill %s past=%lld: full_stage %.3f ms (%.1f MB, %.1f GB/s) | save_8k %.3f ms (%.2f MB, %.1f GB/s)\n",
                            fn, (long long) past, ms_full, full_mb, full_mb / ms_full, ms_save, save_mb, save_mb / ms_save);
                for (const int64_t rows : {int64_t{512}, int64_t{2048}}) {
                    std::mt19937 rng(42u + (unsigned) rows);
                    std::vector<int32_t> h_ids((size_t) (rows * cap), -1), h_steps((size_t) (rows * k::kStepCount), 0);
                    std::uniform_int_distribution<int64_t> recent(std::max<int64_t>(0, pages - n_slots), pages - 1), far(0, pages - 1);
                    std::vector<int64_t> pool_far(std::min<int64_t>(pages, rows * 4 + 512));
                    for (auto& x : pool_far) x = far(rng);
                    std::uniform_int_distribution<size_t> pick_far(0, pool_far.size() - 1);
                    std::vector<uint8_t> uniq((size_t) pages, 0);
                    for (int64_t r = 0; r < rows; ++r) {
                        h_steps[(size_t) (r * k::kStepCount + k::kStepWidth)] = 2048;
                        for (int64_t j = 0; j < 512; ++j) {
                            const int64_t p = (j & 1) ? recent(rng) : pool_far[pick_far(rng)];
                            uniq[(size_t) p] = 1;
                            for (int c = 0; c < 4; ++c) h_ids[(size_t) (r * cap) + j * 4 + c] = (int32_t) (p * 4 + c);
                        }
                    }
                    int64_t n_uniq = 0, n_res = 0;
                    for (int64_t p = 0; p < pages; ++p) if (uniq[(size_t) p]) { ++n_uniq; if (res_pt[(size_t) p] >= 0) ++n_res; }
                    int32_t *ids_d = dalloc<int32_t>((size_t) (rows * cap)), *steps_d = dalloc<int32_t>((size_t) (rows * k::kStepCount));
                    ck(cudaMemcpy(ids_d, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice), "ids");
                    ck(cudaMemcpy(steps_d, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice), "steps");
                    const float ms_pcie = time_ms([&] { if (!k::kv_stage_selected(stage.attn(ident), host.p, fmt, s, past, rows, cap, ids_d, steps_d, mask_d, nullptr, nullptr)) ++bad; });
                    const float ms_d2d = time_ms([&] { if (!k::kv_stage_selected(stage.attn(ident), host.p, fmt, s, past, rows, cap, ids_d, steps_d, mask_d, nullptr, &res_pools)) ++bad; });
                    const double all_mb = (double) n_uniq * bb / 1e6, pcie_mb = (double) (n_uniq - n_res) * bb / 1e6;
                    std::printf("  sparse T=%lld (%lld/%lld pages = %.1f%%, %lld resident): pcie_only %.3f ms (%.2f MB, %.1f GB/s, %.2fx) | d2d_bypass %.3f ms (%.2f MB PCIe, %.1f GB/s eff, %.2fx)\n",
                                (long long) rows, (long long) n_uniq, (long long) pages, 100.0 * (double) n_uniq / (double) pages, (long long) n_res,
                                ms_pcie, all_mb, all_mb / ms_pcie, ms_full / ms_pcie, ms_d2d, pcie_mb, all_mb / ms_d2d, ms_full / ms_d2d);
                    cudaFree(ids_d); cudaFree(steps_d);
                }
                cudaFree(ident); cudaFree(res_pt_d); cudaFree(mask_d);
                stage.release(false); host.release(true); res.release(false);
            }
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }
    return bad == 0;
}
}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    const bool prefill_only = argc > 1 && std::strcmp(argv[1], "--prefill-only") == 0;
    std::printf("kv_stream_parity: streamed vs resident KV, bitwise\n");
    if (prefill_only) {
        if (!run_prefill_staging(false)) ++g_fail;
    } else if (!run(k::kKvInt8) || !run(k::kKvF16) || !run(k::kKvQ4) ||
               !run_segments(bench, k::kKvInt8) || !run_segments(false, k::kKvQ4) || !run_prefill_staging(bench)) {
        ++g_fail;
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
