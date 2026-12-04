// tests/kernels/kv_select_parity.cpp - sparse reads of a streamed K/V cache (basalt/kernels/kv_select.hpp), at the attention
// geometries of Qwen3.8-27B (24 query heads, 4 KV heads) and Qwen3.6-35B-A3B (16, 2), 256 wide, fp16 and int8 caches, far
// cells in page-locked host memory:
//
//   - kv_index_update: every block's box is the CPU's min and max of its cells' K, rounded down and up to fp16 (bitwise),
//     and boxes built window by window (host positions, and device positions after the window's gather, from a window
//     that starts on the card on) are bitwise the boxes of one pass;
//   - kv_select_gather: the scores against a CPU double-precision sum (max abs and relative error); from an empty block
//     cache, the required blocks (each row's own best with the successor co-fetch, merged with the first row's first,
//     capped, then the local blocks), their slots, the window's first cell in the view and the copied bytes against a CPU
//     selection run on the same scores;
//   - the attention over the cache's rows: with every block kept it is bitwise gqa_decode_attn over the whole cache; with
//     a budget it matches a CPU double-precision attention over exactly the cached cells.  (What the cells left out cost
//     depends on the model's keys, not random ones: it is measured on the model, not here.)
//   - the block cache over a run of windows whose queries drift, without and with prefetching: after every window its
//     slots are a CPU model's (the required blocks found or fetched, the unused slots first, then those whose block
//     scores lowest in the window; then the best scored blocks no row picked while they score above the block they
//     replace), every slot's rows are its block's bytes, the attention matches the CPU's over the cached cells, and a
//     window that starts below its predecessor starts from an empty cache.
//
// `--bench`: 262,144 cells, 16,384 on the card, the rest in host memory: a decode row and an 8-row window, the selection
// with an empty cache (every required block fetched) and with a full one (none), the box update, the attention over the
// cache's rows, against the attention over every cell.  Exit 77 without a GPU.
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/kv_select.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

namespace K = basalt::kernels;
constexpr int HD = 256, kRows = 16;   // kRows: the window rows the score scratch holds (the dense stack's window)

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
void* dev_bytes(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n), "cudaMalloc");
    ck(cudaMemset(p, 0, n), "cudaMemset");
    return p;
}
void* host_bytes(size_t n) {   // page-locked, device-mapped: the same address on the card
    void* p = nullptr;
    ck(cudaHostAlloc(&p, n, cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc");
    return p;
}
template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDefault), "copy");
    return h;
}

int fails = 0;
void report(const char* what, bool ok) {
    std::printf("%s: %s\n", what, ok ? "ok" : "DIFFERENT");
    if (!ok) ++fails;
}

uint16_t f16_down(uint16_t h) { return h == 0 ? 0x8001 : h == 0x8000 ? 0x8001 : (h & 0x8000) ? h + 1 : h - 1; }
uint16_t f16_up(uint16_t h) { return h == 0x8000 ? 0x0001 : h == 0 ? 0x0001 : (h & 0x8000) ? h - 1 : h + 1; }
uint16_t round_down(float x) {
    uint16_t h = K::f16_from_f32(x);
    return K::f32_from_f16(h) > x ? f16_down(h) : h;
}
uint16_t round_up(float x) {
    uint16_t h = K::f16_from_f32(x);
    return K::f32_from_f16(h) < x ? f16_up(h) : h;
}

// One layer's cache: `at` cells on the card, the rest in host memory, plus the one-buffer copy the whole-cache attention
// reads.  fp16 K/V or int8 codes with fp16 scales per 64 values.
struct Cache {
    int n_kv = 0, row = 0;
    bool int8 = false;
    int64_t cells = 0, at = 0;
    uint16_t *nk = nullptr, *nv = nullptr;   // the cells on the card
    K::KvInt8 n8;
    K::KvFar far;
    std::vector<uint8_t> hk, hv, hks, hvs;   // every cell, host copies
    Cache(const Cache&) = delete;
    Cache& operator=(const Cache&) = delete;
    size_t bytes(int64_t n, bool scales) const { return (size_t) n * row * (int8 ? 1 : 2) / (scales ? 32 : 1); }
    Cache(int kv, bool i8, int64_t n, int64_t split, std::mt19937& rng) : n_kv(kv), row(kv * HD), int8(i8), cells(n), at(split) {
        far.at = split;
        std::normal_distribution<float> nd(0.f, 1.f);
        std::uniform_int_distribution<int> code(-127, 127);
        const auto gen = [&](std::vector<uint8_t>& h, size_t n_elem, int kind) {
            h.resize(n_elem * (kind == 1 || kind == 3 ? 1 : 2));
            for (size_t i = 0; i < n_elem; ++i) {
                if (kind == 1) h[i] = (uint8_t) (int8_t) code(rng);
                else if (kind == 3) {   // K codes with the fp16 values' per-channel offset (scales ~0.02: codes ~ value / 0.02)
                    const float x = nd(rng) + 0.5f * (float) ((i % HD) % 7) - 1.5f;
                    h[i] = (uint8_t) (int8_t) std::max(-127.0f, std::min(127.0f, std::nearbyint(x * 40.0f)));
                }
                else {
                    // fp16 values; K gets a per-channel offset so the boxes are not all alike
                    const float x = kind == 0 ? nd(rng) + 0.5f * (float) ((i % HD) % 7) - 1.5f : 0.004f + 0.02f * std::fabs(nd(rng));
                    const uint16_t b = K::f16_from_f32(x);
                    std::memcpy(h.data() + 2 * i, &b, 2);
                }
            }
        };
        const size_t nv_all = (size_t) n * row;
        if (!int8) {
            gen(hk, nv_all, 0);
            gen(hv, nv_all, 0);
        } else {
            gen(hk, nv_all, 3);
            gen(hv, nv_all, 1);
            gen(hks, nv_all / 64, 2);
            gen(hvs, nv_all / 64, 2);
        }
        const auto split_copy = [&](const std::vector<uint8_t>& h, bool scales, void*& near_p, void*& far_p) {
            const size_t a = bytes(at, scales), all = bytes(cells, scales);
            near_p = dev_bytes(a);
            far_p = host_bytes(all - a);
            ck(cudaMemcpy(near_p, h.data(), a, cudaMemcpyDefault), "copy");
            std::memcpy(far_p, h.data() + a, all - a);
        };
        void *a, *b;
        if (!int8) {
            split_copy(hk, false, a, b);
            nk = (uint16_t*) a;
            far.k = (uint16_t*) b;
            split_copy(hv, false, a, b);
            nv = (uint16_t*) a;
            far.v = (uint16_t*) b;
        } else {
            split_copy(hk, false, a, b);
            n8.k = (int8_t*) a;
            far.q8.k = (int8_t*) b;
            split_copy(hv, false, a, b);
            n8.v = (int8_t*) a;
            far.q8.v = (int8_t*) b;
            split_copy(hks, true, a, b);
            n8.ks = (uint16_t*) a;
            far.q8.ks = (uint16_t*) b;
            split_copy(hvs, true, a, b);
            n8.vs = (uint16_t*) a;
            far.q8.vs = (uint16_t*) b;
        }
    }
    ~Cache() {
        for (void* p : {(void*) nk, (void*) nv, (void*) n8.k, (void*) n8.v, (void*) n8.ks, (void*) n8.vs})
            if (p) cudaFree(p);
        for (void* p : {(void*) far.k, (void*) far.v, (void*) far.q8.k, (void*) far.q8.v, (void*) far.q8.ks, (void*) far.q8.vs})
            if (p) cudaFreeHost(p);
    }
    // value d of KV head h of cell c, as the kernels read it (int8: code x scale in fp32)
    float kval(int64_t c, int h, int d) const { return val(hk, hks, c, h, d); }
    float vval(int64_t c, int h, int d) const { return val(hv, hvs, c, h, d); }
    float val(const std::vector<uint8_t>& x, const std::vector<uint8_t>& sc, int64_t c, int h, int d) const {
        const size_t i = ((size_t) c * n_kv + h) * HD + d;
        if (!int8) {
            uint16_t b;
            std::memcpy(&b, x.data() + 2 * i, 2);
            return K::f32_from_f16(b);
        }
        uint16_t s;
        std::memcpy(&s, sc.data() + 2 * (i / 64), 2);
        return (float) (int8_t) x[i] * K::f32_from_f16(s);
    }
};

// The selection's buffers for a cache (the dense stack's session layout), the block cache empty.
struct Sel {
    K::KvSelect s;
    const Cache& c;
    Sel(const Sel&) = delete;
    Sel& operator=(const Sel&) = delete;
    Sel(const Cache& cache, int blocks, int prefetch = 0) : c(cache) {
        s.blocks = blocks;
        s.prefetch = prefetch;
        s.max_rows = kRows;
        s.max_blocks = K::kv_select_max_blocks(c.cells, c.at, s.block);
        s.list_cap = K::kv_select_list_cap(c.n_kv, blocks);
        s.slots = K::kv_select_slots(c.n_kv, blocks, s.block, s.local);
        s.compact_rows = K::kv_select_compact_rows(c.n_kv, blocks, s.block, s.local, kRows);
        const size_t box = (size_t) s.max_blocks * c.n_kv * HD;
        s.kmin = (uint16_t*) dev_bytes(box * 2);
        s.kmax = (uint16_t*) dev_bytes(box * 2);
        s.slot_of = (int32_t*) dev_bytes((size_t) s.max_blocks * 4);
        s.slot_block = (int32_t*) dev_bytes((size_t) s.slots * 4);
        s.slot_stamp = (uint32_t*) dev_bytes((size_t) s.slots * 4);
        s.state = (int32_t*) dev_bytes(32);
        s.score = (float*) dev_bytes((size_t) s.max_blocks * c.n_kv * kRows * 4);
        s.flag = (uint32_t*) dev_bytes((size_t) s.max_blocks * 4);
        s.list = (int32_t*) dev_bytes((size_t) s.slots * 4);
        s.work = (int32_t*) dev_bytes((size_t) s.slots * 20);
        s.agg = (uint32_t*) dev_bytes((size_t) s.max_blocks * 4);
        s.pos_eff = (int32_t*) dev_bytes(16);
        s.compact.at = c.at;
        const size_t rv = (size_t) s.compact_rows * c.row;
        if (c.int8) {
            s.compact.q8.k = (int8_t*) dev_bytes(rv);
            s.compact.q8.v = (int8_t*) dev_bytes(rv);
            s.compact.q8.ks = (uint16_t*) dev_bytes(rv / 32);
            s.compact.q8.vs = (uint16_t*) dev_bytes(rv / 32);
        } else {
            s.compact.k = (uint16_t*) dev_bytes(rv * 2);
            s.compact.v = (uint16_t*) dev_bytes(rv * 2);
        }
        K::kv_select_reset(s, nullptr);
    }
    ~Sel() {
        for (void* p : {(void*) s.kmin, (void*) s.kmax, (void*) s.slot_of, (void*) s.slot_block, (void*) s.slot_stamp, (void*) s.state,
                        (void*) s.score, (void*) s.flag, (void*) s.list, (void*) s.work, (void*) s.agg, (void*) s.pos_eff,
                        (void*) s.compact.k, (void*) s.compact.v, (void*) s.compact.q8.k, (void*) s.compact.q8.v,
                        (void*) s.compact.q8.ks, (void*) s.compact.q8.vs})
            if (p) cudaFree(p);
    }
};

// Rows [row0, row0 + n) of a view's buffers on the host: their bytes, and their values as the kernels read them.
struct Rows {
    const Cache& c;
    int64_t row0, n;
    std::vector<uint8_t> k, v, ks, vs;
    Rows(const Sel& sel, int64_t first, int64_t count) : c(sel.c), row0(first), n(count) {
        const auto get = [&](std::vector<uint8_t>& x, const void* dev, bool scales) {
            const size_t rb = c.bytes(1, scales);
            x.resize((size_t) n * rb);
            if (n) ck(cudaMemcpy(x.data(), (const uint8_t*) dev + (size_t) row0 * rb, x.size(), cudaMemcpyDefault), "copy");
        };
        const K::KvFar& f = sel.s.compact;
        if (!c.int8) {
            get(k, f.k, false);
            get(v, f.v, false);
        } else {
            get(k, f.q8.k, false);
            get(v, f.q8.v, false);
            get(ks, f.q8.ks, true);
            get(vs, f.q8.vs, true);
        }
    }
    float val(bool value, int64_t r, int h, int d) const {
        const size_t i = ((size_t) (r - row0) * c.n_kv + h) * HD + d;
        const auto& x = value ? v : k;
        uint16_t b;
        if (!c.int8) {
            std::memcpy(&b, x.data() + 2 * i, 2);
            return K::f32_from_f16(b);
        }
        std::memcpy(&b, (value ? vs : ks).data() + 2 * (i / 64), 2);
        return (float) (int8_t) x[i] * K::f32_from_f16(b);
    }
    // row r holds the bytes of the cache's cell `cell`
    bool is_cell(int64_t r, int64_t cell) const {
        const auto same = [&](const std::vector<uint8_t>& x, const std::vector<uint8_t>& host, bool scales) {
            const size_t rb = c.bytes(1, scales);
            return std::memcmp(x.data() + (size_t) (r - row0) * rb, host.data() + (size_t) cell * rb, rb) == 0;
        };
        if (!c.int8) return same(k, c.hk, false) && same(v, c.hv, false);
        return same(k, c.hk, false) && same(v, c.hv, false) && same(ks, c.hks, true) && same(vs, c.hvs, true);
    }
};

int64_t local_start(int64_t p, int64_t at, const K::KvSelect& s) {
    const int64_t l = p - s.local;
    return l <= at ? at : at + (l - at) / s.block * s.block;
}
int64_t tail_start(int64_t p, int64_t at, const K::KvSelect& s) { return p <= at ? at : at + (p - at) / s.block * s.block; }
uint32_t order_key(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// The CPU selection from the scores the card wrote: per row and KV head the `blocks` largest keys (score, or just under
// the predecessor's), each block flagged with the first row that keeps it, then the list row by row up to the cap, then the
// blocks of the local cells.  `ambiguous`: a tie at a row's threshold (the card breaks it by arrival).
struct CpuPick {
    std::vector<int32_t> list;
    bool ambiguous = false;
};
CpuPick cpu_pick(const std::vector<float>& score, int T, int n_kv, int64_t p, const Cache& c, const K::KvSelect& s) {
    CpuPick r;
    const int64_t loc0 = local_start(p, c.at, s), nb = std::min<int64_t>((loc0 - c.at) / s.block, s.max_blocks);
    std::vector<uint32_t> flag((size_t) nb, ~0u);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < n_kv; ++h) {
            const float* sc = score.data() + ((size_t) t * n_kv + h) * s.max_blocks;
            std::vector<uint32_t> key((size_t) nb);
            for (int64_t b = 0; b < nb; ++b)
                key[(size_t) b] = b == 0 ? order_key(sc[0]) : order_key(std::max(sc[b], std::nextafter(sc[b - 1], -INFINITY)));
            if (nb <= s.blocks) {
                for (int64_t b = 0; b < nb; ++b) flag[(size_t) b] = std::min(flag[(size_t) b], (uint32_t) t);
                continue;
            }
            std::vector<uint32_t> sorted = key;
            std::nth_element(sorted.begin(), sorted.begin() + (s.blocks - 1), sorted.end(), std::greater<uint32_t>());
            const uint32_t thr = sorted[(size_t) s.blocks - 1];
            int64_t above = 0, at_thr = 0;
            for (uint32_t k : key) above += k > thr, at_thr += k == thr;
            if (above + at_thr > s.blocks) r.ambiguous = true;
            for (int64_t b = 0; b < nb; ++b)
                if (key[(size_t) b] >= thr) flag[(size_t) b] = std::min(flag[(size_t) b], (uint32_t) t);
        }
    for (int t = 0; t < T && (int) r.list.size() < s.list_cap; ++t)
        for (int64_t b = 0; b < nb && (int) r.list.size() < s.list_cap; ++b)
            if (flag[(size_t) b] == (uint32_t) t) r.list.push_back((int32_t) b);
    for (int64_t b = (loc0 - c.at) / s.block; b < (tail_start(p, c.at, s) - c.at) / s.block; ++b) r.list.push_back((int32_t) b);
    return r;
}

// The CPU model of the block cache: a window's required blocks found or fetched into the unused slots, then into the
// slots whose block scores lowest in the window (ties by slot); then up to `prefetch` blocks no row picked, the best scored
// first (ties by block), into the next slots in that order while they score above the block there.
uint32_t evict_key(uint32_t agg) { return std::min(std::max(agg, 1u), 0xfffffffeu); }
struct CpuCache {
    std::vector<int32_t> block;
    std::vector<uint32_t> stamp;
    int slots = 0, prefetch = 0;
    int64_t last_p = 0, hits = 0, fetched = 0, prefetched = 0;
    uint32_t now = 0;
    // agg: each scored block's best key over the window's rows and KV heads; picked: some row kept the block
    void window(int64_t p, const std::vector<int32_t>& need, const std::vector<uint32_t>& agg, const std::vector<bool>& picked) {
        ++now;
        if (p < last_p) block.clear(), stamp.clear();
        last_p = p;
        const std::vector<int32_t> held = block;
        std::vector<int32_t> fetch;
        for (int32_t b : need) {
            const auto it = std::find(block.begin(), block.end(), b);
            if (it == block.end()) fetch.push_back(b);
            else stamp[(size_t) (it - block.begin())] = now;
        }
        hits += (int64_t) (need.size() - fetch.size());
        fetched += (int64_t) fetch.size();
        std::vector<std::pair<uint32_t, int>> order;   // (eviction key, slot) of the slots this window does not require
        for (int i = 0; i < slots; ++i) {
            if (i >= (int) block.size()) order.push_back({0u, i});
            else if (stamp[(size_t) i] != now) {
                const int32_t b = block[(size_t) i];
                order.push_back({evict_key(b < (int32_t) agg.size() ? agg[(size_t) b] : 0u), i});
            }
        }
        std::sort(order.begin(), order.end());
        std::vector<std::pair<uint32_t, int32_t>> cand;   // (key, block) of the blocks no row picked and the cache lacks
        for (int32_t b = 0; b < (int32_t) agg.size(); ++b)
            if (!picked[(size_t) b] && std::find(held.begin(), held.end(), b) == held.end()) cand.push_back({evict_key(agg[(size_t) b]), b});
        std::sort(cand.begin(), cand.end(), [](const auto& x, const auto& y) { return x.first != y.first ? x.first > y.first : x.second < y.second; });
        const size_t m = fetch.size();
        for (size_t e = 0; (int) e < prefetch && e < cand.size() && m + e < order.size(); ++e) {
            if (cand[e].first <= order[m + e].first) break;
            fetch.push_back(cand[e].second);
            ++prefetched;
        }
        for (size_t r = 0; r < fetch.size(); ++r) {
            const int sl = order[r].second;
            if (sl >= (int) block.size()) {   // the unused slots come first, in order
                block.push_back(fetch[r]);
                stamp.push_back(now);
            } else {
                block[(size_t) sl] = fetch[r];
                stamp[(size_t) sl] = now;
            }
        }
    }
};

// What a window at p with T rows, the cache holding `slot`, must leave in the view: each slot's block, then the written
// block's cells.
bool view_ok(const Sel& sel, const std::vector<int32_t>& slot, int64_t p, int T) {
    const K::KvSelect& s = sel.s;
    const Cache& c = sel.c;
    const int64_t tail0 = tail_start(p, c.at, s), n_tail = p + T - tail0, n_used = (int64_t) slot.size() * s.block;
    const Rows rows(sel, 0, n_used + n_tail);
    for (size_t i = 0; i < slot.size(); ++i)
        for (int j = 0; j < s.block; ++j)
            if (!rows.is_cell((int64_t) i * s.block + j, c.at + (int64_t) slot[i] * s.block + j)) return false;
    for (int64_t j = 0; j < n_tail; ++j)
        if (!rows.is_cell(n_used + j, tail0 + j)) return false;
    return true;
}

// Attention of one query row (heads [n_head][256]) whose last cell is `last`, in double: over the cells on the card, the
// cached blocks' cells and the written block's up to `last`.  Max abs error of `got` ([n_head][256]) and the largest
// |reference|.
void attn_err(const Sel& sel, const std::vector<int32_t>& slot, const float* q, int n_head, int64_t p, int64_t last, const float* got,
              double* err, double* ref_max) {
    const K::KvSelect& s = sel.s;
    const Cache& c = sel.c;
    std::vector<int64_t> cells;
    for (int64_t cc = 0; cc < c.at; ++cc) cells.push_back(cc);
    for (int32_t b : slot)
        for (int i = 0; i < s.block; ++i) cells.push_back(c.at + (int64_t) b * s.block + i);
    for (int64_t cc = tail_start(p, c.at, s); cc <= last; ++cc) cells.push_back(cc);
    const int G = n_head / c.n_kv;
    std::vector<double> w(cells.size());
    for (int hq = 0; hq < n_head; ++hq) {
        const int h = hq / G;
        double mx = -1e300;
        for (size_t i = 0; i < cells.size(); ++i) {
            double d = 0;
            for (int e = 0; e < HD; ++e) d += (double) q[(size_t) hq * HD + e] * c.kval(cells[i], h, e);
            w[i] = d / 16.0;
            mx = std::max(mx, w[i]);
        }
        double total = 0;
        for (double& x : w) total += (x = std::exp(x - mx));
        for (int e = 0; e < HD; ++e) {
            double a = 0;
            for (size_t i = 0; i < cells.size(); ++i) a += w[i] * c.vval(cells[i], h, e);
            const double want = a / total;
            *err = std::max(*err, std::fabs(got[(size_t) hq * HD + e] - want));
            *ref_max = std::max(*ref_max, std::fabs(want));
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("no GPU\n");
        return 77;
    }
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    char what[240];
    const int64_t L = 40000, at = 5003;   // 34,997 far cells, 547 blocks (the last one partial)
    int32_t* d_pos = (int32_t*) dev_bytes(16);
    const auto set_pos = [&](int64_t p) {
        const int32_t pp = (int32_t) p;
        ck(cudaMemcpy(d_pos, &pp, 4, cudaMemcpyHostToDevice), "copy");
    };

    for (const int geo : {0, 1}) {
        const int NH = geo ? 16 : 24, NKV = geo ? 2 : 4;
        const char* gname = geo ? "16x2" : "24x4";
        std::vector<float> q((size_t) kRows * NH * HD);
        for (auto& x : q) x = 1.5f * nd(rng);
        float* d_q = (float*) dev_bytes(q.size() * 4);
        ck(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "copy");
        float *d_o1 = (float*) dev_bytes(q.size() * 4), *d_o2 = (float*) dev_bytes(q.size() * 4);

        for (const bool int8 : {false, true}) {
            const char* kv = int8 ? "int8" : "fp16";
            Cache c(NKV, int8, L, at, rng);
            Sel one(c, 16), win(c, 16);
            const K::KvSelect& s = one.s;

            // ---- boxes: one pass against the CPU, and window by window against the one pass
            K::kv_index_update(c.far, one.s, NKV, at, (int) (L - at), nullptr, (int) one.s.max_blocks + 2, nullptr);
            int64_t p = at - 7;   // the first windows start on the card
            std::uniform_int_distribution<int> wt(1, kRows);
            for (int i = 0; p < L; ++i) {
                const int T = (int) std::min<int64_t>(wt(rng), L - p);
                const bool dev = i % 2 || p < at;
                if (dev) {
                    set_pos(p);
                    K::kv_select_gather(d_q, T, NH, NKV, c.far, win.s, d_pos, nullptr);
                }
                K::kv_index_update(c.far, win.s, NKV, dev ? 0 : p, T, dev ? d_pos : nullptr, T / win.s.block + 2, nullptr);
                p += T;
            }
            ck(cudaDeviceSynchronize(), "index");
            const size_t box = (size_t) s.max_blocks * NKV * HD;
            const auto mn = down(s.kmin, box), mxv = down(s.kmax, box);
            bool ok = true;
            for (int64_t b = 0; b < s.max_blocks && ok; ++b)
                for (int h = 0; h < NKV; ++h)
                    for (int d = 0; d < HD; ++d) {
                        float lo = INFINITY, hi = -INFINITY;
                        for (int64_t cc = at + b * s.block; cc < std::min<int64_t>(at + (b + 1) * s.block, L); ++cc) {
                            lo = std::min(lo, c.kval(cc, h, d));
                            hi = std::max(hi, c.kval(cc, h, d));
                        }
                        const size_t o = ((size_t) b * NKV + h) * HD + d;
                        ok = ok && mn[o] == round_down(lo) && mxv[o] == round_up(hi);
                    }
            std::snprintf(what, sizeof what, "%s %s kv_index_update: boxes = CPU min/max rounded down/up to fp16", gname, kv);
            report(what, ok);
            std::snprintf(what, sizeof what,
                          "%s %s kv_index_update: window by window (1-16 rows, host positions and device ones after the gather) = one pass",
                          gname, kv);
            report(what, down(win.s.kmin, box) == mn && down(win.s.kmax, box) == mxv);

            // ---- selection, view and attention for windows of 1, 3, 8 and 16 rows at the end of the cache, the block cache empty
            const int64_t max_cells = at + s.compact_rows;
            float* d_scr = (float*) dev_bytes(K::gqa_decode_scratch_floats(std::max<int64_t>(L, max_cells), kRows, NH) * 4);
            for (const int T : {1, 3, 8, 16}) {
                const int64_t p0 = L - T;
                set_pos(p0);
                K::kv_select_reset(one.s, nullptr);
                K::kv_select_gather(d_q, T, NH, NKV, c.far, one.s, d_pos, nullptr);
                K::gqa_decode_attn(d_q, c.nk, c.nv, NH, NKV, 0, T, d_scr, max_cells, d_o1, nullptr, s.pos_eff, c.n8, nullptr, nullptr,
                                   s.compact);
                ck(cudaDeviceSynchronize(), "gather");
                const auto score = down(s.score, (size_t) s.max_blocks * NKV * kRows);
                const int64_t loc0 = local_start(p0, at, s), tail0 = tail_start(p0, at, s);
                const int64_t nb = std::min<int64_t>((loc0 - at) / s.block, s.max_blocks);
                // scores against the CPU in double, from the same fp16 boxes
                double max_abs = 0, max_rel = 0;
                bool tail_ok = true;
                const int G = NH / NKV;
                for (int t = 0; t < T; ++t)
                    for (int h = 0; h < NKV; ++h)
                        for (int64_t b = 0; b < s.max_blocks; ++b) {
                            const float got = score[((size_t) t * NKV + h) * s.max_blocks + b];
                            if (b >= nb) {
                                tail_ok = tail_ok && got == -INFINITY;
                                continue;
                            }
                            double best = -1e300;
                            for (int g = 0; g < G; ++g) {
                                double acc = 0;
                                for (int d = 0; d < HD; ++d) {
                                    const size_t o = ((size_t) b * NKV + h) * HD + d;
                                    const float lo = K::f32_from_f16(mn[o]), up = K::f32_from_f16(mxv[o]);
                                    const double qq = q[((size_t) t * NH + h * G + g) * HD + d];
                                    acc += qq * (0.5 * ((double) lo + up)) + std::fabs(qq) * (0.5 * ((double) up - lo) * s.alpha);
                                }
                                best = std::max(best, acc);
                            }
                            max_abs = std::max(max_abs, std::fabs(got - best));
                            max_rel = std::max(max_rel, std::fabs(got - best) / std::max(1e-6, std::fabs(best)));
                        }
                std::snprintf(what, sizeof what, "%s %s T=%d scores vs CPU double: max abs %.3g, max rel %.3g, blocks past the candidates -inf",
                              gname, kv, T, max_abs, max_rel);
                report(what, tail_ok && max_rel < 1e-4);
                // the required blocks, in their slots, and the view
                const CpuPick ref = cpu_pick(score, T, NKV, p0, c, s);
                const auto pe = down(s.pos_eff, 4);
                const auto slot = down(s.slot_block, (size_t) pe[3]);
                bool sel_ok = pe[3] == (int32_t) ref.list.size() && pe[2] == pe[3] && pe[0] == (int32_t) (at + (int64_t) pe[3] * s.block + (p0 - tail0));
                if (!ref.ambiguous) sel_ok = sel_ok && slot == ref.list;
                std::snprintf(what, sizeof what,
                              "%s %s T=%d required blocks (%d, of %lld candidates and the local ones)%s, their slots and the window's first cell = CPU",
                              gname, kv, T, pe[3], (long long) nb, ref.ambiguous ? " (a tie at the threshold: count only)" : "");
                report(what, sel_ok);
                std::snprintf(what, sizeof what, "%s %s T=%d the cache's rows = the slots' blocks and the written block's bytes", gname, kv, T);
                report(what, view_ok(one, slot, p0, T));
                // the attention over the view against the CPU's
                const auto o_sparse = down(d_o1, (size_t) T * NH * HD);
                double e = 0, e_ref = 0;
                for (int t : {0, T - 1})
                    attn_err(one, slot, q.data() + (size_t) t * NH * HD, NH, p0, p0 + t, o_sparse.data() + (size_t) t * NH * HD, &e, &e_ref);
                std::snprintf(what, sizeof what,
                              "%s %s T=%d attention over the cache's rows vs CPU double over the cached cells: max abs %.3g (|out| up to %.3g)",
                              gname, kv, T, e, e_ref);
                report(what, e < 5e-3 * std::max(1.0, e_ref));
            }

            // ---- the block cache over a run of windows: queries that drift, positions that advance, then a window below;
            // without prefetching, and with 32 blocks a window
            for (const int pf : {0, 32}) {
                Sel run(c, 16, pf);
                K::kv_index_update(c.far, run.s, NKV, at, (int) (L - at), nullptr, (int) run.s.max_blocks + 2, nullptr);
                const K::KvSelect& rs = run.s;
                CpuCache model;
                model.slots = rs.slots;
                model.prefetch = pf;
                std::vector<float> qw(q.begin(), q.end());
                bool slots_ok = true, rows_ok = true, view_pos_ok = true, attn_ok = true, picks_ok = true;
                double e_max = 0;
                int64_t p0 = L - 1400;
                int windows = 0;
                const int kWindows = 64;
                for (int w = 0; w <= kWindows; ++w) {
                    const bool below = w == kWindows;   // the last one starts below its predecessor
                    const int T = wt(rng);
                    if (below) p0 -= 300;
                    for (auto& x : qw) x = 0.97f * x + 0.36f * nd(rng);   // the same spread, a fifth of it new per window
                    ck(cudaMemcpy(d_q, qw.data(), qw.size() * 4, cudaMemcpyHostToDevice), "copy");
                    set_pos(p0);
                    K::kv_select_gather(d_q, T, NH, NKV, c.far, rs, d_pos, nullptr);
                    K::kv_index_update(c.far, rs, NKV, 0, T, d_pos, T / rs.block + 2, nullptr);
                    K::gqa_decode_attn(d_q, c.nk, c.nv, NH, NKV, 0, T, d_scr, max_cells, d_o1, nullptr, rs.pos_eff, c.n8, nullptr, nullptr,
                                       rs.compact);
                    ck(cudaDeviceSynchronize(), "window");
                    const auto score = down(rs.score, (size_t) rs.max_blocks * NKV * kRows);
                    const CpuPick ref = cpu_pick(score, T, NKV, p0, c, rs);
                    // the card's required list (the model follows it: a tie at a threshold may go either way)
                    const auto st = down(rs.state, 8);
                    const int need_n = (int) ((int64_t) st[3] + st[4] - st[5] - (model.hits + model.fetched));
                    const auto need = down(rs.list, (size_t) need_n);
                    if (!ref.ambiguous) picks_ok = picks_ok && need == ref.list;
                    // each scored block's best key over the rows and heads, and whether a row kept it (the card's picks)
                    const int64_t nb = std::min<int64_t>((local_start(p0, at, rs) - at) / rs.block, rs.max_blocks);
                    std::vector<uint32_t> agg((size_t) nb, 0u);
                    for (int t = 0; t < T; ++t)
                        for (int h = 0; h < NKV; ++h)
                            for (int64_t b = 0; b < nb; ++b)
                                agg[(size_t) b] = std::max(agg[(size_t) b], order_key(score[((size_t) t * NKV + h) * rs.max_blocks + b]));
                    const auto flag = down(rs.flag, (size_t) std::max<int64_t>(nb, 1));
                    std::vector<bool> picked((size_t) nb);
                    for (int64_t b = 0; b < nb; ++b) picked[(size_t) b] = flag[(size_t) b] < (uint32_t) T;
                    const int64_t pf_before = model.prefetched;
                    model.window(p0, need, agg, picked);
                    const auto pe = down(rs.pos_eff, 4);
                    const auto slot = down(rs.slot_block, (size_t) st[0]);
                    const int64_t tail0 = tail_start(p0, at, rs);
                    slots_ok = slots_ok && st[0] == (int32_t) model.block.size() && slot == model.block && (int64_t) st[3] == model.hits &&
                               (int64_t) st[4] == model.fetched + model.prefetched && (int64_t) st[5] == model.prefetched;
                    view_pos_ok = view_pos_ok && pe[3] == st[0] && pe[0] == (int32_t) (at + (int64_t) st[0] * rs.block + (p0 - tail0));
                    rows_ok = rows_ok && view_ok(run, slot, p0, T);
                    if (w % 16 == 15 || below) {   // the attention over what the view holds now
                        const auto o_sparse = down(d_o1, (size_t) T * NH * HD);
                        double e = 0, e_ref = 0;
                        attn_err(run, slot, qw.data() + (size_t) (T - 1) * NH * HD, NH, p0, p0 + T - 1,
                                 o_sparse.data() + (size_t) (T - 1) * NH * HD, &e, &e_ref);
                        e_max = std::max(e_max, e);
                        attn_ok = attn_ok && e < 5e-3 * std::max(1.0, e_ref);
                    }
                    if (below)   // an empty cache, refilled: the required blocks and the window's prefetched ones
                        slots_ok = slots_ok && (int64_t) model.block.size() == need_n + (model.prefetched - pf_before);
                    p0 += T;
                    ++windows;
                }
                std::snprintf(what, sizeof what, "%s %s block cache, prefetch %d, %d windows: the required blocks = CPU", gname, kv, pf, windows);
                report(what, picks_ok);
                std::snprintf(what, sizeof what,
                              "%s %s block cache, prefetch %d, %d windows: slots = the CPU model's (%lld required blocks found, %lld fetched, "
                              "%lld prefetched; the last window, below its predecessor, from an empty cache)",
                              gname, kv, pf, windows, (long long) model.hits, (long long) model.fetched, (long long) model.prefetched);
                report(what, slots_ok && (pf == 0) == (model.prefetched == 0));
                std::snprintf(what, sizeof what, "%s %s block cache, prefetch %d: the window's first cell in the view", gname, kv, pf);
                report(what, view_pos_ok);
                std::snprintf(what, sizeof what, "%s %s block cache, prefetch %d: every slot's rows = its block's bytes, after every window", gname, kv, pf);
                report(what, rows_ok);
                std::snprintf(what, sizeof what, "%s %s block cache, prefetch %d: attention vs CPU double over the cached cells: max abs %.3g", gname,
                              kv, pf, e_max);
                report(what, attn_ok);
                ck(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "copy");
            }
            cudaFree(d_scr);

            // ---- every block kept: the cache's rows are the far cells in order, and the attention is bitwise the whole cache's
            {
                Sel all(c, (int) one.s.max_blocks);
                K::kv_index_update(c.far, all.s, NKV, at, (int) (L - at), nullptr, (int) all.s.max_blocks + 2, nullptr);
                const int64_t cells_all = std::max<int64_t>(L, at + all.s.compact_rows);
                float* d_s2 = (float*) dev_bytes(K::gqa_decode_scratch_floats(cells_all, kRows, NH) * 4);
                bool okb = true;
                for (const int T : {1, 2, 5, 8, 16}) {
                    const int64_t p0 = L - T;
                    set_pos(p0);
                    K::kv_select_reset(all.s, nullptr);
                    K::kv_select_gather(d_q, T, NH, NKV, c.far, all.s, d_pos, nullptr);
                    K::gqa_decode_attn(d_q, c.nk, c.nv, NH, NKV, 0, T, d_s2, cells_all, d_o1, nullptr, all.s.pos_eff, c.n8, nullptr,
                                       nullptr, all.s.compact);
                    K::gqa_decode_attn(d_q, c.nk, c.nv, NH, NKV, 0, T, d_s2, cells_all, d_o2, nullptr, d_pos, c.n8, nullptr, nullptr,
                                       c.far);
                    ck(cudaDeviceSynchronize(), "attn");
                    okb = okb && down(d_o1, (size_t) T * NH * HD) == down(d_o2, (size_t) T * NH * HD);
                }
                cudaFree(d_s2);
                std::snprintf(what, sizeof what, "%s %s every block kept: attention over the cache's rows bitwise every cell's (1-16 rows)",
                              gname, kv);
                report(what, okb);
            }
        }
        cudaFree(d_q);
        cudaFree(d_o1);
        cudaFree(d_o2);
    }

    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        const int NH = 24, NKV = 4, blocks = 32;
        const int64_t N = 262144, A = 16384;
        std::vector<float> q((size_t) kRows * NH * HD);
        for (auto& x : q) x = 1.5f * nd(rng);
        float* d_q = (float*) dev_bytes(q.size() * 4);
        ck(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "copy");
        float* d_o = (float*) dev_bytes(q.size() * 4);
        for (const bool int8 : {true, false}) {
            Cache c(NKV, int8, N, A, rng);
            Sel sel(c, blocks);
            K::kv_index_update(c.far, sel.s, NKV, A, (int) (N - A), nullptr, (int) sel.s.max_blocks + 2, nullptr);
            const int64_t max_cells = A + sel.s.compact_rows;
            float* d_scr = (float*) dev_bytes(K::gqa_decode_scratch_floats(N, kRows, NH) * 4);
            const double cell_b = (double) c.bytes(1, false) * 2 * (int8 ? 1 + 1.0 / 32 : 1);   // K and V of one cell
            const double box_b = (double) sel.s.max_blocks * NKV * HD * 2 * 2;
            for (const int T : {1, 8}) {
                const int64_t p0 = N - T;
                set_pos(p0);
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0);
                cudaEventCreate(&e1);
                const auto time = [&](const char* name, double bytes, auto f) {
                    for (int i = 0; i < 3; ++i) f();
                    const int reps = 20;
                    cudaEventRecord(e0);
                    for (int i = 0; i < reps; ++i) f();
                    cudaEventRecord(e1);
                    cudaEventSynchronize(e1);
                    float ms = 0;
                    cudaEventElapsedTime(&ms, e0, e1);
                    const double us = 1000.0 * ms / reps;
                    std::printf("bench: %s %d row(s), %lld cells, %lld in host memory, %s: %.1f us", int8 ? "int8" : "fp16", T,
                                (long long) N, (long long) (N - A), name, us);
                    if (bytes > 0) std::printf(" (%.1f GB/s of %.1f MB)", bytes / us / 1e3, bytes / 1e6);
                    std::printf("\n");
                };
                K::kv_select_reset(sel.s, nullptr);
                K::kv_select_gather(d_q, T, NH, NKV, c.far, sel.s, d_pos, nullptr);
                const auto pe = down(sel.s.pos_eff, 4);
                const double tail_b = (double) (p0 + T - tail_start(p0, A, sel.s)) * cell_b;
                std::printf("bench: %d blocks required of %lld (%d slots)\n", pe[2], (long long) sel.s.max_blocks, sel.s.slots);
                time("selection, empty cache: boxes read, every required block fetched", box_b + (double) pe[2] * sel.s.block * cell_b + tail_b,
                     [&] {
                         K::kv_select_reset(sel.s, nullptr);
                         K::kv_select_gather(d_q, T, NH, NKV, c.far, sel.s, d_pos, nullptr);
                     });
                time("selection, every required block cached: boxes read, the written block copied", box_b + tail_b,
                     [&] { K::kv_select_gather(d_q, T, NH, NKV, c.far, sel.s, d_pos, nullptr); });
                time("box update (from the copy)", 0,
                     [&] { K::kv_index_update(c.far, sel.s, NKV, 0, T, d_pos, T / sel.s.block + 2, nullptr); });
                time("attention over the cache's rows", 0, [&] {
                    K::gqa_decode_attn(d_q, c.nk, c.nv, NH, NKV, 0, T, d_scr, max_cells, d_o, nullptr, sel.s.pos_eff, c.n8, nullptr,
                                       nullptr, sel.s.compact);
                });
                time("attention over every cell (far ones over the bus)", (double) (N - A) * cell_b, [&] {
                    K::gqa_decode_attn(d_q, c.nk, c.nv, NH, NKV, p0, T, d_scr, N, d_o, nullptr, nullptr, c.n8, nullptr, nullptr, c.far);
                });
            }
            cudaFree(d_scr);
        }
    }
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
