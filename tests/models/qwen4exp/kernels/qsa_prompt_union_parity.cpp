// tests/models/qwen4exp/kernels/qsa_prompt_union_parity.cpp - the prompt's block-union attention
// (qsa_prompt_attn_union, qsa_prompt_union.cu) against an FP64 host reference, and a microbench of its two kernels on
// real selections (GPU, no model).
//
// Qwen4-35B-A3B geometry (16 query heads over 2 KV heads, head dim 256, 4-cell blocks, 2,051-cell selections), random
// int8 pools behind a shuffled page table, random queries. Tiles of eight queries alternate two selection shapes: a
// shared older set that drifts per query plus a recent window (a narrow union: the union kernel), and independent
// blocks plus the window (a union past the cap: split-D). Checks:
//   1. against FP64, the error is at most 1.5e-3 of the output scale, on sampled queries of both kernels: the FP32 rows,
//      and the BF16 gated entry's;
//   2. a call over a tile-aligned part of the queries gives those queries' bits of the whole call: FP32 rows, and the
//      BF16 gated entry's rows with their int8 image;
//   3. coverage: the tiles take the kernels the case expects (both by union size, or split-D only);
//   4. a NaN in one query head's row makes that head's output NaN and moves no other output: FP32 rows, and the BF16
//      gated entry's;
//   5. a query value past FP16's range leaves a union tile's output finite exactly where the build's products over an
//      int8 pool are integers: the walk the build should have is the one that ran;
//   6. the gated entry over FP32 rows that hold the BF16 rows' values gives the BF16 entry's bits, int8 image included.
// Two cases hold values at the ends of what an int8 pool stores, under a softmax that is flat over many cells, one holds
// values up to 950 under a peaked one, one has equal scores in the millions, and two have pages of 1 and 6 cells.
// Each case also times the gated entry over its call (median of 5, after an L2 flush).
// --dump PATH [--layers L,...]: the records of a BASALT_QSA_DUMP file (qsa layer, p0, T, cap, then T x cap ids) with
// random K/V and queries. --bench times them on the BF16 gated entry with its int8 image, as the prompt path calls it,
// each call after an L2 flush (median of --reps calls):
//   READ  each record as one call (a record past 8,192 queries in calls of 4,096), summed by the depth of its first query;
//   BAND  (--bands) the full tiles of a depth bin grouped by union size, at most --max-tiles a group, each group one call.
// The cap is BASALT_QSA_UNION_CAP's (the kernel reads it once): a run with 1 puts every tile on split-D and a run with
// the largest cap every tile within it (and within the depth) on the union kernel, which prices both on the same tiles.
// Usage: qsa_prompt_union_parity [--dump PATH] [--layers L,...] [--bench] [--bands] [--reps N] [--max-tiles N]
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "nvfp4_oracle.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {
constexpr int64_t UQ = 8, NH = 16, HD = 256;

// the union kernel's cap in blocks, read as qsa_prompt_union.cu reads it
int64_t union_cap() {
    const char* e = std::getenv("BASALT_QSA_UNION_CAP");
    const int64_t v = e ? std::atoll(e) : 2048;
    return v < 1 ? 1 : v > 2048 ? 2048 : v;
}

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T) + 64), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
template <typename T> T* alloc(size_t n) {
    T* d = nullptr;
    ck(cudaMalloc(&d, n * sizeof(T) + 64), "malloc");
    return d;
}
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return h;
}
float h2f(uint16_t b) { __half h; *reinterpret_cast<uint16_t*>(&h) = b; return __half2float(h); }
uint16_t f2h(float f) { __half h = __float2half(f); return *reinterpret_cast<uint16_t*>(&h); }
float bf2f(uint16_t b) { const uint32_t u = (uint32_t) b << 16; float f; std::memcpy(&f, &u, 4); return f; }
uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }

int64_t page_cells = 4;   // the pool's page, a case's own

k::QsaShapes shapes() {
    k::QsaShapes s = k::qsa_real_shapes();
    s.page_size = page_cells;
    s.n_head = NH;   // Qwen4-35B-A3B: eight query heads a KV head
    return s;
}

void fwht256_host(double* x) {
    for (int s = 1; s < 256; s *= 2)
        for (int i = 0; i < 256; i += 2 * s)
            for (int j = 0; j < s; ++j) {
                const double a = x[i + j], b = x[i + j + s];
                x[i + j] = a + b;
                x[i + j + s] = a - b;
            }
    for (int i = 0; i < 256; ++i) x[i] *= (1.0 / 16.0);
}

// random int8 or NVFP4 K/V for ctx cells behind a shuffled page table, host and device copies
struct Pools {
    int64_t ctx = 0;
    bool fp4 = false;
    std::vector<int8_t> kq, vq;
    std::vector<uint16_t> ks, vs;
    std::vector<k::block_q4_0> kf4, vf4;
    std::vector<int32_t> table;
    k::QsaAttnPools dev;
    // k_mul, v_mul: factors on the int8 pool's scales; with one, two dimensions of V hold its largest code in every cell.
    // alike: every cell holds one key, and V's scales are the largest below a power of two
    Pools(int64_t cells, uint64_t seed, bool fp4_ = false, float k_mul = 1.0f, float v_mul = 1.0f, bool alike = false)
        : ctx(cells), fp4(fp4_) {
        const k::QsaShapes s = shapes();
        const int64_t pages = (ctx + s.page_size - 1) / s.page_size, rows = pages * s.n_head_kv * s.page_size;
        std::mt19937_64 rng(seed);
        table.resize(pages);
        for (int64_t i = 0; i < pages; ++i) table[i] = (int32_t) i;
        std::shuffle(table.begin(), table.end(), rng);
        if (fp4) {
            std::normal_distribution<float> nd(0.f, 1.f);
            kf4.resize((size_t) rows * 8);
            vf4.resize((size_t) rows * 8);
            std::vector<float> vals(32);
            for (auto* pool : {&kf4, &vf4})
                for (auto& b : *pool) {
                    for (auto& x : vals) x = nd(rng) * 1.5f;
                    nvfp4::block_from_values(vals.data(), b);
                }
            dev.k_q4 = reinterpret_cast<uint8_t*>(up(kf4));
            dev.v_q4 = reinterpret_cast<uint8_t*>(up(vf4));
            dev.kv_fp4 = true;
        } else {
            kq.resize(rows * HD); vq.resize(rows * HD); ks.resize(rows * 4); vs.resize(rows * 4);
            // codes in [-127, 127], eight from a draw
            for (auto* v : {&kq, &vq})
                for (size_t i = 0; i < v->size(); i += 8) {
                    uint64_t x = rng();
                    for (size_t j = 0; j < 8 && i + j < v->size(); ++j, x >>= 8)
                        (*v)[i + j] = (int8_t) ((x & 0xff) == 0x80 ? 0x81 : (x & 0xff));
                }
            std::uniform_real_distribution<float> sc(0.005f, 0.03f);
            for (auto& x : ks) x = f2h(sc(rng) * k_mul);
            for (auto& x : vs) x = f2h(sc(rng) * v_mul);
            if (v_mul != 1.0f)
                for (int64_t r = 0; r < rows; ++r) vq[r * HD + 5] = vq[r * HD + 200] = 127;
            if (alike) {
                for (int64_t r = 1; r < rows; ++r) {
                    std::copy_n(kq.begin(), HD, kq.begin() + r * HD);
                    std::copy_n(ks.begin(), 4, ks.begin() + r * 4);
                }
                std::fill(vs.begin(), vs.end(), f2h(511.75f));
            }
            dev.k_q = up(kq); dev.v_q = up(vq); dev.k_scale = up(ks); dev.v_scale = up(vs);
        }
        dev.page_table = up(table);
    }
    ~Pools() {
        for (const void* p : {(const void*) dev.k_q, (const void*) dev.v_q, (const void*) dev.k_scale,
                              (const void*) dev.v_scale, (const void*) dev.k_q4, (const void*) dev.v_q4,
                              (const void*) dev.page_table})
            cudaFree(const_cast<void*>(p));
    }
    void row_vals(bool key, int64_t row, double* out) const {
        if (fp4) {
            const k::block_q4_0* blks = (key ? kf4 : vf4).data() + row * 8;
            for (int b = 0; b < 8; ++b)
                for (int d = 0; d < 32; ++d) out[b * 32 + d] = nvfp4::value_of(blks[b], d);
            fwht256_host(out);
        } else {
            for (int64_t d = 0; d < HD; ++d)
                out[d] = (double) (key ? kq : vq)[row * HD + d] * h2f((key ? ks : vs)[row * 4 + d / 64]);
        }
    }
};

// A call: nq queries, each with its position, its selection (cap ids a row) and its width
struct Call {
    int64_t nq = 0, cap = 0;
    std::vector<int32_t> ids, steps;
    std::vector<int64_t> pos;
    int64_t width(int64_t i) const { return steps[i * k::kStepCount + k::kStepWidth]; }
    void add(int64_t p, const int32_t* sel, int64_t sel_cap) {
        const int64_t w = k::qsa_selection_width(p + 1, shapes());
        ids.resize((nq + 1) * cap, 0);
        std::copy(sel, sel + std::min(sel_cap, cap), ids.begin() + nq * cap);
        steps.resize((nq + 1) * k::kStepCount, 0);
        steps[nq * k::kStepCount + k::kStepPos] = (int32_t) p;
        steps[nq * k::kStepCount + k::kStepNKv] = (int32_t) (p + 1);
        steps[nq * k::kStepCount + k::kStepNBid] = (int32_t) ((p + 1) / 4);
        steps[nq * k::kStepCount + k::kStepWidth] = (int32_t) w;
        pos.push_back(p);
        ++nq;
    }
};

// each tile's union in blocks; `stamp` is scratch of at least ctx / 4 + 1 entries
std::vector<int64_t> tile_unions(const Call& c, std::vector<int32_t>& stamp, int32_t& gen) {
    std::vector<int64_t> out;
    for (int64_t g = 0; g < c.nq; g += UQ) {
        ++gen;
        int64_t u = 0;
        for (int64_t i = g; i < std::min(g + UQ, c.nq); ++i)
            for (int64_t j = 0; j < c.width(i); ++j) {
                const int32_t b = c.ids[i * c.cap + j] >> 2;
                if (stamp[b] != gen) { stamp[b] = gen; ++u; }
            }
        out.push_back(u);
    }
    return out;
}

// synthetic selections of nq queries at positions ctx - nq .. ctx - 1 (whole 4-cell blocks, then a recent window);
// even tiles share a slowly drifting older set, odd tiles pick their blocks independently
Call make_selections(int64_t ctx, int64_t nq, std::mt19937& rng) {
    const k::QsaShapes s = shapes();
    Call c;
    c.cap = k::qsa_selection_width(ctx, s);
    std::vector<int64_t> shared;
    std::vector<int32_t> sel;
    for (int64_t i = 0; i < nq; ++i) {
        const int64_t p = ctx - nq + i, nkv = p + 1, w = k::qsa_selection_width(nkv, s);
        sel.assign((size_t) c.cap, 0);
        if (w == nkv) {
            for (int64_t j = 0; j < w; ++j) sel[j] = (int32_t) j;
            c.add(p, sel.data(), c.cap);
            continue;
        }
        const int64_t recent = 256, older = w - recent, pool = nkv - recent, nblk = pool / 4, ob = (older + 3) / 4;
        std::uniform_int_distribution<int64_t> blk(0, nblk - 1);
        if ((int64_t) shared.size() != ob) {
            std::vector<char> d((size_t) nblk, 0);
            shared.clear();
            while ((int64_t) shared.size() < ob) { const int64_t x = blk(rng); if (!d[x]) { d[x] = 1; shared.push_back(x); } }
        } else {
            std::uniform_int_distribution<int64_t> at(0, ob - 1);
            for (int r = 0; r < 6; ++r) shared[at(rng)] = blk(rng);
        }
        std::vector<char> take((size_t) pool, 0);
        int64_t have = 0;
        auto add_block = [&](int64_t b) {
            for (int r = 0; r < 4; ++r) if (have < older && !take[b * 4 + r]) { take[b * 4 + r] = 1; ++have; }
        };
        if ((i / UQ) % 2 == 0) for (int64_t b : shared) add_block(b);
        for (int64_t tries = 0; have < older && tries < (1 << 20); ++tries) add_block(blk(rng));
        for (int64_t x = 0; have < older; ++x) if (!take[x]) { take[x] = 1; ++have; }   // a near-full pool: in order
        int64_t j = 0;
        for (int64_t x = 0; x < pool && j < older; ++x) if (take[x]) sel[j++] = (int32_t) x;
        for (int64_t x = pool; x < nkv; ++x) sel[j++] = (int32_t) x;
        c.add(p, sel.data(), c.cap);
    }
    return c;
}

// device buffers for calls of up to max_q queries: random queries (FP32 and BF16), outputs, scratch, an L2 flush
struct Dev {
    int64_t max_q = 0, cap = 0;
    std::vector<float> q, qf, q_bf;   // q_bf: q as the BF16 entry reads it
    int32_t *ids = nullptr, *steps = nullptr;
    float *dq = nullptr, *dq_bf = nullptr, *dqf = nullptr, *attn = nullptr, *scales = nullptr;   // dq_bf, dqf: q_bf, qf
    uint16_t *qb = nullptr, *qfb = nullptr, *o16 = nullptr;
    int8_t* codes = nullptr;
    void* scratch = nullptr;
    uint64_t scratch_bytes = 0;
    void* flush = nullptr;
    static constexpr size_t kFlushBytes = 256ull << 20;
    Dev(int64_t queries, int64_t cap_, uint64_t seed, float q_mul = 1.0f) : max_q(queries), cap(cap_) {
        std::mt19937 rng((unsigned) seed);
        std::normal_distribution<float> nd(0.f, 1.f);
        q.resize(max_q * NH * HD);
        qf.resize(max_q * NH * 2 * HD);
        for (auto& x : q) x = nd(rng) * 2.0f * q_mul;
        for (auto& x : qf) x = nd(rng) * 3.0f;
        std::vector<uint16_t> b(q.size()), bf(qf.size());
        for (size_t i = 0; i < b.size(); ++i) b[i] = f2bf(q[i]);
        for (size_t i = 0; i < bf.size(); ++i) bf[i] = f2bf(qf[i]);
        q_bf.resize(q.size());
        for (size_t i = 0; i < b.size(); ++i) q_bf[i] = bf2f(b[i]);
        for (size_t i = 0; i < bf.size(); ++i) qf[i] = bf2f(bf[i]);
        dq = up(q); qb = up(b); qfb = up(bf); dq_bf = up(q_bf); dqf = up(qf);
        ids = alloc<int32_t>(max_q * cap);
        steps = alloc<int32_t>(max_q * k::kStepCount);
        attn = alloc<float>(max_q * NH * HD);
        o16 = alloc<uint16_t>(max_q * NH * HD);
        codes = alloc<int8_t>(max_q * NH * HD);
        scales = alloc<float>(max_q);
        scratch_bytes = k::qsa_prompt_union_scratch_bytes(max_q);
        ck(cudaMalloc(&scratch, scratch_bytes), "malloc");
        ck(cudaMalloc(&flush, kFlushBytes), "malloc");
    }
    ~Dev() {
        for (const void* p : {(const void*) ids, (const void*) steps, (const void*) dq, (const void*) attn,
                              (const void*) scales, (const void*) qb, (const void*) qfb, (const void*) o16,
                              (const void*) codes, (const void*) scratch, (const void*) flush, (const void*) dq_bf,
                              (const void*) dqf})
            cudaFree(const_cast<void*>(p));
    }
    void load(const Call& c) {
        if (c.nq > max_q || c.cap != cap) { std::fprintf(stderr, "a call past the buffers\n"); std::exit(2); }
        ck(cudaMemcpy(ids, c.ids.data(), c.ids.size() * 4, cudaMemcpyHostToDevice), "upload ids");
        ck(cudaMemcpy(steps, c.steps.data(), c.steps.size() * 4, cudaMemcpyHostToDevice), "upload steps");
    }
    // FP32 rows of the loaded call's queries [at, at + m), ungated
    std::vector<float> rows(const Pools& p, int64_t at, int64_t m) {
        if (!k::qsa_prompt_attn_union(dq + at * NH * HD, p.dev, ids + at * cap, steps + at * k::kStepCount, cap, shapes(),
                                      attn + at * NH * HD, nullptr, nullptr, m, scratch, scratch_bytes, nullptr)) {
            std::fprintf(stderr, "qsa_prompt_attn_union refused the call\n");
            std::exit(2);
        }
        ck(cudaDeviceSynchronize(), "union");
        return down(attn + at * NH * HD, (size_t) (m * NH * HD));
    }
    bool gated(const Pools& p, int64_t at, int64_t m) {
        return k::qsa_prompt_attn_union_bf16(qb + at * NH * HD, p.dev, ids + at * cap, steps + at * k::kStepCount, cap,
                                             shapes(), qfb + at * NH * 2 * HD, o16 + at * NH * HD, m, scratch,
                                             scratch_bytes, nullptr, codes + at * NH * HD, scales + at);
    }
    bool gated_fp32(const Pools& p, int64_t at, int64_t m) {
        return k::qsa_prompt_attn_union(dq_bf + at * NH * HD, p.dev, ids + at * cap, steps + at * k::kStepCount, cap,
                                        shapes(), nullptr, dqf + at * NH * 2 * HD, o16 + at * NH * HD, m, scratch,
                                        scratch_bytes, nullptr, codes + at * NH * HD, scales + at);
    }
    // the gated rows, their int8 codes and scales of queries [at, at + m), as bytes
    std::vector<uint8_t> gated_bytes(const Pools& p, int64_t at, int64_t m, bool fp32 = false) {
        if (!(fp32 ? gated_fp32(p, at, m) : gated(p, at, m))) {
            std::fprintf(stderr, "the gated entry refused the call\n");
            std::exit(2);
        }
        ck(cudaDeviceSynchronize(), "union gated");
        const size_t n = (size_t) (m * NH * HD);
        std::vector<uint8_t> out(n * 3 + (size_t) m * 4);
        ck(cudaMemcpy(out.data(), o16 + at * NH * HD, n * 2, cudaMemcpyDeviceToHost), "down");
        ck(cudaMemcpy(out.data() + n * 2, codes + at * NH * HD, n, cudaMemcpyDeviceToHost), "down");
        ck(cudaMemcpy(out.data() + n * 3, scales + at, (size_t) m * 4, cudaMemcpyDeviceToHost), "down");
        return out;
    }
    // microseconds of the gated entry over the loaded call: the median of `reps` calls, each after an L2 flush
    double time_gated(const Pools& p, int64_t m, int reps) {
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "event");
        ck(cudaEventCreate(&e1), "event");
        if (!gated(p, 0, m)) { std::fprintf(stderr, "qsa_prompt_attn_union_bf16 refused the call\n"); std::exit(2); }
        std::vector<float> t;
        for (int r = 0; r < reps; ++r) {
            ck(cudaMemsetAsync(flush, r & 0xff, kFlushBytes), "flush");
            ck(cudaEventRecord(e0), "record");
            gated(p, 0, m);
            ck(cudaEventRecord(e1), "record");
            ck(cudaEventSynchronize(e1), "time");
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            t.push_back(ms);
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        std::sort(t.begin(), t.end());
        return (double) t[t.size() / 2] * 1000.0;
    }
};

// FP64 attention of the call's query i, all heads, into out (n_head x 256), from the FP32 queries; returns max |value|
double reference(const Call& c, const Pools& p, const std::vector<float>& q, int64_t i, std::vector<double>& out) {
    const k::QsaShapes s = shapes();
    const int64_t NKV = s.n_head_kv, PS = s.page_size, w = c.width(i);
    const int32_t* sel = c.ids.data() + i * c.cap;
    out.assign((size_t) (NH * HD), 0.0);
    double big = 0;
    std::vector<double> sco((size_t) w);
    double row_kv[HD];
    for (int64_t h = 0; h < NH; ++h) {
        const int64_t kvh = h / (NH / NKV);
        double mx = -1e300;
        for (int64_t j = 0; j < w; ++j) {
            const int64_t cell = sel[j], row = ((int64_t) p.table[cell / PS] * NKV + kvh) * PS + cell % PS;
            p.row_vals(true, row, row_kv);
            double a = 0;
            for (int64_t d = 0; d < HD; ++d) a += (double) q[(i * NH + h) * HD + d] * row_kv[d];
            sco[j] = a / 16.0;
            mx = std::max(mx, sco[j]);
        }
        double l = 0;
        for (auto& x : sco) { x = std::exp(x - mx); l += x; }
        for (int64_t j = 0; j < w; ++j) {
            const int64_t cell = sel[j], row = ((int64_t) p.table[cell / PS] * NKV + kvh) * PS + cell % PS;
            p.row_vals(false, row, row_kv);
            for (int64_t d = 0; d < HD; ++d) out[h * HD + d] += sco[j] * row_kv[d];
        }
        for (int64_t d = 0; d < HD; ++d) big = std::max(big, std::fabs(out[h * HD + d] /= l));
    }
    return big;
}

enum class Expect { Both, SplitOnly, Any };

// the checks on one synthetic call; q_mul: a factor on the queries, with one every cell holds the same key
bool check(const char* name, int64_t ctx, int64_t nq, bool aligned, Expect expect, int samples, bool fp4 = false,
           float k_mul = 1.0f, float v_mul = 1.0f, float q_mul = 1.0f) {
    std::mt19937 rng(77 + (unsigned) ctx + (unsigned) nq);
    const Call c = make_selections(ctx, nq, rng);
    const Pools p(ctx, 1000 + (uint64_t) ctx, fp4, k_mul, v_mul, q_mul != 1.0f);
    Dev d(nq, c.cap, 2000 + (uint64_t) nq, q_mul);
    d.load(c);
    const std::vector<float> rows = d.rows(p, 0, nq);
    const std::vector<uint8_t> g = d.gated_bytes(p, 0, nq);
    std::vector<int32_t> stamp((size_t) (ctx / 4 + 2), 0);
    int32_t gen = 0;
    const std::vector<int64_t> U = tile_unions(c, stamp, gen);
    const int64_t cap = union_cap();
    std::vector<int64_t> on_union, on_split;
    for (int64_t t = 0; t < (int64_t) U.size(); ++t)
        (U[t] > cap ? on_split : on_union).push_back(t);
    // 1. FP64 on sampled queries, alternating the two kernels' tiles, a different lane of the tile each time
    double err[2] = {0, 0}, gerr[2] = {0, 0}, scale = 0, gscale = 0;
    std::vector<double> r;
    for (int n = 0; n < samples; ++n) {
        const std::vector<int64_t>& from = (n % 2 == 0 && !on_union.empty()) || on_split.empty() ? on_union : on_split;
        if (from.empty()) break;
        const int64_t t = from[(size_t) n / 2 * 7 % from.size()];
        const int64_t i = std::min(nq - 1, t * UQ + n % UQ);
        scale = std::max(scale, reference(c, p, d.q, i, r));
        const auto worst = [](double& e, double d) { e = d <= e ? e : std::isnan(d) ? INFINITY : d; };
        double& e = err[&from == &on_split ? 1 : 0];
        for (int64_t x = 0; x < NH * HD; ++x) worst(e, std::fabs((double) rows[i * NH * HD + x] - r[x]));
        reference(c, p, d.q_bf, i, r);
        double& ge = gerr[&from == &on_split ? 1 : 0];
        for (int64_t x = 0; x < NH * HD; ++x) {
            const double want = r[x] / (1.0 + std::exp(-(double) d.qf[(i * NH + x / HD) * 2 * HD + HD + x % HD]));
            uint16_t got;
            std::memcpy(&got, g.data() + (i * NH * HD + x) * 2, 2);
            worst(ge, std::fabs((double) h2f(got) - want));
            gscale = std::max(gscale, std::fabs(want));
        }
    }
    // 2. tile-aligned parts of the call
    bool same_parts = true;
    if (aligned) {
        const int64_t last = (nq - 1) / UQ * UQ, back = std::max<int64_t>(0, last - 16);
        const int64_t mid = std::max<int64_t>(0, nq / 2 - 64) / UQ * UQ;
        const int64_t parts[][2] = {{0, 8}, {8, 64}, {UQ * 5, UQ * 3}, {last, nq - last}, {back, nq - back}, {mid, 128}};
        const size_t n = (size_t) (NH * HD);
        for (const auto& pt : parts) {
            if (pt[0] < 0 || pt[1] <= 0 || pt[0] + pt[1] > nq) continue;
            const std::vector<float> part = d.rows(p, pt[0], pt[1]);
            const std::vector<uint8_t> gp = d.gated_bytes(p, pt[0], pt[1]);
            const size_t m = (size_t) pt[1], at = (size_t) pt[0];
            const bool eq = std::memcmp(part.data(), rows.data() + at * n, part.size() * 4) == 0 &&
                            std::memcmp(gp.data(), g.data() + at * n * 2, m * n * 2) == 0 &&
                            std::memcmp(gp.data() + m * n * 2, g.data() + nq * n * 2 + at * n, m * n) == 0 &&
                            std::memcmp(gp.data() + m * n * 3, g.data() + nq * n * 3 + at * 4, m * 4) == 0;
            if (!eq) std::printf("  %s: queries [%lld, %lld) alone differ from the whole call\n", name, (long long) pt[0],
                                 (long long) (pt[0] + pt[1]));
            same_parts &= eq;
        }
    }
    // 4. a NaN in a query of either kernel's tiles
    bool nan_seen = true;
    for (const std::vector<int64_t>* from : {&on_union, &on_split}) {
        if (from->empty()) continue;
        const int64_t head = std::min(nq - 1, (*from)[from->size() / 2] * UQ + 3) * NH + 5;
        const float nan = std::nanf(""), was = d.q[(size_t) (head * HD + 77)];
        ck(cudaMemcpy(d.dq + head * HD + 77, &nan, 4, cudaMemcpyHostToDevice), "upload");
        const std::vector<float> with = d.rows(p, 0, nq);
        ck(cudaMemcpy(d.dq + head * HD + 77, &was, 4, cudaMemcpyHostToDevice), "upload");
        const size_t at = (size_t) (head * HD), after = at + HD;
        for (size_t i = at; i < after; ++i) nan_seen &= std::isnan(with[i]);
        nan_seen &= std::memcmp(with.data(), rows.data(), at * 4) == 0 &&
                    std::memcmp(with.data() + after, rows.data() + after, (rows.size() - after) * 4) == 0;
        const uint16_t bnan = 0x7fc0, bwas = f2bf(d.q_bf[at + 77]);
        ck(cudaMemcpy(d.qb + at + 77, &bnan, 2, cudaMemcpyHostToDevice), "upload");
        const std::vector<uint8_t> gwith = d.gated_bytes(p, 0, nq);
        ck(cudaMemcpy(d.qb + at + 77, &bwas, 2, cudaMemcpyHostToDevice), "upload");
        for (size_t i = at; i < after; ++i) {
            uint16_t h;
            std::memcpy(&h, gwith.data() + i * 2, 2);
            nan_seen &= std::isnan(h2f(h));
        }
        nan_seen &= std::memcmp(gwith.data(), g.data(), at * 2) == 0 &&
                    std::memcmp(gwith.data() + after * 2, g.data() + after * 2, (rows.size() - after) * 2) == 0;
    }
    // 6. the gated entry over FP32 rows
    const bool same_entry = d.gated_bytes(p, 0, nq, true) == g;
    // 5. a query value past FP16's range in a union tile
    bool own_walk = true;
    if (!fp4 && !on_union.empty()) {
        const int64_t head = on_union[on_union.size() / 2] * UQ * NH + 9;
        const float past = 1e5f, was = d.q[(size_t) (head * HD + 33)];
        ck(cudaMemcpy(d.dq + head * HD + 33, &past, 4, cudaMemcpyHostToDevice), "upload");
        const std::vector<float> with = d.rows(p, 0, nq);
        ck(cudaMemcpy(d.dq + head * HD + 33, &was, 4, cudaMemcpyHostToDevice), "upload");
        bool finite = true;
        for (size_t i = (size_t) (head * HD); i < (size_t) ((head + 1) * HD); ++i) finite &= std::isfinite(with[i]);
        own_walk = finite == (BASALT_CUDA_CC < 90);
    }
    // the whole call's outputs must be finite
    size_t bad = 0;
    for (float f : rows) bad += std::isfinite(f) ? 0 : 1;
    for (size_t i = 0; i < (size_t) (nq * NH * HD); ++i) {
        uint16_t h;
        std::memcpy(&h, g.data() + i * 2, 2);
        bad += std::isfinite(h2f(h)) ? 0 : 1;
    }
    for (int64_t i = 0; i < nq; ++i) {
        float row_scale;
        std::memcpy(&row_scale, g.data() + nq * NH * HD * 3 + i * 4, 4);
        bad += std::isfinite(row_scale) ? 0 : 1;
    }
    const bool both = !on_union.empty() && !on_split.empty();
    const bool covered = expect == Expect::Any || (expect == Expect::Both && both) ||
                         (expect == Expect::SplitOnly && on_union.empty());
    const double us = d.time_gated(p, nq, 5);
    const bool close = err[0] <= 1.5e-3 * scale && err[1] <= 1.5e-3 * scale && gerr[0] <= 1.5e-3 * gscale && gerr[1] <= 1.5e-3 * gscale;
    const bool ok = close && same_parts && covered && nan_seen && own_walk && same_entry && bad == 0;
    std::printf("%s %s: %lld queries at %lld, cap %lld; vs FP64 union tiles %.3g, split-D tiles %.3g (output scale %.3g), "
                "gated %.3g, %.3g (%.3g); parts %s; %zu of %zu tiles split-D%s%s%s%s; gated %.1f us\n",
                ok ? "PASS" : "FAIL", name, (long long) nq, (long long) (ctx - nq), (long long) cap, err[0], err[1], scale,
                gerr[0], gerr[1], gscale,
                aligned ? (same_parts ? "bitwise" : "DIFFER") : "-", on_split.size(), U.size(),
                bad ? " NON-FINITE OUTPUT" : "", nan_seen ? "" : " A NaN QUERY IS LOST OR SPREADS",
                own_walk ? "" : " NOT THIS BUILD'S WALK", same_entry ? "" : " FP32 AND BF16 ENTRY DIFFER", us);
    return ok;
}

// ---- the microbench on a BASALT_QSA_DUMP file ----
struct Record {
    int64_t layer = 0, p0 = 0, nq = 0, cap = 0;
    std::vector<int32_t> ids;
};

std::vector<Record> load_records(const std::string& path, const std::vector<int64_t>& layers) {
    std::vector<Record> out;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return out;
    int64_t head[4];
    while (std::fread(head, sizeof head, 1, f) == 1) {
        const bool keep = layers.empty() || std::find(layers.begin(), layers.end(), head[0]) != layers.end();
        const size_t n = (size_t) (head[2] * head[3]);
        if (!keep) {
            if (std::fseek(f, (long) (n * 4), SEEK_CUR) != 0) break;
            continue;
        }
        Record r;
        r.layer = head[0]; r.p0 = head[1]; r.nq = head[2]; r.cap = head[3];
        r.ids.resize(n);
        if (std::fread(r.ids.data(), 4, n, f) != n) break;
        out.push_back(std::move(r));
    }
    std::fclose(f);
    return out;
}

constexpr int kBins = 5;
const int64_t kBinEdge[kBins - 1] = {8192, 32768, 98304, 163840};
const char* const kBinName[kBins] = {"0-8K", "8-32K", "32-96K", "96-160K", "160K+"};
int bin_of(int64_t pos) {
    int b = 0;
    while (b < kBins - 1 && pos >= kBinEdge[b]) ++b;
    return b;
}
constexpr int kBands = 7;
const int64_t kBandEdge[kBands - 1] = {768, 1024, 1280, 1536, 1792, 2049};
const char* const kBandName[kBands] = {"<768", "768-1023", "1024-1279", "1280-1535", "1536-1791", "1792-2048", ">2048"};
int band_of(int64_t u) {
    int b = 0;
    while (b < kBands - 1 && u >= kBandEdge[b]) ++b;
    return b;
}

int bench(const std::string& path, const std::vector<int64_t>& layers, bool bands, int reps, int64_t max_tiles) {
    const std::vector<Record> recs = load_records(path, layers);
    if (recs.empty()) { std::printf("FAIL bench: no records in %s\n", path.c_str()); return 1; }
    int64_t ctx = 0, cap = 0, max_read = 0;
    for (const Record& r : recs) {
        ctx = std::max(ctx, r.p0 + r.nq);
        cap = std::max(cap, r.cap);
        max_read = std::max(max_read, r.nq > 8192 ? 4096 : r.nq);
    }
    const int64_t ucap = union_cap();
    std::printf("bench %s: %zu records, context %lld, cap %lld blocks\n", path.c_str(), recs.size(), (long long) ctx,
                (long long) ucap);
    const Pools p(ctx, 4242);
    Dev d(std::max(max_read, max_tiles * UQ), cap, 4343);
    std::vector<int32_t> stamp((size_t) (ctx / 4 + 2), 0);
    int32_t gen = 0;
    // READ: each record (or its 4,096-query calls) as the prompt path calls it
    double ms[2][kBins] = {}, tok[2][kBins] = {}, n_reads[2][kBins] = {};
    struct Tile { int64_t U, S, pos; const Record* r; int64_t at; };
    std::vector<Tile> tiles;
    for (const Record& r : recs) {
        const bool long_read = r.nq > 8192;
        for (int64_t a = 0; a < r.nq; a += long_read ? 4096 : r.nq) {
            const int64_t m = std::min(long_read ? (int64_t) 4096 : r.nq, r.nq - a);
            Call c;
            c.cap = cap;
            for (int64_t i = 0; i < m; ++i) c.add(r.p0 + a + i, r.ids.data() + (a + i) * r.cap, r.cap);
            const std::vector<int64_t> U = tile_unions(c, stamp, gen);
            for (int64_t t = 0; t < (int64_t) U.size(); ++t) {
                if (std::min(UQ, m - t * UQ) != UQ) continue;
                int64_t S = 0;
                for (int64_t i = t * UQ; i < (t + 1) * UQ; ++i) S += c.width(i);
                tiles.push_back({U[t], S, r.p0 + a + t * UQ, &r, a + t * UQ});
            }
            d.load(c);
            const int b = bin_of(r.p0 + a);
            ms[long_read][b] += d.time_gated(p, m, reps) / 1000.0;
            tok[long_read][b] += (double) m;
            n_reads[long_read][b] += 1;
        }
    }
    for (int kind = 0; kind < 2; ++kind)
        for (int b = 0; b < kBins; ++b)
            if (n_reads[kind][b] > 0)
                std::printf("READ kind=%s bin=%s reads=%.0f tokens=%.0f ms=%.3f cap=%lld\n", kind ? "long" : "short",
                            kBinName[b], n_reads[kind][b], tok[kind][b], ms[kind][b], (long long) ucap);
    // the tiles' unions by depth
    for (int b = 0; b < kBins; ++b) {
        std::vector<int64_t> u;
        for (const Tile& t : tiles) if (bin_of(t.pos) == b) u.push_back(t.U);
        if (u.empty()) continue;
        std::sort(u.begin(), u.end());
        auto pct = [&](double f) { return (long long) u[(size_t) (f * (double) (u.size() - 1))]; };
        const double past1280 = (double) (u.end() - std::upper_bound(u.begin(), u.end(), (int64_t) 1280)) / (double) u.size();
        const double past2048 = (double) (u.end() - std::upper_bound(u.begin(), u.end(), (int64_t) 2048)) / (double) u.size();
        std::printf("TILES bin=%s tiles=%zu U_p10=%lld U_p50=%lld U_p90=%lld U_max=%lld past1280=%.3f past2048=%.3f\n",
                    kBinName[b], u.size(), pct(0.1), pct(0.5), pct(0.9), (long long) u.back(), past1280, past2048);
    }
    if (!bands) return 0;
    // BAND: the full tiles of a bin and union band as one call, at most max_tiles of them (evenly spaced)
    for (int b = 0; b < kBins; ++b)
        for (int band = 0; band < kBands; ++band) {
            std::vector<const Tile*> in;
            for (const Tile& t : tiles) if (bin_of(t.pos) == b && band_of(t.U) == band) in.push_back(&t);
            if (in.size() < 16) continue;
            std::vector<const Tile*> pick;
            const size_t n = std::min(in.size(), (size_t) max_tiles);
            for (size_t i = 0; i < n; ++i) pick.push_back(in[i * in.size() / n]);
            Call c;
            c.cap = cap;
            double su = 0, ss = 0;
            for (const Tile* t : pick) {
                for (int64_t i = 0; i < UQ; ++i)
                    c.add(t->r->p0 + t->at + i, t->r->ids.data() + (t->at + i) * t->r->cap, t->r->cap);
                su += (double) t->U;
                ss += (double) t->S;
            }
            d.load(c);
            const double us = d.time_gated(p, c.nq, reps);
            std::printf("BAND bin=%s band=%s tiles=%zu U=%.1f S=%.1f us_tile=%.4f cap=%lld\n", kBinName[b], kBandName[band],
                        pick.size(), su / (double) pick.size(), ss / (double) pick.size(), us / (double) pick.size(),
                        (long long) ucap);
        }
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // keep the progress visible when stdout is a pipe
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    std::string dump;
    std::vector<int64_t> layers;
    bool do_bench = false, bands = false;
    int reps = 5;
    int64_t max_tiles = 1024;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--dump" && i + 1 < argc) dump = argv[++i];
        else if (a == "--layers" && i + 1 < argc) {
            for (const char* p = argv[++i]; *p;) {
                char* end = nullptr;
                layers.push_back(std::strtoll(p, &end, 10));
                p = *end == ',' ? end + 1 : end;
                if (end == p && *p) break;
            }
        } else if (a == "--bench") do_bench = true;
        else if (a == "--bands") bands = do_bench = true;
        else if (a == "--reps" && i + 1 < argc) reps = std::max(1, std::atoi(argv[++i]));
        else if (a == "--max-tiles" && i + 1 < argc) max_tiles = std::max<int64_t>(16, std::atoll(argv[++i]));
        else {
            std::fprintf(stderr, "usage: %s [--dump PATH] [--layers L,...] [--bench] [--bands] [--reps N] [--max-tiles N]\n",
                         argv[0]);
            return 2;
        }
    }
    int fails = 0;
    if (!do_bench) {
        struct Case { const char* name; int64_t ctx, nq; bool aligned; Expect expect; };
        const bool sweep = std::getenv("BASALT_QSA_UNION_CAP") != nullptr;   // a swept cap: coverage is not checked
        const Case cases[] = {{"16K", 16384, 1024, true, Expect::Both},
                              {"tail", 16000, 203, true, Expect::Both},                       // a partial last tile
                              {"across the depth", 33792, 2048, true, Expect::Any},   // past the old depth gate
                              {"deep", 65536, 512, true, Expect::Any},
                              {"identity edge", 2100, 120, false, Expect::Any}};             // every cell, then sparse
        for (const Case& cs : cases)
            if (!check(cs.name, cs.ctx, cs.nq, cs.aligned, sweep ? Expect::Any : cs.expect, 16)) ++fails;
        // V up to 64,770 and up to 0.004, a flat softmax
        if (!check("large V", 16384, 256, false, Expect::Any, 16, false, 1e-3f, 17000.0f)) ++fails;
        if (!check("small V", 16384, 256, false, Expect::Any, 16, false, 1e-3f, 1e-3f)) ++fails;
        // V up to 950, the largest scales whose probabilities keep the smallest FP16 step
        if (!check("wide V", 16384, 256, false, Expect::Any, 16, false, 1.0f, 249.0f)) ++fails;
        // equal scores in the millions under the largest V: a probability above 1 takes a stage's sum past FP16. Union tiles
        // over integer products only: the other walks round such scores by several percent
        if (BASALT_CUDA_CC < 90 && !sweep && !check("high scores", 2100, 120, false, Expect::Any, 16, false, 17000.0f, 17000.0f, 64.0f)) ++fails;
        for (int64_t cells : {1, 6}) {
            page_cells = cells;
            if (!check(cells == 1 ? "pages of 1" : "pages of 6", 16384, 256, false, Expect::Any, 16)) ++fails;
        }
        page_cells = 4;
        // Selection widths 1 through 128 exercise every partial 64-key stage, including empty warp pairs.
        if (!check("nvfp4 short", 128, 128, true, Expect::Any, 16, true)) ++fails;
        for (int i = 0; i < 4; ++i) {
            const char* nv4_names[] = {"nvfp4 16K", "nvfp4 tail", "nvfp4 across the depth", "nvfp4 deep"};
            if (!check(nv4_names[i], cases[i].ctx, cases[i].nq, cases[i].aligned, Expect::Any, 16, true)) ++fails;
        }
    }
    if (!dump.empty() && do_bench) fails += bench(dump, layers, bands, reps, max_tiles);
    std::printf("FAILURES: %d\n", fails);
    return fails;
}
