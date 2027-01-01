// src/models/mistral5/kernels/tp_ops_test.cpp - 2-GPU CUDA parity tests for the Mistral 5 TP=2 kernels (tp_ops.cu).
//
// Every kernel runs on two real cards (exit 77 with fewer): the row gather across both halves of a vocab-sharded head
// over P2P, the masked latent partial with NaNs in the slots it must skip, and the fused exchanges over both links
// (P2P and host memory), direct and as captured CUDA graphs replayed with fresh inputs past the 4-slot ring's wrap. The
// exchanges must give both ranks the same bits, match an FP64 (or exact FP32) reference and leak no NaN, and the decode
// stream step and the drafter's fused all-reduce must leave their outputs as they were when the peer's values do not
// come. The decode stream step's wires, the vocab-sharded head in contiguous and striped layouts and draft-in-verify's
// kernels (tp_ops_test_wire.inc); `--bench-ar` adds their latency, `--soak N` replays the step chain N times.
// Also on one card: relu2_q8_1 without y, the up projection's fused ReLU^2 q8_1 epilogue and the router fused with the
// latent projection (tp_ops_test_d3.inc), stream_step's BF16 reads, the BF16 3072 x 512 router (logits and top-k).
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/platform/clock.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace m5 = basalt::models::mistral5;
namespace bk = basalt::kernels;

namespace {

#define CK(x)                                                                                                    \
    do {                                                                                                         \
        const cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                                 \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));             \
            std::exit(1);                                                                                        \
        }                                                                                                        \
    } while (0)

int g_pass = 0, g_fail = 0;

void expect(bool ok, const char* fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", buf);
    (ok ? g_pass : g_fail)++;
}

struct Rng {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    float uni(float lo, float hi) { return lo + (hi - lo) * (float) ((next() >> 40) * (1.0 / 16777216.0)); }
    int below(int n) { return (int) (next() % (uint64_t) n); }
};

const float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr int kExperts = 512;
constexpr float kEps = 1e-5f;

template <class T>
struct DBuf {
    int dev = -1;
    T* p = nullptr;
    size_t n = 0;
    DBuf() = default;
    DBuf(int d, size_t count) { alloc(d, count); }
    DBuf(const DBuf&) = delete;
    DBuf& operator=(const DBuf&) = delete;
    ~DBuf() {
        if (p) {
            cudaSetDevice(dev);
            cudaFree(p);
        }
    }
    void alloc(int d, size_t count) {
        dev = d;
        n = count;
        CK(cudaSetDevice(d));
        CK(cudaMalloc(&p, count * sizeof(T) + 256));
        CK(cudaMemset(p, 0, count * sizeof(T)));
    }
    void up(const std::vector<T>& v) {
        CK(cudaSetDevice(dev));
        CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        CK(cudaStreamSynchronize(0));
    }
    std::vector<T> down(size_t count = 0) const {
        std::vector<T> v(count ? count : n);
        CK(cudaSetDevice(dev));
        CK(cudaMemcpy(v.data(), p, v.size() * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

// The two ranks: devices 0 and 1, a stream each, and a sync pair.
struct Ranks {
    int dev[2] = {0, 1};
    cudaStream_t st[2] = {};
    bk::TpSync sync[2];
    bk::TpLink link = bk::TpLink::P2P;
    Ranks(bk::TpLink l, int max_f32) : link(l) {
        std::string err;
        if (!bk::tp_sync_alloc(sync, dev[0], dev[1], max_f32, 0, l, err, false, false, /*words=*/true)) {
            std::fprintf(stderr, "tp_sync_alloc: %s\n", err.c_str());
            std::exit(1);
        }
        for (int r = 0; r < 2; ++r) {
            CK(cudaSetDevice(dev[r]));
            CK(cudaStreamCreateWithFlags(&st[r], cudaStreamNonBlocking));
        }
    }
    ~Ranks() {
        for (int r = 0; r < 2; ++r) {
            cudaSetDevice(dev[r]);
            cudaStreamSynchronize(st[r]);
            cudaStreamDestroy(st[r]);
        }
        bk::tp_sync_free(sync);
    }
    const char* name() const { return link == bk::TpLink::P2P ? "P2P" : "Host"; }
    void sync_all() {
        for (int r = 0; r < 2; ++r) {
            CK(cudaSetDevice(dev[r]));
            CK(cudaStreamSynchronize(st[r]));
        }
    }
    bool healthy() const { return !bk::tp_sync_timed_out(sync[0]) && !bk::tp_sync_timed_out(sync[1]); }
    // Both ranks' launches at once, rank 1's on a thread of its own as TpWorker runs it: a rank's host thread may block
    // (a module's first load waits for the card) while its exchange spins on the peer's.
    void pair(const std::function<void(int)>& f) {
        std::thread t([&] {
            CK(cudaSetDevice(dev[1]));
            f(1);
        });
        CK(cudaSetDevice(dev[0]));
        f(0);
        t.join();
        sync_all();
    }
    void run(const std::function<void(int, cudaStream_t)>& f) {
        pair([&](int r) { f(r, st[r]); });
    }
};

// A captured graph per rank of `f`, replayed together.
struct Graphs {
    Ranks& rk;
    cudaGraphExec_t ex[2] = {};
    Graphs(Ranks& r, const std::function<void(int, cudaStream_t)>& f) : rk(r) {
        for (int i = 0; i < 2; ++i) {
            CK(cudaSetDevice(rk.dev[i]));
            cudaGraph_t g = nullptr;
            CK(cudaStreamBeginCapture(rk.st[i], cudaStreamCaptureModeThreadLocal));
            f(i, rk.st[i]);
            CK(cudaStreamEndCapture(rk.st[i], &g));
            CK(cudaGraphInstantiate(&ex[i], g, 0));
            CK(cudaGraphDestroy(g));
        }
    }
    ~Graphs() {
        for (int i = 0; i < 2; ++i) {
            cudaSetDevice(rk.dev[i]);
            cudaGraphExecDestroy(ex[i]);
        }
    }
    void replay() {
        rk.pair([&](int i) {
            CK(cudaGraphLaunch(ex[i], rk.st[i]));
            (void) cudaStreamQuery(rk.st[i]);   // flush to the card, so the peer's wait is not behind our batching
        });
    }
};

bool has_nan(const std::vector<float>& v) {
    for (float x : v)
        if (std::isnan(x)) return true;
    return false;
}

double max_diff(const std::vector<float>& a, const std::vector<double>& b) {
    double m = 0;
    for (size_t i = 0; i < b.size(); ++i) m = std::max(m, std::fabs((double) a[i] - b[i]));
    return m;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// ---- MoE latent case: routed rows, a disjoint owner split, each rank's rows NaN where it does not own the slot --------

struct LatCase {
    int rows = 0, k = 0, width = 0;
    std::vector<int32_t> ids;
    std::vector<float> w, E, norm;
    std::vector<uint8_t> mask[2];
    std::vector<float> e[2];
    std::vector<double> sum_ref;   // [rows][width] the full latent sum
    std::vector<double> ref;       // [rows][width] rms_norm(sum) * norm

    LatCase(Rng& g, int rows_, int k_, int width_) : rows(rows_), k(k_), width(width_) {
        std::vector<int> owner(kExperts);
        for (int x = 0; x < kExperts; ++x) owner[x] = g.below(2);
        for (int r = 0; r < 2; ++r) {
            mask[r].resize(kExperts);
            for (int x = 0; x < kExperts; ++x) mask[r][x] = owner[x] == r ? 1 : 0;
        }
        const size_t pairs = (size_t) rows * k;
        ids.resize(pairs);
        w.resize(pairs);
        E.resize(pairs * width);
        for (int r = 0; r < rows; ++r)
            for (int j = 0; j < k; ++j) {
                int id;
                bool dup;
                do {   // distinct experts in a row, as the router picks them
                    id = g.below(kExperts);
                    dup = false;
                    for (int q = 0; q < j; ++q) dup = dup || ids[(size_t) r * k + q] == id;
                } while (dup);
                ids[(size_t) r * k + j] = g.below(10) == 0 ? -1 : id;   // some slots empty
                w[(size_t) r * k + j] = g.uni(0.01f, 0.3f);
            }
        for (float& x : E) x = g.uni(-1.f, 1.f);
        norm.resize(width);
        for (float& x : norm) x = g.uni(0.5f, 1.5f);
        for (int rk = 0; rk < 2; ++rk) {
            e[rk] = E;
            for (size_t p = 0; p < pairs; ++p) {
                const int id = ids[p];
                if (id < 0 || owner[id] != rk)
                    for (int c = 0; c < width; ++c) e[rk][p * width + c] = kNaN;   // never read
            }
        }
        sum_ref.assign((size_t) rows * width, 0.0);
        ref.assign((size_t) rows * width, 0.0);
        for (int r = 0; r < rows; ++r) {
            double ss = 0;
            for (int c = 0; c < width; ++c) {
                double v = 0;
                for (int j = 0; j < k; ++j) {
                    const size_t p = (size_t) r * k + j;
                    if (ids[p] >= 0) v += (double) w[p] * (double) E[p * width + c];
                }
                sum_ref[(size_t) r * width + c] = v;
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / width + (double) kEps);
            for (int c = 0; c < width; ++c)
                ref[(size_t) r * width + c] = sum_ref[(size_t) r * width + c] * inv * (double) norm[c];
        }
    }
};

// One rank's device copy of a LatCase.
struct LatDev {
    DBuf<float> e, w, norm, out;
    DBuf<int32_t> ids;
    DBuf<uint8_t> mask;
    LatDev(int dev, const LatCase& c)
        : e(dev, c.e[0].size()), w(dev, c.w.size()), norm(dev, c.norm.size()), out(dev, (size_t) c.rows * c.width),
          ids(dev, c.ids.size()), mask(dev, kExperts) {}
    void up(const LatCase& c, int rank) {
        e.up(c.e[rank]);
        w.up(c.w);
        norm.up(c.norm);
        ids.up(c.ids);
        mask.up(c.mask[rank]);
    }
};

// ---- 1. gather_rows_tp2 ---------------------------------------------------------------------------------------------

uint8_t pat(int64_t row, int64_t b) { return (uint8_t) ((row * 2654435761ull + b * 40503ull + (row >> 7)) >> 3); }

void test_gather(bool p2p) {
    if (!p2p) {
        std::printf("SKIP gather_rows_tp2: no P2P between the cards\n");
        return;
    }
    const int64_t r0 = 131072, rb_max = 3168;   // a 3072-wide MXFP8 row
    DBuf<uint8_t> h[2] = {};
    for (int r = 0; r < 2; ++r) h[r].alloc(r, (size_t) r0 * rb_max);
    for (int dst_dev = 0; dst_dev < 2; ++dst_dev)
        for (const int64_t rb : {rb_max, rb_max - 4}) {   // 16B rows (uint4 copies) and the byte path
            Rng g{(uint64_t) (11 + rb + dst_dev)};
            const int n = 96;
            std::vector<int32_t> ids(n);
            for (int i = 0; i < n; ++i) {
                const int64_t id = i % 4 == 0 ? r0 - 1 + (i & 4 ? 1 : 0) : g.below(2 * (int) r0);   // the boundary too
                ids[i] = (int32_t) id;
            }
            // only the rows gathered (and their neighbours, so an off-by-one shows) carry their pattern
            for (int r = 0; r < 2; ++r) {
                CK(cudaSetDevice(r));
                CK(cudaMemset(h[r].p, 0, h[r].n));
            }
            std::vector<uint8_t> row((size_t) rb);
            for (int i = 0; i < n; ++i)
                for (int64_t gr = std::max<int64_t>(0, ids[i] - 1); gr <= std::min<int64_t>(2 * r0 - 1, ids[i] + 1); ++gr) {
                    for (int64_t b = 0; b < rb; ++b) row[(size_t) b] = pat(gr, b);
                    const int half = gr < r0 ? 0 : 1;
                    CK(cudaSetDevice(half));
                    CK(cudaMemcpy(h[half].p + (gr - half * r0) * rb, row.data(), (size_t) rb, cudaMemcpyHostToDevice));
                }
            DBuf<int32_t> d_ids(dst_dev, n);
            DBuf<uint8_t> dst(dst_dev, (size_t) n * rb);
            d_ids.up(ids);
            CK(cudaSetDevice(dst_dev));
            m5::gather_rows_tp2(h[0].p, h[1].p, r0, rb, d_ids.p, n, dst.p, nullptr);
            CK(cudaDeviceSynchronize());
            const std::vector<uint8_t> got = dst.down();
            size_t bad = 0;
            for (int i = 0; i < n; ++i)
                for (int64_t b = 0; b < rb; ++b) bad += got[(size_t) i * rb + b] != pat(ids[i], b);
            expect(bad == 0, "gather_rows_tp2 on GPU %d (row_bytes %lld, %s): %zu bytes differ", dst_dev, (long long) rb,
                   rb % 16 == 0 ? "uint4" : "bytes", bad);
        }
}

// ---- 2. latent_masked_sum -------------------------------------------------------------------------------------------

void test_masked_sum() {
    Rng g{7};
    const LatCase c(g, 8, 10, 768);
    for (int rk = 0; rk < 2; ++rk) {
        LatDev d(rk, c);
        d.up(c, rk);
        CK(cudaSetDevice(rk));
        m5::latent_masked_sum(d.e.p, d.w.p, d.ids.p, d.mask.p, c.rows, c.k, c.width, d.out.p, nullptr);
        CK(cudaDeviceSynchronize());
        const std::vector<float> got = d.out.down();
        std::vector<double> ref((size_t) c.rows * c.width, 0.0);
        for (int r = 0; r < c.rows; ++r)
            for (int j = 0; j < c.k; ++j) {
                const size_t p = (size_t) r * c.k + j;
                if (c.ids[p] < 0 || !c.mask[rk][c.ids[p]]) continue;
                for (int col = 0; col < c.width; ++col)
                    ref[(size_t) r * c.width + col] += (double) c.w[p] * (double) c.E[p * c.width + col];
            }
        const double md = max_diff(got, ref);
        expect(!has_nan(got) && md < 1e-5, "latent_masked_sum rank %d mask (rows 8, k 10, width 768): max diff %.3g, NaN %d",
               rk, md, (int) has_nan(got));
    }
    // no mask: every routed slot, the NaNs only in the empty (-1) slots
    LatCase c2(g, 4, 10, 768);
    std::vector<float> e = c2.E;
    for (size_t p = 0; p < c2.ids.size(); ++p)
        if (c2.ids[p] < 0)
            for (int col = 0; col < c2.width; ++col) e[p * c2.width + col] = kNaN;
    c2.e[0] = e;
    LatDev d(0, c2);
    d.up(c2, 0);
    CK(cudaSetDevice(0));
    m5::latent_masked_sum(d.e.p, d.w.p, d.ids.p, nullptr, c2.rows, c2.k, c2.width, d.out.p, nullptr);
    CK(cudaDeviceSynchronize());
    const std::vector<float> got = d.out.down();
    const double md = max_diff(got, c2.sum_ref);
    expect(!has_nan(got) && md < 1e-5, "latent_masked_sum without mask: max diff %.3g, NaN %d", md, (int) has_nan(got));
}

// ---- 3. tp_latent_combine_allreduce_norm ----------------------------------------------------------------------------

// Each rank's output against the reference, both ranks' bits against each other.
bool check_lat(const char* what, const LatCase& c, LatDev* d[2]) {
    const std::vector<float> o0 = d[0]->out.down(), o1 = d[1]->out.down();
    const bool same = same_bits(o0, o1), nan = has_nan(o0) || has_nan(o1);
    const double md = std::max(max_diff(o0, c.ref), max_diff(o1, c.ref));
    const bool ok = same && !nan && md < 1e-5;
    expect(ok, "%s: ranks bit-identical %d, max diff vs FP64 %.3g, NaN %d", what, (int) same, md, (int) nan);
    return ok;
}

void test_latent_ar(Ranks& rk) {
    for (const int rows : {1, 4, 8, 16, 32}) {
        Rng g{(uint64_t) (100 + rows)};
        LatCase c(g, rows, 10, 768);
        LatDev d0(rk.dev[0], c), d1(rk.dev[1], c);
        LatDev* d[2] = {&d0, &d1};
        auto op = [&](int r, cudaStream_t s) {
            m5::tp_latent_merge_allreduce_norm(d[r]->e.p, d[r]->w.p, d[r]->ids.p, d[r]->mask.p, c.rows, c.k, c.width,
                                               d[r]->norm.p, kEps, d[r]->out.p, nullptr, nullptr, nullptr, nullptr,
                                               rk.sync[r], s);
        };
        for (int r = 0; r < 2; ++r) d[r]->up(c, r);
        rk.run(op);
        char what[160];
        std::snprintf(what, sizeof what, "tp_latent_combine_allreduce_norm %s rows %d direct", rk.name(), rows);
        check_lat(what, c, d);
        // captured once, replayed with fresh inputs: 6 replays carry the epochs around the 4-slot ring
        Graphs gr(rk, op);
        bool all = true;
        for (int it = 0; it < 6; ++it) {
            LatCase ci(g, rows, 10, 768);
            for (int r = 0; r < 2; ++r) d[r]->up(ci, r);
            gr.replay();
            std::snprintf(what, sizeof what, "tp_latent_combine_allreduce_norm %s rows %d graph replay %d", rk.name(), rows, it);
            all = check_lat(what, ci, d) && all;
        }
        expect(all && rk.healthy(), "tp_latent_combine_allreduce_norm %s rows %d: 6 graph replays, link healthy %d",
               rk.name(), rows, (int) rk.healthy());
    }
}

// The fallback (latent_masked_sum + tp_allreduce_f32 + rms_norm_rows) on a pair whose inbox is smaller than the rows.
void test_latent_fallback(Ranks& small) {
    Rng g{55};
    LatCase c(g, 4, 10, 768);   // 3072 floats > the 2048-float inbox
    LatDev d0(small.dev[0], c), d1(small.dev[1], c);
    LatDev* d[2] = {&d0, &d1};
    for (int r = 0; r < 2; ++r) d[r]->up(c, r);
    small.run([&](int r, cudaStream_t s) {
        m5::tp_latent_merge_allreduce_norm(d[r]->e.p, d[r]->w.p, d[r]->ids.p, d[r]->mask.p, c.rows, c.k, c.width,
                                           d[r]->norm.p, kEps, d[r]->out.p, nullptr, nullptr, nullptr, nullptr,
                                           small.sync[r], s);
    });
    char what[160];
    std::snprintf(what, sizeof what, "tp_latent_combine_allreduce_norm %s fallback (rows 4 > 2048-float inbox)", small.name());
    check_lat(what, c, d);
}

// ---- 4. tp_add_allreduce_f32 ----------------------------------------------------------------------------------------

void test_add_ar(Ranks& rk, const char* tag) {
    for (const int n : {3072, 8 * 3072, 16 * 3072, 32 * 3072})
        for (const bool in_place : {false, true}) {
            Rng g{(uint64_t) (n + in_place)};
            DBuf<float> a[2], b[2], o[2];
            for (int r = 0; r < 2; ++r) a[r].alloc(rk.dev[r], n), b[r].alloc(rk.dev[r], n), o[r].alloc(rk.dev[r], n);
            std::vector<float> ha[2], hb[2];
            auto fresh = [&] {
                for (int r = 0; r < 2; ++r) {
                    ha[r].resize(n);
                    hb[r].resize(n);
                    for (int i = 0; i < n; ++i) ha[r][i] = g.uni(-4.f, 4.f), hb[r][i] = g.uni(-4.f, 4.f);
                    a[r].up(ha[r]);
                    b[r].up(hb[r]);
                }
            };
            auto op = [&](int r, cudaStream_t s) {
                m5::tp_add_allreduce_f32(a[r].p, b[r].p, in_place ? a[r].p : o[r].p, n, rk.sync[r], s);
            };
            auto verify = [&](const char* mode) {
                std::vector<float> got[2];
                for (int r = 0; r < 2; ++r) got[r] = in_place ? a[r].down() : o[r].down();
                size_t exact_bad = 0;
                double md = 0;
                for (int i = 0; i < n; ++i) {
                    const float t0 = ha[0][i] + hb[0][i], t1 = ha[1][i] + hb[1][i];
                    exact_bad += got[0][i] != t0 + t1;
                    md = std::max(md, std::fabs((double) got[0][i] - ((double) ha[0][i] + hb[0][i] + ha[1][i] + hb[1][i])));
                }
                const bool same = same_bits(got[0], got[1]);
                expect(same && exact_bad == 0 && md < 1e-5 && rk.healthy(),
                       "tp_add_allreduce_f32 %s%s n %d %s %s: ranks bit-identical %d, %zu differ from FP32 (r0 + r1), "
                       "max diff vs FP64 %.3g",
                       rk.name(), tag, n, in_place ? "in-place" : "out-of-place", mode, (int) same, exact_bad, md);
            };
            fresh();
            rk.run(op);
            verify("direct");
            Graphs gr(rk, op);
            for (int it = 0; it < 6; ++it) {
                fresh();
                gr.replay();
                char mode[32];
                std::snprintf(mode, sizeof mode, "graph replay %d", it);
                verify(mode);
            }
        }
}

// ---- 5. tp_mtp_sdsa_moe_ar ------------------------------------------------------------------------------------------

void test_mtp(Ranks& rk, const char* tag) {
    const int we = 3072, wl = 768, k = 10;
    for (const bool in_place : {false, true}) {
        Rng g{(uint64_t) (900 + in_place)};
        DBuf<float> x[2], sp[2], res[2];
        for (int r = 0; r < 2; ++r) x[r].alloc(rk.dev[r], we), sp[r].alloc(rk.dev[r], we), res[r].alloc(rk.dev[r], we);
        LatCase c(g, 1, k, wl);
        LatDev d0(rk.dev[0], c), d1(rk.dev[1], c);
        LatDev* d[2] = {&d0, &d1};
        std::vector<float> hx, hs[2];
        auto fresh = [&] {
            c = LatCase(g, 1, k, wl);
            hx.resize(we);
            for (float& v : hx) v = g.uni(-2.f, 2.f);
            for (int r = 0; r < 2; ++r) {
                hs[r].resize(we);
                for (float& v : hs[r]) v = g.uni(-2.f, 2.f);
                x[r].up(hx);   // the residual is replicated
                sp[r].up(hs[r]);
                d[r]->up(c, r);
            }
        };
        auto op = [&](int r, cudaStream_t s) {
            float* out = in_place ? x[r].p : res[r].p;
            m5::tp_mtp_sdsa_moe_ar(x[r].p, sp[r].p, out, d[r]->e.p, d[r]->w.p, d[r]->ids.p, d[r]->mask.p, k, we, wl,
                                   d[r]->norm.p, kEps, d[r]->out.p, rk.sync[r], s);
        };
        auto verify = [&](const char* mode) {
            std::vector<float> r0 = in_place ? x[0].down() : res[0].down(), r1 = in_place ? x[1].down() : res[1].down();
            size_t bad = 0;
            for (int i = 0; i < we; ++i) bad += r0[i] != hx[i] + (hs[0][i] + hs[1][i]);
            const bool same = same_bits(r0, r1);
            expect(same && bad == 0 && !has_nan(r0), "tp_mtp_sdsa_moe_ar %s%s %s res %s: ranks bit-identical %d, %zu differ "
                   "from FP32 x + (r0 + r1)", rk.name(), tag, in_place ? "in-place" : "out-of-place", mode, (int) same, bad);
            char what[160];
            std::snprintf(what, sizeof what, "tp_mtp_sdsa_moe_ar %s%s %s lat %s", rk.name(), tag,
                          in_place ? "in-place" : "out-of-place", mode);
            check_lat(what, c, d);
        };
        fresh();
        rk.run(op);
        verify("direct");
        Graphs gr(rk, op);
        for (int it = 0; it < 6; ++it) {
            fresh();
            gr.replay();
            char mode[32];
            std::snprintf(mode, sizeof mode, "graph replay %d", it);
            verify(mode);
        }
        expect(rk.healthy(), "tp_mtp_sdsa_moe_ar %s%s %s: link healthy after 7 exchanges", rk.name(), tag,
               in_place ? "in-place" : "out-of-place");
    }
}

#include "tp_conversion_cases.inc"
// ---- 8. relu2_q8_1 without y, stream_step's BF16 reads, router_bf16 at 3072 x 512 --------------------------------------

void test_relu2_q8_1() {
    constexpr int n = 8192;
    Rng rng{0x7e1u};
    std::vector<float> x(n);
    for (float& v : x) v = rng.uni(-30.f, 30.f);
    x[0] = 0.f; x[1] = -0.f; x[2] = kNaN; x[3] = 1e-30f; x[4] = 1e30f;
    DBuf<float> dx(0, n), dy(0, n);
    DBuf<uint8_t> q0(0, n / 32 * 36), q1(0, n / 32 * 36);
    dx.up(x);
    m5::relu2_q8_1(dx.p, dy.p, q0.p, n, 16.f, nullptr);
    m5::relu2_q8_1(dx.p, nullptr, q1.p, n, 16.f, nullptr);
    CK(cudaDeviceSynchronize());
    const auto y = dy.down();
    double rel = 0;
    for (int i = 0; i < n; ++i) {
        const double v = std::isnan(x[i]) ? 0.0 : std::max(16.0 * std::tanh(x[i] / 16.0), 0.0), ref = v * v;
        rel = std::max(rel, std::fabs(y[i] - ref) / std::max(ref, 1e-3));
    }
    expect(q0.down() == q1.down() && rel < 1e-5 && y[2] == 0.f,
           "relu2_q8_1: y null gives the same codes, y vs FP64 rel %.2e, NaN -> 0", rel);
}

void test_stream_bf16() {
    constexpr int W = 3072;
    Rng rng{0xbf16u};
    for (int rows : {64, 256}) {   // the cluster kernel, and a block a row
        std::vector<float> s((size_t) rows * m5::kStreams * W), u((size_t) rows * W), g(4 * m5::kStreams), n0(W), n1(W);
        for (auto* v : {&s, &u, &g}) for (float& e : *v) e = rng.uni(-1.f, 1.f);
        for (auto* v : {&n0, &n1}) for (float& e : *v) e = rng.uni(0.5f, 1.5f);
        DBuf<float> ds(0, s.size()), du(0, u.size()), dg(0, g.size()), dn0(0, W), dn1(0, W), o0(0, u.size()), o1(0, u.size());
        DBuf<uint16_t> b0(0, u.size()), b1(0, u.size());
        du.up(u); dg.up(g); dn0.up(n0); dn1.up(n1);
        const float *wr = dg.p, *ret = dg.p + m5::kStreams, *l0 = dg.p + 2 * m5::kStreams, *l1 = dg.p + 3 * m5::kStreams;
        ds.up(s);
        const m5::StreamRead plain[2] = {{l0, dn0.p, o0.p, nullptr}, {l1, dn1.p, o1.p, nullptr}};
        m5::stream_step(ds.p, du.p, nullptr, wr, ret, 0.9f, plain, 2, 1e-5f, rows, W, nullptr);
        CK(cudaDeviceSynchronize());
        const auto f0 = o0.down(), f1 = o1.down(), s1 = ds.down();
        ds.up(s);
        CK(cudaMemset(o0.p, 0, u.size() * 4));
        DBuf<uint8_t> mx0(0, (((size_t) rows * W + 15) & ~(size_t) 15) + (size_t) rows * (W / 32));
        DBuf<uint8_t> mx1(0, (((size_t) rows * W + 15) & ~(size_t) 15) + (size_t) rows * (W / 32));
        const m5::StreamRead both[2] = {{l0, dn0.p, nullptr, nullptr, mx0.p, b0.p},
                                        {l1, dn1.p, nullptr, nullptr, mx1.p, b1.p}};
        m5::stream_step(ds.p, du.p, nullptr, wr, ret, 0.9f, both, 2, 1e-5f, rows, W, nullptr);
        CK(cudaDeviceSynchronize());
        const auto h0 = b0.down(), h1 = b1.down();
        int bad = 0;
        for (size_t i = 0; i < f0.size(); ++i) bad += h0[i] != bf16_rne(f0[i]) || h1[i] != bf16_rne(f1[i]);
        expect(same_bits(ds.down(), s1) && bad == 0,
               "stream_step rows %d: out_bf16 the RNE of out (%d differ), streams unchanged", rows, bad);
    }
}

void test_router_bf16() {
    constexpr int E = 512, D = 3072, K = 10;
    Rng rng{0x40e7u};
    std::vector<uint16_t> gb((size_t) E * D);
    for (auto& v : gb) v = bf16_rne(rng.uni(-0.05f, 0.05f));
    for (int e : {3, 77, 300}) std::memcpy(&gb[(size_t) (e + 100) * D], &gb[(size_t) e * D], D * 2);   // exact logit ties
    gb[(size_t) 9 * D + 5] = 0x7fc0;     // a NaN logit
    gb[(size_t) 11 * D + 7] = 0x7f80;    // an infinite one
    std::vector<float> gf(gb.size()), bias(E);
    for (size_t i = 0; i < gb.size(); ++i) { const uint32_t u = (uint32_t) gb[i] << 16; std::memcpy(&gf[i], &u, 4); }
    for (int e = 0; e < E; ++e) bias[e] = e % 5 == 0 ? 0.25f : rng.uni(-0.1f, 0.1f);
    for (int e : {3, 77, 300}) bias[e] = bias[e + 100] = 5.f;   // the biased ties in the top k
    DBuf<uint16_t> dgb(0, gb.size());
    DBuf<float> dgf(0, gf.size()), dbias(0, E), dx(0, 16 * D), lb(0, 16 * E), lf(0, 16 * E), w0(0, 16 * K), w1(0, 16 * K);
    DBuf<int32_t> dnone(0, E), i0(0, 16 * K), i1(0, 16 * K);
    dgb.up(gb); dgf.up(gf); dbias.up(bias); dnone.up(std::vector<int32_t>(E, -1));
    for (int T : {1, 2, 8, 16}) {
        std::vector<float> x((size_t) T * D);
        for (float& v : x) v = rng.uni(-1.f, 1.f);
        dx.up(x);
        bk::RouterArgs a{E, D, K, 2.5f, bk::RouterGate::SqrtSoftplus, 0.f, {}};
        bk::router_logits_bf16(dx.p, dgb.p, T, a, lb.p, nullptr);
        bk::router_logits(dx.p, dgf.p, T, a, lf.p, nullptr);
        CK(cudaDeviceSynchronize());
        const auto l = lb.down((size_t) T * E);
        double md = 0;
        for (int t = 0; t < T; ++t)
            for (int e = 0; e < E; ++e) {
                double ref = 0;
                for (int i = 0; i < D; ++i) ref += (double) gf[(size_t) e * D + i] * x[(size_t) t * D + i];
                if (std::isfinite(ref)) md = std::max(md, std::fabs(l[(size_t) t * E + e] - ref));
            }
        const bool lbits = same_bits(l, lf.down((size_t) T * E));
        for (int gate = 0; gate < 3; ++gate)
            for (int b = 0; b < 2; ++b) {
                a.gate = (bk::RouterGate) gate;
                a.prior = 0.f; a.held = {};
                bk::router_select(lb.p, b ? dbias.p : nullptr, T, a, i0.p, w0.p, nullptr);
                a.prior = 1.f; a.held.add(dnone.p);   // the block kernel, nothing held: router_select_kernel<false>'s bits
                bk::router_select(lb.p, b ? dbias.p : nullptr, T, a, i1.p, w1.p, nullptr);
                CK(cudaDeviceSynchronize());
                const auto ids = i0.down((size_t) T * K);
                int bad = 0;   // the CPU's ranks of the GPU's logits: the higher biased score, then the lower index
                for (int t = 0; t < T; ++t) {
                    std::vector<std::pair<float, int>> sc(E);
                    for (int e = 0; e < E; ++e) {
                        const double z = l[(size_t) t * E + e];
                        const double s = gate == 0 ? std::sqrt(z > 20 ? z : std::log1p(std::exp(z))) : gate == 1 ? 1 / (1 + std::exp(-z)) : z;
                        const float bs = (float) s + (b ? bias[e] : 0.f);
                        sc[e] = {std::isnan(bs) ? -INFINITY : bs, e};
                    }
                    std::stable_sort(sc.begin(), sc.end(), [](auto p, auto q) { return p.first > q.first; });
                    for (int j = 0; j < K; ++j) bad += sc[j].second != ids[(size_t) t * K + j];
                }
                expect(lbits && md < 2e-4 && ids == i1.down((size_t) T * K) && same_bits(w0.down((size_t) T * K), w1.down((size_t) T * K)) && bad == 0,
                       "router_bf16 3072x512 k10 T=%d gate %d bias %d: logits fp32-path bits %d (FP64 diff %.1e), warp select = block select, CPU ranks %d differ",
                       T, gate, b, lbits, md, bad);
            }
    }
}

// E4M3 encode/decode helpers for the screen test's synthetic MXFP8 head (round-to-nearest-even via lrintf).
uint8_t e4m3_enc(float x) {
    const int sign = std::signbit(x) ? 0x80 : 0;
    const float ax = std::fabs(x);
    if (ax == 0.f || !std::isfinite(ax)) return (uint8_t) sign;
    int e = 0;
    const float fr = std::frexp(ax, &e);   // ax = fr * 2^e, fr in [0.5, 1)
    const int exp = e - 1;                 // ax = (2*fr) * 2^exp
    if (exp < -6) {
        const int m = (int) std::lrintf(ax * 512.0f);
        if (m >= 8) return (uint8_t) (sign | 0x08);
        return (uint8_t) (sign | m);
    }
    int ef = exp + 7;
    int m = (int) std::lrintf((fr * 2.0f - 1.0f) * 8.0f);
    if (m == 8) { m = 0; ++ef; }
    if (ef > 15 || (ef == 15 && m == 7)) return (uint8_t) (sign | 0x7e);
    return (uint8_t) (sign | (ef << 3) | m);
}

float e4m3_dec(uint8_t b) {
    const float s = (b & 0x80) ? -1.f : 1.f;
    const int e = (b >> 3) & 0xf, m = b & 7;
    if (e == 15 && m == 7) return std::numeric_limits<float>::quiet_NaN();
    if (e == 0) return s * (m / 8.0f) * std::ldexp(1.0f, -6);
    return s * (1.0f + m / 8.0f) * std::ldexp(1.0f, e - 7);
}

// mx_screen_topk_partial: slot 0, lse_m and lse_sum bit-match mx_screen_top1_partial on the same screen; the
// four slots are distinct rows in descending exact-logit order, each matching the host exact logit.
void test_screen_topk() {
    CK(cudaSetDevice(0));
    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    constexpr int rows = 128, n_in = 3072;
    Rng rng{12345};
    const int rb = (n_in / 128) * 132;
    std::vector<uint8_t> head((size_t) rows * rb);
    std::vector<float> wf((size_t) rows * n_in);
    for (auto& v : wf) v = rng.uni(-1.f, 1.f) * 0.02f;
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < n_in / 128; ++b) {
            uint8_t* blk = &head[((size_t) r * (n_in / 128) + b) * 132];
            for (int s = 0; s < 4; ++s) {
                float mx = 0.f;
                for (int i = 0; i < 32; ++i) mx = std::max(mx, std::fabs(wf[(size_t) r * n_in + b * 128 + s * 32 + i]));
                int e = 0;
                uint8_t sc = 0xff;
                float scale = 0.f;
                if (mx > 0.f) {
                    std::frexp(mx, &e);
                    sc = (uint8_t) (e + 127);
                    scale = std::ldexp(1.0f, e);
                }
                blk[s] = sc;
                for (int i = 0; i < 32; ++i)
                    blk[4 + s * 32 + i] = e4m3_enc(scale > 0.f ? wf[(size_t) r * n_in + b * 128 + s * 32 + i] / scale : 0.f);
            }
        }
    std::vector<float> x(n_in);
    for (auto& v : x) v = rng.uni(-1.f, 1.f) * 0.5f;
    DBuf<uint8_t> dhead(0, head.size()), dxq(0, (size_t) (n_in / 32) * 36), dscr(0, bk::mx_screen_bytes(n_in, rows));
    DBuf<float> dx(0, n_in);
    DBuf<uint8_t> dscr1(0, bk::mx_screen_scratch_bytes(rows) + 256), dscr2(0, bk::mx_screen_scratch_bytes(rows) + 256);
    DBuf<bk::MxScreenPartial> p1(0, 1);
    DBuf<bk::MxScreenTopkPartial> pk(0, 1);
    dhead.up(head);
    dx.up(x);
    CK(cudaSetDevice(0));
    bk::mx_screen_pack(dhead.p, n_in, rows, dscr.p, st);
    bk::native_quantize_q8_1(dx.p, dxq.p, n_in, 1, st);
    bk::mx_screen_top1_partial(dscr.p, dhead.p, dxq.p, n_in, rows, nullptr, dscr1.p, p1.p, st);
    bk::mx_screen_topk_partial(dscr.p, dhead.p, dxq.p, n_in, rows, nullptr, dscr2.p, pk.p, st);
    CK(cudaStreamSynchronize(st));
    // Host exact logits from the quantized bytes on both sides.
    std::vector<uint8_t> xq((size_t) (n_in / 32) * 36);
    xq = dxq.down(xq.size());
    std::vector<double> xd(n_in);
    for (int b = 0; b < n_in / 32; ++b) {
        uint16_t dbits;
        std::memcpy(&dbits, &xq[b * 36], 2);
        const uint16_t half = dbits;
        const float scale = [&] {
            const int sign = (half >> 15) & 1, exp = (half >> 10) & 0x1f, man = half & 0x3ff;
            double v = man / 1024.0;
            if (exp == 0) v = std::ldexp(v, -14);
            else v = std::ldexp(1.0 + v, exp - 15);
            return (float) (sign ? -v : v);
        }();
        for (int i = 0; i < 32; ++i) xd[b * 32 + i] = scale * (double) (int8_t) xq[b * 36 + 4 + i];
    }
    std::vector<double> lg(rows, 0.0);
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < n_in / 128; ++b) {
            const uint8_t* blk = &head[((size_t) r * (n_in / 128) + b) * 132];
            for (int s = 0; s < 4; ++s) {
                const uint8_t sc = blk[s];
                const double scale = sc == 0xff ? 0.0 : std::ldexp(1.0, (int) sc - 127);
                for (int i = 0; i < 32; ++i)
                    lg[r] += scale * (double) e4m3_dec(blk[4 + s * 32 + i]) * xd[b * 128 + s * 32 + i];
            }
        }
    const bk::MxScreenPartial h1 = p1.down(1)[0];
    const bk::MxScreenTopkPartial hk = pk.down(1)[0];
    bool ok = hk.id[0] == h1.id && hk.lse_m == h1.lse_m && hk.lse_sum == h1.lse_sum && hk.ex[0] == h1.best_ex &&
              std::isfinite(hk.ex[0]) && std::isfinite(hk.ex[1]) && std::isfinite(hk.ex[2]) && std::isfinite(hk.ex[3]);
    for (int s = 0; s < 4; ++s) {
        if (!std::isfinite(hk.ex[s])) continue;
        ok &= std::fabs((double) hk.ex[s] - lg[hk.id[s]]) < 0.02;
        if (s) ok &= hk.ex[s] <= hk.ex[s - 1] + 1e-6f;
        for (int u = 0; u < s; ++u) ok &= hk.id[s] != hk.id[u];
    }
    // Mapped variant (production sharding): row r carries token rows-1-r; slot 0 must map like top-1's pick.
    {
        std::vector<int32_t> mp(rows);
        for (int i = 0; i < rows; ++i) mp[i] = rows - 1 - i;
        DBuf<int32_t> dmp(0, rows);
        dmp.up(mp);
        bk::mx_screen_top1_partial(dscr.p, dhead.p, dxq.p, n_in, rows, dmp.p, dscr1.p, p1.p, st);
        bk::mx_screen_topk_partial(dscr.p, dhead.p, dxq.p, n_in, rows, dmp.p, dscr2.p, pk.p, st);
        CK(cudaStreamSynchronize(st));
        const bk::MxScreenPartial m1 = p1.down(1)[0];
        const bk::MxScreenTopkPartial mk = pk.down(1)[0];
        ok &= mk.id[0] == m1.id && mk.id[0] == rows - 1 - hk.id[0] && mk.ex[0] == h1.best_ex && mk.lse_sum == h1.lse_sum;
    }
    expect(ok, "mx_screen_topk_partial: slot0/lse bits vs top1 (id %d vs %d), ex vs host exact logits, order/distinct",
           hk.id[0], h1.id);
    cudaStreamDestroy(st);
}

// tp_draft_screen_reduce_topk: merged confidence, duplicate-token aggregation, rank-agreeing draw, empty and
// single-candidate fallbacks (both links).
void test_draft_screen_reduce_topk(bk::TpLink link) {
    Ranks rk(link, 4096);
    const float ninf = std::numeric_limits<float>::infinity() * -1.f;
    auto fbits = [](int32_t v) { float f; std::memcpy(&f, &v, 4); return f; };
    DBuf<float> part[2] = {DBuf<float>(rk.dev[0], 12), DBuf<float>(rk.dev[1], 12)};
    DBuf<int32_t> oid[2] = {DBuf<int32_t>(rk.dev[0], 1), DBuf<int32_t>(rk.dev[1], 1)};
    DBuf<float> opr[2] = {DBuf<float>(rk.dev[0], 1), DBuf<float>(rk.dev[1], 1)};
    DBuf<int32_t> qid[2] = {DBuf<int32_t>(rk.dev[0], 4), DBuf<int32_t>(rk.dev[1], 4)};
    DBuf<float> qp[2] = {DBuf<float>(rk.dev[0], 4), DBuf<float>(rk.dev[1], 4)};
    DBuf<m5::TpDraftDrawParams> prm[2] = {DBuf<m5::TpDraftDrawParams>(rk.dev[0], 1), DBuf<m5::TpDraftDrawParams>(rk.dev[1], 1)};
    const m5::TpDraftDrawParams P{12345, 1.0f, 0, 1000, 7};
    prm[0].up(std::vector<m5::TpDraftDrawParams>{P});
    prm[1].up(std::vector<m5::TpDraftDrawParams>{P});
    auto run = [&] {
        rk.run([&](int r, cudaStream_t st) {
            m5::tp_draft_screen_reduce_topk(part[r].p, oid[r].p, r == 0 ? opr[r].p : nullptr, qid[r].p, qp[r].p, prm[r].p,
                                        0, rk.sync[r], st);
        });
    };
    // Merge case: duplicate token 20 across ranks; expected q by temper-then-aggregate at T=1.
    const float pa[12] = {fbits(10), fbits(20), fbits(30), 0.f, 5, 3, 1, ninf, 5, 2, 0, 0};
    const float pb[12] = {fbits(20), fbits(40), 0.f, 0.f, 4, 2, ninf, ninf, 4, 1.5f, 0, 0};
    part[0].up(std::vector<float>(std::begin(pa), std::end(pa)));
    part[1].up(std::vector<float>(std::begin(pb), std::end(pb)));
    run();
    const int32_t d0 = oid[0].down(1)[0], d1 = oid[1].down(1)[0];
    const float conf = opr[0].down(1)[0];
    const auto qids = qid[0].down(4);
    const auto qps = qp[0].down(4);
    const double w20 = std::exp(-2.0) + std::exp(-1.0), tot = 1 + w20 + std::exp(-4.0) + std::exp(-3.0);
    const bool qok = qids[0] == 10 && qids[1] == 20 && qids[2] == 40 && qids[3] == 30 &&
                     std::fabs(qps[0] - 1 / tot) < 5e-4 && std::fabs(qps[1] - w20 / tot) < 5e-4 &&
                     std::fabs(qps[2] - std::exp(-3.0) / tot) < 5e-4 && std::fabs(qps[3] - std::exp(-4.0) / tot) < 5e-4;
    const double s_exp = 2.0 + 1.5 * std::exp(-1.0);
    expect(d0 == d1 && (d0 == 10 || d0 == 20 || d0 == 30 || d0 == 40) && qok &&
               std::fabs(conf - 1.0 / s_exp) < 1e-5 && rk.healthy(),
           "reduce_topk merge %s: drawn %d/%d in proposal, q row aggregated, conf %.6f vs %.6f", rk.name(), d0, d1,
           conf, 1.0 / s_exp);
    run();
    expect(oid[0].down(1)[0] == d0 && oid[1].down(1)[0] == d0, "reduce_topk %s: deterministic replay draw", rk.name());
    for (int i = 0; i < 6; ++i) run();   // 8 launches x 2 epochs: the 4-slot ring wraps twice
    expect(oid[0].down(1)[0] == d0 && oid[1].down(1)[0] == d0 && rk.healthy(),
           "reduce_topk %s: ring wrap keeps drawing the same token", rk.name());
    // Empty case: no valid candidate on either rank.
    const float pe[12] = {0, 0, 0, 0, ninf, ninf, ninf, ninf, ninf, 0, 0, 0};
    part[0].up(std::vector<float>(std::begin(pe), std::end(pe)));
    part[1].up(std::vector<float>(std::begin(pe), std::end(pe)));
    run();
    const auto qe = qid[0].down(4);
    const auto qep = qp[0].down(4);
    expect(oid[0].down(1)[0] == 0 && oid[1].down(1)[0] == 0 && opr[0].down(1)[0] == 1.0f && qe[0] == -1 &&
               qep[0] == 0.f,
           "reduce_topk empty %s: token 0, conf 1, zero q row", rk.name());
    // Single candidate.
    const float ps[12] = {fbits(7), 0.f, 0.f, 0.f, 0, ninf, ninf, ninf, 0, 1, 0, 0};
    part[0].up(std::vector<float>(std::begin(ps), std::end(ps)));
    run();
    const auto qs = qid[0].down(4);
    const auto qsp = qp[0].down(4);
    expect(oid[0].down(1)[0] == 7 && oid[1].down(1)[0] == 7 && qs[0] == 7 && qsp[0] == 1.0f && qs[1] == -1,
           "reduce_topk single %s: only candidate drawn with q=1", rk.name());
    // Eight distinct candidates at T=0.7: exactly the top-4 by tempered mass are published (renormalized),
    // and the draw comes from that published proposal. Then a captured graph with params updated to T=2
    // between replays must publish the T=2 proposal.
    const float da[12] = {fbits(1), fbits(2), fbits(3), fbits(4), 7, 6, 5, 4, 7, 3, 0, 0};
    const float db[12] = {fbits(5), fbits(6), fbits(7), fbits(8), 6.5f, 5.5f, 4.5f, 3.5f, 6.5f, 2, 0, 0};
    const std::pair<int, double> rows8[8] = {{1, 7}, {2, 6}, {3, 5}, {4, 4}, {5, 6.5}, {6, 5.5}, {7, 4.5}, {8, 3.5}};
    auto expect_top4 = [&](double temp) {
        std::vector<std::pair<int, double>> ms;
        for (auto& pr : rows8) ms.push_back({pr.first, std::exp((pr.second - 7.0) / temp)});
        std::sort(ms.begin(), ms.end(), [](auto& a, auto& b) { return a.second > b.second; });
        double tot4 = 0;
        for (int i = 0; i < 4; ++i) tot4 += ms[i].second;
        const auto ids = qid[0].down(4);
        const auto ps = qp[0].down(4);
        bool ok = true;
        for (int i = 0; i < 4; ++i) ok &= ids[i] == ms[i].first && std::fabs(ps[i] - ms[i].second / tot4) < 5e-4;
        const int32_t d = oid[0].down(1)[0];
        ok &= d == ids[0] || d == ids[1] || d == ids[2] || d == ids[3];
        ok &= oid[1].down(1)[0] == d;
        return ok;
    };
    part[0].up(std::vector<float>(std::begin(da), std::end(da)));
    part[1].up(std::vector<float>(std::begin(db), std::end(db)));
    const m5::TpDraftDrawParams P07{999, 0.7f, 0, 5000, 3};
    prm[0].up(std::vector<m5::TpDraftDrawParams>{P07});
    prm[1].up(std::vector<m5::TpDraftDrawParams>{P07});
    run();
    expect(expect_top4(0.7), "reduce_topk eight-distinct %s: top-4 by mass published at T=0.7, draw inside", rk.name());
    {
        Graphs gr(rk, [&](int r, cudaStream_t st) {
            m5::tp_draft_screen_reduce_topk(part[r].p, oid[r].p, r == 0 ? opr[r].p : nullptr, qid[r].p, qp[r].p,
                                            prm[r].p, 0, rk.sync[r], st);
        });
        gr.replay();
        expect(expect_top4(0.7), "reduce_topk graph %s: captured replay publishes the T=0.7 proposal", rk.name());
        const m5::TpDraftDrawParams P20{999, 2.0f, 0, 5000, 4};
        prm[0].up(std::vector<m5::TpDraftDrawParams>{P20});
        prm[1].up(std::vector<m5::TpDraftDrawParams>{P20});
        gr.replay();
        expect(expect_top4(2.0), "reduce_topk graph %s: updated params (T=2, seq 4) take effect on replay", rk.name());
    }
}

}  // namespace

int main(int argc, char** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 2) {
        std::printf("mistral5_tp_ops_test: SKIP (needs 2 CUDA devices, have %d)\n", n_dev);
        return 77;
    }
    int c01 = 0, c10 = 0;
    CK(cudaDeviceCanAccessPeer(&c01, 0, 1));
    CK(cudaDeviceCanAccessPeer(&c10, 1, 0));
    const bool p2p = c01 && c10;
    if (p2p)
        for (int r = 0; r < 2; ++r) {
            CK(cudaSetDevice(r));
            const cudaError_t e = cudaDeviceEnablePeerAccess(1 - r, 0);
            if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) CK(e);
            (void) cudaGetLastError();
        }
    const bool bench_ar = (argc > 1 && std::strcmp(argv[1], "--bench-ar") == 0);
    const int soak = argc > 2 && std::strcmp(argv[1], "--soak") == 0 ? std::atoi(argv[2]) : 100;   // chain replays
    const bk::PdlScope pdl(true);   // the decode chain's launches: programmatic dependents where the card has them

    test_gather(p2p);
    test_masked_sum();
    test_conversions();
    test_rms_norm_bf16_halves_kshard();
    test_relu2_q8_1();
    cudaStream_t s0 = nullptr;
    CK(cudaSetDevice(0));
    CK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
    test_mx_relu2_fused(s0);
    test_moe_plan_q8(s0);
    test_mx_pair_and_full32(s0);
    test_router_latent(s0);
    if (bench_ar) bench_d3(s0), bench_router_latent(s0);
    test_stream_bf16();
    test_router_bf16();
    test_screen_topk();
    if (p2p) test_draft_screen_reduce_topk(bk::TpLink::P2P);
    test_draft_screen_reduce_topk(bk::TpLink::Host);
    const Draft draft = make_draft();
    std::vector<bk::TpLink> links;
    if (p2p) links.push_back(bk::TpLink::P2P);
    else std::printf("SKIP the P2P link: no P2P between the cards\n");
    links.push_back(bk::TpLink::Host);
    for (const bk::TpLink link : links) {
        {
            Ranks rk(link, 32 * 3072);   // the main pair: [32][3072] in one exchange
            test_latent_ar(rk);
            test_add_ar(rk, "");
            test_mtp(rk, "");
            test_mtp_ffn_failed_wait(rk);
            test_mtp_ffn_ar_norm(rk);   // on the pair the failed waits left
            test_broadcast_i32(rk);
            test_ar_stream_step(rk);
            test_ar_step_chain(rk, soak, "");
            test_ar_step_recovery(rk);
            test_ar_step_failed_wait(rk);
            test_draft_screen(rk, draft);
            if (bench_ar) bench_ar_wire(rk);
        }
        {
            Ranks dec(link, 131072);     // the decode pair's inbox (model_tp2.cpp)
            test_head(dec, false);
            test_head(dec, true);
            test_mtp_rows(dec);
            test_div_misc(dec, p2p, link == links.front());
        }
        {
            Ranks small(link, 2048);     // an inbox smaller than the payloads: chunked and fallback paths
            test_latent_fallback(small);
            test_add_ar(small, " (2048-float inbox, chunked)");
            test_mtp(small, " (2048-float inbox, fallback)");
        }
    }
    std::printf("mistral5_tp_ops_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
