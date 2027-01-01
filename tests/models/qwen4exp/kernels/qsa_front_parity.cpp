// tests/models/qwen4exp/kernels/qsa_front_parity.cpp - the QSA decode layer's selection front, bitwise against the
// per-projection launches: the two indexer projections as one pair launch, then qsa_dec_idx_post (both posts' indexer
// halves), against two multi-row projections, qsa_dec_q_post part 2 and qsa_dec_kv_post part 2. Windows of 1..32 rows
// at every block phase, with and without a rotary offset, for every built-in shape; the new side as the decode graph
// lays it out (on a branch after an event, programmatically) and on one stream. The state after a window of n rows
// must equal the state after n windows of one row. A CPU double reference checks the projections, the normed indexer
// queries and the pooled indexer keys (their unrotated columns). Then the two fronts' time a window.
//   qsa_front_parity [iters]
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "basalt/models/qwen4exp/kernels/rope_scaling.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;
namespace q4 = basalt::models::qwen4exp;

namespace {
int g_fail = 0;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
template <typename T> void up(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up"); }
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}
template <typename T> size_t ndiff(const T* a, const T* b, size_t n) {
    size_t c = 0;
    for (size_t i = 0; i < n; ++i) c += std::memcmp(a + i, b + i, sizeof(T)) != 0;
    return c;
}
template <typename T> size_t ndiff_d(const T* a, const T* b, size_t n) {
    const auto x = down(a, n), y = down(b, n);
    return ndiff(x.data(), y.data(), n);
}
float bf16f(uint16_t b) { uint32_t u = (uint32_t) b << 16; float f; std::memcpy(&f, &u, 4); return f; }
uint16_t f2bf16(float f) { uint32_t u; std::memcpy(&u, &f, 4); return uint16_t(u >> 16); }
void report(const char* what, size_t d) {
    if (d) { std::printf("  %s: %zu differ\n", what, d); ++g_fail; }
}

// one layer's indexer state
struct State {
    float *tail, *dead, *pooled, *snap;
    int32_t* bpos;
};

// the run on built-in shape `shape` (failures counted in g_fail)
void run_shape(int shape, int iters) {
    const int fail0 = g_fail;
    const q4::Shape& sh = q4::kShapes[shape];
    q4::active_shape_index_ref() = shape;
    const int N = sh.embd;
    k::QsaShapes s = k::qsa_real_shapes();
    s.n_head = sh.heads;   // the indexer query blocks' offset in q_post's grid
    s.idx_dim = sh.idx_dim;
    const int NKV = (int) s.n_head_kv, IQ = (int) s.idx_n_head, ID = (int) s.idx_dim;
    const int max_cells = 8192, MT = 32, TS = (int) (s.idx_block - 1) * ID, ROT = (int) s.n_rot;
    const size_t pooled_n = (size_t) (max_cells / 4 + 2) * ID;
    const k::RopeScaling& sc = k::rope_scaling();
    std::mt19937 rng(17 + N);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> hw((size_t) (ID + IQ * ID) * N);   // wik rows, then wiq rows
    for (auto& w : hw) w = f2bf16(nd(rng) / std::sqrt((float) N));
    uint16_t* dw = dalloc<uint16_t>(hw.size());
    up(dw, hw);
    const uint16_t *wik = dw, *wiq = dw + (size_t) ID * N;
    std::vector<float> hik(ID), hiq(ID);
    for (auto& g : hik) g = 1.f + 0.2f * nd(rng);
    for (auto& g : hiq) g = 1.f + 0.2f * nd(rng);
    float *iknorm = dalloc<float>(ID), *iqnorm = dalloc<float>(ID);
    up(iknorm, hik); up(iqnorm, hiq);
    State st[4]{};   // old, new, new one row at a time, skip whole-prefix queries
    for (State& x : st) {
        x.tail = dalloc<float>(TS); x.dead = dalloc<float>(ID); x.pooled = dalloc<float>(pooled_n);
        x.snap = dalloc<float>(TS); x.bpos = dalloc<int32_t>(1);
    }
    float* mixed = dalloc<float>((size_t) MT * N);
    float *raw[4], *qidx[4];
    for (int i = 0; i < 4; ++i) { raw[i] = dalloc<float>((size_t) MT * ID); qidx[i] = dalloc<float>((size_t) MT * IQ * ID); }
    int32_t* steps = dalloc<int32_t>((size_t) MT * k::kStepCount);
    int32_t* replay_pos = dalloc<int32_t>(MT);
    int32_t* pos_k = dalloc<int32_t>((size_t) MT * NKV);
    int32_t* pos_i = dalloc<int32_t>((size_t) MT * IQ);
    // blocking streams: they wait for the uploads (pageable cudaMemcpy on the legacy stream) before they read them
    cudaStream_t cs, side;
    ck(cudaStreamCreate(&cs), "stream");
    ck(cudaStreamCreate(&side), "stream");
    cudaEvent_t ev;
    ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "event");
    auto args = [&](State& x, float* r, float* q, int row, k::QsaDecKvPost& a, k::QsaDecQPost& b) {
        a = {}; b = {};
        a.pos_k = pos_k + row * NKV; a.steps = steps + row * k::kStepCount; a.idx_raw = r; a.idx_k_norm = iknorm;
        a.tail = x.tail; a.dead = x.dead; a.pooled = x.pooled; a.pooled_stride = ID; a.block_pos = x.bpos;
        a.tail_snap = x.snap; a.max_cells = max_cells; a.eps = 1e-6f; a.part = 2;
        b.q_idx = q; b.pos_i = pos_i + row * IQ; b.idx_q_norm = iqnorm; b.eps = 1e-6f; b.part = 2;
    };
    // the replaced front: the decode graph's launches on one stream (the order across its branches changes no bits)
    auto old_front = [&](int n) {
        k::QsaDecKvPost a; k::QsaDecQPost b;
        args(st[0], raw[0], qidx[0], 0, a, b);
        k::bf16_gemv_fp32_mmvf_multi(mixed, N, wiq, qidx[0], IQ * ID, N, IQ * ID, n, cs);
        k::qsa_dec_q_post(b, n, s, sc, cs);
        k::bf16_gemv_fp32_mmvf_multi(mixed, N, wik, raw[0], ID, N, ID, n, cs);
        k::qsa_dec_kv_post(a, n, s, sc, cs);
    };
    // the new front for rows [row, row + n) into state w: mode 0 as the decode graph lays it out, the pair and the posts
    // (programmatic) on a second stream after an event; mode 1 both on the main stream, the posts programmatic
    auto new_front = [&](int w, int row, int n, int mode) {
        k::QsaDecKvPost a; k::QsaDecQPost b;
        float *r = raw[w] + (size_t) row * ID, *q = qidx[w] + (size_t) row * IQ * ID;
        args(st[w], r, q, row, a, b);
        b.skip_identity = w == 3;
        b.replay_index = b.skip_identity && n > 1;
        const int32_t* count = b.skip_identity ? a.steps + (n - 1) * k::kStepCount + k::kStepNKv : nullptr;
        auto pair = [&](cudaStream_t st_) {
            k::bf16_gemv_fp32_mmvf_pair(mixed + (size_t) row * N, N, wik, r, ID, ID, wiq, q, IQ * ID, IQ * ID, N, n,
                                       st_, count, (int) k::qsa_selection_capacity(s));
        };
        k::PdlScope ps(true);
        if (mode == 1) {
            pair(cs);
            k::qsa_dec_idx_post(a, b, n, s, sc, cs);
            return;
        }
        ck(cudaEventRecord(ev, cs), "record");
        ck(cudaStreamWaitEvent(side, ev, 0), "wait");
        {
            k::PdlScope pz(true, true);
            pair(side);
            k::qsa_dec_idx_post(a, b, n, s, sc, side);
        }
        ck(cudaEventRecord(ev, side), "record");
        ck(cudaStreamWaitEvent(cs, ev, 0), "wait");
    };
    std::vector<float> cells((size_t) max_cells * ID);   // each appended cell's raw key, half-rounded (CPU reference)
    std::vector<int> ns = {1, 3, 2, 4, 1, 1, 5, 8, 7, 2, 6, 3, 1, 4, 8, 2, 2, 3, 9, 16, 1, 13, 32, 17, 2, 24};
    int64_t p = 0;
    int windows = 0;
    double proj_err = 0, qn_err = 0;
    for (int rep = 0; rep < 40 && p + MT < max_cells; ++rep) {
        for (int n : ns) {
            if (p + n >= max_cells) break;
            std::vector<int32_t> hs((size_t) MT * k::kStepCount), hk((size_t) MT * NKV), hi((size_t) MT * IQ);
            std::vector<int32_t> hp(n);
            const int32_t off = rep % 2 ? 37 : 0;   // an image prompt's rotary offset on every other pass
            for (int t = 0; t < n; ++t) {
                hp[t] = (int32_t) (p + t);
                k::qsa_step_fill(hs.data() + t * k::kStepCount, p + t, s);
                for (int h = 0; h < NKV; ++h) hk[t * NKV + h] = (int32_t) (p + t) + off;
                for (int h = 0; h < IQ; ++h) hi[t * IQ + h] = (int32_t) (p + t) + off;
            }
            up(steps, hs); up(pos_k, hk); up(pos_i, hi); up(replay_pos, hp);
            std::vector<float> hx((size_t) n * N);
            for (auto& x : hx) x = nd(rng) * (rep % 7 == 0 ? 30.f : 1.f);
            ck(cudaMemcpy(mixed, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "mixed");
            ck(cudaDeviceSynchronize(), "uploads");   // a pageable upload may return before its copy lands
            old_front(n);
            new_front(1, 0, n, windows % 2);
            new_front(3, 0, n, windows % 2);
            // A full-prefix window only takes the snapshot. Replay the keys at commit, including the rotary offset.
            const int32_t* end = hs.data() + (n - 1) * k::kStepCount;
            if (n > 1 && end[k::kStepNKv] <= end[k::kStepWidth]) {
                k::QsaCommitLayers a{};
                State& x = st[3];
                a.layer[0] = {raw[3], x.snap, iknorm, x.tail, x.dead, x.pooled, x.bpos, max_cells, ID};
                a.pos = replay_pos;
                a.rope_pos = pos_k;
                a.rope_stride = NKV;
                a.epsilon = 1e-6f;
                a.n_layers = 1;
                a.n_tok = n;
                k::native_qsa_indexer_commit_layers(a, s, sc, cs);
            }
            for (int t = 0; t < n; ++t) new_front(2, t, 1, 1);
            ck(cudaStreamSynchronize(cs), "sync");
            ck(cudaGetLastError(), "launch");
            const auto r0 = down(raw[0], (size_t) n * ID), q0 = down(qidx[0], (size_t) n * IQ * ID);
            for (int w = 1; w < 3; ++w) {
                const auto r = down(raw[w], r0.size()), q = down(qidx[w], q0.size());
                report(w == 1 ? "raw keys (new)" : "raw keys (one row)", ndiff(r0.data(), r.data(), r0.size()));
                report(w == 1 ? "normed queries (new)" : "normed queries (one row)", ndiff(q0.data(), q.data(), q0.size()));
            }
            // The last row governs the entire window, including one spanning the first omitted block.
            report("raw keys (skip)", ndiff_d(raw[0], raw[3], r0.size()));
            report("tail snapshot (skip)", ndiff_d(st[0].snap, st[3].snap, TS));
            if (end[k::kStepWidth] < end[k::kStepNKv])
                report("normed queries (skip)", ndiff_d(qidx[0], qidx[3], q0.size()));
            report("tail snapshot (new)", ndiff_d(st[0].snap, st[1].snap, TS));
            for (int t = 0; t < n; ++t)
                for (int d = 0; d < ID; ++d)
                    cells[(size_t) (p + t) * ID + d] = k::f32_from_f16(k::f16_from_f32(r0[(size_t) t * ID + d]));
            if (windows < 40) {   // CPU double: the projections, then the normed queries' unrotated columns
                for (int t = 0; t < n; ++t) {
                    std::vector<double> y(ID + IQ * ID);
                    for (int o = 0; o < ID + IQ * ID; ++o) {
                        double acc = 0, mag = 0;
                        for (int i = 0; i < N; ++i) {
                            const double v = (double) bf16f(hw[(size_t) o * N + i]) * hx[(size_t) t * N + i];
                            acc += v; mag += std::fabs(v);
                        }
                        y[o] = acc;
                        if (o < ID) proj_err = std::max(proj_err, std::fabs(r0[(size_t) t * ID + o] - acc) / (mag + 1e-30));
                    }
                    for (int h = 0; h < IQ; ++h) {
                        const double* x = y.data() + ID + h * ID;
                        double ms = 0, mx = 0;
                        for (int d = 0; d < ID; ++d) ms += x[d] * x[d];
                        const double scale = 1.0 / std::sqrt(ms / ID + 1e-6);
                        for (int d = ROT; d < ID; ++d) mx = std::max(mx, std::fabs(x[d] * scale * hiq[d]));
                        for (int d = ROT; d < ID; ++d) {
                            const double ref = x[d] * scale * hiq[d];
                            qn_err = std::max(qn_err, std::fabs(q0[((size_t) t * IQ + h) * ID + d] - ref) / (mx + 1e-30));
                        }
                    }
                }
            }
            ++windows;
            p += n;
        }
    }
    // the whole indexer state: old against new, and against the one-row windows (all but the last snapshot)
    for (int w = 1; w < 4; ++w) {
        const char* tag = w == 1 ? "new" : w == 2 ? "one row" : "skip";
        size_t d = ndiff_d(st[0].pooled, st[w].pooled, pooled_n) + ndiff_d(st[0].tail, st[w].tail, TS) +
                   ndiff_d(st[0].dead, st[w].dead, ID) + ndiff_d(st[0].bpos, st[w].bpos, 1);
        if (d) std::printf("  state (%s): %zu values differ\n", tag, d);
        g_fail += d != 0;
    }
    // CPU double: the pooled keys of every complete block and the dead row, their unrotated columns
    double key_err = 0;
    {
        const auto pooled = down(st[0].pooled, pooled_n), dead = down(st[0].dead, ID);
        auto check = [&](const float* gpu, const double* mean) {
            double ms = 0, mx = 0;
            for (int d = 0; d < ID; ++d) ms += mean[d] * mean[d];
            const double scale = 1.0 / std::sqrt(ms / ID + 1e-6);
            for (int d = ROT; d < ID; ++d) mx = std::max(mx, std::fabs(mean[d] * scale * hik[d]));
            for (int d = ROT; d < ID; ++d) key_err = std::max(key_err, std::fabs(gpu[d] - mean[d] * scale * hik[d]) / (mx + 1e-30));
        };
        std::vector<double> mean(ID);
        for (int d = 0; d < ID; ++d) mean[d] = cells[d];
        check(dead.data(), mean.data());
        for (int64_t b = 0; 4 * b + 3 < p; ++b) {
            for (int d = 0; d < ID; ++d) {
                double sum = 0;
                for (int j = 0; j < 4; ++j) sum += cells[(size_t) (4 * b + j) * ID + d];
                mean[d] = 0.25 * sum;
            }
            check(pooled.data() + (size_t) b * ID, mean.data());
        }
    }
    const bool cpu_ok = proj_err < 1e-5 && qn_err < 1e-4 && key_err < 1e-4;
    g_fail += !cpu_ok;
    std::printf("N %d, indexer width %d: %d windows, %lld cells: %s | CPU double: projections %.2g of |w.x|, "
                "queries %.2g, keys %.2g (%s)\n",
                N, ID, windows, (long long) p, g_fail != fail0 ? "FAIL" : "bitwise", proj_err, qn_err, key_err,
                cpu_ok ? "ok" : "FAIL");
    if (iters > 0 && shape == q4::kA3bShape) {   // a window of n rows from cell 1 (the block it completes folds at row 3)
        for (int n : {1, 2, 4, 8, 16}) {
            std::vector<int32_t> hs((size_t) MT * k::kStepCount);
            for (int t = 0; t < n; ++t) k::qsa_step_fill(hs.data() + t * k::kStepCount, 1 + t, s);
            up(steps, hs);
            ck(cudaDeviceSynchronize(), "uploads");
            float ms[5] = {};
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            for (int m = 0; m < 5; ++m) {
                for (int pass = 0; pass < 2; ++pass) {
                    cudaEventRecord(e0, cs);
                    for (int it = 0; it < iters; ++it) {
                        k::QsaDecKvPost a; k::QsaDecQPost b;
                        args(st[1], raw[1], qidx[1], 0, a, b);
                        if (m == 4) new_front(3, 0, n, 1);
                        else if (m == 0) old_front(n);
                        else if (m == 1) new_front(1, 0, n, 1);
                        else if (m == 2) k::qsa_dec_kv_post(a, n, s, sc, cs);
                        else { b.q_idx = nullptr; k::qsa_dec_idx_post(a, b, n, s, sc, cs); }
                    }
                    cudaEventRecord(e1, cs);
                    cudaEventSynchronize(e1);
                    cudaEventElapsedTime(&ms[m], e0, e1);
                }
            }
            std::printf("n %d: front old %6.2f us | new %6.2f us | skip %6.2f us | indexer append old %5.2f us | new %5.2f us\n", n,
                        1e3 * ms[0] / iters, 1e3 * ms[1] / iters, 1e3 * ms[4] / iters, 1e3 * ms[2] / iters, 1e3 * ms[3] / iters);
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
        }
    }
    cudaStreamDestroy(side);
    cudaStreamDestroy(cs);
}
}  // namespace

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 500;
    for (int shape = 0; shape < q4::kShapeCount; ++shape) run_shape(shape, iters);
    std::printf("%s\n", g_fail ? "qsa_front_parity: FAIL" : "qsa_front_parity: OK (bitwise)");
    return g_fail ? 1 : 0;
}
