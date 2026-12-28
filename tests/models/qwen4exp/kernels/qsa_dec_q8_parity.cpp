// tests/models/qwen4exp/kernels/qsa_dec_q8_parity.cpp - bitwise parity and microbench of the exact two-pass INT8-g16
// decode QSA block selector (qsa_dec_q8.hpp) against qsa_block_scores(_seg) + qsa_block_topk.
//   qsa_dec_q8_parity [--selftest | --bench [iters]]
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_q8.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}

template <typename T> struct DevBuf {
    T* p = nullptr;
    explicit DevBuf(size_t n = 0) { reset(n); }
    DevBuf(DevBuf&& o) noexcept : p(o.p) { o.p = nullptr; }
    DevBuf& operator=(DevBuf&& o) noexcept { if (this != &o) { free(); p = o.p; o.p = nullptr; } return *this; }
    ~DevBuf() { free(); }
    void reset(size_t n) { free(); if (n > 0) { ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc"); ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset"); } }
    void free() { if (p) { ck(cudaFree(p), "free"); p = nullptr; } }
    void up(const std::vector<T>& h) const { if (!h.empty()) ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up"); }
    std::vector<T> down(size_t n) const { std::vector<T> h(n); if (n > 0) ck(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "down"); return h; }
    operator T*() const { return p; }
};

const k::QsaShapes S_ = k::qsa_real_shapes();
const int IQ = (int) S_.idx_n_head, ID = (int) S_.idx_dim, R = (int) S_.idx_block;
int g_fail = 0;

void check_ids(const char* label, int nq, int64_t cap, const std::vector<int32_t>& steps,
               const std::vector<int32_t>& got, const std::vector<int32_t>& ref,
               const std::vector<int>& slots = {}) {
    int bad_q = 0;
    for (int i = 0; i < nq; ++i) {
        if (!slots.empty() && slots[(size_t) i] < 0) continue;
        const int w = steps[(size_t) i * k::kStepCount + k::kStepWidth];
        for (int j = 0; j < w; ++j) {
            if (got[(size_t) i * cap + j] != ref[(size_t) i * cap + j]) {
                std::fprintf(stderr, "  MISMATCH %s row %d (n_kv=%d w=%d): first diff at j=%d got=%d ref=%d\n",
                             label, i, steps[(size_t) i * k::kStepCount + k::kStepNKv], w, j,
                             got[(size_t) i * cap + j], ref[(size_t) i * cap + j]);
                ++bad_q;
                break;
            }
        }
    }
    g_fail += bad_q != 0;
    std::printf("%-42s %d/%d rows bitwise  %s\n", label, nq - bad_q, nq, bad_q ? "FAIL" : "ok");
}

double time_us(cudaStream_t st, int iters, char* flush, size_t flush_n, const std::function<void()>& call) {
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "e0"); ck(cudaEventCreate(&e1), "e1");
    double tot = 0.0;
    for (int it = 0; it < iters; ++it) {
        if (flush) ck(cudaMemsetAsync(flush, it, flush_n, st), "flush");
        ck(cudaEventRecord(e0, st), "r0"); call(); ck(cudaEventRecord(e1, st), "r1");
        ck(cudaEventSynchronize(e1), "sync");
        float ms = 0.0f; ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        tot += ms;
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return tot / iters * 1000.0;
}

void fill_keys(std::vector<float>& buf, int64_t n_blocks, int64_t stride, std::mt19937& rng, int pat) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> base(ID);
    for (float& v : base) v = nd(rng);
    for (int64_t b = 0; b < n_blocks; ++b) {
        float* row = buf.data() + (size_t) b * stride;
        if (pat == 0) {
            const float gain = (b < 16 || b + 64 >= n_blocks) ? 4.0f : ((b % 131 == 0) ? 3.2f : (0.6f + 0.8f * ((b * 37) % 100) / 100.0f));
            for (int d = 0; d < ID; ++d) row[d] = gain * (0.45f * base[d] + nd(rng));
        } else if (pat == 1) {
            for (int d = 0; d < ID; ++d) row[d] = std::floor(nd(rng) * 2.0f) * 0.5f;
        } else if (pat == 2) {
            for (int d = 0; d < ID; ++d) row[d] = base[d];
        } else {
            for (int d = 0; d < ID; ++d) row[d] = 0.0f;
        }
    }
}

void run_solo_parity(cudaStream_t st, std::mt19937& rng) {
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, S_), MAXB = 65538, L = 10;
    const int64_t ps_int = (int64_t) ID * L, qs_int = k::kQsaDecQ8RowBytes * L;
    const int max_nq = 16;
    std::normal_distribution<float> nd(0.0f, 1.0f);

    DevBuf<float> d_pooled((size_t) MAXB * ps_int), d_dead(ID), d_q((size_t) max_nq * IQ * ID),
                  d_sc_ref((size_t) max_nq * MAXB), d_sc_q8((size_t) max_nq * MAXB);
    DevBuf<uint8_t> d_q8_base((size_t) (MAXB + k::kQsaDecQ8ChunkBlocks) * qs_int),
                    d_scratch(k::qsa_dec_q8_scratch_bytes(max_nq, MAXB, S_));
    uint8_t* d_q8 = d_q8_base.p + 7 * k::kQsaDecQ8ChunkBlocks * k::kQsaDecQ8RowBytes;
    DevBuf<int32_t> d_synced(1), d_steps((size_t) max_nq * k::kStepCount),
                    d_ids_ref((size_t) max_nq * cap), d_ids_q8((size_t) max_nq * cap);

    std::vector<float> dead(ID);
    for (float& x : dead) x = nd(rng);
    d_dead.up(dead);

    auto compare_solo = [&](const char* label, int nq, int64_t nb, int64_t ps, int64_t qs, int64_t sync_n,
                            const std::vector<float>& q, const std::vector<int32_t>& steps) {
        d_q.up(q); d_steps.up(steps);
        k::qsa_idx_q8_quantize_range(d_pooled, ps, d_q8, qs, 0, sync_n, d_synced, (int32_t) sync_n, st);
        ck(cudaMemsetAsync(d_ids_ref, 0xff, (size_t) nq * cap * 4, st), "zref");
        ck(cudaMemsetAsync(d_ids_q8, 0xff, (size_t) nq * cap * 4, st), "zq8");
        k::qsa_block_scores(d_pooled, ps, d_dead, d_q, d_steps, nq, nb, S_, d_sc_ref, st, -1, true);
        k::qsa_block_topk(d_sc_ref, d_steps, nq, nb, cap, S_, d_ids_ref, st);
        k::qsa_select_dec_q8_solo(d_pooled, ps, d_q8, qs, d_synced, d_dead, d_q, d_steps, nq, nb, cap, S_,
                                  d_sc_q8, d_scratch, d_ids_q8, st);
        ck(cudaStreamSynchronize(st), "sync solo");
        check_ids(label, nq, cap, steps, d_ids_q8.down((size_t) nq * cap), d_ids_ref.down((size_t) nq * cap));
    };

    // 1. Interleaved 10-layer stride across widths 1..12, depths 4K..262K, all n_kv % 4, partial & over-sync.
    std::vector<float> pooled_int((size_t) MAXB * ps_int, 0.0f);
    fill_keys(pooled_int, MAXB, ps_int, rng, 0);
    d_pooled.up(pooled_int);
    struct SoloCase { const char* name; int nq; int64_t pos0; int64_t sync_off; };
    for (const SoloCase& c : std::vector<SoloCase>{
             {"solo nq=1  identity (1024 cells)",      1,   1024,   0},
             {"solo nq=4  short fp32 (16383 cells)",   4,  16383,   0},
             {"solo nq=8  boundary (32764..32771)",    8,  32764,   0},
             {"solo nq=1  64K rem=0 exact sync",       1,  65535,   0},
             {"solo nq=1  64K rem=1 tail sync-50",     1,  65536, -50},
             {"solo nq=2  131K rem=2,3",               2, 131073,  -3},
             {"solo nq=4  196K rem=0..3",              4, 196607, -64},
             {"solo nq=5  262K rem=0..3",              5, 262131, -17},
             {"solo nq=8  262K DFlash2 spec=8",        8, 262131, -31},
             {"solo nq=12 262K multi-row",            12, 262127,  +5},
             {"solo nq=4  131K unsynced (synced=0)",   4, 131075, -999999}}) {
        std::vector<float> q((size_t) c.nq * IQ * ID);
        for (float& x : q) x = nd(rng);
        std::vector<int32_t> steps((size_t) c.nq * k::kStepCount, 0);
        for (int i = 0; i < c.nq; ++i) k::qsa_step_fill(steps.data() + i * k::kStepCount, c.pos0 + i, S_);
        compare_solo(c.name, c.nq, MAXB, ps_int, qs_int, std::clamp<int64_t>(c.pos0 / R + c.sync_off, 0, MAXB - 1), q, steps);
    }

    // 2. Contiguous stride + adversarial patterns (49156 blocks -> activates two-pass above every L2 threshold).
    const int64_t adv_b = 49156;
    const char* pnames[4] = {"adversarial heavy ties", "adversarial all-equal (>1024 fallback)",
                             "adversarial all-zeros", "adversarial NaN/Inf in key & query"};
    std::vector<float> pooled_c((size_t) adv_b * ID, 0.0f);
    for (int pat = 1; pat <= 4; ++pat) {
        fill_keys(pooled_c, adv_b, ID, rng, pat == 4 ? 0 : pat);
        if (pat == 4) {
            pooled_c[(size_t) 1234 * ID + 7] = std::numeric_limits<float>::quiet_NaN();
            pooled_c[(size_t) 15678 * ID + 3] = std::numeric_limits<float>::infinity();
        }
        d_pooled.up(pooled_c);
        const int nq = 4;
        std::vector<float> q((size_t) nq * IQ * ID);
        for (float& x : q) x = pat == 3 ? 0.0f : (pat == 1 ? std::floor(nd(rng) * 2.0f) * 0.5f : nd(rng));
        if (pat == 4) q[IQ * ID + 11] = std::numeric_limits<float>::quiet_NaN();
        std::vector<int32_t> steps((size_t) nq * k::kStepCount, 0);
        for (int i = 0; i < nq; ++i) k::qsa_step_fill(steps.data() + i * k::kStepCount, (adv_b - 2) * R - 1 + i, S_);
        compare_solo(pnames[pat - 1], nq, adv_b, ID, k::kQsaDecQ8RowBytes, adv_b - 2, q, steps);
    }
}

void run_seg_parity(cudaStream_t st, std::mt19937& rng) {
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, S_), L = 10, MAXB = 49154;
    const int NS = 4;
    const int64_t ps_int = (int64_t) ID * L, qs_int = k::kQsaDecQ8RowBytes * L;
    const int64_t slot_pos[NS] = {4095, 32775, 131074, 196605};
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<DevBuf<float>> d_p(NS), d_dd(NS);
    std::vector<DevBuf<uint8_t>> d_q8_base(NS);
    std::vector<DevBuf<int32_t>> d_sync(NS);
    uint8_t* d_q8[NS];
    k::QsaSegSlot sl_h[NS] = {};
    for (int s = 0; s < NS; ++s) {
        const int64_t ps = (s == 2) ? ID : ps_int, qs = (s == 2) ? k::kQsaDecQ8RowBytes : qs_int;
        std::vector<float> ph((size_t) MAXB * ps, 0.0f), dd(ID);
        fill_keys(ph, MAXB, ps, rng, 0);
        for (float& x : dd) x = nd(rng);
        d_p[s].reset((size_t) MAXB * ps); d_dd[s].reset(ID); d_sync[s].reset(1);
        d_q8_base[s].reset((size_t) (MAXB + k::kQsaDecQ8ChunkBlocks) * qs);
        d_q8[s] = (s == 2) ? d_q8_base[s].p : (d_q8_base[s].p + (int64_t) (s + 2) * k::kQsaDecQ8ChunkBlocks * k::kQsaDecQ8RowBytes);
        d_p[s].up(ph); d_dd[s].up(dd);
        const int64_t sn = std::max<int64_t>(0, slot_pos[s] / R - s * 7);
        k::qsa_idx_q8_quantize_range(d_p[s], ps, d_q8[s], qs, 0, sn, d_sync[s], (int32_t) sn, st);
        sl_h[s].pooled = d_p[s]; sl_h[s].dead = d_dd[s]; sl_h[s].pooled_stride = (int32_t) ps;
        // Slot 1 intentionally leaves idx_q8 null to test mixed FP32 + INT8-g16 batch windows.
        sl_h[s].idx_q8 = (s == 1) ? nullptr : d_q8[s];
        sl_h[s].idx_q8_synced = (s == 1) ? nullptr : d_sync[s].p;
        sl_h[s].idx_q8_stride = (int32_t) qs;
    }
    DevBuf<k::QsaSegSlot> d_sl(NS);
    ck(cudaMemcpy(d_sl, sl_h, sizeof sl_h, cudaMemcpyHostToDevice), "slots");

    const std::vector<int> row_slot = {0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 0, -1, -1, -1, -1};
    const int nq = (int) row_slot.size();
    std::vector<k::QsaSeg> rows((size_t) nq);
    std::vector<int32_t> steps((size_t) nq * k::kStepCount, 0);
    std::vector<float> q((size_t) nq * IQ * ID);
    for (float& x : q) x = nd(rng);
    int off_s[NS] = {};
    for (int i = 0; i < nq; ++i) {
        const int s = row_slot[(size_t) i];
        rows[(size_t) i] = {s, 0, nq, 0};
        if (s < 0) steps[(size_t) i * k::kStepCount + k::kStepNBid] = -1;
        else k::qsa_step_fill(steps.data() + i * k::kStepCount, slot_pos[s] + off_s[s]++, S_);
    }
    DevBuf<k::QsaSeg> d_rows(nq); DevBuf<float> d_q(q.size()), d_sc_ref((size_t) nq * MAXB), d_sc_q8((size_t) nq * MAXB);
    DevBuf<int32_t> d_steps(steps.size()), d_ids_ref((size_t) nq * cap), d_ids_q8((size_t) nq * cap);
    DevBuf<uint8_t> d_scratch(k::qsa_dec_q8_scratch_bytes(nq, MAXB, S_));
    d_rows.up(rows); d_q.up(q); d_steps.up(steps);

    k::QsaSegTable tab{d_sl, d_rows, d_rows, nq, NS};
    ck(cudaMemsetAsync(d_ids_ref, 0xff, (size_t) nq * cap * 4, st), "zref");
    ck(cudaMemsetAsync(d_ids_q8, 0xff, (size_t) nq * cap * 4, st), "zq8");
    k::qsa_block_scores_seg(tab, d_q, d_steps, nq, MAXB, S_, d_sc_ref, st, true);
    k::qsa_block_topk(d_sc_ref, d_steps, nq, MAXB, cap, S_, d_ids_ref, st);
    k::qsa_select_dec_q8_seg(tab, d_q, d_steps, nq, MAXB, cap, S_, d_sc_q8, d_scratch, d_ids_q8, st);
    ck(cudaStreamSynchronize(st), "sync seg");
    const std::vector<int32_t> seg_ids_all = d_ids_q8.down((size_t) nq * cap);
    check_ids("seg 24 rows (4 slots, mixed null, -1 pad)", nq, cap, steps, seg_ids_all, d_ids_ref.down((size_t) nq * cap), row_slot);

    // Width & row-position invariance + plain double-precision CPU reference check on slot 3 (196K ctx, two-pass active).
    const int target_row = 13, target_pos = (int) slot_pos[3] + 2;
    const int target_w = steps[(size_t) target_row * k::kStepCount + k::kStepWidth];
    const int32_t* seg_row = seg_ids_all.data() + (size_t) target_row * cap;
    const float* target_q = q.data() + (size_t) target_row * IQ * ID;
    for (auto [wnq, wpos] : std::vector<std::pair<int, int>>{{1, 0}, {4, 2}, {8, 5}}) {
        std::vector<float> qw((size_t) wnq * IQ * ID);
        for (float& x : qw) x = nd(rng);
        std::memcpy(qw.data() + (size_t) wpos * IQ * ID, target_q, (size_t) IQ * ID * sizeof(float));
        std::vector<int32_t> sw((size_t) wnq * k::kStepCount, 0);
        for (int i = 0; i < wnq; ++i) k::qsa_step_fill(sw.data() + i * k::kStepCount, target_pos + (i - wpos), S_);
        d_q.up(qw); d_steps.up(sw);
        ck(cudaMemsetAsync(d_ids_q8, 0xff, (size_t) wnq * cap * 4, st), "zq8 inv");
        k::qsa_select_dec_q8_solo(d_p[3], ps_int, d_q8[3], qs_int, d_sync[3], d_dd[3], d_q, d_steps, wnq, MAXB,
                                  cap, S_, d_sc_q8, d_scratch, d_ids_q8, st);
        ck(cudaStreamSynchronize(st), "sync inv");
        const std::vector<int32_t> got = d_ids_q8.down((size_t) wnq * cap);
        const bool ok = std::memcmp(got.data() + (size_t) wpos * cap, seg_row, (size_t) target_w * sizeof(int32_t)) == 0;
        std::printf("width/pos invariance (nq=%d row=%d vs seg row=13)   %s\n", wnq, wpos, ok ? "ok" : "FAIL");
        if (!ok) ++g_fail;
    }

    const int n_bid = steps[(size_t) target_row * k::kStepCount + k::kStepNBid];
    const int w_tail = steps[(size_t) target_row * k::kStepCount + k::kStepNKv] - n_bid * R;
    const std::vector<float> p3_h = d_p[3].down((size_t) MAXB * ps_int), dd3_h = d_dd[3].down(ID);
    std::vector<std::pair<double, int>> scored((size_t) n_bid + 1);
    for (int b = 0; b <= n_bid; ++b) {
        const float* kb = (b == n_bid) ? dd3_h.data() : (p3_h.data() + (size_t) b * ps_int);
        double sc = 0.0;
        for (int h = 0; h < IQ; ++h) {
            double d = 0.0;
            for (int j = 0; j < ID; ++j) d += (double) kb[j] * (double) target_q[h * ID + j];
            if (d > 0.0) sc += d;
        }
        scored[(size_t) b] = {sc + ((b == n_bid && w_tail != 0) ? 1e9 : 0.0), b};
    }
    std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    std::vector<int32_t> cpu_ids;
    cpu_ids.reserve((size_t) target_w);
    for (const auto& [sc, b] : scored) {
        const int w = b < n_bid ? R : w_tail;
        for (int c = 0; c < w && (int) cpu_ids.size() < target_w; ++c) cpu_ids.push_back(b * R + c);
        if ((int) cpu_ids.size() >= target_w) break;
    }
    std::sort(cpu_ids.begin(), cpu_ids.end());
    int cpu_diff = 0;
    for (int j = 0; j < target_w; ++j) if (cpu_ids[(size_t) j] != seg_row[j]) ++cpu_diff;
    std::printf("double-precision CPU reference (196K slot 3)      %s (diffs=%d)\n", cpu_diff == 0 ? "ok" : "FAIL", cpu_diff);
    if (cpu_diff != 0) ++g_fail;
}

void run_bench(cudaStream_t st, std::mt19937& rng, int iters) {
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, S_), L = 10, max_ctx = 524288, MAXB = max_ctx / R + 2;
    const int64_t ps = (int64_t) ID * L, qs = k::kQsaDecQ8RowBytes * L;
    const size_t flush_n = 256u << 20;
    std::normal_distribution<float> nd(0.0f, 1.0f);

    DevBuf<float> d_p((size_t) MAXB * ps), d_dd(ID), d_q((size_t) 8 * IQ * ID), d_sc((size_t) 8 * MAXB);
    DevBuf<uint8_t> d_q8_base((size_t) (MAXB + k::kQsaDecQ8ChunkBlocks) * qs), d_scratch(k::qsa_dec_q8_scratch_bytes(8, MAXB, S_));
    uint8_t* d_q8 = d_q8_base.p + 5 * k::kQsaDecQ8ChunkBlocks * k::kQsaDecQ8RowBytes;
    DevBuf<int32_t> d_sync(1), d_steps((size_t) 8 * k::kStepCount), d_ids((size_t) 8 * cap);
    DevBuf<char> flush(flush_n);

    std::vector<float> ph((size_t) MAXB * ps, 0.0f), dd(ID), q((size_t) 8 * IQ * ID);
    fill_keys(ph, MAXB, ps, rng, 0);
    for (float& x : dd) x = nd(rng);
    for (float& x : q) x = nd(rng);
    d_p.up(ph); d_dd.up(dd); d_q.up(q);
    k::qsa_idx_q8_quantize_range(d_p, ps, d_q8, qs, 0, MAXB - 2, d_sync, (int32_t) (MAXB - 2), st);
    ck(cudaStreamSynchronize(st), "quant bench");

    std::printf("\n--- Solo cold-L2 microbench (10-layer interleaved stride, %d iters) ---\n", iters);
    for (int64_t ctx : {16384, 65536, 131072, 262144, 524288}) {
        for (int nq : {1, 8}) {
            std::vector<int32_t> steps((size_t) nq * k::kStepCount, 0);
            for (int i = 0; i < nq; ++i) k::qsa_step_fill(steps.data() + i * k::kStepCount, ctx - nq + i, S_);
            d_steps.up(steps);
            const double base_us = time_us(st, iters, flush, flush_n, [&] {
                k::qsa_block_scores(d_p, ps, d_dd, d_q, d_steps, nq, MAXB, S_, d_sc, st, -1, true);
                k::qsa_block_topk(d_sc, d_steps, nq, MAXB, cap, S_, d_ids, st);
            });
            const double q8_us = time_us(st, iters, flush, flush_n, [&] {
                k::qsa_select_dec_q8_solo(d_p, ps, d_q8, qs, d_sync, d_dd, d_q, d_steps, nq, MAXB, cap, S_,
                                          d_sc, d_scratch, d_ids, st);
            });
            int32_t m[16] = {};
            ck(cudaMemcpy(m, d_scratch, sizeof m, cudaMemcpyDeviceToHost), "meta");
            std::printf("ctx=%6lld nq=%d | base=%7.1f us | q8=%7.1f us | speedup=%5.2fx (save %+6.1f us/lay) "
                        "[mode=%d cand=%d unc=%d fb=%d]\n",
                        (long long) ctx, nq, base_us, q8_us, base_us / q8_us, base_us - q8_us, m[6], m[8], m[10], m[11]);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    int iters = 30;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
        else if (std::strcmp(argv[i], "--selftest") == 0) do_bench = false;
        else iters = std::max(1, std::atoi(argv[i]));
    }
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    std::mt19937 rng(42);
    run_solo_parity(st, rng);
    run_seg_parity(st, rng);
    if (do_bench) run_bench(st, rng, iters);
    ck(cudaStreamDestroy(st), "destroy");
    std::printf("qsa_dec_q8_parity: %s\n", g_fail ? "FAIL" : "OK");
    return g_fail ? 1 : 0;
}
