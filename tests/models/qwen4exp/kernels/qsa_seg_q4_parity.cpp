// tests/models/qwen4exp/kernels/qsa_seg_q4_parity.cpp - qsa_decode_attn_seg_q4, the segment launcher of the rotated
// 4-bit pools (Q4_0 and NVFP4, kv_q4.hpp), against qsa_decode_attn_batch run once per segment, bitwise: rows of
// several sequences at once, each with its own page table and its own q4 cells (no rotation in the test: both sides
// read the same stored cells, so the comparison is between the two launchers), segment order shuffled against slot
// order, for S in {1,2,5,8} segments of 1..4 rows each.
//   qsa_seg_q4_parity [iters]
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace k = basalt::kernels;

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

// one case's segments: slot order shuffled, own pool, own row span
struct Seg {
    int slot = 0, first = 0, len = 0, cells = 0;
};
}  // namespace

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 20;
    k::QsaShapes s = k::qsa_real_shapes();
    s.page_size = 64;
    const int H = (int) s.n_head_kv, D = (int) s.head_dim, QH = (int) s.n_head, P = (int) s.page_size;
    const size_t ROW = (size_t) k::kv_q4_bytes_per_head(D);
    std::mt19937 rng(23);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    for (int f = 0; f < 2; ++f) {
        const bool fp4 = f != 0;
        for (int iter = 0; iter < iters; ++iter) {
            for (const int S : {1, 2, 5, 8}) {
                std::vector<int> order(S);
                std::iota(order.begin(), order.end(), 0);
                std::shuffle(order.begin(), order.end(), rng);
                // every slot its own pool: a shuffled page table and q4 cells filled from random normal K/V
                std::vector<int> cells_of(S);
                std::vector<uint8_t*> dk(S), dv(S);
                std::vector<int32_t*> dtb(S);
                for (int sl = 0; sl < S; ++sl) {
                    const int pages = 3 + (int) (rng() % 10);
                    cells_of[sl] = pages * P;
                    const int cells = cells_of[sl];
                    std::vector<int32_t> tb(pages);
                    std::iota(tb.begin(), tb.end(), 0);
                    std::shuffle(tb.begin(), tb.end(), rng);
                    dtb[sl] = dalloc<int32_t>(tb.size());
                    up(dtb[sl], tb);
                    std::vector<float> K((size_t) cells * H * D), V((size_t) cells * H * D);
                    for (auto& x : K) x = nd(rng);
                    for (auto& x : V) x = nd(rng);
                    float *d_K = dalloc<float>(K.size()), *d_V = dalloc<float>(V.size());
                    up(d_K, K);
                    up(d_V, V);
                    dk[sl] = dalloc<uint8_t>((size_t) cells * H * ROW);
                    dv[sl] = dalloc<uint8_t>((size_t) cells * H * ROW);
                    k::kv_append_q4(dk[sl], dv[sl], dtb[sl], 0, cells, d_K, d_V, s, nullptr, nullptr, nullptr, fp4);
                    ck(cudaFree(d_K), "free K");
                    ck(cudaFree(d_V), "free V");
                }
                ck(cudaDeviceSynchronize(), "append sync");

                // the segments: slot order shuffled against the segment order, 1..4 rows each, over their slot's cells
                std::vector<Seg> seg(S);
                int n_q = 0, cap = 0;
                for (int j = 0; j < S; ++j) {
                    seg[j].slot = order[j];
                    seg[j].cells = cells_of[order[j]];
                    seg[j].first = n_q;
                    seg[j].len = std::min(1 + (int) (rng() % 4), k::kQsaSegMaxRows - n_q);
                    n_q += seg[j].len;
                    cap = std::max(cap, seg[j].cells);
                }

                // the per-slot table (the 4-bit fields set, everything else null) and the rows / segments
                std::vector<k::QsaSegSlot> hs(S);
                for (int j = 0; j < S; ++j) {
                    hs[j].k_q4 = dk[j];
                    hs[j].v_q4 = dv[j];
                    hs[j].kv_fp4 = fp4;
                    hs[j].page_table = dtb[j];
                }
                k::QsaSegSlot* d_slots = dalloc<k::QsaSegSlot>(S);
                up(d_slots, hs);
                std::vector<k::QsaSeg> rows(n_q), segs(S);
                for (int j = 0; j < S; ++j) {
                    for (int t = 0; t < seg[j].len; ++t) rows[seg[j].first + t] = {seg[j].slot, seg[j].first, seg[j].len, 0};
                    segs[j] = {seg[j].slot, seg[j].first, seg[j].len, 0};
                }
                k::QsaSeg *d_rows = dalloc<k::QsaSeg>(n_q), *d_segs = dalloc<k::QsaSeg>(S);
                up(d_rows, rows);
                up(d_segs, segs);
                k::QsaSegTable t;
                t.slots = d_slots; t.rows = d_rows; t.segs = d_segs; t.n_rows = n_q; t.n_seg = S;

                // the window's rows: q, the selections padded to the widest segment, the steps
                std::vector<float> q((size_t) n_q * QH * D);
                for (auto& x : q) x = nd(rng);
                float* d_q = dalloc<float>(q.size());
                up(d_q, q);
                std::vector<int32_t> ids((size_t) n_q * cap, 0), steps((size_t) n_q * k::kStepCount, 0);
                for (int j = 0; j < S; ++j) {
                    int32_t st[k::kStepCount];
                    k::qsa_step_fill(st, seg[j].cells - 1, s);
                    st[k::kStepWidth] = seg[j].cells;
                    for (int r = seg[j].first; r < seg[j].first + seg[j].len; ++r) {
                        for (int c = 0; c < seg[j].cells; ++c) ids[(size_t) r * cap + c] = c;
                        std::memcpy(steps.data() + (size_t) r * k::kStepCount, st, sizeof st);
                    }
                }
                int32_t *d_ids = dalloc<int32_t>(ids.size()), *d_steps = dalloc<int32_t>(steps.size());
                up(d_ids, ids);
                up(d_steps, steps);

                const size_t sf = (size_t) k::qsa_decode_attn_scratch_floats(cap, s);
                float *d_scr = dalloc<float>(sf * n_q), *d_scr2 = dalloc<float>(sf * n_q);
                float *d_attn = dalloc<float>((size_t) n_q * QH * D), *d_attn2 = dalloc<float>((size_t) n_q * QH * D);

                // solo: one qsa_decode_attn_batch call per segment, on that segment's slot's pools
                for (int j = 0; j < S; ++j) {
                    const int sl = seg[j].slot;
                    k::QsaAttnPools p;
                    p.k_q4 = dk[sl];
                    p.v_q4 = dv[sl];
                    p.kv_fp4 = fp4;
                    p.page_table = dtb[sl];
                    k::qsa_decode_attn_batch(d_q + (size_t) seg[j].first * QH * D, p, d_ids + (size_t) seg[j].first * cap,
                                             d_steps + (size_t) seg[j].first * k::kStepCount, cap, s, d_scr,
                                             d_attn + (size_t) seg[j].first * QH * D, seg[j].len, nullptr);
                }
                // segment: one call over all rows
                k::qsa_decode_attn_seg_q4(d_q, t, fp4, d_ids, d_steps, cap, s, d_scr2, d_attn2, n_q, nullptr);
                ck(cudaDeviceSynchronize(), "attn sync");

                const std::vector<float> a = down(d_attn, (size_t) n_q * QH * D), b = down(d_attn2, (size_t) n_q * QH * D);
                if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0) {
                    std::printf("fp4 %d S %d rows %d: OK (bitwise)\n", f, S, n_q);
                } else {
                    size_t i = 0;
                    while (i < a.size() && std::memcmp(&a[i], &b[i], sizeof(float)) == 0) ++i;
                    std::printf("fp4 %d S %d rows %d: FAIL at %zu: %g vs %g\n", f, S, n_q, i, a[i], b[i]);
                    g_fail = 1;
                }

                ck(cudaFree(d_q), "free q");
                ck(cudaFree(d_ids), "free ids");
                ck(cudaFree(d_steps), "free steps");
                ck(cudaFree(d_scr), "free scratch");
                ck(cudaFree(d_scr2), "free scratch2");
                ck(cudaFree(d_attn), "free attn");
                ck(cudaFree(d_attn2), "free attn2");
                ck(cudaFree(d_slots), "free slots");
                ck(cudaFree(d_rows), "free rows");
                ck(cudaFree(d_segs), "free segs");
                for (int j = 0; j < S; ++j) {
                    ck(cudaFree(dk[j]), "free k_q4");
                    ck(cudaFree(dv[j]), "free v_q4");
                    ck(cudaFree(dtb[j]), "free table");
                }
            }
        }
    }

    std::printf("%s\n", g_fail ? "qsa_seg_q4_parity: FAILED" : "qsa_seg_q4_parity: OK (bitwise)");
    return g_fail ? 1 : 0;
}
