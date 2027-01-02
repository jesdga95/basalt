// tests/models/qwen4exp/kernels/qsa_verify_attn_parity.cpp - the tensor-core verify attention (INT8 and NVFP4 pools, 8 query
// heads per KV head, Qwen4-35B-A3B's shape): every row of a window, solo (qsa_dec_attn) or segmented (qsa_dec_attn_seg), is
// bit for bit that row run alone (one-row call), for whole-prefix and sparse selections, masked pages and mixed segment
// lengths; and the rows stay close to qsa_decode_attn_batch + native_qsa_gate_apply (FP32; NVFP4's rotated output turned back
// by the FWHT first).  Then a cold microbench line per window shape.
//   qsa_verify_attn_parity [iters]
#include "basalt/models/qwen4exp/kernels/native_qsa.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "nvfp4_oracle.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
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
uint16_t f16(float x) { __half h = __float2half(x); uint16_t b; std::memcpy(&b, &h, 2); return b; }
}  // namespace

int main(int argc, char** argv) {
    namespace q4 = basalt::models::qwen4exp;
    q4::active_shape_index_ref() = q4::kA3bShape;
    k::QsaShapes s;
    s.n_head = q4::kA3b.heads; s.n_head_kv = 2; s.head_dim = 256; s.n_rot = 64; s.idx_n_head = 4;
    s.idx_dim = q4::kA3b.idx_dim; s.idx_block = 4; s.idx_top_k = 2048; s.page_size = 4;
    const int iters = argc > 1 ? std::atoi(argv[1]) : 20;
    const int MAXC = 8192, NS = 32, P = (int) s.page_size, PAGES = MAXC / P, NKV = 2, HD = 256, NH = (int) s.n_head;
    const int MAXR = k::kQsaSegMaxRows;
    const size_t ROWS = (size_t) PAGES * NKV * P, Q8ROW = (size_t) NH * HD / 32 * 36;
    const int cap = (int) k::qsa_selection_capacity(s);
    const size_t sf = k::qsa_decode_attn_scratch_floats(cap, s);
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.002f, 0.05f);

  for (const int mode : {1, 6}) {   // INT8, NVFP4
    const bool fp4 = mode == 6;
    std::printf("-- %s pools\n", fp4 ? "NVFP4" : "INT8");
    // slots: random pools, permuted page tables with a few masked pages
    std::vector<k::QsaSegSlot> hs(NS);
    std::vector<k::QsaAttnPools> pools(NS);
    {
        std::vector<int8_t> c(ROWS * HD);
        std::vector<uint16_t> sc(ROWS * HD / 64);
        std::vector<k::block_q4_0> b4(ROWS * HD / k::QK4_0);
        std::vector<int32_t> tb(PAGES);
        for (int i = 0; i < NS; ++i) {
            for (int w = 0; w < 2; ++w) {
                if (fp4) {   // a rotated row's values look Gaussian; a few large ones stretch their group's scale
                    float x[32];
                    for (auto& blk : b4) {
                        for (auto& v : x) v = nd(rng) * (rng() % 16 == 0 ? 4.0f : 1.0f);
                        nvfp4::block_from_values(x, blk);
                    }
                    auto* d4 = dalloc<k::block_q4_0>(b4.size());
                    up(d4, b4);
                    (w ? hs[i].v_q4 : hs[i].k_q4) = reinterpret_cast<uint8_t*>(d4);
                    hs[i].kv_fp4 = true;
                    continue;
                }
                for (auto& v : c) v = (int8_t) ((int) (rng() % 255) - 127);
                for (auto& v : sc) v = f16(ud(rng));
                int8_t* q = dalloc<int8_t>(ROWS * HD);
                uint16_t* d = dalloc<uint16_t>(ROWS * HD / 64);
                up(q, c);
                up(d, sc);
                if (w) { hs[i].v_q = q; hs[i].v_scale = d; } else { hs[i].k_q = q; hs[i].k_scale = d; }
            }
            std::iota(tb.begin(), tb.end(), 0);
            std::shuffle(tb.begin(), tb.end(), rng);
            for (int p = 7 + i; p < PAGES; p += 97) tb[p] = -1;   // streamed-out pages: masked cells
            hs[i].page_table = dalloc<int32_t>(PAGES);
            up(hs[i].page_table, tb);
            hs[i].max_cells = MAXC;
            pools[i] = hs[i].pools();
        }
    }
    k::QsaSegSlot* d_slots = dalloc<k::QsaSegSlot>(NS);
    up(d_slots, hs);
    k::QsaSeg *d_rows = dalloc<k::QsaSeg>(MAXR), *d_segs = dalloc<k::QsaSeg>(MAXR);
    float* q = dalloc<float>((size_t) MAXR * NH * HD);
    float* qfull = dalloc<float>((size_t) MAXR * NH * 2 * HD);
    int32_t* steps = dalloc<int32_t>((size_t) MAXR * k::kStepCount);
    int32_t* ids = dalloc<int32_t>((size_t) MAXR * cap);
    float* scr = dalloc<float>(sf * MAXR);
    float *attn[3], *gat[3];
    uint8_t* xq[3];
    for (int i = 0; i < 3; ++i) {   // 0 one-row calls, 1 the window's call, 2 the FP32 reference
        attn[i] = dalloc<float>((size_t) MAXR * NH * HD);
        gat[i] = dalloc<float>((size_t) MAXR * NH * HD);
        xq[i] = dalloc<uint8_t>((size_t) MAXR * Q8ROW);
    }
    cudaStream_t cs;
    ck(cudaStreamCreate(&cs), "stream");

    struct Win {
        const char* label;
        std::vector<int> len;   // rows of each segment (its slot = its index)
        int ctx;                // the first row's position, around which each segment starts
        bool seg;               // segmented call (else one solo call over a single segment)
        int sibling = 0;        // last query sees the prefix up to this row and its own KV
    };
    std::vector<Win> wins = {
        {"solo, prefix", {1}, 1500, false},          {"solo, prefix", {7}, 1700, false},
        {"solo, across the width", {6}, 2046, false}, {"solo, sparse", {5}, 4100, false},
        {"solo, prefix", {8}, 1700, false},          {"solo, sparse", {9}, 4100, false},
        {"segments, prefix", {1, 4, 2, 3, 1, 4, 4, 1}, 1800, true},
        {"segments, mixed", {4, 1, 3, 2, 4, 4, 1, 2, 3, 4}, 2040, true},
        {"segments, sparse", {2, 4, 1, 3, 4, 2}, 5000, true},
        {"32 slots x 2", std::vector<int>(32, 2), 1900, true},
        {"4 slots x 8 sparse", std::vector<int>(4, 8), 5000, true},
        {"16 slots x 8 sparse", std::vector<int>(16, 8), 5000, true},
        {"32 slots x 8 sparse", std::vector<int>(32, 8), 5000, true},
    };
    wins.push_back({"solo, split across pages", {8}, 1919, false, 1});
    wins.push_back({"solo, split at tail", {6}, 125, false, 4});
    wins.push_back({"solo, split at width", {3}, 2041, false, 1});
    for (const Win& w : wins) {
        const int nseg = (int) w.len.size();
        std::vector<k::QsaSeg> rows(MAXR), segs(MAXR, k::QsaSeg{-1, 0, 0, 0});
        std::vector<int32_t> st((size_t) MAXR * k::kStepCount), hid((size_t) MAXR * cap, 0);
        std::vector<int> first(nseg), slot_of_row;
        int R = 0;
        for (int j = 0; j < nseg; ++j) {
            first[j] = R;
            segs[j] = {j, R, w.len[j], 0};
            const int p0 = w.ctx + (int) (rng() % 9) - 4;
            for (int t = 0; t < w.len[j]; ++t, ++R) {
                const bool alt = w.sibling && t == w.len[j] - 1;
                const int p = p0 + (alt ? w.sibling : t);
                rows[R] = {j, first[j], w.len[j], 0};
                slot_of_row.push_back(j);
                k::qsa_step_fill(st.data() + R * k::kStepCount, p, s);
                const int wd = st[R * k::kStepCount + k::kStepWidth];
                if (wd == p + 1) {
                    for (int i = 0; i < wd; ++i) hid[(size_t) R * cap + i] = i;
                    if (alt) {
                        st[R * k::kStepCount + k::kStepPos] = p0 + t;
                        hid[(size_t) R * cap + wd - 1] = p0 + t;
                    }
                } else {   // whole blocks drawn at random, the tail block, ascending (the indexer's shape)
                    std::vector<int> b((p + 1) / 4);
                    std::iota(b.begin(), b.end(), 0);
                    std::shuffle(b.begin(), b.end(), rng);
                    std::vector<int> cells;
                    for (int i = 0; i < 512; ++i)
                        for (int c = 0; c < 4; ++c) cells.push_back(b[i] * 4 + c);
                    for (int c = (p + 1) / 4 * 4; c <= p; ++c) cells.push_back(c);
                    std::sort(cells.begin(), cells.end());
                    cells.resize(wd);
                    for (int i = 0; i < wd; ++i) hid[(size_t) R * cap + i] = cells[i];
                }
            }
        }
        up(d_rows, rows);
        up(d_segs, segs);
        // Independent calls use explicit cell IDs for the sibling, including its physical tail.
        auto single = st;
        if (w.sibling) {
            single[(R - 1) * k::kStepCount + k::kStepNKv] = single[(R - 1) * k::kStepCount + k::kStepPos] + 1;
        }
        up(steps, single);
        up(ids, hid);
        {
            std::vector<float> h((size_t) R * NH * HD), g((size_t) R * NH * 2 * HD);
            for (auto& v : h) v = nd(rng) * 1.5f;
            for (auto& v : g) v = nd(rng);
            up(q, h);
            up(qfull, g);
        }
        auto row_args = [&](int r) { return std::make_tuple(q + (size_t) r * NH * HD, ids + (size_t) r * cap, steps + r * k::kStepCount); };
        // every row alone
        for (int r = 0; r < R; ++r) {
            auto [qr, ir, sr] = row_args(r);
            k::qsa_dec_attn(qr, pools[slot_of_row[r]], ir, sr, cap, s, scr + sf * r, attn[0] + (size_t) r * NH * HD, 1, cs,
                            qfull + (size_t) r * NH * 2 * HD, gat[0] + (size_t) r * NH * HD, xq[0] + r * Q8ROW, nullptr, fp4);
            k::qsa_decode_attn_batch(qr, pools[slot_of_row[r]], ir, sr, cap, s, scr + sf * r, attn[2] + (size_t) r * NH * HD, 1, cs);
            if (fp4) k::fwht256_inplace_cuda(attn[2] + (size_t) r * NH * HD, NH, cs);   // H o back to o
            k::native_qsa_gate_apply(attn[2] + (size_t) r * NH * HD, qfull + (size_t) r * NH * 2 * HD, gat[2] + (size_t) r * NH * HD,
                                     NH, HD, cs);
        }
        if (w.sibling) {
            ck(cudaStreamSynchronize(cs), "sibling reference");
            up(steps, st);
        }
        // the window
        auto window = [&] {
            if (w.seg) {
                const k::QsaSegTable t{d_slots, d_rows, d_segs, R, R};
                k::qsa_dec_attn_seg(q, t, mode, ids, steps, cap, s, scr, attn[1], R, cs, qfull, gat[1], xq[1], fp4);
            } else {
                k::qsa_dec_attn(q, pools[0], ids, steps, cap, s, scr, attn[1], R, cs, qfull, gat[1], xq[1], nullptr, fp4);
            }
        };
        // Solo attention can inherit arbitrary logits from the preceding window.
        if (!w.seg) ck(cudaMemsetAsync(scr, 0xff, sf * R * sizeof(float), cs), "poison attention scratch");
        window();
        ck(cudaStreamSynchronize(cs), "window");
        const size_t n = (size_t) R * NH * HD;
        const auto a0 = down(attn[0], n), a1 = down(attn[1], n), a2 = down(attn[2], n);
        const auto g0 = down(gat[0], n), g1 = down(gat[1], n), g2 = down(gat[2], n);
        const auto x0 = down(xq[0], (size_t) R * Q8ROW), x1 = down(xq[1], (size_t) R * Q8ROW);
        size_t bad = std::memcmp(x0.data(), x1.data(), x0.size()) != 0;
        double e2 = 0, r2 = 0, emax = 0;
        bool finite = true;
        for (size_t i = 0; i < n; ++i) {
            bad += std::memcmp(&a0[i], &a1[i], 4) != 0 || std::memcmp(&g0[i], &g1[i], 4) != 0;
            finite = finite && std::isfinite(g1[i]);
            const double d = (double) g1[i] - g2[i];
            e2 += d * d;
            r2 += (double) g2[i] * g2[i];
            emax = std::max(emax, std::fabs(d));
        }
        const double rel = std::sqrt(e2 / std::max(r2, 1e-30));
        const bool ok = bad == 0 && finite && rel < 2e-3;
        if (!ok) ++g_fail;
        std::printf("%-24s %2d seg %2d rows ctx %4d: %s, vs FP32 rel %.2e max %.2e  %s\n", w.label, nseg, R, w.ctx,
                    bad ? "MISMATCH vs one-row calls" : "rows bitwise", rel, emax, ok ? "ok" : "FAIL");
        if (iters > 0) {   // cold: the L2 flushed before each call
            static unsigned char* flush = dalloc<unsigned char>((size_t) 128 << 20);
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            double tot = 0;
            for (int it = 0; it < iters; ++it) {
                cudaMemsetAsync(flush, it & 255, (size_t) 128 << 20, cs);
                cudaEventRecord(e0, cs);
                window();
                cudaEventRecord(e1, cs);
                cudaEventSynchronize(e1);
                float ms;
                cudaEventElapsedTime(&ms, e0, e1);
                tot += ms;
            }
            std::printf("    %.1f us a call (cold)\n", 1e3 * tot / iters);
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
        }
    }
  }
    std::printf("%s\n", g_fail ? "qsa_verify_attn_parity: FAIL" : "qsa_verify_attn_parity: OK");
    return g_fail ? 1 : 0;
}
