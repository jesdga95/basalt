// src/models/inkling2/kernels/kernels_parity_batch.cpp - the kernels parity test's checks of a batch window, the
// multi-row window attention across a chunk boundary, the router's selection and plan, the L2 fill, and the
// projection bench that runs on request.
#include "kernels_parity_common.hpp"

#include "basalt/core/device_copy.hpp"
#include "../cpu_expert_drain.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/expert_rows.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/platform/clock.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

using namespace basalt::models::inkling2;
namespace bk = basalt::kernels;

namespace inkling2_kernels_parity_detail {

// A batch window (several conversations' rows in one call, docs/architecture/batching.md) against each conversation's own call:
// the attention's q8_1 output, caches and rings, post_attn's outputs and rings, bitwise. Three segments
// of 3, 1 and 2 rows (one at position 1, one past the window ring's wrap), over a window ring and a full cache, fp16 and E4M3.
void test_batch_window() {
    struct Seg { int p0, T; };
    const Seg segs[3] = {{300, 3}, {1, 1}, {2900, 2}};
    const int S = 3, R = 6, row0[S + 1] = {0, 3, 4, 6};
    Segments sg;
    sg.at.n = S;
    for (int i = 0; i <= S; ++i) sg.at.row0[i] = row0[i];
    std::vector<int> pos(R);
    for (int i = 0; i < S; ++i)
        for (int t = 0; t < segs[i].T; ++t) pos[row0[i] + t] = segs[i].p0 + t;
    int* dpos = dev(pos);
    const size_t q8_row = (size_t) kHeads * kHeadDim / 32 * 36;
    for (const Kv kv : kAllKv)
        for (bool window : {true, false}) {
            const int64_t cap = window ? kExtent + 8 : 4096;
            const size_t kvb = (size_t) kKvHeads * cap * kv_bytes(kv), ringb = (size_t) kConvRing * 1024;
            std::vector<std::vector<uint8_t>> kc(S), vc(S);
            std::vector<std::vector<float>> kr(S), vr(S);
            for (int i = 0; i < S; ++i) {
                kc[i] = kv_rows(kv, (size_t) kKvHeads * cap, 0.6f);
                vc[i] = kv_rows(kv, (size_t) kKvHeads * cap, 1.0f);
                kr[i] = randn(ringb, 2.0f);
                vr[i] = randn(ringb, 0.6f);
            }
            const std::vector<float> y = randn((size_t) R * kProj, 1.5f);
            const std::vector<float> tk = randn(1024 * kConv, 0.3f), tv = randn(1024 * kConv, 0.3f);
            const std::vector<float> qs = randn(kHeads * kHeadDim, 0.2f, 1.f), rsc = randn(kHeads * kRel, 0.2f, 1.f);
            const std::vector<float> table = randn((size_t) kRel * kExtent, 0.3f);
            float* dy = dev(y);
            const auto prep_of = [&](int r0, int rows, const int* p) {
                AttnPrep a;
                a.yq = dy + (size_t) r0 * kProj; a.yk = a.yq + kProjQ; a.yv = a.yq + kProjQ + kProjKV; a.ldq = a.ldk = a.ldv = kProj;
                a.pos = p; a.full = !window; a.k_conv = dev(tk); a.v_conv = dev(tv); a.q_scale = dev(qs); a.r_scale = dev(rsc);
                a.cap = cap;
                kv_set(kv, a);
                a.q = zeros<float>((size_t) rows * kHeads * kHeadDim); a.r = zeros<float>((size_t) rows * kHeads * kRel);
                a.sink = zeros<float>((size_t) rows * kHeads);
                return a;
            };
            const auto args_of = [&](const AttnPrep& p, int rows) {
                AttnArgs a;
                a.q = p.q; a.r = p.r; a.sink = p.sink; a.rel_table = dev(table); a.pos = p.pos; a.k_cache = p.k_cache; a.v_cache = p.v_cache;
                a.cap = cap;
                kv_set(kv, a);
                a.window = window ? kExtent : 0; a.gate = p.yq + kOffGate; a.gate_ld = kProj;
                a.q8 = zeros<uint8_t>((size_t) rows * q8_row);
                return a;
            };
            const auto keys_of = [&](int64_t last) {
                int64_t mk = 1024;
                while (mk < last + 1) mk <<= 1;
                return window ? (int64_t) kExtent : mk;
            };
            // each conversation alone (its own call: the fused kernel for these rows), then all of them in one call
            std::vector<AttnPrep> ps(S);
            std::vector<AttnArgs> as(S);
            for (int i = 0; i < S; ++i) {
                ps[i] = prep_of(row0[i], segs[i].T, dpos + row0[i]);
                ps[i].k_ring = dev(kr[i]); ps[i].v_ring = dev(vr[i]); ps[i].k_cache = dev(kc[i]); ps[i].v_cache = dev(vc[i]);
                as[i] = args_of(ps[i], segs[i].T);
                const int64_t mk = keys_of(segs[i].p0 + segs[i].T - 1);
                attention_window(ps[i], as[i], segs[i].T, mk, zeros<uint8_t>(attention_decode_scratch(segs[i].T, mk)), nullptr);
            }
            AttnPrep pb = prep_of(0, R, dpos);
            pb.seg = sg;
            for (int i = 0; i < S; ++i) {
                SegCaches& c = pb.seg.c[i];
                c.k = dev(kc[i]); c.v = dev(vc[i]); c.k_ring = dev(kr[i]); c.v_ring = dev(vr[i]);
            }
            pb.k_cache = pb.seg.c[0].k; pb.v_cache = pb.seg.c[0].v; pb.k_ring = pb.seg.c[0].k_ring; pb.v_ring = pb.seg.c[0].v_ring;
            AttnArgs ab = args_of(pb, R);
            ab.seg = pb.seg;
            const int64_t mkb = keys_of(2901);
            attention_window(pb, ab, R, mkb, zeros<uint8_t>(attention_decode_scratch(R, mkb)), nullptr);
            cudaDeviceSynchronize();
            bool same = true;
            const std::vector<uint8_t> q8b = host((uint8_t*) ab.q8, (size_t) R * q8_row);
            for (int i = 0; i < S; ++i) {
                const std::vector<uint8_t> q8s = host((uint8_t*) as[i].q8, (size_t) segs[i].T * q8_row);
                same = same && !std::memcmp(q8s.data(), q8b.data() + (size_t) row0[i] * q8_row, q8s.size()) &&
                       host((uint8_t*) ps[i].k_cache, kvb) == host((uint8_t*) pb.seg.c[i].k, kvb) &&
                       host((uint8_t*) ps[i].v_cache, kvb) == host((uint8_t*) pb.seg.c[i].v, kvb) &&
                       host(ps[i].k_ring, ringb) == host(pb.seg.c[i].k_ring, ringb) && host(ps[i].v_ring, ringb) == host(pb.seg.c[i].v_ring, ringb);
            }
            char tag[96];
            std::snprintf(tag, sizeof tag, "batch window: attention (%s%s)", window ? "window" : "full", kv_tag(kv));
            std::printf("%-46s %s\n", tag, same ? "bitwise = each conversation alone" : "FAIL");
            failures += !same;
            print_hash("q8_1 output", q8b);
        }
    // post_attn: each conversation's ring and its own rows before it
    const int nb = 2;
    const std::vector<float> o = randn((size_t) R * E, 0.4f), taps = randn((size_t) E * kConv, 0.3f), hid = randn((size_t) R * E, 1.0f),
                             q = randn(E, 0.05f), w = randn(E, 0.1f, 1.f);
    std::vector<std::vector<float>> blocks(nb), ar(S);
    for (int i = 0; i < nb; ++i) blocks[i] = randn((size_t) R * E, 0.7f + 0.5f * i);
    for (int i = 0; i < S; ++i) {
        ar[i] = randn((size_t) kConvRing * E, 0.4f);
    }
    float *d_o = dev(o), *d_hid = dev(hid);
    std::vector<float*> d_blocks;
    for (auto& b : blocks) d_blocks.push_back(dev(b));
    const auto post_of = [&](int r0, int rows) {
        PostAttn a;
        for (int i = 0; i < nb; ++i) a.blocks[a.n_blocks++] = d_blocks[i] + (size_t) r0 * E;
        a.o = d_o + (size_t) r0 * E; a.pos = dpos + r0; a.taps = dev(taps); a.hid = d_hid + (size_t) r0 * E;
        a.resid = zeros<float>((size_t) rows * E); a.query = dev(q); a.norm = dev(w);
        a.xh = zeros<uint16_t>((size_t) rows * E); a.norm_out = zeros<float>((size_t) rows * E);
        return a;
    };
    std::vector<PostAttn> pa(S);
    for (int i = 0; i < S; ++i) {
        pa[i] = post_of(row0[i], segs[i].T);
        pa[i].ring = dev(ar[i]);
        post_attn(pa[i], segs[i].T, nullptr);
    }
    PostAttn pb = post_of(0, R);
    pb.seg = sg;
    for (int i = 0; i < S; ++i) pb.seg.c[i].a_ring = dev(ar[i]);
    pb.ring = pb.seg.c[0].a_ring;
    post_attn(pb, R, nullptr);
    cudaDeviceSynchronize();
    bool post_same = true;
    const size_t ring_e = (size_t) kConvRing * E;
    const std::vector<float> nb_all = host(pb.norm_out, (size_t) R * E), res_all = host(pb.resid, (size_t) R * E);
    const std::vector<uint16_t> xh_all = host((uint16_t*) pb.xh, (size_t) R * E);
    for (int i = 0; i < S; ++i) {
        const size_t n = (size_t) segs[i].T * E, at = (size_t) row0[i] * E;
        post_same = post_same && !std::memcmp(host(pa[i].norm_out, n).data(), nb_all.data() + at, n * 4) &&
                    !std::memcmp(host(pa[i].resid, n).data(), res_all.data() + at, n * 4) &&
                    !std::memcmp(host((uint16_t*) pa[i].xh, n).data(), xh_all.data() + at, n * 2) &&
                    host(pa[i].ring, ring_e) == host(pb.seg.c[i].a_ring, ring_e);
    }
    std::printf("%-46s %s\n", "batch window: post_attn", post_same ? "bitwise = each conversation alone" : "FAIL");
    failures += !post_same;
}


// Multi-row sliding-window decode across a 64-key chunk boundary at position 2,556..2,563 (where early rows read the tail of
// chunk 23 while later rows advance p_max into chunk 40): parity with CPU double and bitwise identity with single-row decode.
void test_attention_window_boundary() {
    for (const Kv kv : {kF16, kE4M3}) {
        const int R = 8, p0 = 2556, cap = kExtent + 8;
        std::vector<int> pos(R);
        for (int r = 0; r < R; ++r) pos[r] = p0 + r;
        const size_t rows = (size_t) kKvHeads * cap;
        std::vector<uint8_t> kb(rows * kv_bytes(kv), 0), vb(rows * kv_bytes(kv), 0);
        std::vector<double> kd(rows * kHeadDim), vd(rows * kHeadDim);
        const std::vector<float> ksrc = fixed_values(rows * kHeadDim, 0.6f, 0x31c59a7du);
        const std::vector<float> vsrc = fixed_values(rows * kHeadDim, 1.0f, 0x58e27b41u);
        for (size_t i = 0; i < rows; ++i) {
            put_row(kv, &ksrc[i * kHeadDim], &kb[i * kv_bytes(kv)], &kd[i * kHeadDim]);
            put_row(kv, &vsrc[i * kHeadDim], &vb[i * kv_bytes(kv)], &vd[i * kHeadDim]);
        }
        const std::vector<float> q = fixed_values((size_t) R * kHeads * kHeadDim, 0.8f, 0x62d48f19u);
        const std::vector<float> rs = fixed_values((size_t) R * kHeads * kRel, 1.0f, 0x19a35c87u);
        const std::vector<float> sink = fixed_values((size_t) R * kHeads, 2.0f, 0x8b41e623u);
        const std::vector<float> table = fixed_values((size_t) kRel * kExtent, 0.3f, 0x74f0b2d5u);
        void *dk = dev(kb), *dv = dev(vb);
        float *dq = dev(q), *drs = dev(rs), *dsink = dev(sink), *dt = dev(table);
        float* out = zeros<float>((size_t) R * kHeads * kHeadDim);
        int* dpos = dev(pos);
        AttnArgs a;
        a.q = dq; a.r = drs; a.sink = dsink; a.rel_table = dt; a.pos = dpos; a.k_cache = dk; a.v_cache = dv; a.cap = cap;
        kv_set(kv, a);
        a.window = kExtent;
        void* scr = zeros<uint8_t>(attention_decode_scratch(R, kExtent));
        attention_decode(a, R, kExtent, scr, out, nullptr);
        const std::vector<float> got = host(out, (size_t) R * kHeads * kHeadDim);
        std::vector<double> ref(got.size());
        for (int r = 0; r < R; ++r)
            for (int h = 0; h < kHeads; ++h) {
                const int g = h / 3, lo = std::max(0, pos[r] - kExtent + 1);
                std::vector<double> sc;
                double m = sink[(size_t) r * kHeads + h];
                for (int k = lo; k <= pos[r]; ++k) {
                    double d = 0;
                    for (int i = 0; i < kHeadDim; ++i) d += (double) q[((size_t) r * kHeads + h) * kHeadDim + i] * kd[((size_t) (k % cap) * kKvHeads + g) * kHeadDim + i];
                    d *= a.scale;
                    const int dist = pos[r] - k;
                    if (dist < kExtent)
                        for (int i = 0; i < kRel; ++i) d += (double) rs[((size_t) r * kHeads + h) * kRel + i] * table[(size_t) i * kExtent + dist];
                    sc.push_back(d);
                    m = std::max(m, d);
                }
                double den = std::exp(sink[(size_t) r * kHeads + h] - m);
                for (double& sv : sc) den += (sv = std::exp(sv - m));
                for (int i = 0; i < kHeadDim; ++i) {
                    double acc = 0;
                    for (int k = lo; k <= pos[r]; ++k) acc += sc[(size_t) (k - lo)] * vd[((size_t) (k % cap) * kKvHeads + g) * kHeadDim + i];
                    ref[((size_t) r * kHeads + h) * kHeadDim + i] = acc / den;
                }
            }
        char tag[64];
        std::snprintf(tag, sizeof tag, "attention (window boundary, 8 rows%s)", kv_tag(kv));
        report(tag, got, ref, 2e-3);
        float* out1 = zeros<float>((size_t) R * kHeads * kHeadDim);
        for (int r = 0; r < R; ++r) {
            AttnArgs one = a;
            one.q = dq + (size_t) r * kHeads * kHeadDim;
            one.r = drs + (size_t) r * kHeads * kRel;
            one.sink = dsink + (size_t) r * kHeads;
            one.pos = dpos + r;
            attention_decode(one, 1, kExtent, scr, out1 + (size_t) r * kHeads * kHeadDim, nullptr);
        }
        const std::vector<float> solo = host(out1, got.size());
        same_bits("  8-row batch vs each row alone", solo.data(), got.data(), got.size() * 4);
        cudaFree(dk); cudaFree(dv); cudaFree(dq); cudaFree(drs); cudaFree(dsink); cudaFree(dt);
        cudaFree(out); cudaFree(out1); cudaFree(dpos); cudaFree(scr);
    }
}

void test_router_select_plan() {
    std::printf("router_select_plan (rows = 1..%d)\n", kBatchRows);
    constexpr int H = kWidth, NE = 128, K = 8, RMAX = kBatchRows;
    const std::vector<float> x = randn((size_t) RMAX * H, 0.5f), gate = randn((size_t) NE * H, 0.05f), bias = randn(NE, 0.1f);
    std::vector<unsigned long long> table(NE);
    for (int e = 0; e < NE; ++e) table[(size_t) e] = e == 17 ? 0ull : (unsigned long long) (0x100000ull + (uint64_t) e * 4096ull);
    float *dx = dev(x), *dg = dev(gate), *db = dev(bias), *dlog = zeros<float>(RMAX * NE), *dlog1 = zeros<float>(RMAX * NE);
    float *dw_ref = zeros<float>(RMAX * K), *dw_got = zeros<float>(RMAX * K);
    int32_t *di_ref = zeros<int32_t>(RMAX * K), *di_got = zeros<int32_t>(RMAX * K);
    unsigned long long *dt = dev(table), *p_ref = zeros<unsigned long long>(NE), *p_got = zeros<unsigned long long>(NE);
    unsigned long long *rb_ref = zeros<unsigned long long>(kAheadExperts), *rb_got = zeros<unsigned long long>(kAheadExperts);
    int32_t *s_ref = zeros<int32_t>(NE + 2), *s_got = zeros<int32_t>(NE + 2), *ng_ref = zeros<int32_t>(1), *ng_got = zeros<int32_t>(1);
    int32_t *dst_ref = zeros<int32_t>(RMAX * K), *dst_got = zeros<int32_t>(RMAX * K);
    int32_t *tok_ref = zeros<int32_t>(RMAX * K), *tok_got = zeros<int32_t>(RMAX * K);
    int32_t *rn_ref = zeros<int32_t>(1), *rn_got = zeros<int32_t>(1);
    uint32_t *tl_ref = zeros<uint32_t>(NE), *tl_got = zeros<uint32_t>(NE);
    bk::RouterArgs ra;
    ra.n_expert = NE;
    ra.n_embd = H;
    ra.k = K;
    ra.weight_scale = 2.5f;
    ra.gate = bk::RouterGate::Sigmoid;
    for (int r = 0; r < RMAX; ++r) bk::router_logits(dx + (size_t) r * H, dg, 1, ra, dlog1 + (size_t) r * NE, nullptr);
    const std::vector<float> ref_log = host(dlog1, RMAX * NE);
    bool ok = true;
    for (int R : {1, 2, 7, 16, 35, 64, kBatchRows}) {
        bk::router_logits(dx, dg, R, ra, dlog, nullptr);
        const std::vector<float> got_log = host(dlog, R * NE);
        ok = ok && std::memcmp(ref_log.data(), got_log.data(), (size_t) R * NE * 4) == 0;
        cudaMemset(tl_ref, 0, NE * 4);
        cudaMemset(tl_got, 0, NE * 4);
        bk::router_select(dlog1, db, R, ra, di_ref, dw_ref, nullptr);
        bk::moe_plan(di_ref, R, K, NE, dt, p_ref, s_ref, ng_ref, dst_ref, tok_ref, nullptr, tl_ref, rb_ref, rn_ref);
        router_select_plan(dlog, db, R, K, NE, ra.weight_scale, di_got, dw_got, dt, p_got, s_got, ng_got, dst_got, tok_got, nullptr,
                           tl_got, rb_got, rn_got);
        cudaDeviceSynchronize();
        const int g_r = host(ng_ref, 1)[0], g_g = host(ng_got, 1)[0];
        const auto sr = host(s_ref, g_r + 2), sg = host(s_got, g_g + 2);
        const int tot = sr[(size_t) g_r];
        ok = ok && g_r == g_g && sr == sg &&
             host(di_ref, R * K) == host(di_got, R * K) &&
             std::memcmp(host(dw_ref, R * K).data(), host(dw_got, R * K).data(), (size_t) R * K * 4) == 0 &&
             host(p_ref, g_r) == host(p_got, g_g) &&
             host(dst_ref, tot) == host(dst_got, tot) &&
             host(tok_ref, tot) == host(tok_got, tot) &&
             host(tl_ref, NE) == host(tl_got, NE) &&
             host(rb_ref, kAheadExperts) == host(rb_got, kAheadExperts) &&
             host(rn_ref, 1) == host(rn_got, 1);
    }
    std::printf("%-34s %s\n", "  logits + select + plan (1..320)", ok ? "bitwise" : "FAIL");
    failures += !ok;
    cudaFree(dx); cudaFree(dg); cudaFree(db); cudaFree(dlog); cudaFree(dlog1);
    cudaFree(dw_ref); cudaFree(dw_got); cudaFree(di_ref); cudaFree(di_got);
    cudaFree(dt); cudaFree(p_ref); cudaFree(p_got); cudaFree(rb_ref); cudaFree(rb_got);
    cudaFree(s_ref); cudaFree(s_got); cudaFree(ng_ref); cudaFree(ng_got);
    cudaFree(dst_ref); cudaFree(dst_got); cudaFree(tok_ref); cudaFree(tok_got);
    cudaFree(rn_ref); cudaFree(rn_got); cudaFree(tl_ref); cudaFree(tl_got);
}

// l2_fill only reads: the range is unchanged, and the sink holds what the CPU predicts from each thread's fold of its
// words (unchanged unless a fold equals the kernel's constant), for ranges of one to many strides and several grids; and
// a range in which every thread's fold is the constant, so all of them store.
void test_l2_fill() {
    std::printf("l2_fill\n");
    constexpr int kL2OutRows = 2304, kL2OutCols = 3072;   // the output projection: rows x cols
    bool ok = true;
    for (const size_t bytes : {(size_t) 16, (size_t) 4112, (size_t) 1 << 20, (size_t) kProj * (E / 32 * 34),
                               (size_t) kL2OutRows * (kL2OutCols / 32 * 34)}) {
        std::vector<uint32_t> h(bytes / 4);
        for (auto& v : h) v = (uint32_t) rng();
        uint32_t* d = dev(h);
        for (const int blocks : {1, 7, 168}) {
            const uint32_t before = 0x5a5a5a5au;
            uint32_t* sink = dev(std::vector<uint32_t>{before});
            l2_fill(d, bytes, blocks, sink, nullptr);
            const size_t threads = (size_t) blocks * 256, n = bytes / 16;
            uint32_t want = before;
            for (size_t t = 0; t < threads && t < n; ++t) {
                uint32_t acc = 0;
                for (size_t i = t; i < n; i += threads) acc ^= h[4 * i] ^ h[4 * i + 1] ^ h[4 * i + 2] ^ h[4 * i + 3];
                if (acc == 0x9e3779b9u) want = acc;
            }
            ok &= cudaDeviceSynchronize() == cudaSuccess && host(sink, 1)[0] == want && host(d, h.size()) == h;
            cudaFree(sink);
        }
        cudaFree(d);
    }
    std::printf("%-34s %s\n", "  range unchanged, sink as predicted", ok ? "ok" : "FAIL");
    failures += !ok;
    {
        std::vector<uint32_t> h(4 * 256 * 3, 0);   // three records a thread at one block: folds of K, 0, 0
        for (size_t i = 0; i < 256; ++i) h[4 * i] = 0x9e3779b9u;
        uint32_t* d = dev(h);
        uint32_t* sink = dev(std::vector<uint32_t>{0});
        l2_fill(d, h.size() * 4, 1, sink, nullptr);
        const bool all = cudaDeviceSynchronize() == cudaSuccess && host(sink, 1)[0] == 0x9e3779b9u && host(d, h.size()) == h;
        std::printf("%-34s %s\n", "  every thread storing", all ? "ok" : "FAIL");
        failures += !all;
        cudaFree(sink);
        cudaFree(d);
    }
    bool refused = true;
    for (const auto& [bytes, blocks] : {std::pair<uint64_t, int>{0, 1}, {24, 1}, {16, 0}}) {
        try {
            l2_fill(nullptr, bytes, blocks, nullptr, nullptr);
            refused = false;
        } catch (const std::runtime_error&) {
        }
    }
    std::printf("%-34s %s\n", "  empty, unaligned or gridless", refused ? "refused" : "FAIL");
    failures += !refused;
}

// --bench-l2: the input projection a visit starts with (native_q8_planes_mmvq over the [kProj x E] planes) and the output
// projection (the [2304 x 3072] planes) read from DRAM against read from L2. The calls rotate over kMatrices distinct
// matrices, as a window's visits do, so a call's matrix was last read kMatrices - 1 matrices earlier (cold). Warm: the
// same matrix's call just before. Filled: l2_fill of the matrix on the grid decode uses (two blocks a multiprocessor for
// the input projection, one for the output), an idle gap a wait on the CPU pool would give, then the call. Medians of
// per-call times.
void bench_projection_shape(const char* what, int out_rows, int cols, int sm_blocks, std::initializer_list<int> rows_list) {
    constexpr int kMatrices = 48, kRounds = 3, kMaxRows = 8;
    const size_t plane_bytes = (size_t) out_rows * cols + (size_t) out_rows * (cols / 32) * 2;
    const size_t x_bytes = (size_t) kMaxRows * (cols / 32) * 36;
    char* planes = nullptr;
    void* xq = nullptr;
    float* y = nullptr;
    uint32_t* sink = nullptr;
    cudaMalloc(&planes, plane_bytes * kMatrices);
    cudaMalloc(&xq, x_bytes);
    cudaMalloc(&y, (size_t) kMaxRows * out_rows * sizeof(float));
    cudaMalloc(&sink, sizeof(uint32_t));
    cudaMemset(planes, 0x11, plane_bytes * kMatrices);   // codes 17, fp16 scales 0x1111: finite
    cudaMemset(xq, 0x11, x_bytes);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaStream_t s = nullptr;
    cudaStreamCreate(&s);
    const auto timed = [&](auto&& launch) {
        cudaEventRecord(e0, s);
        launch();
        cudaEventRecord(e1, s);
        cudaEventSynchronize(e1);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, e0, e1);
        return 1000. * ms;
    };
    const auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    const auto idle = [&] {
        cudaStreamSynchronize(s);
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    };
    std::printf("projection L2 bench%s: [%d x %d] planes, %.2f MB, rotating over %d matrices (%.0f MB); %d calls a point\n",
                what, out_rows, cols, plane_bytes / 1e6, kMatrices, plane_bytes * kMatrices / 1e6, kMatrices * kRounds);
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    const int blocks = sm_blocks * sms;
    for (const int rows : rows_list) {
        const auto gemv = [&](int m) { bk::native_q8_planes_mmvq(planes + (size_t) m * plane_bytes, xq, y, cols, out_rows, rows, s); };
        std::vector<double> cold, warm, fill, fill_k;
        for (int m = 0; m < kMatrices; ++m) gemv(m);   // every matrix touched once before the first timed round
        for (int r = 0; r < kRounds; ++r)
            for (int m = 0; m < kMatrices; ++m) cold.push_back(timed([&] { gemv(m); }));
        for (int r = 0; r < kRounds; ++r)
            for (int m = 0; m < kMatrices; ++m) {
                gemv(m);
                warm.push_back(timed([&] { gemv(m); }));
            }
        for (int r = 0; r < kRounds; ++r)
            for (int m = 0; m < kMatrices; ++m) {
                fill_k.push_back(timed([&] { l2_fill(planes + (size_t) m * plane_bytes, plane_bytes, blocks, sink, s); }));
                idle();
                fill.push_back(timed([&] { gemv(m); }));
            }
        const double c = median(cold), w = median(warm), f = median(fill), k = median(fill_k);
        std::printf("projection L2 bench%s: T=%d cold %.1f us (%.0f GB/s), warm %.1f us, after l2_fill %.1f us (saving %.1f); "
                    "l2_fill %dx256 %.1f us (%.0f GB/s)\n", what, rows, c, plane_bytes / c / 1e3, w, f, c - f, blocks, k,
                    plane_bytes / k / 1e3);
    }
    cudaStreamDestroy(s);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    for (void* p : {(void*) planes, xq, (void*) y, (void*) sink}) cudaFree(p);
}

void bench_projection_l2() {
    bench_projection_shape("", kProj, E, 2, {1, 2, 3, 4, 5, 6, 8});
    bench_projection_shape(" output [2304 x 3072]", 2304, 3072, 1, {1, 2, 3});
}

}  // namespace inkling2_kernels_parity_detail
