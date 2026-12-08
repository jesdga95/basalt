// tests/models/qwen4exp/kernels/i8_proxy_parity.cpp - the two-stage draft head over the pack's row-scaled int8 head
// (i8_proxy.hpp), the rows of a subset read through a row map.
//   1. w8a8_head_rows over the subset against a CPU reference: the exact int32 dot, then the two float products.
//   2. The 2-bit copy through the map: in two parts (as context rows fill) against at once, and against the copy packed
//      from the gathered rows, bitwise.
//   3. i8_proxy_top1 on planted logits against the exact argmax of the W8A8 head's logits (the host's, and the draft
//      head's sampler on the masked logits): picks that differ, the pick's logit bitwise against w8a8_head_rows's, the
//      probability's error against the exact softmax, a larger copy (n_cap) giving the same bits, and the pick against a
//      CPU double reference on the float activations.
//   4. Cold and warm microbench at the draft head's shape: quantize + i8_proxy_top1 against quantize + w8a8_head_rows +
//      mask + top-prob it replaces.
//   i8_proxy_parity [head rows] [trials]
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/models/qwen4exp/kernels/i8_proxy.hpp"
#include "basalt/models/qwen4exp/kernels/q5k_head.hpp"
#include "basalt/prefill/i8_gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;
namespace i8 = basalt::prefill::i8;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
constexpr int n_in = 2048;

struct Plane {
    std::vector<int8_t> codes;
    std::vector<float> scales;
};
}  // namespace

int main(int argc, char** argv) {
    const int rows = argc > 1 ? std::atoi(argv[1]) : 248320;
    const int trials = argc > 2 ? std::atoi(argv[2]) : 400;
    const int nbase = std::min(rows / 2, 40282), nctx = 512, nsub = nbase + nctx;
    if (!k::i8_proxy_supported(n_in) || k::i8_proxy_supported(2560)) {
        std::printf("i8_proxy_parity: FAIL (supported widths)\n");
        return 1;
    }
    std::mt19937 rng(8);
    std::normal_distribution<float> nd(0.f, 1.f);
    // the head: int8 codes of a rounded Gaussian row, a row scale of a head's size
    Plane h;
    h.codes.resize((size_t) rows * n_in);
    h.scales.resize((size_t) rows);
    for (auto& c : h.codes) c = (int8_t) std::max(-127, std::min(127, (int) std::lrint(nd(rng) * 30.0f)));
    for (auto& v : h.scales) v = std::fabs(nd(rng)) * 2e-4f + 1e-4f;
    const size_t pbytes_head = i8::plane_bytes(rows, n_in);
    void* w = nullptr;
    ck(cudaMalloc(&w, pbytes_head), "w");
    ck(cudaMemcpy(w, h.codes.data(), h.codes.size(), cudaMemcpyHostToDevice), "codes up");
    ck(cudaMemcpy(i8::plane_scales(w, rows, n_in), h.scales.data(), h.scales.size() * 4, cudaMemcpyHostToDevice), "scales up");
    // the subset: distinct rows in shuffled order, the context rows' tail holding no token (id -1) except a few, a few
    // holes among the base rows
    std::vector<int32_t> perm((size_t) rows);
    for (int i = 0; i < rows; ++i) perm[(size_t) i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int32_t> map(perm.begin(), perm.begin() + nsub);
    for (int i = nbase + 37; i < nsub; ++i) map[(size_t) i] = -1;
    for (int i = 0; i < nbase; i += 97) map[(size_t) i] = -1;
    int32_t* d_map = nullptr;
    ck(cudaMalloc(&d_map, map.size() * 4), "map");
    ck(cudaMemcpy(d_map, map.data(), map.size() * 4, cudaMemcpyHostToDevice), "map up");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    float* x = nullptr;
    void* xq = nullptr;
    float* y = nullptr;
    ck(cudaMalloc(&x, (size_t) n_in * 4), "x");
    ck(cudaMalloc(&xq, k::native_q8_1_bytes(n_in, 1)), "xq");
    ck(cudaMalloc(&y, (size_t) nsub * 4), "y");
    std::vector<float> hxf((size_t) n_in);
    int fail = 0;
    // the activation's W8A8 row on the host (the plane w8a8_quantize keeps for xq)
    auto quantize = [&]() -> const void* {
        ck(cudaMemcpy(x, hxf.data(), hxf.size() * 4, cudaMemcpyHostToDevice), "x up");
        k::native_quantize_q8_1(x, xq, n_in, 1, s);
        k::w8a8_quantize(x, xq, n_in, 1, s);
        return k::w8a8_plane(xq, n_in, 1);
    };
    std::vector<int8_t> ha((size_t) n_in);
    float hsa = 0.0f;
    auto fetch_act = [&](const void* act) {
        ck(cudaStreamSynchronize(s), "sync");
        ck(cudaMemcpy(ha.data(), act, ha.size(), cudaMemcpyDeviceToHost), "act");
        ck(cudaMemcpy(&hsa, i8::plane_scales(const_cast<void*>(act), 1, n_in), 4, cudaMemcpyDeviceToHost), "act scale");
    };
    // a row's W8A8 logit on the host: the exact integer dot, then the two products rounded as the kernels round them
    auto ref_logit = [&](int32_t r) {
        long long sum = 0;
        const int8_t* c = &h.codes[(size_t) r * n_in];
        for (int j = 0; j < n_in; ++j) sum += (long long) c[j] * ha[(size_t) j];
        const float a = (float) sum * hsa;
        return a * h.scales[(size_t) r];
    };

    // 1. w8a8_head_rows against the CPU reference
    {
        int bad = 0;
        std::vector<float> a((size_t) nsub);
        for (int tr = 0; tr < 4; ++tr) {
            for (auto& v : hxf) v = nd(rng);
            const void* act = quantize();
            if (act == nullptr) { std::printf("w8a8_plane: none for the quantized row\n"); return 1; }
            k::w8a8_head_rows(w, n_in, rows, d_map, nsub, xq, 1, y, s);
            fetch_act(act);
            ck(cudaMemcpy(a.data(), y, a.size() * 4, cudaMemcpyDeviceToHost), "y");
            for (int i = 0; i < nsub; ++i) {
                const float r = ref_logit(std::max(map[(size_t) i], 0));
                bad += std::memcmp(&r, &a[(size_t) i], 4) != 0;
            }
        }
        std::printf("w8a8_head_rows by map, %d rows: %s against the CPU's exact sum and products (%d differ)\n", nsub,
                    bad ? "FAIL" : "bitwise", bad);
        if (bad) fail = 1;
    }
    // 2. the 2-bit copy
    const size_t pbytes = k::i8_proxy_bytes(n_in, nsub), sbytes = k::i8_proxy_scratch_bytes(nsub);
    void *pa = nullptr, *pb = nullptr, *scratch = nullptr;
    ck(cudaMalloc(&pa, pbytes), "pa");
    ck(cudaMalloc(&pb, pbytes), "pb");
    ck(cudaMalloc(&scratch, sbytes), "scratch");
    ck(cudaMemset(scratch, 0, sbytes), "scratch0");
    {
        ck(cudaMemset(pa, 0, pbytes), "pa0");
        ck(cudaMemset(pb, 0, pbytes), "pb0");
        k::i8_proxy_pack(w, n_in, rows, d_map, 0, nbase, pa, nsub, s);
        k::i8_proxy_pack(w, n_in, rows, d_map, nbase, nctx, pa, nsub, s);
        k::i8_proxy_pack(w, n_in, rows, d_map, 0, nsub, pb, nsub, s);
        // the gathered rows as their own plane, packed in place (a hole stays a hole)
        void* wg = nullptr;
        int32_t* d_id = nullptr;
        ck(cudaMalloc(&wg, i8::plane_bytes(nsub, n_in)), "wg");
        std::vector<int8_t> gc((size_t) nsub * n_in, 0);
        std::vector<float> gs((size_t) nsub, 0.0f);
        std::vector<int32_t> ident((size_t) nsub);
        for (int i = 0; i < nsub; ++i) {
            ident[(size_t) i] = map[(size_t) i] < 0 ? -1 : i;
            if (map[(size_t) i] < 0) continue;
            std::memcpy(&gc[(size_t) i * n_in], &h.codes[(size_t) map[(size_t) i] * n_in], n_in);
            gs[(size_t) i] = h.scales[(size_t) map[(size_t) i]];
        }
        ck(cudaMemcpy(wg, gc.data(), gc.size(), cudaMemcpyHostToDevice), "wg up");
        ck(cudaMemcpy(i8::plane_scales(wg, nsub, n_in), gs.data(), gs.size() * 4, cudaMemcpyHostToDevice), "wg scales");
        ck(cudaMalloc(&d_id, ident.size() * 4), "ident");
        ck(cudaMemcpy(d_id, ident.data(), ident.size() * 4, cudaMemcpyHostToDevice), "ident up");
        void* pc = nullptr;
        ck(cudaMalloc(&pc, pbytes), "pc");
        ck(cudaMemset(pc, 0, pbytes), "pc0");
        k::i8_proxy_pack(wg, n_in, nsub, d_id, 0, nsub, pc, nsub, s);
        ck(cudaStreamSynchronize(s), "pack");
        std::vector<uint8_t> h_a(pbytes), h_b(pbytes), h_c(pbytes);
        ck(cudaMemcpy(h_a.data(), pa, pbytes, cudaMemcpyDeviceToHost), "pa");
        ck(cudaMemcpy(h_b.data(), pb, pbytes, cudaMemcpyDeviceToHost), "pb");
        ck(cudaMemcpy(h_c.data(), pc, pbytes, cudaMemcpyDeviceToHost), "pc");
        const bool eq2 = std::memcmp(h_a.data(), h_b.data(), pbytes) == 0;
        const bool eqg = std::memcmp(h_b.data(), h_c.data(), pbytes) == 0;
        std::printf("2-bit copy by row map (%.1f MB for %d rows): in two parts against at once %s; against the gathered "
                    "rows %s\n", (double) pbytes / 1e6, nsub, eq2 ? "bitwise" : "DIFFERS", eqg ? "bitwise" : "DIFFERS");
        if (!eq2 || !eqg) fail = 1;
        cudaFree(pc);
        cudaFree(wg);
        cudaFree(d_id);
    }
    // 3. the two-stage argmax on planted logits: noise plus two rows' directions (the pick and a runner-up 0..4.5 units
    // behind it), scaled so the planted logits stand well above a spread of about 3.  By construction a rescored row's
    // logit is its W8A8 logit, so the pick is the W8A8 argmax whenever that row is rescored; a pick that differs must
    // carry its own exact logit, below the argmax's (the argmax row was outside the rescored set).  Anything else is a
    // bug.  Rescoring windows: kI8ProxyDelta (asserted, and a larger copy giving the same bits), and others reported.
    const float deltas[] = {k::kI8ProxyDelta, 5.0f, 12.0f, 1e30f};   // 1e30: every candidate (the 64 best)
    constexpr int nd_ = 4;
    int *d_id = nullptr, *r_id = nullptr;
    float *d_p = nullptr, *r_p = nullptr, *d_lg = nullptr;
    ck(cudaMalloc(&d_id, 64), "id"); ck(cudaMalloc(&d_p, 64), "p"); ck(cudaMalloc(&d_lg, 64), "lg");
    ck(cudaMalloc(&r_id, 16), "rid"); ck(cudaMalloc(&r_p, 16), "rp");
    const int64_t cap2 = nsub + 1000;   // a larger copy: rows past nsub hold no token
    void *pw = nullptr, *scratch2 = nullptr;
    int32_t* d_map2 = nullptr;
    ck(cudaMalloc(&pw, k::i8_proxy_bytes(n_in, cap2)), "pw");
    ck(cudaMalloc(&scratch2, k::i8_proxy_scratch_bytes(cap2)), "scratch2");
    ck(cudaMemset(pw, 0, k::i8_proxy_bytes(n_in, cap2)), "pw0");
    {
        std::vector<int32_t> m2 = map;
        m2.resize((size_t) cap2, -1);
        ck(cudaMalloc(&d_map2, m2.size() * 4), "map2");
        ck(cudaMemcpy(d_map2, m2.data(), m2.size() * 4, cudaMemcpyHostToDevice), "map2 up");
        k::i8_proxy_pack(w, n_in, rows, d_map2, 0, cap2, pw, cap2, s);
    }
    std::vector<int32_t> row_of((size_t) rows, -1);   // token -> subset row
    for (int i = 0; i < nsub; ++i)
        if (map[(size_t) i] >= 0) row_of[(size_t) map[(size_t) i]] = i;
    {
        for (auto& v : hxf) v = nd(rng);
        quantize();
        k::w8a8_head_rows(w, n_in, rows, d_map, nsub, xq, 1, y, s);
        std::vector<float> l0((size_t) nsub);
        ck(cudaStreamSynchronize(s), "sync");
        ck(cudaMemcpy(l0.data(), y, l0.size() * 4, cudaMemcpyDeviceToHost), "l0");
        double m1 = 0, m2 = 0;
        for (float v : l0) { m1 += v; m2 += (double) v * v; }
        const double sd = std::sqrt(m2 / nsub - (m1 / nsub) * (m1 / nsub));
        const float xs = (float) (3.0 / sd);
        std::vector<float> a((size_t) nsub);
        int miss[nd_] = {}, bug[nd_] = {}, n_rel[nd_] = {};
        double max_rel[nd_] = {}, sum_rel[nd_] = {}, sum_bias[nd_] = {};
        int miss_smp = 0, miss_cpu = 0, ties = 0, bad_cap = 0, shown = 0;
        for (int tr = 0; tr < trials; ++tr) {
            for (auto& v : hxf) v = 0.8f * xs * nd(rng);
            const int gap = (int) (rng() % 5);
            for (int pl = 0; pl < 2; ++pl) {
                int r;
                do { r = (int) (rng() % (unsigned) nsub); } while (map[(size_t) r] < 0);
                const int8_t* c = &h.codes[(size_t) map[(size_t) r] * n_in];
                const double sw = h.scales[(size_t) map[(size_t) r]];
                double nn = 0;
                for (int j = 0; j < n_in; ++j) nn += (double) c[j] * c[j] * sw * sw;
                const double alpha = (pl == 0 ? 20.0 : 20.0 - gap - 0.5 * (rng() % 2)) / nn;
                for (int j = 0; j < n_in; ++j) hxf[(size_t) j] += (float) (alpha * c[j] * sw);
            }
            const void* act = quantize();
            for (int d = 0; d < nd_; ++d)
                k::i8_proxy_top1(pb, w, n_in, rows, xq, act, nsub, nsub, d_map, d_id + d, d_p + d, scratch, s, d_lg + d,
                                 deltas[d]);
            k::i8_proxy_top1(pw, w, n_in, rows, xq, act, nsub, cap2, d_map2, d_id + nd_, d_p + nd_, scratch2, s,
                             d_lg + nd_);
            // the head it replaces: every row, holes masked, the draft head's sampler
            k::w8a8_head_rows(w, n_in, rows, d_map, nsub, xq, 1, y, s);
            k::q5k_head_mask_unmapped(y, d_map, nsub, s);
            k::sample_greedy_top_prob(y, 1, nsub, d_map, r_id, r_p, s);
            fetch_act(act);
            ck(cudaMemcpy(a.data(), y, a.size() * 4, cudaMemcpyDeviceToHost), "a");
            int best = -1;
            for (int i = 0; i < nsub; ++i)
                if (map[(size_t) i] >= 0 && (best < 0 || a[(size_t) i] > a[(size_t) best])) best = i;
            double sum = 0;
            for (int i = 0; i < nsub; ++i)
                if (map[(size_t) i] >= 0) sum += std::exp((double) a[(size_t) i] - (double) a[(size_t) best]);
            // the CPU double reference on the float activations, over the near-best rows
            int cbest = -1;
            double cv = -1e300, second = -1e300;
            for (int i = 0; i < nsub; ++i) {
                if (map[(size_t) i] < 0 || a[(size_t) i] < a[(size_t) best] - 1.0f) continue;
                const int8_t* c = &h.codes[(size_t) map[(size_t) i] * n_in];
                double ref = 0;
                for (int j = 0; j < n_in; ++j) ref += (double) c[j] * hxf[(size_t) j];
                ref *= h.scales[(size_t) map[(size_t) i]];
                if (ref > cv) { second = cv; cv = ref; cbest = i; }
                else second = std::max(second, ref);
            }
            ties += cv - second < 1e-3;
            int id[nd_ + 1], rid;
            float p[nd_ + 1], lg[nd_ + 1], rp;
            ck(cudaMemcpy(id, d_id, sizeof id, cudaMemcpyDeviceToHost), "id");
            ck(cudaMemcpy(p, d_p, sizeof p, cudaMemcpyDeviceToHost), "p");
            ck(cudaMemcpy(lg, d_lg, sizeof lg, cudaMemcpyDeviceToHost), "lg");
            ck(cudaMemcpy(&rid, r_id, 4, cudaMemcpyDeviceToHost), "rid");
            ck(cudaMemcpy(&rp, r_p, 4, cudaMemcpyDeviceToHost), "rp");
            miss_smp += rid != map[(size_t) best];
            miss_cpu += cbest >= 0 && id[0] != map[(size_t) cbest];
            for (int d = 0; d < nd_; ++d) {
                const int ip = id[d] >= 0 && id[d] < rows ? row_of[(size_t) id[d]] : -1;
                if (ip < 0 || std::memcmp(&lg[d], &a[(size_t) ip], 4) != 0 || a[(size_t) ip] > a[(size_t) best]) {
                    ++bug[d];   // a hole, a pick without its exact logit, or one above the argmax
                    continue;
                }
                if (ip != best) {
                    ++miss[d];
                    if (d == 0 && shown++ < 8)
                        std::printf("  miss (window %.0f): the argmax row's logit %.3f, the pick's %.3f (%.3f behind), "
                                    "outside the rescored set\n", deltas[d], a[(size_t) best], a[(size_t) ip],
                                    a[(size_t) best] - a[(size_t) ip]);
                    continue;
                }
                const double rel = (double) p[d] * sum - 1.0;
                max_rel[d] = std::max(max_rel[d], std::fabs(rel));
                sum_rel[d] += std::fabs(rel);
                sum_bias[d] += rel;
                ++n_rel[d];
            }
            bad_cap += id[0] != id[nd_] || std::memcmp(&p[0], &p[nd_], 4) != 0 || std::memcmp(&lg[0], &lg[nd_], 4) != 0;
        }
        std::printf("two-stage argmax, %d trials over %d rows: the W8A8 head's sampler against its argmax %d differ; near-ties "
                    "%d; a larger copy %s (%d differ)\n", trials, nsub, miss_smp, ties, bad_cap ? "DIFFERS" : "bitwise", bad_cap);
        for (int d = 0; d < nd_; ++d)
            std::printf("  window %-6.3g: picks differing from the W8A8 argmax %d (%.2f%%, each with its own exact logit "
                        "below the argmax's: the argmax row was not rescored); bugs %d; probability rel error to the exact "
                        "softmax: mean %.4f, bias %+.4f, max %.4f%s\n", deltas[d] > 1e29f ? 999.0f : deltas[d], miss[d],
                        100.0 * miss[d] / trials, bug[d], sum_rel[d] / std::max(1, n_rel[d]),
                        sum_bias[d] / std::max(1, n_rel[d]), max_rel[d], d == 0 ? " (the default)" : "");
        std::printf("  from the CPU double reference's argmax (window %.0f): %d\n", deltas[0], miss_cpu);
        int bugs = 0;
        for (int d = 0; d < nd_; ++d) bugs += bug[d];
        if (bugs > 0 || miss_smp > 0 || bad_cap > 0 || miss[0] > trials / 100 || max_rel[0] > 0.5) fail = 1;
    }
    // 4. microbench at this shape, cold (L2 flushed) and warm: the two-stage argmax (the default window, and every
    // candidate rescored: 64 rows) against the W8A8 subset head + mask + top-prob, each with its activation's quantize
    {
        void* flush = nullptr;
        ck(cudaMalloc(&flush, 512u << 20), "flush");
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        const int reps = 60;
        for (int cold = 1; cold >= 0; --cold) {
            float tot[3] = {0, 0, 0};
            for (int it = 0; it < reps + 4; ++it)
                for (int v = 0; v < 3; ++v) {
                    if (cold) ck(cudaMemsetAsync(flush, it, 512u << 20, s), "flush");
                    cudaEventRecord(e0, s);
                    k::w8a8_quantize(x, xq, n_in, 1, s);
                    if (v < 2) {
                        k::i8_proxy_top1(pb, w, n_in, rows, xq, k::w8a8_plane(xq, n_in, 1), nsub, nsub, d_map, d_id, d_p,
                                         scratch, s, nullptr, v == 0 ? k::kI8ProxyDelta : 1e30f);
                    } else {
                        k::w8a8_head_rows(w, n_in, rows, d_map, nsub, xq, 1, y, s);
                        k::q5k_head_mask_unmapped(y + nbase, d_map + nbase, nctx, s);
                        k::sample_greedy_top_prob(y, 1, nsub, d_map, r_id, r_p, s);
                    }
                    cudaEventRecord(e1, s);
                    cudaEventSynchronize(e1);
                    float ms;
                    cudaEventElapsedTime(&ms, e0, e1);
                    if (it >= 4) tot[v] += ms;
                }
            const double u0 = 1e3 * tot[0] / reps, u1 = 1e3 * tot[1] / reps, u2 = 1e3 * tot[2] / reps;
            const double mb_px = (double) pbytes / 1e6, mb_ex = (double) nsub * n_in / 1e6;
            std::printf("%s, %d rows: two-stage %.1f us (window %.0f; copy %.1f MB, %.0f GB/s), %.1f us with 64 rows rescored "
                        "| W8A8 rows + mask + top-prob %.1f us (%.1f MB, %.0f GB/s) | %.2fx, %+.1f us\n",
                        cold ? "cold" : "warm", nsub, u0, k::kI8ProxyDelta, mb_px, 1e3 * mb_px / u0, u1, u2, mb_ex,
                        1e3 * mb_ex / u2, u2 / u0, u0 - u2);
        }
        cudaFree(flush);
    }
    std::printf("%s\n", fail ? "i8_proxy_parity: FAIL" : "i8_proxy_parity: OK");
    return fail;
}
