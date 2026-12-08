// tests/models/qwen4exp/kernels/i8_proxy_parity.cpp - the two-stage draft head over the pack's row-scaled int8 head
// (i8_proxy.hpp), the rows of a subset read through a row map.
//   1. w8a8_head_rows over the subset against a CPU reference: the exact int32 dot, then the two float products.
//   2. The 2-bit copy through the map: in two parts (as context rows fill) against at once, and against the copy packed
//      from the gathered rows, bitwise.
//   3. Controlled cases on rows whose 2-bit copy is exact (every weight of the scored group equal, a one-hot activation),
//      the copy packed from one plane and rescored against another, so every approximate and exact score is known on the
//      host: five rows of one tile in the window, more than 64 tied, a mapped hole, approximate scores far above the
//      exact ones (overflow, cancellation), a NaN and a +inf approximate score.  Each checks the rescored rows, the pick,
//      its logit (bitwise) and its probability against the host's softmax.
//   4. i8_proxy_top1 on planted logits against the exact argmax of the W8A8 head's logits (the host's, and the draft
//      head's sampler on the masked logits): the pick must be the best exact logit among the rows it rescored (its logit
//      bitwise w8a8_head_rows's), a pick that differs from the argmax must have left the argmax row out, a larger copy
//      (n_cap) gives the same bits, and the pick against a CPU double reference on the float activations.  On the first
//      trials the host decodes the copy and scores every row itself: the rescored rows must be the window's (to rounding)
//      and the probability the softmax over the listed exact and the others' approximate scores.
//   5. Cold and warm microbench at the draft head's shape: quantize + i8_proxy_top1 against quantize + w8a8_head_rows +
//      mask + top-prob it replaces.
//   i8_proxy_parity [head rows >= 1024] [trials >= 1]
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
constexpr int n_w4 = n_in / 64;   // the copy's uint4 words a row

struct Plane {
    std::vector<int8_t> codes;
    std::vector<float> scales;
};

float h2f(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    float v;
    if (e == 31) v = m ? NAN : INFINITY;
    else if (e == 0) v = std::ldexp((float) m, -24);
    else v = std::ldexp((float) (m | 1024), e - 25);
    return (h & 0x8000u) ? -v : v;
}

// One q8_1 block as the kernels read it: the scale (half), the block's sum (unused), 32 codes.
struct Q81 {
    uint16_t d, sum;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36, "q8_1 block");

// Copy row r's approximate score from the copy's bytes (head_proxy.cuh's layout: per tile of 32 rows and uint4 word w4,
// a lane's four 32-bit words hold groups 2 w4 and 2 w4 + 1, weight 16 c + 4 i + b at bits 8 b + 2 i of word 2 h + c,
// level l standing for (l - 1.5) times the group's half scale), the q8_1 activation as the kernel takes it.  `mag` gets
// the sum of the magnitudes the kernel's float products reach (the scale of its rounding).
double copy_score(const std::vector<uint8_t>& copy, int64_t n_cap, int64_t r, const std::vector<Q81>& xq, double& mag) {
    const uint32_t* wd = reinterpret_cast<const uint32_t*>(copy.data());
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(copy.data() + (size_t) ((n_cap + 31) / 32) * n_w4 * 32 * 16);
    const int64_t tile = r / 32, lane = r % 32;
    double acc = 0;
    mag = 0;
    for (int w4 = 0; w4 < n_w4; ++w4)
        for (int h = 0; h < 2; ++h) {
            const size_t base = ((size_t) tile * n_w4 + w4) * 32 + lane;
            const Q81& b = xq[(size_t) (2 * w4 + h)];
            long long dot = 0, absq = 0;
            for (int l = 0; l < 32; ++l) absq += std::abs((int) b.qs[l]);
            for (int c = 0; c < 2; ++c) {
                const uint32_t v = wd[base * 4 + 2 * h + c];
                for (int i = 0; i < 4; ++i)
                    for (int bb = 0; bb < 4; ++bb) dot += (long long) (2 * (int) ((v >> (8 * bb + 2 * i)) & 3u) - 3) *
                                                          b.qs[16 * c + 4 * i + bb];
            }
            const double sd = (double) h2f(sc[base * 2 + h]) * h2f(b.d);
            acc += sd * 0.5 * (double) dot;
            mag += std::fabs(sd) * 4.5 * (double) absq;
        }
    return acc;
}

// log(sum exp(v)) over v, stable.
double lse(const std::vector<double>& v) {
    double m = -INFINITY;
    for (double x : v) m = std::max(m, x);
    if (m == -INFINITY) return m;
    double s = 0;
    for (double x : v) s += std::exp(x - m);
    return m + std::log(s);
}

// |got - want| within a relative tolerance, or both below a floor.
bool prob_ok(float got, double want, double rel) {
    return std::isfinite(got) && got >= 0.0f && got <= 1.0f && std::fabs((double) got - want) <= rel * want + 1e-30;
}
}  // namespace

int main(int argc, char** argv) {
    const int rows = argc > 1 ? std::atoi(argv[1]) : 248320;
    const int trials = argc > 2 ? std::atoi(argv[2]) : 400;
    if (rows < 1024 || trials < 1) {   // the subset (half the rows, up to the draft base, plus 512) must fit in the head
        std::fprintf(stderr, "usage: i8_proxy_parity [head rows >= 1024] [trials >= 1]\n");
        return 2;
    }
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
    // 3. controlled cases: 128 tokens (four tiles, an identity map); token t's copy is packed from plane A (group 0's 32
    // weights all 1.5/64 * cA[t], the rest 0: four levels hold it exactly) and rescored against plane B (cB[t] at
    // position 0, row scale 1/64); the activation is 127 at position 0 with scale 1 in both forms.  So row t scores
    // 2.9765625 cA[t] approximately and 1.984375 cB[t] exactly, both exact in float.  Rows not named: cA = cB = -120.
    {
        constexpr int cn = 128;
        const size_t cpb = k::i8_proxy_bytes(n_in, cn), csb = k::i8_proxy_scratch_bytes(cn);
        void *ca = nullptr, *cb = nullptr, *cp = nullptr, *cs = nullptr, *cxq = nullptr, *cact = nullptr;
        int32_t *cmap = nullptr, *crows = nullptr, *cid = nullptr;
        float *cprob = nullptr, *clg = nullptr;
        ck(cudaMalloc(&ca, i8::plane_bytes(cn, n_in)), "ca");
        ck(cudaMalloc(&cb, i8::plane_bytes(cn, n_in)), "cb");
        ck(cudaMalloc(&cp, cpb), "cp");
        ck(cudaMalloc(&cs, csb), "cs");
        ck(cudaMalloc(&cxq, k::native_q8_1_bytes(n_in, 1)), "cxq");
        ck(cudaMalloc(&cact, i8::plane_bytes(1, n_in)), "cact");
        ck(cudaMalloc(&cmap, cn * 4), "cmap");
        ck(cudaMalloc(&crows, (k::kI8ProxyMaxRows + 1) * 4), "crows");
        ck(cudaMalloc(&cid, 4), "cid");
        ck(cudaMalloc(&cprob, 4), "cprob");
        ck(cudaMalloc(&clg, 4), "clg");
        if (k::native_q8_1_bytes(n_in, 1) != (size_t) (n_in / 32) * sizeof(Q81)) {
            std::printf("q8_1 row: %zu bytes, not %d blocks of 36\n", k::native_q8_1_bytes(n_in, 1), n_in / 32);
            return 1;
        }
        std::vector<Q81> xb((size_t) n_in / 32);
        std::memset(xb.data(), 0, xb.size() * sizeof(Q81));
        xb[0].d = 0x3c00;   // 1.0
        xb[0].qs[0] = 127;
        ck(cudaMemcpy(cxq, xb.data(), xb.size() * sizeof(Q81), cudaMemcpyHostToDevice), "cxq up");
        std::vector<uint8_t> av(i8::plane_bytes(1, n_in), 0);
        av[0] = 127;
        const float one = 1.0f;
        std::memcpy(av.data() + ((char*) i8::plane_scales(cact, 1, n_in) - (char*) cact), &one, 4);
        ck(cudaMemcpy(cact, av.data(), av.size(), cudaMemcpyHostToDevice), "cact up");
        using Set = std::vector<std::pair<int, int>>;
        auto run = [&](const char* name, const Set& sa, const Set& sb, const std::vector<int>& holes,
                       const std::vector<int>& nan_rows, const std::vector<int>& inf_rows, const std::vector<int>& want,
                       int want_pick) {
            std::vector<int> cA(cn, -120), cB(cn, -120);
            for (auto [r, c] : sa) cA[(size_t) r] = c;
            for (auto [r, c] : sb) cB[(size_t) r] = c;
            Plane A, B;
            A.codes.assign((size_t) cn * n_in, 0);
            B.codes.assign((size_t) cn * n_in, 0);
            A.scales.assign(cn, 1.5f / 64.0f);
            B.scales.assign(cn, 1.0f / 64.0f);
            for (int t = 0; t < cn; ++t) {
                for (int l = 0; l < 32; ++l) A.codes[(size_t) t * n_in + l] = (int8_t) cA[(size_t) t];
                B.codes[(size_t) t * n_in] = (int8_t) cB[(size_t) t];
            }
            ck(cudaMemcpy(ca, A.codes.data(), A.codes.size(), cudaMemcpyHostToDevice), "A");
            ck(cudaMemcpy(i8::plane_scales(ca, cn, n_in), A.scales.data(), cn * 4, cudaMemcpyHostToDevice), "A s");
            ck(cudaMemcpy(cb, B.codes.data(), B.codes.size(), cudaMemcpyHostToDevice), "B");
            ck(cudaMemcpy(i8::plane_scales(cb, cn, n_in), B.scales.data(), cn * 4, cudaMemcpyHostToDevice), "B s");
            std::vector<int32_t> cm(cn);
            for (int t = 0; t < cn; ++t) cm[(size_t) t] = t;
            ck(cudaMemcpy(cmap, cm.data(), cn * 4, cudaMemcpyHostToDevice), "cmap up");
            ck(cudaMemset(cp, 0, cpb), "cp0");
            k::i8_proxy_pack(ca, n_in, cn, cmap, 0, cn, cp, cn, s);
            ck(cudaStreamSynchronize(s), "cpack");
            // group 0's half scale of a row, set by hand (the copy's layout: copy_score)
            auto set_scale = [&](int r, uint16_t hv) {
                const size_t off = (size_t) (cn / 32) * n_w4 * 32 * 16 + (((size_t) (r / 32) * n_w4) * 32 + r % 32) * 2 * 2;
                ck(cudaMemcpy((char*) cp + off, &hv, 2, cudaMemcpyHostToDevice), "scale");
            };
            for (int r : nan_rows) set_scale(r, 0x7e00);
            for (int r : inf_rows) set_scale(r, 0x7c00);
            for (int r : holes) cm[(size_t) r] = -1;
            ck(cudaMemcpy(cmap, cm.data(), cn * 4, cudaMemcpyHostToDevice), "holes");
            const bool took = k::i8_proxy_top1(cp, cb, n_in, cn, cxq, cact, cn, cn, cmap, cid, cprob, cs, s, clg,
                                               k::kI8ProxyDelta, crows);
            ck(cudaStreamSynchronize(s), "case");
            int32_t hid = -1, hr[k::kI8ProxyMaxRows + 1] = {};
            float hp = -1.0f, hl = 0.0f;
            ck(cudaMemcpy(&hid, cid, 4, cudaMemcpyDeviceToHost), "cid");
            ck(cudaMemcpy(&hp, cprob, 4, cudaMemcpyDeviceToHost), "cprob");
            ck(cudaMemcpy(&hl, clg, 4, cudaMemcpyDeviceToHost), "clg");
            ck(cudaMemcpy(hr, crows, sizeof hr, cudaMemcpyDeviceToHost), "crows");
            auto exact = [&](int r) { return (float) (127 * cB[(size_t) r]) * 1.0f * (1.0f / 64.0f); };
            std::vector<double> terms;
            std::vector<char> in(cn, 0);
            for (int r : want) in[(size_t) r] = 1;
            for (int r = 0; r < cn; ++r) {
                if (cm[(size_t) r] < 0 || std::find(nan_rows.begin(), nan_rows.end(), r) != nan_rows.end()) continue;
                terms.push_back(in[(size_t) r] ? (double) exact(r) : 2.9765625 * cA[(size_t) r]);
            }
            const double pref = std::exp((double) exact(want_pick) - lse(terms));
            const float lw = exact(want_pick);
            const bool rows_ok = hr[0] == (int) want.size() && std::equal(want.begin(), want.end(), hr + 1);
            const bool ok = took && rows_ok && hid == want_pick && std::memcmp(&hl, &lw, 4) == 0 && prob_ok(hp, pref, 1e-4);
            std::printf("  %-44s rescored %d rows%s, pick %d (want %d), logit %.4f (want %.4f), probability %.6g (host "
                        "%.6g): %s\n", name, hr[0], rows_ok ? " as expected" : " NOT the expected ones", hid, want_pick,
                        hl, lw, hp, pref, ok ? "ok" : "FAIL");
            if (!ok) fail = 1;
        };
        std::printf("controlled cases (approximate 2.977 cA, exact 1.984 cB, window %.0f):\n", k::kI8ProxyDelta);
        run("five rows of one tile in the window", {{32, 100}, {33, 100}, {34, 99}, {35, 99}, {36, 98}},
            {{32, 10}, {33, 20}, {34, 30}, {35, 40}, {36, 50}}, {}, {}, {}, {32, 33, 34, 35, 36}, 36);
        {
            Set sa, sb;
            std::vector<int> want;
            for (int r = 0; r < 100; ++r) { sa.push_back({r, 50}); sb.push_back({r, r == 10 ? 60 : r == 70 ? 100 : 0}); }
            for (int r = 0; r < 64; ++r) want.push_back(r);
            run("100 rows tied: the 64 lowest rescored", sa, sb, {}, {}, {}, want, 10);
        }
        run("the approximate best a mapped hole", {{5, 127}, {6, 120}, {7, 118}}, {{5, 127}, {6, 15}, {7, 20}}, {5}, {},
            {}, {6, 7}, 7);
        {
            Set sa = {{40, 127}}, sb = {{40, -127}};
            for (int r = 41; r <= 50; ++r) { sa.push_back({r, 100}); sb.push_back({r, 0}); }
            run("approximate 630 above exact (overflow)", sa, sb, {}, {}, {}, {40}, 40);
        }
        run("approximate 21 above exact (cancellation)", {{40, 47}, {41, 40}}, {{40, 60}, {41, 0}}, {}, {}, {}, {40}, 40);
        run("NaN approximate score in a tile's lane 0", {{64, 127}, {65, 100}, {66, 100}, {67, 99}, {68, 99}, {69, 98}},
            {{64, 127}, {65, 25}, {66, 20}, {67, 15}, {68, 10}, {69, 5}}, {}, {64}, {}, {65, 66, 67, 68, 69}, 65);
        run("+inf approximate score", {{96, 50}, {97, 127}}, {{96, 20}, {97, 127}}, {}, {}, {96}, {96}, 96);
        const bool bad_delta = k::i8_proxy_top1(cp, cb, n_in, cn, cxq, cact, cn, cn, cmap, cid, cprob, cs, s, clg, -1.0f) ||
                               k::i8_proxy_top1(cp, cb, n_in, cn, cxq, cact, cn, cn, cmap, cid, cprob, cs, s, clg, NAN);
        std::printf("  a negative or NaN window: %s\n", bad_delta ? "TAKEN (FAIL)" : "refused");
        if (bad_delta) fail = 1;
        for (void* q : {ca, cb, cp, cs, cxq, cact, (void*) cmap, (void*) crows, (void*) cid, (void*) cprob, (void*) clg})
            cudaFree(q);
    }
    // 4. the two-stage argmax on planted logits: noise plus two rows' directions (the pick and a runner-up 0..4.5 units
    // behind it), scaled so the planted logits stand well above a spread of about 3.  The pick must be the best W8A8
    // logit among the rows it lists as rescored (the lower row on a tie), with that logit's bits; a pick that differs
    // from the argmax must have left the argmax row out (a miss).  Anything else is a bug.  Rescoring windows:
    // kI8ProxyDelta (asserted, and a larger copy giving the same bits and rows), and others reported.  On the first kDec
    // trials the host scores every row from the copy's bytes: the listed rows must be the window's, up to the float
    // rounding of the scores, and the probability the softmax of the listed rows' exact and the others' approximate
    // scores.
    const float deltas[] = {k::kI8ProxyDelta, 5.0f, 12.0f, 1e30f};   // 1e30: every row in the window (the 64 best rescored)
    constexpr int nd_ = 4;
    constexpr int kRows = k::kI8ProxyMaxRows + 1;
    int *d_id = nullptr, *r_id = nullptr, *d_rows = nullptr;
    float *d_p = nullptr, *r_p = nullptr, *d_lg = nullptr;
    ck(cudaMalloc(&d_id, 64), "id"); ck(cudaMalloc(&d_p, 64), "p"); ck(cudaMalloc(&d_lg, 64), "lg");
    ck(cudaMalloc(&d_rows, (nd_ + 1) * kRows * 4), "rows");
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
        const int kDec = std::min(trials, 8);
        int bad_set = 0, n_hyb = 0, n_listed = 0;
        double max_hyb = 0;
        std::vector<uint8_t> hcopy(pbytes);
        ck(cudaMemcpy(hcopy.data(), pb, pbytes, cudaMemcpyDeviceToHost), "copy");
        std::vector<Q81> hx((size_t) n_in / 32);
        std::vector<double> ap((size_t) nsub), mg((size_t) nsub);
        std::vector<int32_t> hrows((size_t) (nd_ + 1) * kRows);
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
                                 deltas[d], d_rows + d * kRows);
            k::i8_proxy_top1(pw, w, n_in, rows, xq, act, nsub, cap2, d_map2, d_id + nd_, d_p + nd_, scratch2, s,
                             d_lg + nd_, k::kI8ProxyDelta, d_rows + nd_ * kRows);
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
            ck(cudaMemcpy(hrows.data(), d_rows, hrows.size() * 4, cudaMemcpyDeviceToHost), "rows");
            miss_smp += rid != map[(size_t) best];
            miss_cpu += cbest >= 0 && id[0] != map[(size_t) cbest];
            for (int d = 0; d < nd_; ++d) {
                const int32_t* L = &hrows[(size_t) d * kRows];
                const int nl = L[0];
                bool lbad = nl < 1 || nl > k::kI8ProxyMaxRows, in_best = false;
                int lbest = -1;   // the best logit among the listed rows, the lower row on a tie (rows ascend)
                for (int j = 1; !lbad && j <= nl; ++j) {
                    const int r = L[j];
                    if (r < 0 || r >= nsub || map[(size_t) r] < 0 || (j > 1 && r <= L[j - 1])) { lbad = true; break; }
                    in_best |= r == best;
                    if (lbest < 0 || a[(size_t) r] > a[(size_t) lbest]) lbest = r;
                }
                if (d == 0) n_listed += nl;
                const int ip = id[d] >= 0 && id[d] < rows ? row_of[(size_t) id[d]] : -1;
                if (lbad || ip != lbest || std::memcmp(&lg[d], &a[(size_t) ip], 4) != 0 || (in_best && ip != best)) {
                    ++bug[d];   // a bad list, a pick that is not the listed rows' best or lacks its logit, a listed argmax lost
                    continue;
                }
                if (d == 0 && tr < kDec) {   // the host's own approximate scores, from the copy's bytes
                    ck(cudaMemcpy(hx.data(), xq, hx.size() * sizeof(Q81), cudaMemcpyDeviceToHost), "xq");
                    double m = -INFINITY, mm = 0;
                    for (int i = 0; i < nsub; ++i) {
                        ap[(size_t) i] = map[(size_t) i] < 0 ? -INFINITY : copy_score(hcopy, nsub, i, hx, mg[(size_t) i]);
                        if (ap[(size_t) i] > m) { m = ap[(size_t) i]; mm = mg[(size_t) i]; }
                    }
                    std::vector<char> in((size_t) nsub, 0);
                    double lo = INFINITY;
                    for (int j = 1; j <= nl; ++j) { in[(size_t) L[j]] = 1; lo = std::min(lo, ap[(size_t) L[j]]); }
                    const double thr = m - deltas[0];
                    std::vector<double> terms;
                    for (int i = 0; i < nsub; ++i) {
                        if (map[(size_t) i] < 0) continue;
                        const double tol = 1e-6 * (mg[(size_t) i] + mm) + 1e-6;   // the kernel's float rounding
                        const double v = ap[(size_t) i];
                        if (in[(size_t) i] && v < thr - tol) ++bad_set;   // listed, outside the window
                        if (!in[(size_t) i] && v > thr + tol && !(nl == k::kI8ProxyMaxRows && v <= lo + tol)) ++bad_set;
                        terms.push_back(in[(size_t) i] ? (double) a[(size_t) i] : v);
                    }
                    const double pref = std::exp((double) a[(size_t) ip] - lse(terms));
                    max_hyb = std::max(max_hyb, std::fabs((double) p[0] - pref) / pref);
                    ++n_hyb;
                }
                if (ip != best) {
                    ++miss[d];
                    if (d == 0 && shown++ < 8)
                        std::printf("  miss (window %.0f): the argmax row's logit %.3f, the pick's %.3f (%.3f behind), "
                                    "outside the %d rescored rows\n", deltas[d], a[(size_t) best], a[(size_t) ip],
                                    a[(size_t) best] - a[(size_t) ip], nl);
                    continue;
                }
                const double rel = (double) p[d] * sum - 1.0;
                max_rel[d] = std::max(max_rel[d], std::fabs(rel));
                sum_rel[d] += std::fabs(rel);
                sum_bias[d] += rel;
                ++n_rel[d];
            }
            bad_cap += id[0] != id[nd_] || std::memcmp(&p[0], &p[nd_], 4) != 0 || std::memcmp(&lg[0], &lg[nd_], 4) != 0 ||
                       std::memcmp(&hrows[0], &hrows[(size_t) nd_ * kRows], (size_t) (hrows[0] + 1) * 4) != 0;
        }
        std::printf("two-stage argmax, %d trials over %d rows: the W8A8 head's sampler against its argmax %d differ; near-ties "
                    "%d; a larger copy %s (%d differ)\n", trials, nsub, miss_smp, ties, bad_cap ? "DIFFERS" : "bitwise", bad_cap);
        for (int d = 0; d < nd_; ++d)
            std::printf("  window %-6.3g: picks differing from the W8A8 argmax %d (%.2f%%, each the best of its rescored rows, "
                        "the argmax not among them); bugs %d; probability rel error to the exact softmax: mean %.4f, bias "
                        "%+.4f, max %.4f%s\n", deltas[d] > 1e29f ? 999.0f : deltas[d], miss[d],
                        100.0 * miss[d] / trials, bug[d], sum_rel[d] / std::max(1, n_rel[d]),
                        sum_bias[d] / std::max(1, n_rel[d]), max_rel[d], d == 0 ? " (the default)" : "");
        std::printf("  from the CPU double reference's argmax (window %.0f): %d\n", deltas[0], miss_cpu);
        std::printf("  window %.0f, %d trials scored on the host from the copy: rows rescored %.1f a trial on average; "
                    "against the window %s (%d rows off); probability against the hybrid softmax: max rel error %.2e\n",
                    deltas[0], n_hyb, (double) n_listed / trials, bad_set ? "DIFFER" : "match", bad_set, max_hyb);
        int bugs = 0;
        for (int d = 0; d < nd_; ++d) bugs += bug[d];
        if (bugs > 0 || miss_smp > 0 || bad_cap > 0 || miss[0] > trials / 100 || max_rel[0] > 0.5 || bad_set > 0 ||
            n_hyb == 0 || max_hyb > 1e-2)
            fail = 1;
    }
    // 5. microbench at this shape, cold (L2 flushed) and warm: the two-stage argmax (the default window, and every row in
    // the window: the 64 best of all rows rescored) against the W8A8 subset head + mask + top-prob, each with its activation's quantize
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
            std::printf("%s, %d rows: two-stage %.1f us (window %.0f; copy %.1f MB, %.0f GB/s), %.1f us with every row in "
                        "the window (64 rescored) | W8A8 rows + mask + top-prob %.1f us (%.1f MB, %.0f GB/s) | %.2fx, "
                        "%+.1f us\n",
                        cold ? "cold" : "warm", nsub, u0, k::kI8ProxyDelta, mb_px, 1e3 * mb_px / u0, u1, u2, mb_ex,
                        1e3 * mb_ex / u2, u2 / u0, u0 - u2);
        }
        cudaFree(flush);
    }
    std::printf("%s\n", fail ? "i8_proxy_parity: FAIL" : "i8_proxy_parity: OK");
    return fail;
}
