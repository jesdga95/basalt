// src/models/flint/kernels/kernels_parity_experts.cpp - the routed experts of the Flint kernels' parity test: the decode's
// f16 tiles and the prompt's two-term FP4 product against the weights in double, beside the q8_1 kernel, and an entry's
// bits alone against in company.
#include "parity_common.hpp"

#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/expert_rows.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/models/flint/kernels.hpp"
#include "basalt/prefill/moe_fp4.hpp"

using namespace basalt::models::flint;
namespace bk = basalt::kernels;
namespace fp4 = basalt::prefill::fp4;

namespace flint_parity {
namespace {

constexpr int E = 2048, F = 512, NE = 24, K = 6;

struct Blobs {
    bk::NativeExpertLayout L = bk::native_expert_layout(40, 40, E, F);
    size_t stride = (L.bytes + 255) / 256 * 256;
    std::vector<uint8_t> raw;
    std::vector<std::vector<float>> val;   // per expert: gate [F][E], up [F][E], down [E][F]
    float inner = 1.f;
    uint8_t* on_card = nullptr;
    unsigned long long* tab = nullptr;
};

double e2m1(int c) {
    static const double v[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    return c & 8 ? -v[c & 7] : v[c & 7];
}

// Random NVFP4 rows of ggml's blocks (4 scale bytes, 32 code bytes; byte 8 s + j holds values 16 s + j and 16 s + j + 8).
// `inner` divides the inner rows: the up scale by it, the down scale times it.
Blobs make_blobs(std::mt19937& rng, float inner = 1.f) {
    Blobs b;
    b.inner = inner;
    b.raw.assign(b.stride * NE, 0);
    for (int e = 0; e < NE; ++e) {
        uint8_t* at = b.raw.data() + b.stride * (size_t) e;
        const float tail[4] = {0.004f, 0.005f / inner, 0.006f * inner, 0.f};
        std::memcpy(at + b.L.bytes - 16, tail, 16);
        std::vector<float> v;
        const auto rows = [&](size_t off, int n, int cols, float s) {
            uint8_t* p = at + off;
            for (int r = 0; r < n; ++r)
                for (int k = 0; k < cols / 64; ++k, p += 36) {
                    float w[64];
                    for (int g = 0; g < 4; ++g) {
                        p[g] = (uint8_t) (5 * 8 + rng() % 24);
                        const double sub = std::ldexp(1.0 + (p[g] & 7) * 0.125, (p[g] >> 3) - 7);
                        for (int j = 0; j < 8; ++j) {
                            const uint8_t c = (uint8_t) rng();
                            p[4 + 8 * g + j] = c;
                            w[16 * g + j] = (float) (e2m1(c & 15) * sub * s), w[16 * g + j + 8] = (float) (e2m1(c >> 4) * sub * s);
                        }
                    }
                    v.insert(v.end(), w, w + 64);
                }
        };
        rows(0, F, E, tail[0]);
        rows(b.L.up_off, F, E, tail[1]);
        rows(b.L.down_off, E, F, tail[2]);
        b.val.push_back(std::move(v));
    }
    b.on_card = dev(b.raw);
    std::vector<unsigned long long> t(NE);
    for (int e = 0; e < NE; ++e) t[(size_t) e] = (unsigned long long) (b.on_card + b.stride * (size_t) e);
    b.tab = dev(t);
    return b;
}

// An expert's output for one row; `f16` rounds the activations as the decode tiles do.
std::vector<double> reference(const Blobs& b, int e, const float* x, bool f16) {
    const float* w = b.val[(size_t) e].data();
    const auto r16 = [&](double v) { return f16 ? (double) __half2float(__float2half_rn((float) v)) : v; };
    std::vector<double> xx(E), h(F), y(E);
    for (int i = 0; i < E; ++i) xx[(size_t) i] = r16(x[i]);
    for (int r = 0; r < F; ++r) {
        double g = 0, u = 0;
        for (int i = 0; i < E; ++i) g += w[(size_t) r * E + i] * xx[(size_t) i], u += w[(size_t) (F + r) * E + i] * xx[(size_t) i];
        h[(size_t) r] = r16(g / (1.0 + std::exp(-g)) * u);
    }
    for (int r = 0; r < E; ++r)
        for (int i = 0; i < F; ++i) y[(size_t) r] += (double) w[(size_t) 2 * F * E + (size_t) r * F + i] * h[(size_t) i];
    return y;
}

std::vector<int32_t> choices(int rows, std::mt19937& rng) {
    std::vector<int32_t> ids;
    for (int r = 0; r < rows; ++r) {
        std::vector<int32_t> all(NE);
        for (int i = 0; i < NE; ++i) all[(size_t) i] = i;
        std::shuffle(all.begin(), all.end(), rng);
        ids.insert(ids.end(), all.begin(), all.begin() + K);
    }
    return ids;
}

// The experts' f16 input rows of x.
std::vector<uint16_t> f16_rows(const std::vector<float>& x) {
    std::vector<uint16_t> h(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const __half v = __float2half_rn(x[i]);
        std::memcpy(&h[i / E * E + (size_t) bk::xt::xh_pos((int) (i % E))], &v, 2);
    }
    return h;
}

struct Decode {
    std::vector<float> tiles, q8;
};
Decode decode(const Blobs& b, const std::vector<float>& x, const std::vector<int32_t>& ids, int rows, const char* bench = nullptr) {
    const int P = rows * K;
    float *dx = dev(x), *out = dev<float>((size_t) P * E), *out8 = dev<float>((size_t) P * E);
    int32_t *did = dev(ids), *start = dev<int32_t>((size_t) P + 2), *ng = dev<int32_t>(1), *dst = dev<int32_t>(P), *tok = dev<int32_t>(P);
    unsigned long long* ptr = dev<unsigned long long>(P);
    uint16_t *xh = dev(f16_rows(x)), *h = dev<uint16_t>((size_t) P * F);
    uint8_t *xq = dev<uint8_t>((size_t) rows * (E / 32) * 36), *scr = dev<uint8_t>(bk::native_expert_scratch_bytes(P, F));
    bk::moe_plan(did, rows, K, NE, b.tab, ptr, start, ng, dst, tok, nullptr);
    ExpertCall c;
    c.L = b.L, c.ptr = ptr, c.start = start, c.n_groups = ng, c.dst = dst, c.tok = tok, c.pairs = P, c.n_expert = NE;
    c.x = xh, c.h = h, c.out = out;
    const auto tiles = [&] { experts(c, nullptr); };
    const auto q8 = [&] {
        bk::quantize_q8_1_rows(dx, rows, E, xq, nullptr);
        bk::native_expert_grouped(b.L, ptr, start, ng, dst, tok, std::min(P, NE), P, xq, scr, out8, nullptr);
    };
    tiles(), q8();
    Decode d{host(out, (size_t) P * E), host(out8, (size_t) P * E)};
    if (bench) {
        const int groups = host(ng, 1)[0];
        const double mb = (double) groups * (double) b.L.bytes / 1e6;
        for (int turn = 0; turn < 2; ++turn) {   // A B, then B A
            double t[2];
            for (int i = 0; i < 2; ++i) t[i ^ turn] = (i ^ turn) ? time_us(50, q8) : time_us(50, tiles);
            std::printf("  bench %s: f16 tiles %.1f us (%.0f GB/s of weights), q8_1 %.1f us (%.0f GB/s)\n", bench, t[0], mb / t[0] * 1e3, t[1],
                        mb / t[1] * 1e3);
        }
    }
    drop(dx, out, out8, did, start, ng, dst, tok, ptr, xh, h, xq, scr);
    return d;
}

std::vector<float> prompt(const Blobs& b, const std::vector<float>& x, const std::vector<int32_t>& ids, int rows, bool bench) {
    const int P = rows * K;
    float *dx = dev(x), *h = dev<float>((size_t) P * F), *out = dev<float>((size_t) P * E), *gsx = dev<float>(rows);
    float* gsh = dev<float>(fp4::scale_count(P, NE));
    int32_t *did = dev(ids), *bounds = dev<int32_t>(NE + 1), *tiles = dev<int32_t>(NE + 1), *blk = dev<int32_t>(NE + 1);
    int32_t *tok = dev<int32_t>(P), *dst = dev<int32_t>(P), *exp = dev<int32_t>(P);
    uint8_t *scr = dev<uint8_t>(bk::moe_sort_scratch(P, NE)), *ax = dev<uint8_t>(fp4::token_bytes(rows, 2 * E));
    uint8_t* ah = dev<uint8_t>(fp4::a4_bytes(P, 2 * F, NE));
    bk::moe_sort(did, rows, K, NE, scr, bounds, tok, dst, exp, nullptr);
    const auto run = [&] {
        fp4::plan_blocks(bounds, NE, tiles, blk, nullptr);
        fp4::quantize_tokens(dx, rows, E, E, ax, gsx, nullptr, true);
        fp4::Product up;
        up.blobs = b.tab, up.blk_off = blk, up.blocks = fp4::max_blocks(P, NE), up.n = NE, up.w_rows = 2 * F, up.w_cols = E;
        up.a4 = ax, up.gs = gsx, up.bounds = bounds, up.ids = tok, up.tokens = rows, up.swiglu = true, up.tail_off = b.L.bytes - 16;
        up.dst = h, up.ld_dst = F, up.two = true;
        fp4::run(up, nullptr);
        fp4::quantize(h, nullptr, bounds, tiles, NE, ah, gsh, F, F, P, nullptr, true);
        fp4::Product dn = up;
        dn.swiglu = false, dn.ids = nullptr, dn.w_off = b.L.down_off, dn.w_rows = E, dn.w_cols = F;
        dn.a4 = ah, dn.gs = gsh, dn.tile_off = tiles, dn.dst = out, dn.dst_ids = dst, dn.ld_dst = E;
        fp4::run(dn, nullptr);
    };
    run();
    std::vector<float> r = host(out, (size_t) P * E);
    if (bench) {
        const double us = time_us(20, run);
        std::printf("  bench prompt experts, %d rows: %.0f us (%.1f TFLOP/s)\n", rows, us, 2.0 * P * 3.0 * E * F / us / 1e6);
    }
    drop(dx, h, out, gsx, gsh, did, bounds, tiles, blk, tok, dst, exp, scr, ax, ah);
    return r;
}

// Inner rows that pass f16's largest value unless the expert's scales divide them.
void large_inner_rows(std::mt19937& rng) {
    const Blobs b = make_blobs(rng, 1024.f);
    const int rows = 5;
    std::vector<float> x = randv((size_t) rows * E, rng);
    const std::vector<int32_t> ids = choices(rows, rng);
    const auto peak = [&] {
        double m = 0;
        for (int p = 0; p < rows * K; ++p) {
            const float* w = b.val[(size_t) ids[(size_t) p]].data();
            const float* v = &x[(size_t) (p / K) * E];
            for (int r = 0; r < F; ++r) {
                double g = 0, u = 0;
                for (int i = 0; i < E; ++i) g += w[(size_t) r * E + i] * v[i], u += w[(size_t) (F + r) * E + i] * v[i];
                m = std::max(m, std::fabs(g / (1.0 + std::exp(-g)) * u * b.inner));
            }
        }
        return m;
    };
    const float up = (float) std::sqrt(1e7 / peak());
    for (float& v : x) v *= up;
    const double m = peak();
    const Decode d = decode(b, x, ids, rows);
    Err t;
    for (int p = 0; p < rows * K; ++p) {
        const std::vector<double> want = reference(b, ids[(size_t) p], &x[(size_t) (p / K) * E], true);
        for (int i = 0; i < E; ++i) t.add(d.tiles[(size_t) p * E + i], want[(size_t) i]);
    }
    char what[80];
    std::snprintf(what, sizeof what, "experts, inner rows up to %.2g before their division", m);
    expect(what, t, 3e-3);
    failures += m < 65504.0;   // the case must pass f16's range
    drop(b.on_card, b.tab);
}

}  // namespace

void expert_checks(std::mt19937& rng, bool bench) {
    large_inner_rows(rng);
    const Blobs b = make_blobs(rng);
    for (const int rows : {1, 5, 24, 64}) {   // the tiles' small and mid shapes
        const std::vector<float> x = randv((size_t) rows * E, rng);
        const std::vector<int32_t> ids = choices(rows, rng);
        const Decode d = decode(b, x, ids, rows, bench ? (std::to_string(rows) + " rows").c_str() : nullptr);
        Err t, q;
        for (int p = 0; p < rows * K; p += 1 + rows * K / 24) {
            const std::vector<double> want = reference(b, ids[(size_t) p], &x[(size_t) (p / K) * E], true);
            for (int i = 0; i < E; ++i) t.add(d.tiles[(size_t) p * E + i], want[(size_t) i]), q.add(d.q8[(size_t) p * E + i], want[(size_t) i]);
        }
        expect("experts, " + std::to_string(rows) + " rows: f16 tiles against double", t, 3e-3);
        expect("experts, " + std::to_string(rows) + " rows: q8_1 kernel against the same", q, 1e-1);
        const int r = rows / 2;
        const Decode one = decode(b, {x.begin() + r * E, x.begin() + (r + 1) * E}, {ids.begin() + r * K, ids.begin() + (r + 1) * K}, 1);
        expect_same("experts, " + std::to_string(rows) + " rows: a row alone", one.tiles.data(), &d.tiles[(size_t) r * K * E], (size_t) K * E * 4);
    }
    const int rows = bench ? 2048 : 300;
    const std::vector<float> x = randv((size_t) rows * E, rng);
    const std::vector<int32_t> ids = choices(rows, rng);
    const std::vector<float> got = prompt(b, x, ids, rows, bench);
    Err t;
    for (int p = 0; p < rows * K; p += rows * K / 24) {
        const std::vector<double> want = reference(b, ids[(size_t) p], &x[(size_t) (p / K) * E], false);
        for (int i = 0; i < E; ++i) t.add(got[(size_t) p * E + i], want[(size_t) i]);
    }
    expect("prompt experts, " + std::to_string(rows) + " rows: two FP4 terms against double", t, 1e-1);
    const std::vector<float> part = prompt(b, {x.begin(), x.begin() + 70 * E}, {ids.begin(), ids.begin() + 70 * K}, 70, false);
    expect_same("prompt experts: 70 rows alone", part.data(), got.data(), part.size() * 4);
    drop(b.on_card, b.tab);
}

}  // namespace flint_parity
