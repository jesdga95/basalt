// src/models/flint/kernels/kernels_parity.cpp - the Flint kernels against a double-precision reference on the host: the
// preparation, the decode and prompt attention (window ring and full layer, with sinks) and an expert layer's end; a row
// alone against in company; --bench times them.
#include "basalt/models/flint/kernels.hpp"

#include "parity_common.hpp"

#include "basalt/kernels/expert_rows.hpp"

using namespace basalt::models::flint;
using namespace flint_parity;

namespace {

constexpr int H = kHeadDim;
constexpr double kBase = 10000.0;

// One head row normed by w and rotated at `pos`.
std::vector<double> prepared(const float* x, const float* w, bool rope, int64_t pos) {
    double ss = 0;
    for (int i = 0; i < H; ++i) ss += (double) x[i] * x[i];
    const double inv = 1.0 / std::sqrt(ss / H + 1e-6);
    std::vector<double> y(H);
    for (int i = 0; i < H; ++i) y[i] = x[i] * inv * w[i];
    if (!rope) return y;
    std::vector<double> z(H);
    for (int i = 0; i < H / 2; ++i) {
        const double a = (double) pos * std::pow(kBase, -2.0 * i / H), c = std::cos(a), s = std::sin(a);
        z[i] = y[i] * c - y[i + H / 2] * s;
        z[i + H / 2] = y[i + H / 2] * c + y[i] * s;
    }
    return z;
}

// `past` rows go in through attn_prep, then `rows` more; the last `rows` rows' attention, as one prompt chunk and as decode
// windows, against the reference over the same projections.
void attn_case(const char* name, bool window, bool rope, int past, int rows, std::mt19937& rng, bool bench) {
    LayerShape sh{32, 4, rope, window ? 513 : 0};
    const int total = past + rows, G = sh.n_head / sh.n_kv;
    const int64_t cap = window ? 513 + 2048 : 8192, cs = 2 * sh.n_kv * H * 2;
    const std::vector<float> q = randv((size_t) total * 32 * H, rng, 3.f), k = randv((size_t) total * 4 * H, rng, 2.f),
                             v = randv((size_t) total * 4 * H, rng, 1.5f);
    std::vector<float> qn = randv(H, rng, 0.4f), kn = randv(H, rng, 0.4f), sinks = randv(32, rng, 2.f);
    for (float& x : qn) x += 1.5f;
    for (float& x : kn) x += 1.5f;
    std::vector<float> lo(kRopeLoFloats), hi(rope_hi_floats(8192));
    rope_tables(kBase, 8192, lo.data(), hi.data());
    std::vector<int32_t> pos((size_t) total);
    for (int i = 0; i < total; ++i) pos[(size_t) i] = i;
    float *dq = dev(q), *dk = dev(k), *dv = dev(v), *dqn = dev(qn), *dkn = dev(kn), *ds = dev(sinks), *dlo = dev(lo), *dhi = dev(hi);
    int32_t* dpos = dev(pos);
    uint8_t* cells = nullptr;
    cudaMalloc(&cells, (size_t) (cap * cs));
    float *qp = nullptr, *out = nullptr, *scr = nullptr, *scr_out = nullptr;
    uint16_t* act = nullptr;
    cudaMalloc(&qp, (size_t) total * 32 * H * 4);
    cudaMalloc(&out, (size_t) rows * 32 * H * 4);
    cudaMalloc(&scr_out, (size_t) rows * 32 * H * 4);
    cudaMalloc(&act, (size_t) rows * 32 * H * 2);
    cudaMalloc(&scr, attn_scratch_floats(kRows, 32) * 4);
    Prep p;
    p.q_norm = dqn, p.k_norm = dkn, p.rope = {dlo, dhi}, p.sh = sh;
    p.kv.c[0] = {cells, cells + cs / 2, cap, cs};
    const auto prep = [&](int r0, int n) {
        p.q = dq + (size_t) r0 * 32 * H, p.k = dk + (size_t) r0 * 4 * H, p.v = dv + (size_t) r0 * 4 * H;
        p.pos = dpos + r0, p.q_out = qp + (size_t) r0 * 32 * H;
        attn_prep(p, n, nullptr);
    };
    for (int r = 0; r < past; r += 2048) prep(r, std::min(2048, past - r));
    prep(past, rows);
    AttnPrompt ap;
    ap.q = qp + (size_t) past * 32 * H, ap.pos0 = past, ap.sinks = ds, ap.sh = sh, ap.kv = p.kv.c[0], ap.out = out;
    attn_prompt(ap, rows, nullptr);
    for (int r = 0; r < rows; r += kRows) {
        Attn a;
        a.q = qp + (size_t) (past + r) * 32 * H, a.pos = dpos + past + r, a.sinks = ds, a.sh = sh, a.kv = p.kv;
        a.max_keys = window ? 513 : 8192, a.scratch = scr, a.act = act + (size_t) r * 32 * H;
        attn_decode(a, std::min(kRows, rows - r), nullptr);
    }
    const std::vector<float> got_p = host(out, (size_t) rows * 32 * H);
    const std::vector<uint16_t> got_d = host(act, (size_t) rows * 32 * H);
    Err ep, ed;
    std::vector<std::vector<double>> keys((size_t) total * 4);
    for (int t = 0; t < total; ++t)
        for (int h = 0; h < 4; ++h) keys[(size_t) t * 4 + h] = prepared(&k[((size_t) t * 4 + h) * H], kn.data(), rope, t);
    for (int r = 0; r < rows; r += rows > 40 ? 37 : 1)
        for (int h = 0; h < 32; h += 5) {
            const int t = past + r, first = window ? std::max(0, t - 512) : 0;
            const std::vector<double> qq = prepared(&q[((size_t) t * 32 + h) * H], qn.data(), rope, t);
            std::vector<double> s((size_t) (t - first + 1));
            double M = sinks[(size_t) h];
            for (int j = first; j <= t; ++j) {
                double d = 0;
                const std::vector<double>& kk = keys[(size_t) j * 4 + h / G];
                for (int i = 0; i < H; ++i) d += qq[i] * kk[i];
                M = std::max(M, s[(size_t) (j - first)] = d / std::sqrt((double) H));
            }
            double L = std::exp(sinks[(size_t) h] - M);
            std::vector<double> o(H, 0.0);
            for (int j = first; j <= t; ++j) {
                const double w = std::exp(s[(size_t) (j - first)] - M);
                L += w;
                for (int i = 0; i < H; ++i) o[i] += w * v[((size_t) j * 4 + h / G) * H + i];
            }
            for (int i = 0; i < H; ++i) {
                const size_t at = ((size_t) r * 32 + h) * H + i;
                ep.add(got_p[at], o[i] / L);
                ed.add(bf16(got_d[at]), o[i] / L);
            }
        }
    char what[160];
    std::snprintf(what, sizeof what, "%s, %d past, %d rows: prompt", name, past, rows);
    expect(what, ep, 2e-2);
    std::snprintf(what, sizeof what, "%s, %d past, %d rows: decode", name, past, rows);
    expect(what, ed, 3e-2);
    {   // a decode row alone, at another place of its window
        const int r = rows > 1 ? (rows - 1) / kRows * kRows + std::min(kRows, rows - (rows - 1) / kRows * kRows) / 2 : 0;
        Attn a;
        a.q = qp + (size_t) (past + r) * 32 * H, a.pos = dpos + past + r, a.sinks = ds, a.sh = sh, a.kv = p.kv;
        a.max_keys = window ? 513 : 8192, a.scratch = scr, a.act = act;
        attn_decode(a, 1, nullptr);
        const std::vector<uint16_t> one = host(act, (size_t) 32 * H);
        std::snprintf(what, sizeof what, "%s, %d past, %d rows: a decode row alone", name, past, rows);
        expect_same(what, one.data(), &got_d[(size_t) r * 32 * H], one.size() * 2);
        if (rows > 1) {
            ap.out = scr_out;
            attn_prompt(ap, rows / 2, nullptr);
            const std::vector<float> half = host(scr_out, (size_t) (rows / 2) * 32 * H);
            std::snprintf(what, sizeof what, "%s, %d past, %d rows: half the prompt chunk", name, past, rows);
            expect_same(what, half.data(), got_p.data(), half.size() * 4);
        }
        if (bench) {
            const int keys = window ? 513 : past + rows;
            const double gb = 2.0 * keys * 4 * H * 2 / 1e3;   // K and V, KB
            const double u1 = time_us(50, [&] { attn_decode(a, 1, nullptr); }), up = time_us(5, [&] { attn_prompt(ap, rows, nullptr); });
            std::printf("  bench %s, %d keys: a decode row %.1f us (%.0f GB/s of cells), %d prompt rows %.0f us (%.1f TFLOP/s)\n", name, keys, u1,
                        gb / u1, rows, up, 4.0 * rows * keys * 32 * H / up / 1e6);
        }
    }
    for (void* d : {(void*) dq, (void*) dk, (void*) dv, (void*) dqn, (void*) dkn, (void*) ds, (void*) dlo, (void*) dhi, (void*) dpos,
                    (void*) cells, (void*) qp, (void*) out, (void*) act, (void*) scr, (void*) scr_out})
        cudaFree(d);
}

void moe_end_case(std::mt19937& rng) {
    const int E = 2048, rows = 5, k = 6;
    const std::vector<float> x = randv((size_t) rows * E, rng, 4.f), e = randv((size_t) rows * k * E, rng), n = randv(E, rng);
    std::vector<float> w = randv((size_t) rows * k, rng);
    for (float& f : w) f = std::abs(f);
    float *dx = dev(x), *de = dev(e), *dw = dev(w), *dn = dev(n), *xn = dev(x);
    uint16_t* act = nullptr;
    cudaMalloc(&act, (size_t) rows * E * 2);
    MoeEnd m;
    m.x = dx, m.experts = de, m.weights = dw, m.k = k, m.next_w = dn, m.act = act, m.xn = xn;
    moe_end(m, rows, E, nullptr);
    const std::vector<float> gx = host(dx, x.size()), gn = host(xn, x.size());
    const std::vector<uint16_t> ga = host(act, x.size());
    Err ex, en, ea;
    for (int r = 0; r < rows; ++r) {
        std::vector<double> y((size_t) E);
        double ss = 0;
        for (int i = 0; i < E; ++i) {
            y[(size_t) i] = x[(size_t) r * E + i];
            for (int s = 0; s < k; ++s) y[(size_t) i] += (double) w[(size_t) r * k + s] * e[((size_t) r * k + s) * E + i];
            ss += y[(size_t) i] * y[(size_t) i];
        }
        const double inv = 1.0 / std::sqrt(ss / E + 1e-6);
        for (int i = 0; i < E; ++i) {
            const size_t at = (size_t) r * E + i;
            ex.add(gx[at], y[(size_t) i]);
            en.add(gn[at], y[(size_t) i] * inv * n[(size_t) i]);
            ea.add(bf16(ga[at]), y[(size_t) i] * inv * n[(size_t) i]);
        }
    }
    expect("moe_end: residual", ex, 1e-5);
    expect("moe_end: the next normed input, fp32", en, 1e-5);
    expect("moe_end: the next normed input, bf16", ea, 2e-2);
    for (void* d : {(void*) dx, (void*) de, (void*) dw, (void*) dn, (void*) xn, (void*) act}) cudaFree(d);
}

void ffn_input_case(std::mt19937& rng) {
    const int E = 2048, rows = 5;
    const std::vector<float> x = randv((size_t) rows * E, rng, 4.f), n = randv(E, rng);
    float *dx = dev(x), *dn = dev(n), *xn = dev<float>(x.size()), *x1 = dev<float>(x.size());
    uint16_t *act = dev<uint16_t>(x.size()), *xh = dev<uint16_t>(x.size());
    FfnInput f;
    f.x = dx, f.w = dn, f.act = act, f.xn = xn, f.xh = xh;
    ffn_input(f, rows, E, nullptr);
    const std::vector<float> gn = host(xn, x.size());
    const std::vector<uint16_t> ga = host(act, x.size()), gh = host(xh, x.size());
    Err e32, eb, eh;
    for (int r = 0; r < rows; ++r) {
        double ss = 0;
        for (int i = 0; i < E; ++i) ss += (double) x[(size_t) r * E + i] * x[(size_t) r * E + i];
        const double inv = 1.0 / std::sqrt(ss / E + 1e-6);
        for (int i = 0; i < E; ++i) {
            const size_t at = (size_t) r * E + i;
            const double want = x[at] * inv * n[(size_t) i];
            __half h;
            std::memcpy(&h, &gh[(size_t) r * E + basalt::kernels::xt::xh_pos(i)], 2);
            e32.add(gn[at], want), eb.add(bf16(ga[at]), want), eh.add(__half2float(h), want);
        }
    }
    expect("ffn_input: fp32 rows", e32, 1e-5);
    expect("ffn_input: bf16 rows", eb, 2e-2);
    expect("ffn_input: the experts' f16 rows", eh, 2e-3);
    f.x = dx + 3 * E, f.xn = x1;
    ffn_input(f, 1, E, nullptr);
    expect_same("ffn_input: a row alone", host(x1, E).data(), &gn[(size_t) 3 * E], (size_t) E * 4);
    drop(dx, dn, xn, x1, act, xh);
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    std::mt19937 rng(7);
    attn_case("full layer", false, false, 0, 1, rng, false);
    attn_case("full layer", false, false, 3000, 300, rng, false);
    attn_case("window layer", true, true, 0, 700, rng, false);
    attn_case("window layer over its ring's end", true, true, 2400, 1000, rng, false);
    if (bench) {
        attn_case("full layer", false, false, 2048, 2048, rng, true);
        attn_case("window layer", true, true, 2048, 2048, rng, true);
    }
    moe_end_case(rng);
    ffn_input_case(rng);
    expert_checks(rng, bench);
    std::printf(failures ? "%d FAILED\n" : "all ok\n", failures);
    return failures ? 1 : 0;
}
