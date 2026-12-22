// src/models/gemma4/kernels/kernels_parity.cpp - the Gemma 4 kernels against CPU references in double: the attention's
// preparation and decode attention (a window layer's ring past its wrap, a full layer whose keys are its values), the glue;
// a batch window of two conversations bitwise equal to each alone; the prompt attention against the decode attention and
// split anywhere bitwise equal; a picture's rows read as one span (both ways at the window layers); the fused glue; an
// MXFP8 expert layer, decode and prompt; the prompt chunk's fused paths (kernels_parity_prompt.hpp); the E4B's per-layer
// embeddings and a sharing layer's queries (kernels_parity_ple.hpp); and microbench lines of the decode and prompt
// attention and the glue. --bench: also those of the prompt chunk's fused paths, each beside the
// path it replaces.
#include "kernels_parity_common.hpp"
#include "kernels_parity_ple.hpp"
#include "kernels_parity_prompt.hpp"

#include "basalt/models/gemma4/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::models::gemma4;

namespace {

double h2d(float x) { return (double) __half2float(__float2half_rn(x)); }

// Pure-CPU E4M3 (fn, max 448, ties-to-even) and E2M1 matching basalt/kernels/kv_fp4.cuh.
uint8_t cpu_e4m3_code(float v) {
    const uint32_t sign = std::signbit(v) ? 0x80u : 0u;
    float a = std::fabs(v);
    if (a > 448.0f) return (uint8_t) (sign | 0x7eu);
    if (a == 0.0f) return (uint8_t) sign;
    int exp = 0;
    float m = std::frexp(a, &exp);   // a = m * 2^exp, m in [0.5, 1)
    int e = exp - 1;
    if (e < -6) {   // subnormal: step 2^-9
        const float q = std::nearbyint(a * 512.0f);
        const uint32_t mant = (uint32_t) std::min(q, 8.0f);
        return (uint8_t) (sign | (mant == 8 ? 0x08u : mant));
    }
    const float scaled = (m * 2.0f - 1.0f) * 8.0f;
    int mant = (int) std::nearbyint(scaled);
    if (mant == 8) { mant = 0; ++e; }
    if (e > 8 || (e == 8 && mant > 6)) return (uint8_t) (sign | 0x7eu);
    return (uint8_t) (sign | ((uint32_t) (e + 7) << 3) | (uint32_t) mant);
}
float cpu_e4m3_val(uint8_t c) {
    const float sign = (c & 0x80u) ? -1.0f : 1.0f;
    const int e = (c >> 3) & 15, m = c & 7;
    if (e == 0) return sign * std::ldexp((float) m, -9);
    return sign * std::ldexp(1.0f + (float) m / 8.0f, e - 7);
}
double cpu_e2m1_round(float v) {
    static constexpr float kMag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float a = std::fabs(v);
    int m = a <= 0.25f ? 0 : a < 0.75f ? 1 : a <= 1.25f ? 2 : a < 1.75f ? 3 : a <= 2.5f ? 4 : a < 3.5f ? 5 : a <= 5.0f ? 6 : 7;
    return std::signbit(v) ? -kMag[m] : kMag[m];
}
std::vector<double> nvfp4_round(const std::vector<double>& in) {
    std::vector<double> out(in.size());
    for (size_t g = 0; g < in.size(); g += 16) {
        float amax = 0.f;
        for (size_t j = 0; j < 16; ++j) amax = std::max(amax, std::fabs((float) in[g + j]));
        const uint8_t sc = cpu_e4m3_code(std::max(amax, 6.0f * 0.001953125f) / 6.0f);
        const float s = cpu_e4m3_val(sc);
        for (size_t j = 0; j < 16; ++j) {
            const float x = std::min(std::max((float) in[g + j] / s, -6.0f), 6.0f);
            out[g + j] = cpu_e2m1_round(x) * (double) s;
        }
    }
    return out;
}
void hadamard_cpu(std::vector<double>& v) {
    const size_t n = v.size();
    for (size_t h = 1; h < n; h <<= 1) {
        for (size_t i = 0; i < n; i += h * 2) {
            for (size_t j = i; j < i + h; ++j) {
                const double a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
    const double s = 1.0 / std::sqrt((double) n);
    for (double& x : v) x *= s;
}

// The reference of one layer: the rows' q, k, v (projection outputs), the cache's earlier positions filled the same way
// from `past` rows, then attention. Returns out [rows][n_head][hd].
struct Ref {
    LayerShape sh;
    std::vector<float> qn, kn;
    std::vector<double> finv;
    double eps = 1e-6;
    // normed and rotated head row `x` at `pos` (w null: unweighted, rotate false: as is)
    std::vector<double> prep(const float* x, const float* w, bool rotate, int pos) const {
        const int hd = sh.hd;
        double ss = 0;
        for (int i = 0; i < hd; ++i) ss += (double) x[i] * x[i];
        const double inv_r = 1.0 / std::sqrt(ss / hd + eps);
        std::vector<double> y(hd);
        for (int i = 0; i < hd; ++i) y[i] = x[i] * inv_r * (w ? w[i] : 1.0);
        if (rotate) {
            std::vector<double> z = y;
            for (int i = 0; i < sh.rot; ++i) {
                const double ang = pos * finv[i];
                const double c = std::cos(ang), s = std::sin(ang);
                z[i] = y[i] * c - y[i + hd / 2] * s;
                z[i + hd / 2] = y[i + hd / 2] * c + y[i] * s;
            }
            y = z;
        }
        return y;
    }
};

// One layer's test: `n_pos` positions of keys written through attn_prep in windows of `rows`, the last window's
// attention checked against the reference. Returns the GPU outputs of the last window (for the batch check).
struct Case {
    const char* name;
    LayerShape sh;
    int n_pos, rows;
};

std::vector<float> run_case(const Case& cs, std::mt19937& rng, bool check, std::vector<float>* qkv_out = nullptr,
                            const std::vector<float>* qkv_in = nullptr) {
    const LayerShape& sh = cs.sh;
    const int hd = sh.hd, nq = sh.n_head, nk = sh.n_kv, P = cs.n_pos, R = cs.rows;
    const int qd = nq * hd, kd = nk * hd;
    const int64_t cap = sh.window > 0 ? sh.window + kRows : P;
    Ref ref;
    ref.sh = sh;
    ref.qn = randv(hd, rng, 0.3f);
    for (float& x : ref.qn) x += 1.f;
    ref.kn = randv(hd, rng, 0.3f);
    for (float& x : ref.kn) x += 1.f;
    const double base = sh.window > 0 ? 1e4 : 1e6;
    ref.finv.assign(hd / 2, 0.0);
    for (int i = 0; i < sh.rot; ++i) ref.finv[i] = std::pow(base, -2.0 * i / hd);
    std::vector<float> lo(rope_lo_floats(hd)), hi(rope_hi_floats(hd, P + kRows));
    rope_tables(hd, sh.rot, base, P + kRows, lo.data(), hi.data());
    // every position's projections (q, k, v), positions 0..P-1
    std::vector<float> q, k, v;
    if (qkv_in) {
        q.assign(qkv_in->begin(), qkv_in->begin() + (size_t) P * qd);
        k.assign(qkv_in->begin() + (size_t) P * qd, qkv_in->begin() + (size_t) P * (qd + kd));
        v.assign(qkv_in->begin() + (size_t) P * (qd + kd), qkv_in->end());
    } else {
        q = randv((size_t) P * qd, rng, 2.f), k = randv((size_t) P * kd, rng, 2.f), v = randv((size_t) P * kd, rng, 2.f);
    }
    if (qkv_out) {
        *qkv_out = q;
        qkv_out->insert(qkv_out->end(), k.begin(), k.end());
        qkv_out->insert(qkv_out->end(), v.begin(), v.end());
    }
    float *dq = dev(q), *dk = dev(k), *dv = dev(v), *dqn = dev(ref.qn), *dkn = dev(ref.kn), *dlo = dev(lo), *dhi = dev(hi);
    void *ck = nullptr, *cv = nullptr;
    cudaMalloc(&ck, (size_t) cap * kd * 2);
    cudaMalloc(&cv, (size_t) cap * kd * 2);
    float *qp = nullptr, *out = nullptr, *scr = nullptr;
    cudaMalloc(&qp, (size_t) R * qd * 4);
    cudaMalloc(&out, (size_t) R * qd * 4);
    cudaMalloc(&scr, attn_scratch_floats(R, nq, hd) * 4);
    std::vector<int32_t> pos(R);
    int32_t* dpos = nullptr;
    cudaMalloc(&dpos, R * 4);
    for (int p0 = 0; p0 < P; p0 += R) {
        const int n = std::min(R, P - p0);
        for (int i = 0; i < n; ++i) pos[i] = p0 + i;
        cudaMemcpy(dpos, pos.data(), n * 4, cudaMemcpyHostToDevice);
        Prep pr;
        pr.q = dq + (size_t) p0 * qd, pr.k = dk + (size_t) p0 * kd, pr.v = dv + (size_t) p0 * kd;
        pr.ldq = qd, pr.ldk = kd, pr.ldv = kd, pr.pos = dpos, pr.q_norm = dqn, pr.k_norm = dkn, pr.rope = {dlo, dhi}, pr.sh = sh;
        pr.q_out = qp;
        pr.kv.c[0] = {ck, cv, cap};
        attn_prep(pr, n, nullptr);
        Attn a;
        a.q = qp, a.pos = dpos, a.k_norm = dkn, a.rope = {dlo, dhi}, a.sh = sh, a.kv = pr.kv;
        a.max_keys = sh.window > 0 ? sh.window : P, a.scratch = scr, a.out = out;
        attn_decode(a, n, nullptr);
    }
    cudaDeviceSynchronize();
    const int last0 = (P - 1) / R * R, nl = P - last0;
    std::vector<float> got = host(out, (size_t) nl * qd);
    if (check) {
        // reference: every position's prepared key and value (rounded to fp16 as the cache holds them)
        std::vector<std::vector<double>> K((size_t) P * nk), V((size_t) P * nk);
        for (int p = 0; p < P; ++p)
            for (int h = 0; h < nk; ++h) {
                const float* kr = k.data() + (size_t) p * kd + (size_t) h * hd;
                const float* vr = (sh.one ? k : v).data() + (size_t) p * kd + (size_t) h * hd;
                std::vector<double> vv = ref.prep(vr, nullptr, false, p);
                for (double& x : vv) x = h2d((float) x);
                std::vector<double> kk;
                if (sh.one) {   // K = rope(V_fp16 * k_norm)
                    std::vector<float> t(hd);
                    for (int i = 0; i < hd; ++i) t[i] = (float) vv[i] * ref.kn[i];
                    std::vector<float> ones(hd, 1.f);
                    double ss = 0;
                    for (float x : t) ss += (double) x * x;
                    kk.assign(t.begin(), t.end());
                    std::vector<double> z = kk;
                    for (int i = 0; i < sh.rot; ++i) {
                        const double ang = p * ref.finv[i];
                        const double c = std::cos(ang), s = std::sin(ang);
                        z[i] = kk[i] * c - kk[i + hd / 2] * s;
                        z[i + hd / 2] = kk[i + hd / 2] * c + kk[i] * s;
                    }
                    kk = z;
                } else {
                    kk = ref.prep(kr, ref.kn.data(), true, p);
                    for (double& x : kk) x = h2d((float) x);
                }
                K[(size_t) p * nk + h] = kk;
                V[(size_t) p * nk + h] = vv;
            }
        double maxerr = 0;
        for (int t = 0; t < nl; ++t) {
            const int p = last0 + t;
            const int lo = sh.window > 0 ? std::max(0, p - sh.window + 1) : 0;
            for (int hq = 0; hq < nq; ++hq) {
                const int h = hq / (nq / nk);
                std::vector<double> qq = ref.prep(q.data() + (size_t) p * qd + (size_t) hq * hd, ref.qn.data(), true, p);
                std::vector<double> s;
                double M = -1e300;
                for (int j = lo; j <= p; ++j) {
                    double d = 0;
                    for (int i = 0; i < hd; ++i) d += qq[i] * K[(size_t) j * nk + h][i];
                    s.push_back(d);
                    M = std::max(M, d);
                }
                double L = 0;
                for (double& x : s) L += (x = std::exp(x - M));
                for (int i = 0; i < hd; ++i) {
                    double o = 0;
                    for (int j = lo; j <= p; ++j) o += s[(size_t) (j - lo)] * V[(size_t) j * nk + h][i];
                    maxerr = std::max(maxerr, std::fabs(o / L - got[((size_t) t * nq + hq) * hd + i]));
                }
            }
        }
        expect(maxerr < 5e-3, cs.name, maxerr);   // keys rounded to fp16 in the cache
    }
    for (void* p : {(void*) dq, (void*) dk, (void*) dv, (void*) dqn, (void*) dkn, (void*) dlo, (void*) dhi, ck, cv, (void*) qp, (void*) out,
                    (void*) scr, (void*) dpos})
        cudaFree(p);
    return got;
}

void glue_checks(std::mt19937& rng) {
    const int R = 3, E = 2816, F = 2112, FP = 2176, K = 8;
    const double eps = 1e-6;
    auto x = randv((size_t) R * E, rng), y = randv((size_t) R * E, rng, 3.f), w = randv(E, rng, 0.2f);
    float *dx = dev(x), *dy = dev(y), *dw = dev(w);
    add_norm(dx, dy, dw, (float) eps, R, E, nullptr);
    std::vector<float> got = host(dx, x.size());
    double err = 0;
    for (int r = 0; r < R; ++r) {
        double ss = 0;
        for (int i = 0; i < E; ++i) ss += (double) y[r * E + i] * y[r * E + i];
        const double inv = 1 / std::sqrt(ss / E + eps);
        for (int i = 0; i < E; ++i) err = std::max(err, std::fabs(x[r * E + i] + y[r * E + i] * inv * w[i] - got[r * E + i]));
    }
    expect(err < 1e-4, "add_norm", err);
    auto g = randv((size_t) R * FP, rng, 2.f), u = randv((size_t) R * FP, rng);
    float *dg = dev(g), *du = dev(u), *dh = nullptr;
    cudaMalloc(&dh, (size_t) R * FP * 4);
    gelu_mul(dg, du, R, F, FP, FP, dh, nullptr);
    got = host(dh, (size_t) R * FP);
    err = 0;
    for (int r = 0; r < R; ++r)
        for (int i = 0; i < FP; ++i) {
            const double a = g[r * FP + i];
            const double want = i < F ? 0.5 * a * (1 + std::tanh(0.7978845608028654 * (a + 0.044715 * a * a * a))) * u[r * FP + i] : 0;
            err = std::max(err, std::fabs(want - got[r * FP + i]));
        }
    expect(err < 1e-5, "gelu_mul (with zero padding)", err);
    gelu_mul(dg, du, R, F, FP, FP, dg, nullptr);
    const auto inplace = host(dg, got.size());
    expect(std::memcmp(inplace.data(), got.data(), got.size() * sizeof(float)) == 0,
           "gelu_mul in place matches separate output including padding", 0.0);
    // ffn_end with experts
    auto mlp = randv((size_t) R * E, rng), ex = randv((size_t) R * K * E, rng), wt = randv((size_t) R * K, rng, 0.3f);
    auto n1 = randv(E, rng, 0.2f), n2 = randv(E, rng, 0.2f), np = randv(E, rng, 0.2f);
    std::vector<float> sc{0.75f};
    auto x2 = randv((size_t) R * E, rng);
    float *dx2 = dev(x2), *dm = dev(mlp), *de = dev(ex), *dwt = dev(wt), *dn1 = dev(n1), *dn2 = dev(n2), *dnp = dev(np), *dsc = dev(sc);
    FfnEnd fe;
    fe.x = dx2, fe.mlp = dm, fe.experts = de, fe.weights = dwt, fe.k = K, fe.n1 = dn1, fe.n2 = dn2, fe.n_post = dnp, fe.scalar = dsc;
    ffn_end(fe, R, E, nullptr);
    got = host(dx2, x2.size());
    err = 0;
    auto rms = [&](const std::vector<double>& a) {
        double ss = 0;
        for (double v : a) ss += v * v;
        return 1 / std::sqrt(ss / a.size() + eps);
    };
    for (int r = 0; r < R; ++r) {
        std::vector<double> m(mlp.begin() + r * E, mlp.begin() + (r + 1) * E), s(E, 0.0), a(E);
        for (int k = 0; k < K; ++k)
            for (int i = 0; i < E; ++i) s[i] += (double) wt[r * K + k] * ex[((size_t) r * K + k) * E + i];
        const double i1 = rms(m), i2 = rms(s);
        for (int i = 0; i < E; ++i) a[i] = m[i] * i1 * n1[i] + s[i] * i2 * n2[i];
        const double ip = rms(a);
        for (int i = 0; i < E; ++i) err = std::max(err, std::fabs((x2[r * E + i] + a[i] * ip * np[i]) * 0.75 - got[r * E + i]));
    }
    expect(err < 1e-4, "ffn_end (experts and MLP)", err);
    auto lg = randv(1000, rng, 40.f);
    float* dl = dev(lg);
    softcap(dl, 1000, 30.f, nullptr);
    got = host(dl, 1000);
    err = 0;
    for (int i = 0; i < 1000; ++i) err = std::max(err, std::fabs(30.0 * std::tanh(lg[i] / 30.0) - got[i]));
    expect(err < 1e-4, "softcap", err);
    // embed rows of a BF16 table
    std::vector<uint16_t> tab((size_t) 10 * E);
    for (size_t i = 0; i < tab.size(); ++i) tab[i] = (uint16_t) (0x3c00 + (i * 7919) % 2000);
    std::vector<int32_t> tok{3, 7, 0};
    uint16_t* dt = dev(tab);
    int32_t* dtok = dev(tok);
    float* de2 = nullptr;
    cudaMalloc(&de2, (size_t) 3 * E * 4);
    embed_rows(dt, dtok, 3, E, 53.f, de2, nullptr);
    got = host(de2, (size_t) 3 * E);
    err = 0;
    for (int r = 0; r < 3; ++r)
        for (int i = 0; i < E; ++i) {
            uint32_t b = (uint32_t) tab[(size_t) tok[r] * E + i] << 16;
            float f;
            std::memcpy(&f, &b, 4);
            err = std::max(err, std::fabs((double) f * 53.0 - got[r * E + i]));
        }
    expect(err == 0, "embed_rows", err);
    ple_checks(rng);
}

// Two conversations of one layer in one call against each alone: bitwise.
void batch_check(std::mt19937& rng, const LayerShape& sh, const char* name, KvType kvt = KvType::F16, int r0_n = 2, int r1_n = 3) {
    const int hd = sh.hd, nq = sh.n_head, nk = sh.n_kv, qd = nq * hd, kd = nk * hd, rb = kv_row_bytes(hd, kvt);
    const int P[2] = {sh.window > 0 ? sh.window + 37 : 300, 77};
    const int R[2] = {r0_n, r1_n}, tot = r0_n + r1_n;
    const int64_t cap[2] = {sh.window > 0 ? sh.window + kRows : 1024, sh.window > 0 ? sh.window + kRows : 1024};
    auto qn = randv(hd, rng), kn = randv(hd, rng);
    std::vector<float> lo(rope_lo_floats(hd)), hi(rope_hi_floats(hd, 1024));
    rope_tables(hd, sh.rot, 1e4, 1024, lo.data(), hi.data());
    float *dqn = dev(qn), *dkn = dev(kn);
    const RopeTab rt{dev(lo), dev(hi)};
    void* c[2][2];
    for (int s = 0; s < 2; ++s)
        for (int j = 0; j < 2; ++j) {
            cudaMalloc(&c[s][j], (size_t) cap[s] * nk * rb);
            if (kvt == KvType::F16) {
                auto fill = randv((size_t) cap[s] * kd, rng);
                std::vector<__half> hf(fill.size());
                for (size_t i = 0; i < fill.size(); ++i) hf[i] = __float2half_rn(fill[i]);
                cudaMemcpy(c[s][j], hf.data(), hf.size() * 2, cudaMemcpyHostToDevice);
            } else {
                cudaMemset(c[s][j], 0x3c, (size_t) cap[s] * nk * rb);
            }
        }
    auto q = randv((size_t) tot * qd, rng, 2.f), k = randv((size_t) tot * kd, rng, 2.f), v = randv((size_t) tot * kd, rng, 2.f);
    float *dq = dev(q), *dk = dev(k), *dv = dev(v), *qp, *out, *scr;
    cudaMalloc(&qp, (size_t) tot * qd * 4);
    cudaMalloc(&out, (size_t) tot * qd * 4);
    cudaMalloc(&scr, attn_scratch_floats(tot, nq, hd) * 4);
    int32_t* dpos;
    cudaMalloc(&dpos, (size_t) tot * 4);
    auto run = [&](int row0, int n, const std::vector<int32_t>& pos, const KvSegs& kv) {
        cudaMemcpy(dpos, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice);
        Prep pr;
        pr.q = dq + (size_t) row0 * qd, pr.k = dk + (size_t) row0 * kd, pr.v = dv + (size_t) row0 * kd;
        pr.ldq = qd, pr.ldk = kd, pr.ldv = kd, pr.pos = dpos, pr.q_norm = dqn, pr.k_norm = dkn, pr.rope = rt, pr.sh = sh;
        pr.kv_type = kvt, pr.q_out = qp, pr.kv = kv;
        attn_prep(pr, n, nullptr);
        Attn a;
        a.q = qp, a.pos = dpos, a.k_norm = dkn, a.rope = rt, a.sh = sh, a.kv_type = kvt, a.kv = kv, a.max_keys = 1024, a.scratch = scr, a.out = out;
        attn_decode(a, n, nullptr);
        return host(out, (size_t) n * qd);
    };
    std::vector<float> solo;
    for (int s = 0; s < 2; ++s) {
        KvSegs kv;
        kv.c[0] = {c[s][0], c[s][1], cap[s]};
        std::vector<int32_t> pos;
        for (int i = 0; i < R[s]; ++i) pos.push_back(P[s] + i);
        auto o = run(s == 0 ? 0 : R[0], R[s], pos, kv);
        solo.insert(solo.end(), o.begin(), o.end());
    }
    KvSegs kv;
    kv.at.n = 2;
    kv.at.row0[0] = 0, kv.at.row0[1] = R[0], kv.at.row0[2] = R[0] + R[1];
    for (int s = 0; s < 2; ++s) kv.c[s] = {c[s][0], c[s][1], cap[s]};
    std::vector<int32_t> pos;
    for (int s = 0; s < 2; ++s)
        for (int i = 0; i < R[s]; ++i) pos.push_back(P[s] + i);
    auto both = run(0, R[0] + R[1], pos, kv);
    expect(std::memcmp(both.data(), solo.data(), both.size() * 4) == 0, name, 0.0);
}

// The decode attention of one row (the microbench lines): a window layer at a full window, full layers at two lengths.
void bench(std::mt19937& rng) {
    const auto one = [&](const char* name, const LayerShape& sh, int P) {
        const int hd = sh.hd, kd = sh.n_kv * hd, qd = sh.n_head * hd;
        const int64_t cap = sh.window > 0 ? sh.window + 2048 : P;
        std::vector<__half> cache((size_t) cap * kd);
        for (auto& x : cache) x = __float2half_rn(std::normal_distribution<float>(0.f, 0.3f)(rng));
        void *ck = nullptr, *cv = nullptr;
        cudaMalloc(&ck, cache.size() * 2);
        cudaMalloc(&cv, cache.size() * 2);
        cudaMemcpy(ck, cache.data(), cache.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(cv, cache.data(), cache.size() * 2, cudaMemcpyHostToDevice);
        auto q = randv(qd, rng), kn = randv(hd, rng);
        std::vector<float> lo(rope_lo_floats(hd)), hi(rope_hi_floats(hd, P));
        rope_tables(hd, sh.rot, 1e6, P, lo.data(), hi.data());
        std::vector<int32_t> pos{P - 1};
        float *dq = dev(q), *dkn = dev(kn), *dlo = dev(lo), *dhi = dev(hi), *out, *scr;
        int32_t* dpos = dev(pos);
        cudaMalloc(&out, (size_t) qd * 4);
        cudaMalloc(&scr, attn_scratch_floats(1, sh.n_head, hd) * 4);
        Attn a;
        a.q = dq, a.pos = dpos, a.k_norm = dkn, a.rope = {dlo, dhi}, a.sh = sh, a.scratch = scr, a.out = out;
        a.max_keys = sh.window > 0 ? sh.window : P;
        a.kv.c[0] = {ck, sh.one ? nullptr : cv, cap};
        for (int i = 0; i < 20; ++i) attn_decode(a, 1, nullptr);
        cudaDeviceSynchronize();
        const int iters = 200;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) attn_decode(a, 1, nullptr);
        cudaDeviceSynchronize();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        const double bytes = (double) (sh.window > 0 ? std::min(P, sh.window) : P) * kd * 2 * (sh.one ? 1 : 2);
        std::printf("bench attn_decode %s, 1 row: %.1f us, %.0f GB/s\n", name, us, bytes / us / 1e3);
        for (void* p : {ck, cv, (void*) dq, (void*) dkn, (void*) dlo, (void*) dhi, (void*) dpos, (void*) out, (void*) scr}) cudaFree(p);
    };
    one("window layer (16x256, 8 kv, window 1024) at 4096", {16, 8, 256, 128, 1024, false}, 4096);
    one("full layer (16x512, 2 kv, one cache) 350 keys", {16, 2, 512, 64, 0, true}, 350);
    one("full layer 4096 keys", {16, 2, 512, 64, 0, true}, 4096);
    one("full layer 32768 keys", {16, 2, 512, 64, 0, true}, 32768);
    const auto one_f4 = [&](const char* name, const LayerShape& sh, int P, int R) {
        const int hd = sh.hd, qd = sh.n_head * hd, rb = kv_row_bytes(hd, KvType::F4);
        void* ck = nullptr;
        cudaMalloc(&ck, (size_t) P * sh.n_kv * rb);
        cudaMemset(ck, 0x24, (size_t) P * sh.n_kv * rb);
        auto q = randv((size_t) R * qd, rng), kn = randv(hd, rng);
        std::vector<float> lo(rope_lo_floats(hd)), hi(rope_hi_floats(hd, P));
        rope_tables(hd, sh.rot, 1e6, P, lo.data(), hi.data());
        std::vector<int32_t> pos(R);
        for (int i = 0; i < R; ++i) pos[i] = P - R + i;
        float *dq = dev(q), *dkn = dev(kn), *dlo = dev(lo), *dhi = dev(hi), *out, *scr;
        int32_t* dpos = dev(pos);
        cudaMalloc(&out, (size_t) R * qd * 4);
        cudaMalloc(&scr, attn_scratch_floats(R, sh.n_head, hd) * 4);
        Attn a;
        a.q = dq, a.pos = dpos, a.k_norm = dkn, a.rope = {dlo, dhi}, a.sh = sh, a.kv_type = KvType::F4, a.scratch = scr, a.out = out;
        a.max_keys = P, a.kv.c[0] = {ck, nullptr, P};
        for (int i = 0; i < 10; ++i) attn_decode(a, R, nullptr);
        cudaDeviceSynchronize();
        const int iters = 100;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) attn_decode(a, R, nullptr);
        cudaDeviceSynchronize();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        const double bytes = (double) P * sh.n_kv * rb;
        std::printf("bench attn_decode nvfp4 %s, %d row(s): %.1f us, %.0f GB/s eff\n", name, R, us, bytes / us / 1e3);
        for (void* p : {ck, (void*) dq, (void*) dkn, (void*) dlo, (void*) dhi, (void*) dpos, (void*) out, (void*) scr}) cudaFree(p);
    };
    one_f4("full layer 32768 keys", {16, 2, 512, 64, 0, true}, 32768, 1);
    one_f4("full layer 32768 keys", {16, 2, 512, 64, 0, true}, 32768, 7);
    one_f4("full layer 131072 keys", {16, 2, 512, 64, 0, true}, 131072, 1);
    one_f4("full layer 131072 keys", {16, 2, 512, 64, 0, true}, 131072, 7);
}

// The prompt attention of `C` rows after `past` positions against the decode attention of the same rows over the same
// cache (fp16 queries, keys and probabilities: a looser bound), and the rows split in two calls bitwise equal to one.
void prompt_case(const char* name, const LayerShape& sh, int past, int C, KvType kv, std::mt19937& rng) {
    const int hd = sh.hd, nq = sh.n_head, nk = sh.n_kv, qd = nq * hd, kd = nk * hd, N = past + C;
    const int64_t cap = sh.window > 0 ? sh.window + C : N;
    auto qn = randv(hd, rng, 0.3f), kn = randv(hd, rng, 0.3f);
    for (float& x : qn) x += 1.f;
    for (float& x : kn) x += 1.f;
    std::vector<float> lo(rope_lo_floats(hd)), hi(rope_hi_floats(hd, N));
    rope_tables(hd, sh.rot, sh.window > 0 ? 1e4 : 1e6, N, lo.data(), hi.data());
    const RopeTab rt{dev(lo), dev(hi)};
    float *dqn = dev(qn), *dkn = dev(kn);
    auto q = randv((size_t) C * qd, rng, 2.f), k = randv((size_t) C * kd, rng, 2.f), v = randv((size_t) C * kd, rng, 2.f);
    float *dq = dev(q), *dk = dev(k), *dv = dev(v), *qp, *ref, *got, *scr;
    void *ck = nullptr, *cv = nullptr;
    const int rb = kv_row_bytes(hd, kv);
    cudaMalloc(&ck, (size_t) cap * nk * rb);
    cudaMalloc(&cv, (size_t) cap * nk * rb);
    cudaMalloc(&qp, (size_t) C * qd * 4);
    cudaMalloc(&ref, (size_t) C * qd * 4);
    cudaMalloc(&got, (size_t) C * qd * 4);
    cudaMalloc(&scr, attn_scratch_floats(C, nq, hd) * 4);
    std::vector<int32_t> pos(C);
    int32_t* dpos;
    cudaMalloc(&dpos, (size_t) C * 4);
    Prep pr;
    pr.q = dq, pr.k = dk, pr.v = dv, pr.ldq = qd, pr.ldk = kd, pr.ldv = kd, pr.pos = dpos, pr.q_norm = dqn, pr.k_norm = dkn;
    pr.rope = rt, pr.sh = sh, pr.kv_type = kv, pr.q_out = qp;
    pr.kv.c[0] = {ck, cv, cap};
    for (int p0 = 0; p0 < N; p0 += C) {   // the earlier positions from the same projections, then the rows
        const int n = std::min(C, N - p0);
        for (int i = 0; i < n; ++i) pos[i] = p0 + i;
        cudaMemcpy(dpos, pos.data(), (size_t) n * 4, cudaMemcpyHostToDevice);
        attn_prep(pr, n, nullptr);
    }
    if (N % C) {   // the rows\x27 own window last
        for (int i = 0; i < C; ++i) pos[i] = past + i;
        cudaMemcpy(dpos, pos.data(), (size_t) C * 4, cudaMemcpyHostToDevice);
        attn_prep(pr, C, nullptr);
    }
    Attn a;
    a.q = qp, a.pos = dpos, a.k_norm = dkn, a.rope = rt, a.sh = sh, a.kv_type = kv, a.kv = pr.kv;
    a.max_keys = sh.window > 0 ? sh.window : N, a.scratch = scr, a.out = ref;
    attn_decode(a, C, nullptr);
    AttnPrompt ap;
    ap.q = qp, ap.pos0 = past, ap.k_norm = dkn, ap.rope = rt, ap.sh = sh, ap.kv_type = kv, ap.kv = pr.kv.c[0], ap.out = got;
    attn_prompt(ap, C, nullptr);
    cudaDeviceSynchronize();
    const std::vector<float> r = host(ref, (size_t) C * qd), o = host(got, (size_t) C * qd);
    double err = 0;
    for (size_t i = 0; i < r.size(); ++i) err = std::max(err, (double) std::fabs(r[i] - o[i]));
    expect(err < 5e-2, name, err);   // the prompt's single fp16 query and key terms against the decode's two (scores spread ~25)
    const int c1 = C / 3 + 5;   // two calls: rows [0, c1) and [c1, C)
    AttnPrompt a1 = ap, a2 = ap;
    a1.out = ref;
    a2.q = qp + (size_t) c1 * qd, a2.pos0 = past + c1, a2.out = ref + (size_t) c1 * qd;
    attn_prompt(a1, c1, nullptr);
    attn_prompt(a2, C - c1, nullptr);
    const std::vector<float> split = host(ref, (size_t) C * qd);
    expect(std::memcmp(split.data(), o.data(), o.size() * 4) == 0, "  split in two calls: bitwise the same", 0.0);
    if (sh.one) {   // the keys rotated once into fp16 and read in place: bitwise the tiles the attention derives itself
        void *k16 = nullptr, *v16 = nullptr;
        cudaMalloc(&k16, (size_t) cap * kd * 2);
        if (kv != KvType::F16) cudaMalloc(&v16, (size_t) cap * kd * 2);
        derive_keys(pr.kv.c[0], dkn, rt, sh, kv, N, k16, v16, nullptr);
        AttnPrompt ad = ap;
        ad.kv = {k16, v16 ? v16 : ck, cap}, ad.sh.one = false, ad.kv_type = KvType::F16, ad.out = ref;
        attn_prompt(ad, C, nullptr);
        const std::vector<float> dk16 = host(ref, (size_t) C * qd);
        expect(std::memcmp(dk16.data(), o.data(), o.size() * 4) == 0, "  derive_keys then fp16 tiles in place: bitwise the same", 0.0);
        cudaFree(k16);
        if (v16) cudaFree(v16);
    }
    for (void* p : {(void*) dq, (void*) dk, (void*) dv, (void*) dqn, (void*) dkn, (void*) rt.lo, (void*) rt.hi, ck, cv, (void*) qp,
                    (void*) ref, (void*) got, (void*) scr, (void*) dpos})
        cudaFree(p);
}

// NVFP4 decode parity with strided SegKv (cs > 0, as PooledKv::add_cells lays it out): attn_prep + attn_decode against
// double precision over the per-16 NVFP4-rounded cache rows.
void nvfp4_decode_case(const char* name, const LayerShape& sh, int P, int R, std::mt19937& rng) {
    const int hd = sh.hd, nq = sh.n_head, nk = sh.n_kv, qd = nq * hd, kd = nk * hd;
    const int64_t cap = sh.window > 0 ? sh.window + kRows : P;
    const int rb = kv_row_bytes(hd, KvType::F4);
    const int64_t cs = (int64_t) nk * rb + 64;   // non-zero stride simulating pooled cells
    Ref ref;
    ref.sh = sh;
    ref.qn = randv(hd, rng, 0.3f);
    ref.kn = randv(hd, rng, 0.3f);
    for (float& x : ref.qn) x += 1.f;
    for (float& x : ref.kn) x += 1.f;
    const double base = sh.window > 0 ? 1e4 : 1e6;
    ref.finv.assign(hd / 2, 0.0);
    for (int i = 0; i < sh.rot; ++i) ref.finv[i] = std::pow(base, -2.0 * i / hd);
    std::vector<float> lo(rope_lo_floats(hd)), hi(rope_hi_floats(hd, P + kRows));
    rope_tables(hd, sh.rot, base, P + kRows, lo.data(), hi.data());
    auto q = randv((size_t) P * qd, rng, 2.f), k = randv((size_t) P * kd, rng, 2.f), v = randv((size_t) P * kd, rng, 2.f);
    float *dq = dev(q), *dk = dev(k), *dv = dev(v), *dqn = dev(ref.qn), *dkn = dev(ref.kn), *dlo = dev(lo), *dhi = dev(hi);
    void *ck = nullptr, *cv = nullptr;
    cudaMalloc(&ck, (size_t) cap * cs);
    cudaMalloc(&cv, (size_t) cap * cs);
    cudaMemset(ck, 0, (size_t) cap * cs);
    cudaMemset(cv, 0, (size_t) cap * cs);
    float *qp = nullptr, *out = nullptr, *scr = nullptr;
    cudaMalloc(&qp, (size_t) R * qd * 4);
    cudaMalloc(&out, (size_t) R * qd * 4);
    cudaMalloc(&scr, attn_scratch_floats(R, nq, hd) * 4);
    std::vector<int32_t> pos(R);
    int32_t* dpos = nullptr;
    cudaMalloc(&dpos, (size_t) R * 4);
    for (int p0 = 0; p0 < P; p0 += R) {
        const int n = std::min(R, P - p0);
        for (int i = 0; i < n; ++i) pos[i] = p0 + i;
        cudaMemcpy(dpos, pos.data(), (size_t) n * 4, cudaMemcpyHostToDevice);
        Prep pr;
        pr.q = dq + (size_t) p0 * qd, pr.k = dk + (size_t) p0 * kd, pr.v = dv + (size_t) p0 * kd;
        pr.ldq = qd, pr.ldk = kd, pr.ldv = kd, pr.pos = dpos, pr.q_norm = dqn, pr.k_norm = dkn;
        pr.rope = {dlo, dhi}, pr.sh = sh, pr.kv_type = KvType::F4, pr.q_out = qp;
        pr.kv.c[0] = {ck, sh.one ? nullptr : cv, cap, cs, cs};
        attn_prep(pr, n, nullptr);
        Attn a;
        a.q = qp, a.pos = dpos, a.k_norm = dkn, a.rope = {dlo, dhi}, a.sh = sh, a.kv_type = KvType::F4, a.kv = pr.kv;
        a.max_keys = sh.window > 0 ? sh.window : P, a.scratch = scr, a.out = out;
        attn_decode(a, n, nullptr);
    }
    cudaDeviceSynchronize();
    const int last0 = (P - 1) / R * R, nl = P - last0;
    const std::vector<float> got = host(out, (size_t) nl * qd);
    std::vector<std::vector<double>> K((size_t) P * nk), V((size_t) P * nk);
    for (int p = 0; p < P; ++p)
        for (int h = 0; h < nk; ++h) {
            const float* kr = k.data() + (size_t) p * kd + (size_t) h * hd;
            const float* vr = (sh.one ? k : v).data() + (size_t) p * kd + (size_t) h * hd;
            std::vector<double> vv = nvfp4_round(ref.prep(vr, nullptr, false, p));
            std::vector<double> kk;
            if (sh.one) {
                kk.resize(hd);
                for (int i = 0; i < hd; ++i) kk[i] = vv[i] * ref.kn[i];
                std::vector<double> z = kk;
                for (int i = 0; i < sh.rot; ++i) {
                    const double ang = p * ref.finv[i], c = std::cos(ang), s = std::sin(ang);
                    z[i] = kk[i] * c - kk[i + hd / 2] * s;
                    z[i + hd / 2] = kk[i + hd / 2] * c + kk[i] * s;
                }
                kk = z;
            } else {
                kk = ref.prep(kr, ref.kn.data(), true, p);
                if (hd == 256) hadamard_cpu(kk);
                kk = nvfp4_round(kk);
            }
            K[(size_t) p * nk + h] = std::move(kk);
            V[(size_t) p * nk + h] = std::move(vv);
        }
    double maxerr = 0;
    for (int t = 0; t < nl; ++t) {
        const int p = last0 + t, lo0 = sh.window > 0 ? std::max(0, p - sh.window + 1) : 0;
        for (int hq = 0; hq < nq; ++hq) {
            const int h = hq / (nq / nk);
            std::vector<double> qq = ref.prep(q.data() + (size_t) p * qd + (size_t) hq * hd, ref.qn.data(), true, p);
            if (!sh.one && hd == 256) hadamard_cpu(qq);
            std::vector<double> sc;
            double M = -1e300;
            for (int j = lo0; j <= p; ++j) {
                double d = 0;
                for (int i = 0; i < hd; ++i) d += qq[i] * K[(size_t) j * nk + h][i];
                sc.push_back(d);
                M = std::max(M, d);
            }
            double L = 0;
            for (double& x : sc) L += (x = std::exp(x - M));
            for (int i = 0; i < hd; ++i) {
                double o = 0;
                for (int j = lo0; j <= p; ++j) o += sc[(size_t) (j - lo0)] * V[(size_t) j * nk + h][i];
                maxerr = std::max(maxerr, std::fabs(o / L - got[((size_t) t * nq + hq) * hd + i]));
            }
        }
    }
    expect(maxerr < 5e-2, name, maxerr);
    for (void* p : {(void*) dq, (void*) dk, (void*) dv, (void*) dqn, (void*) dkn, (void*) dlo, (void*) dhi, ck, cv, (void*) qp, (void*) out,
                    (void*) scr, (void*) dpos})
        cudaFree(p);
}

// A picture's C rows after `past` positions read as one span: a window layer's row against double precision over the
// cache's keys (p - window, past + C), its own and the picture's later rows among them; a full layer's bitwise as without
// the span (causal); and the text rows before the picture unchanged by it.
void span_case(const char* name, const LayerShape& sh, int past, int C, std::mt19937& rng) {
    const int hd = sh.hd, nq = sh.n_head, nk = sh.n_kv, qd = nq * hd, kd = nk * hd, N = past + C, G = nq / nk;
    const int64_t cap = sh.window > 0 ? sh.window + std::max(past, C) : N;   // a ring that holds the window and either call
    auto qn = randv(hd, rng, 0.3f), kn = randv(hd, rng, 0.3f);
    for (float& x : qn) x += 1.f;
    for (float& x : kn) x += 1.f;
    std::vector<float> lo(rope_lo_floats(hd)), hi(rope_hi_floats(hd, N));
    rope_tables(hd, sh.rot, sh.window > 0 ? 1e4 : 1e6, N, lo.data(), hi.data());
    const RopeTab rt{dev(lo), dev(hi)};
    float *dqn = dev(qn), *dkn = dev(kn);
    auto q = randv((size_t) N * qd, rng, 2.f), k = randv((size_t) N * kd, rng, 2.f), v = randv((size_t) N * kd, rng, 2.f);
    float *dq = dev(q), *dk = dev(k), *dv = dev(v), *qp, *got, *plain;
    void *ck = nullptr, *cv = nullptr;
    cudaMalloc(&ck, (size_t) cap * kd * 2);
    cudaMalloc(&cv, (size_t) cap * kd * 2);
    cudaMalloc(&qp, (size_t) N * qd * 4);
    cudaMalloc(&got, (size_t) N * qd * 4);
    cudaMalloc(&plain, (size_t) N * qd * 4);
    std::vector<int32_t> pos(N);
    for (int i = 0; i < N; ++i) pos[i] = i;
    int32_t* dpos = dev(pos);
    Prep pr;
    pr.ldq = qd, pr.ldk = kd, pr.ldv = kd, pr.q_norm = dqn, pr.k_norm = dkn, pr.rope = rt, pr.sh = sh;
    pr.kv.c[0] = {ck, cv, cap};
    // the text before the picture as one call, then the picture's rows as one (the ring holds the window and the picture)
    for (const auto& [p0, n] : {std::pair<int, int>{0, past}, std::pair<int, int>{past, C}}) {
        if (n == 0) continue;
        pr.q = dq + (size_t) p0 * qd, pr.k = dk + (size_t) p0 * kd, pr.v = dv + (size_t) p0 * kd, pr.pos = dpos + p0;
        pr.q_out = qp + (size_t) p0 * qd;
        attn_prep(pr, n, nullptr);
        AttnPrompt ap;
        ap.q = pr.q_out, ap.pos0 = p0, ap.k_norm = dkn, ap.rope = rt, ap.sh = sh, ap.kv = pr.kv.c[0];
        ap.out = plain + (size_t) p0 * qd;
        attn_prompt(ap, n, nullptr);
        ap.span = p0 == past;
        ap.out = got + (size_t) p0 * qd;
        attn_prompt(ap, n, nullptr);
    }
    cudaDeviceSynchronize();
    const std::vector<float> o = host(got, (size_t) N * qd), pl = host(plain, (size_t) N * qd);
    if (sh.window == 0) {
        expect(std::memcmp(o.data(), pl.data(), o.size() * 4) == 0, name, 0.0);
    } else {
        expect(std::memcmp(o.data(), pl.data(), (size_t) past * qd * 4) == 0, "  the text rows before it: bitwise as without", 0.0);
        const std::vector<float> qh = host(qp + (size_t) past * qd, (size_t) C * qd);
        const std::vector<__half> kc = host((const __half*) ck, (size_t) cap * kd), vc = host((const __half*) cv, (size_t) cap * kd);
        double err = 0;
        for (int t = 0; t < C; ++t) {
            const int p = past + t, k0 = std::max(0, p - sh.window + 1), k1 = past + C - 1;
            for (int hq = 0; hq < nq; ++hq) {
                const int h = hq / G;
                std::vector<double> sc;
                double M = -1e300;
                for (int j = k0; j <= k1; ++j) {
                    double d = 0;
                    for (int i = 0; i < hd; ++i)
                        d += h2d(qh[((size_t) t * nq + hq) * hd + i]) * __half2float(kc[((size_t) (j % cap) * nk + h) * hd + i]);
                    sc.push_back(d);
                    M = std::max(M, d);
                }
                double L = 0;
                for (double& x : sc) L += (x = std::exp(x - M));
                for (int i = 0; i < hd; ++i) {
                    double y = 0;
                    for (int j = k0; j <= k1; ++j) y += sc[(size_t) (j - k0)] * __half2float(vc[((size_t) (j % cap) * nk + h) * hd + i]);
                    err = std::max(err, std::fabs(y / L - o[((size_t) p * nq + hq) * hd + i]));
                }
            }
        }
        expect(err < 2e-2, name, err);   // the probabilities rounded to fp16 (scores spread ~25)
    }
    for (void* p : {(void*) dq, (void*) dk, (void*) dv, (void*) dqn, (void*) dkn, (void*) rt.lo, (void*) rt.hi, ck, cv, (void*) qp,
                    (void*) got, (void*) plain, (void*) dpos})
        cudaFree(p);
}

// The prompt attention of a chunk of C rows after `past` positions (cache contents random): time and fp16 tensor rate.
void prompt_bench(const char* name, const LayerShape& sh, int past, int C, std::mt19937& rng) {
    const int hd = sh.hd, kd = sh.n_kv * hd, qd = sh.n_head * hd, N = past + C;
    const int64_t cap = sh.window > 0 ? sh.window + C : N;
    std::vector<__half> cache((size_t) cap * kd);
    for (auto& x : cache) x = __float2half_rn(std::normal_distribution<float>(0.f, 0.3f)(rng));
    void *ck = nullptr, *cv = nullptr;
    cudaMalloc(&ck, cache.size() * 2);
    cudaMalloc(&cv, cache.size() * 2);
    cudaMemcpy(ck, cache.data(), cache.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(cv, cache.data(), cache.size() * 2, cudaMemcpyHostToDevice);
    auto q = randv((size_t) C * qd, rng, 0.3f), kn = randv(hd, rng);
    std::vector<float> lo(rope_lo_floats(hd)), hi(rope_hi_floats(hd, N));
    rope_tables(hd, sh.rot, 1e6, N, lo.data(), hi.data());
    float *dq = dev(q), *dkn = dev(kn), *out;
    cudaMalloc(&out, (size_t) C * qd * 4);
    AttnPrompt ap;
    ap.q = dq, ap.pos0 = past, ap.k_norm = dkn, ap.rope = {dev(lo), dev(hi)}, ap.sh = sh, ap.kv = {ck, cv, cap}, ap.out = out;
    for (int i = 0; i < 3; ++i) attn_prompt(ap, C, nullptr);
    cudaDeviceSynchronize();
    const int iters = 10;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) attn_prompt(ap, C, nullptr);
    cudaDeviceSynchronize();
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    double keys = 0;
    for (int r = 0; r < C; ++r) keys += sh.window > 0 ? std::min(past + r + 1, sh.window) : past + r + 1;
    std::printf("bench attn_prompt %s: %.0f us, %.0f TFLOPS (fp16)\n", name, us, keys * sh.n_head * hd * 4 / us / 1e6);
    if (sh.one) {   // the prompt path's form: keys rotated once into fp16, the tiles read in place
        void* k16 = nullptr;
        cudaMalloc(&k16, (size_t) cap * kd * 2);
        AttnPrompt ad = ap;
        ad.kv = {k16, ck, cap}, ad.sh.one = false;
        const auto t1 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) derive_keys(ap.kv, dkn, ap.rope, sh, KvType::F16, N, k16, nullptr, nullptr);
        cudaDeviceSynchronize();
        const double dus = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / iters;
        const auto t2 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) attn_prompt(ad, C, nullptr);
        cudaDeviceSynchronize();
        const double aus = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t2).count() / iters;
        std::printf("bench derive_keys %d keys %.0f us, then attn_prompt on fp16 tiles %.0f us, %.0f TFLOPS\n", N, dus, aus,
                    keys * sh.n_head * hd * 4 / aus / 1e6);
        cudaFree(k16);
    }
    for (void* p : {(void*) dq, (void*) dkn, (void*) out, ck, cv, (void*) ap.rope.lo, (void*) ap.rope.hi}) cudaFree(p);
}

double bf(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// The fused glue against the same references: gelu_pack, moe_inputs, ffn_end with the next input; then
// their microbench line (one row each).
void fused_checks(std::mt19937& rng) {
    const int R = 3, E = 2816, F = 2112, FP = 2176, K = 8;
    const double eps = 1e-6;
    auto rms_inv = [&](const double* v, int n) {
        double ss = 0;
        for (int i = 0; i < n; ++i) ss += v[i] * v[i];
        return 1 / std::sqrt(ss / n + eps);
    };
    auto x = randv((size_t) R * E, rng), w = randv(E, rng, 0.2f), w2 = randv(E, rng, 0.2f);
    float *dx = dev(x), *dw = dev(w), *dw2 = dev(w2);
    uint16_t* act = nullptr;
    cudaMalloc(&act, (size_t) R * 8192 * 2);
    const std::vector<float>& gx = x;
    auto g = randv((size_t) R * FP, rng, 2.f), u = randv((size_t) R * FP, rng);
    float *dg = dev(g), *du = dev(u);
    gelu_pack(dg, du, R, F, FP, FP, act, nullptr);
    std::vector<uint16_t> ga = host(act, (size_t) R * FP);
    double eg = 0;
    for (int r = 0; r < R; ++r)
        for (int i = 0; i < FP; ++i) {
            const double a = g[r * FP + i];
            const double want = i < F ? 0.5 * a * (1 + std::tanh(0.7978845608028654 * (a + 0.044715 * a * a * a))) * u[r * FP + i] : 0;
            eg = std::max(eg, std::fabs(want - bf(ga[r * FP + i])) / (std::fabs(want) + 1e-3));
        }
    expect(eg < 8e-3, "gelu_pack (bf16, zero padding)", eg);
    float* xr = nullptr;
    void* xq = nullptr;
    cudaMalloc(&xr, (size_t) R * E * 4);
    cudaMalloc(&xq, (size_t) R * (E / 32) * 36);
    moe_inputs(dx, dw, (float) eps, R, E, xr, xq, nullptr);
    std::vector<float> gxr = host(xr, (size_t) R * E);
    std::vector<uint8_t> gq = host((uint8_t*) xq, (size_t) R * (E / 32) * 36);
    double er = 0, eq = 0;
    for (int r = 0; r < R; ++r) {
        std::vector<double> xx(gx.begin() + r * E, gx.begin() + (r + 1) * E);
        const double ix = rms_inv(xx.data(), E);
        for (int b = 0; b < E / 32; ++b) {
            const uint8_t* blk = gq.data() + ((size_t) r * (E / 32) + b) * 36;
            __half d;
            std::memcpy(&d, blk, 2);
            double amax = 0;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(xx[b * 32 + j] * ix * w[b * 32 + j]));
            for (int j = 0; j < 32; ++j) {
                const int i = b * 32 + j;
                er = std::max(er, std::fabs(xx[i] * ix - gxr[r * E + i]));
                eq = std::max(eq, std::fabs(xx[i] * ix * w[i] - (double) __half2float(d) * (int8_t) blk[4 + j]) / (amax + 1e-9));
            }
        }
    }
    expect(er < 1e-5 && eq < 6e-3, "moe_inputs (the router\x27s norm, the experts\x27 q8_1 blocks)", std::max(er, eq));
    // ffn_end with experts and the next input, against ffn_end alone and the reference norm of its result
    auto mlp = randv((size_t) R * E, rng), exs = randv((size_t) R * K * E, rng), wt = randv((size_t) R * K, rng, 0.3f);
    auto n1 = randv(E, rng, 0.2f), n2 = randv(E, rng, 0.2f), np = randv(E, rng, 0.2f);
    std::vector<float> sc{0.75f};
    float *dm = dev(mlp), *de = dev(exs), *dwt = dev(wt), *dn1 = dev(n1), *dn2 = dev(n2), *dnp = dev(np), *dsc = dev(sc);
    float *xa = dev(x), *xb = dev(x), *xn = nullptr;
    cudaMalloc(&xn, (size_t) R * E * 4);
    FfnEnd fe;
    fe.x = xa, fe.mlp = dm, fe.experts = de, fe.weights = dwt, fe.k = K, fe.n1 = dn1, fe.n2 = dn2, fe.n_post = dnp, fe.scalar = dsc;
    ffn_end(fe, R, E, nullptr);
    fe.x = xb, fe.next_w = dw2, fe.act = act, fe.xn = xn;
    ffn_end(fe, R, E, nullptr);
    const std::vector<float> ra = host(xa, x.size()), rb = host(xb, x.size()), rn = host(xn, x.size());
    ga = host(act, (size_t) R * E);
    double en = 0;
    for (int r = 0; r < R; ++r) {
        std::vector<double> xx(ra.begin() + r * E, ra.begin() + (r + 1) * E);
        const double ix = rms_inv(xx.data(), E);
        for (int i = 0; i < E; ++i) {
            const double want = xx[i] * ix * w2[i];
            en = std::max(en, std::fabs(want - rn[r * E + i]) + std::fabs(want - bf(ga[r * E + i])) / (std::fabs(want) + 1e-3) * 1e-3);
        }
    }
    expect(std::memcmp(ra.data(), rb.data(), ra.size() * 4) == 0 && en < 1e-4, "ffn_end with the next input (residual bitwise the same)", en);
    // microbench: one row each
    const auto time = [&](auto&& f) {
        for (int i = 0; i < 20; ++i) f();
        cudaDeviceSynchronize();
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 200; ++i) f();
        cudaDeviceSynchronize();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200;
    };
    const double t2 = time([&] { gelu_pack(dg, du, 1, F, FP, FP, act, nullptr); });
    const double t3 = time([&] { moe_inputs(dx, dw, (float) eps, 1, E, xr, xq, nullptr); });
    const double t4 = time([&] { ffn_end(fe, 1, E, nullptr); });
    std::printf("bench 1 row: gelu_pack %.1f us, moe_inputs %.1f us, ffn_end with the next input %.1f us\n", t2, t3, t4);
    for (void* q : {(void*) dx, (void*) dw, (void*) dw2, (void*) act, (void*) dg, (void*) du, (void*) xr, xq, (void*) dm,
                    (void*) de, (void*) dwt, (void*) dn1, (void*) dn2, (void*) dnp, (void*) dsc, (void*) xa, (void*) xb, (void*) xn})
        cudaFree(q);
}

// An MXFP8 expert layer at the model's geometry (hidden 2816, expert width 704, the down rows padded with zero columns to
// 768, the per-expert scale folded into the weights): the decode product (grouped experts on q8_1 rows) and the prompt
// product (the block-scaled tensor cores, E4M3 rows) against the plain reference (the weights' values, the rows unrounded,
// in double); the prompt product's gate/up and down against double on the very E4M3 rows it read; a token's outputs
}  // namespace

int main(int argc, char** argv) {
    bool fused_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") != 0) {
            std::printf("usage: gemma4_kernels_parity [--bench]\n");
            return 2;
        }
        fused_bench = true;
    }
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no CUDA device\n");
        return 77;
    }
    std::mt19937 rng(7);
    run_case({"window layer (256, 8 kv, window 64), ring wrapped, 5 rows", {16, 8, 256, 128, 64, false}, 203, 5}, rng, true);
    run_case({"window layer, 1 row", {16, 8, 256, 128, 64, false}, 150, 1}, rng, true);
    run_case({"full layer (512, 2 kv, rot 64, keys = values), 4 rows", {16, 2, 512, 64, 0, true}, 300, 4}, rng, true);
    run_case({"full layer, chunked keys (9,000 positions), 1 row", {16, 2, 512, 64, 0, true}, 9000, 16}, rng, true);
    batch_check(rng, {16, 8, 256, 128, 64, false}, "batch of two conversations = each alone (window layer)");
    batch_check(rng, {16, 2, 512, 64, 0, true}, "batch of two conversations = each alone (full layer)");
    prompt_case("prompt attention, window layer (window 64), ring wrapped, 200 rows", {16, 8, 256, 128, 64, false}, 333, 200,
                KvType::F16, rng);
    prompt_case("prompt attention, window layer, fp8 cache, 77 rows", {16, 8, 256, 128, 64, false}, 40, 77, KvType::F8, rng);
    prompt_case("prompt attention, full layer (keys = values), 300 rows", {16, 2, 512, 64, 0, true}, 1500, 300, KvType::F16, rng);
    prompt_case("prompt attention, full layer, fp8 cache, 129 rows", {16, 2, 512, 64, 0, true}, 0, 129, KvType::F8, rng);
    span_case("picture span, window layer (window 64), 40 rows after 90", {16, 8, 256, 128, 64, false}, 90, 40, rng);
    span_case("picture span, window layer, 280 rows after 1500", {16, 8, 256, 128, 1024, false}, 1500, 280, rng);
    span_case("picture span, window layer, 9 rows first", {16, 8, 256, 128, 64, false}, 0, 9, rng);
    span_case("picture span, full layer: bitwise as causal", {16, 2, 512, 64, 0, true}, 300, 280, rng);
    // the dense models' shapes: 12B full layers (16 query heads on one key head), 31B (32 query heads)
    run_case({"full layer (16x512, 1 kv: group 16, keys = values), 4 rows", {16, 1, 512, 64, 0, true}, 700, 4}, rng, true);
    run_case({"full layer (32x512, 4 kv, keys = values), chunked keys, 3 rows", {32, 4, 512, 64, 0, true}, 5000, 3}, rng, true);
    run_case({"window layer (32x256, 16 kv, window 64), 6 rows", {32, 16, 256, 128, 64, false}, 203, 6}, rng, true);
    batch_check(rng, {16, 1, 512, 64, 0, true}, "batch of two conversations = each alone (full layer, group 16)");
    prompt_case("prompt attention, full layer, group 16, 300 rows", {16, 1, 512, 64, 0, true}, 1500, 300, KvType::F16, rng);
    prompt_case("prompt attention, full layer, group 16, fp8 cache, 129 rows", {16, 1, 512, 64, 0, true}, 0, 129, KvType::F8,
                rng);
    prompt_case("prompt attention, full layer (32x512, 4 kv), 200 rows", {32, 4, 512, 64, 0, true}, 900, 200, KvType::F16, rng);
    prompt_case("prompt attention, window layer (32x256, 16 kv, window 64), 150 rows", {32, 16, 256, 128, 64, false}, 333, 150,
                KvType::F16, rng);
    nvfp4_decode_case("nvfp4 decode, window layer (256, 8 kv, window 64, cs>0), ring wrapped, 5 rows", {16, 8, 256, 128, 64, false}, 203, 5, rng);
    nvfp4_decode_case("nvfp4 decode, window layer (256, 8 kv, window 64, cs>0), 7 rows", {16, 8, 256, 128, 64, false}, 203, 7, rng);
    nvfp4_decode_case("nvfp4 decode, full layer (512, 2 kv, keys=values, cs>0), 4 rows", {16, 2, 512, 64, 0, true}, 300, 4, rng);
    nvfp4_decode_case("nvfp4 decode, full layer (512, 2 kv, keys=values, cs>0), 7 rows (RG=4)", {16, 2, 512, 64, 0, true}, 300, 7, rng);
    batch_check(rng, {16, 2, 512, 64, 0, true}, "batch nvfp4 R={2,5} = each alone (RG=4 vs RG=1)", KvType::F4, 2, 5);
    prompt_case("prompt attention, window layer, nvfp4 cache, 77 rows", {16, 8, 256, 128, 64, false}, 40, 77, KvType::F4, rng);
    prompt_case("prompt attention, full layer, nvfp4 cache, 129 rows", {16, 2, 512, 64, 0, true}, 0, 129, KvType::F4, rng);
    prompt_case("prompt attention, full layer, nvfp4 cache, 97 rows after 150", {16, 2, 512, 64, 0, true}, 150, 97, KvType::F4, rng);
    prompt_case("prompt attention, full layer, group 16, nvfp4 cache, 129 rows", {16, 1, 512, 64, 0, true}, 0, 129, KvType::F4, rng);
    prompt_case("prompt attention, full layer (32x512, 4 kv), nvfp4 cache, 129 rows after 200", {32, 4, 512, 64, 0, true}, 200, 129, KvType::F4, rng);
    glue_checks(rng);
    q_only_check(rng);
    fused_checks(rng);
    experts_mxfp8_checks(rng);
    planes_check("prompt passes over planes, 32x512 4 kv, 200 rows after 900", {32, 4, 512, 64, 0, true}, 900, 200, rng);
    planes_check("prompt passes over planes, 129 rows from position 0", {32, 4, 512, 64, 0, true}, 0, 129, rng);
    planes_check("prompt passes over planes, group 16, 77 rows after 333", {16, 1, 512, 64, 0, true}, 333, 77, rng);
    planes_check("prompt passes over planes, the KV pool's cells, 90 rows after 710", {32, 4, 512, 64, 0, true}, 710, 90, rng, 2048);
    gelu_quantize_checks(rng);
    bench(rng);
    ple_bench(rng);
    prompt_bench("window layer (16x256, 8 kv, window 1024) 2048 rows after 8192", {16, 8, 256, 128, 1024, false}, 8192, 2048, rng);
    prompt_bench("full layer (16x512, 2 kv, one cache) 2048 rows after 8192", {16, 2, 512, 64, 0, true}, 8192, 2048, rng);
    if (fused_bench) prompt_fused_bench(rng);
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
