// src/models/mistral5/kernels/kernels_parity.cpp - GPU parity of the Mistral 5 kernels (basalt/models/mistral5/kernels.hpp)
// against FP64 host references, the row-independence every kernel promises (a row's bits the same whether it runs alone,
// in a window or in a chunk), and one microbench line each for the kernels a prompt chunk spends its time in:
//   1. the wide residual: read_norm, write_streams; the glue: relu2, latent_combine, mtp_concat
//   2. the DeltaProduct: gdp_conv, gdp_prep and gdp_scan (one call against row by row, bitwise), gdp_gate_norm
//   3. the sparse MQA: kv_store (FP8, int8) and sdsa_attend over the stored rows; idx_prepare, idx_scores, idx_topk
//   4. the vision glue: v_qkv_rope, v_softmax_bf16, v_unfold2, v_swiglu
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace basalt::models::mistral5;

int g_fail = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++g_fail;
    }
}

std::vector<float> rnd(size_t n, float lo, float hi, unsigned seed) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = d(g);
    return v;
}

template <class T>
T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    cudaMalloc(&p, std::max<size_t>(h.size() * sizeof(T), 16));
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T>
T* zeros(size_t n) {
    T* p = nullptr;
    cudaMalloc(&p, std::max<size_t>(n * sizeof(T), 16));
    cudaMemset(p, 0, std::max<size_t>(n * sizeof(T), 16));
    return p;
}
template <class T>
std::vector<T> host(const T* p, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

// The largest |got - ref| / (|ref| + floor) over the values.
double rel_err(const std::vector<float>& got, const std::vector<double>& ref, double floor) {
    double m = 0;
    for (size_t i = 0; i < ref.size(); ++i) m = std::max(m, std::fabs(got[i] - ref[i]) / (std::fabs(ref[i]) + floor));
    return m;
}

float bf16_round(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    std::memcpy(&x, &u, 4);
    return x;
}

double sig(double x) { return 1.0 / (1.0 + std::exp(-x)); }

float e4m3(uint8_t c) {
    const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    const double v = e == 0 ? m / 8.0 * std::ldexp(1.0, -6) : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
    return (float) (s ? -v : v);
}
float bf16(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

template <class F>
double time_us(F&& f, int reps = 20) {
    f();
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) f();
    cudaDeviceSynchronize();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
}

// ---- 1. the wide residual and the glue -------------------------------------------------------------------------------
void test_residual() {
    const int R = 5, W = 3072;
    const float eps = 1e-5f, mf = 0.1f;
    auto st = rnd((size_t) R * kStreams * W, -2, 2, 1), lg = rnd(kStreams, -2, 2, 2), w = rnd(W, 0.5f, 1.5f, 3);
    auto up = rnd((size_t) R * W, -1, 1, 4), wl = rnd(kStreams, -1, 1, 5), rl = rnd(kStreams, -1, 1, 6);
    float *d_st = dev(st), *d_lg = dev(lg), *d_w = dev(w), *d_up = dev(up), *d_wl = dev(wl), *d_rl = dev(rl);
    float* d_out = zeros<float>((size_t) R * W);
    read_norm(d_st, d_lg, d_w, eps, R, W, d_out, nullptr);
    std::vector<double> ref((size_t) R * W);
    for (int r = 0; r < R; ++r) {
        double ss = 0;
        for (int i = 0; i < W; ++i) {
            double v = 0;
            for (int s = 0; s < kStreams; ++s) v += sig(lg[s]) * st[((size_t) r * kStreams + s) * W + i];
            ref[(size_t) r * W + i] = v;
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / W + eps);
        for (int i = 0; i < W; ++i) ref[(size_t) r * W + i] *= inv * w[i];
    }
    expect(rel_err(host(d_out, ref.size()), ref, 1e-2) < 1e-4, "read_norm");
    write_streams(d_st, d_up, d_wl, d_rl, mf, R, W, nullptr);
    std::vector<double> rs(st.size());
    for (int r = 0; r < R; ++r)
        for (int s = 0; s < kStreams; ++s)
            for (int i = 0; i < W; ++i) {
                const size_t at = ((size_t) r * kStreams + s) * W + i;
                rs[at] = st[at] * (1 - mf * sig(-rl[s])) + 2 * sig(wl[s]) * up[(size_t) r * W + i];
            }
    expect(rel_err(host(d_st, rs.size()), rs, 1e-2) < 1e-5, "write_streams");

    // relu2
    auto x = rnd(4096, -30, 30, 7);
    float *d_x = dev(x), *d_y = zeros<float>(x.size());
    relu2(d_x, d_y, (int64_t) x.size(), 16.f, nullptr);
    std::vector<double> r2(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const double v = std::max(16.0 * std::tanh(x[i] / 16.0), 0.0);
        r2[i] = v * v;
    }
    expect(rel_err(host(d_y, r2.size()), r2, 1e-3) < 1e-5, "relu2");

    // latent_combine over k = 10 slots of 768
    const int K = 10, L = 768;
    auto e = rnd((size_t) R * K * L, -1, 1, 8), wr = rnd((size_t) R * K, 0, 1, 9), nm = rnd(L, 0.5f, 1.5f, 10);
    float *d_e = dev(e), *d_wr = dev(wr), *d_nm = dev(nm), *d_lc = zeros<float>((size_t) R * L);
    latent_combine(d_e, d_wr, R, K, L, d_nm, eps, d_lc, nullptr);
    std::vector<double> lc((size_t) R * L);
    for (int r = 0; r < R; ++r) {
        double ss = 0;
        for (int i = 0; i < L; ++i) {
            double v = 0;
            for (int j = 0; j < K; ++j) v += (double) wr[(size_t) r * K + j] * e[((size_t) r * K + j) * L + i];
            lc[(size_t) r * L + i] = v;
            ss += v * v;
        }
        for (int i = 0; i < L; ++i) lc[(size_t) r * L + i] *= nm[i] / std::sqrt(ss / L + eps);
    }
    expect(rel_err(host(d_lc, lc.size()), lc, 1e-2) < 1e-4, "latent_combine");

    // mtp_concat
    auto he = rnd((size_t) R * W, -1, 1, 11), hh = rnd((size_t) R * W, -3, 3, 12);
    float *d_he = dev(he), *d_hh = dev(hh), *d_cat = zeros<float>((size_t) R * 2 * W);
    mtp_concat(d_he, d_hh, d_w, d_w, eps, R, W, d_cat, nullptr);
    std::vector<double> cat((size_t) R * 2 * W);
    for (int r = 0; r < R; ++r) {
        double se = 0, sh = 0;
        for (int i = 0; i < W; ++i) {
            se += (double) he[(size_t) r * W + i] * he[(size_t) r * W + i];
            sh += (double) hh[(size_t) r * W + i] * hh[(size_t) r * W + i];
        }
        for (int i = 0; i < W; ++i) {
            cat[(size_t) r * 2 * W + i] = he[(size_t) r * W + i] / std::sqrt(se / W + eps) * w[i];
            cat[(size_t) r * 2 * W + W + i] = hh[(size_t) r * W + i] / std::sqrt(sh / W + eps) * w[i];
        }
    }
    expect(rel_err(host(d_cat, cat.size()), cat, 1e-2) < 1e-4, "mtp_concat");
    for (void* p : {(void*) d_st, (void*) d_lg, (void*) d_w, (void*) d_up, (void*) d_wl, (void*) d_rl, (void*) d_out,
                    (void*) d_x, (void*) d_y, (void*) d_e, (void*) d_wr, (void*) d_nm, (void*) d_lc, (void*) d_he,
                    (void*) d_hh, (void*) d_cat})
        cudaFree(p);
}

// ---- 2. the DeltaProduct --------------------------------------------------------------------------------------------
void test_gdp() {
    GdpShape s;
    s.heads = 4;   // the release's 24 heads are 24 of these; fewer keep the host reference short
    const int R = 37, C = s.conv_cols(), H = s.heads, N = s.n, ABW = H * (1 + N);
    const int64_t ld = C + 64;
    auto proj = rnd((size_t) R * ld, -1, 1, 21), w = rnd((size_t) C * s.conv, -0.5f, 0.5f, 22);
    auto st0 = rnd((size_t) (s.conv - 1) * C, -1, 1, 23);
    auto ab = rnd((size_t) R * ABW, -2, 2, 24), alog = rnd(H, -1, 1, 25), dtb = rnd(H, -1, 1, 26);
    auto S0 = rnd((size_t) H * kGdpV * kGdpK, -0.2f, 0.2f, 27);
    float *d_proj = dev(proj), *d_w = dev(w), *d_st0 = dev(st0), *d_ab = dev(ab), *d_al = dev(alog), *d_dt = dev(dtb);
    float* d_conv = zeros<float>((size_t) R * C);
    gdp_conv(d_proj, ld, d_w, d_st0, R, s, d_conv, nullptr);
    const auto conv = host(d_conv, (size_t) R * C);
    std::vector<double> cref((size_t) R * C);
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c) {
            double a = 0;
            for (int j = 0; j < s.conv; ++j) {
                const int t = r - (s.conv - 1) + j;
                a += (double) w[(size_t) c * s.conv + j] * (t >= 0 ? proj[(size_t) t * ld + c] : st0[(size_t) (s.conv - 1 + t) * C + c]);
            }
            cref[(size_t) r * C + c] = a * sig(a);
        }
    expect(rel_err(conv, cref, 1e-2) < 1e-5, "gdp_conv");

    // the scan: FP64 reference from the GPU's conv rows
    std::vector<double> S(S0.begin(), S0.end()), oref((size_t) R * H * kGdpV);
    const int qc = H * kGdpK, kc = H * N * kGdpK;
    for (int r = 0; r < R; ++r) {
        const float* cr = conv.data() + (size_t) r * C;
        for (int h = 0; h < H; ++h) {
            const double sp = std::log1p(std::exp((double) ab[(size_t) r * ABW + h] + dtb[h]));
            const double decay = std::exp(-std::exp((double) alog[h]) * sp);
            double* Sh = S.data() + (size_t) h * kGdpV * kGdpK;
            for (int i = 0; i < kGdpV * kGdpK; ++i) Sh[i] *= decay;
            for (int j = 0; j < N; ++j) {
                const float* kr = cr + qc + ((size_t) h * N + j) * kGdpK;
                double kk = 0;
                for (int i = 0; i < kGdpK; ++i) kk += (double) kr[i] * kr[i];
                const double kinv = 1.0 / std::sqrt(kk + 1e-6);
                const double beta = sig(ab[(size_t) r * ABW + H + h * N + j]);
                for (int v = 0; v < kGdpV; ++v) {
                    double sk = 0;
                    for (int i = 0; i < kGdpK; ++i) sk += Sh[v * kGdpK + i] * kr[i] * kinv;
                    const double d = beta * (cr[qc + kc + ((size_t) h * N + j) * kGdpV + v] - sk);
                    for (int i = 0; i < kGdpK; ++i) Sh[v * kGdpK + i] += d * kr[i] * kinv;
                }
            }
            const float* qr = cr + (size_t) h * kGdpK;
            double qq = 0;
            for (int i = 0; i < kGdpK; ++i) qq += (double) qr[i] * qr[i];
            const double qinv = 1.0 / std::sqrt(qq + 1e-6);
            for (int v = 0; v < kGdpV; ++v) {
                double o = 0;
                for (int i = 0; i < kGdpK; ++i) o += Sh[v * kGdpK + i] * qr[i] * qinv;
                oref[((size_t) r * H + h) * kGdpV + v] = o / std::sqrt((double) kGdpK);
            }
        }
    }
    float* d_S = dev(S0);
    float* d_out = zeros<float>((size_t) R * H * kGdpV);
    gdp_prep(d_conv, d_ab, ABW, d_al, d_dt, R, s, nullptr);
    gdp_scan(d_conv, d_ab, ABW, d_S, d_S, R, s, d_out, nullptr);
    const auto out = host(d_out, oref.size());
    expect(rel_err(out, oref, 1e-2) < 1e-3, "gdp_scan output");
    expect(rel_err(host(d_S, S.size()), S, 1e-2) < 1e-3, "gdp_scan state");
    // row by row from the same state: the same bits
    float* d_S1 = dev(S0);
    float* d_o1 = zeros<float>(oref.size());
    for (int r = 0; r < R; ++r)
        gdp_scan(d_conv + (size_t) r * C, d_ab + (size_t) r * ABW, ABW, d_S1, d_S1, 1, s,
                 d_o1 + (size_t) r * H * kGdpV, nullptr);
    expect(host(d_o1, oref.size()) == out, "gdp_scan row by row is bitwise the call");
    expect(host(d_S1, S.size()) == host(d_S, S.size()), "gdp_scan state row by row is bitwise the call");

    // the gated group norm
    auto gate = rnd((size_t) R * ld, -2, 2, 28), gw = rnd((size_t) H * kGdpV, 0.5f, 1.5f, 29);
    float *d_g = dev(gate), *d_gw = dev(gw), *d_y = zeros<float>(oref.size());
    gdp_gate_norm(d_out, d_g, ld, d_gw, 1e-5f, R, s, d_y, nullptr);
    std::vector<double> yref(oref.size());
    for (int r = 0; r < R; ++r)
        for (int h = 0; h < H; ++h) {
            double t[kGdpV], ss = 0;
            for (int v = 0; v < kGdpV; ++v) {
                const double g = gate[(size_t) r * ld + h * kGdpV + v];
                t[v] = out[((size_t) r * H + h) * kGdpV + v] * g * sig(g);
                ss += t[v] * t[v];
            }
            for (int v = 0; v < kGdpV; ++v) yref[((size_t) r * H + h) * kGdpV + v] = t[v] / std::sqrt(ss / kGdpV + 1e-5) * gw[h * kGdpV + v];
        }
    expect(rel_err(host(d_y, yref.size()), yref, 1e-2) < 1e-4, "gdp_gate_norm");

    // microbench: a 2,048-row chunk of the release's 24 heads
    GdpShape full;
    const int RB = 2048, CB = full.conv_cols(), AB = full.heads * (1 + full.n);
    float *b_conv = dev(rnd((size_t) RB * CB, -1, 1, 30)), *b_ab = dev(rnd((size_t) RB * AB, -2, 2, 31));
    float *b_al = dev(rnd(full.heads, -1, 1, 32)), *b_dt = dev(rnd(full.heads, -1, 1, 33));
    float *b_S = zeros<float>((size_t) full.heads * kGdpV * kGdpK), *b_o = zeros<float>((size_t) RB * full.heads * kGdpV);
    gdp_prep(b_conv, b_ab, AB, b_al, b_dt, RB, full, nullptr);
    std::printf("bench gdp_prep 2048 rows x 24 heads: %.0f us\n",
                time_us([&] { gdp_prep(b_conv, b_ab, AB, b_al, b_dt, RB, full, nullptr); }, 5));
    std::printf("bench gdp_scan 2048 rows x 24 heads: %.0f us\n",
                time_us([&] { gdp_scan(b_conv, b_ab, AB, b_S, b_S, RB, full, b_o, nullptr); }, 5));
    for (void* p : {(void*) d_proj, (void*) d_w, (void*) d_st0, (void*) d_ab, (void*) d_al, (void*) d_dt, (void*) d_conv,
                    (void*) d_S, (void*) d_out, (void*) d_S1, (void*) d_o1, (void*) d_g, (void*) d_gw, (void*) d_y,
                    (void*) b_conv, (void*) b_ab, (void*) b_al, (void*) b_dt, (void*) b_S, (void*) b_o})
        cudaFree(p);
}

// ---- 3. the sparse MQA ------------------------------------------------------------------------------------------------
// The value of element i of part (0 key, 1 value) of a host copy of a cache row.
double kv_host(const uint8_t* row, int part, int i, KvFmt f) {
    float s;
    std::memcpy(&s, row + 2 * kSdsaHeadDim + 4 * (part * 2 + (i >> 7)), 4);
    const uint8_t c = row[part * 256 + i];
    return (f == KvFmt::Fp8 ? e4m3(c) : (float) (int8_t) c) * (double) s;
}

void test_sdsa(KvFmt fmt) {
    const char* tag = fmt == KvFmt::Fp8 ? "fp8" : "int8";
    const int P = 300, heads = 16, D = kSdsaHeadDim, topk = 64, R = 6;
    const int64_t ld = 2 * D + 32;
    auto kv = rnd((size_t) P * ld, -3, 3, 41);
    std::vector<int32_t> pos(P);
    std::iota(pos.begin(), pos.end(), 0);
    SdsaCache c;
    c.fmt = fmt;
    c.kv = zeros<uint8_t>((size_t) P * kv_row_bytes(fmt));
    c.idx = zeros<uint8_t>((size_t) P * kIdxRowBytes);
    float* d_kv = dev(kv);
    int32_t* d_pos = dev(pos);
    kv_store(d_kv, d_kv + D, ld, d_pos, P, c, nullptr);
    const auto rows = host(c.kv, (size_t) P * kv_row_bytes(fmt));
    double qerr = 0;
    for (int p = 0; p < P; ++p)
        for (int part = 0; part < 2; ++part)
            for (int i = 0; i < D; ++i) {
                const double ref = kv[(size_t) p * ld + part * D + i];
                qerr = std::max(qerr, std::fabs(kv_host(rows.data() + (size_t) p * kv_row_bytes(fmt), part, i, fmt) - ref));
            }
    std::printf("kv_store %s: max |stored - value| %.4f\n", tag, qerr);
    expect(qerr < (fmt == KvFmt::Fp8 ? 0.26 : 0.013), "kv_store rounding");

    // rows at the last positions, a selection of every other key for the rows past top_k
    std::vector<int32_t> qpos = {3, 63, 64, 150, 298, 299};
    auto q = rnd((size_t) R * heads * D, -1, 1, 42);
    std::vector<int32_t> sel((size_t) R * topk, 0);
    for (int r = 0; r < R; ++r)
        for (int j = 0; j < topk; ++j) sel[(size_t) r * topk + j] = std::min(j * 2, qpos[r]);
    float* d_q = dev(q);
    int32_t *d_qp = dev(qpos), *d_sel = dev(sel);
    const float scale = 1.0f / 16.0f;
    void* scr = zeros<uint8_t>(attn_scratch_bytes(R, heads, topk, P));
    float* d_o = zeros<float>((size_t) R * heads * D);
    sdsa_attend(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, c, P, scr, d_o, nullptr);
    const auto o = host(d_o, (size_t) R * heads * D);
    std::vector<double> oref(o.size());
    for (int r = 0; r < R; ++r) {
        std::vector<int> keys;
        if (qpos[r] + 1 > topk) keys.assign(sel.begin() + (size_t) r * topk, sel.begin() + (size_t) (r + 1) * topk);
        else for (int k = 0; k <= qpos[r]; ++k) keys.push_back(k);
        for (int h = 0; h < heads; ++h) {
            std::vector<double> sc(keys.size());
            double mx = -1e300;
            for (size_t j = 0; j < keys.size(); ++j) {
                const uint8_t* row = rows.data() + (size_t) keys[j] * kv_row_bytes(fmt);
                double d = 0;
                for (int i = 0; i < D; ++i) d += bf16_round(q[((size_t) r * heads + h) * D + i]) * kv_host(row, 0, i, fmt);
                sc[j] = d * scale;
                mx = std::max(mx, sc[j]);
            }
            double sum = 0;
            for (double& v : sc) sum += (v = std::exp(v - mx));
            for (int i = 0; i < D; ++i) {
                double a = 0;
                for (size_t j = 0; j < keys.size(); ++j)
                    a += sc[j] * kv_host(rows.data() + (size_t) keys[j] * kv_row_bytes(fmt), 1, i, fmt);
                oref[((size_t) r * heads + h) * D + i] = a / sum;
            }
        }
    }
    // the query rounds to BF16 and each probability x value scale to BF16: a few parts in a thousand of the values' scale
    const double aerr = rel_err(o, oref, 1.0);
    std::printf("sdsa_attend %s: max rel err %.2e\n", tag, aerr);
    // each row alone: the same bits
    bool same = true;
    for (int r = 0; r < R; ++r) {
        sdsa_attend(d_q + (size_t) r * heads * D, (int64_t) heads * D, d_qp + r, d_sel + (size_t) r * topk, 1, heads, topk,
                    scale, c, P, scr, d_o, nullptr);
        const auto one = host(d_o, (size_t) heads * D);
        same = same && std::equal(one.begin(), one.end(), o.begin() + (size_t) r * heads * D);
    }
    expect(same, "sdsa_attend row alone is bitwise the window");

    // the indexer: keys and queries prepared, scores against FP64 over the stored codes, the top-k of those scores
    if (fmt == KvFmt::Fp8) {
        const int ih = 4, itop = 32;
        auto kw = rnd((size_t) P * (kIdxDim + ih), -2, 2, 43), kn = rnd(kIdxDim, 0.5f, 1.5f, 44), kb = rnd(kIdxDim, -0.1f, 0.1f, 45);
        auto iq = rnd((size_t) P * ih * kIdxDim, -2, 2, 46);
        float *d_kw = dev(kw), *d_kn = dev(kn), *d_kb = dev(kb), *d_iq = dev(iq);
        float *d_qf = zeros<float>((size_t) P * ih * kIdxDim), *d_qw = zeros<float>((size_t) P * ih);
        idx_prepare(d_iq, d_kw, kIdxDim + ih, d_kn, d_kb, 1e-6f, d_pos, P, ih, 0.125f, c, d_qf, d_qw, nullptr);
        const auto irow = host(c.idx, (size_t) P * kIdxRowBytes);
        const auto qf = host(d_qf, (size_t) P * ih * kIdxDim), qw = host(d_qw, (size_t) P * ih);
        const int64_t lds = P;
        float* d_sc = zeros<float>((size_t) P * lds);
        idx_scores(d_qf, d_qw, d_pos, P, ih, itop, c, P, d_sc, lds, nullptr);
        const auto sc = host(d_sc, (size_t) P * lds);
        std::vector<double> sref, sgot;
        for (int r = itop; r < P; r += 17)
            for (int k = 0; k <= r; ++k) {
                const uint8_t* row = irow.data() + (size_t) k * kIdxRowBytes;
                float ks;
                std::memcpy(&ks, row + kIdxDim, 4);
                double s = 0;
                for (int h = 0; h < ih; ++h) {
                    double d = 0;
                    for (int i = 0; i < kIdxDim; ++i) d += (double) qf[((size_t) r * ih + h) * kIdxDim + i] * e4m3(row[i]);
                    s += qw[(size_t) r * ih + h] * std::max(d, 0.0) * ks;
                }
                sref.push_back(s);
                sgot.push_back(sc[(size_t) r * lds + k]);
            }
        expect(rel_err(std::vector<float>(sgot.begin(), sgot.end()), sref, 1e-1) < 1e-4, "idx_scores");
        {   // a row alone: the same bits
            float* d_one = zeros<float>((size_t) lds);
            bool same_s = true;
            for (int r = itop; r < P; r += 37) {
                idx_scores(d_qf + (size_t) r * ih * kIdxDim, d_qw + (size_t) r * ih, d_pos + r, 1, ih, itop, c, P, d_one, lds, nullptr);
                const auto one = host(d_one, (size_t) r + 1);
                same_s = same_s && std::equal(one.begin(), one.end(), sc.begin() + (size_t) r * lds);
            }
            expect(same_s, "idx_scores row alone is bitwise the window");
            cudaFree(d_one);
        }
        int32_t* d_isel = zeros<int32_t>((size_t) P * itop);
        idx_topk(d_sc, lds, d_pos, P, itop, P, d_isel, nullptr, nullptr);
        const auto isel = host(d_isel, (size_t) P * itop);
        bool ok = true;
        for (int r = itop; r < P; ++r) {   // the larger score first, the lower position on a tie, in position order
            std::vector<int> k(r + 1);
            std::iota(k.begin(), k.end(), 0);
            std::stable_sort(k.begin(), k.end(), [&](int a, int b) { return sc[(size_t) r * lds + a] > sc[(size_t) r * lds + b]; });
            k.resize(itop);
            std::sort(k.begin(), k.end());
            ok = ok && std::equal(k.begin(), k.end(), isel.begin() + (size_t) r * itop);
        }
        expect(ok, "idx_topk");
        // microbench: 2,048 rows at the end of 16,384 keys
        const int64_t BK = 16384;
        const int BR = 2048;
        SdsaCache bc;
        bc.kv = zeros<uint8_t>((size_t) BK * kv_row_bytes(KvFmt::Fp8));
        bc.idx = zeros<uint8_t>((size_t) BK * kIdxRowBytes);
        std::vector<int32_t> bp(BR);
        for (int r = 0; r < BR; ++r) bp[r] = (int32_t) (BK - BR + r);
        int32_t* d_bp = dev(bp);
        float *b_qf = dev(rnd((size_t) BR * ih * kIdxDim, -1, 1, 47)), *b_qw = dev(rnd((size_t) BR * ih, 0, 1, 48));
        float* b_sc = zeros<float>((size_t) BR * BK);
        int32_t* b_sel = zeros<int32_t>((size_t) BR * 2048);
        float *b_q = dev(rnd((size_t) BR * heads * D, -1, 1, 49)), *b_o = zeros<float>((size_t) BR * heads * D);
        void* b_scr = zeros<uint8_t>(attn_scratch_bytes(BR, heads, 2048, BK));
        std::printf("bench idx_scores 2048 rows x 16384 keys: %.0f us\n",
                    time_us([&] { idx_scores(b_qf, b_qw, d_bp, BR, ih, 2048, bc, BK, b_sc, BK, nullptr); }, 3));
        std::printf("bench idx_topk 2048 rows x 16384 keys: %.0f us\n",
                    time_us([&] { idx_topk(b_sc, BK, d_bp, BR, 2048, BK, b_sel, nullptr, nullptr); }, 3));
        std::printf("bench sdsa_attend 2048 rows x 2048 keys x 16 heads: %.0f us\n",
                    time_us([&] { sdsa_attend(b_q, (int64_t) heads * D, d_bp, b_sel, BR, heads, 2048, scale, bc, BK, b_scr, b_o, nullptr); }, 3));
        {   // a decode window at a long context: its rows are the last positions of 131,072 keys
            const int64_t LK = 131072;
            const int jh = 4;
            SdsaCache lc;
            lc.kv = zeros<uint8_t>((size_t) LK * kv_row_bytes(KvFmt::Fp8));
            lc.idx = zeros<uint8_t>((size_t) LK * kIdxRowBytes);
            for (const int LR : {1, 6, 16}) {
                std::vector<int32_t> lp(LR), ls((size_t) LR * 2048);
                for (int r = 0; r < LR; ++r) lp[r] = (int32_t) (LK - LR + r);
                for (int r = 0; r < LR; ++r)
                    for (int j = 0; j < 2048; ++j) ls[(size_t) r * 2048 + j] = (int32_t) (j * (LK / 2048));
                int32_t *d_lp = dev(lp), *d_ls = dev(ls);
                float *l_qf = dev(rnd((size_t) LR * jh * kIdxDim, -1, 1, 51)), *l_qw = dev(rnd((size_t) LR * jh, 0, 1, 52));
                float* l_sc = dev(rnd((size_t) LR * LK, -1, 1, 53));
                int32_t* l_sel = zeros<int32_t>((size_t) LR * 2048);
                float *l_q = dev(rnd((size_t) LR * heads * D, -1, 1, 54)), *l_o = zeros<float>((size_t) LR * heads * D);
                void* l_scr = zeros<uint8_t>(attn_scratch_bytes(LR, heads, 2048, LK));
                void* l_top = zeros<uint8_t>(idx_topk_scratch_bytes(LR, 2048, LK));
                std::printf("bench decode %2d rows x 131072 keys: idx_scores %.0f us, idx_topk %.0f us, sdsa_attend %.0f us\n", LR,
                            time_us([&] { idx_scores(l_qf, l_qw, d_lp, LR, jh, 2048, lc, LK, l_sc, LK, nullptr); }, 10),
                            time_us([&] { idx_topk(l_sc, LK, d_lp, LR, 2048, LK, l_sel, l_top, nullptr); }, 10),
                            time_us([&] { sdsa_attend(l_q, (int64_t) heads * D, d_lp, d_ls, LR, heads, 2048, scale, lc, LK, l_scr, l_o, nullptr); }, 10));
                for (void* p : {(void*) d_lp, (void*) d_ls, (void*) l_qf, (void*) l_qw, (void*) l_sc, (void*) l_sel, (void*) l_q, (void*) l_o, l_scr, l_top})
                    cudaFree(p);
            }
            cudaFree(lc.kv);
            cudaFree(lc.idx);
        }
        for (void* p : {(void*) d_kw, (void*) d_kn, (void*) d_kb, (void*) d_iq, (void*) d_qf, (void*) d_qw, (void*) d_sc,
                        (void*) d_isel, (void*) bc.kv, (void*) bc.idx, (void*) d_bp, (void*) b_qf, (void*) b_qw,
                        (void*) b_sc, (void*) b_sel, (void*) b_q, (void*) b_o, b_scr})
            cudaFree(p);
    }
    for (void* p : {(void*) c.kv, (void*) c.idx, (void*) d_kv, (void*) d_pos, (void*) d_q, (void*) d_qp, (void*) d_sel, scr,
                    (void*) d_o})
        cudaFree(p);
}

// The top-k of long rows over several blocks: the keys the reference takes, in position order, and the same keys as one block
// a row (`wide` rows fill any card, so those take the whole-row kernel).
void test_topk_split() {
    const int top_k = 2048, wide = 512;
    const int64_t LK = 200000;
    // Prompt scratch is sized for a full pass but reused for the last, possibly much shorter, pass.
    const size_t capacity = idx_topk_scratch_bytes(wide, top_k, LK);
    bool fits = capacity > 0;
    for (int rows = 1; rows < wide; ++rows) fits = fits && idx_topk_scratch_bytes(rows, top_k, LK) <= capacity;
    expect(fits, "idx_topk scratch covers every partial pass");
    if (!fits) return;
    struct Case {
        const char* name;
        int64_t n;
        int kind;
    };
    for (const Case cs : {Case{"random", 200000, 0}, Case{"ties", 150001, 1}, Case{"ties above the rest", 66000, 2},
                          Case{"two chunks", 40000, 0}, Case{"one chunk", 20000, 0}}) {
        auto v = rnd((size_t) LK, -1, 1, 70 + cs.kind);
        if (cs.kind == 1)
            for (auto& x : v) x = std::floor(x * 8.f) / 8.f;
        if (cs.kind == 2)
            for (size_t i = 0; i < v.size(); i += 13) v[i] = 2.f;
        float* d_s = dev(v);
        const std::vector<int32_t> p1(1, (int32_t) (cs.n - 1)), pw(wide, (int32_t) (cs.n - 1));
        int32_t *d_p1 = dev(p1), *d_pw = dev(pw);
        int32_t *d_a = zeros<int32_t>(top_k), *d_b = zeros<int32_t>((size_t) wide * top_k);
        void* scr = zeros<uint8_t>(capacity);
        idx_topk(d_s, 0, d_p1, 1, top_k, LK, d_a, scr, nullptr);
        idx_topk(d_s, 0, d_pw, wide, top_k, LK, d_b, nullptr, nullptr);
        cudaDeviceSynchronize();
        const auto a = host(d_a, (size_t) top_k), b = host(d_b, (size_t) wide * top_k);
        std::vector<int> k((size_t) cs.n);
        std::iota(k.begin(), k.end(), 0);
        std::stable_sort(k.begin(), k.end(), [&](int x, int y) { return v[(size_t) x] > v[(size_t) y]; });
        k.resize(top_k);
        std::sort(k.begin(), k.end());
        bool one = true;
        for (int r = 0; r < wide; ++r) one = one && std::equal(a.begin(), a.end(), b.begin() + (size_t) r * top_k);
        expect(std::equal(k.begin(), k.end(), a.begin()), (std::string("idx_topk over blocks matches the reference: ") + cs.name).c_str());
        expect(one, (std::string("idx_topk over blocks is the whole-row kernel's: ") + cs.name).c_str());
        for (void* p : {(void*) d_s, (void*) d_p1, (void*) d_pw, (void*) d_a, (void*) d_b, scr}) cudaFree(p);
    }
}

// Several slots in one call: the rows of each segment write and read their own cache, and every result is bitwise what the
// one-cache calls give that segment alone.
void test_segments() {
    const int heads = 16, D = kSdsaHeadDim, ih = 4, top_k = 64, ns = 3, R = 6;
    const int lens[ns] = {3000, 5000, 9000};   // keys a slot holds; the call's rows are its last ones
    const int nr[ns] = {1, 3, 2};
    const int64_t kld = 2 * D + 32, MK = 9000, kwld = kIdxDim + ih;
    const size_t kvb = kv_row_bytes(KvFmt::Fp8);
    SdsaCache one[ns], tab[ns];
    std::vector<Seg> segs(ns);
    std::vector<int32_t> cpos;
    std::vector<float> ckv, ckw, ciq, cqf, cqw;   // the call's rows: inputs, and the one-cache calls' indexer outputs
    int row0 = 0;
    for (int sg = 0; sg < ns; ++sg) {
        const int N = lens[sg];
        auto kv = rnd((size_t) N * kld, -3, 3, 100 + sg), kw = rnd((size_t) N * kwld, -2, 2, 110 + sg);
        auto iq = rnd((size_t) N * ih * kIdxDim, -2, 2, 120 + sg), kn = rnd(kIdxDim, 0.5f, 1.5f, 130), kb = rnd(kIdxDim, -0.1f, 0.1f, 131);
        std::vector<int32_t> pos(N);
        std::iota(pos.begin(), pos.end(), 0);
        float *d_kv = dev(kv), *d_kw = dev(kw), *d_iq = dev(iq), *d_kn = dev(kn), *d_kb = dev(kb);
        int32_t* d_pos = dev(pos);
        float *d_qf = zeros<float>((size_t) N * ih * kIdxDim), *d_qw = zeros<float>((size_t) N * ih);
        one[sg].kv = zeros<uint8_t>((size_t) N * kvb);
        one[sg].idx = zeros<uint8_t>((size_t) N * kIdxRowBytes);
        kv_store(d_kv, d_kv + D, kld, d_pos, N, one[sg], nullptr);
        idx_prepare(d_iq, d_kw, kwld, d_kn, d_kb, 1e-6f, d_pos, N, ih, 0.125f, one[sg], d_qf, d_qw, nullptr);
        cudaDeviceSynchronize();
        const auto qf = host(d_qf, (size_t) N * ih * kIdxDim), qw = host(d_qw, (size_t) N * ih);
        for (int j = N - nr[sg]; j < N; ++j) {
            cpos.push_back(j);
            ckv.insert(ckv.end(), kv.begin() + (size_t) j * kld, kv.begin() + (size_t) (j + 1) * kld);
            ckw.insert(ckw.end(), kw.begin() + (size_t) j * kwld, kw.begin() + (size_t) (j + 1) * kwld);
            ciq.insert(ciq.end(), iq.begin() + (size_t) j * ih * kIdxDim, iq.begin() + (size_t) (j + 1) * ih * kIdxDim);
            cqf.insert(cqf.end(), qf.begin() + (size_t) j * ih * kIdxDim, qf.begin() + (size_t) (j + 1) * ih * kIdxDim);
            cqw.insert(cqw.end(), qw.begin() + (size_t) j * ih, qw.begin() + (size_t) (j + 1) * ih);
        }
        segs[sg] = {row0, nr[sg]};
        row0 += nr[sg];
        // the segment's own cache for the table call: the slot's keys but for the call's rows
        tab[sg].kv = zeros<uint8_t>((size_t) N * kvb);
        tab[sg].idx = zeros<uint8_t>((size_t) N * kIdxRowBytes);
        cudaMemcpy(tab[sg].kv, one[sg].kv, (size_t) (N - nr[sg]) * kvb, cudaMemcpyDeviceToDevice);
        cudaMemcpy(tab[sg].idx, one[sg].idx, (size_t) (N - nr[sg]) * kIdxRowBytes, cudaMemcpyDeviceToDevice);
        for (void* q : {(void*) d_kv, (void*) d_kw, (void*) d_iq, (void*) d_kn, (void*) d_kb, (void*) d_pos, (void*) d_qf, (void*) d_qw})
            cudaFree(q);
    }
    auto same = [](const void* a, const void* b, size_t n) {
        std::vector<uint8_t> x(n), y(n);
        cudaMemcpy(x.data(), a, n, cudaMemcpyDeviceToHost);
        cudaMemcpy(y.data(), b, n, cudaMemcpyDeviceToHost);
        return x == y;
    };
    std::vector<SdsaCache> tabs(tab, tab + ns);
    SdsaRows rows;
    rows.segs = dev(segs);
    rows.caches = dev(tabs);
    rows.nseg = ns;
    rows.max_rows = 3;
    auto kn = rnd(kIdxDim, 0.5f, 1.5f, 130), kb = rnd(kIdxDim, -0.1f, 0.1f, 131);
    float *d_kn = dev(kn), *d_kb = dev(kb), *d_ckv = dev(ckv), *d_ckw = dev(ckw), *d_ciq = dev(ciq);
    int32_t* d_cpos = dev(cpos);
    float *d_qf = zeros<float>((size_t) R * ih * kIdxDim), *d_qw = zeros<float>((size_t) R * ih);
    kv_store(d_ckv, d_ckv + D, kld, d_cpos, R, rows, nullptr);
    idx_prepare(d_ciq, d_ckw, kwld, d_kn, d_kb, 1e-6f, d_cpos, R, ih, 0.125f, rows, d_qf, d_qw, nullptr);
    cudaDeviceSynchronize();
    bool caches = true;
    for (int sg = 0; sg < ns; ++sg)
        caches = caches && same(tab[sg].kv, one[sg].kv, (size_t) lens[sg] * kvb) && same(tab[sg].idx, one[sg].idx, (size_t) lens[sg] * kIdxRowBytes);
    expect(caches, "segments: kv_store and idx_prepare write each slot's cache as the one-cache calls");
    expect(host(d_qf, cqf.size()) == cqf && host(d_qw, cqw.size()) == cqw, "segments: idx_prepare's query codes and weights");
    // the scores of the rows, whole and per segment
    float *d_st = zeros<float>((size_t) R * MK), *d_so = zeros<float>((size_t) R * MK);
    idx_scores(d_qf, d_qw, d_cpos, R, ih, top_k, rows, MK, d_st, MK, nullptr);
    for (int sg = 0; sg < ns; ++sg) {
        const int r0 = segs[sg].row0;
        idx_scores(d_qf + (size_t) r0 * ih * kIdxDim, d_qw + (size_t) r0 * ih, d_cpos + r0, nr[sg], ih, top_k, one[sg], MK,
                   d_so + (size_t) r0 * MK, MK, nullptr);
    }
    cudaDeviceSynchronize();
    expect(same(d_st, d_so, (size_t) R * MK * 4), "segments: idx_scores");
    // the attention over the chosen keys
    int32_t* d_sel = zeros<int32_t>((size_t) R * top_k);
    idx_topk(d_st, MK, d_cpos, R, top_k, MK, d_sel, nullptr, nullptr);
    float* d_q = dev(rnd((size_t) R * heads * D, -1, 1, 140));
    float *d_ot = zeros<float>((size_t) R * heads * D), *d_oo = zeros<float>((size_t) R * heads * D);
    void* scr = zeros<uint8_t>(attn_scratch_bytes(R, heads, top_k, MK));
    const float scale = 1.0f / 16.0f;
    sdsa_attend(d_q, (int64_t) heads * D, d_cpos, d_sel, R, heads, top_k, scale, rows, MK, scr, d_ot, nullptr);
    for (int sg = 0; sg < ns; ++sg) {
        const int r0 = segs[sg].row0;
        sdsa_attend(d_q + (size_t) r0 * heads * D, (int64_t) heads * D, d_cpos + r0, d_sel + (size_t) r0 * top_k, nr[sg], heads, top_k,
                    scale, one[sg], MK, scr, d_oo + (size_t) r0 * heads * D, nullptr);
    }
    cudaDeviceSynchronize();
    expect(same(d_ot, d_oo, (size_t) R * heads * D * 4), "segments: sdsa_attend");
    for (int sg = 0; sg < ns; ++sg)
        for (void* q : {(void*) one[sg].kv, (void*) one[sg].idx, (void*) tab[sg].kv, (void*) tab[sg].idx}) cudaFree(q);
    for (void* q : {(void*) rows.segs, (void*) rows.caches, (void*) d_kn, (void*) d_kb, (void*) d_ckv, (void*) d_ckw, (void*) d_ciq,
                    (void*) d_cpos, (void*) d_qf, (void*) d_qw, (void*) d_st, (void*) d_so, (void*) d_sel, (void*) d_q, (void*) d_ot,
                    (void*) d_oo, scr})
        cudaFree(q);
}

// Several slots in one DeltaProduct call: every result is bitwise what the one-slot calls give each slot alone.
void test_gdp_segments() {
    const GdpShape s;
    const int ns = 3, R = 6, nr[ns] = {1, 3, 2};
    const int64_t cols = s.conv_cols(), ld = cols + 96, abw = (int64_t) s.heads * (1 + s.n), sf = (int64_t) s.heads * kGdpV * kGdpK;
    const int64_t cs = (int64_t) (s.conv - 1) * cols, ov = (int64_t) s.heads * kGdpV;
    auto proj = rnd((size_t) R * ld, -1, 1, 150), ab = rnd((size_t) R * abw, -1, 1, 151);
    auto w = rnd((size_t) cols * s.conv, -0.5f, 0.5f, 152), a_log = rnd(s.heads, -1, 0.5f, 153), dt = rnd(s.heads, -0.5f, 0.5f, 154);
    float *d_proj = dev(proj), *d_w = dev(w), *d_alog = dev(a_log), *d_dt = dev(dt);
    std::vector<Seg> segs(ns);
    std::vector<float*> t_conv(ns), t_state(ns), t_out(ns), o_conv(ns), o_state(ns), o_out(ns), o_conv2(ns);
    int row0 = 0;
    for (int i = 0; i < ns; ++i) {
        segs[i] = {row0, nr[i]};
        row0 += nr[i];
        const auto cst = rnd((size_t) cs, -1, 1, 160 + i), st = rnd((size_t) sf, -0.3f, 0.3f, 170 + i);
        t_conv[i] = dev(cst);
        o_conv[i] = dev(cst);
        o_conv2[i] = dev(cst);
        t_state[i] = dev(st);
        o_state[i] = dev(st);
        t_out[i] = zeros<float>((size_t) sf);
        o_out[i] = zeros<float>((size_t) sf);
    }
    GdpSlots slots;
    slots.segs = dev(segs);
    slots.conv_state = dev(t_conv);
    slots.state = dev(t_state);
    slots.state_out = dev(t_out);
    slots.nseg = ns;
    slots.max_rows = 3;
    float *c_t = zeros<float>((size_t) R * cols), *c_o = zeros<float>((size_t) R * cols);
    float *ab_t = dev(ab), *ab_o = dev(ab);
    float *y_t = zeros<float>((size_t) R * ov), *y_o = zeros<float>((size_t) R * ov);
    gdp_conv(d_proj, ld, d_w, slots, R, s, c_t, nullptr);
    gdp_prep(c_t, ab_t, abw, d_alog, d_dt, R, s, nullptr);
    gdp_scan(c_t, ab_t, abw, slots, R, s, y_t, nullptr);
    GdpSlots keep = slots;
    keep.conv_state = dev(o_conv2);   // a second copy of the convolution states to commit on
    gdp_conv_commit(d_proj, ld, keep, R, s, nullptr);
    for (int i = 0; i < ns; ++i) {
        const int r0 = segs[i].row0;
        gdp_conv(d_proj + (size_t) r0 * ld, ld, d_w, o_conv[i], nr[i], s, c_o + (size_t) r0 * cols, nullptr);
        gdp_prep(c_o + (size_t) r0 * cols, ab_o + (size_t) r0 * abw, abw, d_alog, d_dt, nr[i], s, nullptr);
        gdp_scan(c_o + (size_t) r0 * cols, ab_o + (size_t) r0 * abw, abw, o_state[i], o_out[i], nr[i], s, y_o + (size_t) r0 * ov, nullptr);
    }
    // the one-slot commit of each slot, on a copy of its convolution state
    std::vector<float*> one_conv(ns);
    for (int i = 0; i < ns; ++i) {
        const auto cst = rnd((size_t) cs, -1, 1, 160 + i);
        one_conv[i] = dev(cst);
        gdp_conv_commit(d_proj + (size_t) segs[i].row0 * ld, ld, 0, one_conv[i], 1, nr[i], s, nullptr);
    }
    cudaDeviceSynchronize();
    auto same = [](const float* a, const float* b, size_t n) { return host(a, n) == host(b, n); };
    expect(same(c_t, c_o, (size_t) R * cols), "gdp segments: gdp_conv");
    expect(same(ab_t, ab_o, (size_t) R * abw), "gdp segments: gdp_prep");
    expect(same(y_t, y_o, (size_t) R * ov), "gdp segments: gdp_scan outputs");
    bool st = true, cm = true;
    for (int i = 0; i < ns; ++i) {
        st = st && same(t_out[i], o_out[i], (size_t) sf);
        cm = cm && same(o_conv2[i], one_conv[i], (size_t) cs);
    }
    expect(st, "gdp segments: gdp_scan states");
    expect(cm, "gdp segments: gdp_conv_commit");
    for (int i = 0; i < ns; ++i)
        for (void* q : {(void*) t_conv[i], (void*) t_state[i], (void*) t_out[i], (void*) o_conv[i], (void*) o_state[i], (void*) o_out[i],
                        (void*) o_conv2[i], (void*) one_conv[i]})
            cudaFree(q);
    for (void* q : {(void*) d_proj, (void*) d_w, (void*) d_alog, (void*) d_dt, (void*) slots.segs, (void*) slots.conv_state,
                    (void*) slots.state, (void*) slots.state_out, (void*) keep.conv_state, (void*) c_t, (void*) c_o, (void*) ab_t,
                    (void*) ab_o, (void*) y_t, (void*) y_o})
        cudaFree(q);
}

// A window's records without the prepared convolution rows: the rows again from the recorded inputs (the convolution of
// them from the state before the window, and the same norms beside a scratch copy of the decay inputs) are the ones the window
// made, and every partly kept window scans them to the state the records gave. A one-row window kept in place leaves the
// state and the convolution state the recorded one did.
void test_gdp_replay() {
    const GdpShape s;
    const int R = 16;
    const int64_t cols = s.conv_cols(), abw = (int64_t) s.heads * (1 + s.n), sf = (int64_t) s.heads * kGdpV * kGdpK;
    const int64_t cs = (int64_t) (s.conv - 1) * cols, ov = (int64_t) s.heads * kGdpV;
    auto in = rnd((size_t) R * cols, -1, 1, 300), ab = rnd((size_t) R * abw, -1, 1, 301), junk = rnd((size_t) R * abw, -3, 3, 302);
    auto w = rnd((size_t) cols * s.conv, -0.5f, 0.5f, 303), a_log = rnd(s.heads, -1, 0.5f, 304), dt = rnd(s.heads, -0.5f, 0.5f, 305);
    auto cst = rnd((size_t) cs, -1, 1, 306), st = rnd((size_t) sf, -0.3f, 0.3f, 307);
    float *d_in = dev(in), *d_w = dev(w), *d_alog = dev(a_log), *d_dt = dev(dt), *d_cst = dev(cst), *d_st = dev(st);
    float *conv_w = zeros<float>((size_t) R * cols), *ab_w = dev(ab), *y_w = zeros<float>((size_t) R * ov);
    float *st_win = zeros<float>((size_t) sf);
    gdp_conv(d_in, cols, d_w, d_cst, R, s, conv_w, nullptr);
    gdp_prep(conv_w, ab_w, abw, d_alog, d_dt, R, s, nullptr);
    gdp_scan(conv_w, ab_w, abw, d_st, st_win, R, s, y_w, nullptr);
    float *conv_r = zeros<float>((size_t) R * cols), *ab_junk = dev(junk);
    gdp_conv(d_in, cols, d_w, d_cst, R, s, conv_r, nullptr);
    gdp_prep(conv_r, ab_junk, abw, d_alog, d_dt, R, s, nullptr);
    cudaDeviceSynchronize();
    expect(host(conv_w, (size_t) R * cols) == host(conv_r, (size_t) R * cols), "gdp replay: the prepared rows again");
    for (int n : {1, 2, 7, 15, 16}) {
        float *o_rec = zeros<float>((size_t) sf), *o_new = zeros<float>((size_t) sf);
        gdp_scan(conv_w, ab_w, abw, d_st, o_rec, n, s, nullptr, nullptr);
        gdp_scan(conv_r, ab_w, abw, d_st, o_new, n, s, nullptr, nullptr);
        cudaDeviceSynchronize();
        expect(host(o_rec, (size_t) sf) == host(o_new, (size_t) sf), "gdp replay: the state of the kept rows");
        if (n == R) expect(host(o_new, (size_t) sf) == host(st_win, (size_t) sf), "gdp replay: all rows are the window's state");
        cudaFree(o_rec);
        cudaFree(o_new);
    }
    // one row kept in place (the convolution, its commit, the norms, the scan onto the state) against the recorded window
    {
        float *conv_a = zeros<float>((size_t) cols), *conv_b = zeros<float>((size_t) cols);
        float *ab_a = dev(ab), *ab_b = dev(ab);
        float *st_a = dev(st), *st_b = zeros<float>((size_t) sf), *cs_a = dev(cst), *cs_b = dev(cst);
        gdp_conv(d_in, cols, d_w, cs_a, 1, s, conv_a, nullptr);   // in place: the convolution state moves on at once
        gdp_conv_commit(d_in, cols, 0, cs_a, 1, 1, s, nullptr);
        gdp_prep(conv_a, ab_a, abw, d_alog, d_dt, 1, s, nullptr);
        gdp_scan(conv_a, ab_a, abw, st_a, st_a, 1, s, nullptr, nullptr);
        gdp_conv(d_in, cols, d_w, cs_b, 1, s, conv_b, nullptr);   // recorded: the state is set aside, moved on when kept
        gdp_prep(conv_b, ab_b, abw, d_alog, d_dt, 1, s, nullptr);
        gdp_scan(conv_b, ab_b, abw, d_st, st_b, 1, s, nullptr, nullptr);
        gdp_conv_commit(d_in, cols, (int64_t) R * cols, cs_b, 1, 1, s, nullptr);
        cudaDeviceSynchronize();
        expect(host(st_a, (size_t) sf) == host(st_b, (size_t) sf), "gdp replay: one row in place, the state");
        expect(host(cs_a, (size_t) cs) == host(cs_b, (size_t) cs), "gdp replay: one row in place, the convolution state");
        for (void* q : {(void*) conv_a, (void*) conv_b, (void*) ab_a, (void*) ab_b, (void*) st_a, (void*) st_b, (void*) cs_a, (void*) cs_b})
            cudaFree(q);
    }
    for (void* q : {(void*) d_in, (void*) d_w, (void*) d_alog, (void*) d_dt, (void*) d_cst, (void*) d_st, (void*) conv_w, (void*) ab_w,
                    (void*) y_w, (void*) st_win, (void*) conv_r, (void*) ab_junk})
        cudaFree(q);
}

// ---- 4. the vision glue ---------------------------------------------------------------------------------------------
void test_vision() {
    const int gx = 6, gy = 4, rows = gx * gy, heads = 2, hd = 64;
    const float theta = 10000.f;
    auto qkv = rnd((size_t) rows * 3 * heads * hd, -2, 2, 61);
    float* d_qkv = dev(qkv);
    uint16_t *d_q = zeros<uint16_t>((size_t) rows * heads * hd), *d_k = zeros<uint16_t>((size_t) rows * heads * hd),
             *d_v = zeros<uint16_t>((size_t) rows * heads * hd);
    v_qkv_rope(d_qkv, rows, gx, heads, hd, theta, d_q, d_k, d_v, nullptr);
    const auto q = host(d_q, (size_t) rows * heads * hd), v = host(d_v, (size_t) rows * heads * hd);
    // pair i of a head: (2i, 2i + 1); the first half of the pairs turn by the row, the second by the column, frequency
    // theta^(-2m / hd) with m = 2i (first half) or 2(i - half) + 1 (second half)
    double qerr = 0, verr = 0;
    const int half = hd / 4;
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < heads; ++h)
            for (int i = 0; i < hd / 2; ++i) {
                const int m = i < half ? 2 * i : 2 * (i - half) + 1;
                const double f = std::pow((double) theta, -2.0 * m / hd), a = (i < half ? r / gx : r % gx) * f;
                const double x0 = qkv[(size_t) r * 3 * heads * hd + h * hd + 2 * i], x1 = qkv[(size_t) r * 3 * heads * hd + h * hd + 2 * i + 1];
                const double y0 = x0 * std::cos(a) - x1 * std::sin(a), y1 = x0 * std::sin(a) + x1 * std::cos(a);
                const size_t at = ((size_t) r * heads + h) * hd + 2 * i;
                qerr = std::max({qerr, std::fabs(bf16(q[at]) - y0), std::fabs(bf16(q[at + 1]) - y1)});
                verr = std::max(verr, (double) std::fabs(bf16(v[at]) - qkv[(size_t) r * 3 * heads * hd + 2 * heads * hd + h * hd + 2 * i]));
            }
    expect(qerr < 0.02 && verr < 0.01, "v_qkv_rope");

    auto s = rnd(5 * 77, -8, 8, 62);
    float* d_s = dev(s);
    uint16_t* d_p = zeros<uint16_t>(s.size());
    v_softmax_bf16(d_s, 5, 77, d_p, nullptr);
    const auto p = host(d_p, s.size());
    double perr = 0;
    for (int r = 0; r < 5; ++r) {
        double mx = -1e300, sum = 0;
        for (int i = 0; i < 77; ++i) mx = std::max(mx, (double) s[r * 77 + i]);
        for (int i = 0; i < 77; ++i) sum += std::exp(s[r * 77 + i] - mx);
        for (int i = 0; i < 77; ++i) perr = std::max(perr, std::fabs(bf16(p[r * 77 + i]) - std::exp(s[r * 77 + i] - mx) / sum));
    }
    expect(perr < 4e-3, "v_softmax_bf16");

    // unfold: merged row (y, x) holds, for each channel c, the patches (2y + dy, 2x + dx) at c * 4 + dy * 2 + dx
    const int w = 8;
    std::vector<uint16_t> xin((size_t) rows * w);
    for (size_t i = 0; i < xin.size(); ++i) xin[i] = (uint16_t) i;
    uint16_t* d_x = dev(xin);
    uint16_t* d_u = zeros<uint16_t>(xin.size());
    v_unfold2(d_x, gx, gy, w, d_u, nullptr);
    const auto u = host(d_u, xin.size());
    bool ok = true;
    for (int y = 0; y < gy / 2; ++y)
        for (int x = 0; x < gx / 2; ++x)
            for (int c = 0; c < w; ++c)
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx)
                        ok = ok && u[((size_t) y * (gx / 2) + x) * 4 * w + c * 4 + dy * 2 + dx] ==
                                       xin[((size_t) (2 * y + dy) * gx + 2 * x + dx) * w + c];
    expect(ok, "v_unfold2");

    auto gu = rnd(3 * 2 * 40, -4, 4, 63);
    float* d_gu = dev(gu);
    uint16_t* d_h = zeros<uint16_t>(3 * 40);
    v_swiglu(d_gu, 3, 40, d_h, nullptr);
    const auto hh = host(d_h, 3 * 40);
    double herr = 0;
    for (int r = 0; r < 3; ++r)
        for (int i = 0; i < 40; ++i) {
            const double g = gu[r * 80 + i], ref = g * sig(g) * gu[r * 80 + 40 + i];
            herr = std::max(herr, std::fabs(bf16(hh[r * 40 + i]) - ref) / (std::fabs(ref) + 1e-2));
        }
    expect(herr < 8e-3, "v_swiglu");
    for (void* x : {(void*) d_qkv, (void*) d_q, (void*) d_k, (void*) d_v, (void*) d_s, (void*) d_p, (void*) d_x, (void*) d_u,
                    (void*) d_gu, (void*) d_h})
        cudaFree(x);
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("mistral5_kernels_parity: no GPU\n");
        return 1;
    }
    try {
        test_residual();
        test_gdp();
        test_sdsa(KvFmt::Fp8);
        test_sdsa(KvFmt::Int8);
        test_topk_split();
        test_segments();
        test_gdp_segments();
        test_gdp_replay();
        test_vision();
    } catch (const std::exception& e) {
        std::printf("FAIL %s\n", e.what());
        return 1;
    }
    if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
        std::printf("FAIL %s\n", cudaGetErrorString(e));
        return 1;
    }
    std::printf(g_fail ? "mistral5_kernels_parity: %d failed\n" : "mistral5_kernels_parity: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
