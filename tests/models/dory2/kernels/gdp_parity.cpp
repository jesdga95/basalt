// tests/models/dory2/kernels/gdp_parity.cpp - the GDP kernels against a double-precision CPU reference at the model's
// geometry and a small one: each kernel alone on the reference's outputs, the chain front -> scan -> close, bitwise
// invariance to the split of the tokens, the key-head mapping, and the refusal of an unsupported shape.
#include "basalt/kernels/elementwise.hpp"
#include "models/dory2/kernels/gdp.hpp"
#include "models/dory2/kernels/kv_put.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

using basalt::models::dory2::GdpShape;
using basalt::models::dory2::gdp_close;
using basalt::models::dory2::gdp_front;
using basalt::models::dory2::gdp_scan;
using basalt::models::dory2::gdp_supported;
using basalt::models::dory2::GdpLanes;
using basalt::models::dory2::KvLanes;
using basalt::models::dory2::gdp_front_lanes;
using basalt::models::dory2::gdp_scan_lanes;
using basalt::models::dory2::gdp_flush;
using basalt::models::dory2::kGdpLanes;
using basalt::models::dory2::gdp_scan_defer;
using basalt::models::dory2::kGdpTaps;

namespace {

// Relative bounds (max |diff| / max |ref|). Not calibrated yet.
constexpr double kBoundFront = 2e-5;
constexpr double kBoundScan = 2e-4;
constexpr double kBoundClose = 2e-5;
constexpr double kBoundChain = 2e-4;

using Dv = std::vector<double>;

int g_failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what.c_str());
        ++g_failures;
    }
}

struct Err {
    double abs = 0.0;
    double rel = 0.0;
};

template <typename A, typename B>
Err error_of(const std::vector<A>& got, const std::vector<B>& ref) {
    Err e;
    double mx = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double d = std::fabs((double) got[i] - (double) ref[i]);
        if (!std::isfinite(d)) d = INFINITY;
        if (d > e.abs) e.abs = d;
        const double r = std::fabs((double) ref[i]);
        if (r > mx) mx = r;
    }
    e.rel = e.abs / (mx > 0.0 ? mx : 1.0);
    return e;
}

std::string fmt(const Err& e) {
    char b[48];
    std::snprintf(b, sizeof b, "%.2e/%.2e", e.abs, e.rel);
    return b;
}

void expect_err(const Err& e, double bound, const std::string& what) {
    expect(e.rel <= bound, what + " abs/rel " + fmt(e) + " above bound " + fmt(Err{0.0, bound}));
}

struct Lcg {
    unsigned long long s;
    explicit Lcg(unsigned long long seed) : s(seed) {}
    double uni() {  // [0, 1)
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (double) (s >> 11) / 9007199254740992.0;
    }
    float range(float lo, float hi) { return (float) (lo + (hi - lo) * uni()); }
};

struct Problem {
    GdpShape s;
    int rows = 0;
    int ch = 0, vd = 0, kd = 0;
    float eps = 1e-5f;
    std::vector<float> mixed, conv, hist, state, b, a, alog, dt, z, w;
};

// Inputs from a fixed seed. `distinct` adds a per-key-head sign pattern to the k channels, so the key heads point in
// clearly different directions and a wrong head mapping cannot pass.
Problem make_problem(const GdpShape& s, int rows, unsigned long long seed, bool distinct) {
    Problem p;
    p.s = s;
    p.rows = rows;
    p.ch = s.channels();
    p.vd = s.value_dim();
    p.kd = s.key_dim();
    Lcg g(seed);
    p.mixed.resize((size_t) rows * p.ch);
    for (auto& x : p.mixed) x = g.range(-1.0f, 1.0f);
    if (distinct) {
        for (int t = 0; t < rows; ++t)
            for (int sub = 0; sub < s.m; ++sub)
                for (int kh = 0; kh < s.hk; ++kh)
                    for (int j = 0; j < s.k; ++j)
                        p.mixed[(size_t) t * p.ch + s.m * p.vd + sub * p.kd + kh * s.k + j] += ((j >> kh) & 1) ? 1.0f : -1.0f;
    }
    p.conv.resize((size_t) p.ch * kGdpTaps);
    for (auto& x : p.conv) x = g.range(-0.5f, 0.5f);
    p.hist.resize((size_t) p.ch * 3);
    for (auto& x : p.hist) x = g.range(-1.0f, 1.0f);
    p.state.resize((size_t) s.hv * s.v * s.k);
    for (auto& x : p.state) x = g.range(-0.2f, 0.2f);
    p.b.resize((size_t) rows * s.m * s.hv);
    for (auto& x : p.b) x = g.range(-2.0f, 2.0f);
    p.a.resize((size_t) rows * s.hv);
    for (auto& x : p.a) x = g.range(-2.0f, 2.0f);
    p.alog.resize((size_t) s.hv);
    for (auto& x : p.alog) x = g.range(-1.0f, 1.0f);
    p.dt.resize((size_t) s.hv);
    for (auto& x : p.dt) x = g.range(-5.0f, -2.0f);
    p.z.resize((size_t) rows * p.vd);
    for (auto& x : p.z) x = g.range(-2.0f, 2.0f);
    p.w.resize((size_t) p.vd);
    for (auto& x : p.w) x = g.range(0.5f, 1.5f);
    return p;
}

Dv widen(const std::vector<float>& x) {
    Dv d(x.size());
    for (size_t i = 0; i < x.size(); ++i) d[i] = x[i];
    return d;
}

std::vector<float> narrow(const Dv& x) {
    std::vector<float> f(x.size());
    for (size_t i = 0; i < x.size(); ++i) f[i] = (float) x[i];
    return f;
}

double silu(double x) { return x / (1.0 + std::exp(-x)); }

double dot(const double* x, const double* y, int n) {
    double acc = 0.0;
    for (int j = 0; j < n; ++j) acc += x[j] * y[j];
    return acc;
}

// Reference front: causal conv over the raw rows (history first, oldest first), silu, then the L2 norms.
void ref_front(const Problem& p, const Dv& mixed, const Dv& conv, const Dv& hist, Dv& fronts, Dv& hist_out) {
    const GdpShape& s = p.s;
    const int ch = p.ch, M = s.m, K = s.k;
    auto raw = [&](int r, int c) -> double {
        return r < 0 ? hist[(size_t) c * 3 + (size_t) (r + 3)] : mixed[(size_t) r * ch + c];
    };
    fronts.assign((size_t) p.rows * ch, 0.0);
    for (int t = 0; t < p.rows; ++t) {
        double* out = fronts.data() + (size_t) t * ch;
        for (int c = 0; c < ch; ++c) {
            double acc = 0.0;
            for (int j = 0; j < kGdpTaps; ++j) acc += conv[(size_t) c * kGdpTaps + j] * raw(t - 3 + j, c);
            out[c] = silu(acc);
        }
        // k_0..k_{M-1} at m*vd + s*kd, then q at m*vd + m*kd; q also times K^-0.5
        for (int g = 0; g <= M; ++g) {
            const int base = M * p.vd + g * p.kd;
            const double extra = g == M ? 1.0 / std::sqrt((double) K) : 1.0;
            for (int kh = 0; kh < s.hk; ++kh) {
                double* x = out + base + kh * K;
                double ss = 0.0;
                for (int j = 0; j < K; ++j) ss += x[j] * x[j];
                const double sc = extra / std::sqrt(ss + 1e-6);
                for (int j = 0; j < K; ++j) x[j] *= sc;
            }
        }
    }
    hist_out.assign((size_t) ch * 3, 0.0);
    for (int c = 0; c < ch; ++c)
        for (int i = 0; i < 3; ++i) hist_out[(size_t) c * 3 + i] = raw(p.rows - 3 + i, c);
}

// Reference recurrence: decay once per token, M rank-1 updates, read by q. `alt_map` is the wrong head mapping.
void ref_scan(const Problem& p, const Dv& fronts, const Dv& b, const Dv& a, Dv& state, Dv& o, bool alt_map) {
    const GdpShape& s = p.s;
    const int hv = s.hv, V = s.v, K = s.k, M = s.m, group = s.hv / s.hk;
    o.assign((size_t) p.rows * p.vd, 0.0);
    for (int t = 0; t < p.rows; ++t) {
        const double* f = fronts.data() + (size_t) t * p.ch;
        for (int h = 0; h < hv; ++h) {
            const int kh = alt_map ? h % s.hk : h / group;
            const double x = a[(size_t) t * hv + h] + p.dt[h];
            const double sp = x > 0.0 ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x));
            const double decay = std::exp(-std::exp((double) p.alog[h]) * sp);
            for (int i = 0; i < V; ++i) {
                double* row = state.data() + ((size_t) h * V + i) * K;
                for (int j = 0; j < K; ++j) row[j] *= decay;
                for (int sub = 0; sub < M; ++sub) {
                    const double beta = 1.0 / (1.0 + std::exp(-b[(size_t) t * M * hv + sub * hv + h]));
                    const double* kv = f + M * p.vd + sub * p.kd + kh * K;
                    const double r = f[sub * p.vd + h * V + i] - dot(row, kv, K);
                    for (int j = 0; j < K; ++j) row[j] += beta * r * kv[j];
                }
                o[(size_t) t * p.vd + h * V + i] = dot(row, f + M * p.vd + M * p.kd + kh * K, K);
            }
        }
    }
}

// Reference close: o * silu(z), RMS over each of the hk groups, times w.
void ref_close(const Problem& p, const Dv& o, const Dv& z, const Dv& w, Dv& y) {
    const int gs = p.vd / p.s.hk;
    y.assign((size_t) p.rows * p.vd, 0.0);
    for (int t = 0; t < p.rows; ++t) {
        for (int g = 0; g < p.s.hk; ++g) {
            const size_t base = (size_t) t * p.vd + (size_t) g * gs;
            double ms = 0.0;
            for (int c = 0; c < gs; ++c) {
                const double x = o[base + c] * silu(z[base + c]);
                y[base + c] = x;
                ms += x * x;
            }
            const double inv = 1.0 / std::sqrt(ms / gs + p.eps);
            for (int c = 0; c < gs; ++c) y[base + c] = w[(size_t) g * gs + c] * y[base + c] * inv;
        }
    }
}

// Device buffer, freed on scope exit.
struct Buf {
    float* p = nullptr;
    explicit Buf(size_t n) { alloc(n); cudaMemset(p, 0, n * sizeof(float)); }
    explicit Buf(const std::vector<float>& host) {
        alloc(host.size());
        cudaMemcpy(p, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice);
    }
    ~Buf() { cudaFree(p); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    std::vector<float> get(size_t n) const {
        std::vector<float> h(n);
        cudaMemcpy(h.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost);
        return h;
    }

private:
    void alloc(size_t n) {
        if (cudaMalloc((void**) &p, n * sizeof(float)) != cudaSuccess) {
            std::printf("FAIL: cudaMalloc\n");
            std::exit(1);
        }
    }
};

struct Out {
    std::vector<float> fronts, hist, o, state, y;
};

// The kernels over the token segments (start, len) in order; history and state carry from one segment to the next.
Out run_chain(const Problem& p, const std::vector<std::pair<int, int>>& segs) {
    const GdpShape& s = p.s;
    const size_t n_fr = (size_t) p.rows * p.ch, n_vd = (size_t) p.rows * p.vd;
    Buf mixed(p.mixed), conv(p.conv), hist(p.hist), state(p.state), b(p.b), a(p.a), alog(p.alog), dt(p.dt), z(p.z),
        w(p.w);
    Buf fronts(n_fr), o(n_vd), y(n_vd);
    for (const auto& seg : segs) {
        const int st = seg.first, len = seg.second;
        bool ok = gdp_front(mixed.p + (size_t) st * p.ch, conv.p, hist.p, fronts.p + (size_t) st * p.ch, len, s, 0);
        ok = gdp_scan(state.p, fronts.p + (size_t) st * p.ch, b.p + (size_t) st * s.m * s.hv, a.p + (size_t) st * s.hv,
                      alog.p, dt.p, o.p + (size_t) st * p.vd, len, s, 0) && ok;
        ok = gdp_close(o.p + (size_t) st * p.vd, z.p + (size_t) st * p.vd, w.p, y.p + (size_t) st * p.vd, len, p.eps,
                       s, 0) && ok;
        expect(ok, "chain: a kernel refused a supported shape");
    }
    Out out;
    out.fronts = fronts.get(n_fr);
    out.hist = hist.get(p.hist.size());
    out.o = o.get(n_vd);
    out.state = state.get(p.state.size());
    out.y = y.get(n_vd);
    return out;
}

bool same_bits(const Out& x, const Out& y) {
    return x.fronts.size() == y.fronts.size() && x.hist.size() == y.hist.size() && x.o.size() == y.o.size() &&
           x.state.size() == y.state.size() && x.y.size() == y.y.size() &&
           std::memcmp(x.fronts.data(), y.fronts.data(), x.fronts.size() * 4) == 0 &&
           std::memcmp(x.hist.data(), y.hist.data(), x.hist.size() * 4) == 0 &&
           std::memcmp(x.o.data(), y.o.data(), x.o.size() * 4) == 0 &&
           std::memcmp(x.state.data(), y.state.data(), x.state.size() * 4) == 0 &&
           std::memcmp(x.y.data(), y.y.data(), x.y.size() * 4) == 0;
}

void run_case(const char* name, const GdpShape& s, int rows, unsigned long long seed, bool distinct) {
    const Problem p = make_problem(s, rows, seed, distinct);
    const std::string label = std::string(name) + " rows=" + std::to_string(rows) + (distinct ? " distinct" : "");
    const size_t n_fr = (size_t) rows * p.ch, n_vd = (size_t) rows * p.vd, n_hist = (size_t) p.ch * 3,
                 n_state = p.state.size();

    // the reference chain in double
    const Dv mixed = widen(p.mixed), conv = widen(p.conv), hist = widen(p.hist), b = widen(p.b), a = widen(p.a),
             z = widen(p.z), w = widen(p.w), state0 = widen(p.state);
    Dv Fd, Hd, Sd = state0, Od, Yd;
    ref_front(p, mixed, conv, hist, Fd, Hd);
    ref_scan(p, Fd, b, a, Sd, Od, false);
    ref_close(p, Od, z, w, Yd);

    // each kernel alone, on the reference's outputs rounded to float
    Buf mixed_d(p.mixed), conv_d(p.conv), hist_d(p.hist), fronts_d(n_fr);
    expect(gdp_front(mixed_d.p, conv_d.p, hist_d.p, fronts_d.p, rows, s, 0), label + ": gdp_front runs");
    const Err e_fr = error_of(fronts_d.get(n_fr), Fd);
    const Err e_hi = error_of(hist_d.get(n_hist), Hd);

    const std::vector<float> ff = narrow(Fd);
    Dv Si = state0, Oi;
    ref_scan(p, widen(ff), b, a, Si, Oi, false);
    Buf fronts_in(ff), state_d(p.state), b_d(p.b), a_d(p.a), alog_d(p.alog), dt_d(p.dt), o_d(n_vd);
    expect(gdp_scan(state_d.p, fronts_in.p, b_d.p, a_d.p, alog_d.p, dt_d.p, o_d.p, rows, s, 0),
           label + ": gdp_scan runs");
    const Err e_oi = error_of(o_d.get(n_vd), Oi);
    const Err e_si = error_of(state_d.get(n_state), Si);

    const std::vector<float> of = narrow(Oi);
    Dv Yi;
    ref_close(p, widen(of), z, w, Yi);
    Buf o_in(of), z_d(p.z), w_d(p.w), y_d(n_vd);
    expect(gdp_close(o_in.p, z_d.p, w_d.p, y_d.p, rows, p.eps, s, 0), label + ": gdp_close runs");
    const Err e_yi = error_of(y_d.get(n_vd), Yi);

    // act: the bf16 rounding of y, bit for bit; the fp32 output is the call without act
    Buf y_act(n_vd);
    uint16_t* act_d = nullptr;
    cudaMalloc((void**) &act_d, n_vd * sizeof(uint16_t));
    expect(gdp_close(o_in.p, z_d.p, w_d.p, y_act.p, rows, p.eps, s, 0, act_d), label + ": gdp_close act runs");
    const std::vector<float> ya = y_act.get(n_vd);
    std::vector<uint16_t> ba(n_vd);
    cudaMemcpy(ba.data(), act_d, n_vd * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    cudaFree(act_d);
    bool act_ok = std::memcmp(ya.data(), y_d.get(n_vd).data(), n_vd * sizeof(float)) == 0;
    for (size_t i = 0; i < n_vd; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, &ya[i], sizeof u);
        u += 0x7fffu + ((u >> 16) & 1u);
        act_ok = act_ok && ba[i] == (uint16_t) (u >> 16);
    }
    expect(act_ok, label + ": gdp_close act is not the bf16 rounding of y");

    // the chain front -> scan -> close, against the double chain
    const Out c = run_chain(p, {{0, rows}});
    const Err e_fc = error_of(c.fronts, Fd), e_hc = error_of(c.hist, Hd), e_oc = error_of(c.o, Od),
              e_sc = error_of(c.state, Sd), e_yc = error_of(c.y, Yd);

    std::printf("%s | iso fronts %s hist %s | scan o %s state %s | close y %s | chain fronts %s hist %s o %s state %s"
                " y %s\n",
                label.c_str(), fmt(e_fr).c_str(), fmt(e_hi).c_str(), fmt(e_oi).c_str(), fmt(e_si).c_str(),
                fmt(e_yi).c_str(), fmt(e_fc).c_str(), fmt(e_hc).c_str(), fmt(e_oc).c_str(), fmt(e_sc).c_str(),
                fmt(e_yc).c_str());

    expect_err(e_fr, kBoundFront, label + " fronts");
    expect_err(e_hi, kBoundFront, label + " history");
    expect_err(e_oi, kBoundScan, label + " scan o");
    expect_err(e_si, kBoundScan, label + " scan state");
    expect_err(e_yi, kBoundClose, label + " close y");
    expect_err(e_fc, kBoundChain, label + " chain fronts");
    expect_err(e_hc, kBoundChain, label + " chain history");
    expect_err(e_oc, kBoundChain, label + " chain o");
    expect_err(e_sc, kBoundChain, label + " chain state");
    expect_err(e_yc, kBoundChain, label + " chain y");

    // bitwise: one call a row, and a split of 5 into 2 + 3
    std::vector<std::pair<int, int>> per_row;
    for (int t = 0; t < rows; ++t) per_row.push_back({t, 1});
    expect(same_bits(c, run_chain(p, per_row)), label + ": one call a row is not bitwise equal to one call");
    if (rows == 5)
        expect(same_bits(c, run_chain(p, {{0, 2}, {2, 3}})), label + ": split 2+3 is not bitwise equal to one call");

    if (distinct) {
        // the wrong mapping h % hk must give a clearly different output, else the case proves nothing
        Dv Oalt, Salt = state0;
        ref_scan(p, Fd, b, a, Salt, Oalt, true);
        const Err e_alt = error_of(Oalt, Od);
        std::printf("%s | head mapping h %% hk differs from h / (hv / hk) by %s\n", label.c_str(), fmt(e_alt).c_str());
        expect(e_alt.rel > kBoundChain, label + ": h % hk does not fail the chain bound");
    }
}

struct Scan {
    std::vector<float> fronts, o, state, hist;
};

// front and scan over the first n rows of p from the given state and history, with store as given
Scan scan_rows(const Problem& p, int n, bool store, const std::vector<float>& state0, const std::vector<float>& hist0) {
    Buf mixed(p.mixed), conv(p.conv), hist(hist0), state(state0), b(p.b), a(p.a), alog(p.alog), dt(p.dt);
    Buf fronts((size_t) n * p.ch), o((size_t) n * p.vd);
    const bool ok = gdp_front(mixed.p, conv.p, hist.p, fronts.p, n, p.s, 0, store) &&
                    gdp_scan(state.p, fronts.p, b.p, a.p, alog.p, dt.p, o.p, n, p.s, 0, store);
    expect(ok, "store: a kernel refused a supported shape");
    Scan out;
    out.fronts = fronts.get((size_t) n * p.ch);
    out.o = o.get((size_t) n * p.vd);
    out.state = state.get(state0.size());
    out.hist = hist.get(hist0.size());
    return out;
}

bool bits_eq(const std::vector<float>& x, const std::vector<float>& y, size_t n) {
    return x.size() >= n && y.size() >= n && std::memcmp(x.data(), y.data(), n * sizeof(float)) == 0;
}

// store false leaves the state and history bitwise untouched and gives the outputs of store true; then store true over
// j rows, from that state, equals the in-place run of j rows, for j = 1..8.
void run_store(const GdpShape& s, unsigned long long seed) {
    const int W = 8;
    const Problem p = make_problem(s, W, seed, false);
    const std::string label = "store rows=" + std::to_string(W);
    const Scan on = scan_rows(p, W, true, p.state, p.hist);
    const Scan off = scan_rows(p, W, false, p.state, p.hist);
    expect(bits_eq(off.state, p.state, p.state.size()) && bits_eq(off.hist, p.hist, p.hist.size()),
           label + ": store false wrote the state or the history");
    expect(bits_eq(off.fronts, on.fronts, on.fronts.size()) && bits_eq(off.o, on.o, on.o.size()),
           label + ": store false gives other outputs than store true");
    for (int j = 1; j <= W; ++j) {
        const Scan ref = scan_rows(p, j, true, p.state, p.hist);
        const Scan kept = scan_rows(p, j, true, off.state, off.hist);
        const std::string at = label + " j=" + std::to_string(j);
        expect(bits_eq(kept.state, ref.state, ref.state.size()) && bits_eq(kept.hist, ref.hist, ref.hist.size()),
               at + ": store true over j rows is not the in-place run of j rows");
        expect(bits_eq(ref.fronts, on.fronts, ref.fronts.size()) && bits_eq(ref.o, on.o, ref.o.size()),
               at + ": the first j rows' outputs differ from the window's");
    }
    std::printf("%s | store false: state and history untouched, outputs equal | store true j=1..%d: bitwise\n",
                label.c_str(), W);
}

bool same_bits(const float* x, const float* y, size_t n) { return std::memcmp(x, y, n * sizeof(float)) == 0; }

// Lanes of 1, 2, 5 or 8 rows with gaps between them, against one old call per lane: outputs, states and histories
// bitwise equal; a lane with store 0 keeps its state and history.
void run_lanes(const char* name, const GdpShape& s, int n_lanes, unsigned long long seed, bool all_store) {
    const int kLens[] = {1, 2, 5, 8};
    Lcg g(seed);
    std::vector<int> first(n_lanes), rows(n_lanes);
    int at = 0, total = 0;
    for (int l = 0; l < n_lanes; ++l) {
        at += (int) (g.uni() * 3.0);
        rows[l] = kLens[(int) (g.uni() * 4.0)];
        first[l] = at;
        at += rows[l];
        total += rows[l];
    }
    const int span = at;
    const Problem p = make_problem(s, span, seed * 31 + 7, false);
    const size_t hist_off = (size_t) s.hv * s.v * s.k;
    const size_t lane_n = hist_off + 3 * (size_t) p.ch;
    std::vector<std::vector<float>> st0(n_lanes, std::vector<float>(lane_n));
    uint64_t store = 0;
    for (int l = 0; l < n_lanes; ++l) {
        for (size_t i = 0; i < lane_n; ++i) st0[l][i] = i < hist_off ? g.range(-0.2f, 0.2f) : g.range(-1.0f, 1.0f);
        if (all_store || g.uni() < 0.5) store |= 1ull << l;
    }
    const std::string label =
        std::string("lanes ") + name + " n=" + std::to_string(n_lanes) + (all_store ? " store all" : " store mixed");

    Buf mixed(p.mixed), conv(p.conv), b(p.b), a(p.a), alog(p.alog), dt(p.dt);
    Buf fronts((size_t) span * p.ch), o((size_t) span * p.vd);
    Buf fronts_ref((size_t) span * p.ch), o_ref((size_t) span * p.vd);
    std::vector<std::unique_ptr<Buf>> st(n_lanes), ref(n_lanes);
    for (int l = 0; l < n_lanes; ++l) {
        st[l].reset(new Buf(st0[l]));
        ref[l].reset(new Buf(st0[l]));
    }

    GdpLanes L;
    L.n = n_lanes;
    L.store = store;
    for (int l = 0; l < n_lanes; ++l) {
        L.first[l] = first[l];
        L.rows[l] = rows[l];
        L.state[l] = st[l]->p;
    }
    const bool ok = gdp_front_lanes(mixed.p, conv.p, (int64_t) hist_off, L, fronts.p, s, 0) &&
                    gdp_scan_lanes(L, fronts.p, b.p, a.p, alog.p, dt.p, o.p, s, 0);
    expect(ok, label + ": the lanes call refused a supported shape");

    for (int l = 0; l < n_lanes; ++l) {
        const bool keep = (store >> l) & 1;
        const size_t r0 = (size_t) first[l];
        const bool ok_l =
            gdp_front(mixed.p + r0 * p.ch, conv.p, ref[l]->p + hist_off, fronts_ref.p + r0 * p.ch, rows[l], s, 0,
                      keep) &&
            gdp_scan(ref[l]->p, fronts_ref.p + r0 * p.ch, b.p + r0 * s.m * s.hv, a.p + r0 * s.hv, alog.p, dt.p,
                     o_ref.p + r0 * p.vd, rows[l], s, 0, keep);
        expect(ok_l, label + ": an old call refused a supported shape");
    }
    cudaDeviceSynchronize();

    const std::vector<float> fn = fronts.get((size_t) span * p.ch), fr = fronts_ref.get((size_t) span * p.ch);
    const std::vector<float> on = o.get((size_t) span * p.vd), orf = o_ref.get((size_t) span * p.vd);
    int bad_out = 0, bad_state = 0, bad_keep = 0;
    for (int l = 0; l < n_lanes; ++l) {
        const size_t r0 = (size_t) first[l];
        const size_t nf = (size_t) rows[l] * p.ch, no = (size_t) rows[l] * p.vd;
        if (!same_bits(fn.data() + r0 * p.ch, fr.data() + r0 * p.ch, nf) ||
            !same_bits(on.data() + r0 * p.vd, orf.data() + r0 * p.vd, no))
            ++bad_out;
        const std::vector<float> sn = st[l]->get(lane_n), sr = ref[l]->get(lane_n);
        if (!same_bits(sn.data(), sr.data(), lane_n)) ++bad_state;
        if (!((store >> l) & 1) && !same_bits(sn.data(), st0[l].data(), lane_n)) ++bad_keep;
    }
    expect(bad_out == 0, label + ": outputs differ from the old calls in " + std::to_string(bad_out) + " lanes");
    expect(bad_state == 0,
           label + ": states or histories differ from the old calls in " + std::to_string(bad_state) + " lanes");
    expect(bad_keep == 0,
           label + ": a store 0 lane changed its state or history in " + std::to_string(bad_keep) + " lanes");
    std::printf("%s | %d rows in %d lanes, span %d | outputs, states, histories bitwise vs old calls\n", label.c_str(),
                total, n_lanes, span);
}

// kv_put_lanes against f32_to_f16_bulk of each lane's rows: the caches bitwise equal. The values include the fp16 edge
// cases: zeros, the subnormal and overflow limits, infinities and NaN.
void run_kv_put(int n_lanes, unsigned long long seed) {
    const int kLens[] = {1, 2, 5, 8};
    const int kvd = 160, cells = 32;
    Lcg g(seed);
    std::vector<int> first(n_lanes), rows(n_lanes), pos0(n_lanes);
    int at = 0;
    for (int l = 0; l < n_lanes; ++l) {
        at += (int) (g.uni() * 3.0);
        rows[l] = kLens[(int) (g.uni() * 4.0)];
        pos0[l] = (int) (g.uni() * (cells - rows[l] + 1));
        first[l] = at;
        at += rows[l];
    }
    const int span = at;
    const size_t n = (size_t) span * kvd;
    std::vector<float> kh(n), vh(n);
    for (auto& x : kh) x = g.range(-4.0f, 4.0f);
    for (auto& x : vh) x = g.range(-4.0f, 4.0f);
    const float special[] = {0.0f,   -0.0f,  65504.0f, 65520.0f, 65519.0f, 1e30f,  -1e30f,  5.96e-8f,
                             2.9e-8f, 1e-45f, 6.1e-5f,  INFINITY, -INFINITY, NAN,     3.14159f};
    for (size_t i = 0; i < n; i += 13) {
        kh[i] = special[(i / 13) % 15];
        vh[n - 1 - i] = special[(i / 13 + 7) % 15];
    }
    const std::string label = "kv_put n=" + std::to_string(n_lanes);
    Buf k(kh), v(vh);
    int32_t* pos_dev = nullptr;
    cudaMalloc((void**) &pos_dev, sizeof(int32_t) * n_lanes);
    cudaMemcpy(pos_dev, pos0.data(), sizeof(int32_t) * n_lanes, cudaMemcpyHostToDevice);
    const size_t cache_n = (size_t) cells * kvd;
    KvLanes K;
    K.n = n_lanes;
    std::vector<uint16_t*> ck(n_lanes), cv(n_lanes), rk(n_lanes), rv(n_lanes);
    for (int l = 0; l < n_lanes; ++l) {
        for (auto* cache : {&ck[l], &cv[l], &rk[l], &rv[l]}) {
            cudaMalloc((void**) cache, cache_n * sizeof(uint16_t));
            cudaMemset(*cache, 0, cache_n * sizeof(uint16_t));
        }
        K.first[l] = first[l];
        K.rows[l] = rows[l];
        K.k[l] = ck[l];
        K.v[l] = cv[l];
    }
    basalt::models::dory2::kv_put_lanes(k.p, v.p, kvd, K, pos_dev, 0);
    for (int l = 0; l < n_lanes; ++l) {
        const size_t cnt = (size_t) rows[l] * kvd;
        basalt::kernels::f32_to_f16_bulk(k.p + (size_t) first[l] * kvd, rk[l] + (size_t) pos0[l] * kvd, cnt, nullptr);
        basalt::kernels::f32_to_f16_bulk(v.p + (size_t) first[l] * kvd, rv[l] + (size_t) pos0[l] * kvd, cnt, nullptr);
    }
    cudaDeviceSynchronize();
    int bad = 0;
    for (int l = 0; l < n_lanes; ++l) {
        std::vector<uint16_t> a1(cache_n), a2(cache_n), b1(cache_n), b2(cache_n);
        cudaMemcpy(a1.data(), ck[l], cache_n * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(a2.data(), cv[l], cache_n * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(b1.data(), rk[l], cache_n * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(b2.data(), rv[l], cache_n * 2, cudaMemcpyDeviceToHost);
        if (std::memcmp(a1.data(), b1.data(), cache_n * 2) != 0 || std::memcmp(a2.data(), b2.data(), cache_n * 2) != 0)
            ++bad;
    }
    expect(bad == 0, label + ": caches differ from f32_to_f16_bulk in " + std::to_string(bad) + " lanes");
    std::printf("%s | k and v caches bitwise vs f32_to_f16_bulk\n", label.c_str());
    for (int l = 0; l < n_lanes; ++l) {
        cudaFree(ck[l]);
        cudaFree(cv[l]);
        cudaFree(rk[l]);
        cudaFree(rv[l]);
    }
    cudaFree(pos_dev);
}

// Median of 50 runs in ms of one lanes call against n_lanes one-row old calls, at the model's geometry.
void time_lanes(int n_lanes) {
    const GdpShape s{96, 8, 64, 32, 3};
    const Problem p = make_problem(s, n_lanes, 99, false);
    const size_t hist_off = (size_t) s.hv * s.v * s.k;
    const size_t lane_n = hist_off + 3 * (size_t) p.ch;
    Buf mixed(p.mixed), conv(p.conv), b(p.b), a(p.a), alog(p.alog), dt(p.dt);
    Buf fronts((size_t) n_lanes * p.ch), o((size_t) n_lanes * p.vd);
    std::vector<std::unique_ptr<Buf>> st(n_lanes);
    GdpLanes L;
    L.n = n_lanes;
    L.store = ~0ull;
    for (int l = 0; l < n_lanes; ++l) {
        st[l].reset(new Buf(lane_n));
        L.first[l] = l;
        L.rows[l] = 1;
        L.state[l] = st[l]->p;
    }
    auto lanes_call = [&] {
        gdp_front_lanes(mixed.p, conv.p, (int64_t) hist_off, L, fronts.p, s, 0);
        gdp_scan_lanes(L, fronts.p, b.p, a.p, alog.p, dt.p, o.p, s, 0);
    };
    auto old_calls = [&] {
        for (int l = 0; l < n_lanes; ++l) {
            gdp_front(mixed.p + (size_t) l * p.ch, conv.p, st[l]->p + hist_off, fronts.p + (size_t) l * p.ch, 1, s, 0);
            gdp_scan(st[l]->p, fronts.p + (size_t) l * p.ch, b.p + (size_t) l * s.m * s.hv, a.p + (size_t) l * s.hv,
                     alog.p, dt.p, o.p + (size_t) l * p.vd, 1, s, 0);
        }
    };
    auto median_ms = [](auto fn) {
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        for (int i = 0; i < 3; ++i) fn();
        std::vector<float> t(50);
        for (auto& x : t) {
            cudaEventRecord(e0, 0);
            fn();
            cudaEventRecord(e1, 0);
            cudaEventSynchronize(e1);
            cudaEventElapsedTime(&x, e0, e1);
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        std::sort(t.begin(), t.end());
        return 0.5 * (t[24] + t[25]);
    };
    const double ml = median_ms(lanes_call), mo = median_ms(old_calls);
    std::printf("timing n=%d one-row lanes: lanes call %.4f ms, %d old calls %.4f ms (median of 50, real shape)\n",
                n_lanes, ml, n_lanes, mo);
}

// bf16, nearest even, as the kernel rounds
uint16_t to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// A bf16 state: rows of one call, and of a lane, equal the fp32 scan row by row with its state rounded in between; store
// false leaves the state.
void run_bf16(const GdpShape& s, unsigned long long seed) {
    const int W = 8;
    const Problem p = make_problem(s, W, seed, false);
    const size_t n = (size_t) s.hv * s.v * s.k;
    GdpShape h = s;
    h.bf16 = true;
    std::vector<float> wide(n), packed(n / 2);
    const auto pack = [&](std::vector<float>& x) {   // rounds x and packs it
        for (size_t i = 0; i < n; ++i) {
            const uint16_t b = to_bf16(x[i]);
            const uint32_t u = (uint32_t) b << 16;
            std::memcpy(&x[i], &u, 4);
            std::memcpy((char*) packed.data() + 2 * i, &b, 2);
        }
    };
    for (size_t i = 0; i < n; ++i) wide[i] = p.state[i];
    pack(wide);
    const std::vector<float> start = packed;
    Buf mixed(p.mixed), conv(p.conv), hist(p.hist), b(p.b), a(p.a), alog(p.alog), dt(p.dt);
    Buf fronts((size_t) W * p.ch), o_ref((size_t) W * p.vd), o((size_t) W * p.vd), o_lane((size_t) W * p.vd);
    bool ok = gdp_front(mixed.p, conv.p, hist.p, fronts.p, W, s, 0, false);
    for (int t = 0; t < W; ++t) {
        Buf st(wide);
        ok = ok && gdp_scan(st.p, fronts.p + (size_t) t * p.ch, b.p + (size_t) t * s.m * s.hv, a.p + (size_t) t * s.hv, alog.p,
                            dt.p, o_ref.p + (size_t) t * p.vd, 1, s, 0);
        wide = st.get(n);
        pack(wide);
    }
    Buf one(start), lane(start), kept(start);
    ok = ok && gdp_scan(kept.p, fronts.p, b.p, a.p, alog.p, dt.p, o.p, W, h, 0, false) &&
         gdp_scan(one.p, fronts.p, b.p, a.p, alog.p, dt.p, o.p, W, h, 0);
    GdpLanes L;
    L.n = 1;
    L.store = 1;
    L.first[0] = 0;
    L.rows[0] = W;
    L.state[0] = lane.p;
    ok = ok && gdp_scan_lanes(L, fronts.p, b.p, a.p, alog.p, dt.p, o_lane.p, h, 0);
    const std::string label = "bf16 state k=" + std::to_string(s.k);
    expect(ok, label + ": a kernel refused a supported shape");
    const size_t no = (size_t) W * p.vd;
    expect(bits_eq(o.get(no), o_ref.get(no), no) && bits_eq(one.get(n / 2), packed, n / 2),
           label + ": not the fp32 scan with its state rounded after each row");
    expect(bits_eq(o_lane.get(no), o_ref.get(no), no) && bits_eq(lane.get(n / 2), packed, n / 2), label + ": a lane differs");
    expect(bits_eq(kept.get(n / 2), start, n / 2), label + ": store false wrote the state");
    std::printf("%s | %d rows, alone and as a lane: bitwise the rounded fp32 scan\n", label.c_str(), W);
}

// gdp_scan_defer over random sets of lanes with flushes in between: each lane's outputs and, once flushed, its state are
// those of gdp_scan token by token, whatever the other lanes do.
void run_defer(GdpShape s, bool bf16, int n_lanes, unsigned long long seed) {
    const int W = 12;
    const Problem p = make_problem(s, W, seed, false);
    s.bf16 = bf16;
    const size_t ns = (size_t) s.state_floats(), nl = (size_t) s.log_floats();
    Buf mixed(p.mixed), conv(p.conv), hist(p.hist), b(p.b), a(p.a), alog(p.alog), dt(p.dt);
    Buf fronts((size_t) W * p.ch), o((size_t) kGdpLanes * p.vd), o_ref((size_t) W * p.vd);
    bool ok = gdp_front(mixed.p, conv.p, hist.p, fronts.p, W, s, 0, false);
    // every lane runs the same tokens from the same state, each at its own pace; ref[t] is the state after t tokens
    std::vector<std::vector<float>> ref;
    std::vector<float> start(ns, 0.0f);
    Buf rs(start);
    ref.push_back(start);
    for (int t = 0; t < W; ++t) {
        ok = ok && gdp_scan(rs.p, fronts.p + (size_t) t * p.ch, b.p + (size_t) t * s.m * s.hv, a.p + (size_t) t * s.hv, alog.p,
                            dt.p, o_ref.p + (size_t) t * p.vd, 1, s, 0);
        ref.push_back(rs.get(ns));
    }
    const std::vector<float> want = o_ref.get((size_t) W * p.vd);
    Buf states(std::vector<float>(ns * n_lanes, 0.0f)), logs(std::vector<float>(nl * n_lanes, 7.0f));
    Buf lf((size_t) kGdpLanes * p.ch), lb((size_t) kGdpLanes * s.m * s.hv), la((size_t) kGdpLanes * s.hv);
    int32_t* pend = nullptr;
    ok = ok && cudaMalloc((void**) &pend, kGdpLanes * sizeof(int32_t)) == cudaSuccess;
    std::vector<int> at((size_t) n_lanes, 0);
    std::vector<bool> has((size_t) n_lanes, false);
    std::mt19937 rng((unsigned) seed);
    bool out_ok = true, state_ok = true;
    for (int step = 0; ok && step < 3 * W; ++step) {
        GdpLanes L, F;
        std::vector<int32_t> flags;
        std::vector<int> of;
        for (int l = 0; l < n_lanes; ++l) {
            if (at[(size_t) l] == W || (step && rng() % 3 == 0)) continue;
            const int i = L.n++, t = at[(size_t) l];
            L.first[i] = i, L.rows[i] = 1, L.state[i] = states.p + ns * l, L.log[i] = logs.p + nl * l, L.store |= 1ull << i;
            flags.push_back(has[(size_t) l]);
            of.push_back(l);
            cudaMemcpy(lf.p + (size_t) i * p.ch, fronts.p + (size_t) t * p.ch, p.ch * sizeof(float), cudaMemcpyDeviceToDevice);
            cudaMemcpy(lb.p + (size_t) i * s.m * s.hv, b.p + (size_t) t * s.m * s.hv, s.m * s.hv * sizeof(float), cudaMemcpyDeviceToDevice);
            cudaMemcpy(la.p + (size_t) i * s.hv, a.p + (size_t) t * s.hv, s.hv * sizeof(float), cudaMemcpyDeviceToDevice);
        }
        if (L.n == 0) continue;
        cudaMemcpy(pend, flags.data(), flags.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        ok = gdp_scan_defer(L, pend, lf.p, lb.p, la.p, alog.p, dt.p, o.p, s, 0);
        const std::vector<float> got = o.get((size_t) L.n * p.vd);
        for (int i = 0; i < L.n; ++i) {
            const size_t l = (size_t) of[(size_t) i];
            out_ok = out_ok && std::memcmp(got.data() + (size_t) i * p.vd, want.data() + (size_t) at[l] * p.vd, p.vd * sizeof(float)) == 0;
            ++at[l];
            has[l] = !has[l];
            if (has[l] && rng() % 4 == 0) {
                F.state[F.n] = states.p + ns * l, F.log[F.n++] = logs.p + nl * l;
                has[l] = false;
            }
        }
        if (F.n) ok = ok && gdp_flush(F, s, 0);
        for (size_t l = 0; l < (size_t) n_lanes; ++l) {   // a lane with nothing pending is current, any other one token behind
            std::vector<float> x(ns);
            cudaMemcpy(x.data(), states.p + ns * l, ns * sizeof(float), cudaMemcpyDeviceToHost);
            state_ok = state_ok && bits_eq(x, ref[(size_t) (at[l] - (has[l] ? 1 : 0))], ns);
        }
    }
    cudaFree(pend);
    const std::string label = "deferred writes k=" + std::to_string(s.k) + (bf16 ? " bf16" : " fp32") + " lanes=" + std::to_string(n_lanes);
    expect(ok, label + ": a kernel refused a supported shape");
    expect(out_ok, label + ": outputs differ from gdp_scan");
    expect(state_ok, label + ": states differ from gdp_scan");
    std::printf("%s | %d tokens a lane, flushes in between: bitwise gdp_scan\n", label.c_str(), W);
}

void check_unsupported() {
    const GdpShape bad{5, 2, 32, 32, 2};  // hv not a multiple of hk
    expect(!gdp_supported(bad), "gdp_supported accepts hv not a multiple of hk");
    Buf x(4096);
    const bool r1 = gdp_front(x.p, x.p, x.p, x.p, 2, bad, 0);
    const bool r2 = gdp_scan(x.p, x.p, x.p, x.p, x.p, x.p, x.p, 2, bad, 0);
    const bool r3 = gdp_close(x.p, x.p, x.p, x.p, 2, 1e-5f, bad, 0);
    expect(!r1 && !r2 && !r3, "an entry point accepted hv not a multiple of hk");
}

}  // namespace

int main() {
    // the engine kernels build for sm_120 only; pick the first card that runs them
    int n_gpus = 0;
    if (cudaGetDeviceCount(&n_gpus) != cudaSuccess) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    bool have_device = false;
    for (int d = 0; d < n_gpus; ++d) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) continue;
        if (prop.major == 12) {
            if (cudaSetDevice(d) != cudaSuccess) continue;
            have_device = true;
            break;
        }
    }
    if (!have_device) {
        std::printf("SKIP: no sm_120 device\n");
        return 77;
    }

    const GdpShape real{96, 8, 64, 32, 3};
    const GdpShape small{4, 2, 32, 32, 2};
    expect(gdp_supported(real), "the real shape is not supported");
    expect(gdp_supported(small), "the small shape is not supported");

    const int kRows[] = {1, 2, 3, 5, 8, 9, 16, 64, 65, 128};
    unsigned long long seed = 1;
    for (int r : kRows) {
        run_case("real", real, r, seed++, false);
        run_case("small", small, r, seed++, false);
    }
    run_case("real", real, 5, seed++, true);
    run_case("small", small, 5, seed++, true);
    run_store(real, seed++);
    run_store(small, seed++);
    run_bf16(real, seed++);
    run_bf16(small, seed++);
    run_bf16({4, 2, 16, 32, 2}, seed++);
    run_bf16({4, 2, 128, 32, 2}, seed++);
    for (int n : {1, 3, 32, 64}) {
        run_lanes("real", real, n, seed++, false);
        run_lanes("small", small, n, seed++, true);
        run_kv_put(n, seed++);
    }
    for (const bool bf : {false, true}) {
        run_defer(real, bf, 32, seed++);
        run_defer(small, bf, 5, seed++);
        run_defer({4, 2, 16, 32, 4}, bf, 3, seed++);
        run_defer({4, 2, 128, 32, 1}, bf, 7, seed++);
    }
    check_unsupported();
    time_lanes(32);
    time_lanes(8);

    if (g_failures != 0) {
        std::printf("GDP PARITY: %d FAILURES\n", g_failures);
        return 1;
    }
    std::printf("GDP PARITY: ok\n");
    return 0;
}
