// tests/models/qwen4exp/kernels/loop_parity.cpp - the looped adapter's kernels (basalt/models/qwen4exp/kernels/loop.hpp)
// against a host reference in double precision, at the model's geometry (hc 4 x 2560, entry/mixer rank 128, LoRA rank
// 16 at every target's shape):
//   1. grouped RMSNorm and its rms
//   2. the workspace entry
//   3. the cross-pass mixer
//   4. the LoRA at every target shape
//   5. a row's output is bitwise the same alone and at every position of windows of 1..8 rows
// All kernels are new: there is no current Basalt kernel to compare with.  --bench prints µs per call and GB/s.
#include "basalt/models/qwen4exp/kernels/loop.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {

int g_fail = 0;
constexpr int64_t N = 2560, HC = 4, HCD = HC * N, MR = 128, LR = 16, MAXT = 8;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
float* dalloc(size_t n) {
    float* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(float)), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(float)), "memset");
    return p;
}
void up(float* d, const std::vector<float>& h) { ck(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice), "up"); }
std::vector<float> down(const float* d, size_t n) {
    std::vector<float> h(n);
    ck(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost), "down");
    return h;
}
void check(bool ok, const std::string& what) {
    std::printf("  %-70s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

std::mt19937 rng(4321);
std::vector<float> randn(size_t n, float scale) {
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<float> v(n);
    for (float& x : v) x = nd(rng);
    return v;
}

// max abs and max relative error (relative to the reference's largest magnitude per check, so near-zero outputs of a
// sum do not dominate)
struct Err {
    double abs = 0, rel = 0;
};
Err compare(const std::vector<float>& got, const std::vector<double>& ref) {
    Err e;
    double peak = 0;
    for (double r : ref) peak = std::max(peak, std::fabs(r));
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = std::fabs((double) got[i] - ref[i]);
        e.abs = std::max(e.abs, d);
        e.rel = std::max(e.rel, d / std::max(std::fabs(ref[i]), 1e-3 * peak));
    }
    return e;
}
void report(const char* what, const Err& e, double tol) {
    char line[160];
    std::snprintf(line, sizeof line, "%s: max abs %.3g, max rel %.3g", what, e.abs, e.rel);
    check(e.rel < tol, line);
}

std::vector<double> ref_grms(const std::vector<float>& x, const float* w, int64_t n, std::vector<double>* rms) {
    std::vector<double> y(x.size());
    if (rms) rms->assign((size_t) (n * HC), 0.0);
    for (int64_t t = 0; t < n; ++t)
        for (int64_t c = 0; c < HC; ++c) {
            const float* xr = x.data() + (t * HC + c) * N;
            double s = 0;
            for (int64_t i = 0; i < N; ++i) s += (double) xr[i] * xr[i];
            const double ms = s / N + 1e-6;
            if (rms) (*rms)[(size_t) (t * HC + c)] = std::sqrt(ms);
            for (int64_t i = 0; i < N; ++i) y[(size_t) ((t * HC + c) * N + i)] = xr[i] / std::sqrt(ms) * w[c * N + i];
        }
    return y;
}

// out[t][j] = b[j] . (a . x[t]) in double
std::vector<double> ref_low_rank(const std::vector<double>& x, int64_t in, const std::vector<float>& a,
                                 const std::vector<float>& b, int64_t out, int64_t rank, int64_t n) {
    std::vector<double> tmp((size_t) (n * rank)), y((size_t) (n * out));
    for (int64_t t = 0; t < n; ++t)
        for (int64_t r = 0; r < rank; ++r) {
            double s = 0;
            for (int64_t j = 0; j < in; ++j) s += x[(size_t) (t * in + j)] * a[(size_t) (r * in + j)];
            tmp[(size_t) (t * rank + r)] = s;
        }
    for (int64_t t = 0; t < n; ++t)
        for (int64_t o = 0; o < out; ++o) {
            double s = 0;
            for (int64_t r = 0; r < rank; ++r) s += tmp[(size_t) (t * rank + r)] * b[(size_t) (o * rank + r)];
            y[(size_t) (t * out + o)] = s;
        }
    return y;
}

struct Tables {
    std::vector<float> ns_w, na_w, ea, eb, gs, gm, mn_w, ma, mb, g, dk;
    float *d_ns_w, *d_na_w, *d_ea, *d_eb, *d_gs, *d_gm, *d_mn_w, *d_ma, *d_mb, *d_g, *d_dk;
    k::LoopEntry e;
    k::LoopMixer m;
};

Tables make_tables() {
    Tables t;
    t.ns_w = randn(HCD, 0.5f); t.na_w = randn(HCD, 0.5f);
    t.ea = randn((size_t) (MR * 2 * HCD), 0.01f); t.eb = randn((size_t) (HCD * MR), 0.05f);
    t.gs = randn(HCD, 0.3f); for (float& v : t.gs) v = std::tanh(v);
    t.gm = randn(HCD, 0.3f);
    t.mn_w = randn(HCD, 0.5f); t.ma = randn((size_t) (MR * HCD), 0.01f); t.mb = randn((size_t) (HCD * MR), 0.05f);
    t.g = randn(HCD, 0.2f); t.dk = randn(HCD, 0.1f);
    auto put = [](const std::vector<float>& h) { float* d = dalloc(h.size()); up(d, h); return d; };
    t.d_ns_w = put(t.ns_w); t.d_na_w = put(t.na_w); t.d_ea = put(t.ea); t.d_eb = put(t.eb); t.d_gs = put(t.gs); t.d_gm = put(t.gm);
    t.d_mn_w = put(t.mn_w); t.d_ma = put(t.ma); t.d_mb = put(t.mb); t.d_g = put(t.g); t.d_dk = put(t.dk);
    t.e = {t.d_ns_w, t.d_na_w, t.d_ea, t.d_eb, t.d_gs, t.d_gm, (int) MR};
    t.m = {t.d_mn_w, t.d_ma, t.d_mb, t.d_g, t.d_dk, (int) MR};
    return t;
}

struct LoraShape {
    const char* name;
    int64_t in, out;
};
const LoraShape kShapes[] = {{"qkv", 2560, 10240}, {"z", 2560, 6144}, {"a/b", 2560, 48}, {"gdn out", 6144, 2560},
                             {"q", 2560, 12288}, {"k/v", 2560, 512}, {"o", 6144, 2560}, {"router gate", 2560, 512},
                             {"shexp gate/up", 2560, 640}, {"shexp down", 640, 2560}};

// the window check: `run(rows, n, out)` computes n rows from the host rows `rows` (row_floats each) into out
// (out_floats per row); every row alone, then at every position of windows of 1..MAXT, must give the same bits
bool window_independent(const std::vector<float>& rows, int64_t row_floats, int64_t out_floats,
                        const std::function<std::vector<float>(const std::vector<float>&, int64_t)>& run) {
    std::vector<std::vector<float>> alone((size_t) MAXT);
    for (int64_t r = 0; r < MAXT; ++r)
        alone[(size_t) r] = run(std::vector<float>(rows.begin() + r * row_floats, rows.begin() + (r + 1) * row_floats), 1);
    for (int64_t n = 1; n <= MAXT; ++n)
        for (int64_t p = 0; p < n; ++p) {
            // row r at position p, the others other rows
            const int64_t r = (n * 3 + p) % MAXT;
            std::vector<float> win((size_t) (n * row_floats));
            for (int64_t i = 0; i < n; ++i) {
                const int64_t src = i == p ? r : (r + 1 + i) % MAXT;
                std::copy(rows.begin() + src * row_floats, rows.begin() + (src + 1) * row_floats, win.begin() + i * row_floats);
            }
            const std::vector<float> o = run(win, n);
            if (std::memcmp(o.data() + p * out_floats, alone[(size_t) r].data(), (size_t) out_floats * 4) != 0) return false;
        }
    return true;
}

double time_us(const std::function<void()>& f) {
    for (int i = 0; i < 3; ++i) f();
    ck(cudaDeviceSynchronize(), "sync");
    const int iters = 50;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) f();
    ck(cudaDeviceSynchronize(), "sync");
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    const int64_t n = MAXT;
    Tables tb = make_tables();
    float *dA = dalloc(n * HCD), *dM = dalloc(n * HCD), *dR = dalloc(n * HCD), *dY = dalloc(n * 12288), *dX = dalloc(n * 6144);
    k::LoopScratch s{dalloc(n * HCD), dalloc(n * HCD), dalloc(n * HC), dalloc(n * MR)};

    std::printf("loop_parity: grouped RMSNorm\n");
    const std::vector<float> A = randn((size_t) (n * HCD), 1.5f), M = randn((size_t) (n * HCD), 2.0f), R0 = randn((size_t) (n * HCD), 1.0f);
    up(dA, A); up(dM, M);
    {
        std::vector<double> rms;
        const std::vector<double> y = ref_grms(A, tb.na_w.data(), n, &rms);
        k::loop_grms(dA, tb.d_na_w, s.na, s.rms, n, HC, N, nullptr);
        report("grms y", compare(down(s.na, (size_t) (n * HCD)), y), 1e-5);
        report("grms rms", compare(down(s.rms, (size_t) (n * HC)), rms), 1e-5);
    }

    std::printf("loop_parity: workspace entry\n");
    auto ref_entry = [&](const std::vector<float>& a, const std::vector<float>& m, int64_t rows) {
        std::vector<double> rms;
        const std::vector<double> ns = ref_grms(m, tb.ns_w.data(), rows, nullptr), na = ref_grms(a, tb.na_w.data(), rows, &rms);
        std::vector<double> cat((size_t) (rows * 2 * HCD));
        for (int64_t t = 0; t < rows; ++t) {
            std::copy(ns.begin() + t * HCD, ns.begin() + (t + 1) * HCD, cat.begin() + t * 2 * HCD);
            std::copy(na.begin() + t * HCD, na.begin() + (t + 1) * HCD, cat.begin() + t * 2 * HCD + HCD);
        }
        const std::vector<double> d = ref_low_rank(cat, 2 * HCD, tb.ea, tb.eb, HCD, MR, rows);
        std::vector<double> r((size_t) (rows * HCD));
        for (int64_t t = 0; t < rows; ++t)
            for (int64_t j = 0; j < HCD; ++j) {
                const size_t i = (size_t) (t * HCD + j);
                const double s_hat = ns[i] * rms[(size_t) (t * HC + j / N)];
                r[i] = a[i] + tb.gs[(size_t) j] * (s_hat - a[i]) + tb.gm[(size_t) j] * d[i];
            }
        return r;
    };
    k::loop_entry_rows(tb.e, dA, dM, dR, n, HC, N, s, nullptr);
    report("entry R", compare(down(dR, (size_t) (n * HCD)), ref_entry(A, M, n)), 1e-4);

    std::printf("loop_parity: cross-pass mixer\n");
    auto ref_mixer = [&](const std::vector<float>& r0, const std::vector<float>& m, int64_t rows) {
        const std::vector<double> u = ref_grms(m, tb.mn_w.data(), rows, nullptr);
        const std::vector<double> d = ref_low_rank(u, HCD, tb.ma, tb.mb, HCD, MR, rows);
        std::vector<double> r((size_t) (rows * HCD));
        for (int64_t t = 0; t < rows; ++t)
            for (int64_t j = 0; j < HCD; ++j) {
                const size_t i = (size_t) (t * HCD + j);
                r[i] = r0[i] + tb.dk[(size_t) j] * r0[i] + tb.g[(size_t) j] * d[i];
            }
        return r;
    };
    up(dR, R0);
    k::loop_mixer_rows(tb.m, dM, dR, n, HC, N, s, nullptr);
    report("mixer R", compare(down(dR, (size_t) (n * HCD)), ref_mixer(R0, M, n)), 1e-4);

    std::printf("loop_parity: LoRA (rank 16)\n");
    std::vector<std::vector<float>> la, lb;
    std::vector<float*> da, db;
    for (const LoraShape& sh : kShapes) {
        la.push_back(randn((size_t) (LR * sh.in), 0.02f));
        lb.push_back(randn((size_t) (sh.out * LR), 0.2f));
        da.push_back(dalloc(la.back().size())); up(da.back(), la.back());
        db.push_back(dalloc(lb.back().size())); up(db.back(), lb.back());
    }
    for (size_t i = 0; i < std::size(kShapes); ++i) {
        const LoraShape& sh = kShapes[i];
        const k::LoopLora w{da[i], db[i], (int) sh.in, (int) sh.out, (int) LR};
        const std::vector<float> x = randn((size_t) (n * sh.in), 1.0f), y0 = randn((size_t) (n * sh.out), 1.0f);
        up(dX, x); up(dY, y0);
        k::loop_lora_rows(w, dX, sh.in, dY, sh.out, n, s.tmp, nullptr);
        std::vector<double> xd(x.begin(), x.end());
        std::vector<double> ref = ref_low_rank(xd, sh.in, la[i], lb[i], sh.out, LR, n);
        for (size_t j = 0; j < ref.size(); ++j) ref[j] += y0[j];
        report((std::string("lora ") + sh.name).c_str(), compare(down(dY, (size_t) (n * sh.out)), ref), 1e-4);
    }

    std::printf("loop_parity: window width and position\n");
    {
        // entry: a row is (anchor row, M row)
        std::vector<float> rows((size_t) (MAXT * 2 * HCD));
        for (int64_t r = 0; r < MAXT; ++r) {
            std::copy(A.begin() + r * HCD, A.begin() + (r + 1) * HCD, rows.begin() + r * 2 * HCD);
            std::copy(M.begin() + r * HCD, M.begin() + (r + 1) * HCD, rows.begin() + r * 2 * HCD + HCD);
        }
        auto split = [&](const std::vector<float>& win, int64_t rn) {
            std::vector<float> a((size_t) (rn * HCD)), m((size_t) (rn * HCD));
            for (int64_t t = 0; t < rn; ++t) {
                std::copy(win.begin() + t * 2 * HCD, win.begin() + t * 2 * HCD + HCD, a.begin() + t * HCD);
                std::copy(win.begin() + t * 2 * HCD + HCD, win.begin() + (t + 1) * 2 * HCD, m.begin() + t * HCD);
            }
            up(dA, a); up(dM, m);
        };
        check(window_independent(rows, 2 * HCD, HCD, [&](const std::vector<float>& win, int64_t rn) {
                  split(win, rn);
                  k::loop_entry_rows(tb.e, dA, dM, dR, rn, HC, N, s, nullptr);
                  return down(dR, (size_t) (rn * HCD));
              }), "entry: a row alone = the row at every position of 1..8");
        check(window_independent(rows, 2 * HCD, HCD, [&](const std::vector<float>& win, int64_t rn) {
                  split(win, rn);   // (R row, M row)
                  ck(cudaMemcpy(dR, dA, (size_t) (rn * HCD) * 4, cudaMemcpyDeviceToDevice), "copy");
                  k::loop_mixer_rows(tb.m, dM, dR, rn, HC, N, s, nullptr);
                  return down(dR, (size_t) (rn * HCD));
              }), "mixer: a row alone = the row at every position of 1..8");
        for (size_t i : {(size_t) 0, (size_t) 3, (size_t) 9}) {
            const LoraShape& sh = kShapes[i];
            const k::LoopLora w{da[i], db[i], (int) sh.in, (int) sh.out, (int) LR};
            // a row is (x row, y row)
            const std::vector<float> xr = randn((size_t) (MAXT * (sh.in + sh.out)), 1.0f);
            check(window_independent(xr, sh.in + sh.out, sh.out, [&](const std::vector<float>& win, int64_t rn) {
                      std::vector<float> x((size_t) (rn * sh.in)), y((size_t) (rn * sh.out));
                      for (int64_t t = 0; t < rn; ++t) {
                          std::copy(win.begin() + t * (sh.in + sh.out), win.begin() + t * (sh.in + sh.out) + sh.in, x.begin() + t * sh.in);
                          std::copy(win.begin() + t * (sh.in + sh.out) + sh.in, win.begin() + (t + 1) * (sh.in + sh.out), y.begin() + t * sh.out);
                      }
                      up(dX, x); up(dY, y);
                      k::loop_lora_rows(w, dX, sh.in, dY, sh.out, rn, s.tmp, nullptr);
                      return down(dY, (size_t) (rn * sh.out));
                  }), std::string("lora ") + sh.name + ": a row alone = the row at every position of 1..8");
        }
    }

    if (bench) {
        std::printf("loop_parity --bench\n");
        for (int64_t bn : {1, 4, 8}) {
            const double ug = time_us([&] { k::loop_grms(dA, tb.d_na_w, s.na, s.rms, bn, HC, N, nullptr); });
            const double ue = time_us([&] { k::loop_entry_rows(tb.e, dA, dM, dR, bn, HC, N, s, nullptr); });
            const double um = time_us([&] { k::loop_mixer_rows(tb.m, dM, dR, bn, HC, N, s, nullptr); });
            const k::LoopLora wq{da[0], db[0], 2560, 10240, (int) LR};
            const double ul = time_us([&] { k::loop_lora_rows(wq, dX, 2560, dY, 10240, bn, s.tmp, nullptr); });
            const double bg = (2.0 * bn * HCD + HCD) * 4, be = (MR * 2 * HCD + HCD * MR + bn * 6.0 * HCD) * 4,
                         bm = (2.0 * MR * HCD + bn * 4.0 * HCD) * 4, bl = (LR * 2560.0 + 10240.0 * LR + bn * (2560 + 2 * 10240.0)) * 4;
            std::printf("  n=%lld  grms %.2f us %.0f GB/s | entry %.2f us %.0f GB/s | mixer %.2f us %.0f GB/s | lora qkv %.2f us %.0f GB/s\n",
                        (long long) bn, ug, bg / ug / 1e3, ue, be / ue / 1e3, um, bm / um / 1e3, ul, bl / ul / 1e3);
        }
    }
    std::printf("loop_parity: %s\n", g_fail == 0 ? "ok" : "FAILED");
    return g_fail == 0 ? 0 : 1;
}
