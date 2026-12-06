// tests/models/qwen4exp/kernels/loop_parity.cpp - the looped adapter's kernels (basalt/models/qwen4exp/kernels/loop.hpp)
// against a host reference in double precision, at the model's geometry (hc 4 x 2048, entry/mixer rank 128, LoRA rank
// 16 at every target's shape):
//   1. grouped RMSNorm and its rms
//   2. the workspace entry
//   3. the cross-pass mixer
//   4. the LoRA at every target shape
//   5. a row's output is bitwise the same alone and at every position of windows of 1..8 rows
//   6. the shared expert's LoRA hook (shared_expert_multi with Q8_0 weights) against a double reference that rounds
//      x and the SwiGLU rows to q8_1 as the kernels do, with and without the LoRAs
// All kernels are new: there is no current Basalt kernel to compare with.
// --bench: µs per call (median of 200 timed calls after warm-up, cudaEvent) and GB/s against the bytes each call must move
// (weights once, the rows read and written), at windows of 1 and 8 rows.
#include "basalt/models/qwen4exp/kernels/loop.hpp"
#include "basalt/models/qwen4exp/kernels/shared_expert.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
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
constexpr int64_t HC = 4, MR = 128, LR = 16, MAXT = 8;
int64_t N = 2048, HCD = HC * N;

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

std::vector<double> ref_rms_match(const std::vector<double>& src, const std::vector<float>& ref, int64_t n) {
    std::vector<double> out(src.size());
    for (int64_t t = 0; t < n * HC; ++t) {
        double ss = 0, rs = 0;
        for (int64_t j = 0; j < N; ++j) {
            const size_t i = (size_t) (t * N + j);
            ss += src[i] * src[i];
            rs += (double) ref[i] * ref[i];
        }
        const double scale = std::sqrt(rs / N + 1e-6) / std::sqrt(ss / N + 1e-6);
        for (int64_t j = 0; j < N; ++j) out[(size_t) (t * N + j)] = src[(size_t) (t * N + j)] * scale;
    }
    return out;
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
    for (float& v : t.ns_w) v += 1.0f;
    for (float& v : t.na_w) v += 1.0f;
    t.ea = randn((size_t) (MR * 2 * HCD), 0.01f); t.eb = randn((size_t) (HCD * MR), 0.05f);
    t.gs = randn(HCD, 0.3f); for (float& v : t.gs) v = std::tanh(v);
    t.gm = randn(HCD, 0.3f);
    t.mn_w = randn(HCD, 0.5f); t.ma = randn((size_t) (MR * HCD), 0.01f); t.mb = randn((size_t) (HCD * MR), 0.05f);
    t.g = randn(HCD, 0.2f); t.dk = randn(HCD, 0.1f);
    for (float& v : t.mn_w) v += 1.0f;
    for (float& v : t.gm) v = std::tanh(v);
    for (float& v : t.g) v = std::tanh(v);
    for (float& v : t.dk) v = std::tanh(v);
    auto put = [](const std::vector<float>& h) { float* d = dalloc(h.size()); up(d, h); return d; };
    t.d_ns_w = put(t.ns_w); t.d_na_w = put(t.na_w); t.d_ea = put(t.ea); t.d_eb = put(t.eb); t.d_gs = put(t.gs); t.d_gm = put(t.gm);
    t.d_mn_w = put(t.mn_w); t.d_ma = put(t.ma); t.d_mb = put(t.mb); t.d_g = put(t.g); t.d_dk = put(t.dk);
    t.e = {t.d_ns_w, t.d_na_w, t.d_ea, t.d_eb, t.d_gs, t.d_gm, (int) MR};
    t.m = {t.d_mn_w, t.d_ma, t.d_mb, t.d_g, t.d_dk, (int) MR, (int) N};
    return t;
}

struct LoraShape {
    const char* name;
    int64_t in, out;
};
const LoraShape kShapes[] = {{"qkv", 2048, 8192}, {"z", 2048, 4096}, {"a/b", 2048, 32}, {"gdn out", 4096, 2048},
                             {"q", 2048, 8192}, {"k/v", 2048, 512}, {"o", 4096, 2048}, {"router gate", 2048, 256},
                             {"shexp gate/up", 2048, 512}, {"shexp down", 512, 2048}};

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

// the median of 200 timed calls of f on `stream` after 10 warm-up calls, in µs
double time_us(const std::function<void()>& f, cudaStream_t stream = nullptr) {
    for (int i = 0; i < 10; ++i) f();
    ck(cudaStreamSynchronize(stream), "sync");
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    std::vector<float> t(200);
    for (float& v : t) {
        ck(cudaEventRecord(e0, stream), "record");
        f();
        ck(cudaEventRecord(e1, stream), "record");
        ck(cudaEventSynchronize(e1), "sync");
        ck(cudaEventElapsedTime(&v, e0, e1), "elapsed");
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    std::nth_element(t.begin(), t.begin() + t.size() / 2, t.end());
    return t[t.size() / 2] * 1000.0;
}
void bench_line(const char* what, int64_t n, double us, double bytes) {
    std::printf("  %-28s n=%lld %8.2f us %7.1f GB/s  (%.2f MB)\n", what, (long long) n, us, bytes / us / 1e3, bytes / 1e6);
}

// q8_1 rounding of a row (blocks of 32: d = amax / 127 stored as f16, q = round(x / d)), dequantized
std::vector<double> q8_1_row(const float* x, int64_t n) {
    std::vector<double> r((size_t) n);
    for (int64_t b = 0; b < n; b += 32) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b + i]));
        const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        const double dh = basalt::kernels::f32_from_f16(basalt::kernels::f16_from_f32(d));
        for (int i = 0; i < 32; ++i) r[(size_t) (b + i)] = std::roundf(x[b + i] * id) * dh;
    }
    return r;
}

// a random [rows, cols] matrix as Q8_0 blocks (f16 d, 32 int8) and its dequantized values
struct Q80 {
    std::vector<uint8_t> blocks;
    std::vector<double> w;
};
Q80 make_q80(int64_t rows, int64_t cols, float scale) {
    Q80 q;
    q.blocks.resize((size_t) (rows * cols / 32 * 34));
    q.w.resize((size_t) (rows * cols));
    const std::vector<float> v = randn((size_t) (rows * cols), scale);
    for (int64_t b = 0; b < rows * cols / 32; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[(size_t) (b * 32 + i)]));
        const uint16_t dh = basalt::kernels::f16_from_f32(amax / 127.0f);
        const float d = basalt::kernels::f32_from_f16(dh);
        uint8_t* blk = q.blocks.data() + b * 34;
        std::memcpy(blk, &dh, 2);
        for (int i = 0; i < 32; ++i) {
            const int qi = d != 0.0f ? (int) std::lround(v[(size_t) (b * 32 + i)] / d) : 0;
            blk[2 + i] = (uint8_t) (int8_t) std::max(-127, std::min(127, qi));
            q.w[(size_t) (b * 32 + i)] = (int8_t) blk[2 + i] * (double) d;
        }
    }
    return q;
}

// the shared expert's LoRA hook: shared_expert_multi on n rows, Q8_0 weights, against the double reference
void shared_lora(int64_t n, bool bench = false) {
    constexpr int64_t E = 2560, F = 640;
    const Q80 wg = make_q80(F, E, 0.03f), wu = make_q80(F, E, 0.03f), wd = make_q80(E, F, 0.05f);
    const std::vector<float> x = randn((size_t) (n * E), 1.0f), ginp = randn(E, 0.02f);
    std::vector<uint16_t> ginp_bf((size_t) E);
    for (int64_t j = 0; j < E; ++j) ginp_bf[(size_t) j] = basalt::kernels::bf16_from_f32(ginp[(size_t) j]);
    const std::vector<float> ga = randn((size_t) (LR * E), 0.02f), gb = randn((size_t) (F * LR), 0.5f);
    const std::vector<float> ua = randn((size_t) (LR * E), 0.02f), ub = randn((size_t) (F * LR), 0.5f);
    const std::vector<float> da = randn((size_t) (LR * F), 0.05f), db = randn((size_t) (E * LR), 0.5f);
    auto dev = [](const void* h, size_t bytes) { void* d = nullptr; ck(cudaMalloc(&d, bytes), "malloc"); ck(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice), "up"); return d; };
    void *d_wg = dev(wg.blocks.data(), wg.blocks.size()), *d_wu = dev(wu.blocks.data(), wu.blocks.size()),
         *d_wd = dev(wd.blocks.data(), wd.blocks.size()), *d_gi = dev(ginp_bf.data(), ginp_bf.size() * 2);
    float *d_x = (float*) dev(x.data(), x.size() * 4), *d_ga = (float*) dev(ga.data(), ga.size() * 4),
          *d_gb = (float*) dev(gb.data(), gb.size() * 4), *d_ua = (float*) dev(ua.data(), ua.size() * 4),
          *d_ub = (float*) dev(ub.data(), ub.size() * 4), *d_da = (float*) dev(da.data(), da.size() * 4),
          *d_db = (float*) dev(db.data(), db.size() * 4);
    float *d_gate = dalloc((size_t) (n * F)), *d_up = dalloc((size_t) (n * F)), *d_g = dalloc((size_t) n + 4),
          *d_out = dalloc((size_t) (n * E)), *d_tmp = dalloc(8 * LR);
    void* d_q = nullptr;
    ck(cudaMalloc(&d_q, k::native_q8_1_bytes((int) E, (int) n)), "q8_1");
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    k::NativeSharedWeights nsw;
    nsw.gate_type = 8; nsw.gate_data = d_wg; nsw.up_type = 8; nsw.up_data = d_wu; nsw.down_type = 8; nsw.down_data = d_wd;
    nsw.q8_1 = d_q;
    const k::LoopLora lg{d_ga, d_gb, (int) E, (int) F, (int) LR}, lu{d_ua, d_ub, (int) E, (int) F, (int) LR},
                      ld{d_da, d_db, (int) F, (int) E, (int) LR};
    const k::LoopSharedLora sl{&lg, &lu, &ld, d_tmp};
    for (const bool with : {false, true}) {
        std::vector<double> ref((size_t) (n * E));
        for (int64_t t = 0; t < n; ++t) {
            const float* xr = x.data() + t * E;
            const std::vector<double> xq = q8_1_row(xr, E);
            auto lora = [&](const std::vector<float>& a, const std::vector<float>& b, const float* in, int64_t nin, int64_t o) {
                double s = 0;
                for (int64_t r = 0; r < LR; ++r) {
                    double ar = 0;
                    for (int64_t j = 0; j < nin; ++j) ar += (double) a[(size_t) (r * nin + j)] * in[j];
                    s += (double) b[(size_t) (o * LR + r)] * ar;
                }
                return s;
            };
            std::vector<float> h((size_t) F);
            for (int64_t o = 0; o < F; ++o) {
                double gv = 0, uv = 0;
                for (int64_t j = 0; j < E; ++j) {
                    gv += xq[(size_t) j] * wg.w[(size_t) (o * E + j)];
                    uv += xq[(size_t) j] * wu.w[(size_t) (o * E + j)];
                }
                if (with) { gv += lora(ga, gb, xr, E, o); uv += lora(ua, ub, xr, E, o); }
                h[(size_t) o] = (float) (gv / (1.0 + std::exp(-gv)) * uv);
            }
            const std::vector<double> hq = q8_1_row(h.data(), F);
            double gs = 0;
            for (int64_t j = 0; j < E; ++j) gs += (double) xr[j] * basalt::kernels::f32_from_bf16(ginp_bf[(size_t) j]);
            const double sg = 1.0 / (1.0 + std::exp(-gs));
            for (int64_t o = 0; o < E; ++o) {
                double v = 0;
                for (int64_t j = 0; j < F; ++j) v += hq[(size_t) j] * wd.w[(size_t) (o * F + j)];
                if (with) v += lora(da, db, h.data(), F, o);
                ref[(size_t) (t * E + o)] = v * sg;
            }
        }
        k::shared_expert_multi((int) n, d_x, nsw, (const uint16_t*) d_gi, d_gate, d_up, d_g, d_out, E, F, st, nullptr,
                               with ? &sl : nullptr);
        ck(cudaStreamSynchronize(st), "sync");
        char what[96];
        std::snprintf(what, sizeof what, "shared expert n=%lld %s", (long long) n, with ? "with LoRAs" : "without (default path)");
        report(what, compare(down(d_out, (size_t) (n * E)), ref), 2e-3);
    }
    if (bench) {   // the Q8_0 weights, the LoRAs and the gate row once; x read, out written
        const double bytes = 3.0 * F * E * 34 / 32 + (2.0 * LR * E + 2.0 * F * LR + LR * F + E * LR) * 4 + E * 2.0 + n * 2.0 * E * 4;
        bench_line("shared expert + LoRAs", n, time_us([&] {
            k::shared_expert_multi((int) n, d_x, nsw, (const uint16_t*) d_gi, d_gate, d_up, d_g, d_out, E, F, st, nullptr, &sl);
        }, st), bytes);
    }
    cudaStreamDestroy(st);
}


}  // namespace

int main(int argc, char** argv) {
    if (cudaFree(nullptr) != cudaSuccess) { std::printf("loop_parity: no CUDA device, skipped\n"); return 77; }
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
        if (std::strcmp(argv[i], "--geometry=2560") == 0) { N = 2560; HCD = HC * N; }
    }
    const int64_t n = MAXT;
    Tables tb = make_tables();
    float *dA = dalloc(n * HCD), *dM = dalloc(n * HCD), *dR = dalloc(n * HCD), *dY = dalloc(n * 12288), *dX = dalloc(n * 6144);
    k::LoopScratch s{dalloc(n * HCD), dalloc(n * HCD), dalloc(n * HC), dalloc(n * MR)};

    std::printf("loop_parity: grouped RMSNorm\n");
    std::vector<float> A = randn((size_t) (n * HCD), 1.5f), M = randn((size_t) (n * HCD), 2.0f), R0 = randn((size_t) (n * HCD), 1.0f);
    const float scales[HC] = {0.001f, 0.02f, 2.0f, 20.0f};
    for (int64_t t = 0; t < n; ++t)
        for (int64_t c = 0; c < HC; ++c)
            for (int64_t j = 0; j < N; ++j) {
                const size_t i = (size_t) ((t * HC + c) * N + j);
                A[i] *= scales[c]; M[i] *= scales[(c + 1) % HC]; R0[i] *= scales[c];
            }
    up(dA, A); up(dM, M);
    {
        std::vector<double> rms;
        const std::vector<double> y = ref_grms(A, tb.na_w.data(), n, &rms);
        k::loop_grms(dA, tb.d_na_w, s.na, s.rms, n, HC, N, nullptr);
        report("grms y", compare(down(s.na, (size_t) (n * HCD)), y), 1e-5);
        report("grms rms", compare(down(s.rms, (size_t) (n * HC)), rms), 1e-5);
    }

    std::printf("loop_parity: workspace entry\n");
    auto ref_entry = [&](const std::vector<float>& a, const std::vector<float>& m, int64_t rows, std::vector<float>* delta = nullptr) {
        std::vector<double> rms;
        const std::vector<double> ns = ref_grms(m, tb.ns_w.data(), rows, nullptr), na = ref_grms(a, tb.na_w.data(), rows, &rms);
        std::vector<double> cat((size_t) (rows * 2 * HCD));
        for (int64_t t = 0; t < rows; ++t) {
            std::copy(ns.begin() + t * HCD, ns.begin() + (t + 1) * HCD, cat.begin() + t * 2 * HCD);
            std::copy(na.begin() + t * HCD, na.begin() + (t + 1) * HCD, cat.begin() + t * 2 * HCD + HCD);
        }
        const std::vector<double> d = ref_low_rank(cat, 2 * HCD, tb.ea, tb.eb, HCD, MR, rows);
        if (delta) delta->assign(d.begin(), d.end());
        const std::vector<double> sh = ref_rms_match(ns, a, rows), ds = ref_rms_match(d, a, rows);
        std::vector<double> r((size_t) (rows * HCD));
        for (int64_t t = 0; t < rows; ++t)
            for (int64_t j = 0; j < HCD; ++j) {
                const size_t i = (size_t) (t * HCD + j);
                r[i] = a[i] + tb.gs[(size_t) j] * (sh[i] - a[i]) + tb.gm[(size_t) j] * ds[i];
            }
        return r;
    };
    k::loop_entry_rows(tb.e, dA, dM, dR, n, HC, N, s, nullptr);
    std::vector<float> entry_delta;
    const auto entry_ref = ref_entry(A, M, n, &entry_delta);
    report("entry R", compare(down(dR, (size_t) (n * HCD)), entry_ref), 1e-4);
    k::loop_entry_combine(tb.e, dA, s.ns, s.rms, s.tmp, nullptr, dR, n, HC, N, nullptr);
    report("entry projected combine", compare(down(dR, (size_t) (n * HCD)), entry_ref), 1e-4);
    up(s.na, entry_delta);
    k::loop_entry_combine(tb.e, dA, s.ns, s.rms, nullptr, s.na, dR, n, HC, N, nullptr);
    report("entry precomputed delta", compare(down(dR, (size_t) (n * HCD)), entry_ref), 1e-4);

    std::printf("loop_parity: cross-pass mixer\n");
    auto ref_mixer = [&](const std::vector<float>& r0, const std::vector<float>& m, int64_t rows, std::vector<float>* delta = nullptr) {
        const std::vector<double> u = ref_grms(m, tb.mn_w.data(), rows, nullptr);
        const std::vector<double> d = ref_low_rank(u, HCD, tb.ma, tb.mb, HCD, MR, rows);
        if (delta) delta->assign(d.begin(), d.end());
        const std::vector<double> ds = ref_rms_match(d, r0, rows);
        std::vector<double> r((size_t) (rows * HCD));
        for (int64_t t = 0; t < rows; ++t)
            for (int64_t j = 0; j < HCD; ++j) {
                const size_t i = (size_t) (t * HCD + j);
                r[i] = r0[i] + tb.dk[(size_t) j] * r0[i] + tb.g[(size_t) j] * ds[i];
            }
        return r;
    };
    up(dR, R0);
    k::loop_mixer_rows(tb.m, dM, dR, n, HC, N, s, nullptr);
    std::vector<float> mixer_delta;
    const auto mixer_ref = ref_mixer(R0, M, n, &mixer_delta);
    report("mixer R", compare(down(dR, (size_t) (n * HCD)), mixer_ref), 1e-4);
    up(dR, R0);
    k::loop_mixer_combine(tb.m, dR, s.tmp, nullptr, n, HCD, nullptr);
    report("mixer projected combine", compare(down(dR, (size_t) (n * HCD)), mixer_ref), 1e-4);
    up(dR, R0); up(s.na, mixer_delta);
    k::loop_mixer_combine(tb.m, dR, nullptr, s.na, n, HCD, nullptr);
    report("mixer precomputed delta", compare(down(dR, (size_t) (n * HCD)), mixer_ref), 1e-4);

    std::printf("loop_parity: zero gates and zero delta\n");
    {
        const std::vector<float> zero((size_t) HCD, 0.0f);
        up(tb.d_gs, zero); up(tb.d_gm, zero);
        up(tb.d_g, zero); up(tb.d_dk, zero);
        k::loop_entry_rows(tb.e, dA, dM, dR, n, HC, N, s, nullptr);
        const auto entry = down(dR, (size_t) (n * HCD));
        check(std::memcmp(entry.data(), A.data(), A.size() * sizeof(float)) == 0, "zero entry gates: exact anchor");
        up(dR, R0);
        k::loop_mixer_rows(tb.m, dM, dR, n, HC, N, s, nullptr);
        const auto mixer = down(dR, (size_t) (n * HCD));
        check(std::memcmp(mixer.data(), R0.data(), R0.size() * sizeof(float)) == 0, "zero mixer gates: exact input");
        up(tb.d_gm, tb.gm); up(tb.d_g, tb.g);
        ck(cudaMemset(s.na, 0, (size_t) (n * HCD) * sizeof(float)), "zero delta");
        k::loop_grms(dM, tb.d_ns_w, s.ns, nullptr, n, HC, N, nullptr);
        k::loop_grms(dA, tb.d_na_w, dR, s.rms, n, HC, N, nullptr);
        k::loop_entry_combine(tb.e, dA, s.ns, s.rms, nullptr, s.na, dR, n, HC, N, nullptr);
        const auto zero_entry = down(dR, (size_t) (n * HCD));
        check(std::memcmp(zero_entry.data(), A.data(), A.size() * sizeof(float)) == 0, "zero delta and state gate: exact anchor");
        up(dR, R0);
        k::loop_mixer_combine(tb.m, dR, nullptr, s.na, n, HCD, nullptr);
        const auto zero_mixer = down(dR, (size_t) (n * HCD));
        check(std::memcmp(zero_mixer.data(), R0.data(), R0.size() * sizeof(float)) == 0, "zero delta and kappa gate: exact input");
        up(tb.d_gs, tb.gs); up(tb.d_dk, tb.dk);
    }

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

    std::printf("loop_parity: shared expert LoRA hook\n");
    shared_lora(1);
    shared_lora(4);

    if (bench) {
        std::printf("loop_parity --bench (median of 200 calls)\n");
        for (int64_t bn : {1, 8}) {
            // weights once, the rows each call must read and write
            bench_line("grouped RMSNorm", bn, time_us([&] { k::loop_grms(dA, tb.d_na_w, s.na, s.rms, bn, HC, N, nullptr); }),
                       (HCD + 2.0 * bn * HCD) * 4);
            bench_line("workspace entry", bn, time_us([&] { k::loop_entry_rows(tb.e, dA, dM, dR, bn, HC, N, s, nullptr); }),
                       (MR * 2.0 * HCD + HCD * MR + 4.0 * HCD + 3.0 * bn * HCD) * 4);
            bench_line("cross-pass mixer", bn, time_us([&] { k::loop_mixer_rows(tb.m, dM, dR, bn, HC, N, s, nullptr); }),
                       (2.0 * MR * HCD + 3.0 * HCD + 3.0 * bn * HCD) * 4);
            for (size_t i : {(size_t) 8, (size_t) 4}) {   // shared expert gate/up (a typical shape), q (the largest)
                const LoraShape& sh = kShapes[i];
                const k::LoopLora w{da[i], db[i], (int) sh.in, (int) sh.out, (int) LR};
                bench_line((std::string("LoRA ") + sh.name).c_str(), bn,
                           time_us([&] { k::loop_lora_rows(w, dX, sh.in, dY, sh.out, bn, s.tmp, nullptr); }),
                           (LR * (double) sh.in + sh.out * (double) LR + bn * (sh.in + 2.0 * sh.out)) * 4);
            }
            shared_lora(bn, true);
        }
    }
    std::printf("loop_parity: %s\n", g_fail == 0 ? "ok" : "FAILED");
    return g_fail == 0 ? 0 : 1;
}
