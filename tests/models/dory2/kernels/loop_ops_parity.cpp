// tests/models/dory2/kernels/loop_ops_parity.cpp - the loop conditioning kernels against a double-precision CPU reference
// at the model's width and a small one: a null gate and a null mix, the in-place loop entry, and bitwise invariance to
// the split of the rows.
#include "models/dory2/kernels/loop_ops.hpp"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/window_gemm.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using basalt::models::dory2::add_rows;
using basalt::models::dory2::cond_affine;
using basalt::models::dory2::gated_add;
using basalt::models::dory2::loop_entry;
using basalt::models::dory2::loop_exit;
using basalt::models::dory2::mul_rows;
using basalt::models::dory2::relu_squared;

namespace {

// Relative bounds (max |diff| / max |ref|).
constexpr double kBoundElem = 1e-6;
constexpr double kBoundExit = 1e-5;

using Vf = std::vector<float>;
using Dv = std::vector<double>;

int g_failures = 0;
std::vector<float*> g_bufs;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what.c_str());
        ++g_failures;
    }
}

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct Err {
    double abs = 0.0;
    double rel = 0.0;
};

Err error_of(const Vf& got, const Dv& ref) {
    Err e;
    double mx = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double d = std::fabs((double) got[i] - ref[i]);
        if (!std::isfinite(d)) d = INFINITY;
        if (d > e.abs) e.abs = d;
        const double r = std::fabs(ref[i]);
        if (r > mx) mx = r;
    }
    e.rel = e.abs / (mx > 0.0 ? mx : 1.0);
    return e;
}

void expect_err(const Vf& got, const Dv& ref, double bound, const std::string& what) {
    const Err e = error_of(got, ref);
    char b[96];
    std::snprintf(b, sizeof b, " abs/rel %.2e/%.2e above %.0e", e.abs, e.rel, bound);
    expect(e.rel <= bound, what + b);
}

bool bits_equal(const Vf& a, const Vf& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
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

Vf fill(Lcg& g, size_t n, float lo, float hi) {
    Vf v(n);
    for (auto& x : v) x = g.range(lo, hi);
    return v;
}

// Every 7th value is exactly zero.
void zero_every(Vf& v) {
    for (size_t i = 0; i < v.size(); i += 7) v[i] = 0.0f;
}

float* upload(const Vf& h) {
    if (h.empty()) return nullptr;
    void* p = nullptr;
    check(cudaMalloc(&p, h.size() * sizeof(float)), "cudaMalloc");
    check(cudaMemcpy(p, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice), "upload");
    g_bufs.push_back((float*) p);
    return (float*) p;
}

Vf download(const float* d, size_t n) {
    Vf h(n);
    check(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost), "download");
    return h;
}

uint16_t* alloc16(size_t n) {
    void* p = nullptr;
    check(cudaMalloc(&p, n * sizeof(uint16_t)), "cudaMalloc");
    check(cudaMemset(p, 0, n * sizeof(uint16_t)), "memset");
    g_bufs.push_back((float*) p);
    return (uint16_t*) p;
}

// Round to nearest even on the host (the values are finite): the bits act must hold.
uint16_t bf16_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

// act holds the bf16 rounding of out, bit for bit.
void expect_act(const Vf& out, const uint16_t* dact, const std::string& what) {
    std::vector<uint16_t> a(out.size());
    check(cudaMemcpy(a.data(), dact, a.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "download act");
    bool ok = true;
    for (size_t i = 0; i < out.size() && ok; ++i) ok = a[i] == bf16_bits(out[i]);
    expect(ok, what + " act bits");
}

unsigned long long seed_for(unsigned op, int rows, int n) {
    return op * 1000003ull + (unsigned long long) rows * 131ull + (unsigned long long) n;
}

std::string label(const char* name, int rows, int n) {
    return std::string(name) + " rows=" + std::to_string(rows) + " n=" + std::to_string(n);
}

void test_cond_affine(int rows, int n) {
    const size_t N = (size_t) n, total = (size_t) rows * N;
    Lcg g(seed_for(1, rows, n));
    Vf x = fill(g, total, -3.0f, 3.0f), scale = fill(g, N, 0.5f, 1.5f), shift = fill(g, N, -1.0f, 1.0f);
    zero_every(x);
    Dv ref(total);
    for (size_t i = 0; i < total; ++i) ref[i] = (double) scale[i % N] * x[i] + shift[i % N];
    float* dx = upload(x);
    float* ds = upload(scale);
    float* dh = upload(shift);
    cond_affine(dx, ds, dh, rows, n, 0);
    const Vf got = download(dx, total);
    const std::string what = label("cond_affine", rows, n);
    expect_err(got, ref, kBoundElem, what);
    float* dy = upload(x);
    for (int r = 0; r < rows; ++r) cond_affine(dy + (size_t) r * N, ds, dh, 1, n, 0);
    expect(bits_equal(download(dy, total), got), what + " split");
    float* dz = upload(x);
    uint16_t* ha = alloc16(total);
    cond_affine(dz, ds, dh, rows, n, 0, ha);
    const Vf got_act = download(dz, total);
    expect(bits_equal(got_act, got), what + " act fp32");
    expect_act(got_act, ha, what);
}

void test_mul_rows(int rows, int n) {
    const size_t N = (size_t) n, total = (size_t) rows * N;
    Lcg g(seed_for(2, rows, n));
    Vf x = fill(g, total, -3.0f, 3.0f), v = fill(g, N, -2.0f, 2.0f);
    zero_every(x);
    Dv ref(total);
    for (size_t i = 0; i < total; ++i) ref[i] = (double) v[i % N] * x[i];
    float* dx = upload(x);
    float* dv = upload(v);
    mul_rows(dx, dv, rows, n, 0);
    const Vf got = download(dx, total);
    const std::string what = label("mul_rows", rows, n);
    expect_err(got, ref, kBoundElem, what);
    float* dy = upload(x);
    for (int r = 0; r < rows; ++r) mul_rows(dy + (size_t) r * N, dv, 1, n, 0);
    expect(bits_equal(download(dy, total), got), what + " split");
    float* dz = upload(x);
    uint16_t* ha = alloc16(total);
    mul_rows(dz, dv, rows, n, 0, ha);
    const Vf got_act = download(dz, total);
    expect(bits_equal(got_act, got), what + " act fp32");
    expect_act(got_act, ha, what);
}

void test_relu_squared(int rows, int n) {
    const size_t total = (size_t) rows * (size_t) n;
    Lcg g(seed_for(3, rows, n));
    Vf x = fill(g, total, -3.0f, 3.0f);
    zero_every(x);
    Dv ref(total);
    for (size_t i = 0; i < total; ++i) {
        const double r = std::fmax(x[i], 0.0);
        ref[i] = r * r;
    }
    float* dx = upload(x);
    relu_squared(dx, rows, n, 0);
    const Vf got = download(dx, total);
    const std::string what = label("relu_squared", rows, n);
    expect_err(got, ref, kBoundElem, what);
    float* dy = upload(x);
    for (int r = 0; r < rows; ++r) relu_squared(dy + (size_t) r * (size_t) n, 1, n, 0);
    expect(bits_equal(download(dy, total), got), what + " split");
    float* dz = upload(x);
    uint16_t* ha = alloc16(total);
    relu_squared(dz, rows, n, 0, ha);
    const Vf got_act = download(dz, total);
    expect(bits_equal(got_act, got), what + " act fp32");
    expect_act(got_act, ha, what);
}

void test_gated_add(int rows, int n) {
    const size_t N = (size_t) n, total = (size_t) rows * N;
    Lcg g(seed_for(4, rows, n));
    Vf x = fill(g, total, -3.0f, 3.0f), y = fill(g, total, -3.0f, 3.0f), gate = fill(g, N, -1.5f, 1.5f);
    zero_every(y);
    const std::string what = label("gated_add", rows, n);

    Dv ref(total);
    for (size_t i = 0; i < total; ++i) ref[i] = (double) x[i] + (double) gate[i % N] * y[i];
    float* dx = upload(x);
    float* dg = upload(gate);
    gated_add(dx, upload(y), dg, rows, n, 0);
    const Vf got = download(dx, total);
    expect_err(got, ref, kBoundElem, what);
    float* dz = upload(x);
    float* dy = upload(y);
    for (int r = 0; r < rows; ++r) gated_add(dz + (size_t) r * N, dy + (size_t) r * N, dg, 1, n, 0);
    expect(bits_equal(download(dz, total), got), what + " split");

    // a null gate is 1
    Dv ref1(total);
    for (size_t i = 0; i < total; ++i) ref1[i] = (double) x[i] + y[i];
    float* dn = upload(x);
    gated_add(dn, upload(y), nullptr, rows, n, 0);
    expect_err(download(dn, total), ref1, kBoundElem, what + " null gate");
}

void test_add_rows(int rows, int n) {
    const size_t total = (size_t) rows * (size_t) n;
    Lcg g(seed_for(5, rows, n));
    Vf a = fill(g, total, -3.0f, 3.0f), b = fill(g, total, -3.0f, 3.0f);
    zero_every(a);
    Dv ref(total);
    for (size_t i = 0; i < total; ++i) ref[i] = (double) a[i] + b[i];
    float* da = upload(a);
    float* db = upload(b);
    float* dout = upload(Vf(total, 0.0f));
    add_rows(da, db, dout, rows, n, 0);
    const Vf got = download(dout, total);
    const std::string what = label("add_rows", rows, n);
    expect_err(got, ref, kBoundElem, what);
    float* dsplit = upload(Vf(total, 0.0f));
    for (int r = 0; r < rows; ++r) {
        const size_t off = (size_t) r * (size_t) n;
        add_rows(da + off, db + off, dsplit + off, 1, n, 0);
    }
    expect(bits_equal(download(dsplit, total), got), what + " split");
    float* dact_out = upload(Vf(total, 0.0f));
    uint16_t* ha = alloc16(total);
    add_rows(da, db, dact_out, rows, n, 0, ha);
    const Vf got_act = download(dact_out, total);
    expect(bits_equal(got_act, got), what + " act fp32");
    expect_act(got_act, ha, what);
}

void test_loop_entry(int rows, int n) {
    const size_t N = (size_t) n, total = (size_t) rows * N;
    Lcg g(seed_for(6, rows, n));
    Vf normed = fill(g, total, -3.0f, 3.0f), input = fill(g, total, -3.0f, 3.0f);
    Vf scale = fill(g, N, 0.5f, 1.5f), shift = fill(g, N, -1.0f, 1.0f), mix = fill(g, N, -1.0f, 1.0f);
    zero_every(normed);
    const std::string what = label("loop_entry", rows, n);

    Dv ref(total), ref_null(total);
    for (size_t i = 0; i < total; ++i) {
        const double base = (double) scale[i % N] * normed[i] + shift[i % N];
        ref[i] = base + (double) mix[i % N] * input[i];
        ref_null[i] = base;
    }

    float* dout = upload(Vf(total, 0.0f));
    float* dsc = upload(scale);
    float* dsh = upload(shift);
    float* dmix = upload(mix);
    loop_entry(upload(normed), upload(input), dsc, dsh, dmix, dout, rows, n, 0);
    const Vf got = download(dout, total);
    expect_err(got, ref, kBoundElem, what);

    float* dsplit = upload(Vf(total, 0.0f));
    float* dn = upload(normed);
    float* di = upload(input);
    for (int r = 0; r < rows; ++r) {
        const size_t off = (size_t) r * N;
        loop_entry(dn + off, di + off, dsc, dsh, dmix, dsplit + off, 1, n, 0);
    }
    expect(bits_equal(download(dsplit, total), got), what + " split");

    // a null mix leaves the input term out
    float* dnull = upload(Vf(total, 0.0f));
    loop_entry(upload(normed), upload(input), dsc, dsh, nullptr, dnull, rows, n, 0);
    expect_err(download(dnull, total), ref_null, kBoundElem, what + " null mix");

    // in place: out is normed
    float* dinp = upload(normed);
    loop_entry(dinp, upload(input), dsc, dsh, dmix, dinp, rows, n, 0);
    expect_err(download(dinp, total), ref, kBoundElem, what + " in place");
}

void test_loop_exit(int rows, int n) {
    const size_t N = (size_t) n, total = (size_t) rows * N;
    Lcg g(seed_for(7, rows, n));
    Vf state = fill(g, total, -3.0f, 3.0f), x = fill(g, total, -3.0f, 3.0f), logits = fill(g, total, -30.0f, 30.0f);
    Vf alpha = fill(g, N, 0.1f, 2.0f), keep = fill(g, N, 0.0f, 1.0f);
    zero_every(logits);
    zero_every(x);
    const std::string what = label("loop_exit", rows, n);

    Dv ref(total);
    for (size_t i = 0; i < total; ++i) {
        const double s = state[i];
        const double sig = 1.0 / (1.0 + std::exp(-(double) logits[i]));
        const double d = sig * alpha[i % N] * ((double) x[i] - s);
        ref[i] = s + (double) keep[i % N] * d;
    }
    float* ds = upload(state);
    loop_exit(ds, upload(x), upload(logits), upload(alpha), upload(keep), rows, n, 0);
    const Vf got = download(ds, total);
    expect_err(got, ref, kBoundExit, what);

    float* dsplit = upload(state);
    float* dx = upload(x);
    float* dl = upload(logits);
    float* da = upload(alpha);
    float* de = upload(keep);
    for (int r = 0; r < rows; ++r) {
        const size_t off = (size_t) r * N;
        loop_exit(dsplit + off, dx + off, dl + off, da, de, 1, n, 0);
    }
    expect(bits_equal(download(dsplit, total), got), what + " split");
}

// norm_pack: xn is the RMS norm bitwise as rms_norm_rows gives it, and act its bf16 rounding.
void test_norm_pack(int rows, int n) {
    const size_t N = (size_t) n, total = (size_t) rows * N;
    Lcg g(seed_for(7, rows, n));
    Vf x = fill(g, total, -3.0f, 3.0f), w = fill(g, N, 0.5f, 1.5f);
    float* dx = upload(x);
    float* dw = upload(w);
    float* dref = upload(Vf(total, 0.0f));
    basalt::kernels::rms_norm_rows(dx, dw, dref, rows, n, 1e-6f, 0);
    const Vf ref = download(dref, total);
    float* dxn = upload(Vf(total, 0.0f));
    uint16_t* ha = alloc16(total);
    basalt::kernels::wgemm::norm_pack(dx, dw, 1e-6f, n, rows, ha, dxn, 0);
    const std::string what = label("norm_pack", rows, n);
    expect(bits_equal(download(dxn, total), ref), what + " xn fp32");
    expect_act(ref, ha, what);
}

int run_all() {
    for (int rows : {1, 2, 7, 8, 9, 64, 65, 128}) {
        for (int n : {3072, 256}) {
            if (n == 3072) test_norm_pack(rows, n);
            test_cond_affine(rows, n);
            test_mul_rows(rows, n);
            test_relu_squared(rows, n);
            test_gated_add(rows, n);
            test_add_rows(rows, n);
            test_loop_entry(rows, n);
            test_loop_exit(rows, n);
        }
    }
    check(cudaDeviceSynchronize(), "kernels");
    check(cudaGetLastError(), "launch");
    return g_failures;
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

    const int failures = run_all();
    for (float* p : g_bufs) cudaFree(p);
    if (failures != 0) {
        std::printf("LOOP OPS PARITY: %d FAILURES\n", failures);
        return 1;
    }
    std::printf("LOOP OPS PARITY: ok\n");
    return 0;
}
