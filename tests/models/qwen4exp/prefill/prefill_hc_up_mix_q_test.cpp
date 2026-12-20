// tests/models/qwen4exp/prefill/prefill_hc_up_mix_q_test.cpp - gr_up_mix_f8 and gr_up_mix_q (the hc up product on 8-bit
// rows and the mix, in one kernel) at the 2048-wide shape against a double-precision CPU product and mix (GPU,
// synthetic, no model):
//
//   1. the FP32, BF16 and FP16 outputs against the CPU reference computed from the kernel's own silu image (max abs
//      and relative error), the BF16 and FP16 images bitwise the roundings of the FP32 rows;
//   2. a token's outputs do not depend on the chunk width or on the token's place in it (bitwise);
//   3. unless --no-bench: us per call and GB/s of the rows moved.
//
//     build/prefill_hc_up_mix_q_test [--no-bench]
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace P = basalt::prefill;

namespace {

constexpr int N = 2048, HC = 4, D = N * HC, LR = 256;
int g_fail = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) { std::printf("FAIL: %s\n", what.c_str()); ++g_fail; }
}
uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
float bf16_to_f(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t f16_bits(float x) { return __half_as_ushort(__float2half_rn(x)); }
double e4m3(uint8_t c) {
    const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    const double v = e == 0 ? std::ldexp((double) m / 8.0, -6) : std::ldexp(1.0 + (double) m / 8.0, e - 7);
    return s ? -v : v;
}

uint64_t fnv(const void* p, size_t n, uint64_t h) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

struct Inputs {
    std::vector<float> lo, rs, w, ws_f;
    std::vector<uint16_t> R, ws_h;
    std::vector<uint8_t> wq;
};

Inputs make_inputs(int64_t T, bool f8) {
    std::mt19937 rng(f8 ? 5 : 9);
    std::normal_distribution<float> nd(0.f, 1.f);
    Inputs in;
    in.lo.resize((size_t) T * LR);
    in.rs.resize((size_t) T * HC);
    in.w.resize((size_t) D);
    in.R.resize((size_t) T * D);
    in.wq.resize((size_t) D * LR);
    for (auto& x : in.lo) x = 3.0f * nd(rng);
    for (auto& x : in.rs) x = 0.5f + 0.01f * (float) (rng() % 100);
    for (auto& x : in.w) x = nd(rng);
    for (auto& x : in.R) x = bf16(nd(rng));
    for (auto& x : in.wq) {
        do x = (uint8_t) (rng() & 0xff); while (f8 && (x & 0x7f) == 0x7f);   // no NaN code
    }
    if (f8) {
        in.ws_h.resize((size_t) D);
        for (auto& x : in.ws_h) x = bf16(0.01f + 0.001f * (float) (rng() % 50));
    } else {
        in.ws_f.resize((size_t) D);
        for (auto& x : in.ws_f) x = 0.001f + 0.0001f * (float) (rng() % 50);
    }
    return in;
}

struct Dev {
    float *lo, *rs, *w, *ws_f, *ls, *mixed;
    uint16_t *R, *ws_h, *m16, *mh;
    uint8_t *wq, *lq;
    int64_t T;
    void alloc(const Inputs& in, int64_t T_, bool f8) {
        T = T_;
        cudaMalloc((void**) &lo, in.lo.size() * 4);
        cudaMalloc((void**) &rs, in.rs.size() * 4);
        cudaMalloc((void**) &w, in.w.size() * 4);
        cudaMalloc((void**) &R, in.R.size() * 2);
        cudaMalloc((void**) &wq, in.wq.size());
        cudaMalloc((void**) &lq, (size_t) T * LR);
        cudaMalloc((void**) &ls, (size_t) T * 4);
        cudaMalloc((void**) &mixed, (size_t) T * N * 4);
        cudaMalloc((void**) &m16, (size_t) T * N * 2);
        cudaMalloc((void**) &mh, (size_t) T * N * 2);
        ws_f = nullptr;
        ws_h = nullptr;
        if (f8) cudaMalloc((void**) &ws_h, in.ws_h.size() * 2);
        else cudaMalloc((void**) &ws_f, in.ws_f.size() * 4);
        cudaMemcpy(lo, in.lo.data(), in.lo.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(rs, in.rs.data(), in.rs.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(w, in.w.data(), in.w.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(R, in.R.data(), in.R.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(wq, in.wq.data(), in.wq.size(), cudaMemcpyHostToDevice);
        if (f8) cudaMemcpy(ws_h, in.ws_h.data(), in.ws_h.size() * 2, cudaMemcpyHostToDevice);
        else cudaMemcpy(ws_f, in.ws_f.data(), in.ws_f.size() * 4, cudaMemcpyHostToDevice);
    }
    void run(bool f8, int64_t t_rows, int64_t row0, bool write_float = true) {
        // the rows [row0, row0 + t_rows) as a chunk of their own
        float* lo_ = lo + row0 * LR;
        uint8_t* lq_ = lq + row0 * LR;
        float* ls_ = ls + row0;
        const uint16_t* R_ = R + row0 * D;
        const float* rs_ = rs + row0 * HC;
        float* mixed_ = write_float ? mixed + row0 * N : nullptr;
        uint16_t* m16_ = m16 + row0 * N;
        uint16_t* mh_ = mh + row0 * N;
        if (f8) P::gr_up_mix_f8(lo_, lq_, ls_, wq, ws_h, R_, rs_, w, mixed_, m16_, mh_, t_rows, nullptr);
        else P::gr_up_mix_q(lo_, (int8_t*) lq_, ls_, (const int8_t*) wq, ws_f, R_, rs_, w, mixed_, m16_, mh_, t_rows, nullptr);
    }
    void free_all() {
        for (void* p : {(void*) lo, (void*) rs, (void*) w, (void*) ws_f, (void*) ls, (void*) mixed, (void*) R, (void*) ws_h,
                        (void*) m16, (void*) mh, (void*) wq, (void*) lq})
            cudaFree(p);
    }
};

void check_case(bool f8, int64_t T, bool bench) {
    const char* name = f8 ? "gr_up_mix_f8" : "gr_up_mix_q";
    const Inputs in = make_inputs(T, f8);
    Dev d;
    d.alloc(in, T, f8);
    d.run(f8, T, 0);
    cudaDeviceSynchronize();
    expect(cudaGetLastError() == cudaSuccess, std::string(name) + " ran");
    std::vector<float> mixed((size_t) T * N), ls((size_t) T);
    std::vector<uint16_t> m16((size_t) T * N), mh((size_t) T * N);
    std::vector<uint8_t> lq((size_t) T * LR);
    cudaMemcpy(mixed.data(), d.mixed, mixed.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(m16.data(), d.m16, m16.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(mh.data(), d.mh, mh.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(ls.data(), d.ls, ls.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(lq.data(), d.lq, lq.size(), cudaMemcpyDeviceToHost);
    // the images are the roundings of the FP32 rows
    size_t bad16 = 0, badh = 0;
    for (size_t i = 0; i < mixed.size(); ++i) {
        bad16 += m16[i] != bf16(mixed[i]);
        badh += mh[i] != f16_bits(mixed[i]);
    }
    expect(bad16 == 0, std::string(name) + ": BF16 image is the rounding of the FP32 rows");
    expect(badh == 0, std::string(name) + ": FP16 image is the rounding of the FP32 rows");
    uint64_t hash = 1469598103934665603ull;
    hash = fnv(mixed.data(), mixed.size() * 4, hash);
    hash = fnv(m16.data(), m16.size() * 2, hash);
    hash = fnv(mh.data(), mh.size() * 2, hash);
    std::printf("%s T=%lld: output hash %016llx\n", name, (long long) T, (unsigned long long) hash);
    // the CPU reference from the kernel's own 8-bit silu image: sample tokens
    double max_abs = 0, max_rel = 0, ref_max = 0;
    for (int64_t t = 0; t < T; t += std::max<int64_t>(1, T / 24)) {
        for (int d_ = 0; d_ < N; d_ += 7) {
            double s = 0;
            for (int c = 0; c < HC; ++c) {
                const size_t row = (size_t) c * N + d_;
                double dot = 0;
                for (int k = 0; k < LR; ++k) {
                    const double a = f8 ? e4m3(lq[(size_t) t * LR + k]) : (double) (int8_t) lq[(size_t) t * LR + k];
                    const double b = f8 ? e4m3(in.wq[row * LR + k]) : (double) (int8_t) in.wq[row * LR + k];
                    dot += a * b;
                }
                const double sw = f8 ? (double) bf16_to_f(in.ws_h[row]) : (double) in.ws_f[row];
                const double gate = dot * ls[t] * sw;
                const double x = (double) bf16_to_f(in.R[(size_t) t * D + row]) * in.rs[(size_t) t * HC + c] * in.w[row];
                s += x / (1.0 + std::exp(-gate));
            }
            s /= HC;
            const double got = mixed[(size_t) t * N + d_];
            const double err = std::fabs(got - s);
            max_abs = std::max(max_abs, err);
            ref_max = std::max(ref_max, std::fabs(s));
            max_rel = std::max(max_rel, err / std::max(std::fabs(s), 1e-3 * 1.0));
        }
    }
    std::printf("%s T=%lld: vs CPU double: max abs %.3g, max rel (floor 1e-3) %.3g, |ref| max %.3g\n", name, (long long) T,
                max_abs, max_rel, ref_max);
    expect(max_abs < 1e-4 * std::max(1.0, ref_max), std::string(name) + ": mix within 1e-4 of the double reference");
    // chunk width and place do not change a token's bits: rows [T/3, T/3 + 77) run as a chunk of their own
    const int64_t r0 = T / 3, nr = 77;
    Dev e;
    e.alloc(in, T, f8);
    e.run(f8, nr, r0);
    cudaDeviceSynchronize();
    std::vector<float> mixed2((size_t) nr * N);
    cudaMemcpy(mixed2.data(), e.mixed + r0 * N, mixed2.size() * 4, cudaMemcpyDeviceToHost);
    size_t diff = 0;
    for (size_t i = 0; i < mixed2.size(); ++i) diff += std::memcmp(&mixed2[i], &mixed[(size_t) r0 * N + i], 4) != 0;
    expect(diff == 0, std::string(name) + ": a token's outputs do not depend on the chunk width or place");
    // When the FP32 output is omitted, both rounded images must still match.
    std::vector<uint16_t> image((size_t) nr * N);
    cudaMemset(e.m16 + r0 * N, 0xff, image.size() * 2);
    cudaMemset(e.mh + r0 * N, 0xff, image.size() * 2);
    e.run(f8, nr, r0, false);
    cudaMemcpy(image.data(), e.m16 + r0 * N, image.size() * 2, cudaMemcpyDeviceToHost);
    expect(std::equal(image.begin(), image.end(), m16.begin() + r0 * N), std::string(name) + ": BF16 without FP32 output");
    cudaMemcpy(image.data(), e.mh + r0 * N, image.size() * 2, cudaMemcpyDeviceToHost);
    expect(std::equal(image.begin(), image.end(), mh.begin() + r0 * N), std::string(name) + ": FP16 without FP32 output");
    e.free_all();
    if (bench) {
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        cudaEventRecord(e0);
        for (int i = 0; i < 20; ++i) d.run(f8, T, 0);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        const double us = ms * 1000.0 / 20, bytes = (double) T * (D * 2 + N * 8);
        std::printf("%s T=%lld: %.1f us/call, %.0f GB/s of the rows read and written\n", name, (long long) T, us,
                    bytes / (us * 1e-6) / 1e9);
    }
    d.free_all();
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const bool bench = !(argc > 1 && std::string(argv[1]) == "--no-bench");
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) { std::printf("no CUDA device: skipped\n"); return 77; }
    basalt::models::qwen4exp::active_shape_index_ref() = basalt::models::qwen4exp::kA3bShape;
    for (const int64_t T : {int64_t{1000}, int64_t{8192}}) {
        check_case(true, T, bench && T == 8192);
        check_case(false, T, bench && T == 8192);
    }
    if (g_fail) { std::printf("%d failure(s)\n", g_fail); return 1; }
    std::printf("ok\n");
    return 0;
}
