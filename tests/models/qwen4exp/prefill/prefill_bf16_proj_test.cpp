// tests/models/qwen4exp/prefill/prefill_bf16_proj_test.cpp - Gemm::bf16_bf16 (the prompt path's product against a
// projection a pack keeps as a BF16 matrix, such as ISTA's GSQ-RCO QSA K/V) at the model's real widths (GPU,
// synthetic, no model):
//
//   1. every output bitwise equal to Gemm::bf16_w's FP32 product rounded once to BF16, at the K/V widths of both
//      Qwen4 shapes and at chunk widths from one token to a long prompt;
//   2. the same rows when the bound FP32 buffer holds one token at a time and when it holds the whole chunk;
//   3. a token's rows do not depend on the chunk width or on the token's place in it (bitwise);
//   4. the output rows against a double-precision CPU product, with max abs and rel error;
//   5. the row stride is honoured;
//   6. unless --no-bench: us per call, TFLOP/s and GB/s against the bytes and FLOPs the product moves.
//
//     build/prefill_bf16_proj_test [--no-bench]
#include "basalt/models/qwen4exp/prefill/gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace P = basalt::prefill;

namespace {

uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
double f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
int g_fail = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what.c_str());
        ++g_fail;
    }
}
std::vector<uint16_t> get16(const uint16_t* d, size_t n) {
    std::vector<uint16_t> h(n);
    if (cudaMemcpy(h.data(), d, n * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::printf("FAIL: cudaMemcpy: %s\n", cudaGetErrorString(cudaGetLastError()));
        ++g_fail;
    }
    return h;
}
std::vector<float> get32(const float* d, size_t n) {
    std::vector<float> h(n);
    if (cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::printf("FAIL: cudaMemcpy: %s\n", cudaGetErrorString(cudaGetLastError()));
        ++g_fail;
    }
    return h;
}
// rows [t0, t0 + n) of a and b bitwise equal, b's rows starting at b_t0
size_t diff_rows(const std::vector<uint16_t>& a, int64_t a_t0, const std::vector<uint16_t>& b, int64_t b_t0, int64_t n,
                 int64_t width, int64_t a_ld, int64_t b_ld) {
    size_t bad = 0;
    for (int64_t t = 0; t < n; ++t)
        for (int64_t c = 0; c < width; ++c)
            bad += a[(size_t) ((a_t0 + t) * a_ld + c)] != b[(size_t) ((b_t0 + t) * b_ld + c)];
    return bad;
}

struct Shape {
    int64_t N, K;
    const char* name;
};

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const bool bench = !(argc > 1 && std::string(argv[1]) == "--no-bench");
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    cudaStream_t st;
    cudaStreamCreate(&st);
    P::Gemm gm;
    std::string err;
    if (!gm.init(st, 0, err)) {
        std::printf("FAIL: %s\n", err.c_str());
        return 1;
    }
    const Shape shapes[] = {{512, 2048, "Qwen4-35B-A3B K/V"}, {512, 2560, "Flash-Next K/V"}};
    const int64_t widths[] = {1, 7, 64, 127, 128, 129, 1024, 4096, 16384};

    for (const Shape& s : shapes) {
        const int64_t N = s.N, K = s.K;
        std::mt19937 rng(11);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<uint16_t> xh((size_t) 16384 * K), wh((size_t) N * K);
        for (auto& v : xh) v = bf16(nd(rng));
        for (auto& v : wh) v = bf16(0.02f * nd(rng) * std::exp2((float) (int) (rng() % 6) - 3.0f));
        uint16_t *dx, *dw, *dy, *dy_slice;
        float* dyf;
        float* nat;
        cudaMalloc((void**) &dx, xh.size() * 2);
        cudaMalloc((void**) &dw, wh.size() * 2);
        cudaMalloc((void**) &dy, (size_t) 16384 * N * 2);
        cudaMalloc((void**) &dy_slice, (size_t) 16384 * N * 2);
        cudaMalloc((void**) &dyf, (size_t) 16384 * N * 4);
        cudaMalloc((void**) &nat, (size_t) 4096 * N * 4);
        cudaMemcpy(dx, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, wh.data(), wh.size() * 2, cudaMemcpyHostToDevice);
        std::printf("\n%s: N=%lld K=%lld\n", s.name, (long long) N, (long long) K);

        for (int64_t T : widths) {
            // the whole chunk through a buffer that holds 16 rows at a time
            gm.bind_native(nat, 16 * N);
            gm.bf16_bf16(dx, dw, dy, T, N, K);
            // one token through the buffer at a time
            gm.bind_native(nat, N);
            gm.bf16_bf16(dx, dw, dy_slice, T, N, K);
            // the FP32 product this replaces, rounded to BF16 by the caller
            gm.bf16_w(dx, dw, dyf, T, N, K);
            cudaStreamSynchronize(st);
            const std::vector<uint16_t> y = get16(dy, (size_t) T * N);
            const std::vector<uint16_t> ys = get16(dy_slice, (size_t) T * N);
            std::vector<float> yf = get32(dyf, (size_t) T * N);
            std::vector<uint16_t> yr(yf.size());
            for (size_t i = 0; i < yf.size(); ++i) yr[i] = bf16(yf[i]);
            size_t bad = 0, bad_slice = 0;
            for (size_t i = 0; i < y.size(); ++i) {
                bad += y[i] != yr[i];
                bad_slice += y[i] != ys[i];
            }
            std::printf("T=%-6lld vs bf16_w rounded: %zu differ; one-token buffer: %zu differ\n", (long long) T, bad,
                        bad_slice);
            expect(bad == 0, std::string(s.name) + ": bf16_bf16 equals bf16_w rounded at T=" + std::to_string(T));
            expect(bad_slice == 0, std::string(s.name) + ": the token batch does not change the bits at T=" + std::to_string(T));
            if (g_fail) break;
        }
        if (g_fail) break;

        // ---- the chunk's rows at any width and place
        const int64_t T = 1000;
        gm.bind_native(nat, 16 * N);
        gm.bf16_bf16(dx, dw, dy, T, N, K);
        struct Part {
            int64_t t0, n;
        } parts[] = {{0, 33}, {33, 300}, {333, 129}, {462, 538}};
        for (const Part& p : parts) gm.bf16_bf16(dx + p.t0 * K, dw, dy_slice + p.t0 * N, p.n, N, K);
        cudaStreamSynchronize(st);
        size_t bad = diff_rows(get16(dy, (size_t) T * N), 0, get16(dy_slice, (size_t) T * N), 0, T, N, N, N);
        // tokens 77.. as the first rows of a chunk
        gm.bf16_bf16(dx + 77 * K, dw, dy_slice, 200, N, K);
        cudaStreamSynchronize(st);
        bad += diff_rows(get16(dy, (size_t) T * N), 77, get16(dy_slice, (size_t) T * N), 0, 200, N, N, N);
        std::printf("width and position: %zu of %lld values differ\n", bad, (long long) (T + 200) * N);
        expect(bad == 0, std::string(s.name) + ": a token's rows do not depend on the chunk width or place");

        // ---- the row stride
        const int64_t ldy = N + 37;
        cudaMemset(dy_slice, 0xff, (size_t) T * ldy * 2);
        gm.bf16_bf16(dx, dw, dy_slice, T, N, K, ldy);
        cudaStreamSynchronize(st);
        std::vector<uint16_t> strided = get16(dy_slice, (size_t) T * ldy);
        const std::vector<uint16_t> dense = get16(dy, (size_t) T * N);
        size_t pad_bad = 0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = N; c < ldy; ++c) pad_bad += strided[(size_t) (t * ldy + c)] != 0xffff;
        const size_t row_bad = diff_rows(dense, 0, strided, 0, T, N, N, ldy);
        std::printf("row stride %lld: %zu rows differ, %zu padding values written\n", (long long) ldy, row_bad, pad_bad);
        expect(row_bad == 0 && pad_bad == 0, std::string(s.name) + ": ldy pads the rows and leaves the padding alone");

        // ---- a double-precision CPU product, sampled
        {
            const int64_t Tref = 64;
            gm.bind_native(nat, 16 * N);
            gm.bf16_bf16(dx, dw, dy, Tref, N, K);
            cudaStreamSynchronize(st);
            const std::vector<uint16_t> y = get16(dy, (size_t) Tref * N);
            double ea = 0, ref = 0;
            for (int64_t ti = 0; ti < 8; ++ti) {
                const int64_t t = ti * 9;
                for (int64_t n = 0; n < 8; ++n) {
                    const int64_t row = (n * 67 + ti * 23) % N;
                    double sum = 0;
                    for (int64_t k = 0; k < K; ++k) sum += f32(xh[(size_t) t * K + k]) * f32(wh[(size_t) row * K + k]);
                    const double e = std::fabs(f32(y[(size_t) t * N + row]) - sum);
                    ea = std::max(ea, std::isfinite(e) ? e : HUGE_VAL);   // a NaN must not pass
                    ref = std::max(ref, std::fabs(sum));
                }
            }
            std::printf("vs CPU double (64 sampled rows): max abs %.3e rel %.3e\n", ea, ref > 0 ? ea / ref : ea);
            expect(ref == 0 || ea / ref < 1e-2, std::string(s.name) + ": near the CPU double product");
        }

        // ---- microbench
        if (bench) {
            const int64_t T = 4096;
            gm.bind_native(nat, 4096 * N);
            for (int i = 0; i < 3; ++i) gm.bf16_bf16(dx, dw, dy, T, N, K);
            cudaStreamSynchronize(st);
            const auto t0 = std::chrono::steady_clock::now();
            const int iters = 20;
            for (int i = 0; i < iters; ++i) gm.bf16_bf16(dx, dw, dy, T, N, K);
            cudaStreamSynchronize(st);
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
            const double flops = 2.0 * (double) T * N * K;
            const double bytes = 2.0 * ((double) T * K + (double) N * K + (double) T * N);
            std::printf("T=%lld: %.1f us, %.1f TFLOP/s, %.1f GB/s\n", (long long) T, us, flops / us / 1e6,
                        bytes / us / 1e3);
        }
        expect(cudaGetLastError() == cudaSuccess, std::string(s.name) + ": no CUDA error");
        cudaFree(dx);
        cudaFree(dw);
        cudaFree(dy);
        cudaFree(dy_slice);
        cudaFree(dyf);
        cudaFree(nat);
        if (g_fail) break;
    }
    std::printf(g_fail ? "\nprefill_bf16_proj_test: %d FAILED\n" : "\nprefill_bf16_proj_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
