// The native per-head mixed-format decode path, compared to an independent CPU reference.
#include "basalt/artifact/dequant.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "models/hy4flash/dense_heads.hpp"
static void check(cudaError_t s) { if (s != cudaSuccess) { std::puts(cudaGetErrorString(s)); std::exit(20); } }
static void run(int type, int K, int N, int H, int R, int padding) {
    using namespace basalt::models::hy4flash::dense;
    const int hs = K + padding, ts = H * hs + (N == 5 ? 16 : 0);
    const auto* tr = ggml_get_type_traits((ggml_type) type);
    const size_t rb = ggml_row_size((ggml_type) type, K), mat = rb * N;
    std::vector<float> raw((size_t) H * N * K), x((size_t) R * ts), out((size_t) R * H * N), one(H * N), row(K);
    std::mt19937 rng(127 + type + R);
    std::uniform_real_distribution<float> random(-1.0f, 1.0f);
    for (float& v : raw) v = random(rng) * 0.125f;
    for (float& v : x) v = random(rng);
    std::vector<uint8_t> w(mat * H);
    tr->from_float_ref(raw.data(), w.data(), raw.size());
    cudaStream_t stream = nullptr;
    check(cudaStreamCreate(&stream));
    void *dw = nullptr, *dx = nullptr, *dy = nullptr, *dq = nullptr, *d1 = nullptr;
    check(cudaMalloc(&dw, w.size())); check(cudaMalloc(&dx, x.size() * 4));
    check(cudaMalloc(&dy, out.size() * 4)); check(cudaMalloc(&dq, basalt::kernels::native_q8_1_bytes(K)));
    check(cudaMalloc(&d1, one.size() * 4));
    check(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
    check(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    heads_mmvq(type, dw, (const float*) dx, hs, ts, H, N, K, R, (float*) dy, dq, stream);
    check(cudaDeviceSynchronize()); check(cudaMemcpy(out.data(), dy, out.size() * 4, cudaMemcpyDeviceToHost));
    double abs_max = 0, rel_max = 0;
    for (int t = 0; t < R; ++t) for (int h = 0; h < H; ++h) for (int n = 0; n < N; ++n) {
        const auto* p = w.data() + h * mat + n * rb;
        if (type == 7) for (int b = 0; b < K / 32; ++b) basalt::dequantize_q5_1(p + b * 24, row.data() + b * 32);
        else for (int b = 0; b < K / 256; ++b) basalt::dequantize_q6_K(p + b * 210, row.data() + b * 256);
        double ref = 0;
        for (int k = 0; k < K; ++k) ref += double(row[k]) * x[(size_t) t * ts + h * hs + k];
        const double error = std::abs(out[((size_t) t * H + h) * N + n] - ref);
        abs_max = std::max(abs_max, error);
        rel_max = std::max(rel_max, error / std::max(1e-3, std::abs(ref)));
        if (error > 0.025 + 0.015 * std::abs(ref)) { std::printf("FAIL CPU reference type=%d error=%g ref=%g\n", type, error, ref); std::exit(21); }
    }
    double split_max = 0;
    for (int t = 0; t < R; ++t) {
        heads_mmvq(type, dw, (const float*) dx + (size_t) t * ts, hs, ts, H, N, K, 1, (float*) d1, dq, stream);
        check(cudaDeviceSynchronize()); check(cudaMemcpy(one.data(), d1, one.size() * 4, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < one.size(); ++i) split_max = std::max(split_max, double(std::abs(one[i] - out[(size_t) t * one.size() + i])));
    }
    if (split_max != 0) std::exit(22);
    std::printf("PASS type=%d K=%d N=%d H=%d R=%d padding=%d CPU max_abs=%.9g max_rel=%.9g split_max=%.9g\n", type, K, N, H, R, padding, abs_max, rel_max, split_max);
    check(cudaFree(dw)); check(cudaFree(dx)); check(cudaFree(dy)); check(cudaFree(dq)); check(cudaFree(d1));
    check(cudaStreamDestroy(stream));
}
int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || !n) return 77;
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::puts("dense heads native GPU parity");
    run(7, 192, 512, 32, 3, 64);
    run(14, 512, 256, 32, 3, 0);
    run(7, 192, 5, 3, 9, 64);
    run(14, 512, 5, 3, 9, 0);
    return 0;
}
