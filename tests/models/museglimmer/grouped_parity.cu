// Random grouped matrices with the decoder's dimensions. Decode the packed bytes
// independently on the host and sample dot products at the start, middle and end.
#include "basalt/models/museglimmer/kernels.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace mg = basalt::models::museglimmer;
namespace {
using BF = __nv_bfloat16;

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

template <class T> struct Buffer {
    T* p;
    explicit Buffer(size_t n) { check(cudaMalloc(&p, n * sizeof(T))); }
    explicit Buffer(const std::vector<T>& v) : Buffer(v.size()) {
        check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~Buffer() { cudaFree(p); }
    std::vector<T> read(size_t n) {
        std::vector<T> v(n);
        check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

template <class F> void measure(const char* op, int bits, int n, int k, int rows, size_t bytes, F fn) {
    cudaEvent_t a, b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    for (int i = 0; i < 5; ++i) fn();
    check(cudaEventRecord(a));
    for (int i = 0; i < 100; ++i) fn();
    check(cudaEventRecord(b));
    check(cudaEventSynchronize(b));
    float ms;
    check(cudaEventElapsedTime(&ms, a, b));
    const double us = ms * 10.;
    std::printf("%s bits=%d N=%d K=%d rows=%d %.3f us %.2f GB/s\n", op, bits, n, k, rows, us, bytes / us / 1000.);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
}

struct Error {
    double abs = 0, rel = 0;
    void add(double x, double ref) {
        double d = std::abs(x - ref);
        abs = std::max(abs, d);
        if (ref != 0.) rel = std::max(rel, d / std::abs(ref));
        if (!std::isfinite(x) || d > 0.0001 + 0.00005 * std::abs(ref)) throw std::runtime_error("CPU mismatch");
    }
};

void product(int bits, int n, int k, bool bench) {
    std::mt19937 rng(504);
    const int tile = bits * 32 + 16;
    std::vector<uint8_t> w(n / 8 * (k / 32) * tile);
    for (size_t off = 0; off < w.size(); off += tile) {
        for (int i = 0; i < tile - 16; ++i) w[off + i] = (uint8_t)rng();
        for (int r = 0; r < 8; ++r) {
            __half s = __float2half((rng() % 256) * (bits == 6 ? 0.000008f : 0.000002f));
            std::memcpy(w.data() + off + tile - 16 + 2 * r, &s, 2);
        }
    }
    std::vector<BF> x(65 * k);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (BF& v : x) v = __float2bfloat16(dist(rng));
    Buffer<uint8_t> weight(w);
    Buffer<BF> input(x), scratch(64 * k), plain(n * k);
    Buffer<float> out(65 * n);
    auto unpack = [&]() { mg::grouped_unpack(weight.p, bits, n, k, (uint16_t*)plain.p, nullptr); };
    auto gemm = [&](int m) { mg::grouped_gemm(weight.p, bits, n, k, input.p, m, out.p, scratch.p, nullptr); };
    unpack();
    gemm(65);
    auto y = out.read(65 * n);
    Error err;
    for (int row : {0, 1, 7, 8, n / 2, n - 1}) {
        std::vector<BF> decoded(k);
        check(cudaMemcpy(decoded.data(), plain.p + row * k, k * sizeof(BF), cudaMemcpyDeviceToHost));
        std::vector<double> ref(65);
        for (int i = 0; i < k; ++i) {
            const uint8_t* b = w.data() + ((row / 8) * (k / 32) + i / 32) * tile;
            int lane = row % 8 * 4 + i % 8 / 2, j = i % 32 / 8 * 2 + i % 2;
            int code = bits == 8 ? b[lane * 8 + j] :
                ((b[4 * lane + j % 4] >> (j / 4 * 4)) & 15) + 16 * ((b[128 + 2 * lane + j % 2] >> (j / 2 * 2)) & 3);
            __half scale;
            std::memcpy(&scale, b + tile - 16 + row % 8 * 2, 2);
            float v = __bfloat162float(__float2bfloat16((code - (1 << (bits - 1))) * __half2float(scale)));
            if (v != __bfloat162float(decoded[i])) throw std::runtime_error("unpack mismatch");
            for (int m = 0; m < 65; ++m) ref[m] += double(v) * __bfloat162float(x[m * k + i]);
        }
        for (int m = 0; m < 65; ++m) err.add(y[m * n + row], ref[m]);
    }
    for (int rows : {1, 7, 16, 17, 32, 33, 48, 49, 64, 65}) {
        for (int r = 0; r < rows; ++r) {
            check(cudaMemcpyAsync(input.p + r * k, x.data() + (64 - r) * k, k * sizeof(BF), cudaMemcpyHostToDevice));
        }
        gemm(rows);
        auto z = out.read(rows * n);
        for (int r = 0; r < rows; ++r)
            if (std::memcmp(z.data() + r * n, y.data() + (64 - r) * n, n * sizeof(float)))
                throw std::runtime_error("position or width mismatch");
    }
    std::printf("INT%d N=%d K=%d CPU max abs=%.9g rel=%.9g unpack exact, positions exact\n", bits, n, k, err.abs, err.rel);
    if (bench) {
        measure("unpack", bits, n, k, 0, w.size() + 2ull * n * k, unpack);
        for (int m : {1, 16, 64})
            measure("product", bits, n, k, m, w.size() + m * (k * 2 + n * 4), [&]() { gemm(m); });
    }
}

void glue(bool bench) {
    constexpr int width = 6656, f = 19968, rows = 17;
    std::mt19937 rng(932);
    std::uniform_real_distribution<float> rand(-2.f, 2.f);
    std::vector<BF> table(3 * width);
    std::vector<float> gu(2 * rows * f);
    for (BF& v : table) v = __float2bfloat16(rand(rng));
    for (float& v : gu) v = rand(rng);
    std::vector<int32_t> ids(rows);
    for (int r = 0; r < rows; ++r) ids[r] = r % 3;
    std::copy_n(gu.begin(), 2 * f, gu.begin() + (rows - 1) * 2 * f);
    Buffer<BF> emb(table), out(rows * f);
    Buffer<float> vec(gu), y(rows * width);
    Buffer<int32_t> tokens(ids);
    Error e, a;
    for (bool norm : {false, true}) {
        auto read = [&](int n) { mg::embed_bf16((const uint8_t*)emb.p, tokens.p, n, width, 1.e-5f, y.p, nullptr, norm); };
        read(rows);
        auto got = y.read(rows * width);
        read(1);
        if (std::memcmp(got.data() + 15 * width, y.read(width).data(), width * sizeof(float))) throw std::runtime_error("embedding position");
        for (int r = 0; r < rows; ++r) {
            double ss = 0.;
            const BF* row = table.data() + ids[r] * width;
            for (int j = 0; j < width; ++j) ss += std::pow(double(__bfloat162float(row[j])), 2);
            for (int j = 0; j < width; ++j)
                e.add(got[r * width + j], __bfloat162float(row[j]) / (norm ? std::sqrt(ss / width + 1.e-5) : 1.));
        }
        if (bench) measure(norm ? "norm" : "embed", 16, 3, width, rows, 6 * rows * width, [&]() { read(rows); });
    }
    auto act = [&](int n) { mg::grouped_swiglu(vec.p, f, n, out.p, f, nullptr); };
    act(rows);
    auto got = out.read(rows * f);
    act(1);
    if (std::memcmp(got.data() + (rows - 1) * f, out.read(f).data(), f * sizeof(BF))) throw std::runtime_error("SwiGLU position");
    for (int i = 0; i < rows * f; ++i) {
        int j = (i / f) * 2 * f + i % f;
        double ref = gu[j] * double(gu[j + f]) / (1. + std::exp(-double(gu[j])));
        double d = std::abs(__bfloat162float(got[i]) - ref);
        a.abs = std::max(a.abs, d);
        if (ref != 0) a.rel = std::max(a.rel, d / std::abs(ref));
        if (!(d <= 0.004 * std::abs(ref) + 1.e-8)) throw std::runtime_error("SwiGLU rounding");
    }
    std::printf("embedding max abs=%.9g rel=%.9g SwiGLU max abs=%.9g rel=%.9g\n", e.abs, e.rel, a.abs, a.rel);
    if (bench) measure("swiglu", 16, 1, f, rows, rows * f * 10, [&]() { act(rows); });
}
}  // namespace

int main(int argc, char** argv) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
    bool bench = argc > 1 && !std::strcmp(argv[1], "--bench");
    glue(bench);
    for (int bits : {6, 8}) {
        product(bits, 39936, 6656, bench);
        product(bits, 6656, 19968, bench);
    }
    product(8, 8704, 6656, bench);
    product(8, 6656, 4096, bench);
}
