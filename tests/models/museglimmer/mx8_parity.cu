// tests/models/museglimmer/mx8_parity.cu - embed_rows_mx8 against a host reference on random MXFP8 tables: a row as the
// table holds it is exact (the E4M3 code times its block's power of two), the normed row is within 1e-5 of the reference's
// (the norm in double), and a token's row has the same bits alone and at any position of a wider call.
// Both raw and normed rows must match bit for bit from mapped host RAM and device memory.
// --bench: us per call and the table bytes read over that time. Exit 77 without a GPU.
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace mg = basalt::models::museglimmer;

namespace {

int fails = 0;
double max_abs = 0, max_rel = 0;   // the normed rows against the reference, over every case (rel: fp32's normal range)
double max_mapped = 0;             // raw and normed rows against the device table
void fail(const char* what, int width, int rows) {
    std::printf("FAIL: %s width %d rows %d\n", what, width, rows);
    ++fails;
}

// An E4M3 code's value: sign, 4 exponent bits (bias 7), 3 mantissa bits; exponent 0 subnormal.
double e4m3(uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    const double v = e ? std::ldexp(1.0 + m / 8.0, e - 7) : std::ldexp(m / 8.0, -6);
    return c & 0x80 ? -v : v;
}

template <class T>
T* up(const std::vector<T>& h) {
    T* d = nullptr;
    cudaMalloc(&d, h.size() * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}

// A table [n_rows][width]: every finite code, scales around one with a block of the smallest scale and a zero block.
std::vector<uint8_t> random_table(int n_rows, int width, std::mt19937& g) {
    std::vector<uint8_t> t((size_t) n_rows * (width / 128) * 132);
    std::uniform_int_distribution<int> code(0, 255), scale(112, 134);
    for (size_t b = 0; b < t.size() / 132; ++b) {
        uint8_t* blk = t.data() + b * 132;
        for (int s = 0; s < 4; ++s) blk[s] = (uint8_t) scale(g);
        for (int i = 0; i < 128; ++i) {
            int c = code(g);
            if ((c & 0x7f) == 0x7f) c &= 0x80;   // E4M3's NaN codes
            blk[4 + i] = (uint8_t) c;
        }
        if (b % 11 == 3) blk[1] = 0;
        if (b % 13 == 5) std::memset(blk + 4 + 64, 0, 32);
    }
    return t;
}

void rows_case(int width, int n_rows, int rows, std::mt19937& g) {
    const float eps = 1e-5f;
    const std::vector<uint8_t> table = random_table(n_rows, width, g);
    std::vector<int32_t> tok((size_t) rows);
    std::uniform_int_distribution<int> pick(0, n_rows - 1);
    for (int32_t& t : tok) t = pick(g);
    tok[0] = n_rows - 1;
    if (rows > 2) tok[(size_t) rows - 1] = tok[1];   // a token twice in a call
    uint8_t* dt = up(table);
    int32_t* dk = up(tok);
    const size_t n = (size_t) rows * width;
    float *raw = nullptr, *normed = nullptr, *one = nullptr;
    cudaMalloc(&raw, n * 4), cudaMalloc(&normed, n * 4), cudaMalloc(&one, n * 4);
    mg::embed_rows_mx8(dt, dk, rows, width, eps, raw, nullptr, false);
    mg::embed_rows_mx8(dt, dk, rows, width, eps, normed, nullptr);
    for (int r = 0; r < rows; ++r) mg::embed_rows_mx8(dt, dk + r, 1, width, eps, one + (size_t) r * width, nullptr);
    std::vector<float> hraw(n), hnorm(n), hone(n);
    if (cudaMemcpy(hraw.data(), raw, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(hnorm.data(), normed, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(hone.data(), one, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        fail("copying device table results", width, rows);
    bool raw_ok = true, norm_ok = true;
    std::vector<double> v((size_t) width);
    for (int r = 0; r < rows; ++r) {
        const uint8_t* src = table.data() + (size_t) tok[(size_t) r] * (width / 128) * 132;
        double ss = 0;
        for (int i = 0; i < width; ++i) {
            const uint8_t* blk = src + (size_t) (i / 128) * 132;
            v[(size_t) i] = std::ldexp(e4m3(blk[4 + i % 128]), (int) blk[i % 128 / 32] - 127);
            ss += v[(size_t) i] * v[(size_t) i];
        }
        const double inv = 1.0 / std::sqrt(ss / width + (double) eps);
        for (int i = 0; i < width; ++i) {
            const size_t at = (size_t) r * width + i;
            const float want = (float) v[(size_t) i];
            if (std::memcmp(&want, &hraw[at], 4) != 0 && !(want == 0.f && hraw[at] == 0.f)) raw_ok = false;
            const double ref = v[(size_t) i] * inv, d = std::fabs((double) hnorm[at] - ref);
            max_abs = std::max(max_abs, d);
            if (std::fabs(ref) >= FLT_MIN) max_rel = std::max(max_rel, d / std::fabs(ref));
            if (d > 1e-5 * std::fabs(ref) + 1e-30) norm_ok = false;
        }
    }
    if (!raw_ok) fail("the table's rows", width, rows);
    if (!norm_ok) fail("the normed rows", width, rows);
    if (std::memcmp(hnorm.data(), hone.data(), n * 4) != 0) fail("a row alone and in the call", width, rows);

    // Reuse the single-row output buffers for the same tokens over a mapped copy of the table.
    void *hp = nullptr, *dp = nullptr;
    if (cudaHostAlloc(&hp, table.size(), cudaHostAllocMapped) != cudaSuccess || !hp) {
        fail("allocating the pinned table", width, rows);
    } else if (cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess || !dp) {
        fail("mapping the pinned table", width, rows);
    } else {
        std::memcpy(hp, table.data(), table.size());
        for (bool norm : {false, true}) {
            const auto& expected = norm ? hnorm : hraw;
            mg::embed_rows_mx8(static_cast<const uint8_t*>(dp), dk, rows, width, eps, one, nullptr, norm);
            if (cudaMemcpy(hone.data(), one, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                fail("copying mapped table results", width, rows);
                break;
            }
            for (size_t i = 0; i < n; ++i)
                max_mapped = std::max(max_mapped, std::fabs((double) expected[i] - hone[i]));
            if (std::memcmp(expected.data(), hone.data(), n * sizeof(float)) != 0)
                fail(norm ? "mapped normed row bits" : "mapped raw row bits", width, rows);
        }
    }
    if (hp) cudaFreeHost(hp);
    for (void* p : {(void*) dt, (void*) dk, (void*) raw, (void*) normed, (void*) one}) cudaFree(p);
}

void bench(int width, int rows, std::mt19937& g) {
    constexpr int n_rows = 202112, iters = 2000;
    const std::vector<uint8_t> table = random_table(n_rows, width, g);
    std::vector<int32_t> tok((size_t) rows * iters);
    std::uniform_int_distribution<int> pick(0, n_rows - 1);
    for (int32_t& t : tok) t = pick(g);
    uint8_t* dt = up(table);
    int32_t* dk = up(tok);
    float* out = nullptr;
    cudaMalloc(&out, (size_t) rows * width * 4);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0), cudaEventCreate(&e1);
    for (int i = 0; i < 100; ++i) mg::embed_rows_mx8(dt, dk + (size_t) i * rows, rows, width, 1e-5f, out, nullptr);
    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i) mg::embed_rows_mx8(dt, dk + (size_t) i * rows, rows, width, 1e-5f, out, nullptr);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    const double us = 1e3 * ms / iters, bytes = (double) rows * (width / 128) * 132;
    std::printf("bench: embed_rows_mx8 %d rows x %d: %.1f us, %.2f GB/s of table rows read once\n", rows, width, us, bytes / us / 1e3);
    cudaEventDestroy(e0), cudaEventDestroy(e1);
    for (void* p : {(void*) dt, (void*) dk, (void*) out}) cudaFree(p);
}

}  // namespace

int main(int argc, char** argv) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU: skipped\n");
        return 77;
    }
    std::mt19937 g(7);
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        for (int rows : {1, 16, 64, 2048}) bench(6656, rows, g);
        return cudaDeviceSynchronize() == cudaSuccess ? 0 : 1;
    }
    for (int width : {128, 256, 6656, 8192})
        for (int rows : {1, 2, 3, 16, 64, 2048}) rows_case(width, 640, rows, g);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("FAIL: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    std::printf("normed rows against the double reference: max abs %.3e rel %.3e (normal values); the table's rows exact\n", max_abs,
                max_rel);
    if (!fails || max_mapped > 0) std::printf("mapped vs device table, raw and normed rows: max err %g\n", max_mapped);
    std::printf(fails ? "museglimmer mx8 parity: %d FAILED\n" : "museglimmer mx8 parity: ok\n", fails);
    return fails ? 1 : 0;
}
