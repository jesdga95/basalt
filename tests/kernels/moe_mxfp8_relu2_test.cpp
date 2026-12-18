// tests/kernels/moe_mxfp8_relu2_test.cpp - the MXFP4-weight expert product with the squared ReLU quantized in its epilogue
// (Product::q_act) against the product followed by relu2_quantize: every byte of the activation planes the same, on
// uneven expert row counts (empty, one row, 127, 128, 129 and larger) at Mistral 5 Nano's expert shapes. --bench: the two paths'
// microseconds a call. Exit 77 without a GPU.
#include "basalt/prefill/moe_mxfp8.hpp"

#define GGML_COMMON_DECL_CPP
#include "basalt/ggml/ggml_common.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace mx = basalt::prefill::mxfp8;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void fill_mxfp4(uint8_t* dst, int64_t rows, int64_t cols, uint64_t seed) {
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + 1;
    auto* blk = reinterpret_cast<block_mxfp4*>(dst);
    for (int64_t i = 0; i < rows * cols / 32; ++i) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        blk[i].e = (uint8_t) (118 + (x % 5));
        for (int k = 0; k < 16; ++k) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            blk[i].qs[k] = (uint8_t) (x >> 32);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    const int n = 512, rows = bench ? 16384 : 4096, k = 10, L = 768, F = 4096;
    const int64_t P = (int64_t) rows * k;
    const size_t up = (size_t) F * (L / 32) * 17, dn = (size_t) L * (F / 32) * 17, stride = (up + dn + 15) / 16 * 16;
    std::vector<uint8_t> hw((size_t) n * stride + 64, 0);
    for (int j = 0; j < n; ++j) fill_mxfp4(hw.data() + (size_t) j * stride, F, L, 500 + j);
    uint8_t* dw; ck(cudaMalloc(&dw, hw.size()), "weights");
    ck(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "weights up");

    // uneven row counts: some empty, one row, 127, 128, 129, the rest spread (sum P)
    std::mt19937 rng(11);
    std::vector<int32_t> cnt(n, 0);
    const int special[] = {0, 1, 127, 128, 129, 255, 256, 257, 300};
    int64_t left = P;
    for (int j = 0; j < n && j < 9; ++j) { cnt[j] = special[j]; left -= special[j]; }
    for (int j = 9; j < n; ++j) {
        const int64_t hi = std::min<int64_t>(left, (int64_t) (2 * P / n));
        cnt[j] = j == n - 1 ? (int) left : (int) (rng() % (uint64_t) (hi + 1));
        left -= cnt[j];
    }
    std::vector<int32_t> hb(n + 1, 0), hids((size_t) P);
    for (int j = 0; j < n; ++j) hb[j + 1] = hb[j] + cnt[j];
    for (int64_t i = 0; i < P; ++i) hids[(size_t) i] = (int32_t) (rng() % (uint64_t) rows);
    int32_t *db, *dids, *dblk;
    ck(cudaMalloc(&db, (n + 1) * 4), "b"); ck(cudaMalloc(&dids, P * 4), "ids"); ck(cudaMalloc(&dblk, (n + 1) * 4), "blk");
    ck(cudaMemcpy(db, hb.data(), (n + 1) * 4, cudaMemcpyHostToDevice), "b up");
    ck(cudaMemcpy(dids, hids.data(), P * 4, cudaMemcpyHostToDevice), "ids up");
    mx::plan_blocks(db, n, dblk, nullptr);

    // activations: random rows of a few magnitudes, quantized as the engine does
    std::vector<float> hx((size_t) rows * L);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int64_t r = 0; r < rows; ++r) {
        const float scale = std::ldexp(1.0f, (int) (r % 7) - 3);
        for (int c = 0; c < L; ++c) hx[(size_t) r * L + c] = nd(rng) * scale;
    }
    float* dx; ck(cudaMalloc(&dx, hx.size() * 4), "x"); ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "x up");
    void* dax; ck(cudaMalloc(&dax, mx::act_bytes(rows, L)), "ax");
    mx::quantize_tokens(dx, rows, L, L, dax, nullptr);

    float* dh; ck(cudaMalloc(&dh, (size_t) P * F * 4), "h");
    const size_t ab = mx::act_bytes(P, F);
    void *qa, *qb; ck(cudaMalloc(&qa, ab), "qa"); ck(cudaMalloc(&qb, ab), "qb");
    ck(cudaMemset(qa, 0xAB, ab), "qa set"); ck(cudaMemset(qb, 0xAB, ab), "qb set");

    mx::Product u{};
    u.base = dw; u.stride = stride; u.w_rows = F; u.w_cols = L; u.n = n; u.act = dax; u.act_rows = rows; u.bounds = db;
    u.blk_off = dblk; u.blocks = mx::max_blocks(P, n); u.ids = dids; u.dst = dh; u.ld_dst = F; u.w_mxfp4 = true;
    mx::Product f = u;
    f.q_act = qb; f.q_rows = P; f.dst = nullptr;

    int bad = 0;
    for (float cap : {10.0f, 0.5f}) {
        f.q_cap = cap;
        ck(cudaMemset(qa, 0xAB, ab), "qa set"); ck(cudaMemset(qb, 0xAB, ab), "qb set");
        mx::run(u, nullptr);
        mx::relu2_quantize(dh, P, F, F, cap, qa, nullptr);
        mx::run(f, nullptr);
        ck(cudaDeviceSynchronize(), "run");
        std::vector<uint8_t> ha(ab), hq(ab);
        ck(cudaMemcpy(ha.data(), qa, ab, cudaMemcpyDeviceToHost), "ha");
        ck(cudaMemcpy(hq.data(), qb, ab, cudaMemcpyDeviceToHost), "hq");
        size_t diff = 0, zeros = 0;
        const size_t codes = (size_t) P * F;
        for (size_t i = 0; i < ab; ++i) diff += ha[i] != hq[i];
        for (size_t i = 0; i < codes; ++i) zeros += ha[i] == 0;
        std::printf("relu2 epilogue cap %.1f: %zu of %zu bytes differ (%zu code bytes zero, %.1f%%) %s\n", cap, diff, ab, zeros,
                    100.0 * zeros / codes, diff == 0 ? "PASS" : "FAIL");
        bad += diff != 0;
    }
    if (bench) {
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        f.q_cap = 10.0f;
        auto meas = [&](const char* label, auto fn) {
            for (int i = 0; i < 3; ++i) fn();
            cudaEventRecord(a);
            for (int i = 0; i < 10; ++i) fn();
            cudaEventRecord(b); cudaEventSynchronize(b);
            float ms; cudaEventElapsedTime(&ms, a, b);
            std::printf("  %-34s %8.1f us\n", label, ms * 100.0);
            return ms * 100.0;
        };
        for (int round = 0; round < 3; ++round) {   // A B B A order per round
            const double a1 = meas("up product + relu2_quantize", [&] { mx::run(u, nullptr); mx::relu2_quantize(dh, P, F, F, 10.0f, qa, nullptr); });
            const double b1 = meas("up product with fused epilogue", [&] { mx::run(f, nullptr); });
            const double b2 = meas("up product with fused epilogue", [&] { mx::run(f, nullptr); });
            const double a2 = meas("up product + relu2_quantize", [&] { mx::run(u, nullptr); mx::relu2_quantize(dh, P, F, F, 10.0f, qa, nullptr); });
            std::printf("round %d: A %.1f B %.1f B %.1f A %.1f  (B vs A %+.1f%%)\n", round + 1, a1, b1, b2, a2,
                        ((b1 + b2) / (a1 + a2) - 1.0) * 100.0);
        }
        meas("up product alone (fp32 out)", [&] { mx::run(u, nullptr); });
        meas("relu2_quantize alone", [&] { mx::relu2_quantize(dh, P, F, F, 10.0f, qa, nullptr); });
    }
    std::printf(bad ? "FAILED\n" : "all passed\n");
    return bad ? 1 : 0;
}
