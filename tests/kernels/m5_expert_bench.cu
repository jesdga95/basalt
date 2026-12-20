// tests/kernels/m5_expert_bench.cu - Mistral 5 Nano's routed experts at decode (MXFP4, latent 768, n_ff 4096, gateless
// squared ReLU, 10 of 512 a row) through moe_plan and native_expert_grouped: 28 layers of distinct blobs (L2-cold),
// replayed as one graph; the time a layer and an FNV hash of the outputs (the bits two builds must share).
//
//     build/m5_expert_bench [rows (1..8)] [iters] [latent] [n_ff]
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace K = basalt::kernels;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s: %s\n", #x, cudaGetErrorString(e_)); return 1; } } while (0)

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int rows = argc > 1 ? std::atoi(argv[1]) : 1, iters = argc > 2 ? std::atoi(argv[2]) : 50;
    const int NL = 28, NE = 512, KU = 10, LT = argc > 3 ? std::atoi(argv[3]) : 768, FF = argc > 4 ? std::atoi(argv[4]) : 4096;
    const int pairs = rows * KU, nexp = std::min(pairs, NE);
    K::NativeExpertLayout L = K::native_expert_layout(39, 39, LT, FF);
    K::native_expert_gateless(L, 16.0f);
    std::printf("layout: bytes %zu gu_row %zu up_row %zu d_row %zu up_off %zu down_off %zu\n", L.bytes, L.gu_row, L.up_row,
                L.d_row, L.up_off, L.down_off);
    std::mt19937 rng(7);
    // the blobs: random nibbles, every 17-byte block's E8M0 scale near 1
    std::vector<uint8_t> h(L.bytes);
    std::vector<uint8_t*> blobs((size_t) NL * nexp);
    for (auto& b : blobs) {
        for (size_t i = 0; i < h.size(); ++i) h[i] = (uint8_t) rng();
        for (size_t i = 0; i < h.size(); i += 17) h[i] = (uint8_t) (124 + rng() % 5);
        CK(cudaMalloc(&b, L.bytes));
        CK(cudaMemcpy(b, h.data(), L.bytes, cudaMemcpyHostToDevice));
    }
    // each layer's table: expert e of the first nexp at blob (l, e), the rest off the card
    std::vector<unsigned long long> tab((size_t) NL * NE, 0);
    for (int l = 0; l < NL; ++l)
        for (int e = 0; e < nexp; ++e) tab[(size_t) l * NE + e * (NE / nexp)] = (unsigned long long) blobs[(size_t) l * nexp + e];
    std::vector<int32_t> ids((size_t) rows * KU);
    for (int r = 0; r < rows; ++r)
        for (int j = 0; j < KU; ++j) ids[(size_t) r * KU + j] = ((r * 3 + j) % nexp) * (NE / nexp);
    unsigned long long *d_tab, *ptr;
    int32_t *d_ids, *start, *ng, *dst, *tok;
    float *x, *out;
    void *xq, *scr;
    CK(cudaMalloc(&d_tab, tab.size() * 8));
    CK(cudaMemcpy(d_tab, tab.data(), tab.size() * 8, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_ids, ids.size() * 4));
    CK(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&ptr, (size_t) NL * pairs * 8));
    CK(cudaMalloc(&start, (size_t) NL * (pairs + 2) * 4));
    CK(cudaMalloc(&ng, (size_t) NL * 4));
    CK(cudaMalloc(&dst, (size_t) NL * pairs * 4));
    CK(cudaMalloc(&tok, (size_t) NL * pairs * 4));
    std::vector<float> hx((size_t) rows * LT);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : hx) v = nd(rng);
    CK(cudaMalloc(&x, hx.size() * 4));
    CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&xq, (size_t) rows * LT * 2));
    CK(cudaMalloc(&out, (size_t) NL * pairs * LT * 4));
    CK(cudaMalloc(&scr, K::native_expert_scratch_bytes(L, pairs)));
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    auto pass = [&]() {
        K::native_quantize_q8_1(x, xq, LT, rows, s);
        for (int l = 0; l < NL; ++l) {
            K::moe_plan(d_ids, rows, KU, NE, d_tab + (size_t) l * NE, ptr + (size_t) l * pairs, start + (size_t) l * (pairs + 2),
                        ng + l, dst + (size_t) l * pairs, tok + (size_t) l * pairs, s);
            K::native_expert_grouped(L, ptr + (size_t) l * pairs, start + (size_t) l * (pairs + 2), ng + l,
                                     dst + (size_t) l * pairs, tok + (size_t) l * pairs, nexp, pairs, xq, scr,
                                     out + (size_t) l * pairs * LT, s);
        }
    };
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    pass();
    CK(cudaStreamEndCapture(s, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaGraphLaunch(ge, s));
    CK(cudaStreamSynchronize(s));
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0, s);
    for (int i = 0; i < iters; ++i) cudaGraphLaunch(ge, s);
    cudaEventRecord(e1, s);
    CK(cudaStreamSynchronize(s));
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    std::vector<uint32_t> ho((size_t) NL * pairs * LT);
    CK(cudaMemcpy(ho.data(), out, ho.size() * 4, cudaMemcpyDeviceToHost));
    uint64_t hash = 1469598103934665603ull;
    for (uint32_t v : ho) hash = (hash ^ v) * 1099511628211ull;
    // Rows share experts. The grouped kernels read a weight once for all its entries.
    std::sort(ids.begin(), ids.end());
    const int used = (int) (std::unique(ids.begin(), ids.end()) - ids.begin());
    const double us = 1000.0 * ms / iters / NL, mb = (double) used * L.bytes / 1e6;
    std::printf("rows %d: %.2f us a layer (%d experts, %.1f MB: %.0f GB/s), outputs fnv %016llx\n", rows, us, used, mb,
                mb * 1e3 / us, (unsigned long long) hash);
    return 0;
}
