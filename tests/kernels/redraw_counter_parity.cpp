// tests/kernels/redraw_counter_parity.cpp - GPU check for masked and biased redraw Philox counters.
// Runs basalt::kernels::sample_tokens on p=(0.40, 0.35, 0.25) with token 0 excluded:
//   - same counter as the refused pick: P(y=1) = 1.0000 (biased because u < 0.40 < 0.5833)
//   - mask redraw (kRedrawMaskBit): P(y=1) ~ 0.35/0.60 = 0.5833
//   - bias redraw (kRedrawBiasBit): P(y=1) ~ 0.35/0.60 = 0.5833
//   - greedy redraw (temperature=0): token 1 with both counters
#include "basalt/core/head_draws.hpp"
#include "basalt/kernels/sampler.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("redraw_counter_parity: SKIP (no CUDA device)\n");
        return 77;
    }
    check_cuda(cudaSetDevice(0), "setDevice");

    constexpr int kVocab = 3;
    const int trials = 20000;
    const uint64_t seed = 123456789ull;
    const float h_logits[kVocab] = {std::log(0.40f), std::log(0.35f), std::log(0.25f)};
    const float h_bias[kVocab] = {-1e9f, 0.0f, 0.0f};
    const uint32_t h_mask[1] = {0b110u};

    float* d_logits = nullptr;
    float* d_bias = nullptr;
    uint32_t* d_mask = nullptr;
    int* d_out = nullptr;
    cudaStream_t s = nullptr;
    check_cuda(cudaMalloc(&d_logits, sizeof(h_logits)), "malloc logits");
    check_cuda(cudaMalloc(&d_bias, sizeof(h_bias)), "malloc bias");
    check_cuda(cudaMalloc(&d_mask, sizeof(h_mask)), "malloc mask");
    check_cuda(cudaMalloc(&d_out, sizeof(int)), "malloc out");
    check_cuda(cudaMemcpy(d_logits, h_logits, sizeof(h_logits), cudaMemcpyHostToDevice), "copy logits");
    check_cuda(cudaMemcpy(d_bias, h_bias, sizeof(h_bias), cudaMemcpyHostToDevice), "copy bias");
    check_cuda(cudaMemcpy(d_mask, h_mask, sizeof(h_mask), cudaMemcpyHostToDevice), "copy mask");
    check_cuda(cudaStreamCreate(&s), "streamCreate");

    auto run_mode = [&](uint64_t xor_bit, bool use_mask, bool greedy, int& refused, int& y1, int& y2) {
        refused = y1 = y2 = 0;
        const int n = greedy ? 1 : trials;
        for (int i = 0; i < n; ++i) {
            basalt::kernels::SamplerParams sp;
            sp.top_k = kVocab;
            sp.top_p = 1.0f;
            sp.min_p = 0.0f;
            sp.temperature = greedy ? 0.0f : 1.0f;
            sp.greedy = greedy;
            sp.seed = seed;
            sp.counter = (uint64_t) i + 1000ull;
            int tok0 = -1;
            basalt::kernels::sample_tokens(d_logits, 1, kVocab, nullptr, 0, sp, d_out, s);
            check_cuda(cudaMemcpyAsync(&tok0, d_out, sizeof(int), cudaMemcpyDeviceToHost, s), "copy tok0");
            check_cuda(cudaStreamSynchronize(s), "sync tok0");
            if (tok0 == 0) {
                ++refused;
                sp.counter ^= xor_bit;
                if (use_mask) sp.allow_mask = d_mask;
                else sp.logit_bias = d_bias;
                int tok1 = -1;
                basalt::kernels::sample_tokens(d_logits, 1, kVocab, nullptr, 0, sp, d_out, s);
                check_cuda(cudaMemcpyAsync(&tok1, d_out, sizeof(int), cudaMemcpyDeviceToHost, s), "copy tok1");
                check_cuda(cudaStreamSynchronize(s), "sync tok1");
                if (tok1 == 1) ++y1;
                else if (tok1 == 2) ++y2;
            }
        }
    };

    int ref_old = 0, old1 = 0, old2 = 0;
    int ref_m = 0, m1 = 0, m2 = 0;
    int ref_b = 0, b1 = 0, b2 = 0;
    int ref_g0 = 0, g0_1 = 0, g0_2 = 0;
    int ref_g1 = 0, g1_1 = 0, g1_2 = 0;
    run_mode(0ull, true, false, ref_old, old1, old2);
    run_mode(basalt::core::kRedrawMaskBit, true, false, ref_m, m1, m2);
    run_mode(basalt::core::kRedrawBiasBit, false, false, ref_b, b1, b2);
    run_mode(0ull, true, true, ref_g0, g0_1, g0_2);
    run_mode(basalt::core::kRedrawMaskBit, true, true, ref_g1, g1_1, g1_2);

    const double target = 0.35 / 0.60;
    const double p_old = ref_old > 0 ? (double) old1 / ref_old : -1.0;
    const double p_m = ref_m > 0 ? (double) m1 / ref_m : -1.0;
    const double p_b = ref_b > 0 ? (double) b1 / ref_b : -1.0;

    std::printf("redraw_counter_parity (trials=%d, target P(y=1)=%.4f):\n", trials, target);
    std::printf("  same counter (mask):       refused=%d P(y=1)=%.4f (biased, expect 1.0000)\n", ref_old, p_old);
    std::printf("  kRedrawMaskBit (mask):     refused=%d P(y=1)=%.4f (err=%+.4f)\n", ref_m, p_m, p_m - target);
    std::printf("  kRedrawBiasBit (bias):     refused=%d P(y=1)=%.4f (err=%+.4f)\n", ref_b, p_b, p_b - target);
    std::printf("  greedy old=%d new=%d\n", g0_1, g1_1);

    const bool ok = ref_old > 0 && p_old > 0.999 &&
                    ref_m > 0 && std::fabs(p_m - target) < 0.015 &&
                    ref_b > 0 && std::fabs(p_b - target) < 0.015 &&
                    ref_g0 == 1 && ref_g1 == 1 && g0_1 == 1 && g1_1 == 1 && g0_2 == 0 && g1_2 == 0;
    cudaFree(d_logits);
    cudaFree(d_bias);
    cudaFree(d_mask);
    cudaFree(d_out);
    cudaStreamDestroy(s);
    std::printf("redraw_counter_parity: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
