// tests/kernels/norm_pack_parity.cpp - wg::norm_pack against a float64 reference, in BOTH overloads.
//
// WHY: the LM head's own arithmetic is proven exact (head_nvfp4_parity), and the hidden state that reaches
// it is proven healthy (the layer dumps), but the step between them - the final RMS norm that packs the
// residual into the head's bf16 activation - was never verified on its own.  The head test fed norm_pack's
// OUTPUT into its reference, so it validated the product given the packed activation, not the packing.
//
// The engine uses the BF16 overload (the residual is bf16: wnorm() calls norm_pack(const uint16_t*...)), and
// the head test used the float one, so the engine's actual path had no coverage at all.
//
// The norm has two paths: the "held" one (K <= kPackHeld * threads, each thread keeping its values in
// registers) and the strided one.  K = 3072 (the 122B's hidden size) takes the held path; K = 2048 (the
// 35B's) takes it too.  The row count T is the number of rows packed, one block each.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "basalt/kernels/window_gemm.hpp"

namespace wg = basalt::kernels::wgemm;

namespace {

int fails = 0;

float bf16f(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
template <class T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    cudaMalloc(&d, h.size() * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaDeviceSynchronize();
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

// The reference: the RMS norm in double precision, then the bf16 rounding the kernel does.
void check(const std::vector<float>& x, const std::vector<float>& w, float eps, int64_t K, int T, bool bf16_in,
           const char* tag) {
    std::vector<uint16_t> xb;
    if (bf16_in) {
        xb.resize(x.size());
        for (size_t i = 0; i < x.size(); ++i) {
            __nv_bfloat16 v = __float2bfloat16(x[i]);
            xb[i] = *reinterpret_cast<const uint16_t*>(&v);
        }
    }
    // the packed activation the kernel writes
    std::vector<uint16_t> act((size_t) K * T);
    void* d_act = nullptr;
    cudaMalloc(&d_act, act.size() * sizeof(uint16_t));
    cudaMemset(d_act, 0, act.size() * sizeof(uint16_t));
    float* d_xn = nullptr;
    cudaMalloc(&d_xn, (size_t) K * T * sizeof(float));

    float* d_w = up(w);
    if (bf16_in) {
        uint16_t* d_xb = up(xb);
        wg::norm_pack(d_xb, d_w, eps, K, T, d_act, d_xn, nullptr);
        cudaFree(d_xb);
    } else {
        float* d_x = up(x);
        wg::norm_pack(d_x, d_w, eps, K, T, d_act, d_xn, nullptr);
        cudaFree(d_x);
    }
    const auto got = down((const uint16_t*) d_act, act.size());
    const auto xn = down(d_xn, (size_t) K * T);

    double worst = 0, worst_xn = 0;
    int n_bad = 0;
    for (int t = 0; t < T; ++t) {
        // the reference: the sum of squares over the row, in double
        double ss = 0;
        for (int64_t c = 0; c < K; ++c) {
            const double v = bf16_in ? (double) bf16f(xb[(size_t) t * K + c]) : (double) x[(size_t) t * K + c];
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / (double) K + eps);
        for (int64_t c = 0; c < K; ++c) {
            const double v = bf16_in ? (double) bf16f(xb[(size_t) t * K + c]) : (double) x[(size_t) t * K + c];
            const double want = v * inv * (double) w[(size_t) c];
            const double have = (double) bf16f(got[(size_t) t * K + c]);
            const double e = std::fabs(want - have);
            worst = std::max(worst, e);
            // the packed row is bf16: its step is 2^-8 of the value, so the error is judged in that unit
            if (e > 1.5 * 0.0039 * std::max(std::fabs(want), 1e-3)) ++n_bad;
            worst_xn = std::max(worst_xn, std::fabs(want - (double) xn[(size_t) t * K + c]));
        }
    }
    const bool ok = n_bad == 0 && worst_xn < 1e-3;
    std::printf("  %-30s K=%4lld T=%2d: the packed row's max |err| %.4g (bf16's own step), the fp32 row's %.4g, "
                "the rows past it %d  %s\n",
                tag, (long long) K, T, worst, worst_xn, n_bad, ok ? "ok" : "FAIL");
    if (!ok) ++fails;
    cudaFree(d_act);
    cudaFree(d_xn);
    cudaFree(d_w);
}

}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== wg::norm_pack against a float64 reference ===\n");
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int64_t K : {3072, 2048}) {
        for (int T : {1, 8, 16, 17, 32}) {
            std::vector<float> x((size_t) K * T), w((size_t) K);
            for (float& v : x) v = nd(rng) * 1.5f;
            for (float& v : w) v = 1.0f + nd(rng) * 0.05f;
            const char* tag = K == 3072 ? "the 122B's hidden size (bf16)" : "the 35B's hidden size (bf16)";
            check(x, w, 1e-5f, K, T, true, tag);
            if (T == 1) check(x, w, 1e-5f, K, T, false, "the float overload");
        }
    }
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
