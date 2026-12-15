// tests/models/qwen4exp/dmtp_ops_test.cpp - the DMTP drafter's element-wise kernels (kernels/dmtp_ops.cu) against plain CPU
// references in double precision, at the drafter's geometry (4 streams of 2048, low-rank 256, 8 rows) with random inputs:
// the block init, the grouped zero-centered norm, the gate, the mix mean, the gated combine (the inject products formed
// in the kernel from BF16 weights, and given), and the conditioner's norm.  Max abs and rel error reported per kernel (rel
// by the reference's largest magnitude); a row's values are the same at any row count.

#include "basalt/models/qwen4exp/kernels/dmtp_ops.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {

constexpr int HC = 4, N = 2048, LR = 256, T = 8, T1 = 1;
constexpr size_t WIDE = (size_t) HC * N;
constexpr float kEps = 1e-6f;
int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::printf("CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <class T>
T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T)), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "copy");
    return d;
}

template <class T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "copy");
    return h;
}

uint16_t to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
double from_bf16(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return (double) f;
}

std::vector<float> randn(size_t n, float sd, std::mt19937& r) {
    std::normal_distribution<float> nd(0.f, sd);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(r);
    return v;
}

// max abs and rel error of the GPU's fp32 values against a double reference; FAIL past `bound`.
void report(const char* what, const std::vector<float>& got, const std::vector<double>& ref, double bound) {
    double ma = 0, mr = 0, scale = 0;
    for (double v : ref) scale = std::max(scale, std::abs(v));
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = std::abs((double) got[i] - ref[i]);
        ma = std::max(ma, d);
        mr = std::max(mr, d / scale);
    }
    const bool ok = mr <= bound;
    std::printf("%-32s max abs %.3e  max rel %.3e  (bound %.0e)  %s\n", what, ma, mr, bound, ok ? "PASS" : "FAIL");
    if (!ok) ++g_fail;
}

// The grouped zero-centered RMS norm in double (the reference of dmtp_hc_norm, and what the combine's inject products read).
std::vector<double> norm_ref(const std::vector<float>& x, const std::vector<float>& gamma) {
    std::vector<double> out(x.size());
    for (size_t s = 0; s < x.size() / N; ++s) {
        double ss = 0;
        for (int c = 0; c < N; ++c) ss += std::pow((double) x[s * N + c], 2);
        const double inv = 1.0 / std::sqrt(ss / N + kEps);
        const size_t g = (s % HC) * N;   // the weight is per stream column, shared by the rows
        for (int c = 0; c < N; ++c) out[s * N + c] = (double) x[s * N + c] * inv * (1.0 + (double) gamma[g + c]);
    }
    return out;
}

}  // namespace

int main() {
    std::mt19937 rng(7);
    const auto emb = randn((size_t) T * N, 1.f, rng), delta = randn(N, 0.5f, rng), x0 = randn((size_t) T * WIDE, 1.f, rng);
    const auto gamma = randn(WIDE, 0.3f, rng), z = randn((size_t) T * LR, 3.f, rng), w = randn((size_t) T * WIDE, 0.5f, rng);
    const auto y = randn((size_t) T * N, 2.f, rng), h = randn(N, 1.f, rng), cg = randn(N, 0.3f, rng);
    std::vector<uint16_t> b(WIDE);
    for (auto& v : b) v = to_bf16(0.02f * randn(1, 1.f, rng)[0]);

    float* d_emb = up(emb);
    float* d_x = up(x0);
    float* d_gamma = up(gamma);
    float* d_y = up(y);
    float *d_o = nullptr, *d_xhat = nullptr, *d_z = up(z), *d_w = up(w);
    ck(cudaMalloc(&d_o, (size_t) T * WIDE * 4), "malloc");
    ck(cudaMalloc(&d_xhat, (size_t) T * WIDE * 4), "malloc");
    uint16_t* d_b = up(b);
    cudaStream_t s = nullptr;
    const auto xhat_ref = norm_ref(x0, gamma);
    const auto inject_ref = [&](const std::vector<double>& xh) {
        std::vector<double> inj((size_t) T * HC);
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < HC; ++i) {
                double dot = 0;
                for (int c = 0; c < N; ++c) dot += from_bf16(b[(size_t) i * N + c]) * xh[(size_t) t * WIDE + i * N + c];
                inj[(size_t) t * HC + i] = dot;
            }
        return inj;
    };

    {   // block init: the T1 row takes delta, then every stream is the row
        float* d_delta = up(delta);
        k::dmtp_block_init(d_emb, d_delta, T1, T, HC, N, d_o, s);
        cudaFree(d_delta);
        std::vector<double> ref((size_t) T * WIDE);
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < HC; ++i)
                for (int c = 0; c < N; ++c) ref[(size_t) t * WIDE + i * N + c] = emb[(size_t) t * N + c] + (t == T1 ? delta[c] : 0.0);
        report("dmtp_block_init", down(d_o, ref.size()), ref, 1e-6);
    }
    {   // the grouped norm, zero-centered
        k::dmtp_hc_norm(d_x, d_gamma, kEps, T, HC, N, d_xhat, s);
        report("dmtp_hc_norm", down(d_xhat, xhat_ref.size()), xhat_ref, 1e-5);
        std::vector<float> one(WIDE), want(WIDE);
        k::dmtp_hc_norm(d_x + 3 * WIDE, d_gamma, kEps, 1, HC, N, d_o, s);
        one = down(d_o, WIDE);
        want = down(d_xhat + 3 * WIDE, WIDE);
        const bool same = one == want;
        std::printf("%-32s row 3 alone == in the block: %s\n", "dmtp_hc_norm", same ? "yes" : "NO  FAIL");
        if (!same) ++g_fail;
    }
    {   // the low-rank gate's argument
        k::dmtp_gate_pre(d_z, T, LR, HC, d_o, s);
        std::vector<double> ref((size_t) T * LR);
        for (size_t i = 0; i < ref.size(); ++i) {
            const double v = (double) z[i] / HC;
            ref[i] = v / (1.0 + std::exp(-v));
        }
        report("dmtp_gate_pre", down(d_o, ref.size()), ref, 1e-6);
    }
    {   // the streams' mean, each weighted by its gate value
        k::dmtp_mix_mean(d_w, d_xhat, T, HC, N, d_o, s);
        std::vector<double> ref((size_t) T * N);
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < N; ++c) {
                double sum = 0;
                for (int i = 0; i < HC; ++i)
                    sum += 1.0 / (1.0 + std::exp(-(double) w[(size_t) t * WIDE + i * N + c])) * xhat_ref[(size_t) t * WIDE + i * N + c];
                ref[(size_t) t * N + c] = sum / HC;
            }
        report("dmtp_mix_mean", down(d_o, ref.size()), ref, 1e-5);
    }
    const auto inj = inject_ref(xhat_ref);
    for (int given = 0; given < 2; ++given) {   // the gated combine: the inject products from BF16 B, and given; the
        const float clamp = given ? 1.0f : 0.0f;   // given form with the MLP sublayer's clamp
        std::vector<double> ref((size_t) T * WIDE);
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < HC; ++i) {
                const double g = 2.0 / (1.0 + std::exp(-inj[(size_t) t * HC + i] / HC));
                for (int c = 0; c < N; ++c) {
                    double yv = y[(size_t) t * N + c];
                    if (clamp > 0) yv = std::min(std::max(yv, -(double) clamp), (double) clamp);
                    ref[(size_t) t * WIDE + i * N + c] = (double) x0[(size_t) t * WIDE + i * N + c] + g * yv;
                }
            }
        ck(cudaMemcpy(d_x, x0.data(), x0.size() * 4, cudaMemcpyHostToDevice), "copy");
        if (given) {
            std::vector<float> injf(inj.size());
            for (size_t i = 0; i < inj.size(); ++i) injf[i] = (float) inj[i];
            float* d_inj = up(injf);
            k::dmtp_hc_combine_inj(d_x, d_y, d_inj, T, HC, N, clamp, s);
            cudaFree(d_inj);
        } else {
            k::dmtp_hc_combine(d_x, d_y, d_xhat, d_b, T, HC, N, clamp, s);
        }
        report(given ? "dmtp_hc_combine_inj (clamp)" : "dmtp_hc_combine (bf16 B)", down(d_x, ref.size()), ref, 1e-5);
    }
    {   // the conditioner's norm: the plain weight
        float* d_h = up(h);
        float* d_cg = up(cg);
        k::dmtp_conditioner_norm(d_h, d_cg, kEps, N, d_o, s);
        double ss = 0;
        for (int c = 0; c < N; ++c) ss += std::pow((double) h[c], 2);
        const double inv = 1.0 / std::sqrt(ss / N + kEps);
        std::vector<double> ref(N);
        for (int c = 0; c < N; ++c) ref[c] = (double) h[c] * inv * (double) cg[c];
        report("dmtp_conditioner_norm", down(d_o, N), ref, 1e-5);
        cudaFree(d_cg);
        cudaFree(d_h);
    }
    // Flash-Next reads each completed layer's four-stream mean into one of five tap columns.
    constexpr int H = 2560, LD = 5 * H;
    for (bool bf16 : {false, true}) {
        const auto r = randn(T * HC * H, 1.f, rng);
        std::vector<uint16_t> rb(r.size());
        std::transform(r.begin(), r.end(), rb.begin(), to_bf16);
        std::vector<double> ref(T * LD, 0.0);
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < H; ++c)
                for (int j = 0; j < HC; ++j) {
                    const int i = (t * HC + j) * H + c;
                    ref[t * LD + 2 * H + c] += (bf16 ? from_bf16(rb[i]) : r[i]) / HC;
                }
        float* taps = up(std::vector<float>(T * LD, 0.f));
        auto run = [&](auto* in) {
            k::dmtp_mean_tap(in, T, H, taps + 2 * H, LD, s);
            report(bf16 ? "dmtp_mean_tap (prefill)" : "dmtp_mean_tap (verify)", down(taps, ref.size()), ref, 1e-6);
            cudaFree(in);
        };
        if (bf16) run(up(rb));
        else run(up(r));
        cudaFree(taps);
    }
    std::printf("%s\n", g_fail ? "dmtp_ops_test: FAIL" : "dmtp_ops_test: all passed");
    return g_fail ? 1 : 0;
}
