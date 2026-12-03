// tests/kernels/gdn_gating_proj_parity.cpp - the GDN's gating projection at a MODEL's width, against a double reference.
//
// Why this test exists: dense_ops_parity checks gdn_gating_proj at HV=48 and H=5120 - the qwen4exp
// geometry - and at token counts 2048 and 37.  It never checks it at the Ornith-1.5-122B's widths
// (HV=64 value heads, H=3072), and never at a short token count.  The kernel is a CLUSTER of GP_S=8
// blocks that split K, each warp taking 16 tokens, so the token count picks how many warps have work
// and which tokens a warp reads (the out-of-range ones are clamped to T-1 and masked on the way
// out).  A model's chat prompt is 16-24 tokens, so the short-token path is the one that runs in
// production and the one that was never measured.
//
// The convention is the kernel's own: gate[t,h] = softplus(x . w[h] + dt[h]) * ssm_a[h] and
// beta[t,h] = sigmoid(x . w[HV+h]), with the x rows read as BF16 (the NVFP4 dense stack's form).
//
// Exit 77 without a GPU.
#include "basalt/kernels/dense_ops.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::kernels;

namespace {

cudaStream_t S0;
int fails = 0;
std::mt19937 rng(2024);
std::normal_distribution<float> nd(0.f, 1.f);

float bf_round(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) return x;
    u += 0x7fffu + ((u >> 16) & 1u);
    u &= 0xffff0000u;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float bf_of(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t bf_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t) (u >> 16);
    u += 0x7fffu + ((u >> 16) & 1u);
    u &= 0xffff0000u;
    return (uint16_t) (u >> 16);
}

template <class T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    cudaMalloc(&d, h.size() * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}

template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> v(n);
    cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return v;
}

/// The max absolute and relative difference of two vectors, and the count that differ.
struct Diff {
    double max_abs = 0, max_rel = 0;
    size_t over = 0;
};
Diff compare(const std::vector<float>& got, const std::vector<double>& want, double tol_abs, double tol_rel) {
    Diff d;
    for (size_t i = 0; i < got.size() && i < want.size(); ++i) {
        if (!std::isfinite(got[i])) {
            d.max_abs = INFINITY;
            ++d.over;
            continue;
        }
        const double a = got[i], b = want[i];
        d.max_abs = std::max(d.max_abs, std::fabs(a - b));
        d.max_rel = std::max(d.max_rel, std::fabs(a - b) / (std::fabs(b) + 1e-6));
        if (std::fabs(a - b) > tol_abs && std::fabs(a - b) / (std::fabs(b) + 1e-6) > tol_rel) ++d.over;
    }
    return d;
}

}  // namespace

int main(int argc, char** argv) {
    if (cudaFree(0) != cudaSuccess) {
        std::printf("gdn_gating_proj_parity: no GPU\n");
        return 77;
    }
    cudaStreamCreate(&S0);
    setvbuf(stdout, nullptr, _IONBF, 0);

    // argv[1] = the value-head count (32 = the 35B, 64 = the 122B), argv[2] = the hidden size
    const int HV = argc > 1 ? std::atoi(argv[1]) : 64;
    const int H = argc > 2 ? std::atoi(argv[2]) : 3072;
    if (HV != 32 && HV != 48 && HV != 64) {
        std::printf("gdn_gating_proj_parity: %d value heads is not a width the kernel has\n", HV);
        return 2;
    }
    const int N = 2 * HV;
    std::printf("gdn_gating_proj_parity: HV %d, hidden %d\n", HV, H);

    // the weights: BF16, as the kernel reads them
    std::vector<uint16_t> w((size_t) N * H);
    for (auto& v : w) v = bf_bits(0.02f * nd(rng));
    std::vector<float> dt(HV), sa(HV);
    for (auto& v : dt) v = 0.5f * nd(rng);
    for (auto& v : sa) v = -std::exp(0.3f * nd(rng));

    uint16_t* dw = up(w);
    float* ddt = up(dt);
    float* dsa = up(sa);

    // the token counts: the 16-row warp boundary and the 64-row cluster tile around it, plus a long one
    for (const int T : {1, 2, 7, 8, 9, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 31, 32, 33, 63, 64, 65, 66, 127, 128, 129, 300}) {
        std::vector<float> x((size_t) T * H);
        for (auto& v : x) v = nd(rng);
        for (size_t i = 0; i < x.size(); i += 97) x[i] *= 8.f;   // a few large activations
        // the x rows the kernel reads are BF16 (the NVFP4 dense stack's form)
        std::vector<uint16_t> xb((size_t) T * H);
        for (size_t i = 0; i < x.size(); ++i) xb[i] = bf_bits(x[i]);
        std::vector<float> xf(x.size());
        for (size_t i = 0; i < x.size(); ++i) xf[i] = bf_of(xb[i]);

        uint16_t* dx = up(xb);
        float *dg = nullptr, *db = nullptr;
        cudaMalloc(&dg, (size_t) T * HV * 4);
        cudaMalloc(&db, (size_t) T * HV * 4);
        cudaMemset(dg, 0xCD, (size_t) T * HV * 4);   // a poison: an unwritten row shows up
        cudaMemset(db, 0xCD, (size_t) T * HV * 4);
        gdn_gating_proj(dx, dw, ddt, dsa, dg, db, T, HV, H, S0);
        cudaStreamSynchronize(S0);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            std::printf("  T=%d: the kernel failed: %s\n", T, cudaGetErrorString(err));
            ++fails;
            cudaFree(dx); cudaFree(dg); cudaFree(db);
            continue;
        }
        const std::vector<float> g = down(dg, (size_t) T * HV), b = down(db, (size_t) T * HV);

        // the double reference, on the BF16 x values
        std::vector<double> wg((size_t) T * HV), wb((size_t) T * HV);
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < HV; ++h) {
                double a = 0, bs = 0;
                for (int k = 0; k < H; ++k) {
                    a += (double) xf[(size_t) t * H + k] * bf_of(w[(size_t) h * H + k]);
                    bs += (double) xf[(size_t) t * H + k] * bf_of(w[(size_t) (HV + h) * H + k]);
                }
                const double v = a + dt[h];
                wg[(size_t) t * HV + h] = (v > 20.0 ? v : std::log1p(std::exp(v))) * sa[h];
                wb[(size_t) t * HV + h] = 1.0 / (1.0 + std::exp(-bs));
            }
        const Diff dg_ = compare(g, wg, 3e-4, 3e-3);
        const Diff db_ = compare(b, wb, 3e-5, 3e-3);
        std::printf("  T=%-4d gate: max_abs %.3g max_rel %.3g over %zu   beta: max_abs %.3g max_rel %.3g over %zu%s\n", T,
                    dg_.max_abs, dg_.max_rel, dg_.over, db_.max_abs, db_.max_rel, db_.over,
                    (dg_.over || db_.over) ? "   MISMATCH" : "");
        if (dg_.over || db_.over) ++fails;
        cudaFree(dx);
        cudaFree(dg);
        cudaFree(db);
    }
    cudaFree(dw);
    cudaFree(ddt);
    cudaFree(dsa);
    cudaStreamDestroy(S0);
    if (fails) {
        std::printf("gdn_gating_proj_parity: %d mismatches\n", fails);
        return 1;
    }
    std::printf("gdn_gating_proj_parity: the gating projection matches the double reference\n");
    return 0;
}
