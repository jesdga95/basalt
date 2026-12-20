// tests/models/hyv3/ops_parity.cpp - the hyv3 kernels against double CPU references at Hy-MT3's geometry: the 128-wide
// attention over an fp16 cache (32 heads over 4 KV heads) and the expert sum (8 experts a token).
#include "models/hyv3/kernels/ops.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace basalt::models::hyv3;

namespace {

int failures = 0;
std::mt19937 rng(7);

std::vector<float> rnd(size_t n, float scale = 1.f) {
    std::normal_distribution<float> nd(0.f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return v;
}

float* dev(const std::vector<float>& h) {
    float* d = nullptr;
    cudaMalloc((void**) &d, std::max<size_t>(h.size(), 1) * 4);
    cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
    return d;
}

std::vector<float> host(const float* d, size_t n) {
    std::vector<float> h(n);
    cudaDeviceSynchronize();
    cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost);
    return h;
}

void report(const char* what, const std::vector<float>& got, const std::vector<double>& ref, double tol) {
    double num = 0, den = 0, mx = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
        mx = std::max(mx, std::fabs(d));
    }
    const double rel = std::sqrt(num / std::max(den, 1e-300));
    const bool ok = rel < tol && std::isfinite(rel);
    std::printf("%-44s rel %.2e  max abs %.2e  %s\n", what, rel, mx, ok ? "ok" : "FAIL");
    failures += !ok;
}

uint16_t* dev_half(const std::vector<float>& h) {
    std::vector<__half> hh(h.size());
    for (size_t i = 0; i < h.size(); ++i) hh[i] = __float2half(h[i]);
    uint16_t* d = nullptr;
    cudaMalloc((void**) &d, std::max<size_t>(h.size(), 1) * 2);
    cudaMemcpy(d, hh.data(), h.size() * 2, cudaMemcpyHostToDevice);
    return d;
}

void check_attn() {
    const int NH = 32, NKV = 4, HD = 128, T = 3;
    const int64_t pos0 = 37, cells = pos0 + T;
    auto q = rnd((size_t) T * NH * HD), k = rnd((size_t) cells * NKV * HD), v = rnd((size_t) cells * NKV * HD);
    uint16_t *kc = dev_half(k), *vc = dev_half(v);   // every cell, the window's own included
    float *dq = dev(q), *dout = dev(std::vector<float>((size_t) T * NH * HD));
    attn128(dq, kc, vc, dout, pos0, T, NH, NKV, nullptr);
    std::vector<double> ref((size_t) T * NH * HD);
    auto h16 = [](float x) { return (double) __half2float(__float2half(x)); };
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < NH; ++h) {
            const int kv = h / (NH / NKV);
            const int64_t n = pos0 + t + 1;
            std::vector<double> s((size_t) n);
            double m = -1e300;
            for (int64_t c = 0; c < n; ++c) {
                double d = 0;
                for (int i = 0; i < HD; ++i) d += q[((size_t) t * NH + h) * HD + i] * h16(k[((size_t) c * NKV + kv) * HD + i]);
                s[(size_t) c] = d / std::sqrt((double) HD);
                m = std::max(m, s[(size_t) c]);
            }
            double l = 0;
            for (auto& x : s) l += (x = std::exp(x - m));
            for (int i = 0; i < HD; ++i) {
                double o = 0;
                for (int64_t c = 0; c < n; ++c) o += s[(size_t) c] * h16(v[((size_t) c * NKV + kv) * HD + i]);
                ref[((size_t) t * NH + h) * HD + i] = o / l;
            }
        }
    report("attn128 32 heads / 4 KV, 38..40 cells", host(dout, ref.size()), ref, 1e-4);
    for (float* p : {dq, dout}) cudaFree(p);
    cudaFree(kc);
    cudaFree(vc);
}

void check_sum() {
    const int nt = 4, K = 8, n = 2048;
    std::vector<std::vector<float>> rows((size_t) nt * K);
    std::vector<float*> drows;
    RowPtrs rp{};
    for (int r = 0; r < nt * K; ++r) {
        rows[(size_t) r] = rnd(n);
        drows.push_back(dev(rows[(size_t) r]));
        rp.p[r] = drows.back();
    }
    auto w = rnd((size_t) nt * K, 0.3f);
    float *dw = dev(w), *dout = dev(std::vector<float>((size_t) nt * n));
    weighted_sum_block(rp, dw, nt, K, n, dout, nullptr);
    std::vector<double> ref((size_t) nt * n, 0.0);
    for (int t = 0; t < nt; ++t)
        for (int k = 0; k < K; ++k)
            for (int i = 0; i < n; ++i) ref[(size_t) t * n + i] += (double) w[(size_t) t * K + k] * rows[(size_t) t * K + k][(size_t) i];
    report("weighted_sum_block 4 tokens x 8 experts", host(dout, ref.size()), ref, 1e-6);
    for (float* p : drows) cudaFree(p);
    cudaFree(dw);
    cudaFree(dout);
}

}  // namespace

int main() {
    check_attn();
    check_sum();
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::printf("cuda: %s  FAIL\n", cudaGetErrorString(e));
        ++failures;
    }
    std::printf("hyv3_ops_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
