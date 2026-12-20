// tests/kernels/exl3_gpu_parity_gateless.cpp - standalone GPU parity check for gateless squared_relu EXL3 experts
// against an FP64 CPU reference across 3.0/3.5/4.0 bpw and token batch/position invariance.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "exl3_reference.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

namespace k = basalt::kernels;
namespace cpu = basalt::kernels::cpu;

#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

std::string bpw(int k2) {
    char b[16];
    std::snprintf(b, sizeof(b), "%d.%d", k2 / 2, (k2 & 1) ? 5 : 0);
    return b;
}
void put_f16(uint8_t* p, float v) {
    const uint16_t h = __half_as_ushort(__float2half_rn(v));
    std::memcpy(p, &h, 2);
}
void fwht128_d(double* v) {
    for (int step = 1; step < 128; step <<= 1)
        for (int i = 0; i < 128; i += 2 * step)
            for (int j = 0; j < step; ++j) {
                const double a = v[i + j], b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
    constexpr double s = 1.0 / 11.313708498984760;
    for (int i = 0; i < 128; ++i) v[i] *= s;
}
std::vector<double> weight_d(const std::vector<float>& inner, const uint8_t* suh, const uint8_t* svh, int n_in, int n_out) {
    std::vector<double> w((size_t) n_out * n_in);
    std::vector<double> su(n_in), sv(n_out);
    for (int i = 0; i < n_in; ++i) { uint16_t h; std::memcpy(&h, suh + 2 * i, 2); su[i] = (double) __half2float(__ushort_as_half(h)); }
    for (int r = 0; r < n_out; ++r) { uint16_t h; std::memcpy(&h, svh + 2 * r, 2); sv[r] = (double) __half2float(__ushort_as_half(h)); }
    for (int r = 0; r < n_out; ++r)
        for (int i = 0; i < n_in; ++i) w[(size_t) r * n_in + i] = (double) inner[(size_t) r * n_in + i];
    for (int r = 0; r < n_out; ++r)
        for (int kb = 0; kb < n_in; kb += 128) fwht128_d(&w[(size_t) r * n_in + kb]);
    std::vector<double> col(128);
    for (int rb = 0; rb < n_out; rb += 128)
        for (int i = 0; i < n_in; ++i) {
            for (int j = 0; j < 128; ++j) col[j] = w[(size_t) (rb + j) * n_in + i];
            fwht128_d(col.data());
            for (int j = 0; j < 128; ++j) w[(size_t) (rb + j) * n_in + i] = col[j];
        }
    for (int r = 0; r < n_out; ++r)
        for (int i = 0; i < n_in; ++i) w[(size_t) r * n_in + i] *= sv[r] * su[i];
    return w;
}
constexpr double kRelTol = 1e-4;
constexpr double kMaxRelTol = 1e-3;
struct Err { double max_abs = 0, rel = 0, max_rel = 0; size_t nonfinite = 0; };
Err err_of(const std::vector<float>& a, const std::vector<double>& b) {
    Err e;
    double n = 0, d = 0;
    for (size_t i = 0; i < b.size(); ++i) d += std::fabs(b[i]);
    const double floor_ = 0.05 * d / (double) b.size() + 1e-30;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i])) { ++e.nonfinite; continue; }
        const double x = std::fabs((double) a[i] - b[i]);
        e.max_abs = std::max(e.max_abs, x);
        e.max_rel = std::max(e.max_rel, x / std::max(std::fabs(b[i]), floor_));
        n += x;
    }
    e.rel = n / (d + 1e-30);
    return e;
}
bool err_ok(const Err& e) { return e.nonfinite == 0 && e.rel < kRelTol && e.max_rel < kMaxRelTol; }
// Gateless squared-ReLU EXL3 (Mistral 5): 768 x 4096, cap = 16.0f for {6,6}, {7,7}, {8,8}, {7,6}.
// Verifies NativeExpertLayout == NativeFmt, exl3_expert_grouped + native_expert_grouped forwarding vs FP64,
// and exl3_dequant_gu_f16_multi + exl3_dequant_down_f16_multi within 0.52 ulp.
int gateless_relu2_gpu_check(cudaStream_t s) {
    constexpr int kG = 768, kF = 4096, kT = 3, kBat = 2;
    constexpr float kCap = 16.0f;
    int failures = 0;
    std::mt19937 rng(0x6a7e900u);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> su(0.02f, 0.08f), sv(0.8f, 2.0f);
    std::vector<float> x((size_t) kT * kG);
    for (float& v : x) v = nd(rng) * 3.0f;

    for (const auto& [gk, dk] : {std::pair<int, int>{6, 6}, {7, 7}, {8, 8}, {7, 6}}) {
        const int gtype = cpu::kExl3TypeBase + gk, dtype = cpu::kExl3TypeBase + dk;
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt(gtype, dtype, kG, kF, f, err)) {
            std::printf("gateless (%d,%d): native_fmt failed: %s\n", gk, dk, err.c_str());
            return 1;
        }
        cpu::native_fmt_gateless(f, kCap);
        k::NativeExpertLayout L = k::native_expert_layout(gtype, dtype, kG, kF);
        k::native_expert_gateless(L, kCap);
        if (L.up_off != f.up_off || L.down_off != f.down_off || L.bytes != f.bytes || L.relu2_cap != f.relu2_cap) {
            std::printf("gateless (%d,%d): NativeExpertLayout != NativeFmt\n", gk, dk);
            ++failures;
        }
        std::vector<std::vector<uint8_t>> blobs(kBat, std::vector<uint8_t>(f.bytes, 0));
        const size_t tr = f.bytes - f.tail;
        for (int b = 0; b < kBat; ++b) {
            for (size_t i = 0; i < tr; ++i) blobs[(size_t) b][i] = (uint8_t) rng();
            uint8_t* vec = blobs[(size_t) b].data() + tr;
            for (int i = 0; i < kG; ++i) put_f16(vec + 2 * i, ((rng() & 1) ? -1.f : 1.f) * su(rng));
            for (int i = 0; i < kF; ++i) put_f16(vec + 2 * (kG + i), ((rng() & 1) ? -1.f : 1.f) * sv(rng));
            uint8_t* vd = vec + 4 * (kG + kF);
            for (int i = 0; i < kF; ++i) put_f16(vd + 2 * i, ((rng() & 1) ? -1.f : 1.f) * su(rng));
            for (int i = 0; i < kG; ++i) put_f16(vd + 2 * (kF + i), ((rng() & 1) ? -1.f : 1.f) * sv(rng));
        }
        // Double reference for blob 0 over kT tokens.
        const uint8_t* vec0 = blobs[0].data() + tr;
        const uint8_t* vd0 = vec0 + 4 * (kG + kF);
        std::vector<float> u_in((size_t) kF * kG), d_in((size_t) kG * kF);
        cpu::exl3_dequant_inner(gtype, blobs[0].data() + f.up_off, kG, kF, u_in.data());
        cpu::exl3_dequant_inner(dtype, blobs[0].data() + f.down_off, kF, kG, d_in.data());
        std::vector<double> want((size_t) kT * kG);
        for (int t = 0; t < kT; ++t) {
            std::vector<double> xd(x.begin() + (size_t) t * kG, x.begin() + (size_t) (t + 1) * kG), uu((size_t) kF), hh((size_t) kF);
            exl3_reference::matrix_d(u_in, vec0, vec0 + 2 * kG, kG, kF, xd.data(), uu.data());
            for (int r = 0; r < kF; ++r) {
                const double v = std::max((double) kCap * std::tanh(uu[(size_t) r] / (double) kCap), 0.0);
                hh[(size_t) r] = v * v;
            }
            exl3_reference::matrix_d(d_in, vd0, vd0 + 2 * kF, kF, kG, hh.data(), want.data() + (size_t) t * kG);
        }

        // Device buffers.
        uint8_t* d_blobs[kBat] = {};
        float *d_x = nullptr, *d_out1 = nullptr, *d_out2 = nullptr;
        void* d_scr = nullptr;
        unsigned long long* d_ptr = nullptr;
        int32_t *d_start = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr;
        uint16_t *d_wu[kBat] = {}, *d_wd[kBat] = {};
        for (int b = 0; b < kBat; ++b) {
            CK(cudaMalloc(&d_blobs[b], f.bytes));
            CK(cudaMemcpy(d_blobs[b], blobs[(size_t) b].data(), f.bytes, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_wu[b], (size_t) kF * kG * 2));
            CK(cudaMalloc(&d_wd[b], (size_t) kG * kF * 2));
        }
        CK(cudaMalloc(&d_x, (size_t) kT * kG * 4));
        CK(cudaMalloc(&d_out1, (size_t) kT * kG * 4));
        CK(cudaMalloc(&d_out2, (size_t) kT * kG * 4));
        CK(cudaMalloc(&d_scr, k::exl3_expert_scratch_bytes(kT, kG, kF)));
        CK(cudaMalloc(&d_ptr, 8));
        CK(cudaMalloc(&d_start, 8));
        CK(cudaMalloc(&d_ng, 4));
        CK(cudaMalloc(&d_dst, kT * 4));
        CK(cudaMalloc(&d_tok, kT * 4));
        const unsigned long long h_ptr = (unsigned long long) d_blobs[0];
        const int32_t h_start[2] = {0, kT}, h_ng = 1, h_idx[kT] = {0, 1, 2};
        CK(cudaMemcpy(d_ptr, &h_ptr, 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_start, h_start, 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ng, &h_ng, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_dst, h_idx, sizeof h_idx, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tok, h_idx, sizeof h_idx, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(d_out1, 0, (size_t) kT * kG * 4));
        CK(cudaMemset(d_out2, 0, (size_t) kT * kG * 4));

        k::exl3_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, 1, kT, d_x, d_scr, d_out1, s, 0);
        k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, 1, kT, d_x, d_scr, d_out2, s, 0);
        std::vector<float> got1((size_t) kT * kG), got2((size_t) kT * kG);
        CK(cudaMemcpyAsync(got1.data(), d_out1, got1.size() * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(got2.data(), d_out2, got2.size() * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        const Err e = err_of(got1, want);
        const bool fwd_eq = std::memcmp(got1.data(), got2.data(), got1.size() * 4) == 0;
        const bool ok_grp = err_ok(e) && fwd_eq;
        if (!ok_grp) ++failures;

        // Multi-expert FP16 dequantizer check within 0.52 ulp.
        const void* bl[kBat] = {d_blobs[0], d_blobs[1]};
        k::exl3_dequant_gu_f16_multi(L, bl, d_wu, kBat, s);
        k::exl3_dequant_down_f16_multi(L, bl, d_wd, kBat, s);
        double max_ulp_u = 0, max_ulp_d = 0;
        size_t bad_u = 0, bad_d = 0, nf_u = 0, nf_d = 0;
        for (int b = 0; b < kBat; ++b) {
            std::vector<uint16_t> hu((size_t) kF * kG), hd((size_t) kG * kF);
            CK(cudaMemcpyAsync(hu.data(), d_wu[b], hu.size() * 2, cudaMemcpyDeviceToHost, s));
            CK(cudaMemcpyAsync(hd.data(), d_wd[b], hd.size() * 2, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
            const uint8_t* vb = blobs[(size_t) b].data() + tr;
            const uint8_t* vdb = vb + 4 * (kG + kF);
            std::vector<float> ui((size_t) kF * kG), di((size_t) kG * kF);
            cpu::exl3_dequant_inner(gtype, blobs[(size_t) b].data() + f.up_off, kG, kF, ui.data());
            cpu::exl3_dequant_inner(dtype, blobs[(size_t) b].data() + f.down_off, kF, kG, di.data());
            const std::vector<double> wu = weight_d(ui, vb, vb + 2 * kG, kG, kF);
            const std::vector<double> wd = weight_d(di, vdb, vdb + 2 * kF, kF, kG);
            auto check_ulp = [](const std::vector<uint16_t>& got, const std::vector<double>& ref,
                                double& worst, size_t& bad, size_t& nonfinite) {
                for (size_t i = 0; i < ref.size(); ++i) {
                    const double gv = (double) k::f32_from_f16(got[i]);
                    const double rv = ref[i];
                    if (!std::isfinite(gv)) { ++nonfinite; continue; }
                    const double d = std::fabs(gv - rv);
                    const double ulp = std::ldexp(1.0, std::max(-14, std::ilogb(std::fabs(rv) + 1e-30)) - 10);
                    if (d > 1e-7) worst = std::max(worst, d / ulp);
                    if (!(d <= 0.52 * ulp + 1e-7)) ++bad;
                }
            };
            check_ulp(hu, wu, max_ulp_u, bad_u, nf_u);
            check_ulp(hd, wd, max_ulp_d, bad_d, nf_d);
        }
        const bool ok_dq = bad_u == 0 && bad_d == 0 && nf_u == 0 && nf_d == 0;
        if (!ok_dq) ++failures;
        std::printf("gateless (%s/%s) 768x4096 cap=%.1f: grp rel %.3e max_rel %.3e fwd=%s | dq bad u=%zu d=%zu nf=%zu ulp u=%.3f d=%.3f %s\n",
                    bpw(gk).c_str(), bpw(dk).c_str(), kCap, e.rel, e.max_rel, fwd_eq ? "eq" : "DIFF",
                    bad_u, bad_d, nf_u + nf_d, max_ulp_u, max_ulp_d, (ok_grp && ok_dq) ? "ok" : "FAIL");
        for (int b = 0; b < kBat; ++b) { cudaFree(d_blobs[b]); cudaFree(d_wu[b]); cudaFree(d_wd[b]); }
        cudaFree(d_x); cudaFree(d_out1); cudaFree(d_out2); cudaFree(d_scr);
        cudaFree(d_ptr); cudaFree(d_start); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok);
    }
    return failures;
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("exl3_gpu_parity_gateless: no GPU\n");
        return 77;
    }
    cudaStream_t s = nullptr;
    CK(cudaStreamCreate(&s));
    const int fail = gateless_relu2_gpu_check(s);
    CK(cudaStreamDestroy(s));
    std::printf(fail ? "exl3_gpu_parity_gateless: %d failed\n" : "exl3_gpu_parity_gateless: all passed\n", fail);
    return fail ? 1 : 0;
}
