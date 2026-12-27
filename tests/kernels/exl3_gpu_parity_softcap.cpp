// tests/kernels/exl3_gpu_parity_softcap.cpp - SiTU-GLU softcap parity check for EXL3/STQ grouped & v8_grouped dispatch.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "exl3_reference.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cpu = basalt::kernels::cpu;
namespace k = basalt::kernels;
using namespace exl3_reference;

namespace {
#define CK(x) do { if ((x) != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(cudaGetLastError())); std::exit(1); } } while (0)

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
bool err_ok(const Err& e) { return e.nonfinite == 0 && e.rel < 1e-4 && e.max_rel < 1e-3; }
inline int pair_type(int n) { return cpu::kStqPairTypeBase + (n - cpu::kStqPairMinN) / 2; }
inline std::string pair_lab(int n) {
    char b[24];
    std::snprintf(b, sizeof b, "PAIR1 n%d", n);
    return b;
}
bool fmt_pair_of(int n, cpu::NativeFmt& f, int dn = 0) {
    std::string err;
    if (dn == 0) dn = n;
    if (!cpu::native_fmt(pair_type(n), pair_type(dn), H, FF, f, err)) {
        std::printf("%s: %s\n", pair_lab(n).c_str(), err.c_str());
        return false;
    }
    return true;
}
}  // namespace

// Verify SiTU-GLU softcap (ERNIE-5.5: gate_softcap=4.0, up_softcap=25.0) across grouped & v8_grouped dispatch
int pair_v8_softcap_check(cudaStream_t s) {
    constexpr int kG = 8, kT = 6;
    constexpr int kGuN[kG] = {24, 26, 40, 42, 44, 50, 56, 64};
    constexpr int kDnN[kG] = {26, 24, 42, 40, 56, 44, 64, 50};
    constexpr float kGateCap = 4.0f, kUpCap = 25.0f;
    std::mt19937 rng(777);
    std::vector<float> x_hi;
    inputs(x_hi, kT, rng);
    for (float& v : x_hi) v *= 6.0f;
    const size_t vec_bytes = cpu::exl3_vec_bytes(H, FF);

    std::vector<cpu::NativeFmt> fmts(kG);
    std::vector<k::NativeExpertLayout> lays(kG);
    std::vector<std::vector<uint8_t>> h_blobs(kG);
    std::vector<uint8_t*> d_blobs(kG, nullptr);
    for (int g = 0; g < kG; ++g) {
        if (!fmt_pair_of(kGuN[g], fmts[g], kDnN[g])) return 1;
        lays[g] = k::exl3_expert_layout(fmts[g].gu_type, fmts[g].d_type, H, FF);
        h_blobs[g].resize(fmts[g].bytes);
        random_blob(fmts[g], h_blobs[g].data(), rng);
        CK(cudaMalloc(&d_blobs[g], fmts[g].bytes));
        CK(cudaMemcpy(d_blobs[g], h_blobs[g].data(), fmts[g].bytes, cudaMemcpyHostToDevice));
    }
    const std::vector<std::vector<int>> g_toks = {
        {0, 2}, {1}, {0, 1, 2, 3, 4, 5}, {2, 4, 5},
        {0, 1, 2, 3, 4}, {3, 5}, {0, 1, 2, 3}, {4}
    };
    int kE = 0;
    for (const auto& v : g_toks) kE += (int) v.size();
    std::vector<unsigned long long> ptr(kG);
    std::vector<int32_t> start(kG + 1), dst(kE), tok(kE);
    std::vector<uint32_t> vec_off(kG), dn_off(kG);
    int ne = 0;
    for (int g = 0; g < kG; ++g) {
        ptr[g] = (unsigned long long) d_blobs[g];
        start[g] = ne;
        vec_off[g] = (uint32_t) (lays[g].bytes - vec_bytes);
        dn_off[g] = (uint32_t) lays[g].down_off;
        for (int t : g_toks[g]) {
            dst[ne] = kE - 1 - ne;
            tok[ne] = t;
            ++ne;
        }
    }
    start[kG] = ne;

    float *d_x = nullptr, *d_out_ref = nullptr, *d_out_v8 = nullptr;
    void* d_scr = nullptr;
    unsigned long long* d_ptr = nullptr;
    int32_t *d_start = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr, *d_gui = nullptr, *d_di = nullptr;
    uint32_t *d_vo = nullptr, *d_do = nullptr;
    CK(cudaMalloc(&d_x, (size_t) kT * H * 4));
    CK(cudaMalloc(&d_out_ref, (size_t) kE * H * 4));
    CK(cudaMalloc(&d_out_v8, (size_t) kE * H * 4));
    CK(cudaMalloc(&d_scr, k::exl3_expert_scratch_bytes(kE, H, FF)));
    CK(cudaMalloc(&d_ptr, kG * sizeof(unsigned long long)));
    CK(cudaMalloc(&d_start, (kG + 1) * 4));
    CK(cudaMalloc(&d_ng, 4));
    CK(cudaMalloc(&d_dst, kE * 4));
    CK(cudaMalloc(&d_tok, kE * 4));
    CK(cudaMalloc(&d_vo, kG * 4));
    CK(cudaMalloc(&d_do, kG * 4));
    CK(cudaMalloc(&d_gui, kG * 4));
    CK(cudaMalloc(&d_di, kG * 4));
    CK(cudaMemcpy(d_x, x_hi.data(), (size_t) kT * H * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(d_out_ref, 0, (size_t) kE * H * 4));
    CK(cudaMemset(d_out_v8, 0, (size_t) kE * H * 4));

    for (int g = 0; g < kG; ++g) {
        const int cnt = start[g + 1] - start[g];
        const int32_t st1[2] = {0, cnt}, ng1 = 1;
        CK(cudaMemcpy(d_ptr, &ptr[g], sizeof(unsigned long long), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_start, st1, 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ng, &ng1, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_dst, dst.data() + start[g], (size_t) cnt * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tok, tok.data() + start[g], (size_t) cnt * 4, cudaMemcpyHostToDevice));
        k::exl3_expert_grouped(lays[g], d_ptr, d_start, d_ng, d_dst, d_tok, 1, cnt, d_x, d_scr, d_out_ref, s, 1,
                               0.f, kGateCap, kUpCap);
    }

    std::vector<int32_t> gu_idx, d_idx;
    std::vector<k::Exl3RateBucket> gu_b, d_b;
    bool gdone[kG] = {}, ddone[kG] = {};
    for (int g0 = 0; g0 < kG; ++g0) {
        if (!gdone[g0]) {
            const int off = (int) gu_idx.size();
            for (int g = g0; g < kG; ++g)
                if (!gdone[g] && fmts[g].gu_type == fmts[g0].gu_type) { gdone[g] = true; gu_idx.push_back(g); }
            gu_b.push_back({fmts[g0].gu_type, off, (int) gu_idx.size() - off, lays[g0].up_off});
        }
        if (!ddone[g0]) {
            const int off = (int) d_idx.size();
            for (int g = g0; g < kG; ++g)
                if (!ddone[g] && fmts[g].d_type == fmts[g0].d_type) { ddone[g] = true; d_idx.push_back(g); }
            d_b.push_back({fmts[g0].d_type, off, (int) d_idx.size() - off, 0});
        }
    }
    const int32_t ng_all = kG;
    CK(cudaMemcpy(d_ptr, ptr.data(), kG * sizeof(unsigned long long), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_start, start.data(), (kG + 1) * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ng, &ng_all, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dst, dst.data(), kE * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, tok.data(), kE * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vo, vec_off.data(), kG * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_do, dn_off.data(), kG * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gui, gu_idx.data(), kG * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_di, d_idx.data(), kG * 4, cudaMemcpyHostToDevice));
    k::exl3_expert_grouped_v8(H, FF, d_ptr, d_start, d_ng, d_dst, d_tok, d_vo, d_do, d_gui, gu_b.data(), (int) gu_b.size(),
                              d_di, d_b.data(), (int) d_b.size(), kE, d_x, d_scr, d_out_v8, s, 0.f, kGateCap, kUpCap);
    std::vector<float> h_sc_ref((size_t) kE * H), h_sc_v8((size_t) kE * H);
    CK(cudaMemcpyAsync(h_sc_ref.data(), d_out_ref, h_sc_ref.size() * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaMemcpyAsync(h_sc_v8.data(), d_out_v8, h_sc_v8.size() * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));

    // Double reference for entry 0 of group 0 (checks SiTU-GLU formula directly on GPU)
    std::vector<float> g0_w((size_t) H * FF), u0_w((size_t) H * FF), d0_w((size_t) H * FF);
    cpu::stq_dequant_inner(fmts[0].gu_type, h_blobs[0].data(), H, FF, g0_w.data());
    cpu::stq_dequant_inner(fmts[0].gu_type, h_blobs[0].data() + fmts[0].up_off, H, FF, u0_w.data());
    cpu::stq_dequant_inner(fmts[0].d_type, h_blobs[0].data() + fmts[0].down_off, FF, H, d0_w.data());
    const uint8_t* v0 = h_blobs[0].data() + fmts[0].bytes - fmts[0].tail;
    std::vector<double> xd(x_hi.begin() + (size_t) tok[0] * H, x_hi.begin() + (size_t) (tok[0] + 1) * H),
        gg((size_t) FF), uu((size_t) FF), hh((size_t) FF), want0((size_t) H);
    matrix_d(g0_w, v0, v0 + 2 * H, H, FF, xd.data(), gg.data());
    matrix_d(u0_w, v0 + 2 * (H + FF), v0 + 2 * (2 * H + FF), H, FF, xd.data(), uu.data());
    for (int r = 0; r < FF; ++r) {
        const double gv = gg[(size_t) r], uv = uu[(size_t) r];
        hh[(size_t) r] = ((double) kGateCap * std::tanh(gv / (double) kGateCap)) / (1.0 + std::exp(-gv)) *
                         ((double) kUpCap * std::tanh(uv / (double) kUpCap));
    }
    matrix_d(d0_w, v0 + 4 * (H + FF), v0 + 4 * (H + FF) + 2 * FF, FF, H, hh.data(), want0.data());
    std::vector<float> got0(h_sc_v8.begin() + (size_t) dst[0] * H, h_sc_v8.begin() + (size_t) (dst[0] + 1) * H);
    const Err sc_err = err_of(got0, want0);
    const bool sc_exact = std::memcmp(h_sc_ref.data(), h_sc_v8.data(), h_sc_ref.size() * 4) == 0;
    const bool sc_ok = sc_exact && err_ok(sc_err);
    std::printf("PAIR1 v8 SiTU-GLU (%.0f/%.0f) vs separate & fp64: %s, rel %.3e element rel %.3e %s\n",
                kGateCap, kUpCap, sc_exact ? "BIT-EXACT" : "DIFFER", sc_err.rel, sc_err.max_rel, sc_ok ? "ok" : "FAIL");

    for (auto* p : d_blobs) cudaFree(p);
    cudaFree(d_x); cudaFree(d_out_ref); cudaFree(d_out_v8); cudaFree(d_scr);
    cudaFree(d_ptr); cudaFree(d_start); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok);
    cudaFree(d_vo); cudaFree(d_do); cudaFree(d_gui); cudaFree(d_di);
    return sc_ok ? 0 : 1;
}
