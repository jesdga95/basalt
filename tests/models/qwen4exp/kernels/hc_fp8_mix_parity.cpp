// tests/models/qwen4exp/kernels/hc_fp8_mix_parity.cpp - the FP8 hyper-connection read (hc_fp8_mix_read) at its 2048-wide
// shape on random E4M3 copies: every token's outputs (R_out, mixed, inject_out) have the same bits at every window
// width 1..8 as in a window of its own, with the block output given as a row and as the routed experts' parts.  Prints
// a checksum of all outputs, so two builds compare by it.
//
//     build/hc_fp8_mix_parity
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace K = basalt::kernels;

namespace {
constexpr int H = 2048, S = 4, KT = H * S, R = 256, TM = 8, CK = 3;

template <class V>
V* upload(const std::vector<V>& v) {
    V* d = nullptr;
    cudaMalloc(&d, v.size() * sizeof(V));
    cudaMemcpy(d, v.data(), v.size() * sizeof(V), cudaMemcpyHostToDevice);
    return d;
}

uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

struct Out {
    std::vector<float> r, mixed, inj;
};
}  // namespace

int main() {
    std::mt19937 rng(7u);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto codes = [&](size_t n) {
        std::vector<uint8_t> c(n);
        for (auto& b : c) b = (uint8_t) (rng() & 0x7f) % 0x78 | ((rng() & 1) << 7);   // finite E4M3 codes
        return c;
    };
    auto scales = [&](size_t n) {
        std::vector<uint16_t> s(n);
        for (auto& v : s) v = bf16(0.002f + 0.001f * (rng() % 8));
        return s;
    };
    auto floats = [&](size_t n, float sd) {
        std::vector<float> v(n);
        for (auto& x : v) x = nd(rng) * sd;
        return v;
    };
    const std::vector<uint8_t> dc = codes((size_t) R * KT), uc = codes((size_t) KT * R);
    const std::vector<uint16_t> ds = scales(R), us = scales(KT);
    uint8_t *d_dc = upload(dc), *d_uc = upload(uc);
    uint16_t *d_ds = upload(ds), *d_us = upload(us);
    // the registry keys copies by the BF16 matrices' addresses: two distinct tokens
    uint16_t *w_down = nullptr, *w_up = nullptr;
    cudaMalloc(&w_down, 256);
    cudaMalloc(&w_up, 256);
    K::hc_fp8_mix_register(w_down, d_dc, d_ds);
    K::hc_fp8_mix_register(w_up, d_uc, d_us);
    std::vector<uint16_t> wi((size_t) S * KT);
    for (auto& v : wi) v = bf16(nd(rng) * 0.02f);
    const std::vector<float> Rin = floats((size_t) TM * KT, 1.f), bo = floats((size_t) TM * H, 1.f),
                             parts = floats((size_t) TM * CK * H, 1.f), cw = floats((size_t) TM * CK, 0.5f),
                             sh = floats((size_t) TM * H, 1.f), inj = floats((size_t) TM * S, 1.f);
    std::vector<float> gain(KT);
    for (auto& g : gain) g = 1.f + nd(rng) * 0.1f;
    float *d_R = upload(Rin), *d_bo = upload(bo), *d_parts = upload(parts), *d_cw = upload(cw), *d_sh = upload(sh),
          *d_inj = upload(inj), *d_gain = upload(gain);
    uint16_t* d_wi = upload(wi);
    float *d_Ro = nullptr, *d_mixed = nullptr, *d_io = nullptr;
    cudaMalloc(&d_Ro, (size_t) TM * KT * 4);
    cudaMalloc(&d_mixed, (size_t) TM * H * 4);
    cudaMalloc(&d_io, (size_t) TM * S * 4);

    auto run = [&](int T, int mode, bool inject) {
        K::HcFusedArgs a;
        a.T = T;
        a.n_embd = H;
        a.R = d_R;
        a.R_out = d_Ro;
        a.apply = mode != 0;
        a.bo_prev = mode == 1 ? d_bo : nullptr;
        a.c_parts = mode == 2 ? d_parts : nullptr;
        a.c_w = mode == 2 ? d_cw : nullptr;
        a.c_shared = mode == 2 ? d_sh : nullptr;
        a.c_k = mode == 2 ? CK : 0;
        a.inj_prev = mode != 0 ? d_inj : nullptr;
        a.w_norm = d_gain;
        a.w_down = w_down;
        a.w_up = w_up;
        a.w_inject = inject ? d_wi : nullptr;
        a.inject_out = inject ? d_io : nullptr;
        a.mixed = d_mixed;
        cudaMemset(d_Ro, 0, (size_t) TM * KT * 4);
        cudaMemset(d_mixed, 0, (size_t) TM * H * 4);
        cudaMemset(d_io, 0, (size_t) TM * S * 4);
        if (!K::hc_fp8_mix_read(a, nullptr)) {
            std::printf("hc_fp8_mix_parity: no copy\n");
            std::exit(1);
        }
        cudaDeviceSynchronize();
        Out o;
        o.r.resize((size_t) TM * KT);
        o.mixed.resize((size_t) TM * H);
        o.inj.resize((size_t) TM * S);
        cudaMemcpy(o.r.data(), d_Ro, o.r.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(o.mixed.data(), d_mixed, o.mixed.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(o.inj.data(), d_io, o.inj.size() * 4, cudaMemcpyDeviceToHost);
        return o;
    };
    uint64_t sum = 1469598103934665603ull;
    auto mix = [&](const std::vector<float>& v, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            uint32_t u;
            std::memcpy(&u, &v[i], 4);
            sum = (sum ^ u) * 1099511628211ull;
        }
    };
    int bad = 0;
    for (int mode = 0; mode < 3; ++mode)
        for (int inject = 0; inject < 2; ++inject) {
            const Out wide = run(TM, mode, inject != 0);
            for (int T = 1; T <= TM; ++T) {
                const Out o = run(T, mode, inject != 0);
                mix(o.r, (size_t) T * KT);
                mix(o.mixed, (size_t) T * H);
                if (inject) mix(o.inj, (size_t) T * S);
                for (int t = 0; t < T; ++t) {
                    bad += std::memcmp(&o.r[(size_t) t * KT], &wide.r[(size_t) t * KT], KT * 4) != 0;
                    bad += std::memcmp(&o.mixed[(size_t) t * H], &wide.mixed[(size_t) t * H], H * 4) != 0;
                    if (inject) bad += std::memcmp(&o.inj[(size_t) t * S], &wide.inj[(size_t) t * S], S * 4) != 0;
                }
            }
        }
    std::printf("hc_fp8_mix_parity: %d window/token mismatches (must be 0), checksum %016llx\n", bad,
                (unsigned long long) sum);
    // Wide-window bitwise invariance (T = 80..256 vs T = 1): covers the wide down_small and grouped_up_wide paths.
    {
        constexpr int WM = 256;
        const int widths[] = {80, 81, 110, 127, 128, 129, 160, 161, 224, 256};
        const std::vector<float> wRin = floats((size_t) WM * KT, 1.f), wbo = floats((size_t) WM * H, 1.f),
                                 wparts = floats((size_t) WM * CK * H, 1.f), wcw = floats((size_t) WM * CK, 0.5f),
                                 wsh = floats((size_t) WM * H, 1.f), winj = floats((size_t) WM * S, 1.f);
        float *wR = upload(wRin), *wB = upload(wbo), *wP = upload(wparts), *wC = upload(wcw), *wS = upload(wsh),
              *wI = upload(winj);
        float *wRo = nullptr, *wMix = nullptr, *wIo = nullptr;
        cudaMalloc(&wRo, (size_t) WM * KT * 4);
        cudaMalloc(&wMix, (size_t) WM * H * 4);
        cudaMalloc(&wIo, (size_t) WM * S * 4);
        auto wargs = [&](int T, int off, int mode, bool inject) {
            K::HcFusedArgs a;
            a.T = T; a.n_embd = H;
            a.R = wR + (size_t) off * KT; a.R_out = wRo + (size_t) off * KT;
            a.apply = mode != 0;
            a.bo_prev = mode == 1 ? wB + (size_t) off * H : nullptr;
            a.c_parts = mode == 2 ? wP + (size_t) off * CK * H : nullptr;
            a.c_w = mode == 2 ? wC + (size_t) off * CK : nullptr;
            a.c_shared = mode == 2 ? wS + (size_t) off * H : nullptr;
            a.c_k = mode == 2 ? CK : 0;
            a.inj_prev = mode != 0 ? wI + (size_t) off * S : nullptr;
            a.w_norm = d_gain; a.w_down = w_down; a.w_up = w_up;
            a.w_inject = inject ? d_wi : nullptr; a.inject_out = inject ? wIo + (size_t) off * S : nullptr;
            a.mixed = wMix + (size_t) off * H;
            return a;
        };
        int wbad = 0;
        for (int mode = 0; mode < 3; ++mode) {
            for (int inject = 0; inject < 2; ++inject) {
                cudaMemset(wRo, 0xaa, (size_t) WM * KT * 4);
                cudaMemset(wMix, 0xaa, (size_t) WM * H * 4);
                cudaMemset(wIo, 0xaa, (size_t) WM * S * 4);
                for (int t = 0; t < WM; ++t) {
                    if (!K::hc_fp8_mix_read(wargs(1, t, mode, inject != 0), nullptr)) {
                        std::printf("hc_fp8_mix_parity: wide T=1 refused\n");
                        std::exit(1);
                    }
                }
                cudaDeviceSynchronize();
                std::vector<float> rR((size_t) WM * KT), rM((size_t) WM * H), rI((size_t) WM * S);
                cudaMemcpy(rR.data(), wRo, rR.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(rM.data(), wMix, rM.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(rI.data(), wIo, rI.size() * 4, cudaMemcpyDeviceToHost);
                std::vector<float> tR(rR.size()), tM(rM.size()), tI(rI.size());
                for (int W : widths) {
                    cudaMemset(wRo, 0x55, (size_t) WM * KT * 4);
                    cudaMemset(wMix, 0x55, (size_t) WM * H * 4);
                    cudaMemset(wIo, 0x55, (size_t) WM * S * 4);
                    if (!K::hc_fp8_mix_read(wargs(W, 0, mode, inject != 0), nullptr)) {
                        std::printf("hc_fp8_mix_parity: wide T=%d refused\n", W);
                        std::exit(1);
                    }
                    cudaDeviceSynchronize();
                    cudaMemcpy(tR.data(), wRo, (size_t) W * KT * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(tM.data(), wMix, (size_t) W * H * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(tI.data(), wIo, (size_t) W * S * 4, cudaMemcpyDeviceToHost);
                    wbad += std::memcmp(tR.data(), rR.data(), (size_t) W * KT * 4) != 0;
                    wbad += std::memcmp(tM.data(), rM.data(), (size_t) W * H * 4) != 0;
                    if (inject) wbad += std::memcmp(tI.data(), rI.data(), (size_t) W * S * 4) != 0;
                }
            }
        }
        std::printf("hc_fp8_mix_parity: wide T=81..256 vs T=1: %d mismatches (must be 0)\n", wbad);
        bad += wbad;
        for (float* p : {wR, wB, wP, wC, wS, wI, wRo, wMix, wIo}) cudaFree(p);
    }
    return bad == 0 ? 0 : 1;
}
