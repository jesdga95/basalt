// tests/models/qwen4exp/kernels/hc_fp8_mix_parity.cpp - the FP8 hyper-connection read (hc_fp8_mix_read) at its 2048-wide
// shape on random E4M3 copies: every token's outputs (R_out, mixed, inject_out) have the same bits at every window
// width 1..8 as in a window of its own, with the block output given as a row and as the routed experts' parts.  Prints
// a checksum of all outputs, so two builds compare by it.
//
//     build/hc_fp8_mix_parity
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace K = basalt::kernels;

namespace {
constexpr int H = 2048, S = 4, KT = H * S, R = 256, TM = 17, CK = 3;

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
    // Regression check: when device VRAM is too full for the reads' scratch, registration must return false cleanly
    // without aborting, leave the matrix unregistered, and clear the CUDA error state so callers can fall back.
    {
        const size_t scratch_b = (size_t) K::hc_fp8_mix_scratch_bytes();
        size_t free_b = 0, total_b = 0;
        std::vector<void*> held;
        if (scratch_b > 0 && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > scratch_b) {
            size_t rem = free_b - scratch_b / 2;
            size_t step = rem;
            while (rem >= (16ull << 20) && step >= (16ull << 20)) {
                const size_t ask = std::min(step, rem);
                void* p = nullptr;
                if (cudaMalloc(&p, ask) == cudaSuccess) {
                    held.push_back(p);
                    rem -= ask;
                } else {
                    (void) cudaGetLastError();
                    step = ask / 2;
                }
            }
            void* probe = nullptr;
            if (cudaMalloc(&probe, scratch_b) == cudaSuccess) {
                cudaFree(probe);   // WDDM/UMA can spill allocations to host memory; skip OOM assertion there
            } else {
                (void) cudaGetLastError();
                if (K::hc_fp8_mix_register(w_down, d_dc, d_ds) || K::hc_fp8_mix_has(w_down) ||
                    cudaGetLastError() != cudaSuccess) {
                    for (void* p : held) cudaFree(p);
                    std::printf("hc_fp8_mix_parity: OOM registration guard FAILED\n");
                    return 1;
                }
                std::printf("hc_fp8_mix_parity: OOM registration guard ok\n");
            }
            for (void* p : held) cudaFree(p);
        }
    }
    if (!K::hc_fp8_mix_register(w_down, d_dc, d_ds) || !K::hc_fp8_mix_register(w_up, d_uc, d_us)) {
        std::printf("hc_fp8_mix_parity: registration FAILED\n");
        return 1;
    }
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
    // Wide-window bitwise invariance (T = 81..256 vs T = 1): covers the wide down_small and grouped_up_wide paths.
    {
        constexpr int WM = 256;
        const int widths[] = {81, 110, 128, 160, 161, 224, 256};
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
        // Fused q8_1 output parity vs native_quantize_q8_1(mixed, ...) across grouped_up_kernel and grouped_up_wide_kernel.
        {
            constexpr size_t kXqRow = (size_t) (H / 32) * 36;
            const int qwidths[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 80, 81, 160, 256};
            uint8_t *d_xq = nullptr, *d_xq_ref = nullptr;
            cudaMalloc(&d_xq, (size_t) (WM + 1) * kXqRow);
            cudaMalloc(&d_xq_ref, (size_t) WM * kXqRow);
            cudaStream_t st = nullptr;
            cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
            std::vector<uint8_t> got_xq((size_t) (WM + 1) * kXqRow), ref_xq((size_t) WM * kXqRow);
            int qbad = 0;
            for (int W : qwidths) {
                cudaMemsetAsync(d_xq, 0x5a, (size_t) (W + 1) * kXqRow, st);
                cudaMemsetAsync(d_xq_ref, 0xa5, (size_t) W * kXqRow, st);
                K::HcFusedArgs a = wargs(W, 0, 2, true);
                a.xq = d_xq;
                if (!K::hc_fp8_mix_read(a, st)) {
                    std::printf("hc_fp8_mix_parity: xq T=%d refused\n", W);
                    std::exit(1);
                }
                K::native_quantize_q8_1(a.mixed, d_xq_ref, H, W, st);
                cudaStreamSynchronize(st);
                cudaMemcpy(got_xq.data(), d_xq, (size_t) (W + 1) * kXqRow, cudaMemcpyDeviceToHost);
                cudaMemcpy(ref_xq.data(), d_xq_ref, (size_t) W * kXqRow, cudaMemcpyDeviceToHost);
                if (std::memcmp(got_xq.data(), ref_xq.data(), (size_t) W * kXqRow) != 0) ++qbad;
                for (size_t i = (size_t) W * kXqRow; i < (size_t) (W + 1) * kXqRow; ++i)
                    if (got_xq[i] != 0x5a) { ++qbad; break; }
            }
            std::printf("hc_fp8_mix_parity: fused xq T=1..9,15..256 vs native_quantize_q8_1: %d mismatches (must be 0)\n", qbad);
            bad += qbad;
            // Simultaneous fused xq + tap_bf16 output parity across stream, encoded, and wide paths.
            {
                const int64_t tap_ld = 5 * H, tap_slot = 2;
                uint16_t* wTap = nullptr;
                cudaMalloc(&wTap, (size_t) WM * tap_ld * sizeof(uint16_t));
                std::vector<uint16_t> tap_host((size_t) WM * tap_ld);
                std::vector<float> tM((size_t) WM * H);
                int both_bad = 0;
                for (int W : qwidths) {
                    cudaMemsetAsync(d_xq, 0x5a, (size_t) (W + 1) * kXqRow, st);
                    cudaMemsetAsync(d_xq_ref, 0xa5, (size_t) W * kXqRow, st);
                    cudaMemsetAsync(wTap, 0xbe, (size_t) W * tap_ld * sizeof(uint16_t), st);
                    K::HcFusedArgs a = wargs(W, 0, 2, true);
                    a.xq = d_xq;
                    a.tap_bf16 = wTap + tap_slot * H;
                    a.tap_ld = tap_ld;
                    if (!K::hc_fp8_mix_read(a, st)) {
                        std::printf("hc_fp8_mix_parity: xq+tap_bf16 T=%d refused\n", W);
                        std::exit(1);
                    }
                    K::native_quantize_q8_1(a.mixed, d_xq_ref, H, W, st);
                    cudaStreamSynchronize(st);
                    cudaMemcpy(got_xq.data(), d_xq, (size_t) (W + 1) * kXqRow, cudaMemcpyDeviceToHost);
                    cudaMemcpy(ref_xq.data(), d_xq_ref, (size_t) W * kXqRow, cudaMemcpyDeviceToHost);
                    cudaMemcpy(tM.data(), a.mixed, (size_t) W * H * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(tap_host.data(), wTap, (size_t) W * tap_ld * sizeof(uint16_t), cudaMemcpyDeviceToHost);
                    if (std::memcmp(got_xq.data(), ref_xq.data(), (size_t) W * kXqRow) != 0) ++both_bad;
                    for (size_t i = (size_t) W * kXqRow; i < (size_t) (W + 1) * kXqRow; ++i)
                        if (got_xq[i] != 0x5a) { ++both_bad; break; }
                    for (int t = 0; t < W; ++t) {
                        const uint16_t* row = tap_host.data() + (size_t) t * tap_ld;
                        for (int d = 0; d < H; ++d)
                            both_bad += row[tap_slot * H + d] != bf16(tM[(size_t) t * H + d]);
                        for (int sl = 0; sl < 5; ++sl) {
                            if (sl == tap_slot) continue;
                            for (int d = 0; d < H; ++d) both_bad += row[sl * H + d] != 0xbebe;
                        }
                    }
                }
                std::printf("hc_fp8_mix_parity: simultaneous xq+tap_bf16: %d mismatches (must be 0)\n", both_bad);
                bad += both_bad;
                cudaFree(wTap);
            }
            cudaStreamDestroy(st);
            cudaFree(d_xq);
            cudaFree(d_xq_ref);
        }
        // Compact and full MMA tiles, including the 8/9 dispatch boundary and BF16 tap epilogue.
        const int mid_widths[] = {2, 7, 8, 9, 15, 16, 17, 32, 64, 80};
        const int64_t tap_ld = 5 * H, tap_slot = 2;
        uint16_t* wTap = nullptr;
        cudaMalloc(&wTap, (size_t) WM * tap_ld * sizeof(uint16_t));
        std::vector<uint16_t> tap_host((size_t) WM * tap_ld);
        int tbad = 0;
        for (int mode = 0; mode < 3; ++mode) {
            for (int inject = 0; inject < 2; ++inject) {
                cudaMemset(wRo, 0xaa, (size_t) WM * KT * 4);
                cudaMemset(wMix, 0xaa, (size_t) WM * H * 4);
                cudaMemset(wIo, 0xaa, (size_t) WM * S * 4);
                for (int t = 0; t < 80; ++t) {
                    if (!K::hc_fp8_mix_read(wargs(1, t, mode, inject != 0), nullptr)) {
                        std::printf("hc_fp8_mix_parity: mid T=1 refused\n");
                        std::exit(1);
                    }
                }
                cudaDeviceSynchronize();
                std::vector<float> rR((size_t) 80 * KT), rM((size_t) 80 * H), rI((size_t) 80 * S);
                cudaMemcpy(rR.data(), wRo, rR.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(rM.data(), wMix, rM.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(rI.data(), wIo, rI.size() * 4, cudaMemcpyDeviceToHost);
                std::vector<float> tR(rR.size()), tM(rM.size()), tI(rI.size());
                for (int W : mid_widths) {
                    cudaMemset(wRo, 0x55, (size_t) WM * KT * 4);
                    cudaMemset(wMix, 0x55, (size_t) WM * H * 4);
                    cudaMemset(wIo, 0x55, (size_t) WM * S * 4);
                    cudaMemset(wTap, 0xbe, (size_t) W * tap_ld * sizeof(uint16_t));
                    K::HcFusedArgs a = wargs(W, 0, mode, inject != 0);
                    a.tap_bf16 = wTap + tap_slot * H;
                    a.tap_ld = tap_ld;
                    if (!K::hc_fp8_mix_read(a, nullptr)) {
                        std::printf("hc_fp8_mix_parity: mid T=%d refused\n", W);
                        std::exit(1);
                    }
                    cudaDeviceSynchronize();
                    cudaMemcpy(tR.data(), wRo, (size_t) W * KT * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(tM.data(), wMix, (size_t) W * H * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(tI.data(), wIo, (size_t) W * S * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(tap_host.data(), wTap, (size_t) W * tap_ld * sizeof(uint16_t), cudaMemcpyDeviceToHost);
                    tbad += std::memcmp(tR.data(), rR.data(), (size_t) W * KT * 4) != 0;
                    tbad += std::memcmp(tM.data(), rM.data(), (size_t) W * H * 4) != 0;
                    if (inject) tbad += std::memcmp(tI.data(), rI.data(), (size_t) W * S * 4) != 0;
                    for (int t = 0; t < W; ++t) {
                        const uint16_t* row = tap_host.data() + (size_t) t * tap_ld;
                        for (int d = 0; d < H; ++d)
                            tbad += row[tap_slot * H + d] != bf16(tM[(size_t) t * H + d]);
                        for (int sl = 0; sl < 5; ++sl) {
                            if (sl == tap_slot) continue;
                            for (int d = 0; d < H; ++d) tbad += row[sl * H + d] != 0xbebe;
                        }
                    }
                }
            }
        }
        std::printf("hc_fp8_mix_parity: mid T=2..80 + tap_bf16: %d mismatches (must be 0)\n", tbad);
        bad += tbad;
        cudaFree(wTap);
        for (float* p : {wR, wB, wP, wC, wS, wI, wRo, wMix, wIo}) cudaFree(p);
    }
    return bad == 0 ? 0 : 1;
}
