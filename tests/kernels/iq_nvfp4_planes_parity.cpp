// tests/kernels/iq_nvfp4_planes_parity.cpp - the Muse Glimmer raw-GGUF prompt path's fused conversion
// (iq_amax_scale + iq_dequant_nvfp4_planes: Q4_K, Q5_K, IQ3_XXS, IQ3_S -> NVFP4_PLANES) and its products on the FP4
// tensor cores (fp4_dense::product), against the validated dequantizer and an FP16 cuBLAS GEMM.
//
//     iq_nvfp4_planes_parity            the checks (a ctest; needs the GPU)
//     iq_nvfp4_planes_parity --bench    the checks, then the 52-layer pack's projection mix at chunk 1024 (fast timings)
//
// (1) iq_amax_scale's tensor scale is the dequantized matrix's amax / (6 * 448); every plane code byte and scale byte
//     equals the host's rounding of the same dequantizer values (the exact bits of the encoder, not a tolerance).
// (2) product() on the converted planes against an FP16 cuBLAS GEMM of the raw weights: tokens 1, 7, 17, 175, 256, 512,
//     768, 1024, all outputs finite, canaries around the output untouched, and the relative L2 error reported (W4A4
//     weights + activations; a gross-error guard).
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/prefill/fp4_dense.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;
namespace nvfp4p = basalt::kernels::nvfp4p;
namespace fp4d = basalt::prefill::fp4_dense;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

template<typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}

const char* name_of(int t) {
    switch (t) {
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 18: return "IQ3_XXS";
        case 21: return "IQ3_S";
        default: return "?";
    }
}

int block_bytes_of(int t) {
    switch (t) {
        case 12: return 144;
        case 13: return 176;
        case 18: return 98;
        case 21: return 110;
        default: return 0;
    }
}

std::vector<uint8_t> random_rows(int t, int64_t rows, int64_t n, std::mt19937& rng) {
    const size_t rb = k::iq_row_bytes(t, n), bs = k::iq_row_bytes(t, 256);
    std::vector<uint8_t> w((size_t) rows * rb);
    std::uniform_int_distribution<int> byte(0, 255), ex(2, 8), man(0, 1023), sgn(0, 3);
    for (auto& b : w) b = (uint8_t) byte(rng);
    for (size_t o = 0; o < w.size(); o += bs) {
        if (t == 12 || t == 13) {
            for (int j = 0; j < 2; ++j) {
                const uint16_t h = (uint16_t) ((sgn(rng) == 0 ? 0x8000 : 0) | ((2 + byte(rng) % 4) << 10) | man(rng));
                std::memcpy(&w[o + 2 * j], &h, 2);
            }
        } else {
            const uint16_t h = (uint16_t) ((sgn(rng) == 0 ? 0x8000 : 0) | (ex(rng) << 10) | man(rng));
            std::memcpy(&w[o], &h, 2);
        }
    }
    return w;
}

std::vector<float> random_x(size_t n, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(n);
    for (auto& v : x) v = nd(rng);
    return x;
}

// UE4M3 (non-negative, e4m3 satfinite as the encoder writes it) to float.
float e4m3_dec(uint8_t b) {
    const int e = (b >> 3) & 0xF, m = b & 7;
    if (e == 0) return (float) m * (1.0f / 512.0f);
    return (float) (8 + m) * std::ldexp(1.0f, e - 10);
}

uint32_t e2m1_code(float x) {
    const float a = std::fabs(x);
    const uint32_t c = a <= 0.25f ? 0 : a < 0.75f ? 1 : a <= 1.25f ? 2 : a < 1.75f ? 3 : a <= 2.5f ? 4 : a < 3.5f ? 5 :
                       a <= 5.0f ? 6 : 7;
    return c | (x < 0.0f && c ? 8u : 0u);
}

float e2m1_val(uint32_t c) {
    static const float v[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    return (c & 8u ? -1.f : 1.f) * v[c & 7u];
}

float time_ms(cudaStream_t s, int it, const std::function<void()>& fn) {
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    fn();
    ck(cudaStreamSynchronize(s), "warm");
    ck(cudaEventRecord(e0, s), "rec");
    for (int i = 0; i < it; ++i) fn();
    ck(cudaEventRecord(e1, s), "rec");
    ck(cudaEventSynchronize(e1), "sync");
    float ms = 0;
    ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return ms / it;
}

// (1) exact plane bytes and (2) product against FP16 cuBLAS for one format.
void check_format(int ty, cudaStream_t st, std::mt19937& rng, cublasHandle_t blas) {
    constexpr int64_t rows = 256, K = 1024;
    auto raw = random_rows(ty, rows, K, rng);
    uint8_t* dw = dalloc<uint8_t>(raw.size());
    ck(cudaMemcpy(dw, raw.data(), raw.size(), cudaMemcpyHostToDevice), "raw H2D");
    const size_t planes_bytes = nvfp4p::bytes(rows, K);

    float* dscale = dalloc<float>(1);
    k::iq_amax_scale(ty, dw, rows, K, dscale, st);
    ck(cudaStreamSynchronize(st), "amax");
    float gs = 0;
    ck(cudaMemcpy(&gs, dscale, 4, cudaMemcpyDeviceToHost), "scale");
    float* dwf = dalloc<float>((size_t) rows * K);
    k::iq_dequant_f32(ty, dw, rows * K, dwf, st);
    ck(cudaStreamSynchronize(st), "dequant f32");
    std::vector<float> wf((size_t) rows * K);
    ck(cudaMemcpy(wf.data(), dwf, wf.size() * 4, cudaMemcpyDeviceToHost), "wf");
    float amax = 0;
    int bad_f32 = 0;
    for (float v : wf) {
        bad_f32 += !std::isfinite(v);
        amax = std::max(amax, std::fabs(v));
    }
    const float gs_ref = amax > 0 ? amax / (6.0f * 448.0f) : 1.0f;
    const bool scale_ok = bad_f32 == 0 && std::fabs(gs - gs_ref) <= 1e-6f * std::max(1.0f, std::fabs(gs_ref));

    uint8_t* dplanes = dalloc<uint8_t>(planes_bytes);
    // canaries around the plane buffer
    constexpr size_t kGuards = 64;
    uint8_t* dwrap = dalloc<uint8_t>(planes_bytes + 2 * kGuards);
    std::vector<uint8_t> pat(kGuards * 2);
    for (size_t i = 0; i < pat.size(); ++i) pat[i] = (uint8_t) (i * 37 + 11);
    ck(cudaMemcpy(dwrap, pat.data(), kGuards, cudaMemcpyHostToDevice), "guard pre");
    ck(cudaMemcpy(dwrap + kGuards + planes_bytes, pat.data() + kGuards, kGuards, cudaMemcpyHostToDevice), "guard post");
    k::iq_dequant_nvfp4_planes(ty, dw, rows, K, dscale, dwrap + kGuards, st);
    ck(cudaStreamSynchronize(st), "planes");
    std::vector<uint8_t> wrap(planes_bytes + 2 * kGuards);
    ck(cudaMemcpy(wrap.data(), dwrap, wrap.size(), cudaMemcpyDeviceToHost), "planes D2H");
    bool guards_ok = std::memcmp(wrap.data(), pat.data(), kGuards) == 0 &&
                     std::memcmp(wrap.data() + kGuards + planes_bytes, pat.data() + kGuards, kGuards) == 0;
    const uint8_t* planes = wrap.data() + kGuards;
    ck(cudaMemcpy(dplanes, planes, planes_bytes, cudaMemcpyHostToDevice), "planes H2D");

    // exact expected bytes: the host's rounding of the dequantizer's values with the same tensor scale
    int bad_codes = 0, bad_scales = 0;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t g = 0; g < K / 16; ++g) {
            float m = 0;
            for (int j = 0; j < 16; ++j) m = std::max(m, std::fabs(wf[(size_t) r * K + g * 16 + j]));
            const uint8_t sb = __nv_cvt_float_to_fp8(m / (6.0f * gs), __NV_SATFINITE, __NV_E4M3);
            const float sd = e4m3_dec(sb);
            const float inv = sd > 0 ? 1.0f / (sd * gs) : 0.0f;
            uint8_t want[8];
            std::memset(want, 0, sizeof want);
            for (int j = 0; j < 16; ++j) {
                const uint32_t c = e2m1_code(wf[(size_t) r * K + g * 16 + j] * inv);
                want[j / 2] |= (uint8_t) ((j & 1) ? (c << 4) : c);
            }
            bad_codes += std::memcmp(want, planes + r * (K / 2) + g * 8, 8) != 0;
            bad_scales += planes[nvfp4p::scale_offset(rows, K) + nvfp4p::scale_index(r, g, K)] != sb;
        }
    }

    // reconstructed weight quality (planes -> bf16 times the tensor scale) against the exact dequantizer values
    uint16_t* dbf = dalloc<uint16_t>((size_t) rows * K);
    nvfp4p::to_bf16(dplanes, rows, K, dbf, st);
    ck(cudaStreamSynchronize(st), "to_bf16");
    std::vector<uint16_t> bf((size_t) rows * K);
    ck(cudaMemcpy(bf.data(), dbf, bf.size() * 2, cudaMemcpyDeviceToHost), "bf D2H");
    double e2 = 0, ref2 = 0;
    int nonfinite_planes = 0;
    for (size_t i = 0; i < bf.size(); ++i) {
        // bf16 to float: upper 16 bits
        const uint32_t u = (uint32_t) bf[i] << 16;
        float v;
        std::memcpy(&v, &u, 4);
        nonfinite_planes += !std::isfinite(v);
        const double diff = (double) v * gs - wf[i];
        e2 += diff * diff;
        ref2 += (double) wf[i] * wf[i];
    }
    const double planes_rel = std::sqrt(e2 / (ref2 + 1e-30));

    // product against FP16 cuBLAS on the raw weights
    uint16_t* w16 = dalloc<uint16_t>((size_t) rows * K);
    k::iq_dequant_f16(ty, dw, rows * K, w16, st);
    constexpr int kMaxTok = 1024;
    auto xh = random_x((size_t) kMaxTok * K, rng);
    std::vector<uint16_t> x16(xh.size());
    for (size_t i = 0; i < xh.size(); ++i) x16[i] = k::f16_from_f32(xh[i]);
    uint16_t* dx16 = dalloc<uint16_t>(x16.size());
    ck(cudaMemcpy(dx16, x16.data(), x16.size() * 2, cudaMemcpyHostToDevice), "x16");
    float* dx = dalloc<float>(xh.size());
    ck(cudaMemcpy(dx, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice), "x f32");
    cublasHandle_t h = blas;
    cublasSetStream(h, st);
    cudaStreamSynchronize(st);

    const float alpha = 1.0f, beta = 0.0f;
    float* dref = dalloc<float>((size_t) kMaxTok * rows);
    cublasStatus_t ce = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) rows, kMaxTok, (int) K, &alpha, w16, CUDA_R_16F,
                                     (int) K, dx16, CUDA_R_16F, (int) K, &beta, dref, CUDA_R_32F, (int) rows,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (ce != CUBLAS_STATUS_SUCCESS) {
        std::printf("%s: cuBLAS FP16 reference failed (%d)\n", name_of(ty), (int) ce);
        ++g_fail;
        return;
    }
    ck(cudaStreamSynchronize(st), "cublas ref");
    std::vector<float> ref((size_t) kMaxTok * rows);
    ck(cudaMemcpy(ref.data(), dref, ref.size() * 4, cudaMemcpyDeviceToHost), "ref D2H");

    constexpr int kGuardF = 32;
    float* dwrap_out = dalloc<float>((size_t) kMaxTok * rows + 2 * kGuardF);
    void* dact = dalloc<uint8_t>(fp4d::act_bytes(kMaxTok, K));
    float* dgs = dalloc<float>(kMaxTok);
    const uint32_t poison = 0xDEADBEEFu;
    std::vector<float> canary(2 * kGuardF);
    for (auto& c : canary) std::memcpy(&c, &poison, 4);
    const int tokens[] = {1, 7, 17, 175, 256, 512, 768, 1024};
    double worst_rel = 0;
    bool all_finite = true, all_guards = true;
    std::printf("%s M=%lld K=%lld: gs=%.6g scale_%s planes_rel_l2=%.5g codes_diff=%d scales_diff=%d nonfinite=%d\n",
                name_of(ty), (long long) rows, (long long) K, gs, scale_ok ? "ok" : "BAD", planes_rel, bad_codes,
                bad_scales, nonfinite_planes);
    for (int tok : tokens) {
        ck(cudaMemcpy(dwrap_out, canary.data(), kGuardF * 4, cudaMemcpyHostToDevice), "canary pre");
        ck(cudaMemcpy(dwrap_out + kGuardF + (size_t) tok * rows, canary.data() + kGuardF, kGuardF * 4,
                      cudaMemcpyHostToDevice), "canary post");
        float* out = dwrap_out + kGuardF;
        fp4d::quantize(dx, tok, K, K, dact, dgs, st);
        fp4d::product(dplanes, dscale, rows, K, dact, dgs, tok, out, rows, false, st);
        ck(cudaStreamSynchronize(st), "product");
        std::vector<float> got((size_t) tok * rows);
        ck(cudaMemcpy(got.data(), out, got.size() * 4, cudaMemcpyDeviceToHost), "out D2H");
        std::vector<float> g0(kGuardF), g1(kGuardF);
        ck(cudaMemcpy(g0.data(), dwrap_out, kGuardF * 4, cudaMemcpyDeviceToHost), "canary0");
        ck(cudaMemcpy(g1.data(), dwrap_out + kGuardF + (size_t) tok * rows, kGuardF * 4, cudaMemcpyDeviceToHost), "canary1");
        bool guard = std::memcmp(g0.data(), canary.data(), kGuardF * 4) == 0 &&
                     std::memcmp(g1.data(), canary.data() + kGuardF, kGuardF * 4) == 0;
        all_guards &= guard;
        double oe = 0, orr = 0;
        int nf = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            nf += !std::isfinite(got[i]);
            const double d = (double) got[i] - ref[i];
            oe += d * d;
            orr += (double) ref[i] * ref[i];
        }
        all_finite &= nf == 0;
        const double rel = std::sqrt(oe / (orr + 1e-30));
        worst_rel = std::max(worst_rel, rel);
        std::printf("  tokens=%4d rel_l2=%.5g nonfinite=%d guard_%s\n", tok, rel, nf, guard ? "ok" : "TOUCHED");
    }
    // A random single token can wander (the encoder rounds each 16-value group of that one vector by itself); the
    // multi-token rows settle near sqrt(weight_rel^2 + act_rel^2) ~ 0.13-0.14 on normal data.  Gross-error guard:
    const bool ok = scale_ok && guards_ok && bad_codes == 0 && bad_scales == 0 && nonfinite_planes == 0 &&
                    all_finite && all_guards && worst_rel < 0.25;
    std::printf("%s: %s (worst rel_l2 %.5g over tokens 1..1024)\n", name_of(ty), ok ? "PASS" : "FAIL", worst_rel);
    if (!ok) ++g_fail;
    cudaFree(dwrap_out);
    cudaFree(dref);
    cudaFree(dgs);
    cudaFree(dact);
    cudaFree(dx);
    cudaFree(dx16);
    cudaFree(w16);
    cudaFree(dbf);
    cudaFree(dwrap);
    cudaFree(dplanes);
    cudaFree(dwf);
    cudaFree(dscale);
    cudaFree(dw);
}

// ------------------------------------------------------------------------------------------------ --bench
// The 52-layer pack's projection geometry and type mix (spill_test's probe of
// Muse-Glimmer-1.5-30B-UD-IQ3_M-DFlash2.basalt): rows x K and how many of the 52 layers are Q4_K / Q5_K / IQ3_XXS /
// IQ3_S for each.  Synthetic blocks of those types at those shapes, chunk 1024 tokens.
struct Proj {
    const char* name;
    int64_t rows, K;
    int count[4];   // Q4_K, Q5_K, IQ3_XXS, IQ3_S
};

const Proj kProjs[] = {
    {"attn_q", 4096, 6656, {48, 4, 0, 0}},
    {"attn_gate", 4096, 6656, {0, 0, 40, 12}},
    {"attn_k", 256, 6656, {48, 4, 0, 0}},
    {"attn_v", 256, 6656, {48, 4, 0, 0}},
    {"attn_o", 6656, 4096, {20, 12, 0, 20}},
    {"ffn_gate", 19968, 6656, {12, 0, 8, 32}},
    {"ffn_up", 19968, 6656, {12, 0, 8, 32}},
    {"ffn_down", 6656, 19968, {20, 0, 0, 32}},
};

void fill_raw(int ty, int64_t rows, int64_t K, uint32_t seed, std::vector<uint8_t>& w) {
    const size_t n = (size_t) rows * K / 256 * block_bytes_of(ty);
    w.resize(n);
    uint32_t s = seed | 1u;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        w[i] = (uint8_t) (s >> 24);
    }
    const size_t bs = (size_t) block_bytes_of(ty);
    for (size_t o = 0; o < n; o += bs) {
        if (ty == 12 || ty == 13) {
            const uint16_t h = (uint16_t) ((2 + (s >> 28) % 4) << 10 | ((s >> 8) & 1023));
            std::memcpy(&w[o], &h, 2);
            const uint16_t m = (uint16_t) ((2 + (s >> 24) % 4) << 10 | ((s >> 12) & 1023));
            std::memcpy(&w[o + 2], &m, 2);
        } else {
            const uint16_t h = (uint16_t) ((2 + (s >> 28) % 4) << 10 | ((s >> 8) & 1023));
            std::memcpy(&w[o], &h, 2);
        }
        s = s * 1664525u + 1013904223u;
    }
}

void bench(cudaStream_t st) {
    constexpr int kTok = 1024;
    int64_t max_raw = 0, max_planes = 0, max_rows = 0, max_K = 0;
    for (const auto& p : kProjs) {
        const int types[4] = {12, 13, 18, 21};
        for (int i = 0; i < 4; ++i)
            if (p.count[i] > 0) max_raw = std::max(max_raw, p.rows * p.K / 256 * (int64_t) block_bytes_of(types[i]));
        max_planes = std::max(max_planes, (int64_t) nvfp4p::bytes(p.rows, p.K));
        max_rows = std::max(max_rows, p.rows);
        max_K = std::max(max_K, p.K);
    }
    uint8_t* raw_dev = dalloc<uint8_t>((size_t) max_raw);
    uint8_t* planes_dev = dalloc<uint8_t>((size_t) max_planes);
    float* out_dev = dalloc<float>((size_t) kTok * max_rows);
    float* x_dev = dalloc<float>((size_t) kTok * max_K);
    uint8_t* act_dev = dalloc<uint8_t>(fp4d::act_bytes(kTok, max_K));
    float* gs_acc = dalloc<float>(kTok);
    float* wscale = dalloc<float>(1);
    std::vector<float> xh((size_t) kTok * max_K);
    uint32_t s = 7;
    for (auto& v : xh) {
        s = s * 1664525u + 1013904223u;
        v = ((int32_t) (s >> 8) / 8388608.0f - 1.0f) * 2.0f;
    }
    ck(cudaMemcpy(x_dev, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice), "bench x");
    std::vector<uint8_t> raw;

    double total_deq = 0, total_gemm = 0;
    double total_raw_bytes = 0, total_plane_bytes = 0;
    int total_mats = 0;
    std::printf("\n--bench: chunk %d tokens, projection mix of the 52-layer pack (synthetic blocks; per projection)\n", kTok);
    for (const auto& p : kProjs) {
        const int types[4] = {12, 13, 18, 21};
        bool act_ready = false;
        for (int ti = 0; ti < 4; ++ti) {
            const int cnt = p.count[ti];
            if (cnt == 0) continue;
            const int ty = types[ti];
            fill_raw(ty, p.rows, p.K, (uint32_t) (ty * 131 + p.rows + p.K), raw);
            ck(cudaMemcpy(raw_dev, raw.data(), raw.size(), cudaMemcpyHostToDevice), "bench raw H2D");
            k::iq_amax_scale(ty, raw_dev, p.rows, p.K, wscale, st);
            k::iq_dequant_nvfp4_planes(ty, raw_dev, p.rows, p.K, wscale, planes_dev, st);
            k::iq_dequant_nvfp4_planes(ty, raw_dev, p.rows, p.K, wscale, planes_dev, st);
            if (!act_ready) {
                fp4d::quantize(x_dev, kTok, p.K, p.K, act_dev, gs_acc, st);
                act_ready = true;
            }
            ck(cudaStreamSynchronize(st), "bench setup");
            const int it = p.rows >= 6656 ? 12 : 24;
            const float dq = time_ms(st, it, [&] {
                k::iq_dequant_nvfp4_planes(ty, raw_dev, p.rows, p.K, wscale, planes_dev, st);
            });
            const float gm = time_ms(st, it, [&] {
                fp4d::product(planes_dev, wscale, p.rows, p.K, act_dev, gs_acc, kTok, out_dev, p.rows, false, st);
            });
            const double pb = (double) p.rows * p.K / 64.0 * 36.0;
            std::printf("%-9s %-7s %5lldx%-5lld x%-2d  deq_ms=%.4f (%.0f GB/s raw)  gemm_ms=%.4f (%.0f tok/s)  plane=%.2f MiB\n",
                        p.name, name_of(ty), (long long) p.rows, (long long) p.K, cnt, dq,
                        (double) raw.size() / (dq * 1e6), gm, kTok / (gm * 1e-3), pb / (1024.0 * 1024.0));
            total_deq += dq * cnt;
            total_gemm += gm * cnt;
            total_raw_bytes += (double) raw.size() * cnt;
            total_plane_bytes += pb * cnt;
            total_mats += cnt;
        }
    }
    const double total = total_deq + total_gemm;
    const double proj_tps = kTok / (total * 1e-3);
    const double model_est = kTok / ((total + 52.0 + 25.0) * 1e-3);
    std::printf("\nweighted over %d projections (chunk %d): dequant=%.2f ms (%.1f GB raw -> %.1f GB planes), "
                "fp4_gemm=%.2f ms, total=%.2f ms\n", total_mats, kTok, total_deq, total_raw_bytes / 1e9,
                total_plane_bytes / 1e9, total_gemm, total);
    std::printf("equivalent projection throughput=%.0f tok/s; with attention ~52 ms + norm/SwiGLU ~25 ms per chunk: "
                "%-6.0f tok/s\n", proj_tps, model_est);
    cudaFree(wscale);
    cudaFree(gs_acc);
    cudaFree(act_dev);
    cudaFree(x_dev);
    cudaFree(out_dev);
    cudaFree(planes_dev);
    cudaFree(raw_dev);
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const bool do_bench = argc > 1 && std::string(argv[1]) == "--bench";
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    cublasHandle_t blas = nullptr;
    if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cublasCreate failed\n");
        return 2;
    }
    cublasSetStream(blas, st);
    std::mt19937 rng(20261220);
    for (int ty : {12, 13, 18, 21}) check_format(ty, st, rng, blas);
    if (do_bench) bench(st);
    std::printf("iq_nvfp4_planes_parity: %d failures\n", g_fail);
    cublasDestroy(blas);
    cudaStreamDestroy(st);
    return g_fail ? 1 : 0;
}
