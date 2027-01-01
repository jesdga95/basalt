// src/kernels/cuda/fp8_gemm_stub.cu - sm_110 (Thor iGPU main) stand-in for fp8_gemm.cu:
// the row-scaled E4M3 W8A8 GEMM uses block-scaled MMA + TMA, Blackwell only. Host-side
// version with the same contracts (codes * row scales, fp32 accumulation). FP8-dense and
// shared-expert FP8 paths run slowly; Q4_K / MMQ packs never call it.
#include "basalt/kernels/fp8_gemm.hpp"

#include <cuda_runtime.h>
#include <cmath>
#include <cstring>
#include <vector>

namespace basalt::kernels {

// Present only so the kernel-stack checker sees a kernel in this library; never launched.
__global__ void fp8_stub_dummy_kernel() {}

namespace {

float e4m3_value(uint8_t c) {
    const bool neg = c & 0x80;
    const int exp = (c >> 3) & 0xF;
    const int mant = c & 7;
    if (exp == 15 && mant == 7) return std::numeric_limits<float>::quiet_NaN();
    float v;
    if (exp == 0) v = (mant / 8.0f) * std::ldexp(1.0f, -6);
    else v = (1.0f + mant / 8.0f) * std::ldexp(1.0f, exp - 7);
    return neg ? -v : v;
}

uint8_t f32_to_e4m3(float f) {
    if (std::isnan(f)) return 0x7F;
    const bool neg = std::signbit(f);
    const float a = std::fabs(f);
    if (a >= 448.0f) return (uint8_t) (neg ? 0xFE : 0x7E);
    if (a < std::ldexp(1.0f, -9)) return (uint8_t) (neg ? 0x80 : 0x00);
    int e = 0;
    float m = a;
    while (m >= 2.0f) { m *= 0.5f; ++e; }
    while (m < 1.0f) { m *= 2.0f; --e; }
    int code;
    if (e < -6) {
        int mant = (int) std::nearbyint(a / std::ldexp(1.0f, -9));
        if (mant >= 8) return (uint8_t) (neg ? 0x81 : 0x01);
        code = mant;
    } else {
        int mant = (int) std::nearbyint((m - 1.0f) * 8.0f);
        if (mant >= 8) { mant = 0; ++e; }
        if (e > 8) return (uint8_t) (neg ? 0xFE : 0x7E);
        code = ((e + 7) << 3) | mant;
    }
    return (uint8_t) (code | (neg ? 0x80 : 0));
}

float bf16_to_f(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t f_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) (u >> 16);
}

void quantize_rows(const float* x, int k, int tokens, std::uint8_t* codes, float* scales) {
    for (int t = 0; t < tokens; ++t) {
        float amax = 0.0f;
        for (int j = 0; j < k; ++j) amax = std::max(amax, std::fabs(x[(size_t) t * k + j]));
        const float scale = amax / 448.0f;
        scales[t] = scale;
        for (int j = 0; j < k; ++j)
            codes[(size_t) t * k + j] = f32_to_e4m3(scale > 0.0f ? x[(size_t) t * k + j] / scale : 0.0f);
    }
}

// y[token][row] in fp32 host buffer, from device-resident Fp8A8Gemm.
std::vector<float> gemm_f32_host(const Fp8A8Gemm& g) {
    std::vector<std::uint8_t> hx((size_t) g.tokens * g.k), hw((size_t) g.rows * g.k);
    std::vector<float> hxs((size_t) g.tokens);
    std::vector<std::uint16_t> hws((size_t) g.rows);
    cudaMemcpy(hx.data(), g.x, hx.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(hw.data(), g.w, hw.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(hxs.data(), g.x_scales, hxs.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(hws.data(), g.w_scales, hws.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost);
    std::vector<float> y((size_t) g.tokens * g.rows, 0.0f);
    for (int t = 0; t < g.tokens; ++t)
        for (int r = 0; r < g.rows; ++r) {
            float acc = 0.0f;
            for (int j = 0; j < g.k; ++j)
                acc += e4m3_value(hx[(size_t) t * g.k + j]) * e4m3_value(hw[(size_t) r * g.k + j]);
            y[(size_t) t * g.rows + r] = hxs[t] * bf16_to_f(hws[r]) * acc;
        }
    return y;
}

}  // namespace

void fp8_a8_quantize_bf16(const std::uint16_t* x, int k, int tokens, std::uint8_t* codes, float* scales, void* stream) {
    (void) stream;
    std::vector<std::uint16_t> hx((size_t) tokens * k);
    cudaMemcpy(hx.data(), x, hx.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost);
    std::vector<float> xf(hx.size());
    for (size_t i = 0; i < hx.size(); ++i) xf[i] = bf16_to_f(hx[i]);
    std::vector<std::uint8_t> hc((size_t) tokens * k);
    std::vector<float> hs((size_t) tokens);
    quantize_rows(xf.data(), k, tokens, hc.data(), hs.data());
    cudaMemcpy(codes, hc.data(), hc.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(scales, hs.data(), hs.size() * sizeof(float), cudaMemcpyHostToDevice);
}

void fp8_a8_quantize_f32(const float* x, int k, int tokens, std::uint8_t* codes, float* scales, void* stream) {
    (void) stream;
    std::vector<float> hx((size_t) tokens * k);
    cudaMemcpy(hx.data(), x, hx.size() * sizeof(float), cudaMemcpyDeviceToHost);
    std::vector<std::uint8_t> hc((size_t) tokens * k);
    std::vector<float> hs((size_t) tokens);
    quantize_rows(hx.data(), k, tokens, hc.data(), hs.data());
    cudaMemcpy(codes, hc.data(), hc.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(scales, hs.data(), hs.size() * sizeof(float), cudaMemcpyHostToDevice);
}

void fp8_a8_gemm_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream) {
    (void) stream;
    const auto fy = gemm_f32_host(g);
    std::vector<std::uint16_t> out(fy.size());
    for (size_t i = 0; i < fy.size(); ++i) out[i] = f_to_bf16(fy[i]);
    cudaMemcpy(y, out.data(), out.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice);
}

void fp8_a8_gemm_f32(const Fp8A8Gemm& g, float* y, void* stream) {
    (void) stream;
    const auto fy = gemm_f32_host(g);
    cudaMemcpy(y, fy.data(), fy.size() * sizeof(float), cudaMemcpyHostToDevice);
}

void fp8_a8_swiglu_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream) {
    (void) stream;
    const int width = g.rows / 2;
    const auto fy = gemm_f32_host(g);  // [tokens][2*width]: gate rows then up rows
    std::vector<std::uint16_t> out((size_t) g.tokens * width);
    for (int t = 0; t < g.tokens; ++t)
        for (int j = 0; j < width; ++j) {
            const float gate = fy[(size_t) t * g.rows + j];
            const float up = fy[(size_t) t * g.rows + width + j];
            const float silu = gate / (1.0f + std::exp(-gate));
            out[(size_t) t * width + j] = f_to_bf16(silu * up);
        }
    cudaMemcpy(y, out.data(), out.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice);
}

void fp8_a8_shared_down_f32(const Fp8A8Gemm& g, const float* beta, const float* routed, float* y, void* stream) {
    (void) stream;
    const auto prod = gemm_f32_host(g);
    std::vector<float> hb((size_t) g.tokens);
    cudaMemcpy(hb.data(), beta, hb.size() * sizeof(float), cudaMemcpyDeviceToHost);
    std::vector<float> out(prod.size(), 0.0f);
    if (routed) cudaMemcpy(out.data(), routed, out.size() * sizeof(float), cudaMemcpyDeviceToHost);
    for (int t = 0; t < g.tokens; ++t)
        for (int r = 0; r < g.rows; ++r) out[(size_t) t * g.rows + r] += hb[t] * prod[(size_t) t * g.rows + r];
    cudaMemcpy(y, out.data(), out.size() * sizeof(float), cudaMemcpyHostToDevice);
}

}  // namespace basalt::kernels
