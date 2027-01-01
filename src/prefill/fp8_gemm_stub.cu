// src/prefill/fp8_gemm_stub.cu - sm_110 (Thor iGPU main) stand-in for fp8_gemm.cu: the
// block-scaled MMA FP8 tensor-core path is Blackwell-only. This host-side version keeps the
// same contracts (E4M3 codes, fp32 row scales, fp32 accumulation) so FP8-dense packs still
// run, just slowly. Q4_K / MMQ packs never call it.
#include "basalt/prefill/fp8_gemm.hpp"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <limits>
#include <cmath>
#include <cstring>
#include <vector>

namespace basalt::prefill::fp8 {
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

// Round-to-nearest-even float -> E4M3 code (saturating at 448).
uint8_t f32_to_e4m3(float f) {
    if (std::isnan(f)) return 0x7F;
    const bool neg = std::signbit(f);
    const float a = std::fabs(f);
    if (a >= 448.0f) return (uint8_t) (neg ? 0xFE : 0x7E);
    if (a < std::ldexp(1.0f, -9)) return (uint8_t) (neg ? 0x80 : 0x00);
    // Find the binade: E4M3 has 3 mantissa bits.
    int e = 0;
    float m = a;
    while (m >= 2.0f) { m *= 0.5f; ++e; }
    while (m < 1.0f) { m *= 2.0f; --e; }
    int code;
    if (e < -6) {
        // Subnormal: value = mant/8 * 2^-6, mant in [0, 7]; round mantissa*8*2^-6.
        float scaled = a / std::ldexp(1.0f, -9);  // units of 2^-9
        int mant = (int) std::nearbyint(scaled);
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

void h2d(void* dst, const void* src, size_t n) {
    cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice);
}
void d2h(void* dst, const void* src, size_t n) {
    cudaMemcpy(dst, src, n, cudaMemcpyDeviceToHost);
}

void quantize_rows(const float* x, int64_t rows, int64_t cols, int64_t ld, uint8_t* act, float* scales) {
    for (int64_t r = 0; r < rows; ++r) {
        float amax = 0.0f;
        for (int64_t c = 0; c < cols; ++c) amax = std::max(amax, std::fabs(x[(size_t) r * ld + c]));
        const float scale = amax / 448.0f;
        scales[r] = scale;
        uint8_t* row = act + (size_t) r * cols;
        for (int64_t c = 0; c < cols; ++c) row[c] = f32_to_e4m3(scale > 0.0f ? x[(size_t) r * ld + c] / scale : 0.0f);
    }
}

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) {
    const size_t off = ((size_t) rows * (size_t) cols + 15) & ~(size_t) 15;
    return off + (size_t) rows * sizeof(float) + 16;
}

float* act_scales(void* act, int64_t rows, int64_t cols) {
    return reinterpret_cast<float*>((uint8_t*) act + (((size_t) rows * (size_t) cols + 15) & ~(size_t) 15));
}

void quantize(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    (void) stream;
    std::vector<float> hx((size_t) rows * ld);
    d2h(hx.data(), x, hx.size() * sizeof(float));
    std::vector<uint8_t> codes((size_t) rows * cols);
    std::vector<float> scales((size_t) rows);
    quantize_rows(hx.data(), rows, cols, ld, codes.data(), scales.data());
    h2d(act, codes.data(), codes.size());
    h2d(act_scales(act, rows, cols), scales.data(), scales.size() * sizeof(float));
}

void rms_norm_quantize(const float* x, const float* w, float eps, int64_t rows, int64_t cols, void* act, float* xn,
                       void* stream) {
    (void) stream;
    std::vector<float> hx((size_t) rows * cols), hw((size_t) cols);
    d2h(hx.data(), x, hx.size() * sizeof(float));
    d2h(hw.data(), w, hw.size() * sizeof(float));
    std::vector<float> normed(hx.size());
    for (int64_t r = 0; r < rows; ++r) {
        float ss = 0.0f;
        for (int64_t c = 0; c < cols; ++c) ss += hx[(size_t) r * cols + c] * hx[(size_t) r * cols + c];
        const float inv = 1.0f / std::sqrt(ss / (float) cols + eps);
        for (int64_t c = 0; c < cols; ++c) normed[(size_t) r * cols + c] = hx[(size_t) r * cols + c] * inv * hw[c];
    }
    if (xn) h2d(xn, normed.data(), normed.size() * sizeof(float));
    std::vector<uint8_t> codes((size_t) rows * cols);
    std::vector<float> scales((size_t) rows);
    quantize_rows(normed.data(), rows, cols, cols, codes.data(), scales.data());
    h2d(act, codes.data(), codes.size());
    h2d(act_scales(act, rows, cols), scales.data(), scales.size() * sizeof(float));
}

void rms_norm_quantize(const uint16_t* x, const float* w, float eps, int64_t rows, int64_t cols, void* act,
                       uint16_t* xn, void* stream) {
    (void) stream;
    std::vector<uint16_t> hx((size_t) rows * cols), hw((size_t) cols);
    d2h(hx.data(), x, hx.size() * sizeof(uint16_t));
    d2h(hw.data(), w, hw.size() * sizeof(float));
    std::vector<float> normed(hx.size());
    auto bf16_to_f = [](uint16_t b) { uint32_t u = (uint32_t) b << 16; float f; std::memcpy(&f, &u, 4); return f; };
    for (int64_t r = 0; r < rows; ++r) {
        float ss = 0.0f;
        for (int64_t c = 0; c < cols; ++c) {
            const float v = bf16_to_f(hx[(size_t) r * cols + c]);
            ss += v * v;
        }
        const float inv = 1.0f / std::sqrt(ss / (float) cols + eps);
        for (int64_t c = 0; c < cols; ++c) normed[(size_t) r * cols + c] = bf16_to_f(hx[(size_t) r * cols + c]) * inv * hw[c];
    }
    if (xn) {
        std::vector<uint16_t> out(hx.size());
        for (size_t i = 0; i < out.size(); ++i) { uint32_t u; std::memcpy(&u, &normed[i], 4); out[i] = (uint16_t) (u >> 16); }
        h2d(xn, out.data(), out.size() * sizeof(uint16_t));
    }
    std::vector<uint8_t> codes((size_t) rows * cols);
    std::vector<float> scales((size_t) rows);
    quantize_rows(normed.data(), rows, cols, cols, codes.data(), scales.data());
    h2d(act, codes.data(), codes.size());
    h2d(act_scales(act, rows, cols), scales.data(), scales.size() * sizeof(float));
}

namespace {

void gemm_one(const uint8_t* w, int64_t w_rows, int64_t w_cols, const float* w_scale, const uint8_t* act_codes,
              const float* act_scales_, int64_t rows, void* dst, int64_t ld_dst, Epilogue epi) {
    float ws = 1.0f;
    if (w_scale) d2h(&ws, w_scale, sizeof(float));
    std::vector<uint8_t> hw((size_t) w_rows * w_cols);
    d2h(hw.data(), w, hw.size());
    std::vector<uint8_t> ha(act_codes, act_codes + (size_t) rows * w_cols);
    std::vector<float> hs((size_t) rows);
    d2h(hs.data(), act_scales_, hs.size() * sizeof(float));
    std::vector<float> hdst((size_t) rows * ld_dst, 0.0f);
    const bool bf16 = epi == Epilogue::StoreBf16 || epi == Epilogue::AddBf16;
    if (bf16 && (epi == Epilogue::AddBf16)) {
        std::vector<uint16_t> cur((size_t) rows * ld_dst);
        d2h(cur.data(), dst, cur.size() * sizeof(uint16_t));
        for (size_t i = 0; i < cur.size(); ++i) { uint32_t u = (uint32_t) cur[i] << 16; float f; std::memcpy(&f, &u, 4); hdst[i] = f; }
    }
    for (int64_t t = 0; t < rows; ++t)
        for (int64_t r = 0; r < w_rows; ++r) {
            float acc = 0.0f;
            for (int64_t k = 0; k < w_cols; ++k)
                acc += e4m3_value(hw[(size_t) r * w_cols + k]) * e4m3_value(ha[(size_t) t * w_cols + k]);
            hdst[(size_t) t * ld_dst + r] += ws * hs[t] * acc;
        }
    if (bf16) {
        std::vector<uint16_t> out((size_t) rows * ld_dst);
        for (size_t i = 0; i < out.size(); ++i) { uint32_t u; std::memcpy(&u, &hdst[i], 4); out[i] = (uint16_t) (u >> 16); }
        h2d(dst, out.data(), out.size() * sizeof(uint16_t));
    } else {
        h2d(dst, hdst.data(), hdst.size() * sizeof(float));
    }
}

}  // namespace

void gemm(const uint8_t* w, int64_t w_rows, int64_t w_cols, const float* w_scale, const void* act, int64_t rows,
          void* dst, int64_t ld_dst, Epilogue epi, void* stream) {
    (void) stream;
    const auto* codes = reinterpret_cast<const uint8_t*>(act);
    gemm_one(w, w_rows, w_cols, w_scale, codes, act_scales(const_cast<void*>(act), rows, w_cols), rows, dst, ld_dst, epi);
}

void gemm_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t rows, Epilogue epi,
                    void* stream) {
    (void) stream;
    const auto* codes = reinterpret_cast<const uint8_t*>(act);
    for (int i = 0; i < nseg; ++i)
        gemm_one(seg[i].w, seg[i].rows, w_cols, seg[i].w_scale, codes,
                 act_scales(const_cast<void*>(act), rows, w_cols), rows, seg[i].dst, seg[i].ld_dst, epi);
}

}  // namespace basalt::prefill::fp8
