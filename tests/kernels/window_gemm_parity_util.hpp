// tests/kernels/window_gemm_parity_util.hpp - window_gemm_parity's helpers: the decoders of the stored formats, the
// matrices it makes in each format, the shapes and the activations, and the double reference they are checked against.
#pragma once

#include "basalt/core/loader.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <random>
#include <string>
#include <vector>

namespace wg = basalt::kernels::wgemm;
namespace np = basalt::kernels::nvfp4p;

namespace {

std::mt19937 rng(7);
int fails = 0;
constexpr int R = wg::kRows;

float e4m3(uint8_t b) {
    __nv_fp8_e4m3 v;
    std::memcpy(&v, &b, 1);
    return (float) v;
}
float e2m1(unsigned n) {
    static const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return (n & 8) ? -mag[n & 7] : mag[n & 7];
}
float bf16f(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t bf16_of(float v) { return __bfloat16_as_ushort(__float2bfloat16_rn(v)); }
template <class T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    cudaMalloc(&d, h.size() * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaDeviceSynchronize();
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

std::vector<float> bf16_rows(const void* act, size_t n) {
    const auto h = down((const uint16_t*) act, n);
    std::vector<float> f(n);
    for (size_t i = 0; i < n; ++i) f[i] = bf16f(h[i]);
    return f;
}

// a matrix's bytes and its values as the reference reads them
struct Mat {
    wg::Format fmt;
    int64_t rows, K;
    std::vector<uint8_t> bytes;
    float value(int64_t r, int64_t k) const {
        if (fmt == wg::Format::F8) return e4m3(bytes[(size_t) r * K + k]);
        if (fmt == wg::Format::Bf16) return bf16f((uint16_t) (bytes[((size_t) r * K + k) * 2] | (bytes[((size_t) r * K + k) * 2 + 1] << 8)));
        const uint8_t code = bytes[(size_t) r * (K / 2) + k / 2];
        const uint8_t sc = bytes[np::scale_offset(rows, K) + (size_t) np::scale_index(r, k / 16, K)];
        return e2m1((k & 1) ? code >> 4 : code & 15) * e4m3(sc);
    }
};
Mat make_mat(wg::Format fmt, int64_t rows, int64_t K) {
    Mat m{fmt, rows, K, {}};
    if (fmt == wg::Format::Bf16) {
        std::normal_distribution<float> nd;
        m.bytes.resize((size_t) rows * K * 2);
        for (size_t i = 0; i < (size_t) rows * K; ++i) {
            const uint16_t b = bf16_of(0.05f * nd(rng));
            m.bytes[2 * i] = (uint8_t) b;
            m.bytes[2 * i + 1] = (uint8_t) (b >> 8);
        }
    } else if (fmt == wg::Format::F8) {
        m.bytes.resize((size_t) rows * K);
        for (auto& b : m.bytes) {
            b = (uint8_t) rng();
            if ((b & 0x7f) == 0x7f) b = 0;   // no NaN
        }
    } else {
        m.bytes.resize(np::bytes(rows, K));
        const size_t so = np::scale_offset(rows, K);
        for (size_t i = 0; i < so; ++i) m.bytes[i] = (uint8_t) rng();
        for (size_t i = so; i < m.bytes.size(); ++i) m.bytes[i] = (uint8_t) (rng() % 0x7f);   // positive, finite, subnormals too
    }
    return m;
}

struct Shape {
    wg::Format fmt;
    int64_t rows, K;
    const char* name;
};
const Shape kShapes[] = {{wg::Format::F8, 10240, 5120, "F8 GDN qkv 10240x5120"}, {wg::Format::F8, 6144, 5120, "F8 GDN z 6144x5120"},
                         {wg::Format::F8, 5120, 6144, "F8 out 5120x6144"},       {wg::Format::F8, 12288, 5120, "F8 attn q 12288x5120"},
                         {wg::Format::F8, 1024, 5120, "F8 attn k 1024x5120"},    {wg::Format::Nvfp4, 17408, 5120, "FP4 gate 17408x5120"},
                         {wg::Format::Nvfp4, 5120, 17408, "FP4 down 5120x17408"},
                         {wg::Format::Bf16, 256, 5120, "BF16 selector 256x5120"}};

wg::Workspace ws;
void need(const wg::Call& c, int groups = 1) {   // groups: of kRows rows each
    size_t p, t;
    wg::workspace_need(c, p, t);
    p *= (size_t) groups;
    t *= (size_t) groups;
    if (p > ws.partial_floats || t > ws.tickets_n) {
        cudaDeviceSynchronize();
        cudaFree(ws.partial);
        cudaFree(ws.tickets);
        ws.partial_floats = std::max(ws.partial_floats, p);
        ws.tickets_n = std::max(ws.tickets_n, t);
        cudaMalloc(&ws.partial, std::max<size_t>(ws.partial_floats, 1) * 4);
        cudaMalloc(&ws.tickets, ws.tickets_n * 4);
        cudaMemset(ws.tickets, 0, ws.tickets_n * 4);
    }
}

std::vector<float> make_x(int64_t K) {
    std::normal_distribution<float> nd;
    std::vector<float> x((size_t) R * K);
    for (int t = 0; t < R; ++t)
        for (int64_t k = 0; k < K; ++k) x[(size_t) t * K + k] = std::ldexp(1.0f, (3 * t) % 20 - 10) * nd(rng);
    x[(size_t) 3 * K + 17] = 3.0e4f;
    return x;
}

// max |y - ref| / sum |w x| over a sample of rows (ref in double on the packed activations)
double check_ref(const Mat& m, const std::vector<float>& hx, const std::vector<float>& fac, const std::vector<float>& y,
                 int64_t ld, double scale, int T) {
    double worst = 0;
    const int64_t step = m.rows > 4096 ? 13 : 1;
    for (int t = 0; t < T; ++t)
        for (int64_t r = 0; r < m.rows; r += step) {
            double s = 0, sa = 0;
            for (int64_t k = 0; k < m.K; ++k) {
                const double p = (double) m.value(r, k) * (double) hx[(size_t) t * m.K + k];
                s += p;
                sa += std::fabs(p);
            }
            s *= fac[t] * scale;
            sa *= fac[t] * scale;
            worst = std::max(worst, std::fabs(y[(size_t) t * ld + r] - s) / std::max(sa, 1e-30));
        }
    return worst;
}

}  // namespace
