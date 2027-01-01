// tests/kernels/mx8_dense_test_helpers.hpp - shared fixtures, CUDA helpers, and FP64 reference for mx8_dense_test.cpp
#pragma once

#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mx8_dense.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace mx = basalt::prefill::mxfp8;

namespace {
inline size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~(size_t) 15; }

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "mx8_dense_test: CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct Shape {
    const char* name;
    int64_t K;
    std::vector<int64_t> N;
};

// Fitting dense shapes ((3072, 768) is explicitly tested in fits_cases() as refused)
// plus a 5-output (kDenseMaxOut) multi-output fusion case.
const std::vector<Shape> kShapes = {
    {"gdp in", 3072, {9216}},
    {"qkv", 3072, {2560}},
    {"out", 2048, {3072}},
    {"ffn up", 3072, {6144}},
    {"down", 6144, {3072}},
    {"idx q", 3072, {512}},
    {"K512", 512, {3072}},
    {"5 outputs", 2048, {2048, 512, 512, 1024, 256}},
};

void fill_blocks(std::vector<uint8_t>& b, std::mt19937& rng) {
    for (size_t i = 0; i < b.size() / 132; ++i) {
        uint8_t* blk = b.data() + i * 132;
        for (int s = 0; s < 4; ++s) blk[s] = (uint8_t) (115 + rng() % 6);
        if (rng() % 50000 == 0) blk[rng() % 4] = 0xFF;  // NaN scale byte -> 2^-127
        for (int k = 4; k < 132; ++k) {
            uint8_t c = (uint8_t) rng();
            if ((c & 0x7F) == 0x7F) c = 0x38;
            blk[k] = c;
        }
    }
}

void fill_x(std::vector<uint16_t>& x, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < x.size(); i += 32) {
        const int r = (int) (rng() % 64);
        const float m = r == 0 ? 0.0f : std::ldexp(1.0f, (int) (rng() % 15) - 8);
        for (int k = 0; k < 32; ++k) {
            const __half h = __float2half(nd(rng) * m);
            x[i + k] = *reinterpret_cast<const uint16_t*>(&h);
        }
    }
}

struct Bufs {
    std::vector<uint8_t*> w;
    uint16_t* x = nullptr;
    void* act = nullptr;
    int32_t* bounds = nullptr;
    std::vector<void*> y_n1, y_tma;
};

void per_output(const Shape& s, const Bufs& b, int64_t T, int64_t pad, const std::vector<void*>& y) {
    const int32_t hb[2] = {0, (int32_t) T};
    ck(cudaMemcpy(b.bounds, hb, 8, cudaMemcpyHostToDevice), "bounds");
    mx::plan_blocks(b.bounds, 1, b.bounds + 2, nullptr);
    for (size_t i = 0; i < s.N.size(); ++i) {
        mx::Product p;
        p.base = b.w[i];
        p.w_rows = s.N[i];
        p.w_cols = s.K;
        p.n = 1;
        p.act = b.act;
        p.act_rows = T;
        p.bounds = b.bounds;
        p.blk_off = b.bounds + 2;
        p.blocks = mx::max_blocks(T, 1);
        p.ld_dst = s.N[i] + pad;
        p.dst = static_cast<float*>(y[i]);
        mx::run(p, nullptr);
    }
}

void tma_path(const Shape& s, const Bufs& b, int64_t T, bool bf16, int64_t pad, const std::vector<void*>& y) {
    mx::DenseOut o[mx::kDenseMaxOut];
    for (size_t i = 0; i < s.N.size(); ++i) o[i] = {b.w[i], s.N[i], y[i], s.N[i] + pad};
    mx::dense(o, (int) s.N.size(), s.K, b.act, T, bf16, nullptr);
}

struct Cmp {
    int64_t bad = 0, total = 0;
    double maxd = 0.0;
};

uint16_t bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((u >> 16) | 0x40u);
    return (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
float as_f32(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint32_t bits(const std::vector<uint8_t>& v, size_t i, size_t esz, bool bf16) {
    if (esz == 2) return (uint32_t) (v[2 * i] | (v[2 * i + 1] << 8));
    uint32_t u;
    std::memcpy(&u, v.data() + 4 * i, 4);
    return bf16 ? bf16_rne(as_f32(u)) : u;
}
float value(uint32_t b, bool bf16) { return bf16 ? as_f32(b << 16) : as_f32(b); }

void compare(const Shape& s, const std::vector<void*>& ya, bool a_f32, const std::vector<void*>& yb, int64_t rows,
             bool bf16, int64_t pad, Cmp& c) {
    const size_t ea = a_f32 || !bf16 ? 4 : 2, eb = bf16 ? 2 : 4;
    for (size_t i = 0; i < s.N.size(); ++i) {
        const int64_t ld = s.N[i] + pad;
        std::vector<uint8_t> a((size_t) rows * ld * ea), b((size_t) rows * ld * eb);
        ck(cudaMemcpy(a.data(), ya[i], a.size(), cudaMemcpyDeviceToHost), "d2h a");
        ck(cudaMemcpy(b.data(), yb[i], b.size(), cudaMemcpyDeviceToHost), "d2h b");
        for (int64_t t = 0; t < rows; ++t)
            for (int64_t r = 0; r < s.N[i]; ++r) {
                const size_t k = (size_t) (t * ld + r);
                ++c.total;
                const uint32_t va = bits(a, k, ea, bf16), vb = bits(b, k, eb, bf16);
                if (va != vb) {
                    ++c.bad;
                    c.maxd = std::max(c.maxd, (double) std::fabs(value(va, bf16) - value(vb, bf16)));
                }
            }
    }
}

double e4m3(uint8_t c) {
    return (double) __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) c, __NV_E4M3)));
}
double ue8m0(uint8_t e) { return e == 0xFF ? 0.0 : std::ldexp(1.0, (int) e - 127); }

bool reference_fp64(const Shape& s, const std::vector<std::vector<uint8_t>>& hw, const Bufs& b, int64_t T) {
    const int64_t K = s.K;
    std::vector<int64_t> toks;
    for (int64_t i = 0; i < 32; ++i) toks.push_back(i * (T - 1) / 31);
    std::vector<uint8_t> act(mx::act_bytes(T, K));
    ck(cudaMemcpy(act.data(), b.act, act.size(), cudaMemcpyDeviceToHost), "act");
    const size_t soff = scale_off(T, K);
    std::vector<double> xq((size_t) toks.size() * K);
    for (size_t i = 0; i < toks.size(); ++i)
        for (int64_t k = 0; k < K; ++k) {
            const int64_t t = toks[i];
            xq[i * K + k] = e4m3(act[(size_t) t * K + k]) * ue8m0(act[soff + (size_t) t * (K / 32) + k / 32]);
        }
    double max_abs = 0.0, max_ref = 0.0;
    std::vector<double> w(K);
    for (size_t o = 0; o < s.N.size(); ++o) {
        const int64_t N = s.N[o];
        std::vector<float> ynew((size_t) T * N);
        ck(cudaMemcpy(ynew.data(), b.y_tma[o], ynew.size() * 4, cudaMemcpyDeviceToHost), "ynew");
        for (int64_t r = 0; r < N; r += std::max<int64_t>(1, N / 64)) {
            const uint8_t* row = hw[o].data() + (size_t) r * (K / 128) * 132;
            for (int64_t k = 0; k < K; ++k) {
                const uint8_t* blk = row + (k / 128) * 132;
                w[k] = e4m3(blk[4 + k % 128]) * ue8m0(blk[(k % 128) / 32]);
            }
            for (size_t i = 0; i < toks.size(); ++i) {
                double rq = 0.0;
                for (int64_t k = 0; k < K; ++k) rq += w[k] * xq[i * K + k];
                const double got = ynew[(size_t) toks[i] * N + r];
                max_abs = std::max(max_abs, std::fabs(got - rq));
                max_ref = std::max(max_ref, std::fabs(rq));
            }
        }
    }
    const double rel = max_ref > 0.0 ? max_abs / max_ref : max_abs;
    const bool ok = rel <= 1e-5;
    std::printf("  fp64 ref %-10s K=%5lld T=%5lld: max_abs=%.3e rel=%.3e %s\n", s.name, (long long) K, (long long) T,
                max_abs, rel, ok ? "OK" : "FAIL");
    return ok;
}
}  // namespace
