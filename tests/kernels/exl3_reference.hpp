// tests/kernels/exl3_reference.hpp - the EXL3 expert tests' shared reference: the model's geometry, a random expert
// blob, and the expert in double precision (the codebook values, the Hadamard transforms and SwiGLU) that the CPU and
// GPU parity tests compare against.  No kernel runs here.
#pragma once

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace exl3_reference {

namespace cpu = basalt::kernels::cpu;
namespace k = basalt::kernels;

constexpr int NT = 3;
constexpr int H = 2560, FF = 640;
constexpr int kRates[] = {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16};   // 2 K: K = 1, 1.5, 2, 2.5, 3, 3.5, 4 .. 8

inline void put_f16(uint8_t* p, float v) {
    const uint16_t b = k::f16_from_f32(v);
    std::memcpy(p, &b, 2);
}
inline double get_f16(const uint8_t* p, int i) {
    uint16_t b;
    std::memcpy(&b, p + 2 * i, 2);
    return (double) k::f32_from_f16(b);
}

// any bit stream is a valid trellis; the vectors are signed, suh small and svh near 1, as in real files
inline void random_blob(const cpu::NativeFmt& f, uint8_t* blob, std::mt19937& rng) {
    const size_t tr = f.bytes - f.tail;
    for (size_t i = 0; i < tr; ++i) blob[i] = (uint8_t) rng();
    std::uniform_real_distribution<float> su(0.004f, 0.02f), sv(0.6f, 1.6f);
    uint8_t* v = blob + tr;
    const int n[6] = {H, FF, H, FF, FF, H};
    for (int m = 0; m < 6; ++m)
        for (int i = 0; i < n[m]; ++i, v += 2) put_f16(v, ((rng() & 1) ? -1.f : 1.f) * (m % 2 ? sv(rng) : su(rng)));
}

inline void hadamard_d(double* v, int n) {
    for (int b0 = 0; b0 < n; b0 += 128) {
        for (int len = 1; len < 128; len <<= 1)
            for (int i = 0; i < 128; i += len << 1)
                for (int j = i; j < i + len; ++j) {
                    const double a = v[b0 + j], c = v[b0 + j + len];
                    v[b0 + j] = a + c;
                    v[b0 + j + len] = a - c;
                }
        for (int i = 0; i < 128; ++i) v[b0 + i] /= std::sqrt(128.0);
    }
}

// y = (H (inner (H (suh * x)))) * svh in double; inner is [n_out][n_in]
inline void matrix_d(const std::vector<float>& inner, const uint8_t* suh, const uint8_t* svh, int n_in, int n_out,
              const double* x, double* y) {
    std::vector<double> xr((size_t) n_in);
    for (int i = 0; i < n_in; ++i) xr[(size_t) i] = x[i] * get_f16(suh, i);
    hadamard_d(xr.data(), n_in);
    for (int r = 0; r < n_out; ++r) {
        double s = 0;
        const float* w = inner.data() + (size_t) r * n_in;
        for (int i = 0; i < n_in; ++i) s += (double) w[i] * xr[(size_t) i];
        y[r] = s;
    }
    hadamard_d(y, n_out);
    for (int r = 0; r < n_out; ++r) y[r] *= get_f16(svh, r);
}

struct Ref {
    std::vector<float> g, u, d;   // inner matrices
    void decode(const cpu::NativeFmt& f, const uint8_t* blob) {
        g.resize((size_t) H * FF);
        u.resize((size_t) H * FF);
        d.resize((size_t) H * FF);
        // the two trellis codebooks decode to the same inner matrices: mul1 per state, PAIR1 per pair
        if (cpu::stq_pair_supported(f.gu_type)) {
            cpu::stq_dequant_inner(f.gu_type, blob, H, FF, g.data());
            cpu::stq_dequant_inner(f.gu_type, blob + f.up_off, H, FF, u.data());
            cpu::stq_dequant_inner(f.d_type, blob + f.down_off, FF, H, d.data());
            return;
        }
        cpu::exl3_dequant_inner(f.gu_type, blob, H, FF, g.data());
        cpu::exl3_dequant_inner(f.gu_type, blob + f.up_off, H, FF, u.data());
        cpu::exl3_dequant_inner(f.d_type, blob + f.down_off, FF, H, d.data());
    }
    void run(const cpu::NativeFmt& f, const uint8_t* blob, const float* x, double* y) const {
        const uint8_t* v = blob + f.bytes - f.tail;
        std::vector<double> xd(x, x + H), gg((size_t) FF), uu((size_t) FF), hh((size_t) FF);
        matrix_d(g, v, v + 2 * H, H, FF, xd.data(), gg.data());
        matrix_d(u, v + 2 * (H + FF), v + 2 * (2 * H + FF), H, FF, xd.data(), uu.data());
        for (int r = 0; r < FF; ++r) hh[(size_t) r] = gg[(size_t) r] / (1.0 + std::exp(-gg[(size_t) r])) * uu[(size_t) r];
        matrix_d(d, v + 4 * (H + FF), v + 4 * (H + FF) + 2 * FF, FF, H, hh.data(), y);
    }
};

inline void inputs(std::vector<float>& x, int nt, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    x.resize((size_t) nt * H);
    for (auto& v : x) v = nd(rng);
    // a dominant component, as hidden states have: its Hadamard block is far larger than the others
    for (int t = 0; t < nt; ++t) x[(size_t) t * H + 700] = 60.f + (float) t;
}

inline std::string bpw(int k2) {
    char b[16];
    std::snprintf(b, sizeof b, "%.1f", k2 / 2.0);
    return b;
}

}  // namespace exl3_reference
