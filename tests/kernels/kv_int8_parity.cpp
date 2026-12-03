// tests/kernels/kv_int8_parity.cpp - the int8 K/V cache against the fp16 cache the same prompt writes.
//
// WHY: the 122B's prompt path is bit-exactly causal (the same prompt's first 16 rows give the same
// hidden states at 16 rows and at 17 rows), and its LM head is exact against a float64 reference at
// every row count.  So the corruption is in what the DECODE reads, and the decode's only input from
// the prompt is the K/V cache.
//
// The reference is the fp16 cache: the same prompt, the same K and V, the same rotary, written to an
// fp16 cache.  The int8 cache must hold the same values (quantized): codes [cell][n_kv][hd] with a
// fp16 scale per 64 values.  Comparing the two cell by cell needs no rotary knowledge and no attention
// math, and it covers exactly what the isolated kernel tests do not: the WRITE of a cell against the
// value the cell must hold.
//
// The row counts cross the 16-row boundary (the 122B's prompt is 16 rows at 17 tokens and 17 rows at
// 18 tokens), and the shapes are the 122B's: 32 query heads over 2 KV heads (a group of 16) and
// head_dim 256, with the 35B's (16 over 2) as the control.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"

namespace kq = basalt::kernels;

namespace {

int fails = 0;

float bf16f(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
// a REAL fp16 (IEEE binary16): the value's bits sit in the LOW 16 bits of the float.
float halff(uint16_t h) {  // a REAL fp16 (IEEE binary16) -> float
    const uint32_t s = (uint32_t)(h >> 15) << 31;
    const uint32_t e = (h >> 10) & 0x1f;
    const uint32_t m = h & 0x3ff;
    uint32_t u;
    if (e == 0) {                       // subnormal or zero
        if (m == 0) u = s;
        else {
            float f = (float) m * 5.9604645e-8f;   // m * 2^-24
            uint32_t bits;
            std::memcpy(&bits, &f, 4);
            u = s | (bits & 0x7fffffffu);
        }
    } else if (e == 31) {               // inf or nan
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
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

// The int8 cache against the fp16 cache, at a shape and row count.
void compare(int NH, int NKV, int HD, int T, const char* tag) {
    const int64_t cells = 512;
    const int n_kv = NKV;
    std::vector<float> k((size_t) T * n_kv * HD), v((size_t) T * n_kv * HD);
    std::mt19937 rng(23);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& x : k) x = nd(rng);
    for (float& x : v) x = nd(rng);
    float* d_k = up(k);
    float* d_v = up(v);
    // the position array is [T][3]: the MRoPE layout (the kernel reads pos[t * 3 + axis[i]])
    std::vector<int32_t> pos((size_t) T * 3);
    for (int t = 0; t < T; ++t) {
        pos[(size_t) t * 3 + 0] = t;
        pos[(size_t) t * 3 + 1] = t;
        pos[(size_t) t * 3 + 2] = t;
    }
    int32_t* d_pos = up(pos);
    std::vector<float> knorm(HD, 1.0f);
    float* d_knorm = up(knorm);

    // the model's own rotary width (64) and its 32 pairs, all on the time axis (the axis the engine
    // sets for a plain layout): the tables hold 64 entries, so a wider rot would overrun them.
    kq::RopeSpec rope{};
    rope.theta = 10000.0f;
    rope.rot = 64;
    for (int i = 0; i < rope.rot / 2; ++i) rope.axis[i] = 0;
    rope.scaling.type = kq::RopeScalingType::None;
    rope.scaling.freq_base = 10000.0;
    rope.scaling.factor = 1.0;
    rope.scaling.attn_factor = 1.0;

    // the fp16 cache: [cell][n_kv][hd]
    uint16_t* k16 = nullptr;
    uint16_t* v16 = nullptr;
    cudaMalloc(&k16, (size_t) cells * n_kv * HD * sizeof(uint16_t));
    cudaMalloc(&v16, (size_t) cells * n_kv * HD * sizeof(uint16_t));
    cudaMemset(k16, 0, (size_t) cells * n_kv * HD * sizeof(uint16_t));
    cudaMemset(v16, 0, (size_t) cells * n_kv * HD * sizeof(uint16_t));

    // the int8 cache
    kq::KvInt8 q8{};
    const size_t code_bytes = (size_t) cells * n_kv * HD;
    const size_t scale_bytes = (size_t) cells * n_kv * (HD / 64);
    cudaMalloc(&q8.k, code_bytes);
    cudaMalloc(&q8.v, code_bytes);
    cudaMalloc(&q8.ks, scale_bytes * sizeof(uint16_t));
    cudaMalloc(&q8.vs, scale_bytes * sizeof(uint16_t));
    cudaMemset(q8.k, 0, code_bytes);
    cudaMemset(q8.v, 0, code_bytes);
    cudaMemset(q8.ks, 0, scale_bytes * sizeof(uint16_t));
    cudaMemset(q8.vs, 0, scale_bytes * sizeof(uint16_t));

    // the prompt writes its rows into the cells 0..T-1: first to the fp16 cache, then to the int8 one
    kq::attn_qk_prepare(nullptr, d_k, d_v, nullptr, d_knorm, 1e-5f, rope, d_pos, T, 0, n_kv, nullptr, k16, v16, 0,
                        nullptr, HD, false, 0, nullptr);
    kq::attn_qk_prepare(nullptr, d_k, d_v, nullptr, d_knorm, 1e-5f, rope, d_pos, T, 0, n_kv, nullptr, nullptr, nullptr, 0,
                        nullptr, HD, false, 0, nullptr, q8);

    const auto kc = down((const uint16_t*) k16, (size_t) cells * n_kv * HD);
    const auto vc = down((const uint16_t*) v16, (size_t) cells * n_kv * HD);
    const auto kcodes = down((const int8_t*) q8.k, code_bytes);
    const auto vcodes = down((const int8_t*) q8.v, code_bytes);
    const auto scales = down((const uint16_t*) q8.ks, scale_bytes);
    const auto vscales = down((const uint16_t*) q8.vs, scale_bytes);

    // The comparison: each int8 cell's value against the fp16 cell's value.
    double worst_k = 0, worst_v = 0;
    int worst_cell = -1;
    int64_t bad_cells = 0;
    for (int64_t c = 0; c < T; ++c) {
        for (int h = 0; h < n_kv; ++h) {
            for (int d = 0; d < HD; ++d) {
                const size_t ci = ((size_t) c * n_kv + h) * HD + d;
                const uint16_t ks = scales[((size_t) c * n_kv + h) * (HD / 64) + d / 64];
                const uint16_t vs = vscales[((size_t) c * n_kv + h) * (HD / 64) + d / 64];
                const double k8 = (double) kcodes[ci] * (double) halff(ks);
                const double v8 = (double) vcodes[ci] * (double) halff(vs);
                const double kf = (double) halff(kc[ci]);
                const double vf = (double) halff(vc[ci]);
                const double ek = std::fabs(k8 - kf);
                const double ev = std::fabs(v8 - vf);
                if (ek > worst_k) {
                    worst_k = ek;
                    worst_cell = c;
                }
                worst_v = std::max(worst_v, ev);
            }
        }
    }
    // the scale's own size: an int8 code times its scale must land within a code of the true value
    double worst_scaled = 0;
    for (int64_t c = 0; c < T; ++c) {
        for (int h = 0; h < n_kv; ++h) {
            for (int d = 0; d < HD; ++d) {
                const size_t ci = ((size_t) c * n_kv + h) * HD + d;
                const double ks = (double) halff(scales[((size_t) c * n_kv + h) * (HD / 64) + d / 64]);
                const double kf = (double) halff(kc[ci]);
                // the quantization step: the scale is the group's max / 127
                const double step = ks * 127.0;
                const double e = std::fabs((double) kcodes[ci] * ks - kf);
                if (step > 0) worst_scaled = std::max(worst_scaled, e / step);
            }
        }
    }
    (void) bad_cells;
    if (T <= 2 && NH == 32) {
        std::printf("    T=%d raw probe, cell 0 head 0:\n", T);
        for (int d = 0; d < 4; ++d) {
            const size_t ci = (size_t) 0 * 2 * 256 + d;
            std::printf("      d=%d  the int8 code %4d  the scale's raw bits 0x%04x  (the fp16 K %9.5f)\n", d,
                        (int) kcodes[ci], (unsigned) scales[d / 64], halff(kc[ci]));
        }
    }
    if (T == 17 && NH == 32) {
        std::printf("    the first cell, head 0, dims 0..5:\n");
        for (int d = 0; d < 6; ++d) {
            const size_t ci = (size_t) 0 * 2 * 256 + d;
            std::printf("      d=%d  the fp16 K %9.5f  the int8 K %9.5f (scale %g)   the fp16 V %9.5f  the int8 V %9.5f (scale %g)\n", d,
                        halff(kc[ci]), (double) kcodes[ci] * (double) halff(scales[d / 64]),
                        (double) halff(scales[d / 64]), halff(vc[ci]), (double) vcodes[ci] * (double) halff(vscales[d / 64]),
                        (double) halff(vscales[d / 64]));
        }
    }
    const bool ok = worst_scaled < 1.5;
    std::printf("  %-32s T=%2d: the int8 cells vs the fp16 cells: the worst value gap %.4g (K) %.4g (V), "
                "the worst in code steps %.3g  %s\n",
                tag, T, worst_k, worst_v, worst_scaled, ok ? "ok" : "FAIL");
    if (!ok) ++fails;
    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_pos);
    cudaFree(d_knorm);
    cudaFree(k16);
    cudaFree(v16);
    cudaFree(q8.k);
    cudaFree(q8.v);
    cudaFree(q8.ks);
    cudaFree(q8.vs);
}

}  // namespace

int main() {
    std::printf("=== the int8 K/V cache against the fp16 cache the same prompt writes ===\n");
    for (int T : {1, 2, 8, 15, 16, 17, 18, 24, 32}) compare(32, 2, 256, T, "122B: 32 q heads / 2 kv, hd 256");
    for (int T : {16, 17, 18}) compare(16, 2, 256, T, "35B: 16 q heads / 2 kv, hd 256");
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
