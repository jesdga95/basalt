// tests/models/qwen4exp/kernels/mid_chain_parity.hpp - mid_chain_parity's shared helpers: random weights of each projection
// type, uploads, and the A3B bench (mid_chain_parity_a3b_bench.cpp).
#pragma once

#include "basalt/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = basalt::kernels;

#define CK(x) do { cudaError_t e_ = (x); if (e_) { std::printf("CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

namespace mid_chain_parity_test {

inline uint16_t bf16(float x) { uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16); }
inline uint16_t sane_half(std::mt19937& r) { const uint32_t v = r(); return (uint16_t) (((v >> 31) << 15) | ((5u + (v >> 10) % 5u) << 10) | (v & 0x3ffu)); }
inline float half_to_float(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 0 ? std::ldexp((float) m, -24) : std::ldexp((float) (m + 1024), e - 25);
    return (h >> 15) ? -v : v;
}
template <typename V> V* upload(const std::vector<V>& h) {
    V* d;
    CK(cudaMalloc(&d, h.size() * sizeof(V) + 64));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(V), cudaMemcpyHostToDevice));
    return d;
}
inline std::vector<float> randn(size_t n, float sd, std::mt19937& r) {
    std::normal_distribution<float> nd(0.f, sd);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(r);
    return v;
}
inline int sb_bytes(int type) { return type == 12 ? 144 : type == 13 ? 176 : type == 14 ? 210 : type == 21 ? 110 : type == 8 ? 272 : 136; }
// random super-blocks of a type with finite scales (d, and dmin for Q4_K / Q5_K; Q6_K's d is its last 2 bytes)
inline std::vector<uint8_t> rand_type_host(int type, size_t nb, std::mt19937& r) {
    const int sb = sb_bytes(type);
    std::vector<uint8_t> w(nb * sb);
    for (auto& v : w) v = (uint8_t) (r() & 0xff);
    for (size_t k = 0; k < nb; ++k) {
        const uint16_t h = sane_half(r), h2 = sane_half(r);
        if (type == 8) { for (int j = 0; j < 8; ++j) { const uint16_t hj = sane_half(r); std::memcpy(&w[k * sb + 34 * j], &hj, 2); } }   // eight Q8_0 blocks
        else if (type == 14) std::memcpy(&w[k * sb + 208], &h, 2);
        else { std::memcpy(&w[k * sb], &h, 2); if (type == 12 || type == 13) std::memcpy(&w[k * sb + 2], &h2, 2); }
    }
    return w;
}
// a random int8-row matrix: n_out rows of n_in codes, then one float scale per row
inline std::vector<uint8_t> rand_i8row_host(int n_out, int n_in, std::mt19937& r) {
    std::vector<uint8_t> w((size_t) n_out * n_in + (size_t) n_out * 4);
    for (auto& v : w) v = (uint8_t) (r() & 0xff);
    std::normal_distribution<float> sd(0.01f, 0.002f);
    for (int k = 0; k < n_out; ++k) {
        const float v = sd(r);
        std::memcpy(&w[(size_t) n_out * n_in + (size_t) k * 4], &v, 4);
    }
    return w;
}
// a projection's random weights of a type: n_out rows of n_in values
inline std::vector<uint8_t> rand_weights_host(int type, int n_out, int n_in, std::mt19937& r) {
    return type == K::kNativeI8Row ? rand_i8row_host(n_out, n_in, r) : rand_type_host(type, (size_t) n_out * (n_in / 256), r);
}
// --a3b-bench (mid_chain_parity_a3b_bench.cpp)
int a3b_bench(int ty, int tq);
}  // namespace mid_chain_parity_test
