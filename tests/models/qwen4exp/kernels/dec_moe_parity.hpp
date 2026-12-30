#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "dec_moe_peer_math.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/native_moe.hpp"
#include "basalt/models/qwen4exp/kernels/s2_expert_grouped.hpp"
#include "basalt/platform/clock.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace K = basalt::kernels;

namespace dec_moe_parity_test {

inline int g_fail = 0;
inline int64_t H = 2560, FF = 640, NE = 512, KK = 10, MT = 8;   // --a3b: 2048, 512, 256, 8, 32

inline void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}
template<typename T> T* dmal(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc((void**) &p, n * sizeof(T) + 256), "cudaMalloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "cudaMemset");
    ck(cudaDeviceSynchronize(), "alloc sync");   // the tests' streams are non-blocking
    return p;
}
template<typename T> T* hmap(size_t n) {
    T* p = nullptr;
    ck(cudaHostAlloc((void**) &p, n * sizeof(T) + 256, cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc");
    std::memset((void*) p, 0, n * sizeof(T) + 256);
    return p;
}
template<typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return h;
}
inline void report(const char* what, int layer, size_t ndiff, size_t n) {
    std::printf("  %-34s layer %2d: %s (%zu of %zu differ)\n", what, layer, ndiff ? "DIFFERS" : "bitwise equal", ndiff, n);
    if (ndiff) ++g_fail;
}
inline size_t ndiff_rows(const std::vector<float>& a, const std::vector<float>& b, const std::vector<int>& rows) {
    size_t d = 0;
    for (int r : rows)
        for (int64_t c = 0; c < H; ++c) d += std::memcmp(&a[(size_t) r * H + c], &b[(size_t) r * H + c], 4) != 0;
    return d;
}

// A UE4M3 sub-block scale byte.  Profile 0: exponent 1..4 (small blocks).  Profile 1: exponent 6..14, block values in
// the hundreds as the packs' are (their tails are 1e-5..1e-4).  Profile 2: profile 1 with the odd bytes mixed in: 0x7F
// (the NaN code, decoded as 0), the sign bit set (ignored), zero and subnormals.
inline uint8_t nvfp4_scale_byte(int prof, std::mt19937& rng) {
    if (prof == 0) return (uint8_t) (((1 + rng() % 4) << 3) | (rng() & 7));
    const uint8_t v = (uint8_t) (((6 + rng() % 9) << 3) | (rng() & 7));
    if (prof == 1) return v;
    switch (rng() % 8) {
        case 0: return 0x7F;
        case 1: return (uint8_t) (v | 0x80);
        case 2: return 0xFF;
        case 3: return 0x00;
        case 4: return (uint8_t) (rng() & 7);   // subnormal
        default: return v;
    }
}
// The FP32 tail scale: profile 0 in 0.5 .. 2, else log-uniform in 2e-5 .. 2e-4 (what the packs carry).
inline float nvfp4_tail_scale(int prof, std::mt19937& rng) {
    if (prof == 0) return std::uniform_real_distribution<float>(0.5f, 2.0f)(rng);
    return 2e-5f * std::exp(std::uniform_real_distribution<float>(0.0f, std::log(10.0f))(rng));
}
// NX synthetic NVFP4 expert blobs: random nibbles, UE4M3 sub-block scales, then the FP32 tail {s_gate, s_up, s_down, 0};
// expert x takes scale profile x % 3
inline std::vector<uint8_t> nvfp4_blobs(const K::NativeExpertLayout& L, int nx, std::mt19937& rng) {
    std::vector<uint8_t> b((size_t) nx * L.bytes);
    std::uniform_int_distribution<int> byte(0, 255);
    constexpr size_t bs = 36;   // block_nvfp4: 4 scale bytes, 32 nibble bytes
    for (int x = 0; x < nx; ++x) {
        uint8_t* p = b.data() + (size_t) x * L.bytes;
        const size_t q = L.bytes - 16;
        for (size_t i = 0; i < q; ++i) p[i] = (uint8_t) byte(rng);
        for (size_t o = 0; o < q; o += bs)
            for (int j = 0; j < 4; ++j) p[o + j] = nvfp4_scale_byte(x % 3, rng);
        const float t[4] = {nvfp4_tail_scale(x % 3, rng), nvfp4_tail_scale(x % 3, rng), nvfp4_tail_scale(x % 3, rng), 0.0f};
        std::memcpy(p + q, t, sizeof t);
    }
    return b;
}

// NX synthetic MXFP8 expert blobs (132-byte blocks: 4 UE8M0 scale bytes, 128 finite E4M3 codes, no tail).
inline std::vector<uint8_t> mxfp8_blobs(const K::NativeExpertLayout& L, int nx, std::mt19937& rng) {
    std::vector<uint8_t> b((size_t) nx * L.bytes);
    std::uniform_int_distribution<int> byte(0, 255);
    constexpr size_t bs = 132;
    for (int x = 0; x < nx; ++x) {
        uint8_t* p = b.data() + (size_t) x * L.bytes;
        for (size_t o = 0; o + bs <= L.bytes; o += bs) {
            for (int j = 0; j < 4; ++j)
                p[o + j] = (x % 3 == 2 && rng() % 8 == 0) ? 0x00 : (uint8_t) (114 + (rng() % 7));
            for (size_t j = 4; j < bs; ++j) {
                uint8_t c = (uint8_t) byte(rng);
                if ((c & 0x7Fu) == 0x7Fu) c &= 0xFEu;   // keep E4M3 codes finite
                p[o + j] = c;
            }
        }
    }
    return b;
}

// NX synthetic blobs of the K-quant, Q5_0 / Q8_0, Q2_0 and i-quant formats (Q4_K / Q5_K / Q8_0 / IQ / Q2_0 gate/up,
// Q5_1 / Q5_0 / Q8_0 / Q2_K / Q3_K / Q2_0 down): random bytes, then finite small fp16 block scales (the first two halves of
// a Q4_K / Q5_K / Q5_1 block, the first half of the others; Q2_K {d, dmin} at offset 80, Q3_K and Q6_K d at the block's
// end; IQ3_S / IQ4_XS keep d in the block's first two bytes)
inline void kq_fix_scales(uint8_t* p, size_t bytes, int type, std::mt19937& rng) {
    const size_t bs = type == 10 ? 84 : type == 11 ? 110 : type == 12 ? 144 : type == 13 ? 176 : type == 14 ? 210
                    : type == 7 ? 24 : type == 6 ? 22 : type == 16 ? 66 : type == 22 ? 82 : type == 18 ? 98
                    : type == 21 ? 110 : type == 23 ? 136 : type == 42 ? 18 : 34;
    std::uniform_int_distribution<int> ex(2, 5), man(0, 1023);
    for (size_t o = 0; o + bs <= bytes; o += bs) {
        if (type == 10 || type == 11) {
            const size_t at = type == 10 ? 80 : 108;
            for (int j = 0; j < (type == 10 ? 2 : 1); ++j) {
                const uint16_t h = (uint16_t) ((ex(rng) << 10) | man(rng));
                std::memcpy(p + o + at + 2 * j, &h, 2);
            }
            continue;
        }
        if (type == 14) {   // Q6_K: the fp16 scale ends the block
            const uint16_t h = (uint16_t) ((ex(rng) << 10) | man(rng));
            std::memcpy(p + o + 208, &h, 2);
            continue;
        }
        for (int j = 0; j < (type == 12 || type == 13 || type == 7 ? 2 : 1); ++j) {
            const uint16_t h = (uint16_t) ((ex(rng) << 10) | man(rng));
            std::memcpy(p + o + 2 * j, &h, 2);
        }
    }
}
inline std::vector<uint8_t> kq_blobs(const K::NativeExpertLayout& L, int nx, std::mt19937& rng) {
    std::vector<uint8_t> b((size_t) nx * L.bytes);
    std::uniform_int_distribution<int> byte(0, 255);
    for (auto& v : b) v = (uint8_t) byte(rng);
    for (int x = 0; x < nx; ++x) {
        uint8_t* p = b.data() + (size_t) x * L.bytes;
        kq_fix_scales(p, L.down_off, L.gu_type, rng);
        kq_fix_scales(p + L.down_off, L.bytes - L.down_off, L.d_type, rng);
    }
    return b;
}

struct Dev {
            uint8_t* blob = nullptr;
            float* x = nullptr;
            void* xq = nullptr;
            void* scr = nullptr;
            void* scr2 = nullptr;
            float* out = nullptr;
            float* out2 = nullptr;
};

struct Groups {   // a grouped call's lists on one device
    std::vector<unsigned long long> ptr;
    std::vector<int32_t> start, dst, tok;
    unsigned long long* d_ptr = nullptr;
    int32_t *d_start = nullptr, *d_n = nullptr, *d_dst = nullptr, *d_tok = nullptr;
    void upload() {
        const int ng = (int) ptr.size();
        d_ptr = dmal<unsigned long long>(K::kDmCap);
        d_start = dmal<int32_t>(K::kDmCap + 1);
        d_n = dmal<int32_t>(4);
        d_dst = dmal<int32_t>(K::kDmCap);
        d_tok = dmal<int32_t>(K::kDmCap);
        ck(cudaMemcpy(d_ptr, ptr.data(), ptr.size() * 8, cudaMemcpyHostToDevice), "up");
        ck(cudaMemcpy(d_start, start.data(), start.size() * 4, cudaMemcpyHostToDevice), "up");
        ck(cudaMemcpy(d_n, &ng, 4, cudaMemcpyHostToDevice), "up");
        ck(cudaMemcpy(d_dst, dst.data(), dst.size() * 4, cudaMemcpyHostToDevice), "up");
        ck(cudaMemcpy(d_tok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice), "up");
    }
};

void check_iq_q5_reference(const K::NativeExpertLayout& layout, const std::vector<uint8_t>& blobs,
                           const std::vector<uint8_t>& xq, const Groups& groups, const std::vector<float>& got,
                           int layer, const uint8_t* device_blobs);
double time_us(cudaStream_t s, int iters, const std::function<void()>& f);
void stress(const basalt::GgufFile* gguf, int l, int gt, int dt, int windows, bool dup, bool torn, unsigned seed,
            int warm_pct);

struct LayerCase {
    bool& bench;
    const bool& a3b;
    cudaStream_t& s0;
    cudaStream_t& s1;
    std::mt19937& rng;
    std::normal_distribution<float>& nd;
    const int& l;
    const K::NativeExpertLayout& L;
    const bool& peer_ok;
    std::vector<uint8_t>& blobs;
    std::vector<float>& x;
    Dev (&dv)[2];
    int32_t*& d_res0;
    int32_t*& d_res1;
    std::vector<int32_t>& res0;
    std::vector<int32_t>& res1;
    K::DmPlan*& d_plan;
    void*& d_xq2;
    int32_t*& d_ids;
    float*& d_w;
    float*& d_sh;
    float*& d_bo;
    float*& d_bo2;
    float*& d_parts;
    float*& d_hit;
    unsigned int*& d_ctr;
    K::DmRing*& h_rings;
    float*& h_x;
    uint8_t*& h_xq;
    uint32_t*& h_words;
    float*& h_cpu;
    float*& h_peer;
    float*& h_ymiss;
    const size_t& xq_stride;
};

void window_checks(LayerCase& c, int T);
void two_card_checks(LayerCase& c);
// --a3b-exl3: the peer's EXL3/STQ product at the real geometries against native_expert_grouped and a CPU double reference
void exl3_peer_checks(bool bench);

}  // namespace dec_moe_parity_test
