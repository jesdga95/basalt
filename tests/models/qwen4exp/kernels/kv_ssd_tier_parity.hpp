// tests/models/qwen4exp/kernels/kv_ssd_tier_parity.hpp - shared helpers for the 3-tier KV parity test
// TUs. Each case is its own translation unit; main() and the case list live in kv_ssd_tier_parity.cpp.
#pragma once

#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/kv_ssd_tier.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/platform/direct_file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <thread>
#include <vector>

namespace k = basalt::kernels;
using Clock = std::chrono::steady_clock;

inline void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "cudaMalloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "cudaMemset");
    return p;
}

inline std::vector<int32_t> make_selection(int64_t n_blocks, int64_t n_pick, int64_t hot_start, int64_t hot_len,
                                    double hot_frac, std::mt19937& rng) {
    std::set<int64_t> chosen;
    std::uniform_int_distribution<int64_t> dist_hot(hot_start, std::min(n_blocks - 1, hot_start + hot_len - 1));
    std::uniform_int_distribution<int64_t> dist_all(0, n_blocks - 1);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    while ((int64_t) chosen.size() < n_pick) {
        chosen.insert(u01(rng) < hot_frac ? dist_hot(rng) : dist_all(rng));
    }
    std::vector<int32_t> ids;
    ids.reserve((size_t) n_pick * 4);
    for (int64_t b : chosen) {
        for (int i = 0; i < 4; ++i) ids.push_back((int32_t) (b * 4 + i));
    }
    return ids;
}

// A random NVFP4 block_q4_0 slot: two E4M3 scale bytes (finite, ~2^-3..2^1) and 16 bytes of E2M1 nibbles.
inline void fill_fp4_slot(uint8_t* p, uint32_t& x) {
    auto next = [&] { x ^= x << 13; x ^= x >> 17; x ^= x << 5; return x; };
    p[0] = (uint8_t) (0x28 + (next() % 0x20));
    p[1] = (uint8_t) (0x28 + (next() % 0x20));
    for (int i = 2; i < 18; ++i) p[i] = (uint8_t) next();
}
