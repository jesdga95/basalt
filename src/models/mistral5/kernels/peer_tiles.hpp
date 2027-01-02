// src/models/mistral5/kernels/peer_tiles.hpp - narrow projection tile interfaces and weight layout.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>
#include <cstring>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5::asym {
void publish_step(float*, const float*, const float*, const float*, const float*, float, const StreamRead*, int, float, int, void*,
                  cudaStream_t);
void bring(const void*, int, int, cudaStream_t);
void move_rows(const void*, void*, int, int, int, cudaStream_t);
inline void check(cudaError_t e, const char* how) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("peer projection ") + how + " " + cudaGetErrorString(e));
}
void branch_near(const uint8_t*, const uint8_t*, const void*, void*, float*, float*, int, float, cudaStream_t);
void branch_far(const uint8_t*, const uint8_t*, const void*, void*, float*, int, float, cudaStream_t);
void branch_finish(float*, const float*, const float*, int, cudaStream_t);
void four_grid(const void*, const void*, float*, int, int, int, cudaStream_t);
void helper_grid(const void*, void*, const uint8_t*, void*, int, int, cudaStream_t);
void grid_run(float*, const float*, int, const float*, const float*, int, float*, float*, float*, const float*, const float*,
              const float*, float*, float*, const float*, float, void*, const uint8_t*, float*, cudaStream_t);
void fold_prep(float*, const float*, int, const float*, const float*, int, float*, float*, float*, const float*, const float*,
               cudaStream_t);

inline void compact_up(const uint8_t* in, uint8_t* out) {
    constexpr int s = 32 * 3168;
    for (int j = 0; j < 96; ++j)
        std::memcpy(out + j * s, in + (4 * j + 3) * s, s);
}

inline void compact_down(const uint8_t* in, uint8_t* out) {
    // Match pair_layout exactly. Each of the 192 output tiles has 384 input
    // groups followed by its scales. Retain the same fourth groups as the up product.
    constexpr int codes = 512, scales = 16, bytes = codes + scales;
    for (int r = 0; r < 3072 / 16; ++r) {
        const auto* src = in + r * 384 * bytes;
        auto* dst = out + r * 96 * bytes;
        for (int j = 0; j < 96; ++j) {
            std::memcpy(dst + j * codes, src + (4 * j + 3) * codes, codes);
            std::memcpy(dst + 96 * codes + j * scales, src + 384 * codes + (4 * j + 3) * scales, scales);
        }
    }
}

}  // namespace basalt::models::mistral5::asym
