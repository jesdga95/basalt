// The FWHT-256 butterflies as one device function, shared by the rotation kernel and by the prompt attention that
// rotates q in its prologue and its output in its epilogue. Device code only: no kernel, no host entry point.
#pragma once

#include <cuda_runtime.h>

namespace basalt::kernels {

// Fast Walsh-Hadamard Transform for N = 256: one warp per row, 8 values per lane in registers. Orthonormal (scale
// 1/sqrt(256) = 1/16), so it is its own inverse. Element i of the row is reg[i] at index i * 32 + lane, so the
// caller loads and stores the row strided by a warp and only the butterflies happen here.
__device__ __forceinline__ void fwht256_regs(float (&reg)[8], int lane, float scale) {
    constexpr int warp_size = 32;
    constexpr int N = 256;
    constexpr int el_w = N / warp_size;   // 8

#pragma unroll
    for (int i = 0; i < el_w; ++i) reg[i] *= scale;

    // the low 5 index bits live across lanes
#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
            const float val = reg[j];
            const float val2 = __shfl_xor_sync(0xffffffffu, val, h, warp_size);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }
    // the high 3 bits across each lane's registers
#pragma unroll
    for (int h = warp_size; h < N; h *= 2) {
        const int step = h / warp_size;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k] = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }
}

}  // namespace basalt::kernels
