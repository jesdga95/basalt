// src/kernels/cuda/fitq_vhead_common.cuh - shared constants, layout, and unpack helpers for fitq_vhead.
//
// Contains no __global__ kernels so fitq_vhead.cu and fitq_vhead_rescore.cu stay separate translation units.
#pragma once

#include "basalt/kernels/fitq_kernels.hpp"
#include "basalt/kernels/fitq_vhead.hpp"
#include "fitq_common.cuh"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <mutex>

namespace basalt::kernels::fitq_vhead_detail {

using fitq_dev::kHad;
using fitq_dev::mma_s8_m16n8k32;

constexpr int WARP = 32;
constexpr int VHIST = 1024;          // bins per column of the disjoint-chunk maximum histogram
constexpr float VBIN = 8.0f;         // bins per logit unit, centred on zero
constexpr int VRESCORE = 256;        // threads of a rescoring block (8 warps)
constexpr int VLIST = 4 * VRESCORE;  // pair-DP4A queue capacity per block
constexpr int VBLIST = 2 * VRESCORE; // band-MMA queue capacity per block
constexpr int kBandMmaPairs = 5;     // min surviving (r, r+8) pairs in a 16-row band to run band-MMA
constexpr float VDELTA = 5.5f;       // rescored: within this of the column's 64th best (approximate) logit
constexpr int VKEEP = 64;            // the sampler's widest narrow list
constexpr int VTARGET = 2048;        // target disjoint tile-group maxima in the histogram (independent of SM count)

// Per-16-row-band, per-128-K-block bit-plane byte sizes (sum = 768 + 1280 = 2048 B = 16 * 128 B).
constexpr size_t kHi3B76Bytes = 32 * sizeof(uint4);   // 512 B
constexpr size_t kHi3B5Bytes = 32 * sizeof(uint2);    // 256 B
constexpr size_t kHi3BlkBytes = kHi3B76Bytes + kHi3B5Bytes;   // 768 B (37.5% BW)
constexpr size_t kLo5B41Bytes = 32 * sizeof(uint4);   // 512 B each (x2)
constexpr size_t kLo5B0Bytes = 32 * sizeof(uint2);    // 256 B
constexpr size_t kLo5BlkBytes = 2 * kLo5B41Bytes + kLo5B0Bytes;   // 1280 B (62.5% BW)

__host__ __device__ constexpr int vhead_nb(int n_in) {
    if (n_in <= 0 || (n_in % kHad) != 0) return 0;
    const int nb = n_in / kHad;
    return (nb == 16 || nb == 20 || nb == 32 || nb == 40) ? nb : 0;
}
__host__ __device__ constexpr int v_warps(int nb) { return nb >= 32 ? 8 : 4; }
__host__ __device__ constexpr int v_bpw(int nb) { return nb / v_warps(nb); }

struct FitqVheadScratch {   // the scoring kernel's last block leaves its part zeroed for the next call
    unsigned hist[kFitqVheadMaxCols][VHIST];
    float thr[kFitqVheadMaxCols];
    unsigned done_score;
};

__host__ __device__ inline bool shape_ok(int n_in, int n_out) {
    return vhead_nb(n_in) != 0 && n_out > 0 && n_out % 16 == 0 && n_out <= (1 << 18);
}

__device__ __forceinline__ void unpack_hi3_a(uint32_t w76, uint32_t w5_4, uint32_t (&a)[4]) {
    a[0] = ((w76 & 0x03030303u) << 1) | (w5_4 & 0x01010101u);
    a[1] = (((w76 >> 2) & 0x03030303u) << 1) | ((w5_4 >> 1) & 0x01010101u);
    a[2] = (((w76 >> 4) & 0x03030303u) << 1) | ((w5_4 >> 2) & 0x01010101u);
    a[3] = (((w76 >> 6) & 0x03030303u) << 1) | ((w5_4 >> 3) & 0x01010101u);
}

__device__ __forceinline__ void unpack_exact_a(uint32_t w76, uint32_t w5_4, uint32_t lo, uint32_t hi, uint32_t w0_4,
                                               uint32_t (&a)[4]) {
    a[0] = (((w76 & 0x03030303u) << 6) | ((w5_4 & 0x01010101u) << 5) | ((lo & 0x0F0F0F0Fu) << 1) |
            (w0_4 & 0x01010101u)) ^ 0x80808080u;
    a[1] = ((((w76 >> 2) & 0x03030303u) << 6) | (((w5_4 >> 1) & 0x01010101u) << 5) | (((lo >> 4) & 0x0F0F0F0Fu) << 1) |
            ((w0_4 >> 1) & 0x01010101u)) ^ 0x80808080u;
    a[2] = ((((w76 >> 4) & 0x03030303u) << 6) | (((w5_4 >> 2) & 0x01010101u) << 5) | ((hi & 0x0F0F0F0Fu) << 1) |
            ((w0_4 >> 2) & 0x01010101u)) ^ 0x80808080u;
    a[3] = ((((w76 >> 6) & 0x03030303u) << 6) | (((w5_4 >> 3) & 0x01010101u) << 5) | (((hi >> 4) & 0x0F0F0F0Fu) << 1) |
            ((w0_4 >> 3) & 0x01010101u)) ^ 0x80808080u;
}

int cur_device();
std::mutex& vhead_mutex();

void fitq_plain8_vrescore_launch(int nb, const uint8_t* w, const float* s_row, float unit, FitqActBuf act, float* y,
                                 int n_out, int ncols, const FitqVheadScratch* vs, const int* col_from, cudaStream_t s);

}  // namespace basalt::kernels::fitq_vhead_detail
