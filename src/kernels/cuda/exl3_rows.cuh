// src/kernels/cuda/exl3_rows.cuh - the rows kernel of one rate: the trellis rows products on tensor cores for the EXL3
// rates (exl3_kernels.cu) and the PAIR1 ones (exl3_pair_rates.cu). exl3_pair_rows.cuh has the mixed-rate PAIR1 kernels.
// The trellis layout, the mul1 codebook and the tile order are ExLlamaV3's (exllamav3_ext/quant, commit
// bd1f519172406a9560bd5c90e61000691bb69a07; MIT, Copyright (c) 2025 Turboderp, see THIRD_PARTY_LICENSES).  The
// kernels are Basalt's own.
#pragma once

#include "exl3_rows_dev.cuh"

#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

struct RowsArgs {
    const unsigned long long* grp_ptr;
    const int32_t* grp_start;
    const int32_t* n_groups;
    ActRef x;            // [n_mat][cap][n_in] split: the entries' transformed inputs
    float* out;          // [n_mat][cap][n_out]: their inner products
    size_t mat_off;      // the first matrix in the blob
    size_t mat_stride;   // bytes from one matrix to the next
    long long cap;
    int n_mat, n_in, n_out;
    const int32_t* grp_idx = nullptr;      // null: groups 0..*n_groups-1; non-null: bucket indices
    const uint32_t* grp_mat_off = nullptr; // null: scalar mat_off; non-null: per-group byte offset
    int bucket_n = 0;                      // count of groups in grp_idx when grp_idx != nullptr
};

namespace {

// Grid (bands of every matrix, groups side by side), 32 NWARP threads: a block per band; a block row strides over
// the groups past the grid's.
template<int K2, int N, int NWARP, int W = 16>
__device__ __forceinline__ void exl3_rows_stage(const RowsArgs& a, unsigned bx, unsigned by,
                                                float (*part)[8][16], uint32_t (*wsmem)[2][4][32]) {
    constexpr int TW = tile_words<K2, N>();
    const int bands = a.n_out / 16, m = bx / bands, band = bx % bands, kt_n = a.n_in / 16;
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    float* om = a.out + (size_t) m * a.cap * a.n_out;
    const int ng = a.grp_idx ? a.bucket_n : *a.n_groups;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = a.n_in / kHad;
    const int b0 = warp * nb / NWARP, b1 = (warp + 1) * nb / NWARP;
    pdl_launch_dependents();
    bool preloaded = false;
    if constexpr (N > 0 && !kRowsStaged) {
        (void) lane; (void) b0; (void) b1;
    } else if constexpr (N > 0) {
        if ((int) by < ng && b0 < b1) {
            const int g0 = a.grp_idx ? a.grp_idx[by] : (int) by;
            if (a.grp_start[g0] < a.grp_start[g0 + 1]) {
                const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g0] : a.mat_off;
                const uint32_t* t0 = (const uint32_t*) (a.grp_ptr[g0] + moff + m * a.mat_stride) +
                                     band_words<K2, N>(band, kt_n) + (size_t) (8 * b0) * tile_stride<K2, N>();
                rows_issue_half_ca4(wsmem[warp][0], t0, TW, (int) tile_stride<K2, N>(), lane);
                preloaded = true;
            }
        }
    } else if ((int) by < ng) {
        const int g0 = a.grp_idx ? a.grp_idx[by] : (int) by;
        const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g0] : a.mat_off;
        const char* t0 = (const char*) (a.grp_ptr[g0] + moff + m * a.mat_stride) +
                         band_words<K2, N>(band, kt_n) * sizeof(uint32_t);
        for (int o = 128 * threadIdx.x; o < kt_n * tile_stride<K2, N>() * 4; o += 128 * blockDim.x)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(t0 + o));
    }
    pdl_wait();
    for (int bi = by; bi < ng; bi += gridDim.y) {
        const int g = a.grp_idx ? a.grp_idx[bi] : bi;
        const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g] : a.mat_off;
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff + m * a.mat_stride) +
                                band_words<K2, N>(band, kt_n);
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        const bool more_groups = bi + (int) gridDim.y < ng;
        for (int e = e0; e < e1; e += 8)
            band_entries<K2, N, NWARP, W>(tiles, xm, (size_t) e, min(8, e1 - e), a.n_in, om + (size_t) e * a.n_out,
                                          a.n_out, band, part, wsmem, preloaded && (bi == (int) by) && (e == e0),
                                          e + 8 < e1 || more_groups);
    }
}

template<int K2, int N, int NWARP, int W = 16>
__global__ void __launch_bounds__(32 * NWARP, N > 0 ? (NWARP == 4 ? 6 : (NWARP == 5 ? 4 : (NWARP == 6 ? 4 : 3))) : 1)
exl3_rows_kernel(RowsArgs a) {
    __shared__ float part[NWARP][8][16];
    __shared__ uint32_t wsmem[N > 0 ? NWARP : 1][2][4][32];
    exl3_rows_stage<K2, N, NWARP, W>(a, blockIdx.x, blockIdx.y, part, wsmem);
}

}  // namespace
}  // namespace basalt::kernels
