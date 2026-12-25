// src/kernels/cuda/exl3_rows.cuh - the rows kernels of exl3_kernels.cu: the trellis rows products on tensor cores for
// the EXL3 rates and the multi-rate PAIR1 kernels.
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
namespace {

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
    if constexpr (N > 0) {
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

// Single-dispatch multi-rate PAIR1 kernel for exl3_expert_grouped_v8: fuses all PAIR1 rate buckets of one
// matrix pass (GU or Down) into one grid (n_mat * bands, total_groups). Every block owns one expert `g`, so
// rate N, window (16 or 18) and PairRow are block-uniform (0% warp divergence); N <= 42 (KIND=1, NW=2) and
// N >= 44 (KIND=2, NW=4) execute concurrently across different SMs.
constexpr int kMaxPairV8Buckets = cpu::kStqPairRateCount;

struct PairV8Bucket {
    int32_t off;       // cumulative group start in [0 .. total_groups)
    int32_t end;       // cumulative group end in [0 .. total_groups)
    int32_t idx_off;   // start offset in grp_idx[] (= Exl3RateBucket::off)
    int32_t n;         // PAIR1 rate N in 16..64 (even)
    uint32_t window;   // codeword window width: 16 (W16) or 18 (W18)
    size_t up_off;     // gate->up byte stride (GU only; 0 for Down)
    uint32_t mult;     // pre-resolved PAIR1 multiplier
    uint32_t mask0;    // pre-resolved PAIR1 mask0
    uint32_t mask1;    // pre-resolved PAIR1 mask1 (half-swapped for rot == 19 -> always rot == 3)
};

struct PairV8Args {
    const unsigned long long* grp_ptr;
    const int32_t* grp_start;
    const int32_t* grp_idx;
    const uint32_t* grp_mat_off;   // nullptr for GU, grp_down_off for Down
    ActRef x;
    float* out;
    long long cap;
    int n_mat, n_in, n_out;
    int total_groups;
    int n_buckets;
    PairV8Bucket buckets[kMaxPairV8Buckets];
};
static_assert(sizeof(PairV8Args) <= 4096, "PairV8Args must stay under the CUDA by-value kernel parameter limit");

template<int NWARP>
__device__ __forceinline__ void exl3_pair_rows_v8_stage(const PairV8Args& a, unsigned bx, unsigned by,
                                                        float (*part)[8][16], uint32_t (*wsmem)[2][4][32]) {
    const int bands = a.n_out / 16, m = (int) bx / bands, band = (int) bx % bands, kt_n = a.n_in / 16;
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    float* om = a.out + (size_t) m * a.cap * a.n_out;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = a.n_in / kHad;
    const int b0 = warp * nb / NWARP, b1 = (warp + 1) * nb / NWARP;
    pdl_launch_dependents();
    bool preloaded = false;
    if ((int) by < a.total_groups && b0 < b1) {
        int bk_i = 0;
        while (bk_i + 1 < a.n_buckets && (int) by >= a.buckets[bk_i].end) ++bk_i;
        const PairV8Bucket& bk0 = a.buckets[bk_i];
        const int g0 = a.grp_idx[bk0.idx_off + ((int) by - bk0.off)];
        if (a.grp_start[g0] < a.grp_start[g0 + 1]) {
            const int n0 = bk0.n, W0 = n0 >> 1;
            const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g0] : (size_t) 0;
            const size_t bwords0 = (size_t) (band >> 1) * (size_t) kt_n * (size_t) n0 + (size_t) (band & 1) * (size_t) W0;
            const uint32_t* t0 = (const uint32_t*) (a.grp_ptr[g0] + moff + (size_t) m * bk0.up_off) + bwords0 +
                                 (size_t) (8 * b0) * (size_t) n0;
            rows_issue_half_ca4(wsmem[warp][0], t0, W0, n0, lane);
            preloaded = true;
        }
    }
    pdl_wait();
    for (int gi = (int) by; gi < a.total_groups; gi += (int) gridDim.y) {
        int bi = 0;
        while (bi + 1 < a.n_buckets && gi >= a.buckets[bi].end) ++bi;
        const PairV8Bucket& bk = a.buckets[bi];
        const int g = a.grp_idx[bk.idx_off + (gi - bk.off)];
        const int n = bk.n;
        const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g] : (size_t) 0;
        const size_t bwords = (size_t) (band >> 1) * (size_t) kt_n * (size_t) n + (size_t) (band & 1) * (size_t) (n >> 1);
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff + (size_t) m * bk.up_off) + bwords;
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        const bool more_groups = gi + (int) gridDim.y < a.total_groups;
        if (n <= 42) {
            for (int e = e0; e < e1; e += 8)
                band_entries_pair_dyn<1, NWARP, 16>(tiles, n, bk.mult, bk.mask0, bk.mask1, xm, (size_t) e,
                                                    min(8, e1 - e), a.n_in, om + (size_t) e * a.n_out, a.n_out,
                                                    band, part, wsmem, preloaded && (gi == (int) by) && (e == e0),
                                                    e + 8 < e1 || more_groups);
        } else if (bk.window == cpu::kStqPairW18Window) {
            band_entries_w18_static_dispatch<NWARP>(n, bk.mult, bk.mask0, bk.mask1, tiles, xm, e0, e1, a.n_in, om,
                                                    a.n_out, band, part, wsmem, preloaded && (gi == (int) by),
                                                    more_groups);
        } else {
            for (int e = e0; e < e1; e += 8)
                band_entries_pair_dyn<2, NWARP, 16>(tiles, n, bk.mult, bk.mask0, bk.mask1, xm, (size_t) e,
                                                    min(8, e1 - e), a.n_in, om + (size_t) e * a.n_out, a.n_out,
                                                    band, part, wsmem, preloaded && (gi == (int) by) && (e == e0),
                                                    e + 8 < e1 || more_groups);
        }
    }
}

template<int NWARP>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 4 ? 6 : (NWARP == 5 ? 4 : (NWARP == 6 ? 4 : 3))) exl3_pair_rows_v8_kernel(PairV8Args a) {
    __shared__ float part[NWARP][8][16];
    __shared__ uint32_t wsmem[NWARP][2][4][32];
    exl3_pair_rows_v8_stage<NWARP>(a, blockIdx.x, blockIdx.y, part, wsmem);
}

struct PairV8DevArgs {
    const unsigned long long* grp_ptr;
    const int32_t* grp_start;
    const int32_t* n_groups;
    const int32_t* ent_dst;
    const int32_t* ent_expert_ids;
    const Exl3ExpertDesc* descs;
    ActRef x;
    float* out;
    long long cap;
    int n_mat, n_in, n_out;
    int is_down;
};

template<int NWARP>
__device__ __forceinline__ void exl3_pair_rows_v8_dev_stage(const PairV8DevArgs& a, unsigned bx, unsigned by,
                                                            float (*part)[8][16], uint32_t (*wsmem)[2][4][32]) {
    const int bands = a.n_out / 16, m = (int) bx / bands, band = (int) bx % bands, kt_n = a.n_in / 16;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = a.n_in / kHad;
    pdl_launch_dependents();
    // Preload stage 0 of the first active group's band weights while waiting for exl3_in / exl3_mid to finish; the
    // plan arrays (n_groups, grp_start, ent_dst, ent_expert_ids, grp_ptr) and descriptors are immutable during the chain.
    bool preloaded = false;
    const int ng0 = *a.n_groups;
    const int b0p = warp * nb / NWARP, b1p = (warp + 1) * nb / NWARP;
    if ((int) by < ng0 && b0p < b1p) {
        const int e0 = a.grp_start[by];
        if (e0 < a.grp_start[by + 1]) {
            const int ex0 = a.ent_expert_ids[a.ent_dst[e0]];
            if (ex0 >= 0) {
                const Exl3ExpertDesc& d0 = a.descs[ex0];
                const int n0 = a.is_down ? (int) d0.d_n : (int) d0.gu_n;
                const int W0 = n0 >> 1;
                const size_t moff0 = a.is_down ? (size_t) d0.down_off : (size_t) m * (size_t) d0.up_off;
                const size_t bwords0 = (size_t) (band >> 1) * (size_t) kt_n * (size_t) n0 + (size_t) (band & 1) * (size_t) W0;
                const uint32_t* t0 = (const uint32_t*) (a.grp_ptr[by] + moff0) + bwords0 +
                                     (size_t) (8 * b0p) * (size_t) n0;
                rows_issue_half_ca4(wsmem[warp][0], t0, W0, n0, lane);
                preloaded = true;
            }
        }
    }
    pdl_wait();
    const int ng = *a.n_groups;
    for (int g = (int) by; g < ng; g += (int) gridDim.y) {
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        if (e0 >= e1) continue;
        const int ex = a.ent_expert_ids[a.ent_dst[e0]];
        if (ex < 0) continue;
        const Exl3ExpertDesc& d = a.descs[ex];
        const int n = a.is_down ? (int) d.d_n : (int) d.gu_n;
        const int window = a.is_down ? (int) d.d_window : (int) d.gu_window;
        const uint32_t mult = a.is_down ? d.d_mult : d.gu_mult;
        const uint32_t mask0 = a.is_down ? d.d_mask0 : d.gu_mask0;
        const uint32_t mask1 = a.is_down ? d.d_mask1 : d.gu_mask1;
        const size_t moff = a.is_down ? (size_t) d.down_off : (size_t) m * (size_t) d.up_off;
        const size_t bwords = (size_t) (band >> 1) * (size_t) kt_n * (size_t) n + (size_t) (band & 1) * (size_t) (n >> 1);
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff) + bwords;
        const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                        a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
        float* om = a.out + (size_t) m * a.cap * a.n_out;
        const bool more_groups = g + (int) gridDim.y < ng;
        if (n <= 42) {
            for (int e = e0; e < e1; e += 8)
                band_entries_pair_dyn<1, NWARP, 16>(tiles, n, mult, mask0, mask1, xm, (size_t) e,
                                                    min(8, e1 - e), a.n_in, om + (size_t) e * a.n_out, a.n_out,
                                                    band, part, wsmem, preloaded && (g == (int) by) && (e == e0),
                                                    e + 8 < e1 || more_groups);
        } else if (window == cpu::kStqPairW18Window) {
            band_entries_w18_static_dispatch<NWARP>(n, mult, mask0, mask1, tiles, xm, e0, e1, a.n_in, om, a.n_out,
                                                    band, part, wsmem, preloaded && (g == (int) by), more_groups);
        } else {
            for (int e = e0; e < e1; e += 8)
                band_entries_pair_dyn<2, NWARP, 16>(tiles, n, mult, mask0, mask1, xm, (size_t) e,
                                                    min(8, e1 - e), a.n_in, om + (size_t) e * a.n_out, a.n_out,
                                                    band, part, wsmem, preloaded && (g == (int) by) && (e == e0),
                                                    e + 8 < e1 || more_groups);
        }
    }
}

template<int NWARP>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 4 ? 6 : (NWARP == 5 ? 4 : (NWARP == 6 ? 4 : 3))) exl3_pair_rows_v8_dev_kernel(
    PairV8DevArgs a) {
    // CUDA 13.3 spills one register per thread at five warps. Use spare shared memory within the launch bounds.
    if constexpr (NWARP == 5) asm volatile(".pragma \"enable_smem_spilling\";");
    __shared__ float part[NWARP][8][16];
    __shared__ uint32_t wsmem[NWARP][2][4][32];
    exl3_pair_rows_v8_dev_stage<NWARP>(a, blockIdx.x, blockIdx.y, part, wsmem);
}


}  // namespace
}  // namespace basalt::kernels
