// src/kernels/cuda/exl3_launch.cuh - the launch helpers of exl3_kernels.cu: the rate tables, the rows and pair rows
// launches, the multi-rate PAIR1 launch and the dequantizer launch.
#pragma once

#include "exl3_band_pair.cuh"
#include "exl3_dequant.cuh"
#include "exl3_rows.cuh"

#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
namespace {

#define EXL3_RATES(X) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(10) X(12) X(14) X(16)
#define STQ_PAIR_RATES(X) X(16) X(18) X(20) X(22) X(24) X(26) X(28) X(30) X(32) X(34) X(36) X(38) X(40) X(42) \
                          X(44) X(46) X(48) X(50) X(52) X(54) X(56) X(58) X(60) X(62) X(64)

// a band's warps: five where the input's 128-value blocks split evenly over them, else eight
template<int NWARP>
void launch_rows_w(int k2, dim3 grid, cudaStream_t s, const RowsArgs& a) {
    switch (k2) {
#define X(K2) case K2: launch_pdl(exl3_rows_kernel<K2, 0, NWARP>, grid, dim3(32 * NWARP), 0, s, a); break;
        EXL3_RATES(X)
#undef X
        default: basalt::log::error("basalt", "exl3_expert_grouped: bitrate %d/2", k2); std::exit(1);
    }
}

template<int NWARP>
void launch_pair_rows_w(int n, dim3 grid, cudaStream_t s, const RowsArgs& a) {
    switch (n) {
#define X(N) case N: launch_pdl(exl3_rows_kernel<0, N, NWARP>, grid, dim3(32 * NWARP), 0, s, a); break;
        STQ_PAIR_RATES(X)
#undef X
        default: basalt::log::error("basalt", "exl3_expert_grouped: PAIR1 rate %d", n); std::exit(1);
    }
}

void launch_rows(int k2, dim3 grid, cudaStream_t s, const RowsArgs& a) {
    const int nb = a.n_in / kHad;
    if (nb % 5 == 0) launch_rows_w<5>(k2, grid, s, a);
    else launch_rows_w<8>(k2, grid, s, a);
}

void launch_pair_rows(int n, dim3 grid, cudaStream_t s, const RowsArgs& a) {
    const int nb = a.n_in / kHad;
    if (nb % 4 == 0) launch_pair_rows_w<4>(n, grid, s, a);
    else if (nb % 5 == 0) launch_pair_rows_w<5>(n, grid, s, a);
    else launch_pair_rows_w<8>(n, grid, s, a);
}

template<int NWARP>
void launch_pair_v8_w(const dim3& grid, cudaStream_t s, const PairV8Args& a, bool use_band_pair, bool low_rate) {
    if (use_band_pair) {
        if (low_rate) launch_pdl(exl3_pair_bands_v8_kernel<NWARP, true>, grid, dim3(32 * NWARP), 0, s, a);
        else launch_pdl(exl3_pair_bands_v8_kernel<NWARP, false>, grid, dim3(32 * NWARP), 0, s, a);
    } else {
        launch_pdl(exl3_pair_rows_v8_kernel<NWARP>, grid, dim3(32 * NWARP), 0, s, a);
    }
}

void dispatch_pair_v8(const PairV8Args& a, bool low_rate, cudaStream_t s) {
    // Use the zero-spill band-pair cp.async kernel whenever the band-pair grid stays well-populated (>= 512 blocks).
    const int gy = a.total_groups > 65535 ? 65535 : a.total_groups;
    const bool use_band_pair = (a.n_out % 32 == 0) && ((long long) a.n_mat * (a.n_out / 32) * gy >= 512);
    const dim3 grid((unsigned) (a.n_mat * (a.n_out / (use_band_pair ? 32 : 16))), (unsigned) gy);
    const int nb = a.n_in / kHad;
    if (nb % 4 == 0) launch_pair_v8_w<4>(grid, s, a, use_band_pair, low_rate);
    else if (nb % 5 == 0) launch_pair_v8_w<5>(grid, s, a, use_band_pair, low_rate);
    else launch_pair_v8_w<8>(grid, s, a, use_band_pair, low_rate);
}

bool try_launch_pair_v8(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* grp_idx,
                        const uint32_t* grp_mat_off, const Exl3RateBucket* buckets, int n_buckets, const ActRef& x,
                        float* out, long long cap, int n_mat, int n_in, int n_out, cudaStream_t s) {
    int n_active = 0, low_groups = 0, high_groups = 0;
    for (int bi = 0; bi < n_buckets; ++bi) {
        if (buckets[bi].count <= 0) continue;
        if (!cpu::stq_pair_supported(buckets[bi].type)) return false;
        ++n_active;
        if (cpu::stq_pair_n(buckets[bi].type) <= 42) low_groups += buckets[bi].count;
        else high_groups += buckets[bi].count;
    }
    const int total = low_groups + high_groups;
    if (n_active < 1 || n_active > kMaxPairV8Buckets || total <= 0) return false;

    auto init_args = [&]() {
        PairV8Args a{};
        a.grp_ptr = grp_ptr;
        a.grp_start = grp_start;
        a.grp_idx = grp_idx;
        a.grp_mat_off = grp_mat_off;
        a.x = x;
        a.out = out;
        a.cap = cap;
        a.n_mat = n_mat;
        a.n_in = n_in;
        a.n_out = n_out;
        return a;
    };

    // In mixed KIND=1/KIND=2 batches, partition into a LOW_RATE launch and a FULL/rows launch whenever the KIND=1
    // subset alone populates the band-pair grid (>= 512 blocks), avoiding a full-batch fallback on a few high-rate
    // experts.
    const int low_gy = low_groups > 65535 ? 65535 : low_groups;
    const bool split_mixed =
        (low_groups > 0 && high_groups > 0) && (n_out % 32 == 0) && ((long long) n_mat * (n_out / 32) * low_gy >= 512);
    if (split_mixed) {
        PairV8Args a_low = init_args();
        PairV8Args a_high = init_args();
        int lpos = 0, hpos = 0, lbi = 0, hbi = 0;
        for (int bi = 0; bi < n_buckets; ++bi) {
            const Exl3RateBucket& b = buckets[bi];
            if (b.count <= 0) continue;
            const int n = cpu::stq_pair_n(b.type);
            const int ki = (n - cpu::kStqPairMinN) / 2;
            if (ki < 0 || ki >= kMaxPairV8Buckets) return false;
            const PairRow pr = kPairRows[ki];
            if (n <= 42) {
                a_low.buckets[lbi++] = {lpos, lpos + b.count, b.off, n, b.up_off, pr.mult, pr.mask0, pair_mask1_rot3(pr)};
                lpos += b.count;
            } else {
                a_high.buckets[hbi++] = {hpos, hpos + b.count, b.off, n, b.up_off, pr.mult, pr.mask0, pair_mask1_rot3(pr)};
                hpos += b.count;
            }
        }
        a_low.total_groups = lpos;
        a_low.n_buckets = lbi;
        a_high.total_groups = hpos;
        a_high.n_buckets = hbi;
        dispatch_pair_v8(a_low, true, s);
        dispatch_pair_v8(a_high, false, s);
        return true;
    }

    PairV8Args a = init_args();
    a.total_groups = total;
    int pos = 0, out_bi = 0;
    for (int bi = 0; bi < n_buckets; ++bi) {
        const Exl3RateBucket& b = buckets[bi];
        if (b.count <= 0) continue;
        const int n = cpu::stq_pair_n(b.type);
        const int ki = (n - cpu::kStqPairMinN) / 2;
        if (ki < 0 || ki >= kMaxPairV8Buckets) return false;
        const PairRow pr = kPairRows[ki];
        a.buckets[out_bi++] = {pos, pos + b.count, b.off, n, b.up_off, pr.mult, pr.mask0, pair_mask1_rot3(pr)};
        pos += b.count;
    }
    a.n_buckets = out_bi;
    dispatch_pair_v8(a, high_groups == 0, s);
    return true;
}

size_t al256(size_t n) { return (n + 255) & ~(size_t) 255; }

// Matrices of one type in the original basis: matrix m's row r is dst row (r * row_mul + row_add), n_in values, laid
// out as one flat list of (input block, output block) tiles.
void dequant_matrices(int type, DqArgs& a, int nm, cudaStream_t s) {
    int base = 0;
    for (int i = 0; i < nm; ++i) {
        DqMat& M = a.m[i];
        M.nkb = M.n_in / kHad;
        M.blocks = M.nkb * (M.n_out / kHad);
        M.base = base;
        base += M.blocks;
    }
    a.nm = nm;
    if (base <= 0) return;
    if (cpu::stq_pair_supported(type)) {   // PAIR1: the same launch, the pair codebook and the pair-major tile order
        switch (cpu::stq_pair_n(type)) {
#define X(N)                                                                                        \
    case N:                                                                                         \
        set_smem<0, N>();                                                                           \
        exl3_dequant_kernel<0, N><<<(unsigned) base, kDqT, kDqSmem, s>>>(a);                        \
        break;
            STQ_PAIR_RATES(X)
#undef X
            default: basalt::log::error("basalt", "exl3 dequantizer: PAIR1 type %d", type); std::exit(1);
        }
        check("exl3 dequantizer");
        return;
    }
    switch (cpu::exl3_k2(type)) {
#define X(K2)                                                                                 \
    case K2:                                                                                  \
        set_smem<K2, 0>();                                                                    \
        exl3_dequant_kernel<K2, 0><<<(unsigned) base, kDqT, kDqSmem, s>>>(a);                 \
        break;
        EXL3_RATES(X)
#undef X
        default: basalt::log::error("basalt", "exl3 dequantizer: type %d", type); std::exit(1);
    }
    check("exl3 dequantizer");
}

// Device-driven batch dequantization directly to block_mxfp8 (grid dim3(n_mats * tiles_per_mat, chunk <= 65535)).
void dequant_matrices_mxfp8(int type, const DqMxfp8Args& a, int n, cudaStream_t s) {
    if (n <= 0 || a.tiles_per_mat <= 0 || a.n_mats <= 0) return;
    const unsigned gx = (unsigned) (a.n_mats * a.tiles_per_mat);
    for (int off = 0; off < n; off += 65535) {
        const int chunk = n - off > 65535 ? 65535 : n - off;
        DqMxfp8Args ca = a;
        ca.blobs = a.blobs + off;
        ca.bounds = a.bounds ? a.bounds + off : nullptr;
        ca.dst = a.dst + (size_t) off * a.mat_stride;
        const dim3 grid(gx, (unsigned) chunk);
        if (cpu::stq_pair_supported(type)) {
            switch (cpu::stq_pair_n(type)) {
#define X(N)                                                                                        \
    case N:                                                                                         \
        set_smem_mxfp8<0, N>();                                                                     \
        exl3_dequant_mxfp8_kernel<0, N><<<grid, kDqT, kDqSmem, s>>>(ca);                            \
        break;
                STQ_PAIR_RATES(X)
#undef X
                default: basalt::log::error("basalt", "exl3 dequantizer mxfp8: PAIR1 type %d", type); std::exit(1);
            }
            check("exl3 dequantizer mxfp8");
            continue;
        }
        switch (cpu::exl3_k2(type)) {
#define X(K2)                                                                                       \
    case K2:                                                                                        \
        set_smem_mxfp8<K2, 0>();                                                                    \
        exl3_dequant_mxfp8_kernel<K2, 0><<<grid, kDqT, kDqSmem, s>>>(ca);                           \
        break;
            EXL3_RATES(X)
#undef X
            default: basalt::log::error("basalt", "exl3 dequantizer mxfp8: type %d", type); std::exit(1);
        }
        check("exl3 dequantizer mxfp8");
    }
}

}  // namespace
}  // namespace basalt::kernels
