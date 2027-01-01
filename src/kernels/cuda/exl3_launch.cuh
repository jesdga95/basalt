// src/kernels/cuda/exl3_launch.cuh - the launch helpers of exl3_kernels.cu: the rate tables, the rows launches, the
// choice among exl3_pair.cuh's PAIR1 launches and the dequantizer launch.
#pragma once

#include "exl3_mul1_band_pair.cuh"
#include "exl3_dequant.cuh"
#include "exl3_pair.cuh"
#include "exl3_rows.cuh"

#include "basalt/kernels/cuda_launch.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
namespace {

#define EXL3_RATES(X) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(10) X(12) X(14) X(16)
#define EXL3_ROWS_FALLBACK_RATES(X) X(2) X(3) X(4) X(5) X(10) X(12) X(14) X(16)
// a band's warps: five where the input's 128-value blocks split evenly over them, six for a 768-wide input (nb == 6), else eight
template<int NWARP>
void launch_rows_w(int k2, dim3 grid, cudaStream_t s, const RowsArgs& a) {
    if (k2 == 6 || k2 == 7 || k2 == 8) {
        const int pbands_total = a.n_mat * (a.n_out / 32);
        const bool use_bp = (a.n_out % 32 == 0) && ((long long) pbands_total * grid.y >= 256) &&
                            (pbands_total >= 64 || (long long) pbands_total * grid.y >= 512);
        const dim3 g2(use_bp ? (unsigned) pbands_total : grid.x, grid.y);
        switch (k2) {
#define XM(K2)                                                                                               \
    case K2:                                                                                                 \
        if (use_bp) launch_pdl(exl3_mul1_bands_kernel<K2, NWARP, 2>, g2, dim3(32 * NWARP), 0, s, a);        \
        else launch_pdl(exl3_mul1_bands_kernel<K2, NWARP, 1>, g2, dim3(32 * NWARP), 0, s, a);               \
        break;
            XM(6) XM(7) XM(8)
#undef XM
        }
        return;
    }
    switch (k2) {
#define X(K2) case K2: launch_pdl(exl3_rows_kernel<K2, 0, NWARP>, grid, dim3(32 * NWARP), 0, s, a); break;
        EXL3_ROWS_FALLBACK_RATES(X)
#undef X
        default: basalt::log::error("basalt", "exl3_expert_grouped: bitrate %d/2", k2); std::exit(1);
    }
}

void launch_rows(int k2, dim3 grid, cudaStream_t s, const RowsArgs& a) {
    const int nb = a.n_in / kHad;
    if (nb % 5 == 0) launch_rows_w<5>(k2, grid, s, a);
    else if (nb % 8 == 0) launch_rows_w<8>(k2, grid, s, a);
    else if (nb == 6) launch_rows_w<6>(k2, grid, s, a);
    else launch_rows_w<8>(k2, grid, s, a);
}

int pair_v8_warps(int n_in) {
    const int nb = n_in / kHad;
    return nb % 4 == 0 ? 4 : nb % 5 == 0 ? 5 : nb % 6 == 0 ? 6 : 8;
}
// launch_pair with the warps the input width takes
template<class... Rest>
void launch_pair_warps(const PairV8Args& a, Rest... rest) {
    switch (pair_v8_warps(a.n_in)) {
        case 4: launch_pair<4>(a, rest...); break;
        case 5: launch_pair<5>(a, rest...); break;
        case 6: launch_pair<6>(a, rest...); break;
        default: launch_pair<8>(a, rest...); break;
    }
}

// every entry point starts with this (exl3_pair.cuh's files are modules of their own)
void load_modules() { cuda_launch::load_together<load_pair<4>, load_pair<5>, load_pair<6>, load_pair<8>, load_pair_rates>(); }

// Minimum band-pair grid size for full-GPU occupancy: 512 blocks on high-SM cards, scaled to 8 blocks/SM
// (floor 192) on smaller peer GPUs so 2-3 expert batches still take the cp.async band-pair path.
inline long long pair_v8_bp_min_blocks() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 512;
    static std::atomic<int> sm_cache[64] = {};
    int sm = sm_cache[dev].load(std::memory_order_relaxed);
    if (sm == 0) {
        if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sm <= 0) return 512;
        sm_cache[dev].store(sm, std::memory_order_relaxed);
    }
    const long long scaled = (long long) sm * 8;
    return scaled < 512 ? (scaled < 192 ? 192 : scaled) : 512;
}

void dispatch_pair_v8(const PairV8Args& a, bool low_rate, int wspec, bool force_band_pair, cudaStream_t s) {
    // Use the band-pair cp.async kernel whenever the band-pair grid stays populated (>= bp_min blocks), or when the
    // caller's combined mixed-window batch already fills that grid (a small per-window subset must not silently drop
    // to the rows kernel). The rows kernel remains the fallback for genuinely small batches / non-32-multiple shapes.
    const int gy = a.total_groups > 65535 ? 65535 : a.total_groups;
    const long long bp_min = pair_v8_bp_min_blocks();
    const bool use_band_pair =
        (a.n_out % 32 == 0) && gy > 0 && (force_band_pair || ((long long) a.n_mat * (a.n_out / 32) * gy >= bp_min));
    if (use_band_pair && !low_rate && wspec == 0) {
        for (int i = 0; i < a.n_buckets; ++i) {
            if (a.buckets[i].window == cpu::kStqPairW18Window) {
                basalt::log::error("basalt", "dispatch_pair_v8: W18 bucket reached WSPEC=0 band-pair kernel");
                std::exit(1);
            }
        }
    }
    const dim3 grid((unsigned) (a.n_mat * (a.n_out / (use_band_pair ? 32 : 16))), (unsigned) gy);
    launch_pair_warps(a, grid, use_band_pair, low_rate, wspec, s);
}

bool try_launch_pair_v8(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* grp_idx,
                        const uint32_t* grp_mat_off, const Exl3RateBucket* buckets, int n_buckets, const ActRef& x,
                        float* out, long long cap, int n_mat, int n_in, int n_out, cudaStream_t s) {
    struct BI {
        int n;
        uint32_t window;
        int off, count;
        size_t up_off;
        uint32_t mult, mask0, mask1;
    };
    BI infos[kMaxPairV8Buckets];
    int ninfo = 0, low_c = 0, h16_c = 0, h18_c = 0;
    for (int bi = 0; bi < n_buckets; ++bi) {
        const Exl3RateBucket& b = buckets[bi];
        if (b.count <= 0) continue;
        if (!cpu::stq_pair_supported(b.type)) return false;
        const int n = cpu::stq_pair_n(b.type);
        const int window = cpu::stq_pair_window(b.type);
        const int ki = (n - cpu::kStqPairMinN) / 2;
        if (ki < 0 || ki >= 25 || ninfo >= kMaxPairV8Buckets) return false;
        const PairRow pr = kPairRows[ki];
        infos[ninfo++] = {n, (uint32_t) window, b.off, b.count, b.up_off, pr.mult, pr.mask0, pair_mask1_rot3(pr)};
        if (n <= 42) low_c += b.count;
        else if (window == cpu::kStqPairW18Window) h18_c += b.count;
        else h16_c += b.count;
    }
    const int high_c = h16_c + h18_c, total = low_c + high_c;
    if (ninfo < 1 || total <= 0) return false;

    auto init_args = [&]() {
        PairV8Args a;   // all fields except buckets/total_groups/n_buckets are set below; no zero-fill copy needed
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
    auto add_bucket = [&](PairV8Args& a, int& pos, int& nb, const BI& in) {
        a.buckets[nb++] = {pos, pos + in.count, in.off, in.n, in.window, in.up_off, in.mult, in.mask0, in.mask1};
        pos += in.count;
    };

    const int gy_tot = total > 65535 ? 65535 : total;
    const bool bp_geom = n_out % 32 == 0;
    const long long bp_min = pair_v8_bp_min_blocks();
    const bool bp_total = bp_geom && ((long long) n_mat * (n_out / 32) * gy_tot >= bp_min);
    if (!bp_total) {
        // One v8 rows kernel over all buckets (it handles W16/W18 buckets together); no band-pair grid to populate.
        PairV8Args a = init_args();
        int pos = 0, nb = 0;
        for (int i = 0; i < ninfo; ++i) add_bucket(a, pos, nb, infos[i]);
        a.total_groups = pos;
        a.n_buckets = nb;
        dispatch_pair_v8(a, high_c == 0, 16, false, s);
        return true;
    }

    // Carrying both W16 and W18 extractors in WSPEC=0 spills 88 bytes/thread on SM120 / CUDA 13.5 even at 4 warps.
    // Keep W16 and W18 in separate launches without changing the occupancy target.
    const bool split_windows = h18_c && (low_c || h16_c);
    auto launch_subset = [&](int which, bool low_rate, int wspec) {
        PairV8Args a = init_args();
        int pos = 0, nb = 0;
        for (int i = 0; i < ninfo; ++i) {
            const BI& in = infos[i];
            const int cat = in.n <= 42 ? 0 : (in.window == cpu::kStqPairW18Window ? 2 : 1);
            if (which & (1 << cat)) add_bucket(a, pos, nb, in);
        }
        if (nb == 0) return;
        a.total_groups = pos;
        a.n_buckets = nb;
        dispatch_pair_v8(a, low_rate, wspec, split_windows, s);
    };

    const int low_gy = low_c > 65535 ? 65535 : low_c;
    const int high_gy = high_c > 65535 ? 65535 : high_c;
    // Splitting off the compact LOW_RATE kernel only pays when the low subset alone fills the GPU (long prefill
    // batches). Warm short-decode windows (few experts) stay in one band-pair launch so every kernel keeps full
    // occupancy; splitting a 4-expert subset into its own kernel costs more than the compact stage saves.
    const long long blocks_low = (long long) n_mat * (n_out / 32) * low_gy;
    const long long blocks_high = (long long) n_mat * (n_out / 32) * high_gy;
    const bool split_low = low_c > 0 && high_c > 0 && blocks_low >= 1024 && blocks_high >= 512;

    if (split_windows) {
        launch_subset(1 | 2, h16_c == 0, low_c ? 0 : 16);
        launch_subset(4, false, 18);
    } else if (high_c == 0) {
        launch_subset(1, true, 16);   // all low: compact LOW_RATE kernel
    } else if (h18_c == 0) {
        // All W16 windows (low and/or high): pure high-rate batches take the single-window W16 specialization; a
        // low-rate subset keeps LOW_RATE when large, otherwise rides the mixed kernel (KIND=1 handling) in one
        // launch so warm decode stays at full occupancy.
        if (split_low) {
            launch_subset(1, true, 16);
            launch_subset(2, false, 16);
        } else if (low_c > 0) {
            launch_subset(1 | 2, false, 0);
        } else {
            launch_subset(2, false, 16);
        }
    } else {
        launch_subset(4, false, 18);  // pure W18: single-window specialized kernel (mixed W18 is handled by split_windows)
    }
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
    load_modules();
    if (cpu::stq_pair_supported(type)) {   // PAIR1: the same launch, the pair codebook and the pair-major tile order
        const int n = cpu::stq_pair_n(type);
        const PairRow r = kPairRows[(n - cpu::kStqPairMinN) / 2];
        const DqPair p{n, (1u << cpu::stq_pair_window(type)) - 1u, r.mult, r.mask0, pair_mask1_rot3(r)};
        exl3_dequant_pair_kernel<<<(unsigned) base, kDqT, 0, s>>>(a, p);
        check("exl3 dequantizer");
        return;
    }
    switch (cpu::exl3_k2(type)) {
#define X(K2)                                                                                 \
    case K2:                                                                                  \
        exl3_dequant_kernel<K2><<<(unsigned) base, kDqT, 0, s>>>(a);                           \
        break;
        EXL3_RATES(X)
#undef X
        default: basalt::log::error("basalt", "exl3 dequantizer: type %d", type); std::exit(1);
    }
    check("exl3 dequantizer");
}

}  // namespace
}  // namespace basalt::kernels
