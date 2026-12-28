// src/kernels/cuda/exl3_pair.cuh - the PAIR1 products as exl3_kernels.cu launches them: the mixed-rate ones' arguments and
// launches, one source file for each warp count (exl3_pair_w<NWARP>.cu), and those of one rate (exl3_pair_rates.cu).
// The trellis layout, the mul1 codebook and the tile order are ExLlamaV3's (exllamav3_ext/quant, commit
// bd1f519172406a9560bd5c90e61000691bb69a07; MIT, Copyright (c) 2025 Turboderp, see THIRD_PARTY_LICENSES).  The
// kernels are Basalt's own.
#pragma once

#include "exl3_act.cuh"

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/exl3_kernels.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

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

// A grid of NWARP warps a block over 16-row bands, or with `bands` over pairs of them. low_rate: every rate is at most
// 42; wspec: the one window width of the launch's rates (16 or 18), 0 for both.
template<int NWARP>
void launch_pair(const PairV8Args& a, dim3 grid, bool bands, bool low_rate, int wspec, cudaStream_t s);
/// Built for four and five warps only (exl3_expert_v8_dev_supported).
template<int NWARP>
void launch_pair(const PairV8DevArgs& a, dim3 grid, bool bands, cudaStream_t s);
/// Loads the file's kernels on the current device.
template<int NWARP>
void load_pair();

/// One PAIR1 rate over a's groups: a block a 16-row band.
struct RowsArgs;
void launch_pair_rate(int n, int window, dim3 grid, cudaStream_t s, const RowsArgs& a);
void load_pair_rates();

}  // namespace basalt::kernels
