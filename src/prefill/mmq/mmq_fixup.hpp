// SPDX-License-Identifier: MIT
// The stream-k fix-up of an MMQ launch: adds the partial sums of the tiles two blocks shared to dst.  It works on float
// sums alone, so one kernel a tile width serves every weight format (mmq_fixup.cu).
// From ggml-cuda/mmq.cuh of llama.cpp commit 3cf03257f219afbe7334045ff7c6a06ac68c627d (https://github.com/ggml-org/llama.cpp).
// Copyright (c) 2023-2026 The ggml authors.  MIT licence: see THIRD_PARTY_LICENSES.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace mmq_fixup {

// The tile a launch must have: rows of a tile (I) and threads of a block.
inline constexpr int kTileRows = 128, kTileThreads = 256;

// The uint3 values are the divisors of fastdiv (init_fastdiv_values).
struct Args {
    const int32_t* ids_dst;
    const int32_t* expert_bounds;
    float* dst;
    const float* tmp_last_tile;     // the blocks' unfinished tiles
    uint3 blocks_per_ne00;
    int blocks_per_iter;            // weight blocks a K step takes, a power of two
    int nrows_x, ncols_dst, stride_col_dst;
    uint3 nchannels_y;
    int stride_channel_dst;
    uint3 nsamples_y;
    int stride_sample_dst;
    uint3 ntx;
};

// J: the launch's tile width; blocks: the blocks of its grid.
void launch(int J, const Args& a, int blocks, cudaStream_t stream);

// Loads the kernel of tile width J on the current device.
void load(int J);

}  // namespace mmq_fixup
