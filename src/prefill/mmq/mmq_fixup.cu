// SPDX-License-Identifier: MIT
// See mmq_fixup.hpp.
#include "mmq_fixup.hpp"

#include "mmq_common.cuh"

#include <type_traits>

namespace mmq_fixup {
namespace {

template <int J>
__launch_bounds__(kTileThreads / 2, 1)
__global__ void stream_k_fixup(const Args a) {
    constexpr int warp_size = 32, nwarps = kTileThreads / 2 / warp_size, I = kTileRows;
    float* dst = a.dst;
    float sum[J / nwarps] = {0.0f};
    const int i = blockIdx.y*warp_size + threadIdx.x;

    const int nty = (a.nrows_x + I - 1) / I;

    const int bidx0 = blockIdx.x;

    // kbc == k block continuous, current index in continuous ijk space.
    int kbc0      = int64_t(blockIdx.x)    *(a.nsamples_y.z*a.nchannels_y.z*a.ntx.z*nty*a.blocks_per_ne00.z) / gridDim.x;
    int kbc0_stop = int64_t(blockIdx.x + 1)*(a.nsamples_y.z*a.nchannels_y.z*a.ntx.z*nty*a.blocks_per_ne00.z) / gridDim.x;

    kbc0      -= fastmodulo(kbc0,      a.blocks_per_ne00) & (a.blocks_per_iter - 1);
    kbc0_stop -= fastmodulo(kbc0_stop, a.blocks_per_ne00) & (a.blocks_per_iter - 1);

    const bool did_not_have_any_data   = kbc0 == kbc0_stop;
    const bool wrote_beginning_of_tile = fastmodulo(kbc0, a.blocks_per_ne00) == 0;
    const bool did_not_write_last      = fastdiv(kbc0, a.blocks_per_ne00) == fastdiv(kbc0_stop, a.blocks_per_ne00) && fastmodulo(kbc0_stop, a.blocks_per_ne00) != 0;
    if (did_not_have_any_data || wrote_beginning_of_tile || did_not_write_last) {
        return;
    }

    bool any_fixup = false;

    // Iterate over previous blocks and sum up partial sums written to fixup buffer.
    // All CUDA blocks that get here must have a previous block that needs a fixup.
    int bidx = bidx0 - 1;
    int kbc_stop = kbc0;
    while(true) {
        int kbc = int64_t(bidx)*(a.nsamples_y.z*a.nchannels_y.z*a.ntx.z*nty*a.blocks_per_ne00.z) / gridDim.x;
        kbc -= fastmodulo(kbc, a.blocks_per_ne00) & (a.blocks_per_iter - 1);

        if (kbc == kbc_stop) { // Did not have any data.
            bidx--;
            kbc_stop = kbc;
            continue;
        }

        any_fixup = true;

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

            sum[j0/nwarps] += a.tmp_last_tile[bidx*(J*I) + j*I + i];
        }

        // If this block started in a previous tile we are done and don't need to combine additional partial results.
        if (fastmodulo(kbc, a.blocks_per_ne00) == 0 || fastdiv(kbc, a.blocks_per_ne00) < fastdiv(kbc0, a.blocks_per_ne00)) {
            break;
        }
        bidx--;
        kbc_stop = kbc;
    }

    if (!any_fixup) {
        return;
    }

    int tmp = fastdiv(kbc0, a.blocks_per_ne00);
    uint2 tmp2 = fast_div_modulo(tmp, a.ntx);
    const int jt = tmp2.y;
    tmp = tmp2.x;
    tmp2 = fast_div_modulo(tmp, a.nchannels_y);
    const int zt = tmp2.y;
    tmp = tmp2.x;
    tmp2 = fast_div_modulo(tmp, a.nsamples_y);
    const int wt = tmp2.y;
    const int it = tmp2.x;

    if (!a.ids_dst) {
        const int offset_dst = wt*a.stride_sample_dst + zt*a.stride_channel_dst + jt*J*a.stride_col_dst + it*I;
        dst += offset_dst;

        const int i_max = a.nrows_x   - it*I - 1;
        const int j_max = a.ncols_dst - jt*J - 1;
        if (i > i_max) {
            return;
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

            if (j > j_max) {
                return;
            }

            dst[j*a.stride_col_dst + i] += sum[j0/nwarps];
        }
        return;
    }

    __shared__ int ids_dst_shared[J];
    const int col_low  = a.expert_bounds[zt + 0];
    const int col_high = a.expert_bounds[zt + 1];
    const int col_diff = col_high - col_low;

    // a tile past the expert's last row: the main kernel left it out and nothing is added to it (its ids lie beyond the buffer)
    if (jt*J >= col_diff) {
        return;
    }

    for (int j = threadIdx.y*warp_size + threadIdx.x; j < J; j += nwarps*warp_size) {
        if (jt*J + j < col_diff) {
            ids_dst_shared[j] = a.ids_dst[col_low + jt*J + j];
        }
    }
    __syncthreads();

    const int offset_dst = it*I;
    dst += offset_dst;

    const int i_max = a.nrows_x  - it*I - 1;
    const int j_max = col_diff - jt*J - 1;
    if (i > i_max) {
        return;
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += nwarps) {
        const int j = j0 + threadIdx.y;

        if (j > j_max) {
            return;
        }

        dst[ids_dst_shared[j]*a.stride_col_dst + i] += sum[j0/nwarps];
    }
}

template <int J>
void launch_width(const Args& a, dim3 grid, dim3 block, cudaStream_t stream) {
    stream_k_fixup<J><<<grid, block, 0, stream>>>(a);
}

// f(std::integral_constant<int, J>) for the tile width `J` (the widths of mmq_config.cuh).
template <typename F>
void with_width(int J, F&& f) {
    switch (J) {
        case   8: return f(std::integral_constant<int, 8>{});
        case  16: return f(std::integral_constant<int, 16>{});
        case  24: return f(std::integral_constant<int, 24>{});
        case  32: return f(std::integral_constant<int, 32>{});
        case  40: return f(std::integral_constant<int, 40>{});
        case  48: return f(std::integral_constant<int, 48>{});
        case  64: return f(std::integral_constant<int, 64>{});
        case  80: return f(std::integral_constant<int, 80>{});
        case  96: return f(std::integral_constant<int, 96>{});
        case 112: return f(std::integral_constant<int, 112>{});
        case 128: return f(std::integral_constant<int, 128>{});
        default: GGML_ABORT("mmq: no fix-up kernel for J=%d", J);
    }
}

}  // namespace

void launch(int J, const Args& a, int blocks, cudaStream_t stream) {
    const dim3 grid(blocks, kTileRows / 32, 1);
    const dim3 block(32, kTileThreads / 2 / 32, 1);
    with_width(J, [&](auto w) { launch_width<decltype(w)::value>(a, grid, block, stream); });
}

void load(int J) {
    with_width(J, [](auto w) { ggml_cuda_func_load((const void*) stream_k_fixup<decltype(w)::value>); });
}

}  // namespace mmq_fixup
