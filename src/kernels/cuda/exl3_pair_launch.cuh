// src/kernels/cuda/exl3_pair_launch.cuh - exl3_pair.cuh's launches, instantiated by exl3_pair_w<NWARP>.cu.
#pragma once

#include "exl3_band_pair.cuh"
#include "exl3_pair_rows.cuh"

#include "basalt/kernels/cuda_launch.hpp"
#include "basalt/kernels/pdl.hpp"

namespace basalt::kernels {

template<int NWARP>
void launch_pair(const PairV8Args& a, dim3 grid, bool bands, bool low_rate, int wspec, cudaStream_t s) {
    const dim3 block(32 * NWARP);
    if (!bands) launch_pdl(exl3_pair_rows_v8_kernel<NWARP>, grid, block, 0, s, a);
    else if (low_rate) launch_pdl(exl3_pair_bands_v8_kernel<NWARP, true, 16>, grid, block, 0, s, a);
    else if (wspec == 18) launch_pdl(exl3_pair_bands_v8_kernel<NWARP, false, 18>, grid, block, 0, s, a);
    else if (wspec == 16) launch_pdl(exl3_pair_bands_v8_kernel<NWARP, false, 16>, grid, block, 0, s, a);
    else launch_pdl(exl3_pair_bands_v8_kernel<NWARP, false, 0>, grid, block, 0, s, a);
}

template<int NWARP>
void launch_pair(const PairV8DevArgs& a, dim3 grid, bool bands, cudaStream_t s) {
    launch_pdl(bands ? exl3_pair_bands_v8_dev_kernel<NWARP> : exl3_pair_rows_v8_dev_kernel<NWARP>, grid, dim3(32 * NWARP), 0,
               s, a);
}

template<int NWARP>
void load_pair() {
    cuda_launch::load_module<exl3_pair_rows_v8_kernel<NWARP>>();
}

#define EXL3_PAIR_WARPS(NWARP)                                                                      \
    template void launch_pair<NWARP>(const PairV8Args&, dim3, bool, bool, int, cudaStream_t);       \
    template void load_pair<NWARP>();
#define EXL3_PAIR_DEV_WARPS(NWARP) template void launch_pair<NWARP>(const PairV8DevArgs&, dim3, bool, cudaStream_t);

}  // namespace basalt::kernels
