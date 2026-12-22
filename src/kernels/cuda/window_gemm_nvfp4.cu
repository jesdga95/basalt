// src/kernels/cuda/window_gemm_nvfp4.cu - the decode window products against NVFP4 matrices in planes, alone and as a
// SwiGLU pair (window_gemm.cuh).
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#include "window_gemm_kernels.hpp"

namespace basalt::kernels::wgemm::detail {
namespace {
constexpr int F = (int) Format::Nvfp4, CH = 256, ST = 4, MW = 1;
}

// the planning kernels: their rows and residency set a call's slices; every window runs the wide kernels below
const Kernel& nvfp4() {
    static const Kernel k = make_kernel<F, 64, 1, CH, ST, 1, MW>();
    return k;
}

const Kernel& nvfp4_swiglu() {
    static const Kernel k = make_kernel<F, 32, 2, CH, ST, 1, MW>();
    return k;
}

// Each warp loads activations for two row tiles and uses the same weight fragments across up to
// 32 columns. Wider windows use two warps per row tile. Each sum keeps its original K order. The tensor cores run
// a tile's columns whether rows fill them or not, so there is a kernel for every 8 columns up to 32, then every 16.
constexpr int RS_W = 128, MW_W = 2, RS_WG = 64;
const Kernel& nvfp4_wide(int nt) {
    static const Kernel k1 = make_kernel<F, RS_W, 1, CH, ST, 1, MW_W, 1, true>(),
                        k2 = make_kernel<F, RS_W, 1, CH, ST, 2, MW_W, 1, true>(),
                        k3 = make_kernel<F, RS_W, 1, CH, ST, 3, MW_W, 1, true>(),
                        k4 = make_kernel<F, RS_W, 1, CH, ST, 4, MW_W, 1, true>(),
                        k6 = make_kernel<F, RS_W, 1, CH, ST, 3, MW_W, 2, true>(),
                        k8 = make_kernel<F, RS_W, 1, CH, ST, 4, MW_W, 2, true>();
    return nt > 6 ? k8 : nt > 4 ? k6 : nt > 3 ? k4 : nt > 2 ? k3 : nt > 1 ? k2 : k1;
}

// Above 8 columns the warp owns matching gate and up tiles. At 17 to 32 columns one pair per warp
// keeps eight warps working on the 128-row line. The other paired widths use two pairs per warp.
// Short windows through 8 columns split the line across two 64-row blocks.
const Kernel& nvfp4_swiglu_wide(int nt) {
    constexpr int pair_tiles = 4, pair_stages = 2;
    static const Kernel k1 = make_kernel<F, RS_WG, 2, CH, ST, 1, MW_W, 1, true>(),
                        k2 = make_kernel<F, RS_W, 2, CH, pair_stages, 2, pair_tiles, 1, true>(),
                        k3 = make_kernel<F, RS_W, 2, CH, pair_stages, 3, 2, 1, true>(),
                        k4 = make_kernel<F, RS_W, 2, CH, pair_stages, 4, 2, 1, true>(),
                        k6 = make_kernel<F, RS_W, 2, CH, pair_stages, 3, pair_tiles, 2, true>(),
                        k8 = make_kernel<F, RS_W, 2, CH, pair_stages, 4, pair_tiles, 2, true>();
    return nt > 6 ? k8 : nt > 4 ? k6 : nt > 3 ? k4 : nt > 2 ? k3 : nt > 1 ? k2 : k1;
}

}  // namespace basalt::kernels::wgemm::detail
