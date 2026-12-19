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

// every window: RS_W rows a block, MW_W row tiles a warp, so a warp's activation loads serve MW_W tiles of weights (the
// loads, not the products, set a card's power at these widths), the weights staged by tensor copies; past 16 rows two to
// four warps split a tile's columns; the same sums in the same order
constexpr int RS_W = 128, MW_W = 2;
const Kernel& nvfp4_wide(int nt) {
    static const Kernel k1 = make_kernel<F, RS_W, 1, CH, ST, 1, MW_W, 1, true>(),
                        k2 = make_kernel<F, RS_W, 1, CH, ST, 2, MW_W, 1, true>(),
                        k4 = make_kernel<F, RS_W, 1, CH, ST, 2, MW_W, 2, true>(),
                        k6 = make_kernel<F, RS_W, 1, CH, ST, 2, MW_W, 3, true>(),
                        k8 = make_kernel<F, RS_W, 1, CH, ST, 2, MW_W, 4, true>();
    return nt > 6 ? k8 : nt > 4 ? k6 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

// a SwiGLU pair: unified warps compute both gate and up rows (zero xchg SMEM, direct register epilogue).
// Wider single-slice calls whose 64-row grid exceeds one wave use 128-row scale-aligned 2-stage tiles (MW = 2: 4 weight
// tiles per activation load, zero duplicate 128-row scale reads); narrow, small-row, or split-K calls use 64-row
// 4-stage tiles (MW = 1) to keep SMs filled and preserve deep TMA prefetch.
const Kernel& nvfp4_swiglu_wide(int nt, bool use_128) {
    if (use_128 && nt > 1) {
        static const Kernel k2 = make_kernel<F, 128, 2, CH, 2, 2, 2, 1, true>(),
                            k4 = make_kernel<F, 128, 2, CH, 2, 2, 2, 2, true>(),
                            k6 = make_kernel<F, 128, 2, CH, 2, 2, 2, 3, true>(),
                            k8 = make_kernel<F, 128, 2, CH, 2, 4, 2, 2, true>();
        return nt > 6 ? k8 : nt > 4 ? k6 : nt > 2 ? k4 : k2;
    }
    static const Kernel k1 = make_kernel<F, 64, 2, CH, ST, 1, 1, 1, true>(),
                        k2 = make_kernel<F, 64, 2, CH, ST, 2, 1, 1, true>(),
                        k4 = make_kernel<F, 64, 2, CH, ST, 2, 1, 2, true>(),
                        k6 = make_kernel<F, 64, 2, CH, ST, 2, 1, 3, true>(),
                        k8 = make_kernel<F, 64, 2, CH, ST, 4, 1, 2, true>();
    return nt > 6 ? k8 : nt > 4 ? k6 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

}  // namespace basalt::kernels::wgemm::detail
