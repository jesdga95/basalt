// src/kernels/cuda/window_gemm_f8.cu - the decode window products against FP8 E4M3 (window_gemm_sliced.cuh), BF16, Q8 and
// MXFP8 matrices (window_gemm.cuh).
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#include "window_gemm_kernels.hpp"
#include "window_gemm_sliced.cuh"

namespace basalt::kernels::wgemm::detail {
namespace {
constexpr int RS = 64, CH = 128, ST = 4, MW = 1;
}

template <int KW, int NT> Kernel make_sliced() {
    // the stages change only the overlap, never the sums: two where few wide blocks stream short slices
    constexpr int KB = 1, SST = KW == 8 && NT <= 2 ? 2 : 1;
    using SC = SlicedCfg<KW, KB, NT, SST>;
    Kernel k;
    k.fn = wgemm_sliced_kernel<KW, KB, NT, SST>;
    k.threads = SC::kThreads;
    k.smem = SC::kSmem;
    k.rs = 16;
    k.ch = SC::kGroupK;
    return k;
}

const Kernel& f8(int kw, int nt) {
    static const Kernel k[3][4] = {{make_sliced<2, 1>(), make_sliced<2, 2>(), make_sliced<2, 4>(), make_sliced<2, 8>()},
                                   {make_sliced<4, 1>(), make_sliced<4, 2>(), make_sliced<4, 4>(), make_sliced<4, 8>()},
                                   {make_sliced<8, 1>(), make_sliced<8, 2>(), make_sliced<8, 4>(), make_sliced<8, 8>()}};
    return k[kw > 4 ? 2 : kw > 2 ? 1 : 0][nt > 4 ? 3 : nt > 2 ? 2 : nt > 1 ? 1 : 0];
}

const Kernel& bf16(int nt) {
    constexpr int B = (int) Format::Bf16;
    static const Kernel k1 = make_kernel<B, RS, 1, CH, ST, 1, MW>(), k2 = make_kernel<B, RS, 1, CH, ST, 2, MW>(),
                        k4 = make_kernel<B, RS, 1, CH, ST, 2, MW, 2>(), k8 = make_kernel<B, RS, 1, CH, ST, 2, MW, 4>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

const Kernel& q8(int nt) {
    constexpr int Q = (int) Format::Q8;
    static const Kernel k1 = make_kernel<Q, RS, 1, CH, ST, 1, MW>(), k2 = make_kernel<Q, RS, 1, CH, ST, 2, MW>(),
                        k4 = make_kernel<Q, RS, 1, CH, ST, 2, MW, 2>(), k8 = make_kernel<Q, RS, 1, CH, ST, 2, MW, 4>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

const Kernel& mxfp8() {
    static const Kernel k = make_kernel<(int) Format::Mxfp8, RS, 1, CH, ST, 1, MW>();
    return k;
}

// a warp a column tile up to 32 columns; above, two warps share a row tile's columns when the weights are large (fewer decodes),
// three or four when they are small
const Kernel& mxfp8_wide(int nt, bool large) {
    constexpr int M = (int) Format::Mxfp8, RM = 32;
    static const Kernel k1 = make_kernel<M, RM, 1, CH, ST, 1, 1, 1, true>(), k2 = make_kernel<M, RM, 1, CH, ST, 1, 1, 2, true>(),
                        k3 = make_kernel<M, RM, 1, CH, ST, 1, 1, 3, true>(), k4 = make_kernel<M, RM, 1, CH, ST, 1, 1, 4, true>(),
                        k6 = make_kernel<M, RM, 1, CH, ST, 2, 1, 3, true>(), k6l = make_kernel<M, RM, 1, CH, ST, 3, 1, 2, true>(),
                        k8 = make_kernel<M, RM, 1, CH, ST, 2, 1, 4, true>(), k8l = make_kernel<M, RM, 1, CH, ST, 4, 1, 2, true>();
    if (nt > 6) return large ? k8l : k8;
    if (nt > 4) return large ? k6l : k6;
    return nt > 3 ? k4 : nt > 2 ? k3 : nt > 1 ? k2 : k1;
}

}  // namespace basalt::kernels::wgemm::detail
