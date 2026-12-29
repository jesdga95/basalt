// src/kernels/cuda/window_gemm_f8.cu - the decode window products against FP8 E4M3 (window_gemm_sliced.cuh), BF16 and Q8
// matrices (window_gemm.cuh).
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#include "window_gemm_kernels.hpp"
#include "window_gemm_sliced.cuh"

namespace basalt::kernels::wgemm::detail {
namespace {
constexpr int RS = 64, CH = 128, ST = 4, MW = 1;

// Genuine Turing (sm_75) kernel for FP8 E4M3 decode window products (exact E4M3->FP16->F32 decode, FP32 accumulation).
__global__ void __launch_bounds__(128) wgemm_f8_turing_kernel(const Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    namespace bt = basalt::backend::cuda::turing;
    constexpr int kWarps = 4;
    const int tile = (int) blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int mi = 0;
    while (mi + 1 < a.n && tile >= a.tile0[mi + 1]) ++mi;
    const int64_t row0 = (int64_t) (tile - a.tile0[mi]) * 16;
    const int64_t rows = a.rows[mi], K = a.K;
    const uint8_t* W = a.w[mi];
    const float sc = a.scale[mi] ? *a.scale[mi] : 1.0f;
    const float* rsc = a.row_scales[mi];
    const int64_t ld = a.ld_y[mi];
    const int T = a.T;

    for (int r_local = warp; r_local < 16; r_local += kWarps) {
        const int64_t row = row0 + r_local;
        if (row >= rows) continue;
        const uint8_t* wrow = W + row * K;
        const float scr = rsc ? rsc[row] : sc;
        for (int col = 0; col < T; ++col) {
            const uint16_t* xrow = a.act + (int64_t) col * K;
            float sum = 0.0f;
            for (int64_t k = lane; k < K; k += 32) {
                const float wv = __half2float(__ushort_as_half(bt::e4m3_to_f16_bits(wrow[k])));
                const float xv = __bfloat162float(__ushort_as_bfloat16(xrow[k]));
                sum = fmaf(wv, xv, sum);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
            if (lane == 0) {
                if (a.epi == (int) Epilogue::AddBf16) {
                    uint16_t* d16 = a.y16[mi] + (int64_t) col * ld + row;
                    *d16 = __bfloat16_as_ushort(__float2bfloat16_rn(
                        __fadd_rn(__bfloat162float(__ushort_as_bfloat16(*d16)), __fmul_rn(sum, scr))));
                } else {
                    float* dst = a.y[mi] + (int64_t) col * ld + row;
                    const float v = sum * scr;
                    if (a.epi == (int) Epilogue::Add) *dst += v;
                    else *dst = v;
                }
            }
        }
    }
#endif
}
}

template <int KW, int NT> Kernel make_sliced() {
    // the stages change only the overlap, never the sums: two where few wide blocks stream short slices
    constexpr int KB = 1, SST = KW == 8 && NT <= 2 ? 2 : 1;
    using SC = SlicedCfg<KW, KB, NT, SST>;
    Kernel k;
    if constexpr (kIsTuring) {
        k.fn = wgemm_f8_turing_kernel;
        k.threads = 128;
        k.smem = 0;
    } else {
        k.fn = wgemm_sliced_kernel<KW, KB, NT, SST>;
        k.threads = SC::kThreads;
        k.smem = SC::kSmem;
    }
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

}  // namespace basalt::kernels::wgemm::detail
