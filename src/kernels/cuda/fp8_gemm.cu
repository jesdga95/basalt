// src/kernels/cuda/fp8_gemm.cu - see include/basalt/kernels/fp8_gemm.hpp.  NInfer's row-scaled A8 TMA GEMM
// (ninfer src/ops/linear/kernels/fp8/fp8_a8_tma_mma.cuh; Apache-2.0).
#include "basalt/backend/cuda/turing/turing_fp_cvt.cuh"
#include "basalt/backend/cuda/turing/turing_mma.cuh"
#include "basalt/log.hpp"
#include "basalt/kernels/fp8_gemm.hpp"
#include "basalt/kernels/fp8_tma/fp8_gemm.cuh"
#include "sm_count_cache.hpp"

#include <cuda.h>

#include <type_traits>

namespace basalt::kernels {
namespace fp8_tma {

namespace {
using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(fp);
    }();
    return f;
}
}  // namespace

TmaMap fp8_tma_map(const std::uint8_t* pointer, int rows, int k, int block_rows, int block_k) {
    CUtensorMap result{};
    const cuuint64_t dimensions[]{static_cast<cuuint64_t>(k), static_cast<cuuint64_t>(rows)};
    const cuuint64_t strides[]{static_cast<cuuint64_t>(k)};
    const cuuint32_t box[]{static_cast<cuuint32_t>(block_k), static_cast<cuuint32_t>(block_rows)};
    const cuuint32_t steps[]{1, 1};
    const auto swizzle = block_k == 128 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;
    const EncodeFn f = encode_fn();
    // Copy the represented E4M3 bytes; the row scales remain explicit epilogue operands.
    if (f == nullptr || f(&result, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<std::uint8_t*>(pointer), dimensions,
                          strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        basalt::log::error("basalt", "fp8 gemm: FP8 TMA descriptor for [%d x %d] (box %d x %d) failed", rows, k, block_rows,
                     block_k);
        std::abort();
    }
    TmaMap m;
    std::memcpy(&m, &result, sizeof m);
    return m;
}

}  // namespace fp8_tma

namespace {
using namespace fp8_tma;
namespace bt = basalt::backend::cuda::turing;

#if defined(BASALT_TURING) || (defined(BASALT_CUDA_CC) && BASALT_CUDA_CC == 75)
inline constexpr bool kIsTuring = true;
#else
inline constexpr bool kIsTuring = false;
#endif

// Turing (sm_75) row-scaled E4M3 x E4M3 -> FP32 GEMM on native mma.sync.aligned.m16n8k8 FP16 Tensor Cores.
// Uses exact E4M3FN -> IEEE 754 FP16 decode via turing_fp_cvt.cuh and 18 KiB static shared memory.
constexpr int T_BM = 64, T_BN = 64, T_BK = 64, T_LD = T_BK + 8;
constexpr int T_WT = 2, T_WR = 2, T_NT = T_WT * T_WR * 32;
constexpr int T_MT = (T_BM / T_WT) / 16, T_MR = (T_BN / T_WR) / 8;

__global__ void __launch_bounds__(T_NT) fp8_a8_gemm_turing_kernel(const Fp8A8Operands p, float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    __shared__ __align__(16) uint16_t a_smem[T_BM][T_LD];
    __shared__ __align__(16) uint16_t b_smem[T_BN][T_LD];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wt = warp / T_WR, wr = warp % T_WR;
    const int g = lane >> 2, t = lane & 3;
    const int tok0 = (int) blockIdx.x * T_BM;
    const int row0 = (int) blockIdx.y * T_BN;

    float acc[T_MT][T_MR][4] = {};
    for (int k0 = 0; k0 < p.k; k0 += T_BK) {
#pragma unroll
        for (int it = tid; it < T_BM * (T_BK / 4); it += T_NT) {
            const int r = it >> 4, c4 = (it & 15) * 4;
            const int tk = tok0 + r;
            const uint32_t w4 = (tk < p.tokens && k0 + c4 < p.k)
                                    ? *reinterpret_cast<const uint32_t*>(p.x + (int64_t) tk * p.k + k0 + c4)
                                    : 0u;
            uint32_t lo, hi;
            bt::e4m3x4_to_f16x2_bits(w4, lo, hi);
            *reinterpret_cast<uint2*>(&a_smem[r][c4]) = make_uint2(lo, hi);
        }
#pragma unroll
        for (int it = tid; it < T_BN * (T_BK / 4); it += T_NT) {
            const int r = it >> 4, c4 = (it & 15) * 4;
            const int rr = row0 + r;
            const uint32_t w4 = (rr < p.rows && k0 + c4 < p.k)
                                    ? *reinterpret_cast<const uint32_t*>(p.codes + (int64_t) rr * p.k + k0 + c4)
                                    : 0u;
            uint32_t lo, hi;
            bt::e4m3x4_to_f16x2_bits(w4, lo, hi);
            *reinterpret_cast<uint2*>(&b_smem[r][c4]) = make_uint2(lo, hi);
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < T_BK; kk += 8) {
            uint32_t af[T_MT][2], bf[T_MR];
#pragma unroll
            for (int mt = 0; mt < T_MT; ++mt) {
                const int ar = wt * (T_BM / T_WT) + mt * 16 + g;
                af[mt][0] = *reinterpret_cast<const uint32_t*>(&a_smem[ar][kk + 2 * t]);
                af[mt][1] = *reinterpret_cast<const uint32_t*>(&a_smem[ar + 8][kk + 2 * t]);
            }
#pragma unroll
            for (int mr = 0; mr < T_MR; ++mr) {
                const int br = wr * (T_BN / T_WR) + mr * 8 + g;
                bf[mr] = *reinterpret_cast<const uint32_t*>(&b_smem[br][kk + 2 * t]);
            }
#pragma unroll
            for (int mt = 0; mt < T_MT; ++mt)
#pragma unroll
                for (int mr = 0; mr < T_MR; ++mr)
                    bt::mma_m16n8k8_f32_f16(acc[mt][mr], af[mt][0], af[mt][1], bf[mr]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < T_MT; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tk = tok0 + wt * (T_BM / T_WT) + mt * 16 + g + h * 8;
            if (tk >= p.tokens) continue;
            const float xs = __ldg(p.x_scales + tk);
#pragma unroll
            for (int mr = 0; mr < T_MR; ++mr) {
                const int r = row0 + wr * (T_BN / T_WR) + mr * 8 + 2 * t;
                if (r >= p.rows) continue;
                const float ws0 = __bfloat162float(p.scales[r]);
                out[(int64_t) tk * p.rows + r] = acc[mt][mr][2 * h] * xs * ws0;
                if (r + 1 < p.rows) {
                    const float ws1 = __bfloat162float(p.scales[r + 1]);
                    out[(int64_t) tk * p.rows + r + 1] = acc[mt][mr][2 * h + 1] * xs * ws1;
                }
            }
        }
#endif
}

struct LinearF32Output {
    float* data;
    std::int32_t rows;
    __device__ __forceinline__ void store(int row, int token, float value) const {
        data[static_cast<std::int64_t>(token) * rows + row] = value;
    }
};

// The plain projection: NInfer's RTX 5090 tile tiers (32x64 for short windows, 64x128 mid, 128x128 bulk).
using Thin = Fp8A8TmaMmaSchedule<32, 64, 128, 1, 2, 3, 2>;
using Mid = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>;
using Bulk = Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 2, 1>;
// Bulk with exactly 256 rows into FP32 (the hyper-connection down product): 64-token tiles on four consumer warps, two
// CTAs a SM, a token tile's two row tiles launched next to each other (the second can find the activations in L2); the
// same K order per output
using Narrow = Fp8A8TmaMmaSchedule<64, 128, 128, 1, 4, 2, 2, Fp8MmaRaster::RowFast>;
// Narrower 64-row companion (same BlockK=128 and K order) when Narrow's 2 row tiles underfill the SMs on sliced calls.
using Narrow64 = Fp8A8TmaMmaSchedule<64, 64, 128, 1, 4, 2, 2, Fp8MmaRaster::RowFast>;

int device_sm_count() {
    static SmCountCache<> cache;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 1;
    }
    return cache.get(dev, [](int d, int& n) {
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    });
}

void gemm(const Fp8A8Gemm& g, LinearF32Output out, cudaStream_t s) {
    const Fp8A8Operands p{g.x, g.x_scales, g.w, reinterpret_cast<const __nv_bfloat16*>(g.w_scales), g.rows, g.k, g.tokens};
    if constexpr (kIsTuring) {
        const dim3 grid((unsigned) ((g.tokens + T_BM - 1) / T_BM), (unsigned) ((g.rows + T_BN - 1) / T_BN));
        fp8_a8_gemm_turing_kernel<<<grid, T_NT, 0, s>>>(p, out.data);
        FP8_TMA_CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (g.tokens <= 32 || g.rows % 128 != 0)
        launch_fp8_a8_tma_mma<Thin>(p, out, LinearIdentityEpilogue{}, s);
    else if (g.tokens <= 256)
        launch_fp8_a8_tma_mma<Mid>(p, out, LinearIdentityEpilogue{}, s);
    else if (g.rows == 256) {
        const int narrow_blocks = ((g.tokens + 63) / 64) * 2;
        const int n_sms = device_sm_count();
        if (n_sms > 0 && narrow_blocks * 2 <= n_sms)
            launch_fp8_a8_tma_mma<Narrow64>(p, out, LinearIdentityEpilogue{}, s);
        else
            launch_fp8_a8_tma_mma<Narrow>(p, out, LinearIdentityEpilogue{}, s);
    } else
        launch_fp8_a8_tma_mma<Bulk>(p, out, LinearIdentityEpilogue{}, s);
}

void check(const Fp8A8Gemm& g) {
    if (g.x == nullptr || g.x_scales == nullptr || g.w == nullptr || g.w_scales == nullptr || g.tokens <= 0 ||
        g.k % 128 != 0 || g.rows % 64 != 0) {
        basalt::log::error("basalt", "fp8 gemm: invalid operands (rows %d, k %d, tokens %d)", g.rows, g.k, g.tokens);
        std::abort();
    }
}
}  // namespace

void fp8_a8_gemm_f32(const Fp8A8Gemm& g, float* y, void* stream) {
    check(g);
    gemm(g, LinearF32Output{y, g.rows}, (cudaStream_t) stream);
}

}  // namespace basalt::kernels
