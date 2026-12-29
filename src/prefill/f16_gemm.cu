// src/prefill/f16_gemm.cu - see include/basalt/prefill/f16_gemm.hpp.
#include "basalt/prefill/f16_gemm.hpp"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <mutex>

namespace basalt::prefill::f16 {
#if BASALT_CUDA_CC < 90
namespace {

// A block: Bt tokens x kBr rows of W over the whole K in steps of kBk, two cp.async stages; a warp 64 tokens x 64 rows.
// 256 tokens where the launch fills the card (the fewest bytes staged a product), 128 where that ends sooner (`launch`).
// Both add in the same order: the same bits.
constexpr int kBr = 128, kBk = 64, kSt = 2;
constexpr int kWt = 64, kWr = 64, kMt = kWt / 16, kNr = kWr / 8;
__host__ __device__ constexpr int threads_of(int bt) { return (bt / kWt) * (kBr / kWr) * 32; }
__host__ __device__ constexpr int smem_of(int bt) { return kSt * (bt + kBr) * kBk * 2; }
// Blocks run through a group of token tiles (kGroupTokens) before the next W tile: a W tile is read from L2 by the whole
// group, and the group's activations stay there.
constexpr int kGroupTokens = 2048;

struct Args {
    const uint16_t *X, *W;
    void* Y;
    int64_t ldy;
    int T, N, K, tok_tiles, row_tiles;
};

__device__ __forceinline__ unsigned su(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(su(dst)), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* s) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su(s)));
}
// the eight rows an ldmatrix reads sit in distinct banks
__device__ __forceinline__ int at(int row, int ch) { return row * kBk + ((ch ^ (row & 7)) << 3); }
__device__ __forceinline__ void mma16(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma32(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float half_of(uint32_t v, int hi) {
    return __half2float(__ushort_as_half((unsigned short) (hi ? v >> 16 : v & 0xffffu)));
}

template <bool Acc32, int kBt>
__device__ __forceinline__ void run(const Args& p, uint16_t* As, uint16_t* Bs, int t0, int n0, float (&acc)[kMt][kNr][4]) {
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5, wt = warp & (kBt / kWt - 1), wr = warp / (kBt / kWt);
    constexpr int kNt = threads_of(kBt);
    const int KT = p.K / kBk;
    auto load = [&](int st, int kt) {
#pragma unroll
        for (int i = 0; i < kBt * kBk / 8 / kNt; ++i) {
            const int id = tid + i * kNt, row = id >> 3, ch = id & 7;
            const bool ok = t0 + row < p.T;
            cp16(As + st * kBt * kBk + at(row, ch), p.X + (ok ? (int64_t) (t0 + row) * p.K : 0) + kt * kBk + ch * 8, ok);
        }
#pragma unroll
        for (int i = 0; i < kBr * kBk / 8 / kNt; ++i) {
            const int id = tid + i * kNt, row = id >> 3, ch = id & 7;
            const bool ok = n0 + row < p.N;
            cp16(Bs + st * kBr * kBk + at(row, ch), p.W + (ok ? (int64_t) (n0 + row) * p.K : 0) + kt * kBk + ch * 8, ok);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
#pragma unroll
    for (int m = 0; m < kMt; ++m)
#pragma unroll
        for (int n = 0; n < kNr; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[m][n][e] = 0.0f;
    load(0, 0);
#pragma unroll 1
    for (int kt = 0; kt < KT; ++kt) {
        if (kt + 1 < KT) {
            load((kt + 1) & 1, kt + 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        const uint16_t* a_s = As + (kt & 1) * kBt * kBk;
        const uint16_t* b_s = Bs + (kt & 1) * kBr * kBk;
        uint32_t part[kMt][kNr][2];
        if constexpr (!Acc32) {
#pragma unroll
            for (int m = 0; m < kMt; ++m)
#pragma unroll
                for (int n = 0; n < kNr; ++n) part[m][n][0] = part[m][n][1] = 0;
        }
#pragma unroll
        for (int kk = 0; kk < kBk / 16; ++kk) {
            uint32_t a[kMt][4], b[kNr / 2][4];
#pragma unroll
            for (int m = 0; m < kMt; ++m) ldsm4(a[m], a_s + at(wt * kWt + m * 16 + (lane & 15), kk * 2 + (lane >> 4)));
#pragma unroll
            for (int n = 0; n < kNr / 2; ++n)
                ldsm4(b[n], b_s + at(wr * kWr + n * 16 + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
            for (int m = 0; m < kMt; ++m)
#pragma unroll
                for (int n = 0; n < kNr; ++n) {
                    if constexpr (Acc32) mma32(acc[m][n], a[m], b[n >> 1][(n & 1) * 2], b[n >> 1][(n & 1) * 2 + 1]);
                    else mma16(part[m][n], a[m], b[n >> 1][(n & 1) * 2], b[n >> 1][(n & 1) * 2 + 1]);
                }
        }
        if constexpr (!Acc32) {
#pragma unroll
            for (int m = 0; m < kMt; ++m)
#pragma unroll
                for (int n = 0; n < kNr; ++n)
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[m][n][e] += half_of(part[m][n][e >> 1], e & 1);
        }
        __syncthreads();   // the stage is read: the next load writes over it
    }
}

// A block's sums again in FP32, stored over the ones that left FP16's range only (`over`): the others' bits are their own.
// A call of its own: inlined, a second set of sums spills far more registers in every block's loop.
template <bool Bf16, int kBt>
__device__ __noinline__ void again(const Args p, uint16_t* As, uint16_t* Bs, int t0, int n0, uint4 over) {
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5, wt = warp & (kBt / kWt - 1), wr = warp / (kBt / kWt);
    float acc[kMt][kNr][4];
    run<true, kBt>(p, As, Bs, t0, n0, acc);
#pragma unroll
    for (int m = 0; m < kMt; ++m) {
        const uint32_t bits = m == 0 ? over.x : m == 1 ? over.y : m == 2 ? over.z : over.w;
#pragma unroll
        for (int n = 0; n < kNr; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int t = t0 + wt * kWt + m * 16 + (e >> 1) * 8 + (lane >> 2);
                const int r = n0 + wr * kWr + n * 8 + 2 * (lane & 3) + (e & 1);
                if ((bits >> (n * 4 + e) & 1) == 0 || t >= p.T || r >= p.N) continue;
                const int64_t i = (int64_t) t * p.ldy + r;
                if constexpr (Bf16) ((uint16_t*) p.Y)[i] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[m][n][e]));
                else ((float*) p.Y)[i] = acc[m][n][e];
            }
    }
}

template <bool Bf16, bool Force32, int kBt>
__global__ void __launch_bounds__(threads_of(kBt), 1) gemm_kernel(const __grid_constant__ Args p) {
    extern __shared__ __align__(16) uint16_t smem[];
    uint16_t *As = smem, *Bs = smem + kSt * kBt * kBk;
    const int b = (int) blockIdx.x, kGroup = kGroupTokens / kBt, per = kGroup * p.row_tiles, grp = b / per, in = b - grp * per;
    const int wide = min(kGroup, p.tok_tiles - grp * kGroup);
    const int t0 = (grp * kGroup + in % wide) * kBt, n0 = (in / wide) * kBr;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5, wt = warp & (kBt / kWt - 1), wr = warp / (kBt / kWt);
    float acc[kMt][kNr][4];
    run<Force32, kBt>(p, As, Bs, t0, n0, acc);
#pragma unroll
    for (int m = 0; m < kMt; ++m)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = t0 + wt * kWt + m * 16 + h * 8 + (lane >> 2);
            if (t >= p.T) continue;
#pragma unroll
            for (int n = 0; n < kNr; ++n) {
                const int r = n0 + wr * kWr + n * 8 + 2 * (lane & 3);
                if (r >= p.N) continue;
                const int64_t i = (int64_t) t * p.ldy + r;
                const float v0 = acc[m][n][h * 2], v1 = acc[m][n][h * 2 + 1];
                if constexpr (Bf16) {
                    const uint32_t lo = __bfloat16_as_ushort(__float2bfloat16_rn(v0));
                    const uint32_t hi = __bfloat16_as_ushort(__float2bfloat16_rn(v1));
                    *reinterpret_cast<uint32_t*>((uint16_t*) p.Y + i) = lo | (hi << 16);
                } else {
                    *reinterpret_cast<float2*>((float*) p.Y + i) = make_float2(v0, v1);
                }
            }
        }
    if constexpr (!Force32) {
        uint4 over = {0, 0, 0, 0};   // a bit a sum: not finite
        static_assert(kMt == 4 && kNr * 4 == 32);
#pragma unroll
        for (int n = 0; n < kNr; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                over.x |= (uint32_t) !isfinite(acc[0][n][e]) << (n * 4 + e);
                over.y |= (uint32_t) !isfinite(acc[1][n][e]) << (n * 4 + e);
                over.z |= (uint32_t) !isfinite(acc[2][n][e]) << (n * 4 + e);
                over.w |= (uint32_t) !isfinite(acc[3][n][e]) << (n * 4 + e);
            }
        if (__syncthreads_or((over.x | over.y | over.z | over.w) != 0)) again<Bf16, kBt>(p, As, Bs, t0, n0, over);
    }
}

template <bool Bf16, bool Force32, int kBt>
void launch_tile(Args p, cudaStream_t s) {
    p.tok_tiles = (p.T + kBt - 1) / kBt;
    // more than the 48 KB a block gets unasked: raised once a device
    static std::once_flag raised[32];
    int dev = 0;
    cudaGetDevice(&dev);
    std::call_once(raised[dev & 31], [] {
        if (const cudaError_t e = cudaFuncSetAttribute(gemm_kernel<Bf16, Force32, kBt>,
                                                       cudaFuncAttributeMaxDynamicSharedMemorySize, smem_of(kBt));
            e != cudaSuccess) {
            basalt::log::error("basalt", "prefill f16 gemm: %d bytes of shared memory: %s", smem_of(kBt), cudaGetErrorString(e));
            std::exit(1);
        }
    });
    gemm_kernel<Bf16, Force32, kBt><<<(unsigned) (p.tok_tiles * p.row_tiles), threads_of(kBt), smem_of(kBt), s>>>(p);
}
int sm_count() {
    static const int sms = [] {
        int d = 0, v = 0;
        cudaGetDevice(&d);
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d);
        return std::max(v, 1);
    }();
    return sms;
}
template <bool Bf16, bool Force32>
void launch(const Args& p, cudaStream_t s) {
    const int sms = sm_count();
    // the launch's waves times a tile's time (a 256-token tile takes less than twice a 128-token one); both give the same bits
    const auto cost = [&](int bt) { return ((p.T + bt - 1) / bt * p.row_tiles + sms - 1) / sms * (bt == 256 ? 1.65 : 1.0); };
    if (cost(256) <= cost(128)) launch_tile<Bf16, Force32, 256>(p, s);
    else launch_tile<Bf16, Force32, 128>(p, s);
}

}  // namespace

bool supported(const uint16_t* X, const uint16_t* W, const void* Y, Out out, int64_t T, int64_t N, int64_t K, int64_t ldy) {
    const uintptr_t pair = out == Out::BF16 ? 3 : 7;   // the stores write two values at once
    return T > 0 && N > 0 && N % 2 == 0 && ldy % 2 == 0 && K >= kBk && K % kBk == 0 &&
           (((uintptr_t) X | (uintptr_t) W) & 15) == 0 && ((uintptr_t) Y & pair) == 0;
}

void warm() {
    cudaFuncAttributes a;
    (void) cudaFuncGetAttributes(&a, gemm_kernel<false, false, 256>);
    (void) cudaGetLastError();
}

void gemm(const uint16_t* X, const uint16_t* W, void* Y, Out out, int64_t T, int64_t N, int64_t K, int64_t ldy, void* stream,
          bool force_fp32) {
    Args p{X, W, Y, ldy, (int) T, (int) N, (int) K, 0, (int) ((N + kBr - 1) / kBr)};
    const cudaStream_t s = (cudaStream_t) stream;
    if (out == Out::BF16) force_fp32 ? launch<true, true>(p, s) : launch<true, false>(p, s);
    else force_fp32 ? launch<false, true>(p, s) : launch<false, false>(p, s);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        basalt::log::error("basalt", "prefill f16 gemm: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

#else   // later cards add FP32 as fast: no kernel is built
bool supported(const uint16_t*, const uint16_t*, const void*, Out, int64_t, int64_t, int64_t, int64_t) { return false; }
void warm() {}
void gemm(const uint16_t*, const uint16_t*, void*, Out, int64_t, int64_t, int64_t, int64_t, void*, bool) {
    basalt::log::error("basalt", "prefill f16 gemm: not built from sm_90 up");
    std::exit(1);
}
#endif

}  // namespace basalt::prefill::f16
