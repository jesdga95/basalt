// src/prefill/fp4_dense.cu - see include/basalt/prefill/fp4_dense.hpp.
// The tile structure follows Infernix's nvfp4_a4_tma_kernel (src/ops/linear/nvfp4/nvfp4_a4_tma.cuh, nvfp4_schedule.cuh,
// src/ops/common/mbarrier.cuh, mma.cuh): TMA loads into a mbarrier full/empty pipeline, a producer warpgroup beside
// eight consumer warps (setmaxnreg), the block-scaled m16n8k64 MMA, 128 weight rows x 128 or 256 tokens x K 128 per stage,
// token tiles walking fastest so the CTAs that run together share a weight tile.
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
//
// BF16 outputs (SwiGLU's H, the down product's residual add) leave through shared memory: once the K loop is over, the
// code stages' memory is the block's output tile, slabs of 64 rows x BT tokens in the 128-byte swizzle (the eight
// tokens a warp instruction touches fall in different banks).  An Add's residual slabs come in by TMA (their lines
// asked for a few stages before the K loop ends), the consumers write their rounded values into the tile and TMA
// stores write it out, so no thread waits on a load or a store of its own; the tile's token scales are copied into
// shared memory at the block's start for the same reason.  FP32 outputs go straight from the accumulators.
#include "basalt/prefill/fp4_dense.hpp"
#include "fp4_dense_quant.hpp"

#include "basalt/kernels/silu.cuh"
#include "basalt/core/cuda_cc.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>
#include <type_traits>

#include "basalt/log.hpp"

namespace basalt::prefill::fp4_dense {
namespace {

constexpr int kBT = 256;                  // tokens per packed scale tile and full block
constexpr int kBR = 128;                  // weight rows per block (SwiGLU: 64 gate rows and the same 64 up rows)
constexpr int kStages = 3;
constexpr int kConsumerWarps = 8;         // 4 token quarters x 2 row halves
constexpr int kProducerThreads = 128;     // one warpgroup, so setmaxnreg can move registers to the consumers
constexpr int kThreads = kConsumerWarps * 32 + kProducerThreads;
constexpr int kWarpRows = kBR / 2;
constexpr int kMmaRows = kWarpRows / 8;
constexpr int kK64 = 2;                   // 64-value MMA steps per stage (stage K = 128)
constexpr int kScaleSlots = (kStages + 2) / 2;   // an activation scale tile (256 values) serves two stages
constexpr int kScaleTileBytes = kBT * 16;        // 256 tokens x 16 groups

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "fp4 dense: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// ------------------------------------------------------------------------------------------------- device

__device__ __forceinline__ uint32_t smem_addr(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }

__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_addr(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t phase) {
    asm volatile("{\n.reg .pred done;\nwait_loop_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
                 "@done bra wait_done_%=;\nbra wait_loop_%=;\nwait_done_%=:\n}\n"
                 :
                 : "r"(smem_addr(b)), "r"(phase), "r"(0x989680u)
                 : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_addr(b)) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_addr(b)), "r"(bytes) : "memory");
}
// Each thread that read a stage with generic-proxy loads orders them before the async-proxy refill (the empty arrive
// alone orders them only against generic writes).
__device__ __forceinline__ void fence_reads_before_refill() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :
                 : "r"(smem_addr(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_addr(bar))
                 : "memory");
}

// The tile at `src` out to the map at (c0, c1); stores_read waits until every store issued has read its tile (the block
// may then end).
__device__ __forceinline__ void tma_store_2d(const CUtensorMap* map, int c0, int c1, const void* src) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                 :
                 : "l"(map), "r"(c0), "r"(c1), "r"(smem_addr(src))
                 : "memory");
}
__device__ __forceinline__ void stores_read() {
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}

// 16 bytes to shared memory, the first `n` of them from src and zeros after
__device__ __forceinline__ void cp16z(void* dst, const void* src, int n) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem_addr(dst)), "l"(src), "r"(n) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
// c += A (16 tokens x 64 values, E2M1 with a UE4M3 scale per 16) * B (64 x 8 weight rows, same format)
__device__ __forceinline__ void mma_fp4(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa,
                                        unsigned sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int base = g << 2;
    auto cvt_e2m1x2 = [](unsigned byte_val) -> unsigned {
        unsigned r;
        asm("{ .reg .b8 b; cvt.u8.u32 b, %1; cvt.rn.f16x2.e2m1x2 %0, b; }" : "=r"(r) : "r"(byte_val));
        return r;
    };
    auto ue4m3 = [](unsigned byte_val) -> float {
        const unsigned e = (byte_val >> 3) & 0xFu;
        const unsigned m = byte_val & 0x7u;
        if (e == 0u) return ldexpf((float) m, -9);
        if (e == 15u && m == 7u) return 0.0f;
        return ldexpf((float) (8u + m), (int) e - 10);
    };
    const unsigned sa_lo = __shfl_sync(0xffffffffu, sfa, base | 0);
    const unsigned sa_hi = __shfl_sync(0xffffffffu, sfa, base | 1);
    const unsigned sb_0 = __shfl_sync(0xffffffffu, sfb, (2 * t) << 2);
    const unsigned sb_1 = __shfl_sync(0xffffffffu, sfb, (2 * t + 1) << 2);
    const unsigned sh = (unsigned) (t * 8);
    auto step = [&](int chunk, unsigned a_lo, unsigned a_hi, unsigned b_w, int src_t0) {
        const unsigned af0 = cvt_e2m1x2((__shfl_sync(0xffffffffu, a_lo, base | src_t0) >> sh) & 0xFFu);
        const unsigned af1 = cvt_e2m1x2((__shfl_sync(0xffffffffu, a_hi, base | src_t0) >> sh) & 0xFFu);
        const unsigned af2 = cvt_e2m1x2((__shfl_sync(0xffffffffu, a_lo, base | (src_t0 + 1)) >> sh) & 0xFFu);
        const unsigned af3 = cvt_e2m1x2((__shfl_sync(0xffffffffu, a_hi, base | (src_t0 + 1)) >> sh) & 0xFFu);
        const unsigned bf0 = cvt_e2m1x2((__shfl_sync(0xffffffffu, b_w, base | src_t0) >> sh) & 0xFFu);
        const unsigned bf1 = cvt_e2m1x2((__shfl_sync(0xffffffffu, b_w, base | (src_t0 + 1)) >> sh) & 0xFFu);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                     : "r"(af0), "r"(af1), "r"(af2), "r"(af3), "r"(bf0), "r"(bf1));
        const unsigned shift = (unsigned) (chunk * 8);
        const float sa0 = ue4m3((sa_lo >> shift) & 0xFFu);
        const float sa1 = ue4m3((sa_hi >> shift) & 0xFFu);
        const float sb0 = ue4m3((sb_0 >> shift) & 0xFFu);
        const float sb1 = ue4m3((sb_1 >> shift) & 0xFFu);
        c[0] += d0 * (sa0 * sb0);
        c[1] += d1 * (sa0 * sb1);
        c[2] += d2 * (sa1 * sb0);
        c[3] += d3 * (sa1 * sb1);
    };
    step(0, a[0], a[1], b0, 0);
    step(1, a[0], a[1], b0, 2);
    step(2, a[2], a[3], b1, 0);
    step(3, a[2], a[3], b1, 2);
#else
    constexpr unsigned short kId = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(kId), "h"(kId),
                   "r"(sfb), "h"(kId), "h"(kId));
#endif
}

// A tensor map as a kernel argument: the descriptor type is aligned more strictly than the hardware needs on newer
// toolkits and a by-value argument with that alignment is not representable on every host compiler, so the argument
// carries the bytes at the boundary the hardware requires and the kernel reads them as descriptors.
struct alignas(64) TmaDesc {
    unsigned long long w[16];
};
static_assert(sizeof(TmaDesc) == sizeof(CUtensorMap), "a descriptor argument is the descriptor's size");
static_assert(alignof(CUtensorMap) >= 64, "CUtensorMap lost its alignas: the build needs /Zc:__cplusplus");

struct Params {
    TmaDesc a_codes, a_scales, b_codes[2], b_scales[2];
    TmaDesc out;          // the BF16 output rows (SwiGLU's H, a BF16 product's rows or the BF16 add's residual)
    const float* gs;
    const float* ws[2];   // the matrix scales (SwiGLU: gate, up)
    float* dst;           // the plain product's output (FP32, or BF16 under BF)
    __nv_bfloat16* hdst;  // SwiGLU's output (BF16)
    int64_t ld;
    int tokens, K, tok_tiles;
    float* amax;          // SwiGLU (optional): each token's largest |output|, raised with atomicMax (zeroed by the caller)
    // F32 SwiGLU (optional): the output quantized as quantize_static quantizes it, in place of dst: codes [tokens][cols / 2],
    // scales in token tiles, q_gs[t] = *q_g
    uint8_t* q_codes;
    uint8_t* q_scales;
    float* q_gs;
    const float* q_g;
    int q_cols;
};
static_assert(offsetof(Params, a_codes) % 64 == 0 && sizeof(TmaDesc) % 64 == 0, "descriptors sit on the map boundary");

struct alignas(128) Shared {
    alignas(128) uint8_t a_codes[kStages][kBT * 64];
    alignas(128) uint8_t b_codes[kStages][kBR * 64];
    alignas(16) uint32_t a_scale4[kScaleSlots][kBT * 4];
    alignas(16) uint8_t b_scales[kStages][2][kBR * kK64 * 4];
    alignas(8) uint64_t full[kStages];
    alignas(8) uint64_t empty[kStages];
    alignas(8) uint64_t tile_in;    // a BF16 output: the tile is the consumers' (an Add's residual is in it)
    alignas(8) uint64_t tile_out;   // a BF16 output: every consumer warp has written its part of the tile
    alignas(16) float gs[kBT];      // a BF16 output: the tile's token scales (zero past the call's tokens)
};
constexpr int kSmem = (int) sizeof(Shared);
static_assert(kSmem <= 99 * 1024, "one block's shared memory");
// A block's BF16 output tile takes the code stages' memory once the K loop is over: slabs of kSlabRows rows (128 bytes
// a token).
constexpr int kSlabRows = 64;
constexpr int kFetchStages = 12;   // stages before the K loop's end an Add asks for its residual lines
static_assert(offsetof(Shared, a_codes) == 0 && offsetof(Shared, b_codes) == sizeof(Shared::a_codes), "the code stages are one run");
static_assert(kBT * kBR * 2 <= (int) (sizeof(Shared::a_codes) + sizeof(Shared::b_codes)), "the output tile fits the code stages");
static_assert(kWarpRows == kSlabRows && kMmaRows == 8, "a warp's rows are one slab, its fragments the slab's 16-byte pieces");

template <int N, class F> __device__ __forceinline__ void with_live(int live, F&& f) {
    if (live >= N) f(std::integral_constant<int, N>{});
    else if constexpr (N > 1) with_live<N - 1>(live, f);
}

#include "fp4_dense_tile.cuh"

// A supplied row maximum makes all 16-value groups independent. The other paths
// compute row reductions in one warp.
constexpr int kAmaxThreads = 128;

// Token scale g = amax / (6 * 448); per 16 values
// a UE4M3 scale of block amax / (6 g); codes round to nearest even on x / (scale * g), value 2b in byte b's low nibble.
// NORM: the row is RMSNorm'd first (x * rsqrt(mean(x^2) + eps) * nw), the normed row optionally written to xn (Xn: FP32,
// or rounded to BF16).
// AMAX: each row's largest |value| is given (rowmax), so the row is read once.  In: float or __nv_bfloat16 rows.
// fixed_g: one calibrated scale for every token (a checkpoint's static input_scale) in place of amax / (6 * 448); a
// value past 6 * 448 * g saturates.
template <bool NORM, bool AMAX = false, class In = float, class Xn = float>
__global__ void quantize_kernel(const In* __restrict__ x, uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                float* __restrict__ gs, int cols, int64_t ld, int64_t rows, const float* __restrict__ nw = nullptr,
                                float eps = 0.0f, Xn* __restrict__ xn = nullptr, const float* __restrict__ rowmax = nullptr,
                                const float* __restrict__ fixed_g = nullptr) {
    constexpr int threads = AMAX ? kAmaxThreads : 32;
    const int lane = threadIdx.x % threads;
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x / threads) + threadIdx.x / threads;
    const int nb = cols / 16, ktiles = cols / 256;
    const int64_t tile_base = (r / kBT) * ktiles;
    uint8_t* srow = scales + (r % kBT) * 16;
    if (r >= rows) {   // padding of the last token tile: its scales are defined (zero), no codes are read
        for (int kt = lane; kt < ktiles; kt += threads) *reinterpret_cast<uint4*>(srow + (tile_base + kt) * kScaleTileBytes) = make_uint4(0, 0, 0, 0);
        return;
    }
    const In* xr = x + r * ld;
    float inv_rms = 1.0f;
    if (NORM) {
        float ss = 0.0f;
        for (int b = lane; b < nb; b += 32) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 v;
                if constexpr (std::is_same_v<In, float>) {
                    v = *(const float4*) (xr + 16 * b + 4 * i);
                } else {
                    const uint2 u = *(const uint2*) (xr + 16 * b + 4 * i);
                    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                    const float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                    v = make_float4(a.x, a.y, c.x, c.y);
                }
                ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        inv_rms = rsqrtf(ss / (float) cols + eps);
    }
    // value c of the row as the quantizer sees it
    auto val4 = [&](int c) -> float4 {
        float4 v;
        if constexpr (std::is_same_v<In, float>) {
            v = *(const float4*) (xr + c);
        } else {
            const uint2 u = *(const uint2*) (xr + c);
            const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            v = make_float4(a.x, a.y, b.x, b.y);
        }
        if (NORM) {
            const float4 w = *(const float4*) (nw + c);
            v = make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y, v.z * inv_rms * w.z, v.w * inv_rms * w.w);
        }
        return v;
    };
    float amax = 0.0f;
    if (AMAX) {
        amax = rowmax[r];
    } else if (!fixed_g || (NORM && xn)) {
        for (int b = lane; b < nb; b += 32) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 v = val4(16 * b + 4 * i);
                if (NORM && xn) {
                    if constexpr (std::is_same_v<Xn, float>) {
                        *(float4*) (xn + r * cols + 16 * b + 4 * i) = v;
                    } else {
                        const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
                        const __nv_bfloat162 c = __floats2bfloat162_rn(v.z, v.w);
                        *reinterpret_cast<uint2*>(xn + r * cols + 16 * b + 4 * i) =
                            make_uint2(*reinterpret_cast<const unsigned*>(&a), *reinterpret_cast<const unsigned*>(&c));
                    }
                }
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    }
    const float g = fixed_g ? *fixed_g : amax * (1.0f / (6.0f * 448.0f));
    if (lane == 0) gs[r] = g;
    const float raw_inv_g = g > 0.0f ? 1.0f / g : 0.0f;
    const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
    for (int b = lane; b < nb; b += threads) {
        float v[16];
        float m = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 t = val4(16 * b + 4 * i);
            v[4 * i] = t.x; v[4 * i + 1] = t.y; v[4 * i + 2] = t.z; v[4 * i + 3] = t.w;
            m = fmaxf(m, fmaxf(fmaxf(fabsf(t.x), fabsf(t.y)), fmaxf(fabsf(t.z), fabsf(t.w))));
        }
        const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(m * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
        const float sd_g = sd * g;
        const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
        uint32_t w[2] = {0, 0};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned short c;
            asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
                : "=h"(c) : "f"(v[2 * j] * inv), "f"(v[2 * j + 1] * inv));   // the first source is the high nibble
            w[j >> 2] |= (uint32_t) (c & 0xff) << (8 * (j & 3));
        }
        *reinterpret_cast<uint2*>(codes + r * (cols / 2) + 8 * b) = make_uint2(w[0], w[1]);
        srow[(tile_base + b / 16) * kScaleTileBytes + (b & 15)] = (uint8_t) sb;
    }
}

// ----------------------------------------------------------------------------------------------------- host

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* q = nullptr;
        cudaDriverEntryPointQueryResult r{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &q, 12000, cudaEnableDefault, &r) != cudaSuccess ||
            r != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(q);
    }();
    return f;
}

// A byte matrix [rows][cols] (row stride `stride` bytes), box [box_r][box_c], into a kernel argument.
TmaDesc map_2d(const void* base, uint64_t cols, uint64_t rows, uint64_t stride, uint32_t box_c, uint32_t box_r,
               CUtensorMapSwizzle swizzle, CUtensorMapL2promotion promo, const char* what,
               CUtensorMapDataType type = CU_TENSOR_MAP_DATA_TYPE_UINT8) {
    const EncodeFn f = encode_fn();
    if (f == nullptr) {
        basalt::log::error("basalt", "fp4 dense: cuTensorMapEncodeTiled is unavailable");
        std::exit(1);
    }
    CUtensorMap m;
    const cuuint64_t dim[2] = {cols, rows}, str[1] = {stride};
    const cuuint32_t box[2] = {box_c, box_r}, es[2] = {1, 1};
    if (f(&m, type, 2, const_cast<void*>(base), dim, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
          swizzle, promo, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        basalt::log::error("basalt", "fp4 dense: tensor map of %s failed", what);
        std::exit(1);
    }
    TmaDesc d;
    std::memcpy(&d, &m, sizeof d);
    return d;
}

int64_t padded(int64_t tokens) { return (tokens + kBT - 1) / kBT * kBT; }

// The blocks of a quantizer that reads a row once per reduction (its RMS, its largest value) and once more for its codes.
// When the chunk outgrows a small L2 and all its rows are in flight, the rereads go to memory again: there, smaller blocks
// that ask for unused shared memory bound the blocks resident on an SM, and so the rows in flight, until a reread hits.
struct RereadShape {
    unsigned grid, threads;
    size_t smem;
};
RereadShape reread_shape(int64_t rows, int64_t cols) {
#if BASALT_CUDA_CC == 121
    constexpr int64_t kL2Bytes = 20 << 20;
    if (rows * cols * (int64_t) sizeof(float) > kL2Bytes)
        return {(unsigned) (padded(rows) / 2), 64, 48 << 10};   // the most shared memory a kernel gets without an attribute
#endif
    return {(unsigned) (padded(rows) / 8), 256, 0};
}

// ---------------------------------------------------------------- cublasLt NVFP4 products on compute capability 11.0
// Capability 11 has no warp-level mma.sync.aligned.kind::mxf4nvf4.block_scale, so the TMA warp-MMA kernel above falls
// back to a software E2M1->FP16 conversion plus m16n8k16.f16.  cuBLASLt does dispatch native block-scaled NVFP4 on
// this capability, and the weight planes already use its 128x4 VEC16_UE4M3 scale swizzle, so route the product there.

__global__ void swizzle_act_scales_sm110(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                                         int64_t tokens, int64_t tok_pad, int64_t K) {
    const int64_t ng = K / 16;
    const int64_t total = tok_pad * ng;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t t = idx / ng;
    const int64_t g = idx - t * ng;
    const int64_t dst_idx = ((t / 128) * (K / 64) + (g / 4)) * 512 + (t & 31) * 16 + ((t & 127) >> 5) * 4 + (g & 3);
    if (t >= tokens) {
        dst[dst_idx] = 0;
        return;
    }
    const int64_t ktiles = K / 256;
    const int64_t src_idx = ((t / kBT) * ktiles + (g / 16)) * kScaleTileBytes + (t % kBT) * 16 + (g & 15);
    dst[dst_idx] = src[src_idx];
}

template <bool ADD, bool BF>
__global__ void epilogue_product_sm110(const float* __restrict__ tmp, const float* __restrict__ gs,
                                       const float* __restrict__ ws, void* __restrict__ dst_raw,
                                       int64_t rows, int64_t tokens, int64_t ld) {
    const int64_t total = tokens * rows;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t t = idx / rows;
    const int64_t r = idx - t * rows;
    const float val = tmp[idx] * (gs[t] * (*ws));
    if constexpr (BF) {
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(dst_raw);
        const float out = ADD ? (__bfloat162float(dst[t * ld + r]) + val) : val;
        dst[t * ld + r] = __float2bfloat16(out);
    } else {
        float* dst = reinterpret_cast<float*>(dst_raw);
        dst[t * ld + r] = ADD ? (dst[t * ld + r] + val) : val;
    }
}

__global__ void epilogue_swiglu_sm110(const float* __restrict__ tmp_g, const float* __restrict__ tmp_u,
                                      const float* __restrict__ gs, const float* __restrict__ ws_g,
                                      const float* __restrict__ ws_u, __nv_bfloat16* __restrict__ hdst,
                                      float* __restrict__ amax, int64_t rows, int64_t tokens, int64_t ld) {
    const int64_t t = blockIdx.y;
    if (t >= tokens) return;
    const float sg = gs[t] * (*ws_g);
    const float su = gs[t] * (*ws_u);
    float local_max = 0.0f;
    for (int64_t r = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += (int64_t) gridDim.x * blockDim.x) {
        const int64_t idx = t * rows + r;
        const float gg = tmp_g[idx] * sg;
        const float uu = tmp_u[idx] * su;
        const __nv_bfloat16 bv = __float2bfloat16(__fmul_rn(kernels::silu_quotient(gg), uu));
        hdst[t * ld + r] = bv;
        if (amax) local_max = fmaxf(local_max, fabsf(__bfloat162float(bv)));
    }
    if (amax) {
        for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
        if ((threadIdx.x & 31) == 0 && local_max > 0.0f) {
            atomicMax(reinterpret_cast<unsigned*>(amax + t), __float_as_uint(local_max));
        }
    }
}

struct Sm110LtState {
    bool warned = false;   // one message per device if the route becomes unavailable (guarded by mu)
    std::mutex mu;
    // The buffers below are shared by every product on this device, and the lock orders host submission only. Two
    // things are needed on top of it: an event, so a stream arriving later waits until the previous stream's queued
    // kernels have stopped reading the scratch; and retiring rather than freeing a grown buffer, because a graph
    // captured before the growth replays the address it recorded.
    cudaEvent_t busy = nullptr;
    cudaStream_t busy_stream = nullptr;
    bool busy_recorded = false;
    std::vector<void*> retired;
    cublasLtHandle_t handle = nullptr;
    void* ws = nullptr;
    size_t ws_bytes = 0;
    uint8_t* act_scales = nullptr;
    size_t act_scales_cap = 0;
    float* tmp0 = nullptr;
    float* tmp1 = nullptr;
    size_t tmp_cap = 0;
};

Sm110LtState& sm110_lt_state(int dev) {
    static Sm110LtState states[64];
    return states[dev];
}

bool cublaslt_nvfp4_gemm(Sm110LtState& st, const void* w_codes, const void* w_scales,
                         const void* a_codes, const void* a_scales, float* out_f32,
                         int64_t rows, int64_t tokens, int64_t K, cudaStream_t s) {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    auto cleanup = [&] {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (layC) cublasLtMatrixLayoutDestroy(layC);
        if (layB) cublasLtMatrixLayoutDestroy(layB);
        if (layA) cublasLtMatrixLayoutDestroy(layA);
        if (op) cublasLtMatmulDescDestroy(op);
    };
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulMatrixScale_t mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    bool ok = cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_scales, sizeof(w_scales)) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a_scales, sizeof(a_scales)) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&layA, CUDA_R_4F_E2M1, (uint64_t) K, (uint64_t) rows, K) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&layB, CUDA_R_4F_E2M1, (uint64_t) K, (uint64_t) tokens, K) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&layC, CUDA_R_32F, (uint64_t) rows, (uint64_t) tokens, rows) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &st.ws_bytes, sizeof(st.ws_bytes)) == CUBLAS_STATUS_SUCCESS;
    cublasLtMatmulHeuristicResult_t res{};
    int found = 0;
    if (ok) ok = cublasLtMatmulAlgoGetHeuristic(st.handle, op, layA, layB, layC, layC, pref, 1, &res, &found) == CUBLAS_STATUS_SUCCESS && found > 0;
    if (ok) {
        const float alpha = 1.0f, beta = 0.0f;
        ok = cublasLtMatmul(st.handle, op, &alpha, w_codes, layA, a_codes, layB, &beta, out_f32, layC, out_f32, layC,
                            &res.algo, st.ws, st.ws_bytes, s) == CUBLAS_STATUS_SUCCESS;
    }
    cleanup();
    return ok;
}

template <bool SWIGLU, bool ADD, bool BF>
bool launch_sm110_cublaslt(int dev, const Params& p, const void* w0, const void* w1, int64_t rows, int64_t K,
                           const void* act, int64_t tokens, cudaStream_t s) {
    Sm110LtState& st = sm110_lt_state(dev);
    std::lock_guard<std::mutex> lock(st.mu);
    // While a stream is capturing, take the tile kernel: growing the scratch is not capture-safe, and a captured
    // graph would record a scratch address that a later, larger product retires.
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap) != cudaSuccess) cudaGetLastError();
    if (cap != cudaStreamCaptureStatusNone) return false;
    // The lock does not order GPU execution: wait until the previous user's kernels are done with the scratch.
    if (st.busy_recorded && st.busy_stream != s) {
        if (cudaStreamWaitEvent(s, st.busy, 0) != cudaSuccess) cudaGetLastError();
    }
    // Falling back is correct but not free: say once which allocation the plan failed to leave room for, or a
    // prompt gets slower for no visible reason.
    auto bail = [&](const char* what, size_t need) {
        if (!st.warned) {
            st.warned = true;
            basalt::log::warn("basalt", "prefill fp4: the cuBLASLt NVFP4 route is unavailable (%s of %zu B): the tile kernel is used instead",
                              what, need);
        }
        cudaGetLastError();
        return false;
    };
    if (!st.handle) {
        if (cublasLtCreate(&st.handle) != CUBLAS_STATUS_SUCCESS) return bail("cublasLtCreate", 0);
        st.ws_bytes = 32 * 1024 * 1024;
        if (cudaMalloc(&st.ws, st.ws_bytes) != cudaSuccess) return bail("workspace", st.ws_bytes);
    }
    const int64_t tok_pad = ((tokens + 127) / 128) * 128;
    const size_t need_scales = (size_t) tok_pad * (size_t) (K / 16);
    if (need_scales > st.act_scales_cap) {
        if (st.act_scales) st.retired.push_back(st.act_scales);   // a captured graph may still replay it
        st.act_scales = nullptr;
        st.act_scales_cap = 0;
        if (cudaMalloc(&st.act_scales, need_scales) != cudaSuccess) return bail("activation scales", need_scales);
        st.act_scales_cap = need_scales;
    }
    const size_t need_tmp = (size_t) tokens * (size_t) rows * sizeof(float);
    if (need_tmp > st.tmp_cap) {
        if (st.tmp0) st.retired.push_back(st.tmp0);   // a captured graph may still replay these addresses
        if (st.tmp1) st.retired.push_back(st.tmp1);
        st.tmp0 = st.tmp1 = nullptr;
        st.tmp_cap = 0;
        if (cudaMalloc(&st.tmp0, need_tmp) != cudaSuccess || cudaMalloc(&st.tmp1, need_tmp) != cudaSuccess) {
            if (st.tmp0) cudaFree(st.tmp0);
            if (st.tmp1) cudaFree(st.tmp1);
            st.tmp0 = st.tmp1 = nullptr;
            return bail("product scratch", 2 * need_tmp);
        }
        st.tmp_cap = need_tmp;
    }

    const uint8_t* a_codes = reinterpret_cast<const uint8_t*>(act);
    const uint8_t* a_scales_src = a_codes + (size_t) tokens * (size_t) (K / 2);
    {
        const int64_t total = tok_pad * (K / 16);
        const unsigned grid = (unsigned) ((total + 255) / 256);
        swizzle_act_scales_sm110<<<grid, 256, 0, s>>>(a_scales_src, st.act_scales, tokens, tok_pad, K);
    }

    const uint8_t* w0_bytes = reinterpret_cast<const uint8_t*>(w0);
    if (!cublaslt_nvfp4_gemm(st, w0_bytes, w0_bytes + (size_t) rows * (size_t) (K / 2),
                             a_codes, st.act_scales, st.tmp0, rows, tokens, K, s))
        return false;

    if constexpr (SWIGLU) {
        const uint8_t* w1_bytes = reinterpret_cast<const uint8_t*>(w1);
        if (!cublaslt_nvfp4_gemm(st, w1_bytes, w1_bytes + (size_t) rows * (size_t) (K / 2),
                                 a_codes, st.act_scales, st.tmp1, rows, tokens, K, s))
            return false;
        const dim3 grid((unsigned) std::min<int64_t>((rows + 255) / 256, 64), (unsigned) tokens);
        epilogue_swiglu_sm110<<<grid, 256, 0, s>>>(st.tmp0, st.tmp1, p.gs, p.ws[0], p.ws[1], p.hdst, p.amax, rows, tokens, p.ld);
    } else {
        const int64_t total = tokens * rows;
        const unsigned grid = (unsigned) ((total + 255) / 256);
        epilogue_product_sm110<ADD, BF><<<grid, 256, 0, s>>>(st.tmp0, p.gs, p.ws[0], p.dst, rows, tokens, p.ld);
    }
    ck(cudaGetLastError(), "sm110 cublaslt epilogue");
    if (!st.busy && cudaEventCreateWithFlags(&st.busy, cudaEventDisableTiming) != cudaSuccess) cudaGetLastError();
    if (st.busy && cudaEventRecord(st.busy, s) == cudaSuccess) { st.busy_recorded = true; st.busy_stream = s; }
    else cudaGetLastError();
    return true;
}

template <int BT, bool SWIGLU, bool ADD, bool BF, bool F32>
void launch_tile(Params p, const void* w0, const void* w1, int64_t rows, int64_t K, const void* act, int64_t tokens, cudaStream_t s) {
    constexpr int loaded_rows = kBR / (SWIGLU ? 2 : 1);
    static std::atomic<bool> configured[64];   // the shared-memory opt-in is per device and per kernel
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    if (dev < 0 || dev >= 64) ck(cudaErrorInvalidDevice, "device range");
    if constexpr (!F32) {   // the sm_110 path has no F32-SwiGLU epilogue (that product's output is quantized in place)
        if constexpr (basalt::core::kCudaCCMajor == 11)   // a property of the build target, not of a query
            if (launch_sm110_cublaslt<SWIGLU, ADD, BF>(dev, p, w0, w1, rows, K, act, tokens, s)) return;
    }
    if (!configured[dev].load(std::memory_order_acquire)) {
        ck(cudaFuncSetAttribute(kernel<BT, SWIGLU, ADD, BF, F32>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem), "smem");
        configured[dev].store(true, std::memory_order_release);
    }
    const uint8_t* a = (const uint8_t*) act;
    const int64_t code_bytes = tokens * (K / 2);
    p.a_codes = map_2d(a, K / 2, tokens, K / 2, 64, BT, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_NONE, "activation codes");
    p.a_scales = map_2d(a + code_bytes, 256, padded(tokens) / kBT * (K / 256) * 16, 256, 256, BT / 16,
                        CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE, "activation scales");
    const void* w[2] = {w0, w1};
    for (int b = 0; b < (SWIGLU ? 2 : 1); ++b) {
        const uint8_t* wb = (const uint8_t*) w[b];
        p.b_codes[b] = map_2d(wb, K / 2, rows, K / 2, 64, loaded_rows, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, "weight codes");
        p.b_scales[b] = map_2d(wb + rows * K / 2, 16, (uint64_t) rows * K / 256, 16, 16, 64, CU_TENSOR_MAP_SWIZZLE_NONE,
                               CU_TENSOR_MAP_L2_PROMOTION_NONE, "weight scales");
    }
    if constexpr ((SWIGLU && !F32) || BF) {   // the BF16 rows a block's tile is stored to (and, for the add, loaded from)
        const void* out = SWIGLU ? (const void*) p.hdst : (const void*) p.dst;
        p.out = map_2d(out, (uint64_t) rows, (uint64_t) tokens, (uint64_t) p.ld * 2, kSlabRows, BT, CU_TENSOR_MAP_SWIZZLE_128B,
                       CU_TENSOR_MAP_L2_PROMOTION_NONE, "output rows", CU_TENSOR_MAP_DATA_TYPE_UINT16);
    }
    p.K = (int) K;
    p.tokens = (int) tokens;
    p.tok_tiles = (int) ((tokens + kBT - 1) / kBT);
    const int64_t row_tiles = rows / loaded_rows;
    kernel<BT, SWIGLU, ADD, BF, F32><<<(unsigned) (row_tiles * p.tok_tiles), kThreads, kSmem, s>>>(p);
    ck(cudaGetLastError(), "product");
}

template <bool SWIGLU, bool ADD, bool BF = false, bool F32 = false>
void launch(Params p, const void* w0, const void* w1, int64_t rows, int64_t K, const void* act, int64_t tokens, cudaStream_t s) {
    // A short prompt needlessly moves at least half a tile of padding. Only shrink a single
    // block's token dimension, so the scale layout, row offsets and K reduction stay fixed.
#if BASALT_CUDA_CC == 121
    if (tokens <= kBT / 2)
        return launch_tile<kBT / 2, SWIGLU, ADD, BF, F32>(p, w0, w1, rows, K, act, tokens, s);
#endif
    launch_tile<kBT, SWIGLU, ADD, BF, F32>(p, w0, w1, rows, K, act, tokens, s);
}

// `bf16`: the output rows are BF16, written by tensor stores (16-byte aligned, a multiple of 16 bytes apart).
void check(const void* a, const void* b, int64_t rows, int64_t K, int64_t tokens, const void* act, const void* dst, int64_t ld,
           const char* what, bool bf16 = false, const float* gs = nullptr) {
    const auto al = [](const void* v, size_t n) { return (reinterpret_cast<uintptr_t>(v) & (n - 1)) == 0; };
    if (rows <= 0 || rows % 128 || K <= 0 || K % 256 || tokens <= 0 || ld < rows || (ld & (bf16 ? 7 : 1)) || !al(a, 16) || !al(b, 16) ||
        !al(act, 16) || !al(dst, bf16 ? 16 : 8) || (bf16 && !al(gs, 16))) {
        basalt::log::error("basalt", "fp4 dense: %s: rows %lld K %lld tokens %lld ld %lld", what, (long long) rows, (long long) K,
                           (long long) tokens, (long long) ld);
        std::exit(1);
    }
}

}  // namespace

size_t lt_scratch_bytes(int64_t T, int64_t widest) {
    if constexpr (basalt::core::kCudaCCMajor != 11) return 0;   // the route exists only there
    const int64_t pad = ((T + 127) / 128) * 128;                // scales are padded to whole 128-token strips
    return (32ull << 20) + (size_t) pad * (size_t) (widest / 16) + 2ull * (size_t) T * (size_t) widest * sizeof(float);
}

size_t act_bytes(int64_t rows, int64_t cols) {
    return (size_t) rows * (size_t) (cols / 2) + (size_t) padded(rows) * (size_t) (cols / 16);
}

void quantize(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, float* gs, void* stream) {
    if (rows <= 0) return;
    if (cols % 256 || (ld & 3) || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15)) {
        basalt::log::error("basalt", "fp4 dense: quantize %lld columns, ld %lld", (long long) cols, (long long) ld);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const int threads_1p = (int) (cols / 16);
    if (threads_1p >= 128 && threads_1p <= 768 && (threads_1p & 31) == 0) {
        detail::launch_quantize_1pass(x, codes, scales, gs, rows, cols, ld, stream);
    } else {
        const RereadShape b = reread_shape(rows, cols);
        quantize_kernel<false><<<b.grid, b.threads, b.smem, (cudaStream_t) stream>>>(
            x, codes, scales, gs, (int) cols, ld, rows);
        ck(cudaGetLastError(), "quantize");
    }
}

void quantize_static(const float* x, int64_t rows, int64_t cols, int64_t ld, const float* input_scale, void* act, float* gs,
                     void* stream) {
    if (rows <= 0) return;
    if (cols % 256 || (ld & 3) || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15)) {
        basalt::log::error("basalt", "fp4 dense: quantize_static %lld columns, ld %lld", (long long) cols, (long long) ld);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const unsigned grid = (unsigned) ((padded(rows) + 7) / 8);
    quantize_kernel<false><<<grid, 256, 0, (cudaStream_t) stream>>>(x, codes, scales, gs, (int) cols, ld, rows, nullptr, 0.0f,
                                                                    (float*) nullptr, nullptr, input_scale);
    ck(cudaGetLastError(), "quantize_static");
}

void rms_norm_quantize_static(const float* x, const float* w, float eps, int64_t rows, int64_t cols, const float* input_scale,
                              void* act, float* gs, void* stream) {
    if (rows <= 0) return;
    if (cols % 256 || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15)) {
        basalt::log::error("basalt", "fp4 dense: rms_norm_quantize_static %lld columns", (long long) cols);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const RereadShape b = reread_shape(rows, cols);
    quantize_kernel<true><<<b.grid, b.threads, b.smem, (cudaStream_t) stream>>>(
        x, codes, scales, gs, (int) cols, cols, rows, w, eps, (float*) nullptr, nullptr, input_scale);
    ck(cudaGetLastError(), "rms_norm_quantize_static");
}

void quantize_amax(const uint16_t* x, const float* rowmax, int64_t rows, int64_t cols, int64_t ld, void* act, float* gs,
                   void* stream) {
    if (rows <= 0) return;
    if (cols % 256 || (ld & 3) || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15)) {
        basalt::log::error("basalt", "fp4 dense: quantize %lld columns, ld %lld", (long long) cols, (long long) ld);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    constexpr int per_block = 256 / kAmaxThreads;
    const unsigned grid = (unsigned) ((padded(rows) + per_block - 1) / per_block);
    quantize_kernel<false, true, __nv_bfloat16><<<grid, 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<const __nv_bfloat16*>(x), codes, scales, gs, (int) cols, ld, rows, nullptr, 0.0f,
                                                                          static_cast<float*>(nullptr), rowmax);
    ck(cudaGetLastError(), "quantize_amax");
}

void rms_norm_quantize(const float* x, const float* w, float eps, int64_t rows, int64_t cols, void* act, float* gs, float* xn,
                       void* stream) {
    if (rows <= 0) return;
    if (cols % 256 || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15)) {
        basalt::log::error("basalt", "fp4 dense: rms_norm_quantize %lld columns", (long long) cols);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const RereadShape b = reread_shape(rows, cols);
    quantize_kernel<true><<<b.grid, b.threads, b.smem, (cudaStream_t) stream>>>(
        x, codes, scales, gs, (int) cols, cols, rows, w, eps, xn);
    ck(cudaGetLastError(), "rms_norm_quantize");
}

void product(const void* w, const float* w_scale, int64_t rows, int64_t K, const void* act, const float* gs, int64_t tokens,
             float* dst, int64_t ld, bool add, void* stream) {
    check(w, w, rows, K, tokens, act, dst, ld, "product");
    Params p{};
    p.gs = gs;
    p.ws[0] = w_scale;
    p.dst = dst;
    p.ld = ld;
    if (add) launch<false, true>(p, w, nullptr, rows, K, act, tokens, (cudaStream_t) stream);
    else launch<false, false>(p, w, nullptr, rows, K, act, tokens, (cudaStream_t) stream);
}

void product_bf16(const void* w, const float* w_scale, int64_t rows, int64_t K, const void* act, const float* gs,
                  int64_t tokens, uint16_t* dst, int64_t ld, void* stream) {
    check(w, w, rows, K, tokens, act, dst, ld, "product_bf16", true, gs);
    Params p{};
    p.gs = gs;
    p.ws[0] = w_scale;
    p.dst = reinterpret_cast<float*>(dst);
    p.ld = ld;
    launch<false, false, true>(p, w, nullptr, rows, K, act, tokens, (cudaStream_t) stream);
}

void product_add_bf16(const void* w, const float* w_scale, int64_t rows, int64_t K, const void* act, const float* gs,
                      int64_t tokens, uint16_t* dst, int64_t ld, void* stream) {
    check(w, w, rows, K, tokens, act, dst, ld, "product_add_bf16", true, gs);
    Params p{};
    p.gs = gs;
    p.ws[0] = w_scale;
    p.dst = reinterpret_cast<float*>(dst);
    p.ld = ld;
    launch<false, true, true>(p, w, nullptr, rows, K, act, tokens, (cudaStream_t) stream);
}

void rms_norm_quantize(const uint16_t* x, const float* w, float eps, int64_t rows, int64_t cols, void* act, float* gs,
                       uint16_t* xn, void* stream) {
    if (rows <= 0) return;
    if (cols % 256 || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15) ||
        (xn && (reinterpret_cast<uintptr_t>(xn) & 15))) {
        basalt::log::error("basalt", "fp4 dense: rms_norm_quantize %lld columns", (long long) cols);
        std::exit(1);
    }
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const unsigned grid = (unsigned) ((padded(rows) + 7) / 8);
    quantize_kernel<true, false, __nv_bfloat16, __nv_bfloat16><<<grid, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), codes, scales, gs, (int) cols, cols, rows, w, eps,
        reinterpret_cast<__nv_bfloat16*>(xn));
    ck(cudaGetLastError(), "rms_norm_quantize");
}

void swiglu(const void* w_gate, const void* w_up, const float* s_gate, const float* s_up, int64_t rows, int64_t K,
            const void* act, const float* gs, int64_t tokens, uint16_t* dst, int64_t ld, void* stream, float* amax) {
    check(w_gate, w_up, rows, K, tokens, act, dst, ld, "swiglu", true, gs);
    Params p{};
    p.amax = amax;
    if (amax && cudaMemsetAsync(amax, 0, (size_t) tokens * sizeof(float), (cudaStream_t) stream) != cudaSuccess)
        ck(cudaGetLastError(), "swiglu amax");
    p.gs = gs;
    p.ws[0] = s_gate;
    p.ws[1] = s_up;
    p.hdst = reinterpret_cast<__nv_bfloat16*>(dst);
    p.ld = ld;
    launch<true, false>(p, w_gate, w_up, rows, K, act, tokens, (cudaStream_t) stream);
}

void swiglu_f32(const void* w_gate, const void* w_up, const float* s_gate, const float* s_up, int64_t rows, int64_t K,
                const void* act, const float* gs, int64_t tokens, float* dst, int64_t ld, void* stream) {
    check(w_gate, w_up, rows, K, tokens, act, dst, ld, "swiglu_f32");
    Params p{};
    p.gs = gs;
    p.ws[0] = s_gate;
    p.ws[1] = s_up;
    p.dst = dst;
    p.ld = ld;
    launch<true, false, false, true>(p, w_gate, w_up, rows, K, act, tokens, (cudaStream_t) stream);
}

void swiglu_quantize_static(const void* w_gate, const void* w_up, const float* s_gate, const float* s_up, int64_t rows,
                            int64_t K, const void* act, const float* gs, int64_t tokens, const float* input_scale, void* out,
                            float* out_gs, void* stream) {
    check(w_gate, w_up, rows, K, tokens, act, out, rows, "swiglu_quantize_static");
    if (rows % 256 || out == act || out_gs == gs) {
        basalt::log::error("basalt", "fp4 dense: swiglu_quantize_static: %lld rows, or its output over its input", (long long) rows);
        std::exit(1);
    }
    Params p{};
    p.gs = gs;
    p.ws[0] = s_gate;
    p.ws[1] = s_up;
    p.q_codes = (uint8_t*) out;
    p.q_scales = p.q_codes + (size_t) tokens * (size_t) (rows / 2);
    p.q_gs = out_gs;
    p.q_g = input_scale;
    p.q_cols = (int) rows;
    launch<true, false, false, true>(p, w_gate, w_up, rows, K, act, tokens, (cudaStream_t) stream);
}

}  // namespace basalt::prefill::fp4_dense
