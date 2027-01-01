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

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

// E2M1 / UE4M3 helpers for CC < 12 (sm_110): the cvt.e2m1x2 / block-scaled forms do not exist there.
// E2M1 magnitudes by code: {0, 0.5, 1, 1.5, 2, 3, 4, 6}; bit 3 is the sign.
__device__ __forceinline__ float e2m1_value(unsigned c) {
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return (c & 8u) ? -kMag[c & 7u] : kMag[c & 7u];
}
// UE4M3 byte as a float (sign bit ignored); 0x7f decodes to 0 (the fp4_dense convention).
__device__ __forceinline__ float ue4m3_to_float(unsigned b) {
    b &= 0x7Fu;
    const int e = (int) (b >> 3) & 15, m = (int) (b & 7u);
    if (e == 15 && m == 7) return 0.0f;
    return e == 0 ? std::ldexp(m / 8.0f, -6) : std::ldexp(1.0f + m / 8.0f, e - 7);
}
// Round to nearest even onto the E2M1 grid, saturating at 6; a negative zero keeps its sign.
__device__ __forceinline__ unsigned e2m1_round_code(float v) {
    if (std::isnan(v)) return 0x7u;
    const bool neg = std::signbit(v);
    const float a = std::fabs(v);
    unsigned code;
    // ties go to the even code: 0.25->0, 0.75->2, 1.25->2, 1.75->4, 2.5->4, 3.5->6, 5.0->6
    if (a > 5.0f) code = 7u;
    else if (a >= 3.5f) code = 6u;
    else if (a > 2.5f) code = 5u;
    else if (a >= 1.75f) code = 4u;
    else if (a > 1.25f) code = 3u;
    else if (a >= 0.75f) code = 2u;
    else if (a > 0.25f) code = 1u;
    else code = 0u;
    return code | (neg ? 8u : 0u);
}
// Byte with `first` in the high nibble and `second` in the low nibble (the cvt.e2m1x2 packing).
__device__ __forceinline__ uint8_t e2m1_pair_byte(float first, float second) {
    return (uint8_t) ((e2m1_round_code(first) << 4) | e2m1_round_code(second));
}
// BF16 pair from one packed FP4 byte: low code then high code.
__device__ __forceinline__ unsigned bf16_pair_from_byte(uint8_t byte) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(e2m1_value(byte & 15u), e2m1_value(byte >> 4));
    return *reinterpret_cast<const unsigned*>(&v);
}
__device__ __forceinline__ void mma_bf16_k16(float& c0, float& c1, float& c2, float& c3, unsigned a0, unsigned a1,
                                             unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// c += A (16 tokens x 64 values, E2M1 with a UE4M3 scale per 16) * B (64 x 8 weight rows, same format)
// CC < 12: the block-scaled kind does not exist; launch() routes those devices to the dequant kernel.
__device__ __forceinline__ void mma_fp4(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa,
                                        unsigned sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr unsigned short kId = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(kId), "h"(kId),
                   "r"(sfb), "h"(kId), "h"(kId));
#else
    (void) c; (void) a; (void) b0; (void) b1; (void) sfa; (void) sfb;
    __trap();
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
            unsigned short c;
            asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
                : "=h"(c) : "f"(v[2 * j] * inv), "f"(v[2 * j + 1] * inv));   // the first source is the high nibble
            w[j >> 2] |= (uint32_t) (c & 0xff) << (8 * (j & 3));
#else
            // sm_110: no cvt.e2m1x2; first source (v[2j+1]) is the high nibble
            w[j >> 2] |= (uint32_t) e2m1_pair_byte(v[2 * j + 1] * inv, v[2 * j] * inv) << (8 * (j & 3));
#endif
        }
        *reinterpret_cast<uint2*>(codes + r * (cols / 2) + 8 * b) = make_uint2(w[0], w[1]);
        srow[(tile_base + b / 16) * kScaleTileBytes + (b & 15)] = (uint8_t) sb;
    }
}


// -------------------------------------------------------------------------------------------------
// sm_110 (CC < 12) path: no block-scaled FP4 MMA and no cvt.e2m1x2. A plain cp.async kernel that
// dequantizes the packed E2M1 tiles to BF16 fragments in registers and runs BF16 k16 MMAs, folding
// each 16-value group's UE4M3 scale product into FP32 between chunks (exact: E2M1 codes and UE4M3
// scales are both exactly representable in BF16, and the scale applies to the whole chunk's sum).
// Same public entry points and epilogue arithmetic as the TMA kernel; slower, but tensor-core.

struct SimpleParams {
    const uint8_t* a_codes;   // [tokens][K/2]
    const uint8_t* a_scales;  // after a_codes: 256-token tiles of 16-byte rows
    const uint8_t* w_codes[2];
    const uint8_t* w_scales[2];
    const float* gs;
    const float* ws[2];
    float* dst;
    __nv_bfloat16* hdst;
    int64_t ld;
    int tokens, K;
    float* amax;
    uint8_t* q_codes;
    uint8_t* q_scales;
    float* q_gs;
    const float* q_g;
    int q_cols;
};

constexpr int sBT = 128, sBR = 64, sKT = 64;   // token tile, loaded rows per branch, K per stage

__device__ __forceinline__ float a_scale_at(const uint8_t* scales, int K, int token, int group) {
    const int64_t tile = (int64_t) (token / 256) * (K / 256) + group / 16;
    return ue4m3_to_float(scales[tile * 4096 + (token % 256) * 16 + (group % 16)]);
}

template <bool SWIGLU, bool ADD, bool BF = false, bool F32 = false>
__global__ void __launch_bounds__(128) simple_kernel(const SimpleParams p) {
    constexpr int branches = SWIGLU ? 2 : 1;
    __shared__ __align__(16) uint8_t a_codes[sBT][sKT / 2];
    __shared__ __align__(16) uint8_t b_codes[2][sBR][sKT / 2];
    __shared__ __align__(16) uint8_t a_scales[sBT][4];
    __shared__ __align__(16) uint8_t b_scales[2][sBR][4];
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int warp_m = warp >> 1, warp_n = warp & 1;   // 64-token half, 32-row half
    const int token_begin = (int) blockIdx.x * sBT;
    const int row_begin = (int) blockIdx.y * sBR;
    const int ktiles = p.K / sKT;

    auto load_stage = [&](int kt) {
        const int k0 = kt * sKT;
        // codes via cp.async (16-byte chunks: 2 per row); padded tokens are left unloaded (never stored)
        if (token_begin + tid < p.tokens) {
#pragma unroll
            for (int c = 0; c < 2; ++c)
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                             ::"r"(((uint32_t) __cvta_generic_to_shared(&a_codes[tid][c * 16]))) ,
                                   "l"((const void*) (p.a_codes + (int64_t) (token_begin + tid) * (p.K / 2) + k0 / 2 + c * 16))
                             : "memory");
        }
#pragma unroll
        for (int b = 0; b < branches; ++b)
            if (tid < sBR)
#pragma unroll
                for (int c = 0; c < 2; ++c)
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                                 ::"r"(((uint32_t) __cvta_generic_to_shared(&b_codes[b][tid][c * 16]))) ,
                                       "l"((const void*) (p.w_codes[b] + (int64_t) (row_begin + tid) * (p.K / 2) + k0 / 2 + c * 16))
                                 : "memory");
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        // scales (plain loads; 4 bytes a row)
        for (int r = tid; r < sBT; r += 128)
#pragma unroll
            for (int c = 0; c < 4; ++c) a_scales[r][c] = (uint8_t) __ldg(p.a_scales + ((int64_t) ((token_begin + r) / 256) * (p.K / 256) + (kt * 4 + c) / 16) * 4096 +
                                                     ((token_begin + r) % 256) * 16 + ((kt * 4 + c) % 16));
#pragma unroll
        for (int b = 0; b < branches; ++b)
            for (int r = tid; r < sBR; r += 128)
#pragma unroll
                for (int c = 0; c < 4; ++c) b_scales[b][r][c] = p.w_scales[b][(((int64_t) ((row_begin + r) / 128) * (p.K / 64) + (kt * 4 + c) / 4) * 32 +
                                                     ((row_begin + r) & 31)) * 16 +
                                                     (((row_begin + r) >> 5) & 3) * 4 + ((kt * 4 + c) & 3)];
        __syncthreads();
    };

    float acc_g[4][4][4] = {}, acc_u[4][4][4] = {};
    float (*acc)[4][4] = SWIGLU ? acc_g : acc_u;
    const int group = lane >> 2, tid4 = lane & 3;
    for (int kt = 0; kt < ktiles; ++kt) {
        load_stage(kt);
#pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int kbase = chunk * 16 + tid4 * 2;
            auto frag_a = [&](int row) {
                return bf16_pair_from_byte(a_codes[row][kbase / 2]);
            };
            auto frag_b = [&](int branch, int col) {
                return bf16_pair_from_byte(b_codes[branch][col][kbase / 2]);
            };
#pragma unroll
            for (int mm = 0; mm < 4; ++mm) {
                const int r0 = warp_m * 64 + mm * 16 + group, r1 = r0 + 8;
                const float as0 = ue4m3_to_float(a_scales[r0][chunk]), as1 = ue4m3_to_float(a_scales[r1][chunk]);
                unsigned a0 = frag_a(r0), a1 = frag_a(r1), a2 = frag_a(r0) , a3 = frag_a(r1);
                // k0+8 bytes: the second half of the 16-value group
                a2 = bf16_pair_from_byte(a_codes[r0][(kbase + 8) / 2]);
                a3 = bf16_pair_from_byte(a_codes[r1][(kbase + 8) / 2]);
#pragma unroll
                for (int mn = 0; mn < 4; ++mn) {
                    const int col = warp_n * 32 + mn * 8 + group;
                    // the four accumulators cover output cols 2*(lane&3) and +1 of this 8-wide tile:
                    // the B scale is per output col, not per fragment
                    const int oc = warp_n * 32 + mn * 8 + 2 * (lane & 3);
                    const float bs0 = ue4m3_to_float(b_scales[0][oc][chunk]);
                    const float bs1 = ue4m3_to_float(b_scales[0][oc + 1][chunk]);
                    unsigned b0 = frag_b(0, col), b1 = bf16_pair_from_byte(b_codes[0][col][(kbase + 8) / 2]);
                    float t[4] = {};
                    mma_bf16_k16(t[0], t[1], t[2], t[3], a0, a1, a2, a3, b0, b1);
                    acc[mm][mn][0] += t[0] * (as0 * bs0);
                    acc[mm][mn][1] += t[1] * (as0 * bs1);
                    acc[mm][mn][2] += t[2] * (as1 * bs0);
                    acc[mm][mn][3] += t[3] * (as1 * bs1);
                    if constexpr (SWIGLU) {
                        const float ubs0 = ue4m3_to_float(b_scales[1][oc][chunk]);
                        const float ubs1 = ue4m3_to_float(b_scales[1][oc + 1][chunk]);
                        unsigned ub0 = frag_b(1, col), ub1 = bf16_pair_from_byte(b_codes[1][col][(kbase + 8) / 2]);
                        float u[4] = {};
                        mma_bf16_k16(u[0], u[1], u[2], u[3], a0, a1, a2, a3, ub0, ub1);
                        acc_u[mm][mn][0] += u[0] * (as0 * ubs0);
                        acc_u[mm][mn][1] += u[1] * (as0 * ubs1);
                        acc_u[mm][mn][2] += u[2] * (as1 * ubs0);
                        acc_u[mm][mn][3] += u[3] * (as1 * ubs1);
                    }
                }
            }
        }
        __syncthreads();
    }

    const float s0 = *p.ws[0];
    const float s1 = SWIGLU ? *p.ws[1] : 0.0f;
#pragma unroll
    for (int mm = 0; mm < 4; ++mm)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = token_begin + warp_m * 64 + mm * 16 + (lane >> 2) + 8 * h;
            const bool live = t < p.tokens;
            if (!live && !(SWIGLU && p.q_codes)) continue;
            const float g = live ? p.gs[t] : 0.0f;
            const float alpha = __fmul_rn(g, s0);
            if constexpr (SWIGLU) {
                const float au = __fmul_rn(g, s1);
                const int o0 = row_begin + warp_n * 32 + 2 * (lane & 3);
                float v[4][2];
#pragma unroll
                for (int f = 0; f < 4; ++f)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float gg = __fmul_rn(acc_g[mm][f][2 * h + e], alpha);
                        const float uu = __fmul_rn(acc_u[mm][f][2 * h + e], au);
                        v[f][e] = live ? __fmul_rn(kernels::silu_quotient(gg), uu) : 0.0f;
                    }
                if constexpr (F32) {
                    if (!p.q_codes) {
                        if (live)
#pragma unroll
                            for (int f = 0; f < 4; ++f)
                                *reinterpret_cast<float2*>(p.dst + (int64_t) t * p.ld + o0 + 8 * f) = make_float2(v[f][0], v[f][1]);
                        continue;
                    }
                    // quantize_static arithmetic (software rounding on CC < 12)
                    const float qg = *p.q_g, raw_inv_g = qg > 0.0f ? 1.0f / qg : 0.0f, inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
#pragma unroll
                    for (int grp = 0; grp < 2; ++grp) {
                        float m = 0.0f;
#pragma unroll
                        for (int f = 2 * grp; f < 2 * grp + 2; ++f) m = fmaxf(m, fmaxf(fabsf(v[f][0]), fabsf(v[f][1])));
                        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                        const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(m * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
                        const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
                        const float sd_g = sd * qg;
                        const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
                        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
                        uint32_t w[2] = {0, 0};
#pragma unroll
                        for (int k = 0; k < 2; ++k) {
                            const int f = 2 * grp + k;
                            w[k] = (uint32_t) e2m1_pair_byte(v[f][1] * inv, v[f][0] * inv) << (8 * (lane & 3));
                            w[k] |= __shfl_xor_sync(0xffffffffu, w[k], 1);
                            w[k] |= __shfl_xor_sync(0xffffffffu, w[k], 2);
                        }
                        const int b = (row_begin + warp_n * 32) / 16 + grp;
                        if ((lane & 3) == grp) {
                            if (live) *reinterpret_cast<uint2*>(p.q_codes + (int64_t) t * (p.q_cols / 2) + 8 * b) = make_uint2(w[0], w[1]);
                            p.q_scales[((int64_t) (t / 256) * (p.q_cols / 256) + b / 16) * 4096 + (t % 256) * 16 + (b & 15)] =
                                (uint8_t) sb;
                        }
                    }
                    if (live && row_begin == 0 && warp_n == 0 && (lane & 3) == 0) p.q_gs[t] = qg;
                    continue;
                } else {
                    float m = 0.0f;
#pragma unroll
                    for (int f = 0; f < 4; ++f)
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const __nv_bfloat162 hv = __floats2bfloat162_rn(v[f][0], v[f][1]);
                            if (e == 0) {
                                if (live) *reinterpret_cast<__nv_bfloat162*>(p.hdst + (int64_t) t * p.ld + o0 + 8 * f) = hv;
                                m = fmaxf(m, fmaxf(fabsf(__low2float(hv)), fabsf(__high2float(hv))));
                            }
                        }
                    if (p.amax && live) {
                        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                        if ((lane & 3) == 0) atomicMax(reinterpret_cast<int*>(p.amax + t), __float_as_int(m));
                    }
                    continue;
                }
            }
            const int r0 = row_begin + warp_n * 32 + 2 * (lane & 3);
            float* out = p.dst + (int64_t) t * p.ld;
            if constexpr (BF) {
                if constexpr (ADD) {
#pragma unroll
                    for (int f = 0; f < 4; ++f) {
                        const float2 res = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(out + r0 + 8 * f));
                        float2 v = make_float2(__fmul_rn(acc[mm][f][2 * h], alpha), __fmul_rn(acc[mm][f][2 * h + 1], alpha));
                        v = make_float2(__fadd_rn(res.x, v.x), __fadd_rn(res.y, v.y));
                        if (live) *reinterpret_cast<__nv_bfloat162*>(out + r0 + 8 * f) = __floats2bfloat162_rn(v.x, v.y);
                    }
                } else if (live) {
#pragma unroll
                    for (int f = 0; f < 4; ++f)
                        *reinterpret_cast<__nv_bfloat162*>(out + r0 + 8 * f) =
                            __floats2bfloat162_rn(__fmul_rn(acc[mm][f][2 * h], alpha), __fmul_rn(acc[mm][f][2 * h + 1], alpha));
                }
            } else {
                if constexpr (ADD) {
#pragma unroll
                    for (int f = 0; f < 4; ++f) {
                        const float2 res = *reinterpret_cast<const float2*>(out + r0 + 8 * f);
                        float2 v = make_float2(__fmul_rn(acc[mm][f][2 * h], alpha), __fmul_rn(acc[mm][f][2 * h + 1], alpha));
                        if (live) *reinterpret_cast<float2*>(out + r0 + 8 * f) = make_float2(__fadd_rn(res.x, v.x), __fadd_rn(res.y, v.y));
                    }
                } else if (live) {
#pragma unroll
                    for (int f = 0; f < 4; ++f) {
                        float2 sv = make_float2(__fmul_rn(acc[mm][f][2 * h], alpha), __fmul_rn(acc[mm][f][2 * h + 1], alpha));
                        *reinterpret_cast<float2*>(out + r0 + 8 * f) = sv;
                    }
                }
            }
        }
}

template <bool SWIGLU, bool ADD, bool BF = false, bool F32 = false>
void launch_simple(Params p, const void* w0, const void* w1, int64_t rows, int64_t K, const void* act, int64_t tokens,
                   cudaStream_t s) {
    SimpleParams q{};
    q.a_codes = (const uint8_t*) act;
    q.a_scales = q.a_codes + (size_t) tokens * (size_t) (K / 2);
    q.w_codes[0] = (const uint8_t*) w0;
    q.w_scales[0] = q.w_codes[0] + (size_t) rows * (size_t) (K / 2);
    if constexpr (SWIGLU) {
        q.w_codes[1] = (const uint8_t*) w1;
        q.w_scales[1] = q.w_codes[1] + (size_t) rows * (size_t) (K / 2);
    }
    q.gs = p.gs; q.ws[0] = p.ws[0]; q.ws[1] = p.ws[1]; q.dst = p.dst; q.hdst = p.hdst; q.ld = p.ld;
    q.tokens = (int) tokens; q.K = (int) K; q.amax = p.amax;
    q.q_codes = p.q_codes; q.q_scales = p.q_scales; q.q_gs = p.q_gs; q.q_g = p.q_g; q.q_cols = p.q_cols;
    dim3 grid((unsigned) ((((tokens + 255) / 256) * 256) / sBT), (unsigned) (rows / sBR));  // q_scales are 256-token tiles: cover the padding too
    simple_kernel<SWIGLU, ADD, BF, F32><<<grid, 128, 0, s>>>(q);
    ck(cudaGetLastError(), "product (sm_110)");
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

template <int BT, bool SWIGLU, bool ADD, bool BF, bool F32>
void launch_tile(Params p, const void* w0, const void* w1, int64_t rows, int64_t K, const void* act, int64_t tokens, cudaStream_t s) {
    {
        int dev = 0, major = 12;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) major = prop.major;
        }
        if (major < 12) {   // sm_110: no block-scaled FP4 MMA; dequant-to-BF16 kernel
            launch_simple<SWIGLU, ADD, BF, F32>(p, w0, w1, rows, K, act, tokens, s);
            return;
        }
    }
    constexpr int loaded_rows = kBR / (SWIGLU ? 2 : 1);
    static std::atomic<bool> configured[64];   // the shared-memory opt-in is per device and per kernel
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    if (dev < 0 || dev >= 64) ck(cudaErrorInvalidDevice, "device range");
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
