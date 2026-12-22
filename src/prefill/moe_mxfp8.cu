// src/prefill/moe_mxfp8.cu - see include/basalt/prefill/moe_mxfp8.hpp.
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mxfp8_scale.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdlib>

#include "basalt/log.hpp"

namespace basalt::prefill::mxfp8 {
namespace {

constexpr int kTileTokens = 64;
constexpr int kBlockTiles = 2;
constexpr int kBT = kBlockTiles * kTileTokens;   // 128 tokens per CTA
constexpr int kBR = 128;                         // 128 weight rows per CTA (64 gate + 64 up for SWIGLU)
constexpr int kBK = 128;                         // 128 K per stage (= 1 block_mxfp8 = 4 x k32 MMA)
constexpr int kThreads = 256;                    // 8 warps: 2 (tokens) x 4 (weight rows)
constexpr int kNS = 2;                           // double-buffered cp.async stages
constexpr int kBlockBytes = 132;                 // sizeof(block_mxfp8): 4 UE8M0 + 128 E4M3
constexpr int kBRowStride = 144;                 // 16B-aligned staging per weight row (covers pad <= 12 + 132)
constexpr int kACodeBytes = kBT * kBK;           // 16384 B
constexpr int kAScaleBytes = kBT * 4;            // 512 B (1 uint32_t = 4 UE8M0 per row)
constexpr int kAStage = kACodeBytes + kAScaleBytes;
constexpr int kBStage = kBR * kBRowStride;       // 18432 B
constexpr int kSmemBytes = kNS * (kAStage + kBStage);   // 70656 B (< 99 KiB)
// MXFP4 weights (ggml block_mxfp4: a UE8M0 scale, then 16 bytes of E2M1 pairs, value j low nibble of byte j and value
// j + 16 its high nibble): a stage's 4 blocks a row land raw, and the MMA takes them as E2M1 (kind::mxf8f6f4 with B
// in E2M1, a code in bits 5..2 of its byte): the k32 step's b0 (values 4t..4t+3) and b1 (values 16+4t..16+4t+3) are the
// low and high nibbles of the same 4 bytes, each moved into place by a shift and a mask.
constexpr int kB4Block = 17;
constexpr int kB4Row = 4 * kB4Block;                      // 68 B a row a stage
constexpr int kB4RowStride = 80;                         // 16B-aligned staging including up to 12B before a row
constexpr int kB4CmRowStride = 76;                       // column-major weights' tile row: 4 scales, 64 B of codes, 8 B pad
constexpr int kB4Stage = kBR * kB4RowStride;             // holds kBR * kB4CmRowStride too
constexpr int kTileTokensW4 = 48;
constexpr int kBlockTilesW4 = 2;
constexpr int kBT4 = kBlockTilesW4 * kTileTokensW4;      // 96 tokens per CTA
static_assert(kBT == kBlockTokens, "non-W4 block tokens must match the header's kBlockTokens");
static_assert(kBT4 == kBlockTokensW4, "W4 block tokens must match the header's kBlockTokensW4");
constexpr int kACodeBytes4 = kBT4 * kBK;                 // 12288 B
constexpr int kAScaleBytes4 = kBT4 * 4;                  // 384 B (1 uint32_t = 4 UE8M0 per row)
constexpr int kAStage4 = kACodeBytes4 + kAScaleBytes4;
constexpr int kNS4 = 2;
constexpr int kSmemBytes4 = kNS4 * (kAStage4 + kB4Stage);   // 45824 B
// NVFP4 weights (ggml block_nvfp4: 4 UE4M3 scales, then 32 bytes of E2M1 pairs, sub-block s in qs[8*s+j], low nibble
// value j and high nibble value j + 8): a stage's 2 blocks a row are 72 bytes, staged in the same 80-byte rows as W4.
// The codes widen exactly to E4M3 into a second shared buffer (128 rows x 128 values, 16-byte chunks XOR-swizzled by
// row) beside the 8 per-16 UE4M3 scale bytes a row, and plain m16n8k16 FP8 MMAs take them with the activation scales
// applied per k16 step in FP32, so the per-16 scales are never re-quantized to a per-32 UE8M0 one.
constexpr int kNV4Row = 2 * 36;                       // 72 B a row a stage
constexpr int kNV4WsBytes = kBR * kBK + kBR * 8;      // widened codes + per-16 scales
constexpr int kSmemBytesNv4 = kSmemBytes4 + kNV4WsBytes;   // 63232 B
// Native NVFP4 (W4A4, mxf4nvf4.block_scale m16n8k64 with UE4M3 scales per 16) on the same 96-token blocks: an
// activation k-tile of 128 values lands as 64 bytes of E2M1 codes on NVFP4 sub-block order (sub-block s in
// qs[8 s + j], value j low nibble and j + 8 high, the 16-byte chunks XOR-swizzled by row as prefill::fp4's) plus
// 8 UE4M3 scales, one per 16 values. Two terms keep a residual k-tile beside each first-term k-tile (the k-tiles
// alternate term 1 / term 2). Weights stay raw 72-byte NVFP4 blocks in the 80-byte staging rows.
constexpr int kN4Tile = kTileTokensW4;                // 48 tokens a warp tile
constexpr int kN4BT = kBT4;                           // 96 tokens a block
constexpr int kN4RowBytes = 64;                       // E2M1 codes of 128 values
constexpr int kN4ScaleRowBytes = 8;                   // UE4M3 scales, one per 16 values
constexpr int kN4ACodeBytes = kN4BT * kN4RowBytes;    // 6144
constexpr int kN4AScaleBytes = kN4BT * kN4ScaleRowBytes;   // 768
constexpr int kN4ATermBytes = kN4ACodeBytes + kN4AScaleBytes;   // 6912
constexpr int kN4NS = 2;
constexpr int kN4BStage = kB4Stage;                   // 10240
template <bool TWO> __host__ __device__ constexpr int n4_stage_bytes() {
    return (TWO ? 2 : 1) * kN4ATermBytes + kN4BStage;
}
template <bool TWO> __host__ __device__ constexpr int n4_smem_bytes() { return kN4NS * n4_stage_bytes<TWO>(); }

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill mxfp8: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ unsigned smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ int swa(int rr, int lb) { return rr * kBK + (lb ^ ((rr & 7) << 4)); }

// E2M1 code to E4M3 byte, exact: the eight magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6 are all E4M3 values.
__device__ __forceinline__ uint8_t e2m1_to_e4m3(uint32_t code) {
    static constexpr uint8_t kTab[16] = {0x00, 0x30, 0x38, 0x3c, 0x40, 0x44, 0x48, 0x4c,
                                         0x80, 0xb0, 0xb8, 0xbc, 0xc0, 0xc4, 0xc8, 0xcc};
    return kTab[code & 15u];
}
// A UE8M0 byte as a float (2^(b - 127); 0xFF as 0).
__device__ __forceinline__ float ue8m0_f(uint32_t b) { return b == 255u ? 0.0f : __uint_as_float(b << 23); }
// A UE4M3 byte as the whole scale (bit 7 ignored, 0x7F as 0), the decode kernels' ue4m3 idiom without the ggml
// halving that doubles the codes.
__device__ __forceinline__ float ue4m3_whole_f(uint32_t x) {
    const uint32_t v = x & 0x7Fu;
    if (v == 0x7Fu) return 0.0f;
    const uint32_t e = v >> 3, m = v & 7u;
    return e == 0 ? (float) m * (1.0f / 512.0f) : __uint_as_float(((e + 120) << 23) | (m << 20));
}

// The E2M1 code magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6 and the NVFP4 block code layout helpers of prefill::fp4.
__device__ __forceinline__ float e2m1_mag(unsigned c) {
    const unsigned m = c & 7u;
    if (m < 2u) return 0.5f * (float) m;
    return ((m & 1u) ? 1.5f : 1.0f) * (float) (1u << ((m >> 1) - 1u));
}
__device__ __forceinline__ float e2m1_signed_val(unsigned c, float scale) {
    const float d = e2m1_mag(c) * scale;
    return (c & 8u) ? -d : d;
}
__device__ __forceinline__ uint8_t e2m1_pair(float lo, float hi, float inv) {
    unsigned short c;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
        : "=h"(c) : "f"(lo * inv), "f"(hi * inv));
    return (uint8_t) (c & 0xff);
}
// 16 values times inv into the two 32-bit words of a sub-block (byte j: value j low nibble, value j + 8 high)
__device__ __forceinline__ void e2m1_block16(const float* x, float inv, uint32_t* w) {
    w[0] = w[1] = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        w[j >> 2] |= (uint32_t) e2m1_pair(x[j], x[j + 8], inv) << (8 * (j & 3));
}
// The first term's signed values subtracted from x (the residual the second term rounds)
__device__ __forceinline__ void e2m1_residual16(float* x, const uint32_t* w, float sd_g) {
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const unsigned c = (w[(j & 7) >> 2] >> (8 * (j & 3) + (j >= 8 ? 4 : 0))) & 15u;
        const float d = e2m1_mag(c) * sd_g;
        x[j] -= (c & 8u) ? -d : d;
    }
}
__device__ __forceinline__ int swz_fp4(int rr, int lb) { return (((lb >> 4) ^ ((rr >> 1) & 3)) << 4) + (lb & 15); }
// c += A (16 tokens x 64 values, E2M1 with a UE4M3 scale per 16) * B (64 x 8 weight rows, same format)
__device__ __forceinline__ void mma_nv4f(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa,
                                         unsigned sfb) {
    constexpr unsigned short kId = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(kId), "h"(kId),
                   "r"(sfb), "h"(kId), "h"(kId));
}

// Plain FP8 m16n8k16 (no block scale): A fragment a0 (row group, k tig*4..+3), a1 (row group + 8); B fragment b
// (column group, k tig*4..+3); accumulators ci: rows group / group + 8, columns 2*tig + (ci & 1).
__device__ __forceinline__ void mma_k16(float* c, unsigned a0, unsigned a1, unsigned b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
}
// Widen one stage's 128 NVFP4 rows (staged with pad bytes before each row) into the E4M3 buffer and its per-16
// scale bytes; every thread takes four sub-blocks.
__device__ __forceinline__ void widen_nv4(const uint8_t* bs, uint8_t* ws, uint8_t* wsc, int pad) {
    for (int idx = threadIdx.x; idx < kBR * 8; idx += kThreads) {
        const int row = idx >> 3, sub = idx & 7;
        const uint8_t* p = bs + row * kB4RowStride + pad + (sub >> 2) * 36;
        wsc[row * 8 + sub] = p[sub & 3];
        uint8_t* dst = ws + row * kBK + ((sub << 4) ^ ((row & 7) << 4));
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t byte = p[4 + ((sub & 3) << 3) + j];
            dst[j] = e2m1_to_e4m3(byte);
            dst[j + 8] = e2m1_to_e4m3(byte >> 4);
        }
    }
}

// B's type: E4M3, or E2M1 (a code in bits 5..2 of each byte, the rest zero).
template <int KS, bool BF4 = false>
__device__ __forceinline__ void mma_mxfp8(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa,
                                          unsigned sfb) {
    constexpr unsigned short kBid = (unsigned short) KS;
    constexpr unsigned short kTid = 0;
    if constexpr (BF4) {
        // Each lane supplies one scale in its low byte. The K step selects the lane within the group.
        constexpr unsigned short scale_byte = 0, scale_lane = KS;
        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                       "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb), "h"(scale_byte), "h"(scale_lane));
    } else
        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                       "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb), "h"(kBid), "h"(kTid));
}

// ---------------------------------------------------------------------------------------- planning & quantizer

__global__ void plan_blocks_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ blk_off,
                                   int block_tokens) {
    __shared__ int32_t bs[1024];
    const int j = threadIdx.x;
    const int cnt = j < n ? bounds[j + 1] - bounds[j] : 0;
    bs[j] = (cnt + block_tokens - 1) / block_tokens;
    __syncthreads();
    for (int o = 1; o < (int) blockDim.x; o <<= 1) {
        const int32_t v = j >= o ? bs[j - o] : 0;
        __syncthreads();
        bs[j] += v;
        __syncthreads();
    }
    if (j < n) blk_off[j + 1] = bs[j];
    if (j == 0) blk_off[0] = 0;
}

__device__ __forceinline__ float fast_tanh(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    float t, e, d, r;
    asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(x));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return r;
}

// GELU in its tanh form, as the decode path's grouped experts
__device__ __forceinline__ float gelu_tanh(float g) {
    return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g)));
}

// One warp's 128 contiguous elements of row r (4 MXFP8 32-element blocks, 4 elements a lane) as E4M3 codes and UE8M0
// block scales: packed uint32_t (4x E4M3) stores and one coalesced uint32_t (4x UE8M0) scale store a warp.
__device__ __forceinline__ void store_mxfp8_4(float4 v, int64_t r, int64_t cols, int g, int lane, uint8_t* __restrict__ codes,
                                              uint8_t* __restrict__ scales) {
    const int col = (g << 7) + (lane << 2);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int m = 4; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));

    float inv;
    const uint8_t sb = block_scale(amax, inv);

    const uint16_t p0 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv, v.y * inv), __NV_SATFINITE, __NV_E4M3);
    const uint16_t p1 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v.z * inv, v.w * inv), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<uint32_t*>(codes + r * cols + col) = (uint32_t) p0 | ((uint32_t) p1 << 16);

    const uint32_t s0 = __shfl_sync(0xffffffffu, (uint32_t) sb, 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, (uint32_t) sb, 8);
    const uint32_t s2 = __shfl_sync(0xffffffffu, (uint32_t) sb, 16);
    const uint32_t s3 = __shfl_sync(0xffffffffu, (uint32_t) sb, 24);
    if (lane == 0) {
        *reinterpret_cast<uint32_t*>(scales + r * (cols >> 5) + (g << 2)) =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// One warp processes 128 contiguous elements of a row via vectorized float4 / uint2 loads.
// `first` / `end` (device): only rows [*first, *end), block x being row *first + x; null: rows [0, rows).
// `ids` (device, optional): row r reads row ids[r] of x.
template <typename T>
__global__ void quantize_mxfp8_kernel(const T* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                      uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                      const int32_t* __restrict__ first, const int32_t* __restrict__ end,
                                      const int32_t* __restrict__ ids) {
    const int gpr = (int) (cols >> 7);   // 128-element groups per row
    const int64_t r = (int64_t) blockIdx.x + (first ? (int64_t) *first : 0);
    const int g = (int) blockIdx.y * (blockDim.x >> 5) + (int) (threadIdx.x >> 5);
    if (r >= (end ? (int64_t) *end : rows) || g >= gpr) return;
    const int lane = threadIdx.x & 31;
    const int col = (g << 7) + (lane << 2);
    const int64_t src = ids ? (int64_t) ids[r] : r;

    float4 v;
    if constexpr (sizeof(T) == 4) {
        v = *reinterpret_cast<const float4*>(x + src * ld + col);
    } else {
        const uint2 raw = *reinterpret_cast<const uint2*>(x + src * ld + col);
        const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        v = make_float4(lo.x, lo.y, hi.x, hi.y);
    }
    store_mxfp8_4(v, r, cols, g, lane, codes, scales);
}

// ------------------------------------------------------------------------------------- FP4 activation quantizer

__host__ __device__ inline size_t fp4_scale_off(int64_t rows, int64_t cols, bool two) {
    const size_t code_row = (size_t) (two ? cols : cols / 2);
    return ((size_t) rows * code_row + 15) & ~(size_t) 15;
}

__device__ __forceinline__ void ld16_plane(const float* p, float (&v)[16]) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float4 t = reinterpret_cast<const float4*>(p)[q];
        v[4 * q] = t.x;
        v[4 * q + 1] = t.y;
        v[4 * q + 2] = t.z;
        v[4 * q + 3] = t.w;
    }
}

// One warp per row: token scale g = amax / (6 * 448), then one block per lane step (16 values): a UE4M3 scale
// block_amax / (6 g) and E2M1 codes; TWO also quantizes the residual under a second UE4M3 scale. The k-tile layout
// matches the NVFP4 weights the planes feed: one term has cols / 2 code bytes and cols / 16 scales a row, two
// terms alternate term 1 / term 2 per 128-value k-tile with cols code bytes and cols / 8 scales a row.
template <bool TWO>
__global__ void quantize_tokens_fp4_kernel(const float* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                           uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                           float* __restrict__ gs) {
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int nb = (int) (cols / 16);
    const float* xr = x + r * ld;
    float amax = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        float v[16];
        ld16_plane(xr + 16 * b, v);
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) m = fmaxf(m, fabsf(v[j]));
        amax = fmaxf(amax, m);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float g = amax * (1.0f / (6.0f * 448.0f));
    if (lane == 0) gs[r] = g;
    const float raw_inv_g = g > 0.0f ? 1.0f / g : 0.0f;
    const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
    const size_t code_row = (size_t) (TWO ? cols : cols / 2);
    const size_t scale_row = (size_t) (TWO ? cols / 8 : cols / 16);
    uint8_t* crow = codes + (size_t) r * code_row;
    uint8_t* srow = scales + (size_t) r * scale_row;
    for (int b = lane; b < nb; b += 32) {
        float v[16];
        ld16_plane(xr + 16 * b, v);
        float bm = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) bm = fmaxf(bm, fabsf(v[j]));
        const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(bm * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
        const float sd_g = sd * g;
        const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
        uint32_t w[2] = {0, 0};
        e2m1_block16(v, inv, w);
        const int kt = b >> 3, sub = b & 7;
        if constexpr (TWO) {
            float xr2[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) xr2[j] = v[j];
            e2m1_residual16(xr2, w, sd_g);
            float m2 = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) m2 = fmaxf(m2, fabsf(xr2[j]));
            const __nv_fp8_storage_t sb2 = __nv_cvt_float_to_fp8(m2 * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
            const float sd2 = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb2, __NV_E4M3)));
            const float sd2_g = sd2 * g;
            const float raw_inv2 = sd2_g > 0.0f ? 1.0f / sd2_g : 0.0f;
            const float inv2 = isfinite(raw_inv2) ? raw_inv2 : 0.0f;
            uint32_t w2[2];
            e2m1_block16(xr2, inv2, w2);
            const int b1 = kt * 16 + sub, b2 = b1 + 8;
            *reinterpret_cast<uint2*>(crow + 8 * b1) = make_uint2(w[0], w[1]);
            *reinterpret_cast<uint2*>(crow + 8 * b2) = make_uint2(w2[0], w2[1]);
            srow[b1] = (uint8_t) sb;
            srow[b2] = (uint8_t) sb2;
        } else {
            *reinterpret_cast<uint2*>(crow + 8 * b) = make_uint2(w[0], w[1]);
            srow[b] = (uint8_t) sb;
        }
    }
}

// The clamped SwiGLU of the prompt path's dense FFN (llama.cpp's MMQ quantizer's clamped_swiglu_val, fast exp), each row's
// n_ff values then quantized as quantize_mxfp8_kernel quantizes a row: gate [rows][2 n_ff] (gate, then up) when up is
// null, else gate and up [rows][n_ff].
__global__ void swiglu_clamped_mxfp8_kernel(const float* __restrict__ gate, const float* __restrict__ up, int64_t rows,
                                            int64_t n_ff, float limit, uint8_t* __restrict__ codes,
                                            uint8_t* __restrict__ scales) {
    const int gpr = (int) (n_ff >> 7);
    const int64_t r = blockIdx.x;
    const int g = (int) blockIdx.y * (blockDim.x >> 5) + (int) (threadIdx.x >> 5);
    if (r >= rows || g >= gpr) return;
    const int lane = threadIdx.x & 31;
    const int col = (g << 7) + (lane << 2);
    const float4 gv = *reinterpret_cast<const float4*>(gate + r * (up ? n_ff : 2 * n_ff) + col);
    const float4 uv = up ? *reinterpret_cast<const float4*>(up + r * n_ff + col)
                         : *reinterpret_cast<const float4*>(gate + r * 2 * n_ff + n_ff + col);
    const auto h = [limit](float gx, float ux) {
        gx = fminf(gx, limit);
        ux = fminf(fmaxf(ux, -limit), limit);
        return __fdiv_rn(gx, 1.0f + __expf(-gx)) * ux;
    };
    store_mxfp8_4(make_float4(h(gv.x, uv.x), h(gv.y, uv.y), h(gv.z, uv.z), h(gv.w, uv.w)), r, n_ff, g, lane, codes, scales);
}

// ---------------------------------------------------------------------------------------- GEMM

struct GemmArgs {
    const uint8_t* base;
    const unsigned long long* blobs;
    size_t stride, w_off;
    const uint8_t* a_codes;
    const uint8_t* a_scales;
    const int32_t *bounds, *blk_off, *ids, *dst_ids, *dst_tok;
    const float* dst_weights;
    float* dst;
    uint16_t* dst_f16;
    int64_t ld_dst;
    int n, w_cols, half, row_tiles;
    float gate_softcap, up_softcap;
    bool gelu;
    uint8_t* mx_codes;   // the plain product's squared-ReLU rows as MXFP8 planes (codes, then scales), in place of dst
    uint8_t* mx_scales;
    float relu2_cap;
    int tail_idx;        // NVFP4 only: the FP32 tail slot of this product (0 = up, 2 = down)
    size_t tail_off;     // NVFP4 only: byte offset of the blob's 16-byte FP32 tail from the matrix start
    const float* act_gs; // native FP4: per-row activation scale of gathered token planes (null: act_g)
    float act_g, relu2_g;
    bool relu2_fp4;      // native FP4: relu2_act / mx_codes hold FP4 planes
};

template <bool SWIGLU>
__device__ __forceinline__ int b_row(int rb, int sr, int half) {
    return SWIGLU ? (sr < 64 ? rb * 64 + sr : half + rb * 64 + (sr - 64)) : rb * kBR + sr;
}
template <bool SWIGLU>
__device__ __forceinline__ int b_tile_row(int warp_n, int r) {
    return SWIGLU ? (r < 2 ? warp_n * 16 + r * 8 : 64 + warp_n * 16 + (r - 2) * 8) : warp_n * 32 + r * 8;
}

// Column-major MXFP4 weights (Product::colmajor_w4): group cg of 32 columns is at cg * (w_rows * 17) - the w_rows
// rows' UE8M0 scales, then its 32 columns of w_rows / 2 bytes, byte ch * 32 + k of a column holding row ch * 64 + k's
// E2M1 code (low nibble) and row ch * 64 + 32 + k's (high). A stage's weights come through registers: a thread loads 16
// bytes of the tile's 64 in columns m and m + 16 of one group (32 rows' nibble pairs), the first warp the scales, and
// cm_store writes them transposed into a [128 rows][4 scales | 4 x 16 B of pairs] tile, the bytes of the row-major
// blocks in the order the MMA reads them, so the products are those of the row-major layout bit for bit.
struct CmRegs {
    uint4 a, b, sc;
};
__device__ __forceinline__ uint4 ld_cg_u4(const void* p) {
    uint4 r;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ void cm_load(CmRegs& r, const uint8_t* w_src, int64_t w_rows, int kt, int rb) {
    const int t = threadIdx.x, gi = t >> 6, m = (t >> 2) & 15, part = t & 3;
    const size_t gbytes = (size_t) w_rows * kB4Block, cstride = (size_t) w_rows / 2;
    const uint8_t* col = w_src + (size_t) (kt * 4 + gi) * gbytes + (size_t) w_rows + (size_t) rb * 64 + part * 16;
    r.a = ld_cg_u4(col + (size_t) m * cstride);
    r.b = ld_cg_u4(col + (size_t) (m + 16) * cstride);
    if (t < 32) r.sc = ld_cg_u4(w_src + (size_t) (kt * 4 + (t >> 3)) * gbytes + (size_t) rb * kBR + (t & 7) * 16);
}
// Byte row_in_4 of the word held by lanes base_lane + {0, 1, 2, 3} * stride, gathered into one word.
__device__ __forceinline__ uint32_t cm_xpose4(uint32_t v, int base_lane, int stride, int row_in_4) {
    const uint32_t v0 = __shfl_sync(0xffffffffu, v, base_lane);
    const uint32_t v1 = __shfl_sync(0xffffffffu, v, base_lane + stride);
    const uint32_t v2 = __shfl_sync(0xffffffffu, v, base_lane + 2 * stride);
    const uint32_t v3 = __shfl_sync(0xffffffffu, v, base_lane + 3 * stride);
    const uint32_t sel = 0x0040u + (uint32_t) row_in_4 * 0x0011u;
    return __byte_perm(__byte_perm(v0, v1, sel), __byte_perm(v2, v3, sel), 0x5410u);
}
// Every thread of the block takes part (warp shuffles), live warp or not.
__device__ __forceinline__ void cm_store(const CmRegs& r, uint8_t* bs) {
    const int t = threadIdx.x, lane = t & 31;
    const int gi = t >> 6, m = (t >> 2) & 15, mg = m >> 2, m2 = m & 3, part = t & 3;
    const int row0 = (part >> 1) * 64 + (part & 1) * 16 + m2;
    const int col_off = 4 + gi * 16 + mg * 4;
    const int base_lane = lane & ~12;
    const uint32_t A[4] = {r.a.x, r.a.y, r.a.z, r.a.w}, B[4] = {r.b.x, r.b.y, r.b.z, r.b.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        // a row's byte: column m's code low, column m + 16's high; four adjacent columns transposed into one word
        const uint32_t lo = (A[w] & 0x0F0F0F0Fu) | ((B[w] & 0x0F0F0F0Fu) << 4);
        const uint32_t hi = ((A[w] >> 4) & 0x0F0F0F0Fu) | (B[w] & 0xF0F0F0F0u);
        *reinterpret_cast<uint32_t*>(bs + (row0 + 4 * w) * kB4CmRowStride + col_off) = cm_xpose4(lo, base_lane, 4, m2);
        *reinterpret_cast<uint32_t*>(bs + (row0 + 32 + 4 * w) * kB4CmRowStride + col_off) = cm_xpose4(hi, base_lane, 4, m2);
    }
    if (t < 32) {
        const uint32_t S[4] = {r.sc.x, r.sc.y, r.sc.z, r.sc.w};
        const int gi_s = t >> 3, blk_s = t & 7;
#pragma unroll
        for (int w = 0; w < 4; ++w)
            *reinterpret_cast<uint32_t*>(bs + (blk_s * 16 + 4 * w + gi_s) * kB4CmRowStride) = cm_xpose4(S[w], blk_s, 8, gi_s);
    }
}

template <bool GATHER, bool SWIGLU, bool W4, bool CM = false, bool Sectors = false, bool NV4 = false>
__device__ __forceinline__ void load_stage(int stage, int kt, uint8_t* smem, const int32_t* tok_s, int ntiles,
                                           int brow0, int cnt, int first, const uint8_t* a_codes,
                                           const uint8_t* a_scales, int w_cols, const uint8_t* w_src,
                                           size_t row_bytes, int rb, int half) {
    constexpr bool W4S = W4 || NV4;   // the 96-token W4A8 shape: MXFP4 and NVFP4 weights alike
    constexpr int Tile = W4S ? kTileTokensW4 : kTileTokens;
    constexpr int ACodeBytes = W4S ? kACodeBytes4 : kACodeBytes;
    constexpr int AStage = W4S ? kAStage4 : kAStage;
    constexpr int NS = W4S ? kNS4 : kNS;
    constexpr int BStage = W4S ? kB4Stage : kBStage;
    constexpr int StageRow = NV4 ? kNV4Row : W4 ? kB4Row : kBlockBytes;
    uint8_t* as = smem + stage * AStage;
    uint8_t* bs = smem + NS * AStage + stage * BStage;
    const int n_rows = ntiles * Tile;
    static_assert((W4S ? kBT4 : kBT) * 8 % kThreads == 0);
#pragma unroll
    for (int j = 0; j < (W4S ? kBT4 : kBT) * 8 / kThreads; ++j) {
        const int i = threadIdx.x + j * kThreads;
        if (i >= n_rows * 8) break;
        const int r = i >> 3, q = i & 7;
        const int src_row = GATHER ? tok_s[r] : (brow0 + (first + r < cnt ? r : 0));
        cp_async16(as + swa(r, q << 4), a_codes + (size_t) src_row * (size_t) w_cols + (size_t) kt * kBK + (q << 4));
    }
    if ((int) threadIdx.x < n_rows) {
        const int r = threadIdx.x;
        const int src_row = GATHER ? tok_s[r] : (brow0 + (first + r < cnt ? r : 0));
        cp_async4(as + ACodeBytes + r * 4, a_scales + (size_t) src_row * (size_t) (w_cols >> 5) + (size_t) kt * 4);
    }
    if constexpr (CM) return;   // the weights come through registers (cm_load / cm_store)
    if constexpr (Sectors) {
        static_assert(W4 && !SWIGLU && !GATHER && !CM && !NV4);
        static_assert(kThreads == 256 && kBR == 128 && kBK == 128 && kB4Stage >= 8704);
        // Two 64-row tiles, four blocks each. Split the 64-byte source
        // lines into 32-row warp tiles. Lay out the two halves of each
        // quartet 128 bytes apart, keeping one word per bank and lane.
#pragma unroll
        for (int i = threadIdx.x; i < 512; i += 256) {
            const int tile = i >> 8, ks = (i >> 6) & 3;
            const uint8_t* src = w_src + (2 * rb + tile) * 139264 + (ks & 1) * 69632;
            const int b = 2 * kt + (ks >> 1);
            const int offset = tile * 4096 + (i & 2) * 1024 + 512 * ks
                             + (i & 32) * 4 + (i & 16) * 16 + (i & 12) * 8 + (i & 1) * 16;
            // Consecutive 16-byte stores alternate between two 32-row tiles.
            // Swap 64-byte halves for the second tile to cover all 32 banks.
            cp_async16(bs + (offset ^ ((i & 2) * 32)), src + 4096 + 1024 * b + 16 * (i & 63));
        }
        if (threadIdx.x < 32) {
            const int i = threadIdx.x, tile = i >> 3, ks = (i >> 1) & 3;
            const uint8_t* src = w_src + (2 * rb + (tile >> 1)) * 139264 + (ks & 1) * 69632;
            cp_async16(bs + 8192 + 16 * i, src + 64 * (2 * kt + (ks >> 1)) + 32 * (tile & 1) + 16 * (i & 1));
        }
        return;
    }
    // A 68-, 72- or 132-byte slice starts 0, 4, 8 or 12 bytes into a 16-byte segment.
    // Both ends of the whole matrix are aligned, so all segments stay inside it.
    constexpr int stride = W4S ? kB4RowStride : kBRowStride;
    constexpr int copies = stride / 16;
    for (int i = threadIdx.x; i < kBR * copies; i += kThreads) {
        const int row = i / copies, part = i - row * copies;
        const uint8_t* src = w_src + (size_t) b_row<SWIGLU>(rb, row, half) * row_bytes +
                             (size_t) kt * StageRow;
        const uint8_t* src_al = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(src) & ~(uintptr_t) 15);
        cp_async16(bs + row * stride + part * 16, src_al + part * 16);
    }
}

template <bool GATHER, bool SWIGLU, bool W4, bool CM = false, bool Sectors = false, bool NV4 = false>
__global__ __launch_bounds__(kThreads, W4 || NV4 ? 2 : 1) void gemm_kernel(const GemmArgs a) {
    static_assert(!CM || (W4 && !SWIGLU), "column-major weights: MXFP4, the plain product");
    static_assert(!NV4 || !SWIGLU, "NVFP4 weights take the plain product");
    constexpr bool W4S = W4 || NV4;   // the 96-token W4A8 shape
    constexpr int BT = W4S ? kBT4 : kBT;
    constexpr int Tile = W4S ? kTileTokensW4 : kTileTokens;
    constexpr int BlockTiles = W4S ? kBlockTilesW4 : kBlockTiles;
    constexpr int MT = Tile / 16;
    static_assert(!W4S || (MT >= 1 && MT <= 3), "W4 LiveMT dispatch covers 1..3 16-token steps per tile");
    constexpr int ACodeBytes = W4S ? kACodeBytes4 : kACodeBytes;
    constexpr int AStage = W4S ? kAStage4 : kAStage;
    constexpr int NS = W4S ? kNS4 : kNS;
    constexpr int BStage = W4S ? kB4Stage : kBStage;
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[BT];

    // W4 tasks are one 1D grid in expert-major order, row tile outer and token block inner: each row tile's
    // weight slice stays hot across an expert's token blocks.
    const int rt = a.row_tiles;
    const int key = W4S ? (int) blockIdx.x : (int) blockIdx.y;
    if (key >= (W4S ? a.blk_off[a.n] * rt : a.blk_off[a.n])) return;
    int lo = 0, hi = a.n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if ((W4S ? a.blk_off[mid] * rt : a.blk_off[mid]) <= key) lo = mid; else hi = mid;
    }
    const int j = lo;
    int tp, rb;
    if constexpr (W4S) {
        const int nb = a.blk_off[j + 1] - a.blk_off[j];
        const int local = key - a.blk_off[j] * rt;
        rb = local / nb;
        tp = local - rb * nb;
    } else {
        tp = key - a.blk_off[j];
        rb = (int) blockIdx.x;
    }
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * BT;
    if (first >= cnt) return;
    const int ntiles = min(BlockTiles, (cnt - first + Tile - 1) / Tile);
    const int nkt = a.w_cols / kBK;
    const size_t row_bytes = (size_t) nkt * (NV4 ? kNV4Row : W4 ? kB4Row : kBlockBytes);
    const uint8_t* w_src = (a.blobs ? (const uint8_t*) a.blobs[j] : a.base + (size_t) j * a.stride) + a.w_off;
    const int brow0 = a.bounds[j] + first;
    // The NVFP4 FP32 tail, once per CTA: the up product reads tail[0] (its two gateless halves share the up scale),
    // the down product tail[2]; both applied at the epilogue, after the row dot, like the decode kernels.
    float tail_scale = 1.0f;
    if constexpr (NV4) tail_scale = ((const float*) (w_src + a.tail_off))[a.tail_idx];

    if constexpr (GATHER) {
        if ((int) threadIdx.x < ntiles * Tile)
            tok_s[threadIdx.x] = a.ids[brow0 + (first + (int) threadIdx.x < cnt ? (int) threadIdx.x : 0)];
        __syncthreads();
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;   // 2 token tiles x 4 row quarters
    const bool live = warp_m < ntiles;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = ((lane >> 4) & 1) * 16;
    const int sfa_row = ((lane & 1) << 3) | group;


    bool mt_live[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        mt_live[mt] = true;
        if constexpr (W4S) mt_live[mt] = first + warp_m * Tile + mt * 16 < cnt;
    }
    unsigned b_base_mod16[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int sr = b_tile_row<SWIGLU>(warp_n, r) + group;
        const uint8_t* base_row = w_src + (size_t) b_row<SWIGLU>(rb, sr, a.half) * row_bytes;
        b_base_mod16[r] = (CM || Sectors) ? 0u : (unsigned) (reinterpret_cast<uintptr_t>(base_row) & 15u);
    }

    static_assert(NS == 2);
    float acc[MT][4][4] = {};
#pragma unroll
    for (int s0 = 0; s0 < NS - 1; ++s0) {
        if (s0 < nkt)
            load_stage<GATHER, SWIGLU, W4, CM, Sectors, NV4>(s0, s0, smem, tok_s, ntiles, brow0, cnt, first,
                                                             a.a_codes, a.a_scales, a.w_cols, w_src, row_bytes, rb, a.half);
        cp_commit();
    }
    // Column-major weights: stage 0's into its tile now; stage kt + 1's loads are in flight across stage kt's MMAs and
    // written into the other tile after them (its last reads were before this stage's barrier, the next after the next).
    const int64_t w_rows_all = (int64_t) a.row_tiles * kBR;
    [[maybe_unused]] CmRegs cm;
    if constexpr (CM) {
        cm_load(cm, w_src, w_rows_all, 0, rb);
        cm_store(cm, smem + NS * AStage);
    }

    for (int kt = 0; kt < nkt; ++kt) {
        // The same barrier covers the copies into this stage and the last reads from the other one.
        cp_wait<0>();
        __syncthreads();
        if (kt + 1 < nkt) {
            load_stage<GATHER, SWIGLU, W4, CM, Sectors, NV4>((kt + 1) % NS, kt + 1, smem, tok_s, ntiles, brow0, cnt, first,
                                                             a.a_codes, a.a_scales, a.w_cols, w_src, row_bytes, rb, a.half);
            cp_commit();
            if constexpr (CM) cm_load(cm, w_src, w_rows_all, kt + 1, rb);
        }

        if constexpr (NV4) {
            // Widen this stage's NVFP4 rows into the E4M3 buffer; the next stage's cp.async runs beside it.
            widen_nv4(smem + NS * AStage + (kt % NS) * BStage, smem + kSmemBytes4,
                      smem + kSmemBytes4 + kBR * kBK,
                      (int) ((reinterpret_cast<uintptr_t>(w_src) + (size_t) kt * kNV4Row) & 15u));
            __syncthreads();
        }

        if (live) {
            const int st = kt % NS;
            const uint8_t* as = smem + st * AStage;
            const uint8_t* bs = smem + NS * AStage + st * BStage;
            const uint32_t* asc = reinterpret_cast<const uint32_t*>(as + ACodeBytes);
            if constexpr (NV4) {
                // Plain m16n8k16 FP8 MMAs over the widened E4M3 codes; each k16 step's partial product is multiplied
                // once by its activation UE8M0 scale (per 32) and weight UE4M3 scale (per 16) in FP32, then added to
                // the accumulator, so no scale is re-quantized and no prior contribution is rescaled. `bs` is unused:
                // widen_nv4 read it.
                (void) bs;
                const uint8_t* ws = smem + kSmemBytes4;
                const uint8_t* wsc = ws + kBR * kBK;
                // Per-r, per-ks weight scales depend only on the output column, not on mt: gather them once.
                float wscale[4][8][2];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int nbase = warp_n * 32 + r * 8;
#pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        wscale[r][ks][0] = ue4m3_whole_f(wsc[(nbase + 2 * tig) * 8 + ks]);
                        wscale[r][ks][1] = ue4m3_whole_f(wsc[(nbase + 2 * tig + 1) * 8 + ks]);
                    }
                }
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if (!mt_live[mt]) continue;
                    const int mbase = warp_m * Tile + mt * 16;
#pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        const unsigned a0 = *reinterpret_cast<const uint32_t*>(
                            as + swa(mbase + group, ks * 16 + tig * 4));
                        const unsigned a1 = *reinterpret_cast<const uint32_t*>(
                            as + swa(mbase + group + 8, ks * 16 + tig * 4));
                        const float as0 = ue8m0_f((asc[mbase + group] >> ((ks >> 1) * 8)) & 0xFFu);
                        const float as1 = ue8m0_f((asc[mbase + group + 8] >> ((ks >> 1) * 8)) & 0xFFu);
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const int sr = warp_n * 32 + r * 8 + group;
                            const unsigned b = *reinterpret_cast<const uint32_t*>(
                                ws + sr * kBK + ((ks * 16 + tig * 4) ^ ((sr & 7) << 4)));
                            float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            mma_k16(part, a0, a1, b);
                            const float ws0 = wscale[r][ks][0], ws1 = wscale[r][ks][1];
                            acc[mt][r][0] += part[0] * (as0 * ws0);
                            acc[mt][r][1] += part[1] * (as0 * ws1);
                            acc[mt][r][2] += part[2] * (as1 * ws0);
                            acc[mt][r][3] += part[3] * (as1 * ws1);
                        }
                    }
                }
            } else {

            auto compute = [&]<int LiveMT>() {
                unsigned sfa[LiveMT];
#pragma unroll
                for (int mt = 0; mt < LiveMT; ++mt) sfa[mt] = asc[warp_m * Tile + mt * 16 + sfa_row];

                unsigned sfb[4];
                const uint8_t* bp[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int sr = b_tile_row<SWIGLU>(warp_n, r) + group;
                    const int pad = (CM || Sectors) ? 0 : (int) ((b_base_mod16[r] + kt * (W4 ? kB4Row : kBlockBytes)) & 15u);
                    [[maybe_unused]] const uint8_t* p = bs + sr * (CM ? kB4CmRowStride : (W4 ? kB4RowStride : kBRowStride)) + pad;
                    if constexpr (Sectors) {
                        const uint8_t* scales = bs + 8192 + warp_n * 128 + (sr & 31);
                        bp[r] = bs + warp_n * 2048 + 32 * (tig ^ ((warp_n & 1) * 2)) + 4 * group;
                        const unsigned v = scales[32 * tig];
                        sfb[r] = v == 255u ? 0u : v;
                    } else if constexpr (CM) {   // the row's four scales, then its four blocks' 16 bytes of pairs
                        bp[r] = p + 4;
                        const unsigned v = p[tig];
                        sfb[r] = v == 255u ? 0u : v;
                    } else if constexpr (W4) {   // one raw block's scale per lane
                        bp[r] = p;
                        const unsigned v = p[tig * kB4Block];
                        sfb[r] = v == 255u ? 0u : v;
                    } else {
                        bp[r] = p + 4;
                        const unsigned v = *reinterpret_cast<const uint32_t*>(p);
                        sfb[r] = v & ~__vcmpeq4(v, 0xffffffffu);
                    }
                }

                auto step = [&]<int KS>() {
                    unsigned af[LiveMT][4];
#pragma unroll
                    for (int mt = 0; mt < LiveMT; ++mt)
                        ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                              smem_addr(as + swa(warp_m * Tile + mt * 16 + a_row, KS * 32 + a_col)));
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        unsigned b0, b1;
                        if constexpr (Sectors) {
                            const uint32_t* w = reinterpret_cast<const uint32_t*>(bp[r] + 512 * KS);
                            const int perm = r & 1 ? 0x7632 : 0x5410;
                            const uint32_t x = __byte_perm(w[0], w[32], perm);
                            const uint32_t y = __byte_perm(w[64], w[96], perm);
                            const unsigned shift = r < 2 ? 0 : 4;
                            b0 = ((x >> shift) & 0x0F0F0F0Fu) << 2;
                            b1 = ((y >> shift) & 0x0F0F0F0Fu) << 2;
                        } else if constexpr (CM) {   // bytes 4t..4t+3 of block KS's pairs, word-aligned in the tile
                            const uint32_t x = *reinterpret_cast<const uint32_t*>(bp[r] + KS * 16 + 4 * tig);
                            b0 = (x & 0x0F0F0F0Fu) << 2;
                            b1 = (x >> 2) & 0x3C3C3C3Cu;
                        } else if constexpr (W4) {   // bytes 4t..4t+3 of block KS's pairs (from a 4-byte-aligned row: funnel two words)
                            constexpr int kOff = (KS * kB4Block + 1) & 3;
                            const uint32_t* w = reinterpret_cast<const uint32_t*>(bp[r] + KS * kB4Block + 1 - kOff + 4 * tig);
                            const uint32_t x = kOff ? __funnelshift_r(w[0], w[1], 8 * kOff) : w[0];
                            b0 = (x & 0x0F0F0F0Fu) << 2;   // E2M1 codes where the MMA reads them: bits 5..2
                            b1 = (x >> 2) & 0x3C3C3C3Cu;
                        } else {
                            const uint8_t* q = bp[r] + KS * 32;
                            b0 = *reinterpret_cast<const uint32_t*>(q + 4 * tig);
                            b1 = *reinterpret_cast<const uint32_t*>(q + 16 + 4 * tig);
                        }
#pragma unroll
                        for (int mt = 0; mt < LiveMT; ++mt)
                            mma_mxfp8<KS, W4>(acc[mt][r], af[mt], b0, b1, sfa[mt], sfb[r]);
                    }
                };
                step.template operator()<0>();
                step.template operator()<1>();
                step.template operator()<2>();
                step.template operator()<3>();
            };
            if constexpr (W4) {
                if constexpr (MT == 1) compute.template operator()<1>();
                else if constexpr (MT == 2) {
                    if (mt_live[1]) compute.template operator()<2>();
                    else compute.template operator()<1>();
                } else {
                    if (mt_live[2]) compute.template operator()<MT>();
                    else if (mt_live[1]) compute.template operator()<2>();
                    else compute.template operator()<1>();
                }
            } else {
                compute.template operator()<MT>();
            }
            }   // NV4 / block_scale compute
        }
        if constexpr (CM) {
            if (kt + 1 < nkt) cm_store(cm, smem + NS * AStage + ((kt + 1) % NS) * BStage);
        }
    }

    if (!live) return;

    const int base_m = warp_m * Tile + group;
    if constexpr (SWIGLU) {
        const bool scg = a.gate_softcap > 0.0f, scu = a.up_softcap > 0.0f;
        const float cg = a.gate_softcap, cu = a.up_softcap;
        const float inv_cg = scg ? 1.0f / cg : 0.0f, inv_cu = scu ? 1.0f / cu : 0.0f;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {

            if constexpr (W4S) {
                if (!mt_live[mt]) continue;
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int col = rb * 64 + warp_n * 16 + r * 8 + 2 * tig;
                    const float g0 = acc[mt][r][2 * h], g1 = acc[mt][r][2 * h + 1];
                    const float u0 = acc[mt][r + 2][2 * h], u1 = acc[mt][r + 2][2 * h + 1];
                    float v0, v1;
                    if (a.gelu) {
                        v0 = __fmul_rn(gelu_tanh(g0), u0);
                        v1 = __fmul_rn(gelu_tanh(g1), u1);
                    } else {
                        const float gc0 = scg ? cg * fast_tanh(g0 * inv_cg) : g0;
                        const float gc1 = scg ? cg * fast_tanh(g1 * inv_cg) : g1;
                        const float uc0 = scu ? cu * fast_tanh(u0 * inv_cu) : u0;
                        const float uc1 = scu ? cu * fast_tanh(u1 * inv_cu) : u1;
                        v0 = __fmul_rn(__fmul_rn(gc0, fast_sigmoid(g0)), uc0);
                        v1 = __fmul_rn(__fmul_rn(gc1, fast_sigmoid(g1)), uc1);
                    }
                    if (a.dst_f16)
                        *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
        }
    } else if (a.mx_codes) {
        // A warp's 32 columns of a row are one MXFP8 block, spread over the 4 lanes of its group (8 values each):
        // the block's amax over those lanes, then each lane's codes, and lane 0 of the group the scale (the same
        // codes and scale as relu2 followed by quantize_tokens).
        const float cap = a.relu2_cap;
        const int64_t F = (int64_t) a.row_tiles * kBR;
        const int blk = rb * (kBR / 32) + warp_n;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {

            if constexpr (W4S) {
                if (!mt_live[mt]) continue;
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                const bool row_live = first + lr < cnt;
                float v[8];
                float amax = 0.0f;
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        // The NVFP4 tail scales the up dot before the squared ReLU, as the CPU gateless fix does.
                        const float c = fmaxf(cap * tanhf(acc[mt][r][2 * h + e] * tail_scale / cap), 0.0f);
                        v[2 * r + e] = c * c;
                        amax = fmaxf(amax, v[2 * r + e]);
                    }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                if (!row_live) continue;
                float inv;
                const uint8_t sb = block_scale(amax, inv);
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
                uint8_t* row = a.mx_codes + out_row * F + rb * kBR + warp_n * 32 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    *reinterpret_cast<uint16_t*>(row + r * 8) = (uint16_t) __nv_cvt_float2_to_fp8x2(
                        make_float2(v[2 * r] * inv, v[2 * r + 1] * inv), __NV_SATFINITE, __NV_E4M3);
                if (tig == 0) a.mx_scales[out_row * (F >> 5) + blk] = sb;
            }
        }
    } else if (a.dst_weights) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            if constexpr (W4) {
                if (!mt_live[mt]) continue;
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t tok = (int64_t) a.dst_tok[brow0 + lr];
                const int64_t wi = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
                const float wt = a.dst_weights[wi];
                float* dst_r = a.dst + tok * a.ld_dst;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int col = rb * kBR + warp_n * 32 + r * 8 + 2 * tig;
                    atomicAdd(dst_r + col + 0, acc[mt][r][2 * h] * wt);
                    atomicAdd(dst_r + col + 1, acc[mt][r][2 * h + 1] * wt);
                }
            }
        }
    } else {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {

            if constexpr (W4S) {
                if (!mt_live[mt]) continue;
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int col = rb * kBR + warp_n * 32 + r * 8 + 2 * tig;
                    const float v0 = acc[mt][r][2 * h] * tail_scale, v1 = acc[mt][r][2 * h + 1] * tail_scale;
                    if (a.dst_f16)
                        *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
        }
    }
}

// One stage of the native FP4 kernel: one (two-term: each term's) 96-token activation k-tile and the 128 weight rows.
template <bool GATHER, bool TWO>
__device__ __forceinline__ void load_stage_nv4f(int stage, int kt, uint8_t* smem, const int32_t* tok_s, int ntiles,
                                                int brow0, int cnt, int first, int w_cols, const uint8_t* a_codes,
                                                const uint8_t* a_scales, const uint8_t* w_src, size_t row_bytes, int rb) {
    constexpr int TM = TWO ? 2 : 1;
    constexpr int Stage = n4_stage_bytes<TWO>();
    uint8_t* sbase = smem + stage * Stage;
    const int n_rows = ntiles * kN4Tile;
    const size_t code_row = (size_t) (TWO ? w_cols : w_cols / 2);
    const size_t scale_row = (size_t) (TWO ? w_cols / 8 : w_cols / 16);
#pragma unroll
    for (int u = 0; u < TM; ++u) {
        const int ka = TWO ? 2 * kt + u : kt;
        uint8_t* as = sbase + u * kN4ATermBytes;
        for (int i = threadIdx.x; i < n_rows * 4; i += kThreads) {
            const int r = i >> 2, q = i & 3;
            const int src_row = GATHER ? tok_s[r] : (brow0 + (first + r < cnt ? r : 0));
            cp_async16(as + r * kN4RowBytes + ((q ^ ((r >> 1) & 3)) << 4),
                       a_codes + (size_t) src_row * code_row + (size_t) ka * 64 + q * 16);
        }
        if ((int) threadIdx.x < n_rows) {
            const int r = threadIdx.x;
            const int src_row = GATHER ? tok_s[r] : (brow0 + (first + r < cnt ? r : 0));
            cp_async8(as + kN4ACodeBytes + r * kN4ScaleRowBytes,
                      a_scales + (size_t) src_row * scale_row + (size_t) ka * 8);
        }
    }
    uint8_t* bs = sbase + TM * kN4ATermBytes;
    constexpr int copies = kB4RowStride / 16;   // 5 x 16 B, source aligned down to 16
    for (int i = threadIdx.x; i < kBR * copies; i += kThreads) {
        const int row = i / copies, part = i - row * copies;
        const uint8_t* src = w_src + (size_t) (rb * kBR + row) * row_bytes + (size_t) kt * kNV4Row;
        const uint8_t* src_al = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(src) & ~(uintptr_t) 15);
        cp_async16(bs + row * kB4RowStride + part * 16, src_al + part * 16);
    }
}

// Native NVFP4 experts x FP4 activation planes (mxf4nvf4.block_scale m16n8k64, W4A4) on the 96-token W4 blocks.
// The squared-ReLU epilogue writes FP4 planes for the down product; the plain epilogue writes the downs product's
// FP32 (or FP16) rows. Both multiply the FP32 tail at the epilogue (up before the squared ReLU, down after).
template <bool GATHER, bool TWO>
__global__ __launch_bounds__(kThreads, 2) void gemm_nv4f_kernel(const GemmArgs a) {
    constexpr int TM = TWO ? 2 : 1;
    constexpr int Tile = kN4Tile;
    constexpr int BT = kN4BT;
    constexpr int MT = Tile / 16;
    constexpr int AStage = TM * kN4ATermBytes;
    constexpr int Stage = n4_stage_bytes<TWO>();
    constexpr int NS = kN4NS;
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[BT];

    const int rt = a.row_tiles;
    const int key = (int) blockIdx.x;
    if (key >= a.blk_off[a.n] * rt) return;
    int lo = 0, hi = a.n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (a.blk_off[mid] * rt <= key) lo = mid; else hi = mid;
    }
    const int j = lo;
    const int nb = a.blk_off[j + 1] - a.blk_off[j];
    const int local = key - a.blk_off[j] * rt;
    const int rb = local / nb;
    const int tp = local - rb * nb;
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * BT;
    if (first >= cnt) return;
    const int ntiles = min(2, (cnt - first + Tile - 1) / Tile);
    const int nkt = a.w_cols / kBK;
    const size_t row_bytes = (size_t) (a.w_cols / 64) * 36;
    const uint8_t* blob = a.blobs ? (const uint8_t*) a.blobs[j] : a.base + (size_t) j * a.stride;
    const uint8_t* w_src = blob + a.w_off;
    const int brow0 = a.bounds[j] + first;
    const float tail_scale = ((const float*) (w_src + a.tail_off))[a.tail_idx];

    if constexpr (GATHER) {
        if ((int) threadIdx.x < ntiles * Tile)
            tok_s[threadIdx.x] = a.ids[brow0 + (first + (int) threadIdx.x < cnt ? (int) threadIdx.x : 0)];
        __syncthreads();
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;   // 2 token tiles x 4 row quarters
    const bool live = warp_m < ntiles;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = ((lane >> 4) & 1) * 16;
    const int sfa_row = ((lane & 1) << 3) | group;

    bool mt_live[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) mt_live[mt] = first + warp_m * Tile + mt * 16 < cnt;

    float acc[MT][4][4] = {};
    load_stage_nv4f<GATHER, TWO>(0, 0, smem, tok_s, ntiles, brow0, cnt, first, a.w_cols, a.a_codes, a.a_scales,
                                  w_src, row_bytes, rb);
    cp_commit();
    for (int kt = 0; kt < nkt; ++kt) {
        cp_wait<0>();
        __syncthreads();
        if (kt + 1 < nkt) {
            load_stage_nv4f<GATHER, TWO>((kt + 1) % NS, kt + 1, smem, tok_s, ntiles, brow0, cnt, first, a.w_cols,
                                          a.a_codes, a.a_scales, w_src, row_bytes, rb);
            cp_commit();
        }
        if (!live) continue;
        const int st = kt % NS;
        const uint8_t* sbase = smem + st * Stage;
        const uint8_t* bs = sbase + AStage;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            unsigned b0[4], b1[4], sb[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int sr = warp_n * 32 + r * 8 + group;
                const uintptr_t src_addr = reinterpret_cast<uintptr_t>(w_src) +
                                           (size_t) (rb * kBR + sr) * row_bytes + (size_t) kt * kNV4Row;
                const int pad = (int) (src_addr & 15u);
                const uint8_t* p = bs + sr * kB4RowStride + pad + s * 36;
                b0[r] = *reinterpret_cast<const uint32_t*>(p + 4 + 4 * tig);
                b1[r] = *reinterpret_cast<const uint32_t*>(p + 20 + 4 * tig);
                // scale bytes: bit 7 ignored, 0x7F (NaN in hardware) as 0
                const unsigned v = *reinterpret_cast<const uint32_t*>(p) & 0x7f7f7f7fu;
                sb[r] = v & ~__vcmpeq4(v, 0x7f7f7f7fu);
            }
#pragma unroll
            for (int u = 0; u < TM; ++u) {
                const uint8_t* as = sbase + u * kN4ATermBytes;
                unsigned af[MT][4], asc[MT];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int row = warp_m * Tile + mt * 16 + a_row;
                    ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                          smem_addr(as + row * kN4RowBytes + swz_fp4(row, s * 32 + a_col)));
                    asc[mt] = *reinterpret_cast<const uint32_t*>(
                        as + kN4ACodeBytes + (warp_m * Tile + mt * 16 + sfa_row) * kN4ScaleRowBytes + 4 * s);
                }
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
                    if (mt_live[mt])
#pragma unroll
                        for (int r = 0; r < 4; ++r) mma_nv4f(acc[mt][r], af[mt], b0[r], b1[r], asc[mt], sb[r]);
            }
        }
    }
    cp_wait<0>();
    if (!live) return;

    const int base_m = warp_m * Tile + group;
    if (a.mx_codes) {
        const float cap = a.relu2_cap;
        const float g = a.relu2_g;
        const float inv_g = g > 0.0f ? 1.0f / g : 0.0f;
        const int64_t F = (int64_t) a.row_tiles * kBR;
        const size_t code_row = (size_t) (TWO ? F : F / 2);
        const size_t scale_row = (size_t) (TWO ? F / 8 : F / 16);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            if (!mt_live[mt]) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                const bool row_live = first + lr < cnt;
                const int src_row = GATHER ? tok_s[lr] : (brow0 + (first + lr < cnt ? lr : 0));
                const float g_row = a.act_gs ? a.act_gs[src_row] : a.act_g;
                const float sc = g_row * tail_scale;
                float v[4][2];
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float c = fmaxf(cap * tanhf(acc[mt][r][2 * h + e] * sc / cap), 0.0f);
                        v[r][e] = c * c;
                    }
                const int64_t out_row = row_live ? (a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr)) : 0;
#pragma unroll
                for (int sl = 0; sl < 2; ++sl) {
                    const int rlow = 2 * sl, rhigh = 2 * sl + 1;
                    const float x_l0 = v[rlow][0], x_l1 = v[rlow][1];
                    const float x_h0 = v[rhigh][0], x_h1 = v[rhigh][1];
                    float amax = fmaxf(fmaxf(fabsf(x_l0), fabsf(x_l1)), fmaxf(fabsf(x_h0), fabsf(x_h1)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    const uint8_t sb = __nv_cvt_float_to_fp8(amax * inv_g * (1.0f / 6.0f), __NV_SATFINITE,
                                                             __NV_E4M3);
                    const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
                    const float sd_g = sd * g;
                    const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
                    const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
                    const uint8_t c0 = e2m1_pair(x_l0, x_h0, inv);
                    const uint8_t c1 = e2m1_pair(x_l1, x_h1, inv);
                    const int sub = warp_n * 2 + sl;
                    const int ka = TWO ? 2 * rb : rb;
                    if constexpr (TWO) {
                        const float r_l0 = x_l0 - e2m1_signed_val(c0 & 15u, sd_g);
                        const float r_h0 = x_h0 - e2m1_signed_val(c0 >> 4, sd_g);
                        const float r_l1 = x_l1 - e2m1_signed_val(c1 & 15u, sd_g);
                        const float r_h1 = x_h1 - e2m1_signed_val(c1 >> 4, sd_g);
                        float rmax = fmaxf(fmaxf(fabsf(r_l0), fabsf(r_l1)), fmaxf(fabsf(r_h0), fabsf(r_h1)));
                        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
                        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
                        const uint8_t sb2 = __nv_cvt_float_to_fp8(rmax * inv_g * (1.0f / 6.0f), __NV_SATFINITE,
                                                                  __NV_E4M3);
                        const float sd2 = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb2, __NV_E4M3)));
                        const float sd2_g = sd2 * g;
                        const float raw_inv2 = sd2_g > 0.0f ? 1.0f / sd2_g : 0.0f;
                        const float inv2 = isfinite(raw_inv2) ? raw_inv2 : 0.0f;
                        const uint8_t c20 = e2m1_pair(r_l0, r_h0, inv2);
                        const uint8_t c21 = e2m1_pair(r_l1, r_h1, inv2);
                        if (row_live) {
                            uint8_t* crow = a.mx_codes + out_row * code_row + (size_t) (ka + 1) * 64 + sub * 8 + 2 * tig;
                            *reinterpret_cast<uint16_t*>(crow) = (uint16_t) c20 | ((uint16_t) c21 << 8);
                            if (tig == 0)
                                a.mx_scales[out_row * scale_row + (size_t) (ka + 1) * 8 + sub] = sb2;
                        }
                    }
                    if (row_live) {
                        uint8_t* crow = a.mx_codes + out_row * code_row + (size_t) ka * 64 + sub * 8 + 2 * tig;
                        *reinterpret_cast<uint16_t*>(crow) = (uint16_t) c0 | ((uint16_t) c1 << 8);
                        if (tig == 0) a.mx_scales[out_row * scale_row + (size_t) ka * 8 + sub] = sb;
                    }
                }
            }
        }
    } else {
        const float sc = tail_scale * a.act_g;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            if (!mt_live[mt]) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int col = rb * kBR + warp_n * 32 + r * 8 + 2 * tig;
                    const float v0 = acc[mt][r][2 * h] * sc, v1 = acc[mt][r][2 * h + 1] * sc;
                    if (a.dst_f16)
                        *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
        }
    }
}

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) { return scale_off(rows, cols) + (size_t) rows * (size_t) (cols >> 5); }

size_t fp4_act_bytes(int64_t rows, int64_t cols, bool two) {
    return fp4_scale_off(rows, cols, two) + (size_t) rows * (size_t) (two ? cols / 8 : cols / 16);
}

static void plan_blocks_for(const int32_t* bounds, int n, int32_t* blk_off, void* stream, const char* name,
                            int block_tokens) {
    if (n <= 0 || n > 1024) {
        basalt::log::error("basalt", "prefill mxfp8: %s n=%d", name, n);
        std::exit(1);
    }
    int p2 = 1;
    while (p2 < n) p2 <<= 1;
    plan_blocks_kernel<<<1, p2, 0, (cudaStream_t) stream>>>(bounds, n, blk_off, block_tokens);
    ck("plan_blocks");
}

void plan_blocks(const int32_t* bounds, int n, int32_t* blk_off, void* stream) {
    plan_blocks_for(bounds, n, blk_off, stream, "plan_blocks", kBT);
}

void plan_blocks_w4(const int32_t* bounds, int n, int32_t* blk_off, void* stream) {
    plan_blocks_for(bounds, n, blk_off, stream, "plan_blocks_w4", kBT4);
}

void quantize_tokens(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_tokens cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_mxfp8_kernel<float><<<grid, threads, 0, (cudaStream_t) stream>>>(
        x, rows, cols, ld, codes, codes + scale_off(rows, cols), nullptr, nullptr, nullptr);
    ck("quantize_tokens");
}

void quantize_tokens_fp4(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, float* gs, void* stream,
                         bool two) {
    if (rows <= 0) return;
    if (cols % 128 != 0 || !gs) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_tokens_fp4 cols %lld", (long long) cols);
        std::exit(1);
    }
    auto* codes = static_cast<uint8_t*>(act);
    auto* scales = codes + fp4_scale_off(rows, cols, two);
    const unsigned grid = (unsigned) ((rows + 7) / 8);
    if (two)
        quantize_tokens_fp4_kernel<true><<<grid, kThreads, 0, (cudaStream_t) stream>>>(x, rows, cols, ld, codes, scales,
                                                                                      gs);
    else
        quantize_tokens_fp4_kernel<false><<<grid, kThreads, 0, (cudaStream_t) stream>>>(x, rows, cols, ld, codes, scales,
                                                                                       gs);
    ck("quantize_tokens_fp4");
}

void quantize_f16(const uint16_t* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_f16 cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_mxfp8_kernel<uint16_t><<<grid, threads, 0, (cudaStream_t) stream>>>(
        x, rows, cols, ld, codes, codes + scale_off(rows, cols), nullptr, nullptr, nullptr);
    ck("quantize_f16");
}

void quantize_range(const float* x, int64_t cols, int64_t ld, void* act, int64_t act_rows, const int32_t* first,
                    const int32_t* end, int64_t max_rows, void* stream) {
    if (max_rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_range cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) max_rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_mxfp8_kernel<float><<<grid, threads, 0, (cudaStream_t) stream>>>(
        x, act_rows, cols, ld, codes, codes + scale_off(act_rows, cols), first, end, nullptr);
    ck("quantize_range");
}

void quantize_rows(const float* x, const int32_t* ids, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_rows cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_mxfp8_kernel<float><<<grid, threads, 0, (cudaStream_t) stream>>>(
        x, rows, cols, ld, codes, codes + scale_off(rows, cols), nullptr, nullptr, ids);
    ck("quantize_rows");
}

void swiglu_clamped_quantize(const float* gate, const float* up, int64_t rows, int64_t n_ff, float limit, void* act,
                             void* stream) {
    if (rows <= 0) return;
    if (n_ff % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: swiglu_clamped_quantize n_ff %lld", (long long) n_ff);
        std::exit(1);
    }
    const int gpr = (int) (n_ff >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    swiglu_clamped_mxfp8_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(gate, up, rows, n_ff, limit, codes,
                                                                             codes + scale_off(rows, n_ff));
    ck("swiglu_clamped_quantize");
}

namespace {
__global__ void write_table_kernel(const BlobTable t, unsigned long long* __restrict__ dst) {
    if ((int) threadIdx.x < t.n) dst[threadIdx.x] = (unsigned long long) (uintptr_t) t.blob[threadIdx.x];
}
}  // namespace

void write_table(const BlobTable& t, unsigned long long* dst, void* stream) {
    if (t.n <= 0) return;
    if (t.n > kTableMax) {
        basalt::log::error("basalt", "prefill mxfp8: write_table n=%d", t.n);
        std::exit(1);
    }
    write_table_kernel<<<1, kTableMax, 0, (cudaStream_t) stream>>>(t, dst);
    ck("write_table");
}

void run(const Product& p, void* stream) {
    if (p.blocks <= 0 || p.n <= 0) return;
    if (p.down_sectors && (p.colmajor_w4 || !p.w_mxfp4 || p.swiglu || p.ids || p.relu2_act ||
                           p.w_rows != 768 || p.w_cols != 4096)) {
        basalt::log::error("basalt", "prefill mxfp8: bad resident MXFP4 down product");
        std::exit(1);
    }
    if (p.w_rows % kBR != 0 || p.w_cols % kBK != 0 || p.n > 1024) {
        basalt::log::error("basalt", "prefill mxfp8: bad shape [%lld x %lld] n=%d",
                           (long long) p.w_rows, (long long) p.w_cols, p.n);
        std::exit(1);
    }
    static std::atomic<bool> raised[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (!raised[dev].load(std::memory_order_acquire)) {
        auto opt = [](auto fn) {
            if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes) != cudaSuccess) {
                basalt::log::error("basalt", "prefill mxfp8: shared-memory opt-in failed");
                std::exit(1);
            }
        };
        opt(gemm_kernel<true, true, false>);
        opt(gemm_kernel<false, true, false>);
        opt(gemm_kernel<true, false, false>);
        opt(gemm_kernel<false, false, false>);
        if (cudaFuncSetAttribute(gemm_kernel<true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes4) !=
                cudaSuccess ||
            cudaFuncSetAttribute(gemm_kernel<false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes4) !=
                cudaSuccess ||
            cudaFuncSetAttribute(gemm_kernel<true, false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 kSmemBytes4) != cudaSuccess ||
            cudaFuncSetAttribute(gemm_kernel<false, false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 kSmemBytes4) != cudaSuccess ||
            cudaFuncSetAttribute(gemm_kernel<false, false, true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 kSmemBytes4) != cudaSuccess ||
            cudaFuncSetAttribute(gemm_kernel<true, false, false, false, false, true>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytesNv4) != cudaSuccess ||
            cudaFuncSetAttribute(gemm_kernel<false, false, false, false, false, true>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytesNv4) != cudaSuccess ||
            cudaFuncSetAttribute(gemm_nv4f_kernel<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 n4_smem_bytes<false>()) != cudaSuccess ||
            cudaFuncSetAttribute(gemm_nv4f_kernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 n4_smem_bytes<false>()) != cudaSuccess ||
            cudaFuncSetAttribute(gemm_nv4f_kernel<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 n4_smem_bytes<true>()) != cudaSuccess ||
            cudaFuncSetAttribute(gemm_nv4f_kernel<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 n4_smem_bytes<true>()) != cudaSuccess) {
            basalt::log::error("basalt", "prefill mxfp8: shared-memory opt-in failed");
            std::exit(1);
        }
        raised[dev].store(true, std::memory_order_release);
    }
    GemmArgs a{};
    a.base = p.base;
    a.blobs = p.blobs;
    a.stride = p.stride;
    a.w_off = p.w_off;
    a.a_codes = static_cast<const uint8_t*>(p.act);
    a.a_scales = a.a_codes + (p.w_nvfp4_fp4 ? fp4_scale_off(p.act_rows, p.w_cols, p.fp4_two)
                                           : scale_off(p.act_rows, p.w_cols));
    a.bounds = p.bounds;
    a.blk_off = p.blk_off;
    a.ids = p.ids;
    a.dst_ids = p.dst_ids;
    a.dst_tok = p.dst_tok;
    a.dst_weights = p.dst_weights;
    a.dst = p.dst;
    a.dst_f16 = p.dst_f16;
    a.ld_dst = p.ld_dst;
    a.n = p.n;
    a.w_cols = (int) p.w_cols;
    a.half = (int) (p.w_rows / 2);
    a.row_tiles = (int) (p.w_rows / kBR);
    a.gate_softcap = p.gate_softcap;
    a.up_softcap = p.up_softcap;
    a.gelu = p.gelu;
    if (p.dst_weights && (!p.dst_tok || p.swiglu || p.relu2_act || p.dst_f16 || !p.dst)) {
        basalt::log::error("basalt", "prefill mxfp8: weighted scatter-add takes plain FP32 dst + dst_tok");
        std::exit(1);
    }
    a.tail_idx = p.tail_idx;
    a.tail_off = p.tail_off;
    a.act_gs = p.act_gs;
    a.act_g = p.act_g;
    a.relu2_g = p.relu2_g;
    a.relu2_fp4 = p.relu2_fp4;
    if (p.relu2_act) {
        if (p.swiglu) {
            basalt::log::error("basalt", "prefill mxfp8: the squared-ReLU planes take the plain product");
            std::exit(1);
        }
        a.mx_codes = static_cast<uint8_t*>(p.relu2_act);
        a.mx_scales = a.mx_codes + (p.w_nvfp4_fp4 ? fp4_scale_off(p.relu2_rows, p.w_rows, p.fp4_two)
                                                 : scale_off(p.relu2_rows, p.w_rows));
        a.relu2_cap = p.relu2_cap;
    }
    const dim3 grid((unsigned) (p.w_rows / kBR), (unsigned) p.blocks);
    cudaStream_t s = (cudaStream_t) stream;
    if (p.colmajor_w4 && !p.w_mxfp4) {
        basalt::log::error("basalt", "prefill mxfp8: column-major weights take MXFP4 blocks");
        std::exit(1);
    }
    if (p.w_nvfp4_fp4) {
        if (!p.w_nvfp4 || p.w_mxfp4 || p.colmajor_w4 || p.swiglu || p.tail_idx < 0 || p.tail_idx > 2 ||
            p.tail_off == 0 || p.relu2_fp4 != (p.relu2_act != nullptr) || (p.relu2_fp4 && !(p.relu2_g > 0.0f)) ||
            p.w_off % 8 != 0) {
            basalt::log::error("basalt", "prefill mxfp8: native NVFP4 weights take the plain product with a tail slot");
            std::exit(1);
        }
        if (!p.blobs && (p.stride % 8 != 0 || reinterpret_cast<uintptr_t>(p.base) % 8 != 0)) {
            basalt::log::error("basalt", "prefill mxfp8: native NVFP4 weights take 8-byte aligned blobs");
            std::exit(1);
        }
        const dim3 wgrid((unsigned) (p.blocks * a.row_tiles));
        if (p.fp4_two) {
            if (p.ids) gemm_nv4f_kernel<true, true><<<wgrid, kThreads, n4_smem_bytes<true>(), s>>>(a);
            else       gemm_nv4f_kernel<false, true><<<wgrid, kThreads, n4_smem_bytes<true>(), s>>>(a);
        } else {
            if (p.ids) gemm_nv4f_kernel<true, false><<<wgrid, kThreads, n4_smem_bytes<false>(), s>>>(a);
            else       gemm_nv4f_kernel<false, false><<<wgrid, kThreads, n4_smem_bytes<false>(), s>>>(a);
        }
    }
    else if (p.w_nvfp4) {
        if (p.w_mxfp4 || p.colmajor_w4 || p.swiglu || p.tail_idx < 0 || p.tail_idx > 2 || p.tail_off == 0) {
            basalt::log::error("basalt", "prefill mxfp8: NVFP4 weights take the plain product with a tail slot");
            std::exit(1);
        }
        const dim3 wgrid((unsigned) (p.blocks * a.row_tiles));
        if (p.ids) gemm_kernel<true, false, false, false, false, true><<<wgrid, kThreads, kSmemBytesNv4, s>>>(a);
        else       gemm_kernel<false, false, false, false, false, true><<<wgrid, kThreads, kSmemBytesNv4, s>>>(a);
    }
    else if (p.w_mxfp4) {
        if (p.swiglu) {
            basalt::log::error("basalt", "prefill mxfp8: MXFP4 weights take the plain product");
            std::exit(1);
        }
        // The column-major and sector layouts load weights 16 bytes at a time.
        if ((p.colmajor_w4 || p.down_sectors) &&
            (p.w_off % 16 != 0 || (!p.blobs && (p.stride % 16 != 0 || reinterpret_cast<uintptr_t>(p.base) % 16 != 0)))) {
            basalt::log::error("basalt", "prefill mxfp8: packed MXFP4 weights take 16-byte aligned matrices");
            std::exit(1);
        }
        const dim3 wgrid((unsigned) (p.blocks * a.row_tiles));
        if (p.down_sectors) {
            gemm_kernel<false, false, true, false, true><<<wgrid, kThreads, kSmemBytes4, s>>>(a);
        } else if (p.colmajor_w4) {
            if (p.ids) gemm_kernel<true, false, true, true><<<wgrid, kThreads, kSmemBytes4, s>>>(a);
            else       gemm_kernel<false, false, true, true><<<wgrid, kThreads, kSmemBytes4, s>>>(a);
        } else if (p.ids) {
            gemm_kernel<true, false, true><<<wgrid, kThreads, kSmemBytes4, s>>>(a);
        } else {
            gemm_kernel<false, false, true><<<wgrid, kThreads, kSmemBytes4, s>>>(a);
        }
    }
    else if (p.ids && p.swiglu)  gemm_kernel<true, true, false><<<grid, kThreads, kSmemBytes, s>>>(a);
    else if (!p.ids && p.swiglu) gemm_kernel<false, true, false><<<grid, kThreads, kSmemBytes, s>>>(a);
    else if (p.ids && !p.swiglu) gemm_kernel<true, false, false><<<grid, kThreads, kSmemBytes, s>>>(a);
    else                         gemm_kernel<false, false, false><<<grid, kThreads, kSmemBytes, s>>>(a);
    ck("run");
}

}  // namespace basalt::prefill::mxfp8
