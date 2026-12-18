// src/prefill/moe_mxfp8.cu - see include/basalt/prefill/moe_mxfp8.hpp.
#include "basalt/prefill/moe_mxfp8.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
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
// j + 16 its high nibble): a stage's 4 blocks a row land raw, then widen once to E4M3 codes (exact) in the MXFP8 row
// layout (4 scales, 128 codes) the fragments read.
constexpr int kB4Block = 17;
constexpr int kB4Row = 4 * kB4Block;                      // 68 B a row a stage
constexpr int kB4Stage = kBR * kB4Row;                    // 8704 B
constexpr int kSmemBytes4 = kNS * (kAStage + kB4Stage) + kBStage;   // 69632 B

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill mxfp8: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~(size_t) 15; }

__device__ __forceinline__ unsigned smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ int swa(int rr, int lb) { return rr * kBK + (lb ^ ((rr & 7) << 4)); }

template <int KS>
__device__ __forceinline__ void mma_mxfp8(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa,
                                          unsigned sfb) {
    constexpr unsigned short kBid = (unsigned short) KS;
    constexpr unsigned short kTid = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                   "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb), "h"(kBid), "h"(kTid));
}

// ---------------------------------------------------------------------------------------- planning & quantizer

__global__ void plan_blocks_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ blk_off) {
    __shared__ int32_t bs[1024];
    const int j = threadIdx.x;
    const int cnt = j < n ? bounds[j + 1] - bounds[j] : 0;
    bs[j] = (cnt + kBT - 1) / kBT;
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

// The UE8M0 scale byte of a 32-element block whose largest magnitude is `amax` (0 for an all-zero block) and the factor
// that brings its values into E4M3's range.
__device__ __forceinline__ void mx_block_scale(float amax, uint8_t& sb, float& inv) {
    sb = 0u;
    inv = 0.0f;
    if (amax > 0.0f) {
        const float ratio = amax * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(ratio);
        int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
        if (e < -127) e = -127;
        if (e > 127) e = 127;
        sb = (uint8_t) (e + 127);
        inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
    }
}

// The squared ReLU of a soft-capped value.
__device__ __forceinline__ float relu2_capped(float t, float cap) {
    const float c = fmaxf(cap * tanhf(t / cap), 0.0f);
    return c * c;
}

// One warp's 128 contiguous elements of row r (4 MXFP8 32-element blocks, 4 elements a lane) as E4M3 codes and UE8M0
// block scales: packed uint32_t (4x E4M3) stores and one coalesced uint32_t (4x UE8M0) scale store a warp.
__device__ __forceinline__ void store_mxfp8_4(float4 v, int64_t r, int64_t cols, int g, int lane, uint8_t* __restrict__ codes,
                                              uint8_t* __restrict__ scales) {
    const int col = (g << 7) + (lane << 2);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int m = 4; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));

    uint8_t sb;
    float inv;
    mx_block_scale(amax, sb, inv);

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

// The squared ReLU of a soft-capped input, each row quantized as quantize_mxfp8_kernel quantizes a row of FP32.
__global__ void relu2_mxfp8_kernel(const float* __restrict__ x, int64_t rows, int64_t cols, int64_t ld, float cap,
                                   uint8_t* __restrict__ codes, uint8_t* __restrict__ scales) {
    const int gpr = (int) (cols >> 7);
    const int64_t r = blockIdx.x;
    const int g = (int) blockIdx.y * (blockDim.x >> 5) + (int) (threadIdx.x >> 5);
    if (r >= rows || g >= gpr) return;
    const int lane = threadIdx.x & 31;
    const int col = (g << 7) + (lane << 2);
    const float4 v = *reinterpret_cast<const float4*>(x + r * ld + col);
    store_mxfp8_4(make_float4(relu2_capped(v.x, cap), relu2_capped(v.y, cap), relu2_capped(v.z, cap), relu2_capped(v.w, cap)), r,
                  cols, g, lane, codes, scales);
}

// ---------------------------------------------------------------------------------------- GEMM

// Four E2M1 codes (one a byte, low nibble) as four E4M3 codes: the same values.
__device__ __forceinline__ uint32_t e2m1_e4m3x4(uint32_t x) {
    const uint32_t m = x & 0x07070707u;
    const uint32_t sel = (m & 0x7u) | ((m >> 4) & 0x70u) | ((m >> 8) & 0x700u) | ((m >> 12) & 0x7000u);
    return __byte_perm(0x3C383000u, 0x4C484440u, sel) | ((x & 0x08080808u) << 4);
}

// A stage's raw MXFP4 rows widened into `out` in the MXFP8 staging layout (row r at r * kBRowStride: 4 scales, 128 codes).
__device__ __forceinline__ void widen_stage(const uint8_t* raw, uint8_t* out) {
    for (int i = threadIdx.x; i < kBR * 4; i += kThreads) {
        const int row = i >> 2, b = i & 3;
        const uint8_t* rp = raw + row * kB4Row + b * kB4Block;
        uint8_t* op = out + row * kBRowStride;
        op[b] = rp[0];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t q = (uint32_t) rp[1 + 4 * k] | (uint32_t) rp[2 + 4 * k] << 8 | (uint32_t) rp[3 + 4 * k] << 16 |
                               (uint32_t) rp[4 + 4 * k] << 24;
            *reinterpret_cast<uint32_t*>(op + 4 + b * 32 + 4 * k) = e2m1_e4m3x4(q & 0x0F0F0F0Fu);
            *reinterpret_cast<uint32_t*>(op + 4 + b * 32 + 16 + 4 * k) = e2m1_e4m3x4((q >> 4) & 0x0F0F0F0Fu);
        }
    }
}

struct GemmArgs {
    const uint8_t* base;
    const unsigned long long* blobs;
    size_t stride, w_off;
    const uint8_t* a_codes;
    const uint8_t* a_scales;
    const int32_t *bounds, *blk_off, *ids, *dst_ids;
    float* dst;
    uint16_t* dst_f16;
    int64_t ld_dst;
    int n, w_cols, half;
    float gate_softcap, up_softcap;
    bool gelu;
    uint8_t *q_codes, *q_scales;   // RQ: the squared ReLU of the soft-capped output as MXFP8 planes (rows of 2 * half values)
    float q_cap;
};

template <bool SWIGLU>
__device__ __forceinline__ int b_row(int rb, int sr, int half) {
    return SWIGLU ? (sr < 64 ? rb * 64 + sr : half + rb * 64 + (sr - 64)) : rb * kBR + sr;
}
template <bool SWIGLU>
__device__ __forceinline__ int b_tile_row(int warp_n, int r) {
    return SWIGLU ? (r < 2 ? warp_n * 16 + r * 8 : 64 + warp_n * 16 + (r - 2) * 8) : warp_n * 32 + r * 8;
}

template <bool GATHER, bool SWIGLU, bool W4>
__device__ __forceinline__ void load_stage(int stage, int kt, uint8_t* smem, const int32_t* tok_s, int ntiles,
                                           int brow0, int cnt, int first, const uint8_t* a_codes,
                                           const uint8_t* a_scales, int w_cols, const uint8_t* w_src,
                                           size_t row_bytes, int rb, int half) {
    uint8_t* as = smem + stage * kAStage;
    uint8_t* bs = smem + kNS * kAStage + stage * (W4 ? kB4Stage : kBStage);
    const int n_rows = ntiles * kTileTokens;
    for (int i = threadIdx.x; i < n_rows * 8; i += kThreads) {
        const int r = i >> 3, q = i & 7;
        const int src_row = GATHER ? tok_s[r] : (brow0 + (first + r < cnt ? r : 0));
        cp_async16(as + swa(r, q << 4), a_codes + (size_t) src_row * (size_t) w_cols + (size_t) kt * kBK + (q << 4));
    }
    if ((int) threadIdx.x < n_rows) {
        const int r = threadIdx.x;
        const int src_row = GATHER ? tok_s[r] : (brow0 + (first + r < cnt ? r : 0));
        cp_async4(as + kACodeBytes + r * 4, a_scales + (size_t) src_row * (size_t) (w_cols >> 5) + (size_t) kt * 4);
    }
    if constexpr (W4) {
        for (int i = threadIdx.x; i < kBR * (kB4Row / 4); i += kThreads) {
            const int row = i / (kB4Row / 4), w = i - row * (kB4Row / 4);
            cp_async4(bs + row * kB4Row + 4 * w,
                      w_src + (size_t) b_row<SWIGLU>(rb, row, half) * row_bytes + (size_t) kt * kB4Row + 4 * w);
        }
    } else {
        for (int i = threadIdx.x; i < kBR * 9; i += kThreads) {
            const int row = i / 9, part = i - row * 9;
            const uint8_t* src = w_src + (size_t) b_row<SWIGLU>(rb, row, half) * row_bytes + (size_t) kt * kBlockBytes;
            const uint8_t* src_al = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(src) & ~(uintptr_t) 15);
            cp_async16(bs + row * kBRowStride + part * 16, src_al + part * 16);
        }
    }
}

template <bool GATHER, bool SWIGLU, bool W4, bool RQ = false>
__global__ __launch_bounds__(kThreads, 1) void gemm_kernel(const GemmArgs a) {
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[kBT];

    const int y = blockIdx.y;
    if (y >= a.blk_off[a.n]) return;
    int lo = 0, hi = a.n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (a.blk_off[mid] <= y) lo = mid; else hi = mid;
    }
    const int j = lo;
    const int tp = y - a.blk_off[lo];
    const int rb = blockIdx.x;
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * kBT;
    if (first >= cnt) return;
    const int ntiles = min(kBlockTiles, (cnt - first + kTileTokens - 1) / kTileTokens);
    const int nkt = a.w_cols / kBK;
    const size_t row_bytes = (size_t) nkt * (W4 ? kB4Row : kBlockBytes);
    const uint8_t* w_src = (a.blobs ? (const uint8_t*) a.blobs[j] : a.base + (size_t) j * a.stride) + a.w_off;
    const int brow0 = a.bounds[j] + first;

    if constexpr (GATHER) {
        if ((int) threadIdx.x < ntiles * kTileTokens)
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

    unsigned b_base_mod16[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int sr = b_tile_row<SWIGLU>(warp_n, r) + group;
        const uint8_t* base_row = w_src + (size_t) b_row<SWIGLU>(rb, sr, a.half) * row_bytes;
        b_base_mod16[r] = W4 ? 0u : (unsigned) (reinterpret_cast<uintptr_t>(base_row) & 15u);
    }

    float acc[4][4][4] = {};

    if (0 < nkt)
        load_stage<GATHER, SWIGLU, W4>(0, 0, smem, tok_s, ntiles, brow0, cnt, first, a.a_codes, a.a_scales, a.w_cols,
                                   w_src, row_bytes, rb, a.half);
    cp_commit();

    for (int kt = 0; kt < nkt; ++kt) {
        if (kt + 1 < nkt)
            load_stage<GATHER, SWIGLU, W4>((kt + 1) & 1, kt + 1, smem, tok_s, ntiles, brow0, cnt, first, a.a_codes,
                                       a.a_scales, a.w_cols, w_src, row_bytes, rb, a.half);
        cp_commit();
        cp_wait<1>();
        __syncthreads();
        if constexpr (W4) {
            widen_stage(smem + kNS * kAStage + (kt & 1) * kB4Stage, smem + kNS * (kAStage + kB4Stage));
            __syncthreads();
        }

        if (live) {
            const int st = kt & 1;
            const uint8_t* as = smem + st * kAStage;
            const uint8_t* bs = W4 ? smem + kNS * (kAStage + kB4Stage) : smem + kNS * kAStage + st * kBStage;
            const uint32_t* asc = reinterpret_cast<const uint32_t*>(as + kACodeBytes);

            unsigned sfa[4];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) sfa[mt] = asc[warp_m * 64 + mt * 16 + sfa_row];

            unsigned sfb[4];
            const uint8_t* bp[4];
            const unsigned kt_pad = W4 ? 0u : (unsigned) (kt * kBlockBytes);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int sr = b_tile_row<SWIGLU>(warp_n, r) + group;
                const int pad = (int) ((b_base_mod16[r] + kt_pad) & 15u);
                const uint8_t* p = bs + sr * kBRowStride + pad;
                bp[r] = p + 4;
                unsigned v = *reinterpret_cast<const uint32_t*>(p);
                sfb[r] = v & ~__vcmpeq4(v, 0xffffffffu);
            }

            auto step = [&]<int KS>() {
                unsigned af[4][4];
#pragma unroll
                for (int mt = 0; mt < 4; ++mt)
                    ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                          smem_addr(as + swa(warp_m * 64 + mt * 16 + a_row, KS * 32 + a_col)));
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint8_t* q = bp[r] + KS * 32;
                    const unsigned b0 = *reinterpret_cast<const uint32_t*>(q + 4 * tig);
                    const unsigned b1 = *reinterpret_cast<const uint32_t*>(q + 16 + 4 * tig);
#pragma unroll
                    for (int mt = 0; mt < 4; ++mt) mma_mxfp8<KS>(acc[mt][r], af[mt], b0, b1, sfa[mt], sfb[r]);
                }
            };
            step.template operator()<0>();
            step.template operator()<1>();
            step.template operator()<2>();
            step.template operator()<3>();
        }
        __syncthreads();
    }
    cp_wait<0>();

    if (!live) return;

    const int base_m = warp_m * 64 + group;
    if constexpr (SWIGLU) {
        const bool scg = a.gate_softcap > 0.0f, scu = a.up_softcap > 0.0f;
        const float cg = a.gate_softcap, cu = a.up_softcap;
        const float inv_cg = scg ? 1.0f / cg : 0.0f, inv_cu = scu ? 1.0f / cu : 0.0f;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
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
    } else if constexpr (RQ) {
        // relu2_mxfp8_kernel's arithmetic on the accumulators: a warp's 32 columns of a row are one MX block (4 lanes x 4 x 2),
        // so its amax is the lane's 8 values and two quad shuffles; the shuffles are taken by every lane, the stores by those of rows
        // the expert has.
        const float cap = a.q_cap;
        const int64_t cols = (int64_t) a.half * 2;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                float v[4][2];
                float amax = 0.0f;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    v[r][0] = relu2_capped(acc[mt][r][2 * h], cap);
                    v[r][1] = relu2_capped(acc[mt][r][2 * h + 1], cap);
                    amax = fmaxf(amax, fmaxf(fabsf(v[r][0]), fabsf(v[r][1])));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                uint8_t sb;
                float inv;
                mx_block_scale(amax, sb, inv);
                if (first + lr >= cnt) continue;
                const int64_t out_row = (int64_t) (brow0 + lr);
                uint8_t* crow = a.q_codes + out_row * cols + rb * kBR + warp_n * 32 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    *reinterpret_cast<uint16_t*>(crow + r * 8) =
                        (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v[r][0] * inv, v[r][1] * inv), __NV_SATFINITE, __NV_E4M3);
                if (tig == 0) a.q_scales[out_row * (cols >> 5) + rb * 4 + warp_n] = sb;
            }
        }
    } else {
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int col = rb * kBR + warp_n * 32 + r * 8 + 2 * tig;
                    const float v0 = acc[mt][r][2 * h], v1 = acc[mt][r][2 * h + 1];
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

void plan_blocks(const int32_t* bounds, int n, int32_t* blk_off, void* stream) {
    if (n <= 0 || n > 1024) {
        basalt::log::error("basalt", "prefill mxfp8: plan_blocks n=%d", n);
        std::exit(1);
    }
    int p2 = 1;
    while (p2 < n) p2 <<= 1;
    plan_blocks_kernel<<<1, p2, 0, (cudaStream_t) stream>>>(bounds, n, blk_off);
    ck("plan_blocks");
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

void relu2_quantize(const float* x, int64_t rows, int64_t cols, int64_t ld, float cap, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: relu2_quantize cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    relu2_mxfp8_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(x, rows, cols, ld, cap, codes,
                                                                    codes + scale_off(rows, cols));
    ck("relu2_quantize");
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
            cudaFuncSetAttribute(gemm_kernel<true, false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes4) !=
                cudaSuccess) {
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
    a.a_scales = a.a_codes + scale_off(p.act_rows, p.w_cols);
    a.bounds = p.bounds;
    a.blk_off = p.blk_off;
    a.ids = p.ids;
    a.dst_ids = p.dst_ids;
    a.dst = p.dst;
    a.dst_f16 = p.dst_f16;
    a.ld_dst = p.ld_dst;
    a.n = p.n;
    a.w_cols = (int) p.w_cols;
    a.half = (int) (p.w_rows / 2);
    a.gate_softcap = p.gate_softcap;
    a.up_softcap = p.up_softcap;
    a.gelu = p.gelu;
    const dim3 grid((unsigned) (p.w_rows / kBR), (unsigned) p.blocks);
    cudaStream_t s = (cudaStream_t) stream;
    if (p.w_mxfp4) {
        if (p.swiglu) {
            basalt::log::error("basalt", "prefill mxfp8: MXFP4 weights take the plain product");
            std::exit(1);
        }
        if (p.q_act) {
            if (!p.ids) {
                basalt::log::error("basalt", "prefill mxfp8: the squared ReLU output takes the gathered product");
                std::exit(1);
            }
            auto* qc = static_cast<uint8_t*>(p.q_act);
            a.q_codes = qc;
            a.q_scales = qc + scale_off(p.q_rows, p.w_rows);
            a.q_cap = p.q_cap;
            gemm_kernel<true, false, true, true><<<grid, kThreads, kSmemBytes4, s>>>(a);
        } else if (p.ids) gemm_kernel<true, false, true><<<grid, kThreads, kSmemBytes4, s>>>(a);
        else       gemm_kernel<false, false, true><<<grid, kThreads, kSmemBytes4, s>>>(a);
    }
    else if (p.ids && p.swiglu)  gemm_kernel<true, true, false><<<grid, kThreads, kSmemBytes, s>>>(a);
    else if (!p.ids && p.swiglu) gemm_kernel<false, true, false><<<grid, kThreads, kSmemBytes, s>>>(a);
    else if (p.ids && !p.swiglu) gemm_kernel<true, false, false><<<grid, kThreads, kSmemBytes, s>>>(a);
    else                         gemm_kernel<false, false, false><<<grid, kThreads, kSmemBytes, s>>>(a);
    ck("run");
}

}  // namespace basalt::prefill::mxfp8
