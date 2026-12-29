// src/kernels/cuda/stq_prompt_mxfp8.cu - MXFP8 (kind::mxf8f6f4.m16n8k32) prompt path for the dense STQ-Trellis
// (PAIR1) projections:
//   - PAIR1 -> MXFP8 (E4M3 + UE8M0 per 32 K) strip dequantization into existing aliased prompt scratch (0 B extra VRAM)
//   - Row-invariant MXFP8 tensor-core GEMM (FP32 accum)
//     with fused output Hadamard-128 * svh epilogue reusing dead K-loop SMEM (zero extra global round-trip)
//   - Fused FP32 RMS norm + gate/up input Hadamard-128 + MXFP8 quantization (zero [M][E] normed FP32 write/read)
//   - SwiGLU + fused down input Hadamard-128 + MXFP8 quantization
#include "stq_dense_internal.cuh"
#include "stq_prompt_internal.cuh"

#include "basalt/kernels/pdl.hpp"
#include "basalt/throw.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <utility>
#include <vector>

namespace basalt::kernels::stq_detail {
namespace {

namespace bk = basalt::kernels;

constexpr int kMxBK = 128;
constexpr int kMxThreads = 256;

void check_cuda_mx(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("%s: %s", what, cudaGetErrorString(e));
}

__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }

__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void cp_async_ca_4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_u32(dst)), "l"(src));
}

__device__ __forceinline__ int sw128(int row, int byte) { return row * kMxBK + (byte ^ ((row & 7) << 4)); }

template<int ScaleByteA, int ScaleByteB = ScaleByteA>
__device__ __forceinline__ void mma_mxfp8(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa,
                                          unsigned sfb) {
    constexpr unsigned short kAid = (unsigned short) ScaleByteA, kBid = (unsigned short) ScaleByteB;
    constexpr unsigned short kTid = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                   "r"(sfa), "h"(kAid), "h"(kTid), "r"(sfb), "h"(kBid), "h"(kTid));
}

__device__ __forceinline__ void ue8m0_from_amax(float amax, uint8_t& sb, float& inv) {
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

enum class CodeOrder { Input, Fragment };

__device__ __forceinline__ int code_pos(CodeOrder order, int i) {
    return order == CodeOrder::Fragment ? frag_pos(i) : i;
}

// Quantizes 128 contiguous floats held by a 128-thread group (4 warps = 4 MXFP8 32-element blocks) into coalesced
// E4M3 codes (32 x uint32_t stores) and 4 UE8M0 scales (1 x uint32_t store). `sbuf` holds 128 bytes + 4 bytes/group.
__device__ __forceinline__ void quant128_mxfp8(float v, uint8_t* sbuf, uint8_t* codes, uint8_t* scales,
                                               size_t row, int K, int blk, int i128, int all_rows, CodeOrder order) {
    const int w = i128 >> 5, lane = i128 & 31;
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    uint8_t sb;
    float inv;
    ue8m0_from_amax(amax, sb, inv);
    const uint8_t code = (uint8_t) __nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3);
    sbuf[code_pos(order, i128)] = code;
    if (lane == 0) sbuf[128 + w] = sb;
    __syncthreads();
    if (i128 < 32) {
        reinterpret_cast<uint32_t*>(codes + row * (size_t) K + (size_t) blk * kHad)[i128] =
            reinterpret_cast<const uint32_t*>(sbuf)[i128];
    }
    if (i128 == 0) {
        reinterpret_cast<uint32_t*>(scales)[(size_t) blk * (size_t) all_rows + row] =
            *reinterpret_cast<const uint32_t*>(sbuf + 128);
    }
    __syncthreads();
}

constexpr float kFwht128Scale = 0.08838834764831845f;

__device__ __forceinline__ float fwht32_in_warp(float v, int i) {
#pragma unroll
    for (int len = 1; len < 32; len <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, v, len);
        v = (i & len) ? o - v : v + o;
    }
    return v;
}

template<int N>
__device__ __forceinline__ void fwht128_across_warps(float (&v)[N], float* sm, int i) {
#pragma unroll
    for (int len = 32; len < kHad; len <<= 1) {
#pragma unroll
        for (int j = 0; j < N; ++j) sm[j * kHad + i] = v[j];
        __syncthreads();
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const float o = sm[j * kHad + (i ^ len)];
            v[j] = (i & len) ? o - v[j] : v[j] + o;
        }
        __syncthreads();
    }
}

// ---- Stage 1a: input Hadamard-128 + MXFP8 quantize (single matrix or dual gate+up) -----------------------------------

__global__ void __launch_bounds__(kHad) stq_prompt_mxfp8_in_kernel(const void* x, bool x_bf16, const uint16_t* suh0,
                                                                   const uint16_t* suh1, uint8_t* codes,
                                                                   uint8_t* scales, int K, int M, int n_mat,
                                                                   CodeOrder order) {
    __shared__ float sm[kHad];
    alignas(16) __shared__ uint8_t sbuf[132];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int nb = K / kHad;
    const int m = (int) blockIdx.x / nb, b = (int) blockIdx.x % nb;
    const int t = (int) blockIdx.y, i128 = (int) threadIdx.x;
    const int i = b * kHad + i128;
    const uint16_t* suh = m == 0 ? suh0 : suh1;
    const float xv = load_act(x, x_bf16, (size_t) t * (size_t) K + (size_t) i);
    const float sv = __half2float(__ushort_as_half(suh[i]));
    const float v = fwht128(xv * sv, sm, i128);
    quant128_mxfp8(v, sbuf, codes, scales, (size_t) m * (size_t) M + (size_t) t, K, b, i128, n_mat * M, order);
}

// ---- Stage 1b (Stage-3 fusion): FP32 RMS norm + gate/up Hadamard-128 + MXFP8 quantize in ONE pass --------------------
// 1024 threads/token = 8 groups of 128 threads; each group owns whole 128-element Hadamard blocks so zero [M][E]
// normed FP32 buffer is ever written or read back.

constexpr int kNormMxThreads = 1024;
constexpr int kNormMxHeld = 8;

__global__ void __launch_bounds__(kNormMxThreads) stq_prompt_norm_mxfp8_in_kernel(
    const float* x, const float* norm_w, float eps, const uint16_t* suh0, const uint16_t* suh1,
    uint8_t* codes, uint8_t* scales, int K, int M, CodeOrder order) {
    __shared__ float part[kNormMxThreads / 32];
    __shared__ float inv_s;
    __shared__ float sm[8][kHad];
    alignas(16) __shared__ uint8_t sbuf[8][136];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int grp = tid >> 7, i128 = tid & 127;
    const int nb = K / kHad;
    const int n_iter = (nb + 7) >> 3;
    const float* xr = x + (size_t) t * (size_t) K;

    float xv[kNormMxHeld];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < kNormMxHeld; ++j) {
        const int blk = j * 8 + grp;
        if (blk < nb) {
            const float v = xr[(size_t) blk * kHad + (size_t) i128];
            xv[j] = v;
            ss += v * v;
        } else {
            xv[j] = 0.0f;
        }
    }
    float wsum = ss;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) wsum += __shfl_xor_sync(0xffffffffu, wsum, o);
    if ((tid & 31) == 0) part[tid >> 5] = wsum;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < kNormMxThreads / 32; ++i) s += part[i];
        inv_s = 1.0f / sqrtf(s / (float) K + eps);
    }
    __syncthreads();
    const float inv_rms = inv_s;

    const int n_mat = suh1 ? 2 : 1;
    for (int j = 0; j < n_iter; ++j) {
        const int blk = j * 8 + grp;
        const bool live = blk < nb;
        const int idx = live ? (blk * kHad + i128) : 0;
        const float xn = live ? (xv[j] * inv_rms * norm_w[idx]) : 0.0f;
        for (int m = 0; m < n_mat; ++m) {
            const uint16_t* suh = m == 0 ? suh0 : suh1;
            const float sv = live ? __half2float(__ushort_as_half(suh[idx])) : 0.0f;
            const float vh = fwht128(xn * sv, sm[grp], i128);
            const int w = i128 >> 5, lane = i128 & 31;
            float amax = fabsf(vh);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            uint8_t sb;
            float inv;
            ue8m0_from_amax(amax, sb, inv);
            sbuf[grp][code_pos(order, i128)] = (uint8_t) __nv_cvt_float_to_fp8(vh * inv, __NV_SATFINITE, __NV_E4M3);
            if (lane == 0) sbuf[grp][128 + w] = sb;
            __syncthreads();
            if (live) {
                const size_t row = (size_t) m * (size_t) M + (size_t) t;
                if (i128 < 32) {
                    reinterpret_cast<uint32_t*>(codes + row * (size_t) K + (size_t) blk * kHad)[i128] =
                        reinterpret_cast<const uint32_t*>(sbuf[grp])[i128];
                }
                if (i128 == 0) {
                    reinterpret_cast<uint32_t*>(scales)[(size_t) blk * (size_t) (n_mat * M) + row] =
                        *reinterpret_cast<const uint32_t*>(sbuf[grp] + 128);
                }
            }
            __syncthreads();
        }
    }
}

// ---- Stage 1a (multi-slot): input Hadamard-128 + MXFP8 quantize for n_slots up to 4, reading x once per row block ---
// One block per token row (1024 threads = 8 groups of 128); each group owns whole 128-element Hadamard blocks, loads
// the block's x once and loops the slots (attn_qgkv's four parts each carry their own suh), so the four activation
// slots cost one read of x and one kernel launch instead of n_slots. Outputs are the same codes and scales as
// stq_prompt_mxfp8_in_kernel: codes row m*M + t, scales word blk*(n_slots*M) + row.

__global__ void __launch_bounds__(kNormMxThreads) stq_prompt_mxfp8_in_multi_kernel(
    const void* x, bool x_bf16, const uint16_t* suh0, const uint16_t* suh1, const uint16_t* suh2,
    const uint16_t* suh3, int n_slots, uint8_t* codes, uint8_t* scales, int K, int M) {
    __shared__ float sm[8][kHad];
    alignas(16) __shared__ uint8_t sbuf[8][136];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int grp = tid >> 7, i128 = tid & 127;
    const int nb = K / kHad;
    const int n_iter = (nb + 7) >> 3;
    const uint16_t* sa[4] = {suh0, suh1, suh2, suh3};
    const size_t all_rows = (size_t) n_slots * (size_t) M;
    for (int j = 0; j < n_iter; ++j) {
        const int blk = j * 8 + grp;
        const bool live = blk < nb;
        const int idx = live ? (blk * kHad + i128) : 0;
        const float xv = live ? load_act(x, x_bf16, (size_t) t * (size_t) K + (size_t) idx) : 0.0f;
        for (int m = 0; m < n_slots; ++m) {
            const float sv = live ? __half2float(__ushort_as_half(sa[m][idx])) : 0.0f;
            const float vh = fwht128(xv * sv, sm[grp], i128);
            const int w = i128 >> 5, lane = i128 & 31;
            float amax = fabsf(vh);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            uint8_t sb;
            float inv;
            ue8m0_from_amax(amax, sb, inv);
            sbuf[grp][i128] = (uint8_t) __nv_cvt_float_to_fp8(vh * inv, __NV_SATFINITE, __NV_E4M3);
            if (lane == 0) sbuf[grp][128 + w] = sb;
            __syncthreads();
            if (live) {
                const size_t row = (size_t) m * (size_t) M + (size_t) t;
                if (i128 < 32) {
                    reinterpret_cast<uint32_t*>(codes + row * (size_t) K + (size_t) blk * kHad)[i128] =
                        reinterpret_cast<const uint32_t*>(sbuf[grp])[i128];
                }
                if (i128 == 0) {
                    reinterpret_cast<uint32_t*>(scales)[(size_t) blk * all_rows + row] =
                        *reinterpret_cast<const uint32_t*>(sbuf[grp] + 128);
                }
            }
            __syncthreads();
        }
    }
}

// ---- Stage 2a: PAIR1 / dense EXL3 mul1 -> MXFP8 (E4M3 + UE8M0) strip dequantization --------------------------------

struct DequantArgs {
    const uint32_t* w0;
    const uint32_t* w1;
    uint8_t* w_codes;
    uint8_t* w_scales;
    int K, row0, strip_rows, n, n_mat;
    uint32_t mult, mask0, mask1;
    // Each matrix's codeword mask (0xFFFF for W16, 0x3FFFF for W18): a dual's two matrices may differ in window.
    uint32_t cw_mask, cw_mask1;
    int dst_m_off;   // first strip matrix of this launch (0; 1 for the up matrix of a mixed-rate dual)
    int dst_n_mat;   // matrices sharing the strip's rows and scale planes (a.n_mat; 2 for a mixed-rate dual)
    int cb;          // 0: PAIR1; 1: EXL3 mul1 (n is then rate_words = 8 k2)
};

template<int N>
struct StaticDqPolicy {
    using LW = StaticPairWin<N>;
    static __device__ __forceinline__ LW make(int lane, int) { return LW(lane); }
    static __device__ __forceinline__ int rate_n(const DequantArgs&) { return N; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PairParams& pp,
                                                uint32_t (&af)[4]) {
        lw.frag(w, pp.cw_mask, af);
    }
};

template<int KIND>
struct DynDqPolicy {
    using LW = DynPairWin<KIND>;
    static __device__ __forceinline__ LW make(int lane, int n) { return LW(lane, n); }
    static __device__ __forceinline__ int rate_n(const DequantArgs& a) { return a.n; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PairParams& pp,
                                                uint32_t (&af)[4]) {
        lw.frag(w, pp.mult, pp.mask0, pp.mask1, pp.cw_mask, af);
    }
};

// Dense EXL3 mul1 codebook policy (KIND 1/2/3 by k2 = a.n / 8), no PAIR1 params.
template<int KIND>
struct Mul1DqPolicy {
    using LW = Mul1Win<KIND>;
    static __device__ __forceinline__ LW make(int lane, int n) { return LW(lane, n / 8); }
    static __device__ __forceinline__ int rate_n(const DequantArgs& a) { return a.n; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PairParams&,
                                                uint32_t (&af)[4]) {
        mul1_frag<KIND>(lw, w, lw.k2, af);
    }
};

__device__ __forceinline__ void pack_row_mxfp8(uint32_t h0, uint32_t h1, uint32_t h2, uint32_t h3,
                                               uint8_t* dst32, uint8_t& sb_out, int tig) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
    float amax = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                       fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    uint8_t sb;
    float inv;
    ue8m0_from_amax(amax, sb, inv);
    *reinterpret_cast<uint16_t*>(dst32 + 2 * tig) =
        (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv, f0.y * inv), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<uint16_t*>(dst32 + 8 + 2 * tig) =
        (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv, f1.y * inv), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<uint16_t*>(dst32 + 16 + 2 * tig) =
        (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv, f2.y * inv), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<uint16_t*>(dst32 + 24 + 2 * tig) =
        (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv, f3.y * inv), __NV_SATFINITE, __NV_E4M3);
    if (tig == 0) sb_out = sb;
}

template<class Policy>
__global__ void __launch_bounds__(128) stq_dequant_pair1_mxfp8_kernel(DequantArgs a) {
    alignas(16) __shared__ uint8_t smem_w[4][16][32];   // 2 KiB
    alignas(4) __shared__ uint8_t smem_s[32][4];        // 128 B
    // Wait for any prior strip's GEMM to finish reading w_pool before overwriting w_codes/w_scales.
    bk::pdl_wait();
    using LW = typename Policy::LW;
    const int n = Policy::rate_n(a);
    const int W = n >> 1;
    const int tx = (int) threadIdx.x, warp = tx >> 5, lane = tx & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const LW lw = Policy::make(lane, n);

    const int pb_strip = a.strip_rows / 32;
    const int m = (int) blockIdx.x / pb_strip;
    const PairParams pp{a.mult, a.mask0, a.mask1, (m == 0) ? a.cw_mask : a.cw_mask1};
    const int pb_local = (int) blockIdx.x % pb_strip;
    const int pb_global = (a.row0 >> 5) + pb_local;
    const int dst_m = a.dst_m_off + m;
    const int kt_n = a.K / 16;
    const int bk = 4 * (int) blockIdx.y + warp;
    const uint32_t* base = (m == 0 ? a.w0 : a.w1) + (size_t) pb_global * (size_t) kt_n * (size_t) n;
    const uint32_t* t0_base = base + (size_t) (2 * bk) * (size_t) n;
    const uint32_t* t1_base = base + (size_t) (2 * bk + 1) * (size_t) n;

    for (int bd = 0; bd < 2; ++bd) {
        const uint32_t* p0 = t0_base + bd * W;
        const uint32_t* p1 = t1_base + bd * W;
        uint32_t w0[LW::NW], af0[4], af1[4];
        lw.load_ldg(p0, w0);
        Policy::frag(lw, w0, pp, af0);
        lw.load_ldg(p1, w0);
        Policy::frag(lw, w0, pp, af1);

        pack_row_mxfp8(af0[0], af0[2], af1[0], af1[2], smem_w[warp][gid], smem_s[bd * 16 + gid][warp], tig);
        pack_row_mxfp8(af0[1], af0[3], af1[1], af1[3], smem_w[warp][gid + 8], smem_s[bd * 16 + gid + 8][warp], tig);
        __syncwarp();
        const int rl = lane >> 1, half16 = lane & 1;
        const size_t dst_row = (size_t) dst_m * (size_t) a.strip_rows + (size_t) (32 * pb_local + 16 * bd + rl);
        *reinterpret_cast<uint4*>(a.w_codes + dst_row * (size_t) a.K + (size_t) bk * 32 + (size_t) half16 * 16) =
            *reinterpret_cast<const uint4*>(&smem_w[warp][rl][half16 * 16]);
        __syncwarp();
    }
    __syncthreads();
    if (tx < 32) {
        const size_t dst_row = (size_t) dst_m * (size_t) a.strip_rows + (size_t) (32 * pb_local + tx);
        reinterpret_cast<uint32_t*>(a.w_scales)[(size_t) blockIdx.y * (size_t) (a.dst_n_mat * a.strip_rows) + dst_row] =
            *reinterpret_cast<const uint32_t*>(smem_s[tx]);
    }
    bk::pdl_launch_dependents();
}

// ---- Stage 2b: Row-invariant MXFP8 (mxf8f6f4.m16n8k32) GEMM + fused output Hadamard-128 * svh epilogue ---------------

struct MxGemmArgs {
    const uint8_t* a_codes;
    const uint8_t* a_scales;
    const uint8_t* w_codes;
    const uint8_t* w_scales;
    const uint16_t* svh0;
    const uint16_t* svh1;
    float* out;
    int64_t ld_y;
    int K, M, row0, strip_rows, n_mat;
    int act_row0, act_rows;   // the first matrix's first activation row, the activation planes' rows
    int n_slots;              // activation slots: 1, or n_parts (4 for attn_qgkv)
    int part_end[4];
};

/// Activation slot of output row `row` (part index when n_slots > 1; matrix index m when n_slots == 1).
__device__ __forceinline__ int mx_slot_of(const MxGemmArgs& a, int row) {
    if (a.n_slots <= 1) return 0;
    for (int i = 0; i < a.n_slots; ++i)
        if (a.part_end[i] > row) return i;
    return a.n_slots - 1;
}
#include "stq_prompt_mxfp8_tma.cuh"
#include "stq_prompt_mxfp8_packed.cuh"

// ---- Host helpers: dynamic SMEM setup, pool carving, and launchers ---------------------------------------------------

std::atomic<uint64_t> g_mxfp8_smem_mask{0};

void ensure_mxfp8_smem() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    if (dev >= 0 && dev < 64 && (g_mxfp8_smem_mask.load(std::memory_order_acquire) & (1ULL << dev))) return;
    const cudaError_t tma = cudaFuncSetAttribute(stq_mxfp8_tma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kTmSmem);
    if (tma != cudaSuccess) basalt::throw_runtime("stq_mxfp8 tma smem attr: %s", cudaGetErrorString(tma));
    for_each_packed_schedule([&]<int TokenTiles>() {
        const cudaError_t packed =
            cudaFuncSetAttribute(stq_mxfp8_packed_kernel<TokenTiles>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 PackedSchedule<TokenTiles>::kSharedBytes);
        if (packed != cudaSuccess) basalt::throw_runtime("stq_mxfp8 packed smem attr: %s", cudaGetErrorString(packed));
    });
    if (dev >= 0 && dev < 64) g_mxfp8_smem_mask.fetch_or(1ULL << dev, std::memory_order_release);
}

size_t align256(size_t n) { return (n + 255u) & ~(size_t) 255u; }

// A weight-strip dequantizer runs on a side stream of its own, so the next strip's PAIR1 -> MXFP8 unpack
// overlaps this strip's MXFP8 GEMM.  One pipe is cached per (device, caller stream); a captured caller stream falls
// back to the serial path, which needs no side stream.
struct DqPipe {
    cudaStream_t side = nullptr;
    cudaEvent_t begin = nullptr;
    cudaEvent_t ready[2] = {nullptr, nullptr};
    cudaEvent_t free[2] = {nullptr, nullptr};
};

bool dq_pipe(cudaStream_t caller, DqPipe& out) {
    if (caller == nullptr) return false;
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(caller, &capture) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (capture != cudaStreamCaptureStatusNone) return false;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    struct Slot {
        int device;
        cudaStream_t caller;
        DqPipe pipe;
    };
    static std::mutex mu;
    static std::vector<Slot> slots;
    std::lock_guard<std::mutex> lock(mu);
    for (const Slot& s : slots)
        if (s.device == device && s.caller == caller) {
            out = s.pipe;
            return true;
        }
    DqPipe p{};
    bool ok = cudaStreamCreateWithFlags(&p.side, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreateWithFlags(&p.begin, cudaEventDisableTiming) == cudaSuccess;
    for (int i = 0; ok && i < 2; ++i)
        ok = cudaEventCreateWithFlags(&p.ready[i], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&p.free[i], cudaEventDisableTiming) == cudaSuccess;
    if (!ok) {
        if (p.side) cudaStreamDestroy(p.side);
        if (p.begin) cudaEventDestroy(p.begin);
        for (int i = 0; i < 2; ++i) {
            if (p.ready[i]) cudaEventDestroy(p.ready[i]);
            if (p.free[i]) cudaEventDestroy(p.free[i]);
        }
        (void) cudaGetLastError();
        return false;
    }
    slots.push_back({device, caller, p});
    out = p;
    return true;
}

void check_dq(cudaError_t e, const char* what) {
    if (e != cudaSuccess) basalt::throw_runtime("%s: %s", what, cudaGetErrorString(e));
}

// Dequantizes matrix m0 (and m1 when the rates match into one dual launch) into strip rows [dst_m_off, ...):
// dst_n_mat matrices share the strip's rows and scale planes, so an untied mixed-rate pair dequantizes each
// matrix into its own half of one n_mat = 2 strip and feeds a single fused GEMM.
void launch_dequant(const StqDenseMat& m0, const StqDenseMat* m1, uint8_t* w_codes, uint8_t* w_scales,
                    int row0, int strip_rows, int dst_m_off, int dst_n_mat, cudaStream_t st) {
    if (m1 && (m0.k2 != m1->k2 || ((m0.k2 == 0) != (m1->k2 == 0))))
        basalt::throw_invalid("stq_dequant: dual matrices differ in codebook or k2");
    DequantArgs a{};
    a.w0 = reinterpret_cast<const uint32_t*>(m0.trellis);
    a.w1 = m1 ? reinterpret_cast<const uint32_t*>(m1->trellis) : nullptr;
    a.w_codes = w_codes;
    a.w_scales = w_scales;
    a.K = (int) m0.K;
    a.row0 = row0;
    a.strip_rows = strip_rows;
    a.cb = m0.k2 ? 1 : 0;
    a.n = m0.rate_words();
    a.n_mat = m1 ? 2 : 1;
    if (a.cb == 0) {
        const PairRow pr = pair_row(m0.rate_n);
        a.mult = pr.mult;
        a.mask0 = pr.mask0;
        a.mask1 = pair_mask1_rot3(pr);
    }
    a.cw_mask = pair_cw_mask(m0.window);
    a.cw_mask1 = pair_cw_mask(m1 ? m1->window : m0.window);
    a.dst_m_off = dst_m_off;
    a.dst_n_mat = dst_n_mat;
    const dim3 grd((unsigned) (a.n_mat * (strip_rows / 32)), (unsigned) (a.K / kHad));
    const dim3 blk(128);
    if (a.cb) {
        switch (mul1_kind(a.n / 8)) {   // a.n is rate_words = 8 k2; mul1_kind takes k2
            case 1: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<Mul1DqPolicy<1>>, grd, blk, 0, st, a); break;
            case 2: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<Mul1DqPolicy<2>>, grd, blk, 0, st, a); break;
            default: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<Mul1DqPolicy<3>>, grd, blk, 0, st, a); break;
        }
        check_cuda_mx("stq_dequant_pair1_mxfp8");
        return;
    }
    switch (a.n) {
        case 24: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<24>>, grd, blk, 0, st, a); break;
        case 26: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<26>>, grd, blk, 0, st, a); break;
        case 28: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<28>>, grd, blk, 0, st, a); break;
        case 30: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<30>>, grd, blk, 0, st, a); break;
        case 32: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<32>>, grd, blk, 0, st, a); break;
        case 34: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<34>>, grd, blk, 0, st, a); break;
        case 36: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<36>>, grd, blk, 0, st, a); break;
        case 38: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<38>>, grd, blk, 0, st, a); break;
        case 40: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<40>>, grd, blk, 0, st, a); break;
        case 42: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<42>>, grd, blk, 0, st, a); break;
        case 44: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<44>>, grd, blk, 0, st, a); break;
        case 46: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<46>>, grd, blk, 0, st, a); break;
        case 48: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<48>>, grd, blk, 0, st, a); break;
        case 50: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<50>>, grd, blk, 0, st, a); break;
        case 52: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<52>>, grd, blk, 0, st, a); break;
        case 54: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<54>>, grd, blk, 0, st, a); break;
        case 56: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<56>>, grd, blk, 0, st, a); break;
        case 58: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<58>>, grd, blk, 0, st, a); break;
        case 60: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<60>>, grd, blk, 0, st, a); break;
        case 62: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<62>>, grd, blk, 0, st, a); break;
        case 64: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<64>>, grd, blk, 0, st, a); break;
        default:
            if (a.n <= 42) bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<DynDqPolicy<1>>, grd, blk, 0, st, a);
            else bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<DynDqPolicy<2>>, grd, blk, 0, st, a);
            break;
    }
    check_cuda_mx("stq_dequant_pair1_mxfp8");
}

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
// A row-major [rows][K] code matrix as a 128-byte-swizzled map with boxes of 128 bytes x box_rows.
void code_map(TmaDesc* out, const uint8_t* base, int64_t rows, int64_t K, int box_rows) {
    static const EncodeFn encode = [] {
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess)
            fp = nullptr;
        return reinterpret_cast<EncodeFn>(fp);
    }();
    CUtensorMap map{};
    const cuuint64_t dim[2] = {(cuuint64_t) K, (cuuint64_t) rows}, stride[1] = {(cuuint64_t) K};
    const cuuint32_t box[2] = {(cuuint32_t) kTmBK, (cuuint32_t) box_rows}, es[2] = {1, 1};
    if (!encode || encode(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<uint8_t*>(base), dim, stride, box, es,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        basalt::throw_runtime("stq_mxfp8: cannot encode a tensor map");
    std::memcpy(out, &map, sizeof map);
}

void launch_mx_gemm(const uint8_t* a_codes, const uint8_t* a_scales, const uint8_t* w_codes, const uint8_t* w_scales,
                    const uint16_t* svh0, const uint16_t* svh1, float* out, int64_t ld_y,
                    int K, int M, int row0, int strip_rows, int n_mat, int act_row0, int act_rows,
                    const StqDenseMat& m0, cudaStream_t st) {
    ensure_mxfp8_smem();
    TmaGemmArgs t{};
    code_map(&t.act, a_codes, act_rows, K, kTmBT);
    code_map(&t.wgt, w_codes, (int64_t) n_mat * strip_rows, K, kTmBR);
    t.g = {a_codes, a_scales, w_codes, w_scales, svh0, svh1, out, ld_y, K, M, row0, strip_rows, n_mat, act_row0, act_rows};
    t.g.n_slots = n_mat > 1 ? 1 : (m0.n_parts > 1 ? m0.n_parts : 1);
    for (int i = 0; i < 4; ++i) t.g.part_end[i] = (m0.n_parts > 1) ? m0.part_end[i] : 0;
    bk::launch_pdl(stq_mxfp8_tma_kernel,
                   dim3((unsigned) ((M + kTmBT - 1) / kTmBT), (unsigned) (n_mat * ((strip_rows + kTmBR - 1) / kTmBR))),
                   dim3(kMxThreads), kTmSmem, st, t);
    check_cuda_mx("stq_mxfp8_tma");
}

constexpr int kShortReadMaxTokens = 768;

bool is_short_read(int M) { return M <= kShortReadMaxTokens; }

CodeOrder code_order(int M) { return is_short_read(M) ? CodeOrder::Fragment : CodeOrder::Input; }

int fastest_token_tiles(int row_blocks, int M) {
    const int sms = current_device_sm_count();
    int best = 0;
    int64_t best_cost = 0;
    for_each_packed_schedule([&]<int TokenTiles>() {
        constexpr int kBlockTokens = PackedSchedule<TokenTiles>::kBlockTokens;
        const int blocks = row_blocks * ((M + kBlockTokens - 1) / kBlockTokens);
        const int64_t rounds = (blocks + sms - 1) / sms, cost = rounds * (kBlockTokens + kUnpackCostInTokens);
        if (!best || cost < best_cost) best = TokenTiles, best_cost = cost;
    });
    return best;
}

PackedMatrix packed_matrix(const StqDenseMat& m) {
    const PairRow pr = pair_row(m.rate_n);
    return {reinterpret_cast<const uint32_t*>(m.trellis), m.svh,
            {pr.mult, pr.mask0, pair_mask1_rot3(pr), pair_cw_mask(m.window)}, m.rate_n};
}

void launch_packed_gemm(const StqDenseMat& m0, const StqDenseMat* m1, const uint8_t* a_codes, const uint8_t* a_scales,
                        float* out, int64_t ld_y, int M, int row0, int strip_rows, cudaStream_t st) {
    ensure_mxfp8_smem();
    const int n_mat = m1 ? 2 : 1, row_blocks = n_mat * (strip_rows / kPackedBlockRows);
    const PackedGemmArgs a{{packed_matrix(m0), packed_matrix(m1 ? *m1 : m0)}, a_codes, a_scales, out, ld_y,
                           (int) m0.K, M, row0, strip_rows, n_mat};
    const int token_tiles = fastest_token_tiles(row_blocks, M);
    for_each_packed_schedule([&]<int TokenTiles>() {
        if (TokenTiles != token_tiles) return;
        using Schedule = PackedSchedule<TokenTiles>;
        const int token_blocks = (M + Schedule::kBlockTokens - 1) / Schedule::kBlockTokens;
        bk::launch_pdl(stq_mxfp8_packed_kernel<TokenTiles>, dim3((unsigned) token_blocks, (unsigned) row_blocks),
                       dim3(kPackedThreads), Schedule::kSharedBytes, st, a);
    });
    check_cuda_mx("stq_mxfp8_packed");
}

int max_strip_rows_for(size_t free_bytes, int K, int n_mat, int cap_rows) {
    const size_t row_bytes = (size_t) n_mat * ((size_t) K + (size_t) (K >> 5));
    if (free_bytes <= 512u || row_bytes == 0) return 0;
    const int fit = (int) ((free_bytes - 512u) / row_bytes);
    const int aligned = (fit / 128) * 128;
    return std::min(cap_rows, aligned);
}

// The rows of a strip, of the `fit` that its buffers hold, whose launches over `total` rows of n_mat matrices take the fewest
// rounds of one tile per SM for M tokens (a strip of 8 tiles x 16 token tiles on 70 SMs is two rounds, the second 58 tiles full).
int fewest_rounds_rows(int fit, int total, int M, int n_mat) {
    const int sms = current_device_sm_count();
    const int tok = n_mat * ((M + kTmBT - 1) / kTmBT), all = (total + kTmBR - 1) / kTmBR;
    const auto rounds = [&](int t) { return (t * tok + sms - 1) / sms; };
    int best = 1, best_rounds = all * rounds(1);
    for (int t = 2; t <= std::min(fit / kTmBR, all); ++t) {
        const int n = all / t * rounds(t) + (all % t ? rounds(all % t) : 0);
        if (n <= best_rounds) best = t, best_rounds = n;
    }
    return best * kTmBR;
}

int pick_strip_rows(size_t free_bytes, int K, int total, int M) {
    const int fit = max_strip_rows_for(free_bytes, K, 1, total);
    return fit >= 2 * kTmBR ? fewest_rounds_rows(fit, total, M, 1) : std::min(fit, StqPromptScratch::kStripRows);
}

int max_gate_up_rows(const StqPromptScratch& sc, int M) {
    const int fit = (int) ((size_t) sc.max_rows * StqPromptScratch::kStripRows / (size_t) M);
    return fit / kPackedBlockRows * kPackedBlockRows;
}

void run_single_mxfp8(const StqDenseMat& m, const uint8_t* a_codes, const uint8_t* a_scales,
                      uint8_t* w_pool, size_t w_pool_bytes, float* y, int64_t ld_y, int M, bool async_dequant,
                      cudaStream_t st) {
    if (is_short_read(M) && !m.k2) {   // the packed short-read GEMM reads PAIR1 trellis windows only
        launch_packed_gemm(m, nullptr, a_codes, a_scales, y, ld_y, M, 0, (int) m.rows, st);
        return;
    }
    const int nsl = m.n_parts > 1 ? m.n_parts : 1;
    const int total = (int) m.rows;
    const int K = (int) m.K;
    const auto run_serial = [&] {
        // dense EXL3 (mul1) dequantizes a whole matrix per launch when the pool holds it (the pool-limited cap
        // replaces the upstream strip pick); PAIR1 keeps the upstream strip pick (kStripRows / TMA wave-aware).
        int strip_max = m.k2 ? max_strip_rows_for(w_pool_bytes, K, 1, 1 << 20)
                             : pick_strip_rows(w_pool_bytes, K, total, M);
        if (strip_max < 128) basalt::throw_runtime("stq_prompt_mxfp8: weight strip pool too small");
        const size_t codes_max = align256((size_t) strip_max * (size_t) K);
        uint8_t* w_codes = w_pool;
        uint8_t* w_scales = w_pool + codes_max;
        for (int r0 = 0; r0 < total; r0 += strip_max) {
            const int strip = std::min(strip_max, total - r0);
            launch_dequant(m, nullptr, w_codes, w_scales, r0, strip, 0, 1, st);
            launch_mx_gemm(a_codes, a_scales, w_codes, w_scales, m.svh, nullptr, y + r0, ld_y, K, M, r0, strip, 1, 0,
                           nsl * M, m, st);
        }
    };
    if (!async_dequant) {
        run_serial();
        return;
    }
    DqPipe q{};
    if (!dq_pipe(st, q)) {
        run_serial();
        return;
    }
    const size_t bank_bytes = (w_pool_bytes / 2) & ~(size_t) 255;
    // dense EXL3 (mul1) dequantizes a whole matrix per launch when a bank holds it (the bank-limited cap
    // replaces the upstream strip pick); PAIR1 keeps the upstream strip pick (kStripRows / TMA wave-aware).
    int fit = m.k2 ? max_strip_rows_for(bank_bytes, K, 1, 1 << 20) : max_strip_rows_for(bank_bytes, K, 1, total);
    if (fit < 128) {
        run_serial();
        return;
    }
    if (!m.k2 && total >= 512) {
        const int half = ((total + 1) / 2 + 255) / 256 * 256;
        fit = std::min(fit, std::min(total, half));
    }
    const int strip_max = m.k2 ? fit
                               : (fit >= 2 * kTmBR ? fewest_rounds_rows(fit, total, M, 1)
                                                   : std::min(fit, StqPromptScratch::kStripRows));
    if (strip_max < 128) {
        run_serial();
        return;
    }
    const size_t codes_max = align256((size_t) strip_max * (size_t) K);
    const size_t scales_max = align256((size_t) strip_max * (size_t) (K >> 5));
    const size_t bank_stride = align256(codes_max + scales_max);
    if (bank_stride * 2 > w_pool_bytes) {
        run_serial();
        return;
    }
    check_dq(cudaEventRecord(q.begin, st), "async dequant begin");
    check_dq(cudaStreamWaitEvent(q.side, q.begin, 0), "async dequant wait begin");
    bool used[2] = {false, false};
    for (int i = 0, r0 = 0; r0 < total; r0 += strip_max, ++i) {
        const int strip = std::min(strip_max, total - r0);
        const int bank = i & 1;
        uint8_t* bank_ptr = w_pool + (size_t) bank * bank_stride;
        uint8_t* w_codes = bank_ptr;
        uint8_t* w_scales = bank_ptr + codes_max;
        if (used[bank]) check_dq(cudaStreamWaitEvent(q.side, q.free[bank], 0), "async dequant wait free bank");
        launch_dequant(m, nullptr, w_codes, w_scales, r0, strip, 0, 1, q.side);
        check_dq(cudaEventRecord(q.ready[bank], q.side), "async dequant record ready");
        check_dq(cudaStreamWaitEvent(st, q.ready[bank], 0), "async dequant wait ready");
        launch_mx_gemm(a_codes, a_scales, w_codes, w_scales, m.svh, nullptr, y + r0, ld_y, K, M, r0, strip, 1, 0,
                       nsl * M, m, st);
        check_dq(cudaEventRecord(q.free[bank], st), "async dequant record free");
        used[bank] = true;
    }
}

void run_swiglu_mxfp8_impl(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16,
                           const float* norm_w, float eps, int M, float* y_f32, uint16_t* act_h,
                           const uint16_t* down_suh, uint8_t* down_codes, uint8_t* down_scales,
                           uint8_t* a_codes, uint8_t* a_scales, uint8_t* w_pool, size_t w_pool_bytes,
                           const StqPromptScratch& sc, cudaStream_t st) {
    const int K = (int) gate.K, F = (int) gate.rows;
    // dense EXL3 (mul1) skips the packed short-read path, whose Fragment code order the TMA strip GEMM does not use
    const CodeOrder order = (gate.k2 || up.k2) ? CodeOrder::Input : code_order(M);
    if (norm_w) {
        bk::launch_pdl(stq_prompt_norm_mxfp8_in_kernel, dim3((unsigned) M), dim3(kNormMxThreads), 0, st,
                       static_cast<const float*>(x), norm_w, eps, gate.suh, up.suh, a_codes, a_scales, K, M, order);
        check_cuda_mx("stq_prompt_norm_mxfp8_in");
    } else {
        bk::launch_pdl(stq_prompt_mxfp8_in_kernel, dim3((unsigned) (2 * (K / kHad)), (unsigned) M), dim3(kHad), 0, st,
                       x, x_bf16, gate.suh, up.suh, a_codes, a_scales, K, M, 2, order);
        check_cuda_mx("stq_prompt_mxfp8_in_gu");
    }
    const auto launch_swiglu = [&](int f0, int strip) {
        bk::launch_pdl(stq_prompt_mxfp8_swiglu_strip_kernel, dim3((unsigned) (strip / kHad), (unsigned) M), dim3(kHad),
                       0, st, sc.u_gu, sc.u_gu + (size_t) M * (size_t) strip, f0, strip, F, M, y_f32, act_h, down_suh,
                       down_codes, down_scales, order);
        check_cuda_mx("stq_prompt_mxfp8_swiglu_strip");
    };
    if (is_short_read(M) && !gate.k2 && !up.k2) {
        const int strip_max = std::min(F, max_gate_up_rows(sc, M));
        for (int f0 = 0; f0 < F; f0 += strip_max) {
            const int strip = std::min(strip_max, F - f0);
            launch_packed_gemm(gate, &up, a_codes, a_scales, sc.u_gu, strip, M, f0, strip, st);
            launch_swiglu(f0, strip);
        }
        return;
    }
    const bool fused = gate.k2 == up.k2 && (gate.k2 > 0 || gate.rate_n == up.rate_n);
    const auto run_serial = [&] {
        int n_mat = 2;
        int strip_max = max_strip_rows_for(w_pool_bytes, K, 2, StqPromptScratch::kStripRows);
        if (strip_max < 128) {
            n_mat = 1;
            strip_max = max_strip_rows_for(w_pool_bytes, K, 1, StqPromptScratch::kStripRows);
        }
        if (strip_max < 128) basalt::throw_runtime("stq_prompt_mxfp8: gate/up weight strip pool too small");
        if (strip_max >= 2 * kTmBR) strip_max = fewest_rounds_rows(strip_max, F, M, n_mat);
        const size_t codes_max = align256((size_t) n_mat * (size_t) strip_max * (size_t) K);
        uint8_t* w_codes = w_pool;
        uint8_t* w_scales = w_pool + codes_max;
        for (int f0 = 0; f0 < F; f0 += strip_max) {
            const int strip = std::min(strip_max, F - f0);
            float* g_out = sc.u_gu;
            float* u_out = sc.u_gu + (size_t) M * (size_t) strip;
            if (n_mat == 2) {
                if (fused) {
                    launch_dequant(gate, &up, w_codes, w_scales, f0, strip, 0, 2, st);
                } else {
                    launch_dequant(gate, nullptr, w_codes, w_scales, f0, strip, 0, 2, st);
                    launch_dequant(up, nullptr, w_codes, w_scales, f0, strip, 1, 2, st);
                }
                launch_mx_gemm(a_codes, a_scales, w_codes, w_scales, gate.svh, up.svh, sc.u_gu, strip, K, M, f0, strip, 2, 0,
                               2 * M, gate, st);
            } else {
                launch_dequant(gate, nullptr, w_codes, w_scales, f0, strip, 0, 1, st);
                launch_mx_gemm(a_codes, a_scales, w_codes, w_scales, gate.svh, nullptr, g_out, strip, K, M, f0, strip, 1, 0,
                               2 * M, gate, st);
                launch_dequant(up, nullptr, w_codes, w_scales, f0, strip, 0, 1, st);
                launch_mx_gemm(a_codes, a_scales, w_codes, w_scales, up.svh, nullptr, u_out, strip, K, M, f0, strip, 1, M,
                               2 * M, up, st);
            }
            launch_swiglu(f0, strip);
        }
    };
    if (!sc.async_dequant) {
        run_serial();
        return;
    }
    DqPipe q{};
    if (!dq_pipe(st, q)) {
        run_serial();
        return;
    }
    // Strips hold both matrices whenever two banks fit 128 rows of two, so an untied mixed-rate pair
    // dequantizes into one n_mat = 2 strip and runs a single fused GEMM.  Only a pool too small for two such
    // banks falls back to one matrix per strip.
    const size_t bank_bytes = (w_pool_bytes / 2) & ~(size_t) 255;
    int n_mat = 2;
    int strip_max = max_strip_rows_for(bank_bytes, K, 2, StqPromptScratch::kStripRows);
    if (strip_max < 128) {
        n_mat = 1;
        strip_max = max_strip_rows_for(bank_bytes, K, 1, StqPromptScratch::kStripRows);
    }
    if (strip_max < 128) {
        run_serial();
        return;
    }
    if (strip_max >= 2 * kTmBR) strip_max = fewest_rounds_rows(strip_max, F, M, n_mat);
    const size_t codes_max = align256((size_t) n_mat * (size_t) strip_max * (size_t) K);
    const size_t scales_max = align256((size_t) n_mat * (size_t) strip_max * (size_t) (K >> 5));
    const size_t bank_stride = align256(codes_max + scales_max);
    if (bank_stride * 2 > w_pool_bytes) {
        run_serial();
        return;
    }
    check_dq(cudaEventRecord(q.begin, st), "async dequant begin");
    check_dq(cudaStreamWaitEvent(q.side, q.begin, 0), "async dequant wait begin");
    bool used[2] = {false, false};
    for (int i = 0, f0 = 0; f0 < F; f0 += strip_max, ++i) {
        const int strip = std::min(strip_max, F - f0);
        const int bank = i & 1;
        uint8_t* bank_ptr = w_pool + (size_t) bank * bank_stride;
        uint8_t* w_codes = bank_ptr;
        uint8_t* w_scales = bank_ptr + codes_max;
        if (used[bank]) check_dq(cudaStreamWaitEvent(q.side, q.free[bank], 0), "async dequant wait free bank");
        if (n_mat == 2) {
            if (fused) {
                launch_dequant(gate, &up, w_codes, w_scales, f0, strip, 0, 2, q.side);
            } else {
                launch_dequant(gate, nullptr, w_codes, w_scales, f0, strip, 0, 2, q.side);
                launch_dequant(up, nullptr, w_codes, w_scales, f0, strip, 1, 2, q.side);
            }
            check_dq(cudaEventRecord(q.ready[bank], q.side), "async dequant record ready");
            check_dq(cudaStreamWaitEvent(st, q.ready[bank], 0), "async dequant wait ready");
            launch_mx_gemm(a_codes, a_scales, w_codes, w_scales, gate.svh, up.svh, sc.u_gu, strip, K, M, f0, strip, 2, 0,
                           2 * M, gate, st);
            check_dq(cudaEventRecord(q.free[bank], st), "async dequant record free");
        } else {
            float* g_out = sc.u_gu;
            float* u_out = sc.u_gu + (size_t) M * (size_t) strip;
            launch_dequant(gate, nullptr, w_codes, w_scales, f0, strip, 0, 1, q.side);
            check_dq(cudaEventRecord(q.ready[bank], q.side), "async dequant record ready gate");
            check_dq(cudaStreamWaitEvent(st, q.ready[bank], 0), "async dequant wait ready gate");
            launch_mx_gemm(a_codes, a_scales, w_codes, w_scales, gate.svh, nullptr, g_out, strip, K, M, f0, strip, 1, 0,
                           2 * M, gate, st);
            check_dq(cudaEventRecord(q.free[bank], st), "async dequant record free gate");
            check_dq(cudaStreamWaitEvent(q.side, q.free[bank], 0), "async dequant wait free gate");
            launch_dequant(up, nullptr, w_codes, w_scales, f0, strip, 0, 1, q.side);
            check_dq(cudaEventRecord(q.ready[bank], q.side), "async dequant record ready up");
            check_dq(cudaStreamWaitEvent(st, q.ready[bank], 0), "async dequant wait ready up");
            launch_mx_gemm(a_codes, a_scales, w_codes, w_scales, up.svh, nullptr, u_out, strip, K, M, f0, strip, 1, M,
                           2 * M, up, st);
            check_dq(cudaEventRecord(q.free[bank], st), "async dequant record free up");
        }
        used[bank] = true;
        launch_swiglu(f0, strip);
    }
}

}  // namespace

void stq_prompt_mxfp8_prepare_device() { ensure_mxfp8_smem(); }

void stq_prompt_mxfp8_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int M,
                           const StqPromptScratch& sc, cudaStream_t st) {
    uint8_t* pool = reinterpret_cast<uint8_t*>(sc.hi_in);
    const size_t pool_bytes = (m.K > sc.max_e) ? sc.mlp_pool_bytes : sc.attn_pool_bytes;
    const uint16_t* sh[4] = {nullptr, nullptr, nullptr, nullptr};
    const int nsl = m.n_parts > 1 ? m.n_parts : 1;
    if (m.n_parts > 1) {
        for (int i = 0; i < m.n_parts && i < 4; ++i) sh[i] = m.suh_parts[i];
    } else {
        sh[0] = m.suh;
    }
    const size_t a_codes_b = align256((size_t) nsl * (size_t) M * (size_t) m.K);
    const size_t a_scales_b = align256((size_t) nsl * (size_t) M * (size_t) (m.K >> 5));
    if (a_codes_b + a_scales_b >= pool_bytes) basalt::throw_runtime("stq_prompt_mxfp8_gemm: scratch pool too small");
    uint8_t* a_codes = pool;
    uint8_t* a_scales = pool + a_codes_b;
    uint8_t* w_pool = a_scales + a_scales_b;
    size_t w_pool_bytes = pool_bytes - (a_codes_b + a_scales_b);
    if (sc.spare_bytes > w_pool_bytes) w_pool = sc.spare, w_pool_bytes = sc.spare_bytes;
    if (m.k2 || nsl > 1) {   // dense EXL3 mul1 (Input code order) or a 4-part attn_qgkv stack
        bk::launch_pdl(stq_prompt_mxfp8_in_multi_kernel, dim3((unsigned) M), dim3(kNormMxThreads), 0, st,
                       x, x_bf16, sh[0], sh[1], sh[2], sh[3], nsl, a_codes, a_scales, (int) m.K, M);
        check_cuda_mx("stq_prompt_mxfp8_in_multi");
    } else {
        bk::launch_pdl(stq_prompt_mxfp8_in_kernel, dim3((unsigned) (m.K / kHad), (unsigned) M), dim3(kHad), 0, st,
                       x, x_bf16, m.suh, m.suh, a_codes, a_scales, (int) m.K, M, 1, code_order(M));
        check_cuda_mx("stq_prompt_mxfp8_in");
    }
    run_single_mxfp8(m, a_codes, a_scales, w_pool, w_pool_bytes, y, ld_y, M, sc.async_dequant, st);
}

void stq_prompt_mxfp8_swiglu(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16, float* y_f32,
                             uint16_t* act_h, int M, const StqPromptScratch& sc, cudaStream_t st) {
    uint8_t* pool = reinterpret_cast<uint8_t*>(sc.hi_in);
    const size_t pool_bytes = sc.mlp_pool_bytes;
    const size_t a_codes_b = align256(2u * (size_t) M * (size_t) gate.K);
    const size_t a_scales_b = align256(2u * (size_t) M * (size_t) (gate.K >> 5));
    if (a_codes_b + a_scales_b >= pool_bytes) basalt::throw_runtime("stq_prompt_mxfp8_swiglu: scratch pool too small");
    uint8_t* a_codes = pool;
    uint8_t* a_scales = pool + a_codes_b;
    uint8_t* w_pool = a_scales + a_scales_b;
    const size_t w_pool_bytes = pool_bytes - (a_codes_b + a_scales_b);
    run_swiglu_mxfp8_impl(gate, up, x, x_bf16, nullptr, 0.f, M, y_f32, act_h, nullptr, nullptr, nullptr,
                          a_codes, a_scales, w_pool, w_pool_bytes, sc, st);
}

void stq_prompt_mxfp8_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x,
                          bool x_bf16, const float* norm_w, float eps, float* y, int64_t ld_y, int M,
                          const StqPromptScratch& sc, cudaStream_t st) {
    uint8_t* pool = reinterpret_cast<uint8_t*>(sc.hi_in);
    const size_t pool_bytes = sc.mlp_pool_bytes;
    const size_t a_in_c = align256(2u * (size_t) M * (size_t) gate.K);
    const size_t a_in_s = align256(2u * (size_t) M * (size_t) (gate.K >> 5));
    const size_t a_dn_c = align256((size_t) M * (size_t) down.K);
    const size_t a_dn_s = align256((size_t) M * (size_t) (down.K >> 5));
    const size_t act_total = a_in_c + a_in_s + a_dn_c + a_dn_s;
    if (act_total >= pool_bytes) basalt::throw_runtime("stq_prompt_mxfp8_mlp: scratch pool too small");
    uint8_t* a_dn_codes = pool;
    uint8_t* a_dn_scales = a_dn_codes + a_dn_c;
    uint8_t* a_in_codes = a_dn_scales + a_dn_s;
    uint8_t* a_in_scales = a_in_codes + a_in_c;
    uint8_t* w_pool = a_in_scales + a_in_s;
    const size_t w_pool_bytes = pool_bytes - act_total;

    run_swiglu_mxfp8_impl(gate, up, x, x_bf16, norm_w, eps, M, nullptr, nullptr, down.suh, a_dn_codes, a_dn_scales,
                          a_in_codes, a_in_scales, w_pool, w_pool_bytes, sc, st);
    // After gate+up finishes, a_in_codes/a_in_scales are dead: down's strips take their memory too.
    run_single_mxfp8(down, a_dn_codes, a_dn_scales, a_in_codes, w_pool_bytes + a_in_c + a_in_s, y, ld_y, M,
                    sc.async_dequant, st);
}

}  // namespace basalt::kernels::stq_detail
