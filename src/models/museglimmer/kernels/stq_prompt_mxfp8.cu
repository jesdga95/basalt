// src/models/museglimmer/kernels/stq_prompt_mxfp8.cu - Blackwell sm_120 MXFP8 (kind::mxf8f6f4.m16n8k32) prompt path
// for Muse Glimmer's dense STQ-Trellis (PAIR1) projections:
//   - PAIR1 -> MXFP8 (E4M3 + UE8M0 per 32 K) strip dequantization into existing aliased prompt scratch (0 B extra VRAM)
//   - Row-invariant 128x128x128 double-buffered cp.async.cg MXFP8 tensor-core GEMM (FP32 accum, full 4x Blackwell rate)
//     with fused output Hadamard-128 * svh epilogue reusing dead K-loop SMEM (zero extra global round-trip)
//   - Fused FP32 RMS norm + gate/up input Hadamard-128 + MXFP8 quantization (zero [M][E] normed FP32 write/read)
//   - SwiGLU + fused down input Hadamard-128 + MXFP8 quantization
#include "stq_dense_internal.cuh"
#include "stq_prompt_internal.cuh"

#include "basalt/kernels/pdl.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer::stq_detail {
namespace {

namespace bk = basalt::kernels;

constexpr int kMxBT = 128;
constexpr int kMxBR = 128;
constexpr int kMxBK = 128;
constexpr int kMxNS = 2;
constexpr int kMxThreads = 256;
constexpr int kMxStageCodes = kMxBT * kMxBK;                  // 16384 B
constexpr int kMxStageScales = kMxBT * 4;                     // 512 B (4 UE8M0 per row)
constexpr int kMxStageBytes = kMxStageCodes + kMxStageScales; // 16896 B
constexpr int kMxSmemBytes = kMxNS * 2 * kMxStageBytes;       // 67584 B (also holds 128x128 f32 + 2x128 f32 epilogue)
static_assert(kMxSmemBytes >= 128 * 128 * 4 + 2 * 128 * 4, "epilogue Hadamard staging must fit in K-loop SMEM");

void check_cuda_mx(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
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

template<int KS>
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

// Quantizes 128 contiguous floats held by a 128-thread group (4 warps = 4 MXFP8 32-element blocks) into coalesced
// E4M3 codes (32 x uint32_t stores) and 4 UE8M0 scales (1 x uint32_t store). `sbuf` holds 128 bytes + 4 bytes/group.
__device__ __forceinline__ void quant128_mxfp8(float v, uint8_t* sbuf, uint8_t* codes, uint8_t* scales,
                                               size_t row, int K, int blk, int i128, int all_rows) {
    const int w = i128 >> 5, lane = i128 & 31;
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    uint8_t sb;
    float inv;
    ue8m0_from_amax(amax, sb, inv);
    const uint8_t code = (uint8_t) __nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3);
    sbuf[i128] = code;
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

// ---- Stage 1a: input Hadamard-128 + MXFP8 quantize (single matrix or dual gate+up) -----------------------------------

__global__ void __launch_bounds__(kHad) stq_prompt_mxfp8_in_kernel(const void* x, bool x_bf16, const uint16_t* suh0,
                                                                   const uint16_t* suh1, uint8_t* codes,
                                                                   uint8_t* scales, int K, int M, int n_mat) {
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
    quant128_mxfp8(v, sbuf, codes, scales, (size_t) m * (size_t) M + (size_t) t, K, b, i128, n_mat * M);
}

// ---- Stage 1b (Stage-3 fusion): FP32 RMS norm + gate/up Hadamard-128 + MXFP8 quantize in ONE pass --------------------
// 1024 threads/token = 8 groups of 128 threads; each group owns whole 128-element Hadamard blocks so zero [M][E]
// normed FP32 buffer is ever written or read back.

constexpr int kNormMxThreads = 1024;
constexpr int kNormMxHeld = 8;

__global__ void __launch_bounds__(kNormMxThreads) stq_prompt_norm_mxfp8_in_kernel(
    const float* x, const float* norm_w, float eps, const uint16_t* suh0, const uint16_t* suh1,
    uint8_t* codes, uint8_t* scales, int K, int M) {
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
                    reinterpret_cast<uint32_t*>(scales)[(size_t) blk * (size_t) (n_mat * M) + row] =
                        *reinterpret_cast<const uint32_t*>(sbuf[grp] + 128);
                }
            }
            __syncthreads();
        }
    }
}

// ---- Stage 2a: PAIR1 -> MXFP8 (E4M3 + UE8M0) strip dequantization ----------------------------------------------------

struct DequantArgs {
    const uint32_t* w0;
    const uint32_t* w1;
    uint8_t* w_codes;
    uint8_t* w_scales;
    int K, row0, strip_rows, n, n_mat;
    uint32_t mult, mask0, mask1;
    int dst_m_off;   // first strip matrix of this launch (0; 1 for the up matrix of a mixed-rate dual)
    int dst_n_mat;   // matrices sharing the strip's rows and scale planes (a.n_mat; 2 for a mixed-rate dual)
};

template<int N>
struct StaticDqPolicy {
    using LW = StaticPairWin<N>;
    static __device__ __forceinline__ LW make(int lane, int) { return LW(lane); }
    static __device__ __forceinline__ int rate_n(const DequantArgs&) { return N; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const DequantArgs&,
                                                uint32_t (&af)[4]) {
        lw.frag(w, af);
    }
};

template<int KIND>
struct DynDqPolicy {
    using LW = DynPairWin<KIND>;
    static __device__ __forceinline__ LW make(int lane, int n) { return LW(lane, n); }
    static __device__ __forceinline__ int rate_n(const DequantArgs& a) { return a.n; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const DequantArgs& a,
                                                uint32_t (&af)[4]) {
        lw.frag(w, a.mult, a.mask0, a.mask1, af);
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
#pragma unroll
        for (int j = 0; j < LW::NW; ++j) w0[j] = __ldg(p0 + lw.idx[j]);
        Policy::frag(lw, w0, a, af0);
#pragma unroll
        for (int j = 0; j < LW::NW; ++j) w0[j] = __ldg(p1 + lw.idx[j]);
        Policy::frag(lw, w0, a, af1);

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
};

__global__ void __launch_bounds__(kMxThreads, 1) stq_mxfp8_gemm_kernel(const MxGemmArgs a) {
    extern __shared__ __align__(1024) uint8_t smem[];
    bk::pdl_wait();

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp >> 2, warp_n = warp & 3;   // 2 token halves (64 tok) x 4 row quarters (32 rows)
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = ((lane >> 4) & 1) * 16;
    const int sfa_row = ((lane & 1) << 3) | group;

    const int n_tiles = a.strip_rows / kMxBR;
    const int m = (int) blockIdx.x / n_tiles;
    const int block_n = (int) blockIdx.x % n_tiles;
    const int block_m = (int) blockIdx.y;
    const int nkt = a.K / kMxBK;

    const uint8_t* a_codes_m = a.a_codes + ((size_t) a.act_row0 + (size_t) m * (size_t) a.M) * (size_t) a.K;
    const uint8_t* a_scales_m = a.a_scales + ((size_t) a.act_row0 + (size_t) m * (size_t) a.M) * 4;
    const uint8_t* w_codes_m = a.w_codes + ((size_t) m * (size_t) a.strip_rows + (size_t) block_n * kMxBR) * (size_t) a.K;
    const uint8_t* w_scales_m = a.w_scales + ((size_t) m * (size_t) a.strip_rows + (size_t) block_n * kMxBR) * 4;

    auto load_stage = [&](int stage, int kt) {
        uint8_t* as = smem + stage * kMxStageBytes;
        uint8_t* bs = smem + kMxNS * kMxStageBytes + stage * kMxStageBytes;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx = tid + s * kMxThreads;
            const int r = idx >> 3, q = idx & 7;
            const int tok = min(block_m * kMxBT + r, a.M - 1);
            cp_async_cg_16(as + sw128(r, q << 4), a_codes_m + (size_t) tok * (size_t) a.K + (size_t) kt * kMxBK + (q << 4));
            cp_async_cg_16(bs + sw128(r, q << 4), w_codes_m + (size_t) r * (size_t) a.K + (size_t) kt * kMxBK + (q << 4));
        }
        if (tid < kMxBT) {
            const int tok = min(block_m * kMxBT + tid, a.M - 1);
            cp_async_ca_4(as + kMxStageCodes + tid * 4, a_scales_m + (size_t) tok * 4 + (size_t) kt * (size_t) a.act_rows * 4);
        } else {
            const int r = tid - kMxBT;
            cp_async_ca_4(bs + kMxStageCodes + r * 4, w_scales_m + (size_t) r * 4 + (size_t) kt * (size_t) (a.n_mat * a.strip_rows) * 4);
        }
    };

    float acc[4][4][4] = {};
    if (nkt > 0) {
        load_stage(0, 0);
        cp_async_commit();
    }

#pragma unroll 1
    for (int kt = 0; kt < nkt; ++kt) {
        const bool has_next = kt + 1 < nkt;
        if (has_next) {
            load_stage((kt + 1) & 1, kt + 1);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const int st = kt & 1;
        const uint8_t* as = smem + st * kMxStageBytes;
        const uint8_t* bs = smem + kMxNS * kMxStageBytes + st * kMxStageBytes;
        const uint32_t* asc = reinterpret_cast<const uint32_t*>(as + kMxStageCodes);
        const uint32_t* bsc = reinterpret_cast<const uint32_t*>(bs + kMxStageCodes);

        unsigned sfa[4], sfb[4];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) sfa[mt] = asc[warp_m * 64 + mt * 16 + sfa_row];
#pragma unroll
        for (int r = 0; r < 4; ++r) sfb[r] = bsc[warp_n * 32 + r * 8 + group];

        auto step = [&]<int KS>() {
            unsigned af[4][4];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                      smem_u32(as + sw128(warp_m * 64 + mt * 16 + a_row, KS * 32 + a_col)));
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int sr = warp_n * 32 + r * 8 + group;
                const unsigned b0 = *reinterpret_cast<const uint32_t*>(bs + sw128(sr, KS * 32 + 4 * tig));
                const unsigned b1 = *reinterpret_cast<const uint32_t*>(bs + sw128(sr, KS * 32 + 16 + 4 * tig));
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) mma_mxfp8<KS>(acc[mt][r], af[mt], b0, b1, sfa[mt], sfb[r]);
            }
        };
        step.template operator()<0>();
        step.template operator()<1>();
        step.template operator()<2>();
        step.template operator()<3>();
        __syncthreads();
    }

    // Signal dependents only after the K-loop so multi-wave GEMMs never lose SM slots to waiting consumers.
    bk::pdl_launch_dependents();

    // Fused epilogue: scatter 128 tokens x 128 rows into dead K-loop SMEM, apply exact fwht128 * svh, coalesced store.
    float* out_sm = reinterpret_cast<float*>(smem);
    float* fw_sm = reinterpret_cast<float*>(smem + 128 * 128 * sizeof(float));
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int lt0 = warp_m * 64 + mt * 16 + group;
        const int lt1 = lt0 + 8;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int lr0 = warp_n * 32 + r * 8 + 2 * tig;
            out_sm[lt0 * 128 + lr0] = acc[mt][r][0];
            out_sm[lt0 * 128 + lr0 + 1] = acc[mt][r][1];
            out_sm[lt1 * 128 + lr0] = acc[mt][r][2];
            out_sm[lt1 * 128 + lr0 + 1] = acc[mt][r][3];
        }
    }
    __syncthreads();

    const int grp = tid >> 7, i128 = tid & 127;
    const uint16_t* svh_m = m == 0 ? a.svh0 : a.svh1;
    const float sv = svh_m ? __half2float(__ushort_as_half(svh_m[a.row0 + block_n * 128 + i128])) : 1.0f;
    float* om = a.out + (size_t) m * (size_t) a.M * (size_t) a.ld_y;
    const int col_out = block_n * 128 + i128;
    float* my_fw = fw_sm + grp * 128;
    const int lim = min(kMxBT, a.M - block_m * kMxBT);
    const int n_it = (lim + 1) >> 1;
    for (int it = 0; it < n_it; ++it) {
        const int lt = 2 * it + grp;
        float v = out_sm[lt * 128 + i128];
        if (svh_m) v = fwht128(v, my_fw, i128) * sv;
        const int gt = block_m * 128 + lt;
        if (gt < a.M) om[(size_t) gt * (size_t) a.ld_y + (size_t) col_out] = v;
    }
}

// ---- Stage 2b, TMA tiles: 128 tokens x 256 weight rows x 128 K ---------------------------------------------------------
// The schedule of prefill/fp8_gemm.cu (128-byte-swizzled TMA tiles through a two-stage mbarrier ring, eight warps of 64
// tokens x 64 rows, one CTA per SM) with the MXFP8 block scales in the mma: each output is the same FP32 chain over K, in
// K order from zero, as a tile of any other size gives. The codes fill the shared memory one CTA may take, so the scale
// words (one per 128 K of a row) are read straight into registers a stage ahead. There is no producer warp: the first
// lane issues the copies between its own products, which leaves the eight warps 255 registers.
constexpr int kTmBT = 128, kTmBR = 256, kTmBK = 128;
constexpr int kTmAct = 2 * kTmBT * kTmBK, kTmWgt = 2 * kTmBR * kTmBK;
constexpr int kTmSmem = kTmAct + kTmWgt + 4 * 8;               // the stages, the ring's barriers
constexpr int kTmMinRows = 512;                                // up to here the 128 x 128 tiles fill the card better
constexpr int kTmHalf = 64, kTmFwht = 8;                       // epilogue: tokens at a time in shared memory, in a transform
static_assert(kTmHalf * kTmBR * 4 + 2 * kTmFwht * kHad * 4 <= kTmAct + kTmWgt, "the epilogue must fit in the stages");

struct alignas(64) TmaDesc {
    unsigned long long w[16];
};
static_assert(sizeof(TmaDesc) == sizeof(CUtensorMap), "a descriptor argument is the descriptor's size");

struct TmaGemmArgs {
    TmaDesc act, wgt;   // [n_mat * M][K] and [n_mat * strip_rows][K] E4M3 codes
    MxGemmArgs g;
};

__device__ __forceinline__ void mb_init(uint64_t* b, unsigned n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mb_wait(uint64_t* b, unsigned phase) {
    asm volatile("{\n.reg .pred d;\nw_%=:\nmbarrier.try_wait.parity.shared::cta.b64 d, [%0], %1, %2;\n@d bra e_%=;\nbra w_%=;\ne_%=:\n}\n"
                 ::"r"(smem_u32(b)), "r"(phase), "r"(0x989680u) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mb_expect(uint64_t* b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma2d(void* dst, const TmaDesc* map, int k, int row, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 ::"r"(smem_u32(dst)), "l"(map), "r"(k), "r"(row), "r"(smem_u32(bar)) : "memory");
}

// Block (bx, by) of the grid: token tile bx, weight-row tile by (the first matrix's, then the second's). `p` must be the
// kernel's own argument, as the copies take the descriptors' addresses in it; `smem` holds kTmSmem bytes.
__device__ __forceinline__ void stq_mxfp8_tma_stage(const TmaGemmArgs& p, uint8_t* smem, int bx, int by) {
    uint8_t* act = smem;
    uint8_t* wgt = smem + kTmAct;
    uint64_t* full = reinterpret_cast<uint64_t*>(smem + kTmAct + kTmWgt);
    uint64_t* empty = full + 2;
    const MxGemmArgs& a = p.g;

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp >> 2, warp_n = warp & 3;   // 2 x 64 tokens, 4 x 64 rows
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3), a_col = ((lane >> 4) & 1) * 16;
    const int b_row = (lane & 7) + ((lane >> 4) << 3), b_col = ((lane >> 3) & 1) * 16;   // two row tiles a load
    const int sfa_row = ((lane & 1) << 3) | group;

    const int n_tiles = (a.strip_rows + kTmBR - 1) / kTmBR;
    const int m = by / n_tiles, row_l = (by % n_tiles) * kTmBR;   // the matrix, its first row
    const int tok0 = bx * kTmBT;
    const int nkt = a.K / kTmBK, act0 = a.act_row0 + m * a.M + tok0, wgt0 = m * a.strip_rows + row_l;

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < 2; ++s) mb_init(full + s, 1), mb_init(empty + s, kMxThreads / 32);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    bk::pdl_wait();

    const auto issue = [&](int kt) {
        const int st = kt & 1;
        mb_expect(full + st, (kTmBT + kTmBR) * kTmBK);   // a box past the tensor counts whole (zero filled)
        tma2d(act + st * kTmBT * kTmBK, &p.act, kt * kTmBK, act0, full + st);
        tma2d(wgt + st * kTmBR * kTmBK, &p.wgt, kt * kTmBK, wgt0, full + st);
    };
    if (tid == 0) {
        issue(0);
        if (nkt > 1) issue(1);
    }

    // the thread's scale words: tokens warp_m * 64 + 16 mt + sfa_row, rows warp_n * 64 + 8 r + group (past the tile: zero)
    const uint32_t* sa = reinterpret_cast<const uint32_t*>(a.a_scales) + act0 + warp_m * 64 + sfa_row;
    const uint32_t* sb = reinterpret_cast<const uint32_t*>(a.w_scales) + wgt0 + warp_n * 64 + group;
    const int64_t sa_ld = a.act_rows, sb_ld = (int64_t) a.n_mat * a.strip_rows;
    const int a_live = a.M - (tok0 + warp_m * 64 + sfa_row), b_live = a.strip_rows - (row_l + warp_n * 64 + group);
    unsigned sfa_n[4], sfb_n[8];
    const auto scales = [&](int kt) {
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) sfa_n[mt] = mt * 16 < a_live ? __ldg(sa + mt * 16 + kt * sa_ld) : 0u;
#pragma unroll
        for (int r = 0; r < 8; ++r) sfb_n[r] = r * 8 < b_live ? __ldg(sb + r * 8 + kt * sb_ld) : 0u;
    };
    scales(0);

    float acc[4][8][4] = {};
#pragma unroll 1
    for (int kt = 0; kt < nkt; ++kt) {
        const int st = kt & 1;
        unsigned sfa[4], sfb[8];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) sfa[mt] = sfa_n[mt];
#pragma unroll
        for (int r = 0; r < 8; ++r) sfb[r] = sfb_n[r];
        if (kt + 1 < nkt) scales(kt + 1);
        mb_wait(full + st, (unsigned) (kt >> 1) & 1u);
        const uint8_t* as = act + st * kTmBT * kTmBK;
        const uint8_t* bs = wgt + st * kTmBR * kTmBK;

        unsigned af[2][4][4], bf[2][4][4];
        const auto load = [&](int ks, unsigned (&af)[4][4], unsigned (&bf)[4][4]) {
#pragma unroll
            for (int mt = 0; mt < 4; ++mt)
                ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                      smem_u32(as + sw128(warp_m * 64 + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
            for (int r = 0; r < 4; ++r)
                ldsm4(bf[r][0], bf[r][1], bf[r][2], bf[r][3],
                      smem_u32(bs + sw128(warp_n * 64 + r * 16 + b_row, ks * 32 + b_col)));
        };
        auto step = [&]<int KS>() {
            constexpr int S = KS & 1;
            if constexpr (KS < 3) load(KS + 1, af[S ^ 1], bf[S ^ 1]);   // the next step's fragments under this one's products
#pragma unroll
            for (int mt = 0; mt < 4; ++mt)
#pragma unroll
                for (int r = 0; r < 8; ++r)
                    mma_mxfp8<KS>(acc[mt][r], af[S][mt], bf[S][r >> 1][2 * (r & 1)], bf[S][r >> 1][2 * (r & 1) + 1], sfa[mt], sfb[r]);
        };
        load(0, af[0], bf[0]);
        step.template operator()<0>();
        // the stage before this one is free once every warp has left it: its next tile comes in under this one's products
        if (tid == 0 && kt > 0 && kt + 1 < nkt) {
            mb_wait(empty + (st ^ 1), (unsigned) ((kt - 1) >> 1) & 1u);
            issue(kt + 1);
        }
        step.template operator()<1>();
        step.template operator()<2>();
        step.template operator()<3>();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the reads before the stage's refill
        __syncwarp();
        if (lane == 0) mb_arrive(empty + st);
    }
    bk::pdl_launch_dependents();   // after the K loop, as stq_mxfp8_gemm_kernel
    __syncthreads();

    // Output Hadamard-128 * svh: 64 tokens x 256 rows at a time in the stages' memory, eight tokens a transform.
    float* out_sm = reinterpret_cast<float*>(smem);
    const int grp = tid >> 7, i128 = tid & 127, col = row_l + grp * 128 + i128;
    float* fw = out_sm + kTmHalf * kTmBR + grp * kTmFwht * kHad;
    const uint16_t* svh = m == 0 ? a.svh0 : a.svh1;
    const bool live = col < a.strip_rows;
    const float sv = live ? __half2float(__ushort_as_half(svh[a.row0 + col])) : 0.0f;
    float* om = a.out + (size_t) m * (size_t) a.M * (size_t) a.ld_y + col;
    for (int h = 0; h < 2; ++h) {
        const int t0 = tok0 + h * kTmHalf;
        if (t0 >= a.M) break;
        if (warp_m == h) {
#pragma unroll
            for (int mt = 0; mt < 4; ++mt)
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    float* o = out_sm + (mt * 16 + group) * kTmBR + warp_n * 64 + r * 8 + 2 * tig;
                    *reinterpret_cast<float2*>(o) = make_float2(acc[mt][r][0], acc[mt][r][1]);
                    *reinterpret_cast<float2*>(o + 8 * kTmBR) = make_float2(acc[mt][r][2], acc[mt][r][3]);
                }
        }
        __syncthreads();
        for (int b = 0; b < kTmHalf && t0 + b < a.M; b += kTmFwht) {
            float v[kTmFwht];
#pragma unroll
            for (int j = 0; j < kTmFwht; ++j) {
                float x = out_sm[(b + j) * kTmBR + grp * 128 + i128];
#pragma unroll
                for (int len = 1; len < 32; len <<= 1) {   // fwht128's steps
                    const float o = __shfl_xor_sync(0xffffffffu, x, len);
                    x = (i128 & len) ? o - x : x + o;
                }
                v[j] = x;
            }
#pragma unroll
            for (int len = 32; len < kHad; len <<= 1) {
#pragma unroll
                for (int j = 0; j < kTmFwht; ++j) fw[j * kHad + i128] = v[j];
                __syncthreads();
#pragma unroll
                for (int j = 0; j < kTmFwht; ++j) {
                    const float o = fw[j * kHad + (i128 ^ len)];
                    v[j] = (i128 & len) ? o - v[j] : v[j] + o;
                }
                __syncthreads();
            }
#pragma unroll
            for (int j = 0; j < kTmFwht; ++j)
                if (live && t0 + b + j < a.M) om[(size_t) (t0 + b + j) * (size_t) a.ld_y] = v[j] * 0.08838834764831845f * sv;
        }
    }
}

__global__ void __launch_bounds__(kMxThreads, 1) stq_mxfp8_tma_kernel(const __grid_constant__ TmaGemmArgs p) {
    extern __shared__ __align__(1024) uint8_t smem[];
    stq_mxfp8_tma_stage(p, smem, (int) blockIdx.x, (int) blockIdx.y);
}

// ---- Stage 3: SwiGLU (inputs already Hadamard*svh from GEMM epilogue) + fused down Hadamard-128 + MXFP8 quant --------

__global__ void __launch_bounds__(kHad) stq_prompt_mxfp8_swiglu_strip_kernel(
    const float* g_in, const float* u_in, int row0, int strip_rows, int total_rows, int M,
    float* y_f32, uint16_t* act_h, const uint16_t* down_suh, uint8_t* down_codes, uint8_t* down_scales) {
    __shared__ float sm[kHad];
    alignas(16) __shared__ uint8_t sbuf[132];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.y;
    const int r_local = (int) blockIdx.x * kHad + (int) threadIdx.x;
    const int r = row0 + r_local;
    const size_t idx_s = (size_t) t * (size_t) strip_rows + (size_t) r_local;
    const float gv = g_in[idx_s];
    const float uv = u_in[idx_s];
    const float h = (gv / (1.0f + expf(-gv))) * uv;
    if (y_f32) y_f32[(size_t) t * (size_t) total_rows + (size_t) r] = h;
    if (act_h) act_h[(size_t) t * (size_t) total_rows + (size_t) r] = __bfloat16_as_ushort(__float2bfloat16_rn(h));
    if (down_suh) {
        const float dv = fwht128(h * __half2float(__ushort_as_half(down_suh[r])), sm, (int) threadIdx.x);
        quant128_mxfp8(dv, sbuf, down_codes, down_scales, (size_t) t, total_rows, (row0 / kHad) + (int) blockIdx.x,
                       (int) threadIdx.x, M);
    }
}

// ---- Host helpers: dynamic SMEM setup, pool carving, and launchers ---------------------------------------------------

std::atomic<uint64_t> g_mxfp8_smem_mask{0};

void ensure_mxfp8_smem() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    if (dev >= 0 && dev < 64 && (g_mxfp8_smem_mask.load(std::memory_order_acquire) & (1ULL << dev))) return;
    const cudaError_t e = cudaFuncSetAttribute(stq_mxfp8_gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kMxSmemBytes);
    const cudaError_t e2 = cudaFuncSetAttribute(stq_mxfp8_tma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kTmSmem);
    if (e2 != cudaSuccess) throw std::runtime_error(std::string("museglimmer stq_mxfp8 tma smem attr: ") + cudaGetErrorString(e2));
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer stq_mxfp8 smem attr: ") + cudaGetErrorString(e));
    if (dev >= 0 && dev < 64) g_mxfp8_smem_mask.fetch_or(1ULL << dev, std::memory_order_release);
}

size_t align256(size_t n) { return (n + 255u) & ~(size_t) 255u; }

// Dequantizes matrix m0 (and m1 when the rates match into one dual launch) into strip rows [dst_m_off, ...):
// dst_n_mat matrices share the strip's rows and scale planes, so an untied mixed-rate pair dequantizes each
// matrix into its own half of one n_mat = 2 strip and feeds a single fused GEMM.
void launch_dequant(const StqDenseMat& m0, const StqDenseMat* m1, uint8_t* w_codes, uint8_t* w_scales,
                    int row0, int strip_rows, int dst_m_off, int dst_n_mat, cudaStream_t st) {
    const PairRow pr = pair_row(m0.rate_n);
    DequantArgs a{};
    a.w0 = reinterpret_cast<const uint32_t*>(m0.trellis);
    a.w1 = m1 ? reinterpret_cast<const uint32_t*>(m1->trellis) : nullptr;
    a.w_codes = w_codes;
    a.w_scales = w_scales;
    a.K = (int) m0.K;
    a.row0 = row0;
    a.strip_rows = strip_rows;
    a.n = m0.rate_n;
    a.n_mat = m1 ? 2 : 1;
    a.mult = pr.mult;
    a.mask0 = pr.mask0;
    a.mask1 = pair_mask1_rot3(pr);
    a.dst_m_off = dst_m_off;
    a.dst_n_mat = dst_n_mat;
    const dim3 grd((unsigned) (a.n_mat * (strip_rows / 32)), (unsigned) (a.K / kHad));
    const dim3 blk(128);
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
        case 60: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<60>>, grd, blk, 0, st, a); break;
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
        throw std::runtime_error("museglimmer stq_mxfp8: cannot encode a tensor map");
    std::memcpy(out, &map, sizeof map);
}

void launch_mx_gemm(const uint8_t* a_codes, const uint8_t* a_scales, const uint8_t* w_codes, const uint8_t* w_scales,
                    const uint16_t* svh0, const uint16_t* svh1, float* out, int64_t ld_y,
                    int K, int M, int row0, int strip_rows, int n_mat, int act_row0, int act_rows, cudaStream_t st) {
    ensure_mxfp8_smem();
    MxGemmArgs a{a_codes, a_scales, w_codes, w_scales, svh0, svh1, out, ld_y, K, M, row0, strip_rows, n_mat, act_row0, act_rows};
    if (M > kTmMinRows) {
        TmaGemmArgs t{};
        code_map(&t.act, a_codes, act_rows, K, kTmBT);
        code_map(&t.wgt, w_codes, (int64_t) n_mat * strip_rows, K, kTmBR);
        t.g = a;
        bk::launch_pdl(stq_mxfp8_tma_kernel,
                       dim3((unsigned) ((M + kTmBT - 1) / kTmBT), (unsigned) (n_mat * ((strip_rows + kTmBR - 1) / kTmBR))),
                       dim3(kMxThreads), kTmSmem, st, t);
        check_cuda_mx("stq_mxfp8_tma");
        return;
    }
    const dim3 grd((unsigned) (n_mat * (strip_rows / kMxBR)), (unsigned) ((M + kMxBT - 1) / kMxBT));
    const dim3 blk(kMxThreads);
    bk::launch_pdl(stq_mxfp8_gemm_kernel, grd, blk, kMxSmemBytes, st, a);
    check_cuda_mx("stq_mxfp8_gemm");
}

int max_strip_rows_for(size_t free_bytes, int K, int n_mat, int cap_rows) {
    const size_t row_bytes = (size_t) n_mat * ((size_t) K + (size_t) (K >> 5));
    if (free_bytes <= 512u || row_bytes == 0) return 0;
    const int fit = (int) ((free_bytes - 512u) / row_bytes);
    const int aligned = (fit / 128) * 128;
    return std::min(cap_rows, aligned);
}

// The strip width of a [total][K] matrix for M tokens: of those that fit, the one whose launches take the fewest rounds of
// one tile per SM (a strip of 8 tiles x 16 token tiles on 70 SMs is two rounds, the second 58 tiles full).
int pick_strip_rows(size_t free_bytes, int K, int total, int M) {
    const int fit = max_strip_rows_for(free_bytes, K, 1, total);
    if (M <= kTmMinRows || fit < 2 * kTmBR) return std::min(fit, StqPromptScratch::kStripRows);
    const int sms = current_device_sm_count();
    const int tok = (M + kTmBT - 1) / kTmBT, all = (total + kTmBR - 1) / kTmBR;
    const auto rounds = [&](int t) { return (t * tok + sms - 1) / sms; };
    int best = 1, best_rounds = all * rounds(1);
    for (int t = 2; t <= std::min(fit / kTmBR, all); ++t) {
        const int n = all / t * rounds(t) + (all % t ? rounds(all % t) : 0);
        if (n <= best_rounds) best = t, best_rounds = n;
    }
    return best * kTmBR;
}

void run_single_mxfp8_strips(const StqDenseMat& m, const uint8_t* a_codes, const uint8_t* a_scales,
                             uint8_t* w_pool, size_t w_pool_bytes, float* y, int64_t ld_y, int M, cudaStream_t st) {
    const int strip_max = pick_strip_rows(w_pool_bytes, (int) m.K, (int) m.rows, M);
    if (strip_max < 128) throw std::runtime_error("stq_prompt_mxfp8: weight strip pool too small");
    const int total = (int) m.rows;
    // One strip's exact bytes: its codes, then its per-32-K scales, each region 256-byte aligned.
    const size_t codes_max = align256((size_t) strip_max * (size_t) m.K);
    const size_t strip_bytes = codes_max + align256((size_t) strip_max * (size_t) (m.K >> 5));
    // Two disjoint halves let a later strip's dequantization land away from the strip whose GEMM may still be
    // reading; used only when both halves fit, so strip_max never shrinks and the pool never grows.
    const size_t pool_step = align256(strip_bytes);
    const bool ping_pong = w_pool_bytes >= 2u * strip_bytes;
    if (ping_pong && (size_t) 2 * pool_step > w_pool_bytes)
        throw std::runtime_error("stq_prompt_mxfp8: ping-pong weight strip pool bounds");
    for (int si = 0, r0 = 0; r0 < total; r0 += strip_max, ++si) {
        const int strip = std::min(strip_max, total - r0);
        uint8_t* slot_pool = ping_pong ? w_pool + (size_t) (si & 1) * pool_step : w_pool;
        uint8_t* w_codes = slot_pool;
        uint8_t* w_scales = slot_pool + codes_max;
        launch_dequant(m, nullptr, w_codes, w_scales, r0, strip, 0, 1, st);
        launch_mx_gemm(a_codes, a_scales, w_codes, w_scales, m.svh, nullptr, y + r0, ld_y, (int) m.K, M, r0, strip, 1, 0, M, st);
    }
}

void run_swiglu_mxfp8_impl(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16,
                           const float* norm_w, float eps, int M, float* y_f32, uint16_t* act_h,
                           const uint16_t* down_suh, uint8_t* down_codes, uint8_t* down_scales,
                           uint8_t* a_codes, uint8_t* a_scales, uint8_t* w_pool, size_t w_pool_bytes,
                           const StqPromptScratch& sc, cudaStream_t st) {
    const int K = (int) gate.K;
    if (norm_w) {
        bk::launch_pdl(stq_prompt_norm_mxfp8_in_kernel, dim3((unsigned) M), dim3(kNormMxThreads), 0, st,
                       static_cast<const float*>(x), norm_w, eps, gate.suh, up.suh, a_codes, a_scales, K, M);
        check_cuda_mx("stq_prompt_norm_mxfp8_in");
    } else {
        bk::launch_pdl(stq_prompt_mxfp8_in_kernel, dim3((unsigned) (2 * (K / kHad)), (unsigned) M), dim3(kHad), 0, st,
                       x, x_bf16, gate.suh, up.suh, a_codes, a_scales, K, M, 2);
        check_cuda_mx("stq_prompt_mxfp8_in_gu");
    }
    // Strips hold both matrices whenever the pool fits 128 rows of two, so an untied mixed-rate pack
    // dequantizes gate and up into the two halves of one strip and runs a single fused n_mat = 2 GEMM.
    // Only a pool that cannot fit a 128-row strip of two matrices falls back to one matrix per strip.
    int n_mat = 2;
    int strip_max = max_strip_rows_for(w_pool_bytes, K, 2, StqPromptScratch::kStripRows);
    if (strip_max < 128) {
        n_mat = 1;
        strip_max = max_strip_rows_for(w_pool_bytes, K, 1, StqPromptScratch::kStripRows);
    }
    if (strip_max < 128) throw std::runtime_error("stq_prompt_mxfp8: gate/up weight strip pool too small");
    const bool fused = gate.rate_n == up.rate_n;
    const int F = (int) gate.rows;
    const size_t codes_max = align256((size_t) n_mat * (size_t) strip_max * (size_t) K);
    const size_t strip_bytes = codes_max + align256((size_t) n_mat * (size_t) strip_max * (size_t) (K >> 5));
    const size_t pool_step = align256(strip_bytes);
    const bool ping_pong = w_pool_bytes >= 2u * strip_bytes;
    if (ping_pong && (size_t) 2 * pool_step > w_pool_bytes)
        throw std::runtime_error("stq_prompt_mxfp8: ping-pong gate/up strip pool bounds");
    for (int si = 0, f0 = 0; f0 < F; f0 += strip_max, ++si) {
        const int strip = std::min(strip_max, F - f0);
        float* g_out = sc.u_gu;
        float* u_out = sc.u_gu + (size_t) M * (size_t) strip;
        uint8_t* slot_pool = ping_pong ? w_pool + (size_t) (si & 1) * pool_step : w_pool;
        uint8_t* w_codes = slot_pool;
        uint8_t* w_scales = slot_pool + codes_max;
        if (n_mat == 2) {
            if (fused) {
                launch_dequant(gate, &up, w_codes, w_scales, f0, strip, 0, 2, st);
            } else {
                // Untied rates: two dequantizations into disjoint strip halves, then one fused GEMM. The two
                // kernels write disjoint rows and run in stream order; the GEMM waits for the second.
                launch_dequant(gate, nullptr, w_codes, w_scales, f0, strip, 0, 2, st);
                launch_dequant(up, nullptr, w_codes, w_scales, f0, strip, 1, 2, st);
            }
            launch_mx_gemm(a_codes, a_scales, w_codes, w_scales, gate.svh, up.svh, sc.u_gu, strip, K, M, f0, strip, 2, 0, 2 * M, st);
        } else {
            launch_dequant(gate, nullptr, w_codes, w_scales, f0, strip, 0, 1, st);
            launch_mx_gemm(a_codes, a_scales, w_codes, w_scales, gate.svh, nullptr, g_out, strip, K, M, f0, strip, 1, 0, 2 * M, st);
            launch_dequant(up, nullptr, w_codes, w_scales, f0, strip, 0, 1, st);
            launch_mx_gemm(a_codes, a_scales, w_codes, w_scales, up.svh, nullptr, u_out, strip, K, M, f0, strip, 1, M, 2 * M, st);
        }
        bk::launch_pdl(stq_prompt_mxfp8_swiglu_strip_kernel, dim3((unsigned) (strip / kHad), (unsigned) M), dim3(kHad),
                       0, st, g_out, u_out, f0, strip, F, M, y_f32, act_h, down_suh, down_codes, down_scales);
        check_cuda_mx("stq_prompt_mxfp8_swiglu_strip");
    }
}

}  // namespace

void stq_prompt_mxfp8_prepare_device() { ensure_mxfp8_smem(); }

void stq_prompt_mxfp8_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int M,
                           const StqPromptScratch& sc, cudaStream_t st) {
    uint8_t* pool = reinterpret_cast<uint8_t*>(sc.hi_in);
    const size_t pool_bytes = (m.K > sc.max_e) ? sc.mlp_pool_bytes : sc.attn_pool_bytes;
    const size_t a_codes_b = align256((size_t) M * (size_t) m.K);
    const size_t a_scales_b = align256((size_t) M * (size_t) (m.K >> 5));
    if (a_codes_b + a_scales_b >= pool_bytes) throw std::runtime_error("stq_prompt_mxfp8_gemm: scratch pool too small");
    uint8_t* a_codes = pool;
    uint8_t* a_scales = pool + a_codes_b;
    uint8_t* w_pool = a_scales + a_scales_b;
    size_t w_pool_bytes = pool_bytes - (a_codes_b + a_scales_b);
    if (sc.spare_bytes > w_pool_bytes) w_pool = sc.spare, w_pool_bytes = sc.spare_bytes;
    bk::launch_pdl(stq_prompt_mxfp8_in_kernel, dim3((unsigned) (m.K / kHad), (unsigned) M), dim3(kHad), 0, st,
                   x, x_bf16, m.suh, m.suh, a_codes, a_scales, (int) m.K, M, 1);
    check_cuda_mx("stq_prompt_mxfp8_in");
    run_single_mxfp8_strips(m, a_codes, a_scales, w_pool, w_pool_bytes, y, ld_y, M, st);
}

void stq_prompt_mxfp8_swiglu(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16, float* y_f32,
                             uint16_t* act_h, int M, const StqPromptScratch& sc, cudaStream_t st) {
    uint8_t* pool = reinterpret_cast<uint8_t*>(sc.hi_in);
    const size_t pool_bytes = sc.mlp_pool_bytes;
    const size_t a_codes_b = align256(2u * (size_t) M * (size_t) gate.K);
    const size_t a_scales_b = align256(2u * (size_t) M * (size_t) (gate.K >> 5));
    if (a_codes_b + a_scales_b >= pool_bytes) throw std::runtime_error("stq_prompt_mxfp8_swiglu: scratch pool too small");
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
    if (act_total >= pool_bytes) throw std::runtime_error("stq_prompt_mxfp8_mlp: scratch pool too small");
    uint8_t* a_dn_codes = pool;
    uint8_t* a_dn_scales = a_dn_codes + a_dn_c;
    uint8_t* a_in_codes = a_dn_scales + a_dn_s;
    uint8_t* a_in_scales = a_in_codes + a_in_c;
    uint8_t* w_pool = a_in_scales + a_in_s;
    const size_t w_pool_bytes = pool_bytes - act_total;

    run_swiglu_mxfp8_impl(gate, up, x, x_bf16, norm_w, eps, M, nullptr, nullptr, down.suh, a_dn_codes, a_dn_scales,
                          a_in_codes, a_in_scales, w_pool, w_pool_bytes, sc, st);
    // After gate+up finishes, a_in_codes/a_in_scales are dead: down's strips take their memory too.
    run_single_mxfp8_strips(down, a_dn_codes, a_dn_scales, a_in_codes, w_pool_bytes + a_in_c + a_in_s, y, ld_y, M, st);
}

}  // namespace basalt::models::museglimmer::stq_detail
