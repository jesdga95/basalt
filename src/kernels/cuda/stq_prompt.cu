// src/kernels/cuda/stq_prompt.cu - dense STQ-Trellis (PAIR1) prompt path (M = 1..kChunk):
//   - Default prompt mode Mxfp8All: block-scaled MXFP8 (mxf8f6f4) for both Attention and MLP;
//     Hybrid (FP16 Attention + MXFP8 MLP) and Fp16 (FP16->FP32 reference) are retained for parity tests.
//   - Fused FP32 RMS norm + gate/up Hadamard-128 + FP16 block scaling (Fp16 path).
//   - Row-invariant across M, chunk splits, and multi-GPU splits with zero persistent weight dequantization buffer.
#include "basalt/kernels/stq_dense.hpp"
#include "stq_prompt_internal.cuh"

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/throw.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>

namespace basalt::kernels {
namespace {

namespace bk = basalt::kernels;
using namespace stq_detail;

void check_cuda(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("%s: %s", what, cudaGetErrorString(e));
}

std::atomic<int> g_prompt_mode{static_cast<int>(StqPromptMode::Mxfp8All)};

// ---- FP32 RMS norm (same 1024-thread reduction order as glue.cu's ffn_end) -------------------------------------------

constexpr int kNormThreads = 1024;
constexpr int kNormHeld = 8;

__device__ __forceinline__ float block_sum_1024(float v) {
    __shared__ float part[kNormThreads / 32];
    __shared__ float total;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < kNormThreads / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

__global__ void __launch_bounds__(kNormThreads) stq_rms_norm_f32_kernel(const float* x, const float* w, float eps,
                                                                        int width, float* out) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int tid = (int) threadIdx.x, n = (width - tid + kNormThreads - 1) / kNormThreads;
    const float* xr = x + (size_t) blockIdx.x * (size_t) width;
    float* yr = out + (size_t) blockIdx.x * (size_t) width;
    float xv[kNormHeld], wv[kNormHeld];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kNormHeld; ++j) {
        wv[j] = j < n ? w[tid + j * kNormThreads] : 0.f;
        xv[j] = j < n ? xr[tid + j * kNormThreads] : 0.f;
        if (j < n) ss += xv[j] * xv[j];
    }
    const float inv = 1.0f / sqrtf(block_sum_1024(ss) / (float) width + eps);
#pragma unroll
    for (int j = 0; j < kNormHeld; ++j)
        if (j < n) yr[tid + j * kNormThreads] = xv[j] * inv * wv[j];
}

// ---- Stage 1: prompt input Hadamard-128 + per-128-block FP16 scaling (coalesced K-block-major inv) -------------------

__global__ void __launch_bounds__(kHad) stq_prompt_in_kernel(const void* x, bool x_bf16, const uint16_t* suh0,
                                                             const uint16_t* suh1, const uint16_t* suh2,
                                                             const uint16_t* suh3, int n_slots, __half* hi, float* inv,
                                                             int K, int M) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int nb = K / kHad;
    const int m = (int) blockIdx.x / nb, b = (int) blockIdx.x % nb;
    const int t = (int) blockIdx.y, i128 = (int) threadIdx.x;
    const int i = b * kHad + i128;
    const uint16_t* sa[4] = {suh0, suh1, suh2, suh3};
    const uint16_t* suh = sa[m < n_slots ? m : n_slots - 1];
    const float xv = load_act(x, x_bf16, (size_t) t * (size_t) K + (size_t) i);
    const float sv = __half2float(__ushort_as_half(suh[i]));
    const float v = fwht128(xv * sv, sm, i128);
    split128_hi_t(v, smax, hi, inv, m, t, M, K, b, (unsigned) i128);
}

// Fused FP32 RMS norm + gate/up input Hadamard-128 + FP16 block scaling (Fp16 mode Stage-3 fusion).
__global__ void __launch_bounds__(kNormThreads) stq_prompt_norm_fp16_in_kernel(
    const float* x, const float* norm_w, float eps, const uint16_t* suh0, const uint16_t* suh1,
    const uint16_t* suh2, const uint16_t* suh3, int n_slots, __half* hi, float* inv, int K, int M) {
    __shared__ float sm[8][kHad];
    __shared__ float smax[8][4];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int grp = tid >> 7, i128 = tid & 127;
    const int nb = K / kHad;
    const int n_iter = (nb + 7) >> 3;
    const float* xr = x + (size_t) t * (size_t) K;
    float xv[kNormHeld];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kNormHeld; ++j) {
        const int blk = j * 8 + grp;
        if (blk < nb) {
            const float v = xr[(size_t) blk * kHad + (size_t) i128];
            xv[j] = v;
            ss += v * v;
        } else {
            xv[j] = 0.f;
        }
    }
    const float inv_rms = 1.0f / sqrtf(block_sum_1024(ss) / (float) K + eps);
    const uint16_t* sa[4] = {suh0, suh1, suh2, suh3};
    const int n_sl = n_slots;
    for (int j = 0; j < n_iter; ++j) {
        const int blk = j * 8 + grp;
        const bool live = blk < nb;
        const int idx = live ? (blk * kHad + i128) : 0;
        const float xn = live ? (xv[j] * inv_rms * norm_w[idx]) : 0.f;
        for (int m = 0; m < n_sl; ++m) {
            const uint16_t* suh = sa[m];
            const float sv = live ? __half2float(__ushort_as_half(suh[idx])) : 0.f;
            const float vh = fwht128(xn * sv, sm[grp], i128);
            const int w = i128 >> 5, lane = i128 & 31;
            float mx = fabsf(vh);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            if (lane == 0) smax[grp][w] = mx;
            __syncthreads();
            if (live) {
                const float amax = fmaxf(fmaxf(smax[grp][0], smax[grp][1]), fmaxf(smax[grp][2], smax[grp][3]));
                const bool nz = amax >= 0x1p-100f;
                const int ex = nz ? (int) ((__float_as_uint(amax) >> 23) & 0xff) - 126 : 0;
                const float s = nz ? __uint_as_float((uint32_t) (127 + 6 - ex) << 23) : 0.f;
                const size_t row = (size_t) m * (size_t) M + (size_t) t;
                hi[row * (size_t) K + (size_t) blk * kHad + frag_pos(i128)] = __float2half_rn(vh * s);
                if (i128 == 0) {
                    inv[((size_t) m * (size_t) nb + (size_t) blk) * (size_t) M + (size_t) t] =
                        nz ? __uint_as_float((uint32_t) (127 + ex - 6) << 23) : 0.f;
                }
            }
            __syncthreads();
        }
    }
}

// ---- Stage 2: fused on-the-fly PAIR1 decode + row-invariant FP16 tensor-core GEMM (64 rows x 128 tokens/CTA) ---------
// ACC_F16 = false: FP16->FP32 exact block accum; ACC_F16 = true: FP16->FP16 per-128-K-block partial accum
// folded into FP32 outer accum (overflow-proof because split128_hi_t scales amax <= 64).

struct PromptGemmArgs {
    const uint32_t* w0;
    const uint32_t* w1;
    const __half* hi;
    const float* inv;
    float* out;
    int64_t ld_y;
    int K, M, row0, strip_rows, n, n_mat;
    uint32_t mult, mask0, mask1;
    // Each matrix's codeword mask (0xFFFF for W16, 0x3FFFF for W18): a dual's two matrices may differ in window.
    uint32_t cw_mask, cw_mask1;
    int cb;        ///< 0: PAIR1; 1: EXL3 mul1 (n is then rate_words = 8 k2)
    int n_slots;   ///< activation slots: 1, or n_parts (4 for attn_qgkv)
    int part_end[4];
};

/// Prompt output-row activation slot (part index when n_slots > 1; the caller uses matrix index m when n_slots == 1).
__device__ __forceinline__ int prompt_slot_of(const PromptGemmArgs& a, int row) {
    if (a.n_slots <= 1) return 0;
    for (int i = 0; i < a.n_slots; ++i)
        if (a.part_end[i] > row) return i;
    return a.n_slots - 1;
}

constexpr int kPromptWarps = 8;

template<int N>
struct StaticPromptPolicy {
    using LW = StaticPairWin<N>;
    static __device__ __forceinline__ LW make(int lane, int) { return LW(lane); }
    static __device__ __forceinline__ int rate_n(const PromptGemmArgs&) { return N; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PairParams& pp,
                                                uint32_t (&af)[4]) {
        lw.frag(w, pp.cw_mask, af);
    }
};

template<int KIND>
struct DynPromptPolicy {
    using LW = DynPairWin<KIND>;
    static __device__ __forceinline__ LW make(int lane, int n) { return LW(lane, n); }
    static __device__ __forceinline__ int rate_n(const PromptGemmArgs& a) { return a.n; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PairParams& pp,
                                                uint32_t (&af)[4]) {
        lw.frag(w, pp.mult, pp.mask0, pp.mask1, pp.cw_mask, af);
    }
};

// Dense EXL3 mul1 codebook policy (KIND 1/2/3 by k2 = a.n / 8), no PAIR1 params.
template<int KIND>
struct Mul1PromptPolicy {
    using LW = Mul1Win<KIND>;
    static __device__ __forceinline__ LW make(int lane, int n) { return LW(lane, n / 8); }
    static __device__ __forceinline__ int rate_n(const PromptGemmArgs& a) { return a.n; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PairParams&,
                                                uint32_t (&af)[4]) {
        mul1_frag<KIND>(lw, w, lw.k2, af);
    }
};

template<class Policy, bool ACC_F16>
__device__ __forceinline__ void prompt_gemm_stage(const PromptGemmArgs& a, unsigned bx, unsigned by, unsigned tx,
                                                  uint2 (*bsmem)[4][128][4], uint32_t (*wsmem)[2][384]) {
    using LW = typename Policy::LW;
    const int n = Policy::rate_n(a);
    const int W = n >> 1;
    const int tid = (int) tx, warp = tid >> 5, lane = tid & 31;
    const int warp_n = warp >> 2;   // 0..1 (band-pair within the 64-row CTA tile)
    const int warp_m = warp & 3;    // 0..3 (32-token quarter within the 128-token CTA tile)
    const int gid = lane >> 2, tig = lane & 3;
    const LW lw = Policy::make(lane, n);

    const int n_tiles = a.strip_rows / 64;
    const int m = (int) bx / n_tiles;
    const PairParams pp{a.mult, a.mask0, a.mask1, (m == 0) ? a.cw_mask : a.cw_mask1};
    const int block_n = (int) bx % n_tiles;
    const int block_m = (int) by;
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int pb_base = (a.row0 >> 5) + 2 * block_n;
    const uint32_t* wbase = (m == 0 ? a.w0 : a.w1);
    const int w_grp = tid < n ? 0 : 1;
    const int w_idx = tid < n ? tid : (tid - n);
    const bool w_active = tid < 2 * n;
    const uint32_t* pt_my = wbase + (size_t) (pb_base + w_grp) * (size_t) kt_n * (size_t) n;

    auto issue_w = [&](int stage, int hidx) {
        if (w_active) {
            const uint4* src_w = reinterpret_cast<const uint4*>(pt_my + (size_t) (4 * hidx) * (size_t) n);
            cp_async_cg_16(reinterpret_cast<uint4*>(wsmem[stage][w_grp]) + w_idx, src_w + w_idx);
        }
    };

    // Preload stage-0 static weights via cp.async.cg before pdl_wait(); signal dependents only after the K-loop.
    if (nb > 0) issue_w(0, 0);
    bk::pdl_wait();

    const int xs = a.n_slots > 1 ? prompt_slot_of(a, a.row0 + 64 * block_n) : m;
    const __half* hi_m = a.hi + (size_t) xs * (size_t) a.M * (size_t) a.K;
    const int load_tok_local = tid >> 1;
    const int load_half = tid & 1;
    const int load_tok_global = min(128 * block_m + load_tok_local, a.M - 1);
    const __half* load_hi_row = hi_m + (size_t) load_tok_global * (size_t) a.K;

    auto issue_b = [&](int stage, int hidx) {
        const uint4* src_b = reinterpret_cast<const uint4*>(load_hi_row + (size_t) (64 * hidx)) + load_half;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint4* dst_b = reinterpret_cast<uint4*>(bsmem[stage][i][load_tok_local]) + load_half;
            cp_async_cg_16(dst_b, src_b + 2 * i);
        }
    };

    float rh0[4][4] = {};
    float rh1[4][4] = {};
    const int tok_base = 128 * block_m + 32 * warp_m;

    if (nb > 0) {
        issue_b(0, 0);
        cp_async_commit();
        int stage = 0;
#pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            if constexpr (ACC_F16) {
                uint32_t dh0[4][2] = {};
                uint32_t dh1[4][2] = {};
#pragma unroll 1
                for (int half = 0; half < 2; ++half) {
                    const bool has_next = (half == 0) || (b + 1 < nb);
                    if (has_next) {
                        issue_b(stage ^ 1, 2 * b + half + 1);
                        issue_w(stage ^ 1, 2 * b + half + 1);
                        cp_async_commit();
                    }
                    if (has_next) cp_async_wait<1>();
                    else cp_async_wait<0>();
                    __syncthreads();
                    const uint32_t* wcur = wsmem[stage][warp_n];
#pragma unroll 1
                    for (int i = 0; i < 4; ++i) {
                        uint2 bv[4];
#pragma unroll
                        for (int g = 0; g < 4; ++g) bv[g] = bsmem[stage][i][32 * warp_m + 8 * g + gid][tig];
                        const uint32_t* t0 = wcur + i * n;
                        const uint32_t* t1 = t0 + W;
                        uint32_t w0[LW::NW], af[4];
                        lw.load(t0, w0);
                        Policy::frag(lw, w0, pp, af);
#pragma unroll
                        for (int g = 0; g < 4; ++g) mma16816_f16(dh0[g], af, bv[g].x, bv[g].y);
                        lw.load(t1, w0);
                        Policy::frag(lw, w0, pp, af);
#pragma unroll
                        for (int g = 0; g < 4; ++g) mma16816_f16(dh1[g], af, bv[g].x, bv[g].y);
                    }
                    __syncthreads();
                    stage ^= 1;
                }
                const float* inv_b = a.inv + ((size_t) xs * (size_t) nb + (size_t) b) * (size_t) a.M;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int c0 = min(tok_base + 8 * g + 2 * tig, a.M - 1);
                    const int c1 = min(tok_base + 8 * g + 2 * tig + 1, a.M - 1);
                    const float s0 = __ldg(inv_b + c0);
                    const float s1 = __ldg(inv_b + c1);
                    const float2 p0a = __half22float2(*reinterpret_cast<const __half2*>(&dh0[g][0]));
                    const float2 p0b = __half22float2(*reinterpret_cast<const __half2*>(&dh0[g][1]));
                    const float2 p1a = __half22float2(*reinterpret_cast<const __half2*>(&dh1[g][0]));
                    const float2 p1b = __half22float2(*reinterpret_cast<const __half2*>(&dh1[g][1]));
                    rh0[g][0] = fmaf(p0a.x, s0, rh0[g][0]);
                    rh0[g][1] = fmaf(p0a.y, s1, rh0[g][1]);
                    rh0[g][2] = fmaf(p0b.x, s0, rh0[g][2]);
                    rh0[g][3] = fmaf(p0b.y, s1, rh0[g][3]);
                    rh1[g][0] = fmaf(p1a.x, s0, rh1[g][0]);
                    rh1[g][1] = fmaf(p1a.y, s1, rh1[g][1]);
                    rh1[g][2] = fmaf(p1b.x, s0, rh1[g][2]);
                    rh1[g][3] = fmaf(p1b.y, s1, rh1[g][3]);
                }
            } else {
                float dh0[4][4] = {};
                float dh1[4][4] = {};
#pragma unroll 1
                for (int half = 0; half < 2; ++half) {
                    const bool has_next = (half == 0) || (b + 1 < nb);
                    if (has_next) {
                        issue_b(stage ^ 1, 2 * b + half + 1);
                        issue_w(stage ^ 1, 2 * b + half + 1);
                        cp_async_commit();
                    }
                    if (has_next) cp_async_wait<1>();
                    else cp_async_wait<0>();
                    __syncthreads();
                    const uint32_t* wcur = wsmem[stage][warp_n];
#pragma unroll 1
                    for (int i = 0; i < 4; ++i) {
                        uint2 bv[4];
#pragma unroll
                        for (int g = 0; g < 4; ++g) bv[g] = bsmem[stage][i][32 * warp_m + 8 * g + gid][tig];
                        const uint32_t* t0 = wcur + i * n;
                        const uint32_t* t1 = t0 + W;
                        uint32_t w0[LW::NW], af[4];
                        lw.load(t0, w0);
                        Policy::frag(lw, w0, pp, af);
#pragma unroll
                        for (int g = 0; g < 4; ++g) mma16816(dh0[g], af, bv[g].x, bv[g].y);
                        lw.load(t1, w0);
                        Policy::frag(lw, w0, pp, af);
#pragma unroll
                        for (int g = 0; g < 4; ++g) mma16816(dh1[g], af, bv[g].x, bv[g].y);
                    }
                    __syncthreads();
                    stage ^= 1;
                }
                const float* inv_b = a.inv + ((size_t) xs * (size_t) nb + (size_t) b) * (size_t) a.M;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int c0 = min(tok_base + 8 * g + 2 * tig, a.M - 1);
                    const int c1 = min(tok_base + 8 * g + 2 * tig + 1, a.M - 1);
                    const float s0 = __ldg(inv_b + c0);
                    const float s1 = __ldg(inv_b + c1);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float sc = (j & 1) ? s1 : s0;
                        rh0[g][j] = fmaf(dh0[g][j], sc, rh0[g][j]);
                        rh1[g][j] = fmaf(dh1[g][j], sc, rh1[g][j]);
                    }
                }
            }
        }
    }

    bk::pdl_launch_dependents();
    float* om = a.out + (size_t) m * (size_t) a.M * (size_t) a.ld_y;
    const int r0_0 = 64 * block_n + 32 * warp_n + gid;
    const int r1_0 = r0_0 + 8;
    const int r0_1 = r0_0 + 16;
    const int r1_1 = r0_1 + 8;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int c0 = tok_base + 8 * g + 2 * tig;
        const int c1 = c0 + 1;
        if (c0 < a.M) {
            om[(size_t) c0 * (size_t) a.ld_y + r0_0] = rh0[g][0];
            om[(size_t) c0 * (size_t) a.ld_y + r1_0] = rh0[g][2];
            om[(size_t) c0 * (size_t) a.ld_y + r0_1] = rh1[g][0];
            om[(size_t) c0 * (size_t) a.ld_y + r1_1] = rh1[g][2];
        }
        if (c1 < a.M) {
            om[(size_t) c1 * (size_t) a.ld_y + r0_0] = rh0[g][1];
            om[(size_t) c1 * (size_t) a.ld_y + r1_0] = rh0[g][3];
            om[(size_t) c1 * (size_t) a.ld_y + r0_1] = rh1[g][1];
            om[(size_t) c1 * (size_t) a.ld_y + r1_1] = rh1[g][3];
        }
    }
}

template<class Policy, bool ACC_F16>
__global__ void __launch_bounds__(32 * kPromptWarps, 2) stq_prompt_gemm_kernel(PromptGemmArgs a) {
    alignas(16) __shared__ uint2 bsmem[2][4][128][4];   // 32 KiB
    alignas(16) __shared__ uint32_t wsmem[2][2][384];   // 6 KiB (mul1 n up to 96 words)
    prompt_gemm_stage<Policy, ACC_F16>(a, blockIdx.x, blockIdx.y, threadIdx.x, bsmem, wsmem);
}

// ---- Stage 3: in-place output Hadamard-128 * svh, and stripped SwiGLU + fused down input transform -------------------

__global__ void __launch_bounds__(kHad) stq_prompt_out_inplace_kernel(float* y, const uint16_t* svh, int64_t ld_y) {
    __shared__ float sm[kHad];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.y, i = (int) blockIdx.x * kHad + (int) threadIdx.x;
    float* p = y + (size_t) t * (size_t) ld_y + (size_t) i;
    *p = fwht128(*p, sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh[i]));
}

__global__ void __launch_bounds__(kHad) stq_prompt_swiglu_strip_kernel(const float* ug, const float* uu,
                                                                       const uint16_t* svh_g, const uint16_t* svh_u,
                                                                       int row0, int strip_rows, int total_rows, int M,
                                                                       float* y_f32, uint16_t* act_h,
                                                                       const uint16_t* down_suh, __half* down_hi,
                                                                       float* down_inv) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.y;
    const int r_local = (int) blockIdx.x * kHad + (int) threadIdx.x;
    const int r = row0 + r_local;
    const size_t idx_s = (size_t) t * (size_t) strip_rows + (size_t) r_local;
    const float gv = fwht128(ug[idx_s], sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh_g[r]));
    const float uv = fwht128(uu[idx_s], sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh_u[r]));
    const float h = (gv / (1.0f + expf(-gv))) * uv;
    if (y_f32) y_f32[(size_t) t * (size_t) total_rows + (size_t) r] = h;
    if (act_h) act_h[(size_t) t * (size_t) total_rows + (size_t) r] = __bfloat16_as_ushort(__float2bfloat16_rn(h));
    if (down_suh) {
        const float dv = fwht128(h * __half2float(__ushort_as_half(down_suh[r])), sm, (int) threadIdx.x);
        split128_hi_t(dv, smax, down_hi, down_inv, 0, t, M, total_rows, (row0 / kHad) + (int) blockIdx.x, threadIdx.x);
    }
}

void validate_prompt_mat(const StqDenseMat& m, int M, const StqPromptScratch& sc) {
    if (!m.trellis || !m.suh || !m.svh) basalt::throw_invalid("stq_prompt: null matrix pointer");
    if (m.rows <= 0 || m.K <= 0 || m.rows % kHad != 0 || m.K % kHad != 0)
        basalt::throw_invalid("stq_prompt: shape not divisible by 128");
    if (m.k2 != 0) {
        if (!basalt::kernels::cpu::dense_exl3_supported(basalt::kernels::cpu::kDenseExl3TypeBase + m.k2))
            basalt::throw_invalid("stq_prompt: invalid EXL3 k2");
    } else {
        if (m.rate_n < 24 || m.rate_n > 64 || (m.rate_n & 1))
            basalt::throw_invalid("stq_prompt: invalid PAIR1 rate_n");
        if (m.window != 16 && m.window != 18) basalt::throw_invalid("stq_prompt: window must be 16 or 18");
        if (m.window == 18 && (m.rate_n < 44 || m.rate_n > 64))
            basalt::throw_invalid("stq_prompt: W18 rate_n outside 44..64");
    }
    if (m.rate_words() > 96) basalt::throw_invalid("stq_prompt: rate width exceeds 96 words (staging buffers hold 4*96)");
    if (m.n_parts != 1 && m.n_parts != 4) basalt::throw_invalid("stq_prompt: n_parts must be 1 or 4");
    if (m.n_parts > 1) {
        for (int i = 0; i < m.n_parts; ++i) {
            if (!m.suh_parts[i]) basalt::throw_invalid("stq_prompt: null suh part pointer");
            if (i + 1 < m.n_parts && (m.part_end[i] % 256 != 0 || m.part_end[i] <= (i ? m.part_end[i - 1] : 0)))
                basalt::throw_invalid("stq_prompt: part_end not increasing multiples of 256 (TMA tile rows)");
        }
        if (m.part_end[m.n_parts - 1] != m.rows) basalt::throw_invalid("stq_prompt: last part_end != rows");
    } else if (m.part_end[0] != 0 && m.part_end[0] != m.rows) {
        basalt::throw_invalid("stq_prompt: part_end[0] != rows");
    }
    if (M < 1 || M > sc.max_rows) basalt::throw_invalid("stq_prompt: M outside 1..max_rows");
}

/// The up-to-4 suh pointers a prompt call stages, and its activation slot count (n_parts for a single n_parts=4 matrix).
void prompt_suh_ptrs(const StqDenseMat& m, const uint16_t* (&out)[4], int& n_slots) {
    out[0] = out[1] = out[2] = out[3] = nullptr;
    if (m.n_parts > 1) {
        n_slots = m.n_parts;
        for (int i = 0; i < m.n_parts && i < 4; ++i) out[i] = m.suh_parts[i];
    } else {
        n_slots = 1;
        out[0] = m.suh;
    }
}

template<bool ACC_F16>
void launch_prompt_gemm_t(const PromptGemmArgs& a, cudaStream_t st) {
    const dim3 grd((unsigned) (a.n_mat * (a.strip_rows / 64)), (unsigned) ((a.M + 127) / 128));
    const dim3 blk(32 * kPromptWarps);
    if (a.cb) {
        switch (mul1_kind(a.n / 8)) {   // a.n is rate_words = 8 k2; mul1_kind takes k2
            case 1: bk::launch_pdl(stq_prompt_gemm_kernel<Mul1PromptPolicy<1>, ACC_F16>, grd, blk, 0, st, a); break;
            case 2: bk::launch_pdl(stq_prompt_gemm_kernel<Mul1PromptPolicy<2>, ACC_F16>, grd, blk, 0, st, a); break;
            default: bk::launch_pdl(stq_prompt_gemm_kernel<Mul1PromptPolicy<3>, ACC_F16>, grd, blk, 0, st, a); break;
        }
        check_cuda("stq_prompt_gemm");
        return;
    }
    switch (a.n) {
        case 40: bk::launch_pdl(stq_prompt_gemm_kernel<StaticPromptPolicy<40>, ACC_F16>, grd, blk, 0, st, a); break;
        case 48: bk::launch_pdl(stq_prompt_gemm_kernel<StaticPromptPolicy<48>, ACC_F16>, grd, blk, 0, st, a); break;
        case 56: bk::launch_pdl(stq_prompt_gemm_kernel<StaticPromptPolicy<56>, ACC_F16>, grd, blk, 0, st, a); break;
        case 64: bk::launch_pdl(stq_prompt_gemm_kernel<StaticPromptPolicy<64>, ACC_F16>, grd, blk, 0, st, a); break;
        default:
            if (a.n <= 42) bk::launch_pdl(stq_prompt_gemm_kernel<DynPromptPolicy<1>, ACC_F16>, grd, blk, 0, st, a);
            else bk::launch_pdl(stq_prompt_gemm_kernel<DynPromptPolicy<2>, ACC_F16>, grd, blk, 0, st, a);
            break;
    }
    check_cuda("stq_prompt_gemm");
}

PromptGemmArgs make_prompt_args(const StqDenseMat& m0, const StqDenseMat* m1, const __half* hi, const float* inv,
                                float* out, int64_t ld_y, int M, int row0, int strip_rows) {
    PromptGemmArgs a{};
    a.w0 = reinterpret_cast<const uint32_t*>(m0.trellis);
    a.w1 = m1 ? reinterpret_cast<const uint32_t*>(m1->trellis) : nullptr;
    a.hi = hi;
    a.inv = inv;
    a.out = out;
    a.ld_y = ld_y;
    a.K = (int) m0.K;
    a.M = M;
    a.row0 = row0;
    a.strip_rows = strip_rows;
    a.cb = m0.k2 ? 1 : 0;
    a.n = m0.rate_words();
    a.n_mat = m1 ? 2 : 1;
    a.n_slots = m1 ? 1 : (m0.n_parts > 1 ? m0.n_parts : 1);
    for (int i = 0; i < 4; ++i) a.part_end[i] = (m0.n_parts > 1) ? m0.part_end[i] : (i == 0 ? (int) m0.rows : 0);
    if (a.cb == 0) {
        const PairRow pr = pair_row(m0.rate_n);
        a.mult = pr.mult;
        a.mask0 = pr.mask0;
        a.mask1 = pair_mask1_rot3(pr);
    }
    a.cw_mask = pair_cw_mask(m0.window);
    a.cw_mask1 = pair_cw_mask(m1 ? m1->window : m0.window);
    return a;
}

void run_swiglu_strips_fp16(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16,
                            const float* norm_w, float eps, int M, float* y_f32, uint16_t* act_h,
                            const uint16_t* down_suh, __half* down_hi, float* down_inv,
                            const StqPromptScratch& sc, cudaStream_t st) {
    __half* hi_in = reinterpret_cast<__half*>(sc.hi_in);
    if (norm_w) {
        bk::launch_pdl(stq_prompt_norm_fp16_in_kernel, dim3((unsigned) M), dim3(kNormThreads), 0, st,
                       static_cast<const float*>(x), norm_w, eps, gate.suh, up.suh, nullptr, nullptr, 2, hi_in,
                       sc.inv_in, (int) gate.K, M);
        check_cuda("stq_prompt_norm_fp16_in");
    } else {
        bk::launch_pdl(stq_prompt_in_kernel, dim3((unsigned) (2 * (gate.K / kHad)), (unsigned) M), dim3(kHad), 0, st,
                       x, x_bf16, gate.suh, up.suh, nullptr, nullptr, 2, hi_in, sc.inv_in, (int) gate.K, M);
        check_cuda("stq_prompt_in_gu");
    }
    const int F = (int) gate.rows;
    for (int f0 = 0; f0 < F; f0 += StqPromptScratch::kStripRows) {
        const int strip = std::min(StqPromptScratch::kStripRows, F - f0);
        float* ug = sc.u_gu;
        float* uu = sc.u_gu + (size_t) M * (size_t) strip;
        if (gate.k2 == up.k2 && (gate.k2 > 0 || gate.rate_n == up.rate_n)) {
            launch_prompt_gemm_t<false>(make_prompt_args(gate, &up, hi_in, sc.inv_in, sc.u_gu, strip, M, f0, strip), st);
        } else {
            launch_prompt_gemm_t<false>(make_prompt_args(gate, nullptr, hi_in, sc.inv_in, ug, strip, M, f0, strip), st);
            launch_prompt_gemm_t<false>(make_prompt_args(up, nullptr, hi_in + (size_t) M * (size_t) gate.K,
                                                         sc.inv_in + (size_t) M * (size_t) (gate.K / kHad), uu, strip, M,
                                                         f0, strip),
                                        st);
        }
        bk::launch_pdl(stq_prompt_swiglu_strip_kernel, dim3((unsigned) (strip / kHad), (unsigned) M), dim3(kHad), 0,
                       st, ug, uu, gate.svh, up.svh, f0, strip, F, M, y_f32, act_h, down_suh, down_hi, down_inv);
        check_cuda("stq_prompt_swiglu_strip");
    }
}

}  // namespace

StqPromptMode stq_prompt_mode() {
    return static_cast<StqPromptMode>(g_prompt_mode.load(std::memory_order_acquire));
}

void stq_set_prompt_mode(StqPromptMode mode) { g_prompt_mode.store((int) mode, std::memory_order_release); }

void stq_rms_norm_f32(const float* x, const float* w, float eps, int rows, int width, float* out, void* stream) {
    if (rows <= 0) return;
    if (width <= 0 || width > kNormHeld * kNormThreads)
        basalt::throw_invalid("stq_rms_norm_f32: width outside 1..8192");
    bk::launch_pdl(stq_rms_norm_f32_kernel, dim3((unsigned) rows), dim3(kNormThreads), 0,
                   static_cast<cudaStream_t>(stream), x, w, eps, width, out);
    check_cuda("stq_rms_norm_f32");
}

void stq_prompt_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int M,
                     const StqPromptScratch& sc, void* stream) {
    if (M <= 0) return;
    validate_prompt_mat(m, M, sc);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const StqPromptMode mode = stq_prompt_mode();
    if (mode == StqPromptMode::Mxfp8All) {
        stq_prompt_mxfp8_gemm(m, x, x_bf16, y, ld_y, M, sc, st);
        return;
    }
    const bool use_wide = m.K > sc.max_e;
    if (use_wide && m.K > sc.max_f) basalt::throw_invalid("stq_prompt_gemm: K exceeds scratch");
    const uint16_t* sh[4];
    int nsl = 1;
    prompt_suh_ptrs(m, sh, nsl);
    if (use_wide && m.n_parts > 1) basalt::throw_invalid("stq_prompt_gemm: n_parts > 1 needs the attention pool");
    __half* hi = reinterpret_cast<__half*>(use_wide ? sc.hi_down : sc.hi_in);
    float* inv = use_wide ? sc.inv_down : sc.inv_in;
    bk::launch_pdl(stq_prompt_in_kernel, dim3((unsigned) (nsl * (m.K / kHad)), (unsigned) M), dim3(kHad), 0, st, x,
                   x_bf16, sh[0], sh[1], sh[2], sh[3], nsl, hi, inv, (int) m.K, M);
    check_cuda("stq_prompt_in");
    const PromptGemmArgs args = make_prompt_args(m, nullptr, hi, inv, y, ld_y, M, 0, (int) m.rows);
    if (mode == StqPromptMode::Hybrid) launch_prompt_gemm_t<true>(args, st);
    else launch_prompt_gemm_t<false>(args, st);
    bk::launch_pdl(stq_prompt_out_inplace_kernel, dim3((unsigned) (m.rows / kHad), (unsigned) M), dim3(kHad), 0, st, y,
                   m.svh, ld_y);
    check_cuda("stq_prompt_out_inplace");
}

void stq_prompt_swiglu(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16, float* y_f32,
                       uint16_t* act_h, int M, const StqPromptScratch& sc, void* stream) {
    if (M <= 0) return;
    validate_prompt_mat(gate, M, sc);
    validate_prompt_mat(up, M, sc);
    if (gate.rows != up.rows || gate.K != up.K || gate.K > sc.max_e)
        basalt::throw_invalid("stq_prompt_swiglu: gate/up shape or scratch mismatch");
    if (gate.n_parts != 1 || up.n_parts != 1)
        basalt::throw_invalid("stq_prompt_swiglu: gate/up must have n_parts == 1");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (stq_prompt_mode() != StqPromptMode::Fp16) {
        stq_prompt_mxfp8_swiglu(gate, up, x, x_bf16, y_f32, act_h, M, sc, st);
        return;
    }
    run_swiglu_strips_fp16(gate, up, x, x_bf16, nullptr, 0.f, M, y_f32, act_h, nullptr, nullptr, nullptr, sc, st);
}

void stq_prompt_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x, bool x_bf16,
                    float* y, int64_t ld_y, int M, const StqPromptScratch& sc, void* stream) {
    if (M <= 0) return;
    validate_prompt_mat(gate, M, sc);
    validate_prompt_mat(up, M, sc);
    validate_prompt_mat(down, M, sc);
    if (gate.rows != up.rows || gate.K != up.K || down.K != gate.rows || gate.K > sc.max_e || down.K > sc.max_f)
        basalt::throw_invalid("stq_prompt_mlp: gate/up/down shape or scratch mismatch");
    if (gate.n_parts != 1 || up.n_parts != 1 || down.n_parts != 1)
        basalt::throw_invalid("stq_prompt_mlp: gate/up/down must have n_parts == 1");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (stq_prompt_mode() != StqPromptMode::Fp16) {
        stq_prompt_mxfp8_mlp(gate, up, down, x, x_bf16, nullptr, 0.f, y, ld_y, M, sc, st);
        return;
    }
    __half* hi_down = reinterpret_cast<__half*>(sc.hi_down);
    run_swiglu_strips_fp16(gate, up, x, x_bf16, nullptr, 0.f, M, nullptr, nullptr, down.suh, hi_down, sc.inv_down, sc, st);
    launch_prompt_gemm_t<false>(make_prompt_args(down, nullptr, hi_down, sc.inv_down, y, ld_y, M, 0, (int) down.rows), st);
    bk::launch_pdl(stq_prompt_out_inplace_kernel, dim3((unsigned) (down.rows / kHad), (unsigned) M), dim3(kHad), 0, st,
                   y, down.svh, ld_y);
    check_cuda("stq_prompt_down_out");
}

void stq_prompt_norm_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const float* x,
                         const float* norm_w, float eps, float* y, int64_t ld_y, int M, const StqPromptScratch& sc,
                         void* stream) {
    if (M <= 0) return;
    validate_prompt_mat(gate, M, sc);
    validate_prompt_mat(up, M, sc);
    validate_prompt_mat(down, M, sc);
    if (gate.rows != up.rows || gate.K != up.K || down.K != gate.rows || gate.K > sc.max_e || down.K > sc.max_f ||
        gate.K > kNormHeld * kNormThreads)
        basalt::throw_invalid("stq_prompt_norm_mlp: shape or scratch mismatch");
    if (gate.n_parts != 1 || up.n_parts != 1 || down.n_parts != 1)
        basalt::throw_invalid("stq_prompt_norm_mlp: gate/up/down must have n_parts == 1");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (stq_prompt_mode() != StqPromptMode::Fp16) {
        stq_prompt_mxfp8_mlp(gate, up, down, x, false, norm_w, eps, y, ld_y, M, sc, st);
        return;
    }
    __half* hi_down = reinterpret_cast<__half*>(sc.hi_down);
    run_swiglu_strips_fp16(gate, up, x, false, norm_w, eps, M, nullptr, nullptr, down.suh, hi_down, sc.inv_down, sc, st);
    launch_prompt_gemm_t<false>(make_prompt_args(down, nullptr, hi_down, sc.inv_down, y, ld_y, M, 0, (int) down.rows), st);
    bk::launch_pdl(stq_prompt_out_inplace_kernel, dim3((unsigned) (down.rows / kHad), (unsigned) M), dim3(kHad), 0, st,
                   y, down.svh, ld_y);
    check_cuda("stq_prompt_norm_down_out");
}

}  // namespace basalt::kernels
