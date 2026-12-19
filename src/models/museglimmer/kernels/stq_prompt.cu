// src/models/museglimmer/kernels/stq_prompt.cu - fused on-the-fly PAIR1 decode + row-invariant FP16 tensor-core GEMM
// for Muse Glimmer's prompt path (M = 1..kChunk).
// Every CTA computes a 64-row x 128-token output tile (8 warps, each owning 1 band-pair = 32 rows x 32 tokens = 2x4
// MMA groups: 8 HMMAs per 4 LDS.64 loads) by sweeping K blocks b = 0 .. K/128 - 1 in fixed ascending order (no split-K,
// no M-dependent algorithm choice, no SM-count dependence), guaranteeing bit-identical rows across M, chunk splits, and
// multi-GPU splits with zero weight dequantization buffer.
#include "basalt/models/museglimmer/stq_dense.hpp"
#include "stq_pair_common.cuh"

#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;
using namespace stq_detail;

void check_cuda(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}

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

__device__ __forceinline__ void rms_norm_f32_stage(unsigned bx, unsigned tx, const float* x, const float* w, float eps,
                                                   int width, float* out) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int tid = (int) tx, n = (width - tid + kNormThreads - 1) / kNormThreads;
    const float* xr = x + (size_t) bx * (size_t) width;
    float* yr = out + (size_t) bx * (size_t) width;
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

__global__ void __launch_bounds__(kNormThreads) stq_rms_norm_f32_kernel(const float* x, const float* w, float eps,
                                                                        int width, float* out) {
    rms_norm_f32_stage(blockIdx.x, threadIdx.x, x, w, eps, width, out);
}

// ---- Stage 1: prompt input Hadamard-128 + per-128-block FP16 scaling (coalesced K-block-major inv) -------------------

__device__ __forceinline__ void prompt_in_stage(unsigned bx, unsigned by, unsigned tx, float* sm, float* smax,
                                                const void* x, bool x_bf16, const uint16_t* suh0, const uint16_t* suh1,
                                                __half* hi, float* inv, int K, int M) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int nb = K / kHad;
    const int m = (int) bx / nb, b = (int) bx % nb;
    const int t = (int) by, i = b * kHad + (int) tx;
    const uint16_t* suh = m == 0 ? suh0 : suh1;
    const float xv = load_act(x, x_bf16, (size_t) t * (size_t) K + (size_t) i);
    const float sv = __half2float(__ushort_as_half(suh[i]));
    const float v = fwht128(xv * sv, sm, (int) tx);
    split128_hi_t(v, smax, hi, inv, m, t, M, K, b, tx);
}

__global__ void __launch_bounds__(kHad) stq_prompt_in_kernel(const void* x, bool x_bf16, const uint16_t* suh0,
                                                             const uint16_t* suh1, __half* hi, float* inv, int K,
                                                             int M) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    prompt_in_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, smax, x, x_bf16, suh0, suh1, hi, inv, K, M);
}

// ---- Stage 2: fused on-the-fly PAIR1 decode + row-invariant FP16 tensor-core GEMM (64 rows x 128 tokens/CTA) ---------
// 8 warps = 256 threads: warp_n = warp >> 2 (0..1, one 32-row band-pair per warp), warp_m = warp & 3 (0..3, 32 tokens =
// 4 MMA groups per warp). Each K-tile loads 4 uint2 activations (LDS.64) and feeds 8 HMMAs (both bands of the pair).
// Stage-0 weights preload via cp.async.cg before pdl_wait(); activations load after pdl_wait().

struct PromptGemmArgs {
    const uint32_t* w0;
    const uint32_t* w1;
    const __half* hi;
    const float* inv;
    float* out;
    int64_t ld_y;
    int K, M, row0, strip_rows, n, n_mat;
    uint32_t mult, mask0, mask1;
};

constexpr int kPromptWarps = 8;

template<int N>
__device__ __forceinline__ void prompt_gemm_static_stage(const PromptGemmArgs& a, unsigned bx, unsigned by, unsigned tx,
                                                         uint2 (*bsmem)[4][128][4], uint32_t (*wsmem)[2][256]) {
    constexpr int W = N >> 1;
    using LW = StaticPairWin<N>;
    const int tid = (int) tx, warp = tid >> 5, lane = tid & 31;
    const int warp_n = warp >> 2;   // 0..1 (band-pair within the 64-row CTA tile)
    const int warp_m = warp & 3;    // 0..3 (32-token quarter within the 128-token CTA tile)
    const int gid = lane >> 2, tig = lane & 3;
    const LW lw(lane);

    const int n_tiles = a.strip_rows / 64;
    const int m = (int) bx / n_tiles;
    const int block_n = (int) bx % n_tiles;
    const int block_m = (int) by;
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int pb_base = (a.row0 >> 5) + 2 * block_n;
    const uint32_t* wbase = (m == 0 ? a.w0 : a.w1);
    const int w_grp = tid < N ? 0 : 1;
    const int w_idx = tid < N ? tid : (tid - N);
    const bool w_active = tid < 2 * N;
    const uint32_t* pt_my = wbase + (size_t) (pb_base + w_grp) * (size_t) kt_n * (size_t) N;

    auto issue_w = [&](int stage, int hidx) {
        if (w_active) {
            const uint4* src_w = reinterpret_cast<const uint4*>(pt_my + (size_t) (4 * hidx) * (size_t) N);
            cp_async_cg_16(reinterpret_cast<uint4*>(wsmem[stage][w_grp]) + w_idx, src_w + w_idx);
        }
    };

    // Preload stage-0 static weights via cp.async.cg before pdl_wait() so weights overlap the producer kernel's tail.
    // Signal dependents only after the K-loop (before the epilogue store) so multi-wave GEMMs never lose SM slots to
    // waiting consumer CTAs during the final wave.
    if (nb > 0) issue_w(0, 0);
    bk::pdl_wait();

    const __half* hi_m = a.hi + (size_t) m * (size_t) a.M * (size_t) a.K;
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
                    const uint32_t* t0 = wcur + i * N;
                    const uint32_t* t1 = t0 + W;
                    uint32_t w0[LW::NW], af[4];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                    lw.frag(w0, af);
#pragma unroll
                    for (int g = 0; g < 4; ++g) mma16816(dh0[g], af, bv[g].x, bv[g].y);
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                    lw.frag(w0, af);
#pragma unroll
                    for (int g = 0; g < 4; ++g) mma16816(dh1[g], af, bv[g].x, bv[g].y);
                }
                __syncthreads();
                stage ^= 1;
            }
            const float* inv_b = a.inv + ((size_t) m * (size_t) nb + (size_t) b) * (size_t) a.M;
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

template<int N>
__global__ void __launch_bounds__(32 * kPromptWarps, 2) stq_prompt_gemm_static_kernel(PromptGemmArgs a) {
    alignas(16) __shared__ uint2 bsmem[2][4][128][4];   // 32 KiB
    alignas(16) __shared__ uint32_t wsmem[2][2][256];   // 4 KiB
    prompt_gemm_static_stage<N>(a, blockIdx.x, blockIdx.y, threadIdx.x, bsmem, wsmem);
}

template<int KIND>
__device__ __forceinline__ void prompt_gemm_dyn_stage(const PromptGemmArgs& a, unsigned bx, unsigned by, unsigned tx,
                                                      uint2 (*bsmem)[4][128][4], uint32_t (*wsmem)[2][256]) {
    using LW = DynPairWin<KIND>;
    const int tid = (int) tx, warp = tid >> 5, lane = tid & 31;
    const int warp_n = warp >> 2;
    const int warp_m = warp & 3;
    const int gid = lane >> 2, tig = lane & 3;
    const LW lw(lane, a.n);

    const int n_tiles = a.strip_rows / 64;
    const int m = (int) bx / n_tiles;
    const int block_n = (int) bx % n_tiles;
    const int block_m = (int) by;
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int W = a.n >> 1;
    const int pb_base = (a.row0 >> 5) + 2 * block_n;
    const uint32_t* wbase = (m == 0 ? a.w0 : a.w1);
    const int w_grp = tid < a.n ? 0 : 1;
    const int w_idx = tid < a.n ? tid : (tid - a.n);
    const bool w_active = tid < 2 * a.n;
    const uint32_t* pt_my = wbase + (size_t) (pb_base + w_grp) * (size_t) kt_n * (size_t) a.n;

    auto issue_w = [&](int stage, int hidx) {
        if (w_active) {
            const uint4* src_w = reinterpret_cast<const uint4*>(pt_my + (size_t) (4 * hidx) * (size_t) a.n);
            cp_async_cg_16(reinterpret_cast<uint4*>(wsmem[stage][w_grp]) + w_idx, src_w + w_idx);
        }
    };

    if (nb > 0) issue_w(0, 0);
    bk::pdl_wait();

    const __half* hi_m = a.hi + (size_t) m * (size_t) a.M * (size_t) a.K;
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
                    const uint32_t* t0 = wcur + i * a.n;
                    const uint32_t* t1 = t0 + W;
                    uint32_t w0[LW::NW], af[4];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                    lw.frag(w0, a.mult, a.mask0, a.mask1, af);
#pragma unroll
                    for (int g = 0; g < 4; ++g) mma16816(dh0[g], af, bv[g].x, bv[g].y);
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                    lw.frag(w0, a.mult, a.mask0, a.mask1, af);
#pragma unroll
                    for (int g = 0; g < 4; ++g) mma16816(dh1[g], af, bv[g].x, bv[g].y);
                }
                __syncthreads();
                stage ^= 1;
            }
            const float* inv_b = a.inv + ((size_t) m * (size_t) nb + (size_t) b) * (size_t) a.M;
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

template<int KIND>
__global__ void __launch_bounds__(32 * kPromptWarps, 2) stq_prompt_gemm_dyn_kernel(PromptGemmArgs a) {
    alignas(16) __shared__ uint2 bsmem[2][4][128][4];   // 32 KiB
    alignas(16) __shared__ uint32_t wsmem[2][2][256];   // 4 KiB
    prompt_gemm_dyn_stage<KIND>(a, blockIdx.x, blockIdx.y, threadIdx.x, bsmem, wsmem);
}

// ---- Stage 3: in-place output Hadamard-128 * svh, and stripped SwiGLU + fused down input transform -------------------

__device__ __forceinline__ void prompt_out_inplace_stage(unsigned bx, unsigned by, unsigned tx, float* sm,
                                                         float* y, const uint16_t* svh, int64_t ld_y) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) by, i = (int) bx * kHad + (int) tx;
    float* p = y + (size_t) t * (size_t) ld_y + (size_t) i;
    *p = fwht128(*p, sm, (int) tx) * __half2float(__ushort_as_half(svh[i]));
}

__global__ void __launch_bounds__(kHad) stq_prompt_out_inplace_kernel(float* y, const uint16_t* svh, int64_t ld_y) {
    __shared__ float sm[kHad];
    prompt_out_inplace_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, y, svh, ld_y);
}

__device__ __forceinline__ void prompt_swiglu_strip_stage(unsigned bx, unsigned by, unsigned tx, float* sm,
                                                          float* smax, const float* ug, const float* uu,
                                                          const uint16_t* svh_g, const uint16_t* svh_u, int row0,
                                                          int strip_rows, int total_rows, int M, float* y_f32,
                                                          uint16_t* act_h, const uint16_t* down_suh, __half* down_hi,
                                                          float* down_inv) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) by;
    const int r_local = (int) bx * kHad + (int) tx;
    const int r = row0 + r_local;
    const size_t idx_s = (size_t) t * (size_t) strip_rows + (size_t) r_local;
    const float gv = fwht128(ug[idx_s], sm, (int) tx) * __half2float(__ushort_as_half(svh_g[r]));
    const float uv = fwht128(uu[idx_s], sm, (int) tx) * __half2float(__ushort_as_half(svh_u[r]));
    const float h = (gv / (1.0f + expf(-gv))) * uv;
    if (y_f32) y_f32[(size_t) t * (size_t) total_rows + (size_t) r] = h;
    if (act_h) act_h[(size_t) t * (size_t) total_rows + (size_t) r] = __bfloat16_as_ushort(__float2bfloat16_rn(h));
    if (down_suh) {
        const float dv = fwht128(h * __half2float(__ushort_as_half(down_suh[r])), sm, (int) tx);
        split128_hi_t(dv, smax, down_hi, down_inv, 0, t, M, total_rows, (row0 / kHad) + (int) bx, tx);
    }
}

__global__ void __launch_bounds__(kHad) stq_prompt_swiglu_strip_kernel(const float* ug, const float* uu,
                                                                       const uint16_t* svh_g, const uint16_t* svh_u,
                                                                       int row0, int strip_rows, int total_rows, int M,
                                                                       float* y_f32, uint16_t* act_h,
                                                                       const uint16_t* down_suh, __half* down_hi,
                                                                       float* down_inv) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    prompt_swiglu_strip_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, smax, ug, uu, svh_g, svh_u, row0, strip_rows,
                              total_rows, M, y_f32, act_h, down_suh, down_hi, down_inv);
}

void validate_prompt_mat(const StqDenseMat& m, int M, const StqPromptScratch& sc) {
    if (!m.trellis || !m.suh || !m.svh) throw std::invalid_argument("stq_prompt: null matrix pointer");
    if (m.rows <= 0 || m.K <= 0 || m.rows % kHad != 0 || m.K % kHad != 0)
        throw std::invalid_argument("stq_prompt: shape not divisible by 128");
    if (m.rate_n < 24 || m.rate_n > 64 || (m.rate_n & 1))
        throw std::invalid_argument("stq_prompt: invalid PAIR1 rate_n");
    if (M < 1 || M > sc.max_rows) throw std::invalid_argument("stq_prompt: M outside 1..max_rows");
}

void launch_prompt_gemm(const PromptGemmArgs& a, cudaStream_t st) {
    const dim3 grd((unsigned) (a.n_mat * (a.strip_rows / 64)), (unsigned) ((a.M + 127) / 128));
    const dim3 blk(32 * kPromptWarps);
    switch (a.n) {
        case 40: bk::launch_pdl(stq_prompt_gemm_static_kernel<40>, grd, blk, 0, st, a); break;
        case 48: bk::launch_pdl(stq_prompt_gemm_static_kernel<48>, grd, blk, 0, st, a); break;
        case 56: bk::launch_pdl(stq_prompt_gemm_static_kernel<56>, grd, blk, 0, st, a); break;
        case 64: bk::launch_pdl(stq_prompt_gemm_static_kernel<64>, grd, blk, 0, st, a); break;
        default:
            if (a.n <= 42) bk::launch_pdl(stq_prompt_gemm_dyn_kernel<1>, grd, blk, 0, st, a);
            else bk::launch_pdl(stq_prompt_gemm_dyn_kernel<2>, grd, blk, 0, st, a);
            break;
    }
    check_cuda("stq_prompt_gemm");
}

PromptGemmArgs make_prompt_args(const StqDenseMat& m0, const StqDenseMat* m1, const __half* hi, const float* inv,
                                float* out, int64_t ld_y, int M, int row0, int strip_rows) {
    const PairRow pr = pair_row(m0.rate_n);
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
    a.n = m0.rate_n;
    a.n_mat = m1 ? 2 : 1;
    a.mult = pr.mult;
    a.mask0 = pr.mask0;
    a.mask1 = pair_mask1_rot3(pr);
    return a;
}

void run_swiglu_strips(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16, int M,
                       float* y_f32, uint16_t* act_h, const uint16_t* down_suh, __half* down_hi, float* down_inv,
                       const StqPromptScratch& sc, cudaStream_t st) {
    __half* hi_in = reinterpret_cast<__half*>(sc.hi_in);
    bk::launch_pdl(stq_prompt_in_kernel, dim3((unsigned) (2 * (gate.K / kHad)), (unsigned) M), dim3(kHad), 0, st, x,
                   x_bf16, gate.suh, up.suh, hi_in, sc.inv_in, (int) gate.K, M);
    check_cuda("stq_prompt_in_gu");
    const int F = (int) gate.rows;
    for (int f0 = 0; f0 < F; f0 += StqPromptScratch::kStripRows) {
        const int strip = std::min(StqPromptScratch::kStripRows, F - f0);
        float* ug = sc.u_gu;
        float* uu = sc.u_gu + (size_t) M * (size_t) strip;
        if (gate.rate_n == up.rate_n) {
            launch_prompt_gemm(make_prompt_args(gate, &up, hi_in, sc.inv_in, sc.u_gu, strip, M, f0, strip), st);
        } else {
            launch_prompt_gemm(make_prompt_args(gate, nullptr, hi_in, sc.inv_in, ug, strip, M, f0, strip), st);
            launch_prompt_gemm(make_prompt_args(up, nullptr, hi_in + (size_t) M * (size_t) gate.K,
                                                sc.inv_in + (size_t) M * (size_t) (gate.K / kHad), uu, strip, M, f0,
                                                strip),
                               st);
        }
        bk::launch_pdl(stq_prompt_swiglu_strip_kernel, dim3((unsigned) (strip / kHad), (unsigned) M), dim3(kHad), 0,
                       st, ug, uu, gate.svh, up.svh, f0, strip, F, M, y_f32, act_h, down_suh, down_hi, down_inv);
        check_cuda("stq_prompt_swiglu_strip");
    }
}

}  // namespace

void stq_rms_norm_f32(const float* x, const float* w, float eps, int rows, int width, float* out, void* stream) {
    if (rows <= 0) return;
    if (width <= 0 || width > kNormHeld * kNormThreads)
        throw std::invalid_argument("stq_rms_norm_f32: width outside 1..8192");
    bk::launch_pdl(stq_rms_norm_f32_kernel, dim3((unsigned) rows), dim3(kNormThreads), 0,
                   static_cast<cudaStream_t>(stream), x, w, eps, width, out);
    check_cuda("stq_rms_norm_f32");
}

void stq_prompt_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int M,
                     const StqPromptScratch& sc, void* stream) {
    if (M <= 0) return;
    validate_prompt_mat(m, M, sc);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool use_wide = m.K > sc.max_e;
    if (use_wide && m.K > sc.max_f) throw std::invalid_argument("stq_prompt_gemm: K exceeds scratch");
    __half* hi = reinterpret_cast<__half*>(use_wide ? sc.hi_down : sc.hi_in);
    float* inv = use_wide ? sc.inv_down : sc.inv_in;
    bk::launch_pdl(stq_prompt_in_kernel, dim3((unsigned) (m.K / kHad), (unsigned) M), dim3(kHad), 0, st, x, x_bf16,
                   m.suh, m.suh, hi, inv, (int) m.K, M);
    check_cuda("stq_prompt_in");
    launch_prompt_gemm(make_prompt_args(m, nullptr, hi, inv, y, ld_y, M, 0, (int) m.rows), st);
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
        throw std::invalid_argument("stq_prompt_swiglu: gate/up shape or scratch mismatch");
    run_swiglu_strips(gate, up, x, x_bf16, M, y_f32, act_h, nullptr, nullptr, nullptr, sc,
                      static_cast<cudaStream_t>(stream));
}

void stq_prompt_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x, bool x_bf16,
                    float* y, int64_t ld_y, int M, const StqPromptScratch& sc, void* stream) {
    if (M <= 0) return;
    validate_prompt_mat(gate, M, sc);
    validate_prompt_mat(up, M, sc);
    validate_prompt_mat(down, M, sc);
    if (gate.rows != up.rows || gate.K != up.K || down.K != gate.rows || gate.K > sc.max_e || down.K > sc.max_f)
        throw std::invalid_argument("stq_prompt_mlp: gate/up/down shape or scratch mismatch");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    __half* hi_down = reinterpret_cast<__half*>(sc.hi_down);
    run_swiglu_strips(gate, up, x, x_bf16, M, nullptr, nullptr, down.suh, hi_down, sc.inv_down, sc, st);
    launch_prompt_gemm(make_prompt_args(down, nullptr, hi_down, sc.inv_down, y, ld_y, M, 0, (int) down.rows), st);
    bk::launch_pdl(stq_prompt_out_inplace_kernel, dim3((unsigned) (down.rows / kHad), (unsigned) M), dim3(kHad), 0, st,
                   y, down.svh, ld_y);
    check_cuda("stq_prompt_down_out");
}

}  // namespace basalt::models::museglimmer
