// src/models/mistral5/kernels/gdp_scan_tc.cu - 2-Stage Chunk-16 BF16 Tensor-Core WY DeltaProduct prompt scan.
//
// Chunked BF16 WY reformulation for N=3 Householder steps/token, K=128, V=64, C=16 tokens/chunk (M=48 steps/chunk):
//   Stage A (parallel across all (head, chunk) blocks):
//     - Loads Q[16][128], K[48][128], ab[16][4] from `conv`/`ab`, converts Q/K -> XOR-swizzled BF16.
//     - Log-domain cumulative decays gamma_t = sum_{u<=t} log(g_u) with exact zero-count tracking.
//     - Computes KK^T (48x48) and QK^T (16x48) via BF16 mma.m16n8k16 + ldmatrix.
//     - Computes the full 48x48 unit lower-triangular inverse T^{-1} via:
//         * FP32 16-step forward substitution on the 3 diagonal 16x16 blocks.
//         * Block Schur off-diagonal assembly: B10 = -L1 T10 L0, B21 = -L2 T21 L1, B20 = L2 P2 + B21 P0.
//     - Pre-folds T_s = diag(eg_end) * T^{-1} and Q_tilde = M_QK * T^{-1}.
//     - Writes PackedPre (21264 B/chunk: Q_b, K_b, 6 lower-triangular 16x16 blocks of T_s, Q_tilde, eg, beta, g_end)
//       using 128-bit coalesced stores, saving 1648 B/chunk (-40.5 MB HBM traffic/layer vs full 48x48 Tinv + eg_end).
//   Stage B (recurrent over chunks, 4 CTAs/head => 48 CTAs for 12 heads):
//     - Double-buffered hybrid producer (TMA bulk_copy PackedPre + cp.async.cg V).
//     - Holds FP32 S[16][128] in registers across 8 consumer warps (exact match to mma.m16n8k16 A-layout, 0 shuffles).
//     - Bank-conflict-free Ut[16][56] and w_all[4][8][16][24], software-pipelined S update, float2 output stores.
//     - S enters the MMAs as one BF16 term (its rounding residual is not split off).
//     - SM120 invariant: fence.proxy.async.shared::cta + __syncwarp() before every mbar_arrive(empty).
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/throw.hpp"
#include "models/mistral5/gdp_tc_plan.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;

void check_tc(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("mistral5 %s: %s", what, cudaGetErrorString(e));
}

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su32(b)), "r"(n) : "memory");
#else
    (void) b; (void) n;
#endif
}
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su32(b)), "r"(bytes) : "memory");
#else
    (void) b; (void) bytes;
#endif
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su32(b)) : "memory");
#else
    (void) b;
#endif
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t done = 0;
    while (!done)
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, 0x989680; selp.u32 %0, 1, 0, p; }"
                     : "=r"(done)
                     : "r"(su32(b)), "r"(parity)
                     : "memory");
#else
    (void) b; (void) parity;
#endif
}
__device__ __forceinline__ void bulk_copy(void* dst, const void* src, uint32_t bytes, uint64_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(su32(dst)),
                 "l"(src), "r"(bytes), "r"(su32(b))
                 : "memory");
#else
    (void) dst; (void) src; (void) bytes; (void) b;
#endif
}
__device__ __forceinline__ void cp_async16_cg(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(su32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_noinc(uint64_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(su32(b)) : "memory");
#else
    (void) b;
#endif
}

__device__ __forceinline__ void consumer_sync() { asm volatile("bar.sync 1, 256;" ::: "memory"); }

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void mma_bf16(float d[4], const uint32_t a[4], const uint32_t b[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void ldsm_x4(uint32_t r[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(su32(p)));
}
__device__ __forceinline__ void ldsm_x2(uint32_t r[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(su32(p)));
}
__device__ __forceinline__ void ldsm_x2_trans(uint32_t r[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(su32(p)));
}

__device__ __forceinline__ int swz_bf16(int row, int col) { return col ^ ((row & 7) << 3); }

constexpr int kTcC = 16;          // tokens per chunk
constexpr int kTcN = 3;           // Householder steps per token
constexpr int kTcM = kTcC * kTcN; // 48 steps per chunk
constexpr int kTcVTile = 16;      // V rows per CTA (4 CTAs/head => 48 CTAs for 12 heads)
constexpr int kTcCWarps = 8;      // consumer warps (each owns 16 K-cols of S)
constexpr int kTcStages = 2;      // double-buffered Stage B input stages
constexpr int kUtLd = 56;         // 112 B: 16B-aligned and 8-row bank-conflict-free for ldmatrix
constexpr int kWallLd = 24;       // 48 B: 8B-aligned and bank-conflict-free reduction reads

// Per-(head, chunk) packed record: Q_b, K_b, 6 lower-triangular 16x16 blocks of T_s (drops 3 zero upper blocks
// and already-folded eg_end), Q_tilde, eg, beta, g_end. 21264 B (vs 22912 B full 48x48 layout).
struct alignas(16) PackedPre {
    __nv_bfloat16 Q[kTcC][kGdpK];     // 4096 B (XOR-swizzled)
    __nv_bfloat16 K[kTcM][kGdpK];     // 12288 B (XOR-swizzled)
    __nv_bfloat16 Tinv[6][16][16];    // 3072 B (L0, B10, L1, B20, B21, L2)
    __nv_bfloat16 QK[kTcC][kTcM];     // 1536 B (Q_tilde = M_QK * T^{-1})
    float eg[kTcC];                   // 64 B
    float beta[kTcM];                 // 192 B
    float g_end;                      // 4 B
    float pad[3];                     // 12 B
};                                    // Total: 21264 B per (head, chunk)
static_assert(sizeof(PackedPre) == 21264 && sizeof(PackedPre) % 16 == 0, "PackedPre must be 16B aligned");
static_assert(sizeof(PackedPre) == kGdpTcRecordBytes, "PackedPre must match kGdpTcRecordBytes");
static_assert(kTcC == kGdpTcChunkRows && kTcN == kGdpTcN, "TC chunk constants must match gdp_tc_plan.hpp");

// ---- Stage A: Embarrassingly parallel over all (head, chunk) blocks ------------------------------------------------
struct StageASmem {
    alignas(16) __nv_bfloat16 Q[kTcC][kGdpK];  // 4096 B (swizzled)
    alignas(16) __nv_bfloat16 K[kTcM][kGdpK];  // 12288 B (swizzled)
    alignas(16) __nv_bfloat16 T[kTcM][kTcM];   // 4608 B (starts -T, becomes full T^{-1})
    alignas(16) __nv_bfloat16 T2[3][16][16];   // 1536 B (inversion scratch)
    alignas(16) __nv_bfloat16 QK[kTcC][kTcM];  // 1536 B
    alignas(16) float dmat[kTcC][kTcC];        // 1024 B
    float gam[kTcC], eg[kTcC], eg_end[kTcC];   // 192 B
    float beta[kTcM];                          // 192 B
    int zcnt[kTcC];                            // 64 B
    float g_end;                               // 4 B
};                                             // Total: ~25.5 KiB (3 CTAs/SM!)

template <bool DirectAb>
__global__ void __launch_bounds__(256)
gdp_scan_tc_stage_a_kernel(const float* __restrict__ conv, int64_t ld, const float* __restrict__ ab, int64_t ld_ab,
                           int rows, int heads, int n_chunks, PackedPre* __restrict__ pre) {
    __shared__ StageASmem sm;
    bk::pdl_wait();
    const int tid = threadIdx.x;
    const int lane = tid & 31, wl = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int idx = (int) blockIdx.x;
    const int ci = idx / heads, h = idx % heads;
    const int r0 = ci * kTcC;
    const int bn = min(kTcC, rows - r0);
    const int qc = heads * kGdpK;
    const int ab_rec_off = heads * (1 + kTcN) + h * 16;

    // 1. Load Q[16][128] and K[48][128] directly from global -> convert to swizzled BF16 in SMEM.
    {
        const int rr = tid >> 4, cc = (tid & 15) << 3;
        uint4 qv = make_uint4(0, 0, 0, 0);
        if (rr < bn) {
            const float* src = conv + (size_t) (r0 + rr) * ld + (size_t) h * kGdpK + cc;
            const float4 f0 = *reinterpret_cast<const float4*>(src);
            const float4 f1 = *reinterpret_cast<const float4*>(src + 4);
            qv = make_uint4(pack_bf16x2(f0.x, f0.y), pack_bf16x2(f0.z, f0.w),
                            pack_bf16x2(f1.x, f1.y), pack_bf16x2(f1.z, f1.w));
        }
        *reinterpret_cast<uint4*>(&sm.Q[rr][swz_bf16(rr, cc)]) = qv;
#pragma unroll
        for (int b = 0; b < 3; ++b) {
            const int p = b * 16 + rr;
            const int tok = p / kTcN, j = p % kTcN;
            uint4 kv = make_uint4(0, 0, 0, 0);
            if (tok < bn) {
                const float* src = conv + (size_t) (r0 + tok) * ld + qc + ((size_t) h * kTcN + j) * kGdpK + cc;
                const float4 f0 = *reinterpret_cast<const float4*>(src);
                const float4 f1 = *reinterpret_cast<const float4*>(src + 4);
                kv = make_uint4(pack_bf16x2(f0.x, f0.y), pack_bf16x2(f0.z, f0.w),
                                pack_bf16x2(f1.x, f1.y), pack_bf16x2(f1.z, f1.w));
            }
            *reinterpret_cast<uint4*>(&sm.K[p][swz_bf16(p, cc)]) = kv;
        }
    }
    // 2. Parallel log-domain cumulative decays + betas.
    if (wl == 0 && lane < kTcC) {
        float gv = 1.0f, b0 = 0.f, b1 = 0.f, b2 = 0.f;
        if (lane < bn) {
            if constexpr (DirectAb) {
                const float* abr = ab + (size_t) (r0 + lane) * ld_ab;
                gv = abr[h];
                b0 = abr[heads + h * kTcN + 0];
                b1 = abr[heads + h * kTcN + 1];
                b2 = abr[heads + h * kTcN + 2];
            } else {
                const float4 abf = *reinterpret_cast<const float4*>(ab + (size_t) (r0 + lane) * ld_ab + ab_rec_off);
                gv = abf.x; b0 = abf.y; b1 = abf.z; b2 = abf.w;
            }
        }
        const bool pos_g = (gv > 1e-30f);
        float lg = pos_g ? __logf(gv) : 0.f;
        int zc = pos_g ? 0 : 1;
#pragma unroll
        for (int off = 1; off < kTcC; off <<= 1) {
            const float pl = __shfl_up_sync(0x0000ffffu, lg, off);
            const int pz = __shfl_up_sync(0x0000ffffu, zc, off);
            if (lane >= off) { lg += pl; zc += pz; }
        }
        const float g_last = __shfl_sync(0x0000ffffu, lg, kTcC - 1);
        const int z_last = __shfl_sync(0x0000ffffu, zc, kTcC - 1);
        sm.gam[lane] = lg;
        sm.zcnt[lane] = zc;
        sm.eg[lane] = (zc == 0) ? __expf(lg) : 0.f;
        sm.eg_end[lane] = (z_last == zc) ? __expf(g_last - lg) : 0.f;
        sm.beta[lane * kTcN + 0] = b0;
        sm.beta[lane * kTcN + 1] = b1;
        sm.beta[lane * kTcN + 2] = b2;
        if (lane == kTcC - 1) sm.g_end = (z_last == 0) ? __expf(g_last) : 0.f;
    }
    __syncthreads();
    {
        const int rr = tid >> 4, ss = tid & 15;
        sm.dmat[rr][ss] = (ss <= rr && sm.zcnt[rr] == sm.zcnt[ss]) ? __expf(sm.gam[rr] - sm.gam[ss]) : 0.f;
    }
    // Clear upper triangle of T (diagonal blocks cleared in do_kk; only 3 strict upper-right 16x16 blocks needed).
    if (tid < 96) {
        const int blk = tid >> 5, rem = tid & 31;
        const int rb = (blk == 2) ? 16 : 0;
        const int cb = (blk == 0) ? 16 : 32;
        const int rr = rb + (rem >> 1), cc = cb + (rem & 1) * 8;
        *reinterpret_cast<uint4*>(&sm.T[rr][cc]) = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    // 3. Lower-triangular KK^T (6 tiles of 16x16) + QK^T (3 tiles of 16x16) across 8 warps.
    auto do_kk = [&](int m0, int n0) {
        float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
        const int ar = m0 + (lane & 15), br = n0 + (lane & 7);
#pragma unroll
        for (int k0 = 0; k0 < kGdpK; k0 += 16) {
            uint32_t a[4], b0[2], b1[2];
            ldsm_x4(a, &sm.K[ar][swz_bf16(ar, k0 + ((lane >> 4) << 3))]);
            const int bc = k0 + (((lane >> 3) & 1) << 3);
            ldsm_x2(b0, &sm.K[br][swz_bf16(br, bc)]);
            ldsm_x2(b1, &sm.K[br + 8][swz_bf16(br + 8, bc)]);
            mma_bf16(d0, a, b0);
            mma_bf16(d1, a, b1);
        }
        const int r0_ = m0 + g, r1_ = m0 + g + 8;
        const int tr0 = r0_ / kTcN, tr1 = r1_ / kTcN;
        const float b0_ = sm.beta[r0_], b1_ = sm.beta[r1_];
        const int c00 = n0 + 2 * t, c01 = c00 + 1, c10 = c00 + 8, c11 = c00 + 9;
        sm.T[r0_][c00] = __float2bfloat16_rn((c00 < r0_) ? (-b0_ * sm.dmat[tr0][c00 / kTcN] * d0[0]) : 0.f);
        sm.T[r0_][c01] = __float2bfloat16_rn((c01 < r0_) ? (-b0_ * sm.dmat[tr0][c01 / kTcN] * d0[1]) : 0.f);
        sm.T[r1_][c00] = __float2bfloat16_rn((c00 < r1_) ? (-b1_ * sm.dmat[tr1][c00 / kTcN] * d0[2]) : 0.f);
        sm.T[r1_][c01] = __float2bfloat16_rn((c01 < r1_) ? (-b1_ * sm.dmat[tr1][c01 / kTcN] * d0[3]) : 0.f);
        sm.T[r0_][c10] = __float2bfloat16_rn((c10 < r0_) ? (-b0_ * sm.dmat[tr0][c10 / kTcN] * d1[0]) : 0.f);
        sm.T[r0_][c11] = __float2bfloat16_rn((c11 < r0_) ? (-b0_ * sm.dmat[tr0][c11 / kTcN] * d1[1]) : 0.f);
        sm.T[r1_][c10] = __float2bfloat16_rn((c10 < r1_) ? (-b1_ * sm.dmat[tr1][c10 / kTcN] * d1[2]) : 0.f);
        sm.T[r1_][c11] = __float2bfloat16_rn((c11 < r1_) ? (-b1_ * sm.dmat[tr1][c11 / kTcN] * d1[3]) : 0.f);
    };
    auto do_qk = [&](int n0) {
        float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
        const int ar = lane & 15, br = n0 + (lane & 7);
#pragma unroll
        for (int k0 = 0; k0 < kGdpK; k0 += 16) {
            uint32_t a[4], b0[2], b1[2];
            ldsm_x4(a, &sm.Q[ar][swz_bf16(ar, k0 + ((lane >> 4) << 3))]);
            const int bc = k0 + (((lane >> 3) & 1) << 3);
            ldsm_x2(b0, &sm.K[br][swz_bf16(br, bc)]);
            ldsm_x2(b1, &sm.K[br + 8][swz_bf16(br + 8, bc)]);
            mma_bf16(d0, a, b0);
            mma_bf16(d1, a, b1);
        }
        const int c00 = n0 + 2 * t, c01 = c00 + 1, c10 = c00 + 8, c11 = c00 + 9;
        sm.QK[g][c00]     = __float2bfloat16_rn((c00 < (g + 1) * kTcN) ? (sm.dmat[g][c00 / kTcN] * d0[0]) : 0.f);
        sm.QK[g][c01]     = __float2bfloat16_rn((c01 < (g + 1) * kTcN) ? (sm.dmat[g][c01 / kTcN] * d0[1]) : 0.f);
        sm.QK[g + 8][c00] = __float2bfloat16_rn((c00 < (g + 9) * kTcN) ? (sm.dmat[g + 8][c00 / kTcN] * d0[2]) : 0.f);
        sm.QK[g + 8][c01] = __float2bfloat16_rn((c01 < (g + 9) * kTcN) ? (sm.dmat[g + 8][c01 / kTcN] * d0[3]) : 0.f);
        sm.QK[g][c10]     = __float2bfloat16_rn((c10 < (g + 1) * kTcN) ? (sm.dmat[g][c10 / kTcN] * d1[0]) : 0.f);
        sm.QK[g][c11]     = __float2bfloat16_rn((c11 < (g + 1) * kTcN) ? (sm.dmat[g][c11 / kTcN] * d1[1]) : 0.f);
        sm.QK[g + 8][c10] = __float2bfloat16_rn((c10 < (g + 9) * kTcN) ? (sm.dmat[g + 8][c10 / kTcN] * d1[2]) : 0.f);
        sm.QK[g + 8][c11] = __float2bfloat16_rn((c11 < (g + 9) * kTcN) ? (sm.dmat[g + 8][c11 / kTcN] * d1[3]) : 0.f);
    };
    switch (wl) {
        case 0: do_kk(0, 0);   break;
        case 1: do_kk(16, 0);  break;
        case 2: do_kk(16, 16); break;
        case 3: do_kk(32, 0);  break;
        case 4: do_kk(32, 16); break;
        case 5: do_kk(32, 32); break;
        case 6: do_qk(0); do_qk(16); break;
        case 7: do_qk(32); break;
    }
    __syncthreads();

    // 4. Invert the 3 diagonal 16x16 blocks of T = I - N in parallel via exact FP32 forward substitution.
    auto mm16x8 = [&](const __nv_bfloat16* A, int ldA, const __nv_bfloat16* B, int ldB, int half, float d[4]) {
        uint32_t a[4], b[2];
        ldsm_x4(a, A + (lane & 15) * ldA + ((lane >> 4) << 3));
        ldsm_x2_trans(b, B + (lane & 15) * ldB + half);
        mma_bf16(d, a, b);
    };
    auto st16x8 = [&](__nv_bfloat16* dst, int ld, int half, const float d[4]) {
        *reinterpret_cast<__nv_bfloat162*>(dst + g * ld + half + 2 * t) = __floats2bfloat162_rn(d[0], d[1]);
        *reinterpret_cast<__nv_bfloat162*>(dst + (g + 8) * ld + half + 2 * t) = __floats2bfloat162_rn(d[2], d[3]);
    };
    if (wl < 3 && lane < 16) {
        const int b0 = wl * 16;
        const int c = lane;
        float Lcol[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) Lcol[r] = (r == c) ? 1.0f : 0.0f;
        for (int r = c + 1; r < 16; ++r) {
            float s = 0.0f;
            for (int m = c; m < r; ++m) s += __bfloat162float(sm.T[b0 + r][b0 + m]) * Lcol[m];
            Lcol[r] = s;
        }
        __syncwarp(0x0000ffffu);
#pragma unroll
        for (int r = 0; r < 16; ++r) sm.T[b0 + r][b0 + c] = __float2bfloat16_rn(Lcol[r]);
    }
    __syncthreads();

    // 5. Block Schur assembly of exact full 48x48 unit lower-triangular inverse T^{-1}.
    if (wl < 6) {
        const int blk = wl >> 1, half = (wl & 1) * 8;
        const int rb = (blk == 0) ? 16 : 32;
        const int cb = (blk == 1) ? 16 : 0;
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        mm16x8(&sm.T[rb][cb], kTcM, &sm.T[cb][cb], kTcM, half, d);
        st16x8(&sm.T2[blk][0][0], 16, half, d);
    }
    __syncthreads();
    if (wl < 4) {
        const int blk = wl >> 1, half = (wl & 1) * 8;
        const int rb = (blk == 0) ? 16 : 32;
        const int cb = (blk == 0) ? 0 : 16;
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        mm16x8(&sm.T[rb][rb], kTcM, &sm.T2[blk][0][0], 16, half, d);
        st16x8(&sm.T[rb][cb], kTcM, half, d);
    }
    __syncthreads();
    if (wl < 2) {
        const int half = (wl & 1) * 8;
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        mm16x8(&sm.T[32][32], kTcM, &sm.T2[2][0][0], 16, half, d);
        mm16x8(&sm.T[32][16], kTcM, &sm.T2[0][0][0], 16, half, d);
        st16x8(&sm.T[32][0], kTcM, half, d);
    }
    __syncthreads();

    // 6. Pre-fold into T_s = diag(eg_end) * T^{-1} and Q_tilde = M_QK * T^{-1}.
    {
        __nv_bfloat16* Qtmp = &sm.T2[0][0][0];
        if (wl < 6) {
            const int blk = wl >> 1, half = (wl & 1) * 8;
            const int cb = blk * 16;
            float d[4] = {0.f, 0.f, 0.f, 0.f};
            for (int kb = cb; kb < kTcM; kb += 16)
                mm16x8(&sm.QK[0][kb], kTcM, &sm.T[kb][cb], kTcM, half, d);
            st16x8(Qtmp + cb, kTcM, half, d);
        }
        __syncthreads();
        for (int i = tid; i < kTcC * kTcM; i += 256)
            (&sm.QK[0][0])[i] = Qtmp[i];
        for (int i = tid; i < kTcM * kTcM; i += 256) {
            const int r = i / kTcM, c = i % kTcM;
            if (c <= r)
                sm.T[r][c] = __float2bfloat16_rn(__bfloat162float(sm.T[r][c]) * sm.eg_end[r / kTcN]);
        }
    }
    __syncthreads();

    // 7. Write PackedPre (packing the 6 lower-triangular 16x16 blocks of T_s) via 128-bit coalesced stores.
    PackedPre& dst = pre[(size_t) h * n_chunks + ci];
    {
        uint4* dq = reinterpret_cast<uint4*>(dst.Q);
        const uint4* sq = reinterpret_cast<const uint4*>(sm.Q);
        for (int i = tid; i < (kTcC * kGdpK) / 8; i += 256) dq[i] = sq[i];
        uint4* dk = reinterpret_cast<uint4*>(dst.K);
        const uint4* sk = reinterpret_cast<const uint4*>(sm.K);
        for (int i = tid; i < (kTcM * kGdpK) / 8; i += 256) dk[i] = sk[i];
        if (tid < 6 * 32) {
            const int blk = tid >> 5, rem = tid & 31;
            const int rblk = (blk == 0) ? 0 : (blk <= 2 ? 16 : 32);
            const int cblk = (blk == 0 || blk == 1 || blk == 3) ? 0 : ((blk == 2 || blk == 4) ? 16 : 32);
            const int rr = rem >> 1, cc = (rem & 1) * 8;
            *reinterpret_cast<uint4*>(&dst.Tinv[blk][rr][cc]) =
                *reinterpret_cast<const uint4*>(&sm.T[rblk + rr][cblk + cc]);
        }
        uint4* dqk = reinterpret_cast<uint4*>(dst.QK);
        const uint4* sqk = reinterpret_cast<const uint4*>(sm.QK);
        for (int i = tid; i < (kTcC * kTcM) / 8; i += 256) dqk[i] = sqk[i];
        if (tid < kTcC) dst.eg[tid] = sm.eg[tid];
        if (tid < kTcM) dst.beta[tid] = sm.beta[tid];
        if (tid == 0) dst.g_end = sm.g_end;
    }
}

// ---- Stage B: Recurrent across chunks (ZERO KK^T, QK^T, inv, cvt inside loop!) -------------------------------------
struct StageBStage {
    PackedPre pre;                           // 21264 B
    alignas(16) float V[kTcM][kTcVTile];     // 3072 B
};                                           // Total: 24336 B (double-buffered = 48672 B)

struct StageBWork {
    alignas(16) __nv_bfloat16 w_all[4][kTcCWarps][16][kWallLd]; // 24576 B (bank-conflict-free)
    alignas(16) __nv_bfloat16 Rb[kTcM][kTcVTile];               // 1536 B
    alignas(16) __nv_bfloat16 Ut[kTcVTile][kUtLd];              // 1792 B (bank-conflict-free)
    alignas(16) float sq[kTcC][kTcVTile];                       // 1024 B
};                                                              // Total: 28928 B

struct StageBSmem {
    alignas(16) StageBStage stg[kTcStages]; // 48672 B
    alignas(16) uint64_t full[kTcStages];   // 16 B
    alignas(16) uint64_t empty[kTcStages];  // 16 B
    alignas(16) StageBWork wk;              // 28928 B
};                                          // Total: 77632 B (75.8 KiB <= 101376 B SM120 limit)

__device__ __forceinline__ void stage_b_compute_chunk(StageBStage& in, StageBWork& wk, float (&s0)[4], float (&s1)[4],
                                                      float* __restrict__ out, int h, int v0, int heads, int r0, int bn,
                                                      int tid, int lane, int wl, int g, int t, int kw0, float qscale) {
    auto mm16x8 = [&](const __nv_bfloat16* A, int ldA, const __nv_bfloat16* B, int ldB, int half, float d[4]) {
        uint32_t a[4], b[2];
        ldsm_x4(a, A + (lane & 15) * ldA + ((lane >> 4) << 3));
        ldsm_x2_trans(b, B + (lane & 15) * ldB + half);
        mma_bf16(d, a, b);
    };

    if (bn < kTcC) {
        for (int r = bn; r < kTcC; ++r)
            for (int j = 0; j < kTcN; ++j)
                if (tid < kTcVTile) in.V[r * kTcN + j][tid] = 0.f;
        consumer_sync();
    }

    // 1. SQ^T + all 3 SK^T blocks from FP32 S[16][16] (zero shuffles) -> single reduction barrier.
    uint32_t s_hi[4];
    s_hi[0] = pack_bf16x2(s0[0], s0[1]);
    s_hi[1] = pack_bf16x2(s0[2], s0[3]);
    s_hi[2] = pack_bf16x2(s1[0], s1[1]);
    s_hi[3] = pack_bf16x2(s1[2], s1[3]);
    auto store_wall = [&](int slot, const float d0[4], const float d1[4]) {
        *reinterpret_cast<__nv_bfloat162*>(&wk.w_all[slot][wl][g][2 * t]) = __floats2bfloat162_rn(d0[0], d0[1]);
        *reinterpret_cast<__nv_bfloat162*>(&wk.w_all[slot][wl][g + 8][2 * t]) = __floats2bfloat162_rn(d0[2], d0[3]);
        *reinterpret_cast<__nv_bfloat162*>(&wk.w_all[slot][wl][g][8 + 2 * t]) = __floats2bfloat162_rn(d1[0], d1[1]);
        *reinterpret_cast<__nv_bfloat162*>(&wk.w_all[slot][wl][g + 8][8 + 2 * t]) = __floats2bfloat162_rn(d1[2], d1[3]);
    };
    const int br = lane & 7, bc = kw0 + (((lane >> 3) & 1) << 3);
    {
        uint32_t b0[2], b1[2];
        auto run_one = [&](int slot, const __nv_bfloat16* mat, int r_off) {
            float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
            ldsm_x2(b0, mat + (r_off + br) * kGdpK + swz_bf16(r_off + br, bc));
            ldsm_x2(b1, mat + (r_off + br + 8) * kGdpK + swz_bf16(r_off + br + 8, bc));
            mma_bf16(d0, s_hi, b0);
            mma_bf16(d1, s_hi, b1);
            store_wall(slot, d0, d1);
        };
        run_one(0, &in.pre.Q[0][0], 0);
        run_one(1, &in.pre.K[0][0], 0);
        run_one(2, &in.pre.K[0][0], 16);
        run_one(3, &in.pre.K[0][0], 32);
    }
    consumer_sync();
    {
        const int cube = tid >> 6;
        const int ctid = tid & 63;
        const int cvr = ctid >> 2;
        const int ct4 = (ctid & 3) << 2;
        float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int w = 0; w < kTcCWarps; ++w) {
            const uint2 v = *reinterpret_cast<const uint2*>(&wk.w_all[cube][w][cvr][ct4]);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
            sum.x += f0.x; sum.y += f0.y; sum.z += f1.x; sum.w += f1.y;
        }
        if (cube == 0) {
            wk.sq[ct4 + 0][cvr] = in.pre.eg[ct4 + 0] * sum.x;
            wk.sq[ct4 + 1][cvr] = in.pre.eg[ct4 + 1] * sum.y;
            wk.sq[ct4 + 2][cvr] = in.pre.eg[ct4 + 2] * sum.z;
            wk.sq[ct4 + 3][cvr] = in.pre.eg[ct4 + 3] * sum.w;
        } else {
            const int pbase = (cube - 1) * 16 + ct4;
            const float* vp = &in.V[pbase][cvr];
            wk.Rb[pbase + 0][cvr] = __float2bfloat16_rn(in.pre.beta[pbase + 0] * (vp[0 * kTcVTile] - in.pre.eg[(pbase + 0) / kTcN] * sum.x));
            wk.Rb[pbase + 1][cvr] = __float2bfloat16_rn(in.pre.beta[pbase + 1] * (vp[1 * kTcVTile] - in.pre.eg[(pbase + 1) / kTcN] * sum.y));
            wk.Rb[pbase + 2][cvr] = __float2bfloat16_rn(in.pre.beta[pbase + 2] * (vp[2 * kTcVTile] - in.pre.eg[(pbase + 2) / kTcN] * sum.z));
            wk.Rb[pbase + 3][cvr] = __float2bfloat16_rn(in.pre.beta[pbase + 3] * (vp[3 * kTcVTile] - in.pre.eg[(pbase + 3) / kTcN] * sum.w));
        }
    }
    consumer_sync();

    // 2. Parallel U_scaled = T_s @ R (warps 0..5) and o_intra = Q_tilde @ R (warps 6..7) with float2 stores.
    if (wl < 6) {
        const int blk = wl >> 1, half = (wl & 1) * 8;
        const int rb = blk * 16;
        const int tb0 = (blk * (blk + 1)) >> 1;
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        for (int cbi = 0; cbi <= blk; ++cbi)
            mm16x8(&in.pre.Tinv[tb0 + cbi][0][0], 16, &wk.Rb[cbi * 16][0], kTcVTile, half, d);
        const int c0_ = half + 2 * t, c1_ = c0_ + 1;
        const int p0_ = rb + g, p1_ = rb + g + 8;
        wk.Ut[c0_][p0_] = __float2bfloat16_rn(d[0]);
        wk.Ut[c1_][p0_] = __float2bfloat16_rn(d[1]);
        wk.Ut[c0_][p1_] = __float2bfloat16_rn(d[2]);
        wk.Ut[c1_][p1_] = __float2bfloat16_rn(d[3]);
    } else {
        const int half = (wl - 6) * 8;
        float o[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int p0 = 0; p0 < kTcM; p0 += 16)
            mm16x8(&in.pre.QK[0][p0], kTcM, &wk.Rb[p0][0], kTcVTile, half, o);
        if (out) {
            const int c0_ = half + 2 * t;
            if (g < bn) {
                const float2 ov = make_float2((wk.sq[g][c0_] + o[0]) * qscale, (wk.sq[g][c0_ + 1] + o[1]) * qscale);
                *reinterpret_cast<float2*>(&out[((size_t) (r0 + g) * heads + h) * kGdpV + v0 + c0_]) = ov;
            }
            if (g + 8 < bn) {
                const float2 ov =
                    make_float2((wk.sq[g + 8][c0_] + o[2]) * qscale, (wk.sq[g + 8][c0_ + 1] + o[3]) * qscale);
                *reinterpret_cast<float2*>(&out[((size_t) (r0 + g + 8) * heads + h) * kGdpV + v0 + c0_]) = ov;
            }
        }
    }
    consumer_sync();

    // 3. Software-pipelined S = g_end * S + U_scaled^T @ K with bank-conflict-free Ut[16][56].
    const float ge = in.pre.g_end;
    s0[0] *= ge; s0[1] *= ge; s0[2] *= ge; s0[3] *= ge;
    s1[0] *= ge; s1[1] *= ge; s1[2] *= ge; s1[3] *= ge;
    uint32_t a[3][4], b0[3][2], b1[3][2];
#pragma unroll
    for (int s_ = 0; s_ < 3; ++s_) {
        const int p0 = s_ * 16;
        ldsm_x4(a[s_], &wk.Ut[lane & 15][p0 + ((lane >> 4) << 3)]);
        const int pr = p0 + (lane & 15);
        ldsm_x2_trans(b0[s_], &in.pre.K[pr][swz_bf16(pr, kw0)]);
        ldsm_x2_trans(b1[s_], &in.pre.K[pr][swz_bf16(pr, kw0 + 8)]);
    }
#pragma unroll
    for (int s_ = 0; s_ < 3; ++s_) {
        mma_bf16(s0, a[s_], b0[s_]);
        mma_bf16(s1, a[s_], b1[s_]);
    }
}

__device__ __forceinline__ void stage_b_load_cpasync(StageBStage& dst, const PackedPre* __restrict__ hp,
                                                     const float* __restrict__ conv, int64_t ld, int qc, int kc, int h,
                                                     int v0, int rows, int ci, int tid) {
    constexpr int kPreU4 = (int) (sizeof(PackedPre) / 16);
    uint4* d4 = reinterpret_cast<uint4*>(&dst.pre);
    const uint4* s4 = reinterpret_cast<const uint4*>(hp + ci);
#pragma unroll
    for (int i = tid; i < kPreU4; i += kTcCWarps * 32)
        cp_async16_cg(d4 + i, s4 + i);
    const int r0 = ci * kTcC;
    const int bn = min(kTcC, rows - r0);
    if (tid < bn * kTcN * (kTcVTile / 4)) {
        const int p = tid >> 2;
        const int vo = (tid & 3) << 2;
        const int r = p / kTcN;
        const int j = p % kTcN;
        const float* src = conv + (size_t) (r0 + r) * ld + qc + kc + ((size_t) h * kTcN + j) * kGdpV + v0 + vo;
        cp_async16_cg(&dst.V[p][vo], src);
    }
    cp_async_commit();
}

__global__ void __launch_bounds__((kTcCWarps + 1) * 32, 1)
gdp_scan_tc_stage_b_kernel(const PackedPre* __restrict__ pre, const float* __restrict__ conv, int64_t ld,
                           const float* state, float* state_out, int rows, int heads,
                           int n_chunks, float* __restrict__ out) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    StageBSmem& sm = *reinterpret_cast<StageBSmem*>(smem_raw);
    bk::pdl_wait();

    const int tid = threadIdx.x;
    const int lane = tid & 31, wl = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    constexpr int v_ctas = kGdpV / kTcVTile;
    const int h = (int) blockIdx.x / v_ctas;
    const int v0 = ((int) blockIdx.x % v_ctas) * kTcVTile;
    const int qc = heads * kGdpK, kc = heads * kTcN * kGdpK;

    constexpr int kVChunks = kTcN * (kTcVTile / 4); // 12
    constexpr int kProdArrivals = 1 + kVChunks;       // lane 0: 1 bulk_copy of PackedPre + 12 lanes V

    if (tid == 0) {
        for (int i = 0; i < kTcStages; ++i) {
            mbar_init(&sm.full[i], kProdArrivals);
            mbar_init(&sm.empty[i], kTcCWarps);
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
    }
    __syncthreads();

    if (wl == kTcCWarps) {
        if (lane >= kProdArrivals) return;
        const PackedPre* hp = pre + (size_t) h * n_chunks;
        for (int ci = 0; ci < n_chunks; ++ci) {
            const int sl = ci & 1;
            if (ci >= kTcStages) mbar_wait(&sm.empty[sl], ((ci / kTcStages) - 1) & 1);
            StageBStage& dst = sm.stg[sl];
            if (lane == 0) {
                const uint32_t bytes = (uint32_t) sizeof(PackedPre);
                mbar_expect(&sm.full[sl], bytes);
                bulk_copy(&dst.pre, hp + ci, bytes, &sm.full[sl]);
            } else {
                const int vid = lane - 1;
                const int j = vid / (kTcVTile / 4);
                const int vo = (vid % (kTcVTile / 4)) * 4;
                const int r0 = ci * kTcC;
                const int bn = min(kTcC, rows - r0);
                const float* src = conv + (size_t) r0 * ld + qc + kc + ((size_t) h * kTcN + j) * kGdpV + v0 + vo;
                for (int r = 0; r < bn; ++r) {
                    cp_async16_cg(&dst.V[r * kTcN + j][vo], src);
                    src += ld;
                }
                cp_async_mbar_noinc(&sm.full[sl]);
            }
        }
        return;
    }

    const int kw0 = wl * 16;
    float s0[4], s1[4];
    {
        const int sr0 = v0 + g, sr1 = v0 + g + 8;
        const float* sptr0 = state + ((size_t) h * kGdpV + sr0) * kGdpK + kw0 + 2 * t;
        const float* sptr1 = state + ((size_t) h * kGdpV + sr1) * kGdpK + kw0 + 2 * t;
        const float2 f00 = *reinterpret_cast<const float2*>(sptr0);
        const float2 f01 = *reinterpret_cast<const float2*>(sptr1);
        const float2 f10 = *reinterpret_cast<const float2*>(sptr0 + 8);
        const float2 f11 = *reinterpret_cast<const float2*>(sptr1 + 8);
        s0[0] = f00.x; s0[1] = f00.y; s0[2] = f01.x; s0[3] = f01.y;
        s1[0] = f10.x; s1[1] = f10.y; s1[2] = f11.x; s1[3] = f11.y;
    }
    const float qscale = 1.0f / sqrtf((float) kGdpK);

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int sl = ci & 1;
        mbar_wait(&sm.full[sl], (ci / kTcStages) & 1);
        const int r0 = ci * kTcC;
        const int bn = min(kTcC, rows - r0);
        stage_b_compute_chunk(sm.stg[sl], sm.wk, s0, s1, out, h, v0, heads, r0, bn, tid, lane, wl, g, t, kw0, qscale);
        // SM120 TMA safety invariant: fence async proxy + syncwarp before releasing empty mbarrier.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
        __syncwarp();
        if (lane == 0) mbar_arrive(&sm.empty[sl]);
        consumer_sync();
    }

    // Store final FP32 S[16][128] (in-place safe).
    {
        const int sr0 = v0 + g, sr1 = v0 + g + 8;
        float* optr0 = state_out + ((size_t) h * kGdpV + sr0) * kGdpK + kw0 + 2 * t;
        float* optr1 = state_out + ((size_t) h * kGdpV + sr1) * kGdpK + kw0 + 2 * t;
        *reinterpret_cast<float2*>(optr0) = make_float2(s0[0], s0[1]);
        *reinterpret_cast<float2*>(optr1) = make_float2(s0[2], s0[3]);
        *reinterpret_cast<float2*>(optr0 + 8) = make_float2(s1[0], s1[1]);
        *reinterpret_cast<float2*>(optr1 + 8) = make_float2(s1[2], s1[3]);
    }
}

__global__ void __launch_bounds__(kTcCWarps * 32, 1)
gdp_scan_tc_stage_b_cpasync_kernel(const PackedPre* __restrict__ pre, const float* __restrict__ conv, int64_t ld,
                                   const float* state, float* state_out, int rows, int heads,
                                   int n_chunks, float* __restrict__ out) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    StageBSmem& sm = *reinterpret_cast<StageBSmem*>(smem_raw);
    bk::pdl_wait();

    const int tid = threadIdx.x;
    const int lane = tid & 31, wl = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    constexpr int v_ctas = kGdpV / kTcVTile;
    const int h = (int) blockIdx.x / v_ctas;
    const int v0 = ((int) blockIdx.x % v_ctas) * kTcVTile;
    const int qc = heads * kGdpK, kc = heads * kTcN * kGdpK;
    const PackedPre* hp = pre + (size_t) h * n_chunks;

    const int kw0 = wl * 16;
    float s0[4], s1[4];
    {
        const int sr0 = v0 + g, sr1 = v0 + g + 8;
        const float* sptr0 = state + ((size_t) h * kGdpV + sr0) * kGdpK + kw0 + 2 * t;
        const float* sptr1 = state + ((size_t) h * kGdpV + sr1) * kGdpK + kw0 + 2 * t;
        const float2 f00 = *reinterpret_cast<const float2*>(sptr0);
        const float2 f01 = *reinterpret_cast<const float2*>(sptr1);
        const float2 f10 = *reinterpret_cast<const float2*>(sptr0 + 8);
        const float2 f11 = *reinterpret_cast<const float2*>(sptr1 + 8);
        s0[0] = f00.x; s0[1] = f00.y; s0[2] = f01.x; s0[3] = f01.y;
        s1[0] = f10.x; s1[1] = f10.y; s1[2] = f11.x; s1[3] = f11.y;
    }
    const float qscale = 1.0f / sqrtf((float) kGdpK);

    if (n_chunks > 0) stage_b_load_cpasync(sm.stg[0], hp, conv, ld, qc, kc, h, v0, rows, 0, tid);

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int sl = ci & 1;
        if (ci + 1 < n_chunks) {
            stage_b_load_cpasync(sm.stg[(ci + 1) & 1], hp, conv, ld, qc, kc, h, v0, rows, ci + 1, tid);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        const int r0 = ci * kTcC;
        const int bn = min(kTcC, rows - r0);
        stage_b_compute_chunk(sm.stg[sl], sm.wk, s0, s1, out, h, v0, heads, r0, bn, tid, lane, wl, g, t, kw0, qscale);
        __syncthreads();
    }

    // Store final FP32 S[16][128] (in-place safe).
    {
        const int sr0 = v0 + g, sr1 = v0 + g + 8;
        float* optr0 = state_out + ((size_t) h * kGdpV + sr0) * kGdpK + kw0 + 2 * t;
        float* optr1 = state_out + ((size_t) h * kGdpV + sr1) * kGdpK + kw0 + 2 * t;
        *reinterpret_cast<float2*>(optr0) = make_float2(s0[0], s0[1]);
        *reinterpret_cast<float2*>(optr1) = make_float2(s0[2], s0[3]);
        *reinterpret_cast<float2*>(optr0 + 8) = make_float2(s1[0], s1[1]);
        *reinterpret_cast<float2*>(optr1 + 8) = make_float2(s1[2], s1[3]);
    }
}

constexpr size_t kStageBSmemBytes = sizeof(StageBSmem);
static_assert(kStageBSmemBytes <= 101376, "StageBSmem exceeds dynamic shared memory cap");

// Returns 2 for sm_90+ (TMA producer), 1 for sm_80..89 (cooperative cp.async), or -1 if unsupported.
int tc_device_mode() {
    static std::atomic<int> cached[64] = {};
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return -1;
    int v = cached[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int major = 0, max_smem = 0;
        const bool attr_ok =
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess;
        if (!attr_ok) return -1;
        if ((size_t) max_smem < kStageBSmemBytes) v = -1;
        else if (major >= 9) v = 2;
        else if (major >= 8) v = 1;
        else v = -1;
        cached[dev].store(v, std::memory_order_release);
    }
    return v;
}

bool tc_device_supported() { return tc_device_mode() > 0; }

template <bool DirectAb>
void launch_stage_ab(const float* conv, int64_t ld, const float* ab, int64_t ld_ab, const float* state,
                     float* state_out, int rows, const GdpShape& s, float* out, void* stream, void* scratch,
                     size_t scratch_bytes) {
    int dev = -1;
    if (const cudaError_t e = cudaGetDevice(&dev); e != cudaSuccess)
        basalt::throw_runtime("mistral5 gdp_scan_tc device: %s", cudaGetErrorString(e));
    const bool use_tma = tc_device_mode() >= 2;
    const size_t chunk_row_bytes = (size_t) s.heads * sizeof(PackedPre);
    const size_t max_chunks = scratch_bytes / chunk_row_bytes;
    const int strip_rows = (int) std::min<size_t>((size_t) rows, max_chunks * (size_t) kTcC);
    PackedPre* ws = reinterpret_cast<PackedPre*>(scratch);

    const cudaStream_t st = (cudaStream_t) stream;
    static std::atomic<int> set_smem[64] = {};
    const int64_t out_cols = s.out_cols();

    for (int r0 = 0; r0 < rows; ) {
        const int sn = DirectAb ? gdp_tc_next_strip_rows(rows, r0, strip_rows) : std::min(strip_rows, rows - r0);
        const float* conv_s = conv + (size_t) r0 * (size_t) ld;
        const float* ab_s = ab + (size_t) r0 * (size_t) ld_ab;
        const float* st_in = (r0 == 0) ? state : state_out;
        float* out_s = out ? (out + (size_t) r0 * (size_t) out_cols) : nullptr;
        if constexpr (!DirectAb) {
            if (sn < 64) {
                gdp_scan_prompt_tp2(conv_s, ab_s, ld_ab, st_in, state_out, sn, s, out_s, stream);
                r0 += sn;
                continue;
            }
        }
        const int n_chunks = (sn + kTcC - 1) / kTcC;
        bk::launch_pdl(gdp_scan_tc_stage_a_kernel<DirectAb>, dim3((unsigned) (s.heads * n_chunks)), dim3(256), 0, st,
                       conv_s, ld, ab_s, ld_ab, sn, s.heads, n_chunks, ws);
        check_tc("gdp_scan_tc_stage_a");

        const bool cached = dev >= 0 && dev < 64;
        if (!cached || (int) kStageBSmemBytes > set_smem[dev].load(std::memory_order_acquire)) {
            const cudaError_t e = use_tma
                ? cudaFuncSetAttribute(gdp_scan_tc_stage_b_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       (int) kStageBSmemBytes)
                : cudaFuncSetAttribute(gdp_scan_tc_stage_b_cpasync_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       (int) kStageBSmemBytes);
            if (e != cudaSuccess)
                basalt::throw_runtime("mistral5 gdp_scan_tc_stage_b smem: %s", cudaGetErrorString(e));
            if (cached) set_smem[dev].store((int) kStageBSmemBytes, std::memory_order_release);
        }
        const dim3 grid((unsigned) (s.heads * (kGdpV / kTcVTile)));
        if (use_tma)
            bk::launch_pdl(gdp_scan_tc_stage_b_kernel, grid, dim3((kTcCWarps + 1) * 32), kStageBSmemBytes, st, ws,
                           conv_s, ld, st_in, state_out, sn, s.heads, n_chunks, out_s);
        else
            bk::launch_pdl(gdp_scan_tc_stage_b_cpasync_kernel, grid, dim3(kTcCWarps * 32), kStageBSmemBytes, st, ws,
                           conv_s, ld, st_in, state_out, sn, s.heads, n_chunks, out_s);
        check_tc("gdp_scan_tc_stage_b");
        r0 += sn;
    }
}

}  // namespace

size_t gdp_scan_tc_prompt_strip_bytes(const GdpShape& s, int chunks) {
    return (size_t) gdp_tc_strip_bytes(s.heads, chunks);
}

bool gdp_scan_tc_prompt_usable(const float* conv, int64_t ld, const float* ab, int64_t ld_ab, const float* state,
                               const float* state_out, int rows, const GdpShape& s, const float* out,
                               const void* scratch, size_t scratch_bytes) {
    if (!gdp_tc_usable_args(reinterpret_cast<uintptr_t>(conv), ld, reinterpret_cast<uintptr_t>(ab), ld_ab,
                            reinterpret_cast<uintptr_t>(state), reinterpret_cast<uintptr_t>(state_out),
                            reinterpret_cast<uintptr_t>(out), reinterpret_cast<uintptr_t>(scratch), scratch_bytes,
                            rows, s.n, s.heads, kGdpK, kGdpV))
        return false;
    return tc_device_supported();
}

bool gdp_scan_tc_prompt(const float* conv, int64_t ld, const float* ab, int64_t ld_ab, const float* state,
                        float* state_out, int rows, const GdpShape& s, float* out, void* stream, void* scratch,
                        size_t scratch_bytes) {
    if (!gdp_scan_tc_prompt_usable(conv, ld, ab, ld_ab, state, state_out, rows, s, out, scratch, scratch_bytes))
        return false;
    launch_stage_ab<true>(conv, ld, ab, ld_ab, state, state_out, rows, s, out, stream, scratch, scratch_bytes);
    return true;
}

void gdp_scan_tc_tp2(const float* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out,
                     int rows, const GdpShape& s, float* out, void* stream, void* scratch, size_t scratch_bytes) {
    if (rows <= 0 || s.heads <= 0) return;
    const bool aligned = ((ld_ab & 3) == 0) && (ld_ab >= (int64_t) s.heads * (1 + s.n + s.rec_n())) &&
                         ((reinterpret_cast<uintptr_t>(conv) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(ab) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(state) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(state_out) & 15) == 0) &&
                         (!out || (reinterpret_cast<uintptr_t>(out) & 7) == 0);
    const size_t chunk_row_bytes = (size_t) s.heads * sizeof(PackedPre);
    if (rows < 64 || s.n != kTcN || !state || !state_out || !aligned || scratch == nullptr ||
        (reinterpret_cast<uintptr_t>(scratch) & 15u) != 0 || scratch_bytes < 4 * chunk_row_bytes ||
        !tc_device_supported()) {
        gdp_scan_prompt_tp2(conv, ab, ld_ab, state, state_out, rows, s, out, stream);
        return;
    }
    launch_stage_ab<false>(conv, s.conv_cols(), ab, ld_ab, state, state_out, rows, s, out, stream, scratch,
                           scratch_bytes);
}

}  // namespace basalt::models::mistral5
