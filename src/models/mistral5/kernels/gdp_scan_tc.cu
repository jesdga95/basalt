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

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;

void check_tc(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su32(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    uint32_t done = 0;
    while (!done)
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, 0x989680; selp.u32 %0, 1, 0, p; }"
                     : "=r"(done)
                     : "r"(su32(b)), "r"(parity)
                     : "memory");
}
__device__ __forceinline__ void bulk_copy(void* dst, const void* src, uint32_t bytes, uint64_t* b) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(su32(dst)),
                 "l"(src), "r"(bytes), "r"(su32(b))
                 : "memory");
}
__device__ __forceinline__ void cp_async16_cg(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(su32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_noinc(uint64_t* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(su32(b)) : "memory");
}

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
constexpr int kTcCWarps = 8;      // consumer warps per 16-row V tile (each owns 16 K-cols of S)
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

template <bool PackedRec>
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
            const float* src = conv + (size_t) (r0 + rr) * (size_t) ld + (size_t) h * kGdpK + cc;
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
                const float* src = conv + (size_t) (r0 + tok) * (size_t) ld + qc + ((size_t) h * kTcN + j) * kGdpK + cc;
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
            if constexpr (PackedRec) {
                const float4 abf = *reinterpret_cast<const float4*>(ab + (size_t) (r0 + lane) * ld_ab + ab_rec_off);
                gv = abf.x; b0 = abf.y; b1 = abf.z; b2 = abf.w;
            } else {
                const float* abr = ab + (size_t) (r0 + lane) * ld_ab;
                gv = abr[h];
                b0 = abr[heads + h * kTcN + 0];
                b1 = abr[heads + h * kTcN + 1];
                b2 = abr[heads + h * kTcN + 2];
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
// VTile=16: 4 CTAs/head, 8 consumer warps (256 threads) + 1 producer warp, 77,632 B SMEM.
// VTile=32: 2 CTAs/head (1 wave for H=24 on <=95 SM GPUs; 2x fewer PackedPre reads), 16 consumer warps (512 threads)
//   + 1 producer warp, compact XOR-swizzled w_all[4][8][32][16] (96,320 B SMEM <= 101,376 B SM120 cap).
__device__ __forceinline__ int swz_wall32(int vrow, int col) { return col ^ ((vrow & 4) << 1); }

template <int VTile>
struct StageBStageT {
    static constexpr int kVHalves = VTile / 16;
    PackedPre pre;                                         // 21264 B
    alignas(16) float V[kVHalves][kTcM][16];               // 3072 B (V16) or 6144 B (V32)
};

template <int VTile>
struct StageBWorkT {
    static constexpr int kVHalves = VTile / 16;
    static constexpr int kWallCol = (VTile == 32) ? 16 : kWallLd;
    alignas(16) __nv_bfloat16 w_all[4][kTcCWarps][VTile][kWallCol];   // 24576 B (V16) or 32768 B (V32)
    alignas(16) __nv_bfloat16 Rb[kVHalves][kTcM][16];                 // 1536 B (V16) or 3072 B (V32)
    alignas(16) __nv_bfloat16 Ut[kVHalves][16][kUtLd];                // 1792 B (V16) or 3584 B (V32)
    alignas(16) float sq[kVHalves][kTcC][16];                         // 1024 B (V16) or 2048 B (V32)
};

template <int VTile>
struct StageBSmemT {
    alignas(16) StageBStageT<VTile> stg[kTcStages];
    alignas(16) uint64_t full[kTcStages];
    alignas(16) uint64_t empty[kTcStages];
    alignas(16) StageBWorkT<VTile> wk;
};

static_assert(sizeof(StageBSmemT<16>) <= 101376, "StageBSmemT<16> exceeds SM120 dynamic SMEM cap");
static_assert(sizeof(StageBSmemT<32>) <= 101376, "StageBSmemT<32> exceeds SM120 dynamic SMEM cap");

template <int VTile>
__global__ void __launch_bounds__(((VTile / 16) * kTcCWarps + 1) * 32, 1)
gdp_scan_tc_stage_b_kernel(const PackedPre* __restrict__ pre, const float* __restrict__ conv, int64_t ld,
                           const float* state, float* state_out, int rows, int heads,
                           int n_chunks, float* __restrict__ out) {
    static_assert(VTile == 16 || VTile == 32, "StageB supports VTile 16 or 32");
    constexpr int kVHalves = VTile / 16;
    constexpr int kCWarps = kVHalves * kTcCWarps;   // 8 (V16) or 16 (V32)
    constexpr int kCThreads = kCWarps * 32;         // 256 (V16) or 512 (V32)
    extern __shared__ __align__(16) uint8_t smem_raw[];
    StageBSmemT<VTile>& sm = *reinterpret_cast<StageBSmemT<VTile>*>(smem_raw);
    bk::pdl_wait();

    const int tid = threadIdx.x;
    const int lane = tid & 31, wl = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    constexpr int v_ctas = kGdpV / VTile;
    const int h = (int) blockIdx.x / v_ctas;
    const int v0 = ((int) blockIdx.x % v_ctas) * VTile;
    const int qc = heads * kGdpK, kc = heads * kTcN * kGdpK;

    constexpr int kVChunks = kTcN * (VTile / 4);    // 12 (V16) or 24 (V32)
    constexpr int kProdArrivals = 1 + kVChunks;     // 13 (V16) or 25 (V32) <= 32

    auto c_sync = []() {
        if constexpr (kCThreads == 256) asm volatile("bar.sync 1, 256;" ::: "memory");
        else asm volatile("bar.sync 1, 512;" ::: "memory");
    };

    if (tid == 0) {
        for (int i = 0; i < kTcStages; ++i) {
            mbar_init(&sm.full[i], kProdArrivals);
            mbar_init(&sm.empty[i], kCWarps);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    if (wl == kCWarps) {
        if (lane >= kProdArrivals) return;
        const PackedPre* hp = pre + (size_t) h * n_chunks;
        for (int ci = 0; ci < n_chunks; ++ci) {
            const int sl = ci & 1;
            if (ci >= kTcStages) mbar_wait(&sm.empty[sl], ((ci / kTcStages) - 1) & 1);
            StageBStageT<VTile>& dst = sm.stg[sl];
            if (lane == 0) {
                const uint32_t bytes = (uint32_t) sizeof(PackedPre);
                mbar_expect(&sm.full[sl], bytes);
                bulk_copy(&dst.pre, hp + ci, bytes, &sm.full[sl]);
            } else {
                const int vid = lane - 1;
                const int j = vid / (VTile / 4);
                const int vo_all = (vid % (VTile / 4)) * 4;
                const int vh = vo_all >> 4;
                const int vo = vo_all & 15;
                const int r0 = ci * kTcC;
                const int bn = min(kTcC, rows - r0);
                const float* src =
                    conv + (size_t) r0 * (size_t) ld + qc + kc + ((size_t) h * kTcN + j) * kGdpV + v0 + vo_all;
                for (int r = 0; r < bn; ++r)
                    cp_async16_cg(&dst.V[vh][r * kTcN + j][vo], src + (size_t) r * (size_t) ld);
                cp_async_mbar_noinc(&sm.full[sl]);
            }
        }
        return;
    }

    const int vh = (kVHalves == 1) ? 0 : (wl >> 3);
    const int kw = wl & 7;
    const int kw0 = kw * 16;
    const int vbase = v0 + vh * 16;
    float s0[4], s1[4];
    {
        const int sr0 = vbase + g, sr1 = vbase + g + 8;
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

    auto mm16x8 = [&](const __nv_bfloat16* A, int ldA, const __nv_bfloat16* B, int ldB, int half, float d[4]) {
        uint32_t a[4], b[2];
        ldsm_x4(a, A + (lane & 15) * ldA + ((lane >> 4) << 3));
        ldsm_x2_trans(b, B + (lane & 15) * ldB + half);
        mma_bf16(d, a, b);
    };

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int sl = ci & 1;
        mbar_wait(&sm.full[sl], (ci / kTcStages) & 1);
        const int r0 = ci * kTcC;
        const int bn = min(kTcC, rows - r0);
        StageBStageT<VTile>& in = sm.stg[sl];
        StageBWorkT<VTile>& wk = sm.wk;

        if (bn < kTcC) {
            if (tid < VTile) {
                const int zvh = tid >> 4, zvo = tid & 15;
                for (int r = bn; r < kTcC; ++r)
                    for (int j = 0; j < kTcN; ++j)
                        in.V[zvh][r * kTcN + j][zvo] = 0.f;
            }
            c_sync();
        }

        // 1. SQ^T + all 3 SK^T blocks from FP32 S[16][16] (zero shuffles) -> single reduction barrier.
        uint32_t s_hi[4];
        s_hi[0] = pack_bf16x2(s0[0], s0[1]);
        s_hi[1] = pack_bf16x2(s0[2], s0[3]);
        s_hi[2] = pack_bf16x2(s1[0], s1[1]);
        s_hi[3] = pack_bf16x2(s1[2], s1[3]);
        auto store_wall = [&](int slot, const float d0[4], const float d1[4]) {
            const int vr0 = vh * 16 + g, vr1 = vh * 16 + g + 8;
            if constexpr (VTile == 32) {
                *reinterpret_cast<__nv_bfloat162*>(&wk.w_all[slot][kw][vr0][swz_wall32(vr0, 2 * t)]) =
                    __floats2bfloat162_rn(d0[0], d0[1]);
                *reinterpret_cast<__nv_bfloat162*>(&wk.w_all[slot][kw][vr1][swz_wall32(vr1, 2 * t)]) =
                    __floats2bfloat162_rn(d0[2], d0[3]);
                *reinterpret_cast<__nv_bfloat162*>(&wk.w_all[slot][kw][vr0][swz_wall32(vr0, 8 + 2 * t)]) =
                    __floats2bfloat162_rn(d1[0], d1[1]);
                *reinterpret_cast<__nv_bfloat162*>(&wk.w_all[slot][kw][vr1][swz_wall32(vr1, 8 + 2 * t)]) =
                    __floats2bfloat162_rn(d1[2], d1[3]);
            } else {
                *reinterpret_cast<__nv_bfloat162*>(&wk.w_all[slot][kw][vr0][2 * t]) = __floats2bfloat162_rn(d0[0], d0[1]);
                *reinterpret_cast<__nv_bfloat162*>(&wk.w_all[slot][kw][vr1][2 * t]) = __floats2bfloat162_rn(d0[2], d0[3]);
                *reinterpret_cast<__nv_bfloat162*>(&wk.w_all[slot][kw][vr0][8 + 2 * t]) = __floats2bfloat162_rn(d1[0], d1[1]);
                *reinterpret_cast<__nv_bfloat162*>(&wk.w_all[slot][kw][vr1][8 + 2 * t]) = __floats2bfloat162_rn(d1[2], d1[3]);
            }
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
        c_sync();
        {
            const int rvh = (kVHalves == 1) ? 0 : (tid >> 8);
            const int ltid = tid & 255;
            const int cube = ltid >> 6;
            const int ctid = ltid & 63;
            const int cvr = ctid >> 2;
            const int ct4 = (ctid & 3) << 2;
            const int wvr = rvh * 16 + cvr;
            const int wcol = (VTile == 32) ? swz_wall32(wvr, ct4) : ct4;
            float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int w = 0; w < kTcCWarps; ++w) {
                const uint2 v = *reinterpret_cast<const uint2*>(&wk.w_all[cube][w][wvr][wcol]);
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
                sum.x += f0.x; sum.y += f0.y; sum.z += f1.x; sum.w += f1.y;
            }
            if (cube == 0) {
                wk.sq[rvh][ct4 + 0][cvr] = in.pre.eg[ct4 + 0] * sum.x;
                wk.sq[rvh][ct4 + 1][cvr] = in.pre.eg[ct4 + 1] * sum.y;
                wk.sq[rvh][ct4 + 2][cvr] = in.pre.eg[ct4 + 2] * sum.z;
                wk.sq[rvh][ct4 + 3][cvr] = in.pre.eg[ct4 + 3] * sum.w;
            } else {
                const int pbase = (cube - 1) * 16 + ct4;
                wk.Rb[rvh][pbase + 0][cvr] = __float2bfloat16_rn(
                    in.pre.beta[pbase + 0] * (in.V[rvh][pbase + 0][cvr] - in.pre.eg[(pbase + 0) / kTcN] * sum.x));
                wk.Rb[rvh][pbase + 1][cvr] = __float2bfloat16_rn(
                    in.pre.beta[pbase + 1] * (in.V[rvh][pbase + 1][cvr] - in.pre.eg[(pbase + 1) / kTcN] * sum.y));
                wk.Rb[rvh][pbase + 2][cvr] = __float2bfloat16_rn(
                    in.pre.beta[pbase + 2] * (in.V[rvh][pbase + 2][cvr] - in.pre.eg[(pbase + 2) / kTcN] * sum.z));
                wk.Rb[rvh][pbase + 3][cvr] = __float2bfloat16_rn(
                    in.pre.beta[pbase + 3] * (in.V[rvh][pbase + 3][cvr] - in.pre.eg[(pbase + 3) / kTcN] * sum.w));
            }
        }
        c_sync();

        // 2. Parallel U_scaled = T_s @ R (kw 0..5) and o_intra = Q_tilde @ R (kw 6..7) with float2 stores.
        if (kw < 6) {
            const int blk = kw >> 1, half = (kw & 1) * 8;
            const int rb = blk * 16;
            const int tb0 = (blk * (blk + 1)) >> 1;
            float d[4] = {0.f, 0.f, 0.f, 0.f};
            for (int cbi = 0; cbi <= blk; ++cbi)
                mm16x8(&in.pre.Tinv[tb0 + cbi][0][0], 16, &wk.Rb[vh][cbi * 16][0], 16, half, d);
            const int c0_ = half + 2 * t, c1_ = c0_ + 1;
            const int p0_ = rb + g, p1_ = rb + g + 8;
            wk.Ut[vh][c0_][p0_] = __float2bfloat16_rn(d[0]);
            wk.Ut[vh][c1_][p0_] = __float2bfloat16_rn(d[1]);
            wk.Ut[vh][c0_][p1_] = __float2bfloat16_rn(d[2]);
            wk.Ut[vh][c1_][p1_] = __float2bfloat16_rn(d[3]);
        } else {
            const int half = (kw - 6) * 8;
            float o[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int p0 = 0; p0 < kTcM; p0 += 16)
                mm16x8(&in.pre.QK[0][p0], kTcM, &wk.Rb[vh][p0][0], 16, half, o);
            if (out) {
                const int c0_ = half + 2 * t;
                if (g < bn) {
                    const float2 ov = make_float2((wk.sq[vh][g][c0_] + o[0]) * qscale, (wk.sq[vh][g][c0_ + 1] + o[1]) * qscale);
                    *reinterpret_cast<float2*>(&out[((size_t) (r0 + g) * heads + h) * kGdpV + vbase + c0_]) = ov;
                }
                if (g + 8 < bn) {
                    const float2 ov =
                        make_float2((wk.sq[vh][g + 8][c0_] + o[2]) * qscale, (wk.sq[vh][g + 8][c0_ + 1] + o[3]) * qscale);
                    *reinterpret_cast<float2*>(&out[((size_t) (r0 + g + 8) * heads + h) * kGdpV + vbase + c0_]) = ov;
                }
            }
        }
        c_sync();

        // 3. Software-pipelined S = g_end * S + U_scaled^T @ K with bank-conflict-free Ut[vh][16][56].
        const float ge = in.pre.g_end;
        s0[0] *= ge; s0[1] *= ge; s0[2] *= ge; s0[3] *= ge;
        s1[0] *= ge; s1[1] *= ge; s1[2] *= ge; s1[3] *= ge;
        uint32_t a[3][4], b0[3][2], b1[3][2];
#pragma unroll
        for (int s_ = 0; s_ < 3; ++s_) {
            const int p0 = s_ * 16;
            ldsm_x4(a[s_], &wk.Ut[vh][lane & 15][p0 + ((lane >> 4) << 3)]);
            const int pr = p0 + (lane & 15);
            ldsm_x2_trans(b0[s_], &in.pre.K[pr][swz_bf16(pr, kw0)]);
            ldsm_x2_trans(b1[s_], &in.pre.K[pr][swz_bf16(pr, kw0 + 8)]);
        }
#pragma unroll
        for (int s_ = 0; s_ < 3; ++s_) {
            mma_bf16(s0, a[s_], b0[s_]);
            mma_bf16(s1, a[s_], b1[s_]);
        }
        // SM120 TMA safety invariant: fence async proxy + syncwarp before releasing empty mbarrier.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) mbar_arrive(&sm.empty[sl]);
        c_sync();
    }

    // Store final FP32 S[16][128] (in-place safe).
    {
        const int sr0 = vbase + g, sr1 = vbase + g + 8;
        float* optr0 = state_out + ((size_t) h * kGdpV + sr0) * kGdpK + kw0 + 2 * t;
        float* optr1 = state_out + ((size_t) h * kGdpV + sr1) * kGdpK + kw0 + 2 * t;
        *reinterpret_cast<float2*>(optr0) = make_float2(s0[0], s0[1]);
        *reinterpret_cast<float2*>(optr1) = make_float2(s0[2], s0[3]);
        *reinterpret_cast<float2*>(optr0 + 8) = make_float2(s1[0], s1[1]);
        *reinterpret_cast<float2*>(optr1 + 8) = make_float2(s1[2], s1[3]);
    }
}

template <int VTile>
void launch_stage_b(int dev, const PackedPre* ws, const float* conv_s, int64_t ld, const float* st_in, float* state_out,
                    int sn, int heads, int n_chunks, float* out_s, cudaStream_t st) {
    constexpr size_t kSmemB = sizeof(StageBSmemT<VTile>);
    constexpr int kSlot = (VTile == 32) ? 1 : 0;
    constexpr int kCWarps = (VTile / 16) * kTcCWarps;
    static std::atomic<int> set_smem[64][2];
    const bool cached = dev >= 0 && dev < 64;
    if (!cached || (int) kSmemB > set_smem[dev][kSlot].load(std::memory_order_acquire)) {
        if (const cudaError_t e = cudaFuncSetAttribute(gdp_scan_tc_stage_b_kernel<VTile>,
                                                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kSmemB);
            e != cudaSuccess)
            throw std::runtime_error(std::string("mistral5 gdp_scan_tc_stage_b smem: ") + cudaGetErrorString(e));
        if (cached) set_smem[dev][kSlot].store((int) kSmemB, std::memory_order_release);
    }
    const dim3 grid((unsigned) (heads * (kGdpV / VTile)));
    bk::launch_pdl(gdp_scan_tc_stage_b_kernel<VTile>, grid, dim3((kCWarps + 1) * 32), kSmemB, st, ws, conv_s, ld, st_in,
                   state_out, sn, heads, n_chunks, out_s);
    check_tc("gdp_scan_tc_stage_b");
}

int device_sm_count(int dev) {
    static std::atomic<int> cached_sms[64];
    if (dev >= 0 && dev < 64) {
        int s = cached_sms[dev].load(std::memory_order_acquire);
        if (s > 0) return s;
        if (cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && s > 0) {
            cached_sms[dev].store(s, std::memory_order_release);
            return s;
        }
    }
    return 0;
}

}  // namespace

void gdp_scan_tc(const float* conv, int64_t ld, float* ab, int64_t ld_ab, const float* state, float* state_out,
                 int rows, const GdpShape& s, float* out, void* stream, void* scratch, size_t scratch_bytes,
                 bool ab_packed_rec, int force_vtile) {
    if (rows <= 0 || s.heads <= 0) return;
    const int64_t full_ab = (int64_t) s.heads * (1 + s.n + s.rec_n());
    if (!conv || !ab || !state || !state_out || ld < s.conv_cols() || ld_ab < full_ab)
        throw std::runtime_error("mistral5 gdp_scan_tc: null buffer or stride too small");
    auto fallback = [&](const float* c_s, float* a_s, const float* s_in, float* s_out, int n, float* o_s) {
        if (ab_packed_rec && ld == s.conv_cols()) {
            gdp_scan_prompt_tp2(c_s, a_s, ld_ab, s_in, s_out, n, s, o_s, stream);
            return;
        }
        if (!ab_packed_rec) gdp_gram(c_s, ld, a_s, ld_ab, n, s, stream);
        gdp_scan_prompt(c_s, ld, a_s, ld_ab, s_in, s_out, n, s, o_s, stream);
    };
    const bool aligned = ((ld & 3) == 0) && ((ld_ab & 3) == 0) &&
                         ((reinterpret_cast<uintptr_t>(conv) & 15) == 0) &&
                         (!ab_packed_rec || (reinterpret_cast<uintptr_t>(ab) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(state) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(state_out) & 15) == 0) &&
                         (!out || (reinterpret_cast<uintptr_t>(out) & 7) == 0);
    const size_t chunk_row_bytes = (size_t) s.heads * sizeof(PackedPre);
    if (rows < 64 || s.n != kTcN || !aligned || scratch == nullptr ||
        (reinterpret_cast<uintptr_t>(scratch) & 15u) != 0 || scratch_bytes < 4 * chunk_row_bytes) {
        fallback(conv, ab, state, state_out, rows, out);
        return;
    }
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = -1;
    const int sms = device_sm_count(dev);
    const bool use_v32 = (force_vtile == 32) || (force_vtile == 0 && sms > 0 && s.heads * 4 > sms);
    const size_t max_chunks = scratch_bytes / chunk_row_bytes;
    const int strip_rows = (int) std::min<size_t>((size_t) rows, max_chunks * (size_t) kTcC);
    PackedPre* ws = reinterpret_cast<PackedPre*>(scratch);
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t out_cols = s.out_cols();

    for (int r0 = 0; r0 < rows; ) {
        const int rem = rows - r0;
        int sn = std::min(strip_rows, rem);
        // For single-GPU raw-ab callers, avoid a <64-row tail strip when we can balance the final two strips (>=64 rows each).
        if (!ab_packed_rec && rem > strip_rows && rem - strip_rows < 64 && rem >= 128) {
            sn = ((rem / 2) + kTcC - 1) / kTcC * kTcC;
            if (sn > strip_rows) sn = strip_rows;
            if (rem - sn < 64) sn = ((rem - 64) / kTcC) * kTcC;
        }
        const float* conv_s = conv + (size_t) r0 * (size_t) ld;
        float* ab_s = ab + (size_t) r0 * (size_t) ld_ab;
        const float* st_in = (r0 == 0) ? state : state_out;
        float* out_s = out ? (out + (size_t) r0 * (size_t) out_cols) : nullptr;
        if (sn < 64) {
            fallback(conv_s, ab_s, st_in, state_out, sn, out_s);
            r0 += sn;
            continue;
        }
        const int n_chunks = (sn + kTcC - 1) / kTcC;
        if (ab_packed_rec) {
            bk::launch_pdl(gdp_scan_tc_stage_a_kernel<true>, dim3((unsigned) (s.heads * n_chunks)), dim3(256), 0, st,
                           conv_s, ld, ab_s, ld_ab, sn, s.heads, n_chunks, ws);
        } else {
            bk::launch_pdl(gdp_scan_tc_stage_a_kernel<false>, dim3((unsigned) (s.heads * n_chunks)), dim3(256), 0, st,
                           conv_s, ld, ab_s, ld_ab, sn, s.heads, n_chunks, ws);
        }
        check_tc("gdp_scan_tc_stage_a");

        if (use_v32) launch_stage_b<32>(dev, ws, conv_s, ld, st_in, state_out, sn, s.heads, n_chunks, out_s, st);
        else launch_stage_b<16>(dev, ws, conv_s, ld, st_in, state_out, sn, s.heads, n_chunks, out_s, st);
        r0 += sn;
    }
}

void gdp_scan_tc_tp2(const float* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out,
                     int rows, const GdpShape& s, float* out, void* stream, void* scratch, size_t scratch_bytes) {
    gdp_scan_tc(conv, s.conv_cols(), const_cast<float*>(ab), ld_ab, state, state_out, rows, s, out, stream, scratch,
                scratch_bytes, true, 16);
}

}  // namespace basalt::models::mistral5
