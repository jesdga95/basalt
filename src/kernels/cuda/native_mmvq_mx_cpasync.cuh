// src/kernels/cuda/native_mmvq_mx_cpasync.cuh - the MXFP8 block layout constant and cp.async stage helpers.
#pragma once

#include "mx_mma.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {

inline constexpr int kMxBlock = 132;   // block_mxfp8: 4 UE8M0 scales, then 128 E4M3 codes

namespace mx_cpasync {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mx_cp_async_ca_16(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}
__device__ __forceinline__ void mx_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
template <int N>
__device__ __forceinline__ void mx_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}
#endif

// Coalesced 16-byte cp.async.ca pipelined MXFP8 MMVQ stage for integrated GPUs.
// Requires n_in % 512 == 0 and 16-byte aligned weights so each 4-superblock chunk (528 B = 33 x 16 B)
// stages contiguously per row into shared memory while preserving mx_mmvq_stage's exact MMA and FP32
// reduction order.
template <int CT, int WPB, int STAGES, int RPB = 16>
__device__ __forceinline__ void mx_mmvq_cpasync_stage(const uint8_t* __restrict__ w_base,
                                                      const uint32_t* __restrict__ x_base,
                                                      float* __restrict__ y_out, int n_in, int64_t ld_y, int ncols,
                                                      int row0, int col0, int tid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(WPB == 16 || WPB == 8);
    static_assert(RPB == 16 || RPB == 8);
    constexpr int kQ = RPB == 16 ? 4 : 2;
    constexpr int kChunkBytes = 4 * kMxBlock;   // 528 B = 33 x 16 B
    constexpr int kStrideU32 = 140;             // 560 B: 16B-aligned, stride mod 32 == 12 avoids bank conflicts
    constexpr int kThreads = 32 * WPB;
    constexpr int kChains = 32 / WPB;
    __shared__ union {
        alignas(16) uint32_t s_w[STAGES][RPB][kStrideU32];
        float s_part[8 * RPB * (WPB + 1)];
    } smem;

    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wp_lo = wp & 7, wp_hi = wp >> 3;
    const int nb = n_in / 32;
    const int n_chunks = n_in / 512;
    const int64_t rb = (int64_t) n_chunks * kChunkBytes;
    const int64_t x_col_words = (int64_t) nb * 9;
    const uint8_t* w0 = w_base + (int64_t) row0 * rb;

    const uint32_t* xg[CT];
    const uint32_t* x0[CT];
    const uint32_t* x1[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int cg = col0 + 8 * ct + g, c0 = col0 + 8 * ct + 2 * t;
        xg[ct] = cg < ncols ? x_base + (int64_t) cg * x_col_words : nullptr;
        x0[ct] = c0 < ncols ? x_base + (int64_t) c0 * x_col_words : nullptr;
        x1[ct] = c0 + 1 < ncols ? x_base + (int64_t) (c0 + 1) * x_col_words : nullptr;
    }

    float acc[CT][kChains][4] = {};
    constexpr float kZero[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto issue_chunk = [&](int chunk_idx, int stage) {
        if (chunk_idx >= n_chunks) return;
#pragma unroll
        for (int r = wp; r < RPB; r += WPB) {
            const uint8_t* src = w0 + (int64_t) r * rb + (int64_t) chunk_idx * kChunkBytes;
            uint8_t* dst = reinterpret_cast<uint8_t*>(smem.s_w[stage][r]);
            mx_cp_async_ca_16(dst + lane * 16, src + lane * 16);
            if (lane == 0) mx_cp_async_ca_16(dst + 512, src + 512);
        }
    };

#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
        issue_chunk(st, st);
        mx_cp_async_commit();
    }

    for (int ch = 0; ch < n_chunks; ++ch) {
        issue_chunk(ch + STAGES - 1, (ch + STAGES - 1) % STAGES);
        mx_cp_async_commit();
        mx_cp_async_wait<STAGES - 1>();
        __syncthreads();

        const int stage = ch % STAGES;
        constexpr int kSubIters = 16 / WPB;
#pragma unroll
        for (int si = 0; si < kSubIters; ++si) {
            const int u_in_chunk = wp + WPB * si;
            const int u = ch * 16 + u_in_chunk;
            const int sb = u_in_chunk >> 2;
            const int sub = u_in_chunk & 3;

            const uint32_t* ba = smem.s_w[stage][g] + sb * 33;
            const uint32_t wa0 = ba[1 + 8 * sub + t];
            const uint32_t wa1 = ba[1 + 8 * sub + 4 + t];
            uint32_t a0[4], a1[4];
            a0[0] = mxmma::e4m3x2_half2(wa0); a0[2] = mxmma::e4m3x2_half2(wa0 >> 16);
            a1[0] = mxmma::e4m3x2_half2(wa1); a1[2] = mxmma::e4m3x2_half2(wa1 >> 16);
            const float dwa = mxmma::ue8m0_f32((ba[0] >> (8 * sub)) & 0xffu);
            [[maybe_unused]] float dwb = 1.0f;
            if constexpr (RPB == 16) {
                const uint32_t* bb = smem.s_w[stage][8 + g] + sb * 33;
                const uint32_t wb0 = bb[1 + 8 * sub + t];
                const uint32_t wb1 = bb[1 + 8 * sub + 4 + t];
                a0[1] = mxmma::e4m3x2_half2(wb0); a0[3] = mxmma::e4m3x2_half2(wb0 >> 16);
                a1[1] = mxmma::e4m3x2_half2(wb1); a1[3] = mxmma::e4m3x2_half2(wb1 >> 16);
                dwb = mxmma::ue8m0_f32((bb[0] >> (8 * sub)) & 0xffu);
            } else {
                a0[1] = 0u; a0[3] = 0u;
                a1[1] = 0u; a1[3] = 0u;
            }

#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                if (ct > 0 && col0 + 8 * ct >= ncols) break;
                const uint32_t q0 = xg[ct] ? __ldg(xg[ct] + 9 * u + 1 + t) : 0u;
                const uint32_t q1 = xg[ct] ? __ldg(xg[ct] + 9 * u + 5 + t) : 0u;
                const float d0 = x0[ct] ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x0[ct] + 9 * u)))) : 0.0f;
                const float d1 = x1[ct] ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x1[ct] + 9 * u)))) : 0.0f;
                float c[4];
                uint32_t b00, b01, b10, b11;
                mxmma::s8x4_half2(q0, b00, b01);
                mxmma::s8x4_half2(q1, b10, b11);
                mxmma::mma_f16_k16(c, a0, b00, b01, kZero);
                mxmma::mma_f16_k16(c, a1, b10, b11, c);
                // Select accumulator chain with compile-time indices so acc stays in registers (zero local spill).
                const float s0 = __fmul_rn(d0, dwa), s1 = __fmul_rn(d1, dwa);
                const float s2 = __fmul_rn(d0, dwb), s3 = __fmul_rn(d1, dwb);
                if constexpr (WPB == 16) {
                    if ((ch & 1) == 0) {
                        acc[ct][0][0] = __fmaf_rn(s0, c[0], acc[ct][0][0]);
                        acc[ct][0][1] = __fmaf_rn(s1, c[1], acc[ct][0][1]);
                        if constexpr (RPB == 16) {
                            acc[ct][0][2] = __fmaf_rn(s2, c[2], acc[ct][0][2]);
                            acc[ct][0][3] = __fmaf_rn(s3, c[3], acc[ct][0][3]);
                        }
                    } else {
                        acc[ct][1][0] = __fmaf_rn(s0, c[0], acc[ct][1][0]);
                        acc[ct][1][1] = __fmaf_rn(s1, c[1], acc[ct][1][1]);
                        if constexpr (RPB == 16) {
                            acc[ct][1][2] = __fmaf_rn(s2, c[2], acc[ct][1][2]);
                            acc[ct][1][3] = __fmaf_rn(s3, c[3], acc[ct][1][3]);
                        }
                    }
                } else {
                    if ((ch & 1) == 0) {
                        acc[ct][si][0] = __fmaf_rn(s0, c[0], acc[ct][si][0]);
                        acc[ct][si][1] = __fmaf_rn(s1, c[1], acc[ct][si][1]);
                        if constexpr (RPB == 16) {
                            acc[ct][si][2] = __fmaf_rn(s2, c[2], acc[ct][si][2]);
                            acc[ct][si][3] = __fmaf_rn(s3, c[3], acc[ct][si][3]);
                        }
                    } else {
                        acc[ct][2 + si][0] = __fmaf_rn(s0, c[0], acc[ct][2 + si][0]);
                        acc[ct][2 + si][1] = __fmaf_rn(s1, c[1], acc[ct][2 + si][1]);
                        if constexpr (RPB == 16) {
                            acc[ct][2 + si][2] = __fmaf_rn(s2, c[2], acc[ct][2 + si][2]);
                            acc[ct][2 + si][3] = __fmaf_rn(s3, c[3], acc[ct][2 + si][3]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    mx_cp_async_wait<0>();

#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        if (ct > 0 && col0 + 8 * ct >= ncols) break;
        if (ct > 0) __syncthreads();
#pragma unroll
        for (int q = 0; q < kQ; ++q) {
            const int col = 2 * t + (q & 1), row = 8 * (q >> 1) + g;
            float val;
            if constexpr (WPB == 8)
                val = __fadd_rn(__fadd_rn(acc[ct][0][q], acc[ct][2][q]), __fadd_rn(acc[ct][1][q], acc[ct][3][q]));
            else
                val = __fadd_rn(acc[ct][0][q], acc[ct][1][q]);
            smem.s_part[(col * RPB + row) * (WPB + 1) + wp_hi * 8 + wp_lo] = val;
        }
        __syncthreads();
        for (int idx = tid; idx < 8 * RPB; idx += kThreads) {
            const int row = idx & (RPB - 1), col = idx / RPB;
            if (col0 + 8 * ct + col >= ncols) continue;
            const float* p = smem.s_part + (col * RPB + row) * (WPB + 1);
            float wv[8];
#pragma unroll
            for (int w = 0; w < 8; ++w)
                wv[w] = (WPB == 8) ? p[w] : __fadd_rn(p[w], p[8 + w]);
            const float r0 = __fadd_rn(__fadd_rn(wv[0], wv[4]), __fadd_rn(wv[2], wv[6]));
            const float r1 = __fadd_rn(__fadd_rn(wv[1], wv[5]), __fadd_rn(wv[3], wv[7]));
            y_out[(int64_t) (col0 + 8 * ct + col) * ld_y + row] = __fadd_rn(r0, r1);
        }
    }
#else
    (void) w_base; (void) x_base; (void) y_out; (void) n_in; (void) ld_y; (void) ncols;
    (void) row0; (void) col0; (void) tid;
    __trap();
#endif
}

}  // namespace mx_cpasync

}  // namespace basalt::kernels
