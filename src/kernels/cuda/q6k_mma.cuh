// src/kernels/cuda/q6k_mma.cuh - the Q6_K mmvq kernel on int8 tensor cores, mirroring
// mmvq_q4k_mma_kernel's ring-buffer structure.  Each 32-value group is two mma.sync
// m16n8k16 MMAs (one per 16-value half, each with its own signed int8 scale), the halves
// combined in int32 before the float accumulation.  Q6_K has no dmin/min term, so there is
// no staged sum(q8).  Staging is the non-Wide 4-byte path: the 210-byte blocks make Seg
// 420 (4 mod 16), so 16-byte cp.async would need a pad-dependent over-read.
#pragma once

#include "iq_kernels_mma_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {

template<int MT, bool Wide = false> struct K6Cfg {
    static constexpr int R = 16 * MT;                              // rows per block
    static constexpr int STAGES = MT == 1 ? 4 : 2;
    static constexpr int Seg = 2 * sizeof(block_q6_K);             // two 256-value blocks per row
    static constexpr int Pitch = Seg;                              // non-Wide staging only
    static constexpr int WBYTES = R * Pitch;                       // weight bytes of a slot
    static constexpr int SLOT = WBYTES + kGmCols * kM3ColWords * 4;
    static constexpr int RING = STAGES * SLOT;
    static constexpr int SMEM = RING;                              // no staged q8 code sums
};
static_assert(K6Cfg<2>::SMEM <= 48 * 1024 && K6Cfg<1>::SMEM <= 48 * 1024, "static shared memory");
static_assert(sizeof(block_q6_K) == 210, "the block this stages");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// d = A (16 x 16 s8, row) * B (16 x 8 s8, col), C = 0: the exact int32 dot of one
// 16-value half.  The C fragment is the m16n8 layout; the A fragment: a[0] = row g's 4
// values 4t..4t+3, a[1] = row g + 8's; the B word covers K values 4t..4t+3 of the half.
__device__ __forceinline__ void gm_mma16_k6(int (&d)[4], const uint32_t (&a)[2], uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b0), "r"(0));
}
// Row `bp` (a Q6_K block in shared memory), 32-value group `w` (0..7), 16-value half `h`:
// the A fragment word (the 4 signed 6-bit codes at 4t..4t+3) and the half's signed int8
// scale.  The 128-element half is w >> 2, the group within it w & 3: ql byte
// (w>>2)*64 + (w&1)*32 + 16*h + 4t + k takes the low nibble (w&2 == 0) or high nibble,
// qh byte (w>>2)*32 + 16*h + 4t + k the 2-bit field at bits 2*(w&3).  The signed code is
// the low 5 bits plus the sign extension of the 6th bit.
__device__ __forceinline__ void q6k_decode(const uint8_t* bp, int w, int t, int h, uint32_t& word, int& sc) {
    const uint8_t* ql = bp;                    // 128 bytes: the low nibbles
    const uint8_t* qh = bp + 128;              // 64 bytes: the high 2 bits
    const int8_t* scales = (const int8_t*) (bp + 192);   // 16 signed scales
    const int p = w & 3, half128 = w >> 2;
    const int ql_base = half128 * 64 + (p & 1) * 32 + 16 * h + 4 * t;
    const int qh_base = half128 * 32 + 16 * h + 4 * t;
    const int nib_shift = (p & 2) ? 4 : 0;
    uint32_t lo = 0, hi5 = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        lo |= (uint32_t) ((ql[ql_base + k] >> nib_shift) & 0xF) << (8 * k);
        hi5 |= (uint32_t) ((qh[qh_base + k] >> (2 * p)) & 3) << (4 + 8 * k);
    }
    word = (lo | (hi5 & 0x10101010u)) + ((~hi5) & 0x20202020u) * 7u;
    sc = scales[half128 * 8 + 2 * p + h];
}
// One slot for warp w: blocks 2c and 2c + 1, 32-value group w of each, i.e. the lanes
// L = w + 8 (kbx % 4) held in acc[.][IIB + s] (IIB = 2 (c & 1)).  C fragment q: row
// 16 mt + g (q < 2) or + 8, column 2 t + (q & 1).
template<int MT, bool Wide, int IIB>
__device__ __forceinline__ void k6_slot(float (&acc)[MT][4][4], const uint8_t* slot, int ncols, int w, int g,
                                        int t, int c, int rb) {
    using C = K6Cfg<MT, Wide>;
    const uint32_t* sx = (const uint32_t*) (slot + C::WBYTES);
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int k = 8 * s + w;   // the slot's q8_1 block
        uint32_t b0 = 0, b1 = 0;
        if (g < ncols) {
            const uint32_t* xp = sx + g * kM3ColWords + 9 * k;
            b0 = xp[1 + t];   // the first 16 K values: codes 4t..4t+3
            b1 = xp[5 + t];   // the last 16: codes 16+4t..19+4t
        }
        const float d8a = 2 * t < ncols ? __low2float(*(const half2*) (sx + (2 * t) * kM3ColWords + 9 * k)) : 0.0f;
        const float d8b =
            2 * t + 1 < ncols ? __low2float(*(const half2*) (sx + (2 * t + 1) * kM3ColWords + 9 * k)) : 0.0f;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            uint32_t a0[2], a1[2];   // the two halves' A fragments: [0] row g, [1] row g + 8
            int sc0[2], sc1[2];
            float d[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint8_t* bp = slot + (16 * mt + 8 * h + g) * C::Pitch + (C::Seg / 2) * s;
                d[h] = __half2float(*(const __half*) (bp + 208));   // d is last
                q6k_decode(bp, w, t, 0, a0[h], sc0[h]);
                q6k_decode(bp, w, t, 1, a1[h], sc1[h]);
            }
            int si0[4], si1[4];
            gm_mma16_k6(si0, a0, b0);
            gm_mma16_k6(si1, a1, b1);
#pragma unroll
            for (int q = 0; q < 4; ++q) {   // the two halves' dots, combined in int32
                const int si = sc0[q >> 1] * si0[q] + sc1[q >> 1] * si1[q];
                const float d8 = (q & 1) ? d8b : d8a;
                acc[mt][IIB + s][q] += d[q >> 1] * d8 * (float) si;
            }
        }
    }
}
#endif

template<int MT, bool Wide = false>
__global__ void __launch_bounds__(256, 2) mmvq_q6k_mma_kernel(const uint8_t* __restrict__ W, size_t rb,
                                                               const block_q8_1* __restrict__ X,
                                                               float* __restrict__ y, int n_in, int n_out,
                                                               int ncols, int ld, int nc, bool split) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using C = K6Cfg<MT, Wide>;
    __shared__ __align__(16) uint8_t s_k6[C::SMEM];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.x * C::R;
    // split_k: this CTA owns the nc chunks starting at blockIdx.y * nc (the last CTA may own none).
    const int c0 = blockIdx.y * nc, kend = min(c0 + nc, n_in / 512);
    if (c0 >= n_in / 512) return;
    const int last = n_out - 1;   // rows past n_out stage a valid row, never stored
    const uint8_t* xb = (const uint8_t*) X;
    const size_t col_bytes = (size_t) (n_in / 32) * 36;
    const bool w4 = (((size_t) W | rb) & 3) == 0;   // every row 4-byte aligned (rb is a multiple of 4 here)
    const bool x16 = ((size_t) xb & 15) == 0;       // then so is every run of 16 q8_1 blocks
    auto issue_w = [&](int c) {
        uint8_t* d = s_k6 + (c % C::STAGES) * C::SLOT;
        const uint8_t* src = W + (size_t) c * C::Seg;
        if (w4) {
            for (int q = tid; q < C::R * (C::Seg / 4); q += 256) {
                const int rr = q / (C::Seg / 4), wq = q - rr * (C::Seg / 4);
                gm_cp4(d + rr * C::Seg + 4 * wq, src + (size_t) min(row0 + rr, last) * rb + 4 * wq);
            }
        } else {
            for (int q = tid; q < C::R * (C::Seg / 2); q += 256) {
                const int rr = q / (C::Seg / 2), wq = q - rr * (C::Seg / 2);
                *(uint16_t*) (d + rr * C::Seg + 2 * wq) =
                    *(const uint16_t*) (src + (size_t) min(row0 + rr, last) * rb + 2 * wq);
            }
        }
    };
    auto issue_x = [&](int c) {
        uint8_t* d = s_k6 + (c % C::STAGES) * C::SLOT + C::WBYTES;
        const uint8_t* src = xb + (size_t) c * 576;
        if (Wide || x16) {
            for (int q = tid; q < ncols * 36; q += 256) {
                const int cc = q / 36, wq = q - cc * 36;
                gm_cp16(d + cc * (kM3ColWords * 4) + 16 * wq, src + cc * col_bytes + 16 * wq);
            }
        } else {
            for (int q = tid; q < ncols * 144; q += 256) {
                const int cc = q / 144, wq = q - cc * 144;
                gm_cp4(d + cc * (kM3ColWords * 4) + 4 * wq, src + cc * col_bytes + 4 * wq);
            }
        }
    };
    // weights (constant) before pdl_wait, activations after it; group 0 holds all of the first weights.
    // Commit STAGES - 1 groups unconditionally so gm_wait<STAGES - 2> forces chunk c0 to land.
#pragma unroll
    for (int c = c0; c < c0 + C::STAGES - 1; ++c)
        if (c < kend) issue_w(c);
    pdl_wait();
#pragma unroll
    for (int c = c0; c < c0 + C::STAGES - 1; ++c) {
        if (c < kend) issue_x(c);
        gm_commit();
    }
    float acc[MT][4][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[mt][i][q] = 0.0f;
    for (int c = c0; c < kend; ++c) {
        gm_wait<C::STAGES - 2>();   // slot c is here (this thread's copies) ...
        __syncthreads();            // ... and everyone's; slot (c - 1) % STAGES is free again
        if (c + C::STAGES - 1 < kend) {
            issue_w(c + C::STAGES - 1);
            issue_x(c + C::STAGES - 1);
        }
        gm_commit();
        const uint8_t* slot = s_k6 + (c % C::STAGES) * C::SLOT;
        if (c & 1) k6_slot<MT, Wide, 2>(acc, slot, ncols, w, g, t, c, (int) rb);
        else k6_slot<MT, Wide, 0>(acc, slot, ncols, w, g, t, c, (int) rb);
    }
    gm_wait<0>();
    __syncthreads();
    float* s_part = (float*) s_k6;   // [column][row][9]: warp w's sum at w
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int q = 0; q < 4; ++q) {   // the butterfly's steps 16 (L and L + 16) and 8
            const int row = 16 * mt + 8 * (q >> 1) + g, col = 2 * t + (q & 1);
            const float lo = acc[mt][0][q] + acc[mt][2][q];
            const float hi = acc[mt][1][q] + acc[mt][3][q];
            s_part[(col * C::R + row) * 9 + w] = lo + hi;
        }
    __syncthreads();
    {   // steps 4, 2 and 1: lanes 0..7 -> 0..3 -> 0..1 -> 0
        const int row = tid % C::R, col = tid / C::R;
        if (col < ncols && row0 + row < n_out) {
            const float* p = s_part + (col * C::R + row) * 9;
            const float c0 = p[0] + p[4], c1 = p[1] + p[5], c2 = p[2] + p[6], c3 = p[3] + p[7];
            const float d0 = c0 + c2, d1 = c1 + c3;
            if (split) atomicAdd(&y[(size_t) col * ld + row0 + row], d0 + d1);
            else y[(size_t) col * ld + row0 + row] = d0 + d1;
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();   // the host launches it only where device code for the tensor-core instructions was built
#endif
}

}  // namespace
}  // namespace basalt::kernels
