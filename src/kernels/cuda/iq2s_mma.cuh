// src/kernels/cuda/iq2s_mma.cuh - the IQ2_S mmvq kernel on int8 tensor cores, mirroring
// mmvq_iq2xs_mma_kernel.  Each 32-value sub-block has two 16-value halves with separate
// 4-bit scales (ls0, ls1), so one sub-block is two mma.sync m16n8k16 MMAs, the halves
// combined with SplitLs2::apply's arithmetic before the float accumulation.  The decode
// is Split<22>::load's, ported to return one 4-value group at a time.
#pragma once

#include "iq_kernels_mma_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {

template<int MT, bool Wide = false> struct M2sCfg {
    static constexpr int R = 16 * MT;                              // rows per block
    static constexpr int STAGES = MT == 1 ? 5 : 3;
    static constexpr int Seg = 2 * sizeof(block_iq2_s);            // two 256-value blocks per row
    static constexpr int Pitch = Wide ? (Seg + 12 + 15) / 16 * 16 : Seg;
    static constexpr int WBYTES = R * Pitch;                       // weight bytes of a slot
    static constexpr int SLOT = WBYTES + kGmCols * kM3ColWords * 4;
    static constexpr int RING = STAGES * SLOT;
    static constexpr int SMEM = RING + 1024 * sizeof(uint64_t);    // and the grid (1024 uint64)
};
static_assert(M2sCfg<2, true>::SMEM <= 48 * 1024 && M2sCfg<2>::SMEM <= 48 * 1024, "static shared memory");
static_assert(M2sCfg<1>::SMEM <= 48 * 1024, "static shared memory");
static_assert(sizeof(block_iq2_s) == 82, "the block this stages");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// d = A (16 x 16 s8, row) * B (16 x 8 s8, col), C = 0: the exact int32 dots of one 16-value half.
// The C fragment is the same m16n8 layout as m16n8k32: q = 0..3 -> (row g, col 2t), (row g, col
// 2t + 1), (row g + 8, col 2t), (row g + 8, col 2t + 1).  The A fragment: a[0] = row g's 4 values
// 4t..4t+3, a[1] = row g + 8's.
__device__ __forceinline__ void gm_mma16_s(int (&d)[4], const uint32_t (&a)[2], uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b0), "r"(0));
}
// The 4 values 16*half + 4t .. +3 of sub-block `ib` of the IQ2_S block at `bp` (in shared
// memory), sign-negated per byte: the 10-bit grid index is a byte of qs plus two bits of qh,
// the sign byte is in the second half of qs (Split<22>::load's layout).
__device__ __forceinline__ uint32_t iq2s_decode4(const uint8_t* bp, int ib, int t, int half,
                                                  const uint64_t* grid) {
    const int vg = half * 4 + t;                  // value-group 0..7
    const int l0 = 2 * (vg >> 1);                 // Split<22>::load's loop index
    const uint32_t qs_packed = get_int_b2(bp + 2, ib);
    const uint32_t qh = bp[66 + ib];
    const uint32_t signs_packed_32 = get_int_b2(bp + 2, 8 + ib);
    const uint32_t idx = packed_byte(qs_packed, l0 / 2) | ((qh << (8 - l0)) & 0x300);
    const uint32_t sgn = packed_byte(signs_packed_32, l0 / 2);
    const uint32_t gv = (uint32_t) (grid[idx] >> (32 * (vg & 1)));
    const uint32_t signs = (vg & 1)
        ? __vcmpne4(((sgn & 0x30) << 3) | ((sgn & 0xC0) << 17), 0)
        : __vcmpne4(((sgn & 0x03) << 7) | ((sgn & 0x0C) << 21), 0);
    return __vsub4(gv ^ signs, signs);   // per byte: negate where the sign bit is set
}
// One slot for warp w: blocks 2c and 2c + 1, sub-block w of each, i.e. the lanes L = w + 8 (kbx % 4)
// held in acc[.][IIB + s] (IIB = 2 (c & 1)).  C fragment q: row 16 mt + g (q < 2) or + 8, column 2 t + (q & 1).
template<int MT, bool Wide, int IIB>
__device__ __forceinline__ void m2s_slot(float (&acc)[MT][4][4], const uint8_t* slot, const uint64_t* s_grid,
                                         int ncols, int w, int g, int t, int c, int rb) {
    using C = M2sCfg<MT, Wide>;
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
            float dw[2];
            int ls0[2], ls1[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int pad = Wide ? (g * rb + c * C::Seg) & 15 : 0;
                const uint8_t* bp = slot + (16 * mt + 8 * h + g) * C::Pitch + pad + (C::Seg / 2) * s;
                dw[h] = __half2float(*(const __half*) bp);
                const uint8_t sc = bp[74 + w];
                ls0[h] = sc & 0x0F;
                ls1[h] = sc >> 4;
                a0[h] = iq2s_decode4(bp, w, t, 0, s_grid);
                a1[h] = iq2s_decode4(bp, w, t, 1, s_grid);
            }
            int si0[4], si1[4];
            gm_mma16_s(si0, a0, b0);
            gm_mma16_s(si1, a1, b1);
#pragma unroll
            for (int q = 0; q < 4; ++q) {   // SplitLs2::apply's combine on the two halves' dots
                const int sumi = (si0[q] * ls0[q >> 1] + si1[q] * ls1[q >> 1] + (si0[q] + si1[q]) / 2) / 4;
                const float d = dw[q >> 1] * ((q & 1) ? d8b : d8a);
                acc[mt][IIB + s][q] += d * sumi;
            }
        }
    }
}
#endif

template<int MT, bool Wide = false>
__global__ void __launch_bounds__(256, 2) mmvq_iq2s_mma_kernel(const uint8_t* __restrict__ W, size_t rb,
                                                                const block_q8_1* __restrict__ X,
                                                                float* __restrict__ y, int n_in, int n_out,
                                                                int ncols, int ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using C = M2sCfg<MT, Wide>;
    __shared__ __align__(16) uint8_t s_m2[C::SMEM];
    uint64_t* s_grid = (uint64_t*) (s_m2 + C::RING);
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    for (int i = tid; i < 1024; i += 256) s_grid[i] = iq2s_grid[i];
    const int row0 = blockIdx.x * C::R;
    const int nch = n_in / 512;
    const int last = n_out - 1;   // rows past n_out stage a valid row, never stored
    const uint8_t* xb = (const uint8_t*) X;
    const size_t col_bytes = (size_t) (n_in / 32) * 36;
    const bool w4 = (((size_t) W | rb) & 3) == 0;   // every row 4-byte aligned (rb is a multiple of 4 here)
    const bool x16 = ((size_t) xb & 15) == 0;       // then so is every run of 16 q8_1 blocks
    auto issue_w = [&](int c) {
        uint8_t* d = s_m2 + (c % C::STAGES) * C::SLOT;
        const uint8_t* src = W + (size_t) c * C::Seg;
        if constexpr (Wide) {
            // Half a warp per row. The row and segment offsets are multiples of four.
            // Each group of eight rows has identical leading padding across its m16 fragments.
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int rr = tid / 16 + 16 * mt, i = tid % 16;
                const int pad = (rr * (int) rb + c * C::Seg) & 15;
                const int left = pad + C::Seg - i * 16;
                if (left > 0) {
                    const uint8_t* p = src + (size_t) (row0 + rr) * rb - pad + i * 16;
                    const unsigned addr = (unsigned) __cvta_generic_to_shared(d + rr * C::Pitch + i * 16);
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                                 :: "r"(addr), "l"(p), "r"(min(left, 16)) : "memory");
                }
            }
        } else if (w4) {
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
        uint8_t* d = s_m2 + (c % C::STAGES) * C::SLOT + C::WBYTES;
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
    // weights (constant) before pdl_wait, activations after it; group 0 holds all of the first weights
#pragma unroll
    for (int c = 0; c < C::STAGES - 1; ++c)
        if (c < nch) issue_w(c);
    pdl_wait();
#pragma unroll
    for (int c = 0; c < C::STAGES - 1; ++c) {
        if (c < nch) issue_x(c);
        gm_commit();
    }
    float acc[MT][4][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[mt][i][q] = 0.0f;
    for (int c = 0; c < nch; ++c) {
        gm_wait<C::STAGES - 2>();   // slot c is here (this thread's copies) ...
        __syncthreads();            // ... and everyone's; slot (c - 1) % STAGES is free again
        if (c + C::STAGES - 1 < nch) {
            issue_w(c + C::STAGES - 1);
            issue_x(c + C::STAGES - 1);
        }
        gm_commit();
        const uint8_t* slot = s_m2 + (c % C::STAGES) * C::SLOT;
        if (c & 1) m2s_slot<MT, Wide, 2>(acc, slot, s_grid, ncols, w, g, t, c, (int) rb);
        else m2s_slot<MT, Wide, 0>(acc, slot, s_grid, ncols, w, g, t, c, (int) rb);
    }
    gm_wait<0>();
    __syncthreads();
    float* s_part = (float*) s_m2;   // [column][row][9]: warp w's sum at w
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
            y[(size_t) col * ld + row0 + row] = d0 + d1;
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();   // the host launches it only where device code for the tensor-core instructions was built
#endif
}

}  // namespace
}  // namespace basalt::kernels
