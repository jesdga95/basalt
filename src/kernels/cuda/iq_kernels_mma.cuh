// src/kernels/cuda/iq_kernels_mma.cuh - the IQ3_XXS gate/up kernel and the IQ3_S mmvq kernel of iq_kernels.cu, both
// on the int8 tensor cores.
#pragma once

#include "iq_kernels_multi.cuh"

#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

#include <cstdint>
#include <type_traits>

namespace basalt::kernels {
namespace {

// ---------------------------------------------------------------- IQ3_XXS gate/up on int8 tensor cores
// Per 32-value sub-block k the integer dot of a weight row and an entry's q8_1 block is exact in int32 whichever
// instruction computes it, so mma.sync m16n8k32 s8 takes it for 16 rows x 8 entries at once (A: the signed grid
// values, decoded once per row and sub-block straight into fragments; B: the entries' q8_1 codes; C starts at 0).
// The rest is Split<18>::apply's arithmetic on that integer, and the float terms are summed in row_dot_multi's
// order: the reference's lane L adds the terms k = L, L + 32, L + 64 in turn and the warp butterfly then adds the
// lanes' sums.  Here warp w holds lanes L = w, w + 8, w + 16, w + 24 (the sub-blocks k with k % 8 == w), adds each
// lane's terms in the same order with the same expression, and does the butterfly's first two steps; the block does
// the last three.  So the output is BITWISE native_gu_multi_kernel's (native_grouped_parity checks it).
//
// A block owns 32 consecutive gate or up rows of one group at a time and walks K in chunks of two 256-value blocks
// (196 bytes per row), cp.async'd kGmStages - 1 chunks ahead; the group's entries are staged 8 at a time with each
// q8_1 scale already a float.
constexpr int kGmRows = 32;                           // gate or up rows per block: two m16 tiles
constexpr int kGmCols = 8;                            // entries per pass: the mma's n8
constexpr int kGmStages = 3;                          // weight chunks in the ring
constexpr int kGmSeg = 2 * 98;                        // bytes of a row per chunk: two IQ3_XXS blocks
constexpr int kGmChunk = kGmRows * kGmSeg;            // bytes per ring slot
static_assert(sizeof(block_iq3_xxs) == 98, "the IQ3_XXS block this decodes");
static_assert(kGmCols * kGmRows * 9 * 4 <= kGmStages * kGmChunk, "the partial sums reuse the ring");

// shared memory: the ring, the grid, then kGmCols entries of 9 * n_embd / 32 words each + 4 (no bank conflicts on
// the B fragment loads: the entries' strides fall 4 banks apart)
size_t gu_mma_smem(int64_t n_embd) {
    return (size_t) kGmStages * kGmChunk + 256 * sizeof(uint32_t) +
           (size_t) kGmCols * (size_t) (9 * (n_embd / 32) + 4) * sizeof(uint32_t);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void gm_cp4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src)
                 : "memory");
}
__device__ __forceinline__ void gm_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template<int N> __device__ __forceinline__ void gm_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
// d = A (16 x 32 s8, row) * B (32 x 8 s8, col), C = 0: the exact int32 dots
__device__ __forceinline__ void gm_mma(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}
// the 4 sign bits of grid word w (0..7) of a sub-block: group w / 2's 7 bits with their parity as bit 7
// (unpack_ksigns), bits 4 (w & 1) .. 4 (w & 1) + 3
__device__ __forceinline__ uint32_t gm_sign_nib(uint32_t aux, int w) {
    const uint32_t v = (aux >> (7 * (w >> 1))) & 127u;
    const uint32_t s = v ^ ((__popc(v) & 1u) << 7);
    return (s >> (4 * (w & 1))) & 15u;
}
// a grid word with byte j negated where bit j of `nib` is set: (g ^ 0xff) + 1 per byte, no carry out of a byte as
// every grid value is >= 1 - the bytes __vsub4(g ^ m, m) gives
__device__ __forceinline__ uint32_t gm_signed(uint32_t g, uint32_t nib) {
    const uint32_t b = (nib * 0x204081u) & 0x01010101u;   // bit j of nib to bit 0 of byte j
    const uint32_t m = (b << 8) - b;                      // 0xff in those bytes
    return (g ^ m) + b;
}
// Row `bp` (an IQ3_XXS block in shared memory, 2-byte aligned), sub-block ib: grid words t and 4 + t (values
// 4t..4t+3 and 16+4t..16+4t+3, the A fragment's), the 4-bit scale and the block scale
__device__ __forceinline__ void gm_decode(const uint8_t* bp, int ib, int t, const uint32_t* grid, uint32_t& lo,
                                          uint32_t& hi, int& ls, float& dw) {
    const uint16_t* a16 = (const uint16_t*) (bp + 66 + 4 * ib);
    const uint32_t aux = (uint32_t) a16[0] | ((uint32_t) a16[1] << 16);
    lo = gm_signed(grid[bp[2 + 8 * ib + t]], gm_sign_nib(aux, t));
    hi = gm_signed(grid[bp[6 + 8 * ib + t]], gm_sign_nib(aux, 4 + t));
    ls = (int) (aux >> 28);
    dw = __half2float(*(const __half*) bp);
}
// Chunk c (ring slot `ring`) for warp w: sub-blocks k = 16c + w and 16c + 8 + w, i.e. the reference lanes
// L = k % 32 = w + 8 ((2c + s) % 4), held in acc[.][IIB + s] (IIB = 2 (c & 1)).
template<int IIB>
__device__ __forceinline__ void gm_chunk(float (&acc)[2][4][4], const uint8_t* ring, const uint32_t* s_grid,
                                         const uint32_t* s_x, int xs, int c, int ne, int w, int g, int t) {
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int k = 16 * c + 8 * s + w;
        uint32_t b0 = 0, b1 = 0;
        if (g < ne) {
            const uint32_t* xp = s_x + g * xs + 9 * k;
            b0 = xp[1 + t];
            b1 = xp[5 + t];
        }
        const float d8a = 2 * t < ne ? __uint_as_float(s_x[(2 * t) * xs + 9 * k]) : 0.0f;
        const float d8b = 2 * t + 1 < ne ? __uint_as_float(s_x[(2 * t + 1) * xs + 9 * k]) : 0.0f;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            uint32_t a[4];
            int ls[2];
            float dw[2];
#pragma unroll
            for (int h = 0; h < 2; ++h)
                gm_decode(ring + (16 * mt + 8 * h + g) * kGmSeg + 98 * s, w, t, s_grid, a[h], a[2 + h], ls[h], dw[h]);
            int si[4];
            gm_mma(si, a, b0, b1);
#pragma unroll
            for (int q = 0; q < 4; ++q) {   // C: rows g (q < 2) and g + 8, entries 2t + (q & 1)
                int sumi = si[q];
                sumi = (ls[q >> 1] * sumi + sumi / 2) / 2;
                const float d = dw[q >> 1] * ((q & 1) ? d8b : d8a);
                acc[mt][IIB + s][q] += d * sumi;
            }
        }
    }
}
#endif

__global__ void __launch_bounds__(256, 2) native_gu_mma_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                               const int32_t* __restrict__ grp_start,
                                                               const int32_t* __restrict__ n_groups,
                                                               const int32_t* __restrict__ ent_tok,
                                                               const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                               float* __restrict__ gate, float* __restrict__ up) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    extern __shared__ __align__(16) uint8_t s_gm[];
    uint8_t* s_ring = s_gm;
    uint32_t* s_grid = (uint32_t*) (s_gm + kGmStages * kGmChunk);
    uint32_t* s_x = s_grid + 256;
    float* s_part = (float*) s_gm;   // after a pass's K loop: [entry][row][9] (warp w's sum at w)
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    s_grid[tid] = iq3xxs_grid[tid];  // visible from the first barrier of the K loop
    const int row0 = blockIdx.x * kGmRows;                   // 0 .. 2*n_ff, a tile of gate or of up rows
    const bool is_up = row0 >= (int) L.n_ff;
    const int r0 = is_up ? row0 - (int) L.n_ff : row0;
    float* dst = is_up ? up : gate;
    const size_t w_off = (is_up ? L.up_off : 0) + (size_t) r0 * L.gu_row;
    const int xb = (int) (L.n_embd / 32), xw = 9 * xb, xs = xw + 4;
    const int nch = (int) (L.n_embd / 512);
    for (int gi = blockIdx.y; gi < ng; gi += gridDim.y) {   // the group stride, as native_gu_kernel
        const uint8_t* wbase = (const uint8_t*) grp_ptr[gi] + w_off;
        const bool al4 = ((size_t) wbase & 3) == 0;
        const int e0 = grp_start[gi], e1 = grp_start[gi + 1];
        for (int e = e0; e < e1; e += kGmCols) {
            const int ne = min(kGmCols, e1 - e);
            // chunk c into its ring slot: 4-byte cp.async (the rows are 4-byte aligned when the blob is), else
            // 2-byte copies
            auto issue = [&](int c) {
                uint8_t* d = s_ring + (c % kGmStages) * kGmChunk;
                const uint8_t* src = wbase + (size_t) c * kGmSeg;
                if (al4) {
                    for (int q = tid; q < kGmRows * (kGmSeg / 4); q += 256) {
                        const int rr = q / (kGmSeg / 4), wq = q - rr * (kGmSeg / 4);
                        gm_cp4(d + rr * kGmSeg + 4 * wq, src + (size_t) rr * L.gu_row + 4 * wq);
                    }
                } else {
                    for (int q = tid; q < kGmRows * (kGmSeg / 2); q += 256) {
                        const int rr = q / (kGmSeg / 2), wq = q - rr * (kGmSeg / 2);
                        *(uint16_t*) (d + rr * kGmSeg + 2 * wq) =
                            *(const uint16_t*) (src + (size_t) rr * L.gu_row + 2 * wq);
                    }
                }
            };
#pragma unroll
            for (int c = 0; c < kGmStages - 1; ++c) {
                if (c < nch) issue(c);
                gm_commit();
            }
            for (int c = 0; c < ne; ++c) {   // the entries' q8_1 rows, the scale word as the float __low2float gives
                const uint32_t* xsrc = (const uint32_t*) (xq + (size_t) ent_tok[e + c] * xb);
                uint32_t* xd = s_x + c * xs;
                for (int i = tid; i < xw; i += 256) {
                    uint32_t v = xsrc[i];
                    if (i % 9 == 0) v = __float_as_uint(__half2float(__ushort_as_half((unsigned short) (v & 0xFFFFu))));
                    xd[i] = v;
                }
            }
            float acc[2][4][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int q = 0; q < 4; ++q) acc[mt][i][q] = 0.0f;
            for (int c = 0; c < nch; ++c) {
                gm_wait<kGmStages - 2>();   // chunk c is here (this thread's copies) ...
                __syncthreads();            // ... and everyone's; slot (c - 1) % kGmStages is free again
                if (c + kGmStages - 1 < nch) issue(c + kGmStages - 1);
                gm_commit();
                const uint8_t* ring = s_ring + (c % kGmStages) * kGmChunk;
                if (c & 1) gm_chunk<2>(acc, ring, s_grid, s_x, xs, c, ne, w, g, t);
                else gm_chunk<0>(acc, ring, s_grid, s_x, xs, c, ne, w, g, t);
            }
            gm_wait<0>();
            __syncthreads();
            // the butterfly's first two steps in the warp: (L + (L + 16)) for L = w and L = w + 8, then their sum
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int row = 16 * mt + 8 * (q >> 1) + g, col = 2 * t + (q & 1);
                    const float lo = acc[mt][0][q] + acc[mt][2][q];
                    const float hi = acc[mt][1][q] + acc[mt][3][q];
                    s_part[(col * kGmRows + row) * 9 + w] = lo + hi;
                }
            __syncthreads();
            {   // its last three: lanes 0..7 -> 0..3 -> 0..1 -> 0
                const int row = tid & (kGmRows - 1), col = tid / kGmRows;
                if (col < ne) {
                    const float* p = s_part + (col * kGmRows + row) * 9;
                    const float c0 = p[0] + p[4], c1 = p[1] + p[5], c2 = p[2] + p[6], c3 = p[3] + p[7];
                    const float d0 = c0 + c2, d1 = c1 + c3;
                    dst[(size_t) (e + col) * L.n_ff + r0 + row] = d0 + d1;
                }
            }
            __syncthreads();   // the ring and the entries are free for the next pass
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();   // the host launches it only where device code for the tensor-core instructions was built
#endif
}

// Each warp takes one 32-value group. Both n8 tiles use the same A registers.
// The four partial sums preserve the scalar IQ3 accumulation order.
constexpr int kM3ColWords = 148;
template<int TY, int MT, int NT, bool FAST_CP16 = false> struct M3Cfg {
    using Block = std::conditional_t<TY == 21, block_iq3_s, std::conditional_t<TY == 18, block_iq3_xxs,
                  std::conditional_t<TY == 12, block_q4_K, block_q5_K>>>;
    static constexpr int R = 16 * MT;
    static constexpr int SEG = 2 * sizeof(Block);
    static constexpr int COLS = NT * kGmCols;
    static constexpr int STAGES = (MT == 2 && NT == 2) ? 2 : (TY == 21 && MT == 1 && NT == 1 ? 5 : 3);
    static constexpr int PITCH = FAST_CP16 && (TY == 18 || TY == 21) ? ((SEG + 12 + 15) / 16) * 16 : SEG;
    static constexpr int WBYTES = R * PITCH;
    static constexpr int SLOT = WBYTES + COLS * kM3ColWords * 4;
    static constexpr int RING = STAGES * SLOT;
    static constexpr int GRID = TY == 21 ? 512 : TY == 18 ? 256 : 0;
    static constexpr int SMEM = RING + GRID * 4;
    static_assert(!FAST_CP16 || (MT == 2 && NT == 2));
    static_assert(SMEM <= 48 * 1024 && SLOT % 16 == 0 && WBYTES % 16 == 0);
    static_assert(COLS * R * 9 * 4 <= RING);
};
static_assert(sizeof(block_iq3_s) == 110 && sizeof(block_q8_1) == 36);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void gm_cp16(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src) : "memory");
}
__device__ __forceinline__ void gm_cp16_z(void* dst, const void* src, int src_size) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "r"(src_size) : "memory");
}
// Row `bp` (an IQ3_S block in shared memory, 2-byte aligned), sub-block ib: the signed grid words t and 4 + t (values
// 4t..4t+3 and 16+4t..16+4t+3, the A fragment's; sign bit v of the sub-block's 32 is value v's), the integer scale
// and the block scale
__device__ __forceinline__ void m3_decode(const uint8_t* bp, int ib, int t, const uint32_t* grid, uint32_t& lo,
                                          uint32_t& hi, int& ls, float& dw) {
    const uint32_t qh = bp[66 + ib];
    const uint16_t* s16 = (const uint16_t*) (bp + 74 + 4 * ib);
    const uint32_t sg = (uint32_t) s16[0] | ((uint32_t) s16[1] << 16);
    lo = gm_signed(grid[bp[2 + 8 * ib + t] | (((qh >> t) & 1u) << 8)], (sg >> (4 * t)) & 15u);
    hi = gm_signed(grid[bp[6 + 8 * ib + t] | (((qh >> (4 + t)) & 1u) << 8)], (sg >> (16 + 4 * t)) & 15u);
    ls = 1 + 2 * ((bp[106 + ib / 2] >> (4 * (ib & 1))) & 0x0F);
    dw = __half2float(*(const __half*) bp);
}
template<int TY>
__device__ __forceinline__ void mk_decode(const uint8_t* bp, int w, int t, uint32_t& lo, uint32_t& hi,
                                          int& sc, float& d, float& dm) {
    using Block = typename M3Cfg<TY, 1, 1>::Block;
    const auto* b = reinterpret_cast<const Block*>(bp);
    const int shift = 4 * (w & 1);
    const uint8_t* qs = b->qs + 32 * (w / 2) + 4 * t;
    lo = (get_int_b4(qs, 0) >> shift) & 0x0f0f0f0f;
    hi = (get_int_b4(qs, 4) >> shift) & 0x0f0f0f0f;
    if constexpr (TY == 13) {
        lo |= ((get_int_b4(b->qh, t) >> w) & 0x01010101) << 4;
        hi |= ((get_int_b4(b->qh, 4 + t) >> w) & 0x01010101) << 4;
    }
    uint16_t aux[2];
    k_scale_min(b->scales, w & ~1, aux);
    sc = (aux[0] >> (8 * (w & 1))) & 63;
    d = __low2float(b->dm);
    dm = __high2float(b->dm) * ((aux[1] >> (8 * (w & 1))) & 63);
}

template<int TY, int MT, int NT, bool FAST_CP16, int IIB>
__device__ __forceinline__ void m3_slot(float (&acc)[MT][NT][4][4], const uint8_t* slot,
                                        const uint32_t* s_grid, int w, int g, int t, int rb_mod16,
                                        int c_seg_mod16) {
    using C = M3Cfg<TY, MT, NT, FAST_CP16>;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const uint32_t* sx = reinterpret_cast<const uint32_t*>(slot + C::WBYTES) + 9 * (8 * s + w);
        // The activation fragment and the K-quant row sum depend only on the column, not on the row tile: load and
        // sum them once for all MT tiles (MT=2 would otherwise re-read shared memory and redo the reductions).
        uint32_t b0[NT], b1[NT];
        float d8a[NT], d8b[NT];
        int sx8v[NT][2];
#pragma unroll
        for (int ct = 0; ct < NT; ++ct) {
            const uint32_t* x = sx + ct * kGmCols * kM3ColWords;
            const uint32_t* xp = x + g * kM3ColWords;
            b0[ct] = xp[1 + t];
            b1[ct] = xp[5 + t];
            d8a[ct] = __low2float(*reinterpret_cast<const half2*>(x + (2 * t) * kM3ColWords));
            d8b[ct] = __low2float(*reinterpret_cast<const half2*>(x + (2 * t + 1) * kM3ColWords));
            if constexpr (TY == 12 || TY == 13) {
                // ds.y is the rounded pre-quantization sum. The scalar K-quants use sum(q8) * ds.x.
                int sum = ggml_cuda_dp4a(0x01010101, (int) b1[ct], ggml_cuda_dp4a(0x01010101, (int) b0[ct], 0));
                sum += __shfl_xor_sync(0xffffffff, sum, 1);
                sum += __shfl_xor_sync(0xffffffff, sum, 2);
                sx8v[ct][0] = __shfl_sync(0xffffffff, sum, 8 * t);
                sx8v[ct][1] = __shfl_sync(0xffffffff, sum, 8 * t + 4);
            }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            uint32_t a[4];
            int ls[2];
            float dw[2], dm[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int rr = 16 * mt + 8 * h + g;
                int pad = 0;
                if constexpr (FAST_CP16) pad = (rr * rb_mod16 + c_seg_mod16) & 15;
                const uint8_t* bp = slot + rr * C::PITCH + pad + (C::SEG / 2) * s;
                if constexpr (TY == 21) m3_decode(bp, w, t, s_grid, a[h], a[2 + h], ls[h], dw[h]);
                if constexpr (TY == 18) gm_decode(bp, w, t, s_grid, a[h], a[2 + h], ls[h], dw[h]);
                if constexpr (TY == 12 || TY == 13) mk_decode<TY>(bp, w, t, a[h], a[2 + h], ls[h], dw[h], dm[h]);
            }
#pragma unroll
            for (int ct = 0; ct < NT; ++ct) {
                int si[4];
                gm_mma(si, a, b0[ct], b1[ct]);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int h = q >> 1;
                    const float dx = (q & 1) ? d8b[ct] : d8a[ct];
                    if constexpr (TY == 18) si[q] = (ls[h] * si[q] + si[q] / 2) / 2;
                    else si[q] *= ls[h];
                    if constexpr (TY == 12 || TY == 13) {
                        acc[mt][ct][IIB + s][q] += dw[h] * (dx * si[q]) - dm[h] * (dx * sx8v[ct][q & 1]);
                    } else {
                        acc[mt][ct][IIB + s][q] += (dw[h] * dx) * si[q];
                    }
                }
            }
        }
    }
}
#endif

template<int TY, int MT, int NT, bool FAST_CP16 = false>
__global__ void __launch_bounds__(256, 2) mmvq_mma_kernel(const uint8_t* __restrict__ W, size_t rb,
                                                               const block_q8_1* __restrict__ X, float* __restrict__ y,
                                                               int n_in, int n_out, int ncols, int ld_y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using C = M3Cfg<TY, MT, NT, FAST_CP16>;
    __shared__ __align__(16) uint8_t s_m3[C::SMEM];
    uint32_t* s_grid = (uint32_t*) (s_m3 + C::RING);
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    if constexpr (TY == 21)
        for (int i = tid; i < C::GRID; i += 256) s_grid[i] = iq3s_grid[i];
    if constexpr (TY == 18) s_grid[tid] = iq3xxs_grid[tid];
    const int row0 = blockIdx.x * C::R;
    const int nch = n_in / 512;
    const int last = n_out - 1;   // rows past n_out stage a valid row, never stored
    const uint8_t* xb = (const uint8_t*) X;
    const size_t col_bytes = (size_t) (n_in / 32) * 36;
    const bool w4 = (((size_t) W | rb) & 3) == 0;   // every row 4-byte aligned (rb is a multiple of 4 here)
    const bool x16 = ((size_t) xb & 15) == 0;      // then so is every run of 16 q8_1 blocks
    auto issue_w = [&](int c) {
        uint8_t* d = s_m3 + (c % C::STAGES) * C::SLOT;
        const uint8_t* src = W + (size_t) c * C::SEG;
        if constexpr (FAST_CP16) {
            if constexpr (TY == 18 || TY == 21) {
                const int i = tid & 15;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int rr = (tid >> 4) + 16 * mt;
                    const int pad = (rr * (int) rb + c * C::SEG) & 15;
                    const int left = pad + C::SEG - 16 * i;
                    if (left > 0) {
                        const uint8_t* s = W + (size_t) (row0 + rr) * rb + (size_t) c * C::SEG - pad + 16 * i;
                        gm_cp16_z(d + rr * C::PITCH + 16 * i, s, min(16, left));
                    }
                }
            } else {
                for (int q = tid; q < C::R * (C::SEG / 16); q += 256) {
                    const int rr = q / (C::SEG / 16), wq = q - rr * (C::SEG / 16);
                    gm_cp16(d + rr * C::PITCH + 16 * wq,
                            src + (size_t) min(row0 + rr, last) * rb + 16 * wq);
                }
            }
        } else if (w4) {
            for (int q = tid; q < C::R * (C::SEG / 4); q += 256) {
                const int rr = q / (C::SEG / 4), wq = q - rr * (C::SEG / 4);
                gm_cp4(d + rr * C::SEG + 4 * wq, src + (size_t) min(row0 + rr, last) * rb + 4 * wq);
            }
        } else {
            for (int q = tid; q < C::R * (C::SEG / 2); q += 256) {
                const int rr = q / (C::SEG / 2), wq = q - rr * (C::SEG / 2);
                *(uint16_t*) (d + rr * C::SEG + 2 * wq) =
                    *(const uint16_t*) (src + (size_t) min(row0 + rr, last) * rb + 2 * wq);
            }
        }
    };
    auto issue_x = [&](int c) {
        uint8_t* d = s_m3 + (c % C::STAGES) * C::SLOT + C::WBYTES;
        const uint8_t* src = xb + (size_t) c * 576;
        if (x16) {
            for (int q = tid; q < C::COLS * 36; q += 256) {
                const int cc = q / 36, wq = q - cc * 36;
                auto* dst = d + cc * (kM3ColWords * 4) + 16 * wq;
                if (cc < ncols) gm_cp16(dst, src + cc * col_bytes + 16 * wq);
                else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        } else {
            for (int q = tid; q < C::COLS * 144; q += 256) {
                const int cc = q / 144, wq = q - cc * 144;
                auto* dst = d + cc * (kM3ColWords * 4) + 4 * wq;
                if (cc < ncols) gm_cp4(dst, src + cc * col_bytes + 4 * wq);
                else *reinterpret_cast<uint32_t*>(dst) = 0;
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
    float acc[MT][NT][4][4]{};
    const int rb_mod16 = (int) rb & 15;
    for (int c = 0; c < nch; ++c) {
        gm_wait<C::STAGES - 2>();   // slot c is here (this thread's copies) ...
        __syncthreads();            // ... and everyone's; slot (c - 1) % STAGES is free again
        if (c + C::STAGES - 1 < nch) {
            issue_w(c + C::STAGES - 1);
            issue_x(c + C::STAGES - 1);
        }
        gm_commit();
        const uint8_t* slot = s_m3 + (c % C::STAGES) * C::SLOT;
        const int c_seg_mod16 = (c * C::SEG) & 15;
        if (c & 1) m3_slot<TY, MT, NT, FAST_CP16, 2>(acc, slot, s_grid, w, g, t, rb_mod16, c_seg_mod16);
        else m3_slot<TY, MT, NT, FAST_CP16, 0>(acc, slot, s_grid, w, g, t, rb_mod16, c_seg_mod16);
    }
    gm_wait<0>();
    __syncthreads();
    float* s_part = (float*) s_m3;   // [column][row][9]: warp w's sum at w
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int ct = 0; ct < NT; ++ct)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int row = 16 * mt + 8 * (q >> 1) + g, col = 8 * ct + 2 * t + (q & 1);
                const float lo = acc[mt][ct][0][q] + acc[mt][ct][2][q];
                const float hi = acc[mt][ct][1][q] + acc[mt][ct][3][q];
                s_part[(col * C::R + row) * 9 + w] = lo + hi;
            }
    __syncthreads();
    for (int i = tid; i < C::R * ncols; i += 256) {
        const int row = i % C::R, col = i / C::R;
        if (row0 + row < n_out) {
            const float* p = s_part + (col * C::R + row) * 9;
            const float c0 = p[0] + p[4], c1 = p[1] + p[5], c2 = p[2] + p[6], c3 = p[3] + p[7];
            const float d0 = c0 + c2, d1 = c1 + c3;
            y[(size_t) col * ld_y + row0 + row] = d0 + d1;
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();   // the host launches it only where device code for the tensor-core instructions was built
#endif
}

}  // namespace
}  // namespace basalt::kernels
