// src/kernels/cuda/exl3_rows.cuh - the rows kernels of exl3_kernels.cu: the trellis rows products on tensor cores for
// the EXL3 rates and the multi-rate PAIR1 kernels.
// The trellis layout, the mul1 codebook and the tile order are ExLlamaV3's (exllamav3_ext/quant, commit
// bd1f519172406a9560bd5c90e61000691bb69a07; MIT, Copyright (c) 2025 Turboderp, see THIRD_PARTY_LICENSES).  The
// kernels are Basalt's own.
#pragma once

#include "exl3_in_out.cuh"

#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
namespace {

__device__ __forceinline__ void rows_cp_async_ca_4(void* smem_ptr, const void* glob_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned smem_addr = (unsigned) __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(glob_ptr));
#else
    *(uint32_t*) smem_ptr = __ldg((const uint32_t*) glob_ptr);
#endif
}

__device__ __forceinline__ void rows_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template<int N_WAIT>
__device__ __forceinline__ void rows_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

// Stage 4 consecutive single-band PAIR1 tiles (width W <= 32 uint32s, tile stride `stride` uint32s) into dst[4][32].
__device__ __forceinline__ void rows_issue_half_ca4(uint32_t (*dst)[32], const uint32_t* th, int W, int stride,
                                                    int lane) {
    if (lane < W) {
#pragma unroll
        for (int i = 0; i < 4; ++i) rows_cp_async_ca_4(&dst[i][lane], th + (size_t) i * (size_t) stride + lane);
    }
    rows_cp_async_commit();
}

struct RowsArgs {
    const unsigned long long* grp_ptr;
    const int32_t* grp_start;
    const int32_t* n_groups;
    ActRef x;            // [n_mat][cap][n_in] split: the entries' transformed inputs
    float* out;          // [n_mat][cap][n_out]: their inner products
    size_t mat_off;      // the first matrix in the blob
    size_t mat_stride;   // bytes from one matrix to the next
    long long cap;
    int n_mat, n_in, n_out;
    const int32_t* grp_idx = nullptr;      // null: groups 0..*n_groups-1; non-null: bucket indices
    const uint32_t* grp_mat_off = nullptr; // null: scalar mat_off; non-null: per-group byte offset
    int bucket_n = 0;                      // count of groups in grp_idx when grp_idx != nullptr
};

// d += A B on the tensor cores: A 16 x 16 fp16 (four registers of the A fragment), B 16 x 8 fp16, d 16 x 8 fp32.
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// One tile's A fragment from lane l's eight states.  mul1: lane l's eight steps are outputs l / 4 (steps 0..3) and
// l / 4 + 8 (steps 4..7) against inputs 2 (l % 4) + {0, 1, 8, 9}, the fragment's rows g, g + 8 and columns 2 t,
// 2 t + 1, 2 t + 8, 2 t + 9.  A weight is the mul1 codebook's fp16 value, two to an hfma2.  PAIR1: lane l's pairs
// 4 l .. 4 l + 3 are its odd steps 8 l + 1, + 3, + 5, + 7; pair 4 l + i decodes to inputs 2 (l % 4) + 8 (i % 2) and
// + 1 at output l / 4 + 8 (i / 2), so register r holds the pair's two weights at the same fragment slot.
template<int K2, int N = 0>
__device__ __forceinline__ void tile_frag(const uint32_t (&st)[8], uint32_t (&a)[4]) {
    if constexpr (N) {
        constexpr PairRow p = pair_row(N);
        constexpr uint32_t m1 = pair_mask1_rot3(p);
        constexpr int kPair[4] = {0, 2, 1, 3};   // the pair of A register r
#pragma unroll
        for (int r = 0; r < 4; ++r) a[r] = pair_bits_rot3(st[2 * kPair[r] + 1], p.mult, p.mask0, m1);
    } else {
        uint32_t s[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = __dp4a(st[j] * cpu::kExl3Mul1, 0x01010101u, 0x6400u);
        const __half2 k_inv = __halves2half2(__ushort_as_half((unsigned short) 0x1eee), __ushort_as_half((unsigned short) 0x1eee));
        const __half2 k_bias = __halves2half2(__ushort_as_half((unsigned short) 0xc931), __ushort_as_half((unsigned short) 0xc931));
        constexpr int kStep[4] = {0, 4, 2, 6};   // the first of the two steps in A register r
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint32_t p = __byte_perm(s[kStep[r]], s[kStep[r] + 1], 0x5410);
            const __half2 w = __hfma2(*(const __half2*) &p, k_inv, k_bias);
            a[r] = *(const uint32_t*) &w;
        }
    }
}

// One warp, blocks [b0, b1) of 128 inputs of one band of 16 outputs, entries row0 .. row0 + nc - 1 (nc <= 8) of
// one expert: a block's tile words and activations are loaded first, then the tensor cores sum its hi and lo parts,
// and each block's hi and lo sums are scaled into running sums, added at the end.  Up to four entries (NARROW) share
// one mma, columns 0..3 their hi parts and 4..7 their lo parts; five to eight take an mma for the hi parts and one
// for the lo parts, with the same sums in the same order, so an entry's result does not depend on the others.  A
// column past the entries reads the last entry's row and is never written.  The warp's sums go to
// part[entry][output].
template<int K2, int N, bool NARROW, int W = 16>
__device__ __forceinline__ void band_rows(const uint32_t* __restrict__ tiles, int b0, int b1, const ActRef& x,
                                          size_t row0, int nc, int n_in, float (*part)[16],
                                          uint32_t (*wsmem)[4][32], int lane, bool preloaded) {
    constexpr int TW = tile_words<K2, N>();
    using LW = LaneWin<K2, N, W>;
    const LW lw(lane);
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad;
    // the entry of B column gid, and of C columns 2 tig, 2 tig + 1
    const int eb = NARROW ? (gid & 3) : gid, ec0 = NARROW ? (2 * tig) & 3 : 2 * tig, ec1 = ec0 + 1;
    const size_t xrow = (row0 + min(eb, nc - 1)) * (size_t) n_in;
    const uint2* __restrict__ xh = (const uint2*) ((NARROW && gid >= 4 ? x.lo : x.hi) + xrow) + tig;
    const uint2* __restrict__ xl = (const uint2*) (x.lo + xrow) + tig;
    const float* __restrict__ inv0 = x.inv + (row0 + min(ec0, nc - 1)) * (size_t) nb;
    const float* __restrict__ inv1 = x.inv + (row0 + min(ec1, nc - 1)) * (size_t) nb;
    float rh[4] = {0.f, 0.f, 0.f, 0.f}, rl[4] = {0.f, 0.f, 0.f, 0.f};
    if constexpr (N > 0) {
        float* p_rl = &part[0][0];
        if (b0 < b1) {
            if constexpr (!NARROW) {
#pragma unroll
                for (int j = 0; j < 4; ++j) p_rl[j * 32 + lane] = 0.f;
            }
            auto issue_half = [&](int stage, int hidx) {
                const uint32_t* th = tiles + (size_t) (4 * hidx) * tile_stride<K2, N>();
                rows_issue_half_ca4(wsmem[stage], th, TW, (int) tile_stride<K2, N>(), lane);
            };
            if (!preloaded) issue_half(0, 2 * b0);
#pragma unroll 1
            for (int b = b0; b < b1; ++b) {
                float dh[4] = {0.f, 0.f, 0.f, 0.f}, dl[4] = {0.f, 0.f, 0.f, 0.f};
                auto do_half = [&](int half) {
                    const bool has_next = (half == 0) || (b + 1 < b1);
                    if (has_next) issue_half(half ^ 1, 2 * b + half + 1);
                    uint2 h[4], l[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        h[i] = __ldg(xh + 32 * b + 16 * half + 4 * i);
                        if constexpr (!NARROW) l[i] = __ldg(xl + 32 * b + 16 * half + 4 * i);
                    }
                    if (has_next) rows_cp_async_wait<1>();
                    else rows_cp_async_wait<0>();
                    __syncwarp();
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t* cur = wsmem[half][i];
                        uint32_t w0[LW::NW], st[8], a[4];
                        lw.load(cur, w0);
                        lw.states(w0, st);
                        tile_frag<K2, N>(st, a);
                        mma16816(dh, a, h[i].x, h[i].y);
                        if constexpr (!NARROW) mma16816(dl, a, l[i].x, l[i].y);
                    }
                    __syncwarp();
                };
                if constexpr (NARROW) {
#pragma unroll
                    for (int half = 0; half < 2; ++half) do_half(half);
                } else {
#pragma unroll 1
                    for (int half = 0; half < 2; ++half) do_half(half);
                }
                const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float sc = j & 1 ? s1 : s0;
                    rh[j] = fmaf(dh[j], sc, rh[j]);
                    if constexpr (!NARROW) p_rl[j * 32 + lane] = fmaf(dl[j], sc, p_rl[j * 32 + lane]);
                }
            }
        }
        float run[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (NARROW) run[j] = rh[j] + __shfl_xor_sync(0xffffffffu, rh[j], 2);
            else run[j] = rh[j] + (b0 < b1 ? p_rl[j * 32 + lane] : 0.f);
        }
        if constexpr (!NARROW) __syncwarp();
        if (NARROW && tig >= 2) return;
        if (ec0 < nc) { part[ec0][gid] = run[0]; part[ec0][gid + 8] = run[2]; }
        if (ec1 < nc) { part[ec1][gid] = run[1]; part[ec1][gid + 8] = run[3]; }
    } else {
        (void) wsmem;
        (void) preloaded;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            const uint32_t* __restrict__ tb = tiles + (size_t) (8 * b) * tile_stride<K2, N>();
            const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
            float dh[4] = {0.f, 0.f, 0.f, 0.f}, dl[4] = {0.f, 0.f, 0.f, 0.f};
            uint32_t w[8][LW::NW];
            uint2 h[8], l[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) lw.load_global(tb + i * tile_stride<K2, N>(), w[i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                h[i] = __ldg(xh + 32 * b + 4 * i);
                if constexpr (!NARROW) l[i] = __ldg(xl + 32 * b + 4 * i);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t st[8], a[4];
                lw.states(w[i], st);
                tile_frag<K2, N>(st, a);
                mma16816(dh, a, h[i].x, h[i].y);
                if constexpr (!NARROW) mma16816(dl, a, l[i].x, l[i].y);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                rh[j] = fmaf(dh[j], j & 1 ? s1 : s0, rh[j]);
                if constexpr (!NARROW) rl[j] = fmaf(dl[j], j & 1 ? s1 : s0, rl[j]);
            }
        }
        float run[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)   // NARROW: columns 4..7 (lanes with tig 2, 3) are the lo parts of columns 0..3
            run[j] = rh[j] + (NARROW ? __shfl_xor_sync(0xffffffffu, rh[j], 2) : rl[j]);
        if (NARROW && tig >= 2) return;
        if (ec0 < nc) { part[ec0][gid] = run[0]; part[ec0][gid + 8] = run[2]; }
        if (ec1 < nc) { part[ec1][gid] = run[1]; part[ec1][gid + 8] = run[3]; }
    }
}

// Up to 8 entries of one expert on one band: each of the block's NWARP warps takes a run of the band's 128-input
// blocks, and their sums are added in warp order.
template<int K2, int N, int NWARP, int W = 16>
__device__ __forceinline__ void band_entries(const uint32_t* __restrict__ tiles, const ActRef& x, size_t row0, int nc,
                                             int n_in, float* __restrict__ out, int n_out, int band,
                                             float (*part)[8][16], uint32_t (*wsmem)[2][4][32], bool preloaded,
                                             bool more) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = n_in / kHad;
    if (nc <= 4)
        band_rows<K2, N, true, W>(tiles, warp * nb / NWARP, (warp + 1) * nb / NWARP, x, row0, nc, n_in, part[warp],
                                  N > 0 ? wsmem[warp] : nullptr, lane, preloaded);
    else
        band_rows<K2, N, false, W>(tiles, warp * nb / NWARP, (warp + 1) * nb / NWARP, x, row0, nc, n_in, part[warp],
                                   N > 0 ? wsmem[warp] : nullptr, lane, preloaded);
    __syncthreads();
    if (threadIdx.x < 16 * nc) {
        const int c = threadIdx.x >> 4, o = threadIdx.x & 15;
        float v = part[0][c][o];
#pragma unroll
        for (int w = 1; w < NWARP; ++w) v += part[w][c][o];
        out[(size_t) c * n_out + 16 * band + o] = v;
    }
    if (more) __syncthreads();
}

// The tile words of output band `band` of a matrix of kt_n input tiles: mul1 stores [OT][IT][tile]; PAIR1 stores
// [OT/2][IT][2][tile], so a band is half of an output tile pair.
template<int K2, int N>
__host__ __device__ constexpr size_t band_words(int band, int kt_n) {
    constexpr int W = tile_words<K2, N>();
    return N ? (size_t) ((band / 2) * kt_n * 2 * W + (band % 2) * W) : (size_t) band * kt_n * W;
}

// Grid (bands of every matrix, groups side by side), 32 NWARP threads: a block per band; a block row strides over
// the groups past the grid's.
template<int K2, int N, int NWARP, int W = 16>
__device__ __forceinline__ void exl3_rows_stage(const RowsArgs& a, unsigned bx, unsigned by,
                                                float (*part)[8][16], uint32_t (*wsmem)[2][4][32]) {
    constexpr int TW = tile_words<K2, N>();
    const int bands = a.n_out / 16, m = bx / bands, band = bx % bands, kt_n = a.n_in / 16;
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    float* om = a.out + (size_t) m * a.cap * a.n_out;
    const int ng = a.grp_idx ? a.bucket_n : *a.n_groups;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = a.n_in / kHad;
    const int b0 = warp * nb / NWARP, b1 = (warp + 1) * nb / NWARP;
    pdl_launch_dependents();
    bool preloaded = false;
    if constexpr (N > 0) {
        if ((int) by < ng && b0 < b1) {
            const int g0 = a.grp_idx ? a.grp_idx[by] : (int) by;
            if (a.grp_start[g0] < a.grp_start[g0 + 1]) {
                const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g0] : a.mat_off;
                const uint32_t* t0 = (const uint32_t*) (a.grp_ptr[g0] + moff + m * a.mat_stride) +
                                     band_words<K2, N>(band, kt_n) + (size_t) (8 * b0) * tile_stride<K2, N>();
                rows_issue_half_ca4(wsmem[warp][0], t0, TW, (int) tile_stride<K2, N>(), lane);
                preloaded = true;
            }
        }
    } else if ((int) by < ng) {
        const int g0 = a.grp_idx ? a.grp_idx[by] : (int) by;
        const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g0] : a.mat_off;
        const char* t0 = (const char*) (a.grp_ptr[g0] + moff + m * a.mat_stride) +
                         band_words<K2, N>(band, kt_n) * sizeof(uint32_t);
        for (int o = 128 * threadIdx.x; o < kt_n * tile_stride<K2, N>() * 4; o += 128 * blockDim.x)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(t0 + o));
    }
    pdl_wait();
    for (int bi = by; bi < ng; bi += gridDim.y) {
        const int g = a.grp_idx ? a.grp_idx[bi] : bi;
        const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g] : a.mat_off;
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff + m * a.mat_stride) +
                                band_words<K2, N>(band, kt_n);
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        const bool more_groups = bi + (int) gridDim.y < ng;
        for (int e = e0; e < e1; e += 8)
            band_entries<K2, N, NWARP, W>(tiles, xm, (size_t) e, min(8, e1 - e), a.n_in, om + (size_t) e * a.n_out,
                                          a.n_out, band, part, wsmem, preloaded && (bi == (int) by) && (e == e0),
                                          e + 8 < e1 || more_groups);
    }
}

template<int K2, int N, int NWARP, int W = 16>
__global__ void __launch_bounds__(32 * NWARP, N > 0 ? (NWARP == 4 ? 6 : (NWARP == 5 ? 4 : (NWARP == 6 ? 4 : 3))) : 1)
exl3_rows_kernel(RowsArgs a) {
    __shared__ float part[NWARP][8][16];
    __shared__ uint32_t wsmem[N > 0 ? NWARP : 1][2][4][32];
    exl3_rows_stage<K2, N, NWARP, W>(a, blockIdx.x, blockIdx.y, part, wsmem);
}

// Single-dispatch multi-rate PAIR1 kernel for exl3_expert_grouped_v8: fuses all PAIR1 rate buckets of one
// matrix pass (GU or Down) into one grid (n_mat * bands, total_groups). Every block owns one expert `g`, so
// rate N, window (16 or 18) and PairRow are block-uniform (0% warp divergence); N <= 42 (KIND=1, NW=2) and
// N >= 44 (KIND=2, NW=4) execute concurrently across different SMs.
constexpr int kMaxPairV8Buckets = cpu::kStqPairRateCount;

struct PairV8Bucket {
    int32_t off;       // cumulative group start in [0 .. total_groups)
    int32_t end;       // cumulative group end in [0 .. total_groups)
    int32_t idx_off;   // start offset in grp_idx[] (= Exl3RateBucket::off)
    int32_t n;         // PAIR1 rate N in 16..64 (even)
    uint32_t window;   // codeword window width: 16 (W16) or 18 (W18)
    size_t up_off;     // gate->up byte stride (GU only; 0 for Down)
    uint32_t mult;     // pre-resolved PAIR1 multiplier
    uint32_t mask0;    // pre-resolved PAIR1 mask0
    uint32_t mask1;    // pre-resolved PAIR1 mask1 (half-swapped for rot == 19 -> always rot == 3)
};

struct PairV8Args {
    const unsigned long long* grp_ptr;
    const int32_t* grp_start;
    const int32_t* grp_idx;
    const uint32_t* grp_mat_off;   // nullptr for GU, grp_down_off for Down
    ActRef x;
    float* out;
    long long cap;
    int n_mat, n_in, n_out;
    int total_groups;
    int n_buckets;
    PairV8Bucket buckets[kMaxPairV8Buckets];
};
static_assert(sizeof(PairV8Args) <= 4096, "PairV8Args must stay under the CUDA by-value kernel parameter limit");

__device__ __forceinline__ uint32_t bfe16(uint32_t v, uint32_t pos) { return (v >> pos) & 0xffffu; }

template<int KIND, int W = 16>
struct PairLaneWin;

template<int W>
struct PairLaneWin<1, W> {
    static constexpr int NW = 2;
    static constexpr uint32_t kMask = (1u << W) - 1u;
    int idx[NW];
    int sh[1];
    uint32_t d[3];
    __device__ __forceinline__ PairLaneWin(int lane, int n) {
        const int TW = n >> 1;
        const int e0 = pair_step_end(n, 8 * lane - 1);
        const int e1 = pair_step_end(n, 1), e3 = pair_step_end(n, 3);
        const int e5 = pair_step_end(n, 5), e7 = pair_step_end(n, 7);
        const int e = e0 + e7;
        const int hi = (e - 1) >> 5;
        idx[0] = hi;
        idx[1] = hi == 0 ? TW - 1 : hi - 1;
        sh[0] = ((hi + 1) << 5) - e;
        d[0] = (uint32_t) (e7 - e1);
        d[1] = (uint32_t) (e7 - e3);
        d[2] = (uint32_t) (e7 - e5);
    }
    __device__ __forceinline__ void load(const uint32_t* tile, uint32_t (&w)[NW]) const {
        w[0] = tile[idx[0]];
        w[1] = tile[idx[1]];
    }
    __device__ __forceinline__ void frag(const uint32_t (&w)[NW], uint32_t mult, uint32_t mask0, uint32_t mask1,
                                         uint32_t (&a)[4]) const {
        const uint32_t v = __funnelshift_r(w[0], w[1], sh[0]);
        a[0] = pair_bits_rot3((v >> d[0]) & kMask, mult, mask0, mask1);
        a[1] = pair_bits_rot3((v >> d[2]) & kMask, mult, mask0, mask1);
        a[2] = pair_bits_rot3((v >> d[1]) & kMask, mult, mask0, mask1);
        a[3] = pair_bits_rot3(v & kMask, mult, mask0, mask1);
    }
};

template<int W>
struct PairLaneWin<2, W> {
    // W16 keeps the original four-word load / two-funnel extraction (bit-identical, zero extra register state).
    static constexpr int NW = 4;
    static constexpr uint32_t kMask = (1u << W) - 1u;
    int idx[NW];
    int sh[2];
    uint32_t d[2];
    __device__ __forceinline__ PairLaneWin(int lane, int n) {
        const int TW = n >> 1;
        const int e0 = pair_step_end(n, 8 * lane - 1);
        const int e1 = pair_step_end(n, 1), e3 = pair_step_end(n, 3);
        const int e5 = pair_step_end(n, 5), e7 = pair_step_end(n, 7);
        const int ea = e0 + e3, eb = e0 + e7;
        const int hi0 = (ea - 1) >> 5, hi1 = (eb - 1) >> 5;
        idx[0] = hi0;
        idx[1] = hi0 == 0 ? TW - 1 : hi0 - 1;
        idx[2] = hi1;
        idx[3] = hi1 == 0 ? TW - 1 : hi1 - 1;
        sh[0] = ((hi0 + 1) << 5) - ea;
        sh[1] = ((hi1 + 1) << 5) - eb;
        d[0] = (uint32_t) (e3 - e1);
        d[1] = (uint32_t) (e7 - e5);
    }
    __device__ __forceinline__ void load(const uint32_t* tile, uint32_t (&w)[NW]) const {
#pragma unroll
        for (int j = 0; j < NW; ++j) w[j] = tile[idx[j]];
    }
    __device__ __forceinline__ void frag(const uint32_t (&w)[NW], uint32_t mult, uint32_t mask0, uint32_t mask1,
                                         uint32_t (&a)[4]) const {
        const uint32_t v0 = __funnelshift_r(w[0], w[1], sh[0]);
        const uint32_t v1 = __funnelshift_r(w[2], w[3], sh[1]);
        a[0] = pair_bits_rot3((v0 >> d[0]) & kMask, mult, mask0, mask1);
        a[1] = pair_bits_rot3((v1 >> d[1]) & kMask, mult, mask0, mask1);
        a[2] = pair_bits_rot3(v0 & kMask, mult, mask0, mask1);
        a[3] = pair_bits_rot3(v1 & kMask, mult, mask0, mask1);
    }
};

template<>
struct PairLaneWin<2, 18> {
    // W18: hi1 - hi0 in {0, 1}, so at most 3 words; N=64 shares one hi word and reads 2 words via one shuffle.
    static constexpr int NW = 3;
    static constexpr uint32_t kMask = (1u << 18) - 1u;
    int idx[NW];
    int sh[2];
    uint32_t d[2];
    bool same;
    bool n64;
    __device__ __forceinline__ PairLaneWin(int lane, int n) {
        const int TW = n >> 1;
        const int e0 = pair_step_end(n, 8 * lane - 1);
        const int e1 = pair_step_end(n, 1), e3 = pair_step_end(n, 3);
        const int e5 = pair_step_end(n, 5), e7 = pair_step_end(n, 7);
        const int ea = e0 + e3, eb = e0 + e7;
        const int hi0 = (ea - 1) >> 5, hi1 = (eb - 1) >> 5;
        idx[0] = hi0;
        idx[1] = hi0 == 0 ? TW - 1 : hi0 - 1;
        idx[2] = hi1;
        sh[0] = ((hi0 + 1) << 5) - ea;
        sh[1] = ((hi1 + 1) << 5) - eb;
        d[0] = (uint32_t) (e3 - e1);
        d[1] = (uint32_t) (e7 - e5);
        same = hi1 == hi0;
        n64 = n == 64;
    }
    __device__ __forceinline__ void load(const uint32_t* tile, uint32_t (&w)[NW]) const {
        if (n64) {
            w[0] = tile[idx[0]];
            w[1] = __shfl_sync(0xffffffffu, w[0], idx[1]);
            w[2] = w[0];
        } else {
            w[0] = tile[idx[0]];
            w[1] = tile[idx[1]];
            w[2] = tile[idx[2]];
        }
    }
    __device__ __forceinline__ void frag(const uint32_t (&w)[NW], uint32_t mult, uint32_t mask0, uint32_t mask1,
                                         uint32_t (&a)[4]) const {
        const uint32_t v0 = __funnelshift_r(w[0], w[1], sh[0]);
        const uint32_t v1 = n64 ? w[0] : __funnelshift_r(w[2], same ? w[1] : w[0], sh[1]);
        a[0] = pair_bits_rot3((v0 >> d[0]) & kMask, mult, mask0, mask1);
        a[1] = pair_bits_rot3((v1 >> d[1]) & kMask, mult, mask0, mask1);
        a[2] = pair_bits_rot3(v0 & kMask, mult, mask0, mask1);
        a[3] = pair_bits_rot3(v1 & kMask, mult, mask0, mask1);
    }
};

template<int KIND, bool NARROW, int W = 16>
__device__ __forceinline__ void band_rows_pair_dyn(const uint32_t* __restrict__ tiles, int n, uint32_t mult,
                                                   uint32_t mask0, uint32_t mask1, int b0, int b1, const ActRef& x,
                                                   size_t row0, int nc, int n_in, float (*part)[16],
                                                   uint32_t (*wsmem)[4][32], int lane, bool preloaded) {
    using LW = PairLaneWin<KIND, W>;
    const LW lw(lane, n);
    const int TW = n >> 1;
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad;
    const int eb = NARROW ? (gid & 3) : gid, ec0 = NARROW ? (2 * tig) & 3 : 2 * tig, ec1 = ec0 + 1;
    const size_t xrow = (row0 + min(eb, nc - 1)) * (size_t) n_in;
    const uint2* __restrict__ xh = (const uint2*) ((NARROW && gid >= 4 ? x.lo : x.hi) + xrow) + tig;
    const uint2* __restrict__ xl = (const uint2*) (x.lo + xrow) + tig;
    const float* __restrict__ inv0 = x.inv + (row0 + min(ec0, nc - 1)) * (size_t) nb;
    const float* __restrict__ inv1 = x.inv + (row0 + min(ec1, nc - 1)) * (size_t) nb;
    float rh[4] = {0.f, 0.f, 0.f, 0.f};
    float* p_rl = &part[0][0];
    if (b0 < b1) {
        if constexpr (!NARROW) {
#pragma unroll
            for (int j = 0; j < 4; ++j) p_rl[j * 32 + lane] = 0.f;
        }
        auto issue_half = [&](int stage, int hidx) {
            const uint32_t* th = tiles + (size_t) (4 * hidx) * (size_t) n;
            rows_issue_half_ca4(wsmem[stage], th, TW, n, lane);
        };
        if (!preloaded) issue_half(0, 2 * b0);
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            float dh[4] = {0.f, 0.f, 0.f, 0.f}, dl[4] = {0.f, 0.f, 0.f, 0.f};
            auto do_half = [&](int half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) issue_half(half ^ 1, 2 * b + half + 1);
                uint2 h[4], l[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    h[i] = __ldg(xh + 32 * b + 16 * half + 4 * i);
                    if constexpr (!NARROW) l[i] = __ldg(xl + 32 * b + 16 * half + 4 * i);
                }
                if (has_next) rows_cp_async_wait<1>();
                else rows_cp_async_wait<0>();
                __syncwarp();
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t* cur = wsmem[half][i];
                    uint32_t w0[LW::NW], a[4];
                    lw.load(cur, w0);
                    lw.frag(w0, mult, mask0, mask1, a);
                    mma16816(dh, a, h[i].x, h[i].y);
                    if constexpr (!NARROW) mma16816(dl, a, l[i].x, l[i].y);
                }
                __syncwarp();
            };
            if constexpr (NARROW) {
#pragma unroll
                for (int half = 0; half < 2; ++half) do_half(half);
            } else {
#pragma unroll 1
                for (int half = 0; half < 2; ++half) do_half(half);
            }
            const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sc = j & 1 ? s1 : s0;
                rh[j] = fmaf(dh[j], sc, rh[j]);
                if constexpr (!NARROW) p_rl[j * 32 + lane] = fmaf(dl[j], sc, p_rl[j * 32 + lane]);
            }
        }
    }
    float run[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if constexpr (NARROW) run[j] = rh[j] + __shfl_xor_sync(0xffffffffu, rh[j], 2);
        else run[j] = rh[j] + (b0 < b1 ? p_rl[j * 32 + lane] : 0.f);
    }
    if constexpr (!NARROW) __syncwarp();
    if (NARROW && tig >= 2) return;
    if (ec0 < nc) { part[ec0][gid] = run[0]; part[ec0][gid + 8] = run[2]; }
    if (ec1 < nc) { part[ec1][gid] = run[1]; part[ec1][gid + 8] = run[3]; }
}

template<int KIND, int NWARP, int W = 16>
__device__ __forceinline__ void band_entries_pair_dyn(const uint32_t* __restrict__ tiles, int n, uint32_t mult,
                                                      uint32_t mask0, uint32_t mask1, const ActRef& x, size_t row0,
                                                      int nc, int n_in, float* __restrict__ out, int n_out, int band,
                                                      float (*part)[8][16], uint32_t (*wsmem)[2][4][32], bool preloaded,
                                                      bool more) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = n_in / kHad;
    if (nc <= 4)
        band_rows_pair_dyn<KIND, true, W>(tiles, n, mult, mask0, mask1, warp * nb / NWARP,
                                          (warp + 1) * nb / NWARP, x, row0, nc, n_in, part[warp], wsmem[warp],
                                          lane, preloaded);
    else
        band_rows_pair_dyn<KIND, false, W>(tiles, n, mult, mask0, mask1, warp * nb / NWARP,
                                           (warp + 1) * nb / NWARP, x, row0, nc, n_in, part[warp], wsmem[warp],
                                           lane, preloaded);
    __syncthreads();
    if (threadIdx.x < 16 * nc) {
        const int c = threadIdx.x >> 4, o = threadIdx.x & 15;
        float v = part[0][c][o];
#pragma unroll
        for (int w = 1; w < NWARP; ++w) v += part[w][c][o];
        out[(size_t) c * n_out + 16 * band + o] = v;
    }
    if (more) __syncthreads();
}

// Static W18 dispatch for rows-v8 / v8_dev: every admitted W18 rate uses the compile-time LaneWin extractor; the
// dynamic PairLaneWin loop remains only as an unexpected-rate fallback.
template<int NWARP>
__device__ __forceinline__ void band_entries_w18_static_dispatch(
    int n, uint32_t mult, uint32_t mask0, uint32_t mask1, const uint32_t* __restrict__ tiles, const ActRef& x,
    int e0, int e1, int n_in, float* __restrict__ om, int n_out, int band, float (*part)[8][16],
    uint32_t (*wsmem)[2][4][32], bool preloaded_first, bool more_groups) {
#define BASALT_W18R_CASE(N)                                                                                         \
    case N:                                                                                                         \
        for (int e = e0; e < e1; e += 8)                                                                            \
            band_entries<0, N, NWARP, 18>(tiles, x, (size_t) e, min(8, e1 - e), n_in, om + (size_t) e * n_out, n_out, \
                                          band, part, wsmem, preloaded_first && (e == e0), e + 8 < e1 || more_groups); \
        break;
    switch (n) {
        BASALT_W18R_CASE(44) BASALT_W18R_CASE(46) BASALT_W18R_CASE(48) BASALT_W18R_CASE(50) BASALT_W18R_CASE(52)
        BASALT_W18R_CASE(54) BASALT_W18R_CASE(56) BASALT_W18R_CASE(58) BASALT_W18R_CASE(60) BASALT_W18R_CASE(62)
        BASALT_W18R_CASE(64)
        default:
            for (int e = e0; e < e1; e += 8)
                band_entries_pair_dyn<2, NWARP, 18>(tiles, n, mult, mask0, mask1, x, (size_t) e, min(8, e1 - e), n_in,
                                                    om + (size_t) e * n_out, n_out, band, part, wsmem,
                                                    preloaded_first && (e == e0), e + 8 < e1 || more_groups);
            break;
    }
#undef BASALT_W18R_CASE
}

template<int NWARP>
__device__ __forceinline__ void exl3_pair_rows_v8_stage(const PairV8Args& a, unsigned bx, unsigned by,
                                                        float (*part)[8][16], uint32_t (*wsmem)[2][4][32]) {
    const int bands = a.n_out / 16, m = (int) bx / bands, band = (int) bx % bands, kt_n = a.n_in / 16;
    const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                    a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
    float* om = a.out + (size_t) m * a.cap * a.n_out;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = a.n_in / kHad;
    const int b0 = warp * nb / NWARP, b1 = (warp + 1) * nb / NWARP;
    pdl_launch_dependents();
    bool preloaded = false;
    if ((int) by < a.total_groups && b0 < b1) {
        int bk_i = 0;
        while (bk_i + 1 < a.n_buckets && (int) by >= a.buckets[bk_i].end) ++bk_i;
        const PairV8Bucket& bk0 = a.buckets[bk_i];
        const int g0 = a.grp_idx[bk0.idx_off + ((int) by - bk0.off)];
        if (a.grp_start[g0] < a.grp_start[g0 + 1]) {
            const int n0 = bk0.n, W0 = n0 >> 1;
            const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g0] : (size_t) 0;
            const size_t bwords0 = (size_t) (band >> 1) * (size_t) kt_n * (size_t) n0 + (size_t) (band & 1) * (size_t) W0;
            const uint32_t* t0 = (const uint32_t*) (a.grp_ptr[g0] + moff + (size_t) m * bk0.up_off) + bwords0 +
                                 (size_t) (8 * b0) * (size_t) n0;
            rows_issue_half_ca4(wsmem[warp][0], t0, W0, n0, lane);
            preloaded = true;
        }
    }
    pdl_wait();
    for (int gi = (int) by; gi < a.total_groups; gi += (int) gridDim.y) {
        int bi = 0;
        while (bi + 1 < a.n_buckets && gi >= a.buckets[bi].end) ++bi;
        const PairV8Bucket& bk = a.buckets[bi];
        const int g = a.grp_idx[bk.idx_off + (gi - bk.off)];
        const int n = bk.n;
        const size_t moff = a.grp_mat_off ? (size_t) a.grp_mat_off[g] : (size_t) 0;
        const size_t bwords = (size_t) (band >> 1) * (size_t) kt_n * (size_t) n + (size_t) (band & 1) * (size_t) (n >> 1);
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff + (size_t) m * bk.up_off) + bwords;
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        const bool more_groups = gi + (int) gridDim.y < a.total_groups;
        if (n <= 42) {
            for (int e = e0; e < e1; e += 8)
                band_entries_pair_dyn<1, NWARP, 16>(tiles, n, bk.mult, bk.mask0, bk.mask1, xm, (size_t) e,
                                                    min(8, e1 - e), a.n_in, om + (size_t) e * a.n_out, a.n_out,
                                                    band, part, wsmem, preloaded && (gi == (int) by) && (e == e0),
                                                    e + 8 < e1 || more_groups);
        } else if (bk.window == cpu::kStqPairW18Window) {
            band_entries_w18_static_dispatch<NWARP>(n, bk.mult, bk.mask0, bk.mask1, tiles, xm, e0, e1, a.n_in, om,
                                                    a.n_out, band, part, wsmem, preloaded && (gi == (int) by),
                                                    more_groups);
        } else {
            for (int e = e0; e < e1; e += 8)
                band_entries_pair_dyn<2, NWARP, 16>(tiles, n, bk.mult, bk.mask0, bk.mask1, xm, (size_t) e,
                                                    min(8, e1 - e), a.n_in, om + (size_t) e * a.n_out, a.n_out,
                                                    band, part, wsmem, preloaded && (gi == (int) by) && (e == e0),
                                                    e + 8 < e1 || more_groups);
        }
    }
}

template<int NWARP>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 4 ? 6 : (NWARP == 5 ? 4 : (NWARP == 6 ? 4 : 3))) exl3_pair_rows_v8_kernel(PairV8Args a) {
    __shared__ float part[NWARP][8][16];
    __shared__ uint32_t wsmem[NWARP][2][4][32];
    exl3_pair_rows_v8_stage<NWARP>(a, blockIdx.x, blockIdx.y, part, wsmem);
}

struct PairV8DevArgs {
    const unsigned long long* grp_ptr;
    const int32_t* grp_start;
    const int32_t* n_groups;
    const int32_t* ent_dst;
    const int32_t* ent_expert_ids;
    const Exl3ExpertDesc* descs;
    ActRef x;
    float* out;
    long long cap;
    int n_mat, n_in, n_out;
    int is_down;
};

template<int NWARP>
__device__ __forceinline__ void exl3_pair_rows_v8_dev_stage(const PairV8DevArgs& a, unsigned bx, unsigned by,
                                                            float (*part)[8][16], uint32_t (*wsmem)[2][4][32]) {
    const int bands = a.n_out / 16, m = (int) bx / bands, band = (int) bx % bands, kt_n = a.n_in / 16;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = a.n_in / kHad;
    pdl_launch_dependents();
    // Preload stage 0 of the first active group's band weights while waiting for exl3_in / exl3_mid to finish; the
    // plan arrays (n_groups, grp_start, ent_dst, ent_expert_ids, grp_ptr) and descriptors are immutable during the chain.
    bool preloaded = false;
    const int ng0 = *a.n_groups;
    const int b0p = warp * nb / NWARP, b1p = (warp + 1) * nb / NWARP;
    if ((int) by < ng0 && b0p < b1p) {
        const int e0 = a.grp_start[by];
        if (e0 < a.grp_start[by + 1]) {
            const int ex0 = a.ent_expert_ids[a.ent_dst[e0]];
            if (ex0 >= 0) {
                const Exl3ExpertDesc& d0 = a.descs[ex0];
                const int n0 = a.is_down ? (int) d0.d_n : (int) d0.gu_n;
                const int W0 = n0 >> 1;
                const size_t moff0 = a.is_down ? (size_t) d0.down_off : (size_t) m * (size_t) d0.up_off;
                const size_t bwords0 = (size_t) (band >> 1) * (size_t) kt_n * (size_t) n0 + (size_t) (band & 1) * (size_t) W0;
                const uint32_t* t0 = (const uint32_t*) (a.grp_ptr[by] + moff0) + bwords0 +
                                     (size_t) (8 * b0p) * (size_t) n0;
                rows_issue_half_ca4(wsmem[warp][0], t0, W0, n0, lane);
                preloaded = true;
            }
        }
    }
    pdl_wait();
    const int ng = *a.n_groups;
    for (int g = (int) by; g < ng; g += (int) gridDim.y) {
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        if (e0 >= e1) continue;
        const int ex = a.ent_expert_ids[a.ent_dst[e0]];
        if (ex < 0) continue;
        const Exl3ExpertDesc& d = a.descs[ex];
        const int n = a.is_down ? (int) d.d_n : (int) d.gu_n;
        const int window = a.is_down ? (int) d.d_window : (int) d.gu_window;
        const uint32_t mult = a.is_down ? d.d_mult : d.gu_mult;
        const uint32_t mask0 = a.is_down ? d.d_mask0 : d.gu_mask0;
        const uint32_t mask1 = a.is_down ? d.d_mask1 : d.gu_mask1;
        const size_t moff = a.is_down ? (size_t) d.down_off : (size_t) m * (size_t) d.up_off;
        const size_t bwords = (size_t) (band >> 1) * (size_t) kt_n * (size_t) n + (size_t) (band & 1) * (size_t) (n >> 1);
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff) + bwords;
        const ActRef xm{a.x.hi + (size_t) m * a.cap * a.n_in, a.x.lo + (size_t) m * a.cap * a.n_in,
                        a.x.inv + (size_t) m * a.cap * (a.n_in / kHad)};
        float* om = a.out + (size_t) m * a.cap * a.n_out;
        const bool more_groups = g + (int) gridDim.y < ng;
        if (n <= 42) {
            for (int e = e0; e < e1; e += 8)
                band_entries_pair_dyn<1, NWARP, 16>(tiles, n, mult, mask0, mask1, xm, (size_t) e,
                                                    min(8, e1 - e), a.n_in, om + (size_t) e * a.n_out, a.n_out,
                                                    band, part, wsmem, preloaded && (g == (int) by) && (e == e0),
                                                    e + 8 < e1 || more_groups);
        } else if (window == cpu::kStqPairW18Window) {
            band_entries_w18_static_dispatch<NWARP>(n, mult, mask0, mask1, tiles, xm, e0, e1, a.n_in, om, a.n_out,
                                                    band, part, wsmem, preloaded && (g == (int) by), more_groups);
        } else {
            for (int e = e0; e < e1; e += 8)
                band_entries_pair_dyn<2, NWARP, 16>(tiles, n, mult, mask0, mask1, xm, (size_t) e,
                                                    min(8, e1 - e), a.n_in, om + (size_t) e * a.n_out, a.n_out,
                                                    band, part, wsmem, preloaded && (g == (int) by) && (e == e0),
                                                    e + 8 < e1 || more_groups);
        }
    }
}

template<int NWARP>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 4 ? 6 : (NWARP == 5 ? 4 : (NWARP == 6 ? 4 : 3))) exl3_pair_rows_v8_dev_kernel(
    PairV8DevArgs a) {
    // CUDA 13.3 spills one register per thread at five warps. Use spare shared memory within the launch bounds.
    if constexpr (NWARP == 5) asm volatile(".pragma \"enable_smem_spilling\";");
    __shared__ float part[NWARP][8][16];
    __shared__ uint32_t wsmem[NWARP][2][4][32];
    exl3_pair_rows_v8_dev_stage<NWARP>(a, blockIdx.x, blockIdx.y, part, wsmem);
}

}  // namespace
}  // namespace basalt::kernels
