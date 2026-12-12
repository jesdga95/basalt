// src/models/qwen4exp/prefill/moe_fused_iq_v2.cuh - the v2 kernel of moe_fused_iq.cu (IQ3_XXS gate/up, IQ4_NL down):
// raw weight bytes by cp.async, decoded straight into the MMA fragments, items from an atomic counter.
#pragma once

#include "moe_fused_iq_dev.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

#include <cstdint>

namespace basalt::prefill::fused {
namespace {
// ---- v2 (see the top of the file).  A work item: 256 weight rows (gate/up: 128 features, the gate and up rows of 8
// features per m16 tile as above; down: 256 outputs) x up to 128 routed rows of one expert (group()'s 64-row tiles
// in pairs).  8 warps, warp w: weight rows 32 w.. (two m16 tiles) x all the item's routed rows (16 n8 tiles).  Along
// K: chunks of 128 values (the activations: codes and d_x per 32, two stages) and units of raw weight bytes (an
// IQ3_XXS super-block = two chunks, or four IQ4_NL blocks = one chunk, two buffers), one barrier per chunk.
constexpr int V2_THREADS = 256;
constexpr int V2_WR = 256;                                  // weight rows per item
constexpr int V2_NR = 128;                                  // routed rows per item
constexpr int V2_CSTR = 144;                                // bytes per routed row of a chunk: 128 codes + 16
constexpr int V2_ACT = V2_NR * V2_CSTR + 4 * V2_NR * 4;     // a chunk: codes [NR][CSTR], then d_x [4][NR]
constexpr int V2_PF = 2;                                    // raw units into L2 ahead
static_assert(V2_THREADS == V2_WR, "a thread per weight row for the L2 prefetches");
constexpr int V2_SMEM_MAX = 99 * 1024;                     // dynamic shared memory a block may opt into
// gate/up: d_w's factor on the super-block's d
__host__ __device__ constexpr float v2_dsf(int t) { return t == T_IQ3_XXS ? 0.25f : t == T_IQ3_S ? 1.0f : 0.125f; }
template <int WT, bool GU> struct V2 {
    static constexpr int K = GU ? GU_ROWS_K : D_ROWS_K;
    static constexpr int NC = K / 128;                      // chunks
    // raw bytes of a row per unit: gate/up a 256-value super-block, down a 128-value chunk of 18-byte blocks
    static constexpr int RB = GU ? block_bytes(WT) : (WT == T_Q2_0 ? 2 : 4) * 18;
    static constexpr int CPR = GU ? 2 : 1;                  // chunks per unit
    static constexpr int NU = NC / CPR;
    // the raw copies' granularity: 16 bytes, or 4 where a unit and its offset within 16 would not fit a slot
    static constexpr int CG = RB + 14 <= 112 ? 16 : 4;
    // bytes per row of a raw buffer: >= RB + CG - 2 (the blobs are 2-byte aligned), a multiple of 16, 20 or 28 words
    // (rows g = 0..7 of a decode load fall in distinct banks)
    static constexpr int SLOT = RB + CG - 2 <= 80 ? 80 : 112;
    static constexpr int NP = SLOT / CG;
    static constexpr bool P16 = GU && per16(WT);            // a scale per 16 values: two m16n8k16 per sub-block
    static constexpr int NFB = (GU ? 1280 : 2560) / V2_WR;  // items per routed-row pair of tiles
    static constexpr int ACT_LD = K / 64 * AB;              // bytes per activation row (a token, or a row of H)
    static constexpr int OFF_RAW = 2 * V2_ACT;
    static constexpr int RAWBUF = V2_WR * SLOT;
    static constexpr int OFF_SROW = OFF_RAW + 2 * RAWBUF;
    static constexpr int OFF_GRID = OFF_SROW + V2_NR * 4;
    // the codebook in shared memory when it fits, else read from global memory
    static constexpr int GSM = GU && OFF_GRID + grid_bytes(WT) + 16 <= V2_SMEM_MAX ? grid_bytes(WT) : 0;
    static constexpr int OFF_MISC = OFF_GRID + GSM;
    static constexpr int SMEM = OFF_MISC + 16;
    static_assert(SLOT >= RB + CG - 2 && SLOT % 16 == 0 && NC % CPR == 0 && SMEM <= V2_SMEM_MAX, "v2 layout");
    static_assert(V2_WR * NP % V2_THREADS == 0 && V2_NR * 12 % V2_THREADS == 0, "v2 copy loops");
    static_assert(8 * V2_NR * 4 <= V2_ACT, "the H scale exchange fits in a chunk stage");
};

// GU: gate/up rows of format WT against the tokens' activations, SwiGLU, H to int8 per 32 features into `out`.  !GU:
// down rows of format WT against H, FP32 into `dm`.  `ctr`: the launch's item counter, zero at the start.
template <int WT, bool GU>
__global__ void __launch_bounds__(V2_THREADS, 1)
v2_kernel(const Batch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
          const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm, int* __restrict__ ctr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using C = V2<WT, GU>;
    extern __shared__ __align__(16) uint8_t smem[];
    int* srow = (int*) (smem + C::OFF_SROW);                   // the activation row of each routed row
    int* misc = (int*) (smem + C::OFF_MISC);                   // [0] an item, [1] the next item
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2;
    const uint32_t t = lane & 3;
    [[maybe_unused]] const uint32_t* sgrid = nullptr;
    if constexpr (GU) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        if constexpr (C::GSM > 0) {
            for (int i = tid; i < C::GSM / 4; i += V2_THREADS) ((uint32_t*) (smem + C::OFF_GRID))[i] = gs[i];
            sgrid = (const uint32_t*) (smem + C::OFF_GRID);
        } else {
            sgrid = gs;
        }
    }
    [[maybe_unused]] uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (!GU) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    const int t0 = tb.ts[b.e0], nwork = (tb.ts[b.e1] - t0) * C::NFB;
    // ldsm4 of a pair of n8 tiles: lanes 0-7 tile 2p bytes 0-15, 8-15 tile 2p bytes 16-31, 16-31 the same of 2p + 1
    const int b_lane = ((lane & 7) + 8 * (lane >> 4)) * V2_CSTR + 16 * ((lane >> 3) & 1);
    // local weight row r of item block f: gate/up - feature 128 f + 8 (r >> 4) + (r & 7), its up row when bit 3 is set
    auto row_ptr = [&](const uint8_t* bl, int f, int r) -> const uint8_t* {
        if constexpr (GU)
            return bl + ((r & 8) ? geo.up_off : 0) + (size_t) (128 * f + 8 * (r >> 4) + (r & 7)) * geo.gu_row;
        else
            return bl + geo.down_off + (size_t) (V2_WR * f + r) * geo.d_row;
    };
    auto prefetch_unit = [&](const uint8_t* p, int u) {   // a unit spans at most two lines
        pf_l2(p + u * C::RB);
        pf_l2(p + u * C::RB + C::RB - 1);
    };

    if (tid == 0) misc[0] = atomicAdd(ctr, 1);
    __syncthreads();                                            // misc[0], the codebook
    int w = misc[0];
    while (w < nwork) {
        const int2 tl = tb.tiles[t0 + w / C::NFB];
        const int fb = w % C::NFB, e = tl.x, row0 = tl.y;
        if (((row0 - tb.off[e]) & (V2_NR - 1)) != 0) {         // the second tile of an item: the next one
            __syncthreads();                                    // every thread has read misc[0]
            if (tid == 0) misc[0] = atomicAdd(ctr, 1);
            __syncthreads();
            w = misc[0];
            continue;
        }
        const int nrows = min(V2_NR, tb.off[e + 1] - row0), npairs = (nrows + 15) >> 4;
        const uint8_t* blob = b.blob[e - b.e0];
        int nxt = 0;
        if (tid == 0) nxt = atomicAdd(ctr, 1);                  // the next item, read after the first chunk
        if (tid < V2_NR) srow[tid] = tid < nrows ? (GU ? src[row0 + tid] : row0 + tid) : 0;
        // this lane's weight rows (m tile i, half hh: local row 32 warp + 16 i + 8 hh + g): their offset within 16
        uint32_t lo4[2][2];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh)
                lo4[i][hh] = (uint32_t) (uintptr_t) row_ptr(blob, fb, 32 * warp + 16 * i + 8 * hh + g) & (C::CG - 1u);
        const uint8_t* myrow = row_ptr(blob, fb, tid);
        __syncthreads();                                        // srow

        auto load_raw = [&](int u) {                            // unit u of every row into buffer u & 1
            const int dst = C::OFF_RAW + (u & 1) * C::RAWBUF;
#pragma unroll
            for (int k = 0; k < V2_WR * C::NP / V2_THREADS; ++k) {
                const int idx = tid + k * V2_THREADS, r = idx / C::NP, p = idx - r * C::NP;
                const uint8_t* a = row_ptr(blob, fb, r) + u * C::RB;
                const uint32_t mis = (uint32_t) (uintptr_t) a & (C::CG - 1u);
                if (p < (int) ((mis + C::RB + C::CG - 1) / C::CG)) {
                    if constexpr (C::CG == 16) cp16(smem + dst + r * C::SLOT + 16 * p, a - mis + 16 * p);
                    else cp4(smem + dst + r * C::SLOT + C::CG * p, a - mis + C::CG * p);
                }
            }
        };
        auto load_act = [&](int c) {                            // chunk c of every routed row into stage c & 1
            const int so = (c & 1) * V2_ACT;
#pragma unroll
            for (int k = 0; k < V2_NR * 12 / V2_THREADS; ++k) {
                const int idx = tid + k * V2_THREADS, r = idx / 12, p = idx - r * 12;
                if (r >= nrows) break;
                const uint8_t* s = act + (size_t) srow[r] * C::ACT_LD + (size_t) (2 * c) * AB;
                if (p < 8) cp16(smem + so + r * V2_CSTR + 16 * p, s + (p >> 2) * AB + 16 * (p & 3));
                else cp4(smem + so + V2_NR * V2_CSTR + 4 * ((p - 8) * V2_NR + r),
                         s + ((p - 8) >> 1) * AB + 64 + 4 * (p & 1));
            }
        };
        load_raw(0);
        load_act(0);
        cp_commit();
#pragma unroll
        for (int u = 1; u <= V2_PF; ++u)
            if (u < C::NU) prefetch_unit(myrow, u);

        float acc[2][16][4];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int n = 0; n < 16; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;
        uint32_t pr[2][2];                                      // the unit's rows in shared memory
        [[maybe_unused]] float dd[2][2];                        // gate/up: the super-block's d times v2_dsf
#pragma unroll 1
        for (int c = 0; c < C::NC; ++c) {
            cp_wait<0>();
            __syncthreads();                                    // chunk c landed; chunk c - 1 is done everywhere
            if (c + 1 < C::NC) {
                load_act(c + 1);
                if ((c + 1) % C::CPR == 0) {
                    const int u = (c + 1) / C::CPR;
                    load_raw(u);
                    if (u + V2_PF < C::NU) prefetch_unit(myrow, u + V2_PF);
                }
            }
            cp_commit();
            if (c == 1) {                                       // the next item's first units into L2
                const int wn = misc[1];
                if (wn < nwork) {
                    const int2 tn = tb.tiles[t0 + wn / C::NFB];
                    if (((tn.y - tb.off[tn.x]) & (V2_NR - 1)) == 0) {
                        const uint8_t* nrow = row_ptr(b.blob[tn.x - b.e0], wn % C::NFB, tid);
#pragma unroll
                        for (int u = 0; u < V2_PF; ++u)
                            if (u < C::NU) prefetch_unit(nrow, u);
                    }
                }
            }
            if (c % C::CPR == 0) {
                const int u = c / C::CPR;
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int hh = 0; hh < 2; ++hh) {
                        pr[i][hh] = C::OFF_RAW + (u & 1) * C::RAWBUF + (32 * warp + 16 * i + 8 * hh + g) * C::SLOT +
                                    ((lo4[i][hh] + u * C::RB) & (C::CG - 1u));
                        if constexpr (GU) dd[i][hh] = half_at(lds16(smem, pr[i][hh])) * v2_dsf(WT);
                    }
            }
            const int so = (c & 1) * V2_ACT;
#pragma unroll
            for (int j = 0; j < 4; ++j) {                       // the chunk's 32-value sub-blocks
                // A fragments: {row g lo, row g + 8 lo, row g hi, row g + 8 hi}; per row d_w and -1.5 * 2^23 * d_w
                // (P16: dw / nm the values 0-15, dw2 / nm2 the values 16-31)
                uint32_t a[2][4];
                float dw[2][2], nm[2][2];
                [[maybe_unused]] float dw2[2][2], nm2[2][2];
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int hh = 0; hh < 2; ++hh) {
                        uint32_t lo, hi;
                        float d0, d1;
                        v2_dec<WT>(smem, pr[i][hh], GU ? 4 * (c & 1) + j : j, t, sgrid, kv, GU ? dd[i][hh] : 0.0f, lo,
                                   hi, d0, d1);
                        a[i][hh] = lo;
                        a[i][2 + hh] = hi;
                        dw[i][hh] = d0;
                        nm[i][hh] = -MAGICF * d0;
                        if constexpr (C::P16) {
                            dw2[i][hh] = d1;
                            nm2[i][hh] = -MAGICF * d1;
                        }
                    }
                const float* sdx = (const float*) (smem + so + V2_NR * V2_CSTR) + j * V2_NR;
#pragma unroll
                for (int np = 0; np < 8; ++np) {
                    if (np >= npairs) break;
                    uint32_t bq[4];                             // {tile 2np b0, b1, tile 2np + 1 b0, b1}
                    ldsm4(bq, smem + so + b_lane + np * 16 * V2_CSTR + 32 * j);
#pragma unroll
                    for (int nn = 0; nn < 2; ++nn) {
                        const float2 dx = *(const float2*) (sdx + 16 * np + 8 * nn + 2 * t);
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            float* ac = acc[i][2 * np + nn];
                            if constexpr (C::P16) {
                                // the halves' dots each times their d_w, their sum times d_x
                                int d[4], e[4];
                                mma16(d, a[i][0], a[i][1], bq[2 * nn]);
                                mma16(e, a[i][2], a[i][3], bq[2 * nn + 1]);
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    const int h = q >> 1;
                                    const float v = __fmaf_rn(__int_as_float(d[q]), dw[i][h], nm[i][h]) +
                                                    __fmaf_rn(__int_as_float(e[q]), dw2[i][h], nm2[i][h]);
                                    ac[q] = __fmaf_rn(v, (q & 1) ? dx.y : dx.x, ac[q]);
                                }
                                continue;
                            }
                            int d[4];
                            mma32(d, a[i], bq[2 * nn], bq[2 * nn + 1]);
                            // D = 1.5 * 2^23 + dot (rows g, g + 8 x columns 2t, 2t + 1)
                            ac[0] = __fmaf_rn(__fmaf_rn(__int_as_float(d[0]), dw[i][0], nm[i][0]), dx.x, ac[0]);
                            ac[1] = __fmaf_rn(__fmaf_rn(__int_as_float(d[1]), dw[i][0], nm[i][0]), dx.y, ac[1]);
                            ac[2] = __fmaf_rn(__fmaf_rn(__int_as_float(d[2]), dw[i][1], nm[i][1]), dx.x, ac[2]);
                            ac[3] = __fmaf_rn(__fmaf_rn(__int_as_float(d[3]), dw[i][1], nm[i][1]), dx.y, ac[3]);
                        }
                    }
                }
            }
            if (c == 0 && tid == 0) misc[1] = nxt;
        }

        // columns past nrows hold garbage: they are never written, and no reduction below mixes columns
        if constexpr (GU) {
            // SwiGLU of feature 128 fb + 16 warp + 8 i + g; H per routed row and 32 features (warps 2k and 2k + 1):
            // each warp's max over its 16, exchanged through the chunk stage the last chunk did not use
            float* sam = (float*) (smem + (C::NC & 1) * V2_ACT);   // [warp][routed row]
#pragma unroll
            for (int n = 0; n < 16; ++n)
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    float am = 0.0f;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const float gt = acc[i][n][cc], up = acc[i][n][2 + cc];
                        const float h = gt / (1.0f + __expf(-gt)) * up;
                        acc[i][n][cc] = h;
                        am = fmaxf(am, fabsf(h));
                    }
#pragma unroll
                    for (int o = 4; o < 32; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    acc[0][n][2 + cc] = am;
                    if (g == 0) sam[warp * V2_NR + 8 * n + 2 * t + cc] = am;
                }
            __syncthreads();
            const int blk = 4 * fb + (warp >> 1), hh = blk & 1;
#pragma unroll
            for (int n = 0; n < 16; ++n)
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const int r = 8 * n + 2 * (int) t + cc;
                    const float am = fmaxf(acc[0][n][2 + cc], sam[(warp ^ 1) * V2_NR + r]);
                    if (r < nrows) {
                        const float inv = am > 0.0f ? 127.0f / am : 0.0f;
                        uint8_t* o = out + (size_t) (row0 + r) * (10 * AB) + (blk >> 1) * AB;
#pragma unroll
                        for (int i = 0; i < 2; ++i)
                            o[32 * hh + 16 * (warp & 1) + 8 * i + g] =
                                (uint8_t) (int8_t) __float2int_rn(acc[i][n][cc] * inv);
                        if ((warp & 1) == 0 && g == 0) *(float*) (o + 64 + 4 * hh) = am / 127.0f;
                    }
                }
        } else {
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int n = 0; n < 16; ++n)
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int r = 8 * n + 2 * (int) t + (q & 1);
                        if (r < nrows)
                            dm[(size_t) (row0 + r) * 2560 + V2_WR * fb + 32 * warp + 16 * i + 8 * (q >> 1) + g] =
                                acc[i][n][q];
                    }
        }
        __syncthreads();                                        // the item is done with every buffer; misc[1]
        w = misc[1];
    }
#endif
}
}  // namespace
}  // namespace basalt::prefill::fused
