// src/kernels/cuda/gqa_decode_nvfp4.cuh - raw-fragment NVFP4 decode attention (HD = 256) for gqa_decode_mma.cuh:
// stages packed E2M1 codes and E4M3 scales with cp.async directly into compact raw shared memory and decodes MMA B
// fragments in registers, preserving the FP16-tile path's exact arithmetic and bits.
#pragma once

#include "fp4_cvt.cuh"
#include "gqa_decode.cuh"
#include "gqa_mma.cuh"

#include "basalt/kernels/cuda_launch.hpp"
#include "basalt/kernels/kv_cells.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstring>

namespace basalt::kernels {
namespace {

constexpr int kNv4Row = 144;   // 128 code bytes (256 E2M1 values) + 16 E4M3 scale bytes: 9 x 16 B, 36 words

template <int NTL>
struct DecodeNv4Smem;

template <>
struct DecodeNv4Smem<1> {
    static constexpr int kPL = CHUNK + 8;   // 40 halves = 80 B/row: 16-byte aligned for ldmatrix
    alignas(16) __half qs[16][256];
    alignas(16) uint8_t kr[CHUNK][kNv4Row];
    alignas(16) uint8_t vr[CHUNK][kNv4Row];
    alignas(16) float ss[16][36];
    alignas(16) __half ps[16][kPL];
    float rm[16], rl[16], ra[16];
    int64_t rlo[16], rhi[16];
};

template <>
struct DecodeNv4Smem<2> {
    alignas(16) __half qs[32][256];
    alignas(16) uint8_t kr[CHUNK][kNv4Row];
    alignas(16) uint8_t vr[CHUNK][kNv4Row];
    alignas(16) float2 s_exch[2][2][16][8];   // [tile][half][row][8 float2]: warps of a tile split QK 16/16 keys
    int64_t rlo[32], rhi[32];
};

static_assert(sizeof(DecodeNv4Smem<1>) <= 22 * 1024, "NVFP4 NTL=1 decode stays within 22 KiB static shared memory");
static_assert(sizeof(DecodeNv4Smem<2>) <= 32 * 1024, "NVFP4 NTL=2 decode stays within 32 KiB static shared memory");

__device__ __forceinline__ unsigned nv4_pack_h2(__half2 h) {
    unsigned u;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

__device__ __forceinline__ uint32_t nv4_load_u32(const void* p) {
    uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ uint4 nv4_load_u128(const void* p) {
    uint4 v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ void nv4_cp_async16_cg(void* dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void nv4_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void nv4_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

// Two E2M1 nibbles (low = lane 0, high = lane 1) converted to f16x2 and scaled by `sc2` (exact in fp16).
__device__ __forceinline__ unsigned nv4_e2m1x2_scale(unsigned code_byte, unsigned sc2) {
    unsigned out;
    asm("{\n"
        ".reg .b8 b;\n"
        ".reg .b32 t;\n"
        "cvt.u8.u32 b, %1;\n"
        "cvt.rn.f16x2.e2m1x2 t, b;\n"
        "mul.rn.f16x2 %0, t, %2;\n"
        "}\n"
        : "=r"(out)
        : "r"(code_byte), "r"(sc2));
    return out;
}

// Stage cells [from, to) of K (IsV == false) or V (IsV == true) into compact raw SMEM (128 code bytes + 16 scale bytes).
// `cell0` is `c0 % cap` precomputed once outside the chunk loop to avoid 64-bit modulo inside the pipeline.
// Out-of-range cells zero-fill in hardware via cp.async; zeroed code (0) and scale (0) decode to exact +0.0h.
template <bool IsV>
__device__ __forceinline__ void nv4_stage_plane(uint8_t (&dst)[CHUNK][kNv4Row], int64_t c0, int64_t cell0, int64_t hi_max,
                                                int from, int to, int64_t cap, int n_kv, int kvh, const KvInt8& q8,
                                                const KvFar& fr, int tid) {
    const int lane_in_row = tid & 7;
    const int row_base = tid >> 3;   // 0..15
    const KvInt8& fb = fr.at == 0 ? fr.q8 : q8;
    const uint8_t* fb_c = reinterpret_cast<const uint8_t*>(IsV ? fb.v : fb.k);
    const uint8_t* fb_s = reinterpret_cast<const uint8_t*>(IsV ? fb.vs : fb.ks);
#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const int cell = iter * 16 + row_base;
        if (cell < from || cell >= to) continue;
        const bool ok = (c0 + cell) < hi_max;
        int64_t ce = cell0 + cell;
        if (ce >= cap) ce -= cap;
        const bool far_kv = ok && kv_far(fr, ce);
        const KvInt8& c8 = far_kv ? fr.q8 : q8;
        const uint8_t* csrc =
            ok ? (kv_head(reinterpret_cast<const uint8_t*>(IsV ? c8.v : c8.k), c8.cs, ce, n_kv, kvh, 128) + lane_in_row * 16)
               : fb_c;
        nv4_cp_async16_cg(&dst[cell][lane_in_row * 16], csrc, ok);
        if (lane_in_row == 0) {
            const uint8_t* ssrc =
                ok ? kv_head(reinterpret_cast<const uint8_t*>(IsV ? c8.vs : c8.ks), c8.cs, ce, n_kv, kvh, 16) : fb_s;
            nv4_cp_async16_cg(&dst[cell][128], ssrc, ok);
        }
    }
}

// Decode two E2M1 code bytes (each a pair of adjacent dims) scaled by their broadcast fp16x2 group scales.
__device__ __forceinline__ void nv4_e2m1x2_pair_scale(unsigned b0_in, unsigned b1_in, unsigned sc0, unsigned sc1,
                                                      unsigned& d0, unsigned& d1) {
    asm("{\n"
        ".reg .b8 a0, a1, a2, a3, c0, c1, c2, c3;\n"
        ".reg .b32 t0, t1;\n"
        "mov.b32 {a0, a1, a2, a3}, %2;\n"
        "mov.b32 {c0, c1, c2, c3}, %3;\n"
        "cvt.rn.f16x2.e2m1x2 t0, a0;\n"
        "cvt.rn.f16x2.e2m1x2 t1, c0;\n"
        "mul.rn.f16x2 %0, t0, %4;\n"
        "mul.rn.f16x2 %1, t1, %5;\n"
        "}\n"
        : "=r"(d0), "=r"(d1)
        : "r"(b0_in), "r"(b1_in), "r"(sc0), "r"(sc1));
}

// Decode one 64-dim block (8 tiles of 8 dims, 4 NVFP4 scale groups) of V for cells kk + {2c, 2c+1, 2c+8, 2c+9} and
// accumulate P V into `acc[0..7]` on mma.m16n8k16. Even/odd `g` decode adjacent rows and exchange via XOR-4 shuffle +
// byte_perm, halving V SMEM byte loads and scale conversions with zero bit-shift nibble packing.
__device__ __forceinline__ void nv4_pv_block64(const uint8_t (&vr)[CHUNK][kNv4Row], int kk, int d_block64, int g, int c,
                                               unsigned a0, unsigned a1, unsigned a2, unsigned a3, float (*acc)[4]) {
    const int odd = g & 1, gp = g >> 1;
    const int r0 = kk + 2 * c + odd, r8 = r0 + 8;
    const int sc_off = 128 + d_block64 * 4;
    uint32_t slo0, shi0, slo8, shi8;
    e4m3x4_f16x2(nv4_load_u32(&vr[r0][sc_off]), slo0, shi0);
    e4m3x4_f16x2(nv4_load_u32(&vr[r8][sc_off]), slo8, shi8);
    const unsigned sc0[4] = {__byte_perm(slo0, slo0, 0x1010u), __byte_perm(slo0, slo0, 0x3232u),
                             __byte_perm(shi0, shi0, 0x1010u), __byte_perm(shi0, shi0, 0x3232u)};
    const unsigned sc8[4] = {__byte_perm(slo8, slo8, 0x1010u), __byte_perm(slo8, slo8, 0x3232u),
                             __byte_perm(shi8, shi8, 0x1010u), __byte_perm(shi8, shi8, 0x3232u)};
    // Even lanes take {local.lo, peer.lo}, odd lanes {peer.hi, local.hi}.
    const unsigned pv_perm = odd ? 0x3276u : 0x5410u;
    const int c_base = d_block64 * 32 + gp;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        const int off = c_base + n * 4;
        unsigned h0, h1;
        nv4_e2m1x2_pair_scale(vr[r0][off], vr[r8][off], sc0[n >> 1], sc8[n >> 1], h0, h1);
        const unsigned p0 = __shfl_xor_sync(0xffffffffu, h0, 4);
        const unsigned p1 = __shfl_xor_sync(0xffffffffu, h1, 4);
        const unsigned b0 = __byte_perm(h0, p0, pv_perm);
        const unsigned b1 = __byte_perm(h1, p1, pv_perm);
        mma16816(acc[n], a0, a1, a2, a3, b0, b1);
    }
}

template <int NTL, class SegView>
__device__ __forceinline__ void decode_mma_nvfp4_dev(const float* q_all, int n_head, int n_kv, const SegView& segs,
                                                     int n_chunks, float scale, float* part_all, int bx, int by, int bz,
                                                     int gx, int tid) {
    static_assert(CHUNK == 32, "NVFP4 decode requires CHUNK == 32");
    static_assert(NTL == 1 || NTL == 2, "NVFP4 decode supports NTL 1 or 2");
    constexpr int HD = 256;
    constexpr int R = 16 * NTL;
    __shared__ __align__(16) DecodeNv4Smem<NTL> sm;
    pdl_launch_dependents();

    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int kvh = by, G = n_head / n_kv;
    const int* tile0 = seg_tile0(segs);
    const int* rows0 = seg_row0(segs);
    const int sk = seg_of(tile0, seg_n(segs), bz), row0 = rows0[sk], T = rows0[sk + 1] - row0;
    const Range r = seg_range(segs, sk);
    const KvInt8 q8 = seg_q8(segs, sk);
    const KvFar fr = seg_far(segs, sk);
    const float* q = q_all + (int64_t) row0 * n_head * HD;
    float* part = part_all + (int64_t) row0 * n_head * gx * (HD + 2);
    const int M = T * G, m0 = (bz - tile0[sk]) * R;

    if (tid < R) {
        const int m = m0 + tid;
        sm.rlo[tid] = m < M ? row_lo(r, m / G) : 0;
        sm.rhi[tid] = m < M ? row_hi(r, m / G) : 0;
        if constexpr (NTL == 1) {
            sm.rm[tid] = kNeg;
            sm.rl[tid] = 0.0f;
        }
    }
    __syncthreads();

    int64_t hi_max = 0, tile_hi0 = 0, tile_hi1 = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) tile_hi0 = max(tile_hi0, sm.rhi[i]);
    hi_max = tile_hi0;
    if constexpr (NTL == 2) {
#pragma unroll
        for (int i = 0; i < 16; ++i) tile_hi1 = max(tile_hi1, sm.rhi[16 + i]);
        hi_max = max(hi_max, tile_hi1);
    }
    const int64_t own = row_pos0(r);
    const int64_t base = row_base_from(r, own);
    const int64_t first_c0 = (base + bx) * CHUNK;
    if (first_c0 >= hi_max) return;

    const int64_t first_cell0 = first_c0 % r.cap;
    const int64_t step_cells = ((int64_t) gx * CHUNK) % r.cap;
    const int pre = (int) max((int64_t) 0, min((int64_t) CHUNK, own - first_c0));
    const bool has_first = bx < n_chunks && first_c0 < hi_max;
    if (has_first && pre > 0) {
        if (pre == CHUNK) {
            nv4_stage_plane<false>(sm.kr, first_c0, first_cell0, hi_max, 0, CHUNK, r.cap, n_kv, kvh, q8, fr, tid);
            nv4_cp_commit();
            nv4_stage_plane<true>(sm.vr, first_c0, first_cell0, hi_max, 0, CHUNK, r.cap, n_kv, kvh, q8, fr, tid);
            nv4_cp_commit();
        } else {
            nv4_stage_plane<false>(sm.kr, first_c0, first_cell0, hi_max, 0, pre, r.cap, n_kv, kvh, q8, fr, tid);
            nv4_stage_plane<true>(sm.vr, first_c0, first_cell0, hi_max, 0, pre, r.cap, n_kv, kvh, q8, fr, tid);
            nv4_cp_commit();
        }
    }
    pdl_wait();

    // Load XOR-swizzled query tiles into shared memory (float4 when 16-byte aligned; overlaps chunk 0 cp.async).
    if (reinterpret_cast<uintptr_t>(q) % 16 != 0) {
        for (int idx = tid; idx < R * HD; idx += 128) {
            const int i = idx / HD, d = idx - i * HD, m = m0 + i;
            const float v = m < M ? q[((int64_t) (m / G) * n_head + kvh * G + m % G) * HD + d] * scale : 0.0f;
            sm.qs[i][d ^ ((i & 7) << 3)] = __float2half_rn(v);
        }
    } else {
        constexpr int NQ4 = R * HD / 4 / 128;
        constexpr int kQStep = NTL == 2 ? 8 : NQ4;
#pragma unroll
        for (int b = 0; b < NQ4; b += kQStep) {
            float4 qv[kQStep];
#pragma unroll
            for (int j = 0; j < kQStep; ++j) {
                const int idx = tid + (b + j) * 128, i = idx / (HD / 4), d = (idx - i * (HD / 4)) * 4, m = m0 + i;
                qv[j] = m < M ? *reinterpret_cast<const float4*>(q + ((int64_t) (m / G) * n_head + kvh * G + m % G) * HD + d)
                              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
#pragma unroll
            for (int j = 0; j < kQStep; ++j) {
                const int idx = tid + (b + j) * 128, i = idx / (HD / 4), d = (idx - i * (HD / 4)) * 4, m = m0 + i;
                const float4 v = m < M ? make_float4(qv[j].x * scale, qv[j].y * scale, qv[j].z * scale, qv[j].w * scale)
                                       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const __half2 lo = __halves2half2(__float2half_rn(v.x), __float2half_rn(v.y));
                const __half2 hi = __halves2half2(__float2half_rn(v.z), __float2half_rn(v.w));
                const uint2 u = make_uint2(nv4_pack_h2(lo), nv4_pack_h2(hi));
                std::memcpy(&sm.qs[i][d ^ ((i & 7) << 3)], &u, sizeof(u));
            }
        }
    }

    if (has_first && pre < CHUNK) {
        nv4_stage_plane<false>(sm.kr, first_c0, first_cell0, hi_max, pre, CHUNK, r.cap, n_kv, kvh, q8, fr, tid);
        nv4_cp_commit();
        nv4_stage_plane<true>(sm.vr, first_c0, first_cell0, hi_max, pre, CHUNK, r.cap, n_kv, kvh, q8, fr, tid);
        nv4_cp_commit();
    }

    [[maybe_unused]] float acc1[NTL == 1 ? 8 : 1][4];
    [[maybe_unused]] float acc2[NTL == 2 ? 16 : 1][4];
    [[maybe_unused]] float rmr[2] = {kNeg, kNeg}, rlr[2] = {0.0f, 0.0f};
    if constexpr (NTL == 1) {
#pragma unroll
        for (int n = 0; n < 8; ++n) acc1[n][0] = acc1[n][1] = acc1[n][2] = acc1[n][3] = 0.0f;
    } else {
#pragma unroll
        for (int n = 0; n < 16; ++n) acc2[n][0] = acc2[n][1] = acc2[n][2] = acc2[n][3] = 0.0f;
    }

    int64_t cur_cell0 = first_cell0;
    for (int chunk = bx; chunk < n_chunks; chunk += gx) {
        const int64_t c0 = (base + chunk) * CHUNK;
        if (c0 >= hi_max) break;
        const int next_chunk = chunk + gx;
        const int64_t next_c0 = (base + next_chunk) * CHUNK;
        const bool has_next = next_chunk < n_chunks && next_c0 < hi_max;
        int64_t next_cell0 = cur_cell0 + step_cells;
        if (next_cell0 >= r.cap) next_cell0 -= r.cap;

        nv4_cp_wait<1>();
        __syncthreads();

        if constexpr (NTL == 2) {
            // Split QK between the tile's two warps (dh=0: keys 0..15, dh=1: keys 16..31) and exchange halves across
            // the existing post-QK barrier, halving QK dequantization and MMA work with zero extra barriers.
            const int j = warp >> 1, dh = warp & 1;
            const bool active = c0 < (j == 0 ? tile_hi0 : tile_hi1);
            float shalf[2][4];
            if (active) {
                shalf[0][0] = shalf[0][1] = shalf[0][2] = shalf[0][3] = 0.0f;
                shalf[1][0] = shalf[1][1] = shalf[1][2] = shalf[1][3] = 0.0f;
                const int rk0 = (dh * 2) * 8 + g;
                const int rk1 = rk0 + 8;
#pragma unroll
                for (int kg = 0; kg < 4; ++kg) {
                    const uint32_t w0 = nv4_load_u32(&sm.kr[rk0][128 + kg * 4]);
                    const uint32_t w1 = nv4_load_u32(&sm.kr[rk1][128 + kg * 4]);
                    uint32_t slo0, shi0, slo1, shi1;
                    e4m3x4_f16x2(w0, slo0, shi0);
                    e4m3x4_f16x2(w1, slo1, shi1);
                    const unsigned sc0[4] = {__byte_perm(slo0, slo0, 0x1010u), __byte_perm(slo0, slo0, 0x3232u),
                                             __byte_perm(shi0, shi0, 0x1010u), __byte_perm(shi0, shi0, 0x3232u)};
                    const unsigned sc1[4] = {__byte_perm(slo1, slo1, 0x1010u), __byte_perm(slo1, slo1, 0x3232u),
                                             __byte_perm(shi1, shi1, 0x1010u), __byte_perm(shi1, shi1, 0x3232u)};
#pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const int k = kg * 64 + ks * 16;
                        unsigned a0, a1, a2, a3;
                        const int rq = 16 * j + (lane & 15);
                        ldsm_x4(a0, a1, a2, a3, &sm.qs[rq][(k + (lane >> 4) * 8) ^ ((rq & 7) << 3)]);
                        const int kb = (k >> 1) + c;
                        mma16816(shalf[0], a0, a1, a2, a3, nv4_e2m1x2_scale(sm.kr[rk0][kb], sc0[ks]),
                                 nv4_e2m1x2_scale(sm.kr[rk0][kb + 4], sc0[ks]));
                        mma16816(shalf[1], a0, a1, a2, a3, nv4_e2m1x2_scale(sm.kr[rk1][kb], sc1[ks]),
                                 nv4_e2m1x2_scale(sm.kr[rk1][kb + 4], sc1[ks]));
                    }
                }
                const int x0 = c ^ ((g & 2) << 1);
                const int x1 = x0 ^ 4;
                sm.s_exch[j][dh][g][x0] = make_float2(shalf[0][0], shalf[0][1]);
                sm.s_exch[j][dh][g + 8][x0] = make_float2(shalf[0][2], shalf[0][3]);
                sm.s_exch[j][dh][g][x1] = make_float2(shalf[1][0], shalf[1][1]);
                sm.s_exch[j][dh][g + 8][x1] = make_float2(shalf[1][2], shalf[1][3]);
            }
            __syncthreads();
            if (has_next) nv4_stage_plane<false>(sm.kr, next_c0, next_cell0, hi_max, 0, CHUNK, r.cap, n_kv, kvh, q8, fr, tid);
            nv4_cp_commit();

            float s[CHUNK / 8][4];
            if (active) {
                const int other = dh ^ 1;
                const int x0 = c ^ ((g & 2) << 1);
                const int x1 = x0 ^ 4;
                const float2 e0a = sm.s_exch[j][other][g][x0];
                const float2 e0b = sm.s_exch[j][other][g + 8][x0];
                const float2 e1a = sm.s_exch[j][other][g][x1];
                const float2 e1b = sm.s_exch[j][other][g + 8][x1];
                if (dh == 0) {
                    s[0][0] = shalf[0][0]; s[0][1] = shalf[0][1]; s[0][2] = shalf[0][2]; s[0][3] = shalf[0][3];
                    s[1][0] = shalf[1][0]; s[1][1] = shalf[1][1]; s[1][2] = shalf[1][2]; s[1][3] = shalf[1][3];
                    s[2][0] = e0a.x; s[2][1] = e0a.y; s[2][2] = e0b.x; s[2][3] = e0b.y;
                    s[3][0] = e1a.x; s[3][1] = e1a.y; s[3][2] = e1b.x; s[3][3] = e1b.y;
                } else {
                    s[0][0] = e0a.x; s[0][1] = e0a.y; s[0][2] = e0b.x; s[0][3] = e0b.y;
                    s[1][0] = e1a.x; s[1][1] = e1a.y; s[1][2] = e1b.x; s[1][3] = e1b.y;
                    s[2][0] = shalf[0][0]; s[2][1] = shalf[0][1]; s[2][2] = shalf[0][2]; s[2][3] = shalf[0][3];
                    s[3][0] = shalf[1][0]; s[3][1] = shalf[1][1]; s[3][2] = shalf[1][2]; s[3][3] = shalf[1][3];
                }

                const int ia = 16 * j + g, ib = ia + 8;
                float mxa = kNeg, mxb = kNeg;
#pragma unroll
                for (int nc = 0; nc < CHUNK / 8; ++nc)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int64_t pos = c0 + nc * 8 + 2 * c + e;
                        s[nc][e] = row_vis(r, (m0 + ia) / G, pos, sm.rlo[ia], sm.rhi[ia], own) ? s[nc][e] : -INFINITY;
                        s[nc][2 + e] = row_vis(r, (m0 + ib) / G, pos, sm.rlo[ib], sm.rhi[ib], own) ? s[nc][2 + e] : -INFINITY;
                        mxa = fmaxf(mxa, s[nc][e]);
                        mxb = fmaxf(mxb, s[nc][2 + e]);
                    }
#pragma unroll
                for (int o = 1; o <= 2; o <<= 1) {
                    mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, o));
                    mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, o));
                }
                const float mna = fmaxf(rmr[0], mxa), mnb = fmaxf(rmr[1], mxb);
#pragma unroll
                for (int nc = 0; nc < CHUNK / 8; ++nc)
#pragma unroll
                    for (int q4 = 0; q4 < 4; ++q4)
                        s[nc][q4] = s[nc][q4] == -INFINITY ? 0.0f : exp2f(s[nc][q4] - (q4 < 2 ? mna : mnb));
                float l[2];
#pragma unroll
                for (int hr = 0; hr < 2; ++hr) {
                    float w[2];
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float u0 = s[0][2 * hr + e] + s[2][2 * hr + e], u1 = s[1][2 * hr + e] + s[3][2 * hr + e];
                        w[e] = u0 + u1;
                        w[e] += __shfl_xor_sync(0xffffffffu, w[e], 2);
                        w[e] += __shfl_xor_sync(0xffffffffu, w[e], 1);
                    }
                    l[hr] = w[0] + w[1];
                }
                const float ala = exp2f(rmr[0] - mna), alb = exp2f(rmr[1] - mnb);
                rlr[0] = fmaf(rlr[0], ala, l[0]);
                rlr[1] = fmaf(rlr[1], alb, l[1]);
                rmr[0] = mna;
                rmr[1] = mnb;
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    acc2[n][0] *= ala;
                    acc2[n][1] *= ala;
                    acc2[n][2] *= alb;
                    acc2[n][3] *= alb;
                }
            }
            nv4_cp_wait<1>();
            __syncthreads();
            if (active) {
                const auto h2 = [](float lo, float hi) { return nv4_pack_h2(__floats2half2_rn(lo, hi)); };
#pragma unroll
                for (int kk = 0; kk < CHUNK; kk += 16) {
                    const int k2 = kk >> 4;
                    const unsigned a0 = h2(s[2 * k2][0], s[2 * k2][1]), a1 = h2(s[2 * k2][2], s[2 * k2][3]);
                    const unsigned a2 = h2(s[2 * k2 + 1][0], s[2 * k2 + 1][1]), a3 = h2(s[2 * k2 + 1][2], s[2 * k2 + 1][3]);
                    nv4_pv_block64(sm.vr, kk, dh * 2, g, c, a0, a1, a2, a3, &acc2[0]);
                    nv4_pv_block64(sm.vr, kk, dh * 2 + 1, g, c, a0, a1, a2, a3, &acc2[8]);
                }
            }
            __syncthreads();
            if (has_next) nv4_stage_plane<true>(sm.vr, next_c0, next_cell0, hi_max, 0, CHUNK, r.cap, n_kv, kvh, q8, fr, tid);
            nv4_cp_commit();
        } else {
            // NTL = 1: warp w computes S = Q K^T for cells 8*w .. 8*w + 7
            if (c0 < tile_hi0) {
                float s4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const int rk = warp * 8 + g;
                const uint4 sw4 = nv4_load_u128(&sm.kr[rk][128]);
#pragma unroll
                for (int kg = 0; kg < 4; ++kg) {
                    const uint32_t sw = (kg == 0) ? sw4.x : (kg == 1) ? sw4.y : (kg == 2) ? sw4.z : sw4.w;
                    uint32_t slo, shi;
                    e4m3x4_f16x2(sw, slo, shi);
                    const unsigned sc[4] = {__byte_perm(slo, slo, 0x1010u), __byte_perm(slo, slo, 0x3232u),
                                            __byte_perm(shi, shi, 0x1010u), __byte_perm(shi, shi, 0x3232u)};
#pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const int k = kg * 64 + ks * 16;
                        unsigned a0, a1, a2, a3;
                        const int rq = lane & 15;
                        ldsm_x4(a0, a1, a2, a3, &sm.qs[rq][(k + (lane >> 4) * 8) ^ ((rq & 7) << 3)]);
                        const int kb = (k >> 1) + c;
                        const unsigned b0 = nv4_e2m1x2_scale(sm.kr[rk][kb], sc[ks]);
                        const unsigned b1 = nv4_e2m1x2_scale(sm.kr[rk][kb + 4], sc[ks]);
                        mma16816(s4, a0, a1, a2, a3, b0, b1);
                    }
                }
                sm.ss[g][warp * 8 + 2 * c] = s4[0];
                sm.ss[g][warp * 8 + 2 * c + 1] = s4[1];
                sm.ss[g + 8][warp * 8 + 2 * c] = s4[2];
                sm.ss[g + 8][warp * 8 + 2 * c + 1] = s4[3];
            }
            __syncthreads();
            if (has_next) nv4_stage_plane<false>(sm.kr, next_c0, next_cell0, hi_max, 0, CHUNK, r.cap, n_kv, kvh, q8, fr, tid);
            nv4_cp_commit();

            // Online softmax per row; __syncwarp() ensures all lanes read sm.rm[i] before lane 0 updates it.
            if (c0 < tile_hi0) {
                for (int i = warp; i < 16; i += 4) {
                    const int64_t pos = c0 + lane;
                    const float pv = row_vis(r, (m0 + i) / G, pos, sm.rlo[i], sm.rhi[i], own) ? sm.ss[i][lane] : -INFINITY;
                    float mx = pv;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                    const float mold = sm.rm[i], mnew = fmaxf(mold, mx);
                    __syncwarp();
                    const float p = pv == -INFINITY ? 0.0f : exp2f(pv - mnew);
                    sm.ps[i][lane] = __float2half_rn(p);
                    const float l = warp_sum(p);
                    if (lane == 0) {
                        const float alpha = exp2f(mold - mnew);
                        sm.ra[i] = alpha;
                        sm.rl[i] = fmaf(sm.rl[i], alpha, l);
                        sm.rm[i] = mnew;
                    }
                }
            }
            nv4_cp_wait<1>();
            __syncthreads();

            // O = O alpha + P V: warp w owns dims 64*w .. 64*w + 63
            if (c0 < tile_hi0) {
                const float ag = sm.ra[g], ag8 = sm.ra[g + 8];
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    acc1[n][0] *= ag;
                    acc1[n][1] *= ag;
                    acc1[n][2] *= ag8;
                    acc1[n][3] *= ag8;
                }
#pragma unroll
                for (int kk = 0; kk < CHUNK; kk += 16) {
                    unsigned a0, a1, a2, a3;
                    ldsm_x4(a0, a1, a2, a3, &sm.ps[lane & 15][kk + (lane >> 4) * 8]);
                    nv4_pv_block64(sm.vr, kk, warp, g, c, a0, a1, a2, a3, acc1);
                }
            }
            __syncthreads();
            if (has_next) nv4_stage_plane<true>(sm.vr, next_c0, next_cell0, hi_max, 0, CHUNK, r.cap, n_kv, kvh, q8, fr, tid);
            nv4_cp_commit();
        }
        cur_cell0 = next_cell0;
    }
    if (has_first) nv4_cp_wait<0>();

    if constexpr (NTL == 2) {
        const int j = warp >> 1, dh = warp & 1;
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const int m = m0 + 16 * j + g + 8 * hr;
            if (m >= M) continue;
            float* out = part + (((int64_t) (m / G) * n_head + (int64_t) kvh * G + m % G) * gx + bx) * (HD + 2);
            if (dh == 0 && c == 0) {
                out[0] = rmr[hr];
                out[1] = rlr[hr];
            }
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                const int d = dh * 128 + n * 8 + 2 * c;
                out[2 + d] = acc2[n][2 * hr];
                out[3 + d] = acc2[n][2 * hr + 1];
            }
        }
    } else {
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const int i = g + 8 * hr, m = m0 + i;
            if (m >= M) continue;
            float* out = part + (((int64_t) (m / G) * n_head + (int64_t) kvh * G + m % G) * gx + bx) * (HD + 2);
            if (warp == 0 && c == 0) {
                out[0] = sm.rm[i];
                out[1] = sm.rl[i];
            }
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int d = warp * 64 + n * 8 + 2 * c;
                out[2 + d] = acc1[n][2 * hr];
                out[3 + d] = acc1[n][2 * hr + 1];
            }
        }
    }
}

template <int NTL, class SegView, class Kernel>
void ensure_nv4_carveout(Kernel kernel, cudaStream_t s = nullptr) {
    static std::atomic<int> state[64];   // 0 = unknown, 1 = configured, -1 = unsupported
    int dev = 0;
    const cudaError_t dev_err = cudaGetDevice(&dev);
    if (dev_err != cudaSuccess) {
        basalt::log::warn("basalt", "gqa decode nvfp4: cudaGetDevice failed before carveout setup: %s",
                          cudaGetErrorString(dev_err));
        return;
    }
    if (dev < 0 || dev >= 64) return;
    if (state[dev].load(std::memory_order_acquire) != 0) return;
    if (s) {
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        const cudaError_t cap_err = cudaStreamIsCapturing(s, &st);
        if (cap_err != cudaSuccess) {
            basalt::log::warn("basalt", "gqa decode nvfp4: cudaStreamIsCapturing failed before carveout setup: %s",
                              cudaGetErrorString(cap_err));
            return;
        }
        if (st != cudaStreamCaptureStatusNone) return;
    }
    const cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if (err == cudaSuccess) {
        state[dev].store(1, std::memory_order_release);
    } else if (err == cudaErrorStreamCaptureUnsupported || err == cudaErrorStreamCaptureInvalidated) {
        (void) cudaGetLastError();
    } else if (err == cudaErrorInvalidValue || err == cudaErrorNotSupported) {
        (void) cudaGetLastError();
        state[dev].store(-1, std::memory_order_release);
    } else {
        basalt::log::warn("basalt", "gqa decode nvfp4: carveout setup failed: %s", cudaGetErrorString(err));
    }
}

// Early PDL launch can concentrate a partial wave of long-lived scan CTAs on the first available SMs.
// Estimate scan length from capacity so the decision is stable across graph replays.  Keep PDL for the merge.
inline bool nv4_skip_pdl(dim3 grid, int n_chunks, int ntl, cudaStream_t s) {
    if (n_chunks <= 4 * (int) grid.x) return false;
    const int sms = cuda_launch::device_sms(s);
    if (sms <= 0) return false;
    const int64_t ctas = (int64_t) grid.x * grid.y * grid.z;
    const int max_per_sm = (ntl == 1) ? 4 : 2;
    return ctas < (int64_t) max_per_sm * sms;
}

}  // namespace
}  // namespace basalt::kernels
