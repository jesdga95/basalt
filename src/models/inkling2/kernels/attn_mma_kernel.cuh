// src/models/inkling2/kernels/attn_mma_kernel.cuh - the tensor-core shared-KV kernel of attn.cu for the full-attention
// decode windows.
#pragma once

#include "attn_common.cuh"

#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/inkling2/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::models::inkling2 {
namespace {

// Tensor-core shared-KV split kernel for full-cache and window-ring decode attention.
// One block handles up to BM query rows (BM=16: up to 5 verify rows; BM=32: up to 10 verify rows) per KV head and split,
// reading K and V once per chunk of 64 cells with coalesced 128-bit loads and pipelined prefetch.
template <bool FP8, int BM, int KH = 64, bool NVFP4 = false>
__global__ void __launch_bounds__(128, NVFP4 ? (BM == 16 ? 4 : 3) : (KH == 32 ? (BM == 16 ? 5 : 3) : (BM == 16 ? 3 : 2)))
attn_mma_kernel(AttnArgs a, int total_rows, int tiles_per_seg, int z, int z_stride,
                float* __restrict__ part_ml, float* __restrict__ part_acc) {
    constexpr int HD = kHeadDim;
    constexpr int CHUNK = 64;
    constexpr int LD = HD + 8;       // padded fp16 stride: bank-conflict-free ldmatrix
    constexpr int NT = HD / 32;      // 4 tiles of 8 dims per warp
    constexpr int MT = BM / 16;      // 1 or 2 M-tiles of 16 query rows
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    static_assert(!NVFP4 || (KH == 64 && kKvNvfp4RowBytes == 80 && HD == 128), "NVFP4 raw tile expects 80B rows");

    union alignas(16) ScoreRow {
        float s[CHUNK + 1];
        __half p[CHUNK + 8];
    };
    __shared__ __align__(16) __half qs[BM][LD];
    __shared__ __align__(16) __half kvs[NVFP4 ? 1 : KH][NVFP4 ? 1 : LD];
    struct alignas(16) Nvfp4RawRow {
        uint8_t codes[HD / 2];
        uint16_t scales[HD / 32];   // 8 E4M3 scale bytes as 4 pairs (native uint16_t reads for QK and PV)
        uint32_t pad[2];            // 80 bytes total = 5 x 16B (20 banks -> conflict-free across g=0..7)
    };
    static_assert(sizeof(Nvfp4RawRow) == kKvNvfp4RowBytes && alignof(Nvfp4RawRow) == 16 && offsetof(Nvfp4RawRow, scales) == 64 && offsetof(Nvfp4RawRow, pad) == 72, "Nvfp4RawRow layout");
    __shared__ Nvfp4RawRow raw_kv[NVFP4 ? 2 : 1][NVFP4 ? CHUNK : 1];
    __shared__ ScoreRow sp[BM];
    __shared__ float rs[(KH == 64 && !NVFP4) ? BM : 1][(KH == 64 && !NVFP4) ? kRel : 1];
    __shared__ float rm[BM], rl[BM], ra[BM];
    __shared__ int rpos[BM], rlo[BM];

    bk::pdl_wait();
    bk::pdl_launch_dependents();

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int kvh = blockIdx.y, s = blockIdx.z;
    const bk::WindowSegs& at = seg_table(a.seg);
    const bool segmented = at.n > 0;
    const int seg = segmented ? (int) blockIdx.x / tiles_per_seg : 0;
    const int tile = segmented ? (int) blockIdx.x % tiles_per_seg : (int) blockIdx.x;
    if (segmented && seg >= at.n) return;
    const int row0 = segmented ? at.row0[seg] : 0;
    const int rows = (segmented ? at.row0[seg + 1] : total_rows) - row0;
    const int M = rows * kGroup, m0 = tile * BM;
    if (m0 >= M) return;
    const void* k_ptr = segmented ? a.seg.c[seg].k : a.k_cache;
    const void* v_ptr = segmented ? a.seg.c[seg].v : a.v_cache;

    if (tid < BM) {
        const int m = m0 + tid;
        const int p = m < M ? a.pos[row0 + m / kGroup] : -1;
        rpos[tid] = p;
        rlo[tid] = p >= 0 && a.window > 0 ? max(0, p - a.window + 1) : 0;
        rm[tid] = -INFINITY;
        rl[tid] = 0.0f;
        ra[tid] = 0.0f;
    }
    __syncthreads();

    int p_max = -1, lo_min = INT32_MAX;
#pragma unroll
    for (int i = 0; i < BM; ++i) {
        if (rpos[i] >= 0) {
            p_max = max(p_max, rpos[i]);
            lo_min = min(lo_min, rlo[i]);
        }
    }
    if (p_max < 0) return;

    const int n_chunks = p_max / CHUNK + 1;
    const int c_min = a.window > 0 ? (lo_min >> 6) : 0;
    const int rem = a.window > 0 ? (c_min & (kWindowMmaSplits - 1)) : 0;
    const int first_chunk = c_min + (s >= rem ? s - rem : z - rem + s);
    if (first_chunk >= n_chunks) return;

    const float qscale = a.scale * kLog2e;
    for (int idx = tid; idx < BM * HD; idx += 128) {
        const int i = idx / HD, d = idx - i * HD, m = m0 + i;
        const float v = m < M ? a.q[((size_t) (row0 + m / kGroup) * kHeads + (size_t) kvh * kGroup + (m % kGroup)) * HD + d] * qscale : 0.0f;
        qs[i][d] = __float2half_rn(v);
    }
    if constexpr (KH == 64 && !NVFP4) {
        for (int idx = tid; idx < BM * kRel; idx += 128) {
            const int i = idx / kRel, k = idx - i * kRel, m = m0 + i;
            rs[i][k] = m < M ? a.r[((size_t) (row0 + m / kGroup) * kHeads + (size_t) kvh * kGroup + (m % kGroup)) * kRel + k] * kLog2e : 0.0f;
        }
    }

    constexpr int kRowBytes = NVFP4 ? kKvNvfp4RowBytes : FP8 ? HD : HD * 2;
    const uint8_t* kbase = static_cast<const uint8_t*>(k_ptr) + (size_t) kvh * kRowBytes;
    const uint8_t* vbase = static_cast<const uint8_t*>(v_ptr) + (size_t) kvh * kRowBytes;

    // 16-byte coalesced loads: NVFP4 (32 elems/load, NI=2), FP8 (16 elems/load, NI=4), FP16 (8 elems/load, NI=8)
    constexpr int kElems = NVFP4 ? 32 : FP8 ? 16 : 8;
    constexpr int NI = KH * HD / kElems / 128;
    const uint32_t cap32 = (uint32_t) a.cap;

    float acc[MT][NT][4];
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int n = 0; n < NT; ++n) acc[t][n][0] = acc[t][n][1] = acc[t][n][2] = acc[t][n][3] = 0.0f;

    if constexpr (NVFP4) {
        // Stage raw 80B NVFP4 rows (64B codes + 8B scales + 8B pad = 5 x 16B) directly into raw_kv[2][64][80] via
        // cp.async.cg, overlapping V with QK MMA and K[next] with softmax + PV MMA, and decode directly into MMA
        // B-operand registers via hardware cvt.rn.f16x2.e2m1x2 (80B stride = 20 banks -> conflict-free across g=0..7).
        const auto cp_raw_tile = [&](int slot, const uint8_t* base, int c0) {
            const uint32_t base_cell = a.window > 0 ? ((uint32_t) c0 % cap32) : (uint32_t) c0;
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int idx = tid + j * 128;
                if (idx < CHUNK * 5) {
                    const int cell = idx / 5;
                    const int q = idx - cell * 5;
                    const int key = c0 + cell;
                    const bool ok = (key >= lo_min && key <= p_max);
                    uint32_t rkey = base_cell + (uint32_t) cell;
                    if (a.window > 0 && rkey >= cap32) rkey = (rkey - cap32 < cap32) ? (rkey - cap32) : (rkey % cap32);
                    const uint8_t* src = ok ? (base + (size_t) rkey * kKvHeads * kKvNvfp4RowBytes + (size_t) q * 16) : base;
                    const unsigned sa = attn_mma::smem_u32(&raw_kv[slot][cell]) + 16u * (unsigned) q;
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                                 :: "r"(sa), "l"(src), "r"(ok ? 16 : 0) : "memory");
                }
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };

        const int odd = g & 1;
        const int gp = g >> 1;
        const unsigned pv_perm = odd ? 0x7632u : 0x5410u;

        cp_raw_tile(0, kbase, first_chunk * CHUNK);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();   // qs and raw_kv[0] (K[first_chunk]) ready

        for (int chunk = first_chunk; chunk < n_chunks; chunk += z) {
            const int c0 = chunk * CHUNK;
            cp_raw_tile(1, vbase, c0);   // overlap V[chunk] load with QK MMA

            {
                // Share each qs ldsm_x4 across both key blocks (nc0 = warp, nc1 = warp + 4) to halve qs SMEM traffic.
                float s4[2][MT][4];
#pragma unroll
                for (int nb = 0; nb < 2; ++nb)
#pragma unroll
                    for (int t = 0; t < MT; ++t) s4[nb][t][0] = s4[nb][t][1] = s4[nb][t][2] = s4[nb][t][3] = 0.0f;
                const Nvfp4RawRow& krow0 = raw_kv[0][warp * 8 + g];
                const Nvfp4RawRow& krow1 = raw_kv[0][(warp + 4) * 8 + g];
                const unsigned scp0[4] = {
                    nvfp4_e4m3x2_h2(krow0.scales[0]), nvfp4_e4m3x2_h2(krow0.scales[1]),
                    nvfp4_e4m3x2_h2(krow0.scales[2]), nvfp4_e4m3x2_h2(krow0.scales[3]),
                };
                const unsigned scp1[4] = {
                    nvfp4_e4m3x2_h2(krow1.scales[0]), nvfp4_e4m3x2_h2(krow1.scales[1]),
                    nvfp4_e4m3x2_h2(krow1.scales[2]), nvfp4_e4m3x2_h2(krow1.scales[3]),
                };
#pragma unroll
                for (int kb = 0; kb < HD / 16; ++kb) {
                    const unsigned perm = (kb & 1) ? 0x3232u : 0x1010u;
                    const unsigned sc0 = __byte_perm(scp0[kb >> 1], scp0[kb >> 1], perm);
                    const unsigned sc1 = __byte_perm(scp1[kb >> 1], scp1[kb >> 1], perm);
                    unsigned b00, b01, b10, b11;
                    decode4_nvfp4_h2(krow0.codes[kb * 8 + c], krow0.codes[kb * 8 + 4 + c], sc0, sc0, b00, b01);
                    decode4_nvfp4_h2(krow1.codes[kb * 8 + c], krow1.codes[kb * 8 + 4 + c], sc1, sc1, b10, b11);
#pragma unroll
                    for (int t = 0; t < MT; ++t) {
                        unsigned a0, a1, a2, a3;
                        ldsm_x4(a0, a1, a2, a3, &qs[t * 16 + (lane & 15)][kb * 16 + (lane >> 4) * 8]);
                        mma16816(s4[0][t], a0, a1, a2, a3, b00, b01);
                        mma16816(s4[1][t], a0, a1, a2, a3, b10, b11);
                    }
                }
#pragma unroll
                for (int nb = 0; nb < 2; ++nb) {
                    const int nc = warp + nb * 4;
#pragma unroll
                    for (int t = 0; t < MT; ++t) {
                        sp[t * 16 + g].s[nc * 8 + 2 * c] = s4[nb][t][0];
                        sp[t * 16 + g].s[nc * 8 + 2 * c + 1] = s4[nb][t][1];
                        sp[t * 16 + g + 8].s[nc * 8 + 2 * c] = s4[nb][t][2];
                        sp[t * 16 + g + 8].s[nc * 8 + 2 * c + 1] = s4[nb][t][3];
                    }
                }
            }
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();   // QK done with raw_kv[0], sp.s ready, and raw_kv[1] (V[chunk]) landed

            if (chunk + z < n_chunks) cp_raw_tile(0, kbase, (chunk + z) * CHUNK);   // overlap K[next] with softmax + PV

            for (int i = warp; i < BM; i += 4) {
                const int p = rpos[i];
                if (p < 0) {
                    // Zero padded-row probabilities so sp[i].p is cleanly active for PV ldmatrix without running softmax.
                    sp[i].p[lane] = __ushort_as_half(0);
                    sp[i].p[lane + 32] = __ushort_as_half(0);
                    continue;
                }
                const int lo = rlo[i];
                const bool maybe_rel = (p - c0) < (kExtent + CHUNK);
                const int m = m0 + i;
                const float* rptr = maybe_rel
                                        ? (a.r + ((size_t) (row0 + m / kGroup) * kHeads + (size_t) kvh * kGroup + (m % kGroup)) * kRel)
                                        : nullptr;
                float pv_row[CHUNK / 32], mx = -INFINITY;
#pragma unroll
                for (int u = 0; u < CHUNK / 32; ++u) {
                    const int cc = lane + 32 * u;
                    const int key = c0 + cc;
                    float val = -INFINITY;
                    if (key >= lo && key <= p) {
                        val = sp[i].s[cc];
                        if (maybe_rel) {
                            const int dist = p - key;
                            if (dist < kExtent) {
                                float b = 0.0f;
#pragma unroll
                                for (int ri = 0; ri < kRel; ++ri) {
                                    const float rv = __fmul_rn(__ldg(rptr + ri), kLog2e);
                                    b = fmaf(rv, __ldg(a.rel_table + ri * kExtent + dist), b);
                                }
                                val += b;
                            }
                        }
                    }
                    pv_row[u] = val;
                    mx = fmaxf(mx, val);
                }
                mx = warp_max(mx);
                const float mold = rm[i], mnew = fmaxf(mold, mx);
                __syncwarp();
                float l = 0.0f;
#pragma unroll
                for (int u = 0; u < CHUNK / 32; ++u) {
                    const float pr = pv_row[u] == -INFINITY ? 0.0f : exp2f(pv_row[u] - mnew);
                    sp[i].p[lane + 32 * u] = __float2half_rn(pr);
                    l += pr;
                }
                l = warp_sum(l);
                if (lane == 0) {
                    const float alpha = mx == -INFINITY ? 1.0f : (mold == -INFINITY ? 0.0f : exp2f(mold - mnew));
                    ra[i] = alpha;
                    if (mx > -INFINITY) {
                        rl[i] = fmaf(rl[i], alpha, l);
                        rm[i] = mnew;
                    }
                }
            }
            __syncthreads();   // sp.p and ra ready for PV MMA

#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const float ag = ra[t * 16 + g], ag8 = ra[t * 16 + g + 8];
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    acc[t][n][0] *= ag;
                    acc[t][n][1] *= ag;
                    acc[t][n][2] *= ag8;
                    acc[t][n][3] *= ag8;
                }
            }
#pragma unroll
            for (int kk = 0; kk < CHUNK; kk += 16) {
                unsigned a[MT][4];
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    ldsm_x4(a[t][0], a[t][1], a[t][2], a[t][3], &sp[t * 16 + (lane & 15)].p[kk + (lane >> 4) * 8]);
                }
                const Nvfp4RawRow& vr0 = raw_kv[1][kk + 2 * c + odd];
                const Nvfp4RawRow& vr1 = raw_kv[1][kk + 2 * c + 8 + odd];
                const unsigned sc0_p = nvfp4_e4m3x2_h2(vr0.scales[warp]);
                const unsigned sc1_p = nvfp4_e4m3x2_h2(vr1.scales[warp]);
                const unsigned sc0_g0 = __byte_perm(sc0_p, sc0_p, 0x1010u);
                const unsigned sc0_g1 = __byte_perm(sc0_p, sc0_p, 0x3232u);
                const unsigned sc1_g0 = __byte_perm(sc1_p, sc1_p, 0x1010u);
                const unsigned sc1_g1 = __byte_perm(sc1_p, sc1_p, 0x3232u);
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const int boff = warp * 16 + n * 4 + gp;
                    unsigned h0, h1;
                    decode4_nvfp4_h2(vr0.codes[boff], vr1.codes[boff],
                                     n < 2 ? sc0_g0 : sc0_g1, n < 2 ? sc1_g0 : sc1_g1, h0, h1);
                    const unsigned p0 = __shfl_xor_sync(0xffffffffu, h0, 4);
                    const unsigned p1 = __shfl_xor_sync(0xffffffffu, h1, 4);
                    const unsigned b0 = __byte_perm(odd ? p0 : h0, odd ? h0 : p0, pv_perm);
                    const unsigned b1 = __byte_perm(odd ? p1 : h1, odd ? h1 : p1, pv_perm);
#pragma unroll
                    for (int t = 0; t < MT; ++t) mma16816(acc[t][n], a[t][0], a[t][1], a[t][2], a[t][3], b0, b1);
                }
            }
            if (chunk + z < n_chunks) {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncthreads();   // PV done with raw_kv[1] & sp.p, and raw_kv[0] (K[next]) landed
            }
        }
    } else if constexpr (KH == 64) {
        uint4 pk[NI], pv[NI];
        unsigned pmask = 0;
        const auto fetch = [&](int c0) {
            pmask = 0;
            const uint32_t base_cell = a.window > 0 ? ((uint32_t) c0 % cap32) : (uint32_t) c0;
#pragma unroll
            for (int j = 0; j < NI; ++j) {
                const int idx = tid + j * 128;
                const int cell = idx / (HD / kElems), d0 = (idx - cell * (HD / kElems)) * kElems;
                const int key = c0 + cell;
                if (key >= lo_min && key <= p_max) {
                    uint32_t rkey = base_cell + (uint32_t) cell;
                    if (a.window > 0 && rkey >= cap32) rkey -= cap32;
                    const size_t off = (size_t) rkey * kKvHeads * kRowBytes + (size_t) d0 * (FP8 ? 1 : 2);
                    pk[j] = *reinterpret_cast<const uint4*>(kbase + off);
                    pv[j] = *reinterpret_cast<const uint4*>(vbase + off);
                    pmask |= 1u << j;
                }
            }
        };
        const auto commit_buf = [&](const uint4 (&p)[NI]) {
#pragma unroll
            for (int j = 0; j < NI; ++j) {
                const int idx = tid + j * 128;
                const int cell = idx / (HD / kElems), d0 = (idx - cell * (HD / kElems)) * kElems;
                if constexpr (FP8) {
                    uint4 w0 = make_uint4(0, 0, 0, 0), w1 = make_uint4(0, 0, 0, 0);
                    if ((pmask >> j) & 1u) {
                        w0 = fp8x8_to_f16x8(make_uint2(p[j].x, p[j].y));
                        w1 = fp8x8_to_f16x8(make_uint2(p[j].z, p[j].w));
                    }
                    *reinterpret_cast<uint4*>(&kvs[cell][d0]) = w0;
                    *reinterpret_cast<uint4*>(&kvs[cell][d0 + 8]) = w1;
                } else {
                    const uint4 w = ((pmask >> j) & 1u) ? p[j] : make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&kvs[cell][d0]) = w;
                }
            }
        };

        fetch(first_chunk * CHUNK);
        __syncthreads();

        for (int chunk = first_chunk; chunk < n_chunks; chunk += z) {
            const int c0 = chunk * CHUNK;
            commit_buf(pk);
            __syncthreads();

            for (int nc = warp; nc < CHUNK / 8; nc += 4) {
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    float s4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int k = 0; k < HD; k += 16) {
                        unsigned a0, a1, a2, a3, b0, b1;
                        ldsm_x4(a0, a1, a2, a3, &qs[t * 16 + (lane & 15)][k + (lane >> 4) * 8]);
                        ldsm_x2(b0, b1, &kvs[nc * 8 + (lane & 7)][k + ((lane >> 3) & 1) * 8]);
                        mma16816(s4, a0, a1, a2, a3, b0, b1);
                    }
                    sp[t * 16 + g].s[nc * 8 + 2 * c] = s4[0];
                    sp[t * 16 + g].s[nc * 8 + 2 * c + 1] = s4[1];
                    sp[t * 16 + g + 8].s[nc * 8 + 2 * c] = s4[2];
                    sp[t * 16 + g + 8].s[nc * 8 + 2 * c + 1] = s4[3];
                }
            }
            __syncthreads();

            commit_buf(pv);
            if (chunk + z < n_chunks) fetch((chunk + z) * CHUNK);

            for (int i = warp; i < BM; i += 4) {
                const int p = rpos[i], lo = rlo[i];
                const bool maybe_rel = p >= 0 && (p - c0) < (kExtent + CHUNK);
                float pv_row[CHUNK / 32], mx = -INFINITY;
#pragma unroll
                for (int u = 0; u < CHUNK / 32; ++u) {
                    const int cc = lane + 32 * u;
                    const int key = c0 + cc;
                    float val = -INFINITY;
                    if (p >= 0 && key >= lo && key <= p) {
                        val = sp[i].s[cc];
                        if (maybe_rel) {
                            const int dist = p - key;
                            if (dist < kExtent) {
                                float b = 0.0f;
#pragma unroll
                                for (int ri = 0; ri < kRel; ++ri) b = fmaf(rs[i][ri], a.rel_table[ri * kExtent + dist], b);
                                val += b;
                            }
                        }
                    }
                    pv_row[u] = val;
                    mx = fmaxf(mx, val);
                }
                mx = warp_max(mx);
                const float mold = rm[i], mnew = fmaxf(mold, mx);
                __syncwarp();   // order every lane's sp[i].s and rm[i] reads before sp[i].p and rm[i] are overwritten
                float l = 0.0f;
#pragma unroll
                for (int u = 0; u < CHUNK / 32; ++u) {
                    const float pr = pv_row[u] == -INFINITY ? 0.0f : exp2f(pv_row[u] - mnew);
                    sp[i].p[lane + 32 * u] = __float2half_rn(pr);
                    l += pr;
                }
                l = warp_sum(l);
                if (lane == 0) {
                    const float alpha = mx == -INFINITY ? 1.0f : (mold == -INFINITY ? 0.0f : exp2f(mold - mnew));
                    ra[i] = alpha;
                    if (mx > -INFINITY) {
                        rl[i] = fmaf(rl[i], alpha, l);
                        rm[i] = mnew;
                    }
                }
            }
            __syncthreads();

#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const float ag = ra[t * 16 + g], ag8 = ra[t * 16 + g + 8];
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    acc[t][n][0] *= ag;
                    acc[t][n][1] *= ag;
                    acc[t][n][2] *= ag8;
                    acc[t][n][3] *= ag8;
                }
            }
#pragma unroll
            for (int kk = 0; kk < CHUNK; kk += 16) {
                unsigned b0[NT], b1[NT];
#pragma unroll
                for (int n = 0; n < NT; ++n) ldsm_x2_t(b0[n], b1[n], &kvs[kk + (lane & 15)][warp * (HD / 4) + n * 8]);
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    unsigned a0, a1, a2, a3;
                    ldsm_x4(a0, a1, a2, a3, &sp[t * 16 + (lane & 15)].p[kk + (lane >> 4) * 8]);
#pragma unroll
                    for (int n = 0; n < NT; ++n) mma16816(acc[t][n], a0, a1, a2, a3, b0[n], b1[n]);
                }
            }
            __syncthreads();
        }
    } else {
        uint4 pbuf[NI];
        unsigned pmask = 0;
        const auto fetch_half = [&](const uint8_t* base, int c0) {
            pmask = 0;
            const uint32_t base_cell = a.window > 0 ? ((uint32_t) c0 % cap32) : (uint32_t) c0;
#pragma unroll
            for (int j = 0; j < NI; ++j) {
                const int idx = tid + j * 128;
                const int cell = idx / (HD / kElems), d0 = (idx - cell * (HD / kElems)) * kElems;
                const int key = c0 + cell;
                if (key >= lo_min && key <= p_max) {
                    uint32_t rkey = base_cell + (uint32_t) cell;
                    if (a.window > 0 && rkey >= cap32) rkey -= cap32;
                    const size_t off = (size_t) rkey * kKvHeads * kRowBytes + (size_t) d0 * (FP8 ? 1 : 2);
                    pbuf[j] = __ldcg(reinterpret_cast<const uint4*>(base + off));
                    pmask |= 1u << j;
                }
            }
        };
        const auto commit_buf = [&]() {
#pragma unroll
            for (int j = 0; j < NI; ++j) {
                const int idx = tid + j * 128;
                const int cell = idx / (HD / kElems), d0 = (idx - cell * (HD / kElems)) * kElems;
                if constexpr (FP8) {
                    uint4 w0 = make_uint4(0, 0, 0, 0), w1 = make_uint4(0, 0, 0, 0);
                    if ((pmask >> j) & 1u) {
                        w0 = fp8x8_to_f16x8(make_uint2(pbuf[j].x, pbuf[j].y));
                        w1 = fp8x8_to_f16x8(make_uint2(pbuf[j].z, pbuf[j].w));
                    }
                    *reinterpret_cast<uint4*>(&kvs[cell][d0]) = w0;
                    *reinterpret_cast<uint4*>(&kvs[cell][d0 + 8]) = w1;
                } else {
                    const uint4 w = ((pmask >> j) & 1u) ? pbuf[j] : make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&kvs[cell][d0]) = w;
                }
            }
        };
        const auto qk_half = [&](int col0) {
            const int nc = warp;
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                float s4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int k = 0; k < HD; k += 16) {
                    unsigned a0, a1, a2, a3, b0, b1;
                    ldsm_x4(a0, a1, a2, a3, &qs[t * 16 + (lane & 15)][k + (lane >> 4) * 8]);
                    ldsm_x2(b0, b1, &kvs[nc * 8 + (lane & 7)][k + ((lane >> 3) & 1) * 8]);
                    mma16816(s4, a0, a1, a2, a3, b0, b1);
                }
                sp[t * 16 + g].s[col0 + nc * 8 + 2 * c] = s4[0];
                sp[t * 16 + g].s[col0 + nc * 8 + 2 * c + 1] = s4[1];
                sp[t * 16 + g + 8].s[col0 + nc * 8 + 2 * c] = s4[2];
                sp[t * 16 + g + 8].s[col0 + nc * 8 + 2 * c + 1] = s4[3];
            }
        };
        const auto pv_half = [&](int kk0) {
#pragma unroll
            for (int kk = 0; kk < KH; kk += 16) {
                unsigned b0[NT], b1[NT];
#pragma unroll
                for (int n = 0; n < NT; ++n) ldsm_x2_t(b0[n], b1[n], &kvs[kk + (lane & 15)][warp * (HD / 4) + n * 8]);
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    unsigned a0, a1, a2, a3;
                    ldsm_x4(a0, a1, a2, a3, &sp[t * 16 + (lane & 15)].p[kk0 + kk + (lane >> 4) * 8]);
#pragma unroll
                    for (int n = 0; n < NT; ++n) mma16816(acc[t][n], a0, a1, a2, a3, b0[n], b1[n]);
                }
            }
        };

        fetch_half(kbase, first_chunk * CHUNK);
        __syncthreads();

        for (int chunk = first_chunk; chunk < n_chunks; chunk += z) {
            const int c0 = chunk * CHUNK;
            commit_buf();
            __syncthreads();
            fetch_half(kbase, c0 + KH);
            qk_half(0);
            __syncthreads();

            commit_buf();
            __syncthreads();
            fetch_half(vbase, c0);
            qk_half(KH);
            __syncthreads();

            commit_buf();
            for (int i = warp; i < BM; i += 4) {
                const int p = rpos[i], lo = rlo[i];
                const bool maybe_rel = p >= 0 && (p - c0) < (kExtent + CHUNK);
                const int m = m0 + i;
                const float* rptr = maybe_rel
                                        ? (a.r + ((size_t) (row0 + m / kGroup) * kHeads + (size_t) kvh * kGroup + (m % kGroup)) * kRel)
                                        : nullptr;
                float pv_row[CHUNK / 32], mx = -INFINITY;
#pragma unroll
                for (int u = 0; u < CHUNK / 32; ++u) {
                    const int cc = lane + 32 * u;
                    const int key = c0 + cc;
                    float val = -INFINITY;
                    if (p >= 0 && key >= lo && key <= p) {
                        val = sp[i].s[cc];
                        if (maybe_rel) {
                            const int dist = p - key;
                            if (dist < kExtent) {
                                float b = 0.0f;
#pragma unroll
                                for (int ri = 0; ri < kRel; ++ri) {
                                    const float rv = __fmul_rn(__ldg(rptr + ri), kLog2e);
                                    b = fmaf(rv, __ldg(a.rel_table + ri * kExtent + dist), b);
                                }
                                val += b;
                            }
                        }
                    }
                    pv_row[u] = val;
                    mx = fmaxf(mx, val);
                }
                mx = warp_max(mx);
                const float mold = rm[i], mnew = fmaxf(mold, mx);
                __syncwarp();   // order every lane's sp[i].s and rm[i] reads before sp[i].p and rm[i] are overwritten
                float l = 0.0f;
#pragma unroll
                for (int u = 0; u < CHUNK / 32; ++u) {
                    const float pr = pv_row[u] == -INFINITY ? 0.0f : exp2f(pv_row[u] - mnew);
                    sp[i].p[lane + 32 * u] = __float2half_rn(pr);
                    l += pr;
                }
                l = warp_sum(l);
                if (lane == 0) {
                    const float alpha = mx == -INFINITY ? 1.0f : (mold == -INFINITY ? 0.0f : exp2f(mold - mnew));
                    ra[i] = alpha;
                    if (mx > -INFINITY) {
                        rl[i] = fmaf(rl[i], alpha, l);
                        rm[i] = mnew;
                    }
                }
            }
            __syncthreads();

            fetch_half(vbase, c0 + KH);
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const float ag = ra[t * 16 + g], ag8 = ra[t * 16 + g + 8];
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    acc[t][n][0] *= ag;
                    acc[t][n][1] *= ag;
                    acc[t][n][2] *= ag8;
                    acc[t][n][3] *= ag8;
                }
            }
            pv_half(0);
            __syncthreads();

            commit_buf();
            __syncthreads();
            if (chunk + z < n_chunks) fetch_half(kbase, (chunk + z) * CHUNK);
            pv_half(KH);
            __syncthreads();
        }
    }

#pragma unroll
    for (int t = 0; t < MT; ++t) {
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const int i = t * 16 + g + 8 * hr, m = m0 + i;
            if (m >= M) continue;
            const int r = row0 + m / kGroup, h = m % kGroup;
            const size_t slot = ((size_t) r * kHeads + (size_t) kvh * kGroup + h) * z_stride + s;
            if (warp == 0 && c == 0) {
                part_ml[slot * 2] = rm[i] == -INFINITY ? -INFINITY : rm[i] * kLn2;
                part_ml[slot * 2 + 1] = rl[i];
            }
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int d = warp * (HD / 4) + n * 8 + 2 * c;
                const float v0 = rm[i] == -INFINITY ? 0.0f : acc[t][n][2 * hr] + 0.0f;
                const float v1 = rm[i] == -INFINITY ? 0.0f : acc[t][n][2 * hr + 1] + 0.0f;
                part_acc[slot * HD + d] = v0;
                part_acc[slot * HD + d + 1] = v1;
            }
        }
    }
}

}  // namespace
}  // namespace basalt::models::inkling2
