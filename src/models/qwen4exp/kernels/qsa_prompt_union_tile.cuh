// src/models/qwen4exp/kernels/qsa_prompt_union_tile.cuh - the attention over a tile's union: one CTA per (tile,
// KV head), two warps per query (512 threads/CTA; adapted from NInfer, Apache-2.0: see qsa_prompt_union.cu's head
// and THIRD_PARTY_LICENSES).
#pragma once

#include "qsa_prompt_union_common.cuh"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {
namespace {

// ---- the attention over a tile's union: one CTA per (tile, KV head), two warps per query ----
// Each query in the UQ=8 tile is owned by a pair of warps (half 0 and half 1; 16 warps = 512 threads per CTA):
//   - QK splits the stage's NG key blocks across the two halves (each running k=0..15 in exact order),
//   - PV splits the 256 output dims across the two halves (dims 0..127 and 128..255, each running k=0..NG-1 in exact
//     order).
// Halving per-warp accumulator state (acc[8][4] instead of acc[16][4]) and QK score state keeps full Q (qf[16][2])
// in registers within 128 registers/thread (zero spills), doubling active warps per SM while remaining bitwise
// identical to single-warp-per-query accumulation.
template <bool Q8>
struct UnionSmem {
    static constexpr int N = Q8 ? 64 : 32;   // keys a stage
    static constexpr int NG = N / 16;
    union {
        struct {
            // Q8: dec holds the decoded FP16 tile (K, then V); the packed slot behind it the next codes and scales.
            // FP16: K in dec[0, N*256), V in dec[N*256, 2*N*256).
            alignas(16) uint16_t dec[Q8 ? N * 256 : 2 * N * 256];
            alignas(16) uint8_t codes[Q8 ? N * 256 : 16];
            alignas(16) uint16_t scales[Q8 ? N * 4 : 8];
        } c;
        alignas(16) uint16_t queries[UQ * UHEADS * 256];
    };
    alignas(16) unsigned pf[UQ][NG][32][2];   // packed FP16 probabilities shared between each query's warp pair
    alignas(16) float pair_ts[UQ][32][2];     // half 0's partial row sums (per lane) for exact left-to-right sum order
    alignas(16) float pair_m[UQ][2][UHEADS];  // per-half max logits (and epilogue inv-sum handoff)
    alignas(16) float pair_pmax[UQ][2];       // per-half epilogue amax for RowQ
    int rows[N];
    unsigned mask[N / 4];
    int ahead_rows[N];
    unsigned ahead_mask[N / 4];
};

template <bool Q8, bool GATE, bool BF>
__global__ void __launch_bounds__(512, 1)
    union_attn_kernel(const void* __restrict__ q, QsaAttnPools p, const UnionTile* __restrict__ tiles, int n_q,
                      int n_kv_heads, int page_size, float* __restrict__ attn, const void* __restrict__ qfull,
                      uint16_t* __restrict__ o16, RowQ rq) {
    using S = UnionSmem<Q8>;
    constexpr int N = S::N;
    constexpr int NG = S::NG;
    constexpr int NG_H = NG / 2;   // key-block count per warp half (2 for Q8, 1 for FP16)
    extern __shared__ __align__(16) unsigned char smem_raw[];
    S& s = *reinterpret_cast<S*>(smem_raw + smem_shift(smem_raw));
    const int group = (int) gridDim.x - 1 - (int) blockIdx.x, head = blockIdx.y;
    // split-D, launched after this grid, may start on the SMs these CTAs leave free: it reads only the tiles (written
    // by the union kernel, complete before this grid began) and writes only the other tiles' rows
    pdl_launch_dependents();
    const UnionTile& tile = tiles[group];
    const int count = tile.count;
    if (count == UFALLBACK) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int qidx = warp >> 1, half = warp & 1;
    const int qi = group * UQ + qidx;
    const bool live = qi < n_q && ((tile.live >> qidx) & 1u);
    const int n_head = n_kv_heads * UHEADS;
    const int end = count * 4;

    // Immediate barrier IDs (1..8, one per query warp pair): avoids CTA-wide barriers during softmax handoff.
    const auto pair_sync = [&]() {
        switch (qidx) {
            case 0: asm volatile("bar.sync 1, 64;\n" ::: "memory"); break;
            case 1: asm volatile("bar.sync 2, 64;\n" ::: "memory"); break;
            case 2: asm volatile("bar.sync 3, 64;\n" ::: "memory"); break;
            case 3: asm volatile("bar.sync 4, 64;\n" ::: "memory"); break;
            case 4: asm volatile("bar.sync 5, 64;\n" ::: "memory"); break;
            case 5: asm volatile("bar.sync 6, 64;\n" ::: "memory"); break;
            case 6: asm volatile("bar.sync 7, 64;\n" ::: "memory"); break;
            default: asm volatile("bar.sync 8, 64;\n" ::: "memory"); break;
        }
    };

    // Queries into shared memory (all 512 threads), then into both warps' MMA B-fragments (qf[16][2]).
    for (int i = t; i < UQ * UHEADS * 32; i += 512) {
        const int u = i / (UHEADS * 32), h = (i / 32) % UHEADS, d = (i % 32) * 8;
        const int row = group * UQ + u;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (row < n_q) {
            const size_t at = ((size_t) row * n_head + head * UHEADS + h) * 256 + d;
            if constexpr (BF) {
                const uint4 r = __ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(q) + at));
                v = make_uint4(pack_h2(bf_lo(r.x), bf_hi(r.x)), pack_h2(bf_lo(r.y), bf_hi(r.y)),
                               pack_h2(bf_lo(r.z), bf_hi(r.z)), pack_h2(bf_lo(r.w), bf_hi(r.w)));
            } else {
                const float4* src = reinterpret_cast<const float4*>(static_cast<const float*>(q) + at);
                const float4 x = __ldg(src), y = __ldg(src + 1);
                v = make_uint4(pack_h2(x.x, x.y), pack_h2(x.z, x.w), pack_h2(y.x, y.y), pack_h2(y.z, y.w));
            }
        }
        *reinterpret_cast<uint4*>(s.queries + (u * UHEADS + h) * 256 + swz(h, d)) = v;
    }
    __syncthreads();
    unsigned qf[16][2];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int r = lane & 7, d = k * 16 + ((lane >> 3) & 1) * 8;
        ldsm_x2(qf[k][0], qf[k][1], saddr(s.queries + (qidx * UHEADS + r) * 256 + swz(r, d)));
    }
    __syncthreads();

    const int8_t* kq = p.k_q;
    const int8_t* vq = p.v_q;
    const uint16_t* ksc = p.k_scale;
    const uint16_t* vsc = p.v_scale;
    const uint16_t* kh = p.k_pool;
    const uint16_t* vh = p.v_pool;

    // Rows and membership of the next stage fetched directly into SMEM ahead buffers by threads t < N/4.
    auto fetch_ahead = [&](int start) {
        if (t < N / 4) {
            const int e = start / 4 + t;
            unsigned m = 0u;
            int id = -1;
            if (e < count) {
                const UnionBlock b = tile.blocks[e];
                id = b.id;
                m = b.membership;
            }
            s.ahead_mask[t] = m;
            if (id < 0 || !m) {
#pragma unroll
                for (int r = 0; r < 4; ++r) s.ahead_rows[t * 4 + r] = -1;
            } else if (page_size == 4) {
                const int base = (__ldg(p.page_table + id) * n_kv_heads + head) * 4;
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    s.ahead_rows[t * 4 + r] = ((m >> (8 * r)) & 0xffu) ? base + r : -1;
            } else {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int row_val = -1;
                    if ((m >> (8 * r)) & 0xffu) {
                        const int cell = id * 4 + r;
                        const int page = __ldg(p.page_table + cell / page_size);
                        row_val = (page * n_kv_heads + head) * page_size + (cell % page_size);
                    }
                    s.ahead_rows[t * 4 + r] = row_val;
                }
            }
        }
    };
    auto publish_ahead = [&]() {
        if (t < N / 4) {
            s.mask[t] = s.ahead_mask[t];
#pragma unroll
            for (int r = 0; r < 4; ++r) s.rows[t * 4 + r] = s.ahead_rows[t * 4 + r];
        }
        __syncthreads();
    };
    // Q8: codes and scales into the packed slot; FP16: rows into dec (K first half, V second)
    auto stage = [&](bool key) {
        if constexpr (Q8) {
            const int8_t* codes = key ? kq : vq;
            const uint16_t* sc = key ? ksc : vsc;
#pragma unroll
            for (int i = t; i < N * 16; i += 512) {
                const int row = i / 16, c = i % 16;
                const long long r = s.rows[row];
                uint8_t* dst = s.c.codes + row * 256 + c * 16;
                if (r >= 0) cp16(dst, codes + (size_t) r * 256 + c * 16);
                else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
            if (t < N) {
                const long long r = s.rows[t];
                if (r >= 0) cp8(s.c.scales + t * 4, sc + (size_t) r * 4);
                else *reinterpret_cast<uint2*>(s.c.scales + t * 4) = make_uint2(0, 0);
            }
        } else {
            const uint16_t* pool = key ? kh : vh;
            uint16_t* base = s.c.dec + (key ? 0 : N * 256);
#pragma unroll
            for (int i = t; i < N * 32; i += 512) {
                const int row = i / 32, d = (i % 32) * 8;
                const long long r = s.rows[row];
                uint16_t* dst = base + row * 256 + swz(row, d);
                if (r >= 0) cp16(dst, pool + (size_t) r * 256 + d);
                else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
    };
    auto sanitize_scales = [&]() {
        if constexpr (Q8) {
            if (t < N) {
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint16_t bits = s.c.scales[t * 4 + g];
                    if ((bits & 0x7c00u) == 0x7c00u) s.c.scales[t * 4 + g] = 0;
                }
            }
        }
    };
    // Q8: packed codes times per-64 scale into FP16 dec (exact codes 1024 + (c + 128) - 1152); 512 threads = 4 ops/thr
    auto expand = [&]() {
        if constexpr (Q8) {
#pragma unroll
            for (int i = t; i < N * 32; i += 512) {
                const int row = i / 32, d = (i % 32) * 8;
                const uint2 packed = *reinterpret_cast<const uint2*>(s.c.codes + row * 256 + d);
                const __half sc = __ushort_as_half(s.c.scales[row * 4 + d / 64]);
                const __half2 sc2 = __halves2half2(sc, sc);
                const unsigned wx = packed.x ^ 0x80808080u;
                const unsigned wy = packed.y ^ 0x80808080u;
                unsigned out[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned word = j < 2 ? wx : wy;
                    const unsigned b = __byte_perm(word, 0x64646464u, (j & 1) ? 0x4342 : 0x4140);
                    const unsigned bias = 0x64806480u;
                    const __half2 codes = __hsub2(*reinterpret_cast<const __half2*>(&b),
                                                  *reinterpret_cast<const __half2*>(&bias));
                    const __half2 v = __hmul2(codes, sc2);
                    out[j] = *reinterpret_cast<const unsigned*>(&v);
                }
                *reinterpret_cast<uint4*>(s.c.dec + row * 256 + swz(row, d)) = make_uint4(out[0], out[1], out[2], out[3]);
            }
            __syncthreads();
        }
    };

    float acc[8][4];   // dims [half*128 .. half*128 + 127]
#pragma unroll
    for (int n = 0; n < 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    float mx[2] = {-INFINITY, -INFINITY}, smx[2] = {0.0f, 0.0f}, sum[2] = {0.0f, 0.0f};
    constexpr float scale = 1.4426950408889634f / 16.0f;   // log2(e) / sqrt(256)

    if (end > 0) {
        fetch_ahead(0);
        publish_ahead();
        stage(true);
        cp_commit();
        fetch_ahead(N);
    }
    for (int start = 0; start < end; start += N) {
        cp_wait0();
        sanitize_scales();
        __syncthreads();
        expand();       // K decoded (Q8)
        stage(false);   // V's codes/rows in flight while QK + softmax + rescale run
        cp_commit();
        // Both halves of query `qidx` see the exact same `mine` predicate.
        const bool mine = __any_sync(0xffffffffu, lane < N / 4 && (s.mask[lane] & (0x01010101u << qidx)));
        if (mine) {
            float score[NG_H][4];
#pragma unroll
            for (int nh = 0; nh < NG_H; ++nh) score[nh][0] = score[nh][1] = score[nh][2] = score[nh][3] = 0.0f;
            const int n_base = half * NG_H;
            // K-outer, N-inner: exact k=0..15 accumulation order per key block, preload NG_H tiles per k
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                const int d = k * 16 + (lane >> 4) * 8;
                unsigned kf[NG_H][4];
#pragma unroll
                for (int nh = 0; nh < NG_H; ++nh) {
                    const int r = (n_base + nh) * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                    ldsm_x4(kf[nh], saddr(s.c.dec + r * 256 + swz(r, d)));
                }
#pragma unroll
                for (int nh = 0; nh < NG_H; ++nh) mma(score[nh], kf[nh], qf[k][0], qf[k][1]);
            }
#pragma unroll
            for (int nh = 0; nh < NG_H; ++nh)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int r = (n_base + nh) * 16 + gid + (j / 2) * 8;
                    if (!(s.mask[r / 4] & (1u << (8 * (r % 4) + qidx)))) score[nh][j] = -INFINITY;
                }
            // Online softmax (log2 domain) across the pair of halves, overlapped with V's cp.async
            float m[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int nh = 0; nh < NG_H; ++nh)
#pragma unroll
                for (int j = 0; j < 4; ++j) m[j % 2] = fmaxf(m[j % 2], score[nh][j]);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int o = 4; o <= 16; o <<= 1) m[h] = fmaxf(m[h], __shfl_xor_sync(0xffffffffu, m[h], o));
            }
            if (gid == 0) {
                s.pair_m[qidx][half][lid * 2 + 0] = m[0];
                s.pair_m[qidx][half][lid * 2 + 1] = m[1];
            }
            pair_sync();
            float alpha[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                m[h] = fmaxf(m[h], s.pair_m[qidx][half ^ 1][lid * 2 + h]);
                const float prev = mx[h];
                mx[h] = fmaxf(mx[h], m[h]);
                smx[h] = mx[h] == -INFINITY ? 0.0f : mx[h] * scale;
                alpha[h] = ex2(__fmaf_rn(prev, scale, -smx[h]));
            }
            float pr[NG_H][4];
#pragma unroll
            for (int nh = 0; nh < NG_H; ++nh) {
#pragma unroll
                for (int j = 0; j < 4; ++j) pr[nh][j] = ex2(__fmaf_rn(score[nh][j], scale, -smx[j % 2]));
                const unsigned packed[2] = {pack_h2(pr[nh][0], pr[nh][1]), pack_h2(pr[nh][2], pr[nh][3])};
                const int src = lid * 8 + gid / 2;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const unsigned lo = __shfl_sync(0xffffffffu, packed[j], src);
                    const unsigned hi = __shfl_sync(0xffffffffu, packed[j], src + 4);
                    s.pf[qidx][n_base + nh][lane][j] = __byte_perm(lo, hi, (gid & 1) ? 0x7632 : 0x5410);
                }
            }
            if (half == 0) {
                float ts0[2] = {0.0f, 0.0f};
#pragma unroll
                for (int nh = 0; nh < NG_H; ++nh)
#pragma unroll
                    for (int j = 0; j < 4; ++j) ts0[j % 2] += pr[nh][j];
                s.pair_ts[qidx][lane][0] = ts0[0];
                s.pair_ts[qidx][lane][1] = ts0[1];
            }
            pair_sync();
            if (half == 1) {
                float ts[2] = {s.pair_ts[qidx][lane][0], s.pair_ts[qidx][lane][1]};
#pragma unroll
                for (int nh = 0; nh < NG_H; ++nh)
#pragma unroll
                    for (int j = 0; j < 4; ++j) ts[j % 2] += pr[nh][j];
                sum[0] = __fmaf_rn(sum[0], alpha[0], ts[0]);
                sum[1] = __fmaf_rn(sum[1], alpha[1], ts[1]);
            }
#pragma unroll
            for (int n = 0; n < 8; ++n)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[n][j] *= alpha[j % 2];
        }
        cp_wait0();
        sanitize_scales();
        __syncthreads();   // every warp's QK is done with K; V and s.pf have arrived
        expand();          // V decoded (Q8)
        const uint16_t* vs = s.c.dec + (Q8 ? 0 : N * 256);
        if (start + N < end) {
            publish_ahead();   // FP16: the K half is free, QK is done in every warp (the sync above)
            stage(true);
            cp_commit();
            fetch_ahead(start + 2 * N);
        }
        if (!mine) continue;
        // K-outer, N-inner over this half's 8 D-tiles (128 dims), double-buffered ldsm_x4_t
        const int d_base = half * 128;
#pragma unroll
        for (int k = 0; k < NG; ++k) {
            const uint2 pu = *reinterpret_cast<const uint2*>(s.pf[qidx][k][lane]);
            const unsigned p0 = pu.x, p1 = pu.y;
            const int r = k * 16 + (lane & 7) + (lane >> 4) * 8;
            unsigned vf[2][4];
            ldsm_x4_t(vf[0], saddr(vs + r * 256 + swz(r, d_base + ((lane >> 3) & 1) * 8)));
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                if (n + 1 < 8) {
                    const int d_next = d_base + (n + 1) * 16 + ((lane >> 3) & 1) * 8;
                    ldsm_x4_t(vf[(n + 1) & 1], saddr(vs + r * 256 + swz(r, d_next)));
                }
                mma(acc[n], vf[n & 1], p0, p1);
            }
        }
    }
    cp_wait0();
    float pmax = 0.0f;   // this lane's largest |stored value| (GATE: as FP16)
    if (live) {
        float inv[2];
        if (half == 1) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float l = sum[h];
#pragma unroll
                for (int o = 4; o <= 16; o <<= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
                inv[h] = l > 0.0f ? 1.0f / l : 0.0f;
            }
            if (gid == 0) {
                s.pair_m[qidx][0][lid * 2 + 0] = inv[0];
                s.pair_m[qidx][0][lid * 2 + 1] = inv[1];
            }
        }
        pair_sync();
        if (half == 0) {
            inv[0] = s.pair_m[qidx][0][lid * 2 + 0];
            inv[1] = s.pair_m[qidx][0][lid * 2 + 1];
        }
        // acc[n][j]: dim half*128 + 16 n + gid + 8 (j / 2), head 2 lid + j % 2; even gid writes (dim, dim + 1)
        const int d_base = half * 128;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float x = acc[n][j] * inv[j % 2];
                const float y = __shfl_xor_sync(0xffffffffu, x, 4);
                if (!(gid & 1)) {
                    const int h = head * UHEADS + lid * 2 + j % 2, d = d_base + n * 16 + gid + (j / 2) * 8;
                    const size_t at = ((size_t) qi * n_head + h) * 256 + d;
                    if constexpr (GATE) {
                        const size_t gat = ((size_t) qi * n_head + h) * 512 + 256 + d;
                        float2 g;
                        if constexpr (BF) {
                            const unsigned w =
                                *reinterpret_cast<const unsigned*>(static_cast<const uint16_t*>(qfull) + gat);
                            g = make_float2(bf_lo(w), bf_hi(w));
                        } else {
                            g = *reinterpret_cast<const float2*>(static_cast<const float*>(qfull) + gat);
                        }
                        const auto gate = [](float a, float b) {
                            return __float2half_rn(a * (1.0f / (1.0f + expf(-b))));
                        };
                        const __half gx = gate(x, g.x), gy = gate(y, g.y);
                        pmax = fmaxf(pmax, fmaxf(fabsf(__half2float(gx)), fabsf(__half2float(gy))));
                        *reinterpret_cast<ushort2*>(o16 + at) =
                            make_ushort2(__half_as_ushort(gx), __half_as_ushort(gy));
                    } else {
                        *reinterpret_cast<float2*>(attn + at) = make_float2(x, y);
                    }
                }
            }
        }
    }
    if constexpr (GATE) {
        if (rq.codes == nullptr) return;
        pmax = basalt::prefill::i8::warp_amax(pmax);
        if (lane == 0) s.pair_pmax[qidx][half] = pmax;
        pair_sync();
        if (half == 0 && lane == 0 && qi < n_q)
            rq.pamax[(size_t) qi * n_kv_heads + head] = fmaxf(s.pair_pmax[qidx][0], s.pair_pmax[qidx][1]);
        if (!rowq_last(rq, group * UQ, n_kv_heads)) return;
        if (qi < n_q) rowq_emit(rq, o16, qi, n_kv_heads, half * 32 + lane, 64);
    }
}

}  // namespace
}  // namespace basalt::kernels
