// src/models/qwen4exp/kernels/qsa_prompt_union_ada.cuh - union_attn_kernel (qsa_prompt_union_tile.cuh) over an int8
// pool below compute capability 9.0, where an FP32 accumulator halves the FP16 tensor cores' rate.  The same tiles,
// softmax and outputs; what differs:
//   - QK sums the pool's int8 codes as integers: a query row is rounded to 15-bit integers under one scale, split into
//     two int8 halves (128 hi + lo), and a key's four per-64 scales multiply the integer sums;
//   - PV sums a stage in FP16 and joins the FP32 state a stage at a time.  The probabilities go in over a power of two
//     set by the stage's largest V scale (prob_unit), so a sum stays inside FP16's range whatever the pool holds and a
//     small V does not fall under it.  From a V scale of 8 on the probabilities step more coarsely than FP16's 2^-24;
//   - K and V of a stage arrive together, a stage ahead, so a stage waits for memory once.
#pragma once

#include "qsa_prompt_union_common.cuh"

namespace basalt::kernels {
namespace {

struct UnionI8Smem {
    static constexpr int kKeys = 64;   // keys a stage
    struct Stage {
        alignas(16) uint8_t k[kKeys * 256];   // codes, chunk c of row r at swz_chunk(r, c)
        alignas(16) uint8_t v[kKeys * 256];
        alignas(16) uint16_t ks[kKeys * 4];   // the per-64 scales
        alignas(16) uint16_t vs[kKeys * 4];
    } st[2];
    union {
        alignas(16) uint16_t dec[kKeys * 256];           // V as FP16
        alignas(16) int8_t queries[2][UQ * UHEADS * 256];   // hi, lo
    };
    alignas(16) UnionBlock blocks[4][kKeys / 4];   // the union's entries, up to four stages ahead
    union {
        int rows[2][kKeys];         // their cells' pages, then pool rows (-1: a cell no query selected)
        float qmax[UQ * UHEADS];    // before the walk
        int last;                   // after it (rowq_last)
    };
};
static_assert(sizeof(UnionI8Smem) <= 101376, "all of a processor's shared memory");

__device__ __forceinline__ int swz_chunk(int row, int byte) { return row * 256 + (byte ^ ((row & 7) << 4)); }
__device__ __forceinline__ void mma_i8(int* c, const unsigned* a, const unsigned* b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void mma_half(unsigned* c, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// a group saved before the write clamp holds inf: its scale reads as 0
__device__ __forceinline__ __half finite_scale(uint16_t bits) {
    const __half h = __ushort_as_half(bits);
    return (__hisinf(h) || __hisnan(h)) ? __ushort_as_half(0) : h;
}

template <bool GATE, bool BF>
__global__ void __launch_bounds__(256, 1)
    union_attn_i8_kernel(const void* __restrict__ q, QsaAttnPools p, const UnionTile* __restrict__ tiles, int n_q,
                         int n_kv_heads, int page_size, float* __restrict__ attn, const void* __restrict__ qfull,
                         uint16_t* __restrict__ o16, RowQ rq) {
    using S = UnionI8Smem;
    constexpr int N = S::kKeys;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    S& s = *reinterpret_cast<S*>(smem_raw);
    const int group = (int) gridDim.x - 1 - (int) blockIdx.x, head = blockIdx.y;
    const UnionTile& tile = tiles[group];
    const int count = tile.count;
    if (count == UFALLBACK) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int qi = group * UQ + warp;
    const bool live = qi < n_q && ((tile.live >> warp) & 1u);
    const int n_head = n_kv_heads * UHEADS;
    const int end = count * 4;

    // queries: a warp's eight head rows as integers under one scale a row, then B fragments in registers
    float qs[2];
    unsigned qh[8][2], ql[8][2];
    {   // a thread: eight values of each row
        for (int h = 0; h < UHEADS; ++h) {
            float v[8] = {};
            if (qi < n_q) {
                const size_t at = ((size_t) qi * n_head + head * UHEADS + h) * 256 + lane * 8;
                if constexpr (BF) {
                    const uint4 r = __ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(q) + at));
                    v[0] = bf_lo(r.x); v[1] = bf_hi(r.x); v[2] = bf_lo(r.y); v[3] = bf_hi(r.y);
                    v[4] = bf_lo(r.z); v[5] = bf_hi(r.z); v[6] = bf_lo(r.w); v[7] = bf_hi(r.w);
                } else {
                    const float4* src = reinterpret_cast<const float4*>(static_cast<const float*>(q) + at);
                    const float4 a = __ldg(src), b = __ldg(src + 1);
                    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
                }
            }
            // the largest magnitude, compared as bits: a NaN is above every number there, so it reaches the row's scale and
            // the outputs, where fmaxf would drop it and the codes would read it as 0
            unsigned bits = 0u;
#pragma unroll
            for (int i = 0; i < 8; ++i) bits = max(bits, __float_as_uint(v[i]) & 0x7fffffffu);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) bits = max(bits, __shfl_xor_sync(0xffffffffu, bits, o));
            const float top = __uint_as_float(bits);
            constexpr float kTop = 16256.0f;   // 127 * 128
            const float inv = top > 1e-30f ? kTop / top : 0.0f;
            if (lane == 0) s.qmax[warp * UHEADS + h] = top * (1.0f / kTop);
            unsigned hi[2] = {0u, 0u}, lo[2] = {0u, 0u};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int n = __float2int_rn(v[i] * inv), nh = (n + 64) >> 7, nl = n - (nh << 7);
                hi[i >> 2] |= (unsigned) (nh & 0xff) << (8 * (i & 3));
                lo[i >> 2] |= (unsigned) (nl & 0xff) << (8 * (i & 3));
            }
            const int at = swz_chunk(warp * UHEADS + h, lane * 8);
            *reinterpret_cast<uint2*>(s.queries[0] + at) = make_uint2(hi[0], hi[1]);
            *reinterpret_cast<uint2*>(s.queries[1] + at) = make_uint2(lo[0], lo[1]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int at = swz_chunk(warp * 8 + (lane & 7), k * 32 + ((lane >> 3) & 1) * 16);
        ldsm_x2(qh[k][0], qh[k][1], saddr(s.queries[0] + at));
        ldsm_x2(ql[k][0], ql[k][1], saddr(s.queries[1] + at));
    }
    qs[0] = s.qmax[warp * UHEADS + 2 * lid];
    qs[1] = s.qmax[warp * UHEADS + 2 * lid + 1];
    __syncthreads();

    // What a stage's reads need comes in three dependent steps, each a stage's length before the next so that no thread
    // waits for memory alone: the union's entries (i + 4), their cells' pages (i + 3), the pool rows (i + 2).
    const int stages = (end + N - 1) / N;
    const bool pow2 = (page_size & (page_size - 1)) == 0;
    const int shift = 31 - __clz(page_size);
    auto fetch_blocks = [&](int i) {
        if (t >= N / 4) return;
        if (i * (N / 4) + t < count) cp8(&s.blocks[i & 3][t], &tile.blocks[i * (N / 4) + t]);
        else s.blocks[i & 3][t].membership = 0u;
    };
    auto cell_of = [&](int i) {   // thread t's cell of stage i, -1 where no query selected it
        if (t >= N) return -1;
        const UnionBlock b = s.blocks[i & 3][t / 4];
        return ((b.membership >> (8 * (t & 3))) & 0xffu) ? b.id * 4 + (t & 3) : -1;
    };
    auto fetch_pages = [&](int i) {
        const int cell = cell_of(i);
        if (cell >= 0) cp4(&s.rows[i & 1][t], p.page_table + (pow2 ? cell >> shift : cell / page_size));
    };
    auto find_rows = [&](int i) {
        if (t >= N) return;
        const int cell = cell_of(i);
        s.rows[i & 1][t] = cell < 0 ? -1 : (s.rows[i & 1][t] * n_kv_heads + head) * page_size +
                                                  (pow2 ? cell & (page_size - 1) : cell % page_size);
    };
    // a stage's K and V: codes and scales, and its membership
    auto load = [&](int i) {
        if (i >= stages) return;
        S::Stage& d = s.st[i & 1];
        const int* const rows = s.rows[i & 1];
        for (int c = t; c < N * 16; c += 256) {
            const int row = c / 16, at = (c % 16) * 16, to = swz_chunk(row, at);
            const long long r = rows[row];
            if (r >= 0) {
                cp16(d.k + to, p.k_q + (size_t) r * 256 + at);
                cp16(d.v + to, p.v_q + (size_t) r * 256 + at);
            } else {
                *reinterpret_cast<uint4*>(d.k + to) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(d.v + to) = make_uint4(0, 0, 0, 0);
            }
        }
        if (t < 2 * N) {
            const int row = t & (N - 1);
            const long long r = rows[row];
            uint16_t* to = (t < N ? d.ks : d.vs) + row * 4;
            if (r >= 0) cp8(to, (t < N ? p.k_scale : p.v_scale) + (size_t) r * 4);
            else *reinterpret_cast<uint2*>(to) = make_uint2(0, 0);
        }
    };
    // V's codes times their per-64 scale, as FP16, into dec (exact codes 1024 + (c + 128) - 1152)
    auto expand = [&](const S::Stage& d) {
        for (int i = t; i < N * 16; i += 256) {
            const int row = i / 16, c = (i % 16) * 16;
            const uint4 packed = *reinterpret_cast<const uint4*>(d.v + swz_chunk(row, c));
            const __half sc = finite_scale(d.vs[row * 4 + c / 64]);
            const __half2 sc2 = __halves2half2(sc, sc);
            const unsigned word[4] = {packed.x, packed.y, packed.z, packed.w};
            unsigned out[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned b = __byte_perm(word[j / 2] ^ 0x80808080u, 0x64646464u, (j & 1) ? 0x4342 : 0x4140);
                const unsigned bias = 0x64806480u;
                const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&b), *reinterpret_cast<const __half2*>(&bias)), sc2);
                out[j] = *reinterpret_cast<const unsigned*>(&v);
            }
            uint16_t* const to = s.dec + row * 256;
            *reinterpret_cast<uint4*>(to + swz(row, c)) = make_uint4(out[0], out[1], out[2], out[3]);
            *reinterpret_cast<uint4*>(to + swz(row, c + 8)) = make_uint4(out[4], out[5], out[6], out[7]);
        }
    };

    // The unit a stage's probabilities go in over.  A scale under 2^(e - 14), e its FP16 exponent field, times 127 codes,
    // 64 keys and probabilities of at most 2^(17 - e) sums to under 65,024.  Below e = 2 a probability would leave the range.
    auto prob_unit = [&](const S::Stage& d) {
        const uint4 w = *reinterpret_cast<const uint4*>(d.vs + lane * 8);
        const unsigned word[4] = {w.x, w.y, w.z, w.w};
        unsigned e = 2u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned x = (word[j / 2] >> (16 * (j & 1) + 10)) & 0x1fu;
            if (x < 0x1fu) e = max(e, x);   // inf and NaN read as 0 (finite_scale)
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) e = max(e, __shfl_xor_sync(0xffffffffu, e, o));
        return __uint_as_float((e + 110u) << 23);   // 2^(e - 17)
    };

    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    float mx[2] = {-INFINITY, -INFINITY}, top[2] = {0.0f, 0.0f}, sum[2] = {0.0f, 0.0f};
    constexpr float scale = 1.4426950408889634f / 16.0f;   // log2(e) / sqrt(256)

    if (stages > 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) fetch_blocks(i);
        cp_commit();
        cp_wait0();
        __syncthreads();
        fetch_pages(0);
        fetch_pages(1);
        cp_commit();
        cp_wait0();
        __syncthreads();
        find_rows(0);
        find_rows(1);
        __syncthreads();
        load(0);
        cp_commit();
        __syncthreads();
        fetch_pages(2);
        cp_commit();
    }
    for (int i = 0; i < stages; ++i) {
        cp_wait0();
        __syncthreads();
        const S::Stage& now = s.st[i & 1];
        load(i + 1);
        find_rows(i + 2);
        cp_commit();
        expand(now);
        // a stage none of this warp's query's cells reach leaves its state as it is (alpha 1, p 0): skip its MMAs
        const bool mine = __any_sync(0xffffffffu, lane < N / 4 && (s.blocks[i & 3][lane].membership & (0x01010101u << warp)));
        float score[N / 16][4];
        if (mine) {
#pragma unroll
            for (int n = 0; n < N / 16; ++n) {
                score[n][0] = score[n][1] = score[n][2] = score[n][3] = 0.0f;
                const int row = n * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, r0 = n * 16 + gid;
                float ks[2][4];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint2 w = *reinterpret_cast<const uint2*>(now.ks + (r0 + 8 * h) * 4);
                    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&w.x)), b = __half22float2(*reinterpret_cast<const __half2*>(&w.y));
                    ks[h][0] = a.x; ks[h][1] = a.y; ks[h][2] = b.x; ks[h][3] = b.y;
#pragma unroll
                    for (int g = 0; g < 4; ++g) ks[h][g] = ks[h][g] <= 65504.0f ? ks[h][g] : 0.0f;   // as finite_scale
                }
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    int h[4] = {0, 0, 0, 0}, l[4] = {0, 0, 0, 0};
#pragma unroll
                    for (int k = 2 * g; k < 2 * g + 2; ++k) {
                        unsigned kf[4];
                        ldsm_x4(kf, saddr(now.k + swz_chunk(row, k * 32 + (lane >> 4) * 16)));
                        mma_i8(h, kf, qh[k]);
                        mma_i8(l, kf, ql[k]);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        score[n][j] = __fmaf_rn((float) (h[j] * 128 + l[j]), ks[j / 2][g], score[n][j]);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int r = r0 + (j / 2) * 8;
                    // rounded before the maximum is taken, so no score lies above it
                    const float v = __fmul_rn(score[n][j], qs[j % 2]);
                    score[n][j] = s.blocks[i & 3][r / 4].membership & (1u << (8 * (r % 4) + warp)) ? v : -INFINITY;
                }
            }
        }
        __syncthreads();   // V decoded; this stage's entries and the next one's rows are read
        fetch_pages(i + 3);
        fetch_blocks(i + 4);
        cp_commit();
        if (!mine) continue;
        // online softmax (log2 domain) over the stage; the columns are heads 2 lid, 2 lid + 1
        float m[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int n = 0; n < N / 16; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j) m[j % 2] = fmaxf(m[j % 2], score[n][j]);
        float alpha[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) m[h] = fmaxf(m[h], __shfl_xor_sync(0xffffffffu, m[h], o));
            const float prev = mx[h];
            mx[h] = fmaxf(mx[h], m[h]);
            top[h] = mx[h] == -INFINITY ? 0.0f : mx[h];
            alpha[h] = ex2((prev - top[h]) * scale);   // scaled after the difference, so no probability rounds past 1
        }
        const float unit = prob_unit(now), per_unit = __uint_as_float(0x7f000000u - __float_as_uint(unit));   // 1 / unit
        unsigned pf[N / 16][2];
        float ts[2] = {0.0f, 0.0f};
#pragma unroll
        for (int n = 0; n < N / 16; ++n) {
            float pr[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                pr[j] = ex2((score[n][j] - top[j % 2]) * scale);
                ts[j % 2] += pr[j];
            }
            const unsigned packed[2] = {pack_h2(pr[0] * per_unit, pr[1] * per_unit), pack_h2(pr[2] * per_unit, pr[3] * per_unit)};
            const int src = lid * 8 + gid / 2;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const unsigned lo = __shfl_sync(0xffffffffu, packed[j], src);
                const unsigned hi = __shfl_sync(0xffffffffu, packed[j], src + 4);
                pf[n][j] = __byte_perm(lo, hi, (gid & 1) ? 0x7632 : 0x5410);
            }
        }
        sum[0] = __fmaf_rn(sum[0], alpha[0], ts[0]);
        sum[1] = __fmaf_rn(sum[1], alpha[1], ts[1]);
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            unsigned part[2] = {0u, 0u};
#pragma unroll
            for (int k = 0; k < N / 16; ++k) {
                unsigned vf[4];
                const int r = k * 16 + (lane & 7) + (lane >> 4) * 8, d = n * 16 + ((lane >> 3) & 1) * 8;
                ldsm_x4_t(vf, saddr(s.dec + r * 256 + swz(r, d)));
                mma_half(part, vf, pf[k][0], pf[k][1]);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&part[h]));
                acc[n][2 * h] = __fmaf_rn(acc[n][2 * h], alpha[0], v.x * unit);
                acc[n][2 * h + 1] = __fmaf_rn(acc[n][2 * h + 1], alpha[1], v.y * unit);
            }
        }
    }
    cp_wait0();
    float pmax = 0.0f;   // this lane's largest |stored value| (GATE: as FP16)
    if (live) {
        float inv[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float l = sum[h];
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
            inv[h] = l > 0.0f ? 1.0f / l : 0.0f;
        }
        // acc[n][j]: dim 16 n + gid + 8 (j / 2), head 2 lid + j % 2; lanes of even gid write the pair (dim, dim + 1)
#pragma unroll
        for (int n = 0; n < 16; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float x = acc[n][j] * inv[j % 2];
                const float y = __shfl_xor_sync(0xffffffffu, x, 4);
                if (!(gid & 1)) {
                    const int h = head * UHEADS + lid * 2 + j % 2, d = n * 16 + gid + (j / 2) * 8;
                    const size_t at = ((size_t) qi * n_head + h) * 256 + d;
                    if constexpr (GATE) {
                        const size_t gat = ((size_t) qi * n_head + h) * 512 + 256 + d;
                        float2 g;
                        if constexpr (BF) {
                            const unsigned w = *reinterpret_cast<const unsigned*>(static_cast<const uint16_t*>(qfull) + gat);
                            g = make_float2(bf_lo(w), bf_hi(w));
                        } else {
                            g = *reinterpret_cast<const float2*>(static_cast<const float*>(qfull) + gat);
                        }
                        const auto gate = [](float a, float b) {
                            return __float2half_rn(a * (1.0f / (1.0f + expf(-b))));
                        };
                        const __half gx = gate(x, g.x), gy = gate(y, g.y);
                        pmax = fmaxf(pmax, fmaxf(fabsf(__half2float(gx)), fabsf(__half2float(gy))));
                        *reinterpret_cast<ushort2*>(o16 + at) = make_ushort2(__half_as_ushort(gx), __half_as_ushort(gy));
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
        if (lane == 0 && qi < n_q) rq.pamax[(size_t) qi * n_kv_heads + head] = pmax;
        // rowq_last over this kernel's shared memory
        __threadfence();
        __syncthreads();
        if (t == 0) s.last = atomicAdd(rq.count + group * UQ, 1) == n_kv_heads - 1;
        __syncthreads();
        if (!s.last) return;
        __threadfence();
        if (qi < n_q) rowq_emit(rq, o16, qi, n_kv_heads, lane, 32);
    }
}

}  // namespace
}  // namespace basalt::kernels
