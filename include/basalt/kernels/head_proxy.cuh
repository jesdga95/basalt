// include/basalt/kernels/head_proxy.cuh - the 2-bit copy of a draft head's rows (n_in values each, a multiple of 256) that
// screens its argmax: the copy's layout, the fit and packing of one 32-weight group, the approximate scoring of a tile of
// rows (a block's stage), and the pick among the rows the head's own arithmetic rescored exactly.  Device code only: each
// head's .cu wraps the stages in its kernels.  MAPPED: `map` names the token of each copy row (a subset head); else row r
// is token r.  PROB: the pick's probability is made too.
#pragma once

#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>

namespace basalt::kernels::px {
namespace {

constexpr int kPer = 4;           // candidates kept per tile of 32 rows
constexpr int kMaxCand = 64;      // rows rescored exactly
constexpr float kDelta = 5.0f;    // a row is rescored when its approximate score is within this of the best

__host__ __device__ inline int64_t tiles(int64_t n_cap) { return (n_cap + 31) / 32; }
__host__ __device__ constexpr int nw4(int n_in) { return n_in / 64; }   // uint4 of weight words per row

inline size_t bytes(int64_t n_cap, int n_in) { return (size_t) tiles(n_cap) * nw4(n_in) * 32 * (16 + 4); }
inline size_t scratch_bytes(int64_t n_cap) { return (size_t) tiles(n_cap) * (kPer + 1) * sizeof(float2); }
inline uint16_t* scales(void* proxy, int64_t n_cap, int n_in) {
    return (uint16_t*) ((char*) proxy + (size_t) tiles(n_cap) * nw4(n_in) * 32 * 16);
}

struct X81 {
    half2 ds;
    int8_t qs[32];
};

// The level (0..3) of weight w at quantization step sh.
__device__ __forceinline__ int level(float w, float sh) { return min(3, max(0, (int) floorf(w / sh + 2.0f))); }

// One 32-weight group's scale: four levels with the scale (of a few candidates) that leaves the least squared error.
// `sh` gets the step the levels are taken at; the result is the stored scale.  UNSHRINK: the stored scale is then
// multiplied by sqrt(|w|^2 / <w, w_hat>); the least-squares copy scores the rows near the best low, which inflates
// the draft probability, and half the full correction leaves it close to the exact one.
template <bool UNSHRINK = false>
__device__ __forceinline__ __half fit_group(const float* w, float& sh_out) {
    float amax = 1e-9f;
    for (int l = 0; l < 32; ++l) amax = fmaxf(amax, fabsf(w[l]));
    float best_s = amax / 1.5f, best_e = INFINITY;
    for (int t = 0; t < 6; ++t) {
        const float s = amax / 1.5f * (1.0f - 0.1f * (float) t);
        const float sh = __half2float(__float2half(s));
        float e = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const float r = ((float) level(w[l], sh) - 1.5f) * sh - w[l];
            e += r * r;
        }
        if (e < best_e) { best_e = e; best_s = s; }
    }
    __half hs = __float2half(best_s);
    const float sh = __half2float(hs);
    sh_out = sh;
    if constexpr (UNSHRINK) {
        float ww = 0.0f, wr = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const float r = ((float) level(w[l], sh) - 1.5f) * sh;
            ww += w[l] * w[l];
            wr += w[l] * r;
        }
        if (wr > 0.0f) hs = __float2half(sh * sqrtf(ww / wr));
    }
    return hs;
}

// Group g (32 weights, dequantized) of row `row` into a copy of rows of N_IN values.
template <int N_IN, bool UNSHRINK = false>
__device__ __forceinline__ void pack_group(const float* w, int64_t row, int g, uint4* __restrict__ wq,
                                           uint16_t* __restrict__ sc) {
    constexpr int kNw4 = nw4(N_IN);
    float sh;
    const __half hs = fit_group<UNSHRINK>(w, sh);
    const int tile = (int) (row >> 5), lane = (int) (row & 31), w4 = g / 2, h = g & 1;
    uint32_t words[2] = {0u, 0u};
    for (int c = 0; c < 2; ++c)
        for (int ii = 0; ii < 4; ++ii)
            for (int bb = 0; bb < 4; ++bb) words[c] |= (uint32_t) level(w[c * 16 + 4 * ii + bb], sh) << (8 * bb + 2 * ii);
    uint32_t* wd = reinterpret_cast<uint32_t*>(wq) + (((size_t) tile * kNw4 + w4) * 32 + lane) * 4 + 2 * h;
    wd[0] = words[0];
    wd[1] = words[1];
    sc[(((size_t) tile * kNw4 + w4) * 32 + lane) * 2 + h] = __half_as_ushort(hs);
}

// The scoring stage's shared state (a kernel declares it __shared__): the activation's codes, its blocks' scales and
// scaled sums, the warps' partial scores.
template <int N_IN>
struct alignas(16) ScoreShared {
    int xi[N_IN / 4];
    float xs[N_IN / 32], xdd[N_IN / 32];
    float red[4][32];
};

// Tile `tile` (32 rows) by a block of 128 threads: four warps split the row length.  Warp 0's lane l gets row
// tile * 32 + l's approximate score (-inf for a row past n_rows or one the map leaves out); the other warps get 0.
// MAP_EARLY: the map is read before the grid dependency wait (a map no kernel in flight writes); else after it.
template <int N_IN, bool MAPPED, bool MAP_EARLY>
__device__ __forceinline__ float tile_scores(ScoreShared<N_IN>& sh, int tile, const uint4* __restrict__ wq,
                                             const uint32_t* __restrict__ sc, const X81* __restrict__ x, int n_rows,
                                             const int32_t* __restrict__ map) {
    constexpr int kNw4 = nw4(N_IN), NW = kNw4 / 4, NB = N_IN / 32;
    static_assert(N_IN % 256 == 0 && NB <= 128, "rows of whole uint4 quarters, one q8_1 block a thread");
    int* xi = sh.xi;
    float *xs = sh.xs, *xdd = sh.xdd;
    float (*red)[32] = sh.red;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const size_t base = ((size_t) tile * kNw4 + warp * NW) * 32 + lane;
    uint4 w[NW];
    uint32_t s[NW];
#pragma unroll
    for (int j = 0; j < NW; ++j) {   // constant data: read before the wait
        w[j] = __ldcs(wq + base + (size_t) j * 32);
        s[j] = __ldcs(sc + base + (size_t) j * 32);
    }
    const int row = tile * 32 + lane;
    int32_t id = (MAPPED && MAP_EARLY && warp == 0 && row < n_rows) ? __ldg(map + row) : 0;
    pdl_wait();
    if (MAPPED && !MAP_EARLY && warp == 0 && row < n_rows) id = __ldcg(map + row);
    for (int i = tid; i < N_IN / 4; i += 128) xi[i] = reinterpret_cast<const int*>(x[i / 8].qs)[i % 8];
    if (tid < NB) {
        const int* q = reinterpret_cast<const int*>(x[tid].qs);
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) sum = DP4A(0x01010101, q[i], sum);
        const float d8 = __low2float(x[tid].ds);
        xdd[tid] = d8;
        xs[tid] = d8 * (float) sum;
    }
    __syncthreads();
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < NW; ++j) {
        const int w4 = warp * NW + j;
        const uint32_t ww[4] = {w[j].x, w[j].y, w[j].z, w[j].w};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int g = 2 * w4 + h;
            int P = 0;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const uint32_t v = ww[2 * h + c];
                const int4 x0 = *reinterpret_cast<const int4*>(&xi[g * 8 + c * 4]);
                P = DP4A((int) (v & 0x03030303u), x0.x, P);
                P = DP4A((int) ((v >> 2) & 0x03030303u), x0.y, P);
                P = DP4A((int) ((v >> 4) & 0x03030303u), x0.z, P);
                P = DP4A((int) ((v >> 6) & 0x03030303u), x0.w, P);
            }
            const float sg = __half2float(__ushort_as_half((unsigned short) (h ? (s[j] >> 16) : (s[j] & 0xffff))));
            acc += sg * (xdd[g] * (float) P - 1.5f * xs[g]);
        }
    }
    red[warp][lane] = acc;
    __syncthreads();
    if (warp != 0) return 0.0f;
    float v = red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane];
    if (row >= n_rows || id < 0) v = __int_as_float(0xff800000);
    return v;
}

// Tile `tile` (32 rows) by a block of 128 threads (tile_scores): writes the tile's best kPer approximate scores and the
// tile's softmax partial (max, sum of exp(score - max)).
template <int N_IN, bool MAPPED, bool MAP_EARLY = true>
__device__ __forceinline__ void score_tile(ScoreShared<N_IN>& sh, int tile, const uint4* __restrict__ wq,
                                           const uint32_t* __restrict__ sc, const X81* __restrict__ x, int n_rows,
                                           const int32_t* __restrict__ map, float2* __restrict__ cand,
                                           float2* __restrict__ part) {
    float v = tile_scores<N_IN, MAPPED, MAP_EARLY>(sh, tile, wq, sc, x, n_rows, map);
    if ((threadIdx.x >> 5) != 0) return;
    const int lane = threadIdx.x & 31;
    float m = v;
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float e = v > __int_as_float(0xff800000) ? __expf(v - m) : 0.0f;
#pragma unroll
    for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    if (lane == 0) part[tile] = make_float2(m, e);
    for (int k = 0; k < kPer; ++k) {
        float bv = v;
        int bi = lane;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) cand[tile * kPer + k] = make_float2(bv, __int_as_float(tile * 32 + bi));
        if (lane == bi) v = __int_as_float(0xff800000);
    }
}

// Warp 0 after tile_scores, the per-row form of score_tile: every row's score into scores[tile * 32 + lane] (a NaN
// becomes -inf, a row left out; +inf the largest float) and the tile's softmax partial over those values.
__device__ __forceinline__ void emit_rows(int tile, float v, float* __restrict__ scores, float2* __restrict__ part) {
    const int lane = threadIdx.x & 31;
    const float ninf = __int_as_float(0xff800000);
    v = v != v ? ninf : fminf(v, FLT_MAX);
    float m = v;
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float e = v > ninf ? __expf(v - m) : 0.0f;
#pragma unroll
    for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    scores[(size_t) tile * 32 + lane] = v;
    if (lane == 0) part[tile] = make_float2(m, e);
}

// The final kernel's shared state (one block of 512 threads).
struct Final {
    float wmax[16];
    int list[kMaxCand];
    float lp[kMaxCand], ex[kMaxCand];
    int cnt;
    int hist[256];
    unsigned long long want;
    int need;
};

// A candidate's selection key: its approximate score, then the lower row on a tie.  Keys of distinct rows differ.
__device__ __forceinline__ unsigned long long cand_key(float2 c) {
    const unsigned u = __float_as_uint(c.x);
    const unsigned o = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long) o << 32) | (unsigned) (0xffffffffu - (unsigned) __float_as_int(c.y));
}

// Warp 0, after f.hist holds the byte at `shift` of the keys that match `want` so far: that byte of the f.need-th
// largest key goes into f.want, and f.need drops by the count of keys above it.
__device__ __forceinline__ void radix_digit(Final& f, int shift, unsigned long long want) {
    if ((threadIdx.x >> 5) != 0) return;
    const int lane = threadIdx.x & 31;
    int b[8], s = 0;   // lane l holds bins 255 - 8l .. 248 - 8l; the digit is the bin where the count from the top reaches need
#pragma unroll
    for (int j = 0; j < 8; ++j) { b[j] = f.hist[255 - 8 * lane - j]; s += b[j]; }
    int incl = s;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += v;
    }
    const int need = f.need, excl = incl - s;
    if (excl < need && incl >= need) {
        int acc = excl, j = 0;
        while (acc + b[j] < need) acc += b[j++];
        f.want = want | ((unsigned long long) (255 - 8 * lane - j) << shift);
        f.need = need - acc;
    }
}

// The kMaxCand-th largest key among the nc candidates within delta of m (more than kMaxCand of them): a radix
// select over the key's bytes, most significant first.
__device__ __forceinline__ unsigned long long kth_key(Final& f, int nc, const float2* __restrict__ cand, float m,
                                                      float delta = kDelta) {
    const int tid = threadIdx.x;
    const float ninf = __int_as_float(0xff800000);
    if (tid == 0) { f.want = 0ull; f.need = kMaxCand; }
    unsigned long long mask = 0ull;
    for (int shift = 56; shift >= 0; shift -= 8) {
        if (tid < 256) f.hist[tid] = 0;
        __syncthreads();
        const unsigned long long want = f.want;
        for (int i = tid; i < nc; i += 512) {
            const float2 c = __ldcg(&cand[i]);
            if (!(c.x > ninf && c.x >= m - delta)) continue;
            const unsigned long long k = cand_key(c);
            if ((k & mask) == want) atomicAdd(&f.hist[(int) ((k >> shift) & 255u)], 1);
        }
        __syncthreads();
        radix_digit(f, shift, want);
        mask |= 255ull << shift;
        __syncthreads();
    }
    return f.want;
}

// After pdl_wait, with f.cnt zeroed by thread 0: the best approximate score, then the rows within delta of it into
// f.list in ascending row order; when more than kMaxCand qualify, the kMaxCand best by approximate score (the lower row
// on a tie).  The list depends on the scores alone, never on the order threads arrive in.  Returns the number listed;
// 0 when every row is masked (the pick, and with PROB its probability, are then written here).
template <bool MAPPED, bool PROB>
__device__ __forceinline__ int collect(Final& f, int n_tiles, const int32_t* __restrict__ map,
                                       const float2* __restrict__ cand, int* __restrict__ out_id,
                                       float* __restrict__ out_prob, float delta = kDelta) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nc = n_tiles * kPer;
    float m = __int_as_float(0xff800000);
    for (int i = tid; i < nc; i += 512) m = fmaxf(m, __ldcg(&cand[i].x));
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) f.wmax[warp] = m;
    __syncthreads();
    m = f.wmax[0];
    for (int i = 1; i < 16; ++i) m = fmaxf(m, f.wmax[i]);
    const float ninf = __int_as_float(0xff800000);
    if (m == ninf) {   // every row is masked
        if (tid == 0) {
            if constexpr (MAPPED) *out_id = map[0] < 0 ? 0 : map[0];
            else *out_id = 0;
            if constexpr (PROB) *out_prob = 1.0f;
        }
        return 0;
    }
    for (int i = tid; i < nc; i += 512) {
        const float2 c = __ldcg(&cand[i]);
        if (c.x > ninf && c.x >= m - delta) {
            const int p = atomicAdd(&f.cnt, 1);
            if (p < kMaxCand) { f.list[p] = __float_as_int(c.y); f.lp[p] = c.x; }
        }
    }
    __syncthreads();
    const int total = f.cnt;
    if (total > kMaxCand) {
        const unsigned long long kth = kth_key(f, nc, cand, m, delta);
        if (tid == 0) f.cnt = 0;
        __syncthreads();
        for (int i = tid; i < nc; i += 512) {
            const float2 c = __ldcg(&cand[i]);
            if (c.x > ninf && c.x >= m - delta && cand_key(c) >= kth) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < kMaxCand) { f.list[p] = __float_as_int(c.y); f.lp[p] = c.x; }
            }
        }
        __syncthreads();
    }
    const int n = total < kMaxCand ? total : kMaxCand;
    int row = 0, rank = 0;
    float lp = 0.0f;
    if (tid < n) {
        row = f.list[tid];
        lp = f.lp[tid];
        for (int j = 0; j < n; ++j) rank += f.list[j] < row;
    }
    __syncthreads();
    if (tid < n) { f.list[rank] = row; f.lp[rank] = lp; }
    __syncthreads();
    return n;
}

// Warp 0, after f.ex holds the n listed rows' exact scores: the largest exact score (the lowest row on a tie) is the
// pick; with PROB its probability is the tiles' softmax sums with the rescored rows' approximate terms swapped for exact
// ones.
template <bool MAPPED, bool PROB>
__device__ __forceinline__ void pick(const Final& f, int n, int n_tiles, const int32_t* __restrict__ map,
                                     const float2* __restrict__ part, int* __restrict__ out_id,
                                     float* __restrict__ out_prob) {
    const int lane = threadIdx.x & 31;
    const float ninf = __int_as_float(0xff800000);
    float bv = ninf;
    int bi = 0x7fffffff;
    for (int c = lane; c < n; c += 32)
        if (f.ex[c] > bv || (f.ex[c] == bv && f.list[c] < bi)) { bv = f.ex[c]; bi = f.list[c]; }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if constexpr (!PROB) {
        if (lane == 0) {
            if constexpr (MAPPED) {
                const int32_t id = map[bi < 0x7fffffff ? bi : 0];
                *out_id = id < 0 ? 0 : id;
            } else {
                *out_id = bi < 0x7fffffff ? bi : 0;
            }
        }
        return;
    }
    float sum = 0.0f;
    for (int t = lane; t < n_tiles; t += 32) {
        const float2 p = __ldcg(&part[t]);
        if (p.y > 0.0f) sum += p.y * __expf(p.x - bv);
    }
    for (int c = lane; c < n; c += 32) sum += __expf(f.ex[c] - bv) - __expf(f.lp[c] - bv);
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) {
        float one = 0.0f;   // the pick's own term is exactly 1
        for (int c = 0; c < n; ++c) if (f.list[c] == bi) one = 1.0f;
        sum = fmaxf(sum, one);
        if constexpr (MAPPED) {
            const int32_t id = map[bi < 0x7fffffff ? bi : 0];
            *out_id = id < 0 ? 0 : id;
        } else {
            *out_id = bi < 0x7fffffff ? bi : 0;
        }
        *out_prob = bi < 0x7fffffff && sum > 0.0f ? 1.0f / sum : 1.0f;
    }
}

// pick<MAPPED, true> on the whole block (every thread calls it, after f.ex holds the n listed rows' exact scores): the same
// pick, its probability's sum over the tiles spread over the block's 512 threads (a different order of addition).
template <bool MAPPED>
__device__ __forceinline__ void pick_block(Final& f, int n, int n_tiles, const int32_t* __restrict__ map,
                                           const float2* __restrict__ part, int* __restrict__ out_id, float* __restrict__ out_prob) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float ninf = __int_as_float(0xff800000);
    if (warp == 0) {
        float bv = ninf;
        int bi = 0x7fffffff;
        for (int c = lane; c < n; c += 32)
            if (f.ex[c] > bv || (f.ex[c] == bv && f.list[c] < bi)) { bv = f.ex[c]; bi = f.list[c]; }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { f.wmax[0] = bv; f.cnt = bi; }
    }
    __syncthreads();
    const float bv = f.wmax[0];
    const int bi = f.cnt;
    float sum = 0.0f;
    for (int t = tid; t < n_tiles; t += 512) {
        const float2 p = __ldcg(&part[t]);
        if (p.y > 0.0f) sum += p.y * __expf(p.x - bv);
    }
    for (int c = tid; c < n; c += 512) sum += __expf(f.ex[c] - bv) - __expf(f.lp[c] - bv);
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    __syncthreads();   // f.wmax is free again
    if (lane == 0) f.wmax[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        sum = 0.0f;
        for (int w = 0; w < 16; ++w) sum += f.wmax[w];
        float one = 0.0f;   // the pick's own term is exactly 1
        for (int c = 0; c < n; ++c) if (f.list[c] == bi) one = 1.0f;
        sum = fmaxf(sum, one);
        if constexpr (MAPPED) {
            const int32_t id = map[bi < 0x7fffffff ? bi : 0];
            *out_id = id < 0 ? 0 : id;
        } else {
            *out_id = bi < 0x7fffffff ? bi : 0;
        }
        *out_prob = bi < 0x7fffffff && sum > 0.0f ? 1.0f / sum : 1.0f;
    }
}

// The per-row form (emit_rows: `scores` holds every row's approximate score, `part` the tiles' partials): the window
// is taken over all rows, not over a tile's best kPer.  FinalRows is the final kernel's shared state for it.
struct FinalRows : Final {
    float wsum[16];
    float thr;   // the window's lower edge: the best approximate score minus delta
    int pick;
};

// The whole block: fn(row, score, in) for every row of each tile whose partial maximum is at least thr, a warp per tile,
// all 32 lanes together; `in`: the row's score is finite-or-largest and at least thr.
template <class Fn>
__device__ __forceinline__ void for_rows(int n_tiles, const float* __restrict__ scores, const float2* __restrict__ part,
                                         float thr, Fn fn) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float ninf = __int_as_float(0xff800000);
    for (int base = warp * 32; base < n_tiles; base += 512) {
        const int t = base + lane;
        unsigned bits = __ballot_sync(0xffffffffu, t < n_tiles && __ldcg(&part[t].x) >= thr);
        while (bits) {
            const int row = (base + __ffs(bits) - 1) * 32 + lane;
            bits &= bits - 1;
            const float v = __ldcg(&scores[row]);
            fn(row, v, v > ninf && v >= thr);
        }
    }
}

// The kMaxCand-th largest key (cand_key) among the rows at or above f.thr (more than kMaxCand of them): a radix select
// over the key's bytes, most significant first; a warp adds its equal bins in one atomic.
__device__ __forceinline__ unsigned long long kth_rows(FinalRows& f, int n_tiles, const float* __restrict__ scores,
                                                       const float2* __restrict__ part) {
    const int tid = threadIdx.x, lane = tid & 31;
    const float thr = f.thr;
    if (tid == 0) { f.want = 0ull; f.need = kMaxCand; }
    unsigned long long mask = 0ull;
    for (int shift = 56; shift >= 0; shift -= 8) {
        if (tid < 256) f.hist[tid] = 0;
        __syncthreads();
        const unsigned long long want = f.want;
        for_rows(n_tiles, scores, part, thr, [&](int row, float v, bool in) {
            const unsigned long long k = cand_key(make_float2(v, __int_as_float(row)));
            const int bin = in && (k & mask) == want ? (int) ((k >> shift) & 255u) : -1;
            const unsigned peers = __match_any_sync(0xffffffffu, bin);
            if (bin >= 0 && lane == __ffs(peers) - 1) atomicAdd(&f.hist[bin], __popc(peers));
        });
        __syncthreads();
        radix_digit(f, shift, want);
        mask |= 255ull << shift;
        __syncthreads();
    }
    return f.want;
}

// After pdl_wait, with f.cnt zeroed by thread 0: the best approximate score m, then every row within delta of it (f.thr
// = m - delta) into f.list in ascending row order; when more than kMaxCand qualify, the kMaxCand best by approximate
// score (the lower row on a tie).  The list depends on the scores alone.  Returns the number listed; 0 when every row
// is left out.
__device__ __forceinline__ int collect_rows(FinalRows& f, int n_tiles, const float* __restrict__ scores,
                                            const float2* __restrict__ part, float delta) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float ninf = __int_as_float(0xff800000);
    float m = ninf;
    for (int t = tid; t < n_tiles; t += 512) m = fmaxf(m, __ldcg(&part[t].x));
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) f.wmax[warp] = m;
    __syncthreads();
    m = f.wmax[0];
    for (int i = 1; i < 16; ++i) m = fmaxf(m, f.wmax[i]);
    if (m == ninf) return 0;
    const float thr = m - delta;
    if (tid == 0) f.thr = thr;
    auto add = [&](bool take, int row) {   // a warp's taken rows, in lane order after one atomic
        const unsigned b = __ballot_sync(0xffffffffu, take);
        int p = 0;
        if (lane == 0 && b) p = atomicAdd(&f.cnt, __popc(b));
        p = __shfl_sync(0xffffffffu, p, 0) + __popc(b & ((1u << lane) - 1u));
        if (take && p < kMaxCand) f.list[p] = row;
    };
    for_rows(n_tiles, scores, part, thr, [&](int row, float, bool in) { add(in, row); });
    __syncthreads();
    const int total = f.cnt;
    if (total > kMaxCand) {
        const unsigned long long kth = kth_rows(f, n_tiles, scores, part);
        if (tid == 0) f.cnt = 0;
        __syncthreads();
        for_rows(n_tiles, scores, part, thr, [&](int row, float v, bool in) {
            add(in && cand_key(make_float2(v, __int_as_float(row))) >= kth, row);
        });
        __syncthreads();
    }
    const int n = total < kMaxCand ? total : kMaxCand;
    int row = 0, rank = 0;
    if (tid < n) {
        row = f.list[tid];
        for (int j = 0; j < n; ++j) rank += f.list[j] < row;
    }
    __syncthreads();
    if (tid < n) f.list[rank] = row;
    __syncthreads();
    return n;
}

// Whether `row` is among the n listed rows (f.list ascending).
__device__ __forceinline__ bool listed(const FinalRows& f, int n, int row) {
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (f.list[mid] < row) lo = mid + 1;
        else hi = mid;
    }
    return lo < n && f.list[lo] == row;
}

// (max, sum of exp(score - max)) pairs merged without overflow; a pair with max -inf adds nothing.
__device__ __forceinline__ void lse_add(float& m, float& s, float om, float os) {
    if (om == __int_as_float(0xff800000)) return;
    if (om > m) {
        s = s * __expf(m - om) + os;
        m = om;
    } else {
        s += os * __expf(om - m);
    }
}

// The whole block, after collect_rows listed n > 0 rows and f.ex holds their exact scores: an exact score that is NaN
// leaves its row out, +inf counts as the largest float.  The pick is the largest exact score (the lower row on a tie);
// its probability is the softmax over every row not left out, the listed rows at their exact scores and the others at
// their approximate ones, each term taken against one shared maximum.  When no listed row has a usable exact score the
// pick is the lowest listed row and its probability 0.  Writes out_id = map[pick] and out_prob; returns the pick's exact
// score (-inf for none).
__device__ __forceinline__ float pick_rows(FinalRows& f, int n, int n_tiles, const float* __restrict__ scores,
                                           const float2* __restrict__ part, const int32_t* __restrict__ map,
                                           int* __restrict__ out_id, float* __restrict__ out_prob) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float ninf = __int_as_float(0xff800000);
    if (tid < n) {
        const float e = f.ex[tid];
        f.ex[tid] = e != e ? ninf : fminf(e, FLT_MAX);
    }
    __syncthreads();
    if (warp == 0) {
        float bv = ninf;
        int bi = 0x7fffffff;
        for (int c = lane; c < n; c += 32)
            if (f.ex[c] > bv || (f.ex[c] == bv && f.list[c] < bi)) { bv = f.ex[c]; bi = f.list[c]; }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { f.wsum[0] = bv; f.pick = bv > ninf ? bi : f.list[0]; }
    }
    __syncthreads();
    const float bv = f.wsum[0], thr = f.thr;
    const int bi = f.pick;
    float m = ninf, s = 0.0f;
    if (tid < n) lse_add(m, s, f.ex[tid], 1.0f);
    for (int base = warp * 32; base < n_tiles; base += 512) {   // tiles below thr hold no listed row: their partials
        const int t = base + lane;
        if (t < n_tiles) {
            const float2 p = __ldcg(&part[t]);
            if (!(p.x >= thr)) lse_add(m, s, p.x, p.y);
        }
    }
    for_rows(n_tiles, scores, part, thr, [&](int row, float v, bool) {
        if (v > ninf && !listed(f, n, row)) lse_add(m, s, v, 1.0f);
    });
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, o), os = __shfl_xor_sync(0xffffffffu, s, o);
        lse_add(m, s, om, os);
    }
    __syncthreads();   // f.wsum[0] is read
    if (lane == 0) { f.wmax[warp] = m; f.wsum[warp] = s; }
    __syncthreads();
    if (tid == 0) {
        m = ninf;
        s = 0.0f;
        for (int w = 0; w < 16; ++w) lse_add(m, s, f.wmax[w], f.wsum[w]);
        const int32_t id = map[bi];
        *out_id = id < 0 ? 0 : id;
        *out_prob = bv > ninf ? __expf(bv - m) / s : 0.0f;   // the term at m is 1, so s >= 1
    }
    return bv;
}

}  // namespace
}  // namespace basalt::kernels::px
