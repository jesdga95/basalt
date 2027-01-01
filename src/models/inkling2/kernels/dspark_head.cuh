// src/models/inkling2/kernels/dspark_head.cuh - the screened head of dspark.cu: the combine, the screen pack and
// rows, the base and step kernels, and the final and exact logits.
#pragma once

#include "dspark_common.cuh"
#include "dspark_mix.cuh"

#include "basalt/kernels/head_proxy.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "../../../kernels/cuda/philox.cuh"
#include "basalt/models/inkling2/dspark_kernels.hpp"
#include "basalt/models/inkling2/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::inkling2 {
namespace {

// ---- the head, screened ------------------------------------------------------------------------------------------------
//
// Draft i's logits are l[v] = cap tanh((head_v . h + fold_v . lat_i + fold_b[v]) / cap), h = block row i + 1 and lat_i
// the recurrence's latent, both as q8_1. The screen (basalt/kernels/head_proxy.cuh) scores every row approximately from
// 2-bit copies of the head and the fold: the head term once for all the block's rows (one pass over the copy), the fold
// term per draft; then the rows near the best are scored exactly (exact_logit) and the exact best is the pick. The
// reference (dspark_head_exact) scores every row with the same exact_logit, so a pick is the full head's whenever the full
// head's best is among the rescored rows.
//
// The copies hold the tokens transposed: copy row r (tile r / 32, lane r % 32) is token (r % 32) T + r / 32, T the tiles.
// A tile keeps only its best kPer rows, and a tokenizer's frequent tokens sit together (punctuation among the first
// ids): in token order a tile of them can hold the best five, and the fifth is lost. Transposed, a tile's tokens are T
// apart.

constexpr int kHeadNb = kWidth / 32;    // 72 q8_1 blocks of a row
constexpr int kFoldNb = kDsRank / 32;   // 8
constexpr int kFoldRow = kFoldNb * kQ8Block;
constexpr int kTilesPerBlock = 4;       // the fold pass: a warp per tile of 32 rows

__device__ __forceinline__ float capf(float x, float cap) {
    if (cap <= 0.f) return x;
    return cap * tanhf(x / cap);
}

// The token of copy row r over `tiles` tiles.
__host__ __device__ __forceinline__ int64_t token_of(int64_t r, int64_t tiles) { return (r & 31) * tiles + (r >> 5); }

// A Q8_0 word of a block's codes (the blocks are 2-byte aligned).
__device__ __forceinline__ int q80_word(const uint8_t* qs, int i32) {
    const auto* x = reinterpret_cast<const uint16_t*>(qs);
    return (int) x[2 * i32] | ((int) x[2 * i32 + 1] << 16);
}

// One Q8_0 row (nb blocks) by a q8_1 row on a warp: lane L takes words 2 (L % 4), +1 of blocks L / 4 + 8 j, in j order.
__device__ __forceinline__ float q80_dot(const uint8_t* __restrict__ w, const Q81* x, int nb, int lane) {
    const int k = 2 * (lane & 3);
    float s = 0.f;
    for (int b = lane >> 2; b < nb; b += 8) {
        const uint8_t* blk = w + (size_t) b * kQ8Block;
        const int* xq = reinterpret_cast<const int*>(x[b].qs);
        int sumi = __dp4a(q80_word(blk + 2, k), xq[k], 0);
        sumi = __dp4a(q80_word(blk + 2, k + 1), xq[k + 1], sumi);
        s += __half2float(*reinterpret_cast<const __half*>(blk)) * __low2float(x[b].ds) * (float) sumi;
    }
    return warp_sum(s);
}

// One q8_planes row (n_in = nb * 32) by a q8_1 row on a warp (16-byte aligned int4 codes + fp16 scales).
__device__ __forceinline__ float q8p_dot(const void* __restrict__ planes, int64_t n_vocab, int64_t v, const Q81* x, int nb, int lane) {
    const int n_in = nb * 32;
    const int8_t* codes = static_cast<const int8_t*>(planes) + v * n_in;
    const __half* scales = reinterpret_cast<const __half*>(static_cast<const int8_t*>(planes) + n_vocab * n_in) + v * nb;
    const int half_b = lane & 1;
    float s = 0.f;
    for (int b = lane >> 1; b < nb; b += 16) {
        const int4 q = __ldg(reinterpret_cast<const int4*>(codes + b * 32 + half_b * 16));
        const int* xq = reinterpret_cast<const int*>(x[b].qs) + half_b * 4;
        int sumi = __dp4a(q.x, xq[0], 0);
        sumi = __dp4a(q.y, xq[1], sumi);
        sumi = __dp4a(q.z, xq[2], sumi);
        sumi = __dp4a(q.w, xq[3], sumi);
        s += __half2float(__ldg(scales + b)) * __low2float(x[b].ds) * (float) sumi;
    }
    return warp_sum(s);
}

// Row v's exact logit (every lane gets it). When h.fold == nullptr, xh holds the combined vector h + out_w * lat + out_b.
__device__ __forceinline__ float exact_logit(const DsHead& h, int64_t v, const Q81* xh, const Q81* xl, int lane) {
    const float a = h.head_planes
                        ? q8p_dot(h.head, h.n_vocab, v, xh, kHeadNb, lane)
                        : q80_dot(static_cast<const uint8_t*>(h.head) + v * kQ8Row, xh, kHeadNb, lane);
    if (!h.fold) return capf(a, h.cap);
    const float b = q80_dot(static_cast<const uint8_t*>(h.fold) + v * kFoldRow, xl, kFoldNb, lane);
    return capf(a + b + h.fold_b[v], h.cap);
}

// Combines hd_row[e] + out_b[e] + sum_k out_w[e][k] * latent[k] and quantizes directly into Q8_1 block blockIdx.x.
// Grid: (kHeadNb, count), Block: 256 threads (8 warps; each warp handles 4 consecutive rows with 1 coalesced uint4/lane).
__global__ void __launch_bounds__(256) combine_h_kernel(const float* __restrict__ hd, const float* __restrict__ latent,
                                                        const uint16_t* __restrict__ out_w, const float* __restrict__ out_b,
                                                        int step_i, int n_max, Q81* __restrict__ h_eff_q8) {
    __shared__ float s_lat[kDsRank];
    __shared__ float s_val[32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int blk = (int) blockIdx.x;
    const int b = (int) blockIdx.y;
    s_lat[tid] = latent[(int64_t) b * kDsRank + tid];
    __syncthreads();
    const float* hd_b = hd + ((int64_t) b * n_max + step_i) * kWidth;
    const int e0 = blk * 32 + warp * 4;
    const int k0 = lane * 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int e = e0 + j;
        const uint4 w4 = reinterpret_cast<const uint4*>(out_w + (int64_t) e * kDsRank)[lane];
        float acc = __uint_as_float(w4.x << 16) * s_lat[k0 + 0] + __uint_as_float(w4.x & 0xffff0000u) * s_lat[k0 + 1];
        acc += __uint_as_float(w4.y << 16) * s_lat[k0 + 2] + __uint_as_float(w4.y & 0xffff0000u) * s_lat[k0 + 3];
        acc += __uint_as_float(w4.z << 16) * s_lat[k0 + 4] + __uint_as_float(w4.z & 0xffff0000u) * s_lat[k0 + 5];
        acc += __uint_as_float(w4.w << 16) * s_lat[k0 + 6] + __uint_as_float(w4.w & 0xffff0000u) * s_lat[k0 + 7];
        const float dot = warp_sum(acc);
        if (lane == 0) s_val[warp * 4 + j] = hd_b[e] + out_b[e] + dot;
    }
    __syncthreads();
    if (warp == 0) {
        const float xi = s_val[lane];
        const float amax = warp_max(fabsf(xi));
        const float sum = warp_sum(xi);
        const float d = basalt::kernels::q8_1_finite(amax / 127.0f);
        Q81* dst = h_eff_q8 + (int64_t) b * kHeadNb + blk;
        dst->qs[lane] = basalt::kernels::q8_1_quant(xi, d, amax);
        if (lane == 0) dst->ds = basalt::kernels::q8_1_ds(d, sum);
    }
}

// One thread per 32-weight group of a copy row: its token's group into the 2-bit copy (q80_screen.cu's packing).
template <int N_IN>
__global__ void screen_pack_kernel(const uint8_t* __restrict__ q8, int64_t n_rows, uint4* __restrict__ wq, uint16_t* __restrict__ sc) {
    constexpr int NB = N_IN / 32;
    const int64_t tiles = px::tiles(n_rows);
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tiles * 32 * NB) return;
    const int64_t row = i / NB, tok = token_of(row, tiles);
    const int g = (int) (i % NB);
    if (tok >= n_rows) return;   // past the vocabulary: zeros, masked when scored
    const uint8_t* b = q8 + (tok * NB + g) * kQ8Block;
    const float d = __half2float(*reinterpret_cast<const __half*>(b));
    float w[32];
    for (int l = 0; l < 32; ++l) w[l] = d * (float) (int8_t) b[2 + l];
    px::pack_group<N_IN, true>(w, row, g, wq, sc);
}

// The copy's approximate score of a row (a lane each) over this thread's uint4 words j0 .. j0 + NW - 1: the group sums of
// head_proxy.cuh's score_tile.
template <int NW>
__device__ __forceinline__ float screen_acc(const uint4 (&w)[NW], const uint32_t (&s)[NW], int j0, const int* xi, const float* xs,
                                            const float* xdd) {
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < NW; ++j) {
        const int w4 = j0 + j;
        const uint32_t ww[4] = {w[j].x, w[j].y, w[j].z, w[j].w};
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int g = 2 * w4 + hh;
            int P = 0;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const uint32_t v = ww[2 * hh + c];
                const int4 x0 = *reinterpret_cast<const int4*>(&xi[g * 8 + c * 4]);
                P = __dp4a((int) (v & 0x03030303u), x0.x, P);
                P = __dp4a((int) ((v >> 2) & 0x03030303u), x0.y, P);
                P = __dp4a((int) ((v >> 4) & 0x03030303u), x0.z, P);
                P = __dp4a((int) ((v >> 6) & 0x03030303u), x0.w, P);
            }
            const float sg = __half2float(__ushort_as_half((unsigned short) (hh ? (s[j] >> 16) : (s[j] & 0xffff))));
            acc += sg * (xdd[g] * (float) P - 1.5f * xs[g]);
        }
    }
    return acc;
}

// q8_1 blocks into the scoring layout: the codes as ints, each block's scale and scaled code sum.
__device__ __forceinline__ void screen_x(const Q81* __restrict__ x, int nb, int* xi, float* xs, float* xdd, int tid, int nthreads) {
    for (int i = tid; i < nb * 8; i += nthreads) xi[i] = reinterpret_cast<const int*>(x[i / 8].qs)[i % 8];
    for (int b = tid; b < nb; b += nthreads) {
        const int* q = reinterpret_cast<const int*>(x[b].qs);
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) sum = __dp4a(0x01010101, q[i], sum);
        const float d8 = __low2float(x[b].ds);
        xdd[b] = d8;
        xs[b] = d8 * (float) sum;
    }
}

// Tile `tile`: approx[r][row] = the head copy's score of q8_1 row r (r < rows) for its 32 copy rows. Four warps split the row
// length, lane = row; the copy is read once for all the rows.
__global__ void __launch_bounds__(128) head_base_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                                                        const Q81* __restrict__ x, int rows, int64_t n_pad,
                                                        float* __restrict__ approx) {
    constexpr int kNw4 = kWidth / 64, NW = kNw4 / 4;
    __shared__ __align__(16) int xi[kDsDrafts][kWidth / 4];
    __shared__ float xs[kDsDrafts][kHeadNb], xdd[kDsDrafts][kHeadNb];
    __shared__ float red[kDsDrafts][4][32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int64_t tile = blockIdx.x;
    const size_t base = ((size_t) tile * kNw4 + warp * NW) * 32 + lane;
    uint4 w[NW];
    uint32_t s[NW];
#pragma unroll
    for (int j = 0; j < NW; ++j) {   // constant data: read before the wait
        w[j] = __ldcs(wq + base + (size_t) j * 32);
        s[j] = __ldcs(sc + base + (size_t) j * 32);
    }
    pdl_wait();
    for (int r = 0; r < rows; ++r) screen_x(x + (size_t) r * kHeadNb, kHeadNb, xi[r], xs[r], xdd[r], tid, 128);
    __syncthreads();
#pragma unroll
    for (int r = 0; r < kDsDrafts; ++r)
        if (r < rows) red[r][warp][lane] = screen_acc<NW>(w, s, warp * NW, xi[r], xs[r], xdd[r]);
    __syncthreads();
    const int64_t row = tile * 32 + lane;
    for (int r = warp; r < rows; r += 4)
        approx[r * n_pad + row] = red[r][0][lane] + red[r][1][lane] + red[r][2][lane] + red[r][3][lane];
}

// A warp per tile of 32 copy rows (lane = row): the fold copy's score of the latent plus the head term and the bias (in
// copy order), capped;
// then the tile's softmax partial and its best kPer rows (head_proxy.cuh's score_tile tail).
__global__ void __launch_bounds__(32 * kTilesPerBlock) head_step_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                                                                        const Q81* __restrict__ lat, const float* __restrict__ approx,
                                                                        const float* __restrict__ fold_bp, float cap, int64_t n_rows,
                                                                        int n_tiles, float2* __restrict__ cand, float2* __restrict__ part) {
    constexpr int kNw4 = kDsRank / 64;
    __shared__ __align__(16) int xi[kDsRank / 4];
    __shared__ float xs[kFoldNb], xdd[kFoldNb];
    const int tid = threadIdx.x, lane = tid & 31;
    const int tile = (int) blockIdx.x * kTilesPerBlock + (tid >> 5);
    const int64_t row = (int64_t) tile * 32 + lane;
    const bool live = tile < n_tiles, real = live && token_of(row, n_tiles) < n_rows;
    uint4 w[kNw4];
    uint32_t s[kNw4];
    float fb = 0.f;
#pragma unroll
    for (int j = 0; j < kNw4; ++j) {   // constant data: read before the wait
        const size_t at = ((size_t) (live ? tile : 0) * kNw4 + j) * 32 + lane;
        w[j] = __ldcs(wq + at);
        s[j] = __ldcs(sc + at);
    }
    if (live) fb = __ldg(fold_bp + row);
    pdl_wait();
    screen_x(lat, kFoldNb, xi, xs, xdd, tid, 32 * kTilesPerBlock);
    __syncthreads();
    if (!live) return;
    const float ninf = __int_as_float(0xff800000);
    float v = ninf;
    if (real) v = capf(approx[row] + screen_acc<kNw4>(w, s, 0, xi, xs, xdd) + fb, cap);
    float m = v;
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float e = v > ninf ? __expf(v - m) : 0.0f;
#pragma unroll
    for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    if (lane == 0) part[tile] = make_float2(m, e);
    for (int k = 0; k < px::kPer; ++k) {
        float bv = v;
        int bi = lane;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) cand[tile * px::kPer + k] = make_float2(bv, __int_as_float(tile * 32 + bi));
        if (lane == bi) v = ninf;
    }
}

// The activations of draft i's exact logits into shared memory: block row i + 1's q8_1 row (or combined h_eff), and the latent's when needed.
__device__ __forceinline__ void exact_x(const Q81* __restrict__ xh_g, const Q81* __restrict__ xl_g, Q81* xh, Q81* xl, int tid,
                                        int nthreads) {
    const int n_blk = xl_g ? (kHeadNb + kFoldNb) : kHeadNb;
    for (int k = tid; k < n_blk * 9; k += nthreads) {   // nine words a block
        const int b = k / 9, j = k % 9;
        const int* src = reinterpret_cast<const int*>(b < kHeadNb ? xh_g + b : xl_g + (b - kHeadNb));
        int* dst = reinterpret_cast<int*>(b < kHeadNb ? xh + b : xl + (b - kHeadNb));
        dst[j] = src[j];
    }
}

// Radix select of the kMaxCand-th largest key among candidates within `delta` of m.
// Uses part[t].x to skip tiles outside [m - delta, m] and exits after the 4 float bytes whenever the 64th score is unique.
__device__ __forceinline__ unsigned long long kth_key_delta(px::Final& f, int n_tiles, const float2* __restrict__ cand,
                                                            const float2* __restrict__ part, float m, float delta) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float ninf = __int_as_float(0xff800000);
    __shared__ int done;
    if (tid == 0) { f.want = 0ull; f.need = px::kMaxCand; done = 0; }
    unsigned long long mask = 0ull;
    for (int shift = 56; shift >= 0; shift -= 8) {
        if (tid < 256) f.hist[tid] = 0;
        __syncthreads();
        if (done) break;
        const unsigned long long want = f.want;
        const int need = f.need;   // snapshot before the histogram barrier and winning lane's update
        for (int t = tid; t < n_tiles; t += 512) {
            const float tm = __ldcg(&part[t].x);
            if (!(tm > ninf && tm >= m - delta)) continue;
            for (int kk = 0; kk < px::kPer; ++kk) {
                const float2 c = __ldcg(&cand[t * px::kPer + kk]);
                if (!(c.x > ninf && c.x >= m - delta)) continue;
                const unsigned long long k = px::cand_key(c);
                if ((k & mask) == want) atomicAdd(&f.hist[(int) ((k >> shift) & 255u)], 1);
            }
        }
        __syncthreads();
        if (warp == 0) {
            int b[8], s = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) { b[j] = f.hist[255 - 8 * lane - j]; s += b[j]; }
            int incl = s;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int v = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += v;
            }
            const int excl = incl - s;
            if (excl < need && incl >= need) {
                int acc = excl, j = 0;
                while (acc + b[j] < need) acc += b[j++];
                f.want = want | ((unsigned long long) (255 - 8 * lane - j) << shift);
                f.need = need - acc;
                if (shift == 32 && b[j] == 1) done = 1;
            }
        }
        mask |= 255ull << shift;
        __syncthreads();
    }
    return f.want;
}

// px::collect<false, true> from the tiles' maxima: a tile's softmax partial holds its best score (part[t].x, the score
// of its first candidate), so the best is the tiles' best and only a tile whose best is within `delta` of it can hold a
// listed candidate; the list is the same, read from a quarter of the scores. More than kMaxCand: radix select.
__device__ __forceinline__ int collect_tiles(px::Final& f, int n_tiles, const float2* __restrict__ cand,
                                             const float2* __restrict__ part, int* __restrict__ out_id,
                                             float* __restrict__ out_prob, float delta = px::kDelta) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float ninf = __int_as_float(0xff800000);
    float m = ninf;
    for (int t = tid; t < n_tiles; t += 512) m = fmaxf(m, __ldcg(&part[t].x));
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) f.wmax[warp] = m;
    __syncthreads();
    m = f.wmax[0];
    for (int w = 1; w < 16; ++w) m = fmaxf(m, f.wmax[w]);
    if (m == ninf) {   // every row is masked
        if (tid == 0) {
            *out_id = 0;
            *out_prob = 1.0f;
        }
        return 0;
    }
    for (int t = tid; t < n_tiles; t += 512) {
        const float tm = __ldcg(&part[t].x);
        if (!(tm > ninf && tm >= m - delta)) continue;
        for (int k = 0; k < px::kPer; ++k) {
            const float2 c = __ldcg(&cand[t * px::kPer + k]);
            if (c.x > ninf && c.x >= m - delta) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < px::kMaxCand) { f.list[p] = __float_as_int(c.y); f.lp[p] = c.x; }
            }
        }
    }
    __syncthreads();
    const int total = f.cnt;
    if (total > px::kMaxCand) {
        const unsigned long long kth = kth_key_delta(f, n_tiles, cand, part, m, delta);
        if (tid == 0) f.cnt = 0;
        __syncthreads();
        for (int t = tid; t < n_tiles; t += 512) {
            const float tm = __ldcg(&part[t].x);
            if (!(tm > ninf && tm >= m - delta)) continue;
            for (int kk = 0; kk < px::kPer; ++kk) {
                const float2 c = __ldcg(&cand[t * px::kPer + kk]);
                if (c.x > ninf && c.x >= m - delta && px::cand_key(c) >= kth) {
                    const int p = atomicAdd(&f.cnt, 1);
                    if (p < px::kMaxCand) { f.list[p] = __float_as_int(c.y); f.lp[p] = c.x; }
                }
            }
        }
        __syncthreads();
    }
    const int n = total < px::kMaxCand ? total : px::kMaxCand;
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

// Stochastic speculative draft pick (or greedy argmax when draw_meta == nullptr || temperature <= 0).
// On the greedy path this is identical to px::pick_block<false>. On the stochastic path, sorts the n <= 64
// rescored candidates descending by exact logit, applies top_k / top_p / min_p / temperature, draws from the
// resulting proposal q on Philox(seed, pos + 1 + step_i, kPhiloxDraft), exports (q_ids, q_p) for exact
// Leviathan/Chen verification, and writes a calibrated acceptance proxy into *conf_out.
static_assert(kDsQMax == px::kMaxCand, "kDsQMax must match px::kMaxCand");
__device__ __forceinline__ void pick_or_draw_block(px::Final& f, int n, int n_tiles, const float2* __restrict__ part,
                                                   int step_i, const DsDrawMeta* __restrict__ dm,
                                                   int32_t* __restrict__ prev, float* __restrict__ conf_out,
                                                   int32_t* __restrict__ q_ids_row, float* __restrict__ q_p_row) {
    px::pick_block<false>(f, n, n_tiles, nullptr, part, prev, conf_out);
    if (dm == nullptr || q_ids_row == nullptr || q_p_row == nullptr) return;
    const float temp = dm->temperature;
    if (!(temp > 0.0f)) return;
    __syncthreads();
    const int tid = threadIdx.x;
    __shared__ int s_id[kDsQMax];
    __shared__ float s_ex[kDsQMax];
    if (tid < n) {
        const int my_id = f.list[tid];
        const float my_ex = f.ex[tid];
        int rank = 0;
        for (int j = 0; j < n; ++j) {
            const float oex = f.ex[j];
            if (oex > my_ex || (oex == my_ex && f.list[j] < my_id)) ++rank;
        }
        s_id[rank] = my_id;
        s_ex[rank] = my_ex;
    }
    __syncthreads();
    if (tid == 0) {
        int m = n;
        if (dm->top_k > 0 && dm->top_k < m) m = dm->top_k;
        const float mx = s_ex[0];
        const float p_max_t1 = *conf_out;
        if (dm->top_p < 1.0f && m > 1) {
            double z1_sub = 0.0;
            for (int j = 0; j < m; ++j) z1_sub += exp((double) s_ex[j] - (double) mx);
            const double sum_full = p_max_t1 > 0.0f ? (1.0 / (double) p_max_t1) : z1_sub;
            const double z1 = (dm->top_k > 0 && dm->top_k <= n) ? z1_sub : fmax(sum_full, z1_sub);
            const double thr_p = (double) dm->top_p * z1;
            double cum = 0.0;
            int cut = m;
            for (int j = 0; j < m; ++j) {
                cum += exp((double) s_ex[j] - (double) mx);
                if (cum >= thr_p) { cut = j + 1; break; }
            }
            const int mk = dm->min_keep > 1 ? dm->min_keep : 1;
            if (cut < mk) cut = mk < m ? mk : m;
            m = cut;
        }
        if (dm->min_p > 0.0f && m > 1) {
            const float thresh = mx + logf(dm->min_p);
            for (int j = 1; j < m; ++j)
                if (s_ex[j] < thresh) { m = j; break; }
        }
        const float inv_t = 1.0f / temp;
        const double smx = (double) (mx * inv_t);
        double e2[kDsQMax];
        double z2 = 0.0;
        for (int j = 0; j < m; ++j) {
            e2[j] = exp((double) (s_ex[j] * inv_t) - smx);
            z2 += e2[j];
        }
        const float u = basalt::kernels::philox_uniform(dm->seed, (uint64_t) ((int64_t) dm->pos + 1 + step_i),
                                                        basalt::kernels::kPhiloxDraft);
        double cum = 0.0;
        int pick_idx = m - 1;
        bool found = false;
        for (int j = 0; j < m; ++j) {
            const double qj = z2 > 0.0 ? e2[j] / z2 : (j == 0 ? 1.0 : 0.0);
            q_ids_row[j] = s_id[j];
            q_p_row[j] = (float) qj;
            cum += qj;
            if (!found && (double) u < cum) { pick_idx = j; found = true; }
        }
        for (int j = m; j < kDsQMax; ++j) {
            q_ids_row[j] = -1;
            q_p_row[j] = 0.0f;
        }
        *prev = s_id[pick_idx];
        // Keep full [0, 1] dynamic range so all 9 DraftPolicy bins separate uncertain vs confident tokens cleanly.
        *conf_out = p_max_t1;
    }
    __syncthreads();
}

// One block: the rows near the best approximate logit scored exactly (a warp per row); the exact best (or stochastic draw
// from the rescored candidates) is draft i: *prev = ids[i] = it, conf[i] = its chance, w1_row = its single winning row of
// w1 (read once after the pick instead of over-reading all rescored rows from mapped host memory over PCIe).
constexpr int kW1Words = kDsRank * 2 / 16;   // uint4 of a w1 row: a lane each
static_assert(kW1Words == 32, "a w1 row is a warp's uint4");
__global__ void __launch_bounds__(512) head_final_kernel(DsHead h, const Q81* __restrict__ xh_g, const Q81* __restrict__ xl_g,
                                                         int n_tiles, const float2* __restrict__ cand, const float2* __restrict__ part,
                                                         int32_t* __restrict__ prev, int32_t* __restrict__ ids,
                                                         float* __restrict__ conf, int i, const uint16_t* __restrict__ w1,
                                                         uint16_t* __restrict__ w1_row, const DsDrawMeta* __restrict__ dm,
                                                         int32_t* __restrict__ q_ids_row, float* __restrict__ q_p_row) {
    __shared__ Q81 xh[kHeadNb], xl[kFoldNb];
    __shared__ px::Final f;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    pdl_wait();
    if (tid == 0) f.cnt = 0;
    exact_x(xh_g, xl_g, xh, xl, tid, 512);
    const float delta = (dm != nullptr && dm->temperature > 0.0f && dm->delta > 0.0f) ? dm->delta : px::kDelta;
    const int n = collect_tiles(f, n_tiles, cand, part, prev, conf + i, delta);
    if (n == 0) {   // never: the vocabulary has rows
        if (tid == 0) {
            *prev = 0;
            ids[i] = 0;
            conf[i] = 1.0f;
            if (q_ids_row && q_p_row) {
                q_ids_row[0] = *prev;
                q_p_row[0] = 1.0f;
                for (int j = 1; j < kDsQMax; ++j) { q_ids_row[j] = -1; q_p_row[j] = 0.0f; }
            }
        }
        if (warp == 0) reinterpret_cast<uint4*>(w1_row)[lane] = reinterpret_cast<const uint4*>(w1)[lane];
        return;
    }
    for (int c = warp; c < n; c += 16) {   // by token from here: the pick's tie goes to the lower token
        const int64_t tok = token_of(f.list[c], n_tiles);
        const float y = exact_logit(h, tok, xh, xl, lane);
        __syncwarp();
        if (lane == 0) {
            f.ex[c] = y;
            f.list[c] = (int) tok;
        }
    }
    __syncthreads();
    pick_or_draw_block(f, n, n_tiles, part, i, dm, prev, conf + i, q_ids_row, q_p_row);
    __syncthreads();
    const int pick = *prev;
    if (tid == 0) ids[i] = pick;
    if (warp == 0) reinterpret_cast<uint4*>(w1_row)[lane] = reinterpret_cast<const uint4*>(w1 + (int64_t) pick * kDsRank)[lane];
}

// by_row[r] = by_token[token_of(r)] (0 past the vocabulary).
__global__ void screen_rows_kernel(const float* __restrict__ by_token, int64_t n, int64_t tiles, float* __restrict__ by_row) {
    const int64_t r = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= tiles * 32) return;
    const int64_t tok = token_of(r, tiles);
    by_row[r] = tok < n ? by_token[tok] : 0.f;
}

// The reference: every row's exact logit, a warp per row.
__global__ void __launch_bounds__(256) head_exact_kernel(DsHead h, const Q81* __restrict__ xh_g, const Q81* __restrict__ xl_g,
                                                         float* __restrict__ logits) {
    __shared__ Q81 xh[kHeadNb], xl[kFoldNb];
    exact_x(xh_g, xl_g, xh, xl, threadIdx.x, 256);
    __syncthreads();
    const int64_t v = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (v >= h.n_vocab) return;
    const float y = exact_logit(h, v, xh, xl, threadIdx.x & 31);
    if ((threadIdx.x & 31) == 0) logits[v] = y;
}

}  // namespace
}  // namespace basalt::models::inkling2
