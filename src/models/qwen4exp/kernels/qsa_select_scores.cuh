// src/models/qwen4exp/kernels/qsa_select_scores.cuh - the block-score kernels of qsa_select.cu: the reference scorer
// and its top-k, the tensor-core scorer with its tail, and the BF16 MMA scorer (adapted from NInfer, Apache-2.0: see
// THIRD_PARTY_LICENSES).
#pragma once

#include "qsa_select_common.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {
namespace {
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_kernel(const float* __restrict__ pooled, int64_t ps,
                                                                        const float* __restrict__ dead,
                                                                        const float* __restrict__ q_idx,
                                                                        const int32_t* __restrict__ steps,
                                                                        int64_t max_blocks, float* __restrict__ out) {
    const int64_t qi = blockIdx.y;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    const int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5);
    if (b > n_bid || b >= max_blocks) return;
    const int lane = threadIdx.x & 31;
    const float* key = (b == n_bid) ? dead : pooled + b * ps;
    const float4 k4 = *reinterpret_cast<const float4*>(key + lane * 4);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if (b == n_bid && n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + b] = score;
    }
}

__global__ void __launch_bounds__(TOPK_T) block_topk_kernel(const float* __restrict__ scores,
                                                            const int32_t* __restrict__ steps, int64_t max_blocks,
                                                            int64_t cap, int32_t* __restrict__ ids) {
    __shared__ int hist[256];
    __shared__ int s_a[TOPK_T], s_b[TOPK_T];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x;
    if (n_kv <= width) {                               // everything is selected: the identity, ascending
        for (int64_t j = t; j < n_kv; j += TOPK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;                      // blocks 0..n_bid, the last possibly empty
    const int64_t per = (nb + TOPK_T - 1) / TOPK_T;
    const int64_t b0 = (int64_t) t * per, b1 = (b0 + per < nb) ? b0 + per : nb;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    // ---- radix select: the largest key thr with (cells with key >= thr) >= width, 8 bits at a time
    uint32_t prefix = 0;
    int above = 0;                                     // cells strictly above the digits fixed so far
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += TOPK_T) hist[i] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t b = b0; b < b1; ++b) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], w);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= width) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;          // cells equal to thr that fit, lowest index first
    // ---- per-thread counts of cells above and at the threshold, then their exclusive prefixes
    int gt = 0, eq = 0;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    s_a[t] = gt;
    s_b[t] = eq;
    __syncthreads();
    if (t == 0) {
        int ag = 0, ae = 0;
        for (int i = 0; i < TOPK_T; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = ag; s_b[i] = ae;
            ag += g; ae += e;
        }
    }
    __syncthreads();
    const int64_t eq_before = s_b[t];
    int64_t my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + (int) my_eq;
    __syncthreads();
    s_a[t] = sel;
    __syncthreads();
    if (t == 0) {
        int a = 0;
        for (int i = 0; i < TOPK_T; ++i) { const int c = s_a[i]; s_a[i] = a; a += c; }
    }
    __syncthreads();
    int64_t wpos = s_a[t];
    int64_t eq_left = my_eq;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else if (k == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}


// ---- QSA select on tensor cores the block scores of many queries are one GEMM,
// rows (query, indexer head) x columns (blocks), K = 128, with relu per head summed. 3xTF32 (each operand split
// into a TF32 hi and lo part, hi*hi + hi*lo + lo*hi) keeps FP32-level accuracy; the summation order differs from
// the warp kernel, so a score can move in its last bits and a near-tie can select differently (not bitwise).
// Blocks < n_bid only; the tail block n_bid (the `dead` key, +1e9) is scored by the warp kernel's own code.
constexpr int TC_QT = 16;                 // queries per CTA (one m16 tile per indexer head)
constexpr int TC_NB = 32;                 // blocks per tile (4 warps x n8)
constexpr int TC_ITER = 4;                // tiles per CTA (the query tile is loaded once)
constexpr int TC_QS = IDX_HEADS * IDX_DIM + 4;   // query row stride in floats
constexpr int TC_KS = IDX_DIM + 4;               // key row stride

__device__ __forceinline__ uint32_t tf32_hi(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void mma_tf32(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__global__ void __launch_bounds__(128) block_scores_tc_kernel(const float* __restrict__ pooled, int64_t ps,
                                                              const float* __restrict__ q_idx,
                                                              const int32_t* __restrict__ steps, int64_t nq,
                                                              int64_t max_blocks, int64_t reach,
                                                              float* __restrict__ out) {
    extern __shared__ __align__(16) float sm[];
    float* sQ = sm;                                   // [TC_QT][TC_QS]
    float* sK = sm + TC_QT * TC_QS;                   // [TC_NB][TC_KS]
    __shared__ int s_nbid[TC_QT];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.y * TC_QT;
    for (int i = t; i < TC_QT * IDX_HEADS * IDX_DIM / 4; i += 128) {
        const int r = i / (IDX_HEADS * IDX_DIM / 4), c = i % (IDX_HEADS * IDX_DIM / 4);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + r < nq) v = reinterpret_cast<const float4*>(q_idx + (q0 + r) * IDX_HEADS * IDX_DIM)[c];
        *reinterpret_cast<float4*>(sQ + r * TC_QS + c * 4) = v;
    }
    if (t < TC_QT) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;
    int lo_nbid = 0x7fffffff, hi_nbid = 0;
    __syncthreads();
    for (int i = 0; i < TC_QT; ++i) {
        if (q0 + i >= nq) break;
        lo_nbid = min(lo_nbid, s_nbid[i]);
        hi_nbid = max(hi_nbid, s_nbid[i]);
    }
    for (int it = 0; it < TC_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.x * TC_ITER + it) * TC_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;      // blocks >= every query's n_bid: nothing to score
        __syncthreads();                              // the previous tile's reads are done
        for (int i = t; i < TC_NB * IDX_DIM / 4; i += 128) {
            const int r = i / (IDX_DIM / 4), c = i % (IDX_DIM / 4);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (b0 + r < hi_nbid) v = reinterpret_cast<const float4*>(pooled + (b0 + r) * ps)[c];
            *reinterpret_cast<float4*>(sK + r * TC_KS + c * 4) = v;
        }
        __syncthreads();
        float acc[IDX_HEADS][4];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.f;
        const float* kr = sK + (warp * 8 + gid) * TC_KS;
#pragma unroll 4
        for (int k0 = 0; k0 < IDX_DIM; k0 += 8) {
            const float kx0 = kr[k0 + tig], kx1 = kr[k0 + tig + 4];
            uint32_t bh[2], bl[2];
            bh[0] = tf32_hi(kx0);
            bh[1] = tf32_hi(kx1);
            bl[0] = tf32_hi(kx0 - __uint_as_float(bh[0]));
            bl[1] = tf32_hi(kx1 - __uint_as_float(bh[1]));
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float* qa = sQ + h * IDX_DIM + k0 + tig;
                const float x0 = qa[gid * TC_QS], x1 = qa[(gid + 8) * TC_QS];
                const float x2 = qa[gid * TC_QS + 4], x3 = qa[(gid + 8) * TC_QS + 4];
                uint32_t ah[4], al[4];
                ah[0] = tf32_hi(x0); ah[1] = tf32_hi(x1); ah[2] = tf32_hi(x2); ah[3] = tf32_hi(x3);
                al[0] = tf32_hi(x0 - __uint_as_float(ah[0]));
                al[1] = tf32_hi(x1 - __uint_as_float(ah[1]));
                al[2] = tf32_hi(x2 - __uint_as_float(ah[2]));
                al[3] = tf32_hi(x3 - __uint_as_float(ah[3]));
                mma_tf32(acc[h], al, bh);
                mma_tf32(acc[h], ah, bl);
                mma_tf32(acc[h], ah, bh);
            }
        }
        // relu per head, heads added in order (as the warp kernel), written where the block completed for the query
        const int64_t bc = b0 + warp * 8 + 2 * tig;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int qr = gid + half * 8;
            const int64_t qi = q0 + qr;
            if (qi >= nq) continue;
            const int nb = s_nbid[qr];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int64_t b = bc + j;
                if (b >= nb || b >= max_blocks) continue;
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d = acc[h][half * 2 + j];
                    score += d > 0.0f ? d : 0.0f;
                }
                out[qi * max_blocks + b] = score;
            }
        }
    }
}


// the tail block n_bid of each query: exactly block_scores_kernel's arithmetic for that block
__global__ void __launch_bounds__(32) block_scores_tail_kernel(const float* __restrict__ dead,
                                                               const float* __restrict__ q_idx,
                                                               const int32_t* __restrict__ steps,
                                                               int64_t max_blocks, float* __restrict__ out) {
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    if (n_bid >= max_blocks) return;
    const int lane = threadIdx.x & 31;
    const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if (n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + n_bid] = score;
    }
}

// ---- the block scores in BF16 MMA, adapted from NInfer (Apache-2.0, see THIRD_PARTY_LICENSES),
// src/ops/softmax_attention/qsa/indexer/score.cuh (indexer_score_tile): a CTA holds a tile of 32 queries' indexer
// heads as A fragments (rows (query, head), BF16) and walks a stripe of 64-block key stages (BF16 in shared memory,
// double-buffered through registers); relu per head, the heads summed by two shuffles. Blocks < n_bid only; the tail
// block is block_scores_tail_kernel's.
constexpr int BF_QT = 32;                    // queries per CTA (8 warps x 4 queries x 4 heads)
constexpr int BF_NB = 64;                    // blocks per key stage
constexpr int BF_KS = IDX_DIM + 8;           // key row stride in BF16 values (conflict-free fragment reads)
constexpr int BF_SMEM = 2 * BF_NB * BF_KS * (int) sizeof(uint16_t);

__device__ __forceinline__ uint32_t bf2(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int64_t bf16_tile_hi(const int32_t* __restrict__ steps, int64_t nq, int64_t q0,
                                                int64_t reach, int t) {
    __shared__ int s_hi;
    if (t == 0) s_hi = 0;
    __syncthreads();
    if (t < BF_QT && q0 + t < nq) atomicMax(&s_hi, steps[(q0 + t) * kStepCount + kStepNBid]);
    __syncthreads();
    return s_hi < reach ? (int64_t) s_hi : reach;
}

// Load A fragments for rows r = warp * 16 + gid (+ 8): query q0 + r / 4, indexer head r % 4.
__device__ __forceinline__ void bf16_load_q_frags(const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                                                  int64_t nq, int64_t q0, int warp, int gid, int lid,
                                                  uint32_t (&qa)[IDX_DIM / 16][4], int (&nbid)[2],
                                                  int64_t (&qrow)[2]) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = warp * 16 + gid + half * 8;
        qrow[half] = q0 + r / 4;
        nbid[half] = qrow[half] < nq ? steps[qrow[half] * kStepCount + kStepNBid] : 0;
        const float* qp = q_idx + (qrow[half] < nq ? qrow[half] : 0) * IDX_HEADS * IDX_DIM + (r % 4) * IDX_DIM;
#pragma unroll
        for (int k = 0; k < IDX_DIM / 16; ++k)
#pragma unroll
            for (int col = 0; col < 2; ++col) {
                float2 v = make_float2(0.f, 0.f);
                if (qrow[half] < nq) v = *reinterpret_cast<const float2*>(qp + k * 16 + lid * 2 + col * 8);
                qa[k][half + 2 * col] = bf2(v.x, v.y);
            }
    }
}

// Compute BF16 MMA scores for one staged key tile, apply ReLU + 4-head warp reduction, and store.
__device__ __forceinline__ void bf16_mma_and_store(const uint16_t* __restrict__ keys,
                                                   const uint32_t (&qa)[IDX_DIM / 16][4], int64_t b0, int64_t nq,
                                                   int64_t max_blocks, int gid, int lid, const int (&nbid)[2],
                                                   const int64_t (&qrow)[2], float* __restrict__ out) {
    constexpr int KN = BF_NB / 8;
    float acc[KN][4];
#pragma unroll
    for (int n = 0; n < KN; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
    for (int k = 0; k < IDX_DIM / 16; ++k) {
#pragma unroll
        for (int n = 0; n < KN; ++n) {
            const uint16_t* kr = keys + (n * 8 + gid) * BF_KS + k * 16 + lid * 2;
            mma_bf16(acc[n], qa[k], *reinterpret_cast<const uint32_t*>(kr), *reinterpret_cast<const uint32_t*>(kr + 8));
        }
    }
    // acc[n][j]: row gid + 8 (j / 2) (head gid % 4), block b0 + 8 n + 2 lid + j % 2
#pragma unroll
    for (int n = 0; n < KN; ++n) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = fmaxf(acc[n][j], 0.f);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            const int half = j / 2;
            const int64_t b = b0 + n * 8 + lid * 2 + (j & 1);
            if ((gid & 3) == 0 && qrow[half] < nq && b < nbid[half] && b < max_blocks)
                out[qrow[half] * max_blocks + b] = v;
        }
    }
}

__global__ void __launch_bounds__(256, 2) block_scores_bf16_kernel(const float* __restrict__ pooled, int64_t ps,
                                                                const float* __restrict__ q_idx,
                                                                const int32_t* __restrict__ steps, int64_t nq,
                                                                int64_t max_blocks, int64_t reach,
                                                                float* __restrict__ out) {
    extern __shared__ __align__(16) float bsm[];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.y * BF_QT;
    const int64_t hi = bf16_tile_hi(steps, nq, q0, reach, t);
    const int64_t first = (int64_t) blockIdx.x * BF_NB, stride = (int64_t) gridDim.x * BF_NB;
    if (first >= hi) return;
    uint32_t qa[IDX_DIM / 16][4];
    int nbid[2];
    int64_t qrow[2];
    bf16_load_q_frags(q_idx, steps, nq, q0, warp, gid, lid, qa, nbid, qrow);
    // keys converted to BF16 as they are staged (NInfer stages BF16 keys): the next stage's rows load into registers
    // under this stage's MMAs, then go to the other buffer
    uint16_t* ksm = reinterpret_cast<uint16_t*>(bsm);
    constexpr int PF = BF_NB * IDX_DIM / 4 / 256;   // float4 a thread a stage
    float4 pf[PF];
    auto load = [&](int64_t b0) {
#pragma unroll
        for (int i = 0; i < PF; ++i) {
            const int e = i * 256 + t, row = e / (IDX_DIM / 4), c = (e % (IDX_DIM / 4)) * 4;
            pf[i] = b0 + row < hi ? __ldg(reinterpret_cast<const float4*>(pooled + (b0 + row) * ps + c))
                                  : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    auto store = [&](int buf) {
        uint16_t* dst = ksm + buf * BF_NB * BF_KS;
#pragma unroll
        for (int i = 0; i < PF; ++i) {
            const int e = i * 256 + t, row = e / (IDX_DIM / 4), c = (e % (IDX_DIM / 4)) * 4;
            *reinterpret_cast<uint2*>(dst + row * BF_KS + c) = make_uint2(bf2(pf[i].x, pf[i].y), bf2(pf[i].z, pf[i].w));
        }
    };
    load(first);
    store(0);
    __syncthreads();
    int buf = 0;
    for (int64_t b0 = first; b0 < hi; b0 += stride) {
        const bool more = b0 + stride < hi;
        if (more) load(b0 + stride);
        bf16_mma_and_store(ksm + buf * BF_NB * BF_KS, qa, b0, nq, max_blocks, gid, lid, nbid, qrow, out);
        if (more) store(1 - buf);
        __syncthreads();
        buf = 1 - buf;
    }
}

// Convert strided FP32 pooled keys [0, n_blocks) to contiguous BF16 rows using the same round-to-nearest-even rule as
// block_scores_bf16_kernel.
__device__ __forceinline__ void pooled_to_bf16_stage(const float* __restrict__ pooled, int64_t ps, int64_t n_blocks,
                                                     uint16_t* __restrict__ dst, int64_t blk_x) {
    const int64_t b = blk_x * 8 + (threadIdx.x >> 5);
    if (b >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const float4 v = *reinterpret_cast<const float4*>(pooled + b * ps + lane * 4);
    *reinterpret_cast<uint2*>(dst + b * IDX_DIM + lane * 4) = make_uint2(bf2(v.x, v.y), bf2(v.z, v.w));
}

__global__ void __launch_bounds__(256) pooled_to_bf16_kernel(const float* __restrict__ pooled, int64_t ps,
                                                             int64_t n_blocks, uint16_t* __restrict__ dst) {
    pooled_to_bf16_stage(pooled, ps, n_blocks, dst, (int64_t) blockIdx.x);
}

// BF16 MMA block scorer reading pre-converted contiguous BF16 pooled keys directly into double-buffered shared memory
// via cp.async, avoiding repeated strided FP32 loads, per-tile conversion, and register staging.
__device__ __forceinline__ void block_scores_bf16_pre_stage(const uint16_t* __restrict__ pooled_bf16,
                                                            const float* __restrict__ q_idx,
                                                            const int32_t* __restrict__ steps, int64_t nq,
                                                            int64_t max_blocks, int64_t reach,
                                                            float* __restrict__ out, uint16_t* __restrict__ ksm,
                                                            int blk_x, int grid_x, int blk_y) {
    constexpr int CHUNKS = BF_NB * IDX_DIM / 8;
    static_assert(CHUNKS % 256 == 0, "BF16 key stage must divide evenly across 256 threads");
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int64_t q0 = (int64_t) blk_y * BF_QT;
    const int64_t hi = bf16_tile_hi(steps, nq, q0, reach, t);
    const int64_t first = (int64_t) blk_x * BF_NB, stride = (int64_t) grid_x * BF_NB;
    if (first >= hi) return;
    uint32_t qa[IDX_DIM / 16][4];
    int nbid[2];
    int64_t qrow[2];
    bf16_load_q_frags(q_idx, steps, nq, q0, warp, gid, lid, qa, nbid, qrow);
    auto stage = [&](int buf, int64_t b0) {
        uint16_t* dst = ksm + buf * BF_NB * BF_KS;
#pragma unroll
        for (int i = 0; i < CHUNKS / 256; ++i) {
            const int e = i * 256 + t, row = e / (IDX_DIM / 8), c = (e % (IDX_DIM / 8)) * 8;
            const bool valid = b0 + row < hi;
            const unsigned sa = (unsigned) __cvta_generic_to_shared(dst + row * BF_KS + c);
            const void* src = valid ? (pooled_bf16 + (b0 + row) * IDX_DIM + c) : pooled_bf16;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(src), "r"(valid ? 16 : 0)
                         : "memory");
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    stage(0, first);
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
    int buf = 0;
    for (int64_t b0 = first; b0 < hi; b0 += stride) {
        const bool more = b0 + stride < hi;
        if (more) stage(1 - buf, b0 + stride);
        bf16_mma_and_store(ksm + buf * BF_NB * BF_KS, qa, b0, nq, max_blocks, gid, lid, nbid, qrow, out);
        if (more) {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();
            buf = 1 - buf;
        }
    }
}

__global__ void __launch_bounds__(256, 2) block_scores_bf16_pre_kernel(const uint16_t* __restrict__ pooled_bf16,
                                                                       const float* __restrict__ q_idx,
                                                                       const int32_t* __restrict__ steps, int64_t nq,
                                                                       int64_t max_blocks, int64_t reach,
                                                                       float* __restrict__ out) {
    extern __shared__ __align__(16) uint16_t ksm[];
    block_scores_bf16_pre_stage(pooled_bf16, q_idx, steps, nq, max_blocks, reach, out, ksm,
                                (int) blockIdx.x, (int) gridDim.x, (int) blockIdx.y);
}

}  // namespace
}  // namespace basalt::kernels
