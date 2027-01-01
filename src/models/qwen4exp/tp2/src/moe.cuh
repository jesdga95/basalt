// The routed experts in three launches (included by kernels.cu, after k_mmvq's helpers):
//   router + route: the logits, top-10 per token, their weights, and the job list (one job per distinct expert);
//   gate|up: every job's stacked [gate; up] rows for its tokens;
//   down: each block makes its job's silu(gate) * up rows as q8_1 in shared memory, then the down rows.
// Output rows: pair t*TOPK+k. The shared expert runs beside them as dense launches into rows T*TOPK+t; the weighted
// sum happens in the ring.
namespace {

// The router and the routing in one launch. logits rows of NEXP + 1: the router's, then the shared expert's gate,
// a warp per row. The last block to finish selects each token's top 10 by logit (softmax is monotonic; ties: the lower
// index), a warp per token, the weights the selected softmax renormalized (exp(l - l_max) over the ten), and builds
// the jobs; with an ExpertCache (ec.n_slots) its first warp then plans the layer's slots (cache_plan).
constexpr int RR_THREADS = 256, RR_WPR = 2, RR_ROWS = RR_THREADS / 32 / RR_WPR;   // two warps per logit row

// one warp: the layer's jobs whose experts are in a slot keep it (ref 2: not to be taken); each other one takes the
// slot of the layer's pool that the pool's CLOCK hand reaches first with ref 0 (a ref 1 it passes drops to 0), its old
// expert pointing back at RAM. The hand goes round the pool's slots past its lent ones. list: how many took a slot,
// then their ids
__device__ void cache_plan(const Job* jobs, int nj, int layer, const ExpertCache& ec, int* list) {
    const int lane = threadIdx.x & 31, base = layer * NEXP, p = ec.pool_of[layer], lent = ec.lent[p];
    // an arena's pools hold every expert until it lends, and then only its own pool's experts can be missing
    if (ec.arena_full && (p != ec.arena_pool || lent == 0)) {
        if (lane == 0) {
            list[0] = 0;
            if (ec.stat) {   // FNX_CONSOLE: every expert in a slot — these jobs are all lookups and all hits
                atomicAdd(&ec.stat[0], (unsigned long long) nj);
                atomicAdd(&ec.stat[1], (unsigned long long) nj);
            }
        }
        return;
    }
    const int s0 = ec.s0[p] + lent, n = ec.n[p] - lent;
    for (int j = lane; j < nj; j += 32)
        if (const int s = ec.slot_of[base + jobs[j].w]; s >= 0) ec.ref[s] = 2;
    __syncwarp();
    int hand = ec.hand[p] - s0, k = 0;   // within the slots not lent
    if (hand < 0 || hand >= n) hand = 0;
    // the misses found 32 jobs at a time (a load each, side by side), then taken in job order
    for (int j0 = 0; j0 < nj; j0 += 32) {
        unsigned miss = __ballot_sync(0xffffffffu, j0 + lane < nj && ec.slot_of[base + jobs[j0 + lane].w] < 0);
        while (miss) {
            const int g = base + jobs[j0 + __ffs(miss) - 1].w;
            miss &= miss - 1;
            int victim = -1;
            while (victim < 0) {
                const int idx = s0 + (hand + lane) % n;
                const unsigned char r = ec.ref[idx];
                const unsigned free = __ballot_sync(0xffffffffu, r == 0);
                const int f = free ? __ffs(free) - 1 : 32;
                if (lane < f && r == 1) ec.ref[idx] = 0;
                if (free) victim = s0 + (hand + f) % n;
                hand = (hand + (free ? f + 1 : 32)) % n;
            }
            if (lane == 0) {
                if (const int o = ec.owner[victim]; o >= 0) {
                    ec.slot_of[o] = -1;
                    ec.ep_gu[o] = ec.host_gu[o];
                    ec.ep_dn[o] = ec.host_dn[o];
                }
                ec.owner[victim] = g;
                ec.slot_of[g] = victim;
                ec.ref[victim] = 2;
                char* at = ec.pool[p] + (size_t) (victim - ec.s0[p]) * ec.slot_bytes[p];
                ec.ep_gu[g] = at;
                ec.ep_dn[g] = at + ec.dn_off[p];
                list[1 + k] = g;
            }
            ++k;
            __syncwarp();
        }
    }
    for (int j = lane; j < nj; j += 32) ec.ref[ec.slot_of[base + jobs[j].w]] = 1;
    if (lane == 0) {
        ec.hand[p] = s0 + hand;
        list[0] = k;
        if (ec.stat) {   // FNX_CONSOLE: the server's XSLOT figures; job-level distinct pairs of this layer's window
            atomicAdd(&ec.stat[0], (unsigned long long) nj);
            atomicAdd(&ec.stat[1], (unsigned long long)(nj - k));
            atomicAdd(&ec.stat[2], (unsigned long long) k);
        }
    }
}

template <int T>
__global__ void __launch_bounds__(RR_THREADS) k_router_route(const float* __restrict__ W, const float* __restrict__ x,
                                                            float* __restrict__ logits, int* __restrict__ topi,
                                                            float* __restrict__ topw, Job* __restrict__ gu, Job* __restrict__ dn,
                                                            int* __restrict__ njobs, unsigned* __restrict__ counter,
                                                            const ExpertCache ec, int layer, int* list, const ShexpUp su) {
    static_assert(RR_THREADS == Q8S_THREADS, "the shared expert's q8s blocks in the router's launch");
    constexpr int NC = N / 4 / 32 / RR_WPR, L = NEXP + 1;   // float4 chunks per lane
    const int nrr = (int) gridDim.x - su.blocks;              // the router's own blocks; the shared expert's after them
    if ((int) blockIdx.x >= nrr) {
        shexp_up_block<T>(su, blockIdx.x - nrr);
        return;
    }
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31, rw = warp / RR_WPR, half = warp % RR_WPR;
    const int row = blockIdx.x * RR_ROWS + rw;
    __shared__ float rsum[T][RR_THREADS / 32];
    if (row < L) {
        const float4* w4 = reinterpret_cast<const float4*>(W + (size_t) row * N) + half * NC * 32;
        float4 wv[NC];
#pragma unroll
        for (int i = 0; i < NC; ++i) wv[i] = __ldcs(w4 + i * 32 + lane);
        // unrolled over the tokens: each pair's x loads and sums run beside the others' (rolled, the pairs waited on
        // each other: one wave of blocks, so latency set the time). Each logit's summation order is unchanged
#pragma unroll
        for (int t = 0; t < T; t += 2) {
            const bool two = t + 1 < T;
            const float4* x4 = reinterpret_cast<const float4*>(x + (size_t) t * N) + half * NC * 32;
            float a = 0.f;
            if (two) {
                const float4* y4 = x4 + N / 4;
                float c = 0.f;
#pragma unroll
                for (int i = 0; i < NC; ++i) {
                    const float4 b = x4[i * 32 + lane], d = y4[i * 32 + lane];
                    a += wv[i].x * b.x + wv[i].y * b.y + wv[i].z * b.z + wv[i].w * b.w;
                    c += wv[i].x * d.x + wv[i].y * d.y + wv[i].z * d.z + wv[i].w * d.w;
                }
                a = wsum(a);
                c = wsum(c);
                if (lane == 0) {
                    rsum[t][warp] = a;
                    rsum[t + 1][warp] = c;
                }
            } else {
#pragma unroll
                for (int i = 0; i < NC; ++i) {
                    const float4 b = x4[i * 32 + lane];
                    a += wv[i].x * b.x + wv[i].y * b.y + wv[i].z * b.z + wv[i].w * b.w;
                }
                a = wsum(a);
                if (lane == 0) rsum[t][warp] = a;
            }
        }
    }
    __syncthreads();
    for (int q = e; q < T * RR_ROWS; q += RR_THREADS) {
        const int t = q / RR_ROWS, r = q % RR_ROWS, lrow = blockIdx.x * RR_ROWS + r;
        if (lrow < L) logits[(size_t) t * L + lrow] = rsum[t][r * RR_WPR] + rsum[t][r * RR_WPR + 1];
    }
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (e == 0) last = atomicAdd(counter, 1u) == (unsigned) nrr - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    // top 10 per token: warp w takes tokens w, w + 8, ...; lane l holds experts l + 32 i
    __shared__ int ex[MAXT * TOPK];
    static_assert(T * TOPK < RR_THREADS, "a thread per pick and one more (the job count) below");
#pragma unroll 1
    for (int t = warp; t < T; t += RR_THREADS / 32) {
        float v[NEXP / 32];
#pragma unroll
        for (int i = 0; i < NEXP / 32; ++i) v[i] = __ldcg(logits + (size_t) t * L + lane + 32 * i);
        unsigned taken = 0;
        float top0 = 0.f, z = 0.f, wk = 0.f;
#pragma unroll 1
        for (int k = 0; k < TOPK; ++k) {
            float bv = -INFINITY;
            int bi = NEXP;
#pragma unroll
            for (int i = 0; i < NEXP / 32; ++i)
                if (!(taken >> i & 1u) && v[i] > bv) { bv = v[i]; bi = lane + 32 * i; }
#pragma unroll
            for (int o = 16; o; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if ((bi & 31) == lane) taken |= 1u << (bi >> 5);
            if (k == 0) top0 = bv;
            const float ek = __expf(bv - top0);
            z += ek;
            if (lane == k) {
                wk = ek;
                topi[t * TOPK + k] = bi;
                ex[t * TOPK + k] = bi;
            }
        }
        if (lane < TOPK) topw[t * TOPK + lane] = wk / z;
    }
    __syncthreads();
    // jobs: one per distinct expert; a pair takes the next slot of its expert's job (the order of a job's rows does not
    // matter). A wide window (T > 8) has up to MAXT*TOPK = 128 distinct expert slots: order the jobs by rows (LPT,
    // ties by first pick) so the heavy jobs start first. Narrow windows keep the first-pick order.
    constexpr int P = T * TOPK;
    __shared__ int firstpair[NEXP], slots[NEXP], jobof[NEXP], counts[NEXP];
    __shared__ unsigned char first[MAXT * TOPK];
    for (int x2 = e; x2 < NEXP; x2 += RR_THREADS) {
        firstpair[x2] = P;
        slots[x2] = 0;
        counts[x2] = 0;
    }
    __syncthreads();
    if (e < P) atomicMin(&firstpair[ex[e]], e);
    __syncthreads();
    if (e < P) first[e] = firstpair[ex[e]] == e;
    __syncthreads();
    if constexpr (T > 8)
        if (e < P) atomicAdd(&counts[ex[e]], 1);
    __syncthreads();
    if (e < P && first[e]) {
        int j = 0;
        if constexpr (T > 8) {
            for (int q = 0; q < NEXP; ++q)
                if (firstpair[q] < P && (counts[q] > counts[ex[e]] ||
                                          (counts[q] == counts[ex[e]] && firstpair[q] < firstpair[ex[e]])))
                    ++j;
        } else {
            for (int q = 0; q < e; ++q) j += first[q];
        }
        jobof[ex[e]] = j;
        gu[j].w = dn[j].w = ex[e];
    }
    __syncthreads();
    if (e < P) {
        const int j = jobof[ex[e]], s = atomicAdd(&slots[ex[e]], 1);
        gu[j].y[s] = e / TOPK;
        gu[j].out[s] = dn[j].y[s] = dn[j].out[s] = e;
    }
    __syncthreads();
    if (e < P && first[e]) {
        if constexpr (T > 8) gu[jobof[ex[e]]].n = dn[jobof[ex[e]]].n = counts[ex[e]];
        else gu[jobof[ex[e]]].n = dn[jobof[ex[e]]].n = slots[ex[e]];
    }
    __shared__ int nj;
    if (e == P) {
        int n = 0;
        for (int q = 0; q < P; ++q) n += first[q];
        njobs[0] = nj = n;
        *counter = 0u;
    }
    if (!ec.n_slots) return;
    __syncthreads();
    if (warp == 0) cache_plan(gu, nj, layer, ec, list);
}

// rows of one job: tmp[j] = W row . y[ys[j]] for j < n <= TT, G lanes per row
template <GgmlType type, int G, int TT>
__device__ __forceinline__ void job_rows(const char* wr, bool live, int ncols, int n, const block_q8_1* y, const int* ys,
                                         int y_stride, float* tmp) {
    constexpr int qk = qtraits<type>::qk, qi = qtraits<type>::qi, vdr = vdr_of<type>();
    constexpr int per_block = qi / vdr;
    static_assert(G >= per_block && G % per_block == 0, "G must cover a block");
    constexpr int bpi = G / per_block;
    const int gl = threadIdx.x % G, bpr = ncols / qk;
    if (!live) return;
    // windows past 10 rows keep the plain per-token dot: the hoisted path's extra live weights push those
    // kernels past the 80 registers a 3-block SM takes
    if constexpr (type == T_IQ4_XS && TT <= 10) {
        // the block's qs, scales and table lookups once for all the job's tokens: them only the activations'
        // dp4a and the same FMA the inlined `tmp += d * x` made (the token order and the kbx order unchanged)
#pragma unroll 8
        for (int kbx = gl / per_block; kbx < bpr; kbx += bpi) {
            const int iqs = vdr * (gl % per_block);
            const block_iq4_xs* bq4 = reinterpret_cast<const block_iq4_xs*>(wr) + kbx;
            const uint2 q01 = __ldcs(reinterpret_cast<const uint2*>(bq4->qs + iqs * 4));
            const uint2 q23 = __ldcs(reinterpret_cast<const uint2*>(bq4->qs + iqs * 4 + 8));
            const uint32_t qv[4] = {q01.x, q01.y, q23.x, q23.y};
            int2 vv[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) vv[i] = get_int_from_table_16((int) qv[i], kvalues_iq4nl);
            const uint16_t* sh_p = reinterpret_cast<const uint16_t*>(bq4);
            const uint16_t d_h = __ldcs(sh_p + 0);
            const uint16_t sh = __ldcs(sh_p + 1);
            const uint8_t sl = __ldcs(reinterpret_cast<const uint8_t*>(bq4->scales_l) + (iqs >> 3));
            const int ls = ((sl >> (iqs & 0x04)) & 0x0F) | (((sh >> (iqs >> 1)) & 0x03) << 4);
            const float dhf = __half2float(__ushort_as_half(d_h));
            const int kby = kbx * (qk / QK8_1);
#pragma unroll
            for (int j = 0; j < TT; ++j) {
                if (j >= n) break;
                const block_q8_1* yb = y + (size_t) ys[j] * y_stride + kby;
                const int* yqs = reinterpret_cast<const int*>(yb[iqs >> 2].qs);
                int sumi = qd_dp4a(vv[0].x, __ldg(yqs + 0), 0);
                sumi = qd_dp4a(vv[0].y, __ldg(yqs + 4), sumi);
                sumi = qd_dp4a(vv[1].x, __ldg(yqs + 1), sumi);
                sumi = qd_dp4a(vv[1].y, __ldg(yqs + 5), sumi);
                sumi = qd_dp4a(vv[2].x, __ldg(yqs + 2), sumi);
                sumi = qd_dp4a(vv[2].y, __ldg(yqs + 6), sumi);
                sumi = qd_dp4a(vv[3].x, __ldg(yqs + 3), sumi);
                sumi = qd_dp4a(vv[3].y, __ldg(yqs + 7), sumi);
                const float dy = __low2float(__ldg(&yb[iqs >> 2].ds));
                tmp[j] = __fmaf_rn(dhf * dy, (float) (sumi * (ls - 32)), tmp[j]);
            }
        }
    } else {
#pragma unroll 8
        for (int kbx = gl / per_block; kbx < bpr; kbx += bpi) {
            const int kby = kbx * (qk / QK8_1), kqs = vdr * (gl % per_block);
#pragma unroll
            for (int j = 0; j < TT; ++j)
                if (j < n) tmp[j] += vdot<type>(wr, y + (size_t) ys[j] * y_stride + kby, kbx, kqs);
        }
    }
}

// TT: the most rows a job has in this launch (the window's T): the loop unrolls that far, not to MAXT
template <int G, int TT = MAXT>
__device__ __forceinline__ void job_store(const float* tmp, int n, bool live, int row, const int* outs, float* out, int out_stride) {
    const int gl = threadIdx.x % G;
#pragma unroll
    for (int j = 0; j < TT; ++j) {
        if (j >= n) break;
        float v = tmp[j];
#pragma unroll
        for (int o = G / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (live && gl == 0) out[(size_t) outs[j] * out_stride + row] = v;
    }
}

// one thread's dot of U columns of a weight row (its unit `u`) with one q8_1 activation row
template <GgmlType type, int U>
__device__ __forceinline__ float unit_dot(const char* wrow, int u, const block_q8_1* y) {
    constexpr int qk = qtraits<type>::qk, qi = qtraits<type>::qi, vdr = vdr_of<type>();
    float s = 0.f;
    if constexpr (U % qk == 0) {
#pragma unroll
        for (int b = 0; b < U / qk; ++b) {
            const int kbx = u * (U / qk) + b;
#pragma unroll
            for (int i = 0; i < qi / vdr; ++i) {
                if constexpr (type == T_IQ4_XS)   // shared-memory q8 blocks: plain loads, not __ldg
                    s += vec_dot_iq4_xs_q8_1<false>(wrow, y + kbx * (qk / QK8_1), kbx, vdr * i);
                else
                    s += vdot<type>(wrow, y + kbx * (qk / QK8_1), kbx, vdr * i);
            }
        }
    } else {
        __trap();   // a type whose blocks are wider than the unit: the launcher refuses it
    }
    return s;
}

// one vdot call's share of a row's dot (the iqs index): the down kernel gives each chunk its own thread,
// as the gate|up kernel's lanes do, and sums the chunk partials in unit_dot's order (see k_moe_down's nu)
template <GgmlType type>
__device__ __forceinline__ float row_chunk(const char* wrow, const block_q8_1* yrow, int b, int i) {
    constexpr int qk = qtraits<type>::qk, vdr = vdr_of<type>();
    const block_q8_1* y = yrow + (size_t) b * (qk / QK8_1);
    if constexpr (type == T_IQ4_XS) return vec_dot_iq4_xs_q8_1<false>(wrow, y, b, vdr * i);
    else return vdot<type>(wrow, y, b, vdr * i);
}

// IQ4_XS: vec_dot_iq4_xs_q8_1 returns d * x before the running sum adds it; inlined into `s += ...` that
// add contracts to an FMA, so the chunk's two factors go to the reduction and it applies the same FMA.
__device__ __forceinline__ void iq4xs_chunk(const char* wrow, const block_q8_1* yrow, int b, int i, float& d, float& x) {
    const int iqs = 4 * i;
    const block_iq4_xs* bq4 = reinterpret_cast<const block_iq4_xs*>(wrow) + b;
    const block_q8_1* y = yrow + (size_t) b * 8;
    int sumi = 0;
    const uint2 q01 = __ldcs(reinterpret_cast<const uint2*>(bq4->qs + iqs * 4));
    const uint2 q23 = __ldcs(reinterpret_cast<const uint2*>(bq4->qs + iqs * 4 + 8));
    const uint32_t qv[4] = {q01.x, q01.y, q23.x, q23.y};
    const int* yqs = reinterpret_cast<const int*>(y[iqs >> 2].qs);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int2 v = get_int_from_table_16((int) qv[j], kvalues_iq4nl);
        sumi = qd_dp4a(v.x, yqs[j + 0], sumi);
        sumi = qd_dp4a(v.y, yqs[j + 4], sumi);
    }
    const uint16_t* sh_p = reinterpret_cast<const uint16_t*>(bq4);
    const uint16_t d_h = __ldcs(sh_p + 0);
    const uint16_t sh = __ldcs(sh_p + 1);
    const uint8_t sl = __ldcs(reinterpret_cast<const uint8_t*>(bq4->scales_l) + (iqs >> 3));
    const int ls = ((sl >> (iqs & 0x04)) & 0x0F) | (((sh >> (iqs >> 1)) & 0x03) << 4);
    const float dy = __low2float(y[iqs >> 2].ds);
    d = __half2float(__ushort_as_half(d_h)) * dy;
    x = (float) (sumi * (ls - 32));
}

#include "moe_w.cuh"

// gate|up: rows [0, 2 * ffs) of each job [0, *njobs)
template <GgmlType TA, int G, int TT>
__global__ void __launch_bounds__(MMVQ_THREADS) k_moe_gu(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                       const block_q8_1* __restrict__ y, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    const int row = blockIdx.x * (MMVQ_THREADS / G) + threadIdx.x / G;
    const bool live = row < w.nrows;
    const int r = live ? row : 0;
    float tmp[TT] = {};
    job_rows<TA, G, TT>(moe_expert(w, jb.w) + (size_t) r * w.row_a, live, w.ncols, jb.n, y, jb.y, w.ncols / 32, tmp);
    job_store<G, TT>(tmp, jb.n, live, row, jb.out, out, w.nrows);
}

// down: one block per (job, rows_per_block rows). The block first has its tokens' h = silu(gate) * up (gu rows
// jb.y[j] of [gate (ffs) | up (ffs)]) as q8_1 in shared memory: made by k_moe_h (PRE) or, for the block-32 types,
// made by the block itself. A unit is one weight block of the type: 32 columns for the block-32 types, 256 for
// Q4_K/IQ4_XS/IQ3_S/IQ3_XXS/IQ2_S (the down experts of a K/IQ set) when a card's FF slice is whole 256-value blocks.
// The Q4_K and IQ4_XS rows are split into their vdot chunks (one a lane, as the gate|up rows' lanes) and a row's
// chunks are summed in unit_dot's order: IQ4_XS by its first lane with shuffles and the FMA chain, Q4_K through
// shared partials; a block covers 2 * DN_THREADS / nu rows.
constexpr int DN_THREADS = 256, DN_U = 32, DN_MAXB = FF_CARD_MAX / 32 > 8 ? FF_CARD_MAX / 32 : 8;   // DN_MAXB: ffs / 32 on any card

// every pair's h for k_moe_down, made once by k_moe_h (each block of a job would otherwise make its own). One MoE runs at
// a time on a card (its window's stream), so one buffer per card
__device__ block_q8_1 g_moe_hq[MAXT * TOPK][DN_MAXB];

// h = silu(gate) * up of pair row e of gu ([gate (ffs) | up (ffs)]) as q8_1, a warp per (pair, 32 columns)
__global__ void k_moe_h(const float* __restrict__ gu, int ffs, int npairs) {
    const int nb = ffs / DN_U, q = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (q >= npairs * nb) return;
    const int e = q / nb, b = q % nb;
    const float* g = gu + (size_t) e * 2 * ffs;
    const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
    const float amax = wmax(fabsf(xi)), sm = wsum(xi);
    const float d = amax / 127.0f;
    block_q8_1& h = g_moe_hq[e][b];
    h.qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
    if (lane == 0) h.ds = make_half2(__float2half(d), __float2half(sm));
}

// Fast Q4_0 down for ffs == 256 (nb = 8 blocks/row): 4 lanes/row (64 rows/block), weights loaded once
// into registers via streaming __ldcs, activation g_moe_hq read via __ldg from L1, zero dn_part SMEM,
// and 2-step warp shuffle reduction across the 4 lanes.
template <int TT>
__global__ void __launch_bounds__(DN_THREADS) k_moe_down_q4_0_4l(
    MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    if (threadIdx.x < (int) (sizeof(Job) / 4))
        reinterpret_cast<int*>(&jb)[threadIdx.x] = reinterpret_cast<const int*>(jobs + ji)[threadIdx.x];
    __syncthreads();
    const int n = jb.n, rpb = DN_THREADS / 4, r = threadIdx.x >> 2, u2 = threadIdx.x & 3;
    const int row = blockIdx.x * rpb + r;
    const bool live = row < w.nrows;
    float dw0 = 0.f, dw1 = 0.f;
    int a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
    if (live) {
        const block_q4_0* bq0 = (const block_q4_0*) (moe_expert(w, jb.w) + (size_t) row * w.row_a) + (u2 * 2);
        const block_q4_0* bq1 = bq0 + 1;
#if FNX_HIP
        dw0 = __half2float(__ldg(&bq0->d));
        dw1 = __half2float(__ldg(&bq1->d));
        const uint16_t* q0 = reinterpret_cast<const uint16_t*>(bq0->qs);
        const uint16_t* q1 = reinterpret_cast<const uint16_t*>(bq1->qs);
        a0 = ((int) __ldg(q0 + 0)) | ((int) __ldg(q0 + 1) << 16);
        a1 = ((int) __ldg(q0 + 2)) | ((int) __ldg(q0 + 3) << 16);
        a2 = ((int) __ldg(q0 + 4)) | ((int) __ldg(q0 + 5) << 16);
        a3 = ((int) __ldg(q0 + 6)) | ((int) __ldg(q0 + 7) << 16);
        b0 = ((int) __ldg(q1 + 0)) | ((int) __ldg(q1 + 1) << 16);
        b1 = ((int) __ldg(q1 + 2)) | ((int) __ldg(q1 + 3) << 16);
        b2 = ((int) __ldg(q1 + 4)) | ((int) __ldg(q1 + 5) << 16);
        b3 = ((int) __ldg(q1 + 6)) | ((int) __ldg(q1 + 7) << 16);
#else
        dw0 = __half2float(__ldcs(&bq0->d));
        dw1 = __half2float(__ldcs(&bq1->d));
        const uint16_t* q0 = reinterpret_cast<const uint16_t*>(bq0->qs);
        const uint16_t* q1 = reinterpret_cast<const uint16_t*>(bq1->qs);
        a0 = ((int) __ldcs(q0 + 0)) | ((int) __ldcs(q0 + 1) << 16);
        a1 = ((int) __ldcs(q0 + 2)) | ((int) __ldcs(q0 + 3) << 16);
        a2 = ((int) __ldcs(q0 + 4)) | ((int) __ldcs(q0 + 5) << 16);
        a3 = ((int) __ldcs(q0 + 6)) | ((int) __ldcs(q0 + 7) << 16);
        b0 = ((int) __ldcs(q1 + 0)) | ((int) __ldcs(q1 + 1) << 16);
        b1 = ((int) __ldcs(q1 + 2)) | ((int) __ldcs(q1 + 3) << 16);
        b2 = ((int) __ldcs(q1 + 4)) | ((int) __ldcs(q1 + 5) << 16);
        b3 = ((int) __ldcs(q1 + 6)) | ((int) __ldcs(q1 + 7) << 16);
#endif
    }
#pragma unroll
    for (int j = 0; j < TT; ++j) {
        if (j >= n) break;
        const block_q8_1* hy0 = &g_moe_hq[jb.y[j]][u2 * 2];
        const block_q8_1* hy1 = hy0 + 1;
        const int* yq0 = reinterpret_cast<const int*>(hy0->qs);
        const int* yq1 = reinterpret_cast<const int*>(hy1->qs);
        int s0 = qd_dp4a((a0 >> 0) & 0x0F0F0F0F, __ldg(yq0 + 0), 0);
        s0 = qd_dp4a((a0 >> 4) & 0x0F0F0F0F, __ldg(yq0 + 4), s0);
        s0 = qd_dp4a((a1 >> 0) & 0x0F0F0F0F, __ldg(yq0 + 1), s0);
        s0 = qd_dp4a((a1 >> 4) & 0x0F0F0F0F, __ldg(yq0 + 5), s0);
        s0 = qd_dp4a((a2 >> 0) & 0x0F0F0F0F, __ldg(yq0 + 2), s0);
        s0 = qd_dp4a((a2 >> 4) & 0x0F0F0F0F, __ldg(yq0 + 6), s0);
        s0 = qd_dp4a((a3 >> 0) & 0x0F0F0F0F, __ldg(yq0 + 3), s0);
        s0 = qd_dp4a((a3 >> 4) & 0x0F0F0F0F, __ldg(yq0 + 7), s0);
        const float2 ds0 = __half22float2(__ldg(&hy0->ds));

        int s1 = qd_dp4a((b0 >> 0) & 0x0F0F0F0F, __ldg(yq1 + 0), 0);
        s1 = qd_dp4a((b0 >> 4) & 0x0F0F0F0F, __ldg(yq1 + 4), s1);
        s1 = qd_dp4a((b1 >> 0) & 0x0F0F0F0F, __ldg(yq1 + 1), s1);
        s1 = qd_dp4a((b1 >> 4) & 0x0F0F0F0F, __ldg(yq1 + 5), s1);
        s1 = qd_dp4a((b2 >> 0) & 0x0F0F0F0F, __ldg(yq1 + 2), s1);
        s1 = qd_dp4a((b2 >> 4) & 0x0F0F0F0F, __ldg(yq1 + 6), s1);
        s1 = qd_dp4a((b3 >> 0) & 0x0F0F0F0F, __ldg(yq1 + 3), s1);
        s1 = qd_dp4a((b3 >> 4) & 0x0F0F0F0F, __ldg(yq1 + 7), s1);
        const float2 ds1 = __half22float2(__ldg(&hy1->ds));

        float val = dw0 * ((float) s0 * ds0.x - 8.0f * ds0.y) + dw1 * ((float) s1 * ds1.x - 8.0f * ds1.y);
        val += __shfl_xor_sync(0xffffffffu, val, 2);
        val += __shfl_xor_sync(0xffffffffu, val, 1);
        if (live && u2 == 0) out[(size_t) jb.out[j] * w.nrows + row] = val;
    }
}

// Fast IQ4_NL down for ffs == 256 (nb = 8 blocks/row): 4 lanes/row (64 rows/block), weights loaded once
// into registers via streaming __ldcs and unpacked with get_int_from_table_16, activation g_moe_hq read
// via __ldg from L1, zero dn_part SMEM, and 2-step warp shuffle reduction across the 4 lanes.
template <int TT>
__global__ void __launch_bounds__(DN_THREADS) k_moe_down_iq4_nl_4l(
    MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    if (threadIdx.x < (int) (sizeof(Job) / 4))
        reinterpret_cast<int*>(&jb)[threadIdx.x] = reinterpret_cast<const int*>(jobs + ji)[threadIdx.x];
    __syncthreads();
    const int n = jb.n, rpb = DN_THREADS / 4, r = threadIdx.x >> 2, u2 = threadIdx.x & 3;
    const int row = blockIdx.x * rpb + r;
    const bool live = row < w.nrows;
    float dw0 = 0.f, dw1 = 0.f;
    int a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
    if (live) {
        const block_iq4_nl* bq0 = (const block_iq4_nl*) (moe_expert(w, jb.w) + (size_t) row * w.row_a) + (u2 * 2);
        const block_iq4_nl* bq1 = bq0 + 1;
#if FNX_HIP
        dw0 = __half2float(__ldg(&bq0->d));
        dw1 = __half2float(__ldg(&bq1->d));
        const uint16_t* q0 = reinterpret_cast<const uint16_t*>(bq0->qs);
        const uint16_t* q1 = reinterpret_cast<const uint16_t*>(bq1->qs);
        a0 = ((int) __ldg(q0 + 0)) | ((int) __ldg(q0 + 1) << 16);
        a1 = ((int) __ldg(q0 + 2)) | ((int) __ldg(q0 + 3) << 16);
        a2 = ((int) __ldg(q0 + 4)) | ((int) __ldg(q0 + 5) << 16);
        a3 = ((int) __ldg(q0 + 6)) | ((int) __ldg(q0 + 7) << 16);
        b0 = ((int) __ldg(q1 + 0)) | ((int) __ldg(q1 + 1) << 16);
        b1 = ((int) __ldg(q1 + 2)) | ((int) __ldg(q1 + 3) << 16);
        b2 = ((int) __ldg(q1 + 4)) | ((int) __ldg(q1 + 5) << 16);
        b3 = ((int) __ldg(q1 + 6)) | ((int) __ldg(q1 + 7) << 16);
#else
        dw0 = __half2float(__ldcs(&bq0->d));
        dw1 = __half2float(__ldcs(&bq1->d));
        const uint16_t* q0 = reinterpret_cast<const uint16_t*>(bq0->qs);
        const uint16_t* q1 = reinterpret_cast<const uint16_t*>(bq1->qs);
        a0 = ((int) __ldcs(q0 + 0)) | ((int) __ldcs(q0 + 1) << 16);
        a1 = ((int) __ldcs(q0 + 2)) | ((int) __ldcs(q0 + 3) << 16);
        a2 = ((int) __ldcs(q0 + 4)) | ((int) __ldcs(q0 + 5) << 16);
        a3 = ((int) __ldcs(q0 + 6)) | ((int) __ldcs(q0 + 7) << 16);
        b0 = ((int) __ldcs(q1 + 0)) | ((int) __ldcs(q1 + 1) << 16);
        b1 = ((int) __ldcs(q1 + 2)) | ((int) __ldcs(q1 + 3) << 16);
        b2 = ((int) __ldcs(q1 + 4)) | ((int) __ldcs(q1 + 5) << 16);
        b3 = ((int) __ldcs(q1 + 6)) | ((int) __ldcs(q1 + 7) << 16);
#endif
    }
    const int8_t* lut = reinterpret_cast<const int8_t*>(kvalues_iq4nl);
    const int2 p00 = get_int_from_table_16(a0, lut), p01 = get_int_from_table_16(a1, lut);
    const int2 p02 = get_int_from_table_16(a2, lut), p03 = get_int_from_table_16(a3, lut);
    const int2 p10 = get_int_from_table_16(b0, lut), p11 = get_int_from_table_16(b1, lut);
    const int2 p12 = get_int_from_table_16(b2, lut), p13 = get_int_from_table_16(b3, lut);
#pragma unroll
    for (int j = 0; j < TT; ++j) {
        if (j >= n) break;
        const block_q8_1* hy0 = &g_moe_hq[jb.y[j]][u2 * 2];
        const block_q8_1* hy1 = hy0 + 1;
        const int* yq0 = reinterpret_cast<const int*>(hy0->qs);
        const int* yq1 = reinterpret_cast<const int*>(hy1->qs);
        int s0 = qd_dp4a(p00.x, __ldg(yq0 + 0), 0);
        s0 = qd_dp4a(p00.y, __ldg(yq0 + 4), s0);
        s0 = qd_dp4a(p01.x, __ldg(yq0 + 1), s0);
        s0 = qd_dp4a(p01.y, __ldg(yq0 + 5), s0);
        s0 = qd_dp4a(p02.x, __ldg(yq0 + 2), s0);
        s0 = qd_dp4a(p02.y, __ldg(yq0 + 6), s0);
        s0 = qd_dp4a(p03.x, __ldg(yq0 + 3), s0);
        s0 = qd_dp4a(p03.y, __ldg(yq0 + 7), s0);
        const float d80 = __low2float(__ldg(&hy0->ds));

        int s1 = qd_dp4a(p10.x, __ldg(yq1 + 0), 0);
        s1 = qd_dp4a(p10.y, __ldg(yq1 + 4), s1);
        s1 = qd_dp4a(p11.x, __ldg(yq1 + 1), s1);
        s1 = qd_dp4a(p11.y, __ldg(yq1 + 5), s1);
        s1 = qd_dp4a(p12.x, __ldg(yq1 + 2), s1);
        s1 = qd_dp4a(p12.y, __ldg(yq1 + 6), s1);
        s1 = qd_dp4a(p13.x, __ldg(yq1 + 3), s1);
        s1 = qd_dp4a(p13.y, __ldg(yq1 + 7), s1);
        const float d81 = __low2float(__ldg(&hy1->ds));

        float val = (dw0 * d80) * (float) s0 + (dw1 * d81) * (float) s1;
        val += __shfl_xor_sync(0xffffffffu, val, 2);
        val += __shfl_xor_sync(0xffffffffu, val, 1);
        if (live && u2 == 0) out[(size_t) jb.out[j] * w.nrows + row] = val;
    }
}

// PRE: the pairs' h made by k_moe_h (Q4_K always: its 128 blocks a job at R=1 made the extra launch save more than it
// cost; other types past 8 rows: kbench 16 rows 82.9 -> 70.7 us; else each block makes its own). R: rows a thread takes;
// two rows halve the blocks (and, where the block makes its own h, the h work).
template <GgmlType TA, bool PRE, int R = 1>
__global__ void __launch_bounds__(DN_THREADS) k_moe_down(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                        const float* __restrict__ gu, float* __restrict__ out, int trows) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    __shared__ block_q8_1 hq[MAXT][DN_MAXB];
    extern __shared__ float dn_part[];   // [the window's T][DN_THREADS * R] (launched with that much): MAXT's would halve the
    float(*part)[DN_THREADS * R] = reinterpret_cast<float(*)[DN_THREADS * R]>(dn_part);   // blocks an SM holds
    float(*part2)[DN_THREADS * R] = reinterpret_cast<float(*)[DN_THREADS * R]>(dn_part + (size_t) trows * DN_THREADS * R);   // IQ4_XS: the chunk's FMA factors
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    constexpr int U = qtraits<TA>::qk;   // columns per weight block
    constexpr int PB = qtraits<TA>::qi / vdr_of<TA>();   // the block's vdot calls (unit_dot's i loop), one per lane
    constexpr bool CHUNK = TA == T_IQ4_XS || TA == T_Q4_K;
    static_assert(!CHUNK || U % PB == 0, "chunk width");
    const int ffs = w.ncols, nq = ffs / DN_U, nu = CHUNK ? (ffs / U) * PB : ffs / U, n = jb.n;
    if constexpr (PRE) {
        static_assert(sizeof(block_q8_1) == 36, "a q8_1 block is 9 words");
        for (int q = threadIdx.x; q < n * nq * 9; q += DN_THREADS) {
            const int jb9 = q / 9, j = jb9 / nq, b = jb9 % nq;
            reinterpret_cast<int*>(&hq[j][b])[q % 9] = reinterpret_cast<const int*>(&g_moe_hq[jb.y[j]][b])[q % 9];
        }
    } else {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        for (int q = warp; q < n * nq; q += DN_THREADS / 32) {
            const int j = q / nq, b = q % nq;
            const float* g = gu + (size_t) jb.y[j] * 2 * ffs;
            const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
            const float amax = wmax(fabsf(xi)), sm = wsum(xi);
            const float d = amax / 127.0f;
            hq[j][b].qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
            if (lane == 0) hq[j][b].ds = make_half2(__float2half(d), __float2half(sm));
        }
    }
    __syncthreads();
    static_assert(R == 1 || CHUNK, "a second row only for the chunked types");
    const int tpr = DN_THREADS / nu, r = threadIdx.x / nu, u = threadIdx.x % nu;
    const int rpb = tpr * R;
    if constexpr (CHUNK && TA == T_IQ4_XS) {
        // a row's chunks sit in nu consecutive lanes of one warp: its first lane sums them in chunk order (the order
        // and FMA chain unit_dot used) with shuffles and writes the row; no partials in shared memory
        const int lane = threadIdx.x & 31, base = lane & ~(nu - 1);
        for (int tt = 0; tt < R; ++tt) {
            const int row = blockIdx.x * rpb + tt * tpr + r;
            const bool ok = row < w.nrows;
            const char* wr = moe_expert(w, jb.w) + (size_t) (ok ? row : 0) * w.row_a;
            for (int j = 0; j < n; ++j) {
                float d, x;
                iq4xs_chunk(wr, hq[j], u / PB, u % PB, d, x);
                float s = __fmaf_rn(d, x, 0.0f);
                for (int i = 1; i < nu; ++i) {
                    const float di = __shfl_sync(0xffffffffu, d, base + i);
                    const float xi = __shfl_sync(0xffffffffu, x, base + i);
                    s = __fmaf_rn(di, xi, s);
                }
                if (u == 0 && ok) out[(size_t) jb.out[j] * w.nrows + row] = s;
            }
        }
    } else if constexpr (CHUNK) {
        for (int tt = 0; tt < R; ++tt) {
            const int row = blockIdx.x * rpb + tt * tpr + r;
            if (row >= w.nrows) continue;
            const char* wr = moe_expert(w, jb.w) + (size_t) row * w.row_a;
            const int pidx = tt * DN_THREADS + threadIdx.x;
            for (int j = 0; j < n; ++j) part[j][pidx] = row_chunk<TA>(wr, hq[j], u / PB, u % PB);
        }
        __syncthreads();
        for (int e = threadIdx.x; e < n * rpb; e += DN_THREADS) {
            const int j = e / rpb, rr = e % rpb, orow = blockIdx.x * rpb + rr;
            if (orow >= w.nrows) continue;
            float s = 0.f;
            for (int k = 0; k < nu; ++k) s += part[j][rr * nu + k];
            out[(size_t) jb.out[j] * w.nrows + orow] = s;
        }
    } else {
        const int row = blockIdx.x * rpb + r;
        if (row < w.nrows) {
            const char* wr = moe_expert(w, jb.w) + (size_t) row * w.row_a;
            for (int j = 0; j < n; ++j) part[j][threadIdx.x] = unit_dot<TA, U>(wr, u, hq[j]);
        }
        __syncthreads();
        for (int e = threadIdx.x; e < n * rpb; e += DN_THREADS) {
            const int j = e / rpb, rr = e % rpb, orow = blockIdx.x * rpb + rr;
            if (orow >= w.nrows) continue;
            float s = 0.f;
            for (int k = 0; k < nu; ++k) s += part[j][rr * nu + k];
            out[(size_t) jb.out[j] * w.nrows + orow] = s;
        }
    }
}

template <GgmlType type> constexpr int per_block_of() { return qtraits<type>::qi / vdr_of<type>(); }
template <GgmlType type> constexpr bool unit_ok(int U) { return U % qtraits<type>::qk == 0; }

// lanes per row: enough to keep every block of a row busy (as mmvq picks them)
template <GgmlType TA> int moe_g(int ncols) {
    constexpr int pa = per_block_of<TA>();
    const int lanes = (ncols / qtraits<TA>::qk) * pa;
    int G = pa;
    while (G < lanes && G < 32) G *= 2;
    return G;
}

// k_moe_gu for BigJobs: the job's pairs MAXT at a time through the row
template <GgmlType TA, int G>
__global__ void __launch_bounds__(MMVQ_THREADS) k_moe_gu_big(MoeW w, const BigJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                           const block_q8_1* __restrict__ y, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ BigJob jb;
    load_bigjob(jb, jobs + ji);
    const int row = blockIdx.x * (MMVQ_THREADS / G) + threadIdx.x / G;
    const bool live = row < w.nrows;
    const int r = live ? row : 0;
#pragma unroll 1
    for (int b0 = 0; b0 < jb.n; b0 += MAXT) {
        const int nb = min(MAXT, jb.n - b0);
        float tmp[MAXT] = {};
        job_rows<TA, G, MAXT>(moe_expert(w, jb.w) + (size_t) r * w.row_a, live, w.ncols, nb, y, jb.y + b0, w.ncols / 32, tmp);
        job_store<G>(tmp, nb, live, row, jb.out + b0, out, w.nrows);
    }
}

// k_moe_down for BigJobs: per MAXT pairs, their h into shared memory, the dots, the sums
template <GgmlType TA>
__global__ void __launch_bounds__(DN_THREADS) k_moe_down_big(MoeW w, const BigJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                            const float* __restrict__ gu, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ BigJob jb;
    __shared__ block_q8_1 hq[MAXT][DN_MAXB];
    __shared__ float part[MAXT][DN_THREADS];
    load_bigjob(jb, jobs + ji);
    constexpr int U = qtraits<TA>::qk;
    const int ffs = w.ncols, nq = ffs / DN_U, nu = ffs / U, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rpb = DN_THREADS / nu, r = threadIdx.x / nu, u = threadIdx.x % nu;
    const int row = blockIdx.x * rpb + r;
    const bool live = r < rpb && row < w.nrows;
    const char* wr = moe_expert(w, jb.w) + (size_t) (live ? row : 0) * w.row_a;
#pragma unroll 1
    for (int b0 = 0; b0 < jb.n; b0 += MAXT) {
        const int n = min(MAXT, jb.n - b0);
        for (int q = warp; q < n * nq; q += DN_THREADS / 32) {
            const int j = q / nq, b = q % nq;
            const float* g = gu + (size_t) jb.y[b0 + j] * 2 * ffs;
            const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
            const float amax = wmax(fabsf(xi)), sm = wsum(xi);
            const float d = amax / 127.0f;
            hq[j][b].qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
            if (lane == 0) hq[j][b].ds = make_half2(__float2half(d), __float2half(sm));
        }
        __syncthreads();
        if (live)
            for (int j = 0; j < n; ++j) part[j][threadIdx.x] = unit_dot<TA, U>(wr, u, hq[j]);
        __syncthreads();
        for (int e = threadIdx.x; e < n * rpb; e += DN_THREADS) {
            const int j = e / rpb, rr = e % rpb, orow = blockIdx.x * rpb + rr;
            if (orow >= w.nrows) continue;
            float s = 0.f;
            for (int k = 0; k < nu; ++k) s += part[j][rr * nu + k];
            out[(size_t) jb.out[b0 + j] * w.nrows + orow] = s;
        }
        __syncthreads();
    }
}

template <GgmlType TA>
void moe_launch_big(bool down, const MoeW& w, const BigJob* jobs, const int* njobs, int njobs_cap, const void* in, float* out,
                    cudaStream_t s) {
    if (down) {
        constexpr int U = qtraits<TA>::qk;
        if (w.ncols % U || w.ncols % DN_U || w.ncols / DN_U > DN_MAXB)
            throw std::runtime_error("moe_down: shape or type does not fit the units");
        const int rpb = DN_THREADS / (w.ncols / U);
        k_moe_down_big<TA><<<dim3((w.nrows + rpb - 1) / rpb, njobs_cap), DN_THREADS, 0, s>>>(w, jobs, njobs, (const float*) in, out);
        return;
    }
    const int G = moe_g<TA>(w.ncols);
#define FNX_MB(g)                                                                                                        \
    {                                                                                                                    \
        const dim3 grid((w.nrows + MMVQ_THREADS / g - 1) / (MMVQ_THREADS / g), njobs_cap);                              \
        k_moe_gu_big<TA, g><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, (const block_q8_1*) in, out);                 \
        return;                                                                                                          \
    }
    if constexpr (per_block_of<TA>() <= 4) { if (G == 4) FNX_MB(4) }
    if constexpr (per_block_of<TA>() <= 8) { if (G == 8) FNX_MB(8) }
    if constexpr (per_block_of<TA>() <= 16) { if (G == 16) FNX_MB(16) }
    FNX_MB(32)
#undef FNX_MB
}

// the gate|up kernel for a window of T rows (a job holds at most T)
template <GgmlType TA, int G>
void gu_launch(int T, dim3 grid, cudaStream_t s, const MoeW& w, const Job* jobs, const int* njobs, const block_q8_1* y, float* out) {
    switch (T) {
        case 1: k_moe_gu<TA, G, 1><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 2: k_moe_gu<TA, G, 2><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 3: k_moe_gu<TA, G, 3><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 4: k_moe_gu<TA, G, 4><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 5: k_moe_gu<TA, G, 5><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 6: k_moe_gu<TA, G, 6><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 7: k_moe_gu<TA, G, 7><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 8: k_moe_gu<TA, G, 8><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 9: k_moe_gu<TA, G, 9><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 10: k_moe_gu<TA, G, 10><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 11: k_moe_gu<TA, G, 11><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 12: k_moe_gu<TA, G, 12><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 13: k_moe_gu<TA, G, 13><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 14: k_moe_gu<TA, G, 14><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 15: k_moe_gu<TA, G, 15><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 16: k_moe_gu<TA, G, 16><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        default: throw std::runtime_error("moe gate|up: T out of range");
    }
}

// gate|up with the shared expert's swiglu and down as extra rows of blocks (the other expert types' version of k_moe_gu_q4k's sd rows): 256-thread blocks (the shared
// expert's q8s blocks are Q8S_THREADS wide), G lanes a row as k_moe_gu has them, so every row sums its terms in the same order and the answers are the same bits
template <GgmlType TA, int G, int TT>
__global__ void __launch_bounds__(Q8S_THREADS) k_moe_gu_sd(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                         const block_q8_1* __restrict__ y, float* __restrict__ out, const ShexpDown sd, int sd_rows) {
    if ((int) blockIdx.y < sd_rows) {
        shexp_down_blocks<TT>(sd, blockIdx.y * gridDim.x + blockIdx.x, sd_rows * gridDim.x);
        return;
    }
    const int ji = blockIdx.y - sd_rows;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    const int row = blockIdx.x * (Q8S_THREADS / G) + threadIdx.x / G;
    const bool live = row < w.nrows;
    const int r = live ? row : 0;
    float tmp[TT] = {};
    job_rows<TA, G, TT>(moe_expert(w, jb.w) + (size_t) r * w.row_a, live, w.ncols, jb.n, y, jb.y, w.ncols / 32, tmp);
    job_store<G, TT>(tmp, jb.n, live, row, jb.out, out, w.nrows);
}

template <GgmlType TA>
void gu_sd_launch(int T, const MoeW& w, const Job* jobs, const int* njobs, int njobs_max, const block_q8_1* y, float* out, cudaStream_t s, const ShexpDown& sd) {
    if (moe_g<TA>(w.ncols) != 32) throw std::runtime_error("moe gate|up: only 32 lanes a row are compiled (rows of N columns)");
    const int gx = (w.nrows + Q8S_THREADS / 32 - 1) / (Q8S_THREADS / 32), sd_blocks = (sd.rows + Q8S_SHROWS - 1) / Q8S_SHROWS;
    const int sd_rows = sd.rows ? (sd_blocks + gx - 1) / gx : 0;
    const dim3 grid(gx, njobs_max + sd_rows);
#define FNX_GS(t) case t: k_moe_gu_sd<TA, 32, t><<<grid, Q8S_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows); break;
    switch (T) {
        FNX_GS(1) FNX_GS(2) FNX_GS(3) FNX_GS(4) FNX_GS(5) FNX_GS(6) FNX_GS(7) FNX_GS(8)
        FNX_GS(9) FNX_GS(10) FNX_GS(11) FNX_GS(12) FNX_GS(13) FNX_GS(14) FNX_GS(15) FNX_GS(16)
        default: throw std::runtime_error("moe gate|up (shared expert): T out of range");
    }
#undef FNX_GS
}

template <GgmlType TA>
void moe_launch(bool down, const MoeW& w, const Job* jobs, const int* njobs, int njobs_max, const void* in, float* out,
                cudaStream_t s, int T) {
    if (down) {
        constexpr int U = qtraits<TA>::qk;
        if (w.ncols % U || w.ncols % DN_U || w.ncols / DN_U > DN_MAXB)
            throw std::runtime_error("moe_down: shape or type does not fit the units");
        constexpr int PB = qtraits<TA>::qi / vdr_of<TA>();
        constexpr bool CHUNK = TA == T_IQ4_XS || TA == T_Q4_K;
        const int nu = CHUNK ? (w.ncols / U) * PB : w.ncols / U;
        if (nu <= 0 || DN_THREADS % nu) throw std::runtime_error("moe_down: the row's dot does not split over the block's threads");
        const int tpr = DN_THREADS / nu, nh = njobs_max * (w.ncols / DN_U);   // njobs_max: the window's pairs
        if constexpr (TA == T_Q4_0 || TA == T_IQ4_NL) {
            if (w.ncols == 256) {
                if (njobs_max > MAXT * TOPK) throw std::runtime_error("moe_down: more pairs than g_moe_hq holds");
                k_moe_h<<<(nh + 7) / 8, 256, 0, s>>>((const float*) in, w.ncols, njobs_max);
                const dim3 grid4((w.nrows + DN_THREADS / 4 - 1) / (DN_THREADS / 4), njobs_max);
                if constexpr (TA == T_Q4_0) {
                    if (T <= 4) k_moe_down_q4_0_4l<4><<<grid4, DN_THREADS, 0, s>>>(w, jobs, njobs, out);
                    else if (T <= 8) k_moe_down_q4_0_4l<8><<<grid4, DN_THREADS, 0, s>>>(w, jobs, njobs, out);
                    else k_moe_down_q4_0_4l<16><<<grid4, DN_THREADS, 0, s>>>(w, jobs, njobs, out);
                } else {
                    if (T <= 4) k_moe_down_iq4_nl_4l<4><<<grid4, DN_THREADS, 0, s>>>(w, jobs, njobs, out);
                    else if (T <= 8) k_moe_down_iq4_nl_4l<8><<<grid4, DN_THREADS, 0, s>>>(w, jobs, njobs, out);
                    else k_moe_down_iq4_nl_4l<16><<<grid4, DN_THREADS, 0, s>>>(w, jobs, njobs, out);
                }
                return;
            }
        }
        const bool pre = T > 8 || TA == T_Q4_K;
        if (pre) {
            if (njobs_max > MAXT * TOPK) throw std::runtime_error("moe_down: more pairs than g_moe_hq holds");
            k_moe_h<<<(nh + 7) / 8, 256, 0, s>>>((const float*) in, w.ncols, njobs_max);
        }
        if constexpr (TA == T_IQ4_XS || TA == T_Q4_K) {
            const int rpb = tpr * 2;
            const dim3 grid((w.nrows + rpb - 1) / rpb, njobs_max);
            const size_t smem = (TA == T_Q4_K) ? sizeof(float) * T * DN_THREADS * 2 : 0;
            if (pre) k_moe_down<TA, true, 2><<<grid, DN_THREADS, smem, s>>>(w, jobs, njobs, (const float*) in, out, T);
            else k_moe_down<TA, false, 2><<<grid, DN_THREADS, smem, s>>>(w, jobs, njobs, (const float*) in, out, T);
            return;
        }
        const int rpb = tpr;
        const dim3 grid((w.nrows + rpb - 1) / rpb, njobs_max);
        const size_t smem = sizeof(float) * T * DN_THREADS;
        if (pre) k_moe_down<TA, true, 1><<<grid, DN_THREADS, smem, s>>>(w, jobs, njobs, (const float*) in, out, T);
        else k_moe_down<TA, false, 1><<<grid, DN_THREADS, smem, s>>>(w, jobs, njobs, (const float*) in, out, T);
        return;
    }
    // gate|up rows have N columns, where every type's lanes per row come to 32: only that variant is compiled (the
    // others, never used, were 192 of the file's kernels). Q4_K's gate|up has a kernel of its own (moe_q4k.cuh)
    if constexpr (TA == T_Q4_K) {
        throw std::runtime_error("moe gate|up: Q4_K runs gu_q4k_launch");
    } else {
        if (moe_g<TA>(w.ncols) != 32) throw std::runtime_error("moe gate|up: only 32 lanes a row are compiled (rows of N columns)");
        const dim3 grid((w.nrows + MMVQ_THREADS / 32 - 1) / (MMVQ_THREADS / 32), njobs_max);
        gu_launch<TA, 32>(T, grid, s, w, jobs, njobs, (const block_q8_1*) in, out);
    }
}


}  // namespace
