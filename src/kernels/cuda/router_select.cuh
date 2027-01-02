// Included inside router.cu's private namespace.
#pragma once

__device__ __forceinline__ float sqrt_softplus(float x) {
    const float sp = x > 20.f ? x : logf(1.f + expf(x));
    return sqrtf(sp);
}

__device__ __forceinline__ float score(float x, int gate) {
    return gate == 0 ? sqrt_softplus(x) : gate == 1 ? 1.f / (1.f + expf(-x)) : x;
}

// Shared memory of one token's selection.
struct SelectScratch {
    float wmax[kMaxExpert / 32];   // each warp's largest biased score
    float lb[kMaxExpert];          // the candidates' biased scores and experts, in no particular order
    int le[kMaxExpert];
    float thr;
    int n;
    float sel[16];
};

// Stage: one token, one thread per expert. An expert's rank counts the experts ahead of it (higher biased score, or
// equal and a lower index); ranks below k are the selection, in rank order. The k-th largest warp maximum bounds the
// k-th score from below (k distinct experts reach it), so only experts at or above it can rank below k, and they are
// ranked among themselves.
// kPrior (--route-prior): the experts `held` holds gain `prior` on the score the rank is taken from; their weights stay s.
template <bool kPrior, bool kSigmoid10 = false, bool kAheadMeanGate = false>
__device__ void router_select_token(const float* __restrict__ logits, const float* __restrict__ bias, int n_expert,
                                    int k, float scale, int gate, int32_t* __restrict__ ids, float* __restrict__ weights,
                                    SelectScratch& sh, const ResidentTabs& held, float prior, int k_emit = 0) {
    if constexpr (kSigmoid10) {
        n_expert = 512;
        k = 10;
        gate = (int) RouterGate::Sigmoid;
    }
    // the block is whole warps (blockDim.x = n_expert rounded up to 32); the threads past n_expert are padding that scores
    // -inf, is never read from the logits or the bias, and ranks behind every real expert
    const int e = threadIdx.x, lane = e & 31, warp = e >> 5, nw = kSigmoid10 ? 16 : (blockDim.x >> 5);
    float s = 0.f, b = -INFINITY;
    if (kSigmoid10 || e < n_expert) {
        s = score(logits[e], gate);
        b = bias ? s + bias[e] : s;
        if (kPrior && held.held(e)) b += prior;
        if (isnan(b)) { b = -INFINITY; s = 0.f; }
    }
    float m = b;
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) sh.wmax[warp] = m;
    if (e == 0) sh.n = 0;
    __syncthreads();
    // Every lane still has its warp maximum. Rank it against all other warps in one vote.
    static_assert(kMaxExpert / 32 <= 32);
    if (nw >= k) {
        const float v = lane < nw ? sh.wmax[lane] : -INFINITY;
        const unsigned ahead = __ballot_sync(0xffffffffu, v > m || (v == m && lane < warp));
        if (lane == 0 && __popc(ahead) == k - 1) sh.thr = m;
    }
    __syncthreads();
    const bool cand = nw < k || b >= sh.thr;
    if (nw < k) {
        sh.lb[e] = b;
        sh.le[e] = e;
        if (e == 0) sh.n = blockDim.x;
    } else if (cand) {
        const int i = atomicAdd(&sh.n, 1);
        sh.lb[i] = b;
        sh.le[i] = e;
    }
    if constexpr (kSigmoid10) {
        __shared__ float unbiased[512];
        if (cand) unbiased[e] = s;
        __syncthreads();
        for (int i = warp; i < sh.n; i += 16) {
            const float v = sh.lb[i];
            const int id = sh.le[i];
            int rank = 0;
            for (int base = 0; base < sh.n; base += 32) {
                const int j = base + lane;
                const bool ahead = j < sh.n && (sh.lb[j] > v || (sh.lb[j] == v && sh.le[j] < id));
                rank += __popc(__ballot_sync(0xffffffffu, ahead));
                if (rank >= k) break;
            }
            if (rank < k && lane == 0) {
                sh.sel[rank] = unbiased[id];
                ids[rank] = id;
            }
        }
        __syncthreads();
        if (weights && e < k) {
            float sum = 0.f;
#pragma unroll
            for (int r = 0; r < 10; ++r) sum += sh.sel[r];
            weights[e] = sh.sel[e] / (sum + 1e-20f) * scale;
        }
        return;
    }
    __shared__ float a_sum[kMaxExpert / 32];
    __shared__ float a_sq[kMaxExpert / 32];
    __shared__ int a_cnt[kMaxExpert / 32];
    const bool fin = kAheadMeanGate && (e < n_expert) && isfinite(b);
    if constexpr (kAheadMeanGate) {
        float vs = fin ? b : 0.f;
        int vc = fin ? 1 : 0;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            vs += __shfl_xor_sync(0xffffffffu, vs, o);
            vc += __shfl_xor_sync(0xffffffffu, vc, o);
        }
        if (lane == 0) {
            a_sum[warp] = vs;
            a_cnt[warp] = vc;
        }
    }
    __syncthreads();
    int tot_cnt = 0;
    float mu = 0.f;
    if constexpr (kAheadMeanGate) {
        float tot_sum = 0.f;
        for (int w = 0; w < nw; ++w) {
            tot_sum += a_sum[w];
            tot_cnt += a_cnt[w];
        }
        mu = tot_cnt > 0 ? tot_sum / (float) tot_cnt : 0.f;
        const float d = fin ? (b - mu) : 0.f;
        float vq = d * d;
#pragma unroll
        for (int o = 16; o; o >>= 1) vq += __shfl_xor_sync(0xffffffffu, vq, o);
        if (lane == 0) a_sq[warp] = vq;
    }
    int my_rank = k;
    if (cand) {
        int rank = 0;
        for (int j = 0; j < sh.n; ++j) rank += (sh.lb[j] > b) | ((sh.lb[j] == b) & (sh.le[j] < e));
        if (rank < k) {
            if constexpr (kAheadMeanGate) {
                sh.sel[rank] = b;
                my_rank = rank;
            } else {
                sh.sel[rank] = s;
                ids[rank] = e;
            }
        }
    }
    __syncthreads();
    if constexpr (kAheadMeanGate) {
        if (my_rank < k_emit) {
            float tot_sq = 0.f;
            for (int w = 0; w < nw; ++w) tot_sq += a_sq[w];
            const float sigma = tot_cnt >= 2 ? sqrtf(tot_sq / (float) tot_cnt) : 0.f;
            bool keep = false;
            if (k == 1) {
                keep = isfinite(sh.sel[0]) &&
                       (n_expert == 1 || (tot_cnt >= 2 && sigma > 0.f && (sh.sel[0] - mu) >= kRouterAheadSpanSigma * sigma));
            } else {
                const float b_hi = sh.sel[0], b_lo = sh.sel[k - 1];
                if (isfinite(b_hi) && isfinite(b_lo) && b_hi > b_lo && tot_cnt >= 2 && sigma > 0.f) {
                    const float span = b_hi - b_lo;
                    if (span >= kRouterAheadSpanSigma * sigma) {
                        float sum = 0.f;
                        for (int r = 0; r < k; ++r) sum += sh.sel[r] - b_lo;
                        const float margin = sh.sel[my_rank] - b_lo;
                        keep = (margin * (float) k >= sum) && (margin >= kRouterAheadMarginSigma * sigma);
                    }
                }
            }
            ids[my_rank] = keep ? e : -1;
        }
        return;
    }
    // A lane per selected rank. Every lane folds the same scores in rank order.
    if (!weights || e >= k) return;
    if (gate == 2) {   // softmax over the chosen logits, the largest first
        float sum = 0.f;
        for (int r = 0; r < k; ++r) sum += expf(sh.sel[r] - sh.sel[0]);
        weights[e] = expf(sh.sel[e] - sh.sel[0]) / sum * scale;
    } else {
        float sum = 0.f;
        for (int r = 0; r < k; ++r) sum += sh.sel[r];
        if (isfinite(sum)) {
            const float denom = sum + 1e-20f;
            weights[e] = sh.sel[e] / denom * scale;
        } else {
            int n_inf = 0;
            for (int r = 0; r < k; ++r) n_inf += isinf(sh.sel[r]);
            if (n_inf > 0) {
                const float w_inf = scale / (float) n_inf;
                weights[e] = isinf(sh.sel[e]) ? w_inf : 0.f;
            } else {
                double dsum = 0.0;
                for (int r = 0; r < k; ++r) dsum += (double) sh.sel[r];
                const double denom = dsum + 1e-20;
                weights[e] = (float) ((double) sh.sel[e] / denom) * scale;
            }
        }
    }
}

// Selection and latent projection read the same residual but do not depend on each other: blocks [0, nt) are the
// 512-way top-10 choice of one token each (router_select_kernel<false, true>'s bits), the rest project R latent rows a
// half-block (two independent 256-lane tiles a block) in native_bf16.cu's 3072-input column order (bf16_gemv_fp32_mmvf's
// bits). That file builds with --use_fast_math, so every multiply-add and sum here is the explicit FTZ instruction.
// Only the immutable latent weights are read before the wait. No early launch_dependents: a dependent starts when the
// whole grid has finished, so it never sees a partial choice or projection.
__device__ __forceinline__ float route_sum(float a, float b) {
    float v;
    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(v) : "f"(a), "f"(b));
    return v;
}

__device__ __forceinline__ float route_mac(float a, float b, float c) {
    float v;
    asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(v) : "f"(a), "f"(b), "f"(c));
    return v;
}

template <int NT, int R, int Tiles>
__global__ void __launch_bounds__(512, 2)
router_latent_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int nt, float scale,
                     int32_t* __restrict__ ids, float* __restrict__ weights, const float* __restrict__ x,
                     const uint16_t* __restrict__ w, float* __restrict__ y) {
    const int b = blockIdx.x;
    if (b < nt) {
        pdl_wait();
        __shared__ SelectScratch sh;
        router_select_token<false, true>(logits + b * 512, bias, 512, 10, scale, (int) RouterGate::Sigmoid, ids + b * 10,
                                         weights + b * 10, sh, ResidentTabs{}, 0.f);
        return;
    }
    constexpr int items = R * NT;
    const int half = threadIdx.x >> 8, t = threadIdx.x & 255, lane = t & 31;
    constexpr int blocks = 768 / (2 * R);
    const int tile = Tiles == 1 ? 0 : (b - nt) / blocks;
    const int r0 = ((b - nt - tile * blocks) * 2 + half) * R;
    x += tile * NT * 3072;
    y += tile * NT * 768;
    uint32_t wd[R][6];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int i = 0; i < 6; ++i) wd[r][i] = reinterpret_cast<const uint32_t*>(w + (r0 + r) * 3072)[t + i * 256];
    pdl_wait();
    float acc[items] = {};
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        float2 v[NT];
#pragma unroll
        for (int k = 0; k < NT; ++k) v[k] = reinterpret_cast<const float2*>(x + k * 3072)[t + i * 256];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float a = __uint_as_float(wd[r][i] << 16), d = __uint_as_float(wd[r][i] & 0xffff0000u);
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                acc[r * NT + k] = route_mac(a, v[k].x, acc[r * NT + k]);
                acc[r * NT + k] = route_mac(d, v[k].y, acc[r * NT + k]);
            }
        }
    }
    // mmvf_warp_sum's xor butterfly, then the eight warp results in the original's second tree (its two zero-lane steps
    // included).
    __shared__ float part[2][items][9];
#pragma unroll
    for (int j = 0; j < items; ++j) {
        float s = acc[j];
#pragma unroll
        for (int d = 16; d; d >>= 1) s = route_sum(s, __shfl_xor_sync(~0u, s, d));
        if (lane == 0) part[half][j][t >> 5] = s;
    }
    __syncthreads();
    if (t < items) {
        float q[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) q[i] = route_sum(route_sum(part[half][t][i], 0.f), 0.f);
        y[(t % NT) * 768 + r0 + t / NT] = route_sum(route_sum(route_sum(q[0], q[4]), route_sum(q[2], q[6])),
                                                    route_sum(route_sum(q[1], q[5]), route_sum(q[3], q[7])));
    }
}

template <bool kPrior, bool kSigmoid10 = false>
__global__ void router_select_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int n_expert,
                                     int k, float scale, int gate, int32_t* __restrict__ ids, float* __restrict__ weights,
                                     ResidentTabs held, float prior) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ SelectScratch sh;
    const int t = blockIdx.x;
    router_select_token<kPrior, kSigmoid10>(logits + (size_t) t * n_expert, bias, n_expert, k, scale, gate,
                                            ids + (size_t) t * k, weights + (size_t) t * k, sh, held, prior);
}
