// src/models/qwen4exp/kernels/native_router_ops.cuh - warp/route_row helpers extracted from native_router.cu.
#pragma once

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value += __shfl_xor_sync(0xffffffffu, value, mask, 32);
    return value;
}
__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, mask, 32));
    return value;
}
// a float's bits as an unsigned key in the floats' order
__device__ __forceinline__ uint32_t ordered_bits(float v) {
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) != 0 ? ~b : (b | 0x80000000u);
}
// the float of ordered_bits' key
__device__ __forceinline__ float ordered_float(uint32_t k) { return __uint_as_float((k & 0x80000000u) != 0 ? k ^ 0x80000000u : ~k); }
// REG = experts / 32 (16: 512 experts, 8: 256), KT = experts picked
// one token's selection by one warp (`lane` its lane)
template <int REG, int KT, bool NORM>
__device__ __forceinline__ int route_row(const float* __restrict__ logits, int32_t* __restrict__ ids,
                                         float* __restrict__ weights, int lane) {
    float values[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) values[i] = logits[lane + i * 32];
    __syncwarp();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < REG; ++i) maximum = max(maximum, values[i]);
    // the warp's largest logit as one integer reduction over the ordered bits (a lane's maximum is never a NaN; +0 and -0
    // subtract alike below)
    maximum = ordered_float(__reduce_max_sync(0xffffffffu, ordered_bits(maximum)));
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
    // the lane's experts sorted once, largest probability first and the lower expert first on a tie: a key holds the
    // value's ordered bits over the expert's complement, so the picks below only pop the winning lane's head
    unsigned long long key[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
        key[i] = (unsigned long long) ordered_bits(values[i]) << 32 | (uint32_t) ~(lane + i * 32);
    }
#pragma unroll
    for (int k = 2; k <= REG; k <<= 1) {
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
#pragma unroll
            for (int i = 0; i < REG; ++i) {
                const int l = i ^ j;
                if (l > i) {
                    const unsigned long long a = key[i], b = key[l];
                    const bool swap = (i & k) == 0 ? a < b : a > b;
                    key[i] = swap ? b : a;
                    key[l] = swap ? a : b;
                }
            }
        }
    }
    float selected = 0.0f, selected_sum = 0.0f;
    int mine = 0;   // lane < KT: the expert of rank `lane`
    for (int rank = 0; rank < KT; ++rank) {
        // the warp's largest value, the lowest expert on a tie: two integer reductions on the heads' ordered bits (a value
        // here is a softmax probability or -FLT_MAX, never a NaN or a denormal, so the bits order as the floats)
        const uint32_t head = (uint32_t) (key[0] >> 32);
        const uint32_t top = __reduce_max_sync(0xffffffffu, head);
        const int expert = (int) __reduce_min_sync(0xffffffffu, head == top ? ~(uint32_t) key[0] : 0xffffffffu);
        const float best = ordered_float(top);
        if ((expert & 31) == lane) {
#pragma unroll
            for (int i = 0; i + 1 < REG; ++i) key[i] = key[i + 1];
            key[REG - 1] = 0ull;   // below every value: a drained lane never wins
            ids[rank] = expert;
            // Deliberately accumulate by WINNING EXPERT lane, not output rank.
            // Multiple selected experts in one lane add in selection order.
            selected_sum += best;
        }
        if (rank == lane) { selected = best; mine = expert; }
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < KT) weights[lane] = NORM ? selected * inverse_selected_sum : selected;   // !NORM: the softmax probabilities as they are
    return mine;
}
template <int REG, int KT, bool NORM>
__launch_bounds__(256, 1)
__global__ void route(const float* __restrict__ logits, int32_t* __restrict__ ids,
                      float* __restrict__ weights) {
    pdl_wait();
    // Preserve the pinned 32x8 block geometry; only row zero is active here.
    // blockIdx.x = the token (a multi-token launch; 0 for the single one)
    if (threadIdx.y != 0) return;
    route_row<REG, KT, NORM>(logits + (size_t) blockIdx.x * (REG * 32), ids + (size_t) blockIdx.x * KT,
                             weights + (size_t) blockIdx.x * KT, threadIdx.x);
}
template <int P>
__device__ __forceinline__ float mmvf_reduce_scatter(float (&v)[P], int lane) {
    static_assert(P >= 1 && P <= 32 && (P & (P - 1)) == 0, "a power of two up to 32");
    int o = 16;
#pragma unroll
    for (int m = P; m > 1; m >>= 1, o >>= 1) {
        const bool upper = (lane & o) != 0;
#pragma unroll
        for (int i = 0; i < m / 2; ++i) {
            const float send = upper ? v[i] : v[i + m / 2];
            const float keep = upper ? v[i + m / 2] : v[i];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
        }
    }
    float x = v[0];
#pragma unroll
    for (; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}
// Keep the ordered keys in registers. Find the lowest index of the local maximum alongside
// the warp maximum, then resolve ties by expert id. Preserve the winning lanes' sum order.
template <int REG, int KT, bool NORM, bool L2_LOAD = false>
__device__ __forceinline__ int route_row_fast(const float* logits, int32_t* __restrict__ ids,
                                              float* __restrict__ weights, int lane, int32_t* s_ids_row = nullptr) {
    static_assert(REG <= 31, "alive bitmask fits in uint32_t");
    float values[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i)
        values[i] = L2_LOAD ? __ldcg(&logits[lane + i * 32]) : logits[lane + i * 32];
    __syncwarp();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < REG; ++i) maximum = max(maximum, values[i]);
    maximum = ordered_float(__reduce_max_sync(0xffffffffu, ordered_bits(maximum)));
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    uint32_t key[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) key[i] = ordered_bits(values[i]);
    float selected = 0.0f, selected_sum = 0.0f;
    int mine = 0;
#pragma unroll
    for (int rank = 0; rank < KT; ++rank) {
        uint32_t lbest = 0u;
#pragma unroll
        for (int i = 0; i < REG; ++i) lbest = max(lbest, key[i]);
        unsigned same = 0;
#pragma unroll
        for (int i = 0; i < REG; ++i) same |= key[i] == lbest ? 1u << (31 - i) : 0u;
        const int local = lane + 32 * __clz(same);
        const uint32_t top = __reduce_max_sync(0xffffffffu, lbest);
        const int expert = __reduce_min_sync(0xffffffffu, top == lbest ? local : 0x7fffffff);
        const float best = ordered_float(top);
#pragma unroll
        for (int i = 0; i < REG; ++i) if (lane + i * 32 == expert) key[i] = 0;
        if ((expert & 31) == lane) selected_sum += best;
        if (rank == lane) { selected = best; mine = expert; }
    }
    if (lane < KT) {
        ids[lane] = mine;
        if (s_ids_row != nullptr) s_ids_row[lane] = mine;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < KT) weights[lane] = NORM ? selected * inverse_selected_sum : selected;
    return mine;
}
template <int NE_MAX>
struct Plan64Smem {
    int32_t ids[64];
    uint8_t cnt[NE_MAX];
    uint8_t first[NE_MAX];
    uint8_t rank[64];
    int32_t ent[NE_MAX];
    int32_t wg[2], we[2];
    unsigned bad_w[2], peer_w[2];
};
struct PlanOut {
    int32_t *counts, *start, *dst, *tok, *kind, *start2;
    unsigned long long* ptr;
    __device__ __forceinline__ static PlanOut of(const ResidentPlanArgs& p) {
        if (p.dm_plan != nullptr) {
            DmPlan* d = p.dm_plan;
            return {d->counts, d->start, d->dst, d->tok, d->kind, nullptr, d->ptr};
        }
        const long long capx = p.capx;
        int32_t* start = p.plan + 4;
        const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        return {p.plan, start, start + capx + 1, start + capx + 1 + capx, nullptr,
                p.plan + ptr_off + 4 * capx, (unsigned long long*) (p.plan + ptr_off)};
    }
    __device__ __forceinline__ static unsigned long long slot_ptr(const ResidentPlanArgs& p, int32_t slot) {
        return (unsigned long long) (p.cache_base + (p.slot_off ? (size_t) p.slot_off[slot] : (size_t) slot * (size_t) p.blob));
    }
    __device__ __forceinline__ void finish(int groups, int ne, int n, int n_peer = 0) const {
        start[groups] = ne;
        if (start2 != nullptr) start2[0] = ne;
        counts[0] = groups;
        counts[1] = ne;
        counts[2] = n_peer;
        if (kind != nullptr) counts[3] = n - ne - n_peer;
    }
};
