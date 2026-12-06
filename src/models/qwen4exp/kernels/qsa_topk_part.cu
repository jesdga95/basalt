// src/models/qwen4exp/kernels/qsa_topk_part.cu - see include/basalt/models/qwen4exp/kernels/qsa_select.hpp
// (qsa_block_topk_part).
//
// The prompt path's block top-k as a partitioned radix select, adapted from NInfer (Apache-2.0, see
// THIRD_PARTY_LICENSES), src/ops/softmax_attention/qsa/indexer/select.cuh (indexer_partition_select,
// indexer_finish_kernel), rtx5090/radix.cuh (indexer_select_top512) and kernels/topk_512.cuh (select_top512). A block's
// key is its score's order bits over the complement of its index (unique: ties go to the lower index), so the
// selection is qsa_block_topk's, id for id: the tail block n_bid (scored +1e9) is always in, and of the complete blocks
// the K best, the last of them giving its first cells only (K = 513, or 512 when the tail block has 3 cells; together
// `width` cells). Each 4096-block partition of a query keeps its K best; a query with more than one partition then
// selects among the partitions' candidates. The kept blocks' cells go out in ascending order.
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "basalt/log.hpp"

#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int PT = 256;            // threads a CTA
constexpr int PART = 4096;         // blocks a partition
constexpr int PITEMS = PART / PT;  // keys a thread in a partition
constexpr int KMAX = 513;          // blocks kept: 512 complete ones and the one that gives the last cells
constexpr int RB = 4;              // cells a block
constexpr int MAXW = 2048;         // bitmap words for the ascending emit (65536 blocks)

using Scan = cub::BlockScan<int, PT>;

__device__ __forceinline__ uint32_t order_bits(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
// 0 is no key (the low word of a real key is never all ones: block ids stay far below 2^32 - 1)
__device__ __forceinline__ uint64_t block_key(float s, int b) {
    return ((uint64_t) order_bits(s) << 32) | (uint32_t) (0xffffffffu - (uint32_t) b);
}
__device__ __forceinline__ int key_id(uint64_t k) { return (int) (0xffffffffu - (uint32_t) k); }

struct Storage {
    union {
        int histogram[4][256];
        unsigned differences[16];
        Scan::TempStorage scan;
        uint64_t ties[512];
    } temp;
    uint64_t prefix, anchor, mask;
    int shift, remaining, selected_count;
};

// The exact radix select of the K largest of `count` unique keys (zero: no key), stored by store(rank, key) in no
// particular rank order (NInfer's select_top512, K a parameter).
template <int Items, class Store>
__device__ void select_topk(uint64_t (&keys)[Items], int count, int K, Storage& s, Store store) {
    constexpr int Bits = 8, Bins = 256, Copies = 4;
    const int tid = threadIdx.x;
    if (count <= K) {
        int kept = 0;
#pragma unroll
        for (int j = 0; j < Items; ++j) kept += keys[j] != 0;
        int rank;
        Scan(s.temp.scan).ExclusiveSum(kept, rank);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < Items; ++j)
            if (keys[j]) store(rank++, keys[j]);
        return;
    }
    if (tid == 0) {
        uint64_t a = 0;
        for (int j = 0; j < Items && !a; ++j) a = keys[j];
        s.anchor = a;
    }
    __syncthreads();
    // a valid anchor: thread 0 may hold none; any thread's first key does
    if (s.anchor == 0) {
        __syncthreads();
        uint64_t mine = 0;
#pragma unroll
        for (int j = 0; j < Items; ++j)
            if (!mine && keys[j]) mine = keys[j];
        if (mine) atomicMax((unsigned long long*) &s.anchor, (unsigned long long) mine);
        __syncthreads();
    }
    const uint64_t anchor = s.anchor;
    uint64_t difference = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (keys[j]) difference |= keys[j] ^ anchor;
    const unsigned low = __reduce_or_sync(0xffffffffu, (unsigned) difference);
    const unsigned high = __reduce_or_sync(0xffffffffu, (unsigned) (difference >> 32));
    __syncthreads();
    if (tid % 32 == 0) {
        s.temp.differences[tid / 32] = low;
        s.temp.differences[8 + tid / 32] = high;
    }
    __syncthreads();
    if (tid < 32) {
        const unsigned lo = __reduce_or_sync(0xffffffffu, tid < 8 ? s.temp.differences[tid] : 0u);
        const unsigned hi = __reduce_or_sync(0xffffffffu, tid < 8 ? s.temp.differences[8 + tid] : 0u);
        if (tid == 0) {
            s.shift = ((hi ? 63 - __clz(hi) : 31 - __clz(lo)) / Bits) * Bits;
            s.mask = s.shift >= 64 - Bits ? 0 : (~uint64_t(0) << (s.shift + Bits));
            s.prefix = anchor & s.mask;
            s.remaining = K;
            s.selected_count = -1;
        }
    }
    __syncthreads();
    for (int shift = s.shift; shift >= 0; shift -= Bits) {
        for (int i = tid; i < Copies * Bins; i += PT) (&s.temp.histogram[0][0])[i] = 0;
        __syncthreads();
        const uint64_t mask = s.mask, prefix = s.prefix;
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            const uint64_t key = keys[j];
            if (key && (key & mask) == prefix) atomicAdd(&s.temp.histogram[tid / 32 % Copies][(key >> shift) & (Bins - 1)], 1);
        }
        __syncthreads();
        int histogram = 0;
#pragma unroll
        for (int c = 0; c < Copies; ++c) histogram += s.temp.histogram[c][tid];
        __syncthreads();
        int below, total;
        Scan(s.temp.scan).ExclusiveSum(histogram, below, total);
        const int above = total - below - histogram;
        const int remaining = s.remaining;
        __syncthreads();
        if (above < remaining && above + histogram >= remaining) {
            s.prefix |= (uint64_t) tid << shift;
            s.mask |= (uint64_t) (Bins - 1) << shift;
            s.remaining = remaining - above;
            s.selected_count = histogram;
        }
        __syncthreads();
        if (s.selected_count == s.remaining) break;
    }
    const uint64_t threshold = s.prefix;
    int kept = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) kept += keys[j] >= threshold && keys[j];
    int rank;
    Scan(s.temp.scan).ExclusiveSum(kept, rank);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (keys[j] && keys[j] >= threshold) store(rank++, keys[j]);
}

// NInfer's indexer_select_top512 (K a parameter): one histogram over the top four exponent intervals of the scores
// ranks most partitions at once; a boundary bin of up to 128 keys is ranked by pairwise comparison, a wider one takes
// the exact select.
template <int Items, class Store>
__device__ void select_topk_fast(uint64_t (&keys)[Items], int count, int K, Storage& s, Store store) {
    static_assert(Items <= 16);
    if (count <= K) {
        select_topk(keys, count, K, s, store);
        return;
    }
    const int tid = threadIdx.x, lane = tid % 32;
    unsigned highest = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) highest = max(highest, (unsigned) (keys[j] >> 32));
    highest = __reduce_max_sync(~0u, highest);
    if (lane == 0) s.temp.differences[tid / 32] = highest;
    __syncthreads();
    if (tid < 32) {
        highest = __reduce_max_sync(~0u, tid < 8 ? s.temp.differences[tid] : 0u);
        if (tid == 0) s.anchor = highest > (4u << 23) ? highest - (4u << 23) : 0u;
    }
    __syncthreads();
    const unsigned base = (unsigned) s.anchor;
    const auto bin_for = [&](uint64_t key) {
        const unsigned score = (unsigned) (key >> 32);
        return min(255u, (max(base, score) - base) >> 17);
    };
    for (int i = tid; i < 4 * 256; i += PT) s.temp.histogram[i / 256][i % 256] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (keys[j]) atomicAdd(&s.temp.histogram[(tid / 32) % 4][bin_for(keys[j])], 1);
    __syncthreads();
    int n = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) n += s.temp.histogram[i][tid];
    __syncthreads();
    int below;
    Scan(s.temp.scan).ExclusiveSum(n, below);
    const int above = count - below - n;
    __syncthreads();
    if (above < K && above + n >= K) {
        s.shift = tid;
        s.remaining = K - above;
        s.selected_count = n;
    }
    __syncthreads();
    const unsigned cutoff = (unsigned) s.shift;
    const int boundary = s.selected_count, keep = s.remaining;
    __syncthreads();
    if (boundary > 128 && keep != boundary) {
        select_topk(keys, count, K, s, store);
        return;
    }
    unsigned in = 0, equal = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const unsigned bin = bin_for(keys[j]);
        if (keys[j] && (bin > cutoff || (keep == boundary && bin == cutoff))) in |= 1u << j;
        if (keys[j] && bin == cutoff && keep != boundary) equal |= 1u << j;
    }
    int rank;
    // a partition holds at most 4096 keys: the two counts scan together in the halves of one integer
    Scan(s.temp.scan).ExclusiveSum((__popc(in) << 16) + __popc(equal), rank);
    __syncthreads();
    uint64_t* ties = s.temp.ties;
    int i = rank >> 16, t = rank & 65535;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (in & (1u << j)) store(i++, keys[j]);
        if (equal & (1u << j)) ties[t++] = keys[j];
    }
    if (keep == boundary) return;
    __syncthreads();
    if (tid < boundary) {
        const uint64_t key = ties[tid];
        int better = 0;
        for (int p = 0; p < boundary; ++p) better += ties[p] > key;
        if (better < keep) store(K - keep + better, key);
    }
}

struct Query {
    int n_kv, n_bid, width, K, tail_cells, last_cells;
};
__device__ __forceinline__ Query query_of(const int32_t* steps, int64_t qi) {
    const int32_t* st = steps + qi * kStepCount;
    Query q;
    q.n_kv = st[kStepNKv];
    q.n_bid = st[kStepNBid];
    q.width = st[kStepWidth];
    q.tail_cells = q.n_kv - q.n_bid * RB;
    // width - tail cells from the complete blocks: 512 whole ones and the rest from the next
    const int from_complete = q.width - q.tail_cells;
    q.K = (from_complete + RB - 1) / RB;
    q.last_cells = from_complete - (q.K - 1) * RB;
    return q;
}

// The kept blocks (sel[0..K), any order) as cells in ascending order: block ids into a bitmap, its words scanned;
// the smallest key (the K-th best) gives its first last_cells cells; the tail block's cells close the row.
struct Emit {
    unsigned bits[MAXW];
    unsigned long long low;
};
__device__ void emit_cells(const uint64_t* sel, const Query& q, Emit& e, Storage& s, int32_t* out) {
    const int tid = threadIdx.x;
    const int words = (q.n_bid + 31) / 32;
    for (int i = tid; i < words; i += PT) e.bits[i] = 0u;
    if (tid == 0) e.low = ~0ull;
    __syncthreads();
    for (int i = tid; i < q.K; i += PT) {
        const int b = key_id(sel[i]);
        atomicOr(&e.bits[b >> 5], 1u << (b & 31));
        atomicMin(&e.low, (unsigned long long) sel[i]);
    }
    __syncthreads();
    const int last = key_id((uint64_t) e.low);
    // per thread a run of consecutive words
    const int per = (words + PT - 1) / PT, w0 = tid * per, w1 = min(words, w0 + per);
    int c = 0;
    for (int w = w0; w < w1; ++w) c += __popc(e.bits[w]);
    int run;
    Scan(s.temp.scan).ExclusiveSum(c, run);
    for (int w = w0; w < w1; ++w) {
        unsigned m = e.bits[w];
        while (m) {
            const int bit = __ffs(m) - 1;
            m &= m - 1;
            const int b = w * 32 + bit;
            int at = run * RB;
            if (b > last) at -= RB - q.last_cells;
            const int nc = b == last ? q.last_cells : RB;
            for (int k = 0; k < nc; ++k) out[at + k] = b * RB + k;
            ++run;
        }
    }
    const int head = q.width - q.tail_cells;
    for (int k = tid; k < q.tail_cells; k += PT) out[head + k] = q.n_bid * RB + k;
}

// the selection's keys and the emit's bitmap side by side: the emit reads the keys
struct SmemSplit {
    Storage s;
    uint64_t sel[KMAX];
    Emit e;
};

// one CTA per (query, partition)
__global__ void __launch_bounds__(PT) partition_kernel(const float* __restrict__ scores, const int32_t* __restrict__ steps,
                                                       int64_t max_blocks, int64_t cap, int parts,
                                                       uint64_t* __restrict__ cand, int32_t* __restrict__ ids) {
    __shared__ SmemSplit m;
    const int64_t qi = blockIdx.x / parts;
    const int part = blockIdx.x % parts;
    const Query q = query_of(steps, qi);
    int32_t* out = ids + qi * cap;
    const int tid = threadIdx.x;
    if (q.n_kv <= q.width) {   // every cell: the identity
        if (part == 0)
            for (int j = tid; j < q.n_kv; j += PT) out[j] = j;
        return;
    }
    const int first = part * PART;
    if (first >= q.n_bid) return;
    const int count = min(PART, q.n_bid - first);
    const float* sc = scores + qi * max_blocks + first;
    uint64_t keys[PITEMS];
#pragma unroll
    for (int j = 0; j < PITEMS; ++j) {
        const int i = j * PT + tid;
        keys[j] = i < count ? block_key(__ldg(sc + i), first + i) : 0ull;
    }
    if (q.n_bid <= PART) {
        select_topk_fast(keys, count, q.K, m.s, [&](int r, uint64_t k) { m.sel[r] = k; });
        __syncthreads();
        emit_cells(m.sel, q, m.e, m.s, out);
    } else {
        // a discarded key has K better ones in its own partition: it cannot be among the query's K
        uint64_t* dst = cand + ((int64_t) qi * parts + part) * KMAX;
        select_topk_fast(keys, count, q.K, m.s, [&](int r, uint64_t k) { dst[r] = k; });
    }
}

// one CTA per query of more than one partition: the K best of the partitions' candidates
template <int Items>
__global__ void __launch_bounds__(PT) finish_kernel(const int32_t* __restrict__ steps, int64_t cap, int parts,
                                                    const uint64_t* __restrict__ cand, int32_t* __restrict__ ids) {
    __shared__ SmemSplit m;
    const int64_t qi = blockIdx.x;
    const Query q = query_of(steps, qi);
    if (q.n_kv <= q.width || q.n_bid <= PART) return;
    const int qparts = (q.n_bid + PART - 1) / PART;
    // the last partition may hold fewer than K keys: the rest of its slots are stale
    const int last_n = min(q.K, q.n_bid - (qparts - 1) * PART);
    const int count = (qparts - 1) * q.K + last_n;
    const uint64_t* src = cand + (int64_t) qi * parts * KMAX;
    const int tid = threadIdx.x;
    uint64_t keys[Items];
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int i = j * PT + tid;
        const int p = i / q.K, r = i % q.K;
        keys[j] = i < count ? src[p * KMAX + r] : 0ull;
    }
    select_topk(keys, count, q.K, m.s, [&](int r, uint64_t k) { m.sel[r] = k; });
    __syncthreads();
    emit_cells(m.sel, q, m.e, m.s, ids + qi * cap);
}

}  // namespace

uint64_t qsa_block_topk_part_scratch_bytes(int64_t nq, int64_t max_blocks) {
    const int64_t parts = (max_blocks + PART - 1) / PART;
    return parts > 1 ? (uint64_t) nq * (uint64_t) parts * KMAX * sizeof(uint64_t) : 0;
}

bool qsa_block_topk_part(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                         const QsaShapes& s, int32_t* ids, void* scratch, uint64_t scratch_bytes, void* stream,
                         int64_t active_blocks) {
    if (nq <= 0) return true;
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const int64_t parts = (reach + PART - 1) / PART;
    if (s.idx_block != RB || s.idx_top_k != 2048 || cap < qsa_selection_width(kTopkMaxCells, s) || parts > 16 ||
        reach > (int64_t) MAXW * 32 || nq * parts > 0x7fffffff)
        return false;
    // the candidates of as many queries at a time as the scratch holds
    const uint64_t per_q = parts > 1 ? (uint64_t) parts * KMAX * sizeof(uint64_t) : 0;
    const int64_t sub = per_q ? (int64_t) (scratch ? scratch_bytes / per_q : 0) : nq;
    if (sub < 1) return false;
    cudaStream_t st = (cudaStream_t) stream;
    for (int64_t q0 = 0; q0 < nq; q0 += sub) {
        const int64_t n = nq - q0 < sub ? nq - q0 : sub;
        const int32_t* st0 = steps + q0 * kStepCount;
        const float* sc0 = scores + q0 * max_blocks;
        int32_t* ids0 = ids + q0 * cap;
        partition_kernel<<<(unsigned) (n * parts), PT, 0, st>>>(sc0, st0, max_blocks, cap, (int) parts,
                                                                (uint64_t*) scratch, ids0);
        if (parts > 1) {
            if (parts <= 7)
                finish_kernel<(7 * KMAX + PT - 1) / PT><<<(unsigned) n, PT, 0, st>>>(st0, cap, (int) parts,
                                                                                   (const uint64_t*) scratch, ids0);
            else
                finish_kernel<(16 * KMAX + PT - 1) / PT><<<(unsigned) n, PT, 0, st>>>(st0, cap, (int) parts,
                                                                                    (const uint64_t*) scratch, ids0);
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "qsa_block_topk_part: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace basalt::kernels
