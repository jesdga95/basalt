// src/models/mistral5/kernels/sdsa_row_cut.cuh - the indexer's exact top-k of a long row over several blocks: the row's chunks share
// one cutoff, so few candidates are left for the last select. A part of sdsa.cu, included inside its namespaces.
#pragma once

// ---- a long row split into chunks of kTopChunkKeys keys with one cutoff ------------------------------------------------
// Selecting each chunk's own top_k leaves top_k candidates a chunk, a quarter of all keys, for the merge. Here the chunks first
// count their keys in the kCutBins bins of cut_bin, a chunk then adds up the row's counts, finds the bin the row's top_k-th key is
// in and passes on only its keys from that bin up. A chunk with more than top_k of those passes on its own top_k. Either way
// every selected key is among the candidates, in position order, so the exact select over them is the select over the row.
// The indexer's scores have both signs, and on many rows fewer than top_k of them are positive, so each sign has its half of the bins.
constexpr int kCutBins = 1024, kCutSide = kCutBins / 2, kCutMantissaBits = 5;
constexpr uint32_t kCutLow = ((127u - 10u) << 23) >> (23 - kCutMantissaBits);   // the magnitude bits of 2^-10, shifted

// How a row's keys are binned: shift < 0 by magnitude, below; else linearly, 2^shift keys a bin from `lo` on, for a row whose keys
// lie close together. Bin 0 is then all below `lo`, and at shift 0 every bin but the first and the last holds one key value.
struct CutMap {
    uint32_t lo;
    int32_t shift;
};
constexpr uint32_t kCutNarrow = 1u << 27;   // below this span the linear bins are at least as fine as 32 an octave

// A monotone bin of an order key: for each sign 32 bins an octave of the magnitude, from 2^-10 to 2^6, the ends open.
__device__ __forceinline__ uint32_t cut_bin(uint32_t key, CutMap map) {
    if (map.shift >= 0) return key < map.lo ? 0u : 1u + min((key - map.lo) >> map.shift, (uint32_t) kCutBins - 2u);
    const bool positive = (key & 0x80000000u) != 0u;
    const uint32_t b = ((positive ? key : ~key) & 0x7FFFFFFFu) >> (23 - kCutMantissaBits);
    const uint32_t side = b <= kCutLow ? 0u : min(b - kCutLow, (uint32_t) kCutSide - 1u);
    return positive ? kCutSide + side : kCutSide - 1u - side;
}

// The row's map, from the least and the greatest of 1,024 of its `n` keys, 32 stretches of 32: the same in each of its chunks.
__device__ __forceinline__ CutMap cut_map(TopRadixShared& sm, const float* __restrict__ row, int64_t n) {
    if (n < kTopThreads) return {0u, -1};
    const int lane = (int) threadIdx.x & 31, warp = (int) threadIdx.x >> 5;
    const uint32_t key = order_key(row[(warp * (n >> 5) >> 5 << 5) + lane]);
    uint32_t lo = key, hi = key;
    const auto reduce = [&] {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, o));
            hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, o));
        }
    };
    reduce();
    if (lane == 0) sm.wsum[warp] = (int32_t) lo, sm.wt[warp] = (int32_t) hi;
    __syncthreads();
    lo = (uint32_t) sm.wsum[lane], hi = (uint32_t) sm.wt[lane];
    reduce();
    const uint32_t span = hi - lo;
    if (span >= kCutNarrow) return {0u, -1};
    int shift = 0;
    while ((span >> shift) > (uint32_t) kCutBins - 3u) ++shift;   // bin 1023 stays for keys above the sample's
    return {lo, shift};
}

__device__ __forceinline__ void cut_count_stage(TopRadixShared& sm, const float* __restrict__ s, int n, CutMap map,
                                                uint16_t* __restrict__ hist) {
    const int tid = (int) threadIdx.x;
    static_assert(kCutBins == kTopThreads, "a thread a bin");
    uint32_t rk0[4], rk1[4];
    uint8_t vm0, vm1;
    load_reg8k(s, n, rk0, vm0, rk1, vm1);
    sm.hist[tid] = 0u;
    __syncthreads();
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if ((vm0 >> q) & 1u) atomicAdd(&sm.hist[cut_bin(rk0[q], map)], 1u);
        if ((vm1 >> q) & 1u) atomicAdd(&sm.hist[cut_bin(rk1[q], map)], 1u);
    }
    __syncthreads();
    hist[tid] = (uint16_t) sm.hist[tid];
}

// `hists`: the row's `used` chunk histograms, this is chunk c. Its candidates ((order key << 32) | position) into `cand`, their count
// returned. Where the cutoff's bin holds one key value, the lowest positions win: the chunk passes on only the ties the chunks
// before it leave open.
__device__ __forceinline__ int cut_filter_stage(TopRadixShared& sm, const float* __restrict__ s, int n, uint32_t first_pos,
                                                const uint16_t* __restrict__ hists, int c, int used, uint32_t top_k, CutMap map,
                                                uint64_t* __restrict__ cand) {
    const int tid = (int) threadIdx.x;
    uint32_t rk0[4], rk1[4];
    uint8_t vm0, vm1;
    load_reg8k(s, n, rk0, vm0, rk1, vm1);
    uint32_t sum = 0, before = 0;
    for (int i = 0; i < used; ++i) {
        if (i == c) before = sum;
        sum += hists[(size_t) i * kCutBins + tid];
    }
    sm.hist[tid] = sum;
    __syncthreads();
    find_thr_bin_1024(sm, top_k);
    const uint32_t cut = sm.thr_bin;
    uint32_t k0 = 0, k1 = 0;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if (((vm0 >> q) & 1u) && cut_bin(rk0[q], map) >= cut) k0 |= 1u << q;
        if (((vm1 >> q) & 1u) && cut_bin(rk1[q], map) >= cut) k1 |= 1u << q;
    }
    int total = 0;
    if (map.shift == 0 && cut > 0u && cut < (uint32_t) kCutBins - 1u) {
        const uint32_t key = map.lo + cut - 1u;
        if ((uint32_t) tid == cut) sm.need = sm.need > before ? sm.need - before : 0u;
        uint32_t t0 = 0, t1 = 0;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (((k0 >> q) & 1u) && rk0[q] == key) t0 |= 1u << q;
            if (((k1 >> q) & 1u) && rk1[q] == key) t1 |= 1u << q;
        }
        const int at = block_excl_scan(sm.wt, __popc(t0) | (__popc(t1) << 16), total);
        const int need = (int) sm.need;
        int i0 = at & 0xFFFF, i1 = (total & 0xFFFF) + (at >> 16);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (((t0 >> q) & 1u) && i0++ >= need) k0 &= ~(1u << q);
            if (((t1 >> q) & 1u) && i1++ >= need) k1 &= ~(1u << q);
        }
        __syncthreads();
    }
    const int off = block_excl_scan(sm.wsum, __popc(k0) | (__popc(k1) << 16), total);
    const int n0 = total & 0xFFFF, all = n0 + (total >> 16);
    __syncthreads();
    if (all > (int) top_k) {
        top_select_regs(sm, rk0, vm0, rk1, vm1, n, top_k,
                        [&](int rank, int64_t i, uint32_t k) { cand[rank] = ((uint64_t) k << 32) | (first_pos + (uint32_t) i); });
        return (int) top_k;
    }
    int o0 = off & 0xFFFF, o1 = n0 + (off >> 16);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if ((k0 >> q) & 1u) cand[o0++] = ((uint64_t) rk0[q] << 32) | (first_pos + (uint32_t) (tid * 4 + q));
        if ((k1 >> q) & 1u) cand[o1++] = ((uint64_t) rk1[q] << 32) | (first_pos + (uint32_t) ((tid + kTopThreads) * 4 + q));
    }
    return all;
}

struct CutPickShared {
    TopRadixShared radix;
    int32_t count[kTopMaxChunks];
    int32_t start[kTopMaxChunks + 1];
    int32_t last;
};

// The top `take` of `lists` candidate lists, list l with sh.count[l0 + l] entries at cand + l * top_k: out(rank, place) for the
// entry cand[place], places ascending. Empty places are skipped without a read.
template <class Out>
__device__ void cut_select_lists(CutPickShared& sh, const uint64_t* cand, int l0, int lists, uint32_t top_k, uint32_t take, Out out) {
    const int tid = (int) threadIdx.x;
    const int places = lists * (int) top_k;
    const auto load4 = [&](int64_t, int64_t first, uint32_t (&ks)[4], uint8_t& valid) {
        valid = 0u;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            ks[q] = 0u;
            const int at = (int) first + q;
            if (at >= places) continue;
            const int l = at / (int) top_k;
            if (at - l * (int) top_k >= sh.count[l0 + l]) continue;
            ks[q] = (uint32_t) (cand[at] >> 32);
            valid |= (uint8_t) (1u << q);
        }
    };
    if (places <= kTopChunkKeys) {
        uint32_t rk0[4], rk1[4];
        uint8_t vm0, vm1;
        load4(0, (int64_t) tid * 4, rk0, vm0);
        load4(0, (int64_t) (tid + kTopThreads) * 4, rk1, vm1);
        top_select_regs(sh.radix, rk0, vm0, rk1, vm1, places, take, [&](int rank, int64_t i, uint32_t) { out(rank, i); });
    } else {
        top_select_loaded_stage(sh.radix, places, take, load4, [&](int rank, int64_t i, uint32_t) { out(rank, i); });
    }
}

// The row's top_k over its chunks' candidate lists (list c: count[c] entries at cand + c * top_k), positions ascending into `sel`.
// Block 0 of the row's blocks does it. A row whose cutoff's bin is crowded (ties, or scores very close together) can leave top_k
// candidates in every chunk: then block g first takes the top_k of kTopMergeFan lists into list g of `gcand`, and the block that
// finishes last, by the count in `arrived`, selects from those.
__device__ __forceinline__ void cut_pick_stage(CutPickShared& sh, const uint64_t* __restrict__ cand, const int* __restrict__ count,
                                               int used, uint32_t top_k, int32_t* __restrict__ sel, int g, uint64_t* gcand,
                                               int* gcount, int* arrived) {
    const int tid = (int) threadIdx.x;
    if (tid < used) sh.count[tid] = count[tid];
    __syncthreads();
    if (tid <= used) {
        int before = 0;
        for (int c = 0; c < tid; ++c) before += sh.count[c];
        sh.start[tid] = before;
    }
    __syncthreads();
    const int total = sh.start[used];
    if (total > kTopChunkKeys) {
        const int fans = (used + kTopMergeFan - 1) / kTopMergeFan;
        if (g >= fans) return;
        const auto pick = [&](const uint64_t* lists) {
            return [=](int rank, int64_t i) { sel[rank] = (int32_t) (uint32_t) lists[i]; };
        };
        if (fans == 1) {
            cut_select_lists(sh, cand, 0, used, top_k, top_k, pick(cand));
            return;
        }
        const int l0 = g * kTopMergeFan, lists = min(kTopMergeFan, used - l0);
        const uint32_t take = min((uint32_t) (sh.start[l0 + lists] - sh.start[l0]), top_k);
        const uint64_t* from = cand + (size_t) l0 * top_k;
        uint64_t* to = gcand + (size_t) g * top_k;
        if (take > 0) cut_select_lists(sh, from, l0, lists, top_k, take, [=](int rank, int64_t i) { to[rank] = from[i]; });
        __syncthreads();
        if (tid == 0) {
            gcount[g] = (int) take;
            __threadfence();   // the list and its count before the arrival, and the other blocks' lists after it
            sh.last = atomicAdd(arrived, 1) == fans - 1;
            __threadfence();
        }
        __syncthreads();
        if (!sh.last) return;
        if (tid < fans) sh.count[tid] = gcount[tid];
        __syncthreads();
        cut_select_lists(sh, gcand, 0, fans, top_k, top_k, pick(gcand));
        return;
    }
    if (g > 0) return;
    const auto entry = [&](int i) {   // the i-th candidate of the row
        int lo = 0, hi = used - 1;    // the last list that starts at or before i
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (sh.start[mid] <= i) lo = mid; else hi = mid - 1;
        }
        return cand[(size_t) lo * top_k + (i - sh.start[lo])];
    };
    uint32_t rk[2][4] = {}, at[2][4] = {};
    uint8_t vm[2] = {0u, 0u};
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int i = (tid + h * kTopThreads) * 4 + q;
            if (i < total) {
                const uint64_t e = entry(i);
                rk[h][q] = (uint32_t) (e >> 32), at[h][q] = (uint32_t) e;
                vm[h] |= (uint8_t) (1u << q);
            }
        }
    top_select_regs(sh.radix, rk[0], vm[0], rk[1], vm[1], total, top_k, [&](int rank, int64_t i, uint32_t) {
        sel[rank] = (int32_t) at[i >= 4 * kTopThreads][(int) i & 3];
    });
}

// A long row's three launches with one cutoff for its chunks: count, filter, pick.
__global__ void __launch_bounds__(kTopThreads) idx_topk_count_kernel(const float* __restrict__ scores, int64_t ld,
                                                                        const int32_t* __restrict__ pos, int top_k, int chunks,
                                                                        uint16_t* __restrict__ hist, CutMap* __restrict__ maps) {
    bk::pdl_wait();
    const int c = blockIdx.x, r = blockIdx.y;
    const int64_t n = (int64_t) pos[r] + 1, c0 = (int64_t) c * kTopChunkKeys;
    if (n <= top_k || c0 >= n) return;
    __shared__ TopRadixShared sm;
    const float* row = scores + (size_t) r * ld;
    const CutMap map = cut_map(sm, row, n);
    if (c == 0 && threadIdx.x == 0) maps[r] = map;
    cut_count_stage(sm, row + c0, (int) min((int64_t) kTopChunkKeys, n - c0), map, hist + ((size_t) r * chunks + c) * kCutBins);
}

__global__ void __launch_bounds__(kTopThreads) idx_topk_filter_kernel(const float* __restrict__ scores, int64_t ld,
                                                                         const int32_t* __restrict__ pos, int top_k, int chunks,
                                                                         const uint16_t* __restrict__ hist, const CutMap* __restrict__ maps,
                                                                         uint64_t* __restrict__ cand, int* __restrict__ count,
                                                                         int* __restrict__ arrived) {
    bk::pdl_wait();
    const int c = blockIdx.x, r = blockIdx.y;
    const int64_t n = (int64_t) pos[r] + 1, c0 = (int64_t) c * kTopChunkKeys;
    if (n <= top_k || c0 >= n) return;
    __shared__ TopRadixShared sm;
    const size_t list = (size_t) r * chunks + c;
    const int kept = cut_filter_stage(sm, scores + (size_t) r * ld + c0, (int) min((int64_t) kTopChunkKeys, n - c0), (uint32_t) c0,
                                      hist + (size_t) r * chunks * kCutBins, c, (int) ((n + kTopChunkKeys - 1) / kTopChunkKeys),
                                      (uint32_t) top_k, maps[r], cand + list * top_k);
    if (threadIdx.x == 0) {
        count[list] = kept;
        if (c == 0) arrived[r] = 0;
    }
}

__global__ void __launch_bounds__(kTopThreads) idx_topk_pick_kernel(const int32_t* __restrict__ pos, int top_k, int chunks,
                                                                       const uint64_t* __restrict__ cand, const int* __restrict__ count,
                                                                       uint64_t* gcand, int* gcount, int* arrived,
                                                                       int32_t* __restrict__ sel) {
    bk::pdl_wait();
    const int g = blockIdx.x, r = blockIdx.y, fans = gridDim.x;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    __shared__ CutPickShared sh;
    cut_pick_stage(sh, cand + (size_t) r * chunks * top_k, count + (size_t) r * chunks, (int) ((n + kTopChunkKeys - 1) / kTopChunkKeys),
                   (uint32_t) top_k, sel + (size_t) r * top_k, g, gcand + (size_t) r * fans * top_k, gcount + (size_t) r * fans, arrived + r);
}

// The chunks a row is split into for one shared cutoff, 0 where the rows and chunks are more than two blocks a
// multiprocessor, or the row is short or longer than the chunks.
static int cut_chunks(int rows, int top_k, int64_t max_keys, int sms) {
    if (max_keys < kTopChunkMinKeys || max_keys > (int64_t) kTopMaxChunks * kTopChunkKeys || top_k > kTopChunkKeys) return 0;
    const int chunks = (int) ((max_keys + kTopChunkKeys - 1) / kTopChunkKeys);
    return (int64_t) rows * chunks <= 2 * (int64_t) sms ? chunks : 0;
}
// Its scratch for `lists` chunks over all rows, at least four a row: a candidate list, a count and a histogram a chunk; a list and a
// count for every kTopMergeFan chunks of a row, and an arrival count and a map a row, each at most a quarter as many as the chunks.
static size_t cut_scratch_bytes(int lists, int top_k) {
    const size_t list = top_k * sizeof(uint64_t) + sizeof(int);
    return (size_t) lists * (list + kCutBins * sizeof(uint16_t)) + (size_t) ((lists + 3) / 4) * (list + sizeof(int) + sizeof(CutMap)) + 256;
}

static void launch_row_cut(const float* scores, int64_t ld, const int32_t* pos, int rows, int top_k, int chunks, int32_t* sel,
                           void* scratch, cudaStream_t st) {
    const int fans = (chunks + kTopMergeFan - 1) / kTopMergeFan;
    const size_t lists = (size_t) rows * chunks, glists = (size_t) rows * fans;
    auto* cand = static_cast<uint64_t*>(scratch);
    auto* gcand = cand + lists * top_k;
    auto* count = reinterpret_cast<int*>(gcand + glists * top_k);
    auto* gcount = count + lists;
    auto* arrived = gcount + glists;
    auto* maps = reinterpret_cast<CutMap*>(arrived + rows);
    auto* hist = reinterpret_cast<uint16_t*>(maps + rows);
    const dim3 grid((unsigned) chunks, (unsigned) rows);
    bk::launch_pdl(idx_topk_count_kernel, grid, dim3(kTopThreads), 0, st, scores, ld, pos, top_k, chunks, hist, maps);
    bk::launch_pdl(idx_topk_filter_kernel, grid, dim3(kTopThreads), 0, st, scores, ld, pos, top_k, chunks,
                   (const uint16_t*) hist, (const CutMap*) maps, cand, count, arrived);
    bk::launch_pdl(idx_topk_pick_kernel, dim3((unsigned) fans, (unsigned) rows), dim3(kTopThreads), 0, st, pos, top_k, chunks,
                   (const uint64_t*) cand, (const int*) count, gcand, gcount, arrived, sel);
}
