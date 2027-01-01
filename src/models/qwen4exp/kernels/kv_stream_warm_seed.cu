// src/models/qwen4exp/kernels/kv_stream_warm_seed.cu - prefill-to-decode warm-seeding of streamed KV resident pools.
#include "kv_stream_resolve.cuh"

#include <algorithm>
#include <climits>

namespace basalt::kernels {
namespace {

constexpr int kWsScoreThreads = 256;
constexpr int kWsMaxTrailRows = 512;
constexpr int kWsLocalTailBlocks = 64;
constexpr int kWsSinkBlocks = 32;
constexpr uint32_t kWsTierLastRow = 1u << 30;
constexpr uint32_t kWsTierLocal = 1u << 29;
constexpr uint32_t kWsFreqMask = kWsTierLocal - 1u;

// Maps a non-zero priority score into monotone histogram bins [1, 255]:
//   bin 255 = selected by the final prompt token (guaranteed Tier 1)
//   bin 254 = immediate trailing local context window (guaranteed Tier 1b)
//   bin 1..253 = recency-weighted selection frequency across trailing prompt tokens (3 mantissa bits/octave).
__device__ __forceinline__ int score_to_bin(uint32_t sc) {
    if (sc == 0u) return 0;
    if ((sc & kWsTierLastRow) != 0u) return 255;
    if ((sc & kWsTierLocal) != 0u) return 254;
    const uint32_t freq = sc & kWsFreqMask;
    if (freq == 0u) return 1;
    const uint32_t bits = __float_as_uint(static_cast<float>(freq));
    const int b = static_cast<int>(bits >> 20) - (0x3F800000 >> 20) + 1;
    return b < 1 ? 1 : (b > 253 ? 253 : b);
}

// Stage 1: accumulates recency-weighted block selection scores across the trailing prompt rows [row0, n_rows) and
// marks the final prompt token's selections + recent appended local blocks.
__global__ void __launch_bounds__(kWsScoreThreads)
warm_seed_score_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ steps, int64_t row0,
                       int64_t n_rows, int64_t cap, int page_size, int b_append_lo, int total_blocks, int skip_block,
                       uint32_t* __restrict__ scores) {
    const int64_t t = row0 + (int64_t) blockIdx.x;
    if (t < n_rows) {
        const int raw_width = steps[t * kStepCount + kStepWidth];
        const int width = raw_width < cap ? raw_width : static_cast<int>(cap);
        const int32_t* qi = ids + t * cap;
        const uint32_t weight = static_cast<uint32_t>(blockIdx.x + 1);
        const bool is_last = (t == n_rows - 1);
        for (int i = (int) threadIdx.x; i < width; i += kWsScoreThreads) {
            const int cell = qi[i];
            if (cell < 0) continue;
            const int b = cell / page_size;
            if (b >= total_blocks || b == skip_block) continue;
            if (i > 0) {
                const int prev = qi[i - 1];
                if (prev >= 0 && prev / page_size == b) continue;
            }
            atomicAdd(&scores[b], weight);
            if (is_last) atomicOr(&scores[b], kWsTierLastRow);
        }
    }
    if (blockIdx.x == 0 && b_append_lo < total_blocks) {
        const int local_lo = max(b_append_lo, total_blocks - kWsLocalTailBlocks);
        for (int b = b_append_lo + (int) threadIdx.x; b < total_blocks; b += kWsScoreThreads) {
            if (b == skip_block) continue;
            if (b >= local_lo) atomicOr(&scores[b], kWsTierLocal);
            else atomicMax(&scores[b], 1u);
        }
    }
}

// Stage 2 (single RT-thread CTA): selects up to n_slots highest-priority blocks via a 256-bin histogram cutoff,
// refreshes already-resident hits, optionally backfills still-empty slots when stage_full is true, assigns physical
// slots via free-first CLOCK without touching decode counters, and writes miss_block/miss_slot/ctl[2] for copy.
__global__ void __launch_bounds__(RT)
warm_seed_select_clock_kernel(KvStreamMap m, const uint32_t* __restrict__ scores, int total_blocks, int skip_block,
                              bool stage_full) {
    __shared__ uint32_t s_hist[256];
    __shared__ int warp_sums[32];
    __shared__ int s_cut_bin;
    __shared__ int s_tie_budget;
    __shared__ int s_tie_used;
    __shared__ int s_n_miss;
    __shared__ int s_hot_miss;
    __shared__ int s_free_slots;
    __shared__ int s_cut;

    const int tid = (int) threadIdx.x;
    const int n_slots = static_cast<int>(m.n_slots);
    const int epoch = m.ctl[0] + 1;

    if (tid < 256) s_hist[tid] = 0u;
    if (tid == 0) {
        s_cut_bin = 1;
        s_tie_budget = n_slots;
        s_tie_used = 0;
        s_n_miss = 0;
        s_hot_miss = 0;
        s_free_slots = 0;
    }
    __syncthreads();

    // 1. Build 256-bin histogram of non-zero block scores.
    for (int b = tid; b < total_blocks; b += RT) {
        const int bin = score_to_bin(scores[b]);
        if (bin > 0) atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    // 2. Descending prefix sum over bins 255..1 to find cut_bin and exact tie_budget <= n_slots.
    if (tid < 256) {
        const int bin = 255 - tid;
        const uint32_t c = bin > 0 ? s_hist[bin] : 0u;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        uint32_t x = c;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t y = __shfl_up_sync(0xffffffffu, x, o);
            if (lane >= o) x += y;
        }
        if (lane == 31) warp_sums[warp] = static_cast<int>(x);
        __syncthreads();
        if (warp == 0) {
            int wv = lane < 8 ? warp_sums[lane] : 0;
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, wv, o);
                if (lane >= o) wv += y;
            }
            if (lane < 8) warp_sums[lane] = wv;
        }
        __syncthreads();
        const int incl = static_cast<int>(x) + (warp > 0 ? warp_sums[warp - 1] : 0);
        const int excl = incl - static_cast<int>(c);
        if (bin > 0 && excl < n_slots && incl >= n_slots) {
            s_cut_bin = bin;
            s_tie_budget = n_slots - excl;
        }
    } else {
        // Match barrier count with tid < 256.
        __syncthreads();
        __syncthreads();
    }
    __syncthreads();

    const int cut_bin = s_cut_bin;
    const int tie_budget = s_tie_budget;

    // 3. Walk descending block IDs so ties within cut_bin prefer more recent prompt blocks.
    //    Already-resident candidates refresh stamp/ref without copying; missing candidates queue into miss_block.
    for (int b = total_blocks - 1 - tid; b >= 0; b -= RT) {
        const int bin = score_to_bin(scores[b]);
        if (bin < cut_bin) continue;
        if (bin == cut_bin && atomicAdd(&s_tie_used, 1) >= tie_budget) continue;
        const int sl = m.page_table[b];
        if (sl >= 0) {
            m.slot_stamp[sl] = epoch;
            m.slot_ref[sl] = 1;
        } else if (sl == -1) {
            const int idx = atomicAdd(&s_n_miss, 1);
            if (idx < n_slots) m.miss_block[idx] = b;
        }
    }
    __syncthreads();

    // Count currently empty slots; backfill ONLY into free slots left unused after hot misses (never evicting warm data).
    int local_free = 0;
    for (int s = tid; s < n_slots; s += RT) {
        if (m.slot_block[s] < 0) ++local_free;
    }
    if (local_free > 0) atomicAdd(&s_free_slots, local_free);
    __syncthreads();

    if (tid == 0) {
        if (s_n_miss > n_slots) s_n_miss = n_slots;
        s_hot_miss = s_n_miss;
    }
    __syncthreads();

    const int hot_miss = s_hot_miss;
    const int free_slots = s_free_slots;
    if (stage_full && free_slots > hot_miss) {
        const int cap_total = free_slots;
        const int sink_end = total_blocks < kWsSinkBlocks ? total_blocks : kWsSinkBlocks;
        // First add initial attention sinks [0, sink_end), then walk backward from total_blocks - 1 down to sink_end.
        if (tid < sink_end && tid != skip_block && scores[tid] == 0u && m.page_table[tid] == -1) {
            const int idx = atomicAdd(&s_n_miss, 1);
            if (idx < cap_total) m.miss_block[idx] = tid;
        }
        __syncthreads();
        for (int base = total_blocks - 1; base >= sink_end && s_n_miss < cap_total; base -= RT) {
            const int b = base - tid;
            if (b >= sink_end && b != skip_block && scores[b] == 0u && m.page_table[b] == -1) {
                const int idx = atomicAdd(&s_n_miss, 1);
                if (idx < cap_total) m.miss_block[idx] = b;
            }
            __syncthreads();
        }
        if (tid == 0 && s_n_miss > cap_total) s_n_miss = cap_total;
        __syncthreads();
    }

    const int need = s_n_miss;
    if (need == 0) {
        if (tid == 0) {
            m.ctl[0] = epoch;
            m.ctl[2] = 0;
        }
        return;
    }

    // 4. Assign victim slots: consume empty slots first (preserving existing slot_ref bits on multi-turn continuations),
    //    then fall back to standard CLOCK sweep skipping slots stamped with `epoch`.
    int hand = m.ctl[1];
    int got = 0;
    if (free_slots > 0) {
        for (int scanned = 0; got < need && scanned < n_slots; scanned += RT) {
            const int j = static_cast<int>((static_cast<long long>(hand) + tid) % n_slots);
            const bool in_range = (scanned + tid) < n_slots;
            const bool cand = in_range && m.slot_block[j] < 0 && m.slot_stamp[j] != epoch;
            int total = 0;
            const int rank = block_scan(cand ? 1 : 0, warp_sums, total);
            const int want = need - got;
            if (tid == 0) s_cut = (scanned + RT <= n_slots) ? RT : (n_slots - scanned);
            __syncthreads();
            if (cand && rank == want - 1) s_cut = tid + 1;
            __syncthreads();
            const int cut = s_cut;
            if (cand && rank < want) {
                m.miss_slot[got + rank] = j;
                m.slot_stamp[j] = epoch;
            }
            got += total < want ? total : want;
            hand = static_cast<int>((static_cast<long long>(hand) + cut) % n_slots);
            __syncthreads();
        }
    }
    for (int scanned = 0; got < need && scanned < 3 * n_slots; scanned += RT) {
        const int j = static_cast<int>((static_cast<long long>(hand) + tid) % n_slots);
        const bool mine = m.slot_stamp[j] == epoch;
        const bool cand = !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
        int total = 0;
        const int rank = block_scan(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (tid == 0) s_cut = RT;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = tid + 1;
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;
        } else if (tid < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        hand = static_cast<int>((static_cast<long long>(hand) + cut) % n_slots);
        __syncthreads();
    }

    // 5. Commit page_table and slot metadata. Hot blocks start referenced (ref=1); filler blocks start unreferenced (ref=0).
    const int placed = got < need ? got : need;
    for (int k = tid; k < placed; k += RT) {
        const int b = m.miss_block[k];
        const int sl = m.miss_slot[k];
        const int old = m.slot_block[sl];
        if (old >= 0) m.page_table[old] = -1;
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = (k < hot_miss) ? 1 : 0;
        m.page_table[b] = sl;
    }
    if (tid == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
    }
}

// Stage 3: D2D block copy from prefill's identity-layout staging pool into resident VRAM slots (all 4 KV formats).
__global__ void __launch_bounds__(128) warm_seed_copy_kernel(KvStreamMap m, Runs r) {
    const int need = m.ctl[2];
    for (int k = (int) blockIdx.x; k < need; k += (int) gridDim.x) {
        const long long b = m.miss_block[k], sl = m.miss_slot[k];
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            if (a >= r.n) break;
            const uint4* src = reinterpret_cast<const uint4*>(r.src[a] + b * r.len[a]);
            uint4* dst = reinterpret_cast<uint4*>(r.dst[a] + sl * r.len[a]);
            for (int i = (int) threadIdx.x; i < r.len[a] / 16; i += (int) blockDim.x) dst[i] = src[i];
        }
    }
}

}  // namespace

bool kv_stream_warm_seed(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& stage, int fmt,
                         const int32_t* ids, const int32_t* steps, int64_t n_rows, int64_t cap, int64_t b_append_lo,
                         int64_t total_blocks, int64_t skip_block, bool stage_full, const QsaShapes& s,
                         uint32_t* scratch, uint64_t scratch_bytes, void* stream) {
    if (m.ctl == nullptr || m.page_table == nullptr || m.slot_block == nullptr || m.slot_stamp == nullptr ||
        m.slot_ref == nullptr || m.miss_block == nullptr || m.miss_slot == nullptr ||
        m.n_slots < kKvStreamMinSlots || m.n_blocks <= 0 || ids == nullptr || steps == nullptr ||
        scratch == nullptr || n_rows <= 0 || cap <= 0 || s.page_size <= 0 || !stage.present())
        return true;

    const int64_t tb = std::min<int64_t>(total_blocks, m.n_blocks);
    if (tb <= 0 || tb > INT_MAX) return true;
    const uint64_t need_bytes = static_cast<uint64_t>(tb) * sizeof(uint32_t);
    if (scratch_bytes < need_bytes) return true;

    const Runs r = runs_of(slots, stage, fmt, s);
    if (r.n <= 0 || r.n > 4) return true;
    for (int a = 0; a < r.n; ++a) {
        if (r.src[a] == nullptr || r.dst[a] == nullptr || r.len[a] <= 0 || (r.len[a] & 15) != 0 ||
            (((uintptr_t) r.src[a] | (uintptr_t) r.dst[a]) & 15u) != 0)
            return true;
    }

    const int skip = (skip_block >= 0 && skip_block < tb) ? static_cast<int>(skip_block) : -1;
    const int64_t app_lo = std::clamp<int64_t>(b_append_lo, 0, tb);
    const int64_t trail = std::min<int64_t>(n_rows, kWsMaxTrailRows);
    const int64_t row0 = n_rows - trail;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);

    auto fail = [](const char* what, cudaError_t e) {
        (void) cudaGetLastError();
        basalt::log::error("basalt", "kv_stream: warm seed %s: %s", what, cudaGetErrorString(e));
        return false;
    };

    if (const cudaError_t e = cudaMemsetAsync(scratch, 0, static_cast<size_t>(need_bytes), cs); e != cudaSuccess)
        return fail("zero scratch", e);
    warm_seed_score_kernel<<<static_cast<unsigned>(trail), kWsScoreThreads, 0, cs>>>(
        ids, steps, row0, n_rows, cap, static_cast<int>(s.page_size), static_cast<int>(app_lo), static_cast<int>(tb),
        skip, scratch);
    if (const cudaError_t e = cudaPeekAtLastError(); e != cudaSuccess) return fail("score", e);

    warm_seed_select_clock_kernel<<<1, RT, 0, cs>>>(m, scratch, static_cast<int>(tb), skip, stage_full);
    if (const cudaError_t e = cudaPeekAtLastError(); e != cudaSuccess) return fail("select", e);

    const unsigned copy_grid = static_cast<unsigned>(std::min<int64_t>(256, m.n_slots));
    warm_seed_copy_kernel<<<copy_grid, 128, 0, cs>>>(m, r);
    if (const cudaError_t e = cudaPeekAtLastError(); e != cudaSuccess) return fail("copy", e);
    return true;
}

}  // namespace basalt::kernels
