// src/models/mistral5/kernels/tp_idx_merge.cuh - exchange and exact global-position merge of TP=2 even/odd sharded
// indexer top-k candidates (included inside tp_ops.cu after sdsa_topk.cuh).
//
// For even 256 <= top_k <= 2048, uses a 2-round exact quantile + compact local_pos protocol (512 threads, 2 blocks/SM,
// ~38 KiB total SMEM, zero TopRadixShared overhead):
//   Round 1: exchange 64 descending key quantiles per rank (256 B/row) to compute identical (lo_thr, hi_thr) bounds.
//   Round 2: send only guaranteed winners (> hi_thr) and boundary ties (== hi_thr, == lo_thr) as compact local_pos
//            (uint16_t up to 128K keys, 3x20-bit packed uint64_t up to 2M keys, uint32_t beyond), plus full
//            (key, gpos) uint64_t only for strictly-interior keys (lo_thr < key < hi_thr; provably <= 98/rank for M=64).
#pragma once

namespace basalt::models::mistral5 {
namespace {

constexpr int kIdxMergeMaxK = 2048;
constexpr int kIdxMergeMinCompactK = 256;
constexpr int kIdxMergeCmpThreads = 512;
constexpr int kIdxMergeQuant = 64;
constexpr int kIdxMergeDeltaChunks = 32;
constexpr int kIdxMergeDeltaMinN = 64;
constexpr int kIdxMergeMidMax = 256;   // per-rank bound (theoretical max <= 98 for M=64, top_k <= 2048)
constexpr size_t kIdxMergeSmem = (size_t) kIdxMergeMaxK * 4u * sizeof(uint64_t);   // legacy 1-round small top_k
constexpr size_t kIdxMergeCompactSmem = (size_t) kIdxMergeMaxK * 4u * sizeof(uint32_t) +
                                        (size_t) kIdxMergeMidMax * 2u * sizeof(uint64_t);   // 36 KiB

__device__ __forceinline__ bool idx_aligned16_dev(const void* p) { return ((uintptr_t) p & 15u) == 0u; }

__device__ __forceinline__ uint64_t idx_merge_elem_at(const uint64_t* __restrict__ a, int na,
                                                      const uint64_t* __restrict__ b, int nb, int64_t idx) {
    int lo = idx > nb ? (int) (idx - nb) : 0;
    int hi = idx < na ? (int) idx : na;
    while (lo < hi) {
        const int i = (lo + hi) >> 1;
        const int j = (int) idx - 1 - i;
        if ((uint32_t) a[i] < (uint32_t) b[j]) lo = i + 1;
        else hi = i;
    }
    const int j = (int) idx - lo;
    if (lo < na && (j >= nb || (uint32_t) a[lo] < (uint32_t) b[j])) return a[lo];
    return b[j];
}

__device__ __forceinline__ uint32_t idx_merge_u32_at(const uint32_t* __restrict__ a, int na,
                                                     const uint32_t* __restrict__ b, int nb, int idx) {
    int lo = idx > nb ? idx - nb : 0;
    int hi = idx < na ? idx : na;
    while (lo < hi) {
        const int i = (lo + hi) >> 1;
        const int j = idx - 1 - i;
        if (a[i] < b[j]) lo = i + 1;
        else hi = i;
    }
    const int j = idx - lo;
    if (lo < na && (j >= nb || a[lo] < b[j])) return a[lo];
    return b[j];
}

__device__ __forceinline__ int idx_lb_u32(const uint32_t* __restrict__ arr, int n, uint32_t v) {
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (arr[mid] < v) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__device__ __forceinline__ int idx_ub_u32(const uint32_t* __restrict__ arr, int n, uint32_t v) {
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (arr[mid] <= v) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__device__ __forceinline__ int64_t idx_local_len_d(int64_t global_len, int shard_rank) {
    return shard_rank < 0 ? global_len : (global_len <= shard_rank ? 0 : (global_len + 1 - shard_rank) >> 1);
}

__device__ __forceinline__ int idx_q_pos(int n, int s) {
    return s == kIdxMergeQuant - 1 ? (n - 1) : (int) (((int64_t) s * (int64_t) (n - 1)) / (kIdxMergeQuant - 1));
}

__device__ __forceinline__ int idx_lb_ge_q(const uint32_t* __restrict__ q, int n, uint32_t t) {
    int lo = 0, hi = kIdxMergeQuant;
    while (lo < hi) {
        const int m = (lo + hi) >> 1;
        if (q[m] >= t) lo = m + 1;
        else hi = m;
    }
    return lo > 0 ? idx_q_pos(n, lo - 1) + 1 : 0;
}

__device__ __forceinline__ int idx_ub_gt_q(const uint32_t* __restrict__ q, int n, uint32_t t) {
    int lo = 0, hi = kIdxMergeQuant;
    while (lo < hi) {
        const int m = (lo + hi) >> 1;
        if (q[m] <= t) hi = m;
        else lo = m + 1;
    }
    return lo < kIdxMergeQuant ? idx_q_pos(n, lo) : n;
}

__device__ __forceinline__ int idx_pos_bytes(int mode, int n_pos) {
    if (n_pos <= 0) return 0;
    const int raw = mode == 1 ? n_pos * 2 : (mode == 2 ? ((n_pos + 2) / 3) * 8 : n_pos * 4);
    return (raw + 15) & ~15;
}

__device__ __forceinline__ int idx_pick_pos_mode(int64_t gn) {
    if (gn <= 131072) return 1;    // local_pos <= 65535 -> uint16_t
    if (gn <= 2097152) return 2;   // local_pos < 2^20 -> 3 per uint64_t
    return 3;                      // uint32_t
}

__device__ __forceinline__ int cmp_excl_scan(int32_t* scratch, int cnt, int& total) {
    constexpr int kWarps = kIdxMergeCmpThreads >> 5;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    int inc = cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += y;
    }
    if (lane == 31) scratch[warp] = inc;
    __syncthreads();
    int wv = lane < kWarps ? scratch[lane] : 0;
#pragma unroll
    for (int o = 1; o < kWarps; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, wv, o);
        if (lane >= o) wv += y;
    }
    total = __shfl_sync(0xffffffffu, wv, kWarps - 1);
    const int prev = __shfl_sync(0xffffffffu, wv, warp > 0 ? warp - 1 : 0);
    // Callers synchronize before reusing `scratch` (avoids an extra barrier register spill in compact kernel).
    return (warp > 0 ? prev : 0) + (inc - cnt);
}

template <class T, bool kDesc>
__device__ __forceinline__ void cmp_bitonic_sort(T* arr, int n_sort) {
    const int tid = (int) threadIdx.x;
    for (int k = 2; k <= n_sort; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int p = tid; p < (n_sort >> 1); p += kIdxMergeCmpThreads) {
                const int ix = ((p & ~(j - 1)) << 1) | (p & (j - 1));
                const int ixj = ix | j;
                const bool desc = kDesc ? ((ix & k) == 0) : ((ix & k) != 0);
                const T a = arr[ix];
                const T b = arr[ixj];
                if ((desc && a < b) || (!desc && a > b)) {
                    arr[ix] = b;
                    arr[ixj] = a;
                }
            }
            if (j >= 32 || j == 1) __syncthreads();
            else __syncwarp();
        }
    }
}

template <bool kMulti, bool kP2P>
__device__ __forceinline__ bool idx_grid_exchange(uint64_t ep, SyncArgs sa) {
    const bool ok = threadIdx.x != 0 ||
                    exchange<kMulti, kP2P>(ep, sa.my_epoch, sa.my_sig, sa.peer_sig, sa.arrive_cnt, sa.local_ready,
                                            sa.abort_flag, sa.timeout_flag);
    // On multi-block P2P, non-last blocks return once my_sig >= ep; wait for local my_epoch >= ep as well so the last
    // block has atomically wrapped arrive_cnt back to 0 before any block enters Round 2 inside the same kernel.
    bool ep_ok = true;
    if constexpr (kMulti && kP2P) {
        if (threadIdx.x == 0 && ok) ep_ok = spin_wait_gpu_sig(sa.my_epoch, ep, sa.abort_flag, sa.timeout_flag);
    }
    return !__syncthreads_or(!ok || !ep_ok);
}

// Encode `n_ab` sorted local_pos (< 2^21) as 32 parallel LEB128 delta chunks prefixed by uint16_t ch_off[32].
__device__ __forceinline__ int idx_push_delta_ab_run(int n_ab, const uint32_t* __restrict__ src,
                                                     uint32_t* __restrict__ stage, uint8_t* __restrict__ dst,
                                                     int& s_ab_bytes_ref) {
    const int tid = (int) threadIdx.x;
    if (tid < kIdxMergeDeltaChunks) {
        const int c = tid;
        const int c0 = (c * n_ab) / kIdxMergeDeltaChunks;
        const int c1 = ((c + 1) * n_ab) / kIdxMergeDeltaChunks;
        uint32_t prev = 0u;
        int len = 0;
        for (int i = c0; i < c1; ++i) {
            const uint32_t v = src[i];
            const uint32_t d = v - prev;
            prev = v;
            len += d < 0x80u ? 1 : (d < 0x4000u ? 2 : 3);
        }
        int inc = len;
#pragma unroll
        for (int o = 1; o < kIdxMergeDeltaChunks; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, inc, o);
            if (c >= o) inc += y;
        }
        const int off = kIdxMergeDeltaChunks * 2 + (inc - len);
        const int total = __shfl_sync(0xffffffffu, inc, kIdxMergeDeltaChunks - 1);
        const int ab_bytes = (kIdxMergeDeltaChunks * 2 + total + 15) & ~15;
        uint8_t* sb = reinterpret_cast<uint8_t*>(stage);
        reinterpret_cast<uint16_t*>(sb)[c] = (uint16_t) off;
        uint8_t* p = sb + off;
        prev = 0u;
        for (int i = c0; i < c1; ++i) {
            const uint32_t v = src[i];
            const uint32_t d = v - prev;
            prev = v;
            if (d < 0x80u) {
                *p++ = (uint8_t) d;
            } else if (d < 0x4000u) {
                *p++ = (uint8_t) ((d & 0x7Fu) | 0x80u);
                *p++ = (uint8_t) (d >> 7);
            } else {
                *p++ = (uint8_t) ((d & 0x7Fu) | 0x80u);
                *p++ = (uint8_t) (((d >> 7) & 0x7Fu) | 0x80u);
                *p++ = (uint8_t) (d >> 14);
            }
        }
        if (c == kIdxMergeDeltaChunks - 1) {
            for (int z = kIdxMergeDeltaChunks * 2 + total; z < ab_bytes; ++z) sb[z] = 0u;
            s_ab_bytes_ref = ab_bytes;
        }
    }
    __syncthreads();
    const int ab_bytes = s_ab_bytes_ref;
    const int vecs = ab_bytes >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(stage);
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    for (int i = tid; i < vecs; i += kIdxMergeCmpThreads) st_wt_v4_u32(d4 + i, s4[i]);
    return ab_bytes;
}

__device__ __forceinline__ void idx_pull_delta_ab_gpos(int n_ab, int ab_bytes, const uint8_t* __restrict__ src,
                                                       uint32_t* __restrict__ stage, uint32_t* __restrict__ dst,
                                                       uint32_t peer_rank) {
    const int tid = (int) threadIdx.x;
    const int vecs = ab_bytes >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* st4 = reinterpret_cast<uint4*>(stage);
    for (int i = tid; i < vecs; i += kIdxMergeCmpThreads) st4[i] = ld_cg_v4_u32(s4 + i);
    __syncthreads();
    if (tid < kIdxMergeDeltaChunks) {
        const int c = tid;
        const int c0 = (c * n_ab) / kIdxMergeDeltaChunks;
        const int c1 = ((c + 1) * n_ab) / kIdxMergeDeltaChunks;
        const uint8_t* sb = reinterpret_cast<const uint8_t*>(stage);
        const uint8_t* p = sb + reinterpret_cast<const uint16_t*>(sb)[c];
        uint32_t val = 0u;
        for (int i = c0; i < c1; ++i) {
            uint32_t d = *p++;
            if (d & 0x80u) {
                d &= 0x7Fu;
                uint32_t b1 = *p++;
                d |= (b1 & 0x7Fu) << 7;
                if (b1 & 0x80u) d |= (uint32_t) (*p++) << 14;
            }
            val += d;
            dst[i] = (val << 1) | peer_rank;
        }
    }
}

// Pack `n_pos` local positions from `src` into 16B-padded `dst` (for mode 1/2; mode 3 reads `src` directly) and push.
__device__ __forceinline__ void idx_push_packed_pos(int mode, int n_pos, const uint32_t* __restrict__ src,
                                                    uint32_t* __restrict__ stage, uint8_t* __restrict__ dst) {
    const int tid = (int) threadIdx.x;
    const int pb = idx_pos_bytes(mode, n_pos);
    if (pb == 0) return;
    const int vecs = pb >> 4;
    if (mode == 1) {
        uint16_t* s16 = reinterpret_cast<uint16_t*>(stage);
        const int pad_n = pb >> 1;
        for (int i = tid; i < pad_n; i += kIdxMergeCmpThreads) s16[i] = i < n_pos ? (uint16_t) src[i] : (uint16_t) 0u;
    } else if (mode == 2) {
        uint64_t* s64 = reinterpret_cast<uint64_t*>(stage);
        const int groups = (n_pos + 2) / 3;
        const int pad_g = pb >> 3;
        for (int g = tid; g < pad_g; g += kIdxMergeCmpThreads) {
            if (g < groups) {
                const int i = g * 3;
                const uint64_t p0 = src[i];
                const uint64_t p1 = i + 1 < n_pos ? src[i + 1] : 0u;
                const uint64_t p2 = i + 2 < n_pos ? src[i + 2] : 0u;
                s64[g] = p0 | (p1 << 20) | (p2 << 40);
            } else {
                s64[g] = 0u;
            }
        }
    }
    if (mode != 3) __syncthreads();
    const uint4* s4 = reinterpret_cast<const uint4*>(mode == 3 ? src : stage);
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    for (int i = tid; i < vecs; i += kIdxMergeCmpThreads) st_wt_v4_u32(d4 + i, s4[i]);
}

// Pull `n_pos` packed positions from `src` via `stage` and unpack into global positions in `dst`.
__device__ __forceinline__ void idx_pull_packed_gpos(int mode, int n_pos, const uint8_t* __restrict__ src,
                                                     uint32_t* __restrict__ stage, uint32_t* __restrict__ dst,
                                                     uint32_t peer_rank) {
    const int tid = (int) threadIdx.x;
    const int pb = idx_pos_bytes(mode, n_pos);
    if (pb == 0) return;
    const int vecs = pb >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* st4 = reinterpret_cast<uint4*>(stage);
    for (int i = tid; i < vecs; i += kIdxMergeCmpThreads) st4[i] = ld_cg_v4_u32(s4 + i);
    __syncthreads();
    if (mode == 1) {
        const uint16_t* s16 = reinterpret_cast<const uint16_t*>(stage);
        for (int i = tid; i < n_pos; i += kIdxMergeCmpThreads) dst[i] = ((uint32_t) s16[i] << 1) | peer_rank;
    } else if (mode == 2) {
        const uint64_t* s64 = reinterpret_cast<const uint64_t*>(stage);
        const int groups = (n_pos + 2) / 3;
        for (int g = tid; g < groups; g += kIdxMergeCmpThreads) {
            const uint64_t w = s64[g];
            const int i = g * 3;
            dst[i] = ((uint32_t) (w & 0xFFFFFu) << 1) | peer_rank;
            if (i + 1 < n_pos) dst[i + 1] = ((uint32_t) ((w >> 20) & 0xFFFFFu) << 1) | peer_rank;
            if (i + 2 < n_pos) dst[i + 2] = ((uint32_t) ((w >> 40) & 0xFFFFFu) << 1) | peer_rank;
        }
    } else {
        for (int i = tid; i < n_pos; i += kIdxMergeCmpThreads) dst[i] = (stage[i] << 1) | peer_rank;
    }
}

template <bool kMulti, bool kP2P>
__global__ void __launch_bounds__(kIdxMergeCmpThreads, 2) tp_idx_topk_merge_compact_kernel(
    const uint64_t* __restrict__ local_cand, const int32_t* __restrict__ pos, int top_k, int32_t* __restrict__ sel,
    SyncArgs sa) {
    bk::pdl_wait();
    const int tid = (int) threadIdx.x;
    const int r = (int) blockIdx.x;
    __shared__ uint64_t s_ep1;
    __shared__ __align__(16) uint32_t s_qa[kIdxMergeQuant], s_qb[kIdxMergeQuant];
    __shared__ uint32_t s_lo, s_hi;
    __shared__ __align__(16) uint32_t s_p_hdr[8];
    __shared__ int32_t s_wsum[16], s_wt[16];
    __shared__ int s_n_ab, s_n_eh, s_n_mi, s_n_el;
    __shared__ int s_eh_cut_ok, s_el_cut_ok, s_k_peh, s_k_pel, s_k_mwin, s_n_mw, s_ab_bytes;
    __shared__ uint32_t s_eh_cut, s_el_cut;

    if (tid == 0) {
        s_ep1 = next_epoch<kMulti>(sa.my_epoch);
        if constexpr (!kMulti) *sa.my_epoch = s_ep1 + 1;
    }
    __syncthreads();
    const uint64_t ep1 = s_ep1;
    const uint64_t ep2 = ep1 + 1;
    const int slot1 = (int) (ep1 & (TpSync::kSlots - 1));
    const int slot2 = (int) (ep2 & (TpSync::kSlots - 1));

    const int64_t gn = (int64_t) pos[r] + 1;
    const bool active = gn > top_k;
    const int n_mine = active ? (int) min((int64_t) top_k, idx_local_len_d(gn, sa.rank)) : 0;
    const int n_peer = active ? (int) min((int64_t) top_k, idx_local_len_d(gn, 1 - sa.rank)) : 0;
    const int total = n_mine + n_peer;
    const bool need_sel = active && total > top_k;
    const uint32_t my_rank = (uint32_t) sa.rank;
    const uint32_t peer_rank = 1u - my_rank;

    extern __shared__ __align__(16) uint8_t dyn_smem[];
    uint32_t* s_mkey = reinterpret_cast<uint32_t*>(dyn_smem);
    uint32_t* s_mgpos = s_mkey + kIdxMergeMaxK;
    uint32_t* s_buf_a = s_mgpos + kIdxMergeMaxK;
    uint32_t* s_buf_b = s_buf_a + kIdxMergeMaxK;
    uint64_t* s_mid_all = reinterpret_cast<uint64_t*>(s_buf_b + kIdxMergeMaxK);

    const uint64_t* mine = local_cand + (size_t) r * top_k;
    uint8_t* peer_dst1 = reinterpret_cast<uint8_t*>(sa.peer_recv + (size_t) slot1 * sa.stride) +
                         (size_t) r * top_k * sizeof(uint64_t);
    const uint8_t* my_src1 = reinterpret_cast<const uint8_t*>(sa.my_recv + (size_t) slot1 * sa.stride) +
                             (size_t) r * top_k * sizeof(uint64_t);
    uint8_t* peer_dst2 = reinterpret_cast<uint8_t*>(sa.peer_recv + (size_t) slot2 * sa.stride) +
                         (size_t) r * top_k * sizeof(uint64_t);
    const uint8_t* my_src2 = reinterpret_cast<const uint8_t*>(sa.my_recv + (size_t) slot2 * sa.stride) +
                             (size_t) r * top_k * sizeof(uint64_t);

    int n_sort = 1;
    while (n_sort < n_mine) n_sort <<= 1;
    if (active) {
        for (int i = tid; i < n_mine; i += kIdxMergeCmpThreads) {
            const uint64_t e = mine[i];
            const uint32_t k = (uint32_t) (e >> 32);
            const uint32_t gp = (uint32_t) e;
            s_mkey[i] = k;
            s_mgpos[i] = gp;
            s_buf_a[i] = need_sel ? k : (gp >> 1);
        }
        if (need_sel) {
            for (int i = tid + n_mine; i < n_sort; i += kIdxMergeCmpThreads) s_buf_a[i] = 0u;
        }
        __syncthreads();
    }

    if (need_sel) {
        cmp_bitonic_sort<uint32_t, true>(s_buf_a, n_sort);
        if (tid < kIdxMergeQuant) s_qa[tid] = s_buf_a[idx_q_pos(n_mine, tid)];
        __syncthreads();
        if (tid < (kIdxMergeQuant >> 2)) {
            st_wt_v4_u32(reinterpret_cast<uint4*>(peer_dst1) + tid, reinterpret_cast<const uint4*>(s_qa)[tid]);
        }
    } else if (active) {
        idx_push_packed_pos(1, n_mine, s_buf_a, s_buf_b, peer_dst1);
    }
    __syncthreads();
    bk::pdl_launch_dependents();
    if (!idx_grid_exchange<kMulti, kP2P>(ep1, sa)) return;

    int32_t* out = sel + (size_t) r * top_k;
    if (active && !need_sel) {
        idx_pull_packed_gpos(1, n_peer, my_src1, s_buf_a, s_buf_b, peer_rank);
        __syncthreads();
        for (int j = tid; j < n_mine; j += kIdxMergeCmpThreads) {
            const uint32_t gp = s_mgpos[j];
            out[j + idx_lb_u32(s_buf_b, n_peer, gp)] = (int32_t) gp;
        }
        for (int j = tid; j < n_peer; j += kIdxMergeCmpThreads) {
            const uint32_t gp = s_buf_b[j];
            out[j + idx_lb_u32(s_mgpos, n_mine, gp)] = (int32_t) gp;
        }
        __syncthreads();
        (void) idx_grid_exchange<kMulti, kP2P>(ep2, sa);
        return;
    }

    int mode = 0;
    uint32_t lo_thr = 0u, hi_thr = 0u;
    if (need_sel) {
        mode = idx_pick_pos_mode(gn);
        if (tid < (kIdxMergeQuant >> 2)) {
            reinterpret_cast<uint4*>(s_qb)[tid] = ld_cg_v4_u32(reinterpret_cast<const uint4*>(my_src1) + tid);
        }
        __syncthreads();

        uint32_t my_lo = 0u, my_hi = 0xffffffffu;
        if (tid < 2 * kIdxMergeQuant) {
            const uint32_t t = tid < kIdxMergeQuant ? s_qa[tid] : s_qb[tid - kIdxMergeQuant];
            if (idx_lb_ge_q(s_qa, n_mine, t) + idx_lb_ge_q(s_qb, n_peer, t) >= top_k) my_lo = t;
            if (idx_ub_gt_q(s_qa, n_mine, t) + idx_ub_gt_q(s_qb, n_peer, t) <= top_k) my_hi = t;
            const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                my_lo = max(my_lo, __shfl_xor_sync(0xffffffffu, my_lo, o));
                my_hi = min(my_hi, __shfl_xor_sync(0xffffffffu, my_hi, o));
            }
            if (lane == 0) {
                s_wsum[warp] = (int32_t) my_lo;
                s_wt[warp] = (int32_t) my_hi;
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t lo = (uint32_t) s_wsum[0], hi = (uint32_t) s_wt[0];
            for (int w = 1; w < 4; ++w) {
                lo = max(lo, (uint32_t) s_wsum[w]);
                hi = min(hi, (uint32_t) s_wt[w]);
            }
            if (hi < lo) hi = lo;
            s_lo = lo;
            s_hi = hi;
        }
        __syncthreads();
        lo_thr = s_lo;
        hi_thr = s_hi;

        // Partition mine[0..n_mine) (4 contiguous elements/thread) in ascending gpos order.
        const int base = tid << 2;
        int c_ab = 0, c_eh = 0, c_mi = 0, c_el = 0;
        const bool eq_split = lo_thr < hi_thr;
        uint8_t cls[4];
        uint32_t ks[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int idx = base + q;
            const bool v = idx < n_mine;
            const uint32_t k = v ? s_mkey[idx] : 0u;
            ks[q] = k;
            if (!v) cls[q] = 0u;
            else if (k > hi_thr) { ++c_ab; cls[q] = 1u; }
            else if (eq_split && k == hi_thr) { ++c_eh; cls[q] = 2u; }
            else if (k > lo_thr) { ++c_mi; cls[q] = 3u; }
            else if (k == lo_thr) { ++c_el; cls[q] = 4u; }
            else cls[q] = 0u;
        }
        int t1 = 0, t2 = 0;
        const int o1 = cmp_excl_scan(s_wsum, c_ab | (c_eh << 16), t1);
        const int o2 = cmp_excl_scan(s_wt, c_mi | (c_el << 16), t2);
        const int n_ab = t1 & 0xFFFF, n_eh = t1 >> 16, n_mi = t2 & 0xFFFF, n_el = t2 >> 16;
        if (tid == 0) {
            s_n_ab = n_ab;
            s_n_eh = n_eh;
            s_n_mi = n_mi;
            s_n_el = n_el;
        }
        int pab = o1 & 0xFFFF;
        int peh = n_ab + (o1 >> 16);
        int pmi = o2 & 0xFFFF;
        int pel = n_ab + n_eh + (o2 >> 16);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int idx = base + q;
            if (cls[q] == 1u) s_buf_b[pab++] = s_mgpos[idx] >> 1;
            else if (cls[q] == 2u) s_buf_b[peh++] = s_mgpos[idx] >> 1;
            else if (cls[q] == 3u) s_mid_all[pmi++] = ((uint64_t) ks[q] << 32) | s_mgpos[idx];
            else if (cls[q] == 4u) s_buf_b[pel++] = s_mgpos[idx] >> 1;
        }
        __syncthreads();

        const int n_eq = n_eh + n_el;
        const bool use_delta = mode != 3 && n_ab >= kIdxMergeDeltaMinN;
        int ab_bytes = 0;
        if (use_delta) {
            ab_bytes = idx_push_delta_ab_run(n_ab, s_buf_b, s_buf_a, peer_dst2 + 32, s_ab_bytes);
        } else {
            ab_bytes = idx_pos_bytes(mode, n_ab);
            if (n_ab > 0) idx_push_packed_pos(mode, n_ab, s_buf_b, s_buf_a, peer_dst2 + 32);
        }
        if (n_eq > 0) {
            if (mode != 3) __syncthreads();
            idx_push_packed_pos(mode, n_eq, s_buf_b + n_ab, s_buf_a, peer_dst2 + 32 + ab_bytes);
        }
        const int eq_bytes = idx_pos_bytes(mode, n_eq);
        if (tid == 0) {
            const uint32_t m_word = (uint32_t) mode | (use_delta ? 0x100u : 0u);
            st_wt_v4_u32(reinterpret_cast<uint4*>(peer_dst2),
                         make_uint4(m_word, (uint32_t) n_ab, (uint32_t) n_eh, (uint32_t) n_mi));
            st_wt_v4_u32(reinterpret_cast<uint4*>(peer_dst2) + 1,
                         make_uint4((uint32_t) n_el, lo_thr, hi_thr, (uint32_t) ab_bytes));
        }
        if (n_mi > 0) {
            uint64_t* mid_dst = reinterpret_cast<uint64_t*>(peer_dst2 + 32 + ab_bytes + eq_bytes);
            const int pairs = n_mi >> 1;
            for (int i = tid; i < pairs; i += kIdxMergeCmpThreads) {
                st_wt_v4_u32(reinterpret_cast<uint4*>(mid_dst) + i, reinterpret_cast<const uint4*>(s_mid_all)[i]);
            }
            if ((n_mi & 1) != 0 && tid == 0) st_wt_u64(mid_dst + (n_mi - 1), s_mid_all[n_mi - 1]);
        }
    }
    __syncthreads();
    if (!idx_grid_exchange<kMulti, kP2P>(ep2, sa) || !need_sel) return;

    if (tid == 0) {
        reinterpret_cast<uint4*>(s_p_hdr)[0] = ld_cg_v4_u32(reinterpret_cast<const uint4*>(my_src2));
        reinterpret_cast<uint4*>(s_p_hdr)[1] = ld_cg_v4_u32(reinterpret_cast<const uint4*>(my_src2) + 1);
    }
    __syncthreads();
    const uint32_t p_mword = s_p_hdr[0];
    const int p_mode = (int) (p_mword & 0xFFu);
    const bool p_delta = (p_mword & 0x100u) != 0u;
    const int p_ab = (int) s_p_hdr[1];
    const int p_eh = (int) s_p_hdr[2];
    const int p_mi = (int) s_p_hdr[3];
    const int p_el = (int) s_p_hdr[4];
    const int p_ab_bytes = (int) s_p_hdr[7];
    const int p_eq = p_eh + p_el;
    const int p_eq_bytes = idx_pos_bytes(p_mode, p_eq);
    const int p_pb = p_ab_bytes + p_eq_bytes;
    const int n_ab = s_n_ab, n_eh = s_n_eh, n_mi = s_n_mi, n_el = s_n_el;
    const bool eq_split = lo_thr < hi_thr;

    if (p_ab > 0) {
        if (p_delta) idx_pull_delta_ab_gpos(p_ab, p_ab_bytes, my_src2 + 32, s_buf_a, s_buf_b, peer_rank);
        else idx_pull_packed_gpos(p_mode, p_ab, my_src2 + 32, s_buf_a, s_buf_b, peer_rank);
        __syncthreads();
    }
    if (p_eq > 0) {
        idx_pull_packed_gpos(p_mode, p_eq, my_src2 + 32 + p_ab_bytes, s_buf_a, s_buf_b + p_ab, peer_rank);
        __syncthreads();
    }

    const uint32_t* p_above = s_buf_b;
    const uint32_t* p_eq_hi = s_buf_b + p_ab;
    const uint32_t* p_eq_lo = s_buf_b + p_ab + p_eh;

    int rem = top_k - (n_ab + p_ab);
    const int eh_need = (eq_split && rem > 0) ? min(rem, n_eh + p_eh) : 0;
    rem -= eh_need;
    const int mid_need = (eq_split && rem > 0) ? min(rem, n_mi + p_mi) : 0;
    rem -= mid_need;
    const int el_need = rem > 0 ? min(rem, n_el + p_el) : 0;

    if (tid == 0) {
        s_eh_cut_ok = 0;
        s_el_cut_ok = 0;
        s_k_peh = eh_need == n_eh + p_eh ? p_eh : 0;
        s_k_pel = el_need == n_el + p_el ? p_el : 0;
        s_k_mwin = 0;
    }
    __syncthreads();

    if (eh_need > 0 && eh_need < n_eh + p_eh) {
        const int base = tid << 2;
        uint8_t m = 0u;
        int cnt = 0;
#pragma unroll
        for (int q = 0; q < 4; ++q)
            if (base + q < n_mine && s_mkey[base + q] == hi_thr) { m |= (uint8_t) (1u << q); ++cnt; }
        int tot = 0, off = cmp_excl_scan(s_wsum, cnt, tot);
#pragma unroll
        for (int q = 0; q < 4; ++q) if ((m >> q) & 1u) s_buf_a[off++] = s_mgpos[base + q];
        __syncthreads();
        if (tid == 0) {
            const uint32_t cut = idx_merge_u32_at(s_buf_a, n_eh, p_eq_hi, p_eh, eh_need - 1);
            s_eh_cut = cut; s_eh_cut_ok = 1; s_k_peh = idx_ub_u32(p_eq_hi, p_eh, cut);
        }
        __syncthreads();
    }
    if (el_need > 0 && el_need < n_el + p_el) {
        const int base = tid << 2;
        uint8_t m = 0u;
        int cnt = 0;
#pragma unroll
        for (int q = 0; q < 4; ++q)
            if (base + q < n_mine && s_mkey[base + q] == lo_thr) { m |= (uint8_t) (1u << q); ++cnt; }
        int tot = 0, off = cmp_excl_scan(s_wsum, cnt, tot);
#pragma unroll
        for (int q = 0; q < 4; ++q) if ((m >> q) & 1u) s_buf_a[off++] = s_mgpos[base + q];
        __syncthreads();
        if (tid == 0) {
            const uint32_t cut = idx_merge_u32_at(s_buf_a, n_el, p_eq_lo, p_el, el_need - 1);
            s_el_cut = cut; s_el_cut_ok = 1; s_k_pel = idx_ub_u32(p_eq_lo, p_el, cut);
        }
        __syncthreads();
    }

    // Resolve strictly-interior mid keys using exact 64-bit bitonic sort on (key << 32) | (~gpos) (no TopRadixShared).
    uint32_t* s_mwin_mid = reinterpret_cast<uint32_t*>(s_mid_all);
    if (mid_need > 0) {
        const uint64_t* p_mid_src = reinterpret_cast<const uint64_t*>(my_src2 + 32 + p_pb);
        if (mid_need == n_mi + p_mi) {
            for (int i = tid; i < p_mi; i += kIdxMergeCmpThreads) s_mwin_mid[i] = (uint32_t) ld_cg_u64(p_mid_src + i);
            if (tid == 0) s_k_mwin = p_mi;
        } else {
            const int tot_mid = n_mi + p_mi;
            int m_sort = 1;
            while (m_sort < tot_mid) m_sort <<= 1;
            for (int i = tid; i < n_mi; i += kIdxMergeCmpThreads) {
                const uint64_t e = s_mid_all[i];
                s_mid_all[i] = (e & 0xFFFFFFFF00000000ull) | (uint64_t) (0xFFFFFFFFu - (uint32_t) e);
            }
            for (int i = tid; i < p_mi; i += kIdxMergeCmpThreads) {
                const uint64_t e = ld_cg_u64(p_mid_src + i);
                s_mid_all[n_mi + i] = (e & 0xFFFFFFFF00000000ull) | (uint64_t) (0xFFFFFFFFu - (uint32_t) e);
            }
            for (int i = tid + tot_mid; i < m_sort; i += kIdxMergeCmpThreads) s_mid_all[i] = 0ull;
            __syncthreads();
            cmp_bitonic_sort<uint64_t, true>(s_mid_all, m_sort);
            for (int i = tid; i < mid_need; i += kIdxMergeCmpThreads)
                s_buf_a[i] = 0xFFFFFFFFu - (uint32_t) s_mid_all[i];
            __syncthreads();
            int w_sort = 1;
            while (w_sort < mid_need) w_sort <<= 1;
            for (int i = tid; i < w_sort; i += kIdxMergeCmpThreads)
                s_mwin_mid[i] = i < mid_need ? s_buf_a[i] : 0xFFFFFFFFu;
            __syncthreads();
            cmp_bitonic_sort<uint32_t, false>(s_mwin_mid, w_sort);
            if (tid == 0) s_k_mwin = mid_need;
        }
        __syncthreads();
    }

    const int eh_cut_ok = s_eh_cut_ok, el_cut_ok = s_el_cut_ok;
    const uint32_t eh_cut = s_eh_cut, el_cut = s_el_cut;
    const bool all_eh = eh_need == n_eh + p_eh;
    const bool all_mi = eq_split && mid_need == n_mi + p_mi;
    const bool all_el = el_need == n_el + p_el;

    // Compact mine's winners (excluding partial mid, which lives in s_mwin_mid) into s_buf_a in ascending gpos order.
    {
        const int base = tid << 2;
        uint8_t wm = 0u;
        int cnt = 0;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int idx = base + q;
            bool win = false;
            if (idx < n_mine) {
                const uint32_t k = s_mkey[idx];
                const uint32_t gp = s_mgpos[idx];
                if (k > hi_thr) win = true;
                else if (eq_split && k == hi_thr) win = all_eh || (eh_cut_ok != 0 && gp <= eh_cut);
                else if (k > lo_thr) win = all_mi;
                else if (k == lo_thr) win = all_el || (el_cut_ok != 0 && gp <= el_cut);
            }
            if (win) { wm |= (uint8_t) (1u << q); ++cnt; }
        }
        int tot_mw = 0;
        int off = cmp_excl_scan(s_wsum, cnt, tot_mw);
#pragma unroll
        for (int q = 0; q < 4; ++q) if ((wm >> q) & 1u) s_buf_a[off++] = s_mgpos[base + q];
        if (tid == 0) s_n_mw = tot_mw;
        __syncthreads();
    }

    const int n_mw = s_n_mw;
    const int k_peh = s_k_peh;
    const int k_pel = s_k_pel;
    const int k_mwin = s_k_mwin;

    for (int j = tid; j < n_mw; j += kIdxMergeCmpThreads) {
        const uint32_t v = s_buf_a[j];
        out[j + idx_lb_u32(p_above, p_ab, v) + idx_lb_u32(p_eq_hi, k_peh, v) +
            idx_lb_u32(p_eq_lo, k_pel, v) + idx_lb_u32(s_mwin_mid, k_mwin, v)] = (int32_t) v;
    }
    for (int j = tid; j < p_ab; j += kIdxMergeCmpThreads) {
        const uint32_t v = p_above[j];
        out[j + idx_lb_u32(s_buf_a, n_mw, v) + idx_lb_u32(p_eq_hi, k_peh, v) +
            idx_lb_u32(p_eq_lo, k_pel, v) + idx_lb_u32(s_mwin_mid, k_mwin, v)] = (int32_t) v;
    }
    for (int j = tid; j < k_peh; j += kIdxMergeCmpThreads) {
        const uint32_t v = p_eq_hi[j];
        out[j + idx_lb_u32(s_buf_a, n_mw, v) + idx_lb_u32(p_above, p_ab, v) +
            idx_lb_u32(p_eq_lo, k_pel, v) + idx_lb_u32(s_mwin_mid, k_mwin, v)] = (int32_t) v;
    }
    for (int j = tid; j < k_pel; j += kIdxMergeCmpThreads) {
        const uint32_t v = p_eq_lo[j];
        out[j + idx_lb_u32(s_buf_a, n_mw, v) + idx_lb_u32(p_above, p_ab, v) +
            idx_lb_u32(p_eq_hi, k_peh, v) + idx_lb_u32(s_mwin_mid, k_mwin, v)] = (int32_t) v;
    }
    for (int j = tid; j < k_mwin; j += kIdxMergeCmpThreads) {
        const uint32_t v = s_mwin_mid[j];
        out[j + idx_lb_u32(s_buf_a, n_mw, v) + idx_lb_u32(p_above, p_ab, v) +
            idx_lb_u32(p_eq_hi, k_peh, v) + idx_lb_u32(p_eq_lo, k_pel, v)] = (int32_t) v;
    }
}

template <bool kMulti, bool kP2P, bool kSmem>
__global__ void __launch_bounds__(kTopThreads, 1) tp_idx_topk_merge_kernel(const uint64_t* __restrict__ local_cand,
                                                                           const int32_t* __restrict__ pos, int top_k,
                                                                           int32_t* __restrict__ sel, SyncArgs sa) {
    bk::pdl_wait();
    const int tid = (int) threadIdx.x;
    const int r = (int) blockIdx.x;
    __shared__ uint64_t s_ep;
    if (tid == 0) s_ep = next_epoch<kMulti>(sa.my_epoch);
    __syncthreads();
    const uint64_t ep = s_ep;
    const int slot = (int) (ep & (TpSync::kSlots - 1));
    const int64_t gn = (int64_t) pos[r] + 1;
    const bool active = gn > top_k;
    const int n_mine = active ? (int) min((int64_t) top_k, idx_local_len_d(gn, sa.rank)) : 0;
    const int n_peer = active ? (int) min((int64_t) top_k, idx_local_len_d(gn, 1 - sa.rank)) : 0;
    const uint64_t* mine = local_cand + (size_t) r * top_k;
    uint64_t* peer_dst = reinterpret_cast<uint64_t*>(sa.peer_recv + (size_t) slot * sa.stride) + (size_t) r * top_k;
    const uint64_t* my_src = reinterpret_cast<const uint64_t*>(sa.my_recv + (size_t) slot * sa.stride) + (size_t) r * top_k;

    extern __shared__ __align__(16) uint8_t dyn_smem[];
    uint64_t* s_mine = kSmem ? reinterpret_cast<uint64_t*>(dyn_smem) : nullptr;
    uint64_t* s_peer = kSmem ? s_mine + kIdxMergeMaxK : nullptr;
    uint64_t* s_merged = kSmem ? s_peer + kIdxMergeMaxK : nullptr;

    if (active) {
        if ((top_k & 1) == 0 && idx_aligned16_dev(mine) && idx_aligned16_dev(peer_dst)) {
            const int pairs = n_mine >> 1;
            const uint4* m4 = reinterpret_cast<const uint4*>(mine);
            uint4* pd4 = reinterpret_cast<uint4*>(peer_dst);
            for (int i = tid; i < pairs; i += kTopThreads) {
                const uint4 v = m4[i];
                if constexpr (kSmem) reinterpret_cast<uint4*>(s_mine)[i] = v;
                st_wt_v4_u32(pd4 + i, v);
            }
            if ((n_mine & 1) != 0 && tid == 0) {
                const uint64_t last = mine[n_mine - 1];
                if constexpr (kSmem) s_mine[n_mine - 1] = last;
                st_wt_u64(peer_dst + (n_mine - 1), last);
            }
        } else {
            for (int i = tid; i < n_mine; i += kTopThreads) {
                const uint64_t v = mine[i];
                if constexpr (kSmem) s_mine[i] = v;
                st_wt_u64(peer_dst + i, v);
            }
        }
    }
    __syncthreads();
    bk::pdl_launch_dependents();
    const bool failed = tid == 0 &&
                        !exchange<kMulti, kP2P>(ep, sa.my_epoch, sa.my_sig, sa.peer_sig, sa.arrive_cnt, sa.local_ready,
                                                sa.abort_flag, sa.timeout_flag);
    if (__syncthreads_or(failed) || !active) return;

    int32_t* out = sel + (size_t) r * top_k;
    const int total = n_mine + n_peer;
    if constexpr (kSmem) {
        if ((top_k & 1) == 0 && idx_aligned16_dev(my_src)) {
            const int pairs = n_peer >> 1;
            const uint4* ps4 = reinterpret_cast<const uint4*>(my_src);
            for (int i = tid; i < pairs; i += kTopThreads)
                reinterpret_cast<uint4*>(s_peer)[i] = ld_cg_v4_u32(ps4 + i);
            if ((n_peer & 1) != 0 && tid == 0) s_peer[n_peer - 1] = ld_cg_u64(my_src + (n_peer - 1));
        } else {
            for (int i = tid; i < n_peer; i += kTopThreads) s_peer[i] = ld_cg_u64(my_src + i);
        }
        __syncthreads();

        for (int j = tid; j < n_mine; j += kTopThreads) {
            const uint64_t e = s_mine[j];
            const uint32_t pv = (uint32_t) e;
            int lo = 0, hi = n_peer;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if ((uint32_t) s_peer[mid] < pv) lo = mid + 1;
                else hi = mid;
            }
            if (total <= top_k) out[j + lo] = (int32_t) pv;
            else s_merged[j + lo] = e;
        }
        for (int j = tid; j < n_peer; j += kTopThreads) {
            const uint64_t e = s_peer[j];
            const uint32_t pv = (uint32_t) e;
            int lo = 0, hi = n_mine;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if ((uint32_t) s_mine[mid] < pv) lo = mid + 1;
                else hi = mid;
            }
            if (total <= top_k) out[j + lo] = (int32_t) pv;
            else s_merged[j + lo] = e;
        }
        if (total <= top_k) return;
        __syncthreads();
        __shared__ TopRadixShared sm;
        top_select_cand_stage(sm, s_merged, total, (uint32_t) top_k,
                              [&](int rank, int64_t i, uint32_t) { out[rank] = (int32_t) (uint32_t) s_merged[i]; });
    } else {
        if (total <= top_k) {
            for (int j = tid; j < n_mine; j += kTopThreads) {
                const uint32_t pv = (uint32_t) mine[j];
                int lo = 0, hi = n_peer;
                while (lo < hi) {
                    const int mid = (lo + hi) >> 1;
                    if ((uint32_t) ld_cg_u64(my_src + mid) < pv) lo = mid + 1;
                    else hi = mid;
                }
                out[j + lo] = (int32_t) pv;
            }
            for (int j = tid; j < n_peer; j += kTopThreads) {
                const uint32_t pv = (uint32_t) ld_cg_u64(my_src + j);
                int lo = 0, hi = n_mine;
                while (lo < hi) {
                    const int mid = (lo + hi) >> 1;
                    if ((uint32_t) mine[mid] < pv) lo = mid + 1;
                    else hi = mid;
                }
                out[j + lo] = (int32_t) pv;
            }
            return;
        }
        __shared__ TopRadixShared sm;
        auto load4 = [&](int64_t, int64_t bidx, uint32_t (&ks)[4], uint8_t& vm) {
            vm = 0u;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (bidx + q < total) {
                    ks[q] = (uint32_t) (idx_merge_elem_at(mine, n_mine, my_src, n_peer, bidx + q) >> 32);
                    vm |= (uint8_t) (1u << q);
                } else {
                    ks[q] = 0u;
                }
            }
        };
        top_select_loaded_stage(sm, total, (uint32_t) top_k, load4, [&](int rank, int64_t i, uint32_t) {
            out[rank] = (int32_t) (uint32_t) idx_merge_elem_at(mine, n_mine, my_src, n_peer, i);
        });
    }
}

struct IdxMergeCaps {
    int smem_ok = 0;
    int compact_ok = 0;
    int max_blocks_smem = 1;
    int max_blocks_compact = 1;
    int max_blocks_compact_full = 1;
    int max_blocks_global = 1;
};

const IdxMergeCaps& idx_merge_caps() {
    static std::atomic<int> state[64];
    static IdxMergeCaps caps[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        static const IdxMergeCaps kFallback{2, 2, 1, 1, 1, 1};
        return kFallback;
    }
    if (state[dev].load(std::memory_order_acquire) == 0) {
        IdxMergeCaps c;
        int optin = 0, sms = 1;
        auto setup = [&](auto fn, size_t dyn_b) -> bool {
            cudaFuncAttributes fa{};
            return cudaFuncGetAttributes(&fa, fn) == cudaSuccess &&
                   fa.sharedSizeBytes + dyn_b <= (size_t) optin &&
                   (dyn_b <= 49152u ||
                    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) dyn_b) == cudaSuccess);
        };
        const bool ok_attr = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0;
        const bool ok_optin = ok_attr &&
                              cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess;
        const bool ok_smem = ok_optin &&
                             setup(tp_idx_topk_merge_kernel<false, true, true>, kIdxMergeSmem) &&
                             setup(tp_idx_topk_merge_kernel<true, true, true>, kIdxMergeSmem) &&
                             setup(tp_idx_topk_merge_kernel<true, false, true>, kIdxMergeSmem);
        const bool ok_cmp = ok_optin &&
                            setup(tp_idx_topk_merge_compact_kernel<false, true>, kIdxMergeCompactSmem) &&
                            setup(tp_idx_topk_merge_compact_kernel<true, true>, kIdxMergeCompactSmem) &&
                            setup(tp_idx_topk_merge_compact_kernel<true, false>, kIdxMergeCompactSmem);
        c.smem_ok = ok_smem ? 1 : 2;
        c.compact_ok = ok_cmp ? 1 : 2;
        if (ok_attr) {
            int bp_sm = 0, bp_cmp = 0, bp_gl = 0;
            if (ok_smem &&
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bp_sm, tp_idx_topk_merge_kernel<true, true, true>,
                                                              kTopThreads, kIdxMergeSmem) == cudaSuccess &&
                bp_sm > 0)
                c.max_blocks_smem = std::max(1, std::min((bp_sm * sms) / 2, 16));
            if (ok_cmp &&
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bp_cmp, tp_idx_topk_merge_compact_kernel<true, true>,
                                                              kIdxMergeCmpThreads, kIdxMergeCompactSmem) == cudaSuccess &&
                bp_cmp > 0) {
                c.max_blocks_compact = std::max(1, std::min((bp_cmp * sms) / 2, 32));
                c.max_blocks_compact_full = std::max(1, std::min(bp_cmp * sms, 64));
            }
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bp_gl, tp_idx_topk_merge_kernel<true, true, false>,
                                                              kTopThreads, 0) == cudaSuccess &&
                bp_gl > 0)
                c.max_blocks_global = std::max(1, std::min((bp_gl * sms) / 2, 16));
        }
        caps[dev] = c;
        state[dev].store(1, std::memory_order_release);
    }
    return caps[dev];
}

}  // namespace

void tp_idx_topk_merge(const uint64_t* local_cand, const int32_t* pos, int rows, int top_k, int32_t* sel,
                       const basalt::kernels::TpSync& sync, void* stream, bool full_grid) {
    if (rows <= 0) return;
    if (top_k <= 0) basalt::throw_runtime("mistral5 tp_idx_topk_merge: top_k must be positive");
    if (!sync.valid() || sync.my_recv_f32 == nullptr || sync.peer_recv_f32 == nullptr || sync.max_f32_elems < 4)
        basalt::throw_runtime("mistral5 tp_idx_topk_merge: the pair has no FP32 inbox");
    const int row_elems = top_k * 2;
    if (sync.max_f32_elems < row_elems)
        basalt::throw_runtime("mistral5 tp_idx_topk_merge: inbox smaller than one row of candidates");
    const IdxMergeCaps& caps = idx_merge_caps();
    const bool use_compact = top_k >= kIdxMergeMinCompactK && top_k <= kIdxMergeMaxK && (top_k & 1) == 0 &&
                             caps.compact_ok == 1;
    const bool use_smem = !use_compact && top_k <= kIdxMergeMaxK && caps.smem_ok == 1;
    const int max_co_blocks = use_compact
                                  ? (full_grid ? caps.max_blocks_compact_full : caps.max_blocks_compact)
                                  : (use_smem ? caps.max_blocks_smem : caps.max_blocks_global);
    const int tile_rows = std::max(1, std::min(sync.max_f32_elems / row_elems, max_co_blocks));
    const size_t smem = use_compact ? kIdxMergeCompactSmem : (use_smem ? kIdxMergeSmem : 0u);
    const bool p2p = sync.link == TpLink::P2P;
    const SyncArgs sa = sync_args(sync);
    const cudaStream_t cs = (cudaStream_t) stream;
    for (int r0 = 0; r0 < rows; r0 += tile_rows) {
        const int nr = std::min(tile_rows, rows - r0);
        const uint64_t* c_off = local_cand + (size_t) r0 * top_k;
        const int32_t* p_off = pos + r0;
        int32_t* s_off = sel + (size_t) r0 * top_k;
        const auto launch = [&](auto fn, int threads, size_t sh) {
            bk::launch_pdl(fn, dim3((unsigned) nr), dim3(threads), sh, cs, c_off, p_off, top_k, s_off, sa);
        };
        if (use_compact) {
            if (nr == 1) launch(tp_idx_topk_merge_compact_kernel<false, true>, kIdxMergeCmpThreads, smem);
            else if (p2p) launch(tp_idx_topk_merge_compact_kernel<true, true>, kIdxMergeCmpThreads, smem);
            else launch(tp_idx_topk_merge_compact_kernel<true, false>, kIdxMergeCmpThreads, smem);
        } else if (use_smem) {
            if (nr == 1) launch(tp_idx_topk_merge_kernel<false, true, true>, kTopThreads, smem);
            else if (p2p) launch(tp_idx_topk_merge_kernel<true, true, true>, kTopThreads, smem);
            else launch(tp_idx_topk_merge_kernel<true, false, true>, kTopThreads, smem);
        } else {
            if (nr == 1) launch(tp_idx_topk_merge_kernel<false, true, false>, kTopThreads, 0);
            else if (p2p) launch(tp_idx_topk_merge_kernel<true, true, false>, kTopThreads, 0);
            else launch(tp_idx_topk_merge_kernel<true, false, false>, kTopThreads, 0);
        }
    }
    check("tp_idx_topk_merge");
}

}  // namespace basalt::models::mistral5
