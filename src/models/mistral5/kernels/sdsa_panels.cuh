// src/models/mistral5/kernels/sdsa_panels.cuh - paired-head SM120 FP8 Tensor Core SDSA indexer panels and scorer.
// Included inside namespace basalt::models::mistral5 in sdsa.cu.
#pragma once

namespace {

constexpr int kKeyPanel = 128;
constexpr int kPanelWords = kKeyPanel * kIdxRowBytes / sizeof(uint32_t);
static_assert(kPanelWords == 4224 && kIdxDim == 128 && kIdxHeads == 4);

// A 128-key tile stores eight 16-byte panels in MMA B-operand order,
// followed by the original 128 fp32 scales. Out-of-bounds tail rows are zero.
__global__ void idx_key_panels_kernel(const uint8_t* __restrict__ src, int64_t stride, uint32_t* __restrict__ panels,
                                      int count, int k_start = 0) {
    bk::pdl_wait();
    const int lane = threadIdx.x & 31;
    const int tile = (int) blockIdx.x;
    uint32_t* dst = panels + (size_t) tile * kPanelWords;
    const int base = k_start + tile * kKeyPanel;
#pragma unroll 4
    for (int j = threadIdx.x >> 5; j < kKeyPanel; j += 8) {
        const int row = base + j;
        const auto* q = reinterpret_cast<const uint32_t*>(src + (int64_t) min(row, count - 1) * stride);
        dst[((lane >> 2) * kKeyPanel + j) * 4 + (lane & 3)] = row < count ? q[lane] : 0u;
        if (!lane) dst[4096 + j] = row < count ? q[32] : 0u;
    }
}

__device__ __forceinline__ uint32_t idx_panel_four(const float4& v) {
    return (uint32_t) to_e4m3(v.x) | (uint32_t) to_e4m3(v.y) << 8 | (uint32_t) to_e4m3(v.z) << 16 |
           (uint32_t) to_e4m3(v.w) << 24;
}

// One warp prepares four positions for all four MMA k-steps (k=32 each).
// Every lane pairs the two heads it adds first across the two MMA rows (0+1 or 2+3).
__global__ void idx_query_panels_kernel(const float4* __restrict__ src, uint4* __restrict__ panel) {
    bk::pdl_wait();
    const int w = (int) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const float4* q = src + ((size_t) w * 16 + 2 * g) * 32 + step * 8 + t;
        panel[((size_t) w * 4 + step) * 32 + lane] =
            make_uint4(idx_panel_four(q[0]), idx_panel_four(q[32]), idx_panel_four(q[4]), idx_panel_four(q[32 + 4]));
    }
}

enum class PanelMode { Full, Sample, Filter };
constexpr int kStripes = 16;
constexpr int kSampleKeys = 8192;
constexpr int kPanelTop = 2048;
static_assert(kPanelTop == 2 * kTopThreads && kSampleKeys == 8 * kTopThreads);

struct TopCut {
    uint32_t key;
    int equal_end;
};
struct PanelScreen {
    const TopCut* cuts;
    uint32_t* counts;
    uint64_t* kept;
};

// Load one 128-key panel tile (4096 uint32 codes + 128 fp32 scales) into SMEM.
__device__ __forceinline__ void cp_async4_full(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src));
#elif defined(__CUDA_ARCH__)
    __trap();
#endif

}
__device__ __forceinline__ void cp_async16_full(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src));
#elif defined(__CUDA_ARCH__)
    __trap();
#endif

}
template <PanelMode Mode>
__device__ __forceinline__ void panel_tile_issue(uint32_t* key_dst, float* scale_dst, const uint32_t* keys,
                                                 unsigned column) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int j = i * 256 + threadIdx.x;
        if constexpr (Mode == PanelMode::Sample) {
            const int k = (j & -kKeyPanel) + int(column);
            reinterpret_cast<uint4*>(key_dst)[j] = reinterpret_cast<const uint4*>(keys)[k];
        } else {
            cp_async16_full(reinterpret_cast<uint4*>(key_dst) + j, reinterpret_cast<const uint4*>(keys) + j);
        }
    }
    if constexpr (Mode == PanelMode::Sample) {
        if (threadIdx.x < kKeyPanel) scale_dst[threadIdx.x] = __uint_as_float(keys[4096 + column]);
    } else {
        if (threadIdx.x < kKeyPanel) cp_async4_full(scale_dst + threadIdx.x, keys + 4096 + threadIdx.x);
    }
}

// Paired-head dot products in exact original rounding order (matching idx_scores_wide_stage):
// fold head pairs (0+1, 2+3) in registers, exchange one partial via __shfl_xor_sync(..., 4),
// split adjacent key stripes evenly between the two lane groups, and emit float2 stores.
// Full mode runs a persistent loop keeping packed query fragments in registers and double-buffering key panels.
template <bool kStream, PanelMode Mode = PanelMode::Full>
__global__ void __launch_bounds__(256, 2) idx_panel_scores_kernel(
    const uint4* __restrict__ query, const float* __restrict__ qw, const int32_t* __restrict__ pos, int top_k,
    const uint32_t* __restrict__ panel, float* __restrict__ scores, int64_t ld, PanelScreen screen,
    int k_tile_off = 0, int n_tiles = 0, int panel_base_tile = 0) {
    bk::pdl_wait();
    // Consecutive filter blocks read the same key tile for neighboring query panels.
    const unsigned tile = Mode == PanelMode::Filter ? blockIdx.y : blockIdx.x;
    const unsigned query_tile = Mode == PanelMode::Filter ? blockIdx.x : blockIdx.y;
    const int r0 = (int) query_tile * 32;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    // Max live key across all 32 rows (handles both monotonic and non-monotonic pos arrays).
    const int last = ::basalt::backend::cuda::turing::reduce_max_sync(0xffffffffu, pos[r0 + lane]) + 1;
    const int tile_count = (Mode == PanelMode::Full && n_tiles > 0) ? n_tiles
                         : (Mode == PanelMode::Filter ? (int) gridDim.y : (int) gridDim.x);
    const int start_ti = (int) tile;
    if (start_ti >= tile_count || (k_tile_off + start_ti) * kKeyPanel >= last || last <= top_k) return;
    const int g = lane >> 2, t = lane & 3;
    unsigned source = (unsigned) start_ti;
    unsigned column = threadIdx.x % kKeyPanel;
    if constexpr (Mode == PanelMode::Sample) {
        // Here ld + r0 is this panel's live bound. Take eight adjacent keys per stratum
        // from the prefix visible to all 32 queries. Neighboring positions
        // can be strongly correlated within one 128-key panel.
        const unsigned group = source * 16 + column / 8;
        const unsigned tick = group * 64 + ((group * 2654435761u + 980026789u) >> 26);
        const unsigned band = unsigned((uint64_t(tick) * (unsigned(ld + r0 - 31) >> 3)) >> 16);
        source = band / 16;
        column = (band % 16) * 8 + column % 8;
    }
    const int h = (g & 1) * 2;
    const int r = r0 + warp * 4 + (g >> 1);
    const int n = pos[r] + 1;
    const bool row_live = n > top_k;
    const TopCut cut = Mode == PanelMode::Filter ? screen.cuts[r] : TopCut{};
    const float w0 = qw[(size_t) r * 4 + h], w1 = qw[(size_t) r * 4 + h + 1];
    const bool pair_ok = ((reinterpret_cast<uintptr_t>(scores) | (uintptr_t) ((size_t) ld * 4)) & 7u) == 0;
    float* row_dst = scores + (size_t) r * (size_t) ld;
    uint4 packed[4];
#pragma unroll
    for (int step = 0; step < 4; ++step)
        packed[step] = query[(((size_t) query_tile * 8 + warp) * 4 + step) * 32 + lane];
    constexpr int kBufs = Mode == PanelMode::Full ? 2 : 1;
    __shared__ __align__(16) uint32_t key[kBufs][4096];
    __shared__ float scale[kBufs][kKeyPanel];
    const int first_tile = Mode == PanelMode::Sample ? (int) source : (k_tile_off - panel_base_tile + start_ti);
    panel_tile_issue<Mode>(key[0], scale[0], panel + (size_t) first_tile * kPanelWords, column);
    if constexpr (Mode != PanelMode::Sample) cp_async_commit();
    int buf = 0;
    for (int ti = start_ti; ti < tile_count; ti += (int) gridDim.x) {
        const int k0 = (k_tile_off + ti) * kKeyPanel;
        if (k0 >= last) break;
        const int next_ti = ti + (int) gridDim.x;
        const bool has_next =
            (Mode == PanelMode::Full) && (next_ti < tile_count) && ((k_tile_off + next_ti) * kKeyPanel < last);
        if constexpr (Mode != PanelMode::Sample) cp_async_wait_all();
        __syncthreads();
        if constexpr (Mode == PanelMode::Full) {
            if (has_next) {
                panel_tile_issue<Mode>(key[buf ^ 1], scale[buf ^ 1],
                                       panel + (size_t) (k_tile_off - panel_base_tile + next_ti) * kPanelWords,
                                       column);
                cp_async_commit();
            }
        }
        const int b = Mode == PanelMode::Full ? buf : 0;
        float acc[16][4] = {};
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            const uint32_t a[4] = {packed[step].x, packed[step].y, packed[step].z, packed[step].w};
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int i = step * 1024 + j * 32 + lane;
                mma_e4m3(acc[j], a, key[b][i], key[b][i + 512]);
            }
        }
        // Consecutive heads share the low and high rows of each MMA result.
        // Fold 0+1 and 2+3 in registers with explicit non-fused rounding (__fmul_rn / __fadd_rn).
        // Always run __shfl_xor_sync unconditionally across all 32 lanes (4 rows share a warp).
        const unsigned bin = (unsigned) r * kStripes + ((unsigned) ti & (kStripes - 1));
#pragma unroll
        for (int j = 0; j < 16; j += 2) {
            const int kk = j * 8 + (g & 1) * 8 + 2 * t;
            float v[2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float first = __fadd_rn(__fmul_rn(w0, fmaxf(acc[j][e], 0.f)),
                                              __fmul_rn(w1, fmaxf(acc[j][2 + e], 0.f)));
                const float next = __fadd_rn(__fmul_rn(w0, fmaxf(acc[j + 1][e], 0.f)),
                                             __fmul_rn(w1, fmaxf(acc[j + 1][2 + e], 0.f)));
                // Adjacent groups of four lanes exchange one partial each.
                // The group writing the even key stripe takes the left result.
                const float other = __shfl_xor_sync(0xffffffffu, h ? first : next, 4);
                v[e] = __fmul_rn(__fadd_rn(h ? next : first, other), scale[b][kk + e]);
            }
            if constexpr (Mode == PanelMode::Sample) {
                auto* dest = scores + r * kSampleKeys + ti * kKeyPanel + kk;
                *reinterpret_cast<float2*>(dest) = make_float2(v[0], v[1]);
            } else if constexpr (Mode == PanelMode::Filter) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int i = k0 + kk + e;
                    const uint32_t keybits = order_key(v[e]);
                    if (i < n && (keybits > cut.key || (keybits == cut.key && i < cut.equal_end))) {
                        const unsigned at = atomicAdd(screen.counts + bin, 1u);
                        if (at < kTopThreads)
                            screen.kept[bin * kTopThreads + at] = (uint64_t(keybits) << 32) | uint32_t(i);
                    }
                }
            } else if (row_live && k0 + kk < n) {
                float* dest = row_dst + (ti * kKeyPanel + kk);
                if (pair_ok && k0 + kk + 1 < n) {
                    if constexpr (kStream) __stcs(reinterpret_cast<float2*>(dest), make_float2(v[0], v[1]));
                    else *reinterpret_cast<float2*>(dest) = make_float2(v[0], v[1]);
                } else {
                    st_score<kStream>(dest, v[0]);
                    if (k0 + kk + 1 < n) st_score<kStream>(dest + 1, v[1]);
                }
            }
        }
        if constexpr (Mode == PanelMode::Full) buf ^= 1;
        else break;
    }
}

size_t panel_device_l2_bytes(cudaStream_t stream) {
    static std::atomic<size_t> cached[64];
    const int dev = stream_device(stream);
    if (dev < 0) return 32ull << 20;
    size_t v = cached[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int l2 = 0;
        if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess || l2 <= 0) {
            (void) cudaGetLastError();
            l2 = 32 << 20;
        }
        v = (size_t) l2;
        cached[dev].store(v, std::memory_order_release);
    }
    return v;
}

bool panel_use_stream_stores(int rows, int64_t ld, void* stream) {
    const uint64_t bytes = (uint64_t) rows * (uint64_t) ld * sizeof(float);
    return panel_device_l2_bytes((cudaStream_t) stream) >= (96ull << 20) ? (bytes > (68ull << 20)) : (bytes > (32ull << 20));
}

dim3 panel_score_grid(int rows, int n_tiles, void* stream) {
    const int groups = rows / 32;
    const int workers = std::max(1, (multiprocessors((cudaStream_t) stream) * 2) / groups);
    return dim3((unsigned) std::min(n_tiles, workers), (unsigned) groups);
}

// Select the high bits first. If a bin fills the remaining places exactly,
// lower bits cannot change membership. Only the final tie needs a position.
template <int N>
__device__ __forceinline__ uint32_t screen_cut(TopRadixShared& sm, const uint32_t (&key)[N], unsigned valid,
                                                uint32_t& need, uint32_t& equal, uint32_t& mask) {
    const int t = threadIdx.x;
    uint32_t cut = 0;
    mask = 0;
    for (int pass = 0; pass < 3; ++pass) {
        const unsigned bins = pass < 2 ? 2047u : 1023u;
        const int shift = pass == 0 ? 21 : pass == 1 ? 10 : 0;
        sm.hist[t] = sm.hist[t + kTopThreads] = 0;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < N; ++j)
            hist_add_warp(sm.hist, ((valid >> j) & 1) && (key[j] & mask) == cut, (key[j] >> shift) & bins, t & 31);
        __syncthreads();
        if (pass < 2) find_thr_bin_2048(sm, need);
        else find_thr_bin_1024(sm, need);
        cut |= sm.thr_bin << shift;
        mask |= bins << shift;
        need = sm.need;
        equal = sm.eq_total;
        __syncthreads();
        if (need == equal) break;
    }
    return cut;
}

__device__ void screen_cut_stage(int r, const float* samples, int live, TopCut* cuts, uint32_t* counts) {
    __shared__ TopRadixShared sm;
    const int n = live - 31 + r;
    const auto* row = reinterpret_cast<const float4*>(samples + kSampleKeys * r);
    uint32_t key[8];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float4 q = row[threadIdx.x * 2 + j];
        key[j * 4] = order_key(q.x);
        key[j * 4 + 1] = order_key(q.y);
        key[j * 4 + 2] = order_key(q.z);
        key[j * 4 + 3] = order_key(q.w);
    }
    // Aim for 4,800 survivors to leave room for sampling error. For ties,
    // use the same fraction of the full row as of the sampled boundary bin.
    uint32_t need = (4800u * kSampleKeys + n / 2) / n, equal = 0, mask = 0;
    const uint32_t cut = screen_cut(sm, key, 0xff, need, equal, mask);
    if (!threadIdx.x) cuts[r] = {cut, need < equal ? int(uint64_t(need) * n / equal) : n};
    if (threadIdx.x < kStripes) counts[r * kStripes + threadIdx.x] = 0;
}

__global__ void __launch_bounds__(kTopThreads) idx_screen_cut(const float* samples, int live, TopCut* cuts, uint32_t* counts) {
    bk::pdl_wait();
    screen_cut_stage(blockIdx.x, samples, live, cuts, counts);
}

// Count every survivor, including any beyond a stripe's capacity. Only use the
// short list when it is a complete prefix of the desired order with at least K
// entries. Its physical order is arbitrary, so break ties explicitly by index.
__device__ void finish_screen_stage(int r, const uint64_t* kept, const uint32_t* counts, const int32_t* pos,
                                      int32_t* retry, int32_t* sel) {
    constexpr int K = kPanelTop;
    constexpr uint32_t index_mask = (1u << 20) - 1;
    const int t = threadIdx.x, lane = t & 31;
    const uint32_t size = lane < kStripes ? counts[r * kStripes + lane] : 0;
    const uint32_t total = ::basalt::backend::cuda::turing::reduce_add_sync(0xffffffffu, size);
    const uint32_t most = ::basalt::backend::cuda::turing::reduce_max_sync(0xffffffffu, size);
    if (total < K || most > kTopThreads) {
        if (!t) retry[r] = pos[r];
        return;
    }
    const auto* base = kept + r * kStripes * kTopThreads;
    uint32_t k[kStripes];
    unsigned live = 0;
#pragma unroll
    for (int j = 0; j < kStripes; ++j) {
        const bool valid = unsigned(t) < __shfl_sync(0xffffffffu, size, j);
        live |= unsigned(valid) << j;
        k[j] = valid ? uint32_t(base[j * kTopThreads + t] >> 32) : 0u;
    }

    __shared__ TopRadixShared sm;
    uint32_t mask = 0, need = K, equal = 0;
    const uint32_t cut = screen_cut(sm, k, live, need, equal, mask);
    // Only a tie straddling the cutoff needs the low-index preference.
    // The complement of a position has the desired order in its low 20 bits.
    uint32_t boundary = 0, prefix = 0;
    if (need < equal) {
        for (int shift = 10; shift >= 0; shift -= 10) {
            sm.hist[t] = 0;
            __syncthreads();
#pragma unroll
            for (int j = 0; j < kStripes; ++j) {
                const bool tie = ((live >> j) & 1) && k[j] == cut;
                const uint32_t index = tie ? ~uint32_t(base[j * kTopThreads + t]) : 0;
                hist_add_warp(sm.hist, tie && (index & prefix) == boundary, (index >> shift) & 1023u, lane);
            }
            __syncthreads();
            find_thr_bin_1024(sm, need);
            boundary |= sm.thr_bin << shift;
            prefix |= 1023u << shift;
            need = sm.need;
            equal = sm.eq_total;
            __syncthreads();
            if (need == equal) break;
        }
    }
    unsigned take = 0;
#pragma unroll
    for (int j = 0; j < kStripes; ++j) {
        const uint32_t key = k[j] & mask;
        if (((live >> j) & 1) && (key > cut || (key == cut &&
            (!boundary || (~uint32_t(base[j * kTopThreads + t]) & index_mask) >= boundary))))
            take |= 1u << j;
    }
    int n = 0;
    int rank = block_excl_scan(sm.wsum, __popc(take), n);
    if (n != K) {
        if (!t) retry[r] = pos[r];
        return;
    }
#pragma unroll
    for (int j = 0; j < kStripes; ++j)
        if ((take >> j) & 1) sm.hist[rank++] = uint32_t(base[j * kTopThreads + t]);
    __syncthreads();
    if (!t) retry[r] = -1;
    using Sort = cub::BlockRadixSort<uint32_t, kTopThreads, 2>;
    __shared__ typename Sort::TempStorage order;
    uint32_t ids[2] = {sm.hist[t], sm.hist[t + kTopThreads]};
    Sort(order).SortBlockedToStriped(ids, 0, 20);
    sel[r * K + t] = int32_t(ids[0]);
    sel[r * K + t + kTopThreads] = int32_t(ids[1]);
}

__global__ void __launch_bounds__(kTopThreads) idx_finish_screen(const uint64_t* kept, const uint32_t* counts,
                                                                const int32_t* pos, int32_t* retry, int32_t* sel) {
    bk::pdl_wait();
    finish_screen_stage(blockIdx.x, kept, counts, pos, retry, sel);
}

}  // namespace

// Keep every panel's lists in the score buffer until selection finishes. The selector's
// 512-byte margin holds one retry position per query across the whole group.
bool idx_panel_select(const float* queries, const float* qw, const int32_t* pos, const uint32_t* keys, int rows,
                      int live, float* scores, int ld, int32_t* sel, void* scratch, void* stream) {
    const auto st = (cudaStream_t) stream;
    constexpr int K = kPanelTop;
    constexpr size_t per_row = kSampleKeys * sizeof(float) + sizeof(TopCut) +
                               kStripes * (sizeof(uint32_t) + kTopThreads * sizeof(uint64_t));
    static_assert(128 * per_row <= 32ull * 524288 * sizeof(float) && 128 * sizeof(int32_t) <= 512);
    if ((rows != 32 && rows != 128) || (ld != (1 << 20) && !(ld == (1 << 19) && rows == 128)) ||
        live <= ld / 2 + rows - 32 || live > ld || !queries || !qw || !pos || !keys || !scores || !sel || !scratch ||
        (((uintptr_t) queries | (uintptr_t) keys | (uintptr_t) scores | (uintptr_t) scratch) & 15u)) return false;
    const auto* q = reinterpret_cast<const uint4*>(queries);
    auto* cuts = reinterpret_cast<TopCut*>(scores + rows * kSampleKeys);
    auto* counts = reinterpret_cast<uint32_t*>(cuts + rows);
    auto* kept = reinterpret_cast<uint64_t*>(counts + rows * kStripes);
    auto* retry = static_cast<int32_t*>(scratch);
    const PanelScreen buffers{cuts, counts, kept};
    const int groups = rows / 32, first = live - rows + 32;
    bk::launch_pdl(idx_panel_scores_kernel<false, PanelMode::Sample>, dim3(kSampleKeys / kKeyPanel, groups), dim3(256), 0, st,
                   q, qw, pos, K, keys, scores, int64_t(first), buffers, 0, 0, 0);
    bk::launch_pdl(idx_screen_cut, dim3(rows), dim3(kTopThreads), 0, st, scores, first, cuts, counts);
    bk::launch_pdl(idx_panel_scores_kernel<false, PanelMode::Filter>, dim3(groups, (live + kKeyPanel - 1) / kKeyPanel),
                   dim3(256), 0, st, q, qw, pos, K, keys, scores, int64_t(live), buffers, 0, 0, 0);
    bk::launch_pdl(idx_finish_screen, dim3(rows), dim3(kTopThreads), 0, st, kept, counts, pos, retry, sel);
    check("idx_panel_select");
    // Recover one panel at a time in the same 32 score rows. Both stages skip
    // a position of -1, preserving completed selections even within a retry panel.
    for (int r = 0; r < rows; r += 32) {
        idx_panel_scores(queries + r * kIdxDim, qw + r * kIdxHeads, retry + r, 32, K, keys, first + r, scores, ld, stream);
        idx_topk(scores, ld, retry + r, 32, K, first + r, sel + r * K, retry + rows, stream);
    }
    return true;
}
