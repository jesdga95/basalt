// Included inside sdsa.cu's private namespace.
#pragma once

__device__ __forceinline__ void mma_e4m3(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    constexpr unsigned short z = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0x7Fu), "h"(z), "h"(z), "r"(0x7Fu), "h"(z),
                   "h"(z));
}

// ---- indexer scores ---------------------------------------------------------------------------------------------------
constexpr int kIdxHeads = 4;   // the panels' heads (sdsa_panels.cuh)
constexpr int kScoreKeys = 128, kScoreWarps = 8, kScoreRows = 32;   // a wide block's queries: 8 rows a warp, 4 warps
constexpr int kScoreLd = kIdxDim + 16;
constexpr int kScoreTilesPerBlock = 8;   // key tiles a wide block runs, at most, when there are many

// A long prompt row's screen (sdsa_panels.cuh, and the wide scorer's for any head count): a sampled cutoff, the keys
// at or above it appended into kStripes lists a row, then the exact top-k of the lists.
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
// A filter block's kept keys of a tile, a short list a row in shared memory, written to the global lists a tile later
// (their slots reserved with one atomic a row while the next tile's products run). A row past kKeepCap in a tile
// appends the rest straight to the global list.
constexpr int kKeepCap = 16;
struct FilterSmem {
    uint64_t kept[2][32][kKeepCap];
    unsigned cnt[2][32], n[2][32], base[2][32], bin[2][32];
};

// A tile's keys are read as 4-byte words (a key's codes, then its scale). Every word of a tile is loaded into registers
// before any is stored to shared memory, so all of a thread's loads are in flight together.
constexpr int kKeyWords = kIdxDim / 4 + 1;
template <int kKeys, int kThreads>
constexpr int kKeyTileLoads = (kKeys * kKeyWords + kThreads - 1) / kThreads;

template <int kKeys, int kThreads>
__device__ __forceinline__ void key_tile_load(uint32_t (&kw)[(kKeys * kKeyWords + kThreads - 1) / kThreads],
                                              const uint8_t* __restrict__ idx, int64_t cs, int64_t key0, int64_t n) {
#pragma unroll
    for (int it = 0; it < kKeyTileLoads<kKeys, kThreads>; ++it) {
        // The address is clamped into the cache and the word selected afterwards, so no load sits behind a branch.
        const int i = min(threadIdx.x + it * kThreads, kKeys * kKeyWords - 1), kk = i / kKeyWords, c = i % kKeyWords;
        const int64_t key = key0 + kk;
        const uint32_t w = *reinterpret_cast<const uint32_t*>(idx + (size_t) min(key, n - 1) * cs + 4 * c);
        kw[it] = key < n ? w : 0u;
    }
}

template <int kKeys, int kThreads>
__device__ __forceinline__ void key_tile_store(const uint32_t (&kw)[(kKeys * kKeyWords + kThreads - 1) / kThreads],
                                               uint8_t (*sb)[kScoreLd], float* sks) {
#pragma unroll
    for (int it = 0; it < kKeyTileLoads<kKeys, kThreads>; ++it) {
        const int i = threadIdx.x + it * kThreads, kk = i / kKeyWords, c = i % kKeyWords;
        if (i < kKeys * kKeyWords) {
            if (c < kIdxDim / 4) *reinterpret_cast<uint32_t*>(&sb[kk][4 * c]) = kw[it];
            else sks[kk] = __uint_as_float(kw[it]);
        }
    }
}

__device__ __forceinline__ void cp_async4(void* dst, const void* src, int bytes) {   // a word, or zeros when `bytes` is 0
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }

// Branch-free, div-free tile issue: 16 B cp.async.cg for 16 B-aligned caches (pooled), uniform 4 B cp.async otherwise.
__device__ __forceinline__ void score_tile_issue(uint8_t (*sb)[kScoreLd], float* sks, const uint8_t* __restrict__ idx, int64_t cs,
                                                 int64_t key0, int64_t n) {
    constexpr int kThreads = kScoreWarps * 32;
    if (((cs | (uintptr_t) idx) & 15u) == 0u) {
#pragma unroll
        for (int i = threadIdx.x; i < kScoreKeys * (kIdxDim / 16); i += kThreads) {
            const int kk = i >> 3, c = i & 7;
            const int64_t key = key0 + kk;
            cp_async16(&sb[kk][c * 16], idx + (size_t) min(key, n - 1) * cs + c * 16, key < n ? 16 : 0);
        }
    } else {
#pragma unroll
        for (int i = threadIdx.x; i < kScoreKeys * (kIdxDim / 4); i += kThreads) {
            const int kk = i >> 5, c = i & 31;
            const int64_t key = key0 + kk;
            cp_async4(&sb[kk][c * 4], idx + (size_t) min(key, n - 1) * cs + c * 4, key < n ? 4 : 0);
        }
    }
    if (threadIdx.x < kScoreKeys) {
        const int64_t key = key0 + threadIdx.x;
        cp_async4(&sks[threadIdx.x], idx + (size_t) min(key, n - 1) * cs + kIdxDim, key < n ? 4 : 0);
    }
}

// A sample tile: virtual key v of the 8,192 is key 8 * band + v % 8 of the `prefix` every row of the group sees, eight
// adjacent keys from each of 1,024 strata (the strata and their offsets as idx_panel_select's sample takes them).
__device__ __forceinline__ void sample_tile_issue(uint8_t (*sb)[kScoreLd], float* sks, const uint8_t* __restrict__ idx,
                                                  int64_t cs, int key0, int prefix) {
    constexpr int kThreads = kScoreWarps * 32;
    const auto source = [&](int kk) {
        const unsigned group = (unsigned) (key0 + kk) / 8;
        const unsigned tick = group * 64 + ((group * 2654435761u + 980026789u) >> 26);
        const unsigned band = unsigned((uint64_t(tick) * (unsigned(prefix) >> 3)) >> 16);
        return (int64_t) band * 8 + (kk & 7);
    };
    if (((cs | (uintptr_t) idx) & 15u) == 0u) {
#pragma unroll
        for (int i = threadIdx.x; i < kScoreKeys * (kIdxDim / 16); i += kThreads) {
            const int kk = i >> 3, c = i & 7;
            cp_async16(&sb[kk][c * 16], idx + (size_t) source(kk) * cs + c * 16, 16);
        }
    } else {
#pragma unroll
        for (int i = threadIdx.x; i < kScoreKeys * (kIdxDim / 4); i += kThreads) {
            const int kk = i >> 5, c = i & 31;
            cp_async4(&sb[kk][c * 4], idx + (size_t) source(kk) * cs + c * 4, 4);
        }
    }
    if (threadIdx.x < kScoreKeys) cp_async4(&sks[threadIdx.x], idx + (size_t) source(threadIdx.x) * cs + kIdxDim, 4);
}

// A block scores kScoreRows query rows against a run of 128 key tiles, one after the other (the grid strides over the tiles).
// Warp w takes the 8 rows from 8 * (w & 3) and the 64 keys of a tile from 64 * (w >> 2): H / 2 MMA tiles of 16 A rows, tile
// tau holding heads 2 tau and 2 tau + 1 of the 8 queries. A thread then holds the H heads of one (query, key) in its own
// accumulators and sums them in the order the shuffles do, pairs of neighbours first ((head 0 + head 1) + (head 2 + head 3),
// then the next four the same way and the two sums), with no shuffle.
// Every product and sum is a separate rounding (no fused multiply add), as before. The queries' A fragments stay in registers
// for all the tiles, and the keys of the next tile are copied in while the MMAs of this one run. kStream: the scores are more
// than L2 holds, so they go out with evict-first stores (st.global.cs) and leave the indexer keys in L2.
template <bool kStream>
__device__ __forceinline__ void st_score(float* p, float v) {
    if constexpr (kStream) __stcs(p, v);
    else *p = v;
}

// The H products of one (query, key) summed in neighbouring pairs, the shuffles' order.
template <int H>
__device__ __forceinline__ float head_sum(const float (&h)[H]) {
    static_assert(H == 4 || H == 8, "4 or 8 indexer heads");
    const float s4 = __fadd_rn(__fadd_rn(h[0], h[1]), __fadd_rn(h[2], h[3]));
    if constexpr (H == 4) return s4;
    else return __fadd_rn(s4, __fadd_rn(__fadd_rn(h[4], h[5]), __fadd_rn(h[6], h[7])));
}

// Mode Sample scores the group's 8,192 sample keys into scores [rows][kSampleKeys] (ld kSampleKeys); Mode Filter appends
// each row's keys at or above its cut to the row's lists in `screen` instead of storing the scores (both: see
// idx_select_screened).
template <int H, bool kStream, PanelMode Mode = PanelMode::Full>
__device__ void idx_scores_wide_stage(const float* __restrict__ qf, const float* __restrict__ qw,
                                      const int32_t* __restrict__ pos, int rows, int top_k,
                                      const uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ scores, int64_t ld,
                                      PanelScreen screen = {}, FilterSmem* fs = nullptr) {
    constexpr int kTau = H / 2;              // MMA tiles of the queries' heads, two heads each
    constexpr int kJJ = H == 4 ? 2 : 1;      // key groups of 8 a part takes (fewer with more heads: the registers)
    const int r0 = blockIdx.y * kScoreRows, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3, khalf = warp >> 2;
    const int rq = r0 + (warp & 3) * 8 + g;   // this thread's query row
    __shared__ int64_t s_n;
    if (threadIdx.x == 0) {
        int64_t n = 0;
        for (int i = 0; i < kScoreRows && r0 + i < rows; ++i) {
            const int64_t ni = (int64_t) pos[r0 + i] + 1;
            if (ni > top_k && ni > n) n = ni;
        }
        s_n = n;
    }
    __shared__ __align__(16) uint8_t sb[2][kScoreKeys][kScoreLd];
    __shared__ float sks[2][kScoreKeys];
    __syncthreads();
    // A sample's keys come from the prefix the group's first row sees (its positions are consecutive).
    const int prefix = Mode == PanelMode::Sample ? pos[r0] + 1 : 0;
    const int n_all = Mode == PanelMode::Sample ? (s_n > 0 ? kSampleKeys : 0) : (int) s_n, step = gridDim.x;
    if ((int) blockIdx.x * kScoreKeys >= n_all) return;
    if constexpr (Mode == PanelMode::Sample) sample_tile_issue(sb[0], sks[0], idx, cs, (int) blockIdx.x * kScoreKeys, prefix);
    else score_tile_issue(sb[0], sks[0], idx, cs, (int) blockIdx.x * kScoreKeys, n_all);
    cp_async_commit();
    const bool live = rq < rows && (int64_t) pos[rq] + 1 > top_k;
    const int n_row = !live ? 0 : Mode == PanelMode::Sample ? kSampleKeys : pos[rq] + 1;
    const TopCut cut = Mode == PanelMode::Filter && live ? screen.cuts[rq] : TopCut{};
    float* row_dst = scores + (size_t) rq * ld;
    float w[H];
#pragma unroll
    for (int h = 0; h < H; ++h) w[h] = live ? qw[(size_t) rq * H + h] : 0.f;
    uint32_t a[kTau][kIdxDim / 32][4];
#pragma unroll
    for (int tau = 0; tau < kTau; ++tau)
#pragma unroll
        for (int ks = 0; ks < kIdxDim / 32; ++ks)
#pragma unroll
            for (int q = 0; q < 4; ++q) {   // row g or g + 8 (heads 2 * tau and 2 * tau + 1), columns 4t.. or 16 + 4t..
                uint32_t word = 0;
                if (rq < rows) {
                    const float4 v = *reinterpret_cast<const float4*>(
                        qf + ((size_t) rq * H + 2 * tau + (q & 1)) * kIdxDim + ks * 32 + (q >> 1) * 16 + 4 * t);
                    word = (uint32_t) to_e4m3(v.x) | (uint32_t) to_e4m3(v.y) << 8 | (uint32_t) to_e4m3(v.z) << 16 |
                           (uint32_t) to_e4m3(v.w) << 24;
                }
                a[tau][ks][q] = word;
            }
    const bool pair_ok = ((reinterpret_cast<uintptr_t>(scores) | (uintptr_t) (ld * 4)) & 7u) == 0;   // 8 byte stores
    // Filter: this thread's row in the block, and (threads < 32) the reservation of the tile before for row threadIdx.x.
    const int rl = (warp & 3) * 8 + g;
    unsigned res_n = 0, res_base = 0, res_bin = 0;
    if constexpr (Mode == PanelMode::Filter)
        if (threadIdx.x < 32) fs->cnt[0][threadIdx.x] = fs->cnt[1][threadIdx.x] = 0;
    // Copy list `b`'s reserved entries to the global lists, then free it.
    const auto flush = [&](int b) {
        for (int i = threadIdx.x; i < 32 * kKeepCap; i += kScoreWarps * 32) {
            const int r = i / kKeepCap, j = i % kKeepCap;
            if (j < (int) fs->n[b][r] && fs->base[b][r] + j < (unsigned) kTopThreads)
                screen.kept[(size_t) fs->bin[b][r] * kTopThreads + fs->base[b][r] + j] = fs->kept[b][r][j];
        }
        if (threadIdx.x < 32) fs->cnt[b][threadIdx.x] = 0;
    };
    int it = 0;
    int buf = 0;
    for (int tile = blockIdx.x; tile * kScoreKeys < n_all; tile += step, buf ^= 1, ++it) {
        const int key0 = tile * kScoreKeys;
        cp_async_wait_all();
        __syncthreads();   // this tile's keys have landed, and every warp is done with the buffer the next tile goes to
        if ((tile + step) * kScoreKeys < n_all) {
            if constexpr (Mode == PanelMode::Sample) sample_tile_issue(sb[buf ^ 1], sks[buf ^ 1], idx, cs, key0 + step * kScoreKeys, prefix);
            else score_tile_issue(sb[buf ^ 1], sks[buf ^ 1], idx, cs, key0 + step * kScoreKeys, n_all);
            cp_async_commit();
        }
#pragma unroll 1
        for (int part = 0; part < 8 / kJJ; ++part) {   // kJJ of the warp's 8 key groups at a time: fewer registers, the same order per score
            float acc[kTau][kJJ][4] = {};
#pragma unroll
            for (int ks = 0; ks < kIdxDim / 32; ++ks) {
#pragma unroll
                for (int jj = 0; jj < kJJ; ++jj) {
                    const uint8_t* brow = &sb[buf][khalf * 64 + (part * kJJ + jj) * 8 + g][ks * 32 + 4 * t];
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(brow), b1 = *reinterpret_cast<const uint32_t*>(brow + 16);
#pragma unroll
                    for (int tau = 0; tau < kTau; ++tau) mma_e4m3(acc[tau][jj], a[tau][ks], b0, b1);
                }
            }
#pragma unroll
            for (int jj = 0; jj < kJJ; ++jj) {
                const int kk = khalf * 64 + (part * kJJ + jj) * 8 + 2 * t;
                float s[2];
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float hv[H];
#pragma unroll
                    for (int tau = 0; tau < kTau; ++tau) {
                        hv[2 * tau] = __fmul_rn(w[2 * tau], fmaxf(acc[tau][jj][e], 0.0f));
                        hv[2 * tau + 1] = __fmul_rn(w[2 * tau + 1], fmaxf(acc[tau][jj][2 + e], 0.0f));
                    }
                    s[e] = __fmul_rn(head_sum<H>(hv), sks[buf][kk + e]);
                }
                const int key = key0 + kk;
                if constexpr (Mode == PanelMode::Filter) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const uint32_t bits = order_key(s[e]);
                        if (key + e < n_row && (bits > cut.key || (bits == cut.key && key + e < cut.equal_end))) {
                            const uint64_t item = (uint64_t(bits) << 32) | uint32_t(key + e);
                            const unsigned slot = atomicAdd(&fs->cnt[it & 1][rl], 1u);
                            if (slot < (unsigned) kKeepCap) {
                                fs->kept[it & 1][rl][slot] = item;
                            } else {
                                const unsigned bin = (unsigned) rq * kStripes + (tile & (kStripes - 1));
                                const unsigned at = atomicAdd(screen.counts + bin, 1u);
                                if (at < kTopThreads) screen.kept[(size_t) bin * kTopThreads + at] = item;
                            }
                        }
                    }
                    continue;
                }
                float* dst = row_dst + key;
                if (pair_ok && key + 1 < n_row) {
                    if constexpr (kStream) __stcs(reinterpret_cast<float2*>(dst), make_float2(s[0], s[1]));
                    else *reinterpret_cast<float2*>(dst) = make_float2(s[0], s[1]);
                } else {
                    if (key < n_row) st_score<kStream>(dst, s[0]);
                    if (key + 1 < n_row) st_score<kStream>(dst + 1, s[1]);
                }
            }
        }
        if constexpr (Mode == PanelMode::Filter) {
            __syncthreads();   // this tile's lists are complete
            const int cur = it & 1;
            if (threadIdx.x < 32) {
                if (it > 0) fs->n[cur ^ 1][threadIdx.x] = res_n, fs->base[cur ^ 1][threadIdx.x] = res_base,
                            fs->bin[cur ^ 1][threadIdx.x] = res_bin;
                res_n = min(fs->cnt[cur][threadIdx.x], (unsigned) kKeepCap);
                res_bin = (unsigned) (r0 + threadIdx.x) * kStripes + (tile & (kStripes - 1));
                res_base = res_n ? atomicAdd(screen.counts + res_bin, res_n) : 0u;   // read a tile later
            }
            __syncthreads();
            if (it > 0) flush(cur ^ 1);
        }
    }
    if constexpr (Mode == PanelMode::Filter) {
        const int last = (it - 1) & 1;
        if (threadIdx.x < 32) fs->n[last][threadIdx.x] = res_n, fs->base[last][threadIdx.x] = res_base,
                              fs->bin[last][threadIdx.x] = res_bin;
        __syncthreads();
        flush(last);
    }
}

// Eight heads hold twice the query fragments: one block an SM keeps them in registers.
template <int H, bool kStream>
__global__ void __launch_bounds__(kScoreWarps * 32, H == 4 ? 2 : 1) idx_scores_kernel(const float* __restrict__ qf,
                                                                      const float* __restrict__ qw,
                                                                      const int32_t* __restrict__ pos, int rows, int top_k,
                                                                      const uint8_t* __restrict__ idx, int64_t cs,
                                                                      float* __restrict__ scores, int64_t ld) {
    bk::pdl_wait();
    idx_scores_wide_stage<H, kStream>(qf, qw, pos, rows, top_k, idx, cs, scores, ld);
}

// The screen's sample (8,192 keys a group) and filter passes over the wide scorer's layout.
template <int H, PanelMode Mode>
__global__ void __launch_bounds__(kScoreWarps * 32, H == 4 ? 2 : 1) idx_screen_scores_kernel(
    const float* __restrict__ qf, const float* __restrict__ qw, const int32_t* __restrict__ pos, int rows, int top_k,
    const uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ scores, int64_t ld, PanelScreen screen) {
    bk::pdl_wait();
    __shared__ std::conditional_t<Mode == PanelMode::Filter, FilterSmem, char> fs;
    idx_scores_wide_stage<H, false, Mode>(qf, qw, pos, rows, top_k, idx, cs, scores, ld, screen,
                                          reinterpret_cast<FilterSmem*>(&fs));
}

// Narrow (decode) stage: 16 / H rows (16 A rows of their heads) x 64 keys per block, 4 warps (16 keys/warp), 4 blocks/SM.
constexpr int kDecScoreWarps = 4, kDecScoreKeys = 64, kDecWarpKeys = kDecScoreKeys / kDecScoreWarps;
template <int H>
constexpr int kDecScoreRows = 16 / H;
template <int H>
__device__ void idx_scores_decode_stage(const float* __restrict__ qf, const float* __restrict__ qw,
                                        const int32_t* __restrict__ pos, int rows, int top_k,
                                        const uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ scores,
                                        int64_t ld, int r0, int64_t key0) {
    static_assert(H == 4 || H == 8, "4 or 8 indexer heads");
    constexpr int kRows = kDecScoreRows<H>;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int last = lane < kRows && r0 + lane < rows ? pos[r0 + lane] : -1;
    const int64_t s_n = (int64_t) __reduce_max_sync(0xffffffffu, last) + 1;
    if (s_n <= top_k || key0 >= s_n) return;
    __shared__ __align__(16) uint8_t sa[kRows * H][kScoreLd];
    __shared__ __align__(16) uint8_t sb[kDecScoreKeys][kScoreLd];
    __shared__ float sks[kDecScoreKeys];
    for (int i = threadIdx.x; i < kRows * H * (kIdxDim / 4); i += kDecScoreWarps * 32) {
        const int ar = i / (kIdxDim / 4), c = i % (kIdxDim / 4);
        uint32_t w = 0;
        if (r0 + ar / H < rows) {
            const float4 v = *reinterpret_cast<const float4*>(qf + ((size_t) r0 * H + ar) * kIdxDim + 4 * c);
            w = (uint32_t) to_e4m3(v.x) | (uint32_t) to_e4m3(v.y) << 8 | (uint32_t) to_e4m3(v.z) << 16 |
                (uint32_t) to_e4m3(v.w) << 24;
        }
        *reinterpret_cast<uint32_t*>(&sa[ar][4 * c]) = w;
    }
    if ((((uintptr_t) idx | (uintptr_t) cs) & 15u) == 0u) {
#pragma unroll
        for (int j = 0; j < kDecScoreKeys / (kDecScoreWarps * 4); ++j) {
            const int kk = j * kDecScoreWarps * 4 + (threadIdx.x >> 3), c = (lane & 7) * 16;
            const int64_t key = key0 + kk;
            const uint4 u = key < s_n ? *reinterpret_cast<const uint4*>(idx + (size_t) key * cs + c) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sb[kk][c]) = u;
        }
        if (threadIdx.x < kDecScoreKeys) {
            const int64_t key = key0 + threadIdx.x;
            sks[threadIdx.x] = key < s_n ? *reinterpret_cast<const float*>(idx + (size_t) key * cs + kIdxDim) : 0.f;
        }
    } else {
        uint32_t kw[kKeyTileLoads<kDecScoreKeys, kDecScoreWarps * 32>];
        key_tile_load<kDecScoreKeys, kDecScoreWarps * 32>(kw, idx, cs, key0, s_n);
        key_tile_store<kDecScoreKeys, kDecScoreWarps * 32>(kw, sb, sks);
    }
    __syncthreads();
    const int g = lane >> 2, t = lane & 3;
    const int wbase = warp * kDecWarpKeys;
    float acc[kDecWarpKeys / 8][4] = {};
#pragma unroll
    for (int ks = 0; ks < kIdxDim / 32; ++ks) {
        uint32_t a[4];
        a[0] = *reinterpret_cast<const uint32_t*>(&sa[g][ks * 32 + 4 * t]);
        a[1] = *reinterpret_cast<const uint32_t*>(&sa[g + 8][ks * 32 + 4 * t]);
        a[2] = *reinterpret_cast<const uint32_t*>(&sa[g][ks * 32 + 16 + 4 * t]);
        a[3] = *reinterpret_cast<const uint32_t*>(&sa[g + 8][ks * 32 + 16 + 4 * t]);
#pragma unroll
        for (int j = 0; j < kDecWarpKeys / 8; ++j) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sb[wbase + j * 8 + g][ks * 32 + 4 * t]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sb[wbase + j * 8 + g][ks * 32 + 16 + 4 * t]);
            mma_e4m3(acc[j], a, b0, b1);
        }
    }
    // A row g holds head g % H of query row g / H, A row g + 8 the same head of the row 8 / H after it
    const int h = g % H;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = r0 + g / H + (8 / H) * half;
        const bool live = r < rows && (int64_t) pos[r < rows ? r : 0] + 1 > top_k;
        const float w = live ? qw[(size_t) r * H + h] : 0.f;
        const int64_t n = live ? (int64_t) pos[r] + 1 : 0;
#pragma unroll
        for (int j = 0; j < kDecWarpKeys / 8; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v = w * fmaxf(acc[j][2 * half + e], 0.0f);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                if constexpr (H == 8) v += __shfl_xor_sync(0xffffffffu, v, 16);
                const int kk = wbase + j * 8 + 2 * t + e;
                if (h == 0 && key0 + kk < n) scores[(size_t) r * ld + key0 + kk] = v * sks[kk];
            }
    }
}

template <int H>
__global__ void __launch_bounds__(kDecScoreWarps * 32, 4) idx_scores_decode_kernel(
    const float* __restrict__ qf, const float* __restrict__ qw, const int32_t* __restrict__ pos, int rows, int top_k,
    const uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ scores, int64_t ld) {
    bk::pdl_wait();
    idx_scores_decode_stage<H>(qf, qw, pos, rows, top_k, idx, cs, scores, ld, blockIdx.y * kDecScoreRows<H>,
                               (int64_t) blockIdx.x * kDecScoreKeys);
}
