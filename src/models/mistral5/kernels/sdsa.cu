// src/models/mistral5/kernels/sdsa.cu - the sparse MQA (basalt/models/mistral5/kernels.hpp): cache rows, the FP8
// indexer's scores and top-k, and the attention over the chosen keys. A row's work is split by its own key count only, so
// its bits do not depend on the rows beside it.
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/kernels/pdl.hpp"
#include "sdsa_attend.cuh"
#include "sdsa_index.cuh"
#include "sdsa_topk.cuh"

#include <cub/block/block_radix_sort.cuh>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float pow2_scale(float amax) {
    const float s = amax / 448.0f;
    if (s == 0.0f) return 0.0f;
    const uint32_t b = __float_as_uint(s);
    return __uint_as_float((b + 0x7FFFFFu) & 0x7F800000u);
}

__device__ float fp8_group(const float (&x)[4], uint8_t* codes, int lane) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) a = fmaxf(a, fabsf(x[i]));
    const float s = pow2_scale(warp_max(a));
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
#pragma unroll
    for (int i = 0; i < 4; ++i) codes[lane + 32 * i] = to_e4m3(x[i] * inv);
    return s;
}

__device__ float int8_group(const float (&x)[4], uint8_t* codes, int lane) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) a = fmaxf(a, fabsf(x[i]));
    const float s = warp_max(a) / 127.0f;
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
#pragma unroll
    for (int i = 0; i < 4; ++i) codes[lane + 32 * i] = (uint8_t) (int8_t) fmaxf(-127.0f, fminf(127.0f, rintf(x[i] * inv)));
    return s;
}

// A warp per (row, group of 128): groups 0, 1 the key's, 2, 3 the value's.
__device__ void kv_store_stage(const float* __restrict__ k, const float* __restrict__ v, int64_t ld,
                               const int32_t* __restrict__ pos, uint8_t* __restrict__ cache, int64_t cs, int fmt) {
    const int r = blockIdx.x, g = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* src = (g < 2 ? k : v) + (size_t) r * ld + (g & 1) * 128;
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = src[lane + 32 * i];
    const KvFmt f = (KvFmt) fmt;
    uint8_t* row = cache + (size_t) pos[r] * cs;
    if (f == KvFmt::Bf16) {
        uint16_t* b = reinterpret_cast<uint16_t*>(row) + g * 128;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t u = __float_as_uint(x[i]);
            b[lane + 32 * i] = (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        }
        return;
    }
    const float s = f == KvFmt::Fp8 ? fp8_group(x, row + g * 128, lane) : int8_group(x, row + g * 128, lane);
    if (lane == 0) reinterpret_cast<float*>(row + 2 * kSdsaHeadDim)[g] = s;
}

__global__ void kv_store_kernel(const float* __restrict__ k, const float* __restrict__ v, int64_t ld,
                                const int32_t* __restrict__ pos, uint8_t* __restrict__ cache, int64_t cs, int fmt) {
    bk::pdl_wait();
    kv_store_stage(k, v, ld, pos, cache, cs, fmt);
}

// Block per row: warp 0 the key's layernorm and codes, warps 1.. a head's q codes and weight each.
template <bool Fragments>
__device__ void idx_prepare_stage(const float* __restrict__ q, const float* __restrict__ kw, int64_t ld_kw,
                                  const float* __restrict__ kn, const float* __restrict__ kb, float eps,
                                  const int32_t* __restrict__ pos, int heads, float head_scale,
                                  uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ qf, float* __restrict__ qw) {
    const int r = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (w == 0) {
        const float* x = kw + (size_t) r * ld_kw;
        float v[4], s = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = x[lane + 32 * i];
            s += v[i];
        }
        const float mean = warp_sum(s) / (float) kIdxDim;
        float var = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) var += (v[i] - mean) * (v[i] - mean);
        const float inv = 1.0f / sqrtf(warp_sum(var) / (float) kIdxDim + eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = (v[i] - mean) * inv * kn[lane + 32 * i] + kb[lane + 32 * i];
        uint8_t* row = idx + (size_t) pos[r] * cs;
        const float sc = fp8_group(v, row, lane);
        if (lane == 0) *reinterpret_cast<float*>(row + kIdxDim) = sc;
        return;
    }
    const int h = w - 1;
    if (h >= heads) return;
    const float* x = q + ((size_t) r * heads + h) * kIdxDim;
    float v[4], a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = x[lane + 32 * i];
        a = fmaxf(a, fabsf(v[i]));
    }
    const float s = pow2_scale(warp_max(a));
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
    if constexpr (Fragments) {
        // Four query rows fit in the storage of one original FP32 row.
        // The two rows of an MMA result hold adjacent heads of one query.
        // Each of the four steps has one complete warp fragment in memory.
        const int group = r * 2 + (h >> 1);
        const int col = group * 4 + ((lane >> 2) & 3);
        const int byte = (lane >> 4) * 8 + (h & 1) * 4 + (lane & 3);
        auto* dst = reinterpret_cast<uint8_t*>(qf);
#pragma unroll
        for (int i = 0; i < 4; ++i)
            dst[(i * 32 + col) * 16 + byte] = to_e4m3(v[i] * inv);
    } else {
        float* o = qf + ((size_t) r * heads + h) * kIdxDim;
#pragma unroll
        for (int i = 0; i < 4; ++i) o[lane + 32 * i] = from_e4m3(to_e4m3(v[i] * inv));
    }
    if (lane == 0) qw[(size_t) r * heads + h] = kw[(size_t) r * ld_kw + kIdxDim + h] * s * head_scale;
}

template <bool Fragments>
__global__ void idx_prepare_kernel(const float* __restrict__ q, const float* __restrict__ kw, int64_t ld_kw,
                                   const float* __restrict__ kn, const float* __restrict__ kb, float eps,
                                   const int32_t* __restrict__ pos, int heads, float head_scale,
                                   uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ qf, float* __restrict__ qw) {
    bk::pdl_wait();
    idx_prepare_stage<Fragments>(q, kw, ld_kw, kn, kb, eps, pos, heads, head_scale, idx, cs, qf, qw);
}

__global__ void idx_gather_kernel(const uint8_t* __restrict__ src, int64_t stride, uint32_t* __restrict__ dst, unsigned words) {
    bk::pdl_wait();
    constexpr unsigned width = kIdxRowBytes / sizeof(uint32_t);
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < words) dst[i] = reinterpret_cast<const uint32_t*>(src + (size_t) (i / width) * stride)[i % width];
}

// Materialize the identical per-four E4M3 conversion once per wide prompt slice.
__global__ void idx_pack_query_kernel(const float* __restrict__ qf, uint32_t* __restrict__ packed) {
    bk::pdl_wait();
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const float4 v = reinterpret_cast<const float4*>(qf)[i];
    packed[i] = (uint32_t) to_e4m3(v.x) | (uint32_t) to_e4m3(v.y) << 8 | (uint32_t) to_e4m3(v.z) << 16 |
                (uint32_t) to_e4m3(v.w) << 24;
}

template <bool Packed>
__device__ void idx_scores_wide_stage(const float* __restrict__ qf, const float* __restrict__ qw,
                                      const int32_t* __restrict__ pos, int rows, int top_k,
                                      const uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ scores, int64_t ld) {
    const int r0 = blockIdx.y * kScoreRows, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int64_t key0 = (int64_t) blockIdx.x * kScoreKeys;
    __shared__ int64_t s_n;
    if (threadIdx.x == 0) {
        int64_t n = 0;
        for (int i = 0; i < kScoreRows && r0 + i < rows; ++i) {
            const int64_t ni = (int64_t) pos[r0 + i] + 1;
            if (ni > top_k && ni > n) n = ni;
        }
        s_n = n;
    }
    __shared__ __align__(16) uint8_t sa[kScoreRows * kIdxHeads][kScoreLd];
    __shared__ __align__(16) uint8_t sb[kScoreKeys][kScoreLd];
    __shared__ float sks[kScoreKeys];
    __syncthreads();
    if (key0 >= s_n) return;
    uint32_t kw[kKeyTileLoads<kScoreKeys, kScoreWarps * 32>];
    key_tile_load<kScoreKeys, kScoreWarps * 32>(kw, idx, cs, key0, s_n);
    for (int i = threadIdx.x; i < kScoreRows * kIdxHeads * kIdxDim / 4; i += kScoreWarps * 32) {
        const int ar = i / (kIdxDim / 4), c = i % (kIdxDim / 4);
        uint32_t w = 0;
        if (r0 + ar / kIdxHeads < rows) {
            if constexpr (Packed) {
                w = reinterpret_cast<const uint32_t*>(qf)[(size_t) r0 * kIdxHeads * kIdxDim / 4 + i];
            } else {
                const float4 v = *reinterpret_cast<const float4*>(qf + ((size_t) r0 * kIdxHeads + ar) * kIdxDim + 4 * c);
                w = (uint32_t) to_e4m3(v.x) | (uint32_t) to_e4m3(v.y) << 8 | (uint32_t) to_e4m3(v.z) << 16 |
                    (uint32_t) to_e4m3(v.w) << 24;
            }
        }
        *reinterpret_cast<uint32_t*>(&sa[ar][4 * c]) = w;
    }
    key_tile_store<kScoreKeys, kScoreWarps * 32>(kw, sb, sks);
    __syncthreads();
    const int g = lane >> 2, t = lane & 3;
    float acc[kScoreKeys / 8][4] = {};
#pragma unroll
    for (int ks = 0; ks < kIdxDim / 32; ++ks) {
        uint32_t a[4];
        a[0] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g][ks * 32 + 4 * t]);
        a[1] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g + 8][ks * 32 + 4 * t]);
        a[2] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g][ks * 32 + 16 + 4 * t]);
        a[3] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g + 8][ks * 32 + 16 + 4 * t]);
#pragma unroll
        for (int j = 0; j < kScoreKeys / 8; ++j) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sb[j * 8 + g][ks * 32 + 4 * t]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sb[j * 8 + g][ks * 32 + 16 + 4 * t]);
            mma_e4m3(acc[j], a, b0, b1);
        }
    }
    const int h = g & 3;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = r0 + warp * (16 / kIdxHeads) + (g >> 2) + 2 * half;
        const bool live = r < rows && (int64_t) pos[r < rows ? r : 0] + 1 > top_k;
        const float w = live ? qw[(size_t) r * kIdxHeads + h] : 0.f;
        const int64_t n = live ? (int64_t) pos[r] + 1 : 0;
#pragma unroll
        for (int j = 0; j < kScoreKeys / 8; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v = w * fmaxf(acc[j][2 * half + e], 0.0f);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                const int kk = j * 8 + 2 * t + e;
                if (h == 0 && key0 + kk < n) scores[(size_t) r * ld + key0 + kk] = v * sks[kk];
            }
    }
}

template <bool Packed>
__global__ void __launch_bounds__(kScoreWarps * 32) idx_scores_kernel(const float* __restrict__ qf,
                                                                      const float* __restrict__ qw,
                                                                      const int32_t* __restrict__ pos, int rows, int top_k,
                                                                      const uint8_t* __restrict__ idx, int64_t cs,
                                                                      float* __restrict__ scores, int64_t ld) {
    bk::pdl_wait();
    idx_scores_wide_stage<Packed>(qf, qw, pos, rows, top_k, idx, cs, scores, ld);
}

// A 128-key tile stores eight 16-byte panels in instruction order,
// followed by the original 128 scales. The unused last rows are zero.
constexpr int kKeyPanel = 128;
constexpr int kPanelWords = kKeyPanel * kIdxRowBytes / sizeof(uint32_t);
static_assert(kPanelWords == 4224 && kIdxDim == 128 && kIdxHeads == 4);

__global__ void idx_key_panels_kernel(const uint8_t* __restrict__ src, int64_t stride, uint32_t* __restrict__ panels,
                                      int count) {
    bk::pdl_wait();
    const int lane = threadIdx.x & 31;
    const int tile = (int) blockIdx.x;
    auto* dst = panels + tile * kPanelWords;
    const int base = tile * kKeyPanel;
#pragma unroll 4
    for (int j = threadIdx.x >> 5; j < kKeyPanel; j += 8) {
        const int row = base + j;
        const auto* q = reinterpret_cast<const uint32_t*>(src + (int64_t) min(row, count - 1) * stride);
        dst[((lane >> 2) * kKeyPanel + j) * 4 + (lane & 3)] = row < count ? q[lane] : 0u;
        if (!lane) dst[4096 + j] = row < count ? q[32] : 0u;
    }
}

__device__ __forceinline__ uint32_t idx_four(const float4& v) {
    return (uint32_t) to_e4m3(v.x) | (uint32_t) to_e4m3(v.y) << 8 | (uint32_t) to_e4m3(v.z) << 16 |
           (uint32_t) to_e4m3(v.w) << 24;
}

// One warp prepares four positions for all four matrix steps. Every
// lane pairs the two heads it adds first across the two MMA rows.
__global__ void idx_query_panels_kernel(const float4* __restrict__ src, uint4* __restrict__ panel) {
    bk::pdl_wait();
    const int w = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const float4* q = src + (w * 16 + 2 * g) * 32 + step * 8 + t;
        panel[(w * 4 + step) * 32 + lane] =
            make_uint4(idx_four(q[0]), idx_four(q[32]), idx_four(q[4]), idx_four(q[32 + 4]));
    }
}

enum class PanelMode { Full, Sample, Filter, Retry };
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
    const uint32_t* retry;
};

// The dot products use the original order. Fold head pairs in registers
// and split adjacent key stripes evenly between the two lane groups.
template <PanelMode Mode>
__global__ void __launch_bounds__(256) idx_panel_scores_kernel(
    const uint4* __restrict__ query, const float* __restrict__ qw, const int32_t* __restrict__ pos, int top_k,
    const uint32_t* __restrict__ panel, float* __restrict__ scores, int ld, PanelScreen screen) {
    bk::pdl_wait();
    if constexpr (Mode == PanelMode::Retry) {
        if (!*screen.retry) return;
    }
    const unsigned tile = blockIdx.x;
    const int r0 = blockIdx.y * 32;
    const int k0 = tile * kKeyPanel;
    const int last = pos[r0 + 31] + 1;
    if (k0 >= last || last <= top_k) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    unsigned source = tile;
    unsigned column = threadIdx.x % kKeyPanel;
    if constexpr (Mode == PanelMode::Sample) {
        // Here ld is the live bound. Take eight adjacent keys per stratum
        // from the prefix visible to all 32 queries. Neighboring positions
        // can be strongly correlated within one 128-key panel.
        const unsigned group = tile * 16 + column / 8;
        const unsigned tick = group * 64 + ((group * 2654435761u + 980026789u) >> 26);
        const unsigned band = unsigned((uint64_t(tick) * (unsigned(ld - 31) >> 3)) >> 16);
        source = band / 16;
        column = (band % 16) * 8 + column % 8;
    }
    const auto* keys = panel + source * kPanelWords;
    __shared__ __align__(16) uint32_t key[4096];
    __shared__ float scale[kKeyPanel];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int j = i * 256 + threadIdx.x;
        const int k = Mode == PanelMode::Sample ? (j & -kKeyPanel) + int(column) : j;
        reinterpret_cast<uint4*>(key)[j] = reinterpret_cast<const uint4*>(keys)[k];
    }
    if (threadIdx.x < kKeyPanel) scale[threadIdx.x] = __uint_as_float(keys[4096 + column]);
    uint4 packed[4];
#pragma unroll
    for (int step = 0; step < 4; ++step)
        packed[step] = query[((blockIdx.y * 8 + warp) * 4 + step) * 32 + lane];
    __syncthreads();
    float acc[16][4] = {};
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        uint32_t a[4] = {packed[step].x, packed[step].y, packed[step].z, packed[step].w};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int i = step * 1024 + j * 32 + lane;
            mma_e4m3(acc[j], a, key[i], key[i + 512]);
        }
    }
    // Consecutive heads share the low and high rows of each MMA result.
    // Fold 0+1 and 2+3 here, rounding both products before the first sum.
    const int h = (g & 1) * 2;
    const int r = r0 + warp * 4 + (g >> 1);
    const int n = pos[r] + 1;
    const TopCut cut = Mode == PanelMode::Filter ? screen.cuts[r] : TopCut{};
    const unsigned bin = r * kStripes + (tile & (kStripes - 1));
    const float w0 = qw[r * 4 + h], w1 = qw[r * 4 + h + 1];
#pragma unroll
    for (int j = 0; j < 16; j += 2) {
        const int kk = j * 8 + (g & 1) * 8 + 2 * t;
        float v[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float first = __fmul_rn(w0, fmaxf(acc[j][e], 0.f)) + __fmul_rn(w1, fmaxf(acc[j][2 + e], 0.f));
            float next = __fmul_rn(w0, fmaxf(acc[j + 1][e], 0.f)) + __fmul_rn(w1, fmaxf(acc[j + 1][2 + e], 0.f));
            // Adjacent groups of four lanes exchange one partial each.
            // The group writing the even key stripe takes the left result.
            const float other = __shfl_xor_sync(0xffffffffu, h ? first : next, 4);
            v[e] = ((h ? next : first) + other) * scale[kk + e];
        }
        if constexpr (Mode == PanelMode::Sample) {
            auto* dest = scores + r * kSampleKeys + blockIdx.x * kKeyPanel + kk;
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
        } else if (n > top_k && k0 + kk < n) {
            float* dest = scores + r * ld + k0 + kk;
            if (k0 + kk + 1 < n) *reinterpret_cast<float2*>(dest) = make_float2(v[0], v[1]);
            else *dest = v[0];
        }
    }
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

__global__ void __launch_bounds__(kTopThreads) idx_screen_cut(const float* samples, int live, TopCut* cuts, uint32_t* counts, uint32_t* retry) {
    bk::pdl_wait();
    const int r = blockIdx.x;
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
    if (!r && !threadIdx.x) *retry = 0;
}

// Count every survivor, including any beyond a stripe's capacity. Only use the
// short list when it is a complete prefix of the desired order with at least K
// entries. Its physical order is arbitrary, so break ties explicitly by index.
__global__ void __launch_bounds__(kTopThreads) idx_finish_screen(const uint64_t* __restrict__ kept,
                                                               const uint32_t* __restrict__ counts,
                                                               uint32_t* __restrict__ retry,
                                                               int32_t* __restrict__ sel) {
    bk::pdl_wait();
    constexpr int K = kPanelTop;
    constexpr uint32_t index_mask = (1u << 20) - 1;
    const int t = threadIdx.x, lane = t & 31, r = blockIdx.x;
    const uint32_t size = lane < kStripes ? counts[r * kStripes + lane] : 0;
    const uint32_t total = __reduce_add_sync(0xffffffffu, size);
    const uint32_t most = __reduce_max_sync(0xffffffffu, size);
    if (total < K || most > kTopThreads) {
        if (!t) atomicOr(retry, 1u << r);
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
                const uint32_t pos = tie ? ~uint32_t(base[j * kTopThreads + t]) : 0;
                hist_add_warp(sm.hist, tie && (pos & prefix) == boundary, (pos >> shift) & 1023u, lane);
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
        if (!t) atomicOr(retry, 1u << r);
        return;
    }
#pragma unroll
    for (int j = 0; j < kStripes; ++j)
        if ((take >> j) & 1) sm.hist[rank++] = uint32_t(base[j * kTopThreads + t]);
    __syncthreads();
    using Sort = cub::BlockRadixSort<uint32_t, kTopThreads, 2>;
    __shared__ typename Sort::TempStorage order;
    uint32_t ids[2] = {sm.hist[t], sm.hist[t + kTopThreads]};
    Sort(order).SortBlockedToStriped(ids, 0, 20);
    sel[r * K + t] = int32_t(ids[0]);
    sel[r * K + t + kTopThreads] = int32_t(ids[1]);
}

template <bool Fragments>
__global__ void __launch_bounds__(kDecScoreWarps * 32, 4) idx_scores_decode_kernel(
    const float* __restrict__ qf, const float* __restrict__ qw, const int32_t* __restrict__ pos, int rows, int top_k,
    const uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ scores, int64_t ld) {
    bk::pdl_wait();
    idx_scores_decode_stage<Fragments>(qf, qw, pos, rows, top_k, idx, cs, scores, ld);
}

// ---- thin top-k and attention kernel wrappers -------------------------------------------------------------------------

__global__ void __launch_bounds__(kTopThreads) idx_topk_reg8k_kernel(const float* __restrict__ scores, int64_t ld,
                                                                     const int32_t* __restrict__ pos, int top_k,
                                                                     int32_t* __restrict__ sel) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    const int n = (int) pos[r] + 1;
    if (n <= top_k) return;
    const float* s = scores + (size_t) r * ld;
    __shared__ TopRadixShared sm;
    top_select_f32_reg8k_stage(sm, s, n, (uint32_t) top_k,
                               [&](int rank, int64_t i, uint32_t) { sel[(size_t) r * top_k + rank] = (int32_t) i; });
}

__global__ void __launch_bounds__(kTopThreads) idx_topk_kernel(const float* __restrict__ scores, int64_t ld,
                                                               const int32_t* __restrict__ pos, int top_k,
                                                               int32_t* __restrict__ sel) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const float* s = scores + (size_t) r * ld;
    __shared__ TopRadixShared sm;
    top_select_f32_stage(sm, s, n, (uint32_t) top_k,
                         [&](int rank, int64_t i, uint32_t) { sel[(size_t) r * top_k + rank] = (int32_t) i; });
}

// A full prompt slice can assign one block to each row. Select by
// coarse bin, then compare original order keys and preserve position ties.
__global__ void __launch_bounds__(kTopThreads) idx_topk_narrowed_kernel(const float* __restrict__ scores, int64_t ld,
                                                                       const int32_t* __restrict__ pos, int top_k,
                                                                       int32_t* __restrict__ sel) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    const int n = pos[r] + 1;
    if (n <= top_k) return;
    const float* s = scores + (size_t) r * ld;
    __shared__ TopRadixShared sm;
    __shared__ __align__(16) uint64_t pool[4096];
    top_select_filtered_stage(sm, pool, s, n, (uint32_t) top_k,
                              [&](int rank, int64_t i, uint32_t) { sel[(size_t) r * top_k + rank] = (int32_t) i; });
}

template <bool REG8K, bool FILTER = false, bool Retry = false>
__global__ void __launch_bounds__(kTopThreads) idx_topk_chunk_kernel(const float* __restrict__ scores, int64_t ld,
                                                                     const int32_t* __restrict__ pos, int top_k, int chunk,
                                                                     int chunks, uint64_t* __restrict__ cand,
                                                                     int* __restrict__ count) {
    bk::pdl_wait();
    if constexpr (Retry) {
        if (!(uint32_t(count[chunks * gridDim.y]) & (1u << blockIdx.y))) return;
    }
    const int c = blockIdx.x, r = blockIdx.y;
    const int64_t n = (int64_t) pos[r] + 1, c0 = (int64_t) c * chunk;
    if (n <= top_k || c0 >= n) return;
    const int64_t m = min((int64_t) chunk, n - c0);
    const uint32_t take = (uint32_t) min((int64_t) top_k, m);
    const float* s = scores + (size_t) r * ld + c0;
    if (threadIdx.x == 0) count[(size_t) r * chunks + c] = (int) take;
    if (m <= (int64_t) take) {
        uint64_t* o = cand + ((size_t) r * chunks + c) * top_k;
        const uint32_t c0_u = (uint32_t) c0;
        for (int64_t i = threadIdx.x; i < m; i += kTopThreads)
            o[i] = ((uint64_t) order_key(s[i]) << 32) | (c0_u + (uint32_t) i);
        return;
    }
    __shared__ TopRadixShared sm;
    auto emit = [&](int rank, int64_t i, uint32_t k) {
        const size_t base = ((size_t) blockIdx.y * chunks + blockIdx.x) * top_k;
        const uint32_t off = (uint32_t) ((int64_t) blockIdx.x * chunk);
        cand[base + rank] = ((uint64_t) k << 32) | (off + (uint32_t) i);
    };
    if constexpr (REG8K) top_select_f32_reg8k_stage(sm, s, (int) m, take, emit);
    else if constexpr (FILTER) {
        __shared__ __align__(16) uint64_t pool[4096];
        top_select_filtered_stage(sm, pool, s, (int) m, take, emit);
    } else top_select_f32_stage(sm, s, m, take, emit);
}

template <bool Cached, bool Retry = false>
__global__ void __launch_bounds__(kTopThreads) idx_topk_merge_kernel(const int32_t* __restrict__ pos, int top_k, int chunk,
                                                                     int chunks, const uint64_t* __restrict__ cand,
                                                                     const int* __restrict__ count,
                                                                     int32_t* __restrict__ sel) {
    bk::pdl_wait();
    if constexpr (Retry) {
        if (!(uint32_t(count[chunks * gridDim.x]) & (1u << blockIdx.x))) return;
    }
    const int r = blockIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const int used = (int) ((n + chunk - 1) / chunk);
    const uint64_t* cr = cand + (size_t) r * chunks * top_k;
    const int* nr = count + (size_t) r * chunks;
    const int64_t total_valid = (int64_t) (used - 1) * top_k + (int64_t) nr[used - 1];
    __shared__ TopRadixShared sm;
    top_select_list<Cached>(sm, cr, total_valid, (uint32_t) top_k,
                          [&](int rank, int64_t i, uint32_t) { sel[(size_t) r * top_k + rank] = (int32_t) (cr[i] & 0xffffffffu); });
}

// The merge in two levels once there are more chunks than one block merges well: first each block takes the top_k of up
// to kTopMergeFan consecutive chunks' candidates, then one block per row takes the top_k of those lists. A candidate list
// is in ascending position order and a tie goes to the lower candidate, so both levels keep the lower position: the
// selection is the one a single merge makes.
constexpr int kTopMergeFan = 8;

template <bool Cached>
__global__ void __launch_bounds__(kTopThreads) idx_topk_group_kernel(const int32_t* __restrict__ pos, int top_k, int chunk,
                                                                    int chunks, int groups,
                                                                    const uint64_t* __restrict__ cand,
                                                                    const int* __restrict__ count,
                                                                    uint64_t* __restrict__ gcand, int* __restrict__ gcount) {
    bk::pdl_wait();
    const int g = blockIdx.x, r = blockIdx.y;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const int used = (int) ((n + chunk - 1) / chunk);
    const int c0 = g * kTopMergeFan;
    if (c0 >= used) return;
    const int c1 = min(used, c0 + kTopMergeFan);
    const uint64_t* cr = cand + ((size_t) r * chunks + c0) * top_k;
    const int64_t total_valid = (int64_t) (c1 - c0 - 1) * top_k + count[(size_t) r * chunks + c1 - 1];
    const uint32_t take = (uint32_t) min((int64_t) top_k, total_valid);
    uint64_t* o = gcand + ((size_t) r * groups + g) * top_k;
    if (threadIdx.x == 0) gcount[(size_t) r * groups + g] = (int) take;
    if (total_valid <= (int64_t) take) {
        for (int64_t i = threadIdx.x; i < total_valid; i += kTopThreads) o[i] = cr[i];
        return;
    }
    __shared__ TopRadixShared sm;
    top_select_list<Cached>(sm, cr, total_valid, take, [&](int rank, int64_t i, uint32_t) { o[rank] = cr[i]; });
}

template <bool Cached>
__global__ void __launch_bounds__(kTopThreads) idx_topk_merge_groups_kernel(
    const int32_t* __restrict__ pos, int top_k, int chunk, int groups, const uint64_t* __restrict__ gcand,
    const int* __restrict__ gcount, int32_t* __restrict__ sel) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const int used = (int) ((n + chunk - 1) / chunk);
    const int used_groups = (used + kTopMergeFan - 1) / kTopMergeFan;
    const uint64_t* cr = gcand + (size_t) r * groups * top_k;
    const int64_t total_valid = (int64_t) (used_groups - 1) * top_k + gcount[(size_t) r * groups + used_groups - 1];
    __shared__ TopRadixShared sm;
    top_select_list<Cached>(sm, cr, total_valid, (uint32_t) top_k,
                          [&](int rank, int64_t i, uint32_t) { sel[(size_t) r * top_k + rank] = (int32_t) (cr[i] & 0xffffffffu); });
}

template <KvFmt F>
__global__ void __launch_bounds__(kAttnThreads, 2) attend_kernel(const float* __restrict__ q, int64_t ld_q,
                                                                 const int32_t* __restrict__ pos,
                                                                 const int32_t* __restrict__ sel, int heads, int top_k,
                                                                 float scale, const uint8_t* __restrict__ cache0,
                                                                 const uint8_t* const* __restrict__ row_cache, int64_t cs,
                                                                 int chunks, Part* __restrict__ parts,
                                                                 float* __restrict__ outs, int r0) {
    bk::pdl_wait();
    const uint8_t* __restrict__ cache = row_cache ? row_cache[r0 + blockIdx.y] : cache0;
    attend_tiles_stage<F, false>(q, ld_q, pos, sel, heads, top_k, scale, cache, (size_t) cs, chunks, parts, outs, nullptr, r0);
}

constexpr int kRowBlocksPerSm = 2;

template <KvFmt F>
__global__ void __launch_bounds__(kAttnThreads, kRowBlocksPerSm) attend_rows_kernel(const float* __restrict__ q, int64_t ld_q,
                                                                      const int32_t* __restrict__ pos,
                                                                      const int32_t* __restrict__ sel, int heads,
                                                                      int top_k, float scale,
                                                                      const uint8_t* __restrict__ cache, int64_t cs,
                                                                      float* __restrict__ out, int r0) {
    attend_tiles_stage<F, true>(q, ld_q, pos, sel, heads, top_k, scale, cache, (size_t) cs, 1, nullptr, nullptr, out, r0);
}

template <bool Q8>
__global__ void __launch_bounds__(kAttnThreads) merge_kernel(const int32_t* __restrict__ pos, int heads, int top_k,
                                                             int chunks, const Part* __restrict__ parts,
                                                             const float* __restrict__ outs, float* __restrict__ out,
                                                             bk::Q81Fm* __restrict__ out_q8, int r0) {
    bk::pdl_wait();
    merge_stage<Q8>(pos, heads, top_k, chunks, parts, outs, out, out_q8, r0);
}

int attn_chunks(int top_k, int64_t max_keys) {
    const int64_t nk = std::min<int64_t>(top_k, max_keys);
    return (int) ((nk + kAttnChunk - 1) / kAttnChunk);
}

int multiprocessors(cudaStream_t stream) {
    static std::atomic<int> known[64];
    int dev = -1;
#if CUDART_VERSION >= 12080
    if (stream != nullptr && stream != cudaStreamLegacy && stream != cudaStreamPerThread) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const cudaError_t ce = cudaStreamIsCapturing(stream, &cap);
        if (ce == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
            if (cudaStreamGetDevice(stream, &dev) != cudaSuccess) {
                (void) cudaGetLastError();
                dev = -1;
            }
        } else if (ce != cudaSuccess) {
            (void) cudaGetLastError();
        }
    }
#else
    (void) stream;
#endif
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 1;
    }
    if (dev < 0 || dev >= 64) return 1;
    int v = known[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            v = sms;
        } else {
            (void) cudaGetLastError();
            v = 1;
        }
        known[dev].store(v, std::memory_order_release);
    }
    return v;
}

int top_chunks(int rows, int top_k, int64_t max_keys, cudaStream_t stream) {
    if (max_keys < kTopChunkMinKeys) return 1;
    const int sms = multiprocessors(stream);
    const int64_t min_chunk = std::max<int64_t>(kTopChunkKeys, top_k);
    const int64_t by_keys = (max_keys + min_chunk - 1) / min_chunk;
    return (int) std::max<int64_t>(1, std::min<int64_t>({by_keys, sms / std::max(rows, 1), kTopMaxChunks}));
}

template <bool Q8>
void launch_sdsa_attend(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads,
                        int top_k, float scale, const SdsaCache& c, int64_t max_keys, void* scratch, float* out,
                        bk::Q81Fm* out_q8, void* stream, const uint8_t* const* row_kv) {
    if (rows <= 0) return;
    if (heads > kSdsaMaxHeads) throw std::runtime_error("mistral5 sdsa_attend: too many heads");
    const int chunks = attn_chunks(top_k, max_keys);
    const int slice = std::min(rows, kAttnSlice);
    Part* parts = static_cast<Part*>(scratch);
    float* outs = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch) +
                                           (((size_t) slice * chunks * kSdsaMaxHeads * sizeof(Part) + 255) & ~(size_t) 255));
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t cs = kv_stride(c);
    for (int r0 = 0; r0 < rows; r0 += slice) {
        const int n = std::min(slice, rows - r0);
        const dim3 agrid((unsigned) chunks, (unsigned) n);
        switch (c.fmt) {
            case KvFmt::Fp8:
                bk::launch_pdl(attend_kernel<KvFmt::Fp8>, agrid, dim3(kAttnThreads), 0, st, q, ld_q, pos, sel, heads, top_k,
                               scale, c.kv, row_kv, cs, chunks, parts, outs, r0);
                break;
            case KvFmt::Int8:
                bk::launch_pdl(attend_kernel<KvFmt::Int8>, agrid, dim3(kAttnThreads), 0, st, q, ld_q, pos, sel, heads, top_k,
                               scale, c.kv, row_kv, cs, chunks, parts, outs, r0);
                break;
            case KvFmt::Bf16:
                bk::launch_pdl(attend_kernel<KvFmt::Bf16>, agrid, dim3(kAttnThreads), 0, st, q, ld_q, pos, sel, heads, top_k,
                               scale, c.kv, row_kv, cs, chunks, parts, outs, r0);
                break;
        }
        const dim3 mgrid((unsigned) heads, (unsigned) n);
        bk::launch_pdl(merge_kernel<Q8>, mgrid, dim3(kAttnThreads), 0, st, pos, heads, top_k, chunks, parts, outs, out,
                       out_q8, r0);
    }
    check(Q8 ? "sdsa_attend_q8_1" : "sdsa_attend");
}

}  // namespace

void kv_store(const float* k, const float* v, int64_t ld, const int32_t* pos, int rows, const SdsaCache& c, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(kv_store_kernel, dim3(rows), dim3(128), 0, (cudaStream_t) stream, k, v, ld, pos, c.kv, kv_stride(c),
                   (int) c.fmt);
    check("kv_store");
}

void idx_prepare(const float* q, const float* kw, int64_t ld_kw, const float* k_norm, const float* k_bias, float eps,
                 const int32_t* pos, int rows, int heads, float head_scale, const SdsaCache& c, float* qf, float* qw,
                 void* stream, bool fragments) {
    if (fragments && (rows > kDecScoreRows || heads != kIdxHeads || ((uintptr_t) qf & 15) ||
                      (((uintptr_t) c.idx | (uintptr_t) idx_stride(c)) & 15)))
        throw std::runtime_error("mistral5: invalid index query fragment geometry");
    if (rows <= 0) return;
    if (heads > kIdxMaxHeads) throw std::runtime_error("mistral5 idx_prepare: too many indexer heads");
    bk::launch_pdl(fragments ? idx_prepare_kernel<true> : idx_prepare_kernel<false>, dim3(rows), dim3(32 * (heads + 1)), 0, (cudaStream_t) stream, q, kw, ld_kw, k_norm,
                   k_bias, eps, pos, heads, head_scale, c.idx, idx_stride(c), qf, qw);
    check("idx_prepare");
}

void idx_gather(const SdsaCache& c, int count, uint8_t* dest, void* stream) {
    if (count <= 0) return;
    const unsigned words = (unsigned) count * (kIdxRowBytes / sizeof(uint32_t));
    bk::launch_pdl(idx_gather_kernel, dim3((words + 255) / 256), dim3(256), 0, (cudaStream_t) stream,
                   c.idx, idx_stride(c), reinterpret_cast<uint32_t*>(dest), words);
    check("idx_gather");
}

void idx_panels(const SdsaCache& c, int count, const float* qf, int rows, uint32_t* keys, float* queries, void* stream) {
    const auto st = (cudaStream_t) stream;
    bk::launch_pdl(idx_key_panels_kernel, dim3((count + kKeyPanel - 1) / kKeyPanel), dim3(256), 0, st,
                   c.idx, idx_stride(c), keys, count);
    bk::launch_pdl(idx_query_panels_kernel, dim3(rows / 32), dim3(256), 0, st,
                   reinterpret_cast<const float4*>(qf), reinterpret_cast<uint4*>(queries));
    check("idx_panels");
}

void idx_panel_scores(const float* queries, const float* qw, const int32_t* pos, int rows, int top_k,
                      const uint32_t* keys, int live, float* scores, int ld, void* stream) {
    const dim3 grid((live + kKeyPanel - 1) / kKeyPanel, rows / 32);
    bk::launch_pdl(idx_panel_scores_kernel<PanelMode::Full>, grid, dim3(256), 0, (cudaStream_t) stream,
                   reinterpret_cast<const uint4*>(queries), qw, pos, top_k, keys, scores, ld, PanelScreen{});
    check("idx_panel_scores");
}

// Full 32-row score panels in the 1M bucket. The transient sample, cuts,
// counters and candidates fit in the score workspace. The retry mask is
// separate and uses four bytes of the selector's 512-byte alignment margin.
bool idx_panel_select(const float* queries, const float* qw, const int32_t* pos, const uint32_t* keys, int live,
                      float* scores, int ld, int32_t* sel, void* scratch, void* stream) {
    const auto st = (cudaStream_t) stream;
    constexpr int rows = 32, K = kPanelTop, chunks = 5;
    if (ld != (1 << 20) || live <= ld / 2 || live > ld || !scratch ||
        (((uintptr_t) scores | (uintptr_t) scratch) & 15u) || top_chunks(rows, K, live, st) != chunks) return false;
    const auto* q = reinterpret_cast<const uint4*>(queries);
    auto* cuts = reinterpret_cast<TopCut*>(scores + rows * kSampleKeys);
    auto* counts = reinterpret_cast<uint32_t*>(cuts + rows);
    auto* kept = reinterpret_cast<uint64_t*>(counts + rows * kStripes);
    auto* cand = static_cast<uint64_t*>(scratch);
    auto* count = reinterpret_cast<int*>(cand + rows * chunks * K);
    auto* retry = reinterpret_cast<uint32_t*>(count + rows * chunks);
    const PanelScreen buffers{cuts, counts, kept, retry};
    const dim3 grid((live + kKeyPanel - 1) / kKeyPanel);
    bk::launch_pdl(idx_panel_scores_kernel<PanelMode::Sample>, dim3(kSampleKeys / kKeyPanel), dim3(256), 0, st,
                   q, qw, pos, K, keys, scores, live, buffers);
    bk::launch_pdl(idx_screen_cut, dim3(rows), dim3(kTopThreads), 0, st, scores, live, cuts, counts, retry);
    bk::launch_pdl(idx_panel_scores_kernel<PanelMode::Filter>, grid, dim3(256), 0, st,
                   q, qw, pos, K, keys, scores, live, buffers);
    bk::launch_pdl(idx_finish_screen, dim3(rows), dim3(kTopThreads), 0, st, kept, counts, retry, sel);
    // Retry entirely on the device. The full selector is unchanged for all
    // other calls. Only the marked rows can replace a finished selection.
    const int chunk = ((live + chunks - 1) / chunks + 1023) / 1024 * 1024;
    bk::launch_pdl(idx_panel_scores_kernel<PanelMode::Retry>, grid, dim3(256), 0, st,
                   q, qw, pos, K, keys, scores, ld, buffers);
    bk::launch_pdl(idx_topk_chunk_kernel<false, true, true>, dim3(chunks, rows), dim3(kTopThreads), 0, st,
                   scores, int64_t(ld), pos, K, chunk, chunks, cand, count);
    bk::launch_pdl(idx_topk_merge_kernel<false, true>, dim3(rows), dim3(kTopThreads), 0, st,
                   pos, K, chunk, chunks, cand, count, sel);
    check("idx_panel_select");
    return true;
}

void idx_scores_packed(const float* qf, const float* qw, const int32_t* pos, int top_k, const SdsaCache& c,
                       int64_t max_keys, float* scores, float* packed, void* stream) {
    const cudaStream_t st = (cudaStream_t) stream;
    constexpr int words = kScoreRows * kIdxHeads * kIdxDim / 4;
    static_assert(kScoreRows == 32 && words % 256 == 0);
    bk::launch_pdl(idx_pack_query_kernel, dim3(words / 256), dim3(256), 0, st, qf, reinterpret_cast<uint32_t*>(packed));
    bk::launch_pdl(idx_scores_kernel<true>, dim3((unsigned) ((max_keys + kScoreKeys - 1) / kScoreKeys)),
                   dim3(kScoreWarps * 32), 0, st, packed, qw, pos, kScoreRows, top_k, c.idx, idx_stride(c), scores, max_keys);
    check("idx_scores_packed");
}

void idx_scores(const float* qf, const float* qw, const int32_t* pos, int rows, int heads, int top_k, const SdsaCache& c,
                int64_t max_keys, float* scores, int64_t ld, void* stream, bool fragments) {
    if (fragments && (rows > kDecScoreRows || heads != kIdxHeads || ((uintptr_t) qf & 15) ||
                      (((uintptr_t) c.idx | (uintptr_t) idx_stride(c)) & 15)))
        throw std::runtime_error("mistral5: invalid index query fragment geometry");
    if (rows <= 0 || max_keys <= top_k) return;
    if (heads != kIdxHeads) throw std::runtime_error("mistral5 idx_scores: the indexer has 4 heads");
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t cs = idx_stride(c);
    if (rows <= 8) {
        const dim3 grid((unsigned) ((max_keys + kDecScoreKeys - 1) / kDecScoreKeys),
                        (unsigned) ((rows + kDecScoreRows - 1) / kDecScoreRows));
        bk::launch_pdl(fragments ? idx_scores_decode_kernel<true> : idx_scores_decode_kernel<false>, grid, dim3(kDecScoreWarps * 32), 0, st, qf, qw, pos, rows, top_k, c.idx, cs,
                       scores, ld);
    } else {
        const dim3 grid((unsigned) ((max_keys + kScoreKeys - 1) / kScoreKeys),
                        (unsigned) ((rows + kScoreRows - 1) / kScoreRows));
        bk::launch_pdl(idx_scores_kernel<false>, grid, dim3(kScoreWarps * 32), 0, st, qf, qw, pos, rows, top_k, c.idx, cs, scores,
                       ld);
    }
    check("idx_scores");
}

size_t idx_topk_scratch_bytes(int rows, int top_k, int64_t max_keys) {
    if (max_keys < kTopChunkMinKeys) return 0;
    const int sms = multiprocessors(nullptr);
    const int64_t min_chunk = std::max<int64_t>(kTopChunkKeys, top_k);
    const int64_t by_keys = std::min<int64_t>((max_keys + min_chunk - 1) / min_chunk, kTopMaxChunks);
    if (by_keys < 2) return 0;   // any row count: a batch's segments, fewer rows each, split under its sizing
    const int64_t blocks = std::min<int64_t>(sms, (int64_t) rows * by_keys);
    // the candidates, then (when the merge takes two levels) the lists of at most a quarter as many groups of chunks
    const int64_t group_lists = by_keys >= 2 * kTopMergeFan ? (blocks + 3) / 4 : 0;
    return (size_t) (blocks + group_lists) * (top_k * sizeof(uint64_t) + sizeof(int)) + 512;
}

void idx_topk(const float* scores, int64_t ld, const int32_t* pos, int rows, int top_k, int64_t max_keys, int32_t* sel,
              void* scratch, void* stream) {
    if (rows <= 0 || max_keys <= top_k) return;
    const cudaStream_t st = (cudaStream_t) stream;
    const int chunks = top_chunks(rows, top_k, max_keys, st);
    const int chunk = chunks >= 2 ? (int) ((((max_keys + chunks - 1) / chunks) + 1023) / 1024 * 1024) : 0;
    // The prompt reader schedules one 16M-score slice at these widths.
    const bool full = top_k == 2048 && rows >= 64 && rows <= 1024 && (rows & (rows - 1)) == 0 &&
                      ld == (1 << 24) / rows && max_keys <= ld && !((uintptr_t) scores & 15u);
    if (chunks < 2 || !scratch || chunk < top_k) {
        if (max_keys <= 8192) {
            bk::launch_pdl(idx_topk_reg8k_kernel, dim3(rows), dim3(kTopThreads), 0, st, scores, ld, pos, top_k, sel);
        } else if (full && rows >= 128 && chunks == 1 && max_keys == ld) {
            bk::launch_pdl(idx_topk_narrowed_kernel, dim3(rows), dim3(kTopThreads), 0, st, scores, ld, pos, top_k, sel);
        } else {
            bk::launch_pdl(idx_topk_kernel, dim3(rows), dim3(kTopThreads), 0, st, scores, ld, pos, top_k, sel);
        }
    } else {
        auto* cand = static_cast<uint64_t*>(scratch);
        auto* count = reinterpret_cast<int*>(static_cast<uint8_t*>(scratch) + (size_t) rows * chunks * top_k * sizeof(uint64_t));
        const dim3 cgrid((unsigned) chunks, (unsigned) rows);
        if (chunk <= 8192) {
            bk::launch_pdl(idx_topk_chunk_kernel<true>, cgrid, dim3(kTopThreads), 0, st, scores, ld, pos, top_k, chunk,
                           chunks, cand, count);
        } else if ((full && rows == 64 && chunks == 2 && max_keys > 131072) ||
                   (rows == 32 && chunks == 5 && top_k == 2048 && max_keys > 65536 && max_keys <= 1048576 &&
                    (ld & 3) == 0 && ((uintptr_t) scores & 15u) == 0)) {
            bk::launch_pdl(idx_topk_chunk_kernel<false, true>, cgrid, dim3(kTopThreads), 0, st, scores, ld, pos,
                           top_k, chunk, chunks, cand, count);
        } else {
            bk::launch_pdl(idx_topk_chunk_kernel<false>, cgrid, dim3(kTopThreads), 0, st, scores, ld, pos, top_k, chunk,
                           chunks, cand, count);
        }
        static_assert(kTopMaxChunks <= 64 && kTopMergeFan == 8);
        const bool cached = rows <= 4 && top_k == 2048 && (chunks <= 8 || chunks >= 2 * kTopMergeFan);
        if (chunks >= 2 * kTopMergeFan) {
            const int groups = (chunks + kTopMergeFan - 1) / kTopMergeFan;
            const size_t listed = ((size_t) rows * chunks * (top_k * sizeof(uint64_t) + sizeof(int)) + 255) & ~(size_t) 255;
            auto* gcand = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(scratch) + listed);
            auto* gcount = reinterpret_cast<int*>(gcand + (size_t) rows * groups * top_k);
            bk::launch_pdl(cached ? idx_topk_group_kernel<true> : idx_topk_group_kernel<false>, dim3((unsigned) groups, (unsigned) rows), dim3(kTopThreads), 0, st, pos,
                           top_k, chunk, chunks, groups, (const uint64_t*) cand, (const int*) count, gcand, gcount);
            bk::launch_pdl(cached ? idx_topk_merge_groups_kernel<true> : idx_topk_merge_groups_kernel<false>, dim3(rows), dim3(kTopThreads), 0, st, pos, top_k, chunk, groups,
                           (const uint64_t*) gcand, (const int*) gcount, sel);
        } else {
            bk::launch_pdl(cached ? idx_topk_merge_kernel<true> : idx_topk_merge_kernel<false>, dim3(rows), dim3(kTopThreads), 0, st, pos, top_k, chunk, chunks,
                           (const uint64_t*) cand, (const int*) count, sel);
        }
    }
    check("idx_topk");
}

size_t attn_scratch_bytes(int rows, int heads, int top_k, int64_t max_keys) {
    (void) heads;
    const size_t slice = (size_t) std::min(rows, kAttnSlice);
    const size_t chunks = (size_t) attn_chunks(top_k, max_keys);
    return slice * chunks * kSdsaMaxHeads * (sizeof(Part) + kSdsaHeadDim * sizeof(float)) + 256;
}

int sdsa_pass_rows(int limit, void* stream) {
    // One block per row. A few blocks in a last wave can cost nearly a full wave.
    // Move them into the next pass when they share the last indexer tile with this wave.
    const int wave = kRowBlocksPerSm * multiprocessors((cudaStream_t) stream);
    const int full = limit / wave * wave;
    return full && (full - 1) / kScoreRows == (limit - 1) / kScoreRows ? full : limit;
}

void sdsa_attend_rows(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                      float scale, const SdsaCache& c, float* out, void* stream) {
    if (rows <= 0) return;
    if (heads > kSdsaMaxHeads) throw std::runtime_error("mistral5 sdsa_attend_rows: too many heads");
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t cs = kv_stride(c);
    switch (c.fmt) {
        case KvFmt::Fp8:
            attend_rows_kernel<KvFmt::Fp8><<<(unsigned) rows, kAttnThreads, 0, st>>>(q, ld_q, pos, sel, heads, top_k, scale,
                                                                                     c.kv, cs, out, 0);
            break;
        case KvFmt::Int8:
            attend_rows_kernel<KvFmt::Int8><<<(unsigned) rows, kAttnThreads, 0, st>>>(q, ld_q, pos, sel, heads, top_k, scale,
                                                                                      c.kv, cs, out, 0);
            break;
        case KvFmt::Bf16:
            attend_rows_kernel<KvFmt::Bf16><<<(unsigned) rows, kAttnThreads, 0, st>>>(q, ld_q, pos, sel, heads, top_k, scale,
                                                                                      c.kv, cs, out, 0);
            break;
    }
    check("sdsa_attend_rows");
}

void sdsa_attend(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                 float scale, const SdsaCache& c, int64_t max_keys, void* scratch, float* out, void* stream,
                 const uint8_t* const* row_kv) {
    launch_sdsa_attend<false>(q, ld_q, pos, sel, rows, heads, top_k, scale, c, max_keys, scratch, out, nullptr, stream,
                              row_kv);
}

void sdsa_attend_q8_1(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                      float scale, const SdsaCache& c, int64_t max_keys, void* scratch, void* out_q8, void* stream,
                      const uint8_t* const* row_kv) {
    launch_sdsa_attend<true>(q, ld_q, pos, sel, rows, heads, top_k, scale, c, max_keys, scratch, nullptr,
                             static_cast<bk::Q81Fm*>(out_q8), stream, row_kv);
}

}  // namespace basalt::models::mistral5
