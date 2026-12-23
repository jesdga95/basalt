// src/models/mistral5/kernels/sdsa.cu - the sparse MQA (basalt/models/mistral5/kernels.hpp): cache rows, the FP8
// indexer's scores and top-k, and the attention over the chosen keys. A row's work is split by its own key count only, so
// its bits do not depend on the rows beside it.
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/kernels/pdl.hpp"
#include "sdsa_attend.cuh"
#include "sdsa_attend_tc.cuh"
#include "sdsa_sampled.cuh"
#include "sdsa_topk.cuh"

#include <cub/block/block_radix_sort.cuh>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <type_traits>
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

__device__ __forceinline__ uint8_t to_e4m3(float x) {
    return (uint8_t) __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float from_e4m3(uint8_t c) {
    __nv_fp8_e4m3 v;
    v.__x = c;
    return (float) v;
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
    float* o = qf + ((size_t) r * heads + h) * kIdxDim;
#pragma unroll
    for (int i = 0; i < 4; ++i) o[lane + 32 * i] = from_e4m3(to_e4m3(v[i] * inv));
    if (lane == 0) qw[(size_t) r * heads + h] = kw[(size_t) r * ld_kw + kIdxDim + h] * s * head_scale;
}

__global__ void idx_prepare_kernel(const float* __restrict__ q, const float* __restrict__ kw, int64_t ld_kw,
                                   const float* __restrict__ kn, const float* __restrict__ kb, float eps,
                                   const int32_t* __restrict__ pos, int heads, float head_scale,
                                   uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ qf, float* __restrict__ qw) {
    bk::pdl_wait();
    idx_prepare_stage(q, kw, ld_kw, kn, kb, eps, pos, heads, head_scale, idx, cs, qf, qw);
}

__device__ __forceinline__ void mma_e4m3(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    constexpr unsigned short z = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0x7Fu), "h"(z), "h"(z), "r"(0x7Fu), "h"(z),
                   "h"(z));
}

#include "sdsa_scores.cuh"

// The blocks a row's heads take, `tile` heads each.
int head_tiles(int heads, int tile) { return (heads + tile - 1) / tile; }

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

__global__ void __launch_bounds__(kSampThreads, 2) idx_topk_sampled_kernel(const float* __restrict__ scores, int64_t ld,
                                                                           const int32_t* __restrict__ pos, int top_k,
                                                                           int32_t* __restrict__ sel) {
    extern __shared__ __align__(16) uint8_t dyn_smem[];
    bk::pdl_wait();
    const int r = blockIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    top_select_f32_sampled(*reinterpret_cast<SampShared*>(dyn_smem), scores + (size_t) r * ld, n, (uint32_t) top_k,
                           sel + (size_t) r * top_k, (uint32_t) r + 1u);
}

// The same select with two sweeps over the row (see top_select_f32_two_sweep); a row whose threshold bin is too big for shared
// memory finishes in the four sweep stage, which goes on from the bin the first sweep found.
__global__ void __launch_bounds__(kTopThreads) idx_topk_two_sweep_kernel(const float* __restrict__ scores, int64_t ld,
                                                                         const int32_t* __restrict__ pos, int top_k,
                                                                         int32_t* __restrict__ sel) {
    extern __shared__ __align__(16) uint8_t dyn_smem[];
    bk::pdl_wait();
    const int r = blockIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const float* s = scores + (size_t) r * ld;
    __shared__ TopRadixShared sm;
    auto emit = [&](int rank, int64_t i, uint32_t) { sel[(size_t) r * top_k + rank] = (int32_t) i; };
    bool resume = false;
    if (!top_select_f32_two_sweep(sm, dyn_smem, s, n, (uint32_t) top_k, emit, resume))
        top_select_f32_stage(sm, s, n, (uint32_t) top_k, emit, resume);
}

#include "sdsa_row_cut.cuh"

// TWO: the chunk is selected with two sweeps over it instead of four (top_select_f32_two_sweep, in dynamic shared memory), a chunk
// whose threshold bin is too big for it going on in the four sweep stage. The candidates are the same either way.
template <bool TWO>
__global__ void __launch_bounds__(kTopThreads) idx_topk_chunk_kernel(const float* __restrict__ scores, int64_t ld,
                                                                     const int32_t* __restrict__ pos, int top_k, int chunk,
                                                                     int chunks, uint64_t* __restrict__ cand,
                                                                     int* __restrict__ count) {
    bk::pdl_wait();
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
    if constexpr (TWO) {
        extern __shared__ __align__(16) uint8_t dyn_smem[];
        bool resume = false;
        // the two sweep select does not keep the keys of the indices it puts out; the candidates carry them, so read them again
        auto emit_read = [&](int rank, int64_t i, uint32_t) { emit(rank, i, order_key(s[i])); };
        if (!top_select_f32_two_sweep(sm, dyn_smem, s, m, take, emit_read, resume))
            top_select_f32_stage(sm, s, m, take, emit, resume);
    } else {
        top_select_f32_stage(sm, s, m, take, emit);
    }
}

__global__ void __launch_bounds__(kTopThreads) idx_topk_merge_kernel(const int32_t* __restrict__ pos, int top_k, int chunk,
                                                                     int chunks, const uint64_t* __restrict__ cand,
                                                                     const int* __restrict__ count,
                                                                     int32_t* __restrict__ sel) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const int used = (int) ((n + chunk - 1) / chunk);
    const uint64_t* cr = cand + (size_t) r * chunks * top_k;
    const int* nr = count + (size_t) r * chunks;
    const int64_t total_valid = (int64_t) (used - 1) * top_k + (int64_t) nr[used - 1];
    __shared__ TopRadixShared sm;
    top_select_cand_stage(sm, cr, total_valid, (uint32_t) top_k,
                          [&](int rank, int64_t i, uint32_t) { sel[(size_t) r * top_k + rank] = (int32_t) (cr[i] & 0xffffffffu); });
}

// The merge in two levels once there are more chunks than one block merges well: first each block takes the top_k of up
// to kTopMergeFan consecutive chunks' candidates, then one block per row takes the top_k of those lists. A candidate list
// is in ascending position order and a tie goes to the lower candidate, so both levels keep the lower position: the
// selection is the one a single merge makes.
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
    top_select_cand_stage(sm, cr, total_valid, take, [&](int rank, int64_t i, uint32_t) { o[rank] = cr[i]; });
}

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
    top_select_cand_stage(sm, cr, total_valid, (uint32_t) top_k,
                          [&](int rank, int64_t i, uint32_t) { sel[(size_t) r * top_k + rank] = (int32_t) (cr[i] & 0xffffffffu); });
}

template <KvFmt F, int MAX_H = kSdsaHeadTile, bool TILED = false>
__global__ void __launch_bounds__(kAttnThreads, 2) attend_kernel(
    const float* __restrict__ q, int64_t ld_q, const int32_t* __restrict__ pos, const int32_t* __restrict__ sel,
    int heads, int top_k, float scale, const uint8_t* __restrict__ cache0,
    const uint8_t* const* __restrict__ row_cache, int64_t cs, int chunks, Part* __restrict__ parts,
    float* __restrict__ outs, int r0) {
    bk::pdl_wait();
    const uint8_t* __restrict__ cache = row_cache ? row_cache[r0 + blockIdx.y] : cache0;
    attend_tiles_stage<F, false, MAX_H, TILED>(q, ld_q, pos, sel, heads, top_k, scale, cache, (size_t) cs, chunks, parts,
                                               outs, nullptr, r0);
}

constexpr int kRowBlocksPerSm = 2;

template <KvFmt F, int MAX_H = kSdsaHeadTile, bool TILED = false>
__global__ void __launch_bounds__(kAttnThreads, kRowBlocksPerSm) attend_rows_kernel(
    const float* __restrict__ q, int64_t ld_q, const int32_t* __restrict__ pos, const int32_t* __restrict__ sel,
    int heads, int top_k, float scale, const uint8_t* __restrict__ cache, int64_t cs, float* __restrict__ out, int r0) {
    attend_tiles_stage<F, true, MAX_H, TILED>(q, ld_q, pos, sel, heads, top_k, scale, cache, (size_t) cs, 1, nullptr,
                                              nullptr, out, r0);
}

template <KvFmt F, int MAX_H = kSdsaHeadTile, bool TILED = false>
__global__ void __launch_bounds__(kAttnThreads, 2) attend_rows_small_kernel(
    const float* __restrict__ q, int64_t ld_q, const int32_t* __restrict__ pos, const int32_t* __restrict__ sel,
    int heads, int top_k, float scale, const uint8_t* __restrict__ cache, int64_t cs, float* __restrict__ out, int r0) {
    const int r = r0 + (int) blockIdx.x;
    const int32_t n = pos[r] + 1;
    const int32_t nk = n > top_k ? top_k : n;
    constexpr bool kCanTc = (F == KvFmt::Int8)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
                            || (F == KvFmt::Fp8)
#endif
        ;
    if constexpr (kCanTc) {
        if (nk > kAttnChunk) return;
    }
    attend_tiles_stage<F, true, MAX_H, TILED>(q, ld_q, pos, sel, heads, top_k, scale, cache, (size_t) cs, 1, nullptr,
                                              nullptr, out, r0);
}

template <KvFmt F, int MAX_H, bool TILED = false>
void launch_attend_rows_tc(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads,
                           int top_k, float scale, const uint8_t* kv, int64_t cs, float* out, cudaStream_t st) {
    static_assert(kAttnChunk == 64, "sdsa_attend_tc threshold must match kAttnChunk");
    launch_attend_rows_tc_only<F, MAX_H, TILED>(q, ld_q, pos, sel, rows, heads, top_k, scale, kv, cs, out, st);
    const dim3 grid((unsigned) rows, TILED ? (unsigned) head_tiles(heads, MAX_H) : 1u);
    attend_rows_small_kernel<F, MAX_H, TILED><<<grid, kAttnThreads, 0, st>>>(q, ld_q, pos, sel, heads, top_k, scale, kv, cs,
                                                                          out, 0);
}

template <bool Q8, bool TILED = false>
__global__ void __launch_bounds__(kAttnThreads) merge_kernel(const int32_t* __restrict__ pos, int heads, int top_k,
                                                             int chunks, const Part* __restrict__ parts,
                                                             const float* __restrict__ outs, float* __restrict__ out,
                                                             bk::Q81Fm* __restrict__ out_q8, int r0) {
    bk::pdl_wait();
    merge_stage<Q8, TILED>(pos, heads, top_k, chunks, parts, outs, out, out_q8, r0);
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
    const bool h8 = heads <= 8, tiled = heads > kSdsaHeadTile;   // more heads than a tile: a block a tile of them
    Part* parts = static_cast<Part*>(scratch);
    float* outs = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch) +
                                           (((size_t) slice * chunks * part_heads(heads) * sizeof(Part) + 255) & ~(size_t) 255));
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t cs = kv_stride(c);
    for (int r0 = 0; r0 < rows; r0 += slice) {
        const int n = std::min(slice, rows - r0);
        const dim3 agrid((unsigned) chunks, (unsigned) n, tiled ? (unsigned) head_tiles(heads, kSdsaHeadTile) : 1u);
        const auto attend = [&](auto kernel) {
            bk::launch_pdl(kernel, agrid, dim3(kAttnThreads), 0, st, q, ld_q, pos, sel, heads, top_k, scale, c.kv, row_kv, cs,
                           chunks, parts, outs, r0);
        };
        switch (c.fmt) {
            case KvFmt::Fp8:
                if (h8) attend(attend_kernel<KvFmt::Fp8, 8>);
                else if (tiled) attend(attend_kernel<KvFmt::Fp8, kSdsaHeadTile, true>);
                else attend(attend_kernel<KvFmt::Fp8, kSdsaHeadTile>);
                break;
            case KvFmt::Int8:
                if (h8) attend(attend_kernel<KvFmt::Int8, 8>);
                else if (tiled) attend(attend_kernel<KvFmt::Int8, kSdsaHeadTile, true>);
                else attend(attend_kernel<KvFmt::Int8, kSdsaHeadTile>);
                break;
            case KvFmt::Bf16:
                if (h8) attend(attend_kernel<KvFmt::Bf16, 8>);
                else if (tiled) attend(attend_kernel<KvFmt::Bf16, kSdsaHeadTile, true>);
                else attend(attend_kernel<KvFmt::Bf16, kSdsaHeadTile>);
                break;
        }
        const dim3 mgrid((unsigned) heads, (unsigned) n);
        bk::launch_pdl(tiled ? merge_kernel<Q8, true> : merge_kernel<Q8, false>, mgrid, dim3(kAttnThreads), 0, st, pos, heads,
                       top_k, chunks, parts, outs, out, out_q8, r0);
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
                 void* stream) {
    if (rows <= 0) return;
    if (heads > kIdxMaxHeads) throw std::runtime_error("mistral5 idx_prepare: too many indexer heads");
    bk::launch_pdl(idx_prepare_kernel, dim3(rows), dim3(32 * (heads + 1)), 0, (cudaStream_t) stream, q, kw, ld_kw, k_norm,
                   k_bias, eps, pos, heads, head_scale, c.idx, idx_stride(c), qf, qw);
    check("idx_prepare");
}

// The multiprocessors of the current device, which size a wide score launch.
static int score_sm_count() {
    static std::atomic<int> cached[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 64;
    int n = cached[dev].load(std::memory_order_relaxed);
    if (n <= 0) {
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n <= 0) return 64;
        cached[dev].store(n, std::memory_order_relaxed);
    }
    return n;
}

#include "sdsa_panels.cuh"

void idx_panels(const SdsaCache& c, int count, const float* qf, int rows, uint32_t* keys, float* queries, void* stream) {
    if (count <= 0 || rows < 32) return;
    if (rows % 32 != 0) throw std::runtime_error("mistral5 idx_panels: rows must be a multiple of 32");
    if (((uintptr_t) keys & 15u) != 0 || ((uintptr_t) queries & 15u) != 0 || ((uintptr_t) qf & 15u) != 0)
        throw std::runtime_error("mistral5 idx_panels: buffers must be 16-byte aligned");
    const cudaStream_t st = (cudaStream_t) stream;
    bk::launch_pdl(idx_key_panels_kernel, dim3((unsigned) ((count + kKeyPanel - 1) / kKeyPanel)), dim3(256), 0, st,
                   c.idx, idx_stride(c), keys, count);
    bk::launch_pdl(idx_query_panels_kernel, dim3((unsigned) (rows / 32)), dim3(256), 0, st,
                   reinterpret_cast<const float4*>(qf), reinterpret_cast<uint4*>(queries));
    check("idx_panels");
}

void idx_panel_scores(const float* queries, const float* qw, const int32_t* pos, int rows, int top_k,
                      const uint32_t* keys, int live, float* scores, int64_t ld, void* stream) {
    if (rows <= 0 || live <= top_k) return;
    if (rows % 32 != 0) throw std::runtime_error("mistral5 idx_panel_scores: rows must be a multiple of 32");
    const dim3 grid((unsigned) ((live + kKeyPanel - 1) / kKeyPanel), (unsigned) (rows / 32));
    const bool cs = (uint64_t) rows * (uint64_t) ld * sizeof(float) > (32ull << 20);
    bk::launch_pdl(cs ? idx_panel_scores_kernel<true> : idx_panel_scores_kernel<false>, grid, dim3(256), 0,
                   (cudaStream_t) stream, reinterpret_cast<const uint4*>(queries), qw, pos, top_k, keys, scores, ld, PanelScreen{});
    check("idx_panel_scores");
}

void idx_scores(const float* qf, const float* qw, const int32_t* pos, int rows, int heads, int top_k, const SdsaCache& c,
                int64_t max_keys, float* scores, int64_t ld, void* stream) {
    if (rows <= 0 || max_keys <= top_k) return;
    if (heads != 4 && heads != 8) throw std::runtime_error("mistral5 idx_scores: the indexer has 4 or 8 heads");
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t cs = idx_stride(c);
    if (rows <= 8) {
        const int dec_rows = 16 / heads;
        const dim3 grid((unsigned) ((max_keys + kDecScoreKeys - 1) / kDecScoreKeys), (unsigned) ((rows + dec_rows - 1) / dec_rows));
        bk::launch_pdl(heads == 4 ? idx_scores_decode_kernel<4> : idx_scores_decode_kernel<8>, grid, dim3(kDecScoreWarps * 32), 0,
                       st, qf, qw, pos, rows, top_k, c.idx, cs, scores, ld);
    } else {
        // A block runs several tiles of one group of rows (its queries are converted once, and the next tile's keys come in under
        // the MMAs of this one), but a launch with few tiles still gets a block each, up to two a multiprocessor.
        const int64_t tiles = (max_keys + kScoreKeys - 1) / kScoreKeys, groups = (rows + kScoreRows - 1) / kScoreRows;
        const int64_t workers = std::max<int64_t>((tiles + kScoreTilesPerBlock - 1) / kScoreTilesPerBlock,
                                                  (2 * score_sm_count() + groups - 1) / groups);
        const dim3 grid((unsigned) std::min(tiles, workers), (unsigned) groups);
        const bool stream = (uint64_t) rows * (uint64_t) ld * sizeof(float) > (32ull << 20);   // more scores than L2 keeps
        const auto kernel = heads == 4 ? (stream ? idx_scores_kernel<4, true> : idx_scores_kernel<4, false>)
                                       : (stream ? idx_scores_kernel<8, true> : idx_scores_kernel<8, false>);
        bk::launch_pdl(kernel, grid, dim3(kScoreWarps * 32), 0, st, qf, qw, pos, rows, top_k, c.idx, cs, scores, ld);
    }
    check("idx_scores");
}

namespace {
// Each row's cut from its group's sample: idx_screen_cut for 32 rows at a time, one group's first row at r & ~31.
__global__ void __launch_bounds__(kTopThreads) idx_screen_cut_groups(const float* samples, const int32_t* pos, TopCut* cuts,
                                                                     uint32_t* counts) {
    bk::pdl_wait();
    const int r = blockIdx.x, g0 = r & ~31;
    screen_cut_stage(r - g0, samples + (size_t) g0 * kSampleKeys, pos[g0 + 31] + 1, cuts + g0, counts + (size_t) g0 * kStripes);
}
}  // namespace

size_t idx_screen_bytes(int rows) {
    return (size_t) rows * (kSampleKeys * sizeof(float) + sizeof(TopCut) + kStripes * sizeof(uint32_t) +
                            (size_t) kStripes * kTopThreads * sizeof(uint64_t));
}

bool idx_select_screened(const float* qf, const float* qw, const int32_t* pos, int rows, int heads, int top_k,
                         const SdsaCache& c, int64_t max_keys, int64_t first_keys, float* scores, int64_t ld, int32_t* sel,
                         void* topk_scratch, void* stream) {
    if (rows <= 0 || rows % 32 != 0 || (heads != 4 && heads != 8) || top_k != kPanelTop || ld < max_keys ||
        first_keys < 2 * kSampleKeys ||
        max_keys > (1 << 20) ||
        idx_screen_bytes(rows) + (size_t) rows * sizeof(int32_t) > (size_t) rows * (size_t) ld * sizeof(float) ||
        ((uintptr_t) scores & 15u) != 0)
        return false;
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t cs = idx_stride(c);
    auto* cuts = reinterpret_cast<TopCut*>(scores + (size_t) rows * kSampleKeys);
    auto* counts = reinterpret_cast<uint32_t*>(cuts + rows);
    auto* kept = reinterpret_cast<uint64_t*>(counts + (size_t) rows * kStripes);
    // The rows to select again take the scores' last `rows` words, which a half's full selection leaves alone.
    auto* retry = reinterpret_cast<int32_t*>(scores + (size_t) rows * (size_t) ld) - rows;
    const PanelScreen buffers{cuts, counts, kept};
    const int groups = rows / kScoreRows;
    // The filter takes idx_scores' grid: a block a run of tiles, two blocks a multiprocessor when tiles are few.
    const int64_t tiles = (max_keys + kScoreKeys - 1) / kScoreKeys;
    const int64_t workers = std::max<int64_t>((tiles + kScoreTilesPerBlock - 1) / kScoreTilesPerBlock,
                                              (2 * score_sm_count() + groups - 1) / groups);
    const auto sample = heads == 4 ? idx_screen_scores_kernel<4, PanelMode::Sample> : idx_screen_scores_kernel<8, PanelMode::Sample>;
    const auto filter = heads == 4 ? idx_screen_scores_kernel<4, PanelMode::Filter> : idx_screen_scores_kernel<8, PanelMode::Filter>;
    bk::launch_pdl(sample, dim3(kSampleKeys / kScoreKeys, groups), dim3(kScoreWarps * 32), 0, st, qf, qw, pos, rows, top_k,
                   c.idx, cs, scores, (int64_t) kSampleKeys, buffers);
    bk::launch_pdl(idx_screen_cut_groups, dim3(rows), dim3(kTopThreads), 0, st, scores, pos, cuts, counts);
    bk::launch_pdl(filter, dim3((unsigned) std::min(tiles, workers), groups), dim3(kScoreWarps * 32), 0, st, qf, qw, pos,
                   rows, top_k, c.idx, cs, scores, ld, buffers);
    bk::launch_pdl(idx_finish_screen, dim3(rows), dim3(kTopThreads), 0, st, kept, counts, pos, retry, sel);
    check("idx_select_screened");
    // Both stages skip a row at position -1, keeping its screened selection. Each half's scores take rows / 2 * ld words.
    for (int r0 = 0; r0 < rows; r0 += rows / 2) {
        const int n = rows / 2;
        idx_scores(qf + (size_t) r0 * heads * kIdxDim, qw + (size_t) r0 * heads, retry + r0, n, heads, top_k, c, max_keys,
                   scores, ld, stream);
        idx_topk(scores, ld, retry + r0, n, top_k, max_keys, sel + (size_t) r0 * top_k, topk_scratch, stream);
    }
    return true;
}

size_t idx_topk_scratch_bytes(int rows, int top_k, int64_t max_keys) {
    if (max_keys < kTopChunkMinKeys) return 0;
    const int sms = multiprocessors(nullptr);
    // fewer rows, or a shorter row, may be split under this sizing: the most blocks a shared cutoff runs
    const int64_t cut_blocks = std::min<int64_t>(2 * (int64_t) sms, (int64_t) rows * std::min<int64_t>((max_keys + kTopChunkKeys - 1) / kTopChunkKeys, kTopMaxChunks));
    const size_t cut = top_k <= kTopChunkKeys ? cut_scratch_bytes((int) cut_blocks, top_k) : 0;
    const int64_t min_chunk = std::max<int64_t>(kTopChunkKeys, top_k);
    const int64_t by_keys = std::min<int64_t>((max_keys + min_chunk - 1) / min_chunk, kTopMaxChunks);
    if (by_keys < 2) return cut;   // any row count: a batch's segments, fewer rows each, split under its sizing
    const int64_t blocks = std::min<int64_t>(sms, (int64_t) rows * by_keys);
    // the candidates, then (when the merge takes two levels) the lists of at most a quarter as many groups of chunks
    const int64_t group_lists = (blocks + 3) / 4;
    return std::max(cut, (size_t) (blocks + group_lists) * (top_k * sizeof(uint64_t) + sizeof(int)) + 512);
}

// Whether the current device lets the two sweep select have its shared memory, in its kernel and in the chunk kernel that uses
// it (set once a device).
static bool two_sweep_select_fits() {
    static std::atomic<int> state[64];   // 0 not asked yet, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int s = state[dev].load(std::memory_order_relaxed);
    if (s == 0) {
        int optin = 0;
        cudaFuncAttributes fa{};
        const bool ok = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
                        cudaFuncGetAttributes(&fa, idx_topk_two_sweep_kernel) == cudaSuccess &&
                        fa.sharedSizeBytes + kTwoSweepSmem <= (size_t) optin &&
                        cudaFuncSetAttribute(idx_topk_two_sweep_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             (int) kTwoSweepSmem) == cudaSuccess &&
                        cudaFuncGetAttributes(&fa, idx_topk_chunk_kernel<true>) == cudaSuccess &&
                        fa.sharedSizeBytes + kTwoSweepSmem <= (size_t) optin &&
                        cudaFuncSetAttribute(idx_topk_chunk_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             (int) kTwoSweepSmem) == cudaSuccess;
        s = ok ? 1 : 2;
        state[dev].store(s, std::memory_order_relaxed);
    }
    return s == 1;
}

void idx_topk(const float* scores, int64_t ld, const int32_t* pos, int rows, int top_k, int64_t max_keys, int32_t* sel,
              void* scratch, void* stream) {
    if (rows <= 0 || max_keys <= top_k) return;
    const cudaStream_t st = (cudaStream_t) stream;
    if (const int cut = scratch ? cut_chunks(rows, top_k, max_keys, multiprocessors(st)) : 0; cut > 0) {
        launch_row_cut(scores, ld, pos, rows, top_k, cut, sel, scratch, st);
        check("idx_topk");
        return;
    }
    const int chunks = top_chunks(rows, top_k, max_keys, st);
    const int chunk = chunks >= 2 ? (int) ((((max_keys + chunks - 1) / chunks) + 1023) / 1024 * 1024) : 0;
    if (chunks < 2 || !scratch || chunk < top_k) {
        if (max_keys <= 8192) {
            bk::launch_pdl(idx_topk_reg8k_kernel, dim3(rows), dim3(kTopThreads), 0, st, scores, ld, pos, top_k, sel);
        } else if (rows >= 16 && max_keys >= kSampMinKeys && top_k <= kSampMaxTake && samp_select_fits(idx_topk_sampled_kernel)) {
            bk::launch_pdl(idx_topk_sampled_kernel, dim3(rows), dim3(kSampThreads), kSampSmemBytes, st, scores, ld, pos, top_k, sel);
        } else if (two_sweep_select_fits()) {
            bk::launch_pdl(idx_topk_two_sweep_kernel, dim3(rows), dim3(kTopThreads), kTwoSweepSmem, st, scores, ld, pos, top_k, sel);
        } else {
            bk::launch_pdl(idx_topk_kernel, dim3(rows), dim3(kTopThreads), 0, st, scores, ld, pos, top_k, sel);
        }
    } else {
        auto* cand = static_cast<uint64_t*>(scratch);
        auto* count = reinterpret_cast<int*>(static_cast<uint8_t*>(scratch) + (size_t) rows * chunks * top_k * sizeof(uint64_t));
        const dim3 cgrid((unsigned) chunks, (unsigned) rows);
        if (two_sweep_select_fits()) {
            bk::launch_pdl(idx_topk_chunk_kernel<true>, cgrid, dim3(kTopThreads), kTwoSweepSmem, st, scores, ld, pos, top_k,
                           chunk, chunks, cand, count);
        } else {
            bk::launch_pdl(idx_topk_chunk_kernel<false>, cgrid, dim3(kTopThreads), 0, st, scores, ld, pos, top_k, chunk,
                           chunks, cand, count);
        }
        if (chunks > kTopMergeFan) {
            const int groups = (chunks + kTopMergeFan - 1) / kTopMergeFan;
            const size_t listed = ((size_t) rows * chunks * (top_k * sizeof(uint64_t) + sizeof(int)) + 255) & ~(size_t) 255;
            auto* gcand = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(scratch) + listed);
            auto* gcount = reinterpret_cast<int*>(gcand + (size_t) rows * groups * top_k);
            bk::launch_pdl(idx_topk_group_kernel, dim3((unsigned) groups, (unsigned) rows), dim3(kTopThreads), 0, st, pos,
                           top_k, chunk, chunks, groups, (const uint64_t*) cand, (const int*) count, gcand, gcount);
            bk::launch_pdl(idx_topk_merge_groups_kernel, dim3(rows), dim3(kTopThreads), 0, st, pos, top_k, chunk, groups,
                           (const uint64_t*) gcand, (const int*) gcount, sel);
        } else {
            bk::launch_pdl(idx_topk_merge_kernel, dim3(rows), dim3(kTopThreads), 0, st, pos, top_k, chunk, chunks,
                           (const uint64_t*) cand, (const int*) count, sel);
        }
    }
    check("idx_topk");
}

size_t attn_scratch_bytes(int rows, int heads, int top_k, int64_t max_keys) {
    const size_t slice = (size_t) std::min(rows, kAttnSlice);
    const size_t chunks = (size_t) attn_chunks(top_k, max_keys);
    return slice * chunks * part_heads(heads) * (sizeof(Part) + kSdsaHeadDim * sizeof(float)) + 256;
}

int sdsa_pass_rows(int limit, void* stream, int heads, KvFmt fmt, bool decouple_scores) {
    // A block per row and tile of heads. A few blocks in a last wave can cost nearly a full wave.
    // Move them into the next pass when they share the last indexer tile (or always when the attend loop is decoupled).
    const int bsm = fmt == KvFmt::Bf16 ? kRowBlocksPerSm : (heads <= 8 ? 4 : 3);
    const int wave = std::max(1, bsm * multiprocessors((cudaStream_t) stream) / head_tiles(heads, kSdsaHeadTile));
    const int full = limit / wave * wave;
    if (!full) return limit;
    if (decouple_scores) return full;
    return (full - 1) / kScoreRows == (limit - 1) / kScoreRows ? full : limit;
}

void sdsa_attend_rows(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                      float scale, const SdsaCache& c, float* out, void* stream) {
    if (rows <= 0) return;
    if (heads > kSdsaMaxHeads) throw std::runtime_error("mistral5 sdsa_attend_rows: too many heads");
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t cs = kv_stride(c);
    const bool h8 = heads <= 8, tiled = heads > kSdsaHeadTile;   // more heads than a tile: a block a row and tile
    switch (c.fmt) {
        case KvFmt::Fp8:
            if (h8) launch_attend_rows_tc<KvFmt::Fp8, 8>(q, ld_q, pos, sel, rows, heads, top_k, scale, c.kv, cs, out, st);
            else if (tiled)
                launch_attend_rows_tc<KvFmt::Fp8, kSdsaHeadTile, true>(q, ld_q, pos, sel, rows, heads, top_k, scale, c.kv, cs, out, st);
            else launch_attend_rows_tc<KvFmt::Fp8, kSdsaHeadTile>(q, ld_q, pos, sel, rows, heads, top_k, scale, c.kv, cs, out, st);
            break;
        case KvFmt::Int8:
            if (h8) launch_attend_rows_tc<KvFmt::Int8, 8>(q, ld_q, pos, sel, rows, heads, top_k, scale, c.kv, cs, out, st);
            else if (tiled)
                launch_attend_rows_tc<KvFmt::Int8, kSdsaHeadTile, true>(q, ld_q, pos, sel, rows, heads, top_k, scale, c.kv, cs, out, st);
            else launch_attend_rows_tc<KvFmt::Int8, kSdsaHeadTile>(q, ld_q, pos, sel, rows, heads, top_k, scale, c.kv, cs, out, st);
            break;
        case KvFmt::Bf16:
            if (h8)
                attend_rows_kernel<KvFmt::Bf16, 8><<<(unsigned) rows, kAttnThreads, 0, st>>>(q, ld_q, pos, sel, heads,
                                                                                             top_k, scale, c.kv, cs, out, 0);
            else if (tiled)
                attend_rows_kernel<KvFmt::Bf16, kSdsaHeadTile, true>
                    <<<dim3((unsigned) rows, (unsigned) head_tiles(heads, kSdsaHeadTile)), kAttnThreads, 0, st>>>(
                        q, ld_q, pos, sel, heads, top_k, scale, c.kv, cs, out, 0);
            else
                attend_rows_kernel<KvFmt::Bf16, kSdsaHeadTile><<<(unsigned) rows, kAttnThreads, 0, st>>>(
                    q, ld_q, pos, sel, heads, top_k, scale, c.kv, cs, out, 0);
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
