// src/models/mistral5/kernels/ops.cu - the wide residual, the glue between the products and the gated DeltaProduct
// (basalt/models/mistral5/kernels.hpp). A block per row (or per row and head), its sums in a fixed order, so a row's bits
// do not depend on the rows beside it.
#include "basalt/models/mistral5/kernels.hpp"

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/kernels/doorbell.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/prefill/mxfp8_scale.cuh"
#include "basalt/throw.hpp"
#include <cuda_pipeline.h>
#include "bf16_split.cuh"
#include "q8_1_put.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>


namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;

constexpr int kThreads = 256;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("mistral5 %s: %s", what, cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// The block's sum of v (every thread gets it), in a fixed order.
__device__ float block_sum(float v) {
    __shared__ float part[kThreads / 32];
    __shared__ float total;
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < kThreads / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

__device__ __forceinline__ float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// The table may sit in host memory (a read there is one round trip over the bus), so a thread issues all its row's loads
// before its first store, kUnroll values at a time.
__global__ void __launch_bounds__(kThreads) embed_streams_kernel(const uint16_t* __restrict__ table, const int32_t* __restrict__ tokens,
                                                                  int width, int copies, float* __restrict__ out) {
    constexpr int kUnroll = 12;
    const int r = blockIdx.x;
    const uint16_t* row = table + (size_t) tokens[r] * width;
    float* o = out + (size_t) r * copies * width;
    for (int base = 0; base < width; base += kThreads * kUnroll) {
        uint16_t b[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int i = base + u * kThreads + threadIdx.x;
            b[u] = i < width ? row[i] : (uint16_t) 0;
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int i = base + u * kThreads + threadIdx.x;
            if (i < width) {
                const float v = __uint_as_float((uint32_t) b[u] << 16);
                for (int s = 0; s < copies; ++s) o[(size_t) s * width + i] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(kThreads) replicate_kernel(const float* __restrict__ x, int width, float* __restrict__ out) {
    const int r = blockIdx.x;
    float* o = out + (size_t) r * kStreams * width;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        const float v = x[(size_t) r * width + i];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) o[(size_t) s * width + i] = v;
    }
}

__global__ void relu2_kernel(const float* __restrict__ x, float* __restrict__ y, int64_t n, float cap) {
    bk::pdl_wait();
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float v = fmaxf(cap * tanhf(x[i] / cap), 0.0f);
        y[i] = v * v;
    }
}

constexpr int kMaxSlots = 16;   // latent_combine's slots a row at most

template <bool Full>
__global__ void __launch_bounds__(kThreads) latent_combine_kernel(const float* __restrict__ e, const float* __restrict__ w,
                                                                   int k, int width, const float* __restrict__ norm,
                                                                   float eps, float* __restrict__ out) {
    bk::pdl_wait();
    // Ten experts at width 768 fill three columns per thread. Keep their weighted sums
    // through the norm reduction, in the same column and slot order for every row count.
    if constexpr (Full) k = 10, width = 3 * kThreads;
    const int count = Full ? 3 : (width + kThreads - 1 - (int) threadIdx.x) / kThreads;
    float saved[3];
    const int r = blockIdx.x;
    float* o = out + (size_t) r * width;
    // the slots' loads unrolled (k <= kMaxSlots), so they are in flight together; the sum keeps its slot order
    float wj[kMaxSlots];
#pragma unroll
    for (int j = 0; j < kMaxSlots; ++j) wj[j] = j < k ? w[(size_t) r * k + j] : 0.f;
    float ss = 0.f;
    for (int c = 0; c < count; ++c) {
        const int i = threadIdx.x + c * kThreads;
        float ev[kMaxSlots];
#pragma unroll
        for (int j = 0; j < kMaxSlots; ++j) ev[j] = j < k ? e[((size_t) r * k + j) * width + i] : 0.f;
        float v = 0.f;
#pragma unroll
        for (int j = 0; j < kMaxSlots; ++j)
            if (j < k) v += wj[j] * ev[j];
        if constexpr (Full) saved[c] = v;
        else o[i] = v;
        ss += v * v;
    }
    const float inv = 1.0f / sqrtf(block_sum(ss) / (float) width + eps);
    for (int c = 0; c < count; ++c) {
        const int i = threadIdx.x + c * kThreads;
        o[i] = (Full ? saved[c] : o[i]) * inv * norm[i];
    }
}

// A vector owns four adjacent features throughout the ten-slot sum. Only the sums
// cross shared memory, so the RMS still sees the same three features per thread.
__device__ __forceinline__ void mapped_sums4(int r, int t, unsigned mask, const float* local,
                                              const float* mapped, const float* weights, float (&v)[3]) {
    constexpr int k = 10, width = 3 * kThreads;
    __shared__ __align__(16) float sums[width];
    if (t < width / 4) {
        float4 x[k];
#pragma unroll
        for (int j = 0; j < k; ++j) {
            const int i = (r * k + j) * width + 4 * t;
            x[j] = (mask & (1u << j)) ? __ldcv(reinterpret_cast<const float4*>(mapped + i))
                                      : *reinterpret_cast<const float4*>(local + i);
        }
        float4 s = {};
#pragma unroll
        for (int j = 0; j < k; ++j) {
            const float w = weights[r * k + j];
            s.x += w * x[j].x;
            s.y += w * x[j].y;
            s.z += w * x[j].z;
            s.w += w * x[j].w;
        }
        reinterpret_cast<float4*>(sums)[t] = s;
    }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < 3; ++c) v[c] = sums[t + c * kThreads];
}

// Mapped peers and the CPU finish under one ticket. A row with only local experts can proceed immediately.
// Keep the slot order and reduction tree of latent_combine_kernel<true>, including the order of the three columns.
template <bool Vector>
__device__ __forceinline__ void combine_mapped(int r, int t, const float* local, const float* mapped,
                                               const int32_t* ids, const unsigned long long* tab, MoeBell* bell,
                                               const uint32_t* seq, const float* weights, const float* norm,
                                               float eps, float* out) {
    constexpr int k = 10, width = 3 * kThreads;
    unsigned remote = 0;
    if (t < 32) {
        const int e = t < k ? ids[r * k + t] : -1;
        remote = __ballot_sync(0xffffffffu, e >= 0 && !tab[e]);
    }
    __shared__ unsigned mask;
    if (!t) {
        const bool ready = !remote || bk::doorbell_spin(&bell->done, *seq, &bell->abort, 8);
        mask = ready ? remote : 0;
    }
    __syncthreads();
    float v[3] = {};
    if (Vector && mask) {
        mapped_sums4(r, t, mask, local, mapped, weights, v);
    } else {
#pragma unroll
        for (int j = 0; j < k; ++j) {
            const int p = r * k + j;
            const float w = weights[p];
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const int i = p * width + t + c * kThreads;
                v[c] += w * ((mask & (1u << j)) ? __ldcv(mapped + i) : local[i]);
            }
        }
    }
    float ss = 0.f;
#pragma unroll
    for (int c = 0; c < 3; ++c) ss += v[c] * v[c];
    const float inv = 1.f / sqrtf(block_sum(ss) / width + eps);
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const int i = t + c * kThreads;
        out[r * width + i] = v[c] * inv * norm[i];
    }
}

template <bool Vector>
__global__ void __launch_bounds__(kThreads) latent_merge_mapped_kernel(
    const float* local, const float* mapped, const int32_t* ids, const unsigned long long* tab,
    MoeBell* bell, const uint32_t* seq, const float* weights, const float* norm, float eps, float* out,
    int rows, const char* warm, size_t bytes) {
    if (blockIdx.x >= rows) {
        const int t = threadIdx.x;
        const int e = t < rows * 10 ? ids[t] : -1;
        if (!__syncthreads_or(e >= 0 && !tab[e])) return;
        for (size_t line = (blockIdx.x - rows) * kThreads + t; line < bytes / 128; line += 64 * kThreads)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(warm + line * 128));
        return;
    }
    combine_mapped<Vector>(blockIdx.x, threadIdx.x, local, mapped, ids, tab, bell, seq, weights, norm, eps, out);
}

// Two disjoint halves of a single MTP input. Keep the 256-thread
// RMS tree, issuing the 12 loads before the dependent arithmetic.
__global__ void __launch_bounds__(kThreads) mtp_halves(const uint16_t* table, const int32_t* token,
                                                      const float* h, const float* we, const float* wh,
                                                      float eps, float* out) {
    constexpr int width = 3072;
    static_assert(width == 12 * kThreads);
    const bool hidden = blockIdx.x != 0;
    const auto* row = hidden ? nullptr : table + (size_t) *token * width;
    const float* w = hidden ? wh : we;
    float x[12], scale[12];
#pragma unroll
    for (int j = 0; j < 12; ++j) {
        const int i = threadIdx.x + kThreads * j;
        scale[j] = w[i];
        x[j] = hidden ? h[i] : __uint_as_float((uint32_t) row[i] << 16);
    }
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 12; ++j) ss += x[j] * x[j];
    const float inv = 1.f / sqrtf(block_sum(ss) / (float) width + eps);
#pragma unroll
    for (int j = 0; j < 12; ++j)
        out[blockIdx.x * width + threadIdx.x + kThreads * j] = x[j] * inv * scale[j];
}

__global__ void __launch_bounds__(kThreads) mtp_concat_kernel(const float* __restrict__ e, const float* __restrict__ h,
                                                               const float* __restrict__ we, const float* __restrict__ wh,
                                                               float eps, int width, float* __restrict__ out) {
    const int r = blockIdx.x;
    const float* er = e + (size_t) r * width;
    const float* hr = h + (size_t) r * width;
    float se = 0.f, sh = 0.f;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        se += er[i] * er[i];
        sh += hr[i] * hr[i];
    }
    const float ie = 1.0f / sqrtf(block_sum(se) / (float) width + eps);
    const float ih = 1.0f / sqrtf(block_sum(sh) / (float) width + eps);
    float* o = out + (size_t) r * 2 * width;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        o[i] = er[i] * ie * we[i];
        o[width + i] = hr[i] * ih * wh[i];
    }
}

// ---- the DeltaProduct

__global__ void gdp_conv_kernel(const float* __restrict__ proj, int64_t ld, const float* __restrict__ w,
                                const float* __restrict__ state, int rows, int cols, int taps, float* __restrict__ out,
                                float* __restrict__ in_copy) {
    bk::pdl_wait();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= cols) return;
    float acc = 0.f;
    for (int j = 0; j < taps; ++j) {
        const int t = r - (taps - 1) + j;   // the input j taps back
        const float x = t >= 0 ? proj[(size_t) t * ld + c] : state[(size_t) (taps - 1 + t) * cols + c];
        acc += w[(size_t) c * taps + j] * x;
        if (in_copy && j == taps - 1) in_copy[(size_t) r * cols + c] = x;
    }
    out[(size_t) r * cols + c] = acc / (1.0f + expf(-acc));
}

// Thread per (channel, layer): the layer's last taps - 1 inputs after `rows` more rows (before the call: the state's).
__global__ void gdp_conv_commit_kernel(const float* __restrict__ in, int64_t ld, int64_t in_stride, float* __restrict__ state,
                                       int64_t state_stride, int rows, int cols, int taps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    const float* src = in + (size_t) blockIdx.y * in_stride;
    float* st = state + (size_t) blockIdx.y * state_stride;
    float keep[8];
    const int n = taps - 1;
    for (int i = 0; i < n; ++i) {   // the inputs at rows - n + i (before the call: the state's)
        const int t = rows - n + i;
        keep[i] = t >= 0 ? src[(size_t) t * ld + c] : st[(size_t) (n + t) * cols + c];
    }
    for (int i = 0; i < n; ++i) st[(size_t) i * cols + c] = keep[i];
}

// A row's DeltaProduct inputs made ready for the scan, in place: each head's q and each step's k L2-normed (a warp a
// vector, 4 values a lane, the reduction order the scan's own norms had), the decay input to the decay and the step
// inputs to their betas.
constexpr int kPrepThreads = 256;
__global__ void __launch_bounds__(kPrepThreads) gdp_prep_kernel(float* __restrict__ conv, float* __restrict__ ab, int64_t ld_ab,
                                                                const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                                                int heads, int n) {
    bk::pdl_wait();
    const int r = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int qc = heads * kGdpK, kc = heads * n * kGdpK, cols = qc + kc + heads * n * kGdpV;
    float* cr = conv + (size_t) r * cols;
    for (int vec = warp; vec < heads * (1 + n); vec += kPrepThreads / 32) {   // q of each head, then k of each (head, step)
        float* x = cr + (size_t) vec * kGdpK;
        float v[4], ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = x[lane + 32 * i];
            ss += v[i] * v[i];
        }
        const float inv = 1.0f / sqrtf(warp_sum(ss) + 1e-6f);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[lane + 32 * i] = v[i] * inv;
    }
    float* abr = ab + (size_t) r * ld_ab;
    for (int i = threadIdx.x; i < heads * (1 + n); i += kPrepThreads) {
        const float x = abr[i];
        abr[i] = i < heads ? expf(-expf(a_log[i]) * softplusf(x + dt_bias[i])) : 1.0f / (1.0f + expf(-x));
    }
}

// gdp_conv and gdp_prep of a window's rows in one launch: a block a 128-column vector of a row (its channels' convolution;
// a q or k vector then L2-normed by warp 0 in gdp_prep's lane order, so the bits are the two calls'), the row's last
// block its decay and betas.
// Row r of a window (proj, state, out, in_copy and ab its own; the raw decay inputs and betas at ab_in, prepared into
// ab): the block's vector `vec`.
constexpr int kMaxTaps = 9;   // gdp_conv's taps at most

// The block's channel's taps (vector `vec`, thread t its column): weights, read before pdl_wait.
__device__ __forceinline__ void conv_taps(const float* __restrict__ w, int cols, int taps, int vec, float (&wt)[kMaxTaps]) {
    const int c = vec * kGdpK + threadIdx.x;
#pragma unroll
    for (int j = 0; j < kMaxTaps; ++j) wt[j] = j < taps && c < cols ? w[(size_t) c * taps + j] : 0.f;
}

__device__ __forceinline__ void conv_prep_row(const float* __restrict__ proj, int64_t ld, const float (&wt)[kMaxTaps],
                                              float* state, int cols, int taps, float* __restrict__ out,
                                              float* __restrict__ in_copy, const float* ab_in, float* ab, int64_t ld_ab,
                                              const float* __restrict__ a_log, const float* __restrict__ dt_bias, int heads,
                                              int n, int r, int vec, float* v, float* keep = nullptr) {
    const int t = threadIdx.x;
    const int nvec = cols / kGdpK;
    if (vec == nvec) {   // the decay and the betas
        const float* abi = ab_in + (size_t) r * ld_ab;
        float* abr = ab + (size_t) r * ld_ab;
        for (int i = t; i < heads * (1 + n); i += kGdpK) {
            const float x = abi[i];
            abr[i] = i < heads ? expf(-expf(a_log[i]) * softplusf(x + dt_bias[i])) : 1.0f / (1.0f + expf(-x));
        }
        return;
    }
    const int c = vec * kGdpK + t;
    float acc = 0.f;
    for (int j = 0; j < taps; ++j) {
        const int tt = r - (taps - 1) + j;
        const float x = tt >= 0 ? proj[(size_t) tt * ld + c] : state[(size_t) (taps - 1 + tt) * cols + c];
        acc += wt[j] * x;
        if (in_copy && j == taps - 1) in_copy[(size_t) r * cols + c] = x;
    }
    float y = acc / (1.0f + expf(-acc));
    if (vec < heads * (1 + n)) {   // q of each head, then k of each (head, step): L2-normed
        v[t] = y;
        __syncthreads();
        if (t < 32) {
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) ss += v[t + 32 * i] * v[t + 32 * i];
            ss = warp_sum(ss);
            if (t == 0) v[0] = 1.0f / sqrtf(ss + 1e-6f);   // after every lane has read v
        }
        __syncthreads();
        y = y * v[0];
    }
    out[(size_t) r * cols + c] = y;
    if (keep && taps > 1) {   // a window of one row (r == 0) leaves the history as gdp_conv_commit does: shifted, then the row
        for (int i = 0; i + 2 < taps; ++i) keep[(size_t) i * cols + c] = keep[(size_t) (i + 1) * cols + c];
        keep[(size_t) (taps - 2) * cols + c] = proj[(size_t) r * ld + c];
    }
}

__global__ void __launch_bounds__(kGdpK) gdp_conv_prep_kernel(const float* __restrict__ proj, int64_t ld,
                                                              const float* __restrict__ w, float* state,
                                                              int cols, int taps, float* __restrict__ out,
                                                              float* __restrict__ in_copy, float* __restrict__ ab,
                                                              int64_t ld_ab, const float* __restrict__ a_log,
                                                              const float* __restrict__ dt_bias, int heads, int n) {
    float wt[kMaxTaps];
    conv_taps(w, cols, taps, blockIdx.x, wt);
    bk::pdl_wait();
    __shared__ float v[kGdpK];
    conv_prep_row(proj, ld, wt, state, cols, taps, out, in_copy, ab, ab, ld_ab, a_log, dt_bias, heads, n, blockIdx.y, blockIdx.x, v);
}

// Before the projection is overwritten, save each tile's incoming taps and advance the layer's state.
// Only tile zero reads or writes state. Every other tile reads the ends of the preceding projection rows.
__global__ void gdp_history_kernel(const float* __restrict__ proj, int64_t ld, float* __restrict__ state,
                                   float* __restrict__ history, int cols, int n, int rows) {
    bk::pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * cols) return;
    const int tile = blockIdx.y, r = (tile ? tile * GdpShape::kConvRows : rows) - n + i / cols;
    const float x = proj[(size_t) r * ld + i % cols];
    if (tile == 0) {
        history[i] = state[i];
        state[i] = x;
    } else {
        history[(size_t) tile * n * cols + i] = x;
    }
}

// Each block consumes a 128-column vector of one tile. Its taps slide in registers so an input
// can be overwritten as soon as the thread has loaded it. Norms use conv_prep_row's reduction order.
template <int TAPS>
__global__ void __launch_bounds__(kGdpK) gdp_conv_prep_rows_kernel(float* __restrict__ proj, int64_t ld, const float* __restrict__ w,
                                                                   const float* __restrict__ history, int cols,
                                                                   float* __restrict__ ab, int64_t ld_ab,
                                                                   const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                                                   int heads, int n, int rows) {
    bk::pdl_wait();
    __shared__ float v[kGdpK];
    __shared__ float inv_s;
    const int t = threadIdx.x, vec = blockIdx.x, nvec = cols / kGdpK;
    const int r0 = blockIdx.y * GdpShape::kConvRows, r1 = min(r0 + GdpShape::kConvRows, rows);
    if (vec == nvec) {   // the decays and the betas
        for (int r = r0; r < r1; ++r) {
            float* abr = ab + (size_t) r * ld_ab;
            for (int i = t; i < heads * (1 + n); i += kGdpK) {
                const float x = abr[i];
                abr[i] = i < heads ? expf(-expf(a_log[i]) * softplusf(x + dt_bias[i])) : 1.0f / (1.0f + expf(-x));
            }
        }
        return;
    }
    const int c = vec * kGdpK + t;
    float wt[TAPS], xs[TAPS];
#pragma unroll
    for (int j = 0; j < TAPS; ++j) wt[j] = w[(size_t) c * TAPS + j];
#pragma unroll
    for (int j = 0; j < TAPS - 1; ++j)
        xs[j] = history[((size_t) blockIdx.y * (TAPS - 1) + j) * cols + c];
    const bool norm = vec < heads * (1 + n);   // q of each head, then k of each (head, step): L2-normed
    for (int r = r0; r < r1; ++r) {
        xs[TAPS - 1] = proj[(size_t) r * ld + c];
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < TAPS; ++j) acc += wt[j] * xs[j];
#pragma unroll
        for (int j = 0; j < TAPS - 1; ++j) xs[j] = xs[j + 1];
        float y = acc / (1.0f + expf(-acc));
        if (norm) {
            v[t] = y;
            __syncthreads();
            if (t < 32) {
                float ss = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) ss += v[t + 32 * i] * v[t + 32 * i];
                ss = warp_sum(ss);
                if (t == 0) inv_s = 1.0f / sqrtf(ss + 1e-6f);
            }
            __syncthreads();
            y = y * inv_s;
        }
        proj[(size_t) r * ld + c] = y;
    }
}

__global__ void __launch_bounds__(kGdpK) gdp_conv_prep_rows4_kernel(float* __restrict__ proj, int64_t ld,
                                                                    const float* __restrict__ w,
                                                                    const float* __restrict__ history, int cols,
                                                                    float* __restrict__ ab, int64_t ld_ab,
                                                                    const float* __restrict__ a_log,
                                                                    const float* __restrict__ dt_bias, int heads, int n,
                                                                    int rows) {
    bk::pdl_wait();
    const int tid = threadIdx.x;
    const int nvec = cols / kGdpK;
    const int vec_blocks = (nvec + 3) >> 2;
    const int r0 = blockIdx.y * GdpShape::kConvRows, r1 = min(r0 + GdpShape::kConvRows, rows);
    if ((int) blockIdx.x == vec_blocks) {   // the decays and the betas
        for (int r = r0; r < r1; ++r) {
            float* abr = ab + (size_t) r * ld_ab;
            for (int i = tid; i < heads * (1 + n); i += kGdpK) {
                const float x = abr[i];
                abr[i] = i < heads ? expf(-expf(a_log[i]) * softplusf(x + dt_bias[i])) : 1.0f / (1.0f + expf(-x));
            }
        }
        return;
    }
    const int wl = tid >> 5, lane = tid & 31;
    const int vec = (int) blockIdx.x * 4 + wl;
    if (vec >= nvec) return;
    const int c0 = vec * kGdpK + lane;
    float4 wt[4];
    float xs[4][3];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = c0 + 32 * i;
        wt[i] = *reinterpret_cast<const float4*>(w + (size_t) c * 4);
#pragma unroll
        for (int j = 0; j < 3; ++j)
            xs[i][j] = history[((size_t) blockIdx.y * 3 + j) * cols + c];
    }
    const bool norm = vec < heads * (1 + n);
    for (int r = r0; r < r1; ++r) {
        float* pr = proj + (size_t) r * ld;
        float y[4];
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float cur = pr[c0 + 32 * i];
            float acc = 0.f;
            acc += wt[i].x * xs[i][0];
            acc += wt[i].y * xs[i][1];
            acc += wt[i].z * xs[i][2];
            acc += wt[i].w * cur;
            xs[i][0] = xs[i][1];
            xs[i][1] = xs[i][2];
            xs[i][2] = cur;
            const float yi = acc / (1.0f + expf(-acc));
            y[i] = yi;
            if (norm) ss += yi * yi;
        }
        if (norm) {
            ss = warp_sum(ss);
            const float inv_s = __shfl_sync(0xffffffffu, 1.0f / sqrtf(ss + 1e-6f), 0);
#pragma unroll
            for (int i = 0; i < 4; ++i) y[i] *= inv_s;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) pr[c0 + 32 * i] = y[i];
    }
}

#include "gdp_scan.cuh"
// A warp per (row, head): kGdpV values, 2 a lane.
template <bool MX>
__global__ void gdp_gate_norm_kernel(const float* __restrict__ x, const float* __restrict__ gate, int64_t ld,
                                     const float* __restrict__ w, float eps, int heads, float* __restrict__ y,
                                     void* __restrict__ codes) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y, h = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    float wn[2] = {0.f, 0.f};   // the norm's weights, read before the wait
    if (h < heads)
#pragma unroll
        for (int i = 0; i < 2; ++i) wn[i] = w[h * kGdpV + lane + 32 * i];
    bk::pdl_wait();
    if constexpr (!MX) bk::pdl_launch_dependents();   // a window's output projection may launch while the norm runs
    if (h >= heads) return;
    const float* xr = x + ((size_t) r * heads + h) * kGdpV;
    const float* gr = gate + (size_t) r * ld + (size_t) h * kGdpV;
    float t[2], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float g = gr[lane + 32 * i];
        t[i] = xr[lane + 32 * i] * (g / (1.0f + expf(-g)));
        ss += t[i] * t[i];
    }
    const float inv = 1.0f / sqrtf(warp_sum(ss) / (float) kGdpV + eps);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float v = t[i] * inv * wn[i];
        const size_t col = ((size_t) r * heads + h) * kGdpV + lane + 32 * i;
        if (y) y[col] = v;
        if constexpr (MX) prefill::mxfp8::put_block(v, codes, col, gridDim.y, heads * kGdpV);
        else q8_1_put(v, static_cast<Q81*>(codes), col);
    }
}

unsigned elems_grid(int64_t n) { return (unsigned) std::min<int64_t>((n + 255) / 256, 65535); }

}  // namespace

void embed_streams(const uint16_t* table, const int32_t* tokens, int rows, int width, float* streams, void* stream) {
    if (rows <= 0) return;
    embed_streams_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(table, tokens, width, kStreams, streams);
    check("embed_streams");
}

void mtp_embed_halves(const uint16_t* table, const int32_t* token, const float* h,
                      const float* we, const float* wh, float eps, float* out, void* stream) {
    mtp_halves<<<2, kThreads, 0, (cudaStream_t) stream>>>(table, token, h, we, wh, eps, out);
    check("mtp_embed_halves");
}

void embed_rows(const uint16_t* table, const int32_t* tokens, int rows, int width, float* out, void* stream) {
    if (rows <= 0) return;
    embed_streams_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(table, tokens, width, 1, out);
    check("embed_rows");
}

void replicate_streams(const float* x, int rows, int width, float* streams, void* stream) {
    if (rows <= 0) return;
    replicate_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(x, width, streams);
    check("replicate_streams");
}

void relu2(const float* x, float* y, int64_t n, float cap, void* stream) {
    if (n <= 0) return;
    bk::launch_pdl(relu2_kernel, dim3(elems_grid(n)), dim3(256), 0, (cudaStream_t) stream, x, y, n, cap);
    check("relu2");
}

void latent_merge_mapped(const float* local, const float* mapped, const int32_t* ids, const unsigned long long* tab,
                         MoeBell* bell, const uint32_t* seq, const float* weights, int rows, const float* norm,
                         float eps, float* out, void* stream, const void* warm, size_t bytes) {
    if (rows <= 0) return;
    // With a 768-float stride every slot preserves the base alignment.
    const bool packed = rows >= 2 && rows <= 4 && !(((uintptr_t) local | (uintptr_t) mapped) & 15u);
    auto kernel = packed ? latent_merge_mapped_kernel<true> : latent_merge_mapped_kernel<false>;
    kernel<<<rows + (warm && bytes ? 64 : 0), kThreads, 0, (cudaStream_t) stream>>>(
        local, mapped, ids, tab, bell, seq, weights, norm, eps, out, rows, static_cast<const char*>(warm), bytes);
    check("latent_merge_mapped");
}

void latent_combine(const float* e, const float* w, int rows, int k, int width, const float* norm, float eps, float* out,
                    void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots) basalt::throw_runtime("mistral5 latent_combine: more than 16 slots a row");
    auto kernel = k == 10 && width == 3 * kThreads ? latent_combine_kernel<true> : latent_combine_kernel<false>;
    bk::launch_pdl(kernel, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, e, w, k, width, norm, eps, out);
    check("latent_combine");
}

void bf16_split(const float* x, uint16_t* out, int64_t n, void* stream) {
    if (n <= 0) return;
    bf16_split_kernel<<<elems_grid(n), 256, 0, (cudaStream_t) stream>>>(x, out, n);
    check("bf16_split");
}

void bf16_lo(const float* x, uint16_t* hi_lo, int64_t n, void* stream) {
    if (n <= 0) return;
    bf16_lo_kernel<<<elems_grid(n), 256, 0, (cudaStream_t) stream>>>(x, hi_lo, n);
    check("bf16_lo");
}

void mtp_concat(const float* e, const float* h, const float* we, const float* wh, float eps, int rows, int width,
                float* out, void* stream) {
    if (rows <= 0) return;
    mtp_concat_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(e, h, we, wh, eps, width, out);
    check("mtp_concat");
}

void gdp_conv(const float* proj, int64_t ld, const float* w, const float* state, int rows, const GdpShape& s, float* out,
              float* in_copy, void* stream) {
    if (rows <= 0) return;
    if (s.conv < 2 || s.conv > 9) basalt::throw_runtime("mistral5 gdp_conv: 2 to 9 taps");
    const int cols = s.conv_cols();
    bk::launch_pdl(gdp_conv_kernel, dim3((unsigned) ((cols + 255) / 256), (unsigned) rows), dim3(256), 0,
        (cudaStream_t) stream, proj, ld, w, state, rows, cols, s.conv, out, in_copy);
    check("gdp_conv");
}

void gdp_conv_commit(const float* in, int64_t ld, int64_t in_stride, float* state, int layers, int rows, const GdpShape& s,
                     void* stream) {
    if (rows <= 0 || layers <= 0) return;
    const int cols = s.conv_cols();
    gdp_conv_commit_kernel<<<dim3((unsigned) ((cols + 255) / 256), (unsigned) layers), 256, 0, (cudaStream_t) stream>>>(
        in, ld, in_stride, state, (int64_t) (s.conv - 1) * cols, rows, cols, s.conv);
    check("gdp_conv_commit");
}

void gdp_conv_prep(const float* proj, int64_t ld, const float* w, const float* state, int rows, const GdpShape& s,
                   float* out, float* in_copy, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias,
                   void* stream) {
    if (rows <= 0) return;
    if (s.conv < 2 || s.conv > 9) basalt::throw_runtime("mistral5 gdp_conv_prep: 2 to 9 taps");
    const int cols = s.conv_cols();
    bk::launch_pdl(gdp_conv_prep_kernel, dim3((unsigned) (cols / kGdpK + 1), (unsigned) rows), dim3(kGdpK), 0,
                   (cudaStream_t) stream, proj, ld, w, const_cast<float*>(state), cols, s.conv, out, in_copy, ab, ld_ab, a_log, dt_bias,
                   s.heads, s.n);
    check("gdp_conv_prep");
}

void gdp_conv_prompt(float* proj, int64_t ld, const float* w, float* state, int rows, const GdpShape& s,
                     float* history, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias, void* stream) {
    const int cols = s.conv_cols(), n = s.conv - 1;
    if (n < 1 || n > 8 || rows < n || ld < cols) basalt::throw_runtime("mistral5 gdp_conv_prompt: taps, rows or stride");
    const auto st = (cudaStream_t) stream;
    const unsigned tiles = (unsigned) s.tiles(rows);
    bk::launch_pdl(gdp_history_kernel, dim3((unsigned) ((cols * n + 255) / 256), tiles), dim3(256), 0, st,
                   proj, ld, state, history, cols, n, rows);
    const dim3 grid((unsigned) (cols / kGdpK + 1), tiles);
    const auto go = [&](auto kernel) {
        bk::launch_pdl(kernel, grid, dim3(kGdpK), 0, st, proj, ld, w, history, cols, ab, ld_ab, a_log, dt_bias, s.heads, s.n, rows);
    };
    switch (s.conv) {
    case 2: go(gdp_conv_prep_rows_kernel<2>); break;
    case 3: go(gdp_conv_prep_rows_kernel<3>); break;
    case 4:
        if ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u) {
            const dim3 grid4((unsigned) (((cols / kGdpK) + 3) / 4 + 1), tiles);
            bk::launch_pdl(gdp_conv_prep_rows4_kernel, grid4, dim3(kGdpK), 0, st, proj, ld, w, history, cols, ab, ld_ab,
                           a_log, dt_bias, s.heads, s.n, rows);
        } else {
            go(gdp_conv_prep_rows_kernel<4>);
        }
        break;
    case 5: go(gdp_conv_prep_rows_kernel<5>); break;
    case 6: go(gdp_conv_prep_rows_kernel<6>); break;
    case 7: go(gdp_conv_prep_rows_kernel<7>); break;
    case 8: go(gdp_conv_prep_rows_kernel<8>); break;
    default: go(gdp_conv_prep_rows_kernel<9>); break;
    }
    check("gdp_conv_prompt");
}

void gdp_scan_segs(int64_t ld_ab, const GdpShape& s, float* out, const GdpSeg* segs, int nseg, const GdpOff& off, void* stream) {
    if (nseg <= 0) return;
    const int warps = s.heads * kGdpV;
    const dim3 grid((unsigned) ((warps + kScanWarps - 1) / kScanWarps), (unsigned) nseg);
    const cudaStream_t st = (cudaStream_t) stream;
    switch (s.n) {
    case 1: bk::launch_pdl(gdp_scan_segs_kernel<1>, grid, dim3(kScanWarps * 32), 0, st, ld_ab, s.heads, out, segs, off); break;
    case 2: bk::launch_pdl(gdp_scan_segs_kernel<2>, grid, dim3(kScanWarps * 32), 0, st, ld_ab, s.heads, out, segs, off); break;
    case 3: bk::launch_pdl(gdp_scan_segs_kernel<3>, grid, dim3(kScanWarps * 32), 0, st, ld_ab, s.heads, out, segs, off); break;
    case 4: bk::launch_pdl(gdp_scan_segs_kernel<4>, grid, dim3(kScanWarps * 32), 0, st, ld_ab, s.heads, out, segs, off); break;
    default: basalt::throw_runtime("mistral5 gdp_scan: 1 to 4 Householder steps");
    }
    check("gdp_scan_segs");
}

void gdp_prep(float* conv, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias, int rows, const GdpShape& s,
              void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(gdp_prep_kernel, dim3(rows), dim3(kPrepThreads), 0, (cudaStream_t) stream, conv, ab, ld_ab, a_log,
        dt_bias, s.heads, s.n);
    check("gdp_prep");
}

void gdp_scan(const float* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out, int rows,
              const GdpShape& s, float* out, void* stream) {
    if (rows <= 0) return;
    const int warps = s.heads * kGdpV;
    const dim3 grid((unsigned) ((warps + kScanWarps - 1) / kScanWarps));
    const cudaStream_t st = (cudaStream_t) stream;
    switch (s.n) {
    case 1:
        bk::launch_pdl(gdp_scan_kernel<1>, grid, dim3(kScanWarps * 32), 0, st, conv, ab, ld_ab, state, state_out, rows,
                       s.heads, out);
        break;
    case 2:
        bk::launch_pdl(gdp_scan_kernel<2>, grid, dim3(kScanWarps * 32), 0, st, conv, ab, ld_ab, state, state_out, rows,
                       s.heads, out);
        break;
    case 3: {
        // A multi-row scan keeps two sets of inputs live. Four warps per
        // block give the scheduler smaller units for that longer recurrence.
        constexpr int W = 4;
        if (rows > 1)
            bk::launch_pdl(gdp_scan_kernel<3, W>, dim3((warps + W - 1) / W), dim3(W * 32), 0, st, conv, ab, ld_ab,
                           state, state_out, rows, s.heads, out);
        else
            bk::launch_pdl(gdp_scan_kernel<3>, grid, dim3(kScanWarps * 32), 0, st, conv, ab, ld_ab, state, state_out, rows,
                           s.heads, out);
        break;
    }
    case 4:
        bk::launch_pdl(gdp_scan_kernel<4>, grid, dim3(kScanWarps * 32), 0, st, conv, ab, ld_ab, state, state_out, rows,
                       s.heads, out);
        break;
    default: basalt::throw_runtime("mistral5 gdp_scan: 1 to 4 Householder steps");
    }
    check("gdp_scan");
}

void gdp_commit(const float* conv, const float* ab, float* state, int layers, int kept, const GdpShape& s, void* stream) {
    if (layers <= 0 || kept <= 0) return;
    const dim3 grid((unsigned) ((s.heads * kGdpV + kScanWarps - 1) / kScanWarps), (unsigned) layers);
    const auto launch = [&](auto kernel) {
        bk::launch_pdl(kernel, grid, dim3(kScanWarps * 32), 0, (cudaStream_t) stream, conv, ab, state, kept, s.heads);
    };
    switch (s.n) {
    case 1: launch(gdp_commit_kernel<1>); break;
    case 2: launch(gdp_commit_kernel<2>); break;
    case 3: launch(gdp_commit_kernel<3>); break;
    case 4: launch(gdp_commit_kernel<4>); break;
    default: basalt::throw_runtime("mistral5 gdp_commit: 1 to 4 Householder steps");
    }
    check("gdp_commit");
}

void gdp_gram(const float* conv, int64_t ld, float* ab, int64_t ld_ab, int rows, const GdpShape& s, void* stream) {
    if (rows <= 0) return;
    const dim3 grid((unsigned) ((s.heads + 7) / 8), (unsigned) rows), blk(256);
    const cudaStream_t st = (cudaStream_t) stream;
    switch (s.n) {
    case 1: bk::launch_pdl(gdp_gram_kernel<1>, grid, blk, 0, st, conv, ld, ab, ld_ab, s.heads); break;
    case 2: bk::launch_pdl(gdp_gram_kernel<2>, grid, blk, 0, st, conv, ld, ab, ld_ab, s.heads); break;
    case 3: bk::launch_pdl(gdp_gram_kernel<3>, grid, blk, 0, st, conv, ld, ab, ld_ab, s.heads); break;
    case 4: bk::launch_pdl(gdp_gram_kernel<4>, grid, blk, 0, st, conv, ld, ab, ld_ab, s.heads); break;
    default: basalt::throw_runtime("mistral5 gdp_gram: 1 to 4 Householder steps");
    }
    check("gdp_gram");
}

void gdp_scan_prompt(const float* conv, int64_t ld, const float* ab, int64_t ld_ab, const float* state, float* state_out, int rows,
                     const GdpShape& s, float* out, void* stream) {
    if (rows <= 0) return;
    const cudaStream_t st = (cudaStream_t) stream;
    // Share each staged query, key and record across twice as many values when two blocks per head fill the device.
    int dev = 0, sms = 0;
    const bool wide = core::current_device_integrated() && cudaGetDevice(&dev) == cudaSuccess &&
                      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0 && s.heads * 2 >= sms;
    const auto go = [&]<int Warps>() {
        constexpr int values = Warps * kScanRowsWarp;
        const dim3 grid((unsigned) (s.heads * (kGdpV / values)));
        const size_t smem = (size_t) kScanStages * ((kGdpK * (1 + s.n) + kScanRec + s.n * values) * sizeof(float) + 16);
        const auto launch = [&](auto kernel) {
            bk::launch_pdl(kernel, grid, dim3((Warps + 1) * 32), smem, st, conv, ld, ab, ld_ab, state, state_out, rows, s.heads, out);
        };
        switch (s.n) {
        case 1: launch(gdp_scan_prompt_kernel<1, Warps>); break;
        case 2: launch(gdp_scan_prompt_kernel<2, Warps>); break;
        case 3: launch(gdp_scan_prompt_kernel<3, Warps>); break;
        case 4: launch(gdp_scan_prompt_kernel<4, Warps>); break;
        default: basalt::throw_runtime("mistral5 gdp_scan_prompt: 1 to 4 Householder steps");
        }
    };
    if (wide) go.template operator()<8>();
    else go.template operator()<4>();
    check("gdp_scan_prompt");
}

void gdp_gate_norm(const float* x, const float* gate, int64_t ld, const float* w, float eps, int rows, const GdpShape& s,
                   float* y, void* codes, GdpCodes format, void* stream) {
    if (rows <= 0) return;
    const auto kernel = format == GdpCodes::MXFP8 ? gdp_gate_norm_kernel<true> : gdp_gate_norm_kernel<false>;
    bk::launch_pdl(kernel, dim3((unsigned) ((s.heads + 7) / 8), (unsigned) rows), dim3(256), 0,
                   (cudaStream_t) stream, x, gate, ld, w, eps, s.heads, y, codes);
    check("gdp_gate_norm");
}

#include "gdp_conv_segs.cuh"

}  // namespace basalt::models::mistral5
