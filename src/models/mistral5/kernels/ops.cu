// src/models/mistral5/kernels/ops.cu - the wide residual, the glue between the products and the gated DeltaProduct
// (basalt/models/mistral5/kernels.hpp). A block per row (or per row and head), its sums in a fixed order, so a row's bits
// do not depend on the rows beside it.
#include "basalt/models/mistral5/kernels.hpp"

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/prefill/mxfp8_scale.cuh"
#include <cuda_pipeline.h>
#include "q8_1_put.cuh"
#include "basalt/kernels/route_lossy.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>

#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;

constexpr int kThreads = 256;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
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

__global__ void bf16_lo_kernel(const float* __restrict__ x, uint16_t* __restrict__ hl, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float hi = __uint_as_float((uint32_t) hl[i] << 16);
        hl[i] = __bfloat16_as_ushort(__float2bfloat16_rn(x[i] - hi));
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
            if (j < k && wj[j] != 0.f) v += wj[j] * ev[j];   // an entry of weight 0 is skipped: one --route-tail-skip dropped wrote no row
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
                                              const float* __restrict__ state, int cols, int taps, float* __restrict__ out,
                                              float* __restrict__ in_copy, const float* ab_in, float* ab, int64_t ld_ab,
                                              const float* __restrict__ a_log, const float* __restrict__ dt_bias, int heads,
                                              int n, int r, int vec, float* v) {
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
}

__global__ void __launch_bounds__(kGdpK) gdp_conv_prep_kernel(const float* __restrict__ proj, int64_t ld,
                                                              const float* __restrict__ w, const float* __restrict__ state,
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

// A batch window's rows, each segment's on its own session's state and records (layer offsets `off`): a block resolves
// its row's segment, then runs the row as its own window's.
__global__ void __launch_bounds__(kGdpK) gdp_conv_prep_segs_kernel(const float* __restrict__ proj, int64_t ld,
                                                                   const float* __restrict__ w, int cols, int taps,
                                                                   const float* __restrict__ ab_in, int64_t ld_ab,
                                                                   const float* __restrict__ a_log,
                                                                   const float* __restrict__ dt_bias, int heads, int n,
                                                                   const GdpSeg* __restrict__ segs, int nseg, GdpOff off) {
    float wt[kMaxTaps];
    conv_taps(w, cols, taps, blockIdx.x, wt);
    bk::pdl_wait();
    __shared__ float v[kGdpK];
    const int rg = blockIdx.y;
    int k = 0;
    while (k + 1 < nseg && rg >= segs[k + 1].row0) ++k;
    const GdpSeg sg = segs[k];
    conv_prep_row(proj + (size_t) sg.row0 * ld, ld, wt, sg.conv_state + off.conv_state, cols, taps, sg.rec_conv + off.rec,
                  sg.rec_in + off.rec, ab_in + (size_t) sg.row0 * ld_ab, sg.rec_ab + off.ab, ld_ab, a_log, dt_bias, heads, n,
                  rg - sg.row0, blockIdx.x, v);
}

// The inputs of one row for one (head, value row) warp, in registers.
template <int N>
struct ScanRow {
    float k[N][4], q[4], v[N], beta[N], decay;
};

template <int N>
__device__ __forceinline__ void scan_load(ScanRow<N>& x, const float* __restrict__ cr, const float* __restrict__ abr, int heads,
                                          int h, int v, int lane) {
    const int qc = heads * kGdpK, kc = heads * N * kGdpK;
#pragma unroll
    for (int i = 0; i < 4; ++i) x.q[i] = cr[(size_t) h * kGdpK + lane + 32 * i];
#pragma unroll
    for (int j = 0; j < N; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) x.k[j][i] = cr[qc + ((size_t) h * N + j) * kGdpK + lane + 32 * i];
        x.v[j] = cr[qc + kc + ((size_t) h * N + j) * kGdpV + v];
        x.beta[j] = abr[heads + h * N + j];
    }
    x.decay = abr[h];
}

// A warp per (head, value row): the row of the state in registers (4 values a lane), the rows of the call in order, the
// next row's inputs loaded while this one runs.
constexpr int kScanWarps = 8;
template <int N, int Warps = kScanWarps>
__device__ __forceinline__ void scan_rows(const float* __restrict__ conv, const float* __restrict__ ab, int64_t ld_ab,
                                          const float* state, float* state_out, int rows, int heads,
                                          float* __restrict__ out, int64_t ld_conv = 0) {
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * Warps + (threadIdx.x >> 5);   // head * kGdpV + v
    if (gw >= heads * kGdpV) return;
    const int h = gw / kGdpV, v = gw % kGdpV;
    const int cols = heads * kGdpK + heads * N * kGdpK + heads * N * kGdpV;
    const int64_t cstride = ld_conv ? ld_conv : cols;
    const float* srow = state + ((size_t) h * kGdpV + v) * kGdpK;
    float* orow = state_out + ((size_t) h * kGdpV + v) * kGdpK;
    float s[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = srow[lane + 32 * i];
    const float qscale = 1.0f / sqrtf((float) kGdpK);
    ScanRow<N> cur, nxt;
    scan_load<N>(cur, conv, ab, heads, h, v, lane);
    for (int r = 0; r < rows; ++r) {
        if (r + 1 < rows) scan_load<N>(nxt, conv + (size_t) (r + 1) * cstride, ab + (size_t) (r + 1) * ld_ab, heads, h, v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i] *= cur.decay;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float sk = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) sk += s[i] * cur.k[j][i];
            sk = warp_sum(sk);
            const float d = cur.beta[j] * (cur.v[j] - sk);
#pragma unroll
            for (int i = 0; i < 4; ++i) s[i] += d * cur.k[j][i];
        }
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) o += s[i] * cur.q[i];
        o = warp_sum(o);
        if (lane == 0 && out) out[((size_t) r * heads + h) * kGdpV + v] = o * qscale;
        cur = nxt;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) orow[lane + 32 * i] = s[i];
}

template <int N, int Warps = kScanWarps>
__global__ void __launch_bounds__(Warps * 32)
gdp_scan_kernel(const float* __restrict__ conv, const float* __restrict__ ab, int64_t ld_ab, const float* state,
                float* state_out, int rows, int heads, float* __restrict__ out, int64_t ld_conv = 0) {
    bk::pdl_wait();
    scan_rows<N, Warps>(conv, ab, ld_ab, state, state_out, rows, heads, out, ld_conv);
}

// The kept prefix is the same for every layer. Replay the layers together without writing the window's outputs.
template <int N>
__global__ void __launch_bounds__(kScanWarps * 32) gdp_commit_kernel(const float* conv, const float* ab, float* state,
                                                                    int kept, int heads) {
    bk::pdl_wait();
    const size_t first = (size_t) blockIdx.y * kRows;
    const int cols = heads * ((N + 1) * kGdpK + N * kGdpV), ld = heads * (1 + N);
    float* layer = state + (size_t) blockIdx.y * heads * kGdpV * kGdpK;
    scan_rows<N>(conv + first * cols, ab + first * ld, ld, layer, layer, kept, heads, nullptr);
}

// A batch window's segments (blockIdx.y), each its rows on its own session's records and state as its own window's.
template <int N>
__global__ void __launch_bounds__(kScanWarps * 32) gdp_scan_segs_kernel(int64_t ld_ab, int heads, float* __restrict__ out,
                                                                        const GdpSeg* __restrict__ segs, GdpOff off) {
    bk::pdl_wait();
    const GdpSeg sg = segs[blockIdx.y];
    scan_rows<N>(sg.rec_conv + off.rec, sg.rec_ab + off.ab, ld_ab, sg.state + off.state, sg.state_win + off.state, sg.rows,
                 heads, out + (size_t) sg.row0 * heads * kGdpV);
}


// MV values summed over the warp together (MV a power of two at most 16): each stage swaps half of a lane's values with its
// partner's, so a stage costs half the shuffles of the one before, then the last sums over the lanes left; value j ends in
// every lane as the sum of all lanes' x[j]. The values' sums associate in this order, not warp_sum's.
template <int MV>
__device__ __forceinline__ void warp_sum_multi(float (&x)[MV], int lane) {
    constexpr int L = MV == 2 ? 1 : MV == 4 ? 2 : MV == 8 ? 3 : 4;
    int off = 16;
#pragma unroll
    for (int c = MV / 2; c >= 1; c >>= 1, off >>= 1) {
        const bool hi = (lane & off) != 0;
#pragma unroll
        for (int i = 0; i < c; ++i) {
            const float keep = hi ? x[i + c] : x[i];
            const float send = hi ? x[i] : x[i + c];
            x[i] = keep + __shfl_xor_sync(0xffffffffu, send, off);
        }
    }
#pragma unroll
    for (; off >= 1; off >>= 1) x[0] += __shfl_xor_sync(0xffffffffu, x[0], off);
    float r[MV];
#pragma unroll
    for (int j = 0; j < MV; ++j) {
        int src = 0;
#pragma unroll
        for (int t = 0; t < L; ++t) src |= ((j >> (L - 1 - t)) & 1) << (4 - t);
        r[j] = __shfl_sync(0xffffffffu, x[0], src);
    }
#pragma unroll
    for (int j = 0; j < MV; ++j) x[j] = r[j];
}

__host__ __device__ constexpr int constexpr_pow2(int n) { return n <= 2 ? 2 : n <= 4 ? 4 : n <= 8 ? 8 : 16; }

// A warp per (row, head): the inner products k_i . k_j (i < j) and k_j . q of the prepared rows, to the tail of the row's ab.
template <int N>
__global__ void __launch_bounds__(256) gdp_gram_kernel(const float* __restrict__ conv, int64_t ld, float* __restrict__ ab, int64_t ld_ab, int heads) {
    constexpr int G = N * (N - 1) / 2 + N, MV = constexpr_pow2(G);
    bk::pdl_wait();
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y, h = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (h >= heads) return;
    const int qc = heads * kGdpK;
    const float* cr = conv + (size_t) r * ld;
    float q[4], k[N][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) q[i] = cr[(size_t) h * kGdpK + lane + 32 * i];
#pragma unroll
    for (int j = 0; j < N; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) k[j][i] = cr[qc + ((size_t) h * N + j) * kGdpK + lane + 32 * i];
    float x[MV];
#pragma unroll
    for (int g = 0; g < MV; ++g) x[g] = 0.f;
    int g = 0;
#pragma unroll
    for (int a = 0; a < N; ++a)
#pragma unroll
        for (int b = a + 1; b < N; ++b, ++g)
#pragma unroll
            for (int i = 0; i < 4; ++i) x[g] += k[a][i] * k[b][i];
#pragma unroll
    for (int j = 0; j < N; ++j, ++g)
#pragma unroll
        for (int i = 0; i < 4; ++i) x[g] += k[j][i] * q[i];
    warp_sum_multi<MV>(x, lane);
    if (lane < 16) {
        const float* abr = ab + (size_t) r * ld_ab;
        float v = 0.f;   // decay, betas, inner products, zero
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const float c = t == 0 ? abr[h] : t <= N ? abr[heads + h * N + t - 1] : t <= N + G ? x[t - 1 - N] : 0.f;
            v = lane == t ? c : v;
        }
        ab[(size_t) r * ld_ab + (size_t) heads * (1 + N) + (size_t) h * 16 + lane] = v;
    }
}

// gdp_scan_kernel's recurrence for a prompt slice: a row's dots of the state with k_0..k_{n-1} and q are taken together
// before the row's steps (the state before the steps, decayed after the sum), the steps' coupling is the inner products
// of gdp_gram: step j sees k_j . s + sum_{i<j} d_i (k_i . k_j), and the output is q . s + sum_j d_j (k_j . q).
// A state row (kGdpK values) is spread over 8 lanes, 16 values each (4 float4 chunks, chunk c of lane p at c * 8 + p), a warp
// holds 4 value rows, a block 16 or 32 value rows of one head. A producer warp feeds them: separate lanes copy each row's q, k's,
// record and the block's v values to a ring of kScanStages rows in shared memory with bulk copies and an mbarrier a row, the
// consumers' arrivals on a second one freeing the slot; the consumers' per-row reads are shared-memory ones and their 8
// lanes' dots are summed in 3 shuffle steps.
// Below sm_90 (no bulk copies) the warps feed the ring themselves: a thread copies its 16-byte pieces (at most two) of the
// row kScanStages - 1 ahead with cp.async, and one barrier a row covers the row's arrival and the freed slot's last readers.
#if BASALT_CUDA_CC >= 90
constexpr int kScanStages = 8, kScanFeedWarps = 1;
#else
constexpr int kScanStages = 4, kScanFeedWarps = 0;
#endif
constexpr int kScanRec = 16;    // a row's decay, betas and inner products
constexpr int kScanRowsWarp = 4;

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
#if BASALT_CUDA_CC >= 90
__device__ __forceinline__ void mbar_init(uint64_t* b, int n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su32(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    uint32_t done = 0;
    while (!done)
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                     : "=r"(done)
                     : "r"(su32(b)), "r"(parity)
                     : "memory");
}
__device__ __forceinline__ void bulk_copy(void* dst, const void* src, uint32_t bytes, uint64_t* b) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(su32(dst)), "l"(src),
                 "r"(bytes), "r"(su32(b))
                 : "memory");
}
#else
__device__ __forceinline__ void copy16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(su32(dst)), "l"(src) : "memory");
}
#endif

template <int N, int kScanBlkWarps>
__global__ void __launch_bounds__((kScanBlkWarps + kScanFeedWarps) * 32)
gdp_scan_prompt_kernel(const float* __restrict__ conv, int64_t ld, const float* __restrict__ ab, int64_t ld_ab,
                       const float* state, float* state_out, int rows, int heads, float* __restrict__ out) {
    constexpr int kScanBlkRows = kScanBlkWarps * kScanRowsWarp;
    constexpr int RS = kGdpK * (1 + N) + kScanRec + N * kScanBlkRows;   // a staged row's floats
    constexpr int REC = kGdpK * (1 + N), VOFF = REC + kScanRec;
    static_assert(1 + N + N * (N - 1) / 2 + N <= kScanRec && RS % 4 == 0, "a row's staging");
    extern __shared__ __align__(16) float stage[];
    bk::pdl_wait();
    const int lane = threadIdx.x & 31, wl = threadIdx.x >> 5, part = lane & 7, rl = lane >> 3;
    const int h = blockIdx.x / (kGdpV / kScanBlkRows), v0 = blockIdx.x % (kGdpV / kScanBlkRows) * kScanBlkRows;
    const int qc = heads * kGdpK, kc = heads * N * kGdpK;
#if BASALT_CUDA_CC >= 90
    uint64_t* full = reinterpret_cast<uint64_t*>(stage + (size_t) kScanStages * RS);
    uint64_t* empty = full + kScanStages;
    if (threadIdx.x == 0) {
        // Each producer announces its own copy. Every consumer lane releases the slot after its last read.
        for (int i = 0; i < kScanStages; ++i) {
            mbar_init(full + i, N + 3);
            mbar_init(empty + i, kScanBlkWarps * 32);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (wl == kScanBlkWarps) {
        if (lane >= N + 3) return;
        const float* src;
        int to, n;
        if (lane == 0) {
            src = conv + h * kGdpK, to = 0, n = kGdpK;
        } else if (lane == 1) {
            src = conv + qc + h * N * kGdpK, to = kGdpK, n = N * kGdpK;
        } else if (lane == 2) {
            src = ab + heads * (1 + N) + h * kScanRec, to = REC, n = kScanRec;
        } else {
            const int j = lane - 3;
            src = conv + qc + kc + (h * N + j) * kGdpV + v0, to = VOFF + j * kScanBlkRows, n = kScanBlkRows;
        }
        const int64_t stride = lane == 2 ? ld_ab : ld;
        for (int r = 0; r < rows; ++r) {
            const int sl = r % kScanStages;
            if (r >= kScanStages) mbar_wait(empty + sl, ((r / kScanStages) - 1) & 1);
            mbar_expect(full + sl, n * 4);
            bulk_copy(stage + (size_t) sl * RS + to, src + (size_t) r * stride, n * 4, full + sl);
        }
        return;
    }
#else
    constexpr int kPieces = RS / 4, kThreads = kScanBlkWarps * 32;
    static_assert(kPieces <= 2 * kThreads);
    const float* src[2];   // this thread's pieces of row 0, and the floats from a row to the next
    int64_t step[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int f = 4 * (threadIdx.x + i * kThreads);   // the piece's first float in the staged row
        step[i] = f >= REC && f < VOFF ? ld_ab : ld;
        src[i] = f < kGdpK ? conv + (size_t) h * kGdpK + f
                 : f < REC ? conv + qc + (size_t) h * N * kGdpK + (f - kGdpK)
                 : f < VOFF ? ab + (size_t) heads * (1 + N) + (size_t) h * kScanRec + (f - REC)
                            : conv + qc + kc + ((size_t) h * N + (f - VOFF) / kScanBlkRows) * kGdpV + v0 + (f - VOFF) % kScanBlkRows;
    }
    const auto feed = [&](int r) {
        if (r < rows) {
            float* dst = stage + (size_t) (r % kScanStages) * RS + 4 * threadIdx.x;
            if (kPieces >= kThreads || threadIdx.x < kPieces) copy16(dst, src[0] + (size_t) r * step[0]);
            if (threadIdx.x + kThreads < kPieces) copy16(dst + 4 * kThreads, src[1] + (size_t) r * step[1]);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    for (int r = 0; r < kScanStages - 1; ++r) feed(r);
#endif
    const int vl = wl * kScanRowsWarp + rl, v = v0 + vl;
    const float* srow = state + ((size_t) h * kGdpV + v) * kGdpK;
    float* orow = state_out + ((size_t) h * kGdpV + v) * kGdpK;
    float s[16];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float4 t = *reinterpret_cast<const float4*>(srow + (c * 8 + part) * 4);
        s[4 * c] = t.x, s[4 * c + 1] = t.y, s[4 * c + 2] = t.z, s[4 * c + 3] = t.w;
    }
    const float qscale = 1.0f / sqrtf((float) kGdpK);
    for (int r = 0; r < rows; ++r) {
        const int sl = r % kScanStages;
#if BASALT_CUDA_CC >= 90
        mbar_wait(full + sl, (r / kScanStages) & 1);
#else
        asm volatile("cp.async.wait_group %0;" ::"n"(kScanStages - 2) : "memory");
        __syncthreads();
        feed(r + kScanStages - 1);
#endif
        const float* row = stage + (size_t) sl * RS;
        // Read the coefficients with the keys so their latency overlaps the state dots.
        float sc[kScanRec];
#pragma unroll
        for (int i = 0; i < kScanRec / 4; ++i) {
            const float4 t4 = *reinterpret_cast<const float4*>(row + REC + i * 4);
            sc[4 * i] = t4.x, sc[4 * i + 1] = t4.y, sc[4 * i + 2] = t4.z, sc[4 * i + 3] = t4.w;
        }
        float values[N];
#pragma unroll
        for (int j = 0; j < N; ++j) values[j] = row[VOFF + j * kScanBlkRows + vl];
        float x[N + 1];
#pragma unroll
        for (int j = 0; j <= N; ++j) {
            float acc = 0.f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float4 k = *reinterpret_cast<const float4*>(row + kGdpK * (j == N ? 0 : 1 + j) + (c * 8 + part) * 4);
                acc += s[4 * c] * k.x + s[4 * c + 1] * k.y + s[4 * c + 2] * k.z + s[4 * c + 3] * k.w;
            }
            x[j] = acc;
        }
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1)
#pragma unroll
            for (int j = 0; j <= N; ++j) x[j] += __shfl_xor_sync(0xffffffffu, x[j], off);
        const float decay = sc[0];
        float d[N];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float sk = decay * x[j];
#pragma unroll
            for (int i = 0; i < j; ++i) sk += d[i] * sc[1 + N + i * (2 * N - i - 1) / 2 + (j - i - 1)];
            d[j] = sc[1 + j] * (values[j] - sk);
        }
        float o = decay * x[N];
#pragma unroll
        for (int j = 0; j < N; ++j) o += d[j] * sc[1 + N + N * (N - 1) / 2 + j];
        if (part == 0 && out) out[((size_t) r * heads + h) * kGdpV + v] = o * qscale;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float a[4] = {s[4 * c] * decay, s[4 * c + 1] * decay, s[4 * c + 2] * decay, s[4 * c + 3] * decay};
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const float4 k = *reinterpret_cast<const float4*>(row + kGdpK * (1 + j) + (c * 8 + part) * 4);
                a[0] += d[j] * k.x, a[1] += d[j] * k.y, a[2] += d[j] * k.z, a[3] += d[j] * k.w;
            }
            s[4 * c] = a[0], s[4 * c + 1] = a[1], s[4 * c + 2] = a[2], s[4 * c + 3] = a[3];
        }
#if BASALT_CUDA_CC >= 90
        // Order every consumer's shared reads before the producer refills this slot.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        mbar_arrive(empty + sl);
#endif
    }
#pragma unroll
    for (int c = 0; c < 4; ++c)
        *reinterpret_cast<float4*>(orow + (c * 8 + part) * 4) = make_float4(s[4 * c], s[4 * c + 1], s[4 * c + 2], s[4 * c + 3]);
}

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

void latent_combine(const float* e, const float* w, int rows, int k, int width, const float* norm, float eps, float* out,
                    void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots) throw std::runtime_error("mistral5 latent_combine: more than 16 slots a row");
    auto kernel = k == 10 && width == 3 * kThreads ? latent_combine_kernel<true> : latent_combine_kernel<false>;
    bk::launch_pdl(kernel, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, e, w, k, width, norm, eps, out);
    check("latent_combine");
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
    if (s.conv < 2 || s.conv > 9) throw std::runtime_error("mistral5 gdp_conv: 2 to 9 taps");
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
    if (s.conv < 2 || s.conv > 9) throw std::runtime_error("mistral5 gdp_conv_prep: 2 to 9 taps");
    const int cols = s.conv_cols();
    bk::launch_pdl(gdp_conv_prep_kernel, dim3((unsigned) (cols / kGdpK + 1), (unsigned) rows), dim3(kGdpK), 0,
                   (cudaStream_t) stream, proj, ld, w, state, cols, s.conv, out, in_copy, ab, ld_ab, a_log, dt_bias,
                   s.heads, s.n);
    check("gdp_conv_prep");
}

void gdp_conv_prompt(float* proj, int64_t ld, const float* w, float* state, int rows, const GdpShape& s,
                     float* history, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias, void* stream) {
    const int cols = s.conv_cols(), n = s.conv - 1;
    if (n < 1 || n > 8 || rows < n || ld < cols) throw std::runtime_error("mistral5 gdp_conv_prompt: taps, rows or stride");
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
    case 4: go(gdp_conv_prep_rows_kernel<4>); break;
    case 5: go(gdp_conv_prep_rows_kernel<5>); break;
    case 6: go(gdp_conv_prep_rows_kernel<6>); break;
    case 7: go(gdp_conv_prep_rows_kernel<7>); break;
    case 8: go(gdp_conv_prep_rows_kernel<8>); break;
    default: go(gdp_conv_prep_rows_kernel<9>); break;
    }
    check("gdp_conv_prompt");
}

void gdp_conv_prep_segs(const float* proj, int64_t ld, const float* w, int rows, const GdpShape& s, const float* ab_in,
                        int64_t ld_ab, const float* a_log, const float* dt_bias, const GdpSeg* segs, int nseg, const GdpOff& off,
                        void* stream) {
    if (rows <= 0 || nseg <= 0) return;
    if (s.conv < 2 || s.conv > 9) throw std::runtime_error("mistral5 gdp_conv_prep: 2 to 9 taps");
    const int cols = s.conv_cols();
    bk::launch_pdl(gdp_conv_prep_segs_kernel, dim3((unsigned) (cols / kGdpK + 1), (unsigned) rows), dim3(kGdpK), 0,
                   (cudaStream_t) stream, proj, ld, w, cols, s.conv, ab_in, ld_ab, a_log, dt_bias, s.heads, s.n, segs, nseg, off);
    check("gdp_conv_prep_segs");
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
    default: throw std::runtime_error("mistral5 gdp_scan: 1 to 4 Householder steps");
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
                       s.heads, out, (int64_t) 0);
        break;
    case 2:
        bk::launch_pdl(gdp_scan_kernel<2>, grid, dim3(kScanWarps * 32), 0, st, conv, ab, ld_ab, state, state_out, rows,
                       s.heads, out, (int64_t) 0);
        break;
    case 3: {
        // A multi-row scan keeps two sets of inputs live. Four warps per
        // block give the scheduler smaller units for that longer recurrence.
        constexpr int W = 4;
        if (rows > 1)
            bk::launch_pdl(gdp_scan_kernel<3, W>, dim3((warps + W - 1) / W), dim3(W * 32), 0, st, conv, ab, ld_ab,
                           state, state_out, rows, s.heads, out, (int64_t) 0);
        else
            bk::launch_pdl(gdp_scan_kernel<3>, grid, dim3(kScanWarps * 32), 0, st, conv, ab, ld_ab, state, state_out, rows,
                           s.heads, out, (int64_t) 0);
        break;
    }
    case 4:
        bk::launch_pdl(gdp_scan_kernel<4>, grid, dim3(kScanWarps * 32), 0, st, conv, ab, ld_ab, state, state_out, rows,
                       s.heads, out, (int64_t) 0);
        break;
    default: throw std::runtime_error("mistral5 gdp_scan: 1 to 4 Householder steps");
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
    default: throw std::runtime_error("mistral5 gdp_commit: 1 to 4 Householder steps");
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
    default: throw std::runtime_error("mistral5 gdp_gram: 1 to 4 Householder steps");
    }
    check("gdp_gram");
}

void gdp_scan_prompt(const float* conv, int64_t ld, const float* ab, int64_t ld_ab, const float* state, float* state_out, int rows,
                     const GdpShape& s, float* out, void* stream) {
    if (rows <= 0) return;
    const cudaStream_t st = (cudaStream_t) stream;
    if (ld % 4 || ld_ab % 4 || s.heads * (1 + s.n) % 4) {   // off the staging's 16-byte grid
        const int warps = s.heads * kGdpV;
        const dim3 grid((unsigned) ((warps + kScanWarps - 1) / kScanWarps));
        switch (s.n) {
        case 1:
            bk::launch_pdl(gdp_scan_kernel<1>, grid, dim3(kScanWarps * 32), 0, st, conv, ab, ld_ab, state, state_out, rows,
                           s.heads, out, ld);
            break;
        case 2:
            bk::launch_pdl(gdp_scan_kernel<2>, grid, dim3(kScanWarps * 32), 0, st, conv, ab, ld_ab, state, state_out, rows,
                           s.heads, out, ld);
            break;
        case 3: {
            constexpr int W = 4;
            if (rows > 1)
                bk::launch_pdl(gdp_scan_kernel<3, W>, dim3((warps + W - 1) / W), dim3(W * 32), 0, st, conv, ab, ld_ab,
                               state, state_out, rows, s.heads, out, ld);
            else
                bk::launch_pdl(gdp_scan_kernel<3>, grid, dim3(kScanWarps * 32), 0, st, conv, ab, ld_ab, state, state_out, rows,
                               s.heads, out, ld);
            break;
        }
        case 4:
            bk::launch_pdl(gdp_scan_kernel<4>, grid, dim3(kScanWarps * 32), 0, st, conv, ab, ld_ab, state, state_out, rows,
                           s.heads, out, ld);
            break;
        default: throw std::runtime_error("mistral5 gdp_scan_prompt: 1 to 4 Householder steps");
        }
        check("gdp_scan_prompt");
        return;
    }
    // Share each staged query, key and record across twice as many values when two blocks per head fill the device.
    int dev = 0, sms = 0;
#if BASALT_CUDA_CC >= 90
    const bool wide = core::current_device_integrated() && cudaGetDevice(&dev) == cudaSuccess &&
                      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0 && s.heads * 2 >= sms;
#else
    (void) dev; (void) sms;
    const bool wide = false;
#endif
    const auto go = [&]<int Warps>() {
        constexpr int values = Warps * kScanRowsWarp;
        const dim3 grid((unsigned) (s.heads * (kGdpV / values)));
        const size_t smem = (size_t) kScanStages * ((kGdpK * (1 + s.n) + kScanRec + s.n * values) * sizeof(float) + kScanFeedWarps * 16);
        const auto launch = [&](auto kernel) {
            bk::launch_pdl(kernel, grid, dim3((Warps + kScanFeedWarps) * 32), smem, st, conv, ld, ab, ld_ab, state, state_out, rows, s.heads, out);
        };
        switch (s.n) {
        case 1: launch(gdp_scan_prompt_kernel<1, Warps>); break;
        case 2: launch(gdp_scan_prompt_kernel<2, Warps>); break;
        case 3: launch(gdp_scan_prompt_kernel<3, Warps>); break;
        case 4: launch(gdp_scan_prompt_kernel<4, Warps>); break;
        default: throw std::runtime_error("mistral5 gdp_scan_prompt: 1 to 4 Householder steps");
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

}  // namespace basalt::models::mistral5
