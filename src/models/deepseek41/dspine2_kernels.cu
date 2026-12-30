// src/models/deepseek41/dspine2_kernels.cu - the DSpine2 drafter's fusion, slot, shortlist, tail and draw kernels (see
// dspine2_kernels.hpp; the keys of its attention are in dspine2_mqa.cu).
#include "models/deepseek41/dspine2_kernels.hpp"

#include "basalt/kernels/q8_1_fm.cuh"
#include "basalt/throw.hpp"
#include "../../kernels/cuda/philox.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <string>

namespace basalt::models::deepseek41 {
namespace {

constexpr int kN = kDspine2N;
constexpr int kThreads = 256;
constexpr int kQuads = kN / 4 / kThreads;    // float4 of a row per thread
constexpr int kVals = kN / kThreads;         // values of a row per thread
static_assert(kQuads * 4 * kThreads == kN);

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) basalt::throw_runtime("%s: %s", what, cudaGetErrorString(e));
}

__device__ __forceinline__ float bf16f(uint32_t b) { return __uint_as_float(b << 16); }

/// The sum of v over a block of 256 threads; `red` is 8 shared floats.
__device__ __forceinline__ float block_sum(float v, float* red) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    v = 0.0f;
#pragma unroll
    for (int i = 0; i < kThreads / 32; ++i) v += red[i];
    return v;
}

__device__ __forceinline__ float sq(float4 a) { return a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w; }
__device__ __forceinline__ float4 mul(float4 a, float4 b, float s) {
    return make_float4(a.x * b.x * s, a.y * b.y * s, a.z * b.z * s, a.w * b.w * s);
}
__device__ __forceinline__ const float4* f4(const float* p) { return reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ float4* f4(float* p) { return reinterpret_cast<float4*>(p); }
__device__ __forceinline__ float silu(float v) { return v / (1.0f + expf(-v)); }

// ---- commit -----------------------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(kThreads)
k_aux_norm(const float* __restrict__ x, const float* __restrict__ w, float eps, float* __restrict__ out) {
    __shared__ float red[8];
    const int l = blockIdx.x;
    const size_t row = ((size_t) blockIdx.y * 4 + l) * kN;
    float4 v[kQuads];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < kQuads; ++k) {
        v[k] = f4(x + row)[k * kThreads + threadIdx.x];
        ss += sq(v[k]);
    }
    const float inv = 1.0f / sqrtf(block_sum(ss, red) / kN + eps);
#pragma unroll
    for (int k = 0; k < kQuads; ++k) {
        const int i = k * kThreads + threadIdx.x;
        f4(out + row)[i] = mul(v[k], f4(w + (size_t) l * kN)[i], inv);
    }
}

__global__ void __launch_bounds__(kThreads)
k_aux_act(const float* __restrict__ a, const float* __restrict__ g, const float* __restrict__ bias, int width,
          float* __restrict__ out) {
    const int c = blockIdx.x * kThreads + threadIdx.x;
    const size_t i = (size_t) blockIdx.y * width + c;
    out[i] = silu(a[i]) / (1.0f + expf(-(g[i] + bias[c])));
}

__global__ void __launch_bounds__(kThreads)
k_fuse(const float* __restrict__ h, const float* __restrict__ up, int n_rows, float* __restrict__ fused,
       float* __restrict__ last) {
    const int c = blockIdx.x * kThreads + threadIdx.x, t = blockIdx.y;
    const size_t i = (size_t) t * kN + c;
    const float v = h[i] + up[i];
    fused[i] = v;
    if (last && t == n_rows - 1) last[c] = v;
}

// ---- the block's inputs -----------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(kThreads)
k_inputs(const Dspine2SlotMeta* __restrict__ meta, const float* __restrict__ emb, const float* __restrict__ store, int rows,
         Dspine2Inputs o) {
    const int c = blockIdx.x * kThreads + threadIdx.x, s = blockIdx.y;
    const Dspine2SlotMeta m = meta[s];
    o.raw0[(size_t) s * kN + c] = emb[(size_t) s * kN + c];
    o.prev[(size_t) s * kN + c] = m.prev_valid ? store[(size_t) m.window * kN + c] : 0.0f;
    if (c >= rows) return;
    const int t = c, r = s * rows + t;
    o.pos[r] = m.pos + t;
    o.win_start[r] = s * kDspine2Win;
    o.win_n[r] = m.win_n;
    o.limit[r] = kDspine2Slots * kDspine2Sel;
    for (int j = 0; j < kDspine2Block; ++j)
        o.sel[(size_t) r * kDspine2Sel + kDspine2Union + j] = j <= t ? s * kDspine2Sel + kDspine2Union + j : -1;
    if (t == 0) {
        o.valid[s] = m.prev_valid ? 1.0f : 0.0f;
        o.tok[s * kDspine2Tok] = m.anchor;
    }
}

__global__ void __launch_bounds__(kThreads)
k_entry_norms(const float* __restrict__ raw0, const float* __restrict__ prev, const float* __restrict__ valid,
              const float* __restrict__ e1, const float* __restrict__ h1, const float* __restrict__ e2,
              const float* __restrict__ h2, float eps, float* __restrict__ eh1, float* __restrict__ eh2,
              float* __restrict__ rms) {
    __shared__ float red0[8], red1[8];
    const int s = blockIdx.x;
    const float4 *a = f4(raw0 + (size_t) s * kN), *b = f4(prev + (size_t) s * kN);
    float4 va[kQuads], vb[kQuads];
    float sa = 0.0f, sb = 0.0f;
#pragma unroll
    for (int k = 0; k < kQuads; ++k) {
        va[k] = a[k * kThreads + threadIdx.x];
        vb[k] = b[k * kThreads + threadIdx.x];
        sa += sq(va[k]);
        sb += sq(vb[k]);
    }
    const float ma = block_sum(sa, red0) / kN, mb = block_sum(sb, red1) / kN;
    const float ia = 1.0f / sqrtf(ma + eps), ib = 1.0f / sqrtf(mb + eps);
    float4 *o1 = f4(eh1 + (size_t) s * 2 * kN), *o2 = f4(eh2 + (size_t) s * 2 * kN);
#pragma unroll
    for (int k = 0; k < kQuads; ++k) {
        const int i = k * kThreads + threadIdx.x;
        o1[i] = mul(va[k], f4(e1)[i], ia);
        o1[kN / 4 + i] = mul(vb[k], f4(h1)[i], ib);
        o2[i] = mul(va[k], f4(e2)[i], ia);
        o2[kN / 4 + i] = mul(vb[k], f4(h2)[i], ib * valid[s]);
    }
    if (threadIdx.x == 0) rms[s] = sqrtf(fmaxf(ma, 1e-6f));
}

__global__ void __launch_bounds__(kThreads)
k_slot0(const float* __restrict__ raw0, const float* __restrict__ eh, const float* __restrict__ gate,
        const float* __restrict__ valid, int rows, float* __restrict__ row0, float* __restrict__ rms) {
    __shared__ float red[8];
    const int s = blockIdx.x;
    const float on = valid[s];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < kQuads; ++k) {
        const int i = k * kThreads + threadIdx.x;
        const float4 a = f4(raw0 + (size_t) s * kN)[i], d = mul(f4(eh + (size_t) s * kN)[i], f4(gate)[i], on);
        const float4 v = make_float4(a.x + d.x, a.y + d.y, a.z + d.z, a.w + d.w);
        f4(row0 + (size_t) (s * rows) * kN)[i] = v;
        ss += sq(v);
    }
    ss = block_sum(ss, red) / kN;
    if (threadIdx.x == 0) rms[s] = sqrtf(fmaxf(ss, 1e-6f));
}

constexpr int kSlotGroups = kDspine2Block - 1;   // the context initialiser's latents, one per mask slot

__global__ void __launch_bounds__(kThreads)
k_slot_latents(const float* __restrict__ down, int groups, float* __restrict__ lat) {
    const int c = blockIdx.x * kThreads + threadIdx.x, s = blockIdx.y;
    if (c >= groups * kDspine2Latent) return;
    lat[(size_t) (s * groups) * kDspine2Latent + c] = silu(down[(size_t) (s * kSlotGroups) * kDspine2Latent + c]);
}

__global__ void __launch_bounds__(kThreads)
k_slots(const float* __restrict__ mask, const float* __restrict__ slot_embed, const float* __restrict__ up,
        const float* __restrict__ rms_fused, const float* __restrict__ rms_raw, int rows, float* __restrict__ cur,
        float* __restrict__ x) {
    const int r = blockIdx.y, s = r / rows, t = r % rows, i = blockIdx.x * kThreads + threadIdx.x;
    float4 v;
    if (t == 0) {
        v = f4(cur + (size_t) r * kN)[i];
    } else {
        const float4 m = f4(mask)[i], e = f4(slot_embed + (size_t) (t - 1) * kN)[i];
        const float4 u = f4(up + (size_t) (s * (rows - 1) + t - 1) * kN)[i];
        const float a = rms_fused[s], b = rms_raw[s];
        v = make_float4(m.x + a * e.x + b * u.x, m.y + a * e.y + b * u.y, m.z + a * e.z + b * u.z,
                        m.w + a * e.w + b * u.w);
        f4(cur + (size_t) r * kN)[i] = v;
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) f4(x + (size_t) (4 * r + q) * kN)[i] = v;
}

// ---- routed experts -----------------------------------------------------------------------------------------------------

constexpr int kMaxPairs = kDspine2Slots * kDspine2Block * 3;
static_assert(kMaxPairs <= kThreads);

// One block, a thread a pair: its place among the pairs in order of (expert, pair), and its group's among the experts.
__global__ void __launch_bounds__(kThreads)
k_group(const int32_t* __restrict__ ids, int pairs, int k, unsigned long long experts, unsigned long long stride,
        Dspine2Groups o) {
    __shared__ int32_t e[kMaxPairs];
    __shared__ int32_t leads[kMaxPairs];
    const int p = threadIdx.x;
    if (p < pairs) e[p] = ids[p];
    __syncthreads();
    if (p >= pairs) return;
    int at = 0;
    bool first = true;
    for (int q = 0; q < pairs; ++q) {
        const bool same_before = e[q] == e[p] && q < p;
        at += e[q] < e[p] || same_before;
        first = first && !same_before;
    }
    leads[p] = first;
    __syncthreads();
    int group = 0, groups = 0;
    for (int q = 0; q < pairs; ++q) {
        group += leads[q] && e[q] < e[p];
        groups += leads[q];
    }
    o.dst[at] = p;
    o.tok[at] = p / k;
    if (first) {
        o.ptr[group] = experts + (unsigned long long) e[p] * stride;
        o.start[group] = at;
    }
    if (p == 0) {
        *o.count = groups;
        o.start[groups] = pairs;
    }
}

// ---- shortlist: a radix selection of the 1,024th largest score of each column ---------------------------------------

constexpr int kHistBins = 2048;
constexpr int kTopkParts = 16;      // row ranges of a column, a block each
constexpr int kTopkThreads = 512;
struct TopkState {
    uint32_t prefix;                // the threshold's leading digits so far; at the end, the smallest key taken
    uint32_t need;                  // scores still to take among those with this prefix
    uint32_t taken;                 // the list's length so far (k_topk_take)
};

// A score as an integer that orders as the score does; a NaN sorts last.
__device__ __forceinline__ uint32_t order_key(float v) {
    const uint32_t b = __float_as_uint(v);
    return v != v ? 0u : (b & 0x80000000u) ? ~b : b | 0x80000000u;
}

// Digits of the key, most significant first: 11 + 11 + 10 bits.
constexpr int kDigits = 3;
__host__ __device__ constexpr int digit_bits(int d) { return d < 2 ? 11 : 10; }
__host__ __device__ constexpr int digit_shift(int d) { return d == 0 ? 21 : d == 1 ? 10 : 0; }

__global__ void __launch_bounds__(kTopkThreads)
k_topk_count(const float* __restrict__ y, int n_vocab, int digit, const TopkState* __restrict__ st,
             uint32_t* __restrict__ hist) {
    __shared__ uint32_t h[kHistBins];
    const int c = blockIdx.y, part = (n_vocab + kTopkParts - 1) / kTopkParts;
    const int lo = blockIdx.x * part, hi = min(lo + part, n_vocab);
    const int bits = digit_bits(digit), shift = digit_shift(digit), bins = 1 << bits;
    const uint32_t prefix = st[c].prefix;
    y += (size_t) c * n_vocab;
    for (int i = threadIdx.x; i < bins; i += kTopkThreads) h[i] = 0u;
    __syncthreads();
    for (int v = lo + threadIdx.x; v < hi; v += kTopkThreads) {
        const uint32_t k = order_key(y[v]) >> shift;
        if (digit == 0 || (k >> bits) == prefix) atomicAdd(&h[k & (bins - 1)], 1u);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < bins; i += kTopkThreads)
        if (h[i]) atomicAdd(&hist[(size_t) c * kHistBins + i], h[i]);
}

// One block a column: the digit where the scores from the top reach the count, and the histogram zeroed again.
__global__ void __launch_bounds__(kThreads)
k_topk_digit(int digit, int k_want, TopkState* __restrict__ st, uint32_t* __restrict__ hist, int32_t* __restrict__ cand) {
    __shared__ uint32_t h[kHistBins];
    const int c = blockIdx.x, bins = 1 << digit_bits(digit), lane = threadIdx.x & 31;
    uint32_t* g = hist + (size_t) c * kHistBins;
    for (int i = threadIdx.x; i < bins; i += kThreads) {
        h[i] = g[i];
        g[i] = 0u;
    }
    const bool last = digit == kDigits - 1;
    if (last)
        for (int i = threadIdx.x; i < kDspine2CandCap; i += kThreads) cand[(size_t) c * kDspine2CandCap + i] = -1;
    __syncthreads();
    if (threadIdx.x >= 32) return;
    // lane l sums the l-th share of the bins from the top
    const int span = bins / 32, top = bins - 1 - lane * span;
    uint32_t sum = 0;
    for (int i = 0; i < span; ++i) sum += h[top - i];
    uint32_t upto = sum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t below = __shfl_up_sync(0xffffffffu, upto, o);
        if (lane >= o) upto += below;
    }
    const uint32_t need = digit == 0 ? (uint32_t) k_want : st[c].need;
    if (upto < need || upto - sum >= need) return;   // the count is reached in another lane's share
    uint32_t above = upto - sum;
    int b = top;
    while (above + h[b] < need) above += h[b--];
    const uint32_t key = (digit == 0 ? 0u : st[c].prefix << digit_bits(digit)) | (uint32_t) b;
    TopkState o{key, need - above, 0u};
    if (last) {
        // all scores equal to the threshold come along while the list has room for them, else none of them
        const uint32_t with_ties = (uint32_t) k_want - (need - above) + h[b];
        if (with_ties > (uint32_t) kDspine2CandCap) o.prefix = key + 1u;
    }
    st[c] = o;
}

__global__ void __launch_bounds__(kTopkThreads)
k_topk_take(const float* __restrict__ y, int n_vocab, TopkState* __restrict__ st, int32_t* __restrict__ cand) {
    const int c = blockIdx.y, part = (n_vocab + kTopkParts - 1) / kTopkParts, lane = threadIdx.x & 31;
    const int lo = blockIdx.x * part, hi = min(lo + part, n_vocab), base = threadIdx.x - lane;
    const uint32_t thr = st[c].prefix;
    y += (size_t) c * n_vocab;
    for (int v0 = lo + base; v0 < hi; v0 += kTopkThreads) {
        const int v = v0 + lane;
        const bool take = v < hi && order_key(y[v]) >= thr;
        const uint32_t m = __ballot_sync(0xffffffffu, take);
        if (!m) continue;
        uint32_t at = lane == 0 ? atomicAdd(&st[c].taken, (uint32_t) __popc(m)) : 0u;
        at = __shfl_sync(0xffffffffu, at, 0) + __popc(m & ((1u << lane) - 1u));
        if (take && at < (uint32_t) kDspine2CandCap) cand[(size_t) c * kDspine2CandCap + at] = v;
    }
}

// ---- tail -------------------------------------------------------------------------------------------------------------

// The thread's kVals values, value k * 256 + tid each, to q8_1 blocks of the row: a warp holds a block.
__device__ __forceinline__ void put_q8_1(const float* v, kernels::Q81Fm* row) {
#pragma unroll
    for (int k = 0; k < kVals; ++k)
        kernels::q8_1_store_fm(v[k], row, (size_t) (k * kThreads + (int) threadIdx.x) >> 5, threadIdx.x & 31);
}

__global__ void __launch_bounds__(kThreads)
k_tail_embed(const uint16_t* __restrict__ emb, int n_vocab, const int32_t* __restrict__ tok, int step,
             const float* __restrict__ w, float eps, kernels::Q81Fm* __restrict__ out) {
    __shared__ uint16_t raw[kN];
    __shared__ float red[8];
    const int s = blockIdx.x, tid = threadIdx.x;
    // eight values a load: few and wide reads over the bus
    const int32_t id = tok[s * kDspine2Tok + step];
    const bool ok = id >= 0 && id < n_vocab;
    const uint4* src = reinterpret_cast<const uint4*>(emb + (ok ? (size_t) id * kN : 0));
    for (int i = tid; i < kN / 8; i += kThreads)
        reinterpret_cast<uint4*>(raw)[i] = ok ? src[i] : make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();
    float v[kVals], ss = 0.0f;
#pragma unroll
    for (int k = 0; k < kVals; ++k) {
        v[k] = bf16f(raw[k * kThreads + tid]);
        ss += v[k] * v[k];
    }
    const float inv = 1.0f / sqrtf(block_sum(ss, red) / kN + eps);
#pragma unroll
    for (int k = 0; k < kVals; ++k) v[k] *= inv * w[k * kThreads + tid];
    put_q8_1(v, out + (size_t) s * (kN / 32));
}

__global__ void __launch_bounds__(kThreads)
k_tail_act(const float* __restrict__ gh, const float* __restrict__ uh, int h_stride, int h_row, const float* __restrict__ ge,
           const float* __restrict__ ue, kernels::Q81Fm* __restrict__ out) {
    const int s = blockIdx.x, tid = threadIdx.x;
    const size_t a = (size_t) (s * h_stride + h_row) * kN, b = (size_t) s * kN;
    float v[kVals];
#pragma unroll
    for (int k = 0; k < kVals; ++k) {
        const int i = k * kThreads + tid;
        v[k] = silu(gh[a + i] + ge[b + i]) * (uh[a + i] + ue[b + i]);
    }
    put_q8_1(v, out + (size_t) s * (kN / 32));
}

__global__ void __launch_bounds__(kThreads)
k_tail_state(const float* __restrict__ h, int h_stride, int h_row, const float* __restrict__ d, float scale,
             float* __restrict__ out) {
    __shared__ float red0[8], red1[8];
    const int s = blockIdx.x;
    const float4 *a = f4(h + (size_t) (s * h_stride + h_row) * kN), *b = f4(d + (size_t) s * kN);
    float4 m[kQuads];
    float sh = 0.0f, sm = 0.0f;
#pragma unroll
    for (int k = 0; k < kQuads; ++k) {
        const int i = k * kThreads + threadIdx.x;
        const float4 x = a[i], y = b[i];
        m[k] = make_float4(x.x + scale * y.x, x.y + scale * y.y, x.z + scale * y.z, x.w + scale * y.w);
        sh += sq(x);
        sm += sq(m[k]);
    }
    const float mh = fmaxf(block_sum(sh, red0) / kN, 1e-8f), mm = fmaxf(block_sum(sm, red1) / kN, 1e-8f);
    const float f = sqrtf(mh / mm);
#pragma unroll
    for (int k = 0; k < kQuads; ++k)
        f4(out + (size_t) s * kN)[k * kThreads + threadIdx.x] = make_float4(m[k].x * f, m[k].y * f, m[k].z * f, m[k].w * f);
}

constexpr int kCandRows = 4;   // candidates a block scores
constexpr int kQ6kBlock = 105; // uint16s of a Q6_K block: 128 bytes of low nibbles, 64 of high bits, 16 scales, a step
static_assert(kN % 256 == 0);

/// Values k..k+3 (k a multiple of 4) of a Q6_K block, the floats dequantize_q6_K (artifact/dequant.hpp) makes.
__device__ __forceinline__ float4 q6k_quad(const uint16_t* __restrict__ block, int k) {
    const int h = k >> 7, quarter = (k >> 5) & 3, l = k & 31;
    const uint16_t* ql = block + (64 * h + 32 * (quarter & 1) + l) / 2;
    const uint16_t* qh = block + (128 + 32 * h + l) / 2;
    const uint32_t lo = (ql[0] | (uint32_t) ql[1] << 16) >> (4 * (quarter >> 1));
    const uint32_t hi = (qh[0] | (uint32_t) qh[1] << 16) >> (2 * quarter);
    const int8_t scale = reinterpret_cast<const int8_t*>(block)[192 + 8 * h + l / 16 + 2 * quarter];
    const float d = __half2float(*reinterpret_cast<const __half*>(block + 104)) * (float) scale;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = d * (float) ((int) (((lo >> 8 * j) & 15u) | (((hi >> 8 * j) & 3u) << 4)) - 32);
    return make_float4(v[0], v[1], v[2], v[3]);
}

template <bool Q6K>
__global__ void __launch_bounds__(kThreads)
k_cand_scores(const uint16_t* __restrict__ head, const int32_t* __restrict__ cand, int c_stride, int c_row,
              const float* __restrict__ h, int h_stride, int h_row, float* __restrict__ score) {
    __shared__ float red[kThreads / 32][kCandRows];
    const int s = blockIdx.y, tid = threadIdx.x;
    const int32_t* ids = cand + (size_t) (s * c_stride + c_row) * kDspine2CandCap + blockIdx.x * kCandRows;
    const float4* x = f4(h + (size_t) (s * h_stride + h_row) * kN);
    float4 v[kQuads];
#pragma unroll
    for (int k = 0; k < kQuads; ++k) v[k] = x[k * kThreads + tid];
    int32_t id[kCandRows];
    float acc[kCandRows];
#pragma unroll
    for (int r = 0; r < kCandRows; ++r) {
        id[r] = ids[r];
        float a = 0.0f;
        if constexpr (Q6K) {
            if (id[r] >= 0) {
                const uint16_t* row = head + (size_t) id[r] * (kN / 256 * kQ6kBlock);
#pragma unroll
                for (int k = 0; k < kQuads; ++k) {
                    const int i = 4 * (k * kThreads + tid);
                    const float4 w = q6k_quad(row + i / 256 * kQ6kBlock, i % 256);
                    a = fmaf(w.x, v[k].x, a);
                    a = fmaf(w.y, v[k].y, a);
                    a = fmaf(w.z, v[k].z, a);
                    a = fmaf(w.w, v[k].w, a);
                }
            }
        } else if (id[r] >= 0) {
            const uint2* row = reinterpret_cast<const uint2*>(head + (size_t) id[r] * kN);
#pragma unroll
            for (int k = 0; k < kQuads; ++k) {
                const uint2 w = row[k * kThreads + tid];
                a = fmaf(bf16f(w.x & 0xffffu), v[k].x, a);
                a = fmaf(bf16f(w.x >> 16), v[k].y, a);
                a = fmaf(bf16f(w.y & 0xffffu), v[k].z, a);
                a = fmaf(bf16f(w.y >> 16), v[k].w, a);
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        acc[r] = a;
    }
    if ((tid & 31) < kCandRows) {
        const int r = tid & 31;
        float a = acc[0];
#pragma unroll
        for (int q = 1; q < kCandRows; ++q) a = r == q ? acc[q] : a;
        red[tid >> 5][r] = a;
    }
    __syncthreads();
    if (tid < kCandRows) {
        float a = 0.0f;
#pragma unroll
        for (int w = 0; w < kThreads / 32; ++w) a += red[w][tid];
        score[(size_t) s * kDspine2CandCap + blockIdx.x * kCandRows + tid] =
            ids[tid] >= 0 ? a : __int_as_float(0xff800000);
    }
}

// ---- draw -------------------------------------------------------------------------------------------------------------

constexpr int kPickWarps = 4;
constexpr int kPickPerLane = kDspine2CandCap / (kPickWarps * 32);
static_assert(kPickPerLane * kPickWarps * 32 == kDspine2CandCap);
static_assert(kDsparkQMax == 64);
constexpr uint32_t kAllLanes = 0xffffffffu;

// A candidate as an integer: the larger comes first, by score, then by smaller token.  0 is no candidate.
using PickKey = unsigned long long;
__device__ __forceinline__ PickKey pick_key(float v, int32_t id) {
    if (id < 0 || !(v > __int_as_float(0xff800000))) return 0;
    const uint32_t o = order_key(v);
    return (PickKey) (o == 0x7fffffffu ? 0x80000000u : o) << 32 | (uint32_t) ~id;   // -0 is as large as 0
}
__device__ __forceinline__ int32_t pick_id(PickKey k) { return k ? (int32_t) ~(uint32_t) k : 0; }
__device__ __forceinline__ float pick_score(PickKey k) {
    const uint32_t o = (uint32_t) (k >> 32);
    return k ? __uint_as_float(o & 0x80000000u ? o ^ 0x80000000u : ~o) : 0.0f;
}

__device__ __forceinline__ PickKey mirrored(PickKey k) { return __shfl_xor_sync(kAllLanes, k, 31); }
/// The larger or the smaller of the lane's key and that of lane ^ x.
__device__ __forceinline__ PickKey pick_exchange(PickKey k, int x, bool larger) {
    const PickKey o = __shfl_xor_sync(kAllLanes, k, x);
    return larger ? max(k, o) : min(k, o);
}
/// Rows of 32 keys, one a lane, each rising and then falling or the reverse: sorted, the largest in lane 0.
template <int N>
__device__ __forceinline__ void sort_bitonic(PickKey (&k)[N], int from = 16) {
#pragma unroll
    for (int d = from; d > 0; d >>= 1)
#pragma unroll
        for (int j = 0; j < N; ++j) k[j] = pick_exchange(k[j], d, (threadIdx.x & d) == 0);
}
/// The first 64 of two sorted lists of 64, sorted: `a` holds one list, r0 and r1 are the other from its end.
__device__ __forceinline__ void merge_first64(PickKey (&a)[2], PickKey r0, PickKey r1) {
    const PickKey x = max(a[0], r0), y = max(a[1], r1);
    a[0] = max(x, y);
    a[1] = min(x, y);
    sort_bitonic(a);
}

/// The first 64 of the warp's keys, sorted: lane l has the l-th in top[0] and the (32 + l)-th in top[1].
__device__ __forceinline__ void warp_first64(PickKey (&k)[kPickPerLane], PickKey (&top)[2]) {
    static_assert(kPickPerLane == 9);
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
#pragma unroll
        for (int j = 0; j < 9; ++j) k[j] = pick_exchange(k[j], size - 1, (threadIdx.x & (size >> 1)) == 0);
        sort_bitonic(k, size >> 2);
    }
    PickKey l[4][2];   // rows 0 to 7 as four sorted lists of 64
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const PickKey a = k[2 * i], r = mirrored(k[2 * i + 1]);
        l[i][0] = max(a, r);
        l[i][1] = min(a, r);
        sort_bitonic(l[i]);
    }
    merge_first64(l[0], mirrored(l[1][1]), mirrored(l[1][0]));
    merge_first64(l[2], mirrored(l[3][1]), mirrored(l[3][0]));
    merge_first64(l[0], mirrored(l[2][1]), mirrored(l[2][0]));
    merge_first64(l[0], 0, mirrored(k[8]));
    top[0] = l[0][0];
    top[1] = l[0][1];
}

/// Running sums over the 64 values in list order; returns the sum of all.
__device__ __forceinline__ PickKey running_sums(const PickKey (&v)[2], PickKey (&upto)[2]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        upto[i] = v[i];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const PickKey below = __shfl_up_sync(kAllLanes, upto[i], o);
            if ((int) (threadIdx.x & 31) >= o) upto[i] += below;
        }
    }
    upto[1] += __shfl_sync(kAllLanes, upto[0], 31);
    return __shfl_sync(kAllLanes, upto[1], 31);
}

/// One warp's draw from a sorted list: top_k, then top_p and min_p at temperature 1, then the softmax at the request's
/// temperature, the sampler's order.  Probabilities are fp32 and sums are integers, so no sum depends on its order; the
/// first probability is 1 less the others, and the token is drawn from the probabilities as they are stored.
__device__ __forceinline__ void draw_first64(const PickKey (&top)[2], const DsparkDrawMeta& m, int k, int step,
                                             int32_t* __restrict__ tok, int32_t* __restrict__ q_ids,
                                             float* __restrict__ q_p, float* __restrict__ conf) {
    constexpr float kWeightOne = 72057594037927936.0f;   // 2^56: 64 of them fit
    constexpr float kProbOne = 4611686018427387904.0f;   // 2^62: an fp32 probability of 2^-39 or more is exact
    constexpr float kFull = 18446744073709551616.0f;     // 2^64
    const int lane = threadIdx.x & 31;
    const float v0 = __shfl_sync(kAllLanes, pick_score(top[0]), 0);
    float v[2], q[2];
    bool keep[2];
    PickKey w[2], upto[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int rank = 32 * i + lane;
        v[i] = pick_score(top[i]) - v0;
        keep[i] = rank == 0 || (rank < k && top[i] != 0);
        w[i] = keep[i] ? (PickKey) (expf(v[i]) * kWeightOne) : 0;
    }
    if (m.top_p < 1.0f) {
        const PickKey all = running_sums(w, upto), enough = __umul64hi((PickKey) (fmaxf(m.top_p, 0.0f) * kFull), all);
#pragma unroll
        for (int i = 0; i < 2; ++i) keep[i] = keep[i] && (upto[i] - w[i] < enough || 32 * i + lane < max(m.min_keep, 1));
    }
    const float least = m.min_p > 0.0f ? logf(m.min_p) : __int_as_float(0xff800000);
    const float inv_t = 1.0f / m.temperature;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        keep[i] = keep[i] && (v[i] >= least || 32 * i + lane == 0);
        w[i] = keep[i] ? (PickKey) (expf(v[i] * inv_t) * kWeightOne) : 0;
    }
    const float all = (float) running_sums(w, upto);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        q[i] = (float) w[i] / all;
        w[i] = 32 * i + lane == 0 ? 0 : (PickKey) (q[i] * kProbOne);
    }
    const PickKey rest = running_sums(w, upto);
    const float q0 = (float) ((PickKey) kProbOne - rest) / kProbOne;   // the largest of at most 64, so well above 0
    const PickKey first = (PickKey) (q0 * kProbOne);
    if (lane == 0) q[0] = q0;

    const float u = kernels::philox_uniform(m.seed, (uint64_t) (m.pos + 1 + step), kernels::kPhiloxDraft);
    const PickKey at = __umul64hi((PickKey) (u * kFull), first + rest);
    const uint32_t past0 = __ballot_sync(kAllLanes, first + upto[0] > at);
    const uint32_t past1 = __ballot_sync(kAllLanes, first + upto[1] > at);
    const int drawn = past0 ? __ffs(past0) - 1 : 31 + __ffs(past1);
    if (lane == (drawn & 31)) *tok = pick_id(drawn < 32 ? top[0] : top[1]);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        q_ids[32 * i + lane] = keep[i] ? pick_id(top[i]) : -1;
        q_p[32 * i + lane] = keep[i] ? q[i] : 0.0f;
    }
    if (lane == 0) *conf = q0;
}

/// The candidates a draw keeps: top_k, at most the proposal's room.
__device__ __forceinline__ int list_length(int32_t top_k) { return top_k > 0 && top_k < kDsparkQMax ? top_k : kDsparkQMax; }

// One block a session.  Every step orders by (larger score, smaller token), so the order of the list does not matter.
__global__ void __launch_bounds__(kPickWarps * 32)
k_pick(const float* __restrict__ score, const int32_t* __restrict__ cand, int c_stride, int c_row,
       const DsparkDrawMeta* __restrict__ meta, int step, int rows, int32_t* __restrict__ tok, int32_t* __restrict__ q_ids,
       float* __restrict__ q_p, float* __restrict__ conf) {
    __shared__ PickKey lists[kPickWarps][64];
    __shared__ PickKey part[kPickWarps];
    const int s = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const DsparkDrawMeta m = meta[s];
    const int32_t* ids = cand + (size_t) (s * c_stride + c_row) * kDspine2CandCap;
    const size_t row = (size_t) (s * rows + step);
    tok += s * kDspine2Tok + step + 1;
    q_ids += row * kDsparkQMax;
    q_p += row * kDsparkQMax;
    conf += row;

    PickKey key[kPickPerLane];
#pragma unroll
    for (int j = 0; j < kPickPerLane; ++j) {
        const int i = j * kPickWarps * 32 + tid;
        key[j] = pick_key(score[(size_t) s * kDspine2CandCap + i], ids[i]);
    }
    if (m.temperature > 0.0f) {
        PickKey top[2];
        warp_first64(key, top);
        // the upper half of the warps hand their lists to the lower half, until warp 0 has the first 64 of all
#pragma unroll
        for (int half = kPickWarps / 2; half > 0; half >>= 1) {
            if (warp >= half && warp < 2 * half) {
                lists[warp][lane] = top[0];
                lists[warp][32 + lane] = top[1];
            }
            __syncthreads();
            if (warp < half) merge_first64(top, lists[warp + half][63 - lane], lists[warp + half][31 - lane]);
        }
        if (warp == 0) draw_first64(top, m, list_length(m.top_k), step, tok, q_ids, q_p, conf);
        return;
    }

    PickKey best = key[0];
#pragma unroll
    for (int j = 1; j < kPickPerLane; ++j) best = max(best, key[j]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) best = pick_exchange(best, o, true);
    if (lane == 0) lists[warp][0] = best;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < kPickWarps; ++w) best = max(best, lists[w][0]);
    if (tid == 0) *tok = pick_id(best);
    if (tid < kDsparkQMax) {
        q_ids[tid] = tid == 0 ? pick_id(best) : -1;
        q_p[tid] = tid == 0 ? 1.0f : 0.0f;
    }
    // the softmax of the list at temperature 1, summed as integers: the same value in any order of the list
    const float top = pick_score(best);
    constexpr float kOne = 1099511627776.0f;   // 2^40
    PickKey sum = 0;
#pragma unroll
    for (int j = 0; j < kPickPerLane; ++j)
        if (key[j]) sum += (PickKey) (expf(pick_score(key[j]) - top) * kOne);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(kAllLanes, sum, o);
    if (lane == 0) part[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        PickKey all = 0;
        for (int w = 0; w < kPickWarps; ++w) all += part[w];
        *conf = all ? (float) ((double) kOne / (double) all) : 0.0f;
    }
}

}  // namespace

void dspine2_aux_norm(const float* aux, const float* w, int n_rows, float eps, float* out, void* stream) {
    k_aux_norm<<<dim3(4, n_rows), kThreads, 0, (cudaStream_t) stream>>>(aux, w, eps, out);
    check("dspine2_aux_norm");
}

void dspine2_aux_act(const float* a, const float* g, const float* bias, int n_rows, int width, float* out, void* stream) {
    if (width % kThreads != 0) basalt::throw_invalid("dspine2_aux_act: width");
    k_aux_act<<<dim3(width / kThreads, n_rows), kThreads, 0, (cudaStream_t) stream>>>(a, g, bias, width, out);
    check("dspine2_aux_act");
}

void dspine2_fuse(const float* h, const float* up, int n_rows, float* fused, float* last, void* stream) {
    k_fuse<<<dim3(kN / kThreads, n_rows), kThreads, 0, (cudaStream_t) stream>>>(h, up, n_rows, fused, last);
    check("dspine2_fuse");
}

void dspine2_inputs(const Dspine2SlotMeta* meta, const float* emb, const float* prev_store, int n_slots, int rows,
                    const Dspine2Inputs& out, void* stream) {
    k_inputs<<<dim3(kN / kThreads, n_slots), kThreads, 0, (cudaStream_t) stream>>>(meta, emb, prev_store, rows, out);
    check("dspine2_inputs");
}

void dspine2_entry_norms(const float* raw0, const float* prev, const float* valid, const float* e1, const float* h1,
                         const float* e2, const float* h2, int n_slots, float eps, float* eh1, float* eh2, float* rms,
                         void* stream) {
    k_entry_norms<<<n_slots, kThreads, 0, (cudaStream_t) stream>>>(raw0, prev, valid, e1, h1, e2, h2, eps, eh1, eh2, rms);
    check("dspine2_entry_norms");
}

void dspine2_slot0(const float* raw0, const float* eh, const float* gate, const float* valid, int n_slots, int rows,
                   float* row0, float* rms, void* stream) {
    k_slot0<<<n_slots, kThreads, 0, (cudaStream_t) stream>>>(raw0, eh, gate, valid, rows, row0, rms);
    check("dspine2_slot0");
}

void dspine2_slot_latents(const float* down, int n_slots, int groups, float* lat, void* stream) {
    const int width = kSlotGroups * kDspine2Latent;
    k_slot_latents<<<dim3(width / kThreads, n_slots), kThreads, 0, (cudaStream_t) stream>>>(down, groups, lat);
    check("dspine2_slot_latents");
}

void dspine2_slots(const float* mask, const float* slot_embed, const float* up, const float* rms_fused,
                   const float* rms_raw, int n_slots, int rows, float* cur, float* x, void* stream) {
    k_slots<<<dim3(kQuads, n_slots * rows), kThreads, 0, (cudaStream_t) stream>>>(mask, slot_embed, up, rms_fused, rms_raw,
                                                                                  rows, cur, x);
    check("dspine2_slots");
}

void dspine2_group(const int32_t* ids, int rows, int k, const void* experts, size_t stride, const Dspine2Groups& out,
                   void* stream) {
    if (rows < 1 || k < 1 || rows * k > kMaxPairs) basalt::throw_invalid("dspine2_group: shape");
    k_group<<<1, kThreads, 0, (cudaStream_t) stream>>>(ids, rows * k, k, reinterpret_cast<unsigned long long>(experts), stride,
                                                      out);
    check("dspine2_group");
}

size_t dspine2_topk_workspace_bytes() { return kDspine2ScoreCols * (sizeof(TopkState) + kHistBins * sizeof(uint32_t)); }

void dspine2_topk(const float* y, int n_vocab, int n_cols, int32_t* cand, void* workspace, void* stream) {
    if (n_cols < 1 || n_cols > kDspine2ScoreCols || n_vocab < kDspine2TopK) basalt::throw_invalid("dspine2_topk: shape");
    const auto s = (cudaStream_t) stream;
    auto* st = static_cast<TopkState*>(workspace);
    auto* hist = reinterpret_cast<uint32_t*>(st + kDspine2ScoreCols);
    const dim3 parts(kTopkParts, (unsigned) n_cols);
    for (int d = 0; d < kDigits; ++d) {
        k_topk_count<<<parts, kTopkThreads, 0, s>>>(y, n_vocab, d, st, hist);
        k_topk_digit<<<(unsigned) n_cols, kThreads, 0, s>>>(d, kDspine2TopK, st, hist, cand);
    }
    k_topk_take<<<parts, kTopkThreads, 0, s>>>(y, n_vocab, st, cand);
    check("dspine2_topk");
}

void dspine2_tail_embed(const uint16_t* emb, int n_vocab, const int32_t* tok, int step, const float* w, int n_slots,
                        float eps, void* x_q8_1, void* stream) {
    k_tail_embed<<<n_slots, kThreads, 0, (cudaStream_t) stream>>>(emb, n_vocab, tok, step, w, eps,
                                                                 static_cast<kernels::Q81Fm*>(x_q8_1));
    check("dspine2_tail_embed");
}

void dspine2_tail_act(const float* gh, const float* uh, int h_stride, int h_row, const float* ge, const float* ue,
                      int n_slots, void* x_q8_1, void* stream) {
    k_tail_act<<<n_slots, kThreads, 0, (cudaStream_t) stream>>>(gh, uh, h_stride, h_row, ge, ue,
                                                               static_cast<kernels::Q81Fm*>(x_q8_1));
    check("dspine2_tail_act");
}

void dspine2_tail_state(const float* h, int h_stride, int h_row, const float* d, float scale, int n_slots, float* out,
                        void* stream) {
    k_tail_state<<<n_slots, kThreads, 0, (cudaStream_t) stream>>>(h, h_stride, h_row, d, scale, out);
    check("dspine2_tail_state");
}

void dspine2_cand_scores(const void* head, bool q6k, const int32_t* cand, int c_stride, int c_row, const float* h, int h_stride,
                         int h_row, int n_slots, float* score, void* stream) {
    const auto kernel = q6k ? k_cand_scores<true> : k_cand_scores<false>;
    kernel<<<dim3(kDspine2CandCap / kCandRows, n_slots), kThreads, 0, (cudaStream_t) stream>>>(
        static_cast<const uint16_t*>(head), cand, c_stride, c_row, h, h_stride, h_row, score);
    check("dspine2_cand_scores");
}

void dspine2_pick(const float* score, const int32_t* cand, int c_stride, int c_row, const DsparkDrawMeta* meta, int step,
                  int n_slots, int rows, int32_t* tok, int32_t* q_ids, float* q_p, float* conf, void* stream) {
    k_pick<<<n_slots, kPickWarps * 32, 0, (cudaStream_t) stream>>>(score, cand, c_stride, c_row, meta, step, rows, tok, q_ids,
                                                                 q_p, conf);
    check("dspine2_pick");
}

void dspine2_preload_kernels() {
    dspine2_preload_key_kernels();
    cudaFuncAttributes a{};
    (void) cudaFuncGetAttributes(&a, k_aux_norm);
    (void) cudaFuncGetAttributes(&a, k_aux_act);
    (void) cudaFuncGetAttributes(&a, k_fuse);
    (void) cudaFuncGetAttributes(&a, k_inputs);
    (void) cudaFuncGetAttributes(&a, k_entry_norms);
    (void) cudaFuncGetAttributes(&a, k_slot0);
    (void) cudaFuncGetAttributes(&a, k_slot_latents);
    (void) cudaFuncGetAttributes(&a, k_slots);
    (void) cudaFuncGetAttributes(&a, k_group);
    (void) cudaFuncGetAttributes(&a, k_topk_count);
    (void) cudaFuncGetAttributes(&a, k_topk_digit);
    (void) cudaFuncGetAttributes(&a, k_topk_take);
    (void) cudaFuncGetAttributes(&a, k_tail_embed);
    (void) cudaFuncGetAttributes(&a, k_tail_act);
    (void) cudaFuncGetAttributes(&a, k_tail_state);
    (void) cudaFuncGetAttributes(&a, k_cand_scores<false>);
    (void) cudaFuncGetAttributes(&a, k_cand_scores<true>);
    (void) cudaFuncGetAttributes(&a, k_pick);
    (void) cudaGetLastError();
}

}  // namespace basalt::models::deepseek41
