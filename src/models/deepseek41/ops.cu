// src/models/deepseek41/ops.cu - small device helpers for the DeepSeek layer loop.
#include "models/deepseek41/ops.hpp"

#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/models/deepseek41/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>

namespace basalt::models::deepseek41 {
namespace {

struct Q81Block {
    __half2 ds;
    int8_t qs[32];
};

__global__ void k_add(const float* a, const float* b, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void k_late_inject(float* x, const float* d, float w0, float w1, float w2, float w3, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] += w0 * d[i];
    x[n + i] += w1 * d[i];
    x[2 * n + i] += w2 * d[i];
    x[3 * n + i] += w3 * d[i];
}

__global__ void k_wsum(const float* rows, const float* w, int n_rows, int n, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.f;
    for (int k = 0; k < n_rows; ++k) s += w[k] * rows[(size_t) k * n + i];
    out[i] = s;
}

__global__ void k_wsum_ptrs(RowPtrs r, const float* w, int n_rows, int n, float* out, const float* add) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = k < n_rows ? r.p[k][i] : 0.f;   // all loads in flight before the sum
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k)
        if (k < n_rows) s += w[k] * v[k];
    out[i] = add ? s + add[i] : s;
}

__global__ void k_wsum_window(WindowRowPtrs r, const float* w, int n_rows, int n, float* out, const float* add) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int t = blockIdx.y;
    float v[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = k < n_rows ? r.p[t * n_rows + k][i] : 0.f;
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k)
        if (k < n_rows) s += w[t * n_rows + k] * v[k];
    out[(size_t) t * n + i] = add ? s + add[(size_t) t * n + i] : s;
}

__global__ void k_copy_words(const int* src, int* dst, int n) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

template <int N>
struct PutWords {
    int w[N];
};

template <int N>
__global__ void k_put_words(const PutWords<N> s, int* dst, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = s.w[i];
}

__global__ void k_copy_rows(const float4* __restrict__ src, float4* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void k_stage_rows_q8_1(const float* __restrict__ x, float* __restrict__ dst_host,
                                  Q81Block* __restrict__ dst_q8, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float xi = x[i];
    dst_host[i] = xi;
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = kernels::q8_1_finite(amax / 127.0f);
    const int8_t q = kernels::q8_1_quant(xi, d, amax);
    const int ib = i >> 5, iqs = i & 31;
    dst_q8[ib].qs[iqs] = q;
    if (iqs == 0) dst_q8[ib].ds = kernels::q8_1_ds(d, sum);
}

__device__ __forceinline__ void broadcast_streams_block(const float4* __restrict__ src, float4* __restrict__ dst,
                                                        int n4, int bx, int tx, int bdim, int t) {
    const int i = bx * bdim + tx;
    if (i >= n4) return;
    const float4 v = src[(size_t) t * n4 + i];
    float4* row = dst + (size_t) t * kHcMult * n4;
#pragma unroll
    for (int s = 0; s < kHcMult; ++s) row[(size_t) s * n4 + i] = v;
}

__global__ void k_broadcast_streams(const float4* __restrict__ src, float4* __restrict__ dst, int n4) {
    broadcast_streams_block(src, dst, n4, blockIdx.x, threadIdx.x, blockDim.x, blockIdx.y);
}

constexpr int kArgmaxBlocks = 64;
constexpr int kArgmaxBatch = 8;
struct ArgmaxWs {
    float val[kArgmaxBlocks];
    int idx[kArgmaxBlocks];
    unsigned done;
};

// First largest value wins on ties (lowest index), as a sequential scan with a strict > does.
__device__ __forceinline__ bool better(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }

// Each block scans a strided slice of one row; the last block to finish reduces the block results.
__device__ __forceinline__ void argmax_row_stage(const float* x, int n, int* out, ArgmaxWs* ws, int bx, int gdx,
                                                 int tx, int bdx) {
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ bool last;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = bx * bdx + tx; i < n; i += gdx * bdx)
        if (better(x[i], i, bv, bi)) bv = x[i], bi = i;
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) bv = ov, bi = oi;
    }
    if ((tx & 31) == 0) sv[tx >> 5] = bv, si[tx >> 5] = bi;
    __syncthreads();
    if (tx < 32) {
        const int nw = bdx >> 5;
        bv = tx < nw ? sv[tx] : -INFINITY;
        bi = tx < nw ? si[tx] : 0x7fffffff;
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (better(ov, oi, bv, bi)) bv = ov, bi = oi;
        }
        if (tx == 0) {
            ws->val[bx] = bv;
            ws->idx[bx] = bi;
            __threadfence();
            last = atomicInc(&ws->done, gdx - 1) == (unsigned) (gdx - 1);
        }
    }
    __syncthreads();
    if (!last || tx >= 32) return;
    __threadfence();
    bv = -INFINITY;
    bi = 0x7fffffff;
    for (int b = tx; b < gdx; b += 32) {
        const float v = *(volatile float*) &ws->val[b];
        const int i = *(volatile int*) &ws->idx[b];
        if (better(v, i, bv, bi)) bv = v, bi = i;
    }
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) bv = ov, bi = oi;
    }
    if (tx == 0) *out = bi == 0x7fffffff ? 0 : bi;
}

__global__ void k_argmax(const float* x, int n, int* out, ArgmaxWs* ws) {
    argmax_row_stage(x, n, out, ws, (int) blockIdx.x, (int) gridDim.x, (int) threadIdx.x, (int) blockDim.x);
}

__global__ void k_argmax_rows(const float* x, int n, int* out, ArgmaxWs* ws) {
    const int r = (int) blockIdx.y;
    argmax_row_stage(x + (size_t) r * n, n, out + r, ws + r, (int) blockIdx.x, (int) gridDim.x, (int) threadIdx.x,
                     (int) blockDim.x);
}

}  // namespace

size_t argmax_workspace_bytes() { return (size_t) kArgmaxBatch * sizeof(ArgmaxWs); }

void argmax_index(const float* x, int n, int32_t* out, void* ws, void* stream) {
    k_argmax<<<kArgmaxBlocks, 256, 0, (cudaStream_t) stream>>>(x, n, out, (ArgmaxWs*) ws);
}

void weighted_sum_window(const WindowRowPtrs& rows, const float* w, int n_tokens, int n_rows, int n, float* out,
                         void* stream, const float* add) {
    k_wsum_window<<<dim3((n + 255) / 256, n_tokens), 256, 0, (cudaStream_t) stream>>>(rows, w, n_rows, n, out, add);
}

__global__ void k_wait_number(const volatile uint32_t* word, const uint32_t* from, int add) {
    const uint32_t want = *from + (uint32_t) add;
    while ((int32_t) (*word - want) < 0) {
        const long long t = clock64();
        while (clock64() - t < 200) {}   // some 70 ns between two looks over the bus
    }
    __threadfence_system();
}
void wait_number(const uint32_t* word, const uint32_t* from, int add, void* stream) { k_wait_number<<<1, 1, 0, (cudaStream_t) stream>>>(word, from, add); }

__global__ void k_raise_number(volatile uint32_t* word, const uint32_t* from, int add) {
    __threadfence_system();
    *word = *from + (uint32_t) add;
    __threadfence_system();
}
void raise_number(uint32_t* word, const uint32_t* from, int add, void* stream) { k_raise_number<<<1, 1, 0, (cudaStream_t) stream>>>(word, from, add); }

__global__ void k_mark_broken_rows(const float* x, int n, unsigned long long* mask) {
    bool bad = false;
    for (int i = threadIdx.x; i < n; i += blockDim.x) bad = bad || !isfinite(x[(size_t) blockIdx.x * n + i]);
    if (__syncthreads_or(bad) && threadIdx.x == 0) atomicOr(mask, 1ull << blockIdx.x);
}
void mark_broken_rows(const float* x, int n_rows, int n, unsigned long long* mask, void* stream) {
    if (n_rows > 0) k_mark_broken_rows<<<std::min(n_rows, 64), 256, 0, (cudaStream_t) stream>>>(x, n, mask);
}

__global__ void k_row_sizes(WindowRowPtrs rows, const float* w, int N, int n, const float* out, float* host) {
    const int r = blockIdx.x;
    const float* const x = r < N ? rows.p[r] : out + (size_t) (r - N) * n;
    __shared__ float s_sum[256];
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) s += x[i] * x[i];
    s_sum[threadIdx.x] = s;
    for (int h = 128; h > 0; h >>= 1) {
        __syncthreads();
        if (threadIdx.x < h) s_sum[threadIdx.x] += s_sum[threadIdx.x + h];
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    host[r < N ? r : r + N] = s_sum[0];
    if (r < N) host[N + r] = w[r];
}
void row_sizes(const WindowRowPtrs& rows, const float* w, int n_tokens, int k, int n, const float* out, float* host, void* stream) {
    k_row_sizes<<<n_tokens * k + n_tokens, 256, 0, (cudaStream_t) stream>>>(rows, w, n_tokens * k, n, out, host);
}

__global__ void k_count_differing(const uint32_t* a, const uint32_t* b, int n, unsigned long long* counts) {
    unsigned long long d = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) d += a[i] != b[i];
    if (d) atomicAdd(&counts[0], d);
    if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(&counts[1], (unsigned long long) n);
}
void count_differing(const void* a, const void* b, int n, unsigned long long* counts, void* stream) {
    k_count_differing<<<16, 256, 0, (cudaStream_t) stream>>>((const uint32_t*) a, (const uint32_t*) b, n, counts);
}

// one block, a thread an entry
__global__ void k_card_plan(const int* ids, kernels::ResidentTabs held, const unsigned long long* addr, int n, int k, CardPlan* p) {
    __shared__ int s_id[CardPlan::kMax], s_first[CardPlan::kMax];   // the expert (-1: not the card's), and the first entry that names it
    const int me = threadIdx.x;
    if (me >= CardPlan::kMax) return;
    const int e = me < n ? ids[me] : -1, id = e >= 0 && held.where(e) == 0 ? e : -1;
    s_id[me] = id;
    __syncthreads();
    int f = me;
    for (int j = 0; j < me; ++j)
        if (s_id[j] == id) { f = j; break; }
    s_first[me] = id >= 0 ? f : -1;
    __syncthreads();
    if (id >= 0) {
        int at = 0, group = 0, before = 0;
        for (int j = 0; j < n; ++j) {
            const int q = s_first[j];
            if (q < 0) continue;
            at += q < f || (q == f && j < me);
            before += q < f;
            group += q == j && j < f;
        }
        p->dst[at] = me;
        p->tok[at] = me / k;
        if (f == me) p->ptr[group] = addr[id], p->start[group] = before;
    }
    if (me == 0) {
        int groups = 0, entries = 0;
        for (int j = 0; j < n; ++j) entries += s_first[j] >= 0, groups += s_first[j] == j;
        p->start[groups] = entries;
        p->ng = groups;
    }
}

void make_card_plan(const int32_t* ids, const kernels::ResidentTabs& held, const unsigned long long* addr, int n, int k, CardPlan* plan, void* stream) {
    k_card_plan<<<1, CardPlan::kMax, 0, (cudaStream_t) stream>>>(ids, held, addr, n, k, plan);
}

__global__ void k_wsum_choices(const int* ids, kernels::ResidentTabs held, const float* card_rows, const float* host_rows, const float* w, int n_rows, int n, float* out,
                               const float* add) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int t = blockIdx.y;
    float v[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int r = t * n_rows + k, e = k < n_rows ? ids[r] : -1;
        v[k] = e < 0 ? 0.f : (held.where(e) == 0 ? card_rows : host_rows)[(size_t) r * n + i];
    }
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k)
        if (k < n_rows) s += w[t * n_rows + k] * v[k];
    out[(size_t) t * n + i] = add ? s + add[(size_t) t * n + i] : s;
}

void weighted_sum_choices(const int32_t* ids, const kernels::ResidentTabs& held, const float* card_rows, const float* host_rows, const float* w, int n_tokens,
                          int n_rows, int n, float* out, void* stream, const float* add) {
    k_wsum_choices<<<dim3((unsigned) std::max(1, (n + 255) / 256), n_tokens), 256, 0, (cudaStream_t) stream>>>(ids, held, card_rows, host_rows, w, n_rows, n, out, add);
}

__global__ void k_wsum_late(const int* ids, kernels::ResidentTabs held, const float* card_rows, const float* host_rows, const float* w, float* pend, const float* was,
                            const float* late_rows, float most, int n_rows, int n, float* out, const float* add, unsigned in_time) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int t = blockIdx.y;
    float v[8], u[8], wu[8], sum = 0.f;
    for (int k = 0; k < n_rows; ++k) sum += w[t * n_rows + k];   // as comes_late
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int r = t * n_rows + k, e = k < n_rows ? ids[r] : -1, at = e < 0 ? 2 : held.where(e);
        const bool later = e >= 0 && at == 1 && pend != nullptr && w[r] < most * sum && !(t < 32 && (in_time >> t & 1u));
        if (i == 0 && k < n_rows && pend != nullptr) pend[r] = later ? w[r] : 0.f;
        v[k] = e < 0 || later ? 0.f : (at == 0 ? card_rows : host_rows)[(size_t) r * n + i];
        wu[k] = k < n_rows && was != nullptr ? was[r] : 0.f;
        u[k] = wu[k] != 0.f ? late_rows[(size_t) r * n + i] : 0.f;
    }
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k)
        if (k < n_rows) s += w[t * n_rows + k] * v[k];
#pragma unroll
    for (int k = 0; k < 8; ++k) s += wu[k] * u[k];
    out[(size_t) t * n + i] = add ? s + add[(size_t) t * n + i] : s;
}

void weighted_sum_late(const int32_t* ids, const kernels::ResidentTabs& held, const float* card_rows, const float* host_rows, const float* w, float* pend,
                       const float* was, const float* late_rows, float most, int n_tokens, int n_rows, int n, float* out, void* stream, const float* add, uint32_t in_time) {
    k_wsum_late<<<dim3((unsigned) std::max(1, (n + 255) / 256), n_tokens), 256, 0, (cudaStream_t) stream>>>(ids, held, card_rows, host_rows, w, pend, was, late_rows, most, n_rows, n,
                                                                                                                out, add, in_time);
}

__global__ void k_add_late(LateRows r, int n_rows, int n, float* x) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int t = blockIdx.y;
    float v[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = k < n_rows && r.p[t * n_rows + k] != nullptr ? r.p[t * n_rows + k][i] : 0.f;
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k)
        if (k < n_rows) s += r.w[t * n_rows + k] * v[k];
    x[(size_t) t * n + i] += s;
}

void add_late_rows(const LateRows& rows, int n_tokens, int n_rows, int n, float* x, void* stream) {
    k_add_late<<<dim3((n + 255) / 256, n_tokens), 256, 0, (cudaStream_t) stream>>>(rows, n_rows, n, x);
}

__global__ void k_stage_routes(const int* ids, const float* w, int* to_ids, float* to_w, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) to_w[i] = w[i];
    __threadfence_system();
    for (int i = threadIdx.x; i < n; i += blockDim.x) to_ids[i] = ids[i];
}

void stage_routes(const int32_t* ids, const float* w, int32_t* to_ids, float* to_w, int n, void* stream) {
    k_stage_routes<<<1, 64, 0, (cudaStream_t) stream>>>(ids, w, to_ids, to_w, n);
}

// lab: one block a row; the row's largest value, then the sum of the others' chances against it.
__global__ void k_row_sure(const float* x, int n, float* out) {
    __shared__ float s[32];
    const int r = (int) blockIdx.x, tx = (int) threadIdx.x, nt = (int) blockDim.x, warps = nt / 32;
    const float* v = x + (size_t) r * n;
    float m = -INFINITY;
    for (int i = tx; i < n; i += nt) m = fmaxf(m, v[i]);
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, o));
    if (tx % 32 == 0) s[tx / 32] = m;
    __syncthreads();
    m = s[0];
    for (int w = 1; w < warps; ++w) m = fmaxf(m, s[w]);
    __syncthreads();
    float z = 0.0f;
    for (int i = tx; i < n; i += nt) z += expf(v[i] - m);
    for (int o = 16; o; o >>= 1) z += __shfl_down_sync(0xffffffffu, z, o);
    if (tx % 32 == 0) s[tx / 32] = z;
    __syncthreads();
    if (tx != 0) return;
    z = 0.0f;
    for (int w = 0; w < warps; ++w) z += s[w];
    out[r] = 1.0f / z;
}

void row_sure(const float* x, int n_rows, int n, float* out, void* stream) {
    if (n_rows > 0) k_row_sure<<<(unsigned) n_rows, 1024, 0, (cudaStream_t) stream>>>(x, n, out);
}

void argmax_rows(const float* x, int n_rows, int n, int32_t* out, void* ws, void* stream) {
    if (n_rows <= 0) return;
    if (n_rows == 1) {
        argmax_index(x, n, out, ws, stream);
        return;
    }
    for (int r0 = 0; r0 < n_rows; r0 += kArgmaxBatch) {
        const int nr = std::min(kArgmaxBatch, n_rows - r0);
        k_argmax_rows<<<dim3(kArgmaxBlocks, (unsigned) nr), 256, 0, (cudaStream_t) stream>>>(
            x + (size_t) r0 * n, n, out + r0, (ArgmaxWs*) ws);
    }
}

__global__ void k_copy_spans(CopySpans s) {
    const int b = blockIdx.x / 4, part = blockIdx.x % 4;   // four blocks a span
    for (int i = part * 256 + threadIdx.x; i < s.words[b]; i += 1024) s.to[b][i] = s.from[b][i];
}

void copy_spans(const CopySpans& s, void* stream) {
    if (s.n > 0) k_copy_spans<<<(unsigned) (4 * s.n), 256, 0, (cudaStream_t) stream>>>(s);
}

void copy_words(const void* src, void* dst, int n_words, void* stream) {
    kernels::launch_pdl(k_copy_words, dim3(1), dim3(64), 0, (cudaStream_t) stream, (const int*) src, (int*) dst,
                        n_words);
}

void put_words(const void* src, void* dst, int n_words, void* stream) {
    if (n_words <= kPutWords) {
        PutWords<kPutWords> s{};
        std::memcpy(s.w, src, (size_t) n_words * 4);
        k_put_words<kPutWords><<<1, kPutWords, 0, (cudaStream_t) stream>>>(s, (int*) dst, n_words);
        return;
    }
    if (n_words <= kPutWordsMid) {
        PutWords<kPutWordsMid> s{};
        std::memcpy(s.w, src, (size_t) n_words * 4);
        k_put_words<kPutWordsMid><<<1, 1024, 0, (cudaStream_t) stream>>>(s, (int*) dst, n_words);
        return;
    }
    for (int w0 = 0; w0 < n_words; w0 += kPutWordsWide) {
        const int n = std::min(kPutWordsWide, n_words - w0);
        PutWords<kPutWordsWide> s;
        std::memcpy(s.w, (const int*) src + w0, (size_t) n * 4);
        k_put_words<kPutWordsWide><<<1, 1024, 0, (cudaStream_t) stream>>>(s, (int*) dst + w0, n);
    }
}

void copy_rows(const float* src, float* dst, int n, void* stream) {
    const int n4 = n / 4;
    k_copy_rows<<<(n4 + 255) / 256, 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<const float4*>(src),
                                                                      reinterpret_cast<float4*>(dst), n4);
}

void stage_rows_q8_1(const float* x, float* dst_host, void* dst_q8_1, int n_tokens, int n_embd, void* stream) {
    const int n = n_tokens * n_embd;
    if (n <= 0) return;
    k_stage_rows_q8_1<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(x, dst_host,
                                                                          static_cast<Q81Block*>(dst_q8_1), n);
}

void broadcast_streams(const float* src, float* dst, int n_tokens, int n_embd, void* stream) {
    if (n_tokens <= 0 || n_embd <= 0) return;
    const int n4 = n_embd / 4;
    k_broadcast_streams<<<dim3((n4 + 255) / 256, (unsigned) n_tokens), 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const float4*>(src), reinterpret_cast<float4*>(dst), n4);
}

void weighted_sum_row_ptrs(const RowPtrs& rows, const float* w, int n_rows, int n, float* out, void* stream,
                           const float* add) {
    k_wsum_ptrs<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(rows, w, n_rows, n, out, add);
}

void weighted_sum_rows(const float* rows, const float* w, int n_rows, int n, float* out, void* stream) {
    k_wsum<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(rows, w, n_rows, n, out);
}

void rms_norm(const float* x, const float* w, int n_tokens, int n, float eps, float* out, void* stream) {
    rms_norm_rows(x, w, n_tokens, n, eps, out, stream);
}

void add_inplace(float* out, const float* a, int n, void* stream) { add(out, a, out, n, stream); }

void late_inject(float* x, const float* d, const float* w, int n, void* stream) {
    k_late_inject<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(x, d, w[0], w[1], w[2], w[3], n);
}

void add(const float* a, const float* b, float* out, int n, void* stream) {
    k_add<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(a, b, out, n);
}

}  // namespace basalt::models::deepseek41
