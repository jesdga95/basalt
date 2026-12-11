// src/models/nemotronh/kernels/ops.cu - see ops.hpp.
//
// The selective scan keeps a head's state in registers for the whole window: a block per head, a thread per (p, 32 of
// the N state columns), the token's B, C and x shared, and the read of S C summed across the threads of one p by warp
// shuffles. The attention is a block per (row, head): each warp walks its share of the cells with an online softmax over
// the 128 values (four per lane), and the warps' partial sums are merged at the end.
#include "models/nemotronh/kernels/ops.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstring>

namespace basalt::models::nemotronh {
namespace {

__device__ __forceinline__ float silu(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float softplus(float x) { return x > 20.0f ? x : log1pf(__expf(x)); }

__global__ void k_mamba_conv(const float* __restrict__ in, int ld, const float* __restrict__ w, const float* __restrict__ bias,
                             const float* __restrict__ hist, float* __restrict__ out, int C, int K) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int t = blockIdx.y;
    float acc = bias ? bias[c] : 0.0f;
    for (int k = 0; k < K; ++k) {
        const int j = t - (K - 1) + k;
        const float x = j >= 0 ? in[(size_t) j * ld + c] : hist[(size_t) ((K - 1) + j) * C + c];
        acc = fmaf(w[(size_t) c * K + k], x, acc);
    }
    out[(size_t) t * C + c] = silu(acc);
}

__global__ void k_conv_hist_update(float* __restrict__ hist, const float* __restrict__ in, int ld, int T, int C, int K) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    for (int i = 0; i < K - 1; ++i) {   // ascending: an old row is read before anything overwrites it
        const int pos = T + i;          // in [hist ; window]
        hist[(size_t) i * C + c] = pos >= K - 1 ? in[(size_t) (pos - (K - 1)) * ld + c] : hist[(size_t) pos * C + c];
    }
}

template<int TPP>
__global__ void k_ssd_scan(const float* __restrict__ xbc, const float* __restrict__ dt_raw, int ld_dt, const float* __restrict__ A,
                           const float* __restrict__ D, const float* __restrict__ dt_bias, float* __restrict__ state,
                           float* __restrict__ y, int T, int H, int P, int G, int N, float* __restrict__ snap, int snap_row) {
    extern __shared__ float sh[];
    float* xs = sh;          // [P]
    float* bs = xs + P;      // [N]
    float* cs = bs + N;      // [N]
    __shared__ float dt_s;
    const int h = blockIdx.x, tid = threadIdx.x;
    const int p = tid / TPP, part = tid % TPP;
    const int g = h / (H / G);
    const int HP = H * P, CD = HP + 2 * G * N;
    float s[32];
    float* st = state + ((size_t) h * P + p) * N + part * 32;
#pragma unroll
    for (int j = 0; j < 32; ++j) s[j] = st[j];
    const float a = A[h], d = D[h], db = dt_bias[h];
    for (int t = 0; t < T; ++t) {
        const float* row = xbc + (size_t) t * CD;
        for (int i = tid; i < P; i += blockDim.x) xs[i] = row[h * P + i];
        for (int i = tid; i < N; i += blockDim.x) {
            bs[i] = row[HP + g * N + i];
            cs[i] = row[HP + G * N + g * N + i];
        }
        if (tid == 0) dt_s = softplus(dt_raw[(size_t) t * ld_dt + h] + db);
        __syncthreads();
        const float dt = dt_s, dA = __expf(dt * a), xp = xs[p], dx = dt * xp;
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int n = part * 32 + j;
            s[j] = fmaf(s[j], dA, dx * bs[n]);
            acc = fmaf(s[j], cs[n], acc);
        }
#pragma unroll
        for (int o = TPP / 2; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (part == 0) y[(size_t) t * HP + h * P + p] = fmaf(d, xp, acc);
        if (snap && t == snap_row) {
            float* sn = snap + ((size_t) h * P + p) * N + part * 32;
#pragma unroll
            for (int j = 0; j < 32; ++j) sn[j] = s[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 32; ++j) st[j] = s[j];
}

__global__ void k_gated_group_norm(const float* __restrict__ y, const float* __restrict__ z, int ld_z, const float* __restrict__ w,
                                   float* __restrict__ out, int n, int gsize, float eps) {
    const int grp = blockIdx.x, t = blockIdx.y;
    const float* yr = y + (size_t) t * n + (size_t) grp * gsize;
    const float* zr = z + (size_t) t * ld_z + (size_t) grp * gsize;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < gsize; i += blockDim.x) {
        const float v = yr[i] * silu(zr[i]);
        ss = fmaf(v, v, ss);
    }
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x + 31) / 32 ? red[threadIdx.x] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    const float scale = rsqrtf(red[0] / (float) gsize + eps);
    float* o = out + (size_t) t * n + (size_t) grp * gsize;
    const float* wr = w + (size_t) grp * gsize;
    for (int i = threadIdx.x; i < gsize; i += blockDim.x) o[i] = wr[i] * (yr[i] * silu(zr[i]) * scale);
}

__global__ void k_kv_write(const float* __restrict__ k, const float* __restrict__ v, __half* __restrict__ kc, __half* __restrict__ vc,
                           int64_t pos0, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    kc[pos0 + i] = __float2half(k[i]);
    vc[pos0 + i] = __float2half(v[i]);
}

constexpr int kHd = 128, kAttnWarps = 8;

__global__ void __launch_bounds__(kAttnWarps * 32) k_attn128(const float* __restrict__ q, const __half* __restrict__ kc,
                                                             const __half* __restrict__ vc, float* __restrict__ out, int64_t pos0,
                                                             int n_head, int n_kv) {
    const int h = blockIdx.x, t = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kvh = h / (n_head / n_kv);
    const int64_t n_cells = pos0 + t + 1;
    const float* qr = q + ((size_t) t * n_head + h) * kHd;
    const float scale = rsqrtf((float) kHd);
    float qv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) qv[j] = qr[lane * 4 + j] * scale;
    float m = -INFINITY, l = 0.0f, acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int64_t c = warp; c < n_cells; c += kAttnWarps) {
        const __half* kr = kc + ((size_t) c * n_kv + kvh) * kHd + lane * 4;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) dot = fmaf(qv[j], __half2float(kr[j]), dot);
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        const float mn = fmaxf(m, dot);
        const float corr = __expf(m - mn), e = __expf(dot - mn);
        const __half* vr = vc + ((size_t) c * n_kv + kvh) * kHd + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] = fmaf(acc[j], corr, e * __half2float(vr[j]));
        l = fmaf(l, corr, e);
        m = mn;
    }
    __shared__ float sm[kAttnWarps], sl[kAttnWarps], sacc[kAttnWarps][kHd];
    if (lane == 0) {
        sm[warp] = m;
        sl[warp] = l;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) sacc[warp][lane * 4 + j] = acc[j];
    __syncthreads();
    if (threadIdx.x < kHd) {
        float M = -INFINITY;
        for (int w = 0; w < kAttnWarps; ++w) M = fmaxf(M, sm[w]);
        float L = 0.0f, o = 0.0f;
        for (int w = 0; w < kAttnWarps; ++w) {
            if (sm[w] == -INFINITY) continue;   // a warp that saw no cell
            const float f = __expf(sm[w] - M);
            L = fmaf(sl[w], f, L);
            o = fmaf(sacc[w][threadIdx.x], f, o);
        }
        out[((size_t) t * n_head + h) * kHd + threadIdx.x] = o / L;
    }
}

__global__ void k_relu2(float* __restrict__ x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = fmaxf(x[i], 0.0f);
    x[i] = v * v;
}

__global__ void k_weighted_sum_block(RowPtrs r, const float* __restrict__ w, int K, int n, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int t = blockIdx.y;
    float v[kMaxExpertsPerToken];
#pragma unroll
    for (int k = 0; k < kMaxExpertsPerToken; ++k) v[k] = k < K ? r.p[t * K + k][i] : 0.f;   // all loads in flight first
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < kMaxExpertsPerToken; ++k)
        if (k < K) s = fmaf(w[(size_t) t * K + k], v[k], s);
    out[(size_t) t * n + i] = s;
}

__global__ void k_relu2_rows(const float* __restrict__ u, float* __restrict__ h, int n_ff, const float* __restrict__ tails,
                             const int32_t* __restrict__ bounds, int n) {
    const int64_t r = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_ff) return;
    float s_up = 1.f, s_down = 1.f;
    if (tails) {
        int q = 0;
        while (q + 1 < n && r >= bounds[q + 1]) ++q;
        s_up = tails[4 * q];
        s_down = tails[4 * q + 2];
    }
    const float v = fmaxf(s_up * u[r * n_ff + i], 0.f);
    h[r * n_ff + i] = v * v * s_down;
}

__global__ void k_scatter_rows_add(const float* __restrict__ rows, const int32_t* __restrict__ tok,
                                   const int32_t* __restrict__ pair, const float* __restrict__ w, int n,
                                   float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int r = blockIdx.y;
    float* o = out + (size_t) tok[r] * n + i;
    *o = fmaf(w[pair[r]], rows[(size_t) r * n + i], *o);
}

struct PutWords {
    int w[kPlanWords];
};

__global__ void k_put_words(const PutWords s, int* __restrict__ dst, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = s.w[i];
}

}  // namespace

void mamba_conv(const float* in, int ld, const float* w, const float* bias, const float* hist, float* out, int T, int C, int K,
                cudaStream_t stream) {
    if (T <= 0) return;
    k_mamba_conv<<<dim3((unsigned) ((C + 255) / 256), (unsigned) T), 256, 0, stream>>>(in, ld, w, bias, hist, out, C, K);
}

void conv_hist_update(float* hist, const float* in, int ld, int T, int C, int K, cudaStream_t stream) {
    if (T <= 0 || K <= 1) return;
    k_conv_hist_update<<<(unsigned) ((C + 255) / 256), 256, 0, stream>>>(hist, in, ld, T, C, K);
}

void ssd_scan(const float* xbc, const float* dt_raw, int ld_dt, const float* A, const float* D, const float* dt_bias, float* state,
              float* y, int T, int H, int P, int G, int N, cudaStream_t stream, float* snap, int snap_row) {
    if (T <= 0) return;
    const int tpp = N / 32;
    const unsigned threads = (unsigned) (P * tpp);
    const size_t smem = (size_t) (P + 2 * N) * sizeof(float);
    switch (tpp) {
#define SSD_CASE(K) case K: k_ssd_scan<K><<<(unsigned) H, threads, smem, stream>>>(xbc, dt_raw, ld_dt, A, D, dt_bias, state, y, T, H, P, G, N, snap, snap_row); break;
        SSD_CASE(1) SSD_CASE(2) SSD_CASE(4) SSD_CASE(8) SSD_CASE(16) SSD_CASE(32)
#undef SSD_CASE
        default: break;   // the session checked N at the open
    }
}

void gated_group_norm(const float* y, const float* z, int ld_z, const float* w, float* out, int T, int n, int groups, float eps,
                      cudaStream_t stream) {
    if (T <= 0) return;
    k_gated_group_norm<<<dim3((unsigned) groups, (unsigned) T), 256, 0, stream>>>(y, z, ld_z, w, out, n, n / groups, eps);
}

void kv_write(const float* k, const float* v, uint16_t* kc, uint16_t* vc, int64_t pos0, int T, int n_kv, int hd, cudaStream_t stream) {
    const int64_t n = (int64_t) T * n_kv * hd;
    if (n <= 0) return;
    k_kv_write<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(k, v, (__half*) kc, (__half*) vc, pos0 * n_kv * hd, n);
}

void attn128(const float* q, const uint16_t* kc, const uint16_t* vc, float* out, int64_t pos0, int T, int n_head, int n_kv,
             cudaStream_t stream) {
    if (T <= 0) return;
    k_attn128<<<dim3((unsigned) n_head, (unsigned) T), kAttnWarps * 32, 0, stream>>>(q, (const __half*) kc, (const __half*) vc, out,
                                                                                     pos0, n_head, n_kv);
}

void relu2(float* x, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    k_relu2<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(x, n);
}

void weighted_sum_block(const RowPtrs& rows, const float* w, int n_tokens, int K, int n, float* out, cudaStream_t stream) {
    k_weighted_sum_block<<<dim3((unsigned) ((n + 255) / 256), (unsigned) n_tokens), 256, 0, stream>>>(rows, w, K, n, out);
}

void put_words(const void* src, void* dst, int n_words, cudaStream_t stream) {
    PutWords s;
    std::memcpy(s.w, src, (size_t) n_words * 4);
    k_put_words<<<1, 256, 0, stream>>>(s, (int*) dst, n_words);
}

void relu2_rows(const float* u, float* h, int64_t rows, int n_ff, const float* tails, const int32_t* bounds, int n,
                cudaStream_t stream) {
    if (rows <= 0) return;
    k_relu2_rows<<<dim3((unsigned) ((n_ff + 255) / 256), (unsigned) rows), 256, 0, stream>>>(u, h, n_ff, tails, bounds, n);
}

void scatter_rows_add(const float* rows, const int32_t* tok, const int32_t* pair, const float* w, int n_rows, int n, float* out,
                      cudaStream_t stream) {
    for (int r0 = 0; r0 < n_rows; r0 += 65535) {   // grid.y
        const int nr = n_rows - r0 < 65535 ? n_rows - r0 : 65535;
        k_scatter_rows_add<<<dim3((unsigned) ((n + 255) / 256), (unsigned) nr), 256, 0, stream>>>(rows + (size_t) r0 * n, tok + r0,
                                                                                                    pair + r0, w, n, out);
    }
}

}  // namespace basalt::models::nemotronh
