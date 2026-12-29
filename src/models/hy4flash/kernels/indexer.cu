// src/models/hy4flash/kernels/indexer.cu - the indexer of Hy4-flash's sparse layers for one token: the gated pooling of
// the keys of 4 positions, the rotation of the indexer's heads, the relu score of every pooled key and the selection of
// the best pools.
#include "basalt/models/hy4flash/kernels.hpp"
#include "basalt/throw.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>


namespace basalt::models::hy4flash {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

// Rotation of consecutive pairs of the last `n_rot` values of a row by pos * base^(-2i / n_rot).
__device__ __forceinline__ void rot_pair(float* row, int i, int n_rot, float base, int pos) {
    const float theta = (float) pos * powf(base, -(float) (2 * i) / (float) n_rot);
    float s, c;
    sincosf(theta, &s, &c);
    const float x0 = row[2 * i], x1 = row[2 * i + 1];
    row[2 * i] = x0 * c - x1 * s;
    row[2 * i + 1] = x0 * s + x1 * c;
}

// The position pair i of the rotated part of the row at cell `cell` turns by (see MlaArgs::cell_rope).
template <typename A>
__device__ __forceinline__ int axis_pos(const A& a, int cell, int i) {
    if (a.cell_rope == nullptr) return cell;
    const int32_t* p = a.cell_rope + (size_t) cell * 3;
    if (i % 3 == 1 && i < 3 * a.sec_h) return p[1];
    if (i % 3 == 2 && i < 3 * a.sec_w) return p[2];
    return p[0];
}

// One block of `dim` threads: the pooled key of a group.
__global__ void pool_kernel(const float* __restrict__ values, const float* __restrict__ gates, const float* __restrict__ ape,
                            const float* __restrict__ norm_w, IndexerArgs a, int ring, int first_pos, __half* __restrict__ pooled) {
    __shared__ float row[128];
    __shared__ float red[4];
    const int d = threadIdx.x;
    const int group_pos = first_pos + blockIdx.x * a.pool;   // the group's first position
    const int slot0 = group_pos % ring;
    values += (size_t) slot0 * a.dim;
    gates += (size_t) slot0 * a.dim;
    float lg[8], mx = -INFINITY;
    for (int j = 0; j < a.pool; ++j) {
        lg[j] = gates[(size_t) j * a.dim + d] + ape[(size_t) j * a.dim + d];
        mx = fmaxf(mx, lg[j]);
    }
    float sum = 0.f, acc = 0.f;
    for (int j = 0; j < a.pool; ++j) {
        lg[j] = expf(lg[j] - mx);
        sum += lg[j];
    }
    for (int j = 0; j < a.pool; ++j) acc = fmaf(lg[j] / sum, values[(size_t) j * a.dim + d], acc);
    // RMS norm over the row
    float ss = warp_sum(acc * acc);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    ss = red[0] + red[1] + red[2] + red[3];
    row[d] = acc * rsqrtf(ss / (float) a.dim + a.eps) * norm_w[d];
    __syncthreads();
    if (d < a.rope / 2) rot_pair(row + a.dim - a.rope, d, a.rope, a.rope_base, axis_pos(a, group_pos, d));
    __syncthreads();
    pooled[(size_t) (group_pos / a.pool) * a.dim + d] = __float2half_rn(row[d]);
}

__global__ void rope_heads_kernel(float* __restrict__ q, IndexerArgs a, int pos0) {
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    if (i < a.rope / 2) rot_pair(q + ((size_t) t * a.heads + h) * a.dim + a.dim - a.rope, i, a.rope, a.rope_base, axis_pos(a, pos0 + t, i));
}

// A thread per pooled key.
// With `meta` ([row][3] = pools, tail0, tail_n) a row of blockIdx.y: its q and w, its pool count, its scores at row * stride.
__global__ void scores_kernel(const float* __restrict__ q, const float* __restrict__ w, const __half* __restrict__ pooled,
                              int n_pool, IndexerArgs a, float* __restrict__ scores, const int32_t* __restrict__ meta, int stride) {
    if (meta) {
        const int row = blockIdx.y;
        n_pool = meta[row * 3];
        if (blockIdx.x * blockDim.x >= n_pool) return;
        q += (size_t) row * a.heads * a.dim;
        w += (size_t) row * a.heads;
        scores += (size_t) row * stride;
    }
    extern __shared__ float qs[];   // [heads][dim] and [heads]
    for (int i = threadIdx.x; i < a.heads * a.dim; i += blockDim.x) qs[i] = q[i];
    for (int i = threadIdx.x; i < a.heads; i += blockDim.x) qs[a.heads * a.dim + i] = w[i];
    __syncthreads();
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_pool) return;
    const __half2* k = reinterpret_cast<const __half2*>(pooled + (size_t) p * a.dim);
    float total = 0.f;
    for (int h = 0; h < a.heads; ++h) {
        const float2* qh = reinterpret_cast<const float2*>(qs + (size_t) h * a.dim);
        float dot = 0.f;
        for (int i = 0; i < a.dim / 2; ++i) {
            const float2 kv = __half22float2(k[i]), qv = qh[i];
            dot = fmaf(qv.x, kv.x, dot); dot = fmaf(qv.y, kv.y, dot);
        }
        total = fmaf(qs[a.heads * a.dim + h], fmaxf(dot, 0.f), total);
    }
    scores[p] = total;
}

// Tensor-core scores of a row (16 heads, dim 128): S = Q K^T per 8 pooled keys on mma.m16n8k16 with q split into an fp16 high and low
// part (the keys are fp16 already), then sum_h w_h relu(S_h).
__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_f16_hacc(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                 : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};"
                 : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};"
                 : "+r"(c[0]), "+r"(c[1]) : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}

__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(addr), "l"(gmem_ptr), "r"(src_bytes));
#elif defined(__CUDA_ARCH__)
    if (pred) {
        *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
    }
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

// Multi-row shared-key tensor-core kernel: BR warps (= BR rows) cooperatively stage BP pooled keys
// (double-buffered) via coalesced 128-bit cp.async into XOR-swizzled shared memory (zero bank conflicts)
// and reuse every pooled key across all BR rows via software-pipelined ldmatrix.x4 + mma.m16n8k16.
// High part qh accumulates in FP32; tiny rounding residual ql (~1e-4) accumulates in 2x-rate FP16 MMA.
template <int BR, int kBP = 64>
__global__ void __launch_bounds__(BR * 32, BR == 8 ? 2 : 1) scores_mma_tiled_kernel(const float* __restrict__ q, const float* __restrict__ w,
                                                                                    const __half* __restrict__ pooled, const int32_t* __restrict__ meta,
                                                                                    int rows, int p_blk, int stride, float* __restrict__ scores) {
    constexpr int kThreads = BR * 32;
    const int row0 = (int) blockIdx.y * BR;
    const int blk_p0 = (int) blockIdx.x * p_blk;

    int max_np = 0;
    for (int r = 0; r < BR; ++r) {
        if (row0 + r < rows) max_np = max(max_np, meta[(row0 + r) * 3]);
    }
    if (blk_p0 >= max_np) return;
    const int blk_p1 = min(blk_p0 + p_blk, max_np);

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = row0 + warp;
    const bool valid_row = row < rows;
    const int n_pool = valid_row ? meta[row * 3] : 0;

    uint32_t qh[8][4], ql[8][4];
    float wr0 = 0.f, wr1 = 0.f;
    float* row_scores = nullptr;
    if (valid_row && blk_p0 < n_pool) {
        const float* qr = q + (size_t) row * 16 * 128;
        const float* wr = w + (size_t) row * 16;
        row_scores = scores + (size_t) row * stride;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = (lane >> 2) + (j & 1) * 8, c = ks * 16 + (lane & 3) * 2 + (j >> 1) * 8;
                const float2 v = *reinterpret_cast<const float2*>(qr + r * 128 + c);
                const __half2 h = __floats2half2_rn(v.x, v.y);
                const float2 hf = __half22float2(h);
                const __half2 l = __floats2half2_rn(v.x - hf.x, v.y - hf.y);
                qh[ks][j] = *reinterpret_cast<const uint32_t*>(&h);
                ql[ks][j] = *reinterpret_cast<const uint32_t*>(&l);
            }
        }
        wr0 = wr[lane >> 2];
        wr1 = wr[(lane >> 2) + 8];
    }

    __shared__ __align__(16) __half smem_k[2][kBP][128];

    auto load_stage = [&](int buf, int p_base) {
#pragma unroll
        for (int idx = threadIdx.x; idx < kBP * 16; idx += kThreads) {
            const int lp = idx >> 4;
            const int c = idx & 15;
            const int sc = c ^ (lp & 7);
            const int gp = p_base + lp;
            cp_async_16(&smem_k[buf][lp][sc * 8], pooled + (size_t) gp * 128 + c * 8, gp < max_np);
        }
        cp_async_commit();
    };

    const int n_stages = (blk_p1 - blk_p0 + kBP - 1) / kBP;
    load_stage(0, blk_p0);

    for (int st = 0; st < n_stages; ++st) {
        const int cur = st & 1;
        const int p_base = blk_p0 + st * kBP;
        if (st + 1 < n_stages) load_stage(cur ^ 1, p_base + kBP);
        if (st + 1 < n_stages) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();

        if (valid_row && p_base < n_pool) {
            const int m_half = (lane >> 3) & 1;
            const int m_row_off = ((lane >> 4) * 8) + (lane & 7);
#pragma unroll
            for (int sub = 0; sub < kBP / 16; ++sub) {
                const int lp0 = sub * 16;
                const int p0 = p_base + lp0;
                if (p0 >= n_pool) break;
                float ca[4] = {0.f, 0.f, 0.f, 0.f};
                float cb[4] = {0.f, 0.f, 0.f, 0.f};
                uint32_t cla[2] = {0u, 0u};
                uint32_t clb[2] = {0u, 0u};
                const int m_lp = lp0 + m_row_off;
                uint32_t ba0, ba1, bb0, bb1;
                ldmatrix_x4(ba0, ba1, bb0, bb1, &smem_k[cur][m_lp][(m_half ^ (m_lp & 7)) * 8]);
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t nba0, nba1, nbb0, nbb1;
                    if (ks + 1 < 8) {
                        const int nc = (ks + 1) * 2 + m_half;
                        const int nsc = nc ^ (m_lp & 7);
                        ldmatrix_x4(nba0, nba1, nbb0, nbb1, &smem_k[cur][m_lp][nsc * 8]);
                    }
                    mma_f16(ca, qh[ks], ba0, ba1);
                    mma_f16(cb, qh[ks], bb0, bb1);
                    mma_f16_hacc(cla, ql[ks], ba0, ba1);
                    mma_f16_hacc(clb, ql[ks], bb0, bb1);
                    if (ks + 1 < 8) {
                        ba0 = nba0; ba1 = nba1; bb0 = nbb0; bb1 = nbb1;
                    }
                }
                const float2 la0 = __half22float2(*reinterpret_cast<const __half2*>(&cla[0]));
                const float2 la1 = __half22float2(*reinterpret_cast<const __half2*>(&cla[1]));
                const float2 lb0 = __half22float2(*reinterpret_cast<const __half2*>(&clb[0]));
                const float2 lb1 = __half22float2(*reinterpret_cast<const __half2*>(&clb[1]));
                float va0 = wr0 * fmaxf(ca[0] + la0.x, 0.f) + wr1 * fmaxf(ca[2] + la1.x, 0.f);
                float va1 = wr0 * fmaxf(ca[1] + la0.y, 0.f) + wr1 * fmaxf(ca[3] + la1.y, 0.f);
                float vb0 = wr0 * fmaxf(cb[0] + lb0.x, 0.f) + wr1 * fmaxf(cb[2] + lb1.x, 0.f);
                float vb1 = wr0 * fmaxf(cb[1] + lb0.y, 0.f) + wr1 * fmaxf(cb[3] + lb1.y, 0.f);
#pragma unroll
                for (int o = 4; o < 32; o <<= 1) {
                    va0 += __shfl_xor_sync(0xffffffffu, va0, o);
                    va1 += __shfl_xor_sync(0xffffffffu, va1, o);
                    vb0 += __shfl_xor_sync(0xffffffffu, vb0, o);
                    vb1 += __shfl_xor_sync(0xffffffffu, vb1, o);
                }
                if (lane < 4) {
                    const int pa = p0 + lane * 2;
                    if (pa < n_pool) row_scores[pa] = va0;
                    if (pa + 1 < n_pool) row_scores[pa + 1] = va1;
                    const int pb = p0 + 8 + lane * 2;
                    if (pb < n_pool) row_scores[pb] = vb0;
                    if (pb + 1 < n_pool) row_scores[pb + 1] = vb1;
                }
            }
        }
        if (st + 1 < n_stages) __syncthreads();
    }
}

__global__ void __launch_bounds__(128) scores_mma_1row_kernel(const float* __restrict__ q, const float* __restrict__ w,
                                                              const __half* __restrict__ pooled, const int32_t* __restrict__ meta,
                                                              int p_blk, int stride, float* __restrict__ scores) {
    const int row = blockIdx.y, n_pool = meta[row * 3];
    const int blk_p0 = (int) blockIdx.x * p_blk;
    if (blk_p0 >= n_pool) return;
    q += (size_t) row * 16 * 128;
    w += (size_t) row * 16;
    scores += (size_t) row * stride;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint32_t qh[8][4], ql[8][4];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = (lane >> 2) + (j & 1) * 8, c = ks * 16 + (lane & 3) * 2 + (j >> 1) * 8;
            const float2 v = *reinterpret_cast<const float2*>(q + r * 128 + c);
            const __half2 h = __floats2half2_rn(v.x, v.y);
            const float2 hf = __half22float2(h);
            const __half2 l = __floats2half2_rn(v.x - hf.x, v.y - hf.y);
            qh[ks][j] = *reinterpret_cast<const uint32_t*>(&h);
            ql[ks][j] = *reinterpret_cast<const uint32_t*>(&l);
        }
    const float wr0 = w[lane >> 2], wr1 = w[(lane >> 2) + 8];
    const int per_warp = p_blk >> 2;
    const int base = blk_p0 + warp * per_warp;
    for (int nt = 0; nt < (per_warp >> 3); ++nt) {
        const int p0 = base + nt * 8;
        if (p0 >= n_pool) break;
        const int pn = min(p0 + (lane >> 2), n_pool - 1);
        const uint32_t* kr = reinterpret_cast<const uint32_t*>(pooled + (size_t) pn * 128);
        float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint32_t b0 = kr[ks * 8 + (lane & 3)], b1 = kr[ks * 8 + 4 + (lane & 3)];
            mma_f16(c, qh[ks], b0, b1);
            mma_f16(c, ql[ks], b0, b1);
        }
        float v0 = wr0 * fmaxf(c[0], 0.f) + wr1 * fmaxf(c[2], 0.f);
        float v1 = wr0 * fmaxf(c[1], 0.f) + wr1 * fmaxf(c[3], 0.f);
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
            v0 += __shfl_xor_sync(0xffffffffu, v0, o);
            v1 += __shfl_xor_sync(0xffffffffu, v1, o);
        }
        if (lane < 4) {
            const int p = p0 + lane * 2;
            if (p < n_pool) scores[p] = v0;
            if (p + 1 < n_pool) scores[p + 1] = v1;
        }
    }
}

constexpr int kSelThreads = 1024;
constexpr int kMaxCand = 4096;
constexpr int kMaxFastK = 1024;

__device__ __forceinline__ uint32_t order_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return u ^ ((u >> 31) ? 0xffffffffu : 0x80000000u);
}

__device__ __forceinline__ void block_bitonic_sort(int32_t* arr, int p2, int t) {
    for (int sz = 2; sz <= p2; sz <<= 1) {
        for (int st = sz >> 1; st > 0; st >>= 1) {
            if (t < p2) {
                const int ixj = t ^ st;
                if (ixj > t) {
                    const bool asc = ((t & sz) == 0);
                    const int32_t a = arr[t], b = arr[ixj];
                    if ((a > b) == asc) {
                        arr[t] = b;
                        arr[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ int block_excl_scan(int val, int* warp_sums, int t) {
    const int warp = t >> 5, lane = t & 31;
    int x = val;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += v;
    }
    __syncthreads();   // the next warp may still read its base of the scan before this one
    if (lane == 31) warp_sums[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int ws = warp_sums[lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, ws, o);
            if (lane >= o) ws += v;
        }
        warp_sums[lane] = ws;
    }
    __syncthreads();
    const int base = warp > 0 ? warp_sums[warp - 1] : 0;
    return base + x - val;
}

// One block of 1024 threads. Fast path: 11-bit top histogram (coalesced float4) -> single coalesced float4
// compaction of top-bin candidates into shared memory -> in-smem passes 1 & 2 -> bitonic sort of k indices ->
// coalesced output (2 global reads of scores instead of 5). Falls back cleanly to exact 3-pass radix with
// parallel block scan when the winning top bin exceeds kMaxCand or k > kMaxFastK.
__global__ void __launch_bounds__(kSelThreads) select_kernel(const float* __restrict__ scores, int n, int k, int pool, int tail0, int tail_n,
                                                             int32_t* __restrict__ cells, const int32_t* __restrict__ meta, int stride,
                                                             int cells_stride) {
    if (meta) {   // a row per block: n <= k means the row attends everything and has no selection
        const int row = blockIdx.x;
        n = meta[row * 3];
        if (n <= k) return;
        tail0 = meta[row * 3 + 1];
        tail_n = meta[row * 3 + 2];
        scores += (size_t) row * stride;
        cells += (size_t) row * cells_stride;
    }
    __shared__ int hist[2048];
    __shared__ uint32_t cand_key[kMaxCand];
    __shared__ int32_t cand_idx[kMaxCand];
    __shared__ int32_t sel_idx[kMaxFastK];
    __shared__ int warp_sums[32];
    __shared__ uint32_t sh_prefix;
    __shared__ int sh_rem, sh_bin_cnt, sh_gt_cnt, sh_cand_cnt, sh_tie_cnt, sh_need;
    const int t = threadIdx.x, lane = t & 31;

    auto find_bin = [&](int nb, int shift, uint32_t cur_prefix, int cur_rem) {
        if (t < 32) {
            const int per = nb / 32, top = nb - 1 - lane * per;
            int s = 0;
            for (int j = 0; j < per; ++j) s += hist[top - j];
            int incl = s;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int v = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += v;
            }
            const int first = __ffs(__ballot_sync(0xffffffffu, incl >= cur_rem)) - 1;
            if (lane == first) {
                int c = incl - s, b = top;
                for (; c + hist[b] < cur_rem; --b) c += hist[b];
                sh_prefix = cur_prefix | ((uint32_t) b << shift);
                sh_rem = cur_rem - c;
                sh_bin_cnt = hist[b];
            }
        }
        __syncthreads();
    };

    for (int i = t; i < 2048; i += kSelThreads) hist[i] = 0;
    __syncthreads();

    const bool aligned16 = (reinterpret_cast<uintptr_t>(scores) & 15u) == 0;
    const int n4 = aligned16 ? (n >> 2) : 0;
    const float4* scores4 = reinterpret_cast<const float4*>(scores);
    for (int base = 0; base < n4; base += kSelThreads) {
        const int i4 = base + t;
        if (i4 < n4) {
            const float4 v = scores4[i4];
            const int b0 = (int) (order_key(v.x) >> 21);
            const int b1 = (int) (order_key(v.y) >> 21);
            const int b2 = (int) (order_key(v.z) >> 21);
            const int b3 = (int) (order_key(v.w) >> 21);
            if (b0 == b1 && b1 == b2 && b2 == b3) {
                atomicAdd(&hist[b0], 4);
            } else {
                atomicAdd(&hist[b0], 1);
                atomicAdd(&hist[b1], 1);
                atomicAdd(&hist[b2], 1);
                atomicAdd(&hist[b3], 1);
            }
        }
    }
    if (!aligned16) {
        for (int base = 0; base < n; base += kSelThreads) {
            const int i = base + t;
            const int bin = i < n ? (int) (order_key(scores[i]) >> 21) : -1;
            const unsigned same = __match_any_sync(0xffffffffu, bin);
            if (bin >= 0 && lane == __ffs(same) - 1) atomicAdd(&hist[bin], __popc(same));
        }
    } else {
        const int i = (n4 << 2) + t;
        if (i < n) atomicAdd(&hist[(int) (order_key(scores[i]) >> 21)], 1);
    }
    __syncthreads();

    find_bin(2048, 21, 0u, k);
    uint32_t prefix = sh_prefix;
    int rem = sh_rem;
    const int eq0 = sh_bin_cnt;

    if (eq0 <= kMaxCand && k <= kMaxFastK) {
        const uint32_t b0 = prefix >> 21;
        for (int i = t; i < 2048; i += kSelThreads) hist[i] = 0;
        if (t == 0) {
            sh_gt_cnt = 0;
            sh_cand_cnt = 0;
        }
        __syncthreads();

        auto handle_val = [&](int idx, float fv) {
            const uint32_t key = order_key(fv);
            const uint32_t top = key >> 21;
            if (top > b0) {
                sel_idx[atomicAdd(&sh_gt_cnt, 1)] = idx;
            } else if (top == b0) {
                const int slot = atomicAdd(&sh_cand_cnt, 1);
                cand_key[slot] = key;
                cand_idx[slot] = idx;
                atomicAdd(&hist[(key >> 10) & 2047u], 1);
            }
        };
        for (int base = 0; base < n4; base += kSelThreads) {
            const int i4 = base + t;
            if (i4 < n4) {
                const float4 v = scores4[i4];
                const int i0 = i4 << 2;
                handle_val(i0, v.x);
                handle_val(i0 + 1, v.y);
                handle_val(i0 + 2, v.z);
                handle_val(i0 + 3, v.w);
            }
        }
        for (int i = (n4 << 2) + t; i < n; i += kSelThreads) handle_val(i, scores[i]);
        __syncthreads();

        find_bin(2048, 10, prefix, rem);
        const uint32_t prefix1 = sh_prefix;
        const int rem1 = sh_rem;
        const uint32_t b1 = (prefix1 >> 10) & 2047u;

        for (int i = t; i < 1024; i += kSelThreads) hist[i] = 0;
        __syncthreads();
        for (int j = t; j < eq0; j += kSelThreads) {
            const uint32_t key = cand_key[j];
            const uint32_t mid = (key >> 10) & 2047u;
            if (mid > b1) {
                sel_idx[atomicAdd(&sh_gt_cnt, 1)] = cand_idx[j];
            } else if (mid == b1) {
                atomicAdd(&hist[key & 1023u], 1);
            }
        }
        __syncthreads();

        find_bin(1024, 0, prefix1, rem1);
        const uint32_t thr = sh_prefix;
        const int rem2 = sh_rem;
        const int eq2 = sh_bin_cnt;

        if (eq2 == rem2) {
            for (int j = t; j < eq0; j += kSelThreads) {
                const uint32_t key = cand_key[j];
                if ((key >> 10) == (prefix1 >> 10) && key >= thr) sel_idx[atomicAdd(&sh_gt_cnt, 1)] = cand_idx[j];
            }
            __syncthreads();
        } else if (eq2 <= 1024) {
            if (t == 0) sh_tie_cnt = 0;
            __syncthreads();
            for (int j = t; j < eq0; j += kSelThreads) {
                const uint32_t key = cand_key[j];
                if ((key >> 10) == (prefix1 >> 10)) {
                    if (key > thr) sel_idx[atomicAdd(&sh_gt_cnt, 1)] = cand_idx[j];
                    else if (key == thr) hist[atomicAdd(&sh_tie_cnt, 1)] = cand_idx[j];
                }
            }
            __syncthreads();
            int tp2 = 1;
            while (tp2 < eq2) tp2 <<= 1;
            if (t >= eq2 && t < tp2) hist[t] = 0x7fffffff;
            __syncthreads();
            block_bitonic_sort(hist, tp2, t);
            for (int j = t; j < rem2; j += kSelThreads) sel_idx[sh_gt_cnt + j] = hist[j];
            __syncthreads();
        } else {
            prefix = thr;
            goto slow_emit;
        }

        int p2 = 1;
        while (p2 < k) p2 <<= 1;
        if (t >= k && t < p2) sel_idx[t] = 0x7fffffff;
        __syncthreads();
        block_bitonic_sort(sel_idx, p2, t);
        const int total_cells = k * pool;
        for (int idx = t; idx < total_cells; idx += kSelThreads) {
            const int s = idx / pool, j = idx - s * pool;
            cells[idx] = sel_idx[s] * pool + j;
        }
        for (int j = t; j < tail_n; j += kSelThreads) cells[total_cells + j] = tail0 + j;
        return;
    }

    {
        uint32_t mask = 2047u << 21;
        for (int pass = 1; pass < 3; ++pass) {
            const int shift = pass == 1 ? 10 : 0, nb = pass == 2 ? 1024 : 2048;
            for (int i = t; i < nb; i += kSelThreads) hist[i] = 0;
            __syncthreads();
            for (int base = 0; base < n; base += kSelThreads) {
                const int i = base + t;
                const uint32_t key = i < n ? order_key(scores[i]) : 0u;
                const int bin = i < n && (key & mask) == prefix ? (int) ((key >> shift) & (uint32_t) (nb - 1)) : -1;
                const unsigned same = __match_any_sync(0xffffffffu, bin);
                if (bin >= 0 && lane == __ffs(same) - 1) atomicAdd(&hist[bin], __popc(same));
            }
            __syncthreads();
            find_bin(nb, shift, prefix, rem);
            prefix = sh_prefix;
            rem = sh_rem;
            mask |= (uint32_t) (nb - 1) << shift;
            __syncthreads();
        }
    }

slow_emit:
    {
        const uint32_t thr = prefix;
        const int chunk = (n + kSelThreads - 1) / kSelThreads, lo = min(n, t * chunk), hi = min(n, lo + chunk);
        int gt = 0, eq = 0;
        for (int i = lo; i < hi; ++i) {
            const uint32_t key = order_key(scores[i]);
            gt += key > thr;
            eq += key == thr;
        }
        const int gt_before = block_excl_scan(gt, warp_sums, t);
        if (t == kSelThreads - 1) sh_need = k - (gt_before + gt);
        __syncthreads();
        int tie_before = block_excl_scan(eq, warp_sums, t);
        const int need = sh_need;
        const int mine = gt + max(0, min(eq, need - tie_before));
        int slot = block_excl_scan(mine, warp_sums, t);
        for (int i = lo; i < hi; ++i) {
            const uint32_t key = order_key(scores[i]);
            bool take = key > thr;
            if (key == thr) take = tie_before++ < need;
            if (take) {
                for (int j = 0; j < pool; ++j) cells[(size_t) slot * pool + j] = i * pool + j;
                ++slot;
            }
        }
        for (int j = t; j < tail_n; j += kSelThreads) cells[(size_t) k * pool + j] = tail0 + j;
    }
}

}  // namespace

void idx_pool(const float* values, const float* gates, const float* ape, const float* norm_w, const IndexerArgs& a, int ring,
              int first_pos, int n_groups, uint16_t* pooled, void* stream) {
    if (a.dim != 128 || a.pool > 8 || ring % a.pool || first_pos % a.pool) basalt::throw_invalid("idx_pool: geometry");
    if (n_groups > 0) pool_kernel<<<n_groups, a.dim, 0, (cudaStream_t) stream>>>(values, gates, ape, norm_w, a, ring, first_pos, reinterpret_cast<__half*>(pooled));
    if (!stream) cudaStreamSynchronize(nullptr);
}

void idx_rope_heads(float* q, const IndexerArgs& a, int pos0, int n_tok, void* stream) {
    if (a.heads <= 0 || n_tok <= 0) return;
    rope_heads_kernel<<<dim3(a.heads, n_tok), 32, 0, (cudaStream_t) stream>>>(q, a, pos0);
    if (!stream) cudaStreamSynchronize(nullptr);
}

void idx_scores(const float* q, const float* w, const uint16_t* pooled, int n_pool, const IndexerArgs& a, float* scores,
                void* stream) {
    if (n_pool <= 0) return;
    const size_t smem = ((size_t) a.heads * a.dim + a.heads) * sizeof(float);
    scores_kernel<<<(n_pool + 127) / 128, 128, smem, (cudaStream_t) stream>>>(q, w, reinterpret_cast<const __half*>(pooled), n_pool, a, scores, nullptr, 0);
    if (!stream) cudaStreamSynchronize(nullptr);
}

void idx_select(const float* scores, int n_pool, int k, int pool, int tail0, int tail_n, int32_t* cells, void* stream) {
    if (k < 1 || k > n_pool) basalt::throw_invalid("idx_select: k");
    select_kernel<<<1, kSelThreads, 0, (cudaStream_t) stream>>>(scores, n_pool, k, pool, tail0, tail_n, cells, nullptr, 0, 0);
    if (!stream) cudaStreamSynchronize(nullptr);
}

void idx_scores_rows(const float* q, const float* w, const uint16_t* pooled, const int32_t* meta, int max_pool, int rows, const IndexerArgs& a,
                     float* scores, int stride, void* stream) {
    if (max_pool <= 0 || rows <= 0) return;
    if (a.heads == 16 && a.dim == 128) {
        const __half* ph = reinterpret_cast<const __half*>(pooled);
        cudaStream_t st = (cudaStream_t) stream;
        // Verify each window row with decode's FP32 accumulation order. The tiled prompt
        // kernel rounds the residual separately, which can swap a pool at the top-k cutoff.
        if (rows <= kMaxWindow) {
            const int p_blk = max_pool >= 65536 ? 512 : max_pool >= 16384 ? 256 : 128;
            scores_mma_1row_kernel<<<dim3((max_pool + p_blk - 1) / p_blk, rows), 128, 0, st>>>(q, w, ph, meta, p_blk, stride, scores);
        } else {
            const int gy = (rows + 7) / 8;
            const int p_blk = max_pool >= 65536 ? 512 : max_pool >= 16384 ? 256 : 128;
            scores_mma_tiled_kernel<8, 64><<<dim3((max_pool + p_blk - 1) / p_blk, gy), 256, 0, st>>>(q, w, ph, meta, rows, p_blk, stride, scores);
        }
        if (!stream) cudaStreamSynchronize(nullptr);
        return;
    }
    const size_t smem = ((size_t) a.heads * a.dim + a.heads) * sizeof(float);
    scores_kernel<<<dim3((max_pool + 127) / 128, rows), 128, smem, (cudaStream_t) stream>>>(q, w, reinterpret_cast<const __half*>(pooled), 0, a, scores,
                                                                                             meta, stride);
    if (!stream) cudaStreamSynchronize(nullptr);
}

void idx_select_rows(const float* scores, int stride, const int32_t* meta, int rows, int k, int pool, int32_t* cells, int cells_stride, void* stream) {
    if (rows <= 0) return;
    select_kernel<<<rows, kSelThreads, 0, (cudaStream_t) stream>>>(scores, 0, k, pool, 0, 0, cells, meta, stride, cells_stride);
    if (!stream) cudaStreamSynchronize(nullptr);
}

}  // namespace basalt::models::hy4flash
