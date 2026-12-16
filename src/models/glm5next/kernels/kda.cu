// src/models/glm5next/kernels/kda.cu - see kda.hpp: the recurrent KDA step (gated delta rule, per-channel decay).
//
// One block per head, one thread per value channel (one state row). The head's q, k and the decay factor live in
// shared memory; each thread streams its own row from the state twice - once to accumulate the two dot products
// (against q and k, both after the decay), once to write back the decayed row plus its rank-1 piece - and keeps
// nothing but scalars in registers. The read o = (h_new) q = dot(row .* g, q) + u * dot(q, k), so it needs no
// third pass. dk <= 256 and a multiple of 4 (the model's is 128); the block is dv rounded to a warp multiple (the
// model's is 128 too), and the head's row-owning threads are the first dv of it.
#include "models/glm5next/kernels/kda.hpp"

#include <cuda_runtime.h>

#include <type_traits>

namespace basalt::models::glm5next {
namespace {

constexpr int kMaxDk = 256;

__global__ void kda_step_kernel(float* __restrict__ state, const float* __restrict__ q, const float* __restrict__ k,
                                const float* __restrict__ v, const float* __restrict__ g, const float* __restrict__ beta,
                                float* __restrict__ out, int dk, int dv) {
    __shared__ float sqg[kMaxDk], skg[kMaxDk], sk[kMaxDk], sdotqk;
    const int head = blockIdx.x;
    const int tid = threadIdx.x;

    // The head's vectors, and the two products every row needs. sdotqk = dot(q, k) folded in a fixed order (thread
    // 0, ascending j) so the fold is bit-stable across launches.
    if (tid < dk) {
        const float qj = q[(size_t) head * dk + tid];
        const float kj = k[(size_t) head * dk + tid];
        const float gj = g[(size_t) head * dk + tid];
        sqg[tid] = qj * gj;
        skg[tid] = kj * gj;
        sk[tid] = kj;
    }
    __syncthreads();
    if (tid == 0) {
        float acc = 0.0f;
        for (int j = 0; j < dk; ++j) acc = fmaf(q[(size_t) head * dk + j], k[(size_t) head * dk + j], acc);
        sdotqk = acc;
    }
    __syncthreads();

    if (tid >= dv) return;
    float* row = state + ((size_t) head * dv + tid) * dk;

    float acc_o = 0.0f, acc_v = 0.0f;  // dot(row, q .* g) and dot(row, k .* g): v' is against the DECAYED state
    for (int j = 0; j < dk; ++j) {
        const float x = row[j];
        acc_o = fmaf(x, sqg[j], acc_o);
        acc_v = fmaf(x, skg[j], acc_v);
    }
    const float u = beta[head] * (v[(size_t) head * dv + tid] - acc_v);
    for (int j = 0; j < dk; ++j) row[j] = fmaf(sk[j], u, row[j] * g[(size_t) head * dk + j]);
    out[(size_t) head * dv + tid] = acc_o + u * sdotqk;
}

// The same step over `rows` tokens in one launch. A block is one warp that takes 32 of a head's value rows (the rows
// are independent: each reads the head's shared q, k, g and beta and only its own state row; fewer when the head has
// fewer), each thread holding its
// row in registers for the run, and each token runs kda_step's operations in kda_step's order on the same values -
// the same bits as one launch a token. The next token's inputs are read while this token computes.
template <int DK>
constexpr int kScanRows = DK < 32 ? DK : 32;

template <int DK>
__global__ void __launch_bounds__(kScanRows<DK>) kda_scan_kernel(float* __restrict__ state, const float* __restrict__ fronts,
                                                            float* __restrict__ out, float* __restrict__ first,
                                                            int rows, int n_heads, int dv) {
    constexpr int RB = kScanRows<DK>;
    constexpr int PER = (DK + RB - 1) / RB;   // channels of q, k and g a thread brings in per token
    __shared__ __align__(16) float sqg[DK], skg[DK], sk[DK], sg[DK];
    const int splits = dv / RB;
    const int head = blockIdx.x / splits, r0 = (blockIdx.x % splits) * RB, tid = threadIdx.x;
    const size_t n = (size_t) n_heads * DK, front = 4 * n + 2 * (size_t) n_heads, nv = (size_t) n_heads * dv;
    float* hs = state + ((size_t) head * dv + r0 + tid) * DK;
    float row[DK];
#pragma unroll
    for (int j = 0; j < DK; ++j) row[j] = hs[j];
    float rq[PER], rk[PER], rg[PER], rv = 0.f, rb = 0.f, rd = 0.f;
    const auto fetch = [&](int t) {
        const float* f = fronts + (size_t) t * front;
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            const int j = tid + i * RB;
            if (j < DK) {
                rq[i] = f[(size_t) head * DK + j];
                rk[i] = f[n + (size_t) head * DK + j];
                rg[i] = f[3 * n + (size_t) head * DK + j];
            }
        }
        rv = f[2 * n + (size_t) head * dv + r0 + tid];
        rb = f[4 * n + head];
        rd = f[4 * n + n_heads + head];   // the front folded it, in the step's order
    };
    fetch(0);
    for (int t = 0; t < rows; ++t) {
        __syncthreads();   // the last token's reads of the shared vectors are done (a block is one warp or less)
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            const int j = tid + i * RB;
            if (j < DK) {
                sqg[j] = rq[i] * rg[i];
                skg[j] = rk[i] * rg[i];
                sk[j] = rk[i];
                sg[j] = rg[i];
            }
        }
        const float v = rv, b = rb, dotqk = rd;
        __syncthreads();
        if (t + 1 < rows) fetch(t + 1);
        float acc_o = 0.0f, acc_v = 0.0f;
#pragma unroll
        for (int j = 0; j < DK; ++j) {
            acc_o = fmaf(row[j], sqg[j], acc_o);
            acc_v = fmaf(row[j], skg[j], acc_v);
        }
        const float u = b * (v - acc_v);
#pragma unroll
        for (int j = 0; j < DK; ++j) row[j] = fmaf(sk[j], u, row[j] * sg[j]);
        out[(size_t) t * nv + (size_t) head * dv + r0 + tid] = acc_o + u * dotqk;
        if (t == 0 && first != nullptr) {
            float* fs = first + ((size_t) head * dv + r0 + tid) * DK;
#pragma unroll
            for (int j = 0; j < DK; ++j) fs[j] = row[j];
        }
    }
#pragma unroll
    for (int j = 0; j < DK; ++j) hs[j] = row[j];
}

}  // namespace

bool kda_scan(float* state, const float* fronts, float* out, int rows, int n_heads, int dk, int dv,
              cudaStream_t stream, float* first) {
    if (rows <= 0 || n_heads <= 0 || dv != dk) return false;
    const auto go = [&](auto tag) {
        constexpr int DK = decltype(tag)::value, RB = kScanRows<DK>;
        kda_scan_kernel<DK><<<n_heads * (dv / RB), RB, 0, stream>>>(state, fronts, out, first, rows, n_heads, dv);
        return true;
    };
    switch (dk) {
        case 16: return go(std::integral_constant<int, 16>{});
        case 32: return go(std::integral_constant<int, 32>{});
        case 64: return go(std::integral_constant<int, 64>{});
        case 128: return go(std::integral_constant<int, 128>{});
        default: return false;
    }
}

void kda_step(const float* state, const float* q, const float* k, const float* v, const float* g, const float* beta,
              float* out, int n_heads, int dk, int dv, cudaStream_t stream) {
    if (n_heads <= 0 || dk <= 0 || dk > kMaxDk || dv <= 0) return;
    const int threads = ((dv + 31) / 32) * 32;
    kda_step_kernel<<<n_heads, threads, 0, stream>>>(const_cast<float*>(state), q, k, v, g, beta, out, dk, dv);
}

}  // namespace basalt::models::glm5next
