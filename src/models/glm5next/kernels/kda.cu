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

// The same step over `rows` tokens in one launch: the head's state sits in shared memory for the run, transposed
// (st[j * dv + i] is row i's channel j) so a warp's threads read consecutive words, and each token runs kda_step's
// operations in kda_step's order on the same values - the same bits as one launch a token.
__global__ void kda_scan_kernel(float* __restrict__ state, const float* __restrict__ fronts, float* __restrict__ out,
                                float* __restrict__ first, int rows, int n_heads, int dk, int dv) {
    extern __shared__ float sm[];
    float* st = sm;                         // [dk][dv]
    float* sqg = st + (size_t) dk * dv;     // [dk]
    float* skg = sqg + dk;
    float* sk = skg + dk;
    float* sg = sk + dk;
    const int head = blockIdx.x, tid = threadIdx.x;
    const size_t n = (size_t) n_heads * dk, front = 4 * n + 2 * (size_t) n_heads, nv = (size_t) n_heads * dv;
    float* hs = state + (size_t) head * dv * dk;
    for (int idx = tid; idx < dv * dk; idx += blockDim.x) st[(size_t) (idx % dk) * dv + idx / dk] = hs[idx];
    __syncthreads();
    for (int t = 0; t < rows; ++t) {
        const float* f = fronts + (size_t) t * front;
        const float* q = f + (size_t) head * dk;
        const float* k = f + n + (size_t) head * dk;
        const float* v = f + 2 * n + (size_t) head * dv;
        const float* g = f + 3 * n + (size_t) head * dk;
        const float b = f[4 * n + head];
        if (tid < dk) {
            const float qj = q[tid], kj = k[tid], gj = g[tid];
            sqg[tid] = qj * gj;
            skg[tid] = kj * gj;
            sk[tid] = kj;
            sg[tid] = gj;
        }
        __syncthreads();
        const float dotqk = f[4 * n + n_heads + head];   // the front folded it, in the step's order
        if (tid < dv) {
            float acc_o = 0.0f, acc_v = 0.0f;
            for (int j = 0; j < dk; ++j) {
                const float x = st[(size_t) j * dv + tid];
                acc_o = fmaf(x, sqg[j], acc_o);
                acc_v = fmaf(x, skg[j], acc_v);
            }
            const float u = b * (v[tid] - acc_v);
            for (int j = 0; j < dk; ++j) st[(size_t) j * dv + tid] = fmaf(sk[j], u, st[(size_t) j * dv + tid] * sg[j]);
            out[(size_t) t * nv + (size_t) head * dv + tid] = acc_o + u * dotqk;
        }
        __syncthreads();
        if (t == 0 && first != nullptr) {
            float* fs = first + (size_t) head * dv * dk;
            for (int idx = tid; idx < dv * dk; idx += blockDim.x) fs[idx] = st[(size_t) (idx % dk) * dv + idx / dk];
        }
    }
    for (int idx = tid; idx < dv * dk; idx += blockDim.x) hs[idx] = st[(size_t) (idx % dk) * dv + idx / dk];
}

}  // namespace

bool kda_scan(float* state, const float* fronts, float* out, int rows, int n_heads, int dk, int dv,
              cudaStream_t stream, float* first) {
    const int threads = ((dv + 31) / 32) * 32;
    if (rows <= 0 || n_heads <= 0 || dk <= 0 || dk > threads || dv <= 0) return false;
    const size_t smem = ((size_t) dk * dv + 4 * (size_t) dk) * sizeof(float);
    if (cudaFuncSetAttribute(kda_scan_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    kda_scan_kernel<<<n_heads, threads, smem, stream>>>(state, fronts, out, first, rows, n_heads, dk, dv);
    return true;
}

void kda_step(const float* state, const float* q, const float* k, const float* v, const float* g, const float* beta,
              float* out, int n_heads, int dk, int dv, cudaStream_t stream) {
    if (n_heads <= 0 || dk <= 0 || dk > kMaxDk || dv <= 0) return;
    const int threads = ((dv + 31) / 32) * 32;
    kda_step_kernel<<<n_heads, threads, 0, stream>>>(const_cast<float*>(state), q, k, v, g, beta, out, dk, dv);
}

}  // namespace basalt::models::glm5next
