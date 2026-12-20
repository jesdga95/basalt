// src/models/hyv3/kernels/ops.hpp - the hyv3 layers' own kernels: attention over 128-wide heads and the last launch of an
// expert block (the weighted sum of a token's expert rows, read from wherever the tier keeps them).
//
// Every activation is fp32 and every pointer device memory unless said otherwise; `stream` orders the launches.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::hyv3 {

/// Causal attention: row t (cell pos0 + t) of q [T][n_head][hd] over cells 0 .. pos0 + t of its KV head (head h reads
/// KV head h / (n_head / n_kv)), softmax at scale 1/sqrt(hd); out [T][n_head][hd]. The fp16 cache is [cell][n_kv][hd]. hd is 128.
void attn128(const float* q, const uint16_t* kc, const uint16_t* vc, float* out, int64_t pos0, int T, int n_head, int n_kv,
             cudaStream_t stream);

/// Most experts a token routes to, and most expert rows one block sums: kBlockTokens of them.
constexpr int kMaxExpertsPerToken = 16;
constexpr int kBlockTokens = 4;
constexpr int kMaxSumRows = kBlockTokens * kMaxExpertsPerToken;

/// A block's expert rows in the order the sum reads them: token t's k-th pick is p[t * K + k]; never null.
struct RowPtrs {
    const float* p[kMaxSumRows];
};

/// out[t][i] = sum over k < K of w[t * K + k] * p[t * K + k][i], K ascending.
void weighted_sum_block(const RowPtrs& rows, const float* w, int n_tokens, int K, int n, float* out, cudaStream_t stream);

/// The grouped experts of one block, as kernels::native_expert_grouped reads them.
struct ExpertPlan {
    unsigned long long ptr[kMaxSumRows];
    int32_t start[kMaxSumRows + 1];
    int32_t ng[1];
    int32_t dst[kMaxSumRows];
    int32_t tok[kMaxSumRows];
};
constexpr int kPlanWords = (int) (sizeof(ExpertPlan) / 4);

/// dst[0..n_words) = src[0..n_words) for `src` in host memory, the words riding in the kernel's parameters.
void put_words(const void* src, void* dst, int n_words, cudaStream_t stream);

}  // namespace basalt::models::hyv3
