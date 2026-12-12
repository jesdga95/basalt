// src/models/nemotronh/kernels/ops.hpp - the nemotronh layers' own kernels: the Mamba-2 mixer (its causal conv, the
// selective scan, the gated group norm), attention over 128-wide heads with no positional encoding, relu^2, and the
// last launch of an expert block (the weighted sum of a token's expert rows, read from wherever the tier keeps them).
//
// Every activation is fp32 and every pointer device memory unless said otherwise; `stream` orders the launches.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::nemotronh {

// ---- Mamba-2 ------------------------------------------------------------------------------------------------------

/// The causal conv of a window and SiLU: out[t][c] = silu(bias[c] + sum_k w[c][k] * x(t - (K-1) + k)), where x(j) is
/// row j of `in` (rows `ld` floats apart) for j >= 0 and history row (K-1) + j before the window. `hist` [K-1][C] holds
/// the K-1 inputs before the window; `conv_hist_update` moves it on.
void mamba_conv(const float* in, int ld, const float* w, const float* bias, const float* hist, float* out, int T, int C,
                int K, cudaStream_t stream);
/// `hist` [K-1][C] becomes the last K-1 inputs of [hist ; the window's rows].
void conv_hist_update(float* hist, const float* in, int ld, int T, int C, int K, cudaStream_t stream);

/// The selective scan over a window, one token after the other, the FP32 state carried in `state` [H][P][N]:
///   dt = softplus(dt_raw[t][h] + dt_bias[h]),  S = exp(dt A[h]) S + dt x[t][h] B[t][g]^T,
///   y[t][h][p] = sum_n S[p][n] C[t][g][n] + D[h] x[t][h][p],  g = h / (H / G).
/// `xbc` [T][H*P + 2*G*N] is the conv's output (x, then B, then C); `dt_raw` rows are `ld_dt` floats apart; `y` [T][H*P].
/// N is a multiple of 32 and P * N / 32 at most 1024. With `snap`, the state after row `snap_row` is also written there
/// (a drafted window's state after its first row, for a draft the next window does not keep).
void ssd_scan(const float* xbc, const float* dt_raw, int ld_dt, const float* A, const float* D, const float* dt_bias,
              float* state, float* y, int T, int H, int P, int G, int N, cudaStream_t stream, float* snap = nullptr,
              int snap_row = -1);

/// out[t][i] = w[i] * rmsnorm_group(y[t][i] * silu(z[t][i])), the RMS taken over each of `groups` equal runs of `n`.
/// `z` rows are `ld_z` floats apart.
void gated_group_norm(const float* y, const float* z, int ld_z, const float* w, float* out, int T, int n, int groups,
                      float eps, cudaStream_t stream);

// ---- attention ----------------------------------------------------------------------------------------------------

/// Rows t of `k` and `v` [T][n_kv][hd] into the fp16 cache [cell][n_kv][hd] at cell pos0 + t.
void kv_write(const float* k, const float* v, uint16_t* kc, uint16_t* vc, int64_t pos0, int T, int n_kv, int hd,
              cudaStream_t stream);
/// Causal attention: row t (cell pos0 + t) of q [T][n_head][hd] over cells 0 .. pos0 + t of its KV head (head h reads
/// KV head h / (n_head / n_kv)), softmax at scale 1/sqrt(hd); out [T][n_head][hd]. hd is 128.
void attn128(const float* q, const uint16_t* kc, const uint16_t* vc, float* out, int64_t pos0, int T, int n_head, int n_kv,
             cudaStream_t stream);

// ---- the MLPs -----------------------------------------------------------------------------------------------------

/// x[i] = max(x[i], 0)^2.
void relu2(float* x, int64_t n, cudaStream_t stream);

// ---- the expert block ---------------------------------------------------------------------------------------------

/// Most experts a token routes to (Nemotron 3 Super: 22), and most expert rows one block sums: kBlockTokens of them.
constexpr int kMaxExpertsPerToken = 32;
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

// ---- a prompt chunk's experts -------------------------------------------------------------------------------------

/// h[r][i] = max(s_up u[r][i], 0)^2 s_down over `rows` rows of n_ff values. Without `tails` the scales are 1; with them
/// row r belongs to expert q where bounds[q] <= r < bounds[q + 1] (q < n), whose NVFP4 FP32 scales are the 16 bytes at
/// tails + 16 q: {s_up, s_up, s_down, 0}.
void relu2_rows(const float* u, float* h, int64_t rows, int n_ff, const float* tails, const int32_t* bounds, int n,
                cudaStream_t stream);

/// out[tok[r]][i] += w[pair[r]] * rows[r][i] for r < n_rows: one expert's rows of a prompt span, whose tokens are all
/// different (`rows` and `out` n floats apart).
void scatter_rows_add(const float* rows, const int32_t* tok, const int32_t* pair, const float* w, int n_rows, int n, float* out,
                      cudaStream_t stream);

}  // namespace basalt::models::nemotronh
