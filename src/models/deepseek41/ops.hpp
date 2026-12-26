// src/models/deepseek41/ops.hpp - small device helpers the layer loop needs besides the kernel agents' pieces.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::models::deepseek41 {

/// out[t][i] = x[t][i] / sqrt(mean(x[t]^2) + eps) * w[i] for n_tokens rows of n floats (out may alias x).
void rms_norm(const float* x, const float* w, int n_tokens, int n, float eps, float* out, void* stream);

/// out[i] += a[i].
void add_inplace(float* out, const float* a, int n, void* stream);

/// out[i] = a[i] + b[i].
void add(const float* a, const float* b, float* out, int n, void* stream);

/// dst[0..n_words) = src[0..n_words) as a kernel, so mapped host memory reaches the device without a copy-engine job.
void copy_words(const void* src, void* dst, int n_words, void* stream);

/// Words one put_words launch carries; longer puts step through kPutWordsMid or kPutWordsWide.
constexpr int kPutWords = 256;
constexpr int kPutWordsMid = 1024;
constexpr int kPutWordsWide = 3072;

/// dst[0..n_words) = src[0..n_words) for `src` in host memory: the words travel in the kernel's parameters, so the device
/// never reads host memory, which a busy bus makes slow.
void put_words(const void* src, void* dst, int n_words, void* stream);

/// dst[0..n) = src[0..n) (n a multiple of 4, device rows to mapped host memory or back), as a kernel of one vector move
/// per thread.
void copy_rows(const float* src, float* dst, int n, void* stream);

/// Copies n_tokens x n_embd floats from `x` to mapped host memory `dst_host` and quantizes `x` to Q8_1 blocks at
/// `dst_q8_1` in a single pass (bitwise identical to copy_rows + quantize_q8_1_rows).
void stage_rows_q8_1(const float* x, float* dst_host, void* dst_q8_1, int n_tokens, int n_embd, void* stream);

/// Replicates each token row src[t][0..n_embd) into all kHcMult streams dst[t][s][0..n_embd) (n_embd a multiple of 4).
void broadcast_streams(const float* src, float* dst, int n_tokens, int n_embd, void* stream);

/// One row pointer per routed expert; a pointer may be device memory or mapped host memory.
struct RowPtrs {
    const float* p[8];
};

/// out[i] = sum_k w[k] * r.p[k][i] for k < n_rows (the same order of summation as weighted_sum_rows).
/// With `add` set, out[i] = (sum) + add[i].
void weighted_sum_row_ptrs(const RowPtrs& rows, const float* w, int n_rows, int n, float* out, void* stream,
                           const float* add = nullptr);

/// Row pointers of a window: token t's k-th routed expert is p[t * n_rows + k] (a window of up to kWindowRowPtrs entries).
constexpr int kWindowRowPtrs = 512;
struct WindowRowPtrs {
    const float* p[kWindowRowPtrs];
};

/// out[t][i] = sum_k w[t * n_rows + k] * r.p[t * n_rows + k][i] (+ add[t][i]), for t < n_tokens; each token sums in the
/// same order as weighted_sum_row_ptrs.
void weighted_sum_window(const WindowRowPtrs& rows, const float* w, int n_tokens, int n_rows, int n, float* out,
                         void* stream, const float* add = nullptr);

/// out[r] = index of the first largest of x[r][0..n) for r < n_rows; `ws` is device scratch of argmax_workspace_bytes().
void argmax_rows(const float* x, int n_rows, int n, int32_t* out, void* ws, void* stream);

/// *out = index of the first largest of x[0..n); `ws` is device scratch of argmax_workspace_bytes().
void argmax_index(const float* x, int n, int32_t* out, void* ws, void* stream);
size_t argmax_workspace_bytes();

/// out[i] = sum_k w[k] * rows[k][i] for k < n_rows.
void weighted_sum_rows(const float* rows, const float* w, int n_rows, int n, float* out, void* stream);

}  // namespace basalt::models::deepseek41
