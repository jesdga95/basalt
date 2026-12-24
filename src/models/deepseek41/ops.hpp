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
/// lab: x[s][i] += w[s] * d[i] for the 4 streams of one token.
void late_inject(float* x, const float* d, const float* w, int n, void* stream);

/// dst[0..n_words) = src[0..n_words) as a kernel, so mapped host memory reaches the device without a copy-engine job.
void copy_words(const void* src, void* dst, int n_words, void* stream);
/// lab: up to eight copies in one launch.
struct CopySpans {
    const int* from[8] = {};
    int* to[8] = {};
    int words[8] = {};
    int n = 0;
    void add(const void* f, void* t, int w) { from[n] = (const int*) f, to[n] = (int*) t, words[n++] = w; }
};
void copy_spans(const CopySpans& s, void* stream);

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

/// lab: a window's late rows (LAB_LATE_RAM): x[t][i] += sum_k r.w[t * n_rows + k] * r.p[t * n_rows + k][i] over the entries with a pointer.
constexpr int kLateRows = 64;
struct LateRows {
    const float* p[kLateRows];
    float w[kLateRows];
};
void add_late_rows(const LateRows& rows, int n_tokens, int n_rows, int n, float* x, void* stream);
/// lab: the weights, then the ids of a window to mapped host memory: whoever sees an id sees its weight.
void stage_routes(const int32_t* ids, const float* w, int32_t* to_ids, float* to_w, int n, void* stream);

/// out[r] = index of the first largest of x[r][0..n) for r < n_rows; `ws` is device scratch of argmax_workspace_bytes().
void argmax_rows(const float* x, int n_rows, int n, int32_t* out, void* ws, void* stream);
/// lab: out[r] = the chance of row r's best token (softmax over its n logits); `out` may be mapped host memory.
void row_sure(const float* x, int n_rows, int n, float* out, void* stream);

/// *out = index of the first largest of x[0..n); `ws` is device scratch of argmax_workspace_bytes().
void argmax_index(const float* x, int n, int32_t* out, void* ws, void* stream);
size_t argmax_workspace_bytes();

/// out[i] = sum_k w[k] * rows[k][i] for k < n_rows.
void weighted_sum_rows(const float* rows, const float* w, int n_rows, int n, float* out, void* stream);

}  // namespace basalt::models::deepseek41
