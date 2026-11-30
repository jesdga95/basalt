// include/basalt/kernels/row_norm.hpp - RMS norms of fp32 rows of up to 8192 values, alone and fused with the hyper-connection
// collapse that feeds them.
//
// A call takes T tokens (any T >= 1) and the result for a token does not depend on T. `stream` may be null (the call then
// synchronises).
#pragma once

namespace basalt::kernels {

/// out[t][i] = x[t][i] * rsqrt(mean(x[t]^2) + eps) * w[i], one fp32 row of n (multiple of 4, at most 8192) per token.
void rms_norm_rows(const float* x, const float* w, int n_tokens, int n, float eps, float* out, void* stream);

/// hc_pre followed by rms_norm_rows in one launch: cur = hc_pre(x, pre) is stored, out = rms_norm(cur) * w.
void hc_pre_rms_norm(const float* x, const float* pre, int pre_stride, const float* w, int n_tokens, int n, float eps,
                     float* cur, float* out, void* stream);

/// out[t][i] = (x[t][i] - mean) * rsqrt(var + eps) * w[i] + b[i], with mean and var over the row in double, in index
/// order: the arithmetic a host reference does term for term. One thread a row (n up to 4096).
void layernorm_affine_rows(const float* x, const float* w, const float* b, int n_tokens, int n, float eps, float* out,
                           void* stream);

/// rms_norm_rows and the q8_1 blocks of the row it writes, in one launch: `out` is that call's bytes, and
/// `out_q8` is native_quantize_q8_1(out, out_q8, n, n_tokens)'s (row t at t * n / 32 blocks of 36 bytes).
void rms_norm_rows_q8_1(const float* x, const float* w, int n_tokens, int n, float eps, float* out, void* out_q8,
                        void* stream);

/// The same for hc_pre_rms_norm: `cur` and `out` are that call's bytes, `out_q8` the q8_1 blocks of `out`.
void hc_pre_rms_norm_q8_1(const float* x, const float* pre, int pre_stride, const float* w, int n_tokens, int n,
                          float eps, float* cur, float* out, void* out_q8, void* stream);

}  // namespace basalt::kernels
