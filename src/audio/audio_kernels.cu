// src/audio/audio_kernels.cu - see audio_kernels.cuh.
#include "audio_kernels.cuh"

#include <cmath>
#include <cstdint>

namespace basalt::audio {

namespace {

__device__ __forceinline__ float clamp_val(float x, float lo, float hi) {
    if (lo > -INFINITY) x = fmaxf(x, lo);
    if (hi < INFINITY) x = fminf(x, hi);
    return x;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }

__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }

inline unsigned blocks(size_t total, int per) { return (unsigned) ((total + (size_t) per - 1) / (size_t) per); }

// One warp per (out_t, out_f) output pixel: 4 output channels per lane -> 128 channels total.
// w layout: [128, 1, 3, 3] row-major; mel layout: [F, 128]; out layout: [F1, 64, 128].
__global__ void sscp_conv0_k(const float* __restrict__ mel, const float* __restrict__ w, const float* __restrict__ norm_w,
                             float* __restrict__ out, int F, int F1, float eps) {
    const int pix = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (pix >= F1 * 64) return;
    const int out_t = pix / 64, out_f = pix % 64;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    float patch[9];
#pragma unroll
    for (int tap_t = 0; tap_t < 3; ++tap_t) {
        const int in_t = out_t * 2 + tap_t - 1;
#pragma unroll
        for (int tap_f = 0; tap_f < 3; ++tap_f) {
            const int in_f = out_f * 2 + tap_f - 1;
            patch[tap_t * 3 + tap_f] = (in_t >= 0 && in_t < F && in_f >= 0 && in_f < 128) ? mel[(size_t) in_t * 128 + in_f] : 0.f;
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int out_ch = i * 32 + lane;
        const float* ch_w = w + out_ch * 9;
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < 9; ++j) sum += patch[j] * ch_w[j];
        acc[i] = sum;
    }
    const float mean = warp_sum(acc[0] + acc[1] + acc[2] + acc[3]) * (1.0f / 128.0f);
    float var = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc[i] -= mean;
        var += acc[i] * acc[i];
    }
    const float inv_std = rsqrtf(warp_sum(var) * (1.0f / 128.0f) + eps);
    float* dst = out + (size_t) pix * 128;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int out_ch = i * 32 + lane;
        dst[out_ch] = fmaxf(0.f, acc[i] * inv_std * norm_w[out_ch]);
    }
}

// One warp per (out_t, out_f) output pixel: 1 output channel per lane -> 32 channels total.
// in layout: [F1, 64, 128]; w layout: [3, 3, 128, 32] (tap, input, output: the lanes read one run of 32 weights);
// out_bf16 layout: [T, 32, 32] = [T, 1024].
__global__ void sscp_conv1_k(const float* __restrict__ in, const float* __restrict__ w, const float* __restrict__ norm_w,
                             __nv_bfloat16* __restrict__ out, int F1, int T, float eps) {
    const int pix = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int out_ch = threadIdx.x & 31;
    if (pix >= T * 32) return;
    const int out_t = pix / 32, out_f = pix % 32;
    float sum = 0.f;
    for (int tap_t = 0; tap_t < 3; ++tap_t) {
        const int in_t = out_t * 2 + tap_t - 1;
        if (in_t < 0 || in_t >= F1) continue;
        for (int tap_f = 0; tap_f < 3; ++tap_f) {
            const int in_f = out_f * 2 + tap_f - 1;
            if (in_f < 0 || in_f >= 64) continue;
            const float* src = in + ((size_t) in_t * 64 + in_f) * 128;
            const int tap = tap_t * 3 + tap_f;
            const float* tap_w = w + (size_t) tap * 128 * 32 + out_ch;
            for (int in_ch = 0; in_ch < 128; ++in_ch) sum += src[in_ch] * tap_w[in_ch * 32];
        }
    }
    const float mean = warp_sum(sum) * (1.0f / 32.0f);
    const float centered = sum - mean;
    const float inv_std = rsqrtf(warp_sum(centered * centered) * (1.0f / 32.0f) + eps);
    out[(size_t) pix * 32 + out_ch] = __float2bfloat16_rn(fmaxf(0.f, centered * inv_std * norm_w[out_ch]));
}

// 1024-wide RMSNorm -> clamped BF16 (one warp per row: 32 values per lane).
__global__ void rmsnorm_1024_bf16_k(const float* __restrict__ x, const float* __restrict__ w, __nv_bfloat16* __restrict__ y,
                                    int T, float eps, float out_lo, float out_hi) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (row >= T) return;
    const float* x_row = x + (size_t) row * 1024;
    float v[32], sq_sum = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        v[i] = x_row[i * 32 + lane];
        sq_sum += v[i] * v[i];
    }
    const float inv_rms = rsqrtf(warp_sum(sq_sum) * (1.0f / 1024.0f) + eps);
    __nv_bfloat16* y_row = y + (size_t) row * 1024;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int col = i * 32 + lane;
        y_row[col] = __float2bfloat16_rn(clamp_val(v[i] * inv_rms * w[col], out_lo, out_hi));
    }
}

__global__ void silu_clamp_k(const float* __restrict__ g, __nv_bfloat16* __restrict__ y, size_t total,
                             float in_lo, float in_hi, float out_lo, float out_hi) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float v = clamp_val(g[i], in_lo, in_hi);
    y[i] = __float2bfloat16_rn(clamp_val(silu_f(v), out_lo, out_hi));
}

__global__ void norm_res_1024_k(float* __restrict__ x, const float* __restrict__ g, const float* __restrict__ w,
                                int T, float eps, float scale, float g_lo, float g_hi) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (row >= T) return;
    const float* g_row = g + (size_t) row * 1024;
    float v[32], sq_sum = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        v[i] = clamp_val(g_row[i * 32 + lane], g_lo, g_hi);
        sq_sum += v[i] * v[i];
    }
    const float inv_rms = rsqrtf(warp_sum(sq_sum) * (1.0f / 1024.0f) + eps) * scale;
    float* x_row = x + (size_t) row * 1024;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int col = i * 32 + lane;
        x_row[col] += v[i] * inv_rms * w[col];
    }
}

// Local causal sliding-window self-attention with relative position bias and tanh softcap.
// One warp per (t, head): 8 heads x 128 head_dim (4 dims per lane), context_left <= 16.
__global__ void local_attn_k(const float* __restrict__ qkv, const float* __restrict__ rel_k, const float* __restrict__ per_dim_scale,
                             __nv_bfloat16* __restrict__ out, int T, int ctx_left, float softcap,
                             ClampRange q_clamp, ClampRange k_clamp, ClampRange v_clamp, ClampRange out_clamp) {
    const int pair = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (pair >= T * 8) return;
    const int t = pair / 8, head = pair % 8;
    constexpr float kQScale = 0.12751743082459868f;  // (1 / sqrt(128)) / ln(2)
    constexpr float kKScale = 1.8946361239720115f;   // ln(1 + e) / ln(2)

    const float* q_ptr = qkv + (size_t) t * 3072 + head * 128;
    float q_reg[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int dim = i * 32 + lane;
        q_reg[i] = clamp_val(q_ptr[dim], q_clamp.lo, q_clamp.hi) * kQScale * per_dim_scale[dim];
    }

    const int max_past = ctx_left - 1;
    // HF sliding_window_mask_function((context_left - 1, 0)) uses strict (t - key_t < context_left - 1) -> at most context_left - 1 keys
    const int max_win = max_past > 0 ? max_past - 1 : 0;
    const int first_key = t > max_win ? t - max_win : 0;
    const int n_keys = t - first_key + 1;  // 1..ctx_left (<= 16)
    float scores[16];
    float max_score = -INFINITY;
    for (int j = 0; j < n_keys; ++j) {
        const int key_t = first_key + j;
        const int rel = max_past - (t - key_t);
        const float* k_ptr = qkv + (size_t) key_t * 3072 + 1024 + head * 128;
        const float* r_ptr = rel_k + (size_t) rel * 1024 + head * 128;
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int dim = i * 32 + lane;
            const float key = clamp_val(k_ptr[dim], k_clamp.lo, k_clamp.hi) * kKScale + r_ptr[dim];
            dot += q_reg[i] * key;
        }
        float score = warp_sum(dot);
        if (softcap > 0.f) score = softcap * tanhf(score / softcap);
        scores[j] = score;
        max_score = fmaxf(max_score, score);
    }

    float denom = 0.f;
    for (int j = 0; j < n_keys; ++j) {
        scores[j] = expf(scores[j] - max_score);
        denom += scores[j];
    }
    const float inv_denom = 1.0f / denom;

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < n_keys; ++j) {
        const float prob = scores[j] * inv_denom;
        const int key_t = first_key + j;
        const float* v_ptr = qkv + (size_t) key_t * 3072 + 2048 + head * 128;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int dim = i * 32 + lane;
            acc[i] += prob * clamp_val(v_ptr[dim], v_clamp.lo, v_clamp.hi);
        }
    }

    __nv_bfloat16* dst = out + (size_t) t * 1024 + head * 128;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int dim = i * 32 + lane;
        dst[dim] = __float2bfloat16_rn(clamp_val(acc[i], out_clamp.lo, out_clamp.hi));
    }
}

__global__ void glu_k(const float* __restrict__ g, float* __restrict__ out, size_t total, int cols,
                      float in_lo, float in_hi) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const size_t t = i / (size_t) cols;
    const int col = (int) (i - t * (size_t) cols);
    const float* g_row = g + t * (size_t) (2 * cols);
    const float value = clamp_val(g_row[col], in_lo, in_hi);
    const float gate = clamp_val(g_row[cols + col], in_lo, in_hi);
    out[i] = value * sigmoid_f(gate);
}

// Causal depthwise Conv1d (left_pad = K - 1) + RMSNorm(conv_norm_w) + SiLU + clamp -> BF16 (1024-wide).
__global__ void dwconv_norm_silu_1024_k(const float* __restrict__ glu, const float* __restrict__ dw_w,
                                        const float* __restrict__ norm_w, __nv_bfloat16* __restrict__ out,
                                        int T, int K, float eps, float out_lo, float out_hi) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (row >= T) return;
    float v[32], sq_sum = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int col = i * 32 + lane;
        const float* ch_w = dw_w + (size_t) col * K;
        float sum = 0.f;
        for (int j = 0; j < K; ++j) {
            const int src_t = row - (K - 1) + j;
            if (src_t >= 0) sum += glu[(size_t) src_t * 1024 + col] * ch_w[j];
        }
        v[i] = sum;
        sq_sum += sum * sum;
    }
    const float inv_rms = rsqrtf(warp_sum(sq_sum) * (1.0f / 1024.0f) + eps);
    __nv_bfloat16* out_row = out + (size_t) row * 1024;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int col = i * 32 + lane;
        out_row[col] = __float2bfloat16_rn(clamp_val(silu_f(v[i] * inv_rms * norm_w[col]), out_lo, out_hi));
    }
}

__global__ void clamp_add_k(float* __restrict__ x, const float* __restrict__ g, size_t total, float lo, float hi) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) x[i] += clamp_val(g[i], lo, hi);
}

__global__ void rmsnorm_1024_inplace_k(float* __restrict__ x, const float* __restrict__ w, int T, float eps) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (row >= T) return;
    float* x_row = x + (size_t) row * 1024;
    float v[32], sq_sum = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        v[i] = x_row[i * 32 + lane];
        sq_sum += v[i] * v[i];
    }
    const float inv_rms = rsqrtf(warp_sum(sq_sum) * (1.0f / 1024.0f) + eps);
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int col = i * 32 + lane;
        x_row[col] = v[i] * inv_rms * w[col];
    }
}

__global__ void to_bf16_k(const float* __restrict__ x, __nv_bfloat16* __restrict__ y, size_t total) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) y[i] = __float2bfloat16_rn(x[i]);
}

__global__ void bias_rmsnorm_1536_k(const float* __restrict__ g, const float* __restrict__ bias,
                                    __nv_bfloat16* __restrict__ y, int T, float eps) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (row >= T) return;
    const float* g_row = g + (size_t) row * 1536;
    float v[48], sq_sum = 0.f;
#pragma unroll
    for (int i = 0; i < 48; ++i) {
        const int col = i * 32 + lane;
        v[i] = g_row[col] + bias[col];
        sq_sum += v[i] * v[i];
    }
    const float inv_rms = rsqrtf(warp_sum(sq_sum) * (1.0f / 1536.0f) + eps);
    __nv_bfloat16* y_row = y + (size_t) row * 1536;
#pragma unroll
    for (int i = 0; i < 48; ++i) {
        const int col = i * 32 + lane;
        y_row[col] = __float2bfloat16_rn(v[i] * inv_rms);
    }
}

}  // namespace

void launch_sscp_conv0(const float* mel, const float* w, const float* norm_w, float* out, int F, int F1, float eps,
                       cudaStream_t s) {
    if (F1 > 0) sscp_conv0_k<<<blocks((size_t) F1 * 64, 4), 128, 0, s>>>(mel, w, norm_w, out, F, F1, eps);
}

void launch_sscp_conv1(const float* in, const float* w, const float* norm_w, __nv_bfloat16* out_bf16, int F1, int T,
                       float eps, cudaStream_t s) {
    if (T > 0) sscp_conv1_k<<<blocks((size_t) T * 32, 4), 128, 0, s>>>(in, w, norm_w, out_bf16, F1, T, eps);
}

void launch_audio_rmsnorm_bf16(const float* x, const float* w, __nv_bfloat16* y, int T, float eps, ClampRange out_clamp,
                               cudaStream_t s) {
    if (T > 0) rmsnorm_1024_bf16_k<<<blocks((size_t) T, 4), 128, 0, s>>>(x, w, y, T, eps, out_clamp.lo, out_clamp.hi);
}

void launch_audio_silu_clamp(const float* g, __nv_bfloat16* y, size_t total, ClampRange in_clamp, ClampRange out_clamp,
                             cudaStream_t s) {
    if (total > 0)
        silu_clamp_k<<<blocks(total, 256), 256, 0, s>>>(g, y, total, in_clamp.lo, in_clamp.hi, out_clamp.lo, out_clamp.hi);
}

void launch_audio_norm_res(float* x, const float* g, const float* w, int T, float eps, float scale, ClampRange g_clamp,
                           cudaStream_t s) {
    if (T > 0) norm_res_1024_k<<<blocks((size_t) T, 4), 128, 0, s>>>(x, g, w, T, eps, scale, g_clamp.lo, g_clamp.hi);
}

void launch_audio_local_attn(const float* qkv, const float* rel_k, const float* per_dim_scale, __nv_bfloat16* out_bf16, int T,
                             int context_left, float softcap, ClampRange q_clamp, ClampRange k_clamp, ClampRange v_clamp,
                             ClampRange out_clamp, cudaStream_t s) {
    if (T > 0)
        local_attn_k<<<blocks((size_t) T * 8, 4), 128, 0, s>>>(qkv, rel_k, per_dim_scale, out_bf16, T, context_left, softcap,
                                                               q_clamp, k_clamp, v_clamp, out_clamp);
}

void launch_audio_glu(const float* g, float* glu_out, int T, int cols, ClampRange in_clamp, cudaStream_t s) {
    const size_t total = (size_t) T * (size_t) cols;
    if (total > 0) glu_k<<<blocks(total, 256), 256, 0, s>>>(g, glu_out, total, cols, in_clamp.lo, in_clamp.hi);
}

void launch_audio_dwconv_norm_silu(const float* glu_in, const float* dw_w, const float* conv_norm_w, __nv_bfloat16* out_bf16,
                                   int T, int kernel_size, float eps, ClampRange out_clamp, cudaStream_t s) {
    if (T > 0)
        dwconv_norm_silu_1024_k<<<blocks((size_t) T, 4), 128, 0, s>>>(glu_in, dw_w, conv_norm_w, out_bf16, T, kernel_size,
                                                                      eps, out_clamp.lo, out_clamp.hi);
}

void launch_audio_clamp_add(float* x, const float* g, size_t total, ClampRange g_clamp, cudaStream_t s) {
    if (total > 0) clamp_add_k<<<blocks(total, 256), 256, 0, s>>>(x, g, total, g_clamp.lo, g_clamp.hi);
}

void launch_audio_rmsnorm_inplace(float* x, const float* w, int T, float eps, cudaStream_t s) {
    if (T > 0) rmsnorm_1024_inplace_k<<<blocks((size_t) T, 4), 128, 0, s>>>(x, w, T, eps);
}

void launch_audio_to_bf16(const float* x, __nv_bfloat16* y, size_t total, cudaStream_t s) {
    if (total > 0) to_bf16_k<<<blocks(total, 256), 256, 0, s>>>(x, y, total);
}

void launch_audio_bias_rmsnorm_1536(const float* g, const float* bias, __nv_bfloat16* y, int T, float eps, cudaStream_t s) {
    if (T > 0) bias_rmsnorm_1536_k<<<blocks((size_t) T, 4), 128, 0, s>>>(g, bias, y, T, eps);
}

}  // namespace basalt::audio
