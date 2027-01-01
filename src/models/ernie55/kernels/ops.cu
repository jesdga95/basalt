// src/models/ernie55/kernels/ops.cu - ERNIE-5.5-Flash CUDA kernels:
//   - mHC with ERNIE's exact RMS factor 1 / (sqrt(mean) + rms_eps) and row-major destination-first comb[d, s]
//   - mHC final contraction head (hc_head_fn, hc_head_scale, hc_head_base)
//   - FP32 LM-head multimax
//   - SiTU-GLU (beta * tanh(g / beta) * sigmoid(g) * linear_beta * tanh(u / linear_beta))
//   - Split-feature MoE router (sigmoid(l0) + sigmoid(l1) + bias + top-K + renorm + learnable per-expert scale)
//   - VHA PostMix, sigmoid output gate, LayerNorm, orthonormal Hadamard-128, weighted sum, RoPE tables
#include "basalt/models/ernie55/kernels.hpp"

#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/throw.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>

// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.

namespace basalt::models::ernie55 {

// ---- RoPE tables ----------------------------------------------------------------------------------------------

namespace {

float yarn_corr_dim(int n_dims, int n_ctx_orig, float n_rot, float base) {
    return n_dims * std::log((float) n_ctx_orig / (n_rot * 2.0f * 3.14159265358979323846f)) / (2.0f * std::log(base));
}

}  // namespace

RopeTable make_rope_table(float freq_base, float freq_scale, float ext_factor, float attn_factor, float beta_fast,
                          float beta_slow, int n_ctx_orig) {
    constexpr int n_dims = 64;
    const float lo = ext_factor != 0.0f ? std::max(0.0f, std::floor(yarn_corr_dim(n_dims, n_ctx_orig, beta_fast, freq_base))) : 0.0f;
    const float hi = ext_factor != 0.0f ? std::min((float) (n_dims - 1), std::ceil(yarn_corr_dim(n_dims, n_ctx_orig, beta_slow, freq_base))) : 0.0f;
    const float theta_scale = std::pow(freq_base, -2.0f / (float) n_dims);
    RopeTable t{};
    float extrap = 1.0f;
    for (int i = 0; i < n_dims / 2; ++i) {
        float step = freq_scale * extrap;
        if (ext_factor != 0.0f) {
            const float y = ((float) i - lo) / std::max(0.001f, hi - lo);
            const float ramp = (1.0f - std::min(1.0f, std::max(0.0f, y))) * ext_factor;
            step = step * (1.0f - ramp) + extrap * ramp;
        }
        t.step[i] = step;
        extrap *= theta_scale;
    }
    t.mscale = attn_factor;
    if (ext_factor != 0.0f) t.mscale *= 1.0f + 0.1f * std::log(1.0f / freq_scale);
    return t;
}

RopeTable rope_table_plain(float freq_base) { return make_rope_table(freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0); }

RopeTable rope_table_yarn(float freq_base, float factor, float beta_fast, float beta_slow, int n_ctx_orig) {
    const float freq_scale = 1.0f / factor;
    const float attn_factor = 1.0f / (1.0f + 0.1f * std::log(1.0f / freq_scale));
    return make_rope_table(freq_base, freq_scale, 1.0f, attn_factor, beta_fast, beta_slow, n_ctx_orig);
}

}  // namespace basalt::models::ernie55

#include "ops_mhc.cuh"
#include "ops_elementwise.cuh"

namespace basalt::models::ernie55 {

size_t mhc_workspace_bytes(int n_tokens) {
    return (size_t) n_tokens * kHcSplits * kSlots * sizeof(float);
}

void mhc_mixes(const float* x, const float* hc_fn, const float* hc_scale, const float* hc_base, int n_tokens,
               int n_embd, float rms_eps, float hc_eps, int sinkhorn_iters, float* workspace, float* coef,
               void* stream) {
    const int flat = kHcMult * n_embd;
    if (flat % (kHcSplits * 4) || sinkhorn_iters < 1) basalt::throw_invalid("ernie55 mhc_mixes: geometry");
    cudaStream_t st = (cudaStream_t) stream;
    if (n_tokens > 8 && (flat % 256) == 0) {
        mhc_mixes_prefill_kernel<<<(n_tokens + 7) / 8, 256, 0, st>>>(
            x, hc_fn, hc_scale, hc_base, n_tokens, flat, rms_eps, hc_eps, sinkhorn_iters, coef);
        return;
    }
    bk::launch_pdl(mhc_partial_kernel, dim3(kHcSplits, kHcCoef, n_tokens), dim3(kThreads), 0, st, x, hc_fn, flat, kHcCoef, workspace);
    bk::launch_pdl(mhc_coef_ernie_kernel, dim3(n_tokens), dim3(32), 0, st, (const float*) workspace, hc_scale, hc_base, flat,
                   rms_eps, hc_eps, sinkhorn_iters, coef);
}

void mhc_pre(const float* x, const float* coef, int coef_stride, int n_tokens, int n_embd, float* out, void* stream) {
    const int n4 = n_embd / 4;
    bk::launch_pdl(mhc_pre_kernel, dim3((n4 + 127) / 128, n_tokens), dim3(128), 0, (cudaStream_t) stream, x, coef, coef_stride,
                   n_embd, out);
}

void mhc_post(const float* f, const float* x, const float* coef, int coef_stride, int n_tokens, int n_embd,
              float* out, void* stream, const float* f2) {
    const int n4 = n_embd / 4;
    bk::launch_pdl(mhc_post_kernel, dim3((n4 + 127) / 128, n_tokens), dim3(128), 0, (cudaStream_t) stream, f, f2, x, coef,
                   coef_stride, n_embd, out);
}

void mhc_contract(const float* x, const float* hc_head_fn, const float* hc_head_scale, const float* hc_head_base,
                  int n_tokens, int n_embd, float rms_eps, float hc_eps, float* workspace, float* coef4, float* out,
                  void* stream) {
    const int flat = kHcMult * n_embd;
    cudaStream_t st = (cudaStream_t) stream;
    bk::launch_pdl(mhc_partial_kernel, dim3(kHcSplits, 4, n_tokens), dim3(kThreads), 0, st, x, hc_head_fn, flat, 4, workspace);
    bk::launch_pdl(mhc_contract_coef_kernel, dim3(n_tokens), dim3(32), 0, st, (const float*) workspace, hc_head_scale, hc_head_base,
                   flat, rms_eps, hc_eps, coef4);
    mhc_pre(x, coef4, 4, n_tokens, n_embd, out, stream);
}

void broadcast_streams(const float* x, int n_tokens, int n_embd, float* out, void* stream) {
    bk::launch_pdl(broadcast_streams_kernel, dim3((n_embd + 255) / 256, n_tokens), dim3(256), 0, (cudaStream_t) stream, x, n_embd, out);
}

void multimax_f32(float* logits, const float* ranges, const float* ts, int n_tokens, int n_vocab, void* stream) {
    if (n_tokens <= 0 || n_vocab <= 0) return;
    bk::launch_pdl(multimax_kernel, dim3((n_vocab + 255) / 256, n_tokens), dim3(256), 0, (cudaStream_t) stream, logits, ranges, ts,
                   n_vocab);
}

void situ_glu_f32(const float* gate, const float* up, int n_tokens, int n_ff, float beta, float linear_beta,
                  float* out, void* stream) {
    const int64_t n = (int64_t) n_tokens * n_ff;
    if (n <= 0) return;
    bk::launch_pdl(situ_glu_kernel, dim3((unsigned) ((n + 255) / 256)), dim3(256), 0, (cudaStream_t) stream, gate, up, n, beta,
                   linear_beta, out);
}

void put_words(const void* src, void* dst, int n_words, void* stream) {
    if (n_words <= 0) return;
    if (n_words > kPutWords) basalt::throw_invalid("ernie55 put_words: n_words");
    PutWords w;
    std::memcpy(w.w, src, (size_t) n_words * sizeof(int));
    put_words_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(w, (int*) dst, n_words);
}

void wait_word_mark(const uint32_t* word, uint32_t value, uint32_t* mark, void* stream) {
    wait_word_mark_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(word, value, mark);
}

void l2_read_ahead(const L2Ranges& r, uint32_t* mark, uint32_t value, void* stream) {
    l2_read_ahead_kernel<<<kReadAheadBlocks, 32, 0, (cudaStream_t) stream>>>(r, mark, value);
}

void bf16_widen_f32(const uint16_t* in, float* out, int64_t n, void* stream) {
    if (n <= 0) return;
    bf16_widen_kernel<<<(unsigned) ((n + 1023) / 1024), 256, 0, (cudaStream_t) stream>>>(in, out, n);
}

void split_sigmoid_route(const float* logits, const float* bias, const float* scale, int n_tokens, int n_expert,
                         int top_k, bool renorm, int32_t* ids, float* weights, void* stream,
                         kernels::ResidentTabs held, float route_prior) {
    if (n_tokens <= 0) return;
    if (n_expert <= 512 && top_k <= n_expert) {
        bk::launch_pdl(split_sigmoid_route_sort_kernel, dim3(n_tokens), dim3(256), 0, (cudaStream_t) stream, logits, bias, scale,
                       n_expert, top_k, renorm, ids, weights, held, route_prior);
        return;
    }
    const size_t smem = (size_t) (2 * n_expert) * sizeof(float);
    bk::launch_pdl(split_sigmoid_route_kernel, dim3(n_tokens), dim3(256), smem, (cudaStream_t) stream, logits, bias, scale, n_expert,
                   top_k, renorm, ids, weights, held, route_prior);
}

void vha_postmix_f32(const float* in, const float* mix, int n_tokens, int n_heads, int head_dim, float* out,
                     void* stream, bool head_major) {
    if (n_tokens <= 0) return;
    bk::launch_pdl(vha_postmix_kernel, dim3((head_dim + 127) / 128, n_heads, n_tokens), dim3(128), 0, (cudaStream_t) stream, in, mix,
                   n_tokens, n_heads, head_dim, head_major, out);
}

void sigmoid_gate_mul_f32(float* z, const float* gate, int64_t n, void* stream) {
    if (n <= 0) return;
    bk::launch_pdl(sigmoid_gate_mul_kernel, dim3((unsigned) ((n + 255) / 256)), dim3(256), 0, (cudaStream_t) stream, z, gate, n);
}

void layernorm_f32(const float* x, const float* weight, const float* bias, int n_tokens, int dim, float eps,
                   float* out, void* stream) {
    if (n_tokens <= 0) return;
    const int threads = dim <= 128 ? 128 : 256;
    bk::launch_pdl(layernorm_kernel, dim3((unsigned) n_tokens), dim3((unsigned) threads), 0, (cudaStream_t) stream, x,
                   weight, bias, dim, eps, out);
}

void hadamard_128_f32(float* x, int n_rows, void* stream) {
    if (n_rows <= 0) return;
    bk::launch_pdl(hadamard_128_kernel, dim3((unsigned) n_rows), dim3(128), 0, (cudaStream_t) stream, x);
}

void weighted_sum_f32(const float* exp_out, const float* weights, int n_tokens, int top_k, int dim, float* out,
                      void* stream) {
    if (n_tokens <= 0) return;
    bk::launch_pdl(weighted_sum_kernel, dim3((dim + 255) / 256, n_tokens), dim3(256), 0, (cudaStream_t) stream, exp_out, weights,
                   top_k, dim, out);
}

void weighted_sum_mapped_f32(const float* pair_rows, const int32_t* pair_map, const float* weights, int n_tokens,
                             int top_k, int dim, float* out, void* stream) {
    if (n_tokens <= 0) return;
    weighted_sum_mapped_kernel<<<dim3((dim + 255) / 256, n_tokens), 256, 0, (cudaStream_t) stream>>>(
        pair_rows, pair_map, weights, top_k, dim, out);
}

void gather_f32_to_f16(const float* x, const int32_t* tok, uint16_t* dst, int64_t rows, int n, void* stream) {
    const int64_t total = rows * n;
    if (total <= 0) return;
    gather_f32_to_f16_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, tok, dst, total, n);
}

void cast_f32_to_f16(const float* x, uint16_t* dst, int64_t total, void* stream) {
    if (total <= 0) return;
    if ((total & 3) == 0 && (((uintptr_t) x & 15) == 0) && (((uintptr_t) dst & 7) == 0)) {
        const int64_t n4 = total >> 2;
        cast_f32_to_f16_vec4_kernel<<<(unsigned) ((n4 + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
            (const float4*) x, (uint2*) dst, n4);
    } else {
        cast_f32_to_f16_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, dst, total);
    }
}

void cast_f16_to_f32(const uint16_t* x, float* dst, int64_t total, void* stream) {
    if (total <= 0) return;
    if ((total & 3) == 0 && (((uintptr_t) x & 7) == 0) && (((uintptr_t) dst & 15) == 0)) {
        const int64_t n4 = total >> 2;
        cast_f16_to_f32_vec4_kernel<<<(unsigned) ((n4 + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
            (const uint2*) x, (float4*) dst, n4);
    } else {
        cast_f16_to_f32_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, dst, total);
    }
}

void gather_f16(const uint16_t* x_f16, const int32_t* tok, uint16_t* dst, int64_t rows, int n, void* stream) {
    if (rows <= 0 || n <= 0) return;
    if ((n & 7) == 0 && (((uintptr_t) x_f16 & 15) == 0) && (((uintptr_t) dst & 15) == 0)) {
        const int n8 = n >> 3;
        gather_f16_vec8_kernel<<<dim3((unsigned) ((n8 + 255) / 256), (unsigned) rows), 256, 0, (cudaStream_t) stream>>>(
            (const uint4*) x_f16, tok, (uint4*) dst, rows, n8);
    } else {
        const int64_t total = rows * (int64_t) n;
        gather_f16_scalar_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
            x_f16, tok, dst, total, n);
    }
}

void situ_glu_interleaved_f16(const float* gu, uint16_t* h, int64_t rows, int n_ff, float beta, float linear_beta,
                              void* stream) {
    const int64_t n = rows * n_ff;
    if (n <= 0) return;
    situ_glu_interleaved_f16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        gu, h, n, beta, linear_beta);
}

namespace {
// [T][G][w] <-> [G][T][w]: block (row, group) moves one row of w floats
__global__ void group_transpose_kernel(const float* __restrict__ src, int n_tokens, int n_groups, int w, bool to_groups,
                                       float* __restrict__ dst) {
    bk::pdl_wait();
    const int t = blockIdx.x, g = blockIdx.y;
    const float* s = src + (to_groups ? ((size_t) t * n_groups + g) : ((size_t) g * n_tokens + t)) * w;
    float* d = dst + (to_groups ? ((size_t) g * n_tokens + t) : ((size_t) t * n_groups + g)) * w;
    for (int c = threadIdx.x * 4; c < w; c += blockDim.x * 4)
        *reinterpret_cast<float4*>(d + c) = *reinterpret_cast<const float4*>(s + c);
}
}  // namespace

void hca_groups_split_f32(const float* src, int n_tokens, int n_groups, int gin, float* dst, void* stream) {
    if (n_tokens <= 0) return;
    bk::launch_pdl(group_transpose_kernel, dim3(n_tokens, n_groups), dim3(256), 0, (cudaStream_t) stream, src, n_tokens, n_groups, gin,
                   true, dst);
}

void hca_groups_merge_f32(const float* src, int n_tokens, int n_groups, int gout, float* dst, void* stream) {
    if (n_tokens <= 0) return;
    bk::launch_pdl(group_transpose_kernel, dim3(n_tokens, n_groups), dim3(256), 0, (cudaStream_t) stream, src, n_tokens, n_groups, gout,
                   false, dst);
}

void hca_group_split_f32(const float* src, int n_tokens, int n_groups, int grp, int gin, float* dst, void* stream) {
    if (n_tokens <= 0) return;
    hca_group_split_kernel<<<dim3((gin + 255) / 256, n_tokens), 256, 0, (cudaStream_t) stream>>>(src, n_groups, grp,
                                                                                                 gin, dst);
}

void hca_group_merge_f32(const float* src, int n_tokens, int n_groups, int grp, int gout, float* dst, void* stream) {
    if (n_tokens <= 0) return;
    hca_group_merge_kernel<<<dim3((gout + 255) / 256, n_tokens), 256, 0, (cudaStream_t) stream>>>(src, n_groups, grp,
                                                                                                  gout, dst);
}

void add_f32(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    bk::launch_pdl(add_f32_kernel, dim3((unsigned) ((n + 255) / 256)), dim3(256), 0, (cudaStream_t) stream, dst, src, n);
}

}  // namespace basalt::models::ernie55

#include "ops_window.cuh"
