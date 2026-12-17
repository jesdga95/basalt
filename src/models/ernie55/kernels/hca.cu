// src/models/ernie55/kernels/hca.cu - ERNIE-5.5 Heavily Compressed Attention (HCA) CUDA kernels:
//   - Q interleaved RoPE (last 64 dims of head_dim=512)
//   - KV RMSNorm + interleaved RoPE + sliding-window ring store (FP8 or FP16)
//   - 128:1 streaming compressor with additive APE[pos % 128], softmax-weighted sum, RMSNorm, YaRN RoPE, cache store
//   - Multi-query attention over compressed blocks + sliding window with per-head attn_sink
//   - Inverse interleaved RoPE on VHA-mixed attention output
#include "basalt/models/ernie55/kernels.hpp"

#include "basalt/kernels/mma_f16.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/models/ernie55/cache_layout.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <stdexcept>

// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.

#include "hca_common.cuh"
#include "hca_kernels.cuh"
#include "hca_mma512.cuh"

namespace basalt::models::ernie55 {

void hca_q_rope(float* q, const int32_t* pos, int n_tokens, int n_heads, int head_dim, float rms_eps,
                const RopeTable& rt, void* stream) {
    if (n_tokens <= 0) return;
    hca_q_norm_rope_kernel<<<dim3(n_heads, n_tokens), 32, 0, (cudaStream_t) stream>>>(q, pos, n_heads, head_dim,
                                                                                      rms_eps, rt);
}

void hca_inv_rope(float* o, const int32_t* pos, int n_tokens, int n_heads, int head_dim, const RopeTable& rt,
                  void* stream) {
    if (n_tokens <= 0) return;
    hca_inv_rope_kernel<<<dim3(n_heads, n_tokens), 32, 0, (cudaStream_t) stream>>>(o, pos, n_heads, head_dim, rt);
}

void hca_kv_norm_rope(const float* kv_in, const float* kv_norm_w, const int32_t* pos, int n_tokens, int head_dim,
                      float rms_eps, const RopeTable& rt, float* kv_rot, void* stream) {
    if (n_tokens <= 0) return;
    const size_t smem = (size_t) (head_dim + 16) * sizeof(float);
    hca_kv_norm_rope_kernel<<<n_tokens, 256, smem, (cudaStream_t) stream>>>(kv_in, kv_norm_w, pos, head_dim, rms_eps,
                                                                            rt, kv_rot);
}

void hca_win_commit(const float* kv_rot, const int32_t* pos, int n_tokens, int head_dim, int win_size,
                    uint8_t* win_cache, bool fp8, void* stream, int win_cap) {
    if (n_tokens <= 0) return;
    const int cap = win_cap > 0 ? win_cap : win_size;
    const int n_write = n_tokens < cap ? n_tokens : cap;
    const int start_t = n_tokens - n_write;
    const size_t smem = (size_t) (head_dim + 16) * sizeof(float);
    hca_win_commit_kernel<<<n_write, 256, smem, (cudaStream_t) stream>>>(kv_rot, pos, start_t, head_dim, cap,
                                                                         win_cache, fp8);
}

void hca_kv_store_window(const float* kv_in, const float* kv_norm_w, const int32_t* pos, int n_tokens, int head_dim,
                         int win_size, float rms_eps, const RopeTable& rt, uint8_t* win_cache, bool fp8, void* stream) {
    if (n_tokens <= 0) return;
    const int n_write = n_tokens < win_size ? n_tokens : win_size;
    const int start_t = n_tokens - n_write;
    const size_t smem = (size_t) (head_dim + 16) * sizeof(float);
    hca_kv_store_kernel<<<n_write, 256, smem, (cudaStream_t) stream>>>(kv_in, kv_norm_w, pos, start_t, head_dim,
                                                                       win_size, rms_eps, rt, win_cache, fp8);
}

void hca_compress(const float* ckv, const float* cscore, const float* ape, const float* norm_w, const int32_t* pos,
                  int n_tokens, int ratio, int head_dim, float rms_eps, const RopeTable& comp_rt,
                  float* state_kv, float* state_score, uint8_t* comp_cache, bool fp8, void* stream,
                  int64_t pos0_hint) {
    if (n_tokens <= 0) return;
    cudaStream_t st = (cudaStream_t) stream;
    const size_t smem = (size_t) (head_dim + 16) * sizeof(float);
    if (pos0_hint >= 0 && n_tokens >= ratio) {
        const int rem0 = (int) (pos0_hint % ratio);
        const int lead = rem0 == 0 ? 0 : std::min(n_tokens, ratio - rem0);
        if (lead > 0) {
            hca_compress_kernel<<<1, head_dim, smem, st>>>(ckv, cscore, ape, norm_w, pos, lead, ratio, head_dim,
                                                           rms_eps, comp_rt, state_kv, state_score, comp_cache, fp8);
        }
        const int left = n_tokens - lead;
        const int n_full = left / ratio;
        if (n_full > 0) {
            hca_compress_blocks_kernel<<<n_full, head_dim, smem, st>>>(
                ckv + (size_t) lead * head_dim, cscore + (size_t) lead * head_dim, ape, norm_w,
                (int) (pos0_hint + lead), ratio, head_dim, rms_eps, comp_rt, comp_cache, fp8);
        }
        const int tail = left - n_full * ratio;
        if (tail > 0) {
            const int off = lead + n_full * ratio;
            hca_compress_kernel<<<1, head_dim, smem, st>>>(
                ckv + (size_t) off * head_dim, cscore + (size_t) off * head_dim, ape, norm_w, pos + off, tail, ratio,
                head_dim, rms_eps, comp_rt, state_kv, state_score, comp_cache, fp8);
        }
        return;
    }
    bk::launch_pdl(hca_compress_kernel, dim3(1), dim3(head_dim), smem, st, ckv, cscore, ape, norm_w, pos,
                   n_tokens, ratio, head_dim, rms_eps, comp_rt, state_kv, state_score, comp_cache, fp8);
}

void hca_attention(const float* q, const uint8_t* comp_cache, const uint8_t* win_cache, const float* kv_rot,
                   const float* attn_sink, const int32_t* pos, int n_tokens, int n_heads, int head_dim, int win_size,
                   int ratio, bool fp8, float* out, void* stream, int win_cap) {
    if (n_tokens <= 0) return;
    const int cap = win_cap > 0 ? win_cap : win_size;
    if (head_dim == 512) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
        // the prefill pass: one tensor-core block per (32-head tile, token)
        if (n_tokens > 8) {
            // the dynamic shared-memory opt-in and the sm_80+ check, once per device and instantiation; a card that
            // rejects either keeps the scalar kernel
            static bk::mma_f16::MmaSmemCache smem_cache[2];
            const bool mma_usable =
                fp8 ? bk::mma_f16::mma_smem_ready(smem_cache[1], hca_attention_mma512_kernel<true>, mma512_smem())
                    : bk::mma_f16::mma_smem_ready(smem_cache[0], hca_attention_mma512_kernel<false>, mma512_smem());
            if (mma_usable) {
                const dim3 grid((n_heads + 16 * kMmaG - 1) / (16 * kMmaG), n_tokens);
                if (fp8)
                    hca_attention_mma512_kernel<true><<<grid, 256, mma512_smem(), (cudaStream_t) stream>>>(
                        q, comp_cache, win_cache, kv_rot, attn_sink, pos, n_heads, win_size, cap, ratio, out);
                else
                    hca_attention_mma512_kernel<false><<<grid, 256, mma512_smem(), (cudaStream_t) stream>>>(
                        q, comp_cache, win_cache, kv_rot, attn_sink, pos, n_heads, win_size, cap, ratio, out);
                return;
            }
        }
#endif
        hca_attention_gqa512_kernel<<<dim3((n_heads + 7) / 8, n_tokens), 256, 0, (cudaStream_t) stream>>>(
            q, comp_cache, win_cache, kv_rot, attn_sink, pos, n_heads, win_size, cap, ratio, fp8, out);
        return;
    }
    const size_t smem = (size_t) (2 * head_dim + 16) * sizeof(float);
    hca_attention_kernel<<<dim3(n_heads, n_tokens), 256, smem, (cudaStream_t) stream>>>(
        q, comp_cache, win_cache, kv_rot, attn_sink, pos, n_heads, head_dim, win_size, cap, ratio, fp8, out);
}


}  // namespace basalt::models::ernie55

#include "hca_split.cuh"
