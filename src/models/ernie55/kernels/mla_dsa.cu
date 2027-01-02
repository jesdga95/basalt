// src/models/ernie55/kernels/mla_dsa.cu - ERNIE-5.5 MLA-DSA + Lightning Indexer CUDA kernels:
//   - Q/K interleaved RoPE + latent KV cache store (FP8 fp8_ds_mla or FP16)
//   - Lightning Indexer prepare: LayerNorm(k), partial NeoX RoPE (leading 64 dims), orthonormal Hadamard-128,
//     MXFP4 (FP8 mode) or FP16 indexer K cache store
//   - Lightning Indexer scoring (ReLU(iq . ik) * weights * (1 / sqrt(idx_dim * idx_heads))), top-K over [0..pos-win),
//     merged with trailing sliding window [max(0, pos-win+1)..pos]
//   - Absorbed sparse MLA attention over selected positions with per-head softmax_offset sink and Q8_0 kv_b_proj
#include "basalt/models/ernie55/kernels.hpp"
#include "basalt/kernels/mma_f16.cuh"
#include "basalt/kernels/mxfp4_scale.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/ernie55/cache_layout.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>


#include <algorithm>
#include <cfloat>
#include <cmath>

// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.

#include "mla_dsa_common.cuh"
#include "mla_dsa_store.cuh"
#include "mla_dsa_indexer.cuh"
#include "mla_dsa_topk.cuh"
#include "mla_dsa_attention.cuh"
#include "mla_dsa_mma512.cuh"

namespace basalt::models::ernie55 {
namespace {

// Dequantizes `n_keys` rows of `idx_k_cache[k0 .. k0+n_keys)` into BF16 `[n_keys, idx_dim]` for Tensor-Core GEMM.
// Every MXFP4 E2M1 value (3-bit mantissa, 8-bit UE8M0 exponent) is bit-exact in BF16 with zero overflow/underflow.
__global__ void dsa_dequant_idx_k_bf16_kernel(const uint8_t* __restrict__ idx_k_cache, int k0, int idx_dim, bool fp8,
                                              uint16_t* __restrict__ k_bf16) {
    const int r = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= idx_dim) return;
    const size_t cell = (size_t) (k0 + r);
    float v;
    if (!fp8) {
        const __half* row = reinterpret_cast<const __half*>(idx_k_cache) + cell * (size_t) idx_dim;
        v = __half2float(row[d]);
    } else {
        const uint8_t* row = idx_k_cache + cell * (size_t) kIdxFp4RowBytes;
        const uint8_t byte = row[d >> 1];
        const uint8_t nib = (d & 1) ? (byte >> 4) : (byte & 0x0F);
        const float sc = ldexpf(1.0f, (int) row[64 + (d >> 5)] - 127);
        v = kE2M1[nib] * sc;
    }
    k_bf16[(size_t) r * idx_dim + d] = __bfloat16_as_ushort(__float2bfloat16(v));
}

// Reduces cuBLAS dot products `dots[(t * idx_heads + h) * tile_k + j]` across heads into `scores_buf[t * stride + k0 + j]`.
__global__ void dsa_indexer_reduce_tile_kernel(const float* __restrict__ dots, const float* __restrict__ iweights,
                                               const int32_t* __restrict__ pos, int idx_heads, int idx_dim, int top_k,
                                               int win_size, int k0, int tile_k, float* __restrict__ scores_buf,
                                               int scores_stride) {
    const int t = blockIdx.y;
    const int p = pos[t];
    const int seq_len = p + 1;
    const int older_n = seq_len > win_size ? (seq_len - win_size) : 0;
    if (older_n <= top_k) return;

    __shared__ float sw[64];
    const float wscale = rsqrtf((float) (idx_dim * idx_heads));
    if (threadIdx.x < idx_heads) sw[threadIdx.x] = iweights[(size_t) t * idx_heads + threadIdx.x] * wscale;
    __syncthreads();

    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= tile_k || k0 + j >= older_n) return;

    const float* base = dots + (size_t) t * idx_heads * tile_k + j;
    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const float d = base[(size_t) h * tile_k];
        if (d > 0.0f) total = fmaf(d, sw[h], total);
    }
    scores_buf[(size_t) t * scores_stride + k0 + j] = total;
}

}  // namespace

void dsa_qkv_rope_and_store(float* q, const float* kv_a, const float* kv_norm_w, const int32_t* pos, int n_tokens,
                            int n_heads, int qk_nope, int qk_rope, int kv_lora, float rms_eps, const RopeTable& rt,
                            uint8_t* kv_cache, bool fp8, void* stream) {
    if (n_tokens <= 0) return;
    cudaStream_t st = (cudaStream_t) stream;
    bk::launch_pdl(dsa_q_rope_kernel, dim3(n_heads, n_tokens), dim3(32), 0, st, q, pos, n_heads, qk_nope, qk_rope, rt);
    const size_t smem = (size_t) (kv_lora + qk_rope + 16) * sizeof(float);
    bk::launch_pdl(dsa_kv_store_kernel, dim3((unsigned) n_tokens), dim3(256), smem, st, kv_a, kv_norm_w, pos, kv_lora,
                   qk_rope, rms_eps, rt, kv_cache, fp8);
}

void dsa_indexer_prepare(float* iq, float* ik, const float* k_norm_w, const float* k_norm_b, const int32_t* pos,
                         int n_tokens, int idx_heads, int idx_dim, int rope_dim, float eps, const RopeTable& rt,
                         uint8_t* idx_k_cache, bool fp8, void* stream) {
    if (n_tokens <= 0) return;
    cudaStream_t st = (cudaStream_t) stream;
    // LayerNorm on ik in-place
    layernorm_f32(ik, k_norm_w, k_norm_b, n_tokens, idx_dim, eps, ik, stream);
    // Partial NeoX RoPE on leading rope_dim (64) dims of iq and ik
    bk::launch_pdl(neox_partial_rope_kernel, dim3(idx_heads, n_tokens), dim3(32), 0, st, iq, pos, idx_heads, idx_dim,
                   rope_dim, rt);
    bk::launch_pdl(neox_partial_rope_kernel, dim3(1, n_tokens), dim3(32), 0, st, ik, pos, 1, idx_dim, rope_dim, rt);
    // Orthonormal 128-dim Walsh-Hadamard transform on iq and ik
    hadamard_128_f32(iq, n_tokens * idx_heads, stream);
    hadamard_128_f32(ik, n_tokens, stream);
    // Store ik into indexer K cache
    bk::launch_pdl(store_idx_k_kernel, dim3((unsigned) n_tokens), dim3(128), 0, st, ik, pos, idx_dim, idx_k_cache, fp8);
}

size_t dsa_indexer_select_workspace_bytes(int max_tokens) {
    return (size_t) std::max(max_tokens, 1) * kDsaSelStateStride;
}

void dsa_indexer_select_cached(const float* scores_buf, int scores_stride, const int32_t* pos, int n_tokens, int top_k,
                               int win_size, int32_t* out_idx, void* stream, void* sel_ws) {
    if (n_tokens <= 0) return;
    cudaStream_t st = (cudaStream_t) stream;
    if (sel_ws != nullptr && n_tokens <= 8) {
        bk::launch_pdl(dsa_sel_init_kernel, dim3(1, (unsigned) n_tokens), dim3(kSelMultiThreads), 0, st, pos, top_k,
                       win_size, out_idx, sel_ws);
        bk::launch_pdl(dsa_sel_hist_pass_kernel<21, 2048>, dim3(kSelMultiBlocks, (unsigned) n_tokens),
                       dim3(kSelMultiThreads), 0, st, scores_buf, scores_stride, sel_ws);
        bk::launch_pdl(dsa_sel_pick_bin_kernel<21, 2048, true>, dim3(1, (unsigned) n_tokens), dim3(kSelMultiThreads),
                       0, st, sel_ws);
        bk::launch_pdl(dsa_sel_hist_pass_kernel<10, 2048>, dim3(kSelMultiBlocks, (unsigned) n_tokens),
                       dim3(kSelMultiThreads), 0, st, scores_buf, scores_stride, sel_ws);
        bk::launch_pdl(dsa_sel_pick_bin_kernel<10, 2048, true>, dim3(1, (unsigned) n_tokens), dim3(kSelMultiThreads),
                       0, st, sel_ws);
        bk::launch_pdl(dsa_sel_hist_pass_kernel<0, 1024>, dim3(kSelMultiBlocks, (unsigned) n_tokens),
                       dim3(kSelMultiThreads), 0, st, scores_buf, scores_stride, sel_ws);
        bk::launch_pdl(dsa_sel_pick_bin_kernel<0, 1024, false>, dim3(1, (unsigned) n_tokens), dim3(kSelMultiThreads),
                       0, st, sel_ws);
        bk::launch_pdl(dsa_sel_count_kernel, dim3(kSelMultiBlocks, (unsigned) n_tokens), dim3(kSelMultiThreads), 0, st,
                       scores_buf, scores_stride, sel_ws);
        bk::launch_pdl(dsa_sel_prefix_kernel, dim3(1, (unsigned) n_tokens), dim3(64), 0, st, sel_ws);
        bk::launch_pdl(dsa_sel_emit_kernel, dim3(kSelMultiBlocks, (unsigned) n_tokens), dim3(kSelMultiThreads), 0, st,
                       scores_buf, scores_stride, top_k, win_size, out_idx, sel_ws);
        return;
    }
    bk::launch_pdl(dsa_indexer_select_cached_kernel, dim3((unsigned) n_tokens), dim3(kSelSingleThreads), 0, st,
                   scores_buf, scores_stride, pos, top_k, win_size, out_idx);
}

void dsa_indexer_topk_merge(const float* iq, const float* iweights, const uint8_t* idx_k_cache, const int32_t* pos,
                            int n_tokens, int idx_heads, int idx_dim, int top_k, int win_size, bool fp8,
                            int32_t* out_idx, void* stream, float* scores_buf, int scores_stride, void* sel_ws) {
    if (n_tokens <= 0 || !scores_buf || scores_stride <= 0) return;
    cudaStream_t st = (cudaStream_t) stream;
    if (idx_dim == 128 && idx_heads <= 64) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
        if (n_tokens == 1) {
            const int xblocks = 140;
            if (fp8) {
                bk::launch_pdl(dsa_indexer_score_tc128_kernel<true, true>, dim3(xblocks, 1), dim3(kIdxTcThreads), 0, st,
                               iq, iweights, idx_k_cache, pos, n_tokens, idx_heads, top_k, win_size, scores_buf,
                               scores_stride);
            } else {
                bk::launch_pdl(dsa_indexer_score_tc128_kernel<false, true>, dim3(xblocks, 1), dim3(kIdxTcThreads), 0, st,
                               iq, iweights, idx_k_cache, pos, n_tokens, idx_heads, top_k, win_size, scores_buf,
                               scores_stride);
            }
        } else {
            const int n_ty = (n_tokens + kIdxTcTok - 1) / kIdxTcTok;
            const int xblocks = n_ty <= 1 ? 140 : n_ty <= 4 ? 70 : 32;
            if (fp8) {
                bk::launch_pdl(dsa_indexer_score_tc128_kernel<true, false>, dim3(xblocks, n_ty), dim3(kIdxTcThreads), 0,
                               st, iq, iweights, idx_k_cache, pos, n_tokens, idx_heads, top_k, win_size, scores_buf,
                               scores_stride);
            } else {
                bk::launch_pdl(dsa_indexer_score_tc128_kernel<false, false>, dim3(xblocks, n_ty), dim3(kIdxTcThreads), 0,
                               st, iq, iweights, idx_k_cache, pos, n_tokens, idx_heads, top_k, win_size, scores_buf,
                               scores_stride);
            }
        }
#else
        const int xblocks = n_tokens <= 2 ? 128 : 64;
        bk::launch_pdl(dsa_indexer_score_fast128_kernel, dim3(xblocks, n_tokens), dim3(256), 0, st, iq, iweights,
                       idx_k_cache, pos, idx_heads, top_k, win_size, fp8, scores_buf, scores_stride);
#endif
    } else {
        const int xblocks = n_tokens <= 2 ? 128 : 64;
        dsa_indexer_score_kernel<<<dim3(xblocks, n_tokens), 256, 0, st>>>(
            iq, iweights, idx_k_cache, pos, idx_heads, idx_dim, top_k, win_size, fp8, scores_buf, scores_stride);
    }
    dsa_indexer_select_cached(scores_buf, scores_stride, pos, n_tokens, top_k, win_size, out_idx, stream, sel_ws);
}

void dsa_dequant_idx_k_bf16(const uint8_t* idx_k_cache, int k0, int n_keys, int idx_dim, bool fp8, uint16_t* k_bf16,
                            void* stream) {
    if (n_keys <= 0) return;
    dsa_dequant_idx_k_bf16_kernel<<<n_keys, idx_dim, 0, (cudaStream_t) stream>>>(idx_k_cache, k0, idx_dim, fp8, k_bf16);
}

void dsa_indexer_reduce_tile(const float* dots, const float* iweights, const int32_t* pos, int n_tokens, int idx_heads,
                             int idx_dim, int top_k, int win_size, int k0, int tile_k, float* scores_buf,
                             int scores_stride, void* stream) {
    if (n_tokens <= 0 || tile_k <= 0) return;
    dsa_indexer_reduce_tile_kernel<<<dim3((tile_k + 255) / 256, n_tokens), 256, 0, (cudaStream_t) stream>>>(
        dots, iweights, pos, idx_heads, idx_dim, top_k, win_size, k0, tile_k, scores_buf, scores_stride);
}

void dsa_mla_attention(const float* q, const uint8_t* kv_cache, const void* kv_b_q8, const float* attn_sink,
                       const int32_t* sel_idx, int n_tokens, int n_heads, int qk_nope, int qk_rope, int kv_lora,
                       int v_dim, int sel_width, bool fp8, float* out, void* stream) {
    if (n_tokens <= 0) return;
    if (kv_lora == 512 && qk_rope == 64) {
        if (qk_nope == 192 && v_dim == 256) {
            dsa_mla_attention_gqa512_kernel<192, 256><<<dim3((n_heads + 7) / 8, n_tokens), 256, 0, (cudaStream_t) stream>>>(
                q, kv_cache, (const uint8_t*) kv_b_q8, attn_sink, sel_idx, n_heads, sel_width, fp8, out);
            return;
        }
        if (qk_nope == 128 && v_dim == 128) {
            dsa_mla_attention_gqa512_kernel<128, 128><<<dim3((n_heads + 7) / 8, n_tokens), 256, 0, (cudaStream_t) stream>>>(
                q, kv_cache, (const uint8_t*) kv_b_q8, attn_sink, sel_idx, n_heads, sel_width, fp8, out);
            return;
        }
    }
    const size_t smem = (size_t) (qk_nope + 2 * qk_rope + 3 * kv_lora + 16) * sizeof(float);
    dsa_mla_attention_kernel<<<dim3(n_heads, n_tokens), 256, smem, (cudaStream_t) stream>>>(
        q, kv_cache, (const uint8_t*) kv_b_q8, attn_sink, sel_idx, n_heads, qk_nope, qk_rope, kv_lora, v_dim,
        sel_width, fp8, out);
}

void dequant_q8_0_to_f16(const void* q8_src, uint16_t* f16_dst, int64_t n_blocks, void* stream) {
    if (n_blocks <= 0) return;
    const unsigned grid = (unsigned) ((n_blocks + 7) / 8);
    dequant_q8_0_to_f16_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>((const uint8_t*) q8_src, f16_dst, n_blocks);
}

void dsa_pack_q_nope_f16(const float* q, uint16_t* q_nope_f16, int n_tokens, int n_heads, int qk_nope, int qk_rope,
                         void* stream) {
    if (n_tokens <= 0) return;
    dsa_pack_q_nope_f16_kernel<<<dim3((qk_nope + 127) / 128, n_heads, n_tokens), 128, 0, (cudaStream_t) stream>>>(
        q, q_nope_f16, n_tokens, n_heads, qk_nope, qk_rope);
}

void dsa_mla_attention_preabsorbed(const float* q_lat, const float* q_full, const uint8_t* kv_cache,
                                   const float* attn_sink, const int32_t* sel_idx, int n_tokens, int n_heads,
                                   int qk_nope, int qk_rope, int kv_lora, int sel_width, bool fp8,
                                   uint16_t* o_lat_f16, void* stream) {
    if (n_tokens <= 0) return;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    if (n_tokens > 8 && kv_lora == 512 && qk_rope == 64) {
        // the dynamic shared-memory opt-in and the sm_80+ check, once per device and instantiation; a card that
        // rejects either keeps the one-block-a-head-group kernel
        static basalt::kernels::mma_f16::MmaSmemCache smem_cache[2];
        const bool mma_usable =
            fp8 ? basalt::kernels::mma_f16::mma_smem_ready(smem_cache[1],
                                                           dsa_mla_attention_preabsorbed_mma512_kernel<true>,
                                                           dsa_mma512_smem())
                : basalt::kernels::mma_f16::mma_smem_ready(smem_cache[0],
                                                           dsa_mla_attention_preabsorbed_mma512_kernel<false>,
                                                           dsa_mma512_smem());
        if (mma_usable) {
            const dim3 grid((n_heads + 16 * kDsaMmaG - 1) / (16 * kDsaMmaG), n_tokens);
            if (fp8)
                dsa_mla_attention_preabsorbed_mma512_kernel<true><<<grid, 256, dsa_mma512_smem(), (cudaStream_t) stream>>>(
                    q_lat, q_full, kv_cache, attn_sink, sel_idx, n_tokens, n_heads, qk_nope, sel_width, o_lat_f16);
            else
                dsa_mla_attention_preabsorbed_mma512_kernel<false><<<grid, 256, dsa_mma512_smem(), (cudaStream_t) stream>>>(
                    q_lat, q_full, kv_cache, attn_sink, sel_idx, n_tokens, n_heads, qk_nope, sel_width, o_lat_f16);
            return;
        }
    }
#endif
    dsa_mla_attention_preabsorbed_gqa512_kernel<<<dim3((n_heads + 7) / 8, n_tokens), 256, 0, (cudaStream_t) stream>>>(
        q_lat, q_full, kv_cache, attn_sink, sel_idx, n_tokens, n_heads, qk_nope, sel_width, fp8, o_lat_f16);
}

}  // namespace basalt::models::ernie55

#include "mla_dsa_split.cuh"
