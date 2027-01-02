// FlashAttention-2 sm_75 prompt attention for Muse-Glimmer's full-attention prefill blocks.
// The kernel headers and the CUTLASS/CuTe subset are vendored under fa_sm75/ (BSD-3-Clause, see fa_sm75/NOTICE.md);
// this wrapper adapts the release port's forward-only Turing head-width-128 path to the engine's prompt geometry:
// token-major F32 Q ([q_len][query_heads*128], already scaled by 1/sqrt(head_dim) in the prep pass), F16 K/V rows
// ([kv_len][128] per kv head, head stride in elements), FP32 output in the same token-major layout. Causal is
// bottom-right: query row i of the chunk sees keys [0, kv_len - q_len + i], which is exactly the chunk's prefix +
// in-chunk causality. Full-attention layers only (window 0); sliding-window blocks keep the Q8 kernel.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace gl {

/// F16 scratch for the Q conversion: q_len * query_heads * 128 halves, 256-byte aligned.
size_t fa2_sm75_q_scratch_bytes(int q_len, int query_heads);

/// Causal bottom-right attention over F16 K/V. kv_head_stride is the element distance between consecutive kv heads
/// of the K/V rows (0 when there is a single kv head per rank, as in TP2). scale multiplies QK before the softmax;
/// pass 1.0 when Q arrives pre-scaled. Throws on unsupported geometry or launch failure.
/// When window > 0, applies causal sliding-window attention with left window (window - 1) over the staged [key_start,
/// pos0 + q_len) F16 slice of length kv_len.
void pf_fa2_attn(const float* q, const __half* k, const __half* v, float* out, __half* q_half, int q_len, int kv_len,
                 int query_heads, int kv_heads, int kv_head_stride, float scale, cudaStream_t stream, int window = 0);

}  // namespace gl
