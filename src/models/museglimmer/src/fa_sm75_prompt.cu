// FlashAttention-2 sm_75 prompt attention wrapper for Muse-Glimmer (engine side).
// Vendored from the flash-attention-sm75 port (Copyright (c) 2023-2024 Tri Dao; BSD-3-Clause, see fa_sm75/NOTICE.md),
// forward-only Turing head-width-128 path reduced to the engine's prompt geometry, mirroring the reference engine's
// fa_sm75.cu: FP16 Q/K/V into mma, FP32 output, causal bottom-right, batch 1, no dropout/backward/split-KV.
#include "fa_sm75_prompt.h"

#define FLASHATTENTION_DISABLE_DROPOUT 1   // forward-only: drops the philox/PyTorch dropout includes

#include <cutlass/cutlass.h>
#include <cutlass/numeric_types.h>
#include <cute/tensor.hpp>

#include "flash.h"
#include "kernel_traits.h"
#include "flash_fwd_kernel.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace gl {
namespace {

constexpr int kHeadDim = 128;
constexpr std::size_t kAlign = 256;

std::size_t align_bytes(std::size_t bytes) { return (bytes + kAlign - 1) / kAlign * kAlign; }

inline void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("fa2_sm75: ") + what + ": " + cudaGetErrorString(e));
}

__global__ void fa2_q_to_half(const float* __restrict__ in, __half* __restrict__ out, std::int64_t n) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half_rn(in[i]);
}

template <bool Is_even_MN, bool Is_local, bool Head_inner>
__global__ void fa2_forward_kernel(flash::Flash_fwd_params params) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    // 128x128 tile with Q kept in registers and sQ sharing smem with sK (32KB sK + 32KB sV = 64KB): halves
    // KV loop iterations, __syncthreads() barriers, and online-softmax O rescaling passes vs 128x64.
    using Traits = Flash_fwd_kernel_traits<128, 128, 128, 8, /*Is_Q_in_regs=*/true,
                                           /*Share_Q_K_smem=*/true, cutlass::half_t>;
    if constexpr (Head_inner) {
        // Head-inner grid (bidh = blockIdx.x, m_block = blockIdx.y) schedules all 16 GQA heads of the same
        // query tile concurrently so they share K/V tiles in L2 cache.
        flash::compute_attn_1rowblock<Traits,
                                      /*Is_dropout=*/false, /*Is_causal=*/!Is_local, /*Is_local=*/Is_local,
                                      /*Has_alibi=*/false, Is_even_MN, /*Is_even_K=*/true,
                                      /*Is_softcap=*/false, /*Return_softmax=*/false>(
            params, /*bidb=*/int(blockIdx.z), /*bidh=*/int(blockIdx.x), /*m_block=*/int(blockIdx.y));
    } else {
        flash::compute_attn<Traits,
                            /*Is_dropout=*/false, /*Is_causal=*/!Is_local, /*Is_local=*/Is_local,
                            /*Has_alibi=*/false, Is_even_MN, /*Is_even_K=*/true,
                            /*Is_softcap=*/false, /*Return_softmax=*/false>(params);
    }
#else
    (void)params;
#endif
}

template <bool Is_even_MN>
__global__ void fa2_forward_kernel_64(flash::Flash_fwd_params params) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    flash::compute_attn<Flash_fwd_kernel_traits<128, 128, 64, 8, false, false, cutlass::half_t>,
                        /*Is_dropout=*/false, /*Is_causal=*/true, /*Is_local=*/false,
                        /*Has_alibi=*/false, Is_even_MN, /*Is_even_K=*/true,
                        /*Is_softcap=*/false, /*Return_softmax=*/false>(params);
#else
    (void)params;
#endif
}

}  // namespace

size_t fa2_sm75_q_scratch_bytes(int q_len, int query_heads) {
    if (q_len <= 0 || query_heads <= 0) return 0;
    return align_bytes(std::size_t(q_len) * query_heads * kHeadDim * sizeof(__half));
}

void pf_fa2_attn(const float* q, const __half* k, const __half* v, float* out, __half* q_half, int q_len, int kv_len,
                 int query_heads, int kv_heads, int kv_head_stride, float scale, cudaStream_t stream, int window) {
    if (kHeadDim != 128 || q_len <= 0 || q_len > kv_len || query_heads <= 0 || kv_heads <= 0 ||
        query_heads % kv_heads != 0 || window < 0)
        throw std::invalid_argument("pf_fa2_attn: invalid geometry");
    if (q == nullptr || k == nullptr || v == nullptr || out == nullptr || q_half == nullptr)
        throw std::invalid_argument("pf_fa2_attn: missing operand");

    const std::int64_t q_elems = std::int64_t(q_len) * query_heads * kHeadDim;
    fa2_q_to_half<<<unsigned((q_elems + 255) / 256), 256, 0, stream>>>(q, q_half, q_elems);
    ck(cudaGetLastError(), "Q conversion launch failed");

    flash::Flash_fwd_params params{};
    params.q_ptr = reinterpret_cast<void*>(q_half);
    params.k_ptr = const_cast<__half*>(k);
    params.v_ptr = const_cast<__half*>(v);
    params.o_ptr = out;
    params.q_batch_stride = 0;
    params.q_row_stride = std::int64_t(query_heads) * kHeadDim;
    params.q_head_stride = kHeadDim;
    params.k_batch_stride = std::int64_t(kv_heads) * kv_head_stride;
    params.k_row_stride = kHeadDim;
    params.k_head_stride = kv_head_stride;
    params.v_batch_stride = params.k_batch_stride;
    params.v_row_stride = kHeadDim;
    params.v_head_stride = kv_head_stride;
    params.o_batch_stride = 0;
    params.o_row_stride = std::int64_t(query_heads) * kHeadDim;
    params.o_head_stride = kHeadDim;
    params.b = 1;
    params.seqlen_q = q_len;
    params.seqlen_k = kv_len;
    params.seqlen_q_rounded = q_len;
    params.seqlen_k_rounded = kv_len;
    params.d = kHeadDim;
    params.d_rounded = kHeadDim;
    params.h = query_heads;
    params.h_k = kv_heads;
    params.h_h_k_ratio = query_heads / kv_heads;
    params.scale_softmax = scale;
    params.scale_softmax_log2 = scale * 1.4426950408889634f;
    params.p_dropout = 1.f;
    params.p_dropout_in_uint8_t = 255;
    params.rp_dropout = 1.f;
    params.scale_softmax_rp_dropout = scale;
    params.is_causal = (window == 0);
    params.window_size_left = (window > 0) ? (window - 1) : -1;
    params.window_size_right = 0;
    params.is_seqlens_k_cumulative = true;
    params.unpadded_lse = false;

    static const bool legacy_64 = std::getenv("GL_PF_FA2_64") != nullptr;
    static const bool head_inner = std::getenv("GL_PF_FA2_HEAD_OUTER") == nullptr;
    if (legacy_64 && window == 0) {
        const dim3 grid((q_len + 127) / 128, 1, query_heads);
        constexpr std::size_t smem =
            Flash_fwd_kernel_traits<128, 128, 64, 8, false, false, cutlass::half_t>::kSmemSize;
        const bool even = (q_len % 128 == 0) && (kv_len % 64 == 0);
        auto kernel = even ? fa2_forward_kernel_64<true> : fa2_forward_kernel_64<false>;
        ck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)),
           "shared-memory attribute failed");
        kernel<<<grid, 8 * 32, smem, stream>>>(params);
    } else {
        const int m_blocks = (q_len + 127) / 128;
        const dim3 grid = head_inner ? dim3(query_heads, m_blocks, 1) : dim3(m_blocks, 1, query_heads);
        constexpr std::size_t smem =
            Flash_fwd_kernel_traits<128, 128, 128, 8, true, true, cutlass::half_t>::kSmemSize;
        // The shared-memory opt-in is per device context: set it on every launch (a static per-process cache would
        // skip the peer rank's context and fail the launch with invalid argument).
        const bool even = (q_len % 128 == 0) && (kv_len % 128 == 0);
        auto launch = [&](auto k) {
            ck(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)),
               "shared-memory attribute failed");
            k<<<grid, 8 * 32, smem, stream>>>(params);
        };
        if (window > 0) {
            if (head_inner) {
                launch(even ? fa2_forward_kernel<true, true, true> : fa2_forward_kernel<false, true, true>);
            } else {
                launch(even ? fa2_forward_kernel<true, true, false> : fa2_forward_kernel<false, true, false>);
            }
        } else {
            if (head_inner) {
                launch(even ? fa2_forward_kernel<true, false, true> : fa2_forward_kernel<false, false, true>);
            } else {
                launch(even ? fa2_forward_kernel<true, false, false> : fa2_forward_kernel<false, false, false>);
            }
        }
    }
    ck(cudaGetLastError(), "kernel launch failed");
}

}  // namespace gl
