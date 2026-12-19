// src/kernels/cuda/dense_ops.cu - see include/basalt/kernels/dense_ops.hpp.
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/kv_cells.cuh"
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"
#define GGML_COMMON_DECL_CUDA
#include "basalt/ggml/ggml_common.h"
#include "philox.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <type_traits>

#include <algorithm>
#include <cmath>

// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.

#include "dense_ops_common.cuh"
#include "dense_ops_rows.cuh"
#include "dense_ops_attn_prep.cuh"
#include "dense_ops_candidates.cuh"
#include "dense_ops_attn_gate.cuh"

namespace basalt::kernels {

void rms_norm_rows(const float* x, const float* w, float* out, int64_t rows, int64_t cols, float eps, void* stream,
                   int64_t ld_out) {
    if (rows <= 0) return;
    rms_norm_rows_kernel<<<(unsigned) rows, 512, 0, (cudaStream_t) stream>>>(x, w, out, cols, ld_out > 0 ? ld_out : cols, eps);
    check("rms_norm_rows");
}

void add_scaled(float* x, const float* y, const float* scale, int64_t n, void* stream) {
    if (n <= 0) return;
    launch_pdl(add_scaled_kernel, blocks_for(n), dim3(256), 0, (cudaStream_t) stream, x, y, scale, n);
    check("add_scaled");
}

void rms_norm_rows(const uint16_t* x, const float* w, float* out, int64_t rows, int64_t cols, float eps, void* stream) {
    if (rows <= 0) return;
    rms_norm_rows_bf16_kernel<<<(unsigned) rows, 512, 0, (cudaStream_t) stream>>>(reinterpret_cast<const __nv_bfloat16*>(x), w, out,
                                                                                  cols, eps);
    check("rms_norm_rows");
}
void add_scaled(uint16_t* x, const float* y, const float* scale, int64_t n, void* stream) {
    if (n <= 0) return;
    launch_pdl(add_scaled_bf16_kernel, blocks_for(n), dim3(256), 0, (cudaStream_t) stream, reinterpret_cast<__nv_bfloat16*>(x), y,
               scale, n);
    check("add_scaled");
}
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_bf16_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(x, reinterpret_cast<__nv_bfloat16*>(y), n);
    check("to_bf16");
}
void to_f32(const uint16_t* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_f32_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<const __nv_bfloat16*>(x), y, n);
    check("to_f32");
}
void rms_norm_to_bf16(const float* x, uint16_t* out, int64_t rows, int64_t cols, float eps, void* stream) {
    if (rows <= 0) return;
    launch_pdl(rms_norm_to_bf16_kernel, dim3((unsigned) rows), dim3(512), 0, (cudaStream_t) stream, x,
               reinterpret_cast<__nv_bfloat16*>(out), cols, eps);
    check("rms_norm_to_bf16");
}
void add_rms_norm_bf16(uint16_t* x, const float* y, const float* w, int64_t rows, int64_t cols, float eps, void* stream) {
    if (rows <= 0) return;
    if ((cols & 7) == 0 && cols <= 8192 && (((uintptr_t) x | (uintptr_t) y | (uintptr_t) w) & 15) == 0) {
        launch_pdl(add_rms_norm_bf16_vec8_kernel, dim3((unsigned) rows), dim3(512), 0, (cudaStream_t) stream,
                   reinterpret_cast<uint4*>(x), reinterpret_cast<const float4*>(y), reinterpret_cast<const float4*>(w),
                   cols, eps);
    } else {
        launch_pdl(add_rms_norm_bf16_kernel, dim3((unsigned) rows), dim3(512), 0, (cudaStream_t) stream,
                   reinterpret_cast<__nv_bfloat16*>(x), y, w, cols, eps);
    }
    check("add_rms_norm_bf16");
}
void add_rms_norm_pack_bf16(uint16_t* x, const float* y, const float* w_post, const float* w_pre, void* out, int64_t rows,
                            int64_t cols, float post_eps, float pre_eps, void* stream) {
    if (rows <= 0) return;
    if ((cols & 7) == 0 && cols <= 8192 &&
        (((uintptr_t) x | (uintptr_t) y | (uintptr_t) w_post | (uintptr_t) w_pre | (uintptr_t) out) & 15) == 0) {
        launch_pdl(add_rms_norm_pack_bf16_vec8_kernel, dim3((unsigned) rows), dim3(512), 0, (cudaStream_t) stream,
                   reinterpret_cast<uint4*>(x), reinterpret_cast<const float4*>(y), reinterpret_cast<const float4*>(w_post),
                   reinterpret_cast<const float4*>(w_pre), reinterpret_cast<uint4*>(out), cols, post_eps, pre_eps);
    } else {
        launch_pdl(add_rms_norm_pack_bf16_kernel, dim3((unsigned) rows), dim3(512), 0, (cudaStream_t) stream,
                   reinterpret_cast<__nv_bfloat16*>(x), y, w_post, w_pre, reinterpret_cast<__nv_bfloat16*>(out), cols,
                   post_eps, pre_eps);
    }
    check("add_rms_norm_pack_bf16");
}
void scale_softcap_strided(const float* src, int64_t src_ld, float* dst, int64_t dst_ld, int64_t rows, int64_t cols,
                           float scale, float cap, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    launch_pdl(scale_softcap_strided_kernel, dim3(1024), dim3(256), 0, (cudaStream_t) stream, src, src_ld, dst, dst_ld,
               rows, cols, scale, cap);
    check("scale_softcap_strided");
}

void scale_values(float* y, const float* scale, int64_t n, void* stream) {
    if (n <= 0 || scale == nullptr) return;
    scale_values_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(y, scale, n);
    check("scale_values");
}

void swiglu_scaled(const float* g, const float* u, const float* sg, const float* su, float* h, int64_t rows,
                   int64_t width, int64_t ld_gu, void* stream) {
    if (rows <= 0) return;
    launch_pdl(swiglu_scaled_kernel, blocks_for(rows * width), dim3(256), 0, (cudaStream_t) stream, g, u, sg, su, h, rows, width,
               ld_gu);
    check("swiglu_scaled");
}

void swiglu_bf16(const float* g, const float* u, void* h, int64_t rows, int64_t width, int64_t ld_gu, void* stream) {
    if (rows <= 0) return;
    launch_pdl(swiglu_bf16_kernel, blocks_for(rows * width), dim3(256), 0, (cudaStream_t) stream, g, u, (uint16_t*) h, rows,
               width, ld_gu);
    check("swiglu_bf16");
}

void swiglu_clamped(const float* g, const float* u, float limit, float* h, int64_t rows, int64_t width, int64_t ld_gu,
                    void* stream) {
    if (rows <= 0) return;
    launch_pdl(swiglu_clamped_kernel, blocks_for(rows * width), dim3(256), 0, (cudaStream_t) stream, g, u, limit, h, rows,
               width, ld_gu);
    check("swiglu_clamped");
}

void bf16_rows_dot(const float* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K, void* stream, bool tiles) {
    if (T <= 0) return;
    if (K % 8 != 0) { basalt::log::error("basalt", "bf16_rows_dot: K %lld", (long long) K); std::exit(1); }
    if (tiles && N <= 64 && K >= 1024 && K % RT_KC == 0) {   // few outputs over a long K: a warp per 8 outputs, x staged once
        bf16_rows_dot_tiles_kernel<<<dim3((unsigned) ((T + RD_T - 1) / RD_T), (unsigned) ((N + 8 * RT_W - 1) / (8 * RT_W))), 32 * RT_W, 0,
                                     (cudaStream_t) stream>>>(x, w, y, T, N, K);
        check("bf16_rows_dot");
        return;
    }
    bf16_rows_dot_kernel<<<dim3((unsigned) ((T + RD_T - 1) / RD_T), (unsigned) ((N + RD_N - 1) / RD_N)), 32, 0,
                           (cudaStream_t) stream>>>(x, w, y, T, N, K);
    check("bf16_rows_dot");
}

void f32_rows_dot(const float* x, const float* w, float* y, int64_t T, int64_t N, int64_t K, void* stream) {
    if (T <= 0) return;
    if (K % FD_K != 0) { basalt::log::error("basalt", "f32_rows_dot: K %lld", (long long) K); std::exit(1); }
    if (K % 32 == 0 && (((uintptr_t) x | (uintptr_t) w) & 15) == 0) {
        if (T < 1024) {
            f32_rows_dot_cpasync_kernel<16, 32, 32, 3, 8, 8, 6>
                <<<dim3((unsigned) ((T + 15) / 16), (unsigned) ((N + 31) / 32)), 64, 0, (cudaStream_t) stream>>>(x, w, y, T, N, K);
        } else if (T < 3072) {
            f32_rows_dot_cpasync_kernel<32, 64, 32, 3, 8, 16, 3>
                <<<dim3((unsigned) ((T + 31) / 32), (unsigned) ((N + 63) / 64)), 128, 0, (cudaStream_t) stream>>>(x, w, y, T, N, K);
        } else {
            f32_rows_dot_cpasync_kernel<48, 64, 16, 4, 8, 16, 3>
                <<<dim3((unsigned) ((T + 47) / 48), (unsigned) ((N + 63) / 64)), 128, 0, (cudaStream_t) stream>>>(x, w, y, T, N, K);
        }
    } else {
        f32_rows_dot_kernel<<<dim3((unsigned) ((T + FD_T - 1) / FD_T), (unsigned) ((N + FD_N - 1) / FD_N)), 128, 0,
                              (cudaStream_t) stream>>>(x, w, y, T, N, K);
    }
    check("f32_rows_dot");
}

void gdn_gating_proj(const float* x, const uint16_t* w_ab, const float* dt, const float* ssm_a, float* gate, float* beta,
                     int64_t T, int64_t HV, int64_t K, void* stream) {
    if (T <= 0) return;
    if ((HV != 48 && HV != 32) || K % (32 * GP_AHEAD * GP_S) != 0) {
        basalt::log::error("basalt", "gdn_gating_proj: HV %lld K %lld", (long long) HV, (long long) K);
        std::exit(1);
    }
    const dim3 grid((unsigned) ((T + GP_TT - 1) / GP_TT), 1, GP_S);
    if (HV == 32) gdn_gating_proj_kernel<float, 32><<<grid, 128, 0, (cudaStream_t) stream>>>(x, w_ab, dt, ssm_a, gate, beta, T, K);
    else gdn_gating_proj_kernel<float, 48><<<grid, 128, 0, (cudaStream_t) stream>>>(x, w_ab, dt, ssm_a, gate, beta, T, K);
    check("gdn_gating_proj");
}
void gdn_gating_proj(const uint16_t* x, const uint16_t* w_ab, const float* dt, const float* ssm_a, float* gate, float* beta,
                     int64_t T, int64_t HV, int64_t K, void* stream) {
    if (T <= 0) return;
    if ((HV != 48 && HV != 32) || K % (32 * GP_AHEAD * GP_S) != 0) {
        basalt::log::error("basalt", "gdn_gating_proj: HV %lld K %lld", (long long) HV, (long long) K);
        std::exit(1);
    }
    const dim3 grid((unsigned) ((T + GP_TT - 1) / GP_TT), 1, GP_S);
    const auto* xb = reinterpret_cast<const __nv_bfloat16*>(x);
    if (HV == 32) gdn_gating_proj_kernel<__nv_bfloat16, 32><<<grid, 128, 0, (cudaStream_t) stream>>>(xb, w_ab, dt, ssm_a, gate, beta, T, K);
    else gdn_gating_proj_kernel<__nv_bfloat16, 48><<<grid, 128, 0, (cudaStream_t) stream>>>(xb, w_ab, dt, ssm_a, gate, beta, T, K);
    check("gdn_gating_proj");
}

}  // namespace basalt::kernels

#include "dense_ops_attn_prep_entry.cuh"
#include "dense_ops_candidates_entry.cuh"

namespace basalt::kernels {

template <class Q, class A, bool E4M3>
static void dispatch_attn_gate_tok(const A* attn, const Q* q_full, int64_t T, int n_head, uint8_t* codes, float* scales,
                                   __nv_bfloat16* out16, float* rowmax, cudaStream_t s, int hd, bool separate_gate) {
    if (T <= 0) return;
    if ((hd != 128 && hd != 256) || n_head * hd > 256 * 4 * 8) {
        basalt::log::error("basalt", "attn_gate: %d heads x %d", n_head, hd);
        std::abort();
    }
    if (hd == 256) {
        if (separate_gate) attn_gate_token_kernel<Q, A, E4M3, 256, true><<<(unsigned) T, 256, 0, s>>>(attn, q_full, n_head, codes, scales, out16, rowmax);
        else attn_gate_token_kernel<Q, A, E4M3, 256, false><<<(unsigned) T, 256, 0, s>>>(attn, q_full, n_head, codes, scales, out16, rowmax);
    } else {
        if (separate_gate) attn_gate_token_kernel<Q, A, E4M3, 128, true><<<(unsigned) T, 256, 0, s>>>(attn, q_full, n_head, codes, scales, out16, rowmax);
        else attn_gate_token_kernel<Q, A, E4M3, 128, false><<<(unsigned) T, 256, 0, s>>>(attn, q_full, n_head, codes, scales, out16, rowmax);
    }
}

void attn_gate(const float* attn, const float* q_full, float* out, int64_t T, int n_head, void* stream, int hd, bool separate_gate) {
    const int64_t n = T * n_head * hd;
    if (n <= 0) return;
    auto s = (cudaStream_t) stream;
    if (hd == 256) {
        if (separate_gate) attn_gate_kernel<256, true><<<blocks_for(n), 256, 0, s>>>(attn, q_full, out, n, n_head);
        else attn_gate_kernel<256, false><<<blocks_for(n), 256, 0, s>>>(attn, q_full, out, n, n_head);
    } else {
        if (separate_gate) attn_gate_kernel<128, true><<<blocks_for(n), 256, 0, s>>>(attn, q_full, out, n, n_head);
        else attn_gate_kernel<128, false><<<blocks_for(n), 256, 0, s>>>(attn, q_full, out, n, n_head);
    }
    check("attn_gate");
}

void attn_gate_e4m3(const float* attn, const float* q_full, int64_t T, int n_head, uint8_t* codes, float* scales, void* stream,
                    int hd, bool separate_gate) {
    dispatch_attn_gate_tok<float, float, true>(attn, q_full, T, n_head, codes, scales, nullptr, nullptr, (cudaStream_t) stream, hd, separate_gate);
    check("attn_gate_e4m3");
}
void attn_gate_e4m3(const uint16_t* attn, const uint16_t* q_full, int64_t T, int n_head, uint8_t* codes, float* scales,
                    void* stream, int hd, bool separate_gate) {
    dispatch_attn_gate_tok<__nv_bfloat16, __nv_bfloat16, true>(reinterpret_cast<const __nv_bfloat16*>(attn),
        reinterpret_cast<const __nv_bfloat16*>(q_full), T, n_head, codes, scales, nullptr, nullptr, (cudaStream_t) stream, hd, separate_gate);
    check("attn_gate_e4m3");
}
void attn_gate_e4m3(const float* attn, const uint16_t* q_full, int64_t T, int n_head, uint8_t* codes, float* scales, void* stream,
                    int hd, bool separate_gate) {
    dispatch_attn_gate_tok<__nv_bfloat16, float, true>(attn, reinterpret_cast<const __nv_bfloat16*>(q_full), T, n_head,
        codes, scales, nullptr, nullptr, (cudaStream_t) stream, hd, separate_gate);
    check("attn_gate_e4m3");
}
void attn_gate_bf16(const uint16_t* attn, const uint16_t* q_full, int64_t T, int n_head, uint16_t* out, float* rowmax,
                    void* stream, int hd, bool separate_gate) {
    dispatch_attn_gate_tok<__nv_bfloat16, __nv_bfloat16, false>(reinterpret_cast<const __nv_bfloat16*>(attn),
        reinterpret_cast<const __nv_bfloat16*>(q_full), T, n_head, nullptr, nullptr, reinterpret_cast<__nv_bfloat16*>(out),
        rowmax, (cudaStream_t) stream, hd, separate_gate);
    check("attn_gate_bf16");
}
void attn_gate_bf16(const float* attn, const uint16_t* q_full, int64_t T, int n_head, uint16_t* out, float* rowmax,
                    void* stream, int hd, bool separate_gate) {
    dispatch_attn_gate_tok<__nv_bfloat16, float, false>(attn, reinterpret_cast<const __nv_bfloat16*>(q_full), T, n_head,
        nullptr, nullptr, reinterpret_cast<__nv_bfloat16*>(out), rowmax, (cudaStream_t) stream, hd, separate_gate);
    check("attn_gate_bf16");
}

// ---- q8_1 activations back to fp32 ------------------------------------------------------------------------------
// A projection that multiplies fp32 activations by BF16 rows needs the values the q8_1 paths multiply, not the mix's
// own fp32 output: dequantizing the blocks keeps a BF16-weight path comparable with a Q8_0 one bit for bit, at the
// cost of one pass over the rows.
__global__ void dequant_q8_1_rows_kernel(const block_q8_1* __restrict__ xq, float* __restrict__ out, long long n) {
    const long long i = (long long) blockIdx.x * (long long) blockDim.x + threadIdx.x;
    if (i >= n) return;
    const block_q8_1* b = xq + (i >> 5);
    out[i] = __half2float(b->data.d) * (float) b->qs[i & 31];
}

void dequant_q8_1_rows(const void* xq, float* out, int64_t n, void* stream) {
    if (xq == nullptr || out == nullptr || n <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256);
    dequant_q8_1_rows_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const block_q8_1*>(xq), out, (long long) n);
    check("dequant_q8_1_rows");
}


}  // namespace basalt::kernels
