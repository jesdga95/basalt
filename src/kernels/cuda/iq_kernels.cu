// src/kernels/cuda/iq_kernels.cu - see include/basalt/kernels/iq_kernels.hpp.
//
// The dot products (vec_dot_*_q8_1), the dequantizers and the q8_1 quantizer are transcribed from llama.cpp
// (ggml/src/ggml-cuda/vecdotq.cuh, dequantize.cuh, quantize.cu at llama.cpp commit
// 3cf03257f219afbe7334045ff7c6a06ac68c627d; MIT, Copyright (c) 2023-2026 The ggml authors, see
// THIRD_PARTY_LICENSES).  The block structs and codebook grids are basalt/ggml/ggml_common.h.
#include "basalt/kernels/cuda_launch.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/mxfp4_scale.hpp"
#include "basalt/kernels/packed_byte.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/core/diag.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include "basalt/log.hpp"

// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.

#include "iq_kernels_vecdot.cuh"
#include "iq_kernels_formats.cuh"
#include "iq_kernels_multi.cuh"
#include "iq_kernels_mma.cuh"
#include "iq2xs_mma.cuh"
#include "iq2s_mma.cuh"
#include "q4k_mma.cuh"
#include "q5k_mma.cuh"
#include "q6k_mma.cuh"
#include "iq_kernels_down.cuh"
#include "mxfp4_cpasync.cuh"
#include "mxfp4_expert_staged.cuh"
#include "mxfp4_sectors.cuh"
#include "iq_kernels_quant.cuh"
#include "iq_kernels_launch.cuh"
#include "mxfp4_down_sparse.cuh"   // after the launch helpers: its launches are programmatic dependents too

#ifndef IQ_DEV_ONLY   // host side: another translation unit takes only the device code above
#include "mxfp4_resident.cuh"
#include "mx_mma.cuh"
namespace basalt::kernels {
#include "nvfp4_grouped_mma.cuh"

namespace {
// The NVFP4 and MXFP8 grouped experts at 2304 x 1152 on persistent grids. CT 2 (chunks of 16 entries): gate/up a block an
// SM (each holds the whole register file), down two. CT 1 (chunks of 8, half the activation registers), for calls of
// fewer than kStreamWide entries: gate/up two blocks an SM as well. An entry's arithmetic is the same in both. NVFP4
// gate/up runs CT 2 from kStreamWide entries (the per-tile kernels are as fast below, with the same bits); NVFP4 down and
// MXFP8 at every row count (their bits are these kernels').
constexpr int64_t kStreamWide = 160;
template<int TY, int CT>
__global__ void __launch_bounds__(256, CT == 1 ? 2 : 1) native_gu_stream_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                                const int32_t* __restrict__ grp_start,
                                                                                const int32_t* __restrict__ n_groups,
                                                                                const int32_t* __restrict__ ent_tok,
                                                                                const block_q8_1* __restrict__ xq,
                                                                                NativeExpertLayout L,
                                                                                float* __restrict__ gate,
                                                                                float* __restrict__ up) {
    extern __shared__ __align__(128) uint8_t gu_smem[];
    expert_stream_stage<TY, 2304, true, false, CT>((int) blockIdx.x, (int) gridDim.x, (int) threadIdx.x, gu_smem, grp_ptr,
                                                   grp_start, n_groups, ent_tok, xq, L, gate, up);
}

template<int TY, bool DEP, int CT>
__global__ void __launch_bounds__(256, 2) native_down_stream_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                    const int32_t* __restrict__ grp_start,
                                                                    const int32_t* __restrict__ n_groups,
                                                                    const int32_t* __restrict__ ent_dst,
                                                                    const block_q8_1* __restrict__ hq,
                                                                    NativeExpertLayout L,
                                                                    float* __restrict__ out) {
    extern __shared__ __align__(128) uint8_t dn_smem[];
    expert_stream_stage<TY, 1152, false, DEP, CT>((int) blockIdx.x, (int) gridDim.x, (int) threadIdx.x, dn_smem, grp_ptr,
                                                  grp_start, n_groups, ent_dst, hq, L, out, nullptr);
}

// The SMs of the current device: the persistent grids take as many blocks as fit on every one.
int sm_count() { return cuda_launch::device_sms(); }

// The shared memory the stream grids take beyond 48 KB, set once a device for every instantiation.
template<int TY, int CT>
bool stream_smem_one(int dev) {
    return cuda_launch::ensure_dynamic_smem<native_gu_stream_kernel<TY, CT>>(kNvSmemBytes<TY, 2304, true, CT>, dev) ==
               cudaSuccess &&
           cuda_launch::ensure_dynamic_smem<native_down_stream_kernel<TY, true, CT>>(kNvSmemBytes<TY, 1152, false, CT>,
                                                                                     dev) == cudaSuccess &&
           cuda_launch::ensure_dynamic_smem<native_down_stream_kernel<TY, false, CT>>(
               kNvSmemBytes<TY, 1152, false, CT>, dev) == cudaSuccess;
}
void stream_smem() {
    static std::atomic<bool> set[cuda_launch::kMaxDevices];
    const int dev = cuda_launch::current_device();
    if (dev >= 0 && set[dev].load(std::memory_order_acquire)) return;
    const bool ok = stream_smem_one<40, 1>(dev) && stream_smem_one<40, 2>(dev) && stream_smem_one<46, 1>(dev) &&
                    stream_smem_one<46, 2>(dev);
    if (ok && dev >= 0) set[dev].store(true, std::memory_order_release);
}

template<int TY, int CT>
void launch_gu_stream(cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                      const int32_t* ent_tok, const block_q8_1* X, const NativeExpertLayout& L, float* gate, float* up) {
    stream_smem();
    native_gu_stream_kernel<TY, CT><<<(CT == 1 ? 2 : 1) * sm_count(), 256, kNvSmemBytes<TY, 2304, true, CT>, s>>>(
        grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
}
template<int TY, int CT>
void launch_down_stream(cudaStream_t s, bool chain, const unsigned long long* grp_ptr, const int32_t* grp_start,
                        const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, const NativeExpertLayout& L,
                        float* out) {
    stream_smem();
    const dim3 gm((unsigned) (2 * sm_count()));
    constexpr size_t smem = kNvSmemBytes<TY, 1152, false, CT>;
    if (chain) launch_dependent_smem(native_down_stream_kernel<TY, true, CT>, gm, smem, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else native_down_stream_kernel<TY, false, CT><<<gm, 256, smem, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
}
template<int TY>
void gu_stream(int64_t cap_entries, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
               const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X, const NativeExpertLayout& L, float* gate,
               float* up) {
    if (cap_entries < kStreamWide) launch_gu_stream<TY, 1>(s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    else launch_gu_stream<TY, 2>(s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
}
template<int TY>
void down_stream(int64_t cap_entries, cudaStream_t s, bool chain, const unsigned long long* grp_ptr, const int32_t* grp_start,
                 const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, const NativeExpertLayout& L, float* out) {
    if (cap_entries < kStreamWide) launch_down_stream<TY, 1>(s, chain, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else launch_down_stream<TY, 2>(s, chain, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
}
}  // namespace

void iq_set_old_kernels(bool old) { g_old_kernels = old; }
int native_grouped_gu2() { return g_gu2; }
void native_grouped_set_gu2(int mode) { g_gu2 = mode; }
static thread_local bool t_relu2_fused = true;
bool native_grouped_set_relu2_fused(bool on) {
    const bool prev = t_relu2_fused;
    t_relu2_fused = on;
    return prev;
}
bool native_grouped_set_dependents(bool on) {
    const bool prev = t_dependents;
    t_dependents = on;
    return prev;
}
bool iq_old_kernels() { return g_old_kernels; }
void iq_set_mmvq_mma(bool on) { g_mmvq_mma = on; g_mmvq_mma_min_t = 1; }   // tests: every column count
bool iq_mmvq_mma() { return g_mmvq_mma; }
bool iq_mmvq_mma_available() { return mmvq_mma_sms() > 0; }
long iq_mmvq_mma_launches() { return g_mmvq_mma_launches.load(std::memory_order_relaxed); }

bool iq_supported(int t) noexcept { return is_iq(t); }
bool embed_type_supported(int t) noexcept { return is_iq(t) || t == 14 || t == 30; }   // Q6_K: the embedding and the expert gate/up

size_t iq_row_bytes(int t, int64_t n) noexcept {
    switch (t) {
        case 16: return (size_t) (n / 256) * sizeof(block_iq2_xxs);
        case 17: return (size_t) (n / 256) * sizeof(block_iq2_xs);
        case 18: return (size_t) (n / 256) * sizeof(block_iq3_xxs);
        case 20: return (size_t) (n / 32) * sizeof(block_iq4_nl);
        case 21: return (size_t) (n / 256) * sizeof(block_iq3_s);
        case 22: return (size_t) (n / 256) * sizeof(block_iq2_s);
        case 29: return (size_t) (n / 256) * sizeof(block_iq1_m);
        case 19: return (size_t) (n / 256) * sizeof(block_iq1_s);
        case 23: return (size_t) (n / 256) * sizeof(block_iq4_xs);
        case 10: return (size_t) (n / 256) * sizeof(block_q2_K);
        case 11: return (size_t) (n / 256) * sizeof(block_q3_K);
        case 42: return (size_t) (n / 64) * sizeof(block_q2_0);
        case 12: return (size_t) (n / 256) * sizeof(block_q4_K);
        case 13: return (size_t) (n / 256) * sizeof(block_q5_K);
        case 14: return (size_t) (n / 256) * sizeof(block_q6_K);
        case 7: return (size_t) (n / 32) * sizeof(block_q5_1);
        case 6: return (size_t) (n / 32) * sizeof(block_q5_0);
        case 8: return (size_t) (n / 32) * sizeof(block_q8_0);
        case 39: return (size_t) (n / 32) * sizeof(block_mxfp4);
        case 40: return (size_t) (n / 64) * sizeof(block_nvfp4);
        case 46: return (size_t) (n / 128) * sizeof(block_mxfp8);
        case 30: return (size_t) n * 2;   // BF16: the token embedding only (iq_embed_rows, iq_dequant_f32)
        default: return 0;
    }
}

void quantize_q8_1_rows(const float* x, int64_t n_rows, int64_t n_cols, void* y, void* stream, bool lead_fm) {
    const long long n = (long long) n_rows * n_cols;
    if (n <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256);
    if (lead_fm) quantize_q8_1_kernel<true><<<blocks, 256, 0, (cudaStream_t) stream>>>(x, (block_q8_1*) y, n);
    else quantize_q8_1_kernel<false><<<blocks, 256, 0, (cudaStream_t) stream>>>(x, (block_q8_1*) y, n);
    check("quantize_q8_1_rows");
}

void quantize_q8_1_rows_copy(const float* x, int64_t n_rows, int64_t n_cols, void* y, const void* src, void* dst,
                             int n_words, void* stream, bool lead_fm) {
    const long long n = (long long) n_rows * n_cols;
    const unsigned qblocks = (unsigned) ((n + 255) / 256), cblocks = (unsigned) ((n_words + 255) / 256);
    if (qblocks + cblocks == 0) return;
    if (lead_fm)
        quantize_q8_1_copy_kernel<true><<<qblocks + cblocks, 256, 0, (cudaStream_t) stream>>>(
            x, (block_q8_1*) y, n, qblocks, (const uint32_t*) src, (uint32_t*) dst, n_words);
    else
        quantize_q8_1_copy_kernel<false><<<qblocks + cblocks, 256, 0, (cudaStream_t) stream>>>(
            x, (block_q8_1*) y, n, qblocks, (const uint32_t*) src, (uint32_t*) dst, n_words);
    check("quantize_q8_1_rows_copy");
}

bool iq3_mmvq_aligned(int type, const void* weights, const void* x, float* y, int K, int N, int ncols, int64_t ld,
                      void* stream) {
    if ((type != 21 && type != 18) || ncols < 2 || K <= 0 || K % 512 || N <= 0 || N % 32 ||
        ld < N || ld > INT32_MAX || (((uintptr_t) weights | (uintptr_t) x) & 15) || g_old_kernels || !mmvq_mma_sms())
        return false;
    auto kernel = type == 21 ? mmvq_iq3_mma_kernel<2, true, 21> : mmvq_iq3_mma_kernel<2, true, 18>;
    const size_t rb = iq_row_bytes(type, K);
    for (int col = 0; col < ncols; ) {
        // Keep the last two columns together when a full tile would leave one.
        const int left = ncols - col;
        const int n = left == kGmCols + 1 ? kGmCols - 1 : std::min(left, kGmCols);
        const auto* q = (const block_q8_1*) x + (size_t) col * (K / 32);
        launch_pdl(kernel, dim3((unsigned) (N / 32)), dim3(256), 0, (cudaStream_t) stream,
                   (const uint8_t*) weights, rb, q, y + col * ld, K, N, n, (int) ld);
        col += n;
    }
    check("iq3_mmvq_aligned");
    return true;
}

bool iq2xs_mmvq_aligned(const void* weights, const void* x, float* y, int K, int N, int ncols, int64_t ld,
                        void* stream) {
    if (ncols < 2 || K <= 0 || K % 512 || N <= 0 || N % 32 || ld < N || ld > INT32_MAX ||
        (((uintptr_t) weights | (uintptr_t) x) & 15) || g_old_kernels || !mmvq_mma_sms())
        return false;
    const size_t rb = iq_row_bytes(17, K);
    for (int col = 0; col < ncols; ) {
        // Keep the last two columns together when a full tile would leave one.
        const int left = ncols - col;
        const int n = left == kGmCols + 1 ? kGmCols - 1 : std::min(left, kGmCols);
        const auto* q = (const block_q8_1*) x + (size_t) col * (K / 32);
        launch_pdl(mmvq_iq2xs_mma_kernel<2, true>, dim3((unsigned) (N / 32)), dim3(256), 0, (cudaStream_t) stream,
                   (const uint8_t*) weights, rb, q, y + col * ld, K, N, n, (int) ld);
        col += n;
    }
    check("iq2xs_mmvq_aligned");
    return true;
}

bool iq2s_mmvq_aligned(const void* weights, const void* x, float* y, int K, int N, int ncols, int64_t ld,
                        void* stream) {
    if (ncols < 2 || K <= 0 || K % 512 || N <= 0 || N % 32 || ld < N || ld > INT32_MAX ||
        (((uintptr_t) weights | (uintptr_t) x) & 15) || g_old_kernels || !mmvq_mma_sms())
        return false;
    const size_t rb = iq_row_bytes(22, K);
    for (int col = 0; col < ncols; ) {
        // Keep the last two columns together when a full tile would leave one.
        const int left = ncols - col;
        const int n = left == kGmCols + 1 ? kGmCols - 1 : std::min(left, kGmCols);
        const auto* q = (const block_q8_1*) x + (size_t) col * (K / 32);
        launch_pdl(mmvq_iq2s_mma_kernel<2, true>, dim3((unsigned) (N / 32)), dim3(256), 0, (cudaStream_t) stream,
                   (const uint8_t*) weights, rb, q, y + col * ld, K, N, n, (int) ld);
        col += n;
    }
    check("iq2s_mmvq_aligned");
    return true;
}

bool q5k_mmvq_aligned(const void* weights, const void* x, float* y, int K, int N, int ncols, int64_t ld,
                      void* stream) {
    if (ncols < 2 || K <= 0 || K % 512 || N <= 0 || N % 32 || ld < N || ld > INT32_MAX ||
        (((uintptr_t) weights | (uintptr_t) x) & 15) || g_old_kernels || !mmvq_mma_sms())
        return false;
    const size_t rb = iq_row_bytes(13, K);
    // Small N leaves too few row tiles to fill the card, so split K across CTAs instead;
    // each CTA then owns a chunk range and the partial sums atomicAdd into a zeroed y.
    const int nch = K / 512;
    const int split_k = std::min(nch, std::max(1, 128 / (N / 32)));
    const int nc = (nch + split_k - 1) / split_k;
    for (int col = 0; col < ncols; ) {
        // Keep the last two columns together when a full tile would leave one.
        const int left = ncols - col;
        const int n = left == kGmCols + 1 ? kGmCols - 1 : std::min(left, kGmCols);
        const auto* q = (const block_q8_1*) x + (size_t) col * (K / 32);
        if (split_k > 1) cudaMemsetAsync(y + col * ld, 0, (size_t) n * ld * sizeof(float), (cudaStream_t) stream);
        launch_pdl(mmvq_q5k_mma_kernel<2, true>, dim3((unsigned) (N / 32), (unsigned) split_k), dim3(256), 0,
                   (cudaStream_t) stream, (const uint8_t*) weights, rb, q, y + col * ld, K, N, n, (int) ld, nc,
                   split_k > 1);
        col += n;
    }
    check("q5k_mmvq_aligned");
    return true;
}

bool q6k_mmvq_aligned(const void* weights, const void* x, float* y, int K, int N, int ncols, int64_t ld,
                      void* stream) {
    if (ncols < 2 || K <= 0 || K % 512 || N <= 0 || N % 32 || ld < N || ld > INT32_MAX ||
        (((uintptr_t) weights | (uintptr_t) x) & 15) || g_old_kernels || !mmvq_mma_sms())
        return false;
    const size_t rb = iq_row_bytes(14, K);
    // Small N leaves too few row tiles to fill the card, so split K across CTAs instead;
    // each CTA then owns a chunk range and the partial sums atomicAdd into a zeroed y.
    const int nch = K / 512;
    const int split_k = std::min(nch, std::max(1, 128 / (N / 32)));
    const int nc = (nch + split_k - 1) / split_k;
    for (int col = 0; col < ncols; ) {
        // Keep the last two columns together when a full tile would leave one.
        const int left = ncols - col;
        const int n = left == kGmCols + 1 ? kGmCols - 1 : std::min(left, kGmCols);
        const auto* q = (const block_q8_1*) x + (size_t) col * (K / 32);
        if (split_k > 1) cudaMemsetAsync(y + col * ld, 0, (size_t) n * ld * sizeof(float), (cudaStream_t) stream);
        launch_pdl(mmvq_q6k_mma_kernel<2, false>, dim3((unsigned) (N / 32), (unsigned) split_k), dim3(256), 0,
                   (cudaStream_t) stream, (const uint8_t*) weights, rb, q, y + col * ld, K, N, n, (int) ld, nc,
                   split_k > 1);
        col += n;
    }
    check("q6k_mmvq_aligned");
    return true;
}

bool q4k_mmvq_aligned(const void* weights, const void* x, float* y, int K, int N, int ncols, int64_t ld,
                      void* stream) {
    if (ncols < 2 || K <= 0 || K % 512 || N <= 0 || N % 32 || ld < N || ld > INT32_MAX ||
        (((uintptr_t) weights | (uintptr_t) x) & 15) || g_old_kernels || !mmvq_mma_sms())
        return false;
    const size_t rb = iq_row_bytes(12, K);
    // Small N leaves too few row tiles to fill the card, so split K across CTAs instead;
    // each CTA then owns a chunk range and the partial sums atomicAdd into a zeroed y.
    const int nch = K / 512;
    const int split_k = std::min(nch, std::max(1, 128 / (N / 32)));
    const int nc = (nch + split_k - 1) / split_k;
    for (int col = 0; col < ncols; ) {
        // Keep the last two columns together when a full tile would leave one.
        const int left = ncols - col;
        const int n = left == kGmCols + 1 ? kGmCols - 1 : std::min(left, kGmCols);
        const auto* q = (const block_q8_1*) x + (size_t) col * (K / 32);
        if (split_k > 1) cudaMemsetAsync(y + col * ld, 0, (size_t) n * ld * sizeof(float), (cudaStream_t) stream);
        launch_pdl(mmvq_q4k_mma_kernel<2, true>, dim3((unsigned) (N / 32), (unsigned) split_k), dim3(256), 0,
                   (cudaStream_t) stream, (const uint8_t*) weights, rb, q, y + col * ld, K, N, n, (int) ld, nc,
                   split_k > 1);
        col += n;
    }
    check("q4k_mmvq_aligned");
    return true;
}

void iq_mmvq(int t, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    const size_t rb = iq_row_bytes(t, n_in);
    cudaStream_t s = (cudaStream_t) stream;
    const auto* W = (const uint8_t*) w;
    const auto* X = (const block_q8_1*) x_q8_1;
    switch (t) {
#define MMVQ_CASE(T) case T: launch_mmvq<T>(W, rb, X, y, n_in, n_out, ncols, s); break;
        MMVQ_FMTS(MMVQ_CASE)
#undef MMVQ_CASE
        default: basalt::log::error("basalt", "iq_mmvq: type %d is not supported", t); std::exit(1);
    }
    check("iq_mmvq");
}

void iq_dequant_f16(int t, const void* src, int64_t n, uint16_t* dst, void* stream, const float* scale) {
    if (n % 256 != 0 || !is_iq(t)) { basalt::log::error("basalt", "iq_dequant_f16: bad arguments"); std::exit(1); }
    dequant_flat_kernel<__half><<<(unsigned) (n / 256), 32, 0, (cudaStream_t) stream>>>(t, src, (__half*) dst, scale);
    check("iq_dequant_f16");
}

namespace {
// a block per token, four warps taking its 256-value blocks in turn (a warp a block, as the lane layout of dq_dispatch wants)
__global__ void __launch_bounds__(128) embed_rows_kernel(int ty, const uint8_t* __restrict__ table, const uint8_t* __restrict__ hot,
                                  int64_t n_hot, size_t row_bytes, const int32_t* __restrict__ tokens, int64_t n_embd,
                                  float* __restrict__ y) {
    const int t = blockIdx.x;
    const int32_t tok = tokens[t];
    const uint8_t* row = (tok < n_hot ? hot : table) + (size_t) tok * row_bytes;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int64_t b = warp; b < n_embd / QK_K; b += 4)
        dq_dispatch<float>(ty, row, b, y + (size_t) t * n_embd + b * QK_K, lane);
}
}  // namespace

void iq_embed_rows(int t, const void* table, size_t row_bytes, const int32_t* tokens, int64_t n_tok, int64_t n_embd,
                   float* out, void* stream, const void* hot, int64_t n_hot) {
    if (n_tok <= 0) return;
    if (n_embd % 256 != 0 || !embed_type_supported(t)) { basalt::log::error("basalt", "iq_embed_rows: bad arguments"); std::exit(1); }
    if (hot == nullptr) n_hot = 0;
    // a block a token: the grid is a token count (at most 2^31 - 1), not limited as a grid's y dimension is
    embed_rows_kernel<<<(unsigned) n_tok, 128, 0, (cudaStream_t) stream>>>(
        t, (const uint8_t*) table, (const uint8_t*) hot, n_hot, row_bytes, tokens, n_embd, out);
    check("iq_embed_rows");
}

void iq_dequant_f32(int t, const void* src, int64_t n, float* dst, void* stream) {
    if (n % 256 != 0 || !embed_type_supported(t)) { basalt::log::error("basalt", "iq_dequant_f32: bad arguments"); std::exit(1); }
    dequant_flat_kernel<float><<<(unsigned) (n / 256), 32, 0, (cudaStream_t) stream>>>(t, src, dst);
    check("iq_dequant_f32");
}

void iq_dequant_gu_f16(int t, const void* gate, const void* up, int64_t n_ff, int64_t n_embd, uint16_t* dst, void* stream,
                       const float* scale, int up_type) {
    if (up_type < 0) up_type = t;
    // checked like the other entry points: an unknown type would leave `dst` unwritten, a wrong prompt and no error
    if (n_embd % 256 != 0 || !is_iq(t) || !is_iq(up_type)) { basalt::log::error("basalt", "iq_dequant_gu_f16: type %d / %d / %lld", t, up_type, (long long) n_embd); std::exit(1); }
    const int64_t per_row = n_embd / 256;
    dequant_gu_kernel<<<dim3((unsigned) (n_ff * per_row), 2), 32, 0, (cudaStream_t) stream>>>(t, up_type, gate, up, per_row,
                                                                                           (__half*) dst, scale);
    check("iq_dequant_gu_f16");
}

size_t native_expert_act_bytes(const cpu::NativeFmt& f) {
    if (f.gu_act == cpu::kNativeActF32) return f.act_bytes;
    return (size_t) (f.n_embd / 32) * sizeof(block_q8_1);
}

void native_expert_act_rows(const cpu::NativeFmt& f, const float* x, int64_t rows, void* y, void* stream) {
    if (f.gu_act == cpu::kNativeActF32) exl3_copy_rows(x, (float*) y, rows * f.n_embd, stream);
    else quantize_q8_1_rows(x, rows, f.n_embd, y, stream);
}

bool native_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, int up_type) noexcept {
    if (!cpu::native_scales_supported(gu_type, up_type, d_type)) return false;
    const int qg = gu_qk(gu_type), qd = d_qk(d_type);
    bool mix = up_type < 0 || up_type == gu_type;
    switch (gu_type * 100 + up_type) {
#define MIX_OK(TG, TU) case TG * 100 + TU: mix = true; break;
        GU_MIX(MIX_OK)
#undef MIX_OK
        default: break;
    }
    return mix && qg > 0 && qd > 0 && is_iq(gu_type) && is_iq(d_type) && n_embd % qg == 0 && n_ff % qd == 0 &&
           n_embd % 256 == 0 && (n_ff * n_embd) % 256 == 0;
}

// the EXL3 / STQ-Trellis types: their own kernels, one trellis codebook per layer
inline bool exl3_family(int type) { return cpu::exl3_supported(type) || cpu::stq_pair_supported(type); }

NativeExpertLayout native_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, float swiglu_limit,
                                        int up_type) {
    if (exl3_family(gu_type)) {   // exl3_expert_supported, not native_expert_supported, covers these types
        NativeExpertLayout L = exl3_expert_layout(gu_type, d_type, n_embd, n_ff);
        L.swiglu_limit = swiglu_limit;   // the grouped launcher refuses a limit
        return L;
    }
    NativeExpertLayout L;
    L.swiglu_limit = swiglu_limit;
    L.gu_type = gu_type;
    L.up_type = up_type < 0 ? gu_type : up_type;
    L.d_type = d_type;
    L.n_embd = n_embd;
    L.n_ff = n_ff;
    L.gu_row = iq_row_bytes(gu_type, n_embd);
    L.up_row = iq_row_bytes(L.up_type, n_embd);
    L.d_row = iq_row_bytes(d_type, down_k(d_type, n_ff));
    L.up_off = (size_t) n_ff * L.gu_row;
    L.down_off = L.up_off + (size_t) n_ff * L.up_row;
    L.bytes = L.down_off + (size_t) n_embd * L.d_row + cpu::native_scale_bytes(gu_type, d_type);
    return L;
}

void native_expert_gateless(NativeExpertLayout& L, float cap) {
    L.relu2_cap = cap;
    L.up_off = 0;
    L.down_off = (size_t) L.n_ff * L.up_row;
    L.bytes = L.down_off + (size_t) L.n_embd * L.d_row + cpu::native_scale_bytes(L.gu_type, L.d_type);
}

uint64_t native_expert_stride(int type, uint64_t blob) {
    const uint64_t block = type == 8 ? 34 : type == 40 ? 36 : type == 46 ? 132 : 1;   // Q8_0, NVFP4, MXFP8
    uint64_t a = block, b = 16;
    while (b) {
        const uint64_t t = a % b;
        a = b;
        b = t;
    }
    const uint64_t unit = block / a * 16;
    return (blob + unit - 1) / unit * unit;
}

size_t native_expert_scratch_bytes(int64_t cap, int64_t n_ff) {
    const size_t f = (size_t) cap * (size_t) n_ff * sizeof(float);
    const size_t hq = (size_t) cap * (size_t) (down_k(46, n_ff) / 32) * sizeof(block_q8_1);   // an MXFP8 down's padded entries
    return 3 * ((f + 255) & ~(size_t) 255) + ((hq + 255) & ~(size_t) 255);
}

size_t native_expert_scratch_bytes(const NativeExpertLayout& L, int64_t cap) {
    if (exl3_family(L.gu_type)) return exl3_expert_scratch_bytes(cap, L.n_embd, L.n_ff);
    return native_expert_scratch_bytes(cap, L.n_ff);
}

int g_exp_phase = 0;   // the bench: 0 all, 1 gate/up + swiglu + quantize only, 2 down only

void native_expert_set_mode(int mode, int phase) {
    (void) mode;
    g_exp_phase = phase;
}

void native_grouped_set_v1(bool v1) { g_grouped_v1 = v1; }
bool native_grouped_v1() { return g_grouped_v1; }
int native_expert_phase() { return g_exp_phase; }
void native_grouped_set_mma_hint(bool on) {
    t_gu_mma_hint = on ? 1 : 0;
}

namespace {

// SwiGLU with a limit, then the q8_1 blocks (the same pass as swiglu_q8_1_entries_kernel): gate is capped above at
// `limit`, up is clamped to [-limit, limit], silu is expf-exact.
template<bool PDL>
__global__ void __launch_bounds__(256) swiglu_clamp_q8_1_entries_kernel(const float* __restrict__ gate,
                                                                        const float* __restrict__ up,
                                                                        const int32_t* __restrict__ grp_start,
                                                                        const int32_t* __restrict__ n_groups, int n_ff,
                                                                        float limit, block_q8_1* __restrict__ hq) {
    if constexpr (PDL) pdl_trigger();
    const long long lo = (long long) grp_start[0] * n_ff, hi = (long long) grp_start[*n_groups] * n_ff;
    if constexpr (PDL) pdl_wait();
    for (long long i = lo + (long long) blockIdx.x * blockDim.x + threadIdx.x; i < hi;
         i += (long long) gridDim.x * blockDim.x) {
        const float g = fminf(gate[i], limit);
        const float u = fmaxf(fminf(up[i], limit), -limit);
        const float h = __fmul_rn(g / (1.0f + expf(-g)), u);
        q8_1_store(h, hq, i);
    }
}

// The softcapped SwiGLU, then the q8_1 blocks (the same pass as swiglu_q8_1_entries_kernel): h = cg tanh(g / cg) sigmoid(g)
// cu tanh(u / cu), in fp32.
template<bool PDL>
__global__ void __launch_bounds__(256) swiglu_softcap_q8_1_entries_kernel(const float* __restrict__ gate,
                                                                          const float* __restrict__ up,
                                                                          const int32_t* __restrict__ grp_start,
                                                                          const int32_t* __restrict__ n_groups, int n_ff,
                                                                          float cg, float cu, block_q8_1* __restrict__ hq) {
    if constexpr (PDL) pdl_trigger();
    const long long lo = (long long) grp_start[0] * n_ff, hi = (long long) grp_start[*n_groups] * n_ff;
    if constexpr (PDL) pdl_wait();
    for (long long i = lo + (long long) blockIdx.x * blockDim.x + threadIdx.x; i < hi;
         i += (long long) gridDim.x * blockDim.x) {
        const float g = gate[i], u = up[i];
        const float gc = cg > 0.0f ? cg * tanhf(g / cg) : g;
        const float uc = cu > 0.0f ? cu * tanhf(u / cu) : u;
        const float h = __fmul_rn(__fmul_rn(gc, 1.0f / (1.0f + expf(-g))), uc);
        q8_1_store(h, hq, i);
    }
}

// GELU (tanh form) gating, then the q8_1 blocks (the same pass as swiglu_q8_1_entries_kernel): h = gelu_tanh(g) u, in fp32.
template<bool PDL>
__global__ void __launch_bounds__(256) gelu_q8_1_entries_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                                                const int32_t* __restrict__ grp_start,
                                                                const int32_t* __restrict__ n_groups, int n_ff, int n_ffk,
                                                                block_q8_1* __restrict__ hq) {
    // n_ffk > n_ff: each entry's q8_1 row is n_ffk values wide, the values past n_ff zero (an MXFP8 down)
    if constexpr (PDL) pdl_trigger();
    const long long lo = (long long) grp_start[0] * n_ffk, hi = (long long) grp_start[*n_groups] * n_ffk;
    if constexpr (PDL) pdl_wait();
    for (long long i = lo + (long long) blockIdx.x * blockDim.x + threadIdx.x; i < hi;
         i += (long long) gridDim.x * blockDim.x) {
        float v = 0.0f;
        if (n_ffk == n_ff) {
            const float g = gate[i];
            v = __fmul_rn(0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))), up[i]);
        } else {
            const long long e = i / n_ffk, c = i - e * n_ffk;
            if (c < n_ff) {
                const float g = gate[e * n_ff + c];
                v = __fmul_rn(0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))), up[e * n_ff + c]);
            }
        }
        q8_1_store(v, hq, i);
    }
}

// A gateless expert's squared ReLU, then the q8_1 blocks: entry e's up rows [0, n_ff / 2) are in gate, the rest in up
// (each [entries][n_ff / 2], the gate/up kernels run over the rows as two halves); h = relu(cap tanh(u / cap))^2 in fp32
// (u <= 0 skips the tanh: its h is +0 either way). MASK: also act_mask[i / 32], bit i % 32 set where value i's code is
// not zero - the words the column-major sparse down reads (n_ff a multiple of 32 and the call's entries from a whole
// block, so a warp is one q8_1 block).
template<bool PDL, bool MASK = false>
__global__ void __launch_bounds__(256) relu2_q8_1_entries_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                                                 const int32_t* __restrict__ grp_start,
                                                                 const int32_t* __restrict__ n_groups, int n_ff, float cap,
                                                                 block_q8_1* __restrict__ hq,
                                                                 uint32_t* __restrict__ act_mask) {
    if constexpr (PDL) pdl_trigger();
    const long long lo = (long long) grp_start[0] * n_ff, hi = (long long) grp_start[*n_groups] * n_ff;
    if constexpr (PDL) pdl_wait();
    const int half = n_ff / 2;
    for (long long i = lo + (long long) blockIdx.x * blockDim.x + threadIdx.x; i < hi;
         i += (long long) gridDim.x * blockDim.x) {
        const long long e = i / n_ff;
        const int c = (int) (i - e * n_ff);
        const float u = c < half ? gate[e * half + c] : up[e * half + c - half];
        const float r = u <= 0.0f ? 0.0f : fmaxf(cap * tanhf(u / cap), 0.0f);
        if constexpr (MASK) {
            const int8_t q = q8_1_store_code(__fmul_rn(r, r), hq, i);
            const uint32_t b = __ballot_sync(0xffffffffu, q != 0);
            if ((i & 31) == 0) act_mask[i >> 5] = b;
        } else {
            q8_1_store(__fmul_rn(r, r), hq, i);
        }
    }
}

enum class Act { Plain, Clamp, Softcap, Gelu, Relu2 };

// native_expert_grouped's body; ACT selects the activation at compile time, so the plain instantiation is the original
// launch sequence.
template<Act ACT>
void grouped_impl(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                  const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                  int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, void* stream,
                  int64_t grid_groups, [[maybe_unused]] float limit) {
    constexpr bool CLAMP = ACT == Act::Clamp;
    if (cap_groups <= 0 || cap_entries <= 0) return;
    if (exl3_family(L.gu_type)) {   // the EXL3 types have their own kernels and no clamp or softcap
        basalt::log::error("basalt", "native_expert_grouped: EXL3 type %d has no clamped or softcap variant", L.gu_type);
        std::exit(1);
    }
    if (L.n_ff % 32 != 0) { basalt::log::error("basalt", "native_expert_grouped: n_ff %lld", (long long) L.n_ff); std::exit(1); }
    cudaStream_t s = (cudaStream_t) stream;
    const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float), fa = (f + 255) & ~(size_t) 255;
    float* gate = (float*) scratch;
    float* up = (float*) ((uint8_t*) scratch + fa);
    float* h = (float*) ((uint8_t*) scratch + 2 * fa);
    block_q8_1* hq = (block_q8_1*) ((uint8_t*) scratch + 3 * fa);
    const auto* X = (const block_q8_1*) x_q8_1;
    const bool v1 = g_grouped_v1;
    // Validate both planes before launching any reader of a resident expert.
    if (L.down_sectors && (L.colmajor_down || ACT != Act::Relu2 || L.relu2_cap != 16.f ||
                           !mxfp4_gu_relu2_halfwarp_usable(L) || !mxfp4_down_staged_usable(L) ||
                           L.up_off || L.down_off != 1671168 || L.bytes != 3342336)) {
        basalt::log::error("basalt", "native_expert_grouped: invalid MXFP4 sector layout");
        std::exit(1);
    }
    // a column-major W_down: relu2 writes the nonzero-code masks into h's place (h is not used by the gateless path;
    // the masks are 1/32 of it) and the sparse down kernel reads them
    uint32_t* act_mask = (uint32_t*) h;
    const bool sparse_dn = ACT == Act::Relu2 && L.colmajor_down;
    if (L.colmajor_down && (ACT != Act::Relu2 || v1 || g_old_kernels || !mxfp4_down_sparse_usable(L))) {
        basalt::log::error("basalt", "native_expert_grouped: a column-major MXFP4 down (n_embd %lld, n_ff %lld, type %d) "
                           "needs the gateless sparse kernel and the default kernels", (long long) L.n_embd,
                           (long long) L.n_ff, L.d_type);
        std::exit(1);
    }
    const bool sm90 = sm90_usable((const void*) native_gu_stream_kernel<40, 2>);
    const bool chain = sm90 && g_gu2 >= 2 && !v1 && !g_old_kernels && t_dependents;   // SwiGLU and down as dependents (sm_90+)
    // Small group envelopes favor the cache-resident legacy MXFP4 path. Bound the decision by the host plan's
    // capacities, including entry capacity so padded small plans with few entries still fall back.
    const bool mxfp4_cpasync = cap_groups >= 2 && cap_entries >= 8 &&
                              (cap_groups >= 4 || cap_entries >= 4 * cap_groups);
    int64_t gy = (v1 || grid_groups <= 0 || grid_groups > cap_groups) ? cap_groups : grid_groups;
    if (chain && grid_groups <= 0 && g_dec_gy > 0 && gy > g_dec_gy) gy = g_dec_gy;
    // a gateless expert's up rows run through the gate/up kernels as two halves: rows [0, n_ff / 2) as the "gate", the
    // rest as the "up"
    NativeExpertLayout Lh = L;
    if constexpr (ACT == Act::Relu2) {
        Lh.n_ff = L.n_ff / 2;
        Lh.gu_row = L.up_row;
        Lh.up_off = L.up_off + (size_t) Lh.n_ff * L.up_row;
    }
    const NativeExpertLayout& Lg = Lh;
    // For small resident groups the paired rows halve the gate/up grid. The PCIe grid strides over
    // groups and wide windows benefit from decoding the weights once for several entries.
    const bool rows2 = Lg.n_embd == 2048 && Lg.n_ff == 512 && cap_entries <= 64 && grid_groups <= 0;
    const dim3 ggu((unsigned) ((2 * Lg.n_ff + GU_ROWS - 1) / GU_ROWS), (unsigned) gy);
    if (g_exp_phase != 2) {
    if (ACT == Act::Relu2 && (L.up_type != L.gu_type || L.n_ff % 64 != 0)) {
        basalt::log::error("basalt", "native_expert_grouped: a gateless expert needs one type and n_ff %% 64 == 0");
        std::exit(1);
    }
    // a gateless MXFP4 expert of latent 768: up rows, squared ReLU and q8_1 (and the sparse down's masks) in one kernel
    const bool fused_relu2 = ACT == Act::Relu2 && t_relu2_fused && !v1 && !g_old_kernels && mxfp4_gu_relu2_halfwarp_usable(L);
    if (fused_relu2) {
        const dim3 ghw((unsigned) (L.n_ff / 32), (unsigned) gy);
        if (sparse_dn)
            launch_pdl(native_gu_relu2_halfwarp_kernel<true>, ghw, dim3(256), 0, s, grp_ptr, grp_start, n_groups,
                       ent_tok, X, L, hq, act_mask);
        else
            launch_pdl(native_gu_relu2_halfwarp_kernel<false>, ghw, dim3(256), 0, s, grp_ptr, grp_start, n_groups,
                       ent_tok, X, L, hq, (uint32_t*) nullptr);
    } else if (L.up_type != L.gu_type) {   // a mixed layer: the gu2 rows only
        if (v1 || !g_gu2 || g_old_kernels || !gu2_usable(L)) {
            basalt::log::error("basalt", "native_expert_grouped: gate %d / up %d rows need the default kernels",
                               L.gu_type, L.up_type);
            std::exit(1);
        }
        const dim3 g2((unsigned) ((2 * L.n_ff + GU2_ROWS - 1) / GU2_ROWS), ggu.y);
        switch (L.gu_type * 100 + L.up_type) {
#define GU_MIX_CASE(TG, TU) case TG * 100 + TU: \
            native_gu2_kernel<TG, TU><<<g2, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
            GU_MIX(GU_MIX_CASE)
#undef GU_MIX_CASE
            default: basalt::log::error("basalt", "native_expert_grouped: gate %d / up %d", L.gu_type, L.up_type); std::exit(1);
        }
    } else if (ACT != Act::Relu2 && sm90 && !v1 && !g_old_kernels && L.gu_type == 40 && cap_entries >= kStreamWide &&
               cap_groups <= kNvMaxGroups && L.n_embd == 2304 && L.n_ff % 16 == 0) {
        launch_gu_stream<40, 2>(s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    } else if (ACT != Act::Relu2 && sm90 && !v1 && !g_old_kernels && L.gu_type == 46 && cap_groups <= kNvMaxGroups &&
               L.n_embd == 2304 && L.n_ff % 16 == 0) {
        gu_stream<46>(cap_entries, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);   // every row count: its bits
    } else
    switch (L.gu_type) {
#define GU_CASE(T) case T: launch_gu<T>(ggu, s, grp_ptr, grp_start, n_groups, ent_tok, X, Lg, gate, up, !v1, rows2, mxfp4_cpasync); break;
        GU_FMTS(GU_CASE)
#undef GU_CASE
        default: basalt::log::error("basalt", "native_expert_grouped: gate/up type %d", L.gu_type); std::exit(1);
    }
    check("native_expert_grouped/gu");
    const int64_t n_ffk = down_k(L.d_type, L.n_ff);
    if (n_ffk != L.n_ff && ACT != Act::Gelu) {
        basalt::log::error("basalt", "native_expert_grouped: an MXFP8 down at n_ff %lld needs the GELU gate", (long long) L.n_ff);
        std::exit(1);
    }
    const long long nh = (long long) cap_entries * (ACT == Act::Gelu ? n_ffk : L.n_ff);
    const bool sw_v1 = v1;
    if constexpr (ACT == Act::Relu2) {
        if (!fused_relu2) {
            const dim3 gr((unsigned) ((nh + 255) / 256));
            if (sparse_dn && chain)
                launch_dependent(relu2_q8_1_entries_kernel<true, true>, gr, s, (const float*) gate, (const float*) up, grp_start,
                                 n_groups, (int) L.n_ff, L.relu2_cap, hq, act_mask);
            else if (sparse_dn)
                relu2_q8_1_entries_kernel<false, true><<<gr, 256, 0, s>>>(gate, up, grp_start, n_groups, (int) L.n_ff,
                                                                          L.relu2_cap, hq, act_mask);
            else if (chain)
                launch_dependent(relu2_q8_1_entries_kernel<true>, gr, s, (const float*) gate, (const float*) up, grp_start,
                                 n_groups, (int) L.n_ff, L.relu2_cap, hq, (uint32_t*) nullptr);
            else
                relu2_q8_1_entries_kernel<false><<<gr, 256, 0, s>>>(gate, up, grp_start, n_groups, (int) L.n_ff, L.relu2_cap,
                                                                    hq, nullptr);
        }
    } else if constexpr (ACT == Act::Gelu) {
        if (chain)
            launch_dependent(gelu_q8_1_entries_kernel<true>, dim3((unsigned) ((nh + 255) / 256)), s, (const float*) gate,
                             (const float*) up, grp_start, n_groups, (int) L.n_ff, (int) n_ffk, hq);
        else
            gelu_q8_1_entries_kernel<false><<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, up, grp_start, n_groups,
                                                                                          (int) L.n_ff, (int) n_ffk, hq);
    } else if constexpr (ACT == Act::Softcap) {
        if (chain)
            launch_dependent(swiglu_softcap_q8_1_entries_kernel<true>, dim3((unsigned) ((nh + 255) / 256)), s,
                             (const float*) gate, (const float*) up, grp_start, n_groups, (int) L.n_ff, L.gate_softcap,
                             L.up_softcap, hq);
        else
            swiglu_softcap_q8_1_entries_kernel<false><<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(
                gate, up, grp_start, n_groups, (int) L.n_ff, L.gate_softcap, L.up_softcap, hq);
    } else if constexpr (CLAMP) {
        if (chain)
            launch_dependent(swiglu_clamp_q8_1_entries_kernel<true>, dim3((unsigned) ((nh + 255) / 256)), s,
                             (const float*) gate, (const float*) up, grp_start, n_groups, (int) L.n_ff, limit, hq);
        else
            swiglu_clamp_q8_1_entries_kernel<false><<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(
                gate, up, grp_start, n_groups, (int) L.n_ff, limit, hq);
    } else if (sw_v1) {
        swiglu_entries_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, up, h, nh);
        quantize_q8_1_kernel<false><<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(h, hq, nh);
    } else if (chain) {
        launch_dependent(swiglu_q8_1_entries_pdl_kernel, dim3((unsigned) ((nh + 255) / 256)), s, (const float*) gate,
                         (const float*) up, grp_start, n_groups, (int) L.n_ff, hq);
    } else {
        swiglu_q8_1_entries_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, up, grp_start, n_groups,
                                                                                (int) L.n_ff, hq);
    }
    check("native_expert_grouped/swiglu");
    }
    if (g_exp_phase == 1) return;
    if (L.down_sectors) {
        const dim3 grid(24, (unsigned) gy);
        // Both variants read sector weights. Use paired register lookups on narrow windows.
        if (chain && cap_entries == cap_groups && cap_entries <= 30 && cap_entries % 10 == 0)
            launch_dependent_smem<512>(sector_down<true>, grid, 0, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        else if (chain)
            launch_dependent_smem<512>(sector_down<false>, grid, 0, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        else
            sector_down<false><<<grid, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        check("native_expert_grouped/sectors");
        return;
    }
    const int d_rows = (!g_old_kernels && L.n_ff == 640) ? (kDown40Type(L.d_type) ? 32 : (L.d_type == 42 ? 16 : 8)) : 8;
    const dim3 gd((unsigned) ((L.n_embd + d_rows - 1) / d_rows), (unsigned) gy);
    // The streamed NVFP4 down kernel uses a different reduction order. Mixed experts keep the per-entry order.
    if (sparse_dn) {
        // a block row an entry (striding past kSpMaxRows): the call's entries, not its groups, are the work
        launch_down_sparse((unsigned) std::min<int64_t>(cap_entries, kSpMaxRows), s, chain, grp_ptr, grp_start, n_groups,
                           ent_dst, hq, act_mask, L, out);
    } else if (sm90 && !v1 && !g_old_kernels && L.d_type == GGML_TYPE_NVFP4 && L.gu_type == L.d_type &&
        cap_groups <= kNvMaxGroups && L.n_ff == 1152 && L.n_embd % 32 == 0) {
        down_stream<40>(cap_entries, s, chain, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);   // every row count: its bits
    } else if (sm90 && !v1 && !g_old_kernels && L.d_type == 46 && cap_groups <= kNvMaxGroups && L.n_ff == 1152 && L.n_embd % 16 == 0) {
        down_stream<46>(cap_entries, s, chain, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);   // every row count: its bits
    } else switch (L.d_type) {
#define DOWN_CASE(T) case T: launch_down<T>(gd, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, chain, mxfp4_cpasync); break;
        D_FMTS(DOWN_CASE)
#undef DOWN_CASE
        default: basalt::log::error("basalt", "native_expert_grouped: down type %d", L.d_type); std::exit(1);
    }
    check("native_expert_grouped/down");
}

}  // namespace

void native_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                           int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, void* stream,
                           int64_t grid_groups) {
    if (exl3_family(L.gu_type)) {   // x_q8_1 holds the tokens' float rows (native_expert_act_rows)
        if (L.gelu || L.gate_softcap > 0.0f || L.up_softcap > 0.0f || L.relu2_cap > 0.0f) {
            basalt::log::error("basalt", "native_expert_grouped: EXL3 type %d has no GELU gate, softcap or gateless form",
                               L.gu_type);
            std::exit(1);
        }
        exl3_expert_grouped(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries,
                            (const float*) x_q8_1, scratch, out, stream, grid_groups, L.swiglu_limit);
        return;
    }
    if (L.relu2_cap > 0.0f)
        grouped_impl<Act::Relu2>(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_1,
                                 scratch, out, stream, grid_groups, 0.0f);
    else if (L.gelu)
        grouped_impl<Act::Gelu>(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_1,
                                scratch, out, stream, grid_groups, 0.0f);
    else if (L.gate_softcap > 0.0f || L.up_softcap > 0.0f)
        grouped_impl<Act::Softcap>(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_1,
                                   scratch, out, stream, grid_groups, 0.0f);
    else if (L.swiglu_limit > 0.0f)
        grouped_impl<Act::Clamp>(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_1, scratch,
                                 out, stream, grid_groups, L.swiglu_limit);
    else
        grouped_impl<Act::Plain>(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_1, scratch,
                                 out, stream, grid_groups, 0.0f);
}

const float* native_expert_hidden(const NativeExpertLayout& L, void* scratch, int64_t cap_entries, void* stream) {
    if (exl3_family(L.gu_type) || L.gelu || L.gate_softcap > 0.0f || L.up_softcap > 0.0f || L.swiglu_limit > 0.0f || L.relu2_cap > 0.0f)
        return nullptr;
    const long long n = (long long) cap_entries * L.n_ff;
    const size_t fa = ((size_t) n * sizeof(float) + 255) & ~(size_t) 255;   // grouped_impl's rows
    const float* gate = (const float*) scratch;
    const float* up = (const float*) ((const uint8_t*) scratch + fa);
    float* h = (float*) ((uint8_t*) scratch + 2 * fa);
    swiglu_entries_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(gate, up, h, n);
    check("native_expert_hidden");
    return h;
}

void native_expert_grouped_clamped(const NativeExpertLayout& L, float swiglu_limit, const unsigned long long* grp_ptr,
                                   const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                   const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const void* x_q8_1,
                                   void* scratch, float* out, void* stream, int64_t grid_groups) {
    if (exl3_family(L.gu_type)) {
        exl3_expert_grouped(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries,
                            (const float*) x_q8_1, scratch, out, stream, grid_groups, swiglu_limit);
        return;
    }
    grouped_impl<Act::Clamp>(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_1, scratch,
                             out, stream, grid_groups, swiglu_limit);
}

namespace {
__global__ void gated_mlp_plan_kernel(const void* blob, int n_tok, unsigned long long* ptr, int32_t* start, int32_t* n_groups,
                                      int32_t* dst, int32_t* tok) {
    for (int i = threadIdx.x; i < n_tok; i += blockDim.x) {
        dst[i] = i;
        tok[i] = i;
    }
    if (threadIdx.x == 0) {
        ptr[0] = (unsigned long long) blob;
        start[0] = 0;
        start[1] = n_tok;
        n_groups[0] = 1;
    }
}
size_t plan_offset(int64_t cap_tok, int64_t n_ff) { return (native_expert_scratch_bytes(cap_tok, n_ff) + 255) & ~(size_t) 255; }
}  // namespace

size_t gated_mlp_scratch_bytes(int64_t cap_tok, int64_t n_ff) {
    return plan_offset(cap_tok, n_ff) + 256 + (size_t) cap_tok * 8;
}

void gated_mlp_clamped(const NativeExpertLayout& L, float swiglu_limit, const void* blob, int n_tok, int64_t cap_tok,
                       const void* x_q8_1, void* scratch, float* out, void* stream) {
    if (n_tok <= 0) return;
    cudaStream_t s = (cudaStream_t) stream;
    uint8_t* plan = (uint8_t*) scratch + plan_offset(cap_tok, L.n_ff);
    auto* ptr = (unsigned long long*) plan;
    auto* start = (int32_t*) (plan + 8);
    auto* ng = start + 2;
    auto* dst = ng + 1;
    auto* tok = dst + cap_tok;
    gated_mlp_plan_kernel<<<1, 128, 0, s>>>(blob, n_tok, ptr, start, ng, dst, tok);
    check("gated_mlp_clamped/plan");
    grouped_impl<Act::Clamp>(L, ptr, start, ng, dst, tok, 1, n_tok, x_q8_1, scratch, out, stream, 0, swiglu_limit);
}

}  // namespace basalt::kernels
#endif  // IQ_DEV_ONLY
