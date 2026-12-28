// src/kernels/cuda/iq_mmvq.cu - iq_kernels.hpp's dense products, embedding rows and dequantizers.
#include "iq_kernels_files.hpp"

#include "iq_kernels_dequant.cuh"
#include "iq_kernels_multi.cuh"

#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>

#include "iq_kernels_mma_common.cuh"
#include "iq3_mma.cuh"
#include "iq2xs_mma.cuh"
#include "iq2s_mma.cuh"
#include "q4k_mma.cuh"
#include "q5k_mma.cuh"
#include "q6k_mma.cuh"

namespace basalt::kernels {
namespace {

// The codebook tables stay in constant memory here (blocks of 128 threads, one per 4 rows): staging their 2-8 KB per block
// cost more than it saved, while the grouped expert kernels gain from it (bitwise the same either way).
template<int TY>
void launch_mmvq(const uint8_t* W, size_t rb, const block_q8_1* X, float* y, int n_in, int n_out, int ncols,
                 cudaStream_t s) {
    const dim3 grid((unsigned) ((n_out + 3) / 4)), block(32, 4);
    auto go = [&](auto kernel) { launch_pdl(kernel, grid, block, 0, s, W, rb, X, y, n_in, n_out, ncols); };
    if constexpr (!kSplit<TY>) go(mmvq_kernel<TY>);
    else if (iq_old_kernels()) go(mmvq_kernel<TY>);
    else if (ncols <= 1) go(mmvq_multi_kernel<TY, 1>);
    else if (ncols == 2) go(mmvq_multi_kernel<TY, 2>);
    else if (ncols <= 4) go(mmvq_multi_kernel<TY, 4>);
    else if (ncols <= 6) go(mmvq_multi_kernel<TY, 6>);
    else go(mmvq_multi_kernel<TY, 8>);   // 8 at a time past 8
}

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

// The current device's SM count if it runs int8 tensor cores and this build has device code for them, else 0; per device.
int mmvq_mma_sms() {
    static std::atomic<int> known[64];   // 0 unknown, -1 no, else the SM count
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    int v = known[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int major = 0, sms = 0;
        cudaFuncAttributes f{};
        const bool q = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                       cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                       cudaFuncGetAttributes(&f, mmvq_q4k_mma_kernel<2, true>) == cudaSuccess;
        if (!q) (void) cudaGetLastError();
        v = q && major >= 8 && f.ptxVersion >= 80 && sms > 0 ? sms : -1;
        known[dev].store(v, std::memory_order_release);
    }
    return v > 0 ? v : 0;
}

bool iq_mmvq_mma_available() { return mmvq_mma_sms() > 0; }

bool iq3_mmvq_aligned(int type, const void* weights, const void* x, float* y, int K, int N, int ncols, int64_t ld,
                      void* stream) {
    if ((type != 21 && type != 18) || ncols < 2 || K <= 0 || K % 512 || N <= 0 || N % 32 ||
        ld < N || ld > INT32_MAX || (((uintptr_t) weights | (uintptr_t) x) & 15) || iq_old_kernels() ||
        !mmvq_mma_sms())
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
        (((uintptr_t) weights | (uintptr_t) x) & 15) || iq_old_kernels() || !mmvq_mma_sms())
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
        (((uintptr_t) weights | (uintptr_t) x) & 15) || iq_old_kernels() || !mmvq_mma_sms())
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

// Zero only the [rows][N] tile at y (rows `ld` apart): a 1D memset of rows*ld floats would overshoot the
// allocation when y is a non-zero-offset slice of a fused buffer (e.g. K/V inside attn_qgkv) and would
// clobber the sibling projections in [N, ld) of every row.
static void zero_tile(float* y, int64_t ld, int N, int rows, cudaStream_t stream) {
    if (ld == N) {
        cudaMemsetAsync(y, 0, (size_t) rows * N * sizeof(float), stream);
    } else {
        cudaMemset2DAsync(y, (size_t) ld * sizeof(float), 0, (size_t) N * sizeof(float), (size_t) rows, stream);
    }
}

bool q5k_mmvq_aligned(const void* weights, const void* x, float* y, int K, int N, int ncols, int64_t ld,
                      void* stream) {
    if (ncols < 2 || K <= 0 || K % 512 || N <= 0 || N % 32 || ld < N || ld > INT32_MAX ||
        (((uintptr_t) weights | (uintptr_t) x) & 15) || iq_old_kernels() || !mmvq_mma_sms())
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
        if (split_k > 1) zero_tile(y + (size_t) col * ld, ld, N, n, (cudaStream_t) stream);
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
        (((uintptr_t) weights | (uintptr_t) x) & 15) || iq_old_kernels() || !mmvq_mma_sms())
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
        if (split_k > 1) zero_tile(y + (size_t) col * ld, ld, N, n, (cudaStream_t) stream);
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
        (((uintptr_t) weights | (uintptr_t) x) & 15) || iq_old_kernels() || !mmvq_mma_sms())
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
        if (split_k > 1) zero_tile(y + (size_t) col * ld, ld, N, n, (cudaStream_t) stream);
        launch_pdl(mmvq_q4k_mma_kernel<2, true>, dim3((unsigned) (N / 32), (unsigned) split_k), dim3(256), 0,
                   (cudaStream_t) stream, (const uint8_t*) weights, rb, q, y + col * ld, K, N, n, (int) ld, nc,
                   split_k > 1);
        col += n;
    }
    check("q4k_mmvq_aligned");
    return true;
}

void iq_mmvq(int t, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    iq_files::load_modules();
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
    if (n % 256 != 0 || !iq_supported(t)) { basalt::log::error("basalt", "iq_dequant_f16: bad arguments"); std::exit(1); }
    iq_files::load_modules();
    dequant_flat_kernel<__half><<<(unsigned) (n / 256), 32, 0, (cudaStream_t) stream>>>(t, src, (__half*) dst, scale);
    check("iq_dequant_f16");
}

void iq_embed_rows(int t, const void* table, size_t row_bytes, const int32_t* tokens, int64_t n_tok, int64_t n_embd,
                   float* out, void* stream, const void* hot, int64_t n_hot) {
    if (n_tok <= 0) return;
    if (n_embd % 256 != 0 || !embed_type_supported(t)) { basalt::log::error("basalt", "iq_embed_rows: bad arguments"); std::exit(1); }
    if (hot == nullptr) n_hot = 0;
    iq_files::load_modules();
    // a block a token: the grid is a token count (at most 2^31 - 1), not limited as a grid's y dimension is
    embed_rows_kernel<<<(unsigned) n_tok, 128, 0, (cudaStream_t) stream>>>(
        t, (const uint8_t*) table, (const uint8_t*) hot, n_hot, row_bytes, tokens, n_embd, out);
    check("iq_embed_rows");
}

void iq_dequant_f32(int t, const void* src, int64_t n, float* dst, void* stream) {
    if (n % 256 != 0 || !embed_type_supported(t)) { basalt::log::error("basalt", "iq_dequant_f32: bad arguments"); std::exit(1); }
    iq_files::load_modules();
    dequant_flat_kernel<float><<<(unsigned) (n / 256), 32, 0, (cudaStream_t) stream>>>(t, src, dst);
    check("iq_dequant_f32");
}

void iq_dequant_gu_f16(int t, const void* gate, const void* up, int64_t n_ff, int64_t n_embd, uint16_t* dst, void* stream,
                       const float* scale, int up_type) {
    if (up_type < 0) up_type = t;
    // checked like the other entry points: an unknown type would leave `dst` unwritten, a wrong prompt and no error
    if (n_embd % 256 != 0 || !iq_supported(t) || !iq_supported(up_type)) { basalt::log::error("basalt", "iq_dequant_gu_f16: type %d / %d / %lld", t, up_type, (long long) n_embd); std::exit(1); }
    iq_files::load_modules();
    const int64_t per_row = n_embd / 256;
    dequant_gu_kernel<<<dim3((unsigned) (n_ff * per_row), 2), 32, 0, (cudaStream_t) stream>>>(t, up_type, gate, up, per_row,
                                                                                           (__half*) dst, scale);
    check("iq_dequant_gu_f16");
}

void iq_files::load_mmvq() { cuda_launch::load_module<embed_rows_kernel>(); }

}  // namespace basalt::kernels
