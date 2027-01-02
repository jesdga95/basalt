// src/kernels/cuda/iq_mmvq.cu - iq_kernels.hpp's dense products, embedding rows and dequantizers.
#include "iq_kernels_files.hpp"

#include "iq_kernels_dequant.cuh"
#include "iq_kernels_multi.cuh"
#include "iq_kernels_mma.cuh"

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

namespace basalt::kernels {
namespace {

// Opt-in IQ3_S MMA for callers that do not request the 16-column path explicitly.
bool g_mmvq_mma = false;
// the fewest columns that take it
int g_mmvq_mma_min_t = 4;
std::atomic<long> g_mmvq_mma_launches{0};
// The current device's SM count if it runs mmvq_mma_kernel (int8 MMA with device code for it in this build),
// else 0; per device
int mmvq_mma_sms() {
    static std::atomic<int> known[64];   // 0 unknown, -1 no, else the SM count
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return 0; }
    int v = known[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int major = 0, sms = 0;
        cudaFuncAttributes f1{}, f2{};
        const bool q = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                       cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                       cudaFuncGetAttributes(&f1, mmvq_mma_kernel<21, 1, 1>) == cudaSuccess &&
                       cudaFuncGetAttributes(&f2, mmvq_mma_kernel<21, 2, 1>) == cudaSuccess;
        if (!q) (void) cudaGetLastError();
        v = q && major >= 8 && f1.ptxVersion >= 80 && f2.ptxVersion >= 80 && sms > 0
                ? sms : -1;
        known[dev].store(v, std::memory_order_release);
    }
    return v > 0 ? v : 0;
}

// The codebook tables stay in constant memory here (blocks of 128 threads, one per 4 rows): staging their 2-8 KB per block
// cost more than it saved, while the grouped expert kernels gain from it (bitwise the same either way).
template<int TY>
void launch_mmvq(const uint8_t* W, size_t rb, const block_q8_1* X, float* y, int n_in, int n_out, int ncols,
                 cudaStream_t s, bool prefer_mma = false, int ld_y = 0) {
    if constexpr (TY == 12 || TY == 13 || TY == 18 || TY == 21 || TY == 23 || TY == 14 || TY == 17 || TY == 22 ||
                  TY == 8 || TY == 6 || TY == 7 || TY == 20 || TY == 39 || TY == 42 || TY == 16 || TY == 19 ||
                  TY == 29 || TY == 10 || TY == 11 || TY == 40) {
        const int min_cols = prefer_mma ? 2 : std::max(2, g_mmvq_mma_min_t + (n_in > n_out ? 1 : 0));
        if ((prefer_mma || (TY == 21 && g_mmvq_mma)) && !iq_old_kernels() && ncols >= min_cols &&
            ncols <= (prefer_mma ? 16 : kGmCols) && n_in % 512 == 0) {
            if (const int sms = mmvq_mma_sms()) {
                auto launch = [&](auto kernel, int tile) {
                    launch_pdl(kernel, dim3((unsigned) ((n_out + tile - 1) / tile)), dim3(256), 0, s,
                               W, rb, X, y, n_in, n_out, ncols, ld_y);
                };
                if (ncols > kGmCols) {
                    // 9..16 columns: two row tiles (32 rows) when the matrix has a block per SM or more, else the
                    // 16-row tile for narrow outputs (N=256, 67) where a 32-row grid would leave SMs idle.  The wide
                    // tile stages weights with aligned 16-byte cp.async when the rows and output tile allow it.
                    // qk=32 blocks stage 16 blocks per row, so the 32-row tile would exceed the 48 KiB cap: MT=1 only.
                    if constexpr (TY == 8 || TY == 6 || TY == 7 || TY == 20 || TY == 39 || TY == 42 || TY == 40)
                        launch(mmvq_mma_kernel<TY, 1, 2, false>, 16);
                    else if ((n_out + 31) / 32 >= sms) {
                        // FAST_CP16 needs SEG (hence PITCH) a multiple of 16: only the types whose block size
                        // is (TY 12/13/23) or whose PITCH is padded (18/21/17/22) qualify
                        if ((n_out & 31) == 0 && (((size_t) W & 15) == 0) &&
                            ((rb & ((TY == 12 || TY == 13 || TY == 23) ? 15 : 3)) == 0) &&
                            (TY == 12 || TY == 13 || TY == 23 || TY == 18 || TY == 21 || TY == 17 || TY == 22))
                            launch(mmvq_mma_kernel<TY, 2, 2, true>, 32);
                        else launch(mmvq_mma_kernel<TY, 2, 2, false>, 32);
                    } else launch(mmvq_mma_kernel<TY, 1, 2, false>, 16);
                }
                else if constexpr (TY == 21) {
                    if ((n_out + 31) / 32 >= sms) launch(mmvq_mma_kernel<TY, 2, 1>, 32);
                    else launch(mmvq_mma_kernel<TY, 1, 1>, 16);
                } else launch(mmvq_mma_kernel<TY, 1, 1>, 16);
                g_mmvq_mma_launches.fetch_add(1, std::memory_order_relaxed);
                return;
            }
        }
    }
    const dim3 grid((unsigned) ((n_out + 3) / 4)), block(32, 4);
    auto go = [&](auto kernel) { launch_pdl(kernel, grid, block, 0, s, W, rb, X, y, n_in, n_out, ncols, ld_y); };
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

void iq_mmvq(int t, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream,
             bool prefer_mma, int ld_y) {
    const int y_ld = ld_y == 0 ? n_out : ld_y;
    if (y_ld < n_out) {
        basalt::log::error("basalt", "iq_mmvq: ld_y %d < n_out %d", y_ld, n_out);
        std::exit(1);
    }
    iq_files::load_modules();
    const size_t rb = iq_row_bytes(t, n_in);
    cudaStream_t s = (cudaStream_t) stream;
    const auto* W = (const uint8_t*) w;
    const auto* X = (const block_q8_1*) x_q8_1;
    switch (t) {
#define MMVQ_CASE(T) case T: launch_mmvq<T>(W, rb, X, y, n_in, n_out, ncols, s, prefer_mma, y_ld); break;
        MMVQ_FMTS(MMVQ_CASE)
#undef MMVQ_CASE
        default: basalt::log::error("basalt", "iq_mmvq: type %d is not supported", t); std::exit(1);
    }
    check("iq_mmvq");
}

// The 16-column MMA types: launch_mmvq's if-constexpr set (MMVQ_FMTS minus 46, MXFP8's own path).
// Q5_0 (6), Q5_1 (7), Q6_0 (40) and Q2_0 (42) are deliberately excluded: no published GGUF of a
// supported architecture uses them (HF search, Dec 2026), so the aligned entry has no pack to
// validate against. They still run via the generic mmvq_multi_kernel fallback below.
static constexpr bool kMmaType(int t) {
    switch (t) {
        case 16: case 17: case 18: case 19: case 20: case 21: case 22: case 23:  // IQ2_XXS, IQ2_XS, IQ3_XXS, IQ4_NL, Q3_K, IQ3_S, IQ2_S, IQ4_XS
        case 29: case 10: case 11: case 12: case 13: case 14:                     // IQ4_NL, Q4_1, Q5_1, Q4_K, Q5_K, Q6_K
        case 8: case 39:                                                          // Q8_0, MXFP4
            return true;
        default: return false;
    }
}

// Every 16-column MMA type on tiles of at most 16 columns, output [ncols][ld]. False leaves y untouched for the
// generic path. The gate matches launch_mmvq's MMA preconditions exactly (ncols >= 2, K % 512 == 0, N % 32 == 0,
// ld >= N, no old kernels, the device runs the template), so true means the MMA kernel actually ran. Alignment is
// not gated: launch_mmvq picks FAST_CP16 only when the rows allow it and uses the plain tile otherwise.
bool mmvq_mma_aligned(int type, const void* weights, const void* x, float* y, int K, int N, int ncols, int64_t ld,
                     void* stream) {
    if (!kMmaType(type) || ncols < 2 || K <= 0 || K % 512 || N <= 0 || N % 32 || ld < N || ld > INT32_MAX ||
        iq_old_kernels() || !mmvq_mma_sms())
        return false;
    for (int col = 0; col < ncols;) {
        // Keep the last two columns together when a full tile would leave one.
        const int left = ncols - col;
        const int n = left == 17 ? 15 : std::min(left, 16);
        const auto* q = (const block_q8_1*) x + (size_t) col * (K / 32);
        iq_mmvq(type, weights, q, y + (size_t) col * ld, K, N, n, stream, true, (int) ld);
        col += n;
    }
    return true;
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

void iq_set_mmvq_mma(bool on) { g_mmvq_mma = on; g_mmvq_mma_min_t = 1; }   // tests: every column count
long iq_mmvq_mma_launches() { return g_mmvq_mma_launches.load(std::memory_order_relaxed); }

}  // namespace basalt::kernels
