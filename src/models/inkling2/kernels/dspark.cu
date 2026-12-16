// src/models/inkling2/kernels/dspark.cu - the DSpark drafter's own kernels (basalt/models/inkling2/dspark_kernels.hpp).
#include "basalt/models/inkling2/dspark_kernels.hpp"

#include "basalt/kernels/head_proxy.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "../../../kernels/cuda/philox.cuh"
#include "basalt/models/inkling2/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <stdexcept>
#include <string>

// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.

#include "dspark_common.cuh"
#include "dspark_mix.cuh"
#include "dspark_head.cuh"

namespace basalt::models::inkling2 {
namespace {

// ---- the folds, once at load ---------------------------------------------------------------------------------------------

constexpr int kFoldRows = 32;   // head rows of a block
constexpr int kFoldK = 64;      // the width a step stages

// Block b: head rows 32 b .. 32 b + 31 times w; thread t is column t of the rank. Each warp's 32 columns of a row are one
// Q8_0 block of the output.
__device__ __forceinline__ void fold_stage(int b, const uint8_t* __restrict__ head, int64_t n_rows, const uint16_t* __restrict__ w,
                                           uint8_t* __restrict__ fold, float (*hs)[kFoldK]) {
    const int64_t r0 = (int64_t) b * kFoldRows;
    const int t = threadIdx.x;
    float acc[kFoldRows];
#pragma unroll
    for (int r = 0; r < kFoldRows; ++r) acc[r] = 0.f;
    for (int e0 = 0; e0 < kWidth; e0 += kFoldK) {
        for (int idx = t; idx < kFoldRows * kFoldK; idx += kDsRank) {
            const int rr = idx / kFoldK, e = e0 + idx % kFoldK;
            const int64_t row = r0 + rr;
            float val = 0.f;
            if (row < n_rows) {
                const uint8_t* blk = head + row * kQ8Row + (int64_t) (e / 32) * kQ8Block;
                val = __half2float(*reinterpret_cast<const __half*>(blk)) * (float) (int8_t) blk[2 + e % 32];
            }
            hs[rr][idx % kFoldK] = val;
        }
        __syncthreads();
        float wv[kFoldK];
#pragma unroll
        for (int e = 0; e < kFoldK; ++e) wv[e] = bf16f(w[(int64_t) (e0 + e) * kDsRank + t]);
#pragma unroll
        for (int r = 0; r < kFoldRows; ++r) {
            float a = acc[r];
#pragma unroll
            for (int e = 0; e < kFoldK; ++e) a += hs[r][e] * wv[e];
            acc[r] = a;
        }
        __syncthreads();
    }
    const int lane = t & 31, wb = t >> 5;
#pragma unroll
    for (int r = 0; r < kFoldRows; ++r) {
        const int64_t row = r0 + r;
        if (row >= n_rows) break;
        const float x = acc[r];
        const float d = warp_max(fabsf(x)) / 127.f;   // ggml's quantize_row_q8_0_ref
        const float id = d != 0.f ? 1.f / d : 0.f;
        uint8_t* blk = fold + row * (kDsRank / 32 * kQ8Block) + (int64_t) wb * kQ8Block;
        blk[2 + lane] = (uint8_t) (int8_t) roundf(x * id);
        if (lane == 0) *reinterpret_cast<__half*>(blk) = __float2half(d);
    }
}

__global__ void __launch_bounds__(kDsRank) fold_kernel(const uint8_t* __restrict__ head, int64_t n_rows,
                                                       const uint16_t* __restrict__ w, uint8_t* __restrict__ fold) {
    __shared__ float hs[kFoldRows][kFoldK];
    fold_stage((int) blockIdx.x, head, n_rows, w, fold, hs);
}

// A warp per head row: fold_b[row] = head[row] . b.
__global__ void __launch_bounds__(256) fold_b_kernel(const uint8_t* __restrict__ head, int64_t n_rows, const float* __restrict__ b,
                                                     float* __restrict__ out) {
    const int64_t row = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= n_rows) return;
    const uint8_t* r = head + row * kQ8Row;
    float acc = 0.f;
    for (int k = 0; k < kWidth / 32; ++k) {
        const uint8_t* blk = r + (int64_t) k * kQ8Block;
        acc += __half2float(*reinterpret_cast<const __half*>(blk)) * (float) (int8_t) blk[2 + lane] * b[k * 32 + lane];
    }
    acc = warp_sum(acc);
    if (lane == 0) out[row] = acc;
}

__global__ void __launch_bounds__(256) split_rnn_kernel(const uint16_t* __restrict__ w, uint16_t* __restrict__ w_sp,
                                                        uint16_t* __restrict__ w_h, uint16_t* __restrict__ w_f) {
    constexpr int kIn = 2 * kDsRank + 2 * kWidth;
    const int64_t o = blockIdx.x;
    const uint16_t* src = w + o * kIn;
    for (int c = threadIdx.x; c < kIn; c += 256) {
        const uint16_t v = src[c];
        if (c < 2 * kDsRank) w_sp[o * 2 * kDsRank + c] = v;
        else if (c < 2 * kDsRank + kWidth) w_h[o * kWidth + c - 2 * kDsRank] = v;
        else w_f[o * kWidth + c - 2 * kDsRank - kWidth] = v;
    }
}

}  // namespace

void dspark_mix(const float* tap, int64_t tap_stride, int rows, const DsMixArgs& a, float* out, int64_t out_stride,
                const int32_t* pos, float* fr, int fr_cap, int32_t* pos3, void* stream) {
    if (rows <= 0) return;
    mix_kernel<<<dim3((unsigned) rows, kDsMixes), kThreads, 0, (cudaStream_t) stream>>>(tap, tap_stride, a, out, out_stride, pos, fr,
                                                                                         fr_cap, pos3);
    check("mix");
}

void dspark_block_inputs(const uint16_t* embedding, const int32_t* meta, const float* embed_norm, float eps, const float* mask,
                         int block, float* x, int32_t* pos3, int32_t* prev, float* state, const float* fr, int fr_cap, float* fr_out,
                         const uint16_t* w1, uint16_t* w1_row, void* stream) {
    if (block < 3) throw std::runtime_error("inkling2 dspark block inputs: a block of at least three rows");
    block_inputs_kernel<<<(unsigned) block, kThreads, 0, (cudaStream_t) stream>>>(embedding, meta, embed_norm, eps, mask, x, pos3, prev,
                                                                                    state, fr, fr_cap, fr_out, w1, w1_row);
    check("block inputs");
}

void dspark_markov_step(const float* ctx_h, const float* ctx_f, const float* bias, const uint16_t* w_sp, const uint16_t* w1_row,
                        const float* state_in, float* state_out, float* latent, void* stream, void* lat_q8) {
    markov_step_kernel<<<kStepBlocks, kStepWarps * 32, 0, (cudaStream_t) stream>>>(ctx_h, ctx_f, bias, w_sp, w1_row, state_in,
                                                                                    state_out, latent, static_cast<Q81*>(lat_q8));
    check("Markov step");
}

size_t dspark_screen_bytes(int n_in, int64_t n_rows) { return px::bytes(n_rows, n_in); }

void dspark_screen_pack(const void* q8_0, int n_in, int64_t n_rows, void* screen, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    cudaMemsetAsync(screen, 0, px::bytes(n_rows, n_in), s);   // the last tile's rows past n_rows score as zeros
    const int64_t total = px::tiles(n_rows) * 32 * (n_in / 32);
    const unsigned grid = (unsigned) ((total + 127) / 128);
    uint16_t* sc = px::scales(screen, n_rows, n_in);
    if (n_in == kWidth)
        screen_pack_kernel<kWidth><<<grid, 128, 0, s>>>(static_cast<const uint8_t*>(q8_0), n_rows, (uint4*) screen, sc);
    else if (n_in == kDsRank)
        screen_pack_kernel<kDsRank><<<grid, 128, 0, s>>>(static_cast<const uint8_t*>(q8_0), n_rows, (uint4*) screen, sc);
    else
        throw std::runtime_error("inkling2 dspark screen: rows of " + std::to_string(n_in) + " values");
    check("screen pack");
}

int64_t dspark_screen_rows(int64_t n_vocab) { return px::tiles(n_vocab) * 32; }

void dspark_screen_order(const float* by_token, int64_t n_vocab, float* by_row, void* stream) {
    const int64_t n = dspark_screen_rows(n_vocab);
    screen_rows_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(by_token, n_vocab, px::tiles(n_vocab), by_row);
    check("screen order");
}

size_t dspark_head_scratch_bytes(int64_t n_vocab) { return px::scratch_bytes(n_vocab); }

void dspark_head_base(const DsHead& h, const void* hq, int rows, float* approx, void* stream) {
    if (rows < 1 || rows > kDsDrafts) throw std::runtime_error("inkling2 dspark head: 1 to 7 rows");
    launch_pdl(head_base_kernel, dim3((unsigned) px::tiles(h.n_vocab)), dim3(128), 0, (cudaStream_t) stream, (const uint4*) h.head_sc,
               (const uint32_t*) px::scales(const_cast<void*>(h.head_sc), h.n_vocab, kWidth), (const Q81*) hq, rows,
               dspark_screen_rows(h.n_vocab), approx);
    check("head base");
}

void dspark_combine_h(const float* hd_row, const float* latent, const uint16_t* out_w, const float* out_b,
                      void* h_eff_q8, void* stream) {
    combine_h_kernel<<<dim3(kHeadNb, 1), 256, 0, (cudaStream_t) stream>>>(
        hd_row, latent, out_w, out_b, 0, 1, static_cast<Q81*>(h_eff_q8));
    check("combine h");
}

void dspark_combine_h_batch(const float* hd, const float* latent, const uint16_t* out_w, const float* out_b,
                            int step_i, int n_max, int count, void* h_eff_q8, void* stream) {
    if (count <= 0) return;
    combine_h_kernel<<<dim3(kHeadNb, (unsigned) count), 256, 0, (cudaStream_t) stream>>>(
        hd, latent, out_w, out_b, step_i, n_max, static_cast<Q81*>(h_eff_q8));
    check("combine h batch");
}

void dspark_head_pick(const DsHead& h, const void* hq, const void* latq, const float* approx, int i, void* scratch, int32_t* prev,
                      int32_t* ids, float* conf, const uint16_t* w1, uint16_t* w1_row, void* stream,
                      const void* h_eff_q, const DsDrawMeta* draw_meta, int32_t* q_ids, float* q_p) {
    const cudaStream_t s = (cudaStream_t) stream;
    const int tiles = (int) px::tiles(h.n_vocab);
    float2* cand = (float2*) scratch;
    float2* part = cand + (size_t) tiles * px::kPer;
    launch_pdl(head_step_kernel, dim3((unsigned) ((tiles + kTilesPerBlock - 1) / kTilesPerBlock)), dim3(32 * kTilesPerBlock), 0, s,
               (const uint4*) h.fold_sc, (const uint32_t*) px::scales(const_cast<void*>(h.fold_sc), h.n_vocab, kDsRank),
               (const Q81*) latq, approx + (size_t) i * dspark_screen_rows(h.n_vocab), h.fold_bp, h.cap, h.n_vocab, tiles, cand,
               part);
    const Q81* xh_exact = (h_eff_q != nullptr) ? static_cast<const Q81*>(h_eff_q) : ((const Q81*) hq + (size_t) i * kHeadNb);
    const Q81* xl_exact = h.fold ? (const Q81*) latq : nullptr;
    launch_pdl(head_final_kernel, dim3(1), dim3(512), 0, s, h, xh_exact, xl_exact, tiles,
               (const float2*) cand, (const float2*) part, prev, ids, conf, i, w1, w1_row, draw_meta, q_ids, q_p);
    check("head pick");
}

void dspark_head_exact(const DsHead& h, const void* hq, const void* latq, int i, float* logits, void* stream) {
    head_exact_kernel<<<(unsigned) ((h.n_vocab + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
        h, (const Q81*) hq + (size_t) i * kHeadNb, h.fold ? (const Q81*) latq : nullptr, logits);
    check("head exact");
}

void dspark_fold(const void* head_q8_0, int64_t n_rows, const uint16_t* w, const float* b, void* fold_q8_0, float* fold_b,
                 void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    fold_kernel<<<(unsigned) ((n_rows + kFoldRows - 1) / kFoldRows), kDsRank, 0, s>>>(
        static_cast<const uint8_t*>(head_q8_0), n_rows, w, static_cast<uint8_t*>(fold_q8_0));
    check("fold");
    fold_b_kernel<<<(unsigned) ((n_rows + 7) / 8), 256, 0, s>>>(static_cast<const uint8_t*>(head_q8_0), n_rows, b, fold_b);
    check("fold bias");
}

void dspark_split_rnn(const uint16_t* w, uint16_t* w_sp, uint16_t* w_h, uint16_t* w_f, void* stream) {
    split_rnn_kernel<<<kDsRnn, 256, 0, (cudaStream_t) stream>>>(w, w_sp, w_h, w_f);
    check("split");
}

}  // namespace basalt::models::inkling2

#include "dspark_batch.cuh"
