// DeepSeek-V4.1 attention, index side: window ring, KV compressor, two-level sparse indexer.
// Structure and numerics follow build_attention41 of the llama.cpp DeepSeek-V4.1 support (src/models/deepseek41.cpp).
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/models/deepseek41/prefill_index.hpp"
#include "cache_rows.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <mma.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <stdexcept>

namespace basalt::models::deepseek41 {

// ---- host: rotary table ---------------------------------------------------------------------------------------

void rope_freq_table(const RopeParams& p, float* out) {
    const int n_dims = kRopeDim;
    const float theta_scale = powf(p.freq_base, -2.0f / n_dims);
    float low = 0.f, high = (float) (n_dims - 1);
    if (p.ext_factor != 0.f) {
        const auto corr = [&](float n_rot) {
            return n_dims * logf(p.n_ctx_orig / (n_rot * 2 * 3.14159265358979323846f)) / (2 * logf(p.freq_base));
        };
        low = std::max(0.f, floorf(corr(p.beta_fast)));
        high = std::min((float) (n_dims - 1), ceilf(corr(p.beta_slow)));
    }
    for (int i = 0; i < kRopePairs; ++i) {
        const float extrap = powf(theta_scale, (float) i);
        float mix = 0.f;
        if (p.ext_factor != 0.f) {
            const float y = ((float) i - low) / std::max(0.001f, high - low);
            mix = (1.0f - std::min(1.0f, std::max(0.0f, y))) * p.ext_factor;
        }
        out[i] = extrap * (p.freq_scale * (1 - mix) + mix);
    }
}

namespace {

namespace cg = cooperative_groups;

constexpr int kNoRow = -1;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }

// Sum over a block whose size is a multiple of 32 (at most 1024); every thread gets the total. `scratch` >= 32 floats.
__device__ float block_sum(float v, float* scratch) {
    v = warp_sum(v);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; ++i) t += scratch[i];
    return t;
}

// Interleaved rotation of the pair (x0, x1) at pair index `pair`.
__device__ __forceinline__ void rotate_pair(float& x0, float& x1, float pos, float freq) {
    float s, c;
    sincosf(pos * freq, &s, &c);
    const float a = x0 * c - x1 * s;
    const float b = x0 * s + x1 * c;
    x0 = a;
    x1 = b;
}

// ---- gemv -----------------------------------------------------------------------------------------------------

constexpr int kGemvWarps = 4;   // warps per block
constexpr int kGemvAhead = 4;   // weight chunks a lane loads before it sums them

// Stage: output `row` of token `t`, one warp. Lane l sums the 8-wide chunks l, l + 32, ... in order and the warp then
// sums the lanes, so a (row, token) pair has the same sum whichever warp computes it.
__device__ __forceinline__ void gemv_bf16_row(const uint16_t* __restrict__ w, const float* __restrict__ x, int in,
                                              int out, int row, int t, float* __restrict__ y) {
    const int lane = threadIdx.x & 31, n8 = in / 8;
    const uint4* wr = reinterpret_cast<const uint4*>(w + (size_t) row * in);
    const float* xt = x + (size_t) t * in;
    float acc = 0.f;
    for (int c0 = lane; c0 < n8; c0 += 32 * kGemvAhead) {
        uint4 q[kGemvAhead];
        float4 a[kGemvAhead], b[kGemvAhead];
#pragma unroll
        for (int k = 0; k < kGemvAhead; ++k) {
            const int c = c0 + 32 * k;
            if (c < n8) {
                q[k] = wr[c];
                a[k] = *reinterpret_cast<const float4*>(xt + c * 8);
                b[k] = *reinterpret_cast<const float4*>(xt + c * 8 + 4);
            }
        }
#pragma unroll
        for (int k = 0; k < kGemvAhead; ++k) {
            if (c0 + 32 * k >= n8) break;
            const uint32_t u[4] = {q[k].x, q[k].y, q[k].z, q[k].w};
            float wf[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                wf[2 * i] = __uint_as_float(u[i] << 16);
                wf[2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
            }
            acc += wf[0] * a[k].x + wf[1] * a[k].y + wf[2] * a[k].z + wf[3] * a[k].w + wf[4] * b[k].x +
                   wf[5] * b[k].y + wf[6] * b[k].z + wf[7] * b[k].w;
        }
    }
    const float s = warp_sum(acc);
    if (lane == 0) y[(size_t) t * out + row] = s;
}

// A warp per (output row, token): the tokens of a row run on neighbouring warps and share its weight reads in cache.
__global__ void __launch_bounds__(32 * kGemvWarps)
gemv_bf16_kernel(const uint16_t* __restrict__ w, const float* __restrict__ x, int n_tokens, int in, int out,
                 float* __restrict__ y) {
    const int g = blockIdx.x * kGemvWarps + (threadIdx.x >> 5);
    const int row = g / n_tokens;
    if (row >= out) return;
    gemv_bf16_row(w, x, in, out, row, g - row * n_tokens, y);
}

inline cudaStream_t as_stream(void* s) { return static_cast<cudaStream_t>(s); }

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// ---- cache rows -----------------------------------------------------------------------------------------------

// Value c of row r in the cache format: packed (a full warp per group, cache_rows.cuh) or fp16 as it is.
__device__ __forceinline__ void put_win(float o, int c, uint8_t* rows0, size_t r, bool packed) {
    if (packed) rows::put_fp8(o, c, kLatent, rows0 + r * kWinRowBytes);
    else reinterpret_cast<__half*>(rows0)[r * kLatent + c] = __float2half(o);
}
__device__ __forceinline__ void put_comp(float o, int c, uint8_t* rows0, size_t r, bool packed) {
    if (packed) rows::put_fp4(o, c, kLatent, rows0 + r * kCompRowBytes);
    else reinterpret_cast<__half*>(rows0)[r * kLatent + c] = __float2half(o);
}
__device__ __forceinline__ void put_idx(float o, int c, uint8_t* rows0, size_t r, bool packed) {
    if (!packed) {
        reinterpret_cast<__half*>(rows0)[r * kIdxDim + c] = __float2half(o);
        return;
    }
    uint8_t* dst = rows0 + r * kIdxRowBytes;
    rows::put_fp4p(o, c, kIdxDim, dst);
    if (c < kIdxRowBytes - kIdxDim / 2 - kIdxDim / 32) dst[kIdxDim / 2 + kIdxDim / 32 + c] = 0;   // the padding
}

// ---- window ring ----------------------------------------------------------------------------------------------

__device__ __forceinline__ void kv_window_row(const float* __restrict__ raw, const float* __restrict__ norm_w,
                                              int32_t p, float eps, const float* __restrict__ freq,
                                              float* __restrict__ kv_out, uint8_t* __restrict__ ring, bool packed) {
    __shared__ float sh[kLatent];
    __shared__ float red[32];
    const int c = threadIdx.x;
    const float v = raw[c];
    const float ss = block_sum(v * v, red);
    const float r = 1.0f / sqrtf(ss / kLatent + eps);
    const float y = v * r * norm_w[c];
    sh[c] = y;
    __syncthreads();
    float o = y;
    if (c >= kLatent - kRopeDim) {
        const int pair = (c - (kLatent - kRopeDim)) >> 1;
        float x0 = sh[kLatent - kRopeDim + 2 * pair], x1 = sh[kLatent - kRopeDim + 2 * pair + 1];
        rotate_pair(x0, x1, (float) p, freq[pair]);
        o = (c & 1) ? x1 : x0;
    }
    if (kv_out) kv_out[c] = o;
    put_win(o, c, ring, (size_t) (p % kWindowSlots), packed);
}

__global__ void kv_window_kernel(const float* __restrict__ raw, const float* __restrict__ norm_w,
                                 const int32_t* __restrict__ pos, float eps, const float* __restrict__ freq,
                                 float* __restrict__ kv_out, uint8_t* __restrict__ ring, bool packed) {
    const int t = blockIdx.x;
    kv_window_row(raw + (size_t) t * kLatent, norm_w, pos[t], eps, freq,
                  kv_out ? kv_out + (size_t) t * kLatent : nullptr, ring, packed);
}

__global__ void kv_window_batch_kernel(const float* __restrict__ raw, const float* __restrict__ norm_w,
                                       const int32_t* __restrict__ pos, float eps, const float* __restrict__ freq,
                                       KvWindowBatch batch, bool packed) {
    const int t = blockIdx.x;
    kv_window_row(raw + (size_t) t * kLatent, norm_w, pos[t], eps, freq, nullptr, batch.ring[batch.row_seg[t]], packed);
}

// ---- compressor -----------------------------------------------------------------------------------------------

// One block, 512 threads (a channel each); tokens run in order so a group closed inside the call sees the rows of
// the call and of earlier calls alike.
__global__ void compress_kernel(const float* __restrict__ ckv, const float* __restrict__ csc,
                                const int32_t* __restrict__ pos, int n_tokens, int ratio, float eps,
                                const float* __restrict__ norm_w, const float* __restrict__ freq,
                                float* __restrict__ state_kv, float* __restrict__ state_score,
                                uint8_t* __restrict__ comp_kv, float* __restrict__ comp_pre,
                                int32_t* __restrict__ row_of, bool packed) {
    __shared__ float sh[kLatent];
    __shared__ float red[32];
    const int c = threadIdx.x;
    float kv[2], sc[2];
    kv[0] = state_kv[c];
    sc[0] = state_score[c];
    kv[1] = ratio > 1 ? state_kv[kLatent + c] : 0.f;
    sc[1] = ratio > 1 ? state_score[kLatent + c] : 0.f;
    for (int t = 0; t < n_tokens; ++t) {
        const int p = pos[t];
        const int slot = p % ratio;
        const float nkv = ckv[(size_t) t * kLatent + c];
        const float nsc = csc ? csc[(size_t) t * kLatent + c] : 0.f;
        if (slot == 0) { kv[0] = nkv; sc[0] = nsc; } else { kv[1] = nkv; sc[1] = nsc; }
        const bool close = (p + 1) % ratio == 0;
        if (c == 0) row_of[t] = close ? p / ratio : kNoRow;
        if (!close) continue;
        float m = sc[0];
        if (ratio > 1) m = fmaxf(m, sc[1]);
        float den = 0.f, num = 0.f;
        for (int j = 0; j < ratio; ++j) {
            const float e = expf(sc[j] - m);
            den += e;
            num += kv[j] * e;
        }
        const float comp = num / den;
        const float ss = block_sum(comp * comp, red);
        const float y = comp * (1.0f / sqrtf(ss / kLatent + eps)) * norm_w[c];
        comp_pre[(size_t) t * kLatent + c] = y;
        sh[c] = y;
        __syncthreads();
        float o = y;
        if (c >= kLatent - kRopeDim) {
            const int pr = (c - (kLatent - kRopeDim)) >> 1;
            float x0 = sh[kLatent - kRopeDim + 2 * pr], x1 = sh[kLatent - kRopeDim + 2 * pr + 1];
            rotate_pair(x0, x1, (float) (p + 1 - ratio), freq[pr]);
            o = (c & 1) ? x1 : x0;
        }
        put_comp(o, c, comp_kv, (size_t) (p / ratio), packed);
        __syncthreads();
    }
    state_kv[c] = kv[0];
    state_score[c] = sc[0];
    if (ratio > 1) {
        state_kv[kLatent + c] = kv[1];
        state_score[kLatent + c] = sc[1];
    }
}

constexpr int kKeyBlocks = 8;                     // a cluster per token
constexpr int kKeyRows = kIdxDim / kKeyBlocks;     // rows of the key per block, a warp each

// Stage: row `o` of the key's projection, one warp; lane l sums the inputs l, l + 32, ... in order.
__device__ __forceinline__ float index_key_row(const uint16_t* __restrict__ w, const float* x, int o) {
    const int lane = threadIdx.x & 31;
    uint16_t q[kLatent / 32];
#pragma unroll
    for (int k = 0; k < kLatent / 32; ++k) q[k] = w[(size_t) o * kLatent + lane + 32 * k];
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < kLatent / 32; ++k) acc += bf16_to_f32(q[k]) * x[lane + 32 * k];
    return warp_sum(acc);
}

// Index key of a closed group: rms_norm(w_idx_k . comp) * norm_w, rotated at the group's first position. A cluster
// of kKeyBlocks blocks per token splits the projection's rows; block 0 gathers them and finishes the key.
__global__ void __cluster_dims__(kKeyBlocks, 1, 1) __launch_bounds__(32 * kKeyRows)
index_key_kernel(const float* __restrict__ comp_pre, const int32_t* __restrict__ row_of,
                 const int32_t* __restrict__ pos, int ratio, float eps,
                 const uint16_t* __restrict__ w, const float* __restrict__ norm_w,
                 const float* __restrict__ freq, uint8_t* __restrict__ comp_ik, bool packed) {
    const int t = blockIdx.y;
    const int row = row_of[t];
    if (row < 0) return;   // the whole cluster: it is one token's
    cg::cluster_group cl = cg::this_cluster();
    const int rank = (int) cl.block_rank();
    __shared__ float x[kLatent];
    __shared__ float part[kKeyRows];
    __shared__ float y[kIdxDim];
    __shared__ float red[32];
    for (int i = threadIdx.x; i < kLatent; i += blockDim.x) x[i] = comp_pre[(size_t) t * kLatent + i];
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const float p = index_key_row(w, x, rank * kKeyRows + warp);
    if ((threadIdx.x & 31) == 0) part[warp] = p;
    cl.sync();
    if (rank == 0 && threadIdx.x < kIdxDim) y[threadIdx.x] = cl.map_shared_rank(part, threadIdx.x / kKeyRows)[threadIdx.x % kKeyRows];
    cl.sync();   // the other blocks' rows are read: they may go
    if (rank != 0) return;
    const float v = threadIdx.x < kIdxDim ? y[threadIdx.x] : 0.f;
    const float ss = block_sum(v * v, red);   // the threads past the key add zeros
    const float r = 1.0f / sqrtf(ss / kIdxDim + eps);
    if (threadIdx.x < kIdxDim) y[threadIdx.x] = v * r * norm_w[threadIdx.x];
    __syncthreads();
    if (threadIdx.x < kIdxDim) {
        const int c = threadIdx.x;
        float o = y[c];
        if (c >= kIdxDim - kRopeDim) {
            const int p = (c - (kIdxDim - kRopeDim)) >> 1;
            float x0 = y[kIdxDim - kRopeDim + 2 * p], x1 = y[kIdxDim - kRopeDim + 2 * p + 1];
            rotate_pair(x0, x1, (float) (pos[t] + 1 - ratio), freq[p]);
            o = (c & 1) ? x1 : x0;
        }
        put_idx(o, c, comp_ik, (size_t) row, packed);
    }
}

// ---- indexer --------------------------------------------------------------------------------------------------

// Rotates the last kRopeDim dims of every query head, then (`round`) rounds the head as an index key, in place.
// Block (token, head), a thread per dim.
__global__ void idx_rope_round_kernel(float* __restrict__ iq, const int32_t* __restrict__ pos, const float* __restrict__ freq,
                                      bool round) {
    const int t = blockIdx.x, c = threadIdx.x;
    float* v = iq + ((size_t) t * kIdxHeads + blockIdx.y) * kIdxDim;
    float o = v[c];
    const float other = __shfl_xor_sync(0xffffffffu, o, 1);
    if (c >= kIdxDim - kRopeDim) {
        float x0 = (c & 1) ? other : o, x1 = (c & 1) ? o : other;
        rotate_pair(x0, x1, (float) pos[t], freq[(c - (kIdxDim - kRopeDim)) >> 1]);
        o = (c & 1) ? x1 : x0;
    }
    v[c] = round ? rows::round_fp4p(o) : o;
}

// Rows any token of the call can see: positions ascend, so the last token sees the most. `cap` bounds the buffers.
__device__ __forceinline__ int eff_rows(const int32_t* pos, int n_tokens, int ratio, int cap) {
    return min(cap, (pos[n_tokens - 1] + 1) / ratio);
}

// score[t][j] over j < n_comp for CacheFormat::Fp16 (only rows visible to a token of the call are written);
// -inf where the row is not visible to the token or its block is not a candidate.
__global__ void idx_score_kernel(const float* __restrict__ iq, const float* __restrict__ iw,
                                 const int32_t* __restrict__ pos, const uint8_t* __restrict__ ik, int n_comp,
                                 int ratio, int block_size, const uint8_t* __restrict__ blk_ok, int blk_ld,
                                 float w_scale, float* __restrict__ scores) {
    __shared__ __align__(16) float q[kIdxHeads * kIdxDim];
    __shared__ float w[kIdxHeads];
    const int t = blockIdx.y;
    const int n_eff = eff_rows(pos, gridDim.y, ratio, n_comp);
    if (blockIdx.x * blockDim.x >= n_eff) return;
    for (int i = threadIdx.x; i < kIdxHeads * kIdxDim; i += blockDim.x) q[i] = iq[(size_t) t * kIdxHeads * kIdxDim + i];
    if (threadIdx.x < kIdxHeads) w[threadIdx.x] = iw[t * kIdxHeads + threadIdx.x];
    __syncthreads();
    // the grid is capped, so a block walks the row groups gridDim.x apart
    for (int base = blockIdx.x * blockDim.x; base < n_eff; base += gridDim.x * blockDim.x) {
        const int j = base + threadIdx.x;
        if (j >= n_eff) continue;
        const int nv = (pos[t] + 1) / ratio;
        float* out = scores + (size_t) t * n_comp + j;
        if (j >= nv || (blk_ok && !blk_ok[(size_t) t * blk_ld + j / block_size])) {
            *out = -INFINITY;
            continue;
        }
        float acc[kIdxHeads];
    #pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) acc[h] = 0.f;
        const uint8_t* row = ik + (size_t) j * (kIdxDim * 2);
        for (int c = 0; c < kIdxDim / 8; ++c) {
            float k[8];
            const uint4 u = reinterpret_cast<const uint4*>(row)[c];
            const __half2* hp = reinterpret_cast<const __half2*>(&u);
    #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __half22float2(hp[i]);
                k[2 * i] = f.x;
                k[2 * i + 1] = f.y;
            }
    #pragma unroll
            for (int h = 0; h < kIdxHeads; ++h) {
                const float4 a = *reinterpret_cast<const float4*>(&q[h * kIdxDim + c * 8]);
                const float4 b = *reinterpret_cast<const float4*>(&q[h * kIdxDim + c * 8 + 4]);
                acc[h] += k[0] * a.x + k[1] * a.y + k[2] * a.z + k[3] * a.w + k[4] * b.x + k[5] * b.y + k[6] * b.z +
                          k[7] * b.w;
            }
        }
        float s = 0.f;
    #pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) s += fmaxf(acc[h], 0.f) * (w[h] * w_scale);
        *out = s;
    }
}

// Block-scaled MXFP4 tensor-core indexer scoring for CacheFormat::Fp8: queries (already rounded to E2M1 with
// power-of-two UE8M0 scales per 32 by idx_rope_round_kernel) are packed once per warp directly into MMA operand
// registers, and the 80-byte FP4p key rows (64 B E2M1 codes + 4 B UE8M0 scales + 12 B pad) stream via 2-stage
// cp.async.cg into conflict-free smem (stride 20 u32) for two m16n8k64.ue8m0 MMAs per 8-key tile.
constexpr int kTcTok = 8, kTcRows = 64, kTcScoreBlocks = 128;
constexpr int kIdxRowWords = kIdxRowBytes / 4;   // 20 u32: [0..15] E2M1 codes, [16] UE8M0 scales, [17..19] pad
constexpr int kIdxRowChunks = kIdxRowBytes / 16; // 5 x 16 B aligned chunks per key row
constexpr int kBsStages = 2;
static_assert(kIdxRowBytes == 80 && kIdxRowBytes % 16 == 0, "index key row is 80 B (5 x 16 B)");
static_assert(kIdxDim == 128, "MXFP4 indexer assumes kIdxDim == 128 (two m16n8k64 steps)");

template <int kTok>
constexpr size_t tc_smem_bytes() {
    return (size_t) kBsStages * kTcRows * kIdxRowBytes + (size_t) kTok * kTcRows * sizeof(float);
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return (uint32_t) __cvta_generic_to_shared(p);
}

__device__ __forceinline__ void cp_async16_z(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(bytes) : "memory");
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

// c += A (16 heads x 64 dims, E2M1 + UE8M0 scale per 32) * B (64 dims x 8 keys, same format).
// sfa / sfb carry the step's two UE8M0 scale bytes in bits [15:0].
__device__ __forceinline__ void mma16864_mxfp4(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1,
                                               uint32_t sfa, uint32_t sfb) {
    constexpr uint16_t kId = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(sfa), "h"(kId), "h"(kId), "r"(sfb), "h"(kId), "h"(kId));
}

// Pack 8 scaled floats into 8 consecutive E2M1 nibbles (even index in the low nibble, matching cache_rows.cuh).
__device__ __forceinline__ uint32_t pack_e2m1x8(float4 f0, float4 f1, float inv_s) {
    uint32_t out;
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n"
        "}\n"
        : "=r"(out)
        : "f"(f0.x * inv_s), "f"(f0.y * inv_s), "f"(f0.z * inv_s), "f"(f0.w * inv_s),
          "f"(f1.x * inv_s), "f"(f1.y * inv_s), "f"(f1.z * inv_s), "f"(f1.w * inv_s));
    return out;
}

// Pack one 32-dim group of a pre-rounded query head across the 4 consecutive lanes `tig = 0..3` of `group = lane >> 2`.
// Returns this lane's 8 E2M1 nibbles and sets `sb` to the group's UE8M0 scale byte (identical across tig 0..3).
__device__ __forceinline__ uint32_t pack_q_group32(const float* q_g32, int tig, uint32_t& sb) {
    const float4 f0 = *reinterpret_cast<const float4*>(q_g32 + tig * 8);
    const float4 f1 = *reinterpret_cast<const float4*>(q_g32 + tig * 8 + 4);
    float a = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
    a = fmaxf(a, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
    const float s = rows::pow2_ceil(fmaxf(a, 6.0f * 1.1754943508222875e-38f) * (1.0f / 6.0f));
    sb = (__float_as_uint(s) >> 23) & 0xffu;
    const float inv_s = sb < 254u ? __uint_as_float((254u - sb) << 23) : 0.f;
    return pack_e2m1x8(f0, f1, inv_s);
}

// Load a warp's 16 query heads [half * 16 .. half * 16 + 15] of `tok_idx` directly into m16n8k64 operand registers.
// `valid` must be warp-uniform.
__device__ __forceinline__ void load_q_mxfp4(const float* iq, int tok_idx, int half, bool valid,
                                             uint32_t a0[4], uint32_t a1[4], uint32_t& sfa0, uint32_t& sfa1) {
    if (!valid) {
        a0[0] = a0[1] = a0[2] = a0[3] = 0u;
        a1[0] = a1[1] = a1[2] = a1[3] = 0u;
        sfa0 = 0x7f7fu;
        sfa1 = 0x7f7fu;
        return;
    }
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const float* q_lo = iq + ((size_t) tok_idx * kIdxHeads + half * 16 + group) * kIdxDim;
    const float* q_hi = q_lo + 8 * kIdxDim;
    uint32_t sb_lo[4], sb_hi[4];
    a0[0] = pack_q_group32(q_lo + 0,  tig, sb_lo[0]);
    a0[1] = pack_q_group32(q_hi + 0,  tig, sb_hi[0]);
    a0[2] = pack_q_group32(q_lo + 32, tig, sb_lo[1]);
    a0[3] = pack_q_group32(q_hi + 32, tig, sb_hi[1]);
    a1[0] = pack_q_group32(q_lo + 64, tig, sb_lo[2]);
    a1[1] = pack_q_group32(q_hi + 64, tig, sb_hi[2]);
    a1[2] = pack_q_group32(q_lo + 96, tig, sb_lo[3]);
    a1[3] = pack_q_group32(q_hi + 96, tig, sb_hi[3]);
    // SFALayout: (lane & 1) == 0 holds row `group`; (lane & 1) == 1 holds row `group + 8`.
    const bool hi = (lane & 1) != 0;
    sfa0 = (hi ? sb_hi[0] : sb_lo[0]) | ((hi ? sb_hi[1] : sb_lo[1]) << 8);
    sfa1 = (hi ? sb_hi[2] : sb_lo[2]) | ((hi ? sb_hi[3] : sb_lo[3]) << 8);
}

template <int kTok>
__global__ void __launch_bounds__(kTok * 64, kTok == 2 ? 6 : kTok == 4 ? 4 : 2)
idx_score_tc_kernel(const float* __restrict__ iq, const float* __restrict__ iw,
                    const int32_t* __restrict__ pos, int n_tokens,
                    const uint8_t* __restrict__ ik, int n_comp, int ratio,
                    float w_scale, float* __restrict__ scores) {
    constexpr int kThreads = kTok * 64;
    extern __shared__ __align__(128) unsigned char tc_smem[];
    uint32_t* Bs = reinterpret_cast<uint32_t*>(tc_smem);
    float* part = reinterpret_cast<float*>(Bs + (size_t) kBsStages * kTcRows * kIdxRowWords);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int tok = warp >> 1;
    const int half = warp & 1;

    const int t0 = blockIdx.y * kTok;
    const int nt = min(kTok, n_tokens - t0);
    const int n_eff = eff_rows(pos, n_tokens, ratio, n_comp);
    if (blockIdx.x * kTcRows >= n_eff) return;

    uint32_t a0[4], a1[4], sfa0, sfa1;
    load_q_mxfp4(iq, t0 + tok, half, tok < nt, a0, a1, sfa0, sfa1);
    const float w0 = tok < nt ? (iw[(t0 + tok) * kIdxHeads + half * 16 + group] * w_scale) : 0.f;
    const float w1 = tok < nt ? (iw[(t0 + tok) * kIdxHeads + half * 16 + group + 8] * w_scale) : 0.f;
    const int nv_tok = (tok < nt) ? ((pos[t0 + tok] + 1) / ratio) : 0;

    auto load_b = [&](int stage_idx, int tile_base) {
        constexpr int kLoadIters = (kTcRows * kIdxRowChunks + kThreads - 1) / kThreads;
        uint8_t* dst = reinterpret_cast<uint8_t*>(Bs + stage_idx * (kTcRows * kIdxRowWords));
#pragma unroll
        for (int u = 0; u < kLoadIters; ++u) {
            const int i = tid + u * kThreads;
            if (i < kTcRows * kIdxRowChunks) {
                const int r = i / kIdxRowChunks;
                const int c = i - r * kIdxRowChunks;
                const int j = tile_base + r;
                const bool ok = j < n_eff;
                cp_async16_z(dst + r * kIdxRowBytes + c * 16,
                             ik + (size_t) (ok ? j : 0) * kIdxRowBytes + c * 16,
                             ok ? 16 : 0);
            }
        }
    };

    const int tile_stride = gridDim.x * kTcRows;
    load_b(0, blockIdx.x * kTcRows);
    cp_commit();
    int stage = 0;

    for (int base = blockIdx.x * kTcRows; base < n_eff; base += tile_stride) {
        const int cur = stage;
        const int nxt = stage ^ 1;
        const int next_base = base + tile_stride;
        if (next_base < n_eff) load_b(nxt, next_base);
        cp_commit();
        cp_wait<1>();
        __syncthreads();

        float s_even[8], s_odd[8];
        if (tok < nt) {
            float acc[8][4];
#pragma unroll
            for (int n = 0; n < 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;

            const uint32_t* Bcur = Bs + cur * (kTcRows * kIdxRowWords);
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const uint32_t* br = Bcur + (n * 8 + group) * kIdxRowWords;
                const uint32_t sfb = br[16];
                const uint32_t b0 = br[tig];
                const uint32_t b1 = br[4 + tig];
                mma16864_mxfp4(acc[n], a0, b0, b1, sfa0, sfb & 0xffffu);
                const uint32_t b2 = br[8 + tig];
                const uint32_t b3 = br[12 + tig];
                mma16864_mxfp4(acc[n], a1, b2, b3, sfa1, sfb >> 16);
            }

            // In-register ReLU * w_scaled reduction across the 16 heads owned by this warp.
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                float se = fmaxf(acc[n][0], 0.f) * w0 + fmaxf(acc[n][2], 0.f) * w1;
                float so = fmaxf(acc[n][1], 0.f) * w0 + fmaxf(acc[n][3], 0.f) * w1;
                se += __shfl_xor_sync(0xffffffffu, se, 16);
                so += __shfl_xor_sync(0xffffffffu, so, 16);
                se += __shfl_xor_sync(0xffffffffu, se, 8);
                so += __shfl_xor_sync(0xffffffffu, so, 8);
                se += __shfl_xor_sync(0xffffffffu, se, 4);
                so += __shfl_xor_sync(0xffffffffu, so, 4);
                s_even[n] = se;
                s_odd[n] = so;
            }
            if (half == 0 && lane < 4) {
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    part[tok * kTcRows + n * 8 + lane * 2] = s_even[n];
                    part[tok * kTcRows + n * 8 + lane * 2 + 1] = s_odd[n];
                }
            }
        }
        __syncthreads();
        if (half == 1 && tok < nt && lane < 4) {
            float* out_row = scores + (size_t) (t0 + tok) * n_comp;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int jj0 = n * 8 + lane * 2;
                const int j0 = base + jj0;
                if (j0 < n_eff) out_row[j0] = j0 < nv_tok ? (part[tok * kTcRows + jj0] + s_even[n]) : -INFINITY;
                const int j1 = j0 + 1;
                if (j1 < n_eff) out_row[j1] = j1 < nv_tok ? (part[tok * kTcRows + jj0 + 1] + s_odd[n]) : -INFINITY;
            }
        }
        stage ^= 1;
    }
    cp_wait<0>();
}

// Level-2 (or single-token full when cand_ids == nullptr) tensor-core scorer: scores token blockIdx.y's visible or
// candidate rows into scores[t * n_comp + 0..n_cand), bitwise identical to idx_score_tc_kernel.
constexpr int kL2Threads = 128;  // 4 warps: 2 head-halves x 2 N-halves of 32 keys
constexpr int kL2Blocks = 64;
constexpr size_t kL2Smem = (size_t) kBsStages * kTcRows * kIdxRowBytes + (size_t) kTcRows * sizeof(float);

__global__ void __launch_bounds__(kL2Threads, 6) idx_score_l2_tc_kernel(
    const float* __restrict__ iq, const float* __restrict__ iw, const int32_t* __restrict__ pos,
    const uint8_t* __restrict__ ik, int n_comp, int ratio, int block_size,
    const int32_t* __restrict__ cand_ids, const int32_t* __restrict__ cand_n, float w_scale,
    float* __restrict__ scores) {
    extern __shared__ __align__(128) unsigned char l2_smem[];
    uint32_t* Bs = reinterpret_cast<uint32_t*>(l2_smem);
    float* part = reinterpret_cast<float*>(Bs + (size_t) kBsStages * kTcRows * kIdxRowWords);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int half = warp & 1;
    const int n_half = warp >> 1;  // 0: keys 0..31, 1: keys 32..63
    const int t = blockIdx.y;

    const int nv = min(n_comp, (pos[t] + 1) / ratio);
    const int n_blk = (n_comp + block_size - 1) / block_size;
    const int cn = cand_ids ? cand_n[t] : n_blk;
    const bool all_blks = !cand_ids || cn >= n_blk;
    const int n_cand = all_blks ? nv : (cn * block_size);
    if (blockIdx.x * kTcRows >= n_cand) return;

    const int32_t* cids = cand_ids ? cand_ids + (size_t) t * kMaxCandBlocks : nullptr;
    uint32_t a0[4], a1[4], sfa0, sfa1;
    load_q_mxfp4(iq, t, half, true, a0, a1, sfa0, sfa1);
    const float w0 = iw[t * kIdxHeads + half * 16 + group] * w_scale;
    const float w1 = iw[t * kIdxHeads + half * 16 + group + 8] * w_scale;

    float* out_row = scores + (size_t) t * n_comp;

    auto load_b = [&](int stage_idx, int tile_base) {
        constexpr int kLoadIters = (kTcRows * kIdxRowChunks + kL2Threads - 1) / kL2Threads;
        uint8_t* dst = reinterpret_cast<uint8_t*>(Bs + stage_idx * (kTcRows * kIdxRowWords));
#pragma unroll
        for (int u = 0; u < kLoadIters; ++u) {
            const int i = tid + u * kL2Threads;
            if (i < kTcRows * kIdxRowChunks) {
                const int r = i / kIdxRowChunks;
                const int c = i - r * kIdxRowChunks;
                const int ci = tile_base + r;
                int j = -1;
                if (ci < n_cand) j = all_blks ? ci : (cids[ci / block_size] * block_size + (ci % block_size));
                const bool ok = (j >= 0 && j < nv);
                cp_async16_z(dst + r * kIdxRowBytes + c * 16,
                             ik + (size_t) (ok ? j : 0) * kIdxRowBytes + c * 16,
                             ok ? 16 : 0);
            }
        }
    };

    const int tile_stride = gridDim.x * kTcRows;
    load_b(0, blockIdx.x * kTcRows);
    cp_commit();
    int stage = 0;

    for (int base = blockIdx.x * kTcRows; base < n_cand; base += tile_stride) {
        const int cur = stage;
        const int nxt = stage ^ 1;
        const int next_base = base + tile_stride;
        if (next_base < n_cand) load_b(nxt, next_base);
        cp_commit();
        cp_wait<1>();
        __syncthreads();

        float acc[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;

        const int n_base = n_half * 32;
        const uint32_t* Bcur = Bs + cur * (kTcRows * kIdxRowWords);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const uint32_t* br = Bcur + (n_base + n * 8 + group) * kIdxRowWords;
            const uint32_t sfb = br[16];
            const uint32_t b0 = br[tig];
            const uint32_t b1 = br[4 + tig];
            mma16864_mxfp4(acc[n], a0, b0, b1, sfa0, sfb & 0xffffu);
            const uint32_t b2 = br[8 + tig];
            const uint32_t b3 = br[12 + tig];
            mma16864_mxfp4(acc[n], a1, b2, b3, sfa1, sfb >> 16);
        }

        float s_even[4], s_odd[4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            float se = fmaxf(acc[n][0], 0.f) * w0 + fmaxf(acc[n][2], 0.f) * w1;
            float so = fmaxf(acc[n][1], 0.f) * w0 + fmaxf(acc[n][3], 0.f) * w1;
            se += __shfl_xor_sync(0xffffffffu, se, 16);
            so += __shfl_xor_sync(0xffffffffu, so, 16);
            se += __shfl_xor_sync(0xffffffffu, se, 8);
            so += __shfl_xor_sync(0xffffffffu, so, 8);
            se += __shfl_xor_sync(0xffffffffu, se, 4);
            so += __shfl_xor_sync(0xffffffffu, so, 4);
            s_even[n] = se;
            s_odd[n] = so;
        }
        if (half == 0 && lane < 4) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                part[n_base + n * 8 + lane * 2] = s_even[n];
                part[n_base + n * 8 + lane * 2 + 1] = s_odd[n];
            }
        }
        __syncthreads();
        if (half == 1 && lane < 4) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int jj0 = n_base + n * 8 + lane * 2;
                const int ci0 = base + jj0;
                if (ci0 < n_cand) {
                    const int j0 = all_blks ? ci0 : (cids[ci0 / block_size] * block_size + (ci0 % block_size));
                    out_row[ci0] = (j0 >= 0 && j0 < nv) ? (part[jj0] + s_even[n]) : -INFINITY;
                }
                const int ci1 = ci0 + 1;
                if (ci1 < n_cand) {
                    const int j1 = all_blks ? ci1 : (cids[ci1 / block_size] * block_size + (ci1 % block_size));
                    out_row[ci1] = (j1 >= 0 && j1 < nv) ? (part[jj0 + 1] + s_odd[n]) : -INFINITY;
                }
            }
        }
        stage ^= 1;
    }
    cp_wait<0>();
}

// Best score per block, plus 1e30 on the block holding the newest visible row.
__global__ void block_max_kernel(const float* __restrict__ scores, const int32_t* __restrict__ pos, int n_comp,
                                 int ratio, int block_size, float* __restrict__ bscore) {
    const int t = blockIdx.y;
    const int n_blk = (n_comp + block_size - 1) / block_size;
    const int n_eff = eff_rows(pos, gridDim.y, ratio, n_comp);
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= (n_eff + block_size - 1) / block_size) return;
    float m = -INFINITY;
    for (int j = b * block_size; j < min(n_eff, (b + 1) * block_size); ++j) m = fmaxf(m, scores[(size_t) t * n_comp + j]);
    const int nv = (pos[t] + 1) / ratio;
    if (nv > 0 && (nv - 1) / block_size == b) m += 1e30f;
    bscore[(size_t) t * n_blk + b] = m;
}

__global__ void mark_blocks_kernel(const int32_t* __restrict__ cand, const int32_t* __restrict__ cand_n, int n_blk,
                                   const int32_t* __restrict__ pos, int n_comp, int ratio, int block_size,
                                   uint8_t* __restrict__ ok) {
    const int t = blockIdx.x;
    const int n_eff = (eff_rows(pos, gridDim.x, ratio, n_comp) + block_size - 1) / block_size;
    for (int i = threadIdx.x; i < n_eff; i += blockDim.x) ok[(size_t) t * n_blk + i] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < cand_n[t]; i += blockDim.x) {
        const int b = cand[(size_t) t * kMaxCandBlocks + i];
        if (b >= 0 && b < n_eff) ok[(size_t) t * n_blk + b] = 1;
    }
}

// ---- top-k ----------------------------------------------------------------------------------------------------

constexpr int kScoreBlocks = 1360;   // score blocks per token; each walks the row groups beyond the grid
constexpr int kTopkThreads = 1024;
constexpr int kTopkMax = 2048;

__device__ __forceinline__ uint32_t order_key(float f) {
    if (f == 0.f) f = 0.f;  // -0 and +0 tie
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Exclusive scan of a 0/1 flag over the block; `total` is the block sum. wsum >= 32 ints.
__device__ int block_scan(int flag, int& total, int* wsum) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const uint32_t b = __ballot_sync(0xffffffffu, flag);
    const int rank = __popc(b & ((1u << lane) - 1u));
    __syncthreads();
    if (lane == 0) wsum[warp] = __popc(b);
    __syncthreads();
    int base = 0, tot = 0;
    for (int i = 0; i < nw; ++i) {
        if (i < warp) base += wsum[i];
        tot += wsum[i];
    }
    total = tot;
    return base + rank;
}

// Stage: one token's top-k from one block over its first n scores s[0..n). Keeps the K highest finite scores (ties to
// the lower index), sorted by index ascending, and pads out[0..out_ld) with -1; *out_n gets the count. A score of
// -inf is never kept. Uses 2-pass coalesced float4 scans with 11-bit (2048-bin) histogram + smem compaction.
__device__ void topk_block_impl(const float* __restrict__ s, int n, int K, int32_t* __restrict__ out, int out_ld,
                                int32_t* __restrict__ out_n, const int32_t* __restrict__ cids = nullptr,
                                int block_size = 1) {
    constexpr int kHistBins = 2048;  // top 11 bits of order_key (shift 21)
    __shared__ uint32_t hist[kHistBins];
    __shared__ int ids[kTopkMax];
    __shared__ uint32_t eq_keys[kTopkMax];
    __shared__ int eq_ids[kTopkMax];
    __shared__ int wsum[32];
    __shared__ uint32_t s_prefix;
    __shared__ int s_nvalid, s_thr_bin, s_need, s_gt_cnt, s_eq_cnt, s_base;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    for (int i = tid; i < kHistBins; i += kTopkThreads) hist[i] = 0;
    __syncthreads();

    const int misalign = (int) ((((uintptr_t) s) >> 2) & 3u);
    const int head = min(n, (4 - misalign) & 3);
    const int n4 = (n - head) >> 2;
    const int tail_start = head + (n4 << 2);
    const float4* __restrict__ s4 = reinterpret_cast<const float4*>(s + head);

    auto hist_add_warp = [&](bool valid, uint32_t bin) {
        const uint32_t key = valid ? bin : 0xffffffffu;
        const uint32_t m = __match_any_sync(0xffffffffu, key);
        if (valid && lane == (__ffs(m) - 1)) atomicAdd(&hist[bin], (uint32_t) __popc(m));
    };

    // Pass 1: coalesced float4 scan -> count valid rows + 11-bit coarse histogram.
    int local_valid = 0;
    if (tid < head) {
        const float v = s[tid];
        if (v > -INFINITY) {
            ++local_valid;
            atomicAdd(&hist[order_key(v) >> 21], 1u);
        }
    }
    for (int base = 0; base < n4; base += kTopkThreads) {
        const int i4 = base + tid;
        const bool in_b = i4 < n4;
        float4 fv = in_b ? s4[i4] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        const float vals[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const bool ok = in_b && (vals[q] > -INFINITY);
            if (ok) ++local_valid;
            hist_add_warp(ok, ok ? (order_key(vals[q]) >> 21) : 0u);
        }
    }
    if (tid < (n - tail_start)) {
        const float v = s[tail_start + tid];
        if (v > -INFINITY) {
            ++local_valid;
            atomicAdd(&hist[order_key(v) >> 21], 1u);
        }
    }

    // Block-sum local_valid -> s_nvalid.
    int lv = local_valid;
#pragma unroll
    for (int o = 16; o; o >>= 1) lv += __shfl_xor_sync(0xffffffffu, lv, o);
    if (lane == 0) wsum[warp] = lv;
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
        for (int w = 0; w < 32; ++w) tot += wsum[w];
        s_nvalid = tot;
        s_gt_cnt = 0;
        s_eq_cnt = 0;
        s_base = 0;
        s_thr_bin = 0;
        s_need = K;
    }
    __syncthreads();

    const int nvalid = s_nvalid;
    const bool all = nvalid <= K;
    if (!all) {
        // Parallel reverse suffix scan over 2048 bins (2 bins/thread).
        const int b0 = tid * 2, b1 = b0 + 1;
        const int c0 = (int) hist[b0], c1 = (int) hist[b1];
        int pair_above = c0 + c1;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_down_sync(0xffffffffu, pair_above, o);
            if (lane + o < 32) pair_above += y;
        }
        if (lane == 0) wsum[warp] = pair_above;
        __syncthreads();
        int hi_warps = 0;
#pragma unroll
        for (int w = 0; w < 32; ++w) {
            if (w > warp) hi_warps += wsum[w];
        }
        const int above_b0 = pair_above + hi_warps;
        const int above_b1 = above_b0 - c0;
        const int strict_b1 = above_b1 - c1;
        if (above_b1 >= K && strict_b1 < K) {
            s_thr_bin = b1;
            s_need = K - strict_b1;
        } else if (above_b0 >= K && above_b1 < K) {
            s_thr_bin = b0;
            s_need = K - above_b1;
        }
        __syncthreads();
    }

    const uint32_t thr_bin = (uint32_t) s_thr_bin;

    // Pass 2: coalesced float4 compaction of strictly-above (> thr_bin) and boundary (== thr_bin) entries.
    auto emit_val = [&](float v, int idx) {
        if (!(v > -INFINITY)) return;
        if (all) {
            const int p = atomicAdd(&s_gt_cnt, 1);
            if (p < kTopkMax) ids[p] = idx;
            return;
        }
        const uint32_t key = order_key(v);
        const uint32_t bin = key >> 21;
        if (bin > thr_bin) {
            const int p = atomicAdd(&s_gt_cnt, 1);
            if (p < kTopkMax) ids[p] = idx;
        } else if (bin == thr_bin) {
            const int p = atomicAdd(&s_eq_cnt, 1);
            if (p < kTopkMax) {
                eq_keys[p] = key;
                eq_ids[p] = idx;
            }
        }
    };

    if (tid < head) emit_val(s[tid], tid);
    for (int i4 = tid; i4 < n4; i4 += kTopkThreads) {
        const float4 fv = s4[i4];
        const int idx0 = head + (i4 << 2);
        emit_val(fv.x, idx0);
        emit_val(fv.y, idx0 + 1);
        emit_val(fv.z, idx0 + 2);
        emit_val(fv.w, idx0 + 3);
    }
    if (tid < (n - tail_start)) emit_val(s[tail_start + tid], tail_start + tid);
    __syncthreads();

    int cnt = s_gt_cnt;
    if (!all) {
        const int need_in_bin = s_need;
        const int eq_cnt = s_eq_cnt;
        if (eq_cnt <= kTopkMax) {
            if (eq_cnt > need_in_bin) {
                // Bitonic sort (eq_keys, eq_ids) by descending key, ascending id.
                int N = 1;
                while (N < eq_cnt) N <<= 1;
                for (int i = eq_cnt + tid; i < N; i += kTopkThreads) {
                    eq_keys[i] = 0u;
                    eq_ids[i] = INT32_MAX;
                }
                __syncthreads();
                for (int k = 2; k <= N; k <<= 1) {
                    for (int j = k >> 1; j > 0; j >>= 1) {
                        for (int i = tid; i < N; i += kTopkThreads) {
                            const int ix = i ^ j;
                            if (ix > i) {
                                const bool up = (i & k) == 0;
                                const uint32_t ka = eq_keys[i], kb = eq_keys[ix];
                                const int ia = eq_ids[i], ib = eq_ids[ix];
                                const bool a_worse = (ka < kb) || (ka == kb && ia > ib);
                                if (a_worse == up) {
                                    eq_keys[i] = kb; eq_keys[ix] = ka;
                                    eq_ids[i] = ib; eq_ids[ix] = ia;
                                }
                            }
                        }
                        __syncthreads();
                    }
                }
            }
            const int take = min(eq_cnt, need_in_bin);
            for (int i = tid; i < take; i += kTopkThreads) ids[cnt + i] = eq_ids[i];
            cnt += take;
            __syncthreads();
        } else {
            // Rare fallback (>2048 entries fell in the exact same 11-bit bin): refine remaining 21 bits (3 x 7-bit passes).
            if (tid == 0) s_prefix = thr_bin << 21;
            __syncthreads();
            for (int pass = 0; pass < 3; ++pass) {
                const int shift = 14 - 7 * pass;
                if (tid < 128) hist[tid] = 0;
                __syncthreads();
                const uint32_t prefix = s_prefix;
                for (int i = tid; i < n; i += kTopkThreads) {
                    const float v = s[i];
                    if (!(v > -INFINITY)) continue;
                    const uint32_t key = order_key(v);
                    if ((key >> (shift + 7)) == (prefix >> (shift + 7))) atomicAdd(&hist[(key >> shift) & 127u], 1u);
                }
                __syncthreads();
                if (tid == 0) {
                    int need = s_need, cum = 0, sel = 0;
                    for (int b = 127; b >= 0; --b) {
                        if (cum + (int) hist[b] >= need) { sel = b; break; }
                        cum += (int) hist[b];
                    }
                    s_need = need - cum;
                    s_prefix = prefix | ((uint32_t) sel << shift);
                }
                __syncthreads();
            }
            const uint32_t thr = s_prefix;
            const int need_eq = s_need;
            for (int i0 = 0; i0 < n; i0 += kTopkThreads) {
                const int i = i0 + tid;
                const bool ok = i < n && s[i] > -INFINITY && (order_key(s[i]) >> 21) == thr_bin && order_key(s[i]) > thr;
                int tot;
                const int r = block_scan(ok ? 1 : 0, tot, wsum);
                if (ok) ids[s_gt_cnt + r] = i;
                __syncthreads();
                if (tid == 0) s_gt_cnt += tot;
                __syncthreads();
            }
            for (int i0 = 0; i0 < n && s_base < need_eq; i0 += kTopkThreads) {
                const int i = i0 + tid;
                const bool eq = i < n && s[i] > -INFINITY && order_key(s[i]) == thr;
                int tot;
                const int r = block_scan(eq ? 1 : 0, tot, wsum);
                if (eq && s_base + r < need_eq) ids[s_gt_cnt + s_base + r] = i;
                __syncthreads();
                if (tid == 0) s_base += min(tot, need_eq - s_base);
                __syncthreads();
            }
            if (tid == 0) s_gt_cnt += s_base;
            __syncthreads();
            cnt = s_gt_cnt;
        }
    }

    if (cids) {
        for (int i = tid; i < cnt; i += kTopkThreads) {
            const int ci = ids[i];
            ids[i] = cids[ci / block_size] * block_size + (ci % block_size);
        }
        __syncthreads();
    }

    // Bitonic sort ids[0..cnt) ascending by index.
    int N = 1;
    while (N < cnt) N <<= 1;
    for (int i = cnt + tid; i < N; i += kTopkThreads) ids[i] = INT32_MAX;
    __syncthreads();
    for (int k = 2; k <= N; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < N; i += kTopkThreads) {
                const int ix = i ^ j;
                if (ix > i) {
                    const bool up = (i & k) == 0;
                    const int a = ids[i], b = ids[ix];
                    if ((a > b) == up) { ids[i] = b; ids[ix] = a; }
                }
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < out_ld; i += kTopkThreads) out[i] = i < cnt ? ids[i] : -1;
    if (tid == 0) *out_n = cnt;
}

__device__ void topk_block(const float* __restrict__ s, int n, int K, int32_t* __restrict__ out, int out_ld,
                           int32_t* __restrict__ out_n) {
    topk_block_impl(s, n, K, out, out_ld, out_n);
}

// One block per token: topk_block over the rows the call's last position sees (all of n without `pos`).
__global__ void __launch_bounds__(kTopkThreads) topk_kernel(const float* __restrict__ scores, int n, int K,
                                                            int32_t* __restrict__ out, int out_ld,
                                                            int32_t* __restrict__ out_n, const int32_t* __restrict__ pos,
                                                            int ratio, int block_size) {
    const int t = blockIdx.x;
    const float* s = scores + (size_t) t * n;   // rows are n apart; the call may see fewer
    if (pos) {
        n = eff_rows(pos, gridDim.x, ratio, n * (block_size ? block_size : 1));
        if (block_size) n = (n + block_size - 1) / block_size;
    }
    topk_block(s, n, K, out + (size_t) t * out_ld, out_ld, out_n + t);
}

// Level-2 compact top-k: reads compact scores[t * n_comp + 0..n_cand) and maps winning indices back to row IDs.
__global__ void __launch_bounds__(kTopkThreads) topk_l2_kernel(
    const float* __restrict__ scores, int n_comp, int K, int32_t* __restrict__ out, int out_ld,
    int32_t* __restrict__ out_n, const int32_t* __restrict__ pos, int ratio, int block_size,
    const int32_t* __restrict__ cand_ids, const int32_t* __restrict__ cand_n) {
    const int t = blockIdx.x;
    const int nv = (pos[t] + 1) / ratio;
    const int n_blk = (n_comp + block_size - 1) / block_size;
    const int cn = cand_n[t];
    const float* s = scores + (size_t) t * n_comp;
    const bool all_blks = cn >= n_blk;
    topk_block_impl(s, all_blks ? min(nv, n_comp) : (cn * block_size), K,
                    out + (size_t) t * out_ld, out_ld, out_n + t,
                    all_blks ? nullptr : (cand_ids + (size_t) t * kMaxCandBlocks), block_size);
}


// ---- top-k of each token over many blocks ----------------------------------------------------------------------
//
// Stage: the same list as topk_block (the K highest finite scores, ties to the lower index, by index ascending, -1
// after them) from one block of kOneThreads, faster: the four 8-bit passes count in a histogram per warp, so no warp
// waits on another's atomics; a scan of the 256 counts picks each pass's bin as topk_block's walk from the top does; then
// each thread lists its own run of rows in index order, placed by a scan of the runs' counts, so the list needs no sort.
constexpr int kOneThreads = 1024;
constexpr int kOneWarps = kOneThreads / 32;
static_assert(kOneThreads == kTopkThreads, "select_begin_kernel runs topk_one with kTopkThreads");

// Exclusive scan of `v` over the block in thread order; `total` gets the sum. ws >= kOneWarps ints.
__device__ __forceinline__ int one_scan(int v, int& total, int* ws) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    __syncthreads();
    if (lane == 31) ws[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = lane < kOneWarps ? ws[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= o) w += y;
        }
        if (lane < kOneWarps) ws[lane] = w;
    }
    __syncthreads();
    total = ws[kOneWarps - 1];
    return (warp ? ws[warp - 1] : 0) + x - v;
}

// A pass's bin from its 256 counts, a thread a bin (c: bin threadIdx.x's count, 0 past bin 255): the highest bin whose
// count from the top reaches `need` (the bins up to it all reach it); its thread adds it to the prefix at `shift` and
// leaves the rows still needed within it. With none, the walk from the top ends at bin 0 having counted every bin.
// Returns the sum of the counts in every thread. ws: 8 ints.
__device__ __forceinline__ int pick_bin(int c, int need, uint32_t prefix, int shift, uint32_t& s_prefix, int& s_need,
                                        int* ws) {
    const int b = threadIdx.x, lane = b & 31, warp = b >> 5;
    int above = c;
    if (b < 256) {
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_down_sync(0xffffffffu, above, o);
            if (lane + o < 32) above += y;
        }
        if (lane == 0) ws[warp] = above;
    }
    __syncthreads();
    int total = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (b < 256 && w > warp) above += ws[w];
        total += ws[w];
    }
    const int n_hit = __syncthreads_count(b < 256 && above >= need);
    if (b < 256 && (n_hit == 0 ? b == 0 : b == n_hit - 1)) {
        s_prefix = prefix | ((uint32_t) (n_hit == 0 ? 0 : b) << shift);
        s_need = need - (n_hit == 0 ? above : above - c);
    }
    __syncthreads();
    return total;
}

__device__ void topk_one(const float* __restrict__ s, int n, int K, int32_t* __restrict__ out, int out_ld,
                         int32_t* __restrict__ out_n) {
    __shared__ uint32_t wh[kOneWarps][256];
    __shared__ int ws[kOneWarps];
    __shared__ uint32_t s_prefix;
    __shared__ int s_need, s_all, s_cnt;
    const int warp = threadIdx.x >> 5;
    if (threadIdx.x == 0) {
        s_prefix = 0;
        s_need = K;
        s_all = 0;
    }
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        for (int i = threadIdx.x; i < kOneWarps * 256; i += kOneThreads) (&wh[0][0])[i] = 0;
        __syncthreads();
        if (s_all) break;
        const uint32_t prefix = s_prefix;
#pragma unroll 4
        for (int i = threadIdx.x; i < n; i += kOneThreads) {
            const float v = s[i];
            if (!(v > -INFINITY)) continue;
            const uint32_t key = order_key(v);
            if (pass == 0 || (key >> (shift + 8)) == (prefix >> (shift + 8))) atomicAdd(&wh[warp][(key >> shift) & 255], 1u);
        }
        __syncthreads();
        // bin b's count: the warps' histograms summed
        int c = 0;
        if (threadIdx.x < 256)
            for (int w = 0; w < kOneWarps; ++w) c += (int) wh[w][threadIdx.x];
        const int rows = pick_bin(c, s_need, prefix, shift, s_prefix, s_need, ws);
        // pass 0 counted every valid row: all of them are kept when they are at most K
        if (pass == 0 && threadIdx.x == 0 && rows <= K) s_all = 1;
    }
    const bool all = s_all != 0;
    const uint32_t thr = s_prefix;
    const int need_eq = all ? 0 : s_need;
    // each thread's run of rows: its rows above the threshold (every valid one when all are kept) and equal to it
    const int run = (n + kOneThreads - 1) / kOneThreads;
    const int r0 = min(n, (int) threadIdx.x * run), r1 = min(n, r0 + run);
    int gt = 0, eq = 0;
#pragma unroll 4
    for (int i = r0; i < r1; ++i) {
        const float v = s[i];
        if (!(v > -INFINITY)) continue;
        const uint32_t key = order_key(v);
        if (all || key > thr) ++gt;
        else if (key == thr) ++eq;
    }
    int gt_total, eq_total;
    const int gt_before = one_scan(gt, gt_total, ws);
    const int eq_before = one_scan(eq, eq_total, ws);
    int o = gt_before + min(eq_before, need_eq), r = eq_before;
#pragma unroll 4
    for (int i = r0; i < r1; ++i) {
        const float v = s[i];
        if (!(v > -INFINITY)) continue;
        const uint32_t key = order_key(v);
        if (all || key > thr) out[o++] = i;
        else if (key == thr) {
            if (r < need_eq) out[o++] = i;
            ++r;
        }
    }
    if (threadIdx.x == 0) s_cnt = gt_total + min(eq_total, need_eq);
    __syncthreads();
    const int cnt = s_cnt;
    for (int i = cnt + threadIdx.x; i < out_ld; i += kOneThreads) out[i] = -1;
    if (threadIdx.x == 0) *out_n = cnt;
}

// The same result as topk_kernel, which walks every row from one block. Each pass narrows the threshold by one byte of the
// order key over all the blocks: a pass reads the previous pass's histogram, so every block picks the same prefix. A mask
// then marks the rows above the threshold and those equal to it, and one block lists them in row order. The grid's y is
// the token: each token has its scores, its position, its state and its row bits, and its result does not depend on the
// others. A token that sees few rows takes its list from one block in the first launch, as topk_kernel would, and the
// launches after it return at once for that token: the passes cost more than the walk there.

constexpr int kSelThreads = 256;     // rows per group
constexpr int kSelOneBlock = 12288;  // a token with at most this many rows gets its list from one block (topk_one)
constexpr int kSelBlocks = 128;      // the passes' grid; each block walks the groups beyond the grid
constexpr int kSelGroups = 2052;     // groups the final block can list: each of them keeps a row

struct SelState {
    uint32_t hist[4][256];
    uint32_t prefix[4];
    int32_t need[4];
    uint32_t thr;
    int32_t need_eq;
    int32_t all;
};

__device__ __forceinline__ int sel_rows(int n, const int32_t* pos, int ratio, int block_size) {
    const int rows = min(n * (block_size ? block_size : 1), (pos[0] + 1) / ratio);
    return block_size ? (rows + block_size - 1) / block_size : rows;
}

// token blockIdx.y's state: the regions follow each other `stride` bytes apart
__device__ __forceinline__ SelState* sel_state(SelState* st, size_t stride) {
    return reinterpret_cast<SelState*>(reinterpret_cast<char*>(st) + stride * blockIdx.y);
}

// A token with few rows gets its list here and the passes leave it alone; otherwise its histograms start at zero.
__global__ void __launch_bounds__(kTopkThreads) select_begin_kernel(const float* __restrict__ s, int n, int K,
                                                                    int32_t* __restrict__ out, int out_ld,
                                                                    int32_t* __restrict__ out_n,
                                                                    const int32_t* __restrict__ pos, int ratio,
                                                                    int block_size, SelState* st, size_t stride) {
    const int rows = sel_rows(n, pos + blockIdx.y, ratio, block_size);
    if (rows <= kSelOneBlock) {
        topk_one(s + (size_t) n * blockIdx.y, rows, K, out + (size_t) out_ld * blockIdx.y, out_ld, out_n + blockIdx.y);
        return;
    }
    st = sel_state(st, stride);
    for (int i = threadIdx.x; i < 4 * 256; i += blockDim.x) st->hist[i / 256][i % 256] = 0;
}

// The prefix and the rows still needed after pass `done`, from its histogram: the same in every block. Returns the
// histogram's total.
static_assert(kSelThreads == 256, "sel_pick takes a thread a bin");
__device__ __forceinline__ int sel_pick(SelState* st, int done, int K, uint32_t& s_prefix, int& s_need) {
    __shared__ int ws[8];
    return pick_bin((int) st->hist[done][threadIdx.x], done ? st->need[done] : K, done ? st->prefix[done] : 0u,
                    24 - 8 * done, s_prefix, s_need, ws);
}

__global__ void __launch_bounds__(kSelThreads) select_pass_kernel(const float* __restrict__ s, int n, int K,
                                                                  const int32_t* __restrict__ pos, int ratio, int block_size,
                                                                  int pass, SelState* st, size_t stride) {
    // a histogram per warp: no warp waits on another's atomics
    __shared__ uint32_t wh[kSelThreads / 32][256];
    __shared__ uint32_t s_prefix;
    __shared__ int s_need;
    s += (size_t) n * blockIdx.y;
    pos += blockIdx.y;
    st = sel_state(st, stride);
    n = sel_rows(n, pos, ratio, block_size);
    if (n <= kSelOneBlock || blockIdx.x * kSelThreads >= n) return;
    if (threadIdx.x == 0) { s_prefix = 0; s_need = K; }
    if (pass > 0) {
        const int rows = sel_pick(st, pass - 1, K, s_prefix, s_need);
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            st->prefix[pass] = s_prefix;
            st->need[pass] = s_need;
            // pass 0 counted every valid row: all of them are kept when they are at most K
            if (pass == 1) st->all = rows <= K;
        }
    }
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int w = 0; w < kSelThreads / 32; ++w) wh[w][threadIdx.x] = 0;
    __syncthreads();
    const uint32_t prefix = s_prefix;
    const int shift = 24 - 8 * pass;
    for (int base = blockIdx.x * kSelThreads; base < n; base += gridDim.x * kSelThreads) {
        const int j = base + threadIdx.x;
        if (j >= n || !(s[j] > -INFINITY)) continue;
        const uint32_t key = order_key(s[j]);
        if (pass == 0 || (key >> (shift + 8)) == (prefix >> (shift + 8))) atomicAdd(&wh[warp][(key >> shift) & 255], 1u);
    }
    __syncthreads();
    uint32_t h = 0;
#pragma unroll
    for (int w = 0; w < kSelThreads / 32; ++w) h += wh[w][threadIdx.x];
    if (h) atomicAdd(&st->hist[pass][threadIdx.x], h);
}

// Row bits per group: above the threshold in `gt`, equal to it in `eq`; `gc` counts both.
__global__ void __launch_bounds__(kSelThreads) select_mask_kernel(const float* __restrict__ s, int n, int K,
                                                                  const int32_t* __restrict__ pos, int ratio, int block_size,
                                                                  SelState* st, size_t stride) {
    __shared__ uint32_t w_gt[8], w_eq[8];
    __shared__ uint32_t s_thr;
    __shared__ int s_need;
    const size_t groups = (size_t) (n + kSelThreads - 1) / kSelThreads + 1;
    s += (size_t) n * blockIdx.y;
    pos += blockIdx.y;
    st = sel_state(st, stride);
    uint32_t* gt = reinterpret_cast<uint32_t*>(st + 1);
    uint32_t* eq = gt + groups * 8;
    uint32_t* gc = eq + groups * 8;
    n = sel_rows(n, pos, ratio, block_size);
    if (n <= kSelOneBlock || blockIdx.x * kSelThreads >= n) return;
    sel_pick(st, 3, K, s_thr, s_need);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        st->thr = s_thr;
        st->need_eq = s_need;
    }
    const uint32_t thr = s_thr;
    const bool all = st->all != 0;   // set by pass 1
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int base = blockIdx.x * kSelThreads; base < n; base += gridDim.x * kSelThreads) {
        const int j = base + threadIdx.x;
        const bool valid = j < n && s[j] > -INFINITY;
        const uint32_t key = valid ? order_key(s[j]) : 0u;
        const uint32_t bg = __ballot_sync(0xffffffffu, valid && (all || key > thr));
        const uint32_t be = __ballot_sync(0xffffffffu, valid && !all && key == thr);
        const int g = base / kSelThreads;
        if (lane == 0) {
            gt[(size_t) g * 8 + warp] = bg;
            eq[(size_t) g * 8 + warp] = be;
            w_gt[warp] = __popc(bg);
            w_eq[warp] = __popc(be);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t a = 0, b = 0;
            for (int w = 0; w < 8; ++w) { a += w_gt[w]; b += w_eq[w]; }
            gc[(size_t) g * 2] = a;
            gc[(size_t) g * 2 + 1] = b;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(kTopkThreads) select_final_kernel(int n, int32_t* __restrict__ out, int out_ld,
                                                                    int32_t* __restrict__ out_n, const int32_t* __restrict__ pos,
                                                                    int ratio, int block_size, SelState* st, size_t stride) {
    __shared__ int list[kSelGroups], cgt[kSelGroups], ceq[kSelGroups], at[kSelGroups];
    __shared__ int wsum[32];
    __shared__ int s_cnt, s_total, s_left;
    const size_t groups = (size_t) (n + kSelThreads - 1) / kSelThreads + 1;
    out += (size_t) out_ld * blockIdx.y;
    out_n += blockIdx.y;
    pos += blockIdx.y;
    st = sel_state(st, stride);
    const uint32_t* gt = reinterpret_cast<const uint32_t*>(st + 1);
    const uint32_t* eq = gt + groups * 8;
    const uint32_t* gc = eq + groups * 8;
    n = sel_rows(n, pos, ratio, block_size);
    if (n <= kSelOneBlock) return;
    const int ng = (n + kSelThreads - 1) / kSelThreads;
    if (threadIdx.x == 0) { s_cnt = 0; s_total = 0; s_left = st->all ? 0 : st->need_eq; }
    __syncthreads();
    for (int i0 = 0; i0 < ng; i0 += blockDim.x) {
        const int g = i0 + threadIdx.x;
        const int a = g < ng ? (int) gc[(size_t) g * 2] : 0, b = g < ng ? (int) gc[(size_t) g * 2 + 1] : 0;
        // a group with equal rows counts only while lower groups cannot have supplied all of them
        int tot_eq;
        const int eq_before = block_scan(b != 0 ? 1 : 0, tot_eq, wsum);
        const bool ok = a != 0 || (b != 0 && eq_before < s_left);
        int tot;
        const int r = block_scan(ok ? 1 : 0, tot, wsum);
        if (ok) {
            list[s_cnt + r] = g;
            cgt[s_cnt + r] = a;
            ceq[s_cnt + r] = b;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            s_cnt += tot;
            s_left = max(0, s_left - tot_eq);
        }
        __syncthreads();
    }
    // the equals kept are the lowest rows: before group i, the equals counted so far (E) keep min(E, need) of them; each
    // thread walks its own run of groups, placed by scans of the runs' counts
    {
        const int need0 = st->all ? 0 : st->need_eq, cnt = s_cnt;
        const int run = (cnt + kTopkThreads - 1) / kTopkThreads;
        const int i0 = min(cnt, (int) threadIdx.x * run), i1 = min(cnt, i0 + run);
        int g = 0, e = 0;
        for (int i = i0; i < i1; ++i) {
            g += cgt[i];
            e += ceq[i];
        }
        int g_tot, e_tot;
        int G = one_scan(g, g_tot, wsum), E = one_scan(e, e_tot, wsum);
        for (int i = i0; i < i1; ++i) {
            const int take = min(ceq[i], max(0, need0 - E));
            at[i] = G + min(E, need0);
            G += cgt[i];
            E += ceq[i];
            ceq[i] = take;
        }
        if (threadIdx.x == 0) s_total = g_tot + min(e_tot, need0);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < s_cnt; i += blockDim.x) {
        const int g = list[i];
        int k = at[i], left = ceq[i];
        for (int w = 0; w < 8; ++w) {
            uint32_t m = gt[(size_t) g * 8 + w];
            uint32_t be = eq[(size_t) g * 8 + w];
            while (be != 0 && left > 0) {
                m |= be & (~be + 1u);
                be &= be - 1u;
                --left;
            }
            while (m != 0) {
                out[k++] = g * kSelThreads + w * 32 + __ffs(m) - 1;
                m &= m - 1u;
            }
        }
    }
    for (int i = threadIdx.x; i < out_ld; i += blockDim.x)
        if (i >= s_total) out[i] = -1;
    if (threadIdx.x == 0) out_n[0] = s_total;
}

// ---- batched prompt entry points: kernels ---------------------------------------------------------------------

namespace wmma = nvcuda::wmma;

constexpr int kGemmM = 64, kGemmN = 64, kGemmK = 32, kGemmLd = kGemmK + 8, kGemmCLd = kGemmN + 4;

// y[T][out] = x . w^T. Block tile 64 tokens x 64 outputs; each warp owns 16 tokens. x is split into three bf16 parts
// (24 bits) so the product keeps fp32 accuracy; the weights are exact bf16.
__global__ void __launch_bounds__(128) gemm_bf16_kernel(const uint16_t* __restrict__ w, const float* __restrict__ x,
                                                        int T, int in, int out, float* __restrict__ y) {
    __shared__ __align__(128) __nv_bfloat16 xh[kGemmM * kGemmLd];
    __shared__ __align__(128) __nv_bfloat16 xl[kGemmM * kGemmLd];
    __shared__ __align__(128) __nv_bfloat16 xm[kGemmM * kGemmLd];
    __shared__ __align__(128) __nv_bfloat16 ws[kGemmN * kGemmLd];
    __shared__ __align__(128) float cs[kGemmM * kGemmCLd];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int m0 = blockIdx.y * kGemmM, n0 = blockIdx.x * kGemmN;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) wmma::fill_fragment(acc[u], 0.f);
    for (int k0 = 0; k0 < in; k0 += kGemmK) {
        {
            const int row = tid >> 1, c0 = (tid & 1) * 16;
            const int m = m0 + row;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (m < T) v = *reinterpret_cast<const float4*>(x + (size_t) m * in + k0 + c0 + 4 * q);
                const float f[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const __nv_bfloat16 hi = __float2bfloat16(f[i]);
                    const float r1 = f[i] - __bfloat162float(hi);
                    const __nv_bfloat16 mid = __float2bfloat16(r1);
                    xh[row * kGemmLd + c0 + 4 * q + i] = hi;
                    xm[row * kGemmLd + c0 + 4 * q + i] = mid;
                    xl[row * kGemmLd + c0 + 4 * q + i] = __float2bfloat16(r1 - __bfloat162float(mid));
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int idx = tid + 128 * j, row = idx >> 2, c = (idx & 3) * 8;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (n0 + row < out) v = *reinterpret_cast<const uint4*>(w + (size_t) (n0 + row) * in + k0 + c);
            *reinterpret_cast<uint4*>(ws + row * kGemmLd + c) = v;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < kGemmK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fh, fm, fl;
            wmma::load_matrix_sync(fh, xh + 16 * warp * kGemmLd + kk, kGemmLd);
            wmma::load_matrix_sync(fm, xm + 16 * warp * kGemmLd + kk, kGemmLd);
            wmma::load_matrix_sync(fl, xl + 16 * warp * kGemmLd + kk, kGemmLd);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fw;
                wmma::load_matrix_sync(fw, ws + 16 * u * kGemmLd + kk, kGemmLd);
                // a fresh accumulator per k16 step, added in fp32, keeps the long sums at fp32 accuracy
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> part;
                wmma::fill_fragment(part, 0.f);
                wmma::mma_sync(part, fl, fw, part);
                wmma::mma_sync(part, fm, fw, part);
                wmma::mma_sync(part, fh, fw, part);
#pragma unroll
                for (int i = 0; i < part.num_elements; ++i) acc[u].x[i] += part.x[i];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int u = 0; u < 4; ++u)
        wmma::store_matrix_sync(cs + 16 * warp * kGemmCLd + 16 * u, acc[u], kGemmCLd, wmma::mem_row_major);
    __syncwarp();
    for (int r = 0; r < 16; ++r) {
        const int m = m0 + 16 * warp + r;
        if (m >= T) break;
        for (int c = lane; c < kGemmN; c += 32)
            if (n0 + c < out) y[(size_t) m * out + n0 + c] = cs[(16 * warp + r) * kGemmCLd + c];
    }
}

// A row of blockDim.x 16-byte words per block.
__global__ void window_copy_kernel(const uint4* __restrict__ ring, uint4* __restrict__ stage, int stage_cap, int64_t p_lo) {
    const int words = blockDim.x;
    const int64_t p = p_lo + blockIdx.x;
    stage[(size_t) (p % stage_cap) * words + threadIdx.x] = ring[(size_t) (p % kWindowSlots) * words + threadIdx.x];
}

__global__ void kv_window_stage_kernel(const float* __restrict__ raw, const float* __restrict__ norm_w,
                                       const int32_t* __restrict__ pos, float eps, const float* __restrict__ freq,
                                       uint8_t* __restrict__ stage, int stage_cap, uint8_t* __restrict__ ring,
                                       int ring_from, bool packed) {
    __shared__ float sh[kLatent];
    __shared__ float red[32];
    const int t = blockIdx.x, c = threadIdx.x;
    const float v = raw[(size_t) t * kLatent + c];
    const float ss = block_sum(v * v, red);
    const float r = 1.0f / sqrtf(ss / kLatent + eps);
    const float y = v * r * norm_w[c];
    sh[c] = y;
    __syncthreads();
    float o = y;
    if (c >= kLatent - kRopeDim) {
        const int p = (c - (kLatent - kRopeDim)) >> 1;
        float x0 = sh[kLatent - kRopeDim + 2 * p], x1 = sh[kLatent - kRopeDim + 2 * p + 1];
        rotate_pair(x0, x1, (float) pos[t], freq[p]);
        o = (c & 1) ? x1 : x0;
    }
    put_win(o, c, stage, (size_t) (pos[t] % stage_cap), packed);
    if (t >= ring_from) put_win(o, c, ring, (size_t) (pos[t] % kWindowSlots), packed);
}

// One block per token; a token closing a group reads its group's rows from the call, or from the carried state for
// the part of the group before the call. Same arithmetic as compress_kernel.
__global__ void compress_batch_kernel(const float* __restrict__ ckv, const float* __restrict__ csc,
                                      const int32_t* __restrict__ pos, int ratio, float eps,
                                      const float* __restrict__ norm_w, const float* __restrict__ freq,
                                      const float* __restrict__ state_kv, const float* __restrict__ state_score,
                                      uint8_t* __restrict__ comp_kv, float* __restrict__ comp_pre,
                                      int32_t* __restrict__ row_of, bool packed) {
    __shared__ float sh[kLatent];
    __shared__ float red[32];
    const int t = blockIdx.x, c = threadIdx.x;
    const int p = pos[t];
    const bool close = (p + 1) % ratio == 0;
    if (c == 0) row_of[t] = close ? p / ratio : kNoRow;
    if (!close) return;
    float kv[2] = {0.f, 0.f}, sc[2] = {0.f, 0.f};
    for (int j = 0; j < ratio; ++j) {
        const int tj = t - (ratio - 1 - j);
        if (tj >= 0) {
            kv[j] = ckv[(size_t) tj * kLatent + c];
            sc[j] = csc ? csc[(size_t) tj * kLatent + c] : 0.f;
        } else {
            kv[j] = state_kv[j * kLatent + c];
            sc[j] = state_score[j * kLatent + c];
        }
    }
    float m = sc[0];
    if (ratio > 1) m = fmaxf(m, sc[1]);
    float den = 0.f, num = 0.f;
    for (int j = 0; j < ratio; ++j) {
        const float e = expf(sc[j] - m);
        den += e;
        num += kv[j] * e;
    }
    const float comp = num / den;
    const float ss = block_sum(comp * comp, red);
    const float y = comp * (1.0f / sqrtf(ss / kLatent + eps)) * norm_w[c];
    comp_pre[(size_t) t * kLatent + c] = y;
    sh[c] = y;
    __syncthreads();
    float o = y;
    if (c >= kLatent - kRopeDim) {
        const int pr = (c - (kLatent - kRopeDim)) >> 1;
        float x0 = sh[kLatent - kRopeDim + 2 * pr], x1 = sh[kLatent - kRopeDim + 2 * pr + 1];
        rotate_pair(x0, x1, (float) (p + 1 - ratio), freq[pr]);
        o = (c & 1) ? x1 : x0;
    }
    put_comp(o, c, comp_kv, (size_t) (p / ratio), packed);
}

// The carried state after the call: the last token of each slot.
__global__ void compress_state_kernel(const float* __restrict__ ckv, const float* __restrict__ csc,
                                      const int32_t* __restrict__ pos, int n_tokens, int ratio,
                                      float* __restrict__ state_kv, float* __restrict__ state_score) {
    const int c = threadIdx.x;
    for (int d = 0; d < ratio; ++d) {
        const int tj = n_tokens - 1 - d;
        if (tj < 0) break;
        const int slot = pos[tj] % ratio;
        state_kv[slot * kLatent + c] = ckv[(size_t) tj * kLatent + c];
        state_score[slot * kLatent + c] = csc ? csc[(size_t) tj * kLatent + c] : 0.f;
    }
}

int device_sms() {
    static std::atomic<int> sms[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 64) {
        int n = sms[dev].load(std::memory_order_acquire);
        if (n > 0) return n;
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && n > 0) {
            sms[dev].store(n, std::memory_order_release);
            return n;
        }
    }
    return 128;
}

template <int kTok>
void launch_idx_score_tc(dim3 g, cudaStream_t s, const float* iq, const float* iw, const int32_t* pos, int n_tokens,
                         const uint8_t* ik, int n_comp, int ratio, float w_scale, float* scores) {
    constexpr size_t kSmem = tc_smem_bytes<kTok>();
    static_assert(kSmem <= 49152, "MXFP4 indexer smem fits in default 48 KB dynamic shared memory");
    idx_score_tc_kernel<kTok><<<g, kTok * 64, kSmem, s>>>(iq, iw, pos, n_tokens, ik, n_comp, ratio, w_scale, scores);
}

void run_level2_tc(const IndexerArgs& a, const float* iq, const float* iw, const int32_t* pos, int n_tokens,
                   float w_scale, float* scores, cudaStream_t s) {
    const int max_cand = std::min(a.n_comp, std::min(a.cand_blocks, kMaxCandBlocks) * a.block_size);
    const int n_tiles = (max_cand + kTcRows - 1) / kTcRows;
    const int target = std::max(kL2Blocks, (6 * device_sms()) / n_tokens);
    const dim3 g(std::max(1, std::min(n_tiles, target)), n_tokens);
    idx_score_l2_tc_kernel<<<g, kL2Threads, kL2Smem, s>>>(
        iq, iw, pos, a.comp_ik, a.n_comp, a.ratio, a.block_size, a.cand_ids, a.cand_n, w_scale, scores);
    check_launch("idx_score_l2_tc");
    topk_l2_kernel<<<n_tokens, kTopkThreads, 0, s>>>(
        scores, a.n_comp, kTopK, a.out_ids, kTopK, a.out_n, pos, a.ratio, a.block_size, a.cand_ids, a.cand_n);
    check_launch("idx_topk_l2");
}

}  // namespace

// ---- launchers ------------------------------------------------------------------------------------------------

void gemv_bf16(const uint16_t* w, const float* x, int n_tokens, int in, int out, float* y, void* stream) {
    if (n_tokens < 1 || n_tokens > kMaxT || in % 8) throw std::invalid_argument("gemv_bf16: bad shape");
    gemv_bf16_kernel<<<(out * n_tokens + kGemvWarps - 1) / kGemvWarps, 32 * kGemvWarps, 0, as_stream(stream)>>>(
        w, x, n_tokens, in, out, y);
    check_launch("gemv_bf16");
}

void kv_window(const float* kv_raw, const float* norm_w, const int32_t* pos, int n_tokens, float rms_eps,
               const float* rope_freq, float* kv_out, uint8_t* ring, CacheFormat fmt, void* stream) {
    if (n_tokens < 1 || n_tokens > kMaxT) throw std::invalid_argument("kv_window: bad token count");
    kv_window_kernel<<<n_tokens, kLatent, 0, as_stream(stream)>>>(kv_raw, norm_w, pos, rms_eps, rope_freq, kv_out, ring,
                                                                  fmt == CacheFormat::Fp8);
    check_launch("kv_window");
}

void kv_window_batch(const float* kv_raw, const float* norm_w, const int32_t* pos, int n_rows, float rms_eps,
                     const float* rope_freq, const KvWindowBatch& batch, CacheFormat fmt, void* stream) {
    if (n_rows < 1 || n_rows > kMaxRows) throw std::invalid_argument("kv_window_batch: bad row count");
    for (int r = 0; r < n_rows; ++r) {
        if (batch.row_seg[r] >= kMaxRows || batch.ring[batch.row_seg[r]] == nullptr)
            throw std::invalid_argument("kv_window_batch: bad segment ring");
    }
    kv_window_batch_kernel<<<n_rows, kLatent, 0, as_stream(stream)>>>(kv_raw, norm_w, pos, rms_eps, rope_freq, batch,
                                                                      fmt == CacheFormat::Fp8);
    check_launch("kv_window_batch");
}

namespace {
// The index keys of the groups the call closed.
void index_keys(const CompressArgs& a, const float* pre, const int32_t* row_of, const int32_t* pos, int n_tokens,
                cudaStream_t s) {
    index_key_kernel<<<dim3(kKeyBlocks, n_tokens), 32 * kKeyRows, 0, s>>>(pre, row_of, pos, a.ratio, a.rms_eps, a.w_idx_k,
                                                                          a.idx_k_norm_w, a.rope_freq, a.comp_ik,
                                                                          a.format == CacheFormat::Fp8);
    check_launch("index_key");
}
}  // namespace

size_t compress_workspace_bytes() { return (size_t) kMaxT * (3 * kLatent * sizeof(float) + sizeof(int32_t)) + 256; }

void compress(const CompressArgs& a, const float* x, const int32_t* pos, int n_tokens, void* workspace, void* stream) {
    if (n_tokens < 1 || n_tokens > kMaxT || (a.ratio != 1 && a.ratio != 2)) throw std::invalid_argument("compress: bad args");
    cudaStream_t s = as_stream(stream);
    float* ckv = static_cast<float*>(workspace);
    float* csc = ckv + kMaxT * kLatent;
    float* pre = csc + kMaxT * kLatent;
    int32_t* row_of = reinterpret_cast<int32_t*>(pre + kMaxT * kLatent);
    gemv_bf16(a.w_kv, x, n_tokens, a.n_embd, kLatent, ckv, stream);
    if (a.ratio > 1) gemv_bf16(a.w_gate, x, n_tokens, a.n_embd, kLatent, csc, stream);
    compress_kernel<<<1, kLatent, 0, s>>>(ckv, a.ratio > 1 ? csc : nullptr, pos, n_tokens, a.ratio, a.rms_eps, a.norm_w,
                                          a.rope_freq, a.state_kv, a.state_score,
                                          a.comp_kv, pre, row_of, a.format == CacheFormat::Fp8);
    check_launch("compress");
    if (a.w_idx_k && a.comp_ik) {
        index_keys(a, pre, row_of, pos, n_tokens, s);
    }
}


void compress_window(const CompressArgs& a, const float* x, const int32_t* pos, int n_tokens, void* workspace, void* stream) {
    if (n_tokens < 1 || n_tokens > kMaxT || (a.ratio != 1 && a.ratio != 2)) throw std::invalid_argument("compress_window: bad args");
    cudaStream_t s = as_stream(stream);
    float* ckv = static_cast<float*>(workspace);
    float* csc = ckv + kMaxT * kLatent;
    float* pre = csc + kMaxT * kLatent;
    int32_t* row_of = reinterpret_cast<int32_t*>(pre + kMaxT * kLatent);
    gemv_bf16(a.w_kv, x, n_tokens, a.n_embd, kLatent, ckv, stream);
    if (a.ratio > 1) gemv_bf16(a.w_gate, x, n_tokens, a.n_embd, kLatent, csc, stream);
    compress_batch_kernel<<<n_tokens, kLatent, 0, s>>>(ckv, a.ratio > 1 ? csc : nullptr, pos, a.ratio, a.rms_eps, a.norm_w,
                                                       a.rope_freq, a.state_kv, a.state_score,
                                                       a.comp_kv, pre, row_of, a.format == CacheFormat::Fp8);
    check_launch("compress_window");
    if (a.w_idx_k && a.comp_ik) {
        index_keys(a, pre, row_of, pos, n_tokens, s);
    }
}

void compress_window_commit(const CompressArgs& a, const int32_t* pos, int n_accepted, void* workspace, void* stream) {
    if (n_accepted < 1) return;
    float* ckv = static_cast<float*>(workspace);
    float* csc = ckv + kMaxT * kLatent;
    compress_state_kernel<<<1, kLatent, 0, as_stream(stream)>>>(ckv, a.ratio > 1 ? csc : nullptr, pos, n_accepted, a.ratio,
                                                                a.state_kv, a.state_score);
    check_launch("compress_window_commit");
}


namespace {
struct IdxWs {
    float* iq;
    float* iw;
    float* scores;
    float* bscore;
    uint8_t* blk_ok;
    SelState* sel;
};
size_t sel_bytes(int max_rows) {
    const size_t groups = (size_t) (max_rows + kSelThreads - 1) / kSelThreads + 1;
    return sizeof(SelState) + groups * (16 + 2) * sizeof(uint32_t);
}
// one token's state region in a window's run of them
size_t sel_stride(int max_rows) { return (sel_bytes(max_rows) + 255) / 256 * 256; }
IdxWs carve(void* base, int max_comp) {
    IdxWs w;
    float* p = static_cast<float*>(base);
    w.iq = p;      p += (size_t) kMaxT * kIdxHeads * kIdxDim;
    w.iw = p;      p += (size_t) kMaxT * kIdxHeads;
    w.scores = p;  p += (size_t) kMaxT * max_comp;
    w.bscore = p;  p += (size_t) kMaxT * max_comp;
    w.sel = reinterpret_cast<SelState*>(p);
    w.blk_ok = reinterpret_cast<uint8_t*>(p) + (size_t) kMaxT * sel_stride(max_comp);
    return w;
}

// The top-k of each of `n_tok` tokens over many blocks: token t's scores at t * n, its position pos[t], its list at
// out + t * out_ld, its state t * sel_stride(n) bytes after `st`. `n` rows are the buffers' capacity, the positions say
// how many each token sees.
void select_top(const float* scores, int n, int K, int32_t* out, int out_ld, int32_t* out_n, const int32_t* pos, int ratio,
                int block_size, SelState* st, int n_tok, cudaStream_t s) {
    const size_t stride = sel_stride(n);
    const int grid = std::min((n + kSelThreads - 1) / kSelThreads, kSelBlocks);
    select_begin_kernel<<<dim3(1, n_tok), kTopkThreads, 0, s>>>(scores, n, K, out, out_ld, out_n, pos, ratio, block_size,
                                                                 st, stride);
    for (int pass = 0; pass < 4; ++pass)
        select_pass_kernel<<<dim3(grid, n_tok), kSelThreads, 0, s>>>(scores, n, K, pos, ratio, block_size, pass, st, stride);
    select_mask_kernel<<<dim3(grid, n_tok), kSelThreads, 0, s>>>(scores, n, K, pos, ratio, block_size, st, stride);
    select_final_kernel<<<dim3(1, n_tok), kTopkThreads, 0, s>>>(n, out, out_ld, out_n, pos, ratio, block_size, st, stride);
}
}  // namespace

size_t indexer_workspace_bytes(int max_comp) {
    return (size_t) kMaxT * (kIdxHeads * kIdxDim + kIdxHeads) * sizeof(float) +
           (size_t) kMaxT * max_comp * (2 * sizeof(float) + 1) + (size_t) kMaxT * sel_stride(max_comp) + 256;
}

void top_rows(const float* scores, int n, int K, int32_t* out, int out_ld, int32_t* out_n, const int32_t* pos, int ratio,
              int block_size, void* workspace, void* stream) {
    cudaStream_t s = as_stream(stream);
    if (workspace) select_top(scores, n, K, out, out_ld, out_n, pos, ratio, block_size, static_cast<SelState*>(workspace), 1, s);
    else topk_kernel<<<1, kTopkThreads, 0, s>>>(scores, n, K, out, out_ld, out_n, pos, ratio, block_size);
}

size_t top_rows_workspace_bytes(int max_rows) { return sel_bytes(max_rows); }

void indexer_weights(const IndexerArgs& a, const float* x, int n_tokens, void* workspace, void* stream) {
    if (n_tokens < 1 || n_tokens > kMaxT || a.n_comp < 1) throw std::invalid_argument("indexer_weights: bad args");
    gemv_bf16(a.w_proj, x, n_tokens, a.n_embd, kIdxHeads, carve(workspace, a.n_comp).iw, stream);
}

void indexer_select(const IndexerArgs& a, const float* qr, const float* x, const int32_t* pos, int n_tokens,
                    void* workspace, void* stream) {
    indexer_weights(a, x, n_tokens, workspace, stream);
    indexer_rank(a, qr, pos, n_tokens, workspace, stream);
}

void indexer_rank(const IndexerArgs& a, const float* qr, const int32_t* pos, int n_tokens, void* workspace, void* stream) {
    if (n_tokens < 1 || n_tokens > kMaxT || a.n_comp < 1) throw std::invalid_argument("indexer_rank: bad args");
    cudaStream_t s = as_stream(stream);
    const IdxWs w = carve(workspace, a.n_comp);
    gemv_bf16(a.w_q, qr, n_tokens, 1280, kIdxHeads * kIdxDim, w.iq, stream);
    idx_rope_round_kernel<<<dim3(n_tokens, kIdxHeads), kIdxDim, 0, s>>>(w.iq, pos, a.rope_freq, a.format == CacheFormat::Fp8);
    const int n_blk = (a.n_comp + a.block_size - 1) / a.block_size;
    const float w_scale = 1.0f / sqrtf((float) (kIdxHeads * kIdxDim));
    if (a.format == CacheFormat::Fp8 && a.mode == IndexMode::Level2) {
        run_level2_tc(a, w.iq, w.iw, pos, n_tokens, w_scale, w.scores, s);
        return;
    }
    if (a.format == CacheFormat::Fp8) {
        const int n_tiles = (a.n_comp + kTcRows - 1) / kTcRows;
        const int sms = device_sms();
        if (n_tokens == 1) {
            const dim3 g(std::max(1, std::min(n_tiles, 6 * sms)), 1);
            idx_score_l2_tc_kernel<<<g, kL2Threads, kL2Smem, s>>>(
                w.iq, w.iw, pos, a.comp_ik, a.n_comp, a.ratio, a.block_size, nullptr, nullptr, w_scale, w.scores);
        } else if (n_tokens == 2) {
            const dim3 g(std::max(1, std::min(n_tiles, 6 * sms)), 1);
            launch_idx_score_tc<2>(g, s, w.iq, w.iw, pos, n_tokens, a.comp_ik, a.n_comp, a.ratio, w_scale, w.scores);
        } else if (n_tokens <= 4) {
            const dim3 g(std::max(1, std::min(n_tiles, 4 * sms)), 1);
            launch_idx_score_tc<4>(g, s, w.iq, w.iw, pos, n_tokens, a.comp_ik, a.n_comp, a.ratio, w_scale, w.scores);
        } else {
            const dim3 g(std::max(1, std::min(n_tiles, 2 * sms)), 1);
            launch_idx_score_tc<8>(g, s, w.iq, w.iw, pos, n_tokens, a.comp_ik, a.n_comp, a.ratio, w_scale, w.scores);
        }
    } else {
        if (a.mode == IndexMode::Level2)
            mark_blocks_kernel<<<n_tokens, 256, 0, s>>>(a.cand_ids, a.cand_n, n_blk, pos, a.n_comp, a.ratio,
                                                        a.block_size, w.blk_ok);
        dim3 grid(std::min((a.n_comp + 127) / 128, kScoreBlocks), n_tokens);
        idx_score_kernel<<<grid, 128, 0, s>>>(w.iq, w.iw, pos, a.comp_ik, a.n_comp, a.ratio, a.block_size,
                                              a.mode == IndexMode::Level2 ? w.blk_ok : nullptr, n_blk, w_scale,
                                              w.scores);
    }
    check_launch("idx_score");
    if (a.mode == IndexMode::Level1) {
        dim3 g((n_blk + 127) / 128, n_tokens);
        block_max_kernel<<<g, 128, 0, s>>>(w.scores, pos, a.n_comp, a.ratio, a.block_size, w.bscore);
        select_top(w.bscore, n_blk, std::min(a.cand_blocks, kMaxCandBlocks), a.cand_ids, kMaxCandBlocks, a.cand_n, pos, a.ratio,
                   a.block_size, w.sel, n_tokens, s);
        check_launch("cand_blocks");
    }
    select_top(w.scores, a.n_comp, kTopK, a.out_ids, kTopK, a.out_n, pos, a.ratio, 0, w.sel, n_tokens, s);
    check_launch("idx_topk");
}

// ---- batched prompt entry points ------------------------------------------------------------------------------

void gemm_bf16(const uint16_t* w, const float* x, int n_tokens, int in, int out, float* y, void* stream) {
    if (n_tokens < 1 || in % kGemmK) throw std::invalid_argument("gemm_bf16: bad shape");
    gemm_bf16_kernel<<<dim3((out + kGemmN - 1) / kGemmN, (n_tokens + kGemmM - 1) / kGemmM), 128, 0, as_stream(stream)>>>(
        w, x, n_tokens, in, out, y);
    check_launch("gemm_bf16");
}

void window_stage_copy(const uint8_t* ring, uint8_t* stage, int stage_cap, int64_t p_lo, int count, CacheFormat fmt,
                       void* stream) {
    if (count <= 0) return;
    window_copy_kernel<<<count, win_row_bytes(fmt) / 16, 0, as_stream(stream)>>>(reinterpret_cast<const uint4*>(ring),
                                                                    reinterpret_cast<uint4*>(stage), stage_cap, p_lo);
    check_launch("window_stage_copy");
}

void kv_window_stage(const float* kv_raw, const float* norm_w, const int32_t* pos, int n_tokens, float rms_eps,
                     const float* rope_freq, uint8_t* stage, int stage_cap, uint8_t* ring, int ring_from, CacheFormat fmt,
                     void* stream) {
    if (n_tokens < 1) throw std::invalid_argument("kv_window_stage: bad token count");
    kv_window_stage_kernel<<<n_tokens, kLatent, 0, as_stream(stream)>>>(kv_raw, norm_w, pos, rms_eps, rope_freq, stage,
                                                                        stage_cap, ring, ring_from, fmt == CacheFormat::Fp8);
    check_launch("kv_window_stage");
}

size_t compress_batch_workspace_bytes(int max_tokens) {
    return (size_t) max_tokens * (3 * kLatent * sizeof(float) + sizeof(int32_t)) + 256;
}

void compress_batch(const CompressArgs& a, const float* x, const int32_t* pos, int n_tokens, void* workspace, void* stream) {
    if (n_tokens < 1 || n_tokens > 65535 || (a.ratio != 1 && a.ratio != 2)) throw std::invalid_argument("compress_batch: bad args");
    cudaStream_t s = as_stream(stream);
    float* ckv = static_cast<float*>(workspace);
    float* csc = ckv + (size_t) n_tokens * kLatent;
    float* pre = csc + (size_t) n_tokens * kLatent;
    int32_t* row_of = reinterpret_cast<int32_t*>(pre + (size_t) n_tokens * kLatent);
    gemm_bf16(a.w_kv, x, n_tokens, a.n_embd, kLatent, ckv, stream);
    if (a.ratio > 1) gemm_bf16(a.w_gate, x, n_tokens, a.n_embd, kLatent, csc, stream);
    const float* sc = a.ratio > 1 ? csc : nullptr;
    compress_batch_kernel<<<n_tokens, kLatent, 0, s>>>(ckv, sc, pos, a.ratio, a.rms_eps, a.norm_w, a.rope_freq, a.state_kv,
                                                       a.state_score, a.comp_kv, pre, row_of, a.format == CacheFormat::Fp8);
    check_launch("compress_batch");
    compress_state_kernel<<<1, kLatent, 0, s>>>(ckv, sc, pos, n_tokens, a.ratio, a.state_kv, a.state_score);
    check_launch("compress_state");
    if (a.w_idx_k && a.comp_ik) {
        index_keys(a, pre, row_of, pos, n_tokens, s);
    }
}

namespace {
IdxWs carve_batch(void* base, int T, int max_comp) {
    IdxWs w;
    float* p = static_cast<float*>(base);
    w.iq = p;      p += (size_t) T * kIdxHeads * kIdxDim;
    w.iw = p;      p += (size_t) T * kIdxHeads;
    w.scores = p;  p += (size_t) T * max_comp;
    w.bscore = p;  p += (size_t) T * max_comp;
    w.blk_ok = reinterpret_cast<uint8_t*>(p);
    return w;
}
}  // namespace

size_t indexer_batch_workspace_bytes(int max_tokens, int max_comp) {
    return (size_t) max_tokens * (kIdxHeads * kIdxDim + kIdxHeads) * sizeof(float) +
           (size_t) max_tokens * max_comp * (2 * sizeof(float) + 1) + 256;
}

void indexer_select_batch(const IndexerArgs& a, const float* qr, const float* x, const int32_t* pos, int n_tokens,
                          void* workspace, void* stream) {
    if (n_tokens < 1 || n_tokens > 65535 || a.n_comp < 1) throw std::invalid_argument("indexer_select_batch: bad args");
    cudaStream_t s = as_stream(stream);
    const IdxWs w = carve_batch(workspace, n_tokens, a.n_comp);
    gemm_bf16(a.w_q, qr, n_tokens, 1280, kIdxHeads * kIdxDim, w.iq, stream);
    idx_rope_round_kernel<<<dim3(n_tokens, kIdxHeads), kIdxDim, 0, s>>>(w.iq, pos, a.rope_freq, a.format == CacheFormat::Fp8);
    gemm_bf16(a.w_proj, x, n_tokens, a.n_embd, kIdxHeads, w.iw, stream);
    const int n_blk = (a.n_comp + a.block_size - 1) / a.block_size;
    const float w_scale = 1.0f / sqrtf((float) (kIdxHeads * kIdxDim));
    if (a.format == CacheFormat::Fp8 && a.mode == IndexMode::Level2) {
        run_level2_tc(a, w.iq, w.iw, pos, n_tokens, w_scale, w.scores, s);
        return;
    }
    if (a.mode == IndexMode::Level2) mark_blocks_kernel<<<n_tokens, 256, 0, s>>>(a.cand_ids, a.cand_n, n_blk, pos, a.n_comp, a.ratio,
                                                          a.block_size, w.blk_ok);
    // the fp16 cache keeps idx_score_kernel
    if (a.format == CacheFormat::Fp8) {
        const int n_tiles = (a.n_comp + kTcRows - 1) / kTcRows;
        const int gy = (n_tokens + kTcTok - 1) / kTcTok;
        const int gx = std::max(1, std::min(n_tiles, gy == 1 ? 2 * device_sms() : kTcScoreBlocks));
        launch_idx_score_tc<kTcTok>(dim3(gx, gy), s, w.iq, w.iw, pos, n_tokens, a.comp_ik, a.n_comp, a.ratio, w_scale, w.scores);
    } else {
        dim3 grid(std::min((a.n_comp + 127) / 128, kScoreBlocks), n_tokens);
        idx_score_kernel<<<grid, 128, 0, s>>>(w.iq, w.iw, pos, a.comp_ik, a.n_comp, a.ratio,
                                              a.block_size, a.mode == IndexMode::Level2 ? w.blk_ok : nullptr, n_blk,
                                              w_scale, w.scores);
    }
    check_launch("idx_score");
    if (a.mode == IndexMode::Level1) {
        dim3 g((n_blk + 127) / 128, n_tokens);
        block_max_kernel<<<g, 128, 0, s>>>(w.scores, pos, a.n_comp, a.ratio, a.block_size, w.bscore);
        topk_kernel<<<n_tokens, kTopkThreads, 0, s>>>(w.bscore, n_blk, std::min(a.cand_blocks, kMaxCandBlocks), a.cand_ids,
                                                      kMaxCandBlocks, a.cand_n, pos, a.ratio, a.block_size);
        check_launch("cand_blocks");
    }
    topk_kernel<<<n_tokens, kTopkThreads, 0, s>>>(w.scores, a.n_comp, kTopK, a.out_ids, kTopK, a.out_n, pos, a.ratio, 0);
    check_launch("idx_topk");
}

}  // namespace basalt::models::deepseek41
