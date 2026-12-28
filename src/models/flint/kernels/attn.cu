// src/models/flint/kernels/attn.cu - the attention's preparation, the rotary tables and the decode attention's merge
// (basalt/models/flint/kernels.hpp; the chunks in attn_mma.cu).
//
// A warp holds one head row: lane L the dims [4 L, 4 L + 4), so dim i and its rotary partner i + 64 sit in lanes L and
// L + 16.
#include "basalt/models/flint/kernels.hpp"

#include "attn_split.cuh"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/throw.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>

namespace basalt::models::flint {
namespace {

namespace bk = basalt::kernels;

constexpr int kD = kHeadDim / 32;   // dims a lane
constexpr int kHalf = kHeadDim / 2;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw_runtime("flint %s: %s", what, cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// The rotation of a head row held across the warp: lanes 0..15 hold the first half's dims, 16..31 their partners.
__device__ __forceinline__ void rotate(float (&x)[kD], int lane, int pos, const RopeTab& t) {
    float other[kD];
#pragma unroll
    for (int i = 0; i < kD; ++i) other[i] = __shfl_xor_sync(0xffffffffu, x[i], 16);
    const bool hi = lane >= 16;
    const float2* lo_row = reinterpret_cast<const float2*>(t.lo) + (size_t) (pos & 255) * kHalf;
    const float2* hi_row = reinterpret_cast<const float2*>(t.hi) + (size_t) (pos >> 8) * kHalf;
#pragma unroll
    for (int i = 0; i < kD; ++i) {
        const int d = (lane & 15) * kD + i;   // the pair's first dim
        const float2 a = hi_row[d], b = lo_row[d];
        const float c = a.x * b.x - a.y * b.y, s = a.y * b.x + a.x * b.y;
        x[i] = hi ? x[i] * c + other[i] * s : x[i] * c - other[i] * s;
    }
}

// One warp per (row, item); items are the q heads, then the k heads, then the v heads.
__global__ void __launch_bounds__(256) prep_kernel(Prep p, int rows) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int lane = threadIdx.x & 31;
    const int item = blockIdx.x * 8 + (threadIdx.x >> 5), r = blockIdx.y;
    const LayerShape& sh = p.sh;
    if (item >= sh.n_head + 2 * sh.n_kv || r >= rows) return;
    const int pos = p.pos[r];
    const int kind = item < sh.n_head ? 0 : item < sh.n_head + sh.n_kv ? 1 : 2;   // q, k, v
    const int head = kind == 0 ? item : item - sh.n_head - (kind - 1) * sh.n_kv;
    const float* base = kind == 0 ? p.q : kind == 1 ? p.k : p.v;
    const float* src = base + ((size_t) r * (kind == 0 ? sh.n_head : sh.n_kv) + head) * kHeadDim + lane * kD;
    float x[kD];
#pragma unroll
    for (int i = 0; i < kD; ++i) x[i] = src[i];
    if (kind != 2) {
        const float* w = (kind == 0 ? p.q_norm : p.k_norm) + lane * kD;
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < kD; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / sqrtf(warp_sum(ss) / (float) kHeadDim + p.eps);
#pragma unroll
        for (int i = 0; i < kD; ++i) x[i] *= inv * w[i];
        if (sh.rope) rotate(x, lane, pos, p.rope);
    }
    if (kind == 0) {
        float* o = p.q_out + ((size_t) r * sh.n_head + head) * kHeadDim + lane * kD;
#pragma unroll
        for (int i = 0; i < kD; ++i) o[i] = x[i];
        return;
    }
    const SegKv& c = p.kv.c[p.kv.at.n > 0 ? bk::seg_of(p.kv.at, r) : 0];
    __half* o = static_cast<__half*>(kind == 1 ? c.k : c.v) + kv_elem(c.cs, (int64_t) pos % c.cap, head) + lane * kD;
#pragma unroll
    for (int i = 0; i < kD; ++i) o[i] = __float2half_rn(x[i]);
}

// grid (row * n_head): the row's chunks merged in chunk order with the head's sink, a key of score `sink` and value 0.
__global__ void __launch_bounds__(kHeadDim) attn_merge_kernel(Attn a, int rows) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    __shared__ float wt[kMaxChunks];
    __shared__ float inv_l;
    const LayerShape& sh = a.sh;
    const int r = blockIdx.x / sh.n_head, head = blockIdx.x % sh.n_head;
    if (r >= rows) return;
    const Split sp = split_of(a.pos[r], sh.window);
    const float* part = a.scratch + ((size_t) r * sh.n_head + head) * kMaxChunks * kPart;
    if (threadIdx.x == 0) {
        const float sink = a.sinks[head];
        float M = sink;
        for (int c = 0; c < sp.chunks; ++c) M = fmaxf(M, part[(size_t) c * kPart]);
        float L = expf(sink - M);
        for (int c = 0; c < sp.chunks; ++c) {
            wt[c] = expf(part[(size_t) c * kPart] - M);
            L += part[(size_t) c * kPart + 1] * wt[c];
        }
        inv_l = 1.0f / L;
    }
    __syncthreads();
    const int d = threadIdx.x;
    float A = 0.f;
    for (int c = 0; c < sp.chunks; ++c) A += part[(size_t) c * kPart + 2 + d] * wt[c];
    static_cast<uint16_t*>(a.act)[((size_t) r * sh.n_head + head) * kHeadDim + d] = bk::bf16_from_f32(A * inv_l);
}

}  // namespace

void check_shape(const LayerShape& sh) {
    const int G = sh.n_kv > 0 ? sh.n_head / sh.n_kv : 0;
    if (G < 1 || sh.n_head % sh.n_kv || sh.n_head > kMaxHeads || G > kMaxGroup || (G & (G - 1)))
        throw_invalid("flint attention: unsupported shape");
}

void attn_prep(const Prep& p, int rows, void* stream) {
    if (rows <= 0) return;
    check_shape(p.sh);
    const int items = p.sh.n_head + 2 * p.sh.n_kv;
    bk::launch_pdl(prep_kernel, dim3((unsigned) ((items + 7) / 8), (unsigned) rows), dim3(256), 0, (cudaStream_t) stream, p, rows);
    check("attn_prep");
}

void rope_tables(double base, int64_t positions, float* lo, float* hi) {
    for (int i = 0; i < kHalf; ++i) {
        const double f = std::pow(base, -2.0 * i / kHeadDim);
        for (int b = 0; b < 256; ++b) {
            lo[((size_t) b * kHalf + i) * 2] = (float) std::cos(b * f);
            lo[((size_t) b * kHalf + i) * 2 + 1] = (float) std::sin(b * f);
        }
        for (int64_t a = 0; a < (positions + 255) / 256; ++a) {
            hi[((size_t) a * kHalf + i) * 2] = (float) std::cos((double) (a * 256) * f);
            hi[((size_t) a * kHalf + i) * 2 + 1] = (float) std::sin((double) (a * 256) * f);
        }
    }
}

size_t attn_scratch_floats(int rows, int n_head) { return (size_t) rows * n_head * kMaxChunks * kPart; }

void attn_decode(const Attn& a, int rows, void* stream) {
    if (rows <= 0) return;
    check_shape(a.sh);
    cudaStream_t st = (cudaStream_t) stream;
    attn_chunks(a, rows, st);
    bk::launch_pdl(attn_merge_kernel, dim3((unsigned) (rows * a.sh.n_head)), dim3(kHeadDim), 0, st, a, rows);
    check("attn_merge");
}

}  // namespace basalt::models::flint
